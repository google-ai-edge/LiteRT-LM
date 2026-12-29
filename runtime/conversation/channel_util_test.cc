// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "runtime/conversation/channel_util.h"

#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "runtime/conversation/io_types.h"
#include "runtime/engine/io_types.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::UnorderedElementsAre;

TEST(ExtractChannelTextTest, EmptyResponses) {
  Responses responses(TaskState::kDone);
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};

  auto channel_content = ExtractChannelContent(channels, responses);
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content, IsEmpty());
  EXPECT_THAT(responses.GetTexts(), IsEmpty());
}

TEST(ExtractChannelTextTest, MultipleTextsError) {
  Responses responses(TaskState::kProcessing, {"Text 1", "Text 2"});
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};

  auto channel_content = ExtractChannelContent(channels, responses);
  EXPECT_FALSE(channel_content.ok());
  EXPECT_THAT(channel_content.status().code(),
              Eq(absl::StatusCode::kInvalidArgument));
}

TEST(ExtractChannelTextTest, SingleChannelOccurrence) {
  Responses responses(TaskState::kProcessing,
                      {"Hello <think>hmm</think> World!"});
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};

  auto channel_content = ExtractChannelContent(channels, responses);
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content,
              UnorderedElementsAre(
                  std::pair<const std::string, std::string>("thought", "hmm")));
  EXPECT_THAT(responses.GetTexts()[0], Eq("Hello  World!"));
}

TEST(ExtractChannelTextTest, MultipleOccurrencesOfSameChannel) {
  Responses responses(TaskState::kProcessing,
                      {"Hello <think>hmm</think> World <think>yeah</think>!"});
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};

  auto channel_content = ExtractChannelContent(channels, responses);
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content,
              UnorderedElementsAre(std::pair<const std::string, std::string>(
                  "thought", "hmmyeah")));
  EXPECT_THAT(responses.GetTexts()[0], Eq("Hello  World !"));
}

TEST(ExtractChannelTextTest, MultipleDifferentChannels) {
  Responses responses(TaskState::kProcessing,
                      {"Hello <think>hmm</think> World <joke>lol</joke>!"});
  std::vector<Channel> channels = {
      {"thought", "<think>", "</think>"},
      {"joke", "<joke>", "</joke>"},
  };

  auto channel_content = ExtractChannelContent(channels, responses);
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content,
              UnorderedElementsAre(
                  std::pair<const std::string, std::string>("thought", "hmm"),
                  std::pair<const std::string, std::string>("joke", "lol")));
  EXPECT_THAT(responses.GetTexts()[0], Eq("Hello  World !"));
}

TEST(ExtractChannelTextTest, NoChannelFound) {
  Responses responses(TaskState::kProcessing, {"Hello World!"});
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};

  auto channel_content = ExtractChannelContent(channels, responses);
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content, IsEmpty());
  EXPECT_THAT(responses.GetTexts()[0], Eq("Hello World!"));
}

TEST(ExtractChannelTextTest, MissingEndDelimiter) {
  Responses responses(TaskState::kProcessing, {"Hello <think>hmm"});
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};

  auto channel_content = ExtractChannelContent(channels, responses);
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content,
              UnorderedElementsAre(
                  std::pair<const std::string, std::string>("thought", "hmm")));
  EXPECT_THAT(responses.GetTexts()[0], Eq("Hello "));
}

TEST(ExtractChannelTextTest, EmptyChannelContent) {
  Responses responses(TaskState::kProcessing, {"Hello <think></think> World!"});
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};

  auto channel_content = ExtractChannelContent(channels, responses);
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content,
              UnorderedElementsAre(
                  std::pair<const std::string, std::string>("thought", "")));
  EXPECT_THAT(responses.GetTexts()[0], Eq("Hello  World!"));
}

TEST(InsertChannelContentIntoMessageTest, MessageInsertion) {
  Message message = {{"role", "assistant"}, {"content", "Hello!"}};
  absl::flat_hash_map<std::string, std::string> channel_content = {
      {"thought", "hmm"}};
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};

  InsertChannelContentIntoMessage(channel_content, message, channels);

  EXPECT_THAT(message["channels"]["thought"], Eq("hmm"));
  EXPECT_THAT(message["reasoning_content"], Eq("hmm"));
}

TEST(InsertChannelContentIntoMessageTest, MessageInsertionNonThoughtChannel) {
  Message message = {{"role", "assistant"}, {"content", "Hello!"}};
  absl::flat_hash_map<std::string, std::string> channel_content = {
      {"other", "hmm"}};
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};

  InsertChannelContentIntoMessage(channel_content, message, channels);

  EXPECT_THAT(message["channels"]["other"], Eq("hmm"));
  EXPECT_FALSE(message.contains("reasoning_content"));
}

TEST(InsertChannelContentIntoMessageTest,
     MessageInsertionCustomReasoningChannel) {
  Message message = {{"role", "assistant"}, {"content", "Hello!"}};
  absl::flat_hash_map<std::string, std::string> channel_content = {
      {"reasoning", "hmm"}};
  std::vector<Channel> channels = {
      {"reasoning", "<think>", "</think>", /*is_reasoning_channel=*/true}};

  InsertChannelContentIntoMessage(channel_content, message, channels);

  EXPECT_THAT(message["channels"]["reasoning"], Eq("hmm"));
  EXPECT_THAT(message["reasoning_content"], Eq("hmm"));
}

TEST(InsertChannelContentIntoMessageTest,
     MessageInsertionMultipleReasoningChannels) {
  Message message = {{"role", "assistant"}, {"content", "Hello!"}};
  absl::flat_hash_map<std::string, std::string> channel_content = {
      {"reasoning1", "first thought"}, {"reasoning2", "second thought"}};
  std::vector<Channel> channels = {
      {"reasoning1", "<r1>", "</r1>", /*is_reasoning_channel=*/true},
      {"reasoning2", "<r2>", "</r2>", /*is_reasoning_channel=*/true}};

  InsertChannelContentIntoMessage(channel_content, message, channels);

  EXPECT_THAT(message["channels"]["reasoning1"], Eq("first thought"));
  EXPECT_THAT(message["channels"]["reasoning2"], Eq("second thought"));
  EXPECT_THAT(message["reasoning_content"],
              Eq("first thought\nsecond thought"));
}

TEST(IsReasoningChannelTest, DetectsReasoningChannels) {
  Channel thought_channel = {"thought", "<think>", "</think>"};
  EXPECT_TRUE(IsReasoningChannel(thought_channel));

  Channel custom_reasoning = {"reasoning", "<r>", "</r>",
                              /*is_reasoning_channel=*/true};
  EXPECT_TRUE(IsReasoningChannel(custom_reasoning));

  Channel non_reasoning = {"other", "<other>", "</other>"};
  EXPECT_FALSE(IsReasoningChannel(non_reasoning));
}

TEST(ExtractChannelContentTest, OpenChannelAtStartNoEndTag) {
  Responses responses(TaskState::kProcessing, {"hmm"});
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};

  auto channel_content = ExtractChannelContent(channels, responses,
                                               /*open_channel_name=*/"thought");
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content,
              UnorderedElementsAre(
                  std::pair<const std::string, std::string>("thought", "hmm")));
  EXPECT_THAT(responses.GetTexts()[0], IsEmpty());
}

TEST(ExtractChannelContentTest, OpenChannelAtStartWithEndTag) {
  Responses responses(TaskState::kProcessing, {"hmm</think> World!"});
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};

  auto channel_content = ExtractChannelContent(channels, responses,
                                               /*open_channel_name=*/"thought");
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content,
              UnorderedElementsAre(
                  std::pair<const std::string, std::string>("thought", "hmm")));
  EXPECT_THAT(responses.GetTexts()[0], Eq(" World!"));
}

TEST(ExtractChannelContentTest, OpenChannelAtStartWithEndTagEmpty) {
  Responses responses(TaskState::kProcessing, {"</think> World!"});
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};

  auto channel_content = ExtractChannelContent(channels, responses,
                                               /*open_channel_name=*/"thought");
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content,
              UnorderedElementsAre(
                  std::pair<const std::string, std::string>("thought", "")));
  EXPECT_THAT(responses.GetTexts()[0], Eq(" World!"));
}

TEST(ExtractChannelContentTest, OpenChannelAtStartFollowedByAnotherChannel) {
  Responses responses(TaskState::kProcessing,
                      {"hmm</think> World <joke>lol</joke>"});
  std::vector<Channel> channels = {
      {"thought", "<think>", "</think>"},
      {"joke", "<joke>", "</joke>"},
  };

  auto channel_content = ExtractChannelContent(channels, responses,
                                               /*open_channel_name=*/"thought");
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content,
              UnorderedElementsAre(
                  std::pair<const std::string, std::string>("thought", "hmm"),
                  std::pair<const std::string, std::string>("joke", "lol")));
  EXPECT_THAT(responses.GetTexts()[0], Eq(" World "));
}

TEST(GetOpenChannelNameTest, NoChannels) {
  std::vector<Channel> channels;
  EXPECT_FALSE(GetOpenChannelName("Hello World!", channels).has_value());
}

TEST(GetOpenChannelNameTest, NoOpenChannel) {
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};
  EXPECT_FALSE(GetOpenChannelName("Hello World!", channels).has_value());
  EXPECT_FALSE(GetOpenChannelName("Hello <think>hmm</think> World!", channels)
                   .has_value());
}

TEST(GetOpenChannelNameTest, OneOpenChannel) {
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};
  auto open_channel = GetOpenChannelName("Hello <think>hmm", channels);
  ASSERT_TRUE(open_channel.has_value());
  EXPECT_THAT(*open_channel, Eq("thought"));
}

TEST(GetOpenChannelNameTest, MultipleOpenChannelsReturnsMostRecent) {
  std::vector<Channel> channels = {
      {"thought", "<think>", "</think>"},
      {"joke", "<joke>", "</joke>"},
  };

  // Both are open, but <joke> is more recent.
  auto open_channel =
      GetOpenChannelName("Hello <think>hmm <joke>lol", channels);
  ASSERT_TRUE(open_channel.has_value());
  EXPECT_THAT(*open_channel, Eq("joke"));

  // Both are open, but <think> is more recent.
  open_channel = GetOpenChannelName("Hello <joke>lol <think>hmm", channels);
  ASSERT_TRUE(open_channel.has_value());
  EXPECT_THAT(*open_channel, Eq("thought"));
}

TEST(GetOpenChannelNameTest, OpenChannelAfterClosedChannel) {
  std::vector<Channel> channels = {
      {"thought", "<think>", "</think>"},
      {"joke", "<joke>", "</joke>"},
  };

  auto open_channel =
      GetOpenChannelName("Hello <think>hmm</think> <joke>lol", channels);
  ASSERT_TRUE(open_channel.has_value());
  EXPECT_THAT(*open_channel, Eq("joke"));
}

TEST(GetOpenChannelNameTest, ClosedChannelAfterOpenChannel) {
  std::vector<Channel> channels = {
      {"thought", "<think>", "</think>"},
      {"joke", "<joke>", "</joke>"},
  };

  auto open_channel =
      GetOpenChannelName("Hello <think>hmm <joke>lol</joke>", channels);
  ASSERT_TRUE(open_channel.has_value());
  EXPECT_THAT(*open_channel, Eq("thought"));
}

TEST(ExtractChannelContentTest, EmptyChannelSharedNewline) {
  std::vector<Channel> channels = {{"thought", "<think>\n", "\n</think>"}};
  Responses responses(TaskState::kProcessing, {"<think>\n</think>\n\nTokyo"});
  auto channel_content = ExtractChannelContent(channels, responses);
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content,
              UnorderedElementsAre(
                  std::pair<const std::string, std::string>("thought", "")));
  EXPECT_THAT(responses.GetTexts()[0], Eq("\n\nTokyo"));
}

TEST(ExtractChannelContentTest, EmptyChannelSharedNewlineThenNonEmpty) {
  std::vector<Channel> channels = {{"thought", "<think>\n", "\n</think>"}};
  Responses responses(TaskState::kProcessing,
                      {"<think>\n</think> A <think>\nreal\n</think> B"});
  auto channel_content = ExtractChannelContent(channels, responses);
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content,
              UnorderedElementsAre(std::pair<const std::string, std::string>(
                  "thought", "real")));
  EXPECT_THAT(responses.GetTexts()[0], Eq(" A  B"));
}

TEST(ExtractChannelContentTest, NonEmptyThenEmptyChannelSharedNewline) {
  std::vector<Channel> channels = {{"thought", "<think>\n", "\n</think>"}};
  Responses responses(TaskState::kProcessing,
                      {"<think>\nreal\n</think> A <think>\n</think> B"});
  auto channel_content = ExtractChannelContent(channels, responses);
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content,
              UnorderedElementsAre(std::pair<const std::string, std::string>(
                  "thought", "real")));
  EXPECT_THAT(responses.GetTexts()[0], Eq(" A  B"));
}

TEST(ExtractChannelContentTest, OpenChannelEmptySharedNewline) {
  std::vector<Channel> channels = {{"thought", "<think>\n", "\n</think>"}};
  Responses responses(TaskState::kProcessing, {"</think>\n\nTokyo"});
  auto channel_content = ExtractChannelContent(channels, responses, "thought");
  ASSERT_OK(channel_content);
  EXPECT_THAT(*channel_content,
              UnorderedElementsAre(
                  std::pair<const std::string, std::string>("thought", "")));
  EXPECT_THAT(responses.GetTexts()[0], Eq("\n\nTokyo"));
}

TEST(GetOpenChannelNameTest, EmptyChannelSharedNewlineIsClosed) {
  std::vector<Channel> channels = {{"thought", "<think>\n", "\n</think>"}};
  EXPECT_FALSE(
      GetOpenChannelName("<|im_start|>assistant\n<think>\n</think>\n\nTokyo",
                         channels)
          .has_value());
  auto open_channel =
      GetOpenChannelName("<|im_start|>assistant\n<think>\n", channels);
  ASSERT_TRUE(open_channel.has_value());
  EXPECT_THAT(*open_channel, Eq("thought"));
}

TEST(StripTrailingClosedChannelsTest, Gemma4EmptyThoughtBlock) {
  std::vector<Channel> channels = {
      {"thought", "<|channel>thought\n", "<channel|>"}};
  auto stripped = StripTrailingClosedChannels(
      "<|turn>model\n<|channel>thought\n<channel|>", channels);
  ASSERT_TRUE(stripped.has_value());
  EXPECT_THAT(stripped->prefix, Eq("<|turn>model\n"));
  EXPECT_THAT(stripped->trailing_whitespace, IsEmpty());
}

TEST(StripTrailingClosedChannelsTest,
     QwenEmptyThoughtBlockWithTrailingNewlines) {
  std::vector<Channel> channels = {{"thought", "<think>\n", "\n</think>"}};
  auto stripped = StripTrailingClosedChannels(
      "<|im_start|>assistant\n<think>\n\n</think>\n\n", channels);
  ASSERT_TRUE(stripped.has_value());
  EXPECT_THAT(stripped->prefix, Eq("<|im_start|>assistant\n"));
  EXPECT_THAT(stripped->trailing_whitespace, Eq("\n\n"));

  // Also verify templates whose end delimiter omits the leading newline.
  std::vector<Channel> channels_no_leading_nl = {
      {"thought", "<think>\n", "</think>"}};
  auto stripped_no_nl = StripTrailingClosedChannels(
      "<|im_start|>assistant\n<think>\n\n</think>\n\n", channels_no_leading_nl);
  ASSERT_TRUE(stripped_no_nl.has_value());
  EXPECT_THAT(stripped_no_nl->prefix, Eq("<|im_start|>assistant\n"));
  EXPECT_THAT(stripped_no_nl->trailing_whitespace, Eq("\n\n"));
}

TEST(StripTrailingClosedChannelsTest, SharedNewlineEmptyChannelBlock) {
  std::vector<Channel> channels = {{"thought", "<think>\n", "\n</think>"}};
  auto stripped = StripTrailingClosedChannels(
      "<|im_start|>assistant\n<think>\n</think>\n\n", channels);
  ASSERT_TRUE(stripped.has_value());
  EXPECT_THAT(stripped->prefix, Eq("<|im_start|>assistant\n"));
  EXPECT_THAT(stripped->trailing_whitespace, Eq("\n\n"));
}

TEST(StripTrailingClosedChannelsTest, ChannelEndWithTrailingWhitespace) {
  std::vector<Channel> channels_two_nl = {
      {"thought", "<think>\n", "</think>\n\n"}};
  auto stripped = StripTrailingClosedChannels(
      "<|im_start|>assistant\n<think>\n\n</think>\n\n", channels_two_nl);
  ASSERT_TRUE(stripped.has_value());
  EXPECT_THAT(stripped->prefix, Eq("<|im_start|>assistant\n"));
  EXPECT_THAT(stripped->trailing_whitespace, IsEmpty());

  std::vector<Channel> channels_one_nl = {
      {"thought", "<think>\n", "\n</think>\n"}};
  auto stripped_one_nl = StripTrailingClosedChannels(
      "<|im_start|>assistant\n<think>\n\n</think>\n\n", channels_one_nl);
  ASSERT_TRUE(stripped_one_nl.has_value());
  EXPECT_THAT(stripped_one_nl->prefix, Eq("<|im_start|>assistant\n"));
  EXPECT_THAT(stripped_one_nl->trailing_whitespace, Eq("\n"));
}

TEST(StripTrailingClosedChannelsTest, MultipleTrailingClosedChannels) {
  std::vector<Channel> channels = {
      {"thought", "<think>", "</think>"},
      {"meta", "<meta>", "</meta>"},
  };
  auto stripped = StripTrailingClosedChannels(
      "<|im_start|>assistant\n<think></think>\n<meta></meta>\n\n", channels);
  ASSERT_TRUE(stripped.has_value());
  EXPECT_THAT(stripped->prefix, Eq("<|im_start|>assistant\n"));
  EXPECT_THAT(stripped->trailing_whitespace, Eq("\n\n"));
}

TEST(StripTrailingClosedChannelsTest, OpenChannelNotStripped) {
  std::vector<Channel> channels = {{"thought", "<think>\n", "\n</think>"}};
  EXPECT_FALSE(
      StripTrailingClosedChannels("<|im_start|>assistant\n<think>\n", channels)
          .has_value());
}

TEST(StripTrailingClosedChannelsTest,
     NonWhitespaceAfterClosedChannelNotStripped) {
  std::vector<Channel> channels = {
      {"thought", "<|channel>thought\n", "<channel|>"}};
  EXPECT_FALSE(StripTrailingClosedChannels(
                   "<|turn>model\n<|channel>thought\n<channel|>prefix",
                   channels)
                   .has_value());
}

TEST(StripTrailingClosedChannelsTest,
     StrayEndTagAfterSharedNewlineClosedChannelNotStripped) {
  std::vector<Channel> channels = {{"thought", "<think>\n", "\n</think>"}};
  EXPECT_FALSE(
      StripTrailingClosedChannels("<think>\n</think> text \n</think>", channels)
          .has_value());
}

TEST(StripTrailingClosedChannelsTest,
     StrayEndTagAfterStandardClosedChannelNotStripped) {
  std::vector<Channel> channels = {{"thought", "<think>", "</think>"}};
  EXPECT_FALSE(
      StripTrailingClosedChannels("<think>a</think> text </think>", channels)
          .has_value());
}

TEST(StripTrailingClosedChannelsTest, NonEmptyClosedChannelBody) {
  std::vector<Channel> channels = {
      {"thought", "<|channel>thought\n", "<channel|>"}};
  auto stripped = StripTrailingClosedChannels(
      "<|turn>model\n<|channel>thought\nnotes<channel|>", channels);
  ASSERT_TRUE(stripped.has_value());
  EXPECT_THAT(stripped->prefix, Eq("<|turn>model\n"));
  EXPECT_THAT(stripped->trailing_whitespace, IsEmpty());
}

TEST(StripTrailingClosedChannelsTest, SharedEndTagSelectsRightmostChannel) {
  std::vector<Channel> channels = {
      {"a", "<|channel>a\n", "<channel|>"},
      {"b", "<|channel>b\n", "<channel|>"},
  };
  // Earlier channel `a` is unclosed, while `b` is closed at the end: only `b`
  // should be stripped.
  auto partial = StripTrailingClosedChannels(
      "<|turn>model\n<|channel>a\nopen<|channel>b\n<channel|>", channels);
  ASSERT_TRUE(partial.has_value());
  EXPECT_THAT(partial->prefix, Eq("<|turn>model\n<|channel>a\nopen"));
  EXPECT_THAT(partial->trailing_whitespace, IsEmpty());

  // Two consecutive closed channels sharing an end tag are both stripped.
  auto both = StripTrailingClosedChannels(
      "<|turn>model\n<|channel>a\n<channel|><|channel>b\n<channel|>",
      channels);
  ASSERT_TRUE(both.has_value());
  EXPECT_THAT(both->prefix, Eq("<|turn>model\n"));
  EXPECT_THAT(both->trailing_whitespace, IsEmpty());
}

TEST(StripTrailingClosedChannelsTest, OverlappingAndIdenticalDelimiters) {
  // `start` is a prefix of `end`: stray end tag after non-channel text must not
  // match `start` inside the earlier `end`.
  std::vector<Channel> prefix_channels = {{"c", "<|>", "<|>end"}};
  EXPECT_FALSE(StripTrailingClosedChannels("prefix<|>a<|>end text <|>end",
                                           prefix_channels)
                   .has_value());
  auto closed_prefix =
      StripTrailingClosedChannels("prefix<|>a<|>end", prefix_channels);
  ASSERT_TRUE(closed_prefix.has_value());
  EXPECT_THAT(closed_prefix->prefix, Eq("prefix"));

  // `start == end`: closed pair followed by non-channel text and an unclosed
  // start tag must not strip.
  std::vector<Channel> same_channels = {{"c", "***", "***"}};
  EXPECT_FALSE(
      StripTrailingClosedChannels("prefix***a*** text ***", same_channels)
          .has_value());
  auto closed_same =
      StripTrailingClosedChannels("prefix***a***", same_channels);
  ASSERT_TRUE(closed_same.has_value());
  EXPECT_THAT(closed_same->prefix, Eq("prefix"));
}

TEST(StripTrailingClosedChannelsTest, WhitespaceOnlyEndDelimiter) {
  std::vector<Channel> newline_end = {{"thought", "Thought: ", "\n"}};
  auto stripped_empty =
      StripTrailingClosedChannels("model\nThought: \n", newline_end);
  ASSERT_TRUE(stripped_empty.has_value());
  EXPECT_THAT(stripped_empty->prefix, Eq("model\n"));
  EXPECT_THAT(stripped_empty->trailing_whitespace, IsEmpty());

  std::vector<Channel> shared_nl_end = {{"thought", "<think>\n", "\n\n"}};
  auto stripped_shared =
      StripTrailingClosedChannels("model\n<think>\n\n", shared_nl_end);
  ASSERT_TRUE(stripped_shared.has_value());
  EXPECT_THAT(stripped_shared->prefix, Eq("model\n"));
  EXPECT_THAT(stripped_shared->trailing_whitespace, IsEmpty());
}

TEST(StripTrailingClosedChannelsTest, EmptyInputsAndInvalidChannels) {
  std::vector<Channel> channels = {
      {"", "<think>", "</think>"},
      {"thought", "", "</think>"},
      {"thought", "<think>", ""},
      {"thought", "<|channel>thought\n", "<channel|>"},
  };
  EXPECT_FALSE(StripTrailingClosedChannels("", channels).has_value());
  EXPECT_FALSE(StripTrailingClosedChannels("  \n\t", channels).has_value());
  EXPECT_FALSE(StripTrailingClosedChannels("<|turn>model\n", {}).has_value());
  EXPECT_FALSE(
      StripTrailingClosedChannels("<|turn>model\n", channels).has_value());
  EXPECT_FALSE(
      StripTrailingClosedChannels("<think></think>", channels).has_value());
}

TEST(TryGetRefillTextAfterClosedChannelPromptTest, Gemma4ClosedThoughtPrompt) {
  std::vector<Channel> channels = {
      {"thought", "<|channel>thought\n", "<channel|>"}};
  const std::string old_base = "<|turn>user\nHi<turn|>\n";
  const std::string old_string =
      old_base + "<|turn>model\n<|channel>thought\n<channel|>";
  const std::string new_string = old_base + "<|turn>model\nHello!<turn|>\n";

  auto refill = TryGetRefillTextAfterClosedChannelPrompt(old_string, old_base,
                                                         new_string, channels);
  ASSERT_TRUE(refill.has_value());
  EXPECT_THAT(*refill, Eq("Hello!<turn|>\n"));
}

TEST(TryGetRefillTextAfterClosedChannelPromptTest,
     QwenClosedThoughtPromptStripsMatchingTrailingWhitespace) {
  std::vector<Channel> channels = {{"thought", "<think>\n", "\n</think>"}};
  const std::string old_base = "<|im_start|>user\nHi<|im_end|>\n";
  const std::string old_string =
      old_base + "<|im_start|>assistant\n<think>\n\n</think>\n\n";
  const std::string new_string =
      old_base + "<|im_start|>assistant\n\n\nHello!<|im_end|>\n";

  auto refill = TryGetRefillTextAfterClosedChannelPrompt(old_string, old_base,
                                                         new_string, channels);
  ASSERT_TRUE(refill.has_value());
  EXPECT_THAT(*refill, Eq("Hello!<|im_end|>\n"));
}

TEST(TryGetRefillTextAfterClosedChannelPromptTest,
     BestEffortRecoveryWhenTrailingWhitespaceOmitted) {
  std::vector<Channel> channels = {{"thought", "<think>\n", "\n</think>"}};
  const std::string old_base = "<|im_start|>user\nHi<|im_end|>\n";
  const std::string old_string =
      old_base + "<|im_start|>assistant\n<think>\n\n</think>\n\n";
  const std::string new_string =
      old_base + "<|im_start|>assistant\nHello!<|im_end|>\n";

  auto refill = TryGetRefillTextAfterClosedChannelPrompt(old_string, old_base,
                                                         new_string, channels);
  ASSERT_TRUE(refill.has_value());
  EXPECT_THAT(*refill, Eq("Hello!<|im_end|>\n"));
}

TEST(TryGetRefillTextAfterClosedChannelPromptTest,
     RejectsPreservedChannelBlock) {
  std::vector<Channel> gemma_channels = {
      {"thought", "<|channel>thought\n", "<channel|>"}};
  const std::string gemma_base = "<|turn>user\nHi<turn|>\n";
  const std::string gemma_old =
      gemma_base + "<|turn>model\n<|channel>thought\n<channel|>";
  const std::string gemma_new =
      gemma_base + "<|turn>model\n<|channel>thought\nnotes<channel|>Hello!";
  EXPECT_FALSE(TryGetRefillTextAfterClosedChannelPrompt(
                   gemma_old, gemma_base, gemma_new, gemma_channels)
                   .has_value());

  // Also reject when leading whitespace precedes a preserved channel block.
  std::vector<Channel> qwen_channels = {{"thought", "<think>\n", "\n</think>"}};
  const std::string qwen_base = "<|im_start|>user\nHi<|im_end|>\n";
  const std::string qwen_old =
      qwen_base + "<|im_start|>assistant\n<think>\n\n</think>\n\n";
  const std::string qwen_new =
      qwen_base + "<|im_start|>assistant\n  <think>\nnotes\n</think>\n\nHello!";
  EXPECT_FALSE(TryGetRefillTextAfterClosedChannelPrompt(qwen_old, qwen_base,
                                                        qwen_new, qwen_channels)
                   .has_value());
}

TEST(TryGetRefillTextAfterClosedChannelPromptTest,
     ReturnsNulloptOnMismatchedBasePrefixOrNonChannelPrompt) {
  std::vector<Channel> channels = {
      {"thought", "<|channel>thought\n", "<channel|>"}};
  const std::string old_base = "<|turn>user\nHi<turn|>\n";
  const std::string old_string =
      old_base + "<|turn>model\n<|channel>thought\n<channel|>";
  const std::string new_string = old_base + "<|turn>model\nHello!<turn|>\n";

  // `old_string` does not start with `old_base_string`.
  EXPECT_FALSE(
      TryGetRefillTextAfterClosedChannelPrompt(
          old_string, "<|turn>user\nOther<turn|>\n", new_string, channels)
          .has_value());

  // `new_string` does not start with `old_base_string`.
  EXPECT_FALSE(TryGetRefillTextAfterClosedChannelPrompt(
                   old_string, old_base,
                   "<|turn>user\nOther<turn|>\n<|turn>model\nHello!<turn|>\n",
                   channels)
                   .has_value());

  // Generation prompt does not end with a closed channel block.
  EXPECT_FALSE(TryGetRefillTextAfterClosedChannelPrompt(
                   old_base + "<|turn>model\n", old_base, new_string, channels)
                   .has_value());
  EXPECT_FALSE(TryGetRefillTextAfterClosedChannelPrompt(
                   old_base + "<|turn>model\n<|channel>thought\n", old_base,
                   new_string, channels)
                   .has_value());

  // `new_suffix` does not start with the stripped assistant turn prefix.
  EXPECT_FALSE(TryGetRefillTextAfterClosedChannelPrompt(
                   old_string, old_base,
                   old_base + "<|turn>assistant\nHello!<turn|>\n", channels)
                   .has_value());

  // No configured channels.
  EXPECT_FALSE(TryGetRefillTextAfterClosedChannelPrompt(old_string, old_base,
                                                        new_string, {})
                   .has_value());
}

}  // namespace
}  // namespace litert::lm
