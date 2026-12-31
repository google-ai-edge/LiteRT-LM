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

#include <filesystem>  // NOLINT: Required for runfiles paths.
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/prompt_template.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "support/tokenizer/huggingface_tokenizer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep
#include "google/protobuf/text_format.h"  // from @com_google_protobuf

namespace litert::lm {
namespace {

using ::litert::support::HuggingFaceTokenizer;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::IsSupersetOf;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

std::filesystem::path ModelDir() {
  constexpr char kModelDir[] =
      "litert_lm/models/nemochonk/";
  return std::filesystem::path(::testing::SrcDir()) / kModelDir;
}

class TekkenV15Test : public ::testing::Test {
 protected:
  void SetUp() override {
    const std::filesystem::path path =
        ModelDir() / "testdata/tekken_v15_tokenizer.json";
    ASSERT_OK_AND_ASSIGN(tokenizer_,
                         HuggingFaceTokenizer::CreateFromFile(path.string()));
  }

  std::unique_ptr<HuggingFaceTokenizer> tokenizer_;
};

class NemoChonkMetadataTest : public TekkenV15Test {
 protected:
  void SetUp() override {
    TekkenV15Test::SetUp();
    std::ifstream file(ModelDir() / "LlmMetadataProto.pbtext");
    ASSERT_TRUE(file.is_open());
    const std::string contents((std::istreambuf_iterator<char>(file)),
                               std::istreambuf_iterator<char>());
    ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(contents, &metadata_));
  }

  proto::LlmMetadata metadata_;
};

TEST_F(NemoChonkMetadataTest, ResolvesTekkenV15TokensAndReasoningChannel) {
  EXPECT_TRUE(metadata_.supports_thinking());
  EXPECT_FALSE(metadata_.supports_function_calling());
  EXPECT_TRUE(metadata_.llm_model_type().has_generic_model());
  EXPECT_THAT(tokenizer_->TokenToId(metadata_.start_token().token_str()),
              IsOkAndHolds(1));
  ASSERT_EQ(metadata_.stop_tokens_size(), 1);
  EXPECT_THAT(tokenizer_->TokenToId(metadata_.stop_tokens(0).token_str()),
              IsOkAndHolds(2));
  EXPECT_THAT(tokenizer_->TokenToId(metadata_.pad_token().token_str()),
              IsOkAndHolds(11));
  ASSERT_EQ(metadata_.channels_size(), 1);
  const proto::Channel& channel = metadata_.channels(0);
  EXPECT_EQ(channel.channel_name(), "thought");
  EXPECT_TRUE(channel.is_reasoning_channel());
  EXPECT_THAT(tokenizer_->TokenToId(channel.start()), IsOkAndHolds(34));
  EXPECT_THAT(tokenizer_->TokenToId(channel.end()), IsOkAndHolds(35));
}

TEST_F(NemoChonkMetadataTest, TekkenV15RoundTripsRenderedConversation) {
  PromptTemplate prompt(metadata_.jinja_prompt_template());
  PromptTemplateInput input;
  input.messages = nlohmann::ordered_json::parse(R"json([
    {"role":"system", "content":"Be concise."},
    {"role":"user", "content":[{"type":"text", "text":"Café\t東京\n  🌍?"}]},
    {"role":"assistant", "reasoning_content":"Check.", "content":"Yes."}
  ])json");
  input.extra_context = {{"preserve_thinking", true}};

  ASSERT_OK_AND_ASSIGN(const std::string rendered, prompt.Apply(input));
  const std::string text = metadata_.start_token().token_str() + rendered;
  ASSERT_OK_AND_ASSIGN(const std::vector<int> ids,
                       tokenizer_->TextToTokenIds(text));

  EXPECT_EQ(text,
            "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]"
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
            "[INST]Café\t東京\n  🌍?[/INST][THINK]Check.[/THINK]Yes.</s>");
  EXPECT_THAT(ids, IsSupersetOf({1, 17, 18, 36, 37, 3, 4, 34, 35, 2}));
  EXPECT_THAT(ids, Contains(305));  // UTF-8 merge for é.
  EXPECT_THAT(tokenizer_->TokenIdsToText(ids), IsOkAndHolds(text));
  // The reasoning delimiters are non-control tokens. They must reach the
  // channel parser even when the runtime strips control tokens.
  EXPECT_THAT(tokenizer_->TokenIdsToText(ids, /*skip_special_tokens=*/true),
              IsOkAndHolds("Be concise.{\"reasoning_effort\": \"high\"}"
                           "Café\t東京\n  🌍?[THINK]Check.[/THINK]Yes."));
}

TEST_F(NemoChonkMetadataTest,
       ThinkingContentPartsRequireAssistantAndPreserveThinking) {
  PromptTemplate prompt(metadata_.jinja_prompt_template());
  PromptTemplateInput input;
  input.messages = nlohmann::ordered_json::parse(R"json([
    {"role":"system", "content":[{"type":"thinking", "thinking":"sys"}, {"type":"text", "text":"S"}]},
    {"role":"user", "content":[{"type":"thinking", "thinking":"usr"}, {"type":"text", "text":"U"}]},
    {"role":"assistant", "content":[{"type":"thinking", "thinking":"asst"}, {"type":"text", "text":"A"}]},
    {"role":"tool", "content":[{"type":"thinking", "thinking":"tl"}, {"type":"text", "text":"T"}]}
  ])json");

  EXPECT_THAT(
      prompt.Apply(input),
      IsOkAndHolds(
          "[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]"
          "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
          "[INST]U[/INST]A</s>[TOOL_RESULTS][/TOOL_RESULTS]"
          "[TOOL_RESULTS]T[/TOOL_RESULTS]"));

  input.extra_context = {{"preserve_thinking", true}};
  EXPECT_THAT(
      prompt.Apply(input),
      IsOkAndHolds(
          "[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]"
          "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
          "[INST]U[/INST][THINK]asst[/THINK]A</s>"
          "[TOOL_RESULTS][/TOOL_RESULTS][TOOL_RESULTS]T[/TOOL_RESULTS]"));
}

TEST_F(NemoChonkMetadataTest, DistinguishesBracketedUserTextFromDelimiters) {
  PromptTemplate prompt(metadata_.jinja_prompt_template());
  PromptTemplateInput input;
  input.messages = nlohmann::ordered_json::parse(R"json([
    {"role":"user", "content":"Explain [INSTRUCTIONS] and [/INSTRUCTIONS]."}
  ])json");

  ASSERT_OK_AND_ASSIGN(const std::string rendered, prompt.Apply(input));
  ASSERT_OK_AND_ASSIGN(const std::vector<int> ids,
                       tokenizer_->TextToTokenIds(rendered));

  EXPECT_THAT(ids, Contains(3).Times(1));
  EXPECT_THAT(ids, Contains(4).Times(1));
  EXPECT_THAT(tokenizer_->TokenIdsToText(ids), IsOkAndHolds(rendered));
  EXPECT_THAT(tokenizer_->TokenIdsToText(ids, /*skip_special_tokens=*/true),
              IsOkAndHolds("{\"reasoning_effort\": \"high\"}"
                           "Explain [INSTRUCTIONS] and [/INSTRUCTIONS]."));
}

TEST_F(TekkenV15Test, RoundTripsAdjacentMarkersEmbeddedInText) {
  const std::string text = "abc[/INST][SYSTEM_PROMPT]abc";

  ASSERT_OK_AND_ASSIGN(const std::vector<int> ids,
                       tokenizer_->TextToTokenIds(text));

  EXPECT_THAT(ids, ElementsAre(137, 296, 4, 17, 137, 296));
  EXPECT_THAT(tokenizer_->TokenIdsToText(ids), IsOkAndHolds(text));
}

TEST_F(NemoChonkMetadataTest, RejectsUnsupportedReasoningEffort) {
  PromptTemplate prompt(metadata_.jinja_prompt_template());
  PromptTemplateInput input;
  input.extra_context = {{"reasoning_effort", "invalid"}};

  EXPECT_THAT(prompt.Apply(input),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Unexpected reasoning_effort invalid")));
}

TEST_F(NemoChonkMetadataTest, RejectsUnsupportedRole) {
  PromptTemplate prompt(metadata_.jinja_prompt_template());
  PromptTemplateInput input;
  input.messages = nlohmann::ordered_json::array({{{"role", "unknown"}}});

  EXPECT_THAT(prompt.Apply(input),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Unsupported role: unknown")));
}

TEST_F(TekkenV15Test, HonorsMergeRanksAndPreTokenizationBetweenControlTokens) {
  const std::string text =
      "[AVAILABLE_TOOLS][/AVAILABLE_TOOLS]"
      "[TOOL_CALLS]abc[ARGS]abcx</s>"
      "[TOOL_RESULTS]a1[/TOOL_RESULTS]";

  ASSERT_OK_AND_ASSIGN(const std::vector<int> ids,
                       tokenizer_->TextToTokenIds(text));

  // BPE ranks follow 40 special IDs. `bc` (rank 256) beats `ab` (257), then
  // `bcx` (259) merges. The letter/digit split prevents `a1` (258) merging.
  EXPECT_THAT(ids,
              ElementsAre(5, 6, 9, 137, 296, 32, 137, 299, 2, 7, 137, 89, 8));
  EXPECT_THAT(tokenizer_->TokenIdsToText(ids), IsOkAndHolds(text));
  EXPECT_THAT(tokenizer_->TokenIdsToText(ids, /*skip_special_tokens=*/true),
              IsOkAndHolds("abcabcxa1"));
}

TEST_F(TekkenV15Test, GroupsDigitsFromTheRightAndKeepsTrailingWhitespace) {
  const std::string text = "1234567\r\n  ";

  ASSERT_OK_AND_ASSIGN(const std::vector<int> ids,
                       tokenizer_->TextToTokenIds(text));

  // The lookahead forces 1|234|567 even though `12` has a lower merge rank.
  EXPECT_THAT(ids, ElementsAre(89, 302, 304, 53, 50, 72, 72));
  EXPECT_THAT(tokenizer_->TokenIdsToText(ids), IsOkAndHolds(text));
}

TEST_F(TekkenV15Test, EmptyTextDoesNotInsertSpecialTokens) {
  ASSERT_OK_AND_ASSIGN(const std::vector<int> ids,
                       tokenizer_->TextToTokenIds(""));

  EXPECT_THAT(ids, IsEmpty());
  EXPECT_THAT(tokenizer_->TokenIdsToText(ids), IsOkAndHolds(""));
}

}  // namespace
}  // namespace litert::lm
