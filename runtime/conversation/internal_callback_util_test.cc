// Copyright 2025 The ODML Authors.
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

#include "runtime/conversation/internal_callback_util.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/conversation/end_of_turn.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/config_registry.h"
#include "runtime/conversation/model_data_processor/gemma3_data_processor.h"
#include "runtime/conversation/model_data_processor/gemma3_data_processor_config.h"
#include "runtime/conversation/model_data_processor/generic_data_processor.h"
#include "runtime/conversation/model_data_processor/generic_data_processor_config.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/status_macros.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::status::StatusIs;

nlohmann::ordered_json TextMessage(absl::string_view text) {
  nlohmann::ordered_json message;
  message["role"] = "assistant";
  message["content"] = {{{"type", "text"}, {"text", text}}};
  return message;
}

nlohmann::ordered_json ChannelMessage(absl::string_view text,
                                      absl::string_view channel_name) {
  nlohmann::ordered_json message;
  message["role"] = "assistant";
  message["channels"] = {{channel_name, text}};
  if (channel_name == "thought") {
    message["reasoning_content"] = text;
  }
  return message;
}

// Returns a callback that appends content chunks to `output`, and on the end of
// the turn sets `done` and, if given, `end_of_turn`.
absl::AnyInvocable<void(absl::StatusOr<Message>)> CreateUserMessageCallback(
    std::vector<nlohmann::ordered_json>& output, bool& done,
    absl::Status& status, Message* end_of_turn = nullptr) {
  return [&, end_of_turn](absl::StatusOr<Message> message) {
    if (!message.ok()) {
      done = true;
      status = message.status();
      return;
    }
    if (IsEndOfTurnMessage(*message)) {
      done = true;
      if (end_of_turn != nullptr) {
        *end_of_turn = *std::move(message);
      }
    } else {
      output.push_back(*message);
    }
  };
}

class InternalCallbackTest : public testing::Test {
 protected:
  void SetUp() override {
    Gemma3DataProcessorConfig config;

    // Need a tool in the preface to trigger tool call parsing. The actual tool
    // definition is unimportant.
    JsonPreface preface{.tools = nlohmann::ordered_json::parse(R"json([{
                  "name": "tool_name",
                  "parameters": { "properties": { "x": { "type": "integer" } } }
                }])json")};
    ASSERT_OK_AND_ASSIGN(model_data_processor_,
                         Gemma3DataProcessor::Create(config, preface));

    processor_args_ = DataProcessorArguments();
  }

  std::unique_ptr<Gemma3DataProcessor> model_data_processor_;
  std::vector<nlohmann::ordered_json> output_;
  bool done_ = false;
  absl::Status status_;
  DataProcessorArguments processor_args_;
  std::vector<Channel> channels_;
};

TEST_F(InternalCallbackTest, OnDone) {
  Message end_of_turn;
  auto user_callback =
      CreateUserMessageCallback(output_, done_, status_, &end_of_turn);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kDone));

  EXPECT_THAT(output_, IsEmpty());
  EXPECT_TRUE(done_);
  EXPECT_OK(status_);
  EXPECT_EQ(end_of_turn,
            CreateEndOfTurnMessage(FinishReason::kStop, std::nullopt));
}

TEST_F(InternalCallbackTest, OnDoneWithExecutorStats) {
  Message end_of_turn;
  auto user_callback =
      CreateUserMessageCallback(output_, done_, status_, &end_of_turn);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));
  ExecutorStats stats{.module_name = "LLM"};
  stats.AccumulatePlainStep(absl::Microseconds(10));
  Responses done(TaskState::kDone);
  done.SetExecutorStats(stats);

  callback(Responses(TaskState::kProcessing, {"Hello"}));
  callback(std::move(done));

  EXPECT_THAT(output_, ElementsAre(TextMessage("Hello")));
  EXPECT_OK(status_);
  EXPECT_EQ(end_of_turn, CreateEndOfTurnMessage(FinishReason::kStop, stats));
}

TEST_F(InternalCallbackTest, OnError) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(absl::InternalError("error"));

  EXPECT_THAT(output_, IsEmpty());
  EXPECT_TRUE(done_);
  EXPECT_THAT(status_, StatusIs(absl::StatusCode::kInternal, "error"));
}

TEST_F(InternalCallbackTest, Text) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"this "}));
  callback(Responses(TaskState::kProcessing, {"is "}));
  callback(Responses(TaskState::kProcessing, {"some "}));
  callback(Responses(TaskState::kProcessing, {"text"}));

  EXPECT_THAT(output_, ElementsAre(TextMessage("this "), TextMessage("is "),
                                   TextMessage("some "), TextMessage("text")));
}

TEST_F(InternalCallbackTest, ToolCall) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_name"}));
  callback(Responses(TaskState::kProcessing, {"(x=1)"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));

  EXPECT_THAT(output_, ElementsAre(nlohmann::ordered_json::parse(R"json({
                "role": "assistant",
                "tool_calls": [
                  {
                    "type": "function",
                    "function": {
                      "name": "tool_name",
                      "arguments": {
                        "x": 1
                      }
                    }
                  }
                ]
              })json")));
}

TEST_F(InternalCallbackTest, ToolCallStreaming) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback),
                             /*cancel_callback=*/nullptr,
                             /*complete_message_callback=*/nullptr,
                             /*open_channel_name=*/std::nullopt,
                             /*return_error_on_max_tokens_reached=*/false,
                             /*stream_tool_calls=*/true);

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_name"}));
  callback(Responses(TaskState::kProcessing, {"(x=1)"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));

  EXPECT_THAT(output_, ElementsAre(ChannelMessage("tool_name", "tool_call"),
                                   ChannelMessage("(x=1)", "tool_call"),
                                   nlohmann::ordered_json::parse(R"json({
                              "role": "assistant",
                              "tool_calls": [
                                {
                                  "type": "function",
                                  "function": {
                                    "name": "tool_name",
                                    "arguments": {
                                      "x": 1
                                    }
                                  }
                                }
                              ]
                            })json")));
}

TEST_F(InternalCallbackTest, TextAndToolCall) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"this "}));
  callback(Responses(TaskState::kProcessing, {"is "}));
  callback(Responses(TaskState::kProcessing, {"some "}));
  callback(Responses(TaskState::kProcessing, {"text\n"}));
  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_name"}));
  callback(Responses(TaskState::kProcessing, {"(x=1)"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));

  EXPECT_THAT(output_, ElementsAre(TextMessage("this "), TextMessage("is "),
                                   TextMessage("some "), TextMessage("text\n"),
                                   nlohmann::ordered_json::parse(R"json({
                            "role": "assistant",
                            "tool_calls": [
                              {
                                "type": "function",
                                "function": {
                                  "name": "tool_name",
                                  "arguments": {
                                    "x": 1
                                  }
                                }
                              }
                            ]
                          })json")));
}

TEST_F(InternalCallbackTest, SplitCodeFenceStart) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```tool_"}));
  callback(Responses(TaskState::kProcessing, {"code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_name"}));
  callback(Responses(TaskState::kProcessing, {"(x=1)"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));

  EXPECT_THAT(output_, ElementsAre(nlohmann::ordered_json::parse(R"json({
                "role": "assistant",
                "tool_calls": [
                  {
                    "type": "function",
                    "function": {
                      "name": "tool_name",
                      "arguments": {
                        "x": 1
                      }
                    }
                  }
                ]
              })json")));
}

TEST_F(InternalCallbackTest, TextBeforeSplitCodeFenceStart) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"text```tool_"}));
  callback(Responses(TaskState::kProcessing, {"code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_name"}));
  callback(Responses(TaskState::kProcessing, {"(x=1)"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));

  EXPECT_THAT(output_, ElementsAre(TextMessage("text"),
                                   nlohmann::ordered_json::parse(R"json({
                "role": "assistant",
                "tool_calls": [
                  {
                    "type": "function",
                    "function": {
                      "name": "tool_name",
                      "arguments": {
                        "x": 1
                      }
                    }
                  }
                ]
              })json")));
}

TEST_F(InternalCallbackTest, ToolCallAfterSplitCodeFenceStart) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```"}));
  callback(Responses(TaskState::kProcessing, {"tool_code\ntool_name"}));
  callback(Responses(TaskState::kProcessing, {"(x=1)"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));

  EXPECT_THAT(output_, ElementsAre(nlohmann::ordered_json::parse(R"json({
                "role": "assistant",
                "tool_calls": [
                  {
                    "type": "function",
                    "function": {
                      "name": "tool_name",
                      "arguments": {
                        "x": 1
                      }
                    }
                  }
                ]
              })json")));
}

TEST_F(InternalCallbackTest, TextOnBothSidesOfCodeFenceStart) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"text```tool_code\ntool_name"}));
  callback(Responses(TaskState::kProcessing, {"(x=1)"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));

  EXPECT_THAT(output_, ElementsAre(TextMessage("text"),
                                   nlohmann::ordered_json::parse(R"json({
                "role": "assistant",
                "tool_calls": [
                  {
                    "type": "function",
                    "function": {
                      "name": "tool_name",
                      "arguments": {
                        "x": 1
                      }
                    }
                  }
                ]
              })json")));
}

TEST_F(InternalCallbackTest, SplitCodeFenceEnd) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_name(x=1)"}));
  callback(Responses(TaskState::kProcessing, {"\n`"}));
  callback(Responses(TaskState::kProcessing, {"``"}));

  EXPECT_THAT(output_, ElementsAre(nlohmann::ordered_json::parse(R"json({
                "role": "assistant",
                "tool_calls": [
                  {
                    "type": "function",
                    "function": {
                      "name": "tool_name",
                      "arguments": {
                        "x": 1
                      }
                    }
                  }
                ]
              })json")));
}

TEST_F(InternalCallbackTest, TextBeforeSplitCodeFenceEnd) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_name(x="}));
  callback(Responses(TaskState::kProcessing, {"1)\n``"}));
  callback(Responses(TaskState::kProcessing, {"`"}));

  EXPECT_THAT(output_, ElementsAre(nlohmann::ordered_json::parse(R"json({
                "role": "assistant",
                "tool_calls": [
                  {
                    "type": "function",
                    "function": {
                      "name": "tool_name",
                      "arguments": {
                        "x": 1
                      }
                    }
                  }
                ]
              })json")));
}

TEST_F(InternalCallbackTest, TextAfterSplitCodeFenceEnd) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_name(x=1)"}));
  callback(Responses(TaskState::kProcessing, {"\n`"}));
  callback(Responses(TaskState::kProcessing, {"``text"}));

  EXPECT_THAT(output_, ElementsAre(nlohmann::ordered_json::parse(R"json({
                            "role": "assistant",
                            "tool_calls": [
                              {
                                "type": "function",
                                "function": {
                                  "name": "tool_name",
                                  "arguments": {
                                    "x": 1
                                  }
                                }
                              }
                            ]
                          })json"),
                                   TextMessage("text")));
}

TEST_F(InternalCallbackTest, OnNextTextOnBothSidesOfSplitCodeFenceEnd) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_name(x="}));
  callback(Responses(TaskState::kProcessing, {"1)\n`"}));
  callback(Responses(TaskState::kProcessing, {"``text"}));

  EXPECT_THAT(output_, ElementsAre(nlohmann::ordered_json::parse(R"json({
                            "role": "assistant",
                            "tool_calls": [
                              {
                                "type": "function",
                                "function": {
                                  "name": "tool_name",
                                  "arguments": {
                                    "x": 1
                                  }
                                }
                              }
                            ]
                          })json"),
                                   TextMessage("text")));
}

TEST_F(InternalCallbackTest, ParallelToolCalls) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_a(x=1)\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_b(y='z')"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));

  EXPECT_THAT(output_, ElementsAre(nlohmann::ordered_json::parse(R"json(
                {
                  "role": "assistant",
                  "tool_calls": [
                    {
                      "type": "function",
                      "function": {
                        "name": "tool_a",
                        "arguments": {
                          "x": 1
                        }
                      }
                    },
                    {
                      "type": "function",
                      "function": {
                        "name": "tool_b",
                        "arguments": {
                          "y": "z"
                        }
                      }
                    }
                  ]
                }
                )json")));
}

TEST_F(InternalCallbackTest, TwoConsecutiveToolCodeBlocks) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_a(x=1)\n"}));
  callback(Responses(TaskState::kProcessing, {"``````tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_b(y='z')\n"}));
  callback(Responses(TaskState::kProcessing, {"```"}));

  EXPECT_THAT(output_, ElementsAre(nlohmann::ordered_json::parse(R"json({
                            "role": "assistant",
                            "tool_calls": [
                              {
                                "type": "function",
                                "function": {
                                  "name": "tool_a",
                                  "arguments": {
                                    "x": 1
                                  }
                                }
                              }
                            ]
                          })json"),
                                   nlohmann::ordered_json::parse(R"json({
                            "role": "assistant",
                            "tool_calls": [
                              {
                                "type": "function",
                                "function": {
                                  "name": "tool_b",
                                  "arguments": {
                                    "y": "z"
                                  }
                                }
                              }
                            ]
                          })json")));
}

TEST_F(InternalCallbackTest, IncompleteToolCodeBlock) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_name(x=1)"}));
  callback(Responses(TaskState::kDone));

  // The incomplete tool code block is sent to the callback as a text message.
  EXPECT_THAT(output_,
              ElementsAre(TextMessage("```tool_code\ntool_name(x=1)")));
}

TEST_F(InternalCallbackTest, WrongCodeFenceStart) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```tool\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_name(x=1)"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));
  callback(Responses(TaskState::kDone));

  EXPECT_THAT(output_, ElementsAre(TextMessage("```tool\n"),
                                   TextMessage("tool_name(x=1)"),
                                   TextMessage("\n"), TextMessage("```")));
}

TEST_F(InternalCallbackTest, WrongCodeFenceEnd) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_name(x=1)"}));
  callback(Responses(TaskState::kProcessing, {"\n``x"}));
  callback(Responses(TaskState::kDone));

  EXPECT_THAT(output_,
              ElementsAre(TextMessage("```tool_code\ntool_name(x=1)\n``x")));
}

TEST_F(InternalCallbackTest, InvalidFunctionCall) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"not a function call"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));

  EXPECT_TRUE(done_);
  EXPECT_THAT(status_, StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(InternalCallbackTest, NothingIsSentAfterAnError) {
  int num_calls = 0;
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             [&](absl::StatusOr<Message> message) {
                               ++num_calls;
                               status_ = message.status();
                             });

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"not a function call"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));
  callback(Responses(TaskState::kProcessing, {"more text"}));
  callback(Responses(TaskState::kDone));

  EXPECT_EQ(num_calls, 1);
  EXPECT_THAT(status_, StatusIs(absl::StatusCode::kInvalidArgument));
}

// Verifies that when the system flushes the `complete_message` (e.g. used for
// capturing history during `async=true` queries), tool call blocks aren't
// accidentally stripped out as raw channels before the message formatter can
// parse them into structured `tool_calls`.
TEST_F(InternalCallbackTest, ToolCallWithCompleteMessageCallback) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  Message final_message;
  bool final_done = false;
  auto complete_message_callback = [&](const Message& message) {
    final_message = message;
    final_done = true;
  };

  auto callback = CreateInternalCallback(
      *model_data_processor_, processor_args_, channels_,
      std::move(user_callback), /*cancel_callback=*/nullptr,
      std::move(complete_message_callback));

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"tool_name"}));
  callback(Responses(TaskState::kProcessing, {"(x=1)"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));
  callback(Responses(TaskState::kProcessing, {"some text"}));
  callback(Responses(TaskState::kDone));

  EXPECT_TRUE(final_done);
  EXPECT_THAT(final_message, testing::Eq(Message::parse(R"json({
                "role": "assistant",
                "content": [{"type": "text", "text": "some text"}],
                "tool_calls": [
                  {
                    "type": "function",
                    "function": {
                      "name": "tool_name",
                      "arguments": {
                        "x": 1
                      }
                    }
                  }
                ]
              })json")));
}

class InternalCallbackChannelTest : public testing::Test {
 protected:
  void SetUp() override {
    Gemma3DataProcessorConfig config;

    // Need a tool in the preface to trigger tool call parsing. The actual tool
    // definition is unimportant.
    JsonPreface preface{.tools = nlohmann::ordered_json::parse(R"json([{
                  "name": "tool_name",
                  "parameters": { "properties": { "x": { "type": "integer" } } }
                }])json")};
    ASSERT_OK_AND_ASSIGN(auto gemma3_processor,
                         Gemma3DataProcessor::Create(config, preface));

    channels_ = {{"thought", "<|channel>thought\n", "<channel|>"}};
    model_data_processor_ = std::move(gemma3_processor);

    processor_args_ = DataProcessorArguments();
  }

  std::unique_ptr<Gemma3DataProcessor> model_data_processor_;
  std::vector<nlohmann::ordered_json> output_;
  bool done_ = false;
  absl::Status status_;
  DataProcessorArguments processor_args_;
  std::vector<Channel> channels_;
};

TEST_F(InternalCallbackChannelTest, ChannelStream) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"<|channel>thought\n"}));
  callback(Responses(TaskState::kProcessing, {"I "}));
  callback(Responses(TaskState::kProcessing, {"am "}));
  callback(Responses(TaskState::kProcessing, {"thinking"}));
  callback(Responses(TaskState::kProcessing, {"<channel|>"}));

  EXPECT_THAT(output_, ElementsAre(ChannelMessage("I ", "thought"),
                                   ChannelMessage("am ", "thought"),
                                   ChannelMessage("thinking", "thought")));
}

TEST_F(InternalCallbackChannelTest, SplitChannelEnd) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"<|channel>thought\n"}));
  callback(Responses(TaskState::kProcessing, {"partial "}));
  callback(Responses(TaskState::kProcessing, {"<chan"}));
  callback(Responses(TaskState::kProcessing, {"nel|>"}));

  EXPECT_THAT(output_, ElementsAre(ChannelMessage("partial ", "thought")));
}

TEST_F(InternalCallbackChannelTest, ChannelAndText) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"some "}));
  callback(Responses(TaskState::kProcessing, {"text\n"}));
  callback(Responses(TaskState::kProcessing, {"<|chan"}));
  callback(Responses(TaskState::kProcessing, {"nel>thought\n"}));
  callback(Responses(TaskState::kProcessing, {"I "}));
  callback(Responses(TaskState::kProcessing, {"am "}));
  callback(Responses(TaskState::kProcessing, {"thinking"}));
  callback(Responses(TaskState::kProcessing, {"<channel|>"}));
  callback(Responses(TaskState::kProcessing, {" more text"}));

  EXPECT_THAT(output_, ElementsAre(TextMessage("some "), TextMessage("text\n"),
                                   ChannelMessage("I ", "thought"),
                                   ChannelMessage("am ", "thought"),
                                   ChannelMessage("thinking", "thought"),
                                   TextMessage(" more text")));
}

TEST_F(InternalCallbackChannelTest, IncompleteChannel) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"<|channel>thought\n"}));
  callback(Responses(TaskState::kProcessing, {"this is "}));
  callback(Responses(TaskState::kDone));

  EXPECT_THAT(output_, ElementsAre(ChannelMessage("this is ", "thought")));
}

TEST_F(InternalCallbackChannelTest, ChannelStreamWithCompleteMessageCallback) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  Message final_message;
  bool final_done = false;
  auto complete_message_callback = [&](const Message& message) {
    final_message = message;
    final_done = true;
  };

  auto callback = CreateInternalCallback(
      *model_data_processor_, processor_args_, channels_,
      std::move(user_callback), /*cancel_callback=*/nullptr,
      std::move(complete_message_callback));

  callback(Responses(TaskState::kProcessing, {"Hello"}));
  callback(Responses(TaskState::kProcessing, {"<|channel>thought\n"}));
  callback(Responses(TaskState::kProcessing, {"I am thinking"}));
  callback(Responses(TaskState::kProcessing, {"<channel|>"}));
  callback(Responses(TaskState::kProcessing, {" World!"}));
  callback(Responses(TaskState::kDone));

  EXPECT_TRUE(final_done);
  EXPECT_THAT(final_message, testing::Eq(Message::parse(R"json({
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello World!"}],
                "channels": {
                  "thought": "I am thinking"
                },
                "reasoning_content": "I am thinking"
              })json")));
}

TEST_F(InternalCallbackChannelTest,
       ChannelStreamUnclosedWithCompleteMessageCallback) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  Message final_message;
  bool final_done = false;
  auto complete_message_callback = [&](const Message& message) {
    final_message = message;
    final_done = true;
  };

  auto callback = CreateInternalCallback(
      *model_data_processor_, processor_args_, channels_,
      std::move(user_callback), /*cancel_callback=*/nullptr,
      std::move(complete_message_callback));

  callback(Responses(TaskState::kProcessing, {"<|channel>thought\n"}));
  callback(Responses(TaskState::kProcessing, {"I am thinking"}));
  callback(Responses(TaskState::kDone));

  EXPECT_TRUE(final_done);
  EXPECT_TRUE(final_message.contains("channels"));
  EXPECT_EQ(final_message["channels"]["thought"], "I am thinking");
  EXPECT_TRUE(final_message.contains("reasoning_content"));
  EXPECT_EQ(final_message["reasoning_content"], "I am thinking");
}

TEST_F(InternalCallbackChannelTest, OpenChannelAtStartNoEndTag) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback = CreateInternalCallback(
      *model_data_processor_, processor_args_, channels_,
      std::move(user_callback), /*cancel_callback=*/nullptr,
      /*complete_message_callback=*/nullptr, /*open_channel_name=*/"thought");

  callback(Responses(TaskState::kProcessing, {"I am thinking"}));
  callback(Responses(TaskState::kDone));

  EXPECT_THAT(output_, ElementsAre(ChannelMessage("I am thinking", "thought")));
}

TEST_F(InternalCallbackChannelTest, OpenChannelAtStartWithEndTag) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback = CreateInternalCallback(
      *model_data_processor_, processor_args_, channels_,
      std::move(user_callback), /*cancel_callback=*/nullptr,
      /*complete_message_callback=*/nullptr, /*open_channel_name=*/"thought");

  callback(Responses(TaskState::kProcessing, {"hmm<channel|>"}));
  callback(Responses(TaskState::kProcessing, {" world"}));
  callback(Responses(TaskState::kDone));

  EXPECT_THAT(output_, ElementsAre(ChannelMessage("hmm", "thought"),
                                   TextMessage(" world")));
}

TEST_F(InternalCallbackChannelTest,
       EmptyChannelSharedNewlineStreamingSplitChunks) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  Message final_message;
  bool final_done = false;
  auto complete_message_callback = [&](const Message& message) {
    final_message = message;
    final_done = true;
  };
  std::vector<Channel> qwen_channels = {{"thought", "<think>\n", "\n</think>"}};

  auto callback = CreateInternalCallback(
      *model_data_processor_, processor_args_, qwen_channels,
      std::move(user_callback), /*cancel_callback=*/nullptr,
      std::move(complete_message_callback));

  callback(Responses(TaskState::kProcessing, {"<think>\n"}));
  callback(Responses(TaskState::kProcessing, {"</"}));
  callback(Responses(TaskState::kProcessing, {"think>"}));
  callback(Responses(TaskState::kProcessing, {"\n\nTokyo"}));
  callback(Responses(TaskState::kDone));

  EXPECT_THAT(output_, ElementsAre(TextMessage("\n\nTokyo")));
  EXPECT_TRUE(final_done);
  EXPECT_EQ(final_message["content"][0]["text"], "\n\nTokyo");
  EXPECT_EQ(final_message["channels"]["thought"], "");
}

TEST_F(InternalCallbackChannelTest, EmptyChannelSharedNewlineOpenAtStart) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  Message final_message;
  bool final_done = false;
  auto complete_message_callback = [&](const Message& message) {
    final_message = message;
    final_done = true;
  };
  std::vector<Channel> qwen_channels = {{"thought", "<think>\n", "\n</think>"}};

  auto callback = CreateInternalCallback(
      *model_data_processor_, processor_args_, qwen_channels,
      std::move(user_callback), /*cancel_callback=*/nullptr,
      std::move(complete_message_callback), /*open_channel_name=*/"thought");

  callback(Responses(TaskState::kProcessing, {"</"}));
  callback(Responses(TaskState::kProcessing, {"think>\n\nTokyo"}));
  callback(Responses(TaskState::kDone));

  EXPECT_THAT(output_, ElementsAre(TextMessage("\n\nTokyo")));
  EXPECT_TRUE(final_done);
  EXPECT_EQ(final_message["content"][0]["text"], "\n\nTokyo");
  EXPECT_EQ(final_message["channels"]["thought"], "");
}

TEST_F(InternalCallbackChannelTest,
       SharedNewlinePartialPrefixThenThoughtContent) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  std::vector<Channel> qwen_channels = {{"thought", "<think>\n", "\n</think>"}};

  auto callback = CreateInternalCallback(
      *model_data_processor_, processor_args_, qwen_channels,
      std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"<think>\n"}));
  callback(Responses(TaskState::kProcessing, {"</"}));
  callback(Responses(TaskState::kProcessing, {"not_end\n</think>\n\nHi"}));
  callback(Responses(TaskState::kDone));

  EXPECT_THAT(output_, ElementsAre(ChannelMessage("</not_end", "thought"),
                                   TextMessage("\n\nHi")));
}

TEST_F(InternalCallbackChannelTest, SharedNewlinePartialPrefixThenDone) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  Message final_message;
  bool final_done = false;
  auto complete_message_callback = [&](const Message& message) {
    final_message = message;
    final_done = true;
  };
  std::vector<Channel> qwen_channels = {{"thought", "<think>\n", "\n</think>"}};

  auto callback = CreateInternalCallback(
      *model_data_processor_, processor_args_, qwen_channels,
      std::move(user_callback), /*cancel_callback=*/nullptr,
      std::move(complete_message_callback));

  callback(Responses(TaskState::kProcessing, {"<think>\n"}));
  callback(Responses(TaskState::kProcessing, {"</"}));
  callback(Responses(TaskState::kDone));

  EXPECT_THAT(output_, ElementsAre(ChannelMessage("</", "thought")));
  EXPECT_TRUE(final_done);
  EXPECT_EQ(final_message["channels"]["thought"], "</");
  EXPECT_EQ(final_message["reasoning_content"], "</");
}

TEST_F(InternalCallbackChannelTest, CustomReasoningChannelName) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  Message final_message;
  bool final_done = false;
  auto complete_message_callback = [&](const Message& message) {
    final_message = message;
    final_done = true;
  };

  std::vector<Channel> reasoning_channels = {
      {"reasoning", "<|channel>reasoning\n", "<channel|>",
       /*is_reasoning_channel=*/true}};

  auto callback = CreateInternalCallback(
      *model_data_processor_, processor_args_, reasoning_channels,
      std::move(user_callback), /*cancel_callback=*/nullptr,
      std::move(complete_message_callback));

  callback(Responses(TaskState::kProcessing, {"<|channel>reasoning\n"}));
  callback(Responses(TaskState::kProcessing, {"I am thinking"}));
  callback(Responses(TaskState::kDone));

  EXPECT_TRUE(final_done);
  EXPECT_TRUE(final_message.contains("channels"));
  EXPECT_EQ(final_message["channels"]["reasoning"], "I am thinking");
  EXPECT_TRUE(final_message.contains("reasoning_content"));
  EXPECT_EQ(final_message["reasoning_content"], "I am thinking");
}

// A tool call that fails to parse while streaming ends the turn with an error.
// Removing the thought channel from the complete text leaves an unclosed code
// fence that parses as plain text, so the complete message must not be
// recorded, and nothing more reaches the user callback.
TEST_F(InternalCallbackChannelTest, NoCompleteMessageAfterAnError) {
  int num_calls = 0;
  bool complete_called = false;
  auto callback = CreateInternalCallback(
      *model_data_processor_, processor_args_, channels_,
      [&](absl::StatusOr<Message> message) {
        ++num_calls;
        status_ = message.status();
      },
      /*cancel_callback=*/nullptr,
      [&](const Message& message) { complete_called = true; });

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"not a function call"}));
  callback(Responses(TaskState::kProcessing, {"<|channel>thought\nfoo"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));
  callback(Responses(TaskState::kDone));

  EXPECT_EQ(num_calls, 1);
  EXPECT_THAT(status_, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(complete_called);
}

// The first parse error can also come from the final flush in
// `SendCompleteMessage`: the check after the flush must see it and skip the
// complete message. To get there, the code fence end is a regex that the
// streaming scan, which looks for the literal text, never finds. The tool call
// stays buffered until the turn is done, and the flush is the first place it
// is parsed.
TEST_F(InternalCallbackChannelTest, NoCompleteMessageAfterAnErrorInFinalFlush) {
  Gemma3DataProcessorConfig config;
  config.escape_fence_strings = false;
  config.code_fence_end = "\n`{3}";
  JsonPreface preface{.tools = nlohmann::ordered_json::parse(R"json([{
                "name": "tool_name",
                "parameters": { "properties": { "x": { "type": "integer" } } }
              }])json")};
  ASSERT_OK_AND_ASSIGN(auto processor,
                       Gemma3DataProcessor::Create(config, preface));

  int num_calls = 0;
  bool complete_called = false;
  auto callback = CreateInternalCallback(
      *processor, processor_args_, channels_,
      [&](absl::StatusOr<Message> message) {
        ++num_calls;
        status_ = message.status();
      },
      /*cancel_callback=*/nullptr,
      [&](const Message& message) { complete_called = true; });

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"not a function call"}));
  callback(Responses(TaskState::kProcessing, {"<|channel>thought\nfoo"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));
  // Nothing was sent to the user callback while streaming.
  EXPECT_EQ(num_calls, 0);

  callback(Responses(TaskState::kDone));

  EXPECT_EQ(num_calls, 1);
  EXPECT_THAT(status_, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(complete_called);
}

TEST_F(InternalCallbackTest, MaxNumTokensReachedReturnsError) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  bool cancel_called = false;
  auto cancel_callback = [&]() { cancel_called = true; };
  bool complete_called = false;
  auto complete_message_callback = [&](const Message& message) {
    complete_called = true;
  };

  auto callback = CreateInternalCallback(
      *model_data_processor_, processor_args_, channels_,
      std::move(user_callback), std::move(cancel_callback),
      std::move(complete_message_callback), /*open_channel_name=*/std::nullopt,
      /*return_error_on_max_tokens_reached=*/true);

  callback(Responses(TaskState::kProcessing, {"Hello"}));
  callback(Responses(TaskState::kMaxNumTokensReached));

  EXPECT_TRUE(cancel_called);
  EXPECT_FALSE(complete_called);
  EXPECT_TRUE(done_);
  EXPECT_THAT(status_, StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(IsContextLimitReachedError(status_));
}

TEST_F(InternalCallbackTest, DependentTaskFailedCarriesPayloadUnlikeFailed) {
  {
    auto user_callback = CreateUserMessageCallback(output_, done_, status_);
    auto callback = CreateInternalCallback(
        *model_data_processor_, processor_args_, channels_,
        std::move(user_callback), /*cancel_callback=*/nullptr,
        /*complete_message_callback=*/[](const Message&) {},
        /*open_channel_name=*/std::nullopt);
    callback(Responses(TaskState::kDependentTaskFailed));
    EXPECT_TRUE(done_);
    EXPECT_THAT(status_, StatusIs(absl::StatusCode::kInternal));
    EXPECT_TRUE(IsDependentTaskFailedError(status_));
    EXPECT_FALSE(IsContextLimitReachedError(status_));
  }

  done_ = false;
  status_ = absl::OkStatus();
  {
    auto user_callback = CreateUserMessageCallback(output_, done_, status_);
    auto callback = CreateInternalCallback(
        *model_data_processor_, processor_args_, channels_,
        std::move(user_callback), /*cancel_callback=*/nullptr,
        /*complete_message_callback=*/[](const Message&) {},
        /*open_channel_name=*/std::nullopt);
    callback(Responses(TaskState::kFailed));
    EXPECT_TRUE(done_);
    EXPECT_THAT(status_, StatusIs(absl::StatusCode::kInternal));
    EXPECT_FALSE(IsDependentTaskFailedError(status_));
  }
}

TEST_F(InternalCallbackTest, MaxNumTokensReachedTreatedAsDoneWhenFlagIsFalse) {
  Message end_of_turn;
  auto user_callback =
      CreateUserMessageCallback(output_, done_, status_, &end_of_turn);
  bool cancel_called = false;
  auto cancel_callback = [&]() { cancel_called = true; };
  Message final_message;
  bool complete_called = false;
  auto complete_message_callback = [&](const Message& message) {
    final_message = message;
    complete_called = true;
  };

  auto callback = CreateInternalCallback(
      *model_data_processor_, processor_args_, channels_,
      std::move(user_callback), std::move(cancel_callback),
      std::move(complete_message_callback), /*open_channel_name=*/std::nullopt,
      /*return_error_on_max_tokens_reached=*/false);

  callback(Responses(TaskState::kProcessing, {"Hello"}));
  callback(Responses(TaskState::kMaxNumTokensReached));

  EXPECT_FALSE(cancel_called);
  EXPECT_TRUE(complete_called);
  EXPECT_TRUE(done_);
  EXPECT_OK(status_);
  EXPECT_THAT(final_message, testing::Eq(Message::parse(R"json({
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello"}]
              })json")));
  EXPECT_EQ(end_of_turn,
            CreateEndOfTurnMessage(FinishReason::kMaxTokens, std::nullopt));
}

TEST_F(InternalCallbackTest, EmptyToolCallFenceDoesNotEmitEmptyMessage) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {"```tool_code\n"}));
  callback(Responses(TaskState::kProcessing, {"\n```"}));
  callback(Responses(TaskState::kProcessing, {"Hello"}));
  callback(Responses(TaskState::kDone));

  EXPECT_THAT(output_, ElementsAre(TextMessage("Hello")));
  EXPECT_TRUE(done_);
  EXPECT_OK(status_);
}

TEST_F(InternalCallbackTest, WhitespaceOnlyTextChunkIsPreserved) {
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback =
      CreateInternalCallback(*model_data_processor_, processor_args_, channels_,
                             std::move(user_callback));

  callback(Responses(TaskState::kProcessing, {" "}));
  callback(Responses(TaskState::kProcessing, {"\n"}));
  callback(Responses(TaskState::kProcessing, {"Hello"}));
  callback(Responses(TaskState::kDone));

  EXPECT_THAT(output_, ElementsAre(TextMessage(" "), TextMessage("\n"),
                                   TextMessage("Hello")));
  EXPECT_TRUE(done_);
  EXPECT_OK(status_);
}

TEST_F(InternalCallbackTest,
       GenericTextContentConfigStreamsThoughtTextAndToolCallsCleanly) {
  JsonPreface preface;
  preface.tools = nlohmann::ordered_json::parse(R"json([{
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Get weather.",
      "parameters": {
        "type": "object",
        "properties": {"location": {"type": "string"}},
        "required": ["location"]
      }
    }
  }])json");
  GenericDataProcessorConfig config;
  config.tool_call_config.emplace();
  config.tool_call_config->set_fence_start("<|message_model|>");
  config.tool_call_config->set_fence_end("<|end_message|>");
  config.tool_call_config->mutable_json_syntax()->set_payload_marker(
      "<|content_invoke_tool_json|>");
  config.text_content_config.emplace();
  config.text_content_config->set_start("<|message_model|><|content_text|>");
  config.text_content_config->set_end("<|end_message|>");
  ASSERT_OK_AND_ASSIGN(auto processor,
                       GenericDataProcessor::Create(config, preface));
  std::vector<Channel> custom_channels = {
      {"thought", "<|message_model|><|content_thinking|>", "<|end_message|>",
       /*is_reasoning_channel=*/true}};

  Message final_message;
  bool complete_called = false;
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback = CreateInternalCallback(
      *processor, GenericDataProcessorArguments(), custom_channels,
      std::move(user_callback), /*cancel_callback=*/nullptr,
      [&](const Message& msg) {
        final_message = msg;
        complete_called = true;
      });

  // Stream a thinking segment, then a text segment with split delimiters, then
  // two parallel tool calls.
  const std::vector<std::string> chunks = {
      "<|message_model|>",
      "<|content_thinking|>",
      "Need ",
      "weather.",
      "<|end_message|>",
      "<|message_model|>",
      "<|content_",
      "text|>",
      "Checking ",
      "now.<|end_",
      "message|>",
      "<|message_model|>",
      "get_weather",
      "<|content_invoke_tool_json|>",
      R"({"name":"get_weather","args":{"location":"London"}})",
      "<|end_message|>",
      "<|message_model|>get_weather<|content_invoke_tool_json|>",
      R"({"name":"get_weather","args":{"location":"Paris"}}<|end_message|>)",
  };
  for (const std::string& chunk : chunks) {
    callback(Responses(TaskState::kProcessing, {chunk}));
  }
  callback(Responses(TaskState::kDone));

  EXPECT_TRUE(done_);
  EXPECT_OK(status_);
  EXPECT_TRUE(complete_called);
  EXPECT_THAT(
      output_,
      ElementsAre(
          ChannelMessage("Need ", "thought"),
          ChannelMessage("weather.", "thought"),
          TextMessage("Checking "),
          TextMessage("now."),
          Message::parse(R"json({
            "role": "assistant",
            "tool_calls": [{
              "type": "function",
              "function": {"name": "get_weather", "arguments": {"location": "London"}}
            }]
          })json"),
          Message::parse(R"json({
            "role": "assistant",
            "tool_calls": [{
              "type": "function",
              "function": {"name": "get_weather", "arguments": {"location": "Paris"}}
            }]
          })json")));
  EXPECT_EQ(final_message, Message::parse(R"json({
    "role": "assistant",
    "content": [{"type": "text", "text": "Checking now."}],
    "tool_calls": [
      {
        "type": "function",
        "function": {"name": "get_weather", "arguments": {"location": "London"}}
      },
      {
        "type": "function",
        "function": {"name": "get_weather", "arguments": {"location": "Paris"}}
      }
    ],
    "channels": {"thought": "Need weather."},
    "reasoning_content": "Need weather."
  })json"));
}

TEST_F(InternalCallbackTest,
       GenericTextContentConfigHandlesTruncatedTextSegmentOnDone) {
  GenericDataProcessorConfig config;
  config.text_content_config.emplace();
  config.text_content_config->set_start("<|message_model|><|content_text|>");
  config.text_content_config->set_end("<|end_message|>");
  ASSERT_OK_AND_ASSIGN(auto processor, GenericDataProcessor::Create(config));
  Message final_message;
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback = CreateInternalCallback(
      *processor, GenericDataProcessorArguments(), /*custom_channels=*/{},
      std::move(user_callback), /*cancel_callback=*/nullptr,
      [&](const Message& msg) { final_message = msg; });

  callback(
      Responses(TaskState::kProcessing, {"<|message_model|><|content_text|>"}));
  callback(Responses(TaskState::kProcessing, {"Partial answer"}));
  callback(Responses(TaskState::kDone));

  EXPECT_TRUE(done_);
  EXPECT_OK(status_);
  EXPECT_THAT(output_, ElementsAre(TextMessage("Partial answer")));
  EXPECT_EQ(final_message, Message::parse(R"json({
    "role": "assistant",
    "content": [{"type": "text", "text": "Partial answer"}]
  })json"));
}

TEST_F(InternalCallbackTest,
       GenericTextContentConfigPreservesNestedDelimitersVerbatim) {
  JsonPreface preface;
  preface.tools = nlohmann::ordered_json::parse(R"json([{
    "type": "function",
    "function": {"name": "echo"}
  }])json");
  GenericDataProcessorConfig config;
  config.text_content_config.emplace();
  config.text_content_config->set_start("<text>");
  config.text_content_config->set_end("</text>");
  config.tool_call_config.emplace();
  config.tool_call_config->set_fence_start("<tool_call>");
  config.tool_call_config->set_fence_end("</tool_call>");
  config.tool_call_config->mutable_json_syntax();
  ASSERT_OK_AND_ASSIGN(auto processor,
                       GenericDataProcessor::Create(config, preface));

  Message final_message;
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback = CreateInternalCallback(
      *processor, GenericDataProcessorArguments(), /*custom_channels=*/{},
      std::move(user_callback), /*cancel_callback=*/nullptr,
      [&](const Message& msg) { final_message = msg; });

  // Inside `<text>...</text>`, nested `<text>` and
  // `<tool_call>{bad}</tool_call>` must stream verbatim without stripping
  // `<text>` or triggering tool-call JSON parse errors, matching
  // `final_message`.
  callback(Responses(TaskState::kProcessing, {"<text>Keep <text> and "}));
  callback(Responses(TaskState::kProcessing,
                     {"<tool_call>{not json}</tool_call></text>"}));
  callback(Responses(TaskState::kDone));

  EXPECT_TRUE(done_);
  EXPECT_OK(status_);
  EXPECT_THAT(output_,
              ElementsAre(TextMessage("Keep <text> and "),
                          TextMessage("<tool_call>{not json}</tool_call>")));
  EXPECT_EQ(final_message, Message::parse(R"json({
    "role": "assistant",
    "content": [{
      "type": "text",
      "text": "Keep <text> and <tool_call>{not json}</tool_call>"
    }]
  })json"));
}

TEST_F(InternalCallbackTest,
       GenericTextContentConfigTruncatedTailPreservesNestedDelimiters) {
  JsonPreface preface;
  preface.tools = nlohmann::ordered_json::parse(R"json([{
    "type": "function",
    "function": {"name": "echo"}
  }])json");
  GenericDataProcessorConfig config;
  config.text_content_config.emplace();
  config.text_content_config->set_start("<text>");
  config.text_content_config->set_end("</text>");
  config.tool_call_config.emplace();
  config.tool_call_config->set_fence_start("<tool_call>");
  config.tool_call_config->set_fence_end("</tool_call>");
  config.tool_call_config->mutable_json_syntax();
  ASSERT_OK_AND_ASSIGN(auto processor,
                       GenericDataProcessor::Create(config, preface));

  Message final_message;
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback = CreateInternalCallback(
      *processor, GenericDataProcessorArguments(), /*custom_channels=*/{},
      std::move(user_callback), /*cancel_callback=*/nullptr,
      [&](const Message& msg) { final_message = msg; });

  // Hold back tail with a partial `</text>` overlap (`</te`), then end stream
  // so `SendCompleteMessage` flushes the remaining unclosed text verbatim.
  callback(Responses(TaskState::kProcessing,
                     {"<text>Tail <tool_call>{bad}</tool_call></te"}));
  callback(Responses(TaskState::kDone));

  EXPECT_TRUE(done_);
  EXPECT_OK(status_);
  EXPECT_THAT(output_,
              ElementsAre(TextMessage("Tail <tool_call>{bad}</tool_call>"),
                          TextMessage("</te")));
  EXPECT_EQ(final_message, Message::parse(R"json({
    "role": "assistant",
    "content": [{
      "type": "text",
      "text": "Tail <tool_call>{bad}</tool_call></te"
    }]
  })json"));
}

TEST_F(InternalCallbackTest,
       GenericTextContentConfigHandlesCrossChannelNestingWithSharedPrefix) {
  JsonPreface preface;
  preface.tools = nlohmann::ordered_json::parse(R"json([{
    "type": "function",
    "function": {
      "name": "echo",
      "parameters": {
        "type": "object",
        "properties": {"msg": {"type": "string"}}
      }
    }
  }])json");
  GenericDataProcessorConfig config;
  config.tool_call_config.emplace();
  config.tool_call_config->set_fence_start("<|message_model|>");
  config.tool_call_config->set_fence_end("<|end_message|>");
  config.tool_call_config->mutable_json_syntax()->set_payload_marker(
      "<|content_invoke_tool_json|>");
  config.text_content_config.emplace();
  config.text_content_config->set_start("<|message_model|><|content_text|>");
  config.text_content_config->set_end("<|end_message|>");
  ASSERT_OK_AND_ASSIGN(auto processor,
                       GenericDataProcessor::Create(config, preface));
  std::vector<Channel> custom_channels = {
      {"thought", "<|message_model|><|content_thinking|>", "<|end_message|>",
       /*is_reasoning_channel=*/true}};

  Message final_message;
  auto user_callback = CreateUserMessageCallback(output_, done_, status_);
  auto callback = CreateInternalCallback(
      *processor, GenericDataProcessorArguments(), custom_channels,
      std::move(user_callback), /*cancel_callback=*/nullptr,
      [&](const Message& msg) { final_message = msg; });

  // 1. Thought channel containing nested text and tool-call openers stays
  //    inside `thought`.
  // 2. Text segment containing nested text and tool-call openers stays
  //    verbatim in `content`.
  // 3. Tool call whose JSON string argument contains a nested text opener
  //    parses cleanly without splitting the tool block.
  const std::vector<std::string> chunks = {
      "<|message_model|><|content_thinking|>",
      "Plan: mention <|message_model|><|content_text|> and "
      "<|content_invoke_tool_json|>",
      "<|end_message|>",
      "<|message_model|><|content_text|>",
      "Literal <|message_model|><|content_text|> and "
      "<|message_model|>echo<|content_invoke_tool_json|>{bad}",
      "<|end_message|>",
      "<|message_model|>echo<|content_invoke_tool_json|>",
      R"({"name":"echo","args":{"msg":"nested <|message_model|><|content_text|> ok"}})",
      "<|end_message|>",
  };
  for (const std::string& chunk : chunks) {
    callback(Responses(TaskState::kProcessing, {chunk}));
  }
  callback(Responses(TaskState::kDone));

  EXPECT_TRUE(done_);
  EXPECT_OK(status_);
  EXPECT_THAT(
      output_,
      ElementsAre(
          ChannelMessage("Plan: mention <|message_model|><|content_text|> and "
                         "<|content_invoke_tool_json|>",
                         "thought"),
          TextMessage(
              "Literal <|message_model|><|content_text|> and "
              "<|message_model|>echo<|content_invoke_tool_json|>{bad}"),
          Message::parse(R"json({
            "role": "assistant",
            "tool_calls": [{
              "type": "function",
              "function": {
                "name": "echo",
                "arguments": {
                  "msg": "nested <|message_model|><|content_text|> ok"
                }
              }
            }]
          })json")));
  EXPECT_EQ(final_message, Message::parse(R"json({
    "role": "assistant",
    "content": [{
      "type": "text",
      "text": "Literal <|message_model|><|content_text|> and <|message_model|>echo<|content_invoke_tool_json|>{bad}"
    }],
    "tool_calls": [{
      "type": "function",
      "function": {
        "name": "echo",
        "arguments": {"msg": "nested <|message_model|><|content_text|> ok"}
      }
    }],
    "channels": {
      "thought": "Plan: mention <|message_model|><|content_text|> and <|content_invoke_tool_json|>"
    },
    "reasoning_content": "Plan: mention <|message_model|><|content_text|> and <|content_invoke_tool_json|>"
  })json"));
}

}  // namespace
}  // namespace litert::lm
