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

#include "runtime/conversation/model_data_processor/lfm2_data_processor.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "nlohmann/json_fwd.hpp"  // from @nlohmann_json
#include "runtime/components/constrained_decoding/bitmap.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/tool_choice.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/lfm2_data_processor_config.h"
#include "runtime/engine/io_types.h"
#include "runtime/util/test_utils.h"  // NOLINT
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {
namespace {

using json = nlohmann::ordered_json;
using ::testing::ElementsAre;

MATCHER_P(HasInputText, text_input, "") {
  if (!std::holds_alternative<InputText>(arg)) {
    return false;
  }
  auto text_bytes = std::get<InputText>(arg).GetRawTextString();
  auto expected_bytes = text_input->GetRawTextString();
  if (!text_bytes.ok() || !expected_bytes.ok()) {
    return false;
  }
  return text_bytes.value() == expected_bytes.value();
}

TEST(Lfm2DataProcessorTest, ToInputDataVector) {
  ASSERT_OK_AND_ASSIGN(auto processor,
                       Lfm2DataProcessor::Create(Lfm2DataProcessorConfig{}));
  const std::string rendered_template_prompt =
      "<|im_start|>user\ntest "
      "prompt<|im_end|>\n<|im_start|>assistant\ntest "
      "response<|im_end|>\n";
  const nlohmann::ordered_json messages = {
      {"role", "user"},
      {"content", "test prompt"},
      {"role", "assistant"},
      {"content", "test response"},
  };
  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      processor->ToInputDataVector(rendered_template_prompt, messages, {}));

  InputText expected_text(
      "<|im_start|>user\ntest "
      "prompt<|im_end|>\n<|im_start|>assistant\ntest "
      "response<|im_end|>\n");
  EXPECT_THAT(input_data, ElementsAre(HasInputText(&expected_text)));
}

TEST(Lfm2DataProcessorTest, ToMessageDefault) {
  ASSERT_OK_AND_ASSIGN(auto processor,
                       Lfm2DataProcessor::Create(Lfm2DataProcessorConfig{}));

  ASSERT_OK_AND_ASSIGN(
      const Message message,
      processor->ToMessage(Responses(TaskState::kProcessing, {"test response"}),
                           std::monostate{}));

  EXPECT_EQ(
      message,
      json({{"role", "assistant"},
            {"content", {{{"type", "text"}, {"text", "test response"}}}}}));
}

TEST(Lfm2DataProcessorTest, ToMessageWithToolCallAndText) {
  JsonPreface preface;
  preface.tools = nlohmann::ordered_json::array();
  preface.tools.push_back(json{
      {"type", "function"}, {"function", {{"name", "get_candidate_status"}}}});
  ASSERT_OK_AND_ASSIGN(auto processor, Lfm2DataProcessor::Create(
                                           Lfm2DataProcessorConfig{}, preface));

  ASSERT_OK_AND_ASSIGN(
      const Message message,
      processor->ToMessage(
          Responses(
              TaskState::kProcessing,
              {"<|tool_call_start|>[get_candidate_status(candidate_id=\"12345\""
               ")]<|tool_call_end|>Checking candidate status."}),
          std::monostate{}));

  EXPECT_EQ(message, nlohmann::ordered_json::parse(R"json({
              "role": "assistant",
              "content": [
                {
                  "type": "text",
                  "text": "Checking candidate status."
                }
              ],
              "tool_calls": [
                {
                  "type": "function",
                  "function": {
                    "name": "get_candidate_status",
                    "arguments": {
                      "candidate_id": "12345"
                    }
                  }
                }
              ]
            })json"));
}

TEST(Lfm2DataProcessorTest, ToMessageWithToolCallOnly) {
  JsonPreface preface;
  preface.tools = nlohmann::ordered_json::array();
  preface.tools.push_back(json{
      {"type", "function"}, {"function", {{"name", "get_candidate_status"}}}});
  ASSERT_OK_AND_ASSIGN(auto processor, Lfm2DataProcessor::Create(
                                           Lfm2DataProcessorConfig{}, preface));

  ASSERT_OK_AND_ASSIGN(
      const Message message,
      processor->ToMessage(
          Responses(
              TaskState::kProcessing,
              {"<|tool_call_start|>[get_candidate_status(candidate_id=\"12345\""
               ")]<|tool_call_end|>"}),
          std::monostate{}));

  EXPECT_EQ(message, nlohmann::ordered_json::parse(R"json({
              "role": "assistant",
              "tool_calls": [
                {
                  "type": "function",
                  "function": {
                    "name": "get_candidate_status",
                    "arguments": {
                      "candidate_id": "12345"
                    }
                  }
                }
              ]
            })json"));
}

TEST(Lfm2DataProcessorTest, ToMessageWithParallelToolCalls) {
  JsonPreface preface;
  preface.tools = nlohmann::ordered_json::array();
  preface.tools.push_back(
      json{{"type", "function"}, {"function", {{"name", "get_weather"}}}});
  ASSERT_OK_AND_ASSIGN(auto processor, Lfm2DataProcessor::Create(
                                           Lfm2DataProcessorConfig{}, preface));

  ASSERT_OK_AND_ASSIGN(
      const Message message,
      processor->ToMessage(
          Responses(TaskState::kProcessing,
                    {"<|tool_call_start|>[get_weather(location=\"London\"), "
                     "get_weather(location=\"Paris\")]<|tool_call_end|>"}),
          std::monostate{}));

  EXPECT_EQ(message, nlohmann::ordered_json::parse(R"json({
              "role": "assistant",
              "tool_calls": [
                {
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "arguments": {
                      "location": "London"
                    }
                  }
                },
                {
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "arguments": {
                      "location": "Paris"
                    }
                  }
                }
              ]
            })json"));
}

TEST(Lfm2DataProcessorTest, CodeFence) {
  ASSERT_OK_AND_ASSIGN(auto processor,
                       Lfm2DataProcessor::Create(Lfm2DataProcessorConfig{}));
  EXPECT_EQ(processor->CodeFenceStart(), "<|tool_call_start|>");
  EXPECT_EQ(processor->CodeFenceEnd(), "<|tool_call_end|>");
}

class SimpleLfm2Tokenizer : public ::litert::support::Tokenizer {
 public:
  static constexpr int kEosId = 1;
  static constexpr int kVocabSize = 310;

  SimpleLfm2Tokenizer() {
    for (int i = 2; i < 128; ++i) {
      std::string s(1, static_cast<char>(i));
      vocab_[s] = i;
      id_to_piece_[i] = s;
    }
    Add("<pad>", 0);
    Add("<|im_end|>", kEosId);
    Add("<|tool_call_start|>", 300);
    Add("<|tool_call_end|>", 301);
    Add("<think>", 302);
    Add("</think>", 303);
  }

  ::litert::support::TokenizerType GetTokenizerType() const override {
    return ::litert::support::TokenizerType::kHuggingFace;
  }

  absl::StatusOr<::litert::support::TokenIds> TextToTokenIds(
      absl::string_view text) override {
    ::litert::support::TokenIds ids;
    absl::string_view rem = text;
    while (!rem.empty()) {
      int best_len = 0;
      int best_id = -1;
      for (int len = static_cast<int>(std::min<size_t>(rem.size(), 24));
           len >= 1; --len) {
        auto it = vocab_.find(std::string(rem.substr(0, len)));
        if (it != vocab_.end()) {
          best_len = len;
          best_id = it->second;
          break;
        }
      }
      if (best_id < 0) return absl::InternalError("Cannot tokenize");
      ids.push_back(best_id);
      rem.remove_prefix(best_len);
    }
    return ids;
  }

  absl::StatusOr<int> TokenToId(absl::string_view token) override {
    auto it = vocab_.find(std::string(token));
    if (it == vocab_.end()) return absl::NotFoundError("not found");
    return it->second;
  }

  absl::StatusOr<std::string> TokenIdsToText(
      absl::Span<const int> ids, bool /*skip_special_tokens*/) override {
    std::string out;
    for (int id : ids) {
      auto it = id_to_piece_.find(id);
      if (it != id_to_piece_.end()) out.append(it->second);
    }
    return out;
  }

  std::vector<std::string> GetTokens() const override {
    std::vector<std::string> out(kVocabSize);
    for (int i = 0; i < kVocabSize; ++i) {
      auto it = id_to_piece_.find(i);
      out[i] = it != id_to_piece_.end() ? it->second
                                        : "<u" + std::to_string(i) + ">";
    }
    return out;
  }

  int GetVocabSize() const override { return kVocabSize; }

 private:
  void Add(const std::string& t, int id) {
    vocab_[t] = id;
    id_to_piece_[id] = t;
  }
  std::unordered_map<std::string, int> vocab_;
  std::unordered_map<int, std::string> id_to_piece_;
};

bool Lfm2ConstraintAccepts(SimpleLfm2Tokenizer& tokenizer,
                           Constraint& constraint, absl::string_view text) {
  auto ids = tokenizer.TextToTokenIds(text);
  if (!ids.ok()) return false;
  auto state = constraint.Start();
  for (int tok : *ids) {
    auto bm = constraint.ComputeBitmap(*state);
    if (!bm.ok() || !(*bm)->Get(tok)) return false;
    auto next = constraint.ComputeNext(*state, tok);
    if (!next.ok()) return false;
    state = std::move(*next);
  }
  auto eos_bm = constraint.ComputeBitmap(*state);
  return eos_bm.ok() && (*eos_bm)->Get(SimpleLfm2Tokenizer::kEosId);
}

TEST(Lfm2DataProcessorTest, ConstrainedDecodingRequiresTokenizer) {
  EXPECT_THAT(Lfm2DataProcessor::Create(Lfm2DataProcessorConfig{},
                                        /*preface=*/std::nullopt,
                                        /*tokenizer=*/nullptr,
                                        /*stop_token_ids=*/{},
                                        /*enable_constrained_decoding=*/true),
              testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Lfm2DataProcessorTest, CreateConstraintBracketedPythonicToolCalls) {
  SimpleLfm2Tokenizer tokenizer;
  Lfm2DataProcessorConfig cfg;
  cfg.channel_start = "<think>";
  cfg.channel_end = "</think>";

  const json tools = json::parse(R"json([
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"}
          },
          "required": ["location"]
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "create_order",
        "parameters": {
          "type": "object",
          "properties": {
            "item": {"type": "string"},
            "quantity": {"type": "integer"},
            "express": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "postal_code": {"type": "string"}
          },
          "required": ["item", "quantity", "express", "tags", "postal_code"]
        }
      }
    }
  ])json");

  ASSERT_OK_AND_ASSIGN(
      auto processor,
      Lfm2DataProcessor::Create(cfg, JsonPreface{.tools = tools}, &tokenizer,
                                {{SimpleLfm2Tokenizer::kEosId}},
                                /*enable_constrained_decoding=*/true));

  // Auto accepts text, parallel calls, and thinking prefix.
  ASSERT_OK_AND_ASSIGN(auto auto_c, processor->CreateConstraint(tools));
  ASSERT_NE(auto_c, nullptr);
  EXPECT_TRUE(Lfm2ConstraintAccepts(tokenizer, *auto_c, "Paris."));
  EXPECT_TRUE(Lfm2ConstraintAccepts(
      tokenizer, *auto_c,
      R"(<think>Checking both.</think><|tool_call_start|>[get_weather(location="Paris"), get_weather(location="Tokyo")]<|tool_call_end|>)"));
  EXPECT_TRUE(Lfm2ConstraintAccepts(
      tokenizer, *auto_c,
      R"(<|tool_call_start|>[create_order(item="Mug", quantity=3, express=True, tags=["gift"], postal_code="02139")]<|tool_call_end|>)"));
  // Rejects wrong-case parameter name ("Tags" vs "tags").
  EXPECT_FALSE(Lfm2ConstraintAccepts(
      tokenizer, *auto_c,
      R"(<|tool_call_start|>[create_order(item="Mug", quantity=3, express=True, Tags=["gift"], postal_code="02139")]<|tool_call_end|>)"));

  // Required rejects plain text and enforces tool call.
  ASSERT_OK_AND_ASSIGN(
      auto req_c,
      processor->CreateConstraint(tools, ToolChoice{ToolChoice::Required{}}));
  ASSERT_NE(req_c, nullptr);
  EXPECT_FALSE(Lfm2ConstraintAccepts(tokenizer, *req_c, "Paris."));
  EXPECT_TRUE(Lfm2ConstraintAccepts(
      tokenizer, *req_c,
      R"(<think>Calling.</think><|tool_call_start|>[get_weather(location="Boston")]<|tool_call_end|>)"));

  // ForcedFunction restricts to the requested tool.
  ASSERT_OK_AND_ASSIGN(
      auto forced_c,
      processor->CreateConstraint(
          tools, ToolChoice{ToolChoice::ForcedFunction{"get_weather"}}));
  ASSERT_NE(forced_c, nullptr);
  EXPECT_TRUE(Lfm2ConstraintAccepts(
      tokenizer, *forced_c,
      R"(<|tool_call_start|>[get_weather(location="Boston")]<|tool_call_end|>)"));
  EXPECT_FALSE(Lfm2ConstraintAccepts(
      tokenizer, *forced_c,
      R"(<|tool_call_start|>[create_order(item="Mug", quantity=1, express=False, tags=[], postal_code="02139")]<|tool_call_end|>)"));

  // None rejects tool calls.
  ASSERT_OK_AND_ASSIGN(auto none_c, processor->CreateConstraint(
                                        tools, ToolChoice{ToolChoice::None{}}));
  ASSERT_NE(none_c, nullptr);
  EXPECT_TRUE(Lfm2ConstraintAccepts(tokenizer, *none_c, "Paris."));
  EXPECT_FALSE(Lfm2ConstraintAccepts(
      tokenizer, *none_c,
      R"(<|tool_call_start|>[get_weather(location="Boston")]<|tool_call_end|>)"));
}

}  // namespace
}  // namespace litert::lm
