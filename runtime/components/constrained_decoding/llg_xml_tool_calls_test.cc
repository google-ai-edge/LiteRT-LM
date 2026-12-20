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

#include "runtime/components/constrained_decoding/llg_xml_tool_calls.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/constrained_decoding/bitmap.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/llg_constraint_config.h"
#include "runtime/components/constrained_decoding/llg_constraint_provider.h"
#include "runtime/components/constrained_decoding/llguidance_schema_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {
namespace {

using Tokenizer = ::litert::support::Tokenizer;
using TokenizerType = ::litert::support::TokenizerType;
using TokenIds = ::litert::support::TokenIds;

// Byte-level tokenizer with LFM3-style single-token XML/channel markers.
class XmlTestTokenizer : public Tokenizer {
 public:
  static constexpr int kPadId = 0;
  static constexpr int kEosId = 1;
  static constexpr int kToolCallStartId = 300;
  static constexpr int kToolCallEndId = 301;
  static constexpr int kThinkStartId = 302;
  static constexpr int kThinkEndId = 303;
  static constexpr int kVocabSize = 310;

  XmlTestTokenizer() {
    for (int i = 2; i < 128; ++i) {
      std::string s(1, static_cast<char>(i));
      vocab_[s] = i;
      id_to_piece_[i] = s;
    }
    AddToken("<pad>", kPadId);
    AddToken("<|im_end|>", kEosId);
    AddToken("<tool_call>", kToolCallStartId);
    AddToken("</tool_call>", kToolCallEndId);
    AddToken("<think>", kThinkStartId);
    AddToken("</think>", kThinkEndId);
  }

  TokenizerType GetTokenizerType() const override {
    return TokenizerType::kHuggingFace;
  }

  absl::StatusOr<TokenIds> TextToTokenIds(absl::string_view text) override {
    TokenIds ids;
    absl::string_view rem = text;
    while (!rem.empty()) {
      int best_len = 0;
      int best_id = -1;
      for (int len = static_cast<int>(std::min<size_t>(rem.size(), 16));
           len >= 1; --len) {
        auto it = vocab_.find(std::string(rem.substr(0, len)));
        if (it != vocab_.end()) {
          best_len = len;
          best_id = it->second;
          break;
        }
      }
      if (best_id < 0) {
        return absl::InternalError(absl::StrCat("Cannot tokenize: ", rem));
      }
      ids.push_back(best_id);
      rem.remove_prefix(best_len);
    }
    return ids;
  }

  absl::StatusOr<int> TokenToId(absl::string_view token) override {
    auto it = vocab_.find(std::string(token));
    if (it == vocab_.end()) {
      return absl::NotFoundError(absl::StrCat("Not found: ", token));
    }
    return it->second;
  }

  absl::StatusOr<std::string> TokenIdsToText(
      absl::Span<const int> ids, bool /*skip_special_tokens*/) override {
    std::string out;
    for (int id : ids) {
      auto it = id_to_piece_.find(id);
      if (it != id_to_piece_.end()) {
        absl::StrAppend(&out, it->second);
      }
    }
    return out;
  }

  std::vector<std::string> GetTokens() const override {
    std::vector<std::string> tokens(kVocabSize);
    for (int i = 0; i < kVocabSize; ++i) {
      auto it = id_to_piece_.find(i);
      tokens[i] = it != id_to_piece_.end() ? it->second
                                           : absl::StrCat("<unused_", i, ">");
    }
    return tokens;
  }

  int GetVocabSize() const override { return kVocabSize; }

 private:
  void AddToken(const std::string& text, int id) {
    vocab_[text] = id;
    id_to_piece_[id] = text;
  }

  absl::flat_hash_map<std::string, int> vocab_;
  absl::flat_hash_map<int, std::string> id_to_piece_;
};

class LlgXmlToolCallsTest : public testing::Test {
 protected:
  void SetUp() override {
    auto sp_provider = CreateLlgToolCallConstraintProvider(
        &tokenizer_, {{XmlTestTokenizer::kEosId}}, "<|im_end|>",
        {"<tool_call>", "</tool_call>", "<think>", "</think>"});
    ASSERT_TRUE(sp_provider.ok()) << sp_provider.status();
    special_provider_ = std::move(*sp_provider);

    auto plain_provider = CreateLlgToolCallConstraintProvider(
        &tokenizer_, {{XmlTestTokenizer::kEosId}}, "<|im_end|>",
        {"<think>", "</think>"});
    ASSERT_TRUE(plain_provider.ok()) << plain_provider.status();
    plain_provider_ = std::move(*plain_provider);
  }

  std::unique_ptr<Constraint> BuildConstraint(
      const nlohmann::ordered_json& tools, const LlgConstraintsOptions& opts,
      bool use_special_provider = true) {
    auto grammar = CreateLarkGrammarForXmlToolCalls(tools, opts);
    EXPECT_TRUE(grammar.ok()) << grammar.status();
    if (!grammar.ok()) return nullptr;
    auto& provider = use_special_provider ? special_provider_ : plain_provider_;
    auto c = provider->CreateConstraint(LlGuidanceConstraintArg{
        .constraint_type = LlgConstraintType::kLark,
        .constraint_string = *grammar,
    });
    EXPECT_TRUE(c.ok()) << c.status() << "\nGrammar:\n" << *grammar;
    return c.ok() ? std::move(*c) : nullptr;
  }

  bool MatchesFull(Constraint& constraint, absl::string_view text) {
    auto tokens_or = tokenizer_.TextToTokenIds(text);
    EXPECT_TRUE(tokens_or.ok()) << tokens_or.status();
    if (!tokens_or.ok()) return false;
    std::unique_ptr<Constraint::State> state = constraint.Start();
    for (int tok : *tokens_or) {
      auto bm = constraint.ComputeBitmap(*state);
      if (!bm.ok() || !(*bm)->Get(tok)) {
        return false;
      }
      auto next = constraint.ComputeNext(*state, tok);
      if (!next.ok()) return false;
      state = std::move(*next);
    }
    auto eos_bm = constraint.ComputeBitmap(*state);
    return eos_bm.ok() && (*eos_bm)->Get(XmlTestTokenizer::kEosId);
  }

  LlgConstraintsOptions SpecialOptions(LlgConstraintMode mode) {
    LlgConstraintsOptions opts;
    opts.funcall_format = FuncallFormat::kXml;
    opts.constraint_mode = mode;
    opts.code_fence_start = "<tool_call>";
    opts.code_fence_end = "</tool_call>";
    opts.use_special_token_fences = true;
    opts.channel_start = "<think>";
    opts.channel_end = "</think>";
    return opts;
  }

  nlohmann::ordered_json WeatherAndOrderTools() {
    return nlohmann::ordered_json::parse(R"json([
      {
        "name": "get_weather",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
          },
          "required": ["location"]
        }
      },
      {
        "name": "create_order",
        "parameters": {
          "type": "object",
          "properties": {
            "item": {"type": "string"},
            "quantity": {"type": "integer"},
            "price": {"type": "number"},
            "express": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "postal_code": {"type": "string"}
          },
          "required": ["item", "quantity", "price", "express", "tags", "postal_code"]
        }
      }
    ])json");
  }

  XmlTestTokenizer tokenizer_;
  std::unique_ptr<ConstraintProvider> special_provider_;
  std::unique_ptr<ConstraintProvider> plain_provider_;
};

TEST_F(LlgXmlToolCallsTest, AutoAllowsTextToolCallsParallelAndThinking) {
  auto c = BuildConstraint(
      WeatherAndOrderTools(),
      SpecialOptions(LlgConstraintMode::kTextAndOrFunctionCalls));
  ASSERT_NE(c, nullptr);

  EXPECT_TRUE(MatchesFull(*c, "The capital of France is Paris."));
  EXPECT_TRUE(MatchesFull(*c,
                          "<think>Need Tokyo weather.</think>\n"
                          "<tool_call>\n<function=get_weather>\n"
                          "<parameter=location>\nTokyo\n</parameter>\n"
                          "<parameter=unit>\ncelsius\n</parameter>\n"
                          "</function>\n</tool_call>"));
  // Optional parameter before required parameter is also accepted.
  EXPECT_TRUE(MatchesFull(*c,
                          "<tool_call><function=get_weather>"
                          "<parameter=unit>fahrenheit</parameter>"
                          "<parameter=location>Boston</parameter>"
                          "</function></tool_call>"));
  // Parallel calls across two <tool_call> blocks.
  EXPECT_TRUE(MatchesFull(*c,
                          "<tool_call>\n<function=get_weather>\n<parameter="
                          "location>Paris</parameter>\n"
                          "</function>\n</tool_call>\n"
                          "<tool_call>\n<function=get_weather>\n<parameter="
                          "location>Tokyo</parameter>\n"
                          "</function>\n</tool_call>"));
  // Invalid function name inside <tool_call> is rejected.
  EXPECT_FALSE(
      MatchesFull(*c,
                  "<tool_call><function=unknown_tool><parameter=x>1</parameter>"
                  "</function></tool_call>"));
  // Invalid enum value is rejected.
  EXPECT_FALSE(MatchesFull(*c,
                           "<tool_call><function=get_weather>"
                           "<parameter=location>Tokyo</parameter>"
                           "<parameter=unit>kelvin</parameter>"
                           "</function></tool_call>"));
}

TEST_F(LlgXmlToolCallsTest, RequiredRejectsPlainTextAndEnforcesValidCall) {
  auto c = BuildConstraint(
      WeatherAndOrderTools(),
      SpecialOptions(LlgConstraintMode::kFunctionCallsRequired));
  ASSERT_NE(c, nullptr);

  EXPECT_FALSE(MatchesFull(*c, "The capital of France is Paris."));
  EXPECT_FALSE(MatchesFull(*c, "<think>Just thinking.</think>No tool call."));
  EXPECT_TRUE(MatchesFull(*c,
                          "<think>Calling weather.</think>\n"
                          "<tool_call>\n<function=get_weather>\n"
                          "<parameter=location>Seattle</parameter>\n"
                          "</function>\n</tool_call>"));
}

TEST_F(LlgXmlToolCallsTest, NoneRejectsToolCalls) {
  auto c = BuildConstraint(WeatherAndOrderTools(),
                           SpecialOptions(LlgConstraintMode::kTextOnly));
  ASSERT_NE(c, nullptr);

  EXPECT_TRUE(MatchesFull(*c, "The capital of France is Paris."));
  EXPECT_TRUE(MatchesFull(*c, "<think>Direct answer.</think>Paris."));
  EXPECT_FALSE(MatchesFull(
      *c,
      "<tool_call><function=get_weather><parameter=location>Paris</parameter>"
      "</function></tool_call>"));
}

TEST_F(LlgXmlToolCallsTest, EnforcesTypesLeadingZeroAndRejectsWrongCaseParam) {
  auto c = BuildConstraint(
      WeatherAndOrderTools(),
      SpecialOptions(LlgConstraintMode::kFunctionCallsRequired));
  ASSERT_NE(c, nullptr);

  // Exact typed arguments including leading-zero postal_code string.
  EXPECT_TRUE(
      MatchesFull(*c,
                  "<tool_call>\n<function=create_order>\n"
                  "<parameter=item>\nCeramic Mug\n</parameter>\n"
                  "<parameter=quantity>\n3\n</parameter>\n"
                  "<parameter=price>\n19.5\n</parameter>\n"
                  "<parameter=express>\ntrue\n</parameter>\n"
                  "<parameter=tags>\n[\"gift\", \"fragile\"]\n</parameter>\n"
                  "<parameter=postal_code>\n02139\n</parameter>\n"
                  "</function>\n</tool_call>"));

  // Wrong-case parameter name ("Tags" instead of "tags") must be rejected.
  EXPECT_FALSE(
      MatchesFull(*c,
                  "<tool_call>\n<function=create_order>\n"
                  "<parameter=item>Ceramic Mug</parameter>\n"
                  "<parameter=quantity>3</parameter>\n"
                  "<parameter=price>19.5</parameter>\n"
                  "<parameter=express>true</parameter>\n"
                  "<parameter=Tags>[\"gift\", \"fragile\"]</parameter>\n"
                  "<parameter=postal_code>02139</parameter>\n"
                  "</function>\n</tool_call>"));

  // Float for integer parameter must be rejected.
  EXPECT_FALSE(MatchesFull(*c,
                           "<tool_call><function=create_order>"
                           "<parameter=item>Mug</parameter>"
                           "<parameter=quantity>3.5</parameter>"
                           "<parameter=price>19.5</parameter>"
                           "<parameter=express>true</parameter>"
                           "<parameter=tags>[\"gift\"]</parameter>"
                           "<parameter=postal_code>02139</parameter>"
                           "</function></tool_call>"));

  // Non-boolean for boolean parameter must be rejected.
  EXPECT_FALSE(MatchesFull(*c,
                           "<tool_call><function=create_order>"
                           "<parameter=item>Mug</parameter>"
                           "<parameter=quantity>3</parameter>"
                           "<parameter=price>19.5</parameter>"
                           "<parameter=express>yes</parameter>"
                           "<parameter=tags>[\"gift\"]</parameter>"
                           "<parameter=postal_code>02139</parameter>"
                           "</function></tool_call>"));
}

TEST_F(LlgXmlToolCallsTest, AllowedFunctionNamesRestrictsTools) {
  auto opts = SpecialOptions(LlgConstraintMode::kFunctionCallsRequired);
  opts.allowed_function_names = {"get_weather"};
  auto c = BuildConstraint(WeatherAndOrderTools(), opts);
  ASSERT_NE(c, nullptr);

  EXPECT_TRUE(MatchesFull(
      *c,
      "<tool_call><function=get_weather><parameter=location>NYC</parameter>"
      "</function></tool_call>"));
  EXPECT_FALSE(MatchesFull(
      *c,
      "<tool_call><function=create_order>"
      "<parameter=item>Mug</parameter><parameter=quantity>1</parameter>"
      "<parameter=price>5</parameter><parameter=express>false</parameter>"
      "<parameter=tags>[]</parameter><parameter=postal_code>02139</parameter>"
      "</function></tool_call>"));

  opts.allowed_function_names = {"nonexistent"};
  auto err = CreateLarkGrammarForXmlToolCalls(WeatherAndOrderTools(), opts);
  EXPECT_EQ(err.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST_F(LlgXmlToolCallsTest, PlainTextFencesModeWorks) {
  LlgConstraintsOptions opts;
  opts.funcall_format = FuncallFormat::kXml;
  opts.constraint_mode = LlgConstraintMode::kTextAndOrFunctionCalls;
  opts.code_fence_start = "<tool_call>";
  opts.code_fence_end = "</tool_call>";
  opts.use_special_token_fences = false;

  auto c = BuildConstraint(WeatherAndOrderTools(), opts,
                           /*use_special_provider=*/false);
  ASSERT_NE(c, nullptr);

  EXPECT_TRUE(MatchesFull(*c, "Hello world."));
  EXPECT_TRUE(MatchesFull(
      *c,
      "Checking weather now.\n<tool_call><function=get_weather>"
      "<parameter=location>Paris</parameter></function></tool_call>"));
  EXPECT_FALSE(
      MatchesFull(*c,
                  "<tool_call><function=bad_fn><parameter=x>1</parameter>"
                  "</function></tool_call>"));
}

TEST_F(LlgXmlToolCallsTest, BlocksClosingDelimiterBreakoutInStringsAndEnums) {
  auto opts = SpecialOptions(LlgConstraintMode::kFunctionCallsRequired);
  auto c = BuildConstraint(WeatherAndOrderTools(), opts);
  ASSERT_NE(c, nullptr);

  // Closing XML delimiters must not appear inside a raw string parameter body.
  EXPECT_FALSE(MatchesFull(*c,
                           "<tool_call><function=get_weather>"
                           "<parameter=location>NYC</function>extra</parameter>"
                           "</function></tool_call>"));
  EXPECT_FALSE(
      MatchesFull(*c,
                  "<tool_call><function=get_weather>"
                  "<parameter=location>NYC</tool_call>extra</parameter>"
                  "</function></tool_call>"));

  // String enums containing </function> or fence_end must be rejected.
  nlohmann::ordered_json bad_enum_fn = nlohmann::ordered_json::parse(R"json([
    {
      "name": "ping",
      "parameters": {
        "type": "object",
        "properties": {"v": {"type": "string", "enum": ["a</function>b"]}},
        "required": ["v"]
      }
    }
  ])json");
  EXPECT_EQ(CreateLarkGrammarForXmlToolCalls(bad_enum_fn, opts).status().code(),
            absl::StatusCode::kInvalidArgument);

  nlohmann::ordered_json bad_enum_fence = nlohmann::ordered_json::parse(R"json([
    {
      "name": "ping",
      "parameters": {
        "type": "object",
        "properties": {"v": {"type": "string", "enum": ["a</tool_call>b"]}},
        "required": ["v"]
      }
    }
  ])json");
  EXPECT_EQ(
      CreateLarkGrammarForXmlToolCalls(bad_enum_fence, opts).status().code(),
      absl::StatusCode::kInvalidArgument);
}

TEST_F(LlgXmlToolCallsTest, RejectsInvalidSpecialTokenFences) {
  auto opts = SpecialOptions(LlgConstraintMode::kFunctionCallsRequired);
  opts.code_fence_start = "<tool_call> | /evil/";
  EXPECT_EQ(CreateLarkGrammarForXmlToolCalls(WeatherAndOrderTools(), opts)
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);

  opts.code_fence_start = "<tool_call>";
  opts.code_fence_end = "plain_end";
  EXPECT_EQ(CreateLarkGrammarForXmlToolCalls(WeatherAndOrderTools(), opts)
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace litert::lm
