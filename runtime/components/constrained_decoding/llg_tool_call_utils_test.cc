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

#include "runtime/components/constrained_decoding/llg_tool_call_utils.h"

#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/constrained_decoding/llguidance_schema_utils.h"

namespace litert::lm {
namespace {

using ::testing::ElementsAre;

TEST(LlgToolCallUtilsTest, ExtractToolProperties_NoParameters) {
  nlohmann::ordered_json tool = nlohmann::ordered_json::parse(R"json({
    "name": "get_time"
  })json");

  std::vector<std::string> tool_blocks;
  std::vector<std::string> required_props;
  std::vector<std::string> optional_props;

  ToolFormatConfig config = {
      .pair_separator = ":",
      .rule_suffix = "_args",
      .start_wrap = "",
      .end_wrap = "",
      .generate_value_rule = [](const nlohmann::ordered_json&, bool,
                                absl::string_view, std::vector<std::string>&) {
        return std::string("value");
      }};

  EXPECT_TRUE(ExtractToolProperties(tool, "get_time", config, tool_blocks,
                                    required_props, optional_props)
                  .ok());

  EXPECT_TRUE(tool_blocks.empty());
  EXPECT_TRUE(required_props.empty());
  EXPECT_TRUE(optional_props.empty());
}

TEST(LlgToolCallUtilsTest, ExtractToolProperties_WithProperties) {
  nlohmann::ordered_json tool = nlohmann::ordered_json::parse(R"json({
    "name": "get_weather",
    "parameters": {
      "type": "object",
      "properties": {
        "location": { "type": "string" },
        "unit": { "type": "string" }
      },
      "required": ["location"]
    }
  })json");

  std::vector<std::string> tool_blocks;
  std::vector<std::string> required_props;
  std::vector<std::string> optional_props;

  ToolFormatConfig config = {
      .pair_separator = ":",
      .rule_suffix = "-args",
      .start_wrap = "{",
      .end_wrap = "}",
      .generate_value_rule = [](const nlohmann::ordered_json&, bool is_req,
                                absl::string_view, std::vector<std::string>&) {
        return std::string(is_req ? "req_val" : "opt_val");
      }};

  EXPECT_TRUE(ExtractToolProperties(tool, "get_weather", config, tool_blocks,
                                    required_props, optional_props)
                  .ok());

  EXPECT_THAT(tool_blocks,
              ElementsAre(R"(get_weather-req-location: "location" ":" req_val)",
                          R"(get_weather-opt-unit: "unit" ":" opt_val)"));
  EXPECT_THAT(required_props, ElementsAre("location"));
  EXPECT_THAT(optional_props, ElementsAre("unit"));
}

TEST(LlgToolCallUtilsTest,
     ExtractToolProperties_IgnoresMissingAndDuplicateRequired) {
  ToolFormatConfig config = {
      .pair_separator = ":",
      .rule_suffix = "-args",
      .start_wrap = "{",
      .end_wrap = "}",
      .generate_value_rule = [](const nlohmann::ordered_json&, bool is_req,
                                absl::string_view, std::vector<std::string>&) {
        return std::string(is_req ? "req_val" : "opt_val");
      }};

  {
    nlohmann::ordered_json tool = nlohmann::ordered_json::parse(R"json({
      "name": "no_props",
      "parameters": {
        "type": "object",
        "required": ["missing"]
      }
    })json");
    std::vector<std::string> tool_blocks;
    std::vector<std::string> required_props;
    std::vector<std::string> optional_props;
    EXPECT_TRUE(ExtractToolProperties(tool, "no_props", config, tool_blocks,
                                      required_props, optional_props)
                    .ok());
    EXPECT_TRUE(tool_blocks.empty());
    EXPECT_TRUE(required_props.empty());
    EXPECT_TRUE(optional_props.empty());
  }

  {
    nlohmann::ordered_json tool = nlohmann::ordered_json::parse(R"json({
      "name": "dup_req",
      "parameters": {
        "type": "object",
        "properties": {
          "a": { "type": "string" },
          "b": { "type": "integer" }
        },
        "required": ["a", "missing", "a"]
      }
    })json");
    std::vector<std::string> tool_blocks;
    std::vector<std::string> required_props;
    std::vector<std::string> optional_props;
    EXPECT_TRUE(ExtractToolProperties(tool, "dup_req", config, tool_blocks,
                                      required_props, optional_props)
                    .ok());
    EXPECT_THAT(tool_blocks,
                ElementsAre(R"(dup_req-req-a: "a" ":" req_val)",
                            R"(dup_req-opt-b: "b" ":" opt_val)"));
    EXPECT_THAT(required_props, ElementsAre("a"));
    EXPECT_THAT(optional_props, ElementsAre("b"));
  }
}

TEST(LlgToolCallUtilsTest, AppendRequiredProperties) {
  std::vector<std::string> required_props = {"a", "b"};
  std::vector<std::string> sequence;

  AppendRequiredProperties(required_props, "test", sequence);

  EXPECT_THAT(sequence, ElementsAre("test-req-a", "\",\"", "test-req-b"));
}

TEST(LlgToolCallUtilsTest, AppendOptionalProperties) {
  std::vector<std::string> optional_props = {"c", "d"};
  std::vector<std::string> tool_blocks;
  std::vector<std::string> sequence;

  AppendOptionalProperties(optional_props, "test", tool_blocks, sequence);

  EXPECT_THAT(sequence, ElementsAre("test-optional"));
  EXPECT_THAT(
      tool_blocks,
      ElementsAre(
          R"(test-optional: "" | (test-opt-c | test-opt-d) ("," (test-opt-c | test-opt-d))*)"));

  // When required properties already populate `sequence`, optional properties
  // are prefixed with a leading comma.
  std::vector<std::string> tool_blocks_after_req;
  std::vector<std::string> sequence_with_req = {"test-req-a"};
  AppendOptionalProperties(optional_props, "test", tool_blocks_after_req,
                           sequence_with_req);
  EXPECT_THAT(sequence_with_req, ElementsAre("test-req-a", "test-optional"));
  EXPECT_THAT(
      tool_blocks_after_req,
      ElementsAre(
          R"(test-optional: "," test-opt-c test-optional | "," test-opt-d test-optional | "")"));
}

TEST(LlgToolCallUtilsTest, IsNamedLarkSpecialToken) {
  EXPECT_TRUE(IsNamedLarkSpecialToken("<|channel>"));
  EXPECT_TRUE(IsNamedLarkSpecialToken("<channel|>"));
  EXPECT_FALSE(IsNamedLarkSpecialToken(""));
  EXPECT_FALSE(IsNamedLarkSpecialToken("<>"));
  EXPECT_FALSE(IsNamedLarkSpecialToken("channel"));
  EXPECT_FALSE(IsNamedLarkSpecialToken("<|channel> | /(.|\\n)*/"));
  EXPECT_FALSE(IsNamedLarkSpecialToken("<|channel\n>"));
  EXPECT_FALSE(IsNamedLarkSpecialToken("<|a<b>|>"));
  // LLGuidance's `<[...]>` syntax compiles to wildcard / token ranges rather
  // than a named special token.
  EXPECT_FALSE(IsNamedLarkSpecialToken("<[*]>"));
  EXPECT_FALSE(IsNamedLarkSpecialToken("<[0-256000]>"));
}

TEST(LlgToolCallUtilsTest, GetTextOnlyBlock) {
  LlgConstraintsOptions options;
  options.code_fence_start = "<|tool_call>";

  auto block = GetTextOnlyBlock(options);
  ASSERT_TRUE(block.ok());
  EXPECT_THAT(*block, testing::HasSubstr(R"(SAFE_TEXT : /\s{0,2}\S(.|\n)*/)"));
  // The fence is escaped, so it matches literally.
  EXPECT_THAT(*block,
              testing::HasSubstr(R"(/(.|\n)*<\|tool_call>(.|\n)*/)"));

  options.channel_start = "<|channel>";
  options.channel_end = "<[*]>";
  EXPECT_EQ(GetTextOnlyBlock(options).status().code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(LlgToolCallUtilsTest, GetStartRule) {
  LlgConstraintsOptions options;
  auto rule = GetStartRule(options, "SAFE_TEXT");
  ASSERT_TRUE(rule.ok());
  EXPECT_EQ(*rule, "start: SAFE_TEXT\n");

  // Both channel tokens are needed.
  options.channel_start = "<|channel>";
  rule = GetStartRule(options, "SAFE_TEXT");
  ASSERT_TRUE(rule.ok());
  EXPECT_EQ(*rule, "start: SAFE_TEXT\n");

  options.channel_end = "<channel|>";
  rule = GetStartRule(options, "SAFE_TEXT");
  ASSERT_TRUE(rule.ok());
  EXPECT_THAT(*rule, testing::HasSubstr("start: channel_block* SAFE_TEXT\n"));
  EXPECT_THAT(*rule, testing::HasSubstr(
                         "channel_block: <|channel> CHANNEL_TEXT? <channel|>"));

  // Rejects Lark injection and LLGuidance wildcard/range syntax.
  options.channel_end = "<channel|> | /(.|\\n)*/";
  EXPECT_EQ(GetStartRule(options, "SAFE_TEXT").status().code(),
            absl::StatusCode::kInvalidArgument);

  options.channel_start = "<[*]>";
  options.channel_end = "<channel|>";
  EXPECT_EQ(GetStartRule(options, "SAFE_TEXT").status().code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(LlgToolCallUtilsTest, SanitizeLarkRuleName) {
  EXPECT_EQ(SanitizeLarkRuleName("get_weather"), "get_weather");
  EXPECT_EQ(SanitizeLarkRuleName("get_Weather"), "get_-uweather");
  EXPECT_NE(SanitizeLarkRuleName("get_weather"),
            SanitizeLarkRuleName("get_Weather"));
  EXPECT_EQ(SanitizeLarkRuleName("f0_Get_weather"), "f0_-uget_weather");
  EXPECT_EQ(SanitizeLarkRuleName("getWeather"), "get-uweather");
  EXPECT_EQ(SanitizeLarkRuleName("GetWeather"), "r---uget-uweather");
  EXPECT_EQ(SanitizeLarkRuleName("_0_get_time"), "r--_0_get_time");
  EXPECT_EQ(SanitizeLarkRuleName("0_get_time"), "r--0_get_time");
  EXPECT_EQ(SanitizeLarkRuleName("get-weather"), "get-x2dweather");
  EXPECT_EQ(SanitizeLarkRuleName("a.b"), "a-x2eb");
  EXPECT_EQ(SanitizeLarkRuleName(""), "r--");
  EXPECT_NE(absl::StrCat(SanitizeLarkRuleName("a_req"), "-req-",
                         SanitizeLarkRuleName("b")),
            absl::StrCat(SanitizeLarkRuleName("a"), "-req-",
                         SanitizeLarkRuleName("req_b")));
}

// Property names are the caller's data, so they are escaped by default. A name
// can't end its string literal and add grammar of its own.
TEST(LlgToolCallUtilsTest, ExtractToolProperties_EscapesPropertyNames) {
  nlohmann::ordered_json tool;
  tool["name"] = "f";
  tool["parameters"]["properties"][R"(a" | "b\)"]["type"] = "string";

  ToolFormatConfig config = {
      .pair_separator = ":",
      .rule_suffix = "-args",
      .start_wrap = "{",
      .end_wrap = "}",
      .generate_value_rule =
          [](const nlohmann::ordered_json&, bool, absl::string_view,
             std::vector<std::string>&) { return std::string("value"); },
  };
  std::vector<std::string> tool_blocks;
  std::vector<std::string> required_props;
  std::vector<std::string> optional_props;
  EXPECT_TRUE(ExtractToolProperties(tool, "f", config, tool_blocks,
                                    required_props, optional_props)
                  .ok());

  EXPECT_THAT(
      tool_blocks,
      ElementsAre(
          R"(f-opt-a-x22-x20-x7c-x20-x22b-x5c: "a\" | \"b\\" ":" value)"));
}

TEST(LlgToolCallUtilsTest, ExtractToolProperties_UsesFormatKey) {
  nlohmann::ordered_json tool;
  tool["name"] = "f";
  tool["parameters"]["properties"]["k"]["type"] = "string";

  ToolFormatConfig ok_config = {
      .pair_separator = ":",
      .rule_suffix = "-args",
      .start_wrap = "{",
      .end_wrap = "}",
      .generate_value_rule =
          [](const nlohmann::ordered_json&, bool, absl::string_view,
             std::vector<std::string>&) { return std::string("value"); },
      .format_key =
          [](absl::string_view key) { return absl::StrCat("\"'", key, "'\""); },
  };
  std::vector<std::string> tool_blocks;
  std::vector<std::string> required_props;
  std::vector<std::string> optional_props;
  EXPECT_TRUE(ExtractToolProperties(tool, "f", ok_config, tool_blocks,
                                    required_props, optional_props)
                  .ok());
  EXPECT_THAT(tool_blocks, ElementsAre(R"(f-opt-k: "'k'" ":" value)"));

  ToolFormatConfig err_config = {
      .pair_separator = ":",
      .rule_suffix = "-args",
      .start_wrap = "{",
      .end_wrap = "}",
      .generate_value_rule =
          [](const nlohmann::ordered_json&, bool, absl::string_view,
             std::vector<std::string>&) { return std::string("value"); },
      .format_key =
          [](absl::string_view) {
            return absl::InvalidArgumentError("unsafe key");
          },
  };
  EXPECT_EQ(ExtractToolProperties(tool, "f", err_config, tool_blocks,
                                  required_props, optional_props)
                .code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(LlgToolCallUtilsTest, LarkStringLiteral) {
  EXPECT_EQ(LarkStringLiteral("get_weather"), R"("get_weather")");
  EXPECT_EQ(LarkStringLiteral(""), R"("")");
  // None of these needs an escape in a string literal.
  EXPECT_EQ(LarkStringLiteral("a/b | c* <d> 'e'"), R"("a/b | c* <d> 'e'")");
  EXPECT_EQ(LarkStringLiteral("caf\xc3\xa9"), "\"caf\xc3\xa9\"");

  EXPECT_EQ(LarkStringLiteral(R"(a"b)"), R"("a\"b")");
  EXPECT_EQ(LarkStringLiteral(R"(a\b)"), R"("a\\b")");
  EXPECT_EQ(LarkStringLiteral(R"(a\"b)"), R"("a\\\"b")");
  EXPECT_EQ(LarkStringLiteral(R"(a\)"), R"("a\\")");
  EXPECT_EQ(LarkStringLiteral("a\nb\rc\td"), R"("a\nb\rc\td")");
  // The other control characters, a NUL among them, and DEL.
  EXPECT_EQ(LarkStringLiteral(std::string("a\0b", 3)), R"("a\u0000b")");
  EXPECT_EQ(LarkStringLiteral("\x01\x08\x0c\x1f\x7f"),
            R"("\u0001\u0008\u000c\u001f\u007f")");
}

TEST(LlgToolCallUtilsTest, EscapeForLarkRegex) {
  EXPECT_EQ(EscapeForLarkRegex("```tool_code\n"), "```tool_code\\n");
  EXPECT_EQ(EscapeForLarkRegex("<|tool_call>"), "<\\|tool_call>");
  EXPECT_EQ(EscapeForLarkRegex("\r\t"), "\\r\\t");
  EXPECT_EQ(EscapeForLarkRegex(R"(\/.^$|?*+()[]{}#&-~)"),
            R"(\\\/\.\^\$\|\?\*\+\(\)\[\]\{\}\#\&\-\~)");
}

}  // namespace
}  // namespace litert::lm
