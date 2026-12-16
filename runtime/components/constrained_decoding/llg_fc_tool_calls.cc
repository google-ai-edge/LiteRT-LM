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

#include "runtime/components/constrained_decoding/llg_fc_tool_calls.h"

#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/constrained_decoding/llg_tool_call_utils.h"
#include "runtime/components/constrained_decoding/llguidance_schema_utils.h"
#include "runtime/components/constrained_decoding/tool_utils.h"

namespace litert::lm {
namespace {

// Matches `ID` in `runtime/components/tool_use/antlr/AntlrFcLexer.g4`
// (`[a-zA-Z_][a-zA-Z0-9_.-]*`) so unquoted tool and property names cannot break
// out of the downstream FC parser or code fences.
bool IsValidFcIdentifier(absl::string_view name) {
  if (name.empty() || (!absl::ascii_isalpha(name[0]) && name[0] != '_')) {
    return false;
  }
  for (const char c : name.substr(1)) {
    if (!absl::ascii_isalnum(c) && c != '_' && c != '.' && c != '-') {
      return false;
    }
  }
  return true;
}

absl::StatusOr<std::string> FormatFcIdentifierKey(absl::string_view key) {
  if (!IsValidFcIdentifier(key)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid property name: ", LarkStringLiteral(key)));
  }
  return LarkStringLiteral(key);
}

// Rejects FC enum values containing any FC string or code-fence delimiter,
// since FC string literals have no escape syntax for embedded delimiters.
absl::Status ValidateFcEnumString(absl::string_view text,
                                  const LlgConstraintsOptions& options) {
  const absl::string_view delimiters[] = {
      "<escape>",
      "<|\"|>",
      options.open_quote,
      options.close_quote,
      options.code_fence_start,
      options.code_fence_end,
  };
  for (const absl::string_view delimiter : delimiters) {
    if (!delimiter.empty() && absl::StrContains(text, delimiter)) {
      return absl::InvalidArgumentError(
          absl::StrCat("FC enum string cannot contain delimiter: ",
                       LarkStringLiteral(text)));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::string> GenerateFcValueRule(
    const nlohmann::ordered_json& prop_schema, bool is_req,
    absl::string_view rule_prefix, const LlgConstraintsOptions& options,
    std::vector<std::string>& tool_blocks);

ToolFormatConfig GetFcConfig(const LlgConstraintsOptions& options) {
  // See `SanitizeLarkRuleName` for why `-object` uses a hyphen separator.
  // Nested objects use this config too, so their properties are in
  // alphabetical order like the tool's arguments.
  return ToolFormatConfig{
      .pair_separator = ":",
      .rule_suffix = "-object",
      .start_wrap = "{",
      .end_wrap = "}",
      .generate_value_rule =
          [&options](const nlohmann::ordered_json& prop_schema, bool is_req,
                     absl::string_view rule_prefix,
                     std::vector<std::string>& tool_blocks) {
            return GenerateFcValueRule(prop_schema, is_req, rule_prefix,
                                       options, tool_blocks);
          },
      .format_key = FormatFcIdentifierKey,
      .alphabetical_properties = true,
  };
}

absl::StatusOr<std::string> GenerateFcValueRule(
    const nlohmann::ordered_json& prop_schema, bool /*is_req*/,
    absl::string_view rule_prefix, const LlgConstraintsOptions& options,
    std::vector<std::string>& tool_blocks) {
  std::string rule;
  if (prop_schema.contains("enum") && prop_schema["enum"].is_array()) {
    std::vector<std::string> enum_vals;
    for (const auto& val : prop_schema["enum"]) {
      if (val.is_string()) {
        const std::string text = val.get<std::string>();
        absl::Status status = ValidateFcEnumString(text, options);
        if (!status.ok()) {
          return status;
        }
        enum_vals.push_back(absl::StrFormat("fc_esc_open %s fc_esc_close",
                                            LarkStringLiteral(text)));
      } else if (val.is_number() || val.is_boolean()) {
        enum_vals.push_back(LarkStringLiteral(val.dump()));
      }
    }
    if (!enum_vals.empty()) {
      rule = absl::StrFormat("(%s)", absl::StrJoin(enum_vals, " | "));
    }
  }

  if (rule.empty()) {
    absl::StatusOr<std::string> type_rule =
        AppendTypeOrUnionRules(prop_schema, rule_prefix, GetFcConfig(options),
                               /*map_key=*/"IDENTIFIER",
                               /*fallback_rule=*/"json_value", tool_blocks);
    if (!type_rule.ok()) {
      return type_rule.status();
    }
    rule = *std::move(type_rule);
  }

  if (rule.empty()) {
    rule = "json_value";
  }

  if (prop_schema.contains("nullable") &&
      prop_schema["nullable"].is_boolean() &&
      prop_schema["nullable"].get<bool>() && rule != "json_value" &&
      rule != "NULL") {
    return absl::StrFormat("(%s | NULL)", rule);
  }

  return rule;
}

std::string GetFcGrammar(const LlgConstraintsOptions& options) {
  return absl::StrFormat(R"(
fc_esc_open: %s
fc_esc_close: %s

json_value: string | NUMBER | BOOLEAN | NULL | object | array

string: fc_esc_open /(.|\n)*/ fc_esc_close
array: "[" [json_value ("," json_value)*] "]"
object: "{" [pair ("," pair)*] "}"
pair: IDENTIFIER ":" json_value
IDENTIFIER: /[a-zA-Z_][a-zA-Z0-9_]*/

// Primitives (Standard JSON)
// INTEGER is NUMBER without the fraction and exponent groups. Parameters
// declared as "type": "integer" bind to it so the model cannot emit 1000.0
// or 1e3 where an integer is required.
INTEGER: /-?(?:0|[1-9]\d*)/
NUMBER: /-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/
BOOLEAN: "true" | "false"
NULL: "null")",
                         options.open_quote, options.close_quote);
}

std::string GetFcFunctionBlock(const std::vector<std::string>& tool_call_cases,
                               const LlgConstraintsOptions& options) {
  return absl::StrFormat(
      R"((fc_start (%s) fc_end)+ fc_resp
fc_start: %s
fc_end: %s
fc_resp: %s
)",
      absl::StrJoin(tool_call_cases, " | "), options.code_fence_start,
      options.code_fence_end, options.function_response_start);
}

// Returns the `start` rule and text/channel rules for kTextAndOrFunctionCalls.
// When channel tokens are set, they are LLGuidance special tokens and cannot be
// matched by `TEXT_CONTENT`. Allowing balanced channel blocks and standalone
// closing channel tokens interleaved with `TEXT_CONTENT` prevents masking out
// `<channel|>` or subsequent thought blocks after text has begun (e.g. when a
// model skips opening `<|channel>thought\n` or closes a draft before a tool
// call), while still requiring any opened channel to close before a tool call
// or end of turn.
absl::StatusOr<std::string> GetFcTextAndChannelStartRule(
    const LlgConstraintsOptions& options, absl::string_view suffix) {
  const std::string suffix_with_space =
      suffix.empty() ? "" : absl::StrCat(" ", suffix);
  if (options.channel_start.empty() || options.channel_end.empty()) {
    return absl::StrCat("start: TEXT_CONTENT?", suffix_with_space,
                        "\nTEXT_CONTENT: /(.|\\n)+/\n");
  }
  if (!IsNamedLarkSpecialToken(options.channel_start) ||
      !IsNamedLarkSpecialToken(options.channel_end)) {
    return absl::InvalidArgumentError(
        "channel_start and channel_end must be named Lark special tokens.");
  }
  // When start and end markers are identical, allowing a standalone closing
  // marker would also permit an unclosed channel before a tool call or end of
  // turn, so only balanced blocks are allowed.
  const std::string channel_segment_rule =
      options.channel_start == options.channel_end
          ? "channel_block"
          : absl::StrCat("channel_block | ", options.channel_end);
  return absl::StrFormat(
      R"(start: text_with_channels%s
text_with_channels: TEXT_CONTENT? (channel_segment TEXT_CONTENT?)*
channel_segment: %s
channel_block: %s TEXT_CONTENT? %s
TEXT_CONTENT: /(.|\n)+/
)",
      suffix_with_space, channel_segment_rule, options.channel_start,
      options.channel_end);
}

}  // namespace

absl::StatusOr<std::string> CreateLarkGrammarForFcToolCalls(
    const nlohmann::ordered_json& tools, const LlgConstraintsOptions& options) {
  const nlohmann::ordered_json& tools_array = GetToolsArray(tools);
  if (!tools_array.is_array()) {
    return absl::InvalidArgumentError("tools must be an array.");
  }
  std::vector<std::string> tool_names;
  std::vector<std::string> tool_blocks;

  for (const auto& tool : tools_array) {
    if (!tool.contains("name") || !tool["name"].is_string()) {
      continue;
    }
    std::string tool_name = tool["name"].get<std::string>();
    if (!IsValidFcIdentifier(tool_name)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid tool name: ", LarkStringLiteral(tool_name)));
    }
    tool_names.push_back(tool_name);
    absl::Status status =
        AppendToolRules(tool, tool_name, GetFcConfig(options), tool_blocks);
    if (!status.ok()) {
      return status;
    }
  }

  const std::vector<std::string>& allowed_names =
      options.allowed_function_names;

  std::vector<std::string> tool_call_cases;
  if (!allowed_names.empty()) {
    for (const auto& allowed_name : allowed_names) {
      if (!absl::c_linear_search(tool_names, allowed_name)) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Allowed function '%s' not found in provided tools.",
            allowed_name));
      }
      tool_call_cases.push_back(absl::StrFormat(
          R"("call:" %s %s-object)", LarkStringLiteral(allowed_name),
          SanitizeLarkRuleName(allowed_name)));
    }
  } else {
    tool_call_cases.reserve(tool_names.size());
    for (const auto& tool_name : tool_names) {
      tool_call_cases.push_back(absl::StrFormat(
          R"("call:" %s %s-object)", LarkStringLiteral(tool_name),
          SanitizeLarkRuleName(tool_name)));
    }
  }

  std::string json_grammar = GetFcGrammar(options);
  std::string function_block = GetFcFunctionBlock(tool_call_cases, options);

  std::string start_rule;
  switch (options.constraint_mode) {
    case LlgConstraintMode::kTextOnly: {
      return GetTextOnlyBlock(options);
    }
    case LlgConstraintMode::kFunctionCallsOnly: {
      if (tool_call_cases.empty()) {
        return absl::InvalidArgumentError(
            "No tools provided for FunctionCallsOnly mode.");
      }
      // Like FST's FUNCTION_CALL_ONLY mode, the model may also end its turn
      // without a call, e.g. once it has the tool responses it needs.
      start_rule = absl::StrFormat(
          R"(
start: function_block_opt
function_block_opt: function_block |
function_block: %s
)",
          function_block);
      break;
    }
    case LlgConstraintMode::kTextAndOrFunctionCalls: {
      if (tool_call_cases.empty()) {
        // Without tools, reuse the plain text rule of the branch with tools.
        // It allows an empty or whitespace-only answer and the fence spelled
        // with ordinary tokens; text still can't match the fence token, which
        // is a special token. kTextOnly's `& ~FORBIDDEN_CALL` lexeme, and even
        // a `\s{0,2}\S` guard before the first character that isn't
        // whitespace, keep LLGuidance off its token slices, so each new mask
        // walks the whole vocabulary.
        return GetFcTextAndChannelStartRule(options, /*suffix=*/"");
      }
      auto text_and_channel_start =
          GetFcTextAndChannelStartRule(options, "function_block_opt");
      if (!text_and_channel_start.ok()) {
        return text_and_channel_start.status();
      }
      start_rule = absl::StrCat(
          *text_and_channel_start,
          absl::StrFormat(R"(function_block_opt: function_block |
function_block: %s
)",
                          function_block));
      break;
    }
    case LlgConstraintMode::kFunctionCallsRequired: {
      if (tool_call_cases.empty()) {
        return absl::InvalidArgumentError(
            "No tools provided for FunctionCallsRequired mode.");
      }
      // Function call is required immediately (call-first, no text preamble).
      start_rule = absl::StrCat("start: ", function_block, "\n");
      break;
    }
  }

  return absl::StrCat(absl::StrJoin(tool_blocks, "\n"), "\n", json_grammar,
                      "\n", start_rule);
}

}  // namespace litert::lm
