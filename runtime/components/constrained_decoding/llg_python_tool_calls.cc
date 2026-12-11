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

#include "runtime/components/constrained_decoding/llg_python_tool_calls.h"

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

// Matches `NAME` in `runtime/components/tool_use/antlr/AntlrPythonLexer.g4`
// (`[a-zA-Z_][a-zA-Z0-9_]*`) so unquoted tool and argument names cannot break
// out of the downstream Python parser.
bool IsValidPythonIdentifier(absl::string_view name) {
  if (name.empty() || (!absl::ascii_isalpha(name[0]) && name[0] != '_')) {
    return false;
  }
  for (const char c : name.substr(1)) {
    if (!absl::ascii_isalnum(c) && c != '_') {
      return false;
    }
  }
  return true;
}

// Returns whether `token` can be emitted unquoted as an LLGuidance Lark special
// token (`<...>` without nested `<`, `>`, or whitespace).
bool IsValidLarkSpecialToken(absl::string_view token) {
  if (token.size() < 3 || token.front() != '<' || token.back() != '>') {
    return false;
  }
  for (const char c : token.substr(1, token.size() - 2)) {
    if (c == '<' || c == '>' || absl::ascii_isspace(c)) {
      return false;
    }
  }
  return true;
}

absl::StatusOr<std::string> FormatPythonIdentifierKey(absl::string_view key) {
  if (!IsValidPythonIdentifier(key)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid property name: ", LarkStringLiteral(key)));
  }
  return LarkStringLiteral(key);
}

// Formats `text` as a Lark expression matching a safe Python string literal
// (`"..."` and/or `'...'`). Because `python_parser.rs` strips outer quotes
// without unescaping, backslashes are rejected and each quote form is only
// emitted when `text` does not contain that quote character. Code fence
// delimiters are also rejected so values cannot break out of a tool-call block.
absl::StatusOr<std::string> FormatPythonStringLiteral(
    absl::string_view text, const LlgConstraintsOptions& options) {
  if (absl::StrContains(text, '\\')) {
    return absl::InvalidArgumentError(
        absl::StrCat("Python string literal cannot contain backslashes: ",
                     LarkStringLiteral(text)));
  }
  const absl::string_view fences[] = {
      options.code_fence_start,
      options.code_fence_end,
      "```tool_code\n",
      "\n```",
  };
  for (const absl::string_view fence : fences) {
    if (!fence.empty() && absl::StrContains(text, fence)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Python string literal cannot contain code fence delimiter: ",
          LarkStringLiteral(text)));
    }
  }
  const bool allow_double = !absl::StrContains(text, '"');
  const bool allow_single = !absl::StrContains(text, '\'');
  if (allow_double && allow_single) {
    return absl::StrFormat("(%s | %s)",
                           LarkStringLiteral(absl::StrCat("\"", text, "\"")),
                           LarkStringLiteral(absl::StrCat("'", text, "'")));
  }
  if (allow_double) {
    return LarkStringLiteral(absl::StrCat("\"", text, "\""));
  }
  if (allow_single) {
    return LarkStringLiteral(absl::StrCat("'", text, "'"));
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Python string literal cannot contain both single and double quotes: ",
      LarkStringLiteral(text)));
}

absl::StatusOr<std::string> GeneratePythonValueRule(
    const nlohmann::ordered_json& prop_schema, bool is_req,
    absl::string_view rule_prefix, const LlgConstraintsOptions& options,
    std::vector<std::string>& tool_blocks);

ToolFormatConfig GetPythonDictConfig(const LlgConstraintsOptions& options) {
  return ToolFormatConfig{
      .pair_separator = ":",
      .rule_suffix = "-object",
      .start_wrap = "{",
      .end_wrap = "}",
      .generate_value_rule =
          [&options](const nlohmann::ordered_json& prop_schema, bool /*is_req*/,
                     absl::string_view rule_prefix,
                     std::vector<std::string>& tool_blocks) {
            return GeneratePythonValueRule(prop_schema, /*is_req=*/true,
                                           rule_prefix, options, tool_blocks);
          },
      .format_key =
          [&options](absl::string_view key) {
            return FormatPythonStringLiteral(key, options);
          },
  };
}

absl::StatusOr<std::string> GeneratePythonValueRule(
    const nlohmann::ordered_json& prop_schema, bool is_req,
    absl::string_view rule_prefix, const LlgConstraintsOptions& options,
    std::vector<std::string>& tool_blocks) {
  std::string rule;
  if (prop_schema.contains("enum") && prop_schema["enum"].is_array()) {
    std::vector<std::string> enum_vals;
    for (const auto& val : prop_schema["enum"]) {
      if (val.is_string()) {
        absl::StatusOr<std::string> literal =
            FormatPythonStringLiteral(val.get<std::string>(), options);
        if (!literal.ok()) {
          return literal.status();
        }
        enum_vals.push_back(*std::move(literal));
      } else if (val.is_boolean()) {
        enum_vals.push_back(val.get<bool>() ? "\"True\"" : "\"False\"");
      } else if (val.is_number()) {
        enum_vals.push_back(LarkStringLiteral(val.dump()));
      }
    }
    if (!enum_vals.empty()) {
      rule = absl::StrFormat("(%s)", absl::StrJoin(enum_vals, " | "));
    }
  }

  if (rule.empty()) {
    absl::StatusOr<std::string> type_rule = AppendTypeOrUnionRules(
        prop_schema, rule_prefix, GetPythonDictConfig(options),
        /*map_key=*/"string",
        /*fallback_rule=*/"python_value", tool_blocks);
    if (!type_rule.ok()) {
      return type_rule.status();
    }
    rule = *std::move(type_rule);
  }

  if (rule.empty()) {
    rule = "python_value";
  }

  const bool is_nullable = prop_schema.contains("nullable") &&
                           prop_schema["nullable"].is_boolean() &&
                           prop_schema["nullable"].get<bool>();
  if ((!is_req || is_nullable) && rule != "NULL") {
    return absl::StrFormat("(%s | \"None\")", rule);
  }

  return rule;
}

std::string GetPythonGrammar(const LlgConstraintsOptions& options) {
  return R"(
python_value: string | NUMBER | BOOLEAN | NULL | object | array

string: "\"" /([^"\\\\]|\\.)*/ "\"" | "'" /([^'\\\\]|\\.)*/ "'"
array: "[" [python_value ("," python_value)*] "]"
object: "{" [pair ("," pair)*] "}"
pair: string ":" python_value

// Primitives (Python-style)
// INTEGER is NUMBER without the fraction and exponent groups. Parameters
// declared as "type": "integer" bind to it so the model cannot emit 1000.0
// or 1e3 where an integer is required. This must stay in sync with the FC
// grammar because GetRuleForType is shared by both.
INTEGER: /-?(?:0|[1-9]\d*)/
NUMBER: /-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/
BOOLEAN: "True" | "False"
NULL: "None"
%ignore /[ \t]+/ )";
}

// `python_start` is the Lark expression that opens a tool call block. If
// `require_call` is true, the block must contain at least one call.
std::string GetPythonFunctionBlock(
    const std::vector<std::string>& tool_call_cases,
    absl::string_view python_start, absl::string_view python_end,
    bool require_call, bool use_bracketed_list) {
  if (use_bracketed_list) {
    const std::string calls_expr =
        require_call ? "python_call (\",\" python_call)*"
                     : "[python_call (\",\" python_call)*]";
    return absl::StrFormat(
        R"(python_block
python_block: python_start "[" %s "]" python_end
python_start: %s
python_end: %s
python_call: (%s)
)",
        calls_expr, python_start, python_end,
        absl::StrJoin(tool_call_cases, " | "));
  }
  return absl::StrFormat(
      R"(python_block
python_block: python_start (python_call)%s python_end
python_start: %s
python_end: %s
python_call: (%s) "\n"?
)",
      require_call ? "+" : "*", python_start, python_end,
      absl::StrJoin(tool_call_cases, " | "));
}

// Returns the terminals and the `function_block` rule for the modes that mix
// free text with tool call blocks. The code fence is plain text and LLGuidance
// lexes terminals greedily with one byte of lookahead, so a standalone
// free-text terminal would consume the fence and everything after it, and any
// call (even a malformed one) would be accepted as text. Instead, the text
// preceding each block is folded into the terminal that opens it:
// TEXT_AND_FENCE cannot contain the fence before its end, so it ends exactly at
// the first fence. TEXT_CONTENT only covers the optional trailing text after
// the last block.
std::string GetTextAndFunctionBlockRules(
    const std::vector<std::string>& tool_call_cases,
    absl::string_view code_fence_start, absl::string_view python_end,
    bool use_bracketed_list) {
  // Unlike the string literal, the regex has to escape the regex characters in
  // the fence too, so that it matches the fence literally.
  const std::string fence_regex = EscapeForLarkRegex(code_fence_start);
  return absl::StrFormat(
      R"(
FORBIDDEN_CALL: /(.|\n)*%s(.|\n)*/
SAFE_TEXT: /(.|\n)*/ & ~FORBIDDEN_CALL
TEXT_AND_FENCE: SAFE_TEXT %s
TEXT_CONTENT: /(.|\n)+/ & ~FORBIDDEN_CALL
function_block: %s
)",
      fence_regex, LarkStringLiteral(code_fence_start),
      GetPythonFunctionBlock(tool_call_cases, "TEXT_AND_FENCE", python_end,
                             /*require_call=*/false, use_bracketed_list));
}

}  // namespace

absl::StatusOr<std::string> CreateLarkGrammarForPythonToolCalls(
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
    if (!IsValidPythonIdentifier(tool_name)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid tool name: ", LarkStringLiteral(tool_name)));
    }
    tool_names.push_back(tool_name);
    // See `SanitizeLarkRuleName` for why `-args` uses a hyphen separator.
    const ToolFormatConfig python_config = {
        .pair_separator = "=",
        .rule_suffix = "-args",
        .start_wrap = "",
        .end_wrap = "",
        .generate_value_rule =
            [&options](const nlohmann::ordered_json& prop_schema, bool is_req,
                       absl::string_view rule_prefix,
                       std::vector<std::string>& tool_blocks) {
              return GeneratePythonValueRule(prop_schema, is_req, rule_prefix,
                                             options, tool_blocks);
            },
        .format_key = FormatPythonIdentifierKey,
    };
    absl::Status status =
        AppendToolRules(tool, tool_name, python_config, tool_blocks);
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
          R"raw(%s "(" %s-args ")")raw", LarkStringLiteral(allowed_name),
          SanitizeLarkRuleName(allowed_name)));
    }
  } else {
    tool_call_cases.reserve(tool_names.size());
    for (const auto& tool_name : tool_names) {
      tool_call_cases.push_back(absl::StrFormat(
          R"raw(%s "(" %s-args ")")raw", LarkStringLiteral(tool_name),
          SanitizeLarkRuleName(tool_name)));
    }
  }

  std::string python_grammar = GetPythonGrammar(options);
  const std::string fence_start_raw =
      !options.code_fence_start.empty()
          ? options.code_fence_start
          : (options.use_bracketed_list ? "<|tool_call_start|>"
                                        : "```tool_code\n");
  const std::string fence_end_raw =
      !options.code_fence_end.empty()
          ? options.code_fence_end
          : (options.use_bracketed_list ? "<|tool_call_end|>" : "\n```");
  if (options.use_special_token_fences &&
      (!IsValidLarkSpecialToken(fence_start_raw) ||
       !IsValidLarkSpecialToken(fence_end_raw))) {
    return absl::InvalidArgumentError(
        "Special-token fences must be single <...> tokens without whitespace "
        "or nested angle brackets.");
  }
  const std::string python_start_expr =
      options.use_bracketed_list
          ? (options.use_special_token_fences
                 ? fence_start_raw
                 : LarkStringLiteral(fence_start_raw))
          : std::string(R"("```tool_code\n")");
  const std::string python_end_expr =
      options.use_bracketed_list
          ? (options.use_special_token_fences
                 ? fence_end_raw
                 : LarkStringLiteral(fence_end_raw))
          : std::string(R"("\n```")");

  std::string function_block = GetPythonFunctionBlock(
      tool_call_cases, python_start_expr, python_end_expr,
      /*require_call=*/false, options.use_bracketed_list);
  LlgConstraintsOptions text_only_opts = options;
  if (text_only_opts.code_fence_start.empty()) {
    text_only_opts.code_fence_start = fence_start_raw;
  }
  std::string text_only_block = GetTextOnlyBlock(text_only_opts);

  std::string start_rule;
  switch (options.constraint_mode) {
    case LlgConstraintMode::kTextOnly: {
      return text_only_block;
    }
    case LlgConstraintMode::kFunctionCallsOnly: {
      if (tool_call_cases.empty()) {
        return absl::InvalidArgumentError(
            "No tools provided for FunctionCallsOnly mode.");
      }
      // Like FST's FUNCTION_CALL_ONLY mode, the model may also end its turn
      // without a call, e.g. once it has the tool responses it needs.
      const std::string body = options.use_bracketed_list
                                   ? R"(/\n*/ function_block_opt /\n*/)"
                                   : "function_block_opt";
      start_rule = absl::StrCat(GetStartRule(options, body),
                                "function_block_opt: function_block |\n",
                                "function_block: ", function_block, "\n");
      break;
    }
    case LlgConstraintMode::kTextAndOrFunctionCalls: {
      if (tool_call_cases.empty()) {
        if (options.use_special_token_fences) {
          return absl::StrCat(GetStartRule(options, "TEXT_CONTENT?"),
                              "TEXT_CONTENT: /(.|\\n)+/\n");
        }
        return text_only_block;
      }
      if (options.use_special_token_fences) {
        start_rule = absl::StrCat(
            GetStartRule(options,
                         "TEXT_CONTENT? (function_block TEXT_CONTENT?)*"),
            "TEXT_CONTENT: /(.|\\n)+/\n",
            "function_block: ", function_block, "\n");
      } else {
        start_rule = absl::StrCat(
            GetStartRule(options, "function_block* TEXT_CONTENT?"),
            GetTextAndFunctionBlockRules(tool_call_cases, fence_start_raw,
                                         python_end_expr,
                                         options.use_bracketed_list));
      }
      break;
    }
    case LlgConstraintMode::kFunctionCallsRequired: {
      if (tool_call_cases.empty()) {
        return absl::InvalidArgumentError(
            "No tools provided for FunctionCallsRequired mode.");
      }
      // As in the FC format, a function call is required immediately
      // (call-first, no text preamble), and the block can't be empty.
      const std::string body = options.use_bracketed_list
                                   ? R"(/\n*/ function_block /\n*/)"
                                   : "function_block";
      start_rule = absl::StrCat(
          GetStartRule(options, body), "function_block: ",
          GetPythonFunctionBlock(tool_call_cases, python_start_expr,
                                 python_end_expr, /*require_call=*/true,
                                 options.use_bracketed_list),
          "\n");
      break;
    }
  }

  return absl::StrCat(absl::StrJoin(tool_blocks, "\n"), "\n", python_grammar,
                      "\n", start_rule);
}

}  // namespace litert::lm
