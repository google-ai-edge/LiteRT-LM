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

#include <string>
#include <unordered_set>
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

constexpr absl::string_view kDefaultXmlFenceStart = "<tool_call>";
constexpr absl::string_view kDefaultXmlFenceEnd = "</tool_call>";

// Validates that an XML attribute tag value (tool or parameter name) cannot
// close the `<function=...>` or `<parameter=...>` tag or contain control
// characters.
bool IsValidXmlName(absl::string_view name) {
  if (name.empty()) {
    return false;
  }
  for (const char c : name) {
    if (c == '<' || c == '>' || absl::ascii_iscntrl(c) ||
        absl::ascii_isspace(c)) {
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

absl::StatusOr<std::string> GenerateJsonValueRule(
    const nlohmann::ordered_json& prop_schema, bool is_req,
    absl::string_view rule_prefix, std::vector<std::string>& tool_blocks);

ToolFormatConfig GetJsonObjectConfig() {
  return ToolFormatConfig{
      .pair_separator = ":",
      .rule_suffix = "-object",
      .start_wrap = "{",
      .end_wrap = "}",
      .generate_value_rule =
          [](const nlohmann::ordered_json& prop_schema, bool /*is_req*/,
             absl::string_view rule_prefix,
             std::vector<std::string>& tool_blocks) {
            return GenerateJsonValueRule(prop_schema, /*is_req=*/true,
                                         rule_prefix, tool_blocks);
          },
      .format_key = [](absl::string_view key) -> absl::StatusOr<std::string> {
        return LarkStringLiteral(nlohmann::ordered_json(key).dump());
      },
  };
}

// Generates a standard JSON value rule used inside JSON arrays and objects
// (where strings are JSON-quoted `"..."`).
absl::StatusOr<std::string> GenerateJsonValueRule(
    const nlohmann::ordered_json& prop_schema, bool is_req,
    absl::string_view rule_prefix, std::vector<std::string>& tool_blocks) {
  std::string rule;
  if (prop_schema.contains("enum") && prop_schema["enum"].is_array()) {
    std::vector<std::string> enum_vals;
    for (const auto& val : prop_schema["enum"]) {
      if (val.is_string() || val.is_boolean() || val.is_number() ||
          val.is_null()) {
        enum_vals.push_back(LarkStringLiteral(val.dump()));
      }
    }
    if (!enum_vals.empty()) {
      rule = absl::StrFormat("(%s)", absl::StrJoin(enum_vals, " | "));
    }
  }

  if (rule.empty()) {
    absl::StatusOr<std::string> type_rule = AppendTypeOrUnionRules(
        prop_schema, rule_prefix, GetJsonObjectConfig(),
        /*map_key=*/"string",
        /*fallback_rule=*/"json_value", tool_blocks);
    if (!type_rule.ok()) {
      return type_rule.status();
    }
    rule = *std::move(type_rule);
  }

  if (rule.empty()) {
    rule = "json_value";
  }

  const bool is_nullable = prop_schema.contains("nullable") &&
                           prop_schema["nullable"].is_boolean() &&
                           prop_schema["nullable"].get<bool>();
  if ((!is_req || is_nullable) && rule != "NULL") {
    return absl::StrFormat("(%s | NULL)", rule);
  }
  return rule;
}

// Generates the value rule for a top-level XML `<parameter=KEY>VALUE</parameter>`
// body. Unlike nested JSON arrays/objects, top-level `string` parameters in
// XML regex tool calls are raw unquoted text (e.g. `02139` or `Ceramic Mug`).
absl::StatusOr<std::string> GenerateXmlParamValueRule(
    const nlohmann::ordered_json& prop_schema, bool is_req,
    absl::string_view rule_prefix, absl::string_view fence_end_raw,
    std::vector<std::string>& tool_blocks) {
  std::string rule;
  if (prop_schema.contains("enum") && prop_schema["enum"].is_array()) {
    std::vector<std::string> enum_vals;
    for (const auto& val : prop_schema["enum"]) {
      if (val.is_string()) {
        const std::string& s = val.get<std::string>();
        if (absl::StrContains(s, "</parameter>") ||
            absl::StrContains(s, "</function>") ||
            (!fence_end_raw.empty() && absl::StrContains(s, fence_end_raw))) {
          return absl::InvalidArgumentError(absl::StrCat(
              "XML string enum cannot contain closing delimiter: ",
              LarkStringLiteral(s)));
        }
        enum_vals.push_back(LarkStringLiteral(s));
      } else if (val.is_boolean() || val.is_number() || val.is_null()) {
        enum_vals.push_back(LarkStringLiteral(val.dump()));
      }
    }
    if (!enum_vals.empty()) {
      rule = absl::StrFormat("(%s)", absl::StrJoin(enum_vals, " | "));
    }
  }

  if (rule.empty()) {
    if (prop_schema.contains("type") && prop_schema["type"].is_string() &&
        prop_schema["type"].get<std::string>() == "string") {
      rule = "xml_string";
    } else if (prop_schema.contains("type") && prop_schema["type"].is_array()) {
      std::vector<std::string> types;
      for (const auto& t : prop_schema["type"]) {
        if (!t.is_string()) {
          continue;
        }
        const std::string type_str = t.get<std::string>();
        if (type_str == "string") {
          types.push_back("xml_string");
        } else {
          nlohmann::ordered_json sub = prop_schema;
          sub["type"] = type_str;
          absl::StatusOr<std::string> sub_rule = GenerateJsonValueRule(
              sub, /*is_req=*/true, absl::StrCat(rule_prefix, "-", type_str),
              tool_blocks);
          if (!sub_rule.ok()) {
            return sub_rule.status();
          }
          types.push_back(*std::move(sub_rule));
        }
      }
      if (!types.empty()) {
        rule = absl::StrFormat("(%s)", absl::StrJoin(types, " | "));
      }
    } else {
      absl::StatusOr<std::string> type_rule = AppendTypeOrUnionRules(
          prop_schema, rule_prefix, GetJsonObjectConfig(),
          /*map_key=*/"string",
          /*fallback_rule=*/"xml_string", tool_blocks);
      if (!type_rule.ok()) {
        return type_rule.status();
      }
      rule = *std::move(type_rule);
      if (rule == "string") {
        rule = "xml_string";
      }
    }
  }

  if (rule.empty()) {
    rule = "xml_string";
  }

  const bool is_nullable = prop_schema.contains("nullable") &&
                           prop_schema["nullable"].is_boolean() &&
                           prop_schema["nullable"].get<bool>();
  if ((!is_req || is_nullable) && rule != "NULL" && rule != "xml_string") {
    return absl::StrFormat("(%s | NULL)", rule);
  }
  return rule;
}

absl::Status AppendXmlToolRules(const nlohmann::ordered_json& tool,
                                const std::string& tool_name,
                                absl::string_view fence_end_raw,
                                std::vector<std::string>& tool_blocks) {
  const std::string sanitized_tool = SanitizeLarkRuleName(tool_name);
  const std::string args_rule = absl::StrCat(sanitized_tool, "-args");

  if (!tool.contains("parameters") || !tool["parameters"].is_object()) {
    tool_blocks.push_back(absl::StrFormat("%s: WS?", args_rule));
    return absl::OkStatus();
  }

  const auto& schema = tool["parameters"];
  const bool has_properties =
      schema.contains("properties") && schema["properties"].is_object();
  std::unordered_set<std::string> required_set;
  std::vector<std::string> required_props;
  std::vector<std::string> optional_props;

  if (schema.contains("required") && schema["required"].is_array()) {
    for (const auto& req : schema["required"]) {
      if (req.is_string()) {
        std::string req_str = req.get<std::string>();
        if (has_properties && schema["properties"].contains(req_str) &&
            required_set.insert(req_str).second) {
          required_props.push_back(req_str);
        }
      }
    }
  }

  if (has_properties) {
    for (const auto& [prop_name, prop_schema] : schema["properties"].items()) {
      if (!IsValidXmlName(prop_name)) {
        return absl::InvalidArgumentError(
            absl::StrCat("Invalid XML parameter name: ",
                         LarkStringLiteral(prop_name)));
      }
      const bool is_req = required_set.contains(prop_name);
      const std::string sanitized_prop = SanitizeLarkRuleName(prop_name);
      const std::string rule_name = absl::StrFormat(
          "%s-%s-%s", sanitized_tool, is_req ? "req" : "opt", sanitized_prop);
      absl::StatusOr<std::string> val_rule = GenerateXmlParamValueRule(
          prop_schema, is_req, rule_name, fence_end_raw, tool_blocks);
      if (!val_rule.ok()) {
        return val_rule.status();
      }
      if (*val_rule == "xml_string") {
        tool_blocks.push_back(absl::StrFormat(
            "%s: %s XML_STRING_AND_END", rule_name,
            LarkStringLiteral(absl::StrCat("<parameter=", prop_name, ">"))));
      } else {
        tool_blocks.push_back(absl::StrFormat(
            R"(%s: %s WS? %s WS? "</parameter>")", rule_name,
            LarkStringLiteral(absl::StrCat("<parameter=", prop_name, ">")),
            *val_rule));
      }
      if (!is_req) {
        optional_props.push_back(prop_name);
      }
    }
  }

  std::string opt_rule;
  if (!optional_props.empty()) {
    opt_rule = absl::StrCat(sanitized_tool, "-optional");
    std::vector<std::string> opt_alts;
    opt_alts.reserve(optional_props.size());
    for (const std::string& opt : optional_props) {
      opt_alts.push_back(absl::StrFormat("%s-opt-%s", sanitized_tool,
                                         SanitizeLarkRuleName(opt)));
    }
    tool_blocks.push_back(absl::StrFormat(
        "%s: (%s)", opt_rule, absl::StrJoin(opt_alts, " | ")));
  }

  std::vector<std::string> seq;
  if (!opt_rule.empty()) {
    seq.push_back(absl::StrFormat("(WS? %s)*", opt_rule));
  }
  for (const std::string& req : required_props) {
    seq.push_back(absl::StrFormat("WS? %s-req-%s", sanitized_tool,
                                  SanitizeLarkRuleName(req)));
    if (!opt_rule.empty()) {
      seq.push_back(absl::StrFormat("(WS? %s)*", opt_rule));
    }
  }
  seq.push_back("WS?");
  tool_blocks.push_back(
      absl::StrFormat("%s: %s", args_rule, absl::StrJoin(seq, " ")));
  return absl::OkStatus();
}

std::string GetXmlGrammar(absl::string_view fence_end_raw) {
  std::string forbidden_alts = R"(<\/parameter>|<\/function>)";
  if (!fence_end_raw.empty() && fence_end_raw != "</parameter>" &&
      fence_end_raw != "</function>") {
    absl::StrAppend(&forbidden_alts, "|", EscapeForLarkRegex(fence_end_raw));
  }
  return absl::StrFormat(R"(
json_value: string | NUMBER | BOOLEAN | NULL | object | array

string: "\"" /([^"\\]|\\.)*/ "\""
array: "[" [WS? json_value (WS? "," WS? json_value)* WS?] "]"
object: "{" [WS? pair (WS? "," WS? pair)* WS?] "}"
pair: string WS? ":" WS? json_value

FORBIDDEN_XML_DELIM: /(.|\n)*(?:%s)(.|\n)*/
XML_STRING_BODY: /(.|\n)*/ & ~FORBIDDEN_XML_DELIM
XML_STRING_AND_END: XML_STRING_BODY "</parameter>"

// Primitives (Standard JSON)
INTEGER: /-?(?:0|[1-9]\d*)/
NUMBER: /-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/
BOOLEAN: "true" | "false"
NULL: "null"
WS: /[ \t\r\n]+/
%%ignore /[ \t]+/
)",
                         forbidden_alts);
}

std::string GetXmlFunctionBlock(
    const std::vector<std::string>& tool_call_cases,
    absl::string_view xml_start, absl::string_view xml_end) {
  return absl::StrFormat(
      R"(xml_start (WS? xml_call)+ WS? xml_end
xml_start: %s
xml_end: %s
xml_call: (%s)
)",
      xml_start, xml_end, absl::StrJoin(tool_call_cases, " | "));
}

}  // namespace

absl::StatusOr<std::string> CreateLarkGrammarForXmlToolCalls(
    const nlohmann::ordered_json& tools, const LlgConstraintsOptions& options) {
  const nlohmann::ordered_json& tools_array = GetToolsArray(tools);
  if (!tools_array.is_array()) {
    return absl::InvalidArgumentError("tools must be an array.");
  }

  const absl::string_view fence_start_raw =
      options.code_fence_start.empty() ? kDefaultXmlFenceStart
                                       : absl::string_view(options.code_fence_start);
  const absl::string_view fence_end_raw =
      options.code_fence_end.empty() ? kDefaultXmlFenceEnd
                                     : absl::string_view(options.code_fence_end);
  if (options.use_special_token_fences &&
      (!IsValidLarkSpecialToken(fence_start_raw) ||
       !IsValidLarkSpecialToken(fence_end_raw))) {
    return absl::InvalidArgumentError(
        "Special-token fences must be single <...> tokens without whitespace "
        "or nested angle brackets.");
  }

  std::vector<std::string> tool_names;
  std::vector<std::string> tool_blocks;

  for (const auto& tool : tools_array) {
    if (!tool.contains("name") || !tool["name"].is_string()) {
      continue;
    }
    std::string tool_name = tool["name"].get<std::string>();
    if (!IsValidXmlName(tool_name)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid tool name: ", LarkStringLiteral(tool_name)));
    }
    tool_names.push_back(tool_name);
    absl::Status status =
        AppendXmlToolRules(tool, tool_name, fence_end_raw, tool_blocks);
    if (!status.ok()) {
      return status;
    }
  }

  const std::vector<std::string>& allowed_names =
      options.allowed_function_names;

  std::vector<std::string> tool_call_cases;
  auto make_call_case = [](const std::string& name) {
    return absl::StrFormat(
        R"(%s %s-args "</function>")",
        LarkStringLiteral(absl::StrCat("<function=", name, ">")),
        SanitizeLarkRuleName(name));
  };
  if (!allowed_names.empty()) {
    for (const auto& allowed_name : allowed_names) {
      if (!absl::c_linear_search(tool_names, allowed_name)) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Allowed function '%s' not found in provided tools.",
            allowed_name));
      }
      tool_call_cases.push_back(make_call_case(allowed_name));
    }
  } else {
    tool_call_cases.reserve(tool_names.size());
    for (const auto& tool_name : tool_names) {
      tool_call_cases.push_back(make_call_case(tool_name));
    }
  }

  LlgConstraintsOptions text_only_opts = options;
  text_only_opts.code_fence_start = std::string(fence_start_raw);
  text_only_opts.code_fence_end = std::string(fence_end_raw);
  std::string text_only_block = GetTextOnlyBlock(text_only_opts);

  const std::string xml_start_expr = options.use_special_token_fences
                                         ? std::string(fence_start_raw)
                                         : LarkStringLiteral(fence_start_raw);
  const std::string xml_end_expr = options.use_special_token_fences
                                       ? std::string(fence_end_raw)
                                       : LarkStringLiteral(fence_end_raw);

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
      start_rule = absl::StrCat(
          GetStartRule(options, "WS? (function_block (WS? function_block)*)? WS?"),
          "function_block: ",
          GetXmlFunctionBlock(tool_call_cases, xml_start_expr, xml_end_expr));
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
            GetStartRule(options, "TEXT_CONTENT? (function_block TEXT_CONTENT?)*"),
            "TEXT_CONTENT: /(.|\\n)+/\n",
            "function_block: ",
            GetXmlFunctionBlock(tool_call_cases, xml_start_expr, xml_end_expr));
      } else {
        const std::string fence_regex = EscapeForLarkRegex(fence_start_raw);
        start_rule = absl::StrCat(
            GetStartRule(options, "function_block* TEXT_CONTENT?"),
            absl::StrFormat(
                R"(FORBIDDEN_CALL: /(.|\n)*%s(.|\n)*/
SAFE_TEXT: /(.|\n)*/ & ~FORBIDDEN_CALL
TEXT_AND_FENCE: SAFE_TEXT %s
TEXT_CONTENT: /(.|\n)+/ & ~FORBIDDEN_CALL
function_block: %s)",
                fence_regex, LarkStringLiteral(fence_start_raw),
                GetXmlFunctionBlock(tool_call_cases, "TEXT_AND_FENCE",
                                    xml_end_expr)));
      }
      break;
    }
    case LlgConstraintMode::kFunctionCallsRequired: {
      if (tool_call_cases.empty()) {
        return absl::InvalidArgumentError(
            "No tools provided for FunctionCallsRequired mode.");
      }
      start_rule = absl::StrCat(
          GetStartRule(options, "WS? function_block (WS? function_block)* WS?"),
          "function_block: ",
          GetXmlFunctionBlock(tool_call_cases, xml_start_expr, xml_end_expr));
      break;
    }
  }

  return absl::StrCat(absl::StrJoin(tool_blocks, "\n"), "\n",
                      GetXmlGrammar(fence_end_raw), "\n", start_rule);
}

}  // namespace litert::lm
