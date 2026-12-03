// Copyright 2025 The Google AI Edge Authors.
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

#include "runtime/components/tool_use/parser_utils.h"

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/tool_use/fc_parser_utils.h"
#include "runtime/components/tool_use/json_parser_utils.h"
#include "runtime/components/tool_use/python_parser_utils.h"
#include "re2/re2.h"  // from @com_googlesource_code_re2

namespace litert::lm {

namespace {

// The escape token recognized by the FC grammar. `ParserOptions.fc_escape_tag`
// is rewritten to this token before FC parsing.
constexpr absl::string_view kFcCanonicalEscape = "<escape>";

RE2 TextAndToolCodeRegex(absl::string_view code_fence_start,
                         absl::string_view code_fence_end,
                         bool escape_fence_strings) {
  // Construct the regex pattern: (non-greedy text before) <start> (non-greedy
  // code) <end>.
  std::string pattern;
  if (escape_fence_strings) {
    // QuoteMeta escapes any special regex characters in the fence strings.
    pattern = absl::StrCat("(?ms)(.*?)", RE2::QuoteMeta(code_fence_start),
                           "(.*?)", RE2::QuoteMeta(code_fence_end));
  } else {
    pattern =
        absl::StrCat("(?ms)(.*?)", code_fence_start, "(.*?)", code_fence_end);
  }
  return RE2(pattern);
}

// Advances `open_quote` (`'\0'`, `'"'`, or `'\''`) across a single line using
// `AntlrPythonLexer`'s `STRING` escape rules (`\.` consumes the next character
// within the line; a trailing `\` escapes the line's newline delimiter).
void UpdatePythonQuoteState(absl::string_view line, char& open_quote) {
  for (size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (open_quote == '\0') {
      if (c == '"' || c == '\'') {
        open_quote = c;
      }
    } else if (c == '\\') {
      ++i;
    } else if (c == open_quote) {
      open_quote = '\0';
    }
  }
}

std::string FilterLines(absl::string_view input, const RE2& regex,
                        bool skip_python_quoted_lines) {
  std::vector<absl::string_view> lines = absl::StrSplit(input, '\n');
  std::string captured_part;
  std::vector<std::string> captured_lines;
  char open_quote = '\0';

  for (absl::string_view line : lines) {
    if ((!skip_python_quoted_lines || open_quote == '\0') &&
        RE2::FullMatch(absl::StripAsciiWhitespace(line), regex,
                       &captured_part)) {
      captured_lines.push_back(captured_part);
    } else {
      captured_lines.push_back(std::string(line));
    }
    if (skip_python_quoted_lines) {
      UpdatePythonQuoteState(captured_lines.back(), open_quote);
    }
  }

  return absl::StrJoin(captured_lines, "\n");
}

bool IsStringParameter(const nlohmann::ordered_json& tools,
                       absl::string_view function_name,
                       absl::string_view param_key) {
  if (!tools.is_array()) {
    return false;
  }
  for (const auto& tool : tools) {
    if (!tool.is_object()) {
      continue;
    }
    const nlohmann::ordered_json& function =
        (tool.contains("function") && tool["function"].is_object())
            ? tool["function"]
            : tool;
    if (!function.contains("name") || !function["name"].is_string() ||
        function["name"].get<std::string>() != function_name) {
      continue;
    }
    if (!function.contains("parameters") ||
        !function["parameters"].is_object()) {
      continue;
    }
    const auto& parameters = function["parameters"];
    if (!parameters.contains("properties") ||
        !parameters["properties"].is_object()) {
      continue;
    }
    const auto& properties = parameters["properties"];
    if (!properties.contains(param_key) || !properties[param_key].is_object()) {
      continue;
    }
    const auto& prop = properties[param_key];
    if (prop.contains("type") && prop["type"].is_string()) {
      return absl::EqualsIgnoreCase(prop["type"].get<std::string>(), "string");
    }
  }
  return false;
}

absl::StatusOr<nlohmann::ordered_json> ParseRegexExpression(
    absl::string_view text,
    const std::optional<RegexParserOptions>& regex_options) {
  if (absl::StripAsciiWhitespace(text).empty()) {
    return nlohmann::ordered_json::array();
  }
  if (!regex_options.has_value() || regex_options->tool_call_regex == nullptr) {
    return absl::InvalidArgumentError(
        "regex_options.tool_call_regex must be provided for kRegex syntax.");
  }
  const RE2* tool_call_re = regex_options->tool_call_regex;
  if (!tool_call_re->ok() || tool_call_re->NumberOfCapturingGroups() < 2) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid tool_call_regex: ", tool_call_re->pattern()));
  }

  const RE2* argument_re = regex_options->argument_regex;
  if (argument_re != nullptr &&
      (!argument_re->ok() || argument_re->NumberOfCapturingGroups() < 2)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid argument_regex: ", argument_re->pattern()));
  }

  nlohmann::ordered_json tool_calls = nlohmann::ordered_json::array();
  absl::string_view input = text;
  std::string function_name;
  std::string arguments_block;
  while (RE2::FindAndConsume(&input, *tool_call_re, &function_name,
                             &arguments_block)) {
    std::string name = std::string(absl::StripAsciiWhitespace(function_name));
    nlohmann::ordered_json tool_call = nlohmann::ordered_json::object();
    tool_call["name"] = name;
    tool_call["arguments"] = nlohmann::ordered_json::object();

    if (argument_re == nullptr) {
      absl::string_view trimmed_args =
          absl::StripAsciiWhitespace(arguments_block);
      if (!trimmed_args.empty()) {
        nlohmann::ordered_json parsed_args = nlohmann::ordered_json::parse(
            trimmed_args, nullptr, /*allow_exceptions=*/false);
        if (parsed_args.is_discarded() || !parsed_args.is_object()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Failed to parse JSON arguments: ", arguments_block));
        }
        tool_call["arguments"] = std::move(parsed_args);
      }
    } else {
      absl::string_view args_input = arguments_block;
      std::string param_key;
      std::string param_value;
      while (RE2::FindAndConsume(&args_input, *argument_re, &param_key,
                                 &param_value)) {
        std::string key = std::string(absl::StripAsciiWhitespace(param_key));
        if (IsStringParameter(regex_options->tools, name, key)) {
          tool_call["arguments"][key] = param_value;
          continue;
        }
        nlohmann::ordered_json parsed_val = nlohmann::ordered_json::parse(
            param_value, nullptr, /*allow_exceptions=*/false);
        if (!parsed_val.is_discarded()) {
          tool_call["arguments"][key] = std::move(parsed_val);
        } else {
          tool_call["arguments"][key] = param_value;
        }
      }
    }
    tool_calls.push_back(std::move(tool_call));
  }

  if (tool_calls.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to match tool_call_regex in code block: ", text));
  }
  return tool_calls;
}

}  // namespace

SyntaxType GetSyntaxType(absl::string_view syntax_type) {
  static const absl::NoDestructor<
      absl::flat_hash_map<absl::string_view, SyntaxType>>
      kStringToSyntaxType({
          {"python", SyntaxType::kPython},
          {"json", SyntaxType::kJson},
          {"fc", SyntaxType::kFc},
          {"regex", SyntaxType::kRegex},
      });
  auto it = kStringToSyntaxType->find(syntax_type);
  if (it == kStringToSyntaxType->end()) {
    return SyntaxType::kUnknown;
  }
  return it->second;
}

absl::StatusOr<nlohmann::ordered_json> ParseTextAndToolCalls(
    absl::string_view response_str, absl::string_view code_fence_start,
    absl::string_view code_fence_end, SyntaxType syntax_type,
    const ParserOptions& options) {
  nlohmann::ordered_json result = nlohmann::json::object();
  // If the response is empty, return a content array with a single empty text
  // element to ensure the output format is consistent.
  if (response_str.empty()) {
    result["content"].push_back({{"type", "text"}, {"text", ""}});
    return result;
  }
  RE2 regex = TextAndToolCodeRegex(code_fence_start, code_fence_end,
                                   options.escape_fence_strings);
  if (!regex.ok()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid regex: ", regex.pattern(), " error: ", regex.error()));
  }

  std::string text;
  std::string code_block;
  absl::string_view original_response_str = response_str;
  while (RE2::Consume(&response_str, regex, &text, &code_block)) {
    // Append text to the content array.
    if (!text.empty()) {
      result["content"].push_back({{"type", "text"}, {"text", text}});
    }

    // Before parsing the code block, apply tool_code_regex to each line.
    if (!options.tool_code_regex.empty()) {
      RE2 regex(options.tool_code_regex);
      if (!regex.ok()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Invalid tool_code_regex: ", options.tool_code_regex));
      }
      code_block = FilterLines(
          code_block, regex,
          /*skip_python_quoted_lines=*/syntax_type == SyntaxType::kPython);
    }

    // Parse tool calls from the code block.
    if (!code_block.empty()) {
      absl::StatusOr<nlohmann::ordered_json> tool_calls;
      if (syntax_type == SyntaxType::kPython) {
        tool_calls = ParsePythonExpression(code_block);
      } else if (syntax_type == SyntaxType::kJson) {
        tool_calls = ParseJsonExpression(code_block);
      } else if (syntax_type == SyntaxType::kFc) {
        // The FC grammar (antlr/AntlrFcLexer.g4) is compiled with a fixed set
        // of escape tokens and cannot take the model's token at runtime. So
        // the model's escape tag is rewritten to the grammar's canonical
        // `<escape>` inside the fenced block, e.g. with `fc_escape_tag` set to
        // "<|\"|>":
        //
        //   call:f{x:<|"|>a b<|"|>}  ->  call:f{x:<escape>a b<escape>}
        //
        // Text outside the fences is not touched.
        //
        // AntlrFcLexer.g4 (and the escape stripping in rust/fc_parser.rs)
        // still accepts its other escape tokens directly. They are kept for
        // backward compatibility with earlier Gemma models that do not set
        // `fc_escape_tag`, so ESCAPE cannot be reduced to only `<escape>`.
        // Parse a rewritten copy, so `code_block` keeps the model's original
        // text for the parse-failure paths below.
        tool_calls = options.fc_escape_tag.empty()
                         ? ParseFcExpression(code_block)
                         : ParseFcExpression(absl::StrReplaceAll(
                               code_block,
                               {{options.fc_escape_tag, kFcCanonicalEscape}}));
      } else if (syntax_type == SyntaxType::kRegex) {
        tool_calls = ParseRegexExpression(code_block, options.regex_options);
      } else {
        return absl::InvalidArgumentError(absl::StrCat(
            "Unsupported syntax type: ", static_cast<int>(syntax_type)));
      }
      if (!tool_calls.ok()) {
        if (options.return_error_on_parse_failure) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Failed to parse tool calls from code block: ", code_block,
              "\nfull response: ", original_response_str,
              "\nerror: ", tool_calls.status().message()));
        }
        result["content"].push_back(
            {{"type", "text"},
             {"text", code_block},
             {"error", absl::StrCat("Failed to parse tool calls: ",
                                    tool_calls.status().message())}});
        continue;
      }
      for (const auto& tool_call : *tool_calls) {
        result["tool_calls"].push_back(
            {{"type", "function"}, {"function", tool_call}});
      }
    }
    text.clear();
    code_block.clear();
  }

  // Append the remaining text to the content array.
  if (!response_str.empty()) {
    result["content"].push_back({{"type", "text"}, {"text", response_str}});
  }

  return result;
}

}  // namespace litert::lm
