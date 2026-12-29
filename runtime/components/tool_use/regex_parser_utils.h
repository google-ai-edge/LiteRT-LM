// Copyright 2026 The Google AI Edge Authors.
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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_TOOL_USE_REGEX_PARSER_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_TOOL_USE_REGEX_PARSER_UTILS_H_

#include <optional>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "re2/re2.h"  // from @com_googlesource_code_re2

namespace litert::lm {

// Options specific to `SyntaxType::kRegex` tool call parsing.
struct RegexParserOptions {
  // Precompiled regex for extracting (1) function name and (2) arguments block
  // from a fenced tool call block. Required.
  const RE2* tool_call_regex = nullptr;

  // Optional precompiled regex for extracting (1) parameter key and (2)
  // parameter value from the arguments block. If null, the arguments block is
  // parsed as a JSON object.
  const RE2* argument_regex = nullptr;

  // Tool declarations (JSON array) used to determine parameter types (e.g.,
  // preserving string-typed parameters as raw strings without JSON coercion).
  nlohmann::ordered_json tools = nlohmann::ordered_json::array();
};

// Parses a string containing tool calls using `regex_options`.
//
// Returns a JSON array of parsed tool calls, or an empty array when `text` is
// empty or whitespace-only. Each element has the shape:
// ```json
// {
//   "name": "tool_name",
//   "arguments": {
//     "param_1": 7,
//     "param_2": "foo"
//   }
// }
// ```
// When `regex_options->argument_regex` is null, each matched arguments block is
// parsed as a JSON object. Otherwise, key/value pairs are extracted repeatedly;
// parameters typed as `"string"` in `regex_options->tools` are kept as raw
// strings, and other values are parsed as JSON (falling back to Python-style
// `True`/`False` booleans, then raw strings if parsing fails).
//
// Returns:
// - `InvalidArgumentError` if `regex_options` or `tool_call_regex` is missing,
//   `tool_call_regex` (or a non-null `argument_regex`) is invalid or has fewer
//   than 2 capturing groups, a non-empty arguments block fails to parse as a
//   JSON object (when `argument_regex` is null), or `tool_call_regex` produces
//   no matches in non-whitespace `text`.
// - `UnimplementedError` when linked with `regex_parser_utils_noop.cc`.
absl::StatusOr<nlohmann::ordered_json> ParseRegexExpression(
    absl::string_view text,
    const std::optional<RegexParserOptions>& regex_options);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_TOOL_USE_REGEX_PARSER_UTILS_H_
