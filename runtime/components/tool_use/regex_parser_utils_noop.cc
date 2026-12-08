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

#include <optional>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/tool_use/regex_parser_utils.h"

namespace litert::lm {
namespace {

constexpr absl::string_view kRegexToolUseParsingDisabled =
    "Regex tool use parsing is disabled in this build: the no-op regex parser "
    "is linked. Link regex_parser_utils.cc instead of "
    "regex_parser_utils_noop.cc to enable it.";

}  // namespace

absl::StatusOr<nlohmann::ordered_json> ParseRegexExpression(
    absl::string_view /*text*/,
    const std::optional<RegexParserOptions>& /*regex_options*/) {
  return absl::UnimplementedError(kRegexToolUseParsingDisabled);
}

}  // namespace litert::lm
