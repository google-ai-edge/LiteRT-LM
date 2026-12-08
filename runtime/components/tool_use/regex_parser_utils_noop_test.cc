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

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "runtime/components/tool_use/regex_parser_utils.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "re2/re2.h"  // from @com_googlesource_code_re2

namespace litert::lm {
namespace {

using ::testing::HasSubstr;
using ::testing::status::StatusIs;

TEST(RegexParserUtilsNoopTest, ParseRegexExpressionReturnsUnimplemented) {
  RE2 tool_call_regex(R"((\w+)\((.*)\))");
  EXPECT_THAT(ParseRegexExpression(
                  R"(tool({"x": 1}))",
                  RegexParserOptions{.tool_call_regex = &tool_call_regex}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("regex_parser_utils.cc")));
}

TEST(RegexParserUtilsNoopTest,
     ParseRegexExpressionWithNulloptReturnsUnimplemented) {
  EXPECT_THAT(ParseRegexExpression("", std::nullopt),
              StatusIs(absl::StatusCode::kUnimplemented));
}

}  // namespace
}  // namespace litert::lm
