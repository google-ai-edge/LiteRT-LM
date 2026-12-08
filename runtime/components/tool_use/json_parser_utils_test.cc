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

#include "runtime/components/tool_use/json_parser_utils.h"

#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/util/test_utils.h"  // NOLINT

namespace {

using ::litert::lm::ParseJsonExpression;
using ::testing::HasSubstr;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

TEST(JsonParserUtilsTest, ParseSingleToolCall) {
  EXPECT_THAT(ParseJsonExpression(R"json({
                "name": "print",
                "arguments": {
                  "x": 1
                }
              })json"),
              IsOkAndHolds(nlohmann::ordered_json::parse(R"json([{
                "name": "print",
                "arguments": {
                  "x": 1
                }
              }])json")));
}

TEST(JsonParserUtilsTest, ParseMultipleToolCalls) {
  EXPECT_THAT(ParseJsonExpression(R"json([
                {
                  "name": "func1",
                  "arguments": {
                    "a": "hello"
                  }
                },
                {
                  "name": "func2",
                  "arguments": {
                    "b": true,
                    "c": null
                  }
                }
              ])json"),
              IsOkAndHolds(nlohmann::ordered_json::parse(R"json([
                {
                  "name": "func1",
                  "arguments": {
                    "a": "hello"
                  }
                },
                {
                  "name": "func2",
                  "arguments": {
                    "b": true,
                    "c": null
                  }
                }
              ])json")));
}

TEST(JsonParserUtilsTest, ParseEmptyArguments) {
  EXPECT_THAT(ParseJsonExpression(R"json({
                "name": "empty_args_func",
                "arguments": {}
              })json"),
              IsOkAndHolds(nlohmann::ordered_json::parse(R"json([{
                "name": "empty_args_func",
                "arguments": {}
              }])json")));
}

TEST(JsonParserUtilsTest, ParseComplexArguments) {
  EXPECT_THAT(ParseJsonExpression(R"json({
                "name": "complex_func",
                "arguments": {
                  "str_arg": "value",
                  "int_arg": 123,
                  "float_arg": -4.5,
                  "bool_arg": false,
                  "null_arg": null,
                  "list_arg": [1, "two", true, null, {"nested_key": "nested_val"}],
                  "obj_arg": {
                    "key1": "val1",
                    "key2": [10, 20]
                  }
                }
              })json"),
              IsOkAndHolds(nlohmann::ordered_json::parse(R"json([{
                "name": "complex_func",
                "arguments": {
                  "str_arg": "value",
                  "int_arg": 123,
                  "float_arg": -4.5,
                  "bool_arg": false,
                  "null_arg": null,
                  "list_arg": [
                    1,
                    "two",
                    true,
                    null,
                    {
                      "nested_key": "nested_val"
                    }
                  ],
                  "obj_arg": {
                    "key1": "val1",
                    "key2": [
                      10,
                      20
                    ]
                  }
                }
              }])json")));
}

TEST(JsonParserUtilsTest, InvalidJson) {
  EXPECT_THAT(ParseJsonExpression(R"json({
                "name": "bad_tool_call",
                "arguments": {
                  "x": 1, // Missing closing brace
              })json"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(JsonParserUtilsTest, MissingName) {
  EXPECT_THAT(ParseJsonExpression(R"json({
                "arguments": { "x": 1 }
              })json"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(JsonParserUtilsTest, ArgumentsNotObject) {
  EXPECT_THAT(ParseJsonExpression(R"json({
                "name": "wrong_args",
                "arguments": [1, 2, 3]
              })json"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(JsonParserUtilsTest, EmptyInputString) {
  EXPECT_THAT(ParseJsonExpression(""),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(JsonParserUtilsTest, EmptyJsonArray) {
  EXPECT_THAT(ParseJsonExpression("[]"),
              IsOkAndHolds(nlohmann::ordered_json::parse("[]")));
}

// Model output may not be NUL-terminated or valid UTF-8.

TEST(JsonParserUtilsTest, UsesViewSizeInsteadOfNulTerminator) {
  constexpr absl::string_view kToolCall =
      R"json({"name":"print","arguments":{"x":1}})json";
  const nlohmann::ordered_json expected =
      nlohmann::ordered_json::parse(R"json([{
        "name": "print",
        "arguments": {
          "x": 1
        }
      }])json");

  // A view into a larger buffer; the trailing "]]]" must not be read.
  constexpr absl::string_view kBuffer =
      R"json([[[{"name":"print","arguments":{"x":1}}]]])json";
  const absl::string_view sub_view = kBuffer.substr(3, kToolCall.size());
  ASSERT_EQ(sub_view, kToolCall);
  EXPECT_THAT(ParseJsonExpression(sub_view), IsOkAndHolds(expected));

  // No terminator; ASan catches a read past the end.
  const std::vector<char> unterminated(kToolCall.begin(), kToolCall.end());
  EXPECT_THAT(ParseJsonExpression(
                  absl::string_view(unterminated.data(), unterminated.size())),
              IsOkAndHolds(expected));
}

TEST(JsonParserUtilsTest, DefaultConstructedViewIsEmptyInput) {
  // The data pointer is null. Empty input is not valid JSON.
  EXPECT_THAT(ParseJsonExpression(absl::string_view()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(JsonParserUtilsTest, EmbeddedNulDoesNotEndInput) {
  // The "]]]" after the NUL must reach the parser and fail.
  std::string text = R"json({"name":"print","arguments":{"x":1}})json";
  text.push_back('\0');
  text.append("]]]");
  EXPECT_THAT(ParseJsonExpression(text),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(JsonParserUtilsTest, InvalidUtf8ReturnsError) {
  EXPECT_THAT(ParseJsonExpression(
                  "{\"name\":\"print\",\"arguments\":{\"x\":\"\xFF\xFE\"}}"),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("UTF-8")));
}

TEST(JsonParserUtilsTest, ViewEndingInsideMultiByteCharacterReturnsError) {
  // The view ends inside a two-byte character (C3 A9).
  constexpr absl::string_view kText = "{\"name\":\"\xC3\xA9";
  EXPECT_THAT(ParseJsonExpression(kText.substr(0, kText.size() - 1)),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("UTF-8")));
}

}  // namespace
