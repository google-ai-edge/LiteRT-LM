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

#include "runtime/executor/state_record.h"

#include <cstdint>
#include <limits>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "litert/cc/litert_element_type.h"  // from @litert
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::litert::ElementType;
using ::testing::Eq;
using ::testing::Optional;
using ::testing::status::StatusIs;

TEST(StateRecordTest, StateElementByteWidthReturnsTheWidthOfSupportedTypes) {
  EXPECT_THAT(StateElementByteWidth(ElementType::Bool), Optional(Eq(1)));
  EXPECT_THAT(StateElementByteWidth(ElementType::Int8), Optional(Eq(1)));
  EXPECT_THAT(StateElementByteWidth(ElementType::UInt8), Optional(Eq(1)));
  EXPECT_THAT(StateElementByteWidth(ElementType::Int16), Optional(Eq(2)));
  EXPECT_THAT(StateElementByteWidth(ElementType::UInt16), Optional(Eq(2)));
  EXPECT_THAT(StateElementByteWidth(ElementType::Float16), Optional(Eq(2)));
  EXPECT_THAT(StateElementByteWidth(ElementType::Int32), Optional(Eq(4)));
  EXPECT_THAT(StateElementByteWidth(ElementType::UInt32), Optional(Eq(4)));
  EXPECT_THAT(StateElementByteWidth(ElementType::Float32), Optional(Eq(4)));
  EXPECT_THAT(StateElementByteWidth(ElementType::Int64), Optional(Eq(8)));
  EXPECT_THAT(StateElementByteWidth(ElementType::UInt64), Optional(Eq(8)));
  EXPECT_THAT(StateElementByteWidth(ElementType::Float64), Optional(Eq(8)));
}

TEST(StateRecordTest, StateElementByteWidthReturnsNulloptForOtherTypes) {
  EXPECT_FALSE(StateElementByteWidth(ElementType::None).has_value());
  // Sub-byte types have no whole number of bytes per element.
  EXPECT_FALSE(StateElementByteWidth(ElementType::Int4).has_value());
  EXPECT_FALSE(StateElementByteWidth(ElementType::TfString).has_value());
  // Floating-point types of a whole number of bytes that records do not hold.
  EXPECT_FALSE(StateElementByteWidth(ElementType::BFloat16).has_value());
  EXPECT_FALSE(StateElementByteWidth(ElementType::Float8E5M2).has_value());
}

TEST(StateRecordTest, StateRecordByteSizeMultipliesDimensionsAndElementWidth) {
  EXPECT_THAT(StateRecordByteSize({.name = "kv",
                                   .element_type = ElementType::Float32,
                                   .dimensions = {2, 3, 5}}),
              ::testing::status::IsOkAndHolds(120));
  EXPECT_THAT(StateRecordByteSize({.name = "kv",
                                   .element_type = ElementType::Int16,
                                   .dimensions = {7}}),
              ::testing::status::IsOkAndHolds(14));
}

TEST(StateRecordTest, StateRecordByteSizeOfAScalarIsTheElementWidth) {
  EXPECT_THAT(StateRecordByteSize({.name = "scalar",
                                   .element_type = ElementType::Float16,
                                   .dimensions = {}}),
              ::testing::status::IsOkAndHolds(2));
}

TEST(StateRecordTest, StateRecordByteSizeOfAnEmptyTensorIsZero) {
  EXPECT_THAT(StateRecordByteSize({.name = "empty",
                                   .element_type = ElementType::Float32,
                                   .dimensions = {4, 0, 8}}),
              ::testing::status::IsOkAndHolds(0));
  // The other dimensions would overflow on their own.
  EXPECT_THAT(StateRecordByteSize(
                  {.name = "empty",
                   .element_type = ElementType::Float32,
                   .dimensions = {std::numeric_limits<int64_t>::max(),
                                  std::numeric_limits<int64_t>::max(), 0}}),
              ::testing::status::IsOkAndHolds(0));
}

TEST(StateRecordTest, StateRecordByteSizeRejectsAnUnsupportedElementType) {
  EXPECT_THAT(StateRecordByteSize({.name = "bad",
                                   .element_type = ElementType::TfString,
                                   .dimensions = {1}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(StateRecordTest, StateRecordByteSizeRejectsANegativeDimension) {
  EXPECT_THAT(StateRecordByteSize({.name = "bad",
                                   .element_type = ElementType::Float32,
                                   .dimensions = {4, -1}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Also when another dimension makes the tensor empty.
  EXPECT_THAT(StateRecordByteSize({.name = "bad",
                                   .element_type = ElementType::Float32,
                                   .dimensions = {0, -1}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(StateRecordTest, StateRecordByteSizeRejectsASizeThatOverflows) {
  EXPECT_THAT(
      StateRecordByteSize({.name = "huge",
                           .element_type = ElementType::Float32,
                           .dimensions = {int64_t{1} << 40, int64_t{1} << 40}}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  // 2^62 elements of 4 bytes is exactly 2^64 bytes, one more than fits.
  EXPECT_THAT(StateRecordByteSize({.name = "huge",
                                   .element_type = ElementType::Float32,
                                   .dimensions = {int64_t{1} << 62}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // One element fewer fits.
  EXPECT_THAT(StateRecordByteSize({.name = "large",
                                   .element_type = ElementType::Float32,
                                   .dimensions = {(int64_t{1} << 62) - 1}}),
              ::testing::status::IsOkAndHolds(
                  std::numeric_limits<uint64_t>::max() - 3));
}

}  // namespace
}  // namespace litert::lm
