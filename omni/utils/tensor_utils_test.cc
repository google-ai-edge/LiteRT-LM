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

#include "omni/utils/tensor_utils.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/internal/litert_handle.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

TEST(TensorUtilsTest, ValidateFloatBufferChecksTypeAndCapacity) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());

  RankedTensorType float_type(ElementType::Float32, Layout(Dimensions({2, 4})));
  auto float_buf = TensorBuffer::CreateManaged(
      *env, TensorBufferType::kHostMemory, std::move(float_type),
      /*buffer_size=*/8 * sizeof(float));
  ASSERT_TRUE(float_buf.HasValue());

  EXPECT_OK(ValidateFloatBuffer(*float_buf, /*expected_elements=*/8, "hidden"));
  EXPECT_THAT(
      ValidateFloatBuffer(*float_buf, /*expected_elements=*/4, "hidden"),
      StatusIs(absl::StatusCode::kInvalidArgument));

  RankedTensorType int_type(ElementType::Int32, Layout(Dimensions({2, 4})));
  auto int_buf = TensorBuffer::CreateManaged(
      *env, TensorBufferType::kHostMemory, std::move(int_type),
      /*buffer_size=*/8 * sizeof(int32_t));
  ASSERT_TRUE(int_buf.HasValue());

  EXPECT_THAT(ValidateFloatBuffer(*int_buf, /*expected_elements=*/8, "hidden"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TensorUtilsTest, ValidateTensorBufferChecksTypeAndElementCount) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());

  RankedTensorType float_type(ElementType::Float32, Layout(Dimensions({2, 3})));
  auto float_buf = TensorBuffer::CreateManaged(
      *env, TensorBufferType::kHostMemory, std::move(float_type),
      /*buffer_size=*/6 * sizeof(float));
  ASSERT_TRUE(float_buf.HasValue());

  EXPECT_OK(ValidateTensorBuffer(*float_buf, ElementType::Float32,
                                 /*expected_elements=*/6, "embeds"));
  EXPECT_THAT(ValidateTensorBuffer(*float_buf, ElementType::Int32,
                                   /*expected_elements=*/6, "embeds"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("embeds buffer element type")));
  EXPECT_THAT(ValidateTensorBuffer(*float_buf, ElementType::Float32,
                                   /*expected_elements=*/4, "embeds"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("embeds buffer element count")));

  RankedTensorType int_type(ElementType::Int32, Layout(Dimensions({1, 5})));
  auto int_buf = TensorBuffer::CreateManaged(
      *env, TensorBufferType::kHostMemory, std::move(int_type),
      /*buffer_size=*/5 * sizeof(int32_t));
  ASSERT_TRUE(int_buf.HasValue());

  EXPECT_OK(ValidateTensorBuffer(*int_buf, ElementType::Int32,
                                 /*expected_elements=*/5, "token_ids"));
  EXPECT_THAT(ValidateTensorBuffer(*int_buf, ElementType::Int64,
                                   /*expected_elements=*/5, "token_ids"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateTensorBuffer(*int_buf, ElementType::Int32,
                                   /*expected_elements=*/10, "token_ids"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TensorUtilsTest, CheckedArithmeticAndIndexValidation) {
  EXPECT_EQ(CheckedMultiplyAtMost(3, 4, 12), 12);
  EXPECT_EQ(CheckedMultiplyAtMost(3, 5, 12), std::nullopt);
  EXPECT_EQ(CheckedMultiplyAtMost(0, 5, 12), std::nullopt);
  EXPECT_EQ(CheckedMultiplyAtMost(-1, 5, 12), std::nullopt);
  EXPECT_EQ(CheckedMultiplyAtMost(3, 0, 12), std::nullopt);
  EXPECT_EQ(CheckedMultiplyAtMost(3, -2, 12), std::nullopt);
  EXPECT_EQ(CheckedMultiplyAtMost(3, 4, 0), std::nullopt);
  EXPECT_EQ(CheckedMultiplyAtMost(3, 4, -5), std::nullopt);

  EXPECT_THAT(CheckedProductAtMost({2, 3, 4}, kMaxFloatBufferElements, "prod"),
              IsOkAndHolds(24));
  EXPECT_THAT(CheckedProductAtMost({3, 4}, 12, "prod"), IsOkAndHolds(12));
  EXPECT_THAT(CheckedProductAtMost({3, 4}, 11, "prod"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CheckedProductAtMost({kMaxFloatBufferElements, 2},
                                   kMaxFloatBufferElements, "prod"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CheckedProductAtMost({}, 12, "prod"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CheckedProductAtMost({2, 3}, 0, "prod"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CheckedProductAtMost({2, 3}, -1, "prod"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CheckedProductAtMost({2, 0, 3}, 100, "prod"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CheckedProductAtMost({2, -3}, 100, "prod"),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(CheckedNonNegSum(10, 5, 15, "sum"), IsOkAndHolds(15));
  EXPECT_THAT(CheckedNonNegSum(0, 0, 0, "sum"), IsOkAndHolds(0));
  EXPECT_THAT(CheckedNonNegSum(10, 6, 15, "sum"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CheckedNonNegSum(-1, 5, 15, "sum"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CheckedNonNegSum(5, -1, 15, "sum"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CheckedNonNegSum(0, 0, -1, "sum"),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_OK(ValidateDistinctIndices({}, 0, "kv"));
  EXPECT_OK(ValidateDistinctIndices({0, 2, 1}, 3, "kv"));
  EXPECT_THAT(ValidateDistinctIndices({0, 3}, 3, "kv"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateDistinctIndices({1, 1}, 3, "kv"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TensorUtilsTest, ShapeFloatIntZeroAndPingPongHelpers) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());

  auto make_f32 = [&](std::vector<int32_t> dims) {
    size_t n = 1;
    for (int32_t d : dims) n *= static_cast<size_t>(d);
    RankedTensorType t(ElementType::Float32,
                       Layout(Dimensions(dims.begin(), dims.end())));
    return TensorBuffer::CreateManaged(*env, TensorBufferType::kHostMemory,
                                       std::move(t), n * sizeof(float));
  };

  auto f_in = make_f32({1, 4});
  auto f_out = make_f32({1, 4});
  auto f_other = make_f32({2, 2});
  auto f_empty = make_f32({0});
  ASSERT_TRUE(f_in.HasValue());
  ASSERT_TRUE(f_out.HasValue());
  ASSERT_TRUE(f_other.HasValue());
  ASSERT_TRUE(f_empty.HasValue());

  RankedTensorType i32_t(ElementType::Int32, Layout(Dimensions({1, 2})));
  auto i32_buf =
      TensorBuffer::CreateManaged(*env, TensorBufferType::kHostMemory,
                                  std::move(i32_t), 2 * sizeof(int32_t));
  ASSERT_TRUE(i32_buf.HasValue());

  // ValidateBufferTypeAndShape: ok, element-type mismatch, rank mismatch,
  // and dimension mismatch.
  EXPECT_OK(ValidateBufferTypeAndShape(*f_in, "f_in", ElementType::Float32,
                                       std::vector<int32_t>{1, 4}));
  EXPECT_THAT(
      ValidateBufferTypeAndShape(*i32_buf, "i32_buf", ElementType::Float32,
                                 std::vector<int32_t>{1, 2}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("element type")));
  EXPECT_THAT(ValidateBufferTypeAndShape(*f_in, "f_in", ElementType::Float32,
                                         std::vector<int32_t>{1, 2, 2}),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("rank")));
  EXPECT_THAT(
      ValidateBufferTypeAndShape(*f_other, "f_other", ElementType::Float32,
                                 std::vector<int32_t>{1, 4}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("dim[0]")));

  // ValidateMatchingFloatStatePair: ok, invalid input, mismatched output.
  EXPECT_OK(ValidateMatchingFloatStatePair(*f_in, *f_out, 4, "kv"));
  EXPECT_THAT(ValidateMatchingFloatStatePair(*i32_buf, *f_out, 2, "kv"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateMatchingFloatStatePair(*f_in, *f_out, 8, "kv"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateMatchingFloatStatePair(*f_in, *f_other, 4, "kv"),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Float read/write + zeroing (including zero-element and error cases).
  EXPECT_OK(WriteFloatVector(*f_in, {1.5f, -2.0f, 3.25f, 4.0f}, "f_in"));
  EXPECT_THAT(WriteFloatVector(*f_in, {1.0f, 2.0f}, "f_in"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(WriteFloatVector(*i32_buf, {1.0f, 2.0f}, "i32_buf"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ASSERT_OK_AND_ASSIGN(std::vector<float> read_back,
                       ReadFloatVector(*f_in, 4, "f_in"));
  EXPECT_THAT(read_back, ElementsAre(1.5f, -2.0f, 3.25f, 4.0f));
  EXPECT_THAT(ReadFloatVector(*f_in, 2, "f_in"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ReadFloatVector(*i32_buf, "i32_buf"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not match Float32")));
  EXPECT_THAT(ReadFloatVector(*i32_buf, 2, "i32_buf"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_OK(ZeroTensorBuffer(*f_in));
  ASSERT_OK_AND_ASSIGN(std::vector<float> zeroed,
                       ReadFloatVector(*f_in, "f_in"));
  EXPECT_THAT(zeroed, ElementsAre(0.0f, 0.0f, 0.0f, 0.0f));

  EXPECT_OK(WriteFloatVector(*f_empty, {}, "f_empty"));
  EXPECT_THAT(ReadFloatVector(*f_empty, "f_empty"), IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(ReadFloatVector(*f_empty, 0, "f_empty"), IsOkAndHolds(IsEmpty()));
  EXPECT_OK(ZeroTensorBuffer(*f_empty));

  // Int32 + Int64 writes (direct, widening, narrowing, boundary, and errors).
  RankedTensorType i64_t(ElementType::Int64, Layout(Dimensions({1, 2})));
  auto i64_buf =
      TensorBuffer::CreateManaged(*env, TensorBufferType::kHostMemory,
                                  std::move(i64_t), 2 * sizeof(int64_t));
  ASSERT_TRUE(i64_buf.HasValue());
  EXPECT_OK(WriteIntTensorBuffer(*i64_buf, std::vector<int32_t>{7, -9}));
  int64_t got64[2] = {};
  ASSERT_TRUE(i64_buf->Read<int64_t>(absl::MakeSpan(got64)).HasValue());
  EXPECT_THAT(got64, ElementsAre(7LL, -9LL));

  EXPECT_OK(WriteIntTensorBuffer(
      *i64_buf, std::vector<int64_t>{1LL << 40, -(1LL << 40)}));
  ASSERT_TRUE(i64_buf->Read<int64_t>(absl::MakeSpan(got64)).HasValue());
  EXPECT_THAT(got64, ElementsAre(1LL << 40, -(1LL << 40)));

  EXPECT_OK(WriteIntTensorBuffer(*i32_buf, std::vector<int32_t>{13, -27}));
  int32_t got32[2] = {};
  ASSERT_TRUE(i32_buf->Read<int32_t>(absl::MakeSpan(got32)).HasValue());
  EXPECT_THAT(got32, ElementsAre(13, -27));

  EXPECT_OK(WriteIntTensorBuffer(*i32_buf, std::vector<int64_t>{42, -11}));
  ASSERT_TRUE(i32_buf->Read<int32_t>(absl::MakeSpan(got32)).HasValue());
  EXPECT_THAT(got32, ElementsAre(42, -11));

  constexpr int64_t kI32Min = std::numeric_limits<int32_t>::min();
  constexpr int64_t kI32Max = std::numeric_limits<int32_t>::max();
  EXPECT_OK(
      WriteIntTensorBuffer(*i32_buf, std::vector<int64_t>{kI32Min, kI32Max}));
  ASSERT_TRUE(i32_buf->Read<int32_t>(absl::MakeSpan(got32)).HasValue());
  EXPECT_THAT(got32, ElementsAre(std::numeric_limits<int32_t>::min(),
                                 std::numeric_limits<int32_t>::max()));

  EXPECT_THAT(
      WriteIntTensorBuffer(*i32_buf, std::vector<int64_t>{kI32Max + 1, 0}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      WriteIntTensorBuffer(*i32_buf, std::vector<int64_t>{kI32Min - 1, 0}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(WriteIntTensorBuffer(*i32_buf, std::vector<int32_t>{1}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(WriteIntTensorBuffer(*i32_buf, std::vector<int64_t>{1}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(WriteIntTensorBuffer(*f_in, std::vector<int32_t>{1, 2, 3, 4}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(WriteIntTensorBuffer(*f_in, std::vector<int64_t>{1, 2, 3, 4}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Empty spans on zero-element tensors succeed cleanly without UB.
  RankedTensorType empty_i32_t(ElementType::Int32, Layout(Dimensions({0})));
  auto empty_i32_buf = TensorBuffer::CreateManaged(
      *env, TensorBufferType::kHostMemory, std::move(empty_i32_t), 0);
  ASSERT_TRUE(empty_i32_buf.HasValue());
  EXPECT_OK(WriteIntTensorBuffer(*empty_i32_buf, absl::Span<const int32_t>{}));
  EXPECT_OK(WriteIntTensorBuffer(*empty_i32_buf, absl::Span<const int64_t>{}));
}

TEST(TensorUtilsTest, WirePingPongBuffersSwapsPassesThroughAndIsAtomic) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());

  auto make_f32 = [&](std::vector<int32_t> dims,
                      absl::Span<const float> init_vals) {
    size_t n = 1;
    for (int32_t d : dims) n *= static_cast<size_t>(d);
    RankedTensorType t(ElementType::Float32,
                       Layout(Dimensions(dims.begin(), dims.end())));
    auto buf = TensorBuffer::CreateManaged(*env, TensorBufferType::kHostMemory,
                                           std::move(t), n * sizeof(float));
    EXPECT_TRUE(buf.HasValue());
    EXPECT_OK(WriteFloatVector(*buf, init_vals, "init"));
    return std::move(*buf);
  };

  // bank0_in = [shared_in (0), state_in (1)]
  // bank0_out = [state_out (0), shared_out (1)]
  std::vector<TensorBuffer> bank0_in;
  bank0_in.push_back(make_f32({1, 2}, {10.0f, 20.0f}));
  bank0_in.push_back(make_f32({1, 4}, {1.0f, 2.0f, 3.0f, 4.0f}));
  std::vector<TensorBuffer> bank0_out;
  bank0_out.push_back(make_f32({1, 4}, {5.0f, 6.0f, 7.0f, 8.0f}));
  bank0_out.push_back(make_f32({1, 2}, {30.0f, 40.0f}));

  std::vector<TensorBuffer> bank1_in;
  std::vector<TensorBuffer> bank1_out;
  ASSERT_OK(WirePingPongBuffers(bank0_in, bank0_out,
                                {{/*input_index=*/1, /*output_index=*/0}},
                                bank1_in, bank1_out));
  ASSERT_EQ(bank1_in.size(), 2);
  ASSERT_EQ(bank1_out.size(), 2);
  EXPECT_THAT(ReadFloatVector(bank1_in[0], 2, "b1_shared_in"),
              IsOkAndHolds(ElementsAre(10.0f, 20.0f)));
  EXPECT_THAT(ReadFloatVector(bank1_in[1], 4, "b1_state_in"),
              IsOkAndHolds(ElementsAre(5.0f, 6.0f, 7.0f, 8.0f)));
  EXPECT_THAT(ReadFloatVector(bank1_out[0], 4, "b1_state_out"),
              IsOkAndHolds(ElementsAre(1.0f, 2.0f, 3.0f, 4.0f)));
  EXPECT_THAT(ReadFloatVector(bank1_out[1], 2, "b1_shared_out"),
              IsOkAndHolds(ElementsAre(30.0f, 40.0f)));

  // Aliasing bank0_* and bank1_* must swap/duplicate safely without UB.
  ASSERT_OK(WirePingPongBuffers(bank1_in, bank1_out,
                                {{/*input_index=*/1, /*output_index=*/0}},
                                bank1_in, bank1_out));
  ASSERT_EQ(bank1_in.size(), 2);
  ASSERT_EQ(bank1_out.size(), 2);
  EXPECT_THAT(ReadFloatVector(bank1_in[0], 2, "aliased_shared_in"),
              IsOkAndHolds(ElementsAre(10.0f, 20.0f)));
  EXPECT_THAT(ReadFloatVector(bank1_in[1], 4, "aliased_state_in"),
              IsOkAndHolds(ElementsAre(1.0f, 2.0f, 3.0f, 4.0f)));
  EXPECT_THAT(ReadFloatVector(bank1_out[0], 4, "aliased_state_out"),
              IsOkAndHolds(ElementsAre(5.0f, 6.0f, 7.0f, 8.0f)));
  EXPECT_THAT(ReadFloatVector(bank1_out[1], 2, "aliased_shared_out"),
              IsOkAndHolds(ElementsAre(30.0f, 40.0f)));

  // Pre-populate bank1_* with sentinel buffers and verify every error path
  // leaves bank1_in / bank1_out completely untouched.
  bank1_in.clear();
  bank1_in.push_back(make_f32({1, 2}, {99.0f, 98.0f}));
  bank1_out.clear();
  bank1_out.push_back(make_f32({1, 2}, {77.0f, 76.0f}));
  auto expect_sentinels_untouched = [&]() {
    ASSERT_EQ(bank1_in.size(), 1);
    ASSERT_EQ(bank1_out.size(), 1);
    EXPECT_THAT(ReadFloatVector(bank1_in[0], 2, "sentinel_in"),
                IsOkAndHolds(ElementsAre(99.0f, 98.0f)));
    EXPECT_THAT(ReadFloatVector(bank1_out[0], 2, "sentinel_out"),
                IsOkAndHolds(ElementsAre(77.0f, 76.0f)));
  };

  // Out-of-range and duplicate input/output indices.
  EXPECT_THAT(
      WirePingPongBuffers(bank0_in, bank0_out, {{2, 0}}, bank1_in, bank1_out),
      StatusIs(absl::StatusCode::kInvalidArgument));
  expect_sentinels_untouched();

  EXPECT_THAT(WirePingPongBuffers(bank0_in, bank0_out, {{0, 0}, {0, 1}},
                                  bank1_in, bank1_out),
              StatusIs(absl::StatusCode::kInvalidArgument));
  expect_sentinels_untouched();

  EXPECT_THAT(
      WirePingPongBuffers(bank0_in, bank0_out, {{0, 2}}, bank1_in, bank1_out),
      StatusIs(absl::StatusCode::kInvalidArgument));
  expect_sentinels_untouched();

  EXPECT_THAT(WirePingPongBuffers(bank0_in, bank0_out, {{0, 0}, {1, 0}},
                                  bank1_in, bank1_out),
              StatusIs(absl::StatusCode::kInvalidArgument));
  expect_sentinels_untouched();

  // Mismatched shape between paired state input (1x2) and output (1x4).
  EXPECT_THAT(
      WirePingPongBuffers(bank0_in, bank0_out, {{0, 0}}, bank1_in, bank1_out),
      StatusIs(absl::StatusCode::kInvalidArgument));
  expect_sentinels_untouched();

  // Mismatched element type between paired state input and output.
  RankedTensorType i32_t(ElementType::Int32, Layout(Dimensions({1, 4})));
  auto i32_out =
      TensorBuffer::CreateManaged(*env, TensorBufferType::kHostMemory,
                                  std::move(i32_t), 4 * sizeof(int32_t));
  ASSERT_TRUE(i32_out.HasValue());
  std::vector<TensorBuffer> mismatched_out;
  mismatched_out.push_back(std::move(*i32_out));
  EXPECT_THAT(WirePingPongBuffers(bank0_in, mismatched_out, {{1, 0}}, bank1_in,
                                  bank1_out),
              StatusIs(absl::StatusCode::kInvalidArgument));
  expect_sentinels_untouched();

  // Mid-loop Duplicate() failure in next_inputs (non-owned buffer at index 1).
  TensorBuffer owned_backing = make_f32({1, 2}, {1.0f, 2.0f});
  std::vector<TensorBuffer> non_owned_in;
  non_owned_in.push_back(make_f32({1, 2}, {3.0f, 4.0f}));
  non_owned_in.push_back(TensorBuffer::WrapCObject(
      env->GetHolder(), owned_backing.Get(), OwnHandle::kNo));
  EXPECT_THAT(
      WirePingPongBuffers(non_owned_in, bank0_out, {}, bank1_in, bank1_out),
      StatusIs(absl::StatusCode::kInvalidArgument));
  expect_sentinels_untouched();

  // Mid-loop Duplicate() failure in next_outputs (after next_inputs succeeds).
  std::vector<TensorBuffer> non_owned_out;
  non_owned_out.push_back(make_f32({1, 2}, {5.0f, 6.0f}));
  non_owned_out.push_back(TensorBuffer::WrapCObject(
      env->GetHolder(), owned_backing.Get(), OwnHandle::kNo));
  EXPECT_THAT(
      WirePingPongBuffers(bank0_in, non_owned_out, {}, bank1_in, bank1_out),
      StatusIs(absl::StatusCode::kInvalidArgument));
  expect_sentinels_untouched();
}

}  // namespace
}  // namespace litert::omni
