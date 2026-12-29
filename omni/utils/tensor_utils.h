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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_TENSOR_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_TENSOR_UTILS_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert

namespace litert::omni {

// Upper bound on float32 tensor element counts so `elements * sizeof(float)`
// never overflows signed 32-bit byte-size arithmetic.
inline constexpr int64_t kMaxFloatBufferElements =
    static_cast<int64_t>(std::numeric_limits<int>::max()) /
    static_cast<int64_t>(sizeof(float));

// Input/output buffer index pair swapped between ping-pong banks.
struct PingPongStatePair {
  size_t input_index = 0;
  size_t output_index = 0;
};

// Returns `a * b` if both are positive and their product is at most `limit`.
std::optional<int64_t> CheckedMultiplyAtMost(
    int64_t a, int64_t b, int64_t limit = std::numeric_limits<int64_t>::max());

// Returns the positive product of `factors` if non-empty, all factors are > 0,
// and the product does not exceed `limit`.
absl::StatusOr<int64_t> CheckedProductAtMost(
    absl::Span<const int64_t> factors, int64_t limit,
    absl::string_view label = "tensor elements");

// Returns `a + b` if both are non-negative and `a + b <= limit`.
absl::StatusOr<int64_t> CheckedNonNegSum(int64_t a, int64_t b, int64_t limit,
                                         absl::string_view label = "sum");

// Validates that every index in `indices` is strictly less than `limit` and no
// index appears more than once.
absl::Status ValidateDistinctIndices(absl::Span<const size_t> indices,
                                     size_t limit, absl::string_view label);

// Validates that `buffer` has `expected_type` and `expected_elements` total
// elements in its layout.
//
// args
// - buffer: TensorBuffer to validate.
// - expected_type: Expected element type of `buffer`.
// - expected_elements: Expected total number of elements in `buffer`'s layout.
// - buffer_name: Human-readable buffer description included in error messages.
//
// returns
// - absl::OkStatus() if valid, or absl::InvalidArgumentError otherwise.
absl::Status ValidateTensorBuffer(const TensorBuffer& buffer,
                                  ElementType expected_type,
                                  size_t expected_elements,
                                  absl::string_view buffer_name);

// Validates that `buffer` has `ElementType::Float32` and `expected_elements`
// total elements in its layout.
//
// Equivalent to calling `ValidateTensorBuffer(buffer, ElementType::Float32,
// expected_elements, buffer_name)`.
//
// args
// - buffer: TensorBuffer to validate.
// - expected_elements: Expected number of float elements in the buffer.
// - buffer_name: Human-readable buffer description included in error messages.
//
// returns
// - absl::OkStatus() if valid, or absl::InvalidArgumentError otherwise.
absl::Status ValidateFloatBuffer(const TensorBuffer& buffer,
                                 size_t expected_elements,
                                 absl::string_view buffer_name);

// Validates that `buffer` has `expected_type` and exact shape `expected_dims`.
absl::Status ValidateBufferTypeAndShape(
    const TensorBuffer& buffer, absl::string_view buffer_name,
    ElementType expected_type, absl::Span<const int32_t> expected_dims);

// Validates that `input` and `output` are both Float32 buffers with matching
// shapes and `expected_elements` elements.
absl::Status ValidateMatchingFloatStatePair(const TensorBuffer& input,
                                            const TensorBuffer& output,
                                            size_t expected_elements,
                                            absl::string_view state_name);

// Zero-fills the packed memory of `buffer`.
absl::Status ZeroTensorBuffer(TensorBuffer& buffer);

// Writes `values` into an `Int32` or `Int64` tensor buffer (widening `int32_t`
// to `int64_t` when needed).
absl::Status WriteIntTensorBuffer(TensorBuffer& buffer,
                                  absl::Span<const int32_t> values);

// Writes `values` into an `Int64` or `Int32` tensor buffer (rejecting `int64_t`
// values outside `[INT32_MIN, INT32_MAX]` when writing to `Int32`).
absl::Status WriteIntTensorBuffer(TensorBuffer& buffer,
                                  absl::Span<const int64_t> values);

// Validates `buffer` as Float32 (optionally checking `expected_elements`) and
// returns a copy of its elements.
absl::StatusOr<std::vector<float>> ReadFloatVector(
    const TensorBuffer& buffer, absl::string_view buffer_name = "float_buffer");
absl::StatusOr<std::vector<float>> ReadFloatVector(
    const TensorBuffer& buffer, size_t expected_elements,
    absl::string_view buffer_name = "float_buffer");

// Validates `buffer` as Float32 with `values.size()` elements and writes
// `values` into it.
absl::Status WriteFloatVector(TensorBuffer& buffer,
                              absl::Span<const float> values,
                              absl::string_view buffer_name = "float_buffer");

// Duplicates `bank0_inputs` / `bank0_outputs` into `bank1_inputs` /
// `bank1_outputs`, swapping each `(input_index, output_index)` pair in
// `state_pairs` so ping-pong execution alternates state ownership without copy.
absl::Status WirePingPongBuffers(
    absl::Span<const TensorBuffer> bank0_inputs,
    absl::Span<const TensorBuffer> bank0_outputs,
    absl::Span<const PingPongStatePair> state_pairs,
    std::vector<TensorBuffer>& bank1_inputs,
    std::vector<TensorBuffer>& bank1_outputs);

// Returns true when `buffer` has `BufferType() == target_type`.
bool IsTargetDeviceBuffer(const TensorBuffer& buffer,
                          LiteRtTensorBufferType target_type);

// Returns true when `layout` has no custom strides or its strides are strictly
// dense row-major for positive dimensions.
bool IsDenseRowMajorLayout(const Layout& layout);

// Duplicates `src` into `dst` when both buffers match `target_type`, have
// identical `TensorType()`, `Size()`, and `PackedSize()`, and both have zero
// `Offset()`. Leaves `dst` untouched and returns false otherwise.
bool TryLinkDeviceBuffers(const TensorBuffer& src, TensorBuffer& dst,
                          LiteRtTensorBufferType target_type);

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_TENSOR_UTILS_H_
