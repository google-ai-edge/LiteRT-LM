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
#include <cstring>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert

namespace litert::omni {

std::optional<int64_t> CheckedMultiplyAtMost(int64_t a, int64_t b,
                                             int64_t limit) {
  if (a <= 0 || b <= 0 || limit <= 0 || a > limit / b) {
    return std::nullopt;
  }
  return a * b;
}

absl::StatusOr<int64_t> CheckedProductAtMost(absl::Span<const int64_t> factors,
                                             int64_t limit,
                                             absl::string_view label) {
  if (factors.empty() || limit <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        label, " must have non-empty factors and positive limit."));
  }
  int64_t prod = 1;
  for (int64_t factor : factors) {
    if (factor <= 0 || prod > limit / factor) {
      return absl::InvalidArgumentError(
          absl::StrCat(label, " overflows limit (", limit, ")."));
    }
    prod *= factor;
  }
  return prod;
}

absl::StatusOr<int64_t> CheckedNonNegSum(int64_t a, int64_t b, int64_t limit,
                                         absl::string_view label) {
  if (a < 0 || b < 0 || limit < 0 || a > limit - b) {
    return absl::InvalidArgumentError(
        absl::StrCat(label, " overflows limit (", limit, ")."));
  }
  return a + b;
}

absl::Status ValidateDistinctIndices(absl::Span<const size_t> indices,
                                     size_t limit, absl::string_view label) {
  for (size_t i = 0; i < indices.size(); ++i) {
    if (indices[i] >= limit) {
      return absl::InvalidArgumentError(absl::StrCat(
          label, " index ", indices[i], " exceeds buffer count ", limit, "."));
    }
    for (size_t j = i + 1; j < indices.size(); ++j) {
      if (indices[i] == indices[j]) {
        return absl::InvalidArgumentError(absl::StrCat(
            label, " contains duplicate buffer index ", indices[i], "."));
      }
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateFloatBuffer(const TensorBuffer& buffer,
                                 size_t expected_elements,
                                 absl::string_view buffer_name) {
  return ValidateTensorBuffer(buffer, ElementType::Float32, expected_elements,
                              buffer_name);
}

absl::Status ValidateTensorBuffer(const TensorBuffer& buffer,
                                  ElementType expected_type,
                                  size_t expected_elements,
                                  absl::string_view buffer_name) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType tensor_type,
                          buffer.TensorType());
  if (tensor_type.ElementType() != expected_type) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s buffer element type (%d) does not match expected (%d).",
        buffer_name, static_cast<int>(tensor_type.ElementType()),
        static_cast<int>(expected_type)));
  }
  LITERT_ASSIGN_OR_RETURN(const size_t num_elements,
                          tensor_type.Layout().NumElements());
  if (num_elements != expected_elements) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s buffer element count (%d) does not match expected (%d).",
        buffer_name, num_elements, expected_elements));
  }
  return absl::OkStatus();
}

absl::Status ValidateBufferTypeAndShape(
    const TensorBuffer& buffer, absl::string_view buffer_name,
    ElementType expected_type, absl::Span<const int32_t> expected_dims) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType tensor_type,
                          buffer.TensorType());
  if (tensor_type.ElementType() != expected_type) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s buffer element type (%d) does not match expected (%d).",
        buffer_name, static_cast<int>(tensor_type.ElementType()),
        static_cast<int>(expected_type)));
  }
  const auto actual_dims = tensor_type.Layout().Dimensions();
  if (actual_dims.size() != expected_dims.size()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s buffer rank (%d) does not match expected (%d).",
                        buffer_name, actual_dims.size(), expected_dims.size()));
  }
  for (size_t i = 0; i < expected_dims.size(); ++i) {
    if (actual_dims[i] != expected_dims[i]) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s buffer dim[%d] (%d) does not match expected (%d).", buffer_name,
          i, actual_dims[i], expected_dims[i]));
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateMatchingFloatStatePair(const TensorBuffer& input,
                                            const TensorBuffer& output,
                                            size_t expected_elements,
                                            absl::string_view state_name) {
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(input, expected_elements,
                                           absl::StrCat(state_name, " input")));
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType in_type, input.TensorType());
  return ValidateBufferTypeAndShape(output, absl::StrCat(state_name, " output"),
                                    ElementType::Float32,
                                    in_type.Layout().Dimensions());
}

absl::Status ZeroTensorBuffer(TensorBuffer& buffer) {
  LITERT_ASSIGN_OR_RETURN(const size_t packed_size, buffer.PackedSize());
  LITERT_ASSIGN_OR_RETURN(
      auto lock,
      TensorBufferScopedLock::Create(buffer, TensorBuffer::LockMode::kWrite));
  if (packed_size > 0) {
    std::memset(lock.second, 0, packed_size);
  }
  return absl::OkStatus();
}

absl::Status WriteIntTensorBuffer(TensorBuffer& buffer,
                                  absl::Span<const int32_t> values) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType tensor_type,
                          buffer.TensorType());
  const ElementType type = tensor_type.ElementType();
  if (type != ElementType::Int32 && type != ElementType::Int64) {
    return absl::InvalidArgumentError(
        "WriteIntTensorBuffer target element type must be Int32 or Int64.");
  }
  ABSL_RETURN_IF_ERROR(
      ValidateTensorBuffer(buffer, type, values.size(), "int_buffer"));
  if (values.empty()) {
    return absl::OkStatus();
  }
  if (type == ElementType::Int32) {
    LITERT_RETURN_IF_ERROR(buffer.Write<int32_t>(values));
    return absl::OkStatus();
  }
  std::vector<int64_t> widened(values.begin(), values.end());
  LITERT_RETURN_IF_ERROR(buffer.Write<int64_t>(absl::MakeConstSpan(widened)));
  return absl::OkStatus();
}

absl::Status WriteIntTensorBuffer(TensorBuffer& buffer,
                                  absl::Span<const int64_t> values) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType tensor_type,
                          buffer.TensorType());
  const ElementType type = tensor_type.ElementType();
  if (type != ElementType::Int32 && type != ElementType::Int64) {
    return absl::InvalidArgumentError(
        "WriteIntTensorBuffer target element type must be Int32 or Int64.");
  }
  ABSL_RETURN_IF_ERROR(
      ValidateTensorBuffer(buffer, type, values.size(), "int_buffer"));
  if (values.empty()) {
    return absl::OkStatus();
  }
  if (type == ElementType::Int64) {
    LITERT_RETURN_IF_ERROR(buffer.Write<int64_t>(values));
    return absl::OkStatus();
  }
  std::vector<int32_t> narrowed;
  narrowed.reserve(values.size());
  for (int64_t v : values) {
    if (v < std::numeric_limits<int32_t>::min() ||
        v > std::numeric_limits<int32_t>::max()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "WriteIntTensorBuffer value (", v, ") overflows Int32 target."));
    }
    narrowed.push_back(static_cast<int32_t>(v));
  }
  LITERT_RETURN_IF_ERROR(buffer.Write<int32_t>(absl::MakeConstSpan(narrowed)));
  return absl::OkStatus();
}

absl::StatusOr<std::vector<float>> ReadFloatVector(
    const TensorBuffer& buffer, absl::string_view buffer_name) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType tensor_type,
                          buffer.TensorType());
  if (tensor_type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s buffer element type (%d) does not match Float32.", buffer_name,
        static_cast<int>(tensor_type.ElementType())));
  }
  LITERT_ASSIGN_OR_RETURN(const size_t num_elements,
                          tensor_type.Layout().NumElements());
  std::vector<float> out(num_elements);
  if (num_elements > 0) {
    LITERT_RETURN_IF_ERROR(
        const_cast<TensorBuffer&>(buffer).Read<float>(absl::MakeSpan(out)));
  }
  return out;
}

absl::StatusOr<std::vector<float>> ReadFloatVector(
    const TensorBuffer& buffer, size_t expected_elements,
    absl::string_view buffer_name) {
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(buffer, expected_elements, buffer_name));
  std::vector<float> out(expected_elements);
  if (expected_elements > 0) {
    LITERT_RETURN_IF_ERROR(
        const_cast<TensorBuffer&>(buffer).Read<float>(absl::MakeSpan(out)));
  }
  return out;
}

absl::Status WriteFloatVector(TensorBuffer& buffer,
                              absl::Span<const float> values,
                              absl::string_view buffer_name) {
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffer, values.size(), buffer_name));
  if (!values.empty()) {
    LITERT_RETURN_IF_ERROR(buffer.Write<float>(values));
  }
  return absl::OkStatus();
}

absl::Status WirePingPongBuffers(
    absl::Span<const TensorBuffer> bank0_inputs,
    absl::Span<const TensorBuffer> bank0_outputs,
    absl::Span<const PingPongStatePair> state_pairs,
    std::vector<TensorBuffer>& bank1_inputs,
    std::vector<TensorBuffer>& bank1_outputs) {
  std::vector<size_t> in_indices;
  std::vector<size_t> out_indices;
  in_indices.reserve(state_pairs.size());
  out_indices.reserve(state_pairs.size());
  absl::flat_hash_map<size_t, size_t> in_to_out;
  absl::flat_hash_map<size_t, size_t> out_to_in;
  for (const PingPongStatePair& pair : state_pairs) {
    in_indices.push_back(pair.input_index);
    out_indices.push_back(pair.output_index);
    in_to_out.emplace(pair.input_index, pair.output_index);
    out_to_in.emplace(pair.output_index, pair.input_index);
  }
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(in_indices, bank0_inputs.size(),
                                               "ping-pong input"));
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(
      out_indices, bank0_outputs.size(), "ping-pong output"));
  for (const PingPongStatePair& pair : state_pairs) {
    LITERT_ASSIGN_OR_RETURN(const RankedTensorType in_type,
                            bank0_inputs[pair.input_index].TensorType());
    // Validate layout element-count arithmetic against overflow.
    LITERT_ASSIGN_OR_RETURN([[maybe_unused]] const size_t num_elems,
                            in_type.Layout().NumElements());
    ABSL_RETURN_IF_ERROR(ValidateBufferTypeAndShape(
        bank0_outputs[pair.output_index], "ping-pong output",
        in_type.ElementType(), in_type.Layout().Dimensions()));
  }

  std::vector<TensorBuffer> next_inputs;
  next_inputs.reserve(bank0_inputs.size());
  for (size_t i = 0; i < bank0_inputs.size(); ++i) {
    auto it = in_to_out.find(i);
    const TensorBuffer& src =
        (it != in_to_out.end()) ? bank0_outputs[it->second] : bank0_inputs[i];
    LITERT_ASSIGN_OR_RETURN(TensorBuffer dup, src.Duplicate());
    next_inputs.push_back(std::move(dup));
  }

  std::vector<TensorBuffer> next_outputs;
  next_outputs.reserve(bank0_outputs.size());
  for (size_t i = 0; i < bank0_outputs.size(); ++i) {
    auto it = out_to_in.find(i);
    const TensorBuffer& src =
        (it != out_to_in.end()) ? bank0_inputs[it->second] : bank0_outputs[i];
    LITERT_ASSIGN_OR_RETURN(TensorBuffer dup, src.Duplicate());
    next_outputs.push_back(std::move(dup));
  }

  bank1_inputs = std::move(next_inputs);
  bank1_outputs = std::move(next_outputs);
  return absl::OkStatus();
}

bool IsTargetDeviceBuffer(const TensorBuffer& buffer,
                          LiteRtTensorBufferType target_type) {
  auto type = buffer.BufferType();
  return type.HasValue() &&
         static_cast<LiteRtTensorBufferType>(*type) == target_type;
}

bool IsDenseRowMajorLayout(const Layout& layout) {
  if (!layout.HasStrides()) {
    return true;
  }
  const auto dims = layout.Dimensions();
  const auto strides = layout.Strides();
  if (dims.size() != strides.size()) {
    return false;
  }
  uint64_t expected_stride = 1;
  for (size_t i = dims.size(); i > 0; --i) {
    const size_t idx = i - 1;
    if (dims[idx] <= 0) {
      return false;
    }
    if (static_cast<uint64_t>(strides[idx]) != expected_stride) {
      return false;
    }
    expected_stride *= static_cast<uint64_t>(dims[idx]);
  }
  return true;
}

bool TryLinkDeviceBuffers(const TensorBuffer& src, TensorBuffer& dst,
                          LiteRtTensorBufferType target_type) {
  if (!IsTargetDeviceBuffer(src, target_type) ||
      !IsTargetDeviceBuffer(dst, target_type)) {
    return false;
  }
  auto src_type = src.TensorType();
  auto dst_type = dst.TensorType();
  auto src_size = src.Size();
  auto dst_size = dst.Size();
  auto src_packed = src.PackedSize();
  auto dst_packed = dst.PackedSize();
  auto src_offset = src.Offset();
  auto dst_offset = dst.Offset();
  if (!src_type.HasValue() || !dst_type.HasValue() || *src_type != *dst_type ||
      !src_size.HasValue() || !dst_size.HasValue() || *src_size != *dst_size ||
      !src_packed.HasValue() || !dst_packed.HasValue() ||
      *src_packed != *dst_packed || !src_offset.HasValue() ||
      !dst_offset.HasValue() || *src_offset != 0 || *dst_offset != 0) {
    return false;
  }
  auto dup = src.Duplicate();
  if (!dup.HasValue()) {
    return false;
  }
  dst = std::move(*dup);
  return true;
}

}  // namespace litert::omni
