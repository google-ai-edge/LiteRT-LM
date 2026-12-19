// Copyright 2026 Google LLC.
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

#include "runtime/executor/npu/llm_litert_npu_kv_cache.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if defined(__ANDROID__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_layout.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/npu/llm_litert_npu_compiled_model_executor_utils.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {
namespace {

// Copies KV cache slice to main cache, transposing if necessary.
// Loop order ensures sequential writes to dst (enables write-coalescing on
// uncached memory).
template <typename T, bool cache_transposed>
void TransposeCopy(uint8_t* dst, const uint8_t* src, int64_t real_len,
                   int64_t real_start, int64_t wp, int64_t cache_seq,
                   int64_t hidden_dim, int64_t slice_seq) {
  T* d = reinterpret_cast<T*>(dst);
  const T* s = reinterpret_cast<const T*>(src);
  if constexpr (cache_transposed) {
    // Outer loop over hidden_dim ensures sequential writes to d[h * cache_seq +
    // wrapped_pos]
    for (int64_t h = 0; h < hidden_dim; ++h) {
      for (int64_t s_idx = 0; s_idx < real_len; ++s_idx) {
        int64_t wrapped_pos = (wp + s_idx) % cache_seq;
        int64_t slice_s = real_start + s_idx;
        d[h * cache_seq + wrapped_pos] = s[slice_s * hidden_dim + h];
      }
    }
  } else {
    // Outer loop over s_idx ensures sequential writes to d[wrapped_pos *
    // hidden_dim + h]
    for (int64_t s_idx = 0; s_idx < real_len; ++s_idx) {
      int64_t wrapped_pos = (wp + s_idx) % cache_seq;
      int64_t slice_s = real_start + s_idx;
      for (int64_t h = 0; h < hidden_dim; ++h) {
        d[wrapped_pos * hidden_dim + h] = s[h * slice_seq + slice_s];
      }
    }
  }
}

// Whether a KV cache of `element_type` is initialized with
// `kv_cache_init_value`. The value is an integer in the storage domain (e.g. a
// quantization zero-point), so it applies to the integer types used for
// quantized KV caches. Every other type (e.g. float KV, whose empty value is
// 0.0) is initialized with zeros.
bool UsesKvCacheInitValue(::litert::ElementType element_type) {
  return element_type == ::litert::ElementType::Int8 ||
         element_type == ::litert::ElementType::UInt8 ||
         element_type == ::litert::ElementType::Int16 ||
         element_type == ::litert::ElementType::UInt16;
}

// Whether initializing a KV cache of `element_type` writes all zeros.
bool KvCacheInitIsZero(::litert::ElementType element_type, int64_t init_value) {
  return !UsesKvCacheInitValue(element_type) || init_value == 0;
}

// Fills [ptr, ptr + num_bytes) of a KV cache of `element_type` with its
// initialization value (see UsesKvCacheInitValue).
void FillKvCacheBytes(void* ptr, size_t num_bytes,
                      ::litert::ElementType element_type, int64_t init_value) {
  if (KvCacheInitIsZero(element_type, init_value)) {
    std::memset(ptr, 0, num_bytes);
    return;
  }
  switch (element_type) {
    case ::litert::ElementType::Int8:
      std::fill_n(static_cast<int8_t*>(ptr), num_bytes / sizeof(int8_t),
                  static_cast<int8_t>(init_value));
      break;
    case ::litert::ElementType::UInt8:
      std::fill_n(static_cast<uint8_t*>(ptr), num_bytes / sizeof(uint8_t),
                  static_cast<uint8_t>(init_value));
      break;
    case ::litert::ElementType::Int16:
      std::fill_n(static_cast<int16_t*>(ptr), num_bytes / sizeof(int16_t),
                  static_cast<int16_t>(init_value));
      break;
    case ::litert::ElementType::UInt16:
      std::fill_n(static_cast<uint16_t*>(ptr), num_bytes / sizeof(uint16_t),
                  static_cast<uint16_t>(init_value));
      break;
    default:
      // Unreachable: KvCacheInitIsZero() is true for every other type.
      std::memset(ptr, 0, num_bytes);
      break;
  }
}

}  // namespace

int64_t GetKvCacheInitValue(ModelResources& resources) {
  int64_t kv_cache_init_value = 0;
  if (auto metadata_status = resources.GetLlmMetadata(); metadata_status.ok()) {
    const proto::LlmMetadata* metadata = *metadata_status;
    if (metadata && metadata->has_kv_cache_init_value()) {
      kv_cache_init_value = metadata->kv_cache_init_value();
    }
  }
  return kv_cache_init_value;
}

absl::Status FillKVCacheBuffer(TensorBuffer& buffer, int64_t init_value) {
  LITERT_ASSIGN_OR_RETURN(RankedTensorType tensor_type, buffer.TensorType());
  const ::litert::ElementType element_type = tensor_type.ElementType();
  if (KvCacheInitIsZero(element_type, init_value)) {
    // TensorBuffer::Clear() lets the buffer type clear itself efficiently
    // (e.g. without mapping the memory to the CPU) and falls back to a CPU
    // memset for types that do not support it.
    LITERT_RETURN_IF_ERROR(buffer.Clear());
    return absl::OkStatus();
  }
  LITERT_ASSIGN_OR_RETURN(auto size, buffer.PackedSize());
  LITERT_ASSIGN_OR_RETURN(
      auto lock, ::litert::TensorBufferScopedLock::Create(
                     buffer, ::litert::TensorBuffer::LockMode::kWrite));
  FillKvCacheBytes(lock.second, size, element_type, init_value);
  return absl::OkStatus();
}

absl::Status ClearKVCacheBuffers(
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& buffers,
    int64_t init_value) {
  for (auto& [buffer_name, buffer] : buffers) {
    if (buffer_name.starts_with(kKvCacheKRootName) ||
        buffer_name.starts_with(kKvCacheVRootName) ||
        buffer_name.starts_with(kKvCacheCRootName)) {
      LITERT_RETURN_IF_ERROR(FillKVCacheBuffer(buffer, init_value));
    }
  }
  return absl::OkStatus();
}

namespace {

struct ScatterGeometry {
  size_t element_size = 0;
  int64_t outer_size = 0;
  int64_t cache_seq = 0;
  int64_t hidden_dim = 0;
  int64_t slice_seq = 0;
  bool cache_is_transposed = false;
  bool slice_is_transposed = false;
  bool is_layer_ringbuffer = false;
};

absl::StatusOr<ScatterGeometry> BuildKvScatterGeometry(
    const ::litert::RankedTensorType& cache_type,
    const ::litert::RankedTensorType& slice_type, size_t cache_bytes,
    size_t slice_bytes, size_t slice_element_size,
    const absl::flat_hash_map<std::string, NpuGraphLayout::KVCacheBuffer>&
        info_map,
    bool enable_ringbuffer, absl::string_view cache_name,
    absl::string_view slice_name) {
  const int cache_rank = cache_type.Layout().Rank();
  const int slice_rank = slice_type.Layout().Rank();
  if (cache_rank < 2 || slice_rank < 2) {
    return absl::InvalidArgumentError("Cache and slice must have rank >= 2");
  }
  auto byte_width = ::litert::GetByteWidth(cache_type.ElementType());
  if (!byte_width.has_value()) {
    return absl::InvalidArgumentError("Unsupported cache element type");
  }
  const size_t element_size = byte_width->NumBytes();
  LITERT_ASSIGN_OR_RETURN(size_t cache_num_elements,
                          cache_type.Layout().NumElements());
  if (cache_num_elements == 0) {
    return absl::InvalidArgumentError("Cache layout has 0 elements");
  }

  const auto cache_dims = cache_type.Layout().Dimensions();
  const auto slice_dims = slice_type.Layout().Dimensions();
  auto cit = info_map.find(cache_name);
  if (cit == info_map.end() || cit->second.sequence_axis < 0 ||
      cit->second.sequence_axis >= cache_rank) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Missing or invalid buffer info for cache buffer: ", cache_name));
  }
  const int cache_seq_dim = cit->second.sequence_axis;
  const int64_t cache_seq = cache_dims[cache_seq_dim];
  const int hidden_dim_axis =
      (cache_seq_dim == cache_rank - 1) ? cache_rank - 2 : cache_rank - 1;
  const int64_t hidden_dim = cache_dims[hidden_dim_axis];
  const bool is_layer_ringbuffer = cit->second.is_local || enable_ringbuffer;

  auto sit = info_map.find(slice_name);
  if (sit == info_map.end() || sit->second.sequence_axis < 0 ||
      sit->second.sequence_axis >= slice_rank) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Missing or invalid buffer info for slice buffer: ", slice_name));
  }
  const int slice_seq_dim = sit->second.sequence_axis;
  const int64_t slice_seq = slice_dims[slice_seq_dim];
  if (slice_seq > cache_seq) {
    return absl::InvalidArgumentError(
        absl::StrCat("Slice sequence length (", slice_seq,
                     ") exceeds cache capacity (", cache_seq, ")"));
  }

  int64_t cache_outer = 1;
  for (int32_t d : absl::MakeConstSpan(cache_dims).subspan(0, cache_rank - 2)) {
    cache_outer *= d;
  }
  int64_t slice_outer = 1;
  for (int32_t d : absl::MakeConstSpan(slice_dims).subspan(0, slice_rank - 2)) {
    slice_outer *= d;
  }
  if (cache_outer != slice_outer) {
    return absl::InvalidArgumentError(
        absl::StrCat("Cache and slice outer sizes do not match: ", cache_outer,
                     " vs ", slice_outer));
  }

  const size_t expected_cache_size =
      cache_outer * cache_seq * hidden_dim * element_size;
  if (cache_bytes < expected_cache_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("Cache buffer size is too small: ", cache_bytes,
                     " vs expected ", expected_cache_size));
  }
  const size_t expected_slice_size =
      slice_outer * slice_seq * hidden_dim * slice_element_size;
  if (slice_bytes < expected_slice_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("Slice buffer size is too small: ", slice_bytes,
                     " vs expected ", expected_slice_size));
  }

  return ScatterGeometry{
      .element_size = element_size,
      .outer_size = cache_outer,
      .cache_seq = cache_seq,
      .hidden_dim = hidden_dim,
      .slice_seq = slice_seq,
      .cache_is_transposed = (cache_seq_dim == cache_rank - 1),
      .slice_is_transposed = (slice_seq_dim == slice_rank - 1),
      .is_layer_ringbuffer = is_layer_ringbuffer,
  };
}

void ScatterSingleTokenTransposed(uint8_t* c_ptr, const uint8_t* s_ptr_offset,
                                  int64_t cache_seq, int64_t hidden_dim,
                                  int64_t wp, size_t element_size) {
#if defined(__ANDROID__) && defined(__ARM_NEON) && defined(__aarch64__)
  if (element_size == 1) {
    int64_t h = 0;
    for (; h <= hidden_dim - 16; h += 16) {
      uint8x16_t v = vld1q_u8(s_ptr_offset + h);
      c_ptr[(h + 0) * cache_seq + wp] = vgetq_lane_u8(v, 0);
      c_ptr[(h + 1) * cache_seq + wp] = vgetq_lane_u8(v, 1);
      c_ptr[(h + 2) * cache_seq + wp] = vgetq_lane_u8(v, 2);
      c_ptr[(h + 3) * cache_seq + wp] = vgetq_lane_u8(v, 3);
      c_ptr[(h + 4) * cache_seq + wp] = vgetq_lane_u8(v, 4);
      c_ptr[(h + 5) * cache_seq + wp] = vgetq_lane_u8(v, 5);
      c_ptr[(h + 6) * cache_seq + wp] = vgetq_lane_u8(v, 6);
      c_ptr[(h + 7) * cache_seq + wp] = vgetq_lane_u8(v, 7);
      c_ptr[(h + 8) * cache_seq + wp] = vgetq_lane_u8(v, 8);
      c_ptr[(h + 9) * cache_seq + wp] = vgetq_lane_u8(v, 9);
      c_ptr[(h + 10) * cache_seq + wp] = vgetq_lane_u8(v, 10);
      c_ptr[(h + 11) * cache_seq + wp] = vgetq_lane_u8(v, 11);
      c_ptr[(h + 12) * cache_seq + wp] = vgetq_lane_u8(v, 12);
      c_ptr[(h + 13) * cache_seq + wp] = vgetq_lane_u8(v, 13);
      c_ptr[(h + 14) * cache_seq + wp] = vgetq_lane_u8(v, 14);
      c_ptr[(h + 15) * cache_seq + wp] = vgetq_lane_u8(v, 15);
    }
    for (; h < hidden_dim; ++h) {
      c_ptr[h * cache_seq + wp] = s_ptr_offset[h];
    }
    return;
  }
  if (element_size == 2) {
    int64_t h = 0;
    for (; h <= hidden_dim - 8; h += 8) {
      uint16x8_t v;
      std::memcpy(&v, s_ptr_offset + h * sizeof(uint16_t), sizeof(v));
      const uint16_t lanes[8] = {
          vgetq_lane_u16(v, 0), vgetq_lane_u16(v, 1), vgetq_lane_u16(v, 2),
          vgetq_lane_u16(v, 3), vgetq_lane_u16(v, 4), vgetq_lane_u16(v, 5),
          vgetq_lane_u16(v, 6), vgetq_lane_u16(v, 7),
      };
      for (int k = 0; k < 8; ++k) {
        std::memcpy(c_ptr + ((h + k) * cache_seq + wp) * sizeof(uint16_t),
                    &lanes[k], sizeof(uint16_t));
      }
    }
    for (; h < hidden_dim; ++h) {
      std::memcpy(c_ptr + (h * cache_seq + wp) * sizeof(uint16_t),
                  s_ptr_offset + h * sizeof(uint16_t), sizeof(uint16_t));
    }
    return;
  }
  if (element_size == 4) {
    int64_t h = 0;
    for (; h <= hidden_dim - 4; h += 4) {
      uint32x4_t v;
      std::memcpy(&v, s_ptr_offset + h * sizeof(uint32_t), sizeof(v));
      const uint32_t lanes[4] = {
          vgetq_lane_u32(v, 0),
          vgetq_lane_u32(v, 1),
          vgetq_lane_u32(v, 2),
          vgetq_lane_u32(v, 3),
      };
      for (int k = 0; k < 4; ++k) {
        std::memcpy(c_ptr + ((h + k) * cache_seq + wp) * sizeof(uint32_t),
                    &lanes[k], sizeof(uint32_t));
      }
    }
    for (; h < hidden_dim; ++h) {
      std::memcpy(c_ptr + (h * cache_seq + wp) * sizeof(uint32_t),
                  s_ptr_offset + h * sizeof(uint32_t), sizeof(uint32_t));
    }
    return;
  }
#endif
  if (element_size == 4) {
    for (int64_t h = 0; h < hidden_dim; ++h) {
      std::memcpy(c_ptr + (h * cache_seq + wp) * sizeof(uint32_t),
                  s_ptr_offset + h * sizeof(uint32_t), sizeof(uint32_t));
    }
    return;
  }
  for (int64_t h = 0; h < hidden_dim; ++h) {
    std::memcpy(c_ptr + (h * cache_seq + wp) * element_size,
                s_ptr_offset + h * element_size, element_size);
  }
}

absl::Status ScatterSliceIntoCache(
    ::litert::TensorBuffer& cache, const void* slice_ptr,
    const ScatterGeometry& g, const int32_t* input_pos_ptr,
    size_t pos_num_elements, const bool* valid_mask, int num_valid_tokens) {
  int64_t real_start = 0;
  int64_t real_len = g.slice_seq;
  int64_t start_pos = input_pos_ptr[0];

  if (valid_mask != nullptr) {
    int64_t mask_offset = static_cast<int64_t>(pos_num_elements) - g.slice_seq;
    if (mask_offset < 0) {
      return absl::InternalError(
          "slice_seq cannot be larger than pos_num_elements");
    }
    const bool* sub_mask = valid_mask + mask_offset;
    int64_t first_true = -1;
    int64_t true_count = 0;
    for (int64_t i = 0; i < g.slice_seq; ++i) {
      if (sub_mask[i]) {
        if (first_true == -1) {
          first_true = i;
        }
        ++true_count;
      }
    }
    if (first_true != -1) {
      real_start = first_true;
      real_len = true_count;
      // NOTE: The current implementation assumes that valid tokens in
      // `valid_mask` form a contiguous range from `first_true` to
      // `first_true + true_count - 1`. If `valid_mask` contains non-contiguous
      // valid entries (e.g., [T, F, T]), the memcpy operations below will
      // incorrectly copy a contiguous block. This is acceptable for typical
      // prefill inputs where valid tokens are always contiguous.
      start_pos = input_pos_ptr[mask_offset + real_start];
    } else {
      real_len = 0;
    }
  } else {
    // Without a `valid_mask`, `num_valid_tokens` limits the update to the
    // first `num_valid_tokens` positions of `input_pos`. For an MTP verify
    // step these are the input token and the accepted drafts, so the rejected
    // drafts are not written: with a sliding-window ring buffer, a rejected
    // draft would overwrite a slot that is still in the window.
    // The slice holds the last `slice_seq` positions of `input_pos`.
    const int64_t pos_offset = std::max<int64_t>(
        0, static_cast<int64_t>(pos_num_elements) - g.slice_seq);
    if (g.slice_seq < static_cast<int64_t>(pos_num_elements)) {
      start_pos = input_pos_ptr[pos_offset];
    }
    if (num_valid_tokens >= 0) {
      real_len =
          std::clamp<int64_t>(num_valid_tokens - pos_offset, 0, g.slice_seq);
    }
  }

  if (real_len == 0) {
    return absl::OkStatus();
  }
  if (start_pos < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("input_pos must be non-negative: ", start_pos));
  }

  const int64_t wp =
      g.is_layer_ringbuffer ? (start_pos % g.cache_seq) : start_pos;
  if (wp + real_len > g.cache_seq && !g.is_layer_ringbuffer) {
    return absl::OutOfRangeError("KV-cache update out of range");
  }

  LITERT_ASSIGN_OR_RETURN(auto cache_lock,
                          ::litert::TensorBufferScopedLock::Create(
                              cache, ::litert::TensorBuffer::LockMode::kWrite));
  if (cache_lock.second == nullptr || slice_ptr == nullptr) {
    return absl::InternalError("Failed to lock cache or slice pointer is null");
  }

  uint8_t* cache_ptr = static_cast<uint8_t*>(cache_lock.second);
  const uint8_t* s_ptr_base = static_cast<const uint8_t*>(slice_ptr);
  const size_t element_size = g.element_size;
  const int64_t cache_seq = g.cache_seq;
  const int64_t hidden_dim = g.hidden_dim;
  const int64_t slice_seq = g.slice_seq;

  for (int64_t o = 0; o < g.outer_size; ++o) {
    uint8_t* c_ptr = cache_ptr + o * (cache_seq * hidden_dim * element_size);
    const uint8_t* s_ptr =
        s_ptr_base + o * (slice_seq * hidden_dim * element_size);

    if (!g.cache_is_transposed) {
      if (!g.slice_is_transposed || slice_seq == 1) {
        int64_t chunk1_seq = std::min(real_len, cache_seq - wp);
        int64_t chunk2_seq = real_len - chunk1_seq;
        const uint8_t* s_ptr_offset =
            s_ptr + (real_start * hidden_dim * element_size);
        std::memcpy(c_ptr + (wp * hidden_dim * element_size), s_ptr_offset,
                    chunk1_seq * hidden_dim * element_size);
        if (chunk2_seq > 0) {
          std::memcpy(c_ptr,
                      s_ptr_offset + (chunk1_seq * hidden_dim * element_size),
                      chunk2_seq * hidden_dim * element_size);
        }
      } else {
        if (element_size == 1) {
          TransposeCopy<uint8_t, false>(c_ptr, s_ptr, real_len, real_start, wp,
                                        cache_seq, hidden_dim, slice_seq);
        } else if (element_size == 2) {
          TransposeCopy<uint16_t, false>(c_ptr, s_ptr, real_len, real_start, wp,
                                         cache_seq, hidden_dim, slice_seq);
        } else if (element_size == 4) {
          TransposeCopy<uint32_t, false>(c_ptr, s_ptr, real_len, real_start, wp,
                                         cache_seq, hidden_dim, slice_seq);
        } else {
          for (int64_t s = 0; s < real_len; ++s) {
            int64_t wrapped_pos = (wp + s) % cache_seq;
            int64_t slice_s = real_start + s;
            for (int64_t h = 0; h < hidden_dim; ++h) {
              std::memcpy(c_ptr + (wrapped_pos * hidden_dim + h) * element_size,
                          s_ptr + (h * slice_seq + slice_s) * element_size,
                          element_size);
            }
          }
        }
      }
    } else {
      // Cache is [..., hidden, seq]
      if ((!g.slice_is_transposed && real_len == 1) || slice_seq == 1) {
        const uint8_t* s_ptr_offset =
            s_ptr + (real_start * hidden_dim * element_size);
        ScatterSingleTokenTransposed(c_ptr, s_ptr_offset, cache_seq, hidden_dim,
                                     wp, element_size);
      } else if (g.slice_is_transposed) {
        int64_t chunk1_seq = std::min(real_len, cache_seq - wp);
        int64_t chunk2_seq = real_len - chunk1_seq;
        for (int64_t h = 0; h < hidden_dim; ++h) {
          std::memcpy(c_ptr + (h * cache_seq + wp) * element_size,
                      s_ptr + (h * slice_seq + real_start) * element_size,
                      chunk1_seq * element_size);
          if (chunk2_seq > 0) {
            std::memcpy(c_ptr + (h * cache_seq) * element_size,
                        s_ptr + (h * slice_seq + real_start + chunk1_seq) *
                                    element_size,
                        chunk2_seq * element_size);
          }
        }
      } else {
        if (element_size == 1) {
          TransposeCopy<uint8_t, true>(c_ptr, s_ptr, real_len, real_start, wp,
                                       cache_seq, hidden_dim, slice_seq);
        } else if (element_size == 2) {
          TransposeCopy<uint16_t, true>(c_ptr, s_ptr, real_len, real_start, wp,
                                        cache_seq, hidden_dim, slice_seq);
        } else if (element_size == 4) {
          TransposeCopy<uint32_t, true>(c_ptr, s_ptr, real_len, real_start, wp,
                                        cache_seq, hidden_dim, slice_seq);
        } else {
          for (int64_t s = 0; s < real_len; ++s) {
            int64_t wrapped_pos = (wp + s) % cache_seq;
            int64_t slice_s = real_start + s;
            for (int64_t h = 0; h < hidden_dim; ++h) {
              std::memcpy(c_ptr + (h * cache_seq + wrapped_pos) * element_size,
                          s_ptr + (slice_s * hidden_dim + h) * element_size,
                          element_size);
            }
          }
        }
      }
    }
  }
  return absl::OkStatus();
}

}  // namespace

namespace internal {

struct KVOutputTarget {
  ::litert::TensorBuffer cache;
  ScatterGeometry geom;
};

struct KVUpdateEntry {
  ::litert::TensorBuffer in_cache;
  std::optional<KVOutputTarget> out_target;  // present only if distinct
  ::litert::TensorBuffer slice;
  ScatterGeometry geom;
  size_t slice_num_elements = 0;
  bool dequant_int16_to_fp32 = false;
  float scale = 1.0f;
  int64_t zero_point = 0;
  std::string cache_name;
  std::string slice_name;
};

struct CopyEntry {
  ::litert::TensorBuffer in_cache;
  std::optional<::litert::TensorBuffer> out_cache;  // present only if distinct
  ::litert::TensorBuffer slice;
  size_t bytes = 0;
  std::string cache_name;
  std::string slice_name;
};

struct StageUpdatePlan {
  ::litert::TensorBuffer input_pos;
  size_t pos_num_elements = 0;
  std::optional<::litert::TensorBuffer> valid_mask;
  std::vector<KVUpdateEntry> kv_entries;
  std::vector<CopyEntry> copy_entries;
};

}  // namespace internal

namespace {

absl::Status WrapUpdateError(const absl::Status& status,
                             absl::string_view cache_name,
                             absl::string_view slice_name, bool dequantized) {
  return absl::Status(
      status.code(),
      absl::StrCat("Failed updating ", cache_name, " with ", slice_name,
                   dequantized ? " (dequantized): " : ": ", status.message()));
}

absl::StatusOr<internal::StageUpdatePlan> BuildStageUpdatePlan(
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& in_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& out_buffers,
    const NpuGraphLayout* layout,
    const absl::flat_hash_map<absl::string_view, HWQuantParams>& quant_params) {
  RET_CHECK(layout != nullptr) << "layout must not be null";

  if (!in_buffers.contains(CacheUpdateSignatures::kInputPos)) {
    return absl::InvalidArgumentError("Missing input_pos buffer");
  }
  const auto& input_pos_buf = in_buffers.at(CacheUpdateSignatures::kInputPos);
  LITERT_ASSIGN_OR_RETURN(auto pos_type, input_pos_buf.TensorType());
  if (pos_type.ElementType() != ::litert::ElementType::Int32) {
    return absl::InvalidArgumentError("input_pos must be Int32 type");
  }
  LITERT_ASSIGN_OR_RETURN(size_t pos_num_elements,
                          pos_type.Layout().NumElements());
  if (pos_num_elements == 0) {
    return absl::InvalidArgumentError("input_pos buffer is empty");
  }
  LITERT_ASSIGN_OR_RETURN(auto input_pos_dup, input_pos_buf.Duplicate());

  std::optional<::litert::TensorBuffer> valid_mask_dup;
  if (in_buffers.contains(CacheUpdateSignatures::kInputValidMask)) {
    const auto& vm_buf = in_buffers.at(CacheUpdateSignatures::kInputValidMask);
    LITERT_ASSIGN_OR_RETURN(auto vm_type, vm_buf.TensorType());
    if (vm_type.ElementType() != ::litert::ElementType::Bool) {
      return absl::InvalidArgumentError("valid_mask must be Bool type");
    }
    LITERT_ASSIGN_OR_RETURN(valid_mask_dup, vm_buf.Duplicate());
  }

  internal::StageUpdatePlan plan{
      .input_pos = std::move(input_pos_dup),
      .pos_num_elements = pos_num_elements,
      .valid_mask = std::move(valid_mask_dup),
  };

  const auto* info_map = &layout->kv_cache_buffers;
  const bool enable_ringbuffer = layout->uses_ringbuffer;

  auto add_kv_entry =
      [&](const ::litert::TensorBuffer& in_cache,
          const ::litert::TensorBuffer* out_cache,
          const ::litert::TensorBuffer& slice, absl::string_view cache_name,
          absl::string_view slice_name) -> absl::Status {
    LITERT_ASSIGN_OR_RETURN(auto cache_type, in_cache.TensorType());
    LITERT_ASSIGN_OR_RETURN(auto slice_type, slice.TensorType());
    bool dequant_int16 = false;
    float scale = 1.0f;
    int64_t zero_point = 0;
    if (cache_type.ElementType() != slice_type.ElementType()) {
      if (cache_type.ElementType() == ::litert::ElementType::Float32 &&
          slice_type.ElementType() == ::litert::ElementType::Int16) {
        dequant_int16 = true;
        if (auto qit = quant_params.find(slice_name);
            qit != quant_params.end()) {
          scale = qit->second.scale;
          zero_point = qit->second.zero_point;
        }
      } else {
        return absl::InvalidArgumentError(
            absl::StrCat("Unsupported type mismatch for ", cache_name, " vs ",
                         slice_name, ": ",
                         static_cast<int>(cache_type.ElementType()), " vs ",
                         static_cast<int>(slice_type.ElementType())));
      }
    }
    auto byte_width = ::litert::GetByteWidth(cache_type.ElementType());
    if (!byte_width.has_value()) {
      return WrapUpdateError(
          absl::InvalidArgumentError("Unsupported cache element type"),
          cache_name, slice_name, dequant_int16);
    }
    LITERT_ASSIGN_OR_RETURN(size_t slice_num_elems,
                            slice_type.Layout().NumElements());
    LITERT_ASSIGN_OR_RETURN(size_t cache_bytes, in_cache.Size());
    LITERT_ASSIGN_OR_RETURN(size_t slice_bytes, slice.Size());
    const size_t slice_elem_size =
        dequant_int16 ? sizeof(int16_t) : byte_width->NumBytes();
    auto geom_or = BuildKvScatterGeometry(cache_type, slice_type, cache_bytes,
                                          slice_bytes, slice_elem_size,
                                          *info_map, enable_ringbuffer,
                                          cache_name, slice_name);
    if (!geom_or.ok()) {
      return WrapUpdateError(geom_or.status(), cache_name, slice_name,
                             dequant_int16);
    }

    std::optional<internal::KVOutputTarget> out_target;
    if (out_cache != nullptr && out_cache->Get() != in_cache.Get()) {
      LITERT_ASSIGN_OR_RETURN(auto out_cache_type, out_cache->TensorType());
      const auto expected_out_type = dequant_int16
                                         ? ::litert::ElementType::Float32
                                         : slice_type.ElementType();
      if (out_cache_type.ElementType() != expected_out_type) {
        return WrapUpdateError(
            absl::InvalidArgumentError(absl::StrCat(
                "Cache and slice element types do not match: ",
                static_cast<int>(out_cache_type.ElementType()), " vs ",
                static_cast<int>(expected_out_type))),
            cache_name, slice_name, dequant_int16);
      }
      LITERT_ASSIGN_OR_RETURN(size_t out_cache_bytes, out_cache->Size());
      auto out_geom_or = BuildKvScatterGeometry(
          out_cache_type, slice_type, out_cache_bytes, slice_bytes,
          slice_elem_size, *info_map, enable_ringbuffer, cache_name,
          slice_name);
      if (!out_geom_or.ok()) {
        return WrapUpdateError(out_geom_or.status(), cache_name, slice_name,
                               dequant_int16);
      }
      LITERT_ASSIGN_OR_RETURN(auto out_cache_dup, out_cache->Duplicate());
      out_target.emplace(internal::KVOutputTarget{
          .cache = std::move(out_cache_dup),
          .geom = *out_geom_or,
      });
    }

    LITERT_ASSIGN_OR_RETURN(auto in_cache_dup, in_cache.Duplicate());
    LITERT_ASSIGN_OR_RETURN(auto slice_dup, slice.Duplicate());
    plan.kv_entries.push_back(internal::KVUpdateEntry{
        .in_cache = std::move(in_cache_dup),
        .out_target = std::move(out_target),
        .slice = std::move(slice_dup),
        .geom = *geom_or,
        .slice_num_elements = slice_num_elems,
        .dequant_int16_to_fp32 = dequant_int16,
        .scale = scale,
        .zero_point = zero_point,
        .cache_name = std::string(cache_name),
        .slice_name = std::string(slice_name),
    });
    return absl::OkStatus();
  };

  for (const auto& [name, buffer] : in_buffers) {
    if (name.starts_with("kv_cache_k_")) {
      int layer_id = std::stoi(std::string(name).substr(11));
      char v_cache_name[32], k_slice_name[32], v_slice_name[32];
      snprintf(v_cache_name, sizeof(v_cache_name), "kv_cache_v_%d", layer_id);
      snprintf(k_slice_name, sizeof(k_slice_name), "kv_slice_k_%d", layer_id);
      snprintf(v_slice_name, sizeof(v_slice_name), "kv_slice_v_%d", layer_id);
      if (!in_buffers.contains(v_cache_name) ||
          !in_buffers.contains(k_slice_name) ||
          !in_buffers.contains(v_slice_name)) {
        return absl::FailedPreconditionError(absl::StrCat(
            "Missing matching K/V cache/slice buffers for layer ", layer_id));
      }
      const auto& in_k = in_buffers.at(name);
      const auto& in_v = in_buffers.at(v_cache_name);
      const auto* out_k =
          out_buffers.contains(name) ? &out_buffers.at(name) : nullptr;
      const auto* out_v = out_buffers.contains(v_cache_name)
                              ? &out_buffers.at(v_cache_name)
                              : nullptr;
      RETURN_IF_ERROR(add_kv_entry(
          in_k, out_k, in_buffers.at(k_slice_name), name, k_slice_name));
      RETURN_IF_ERROR(add_kv_entry(in_v, out_v, in_buffers.at(v_slice_name),
                                   v_cache_name, v_slice_name));
    } else if (name.starts_with("kv_cache_c_")) {
      int layer_id = std::stoi(std::string(name).substr(11));
      char c_slice_name[32];
      snprintf(c_slice_name, sizeof(c_slice_name), "kv_slice_c_%d", layer_id);
      if (!in_buffers.contains(c_slice_name)) {
        return absl::FailedPreconditionError(absl::StrCat(
            "Missing matching C slice buffer for layer ", layer_id));
      }
      const auto& in_c = in_buffers.at(name);
      const auto& c_slice = in_buffers.at(c_slice_name);
      LITERT_ASSIGN_OR_RETURN(size_t dest_bytes, in_c.Size());
      LITERT_ASSIGN_OR_RETURN(size_t src_bytes, c_slice.Size());
      if (dest_bytes != src_bytes) {
        return absl::InvalidArgumentError(
            absl::StrCat("Buffer size mismatch for copy of ", name, " from ",
                         c_slice_name, ": ", dest_bytes, " vs ", src_bytes));
      }
      std::optional<::litert::TensorBuffer> out_c_dup;
      if (out_buffers.contains(name)) {
        const auto& out_c = out_buffers.at(name);
        if (out_c.Get() != in_c.Get()) {
          LITERT_ASSIGN_OR_RETURN(size_t out_bytes, out_c.Size());
          if (out_bytes != src_bytes) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Output buffer size mismatch for copy of ", name, " from ",
                c_slice_name, ": ", out_bytes, " vs ", src_bytes));
          }
          LITERT_ASSIGN_OR_RETURN(out_c_dup, out_c.Duplicate());
        }
      }
      LITERT_ASSIGN_OR_RETURN(auto in_c_dup, in_c.Duplicate());
      LITERT_ASSIGN_OR_RETURN(auto c_slice_dup, c_slice.Duplicate());
      plan.copy_entries.push_back(internal::CopyEntry{
          .in_cache = std::move(in_c_dup),
          .out_cache = std::move(out_c_dup),
          .slice = std::move(c_slice_dup),
          .bytes = dest_bytes,
          .cache_name = std::string(name),
          .slice_name = std::string(c_slice_name),
      });
    }
  }
  return plan;
}

absl::Status RunStageUpdatePlan(internal::StageUpdatePlan& plan,
                                std::vector<float>& dequant_scratch,
                                int num_valid_tokens) {
  LITERT_ASSIGN_OR_RETURN(
      auto pos_lock,
      ::litert::TensorBufferScopedLock::Create(
          plan.input_pos, ::litert::TensorBuffer::LockMode::kRead));
  if (pos_lock.second == nullptr) {
    return absl::InternalError("Failed to lock input_pos buffer");
  }
  const int32_t* input_pos_ptr = static_cast<const int32_t*>(pos_lock.second);

  const bool* valid_mask = nullptr;
  std::optional<::litert::TensorBufferScopedLock> valid_mask_lock;
  if (plan.valid_mask.has_value()) {
    LITERT_ASSIGN_OR_RETURN(
        auto lock,
        ::litert::TensorBufferScopedLock::Create(
            *plan.valid_mask, ::litert::TensorBuffer::LockMode::kRead));
    if (lock.second == nullptr) {
      return absl::InternalError("Failed to lock valid_mask buffer");
    }
    valid_mask = static_cast<const bool*>(lock.second);
    valid_mask_lock.emplace(std::move(lock.first));
  }

  for (auto& e : plan.kv_entries) {
    LITERT_ASSIGN_OR_RETURN(
        auto slice_lock,
        ::litert::TensorBufferScopedLock::Create(
            e.slice, ::litert::TensorBuffer::LockMode::kRead));
    if (slice_lock.second == nullptr) {
      return absl::InternalError(
          absl::StrCat("Failed to lock slice buffer for ", e.slice_name));
    }
    const void* src_ptr = slice_lock.second;
    if (e.dequant_int16_to_fp32) {
      dequant_scratch.resize(e.slice_num_elements);
      const int16_t* src = static_cast<const int16_t*>(src_ptr);
      for (size_t i = 0; i < e.slice_num_elements; ++i) {
        dequant_scratch[i] =
            (static_cast<float>(src[i]) - e.zero_point) * e.scale;
      }
      src_ptr = dequant_scratch.data();
    }
    auto status = ScatterSliceIntoCache(e.in_cache, src_ptr, e.geom,
                                        input_pos_ptr, plan.pos_num_elements,
                                        valid_mask, num_valid_tokens);
    if (!status.ok()) {
      return WrapUpdateError(status, e.cache_name, e.slice_name,
                             e.dequant_int16_to_fp32);
    }
    if (e.out_target.has_value()) {
      auto out_status = ScatterSliceIntoCache(
          e.out_target->cache, src_ptr, e.out_target->geom, input_pos_ptr,
          plan.pos_num_elements, valid_mask, num_valid_tokens);
      if (!out_status.ok()) {
        return WrapUpdateError(out_status, e.cache_name, e.slice_name,
                               e.dequant_int16_to_fp32);
      }
    }
  }

  for (auto& c : plan.copy_entries) {
    LITERT_ASSIGN_OR_RETURN(
        auto src_lock, ::litert::TensorBufferScopedLock::Create(
                           c.slice, ::litert::TensorBuffer::LockMode::kRead));
    if (src_lock.second == nullptr) {
      return absl::InternalError(
          absl::StrCat("Failed to lock slice buffer for ", c.slice_name));
    }
    {
      LITERT_ASSIGN_OR_RETURN(
          auto dst_lock,
          ::litert::TensorBufferScopedLock::Create(
              c.in_cache, ::litert::TensorBuffer::LockMode::kWrite));
      if (dst_lock.second == nullptr) {
        return absl::InternalError(
            absl::StrCat("Failed to lock cache buffer for ", c.cache_name));
      }
      std::memcpy(dst_lock.second, src_lock.second, c.bytes);
    }
    if (c.out_cache.has_value()) {
      LITERT_ASSIGN_OR_RETURN(
          auto dst_lock,
          ::litert::TensorBufferScopedLock::Create(
              *c.out_cache, ::litert::TensorBuffer::LockMode::kWrite));
      if (dst_lock.second == nullptr) {
        return absl::InternalError(absl::StrCat(
            "Failed to lock output cache buffer for ", c.cache_name));
      }
      std::memcpy(dst_lock.second, src_lock.second, c.bytes);
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status HWKVCacheUpdate(
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& in_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& out_buffers,
    const NpuGraphLayout* layout,
    const absl::flat_hash_map<absl::string_view, HWQuantParams>& quant_params,
    int num_valid_tokens) {
  ASSIGN_OR_RETURN(
      auto plan,
      BuildStageUpdatePlan(in_buffers, out_buffers, layout, quant_params));
  std::vector<float> dequant_scratch;
  return RunStageUpdatePlan(plan, dequant_scratch, num_valid_tokens);
}

// -----------------------------------------------------------------------------
// NpuKVCache Implementation
// -----------------------------------------------------------------------------

NpuKVCache::NpuKVCache() = default;
NpuKVCache::~NpuKVCache() = default;
NpuKVCache::NpuKVCache(NpuKVCache&&) noexcept = default;
NpuKVCache& NpuKVCache::operator=(NpuKVCache&&) noexcept = default;

NpuKVCache::NpuKVCache(
    KVCacheUpdateMethod method, const ::litert::CompiledModel* compiled_model,
    InferenceContext cache_update_context,
    absl::flat_hash_map<absl::string_view, HWQuantParams> kv_quant_params,
    const NpuGraphLayout* layout, int64_t kv_cache_init_value)
    : method_(method),
      compiled_model_(compiled_model),
      cache_update_context_(std::move(cache_update_context)),
      kv_quant_params_(std::move(kv_quant_params)),
      layout_(layout),
      kv_cache_init_value_(kv_cache_init_value) {}

void NpuKVCache::InvalidateStagePlans() {
  prefill_plan_.reset();
  decode_plan_.reset();
  verify_plan_.reset();
}

absl::StatusOr<NpuKVCache> NpuKVCache::CreateForTest(
    KVCacheUpdateMethod method, const ::litert::CompiledModel* compiled_model,
    InferenceContext cache_update_context,
    absl::flat_hash_map<absl::string_view, HWQuantParams> kv_quant_params,
    const NpuGraphLayout* layout, int64_t kv_cache_init_value) {
  RET_CHECK(layout != nullptr) << "layout must not be null";
  if (method == KVCacheUpdateMethod::kModel && compiled_model == nullptr) {
    return absl::InvalidArgumentError(
        "Compiled model is required when using kModel cache update method.");
  }
  return NpuKVCache(method, compiled_model, std::move(cache_update_context),
                    std::move(kv_quant_params), layout, kv_cache_init_value);
}

absl::StatusOr<NpuKVCache> NpuKVCache::Create(
    KVCacheUpdateMethod method,
    const ::litert::CompiledModel* npu_auxiliary_compiled_model,
    absl::string_view prefill_signature, absl::string_view decode_signature,
    absl::string_view verify_signature,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        input_kv_cache_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        prefill_output_kv_cache_slice_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        decode_output_kv_cache_slice_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        verify_output_kv_cache_slice_buffers,
    absl::flat_hash_map<absl::string_view, HWQuantParams> kv_quant_params,
    const NpuGraphLayout* layout, int64_t kv_cache_init_value) {
  RET_CHECK(layout != nullptr) << "layout must not be null for NpuKVCache";
  RET_CHECK(npu_auxiliary_compiled_model != nullptr)
      << "Auxiliary compiled model cannot be null for NpuKVCache";

  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      prefill_input_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      prefill_output_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      decode_input_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      decode_output_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      verify_input_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      verify_output_buffers;

  // Insert with insert_or_assign: operator[] default-constructs
  // TensorBuffer(), which creates LiteRT's default Environment.
  for (const auto& [key, value] : input_kv_cache_buffers) {
    LITERT_ASSIGN_OR_RETURN(auto prefill_in, value.Duplicate());
    prefill_input_buffers.insert_or_assign(key, std::move(prefill_in));
    LITERT_ASSIGN_OR_RETURN(auto prefill_out, value.Duplicate());
    prefill_output_buffers.insert_or_assign(key, std::move(prefill_out));
    LITERT_ASSIGN_OR_RETURN(auto decode_in, value.Duplicate());
    decode_input_buffers.insert_or_assign(key, std::move(decode_in));
    LITERT_ASSIGN_OR_RETURN(auto decode_out, value.Duplicate());
    decode_output_buffers.insert_or_assign(key, std::move(decode_out));
  }

  for (const auto& [key, value] : prefill_output_kv_cache_slice_buffers) {
    LITERT_ASSIGN_OR_RETURN(auto dup, value.Duplicate());
    prefill_input_buffers.insert_or_assign(key, std::move(dup));
  }
  for (const auto& [key, value] : decode_output_kv_cache_slice_buffers) {
    LITERT_ASSIGN_OR_RETURN(auto dup, value.Duplicate());
    decode_input_buffers.insert_or_assign(key, std::move(dup));
  }

  if (!prefill_signature.empty() &&
      npu_auxiliary_compiled_model->FindSignature(prefill_signature)) {
    LITERT_ASSIGN_OR_RETURN(
        auto pos_buf, npu_auxiliary_compiled_model->CreateInputBuffer(
                          prefill_signature, CacheUpdateSignatures::kInputPos));
    pos_buf.Clear();
    prefill_input_buffers.insert_or_assign(CacheUpdateSignatures::kInputPos,
                                           std::move(pos_buf));

    LITERT_ASSIGN_OR_RETURN(
        auto prefill_cache_input_names,
        npu_auxiliary_compiled_model->GetSignatureInputNames(
            prefill_signature));
    if (absl::c_find(prefill_cache_input_names,
                     CacheUpdateSignatures::kInputValidMask) !=
        prefill_cache_input_names.end()) {
      LITERT_ASSIGN_OR_RETURN(
          auto valid_mask_buf,
          npu_auxiliary_compiled_model->CreateInputBuffer(
              prefill_signature, CacheUpdateSignatures::kInputValidMask));
      valid_mask_buf.Clear();
      prefill_input_buffers.insert_or_assign(
          CacheUpdateSignatures::kInputValidMask, std::move(valid_mask_buf));
    }
  }

  if (!decode_signature.empty() &&
      npu_auxiliary_compiled_model->FindSignature(decode_signature)) {
    LITERT_ASSIGN_OR_RETURN(
        auto pos_buf, npu_auxiliary_compiled_model->CreateInputBuffer(
                          decode_signature, CacheUpdateSignatures::kInputPos));
    pos_buf.Clear();
    decode_input_buffers.insert_or_assign(CacheUpdateSignatures::kInputPos,
                                          std::move(pos_buf));

    LITERT_ASSIGN_OR_RETURN(
        auto decode_cache_input_names,
        npu_auxiliary_compiled_model->GetSignatureInputNames(decode_signature));
    if (absl::c_find(decode_cache_input_names,
                     CacheUpdateSignatures::kInputValidMask) !=
        decode_cache_input_names.end()) {
      LITERT_ASSIGN_OR_RETURN(
          auto valid_mask_buf,
          npu_auxiliary_compiled_model->CreateInputBuffer(
              decode_signature, CacheUpdateSignatures::kInputValidMask));
      valid_mask_buf.Clear();
      decode_input_buffers.insert_or_assign(
          CacheUpdateSignatures::kInputValidMask, std::move(valid_mask_buf));
    }
  }

  if (!verify_signature.empty() &&
      npu_auxiliary_compiled_model->FindSignature(verify_signature)) {
    for (const auto& [key, value] : input_kv_cache_buffers) {
      LITERT_ASSIGN_OR_RETURN(auto verify_in, value.Duplicate());
      verify_input_buffers.insert_or_assign(key, std::move(verify_in));
      LITERT_ASSIGN_OR_RETURN(auto verify_out, value.Duplicate());
      verify_output_buffers.insert_or_assign(key, std::move(verify_out));
    }
    for (const auto& [key, value] : verify_output_kv_cache_slice_buffers) {
      LITERT_ASSIGN_OR_RETURN(auto dup, value.Duplicate());
      verify_input_buffers.insert_or_assign(key, std::move(dup));
    }
    LITERT_ASSIGN_OR_RETURN(
        auto pos_buf, npu_auxiliary_compiled_model->CreateInputBuffer(
                          verify_signature, CacheUpdateSignatures::kInputPos));
    pos_buf.Clear();
    verify_input_buffers.insert_or_assign(CacheUpdateSignatures::kInputPos,
                                          std::move(pos_buf));

    LITERT_ASSIGN_OR_RETURN(
        auto verify_cache_input_names,
        npu_auxiliary_compiled_model->GetSignatureInputNames(verify_signature));
    if (absl::c_find(verify_cache_input_names,
                     CacheUpdateSignatures::kInputValidMask) !=
        verify_cache_input_names.end()) {
      LITERT_ASSIGN_OR_RETURN(
          auto valid_mask_buf,
          npu_auxiliary_compiled_model->CreateInputBuffer(
              verify_signature, CacheUpdateSignatures::kInputValidMask));
      valid_mask_buf.Clear();
      verify_input_buffers.insert_or_assign(
          CacheUpdateSignatures::kInputValidMask, std::move(valid_mask_buf));
    }
  }

  InferenceContext cache_update_context(
      std::move(prefill_input_buffers), std::move(prefill_output_buffers),
      std::move(decode_input_buffers), std::move(decode_output_buffers),
      std::move(verify_input_buffers), std::move(verify_output_buffers));
  return NpuKVCache(method, npu_auxiliary_compiled_model,
                    std::move(cache_update_context), std::move(kv_quant_params),
                    layout, kv_cache_init_value);
}

absl::Status NpuKVCache::SetPrefillPositions(
    absl::Span<const int32_t> seq_positions) {
  if (cache_update_context_.prefill_input_buffers.contains(
          CacheUpdateSignatures::kInputPos)) {
    auto& pos_buf =
        cache_update_context_
            .prefill_input_buffers[CacheUpdateSignatures::kInputPos];
    LITERT_ASSIGN_OR_RETURN(
        auto pos_lock, ::litert::TensorBufferScopedLock::Create(
                           pos_buf, ::litert::TensorBuffer::LockMode::kWrite));
    auto* pos_ptr = static_cast<int32_t*>(pos_lock.second);
    LITERT_ASSIGN_OR_RETURN(RankedTensorType tensor_type, pos_buf.TensorType());
    LITERT_ASSIGN_OR_RETURN(size_t num_elements,
                            tensor_type.Layout().NumElements());
    const size_t copy_size = std::min(num_elements, seq_positions.size());
    std::memcpy(pos_ptr, seq_positions.data(), copy_size * sizeof(int32_t));
    if (num_elements > copy_size) {
      std::memset(pos_ptr + copy_size, 0,
                  (num_elements - copy_size) * sizeof(int32_t));
    }
  }

  if (cache_update_context_.prefill_input_buffers.contains(
          CacheUpdateSignatures::kInputValidMask)) {
    auto& mask_buf =
        cache_update_context_
            .prefill_input_buffers[CacheUpdateSignatures::kInputValidMask];
    LITERT_ASSIGN_OR_RETURN(
        auto mask_lock,
        ::litert::TensorBufferScopedLock::Create(
            mask_buf, ::litert::TensorBuffer::LockMode::kWrite));
    auto* mask_ptr = static_cast<bool*>(mask_lock.second);
    LITERT_ASSIGN_OR_RETURN(RankedTensorType tensor_type,
                            mask_buf.TensorType());
    LITERT_ASSIGN_OR_RETURN(size_t num_elements,
                            tensor_type.Layout().NumElements());
    for (size_t i = 0; i < num_elements; ++i) {
      mask_ptr[i] = (i < seq_positions.size());
    }
  }
  return absl::OkStatus();
}

absl::Status NpuKVCache::SetDecodePosition(int32_t step) {
  if (cache_update_context_.decode_input_buffers.contains(
          CacheUpdateSignatures::kInputPos)) {
    LITERT_RETURN_IF_ERROR(SetFirstElement(
        cache_update_context_
            .decode_input_buffers[CacheUpdateSignatures::kInputPos],
        step));
  }
  if (cache_update_context_.decode_input_buffers.contains(
          CacheUpdateSignatures::kInputValidMask)) {
    LITERT_RETURN_IF_ERROR(SetFirstElement(
        cache_update_context_
            .decode_input_buffers[CacheUpdateSignatures::kInputValidMask],
        true));
  }
  return absl::OkStatus();
}

absl::Status NpuKVCache::RunStageHWUpdate(
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& in_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& out_buffers,
    std::unique_ptr<internal::StageUpdatePlan>& plan, int num_valid_tokens) {
  if (!plan) {
    ASSIGN_OR_RETURN(
        auto built_plan,
        BuildStageUpdatePlan(in_buffers, out_buffers, layout_,
                             kv_quant_params_));
    plan = std::make_unique<internal::StageUpdatePlan>(std::move(built_plan));
  }
  return RunStageUpdatePlan(*plan, dequant_scratch_, num_valid_tokens);
}

absl::Status NpuKVCache::RunPrefill(absl::string_view signature) {
  if (method_ == KVCacheUpdateMethod::kWH) {
    return RunStageHWUpdate(cache_update_context_.prefill_input_buffers,
                            cache_update_context_.prefill_output_buffers,
                            prefill_plan_);
  }
  absl::string_view sig =
      signature.empty() ? kPrefillCacheUpdateBase : signature;
  auto res =
      compiled_model_->Run(sig, cache_update_context_.prefill_input_buffers,
                           cache_update_context_.prefill_output_buffers);
  RET_CHECK(res) << "Failed to run cache update model: "
                 << res.Error().Message();
  return absl::OkStatus();
}

absl::Status NpuKVCache::RunDecode(absl::string_view signature) {
  if (method_ == KVCacheUpdateMethod::kWH) {
    return RunStageHWUpdate(cache_update_context_.decode_input_buffers,
                            cache_update_context_.decode_output_buffers,
                            decode_plan_);
  }
  absl::string_view sig =
      signature.empty() ? CacheUpdateSignatures::kDecodeCacheUpdate : signature;
  auto res =
      compiled_model_->Run(sig, cache_update_context_.decode_input_buffers,
                           cache_update_context_.decode_output_buffers);
  RET_CHECK(res) << "Failed to run cache update model: "
                 << res.Error().Message();
  return absl::OkStatus();
}

absl::Status NpuKVCache::SetVerifyPos(int start_step, int num_valid_tokens) {
  if (cache_update_context_.verify_input_buffers.contains(
          CacheUpdateSignatures::kInputPos)) {
    auto& pos_buf = cache_update_context_
                        .verify_input_buffers[CacheUpdateSignatures::kInputPos];
    LITERT_ASSIGN_OR_RETURN(
        auto pos_lock, ::litert::TensorBufferScopedLock::Create(
                           pos_buf, ::litert::TensorBuffer::LockMode::kWrite));
    auto* pos_ptr = static_cast<int32_t*>(pos_lock.second);
    LITERT_ASSIGN_OR_RETURN(RankedTensorType tensor_type, pos_buf.TensorType());
    int tensor_size = tensor_type.Layout().Dimensions()[0];
    for (int i = 0; i < tensor_size; ++i) {
      pos_ptr[i] = start_step + i;
    }
  }
  // If the verify cache update has a `valid_mask` input, it decides which
  // verify slices are committed, both for the in-place update (`kWH`, see
  // `HWKVCacheUpdate`) and for the model-based one (`kModel`). The buffer is
  // created all false, so it must be filled on every verify step: mark the
  // first `num_valid_tokens` positions (the input token and the accepted
  // drafts) as valid.
  if (cache_update_context_.verify_input_buffers.contains(
          CacheUpdateSignatures::kInputValidMask)) {
    auto& mask_buf =
        cache_update_context_
            .verify_input_buffers[CacheUpdateSignatures::kInputValidMask];
    LITERT_ASSIGN_OR_RETURN(RankedTensorType mask_type, mask_buf.TensorType());
    if (mask_type.ElementType() != ::litert::ElementType::Bool) {
      return absl::InvalidArgumentError("valid_mask must be Bool type");
    }
    LITERT_ASSIGN_OR_RETURN(size_t mask_size, mask_type.Layout().NumElements());
    LITERT_ASSIGN_OR_RETURN(
        auto mask_lock,
        ::litert::TensorBufferScopedLock::Create(
            mask_buf, ::litert::TensorBuffer::LockMode::kWrite));
    auto* mask_ptr = static_cast<bool*>(mask_lock.second);
    for (size_t i = 0; i < mask_size; ++i) {
      mask_ptr[i] =
          num_valid_tokens < 0 || i < static_cast<size_t>(num_valid_tokens);
    }
  }
  return absl::OkStatus();
}

absl::Status NpuKVCache::CommitVerifiedKVCache(int start_step,
                                               int num_valid_tokens,
                                               absl::string_view signature) {
  if (num_valid_tokens < 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("num_valid_tokens must be positive: ", num_valid_tokens));
  }
  LITERT_RETURN_IF_ERROR(SetVerifyPos(start_step, num_valid_tokens));
  if (method_ == KVCacheUpdateMethod::kWH) {
    return RunStageHWUpdate(cache_update_context_.verify_input_buffers,
                            cache_update_context_.verify_output_buffers,
                            verify_plan_, num_valid_tokens);
  }
  absl::string_view sig =
      signature.empty() ? CacheUpdateSignatures::kVerifyCacheUpdate : signature;
  LITERT_RETURN_IF_ERROR(
      compiled_model_->Run(sig, cache_update_context_.verify_input_buffers,
                           cache_update_context_.verify_output_buffers));
  return absl::OkStatus();
}

absl::Status NpuKVCache::CopySingleKVCacheBuffer(
    const ::litert::TensorBuffer& src, ::litert::TensorBuffer& dst,
    int active_seq_len, int64_t kv_cache_init_value, int sequence_axis) {
  if (active_seq_len <= 0) {
    return absl::OkStatus();
  }
  LITERT_ASSIGN_OR_RETURN(auto src_type, src.TensorType());
  LITERT_ASSIGN_OR_RETURN(auto dst_type, dst.TensorType());
  if (src_type.ElementType() != dst_type.ElementType()) {
    return absl::InvalidArgumentError(
        absl::StrCat("KV cache buffers have mismatched element types: src=",
                     static_cast<int>(src_type.ElementType()), ", dst=",
                     static_cast<int>(dst_type.ElementType())));
  }

  auto src_dims = src_type.Layout().Dimensions();
  auto dst_dims = dst_type.Layout().Dimensions();
  if (src_dims.size() != dst_dims.size()) {
    return absl::InvalidArgumentError(
        absl::StrCat("KV cache buffers have mismatched ranks: src=",
                     src_dims.size(), ", dst=", dst_dims.size()));
  }

  int seq_dim_idx = sequence_axis;
  if (seq_dim_idx < 0) {
    // No layout information for this buffer: fall back to inferring the
    // sequence axis from the shape difference.
    for (int i = 0; i < src_dims.size(); ++i) {
      if (src_dims[i] != dst_dims[i]) {
        seq_dim_idx = i;
        break;
      }
    }
    if (seq_dim_idx < 0) {
      // Identical shapes and no axis to fall back on: assume `src` and `dst`
      // alias the same allocation, so there is nothing to migrate.
      return absl::OkStatus();
    }
  } else if (seq_dim_idx >= static_cast<int>(src_dims.size())) {
    return absl::InvalidArgumentError(absl::StrCat(
        "KV cache sequence axis ", seq_dim_idx, " is out of range for a rank-",
        src_dims.size(), " buffer."));
  }

  for (int i = 0; i < src_dims.size(); ++i) {
    if (i != seq_dim_idx && src_dims[i] != dst_dims[i]) {
      return absl::InternalError(
          absl::StrCat("KV cache buffers differ in non-sequence dimension ", i,
                       ": src=", src_dims[i], ", dst=", dst_dims[i]));
    }
  }

  LITERT_ASSIGN_OR_RETURN(auto src_lock,
                          ::litert::TensorBufferScopedLock::Create(
                              const_cast<::litert::TensorBuffer&>(src),
                              ::litert::TensorBuffer::LockMode::kRead));
  LITERT_ASSIGN_OR_RETURN(auto dst_lock,
                          ::litert::TensorBufferScopedLock::Create(
                              dst, ::litert::TensorBuffer::LockMode::kWrite));

  auto byte_width_opt = ::litert::GetByteWidth(src_type.ElementType());
  if (!byte_width_opt.has_value()) {
    return absl::InternalError("Unsupported element type in KV cache.");
  }
  const auto& byte_width = *byte_width_opt;

  const char* src_ptr = static_cast<const char*>(src_lock.second);
  char* dst_ptr = static_cast<char*>(dst_lock.second);

  size_t S_src = src_dims[seq_dim_idx];
  size_t S_dst = dst_dims[seq_dim_idx];

  if (src_ptr == dst_ptr && S_src == S_dst) {
    // `src` and `dst` alias the same allocation and were not resized, so the
    // data is already where it needs to be.
    return absl::OkStatus();
  }

  auto clear_range = [&](size_t element_offset, size_t num_elements) {
    FillKvCacheBytes(dst_ptr + byte_width.NumBytes(element_offset),
                     byte_width.NumBytes(num_elements), dst_type.ElementType(),
                     kv_cache_init_value);
  };

  size_t outer_count = 1;
  for (int i = 0; i < seq_dim_idx; ++i) {
    outer_count *= src_dims[i];
  }
  size_t inner_count = 1;
  for (size_t i = seq_dim_idx + 1; i < src_dims.size(); ++i) {
    inner_count *= src_dims[i];
  }

  // When the buffer grew we only need the active prefix; the rest of the
  // destination is padding. When it did not grow, `dst` is a distinct
  // allocation that must end up byte-identical to `src`, so everything is
  // copied. This matters for layers whose useful content is not confined to a
  // [0, active_seq_len) prefix, such as wrapped ring buffers.
  size_t valid_seq_len =
      S_dst > S_src ? std::min(static_cast<size_t>(active_seq_len), S_src)
                    : std::min(S_src, S_dst);
  size_t copy_elements_per_seq = valid_seq_len * inner_count;
  size_t bytes_to_copy = byte_width.NumBytes(copy_elements_per_seq);

  for (int64_t outer = static_cast<int64_t>(outer_count) - 1; outer >= 0;
       --outer) {
    size_t src_element_offset = outer * S_src * inner_count;
    size_t dst_element_offset = outer * S_dst * inner_count;
    size_t src_byte_offset = byte_width.NumBytes(src_element_offset);
    size_t dst_byte_offset = byte_width.NumBytes(dst_element_offset);
    std::memmove(dst_ptr + dst_byte_offset, src_ptr + src_byte_offset,
                 bytes_to_copy);
  }

  for (size_t outer = 0; outer < outer_count; ++outer) {
    size_t padding_element_offset =
        (outer * S_dst + valid_seq_len) * inner_count;
    size_t padding_num_elements = (S_dst - valid_seq_len) * inner_count;
    clear_range(padding_element_offset, padding_num_elements);
  }

  return absl::OkStatus();
}

absl::Status NpuKVCache::CopyKVCache(
    const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        src_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& dst_buffers,
    int active_seq_len) {
  if (active_seq_len <= 0) {
    return absl::OkStatus();
  }

  for (const auto& [name, src_buf] : src_buffers) {
    if (!name.starts_with(kKvCacheKRootName) &&
        !name.starts_with(kKvCacheVRootName) &&
        !name.starts_with(kKvCacheCRootName)) {
      continue;
    }
    auto dst_it = dst_buffers.find(name);
    if (dst_it == dst_buffers.end()) {
      continue;
    }
    // Prefer the sequence axis recorded in the model layout. Buffers the
    // layout does not describe fall back to shape-based inference inside
    // CopySingleKVCacheBuffer.
    int sequence_axis = -1;
    if (layout_ != nullptr) {
      if (auto info = layout_->kv_cache_buffers.find(name);
          info != layout_->kv_cache_buffers.end()) {
        sequence_axis = info->second.sequence_axis;
      }
    }
    LITERT_RETURN_IF_ERROR(
        CopySingleKVCacheBuffer(src_buf, dst_it->second, active_seq_len,
                                kv_cache_init_value_, sequence_axis));
  }

  return absl::OkStatus();
}

absl::Status NpuKVCache::UpdateKVCacheBuffers(
    const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        input_kv_cache_buffers,
    const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        prefill_output_kv_cache_slice_buffers,
    const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        decode_output_kv_cache_slice_buffers,
    const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        verify_output_kv_cache_slice_buffers) {
  InvalidateStagePlans();
  for (const auto& [name, buf] : input_kv_cache_buffers) {
    if (cache_update_context_.prefill_input_buffers.contains(name)) {
      LITERT_ASSIGN_OR_RETURN(cache_update_context_.prefill_input_buffers[name],
                              buf.Duplicate());
    }
    if (cache_update_context_.prefill_output_buffers.contains(name)) {
      LITERT_ASSIGN_OR_RETURN(
          cache_update_context_.prefill_output_buffers[name], buf.Duplicate());
    }
    if (cache_update_context_.decode_input_buffers.contains(name)) {
      LITERT_ASSIGN_OR_RETURN(cache_update_context_.decode_input_buffers[name],
                              buf.Duplicate());
    }
    if (cache_update_context_.decode_output_buffers.contains(name)) {
      LITERT_ASSIGN_OR_RETURN(cache_update_context_.decode_output_buffers[name],
                              buf.Duplicate());
    }
    if (cache_update_context_.verify_input_buffers.contains(name)) {
      LITERT_ASSIGN_OR_RETURN(cache_update_context_.verify_input_buffers[name],
                              buf.Duplicate());
    }
    if (cache_update_context_.verify_output_buffers.contains(name)) {
      LITERT_ASSIGN_OR_RETURN(cache_update_context_.verify_output_buffers[name],
                              buf.Duplicate());
    }
  }
  for (const auto& [name, buf] : prefill_output_kv_cache_slice_buffers) {
    if (cache_update_context_.prefill_input_buffers.contains(name)) {
      LITERT_ASSIGN_OR_RETURN(cache_update_context_.prefill_input_buffers[name],
                              buf.Duplicate());
    }
  }
  for (const auto& [name, buf] : decode_output_kv_cache_slice_buffers) {
    if (cache_update_context_.decode_input_buffers.contains(name)) {
      LITERT_ASSIGN_OR_RETURN(cache_update_context_.decode_input_buffers[name],
                              buf.Duplicate());
    }
  }
  for (const auto& [name, buf] : verify_output_kv_cache_slice_buffers) {
    if (cache_update_context_.verify_input_buffers.contains(name)) {
      LITERT_ASSIGN_OR_RETURN(cache_update_context_.verify_input_buffers[name],
                              buf.Duplicate());
    }
  }
  return absl::OkStatus();
}

}  // namespace litert::lm
