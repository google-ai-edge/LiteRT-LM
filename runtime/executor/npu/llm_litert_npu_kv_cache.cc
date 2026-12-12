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

constexpr int kSliceOuterRank = 2;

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

absl::Status ScatterSliceIntoCache(
    ::litert::TensorBuffer& cache, const void* slice_ptr,
    const ScatterGeometry& g, const int32_t* input_pos_ptr,
    size_t pos_num_elements, const bool* valid_mask, int num_valid_tokens) {
  int64_t real_start = 0;
  int64_t real_len = g.slice_seq;
  int64_t start_pos = input_pos_ptr[0];

  if (valid_mask != nullptr) {
    int64_t mask_offset =
        static_cast<int64_t>(pos_num_elements) - g.slice_seq;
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
      start_pos = input_pos_ptr[mask_offset + real_start];
    } else {
      real_len = 0;
    }
  } else {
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

  LITERT_ASSIGN_OR_RETURN(
      auto cache_lock, ::litert::TensorBufferScopedLock::Create(
                           cache, ::litert::TensorBuffer::LockMode::kWrite));
  if (cache_lock.second == nullptr || slice_ptr == nullptr) {
    return absl::InternalError(
        "Failed to lock cache or slice pointer is null");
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
              std::memcpy(
                  c_ptr + (wrapped_pos * hidden_dim + h) * element_size,
                  s_ptr + (h * slice_seq + slice_s) * element_size,
                  element_size);
            }
          }
        }
      }
    } else {
      // Cache is [..., hidden, seq]
      if (slice_seq == 1) {
        const uint8_t* s_ptr_offset =
            s_ptr + (real_start * hidden_dim * element_size);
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
        } else if (element_size == 2) {
          int64_t h = 0;
          const uint16_t* s16 = reinterpret_cast<const uint16_t*>(s_ptr_offset);
          uint16_t* c16 = reinterpret_cast<uint16_t*>(c_ptr);
          for (; h <= hidden_dim - 8; h += 8) {
            uint16x8_t v = vld1q_u16(s16 + h);
            c16[(h + 0) * cache_seq + wp] = vgetq_lane_u16(v, 0);
            c16[(h + 1) * cache_seq + wp] = vgetq_lane_u16(v, 1);
            c16[(h + 2) * cache_seq + wp] = vgetq_lane_u16(v, 2);
            c16[(h + 3) * cache_seq + wp] = vgetq_lane_u16(v, 3);
            c16[(h + 4) * cache_seq + wp] = vgetq_lane_u16(v, 4);
            c16[(h + 5) * cache_seq + wp] = vgetq_lane_u16(v, 5);
            c16[(h + 6) * cache_seq + wp] = vgetq_lane_u16(v, 6);
            c16[(h + 7) * cache_seq + wp] = vgetq_lane_u16(v, 7);
          }
          for (; h < hidden_dim; ++h) {
            c16[h * cache_seq + wp] = s16[h];
          }
        } else if (element_size == 4) {
          int64_t h = 0;
          const uint32_t* s32 = reinterpret_cast<const uint32_t*>(s_ptr_offset);
          uint32_t* c32 = reinterpret_cast<uint32_t*>(c_ptr);
          for (; h <= hidden_dim - 4; h += 4) {
            uint32x4_t v = vld1q_u32(s32 + h);
            c32[(h + 0) * cache_seq + wp] = vgetq_lane_u32(v, 0);
            c32[(h + 1) * cache_seq + wp] = vgetq_lane_u32(v, 1);
            c32[(h + 2) * cache_seq + wp] = vgetq_lane_u32(v, 2);
            c32[(h + 3) * cache_seq + wp] = vgetq_lane_u32(v, 3);
          }
          for (; h < hidden_dim; ++h) {
            c32[h * cache_seq + wp] = s32[h];
          }
        } else {
#endif
          if (element_size == 4) {
            const uint32_t* s32 =
                reinterpret_cast<const uint32_t*>(s_ptr_offset);
            uint32_t* c32 = reinterpret_cast<uint32_t*>(c_ptr);
            for (int64_t h = 0; h < hidden_dim; ++h) {
              c32[h * cache_seq + wp] = s32[h];
            }
          } else {
            for (int64_t h = 0; h < hidden_dim; ++h) {
              std::memcpy(c_ptr + (h * cache_seq + wp) * element_size,
                          s_ptr_offset + h * element_size, element_size);
            }
          }
#if defined(__ANDROID__) && defined(__ARM_NEON) && defined(__aarch64__)
        }
#endif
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
              std::memcpy(
                  c_ptr + (h * cache_seq + wrapped_pos) * element_size,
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

absl::Status HWKVCacheUpdate(
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& in_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& out_buffers,
    const NpuGraphLayout* layout,
    const absl::flat_hash_map<absl::string_view, HWQuantParams>& quant_params,
    int num_valid_tokens) {
  RET_CHECK(layout != nullptr) << "layout must not be null";
  const auto* info_map = &layout->kv_cache_buffers;
  bool enable_ringbuffer = layout->uses_ringbuffer;

  static constexpr absl::string_view kInputPos = "input_pos";
  if (!in_buffers.contains(kInputPos)) {
    return absl::InvalidArgumentError("Missing input_pos buffer");
  }
  auto& input_pos_buffer = in_buffers.at(kInputPos);

  LITERT_ASSIGN_OR_RETURN(auto pos_type, input_pos_buffer.TensorType());
  LITERT_ASSIGN_OR_RETURN(size_t pos_num_elements,
                          pos_type.Layout().NumElements());
  if (pos_num_elements == 0) {
    return absl::InvalidArgumentError("input_pos buffer is empty");
  }

  LITERT_ASSIGN_OR_RETURN(
      auto pos_lock,
      ::litert::TensorBufferScopedLock::Create(
          input_pos_buffer, ::litert::TensorBuffer::LockMode::kRead));
  if (pos_lock.second == nullptr) {
    return absl::InternalError("Failed to lock input_pos buffer");
  }

  const int32_t* input_pos_ptr = static_cast<const int32_t*>(pos_lock.second);

  // Extract the valid mask if present, which is used to filter out padding
  // tokens and to only update the cache with valid tokens.
  static constexpr absl::string_view kValidMask = "valid_mask";
  const bool* valid_mask = nullptr;
  std::optional<::litert::TensorBufferScopedLock> valid_mask_lock;
  if (in_buffers.contains(kValidMask)) {
    auto& buf = in_buffers.at(kValidMask);
    LITERT_ASSIGN_OR_RETURN(auto valid_mask_type, buf.TensorType());
    if (valid_mask_type.ElementType() != ::litert::ElementType::Bool) {
      return absl::InvalidArgumentError("valid_mask must be Bool type");
    }
    LITERT_ASSIGN_OR_RETURN(auto lock,
                            ::litert::TensorBufferScopedLock::Create(
                                buf, ::litert::TensorBuffer::LockMode::kRead));
    valid_mask = static_cast<const bool*>(lock.second);
    valid_mask_lock.emplace(std::move(lock.first));
  }

  auto perform_update = [&](::litert::TensorBuffer& cache,
                            const ::litert::RankedTensorType& slice_type,
                            const void* slice_ptr, size_t slice_bytes,
                            absl::string_view cache_name,
                            absl::string_view slice_name) -> absl::Status {
    LITERT_ASSIGN_OR_RETURN(auto cache_type, cache.TensorType());

    int cache_rank = cache_type.Layout().Rank();
    int slice_rank = slice_type.Layout().Rank();
    if (cache_rank < 2 || slice_rank < 2) {
      return absl::InvalidArgumentError("Cache and slice must have rank >= 2");
    }

    auto cache_dims = cache_type.Layout().Dimensions();
    auto slice_dims = slice_type.Layout().Dimensions();

    LITERT_ASSIGN_OR_RETURN(size_t cache_bytes, cache.Size());

    if (cache_type.ElementType() != slice_type.ElementType()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Cache and slice element types do not match: ",
                       (int)cache_type.ElementType(), " vs ",
                       (int)slice_type.ElementType()));
    }

    auto byte_width = ::litert::GetByteWidth(cache_type.ElementType());
    if (!byte_width.has_value()) {
      return absl::InvalidArgumentError("Unsupported cache element type");
    }
    size_t element_size = byte_width->NumBytes();

    LITERT_ASSIGN_OR_RETURN(size_t cache_num_elements,
                            cache_type.Layout().NumElements());
    if (cache_num_elements == 0) {
      return absl::InvalidArgumentError("Cache layout has 0 elements");
    }

    auto it = info_map->find(cache_name);
    if (it == info_map->end() || it->second.sequence_axis < 0 ||
        it->second.sequence_axis >= cache_rank) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Missing or invalid buffer info for cache buffer: ", cache_name));
    }
    int cache_seq_dim = it->second.sequence_axis;
    int64_t cache_seq = cache_dims[cache_seq_dim];
    int hidden_dim_axis =
        (cache_seq_dim == cache_rank - 1) ? cache_rank - 2 : cache_rank - 1;
    int64_t hidden_dim = cache_dims[hidden_dim_axis];
    bool is_layer_ringbuffer = it->second.is_local || enable_ringbuffer;

    auto slice_it = info_map->find(slice_name);
    if (slice_it == info_map->end() || slice_it->second.sequence_axis < 0 ||
        slice_it->second.sequence_axis >= slice_rank) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Missing or invalid buffer info for slice buffer: ", slice_name));
    }
    int slice_seq_dim = slice_it->second.sequence_axis;
    int64_t slice_seq = slice_dims[slice_seq_dim];

    if (slice_seq > cache_seq) {
      return absl::InvalidArgumentError(
          absl::StrCat("Slice sequence length (", slice_seq,
                       ") exceeds cache capacity (", cache_seq, ")"));
    }

    int64_t cache_outer_size = 1;
    for (int i = 0; i < cache_rank - kSliceOuterRank; ++i) {
      cache_outer_size *= cache_dims[i];
    }
    int64_t slice_outer_size = 1;
    for (int i = 0; i < slice_rank - kSliceOuterRank; ++i) {
      slice_outer_size *= slice_dims[i];
    }
    if (cache_outer_size != slice_outer_size) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Cache and slice outer sizes do not match: ", cache_outer_size,
          " vs ", slice_outer_size));
    }

    size_t expected_cache_size =
        cache_outer_size * cache_seq * hidden_dim * element_size;
    if (cache_bytes < expected_cache_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("Cache buffer size is too small: ", cache_bytes,
                       " vs expected ", expected_cache_size));
    }
    size_t expected_slice_size =
        slice_outer_size * slice_seq * hidden_dim * element_size;
    if (slice_bytes < expected_slice_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("Slice buffer size is too small: ", slice_bytes,
                       " vs expected ", expected_slice_size));
    }

    ScatterGeometry geom{
        .element_size = element_size,
        .outer_size = cache_outer_size,
        .cache_seq = cache_seq,
        .hidden_dim = hidden_dim,
        .slice_seq = slice_seq,
        .cache_is_transposed = (cache_seq_dim == cache_rank - 1),
        .slice_is_transposed = (slice_seq_dim == slice_rank - 1),
        .is_layer_ringbuffer = is_layer_ringbuffer,
    };
    return ScatterSliceIntoCache(cache, slice_ptr, geom, input_pos_ptr,
                                 pos_num_elements, valid_mask,
                                 num_valid_tokens);
  };

  std::vector<float> dequantized_slice_scratch;
  auto run_single_update =
      [&](::litert::TensorBuffer& cache, const ::litert::TensorBuffer& slice,
          const RankedTensorType& cache_type,
          const RankedTensorType& slice_type, absl::string_view cache_name,
          absl::string_view slice_name) -> absl::Status {
    LITERT_ASSIGN_OR_RETURN(auto slice_lock,
                            ::litert::TensorBufferScopedLock::Create(
                                const_cast<::litert::TensorBuffer&>(slice),
                                ::litert::TensorBuffer::LockMode::kRead));
    if (slice_lock.second == nullptr) {
      return absl::InternalError(
          absl::StrCat("Failed to lock slice buffer for ", slice_name));
    }

    LITERT_ASSIGN_OR_RETURN(size_t slice_bytes, slice.Size());

    if (cache_type.ElementType() != slice_type.ElementType()) {
      if (cache_type.ElementType() == ::litert::ElementType::Float32 &&
          slice_type.ElementType() == ::litert::ElementType::Int16) {
        // Dequantize Int16 to Float32
        LITERT_ASSIGN_OR_RETURN(size_t num_elements,
                                slice_type.Layout().NumElements());
        dequantized_slice_scratch.resize(num_elements);

        float scale = 1.0f;
        int64_t zero_point = 0;
        std::string s_name = std::string(slice_name);
        if (quant_params.contains(s_name)) {
          scale = quant_params.at(s_name).scale;
          zero_point = quant_params.at(s_name).zero_point;
        }

        const int16_t* src = static_cast<const int16_t*>(slice_lock.second);
        for (size_t i = 0; i < num_elements; ++i) {
          dequantized_slice_scratch[i] =
              (static_cast<float>(src[i]) - zero_point) * scale;
        }

        RankedTensorType dequantized_slice_type(
            ::litert::ElementType::Float32,
            ::litert::Layout(
                static_cast<const LiteRtLayout&>(slice_type.Layout())));
        size_t dequantized_slice_bytes = num_elements * sizeof(float);

        auto status = perform_update(
            cache, dequantized_slice_type, dequantized_slice_scratch.data(),
            dequantized_slice_bytes, cache_name, slice_name);
        if (!status.ok()) {
          return absl::Status(
              status.code(),
              absl::StrCat("Failed updating ", cache_name, " with ", slice_name,
                           " (dequantized): ", status.message()));
        }
      } else {
        return absl::InvalidArgumentError(
            absl::StrCat("Unsupported type mismatch for ", cache_name, " vs ",
                         slice_name, ": ", (int)cache_type.ElementType(),
                         " vs ", (int)slice_type.ElementType()));
      }
    } else {
      // Direct update
      auto status = perform_update(cache, slice_type, slice_lock.second,
                                   slice_bytes, cache_name, slice_name);
      if (!status.ok()) {
        return absl::Status(
            status.code(),
            absl::StrCat("Failed updating ", cache_name, " with ", slice_name,
                         ": ", status.message()));
      }
    }
    return absl::OkStatus();
  };

  auto perform_copy = [](::litert::TensorBuffer& dest,
                         const ::litert::TensorBuffer& src) -> absl::Status {
    LITERT_ASSIGN_OR_RETURN(size_t dest_bytes, dest.Size());
    LITERT_ASSIGN_OR_RETURN(size_t src_bytes, src.Size());
    if (dest_bytes != src_bytes) {
      return absl::InvalidArgumentError("Buffer size mismatch for copy");
    }
    LITERT_ASSIGN_OR_RETURN(
        auto dest_lock, ::litert::TensorBufferScopedLock::Create(
                            dest, ::litert::TensorBuffer::LockMode::kWrite));
    LITERT_ASSIGN_OR_RETURN(auto src_lock,
                            ::litert::TensorBufferScopedLock::Create(
                                src, ::litert::TensorBuffer::LockMode::kRead));
    std::memcpy(dest_lock.second, src_lock.second, dest_bytes);
    return absl::OkStatus();
  };

  for (const auto& [name, buffer] : in_buffers) {
    if (name.starts_with("kv_cache_k_")) {
      int layer_id = std::stoi(std::string(name).substr(11));
      char v_cache_name[32];
      snprintf(v_cache_name, sizeof(v_cache_name), "kv_cache_v_%d", layer_id);
      char k_slice_name[32];
      snprintf(k_slice_name, sizeof(k_slice_name), "kv_slice_k_%d", layer_id);
      char v_slice_name[32];
      snprintf(v_slice_name, sizeof(v_slice_name), "kv_slice_v_%d", layer_id);

      if (!in_buffers.contains(v_cache_name) ||
          !in_buffers.contains(k_slice_name) ||
          !in_buffers.contains(v_slice_name)) {
        return absl::FailedPreconditionError(absl::StrCat(
            "Missing matching K/V cache/slice buffers for layer ", layer_id));
      }

      auto& in_k_cache = in_buffers.at(name);
      auto& in_v_cache = in_buffers.at(v_cache_name);
      const auto& k_slice = in_buffers.at(k_slice_name);
      const auto& v_slice = in_buffers.at(v_slice_name);

      LITERT_ASSIGN_OR_RETURN(auto k_cache_type, in_k_cache.TensorType());
      LITERT_ASSIGN_OR_RETURN(auto v_cache_type, in_v_cache.TensorType());
      LITERT_ASSIGN_OR_RETURN(auto k_slice_type, k_slice.TensorType());
      LITERT_ASSIGN_OR_RETURN(auto v_slice_type, v_slice.TensorType());

      LITERT_RETURN_IF_ERROR(run_single_update(
          in_k_cache, k_slice, k_cache_type, k_slice_type, name, k_slice_name));
      LITERT_RETURN_IF_ERROR(run_single_update(in_v_cache, v_slice,
                                               v_cache_type, v_slice_type,
                                               v_cache_name, v_slice_name));

      if (out_buffers.contains(name)) {
        auto& out_k_cache = out_buffers.at(name);
        if (in_k_cache.Get() != out_k_cache.Get()) {
          LITERT_RETURN_IF_ERROR(run_single_update(out_k_cache, k_slice,
                                                   k_cache_type, k_slice_type,
                                                   name, k_slice_name));
        }
      }
      if (out_buffers.contains(v_cache_name)) {
        auto& out_v_cache = out_buffers.at(v_cache_name);
        if (in_v_cache.Get() != out_v_cache.Get()) {
          LITERT_RETURN_IF_ERROR(run_single_update(out_v_cache, v_slice,
                                                   v_cache_type, v_slice_type,
                                                   v_cache_name, v_slice_name));
        }
      }
    }
  }

  // Update C caches if exists.
  for (const auto& [name, buffer] : in_buffers) {
    if (name.starts_with("kv_cache_c_")) {
      int layer_id = std::stoi(std::string(name).substr(11));
      char c_slice_name[32];
      snprintf(c_slice_name, sizeof(c_slice_name), "kv_slice_c_%d", layer_id);

      if (!in_buffers.contains(c_slice_name)) {
        return absl::FailedPreconditionError(absl::StrCat(
            "Missing matching C slice buffer for layer ", layer_id));
      }

      auto& in_c_cache = in_buffers.at(name);
      const auto& c_slice = in_buffers.at(c_slice_name);

      LITERT_RETURN_IF_ERROR(perform_copy(in_c_cache, c_slice));

      if (out_buffers.contains(name)) {
        auto& out_c_cache = out_buffers.at(name);
        if (in_c_cache.Get() != out_c_cache.Get()) {
          LITERT_RETURN_IF_ERROR(perform_copy(out_c_cache, c_slice));
        }
      }
    }
  }

  return absl::OkStatus();
}

// -----------------------------------------------------------------------------
// NpuKVCache Implementation
// -----------------------------------------------------------------------------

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

absl::Status NpuKVCache::BuildStagePlan(
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& in_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& out_buffers,
    StageUpdatePlan& plan) {
  plan.initialized = false;
  plan.input_pos = nullptr;
  plan.pos_num_elements = 0;
  plan.valid_mask = nullptr;
  plan.kv_entries.clear();
  plan.copy_entries.clear();

  constexpr absl::string_view kInputPos = "input_pos";
  constexpr absl::string_view kValidMask = "valid_mask";
  if (!in_buffers.contains(kInputPos)) {
    return absl::InvalidArgumentError("Missing input_pos buffer");
  }
  plan.input_pos = &in_buffers.at(kInputPos);
  LITERT_ASSIGN_OR_RETURN(auto pos_type, plan.input_pos->TensorType());
  if (pos_type.ElementType() != ::litert::ElementType::Int32) {
    return absl::InvalidArgumentError("input_pos must be Int32 type");
  }
  LITERT_ASSIGN_OR_RETURN(plan.pos_num_elements,
                          pos_type.Layout().NumElements());
  if (plan.pos_num_elements == 0) {
    return absl::InvalidArgumentError("input_pos cannot be empty");
  }
  if (in_buffers.contains(kValidMask)) {
    plan.valid_mask = &in_buffers.at(kValidMask);
    LITERT_ASSIGN_OR_RETURN(auto vm_type, plan.valid_mask->TensorType());
    if (vm_type.ElementType() != ::litert::ElementType::Bool) {
      return absl::InvalidArgumentError("valid_mask must be Bool type");
    }
  }

  const auto* info_map = &layout_->kv_cache_buffers;
  const bool enable_ringbuffer = layout_->uses_ringbuffer;

  auto add_kv_entry = [&](::litert::TensorBuffer& in_cache,
                          ::litert::TensorBuffer* out_cache,
                          const ::litert::TensorBuffer& slice,
                          absl::string_view cache_name,
                          absl::string_view slice_name) -> absl::Status {
    LITERT_ASSIGN_OR_RETURN(auto cache_type, in_cache.TensorType());
    LITERT_ASSIGN_OR_RETURN(auto slice_type, slice.TensorType());
    const int cache_rank = cache_type.Layout().Rank();
    const int slice_rank = slice_type.Layout().Rank();
    if (cache_rank < 2 || slice_rank < 2) {
      return absl::InvalidArgumentError("Cache and slice must have rank >= 2");
    }
    bool dequant_int16 = false;
    float scale = 1.0f;
    int64_t zero_point = 0;
    if (cache_type.ElementType() != slice_type.ElementType()) {
      if (cache_type.ElementType() == ::litert::ElementType::Float32 &&
          slice_type.ElementType() == ::litert::ElementType::Int16) {
        dequant_int16 = true;
        if (auto qit = kv_quant_params_.find(slice_name);
            qit != kv_quant_params_.end()) {
          scale = qit->second.scale;
          zero_point = qit->second.zero_point;
        }
      } else {
        return absl::InvalidArgumentError(absl::StrCat(
            "Unsupported type mismatch for ", cache_name, " vs ", slice_name));
      }
    }
    auto byte_width = ::litert::GetByteWidth(cache_type.ElementType());
    if (!byte_width.has_value()) {
      return absl::InvalidArgumentError("Unsupported cache element type");
    }
    const size_t element_size = byte_width->NumBytes();
    LITERT_ASSIGN_OR_RETURN(size_t cache_num_elems,
                            cache_type.Layout().NumElements());
    LITERT_ASSIGN_OR_RETURN(size_t slice_num_elems,
                            slice_type.Layout().NumElements());
    if (cache_num_elems == 0) {
      return absl::InvalidArgumentError("Cache layout has 0 elements");
    }
    auto cache_dims = cache_type.Layout().Dimensions();
    auto slice_dims = slice_type.Layout().Dimensions();
    auto cit = info_map->find(cache_name);
    if (cit == info_map->end() || cit->second.sequence_axis < 0 ||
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

    auto sit = info_map->find(slice_name);
    if (sit == info_map->end() || sit->second.sequence_axis < 0 ||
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
    for (int i = 0; i < cache_rank - 2; ++i) cache_outer *= cache_dims[i];
    int64_t slice_outer = 1;
    for (int i = 0; i < slice_rank - 2; ++i) slice_outer *= slice_dims[i];
    if (cache_outer != slice_outer) {
      return absl::InvalidArgumentError("Cache and slice outer sizes mismatch");
    }
    LITERT_ASSIGN_OR_RETURN(size_t cache_bytes, in_cache.Size());
    LITERT_ASSIGN_OR_RETURN(size_t slice_bytes, slice.Size());
    const size_t expected_cache_bytes =
        cache_outer * cache_seq * hidden_dim * element_size;
    const size_t expected_slice_bytes =
        slice_outer * slice_seq * hidden_dim *
        (dequant_int16 ? sizeof(int16_t) : element_size);
    if (cache_bytes < expected_cache_bytes ||
        slice_bytes < expected_slice_bytes) {
      return absl::InvalidArgumentError("Cache or slice buffer too small");
    }

    KVUpdateEntry entry;
    entry.in_cache = &in_cache;
    entry.out_cache =
        (out_cache != nullptr && out_cache->Get() != in_cache.Get()) ? out_cache
                                                                     : nullptr;
    entry.slice = &slice;
    entry.element_size = element_size;
    entry.slice_num_elements = slice_num_elems;
    entry.outer_size = cache_outer;
    entry.cache_seq = cache_seq;
    entry.hidden_dim = hidden_dim;
    entry.slice_seq = slice_seq;
    entry.cache_is_transposed = (cache_seq_dim == cache_rank - 1);
    entry.slice_is_transposed = (slice_seq_dim == slice_rank - 1);
    entry.is_layer_ringbuffer = is_layer_ringbuffer;
    entry.dequant_int16_to_fp32 = dequant_int16;
    entry.scale = scale;
    entry.zero_point = zero_point;
    plan.kv_entries.push_back(entry);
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
            "Missing matching KV cache/slice buffers for layer ", layer_id));
      }
      auto& in_k = in_buffers.at(name);
      auto& in_v = in_buffers.at(v_cache_name);
      auto* out_k = out_buffers.contains(name) ? &out_buffers.at(name) : nullptr;
      auto* out_v = out_buffers.contains(v_cache_name)
                        ? &out_buffers.at(v_cache_name)
                        : nullptr;
      LITERT_RETURN_IF_ERROR(add_kv_entry(
          in_k, out_k, in_buffers.at(k_slice_name), name, k_slice_name));
      LITERT_RETURN_IF_ERROR(add_kv_entry(in_v, out_v,
                                          in_buffers.at(v_slice_name),
                                          v_cache_name, v_slice_name));
    } else if (name.starts_with("kv_cache_c_")) {
      int layer_id = std::stoi(std::string(name).substr(11));
      char c_slice_name[32];
      snprintf(c_slice_name, sizeof(c_slice_name), "kv_slice_c_%d", layer_id);
      if (!in_buffers.contains(c_slice_name)) {
        return absl::FailedPreconditionError(absl::StrCat(
            "Missing matching C slice buffer for layer ", layer_id));
      }
      auto& in_c = in_buffers.at(name);
      const auto& c_slice = in_buffers.at(c_slice_name);
      LITERT_ASSIGN_OR_RETURN(size_t dest_bytes, in_c.Size());
      LITERT_ASSIGN_OR_RETURN(size_t src_bytes, c_slice.Size());
      if (dest_bytes != src_bytes) {
        return absl::InvalidArgumentError("Buffer size mismatch for copy");
      }
      auto* out_c = out_buffers.contains(name) ? &out_buffers.at(name) : nullptr;
      plan.copy_entries.push_back(
          {&in_c, (out_c && out_c->Get() != in_c.Get()) ? out_c : nullptr,
           &c_slice, dest_bytes});
    }
  }
  plan.initialized = true;
  return absl::OkStatus();
}

absl::Status NpuKVCache::RunCachedHWUpdate(StageUpdatePlan& plan,
                                           int num_valid_tokens) {
  LITERT_ASSIGN_OR_RETURN(
      auto pos_lock, ::litert::TensorBufferScopedLock::Create(
                         *plan.input_pos,
                         ::litert::TensorBuffer::LockMode::kRead));
  const int32_t* input_pos_ptr = static_cast<const int32_t*>(pos_lock.second);

  const bool* valid_mask = nullptr;
  std::optional<::litert::TensorBufferScopedLock> valid_mask_lock;
  if (plan.valid_mask != nullptr) {
    LITERT_ASSIGN_OR_RETURN(
        auto lock,
        ::litert::TensorBufferScopedLock::Create(
            *plan.valid_mask, ::litert::TensorBuffer::LockMode::kRead));
    valid_mask = static_cast<const bool*>(lock.second);
    valid_mask_lock.emplace(std::move(lock.first));
  }

  for (const auto& e : plan.kv_entries) {
    LITERT_ASSIGN_OR_RETURN(
        auto slice_lock,
        ::litert::TensorBufferScopedLock::Create(
            const_cast<::litert::TensorBuffer&>(*e.slice),
            ::litert::TensorBuffer::LockMode::kRead));
    const void* src_ptr = slice_lock.second;
    if (e.dequant_int16_to_fp32) {
      dequant_scratch_.resize(e.slice_num_elements);
      const int16_t* src = static_cast<const int16_t*>(src_ptr);
      for (size_t i = 0; i < e.slice_num_elements; ++i) {
        dequant_scratch_[i] =
            (static_cast<float>(src[i]) - e.zero_point) * e.scale;
      }
      src_ptr = dequant_scratch_.data();
    }
    const ScatterGeometry geom{
        .element_size = e.element_size,
        .outer_size = e.outer_size,
        .cache_seq = e.cache_seq,
        .hidden_dim = e.hidden_dim,
        .slice_seq = e.slice_seq,
        .cache_is_transposed = e.cache_is_transposed,
        .slice_is_transposed = e.slice_is_transposed,
        .is_layer_ringbuffer = e.is_layer_ringbuffer,
    };
    LITERT_RETURN_IF_ERROR(ScatterSliceIntoCache(
        *e.in_cache, src_ptr, geom, input_pos_ptr, plan.pos_num_elements,
        valid_mask, num_valid_tokens));
    if (e.out_cache != nullptr) {
      LITERT_RETURN_IF_ERROR(ScatterSliceIntoCache(
          *e.out_cache, src_ptr, geom, input_pos_ptr, plan.pos_num_elements,
          valid_mask, num_valid_tokens));
    }
  }

  for (const auto& c : plan.copy_entries) {
    LITERT_ASSIGN_OR_RETURN(
        auto src_lock,
        ::litert::TensorBufferScopedLock::Create(
            *c.slice, ::litert::TensorBuffer::LockMode::kRead));
    {
      LITERT_ASSIGN_OR_RETURN(
          auto dst_lock,
          ::litert::TensorBufferScopedLock::Create(
              *c.in_cache, ::litert::TensorBuffer::LockMode::kWrite));
      std::memcpy(dst_lock.second, src_lock.second, c.bytes);
    }
    if (c.out_cache != nullptr) {
      LITERT_ASSIGN_OR_RETURN(
          auto dst_lock,
          ::litert::TensorBufferScopedLock::Create(
              *c.out_cache, ::litert::TensorBuffer::LockMode::kWrite));
      std::memcpy(dst_lock.second, src_lock.second, c.bytes);
    }
  }
  return absl::OkStatus();
}

absl::Status NpuKVCache::RunPrefill(absl::string_view signature) {
  if (method_ == KVCacheUpdateMethod::kWH) {
    if (!prefill_plan_.initialized) {
      LITERT_RETURN_IF_ERROR(BuildStagePlan(
          cache_update_context_.prefill_input_buffers,
          cache_update_context_.prefill_output_buffers, prefill_plan_));
    }
    return RunCachedHWUpdate(prefill_plan_);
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
    if (!decode_plan_.initialized) {
      LITERT_RETURN_IF_ERROR(BuildStagePlan(
          cache_update_context_.decode_input_buffers,
          cache_update_context_.decode_output_buffers, decode_plan_));
    }
    return RunCachedHWUpdate(decode_plan_);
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
    if (!verify_plan_.initialized) {
      LITERT_RETURN_IF_ERROR(BuildStagePlan(
          cache_update_context_.verify_input_buffers,
          cache_update_context_.verify_output_buffers, verify_plan_));
    }
    return RunCachedHWUpdate(verify_plan_, num_valid_tokens);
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
