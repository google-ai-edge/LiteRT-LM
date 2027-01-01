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

#include "runtime/executor/npu/llm_litert_npu_mask.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/npu/llm_litert_npu_compiled_model_executor_utils.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {

namespace {

// Returns true if `token_ids[index]` is a vision token placeholder.
bool IsVisionToken(absl::Span<const int> token_ids, int64_t index) {
  return index >= 0 && index < static_cast<int64_t>(token_ids.size()) &&
         token_ids[index] == ExecutorVisionData::kSpecialToken;
}

// Internal template for filling masks.
// T: element type (int8_t or int16_t).
// valid_val: value for "unmasked" (127 for i8, 0 for i16).
// masked_val: value for "masked" (-128 for i8, -32767 for i16).
template <typename T>
void FillMasksInternal(T* mask_local, T* mask_global, int64_t seq_q,
                       int64_t seq_k, int32_t time_step,
                       const int32_t* input_tokens, int64_t input_tokens_size,
                       const bool* valid_mask, int64_t valid_mask_size,
                       T valid_val, T masked_val,
                       int64_t sliding_window_size = 512,
                       int64_t global_capacity = 0, bool is_drafter = false) {
  // Detection logic for capacity and batch_size.
  int64_t kv_cache_capacity = seq_k;
  bool has_batch_suffix = false;
  if (is_drafter) {
    if (global_capacity > 0) {
      kv_cache_capacity = std::min(global_capacity, seq_k);
    }
    has_batch_suffix = false;
  } else if (global_capacity > 0 && global_capacity < seq_k) {
    kv_cache_capacity = global_capacity;
    has_batch_suffix = true;
  } else if (seq_k > seq_q) {
    int64_t candidate_cap = seq_k - seq_q;
    // We assume capacity is a multiple of 64 for all models.
    // If it's not a multiple of 64, it might still be a regular mask
    // if seq_q is large (prefill) or if it's very close to a multiple of 64.
    if (candidate_cap % 64 == 0 || seq_q > 8) {
      kv_cache_capacity = candidate_cap;
      has_batch_suffix = true;
    } else {
      // Fallback: if seq_k is just slightly above a multiple of 64,
      // it's likely capacity + batch (e.g. 4097 for decode).
      int64_t nearest_64 = (seq_k / 64) * 64;
      if (nearest_64 > 0 && nearest_64 < seq_k && (seq_k - nearest_64) <= 8) {
        kv_cache_capacity = nearest_64;
        has_batch_suffix = true;
      }
    }
  }
  const int64_t batch_size = has_batch_suffix ? seq_q : 0;

  // Initialize with masked value (performance: memset if i8).
  if (sizeof(T) == 1) {
    if (mask_local) std::memset(mask_local, (int)masked_val, seq_q * seq_k);
    if (mask_global) std::memset(mask_global, (int)masked_val, seq_q * seq_k);
  } else {
    for (int64_t i = 0; i < seq_q * seq_k; ++i) {
      if (mask_local) mask_local[i] = masked_val;
      if (mask_global) mask_global[i] = masked_val;
    }
  }

  // Fill valid regions.
  for (int64_t q = 0; q < seq_q; ++q) {
    // effective_pos is the position of the query token in the sequence.
    const int64_t effective_pos = time_step + q;
    T* local_row = mask_local ? mask_local + (q * seq_k) : nullptr;
    T* global_row = mask_global ? mask_global + (q * seq_k) : nullptr;

    // KV Cache Part (indices 0 to capacity-1)
    // For Regular: valid if k < time_step.
    // For MTP: valid if k <= time_step.
    const int64_t kv_valid_limit =
        has_batch_suffix ? time_step : (time_step + 1);
    const int64_t local_window_size =
        (sliding_window_size > 0) ? sliding_window_size : kv_cache_capacity;
    for (int64_t k = 0; k < std::min(kv_valid_limit, kv_cache_capacity); ++k) {
      if (global_row) global_row[k] = valid_val;
      // Sliding window (local_window_size tokens).
      if (local_row && k >= effective_pos - (local_window_size - 1)) {
        local_row[k] = valid_val;
      }
    }

    // Batch/Draft Part (indices capacity to seq_k-1)
    if (has_batch_suffix) {
      for (int64_t k_rel = 0; k_rel < batch_size; ++k_rel) {
        int64_t k = kv_cache_capacity + k_rel;
        if (k >= seq_k) break;
        // Causal + Validity check (for verify_mask).
        bool is_valid = true;
        if (valid_mask != nullptr) {
          if (k_rel < valid_mask_size) {
            is_valid = valid_mask[k_rel];
          } else {
            is_valid = true;
          }
        } else if (input_tokens != nullptr) {
          if (seq_q > 1) {
            if (k_rel < input_tokens_size) {
              is_valid = (input_tokens[k_rel] != -1);
            }
          } else {
            is_valid = true;
          }
        }
        if (k_rel <= q && is_valid) {
          if (global_row) global_row[k] = valid_val;
          if (local_row)
            local_row[k] = valid_val;  // Current batch is always in window.
        }
      }
    }
  }
}

// Fills a single attention mask (either local or global) for a given
// time step.
//
// Args:
//   mask: Pointer to the mask buffer to be filled (size seq_q * seq_k).
//   seq_q: Query sequence length (number of queries/current batch size).
//   seq_k: Total key sequence length (capacity + batch_size).
//   time_step: Current logical time step in the generation.
//   input_tokens: Optional token IDs of the current batch (used to check
//     validity).
//   input_tokens_size: Size of the input_tokens array.
//   valid_mask: Optional boolean mask indicating valid tokens in the batch.
//   valid_mask_size: Size of the valid_mask array.
//   valid_val: The value representing "allow attention" (e.g., 0 or 127).
//   masked_val: The value representing "mask out attention" (e.g., -1e9 or
//     -128).
//   capacity: The physical capacity of the historical KV cache (excluding the
//     current batch).
//   uses_ringbuffer: If true, applies sliding window attention with ring buffer
//     logic.
//   window_size: The attention window size (only used if uses_ringbuffer is
//     true).
//   mask_type: The attention mask type of this mask. Only affects the current
//     batch part: kBidirectional attends to all batch tokens, and
//     kVisionBidirectional lets a vision query additionally attend to the later
//     vision tokens of its contiguous run of vision tokens in the batch.
//   token_ids: Optional raw (unclamped) token ids of the current batch, where
//     vision tokens are ExecutorVisionData::kSpecialToken. Required for
//     kVisionBidirectional to have any effect.
template <typename T>
void FillMaskSingle(T* mask, int64_t seq_q, int64_t seq_k, int32_t time_step,
                    const int32_t* input_tokens, int64_t input_tokens_size,
                    const bool* valid_mask, int64_t valid_mask_size,
                    T valid_val, T masked_val, int64_t capacity,
                    bool uses_ringbuffer, int64_t window_size,
                    proto::AttentionMaskType mask_type,
                    absl::Span<const int> token_ids,
                    bool is_drafter = false) {
  // Number of tokens processed in the current batch suffix (0 for past-only
  // drafter masks, or seq_q for prefill/decode/verify).
  const int64_t batch_size = is_drafter ? 0 : seq_q;
  // Number of historical tokens committed to the KV cache: `time_step` for
  // split-cache prefill/decode/verify, or `time_step + 1` for past-only
  // drafter masks queried at `drafter_step = start_step - 1`.
  const int64_t kv_valid_limit =
      is_drafter ? (static_cast<int64_t>(time_step) + 1)
                 : static_cast<int64_t>(time_step);

  // Start out by attending to no tokens.
  if (sizeof(T) == 1) {
    std::memset(mask, (int)masked_val, seq_q * seq_k);
  } else {
    for (int64_t i = 0; i < seq_q * seq_k; ++i) {
      mask[i] = masked_val;
    }
  }

  for (int64_t q = 0; q < seq_q; ++q) {
    const int64_t logical_pos = time_step + q;
    T* row = mask + (q * seq_k);

    // Fill in the mask for historical tokens stored in the KV cache.
    if (uses_ringbuffer) {
      for (int64_t k = 0; k < capacity; ++k) {
        // t_k is the logical token index (the token's absolute position in the
        // sequence, e.g., token 1050), whereas k is the physical slot in the
        // circular cache buffer (bounded by capacity, e.g., 0-511). We need
        // the logical index to check if the token falls within the attention
        // window.
        //
        // Before the cache is full, tokens are written sequentially, so
        // physical index k maps directly to logical token k.
        int64_t t_k = k;
        if (kv_valid_limit >= capacity && capacity > 0) {
          // 'age' is how many steps ago the token in slot k was written.
          // age = 0 means it was written at kv_valid_limit - 1 (the most recent
          // cached token).
          // age = capacity - 1 means it is the oldest token still in the cache.
          int64_t age = (kv_valid_limit - 1 - k + capacity) % capacity;
          t_k = kv_valid_limit - 1 - age;
        }
        // Ensure the token is a valid cached token and falls within the
        // sliding window constraint.
        if (t_k >= 0 && t_k < kv_valid_limit &&
            t_k >= logical_pos - window_size + 1) {
          row[k] = valid_val;
        }
      }
    } else {
      for (int64_t k = 0; k < std::min<int64_t>(kv_valid_limit, capacity);
           ++k) {
        row[k] = valid_val;
      }
    }

    if (batch_size == 0) {
      continue;
    }

    // Fill in the mask for the tokens in the current batch.
    //
    // By default the query attends causally to the batch tokens at or before
    // it. This mirrors FillRingBufferPrefillAttentionMask of the CPU/GPU
    // executor: with kVisionBidirectional a vision query also attends to the
    // later vision tokens of its contiguous run of vision tokens, and with
    // kBidirectional the query attends to all batch tokens. Local masks are
    // additionally bounded by the sliding window.
    const bool apply_window = uses_ringbuffer && window_size > 0;
    int64_t batch_start = 0;
    int64_t batch_end = q;  // Last batch index (inclusive) to attend to.
    if (mask_type == proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL) {
      batch_end = batch_size - 1;
    } else if (mask_type == proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL &&
               IsVisionToken(token_ids, q)) {
      int64_t search_end = static_cast<int64_t>(token_ids.size());
      if (apply_window) {
        search_end = std::min(search_end, q + window_size);
      }
      int64_t first_future_non_vision = q + 1;
      while (first_future_non_vision < search_end &&
             IsVisionToken(token_ids, first_future_non_vision)) {
        ++first_future_non_vision;
      }
      batch_end = first_future_non_vision - 1;
    }
    if (apply_window) {
      batch_start = std::max<int64_t>(0, q - window_size + 1);
      batch_end = std::min(batch_end, q + window_size - 1);
    }
    for (int64_t k_rel = batch_start; k_rel <= batch_end && k_rel < batch_size;
         ++k_rel) {
      // The current batch's tokens are appended after the history cache slots
      // [0, capacity-1] in the KV cache layout, so we offset by capacity.
      int64_t k = capacity + k_rel;
      if (k >= seq_k) break;

      bool is_valid = true;
      if (valid_mask != nullptr) {
        if (k_rel < valid_mask_size) {
          is_valid = valid_mask[k_rel];
        }
      } else if (input_tokens != nullptr) {
        if (seq_q > 1) {
          if (k_rel < input_tokens_size) {
            is_valid = (input_tokens[k_rel] != -1);
          }
        }
      }

      if (is_valid) {
        row[k] = valid_val;
      }
    }
  }
}

absl::Status UpdateInterleavedSWAMasks(
    void* local_ptr, void* global_ptr, ::litert::ElementType element_type,
    int64_t seq_q, int64_t seq_k_local, int64_t seq_k_global, int32_t time_step,
    const int32_t* input_tokens, int64_t input_tokens_size,
    const bool* valid_mask, int64_t valid_mask_size,
    int64_t sliding_window_size, int64_t local_capacity,
    int64_t global_capacity, proto::AttentionMaskType global_mask_type,
    proto::AttentionMaskType local_mask_type, absl::Span<const int> token_ids,
    bool is_drafter) {
  // Past-only drafter masks have no current-batch suffix (`batch_size == 0`),
  // whereas regular prefill/decode/verify masks append `seq_q` batch columns.
  const int64_t batch_size = is_drafter ? 0 : seq_q;
  // If capacities are not explicitly provided, fall back to calculating from
  // tensor dimensions (seq_k - batch_size).
  if (local_capacity <= 0) {
    local_capacity = seq_k_local - batch_size;
  }
  if (global_capacity <= 0) {
    global_capacity = seq_k_global - batch_size;
  }

  // The fill loops index [0, capacity) for the history slots and
  // [capacity, capacity + batch_size) for the current batch, so the mask has to
  // be at least capacity + batch_size wide. Capacities arrive from
  // NpuGraphLayout rather than being derived from the tensor dimensions, so a
  // capacity that does not fit the bound buffer means the layout and the graph
  // disagree. That is an internal invariant violation, not bad caller input,
  // hence RET_CHECK. Clamping instead would silently produce a mask for a cache
  // that is not the one the model is using.
  //
  // The non-negative lower bound has to be stated separately: the batch loop
  // writes row[capacity + k_rel] and only guards the upper end, so a negative
  // capacity indexes before the buffer. The width check alone does not catch
  // that, because the seq_k - batch_size fallback above reduces it to the
  // tautology seq_k <= seq_k whenever it is the source of the negative value.
  if (local_ptr != nullptr) {
    RET_CHECK(local_capacity >= 0 &&
              local_capacity + batch_size <= seq_k_local)
        << "Local mask capacity (" << local_capacity << ") plus batch size ("
        << batch_size << ") does not fit the local mask key dimension ("
        << seq_k_local << ").";
  }
  if (global_ptr != nullptr) {
    RET_CHECK(global_capacity >= 0 &&
              global_capacity + batch_size <= seq_k_global)
        << "Global mask capacity (" << global_capacity << ") plus batch size ("
        << batch_size << ") does not fit the global mask key dimension ("
        << seq_k_global << ").";
  }

  // The attention window size (how far back a token can attend).
  // In practice, this is optimized to match the local cache capacity to save
  // memory, but we keep them conceptually separate for flexibility and
  // clarity in FillMaskSingle.
  int64_t local_window_size =
      (sliding_window_size > 0) ? sliding_window_size : local_capacity;

  if (element_type == ::litert::ElementType::Int8) {
    if (local_ptr) {
      FillMaskSingle<int8_t>(
          static_cast<int8_t*>(local_ptr), seq_q, seq_k_local, time_step,
          input_tokens, input_tokens_size, valid_mask, valid_mask_size, 127,
          -128, local_capacity, /*uses_ringbuffer=*/true, local_window_size,
          local_mask_type, token_ids, is_drafter);
    }
    if (global_ptr) {
      FillMaskSingle<int8_t>(
          static_cast<int8_t*>(global_ptr), seq_q, seq_k_global, time_step,
          input_tokens, input_tokens_size, valid_mask, valid_mask_size, 127,
          -128, global_capacity, /*uses_ringbuffer=*/false, 0, global_mask_type,
          token_ids, is_drafter);
    }
  } else if (element_type == ::litert::ElementType::Int16) {
    if (local_ptr) {
      FillMaskSingle<int16_t>(
          static_cast<int16_t*>(local_ptr), seq_q, seq_k_local, time_step,
          input_tokens, input_tokens_size, valid_mask, valid_mask_size, 0,
          -32767, local_capacity, /*uses_ringbuffer=*/true, local_window_size,
          local_mask_type, token_ids, is_drafter);
    }
    if (global_ptr) {
      FillMaskSingle<int16_t>(
          static_cast<int16_t*>(global_ptr), seq_q, seq_k_global, time_step,
          input_tokens, input_tokens_size, valid_mask, valid_mask_size, 0,
          -32767, global_capacity, /*uses_ringbuffer=*/false, 0,
          global_mask_type, token_ids, is_drafter);
    }
  } else if (element_type == ::litert::ElementType::Float32) {
    if (local_ptr) {
      FillMaskSingle<float>(
          static_cast<float*>(local_ptr), seq_q, seq_k_local, time_step,
          input_tokens, input_tokens_size, valid_mask, valid_mask_size, 0.0f,
          -1e9f, local_capacity, /*uses_ringbuffer=*/true, local_window_size,
          local_mask_type, token_ids, is_drafter);
    }
    if (global_ptr) {
      FillMaskSingle<float>(
          static_cast<float*>(global_ptr), seq_q, seq_k_global, time_step,
          input_tokens, input_tokens_size, valid_mask, valid_mask_size, 0.0f,
          -1e9f, global_capacity, /*uses_ringbuffer=*/false, 0,
          global_mask_type, token_ids, is_drafter);
    }
  } else if (element_type == ::litert::ElementType::Float16) {
    if (local_ptr) {
      FillMaskSingle<uint16_t>(
          static_cast<uint16_t*>(local_ptr), seq_q, seq_k_local, time_step,
          input_tokens, input_tokens_size, valid_mask, valid_mask_size, 0x0000,
          0xFC00, local_capacity, /*uses_ringbuffer=*/true, local_window_size,
          local_mask_type, token_ids, is_drafter);
    }
    if (global_ptr) {
      FillMaskSingle<uint16_t>(
          static_cast<uint16_t*>(global_ptr), seq_q, seq_k_global, time_step,
          input_tokens, input_tokens_size, valid_mask, valid_mask_size, 0x0000,
          0xFC00, global_capacity, /*uses_ringbuffer=*/false, 0,
          global_mask_type, token_ids, is_drafter);
    }
  } else if (element_type == ::litert::ElementType::BFloat16) {
    if (local_ptr) {
      FillMaskSingle<uint16_t>(
          static_cast<uint16_t*>(local_ptr), seq_q, seq_k_local, time_step,
          input_tokens, input_tokens_size, valid_mask, valid_mask_size, 0x0000,
          0xFF80, local_capacity, /*uses_ringbuffer=*/true, local_window_size,
          local_mask_type, token_ids, is_drafter);
    }
    if (global_ptr) {
      FillMaskSingle<uint16_t>(
          static_cast<uint16_t*>(global_ptr), seq_q, seq_k_global, time_step,
          input_tokens, input_tokens_size, valid_mask, valid_mask_size, 0x0000,
          0xFF80, global_capacity, /*uses_ringbuffer=*/false, 0,
          global_mask_type, token_ids, is_drafter);
    }
  } else {
    return absl::InvalidArgumentError("Unsupported mask element type");
  }

  return absl::OkStatus();
}

absl::Status HWMaskUpdateInternal(
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& in_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& out_buffers,
    int64_t sliding_window_size, bool uses_ringbuffer, int64_t global_capacity,
    int64_t local_capacity, proto::AttentionMaskType global_mask_type,
    proto::AttentionMaskType local_mask_type, absl::Span<const int> token_ids,
    bool is_drafter) {
  static constexpr absl::string_view kMaskLocal = "mask_local";
  static constexpr absl::string_view kMaskGlobal = "mask_global";
  static constexpr absl::string_view kInputTimeStep = "time_step";
  static constexpr absl::string_view kInputTokens = "input_tokens";
  static constexpr absl::string_view kValidMask = "valid_mask";

  LITERT_ASSIGN_OR_RETURN(auto time_step_lock,
                          ::litert::TensorBufferScopedLock::Create(
                              in_buffers.at(kInputTimeStep),
                              ::litert::TensorBuffer::LockMode::kRead));
  int32_t time_step = static_cast<const int32_t*>(time_step_lock.second)[0];

  int64_t input_tokens_size = 0;
  std::optional<::litert::TensorBufferScopedLock> input_tokens_lock;
  const int32_t* input_tokens = nullptr;
  if (in_buffers.contains(kInputTokens)) {
    auto& buf = in_buffers.at(kInputTokens);
    LITERT_ASSIGN_OR_RETURN(auto type, buf.TensorType());
    LITERT_ASSIGN_OR_RETURN(auto num_elements, type.Layout().NumElements());
    input_tokens_size = num_elements;
    LITERT_ASSIGN_OR_RETURN(auto lock,
                            ::litert::TensorBufferScopedLock::Create(
                                buf, ::litert::TensorBuffer::LockMode::kRead));
    input_tokens = static_cast<const int32_t*>(lock.second);
    input_tokens_lock.emplace(std::move(lock.first));
  }

  // Get Outputs and Shapes
  ::litert::TensorBuffer* mask_local_buf =
      in_buffers.contains(kMaskLocal) ? &in_buffers.at(kMaskLocal) : nullptr;
  ::litert::TensorBuffer* mask_global_buf =
      in_buffers.contains(kMaskGlobal) ? &in_buffers.at(kMaskGlobal) : nullptr;

  // Fallback to out_buffers if not in in_buffers (legacy behavior or output
  // only)
  if (!mask_local_buf && out_buffers.contains(kMaskLocal))
    mask_local_buf = &out_buffers.at(kMaskLocal);
  if (!mask_global_buf && out_buffers.contains(kMaskGlobal))
    mask_global_buf = &out_buffers.at(kMaskGlobal);

  if (!mask_local_buf && !mask_global_buf) {
    return absl::InvalidArgumentError(
        "No mask buffer found in in_buffers or out_buffers");
  }

  int64_t seq_q_local = 0;  // query sequence length, local mask
  int64_t seq_k_local = 0;  // key sequence length, local mask
  if (mask_local_buf) {
    LITERT_ASSIGN_OR_RETURN(auto type, mask_local_buf->TensorType());
    auto dims = type.Layout().Dimensions();
    int rank = type.Layout().Rank();
    seq_q_local = dims[rank - 2];
    seq_k_local = dims[rank - 1];
  }

  int64_t seq_q_global = 0;  // query sequence length, global mask
  int64_t seq_k_global = 0;  // key sequence length, global mask
  if (mask_global_buf) {
    LITERT_ASSIGN_OR_RETURN(auto type, mask_global_buf->TensorType());
    auto dims = type.Layout().Dimensions();
    int rank = type.Layout().Rank();
    seq_q_global = dims[rank - 2];
    seq_k_global = dims[rank - 1];
  }

  // Both masks describe the same set of queries, so a single query length
  // governs the fill. seq_q_local / seq_q_global are only assigned when the
  // corresponding buffer is bound, so take whichever one is present: reading
  // seq_q_local unconditionally yields 0 whenever a model binds only the
  // global mask, which would bound every fill loop below at zero iterations
  // and leave the buffer holding whatever it held before.
  if (mask_local_buf && mask_global_buf) {
    RET_CHECK(seq_q_local == seq_q_global)
        << "Local and global masks disagree on the query length ("
        << seq_q_local << " vs " << seq_q_global << ").";
  }
  const int64_t seq_q = mask_local_buf ? seq_q_local : seq_q_global;

  // Detect if local and global masks use different KV cache sizes.
  // Prefer explicit uses_ringbuffer flag if set, otherwise fallback to tensor
  // shapes.
  bool is_interleaved_swa = uses_ringbuffer;
  if (!is_interleaved_swa && mask_local_buf && mask_global_buf &&
      seq_k_local != seq_k_global) {
    is_interleaved_swa = true;
  }

  ::litert::TensorBuffer* reference_buf =
      mask_local_buf ? mask_local_buf : mask_global_buf;
  LITERT_ASSIGN_OR_RETURN(auto mask_type, reference_buf->TensorType());

  void* local_ptr = nullptr;
  void* global_ptr = nullptr;

  std::optional<::litert::TensorBufferScopedLock> mask_local_lock;
  std::optional<::litert::TensorBufferScopedLock> mask_global_lock;

  if (mask_local_buf) {
    LITERT_ASSIGN_OR_RETURN(
        auto lock,
        ::litert::TensorBufferScopedLock::Create(
            *mask_local_buf, ::litert::TensorBuffer::LockMode::kWrite));
    mask_local_lock.emplace(std::move(lock.first));
    local_ptr = lock.second;
  }

  if (mask_global_buf) {
    LITERT_ASSIGN_OR_RETURN(
        auto lock,
        ::litert::TensorBufferScopedLock::Create(
            *mask_global_buf, ::litert::TensorBuffer::LockMode::kWrite));
    mask_global_lock.emplace(std::move(lock.first));
    global_ptr = lock.second;
  }

  int64_t valid_mask_size = 0;
  std::optional<::litert::TensorBufferScopedLock> valid_mask_lock;
  const bool* valid_mask = nullptr;
  auto it = in_buffers.find(kValidMask);
  if (it != in_buffers.end()) {
    auto& buf = it->second;
    LITERT_ASSIGN_OR_RETURN(auto valid_mask_type, buf.TensorType());
    LITERT_ASSIGN_OR_RETURN(auto num_elements,
                            valid_mask_type.Layout().NumElements());
    valid_mask_size = num_elements;
    if (valid_mask_type.ElementType() != ::litert::ElementType::Bool) {
      return absl::InvalidArgumentError("valid_mask must be Bool type");
    }
    LITERT_ASSIGN_OR_RETURN(auto lock,
                            ::litert::TensorBufferScopedLock::Create(
                                buf, ::litert::TensorBuffer::LockMode::kRead));
    valid_mask = static_cast<const bool*>(lock.second);
    valid_mask_lock.emplace(std::move(lock.first));
  }

  if (is_interleaved_swa) {
    return UpdateInterleavedSWAMasks(
        local_ptr, global_ptr, mask_type.ElementType(), seq_q, seq_k_local,
        seq_k_global, time_step, input_tokens, input_tokens_size, valid_mask,
        valid_mask_size, sliding_window_size, local_capacity, global_capacity,
        global_mask_type, local_mask_type, token_ids, is_drafter);
  }

  // Models without a ring buffer, where all layers share one KV cache size:
  // this path only fills causal masks.
  if ((global_mask_type != proto::ATTENTION_MASK_TYPE_CAUSAL ||
       local_mask_type != proto::ATTENTION_MASK_TYPE_CAUSAL) &&
      seq_q > 1) {
    ABSL_LOG_FIRST_N(WARNING, 1)
        << "Non-causal attention mask types are only supported for models with "
           "interleaved sliding window attention; filling causal masks.";
  }

  // If we made it here, all layers use the same KV cache size.
  int64_t seq_k = seq_k_global ? seq_k_global : seq_k_local;

  // Dispatch by Dtype
  if (mask_type.ElementType() == ::litert::ElementType::Int8) {
    FillMasksInternal<int8_t>(static_cast<int8_t*>(local_ptr),
                              static_cast<int8_t*>(global_ptr), seq_q, seq_k,
                              time_step, input_tokens, input_tokens_size,
                              valid_mask, valid_mask_size,
                              /*valid_val=*/127, /*masked_val=*/-128,
                              sliding_window_size, global_capacity, is_drafter);
  } else if (mask_type.ElementType() == ::litert::ElementType::Int16) {
    FillMasksInternal<int16_t>(
        static_cast<int16_t*>(local_ptr), static_cast<int16_t*>(global_ptr),
        seq_q, seq_k, time_step, input_tokens, input_tokens_size, valid_mask,
        valid_mask_size, /*valid_val=*/0, /*masked_val=*/-32767,
        sliding_window_size, global_capacity, is_drafter);
  } else if (mask_type.ElementType() == ::litert::ElementType::Float32) {
    FillMasksInternal<float>(static_cast<float*>(local_ptr),
                             static_cast<float*>(global_ptr), seq_q, seq_k,
                             time_step, input_tokens, input_tokens_size,
                             valid_mask, valid_mask_size,
                             /*valid_val=*/0.0f, /*masked_val=*/-1e9f,
                             sliding_window_size, global_capacity, is_drafter);
  } else if (mask_type.ElementType() == ::litert::ElementType::Float16) {
    // Opaque uint16_t representation of IEEE 754 Float16.
    // valid_val is 0.0f (0x0000) and masked_val is -infinity (0xFC00).
    FillMasksInternal<uint16_t>(
        static_cast<uint16_t*>(local_ptr), static_cast<uint16_t*>(global_ptr),
        seq_q, seq_k, time_step, input_tokens, input_tokens_size, valid_mask,
        valid_mask_size, /*valid_val=*/0x0000, /*masked_val=*/0xFC00,
        sliding_window_size, global_capacity, is_drafter);
  } else if (mask_type.ElementType() == ::litert::ElementType::BFloat16) {
    // Opaque uint16_t representation of Brain Float16.
    // valid_val is 0.0f (0x0000) and masked_val is -infinity (0xFF80).
    FillMasksInternal<uint16_t>(
        static_cast<uint16_t*>(local_ptr), static_cast<uint16_t*>(global_ptr),
        seq_q, seq_k, time_step, input_tokens, input_tokens_size, valid_mask,
        valid_mask_size, /*valid_val=*/0x0000, /*masked_val=*/0xFF80,
        sliding_window_size, global_capacity, is_drafter);
  } else {
    return absl::InvalidArgumentError("Unsupported mask element type");
  }

  return absl::OkStatus();
}

}  // namespace

absl::Status HWMaskUpdate(
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& in_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& out_buffers,
    int64_t sliding_window_size, bool uses_ringbuffer, int64_t global_capacity,
    int64_t local_capacity, proto::AttentionMaskType global_mask_type,
    proto::AttentionMaskType local_mask_type, absl::Span<const int> token_ids) {
  return HWMaskUpdateInternal(in_buffers, out_buffers, sliding_window_size,
                              uses_ringbuffer, global_capacity, local_capacity,
                              global_mask_type, local_mask_type, token_ids,
                              /*is_drafter=*/false);
}

absl::Status HWMaskUpdate(
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& in_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& out_buffers,
    const NpuGraphLayout& layout, absl::Span<const int> token_ids) {
  int64_t local_capacity =
      layout.local_cache_length.value_or(layout.global_cache_length);
  return HWMaskUpdate(in_buffers, out_buffers, layout.sliding_window_size,
                      layout.uses_ringbuffer, layout.global_cache_length,
                      local_capacity, layout.global_mask_type,
                      layout.local_mask_type, token_ids);
}

absl::Status HWMaskUpdateForDrafter(
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& in_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& out_buffers,
    const NpuGraphLayout& layout) {
  const int64_t local_capacity =
      layout.local_cache_length.value_or(layout.global_cache_length);
  return HWMaskUpdateInternal(
      in_buffers, out_buffers, layout.sliding_window_size,
      layout.uses_ringbuffer, layout.global_cache_length, local_capacity,
      layout.global_mask_type, layout.local_mask_type, /*token_ids=*/{},
      /*is_drafter=*/true);
}

absl::StatusOr<NpuMask> NpuMask::CreateForTest(
    MaskUpdateMethod method, const ::litert::CompiledModel* compiled_model,
    InferenceContext mask_context, const NpuGraphLayout* layout) {
  RET_CHECK(layout != nullptr) << "layout must not be null for NpuMask";
  if (method == MaskUpdateMethod::kModel && compiled_model == nullptr) {
    return absl::InvalidArgumentError(
        "Compiled model must be provided when MaskUpdateMethod is kModel.");
  }
  return NpuMask(method, compiled_model, std::move(mask_context), layout);
}

absl::StatusOr<NpuMask> NpuMask::Create(
    MaskUpdateMethod method, ::litert::Environment& env,
    const ::litert::CompiledModel* npu_auxiliary_compiled_model,
    const AuxSignatureMetadataMap& aux_signature_metadata,
    absl::string_view prefill_signature, absl::string_view decode_signature,
    absl::string_view verify_signature,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        text_decoder_prefill_input_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        text_decoder_decode_input_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        text_decoder_verify_input_buffers,
    const NpuGraphLayout* layout) {
  RET_CHECK(layout != nullptr) << "layout must not be null for NpuMask";
  RET_CHECK(npu_auxiliary_compiled_model != nullptr)
      << "Auxiliary compiled model cannot be null for NpuMask";
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      prefill_input_buffers, prefill_output_buffers, decode_input_buffers,
      decode_output_buffers, verify_input_buffers, verify_output_buffers;

  auto setup_mask_stage =
      [&](absl::string_view signature,
          const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
              decoder_inputs,
          absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
              in_buffers,
          absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
              out_buffers) -> absl::Status {
    // Insert with insert_or_assign: operator[] default-constructs
    // TensorBuffer(), which creates LiteRT's default Environment.
    if (method == MaskUpdateMethod::kWH) {
      auto sig_it = aux_signature_metadata.find(signature);
      if (sig_it == aux_signature_metadata.end()) {
        return absl::NotFoundError(absl::StrCat(
            "Auxiliary mask signature not found in metadata: ", signature));
      }
      const AuxSignatureMetadata& sig_meta = sig_it->second;

      LITERT_ASSIGN_OR_RETURN(
          auto time_step_buf,
          CreateAuxHostInputBuffer(env, sig_meta,
                                   MaskSignatures::kMaskInputTimeStep));
      time_step_buf.Clear();
      in_buffers.insert_or_assign(MaskSignatures::kMaskInputTimeStep,
                                  std::move(time_step_buf));

      LITERT_ASSIGN_OR_RETURN(
          auto tokens_buf,
          CreateAuxHostInputBuffer(env, sig_meta,
                                   MaskSignatures::kMaskInputTokens));
      tokens_buf.Clear();
      in_buffers.insert_or_assign(MaskSignatures::kMaskInputTokens,
                                  std::move(tokens_buf));

      if (sig_meta.input_types.contains(MaskSignatures::kMaskInputValidMask)) {
        LITERT_ASSIGN_OR_RETURN(
            auto valid_mask_buf,
            CreateAuxHostInputBuffer(env, sig_meta,
                                     MaskSignatures::kMaskInputValidMask));
        valid_mask_buf.Clear();
        in_buffers.insert_or_assign(MaskSignatures::kMaskInputValidMask,
                                    std::move(valid_mask_buf));
      }

      // Under kWH, CompiledModel::Run is never called, so context-length dummy
      // inputs and mask outputs not consumed by the text decoder do not need
      // scratch allocations. When a decoder binds only a single mask,
      // HWMaskUpdateInternal relies on layout.uses_ringbuffer (resolved from
      // the decoder's KV cache buffers / ExecutorMetadata) to detect
      // interleaved SWA.
      for (const auto& name : sig_meta.output_names) {
        if (auto it = decoder_inputs.find(name); it != decoder_inputs.end()) {
          LITERT_ASSIGN_OR_RETURN(auto dup, it->second.Duplicate());
          // Use `it->first` (backed by text decoder signature metadata) rather
          // than `name` (backed by the transient snapshot) so `out_buffers`
          // never holds a dangling string_view key.
          out_buffers.insert_or_assign(it->first, std::move(dup));
        }
      }
      return absl::OkStatus();
    }

    LITERT_ASSIGN_OR_RETURN(auto time_step_buf,
                            npu_auxiliary_compiled_model->CreateInputBuffer(
                                signature, MaskSignatures::kMaskInputTimeStep));
    time_step_buf.Clear();
    in_buffers.insert_or_assign(MaskSignatures::kMaskInputTimeStep,
                                std::move(time_step_buf));

    LITERT_ASSIGN_OR_RETURN(auto tokens_buf,
                            npu_auxiliary_compiled_model->CreateInputBuffer(
                                signature, MaskSignatures::kMaskInputTokens));
    tokens_buf.Clear();
    in_buffers.insert_or_assign(MaskSignatures::kMaskInputTokens,
                                std::move(tokens_buf));

    LITERT_ASSIGN_OR_RETURN(
        auto input_names,
        npu_auxiliary_compiled_model->GetSignatureInputNames(signature));
    if (absl::c_find(input_names, MaskSignatures::kMaskInputValidMask) !=
        input_names.end()) {
      LITERT_ASSIGN_OR_RETURN(
          auto valid_mask_buf,
          npu_auxiliary_compiled_model->CreateInputBuffer(
              signature, MaskSignatures::kMaskInputValidMask));
      valid_mask_buf.Clear();
      in_buffers.insert_or_assign(MaskSignatures::kMaskInputValidMask,
                                  std::move(valid_mask_buf));
    }

    for (const auto& name : input_names) {
      if (name == MaskSignatures::kMaskLocalContextLength ||
          name == MaskSignatures::kMaskGlobalContextLength) {
        LITERT_ASSIGN_OR_RETURN(
            auto ctx_len_buf,
            npu_auxiliary_compiled_model->CreateInputBuffer(signature, name));
        ctx_len_buf.Clear();
        in_buffers.insert_or_assign(name, std::move(ctx_len_buf));
      }
    }

    LITERT_ASSIGN_OR_RETURN(
        auto output_names,
        npu_auxiliary_compiled_model->GetSignatureOutputNames(signature));
    for (const auto& name : output_names) {
      if (auto it = decoder_inputs.find(name); it != decoder_inputs.end()) {
        LITERT_ASSIGN_OR_RETURN(auto dup, it->second.Duplicate());
        out_buffers.insert_or_assign(it->first, std::move(dup));
      } else {
        LITERT_ASSIGN_OR_RETURN(
            auto out_buf,
            npu_auxiliary_compiled_model->CreateOutputBuffer(signature, name));
        out_buffers.insert_or_assign(name, std::move(out_buf));
      }
    }
    return absl::OkStatus();
  };

  LITERT_RETURN_IF_ERROR(
      setup_mask_stage(prefill_signature, text_decoder_prefill_input_buffers,
                       prefill_input_buffers, prefill_output_buffers));

  LITERT_RETURN_IF_ERROR(
      setup_mask_stage(decode_signature, text_decoder_decode_input_buffers,
                       decode_input_buffers, decode_output_buffers));

  const bool has_verify_signature =
      !verify_signature.empty() &&
      (method == MaskUpdateMethod::kWH
           ? aux_signature_metadata.contains(verify_signature)
           : npu_auxiliary_compiled_model->FindSignature(verify_signature)
                 .HasValue());
  if (has_verify_signature) {
    LITERT_RETURN_IF_ERROR(
        setup_mask_stage(verify_signature, text_decoder_verify_input_buffers,
                         verify_input_buffers, verify_output_buffers));
  }

  InferenceContext mask_context(
      std::move(prefill_input_buffers), std::move(prefill_output_buffers),
      std::move(decode_input_buffers), std::move(decode_output_buffers),
      std::move(verify_input_buffers), std::move(verify_output_buffers));
  return NpuMask(method, npu_auxiliary_compiled_model, std::move(mask_context),
                 layout);
}

absl::StatusOr<NpuMask> NpuMask::CreateForDrafter(
    MaskUpdateMethod method, const ::litert::CompiledModel* compiled_model,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
        mask_input_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
        mask_output_buffers,
    const NpuGraphLayout* layout) {
  RET_CHECK(layout != nullptr) << "layout must not be null for NpuMask";
  if (method == MaskUpdateMethod::kModel && compiled_model == nullptr) {
    return absl::InvalidArgumentError(
        "Compiled model must be provided when MaskUpdateMethod is kModel.");
  }
  InferenceContext ctx;
  ctx.decode_input_buffers = std::move(mask_input_buffers);
  ctx.decode_output_buffers = std::move(mask_output_buffers);
  return NpuMask(method, compiled_model, std::move(ctx), layout);
}

absl::Status NpuMask::UpdateOutputBuffers(
    const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        text_decoder_prefill_input_buffers,
    const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        text_decoder_decode_input_buffers,
    const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        text_decoder_verify_input_buffers) {
  for (const auto& [name, buf] : text_decoder_prefill_input_buffers) {
    if (mask_context_.prefill_output_buffers.contains(name)) {
      LITERT_ASSIGN_OR_RETURN(mask_context_.prefill_output_buffers[name],
                              buf.Duplicate());
    }
  }
  for (const auto& [name, buf] : text_decoder_decode_input_buffers) {
    if (mask_context_.decode_output_buffers.contains(name)) {
      LITERT_ASSIGN_OR_RETURN(mask_context_.decode_output_buffers[name],
                              buf.Duplicate());
    }
  }
  for (const auto& [name, buf] : text_decoder_verify_input_buffers) {
    if (mask_context_.verify_output_buffers.contains(name)) {
      LITERT_ASSIGN_OR_RETURN(mask_context_.verify_output_buffers[name],
                              buf.Duplicate());
    }
  }
  return absl::OkStatus();
}

absl::Status NpuMask::RecreateContextLengthInputBuffers(
    absl::string_view prefill_signature, absl::string_view decode_signature,
    absl::string_view verify_signature) {
  RET_CHECK(compiled_model_ != nullptr)
      << "Compiled model must be set to recreate mask context length inputs.";
  auto recreate =
      [&](absl::string_view signature,
          absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
              in_buffers) -> absl::Status {
    if (signature.empty() || in_buffers.empty()) {
      return absl::OkStatus();
    }
    for (absl::string_view name : {MaskSignatures::kMaskLocalContextLength,
                                   MaskSignatures::kMaskGlobalContextLength}) {
      if (!in_buffers.contains(name)) {
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(
          auto new_buffer, compiled_model_->CreateInputBuffer(signature, name));
      LITERT_ASSIGN_OR_RETURN(auto new_type, new_buffer.TensorType());
      LITERT_ASSIGN_OR_RETURN(auto old_type, in_buffers[name].TensorType());
      if (absl::c_equal(new_type.Layout().Dimensions(),
                        old_type.Layout().Dimensions())) {
        // The shape of this input does not depend on the resized dimension.
        continue;
      }
      new_buffer.Clear();
      in_buffers[name] = std::move(new_buffer);
    }
    return absl::OkStatus();
  };
  LITERT_RETURN_IF_ERROR(
      recreate(prefill_signature, mask_context_.prefill_input_buffers));
  LITERT_RETURN_IF_ERROR(
      recreate(decode_signature, mask_context_.decode_input_buffers));
  LITERT_RETURN_IF_ERROR(
      recreate(verify_signature, mask_context_.verify_input_buffers));
  return absl::OkStatus();
}

absl::Status NpuMask::RunPrefill(absl::string_view signature) const {
  if (method_ == MaskUpdateMethod::kWH) {
    RET_CHECK(layout_ != nullptr) << "layout must not be null for kWH";
    return HWMaskUpdate(
        const_cast<
            absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
            mask_context_.prefill_input_buffers),
        const_cast<
            absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
            mask_context_.prefill_output_buffers),
        *layout_, prefill_token_ids_);
  }
  RET_CHECK(compiled_model_ != nullptr)
      << "Compiled model must be provided for kModel mask update.";
  // The mask subgraph of the auxiliary model, as produced by the converter
  // today (build_full_mask() in litert_torch's split_cache/attention_mask.py),
  // only builds causal masks and receives clamped token ids, so it cannot
  // express vision-bidirectional attention. Fail instead of silently attending
  // causally over the image; use_hw_masking_for_npu computes these masks.
  if (layout_ != nullptr &&
      (layout_->local_mask_type ==
           proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL ||
       layout_->global_mask_type ==
           proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL) &&
      absl::c_linear_search(prefill_token_ids_,
                            ExecutorVisionData::kSpecialToken)) {
    return absl::FailedPreconditionError(
        "The model requests vision-bidirectional attention masks, which the "
        "auxiliary mask model does not support. Enable "
        "use_hw_masking_for_npu to compute the masks on the CPU.");
  }
  absl::string_view sig = signature.empty() ? kPrefillMaskBase : signature;
  auto res = compiled_model_->Run(
      sig,
      const_cast<
          absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
          mask_context_.prefill_input_buffers),
      const_cast<
          absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
          mask_context_.prefill_output_buffers));
  RET_CHECK(res) << "Failed to run prefill mask model: "
                 << res.Error().Message();
  return absl::OkStatus();
}

absl::Status NpuMask::RunDecode(absl::string_view signature) const {
  if (method_ == MaskUpdateMethod::kWH) {
    RET_CHECK(layout_ != nullptr) << "layout must not be null for kWH";
    return HWMaskUpdate(
        const_cast<
            absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
            mask_context_.decode_input_buffers),
        const_cast<
            absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
            mask_context_.decode_output_buffers),
        *layout_);
  }
  RET_CHECK(compiled_model_ != nullptr)
      << "Compiled model must be provided for kModel mask update.";
  absl::string_view sig =
      signature.empty() ? MaskSignatures::kDecodeMask : signature;
  auto res = compiled_model_->Run(
      sig,
      const_cast<
          absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
          mask_context_.decode_input_buffers),
      const_cast<
          absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
          mask_context_.decode_output_buffers));
  RET_CHECK(res) << "Failed to run decode mask model: "
                 << res.Error().Message();
  return absl::OkStatus();
}

absl::Status NpuMask::RunVerify(absl::string_view signature) const {
  if (method_ == MaskUpdateMethod::kWH) {
    RET_CHECK(layout_ != nullptr) << "layout must not be null for kWH";
    return HWMaskUpdate(
        const_cast<
            absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
            mask_context_.verify_input_buffers),
        const_cast<
            absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
            mask_context_.verify_output_buffers),
        *layout_);
  }
  RET_CHECK(compiled_model_ != nullptr)
      << "Compiled model must be provided for kModel mask update.";
  absl::string_view sig =
      signature.empty() ? MaskSignatures::kVerifyMask : signature;
  auto res = compiled_model_->Run(
      sig,
      const_cast<
          absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
          mask_context_.verify_input_buffers),
      const_cast<
          absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
          mask_context_.verify_output_buffers));
  RET_CHECK(res) << "Failed to run verify mask model: "
                 << res.Error().Message();
  return absl::OkStatus();
}

absl::Status NpuMask::RunDrafter(absl::string_view signature) const {
  if (method_ == MaskUpdateMethod::kWH) {
    RET_CHECK(layout_ != nullptr) << "layout must not be null for kWH";
    return HWMaskUpdateForDrafter(
        const_cast<
            absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
            mask_context_.decode_input_buffers),
        const_cast<
            absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
            mask_context_.decode_output_buffers),
        *layout_);
  }
  RET_CHECK(compiled_model_ != nullptr)
      << "Compiled model must be provided for kModel mask update.";
  absl::string_view sig =
      signature.empty() ? MaskSignatures::kMtpMask : signature;
  auto res = compiled_model_->Run(
      sig,
      const_cast<
          absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
          mask_context_.decode_input_buffers),
      const_cast<
          absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&>(
          mask_context_.decode_output_buffers));
  RET_CHECK(res) << "Failed to run drafter mask model: "
                 << res.Error().Message();
  return absl::OkStatus();
}

absl::Status NpuMask::SetDecodeInput(int32_t step, int32_t token_id) {
  last_prefill_token_was_vision_ = false;
  LITERT_RETURN_IF_ERROR(SetFirstElement(
      mask_context_.decode_input_buffers[MaskSignatures::kMaskInputTimeStep],
      step));
  if (mask_context_.decode_input_buffers.contains(
          MaskSignatures::kMaskInputTokens)) {
    LITERT_RETURN_IF_ERROR(SetFirstElement(
        mask_context_.decode_input_buffers[MaskSignatures::kMaskInputTokens],
        token_id));
  }
  if (mask_context_.decode_input_buffers.contains(
          MaskSignatures::kMaskInputValidMask)) {
    auto& buf =
        mask_context_.decode_input_buffers[MaskSignatures::kMaskInputValidMask];
    LITERT_ASSIGN_OR_RETURN(auto lock,
                            ::litert::TensorBufferScopedLock::Create(
                                buf, ::litert::TensorBuffer::LockMode::kWrite));
    static_cast<bool*>(lock.second)[0] = true;
  }
  return absl::OkStatus();
}

absl::Status NpuMask::SetVerifyInput(int32_t start_step,
                                     absl::Span<const int> verify_ids) {
  LITERT_RETURN_IF_ERROR(SetFirstElement(
      mask_context_.verify_input_buffers[MaskSignatures::kMaskInputTimeStep],
      start_step));
  if (mask_context_.verify_input_buffers.contains(
          MaskSignatures::kMaskInputTokens)) {
    LITERT_ASSIGN_OR_RETURN(
        auto mask_tokens_lock,
        ::litert::TensorBufferScopedLock::Create(
            mask_context_
                .verify_input_buffers[MaskSignatures::kMaskInputTokens],
            ::litert::TensorBuffer::LockMode::kWrite));
    auto* mask_tokens_ptr = static_cast<int32_t*>(mask_tokens_lock.second);
    for (size_t i = 0; i < verify_ids.size(); ++i) {
      mask_tokens_ptr[i] = verify_ids[i];
    }
  }
  return absl::OkStatus();
}

absl::Status NpuMask::SetPrefillInput(int32_t start_step,
                                      absl::Span<const int> token_ids) {
  // Keep the unclamped ids for vision-bidirectional masking, and warn when an
  // image continues from the previous chunk: its earlier tokens were already
  // processed with only the part of the image that was in their chunk.
  prefill_token_ids_.assign(token_ids.begin(), token_ids.end());
  if (!token_ids.empty()) {
    if (last_prefill_token_was_vision_ && IsVisionToken(token_ids, 0)) {
      ABSL_LOG(WARNING)
          << "Vision tokens are split across prefill chunks (chunk starting at "
             "step "
          << start_step
          << "); vision-bidirectional attention only applies within a chunk.";
    }
    last_prefill_token_was_vision_ =
        IsVisionToken(token_ids, static_cast<int64_t>(token_ids.size()) - 1);
  }

  LITERT_RETURN_IF_ERROR(SetFirstElement(
      mask_context_.prefill_input_buffers[MaskSignatures::kMaskInputTimeStep],
      start_step));

  if (mask_context_.prefill_input_buffers.contains(
          MaskSignatures::kMaskInputTokens)) {
    auto& buf =
        mask_context_.prefill_input_buffers[MaskSignatures::kMaskInputTokens];
    LITERT_ASSIGN_OR_RETURN(auto lock,
                            ::litert::TensorBufferScopedLock::Create(
                                buf, ::litert::TensorBuffer::LockMode::kWrite));
    LITERT_ASSIGN_OR_RETURN(auto type, buf.TensorType());
    LITERT_ASSIGN_OR_RETURN(auto num_elements, type.Layout().NumElements());
    auto* ptr = static_cast<int32_t*>(lock.second);
    for (size_t i = 0; i < num_elements; ++i) {
      if (i < token_ids.size()) {
        ptr[i] = token_ids[i] < 0 ? 0 : token_ids[i];
      } else {
        ptr[i] = 0;
      }
    }
  }

  if (mask_context_.prefill_input_buffers.contains(
          MaskSignatures::kMaskInputValidMask)) {
    auto& buf = mask_context_
                    .prefill_input_buffers[MaskSignatures::kMaskInputValidMask];
    LITERT_ASSIGN_OR_RETURN(auto lock,
                            ::litert::TensorBufferScopedLock::Create(
                                buf, ::litert::TensorBuffer::LockMode::kWrite));
    LITERT_ASSIGN_OR_RETURN(auto type, buf.TensorType());
    LITERT_ASSIGN_OR_RETURN(auto num_elements, type.Layout().NumElements());
    auto* ptr = static_cast<bool*>(lock.second);
    for (size_t i = 0; i < num_elements; ++i) {
      ptr[i] = (i < token_ids.size());
    }
  }

  return absl::OkStatus();
}

}  // namespace litert::lm
