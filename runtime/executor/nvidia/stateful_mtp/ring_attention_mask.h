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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_RING_ATTENTION_MASK_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_RING_ATTENTION_MASK_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::lm::nvidia {

// Large enough to zero out softmax weights while staying finite in FP16
// activations (matches core attention mask floor).
inline constexpr float kRingAttentionMaskedValue = -45824.0f;

// Fills the row-major additive attention mask `[query_pos.size(),
// slot_pos.size()]` for one stateful MTP drafter call.
//
// `slot_pos[s]` is the target position held by ring slot `s` after this call's
// writes (`-1` for empty). Each valid row `r < num_valid_rows` with query
// position `q = query_pos[r]` attends slot `s` (`0.0f`) iff `slot_pos[s] >= 0`
// and `q - ring < slot_pos[s] <= q`, and masks every other slot with
// `masked_value`.
//
// Padding rows (`r >= num_valid_rows`) attend only `fallback_slot` when it is
// in `[0, slot_pos.size())`, so no row is fully masked.
//
// Returns InvalidArgument if `slot_pos` or `query_pos` is empty,
// `num_valid_rows` is outside `[0, query_pos.size()]`, or `mask.size()` does
// not equal `query_pos.size() * slot_pos.size()`.
absl::Status FillRingAttentionMask(absl::Span<const int> slot_pos,
                                   absl::Span<const int> query_pos,
                                   int num_valid_rows, int fallback_slot,
                                   float masked_value, absl::Span<float> mask);

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_RING_ATTENTION_MASK_H_
