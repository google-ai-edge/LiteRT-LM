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

#include "runtime/executor/nvidia/stateful_mtp/ring_attention_mask.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::lm::nvidia {

absl::Status FillRingAttentionMask(absl::Span<const int> slot_pos,
                                   absl::Span<const int> query_pos,
                                   int num_valid_rows, int fallback_slot,
                                   float masked_value, absl::Span<float> mask) {
  if (slot_pos.empty() || query_pos.empty()) {
    return absl::InvalidArgumentError(
        "Ring attention mask requires non-empty slot_pos and query_pos.");
  }
  const size_t ring = slot_pos.size();
  const size_t rows = query_pos.size();
  if (num_valid_rows < 0 || static_cast<size_t>(num_valid_rows) > rows) {
    return absl::InvalidArgumentError(absl::StrCat(
        "num_valid_rows ", num_valid_rows, " is outside [0, ", rows, "]."));
  }
  if (ring > std::numeric_limits<size_t>::max() / rows ||
      mask.size() != rows * ring) {
    return absl::InvalidArgumentError(
        absl::StrCat("Expected mask of ", rows, " x ", ring, " elements, got ",
                     mask.size(), "."));
  }

  std::fill(mask.begin(), mask.end(), masked_value);
  const int64_t ring_i64 = static_cast<int64_t>(ring);
  for (size_t r = 0; r < rows; ++r) {
    float* row = mask.data() + r * ring;
    if (static_cast<int>(r) >= num_valid_rows) {
      if (fallback_slot >= 0 && static_cast<size_t>(fallback_slot) < ring) {
        row[static_cast<size_t>(fallback_slot)] = 0.0f;
      }
      continue;
    }
    const int64_t q = static_cast<int64_t>(query_pos[r]);
    for (size_t s = 0; s < ring; ++s) {
      const int64_t p = static_cast<int64_t>(slot_pos[s]);
      if (p >= 0 && p <= q && p > q - ring_i64) {
        row[s] = 0.0f;
      }
    }
  }
  return absl::OkStatus();
}

}  // namespace litert::lm::nvidia
