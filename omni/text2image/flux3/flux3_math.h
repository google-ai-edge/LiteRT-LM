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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_MATH_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_MATH_H_

#include <utility>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::omni::text2image {

// Computes the constant-shift FlowMatch-Euler sigma schedule of length
// `steps + 1` (ending with `0.0f`):
//   lin[i] = linspace(1.0, 1.0 / steps, steps)[i]
//   sigma[i] = flow_shift * lin[i] / (1.0 + (flow_shift - 1.0) * lin[i])
//   sigma[steps] = 0.0f
absl::StatusOr<std::vector<float>> ComputeFlux3FlowMatchSigmas(
    int steps, float flow_shift);

// Computes the natural padded attention window
// `min(ceil(real_len / pad_multiple) * pad_multiple, text_window)` (or `0`
// when `real_len == 0`).
absl::StatusOr<int> ComputeFlux3NaturalWindow(int real_len, int pad_multiple,
                                              int text_window);

// Computes 1D half-split Qwen3-VL rotary positional embeddings `(cos, sin)` of
// shape `[1, seq_len, head_dim]` where `emb = concat(freqs, freqs, dim=-1)`.
// Real token positions `< real_len` use position index `i`, while padded
// positions `>= real_len` use `pad_position_id`.
absl::StatusOr<std::pair<std::vector<float>, std::vector<float>>>
BuildQwen3VlRotaryPosEmbed(int seq_len, int real_len, int head_dim, float theta,
                           int pad_position_id);

// Interleaves `N >= 1` text encoder tap tensors (each of shape
// `[1, seq_len, hidden_dim]`) per token in tap order into
// `[1, seq_len, N * hidden_dim]`.
absl::StatusOr<std::vector<float>> InterleaveEncoderTaps(
    absl::Span<const absl::Span<const float>> taps, int seq_len,
    int hidden_dim);

// Builds scaled 4D image token position IDs of shape `[grid_h * grid_w, 4]`
// where row `(h, w)` is `[0.0f, image_rope_scale * h, image_rope_scale * w,
// 0.0f]`.
absl::StatusOr<std::vector<float>> BuildScaledImagePositionIds(
    int grid_h, int grid_w, float image_rope_scale);

// Builds the static-window additive text key mask `[1, 1, 1, text_window]`
// with `0.0f` inside `[0, natural_window)` and `neg_inf` on
// `[natural_window, text_window)`.
absl::StatusOr<std::vector<float>> BuildFlux3StaticWindowTextMask(
    int text_window, int natural_window, float neg_inf = -1e4f);

// Builds the static-window additive joint key mask
// `[1, 1, 1, text_window + image_tokens]` consisting of the text mask followed
// by `image_tokens` unmasked (`0.0f`) entries.
absl::StatusOr<std::vector<float>> BuildFlux3StaticWindowJointMask(
    int text_window, int natural_window, int image_tokens,
    float neg_inf = -1e4f);

}  // namespace litert::omni::text2image

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_MATH_H_
