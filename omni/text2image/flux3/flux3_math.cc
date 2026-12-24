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

#include "omni/text2image/flux3/flux3_math.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::omni::text2image {

absl::StatusOr<std::vector<float>> ComputeFlux3FlowMatchSigmas(
    const int steps, const float flow_shift) {
  if (steps <= 0) {
    return absl::InvalidArgumentError("steps must be positive.");
  }
  if (!std::isfinite(flow_shift) || flow_shift <= 0.0f) {
    return absl::InvalidArgumentError("flow_shift must be positive finite.");
  }
  const double shift = static_cast<double>(flow_shift);
  const int denom_steps = std::max(steps - 1, 1);
  std::vector<float> sigmas(static_cast<size_t>(steps) + 1, 0.0f);
  for (int i = 0; i < steps; ++i) {
    const double lin =
        1.0 - static_cast<double>(i) * (1.0 - 1.0 / steps) / denom_steps;
    const double shifted = shift * lin / (1.0 + (shift - 1.0) * lin);
    sigmas[static_cast<size_t>(i)] = static_cast<float>(shifted);
  }
  sigmas[static_cast<size_t>(steps)] = 0.0f;
  return sigmas;
}

absl::StatusOr<int> ComputeFlux3NaturalWindow(const int real_len,
                                              const int pad_multiple,
                                              const int text_window) {
  if (real_len < 0) {
    return absl::InvalidArgumentError("real_len must be non-negative.");
  }
  if (pad_multiple <= 0) {
    return absl::InvalidArgumentError("pad_multiple must be positive.");
  }
  if (text_window <= 0) {
    return absl::InvalidArgumentError("text_window must be positive.");
  }
  if (real_len == 0) {
    return 0;
  }
  const int64_t real64 = real_len;
  const int64_t mult64 = pad_multiple;
  const int64_t rounded = ((real64 + mult64 - 1) / mult64) * mult64;
  return static_cast<int>(std::min<int64_t>(rounded, text_window));
}

absl::StatusOr<std::pair<std::vector<float>, std::vector<float>>>
BuildQwen3VlRotaryPosEmbed(const int seq_len, const int real_len,
                           const int head_dim, const float theta,
                           const int pad_position_id) {
  if (seq_len <= 0) {
    return absl::InvalidArgumentError("seq_len must be positive.");
  }
  if (real_len < 0 || real_len > seq_len) {
    return absl::InvalidArgumentError(
        absl::StrCat("real_len (", real_len, ") must be in [0, seq_len=",
                     seq_len, "]."));
  }
  if (head_dim <= 0 || head_dim % 2 != 0) {
    return absl::InvalidArgumentError(
        "head_dim must be a positive even integer.");
  }
  if (!std::isfinite(theta) || theta <= 0.0f) {
    return absl::InvalidArgumentError("theta must be positive finite.");
  }
  const int half_dim = head_dim / 2;
  std::vector<double> inv_freq(static_cast<size_t>(half_dim));
  for (int i = 0; i < half_dim; ++i) {
    inv_freq[static_cast<size_t>(i)] =
        1.0 / std::pow(static_cast<double>(theta),
                       static_cast<double>(2 * i) / head_dim);
  }
  const size_t total = static_cast<size_t>(seq_len) * head_dim;
  std::vector<float> cos_out(total);
  std::vector<float> sin_out(total);
  for (int pos = 0; pos < seq_len; ++pos) {
    const double pos_id =
        static_cast<double>(pos < real_len ? pos : pad_position_id);
    float* cos_row = cos_out.data() + static_cast<size_t>(pos) * head_dim;
    float* sin_row = sin_out.data() + static_cast<size_t>(pos) * head_dim;
    for (int i = 0; i < half_dim; ++i) {
      const double angle = pos_id * inv_freq[static_cast<size_t>(i)];
      const float c = static_cast<float>(std::cos(angle));
      const float s = static_cast<float>(std::sin(angle));
      cos_row[i] = c;
      cos_row[half_dim + i] = c;
      sin_row[i] = s;
      sin_row[half_dim + i] = s;
    }
  }
  return std::make_pair(std::move(cos_out), std::move(sin_out));
}

absl::StatusOr<std::vector<float>> InterleaveEncoderTaps(
    const absl::Span<const absl::Span<const float>> taps, const int seq_len,
    const int hidden_dim) {
  if (taps.empty()) {
    return absl::InvalidArgumentError("taps must be non-empty.");
  }
  if (seq_len <= 0 || hidden_dim <= 0) {
    return absl::InvalidArgumentError(
        "seq_len and hidden_dim must be positive.");
  }
  const size_t expected = static_cast<size_t>(seq_len) * hidden_dim;
  for (size_t t = 0; t < taps.size(); ++t) {
    if (taps[t].size() != expected) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Encoder tap ", t, " size (", taps[t].size(),
          ") does not match seq_len * hidden_dim (", expected, ")."));
    }
  }
  const size_t num_taps = taps.size();
  const size_t out_row_elems = num_taps * static_cast<size_t>(hidden_dim);
  const size_t tap_row_bytes = static_cast<size_t>(hidden_dim) * sizeof(float);
  std::vector<float> out(expected * num_taps);
  for (int s = 0; s < seq_len; ++s) {
    float* dst_row = out.data() + static_cast<size_t>(s) * out_row_elems;
    const size_t src_off = static_cast<size_t>(s) * hidden_dim;
    for (size_t t = 0; t < num_taps; ++t) {
      std::memcpy(dst_row + t * static_cast<size_t>(hidden_dim),
                  taps[t].data() + src_off, tap_row_bytes);
    }
  }
  return out;
}

absl::StatusOr<std::vector<float>> BuildScaledImagePositionIds(
    const int grid_h, const int grid_w, const float image_rope_scale) {
  if (grid_h <= 0 || grid_w <= 0) {
    return absl::InvalidArgumentError("grid_h and grid_w must be positive.");
  }
  if (!std::isfinite(image_rope_scale)) {
    return absl::InvalidArgumentError("image_rope_scale must be finite.");
  }
  std::vector<float> ids(static_cast<size_t>(grid_h) * grid_w * 4, 0.0f);
  size_t offset = 0;
  for (int h = 0; h < grid_h; ++h) {
    for (int w = 0; w < grid_w; ++w) {
      ids[offset + 0] = 0.0f;
      ids[offset + 1] = image_rope_scale * static_cast<float>(h);
      ids[offset + 2] = image_rope_scale * static_cast<float>(w);
      ids[offset + 3] = 0.0f;
      offset += 4;
    }
  }
  return ids;
}

absl::StatusOr<std::vector<float>> BuildFlux3StaticWindowTextMask(
    const int text_window, const int natural_window, const float neg_inf) {
  if (text_window <= 0) {
    return absl::InvalidArgumentError("text_window must be positive.");
  }
  if (natural_window < 0 || natural_window > text_window) {
    return absl::InvalidArgumentError(
        absl::StrCat("natural_window (", natural_window,
                     ") must be in [0, text_window=", text_window, "]."));
  }
  if (!std::isfinite(neg_inf)) {
    return absl::InvalidArgumentError("neg_inf must be finite.");
  }
  std::vector<float> mask(static_cast<size_t>(text_window), neg_inf);
  std::fill(mask.begin(), mask.begin() + natural_window, 0.0f);
  return mask;
}

absl::StatusOr<std::vector<float>> BuildFlux3StaticWindowJointMask(
    const int text_window, const int natural_window, const int image_tokens,
    const float neg_inf) {
  if (image_tokens <= 0) {
    return absl::InvalidArgumentError("image_tokens must be positive.");
  }
  ABSL_ASSIGN_OR_RETURN(
      std::vector<float> mask,
      BuildFlux3StaticWindowTextMask(text_window, natural_window, neg_inf));
  mask.resize(static_cast<size_t>(text_window) + image_tokens, 0.0f);
  return mask;
}

}  // namespace litert::omni::text2image
