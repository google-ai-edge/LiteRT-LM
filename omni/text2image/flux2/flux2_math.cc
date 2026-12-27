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

#include "omni/text2image/flux2/flux2_math.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::omni::text2image {
namespace {

constexpr int kPackedChannels = 128;
constexpr int kVaeLatentChannels = 32;
constexpr int kPatchSize = 2;
constexpr size_t kMaxFlux2FloatElements =
    static_cast<size_t>(std::numeric_limits<int>::max()) / sizeof(float);

absl::StatusOr<size_t> ValidateUnpatchifyInputs(
    absl::Span<const float> packed_latents, int grid_h, int grid_w,
    absl::Span<const float> bn_scale, absl::Span<const float> bn_shift) {
  if (grid_h <= 0 || grid_w <= 0) {
    return absl::InvalidArgumentError("grid_h and grid_w must be positive.");
  }
  if (grid_h > std::numeric_limits<int>::max() / kPatchSize ||
      grid_w > std::numeric_limits<int>::max() / kPatchSize) {
    return absl::InvalidArgumentError(
        absl::StrCat("grid_h (", grid_h, ") and grid_w (", grid_w,
                     ") exceed maximum patchable dimension (",
                     std::numeric_limits<int>::max() / kPatchSize, ")."));
  }
  if (bn_scale.size() != kPackedChannels ||
      bn_shift.size() != kPackedChannels) {
    return absl::InvalidArgumentError(
        "bn_scale and bn_shift must have 128 elements.");
  }
  constexpr size_t kMaxGridTokens = kMaxFlux2FloatElements / kPackedChannels;
  if (static_cast<size_t>(grid_h) > kMaxGridTokens ||
      static_cast<size_t>(grid_w) >
          kMaxGridTokens / static_cast<size_t>(grid_h)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Unpatchify dimensions (", grid_h, "x", grid_w, "x", kPackedChannels,
        ") exceed maximum float buffer elements (", kMaxFlux2FloatElements,
        ")."));
  }
  const size_t expected_size =
      static_cast<size_t>(grid_h) * grid_w * kPackedChannels;
  if (packed_latents.size() != expected_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("packed_latents size (", packed_latents.size(),
                     ") does not match expected size (", expected_size, ")."));
  }
  return expected_size;
}

absl::StatusOr<size_t> ValidateFp16EmbeddingLookupInputs(
    absl::Span<const int32_t> token_ids, absl::string_view fp16_table_bytes,
    int hidden_dim) {
  if (hidden_dim <= 0) {
    return absl::InvalidArgumentError("hidden_dim must be positive.");
  }
  if (static_cast<size_t>(hidden_dim) > kMaxFlux2FloatElements) {
    return absl::InvalidArgumentError(
        absl::StrCat("hidden_dim (", hidden_dim,
                     ") exceeds maximum float buffer elements (",
                     kMaxFlux2FloatElements, ")."));
  }
  const size_t row_bytes = static_cast<size_t>(hidden_dim) * sizeof(uint16_t);
  if (fp16_table_bytes.empty() || fp16_table_bytes.size() % row_bytes != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "fp16_table_bytes size (", fp16_table_bytes.size(),
        ") must be a positive multiple of row_bytes (", row_bytes, ")."));
  }
  if (token_ids.size() >
      kMaxFlux2FloatElements / static_cast<size_t>(hidden_dim)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Embedding lookup elements (", token_ids.size(), " x ", hidden_dim,
        ") exceed maximum float buffer elements (", kMaxFlux2FloatElements,
        ")."));
  }
  const size_t vocab_size = fp16_table_bytes.size() / row_bytes;
  for (const int32_t id : token_ids) {
    if (id < 0 || static_cast<size_t>(id) >= vocab_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("token_id (", id, ") out of bounds for vocab_size (",
                       vocab_size, ")."));
    }
  }
  return token_ids.size() * static_cast<size_t>(hidden_dim);
}

absl::StatusOr<size_t> ValidateCausalPaddingAttentionMaskInputs(int seq_len,
                                                                int active_len,
                                                                int num_heads) {
  if (seq_len <= 0) {
    return absl::InvalidArgumentError("seq_len must be positive.");
  }
  if (active_len < 0 || active_len > seq_len) {
    return absl::InvalidArgumentError(
        absl::StrCat("active_len (", active_len, ") must be in [0, seq_len=",
                     seq_len, "]."));
  }
  if (num_heads <= 0) {
    return absl::InvalidArgumentError("num_heads must be positive.");
  }
  if (static_cast<size_t>(seq_len) >
      kMaxFlux2FloatElements / static_cast<size_t>(seq_len)) {
    return absl::InvalidArgumentError(
        absl::StrCat("seq_len^2 (", seq_len, " x ", seq_len,
                     ") exceeds maximum float buffer elements (",
                     kMaxFlux2FloatElements, ")."));
  }
  const size_t plane = static_cast<size_t>(seq_len) * seq_len;
  if (static_cast<size_t>(num_heads) > kMaxFlux2FloatElements / plane) {
    return absl::InvalidArgumentError(
        absl::StrCat("num_heads * seq_len^2 (", num_heads, " x ", plane,
                     ") exceeds maximum float buffer elements (",
                     kMaxFlux2FloatElements, ")."));
  }
  return static_cast<size_t>(num_heads) * plane;
}

}  // namespace

// Adapted from `compute_empirical_mu` in HuggingFace Diffusers
// (`diffusers/pipelines/flux2/pipeline_flux2_klein.py`) and exponential time
// shifting (`_time_shift_exponential`) in `FlowMatchEulerDiscreteScheduler`
// (`diffusers/schedulers/scheduling_flow_match_euler_discrete.py`):
//   1. Computes the empirical time-shift parameter `mu` as a function of the
//      image patch sequence length (`image_tokens`) and `steps`, linearly
//      interpolating between empirical linear fits at 10 steps (`m10`) and 200
//      steps (`m200`) for `image_tokens <= 4300` (and using `m200` above 4300).
//   2. Applies `sigma(t) = exp(mu) / (exp(mu) + (1 / t - 1)^1.0)` to the
//      linearly spaced schedule `t in linspace(1.0, 1.0 / steps, steps)`,
//      followed by a terminal sigma of 0.0.
absl::StatusOr<std::vector<float>> ComputeFlowMatchSigmas(int steps,
                                                          int image_tokens) {
  if (steps <= 0) {
    return absl::InvalidArgumentError("steps must be positive.");
  }
  if (image_tokens <= 0) {
    return absl::InvalidArgumentError("image_tokens must be positive.");
  }

  const double m200 = 0.00016927 * image_tokens + 0.45666666;
  const double m10 = 8.73809524e-05 * image_tokens + 1.89833333;
  const double a = (m200 - m10) / 190.0;
  const double b = m200 - 200.0 * a;
  const double mu = (image_tokens > 4300) ? m200 : (a * steps + b);
  const double exp_mu = std::exp(mu);
  const int denom_steps = std::max(steps - 1, 1);

  std::vector<float> sigmas(steps + 1, 0.0f);
  for (int i = 0; i < steps; ++i) {
    const double lin =
        1.0 - static_cast<double>(i) * (1.0 - 1.0 / steps) / denom_steps;
    const double shifted = exp_mu / (exp_mu + (1.0 / lin - 1.0));
    sigmas[i] = static_cast<float>(shifted);
  }
  sigmas[steps] = 0.0f;
  return sigmas;
}

std::vector<float> BuildImagePositionIds(int grid_h, int grid_w) {
  std::vector<float> ids(static_cast<size_t>(grid_h) * grid_w * 4, 0.0f);
  size_t offset = 0;
  for (int h = 0; h < grid_h; ++h) {
    for (int w = 0; w < grid_w; ++w) {
      ids[offset + 0] = 0.0f;
      ids[offset + 1] = static_cast<float>(h);
      ids[offset + 2] = static_cast<float>(w);
      ids[offset + 3] = 0.0f;
      offset += 4;
    }
  }
  return ids;
}

std::vector<float> BuildTextPositionIds(int seq_len) {
  std::vector<float> ids(static_cast<size_t>(seq_len) * 4, 0.0f);
  for (int i = 0; i < seq_len; ++i) {
    ids[static_cast<size_t>(i) * 4 + 3] = static_cast<float>(i);
  }
  return ids;
}

absl::Status UnpatchifyLatentsInto(absl::Span<const float> packed_latents,
                                   int grid_h, int grid_w,
                                   absl::Span<const float> bn_scale,
                                   absl::Span<const float> bn_shift,
                                   absl::Span<float> out) {
  const absl::StatusOr<size_t> expected_or = ValidateUnpatchifyInputs(
      packed_latents, grid_h, grid_w, bn_scale, bn_shift);
  if (!expected_or.ok()) {
    return expected_or.status();
  }
  const size_t expected_size = *expected_or;
  if (out.size() != expected_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("out size (", out.size(),
                     ") does not match expected size (", expected_size, ")."));
  }

  const int out_h = grid_h * kPatchSize;
  const int out_w = grid_w * kPatchSize;
  const size_t plane_stride = static_cast<size_t>(out_h) * out_w;

  // Equivalent to:
  //   z = packed_latents * bn_scale + bn_shift
  //   z.reshape(grid_h, grid_w, 32, 2, 2).transpose(2, 0, 3, 1, 4)
  //    .reshape(1, 32, 2 * grid_h, 2 * grid_w)
  // Iterate channel-outer so destination writes hit two contiguous rows per
  // `(c, h)` slice instead of scattering across 32 strided planes.
  for (int c = 0; c < kVaeLatentChannels; ++c) {
    const int p_base = c * (kPatchSize * kPatchSize);
    const float s0 = bn_scale[p_base + 0];
    const float b0 = bn_shift[p_base + 0];
    const float s1 = bn_scale[p_base + 1];
    const float b1 = bn_shift[p_base + 1];
    const float s2 = bn_scale[p_base + 2];
    const float b2 = bn_shift[p_base + 2];
    const float s3 = bn_scale[p_base + 3];
    const float b3 = bn_shift[p_base + 3];
    float* c_plane = out.data() + static_cast<size_t>(c) * plane_stride;
    for (int h = 0; h < grid_h; ++h) {
      float* row0 = c_plane + static_cast<size_t>(h * kPatchSize) * out_w;
      float* row1 = row0 + out_w;
      const float* row_tokens =
          packed_latents.data() +
          static_cast<size_t>(h) * grid_w * kPackedChannels + p_base;
      for (int w = 0; w < grid_w; ++w) {
        const float* tp = row_tokens + static_cast<size_t>(w) * kPackedChannels;
        const size_t x = static_cast<size_t>(w) * kPatchSize;
        row0[x + 0] = tp[0] * s0 + b0;
        row0[x + 1] = tp[1] * s1 + b1;
        row1[x + 0] = tp[2] * s2 + b2;
        row1[x + 1] = tp[3] * s3 + b3;
      }
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<float>> UnpatchifyLatents(
    absl::Span<const float> packed_latents, int grid_h, int grid_w,
    absl::Span<const float> bn_scale, absl::Span<const float> bn_shift) {
  const absl::StatusOr<size_t> expected_or = ValidateUnpatchifyInputs(
      packed_latents, grid_h, grid_w, bn_scale, bn_shift);
  if (!expected_or.ok()) {
    return expected_or.status();
  }
  std::vector<float> nchw(*expected_or);
  const absl::Status status = UnpatchifyLatentsInto(
      packed_latents, grid_h, grid_w, bn_scale, bn_shift, absl::MakeSpan(nchw));
  if (!status.ok()) {
    return status;
  }
  return nchw;
}

// TODO(b/568027544): Move generic utility functions to a common directory such
// as `base/` or `util/`.
float Fp16ToFp32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
  } else if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

absl::Status LookupFp16TokenEmbeddingsInto(absl::Span<const int32_t> token_ids,
                                           absl::string_view fp16_table_bytes,
                                           int hidden_dim,
                                           absl::Span<float> out) {
  const absl::StatusOr<size_t> expected_or =
      ValidateFp16EmbeddingLookupInputs(token_ids, fp16_table_bytes,
                                        hidden_dim);
  if (!expected_or.ok()) {
    return expected_or.status();
  }
  const size_t expected_elements = *expected_or;
  if (out.size() != expected_elements) {
    return absl::InvalidArgumentError(absl::StrCat(
        "out size (", out.size(), ") must equal token_ids.size() * hidden_dim ",
        "(", expected_elements, ")."));
  }
  const size_t row_bytes = static_cast<size_t>(hidden_dim) * sizeof(uint16_t);

  const auto* raw_bytes =
      reinterpret_cast<const uint8_t*>(fp16_table_bytes.data());
  const size_t row_float_bytes =
      static_cast<size_t>(hidden_dim) * sizeof(float);
  for (size_t t = 0; t < token_ids.size(); ++t) {
    float* dst_ptr = out.data() + t * static_cast<size_t>(hidden_dim);
    // Right-padded prompts repeat `pad_token_id` across most rows; reuse the
    // previous converted row via `memcpy` for exact bit-identical speedup.
    if (t > 0 && token_ids[t] == token_ids[t - 1]) {
      std::memcpy(dst_ptr, dst_ptr - hidden_dim, row_float_bytes);
      continue;
    }
    const uint8_t* row_ptr =
        raw_bytes + static_cast<size_t>(token_ids[t]) * row_bytes;
    for (int d = 0; d < hidden_dim; ++d) {
      const uint16_t h =
          static_cast<uint16_t>(row_ptr[2 * d]) |
          (static_cast<uint16_t>(row_ptr[2 * d + 1]) << 8);
      dst_ptr[d] = Fp16ToFp32(h);
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<float>> LookupFp16TokenEmbeddings(
    absl::Span<const int32_t> token_ids, absl::string_view fp16_table_bytes,
    int hidden_dim) {
  const absl::StatusOr<size_t> expected_or =
      ValidateFp16EmbeddingLookupInputs(token_ids, fp16_table_bytes,
                                        hidden_dim);
  if (!expected_or.ok()) {
    return expected_or.status();
  }
  std::vector<float> out(*expected_or);
  const absl::Status status = LookupFp16TokenEmbeddingsInto(
      token_ids, fp16_table_bytes, hidden_dim, absl::MakeSpan(out));
  if (!status.ok()) {
    return status;
  }
  return out;
}

absl::Status FillCausalPaddingAttentionMaskInto(int seq_len, int active_len,
                                                int num_heads,
                                                absl::Span<float> out,
                                                float neg_inf) {
  const absl::StatusOr<size_t> expected_or =
      ValidateCausalPaddingAttentionMaskInputs(seq_len, active_len, num_heads);
  if (!expected_or.ok()) {
    return expected_or.status();
  }
  const size_t expected = *expected_or;
  const size_t plane = static_cast<size_t>(seq_len) * seq_len;
  if (out.size() != expected) {
    return absl::InvalidArgumentError(absl::StrCat(
        "attention mask out size (", out.size(), ") must equal num_heads * ",
        "seq_len^2 (", expected, ")."));
  }
  float* plane0 = out.data();
  const float double_neg_inf = neg_inf + neg_inf;
  for (int q = 0; q < seq_len; ++q) {
    float* row = plane0 + static_cast<size_t>(q) * seq_len;
    const int split_lo = std::min(q + 1, active_len);
    const int split_hi = std::max(q + 1, active_len);
    std::fill_n(row, split_lo, 0.0f);
    std::fill_n(row + split_lo, split_hi - split_lo, neg_inf);
    std::fill_n(row + split_hi, seq_len - split_hi, double_neg_inf);
  }
  for (int h = 1; h < num_heads; ++h) {
    std::memcpy(plane0 + static_cast<size_t>(h) * plane, plane0,
                plane * sizeof(float));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<float>> BuildCausalPaddingAttentionMask(
    int seq_len, int active_len, int num_heads, float neg_inf) {
  const absl::StatusOr<size_t> expected_or =
      ValidateCausalPaddingAttentionMaskInputs(seq_len, active_len, num_heads);
  if (!expected_or.ok()) {
    return expected_or.status();
  }
  std::vector<float> mask(*expected_or);
  const absl::Status status = FillCausalPaddingAttentionMaskInto(
      seq_len, active_len, num_heads, absl::MakeSpan(mask), neg_inf);
  if (!status.ok()) {
    return status;
  }
  return mask;
}

absl::StatusOr<std::pair<std::vector<float>, std::vector<float>>>
BuildQwen3RotaryPosEmbed(int seq_len, int head_dim, float theta) {
  if (seq_len <= 0) {
    return absl::InvalidArgumentError("seq_len must be positive.");
  }
  if (head_dim <= 0 || head_dim % 2 != 0) {
    return absl::InvalidArgumentError(
        "head_dim must be a positive even integer.");
  }
  if (theta <= 0.0f) {
    return absl::InvalidArgumentError("theta must be positive.");
  }
  const int half_dim = head_dim / 2;
  std::vector<double> inv_freq(half_dim);
  for (int i = 0; i < half_dim; ++i) {
    inv_freq[i] = 1.0 / std::pow(static_cast<double>(theta),
                                 static_cast<double>(2 * i) / head_dim);
  }
  const size_t total = static_cast<size_t>(seq_len) * head_dim;
  std::vector<float> cos_out(total);
  std::vector<float> sin_out(total);
  for (int pos = 0; pos < seq_len; ++pos) {
    float* cos_row = cos_out.data() + static_cast<size_t>(pos) * head_dim;
    float* sin_row = sin_out.data() + static_cast<size_t>(pos) * head_dim;
    for (int i = 0; i < half_dim; ++i) {
      const double angle = static_cast<double>(pos) * inv_freq[i];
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

absl::StatusOr<std::vector<float>> InterleaveThreeEncoderTaps(
    absl::Span<const float> tap0, absl::Span<const float> tap1,
    absl::Span<const float> tap2, int seq_len, int hidden_dim) {
  if (seq_len <= 0 || hidden_dim <= 0) {
    return absl::InvalidArgumentError(
        "seq_len and hidden_dim must be positive.");
  }
  const size_t expected = static_cast<size_t>(seq_len) * hidden_dim;
  if (tap0.size() != expected || tap1.size() != expected ||
      tap2.size() != expected) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Encoder tap sizes (", tap0.size(), ", ", tap1.size(), ", ",
        tap2.size(), ") must all equal seq_len * hidden_dim (", expected,
        ")."));
  }
  std::vector<float> out(expected * 3);
  const size_t row_bytes = static_cast<size_t>(hidden_dim) * sizeof(float);
  for (int s = 0; s < seq_len; ++s) {
    float* dst = out.data() + static_cast<size_t>(s) * 3 * hidden_dim;
    const size_t src_off = static_cast<size_t>(s) * hidden_dim;
    std::memcpy(dst, tap0.data() + src_off, row_bytes);
    std::memcpy(dst + hidden_dim, tap1.data() + src_off, row_bytes);
    std::memcpy(dst + 2 * hidden_dim, tap2.data() + src_off, row_bytes);
  }
  return out;
}

}  // namespace litert::omni::text2image
