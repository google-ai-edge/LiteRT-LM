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

#include "omni/text2image/text2image_math.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "omni/base/io_types.h"
#include "omni/text2image/io_types.h"
#include "omni/utils/npy_reader.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::text2image {
namespace {

// Maps a normalized activation `v` in `[-1, 1]` to an 8-bit channel value in
// `[0, 255]`, clamping out-of-range values and mapping non-finite (`NaN`)
// values to `0`. Written branchlessly without `std::lround` so the pixel loop
// auto-vectorizes cleanly while remaining bit-identical to `std::lround` for
// all IEEE-754 float32 inputs.
inline uint8_t FloatToUint8Channel(float v) {
  const float x = v * 0.5f + 0.5f;
  // `x > 0.0f` is false for `NaN`, `-Inf`, and `x <= 0`, mapping them to `0`.
  const float lo = x > 0.0f ? x : 0.0f;
  // `lo < 1.0f` is false for `+Inf` and `lo >= 1`, clamping them to `1`.
  const float clamped = lo < 1.0f ? lo : 1.0f;
  // Adding `std::nextafter(0.5f, 0.0f)` (`0x1.fffffep-2f`) before truncation
  // matches `std::lround(clamped * 255.0f)` across all float32 values in
  // `[0, 255]`, including `0x1.fffffep-2f` itself where `+ 0.5f` rounds to 1.
  constexpr float kHalfMinusOneUlp = 0x1.fffffep-2f;
  return static_cast<uint8_t>(clamped * 255.0f + kHalfMinusOneUlp);
}

// Validates positive patchable latent dimensions (`channels`, `latent_h`,
// `latent_w`, `patch_size`) and checks that `buf` has exactly
// `channels * latent_h * latent_w` elements without overflowing
// `kMaxFloatBufferElements`. Returns the verified element count on success.
absl::StatusOr<size_t> ValidatePatchLatentGeometry(absl::Span<const float> buf,
                                                   int channels, int latent_h,
                                                   int latent_w, int patch_size,
                                                   absl::string_view label) {
  if (channels <= 0 || latent_h <= 0 || latent_w <= 0 || patch_size <= 0 ||
      latent_h % patch_size != 0 || latent_w % patch_size != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s invalid dimensions: channels=%d, latent_h=%d, latent_w=%d, "
        "patch_size=%d.",
        label, channels, latent_h, latent_w, patch_size));
  }
  ABSL_ASSIGN_OR_RETURN(const int64_t expected_elements,
                        CheckedProductAtMost({channels, latent_h, latent_w},
                                             kMaxFloatBufferElements, label));
  const size_t expected_size = static_cast<size_t>(expected_elements);
  if (buf.size() != expected_size) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expected %zu elements, got %zu.", label,
                        expected_size, buf.size()));
  }
  return expected_size;
}

}  // namespace

std::vector<float> SampleGaussianLatents(size_t count, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> out(count);
  for (size_t i = 0; i < count; ++i) {
    out[i] = dist(rng);
  }
  return out;
}

absl::StatusOr<std::vector<float>> ResolveInitialPackedLatents(
    const ImageGenInputMetadata& metadata, int grid_h, int grid_w,
    int packed_ch, uint64_t seed) {
  if (grid_h <= 0 || grid_w <= 0 || packed_ch <= 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "ResolveInitialPackedLatents invalid dimensions: grid_h=%d, grid_w=%d, "
        "packed_ch=%d.",
        grid_h, grid_w, packed_ch));
  }
  ABSL_ASSIGN_OR_RETURN(
      const int64_t latent_elements,
      CheckedProductAtMost({grid_h, grid_w, packed_ch}, kMaxFloatBufferElements,
                           "ResolveInitialPackedLatents"));
  if (!metadata.init_latent.has_value()) {
    return SampleGaussianLatents(static_cast<size_t>(latent_elements), seed);
  }

  const InitLatentTensor& init = *metadata.init_latent;
  if (!init.source_shape.empty()) {
    ABSL_RETURN_IF_ERROR(ValidateInitLatentNpyShape(init.source_shape, grid_h,
                                                    grid_w, packed_ch));
  }
  const std::vector<int64_t> slice_shape = {1, init.channels, init.grid_h,
                                            init.grid_w};
  ABSL_RETURN_IF_ERROR(
      ValidateInitLatentNpyShape(slice_shape, grid_h, grid_w, packed_ch));
  if (init.nchw_data == nullptr) {
    return absl::InvalidArgumentError(
        "Initial latent tensor is missing nchw_data.");
  }
  const std::vector<float>& nchw = *init.nchw_data;
  if (nchw.size() != static_cast<size_t>(latent_elements)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Initial latent tensor expected %d elements for (%d, %d, %d), "
        "got %zu.",
        static_cast<int64_t>(latent_elements), packed_ch, grid_h, grid_w,
        nchw.size()));
  }
  for (size_t i = 0; i < nchw.size(); ++i) {
    if (!std::isfinite(nchw[i])) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Initial latent tensor contains non-finite value at index %zu "
          "(expected all finite float32 values).",
          i));
    }
  }
  return TransposeNchwLatentToPacked(nchw, packed_ch, grid_h, grid_w);
}

absl::StatusOr<std::vector<uint8_t>> ConvertNchwToRgb888(
    absl::Span<const float> nchw, int height, int width) {
  if (height <= 0 || width <= 0) {
    return absl::InvalidArgumentError("height and width must be positive.");
  }
  const size_t w = static_cast<size_t>(width);
  const size_t h = static_cast<size_t>(height);
  // Guard `width * height`, `3 * width * height`, and the input float byte size
  // (`3 * width * height * sizeof(float)`) against `size_t` overflow on both
  // 32-bit and 64-bit platforms.
  constexpr size_t kChannels = 3;
  constexpr size_t kBytesPerPixel = kChannels * sizeof(float);
  if (w > std::numeric_limits<size_t>::max() / kBytesPerPixel ||
      h > std::numeric_limits<size_t>::max() / (kBytesPerPixel * w)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Image dimensions (", height, "x", width, ") overflow size_t."));
  }
  const size_t plane_size = h * w;
  const size_t expected_size = plane_size * kChannels;
  if (nchw.size() != expected_size) {
    return absl::InvalidArgumentError(absl::StrCat(
        "nchw size (", nchw.size(), ") does not match 3 * height * width (",
        expected_size, ")."));
  }

  std::vector<uint8_t> rgb(expected_size);
  const float* r_plane = nchw.data();
  const float* g_plane = nchw.data() + plane_size;
  const float* b_plane = nchw.data() + 2 * plane_size;

  for (size_t i = 0; i < plane_size; ++i) {
    rgb[i * 3 + 0] = FloatToUint8Channel(r_plane[i]);
    rgb[i * 3 + 1] = FloatToUint8Channel(g_plane[i]);
    rgb[i * 3 + 2] = FloatToUint8Channel(b_plane[i]);
  }
  return rgb;
}

absl::StatusOr<std::pair<std::vector<float>, std::vector<float>>>
BuildMultiAxisRotaryPosEmbed(absl::Span<const float> joint_ids, int num_tokens,
                             absl::Span<const int> axes_dim, float theta) {
  if (num_tokens <= 0) {
    return absl::InvalidArgumentError("num_tokens must be positive.");
  }
  if (axes_dim.empty()) {
    return absl::InvalidArgumentError("axes_dim must not be empty.");
  }
  if (!std::isfinite(theta) || theta <= 0.0f) {
    return absl::InvalidArgumentError("theta must be finite and positive.");
  }
  int total_dim = 0;
  for (int dim : axes_dim) {
    if (dim <= 0 || dim % 2 != 0) {
      return absl::InvalidArgumentError(
          "Each entry in axes_dim must be a positive even integer.");
    }
    if (dim > std::numeric_limits<int>::max() - total_dim) {
      return absl::InvalidArgumentError("Sum of axes_dim overflows int.");
    }
    total_dim += dim;
  }

  const size_t num_tokens_size = static_cast<size_t>(num_tokens);
  const size_t total_dim_size = static_cast<size_t>(total_dim);
  constexpr size_t kMaxOutputElements =
      std::min(
          std::numeric_limits<size_t>::max(),
          static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max())) /
      sizeof(float);
  if (num_tokens_size > kMaxOutputElements / total_dim_size) {
    return absl::InvalidArgumentError(
        "num_tokens * sum(axes_dim) overflows output buffer size.");
  }

  const size_t num_axes = axes_dim.size();
  if (num_tokens_size > std::numeric_limits<size_t>::max() / num_axes) {
    return absl::InvalidArgumentError(
        "num_tokens * axes_dim.size() overflows size_t.");
  }
  const size_t expected_joint_ids = num_tokens_size * num_axes;
  if (joint_ids.size() != expected_joint_ids) {
    return absl::InvalidArgumentError(
        absl::StrCat("joint_ids size (", joint_ids.size(),
                     ") must equal num_tokens * axes_dim.size() (",
                     expected_joint_ids, ")."));
  }

  // Precompute `inv_freq` once per axis in a single contiguous buffer of length
  // `total_dim / 2` to avoid redundant `std::pow` calls in the token loop while
  // keeping bit-identical `double` precision.
  std::vector<double> inv_freqs(total_dim_size / 2);
  {
    const double theta_d = static_cast<double>(theta);
    size_t freq_offset = 0;
    for (const int dim : axes_dim) {
      const int half_dim = dim / 2;
      for (int j = 0; j < half_dim; ++j) {
        inv_freqs[freq_offset + static_cast<size_t>(j)] =
            1.0 / std::pow(theta_d, static_cast<double>(2 * j) / dim);
      }
      freq_offset += static_cast<size_t>(half_dim);
    }
  }

  const size_t total_elements = num_tokens_size * total_dim_size;
  std::vector<float> cos_out(total_elements);
  std::vector<float> sin_out(total_elements);

  for (size_t n = 0; n < num_tokens_size; ++n) {
    float* cos_row = cos_out.data() + n * total_dim_size;
    float* sin_row = sin_out.data() + n * total_dim_size;
    size_t col_offset = 0;
    size_t freq_offset = 0;
    for (size_t a = 0; a < num_axes; ++a) {
      const int dim = axes_dim[a];
      const int half_dim = dim / 2;
      const double pos = static_cast<double>(joint_ids[n * num_axes + a]);
      for (int j = 0; j < half_dim; ++j) {
        const double angle =
            pos * inv_freqs[freq_offset + static_cast<size_t>(j)];
        const float c = static_cast<float>(std::cos(angle));
        const float s = static_cast<float>(std::sin(angle));
        const size_t pair_offset = col_offset + static_cast<size_t>(2) * j;
        cos_row[pair_offset] = c;
        cos_row[pair_offset + 1] = c;
        sin_row[pair_offset] = s;
        sin_row[pair_offset + 1] = s;
      }
      col_offset += static_cast<size_t>(dim);
      freq_offset += static_cast<size_t>(half_dim);
    }
  }
  return std::make_pair(std::move(cos_out), std::move(sin_out));
}

absl::StatusOr<std::vector<float>> PackPatchLatents(
    absl::Span<const float> latents_nchw, int channels, int latent_h,
    int latent_w, int patch_size) {
  ABSL_ASSIGN_OR_RETURN(
      const size_t expected_size,
      ValidatePatchLatentGeometry(latents_nchw, channels, latent_h, latent_w,
                                  patch_size, "PackPatchLatents"));
  const int grid_h = latent_h / patch_size;
  const int grid_w = latent_w / patch_size;
  const int packed_ch = patch_size * patch_size * channels;
  std::vector<float> packed(expected_size, 0.0f);

  for (int gh = 0; gh < grid_h; ++gh) {
    for (int gw = 0; gw < grid_w; ++gw) {
      const size_t token_idx =
          static_cast<size_t>(gh * grid_w + gw) * packed_ch;
      for (int p1 = 0; p1 < patch_size; ++p1) {
        const int y = gh * patch_size + p1;
        for (int p2 = 0; p2 < patch_size; ++p2) {
          const int x = gw * patch_size + p2;
          const size_t patch_offset =
              static_cast<size_t>(p1 * patch_size + p2) * channels;
          for (int c = 0; c < channels; ++c) {
            const size_t nchw_idx =
                (static_cast<size_t>(c) * latent_h + y) * latent_w + x;
            packed[token_idx + patch_offset + c] = latents_nchw[nchw_idx];
          }
        }
      }
    }
  }
  return packed;
}

absl::StatusOr<std::vector<float>> UnpackPatchLatents(
    absl::Span<const float> packed_latents, int channels, int latent_h,
    int latent_w, int patch_size, float vae_scaling_factor,
    float vae_shift_factor) {
  ABSL_ASSIGN_OR_RETURN(
      const size_t expected_size,
      ValidatePatchLatentGeometry(packed_latents, channels, latent_h, latent_w,
                                  patch_size, "UnpackPatchLatents"));
  if (!std::isfinite(vae_scaling_factor) || vae_scaling_factor <= 0.0f ||
      !std::isfinite(vae_shift_factor)) {
    return absl::InvalidArgumentError(
        "UnpackPatchLatents: vae_scaling_factor must be finite and > 0, and "
        "vae_shift_factor must be finite.");
  }

  const int grid_h = latent_h / patch_size;
  const int grid_w = latent_w / patch_size;
  const int packed_ch = patch_size * patch_size * channels;
  std::vector<float> nchw(expected_size, 0.0f);
  const float inv_scale = 1.0f / vae_scaling_factor;

  for (int gh = 0; gh < grid_h; ++gh) {
    for (int gw = 0; gw < grid_w; ++gw) {
      const size_t token_idx =
          static_cast<size_t>(gh * grid_w + gw) * packed_ch;
      for (int p1 = 0; p1 < patch_size; ++p1) {
        const int y = gh * patch_size + p1;
        for (int p2 = 0; p2 < patch_size; ++p2) {
          const int x = gw * patch_size + p2;
          const size_t patch_offset =
              static_cast<size_t>(p1 * patch_size + p2) * channels;
          for (int c = 0; c < channels; ++c) {
            const size_t nchw_idx =
                (static_cast<size_t>(c) * latent_h + y) * latent_w + x;
            nchw[nchw_idx] =
                packed_latents[token_idx + patch_offset + c] * inv_scale +
                vae_shift_factor;
          }
        }
      }
    }
  }
  return nchw;
}

absl::StatusOr<std::vector<float>> UnpackPatchLatents(
    absl::Span<const float> packed_latents, int channels, int latent_h,
    int latent_w, int patch_size, absl::Span<const float> channel_mean,
    absl::Span<const float> channel_std) {
  ABSL_ASSIGN_OR_RETURN(
      const size_t expected_size,
      ValidatePatchLatentGeometry(packed_latents, channels, latent_h, latent_w,
                                  patch_size, "UnpackPatchLatents"));
  if (channel_mean.size() != static_cast<size_t>(channels) ||
      channel_std.size() != static_cast<size_t>(channels)) {
    return absl::InvalidArgumentError(
        "UnpackPatchLatents: channel_mean and channel_std must match "
        "channels.");
  }
  for (int c = 0; c < channels; ++c) {
    if (!std::isfinite(channel_mean[c]) || !std::isfinite(channel_std[c])) {
      return absl::InvalidArgumentError(
          "UnpackPatchLatents: channel_mean and channel_std must be finite.");
    }
  }

  const int grid_h = latent_h / patch_size;
  const int grid_w = latent_w / patch_size;
  const int packed_ch = patch_size * patch_size * channels;
  std::vector<float> nchw(expected_size, 0.0f);

  for (int gh = 0; gh < grid_h; ++gh) {
    for (int gw = 0; gw < grid_w; ++gw) {
      const size_t token_idx =
          static_cast<size_t>(gh * grid_w + gw) * packed_ch;
      for (int p1 = 0; p1 < patch_size; ++p1) {
        const int y = gh * patch_size + p1;
        for (int p2 = 0; p2 < patch_size; ++p2) {
          const int x = gw * patch_size + p2;
          const size_t patch_offset =
              static_cast<size_t>(p1 * patch_size + p2) * channels;
          for (int c = 0; c < channels; ++c) {
            const size_t nchw_idx =
                (static_cast<size_t>(c) * latent_h + y) * latent_w + x;
            nchw[nchw_idx] =
                packed_latents[token_idx + patch_offset + c] * channel_std[c] +
                channel_mean[c];
          }
        }
      }
    }
  }
  return nchw;
}

absl::StatusOr<int> CountActiveCaptionTokens(
    absl::Span<const float> prompt_embeds, int seq_len, int hidden_dim) {
  ABSL_ASSIGN_OR_RETURN(
      const int64_t expected_elements,
      CheckedProductAtMost({seq_len, hidden_dim}, kMaxFloatBufferElements,
                           "CountActiveCaptionTokens"));
  if (prompt_embeds.size() != static_cast<size_t>(expected_elements)) {
    return absl::InvalidArgumentError(
        absl::StrFormat("CountActiveCaptionTokens expected %d elements, got "
                        "%zu.",
                        expected_elements, prompt_embeds.size()));
  }
  for (int s = seq_len - 1; s >= 0; --s) {
    const size_t row_offset =
        static_cast<size_t>(s) * static_cast<size_t>(hidden_dim);
    for (int d = 0; d < hidden_dim; ++d) {
      if (std::abs(prompt_embeds[row_offset + d]) > 0.0f) {
        return s + 1;
      }
    }
  }
  return seq_len;
}

DenoisedLatents BuildDenoisedLatents(
    const ImageGenInputMetadata& input_metadata, int width, int height,
    int num_inference_steps, uint64_t seed, std::vector<float> packed_latents) {
  DenoisedLatents output;
  output.metadata = input_metadata;
  output.metadata.init_latent.reset();
  output.metadata.width = width;
  output.metadata.height = height;
  output.metadata.num_inference_steps = num_inference_steps;
  output.metadata.seed = seed;
  output.packed_latents = std::move(packed_latents);
  return output;
}

}  // namespace litert::omni::text2image
