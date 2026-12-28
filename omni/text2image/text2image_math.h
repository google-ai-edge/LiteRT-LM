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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_TEXT2IMAGE_MATH_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_TEXT2IMAGE_MATH_H_

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "omni/base/io_types.h"
#include "omni/text2image/io_types.h"

namespace litert::omni::text2image {

// Samples `count` standard normal N(0, 1) floats using `std::mt19937_64(seed)`.
//
// args
// - count: Number of latent elements to sample.
// - seed: Deterministic PRNG seed.
//
// returns
// - Vector of `count` sampled floats.
std::vector<float> SampleGaussianLatents(size_t count, uint64_t seed);

// Resolves initial packed denoiser latents of shape `[grid_h * grid_w,
// packed_ch]`. When `metadata.init_latent` is set, validates its shape against
// `(K >= 1, packed_ch, grid_h, grid_w)` (returning `InvalidArgument` naming
// expected vs actual on mismatch or non-finite values) and transposes it from
// planar NCHW `[packed_ch, grid_h, grid_w]` to packed token-major layout.
// Otherwise falls back to `SampleGaussianLatents(grid_h * grid_w * packed_ch,
// seed)`.
absl::StatusOr<std::vector<float>> ResolveInitialPackedLatents(
    const ImageGenInputMetadata& metadata, int grid_h, int grid_w,
    int packed_ch, uint64_t seed);

// Converts planar NCHW float image output of shape `[1, 3, height, width]` in
// `[-1, 1]` to interleaved RGB888 bytes of shape `[height, width, 3]` via
// `round(clamp(y * 0.5 + 0.5, 0.0, 1.0) * 255.0)`. Non-finite `NaN` values map
// safely to `0`; `+/-Inf` clamp to `255`/`0`.
//
// args
// - nchw: Planar NCHW float buffer of length `3 * height * width`.
// - height: Positive image height in pixels.
// - width: Positive image width in pixels.
//
// returns
// - Interleaved RGB888 bytes of length `3 * height * width`, or
//   `absl::InvalidArgumentError` on invalid dimensions or buffer length.
absl::StatusOr<std::vector<uint8_t>> ConvertNchwToRgb888(
    absl::Span<const float> nchw, int height, int width);

// Computes multi-axis rotary positional embeddings `(cos, sin)` of shape
// `[1, num_tokens, 1, sum(axes_dim)]` from `joint_ids` of shape
// `[num_tokens, axes_dim.size()]`, using `repeat_interleave` by 2 along each
// axis (matching Diffusers `Flux2PosEmbed` / `ZImageTransformer2DModel`).
//
// args
// - joint_ids: Flattened position IDs of length `num_tokens * axes_dim.size()`.
// - num_tokens: Positive number of tokens.
// - axes_dim: Positive even rotary dimension per axis.
// - theta: Positive finite RoPE base frequency parameter.
//
// returns
// - Pair of `(cos, sin)` flattened float vectors, each of length
//   `num_tokens * sum(axes_dim)`, or `absl::InvalidArgumentError` on invalid
//   inputs.
absl::StatusOr<std::pair<std::vector<float>, std::vector<float>>>
BuildMultiAxisRotaryPosEmbed(absl::Span<const float> joint_ids, int num_tokens,
                             absl::Span<const int> axes_dim,
                             float theta = 2000.0f);

// Packs planar NCHW latents `[1, channels, latent_h, latent_w]` into patchified
// sequence tokens `[1, (latent_h / patch_size) * (latent_w / patch_size),
// patch_size * patch_size * channels]`.
absl::StatusOr<std::vector<float>> PackPatchLatents(
    absl::Span<const float> latents_nchw, int channels, int latent_h,
    int latent_w, int patch_size);

// Unpacks patchified latent tokens `[1, (latent_h / patch_size) * (latent_w /
// patch_size), patch_size * patch_size * channels]` back to planar NCHW
// `[1, channels, latent_h, latent_w]` and applies affine VAE denormalization
// `z / vae_scaling_factor + vae_shift_factor` (identity when `1.0f, 0.0f`).
absl::StatusOr<std::vector<float>> UnpackPatchLatents(
    absl::Span<const float> packed_latents, int channels, int latent_h,
    int latent_w, int patch_size, float vae_scaling_factor = 1.0f,
    float vae_shift_factor = 0.0f);

// Unpacks patchified latent tokens into planar NCHW and applies per-channel VAE
// denormalization `z * channel_std[c] + channel_mean[c]`.
absl::StatusOr<std::vector<float>> UnpackPatchLatents(
    absl::Span<const float> packed_latents, int channels, int latent_h,
    int latent_w, int patch_size, absl::Span<const float> channel_mean,
    absl::Span<const float> channel_std);

// Returns the index after the last non-zero caption token row in
// `[seq_len, hidden_dim]` (or `seq_len` if all rows are zero).
absl::StatusOr<int> CountActiveCaptionTokens(
    absl::Span<const float> prompt_embeds, int seq_len, int hidden_dim);

// Constructs a `DenoisedLatents` output packet preserving `input_metadata`
// with updated `width`, `height`, `num_inference_steps`, and `seed`.
DenoisedLatents BuildDenoisedLatents(
    const ImageGenInputMetadata& input_metadata, int width, int height,
    int num_inference_steps, uint64_t seed, std::vector<float> packed_latents);

}  // namespace litert::omni::text2image

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_TEXT2IMAGE_MATH_H_
