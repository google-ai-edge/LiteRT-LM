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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_IMAGE_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_IMAGE_UTILS_H_

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/components/preprocessor/image_preprocessor.h"

namespace litert::omni {

// Upper bound per spatial axis during resampling so internal coefficient
// allocations and row strides remain bounded.
inline constexpr int kMaxResampleDimension =
    std::numeric_limits<int>::max() / 4;

// Non-owning view over decoded interleaved RGB888 pixels `[height, width, 3]`.
struct RgbImageView {
  absl::Span<const uint8_t> pixels;
  int width = 0;
  int height = 0;
};

// Converts raw 1/3/4-channel pixel bytes or decodes compressed image bytes
// into an interleaved RGB888 view. Zero-copy when `image_bytes` is already raw
// 3-channel RGB888; otherwise writes converted/decoded pixels into
// `owned_storage`.
absl::StatusOr<RgbImageView> DecodeImageInputToRgb(
    absl::Span<const uint8_t> image_bytes, int width, int height, int channels,
    const lm::ImagePreprocessor* absl_nullable preprocessor,
    std::vector<uint8_t>& owned_storage);

// Bit-exact port of Pillow's separable two-pass BILINEAR resampling for 8-bit
// RGB images (`src_w * src_h * 3` -> `dst_w * dst_h * 3`), using 22-bit fixed
// point accumulation matching `src/libImaging/Resample.c`.
absl::StatusOr<std::vector<uint8_t>> PilResizeBilinearRgb(
    absl::Span<const uint8_t> src_rgb, int src_w, int src_h, int dst_w,
    int dst_h);

// Resizes `src_rgb` preserving aspect ratio so the longer edge equals
// `target_size` (clamped at `min_resized_dim`), then center-pads onto a
// `target_size x target_size` RGB canvas filled with `pad_value`.
absl::StatusOr<std::vector<uint8_t>> ResizeAndPadSquareRgb(
    absl::Span<const uint8_t> src_rgb, int src_w, int src_h, int target_size,
    uint8_t pad_value = 0, int min_resized_dim = 1);

// Normalizes RGB888 pixels `[height, width, 3]` into NCHW floats
// `[3, height, width]` via `(x / 255.0 - mean[c]) / std[c]`.
absl::StatusOr<std::vector<float>> NormalizeRgbToNchw(
    absl::Span<const uint8_t> rgb_pixels, int width, int height,
    const std::array<float, 3>& mean = {0.5f, 0.5f, 0.5f},
    const std::array<float, 3>& std = {0.5f, 0.5f, 0.5f});

// Normalizes RGB888 pixels `[height, width, 3]` into HWC floats
// `[height, width, 3]` via `(x / 255.0 - mean[c]) / std[c]`.
absl::StatusOr<std::vector<float>> NormalizeRgbToHwc(
    absl::Span<const uint8_t> rgb_pixels, int width, int height,
    const std::array<float, 3>& mean = {0.5f, 0.5f, 0.5f},
    const std::array<float, 3>& std = {0.5f, 0.5f, 0.5f});

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_IMAGE_UTILS_H_
