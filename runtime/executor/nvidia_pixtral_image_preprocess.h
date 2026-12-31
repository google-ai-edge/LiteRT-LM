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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PIXTRAL_IMAGE_PREPROCESS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PIXTRAL_IMAGE_PREPROCESS_H_

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/components/preprocessor/image_preprocessor.h"

// This code is backend-neutral. It sits in a file that the owner of NVIDIA's
// backend maintains because the bundles that carry this vision front end run on
// NVIDIA's backend today. Its symbols do not name NVIDIA, so that the file can
// move without a change of code.
namespace litert::lm {

struct PixtralSize {
  int height;
  int width;
};

struct PixtralGrid {
  int rows;
  int cols;
};

enum class PixtralBucketPolicy { kResize, kPad };

struct PixtralImageConfig {
  int patch_size = 14;
  int spatial_merge_size = 2;
  int longest_edge = 1024;
  std::array<float, 3> mean = {0.48145466f, 0.4578275f, 0.40821073f};
  std::array<float, 3> std = {0.26862954f, 0.26130258f, 0.27577711f};
  // Static encoder sizes, in multiples of patch_size * spatial_merge_size.
  // An empty list leaves the rounded target size unconstrained.
  std::vector<PixtralSize> buckets;
  PixtralBucketPolicy bucket_policy = PixtralBucketPolicy::kResize;
  int32_t image_token_id = 10;
  int32_t image_break_token_id = 12;
  int32_t image_end_token_id = 13;
};

inline constexpr float kPixtralMaskValue = std::numeric_limits<float>::lowest();

struct PixtralImage {
  // Normalized RGB [1, height, width, 3], zero-padded at bottom and right.
  std::vector<float> images;
  int height;
  int width;
  // Additive row-major pre-merge patch mask, empty when there is no padding.
  std::vector<float> patch_attention_mask;
  // Post-merge grid, excluding padding.
  PixtralGrid valid_grid;
};

// Downscales before rounding up to merged patch boundaries.
absl::StatusOr<PixtralSize> PixtralTargetSize(
    int width, int height, const PixtralImageConfig& config = {});

// Padding uses the smallest containing bucket. If none fits, or for resize,
// chooses by closest log aspect ratio, then closest area.
absl::StatusOr<PixtralSize> PixtralSelectBucket(
    PixtralSize target, const PixtralImageConfig& config);

absl::StatusOr<PixtralImage> PreprocessPixtralImage(
    absl::string_view bytes, const ImagePreprocessor& decoder,
    const PixtralImageConfig& config = {});

// One image token per merged patch; a break after every row except the last,
// which ends with the end token instead.
absl::StatusOr<std::vector<int32_t>> PixtralExpandImageTokens(
    PixtralGrid grid, const PixtralImageConfig& config = {});

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PIXTRAL_IMAGE_PREPROCESS_H_
