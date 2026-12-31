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

#include "runtime/executor/nvidia_pixtral_image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "runtime/components/preprocessor/pil_resize.h"

namespace litert::lm {
namespace {

int64_t Area(PixtralSize size) {
  return static_cast<int64_t>(size.height) * size.width;
}

absl::StatusOr<int> MergedPatchSize(const PixtralImageConfig& config) {
  if (config.patch_size <= 0 || config.spatial_merge_size <= 0 ||
      config.patch_size >
          std::numeric_limits<int>::max() / config.spatial_merge_size) {
    return absl::InvalidArgumentError("Invalid Pixtral patch or merge size");
  }
  return config.patch_size * config.spatial_merge_size;
}

bool Contains(PixtralSize bucket, PixtralSize target) {
  return bucket.height >= target.height && bucket.width >= target.width;
}

}  // namespace

absl::StatusOr<PixtralSize> PixtralTargetSize(
    int width, int height, const PixtralImageConfig& config) {
  ABSL_ASSIGN_OR_RETURN(int edge, MergedPatchSize(config));
  if (width <= 0 || height <= 0 || config.longest_edge <= 0) {
    return absl::InvalidArgumentError("Invalid image dimensions or edge limit");
  }
  const double limit = config.longest_edge;
  const double ratio = std::max({1.0, height / limit, width / limit});
  auto rounded = [ratio, edge](int side) -> int64_t {
    // Floor the scaled side first. Keep at least one patch even for a
    // single-pixel strip whose scaled shorter side would vanish.
    const int64_t scaled = std::max(1, static_cast<int>(side / ratio));
    return ((scaled + edge - 1) / edge) * edge;
  };
  const int64_t h = rounded(height);
  const int64_t w = rounded(width);
  if (std::max(h, w) > std::numeric_limits<int>::max()) {
    return absl::InvalidArgumentError("Pixtral target size is too large");
  }
  return PixtralSize{static_cast<int>(h), static_cast<int>(w)};
}

absl::StatusOr<PixtralSize> PixtralSelectBucket(
    PixtralSize target, const PixtralImageConfig& config) {
  ABSL_ASSIGN_OR_RETURN(int edge, MergedPatchSize(config));
  if (target.height <= 0 || target.width <= 0) {
    return absl::InvalidArgumentError("Invalid Pixtral target size");
  }
  if (config.buckets.empty()) return target;
  for (const auto& size : config.buckets) {
    if (size.height <= 0 || size.width <= 0 || size.height % edge != 0 ||
        size.width % edge != 0) {
      return absl::InvalidArgumentError("Misaligned Pixtral bucket");
    }
  }
  auto score = [&](PixtralSize size) {
    if (config.bucket_policy == PixtralBucketPolicy::kPad &&
        Contains(size, target)) {
      return std::make_tuple(0.0, Area(size), size.height);
    }
    // exp(abs(log(aspect / target_aspect))) has the same ordering without
    // needing logarithms or introducing rounding differences for reciprocals.
    const double a = static_cast<double>(size.width) * target.height;
    const double b = static_cast<double>(size.height) * target.width;
    return std::make_tuple(std::max(a, b) / std::min(a, b),
                           std::abs(Area(size) - Area(target)), size.height);
  };
  return *std::min_element(
      config.buckets.begin(), config.buckets.end(),
      [&](PixtralSize a, PixtralSize b) { return score(a) < score(b); });
}

absl::StatusOr<PixtralImage> PreprocessPixtralImage(
    absl::string_view bytes, const ImagePreprocessor& decoder,
    const PixtralImageConfig& config) {
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(config.mean[c]) || !std::isfinite(config.std[c]) ||
        config.std[c] <= 0) {
      return absl::InvalidArgumentError("Invalid Pixtral normalization");
    }
  }
  ABSL_ASSIGN_OR_RETURN(auto src, decoder.Decode(bytes));
  ABSL_ASSIGN_OR_RETURN(auto target,
                        PixtralTargetSize(src.width, src.height, config));
  ABSL_ASSIGN_OR_RETURN(auto bucket, PixtralSelectBucket(target, config));
  const PixtralSize valid = config.bucket_policy == PixtralBucketPolicy::kPad &&
                                    Contains(bucket, target)
                                ? target
                                : bucket;
  // Both the tensor and the horizontal resize intermediate must fit.
  constexpr int kMaxPixels =
      std::numeric_limits<int>::max() / (3 * sizeof(float));
  if (Area({src.height, src.width}) > kMaxPixels ||
      src.pixels.size() != static_cast<size_t>(src.height) * src.width * 3 ||
      Area(bucket) > kMaxPixels ||
      Area({src.height, valid.width}) > kMaxPixels) {
    return absl::InvalidArgumentError("Invalid or oversized Pixtral image");
  }
  const auto rgb = PilResizeBicubicRgb(src.pixels.data(), src.width, src.height,
                                       valid.width, valid.height);
  PixtralImage image;
  image.height = bucket.height;
  image.width = bucket.width;
  image.images.resize(Area(bucket) * 3, 0.0f);
  for (int y = 0; y < valid.height; ++y) {
    for (int x = 0; x < valid.width; ++x) {
      for (int c = 0; c < 3; ++c) {
        const uint8_t v = rgb[(y * valid.width + x) * 3 + c];
        image.images[(y * bucket.width + x) * 3 + c] =
            (v / 255.0f - config.mean[c]) / config.std[c];
      }
    }
  }
  const int patch = config.patch_size;
  if (Area(bucket) != Area(valid)) {
    const int cols = bucket.width / patch;
    image.patch_attention_mask.resize((bucket.height / patch) * cols,
                                      kPixtralMaskValue);
    for (int y = 0; y < valid.height / patch; ++y) {
      std::fill_n(image.patch_attention_mask.begin() + y * cols,
                  valid.width / patch, 0.0f);
    }
  }
  const int edge = patch * config.spatial_merge_size;
  image.valid_grid = {valid.height / edge, valid.width / edge};
  return image;
}

absl::StatusOr<std::vector<int32_t>> PixtralExpandImageTokens(
    PixtralGrid grid, const PixtralImageConfig& config) {
  if (grid.rows <= 0 || grid.cols <= 0 ||
      grid.cols >= std::numeric_limits<int>::max() / grid.rows ||
      config.image_token_id < 0 || config.image_break_token_id < 0 ||
      config.image_end_token_id < 0 ||
      config.image_token_id == config.image_break_token_id ||
      config.image_token_id == config.image_end_token_id) {
    return absl::InvalidArgumentError("Invalid Pixtral grid or token ids");
  }
  const int stride = grid.cols + 1;
  std::vector<int32_t> tokens(grid.rows * stride, config.image_token_id);
  for (int row = 1; row < grid.rows; ++row) {
    tokens[row * stride - 1] = config.image_break_token_id;
  }
  tokens.back() = config.image_end_token_id;
  return tokens;
}

}  // namespace litert::lm
