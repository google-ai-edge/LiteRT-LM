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

#include "runtime/executor/nvidia_radio_image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "runtime/components/preprocessor/pil_resize.h"

namespace litert::lm {
namespace {

constexpr int kMaxInt = std::numeric_limits<int>::max();

// Resize the entire grid before cropping so the resampler sees pixels across
// tile boundaries. Pack the crops directly into the destination in NHWC order.
void WriteGrid(const DecodedImage& image, int cols, int rows,
               const RadioImageConfig& config, absl::Span<float> output) {
  const int side = config.tile_size;
  const int width = cols * side;
  const auto rgb = PilResizeBicubicRgb(image.pixels.data(), image.width,
                                       image.height, width, rows * side);
  size_t dst = 0;
  for (int tile = 0; tile < cols * rows; ++tile) {
    const int top = (tile / cols) * side;
    const int left = (tile % cols) * side;
    for (int y = top; y < top + side; ++y) {
      for (int x = left; x < left + side; ++x) {
        const int src = (y * width + x) * 3;
        for (int c = 0; c < 3; ++c) {
          output[dst++] =
              (rgb[src + c] / 255.0f - config.mean[c]) / config.std[c];
        }
      }
    }
  }
}

double CosineChange(absl::Span<const float> previous,
                    absl::Span<const float> current) {
  double dot = 0.0;
  double aa = 0.0;
  double bb = 0.0;
  for (size_t i = 0; i < current.size(); ++i) {
    const double a = previous[i];
    const double b = current[i];
    dot += a * b;
    aa += a * a;
    bb += b * b;
  }
  // Match the reference cosine similarity's independent norm floors.
  return 1.0 -
         dot / (std::max(std::sqrt(aa), 1e-8) * std::max(std::sqrt(bb), 1e-8));
}

}  // namespace

absl::StatusOr<RadioTileGrid> RadioSelectTileGrid(
    int width, int height, const RadioImageConfig& config) {
  // Bound the quadratic factor search even for malformed bundle metadata.
  constexpr int kMaxGridTiles = 1024;
  if (width <= 0 || height <= 0 || config.tile_size <= 0 ||
      config.min_tiles <= 0 || config.min_tiles > config.max_tiles ||
      config.max_tiles > kMaxGridTiles) {
    return absl::InvalidArgumentError("Invalid RADIO image or tile grid size.");
  }
  const double aspect = static_cast<double>(width) / height;
  const double area = static_cast<double>(width) * height;
  const double half_tile = 0.5 * config.tile_size * config.tile_size;
  double best_error = std::numeric_limits<double>::infinity();
  RadioTileGrid best = {};
  // Each candidate occurs once, in (cols * rows, cols, rows) order.
  for (int n = config.min_tiles; n <= config.max_tiles; ++n) {
    for (int cols = 1; cols <= n; ++cols) {
      if (n % cols != 0) continue;
      const int rows = n / cols;
      const double error = std::abs(aspect - static_cast<double>(cols) / rows);
      if (error < best_error || (error == best_error && area > half_tile * n)) {
        best = {cols, rows, n};
        best_error = error;
      }
    }
  }
  if (config.use_thumbnail && best.num_tiles > 1) ++best.num_tiles;
  return best;
}

absl::StatusOr<RadioImage> PreprocessRadioImage(
    absl::string_view image_bytes, const ImagePreprocessor& decoder,
    const RadioImageConfig& config) {
  if (image_bytes.empty() || image_bytes.size() > kMaxInt) {
    return absl::InvalidArgumentError("Invalid encoded RADIO image size.");
  }
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(config.mean[c]) || !std::isfinite(config.std[c]) ||
        config.std[c] <= 0.0f) {
      return absl::InvalidArgumentError("Invalid RADIO normalization.");
    }
  }
  ABSL_ASSIGN_OR_RETURN(const DecodedImage image, decoder.Decode(image_bytes));
  ABSL_ASSIGN_OR_RETURN(const RadioTileGrid grid,
                        RadioSelectTileGrid(image.width, image.height, config));
  if (static_cast<uint64_t>(image.width) * image.height * 3 !=
      image.pixels.size()) {
    return absl::InternalError("Decoder returned inconsistent RGB dimensions.");
  }

  // Bound the float output, bicubic filter windows (up to 4 * input + 1
  // doubles), and the horizontal RGB intermediate before allocating.
  constexpr int kMaxOutputPixels = kMaxInt / (3 * sizeof(float));
  constexpr int kMaxInputEdge = kMaxInt / (5 * sizeof(double));
  const int side = config.tile_size;
  if (static_cast<int64_t>(side) * side > kMaxOutputPixels / grid.num_tiles ||
      image.width > kMaxInputEdge || image.height > kMaxInputEdge ||
      image.height > kMaxInt / 3 / grid.cols / side) {
    return absl::InvalidArgumentError("RADIO resize dimensions are too large.");
  }
  RadioImage result;
  result.num_tiles = grid.num_tiles;
  const int tile_elements = side * side * 3;
  result.images.resize(result.num_tiles * tile_elements);
  auto output = absl::MakeSpan(result.images);
  WriteGrid(image, grid.cols, grid.rows, config, output);
  if (grid.num_tiles > grid.cols * grid.rows) {
    WriteGrid(image, 1, 1, config, output.last(tile_elements));
  }
  return result;
}

absl::StatusOr<int> RadioTokensPerTile(const RadioImageConfig& config) {
  if (config.tile_size <= 0 || config.patch_size <= 0 ||
      !(config.downsample_ratio > 0.0 && config.downsample_ratio <= 1.0)) {
    return absl::InvalidArgumentError("Invalid RADIO patch geometry.");
  }
  const int patches = config.tile_size / config.patch_size;
  const double tokens = static_cast<double>(patches) * patches *
                        (config.downsample_ratio * config.downsample_ratio);
  if (tokens < 1.0 || tokens > kMaxInt) {
    return absl::InvalidArgumentError("Invalid RADIO token count per tile.");
  }
  return static_cast<int>(tokens);
}

absl::StatusOr<std::vector<int32_t>> RadioExpandImageTokens(
    int num_tiles, const RadioImageConfig& config) {
  if (config.start_token_id.value_or(-1) < 0 ||
      config.context_token_id.value_or(-1) < 0 ||
      config.end_token_id.value_or(-1) < 0) {
    return absl::InvalidArgumentError("RADIO requires nonnegative token ids.");
  }
  ABSL_ASSIGN_OR_RETURN(const int per_tile, RadioTokensPerTile(config));
  constexpr int kMaxIds = kMaxInt / sizeof(int32_t);
  if (num_tiles <= 0 || num_tiles > (kMaxIds - 2) / per_tile) {
    return absl::InvalidArgumentError("Invalid RADIO token sequence length.");
  }
  std::vector<int32_t> ids(num_tiles * per_tile + 2, *config.context_token_id);
  ids.front() = *config.start_token_id;
  ids.back() = *config.end_token_id;
  return ids;
}

absl::StatusOr<int> RadioRetainedVideoTokens(int tokens_per_frame,
                                             int num_frames,
                                             double pruning_rate) {
  if (tokens_per_frame <= 0 || num_frames <= 0 ||
      tokens_per_frame > kMaxInt / num_frames ||
      !(pruning_rate >= 0.0 && pruning_rate <= 1.0)) {
    return absl::InvalidArgumentError("Invalid video size or pruning rate.");
  }
  const int total = tokens_per_frame * num_frames;
  const int retained = static_cast<int>(total * (1 - pruning_rate));
  return std::max(tokens_per_frame, retained);
}

absl::StatusOr<std::vector<uint8_t>> RadioVideoRetentionMask(
    absl::Span<const float> features, int tokens_per_frame, int num_frames,
    int embedding_dim, double pruning_rate) {
  ABSL_ASSIGN_OR_RETURN(
      const int keep,
      RadioRetainedVideoTokens(tokens_per_frame, num_frames, pruning_rate));
  const int total = tokens_per_frame * num_frames;
  if (embedding_dim <= 0 ||
      static_cast<uint64_t>(total) * embedding_dim != features.size()) {
    return absl::InvalidArgumentError("Invalid RADIO video feature shape.");
  }
  if (keep == total) return std::vector<uint8_t>(total, 1);
  std::vector<uint8_t> mask(total, 0);
  std::fill_n(mask.begin(), tokens_per_frame, 1);
  if (keep == tokens_per_frame) return mask;

  // Select by decreasing change, then increasing index for stable ties. Only
  // the selected set matters: consuming the mask preserves temporal order.
  std::vector<std::pair<double, int>> ranked;
  if (static_cast<size_t>(total - tokens_per_frame) > ranked.max_size()) {
    return absl::InvalidArgumentError("Too many RADIO video features.");
  }
  ranked.reserve(total - tokens_per_frame);
  for (int i = tokens_per_frame; i < total; ++i) {
    const size_t offset = static_cast<size_t>(i) * embedding_dim;
    const size_t previous =
        static_cast<size_t>(i - tokens_per_frame) * embedding_dim;
    const double change =
        CosineChange(features.subspan(previous, embedding_dim),
                     features.subspan(offset, embedding_dim));
    if (!std::isfinite(change)) {
      return absl::InvalidArgumentError("Nonfinite RADIO video features.");
    }
    ranked.emplace_back(-change, i);
  }
  const int remaining = keep - tokens_per_frame;
  std::nth_element(ranked.begin(), ranked.begin() + remaining, ranked.end());
  for (int i = 0; i < remaining; ++i) mask[ranked[i].second] = 1;
  return mask;
}

}  // namespace litert::lm
