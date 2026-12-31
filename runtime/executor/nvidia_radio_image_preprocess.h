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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_RADIO_IMAGE_PREPROCESS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_RADIO_IMAGE_PREPROCESS_H_

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/components/preprocessor/image_preprocessor.h"

// This code is backend-neutral. It sits in a file that the owner of NVIDIA's
// backend maintains because the bundles that carry this vision front end run on
// NVIDIA's backend today. Its symbols do not name NVIDIA, so that the file can
// move without a change of code.
namespace litert::lm {

struct RadioImageConfig {
  int tile_size = 512;
  int patch_size = 16;
  double downsample_ratio = 0.5;
  // Grid bounds (1 to 1024), excluding the optional thumbnail. Set both to
  // 1 for a fixed-size encoder.
  int min_tiles = 1;
  int max_tiles = 12;
  bool use_thumbnail = true;
  std::array<float, 3> mean = {0.48145466f, 0.4578275f, 0.40821073f};
  std::array<float, 3> std = {0.26862954f, 0.26130258f, 0.27577711f};
  // Bundle-specific ids, needed only by RadioExpandImageTokens.
  std::optional<int32_t> start_token_id;
  std::optional<int32_t> context_token_id;
  std::optional<int32_t> end_token_id;
  // Fraction of projected video tokens to drop. Never applied to stills.
  double video_pruning_rate = 0.0;
};

struct RadioTileGrid {
  int cols;
  int rows;
  int num_tiles;  // Includes the optional thumbnail.
};

// Chooses the closest aspect ratio. For equal errors a larger grid wins only
// if the image covers more than half of that grid's pixel area.
absl::StatusOr<RadioTileGrid> RadioSelectTileGrid(
    int width, int height, const RadioImageConfig& config = {});

struct RadioImage {
  int num_tiles = 0;
  // Normalized RGB [num_tiles, tile_size, tile_size, 3], row-major tiles,
  // followed by the original image's thumbnail if requested and not redundant.
  std::vector<float> images;
};

// Decodes once and uses PilResizeBicubicRgb for antialiased resampling.
// Unlike the floating-point reference, this rounds and clips to uint8 between
// passes and before normalization, so results need not be bit-identical.
absl::StatusOr<RadioImage> PreprocessRadioImage(
    absl::string_view image_bytes, const ImagePreprocessor& decoder,
    const RadioImageConfig& config = {});

// Number of context tokens per tile after patchification and downsampling.
absl::StatusOr<int> RadioTokensPerTile(const RadioImageConfig& config = {});

// Wraps all tiles, including the thumbnail, in a single start/end pair.
absl::StatusOr<std::vector<int32_t>> RadioExpandImageTokens(
    int num_tiles, const RadioImageConfig& config);

// Counts tokens after pruning, always keeping at least the first frame.
absl::StatusOr<int> RadioRetainedVideoTokens(int tokens_per_frame,
                                             int num_frames,
                                             double pruning_rate);

// For projected [num_frames, tokens_per_frame, embedding_dim] features, returns
// a flat mask (1 = keep) in original token order. Keeps frame zero, then the
// largest same-position cosine changes from the previous frame, globally.
// Ties favor earlier tokens. A frame may represent a temporal patch.
absl::StatusOr<std::vector<uint8_t>> RadioVideoRetentionMask(
    absl::Span<const float> features, int tokens_per_frame, int num_frames,
    int embedding_dim, double pruning_rate);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_RADIO_IMAGE_PREPROCESS_H_
