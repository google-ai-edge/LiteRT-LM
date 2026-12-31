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

#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::ElementsAre;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

// Supply synthetic RGB pixels without tying the tests to an image codec.
class RgbDecoder : public ImagePreprocessor {
 public:
  RgbDecoder(int width, int height, std::vector<uint8_t> pixels)
      : image_{std::move(pixels), width, height} {}

  absl::StatusOr<DecodedImage> Decode(absl::string_view bytes) const override {
    if (bytes != "rgb") return absl::InvalidArgumentError("Not RGB.");
    return image_;
  }

 private:
  DecodedImage image_;
};

struct GridCase {
  int width;
  int height;
  int cols;
  int rows;
  int with_thumbnail;
};

class RadioGridTest : public ::testing::TestWithParam<GridCase> {};

TEST_P(RadioGridTest, ThumbnailIsOutsideTheGridBudget) {
  const auto& test = GetParam();
  RadioImageConfig config;
  const auto with = RadioSelectTileGrid(test.width, test.height, config);
  config.use_thumbnail = false;
  const auto without = RadioSelectTileGrid(test.width, test.height, config);

  ASSERT_OK(with);
  ASSERT_OK(without);
  EXPECT_EQ(with->cols, test.cols);
  EXPECT_EQ(with->rows, test.rows);
  EXPECT_EQ(with->num_tiles, test.with_thumbnail);
  EXPECT_EQ(without->cols, test.cols);
  EXPECT_EQ(without->rows, test.rows);
  EXPECT_EQ(without->num_tiles, test.cols * test.rows);
}

INSTANTIATE_TEST_SUITE_P(
    OriginalSize, RadioGridTest,
    ::testing::Values(GridCase{512, 512, 1, 1, 1}, GridCase{1024, 512, 2, 1, 3},
                      // 3x3 is the largest exact square under 12 tiles.
                      GridCase{2048, 2048, 3, 3, 10},
                      GridCase{800, 600, 4, 3, 13}),
    [](const ::testing::TestParamInfo<GridCase>& info) {
      return ::testing::PrintToString(info.param.width) + "x" +
             ::testing::PrintToString(info.param.height);
    });

TEST(RadioImagePreprocessTest, EqualErrorRequiresStrictlyMoreThanHalfTheArea) {
  RadioImageConfig config;
  config.tile_size = 6;
  config.max_tiles = 4;
  // 1x1 and 2x2 have the same aspect. 8 * 9 == 0.5 * 6^2 * 4.
  const auto equal = RadioSelectTileGrid(8, 9, config);
  const auto larger = RadioSelectTileGrid(9, 9, config);
  ASSERT_OK(equal);
  ASSERT_OK(larger);
  EXPECT_EQ(equal->cols, 1);
  EXPECT_EQ(larger->cols, 2);
}

TEST(RadioImagePreprocessTest, BreaksTiesInColumnOrderWithinTheSameArea) {
  RadioImageConfig config;
  config.min_tiles = 2;
  config.max_tiles = 2;
  // Aspect 1.25 is halfway between 1x2 and 2x1. At small area the first
  // candidate (smaller column count) wins; at large area the last one wins.
  const auto small = RadioSelectTileGrid(5, 4, config);
  const auto large = RadioSelectTileGrid(1000, 800, config);
  ASSERT_OK(small);
  ASSERT_OK(large);
  EXPECT_EQ(small->cols, 1);
  EXPECT_EQ(large->cols, 2);
}

TEST(RadioImagePreprocessTest, FixedTileNormalizesRgbEvenWithVideoPruning) {
  const RgbDecoder decoder(2, 1, {0, 64, 255, 0, 64, 255});
  RadioImageConfig config;
  config.max_tiles = 1;
  config.video_pruning_rate = 1.0;

  const auto image = PreprocessRadioImage("rgb", decoder, config);

  ASSERT_OK(image);
  EXPECT_EQ(image->num_tiles, 1);
  ASSERT_EQ(image->images.size(), 512 * 512 * 3);
  // (v / 255 - mean) / std, with v = 0, 64, 255 respectively.
  EXPECT_NEAR(image->images[0], -1.792263f, 1e-4f);
  EXPECT_NEAR(image->images[1], -0.791600f, 1e-4f);
  EXPECT_NEAR(image->images[2], 2.145897f, 1e-4f);
  EXPECT_NEAR(image->images.back(), 2.145897f, 1e-4f);
}

TEST(RadioImagePreprocessTest, PacksRowMajorTilesThenWholeImageThumbnail) {
  // Four quadrants: black, red, green, yellow.
  const RgbDecoder decoder(4, 4,
                           {
                               0, 0,   0, 0, 0,   0, 255, 0,   0, 255, 0,   0,
                               0, 0,   0, 0, 0,   0, 255, 0,   0, 255, 0,   0,
                               0, 255, 0, 0, 255, 0, 255, 255, 0, 255, 255, 0,
                               0, 255, 0, 0, 255, 0, 255, 255, 0, 255, 255, 0,
                           });
  RadioImageConfig config;
  config.tile_size = 2;
  config.patch_size = 1;
  config.mean = {0, 0, 0};
  config.std = {1, 1, 1};

  const auto image = PreprocessRadioImage("rgb", decoder, config);

  ASSERT_OK(image);
  EXPECT_EQ(image->num_tiles, 5);
  // Bicubic 4 -> 2 for [0,0,255,255] gives edge weights 10/121 and
  // 111/121; rounding the RGB values gives 21 and 234.
  constexpr float kLow = 21 / 255.0f;
  constexpr float kHigh = 234 / 255.0f;
  const std::vector<float> expected = {
      0, 0, 0, 0,    0,    0, 0,     0,    0, 0,    0,     0, 1,     0,     0,
      1, 0, 0, 1,    0,    0, 1,     0,    0, 0,    1,     0, 0,     1,     0,
      0, 1, 0, 0,    1,    0, 1,     1,    0, 1,    1,     0, 1,     1,     0,
      1, 1, 0, kLow, kLow, 0, kHigh, kLow, 0, kLow, kHigh, 0, kHigh, kHigh, 0,
  };
  EXPECT_EQ(image->images, expected);
}

TEST(RadioImagePreprocessTest, WrapsAllTilesOnceWithBundleIds) {
  RadioImageConfig config;
  config.start_token_id = 0;
  config.context_token_id = 7;
  config.end_token_id = 8;

  // (512 / 16)^2 * 0.5^2 = 256 tokens per tile, including the thumbnail.
  EXPECT_THAT(RadioTokensPerTile(config), IsOkAndHolds(256));
  const auto tokens = RadioExpandImageTokens(3, config);
  ASSERT_OK(tokens);
  std::vector<int32_t> expected(770, 7);  // 3 * 256 + start + end.
  expected.front() = 0;
  expected.back() = 8;
  EXPECT_EQ(*tokens, expected);
}

TEST(RadioImagePreprocessTest, RejectsTokenSequenceOverflow) {
  RadioImageConfig config;
  config.start_token_id = 0;
  config.context_token_id = 7;
  config.end_token_id = 8;
  EXPECT_THAT(RadioExpandImageTokens(std::numeric_limits<int>::max(), config),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(RadioImagePreprocessTest, RejectsInvalidGeometryAndNormalization) {
  const RgbDecoder decoder(1, 1, {0, 0, 0});
  RadioImageConfig config;
  config.min_tiles = 13;
  EXPECT_THAT(RadioSelectTileGrid(1, 1, config),
              StatusIs(absl::StatusCode::kInvalidArgument));
  config.min_tiles = 1;
  config.tile_size = std::numeric_limits<int>::max();
  EXPECT_THAT(PreprocessRadioImage("rgb", decoder, config),
              StatusIs(absl::StatusCode::kInvalidArgument));
  config.tile_size = 512;
  config.std[1] = 0;
  EXPECT_THAT(PreprocessRadioImage("rgb", decoder, config),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(RadioImagePreprocessTest, RejectsInconsistentDecoderOutput) {
  const RgbDecoder truncated(1, 1, {0, 0});
  EXPECT_THAT(PreprocessRadioImage("rgb", truncated),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(RadioImagePreprocessTest, RejectsMissingIdsAndInvalidPatchSize) {
  RadioImageConfig config;
  EXPECT_THAT(RadioExpandImageTokens(1, config),
              StatusIs(absl::StatusCode::kInvalidArgument));
  config.patch_size = 0;
  EXPECT_THAT(RadioTokensPerTile(config),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(RadioVideoTest, RetainedCountIsFlooredAndKeepsAtLeastOneFrame) {
  // max(K, floor(T * K * (1 - q))).
  EXPECT_THAT(RadioRetainedVideoTokens(4, 3, 0.5), IsOkAndHolds(6));
  EXPECT_THAT(RadioRetainedVideoTokens(4, 3, 0.9), IsOkAndHolds(4));
  EXPECT_THAT(RadioRetainedVideoTokens(256, 8, 0.75), IsOkAndHolds(512));
  EXPECT_THAT(RadioRetainedVideoTokens(4, 3, 0.0), IsOkAndHolds(12));
}

TEST(RadioVideoTest, RanksSamePositionChangesGloballyWithStableTies) {
  const float features[] = {
      1, 0, 1, 0,  1, 0,  // First frame: keep all.
      2, 0, 0, 1,  0, 1,  // Changes 0, 1, 1: take the first tie.
      2, 0, 0, -1, 0, 1,  // Changes 0, 2, 0 relative to the previous frame.
  };
  // floor(9 * 0.6) = 5: the first frame plus two changed tokens.
  EXPECT_THAT(RadioVideoRetentionMask(features, 3, 3, 2, 0.4),
              IsOkAndHolds(ElementsAre(1, 1, 1, 0, 1, 0, 0, 1, 0)));
}

TEST(RadioVideoTest, NeverDropsTokensFromTheFirstFrame) {
  const float features[] = {1, 0, 0, 1};
  EXPECT_THAT(RadioVideoRetentionMask(features, 2, 1, 2, 1.0),
              IsOkAndHolds(ElementsAre(1, 1)));
  EXPECT_THAT(RadioVideoRetentionMask(features, 2, 2, 1, 1.0),
              IsOkAndHolds(ElementsAre(1, 1, 0, 0)));
}

TEST(RadioVideoTest, RejectsBadRateOverflowAndInconsistentFeatureShape) {
  EXPECT_THAT(RadioRetainedVideoTokens(1, 1, -0.1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(RadioRetainedVideoTokens(2, std::numeric_limits<int>::max(), 0.5),
              StatusIs(absl::StatusCode::kInvalidArgument));
  const float features[] = {1, 0};
  EXPECT_THAT(RadioVideoRetentionMask(features, 2, 2, 1, 0.5),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::lm
