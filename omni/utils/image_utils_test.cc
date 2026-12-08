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

#include "omni/utils/image_utils.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "omni/testing/test_bundle_utils.h"
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::Pointwise;

TEST(ImageUtilsTest, DecodeImageInputToRgbHandlesRawAndEncodedAndRejectsBad) {
  std::vector<uint8_t> storage;

  // Raw RGB888 is zero-copy.
  const std::vector<uint8_t> rgb = {10, 20, 30, 40, 50, 60};
  ASSERT_OK_AND_ASSIGN(
      RgbImageView rgb_view,
      DecodeImageInputToRgb(rgb, /*width=*/2, /*height=*/1, /*channels=*/3,
                            /*preprocessor=*/nullptr, storage));
  EXPECT_EQ(rgb_view.pixels.data(), rgb.data());
  EXPECT_EQ(rgb_view.width, 2);
  EXPECT_EQ(rgb_view.height, 1);

  // Raw RGBA drops alpha.
  const std::vector<uint8_t> rgba = {1, 2, 3, 255, 4, 5, 6, 0};
  ASSERT_OK_AND_ASSIGN(RgbImageView rgba_view,
                       DecodeImageInputToRgb(rgba, 2, 1, 4, nullptr, storage));
  EXPECT_THAT(rgba_view.pixels, ElementsAre(1, 2, 3, 4, 5, 6));

  // Raw grayscale expands to 3 identical channels.
  const std::vector<uint8_t> gray = {77, 88};
  ASSERT_OK_AND_ASSIGN(RgbImageView gray_view,
                       DecodeImageInputToRgb(gray, 2, 1, 1, nullptr, storage));
  EXPECT_THAT(gray_view.pixels, ElementsAre(77, 77, 77, 88, 88, 88));

  // Encoded PNG decoding works when preprocessor is supplied.
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> png_bytes,
                       EncodePngBytes(rgb, 2, 1, 3));
  EXPECT_THAT(DecodeImageInputToRgb(png_bytes, 0, 0, 0, nullptr, storage),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  std::unique_ptr<lm::ImagePreprocessor> preproc =
      lm::ImagePreprocessor::Create();
  ASSERT_NE(preproc, nullptr);
  ASSERT_OK_AND_ASSIGN(
      RgbImageView decoded_view,
      DecodeImageInputToRgb(png_bytes, 0, 0, 0, preproc.get(), storage));
  EXPECT_EQ(decoded_view.width, 2);
  EXPECT_EQ(decoded_view.height, 1);
  EXPECT_THAT(decoded_view.pixels, ElementsAre(10, 20, 30, 40, 50, 60));

  // Dimension / channel / empty / overflow / corrupt-encoded guards.
  EXPECT_THAT(DecodeImageInputToRgb({}, 2, 1, 3, nullptr, storage),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(DecodeImageInputToRgb(rgb, 1000000, 1000000, 4, nullptr, storage),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(DecodeImageInputToRgb(rgb, 2, 0, 3, nullptr, storage),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(DecodeImageInputToRgb(rgb, 0, 2, 3, nullptr, storage),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(DecodeImageInputToRgb(rgb, -1, 1, 3, nullptr, storage),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(DecodeImageInputToRgb(rgb, 2, 1, 2, nullptr, storage),
              StatusIs(absl::StatusCode::kInvalidArgument));
  const std::vector<uint8_t> corrupt_png = {0x00, 0x01, 0x02, 0x03};
  EXPECT_FALSE(
      DecodeImageInputToRgb(corrupt_png, 0, 0, 0, preproc.get(), storage).ok());
}

TEST(ImageUtilsTest, PilResizeBilinearAndResizeAndPadSquareRgb) {
  // Constant image stays constant through Pillow bilinear resampling.
  const std::vector<uint8_t> solid(4 * 2 * 3, 200);
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> resized,
                       PilResizeBilinearRgb(solid, 4, 2, 2, 1));
  EXPECT_THAT(resized, ElementsAre(200, 200, 200, 200, 200, 200));

  // Identity size copies directly.
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> same,
                       PilResizeBilinearRgb(solid, 4, 2, 4, 2));
  EXPECT_EQ(same, solid);

  // Invalid source and target dimensions / byte counts rejected cleanly.
  EXPECT_THAT(PilResizeBilinearRgb(solid, 0, 2, 2, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PilResizeBilinearRgb(solid, 4, 2, 0, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PilResizeBilinearRgb(solid, 4, 2, 2, 0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PilResizeBilinearRgb(solid, 4, 3, 2, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PilResizeBilinearRgb(solid, 4, 2, kMaxResampleDimension + 1, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Landscape aspect-preserving square pad places 4x2 -> 4x2 inside 4x4 canvas
  // padded with 127 at top/bottom rows.
  ASSERT_OK_AND_ASSIGN(
      std::vector<uint8_t> square,
      ResizeAndPadSquareRgb(solid, /*src_w=*/4, /*src_h=*/2, /*target_size=*/4,
                            /*pad_value=*/127));
  EXPECT_EQ(square.size(), 4u * 4u * 3u);
  EXPECT_EQ(square[0], 127);
  EXPECT_EQ(square[4 * 3], 200);
  EXPECT_EQ(square[3 * 4 * 3], 127);

  // Portrait aspect-preserving square pad places 2x4 -> 2x4 inside 4x4 canvas
  // padded with 64 at left/right columns.
  const std::vector<uint8_t> portrait(2 * 4 * 3, 180);
  ASSERT_OK_AND_ASSIGN(
      std::vector<uint8_t> portrait_square,
      ResizeAndPadSquareRgb(portrait, /*src_w=*/2, /*src_h=*/4,
                            /*target_size=*/4, /*pad_value=*/64));
  EXPECT_EQ(portrait_square.size(), 4u * 4u * 3u);
  // Row 0: col 0 is padded (64), cols 1-2 are image (180), col 3 is padded
  // (64).
  EXPECT_EQ(portrait_square[0], 64);
  EXPECT_EQ(portrait_square[1 * 3], 180);
  EXPECT_EQ(portrait_square[2 * 3], 180);
  EXPECT_EQ(portrait_square[3 * 3], 64);

  // `min_resized_dim` clamps extreme aspect ratios cleanly.
  const std::vector<uint8_t> wide_strip(100 * 1 * 3, 220);
  ASSERT_OK_AND_ASSIGN(
      std::vector<uint8_t> clamped_square,
      ResizeAndPadSquareRgb(wide_strip, /*src_w=*/100, /*src_h=*/1,
                            /*target_size=*/4, /*pad_value=*/10,
                            /*min_resized_dim=*/2));
  EXPECT_EQ(clamped_square[0], 10);
  EXPECT_EQ(clamped_square[1 * 4 * 3], 220);
  EXPECT_EQ(clamped_square[2 * 4 * 3], 220);
  EXPECT_EQ(clamped_square[3 * 4 * 3], 10);

  // Invalid ResizeAndPadSquareRgb arguments rejected cleanly.
  EXPECT_THAT(ResizeAndPadSquareRgb(solid, 4, 2, /*target_size=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResizeAndPadSquareRgb(solid, 4, 2, kMaxResampleDimension + 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResizeAndPadSquareRgb(solid, 4, 3, /*target_size=*/4),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ImageUtilsTest, PilResizeBilinearExtremeDownsamplingDoesNotOverflow) {
  constexpr int kLargeDim = 10000;
  const std::vector<uint8_t> max_pixels(kLargeDim * 3, 255);

  // Extreme horizontal downsampling (10000x1 -> 1x1).
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> horiz_down,
                       PilResizeBilinearRgb(max_pixels, /*src_w=*/kLargeDim,
                                            /*src_h=*/1, /*dst_w=*/1,
                                            /*dst_h=*/1));
  EXPECT_THAT(horiz_down, ElementsAre(255, 255, 255));

  // Extreme vertical downsampling (1x10000 -> 1x1).
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> vert_down,
                       PilResizeBilinearRgb(max_pixels, /*src_w=*/1,
                                            /*src_h=*/kLargeDim, /*dst_w=*/1,
                                            /*dst_h=*/1));
  EXPECT_THAT(vert_down, ElementsAre(255, 255, 255));
}

TEST(ImageUtilsTest, NormalizeRgbToNchwAndHwc) {
  const std::vector<uint8_t> rgb = {0, 255, 0, 255, 0, 255};
  ASSERT_OK_AND_ASSIGN(std::vector<float> nchw,
                       NormalizeRgbToNchw(rgb, /*width=*/2, /*height=*/1));
  EXPECT_THAT(nchw, Pointwise(FloatNear(1e-5f),
                              {-1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f}));

  ASSERT_OK_AND_ASSIGN(std::vector<float> hwc,
                       NormalizeRgbToHwc(rgb, /*width=*/2, /*height=*/1));
  EXPECT_THAT(hwc, Pointwise(FloatNear(1e-5f),
                             {-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f}));

  // Error paths: zero/non-finite std, wrong byte count, non-positive dims, and
  // pixel count overflow.
  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  const float kInf = std::numeric_limits<float>::infinity();
  EXPECT_THAT(
      NormalizeRgbToNchw(rgb, 2, 1, {0.5f, 0.5f, 0.5f}, {0.0f, 0.5f, 0.5f}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      NormalizeRgbToNchw(rgb, 2, 1, {0.5f, 0.5f, 0.5f}, {kNaN, 0.5f, 0.5f}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(NormalizeRgbToNchw(rgb, 0, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(NormalizeRgbToNchw(rgb, 3, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(NormalizeRgbToNchw(rgb, 2000000000, 2000000000),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      NormalizeRgbToHwc(rgb, 2, 1, {0.5f, 0.5f, 0.5f}, {0.0f, 0.5f, 0.5f}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      NormalizeRgbToHwc(rgb, 2, 1, {0.5f, 0.5f, 0.5f}, {0.5f, kInf, 0.5f}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(NormalizeRgbToHwc(rgb, 3, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni
