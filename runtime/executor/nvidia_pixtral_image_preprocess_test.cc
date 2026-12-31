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
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::ElementsAre;

class SolidDecoder : public ImagePreprocessor {
 public:
  SolidDecoder(int width, int height, uint8_t value)
      : image_{std::vector<uint8_t>(width * height * 3, value), width, height} {
  }

  absl::StatusOr<DecodedImage> Decode(absl::string_view) const override {
    return image_;
  }

 private:
  DecodedImage image_;
};

TEST(PixtralImagePreprocessTest, RoundsScaledDimensionsBeforeExpandingRows) {
  struct Case {
    int width, height, out_height, out_width, rows, cols, tokens;
  };
  // The merged patch edge is 14 * 2. For example, 2048x1536 scales to
  // 1024x768, then ceil(1024/28) = 37 and ceil(768/28) = 28.
  for (Case tc :
       {Case{1000, 700, 700, 1008, 25, 36, 925},
        Case{2048, 1536, 784, 1036, 28, 37, 1064}, Case{1, 1, 28, 28, 1, 1, 2},
        Case{3000, 10, 28, 1036, 1, 37, 38}}) {
    SCOPED_TRACE(tc.width);
    ASSERT_OK_AND_ASSIGN(auto target, PixtralTargetSize(tc.width, tc.height));
    EXPECT_EQ(target.height, tc.out_height);
    EXPECT_EQ(target.width, tc.out_width);
    ASSERT_OK_AND_ASSIGN(
        auto image,
        PreprocessPixtralImage("", SolidDecoder(tc.width, tc.height, 0)));
    EXPECT_EQ(image.height, tc.out_height);
    EXPECT_EQ(image.width, tc.out_width);
    EXPECT_EQ(image.valid_grid.rows, tc.rows);
    EXPECT_EQ(image.valid_grid.cols, tc.cols);
    ASSERT_OK_AND_ASSIGN(auto ids, PixtralExpandImageTokens(image.valid_grid));
    ASSERT_EQ(ids.size(), tc.tokens);
    EXPECT_EQ(std::count(ids.begin(), ids.end(), 10), tc.rows * tc.cols);
    EXPECT_EQ(std::count(ids.begin(), ids.end(), 12), tc.rows - 1);
    EXPECT_EQ(ids.back(), 13);
  }
}

TEST(PixtralImagePreprocessTest, ReplacesFinalBreakWithEnd) {
  ASSERT_OK_AND_ASSIGN(auto ids, PixtralExpandImageTokens({2, 3}));
  EXPECT_THAT(ids, ElementsAre(10, 10, 10, 12, 10, 10, 10, 13));
  ASSERT_OK_AND_ASSIGN(auto single, PixtralExpandImageTokens({1, 1}));
  EXPECT_THAT(single, ElementsAre(10, 13));
}

TEST(PixtralImagePreprocessTest, BicubicPreservesSolidColorsAndNormalizesRgb) {
  ASSERT_OK_AND_ASSIGN(auto black,
                       PreprocessPixtralImage("", SolidDecoder(3, 4, 0)));
  ASSERT_OK_AND_ASSIGN(auto white,
                       PreprocessPixtralImage("", SolidDecoder(4, 3, 255)));
  ASSERT_EQ(black.images.size(), 28 * 28 * 3);
  ASSERT_EQ(white.images.size(), 28 * 28 * 3);
  // -mean/std and (1-mean)/std for the three channels.
  constexpr float kBlack[] = {-1.7923f, -1.7521f, -1.4802f};
  constexpr float kWhite[] = {1.9303f, 2.0749f, 2.1459f};
  for (int i = 0; i < 28 * 28 * 3; ++i) {
    EXPECT_NEAR(black.images[i], kBlack[i % 3], 1e-4) << i;
    EXPECT_NEAR(white.images[i], kWhite[i % 3], 1e-4) << i;
  }
}

TEST(PixtralImagePreprocessTest, PadsPixelsAfterNormalizationAndMasksPatches) {
  SolidDecoder decoder(29, 13, 97);
  ASSERT_OK_AND_ASSIGN(auto plain, PreprocessPixtralImage("", decoder));
  PixtralImageConfig config;
  config.buckets = {{84, 56}, {56, 84}, {28, 28}};
  config.bucket_policy = PixtralBucketPolicy::kPad;
  ASSERT_OK_AND_ASSIGN(auto padded,
                       PreprocessPixtralImage("", decoder, config));
  ASSERT_EQ(padded.height, 56);
  ASSERT_EQ(padded.width, 84);
  EXPECT_EQ(padded.valid_grid.rows, 1);
  EXPECT_EQ(padded.valid_grid.cols, 2);
  ASSERT_EQ(padded.images.size(), 56 * 84 * 3);
  for (int y = 0; y < 56; ++y) {
    const int count = y < 28 ? 56 * 3 : 0;
    const float* row = padded.images.data() + y * 84 * 3;
    if (count != 0) {
      EXPECT_EQ(std::memcmp(row, plain.images.data() + y * count,
                            count * sizeof(float)),
                0)
          << y;
    }
    EXPECT_EQ(std::count(row + count, row + 84 * 3, 0.0f), 84 * 3 - count) << y;
  }
  // Pre-merge: 2x4 valid patches in the upper left of 4x6.
  constexpr float m = kPixtralMaskValue;
  EXPECT_LT(m, -1000.0f);
  EXPECT_THAT(padded.patch_attention_mask,
              ElementsAre(0, 0, 0, 0, m, m, 0, 0, 0, 0, m, m, m, m, m, m, m, m,
                          m, m, m, m, m, m));
}

TEST(PixtralImagePreprocessTest, ResizePrefersAspectThenAreaAndIsPadFallback) {
  PixtralImageConfig config;
  config.buckets = {{84, 84}, {28, 56}, {56, 112}};
  for (auto policy :
       {PixtralBucketPolicy::kResize, PixtralBucketPolicy::kPad}) {
    SCOPED_TRACE(static_cast<int>(policy));
    config.bucket_policy = policy;
    ASSERT_OK_AND_ASSIGN(
        auto image,
        PreprocessPixtralImage("", SolidDecoder(168, 84, 127), config));
    EXPECT_EQ(image.height, 56);
    EXPECT_EQ(image.width, 112);
    EXPECT_EQ(image.valid_grid.rows, 2);
    EXPECT_EQ(image.valid_grid.cols, 4);
    EXPECT_TRUE(image.patch_attention_mask.empty());
  }
}

TEST(PixtralImagePreprocessTest, RejectsInvalidSizesAndAmbiguousLayouts) {
  EXPECT_FALSE(PixtralTargetSize(0, 1).ok());
  PixtralImageConfig config;
  config.buckets = {{28, 42}};
  EXPECT_FALSE(PixtralSelectBucket({28, 28}, config).ok());
  config.patch_size = 0;
  EXPECT_FALSE(PixtralTargetSize(1, 1, config).ok());
  config.image_token_id = config.image_end_token_id;
  EXPECT_FALSE(PixtralExpandImageTokens({1, 1}, config).ok());
}

}  // namespace
}  // namespace litert::lm
