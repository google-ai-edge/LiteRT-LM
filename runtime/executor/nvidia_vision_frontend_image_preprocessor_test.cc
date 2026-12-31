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

#include "runtime/executor/nvidia_vision_frontend_image_preprocessor.h"

#include <cstdint>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "runtime/executor/nvidia_pixtral_image_preprocess.h"
#include "runtime/executor/nvidia_radio_image_preprocess.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "support/util/io_types.h"

namespace litert::lm {
namespace {

using ::litert::support::InputImage;
using ::testing::ElementsAre;
using ::testing::Key;
using ::testing::Lt;
using ::testing::UnorderedElementsAre;
using ::testing::litert::IsOkAndHolds;
using ::testing::status::StatusIs;

// A 4x2 uncompressed BMP: two black columns followed by two red columns.
// The little-endian header fields here only need their low byte set.
std::string TwoTileBmp() {
  std::string header(54, '\0');
  header[0] = 'B';
  header[1] = 'M';
  header[2] = 78;   // File size: 54-byte header plus two 12-byte rows.
  header[10] = 54;  // Pixel offset.
  header[14] = 40;  // DIB header size.
  header[18] = 4;   // Width.
  header[22] = 2;   // Height.
  header[26] = 1;   // Planes.
  header[28] = 24;  // Bits per pixel.
  header[34] = 24;  // Pixel bytes.
  std::string row(12, '\0');
  row[8] = row[11] = static_cast<char>(255);  // BGR pixel order.
  return header + row + row;
}

TEST(PixtralImagePreprocessorTest, MapsFeaturesButPreservesRowAndEndIds) {
  PixtralImageConfig config;
  config.patch_size = 1;
  config.spatial_merge_size = 1;
  config.image_token_id = 41;
  config.image_break_token_id = 42;
  config.image_end_token_id = 43;
  PixtralImagePreprocessor processor(config, ImagePreprocessor::Create());

  ASSERT_OK_AND_ASSIGN(auto image,
                       processor.Preprocess(InputImage(TwoTileBmp()), {}));

  ASSERT_OK_AND_ASSIGN(const auto* map, image.GetPreprocessedImageTensorMap());
  ASSERT_THAT(*map, UnorderedElementsAre(Key("images"), Key("valid_grid"),
                                         Key("token_layout")));
  EXPECT_THAT(map->at("images").TensorType(),
              IsOkAndHolds(MakeRankedTensorType<float>({1, 2, 4, 3})));
  EXPECT_THAT(map->at("valid_grid").TensorType(),
              IsOkAndHolds(MakeRankedTensorType<int32_t>({2})));
  EXPECT_THAT(CopyFromTensorBuffer<int32_t>(map->at("valid_grid")),
              IsOkAndHolds(ElementsAre(2, 4)));
  EXPECT_THAT(map->at("token_layout").TensorType(),
              IsOkAndHolds(MakeRankedTensorType<int32_t>({10})));
  EXPECT_THAT(
      CopyFromTensorBuffer<int32_t>(map->at("token_layout")),
      IsOkAndHolds(ElementsAre(-1, -1, -1, -1, 42, -1, -1, -1, -1, 43)));
}

TEST(PixtralImagePreprocessorTest, MaskAndLayoutUseDifferentGridsWhenPadded) {
  PixtralImageConfig config;
  config.patch_size = 1;
  config.spatial_merge_size = 2;
  config.buckets = {{2, 6}};
  config.bucket_policy = PixtralBucketPolicy::kPad;
  PixtralImagePreprocessor processor(config, ImagePreprocessor::Create());

  ASSERT_OK_AND_ASSIGN(auto image,
                       processor.Preprocess(InputImage(TwoTileBmp()), {}));

  ASSERT_OK_AND_ASSIGN(const auto* map, image.GetPreprocessedImageTensorMap());
  ASSERT_THAT(*map, UnorderedElementsAre(Key("images"), Key("valid_grid"),
                                         Key("token_layout"),
                                         Key("patch_attention_mask")));
  EXPECT_THAT(map->at("images").TensorType(),
              IsOkAndHolds(MakeRankedTensorType<float>({1, 2, 6, 3})));
  // The encoder sees two padded columns in each row of six patches.
  EXPECT_THAT(map->at("patch_attention_mask").TensorType(),
              IsOkAndHolds(MakeRankedTensorType<float>({12})));
  EXPECT_THAT(CopyFromTensorBuffer<float>(map->at("patch_attention_mask")),
              IsOkAndHolds(ElementsAre(0, 0, 0, 0, Lt(0), Lt(0), 0, 0, 0, 0,
                                       Lt(0), Lt(0))));
  // Only the two valid merged features and the end ID reach the prompt.
  EXPECT_THAT(CopyFromTensorBuffer<int32_t>(map->at("valid_grid")),
              IsOkAndHolds(ElementsAre(1, 2)));
  EXPECT_THAT(CopyFromTensorBuffer<int32_t>(map->at("token_layout")),
              IsOkAndHolds(ElementsAre(-1, -1, 13)));
}

TEST(RadioImagePreprocessorTest, BatchesTilesAndThumbnailWithoutTextTokens) {
  RadioImageConfig config;
  config.tile_size = 2;
  config.patch_size = 1;
  config.max_tiles = 2;
  config.use_thumbnail = true;
  config.mean = {0, 0, 0};
  config.std = {1, 1, 1};
  RadioImagePreprocessor processor(config, ImagePreprocessor::Create());

  ASSERT_OK_AND_ASSIGN(auto image,
                       processor.Preprocess(InputImage(TwoTileBmp()), {}));

  ASSERT_OK_AND_ASSIGN(const auto* map, image.GetPreprocessedImageTensorMap());
  ASSERT_THAT(*map, ElementsAre(Key("images")));
  EXPECT_THAT(map->at("images").TensorType(),
              IsOkAndHolds(MakeRankedTensorType<float>({3, 2, 2, 3})));
  LITERT_ASSERT_OK_AND_ASSIGN(auto pixels,
                              CopyFromTensorBuffer<float>(map->at("images")));
  ASSERT_EQ(pixels.size(), 36);
  // Each tile is 12 floats. The first pixels are black and red, respectively.
  EXPECT_FLOAT_EQ(pixels[0], 0.0f);
  EXPECT_FLOAT_EQ(pixels[12], 1.0f);
  EXPECT_FLOAT_EQ(pixels[13], 0.0f);
  EXPECT_FLOAT_EQ(pixels[14], 0.0f);
}

TEST(PixtralImagePreprocessorTest, PreservesPreprocessedMapWithoutDecoder) {
  PixtralImagePreprocessor encoder({}, ImagePreprocessor::Create());
  ASSERT_OK_AND_ASSIGN(auto image,
                       encoder.Preprocess(InputImage(TwoTileBmp()), {}));
  PixtralImagePreprocessor passthrough({}, /*decoder=*/nullptr);

  // Replace the original image so the returned map must own its references.
  ASSERT_OK_AND_ASSIGN(image, passthrough.Preprocess(image, {}));

  ASSERT_OK_AND_ASSIGN(const auto* map, image.GetPreprocessedImageTensorMap());
  ASSERT_THAT(*map, UnorderedElementsAre(Key("images"), Key("valid_grid"),
                                         Key("token_layout")));
  EXPECT_THAT(CopyFromTensorBuffer<int32_t>(map->at("token_layout")),
              IsOkAndHolds(ElementsAre(-1, 13)));
}

TEST(RadioImagePreprocessorTest, EncodedInputRequiresDecoder) {
  RadioImagePreprocessor processor({}, /*decoder=*/nullptr);

  EXPECT_THAT(processor.Preprocess(InputImage(TwoTileBmp()), {}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(PixtralImagePreprocessorTest, PropagatesDecodeFailure) {
  PixtralImagePreprocessor processor({}, ImagePreprocessor::Create());

  EXPECT_THAT(processor.Preprocess(InputImage("not an image"), {}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::lm
