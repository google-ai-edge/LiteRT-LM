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

#include "support/preprocessor/image_preprocessor_utils.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "support/preprocessor/image_preprocessor.h"
#include "support/util/test_utils.h"  // NOLINT

namespace litert::support {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Pair;
using ::testing::status::StatusIs;

// Scalar reference converter: dst = src * scale[c] + offset[c].
class ScalarAffineConverter {
 public:
  ScalarAffineConverter(const std::vector<float>& scale,
                        const std::vector<float>& offset)
      : scale_(scale), offset_(offset) {}

  void operator()(const uint8_t* src, float* dst, size_t num_pixels) const {
    const size_t channels = scale_.size();
    for (size_t i = 0; i < num_pixels * channels; ++i) {
      dst[i] = static_cast<float>(src[i]) * scale_[i % channels] +
               offset_[i % channels];
    }
  }

 private:
  const std::vector<float>& scale_;
  const std::vector<float>& offset_;
};

TEST(GetAspectRatioPreservingSizeTest, SquareImageNoResize) {
  ImagePreprocessParameter::PatchifyConfig config;
  config.patch_width = 10;
  config.patch_height = 10;
  config.max_num_patches = 10000;
  config.pooling_kernel_size = 1;

  absl::StatusOr<std::pair<int, int>> result =
      GetAspectRatioPreservingSize(1000, 1000, config);
  ASSERT_TRUE(result.ok());
  EXPECT_THAT(result.value(), Pair(1000, 1000));
}

TEST(GetAspectRatioPreservingSizeTest, RectangularImageDownscale) {
  ImagePreprocessParameter::PatchifyConfig config;
  config.patch_width = 14;
  config.patch_height = 14;
  config.max_num_patches = 256;
  config.pooling_kernel_size = 2;

  absl::StatusOr<std::pair<int, int>> result =
      GetAspectRatioPreservingSize(1600, 900, config);
  ASSERT_TRUE(result.ok());
  // target_height, target_width
  EXPECT_THAT(result.value(), Pair(168, 280));
}

TEST(GetAspectRatioPreservingSizeTest, InvalidPatchSize) {
  ImagePreprocessParameter::PatchifyConfig config;
  config.patch_width = 14;
  config.patch_height = 16;
  config.max_num_patches = 256;
  config.pooling_kernel_size = 2;

  absl::StatusOr<std::pair<int, int>> result =
      GetAspectRatioPreservingSize(1600, 900, config);
  EXPECT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(result.status().message(),
              HasSubstr("Patch width must be equal to patch height"));
}

TEST(GetAspectRatioPreservingSizeTest, ZeroTargetHeightAdjusted) {
  ImagePreprocessParameter::PatchifyConfig config;
  config.patch_width = 14;
  config.patch_height = 14;
  config.max_num_patches = 256;
  config.pooling_kernel_size = 2;

  // width = 1000, height = 10 -> ideal width and height will result in height <
  // 28
  absl::StatusOr<std::pair<int, int>> result =
      GetAspectRatioPreservingSize(1000, 10, config);
  ASSERT_TRUE(result.ok());
  EXPECT_THAT(result.value(), Pair(28, 1792));
}

TEST(GetAspectRatioPreservingSizeTest, ZeroTargetWidthAdjusted) {
  ImagePreprocessParameter::PatchifyConfig config;
  config.patch_width = 14;
  config.patch_height = 14;
  config.max_num_patches = 256;
  config.pooling_kernel_size = 2;

  // width = 10, height = 1000 -> ideal width and height will result in width <
  // 28
  absl::StatusOr<std::pair<int, int>> result =
      GetAspectRatioPreservingSize(10, 1000, config);
  ASSERT_TRUE(result.ok());
  EXPECT_THAT(result.value(), Pair(1792, 28));
}

TEST(GetAspectRatioPreservingSizeTest, ZeroByZeroImageError) {
  ImagePreprocessParameter::PatchifyConfig config;
  config.patch_width = 14;
  config.patch_height = 14;
  config.max_num_patches = 1;
  config.pooling_kernel_size = 2;

  // With max_num_patches=1, factor=14. ideal width/height = 14.
  // floor(14 / 28) = 0.
  absl::StatusOr<std::pair<int, int>> result =
      GetAspectRatioPreservingSize(1, 1, config);
  EXPECT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(result.status().message(),
              HasSubstr("Attempting to resize to a 0 x 0 image."));
}

TEST(GetAspectRatioPreservingSizeTest, ZeroHeightOrWidthError) {
  ImagePreprocessParameter::PatchifyConfig config;
  config.patch_width = 16;
  config.patch_height = 16;
  config.max_num_patches = 1;
  config.pooling_kernel_size = 1;

  absl::StatusOr<std::pair<int, int>> result =
      GetAspectRatioPreservingSize(1, 0, config);
  EXPECT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(result.status().message(),
              HasSubstr("Input image has zero width or height."));

  result = GetAspectRatioPreservingSize(0, 1, config);
  EXPECT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(result.status().message(),
              HasSubstr("Input image has zero width or height."));
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageSuccess) {
  // Input image: 2x2 patches of 2x2 pixels, 3 channels (RGB)
  // Total height = 4, width = 4, channels = 3.
  // Total size = 4 * 4 * 3 = 48 elements.
  std::vector<float> image_data(48);
  for (int i = 0; i < 48; ++i) {
    image_data[i] = static_cast<float>(i);
  }

  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 4, 4, 3});
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1});

  ASSERT_OK_AND_ASSIGN(auto preprocessed_image,
                       PatchifyImage(image_data, parameter));

  ASSERT_TRUE(preprocessed_image.IsTensorBufferMap());
  ASSERT_OK_AND_ASSIGN(auto tensor_map,
                       preprocessed_image.GetPreprocessedImageTensorMap());
  ASSERT_NE(tensor_map, nullptr);
  EXPECT_TRUE(tensor_map->contains("images"));
  EXPECT_TRUE(tensor_map->contains("positions_xy"));

  const auto& images_tensor = tensor_map->at("images");
  auto images_tensor_type = images_tensor.TensorType();
  ASSERT_TRUE(images_tensor_type.HasValue());
  EXPECT_THAT(images_tensor_type.Value().Layout().Dimensions(),
              ElementsAre(1, 4, 12));

  const auto& positions_tensor = tensor_map->at("positions_xy");
  auto positions_tensor_type = positions_tensor.TensorType();
  ASSERT_TRUE(positions_tensor_type.HasValue());
  EXPECT_THAT(positions_tensor_type.Value().Layout().Dimensions(),
              ElementsAre(1, 4, 2));

  // Verify positions.
  auto positions_lock = ::litert::TensorBufferScopedLock::Create(
      positions_tensor, ::litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(positions_lock.HasValue());
  const int32_t* positions_ptr =
      reinterpret_cast<const int32_t*>(positions_lock->second);
  EXPECT_EQ(positions_ptr[0], 0);
  EXPECT_EQ(positions_ptr[1], 0);
  EXPECT_EQ(positions_ptr[2], 1);
  EXPECT_EQ(positions_ptr[3], 0);
  EXPECT_EQ(positions_ptr[4], 0);
  EXPECT_EQ(positions_ptr[5], 1);
  EXPECT_EQ(positions_ptr[6], 1);
  EXPECT_EQ(positions_ptr[7], 1);

  // Verify image values.
  auto images_lock = ::litert::TensorBufferScopedLock::Create(
      images_tensor, ::litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(images_lock.HasValue());
  const float* data = reinterpret_cast<const float*>(images_lock->second);

  // Patch 0 should contain: 0,1,2, 3,4,5, 12,13,14, 15,16,17.
  EXPECT_EQ(data[0], 0.0f);
  EXPECT_EQ(data[1], 1.0f);
  EXPECT_EQ(data[2], 2.0f);
  EXPECT_EQ(data[3], 3.0f);
  EXPECT_EQ(data[4], 4.0f);
  EXPECT_EQ(data[5], 5.0f);
  EXPECT_EQ(data[6], 12.0f);
  EXPECT_EQ(data[7], 13.0f);
  EXPECT_EQ(data[8], 14.0f);
  EXPECT_EQ(data[9], 15.0f);
  EXPECT_EQ(data[10], 16.0f);
  EXPECT_EQ(data[11], 17.0f);

  // Patch 1:
  // P02 (3 elements) -> data[12, 13, 14] -> 6, 7, 8
  // P03 (3 elements) -> data[15, 16, 17] -> 9, 10, 11
  // P12 (3 elements) -> data[18, 19, 20] -> 18, 19, 20
  // P13 (3 elements) -> data[21, 22, 23] -> 21, 22, 23
  EXPECT_EQ(data[12], 6.0f);
  EXPECT_EQ(data[13], 7.0f);
  EXPECT_EQ(data[14], 8.0f);
  EXPECT_EQ(data[15], 9.0f);
  EXPECT_EQ(data[16], 10.0f);
  EXPECT_EQ(data[17], 11.0f);
  EXPECT_EQ(data[18], 18.0f);
  EXPECT_EQ(data[19], 19.0f);
  EXPECT_EQ(data[20], 20.0f);
  EXPECT_EQ(data[21], 21.0f);
  EXPECT_EQ(data[22], 22.0f);
  EXPECT_EQ(data[23], 23.0f);
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageMissingConfig) {
  std::vector<float> image_data(48);
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 4, 4, 3});
  // No patchify config set.

  EXPECT_THAT(
      PatchifyImage(image_data, parameter),
      StatusIs(absl::StatusCode::kInternal, "Patchify config is not set."));
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageInvalidPatchSize) {
  std::vector<float> image_data(48);
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 4, 4, 3});
  parameter.SetPatchifyConfig({.patch_width = 0,  // Invalid
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1});

  EXPECT_THAT(PatchifyImage(image_data, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Patch width must be positive."));

  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = -1,  // Invalid
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1});

  EXPECT_THAT(PatchifyImage(image_data, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Patch height must be positive."));
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageMismatchedDataSize) {
  std::vector<float> image_data(47);  // Mismatched, expected 48
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 4, 4, 3});
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1});

  EXPECT_THAT(PatchifyImage(image_data, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Image data size does not match target dimensions."));
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageNotDivisible) {
  std::vector<float> image_data(48);
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 4, 4, 3});
  parameter.SetPatchifyConfig({.patch_width = 3,  // 4 is not divisible by 3
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1});

  EXPECT_THAT(PatchifyImage(image_data, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Image dimensions must be divisible by patch size."));
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageExceedsMaxPatches) {
  std::vector<float> image_data(48);
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 4, 4, 3});
  parameter.SetPatchifyConfig(
      {.patch_width = 2,
       .patch_height = 2,
       .max_num_patches = 3,  // Max is 3, but we have 4 patches
       .pooling_kernel_size = 1});

  EXPECT_THAT(PatchifyImage(image_data, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds max_num_patches")));
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageZeroWidthOrHeight) {
  std::vector<float> image_data(48);
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 0, 4, 3});
  parameter.SetPatchifyConfig({.patch_width = 1,
                               .patch_height = 1,
                               .max_num_patches = 1,
                               .pooling_kernel_size = 1});

  EXPECT_THAT(PatchifyImage(image_data, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Image data size does not match target dimensions."));

  parameter.SetTargetDimensions({1, 4, 0, 3});
  EXPECT_THAT(PatchifyImage(image_data, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Image data size does not match target dimensions."));
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageMergePatchesSuccess) {
  // Input image: 1 batch, height = 4, width = 8, channels = 3.
  // Total size = 1 * 4 * 8 * 3 = 96 elements.
  // With patch_width = 2, patch_height = 2, pooling_kernel_size = 2, and
  // merge_patches = true: effective_kernel_size = 2
  //
  // model_patch_height = 2 * 2 = 4, model_patch_width = 2 * 2 = 4
  // num_model_patches_h = 4 / 4 = 1, num_model_patches_w = 8 / 4 = 2 ->
  // num_model_patches = 2 model_patch_dim = 2 * 2 * 3 * 2 * 2 = 48
  // num_sub_patches = (4 / 2) * (8 / 2) = 8 <= max_num_patches (8)
  std::vector<float> image_data(96);
  for (int i = 0; i < 96; ++i) {
    image_data[i] = static_cast<float>(i);
  }

  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 4, 8, 3});
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 8,
                               .pooling_kernel_size = 2,
                               .emit_positions = true,
                               .merge_patches = true});

  ASSERT_OK_AND_ASSIGN(auto preprocessed_image,
                       PatchifyImage(image_data, parameter));

  ASSERT_TRUE(preprocessed_image.IsTensorBufferMap());
  ASSERT_OK_AND_ASSIGN(auto tensor_map,
                       preprocessed_image.GetPreprocessedImageTensorMap());
  ASSERT_NE(tensor_map, nullptr);
  EXPECT_TRUE(tensor_map->contains("images"));
  EXPECT_TRUE(tensor_map->contains("positions_xy"));

  const auto& images_tensor = tensor_map->at("images");
  auto images_tensor_type = images_tensor.TensorType();
  ASSERT_TRUE(images_tensor_type.HasValue());
  EXPECT_THAT(images_tensor_type.Value().Layout().Dimensions(),
              ElementsAre(1, 2, 48));

  const auto& positions_tensor = tensor_map->at("positions_xy");
  auto positions_tensor_type = positions_tensor.TensorType();
  ASSERT_TRUE(positions_tensor_type.HasValue());
  EXPECT_THAT(positions_tensor_type.Value().Layout().Dimensions(),
              ElementsAre(1, 2, 2));

  // Verify positions [X, Y]: patch 0 is (0, 0), patch 1 is (1, 0).
  auto positions_lock = ::litert::TensorBufferScopedLock::Create(
      positions_tensor, ::litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(positions_lock.HasValue());
  const int32_t* positions_ptr =
      reinterpret_cast<const int32_t*>(positions_lock->second);
  EXPECT_EQ(positions_ptr[0], 0);
  EXPECT_EQ(positions_ptr[1], 0);
  EXPECT_EQ(positions_ptr[2], 1);
  EXPECT_EQ(positions_ptr[3], 0);

  // Verify image values.
  auto images_lock = ::litert::TensorBufferScopedLock::Create(
      images_tensor, ::litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(images_lock.HasValue());
  const float* data = reinterpret_cast<const float*>(images_lock->second);

  constexpr int kWidth = 8;
  constexpr int kChannels = 3;
  constexpr int kModelPatchHeight = 4;
  constexpr int kModelPatchWidth = 4;
  constexpr int kModelPatchDim = 48;
  constexpr int kNumModelPatchesW = 2;

  for (int mw = 0; mw < kNumModelPatchesW; ++mw) {
    int patch_idx = mw;
    for (int ph = 0; ph < kModelPatchHeight; ++ph) {
      for (int pw = 0; pw < kModelPatchWidth; ++pw) {
        for (int c = 0; c < kChannels; ++c) {
          int src_h = ph;
          int src_w = mw * kModelPatchWidth + pw;
          int src_idx = (src_h * kWidth + src_w) * kChannels + c;
          int dest_idx = patch_idx * kModelPatchDim +
                         (ph * kModelPatchWidth + pw) * kChannels + c;
          EXPECT_EQ(data[dest_idx], image_data[src_idx]);
        }
      }
    }
  }
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageMergePatches2x2Grid) {
  // Input image: 1 batch, height = 8, width = 8, channels = 1.
  // Total size = 1 * 8 * 8 * 1 = 64 elements.
  // With patch_width = 2, patch_height = 2, pooling_kernel_size = 2,
  // merge_patches = true: effective_kernel_size = 2 model_patch_height = 4,
  // model_patch_width = 4 num_model_patches_h = 2, num_model_patches_w = 2 ->
  // num_model_patches = 4 model_patch_dim = 2 * 2 * 1 * 2 * 2 = 16
  // num_sub_patches = (8 / 2) * (8 / 2) = 16 <= max_num_patches (16)
  std::vector<float> image_data(64);
  for (int i = 0; i < 64; ++i) {
    image_data[i] = static_cast<float>(i);
  }

  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 8, 8, 1});
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 16,
                               .pooling_kernel_size = 2,
                               .emit_positions = true,
                               .merge_patches = true});

  ASSERT_OK_AND_ASSIGN(auto preprocessed_image,
                       PatchifyImage(image_data, parameter));

  ASSERT_TRUE(preprocessed_image.IsTensorBufferMap());
  ASSERT_OK_AND_ASSIGN(auto tensor_map,
                       preprocessed_image.GetPreprocessedImageTensorMap());
  ASSERT_NE(tensor_map, nullptr);

  const auto& images_tensor = tensor_map->at("images");
  auto images_tensor_type = images_tensor.TensorType();
  ASSERT_TRUE(images_tensor_type.HasValue());
  EXPECT_THAT(images_tensor_type.Value().Layout().Dimensions(),
              ElementsAre(1, 4, 16));

  const auto& positions_tensor = tensor_map->at("positions_xy");
  auto positions_tensor_type = positions_tensor.TensorType();
  ASSERT_TRUE(positions_tensor_type.HasValue());
  EXPECT_THAT(positions_tensor_type.Value().Layout().Dimensions(),
              ElementsAre(1, 4, 2));

  // Verify positions [X, Y]:
  // Patch 0 (mh=0, mw=0) -> (0, 0)
  // Patch 1 (mh=0, mw=1) -> (1, 0)
  // Patch 2 (mh=1, mw=0) -> (0, 1)
  // Patch 3 (mh=1, mw=1) -> (1, 1)
  auto positions_lock = ::litert::TensorBufferScopedLock::Create(
      positions_tensor, ::litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(positions_lock.HasValue());
  const int32_t* positions_ptr =
      reinterpret_cast<const int32_t*>(positions_lock->second);
  EXPECT_EQ(positions_ptr[0], 0);
  EXPECT_EQ(positions_ptr[1], 0);
  EXPECT_EQ(positions_ptr[2], 1);
  EXPECT_EQ(positions_ptr[3], 0);
  EXPECT_EQ(positions_ptr[4], 0);
  EXPECT_EQ(positions_ptr[5], 1);
  EXPECT_EQ(positions_ptr[6], 1);
  EXPECT_EQ(positions_ptr[7], 1);

  // Verify image values.
  auto images_lock = ::litert::TensorBufferScopedLock::Create(
      images_tensor, ::litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(images_lock.HasValue());
  const float* data = reinterpret_cast<const float*>(images_lock->second);

  constexpr int kWidth = 8;
  constexpr int kChannels = 1;
  constexpr int kModelPatchHeight = 4;
  constexpr int kModelPatchWidth = 4;
  constexpr int kModelPatchDim = 16;
  constexpr int kNumModelPatchesH = 2;
  constexpr int kNumModelPatchesW = 2;

  for (int mh = 0; mh < kNumModelPatchesH; ++mh) {
    for (int mw = 0; mw < kNumModelPatchesW; ++mw) {
      int patch_idx = mh * kNumModelPatchesW + mw;
      for (int ph = 0; ph < kModelPatchHeight; ++ph) {
        for (int pw = 0; pw < kModelPatchWidth; ++pw) {
          for (int c = 0; c < kChannels; ++c) {
            int src_h = mh * kModelPatchHeight + ph;
            int src_w = mw * kModelPatchWidth + pw;
            int src_idx = (src_h * kWidth + src_w) * kChannels + c;
            int dest_idx = patch_idx * kModelPatchDim +
                           (ph * kModelPatchWidth + pw) * kChannels + c;
            EXPECT_EQ(data[dest_idx], image_data[src_idx]);
          }
        }
      }
    }
  }
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageMergePatchesNotDivisible) {
  // Image height = 6, width = 6 is divisible by patch_size = 2, but NOT
  // divisible by model_patch_size = patch_size * pooling_kernel_size = 2 * 2 =
  // 4 when merge_patches = true.
  std::vector<float> image_data(36 * 3);
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 6, 6, 3});
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 16,
                               .pooling_kernel_size = 2,
                               .merge_patches = true});

  EXPECT_THAT(PatchifyImage(image_data, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Image dimensions must be divisible by patch size."));
}

TEST(ImagePreprocessorUtilsTest,
     PatchifyImageMergePatchesExceedsMaxSubPatches) {
  // Image height = 4, width = 8 -> num_model_patches = 2, but num_sub_patches
  // = 8. If max_num_patches = 6 (< 8 sub-patches), it should fail.
  std::vector<float> image_data(96);
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 4, 8, 3});
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 6,
                               .pooling_kernel_size = 2,
                               .merge_patches = true});

  EXPECT_THAT(PatchifyImage(image_data, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds max_num_patches")));
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageMergePatchesEmitPositionsFalse) {
  std::vector<float> image_data(96);
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 4, 8, 3});
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 8,
                               .pooling_kernel_size = 2,
                               .emit_positions = false,
                               .merge_patches = true});

  ASSERT_OK_AND_ASSIGN(auto preprocessed_image,
                       PatchifyImage(image_data, parameter));

  ASSERT_TRUE(preprocessed_image.IsTensorBufferMap());
  ASSERT_OK_AND_ASSIGN(auto tensor_map,
                       preprocessed_image.GetPreprocessedImageTensorMap());
  ASSERT_NE(tensor_map, nullptr);
  EXPECT_TRUE(tensor_map->contains("images"));
  EXPECT_FALSE(tensor_map->contains("positions_xy"));

  const auto& images_tensor = tensor_map->at("images");
  auto images_tensor_type = images_tensor.TensorType();
  ASSERT_TRUE(images_tensor_type.HasValue());
  EXPECT_THAT(images_tensor_type.Value().Layout().Dimensions(),
              ElementsAre(1, 2, 48));
}

// Returns the dimensions of the "positions_xy" tensor in `image`.
std::vector<int> GetPatchPositionsDimensions(const InputImage& image) {
  auto tensor_map = image.GetPreprocessedImageTensorMap();
  if (!tensor_map.ok()) {
    ADD_FAILURE() << tensor_map.status();
    return {};
  }
  const ::litert::TensorBuffer& positions = (*tensor_map)->at("positions_xy");
  auto tensor_type = positions.TensorType();
  EXPECT_TRUE(tensor_type.HasValue());
  const auto& dimensions = tensor_type.Value().Layout().Dimensions();
  return std::vector<int>(dimensions.begin(), dimensions.end());
}

struct PatchPositionsTestCase {
  int height;
  int width;
  ImagePreprocessParameter::PatchifyConfig patchify_config;
};

class CreatePatchPositionsImageTest
    : public testing::TestWithParam<PatchPositionsTestCase> {};

TEST_P(CreatePatchPositionsImageTest, MatchesPatchifyImagePositions) {
  const PatchPositionsTestCase& test_case = GetParam();
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, test_case.height, test_case.width, 3});
  parameter.SetPatchifyConfig(test_case.patchify_config);

  std::vector<float> image_data(test_case.height * test_case.width * 3);
  ASSERT_OK_AND_ASSIGN(InputImage patchified,
                       PatchifyImage(image_data, parameter));
  ASSERT_OK_AND_ASSIGN(
      InputImage positions_only,
      CreatePatchPositionsImage(test_case.height, test_case.width, parameter));

  ASSERT_OK_AND_ASSIGN(const auto* positions_only_map,
                       positions_only.GetPreprocessedImageTensorMap());
  EXPECT_FALSE(positions_only_map->contains("images"));
  EXPECT_EQ(GetPatchPositionsDimensions(positions_only),
            GetPatchPositionsDimensions(patchified));
}

INSTANTIATE_TEST_SUITE_P(
    PatchGrids, CreatePatchPositionsImageTest,
    testing::Values(
        PatchPositionsTestCase{.height = 4,
                               .width = 4,
                               .patchify_config = {.patch_width = 2,
                                                   .patch_height = 2,
                                                   .max_num_patches = 4,
                                                   .pooling_kernel_size = 1}},
        PatchPositionsTestCase{.height = 6,
                               .width = 12,
                               .patchify_config = {.patch_width = 2,
                                                   .patch_height = 2,
                                                   .max_num_patches = 18,
                                                   .pooling_kernel_size = 3}},
        PatchPositionsTestCase{.height = 12,
                               .width = 6,
                               .patchify_config = {.patch_width = 2,
                                                   .patch_height = 2,
                                                   .max_num_patches = 18,
                                                   .pooling_kernel_size = 3,
                                                   .merge_patches = true}}));

TEST(ImagePreprocessorUtilsTest, CreatePatchPositionsImageMissingConfig) {
  ImagePreprocessParameter parameter;
  EXPECT_THAT(CreatePatchPositionsImage(4, 4, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Patchify config is not set."));
}

TEST(ImagePreprocessorUtilsTest, CreatePatchPositionsImageNoPositions) {
  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1,
                               .emit_positions = false});
  EXPECT_THAT(CreatePatchPositionsImage(4, 4, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Patchify config does not emit patch positions."));
}

TEST(ImagePreprocessorUtilsTest, CreatePatchPositionsImageNotDivisible) {
  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig({.patch_width = 3,
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1});
  EXPECT_THAT(CreatePatchPositionsImage(4, 4, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Image dimensions must be divisible by patch size."));
}

TEST(ComputeResizedImageSizeTest, PrecedenceWhenBothAreSet) {
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 112, 3});
  parameter.SetPatchifyConfig({.patch_width = 16,
                               .patch_height = 16,
                               .max_num_patches = 49,
                               .pooling_kernel_size = 3});

  // A 1024x1024 image fits 49 patches at 96x96; see
  // GetAspectRatioPreservingSize(). Patchify config always takes precedence.
  ASSERT_OK_AND_ASSIGN(ImageSize size,
                       ComputeResizedImageSize(1024, 1024, parameter));
  EXPECT_EQ(size.width, 96);
  EXPECT_EQ(size.height, 96);
}

TEST(ComputeResizedImageSizeTest, UsesWhicheverIsSet) {
  ImagePreprocessParameter target_dimensions_only;
  target_dimensions_only.SetTargetDimensions({1, 224, 112, 3});
  ImagePreprocessParameter patchify_config_only;
  patchify_config_only.SetPatchifyConfig({.patch_width = 16,
                                          .patch_height = 16,
                                          .max_num_patches = 49,
                                          .pooling_kernel_size = 3});

  ASSERT_OK_AND_ASSIGN(ImageSize size, ComputeResizedImageSize(
                                           1024, 1024, target_dimensions_only));
  EXPECT_EQ(size.width, 112);
  EXPECT_EQ(size.height, 224);

  ASSERT_OK_AND_ASSIGN(
      size, ComputeResizedImageSize(1024, 1024, patchify_config_only));
  EXPECT_EQ(size.width, 96);
  EXPECT_EQ(size.height, 96);
}

TEST(ComputeResizedImageSizeTest, InvalidParameter) {
  ImagePreprocessParameter empty_parameter;
  EXPECT_THAT(
      ComputeResizedImageSize(1024, 1024, empty_parameter),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Either target dimensions or a patchify config")));

  ImagePreprocessParameter invalid_target_dimensions;
  invalid_target_dimensions.SetTargetDimensions({224, 112});
  EXPECT_THAT(ComputeResizedImageSize(1024, 1024, invalid_target_dimensions),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Target dimensions must be")));
}

TEST(CreateDryRunImageTest, PatchifiedImageWithPositions) {
  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 18,
                               .pooling_kernel_size = 3});
  ASSERT_OK_AND_ASSIGN(
      InputImage dry_run,
      CreateDryRunImage(InputImage(std::string("raw image bytes")),
                        ImageSize{.width = 12, .height = 6}, parameter));
  ASSERT_OK_AND_ASSIGN(const auto* tensor_map,
                       dry_run.GetPreprocessedImageTensorMap());
  EXPECT_FALSE(tensor_map->contains("images"));
  // 6x12 pixels are split into 3x6 patches of 2x2 pixels.
  EXPECT_THAT(GetPatchPositionsDimensions(dry_run), ElementsAre(1, 18, 2));
}

TEST(CreateDryRunImageTest, PatchifiedImageWithoutPositionsValidatesPatchGrid) {
  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1,
                               .emit_positions = false});
  ASSERT_OK_AND_ASSIGN(
      InputImage dry_run,
      CreateDryRunImage(InputImage(std::string("raw image bytes")),
                        ImageSize{.width = 4, .height = 4}, parameter));
  // Without a positions tensor, the token count does not depend on the pixels.
  ASSERT_OK_AND_ASSIGN(auto raw_image_bytes, dry_run.GetRawImageBytes());
  EXPECT_EQ(raw_image_bytes, "raw image bytes");

  // The patch grid is validated as in PatchifyImage().
  EXPECT_THAT(CreateDryRunImage(InputImage(std::string("raw image bytes")),
                                ImageSize{.width = 5, .height = 4}, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Image dimensions must be divisible by patch size."));
  EXPECT_THAT(CreateDryRunImage(InputImage(std::string("raw image bytes")),
                                ImageSize{.width = 6, .height = 4}, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds max_num_patches")));
}

TEST(CreateDryRunImageTest, FixedSizeImageIsCopied) {
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 112, 3});
  ASSERT_OK_AND_ASSIGN(
      InputImage dry_run,
      CreateDryRunImage(InputImage(std::string("raw image bytes")),
                        ImageSize{.width = 112, .height = 224}, parameter));
  ASSERT_OK_AND_ASSIGN(auto raw_image_bytes, dry_run.GetRawImageBytes());
  EXPECT_EQ(raw_image_bytes, "raw image bytes");
}

TEST(ImagePreprocessorUtilsTest,
     CreatePatchPositionsImageNonPositiveDimensions) {
  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1});
  EXPECT_THAT(CreatePatchPositionsImage(0, 4, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Image dimensions must be positive."));
  EXPECT_THAT(CreatePatchPositionsImage(4, 0, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Image dimensions must be positive."));
  EXPECT_THAT(CreatePatchPositionsImage(-4, 4, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Image dimensions must be positive."));
  EXPECT_THAT(CreatePatchPositionsImage(4, -4, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Image dimensions must be positive."));
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageUint8FusedSuccess) {
  // Input image: 2x2 patches of 2x2 pixels, 3 channels (RGB)
  // Total height = 4, width = 4, channels = 3.
  constexpr int kHeight = 4;
  constexpr int kWidth = 4;
  constexpr int kChannels = 3;
  constexpr int kNumElements = kHeight * kWidth * kChannels;

  std::vector<uint8_t> u8_image(kNumElements);
  for (int i = 0; i < kNumElements; ++i) {
    u8_image[i] = static_cast<uint8_t>((i * 13 + 7) % 256);
  }

  const std::vector<float> scale = {1.0f / 255.0f, 1.0f / 128.0f,
                                    2.0f / 255.0f};
  const std::vector<float> offset = {-0.5f, 0.0f, 0.5f};

  std::vector<float> float_image(kNumElements);
  for (int i = 0; i < kNumElements; ++i) {
    int c = i % kChannels;
    float_image[i] = static_cast<float>(u8_image[i]) * scale[c] + offset[c];
  }

  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, kHeight, kWidth, kChannels});
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1});

  ASSERT_OK_AND_ASSIGN(auto expected_image,
                       PatchifyImage(float_image, parameter));
  ASSERT_OK_AND_ASSIGN(
      auto actual_image,
      PatchifyImage(u8_image, parameter, ScalarAffineConverter(scale, offset)));

  ASSERT_OK_AND_ASSIGN(auto expected_map,
                       expected_image.GetPreprocessedImageTensorMap());
  ASSERT_OK_AND_ASSIGN(auto actual_map,
                       actual_image.GetPreprocessedImageTensorMap());

  ASSERT_TRUE(expected_map->contains("images"));
  ASSERT_TRUE(actual_map->contains("images"));

  auto exp_lock = ::litert::TensorBufferScopedLock::Create(
      expected_map->at("images"), ::litert::TensorBuffer::LockMode::kRead);
  auto act_lock = ::litert::TensorBufferScopedLock::Create(
      actual_map->at("images"), ::litert::TensorBuffer::LockMode::kRead);

  ASSERT_TRUE(exp_lock.HasValue());
  ASSERT_TRUE(act_lock.HasValue());

  const float* exp_data = reinterpret_cast<const float*>(exp_lock->second);
  const float* act_data = reinterpret_cast<const float*>(act_lock->second);

  for (int i = 0; i < kNumElements; ++i) {
    EXPECT_NEAR(act_data[i], exp_data[i], 1e-5f) << "Mismatch at index " << i;
  }
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageRowFillerMatchesSpanOverload) {
  constexpr int kBatch = 2;
  constexpr int kHeight = 4;
  constexpr int kWidth = 8;
  constexpr int kChannels = 3;
  constexpr int kNumElements = kBatch * kHeight * kWidth * kChannels;

  std::vector<float> float_image(kNumElements);
  for (int i = 0; i < kNumElements; ++i) {
    float_image[i] = static_cast<float>(i) * 0.25f;
  }

  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({kBatch, kHeight, kWidth, kChannels});
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 8,
                               .pooling_kernel_size = 2,
                               .emit_positions = true,
                               .merge_patches = true});

  ASSERT_OK_AND_ASSIGN(InputImage expected_image,
                       PatchifyImage(float_image, parameter));
  ASSERT_OK_AND_ASSIGN(
      InputImage actual_image,
      PatchifyImage(parameter, [&](int batch_idx, int src_h, int src_w,
                                   int num_pixels, int channels, float* dst) {
        EXPECT_EQ(channels, kChannels);
        const size_t src_idx =
            ((static_cast<size_t>(batch_idx) * kHeight + src_h) * kWidth +
             src_w) *
            channels;
        for (int i = 0; i < num_pixels * channels; ++i) {
          dst[i] = float_image[src_idx + i];
        }
      }));

  ASSERT_OK_AND_ASSIGN(const auto* expected_map,
                       expected_image.GetPreprocessedImageTensorMap());
  ASSERT_OK_AND_ASSIGN(const auto* actual_map,
                       actual_image.GetPreprocessedImageTensorMap());

  ASSERT_TRUE(expected_map->contains("images"));
  ASSERT_TRUE(actual_map->contains("images"));
  ASSERT_TRUE(expected_map->contains("positions_xy"));
  ASSERT_TRUE(actual_map->contains("positions_xy"));

  auto exp_img_lock = TensorBufferScopedLock::Create<float>(
      expected_map->at("images"), TensorBuffer::LockMode::kRead);
  auto act_img_lock = TensorBufferScopedLock::Create<float>(
      actual_map->at("images"), TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(exp_img_lock.HasValue());
  ASSERT_TRUE(act_img_lock.HasValue());

  const float* exp_data = exp_img_lock->second;
  const float* act_data = act_img_lock->second;
  for (int i = 0; i < kNumElements; ++i) {
    EXPECT_FLOAT_EQ(act_data[i], exp_data[i]) << "Mismatch at index " << i;
  }

  auto exp_pos_lock = TensorBufferScopedLock::Create<int32_t>(
      expected_map->at("positions_xy"), TensorBuffer::LockMode::kRead);
  auto act_pos_lock = TensorBufferScopedLock::Create<int32_t>(
      actual_map->at("positions_xy"), TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(exp_pos_lock.HasValue());
  ASSERT_TRUE(act_pos_lock.HasValue());

  const int32_t* exp_pos = exp_pos_lock->second;
  const int32_t* act_pos = act_pos_lock->second;
  // 2 batches * 2 merged patches * 2 coords = 8 ints.
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(act_pos[i], exp_pos[i]) << "Position mismatch at index " << i;
  }
}

TEST(ImagePreprocessorUtilsTest, PatchifyImageRowFillerErrorPaths) {
  bool filler_called = false;
  auto noop_filler = [&](int /*batch_idx*/, int /*src_h*/, int /*src_w*/,
                         int /*num_pixels*/, int /*channels*/,
                         float* /*dst*/) { filler_called = true; };

  // Missing patchify_config returns kInternal (even before checking target
  // dimensions).
  ImagePreprocessParameter missing_config_param;
  EXPECT_THAT(
      PatchifyImage(missing_config_param, noop_filler),
      StatusIs(absl::StatusCode::kInternal, "Patchify config is not set."));
  missing_config_param.SetTargetDimensions({1, 4, 4, 3});
  EXPECT_THAT(
      PatchifyImage(missing_config_param, noop_filler),
      StatusIs(absl::StatusCode::kInternal, "Patchify config is not set."));

  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1});

  // Invalid target_dimensions rank (must be 4D).
  EXPECT_THAT(PatchifyImage(parameter, noop_filler),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Target dimensions must be 4."));
  parameter.SetTargetDimensions({1, 4, 4});
  EXPECT_THAT(PatchifyImage(parameter, noop_filler),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Target dimensions must be 4."));

  // Non-positive batch_size or channels.
  for (const Dimensions& invalid_dims : std::vector<Dimensions>{
           {0, 4, 4, 3}, {-1, 4, 4, 3}, {1, 4, 4, 0}, {1, 4, 4, -3}}) {
    parameter.SetTargetDimensions(invalid_dims);
    EXPECT_THAT(PatchifyImage(parameter, noop_filler),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         "Batch size and channels must be positive."));
  }

  // Overflowing 3-channel model_patch_dim (37838 * 37838 * 3 > INT_MAX).
  ImagePreprocessParameter overflow_param;
  overflow_param.SetTargetDimensions({1, 37838, 37838, 3});
  overflow_param.SetPatchifyConfig({.patch_width = 37838,
                                    .patch_height = 37838,
                                    .max_num_patches = 1,
                                    .pooling_kernel_size = 1});
  EXPECT_THAT(PatchifyImage(overflow_param, noop_filler),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds 32-bit int bounds")));

  EXPECT_FALSE(filler_called);
}

}  // namespace
}  // namespace litert::support
