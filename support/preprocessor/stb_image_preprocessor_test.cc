// Copyright 2025 The ODML Authors.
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

#include "support/preprocessor/stb_image_preprocessor.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <ios>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "support/preprocessor/image_preprocessor.h"
#include "support/util/io_types.h"
#include "support/util/test_utils.h"  // NOLINT

namespace litert::support {
namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::status::StatusIs;

constexpr char kTestdataDir[] =
    "litert_lm/support/preprocessor/testdata/";

TEST(StbImagePreprocessorTest, PreprocessSuccess) {
  StbImagePreprocessor preprocessor;

  // Load the image file.
  const std::string image_path =
      (std::filesystem::path(::testing::SrcDir()) / kTestdataDir / "apple.png")
          .string();
  std::ifstream file_stream(image_path, std::ios::binary);
  ASSERT_TRUE(file_stream.is_open())
      << "Failed to open image file: " << image_path;
  std::stringstream buffer;
  buffer << file_stream.rdbuf();
  std::string image_bytes = buffer.str();
  // Target dimensions: Batch=1, Height=224, Width=224, Channels=3 (RGB)
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 224, 3});

  auto input_image = InputImage(image_bytes);
  ASSERT_OK_AND_ASSIGN(auto preprocessed_image,
                       preprocessor.Preprocess(input_image, parameter));

  ASSERT_OK_AND_ASSIGN(auto preprocessed_tensor,
                       preprocessed_image.GetPreprocessedImageTensor());

  // Verify the output tensor properties.
  auto buffer_type = preprocessed_tensor->BufferType();
  ASSERT_TRUE(buffer_type.HasValue());
  EXPECT_EQ(buffer_type.Value(), ::litert::TensorBufferType::kHostMemory);
  auto tensor_type = preprocessed_tensor->TensorType();
  ASSERT_TRUE(tensor_type.HasValue());
  EXPECT_THAT(tensor_type.Value().Layout().Dimensions(),
              ElementsAre(1, 224, 224, 3));

  // Verify pixel values are in the range [0.0, 1.0].
  auto output_tensor_lock_and_addr = ::litert::TensorBufferScopedLock::Create(
      *preprocessed_tensor, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(output_tensor_lock_and_addr.HasValue());
  const float* data =
      static_cast<const float*>(output_tensor_lock_and_addr->second);
  ASSERT_NE(data, nullptr);
  size_t num_elements = 224 * 224 * 3;
  for (size_t i = 0; i < num_elements; ++i) {
    EXPECT_GE(data[i], 0.0f);
    EXPECT_LE(data[i], 1.0f);
  }

  // Sample a few fixed locations to detect issues like incorrect rotation,
  // color channel order, or scaling.
  constexpr float kTolerance = 1e-6f;
  const int height = 224;
  const int width = 224;
  const int channels = 3;

  // Helper to get the starting index for a pixel (y, x).
  auto get_pixel_index = [&](int y, int x) {
    return (y * width + x) * channels;
  };

  // --- Sample 1: Top-Left Pixel (0,0) ---
  const float expected_0_0_r = 0.26666668f;
  const float expected_0_0_g = 0.20000000f;
  const float expected_0_0_b = 0.12941177f;
  int idx_0_0 = get_pixel_index(0, 0);
  EXPECT_NEAR(data[idx_0_0 + 0], expected_0_0_r, kTolerance) << "R at (0,0)";
  EXPECT_NEAR(data[idx_0_0 + 1], expected_0_0_g, kTolerance) << "G at (0,0)";
  EXPECT_NEAR(data[idx_0_0 + 2], expected_0_0_b, kTolerance) << "B at (0,0)";

  // --- Sample 2: Top-Right Pixel (0, 223) ---
  const float expected_0_223_r = 0.96470588f;
  const float expected_0_223_g = 0.96078432f;
  const float expected_0_223_b = 0.94509804f;
  int idx_0_223 = get_pixel_index(0, width - 1);
  EXPECT_NEAR(data[idx_0_223 + 0], expected_0_223_r, kTolerance)
      << "R at (0,223)";
  EXPECT_NEAR(data[idx_0_223 + 1], expected_0_223_g, kTolerance)
      << "G at (0,223)";
  EXPECT_NEAR(data[idx_0_223 + 2], expected_0_223_b, kTolerance)
      << "B at (0,223)";

  // --- Sample 3: Center Pixel (112, 112) ---
  const float expected_112_112_r = 0.37647059f;
  const float expected_112_112_g = 0.00784314f;
  const float expected_112_112_b = 0.00392157f;
  int idx_112_112 = get_pixel_index(height / 2, width / 2);
  EXPECT_NEAR(data[idx_112_112 + 0], expected_112_112_r, kTolerance)
      << "R at (112,112)";
  EXPECT_NEAR(data[idx_112_112 + 1], expected_112_112_g, kTolerance)
      << "G at (112,112)";
  EXPECT_NEAR(data[idx_112_112 + 2], expected_112_112_b, kTolerance)
      << "B at (112,112)";

  // --- Sample 4: Bottom-Left Pixel (223, 0) ---
  const float expected_223_0_r = 0.41960785f;
  const float expected_223_0_g = 0.26274511f;
  const float expected_223_0_b = 0.16470589f;
  int idx_223_0 = get_pixel_index(height - 1, 0);
  EXPECT_NEAR(data[idx_223_0 + 0], expected_223_0_r, kTolerance)
      << "R at (223,0)";
  EXPECT_NEAR(data[idx_223_0 + 1], expected_223_0_g, kTolerance)
      << "G at (223,0)";
  EXPECT_NEAR(data[idx_223_0 + 2], expected_223_0_b, kTolerance)
      << "B at (223,0)";

  // --- Sample 5: Bottom-Right Pixel (223, 223) ---
  const float expected_223_223_r = 0.78823530f;
  const float expected_223_223_g = 0.72156864f;
  const float expected_223_223_b = 0.64705884f;
  int idx_223_223 = get_pixel_index(height - 1, width - 1);
  EXPECT_NEAR(data[idx_223_223 + 0], expected_223_223_r, kTolerance)
      << "R at (223,223)";
  EXPECT_NEAR(data[idx_223_223 + 1], expected_223_223_g, kTolerance)
      << "G at (223,223)";
  EXPECT_NEAR(data[idx_223_223 + 2], expected_223_223_b, kTolerance)
      << "B at (223,223)";
}

TEST(StbImagePreprocessorTest, PreprocessFailedWithInvalidDimensions) {
  StbImagePreprocessor preprocessor;
  std::string dummy_bytes = "dummy";
  // Invalid dimensions size (e.g., missing channels).
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 224});

  EXPECT_THAT(preprocessor.Preprocess(InputImage(dummy_bytes), parameter),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(StbImagePreprocessorTest, PreprocessFailedWithInvalidImage) {
  StbImagePreprocessor preprocessor;
  std::string invalid_image_bytes = "invalid_image_bytes";
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 224, 3});

  EXPECT_THAT(
      preprocessor.Preprocess(InputImage(invalid_image_bytes), parameter),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Failed to decode image. Reason: unknown image type"));
}

TEST(StbImagePreprocessorTest, PreprocessWithPatchify) {
  StbImagePreprocessor preprocessor;

  // Load the image file.
  const std::string image_path =
      (std::filesystem::path(::testing::SrcDir()) / kTestdataDir / "apple.png")
          .string();
  std::ifstream file_stream(image_path, std::ios::binary);
  ASSERT_TRUE(file_stream.is_open())
      << "Failed to open image file: " << image_path;
  std::stringstream buffer;
  buffer << file_stream.rdbuf();
  std::string image_bytes = buffer.str();

  ImagePreprocessParameter parameter;
  constexpr int kPatchSize = 16;
  parameter.SetPatchifyConfig({.patch_width = kPatchSize,
                               .patch_height = kPatchSize,
                               .max_num_patches = 4096,
                               .pooling_kernel_size = 3});

  auto input_image = InputImage(image_bytes);
  ASSERT_OK_AND_ASSIGN(auto preprocessed_image,
                       preprocessor.Preprocess(input_image, parameter));

  ASSERT_TRUE(preprocessed_image.IsTensorBufferMap());
  ASSERT_OK_AND_ASSIGN(auto tensor_map,
                       preprocessed_image.GetPreprocessedImageTensorMap());
  ASSERT_NE(tensor_map, nullptr);
  EXPECT_TRUE(tensor_map->contains("images"));
  EXPECT_TRUE(tensor_map->contains("positions_xy"));

  const auto& images_tensor = tensor_map->at("images");
  auto images_tensor_type = images_tensor.TensorType();
  ASSERT_TRUE(images_tensor_type.HasValue());
  // The apple.png is 1024x1024.
  // 1024 / 16 = 64. 64 * 64 = 4096 patches.
  // 16 * 16 * 3 = 768 elements per patch.
  EXPECT_THAT(images_tensor_type.Value().Layout().Dimensions(),
              ElementsAre(1, 3969, 768));

  const auto& positions_tensor = tensor_map->at("positions_xy");
  auto positions_tensor_type = positions_tensor.TensorType();
  ASSERT_TRUE(positions_tensor_type.HasValue());
  EXPECT_THAT(positions_tensor_type.Value().Layout().Dimensions(),
              ElementsAre(1, 3969, 2));

  // Verify positions.
  auto positions_lock = ::litert::TensorBufferScopedLock::Create(
      positions_tensor, ::litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(positions_lock.HasValue());
  const int32_t* positions_ptr =
      reinterpret_cast<const int32_t*>(positions_lock->second);
  for (int h = 0; h < 63; ++h) {
    for (int w = 0; w < 63; ++w) {
      int idx = h * 63 + w;
      EXPECT_EQ(positions_ptr[idx * 2], w);
      EXPECT_EQ(positions_ptr[idx * 2 + 1], h);
    }
  }

  // Verify image values.
  auto images_lock = ::litert::TensorBufferScopedLock::Create(
      images_tensor, ::litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(images_lock.HasValue());
  const float* data = reinterpret_cast<const float*>(images_lock->second);

  constexpr float kTolerance = 1e-6f;
  constexpr int height = 1008;
  constexpr int width = 1008;
  constexpr int channels = 3;

  // Helper to get the starting index for a pixel (y, x).
  auto get_pixel_index = [&](int y, int x) {
    const int stride = kPatchSize * kPatchSize * channels;
    return ((y / kPatchSize) * (width / kPatchSize) + x / kPatchSize) * stride +
           ((y % kPatchSize) * kPatchSize + x % kPatchSize) * channels;
  };

  // --- Sample 1: Top-Left Pixel (0,0) ---
  const float expected_0_0_r = 0.27058824f;
  const float expected_0_0_g = 0.20392157f;
  const float expected_0_0_b = 0.12549020f;
  int idx_0_0 = get_pixel_index(0, 0);
  EXPECT_NEAR(data[idx_0_0 + 0], expected_0_0_r, kTolerance) << "R at (0,0)";
  EXPECT_NEAR(data[idx_0_0 + 1], expected_0_0_g, kTolerance) << "G at (0,0)";
  EXPECT_NEAR(data[idx_0_0 + 2], expected_0_0_b, kTolerance) << "B at (0,0)";

  // --- Sample 2: Top-Right Pixel (0, 1023) ---
  const float expected_0_1023_r = 0.97647058f;
  const float expected_0_1023_g = 0.97254902f;
  const float expected_0_1023_b = 0.95686275f;
  int idx_0_1023 = get_pixel_index(0, width - 1);
  EXPECT_NEAR(data[idx_0_1023 + 0], expected_0_1023_r, kTolerance)
      << "R at (0,1023)";
  EXPECT_NEAR(data[idx_0_1023 + 1], expected_0_1023_g, kTolerance)
      << "G at (0,1023)";
  EXPECT_NEAR(data[idx_0_1023 + 2], expected_0_1023_b, kTolerance)
      << "B at (0,1023)";

  // --- Sample 3: Center Pixel (512, 512) ---
  const float expected_512_512_r = 0.35294118f;
  const float expected_512_512_g = 0.00784314f;
  const float expected_512_512_b = 0.00392157f;
  int idx_512_512 = get_pixel_index(height / 2, width / 2);
  EXPECT_NEAR(data[idx_512_512 + 0], expected_512_512_r, kTolerance)
      << "R at (512,512)";
  EXPECT_NEAR(data[idx_512_512 + 1], expected_512_512_g, kTolerance)
      << "G at (512,512)";
  EXPECT_NEAR(data[idx_512_512 + 2], expected_512_512_b, kTolerance)
      << "B at (512,512)";

  // --- Sample 4: Bottom-Left Pixel (1023, 0) ---
  const float expected_1023_0_r = 0.42745098f;
  const float expected_1023_0_g = 0.26274511f;
  const float expected_1023_0_b = 0.16470589f;
  int idx_1023_0 = get_pixel_index(height - 1, 0);
  EXPECT_NEAR(data[idx_1023_0 + 0], expected_1023_0_r, kTolerance)
      << "R at (1023,0)";
  EXPECT_NEAR(data[idx_1023_0 + 1], expected_1023_0_g, kTolerance)
      << "G at (1023,0)";
  EXPECT_NEAR(data[idx_1023_0 + 2], expected_1023_0_b, kTolerance)
      << "B at (1023,0)";

  // --- Sample 5: Bottom-Right Pixel (1023, 1023) ---
  const float expected_1023_1023_r = 0.68235296f;
  const float expected_1023_1023_g = 0.61568630f;
  const float expected_1023_1023_b = 0.51372552f;
  int idx_1023_1023 = get_pixel_index(height - 1, width - 1);
  EXPECT_NEAR(data[idx_1023_1023 + 0], expected_1023_1023_r, kTolerance)
      << "R at (1023,1023)";
  EXPECT_NEAR(data[idx_1023_1023 + 1], expected_1023_1023_g, kTolerance)
      << "G at (1023,1023)";
  EXPECT_NEAR(data[idx_1023_1023 + 2], expected_1023_1023_b, kTolerance)
      << "B at (1023,1023)";
}

TEST(StbImagePreprocessorTest, PreprocessWithPatchifyResize) {
  StbImagePreprocessor preprocessor;

  // Load the image file.
  const std::string image_path =
      (std::filesystem::path(::testing::SrcDir()) / kTestdataDir / "apple.png")
          .string();
  std::ifstream file_stream(image_path, std::ios::binary);
  ASSERT_TRUE(file_stream.is_open())
      << "Failed to open image file: " << image_path;
  std::stringstream buffer;
  buffer << file_stream.rdbuf();
  std::string image_bytes = buffer.str();

  ImagePreprocessParameter parameter;
  // Max 49 patches means it should resize to 112x112 (112/16 = 7, 7*7=49).
  constexpr int kPatchSize = 16;
  parameter.SetPatchifyConfig({.patch_width = kPatchSize,
                               .patch_height = kPatchSize,
                               .max_num_patches = 49,
                               .pooling_kernel_size = 3});

  auto input_image = InputImage(image_bytes);
  ASSERT_OK_AND_ASSIGN(auto preprocessed_image,
                       preprocessor.Preprocess(input_image, parameter));

  ASSERT_TRUE(preprocessed_image.IsTensorBufferMap());
  ASSERT_OK_AND_ASSIGN(auto tensor_map,
                       preprocessed_image.GetPreprocessedImageTensorMap());
  const auto& images_tensor = tensor_map->at("images");
  auto images_tensor_type = images_tensor.TensorType();
  ASSERT_TRUE(images_tensor_type.HasValue());
  EXPECT_THAT(images_tensor_type.Value().Layout().Dimensions(),
              ElementsAre(1, 36, 768));

  const auto& positions_tensor = tensor_map->at("positions_xy");
  auto positions_tensor_type = positions_tensor.TensorType();
  ASSERT_TRUE(positions_tensor_type.HasValue());
  EXPECT_THAT(positions_tensor_type.Value().Layout().Dimensions(),
              ElementsAre(1, 36, 2));

  // Verify image values.
  auto images_lock = ::litert::TensorBufferScopedLock::Create(
      images_tensor, ::litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(images_lock.HasValue());
  const float* data = reinterpret_cast<const float*>(images_lock->second);

  constexpr float kTolerance = 1e-6f;
  constexpr int height = 96;
  constexpr int width = 96;
  constexpr int channels = 3;

  // Helper to get the starting index for a pixel (y, x).
  auto get_pixel_index = [&](int y, int x) {
    const int stride = kPatchSize * kPatchSize * channels;
    return ((y / kPatchSize) * (width / kPatchSize) + x / kPatchSize) * stride +
           ((y % kPatchSize) * kPatchSize + x % kPatchSize) * channels;
  };

  // --- Sample 1: Top-Left Pixel (0,0) ---
  const float expected_0_0_r = 0.26666668f;
  const float expected_0_0_g = 0.20000000f;
  const float expected_0_0_b = 0.13333334f;
  int idx_0_0 = get_pixel_index(0, 0);
  EXPECT_NEAR(data[idx_0_0 + 0], expected_0_0_r, kTolerance) << "R at (0,0)";
  EXPECT_NEAR(data[idx_0_0 + 1], expected_0_0_g, kTolerance) << "G at (0,0)";
  EXPECT_NEAR(data[idx_0_0 + 2], expected_0_0_b, kTolerance) << "B at (0,0)";

  // --- Sample 2: Top-Right Pixel (0, 111) ---
  const float expected_0_111_r = 0.94901961f;
  const float expected_0_111_g = 0.94117647f;
  const float expected_0_111_b = 0.92156863f;
  int idx_0_111 = get_pixel_index(0, width - 1);
  EXPECT_NEAR(data[idx_0_111 + 0], expected_0_111_r, kTolerance)
      << "R at (0,111)";
  EXPECT_NEAR(data[idx_0_111 + 1], expected_0_111_g, kTolerance)
      << "G at (0,111)";
  EXPECT_NEAR(data[idx_0_111 + 2], expected_0_111_b, kTolerance)
      << "B at (0,111)";

  // --- Sample 3: Center Pixel (56, 56) ---
  const float expected_56_56_r = 0.41568628f;
  const float expected_56_56_g = 0.01176471f;
  const float expected_56_56_b = 0.011764706f;
  int idx_56_56 = get_pixel_index(height / 2, width / 2);
  EXPECT_NEAR(data[idx_56_56 + 0], expected_56_56_r, kTolerance)
      << "R at (56,56)";
  EXPECT_NEAR(data[idx_56_56 + 1], expected_56_56_g, kTolerance)
      << "G at (56,56)";
  EXPECT_NEAR(data[idx_56_56 + 2], expected_56_56_b, kTolerance)
      << "B at (56,56)";

  // --- Sample 4: Bottom-Left Pixel (111, 0) ---
  const float expected_111_0_r = 0.42745098f;
  const float expected_111_0_g = 0.27450982f;
  const float expected_111_0_b = 0.16862746f;
  int idx_111_0 = get_pixel_index(height - 1, 0);
  EXPECT_NEAR(data[idx_111_0 + 0], expected_111_0_r, kTolerance)
      << "R at (111,0)";
  EXPECT_NEAR(data[idx_111_0 + 1], expected_111_0_g, kTolerance)
      << "G at (111,0)";
  EXPECT_NEAR(data[idx_111_0 + 2], expected_111_0_b, kTolerance)
      << "B at (111,0)";

  // --- Sample 5: Bottom-Right Pixel (111, 111) ---
  const float expected_111_111_r = 0.83137256f;
  const float expected_111_111_g = 0.76862746f;
  const float expected_111_111_b = 0.70196080f;
  int idx_111_111 = get_pixel_index(height - 1, width - 1);
  EXPECT_NEAR(data[idx_111_111 + 0], expected_111_111_r, kTolerance)
      << "R at (111,111)";
  EXPECT_NEAR(data[idx_111_111 + 1], expected_111_111_g, kTolerance)
      << "G at (111,111)";
  EXPECT_NEAR(data[idx_111_111 + 2], expected_111_111_b, kTolerance)
      << "B at (111,111)";
}

TEST(StbImagePreprocessorTest, DecodeSuccess) {
  StbImagePreprocessor preprocessor;

  const std::string image_path =
      (std::filesystem::path(::testing::SrcDir()) / kTestdataDir / "apple.png")
          .string();
  std::ifstream file_stream(image_path, std::ios::binary);
  ASSERT_TRUE(file_stream.is_open())
      << "Failed to open image file: " << image_path;
  std::stringstream buffer;
  buffer << file_stream.rdbuf();
  const std::string image_bytes = buffer.str();

  ASSERT_OK_AND_ASSIGN(const DecodedImage decoded,
                       preprocessor.Decode(image_bytes));
  EXPECT_EQ(decoded.width, 1024);
  EXPECT_EQ(decoded.height, 1024);
  EXPECT_EQ(decoded.pixels.size(), 1024 * 1024 * 3);
}

TEST(StbImagePreprocessorTest, DecodeFailedWithInvalidImage) {
  StbImagePreprocessor preprocessor;
  EXPECT_THAT(preprocessor.Decode("invalid image data"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// Preprocessing decoded pixels is meant to be the encoded-bytes pipeline with
// the decode lifted out, so the two must agree exactly. Comparing the tensors
// element by element, rather than spot-checking pixels, is what makes this a
// regression test: any future change that touches only one of the two paths
// fails here.
TEST(StbImagePreprocessorTest, PreprocessDecodedImageMatchesEncodedBytes) {
  StbImagePreprocessor preprocessor;

  const std::string image_path =
      (std::filesystem::path(::testing::SrcDir()) / kTestdataDir / "apple.png")
          .string();
  std::ifstream file_stream(image_path, std::ios::binary);
  ASSERT_TRUE(file_stream.is_open())
      << "Failed to open image file: " << image_path;
  std::stringstream buffer;
  buffer << file_stream.rdbuf();
  const std::string image_bytes = buffer.str();

  // Same configuration as PreprocessWithPatchifyResize: 49 patches of 16x16
  // pixels, which resizes the 1024x1024 apple down to 96x96 and yields 36
  // pooled patches of 768 values.
  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig({.patch_width = 16,
                               .patch_height = 16,
                               .max_num_patches = 49,
                               .pooling_kernel_size = 3});

  auto input_image = InputImage(image_bytes);
  ASSERT_OK_AND_ASSIGN(auto from_bytes,
                       preprocessor.Preprocess(input_image, parameter));
  ASSERT_OK_AND_ASSIGN(const DecodedImage decoded,
                       preprocessor.Decode(image_bytes));
  ASSERT_OK_AND_ASSIGN(auto from_pixels,
                       preprocessor.Preprocess(decoded, parameter));

  ASSERT_TRUE(from_pixels.IsTensorBufferMap());
  ASSERT_OK_AND_ASSIGN(auto pixels_map,
                       from_pixels.GetPreprocessedImageTensorMap());
  ASSERT_OK_AND_ASSIGN(auto bytes_map,
                       from_bytes.GetPreprocessedImageTensorMap());

  const auto& pixels_images = pixels_map->at("images");
  auto pixels_images_type = pixels_images.TensorType();
  ASSERT_TRUE(pixels_images_type.HasValue());
  EXPECT_THAT(pixels_images_type.Value().Layout().Dimensions(),
              ElementsAre(1, 36, 768));

  const auto& bytes_images = bytes_map->at("images");
  auto pixels_lock = ::litert::TensorBufferScopedLock::Create(
      pixels_images, ::litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(pixels_lock.HasValue());
  auto bytes_lock = ::litert::TensorBufferScopedLock::Create(
      bytes_images, ::litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(bytes_lock.HasValue());
  const float* pixels_data =
      reinterpret_cast<const float*>(pixels_lock->second);
  const float* bytes_data = reinterpret_cast<const float*>(bytes_lock->second);
  for (int i = 0; i < 36 * 768; ++i) {
    ASSERT_EQ(pixels_data[i], bytes_data[i]) << "Mismatch at element " << i;
  }
}

// A DecodedImage carries no header, so its dimensions are the only description
// of the buffer. A mismatch has to be rejected rather than read past the end.
TEST(StbImagePreprocessorTest, PreprocessDecodedImageRejectsWrongPixelCount) {
  StbImagePreprocessor preprocessor;
  DecodedImage decoded;
  decoded.width = 4;
  decoded.height = 4;
  decoded.pixels.assign(4 * 4 * 3 - 1, 0);

  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1});
  EXPECT_THAT(preprocessor.Preprocess(decoded, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// Zero and negative dimensions have to be caught before they are multiplied
// out, since a negative one wraps round into a huge unsigned size.
TEST(StbImagePreprocessorTest, PreprocessDecodedImageRejectsNonPositiveDims) {
  StbImagePreprocessor preprocessor;
  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1});

  DecodedImage zero_width;
  zero_width.width = 0;
  zero_width.height = 4;
  EXPECT_THAT(preprocessor.Preprocess(zero_width, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument));

  DecodedImage negative_height;
  negative_height.width = 4;
  negative_height.height = -4;
  EXPECT_THAT(preprocessor.Preprocess(negative_height, parameter),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

std::string ReadStbImagePreprocessorTestImage(absl::string_view name) {
  const std::string image_path = (std::filesystem::path(::testing::SrcDir()) /
                                  kTestdataDir / std::string(name))
                                     .string();
  std::ifstream file_stream(image_path, std::ios::binary);
  EXPECT_TRUE(file_stream.is_open())
      << "Failed to open image file: " << image_path;
  std::stringstream buffer;
  buffer << file_stream.rdbuf();
  return buffer.str();
}

TEST(StbImagePreprocessorTest, GetResizedImageSizeMatchesPatchifiedPreprocess) {
  StbImagePreprocessor preprocessor;
  const InputImage input_image(ReadStbImagePreprocessorTestImage("apple.png"));
  for (int max_num_patches : {49, 4096}) {
    ImagePreprocessParameter parameter;
    parameter.SetPatchifyConfig({.patch_width = 16,
                                 .patch_height = 16,
                                 .max_num_patches = max_num_patches,
                                 .pooling_kernel_size = 3});
    ASSERT_OK_AND_ASSIGN(ImageSize size, preprocessor.GetResizedImageSize(
                                             input_image, parameter));
    ASSERT_OK_AND_ASSIGN(InputImage preprocessed,
                         preprocessor.Preprocess(input_image, parameter));
    ASSERT_OK_AND_ASSIGN(auto tensor_map,
                         preprocessed.GetPreprocessedImageTensorMap());
    auto positions_type = tensor_map->at("positions_xy").TensorType();
    ASSERT_TRUE(positions_type.HasValue());
    // The resized image is split into 16x16 patches.
    EXPECT_THAT(positions_type.Value().Layout().Dimensions(),
                ElementsAre(1, (size.width / 16) * (size.height / 16), 2));
  }
}

TEST(StbImagePreprocessorTest, GetResizedImageSizeWithPatchify) {
  StbImagePreprocessor preprocessor;
  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig({.patch_width = 16,
                               .patch_height = 16,
                               .max_num_patches = 49,
                               .pooling_kernel_size = 3});
  // The 1024x1024 test image is resized to 96x96 to fit 49 patches; see
  // PreprocessWithPatchifyResize.
  ASSERT_OK_AND_ASSIGN(
      ImageSize size,
      preprocessor.GetResizedImageSize(
          InputImage(ReadStbImagePreprocessorTestImage("apple.png")),
          parameter));
  EXPECT_EQ(size.width, 96);
  EXPECT_EQ(size.height, 96);
}

TEST(StbImagePreprocessorTest, GetResizedImageSizeWithTargetDimensions) {
  StbImagePreprocessor preprocessor;
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 112, 3});
  ASSERT_OK_AND_ASSIGN(
      ImageSize size,
      preprocessor.GetResizedImageSize(
          InputImage(ReadStbImagePreprocessorTestImage("apple.png")),
          parameter));
  EXPECT_EQ(size.width, 112);
  EXPECT_EQ(size.height, 224);
}

TEST(StbImagePreprocessorTest, GetResizedImageSizeFailsWithInvalidImage) {
  StbImagePreprocessor preprocessor;
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 224, 3});
  EXPECT_THAT(preprocessor.GetResizedImageSize(
                  InputImage(std::string("invalid_image_bytes")), parameter),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(StbImagePreprocessorTest,
     GetResizedImageSizeOfPreprocessedImageIsUnimplemented) {
  StbImagePreprocessor preprocessor;
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 112, 3});
  ASSERT_OK_AND_ASSIGN(
      InputImage preprocessed,
      preprocessor.Preprocess(
          InputImage(ReadStbImagePreprocessorTestImage("apple.png")),
          parameter));
  EXPECT_THAT(preprocessor.GetResizedImageSize(preprocessed, parameter),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(StbImagePreprocessorTest, DryRunPatchifiedImageMatchesPreprocess) {
  StbImagePreprocessor preprocessor;
  const InputImage input_image(ReadStbImagePreprocessorTestImage("apple.png"));
  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig({.patch_width = 16,
                               .patch_height = 16,
                               .max_num_patches = 49,
                               .pooling_kernel_size = 3});
  ASSERT_OK_AND_ASSIGN(InputImage preprocessed,
                       preprocessor.Preprocess(input_image, parameter));
  parameter.SetDryRun(true);
  ASSERT_OK_AND_ASSIGN(InputImage dry_run,
                       preprocessor.Preprocess(input_image, parameter));

  ASSERT_OK_AND_ASSIGN(auto preprocessed_map,
                       preprocessed.GetPreprocessedImageTensorMap());
  ASSERT_OK_AND_ASSIGN(auto dry_run_map,
                       dry_run.GetPreprocessedImageTensorMap());
  // Only the patch positions are computed in a dry run.
  EXPECT_FALSE(dry_run_map->contains("images"));
  auto preprocessed_type = preprocessed_map->at("positions_xy").TensorType();
  auto dry_run_type = dry_run_map->at("positions_xy").TensorType();
  ASSERT_TRUE(preprocessed_type.HasValue());
  ASSERT_TRUE(dry_run_type.HasValue());
  EXPECT_THAT(
      dry_run_type.Value().Layout().Dimensions(),
      ElementsAreArray(preprocessed_type.Value().Layout().Dimensions()));
}

TEST(StbImagePreprocessorTest, DryRunFixedSizeImageIsNotDecoded) {
  StbImagePreprocessor preprocessor;
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 112, 3});
  parameter.SetDryRun(true);
  ASSERT_OK_AND_ASSIGN(
      InputImage dry_run,
      preprocessor.Preprocess(
          InputImage(ReadStbImagePreprocessorTestImage("apple.png")),
          parameter));
  EXPECT_FALSE(dry_run.IsTensorBuffer());
  EXPECT_FALSE(dry_run.IsTensorBufferMap());

  // The image header is still validated.
  EXPECT_THAT(preprocessor.Preprocess(
                  InputImage(std::string("invalid_image_bytes")), parameter),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// Minimal valid 32x16 4:4:4 baseline JPEG with 4 solid 16x8 color quadrants:
//   top-left = Red (255,0,0),     top-right = Green (0,255,0)
//   bottom-left = Blue (0,0,255), bottom-right = Yellow (255,255,0)
std::string MakeQuadColorJpeg32x16() {
  static constexpr uint8_t kJpegBytes[] = {
      0xff, 0xd8, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01,
      0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
      0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
      0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
      0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
      0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xff,
      0xc0, 0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x20, 0x03, 0x01, 0x11, 0x00,
      0x02, 0x11, 0x00, 0x03, 0x11, 0x00, 0xff, 0xc4, 0x00, 0x1f, 0x00, 0x00,
      0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
      0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0x14, 0x10, 0x01, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00,
      0x00, 0x3f, 0x00, 0x93, 0x0a, 0x54, 0xea, 0xff, 0x00, 0x00, 0x00, 0x2a,
      0x4b, 0x4a, 0xcd, 0x62, 0xb4, 0x00, 0x02, 0x83, 0xb5, 0xea, 0x05, 0x56,
      0x00, 0x00, 0x17, 0x89, 0x96, 0x01, 0xd3, 0x4c, 0x00, 0x00, 0xff, 0xd9,
  };
  return std::string(std::begin(kJpegBytes), std::end(kJpegBytes));
}

void AppendU16(std::string& out, uint16_t v, bool little_endian) {
  if (little_endian) {
    out.push_back(static_cast<char>(v & 0xFF));
    out.push_back(static_cast<char>((v >> 8) & 0xFF));
  } else {
    out.push_back(static_cast<char>((v >> 8) & 0xFF));
    out.push_back(static_cast<char>(v & 0xFF));
  }
}

void AppendU32(std::string& out, uint32_t v, bool little_endian) {
  if (little_endian) {
    out.push_back(static_cast<char>(v & 0xFF));
    out.push_back(static_cast<char>((v >> 8) & 0xFF));
    out.push_back(static_cast<char>((v >> 16) & 0xFF));
    out.push_back(static_cast<char>((v >> 24) & 0xFF));
  } else {
    out.push_back(static_cast<char>((v >> 24) & 0xFF));
    out.push_back(static_cast<char>((v >> 16) & 0xFF));
    out.push_back(static_cast<char>((v >> 8) & 0xFF));
    out.push_back(static_cast<char>(v & 0xFF));
  }
}

std::string WrapApp1(absl::string_view payload) {
  std::string seg;
  seg.push_back(static_cast<char>(0xFF));
  seg.push_back(static_cast<char>(0xE1));
  const uint16_t len = static_cast<uint16_t>(payload.size() + 2);
  seg.push_back(static_cast<char>((len >> 8) & 0xFF));
  seg.push_back(static_cast<char>(len & 0xFF));
  seg.append(payload.data(), payload.size());
  return seg;
}

std::string MakeExifApp1(uint16_t orientation, bool little_endian,
                         bool include_preceding_tag = false,
                         uint16_t tag_type = 3, uint32_t tag_count = 1) {
  std::string payload("Exif\0\0", 6);
  payload.append(little_endian ? "II" : "MM", 2);
  AppendU16(payload, 42, little_endian);
  AppendU32(payload, 8, little_endian);  // IFD0 offset.
  AppendU16(payload, include_preceding_tag ? 2 : 1, little_endian);
  if (include_preceding_tag) {
    // Unrelated tag (0x010F Make) preceding Orientation.
    AppendU16(payload, 0x010F, little_endian);
    AppendU16(payload, 3, little_endian);
    AppendU32(payload, 1, little_endian);
    AppendU16(payload, 0, little_endian);
    AppendU16(payload, 0, little_endian);
  }
  AppendU16(payload, 0x0112, little_endian);
  AppendU16(payload, tag_type, little_endian);
  AppendU32(payload, tag_count, little_endian);
  AppendU16(payload, orientation, little_endian);
  AppendU16(payload, 0, little_endian);
  AppendU32(payload, 0, little_endian);  // Next IFD offset.
  return WrapApp1(payload);
}

std::string InjectAfterSoi(absl::string_view jpeg, absl::string_view segments) {
  std::string out;
  out.reserve(jpeg.size() + segments.size());
  out.append(jpeg, 0, 2);
  out.append(segments);
  out.append(jpeg, 2, jpeg.size() - 2);
  return out;
}

MATCHER_P3(HasPixelNear, x, y, expected, "") {
  if (x < 0 || y < 0 || x >= arg.width || y >= arg.height) {
    *result_listener << "pixel (" << x << "," << y << ") is out of bounds for "
                     << arg.width << "x" << arg.height;
    return false;
  }
  const size_t idx = (static_cast<size_t>(y) * arg.width + x) * 3;
  if (idx + 2 >= arg.pixels.size()) {
    *result_listener << "pixel buffer too small: size=" << arg.pixels.size();
    return false;
  }
  constexpr int kTolerance = 6;
  const int r = static_cast<int>(arg.pixels[idx + 0]);
  const int g = static_cast<int>(arg.pixels[idx + 1]);
  const int b = static_cast<int>(arg.pixels[idx + 2]);
  if (std::abs(r - expected[0]) > kTolerance ||
      std::abs(g - expected[1]) > kTolerance ||
      std::abs(b - expected[2]) > kTolerance) {
    *result_listener << "pixel at (" << x << "," << y << ") is (" << r << ","
                     << g << "," << b << "), expected (" << expected[0] << ","
                     << expected[1] << "," << expected[2] << ") +/- "
                     << kTolerance;
    return false;
  }
  return true;
}

TEST(StbImagePreprocessorTest, DecodeAndPreprocessHonorAllExifOrientations) {
  StbImagePreprocessor preprocessor;
  const std::string base_jpeg = MakeQuadColorJpeg32x16();

  constexpr std::array<int, 3> kRed = {255, 0, 0};
  constexpr std::array<int, 3> kGreen = {0, 255, 0};
  constexpr std::array<int, 3> kBlue = {0, 0, 255};
  constexpr std::array<int, 3> kYellow = {255, 255, 0};

  struct OrientationCase {
    uint16_t orientation;
    int expected_w;
    int expected_h;
    std::array<int, 3> tl;
    std::array<int, 3> tr;
    std::array<int, 3> bl;
    std::array<int, 3> br;
  };

  const std::vector<OrientationCase> cases = {
      {1, 32, 16, kRed, kGreen, kBlue, kYellow},
      {2, 32, 16, kGreen, kRed, kYellow, kBlue},
      {3, 32, 16, kYellow, kBlue, kGreen, kRed},
      {4, 32, 16, kBlue, kYellow, kRed, kGreen},
      {5, 16, 32, kRed, kBlue, kGreen, kYellow},
      {6, 16, 32, kBlue, kRed, kYellow, kGreen},
      {7, 16, 32, kYellow, kGreen, kBlue, kRed},
      {8, 16, 32, kGreen, kYellow, kRed, kBlue},
  };

  for (bool little_endian : {true, false}) {
    for (const auto& c : cases) {
      SCOPED_TRACE(testing::Message() << "orientation=" << c.orientation
                                      << " little_endian=" << little_endian);
      const std::string jpeg =
          InjectAfterSoi(base_jpeg, MakeExifApp1(c.orientation, little_endian));

      ASSERT_OK_AND_ASSIGN(const DecodedImage decoded,
                           preprocessor.Decode(jpeg));
      EXPECT_EQ(decoded.width, c.expected_w);
      EXPECT_EQ(decoded.height, c.expected_h);
      EXPECT_THAT(decoded, HasPixelNear(0, 0, c.tl));
      EXPECT_THAT(decoded, HasPixelNear(c.expected_w - 1, 0, c.tr));
      EXPECT_THAT(decoded, HasPixelNear(0, c.expected_h - 1, c.bl));
      EXPECT_THAT(decoded,
                  HasPixelNear(c.expected_w - 1, c.expected_h - 1, c.br));

      // Verify Preprocess() also applies EXIF orientation to the output tensor.
      ImagePreprocessParameter param;
      param.SetTargetDimensions({1, c.expected_h, c.expected_w, 3});
      ASSERT_OK_AND_ASSIGN(InputImage processed,
                           preprocessor.Preprocess(InputImage(jpeg), param));
      ASSERT_OK_AND_ASSIGN(auto tensor, processed.GetPreprocessedImageTensor());
      auto lock = ::litert::TensorBufferScopedLock::Create(
          *tensor, ::litert::TensorBuffer::LockMode::kRead);
      ASSERT_TRUE(lock.HasValue());
      const float* data = static_cast<const float*>(lock->second);
      auto expect_tensor_corner = [&](int x, int y,
                                      std::array<int, 3> expected) {
        const size_t idx = (static_cast<size_t>(y) * c.expected_w + x) * 3;
        EXPECT_NEAR(data[idx + 0], expected[0] / 255.0f, 0.03f);
        EXPECT_NEAR(data[idx + 1], expected[1] / 255.0f, 0.03f);
        EXPECT_NEAR(data[idx + 2], expected[2] / 255.0f, 0.03f);
      };
      expect_tensor_corner(0, 0, c.tl);
      expect_tensor_corner(c.expected_w - 1, 0, c.tr);
      expect_tensor_corner(0, c.expected_h - 1, c.bl);
      expect_tensor_corner(c.expected_w - 1, c.expected_h - 1, c.br);
    }
  }
}

TEST(StbImagePreprocessorTest,
     ExifParsingSkipsXmpAndHandlesMultipleIfdTagsAndPadding) {
  StbImagePreprocessor preprocessor;
  const std::string base_jpeg = MakeQuadColorJpeg32x16();
  const std::string xmp_app1 =
      WrapApp1(absl::string_view("http://ns.adobe.com/xap/1.0/\0<x/>", 33));
  // Extra 0xFF padding byte before XMP APP1 + EXIF APP1 with a preceding IFD0
  // tag.
  std::string segments;
  segments.push_back(static_cast<char>(0xFF));
  segments.append(xmp_app1);
  segments.append(MakeExifApp1(/*orientation=*/6, /*little_endian=*/false,
                               /*include_preceding_tag=*/true));

  const std::string jpeg = InjectAfterSoi(base_jpeg, segments);
  ASSERT_OK_AND_ASSIGN(const DecodedImage decoded, preprocessor.Decode(jpeg));
  EXPECT_EQ(decoded.width, 16);
  EXPECT_EQ(decoded.height, 32);
  EXPECT_THAT(decoded,
              HasPixelNear(0, 0, (std::array<int, 3>{0, 0, 255})));  // Blue TL.
  EXPECT_THAT(decoded,
              HasPixelNear(15, 0, (std::array<int, 3>{255, 0, 0})));  // Red TR.
  EXPECT_THAT(
      decoded,
      HasPixelNear(0, 31, (std::array<int, 3>{255, 255, 0})));  // Yellow BL.
  EXPECT_THAT(
      decoded,
      HasPixelNear(15, 31, (std::array<int, 3>{0, 255, 0})));  // Green BR.
}

TEST(StbImagePreprocessorTest, GetResizedImageSizeAndDryRunHonorExifSwap) {
  StbImagePreprocessor preprocessor;
  const std::string base_jpeg = MakeQuadColorJpeg32x16();

  ImagePreprocessParameter param;
  param.SetPatchifyConfig({.patch_width = 16,
                           .patch_height = 16,
                           .max_num_patches = 2,
                           .pooling_kernel_size = 1});

  const std::string upright_jpeg =
      InjectAfterSoi(base_jpeg, MakeExifApp1(1, /*little_endian=*/true));
  ASSERT_OK_AND_ASSIGN(
      ImageSize upright_size,
      preprocessor.GetResizedImageSize(InputImage(upright_jpeg), param));
  EXPECT_EQ(upright_size.width, 32);
  EXPECT_EQ(upright_size.height, 16);

  ASSERT_OK_AND_ASSIGN(
      InputImage upright_prep,
      preprocessor.Preprocess(InputImage(upright_jpeg), param));
  ASSERT_OK_AND_ASSIGN(auto upright_prep_map,
                       upright_prep.GetPreprocessedImageTensorMap());
  auto upright_pos_lock = ::litert::TensorBufferScopedLock::Create(
      upright_prep_map->at("positions_xy"),
      ::litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(upright_pos_lock.HasValue());
  const int32_t* upright_pos =
      static_cast<const int32_t*>(upright_pos_lock->second);
  // 32x16 with 16x16 patches -> 2 columns x 1 row: (0,0) and (1,0).
  EXPECT_EQ(upright_pos[0], 0);
  EXPECT_EQ(upright_pos[1], 0);
  EXPECT_EQ(upright_pos[2], 1);
  EXPECT_EQ(upright_pos[3], 0);

  for (uint16_t orientation : {5, 6, 7, 8}) {
    const std::string rotated_jpeg = InjectAfterSoi(
        base_jpeg, MakeExifApp1(orientation, /*little_endian=*/true));
    ASSERT_OK_AND_ASSIGN(
        ImageSize rotated_size,
        preprocessor.GetResizedImageSize(InputImage(rotated_jpeg), param));
    EXPECT_EQ(rotated_size.width, 16);
    EXPECT_EQ(rotated_size.height, 32);

    ASSERT_OK_AND_ASSIGN(
        InputImage preprocessed,
        preprocessor.Preprocess(InputImage(rotated_jpeg), param));
    ASSERT_OK_AND_ASSIGN(auto prep_map,
                         preprocessed.GetPreprocessedImageTensorMap());
    auto prep_pos_type = prep_map->at("positions_xy").TensorType();
    ASSERT_TRUE(prep_pos_type.HasValue());
    auto pos_lock = ::litert::TensorBufferScopedLock::Create(
        prep_map->at("positions_xy"), ::litert::TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(pos_lock.HasValue());
    const int32_t* pos = static_cast<const int32_t*>(pos_lock->second);
    // 16x32 with 16x16 patches -> 1 column x 2 rows: (0,0) and (0,1).
    EXPECT_EQ(pos[0], 0);
    EXPECT_EQ(pos[1], 0);
    EXPECT_EQ(pos[2], 0);
    EXPECT_EQ(pos[3], 1);

    ImagePreprocessParameter dry_param = param;
    dry_param.SetDryRun(true);
    ASSERT_OK_AND_ASSIGN(
        InputImage dry_run,
        preprocessor.Preprocess(InputImage(rotated_jpeg), dry_param));
    ASSERT_OK_AND_ASSIGN(auto dry_map, dry_run.GetPreprocessedImageTensorMap());
    auto dry_pos_type = dry_map->at("positions_xy").TensorType();
    ASSERT_TRUE(dry_pos_type.HasValue());
    EXPECT_THAT(dry_pos_type.Value().Layout().Dimensions(),
                ElementsAreArray(prep_pos_type.Value().Layout().Dimensions()));
    EXPECT_THAT(dry_pos_type.Value().Layout().Dimensions(),
                ElementsAre(1, 2, 2));
  }
}

TEST(StbImagePreprocessorTest, PreprocessRotatedJpegWithNonThreeChannels) {
  StbImagePreprocessor preprocessor;
  const std::string rotated_jpeg = InjectAfterSoi(
      MakeQuadColorJpeg32x16(), MakeExifApp1(6, /*little_endian=*/true));

  for (int channels : {1, 4}) {
    SCOPED_TRACE(testing::Message() << "channels=" << channels);
    ImagePreprocessParameter param;
    param.SetTargetDimensions({1, 32, 16, channels});
    ASSERT_OK_AND_ASSIGN(
        InputImage processed,
        preprocessor.Preprocess(InputImage(rotated_jpeg), param));
    ASSERT_OK_AND_ASSIGN(auto tensor, processed.GetPreprocessedImageTensor());
    auto tensor_type = tensor->TensorType();
    ASSERT_TRUE(tensor_type.HasValue());
    EXPECT_THAT(tensor_type.Value().Layout().Dimensions(),
                ElementsAre(1, 32, 16, channels));

    auto lock = ::litert::TensorBufferScopedLock::Create(
        *tensor, ::litert::TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(lock.HasValue());
    const float* data = static_cast<const float*>(lock->second);
    if (channels == 4) {
      // Orientation 6 places Blue (0,0,255) at top-left and Red (255,0,0) at
      // top-right, with opaque alpha = 1.0.
      EXPECT_NEAR(data[0], 0.0f, 0.03f);
      EXPECT_NEAR(data[1], 0.0f, 0.03f);
      EXPECT_NEAR(data[2], 1.0f, 0.03f);
      EXPECT_NEAR(data[3], 1.0f, 0.03f);
      const size_t tr_idx = 15 * 4;
      EXPECT_NEAR(data[tr_idx + 0], 1.0f, 0.03f);
      EXPECT_NEAR(data[tr_idx + 1], 0.0f, 0.03f);
      EXPECT_NEAR(data[tr_idx + 2], 0.0f, 0.03f);
      EXPECT_NEAR(data[tr_idx + 3], 1.0f, 0.03f);
    } else {
      // Grayscale: Blue (0,0,255) at TL has much lower luminance than Yellow
      // (255,255,0) at BL.
      const float tl_luma = data[0];
      const float bl_luma = data[31 * 16];
      EXPECT_LT(tl_luma, 0.25f);
      EXPECT_GT(bl_luma, 0.75f);
    }
  }
}

TEST(StbImagePreprocessorTest, ParseJpegExifOrientationSecurityGuards) {
  // Non-JPEG / truncated SOI.
  EXPECT_EQ(internal::ParseJpegExifOrientation(""), 1);
  EXPECT_EQ(internal::ParseJpegExifOrientation("\xFF"), 1);
  EXPECT_EQ(internal::ParseJpegExifOrientation("\x89PNG"), 1);

  // Non-0xFF junk byte immediately after SOI.
  EXPECT_EQ(internal::ParseJpegExifOrientation(
                absl::string_view("\xFF\xD8\x00\xE1", 4)),
            1);

  // 0xFF fill bytes reaching EOF (pos >= size).
  EXPECT_EQ(internal::ParseJpegExifOrientation(
                absl::string_view("\xFF\xD8\xFF\xFF\xFF", 5)),
            1);

  // Standalone markers (0x01 TEM, 0xD0 RST0, 0xD8 SOI) before valid EXIF APP1.
  {
    std::string bytes = "\xFF\xD8\xFF\x01\xFF\xD0\xFF\xD8";
    bytes.append(MakeExifApp1(6, /*little_endian=*/true));
    EXPECT_EQ(internal::ParseJpegExifOrientation(bytes), 6);
  }

  // Stop at EOI (0xD9) or SOS (0xDA) before any EXIF APP1.
  {
    std::string eoi_bytes = "\xFF\xD8\xFF\xD9";
    eoi_bytes.append(MakeExifApp1(6, /*little_endian=*/true));
    EXPECT_EQ(internal::ParseJpegExifOrientation(eoi_bytes), 1);

    std::string sos_bytes = "\xFF\xD8\xFF\xDA";
    sos_bytes.append(MakeExifApp1(6, /*little_endian=*/true));
    EXPECT_EQ(internal::ParseJpegExifOrientation(sos_bytes), 1);
  }

  // 0xFF 0x00 stuffed byte outside entropy scan.
  EXPECT_EQ(internal::ParseJpegExifOrientation(
                absl::string_view("\xFF\xD8\xFF\x00\x00\x04", 6)),
            1);

  // Truncated segment length (size - pos < 2).
  EXPECT_EQ(internal::ParseJpegExifOrientation(
                absl::string_view("\xFF\xD8\xFF\xE1\x00", 5)),
            1);

  // Invalid segment length (seg_len < 2).
  EXPECT_EQ(internal::ParseJpegExifOrientation(
                absl::string_view("\xFF\xD8\xFF\xE1\x00\x01", 6)),
            1);

  // Segment length exceeding remaining buffer (seg_len - 2 > size - (pos + 2)).
  EXPECT_EQ(internal::ParseJpegExifOrientation(
                absl::string_view("\xFF\xD8\xFF\xE1\x00\x20\x00\x00", 8)),
            1);

  // IFD0 offset == 0xFFFFFFFF (overflow guard).
  {
    std::string payload("Exif\0\0II", 8);
    AppendU16(payload, 42, true);
    AppendU32(payload, 0xFFFFFFFFu, true);
    std::string bytes = "\xFF\xD8";
    bytes.append(WrapApp1(payload));
    EXPECT_EQ(internal::ParseJpegExifOrientation(bytes), 1);
  }

  // Huge entry_count == 0xFFFF clamped to available bytes in TIFF payload.
  {
    std::string payload("Exif\0\0II", 8);
    AppendU16(payload, 42, true);
    AppendU32(payload, 8, true);
    AppendU16(payload, 0xFFFFu, true);
    std::string bytes = "\xFF\xD8";
    bytes.append(WrapApp1(payload));
    EXPECT_EQ(internal::ParseJpegExifOrientation(bytes), 1);
  }

  // Exact boundary ifd0_offset == tiff_len - 2 (fits 2-byte entry count = 0)
  // and ifd0_offset == tiff_len - 1 (rejected by tiff_len - ifd0_offset < 2).
  {
    std::string payload_exact("Exif\0\0II", 8);
    AppendU16(payload_exact, 42, true);
    AppendU32(payload_exact, 8, true);
    AppendU16(payload_exact, 0, true);  // tiff_len == 10, ifd0_offset == 8.
    std::string bytes_exact = "\xFF\xD8";
    bytes_exact.append(WrapApp1(payload_exact));
    EXPECT_EQ(internal::ParseJpegExifOrientation(bytes_exact), 1);

    std::string payload_short("Exif\0\0II", 8);
    AppendU16(payload_short, 42, true);
    AppendU32(payload_short, 8, true);
    payload_short.push_back(0);  // tiff_len == 9, ifd0_offset == 8.
    std::string bytes_short = "\xFF\xD8";
    bytes_short.append(WrapApp1(payload_short));
    EXPECT_EQ(internal::ParseJpegExifOrientation(bytes_short), 1);
  }
}

TEST(StbImagePreprocessorTest, MalformedExifFallsBackToOrientationOne) {
  StbImagePreprocessor preprocessor;
  const std::string base_jpeg = MakeQuadColorJpeg32x16();

  std::vector<std::string> bad_segments;
  // 1. Out-of-range orientation values (0 and 9).
  bad_segments.push_back(MakeExifApp1(0, true));
  bad_segments.push_back(MakeExifApp1(9, false));
  // 2. Wrong EXIF tag type (LONG instead of SHORT) and count (2 instead of 1).
  bad_segments.push_back(MakeExifApp1(6, true, false, /*tag_type=*/4, 1));
  bad_segments.push_back(MakeExifApp1(6, true, false, /*tag_type=*/3, 2));
  // 3. Invalid TIFF byte order ("XX").
  {
    std::string p("Exif\0\0XX\x2a\0\x08\0\0\0", 14);
    bad_segments.push_back(WrapApp1(p));
  }
  // 4. Invalid TIFF magic (43 instead of 42).
  {
    std::string p("Exif\0\0II", 8);
    AppendU16(p, 43, true);
    AppendU32(p, 8, true);
    bad_segments.push_back(WrapApp1(p));
  }
  // 5. Out-of-bounds IFD0 offset.
  {
    std::string p("Exif\0\0II", 8);
    AppendU16(p, 42, true);
    AppendU32(p, 9999, true);
    bad_segments.push_back(WrapApp1(p));
  }
  // 6. Valid EXIF APP1 without an Orientation tag.
  {
    std::string p("Exif\0\0II", 8);
    AppendU16(p, 42, true);
    AppendU32(p, 8, true);
    AppendU16(p, 1, true);
    AppendU16(p, 0x010F, true);
    AppendU16(p, 3, true);
    AppendU32(p, 1, true);
    AppendU16(p, 0, true);
    AppendU16(p, 0, true);
    bad_segments.push_back(WrapApp1(p));
  }
  // 7. Truncated EXIF APP1 payload (too short for TIFF header).
  bad_segments.push_back(WrapApp1(absl::string_view("Exif\0\0II", 8)));

  for (size_t i = 0; i < bad_segments.size(); ++i) {
    SCOPED_TRACE(testing::Message() << "bad_segment_index=" << i);
    const std::string jpeg = InjectAfterSoi(base_jpeg, bad_segments[i]);
    ASSERT_OK_AND_ASSIGN(const DecodedImage decoded, preprocessor.Decode(jpeg));
    EXPECT_EQ(decoded.width, 32);
    EXPECT_EQ(decoded.height, 16);
    EXPECT_THAT(decoded, HasPixelNear(0, 0, (std::array<int, 3>{255, 0, 0})));
  }
}

uint32_t ComputePngCrc32(absl::string_view data) {
  uint32_t crc = 0xFFFFFFFFu;
  for (char ch : data) {
    crc ^= static_cast<uint8_t>(ch);
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
    }
  }
  return ~crc;
}

std::string MakePngChunk(absl::string_view type, absl::string_view payload) {
  std::string chunk;
  chunk.reserve(12 + payload.size());
  AppendU32(chunk, static_cast<uint32_t>(payload.size()),
            /*little_endian=*/false);
  chunk.append(type.data(), 4);
  chunk.append(payload.data(), payload.size());
  const uint32_t crc = ComputePngCrc32(
      absl::string_view(chunk).substr(4, 4 + payload.size()));
  AppendU32(chunk, crc, /*little_endian=*/false);
  return chunk;
}

std::string MakeTiffExifPayload(uint16_t orientation, bool little_endian) {
  std::string tiff;
  tiff.append(little_endian ? "II" : "MM", 2);
  AppendU16(tiff, 42, little_endian);
  AppendU32(tiff, 8, little_endian);
  AppendU16(tiff, 1, little_endian);
  AppendU16(tiff, 0x0112, little_endian);
  AppendU16(tiff, 3, little_endian);
  AppendU32(tiff, 1, little_endian);
  AppendU16(tiff, orientation, little_endian);
  AppendU16(tiff, 0, little_endian);
  AppendU32(tiff, 0, little_endian);
  return tiff;
}

// Builds a valid uncompressed-zlib 4x2 RGB PNG with 4 solid 2x1 quadrants:
//   top-left = Red (255,0,0),     top-right = Green (0,255,0)
//   bottom-left = Blue (0,0,255), bottom-right = Yellow (255,255,0)
// Optionally inserts an `eXIf` chunk before or after `IDAT`.
std::string MakeQuadColorPng4x2(absl::string_view exif_tiff = "",
                                bool exif_after_idat = false) {
  std::string png = "\x89PNG\r\n\x1a\n";

  std::string ihdr;
  AppendU32(ihdr, 4, /*little_endian=*/false);  // width
  AppendU32(ihdr, 2, /*little_endian=*/false);  // height
  ihdr.push_back(8);                            // bit depth
  ihdr.push_back(2);                            // color type = RGB
  ihdr.push_back(0);                            // compression
  ihdr.push_back(0);                            // filter
  ihdr.push_back(0);                            // interlace
  png.append(MakePngChunk("IHDR", ihdr));

  if (!exif_tiff.empty() && !exif_after_idat) {
    png.append(MakePngChunk("eXIf", exif_tiff));
  }

  // Two scanlines: filter byte (0) + 4 RGB pixels per row = 13 bytes/row.
  const uint8_t raw_scanlines[] = {
      0, 255, 0, 0,   255, 0, 0,   0, 255, 0,   0, 255, 0,
      0, 0,   0, 255, 0,   0, 255, 255, 255, 0, 255, 255, 0,
  };
  constexpr uint16_t kRawLen = sizeof(raw_scanlines);
  std::string zlib;
  zlib.push_back(static_cast<char>(0x78));  // CMF
  zlib.push_back(static_cast<char>(0x01));  // FLG
  zlib.push_back(static_cast<char>(0x01));  // BFINAL=1, BTYPE=00 (stored)
  AppendU16(zlib, kRawLen, /*little_endian=*/true);
  AppendU16(zlib, static_cast<uint16_t>(~kRawLen), /*little_endian=*/true);
  zlib.append(reinterpret_cast<const char*>(raw_scanlines), kRawLen);
  uint32_t s1 = 1;
  uint32_t s2 = 0;
  for (uint8_t b : raw_scanlines) {
    s1 = (s1 + b) % 65521u;
    s2 = (s2 + s1) % 65521u;
  }
  AppendU32(zlib, (s2 << 16) | s1, /*little_endian=*/false);
  png.append(MakePngChunk("IDAT", zlib));

  if (!exif_tiff.empty() && exif_after_idat) {
    png.append(MakePngChunk("eXIf", exif_tiff));
  }
  png.append(MakePngChunk("IEND", ""));
  return png;
}

TEST(StbImagePreprocessorTest, DecodeAndPreprocessHonorPngExifOrientations) {
  StbImagePreprocessor preprocessor;

  constexpr std::array<int, 3> kRed = {255, 0, 0};
  constexpr std::array<int, 3> kGreen = {0, 255, 0};
  constexpr std::array<int, 3> kBlue = {0, 0, 255};
  constexpr std::array<int, 3> kYellow = {255, 255, 0};

  struct OrientationCase {
    uint16_t orientation;
    int expected_w;
    int expected_h;
    std::array<int, 3> tl;
    std::array<int, 3> tr;
    std::array<int, 3> bl;
    std::array<int, 3> br;
  };

  const std::vector<OrientationCase> cases = {
      {1, 4, 2, kRed, kGreen, kBlue, kYellow},
      {2, 4, 2, kGreen, kRed, kYellow, kBlue},
      {3, 4, 2, kYellow, kBlue, kGreen, kRed},
      {4, 4, 2, kBlue, kYellow, kRed, kGreen},
      {5, 2, 4, kRed, kBlue, kGreen, kYellow},
      {6, 2, 4, kBlue, kRed, kYellow, kGreen},
      {7, 2, 4, kYellow, kGreen, kBlue, kRed},
      {8, 2, 4, kGreen, kYellow, kRed, kBlue},
  };

  for (bool little_endian : {true, false}) {
    for (bool after_idat : {false, true}) {
      for (const auto& c : cases) {
        SCOPED_TRACE(testing::Message()
                     << "orientation=" << c.orientation
                     << " little_endian=" << little_endian
                     << " after_idat=" << after_idat);
        const std::string png = MakeQuadColorPng4x2(
            MakeTiffExifPayload(c.orientation, little_endian), after_idat);

        ASSERT_OK_AND_ASSIGN(const DecodedImage decoded,
                             preprocessor.Decode(png));
        EXPECT_EQ(decoded.width, c.expected_w);
        EXPECT_EQ(decoded.height, c.expected_h);
        EXPECT_THAT(decoded, HasPixelNear(0, 0, c.tl));
        EXPECT_THAT(decoded, HasPixelNear(c.expected_w - 1, 0, c.tr));
        EXPECT_THAT(decoded, HasPixelNear(0, c.expected_h - 1, c.bl));
        EXPECT_THAT(decoded,
                    HasPixelNear(c.expected_w - 1, c.expected_h - 1, c.br));

        ImagePreprocessParameter param;
        param.SetTargetDimensions({1, c.expected_h, c.expected_w, 3});
        ASSERT_OK_AND_ASSIGN(InputImage processed,
                             preprocessor.Preprocess(InputImage(png), param));
        ASSERT_OK_AND_ASSIGN(auto tensor,
                             processed.GetPreprocessedImageTensor());
        auto lock = ::litert::TensorBufferScopedLock::Create(
            *tensor, ::litert::TensorBuffer::LockMode::kRead);
        ASSERT_TRUE(lock.HasValue());
        const float* data = static_cast<const float*>(lock->second);
        auto expect_tensor_corner = [&](int x, int y,
                                        std::array<int, 3> expected) {
          const size_t idx = (static_cast<size_t>(y) * c.expected_w + x) * 3;
          EXPECT_NEAR(data[idx + 0], expected[0] / 255.0f, 0.01f);
          EXPECT_NEAR(data[idx + 1], expected[1] / 255.0f, 0.01f);
          EXPECT_NEAR(data[idx + 2], expected[2] / 255.0f, 0.01f);
        };
        expect_tensor_corner(0, 0, c.tl);
        expect_tensor_corner(c.expected_w - 1, 0, c.tr);
        expect_tensor_corner(0, c.expected_h - 1, c.bl);
        expect_tensor_corner(c.expected_w - 1, c.expected_h - 1, c.br);
      }
    }
  }
}

TEST(StbImagePreprocessorTest, GetResizedImageSizeHonorsPngExifSwap) {
  StbImagePreprocessor preprocessor;
  ImagePreprocessParameter param;
  param.SetPatchifyConfig({.patch_width = 2,
                           .patch_height = 2,
                           .max_num_patches = 2,
                           .pooling_kernel_size = 1});

  const std::string upright_png = MakeQuadColorPng4x2();
  ASSERT_OK_AND_ASSIGN(
      ImageSize upright_size,
      preprocessor.GetResizedImageSize(InputImage(upright_png), param));
  EXPECT_EQ(upright_size.width, 4);
  EXPECT_EQ(upright_size.height, 2);

  const std::string rotated_png =
      MakeQuadColorPng4x2(MakeTiffExifPayload(6, /*little_endian=*/true));
  ASSERT_OK_AND_ASSIGN(
      ImageSize rotated_size,
      preprocessor.GetResizedImageSize(InputImage(rotated_png), param));
  EXPECT_EQ(rotated_size.width, 2);
  EXPECT_EQ(rotated_size.height, 4);
}

TEST(StbImagePreprocessorTest, ParsePngExifOrientationSecurityGuards) {
  // Non-PNG / truncated signature.
  EXPECT_EQ(internal::ParsePngExifOrientation(""), 1);
  EXPECT_EQ(internal::ParsePngExifOrientation("\x89PNG\r\n"), 1);
  EXPECT_EQ(internal::ParsePngExifOrientation("\xFF\xD8\xFF\xE0"), 1);

  // Truncated chunk header / missing CRC.
  EXPECT_EQ(internal::ParsePngExifOrientation(
                absl::string_view("\x89PNG\r\n\x1a\n\x00\x00\x00", 11)),
            1);

  // Chunk length > 2^31 - 1 (high bit set).
  EXPECT_EQ(internal::ParsePngExifOrientation(absl::string_view(
                "\x89PNG\r\n\x1a\n\x80\x00\x00\x00" "eXIf\x00\x00\x00\x00",
                20)),
            1);

  // Chunk length exceeding remaining buffer.
  EXPECT_EQ(internal::ParsePngExifOrientation(absl::string_view(
                "\x89PNG\r\n\x1a\n\x00\x00\x00\x40" "eXIfII*\x00", 20)),
            1);

  // Malformed TIFF inside eXIf falls back to 1.
  {
    std::string bad_png = "\x89PNG\r\n\x1a\n";
    bad_png.append(MakePngChunk("eXIf", "not_a_tiff"));
    bad_png.append(MakePngChunk("IEND", ""));
    EXPECT_EQ(internal::ParsePngExifOrientation(bad_png), 1);
  }

  // eXIf chunk placed after IEND is ignored.
  {
    std::string trailing_exif = MakeQuadColorPng4x2();
    trailing_exif.append(
        MakePngChunk("eXIf", MakeTiffExifPayload(6, /*little_endian=*/true)));
    EXPECT_EQ(internal::ParsePngExifOrientation(trailing_exif), 1);
  }

  // Large PNGs (>1024 chunks, e.g. >8 MiB of 8 KiB libpng IDAT chunks) still
  // find post-IDAT eXIf chunks, while pathological streams beyond 65536 chunks
  // remain bounded and fall back to orientation 1.
  {
    const std::string empty_ancillary = MakePngChunk("tEXt", "");
    std::string large_png = "\x89PNG\r\n\x1a\n";
    large_png.reserve(8 + 2000 * empty_ancillary.size() + 64);
    for (int i = 0; i < 2000; ++i) {
      large_png.append(empty_ancillary);
    }
    large_png.append(
        MakePngChunk("eXIf", MakeTiffExifPayload(6, /*little_endian=*/true)));
    large_png.append(MakePngChunk("IEND", ""));
    EXPECT_EQ(internal::ParsePngExifOrientation(large_png), 6);

    std::string many_chunks = "\x89PNG\r\n\x1a\n";
    many_chunks.reserve(8 + 65537 * empty_ancillary.size() + 64);
    for (int i = 0; i < 65537; ++i) {
      many_chunks.append(empty_ancillary);
    }
    many_chunks.append(
        MakePngChunk("eXIf", MakeTiffExifPayload(6, /*little_endian=*/true)));
    many_chunks.append(MakePngChunk("IEND", ""));
    EXPECT_EQ(internal::ParsePngExifOrientation(many_chunks), 1);
  }
}

}  // namespace
}  // namespace litert::support
