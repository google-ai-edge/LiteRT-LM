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

#include "support/preprocessor/skia_image_preprocessor.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <ios>
#include <sstream>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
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

TEST(SkiaImagePreprocessorTest, PreprocessSuccess) {
  SkiaImagePreprocessor preprocessor;

  // Load the image file.
  const std::string image_path =
      (std::filesystem::path(::testing::SrcDir()) / kTestdataDir / "apple.bmp")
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
  EXPECT_EQ(buffer_type.Value(), TensorBufferType::kHostMemory);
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
  const float expected_0_0_r = 0.26274511f;
  const float expected_0_0_g = 0.19607843f;
  const float expected_0_0_b = 0.11764705f;
  int idx_0_0 = get_pixel_index(0, 0);
  EXPECT_NEAR(data[idx_0_0 + 0], expected_0_0_r, kTolerance) << "R at (0,0)";
  EXPECT_NEAR(data[idx_0_0 + 1], expected_0_0_g, kTolerance) << "G at (0,0)";
  EXPECT_NEAR(data[idx_0_0 + 2], expected_0_0_b, kTolerance) << "B at (0,0)";

  // --- Sample 2: Top-Right Pixel (0, 223) ---
  const float expected_0_223_r = 0.96470588f;
  const float expected_0_223_g = 0.96078432f;
  const float expected_0_223_b = 0.94901961f;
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
  const float expected_223_0_r = 0.42745098f;
  const float expected_223_0_g = 0.27058824f;
  const float expected_223_0_b = 0.17254902f;
  int idx_223_0 = get_pixel_index(height - 1, 0);
  EXPECT_NEAR(data[idx_223_0 + 0], expected_223_0_r, kTolerance)
      << "R at (223,0)";
  EXPECT_NEAR(data[idx_223_0 + 1], expected_223_0_g, kTolerance)
      << "G at (223,0)";
  EXPECT_NEAR(data[idx_223_0 + 2], expected_223_0_b, kTolerance)
      << "B at (223,0)";

  // --- Sample 5: Bottom-Right Pixel (223, 223) ---
  const float expected_223_223_r = 0.72549021f;
  const float expected_223_223_g = 0.65882354f;
  const float expected_223_223_b = 0.58431375f;
  int idx_223_223 = get_pixel_index(height - 1, width - 1);
  EXPECT_NEAR(data[idx_223_223 + 0], expected_223_223_r, kTolerance)
      << "R at (223,223)";
  EXPECT_NEAR(data[idx_223_223 + 1], expected_223_223_g, kTolerance)
      << "G at (223,223)";
  EXPECT_NEAR(data[idx_223_223 + 2], expected_223_223_b, kTolerance)
      << "B at (223,223)";
}

TEST(SkiaImagePreprocessorTest, PreprocessSuccessPng) {
  SkiaImagePreprocessor preprocessor;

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
  auto res = preprocessor.Preprocess(input_image, parameter);
  ASSERT_OK(res.status());
}

TEST(SkiaImagePreprocessorTest, PreprocessFailedWithInvalidDimensions) {
  SkiaImagePreprocessor preprocessor;
  std::string dummy_bytes = "dummy";
  // Invalid dimensions size (e.g., missing channels).
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 224});

  EXPECT_THAT(preprocessor.Preprocess(InputImage(dummy_bytes), parameter),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(SkiaImagePreprocessorTest, PreprocessFailedWithInvalidImage) {
  SkiaImagePreprocessor preprocessor;
  std::string invalid_image_bytes = "invalid_image_bytes";
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 224, 3});

  EXPECT_THAT(
      preprocessor.Preprocess(InputImage(invalid_image_bytes), parameter),
      StatusIs(absl::StatusCode::kInvalidArgument, "Failed to decode image."));
}

TEST(SkiaImagePreprocessorTest, PreprocessWithPatchify) {
  SkiaImagePreprocessor preprocessor;

  // Load the image file.
  const std::string image_path =
      (std::filesystem::path(::testing::SrcDir()) / kTestdataDir / "apple.bmp")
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
  // The apple.bmp is 1024x1024.
  // With pooling_kernel_size = 3 and patch_size = 16,
  // GetAspectRatioPreservingSize returns 1008x1008 (since 1024 is rounded down
  // to multiple of 3*16 = 48, which is 1008). 1008 / 16 = 63. 63 * 63 = 3969
  // patches. 16 * 16 * 3 = 768 elements per patch.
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

  size_t num_elements = 3969 * 768;
  for (size_t i = 0; i < num_elements; ++i) {
    EXPECT_GE(data[i], 0.0f);
    EXPECT_LE(data[i], 1.0f);
  }
}

TEST(SkiaImagePreprocessorTest, PreprocessWithPatchifyResize) {
  SkiaImagePreprocessor preprocessor;

  // Load the image file.
  const std::string image_path =
      (std::filesystem::path(::testing::SrcDir()) / kTestdataDir / "apple.bmp")
          .string();
  std::ifstream file_stream(image_path, std::ios::binary);
  ASSERT_TRUE(file_stream.is_open())
      << "Failed to open image file: " << image_path;
  std::stringstream buffer;
  buffer << file_stream.rdbuf();
  std::string image_bytes = buffer.str();

  ImagePreprocessParameter parameter;
  // Max 49 patches means it should resize.
  // With patch_size = 16, pooling_kernel_size = 3, side_mult = 48.
  // Max px = 49 * 256 = 12544.
  // Square image target side = sqrt(12544) = 112.
  // Multiple of 48 below 112 is 96.
  // So it should resize to 96x96.
  // 96 / 16 = 6. 6 * 6 = 36 patches.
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

  // Verify image values range.
  auto images_lock = ::litert::TensorBufferScopedLock::Create(
      images_tensor, ::litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(images_lock.HasValue());
  const float* data = reinterpret_cast<const float*>(images_lock->second);
  size_t num_elements = 36 * 768;
  for (size_t i = 0; i < num_elements; ++i) {
    EXPECT_GE(data[i], 0.0f);
    EXPECT_LE(data[i], 1.0f);
  }
}

std::string ReadSkiaImagePreprocessorTestImage(absl::string_view name) {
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

TEST(SkiaImagePreprocessorTest,
     GetResizedImageSizeMatchesPatchifiedPreprocess) {
  SkiaImagePreprocessor preprocessor;
  const InputImage input_image(ReadSkiaImagePreprocessorTestImage("apple.bmp"));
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

TEST(SkiaImagePreprocessorTest, GetResizedImageSizeWithPatchify) {
  SkiaImagePreprocessor preprocessor;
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
          InputImage(ReadSkiaImagePreprocessorTestImage("apple.bmp")),
          parameter));
  EXPECT_EQ(size.width, 96);
  EXPECT_EQ(size.height, 96);
}

TEST(SkiaImagePreprocessorTest, GetResizedImageSizeWithTargetDimensions) {
  SkiaImagePreprocessor preprocessor;
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 112, 3});
  ASSERT_OK_AND_ASSIGN(
      ImageSize size,
      preprocessor.GetResizedImageSize(
          InputImage(ReadSkiaImagePreprocessorTestImage("apple.bmp")),
          parameter));
  EXPECT_EQ(size.width, 112);
  EXPECT_EQ(size.height, 224);
}

TEST(SkiaImagePreprocessorTest, GetResizedImageSizeFailsWithInvalidImage) {
  SkiaImagePreprocessor preprocessor;
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 224, 3});
  EXPECT_THAT(preprocessor.GetResizedImageSize(
                  InputImage(std::string("invalid_image_bytes")), parameter),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(SkiaImagePreprocessorTest,
     GetResizedImageSizeOfPreprocessedImageIsUnimplemented) {
  SkiaImagePreprocessor preprocessor;
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 112, 3});
  ASSERT_OK_AND_ASSIGN(
      InputImage preprocessed,
      preprocessor.Preprocess(
          InputImage(ReadSkiaImagePreprocessorTestImage("apple.bmp")),
          parameter));
  EXPECT_THAT(preprocessor.GetResizedImageSize(preprocessed, parameter),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(SkiaImagePreprocessorTest, DryRunPatchifiedImageMatchesPreprocess) {
  SkiaImagePreprocessor preprocessor;
  const InputImage input_image(ReadSkiaImagePreprocessorTestImage("apple.bmp"));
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

TEST(SkiaImagePreprocessorTest, DryRunFixedSizeImageIsNotDecoded) {
  SkiaImagePreprocessor preprocessor;
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, 224, 112, 3});
  parameter.SetDryRun(true);
  ASSERT_OK_AND_ASSIGN(
      InputImage dry_run,
      preprocessor.Preprocess(
          InputImage(ReadSkiaImagePreprocessorTestImage("apple.bmp")),
          parameter));
  EXPECT_FALSE(dry_run.IsTensorBuffer());
  EXPECT_FALSE(dry_run.IsTensorBufferMap());

  // The image header is still validated.
  EXPECT_THAT(preprocessor.Preprocess(
                  InputImage(std::string("invalid_image_bytes")), parameter),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// Builds a minimal uncompressed 24-bit bottom-up BMP image from top-down RGB
// pixels.
std::string CreateUncompressedRgbBmp(int width, int height,
                                     const std::vector<uint8_t>& rgb_pixels) {
  const int row_stride = (width * 3 + 3) & ~3;
  const int pixel_data_size = row_stride * height;
  const int file_size = 54 + pixel_data_size;

  std::string bmp(file_size, '\0');
  auto write_u16 = [&](int offset, uint16_t val) {
    bmp[offset + 0] = static_cast<char>(val & 0xFF);
    bmp[offset + 1] = static_cast<char>((val >> 8) & 0xFF);
  };
  auto write_u32 = [&](int offset, uint32_t val) {
    bmp[offset + 0] = static_cast<char>(val & 0xFF);
    bmp[offset + 1] = static_cast<char>((val >> 8) & 0xFF);
    bmp[offset + 2] = static_cast<char>((val >> 16) & 0xFF);
    bmp[offset + 3] = static_cast<char>((val >> 24) & 0xFF);
  };

  // BITMAPFILEHEADER (14 bytes)
  bmp[0] = 'B';
  bmp[1] = 'M';
  write_u32(2, static_cast<uint32_t>(file_size));
  write_u32(10, 54);  // bfOffBits

  // BITMAPINFOHEADER (40 bytes)
  write_u32(14, 40);  // biSize
  write_u32(18, static_cast<uint32_t>(width));
  // Bottom-up row order (positive biHeight) is universally supported.
  write_u32(22, static_cast<uint32_t>(height));
  write_u16(26, 1);   // biPlanes
  write_u16(28, 24);  // biBitCount (24-bit BGR)
  write_u32(34, static_cast<uint32_t>(pixel_data_size));

  for (int y = 0; y < height; ++y) {
    const int dst_row = height - 1 - y;
    for (int x = 0; x < width; ++x) {
      const int src_idx = (y * width + x) * 3;
      const int dst_idx = 54 + dst_row * row_stride + x * 3;
      bmp[dst_idx + 0] = static_cast<char>(rgb_pixels[src_idx + 2]);  // B
      bmp[dst_idx + 1] = static_cast<char>(rgb_pixels[src_idx + 1]);  // G
      bmp[dst_idx + 2] = static_cast<char>(rgb_pixels[src_idx + 0]);  // R
    }
  }
  return bmp;
}

// Creates a top-down RGB checkerboard pattern with alternating high-contrast
// pixels that Mitchell cubic resampling would blur if `makeScaled` were called
// at 1:1 scale.
std::vector<uint8_t> CreateCheckerboardRgbPixels(int width, int height) {
  std::vector<uint8_t> rgb_pixels(width * height * 3);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const bool odd = ((x + y) % 2) == 1;
      const int idx = (y * width + x) * 3;
      rgb_pixels[idx + 0] = odd ? 255 : 0;
      rgb_pixels[idx + 1] = odd ? 0 : 255;
      rgb_pixels[idx + 2] = odd ? 51 : 204;
    }
  }
  return rgb_pixels;
}

TEST(SkiaImagePreprocessorTest,
     PreprocessIdentityScalePreservesExactPixelValues) {
  SkiaImagePreprocessor preprocessor;
  constexpr int kWidth = 4;
  constexpr int kHeight = 4;
  const std::vector<uint8_t> rgb_pixels =
      CreateCheckerboardRgbPixels(kWidth, kHeight);
  const std::string bmp_bytes =
      CreateUncompressedRgbBmp(kWidth, kHeight, rgb_pixels);
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, kHeight, kWidth, 3});

  ASSERT_OK_AND_ASSIGN(
      InputImage preprocessed,
      preprocessor.Preprocess(InputImage(bmp_bytes), parameter));
  ASSERT_OK_AND_ASSIGN(const TensorBuffer* tensor,
                       preprocessed.GetPreprocessedImageTensor());
  auto lock = TensorBufferScopedLock::Create<float>(
      *tensor, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock.HasValue());
  const float* data = lock->second;

  for (size_t i = 0; i < rgb_pixels.size(); ++i) {
    EXPECT_FLOAT_EQ(data[i], static_cast<float>(rgb_pixels[i]) / 255.0f)
        << "Mismatch at channel index " << i;
  }
}

TEST(SkiaImagePreprocessorTest,
     PreprocessWithPatchifyIdentityScalePreservesExactPixelValues) {
  SkiaImagePreprocessor preprocessor;
  constexpr int kWidth = 4;
  constexpr int kHeight = 4;
  const std::vector<uint8_t> rgb_pixels =
      CreateCheckerboardRgbPixels(kWidth, kHeight);
  const std::string bmp_bytes =
      CreateUncompressedRgbBmp(kWidth, kHeight, rgb_pixels);
  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1});

  ASSERT_OK_AND_ASSIGN(
      InputImage preprocessed,
      preprocessor.Preprocess(InputImage(bmp_bytes), parameter));
  ASSERT_OK_AND_ASSIGN(
      (const absl::flat_hash_map<std::string, TensorBuffer>* tensor_map),
      preprocessed.GetPreprocessedImageTensorMap());
  ASSERT_TRUE(tensor_map->contains("images"));
  const TensorBuffer& images_tensor = tensor_map->at("images");
  auto lock = TensorBufferScopedLock::Create<float>(
      images_tensor, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock.HasValue());
  const float* data = lock->second;

  // Verify each patch contains the exact unblurred pixel values.
  for (int mh = 0; mh < 2; ++mh) {
    for (int mw = 0; mw < 2; ++mw) {
      const int patch_idx = mh * 2 + mw;
      for (int ph = 0; ph < 2; ++ph) {
        for (int pw = 0; pw < 2; ++pw) {
          const int src_y = mh * 2 + ph;
          const int src_x = mw * 2 + pw;
          const int src_idx = (src_y * kWidth + src_x) * 3;
          const int dst_idx = patch_idx * 12 + (ph * 2 + pw) * 3;
          for (int c = 0; c < 3; ++c) {
            EXPECT_FLOAT_EQ(
                data[dst_idx + c],
                static_cast<float>(rgb_pixels[src_idx + c]) / 255.0f);
          }
        }
      }
    }
  }
}

TEST(SkiaImagePreprocessorTest, PreprocessWithNormalizationConfig) {
  SkiaImagePreprocessor preprocessor;
  constexpr int kWidth = 4;
  constexpr int kHeight = 4;
  const std::vector<uint8_t> rgb_pixels =
      CreateCheckerboardRgbPixels(kWidth, kHeight);
  const std::string bmp_bytes =
      CreateUncompressedRgbBmp(kWidth, kHeight, rgb_pixels);
  const std::vector<float> kMean = {0.485f, 0.456f, 0.406f};
  const std::vector<float> kStd = {0.229f, 0.224f, 0.225f};
  constexpr float kRescale = 1.0f / 127.5f;
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, kHeight, kWidth, 3});
  parameter.SetNormalizationConfig({
      .mean = kMean,
      .std = kStd,
      .rescale_factor = kRescale,
  });

  ASSERT_OK_AND_ASSIGN(
      InputImage preprocessed,
      preprocessor.Preprocess(InputImage(bmp_bytes), parameter));
  ASSERT_OK_AND_ASSIGN(const TensorBuffer* tensor,
                       preprocessed.GetPreprocessedImageTensor());
  auto lock = TensorBufferScopedLock::Create<float>(
      *tensor, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock.HasValue());
  const float* data = lock->second;

  for (size_t i = 0; i < rgb_pixels.size(); ++i) {
    const size_t ch = i % 3;
    const float expected =
        (static_cast<float>(rgb_pixels[i]) * kRescale - kMean[ch]) / kStd[ch];
    EXPECT_NEAR(data[i], expected, 1e-5f) << "Mismatch at channel index " << i;
  }
}

TEST(SkiaImagePreprocessorTest, PreprocessRgbaWithNormalizationConfig) {
  SkiaImagePreprocessor preprocessor;
  constexpr int kWidth = 4;
  constexpr int kHeight = 4;
  const std::vector<uint8_t> rgb_pixels =
      CreateCheckerboardRgbPixels(kWidth, kHeight);
  const std::string bmp_bytes =
      CreateUncompressedRgbBmp(kWidth, kHeight, rgb_pixels);
  const std::vector<float> kMean = {0.485f, 0.456f, 0.406f, 0.5f};
  const std::vector<float> kStd = {0.229f, 0.224f, 0.225f, 0.25f};
  constexpr float kRescale = 1.0f / 255.0f;
  ImagePreprocessParameter parameter;
  parameter.SetTargetDimensions({1, kHeight, kWidth, 4});
  parameter.SetNormalizationConfig({
      .mean = kMean,
      .std = kStd,
      .rescale_factor = kRescale,
  });

  ASSERT_OK_AND_ASSIGN(
      InputImage preprocessed,
      preprocessor.Preprocess(InputImage(bmp_bytes), parameter));
  ASSERT_OK_AND_ASSIGN(const TensorBuffer* tensor,
                       preprocessed.GetPreprocessedImageTensor());
  auto lock = TensorBufferScopedLock::Create<float>(
      *tensor, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock.HasValue());
  const float* data = lock->second;

  for (int p = 0; p < kWidth * kHeight; ++p) {
    for (int ch = 0; ch < 3; ++ch) {
      const float expected =
          (static_cast<float>(rgb_pixels[p * 3 + ch]) * kRescale - kMean[ch]) /
          kStd[ch];
      EXPECT_NEAR(data[p * 4 + ch], expected, 1e-5f);
    }
    const float expected_alpha = (255.0f * kRescale - kMean[3]) / kStd[3];
    EXPECT_NEAR(data[p * 4 + 3], expected_alpha, 1e-5f);
  }
}

TEST(SkiaImagePreprocessorTest, PreprocessWithPatchifyAndNormalizationConfig) {
  SkiaImagePreprocessor preprocessor;
  constexpr int kWidth = 4;
  constexpr int kHeight = 4;
  const std::vector<uint8_t> rgb_pixels =
      CreateCheckerboardRgbPixels(kWidth, kHeight);
  const std::string bmp_bytes =
      CreateUncompressedRgbBmp(kWidth, kHeight, rgb_pixels);
  const std::vector<float> kMean = {0.5f, 0.25f, 0.75f};
  const std::vector<float> kStd = {0.5f, 0.25f, 0.125f};
  constexpr float kRescale = 1.0f / 255.0f;
  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig({.patch_width = 2,
                               .patch_height = 2,
                               .max_num_patches = 4,
                               .pooling_kernel_size = 1});
  parameter.SetNormalizationConfig({
      .mean = kMean,
      .std = kStd,
      .rescale_factor = kRescale,
  });

  ASSERT_OK_AND_ASSIGN(
      InputImage preprocessed,
      preprocessor.Preprocess(InputImage(bmp_bytes), parameter));
  ASSERT_OK_AND_ASSIGN(
      (const absl::flat_hash_map<std::string, TensorBuffer>* tensor_map),
      preprocessed.GetPreprocessedImageTensorMap());
  ASSERT_TRUE(tensor_map->contains("images"));
  const TensorBuffer& images_tensor = tensor_map->at("images");
  auto lock = TensorBufferScopedLock::Create<float>(
      images_tensor, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock.HasValue());
  const float* data = lock->second;

  for (int mh = 0; mh < 2; ++mh) {
    for (int mw = 0; mw < 2; ++mw) {
      const int patch_idx = mh * 2 + mw;
      for (int ph = 0; ph < 2; ++ph) {
        for (int pw = 0; pw < 2; ++pw) {
          const int src_y = mh * 2 + ph;
          const int src_x = mw * 2 + pw;
          const int src_idx = (src_y * kWidth + src_x) * 3;
          const int dst_idx = patch_idx * 12 + (ph * 2 + pw) * 3;
          for (int c = 0; c < 3; ++c) {
            const float expected =
                (static_cast<float>(rgb_pixels[src_idx + c]) * kRescale -
                 kMean[c]) /
                kStd[c];
            EXPECT_NEAR(data[dst_idx + c], expected, 1e-5f);
          }
        }
      }
    }
  }
}

TEST(SkiaImagePreprocessorTest,
     PreprocessWithNormalizationConfigErrorsOnInvalidConfig) {
  SkiaImagePreprocessor preprocessor;
  const std::string dummy_bytes = "not_even_decoded_on_early_validation";

  // Channel count mismatch on fixed-size path.
  {
    ImagePreprocessParameter parameter;
    parameter.SetTargetDimensions({1, 4, 4, 3});
    parameter.SetNormalizationConfig({
        .mean = {0.5f, 0.5f},
        .std = {0.5f, 0.5f, 0.5f},
        .rescale_factor = 1.0f / 255.0f,
    });
    EXPECT_THAT(preprocessor.Preprocess(InputImage(dummy_bytes), parameter),
                testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Std length mismatch on patchify path.
  {
    ImagePreprocessParameter parameter;
    parameter.SetPatchifyConfig({.patch_width = 2,
                                 .patch_height = 2,
                                 .max_num_patches = 4,
                                 .pooling_kernel_size = 1});
    parameter.SetNormalizationConfig({
        .mean = {0.5f, 0.5f, 0.5f},
        .std = {0.5f, 0.5f},
        .rescale_factor = 1.0f / 255.0f,
    });
    EXPECT_THAT(preprocessor.Preprocess(InputImage(dummy_bytes), parameter),
                testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Zero std value returns InvalidArgumentError.
  {
    ImagePreprocessParameter parameter;
    parameter.SetTargetDimensions({1, 4, 4, 3});
    parameter.SetNormalizationConfig({
        .mean = {0.5f, 0.5f, 0.5f},
        .std = {0.5f, 0.0f, 0.5f},
        .rescale_factor = 1.0f / 255.0f,
    });
    EXPECT_THAT(preprocessor.Preprocess(InputImage(dummy_bytes), parameter),
                testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Unsupported target channel counts are rejected before allocation/indexing.
  for (int invalid_channels : {-1, 0, 1, 2, 5}) {
    ImagePreprocessParameter parameter;
    parameter.SetTargetDimensions({1, 4, 4, invalid_channels});
    EXPECT_THAT(preprocessor.Preprocess(InputImage(dummy_bytes), parameter),
                testing::status::StatusIs(absl::StatusCode::kInvalidArgument))
        << "Expected InvalidArgumentError for target_channels="
        << invalid_channels;
  }
}

}  // namespace
}  // namespace litert::support
