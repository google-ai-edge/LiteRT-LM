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

#include "support/preprocessor/skia_image_preprocessor.h"

#include <cstddef>
#include <memory>
#include <tuple>  // IWYU pragma: keep
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "support/preprocessor/image_preprocessor.h"
#include "support/preprocessor/image_preprocessor_utils.h"
#include "support/util/io_types.h"
#include "support/util/status_macros.h"  // IWYU pragma: keep
#include "include/codec/SkCodec.h"  // from @skia
#include "include/codec/SkEncodedOrigin.h"  // from @skia
#include "include/codec/SkJpegDecoder.h"  // from @skia
#include "include/codec/SkPixmapUtils.h"  // from @skia
#include "include/core/SkAlphaType.h"  // from @skia
#include "include/core/SkBitmap.h"  // from @skia
#include "include/core/SkColor.h"  // from @skia
#include "include/core/SkImage.h"  // from @skia
#include "include/core/SkImageInfo.h"  // from @skia
#include "include/core/SkPixmap.h"  // from @skia
#include "include/core/SkRefCnt.h"  // from @skia
#include "include/core/SkSamplingOptions.h"  // from @skia

#if defined(SK_CODEC_DECODES_BMP_WITH_RUST)
#include "include/codec/SkBmpRustDecoder.h"  // from @skia
#else
#include "include/codec/SkBmpDecoder.h"  // from @skia
#endif

#if defined(SK_CODEC_DECODES_PNG_WITH_RUST)
#include "include/codec/SkPngRustDecoder.h"  // from @skia
#include "include/core/SkStream.h"  // from @skia
#else
#include "include/codec/SkPngDecoder.h"  // from @skia
#endif

namespace litert::support {

std::unique_ptr<ImagePreprocessor> ImagePreprocessor::Create() {
  return std::make_unique<SkiaImagePreprocessor>();
}

namespace {

constexpr int kDesiredChannels = 3;

absl::StatusOr<std::unique_ptr<SkCodec>> CreateCodec(sk_sp<SkData> data) {
  if (!data) {
    return absl::InvalidArgumentError("Null data.");
  }

  std::unique_ptr<SkCodec> codec;
  if (SkJpegDecoder::IsJpeg(data->bytes(), data->size())) {
    codec = SkJpegDecoder::Decode(data, nullptr);
  }
  if (!codec) {
#if defined(SK_CODEC_DECODES_BMP_WITH_RUST)
    if (SkBmpRustDecoder::IsBmp(data->bytes(), data->size())) {
      codec = SkBmpRustDecoder::Decode(data, nullptr);
    }
#else
    if (SkBmpDecoder::IsBmp(data->bytes(), data->size())) {
      codec = SkBmpDecoder::Decode(data, nullptr);
    }
#endif
  }
  if (!codec) {
#if defined(SK_CODEC_DECODES_PNG_WITH_RUST)
    if (SkPngRustDecoder::IsPng(data->bytes(), data->size())) {
      codec = SkPngRustDecoder::Decode(std::make_unique<SkMemoryStream>(data),
                                       nullptr);
    }
#else
    if (SkPngDecoder::IsPng(data->bytes(), data->size())) {
      codec = SkPngDecoder::Decode(data, nullptr);
    }
#endif
  }

  if (!codec) {
    return absl::InvalidArgumentError("Failed to decode image.");
  }
  return codec;
}

// Returns the image info for decoding with `codec`, with the dimensions
// rotated if Exif or similar metadata says the image is rotated.
SkImageInfo GetOrientedImageInfo(const SkCodec& codec) {
  // Using premul makes the image filtering look better in many cases.
  SkImageInfo info = codec.getInfo().makeAlphaType(kPremul_SkAlphaType);
  if (SkEncodedOriginSwapsWidthHeight(codec.getOrigin())) {
    info = SkPixmapUtils::SwapWidthHeight(info);
  }
  return info;
}

absl::StatusOr<sk_sp<SkImage>> DecodeDataAsImage(sk_sp<SkData> data) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<SkCodec> codec, CreateCodec(data));
  auto [image, result] = codec->getImage(GetOrientedImageInfo(*codec));
  if (result != SkCodec::Result::kSuccess || image == nullptr) {
    return absl::InvalidArgumentError("Failed to create SkImage.");
  }
  return image;
}

struct ResizedImage {
  // Owns the backing pixel buffer referenced by `pixels`.
  sk_sp<SkImage> image;
  SkPixmap pixels;
};

// Resizes `image` to `target_width` x `target_height` using Mitchell cubic
// resampling only if dimensions differ (avoiding unnecessary filter blur and
// allocation at 1:1 scale), and peeks its raster pixels.
absl::StatusOr<ResizedImage> ResizeImageIfNeeded(sk_sp<SkImage> image,
                                                 int target_width,
                                                 int target_height) {
  if (target_width != image->width() || target_height != image->height()) {
    SkImageInfo image_info =
        SkImageInfo::MakeN32(target_width, target_height, image->alphaType());
    const SkSamplingOptions options(SkCubicResampler::Mitchell());
    image = image->makeScaled(image_info, options);
    if (!image) {
      return absl::InvalidArgumentError("Failed to scale image.");
    }
  }
  SkPixmap pixels;
  if (!image->peekPixels(&pixels)) {
    return absl::InvalidArgumentError("Failed to peek pixels.");
  }
  return ResizedImage{.image = std::move(image), .pixels = pixels};
}

struct NormalizationAffine {
  std::vector<float> scale;
  std::vector<float> offset;
};

absl::StatusOr<NormalizationAffine> ComputeNormalizationAffine(
    const ImagePreprocessParameter& parameter, int target_channels) {
  const float rescale_factor =
      parameter.GetNormalizationConfig().has_value()
          ? parameter.GetNormalizationConfig()->rescale_factor
          : (1.0f / 255.0f);
  NormalizationAffine affine{
      .scale = std::vector<float>(target_channels, rescale_factor),
      .offset = std::vector<float>(target_channels, 0.0f),
  };
  if (parameter.GetNormalizationConfig().has_value()) {
    const auto& config = *parameter.GetNormalizationConfig();
    if (config.mean.size() != static_cast<size_t>(target_channels) ||
        config.std.size() != static_cast<size_t>(target_channels)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Normalization mean/std size does not match the number of channels (",
          target_channels, ")."));
    }
    for (int ch = 0; ch < target_channels; ++ch) {
      if (config.std[ch] == 0.0f) {
        return absl::InvalidArgumentError(
            "Normalization std values must be non-zero.");
      }
      affine.scale[ch] = rescale_factor / config.std[ch];
      affine.offset[ch] = -config.mean[ch] / config.std[ch];
    }
  }
  return affine;
}

}  // namespace

absl::StatusOr<InputImage> SkiaImagePreprocessor::Preprocess(
    const InputImage& input_image, const ImagePreprocessParameter& parameter) {
  if (input_image.IsTensorBuffer()) {
    ABSL_ASSIGN_OR_RETURN(auto processed_image_tensor,
                          input_image.GetPreprocessedImageTensor());
    LITERT_ASSIGN_OR_RETURN(auto processed_image_tensor_with_reference,
                            processed_image_tensor->Duplicate());
    InputImage processed_image(
        std::move(processed_image_tensor_with_reference));
    return processed_image;
  }

  if (parameter.IsDryRun()) {
    ABSL_ASSIGN_OR_RETURN(ImageSize resized_size,
                          GetResizedImageSize(input_image, parameter));
    return CreateDryRunImage(input_image, resized_size, parameter);
  }

  if (parameter.GetPatchifyConfig().has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        NormalizationAffine affine,
        ComputeNormalizationAffine(parameter, kDesiredChannels));
    ABSL_ASSIGN_OR_RETURN(absl::string_view image_bytes,
                          input_image.GetRawImageBytes());
    sk_sp<SkData> image_data =
        SkData::MakeWithoutCopy(image_bytes.data(), image_bytes.size());
    ABSL_ASSIGN_OR_RETURN(sk_sp<SkImage> image, DecodeDataAsImage(image_data));

    // Get the target dimensions based on patchify config.
    ABSL_ASSIGN_OR_RETURN(
        auto size,
        GetAspectRatioPreservingSize(image->width(), image->height(),
                                     parameter.GetPatchifyConfig().value()));
    int new_height = size.first;
    int new_width = size.second;

    ABSL_ASSIGN_OR_RETURN(
        ResizedImage resized,
        ResizeImageIfNeeded(std::move(image), new_width, new_height));

    ImagePreprocessParameter updated_parameter = parameter;
    updated_parameter.SetTargetDimensions(
        {1, new_height, new_width, kDesiredChannels});

    return PatchifyImage(
        updated_parameter, [&](int /*batch_idx*/, int src_h, int src_w,
                               int num_pixels, int /*channels*/, float* dst) {
          for (int x = 0; x < num_pixels; ++x) {
            SkColor pixel = resized.pixels.getColor(src_w + x, src_h);
            dst[x * kDesiredChannels + 0] =
                static_cast<float>(SkColorGetR(pixel)) * affine.scale[0] +
                affine.offset[0];
            dst[x * kDesiredChannels + 1] =
                static_cast<float>(SkColorGetG(pixel)) * affine.scale[1] +
                affine.offset[1];
            dst[x * kDesiredChannels + 2] =
                static_cast<float>(SkColorGetB(pixel)) * affine.scale[2] +
                affine.offset[2];
          }
        });
  }

  const Dimensions& target_dimensions = parameter.GetTargetDimensions();

  if (target_dimensions.size() != 4) {
    return absl::InvalidArgumentError(
        absl::StrCat("Target dimensions must be (batch, height, width, "
                     "channels). Got dimensions size: ",
                     target_dimensions.size()));
  }

  const int batch_size = target_dimensions.at(0);
  const int target_height = target_dimensions.at(1);
  const int target_width = target_dimensions.at(2);
  const int target_channels = target_dimensions.at(3);
  if (target_channels != 3 && target_channels != 4) {
    return absl::InvalidArgumentError(
        absl::StrCat("Target channels must be 3 or 4, got: ", target_channels));
  }

  ABSL_ASSIGN_OR_RETURN(NormalizationAffine affine,
                        ComputeNormalizationAffine(parameter, target_channels));

  ABSL_ASSIGN_OR_RETURN(absl::string_view image_bytes,
                        input_image.GetRawImageBytes());
  sk_sp<SkData> image_data =
      SkData::MakeWithoutCopy(image_bytes.data(), image_bytes.size());
  ABSL_ASSIGN_OR_RETURN(sk_sp<SkImage> image, DecodeDataAsImage(image_data));

  ABSL_ASSIGN_OR_RETURN(
      ResizedImage resized,
      ResizeImageIfNeeded(std::move(image), target_width, target_height));

  const int num_elements =
      batch_size * target_height * target_width * target_channels;
  const size_t buffer_size = num_elements * sizeof(float);

  LITERT_ASSIGN_OR_RETURN(
      auto processed_tensor_buffer,
      ::litert::TensorBuffer::CreateManagedHostMemory(
          MakeRankedTensorType<float>(
              {batch_size, target_height, target_width, target_channels}),
          buffer_size));

  LITERT_ASSIGN_OR_RETURN(
      auto processed_tensor_lock_and_addr,
      ::litert::TensorBufferScopedLock::Create(
          processed_tensor_buffer, ::litert::TensorBuffer::LockMode::kWrite));
  float* float_buffer_ptr =
      reinterpret_cast<float*>(processed_tensor_lock_and_addr.second);

  // Load pixels into the output buffer. The output buffer expects a specific
  // format, and in the case of 3 input channels, 24 bytes per pixel. Skia does
  // not support 24bpp natively, so this is somewhat manual.
  for (int h = 0; h < resized.pixels.height(); ++h) {
    for (int w = 0; w < resized.pixels.width(); ++w) {
      SkColor pixel = resized.pixels.getColor(w, h);
      float_buffer_ptr[0] =
          static_cast<float>(SkColorGetR(pixel)) * affine.scale[0] +
          affine.offset[0];
      float_buffer_ptr[1] =
          static_cast<float>(SkColorGetG(pixel)) * affine.scale[1] +
          affine.offset[1];
      float_buffer_ptr[2] =
          static_cast<float>(SkColorGetB(pixel)) * affine.scale[2] +
          affine.offset[2];
      if (target_channels == 4) {
        float_buffer_ptr[3] =
            static_cast<float>(SkColorGetA(pixel)) * affine.scale[3] +
            affine.offset[3];
      }
      float_buffer_ptr += target_channels;
    }
  }

  InputImage processed_image(std::move(processed_tensor_buffer));

  return processed_image;
}

absl::StatusOr<ImageSize> SkiaImagePreprocessor::GetResizedImageSize(
    const InputImage& input_image,
    const ImagePreprocessParameter& parameter) const {
  if (input_image.IsTensorBuffer() || input_image.IsTensorBufferMap()) {
    return absl::UnimplementedError(
        "Getting the resized image size of a preprocessed image is not "
        "supported.");
  }
  ABSL_ASSIGN_OR_RETURN(absl::string_view image_bytes,
                        input_image.GetRawImageBytes());
  // Creating the codec only parses the image header; no pixels are decoded.
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<SkCodec> codec,
                        CreateCodec(SkData::MakeWithoutCopy(
                            image_bytes.data(), image_bytes.size())));
  const SkImageInfo info = GetOrientedImageInfo(*codec);

  // Mirrors the sizing in Preprocess(): a patchify config resizes the image to
  // fit the patch limit while preserving its aspect ratio, otherwise it is
  // resized to the fixed target dimensions.
  return ComputeResizedImageSize(info.width(), info.height(), parameter);
}

}  // namespace litert::support
