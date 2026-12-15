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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "support/preprocessor/image_preprocessor.h"
#include "support/preprocessor/image_preprocessor_utils.h"
#include "support/preprocessor/pixel_convert.h"
#include "support/preprocessor/stb_resize.h"
#include "support/util/io_types.h"
#include "stb_image.h"  // from @stb  // NOLINT

namespace litert::support {

std::unique_ptr<ImagePreprocessor> ImagePreprocessor::Create() {
  return std::make_unique<StbImagePreprocessor>();
}

namespace {

constexpr int kDefaultExifOrientation = 1;

// Parses the EXIF Orientation tag (0x0112) from a TIFF payload.
int ParseTiffExifOrientation(absl::string_view tiff) {
  if (tiff.size() < 8) {
    return kDefaultExifOrientation;
  }
  bool little_endian = false;
  if (tiff[0] == 'I' && tiff[1] == 'I') {
    little_endian = true;
  } else if (tiff[0] == 'M' && tiff[1] == 'M') {
    little_endian = false;
  } else {
    return kDefaultExifOrientation;
  }

  auto byte_at = [tiff](size_t off) -> uint8_t {
    return static_cast<uint8_t>(tiff[off]);
  };
  auto read_u16 = [byte_at, little_endian](size_t off) -> uint16_t {
    return little_endian
               ? static_cast<uint16_t>(byte_at(off) | (byte_at(off + 1) << 8))
               : static_cast<uint16_t>((byte_at(off) << 8) | byte_at(off + 1));
  };
  auto read_u32 = [byte_at, little_endian](size_t off) -> uint32_t {
    return little_endian ? (static_cast<uint32_t>(byte_at(off)) |
                            (static_cast<uint32_t>(byte_at(off + 1)) << 8) |
                            (static_cast<uint32_t>(byte_at(off + 2)) << 16) |
                            (static_cast<uint32_t>(byte_at(off + 3)) << 24))
                         : ((static_cast<uint32_t>(byte_at(off)) << 24) |
                            (static_cast<uint32_t>(byte_at(off + 1)) << 16) |
                            (static_cast<uint32_t>(byte_at(off + 2)) << 8) |
                            static_cast<uint32_t>(byte_at(off + 3)));
  };

  // TIFF magic number must be 42.
  if (read_u16(2) != 42) {
    return kDefaultExifOrientation;
  }
  const uint32_t ifd0_offset = read_u32(4);
  if (ifd0_offset < 8 || ifd0_offset > tiff.size() ||
      tiff.size() - ifd0_offset < 2) {
    return kDefaultExifOrientation;
  }

  const uint16_t entry_count = read_u16(ifd0_offset);
  const size_t entries_offset = static_cast<size_t>(ifd0_offset) + 2;
  const size_t max_entries = (tiff.size() - entries_offset) / 12;
  const size_t bounded_count =
      std::min<size_t>(static_cast<size_t>(entry_count), max_entries);

  for (size_t i = 0; i < bounded_count; ++i) {
    const size_t entry = entries_offset + i * 12;
    if (read_u16(entry) == 0x0112) {
      const uint16_t type = read_u16(entry + 2);
      const uint32_t count = read_u32(entry + 4);
      // EXIF Orientation is SHORT (type 3), count 1.
      if (type == 3 && count == 1) {
        const uint16_t orientation = read_u16(entry + 8);
        if (orientation >= 1 && orientation <= 8) {
          return static_cast<int>(orientation);
        }
      }
      return kDefaultExifOrientation;
    }
  }
  return kDefaultExifOrientation;
}

}  // namespace

namespace internal {

int ParseJpegExifOrientation(absl::string_view image_bytes) {
  auto byte_at = [image_bytes](size_t off) -> uint8_t {
    return static_cast<uint8_t>(image_bytes[off]);
  };
  const size_t size = image_bytes.size();
  // JPEG must start with SOI (0xFF 0xD8).
  if (size < 2 || byte_at(0) != 0xFF || byte_at(1) != 0xD8) {
    return kDefaultExifOrientation;
  }

  size_t pos = 2;
  while (pos < size) {
    if (byte_at(pos) != 0xFF) {
      return kDefaultExifOrientation;
    }
    while (pos < size && byte_at(pos) == 0xFF) {
      ++pos;
    }
    if (pos >= size) {
      return kDefaultExifOrientation;
    }
    const uint8_t marker = byte_at(pos++);
    // Stop at Start of Scan (0xDA) or End of Image (0xD9).
    if (marker == 0xDA || marker == 0xD9) {
      break;
    }
    // Standalone markers without a length field (TEM, RST0..RST7, SOI).
    if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD8)) {
      continue;
    }
    if (marker == 0x00 || size - pos < 2) {
      return kDefaultExifOrientation;
    }
    const size_t seg_len = (static_cast<size_t>(byte_at(pos)) << 8) |
                           static_cast<size_t>(byte_at(pos + 1));
    if (seg_len < 2 || seg_len - 2 > size - (pos + 2)) {
      return kDefaultExifOrientation;
    }
    const size_t payload_offset = pos + 2;
    const size_t payload_len = seg_len - 2;
    pos += seg_len;

    if (marker != 0xE1) {
      continue;
    }
    // APP1 EXIF segment starts with "Exif\0\0" followed by an 8-byte TIFF
    // header. Skip non-EXIF APP1 segments (such as XMP) and keep scanning.
    constexpr size_t kExifHeaderLen = 6;
    if (payload_len < kExifHeaderLen + 8 ||
        image_bytes.substr(payload_offset, kExifHeaderLen) !=
            absl::string_view("Exif\0\0", kExifHeaderLen)) {
      continue;
    }

    return ParseTiffExifOrientation(image_bytes.substr(
        payload_offset + kExifHeaderLen, payload_len - kExifHeaderLen));
  }

  return kDefaultExifOrientation;
}

int ParsePngExifOrientation(absl::string_view image_bytes) {
  constexpr absl::string_view kPngSignature("\x89PNG\r\n\x1a\n", 8);
  if (image_bytes.size() < kPngSignature.size() ||
      image_bytes.substr(0, kPngSignature.size()) != kPngSignature) {
    return kDefaultExifOrientation;
  }
  auto byte_at = [image_bytes](size_t off) -> uint8_t {
    return static_cast<uint8_t>(image_bytes[off]);
  };
  // PNG chunk layout: 4-byte big-endian length + 4-byte ASCII type + payload +
  // 4-byte CRC. Per the PNG eXIf extension spec, eXIf may appear before or
  // after IDAT and its payload is a raw TIFF structure (no "Exif\0\0" prefix).
  // Cap chunk iterations so pathological empty-chunk streams stay bounded while
  // still covering large PNGs with post-IDAT eXIf chunks (~512 MiB of default
  // 8 KiB libpng IDAT chunks).
  constexpr size_t kChunkHeaderBytes = 8;
  constexpr size_t kChunkCrcBytes = 4;
  constexpr size_t kMaxChunksToScan = 65536;
  size_t pos = kPngSignature.size();
  for (size_t chunks = 0; chunks < kMaxChunksToScan; ++chunks) {
    if (image_bytes.size() - pos < kChunkHeaderBytes + kChunkCrcBytes) {
      return kDefaultExifOrientation;
    }
    const uint32_t chunk_len = (static_cast<uint32_t>(byte_at(pos)) << 24) |
                               (static_cast<uint32_t>(byte_at(pos + 1)) << 16) |
                               (static_cast<uint32_t>(byte_at(pos + 2)) << 8) |
                               static_cast<uint32_t>(byte_at(pos + 3));
    // PNG specification caps chunk lengths at 2^31 - 1.
    if (chunk_len > 0x7FFFFFFFu) {
      return kDefaultExifOrientation;
    }
    const absl::string_view chunk_type = image_bytes.substr(pos + 4, 4);
    const size_t payload_offset = pos + kChunkHeaderBytes;
    const size_t remaining = image_bytes.size() - payload_offset;
    if (static_cast<size_t>(chunk_len) > remaining ||
        remaining - static_cast<size_t>(chunk_len) < kChunkCrcBytes) {
      return kDefaultExifOrientation;
    }
    if (chunk_type == "eXIf") {
      return ParseTiffExifOrientation(
          image_bytes.substr(payload_offset, chunk_len));
    }
    if (chunk_type == "IEND") {
      break;
    }
    pos = payload_offset + static_cast<size_t>(chunk_len) + kChunkCrcBytes;
  }
  return kDefaultExifOrientation;
}

int ParseExifOrientation(absl::string_view image_bytes) {
  if (image_bytes.size() >= 2 && static_cast<uint8_t>(image_bytes[0]) == 0xFF &&
      static_cast<uint8_t>(image_bytes[1]) == 0xD8) {
    return ParseJpegExifOrientation(image_bytes);
  }
  return ParsePngExifOrientation(image_bytes);
}

}  // namespace internal

namespace {

// The desired number of channels for the image encoder. If the input image has
// a different number of channels, it will be converted to this number of
// channels.
constexpr int kDesiredChannels = 3;

struct OrientedImage {
  std::vector<unsigned char> pixels;
  int width = 0;
  int height = 0;
};

// Reorients an HWC uint8 pixel buffer according to EXIF `orientation` (1..8).
// Returns std::nullopt without copying when `orientation == 1` (or invalid
// inputs).
std::optional<OrientedImage> ApplyExifOrientation(const unsigned char* src,
                                                  int width, int height,
                                                  int channels,
                                                  int orientation) {
  if (orientation <= 1 || orientation > 8 || width <= 0 || height <= 0 ||
      channels <= 0) {
    return std::nullopt;
  }
  const size_t w = static_cast<size_t>(width);
  const size_t h = static_cast<size_t>(height);
  const size_t c = static_cast<size_t>(channels);
  if (w > std::numeric_limits<size_t>::max() / h ||
      w * h > std::numeric_limits<size_t>::max() / c) {
    return std::nullopt;
  }

  const bool swap_axes = orientation >= 5;
  OrientedImage result;
  result.width = swap_axes ? height : width;
  result.height = swap_axes ? width : height;
  const size_t dst_w = static_cast<size_t>(result.width);
  const size_t row_bytes = w * c;
  result.pixels.resize(w * h * c);
  unsigned char* const dst = result.pixels.data();

  switch (orientation) {
    case 2:  // Flip horizontal.
      for (size_t y = 0; y < h; ++y) {
        const unsigned char* src_row = src + y * row_bytes;
        unsigned char* dst_row = dst + y * row_bytes;
        for (size_t x = 0; x < w; ++x) {
          std::memcpy(dst_row + (w - 1 - x) * c, src_row + x * c, c);
        }
      }
      break;
    case 3:  // Rotate 180.
      for (size_t y = 0; y < h; ++y) {
        const unsigned char* src_row = src + y * row_bytes;
        unsigned char* dst_row = dst + (h - 1 - y) * row_bytes;
        for (size_t x = 0; x < w; ++x) {
          std::memcpy(dst_row + (w - 1 - x) * c, src_row + x * c, c);
        }
      }
      break;
    case 4:  // Flip vertical.
      for (size_t y = 0; y < h; ++y) {
        std::memcpy(dst + (h - 1 - y) * row_bytes, src + y * row_bytes,
                    row_bytes);
      }
      break;
    case 5:  // Transpose (mirror + rotate 270 CW).
      for (size_t y = 0; y < h; ++y) {
        const unsigned char* src_row = src + y * row_bytes;
        for (size_t x = 0; x < w; ++x) {
          std::memcpy(dst + (x * dst_w + y) * c, src_row + x * c, c);
        }
      }
      break;
    case 6:  // Rotate 90 CW.
      for (size_t y = 0; y < h; ++y) {
        const unsigned char* src_row = src + y * row_bytes;
        const size_t dst_x = h - 1 - y;
        for (size_t x = 0; x < w; ++x) {
          std::memcpy(dst + (x * dst_w + dst_x) * c, src_row + x * c, c);
        }
      }
      break;
    case 7:  // Transverse (mirror + rotate 90 CW).
      for (size_t y = 0; y < h; ++y) {
        const unsigned char* src_row = src + y * row_bytes;
        const size_t dst_x = h - 1 - y;
        for (size_t x = 0; x < w; ++x) {
          std::memcpy(dst + ((w - 1 - x) * dst_w + dst_x) * c, src_row + x * c,
                      c);
        }
      }
      break;
    case 8:  // Rotate 270 CW (90 CCW).
      for (size_t y = 0; y < h; ++y) {
        const unsigned char* src_row = src + y * row_bytes;
        for (size_t x = 0; x < w; ++x) {
          std::memcpy(dst + ((w - 1 - x) * dst_w + y) * c, src_row + x * c, c);
        }
      }
      break;
    default:
      return std::nullopt;
  }
  return result;
}

// Resizes `image_data` (an HWC uint8 image of the size in the target
// dimensions of `parameter`) so it fits the patchify constraints, preserving
// the aspect ratio, and writes the new size back into `parameter`.
//
// Returns whether the image was resized into `resized_image_data`; if not,
// `image_data` already has the right size and is left as is (no copy).
absl::StatusOr<bool> MaybeResizeImageWithSameAspectRatio(
    const unsigned char* image_data,
    std::vector<unsigned char>& resized_image_data,
    ImagePreprocessParameter& parameter) {
  const Dimensions& target_dimensions = parameter.GetTargetDimensions();
  const int height = target_dimensions[1];
  const int width = target_dimensions[2];
  const int patch_width = parameter.GetPatchifyConfig()->patch_width;
  const int patch_height = parameter.GetPatchifyConfig()->patch_height;
  const int max_num_patches = parameter.GetPatchifyConfig()->max_num_patches;

  ABSL_ASSIGN_OR_RETURN(
      auto size, GetAspectRatioPreservingSize(
                     width, height, parameter.GetPatchifyConfig().value()));
  int new_height = size.first;
  int new_width = size.second;

  if (new_height == height && new_width == width) {
    return false;
  }
  ABSL_LOG(INFO) << "Resize image from " << width << "x" << height << " to "
                 << new_width << "x" << new_height << " which will result in "
                 << static_cast<int>(new_width / patch_width) *
                        (new_height / patch_height)
                 << " patches to fit the max_num_patches: " << max_num_patches
                 << " limit.";
  parameter.SetTargetDimensions(
      {target_dimensions[0], new_height, new_width, target_dimensions[3]});

  resized_image_data.resize(static_cast<size_t>(target_dimensions[0]) *
                            new_height * new_width * target_dimensions[3]);

  const int batch_size = target_dimensions[0];
  const int channels = target_dimensions[3];

  for (int i = 0; i < batch_size; ++i) {
    const unsigned char* input_data =
        image_data + static_cast<size_t>(i) * height * width * channels;
    unsigned char* output_data =
        resized_image_data.data() + i * new_height * new_width * channels;

    ABSL_RETURN_IF_ERROR(ResizeSrgbUint8(input_data, width, height, output_data,
                                         new_width, new_height, channels));
  }

  return true;
}

// Applies the per-channel affine transform `x * scale[c] + offset[c]` to rows
// of interleaved uint8 pixels using the SIMD pixel converter.
class AffinePixelConverter {
 public:
  AffinePixelConverter(int channels, absl::Span<const float> scale,
                       absl::Span<const float> offset)
      : channels_(channels), scale_(scale), offset_(offset) {}

  void operator()(const uint8_t* src, float* dst, size_t num_pixels) const {
    ConvertUint8ToFloat(src, dst, num_pixels, channels_, scale_, offset_);
  }

 private:
  int channels_;
  absl::Span<const float> scale_;
  absl::Span<const float> offset_;
};

// Resizes, rescales, normalizes and optionally patchifies pixels that have
// already been decoded. Both Preprocess() overloads funnel through here, so
// the two entry points cannot drift apart: they differ only in where the
// pixels came from.
//
// `pixels` holds `width` * `height` * `channels` bytes in HWC order.
// `channels` is not always 3: a caller that asks for fixed target dimensions
// gets the channel count it named there.
absl::StatusOr<InputImage> PreprocessDecodedPixels(
    const unsigned char* pixels, int width, int height, int channels,
    const ImagePreprocessParameter& parameter) {
  const Dimensions& target_dimensions = parameter.GetTargetDimensions();

  std::vector<unsigned char> resized_image;
  // The pixels to convert: `resized_image`, or the input if it needs no resize.
  absl::Span<const unsigned char> resized_pixels;
  ImagePreprocessParameter updated_parameter = parameter;
  if (target_dimensions.empty()) {
    // No fixed target dimensions: resize while preserving the aspect ratio so
    // the image fits the patchify constraints (used by patchifying encoders).
    // The helper reads the current size off the target dimensions and writes
    // the size it settled on back into them, so seed them with the input size.
    updated_parameter.SetTargetDimensions({1, height, width, channels});
    ABSL_ASSIGN_OR_RETURN(const bool resized,
                          MaybeResizeImageWithSameAspectRatio(
                              pixels, resized_image, updated_parameter));
    if (resized) {
      resized_pixels = absl::MakeConstSpan(resized_image);
    } else {
      resized_pixels = absl::MakeConstSpan(
          pixels, static_cast<size_t>(width) * height * channels);
    }
  } else {
    // Fixed target dimensions: resize directly to the requested size.
    const int target_height = target_dimensions.at(1);
    const int target_width = target_dimensions.at(2);
    const int target_channels = target_dimensions.at(3);

    resized_image.resize(static_cast<size_t>(target_width) * target_height *
                         target_channels);

    ABSL_RETURN_IF_ERROR(ResizeSrgbUint8(pixels, width, height,
                                         resized_image.data(), target_width,
                                         target_height, target_channels));
    resized_pixels = absl::MakeConstSpan(resized_image);
  }

  const Dimensions& final_dimensions = updated_parameter.GetTargetDimensions();
  const int batch_size = final_dimensions.at(0);
  const int target_height = final_dimensions.at(1);
  const int target_width = final_dimensions.at(2);
  const int target_channels = final_dimensions.at(3);

  // Compute per-channel scale and offset for affine rescale & normalization:
  // float_val = uint8_val * scale[c] + offset[c].
  const float rescale_factor =
      updated_parameter.GetNormalizationConfig().has_value()
          ? updated_parameter.GetNormalizationConfig()->rescale_factor
          : (1.0f / 255.0f);
  std::vector<float> scale(target_channels, rescale_factor);
  std::vector<float> offset(target_channels, 0.0f);

  if (updated_parameter.GetNormalizationConfig().has_value()) {
    const auto& normalization_config =
        *updated_parameter.GetNormalizationConfig();
    if (normalization_config.mean.size() !=
            static_cast<size_t>(target_channels) ||
        normalization_config.std.size() !=
            static_cast<size_t>(target_channels)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Normalization mean/std size does not match the number of channels (",
          target_channels, ")."));
    }
    for (int ch = 0; ch < target_channels; ++ch) {
      scale[ch] = rescale_factor / normalization_config.std[ch];
      offset[ch] =
          -normalization_config.mean[ch] / normalization_config.std[ch];
    }
  }

  if (updated_parameter.GetPatchifyConfig().has_value()) {
    return PatchifyImage(resized_pixels, updated_parameter,
                         AffinePixelConverter(target_channels, scale, offset));
  }

  const size_t num_elements = static_cast<size_t>(batch_size) * target_height *
                              target_width * target_channels;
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
  ConvertUint8ToFloat(
      resized_pixels.data(), float_buffer_ptr,
      static_cast<size_t>(batch_size) * target_height * target_width,
      target_channels, scale, offset);
  InputImage processed_image(std::move(processed_tensor_buffer));

  return processed_image;
}

}  // namespace

absl::StatusOr<InputImage> StbImagePreprocessor::Preprocess(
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

  ABSL_ASSIGN_OR_RETURN(absl::string_view input_image_bytes,
                        input_image.GetRawImageBytes());

  const Dimensions& target_dimensions = parameter.GetTargetDimensions();

  int original_width, original_height, original_channels;
  if (!parameter.GetPatchifyConfig().has_value() &&
      target_dimensions.size() != 4) {
    return absl::InvalidArgumentError(
        absl::StrCat("Target dimensions must be (batch, height, width, "
                     "channels). Got dimensions size: ",
                     target_dimensions.size()));
  }
  const int desired_channels = parameter.GetPatchifyConfig().has_value()
                                   ? kDesiredChannels
                                   : target_dimensions.at(3);
  unsigned char* decoded_image = stbi_load_from_memory(
      reinterpret_cast<const stbi_uc*>(input_image_bytes.data()),
      input_image_bytes.size(), &original_width, &original_height,
      &original_channels, desired_channels);
  if (decoded_image == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Failed to decode image. Reason: ", stbi_failure_reason()));
  }
  // Use a unique_ptr to ensure the decoded image is freed.
  std::unique_ptr<unsigned char[], void (*)(void*)> decoded_image_ptr(
      decoded_image, stbi_image_free);

  const int orientation = internal::ParseExifOrientation(input_image_bytes);
  std::optional<OrientedImage> oriented_image =
      ApplyExifOrientation(decoded_image, original_width, original_height,
                           desired_channels, orientation);
  int upright_width = original_width;
  int upright_height = original_height;
  const unsigned char* pixels = decoded_image;
  if (oriented_image.has_value()) {
    pixels = oriented_image->pixels.data();
    upright_width = oriented_image->width;
    upright_height = oriented_image->height;
    decoded_image_ptr.reset();
  }

  return PreprocessDecodedPixels(pixels, upright_width, upright_height,
                                 desired_channels, parameter);
}

absl::StatusOr<InputImage> StbImagePreprocessor::Preprocess(
    const DecodedImage& decoded_image,
    const ImagePreprocessParameter& parameter) {
  // Check the dimensions before multiplying them out: a negative value would
  // wrap round in the size_t product below and turn a bad argument into an
  // enormous, meaningless expectation.
  if (decoded_image.width <= 0 || decoded_image.height <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Decoded image dimensions must be positive, got ",
                     decoded_image.width, "x", decoded_image.height, "."));
  }
  const size_t expected_size = static_cast<size_t>(decoded_image.width) *
                               decoded_image.height * kDesiredChannels;
  if (decoded_image.pixels.size() != expected_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("Decoded image carries ", decoded_image.pixels.size(),
                     " bytes, but ", decoded_image.width, "x",
                     decoded_image.height, " RGB needs ", expected_size, "."));
  }

  // Unlike the encoded-bytes overload, there is no decode step left in which
  // to convert the channel count, so the caller cannot ask for an output that
  // is not 3-channel.
  const Dimensions& target_dimensions = parameter.GetTargetDimensions();
  if (target_dimensions.empty()) {
    if (!parameter.GetPatchifyConfig().has_value()) {
      return absl::InvalidArgumentError(
          "Preprocessing a decoded image needs either target dimensions or a "
          "patchify config to determine the output size.");
    }
  } else if (target_dimensions.size() != 4) {
    return absl::InvalidArgumentError(
        absl::StrCat("Target dimensions must be (batch, height, width, "
                     "channels). Got dimensions size: ",
                     target_dimensions.size()));
  } else if (target_dimensions.at(3) != kDesiredChannels) {
    return absl::InvalidArgumentError(absl::StrCat(
        "A decoded image is 8-bit RGB, but the target dimensions ask for ",
        target_dimensions.at(3), " channels."));
  }

  return PreprocessDecodedPixels(decoded_image.pixels.data(),
                                 decoded_image.width, decoded_image.height,
                                 kDesiredChannels, parameter);
}

absl::StatusOr<DecodedImage> StbImagePreprocessor::Decode(
    absl::string_view image_bytes) const {
  int width = 0;
  int height = 0;
  int channels = 0;
  unsigned char* decoded_image = stbi_load_from_memory(
      reinterpret_cast<const stbi_uc*>(image_bytes.data()),
      static_cast<int>(image_bytes.size()), &width, &height, &channels,
      kDesiredChannels);
  if (decoded_image == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Failed to decode image. Reason: ", stbi_failure_reason()));
  }
  // Use a unique_ptr to ensure the decoded image is freed.
  std::unique_ptr<unsigned char[], void (*)(void*)> decoded_image_ptr(
      decoded_image, stbi_image_free);

  const int orientation = internal::ParseExifOrientation(image_bytes);
  DecodedImage image;
  if (std::optional<OrientedImage> oriented_image = ApplyExifOrientation(
          decoded_image, width, height, kDesiredChannels, orientation);
      oriented_image.has_value()) {
    image.width = oriented_image->width;
    image.height = oriented_image->height;
    image.pixels = std::move(oriented_image->pixels);
  } else {
    image.width = width;
    image.height = height;
    image.pixels.assign(
        decoded_image,
        decoded_image + static_cast<size_t>(width) * height * kDesiredChannels);
  }
  return image;
}

absl::StatusOr<ImageSize> StbImagePreprocessor::GetResizedImageSize(
    const InputImage& input_image,
    const ImagePreprocessParameter& parameter) const {
  if (input_image.IsTensorBuffer() || input_image.IsTensorBufferMap()) {
    return absl::UnimplementedError(
        "Getting the resized image size of a preprocessed image is not "
        "supported.");
  }
  ABSL_ASSIGN_OR_RETURN(absl::string_view input_image_bytes,
                        input_image.GetRawImageBytes());
  int original_width = 0;
  int original_height = 0;
  int original_channels = 0;
  if (stbi_info_from_memory(
          reinterpret_cast<const stbi_uc*>(input_image_bytes.data()),
          static_cast<int>(input_image_bytes.size()), &original_width,
          &original_height, &original_channels) == 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Failed to read image header. Reason: ", stbi_failure_reason()));
  }

  const int orientation = internal::ParseExifOrientation(input_image_bytes);
  if (orientation >= 5 && orientation <= 8) {
    std::swap(original_width, original_height);
  }

  // Mirrors the sizing in PreprocessDecodedPixels(): a patchify config resizes
  // the image to fit the patch limit while preserving its aspect ratio,
  // otherwise it is resized to the fixed target dimensions.
  return ComputeResizedImageSize(original_width, original_height, parameter);
}

}  // namespace litert::support
