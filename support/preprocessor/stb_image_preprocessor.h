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

#ifndef THIRD_PARTY_ODML_LITERT_LM_SUPPORT_PREPROCESSOR_STB_IMAGE_PREPROCESSOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_SUPPORT_PREPROCESSOR_STB_IMAGE_PREPROCESSOR_H_

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "support/preprocessor/image_preprocessor.h"
#include "support/util/io_types.h"

namespace litert::support {

// Preprocessor for image using stb image library.
// Main purpose is to process raw image bytes into a resized image TensorBuffer.
class StbImagePreprocessor : public ImagePreprocessor {
 public:
  // Declaring any Preprocess overload here would otherwise hide every
  // Preprocess the base class declares, so pull them all back into scope.
  using ImagePreprocessor::Preprocess;

  // Preprocesses the raw image bytes into a resized image TensorBuffer,
  // applying JPEG/PNG EXIF orientation (if present) so the output is upright.
  //
  // If PatchifyConfig is set, the image will be patchified, with the image
  // resized to the largest possible size that fits the max_num_patches limit
  // while maintaining the original aspect ratio.
  absl::StatusOr<InputImage> Preprocess(
      const InputImage& input_image,
      const ImagePreprocessParameter& parameter) override;

  // Preprocesses already decoded 8-bit RGB pixels. Applies the same resize,
  // rescale, normalization and patchify steps as the overload above; only the
  // decode is skipped.
  absl::StatusOr<InputImage> Preprocess(
      const DecodedImage& decoded_image,
      const ImagePreprocessParameter& parameter) override;

  // Decodes the raw image bytes into upright 8-bit RGB pixels using stb_image
  // (honoring JPEG/PNG EXIF orientation if present).
  absl::StatusOr<DecodedImage> Decode(
      absl::string_view image_bytes) const override;

  // Returns the size Preprocess() resizes the raw image to, reading only the
  // image header (via stb_image) and JPEG/PNG EXIF orientation.
  absl::StatusOr<ImageSize> GetResizedImageSize(
      const InputImage& input_image,
      const ImagePreprocessParameter& parameter) const override;
};

namespace internal {

// Parses the EXIF Orientation tag (0x0112) from a JPEG APP1 segment.
// Returns a value in [1, 8], or 1 for non-JPEG inputs or absent/malformed EXIF.
int ParseJpegExifOrientation(absl::string_view image_bytes);

// Parses the EXIF Orientation tag (0x0112) from a PNG eXIf chunk.
// Returns a value in [1, 8], or 1 for non-PNG inputs or absent/malformed eXIf.
int ParsePngExifOrientation(absl::string_view image_bytes);

// Parses the EXIF Orientation tag (0x0112) from supported encoded image bytes
// (JPEG APP1 EXIF or PNG eXIf). Returns a value in [1, 8], defaulting to 1.
int ParseExifOrientation(absl::string_view image_bytes);

}  // namespace internal

}  // namespace litert::support

#endif  // THIRD_PARTY_ODML_LITERT_LM_SUPPORT_PREPROCESSOR_STB_IMAGE_PREPROCESSOR_H_
