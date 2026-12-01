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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/components/preprocessor/image_preprocessor.h"

namespace litert::omni {
namespace {

constexpr int kRgbChannels = 3;
constexpr double kPillowBilinearSupport = 1.0;
constexpr int kPillowPrecisionBits = 32 - 8 - 2;
constexpr int32_t kPillowFixedOne = 1 << kPillowPrecisionBits;

double PillowBilinearFilter(double x) {
  x = std::abs(x);
  return x < 1.0 ? 1.0 - x : 0.0;
}

int32_t ToFixed22(double value) {
  return static_cast<int32_t>(value < 0.0 ? -0.5 + value * kPillowFixedOne
                                          : 0.5 + value * kPillowFixedOne);
}

uint8_t Clip8Fixed(int64_t value) {
  const int64_t shifted = value >> kPillowPrecisionBits;
  return static_cast<uint8_t>(std::clamp<int64_t>(shifted, 0, 255));
}

struct BilinearCoeffs {
  int ksize = 0;
  std::vector<int> bounds;
  std::vector<int32_t> kk;
};

absl::Status ValidateRgbPixelSpan(absl::Span<const uint8_t> rgb_pixels,
                                  int width, int height,
                                  size_t bytes_per_pixel_limit,
                                  absl::string_view label) {
  if (width <= 0 || height <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat(label, ": width and height must be positive."));
  }
  const uint64_t num_pixels =
      static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
  if (num_pixels > std::numeric_limits<size_t>::max() / bytes_per_pixel_limit) {
    return absl::InvalidArgumentError(
        absl::StrCat(label, ": image pixel count overflows addressable size."));
  }
  const uint64_t expected_bytes = num_pixels * kRgbChannels;
  if (static_cast<uint64_t>(rgb_pixels.size()) != expected_bytes) {
    return absl::InvalidArgumentError(
        absl::StrCat(label, ": expected ", expected_bytes, " RGB bytes, got ",
                     rgb_pixels.size(), "."));
  }
  return absl::OkStatus();
}

absl::StatusOr<RgbImageView> ConvertRawPixelsToRgb(
    absl::Span<const uint8_t> image_bytes, int width, int height, int channels,
    std::vector<uint8_t>& owned_storage) {
  if (channels != 1 && channels != 3 && channels != 4) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Raw ImageInput channels must be 1, 3, or 4, got ", channels, "."));
  }
  const uint64_t num_pixels =
      static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
  if (num_pixels > std::numeric_limits<size_t>::max() / 4) {
    return absl::InvalidArgumentError(
        "Raw ImageInput pixel count exceeds addressable memory limit.");
  }
  const uint64_t expected_bytes = num_pixels * static_cast<uint64_t>(channels);
  if (static_cast<uint64_t>(image_bytes.size()) != expected_bytes) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Raw ImageInput byte size (", image_bytes.size(),
        ") does not match width*height*channels (", expected_bytes, ")."));
  }
  if (channels == 3) {
    return RgbImageView{
        .pixels = image_bytes, .width = width, .height = height};
  }
  owned_storage.clear();
  owned_storage.reserve(static_cast<size_t>(num_pixels) * kRgbChannels);
  if (channels == 4) {
    for (size_t i = 0; i < image_bytes.size(); i += 4) {
      owned_storage.push_back(image_bytes[i]);
      owned_storage.push_back(image_bytes[i + 1]);
      owned_storage.push_back(image_bytes[i + 2]);
    }
  } else {
    for (uint8_t gray : image_bytes) {
      owned_storage.push_back(gray);
      owned_storage.push_back(gray);
      owned_storage.push_back(gray);
    }
  }
  return RgbImageView{
      .pixels = absl::MakeConstSpan(owned_storage),
      .width = width,
      .height = height,
  };
}

absl::StatusOr<BilinearCoeffs> PrecomputeBilinearCoeffs(int in_size,
                                                        int out_size) {
  if (in_size <= 0 || out_size <= 0 || in_size > kMaxResampleDimension ||
      out_size > kMaxResampleDimension) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Resample dimensions (%d -> %d) out of supported range [1, %d].",
        in_size, out_size, kMaxResampleDimension));
  }
  const double scale = static_cast<double>(in_size) / out_size;
  const double filterscale = std::max(scale, 1.0);
  const double support = kPillowBilinearSupport * filterscale;
  const int64_t ksize64 = static_cast<int64_t>(std::ceil(support)) * 2 + 1;
  if (ksize64 <= 0 || ksize64 > std::numeric_limits<int>::max() ||
      static_cast<uint64_t>(out_size) >
          std::numeric_limits<size_t>::max() /
              (static_cast<uint64_t>(ksize64) * sizeof(int32_t))) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Resample kernel table size (%d x %d) exceeds supported limit.",
        out_size, ksize64));
  }
  const int ksize = static_cast<int>(ksize64);

  BilinearCoeffs coeffs;
  coeffs.ksize = ksize;
  coeffs.bounds.resize(static_cast<size_t>(out_size) * 2);
  coeffs.kk.assign(static_cast<size_t>(out_size) * ksize, 0);

  std::vector<double> window(ksize, 0.0);
  const double inv_filterscale = 1.0 / filterscale;
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = (xx + 0.5) * scale;
    const int64_t xmin64 = std::clamp<int64_t>(
        static_cast<int64_t>(center - support + 0.5), 0, in_size);
    const int64_t xmax_end64 = std::clamp<int64_t>(
        static_cast<int64_t>(center + support + 0.5), xmin64, in_size);
    const int xmin = static_cast<int>(xmin64);
    const int xmax =
        static_cast<int>(std::min<int64_t>(xmax_end64 - xmin64, ksize64));

    double weight_sum = 0.0;
    for (int x = 0; x < xmax; ++x) {
      window[x] =
          PillowBilinearFilter((x + xmin - center + 0.5) * inv_filterscale);
      weight_sum += window[x];
    }
    int32_t* row_kk = &coeffs.kk[static_cast<size_t>(xx) * ksize];
    for (int x = 0; x < xmax; ++x) {
      if (weight_sum != 0.0) {
        window[x] /= weight_sum;
      }
      row_kk[x] = ToFixed22(window[x]);
    }
    coeffs.bounds[static_cast<size_t>(xx) * 2 + 0] = xmin;
    coeffs.bounds[static_cast<size_t>(xx) * 2 + 1] = xmax;
  }
  return coeffs;
}

absl::StatusOr<std::vector<uint8_t>> ResampleHorizontalRgb(
    absl::Span<const uint8_t> src, int src_w, int src_h, int dst_w) {
  ABSL_ASSIGN_OR_RETURN(const BilinearCoeffs coeffs,
                        PrecomputeBilinearCoeffs(src_w, dst_w));
  std::vector<uint8_t> out(static_cast<size_t>(src_h) * dst_w * kRgbChannels);
  for (int yy = 0; yy < src_h; ++yy) {
    const uint8_t* src_row =
        src.data() + static_cast<size_t>(yy) * src_w * kRgbChannels;
    uint8_t* out_row =
        out.data() + static_cast<size_t>(yy) * dst_w * kRgbChannels;
    for (int xx = 0; xx < dst_w; ++xx) {
      const int xmin = coeffs.bounds[static_cast<size_t>(xx) * 2 + 0];
      const int xsize = coeffs.bounds[static_cast<size_t>(xx) * 2 + 1];
      const int32_t* kk = &coeffs.kk[static_cast<size_t>(xx) * coeffs.ksize];
      for (int ch = 0; ch < kRgbChannels; ++ch) {
        int64_t sum = int64_t{1} << (kPillowPrecisionBits - 1);
        for (int x = 0; x < xsize; ++x) {
          sum +=
              static_cast<int64_t>(
                  src_row[static_cast<size_t>(xmin + x) * kRgbChannels + ch]) *
              static_cast<int64_t>(kk[x]);
        }
        out_row[static_cast<size_t>(xx) * kRgbChannels + ch] = Clip8Fixed(sum);
      }
    }
  }
  return out;
}

absl::StatusOr<std::vector<uint8_t>> ResampleVerticalRgb(
    absl::Span<const uint8_t> src, int width, int src_h, int dst_h) {
  ABSL_ASSIGN_OR_RETURN(const BilinearCoeffs coeffs,
                        PrecomputeBilinearCoeffs(src_h, dst_h));
  std::vector<uint8_t> out(static_cast<size_t>(dst_h) * width * kRgbChannels);
  for (int yy = 0; yy < dst_h; ++yy) {
    const int ymin = coeffs.bounds[static_cast<size_t>(yy) * 2 + 0];
    const int ysize = coeffs.bounds[static_cast<size_t>(yy) * 2 + 1];
    const int32_t* kk = &coeffs.kk[static_cast<size_t>(yy) * coeffs.ksize];
    uint8_t* out_row =
        out.data() + static_cast<size_t>(yy) * width * kRgbChannels;
    for (int xx = 0; xx < width; ++xx) {
      for (int ch = 0; ch < kRgbChannels; ++ch) {
        int64_t sum = int64_t{1} << (kPillowPrecisionBits - 1);
        for (int y = 0; y < ysize; ++y) {
          sum += static_cast<int64_t>(
                     src[(static_cast<size_t>(ymin + y) * width + xx) *
                             kRgbChannels +
                         ch]) *
                 static_cast<int64_t>(kk[y]);
        }
        out_row[static_cast<size_t>(xx) * kRgbChannels + ch] = Clip8Fixed(sum);
      }
    }
  }
  return out;
}

absl::Status ValidateNormalizationParams(const std::array<float, 3>& std_vals,
                                         absl::string_view label) {
  for (int c = 0; c < kRgbChannels; ++c) {
    if (!std::isfinite(std_vals[c]) || std_vals[c] == 0.0f) {
      return absl::InvalidArgumentError(absl::StrCat(
          label, ": normalization std must be finite and non-zero."));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<RgbImageView> DecodeImageInputToRgb(
    absl::Span<const uint8_t> image_bytes, int width, int height, int channels,
    const lm::ImagePreprocessor* absl_nullable preprocessor,
    std::vector<uint8_t>& owned_storage) {
  if (image_bytes.empty()) {
    return absl::InvalidArgumentError(
        "ImageInput image_bytes must not be empty.");
  }
  if (width < 0 || height < 0 || (width > 0) != (height > 0)) {
    return absl::InvalidArgumentError(
        "ImageInput width and height must both be positive for raw pixels or "
        "both be zero for encoded images.");
  }
  if (width > 0 && height > 0) {
    return ConvertRawPixelsToRgb(image_bytes, width, height, channels,
                                 owned_storage);
  }
  if (preprocessor == nullptr) {
    return absl::FailedPreconditionError(
        "An ImagePreprocessor is required to decode compressed image bytes.");
  }
  const absl::string_view encoded(
      reinterpret_cast<const char*>(image_bytes.data()), image_bytes.size());
  ABSL_ASSIGN_OR_RETURN(lm::DecodedImage decoded,
                        preprocessor->Decode(encoded));
  if (decoded.width <= 0 || decoded.height <= 0 ||
      static_cast<uint64_t>(decoded.width) >
          std::numeric_limits<size_t>::max() /
              (static_cast<uint64_t>(decoded.height) * 4) ||
      static_cast<uint64_t>(decoded.pixels.size()) !=
          static_cast<uint64_t>(decoded.width) * decoded.height *
              kRgbChannels) {
    return absl::InternalError(absl::StrCat(
        "Decoded image has inconsistent dimensions (", decoded.width, "x",
        decoded.height, ") and byte size (", decoded.pixels.size(), ")."));
  }
  owned_storage = std::move(decoded.pixels);
  return RgbImageView{
      .pixels = absl::MakeConstSpan(owned_storage),
      .width = decoded.width,
      .height = decoded.height,
  };
}

absl::StatusOr<std::vector<uint8_t>> PilResizeBilinearRgb(
    absl::Span<const uint8_t> src_rgb, int src_w, int src_h, int dst_w,
    int dst_h) {
  ABSL_RETURN_IF_ERROR(ValidateRgbPixelSpan(src_rgb, src_w, src_h,
                                            /*bytes_per_pixel_limit=*/4,
                                            "PilResizeBilinearRgb source"));
  if (dst_w <= 0 || dst_h <= 0 || src_w > kMaxResampleDimension ||
      src_h > kMaxResampleDimension || dst_w > kMaxResampleDimension ||
      dst_h > kMaxResampleDimension) {
    return absl::InvalidArgumentError(
        "PilResizeBilinearRgb dimensions out of valid range.");
  }
  const uint64_t dst_pixels =
      static_cast<uint64_t>(dst_w) * static_cast<uint64_t>(dst_h);
  const uint64_t horiz_pixels =
      static_cast<uint64_t>(dst_w) * static_cast<uint64_t>(src_h);
  if (dst_pixels > std::numeric_limits<size_t>::max() / 4 ||
      horiz_pixels > std::numeric_limits<size_t>::max() / 4) {
    return absl::InvalidArgumentError(
        "PilResizeBilinearRgb target size overflows addressable memory.");
  }
  if (src_w == dst_w && src_h == dst_h) {
    return std::vector<uint8_t>(src_rgb.begin(), src_rgb.end());
  }

  std::vector<uint8_t> horiz;
  absl::Span<const uint8_t> vert_in = src_rgb;
  if (src_w != dst_w) {
    ABSL_ASSIGN_OR_RETURN(horiz,
                          ResampleHorizontalRgb(src_rgb, src_w, src_h, dst_w));
    if (src_h == dst_h) {
      return horiz;
    }
    vert_in = absl::MakeConstSpan(horiz);
  }
  return ResampleVerticalRgb(vert_in, dst_w, src_h, dst_h);
}

absl::StatusOr<std::vector<uint8_t>> ResizeAndPadSquareRgb(
    absl::Span<const uint8_t> src_rgb, int src_w, int src_h, int target_size,
    uint8_t pad_value, int min_resized_dim) {
  ABSL_RETURN_IF_ERROR(ValidateRgbPixelSpan(src_rgb, src_w, src_h,
                                            /*bytes_per_pixel_limit=*/4,
                                            "ResizeAndPadSquareRgb source"));
  if (target_size <= 0 || target_size > kMaxResampleDimension) {
    return absl::InvalidArgumentError(
        "ResizeAndPadSquareRgb target_size out of valid range.");
  }
  const uint64_t target_pixels =
      static_cast<uint64_t>(target_size) * static_cast<uint64_t>(target_size);
  if (target_pixels > std::numeric_limits<size_t>::max() / 4) {
    return absl::InvalidArgumentError(
        "ResizeAndPadSquareRgb target_size overflows addressable memory.");
  }
  const int clamped_min = std::clamp(min_resized_dim, 1, target_size);
  const int max_dim = std::max(src_w, src_h);
  const int dst_h = std::clamp(
      static_cast<int>(static_cast<double>(src_h) / max_dim * target_size),
      clamped_min, target_size);
  const int dst_w = std::clamp(
      static_cast<int>(static_cast<double>(src_w) / max_dim * target_size),
      clamped_min, target_size);

  ABSL_ASSIGN_OR_RETURN(
      const std::vector<uint8_t> resized,
      PilResizeBilinearRgb(src_rgb, src_w, src_h, dst_w, dst_h));

  std::vector<uint8_t> square(static_cast<size_t>(target_pixels) * kRgbChannels,
                              pad_value);
  const int pad_top = (target_size - dst_h) / 2;
  const int pad_left = (target_size - dst_w) / 2;
  const size_t row_bytes = static_cast<size_t>(dst_w) * kRgbChannels;
  for (int y = 0; y < dst_h; ++y) {
    const size_t src_off = static_cast<size_t>(y) * row_bytes;
    const size_t dst_off =
        (static_cast<size_t>(y + pad_top) * target_size + pad_left) *
        kRgbChannels;
    std::copy_n(resized.data() + src_off, row_bytes, square.data() + dst_off);
  }
  return square;
}

absl::StatusOr<std::vector<float>> NormalizeRgbToNchw(
    absl::Span<const uint8_t> rgb_pixels, int width, int height,
    const std::array<float, 3>& mean, const std::array<float, 3>& std_vals) {
  ABSL_RETURN_IF_ERROR(ValidateRgbPixelSpan(
      rgb_pixels, width, height, /*bytes_per_pixel_limit=*/3 * sizeof(float),
      "NormalizeRgbToNchw"));
  ABSL_RETURN_IF_ERROR(
      ValidateNormalizationParams(std_vals, "NormalizeRgbToNchw"));

  const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);
  std::vector<float> nchw(plane * kRgbChannels);
  for (size_t i = 0; i < plane; ++i) {
    const size_t hwc_base = i * kRgbChannels;
    for (int c = 0; c < kRgbChannels; ++c) {
      nchw[c * plane + i] =
          (static_cast<float>(rgb_pixels[hwc_base + c]) / 255.0f - mean[c]) /
          std_vals[c];
    }
  }
  return nchw;
}

absl::StatusOr<std::vector<float>> NormalizeRgbToHwc(
    absl::Span<const uint8_t> rgb_pixels, int width, int height,
    const std::array<float, 3>& mean, const std::array<float, 3>& std_vals) {
  ABSL_RETURN_IF_ERROR(ValidateRgbPixelSpan(
      rgb_pixels, width, height, /*bytes_per_pixel_limit=*/3 * sizeof(float),
      "NormalizeRgbToHwc"));
  ABSL_RETURN_IF_ERROR(
      ValidateNormalizationParams(std_vals, "NormalizeRgbToHwc"));

  const size_t num_elems = rgb_pixels.size();
  std::vector<float> hwc(num_elems);
  for (size_t i = 0; i < num_elems; i += kRgbChannels) {
    for (int c = 0; c < kRgbChannels; ++c) {
      hwc[i + c] = (static_cast<float>(rgb_pixels[i + c]) / 255.0f - mean[c]) /
                   std_vals[c];
    }
  }
  return hwc;
}

}  // namespace litert::omni
