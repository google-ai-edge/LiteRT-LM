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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "support/preprocessor/image_preprocessor.h"
#include "support/util/io_types.h"

namespace litert::support {

absl::StatusOr<std::pair<int, int>> GetAspectRatioPreservingSize(
    int width, int height,
    const ImagePreprocessParameter::PatchifyConfig& patchify_config) {
  if (patchify_config.patch_width != patchify_config.patch_height) {
    return absl::InvalidArgumentError(
        "Patch width must be equal to patch height.");
  }
  if (width == 0 || height == 0) {
    return absl::InvalidArgumentError("Input image has zero width or height.");
  }

  float total_px = width * height;
  float target_px =
      patchify_config.max_num_patches *
      (patchify_config.patch_width * patchify_config.patch_height);
  float factor = std::sqrt(target_px / total_px);
  float ideal_height = factor * height;
  float ideal_width = factor * width;
  int side_mult =
      patchify_config.pooling_kernel_size * patchify_config.patch_width;

  int target_height =
      static_cast<int>(std::floor(ideal_height / side_mult)) * side_mult;
  int target_width =
      static_cast<int>(std::floor(ideal_width / side_mult)) * side_mult;

  if (target_height == 0 && target_width == 0) {
    return absl::InvalidArgumentError("Attempting to resize to a 0 x 0 image.");
  }

  int max_side_length = (patchify_config.max_num_patches /
                         (patchify_config.pooling_kernel_size *
                          patchify_config.pooling_kernel_size)) *
                        side_mult;
  if (target_height == 0) {
    target_height = side_mult;
    target_width = std::min(
        static_cast<int>(std::floor(static_cast<float>(width) / height)) *
            side_mult,
        max_side_length);
  } else if (target_width == 0) {
    target_width = side_mult;
    target_height = std::min(
        static_cast<int>(std::floor(static_cast<float>(height) / width)) *
            side_mult,
        max_side_length);
  }

  if (target_height * target_width > target_px) {
    return absl::InvalidArgumentError("Resizing exceeds max patches.");
  }

  return std::make_pair(target_height, target_width);
}

namespace {

// The patch grid that PatchifyImage() produces for an image of a given size.
struct PatchGrid {
  // The number of model patches along each axis.
  int num_patches_h = 0;
  int num_patches_w = 0;
  // The size of each model patch, in pixels. A model patch is a single
  // patch, or a group of `pooling_kernel_size` x `pooling_kernel_size`
  // sub-patches if sub-patch merging is enabled.
  int model_patch_height = 0;
  int model_patch_width = 0;

  int NumPatches() const { return num_patches_h * num_patches_w; }
};

// Computes and validates the patch grid for an image of `height` x `width`.
absl::StatusOr<PatchGrid> ComputePatchGrid(
    int height, int width,
    const ImagePreprocessParameter::PatchifyConfig& patchify_config) {
  if (height <= 0 || width <= 0) {
    return absl::InvalidArgumentError("Image dimensions must be positive.");
  }
  const int patch_width = patchify_config.patch_width;
  if (patch_width <= 0) {
    return absl::InvalidArgumentError("Patch width must be positive.");
  }
  const int patch_height = patchify_config.patch_height;
  if (patch_height <= 0) {
    return absl::InvalidArgumentError("Patch height must be positive.");
  }

  const bool merge_patches =
      patchify_config.merge_patches && patchify_config.pooling_kernel_size > 1;
  const int effective_kernel_size =
      merge_patches ? patchify_config.pooling_kernel_size : 1;

  constexpr int kMaxInt = std::numeric_limits<int>::max();
  if (patch_height > kMaxInt / effective_kernel_size ||
      patch_width > kMaxInt / effective_kernel_size) {
    return absl::InvalidArgumentError(
        "Model patch dimensions exceed 32-bit int bounds.");
  }

  PatchGrid grid;
  grid.model_patch_height = patch_height * effective_kernel_size;
  grid.model_patch_width = patch_width * effective_kernel_size;
  if (height % grid.model_patch_height != 0 ||
      width % grid.model_patch_width != 0) {
    return absl::InvalidArgumentError(
        "Image dimensions must be divisible by patch size.");
  }
  grid.num_patches_h = height / grid.model_patch_height;
  grid.num_patches_w = width / grid.model_patch_width;

  const int64_t num_sub_patches =
      static_cast<int64_t>(height / patch_height) * (width / patch_width);
  if (patchify_config.max_num_patches > 0 &&
      num_sub_patches > patchify_config.max_num_patches) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Number of patches (", num_sub_patches, ") exceeds max_num_patches (",
        patchify_config.max_num_patches, ")."));
  }
  if (static_cast<int64_t>(grid.num_patches_h) * grid.num_patches_w > kMaxInt) {
    return absl::InvalidArgumentError(
        "Number of model patches exceeds 32-bit int bounds.");
  }
  return grid;
}

// Copies one row of `model_patch_width` pixels of an already-float image into
// a patch row.
void CopyFloatPatchRow(const float* src_row, float* dst_row,
                       int model_patch_width, int channels) {
  std::memcpy(
      dst_row, src_row,
      static_cast<size_t>(model_patch_width) * channels * sizeof(float));
}

// Functor adapting `Uint8RowConverter` to the `(src_row, dst_row,
// model_patch_width, channels)` signature expected by `PatchifyImageImpl`.
class ConvertUint8PatchRow {
 public:
  explicit ConvertUint8PatchRow(Uint8RowConverter convert_row)
      : convert_row_(convert_row) {}

  void operator()(const uint8_t* src_row, float* dst_row, int model_patch_width,
                  int /*channels*/) const {
    convert_row_(src_row, dst_row, static_cast<size_t>(model_patch_width));
  }

 private:
  Uint8RowConverter convert_row_;
};

// Splits an image of `parameter.GetTargetDimensions()` (NHWC) into model
// patches, populating each patch row with
// `fill_row(batch_idx, src_h, src_w, model_patch_width, channels, dst_row)`.
template <typename FillRowFn>
absl::StatusOr<InputImage> PatchifyImageImpl(
    const ImagePreprocessParameter& parameter, const FillRowFn& fill_row,
    std::optional<size_t> image_data_size = std::nullopt) {
  const auto& patchify_config = parameter.GetPatchifyConfig();
  if (!patchify_config.has_value()) {
    return absl::InternalError("Patchify config is not set.");
  }

  const Dimensions& target_dimensions = parameter.GetTargetDimensions();
  if (target_dimensions.size() != 4) {
    return absl::InvalidArgumentError("Target dimensions must be 4.");
  }
  const int batch_size = target_dimensions[0];
  const int height = target_dimensions[1];
  const int width = target_dimensions[2];
  const int channels = target_dimensions[3];
  if (batch_size <= 0 || channels <= 0) {
    return absl::InvalidArgumentError(
        "Batch size and channels must be positive.");
  }
  if (image_data_size.has_value() &&
      (height < 0 || width < 0 ||
       *image_data_size !=
           static_cast<size_t>(batch_size) * height * width * channels)) {
    return absl::InvalidArgumentError(
        "Image data size does not match target dimensions.");
  }

  ABSL_ASSIGN_OR_RETURN(PatchGrid grid,
                        ComputePatchGrid(height, width, *patchify_config));
  const int num_model_patches = grid.NumPatches();
  const int model_patch_height = grid.model_patch_height;
  const int model_patch_width = grid.model_patch_width;
  constexpr int kMaxInt = std::numeric_limits<int>::max();
  if (model_patch_height > kMaxInt / model_patch_width ||
      model_patch_height * model_patch_width > kMaxInt / channels) {
    return absl::InvalidArgumentError(
        "Model patch feature dimension exceeds 32-bit int bounds.");
  }
  const int model_patch_dim = model_patch_height * model_patch_width * channels;

  LITERT_ASSIGN_OR_RETURN(
      auto patches_buffer,
      ::litert::TensorBuffer::CreateManagedHostMemory(
          MakeRankedTensorType<float>(
              {batch_size, num_model_patches, model_patch_dim}),
          static_cast<size_t>(batch_size) * num_model_patches *
              model_patch_dim * sizeof(float)));

  {
    LITERT_ASSIGN_OR_RETURN(
        auto patches_lock,
        ::litert::TensorBufferScopedLock::Create(
            patches_buffer, ::litert::TensorBuffer::LockMode::kWrite));
    float* patches_ptr = reinterpret_cast<float*>(patches_lock.second);

    for (int b = 0; b < batch_size; ++b) {
      for (int mh = 0; mh < grid.num_patches_h; ++mh) {
        for (int mw = 0; mw < grid.num_patches_w; ++mw) {
          const size_t model_patch_idx =
              static_cast<size_t>(mh) * grid.num_patches_w + mw;
          const size_t global_patch_idx =
              static_cast<size_t>(b) * num_model_patches + model_patch_idx;

          for (int ph = 0; ph < model_patch_height; ++ph) {
            int src_h = mh * model_patch_height + ph;
            int src_w = mw * model_patch_width;
            size_t dest_idx =
                global_patch_idx * model_patch_dim +
                static_cast<size_t>(ph) * model_patch_width * channels;
            fill_row(b, src_h, src_w, model_patch_width, channels,
                     patches_ptr + dest_idx);
          }
        }
      }
    }
  }

  absl::flat_hash_map<std::string, TensorBuffer> tensor_map;
  tensor_map.insert_or_assign("images", std::move(patches_buffer));
  // Transformer (ViT) encoders consume a per-patch "positions_xy" tensor, while
  // single input encoders (e.g. LFM2 VL) only consume the "images" tensor.
  if (patchify_config->emit_positions) {
    LITERT_ASSIGN_OR_RETURN(
        auto positions_buffer,
        ::litert::TensorBuffer::CreateManagedHostMemory(
            MakeRankedTensorType<int32_t>({batch_size, num_model_patches, 2}),
            static_cast<size_t>(batch_size) * num_model_patches * 2 *
                sizeof(int32_t)));
    {
      LITERT_ASSIGN_OR_RETURN(
          auto positions_lock_and_addr,
          ::litert::TensorBufferScopedLock::Create(
              positions_buffer, ::litert::TensorBuffer::LockMode::kWrite));
      int32_t* positions_ptr =
          reinterpret_cast<int32_t*>(positions_lock_and_addr.second);
      for (int b = 0; b < batch_size; ++b) {
        for (int mh = 0; mh < grid.num_patches_h; ++mh) {
          for (int mw = 0; mw < grid.num_patches_w; ++mw) {
            const size_t model_patch_idx =
                static_cast<size_t>(mh) * grid.num_patches_w + mw;
            const size_t global_patch_idx =
                static_cast<size_t>(b) * num_model_patches + model_patch_idx;
            positions_ptr[global_patch_idx * 2 + 0] = mw;
            positions_ptr[global_patch_idx * 2 + 1] = mh;
          }
        }
      }
    }
    tensor_map.insert_or_assign("positions_xy", std::move(positions_buffer));
  }
  return InputImage(std::move(tensor_map));
}

// Splits `image_data` (NHWC) into model patches, writing each patch row with
// `copy_row_fn(src_row, dst_row, model_patch_width, channels)`.
template <typename T, typename CopyRowFn>
absl::StatusOr<InputImage> PatchifyImageImpl(
    absl::Span<const T> image_data, const ImagePreprocessParameter& parameter,
    const CopyRowFn& copy_row_fn) {
  const Dimensions& dims = parameter.GetTargetDimensions();
  return PatchifyImageImpl(
      parameter,
      [image_data, &dims, &copy_row_fn](int b, int src_h, int src_w,
                                        int model_patch_width, int channels,
                                        float* dst_row) {
        const int height = dims[1];
        const int width = dims[2];
        const size_t src_idx =
            ((static_cast<size_t>(b) * height + src_h) * width + src_w) *
            channels;
        copy_row_fn(image_data.data() + src_idx, dst_row, model_patch_width,
                    channels);
      },
      image_data.size());
}

}  // namespace

absl::StatusOr<InputImage> CreatePatchPositionsImage(
    int height, int width, const ImagePreprocessParameter& parameter) {
  const auto& patchify_config = parameter.GetPatchifyConfig();
  if (!patchify_config.has_value()) {
    return absl::InvalidArgumentError("Patchify config is not set.");
  }
  if (!patchify_config->emit_positions) {
    return absl::InvalidArgumentError(
        "Patchify config does not emit patch positions.");
  }
  ABSL_ASSIGN_OR_RETURN(PatchGrid grid,
                        ComputePatchGrid(height, width, *patchify_config));
  const int num_patches = grid.NumPatches();
  absl::flat_hash_map<std::string, TensorBuffer> tensor_map;
  LITERT_ASSIGN_OR_RETURN(
      auto positions_buffer,
      ::litert::TensorBuffer::CreateManagedHostMemory(
          MakeRankedTensorType<int32_t>({1, num_patches, 2}),
          static_cast<size_t>(num_patches) * 2 * sizeof(int32_t)));
  tensor_map.insert_or_assign("positions_xy", std::move(positions_buffer));
  return InputImage(std::move(tensor_map));
}

absl::StatusOr<ImageSize> ComputeResizedImageSize(
    int original_width, int original_height,
    const ImagePreprocessParameter& parameter) {
  const std::optional<ImagePreprocessParameter::PatchifyConfig>&
      patchify_config = parameter.GetPatchifyConfig();
  if (patchify_config.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        (const std::pair<int, int> height_and_width),
        GetAspectRatioPreservingSize(original_width, original_height,
                                     *patchify_config));
    return ImageSize{.width = height_and_width.second,
                     .height = height_and_width.first};
  }
  const Dimensions& target_dimensions = parameter.GetTargetDimensions();
  if (target_dimensions.empty()) {
    return absl::InvalidArgumentError(
        "Either target dimensions or a patchify config is required to "
        "determine the resized image size.");
  }
  if (target_dimensions.size() != 4) {
    return absl::InvalidArgumentError(
        absl::StrCat("Target dimensions must be (batch, height, width, "
                     "channels). Got dimensions size: ",
                     target_dimensions.size()));
  }
  return ImageSize{.width = target_dimensions[2],
                   .height = target_dimensions[1]};
}

absl::StatusOr<InputImage> CreateDryRunImage(
    const InputImage& input_image, const ImageSize& resized_size,
    const ImagePreprocessParameter& parameter) {
  const std::optional<ImagePreprocessParameter::PatchifyConfig>&
      patchify_config = parameter.GetPatchifyConfig();
  if (patchify_config.has_value()) {
    if (patchify_config->emit_positions) {
      return CreatePatchPositionsImage(resized_size.height, resized_size.width,
                                       parameter);
    }
    ABSL_RETURN_IF_ERROR(ComputePatchGrid(resized_size.height,
                                          resized_size.width, *patchify_config)
                             .status());
  }
  return input_image.CreateCopy();
}

absl::StatusOr<InputImage> PatchifyImage(
    const ImagePreprocessParameter& parameter, PatchRowFiller fill_row) {
  return PatchifyImageImpl(parameter, fill_row);
}

absl::StatusOr<InputImage> PatchifyImage(
    absl::Span<const float> image_data,
    const ImagePreprocessParameter& parameter) {
  return PatchifyImageImpl(image_data, parameter, CopyFloatPatchRow);
}

absl::StatusOr<InputImage> PatchifyImage(
    absl::Span<const uint8_t> image_data,
    const ImagePreprocessParameter& parameter, Uint8RowConverter convert_row) {
  return PatchifyImageImpl(image_data, parameter,
                           ConvertUint8PatchRow(convert_row));
}

}  // namespace litert::support
