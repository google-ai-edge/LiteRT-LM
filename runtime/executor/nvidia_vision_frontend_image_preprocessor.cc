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

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "runtime/executor/nvidia_pixtral_image_preprocess.h"
#include "runtime/executor/nvidia_radio_image_preprocess.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "support/util/io_types.h"

namespace litert::lm {
namespace {

using TensorMap = absl::flat_hash_map<std::string, ::litert::TensorBuffer>;

// Only images have an explicit shape. All metadata tensors are vectors.
template <typename T>
absl::Status AddTensor(TensorMap& tensors, std::string name,
                       absl::Span<const T> values, Dimensions shape = {}) {
  if (shape.empty()) {
    if (values.size() > std::numeric_limits<int32_t>::max()) {
      return absl::InvalidArgumentError("Vision metadata exceeds int32 shape.");
    }
    shape.push_back(static_cast<int32_t>(values.size()));
  }
  LITERT_ASSIGN_OR_RETURN(auto tensor,
                          CopyToTensorBuffer<T>(values, std::move(shape)));
  tensors.emplace(std::move(name), std::move(tensor));
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<support::InputImage> PixtralImagePreprocessor::Preprocess(
    const support::InputImage& input_image, const ImagePreprocessParameter&) {
  if (input_image.IsTensorBufferMap() || input_image.IsTensorBuffer()) {
    return input_image.CreateCopy();
  }
  if (!decoder_) {
    return absl::FailedPreconditionError("Missing Pixtral image decoder.");
  }
  ABSL_ASSIGN_OR_RETURN(auto bytes, input_image.GetRawImageBytes());
  ABSL_ASSIGN_OR_RETURN(auto image,
                        PreprocessPixtralImage(bytes, *decoder_, config_));
  ABSL_ASSIGN_OR_RETURN(auto layout,
                        PixtralExpandImageTokens(image.valid_grid, config_));
  std::replace(layout.begin(), layout.end(), config_.image_token_id, -1);

  TensorMap tensors;
  ABSL_RETURN_IF_ERROR(AddTensor<float>(tensors, "images", image.images,
                                        {1, image.height, image.width, 3}));
  ABSL_RETURN_IF_ERROR(AddTensor<int32_t>(
      tensors, "valid_grid", {image.valid_grid.rows, image.valid_grid.cols}));
  ABSL_RETURN_IF_ERROR(AddTensor<int32_t>(tensors, "token_layout", layout));
  if (!image.patch_attention_mask.empty()) {
    ABSL_RETURN_IF_ERROR(AddTensor<float>(tensors, "patch_attention_mask",
                                          image.patch_attention_mask));
  }
  return support::InputImage(std::move(tensors));
}

absl::StatusOr<support::InputImage> RadioImagePreprocessor::Preprocess(
    const support::InputImage& input_image, const ImagePreprocessParameter&) {
  if (input_image.IsTensorBufferMap() || input_image.IsTensorBuffer()) {
    return input_image.CreateCopy();
  }
  if (!decoder_) {
    return absl::FailedPreconditionError("Missing RADIO image decoder.");
  }
  ABSL_ASSIGN_OR_RETURN(auto bytes, input_image.GetRawImageBytes());
  ABSL_ASSIGN_OR_RETURN(auto image,
                        PreprocessRadioImage(bytes, *decoder_, config_));

  TensorMap tensors;
  const int size = config_.tile_size;
  ABSL_RETURN_IF_ERROR(AddTensor<float>(tensors, "images", image.images,
                                        {image.num_tiles, size, size, 3}));
  return support::InputImage(std::move(tensors));
}

}  // namespace litert::lm
