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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_VISION_FRONTEND_METADATA_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_VISION_FRONTEND_METADATA_H_

#include <functional>
#include <memory>
#include <variant>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "runtime/executor/nvidia_pixtral_image_preprocess.h"
#include "runtime/executor/nvidia_radio_image_preprocess.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"

// This code is backend-neutral. It sits in a file that the owner of NVIDIA's
// backend maintains because the bundles that carry this vision front end run on
// NVIDIA's backend today. Its symbols do not name NVIDIA, so that the file can
// move without a change of code.
namespace litert::lm {

// The vision front end that the metadata of a bundle selects. The default
// monostate keeps the standard resize/patchify preprocessor.
using ImageFrontendConfig =
    std::variant<std::monostate, PixtralImageConfig, RadioImageConfig>;

// Wraps the image decoder with the preprocessor of a vision front end.
using ImageFrontendFactory = std::function<std::unique_ptr<ImagePreprocessor>(
    std::unique_ptr<ImagePreprocessor> decoder)>;

// The front end that `vision_frontend` selects for `model`, configured from
// its options and from the normalization of `params`, the image preprocessing
// parameters of the model. Monostate when image input is off or no front end
// is set. A front end needs 1/255 rescaling and neither a fixed resize nor a
// patchify configuration: anything else is an error.
absl::StatusOr<ImageFrontendConfig> GetImageFrontendConfig(
    const proto::GenericModel& model,
    const proto::VisionFrontendConfig& vision_frontend,
    const ImagePreprocessParameter& params);

// An empty function for a model that selects no front end; otherwise a
// function that owns the configuration of GetImageFrontendConfig and returns a
// PixtralImagePreprocessor or a RadioImagePreprocessor
// (nvidia_vision_frontend_image_preprocessor.h) around the decoder that it is
// given.
absl::StatusOr<ImageFrontendFactory> CreateImageFrontendFactory(
    const proto::GenericModel& model,
    const proto::VisionFrontendConfig& vision_frontend,
    const ImagePreprocessParameter& params);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_VISION_FRONTEND_METADATA_H_
