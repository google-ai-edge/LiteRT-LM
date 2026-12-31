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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_VISION_FRONTEND_IMAGE_PREPROCESSOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_VISION_FRONTEND_IMAGE_PREPROCESSOR_H_

#include <memory>
#include <utility>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "runtime/executor/nvidia_pixtral_image_preprocess.h"
#include "runtime/executor/nvidia_radio_image_preprocess.h"
#include "support/util/io_types.h"

// This code is backend-neutral. It sits in a file that the owner of NVIDIA's
// backend maintains because the bundles that carry this vision front end run on
// NVIDIA's backend today. Its symbols do not name NVIDIA, so that the file can
// move without a change of code.
namespace litert::lm {

// Both frontends use their model config, not the generic resize and patchify
// parameters. They pass preprocessed tensors and maps through by reference.
// Only encoded images require a decoder.

// Packs a single image into a tensor map:
//   images: float [1, H, W, 3], including any bucket padding.
//   valid_grid: int32 [2], valid rows and columns after spatial merging.
//   token_layout: int32 [L], -1 for each feature, text IDs for row breaks/end.
//   patch_attention_mask: float [P], additive pre-merge mask, only if padded.
class PixtralImagePreprocessor final : public ImagePreprocessor {
 public:
  PixtralImagePreprocessor(PixtralImageConfig config,
                           std::unique_ptr<ImagePreprocessor> decoder)
      : config_(std::move(config)), decoder_(std::move(decoder)) {}

  using ImagePreprocessor::Preprocess;
  absl::StatusOr<support::InputImage> Preprocess(
      const support::InputImage& input_image,
      const ImagePreprocessParameter& parameter) override;

 private:
  PixtralImageConfig config_;
  std::unique_ptr<ImagePreprocessor> decoder_;
};

// Packs all tiles, including the optional final thumbnail, into one map entry:
// images: float [N, S, S, 3]. The prompt supplies the image prefix and suffix.
class RadioImagePreprocessor final : public ImagePreprocessor {
 public:
  RadioImagePreprocessor(RadioImageConfig config,
                         std::unique_ptr<ImagePreprocessor> decoder)
      : config_(std::move(config)), decoder_(std::move(decoder)) {}

  using ImagePreprocessor::Preprocess;
  absl::StatusOr<support::InputImage> Preprocess(
      const support::InputImage& input_image,
      const ImagePreprocessParameter& parameter) override;

 private:
  RadioImageConfig config_;
  std::unique_ptr<ImagePreprocessor> decoder_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_VISION_FRONTEND_IMAGE_PREPROCESSOR_H_
