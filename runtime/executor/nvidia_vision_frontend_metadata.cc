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

#include "runtime/executor/nvidia_vision_frontend_metadata.h"

#include <memory>
#include <utility>
#include <variant>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "runtime/executor/nvidia_pixtral_image_preprocess.h"
#include "runtime/executor/nvidia_radio_image_preprocess.h"
#include "runtime/executor/nvidia_vision_frontend_image_preprocessor.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"

namespace litert::lm {

absl::StatusOr<ImageFrontendConfig> GetImageFrontendConfig(
    const proto::GenericModel& model,
    const proto::VisionFrontendConfig& vision_frontend,
    const ImagePreprocessParameter& params) {
  ImageFrontendConfig frontend;
  if (!model.image_enabled() ||
      (!vision_frontend.has_pixtral() && !vision_frontend.has_radio())) {
    return frontend;
  }
  const auto& norm = params.GetNormalizationConfig();
  if (params.GetPatchifyConfig() || model.image_tensor_height() > 0 ||
      model.image_tensor_width() > 0 ||
      (norm && norm->rescale_factor != 1.0f / 255.0f)) {
    return absl::InvalidArgumentError(
        "Vision frontends require 1/255 rescaling and no fixed resize or "
        "patchify config.");
  }
  auto set_normalization = [&](auto& cfg) {
    if (!norm) return;
    for (int i = 0; i < 3; ++i) {
      cfg.mean[i] = norm->mean[i];
      cfg.std[i] = norm->std[i];
    }
  };
  if (vision_frontend.has_pixtral()) {
    const auto& p = vision_frontend.pixtral();
    auto& cfg = frontend.emplace<PixtralImageConfig>();
    if (p.has_longest_edge()) cfg.longest_edge = p.longest_edge();
    if (p.has_patch_size()) cfg.patch_size = p.patch_size();
    if (p.has_spatial_merge_size()) {
      cfg.spatial_merge_size = p.spatial_merge_size();
    }
    if (p.has_image_token_id()) cfg.image_token_id = p.image_token_id();
    if (p.has_image_break_token_id()) {
      cfg.image_break_token_id = p.image_break_token_id();
    }
    if (p.has_image_end_token_id()) {
      cfg.image_end_token_id = p.image_end_token_id();
    }
    if (p.pad_to_bucket()) cfg.bucket_policy = PixtralBucketPolicy::kPad;
    for (const auto& b : p.buckets()) {
      cfg.buckets.push_back({.height = b.height(), .width = b.width()});
    }
    set_normalization(cfg);
  } else {
    const auto& r = vision_frontend.radio();
    auto& cfg = frontend.emplace<RadioImageConfig>();
    if (r.has_tile_size()) cfg.tile_size = r.tile_size();
    if (r.has_patch_size()) cfg.patch_size = r.patch_size();
    if (r.has_downsample_ratio()) cfg.downsample_ratio = r.downsample_ratio();
    if (r.has_min_tiles()) cfg.min_tiles = r.min_tiles();
    if (r.has_max_tiles()) cfg.max_tiles = r.max_tiles();
    if (r.has_use_thumbnail()) cfg.use_thumbnail = r.use_thumbnail();
    if (r.has_start_token_id()) cfg.start_token_id = r.start_token_id();
    if (r.has_context_token_id()) cfg.context_token_id = r.context_token_id();
    if (r.has_end_token_id()) cfg.end_token_id = r.end_token_id();
    set_normalization(cfg);
  }
  return frontend;
}

absl::StatusOr<ImageFrontendFactory> CreateImageFrontendFactory(
    const proto::GenericModel& model,
    const proto::VisionFrontendConfig& vision_frontend,
    const ImagePreprocessParameter& params) {
  ABSL_ASSIGN_OR_RETURN(
      ImageFrontendConfig frontend,
      GetImageFrontendConfig(model, vision_frontend, params));
  if (auto* pixtral = std::get_if<PixtralImageConfig>(&frontend)) {
    return ImageFrontendFactory([config = std::move(*pixtral)](
                                    std::unique_ptr<ImagePreprocessor> decoder)
                                    -> std::unique_ptr<ImagePreprocessor> {
      return std::make_unique<PixtralImagePreprocessor>(config,
                                                        std::move(decoder));
    });
  }
  if (auto* radio = std::get_if<RadioImageConfig>(&frontend)) {
    return ImageFrontendFactory(
        [config = std::move(*radio)](std::unique_ptr<ImagePreprocessor> decoder)
            -> std::unique_ptr<ImagePreprocessor> {
          return std::make_unique<RadioImagePreprocessor>(config,
                                                          std::move(decoder));
        });
  }
  return ImageFrontendFactory();
}

}  // namespace litert::lm
