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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_BONSAI_FLUX2_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_BONSAI_FLUX2_H_

#include <string>

#include "absl/flags/declare.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "omni/omni_engine.h"
#include "omni/text2image/flux2/flux2_model_config.h"
#include "runtime/proto/text2image_metadata.pb.h"

ABSL_DECLARE_FLAG(std::string, bonsai_flux2_textenc_gpu_precision);
ABSL_DECLARE_FLAG(std::string, bonsai_flux2_dit_gpu_precision);
ABSL_DECLARE_FLAG(std::string, bonsai_flux2_vae_gpu_precision);

namespace litert::omni::text2image {

// Resolves `Flux2ModelConfig` for Bonsai-FLUX.2 with precedence:
// per-stage CLI flag > `EffectiveGpuPrecision(settings)` > merged `metadata` >
// model default (textenc=fp16, vae=fp16, dit=fp32).
absl::StatusOr<Flux2ModelConfig> ResolveBonsaiFlux2ConfigForTesting(
    const lm::proto::Text2ImageMetadata& metadata,
    const OmniEngine::Settings& settings);

}  // namespace litert::omni::text2image

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_BONSAI_FLUX2_H_
