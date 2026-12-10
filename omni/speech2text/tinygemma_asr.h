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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_SPEECH2TEXT_TINYGEMMA_ASR_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_SPEECH2TEXT_TINYGEMMA_ASR_H_

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "omni/omni_engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/speech2text_metadata.pb.h"

namespace litert::omni::asr {

// Builds `lm::EngineSettings` for TinyGemma-ASR. When running on GPU, keeps the
// USM Conformer audio encoder on CPU (its rank 5-6 ops are unsupported on
// WebGPU) and enables FP32 GPU precision for the LLM by default, with GPU
// precision overrides resolved in precedence order: CLI flags >
// `EffectiveGpuPrecision(settings)` > metadata proto > model defaults.
absl::StatusOr<lm::EngineSettings> BuildTinyGemmaAsrLmEngineSettingsForTesting(
    lm::ModelAssets model_assets, const OmniEngine::Settings& settings,
    const lm::proto::Speech2TextMetadata* absl_nullable metadata = nullptr,
    absl::string_view flag_gpu_precision = "",
    absl::string_view flag_audio_backend = "");

}  // namespace litert::omni::asr

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_SPEECH2TEXT_TINYGEMMA_ASR_H_
