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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_ANY2ANY_QWEN_OMNI_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_ANY2ANY_QWEN_OMNI_H_

#include <string>

#include "absl/flags/declare.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "omni/any2any/qwen_omni/qwen_omni_model_config.h"
#include "omni/omni_engine.h"
#include "runtime/proto/any2any_metadata.pb.h"

ABSL_DECLARE_FLAG(std::string, qwen_omni_llm_gpu_precision);
ABSL_DECLARE_FLAG(std::string, qwen_omni_vision_gpu_precision);
ABSL_DECLARE_FLAG(std::string, qwen_omni_audio_gpu_precision);
ABSL_DECLARE_FLAG(std::string, qwen_omni_tts_gpu_precision);
ABSL_DECLARE_FLAG(std::string, qwen_omni_vocoder_gpu_precision);

namespace litert::omni::any2any {

// Resolves `QwenOmniModelConfig` with precedence:
// per-component CLI flag > `EffectiveGpuPrecision(settings)` > embedded
// `metadata` > model default. Rejects explicit `fp16_32` for `llm_backbone`
// and logs a warning + falls back to `fp16` when inherited from `settings`.
absl::StatusOr<QwenOmniModelConfig> ResolveQwenOmniConfigForTesting(
    const lm::proto::Any2AnyMetadata& metadata,
    const OmniEngine::Settings& settings);

}  // namespace litert::omni::any2any

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_ANY2ANY_QWEN_OMNI_H_
