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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_SPEECH2TEXT_MOONSHINE_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_SPEECH2TEXT_MOONSHINE_H_

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_options.h"  // from @litert
#include "omni/omni_engine.h"
#include "runtime/proto/speech2text_metadata.pb.h"

namespace litert::omni::asr {

// Configures GPU compilation precision for Moonshine with precedence:
// `flag_gpu_precision` > `EffectiveGpuPrecision(settings)` >
// `metadata.asr_model_type.moonshine.gpu_precision` > `kFp16WithFp32Accum`
// default.
absl::Status ConfigureMoonshineGpuOptionsForTesting(
    const OmniEngine::Settings& settings, ::litert::Options& options,
    const lm::proto::Speech2TextMetadata* absl_nullable metadata = nullptr,
    absl::string_view flag_gpu_precision = "");

}  // namespace litert::omni::asr

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_SPEECH2TEXT_MOONSHINE_H_
