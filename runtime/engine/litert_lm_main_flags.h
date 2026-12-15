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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_LITERT_LM_MAIN_FLAGS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_LITERT_LM_MAIN_FLAGS_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "runtime/engine/engine_settings.h"

namespace litert::lm {

// Parses speculative decoding and adaptive MTP gating flags from
// `shared_flags` and applies them to `engine_settings`. Returns an error
// without mutating `engine_settings` if parsing fails.
absl::Status ApplySpeculativeDecodingAndMtpGatingFlags(
    EngineSettings& engine_settings);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_LITERT_LM_MAIN_FLAGS_H_
