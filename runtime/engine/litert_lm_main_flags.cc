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

#include "runtime/engine/litert_lm_main_flags.h"

#include <optional>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/shared_flags.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/mtp_gating_policy.h"
#include "runtime/executor/speculative_decoding_mode.h"

namespace litert::lm {

absl::Status ApplySpeculativeDecodingAndMtpGatingFlags(
    EngineSettings& engine_settings) {
  ABSL_ASSIGN_OR_RETURN(const SpeculativeDecodingConfig speculative_config,
                        ParseSpeculativeDecodingFlags());
  ABSL_ASSIGN_OR_RETURN(const std::optional<MtpGatingConfig> mtp_gating_config,
                        ParseMtpGatingFlags());
  engine_settings.SetSpeculativeDecodingConfig(speculative_config);
  if (mtp_gating_config.has_value()) {
    auto& executor_settings = engine_settings.GetMutableMainExecutorSettings();
    AdvancedSettings advanced =
        executor_settings.GetAdvancedSettings().value_or(AdvancedSettings{});
    advanced.mtp_gating_config = *mtp_gating_config;
    executor_settings.SetAdvancedSettings(advanced);
  }
  return absl::OkStatus();
}

}  // namespace litert::lm
