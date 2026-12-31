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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_VISION_INIT_ORDER_LATCH_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_VISION_INIT_ORDER_LATCH_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "runtime/executor/executor_settings_base.h"

namespace litert::lm {

// Records the first NPU LLM invocation in this process. This is diagnostic,
// not a barrier: callers still need to initialize vision before running text.
void NotifyLlmGraphRun(Backend backend);

// Warns if an NPU vision encoder is created after an NVIDIA NPU LLM invocation
// (i.e. `HasNvidiaLlmModel()` is true), or returns FailedPrecondition when
// LITERT_LM_STRICT_VISION_ORDER=1. Non-NVIDIA NPU backends are unaffected.
absl::Status CheckVisionInitOrder(Backend encoder_backend);

// Notes that this process compiles an LLM for NVIDIA's backend.
void NoteNvidiaLlmModel();

// Whether this process has compiled an LLM for NVIDIA's backend.
bool HasNvidiaLlmModel();

// Clears both latches.
void ResetVisionInitOrderForTest();

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_VISION_INIT_ORDER_LATCH_H_
