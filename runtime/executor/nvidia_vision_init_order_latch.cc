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

#include "runtime/executor/nvidia_vision_init_order_latch.h"

#include <atomic>
#include <cstdlib>
#include <cstring>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "runtime/executor/executor_settings_base.h"

namespace litert::lm {
namespace {

// The latch publishes no other data. Avoid writing it on every decode step.
std::atomic<bool> npu_llm_started{false};

// Whether an LLM was compiled for NVIDIA's backend. Never cleared outside
// tests.
std::atomic<bool> nvidia_llm_model{false};

}  // namespace

void NotifyLlmGraphRun(Backend backend) {
  if (backend == Backend::NPU &&
      !npu_llm_started.load(std::memory_order_relaxed)) {
    npu_llm_started.store(true, std::memory_order_relaxed);
  }
}

absl::Status CheckVisionInitOrder(Backend encoder_backend) {
  if (encoder_backend != Backend::NPU ||
      !npu_llm_started.load(std::memory_order_relaxed)) {
    return absl::OkStatus();
  }
  constexpr char kMessage[] =
      "An NPU LLM graph has already run in this process. Initialize NPU vision "
      "before the first LLM invocation so its cache leaves room for vision.";
  const char* strict = std::getenv("LITERT_LM_STRICT_VISION_ORDER");
  if (strict != nullptr && std::strcmp(strict, "1") == 0) {
    return absl::FailedPreconditionError(kMessage);
  }
  ABSL_LOG(WARNING) << kMessage;
  return absl::OkStatus();
}

void NoteNvidiaLlmModel() {
  nvidia_llm_model.store(true, std::memory_order_relaxed);
}

bool HasNvidiaLlmModel() {
  return nvidia_llm_model.load(std::memory_order_relaxed);
}

void ResetVisionInitOrderForTest() {
  npu_llm_started.store(false, std::memory_order_relaxed);
  nvidia_llm_model.store(false, std::memory_order_relaxed);
}

}  // namespace litert::lm
