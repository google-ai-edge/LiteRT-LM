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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_HOST_SLOT_STEP_RUNNER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_HOST_SLOT_STEP_RUNNER_H_

#include <memory>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/executor/nvidia/slot_step_runner.h"

namespace litert::lm::nvidia {

// `SlotStepRunner` that keeps each slot's `run_decode` callback and invokes
// them sequentially in `Step`. Works on any backend (used by CPU tests).
class HostSlotStepRunner : public SlotStepRunner {
 public:
  // `model_mu`, if non-null, is locked around each `run_decode` call so CPU
  // tests sharing a single non-thread-safe TFLite `CompiledModel` do not race
  // between decode steps and concurrent prefills on other threads.
  explicit HostSlotStepRunner(absl::Mutex* absl_nullable model_mu = nullptr);

  absl::Status BindSlot(int slot,
                        absl::AnyInvocable<absl::Status()> run_decode) override;
  absl::Status Prepare(int max_active) override;
  absl::Status Step(absl::Span<const int> slots) override;

 private:
  absl::Mutex* absl_nullable model_mu_;
  absl::Mutex runners_mu_;
  absl::flat_hash_map<int, std::shared_ptr<absl::AnyInvocable<absl::Status()>>>
      slot_runners_ ABSL_GUARDED_BY(runners_mu_);
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_HOST_SLOT_STEP_RUNNER_H_
