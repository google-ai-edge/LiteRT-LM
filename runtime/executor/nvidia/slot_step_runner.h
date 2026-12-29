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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SLOT_STEP_RUNNER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SLOT_STEP_RUNNER_H_

#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::lm::nvidia {

// Runs one decode step across a batch of bound sequence slots.
//
// Implementations bind each slot's decode buffers via `BindSlot` and execute a
// launch over an ascending set of distinct bound slots in `Step`.
class SlotStepRunner {
 public:
  virtual ~SlotStepRunner() = default;

  // Binds `slot` (non-negative). `run_decode` runs the decode signature once
  // synchronously with the slot's buffers (the stock `RunSignature`).
  //
  // On NVIDIA, `BindSlot` invokes `run_decode` once while the dispatch bind
  // hook is armed so the dispatch records the slot's buffer addresses without
  // executing the decode graph. On the host runner, `BindSlot` keeps
  // `run_decode` and invokes it on every `Step`.
  virtual absl::Status BindSlot(
      int slot, absl::AnyInvocable<absl::Status()> run_decode) = 0;

  // Prepares the runner for launches of up to `max_active` slots (for example,
  // loading the `.slots2..max_active` engines on NVIDIA). Called after slot 0
  // has been bound.
  virtual absl::Status Prepare(int max_active) = 0;

  // Runs one decode step for every slot of `slots` (non-empty, ascending,
  // distinct, bound). Every slot's outputs are complete on return.
  virtual absl::Status Step(absl::Span<const int> slots) = 0;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SLOT_STEP_RUNNER_H_
