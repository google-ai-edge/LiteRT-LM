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

#include "runtime/executor/nvidia/host_slot_step_runner.h"

#include <memory>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::lm::nvidia {

HostSlotStepRunner::HostSlotStepRunner(absl::Mutex* absl_nullable model_mu)
    : model_mu_(model_mu) {}

absl::Status HostSlotStepRunner::BindSlot(
    int slot, absl::AnyInvocable<absl::Status()> run_decode) {
  if (slot < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("HostSlotStepRunner: invalid slot id ", slot));
  }
  if (run_decode == nullptr) {
    return absl::InvalidArgumentError(
        "HostSlotStepRunner: run_decode callback must not be null.");
  }
  absl::MutexLock lock(&runners_mu_);
  slot_runners_.insert_or_assign(
      slot, std::make_shared<absl::AnyInvocable<absl::Status()>>(
                std::move(run_decode)));
  return absl::OkStatus();
}

absl::Status HostSlotStepRunner::Prepare(int max_active) {
  if (max_active < 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("HostSlotStepRunner: invalid max_active ", max_active));
  }
  return absl::OkStatus();
}

absl::Status HostSlotStepRunner::Step(absl::Span<const int> slots) {
  if (slots.empty()) {
    return absl::InvalidArgumentError(
        "HostSlotStepRunner: Step requires at least one slot.");
  }
  std::vector<std::shared_ptr<absl::AnyInvocable<absl::Status()>>> to_run;
  to_run.reserve(slots.size());
  {
    absl::MutexLock lock(&runners_mu_);
    int prev = -1;
    for (int slot : slots) {
      if (slot <= prev) {
        return absl::InvalidArgumentError(
            "HostSlotStepRunner: slots must be non-negative and strictly "
            "ascending.");
      }
      prev = slot;
      auto it = slot_runners_.find(slot);
      if (it == slot_runners_.end() || it->second == nullptr) {
        return absl::FailedPreconditionError(
            absl::StrCat("HostSlotStepRunner: slot ", slot, " is not bound."));
      }
      to_run.push_back(it->second);
    }
  }
  for (const auto& run_decode : to_run) {
    if (model_mu_ != nullptr) {
      absl::MutexLock lock(model_mu_);
      ABSL_RETURN_IF_ERROR((*run_decode)());
    } else {
      ABSL_RETURN_IF_ERROR((*run_decode)());
    }
  }
  return absl::OkStatus();
}

}  // namespace litert::lm::nvidia
