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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_CONTINUOUS_BATCHING_BACKEND_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_CONTINUOUS_BATCHING_BACKEND_H_

#include <functional>
#include <memory>
#include <optional>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/nvidia/slot_pool.h"

namespace litert::lm::nvidia {

// Environment variable that enables continuous batching across independent
// `Engine` instances on NVIDIA's NPU backend.
//
// Values:
// - unset, empty, or "0": disabled (nothing is registered in
//   `ExecutorBackendRegistry`; stock NPU runs and the speculative backend are
//   completely untouched).
// - "1".."8": enabled with that many sequence slots per shared model pool.
// - any other value: registers a creator on `Backend::NPU` that fails engine
//   creation with `InvalidArgumentError` naming `LITERT_NVIDIA_EXECUTOR_SLOTS`.
inline constexpr char kExecutorSlotsEnvVar[] = "LITERT_NVIDIA_EXECUTOR_SLOTS";

// Pure parser for `LITERT_NVIDIA_EXECUTOR_SLOTS`.
// Returns `std::nullopt` when disabled (unset, empty, or "0"), `1..8` when
// enabled, or `InvalidArgumentError` naming `LITERT_NVIDIA_EXECUTOR_SLOTS`.
absl::StatusOr<std::optional<int>> ParseExecutorSlotsEnvValue(
    std::optional<absl::string_view> value);

// Reads and parses `LITERT_NVIDIA_EXECUTOR_SLOTS` from the process environment.
absl::StatusOr<std::optional<int>> GetExecutorSlotsFromEnv();

// Pure creation-time platform/environment request for validating continuous
// batching prerequisites in unit tests without depending on the host OS or GPU.
struct ContinuousBatchingRequest {
  std::optional<absl::string_view> slots_env_value;
  Backend backend = Backend::NPU;
  bool is_windows = false;
  bool has_nvidia_dispatch_library = true;
  bool allow_non_npu_for_testing = false;
};

// Validates `request` and returns the resolved slot count (`std::nullopt` when
// disabled, `1..8` when enabled, or a creation-time error naming
// `LITERT_NVIDIA_EXECUTOR_SLOTS`).
absl::StatusOr<std::optional<int>> ValidateContinuousBatchingRequest(
    const ContinuousBatchingRequest& request);

// Returns the stock NPU/CPU `BackendTraits` so engines and sessions use
// internal executor sampling with CPU default sampler backend and no custom
// backend options.
BackendTraits ContinuousBatchingRouteTraits();

// Creates a `SlotExecutor` handle attached to the process-wide `SlotPool` for
// `executor_settings.GetModelAssets().GetPath()`. Validates platform, NVIDIA
// dispatch library presence (when `require_nvidia_dispatch_library` is true on
// `Backend::NPU`), settings, and model metadata before acquiring a slot.
absl::StatusOr<std::unique_ptr<LlmExecutor>> CreateContinuousBatchingExecutor(
    const LlmExecutorSettings& executor_settings,
    ModelResources& model_resources, int max_slots,
    bool require_nvidia_dispatch_library = true,
    SlotPool::Options pool_options = {});

// Registers the continuous batching backend on `Backend::NPU` if
// `LITERT_NVIDIA_EXECUTOR_SLOTS` is active (1..8) or invalid. When unset,
// empty, or "0", registers nothing and returns false.
bool MaybeRegisterContinuousBatchingBackend();

// Testable registration entry point allowing an explicit env value, target
// backend (e.g. `Backend::CPU` for end-to-end engine tests), dispatch-library
// check toggle, and per-creation `SlotPool::Options` factory.
bool MaybeRegisterContinuousBatchingBackendForTesting(
    std::optional<absl::string_view> slots_env_value,
    Backend backend = Backend::NPU,
    bool require_nvidia_dispatch_library = true,
    std::function<SlotPool::Options()> pool_options_factory = nullptr);

// Unregisters any registration installed by
// `MaybeRegisterContinuousBatchingBackend*`.
void UnregisterContinuousBatchingBackendForTesting();

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_CONTINUOUS_BATCHING_BACKEND_H_
