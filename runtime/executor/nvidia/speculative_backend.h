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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_BACKEND_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_BACKEND_H_

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/speculative_decoding_mode.h"

// Speculative decoding on NVIDIA's backend for models whose drafter the stock
// executor does not run.
//
// NVIDIA's backend is LiteRT's generic NPU route (`Backend::NPU` with NVIDIA's
// dispatch library). The stock executor of that route decodes speculatively
// with one kind of drafter model, and fails to load a model with a drafter of
// another kind when speculative decoding is asked for. For such a model, and
// only for it, a command line tool registers the executor of this package for
// the backend before it creates the engine:
// `MaybeRegisterSpeculativeBackend()`. Every other run never sees this package.
namespace litert::lm::nvidia {

// The drafter kinds that the backend runs.
std::vector<SpeculativeDrafterKind> BuiltinSpeculativeDrafterKinds();

// What a run asks for, apart from its model.
struct SpeculativeBackendRequest {
  // The backend of the main executor.
  Backend backend = Backend::UNSPECIFIED;

  // The speculative decoding mode, and the deprecated switch that turns
  // speculative decoding on when no mode is set.
  std::optional<SpeculativeDecodingMode> mode;
  bool deprecated_enable = false;

  // Whether the directory that LiteRT loads its dispatch library from holds
  // NVIDIA's.
  bool has_nvidia_dispatch_library = false;

  // For tests on machines without the device: takes `Backend::CPU` for the
  // backend, and does not ask for NVIDIA's dispatch library.
  bool test_on_cpu = false;
};

// Returns the kind among `kinds` to run the model of `resources` with for
// `request`, or null if the stock executor is to run it: unless
//   - the backend is the NPU route with NVIDIA's dispatch library (or the CPU
//     with `test_on_cpu`),
//   - speculative decoding is asked for, and
//   - the model has a drafter model that one of `kinds` matches.
// The first matching kind wins.
const SpeculativeDrafterKind* ShouldUseSpeculativeBackend(
    const SpeculativeBackendRequest& request, ModelResources& resources,
    absl::Span<const SpeculativeDrafterKind> kinds);

// Creates the executor of the backend for the model of `resources`: the stock
// compiled model executor for `executor_settings` with speculative decoding
// off, in a LiteRT environment of its own, and around it the executor of the
// drafter of the first of `kinds` that matches the model. Any backend that the
// stock executor runs can be asked for, which is how tests run it on the CPU.
// `resources` must outlive the executor.
absl::StatusOr<std::unique_ptr<LlmExecutor>> CreateSpeculativeDrafterExecutor(
    const LlmExecutorSettings& executor_settings, ModelResources& resources,
    absl::Span<const SpeculativeDrafterKind> kinds);

// Registers the backend's executor with `ExecutorBackendRegistry`, for the
// backend named `backend`, if the run asks for speculative decoding of a model
// that only it runs (see `ShouldUseSpeculativeBackend()`), so that the engine
// created next uses it. Otherwise does nothing, except to remove a
// registration that an earlier call made. Never fails a run: a model that
// cannot be inspected, or a backend that another executor is registered for,
// leaves the run to the stock executor.
//
// A run on the backend whose environment asks for prefill host options (see
// prefill_host.h) gets them from that executor, or from the prefill host
// executor, which is registered for it if the run has no such drafter (see
// `UpdatePrefillHostBackendRegistration()`).
//
// The arguments are those of the command line: the backend name, the path of
// the model file, the directory of LiteRT's dispatch library (empty for the
// model's directory), the speculative decoding mode and the deprecated switch
// for it.
//
// With the environment variable LITERT_NVIDIA_MTP_TEST_BACKEND=cpu, the CPU
// backend is taken in place of the NPU route (`test_on_cpu`). For tests only.
//
// Not thread-safe with respect to the creation of engines.
void MaybeRegisterSpeculativeBackend(
    absl::string_view backend, const std::string& model_path,
    const std::string& dispatch_lib_dir,
    std::optional<SpeculativeDecodingMode> mode, bool deprecated_enable);

// As above, with `kinds` in place of the built-in drafter kinds and
// `test_on_cpu` in place of the environment variable. For tests.
void MaybeRegisterSpeculativeBackendWithKinds(
    absl::string_view backend, const std::string& model_path,
    const std::string& dispatch_lib_dir,
    std::optional<SpeculativeDecodingMode> mode, bool deprecated_enable,
    std::vector<SpeculativeDrafterKind> kinds, bool test_on_cpu);

// The part of the above that follows the opening of the model: removes the
// registration of an earlier call, and registers the executor for the backend
// of `request` if `ShouldUseSpeculativeBackend()` gives a kind for the model
// of `resources` (null for a model that is not a bundle of LiteRT models) and
// no other executor is registered for that backend. Returns whether the
// executor is registered now. For tests.
bool UpdateSpeculativeBackendRegistration(
    const SpeculativeBackendRequest& request, ModelResources* resources,
    std::vector<SpeculativeDrafterKind> kinds);

// For a run whose environment asks for prefill host options (see
// prefill_host.h) and that the executor of a drafter does not take: removes
// the registration of an earlier call, and registers the prefill host
// executor (prefill_host_executor.h) for the backend of `request`, if that is
// the NPU route with NVIDIA's dispatch library (or the CPU with
// `test_on_cpu`), the environment asks for such an option, and no other
// executor is registered for the backend. Returns whether the executor is
// registered now. `MaybeRegisterSpeculativeBackend()` calls it; for tests.
bool UpdatePrefillHostBackendRegistration(
    const SpeculativeBackendRequest& request);

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_BACKEND_H_
