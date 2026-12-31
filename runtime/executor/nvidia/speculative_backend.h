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
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/nvidia/prefill_host.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/speculative_decoding_mode.h"

// Speculative decoding on NVIDIA's backend for models whose drafter the stock
// executor does not run, and the prefill options of that backend.
//
// NVIDIA's backend is LiteRT's generic NPU route (`Backend::NPU` with NVIDIA's
// dispatch library). The stock executor of that route decodes speculatively
// with one kind of drafter model, and fails to load a model with a drafter of
// another kind when speculative decoding is asked for.
//
// A binary or a shared library that links `:speculative_backend_registration`
// registers the creator of this package for `Backend::NPU` when it is loaded:
// `RegisterSpeculativeBackend()`. The engine has no executor of its own for a
// backend that a creator is registered for, so the creator creates the
// executor of every engine on that backend, and decides for each engine, from
// the settings of its executor and the resources of its model alone, which
// one: `CreateSpeculativeBackendExecutor()`. A run that is not this package's
// (another vendor's NPU route, say) gets the stock executor, created as the
// engine creates it. Nothing is kept from one engine to the next, so engines
// of different models can be created at the same time on different threads.
//
// What turns this package off, or parts of it:
//
//   --//build_config:enable_nvidia_speculative_backend=false
//     At build time: the package is not linked.
//   LITERT_NVIDIA_SPECULATIVE_BACKEND=0
//     Read once, when the binary or shared library is loaded: nothing is
//     registered, and the engine takes its own stock path for every backend.
//     The only switch that takes the whole package out of a run. Off only if
//     the value is exactly 0.
//   The speculative decoding mode of the engine settings
//     Per engine: without it, or with it off, no drafter is run.
//   LITERT_NVIDIA_FAST_EMBEDDINGS=0
//     Per engine: the embeddings come from the stock lookups (see
//     prefill_host.h, which also has LITERT_NVIDIA_PREFILL_DIGEST and
//     LITERT_NVIDIA_FAST_PREFILL_MASK, both off unless set).
//   LITERT_NVIDIA_EXECUTOR_SLOTS
//     Read once, when the binary or shared library is loaded, on Linux: a
//     value that asks for continuous batching leaves `Backend::NPU` to the
//     executor of continuous batching, and nothing is registered here.
//   LITERT_NVIDIA_MTP_TEST_BACKEND=cpu
//     Read once. For tests only: the CPU backend is taken in place of the NPU
//     route (`test_on_cpu`), and the creator is registered for it too.
//
// The environment is read when the binary or shared library is loaded and
// when an engine is created. Changing it while an engine is being created is
// not supported, and a process on Windows must set the variables before it
// loads the library.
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

// As above, with `host_options` in place of the prefill host options of the
// environment (see prefill_host.h).
absl::StatusOr<std::unique_ptr<LlmExecutor>> CreateSpeculativeDrafterExecutor(
    const LlmExecutorSettings& executor_settings, ModelResources& resources,
    absl::Span<const SpeculativeDrafterKind> kinds,
    const PrefillHostOptions& host_options);

// The executor of this package that runs an engine.
enum class SpeculativeBackendChoice {
  // Not a run of this package: the stock executor, unchanged.
  kStockExecutor,
  // The stock executor with a `PrefillHost` (prefill_host_executor.h).
  kPrefillHostExecutor,
  // The executor of a drafter kind (speculative_drafter_executor.h).
  kSpeculativeDrafterExecutor,
};

// Whether LITERT_NVIDIA_MTP_TEST_BACKEND asks for the CPU in place of the NPU
// route. Read once. For tests only.
bool TestsOnCpuFromEnvironment();

// The traits that the creator is registered with: those of the stock NPU and
// CPU routes, so that the engine and its sessions are configured as without
// the registration. The executor samples itself, on the CPU by default, and
// takes none of the common options of custom backends.
BackendTraits SpeculativeBackendTraits();

// Whether `request` is on the route of this package: the NPU route with
// NVIDIA's dispatch library, or the CPU with `test_on_cpu`.
bool OnSpeculativeBackendRoute(const SpeculativeBackendRequest& request);

// What a run asks for, from the settings of its executor: the backend, the
// effective speculative decoding mode, and for the NPU route whether the
// directory that LiteRT loads its dispatch library from (the one that the
// settings name, else the directory of the model file) holds NVIDIA's. Looks
// at no more than the names of two files, and never at the model.
SpeculativeBackendRequest SpeculativeBackendRequestOf(
    const LlmExecutorSettings& settings, bool test_on_cpu);

// Which executor runs the model of `resources` for `request` with the prefill
// host options `host_options`. In this order:
//   - a run that is not on the route of this package: the stock executor;
//   - speculative decoding is asked for and the model has a drafter model
//     that one of `kinds` matches: the executor of the first such kind;
//   - `host_options` ask for anything: the prefill host executor;
//   - otherwise the stock executor.
// Looks at `resources` only for a run on the route that asks for speculative
// decoding.
SpeculativeBackendChoice ChooseSpeculativeBackendExecutor(
    const SpeculativeBackendRequest& request,
    const PrefillHostOptions& host_options, ModelResources& resources,
    absl::Span<const SpeculativeDrafterKind> kinds);

// The creator that `RegisterSpeculativeBackend()` registers: decides for the
// engine that is being created (see `ChooseSpeculativeBackendExecutor()`),
// with the built-in drafter kinds and what the environment asks for, and
// creates its executor. The stock executor is created as the engine creates
// it for a backend that no executor is registered for, in a LiteRT
// environment of its own, behind a `PrefillHostExecutor` that only forwards,
// and logs nothing of this package.
//
// Uses nothing but its arguments and the environment: thread-safe, and
// engines created at the same time share nothing. `resources` must outlive
// the executor.
absl::StatusOr<std::unique_ptr<LlmExecutor>> CreateSpeculativeBackendExecutor(
    const LlmExecutorSettings& settings, ModelResources& resources);

// As above, with what the creator reads from the process given: `kinds` in
// place of the built-in drafter kinds, `test_on_cpu` in place of
// LITERT_NVIDIA_MTP_TEST_BACKEND, and `host_options` in place of the prefill
// host options of the environment. For tests.
absl::StatusOr<std::unique_ptr<LlmExecutor>> CreateSpeculativeBackendExecutor(
    const LlmExecutorSettings& settings, ModelResources& resources,
    absl::Span<const SpeculativeDrafterKind> kinds, bool test_on_cpu,
    const PrefillHostOptions& host_options);

// Whether `value`, the value of LITERT_NVIDIA_EXECUTOR_SLOTS (null if it is
// not set), asks for continuous batching: it has a character other than '0'.
// These are the values for which the executor of continuous batching
// registers itself for `Backend::NPU` (a number of slots, or an invalid value
// whose error it reports at the creation of an engine). Unset, empty and
// zeros do not.
bool ExecutorSlotsAskForContinuousBatching(const char* value);

// Registers the creator for `Backend::NPU` (and for the CPU, with
// LITERT_NVIDIA_MTP_TEST_BACKEND=cpu), unless
//   - LITERT_NVIDIA_SPECULATIVE_BACKEND is 0, or
//   - on Linux, LITERT_NVIDIA_EXECUTOR_SLOTS asks for continuous batching,
// which both leave the registry alone. Never replaces the executor that is
// registered for a backend: that backend is left to it, with a warning.
// Returns whether this call registered the creator for `Backend::NPU`.
//
// `:speculative_backend_registration` calls it once, when the binary or the
// shared library is loaded, so it does no more than read the environment and
// add to the registry: no file is looked at, no library loaded, and nothing
// is logged unless a backend is taken. Tests that removed the registration
// (speculative_backend_testing.h) call it again.
bool RegisterSpeculativeBackend();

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
