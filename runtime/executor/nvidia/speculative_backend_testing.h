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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_BACKEND_TESTING_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_BACKEND_TESTING_H_

#include <vector>

#include "runtime/components/model_resources.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"

// For tests of speculative_backend.h: the registration of a binary, and
// registrations of single executors of the package for one model, which the
// creator of the package decides on per engine.
namespace litert::lm::nvidia {

// Removes what `RegisterSpeculativeBackend()` registers: the executor that is
// registered for `Backend::NPU`, and with LITERT_NVIDIA_MTP_TEST_BACKEND=cpu
// the one for the CPU, so that the engine takes its own stock path. A test in
// a binary that links `:speculative_backend_registration` calls
// `RegisterSpeculativeBackend()` again afterwards.
void UnregisterSpeculativeBackendForTesting();

// Registers the executor of a drafter kind for one model: removes the
// registration of an earlier call of the functions below, and registers the
// executor for the backend of `request` if `ShouldUseSpeculativeBackend()`
// gives a kind for the model of `resources` (null for a model that is not a
// bundle of LiteRT models) and no other executor is registered for that
// backend. Returns whether the executor is registered now.
//
// For tests in binaries without `:speculative_backend_registration`. Not
// thread-safe: the registration is kept in a variable of the process.
bool UpdateSpeculativeBackendRegistration(
    const SpeculativeBackendRequest& request, ModelResources* resources,
    std::vector<SpeculativeDrafterKind> kinds);

// For a run whose environment asks for prefill host options (see
// prefill_host.h) and that the executor of a drafter does not take: removes
// the registration of an earlier call of these functions, and registers the
// prefill host executor (prefill_host_executor.h) for the backend of
// `request`, if that is on the route of the package
// (`OnSpeculativeBackendRoute()`), the environment asks for such an option,
// and no other executor is registered for the backend. Returns whether the
// executor is registered now.
bool UpdatePrefillHostBackendRegistration(
    const SpeculativeBackendRequest& request);

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_BACKEND_TESTING_H_
