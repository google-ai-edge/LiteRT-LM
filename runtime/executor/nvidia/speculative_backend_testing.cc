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

#include "runtime/executor/nvidia/speculative_backend_testing.h"

#include <optional>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/nvidia/prefill_host.h"
#include "runtime/executor/nvidia/prefill_host_executor.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"

namespace litert::lm::nvidia {
namespace {

// The backend that a function below registered an executor for and has not
// unregistered since, if any.
std::optional<Backend>& RegisteredBackend() {
  static absl::NoDestructor<std::optional<Backend>> backend;
  return *backend;
}

// Removes the registration of an earlier call, if it is still there.
void RemoveOwnRegistration() {
  std::optional<Backend>& registered = RegisteredBackend();
  if (!registered.has_value()) {
    return;
  }
  if (const absl::Status status =
          ExecutorBackendRegistry::Instance().Unregister(*registered);
      !status.ok()) {
    ABSL_LOG(WARNING) << "NVIDIA speculative backend: its registration was "
                         "gone already: "
                      << status;
  }
  registered.reset();
}

}  // namespace

void UnregisterSpeculativeBackendForTesting() {
  ExecutorBackendRegistry& registry = ExecutorBackendRegistry::Instance();
  registry.Unregister(Backend::NPU).IgnoreError();
  if (TestsOnCpuFromEnvironment()) {
    registry.Unregister(Backend::CPU).IgnoreError();
  }
}

bool UpdatePrefillHostBackendRegistration(
    const SpeculativeBackendRequest& request) {
  RemoveOwnRegistration();
  if (!OnSpeculativeBackendRoute(request) ||
      !PrefillHostOptions::FromEnvironment().Any()) {
    return false;
  }
  ExecutorBackendRegistry& registry = ExecutorBackendRegistry::Instance();
  if (registry.IsRegistered(request.backend)) {
    ABSL_LOG(WARNING) << "NVIDIA prefill host: another executor is registered "
                         "for the backend; not used.";
    return false;
  }
  const absl::Status status = registry.TryRegister(
      request.backend,
      [](const LlmExecutorSettings& executor_settings,
         ModelResources& model_resources) {
        return CreatePrefillHostExecutor(executor_settings, model_resources);
      },
      SpeculativeBackendTraits());
  if (!status.ok()) {
    ABSL_LOG(WARNING) << "NVIDIA prefill host: not registered: " << status;
    return false;
  }
  RegisteredBackend() = request.backend;
  return true;
}

bool UpdateSpeculativeBackendRegistration(
    const SpeculativeBackendRequest& request, ModelResources* resources,
    std::vector<SpeculativeDrafterKind> kinds) {
  RemoveOwnRegistration();
  const SpeculativeDrafterKind* kind =
      resources == nullptr
          ? nullptr
          : ShouldUseSpeculativeBackend(request, *resources, kinds);
  if (kind == nullptr) {
    return false;
  }
  ExecutorBackendRegistry& registry = ExecutorBackendRegistry::Instance();
  if (registry.IsRegistered(request.backend)) {
    ABSL_LOG(WARNING) << "NVIDIA speculative backend: another executor is "
                         "registered for the backend; not used.";
    return false;
  }
  const absl::Status status = registry.TryRegister(
      request.backend,
      [kinds = std::move(kinds)](const LlmExecutorSettings& executor_settings,
                                 ModelResources& model_resources) {
        return CreateSpeculativeDrafterExecutor(executor_settings,
                                                model_resources, kinds);
      },
      SpeculativeBackendTraits());
  if (!status.ok()) {
    ABSL_LOG(WARNING) << "NVIDIA speculative backend: not registered: "
                      << status;
    return false;
  }
  RegisteredBackend() = request.backend;
  return true;
}

}  // namespace litert::lm::nvidia
