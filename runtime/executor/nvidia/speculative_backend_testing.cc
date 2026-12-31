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

#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/nvidia/speculative_backend.h"

namespace litert::lm::nvidia {

void UnregisterSpeculativeBackendForTesting() {
  ExecutorBackendRegistry& registry = ExecutorBackendRegistry::Instance();
  registry.Unregister(Backend::NPU).IgnoreError();
  if (TestsOnCpuFromEnvironment()) {
    registry.Unregister(Backend::CPU).IgnoreError();
  }
}

}  // namespace litert::lm::nvidia
