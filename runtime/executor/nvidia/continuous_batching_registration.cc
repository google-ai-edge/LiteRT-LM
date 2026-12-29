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

#include "runtime/executor/nvidia/continuous_batching_backend.h"

namespace litert::lm::nvidia {
namespace {

// Registers the continuous batching backend on `Backend::NPU` at binary /
// shared-library load time ONLY when `LITERT_NVIDIA_EXECUTOR_SLOTS` is set to
// a non-zero value. When unset or "0", registers nothing so stock runs and the
// NVIDIA speculative backend are completely untouched.
const bool kContinuousBatchingBackendRegistered =
    MaybeRegisterContinuousBatchingBackend();

}  // namespace
}  // namespace litert::lm::nvidia
