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

// For tests of the registration of speculative_backend.h.
namespace litert::lm::nvidia {

// Removes what `RegisterSpeculativeBackend()` registers: the executor that is
// registered for `Backend::NPU`, and with LITERT_NVIDIA_MTP_TEST_BACKEND=cpu
// the one for the CPU, so that the engine takes its own stock path. A test in
// a binary that links `:speculative_backend_registration` calls
// `RegisterSpeculativeBackend()` again afterwards.
void UnregisterSpeculativeBackendForTesting();

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_BACKEND_TESTING_H_
