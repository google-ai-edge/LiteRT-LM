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

#include "runtime/executor/nvidia/speculative_backend.h"

namespace litert::lm::nvidia {
namespace {

// Registers the creator of this package for `Backend::NPU` when the binary or
// the shared library that links this file is loaded, unless the environment
// turns the package off (see `RegisterSpeculativeBackend()`).
//
// This file holds nothing else, and is the only source of a library that is
// always linked: nothing refers to it, so in any other library a linker that
// keeps only what is referred to would drop it, and the registration with it.
const bool kSpeculativeBackendRegistered = RegisterSpeculativeBackend();

}  // namespace
}  // namespace litert::lm::nvidia
