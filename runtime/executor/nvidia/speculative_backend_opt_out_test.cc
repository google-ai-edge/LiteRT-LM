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

// A binary that links :speculative_backend_registration and is loaded with
// LITERT_NVIDIA_SPECULATIVE_BACKEND=0: nothing of the package is registered,
// and the engine takes its own stock path for every backend.

#include <cstdlib>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/nvidia/speculative_backend.h"

namespace litert::lm::nvidia {
namespace {

TEST(SpeculativeBackendOptOutTest, RegistersNothingWhenTheVariableIsZero) {
  ASSERT_STREQ(std::getenv("LITERT_NVIDIA_SPECULATIVE_BACKEND"), "0");
  const ExecutorBackendRegistry& registry = ExecutorBackendRegistry::Instance();

  // What the binary did when it was loaded.
  EXPECT_FALSE(registry.IsRegistered(Backend::NPU));
  EXPECT_FALSE(registry.GetTraits(Backend::NPU).has_value());
  EXPECT_FALSE(registry.IsRegistered(Backend::CPU));
  EXPECT_FALSE(registry.IsRegistered(Backend::GPU));

  // And a later call does the same.
  EXPECT_FALSE(RegisterSpeculativeBackend());
  EXPECT_FALSE(registry.IsRegistered(Backend::NPU));
  EXPECT_FALSE(registry.GetTraits(Backend::NPU).has_value());
}

}  // namespace
}  // namespace litert::lm::nvidia
