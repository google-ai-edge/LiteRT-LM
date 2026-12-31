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
// LITERT_NVIDIA_EXECUTOR_SLOTS=4: on Linux, :speculative_backend links
// :continuous_batching_registration, so the NPU route belongs to continuous
// batching whichever initializer runs first, and RegisterSpeculativeBackend()
// stays out even if continuous batching is unregistered. On Windows, where
// continuous batching is not linked, the variable has no effect on this
// package.

#include <cstdlib>

#include <gtest/gtest.h>
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#if defined(__linux__) && !defined(__ANDROID__)
#include "runtime/executor/nvidia/continuous_batching_backend.h"
#endif  // defined(__linux__) && !defined(__ANDROID__)

namespace litert::lm::nvidia {
namespace {

TEST(SpeculativeBackendSlotsTest,
     LeavesTheNpuRouteToContinuousBatchingOnLinux) {
  ASSERT_STREQ(std::getenv("LITERT_NVIDIA_EXECUTOR_SLOTS"), "4");
  ASSERT_TRUE(ExecutorSlotsAskForContinuousBatching(
      std::getenv("LITERT_NVIDIA_EXECUTOR_SLOTS")));
  const ExecutorBackendRegistry& registry = ExecutorBackendRegistry::Instance();

#if defined(__linux__) && !defined(__ANDROID__)
  // At binary load, :continuous_batching_registration (linked by
  // :speculative_backend on Linux) claims Backend::NPU and
  // :speculative_backend_registration stays out. Unregistering continuous
  // batching clears Backend::NPU only if continuous batching was the owner.
  EXPECT_TRUE(registry.IsRegistered(Backend::NPU));
  EXPECT_TRUE(registry.GetTraits(Backend::NPU).has_value());
  EXPECT_FALSE(RegisterSpeculativeBackend());
  UnregisterContinuousBatchingBackendForTesting();
  EXPECT_FALSE(registry.IsRegistered(Backend::NPU));
  EXPECT_FALSE(registry.GetTraits(Backend::NPU).has_value());
  // Even with Backend::NPU free, RegisterSpeculativeBackend() still leaves it
  // unclaimed while LITERT_NVIDIA_EXECUTOR_SLOTS asks for continuous batching.
  EXPECT_FALSE(RegisterSpeculativeBackend());
  EXPECT_FALSE(registry.IsRegistered(Backend::NPU));
  EXPECT_FALSE(registry.GetTraits(Backend::NPU).has_value());
  EXPECT_TRUE(MaybeRegisterContinuousBatchingBackend());
  EXPECT_TRUE(registry.IsRegistered(Backend::NPU));
#else
  EXPECT_TRUE(registry.IsRegistered(Backend::NPU));
  EXPECT_TRUE(registry.GetTraits(Backend::NPU).has_value());
#endif  // defined(__linux__) && !defined(__ANDROID__)
  EXPECT_FALSE(registry.IsRegistered(Backend::CPU));
}

}  // namespace
}  // namespace litert::lm::nvidia
