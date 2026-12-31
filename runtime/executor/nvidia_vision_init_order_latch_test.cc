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

#include "runtime/executor/nvidia_vision_init_order_latch.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "runtime/executor/executor_settings_base.h"
#include "runtime/util/nvidia_cache_env.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::status::StatusIs;

TEST(VisionInitOrderLatchTest, OnlyStrictModeRejectsLateNpuVision) {
  constexpr char kStrict[] = "LITERT_LM_STRICT_VISION_ORDER";
  const auto original = GetNvidiaEnvValue(kStrict);
  absl::Cleanup restore = [&] {
    ResetVisionInitOrderForTest();
    if (original.has_value()) {
      SetNvidiaEnvValue(kStrict, *original);
    } else {
      UnsetNvidiaEnvValue(kStrict);
    }
  };
  ASSERT_TRUE(SetNvidiaEnvValue(kStrict, "1"));
  NotifyLlmGraphRun(Backend::CPU);
  NotifyLlmGraphRun(Backend::GPU);
  EXPECT_OK(CheckVisionInitOrder(Backend::NPU));

  NotifyLlmGraphRun(Backend::NPU);
  // Non-NVIDIA NPU backends have not called NoteNvidiaLlmModel().
  EXPECT_OK(CheckVisionInitOrder(Backend::NPU));

  NoteNvidiaLlmModel();
  EXPECT_OK(CheckVisionInitOrder(Backend::CPU));
  EXPECT_OK(CheckVisionInitOrder(Backend::GPU));
  EXPECT_THAT(CheckVisionInitOrder(Backend::NPU),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  ASSERT_TRUE(UnsetNvidiaEnvValue(kStrict));
  EXPECT_OK(CheckVisionInitOrder(Backend::NPU));
  ASSERT_TRUE(SetNvidiaEnvValue(kStrict, "1"));
  ResetVisionInitOrderForTest();
  EXPECT_OK(CheckVisionInitOrder(Backend::NPU));
}

TEST(VisionInitOrderLatchTest, NotesAnNvidiaLlmModelUntilReset) {
  ResetVisionInitOrderForTest();
  EXPECT_FALSE(HasNvidiaLlmModel());

  // A graph run on NPU is not the note: another vendor's NPU runs graphs too.
  NotifyLlmGraphRun(Backend::NPU);
  EXPECT_FALSE(HasNvidiaLlmModel());

  NoteNvidiaLlmModel();
  EXPECT_TRUE(HasNvidiaLlmModel());

  ResetVisionInitOrderForTest();
  EXPECT_FALSE(HasNvidiaLlmModel());
}

}  // namespace
}  // namespace litert::lm
