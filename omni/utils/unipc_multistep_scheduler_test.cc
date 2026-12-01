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

#include "omni/utils/unipc_multistep_scheduler.h"

#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni {
namespace {

using ::absl_testing::StatusIs;
using ::testing::FloatNear;
using ::testing::Pointwise;

TEST(UniPCMultistepSchedulerTest, KarrasAndShiftedFlow) {
  UniPCMultistepScheduler sched;
  EXPECT_THAT(sched.Step({0.0f}, {0.0f}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  ASSERT_OK(sched.SetTimesteps(4));
  EXPECT_EQ(sched.num_inference_steps(), 4);
  EXPECT_EQ(sched.sigmas().size(), 5u);
  EXPECT_EQ(sched.timesteps().size(), 4u);
  EXPECT_FLOAT_EQ(sched.sigmas().back(), 0.0f);
  EXPECT_GT(sched.sigmas()[0], sched.sigmas()[1]);
  EXPECT_GT(sched.sigmas()[1], sched.sigmas()[2]);
  EXPECT_GT(sched.sigmas()[2], sched.sigmas()[3]);

  std::vector<float> sample = {1.0f, -1.0f};
  for (int i = 0; i < 4; ++i) {
    ASSERT_OK_AND_ASSIGN(float ts, sched.ModelTimestep(i));
    EXPECT_GT(ts, 0.0f);
    ASSERT_OK_AND_ASSIGN(sample, sched.Step({0.5f, -0.5f}, sample));
    EXPECT_EQ(sample.size(), 2u);
    EXPECT_TRUE(std::isfinite(sample[0]));
    EXPECT_TRUE(std::isfinite(sample[1]));
  }
  EXPECT_EQ(sched.step_index(), 4);
  // Symmetric velocity/sample input preserves antisymmetry across steps.
  EXPECT_THAT(sample[0], FloatNear(-sample[1], 1e-5f));
  EXPECT_THAT(sched.Step({0.0f, 0.0f}, sample),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Calling SetTimesteps again resets internal step state.
  ASSERT_OK(sched.SetTimesteps(1));
  EXPECT_EQ(sched.step_index(), 0);
  EXPECT_EQ(sched.sigmas().size(), 2u);
  const float expected_s0 = 80.0f / (80.0f + 1.0f);
  EXPECT_THAT(sched.sigmas()[0], FloatNear(expected_s0, 1e-6f));
  EXPECT_FLOAT_EQ(sched.sigmas()[1], 0.0f);
  ASSERT_OK_AND_ASSIGN(std::vector<float> single_step_out,
                       sched.Step({0.5f, -0.25f}, {1.0f, 2.0f}));
  EXPECT_THAT(single_step_out,
              Pointwise(FloatNear(1e-5f), {1.0f - expected_s0 * 0.5f,
                                           2.0f - expected_s0 * -0.25f}));

  // Shifted flow schedule exercises initial sigma nudge and multi-step path.
  UniPCMultistepScheduler::Config flow_cfg;
  flow_cfg.use_karras_sigmas = false;
  flow_cfg.flow_shift = 5.0f;
  UniPCMultistepScheduler flow_sched(flow_cfg);
  ASSERT_OK(flow_sched.SetTimesteps(3));
  EXPECT_LT(flow_sched.sigmas()[0], 1.0f);
  EXPECT_GT(flow_sched.sigmas()[0], flow_sched.sigmas()[1]);
  EXPECT_GT(flow_sched.sigmas()[1], flow_sched.sigmas()[2]);
  EXPECT_FLOAT_EQ(flow_sched.sigmas().back(), 0.0f);

  std::vector<float> flow_sample = {1.0f, -1.0f};
  for (int i = 0; i < 3; ++i) {
    ASSERT_OK_AND_ASSIGN(flow_sample,
                         flow_sched.Step({0.25f, -0.25f}, flow_sample));
    EXPECT_TRUE(std::isfinite(flow_sample[0]));
    EXPECT_TRUE(std::isfinite(flow_sample[1]));
  }
  EXPECT_EQ(flow_sched.step_index(), 3);
  EXPECT_THAT(flow_sample[0], FloatNear(-flow_sample[1], 1e-5f));
}

TEST(UniPCMultistepSchedulerTest, RejectsInvalidConfigAndInputs) {
  const float kNan = std::numeric_limits<float>::quiet_NaN();
  const float kInf = std::numeric_limits<float>::infinity();

  // Invalid num_inference_steps and ModelTimestep before SetTimesteps.
  UniPCMultistepScheduler sched;
  EXPECT_THAT(sched.ModelTimestep(0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(sched.SetTimesteps(0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(sched.SetTimesteps(-3),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(sched.SetTimesteps(1001),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(sched.SetTimesteps(std::numeric_limits<int>::max()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Upper bound cap holds even with large num_train_timesteps.
  {
    UniPCMultistepScheduler::Config cfg;
    cfg.num_train_timesteps = 20000;
    UniPCMultistepScheduler capped_sched(cfg);
    EXPECT_THAT(capped_sched.SetTimesteps(10001),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(capped_sched.SetTimesteps(std::numeric_limits<int>::max()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Invalid num_train_timesteps.
  {
    UniPCMultistepScheduler::Config cfg;
    cfg.num_train_timesteps = 1;
    UniPCMultistepScheduler bad_sched(cfg);
    EXPECT_THAT(bad_sched.SetTimesteps(4),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Invalid sigma_min / sigma_max.
  for (const auto& [sigma_min, sigma_max] :
       std::vector<std::pair<float, float>>{
           {0.0f, 80.0f},
           {-1.0f, 80.0f},
           {10.0f, 10.0f},
           {20.0f, 10.0f},
           {kNan, 80.0f},
           {0.002f, kInf},
       }) {
    UniPCMultistepScheduler::Config cfg;
    cfg.sigma_min = sigma_min;
    cfg.sigma_max = sigma_max;
    UniPCMultistepScheduler bad_sched(cfg);
    EXPECT_THAT(bad_sched.SetTimesteps(4),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Invalid flow_shift.
  for (float bad_shift : {0.0f, -2.0f, kNan, kInf}) {
    UniPCMultistepScheduler::Config cfg;
    cfg.flow_shift = bad_shift;
    UniPCMultistepScheduler bad_sched(cfg);
    EXPECT_THAT(bad_sched.SetTimesteps(4),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Non-finite timestep_scale.
  for (float bad_scale : {kNan, kInf, -kInf}) {
    UniPCMultistepScheduler::Config cfg;
    cfg.timestep_scale = bad_scale;
    UniPCMultistepScheduler bad_sched(cfg);
    EXPECT_THAT(bad_sched.SetTimesteps(4),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Degenerate schedules where float32 sigmas reach 1.0 or fail to strictly
  // decrease (also ensures only i == 0 is nudged in BuildShiftedFlowSchedule).
  {
    UniPCMultistepScheduler::Config cfg;
    cfg.use_karras_sigmas = true;
    cfg.sigma_max = 1e10f;
    UniPCMultistepScheduler degenerate_karras(cfg);
    EXPECT_THAT(degenerate_karras.SetTimesteps(2),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    UniPCMultistepScheduler::Config cfg;
    cfg.use_karras_sigmas = false;
    cfg.flow_shift = 1e6f;
    UniPCMultistepScheduler degenerate_flow(cfg);
    EXPECT_THAT(degenerate_flow.SetTimesteps(2),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Out-of-bounds ModelTimestep and invalid Step spans after SetTimesteps.
  ASSERT_OK(sched.SetTimesteps(3));
  EXPECT_THAT(sched.ModelTimestep(-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(sched.ModelTimestep(3),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(sched.Step({}, {}), StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(sched.Step({0.5f}, {1.0f, 2.0f}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Cross-step sample size mismatch must be rejected without mutating state.
  ASSERT_OK_AND_ASSIGN(std::vector<float> step0_out,
                       sched.Step({0.5f, -0.5f}, {1.0f, -1.0f}));
  EXPECT_EQ(sched.step_index(), 1);
  EXPECT_THAT(sched.Step({0.5f}, {1.0f}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(sched.Step({0.5f, -0.5f, 0.25f}, {1.0f, -1.0f, 0.5f}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(sched.step_index(), 1);
  ASSERT_OK_AND_ASSIGN(std::vector<float> step1_out,
                       sched.Step({0.5f, -0.5f}, step0_out));
  EXPECT_EQ(step1_out.size(), 2u);
  EXPECT_EQ(sched.step_index(), 2);
}

}  // namespace
}  // namespace litert::omni
