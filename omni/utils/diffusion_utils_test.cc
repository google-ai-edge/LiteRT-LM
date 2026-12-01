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

#include "omni/utils/diffusion_utils.h"

#include <limits>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni {
namespace {

using ::absl_testing::StatusIs;
using ::testing::FloatNear;
using ::testing::Pointwise;

TEST(DiffusionUtilsTest, CfgCfgZeroStarAndEulerStep) {
  std::vector<float> cond = {2.0f, -1.0f};
  const std::vector<float> uncond = {1.0f, 1.0f};
  EXPECT_OK(ApplyClassifierFreeGuidance(absl::MakeSpan(cond), uncond, 3.0f));
  EXPECT_THAT(cond, Pointwise(FloatNear(1e-5f), {4.0f, -5.0f}));

  std::vector<float> cfg_out(2);
  EXPECT_OK(ApplyClassifierFreeGuidance({2.0f, -1.0f}, uncond, 3.0f,
                                        absl::MakeSpan(cfg_out)));
  EXPECT_THAT(cfg_out, Pointwise(FloatNear(1e-5f), {4.0f, -5.0f}));

  std::vector<float> latents = {1.0f, 2.0f};
  EXPECT_OK(ApplyEulerStep(absl::MakeSpan(latents), {0.5f, -1.0f}, -2.0f));
  EXPECT_THAT(latents, Pointwise(FloatNear(1e-5f), {0.0f, 4.0f}));

  std::vector<float> zero_star_out(2);
  EXPECT_OK(ApplyCfgZeroStar({2.0f, 0.0f}, {1.0f, 0.0f}, 2.0f,
                             /*use_zero_star=*/true,
                             absl::MakeSpan(zero_star_out)));
  // st_star = (2*1)/(1*1) = 2.0 => scaled_neg = 2, out = 2 + 2*(2-2) = 2.
  EXPECT_THAT(zero_star_out, Pointwise(FloatNear(1e-5f), {2.0f, 0.0f}));

  EXPECT_OK(ApplyCfgZeroStar({2.0f, -1.0f}, {1.0f, 1.0f}, 3.0f,
                             /*use_zero_star=*/false,
                             absl::MakeSpan(zero_star_out)));
  // use_zero_star=false => st_star = 1.0 => standard CFG: 1 + 3*(2-1)=4,
  // 1 + 3*(-1-1)=-5.
  EXPECT_THAT(zero_star_out, Pointwise(FloatNear(1e-5f), {4.0f, -5.0f}));

  EXPECT_THAT(ComputeCfgZeroStarScale({4.0f, 0.0f}, {2.0f, 0.0f}, /*eps=*/0.0),
              FloatNear(2.0f, 1e-5f));
  EXPECT_THAT(ComputeCfgZeroStarScale({2.0f, 4.0f}, {1.0f}, /*eps=*/0.0),
              FloatNear(2.0f, 1e-5f));
  EXPECT_THAT(ComputeCfgZeroStarScale({1.0f, 2.0f}, {0.0f, 0.0f}),
              FloatNear(0.0f, 1e-6f));

  EXPECT_EQ(ComputeCfgZeroInitSteps(0), 1);
  EXPECT_EQ(ComputeCfgZeroInitSteps(10), 1);
  EXPECT_EQ(ComputeCfgZeroInitSteps(48), 1);
  EXPECT_EQ(ComputeCfgZeroInitSteps(49), 2);
  EXPECT_EQ(ComputeCfgZeroInitSteps(50), 2);
  EXPECT_EQ(ComputeCfgZeroInitSteps(std::numeric_limits<int>::max()), 85899345);
}

TEST(DiffusionUtilsTest, RejectsInvalidArguments) {
  std::vector<float> cond = {2.0f, -1.0f};
  const std::vector<float> uncond = {1.0f, 1.0f};
  std::vector<float> out(2);
  std::vector<float> short_out(1);
  const float kNan = std::numeric_limits<float>::quiet_NaN();
  const float kInf = std::numeric_limits<float>::infinity();

  // ApplyClassifierFreeGuidance validation.
  EXPECT_THAT(ApplyClassifierFreeGuidance(absl::MakeSpan(cond), uncond, kNan),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      ApplyClassifierFreeGuidance(cond, uncond, kInf, absl::MakeSpan(out)),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      ApplyClassifierFreeGuidance(cond, {1.0f}, 2.0f, absl::MakeSpan(out)),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ApplyClassifierFreeGuidance(cond, uncond, 2.0f,
                                          absl::MakeSpan(short_out)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // ApplyCfgZeroStar validation.
  EXPECT_THAT(ApplyCfgZeroStar(cond, uncond, kNan, /*use_zero_star=*/true,
                               absl::MakeSpan(out)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ApplyCfgZeroStar(cond, uncond, -kInf, /*use_zero_star=*/false,
                               absl::MakeSpan(out)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ApplyCfgZeroStar(cond, {1.0f}, 2.0f, /*use_zero_star=*/true,
                               absl::MakeSpan(out)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ApplyCfgZeroStar(cond, uncond, 2.0f, /*use_zero_star=*/true,
                               absl::MakeSpan(short_out)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // ApplyEulerStep validation.
  EXPECT_THAT(ApplyEulerStep(absl::MakeSpan(cond), {1.0f}, 0.1f),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ApplyEulerStep(absl::MakeSpan(cond), uncond, kNan),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ApplyEulerStep(absl::MakeSpan(cond), uncond, kInf),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni
