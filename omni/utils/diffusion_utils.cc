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

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::omni {

absl::Status ApplyClassifierFreeGuidance(absl::Span<float> cond_in_out,
                                         absl::Span<const float> uncond,
                                         float guidance_scale) {
  return ApplyClassifierFreeGuidance(absl::MakeConstSpan(cond_in_out), uncond,
                                     guidance_scale, cond_in_out);
}

absl::Status ApplyClassifierFreeGuidance(absl::Span<const float> cond,
                                         absl::Span<const float> uncond,
                                         float guidance_scale,
                                         absl::Span<float> out) {
  if (!std::isfinite(guidance_scale)) {
    return absl::InvalidArgumentError(
        "ApplyClassifierFreeGuidance guidance_scale must be finite.");
  }
  if (cond.size() != uncond.size() || cond.size() != out.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ApplyClassifierFreeGuidance span sizes mismatch: cond=", cond.size(),
        ", uncond=", uncond.size(), ", out=", out.size(), "."));
  }
  for (size_t i = 0; i < cond.size(); ++i) {
    out[i] = uncond[i] + guidance_scale * (cond[i] - uncond[i]);
  }
  return absl::OkStatus();
}

float ComputeCfgZeroStarScale(absl::Span<const float> positive,
                              absl::Span<const float> negative, double eps) {
  const size_t n = std::min(positive.size(), negative.size());
  double dot = 0.0;
  double norm_sq = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double p = static_cast<double>(positive[i]);
    const double neg = static_cast<double>(negative[i]);
    dot += p * neg;
    norm_sq += neg * neg;
  }
  return static_cast<float>(dot / (norm_sq + eps));
}

int ComputeCfgZeroInitSteps(int num_timesteps) {
  return std::max(
      1, static_cast<int>((static_cast<double>(num_timesteps) + 1.0) * 0.04));
}

absl::Status ApplyCfgZeroStar(absl::Span<const float> positive,
                              absl::Span<const float> negative,
                              float guidance_scale, bool use_zero_star,
                              absl::Span<float> out) {
  if (!std::isfinite(guidance_scale)) {
    return absl::InvalidArgumentError(
        "ApplyCfgZeroStar guidance_scale must be finite.");
  }
  if (positive.size() != negative.size() || positive.size() != out.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ApplyCfgZeroStar span sizes mismatch: positive=", positive.size(),
        ", negative=", negative.size(), ", out=", out.size(), "."));
  }
  const float st_star =
      use_zero_star ? ComputeCfgZeroStarScale(positive, negative) : 1.0f;
  for (size_t i = 0; i < positive.size(); ++i) {
    const float scaled_neg = negative[i] * st_star;
    out[i] = scaled_neg + guidance_scale * (positive[i] - scaled_neg);
  }
  return absl::OkStatus();
}

absl::Status ApplyEulerStep(absl::Span<float> latents,
                            absl::Span<const float> velocity, float dt) {
  if (!std::isfinite(dt)) {
    return absl::InvalidArgumentError("ApplyEulerStep dt must be finite.");
  }
  if (latents.size() != velocity.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ApplyEulerStep span sizes mismatch: latents=", latents.size(),
        ", velocity=", velocity.size(), "."));
  }
  for (size_t i = 0; i < latents.size(); ++i) {
    latents[i] += dt * velocity[i];
  }
  return absl::OkStatus();
}

}  // namespace litert::omni
