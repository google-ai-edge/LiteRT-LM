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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_DIFFUSION_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_DIFFUSION_UTILS_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::omni {

// Applies Classifier-Free Guidance in place:
// `cond_in_out[i] = uncond[i] + guidance_scale * (cond_in_out[i] - uncond[i])`.
absl::Status ApplyClassifierFreeGuidance(absl::Span<float> cond_in_out,
                                         absl::Span<const float> uncond,
                                         float guidance_scale);

// Applies Classifier-Free Guidance out of place into `out`.
absl::Status ApplyClassifierFreeGuidance(absl::Span<const float> cond,
                                         absl::Span<const float> uncond,
                                         float guidance_scale,
                                         absl::Span<float> out);

// Computes optimal projection scalar `s* = <pos, neg> / (<neg, neg> + eps)` for
// CFG-Zero*.
float ComputeCfgZeroStarScale(absl::Span<const float> positive,
                              absl::Span<const float> negative,
                              double eps = 1e-8);

// Returns the number of initial zero-velocity warmup steps (`max(1,
// floor((num_timesteps + 1) * 0.04))`) for CFG-Zero*.
int ComputeCfgZeroInitSteps(int num_timesteps);

// Applies CFG-Zero* guidance into `out`:
// `out[i] = (st_star * neg[i]) + guidance_scale * (pos[i] - st_star * neg[i])`.
// Uses `st_star = ComputeCfgZeroStarScale(pos, neg)` when `use_zero_star` is
// true, or `1.0f` otherwise.
absl::Status ApplyCfgZeroStar(absl::Span<const float> positive,
                              absl::Span<const float> negative,
                              float guidance_scale, bool use_zero_star,
                              absl::Span<float> out);

// Applies one forward Euler integration step in place:
// `latents[i] += dt * velocity[i]`.
absl::Status ApplyEulerStep(absl::Span<float> latents,
                            absl::Span<const float> velocity, float dt);

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_DIFFUSION_UTILS_H_
