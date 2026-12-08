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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_UNIPC_MULTISTEP_SCHEDULER_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_UNIPC_MULTISTEP_SCHEDULER_H_

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::omni {

// Stateful `UniPCMultistepScheduler` (`solver_order = 2`, `solver_type =
// "bh2"`, `predict_x0 = true`, `prediction_type = "flow_prediction"`,
// `use_flow_sigmas = true`, `lower_order_final = true`, `final_sigmas_type =
// "zero"`), supporting both Karras sigmas and native flow-shifted linear
// sigmas.
//
// References:
// - UniPC solver: Zhao et al., "UniPC: A Unified Predictor-Corrector Framework
//   for Fast Sampling of Diffusion Models" (https://arxiv.org/abs/2302.04867).
// - Karras noise schedule: Karras et al., "Elucidating the Design Space of
//   Diffusion-Based Generative Models" (https://arxiv.org/abs/2206.00364).
// - Scheduler semantics: Hugging Face Diffusers `UniPCMultistepScheduler`
//   (https://huggingface.co/docs/diffusers/api/schedulers/unipc).
class UniPCMultistepScheduler {
 public:
  struct Config {
    bool use_karras_sigmas = true;
    float flow_shift = 5.0f;
    float sigma_min = 0.002f;
    float sigma_max = 80.0f;
    int num_train_timesteps = 1000;
    float timestep_scale = 0.001f;
  };

  UniPCMultistepScheduler() : UniPCMultistepScheduler(Config{}) {}
  explicit UniPCMultistepScheduler(Config config);

  // Initializes `sigmas_` (`num_inference_steps + 1` elements ending in `0.0f`)
  // and `timesteps_` (`num_inference_steps` elements) and resets history.
  absl::Status SetTimesteps(int num_inference_steps);

  int num_inference_steps() const { return num_inference_steps_; }
  int step_index() const { return step_index_; }
  absl::Span<const float> sigmas() const { return sigmas_; }
  absl::Span<const int64_t> timesteps() const { return timesteps_; }

  // Returns `static_cast<float>(timesteps_[step_idx]) *
  // config_.timestep_scale`.
  absl::StatusOr<float> ModelTimestep(int step_idx) const;

  // Advances `sample` by one predictor-corrector (`UniC-bh2` + `UniP-bh2`) step
  // given the flow velocity prediction `model_output`.
  absl::StatusOr<std::vector<float>> Step(absl::Span<const float> model_output,
                                          absl::Span<const float> sample);

 private:
  static std::pair<double, double> SigmaToAlphaSigma(double sigma);
  std::vector<float> MultistepUniCBh2Update(
      absl::Span<const float> this_model_output,
      absl::Span<const float> last_sample, int order) const;
  std::vector<float> MultistepUniPBh2Update(absl::Span<const float> sample,
                                            int order) const;

  Config config_;
  int num_inference_steps_ = 0;
  int step_index_ = 0;
  int lower_order_nums_ = 0;
  int this_order_ = 1;
  std::vector<float> sigmas_;
  std::vector<int64_t> timesteps_;
  std::array<std::vector<float>, 2> model_outputs_;
  std::vector<float> last_sample_;
};

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_UNIPC_MULTISTEP_SCHEDULER_H_
