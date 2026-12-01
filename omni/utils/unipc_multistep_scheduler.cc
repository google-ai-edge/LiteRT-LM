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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::omni {
namespace {

constexpr int kMaxInferenceSteps = 10000;

// Populates the first `num_steps` entries of `sigmas` and `timesteps` with a
// Karras noise schedule (rho = 7; Karras et al.,
// https://arxiv.org/abs/2206.00364, Eq. 5) mapped into flow-matching space via
// `s / (s + 1)`.
void BuildKarrasFlowSchedule(const UniPCMultistepScheduler::Config& cfg,
                             int num_steps, std::vector<float>& sigmas,
                             std::vector<int64_t>& timesteps) {
  constexpr double kRho = 7.0;
  const double min_inv_rho =
      std::pow(static_cast<double>(cfg.sigma_min), 1.0 / kRho);
  const double max_inv_rho =
      std::pow(static_cast<double>(cfg.sigma_max), 1.0 / kRho);
  for (int i = 0; i < num_steps; ++i) {
    const double ramp = num_steps > 1 ? static_cast<double>(i) /
                                            static_cast<double>(num_steps - 1)
                                      : 0.0;
    const double s_karras =
        std::pow(max_inv_rho + ramp * (min_inv_rho - max_inv_rho), kRho);
    const double s_flow = s_karras / (s_karras + 1.0);
    timesteps[i] = static_cast<int64_t>(s_flow * cfg.num_train_timesteps);
    sigmas[i] = static_cast<float>(s_flow);
  }
}

// Populates the first `num_steps` entries of `sigmas` and `timesteps` with a
// linear flow schedule warped by `cfg.flow_shift`, nudging an initial sigma of
// `1.0` slightly downward to keep `log(1 - sigma)` finite.
void BuildShiftedFlowSchedule(const UniPCMultistepScheduler::Config& cfg,
                              int num_steps, std::vector<float>& sigmas,
                              std::vector<int64_t>& timesteps) {
  const double stop = 1.0 / static_cast<double>(cfg.num_train_timesteps);
  const double shift = static_cast<double>(cfg.flow_shift);
  for (int i = 0; i < num_steps; ++i) {
    const double frac = static_cast<double>(i) / static_cast<double>(num_steps);
    const double s_lin = 1.0 + frac * (stop - 1.0);
    double s_shifted = shift * s_lin / (1.0 + (shift - 1.0) * s_lin);
    if (i == 0 && std::abs(s_shifted - 1.0) < 1e-6) {
      s_shifted -= 1e-6;
    }
    timesteps[i] = static_cast<int64_t>(s_shifted * cfg.num_train_timesteps);
    sigmas[i] = static_cast<float>(s_shifted);
  }
}

}  // namespace

UniPCMultistepScheduler::UniPCMultistepScheduler(Config config)
    : config_(config) {}

std::pair<double, double> UniPCMultistepScheduler::SigmaToAlphaSigma(
    double sigma) {
  return {1.0 - sigma, sigma};
}

absl::Status UniPCMultistepScheduler::SetTimesteps(int num_inference_steps) {
  if (config_.num_train_timesteps <= 1) {
    return absl::InvalidArgumentError(
        "UniPCMultistepScheduler: num_train_timesteps must be > 1.");
  }
  if (num_inference_steps <= 0 ||
      num_inference_steps > config_.num_train_timesteps ||
      num_inference_steps > kMaxInferenceSteps) {
    return absl::InvalidArgumentError(absl::StrCat(
        "UniPCMultistepScheduler: num_inference_steps (", num_inference_steps,
        ") must be in [1, ",
        std::min(config_.num_train_timesteps, kMaxInferenceSteps), "]."));
  }
  if (!(config_.sigma_min > 0.0f) || !(config_.sigma_max > config_.sigma_min) ||
      !std::isfinite(config_.sigma_min) || !std::isfinite(config_.sigma_max)) {
    return absl::InvalidArgumentError(
        "UniPCMultistepScheduler: 0 < sigma_min < sigma_max must hold.");
  }
  if (!(config_.flow_shift > 0.0f) || !std::isfinite(config_.flow_shift)) {
    return absl::InvalidArgumentError(
        "UniPCMultistepScheduler: flow_shift must be finite and > 0.");
  }
  if (!std::isfinite(config_.timestep_scale)) {
    return absl::InvalidArgumentError(
        "UniPCMultistepScheduler: timestep_scale must be finite.");
  }

  std::vector<float> sigmas(static_cast<size_t>(num_inference_steps) + 1, 0.0f);
  std::vector<int64_t> timesteps(static_cast<size_t>(num_inference_steps), 0);
  if (config_.use_karras_sigmas) {
    BuildKarrasFlowSchedule(config_, num_inference_steps, sigmas, timesteps);
  } else {
    BuildShiftedFlowSchedule(config_, num_inference_steps, sigmas, timesteps);
  }
  for (int i = 0; i < num_inference_steps; ++i) {
    if (!std::isfinite(sigmas[i]) || !(sigmas[i] > 0.0f) ||
        !(sigmas[i] < 1.0f)) {
      return absl::InvalidArgumentError(
          "UniPCMultistepScheduler: generated sigmas must be strictly in "
          "(0, 1).");
    }
    if (i > 0 && !(sigmas[i] < sigmas[i - 1])) {
      return absl::InvalidArgumentError(
          "UniPCMultistepScheduler: generated sigmas must be strictly "
          "decreasing.");
    }
  }
  sigmas[num_inference_steps] = 0.0f;

  num_inference_steps_ = num_inference_steps;
  step_index_ = 0;
  lower_order_nums_ = 0;
  this_order_ = 1;
  model_outputs_[0].clear();
  model_outputs_[1].clear();
  last_sample_.clear();
  sigmas_ = std::move(sigmas);
  timesteps_ = std::move(timesteps);
  return absl::OkStatus();
}

absl::StatusOr<float> UniPCMultistepScheduler::ModelTimestep(
    int step_idx) const {
  if (step_idx < 0 || step_idx >= num_inference_steps_) {
    return absl::InvalidArgumentError(
        absl::StrCat("UniPCMultistepScheduler::ModelTimestep: step_idx ",
                     step_idx, " out of [0, ", num_inference_steps_, ")."));
  }
  return static_cast<float>(timesteps_[step_idx]) * config_.timestep_scale;
}

std::vector<float> UniPCMultistepScheduler::MultistepUniCBh2Update(
    absl::Span<const float> this_model_output,
    absl::Span<const float> last_sample, int order) const {
  const absl::Span<const float> m0 = model_outputs_[1];
  const auto [alpha_t, sigma_t] =
      SigmaToAlphaSigma(static_cast<double>(sigmas_[step_index_]));
  const auto [alpha_s0, sigma_s0] =
      SigmaToAlphaSigma(static_cast<double>(sigmas_[step_index_ - 1]));

  const double lambda_t = std::log(alpha_t) - std::log(sigma_t);
  const double lambda_s0 = std::log(alpha_s0) - std::log(sigma_s0);
  const double h = lambda_t - lambda_s0;
  const double hh = -h;
  const double h_phi_1 = std::expm1(hh);
  const double h_phi_2 = h_phi_1 / hh - 1.0;
  const double b_h = h_phi_1;

  const size_t n = last_sample.size();
  std::vector<float> out(n);

  if (order == 1) {
    constexpr double kRhoC0 = 0.5;
    const double x_scale = sigma_t / sigma_s0;
    const double m0_scale = alpha_t * h_phi_1;
    const double corr_scale = alpha_t * b_h * kRhoC0;
    for (size_t idx = 0; idx < n; ++idx) {
      const double x_t_base = x_scale * last_sample[idx] - m0_scale * m0[idx];
      const double d1_t = static_cast<double>(this_model_output[idx]) - m0[idx];
      out[idx] = static_cast<float>(x_t_base - corr_scale * d1_t);
    }
    return out;
  }

  const int si = step_index_ - 2;
  const absl::Span<const float> mi = model_outputs_[0];
  const auto [alpha_si, sigma_si] =
      SigmaToAlphaSigma(static_cast<double>(sigmas_[si]));
  const double lambda_si = std::log(alpha_si) - std::log(sigma_si);
  const double rk = (lambda_si - lambda_s0) / h;
  const double h_phi_3 = h_phi_2 / hh - 0.5;
  const double b0 = h_phi_2 / b_h;
  const double b1 = 2.0 * h_phi_3 / b_h;
  const double rho_0 = (b1 - b0) / (rk - 1.0);
  const double rho_1 = b0 - rho_0;

  const double x_scale = sigma_t / sigma_s0;
  const double m0_scale = alpha_t * h_phi_1;
  const double bh_scale = alpha_t * b_h;
  const double inv_rk = 1.0 / rk;
  for (size_t idx = 0; idx < n; ++idx) {
    const double x_t_base = x_scale * last_sample[idx] - m0_scale * m0[idx];
    const double d1_s = (static_cast<double>(mi[idx]) - m0[idx]) * inv_rk;
    const double d1_t = static_cast<double>(this_model_output[idx]) - m0[idx];
    const double corr = rho_0 * d1_s + rho_1 * d1_t;
    out[idx] = static_cast<float>(x_t_base - bh_scale * corr);
  }
  return out;
}

std::vector<float> UniPCMultistepScheduler::MultistepUniPBh2Update(
    absl::Span<const float> sample, int order) const {
  const absl::Span<const float> m0 = model_outputs_[1];
  const double sigma_next_raw = static_cast<double>(sigmas_[step_index_ + 1]);
  if (sigma_next_raw <= 0.0) {
    return std::vector<float>(m0.begin(), m0.end());
  }

  const auto [alpha_t, sigma_t] = SigmaToAlphaSigma(sigma_next_raw);
  const auto [alpha_s0, sigma_s0] =
      SigmaToAlphaSigma(static_cast<double>(sigmas_[step_index_]));

  const double lambda_t = std::log(alpha_t) - std::log(sigma_t);
  const double lambda_s0 = std::log(alpha_s0) - std::log(sigma_s0);
  const double h = lambda_t - lambda_s0;
  const double hh = -h;
  const double h_phi_1 = std::expm1(hh);
  const double b_h = h_phi_1;

  const size_t n = sample.size();
  std::vector<float> out(n);
  const double x_scale = sigma_t / sigma_s0;
  const double m0_scale = alpha_t * h_phi_1;

  if (order == 1) {
    for (size_t idx = 0; idx < n; ++idx) {
      out[idx] = static_cast<float>(x_scale * sample[idx] - m0_scale * m0[idx]);
    }
    return out;
  }

  const int si = step_index_ - 1;
  const absl::Span<const float> mi = model_outputs_[0];
  const auto [alpha_si, sigma_si] =
      SigmaToAlphaSigma(static_cast<double>(sigmas_[si]));
  const double lambda_si = std::log(alpha_si) - std::log(sigma_si);
  const double rk = (lambda_si - lambda_s0) / h;
  const double pred_scale = alpha_t * b_h * 0.5 / rk;
  for (size_t idx = 0; idx < n; ++idx) {
    const double x_t_base = x_scale * sample[idx] - m0_scale * m0[idx];
    const double diff = static_cast<double>(mi[idx]) - m0[idx];
    out[idx] = static_cast<float>(x_t_base - pred_scale * diff);
  }
  return out;
}

absl::StatusOr<std::vector<float>> UniPCMultistepScheduler::Step(
    absl::Span<const float> model_output, absl::Span<const float> sample) {
  if (num_inference_steps_ <= 0) {
    return absl::FailedPreconditionError(
        "UniPCMultistepScheduler::Step called before SetTimesteps.");
  }
  if (step_index_ >= num_inference_steps_) {
    return absl::FailedPreconditionError(
        "UniPCMultistepScheduler::Step called past num_inference_steps.");
  }
  if (sample.empty() || model_output.size() != sample.size()) {
    return absl::InvalidArgumentError(
        "UniPCMultistepScheduler::Step: model_output and sample must be "
        "non-empty and have matching sizes.");
  }
  if (step_index_ > 0 && sample.size() != last_sample_.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "UniPCMultistepScheduler::Step: sample size (", sample.size(),
        ") must match previous step size (", last_sample_.size(), ")."));
  }

  const float sigma_curr = sigmas_[step_index_];
  std::vector<float> x0_pred(sample.size());
  for (size_t i = 0; i < sample.size(); ++i) {
    x0_pred[i] = sample[i] - sigma_curr * model_output[i];
  }

  std::vector<float> corrected_sample;
  absl::Span<const float> working_sample = sample;
  if (step_index_ > 0) {
    corrected_sample =
        MultistepUniCBh2Update(x0_pred, last_sample_, this_order_);
    working_sample = corrected_sample;
  }

  model_outputs_[0] = std::move(model_outputs_[1]);
  model_outputs_[1] = std::move(x0_pred);

  const int order = std::min(2, num_inference_steps_ - step_index_);
  this_order_ = std::min(order, lower_order_nums_ + 1);

  last_sample_.assign(working_sample.begin(), working_sample.end());
  std::vector<float> prev_sample =
      MultistepUniPBh2Update(working_sample, this_order_);

  if (lower_order_nums_ < 2) {
    ++lower_order_nums_;
  }
  ++step_index_;
  return prev_sample;
}

}  // namespace litert::omni
