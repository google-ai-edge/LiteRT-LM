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

#include "omni/text2image/flux2/flux2_denoiser_stage.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ratio>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/vendors/nvidia/cache_layout.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/nvidia_cuda_copy.h"
#include "omni/base/nvidia_npu.h"
#include "omni/base/stage.h"
#include "omni/text2image/flux2/flux2_math.h"
#include "omni/text2image/flux2/flux2_model_config.h"
#include "omni/text2image/io_types.h"
#include "omni/text2image/stage_dump.h"
#include "omni/text2image/text2image_math.h"
#include "omni/text2image/text_encoder_stage.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::text2image {

absl::StatusOr<std::unique_ptr<Flux2DenoiserStage>> Flux2DenoiserStage::Create(
    Stage<TextEncoderOutput>* absl_nonnull text_encoder,
    const Flux2ModelConfig& config,
    std::unique_ptr<LiteRtRunner> absl_nonnull runner,
    InputIndices input_indices, std::vector<std::string> output_names) {
  return CreateForTesting(
      text_encoder, config, std::move(runner), input_indices,
      ::litert::nvidia::kNvidiaCudaTensorBufferType, std::move(output_names));
}

absl::StatusOr<std::unique_ptr<Flux2DenoiserStage>>
Flux2DenoiserStage::CreateForTesting(
    Stage<TextEncoderOutput>* absl_nonnull text_encoder,
    const Flux2ModelConfig& config,
    std::unique_ptr<LiteRtRunner> absl_nonnull runner,
    InputIndices input_indices,
    LiteRtTensorBufferType device_resident_buffer_type,
    std::vector<std::string> output_names) {
  ABSL_RETURN_IF_ERROR(ValidateFlux2ModelConfig(config));
  if (runner == nullptr) {
    return absl::InvalidArgumentError(
        "Flux2DenoiserStage runner must not be null.");
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> input_buffers,
                        runner->CreateInputBuffers(""));
  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> output_buffers,
                        runner->CreateOutputBuffers(""));

  if (input_buffers.size() < 5) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux2DenoiserStage expected at least 5 input buffers, got %d",
        input_buffers.size()));
  }
  const std::array<size_t, 5> indices = {
      input_indices.hidden, input_indices.enc, input_indices.t,
      input_indices.img_ids, input_indices.txt_ids};
  for (size_t i = 0; i < indices.size(); ++i) {
    if (indices[i] >= input_buffers.size()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Flux2DenoiserStage input index %d out of bounds for %d input "
          "buffers",
          indices[i], input_buffers.size()));
    }
    for (size_t j = i + 1; j < indices.size(); ++j) {
      if (indices[i] == indices[j]) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Flux2DenoiserStage input indices must be distinct, got duplicate "
            "%d",
            indices[i]));
      }
    }
  }
  if (output_buffers.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Flux2DenoiserStage expected 1 output buffer, got %d",
                        output_buffers.size()));
  }

  const size_t grid_dim = static_cast<size_t>(config.img_size / 16);
  const size_t tokens = grid_dim * grid_dim;
  const size_t latent_elements = tokens * static_cast<size_t>(config.packed_ch);
  const size_t prompt_elements =
      static_cast<size_t>(config.seq_len) * config.prompt_dim;
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(input_buffers[input_indices.hidden],
                                           latent_elements,
                                           "Flux2DenoiserStage hidden"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(input_buffers[input_indices.enc],
                                           prompt_elements,
                                           "Flux2DenoiserStage enc"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(input_buffers[input_indices.t], 1,
                                           "Flux2DenoiserStage t"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(input_buffers[input_indices.img_ids],
                                           tokens * 4,
                                           "Flux2DenoiserStage img_ids"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      input_buffers[input_indices.txt_ids],
      static_cast<size_t>(config.seq_len) * 4, "Flux2DenoiserStage txt_ids"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(output_buffers[0], latent_elements,
                                           "Flux2DenoiserStage output"));

  // Precompute static position IDs once and populate `img_ids` / `txt_ids`.
  const std::vector<float> img_ids = BuildImagePositionIds(
      static_cast<int>(grid_dim), static_cast<int>(grid_dim));
  const std::vector<float> txt_ids = BuildTextPositionIds(config.seq_len);
  LITERT_RETURN_IF_ERROR(input_buffers[input_indices.img_ids].Write<float>(
      absl::MakeConstSpan(img_ids)));
  LITERT_RETURN_IF_ERROR(input_buffers[input_indices.txt_ids].Write<float>(
      absl::MakeConstSpan(txt_ids)));

  std::shared_ptr<DeviceBufferHandover> prompt_embeds_handover;
  if (IsNvidiaOmniDeviceResidentEnabled() &&
      TryGetDeviceBufferAddress(input_buffers[input_indices.enc],
                                prompt_elements * sizeof(float),
                                device_resident_buffer_type) != 0) {
    if (auto handover =
            DeviceBufferHandover::Create(input_buffers[input_indices.enc]);
        handover.ok()) {
      prompt_embeds_handover = std::move(*handover);
    }
  }

  return absl::WrapUnique(new Flux2DenoiserStage(
      text_encoder, config, std::move(runner), input_indices,
      std::move(input_buffers), std::move(output_buffers),
      std::move(prompt_embeds_handover), std::move(output_names)));
}

Flux2DenoiserStage::Flux2DenoiserStage(
    Stage<TextEncoderOutput>* absl_nonnull text_encoder,
    Flux2ModelConfig config, std::unique_ptr<LiteRtRunner> absl_nonnull runner,
    InputIndices input_indices, std::vector<TensorBuffer> input_buffers,
    std::vector<TensorBuffer> output_buffers,
    std::shared_ptr<DeviceBufferHandover> prompt_embeds_handover,
    std::vector<std::string> output_names)
    : text_encoder_(*text_encoder),
      config_(std::move(config)),
      runner_(std::move(runner)),
      input_indices_(input_indices),
      input_buffers_(std::move(input_buffers)),
      output_buffers_(std::move(output_buffers)),
      prompt_embeds_handover_(std::move(prompt_embeds_handover)),
      output_names_(std::move(output_names)) {}

bool Flux2DenoiserStage::NeedScheduleInternal() const {
  return text_encoder_.HasOutput();
}

absl::Status Flux2DenoiserStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  auto cond = text_encoder_.GetOutput();
  if (absl::IsNotFound(cond.status())) {
    return absl::OkStatus();
  }
  if (!cond.ok()) {
    return cond.status();
  }

  DeviceBufferHandover::Lease prompt_device_lease =
      std::move(cond->prompt_embeds_device_lease);
  DeviceBufferHandover::FlightToken prompt_flight_token =
      std::move(cond->prompt_embeds_flight_token);
  absl::Cleanup release_prompt_handles = [&prompt_device_lease,
                                          &prompt_flight_token] {
    prompt_device_lease.reset();
    prompt_flight_token.reset();
  };
  const bool prompt_embeds_on_device =
      prompt_embeds_handover_ != nullptr &&
      cond->prompt_embeds_device_target == prompt_embeds_handover_.get() &&
      prompt_device_lease != nullptr;

  const size_t prompt_elements =
      static_cast<size_t>(config_.seq_len) * config_.prompt_dim;
  if (!prompt_embeds_on_device &&
      cond->prompt_embeds.size() != prompt_elements) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux2DenoiserStage prompt_embeds size (%zu) does not match expected "
        "(%zu).",
        cond->prompt_embeds.size(), prompt_elements));
  }

  bool enc_host_write_pending = false;
  // Declared AFTER `release_prompt_handles` so LIFO teardown marks the handover
  // dirty while it is still marked in-flight. Avoid calling `TensorBuffer::Clear`
  // here because its `Lock`/`Unlock` fallback can re-dirty deferred CUDA host
  // cache state; instead force the next prompt onto the host path until a
  // successful step-0 `Run()` consumes the host write and clears the flag.
  absl::Cleanup clear_dirty_enc = [&] {
    if (!enc_host_write_pending || prompt_embeds_handover_ == nullptr) {
      return;
    }
    prompt_embeds_handover_->MarkHostWriteDirty(true);
  };

  const int width = config_.img_size;
  const int height = config_.img_size;
  const int grid_w = width / 16;
  const int grid_h = height / 16;
  const int tokens = grid_h * grid_w;
  const int packed_ch = config_.packed_ch;
  const int steps = cond->metadata.num_inference_steps > 0
                        ? cond->metadata.num_inference_steps
                        : config_.steps;
  if (steps != config_.steps) {
    Flux2ModelConfig step_config = config_;
    step_config.steps = steps;
    ABSL_RETURN_IF_ERROR(ValidateFlux2ModelConfig(step_config));
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<float> sigmas,
                        ComputeFlowMatchSigmas(steps, tokens));

  const size_t latent_elements = static_cast<size_t>(tokens) * packed_ch;
  const uint64_t seed =
      (cond->metadata.has_explicit_seed || cond->metadata.seed > 0)
          ? cond->metadata.seed
          : config_.default_seed;
  ABSL_ASSIGN_OR_RETURN(
      std::vector<float> lat,
      ResolveInitialPackedLatents(cond->metadata, grid_h, grid_w, packed_ch,
                                  seed));
  std::shared_ptr<StageDumpContext> stage_dump = cond->stage_dump;
  if (stage_dump == nullptr && !cond->metadata.stage_dump_dir.empty()) {
    stage_dump = std::make_shared<StageDumpContext>(
        cond->metadata.stage_dump_dir, cond->metadata.stage_dump_image_index);
  }
  if (stage_dump != nullptr) {
    ABSL_RETURN_IF_ERROR(stage_dump->DumpInitLatent(lat, tokens, packed_ch));
  }

  ImageGenTiming timing = cond->timing.value_or(ImageGenTiming{});
  timing.img_size = width;
  timing.steps = steps;
  timing.seed = seed;
  timing.denoise_step_ms.clear();
  timing.denoise_step_ms.reserve(steps);

  for (int step = 0; step < steps; ++step) {
    const auto step_start = std::chrono::steady_clock::now();
    const float sigma_cur = sigmas[step];
    const float sigma_next = sigmas[step + 1];
    const float dt = sigma_next - sigma_cur;

    LITERT_RETURN_IF_ERROR(input_buffers_[input_indices_.hidden].Write<float>(
        absl::MakeConstSpan(lat)));
    LITERT_RETURN_IF_ERROR(input_buffers_[input_indices_.t].Write<float>(
        absl::MakeConstSpan(&sigma_cur, 1)));
    if (step == 0 && !prompt_embeds_on_device) {
      enc_host_write_pending = true;
      LITERT_RETURN_IF_ERROR(input_buffers_[input_indices_.enc].Write<float>(
          absl::MakeConstSpan(cond->prompt_embeds)));
    }

    ABSL_RETURN_IF_ERROR(runner_->Run("", input_buffers_, output_buffers_));
    if (step == 0 && !prompt_embeds_on_device) {
      enc_host_write_pending = false;
      if (prompt_embeds_handover_ != nullptr) {
        prompt_embeds_handover_->MarkHostWriteDirty(false);
      }
    }

    {
      LITERT_ASSIGN_OR_RETURN(
          auto vel_lock,
          TensorBufferScopedLock::Create<const float>(
              output_buffers_[0], TensorBuffer::LockMode::kRead));
      const float* vel = vel_lock.second;
      for (size_t i = 0; i < latent_elements; ++i) {
        lat[i] += dt * vel[i];
      }
    }
    const auto step_end = std::chrono::steady_clock::now();
    if (stage_dump != nullptr) {
      ABSL_RETURN_IF_ERROR(stage_dump->DumpGraphOutputs(
          "flux2_dit", output_names_, absl::MakeSpan(output_buffers_)));
    }
    timing.denoise_step_ms.push_back(
        std::chrono::duration<double, std::milli>(step_end - step_start)
            .count());
  }
  prompt_device_lease.reset();
  prompt_flight_token.reset();

  DenoisedLatents output;
  output.metadata = cond->metadata;
  output.metadata.init_latent.reset();
  output.metadata.width = width;
  output.metadata.height = height;
  output.metadata.num_inference_steps = steps;
  output.metadata.seed = seed;
  output.metadata.has_explicit_seed = true;
  output.packed_latents = std::move(lat);
  output.timing = std::move(timing);
  output.stage_dump = std::move(stage_dump);

  PushOutput(std::move(output));
  return absl::OkStatus();
}

}  // namespace litert::omni::text2image
