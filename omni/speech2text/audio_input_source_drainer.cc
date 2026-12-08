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

#include "omni/speech2text/audio_input_source_drainer.h"

#include <cmath>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "omni/omni_session.h"

namespace litert::omni::asr {
namespace {

// AudioResampler only supports mono PCM.
constexpr int kRequiredChannels = 1;

}  // namespace

absl::StatusOr<std::unique_ptr<AudioInputSourceDrainer>>
AudioInputSourceDrainer::Create(
    OmniSession::InputSource* absl_nullable input_source,
    int target_sample_rate_hz) {
  if (input_source == nullptr) {
    return absl::InvalidArgumentError(
        "AudioInputSourceDrainer input_source must not be null.");
  }
  if (target_sample_rate_hz <= 0) {
    return absl::InvalidArgumentError(
        "AudioInputSourceDrainer target_sample_rate_hz must be positive.");
  }
  return absl::WrapUnique(
      new AudioInputSourceDrainer(*input_source, target_sample_rate_hz));
}

AudioInputSourceDrainer::AudioInputSourceDrainer(
    OmniSession::InputSource& input_source, int target_sample_rate_hz)
    : input_source_(input_source),
      target_sample_rate_hz_(target_sample_rate_hz),
      input_sample_rate_hz_(target_sample_rate_hz) {}

bool AudioInputSourceDrainer::NeedSchedule() const {
  return !end_of_input_ &&
         (input_source_.HasOutput() || input_source_.NeedSchedule());
}

absl::Status AudioInputSourceDrainer::Drain(
    bool stop_when_ready, absl::FunctionRef<bool()> has_ready_output,
    absl::FunctionRef<absl::Status(absl::Span<const float>)> on_pcm) {
  while (!end_of_input_) {
    if (stop_when_ready && has_ready_output()) {
      break;
    }
    if (!input_source_.HasOutput()) {
      if (!input_source_.NeedSchedule()) {
        break;
      }
      absl::Status sched_status = input_source_.Schedule();
      if (absl::IsNotFound(sched_status)) {
        break;
      }
      if (absl::IsOutOfRange(sched_status)) {
        end_of_input_ = true;
        break;
      }
      ABSL_RETURN_IF_ERROR(sched_status);
      if (!input_source_.HasOutput()) {
        break;
      }
    }
    ABSL_ASSIGN_OR_RETURN(OmniSession::Input item, input_source_.GetOutput());
    ABSL_RETURN_IF_ERROR(HandleInputItem(std::move(item), on_pcm));
    if (stop_when_ready && has_ready_output()) {
      break;
    }
  }
  return absl::OkStatus();
}

absl::Status AudioInputSourceDrainer::HandleInputItem(
    OmniSession::Input item,
    absl::FunctionRef<absl::Status(absl::Span<const float>)> on_pcm) {
  if (std::holds_alternative<OmniSession::EndOfInput>(item) ||
      std::holds_alternative<OmniSession::EndOfInputTurn>(item)) {
    end_of_input_ = true;
    return absl::OkStatus();
  }
  if (const auto* meta = std::get_if<OmniSession::AudioInputMetadata>(&item)) {
    if (meta->sample_rate_hz <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "AudioInputMetadata.sample_rate_hz must be positive, got ",
          meta->sample_rate_hz, "."));
    }
    if (meta->num_channels != kRequiredChannels) {
      return absl::InvalidArgumentError(
          absl::StrCat("AudioInputMetadata.num_channels must be ",
                       kRequiredChannels, ", got ", meta->num_channels, "."));
    }
    input_sample_rate_hz_ = meta->sample_rate_hz;
    resampler_.Reset();
    return absl::OkStatus();
  }
  if (const auto* audio = std::get_if<OmniSession::AudioInput>(&item)) {
    if (audio->pcm_samples.empty()) {
      return absl::OkStatus();
    }
    for (float sample : audio->pcm_samples) {
      if (!std::isfinite(sample)) {
        return absl::InvalidArgumentError(
            "AudioInput contains non-finite (NaN/Inf) PCM sample.");
      }
    }
    if (input_sample_rate_hz_ != target_sample_rate_hz_) {
      ABSL_ASSIGN_OR_RETURN(
          const std::vector<float> resampled,
          resampler_.Resample(audio->pcm_samples, input_sample_rate_hz_,
                              target_sample_rate_hz_));
      return on_pcm(resampled);
    }
    return on_pcm(audio->pcm_samples);
  }
  return absl::InvalidArgumentError(
      "AudioInputSourceDrainer only accepts AudioInput and AudioInputMetadata "
      "inputs.");
}

void AudioInputSourceDrainer::Reset() {
  input_source_.Reset();
  resampler_.Reset();
  input_sample_rate_hz_ = target_sample_rate_hz_;
  end_of_input_ = false;
}

}  // namespace litert::omni::asr
