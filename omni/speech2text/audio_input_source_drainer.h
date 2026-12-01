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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_SPEECH2TEXT_AUDIO_INPUT_SOURCE_DRAINER_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_SPEECH2TEXT_AUDIO_INPUT_SOURCE_DRAINER_H_

#include <memory>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "omni/omni_session.h"
#include "omni/utils/audio_resampler.h"

namespace litert::omni::asr {

// Polls an `OmniSession::InputSource` for `AudioInput`, `AudioInputMetadata`,
// and `EndOfInput`/`EndOfInputTurn` items, validates mono (1-channel) PCM
// metadata and finite samples, resamples audio when
// `AudioInputMetadata::sample_rate_hz` differs from `target_sample_rate_hz`,
// and forwards each resampled chunk. Only mono PCM is supported because
// `AudioResampler` is mono-only.
class AudioInputSourceDrainer {
 public:
  static absl::StatusOr<std::unique_ptr<AudioInputSourceDrainer>> Create(
      OmniSession::InputSource* absl_nullable input_source,
      int target_sample_rate_hz);

  AudioInputSourceDrainer(const AudioInputSourceDrainer&) = delete;
  AudioInputSourceDrainer& operator=(const AudioInputSourceDrainer&) = delete;

  // Returns true if the input source has pending output or needs scheduling.
  bool NeedSchedule() const;

  // Drains available items from `input_source_` until empty, `end_of_input`, or
  // `stop_when_ready && has_ready_output()` becomes true.
  absl::Status Drain(
      bool stop_when_ready, absl::FunctionRef<bool()> has_ready_output,
      absl::FunctionRef<absl::Status(absl::Span<const float>)> on_pcm);

  // Resets drainer state, underlying `input_source_`, and `resampler_`.
  void Reset();

  bool end_of_input() const { return end_of_input_; }
  int input_sample_rate_hz() const { return input_sample_rate_hz_; }
  int target_sample_rate_hz() const { return target_sample_rate_hz_; }

 private:
  AudioInputSourceDrainer(OmniSession::InputSource& input_source,
                          int target_sample_rate_hz);

  absl::Status HandleInputItem(
      OmniSession::Input item,
      absl::FunctionRef<absl::Status(absl::Span<const float>)> on_pcm);

  OmniSession::InputSource& input_source_;
  const int target_sample_rate_hz_;
  int input_sample_rate_hz_;
  bool end_of_input_ = false;
  AudioResampler resampler_;
};

}  // namespace litert::omni::asr

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_SPEECH2TEXT_AUDIO_INPUT_SOURCE_DRAINER_H_
