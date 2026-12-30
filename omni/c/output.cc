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

#include "omni/c/output.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>

#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "omni/base/io_types.h"
#include "omni/c/error_reporter.h"
#include "omni/c/error_reporter_internal.h"
#include "omni/c/omni_c_internal.h"
#include "runtime/proto/omni_io.pb.h"

namespace litert::omni::c {

LiteRtOmniOutput MakeOmniOutput(litert::omni::Output output) {
  std::string serialized_metadata;
  if (const auto* audio = std::get_if<litert::omni::AudioOutput>(&output)) {
    litert::lm::proto::OmniAudioOutputMetadata meta;
    meta.set_sample_rate_hz(static_cast<int32_t>(audio->sample_rate_hz));
    meta.set_num_samples(static_cast<uint64_t>(audio->pcm_samples.size()));
    ABSL_CHECK(meta.SerializeToString(&serialized_metadata));
  } else if (const auto* image =
                 std::get_if<litert::omni::ImageOutput>(&output)) {
    litert::lm::proto::OmniImageOutputMetadata meta;
    meta.set_width(static_cast<int32_t>(image->width));
    meta.set_height(static_cast<int32_t>(image->height));
    meta.set_channels(static_cast<int32_t>(image->channels));
    meta.set_num_bytes(static_cast<uint64_t>(image->rgb_data.size()));
    ABSL_CHECK(meta.SerializeToString(&serialized_metadata));
  }
  return LiteRtOmniOutput{std::move(output), std::move(serialized_metadata)};
}

}  // namespace litert::omni::c

namespace {

using ::litert::omni::c::ReturnError;

}  // namespace

extern "C" {

LiteRtOmniStatusCode litert_omni_output_get_type(
    const LiteRtOmniOutput* output, LiteRtOmniOutputType* out_type) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_type);
  LITERT_OMNI_C_RETURN_IF_NULL(output);
  if (std::holds_alternative<litert::omni::EndOfOutput>(output->output)) {
    *out_type = kLiteRtOmniOutputTypeEndOfOutput;
  } else if (std::holds_alternative<litert::omni::EndOfOutputTurn>(
                 output->output)) {
    *out_type = kLiteRtOmniOutputTypeEndOfOutputTurn;
  } else if (std::holds_alternative<litert::omni::TextOutput>(output->output)) {
    *out_type = kLiteRtOmniOutputTypeText;
  } else if (std::holds_alternative<litert::omni::AudioOutput>(
                 output->output)) {
    *out_type = kLiteRtOmniOutputTypeAudio;
  } else if (std::holds_alternative<litert::omni::ImageOutput>(
                 output->output)) {
    *out_type = kLiteRtOmniOutputTypeImage;
  } else {
    return ReturnError(absl::StatusCode::kInternal,
                       "Unknown LiteRtOmniOutput variant.");
  }
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_output_get_text(
    const LiteRtOmniOutput* output, const char** out_confirmed_text,
    const char** out_unconfirmed_text) {
  if (out_confirmed_text != nullptr) {
    *out_confirmed_text = nullptr;
  }
  if (out_unconfirmed_text != nullptr) {
    *out_unconfirmed_text = nullptr;
  }
  LITERT_OMNI_C_RETURN_IF_NULL(out_confirmed_text);
  LITERT_OMNI_C_RETURN_IF_NULL(out_unconfirmed_text);
  LITERT_OMNI_C_RETURN_IF_NULL(output);
  const auto* text = std::get_if<litert::omni::TextOutput>(&output->output);
  if (text == nullptr) {
    return ReturnError(absl::StatusCode::kInvalidArgument,
                       "Output does not hold TextOutput.");
  }
  *out_confirmed_text = text->confirmed_text.c_str();
  *out_unconfirmed_text = text->unconfirmed_text.c_str();
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_output_get_audio(
    const LiteRtOmniOutput* output, const float** out_samples,
    size_t* out_num_samples, const uint8_t** out_metadata_proto,
    size_t* out_metadata_proto_size) {
  if (out_samples != nullptr) {
    *out_samples = nullptr;
  }
  if (out_metadata_proto != nullptr) {
    *out_metadata_proto = nullptr;
  }
  LITERT_OMNI_C_RETURN_IF_NULL(out_samples);
  LITERT_OMNI_C_RETURN_IF_NULL(out_num_samples);
  LITERT_OMNI_C_RETURN_IF_NULL(out_metadata_proto);
  LITERT_OMNI_C_RETURN_IF_NULL(out_metadata_proto_size);
  LITERT_OMNI_C_RETURN_IF_NULL(output);
  const auto* audio = std::get_if<litert::omni::AudioOutput>(&output->output);
  if (audio == nullptr) {
    return ReturnError(absl::StatusCode::kInvalidArgument,
                       "Output does not hold AudioOutput.");
  }
  *out_samples =
      audio->pcm_samples.empty() ? nullptr : audio->pcm_samples.data();
  *out_num_samples = audio->pcm_samples.size();
  *out_metadata_proto = output->serialized_metadata.empty()
                            ? nullptr
                            : reinterpret_cast<const uint8_t*>(
                                  output->serialized_metadata.data());
  *out_metadata_proto_size = output->serialized_metadata.size();
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_output_get_image(
    const LiteRtOmniOutput* output, const uint8_t** out_data,
    size_t* out_num_bytes, const uint8_t** out_metadata_proto,
    size_t* out_metadata_proto_size) {
  if (out_data != nullptr) {
    *out_data = nullptr;
  }
  if (out_metadata_proto != nullptr) {
    *out_metadata_proto = nullptr;
  }
  LITERT_OMNI_C_RETURN_IF_NULL(out_data);
  LITERT_OMNI_C_RETURN_IF_NULL(out_num_bytes);
  LITERT_OMNI_C_RETURN_IF_NULL(out_metadata_proto);
  LITERT_OMNI_C_RETURN_IF_NULL(out_metadata_proto_size);
  LITERT_OMNI_C_RETURN_IF_NULL(output);
  const auto* image = std::get_if<litert::omni::ImageOutput>(&output->output);
  if (image == nullptr) {
    return ReturnError(absl::StatusCode::kInvalidArgument,
                       "Output does not hold ImageOutput.");
  }
  *out_data = image->rgb_data.empty() ? nullptr : image->rgb_data.data();
  *out_num_bytes = image->rgb_data.size();
  *out_metadata_proto = output->serialized_metadata.empty()
                            ? nullptr
                            : reinterpret_cast<const uint8_t*>(
                                  output->serialized_metadata.data());
  *out_metadata_proto_size = output->serialized_metadata.size();
  return kLiteRtOmniStatusOk;
}

void litert_omni_output_delete(LiteRtOmniOutput* output) { delete output; }

}  // extern "C"
