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

#include "omni/c/input_source.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "omni/base/io_types.h"
#include "omni/c/error_reporter.h"
#include "omni/c/error_reporter_internal.h"
#include "omni/c/omni_c_internal.h"
#include "omni/omni_session.h"
#include "runtime/proto/omni_io.pb.h"

namespace {

using ::litert::omni::PushInputSource;
using ::litert::omni::c::ParseProtoBytes;
using ::litert::omni::c::ReturnError;
using ::litert::omni::c::ValidatePositiveInt32;

absl::StatusOr<PushInputSource*> RequireLiveSource(
    LiteRtOmniInputSource* source) {
  if (source->owned_source != nullptr) {
    return source->owned_source.get();
  }
  // Only check `expired()` — NEVER `.lock()` `bound_session`, so
  // `LiteRtOmniSession` remains the sole strong owner of `OmniSession`.
  if (source->bound_session.expired() || source->source == nullptr) {
    return absl::FailedPreconditionError(
        "InputSource is no longer attached to a valid session.");
  }
  return source->source;
}

}  // namespace

extern "C" {

LiteRtOmniStatusCode litert_omni_input_source_create(
    LiteRtOmniInputSource** out_source) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_source);
  *out_source = nullptr;
  auto owned = std::make_unique<PushInputSource>();
  PushInputSource* raw = owned.get();
  *out_source = new LiteRtOmniInputSource{std::move(owned), raw};
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_input_source_push_text(
    LiteRtOmniInputSource* source, const char* text, size_t text_len) {
  LITERT_OMNI_C_RETURN_IF_NULL(source);
  if (text == nullptr && text_len > 0) {
    return ReturnError(absl::StatusCode::kInvalidArgument,
                       "text must not be NULL when text_len > 0.");
  }
  litert::omni::TextInput payload;
  if (text_len > payload.text.max_size()) {
    return ReturnError(absl::StatusCode::kOutOfRange,
                       "text_len exceeds container capacity.");
  }
  LITERT_OMNI_C_ASSIGN_OR_RETURN(PushInputSource * live,
                                 RequireLiveSource(source));
  if (text_len > 0) {
    payload.text.assign(text, text_len);
  }
  LITERT_OMNI_C_RETURN_IF_ERROR(live->PushInput(std::move(payload)));
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_input_source_push_audio_metadata(
    LiteRtOmniInputSource* source, const uint8_t* metadata_proto,
    size_t metadata_proto_size) {
  LITERT_OMNI_C_RETURN_IF_NULL(source);
  LITERT_OMNI_C_ASSIGN_OR_RETURN(
      litert::lm::proto::OmniAudioInputMetadata proto,
      ParseProtoBytes<litert::lm::proto::OmniAudioInputMetadata>(
          metadata_proto, metadata_proto_size, "metadata_proto"));

  litert::omni::AudioInputMetadata payload;
  if (proto.has_sample_rate_hz()) {
    if (LiteRtOmniStatusCode s =
            ValidatePositiveInt32(proto.sample_rate_hz(), "sample_rate_hz");
        s != kLiteRtOmniStatusOk) {
      return s;
    }
    payload.sample_rate_hz = static_cast<int>(proto.sample_rate_hz());
  }
  if (proto.has_num_channels()) {
    if (LiteRtOmniStatusCode s =
            ValidatePositiveInt32(proto.num_channels(), "num_channels");
        s != kLiteRtOmniStatusOk) {
      return s;
    }
    payload.num_channels = static_cast<int>(proto.num_channels());
  }
  LITERT_OMNI_C_ASSIGN_OR_RETURN(PushInputSource * live,
                                 RequireLiveSource(source));
  LITERT_OMNI_C_RETURN_IF_ERROR(live->PushInput(payload));
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_input_source_push_audio(
    LiteRtOmniInputSource* source, const float* pcm_samples,
    size_t num_samples) {
  LITERT_OMNI_C_RETURN_IF_NULL(source);
  if (pcm_samples == nullptr && num_samples > 0) {
    return ReturnError(absl::StatusCode::kInvalidArgument,
                       "pcm_samples must not be NULL when num_samples > 0.");
  }
  litert::omni::AudioInput payload;
  if (num_samples > payload.pcm_samples.max_size()) {
    return ReturnError(absl::StatusCode::kOutOfRange,
                       "num_samples exceeds container capacity.");
  }
  LITERT_OMNI_C_ASSIGN_OR_RETURN(PushInputSource * live,
                                 RequireLiveSource(source));
  if (num_samples > 0) {
    payload.pcm_samples.assign(pcm_samples, pcm_samples + num_samples);
  }
  LITERT_OMNI_C_RETURN_IF_ERROR(live->PushInput(std::move(payload)));
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_input_source_push_image(
    LiteRtOmniInputSource* source, const uint8_t* image_bytes, size_t num_bytes,
    const uint8_t* metadata_proto, size_t metadata_proto_size) {
  LITERT_OMNI_C_RETURN_IF_NULL(source);
  LITERT_OMNI_C_RETURN_IF_NULL(image_bytes);
  if (num_bytes == 0) {
    return ReturnError(absl::StatusCode::kInvalidArgument,
                       "image num_bytes must be > 0.");
  }
  LITERT_OMNI_C_ASSIGN_OR_RETURN(
      litert::lm::proto::OmniImageInputMetadata proto,
      ParseProtoBytes<litert::lm::proto::OmniImageInputMetadata>(
          metadata_proto, metadata_proto_size, "metadata_proto"));

  const int32_t width = proto.has_width() ? proto.width() : 0;
  const int32_t height = proto.has_height() ? proto.height() : 0;
  if (width < 0 || height < 0) {
    return ReturnError(
        absl::StatusCode::kInvalidArgument,
        absl::StrFormat("Image dimensions must be >= 0, got %dx%d.", width,
                        height));
  }
  if (proto.has_channels() && proto.channels() <= 0) {
    return ReturnError(absl::StatusCode::kInvalidArgument,
                       absl::StrFormat("Image channels must be > 0, got %d.",
                                       proto.channels()));
  }
  if ((width > 0) != (height > 0)) {
    return ReturnError(
        absl::StatusCode::kInvalidArgument,
        "Image width and height must both be 0 (encoded bytes) or both be > 0 "
        "(raw pixels).");
  }

  litert::omni::ImageInput payload;
  if (num_bytes > payload.image_bytes.max_size()) {
    return ReturnError(absl::StatusCode::kOutOfRange,
                       "Image num_bytes exceeds container capacity.");
  }

  const int32_t channels = proto.has_channels() ? proto.channels() : 3;
  if (width > 0) {
    const size_t w = static_cast<size_t>(width);
    const size_t h = static_cast<size_t>(height);
    const size_t c = static_cast<size_t>(channels);
    if (w > std::numeric_limits<size_t>::max() / h ||
        w * h > std::numeric_limits<size_t>::max() / c) {
      return ReturnError(absl::StatusCode::kOutOfRange,
                         "Image dimensions overflow size_t.");
    }
    const size_t expected_bytes = w * h * c;
    if (expected_bytes > payload.image_bytes.max_size()) {
      return ReturnError(absl::StatusCode::kOutOfRange,
                         "Raw image size exceeds container capacity.");
    }
    if (num_bytes != expected_bytes) {
      return ReturnError(
          absl::StatusCode::kInvalidArgument,
          absl::StrFormat("Raw image num_bytes (%zu) does not match "
                          "width * height * channels (%zu).",
                          num_bytes, expected_bytes));
    }
  }

  LITERT_OMNI_C_ASSIGN_OR_RETURN(PushInputSource * live,
                                 RequireLiveSource(source));
  payload.image_bytes.assign(image_bytes, image_bytes + num_bytes);
  payload.width = static_cast<int>(width);
  payload.height = static_cast<int>(height);
  payload.channels = static_cast<int>(channels);
  LITERT_OMNI_C_RETURN_IF_ERROR(live->PushInput(std::move(payload)));
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_input_source_push_image_gen_metadata(
    LiteRtOmniInputSource* source, const uint8_t* metadata_proto,
    size_t metadata_proto_size) {
  LITERT_OMNI_C_RETURN_IF_NULL(source);
  LITERT_OMNI_C_ASSIGN_OR_RETURN(
      litert::lm::proto::OmniImageGenInputMetadata proto,
      ParseProtoBytes<litert::lm::proto::OmniImageGenInputMetadata>(
          metadata_proto, metadata_proto_size, "metadata_proto"));

  litert::omni::ImageGenInputMetadata payload;
  if (proto.has_width()) {
    if (LiteRtOmniStatusCode s = ValidatePositiveInt32(proto.width(), "width");
        s != kLiteRtOmniStatusOk) {
      return s;
    }
    payload.width = static_cast<int>(proto.width());
  }
  if (proto.has_height()) {
    if (LiteRtOmniStatusCode s =
            ValidatePositiveInt32(proto.height(), "height");
        s != kLiteRtOmniStatusOk) {
      return s;
    }
    payload.height = static_cast<int>(proto.height());
  }
  if (proto.has_num_inference_steps()) {
    if (LiteRtOmniStatusCode s = ValidatePositiveInt32(
            proto.num_inference_steps(), "num_inference_steps");
        s != kLiteRtOmniStatusOk) {
      return s;
    }
    payload.num_inference_steps = static_cast<int>(proto.num_inference_steps());
  }
  if (proto.has_seed()) {
    if (proto.seed() < 0) {
      return ReturnError(
          absl::StatusCode::kInvalidArgument,
          absl::StrFormat("seed must be >= 0, got %d.", proto.seed()));
    }
    payload.seed = static_cast<uint64_t>(proto.seed());
    payload.has_explicit_seed = true;
  }
  LITERT_OMNI_C_ASSIGN_OR_RETURN(PushInputSource * live,
                                 RequireLiveSource(source));
  LITERT_OMNI_C_RETURN_IF_ERROR(live->PushInput(payload));
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_input_source_push_end_of_input_turn(
    LiteRtOmniInputSource* source) {
  LITERT_OMNI_C_RETURN_IF_NULL(source);
  LITERT_OMNI_C_ASSIGN_OR_RETURN(PushInputSource * live,
                                 RequireLiveSource(source));
  LITERT_OMNI_C_RETURN_IF_ERROR(
      live->PushInput(litert::omni::EndOfInputTurn{}));
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_input_source_push_end_of_input(
    LiteRtOmniInputSource* source) {
  LITERT_OMNI_C_RETURN_IF_NULL(source);
  LITERT_OMNI_C_ASSIGN_OR_RETURN(PushInputSource * live,
                                 RequireLiveSource(source));
  live->Finish();
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_input_source_reset(
    LiteRtOmniInputSource* source) {
  LITERT_OMNI_C_RETURN_IF_NULL(source);
  LITERT_OMNI_C_ASSIGN_OR_RETURN(PushInputSource * live,
                                 RequireLiveSource(source));
  live->Reset();
  return kLiteRtOmniStatusOk;
}

void litert_omni_input_source_delete(LiteRtOmniInputSource* source) {
  delete source;
}

}  // extern "C"
