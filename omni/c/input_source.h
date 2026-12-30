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

// Push-based multimodal input source API for feeding text, audio, image, and
// control sentinels into a LiteRT-Omni session.

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_C_INPUT_SOURCE_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_C_INPUT_SOURCE_H_

#include <stddef.h>
#include <stdint.h>

#if defined(__APPLE__)
#include "api_export.h"      // NOLINT
#include "error_reporter.h"  // NOLINT
#else
#include "omni/c/api_export.h"
#include "omni/c/error_reporter.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle for a push-based multimodal input source.
// Release with `litert_omni_input_source_delete`.
//
// Added in version 0.1.0.
typedef struct LiteRtOmniInputSource LiteRtOmniInputSource;

// Creates a push-based multimodal input source wrapping C++
// `litert::omni::PushInputSource`.
//
// When used with `litert_omni_session_process_async`, push all inputs before
// calling `litert_omni_session_process_async` (pushing during `process_async`
// races with empty-queue end-of-stream). A `LiteRtOmniInputSource` and its
// bound `LiteRtOmniSession` form a single synchronization domain (calls on
// either handle must be on the same thread or externally synchronized together,
// and `litert_omni_input_source_*` must NOT be called from inside
// `LiteRtOmniStreamCallback`). Calling `push_*` or `reset` on `*out_source`
// after deleting the `LiteRtOmniSession` bound to it safely returns
// `kLiteRtOmniStatusFailedPrecondition`.
//
// @param out_source On success, receives the created input source, owned by the
//   caller; release with `litert_omni_input_source_delete`. Set to NULL on
//   failure.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if `out_source` is NULL.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_input_source_create(
    LiteRtOmniInputSource** out_source);

// Pushes a UTF-8 text input payload into `source`.
//
// @param source The input source handle.
// @param text Pointer to UTF-8 bytes (may be NULL only when `text_len == 0`).
// @param text_len Length of `text` in bytes.
// @return kLiteRtOmniStatusOk on success, kLiteRtOmniStatusInvalidArgument if
//   `source` is NULL or `text` is NULL while `text_len > 0`,
//   kLiteRtOmniStatusOutOfRange if `text_len` exceeds container capacity, or
//   kLiteRtOmniStatusFailedPrecondition if the bound session has been deleted
//   or binding `source` to a session previously failed.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_input_source_push_text(
    LiteRtOmniInputSource* source, const char* text, size_t text_len);

// Pushes audio stream metadata applied to subsequent audio chunks.
//
// `metadata_proto` is a serialized `litert.lm.proto.OmniAudioInputMetadata`
// message. Passing `metadata_proto_size == 0` (with NULL or non-NULL pointer)
// uses runtime defaults (`sample_rate_hz = 16000`, `num_channels = 1`). Unset
// fields retain their defaults; present fields must be strictly positive.
//
// @param source The input source handle.
// @param metadata_proto Pointer to serialized `OmniAudioInputMetadata` bytes
//   (may be NULL only when `metadata_proto_size == 0`).
// @param metadata_proto_size Byte length of `metadata_proto`.
// @return kLiteRtOmniStatusOk on success, kLiteRtOmniStatusInvalidArgument if
//   `source` is NULL, `metadata_proto` is NULL with non-zero size, parsing
//   fails, or any present field is `<= 0`, kLiteRtOmniStatusOutOfRange if
//   `metadata_proto_size` exceeds `INT_MAX`, or
//   kLiteRtOmniStatusFailedPrecondition if the bound session has been deleted
//   or binding `source` to a session previously failed.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_input_source_push_audio_metadata(
    LiteRtOmniInputSource* source, const uint8_t* metadata_proto,
    size_t metadata_proto_size);

// Pushes float32 PCM audio samples into `source`.
//
// Samples are expected to be normalized to `[-1.0, 1.0]` and interleaved by
// frame across channels when `num_channels > 1`.
//
// @param source The input source handle.
// @param pcm_samples Pointer to float32 PCM samples (may be NULL only when
//   `num_samples == 0`).
// @param num_samples Number of float32 samples.
// @return kLiteRtOmniStatusOk on success, kLiteRtOmniStatusInvalidArgument if
//   `source` is NULL or `pcm_samples` is NULL while `num_samples > 0`,
//   kLiteRtOmniStatusOutOfRange if `num_samples` exceeds container capacity, or
//   kLiteRtOmniStatusFailedPrecondition if the bound session has been deleted
//   or binding `source` to a session previously failed.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_input_source_push_audio(
    LiteRtOmniInputSource* source, const float* pcm_samples,
    size_t num_samples);

// Pushes an encoded image (e.g., PNG/JPEG) or row-major interleaved raw pixel
// buffer (`height x width x channels`, `channels == 3` for standard RGB888)
// into `source`.
//
// `metadata_proto` is an optional serialized
// `litert.lm.proto.OmniImageInputMetadata` message. Passing
// `metadata_proto_size == 0` (or leaving `width` and `height` unset/0) treats
// `image_bytes` as encoded image bytes (`width = 0`, `height = 0`,
// `channels = 3`). When `width > 0` and `height > 0`, `image_bytes` must hold
// exactly `width * height * channels` bytes (defaulting `channels = 3` when
// unset).
//
// @param source The input source handle.
// @param image_bytes Non-NULL pointer to image payload bytes (copied by value).
// @param num_bytes Positive byte length of `image_bytes` (`> 0`).
// @param metadata_proto Pointer to serialized `OmniImageInputMetadata` bytes
//   (may be NULL only when `metadata_proto_size == 0`).
// @param metadata_proto_size Byte length of `metadata_proto`.
// @return kLiteRtOmniStatusOk on success, kLiteRtOmniStatusInvalidArgument if
//   `source` or `image_bytes` is NULL, `num_bytes == 0`, `metadata_proto` is
//   invalid, dimensions/channels are invalid, or raw `num_bytes` does not match
//   `width * height * channels`, kLiteRtOmniStatusOutOfRange if
//   `metadata_proto_size > INT_MAX`, `w * h * c` overflows `size_t`, or
//   `num_bytes` exceeds container capacity, or
//   kLiteRtOmniStatusFailedPrecondition if the bound session has been deleted
//   or binding `source` to a session previously failed.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_input_source_push_image(
    LiteRtOmniInputSource* source, const uint8_t* image_bytes, size_t num_bytes,
    const uint8_t* metadata_proto, size_t metadata_proto_size);

// Pushes image generation metadata applied to subsequent text prompts.
//
// `metadata_proto` is a serialized `litert.lm.proto.OmniImageGenInputMetadata`
// message. Passing `metadata_proto_size == 0` (with NULL or non-NULL pointer)
// uses runtime defaults (`width = 512`, `height = 512`,
// `num_inference_steps = 4`, `seed = 42`). Present `width`, `height`, and
// `num_inference_steps` must be `> 0`; present `seed` must be `>= 0`.
//
// @param source The input source handle.
// @param metadata_proto Pointer to serialized `OmniImageGenInputMetadata` bytes
//   (may be NULL only when `metadata_proto_size == 0`).
// @param metadata_proto_size Byte length of `metadata_proto`.
// @return kLiteRtOmniStatusOk on success, kLiteRtOmniStatusInvalidArgument if
//   `source` is NULL, `metadata_proto` is NULL with non-zero size, parsing
//   fails, or any present field is invalid, kLiteRtOmniStatusOutOfRange if
//   `metadata_proto_size` exceeds `INT_MAX`, or
//   kLiteRtOmniStatusFailedPrecondition if the bound session has been deleted
//   or binding `source` to a session previously failed.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_input_source_push_image_gen_metadata(
    LiteRtOmniInputSource* source, const uint8_t* metadata_proto,
    size_t metadata_proto_size);

// Pushes an end-of-turn sentinel for multi-turn conversational sessions.
//
// @param source The input source handle.
// @return kLiteRtOmniStatusOk on success, kLiteRtOmniStatusInvalidArgument if
//   `source` is NULL, or kLiteRtOmniStatusFailedPrecondition if the bound
//   session has been deleted or binding `source` to a session previously
//   failed.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_input_source_push_end_of_input_turn(
    LiteRtOmniInputSource* source);

// Pushes an end-of-input sentinel via `PushInputSource::Finish()` signaling
// that no further inputs will arrive for the current stream.
//
// Any subsequent `litert_omni_input_source_push_*` calls are queued into the
// underlying `PushInputSource` (not rejected) until reset, though downstream
// stages stop consuming once they reach `EndOfInput`.
//
// @param source The input source handle.
// @return kLiteRtOmniStatusOk on success, kLiteRtOmniStatusInvalidArgument if
//   `source` is NULL, or kLiteRtOmniStatusFailedPrecondition if the bound
//   session has been deleted or binding `source` to a session previously
//   failed.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_input_source_push_end_of_input(
    LiteRtOmniInputSource* source);

// Clears queued inputs on `source` only via `PushInputSource::Reset()`.
//
// Does NOT reset internal pipeline or model stage state on the bound session;
// call `litert_omni_session_reset` to reset the full session for a fresh
// stream.
//
// @param source The input source handle.
// @return kLiteRtOmniStatusOk on success, kLiteRtOmniStatusInvalidArgument if
//   `source` is NULL, or kLiteRtOmniStatusFailedPrecondition if the bound
//   session has been deleted or binding `source` to a session previously
//   failed.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_input_source_reset(
    LiteRtOmniInputSource* source);

// Destroys a `LiteRtOmniInputSource`. Safe to call with NULL and safe to call
// either before or after deleting the session bound to it.
//
// @param source The input source to destroy.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
void litert_omni_input_source_delete(LiteRtOmniInputSource* source);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_C_INPUT_SOURCE_H_
