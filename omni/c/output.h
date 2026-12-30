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

// Typed multimodal output handle, zero-copy buffer accessors, and serialized
// metadata protobuf accessors for LiteRT-Omni sessions.

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_C_OUTPUT_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_C_OUTPUT_H_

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

// Variant tag of a `LiteRtOmniOutput`.
//
// New variants may be appended in future versions. Callers switching on this
// enum SHOULD include a `default:` branch to handle unrecognized values
// gracefully.
//
// Added in version 0.1.0.
typedef enum LiteRtOmniOutputType {
  kLiteRtOmniOutputTypeEndOfOutput = 0,
  kLiteRtOmniOutputTypeEndOfOutputTurn = 1,
  kLiteRtOmniOutputTypeText = 2,
  kLiteRtOmniOutputTypeAudio = 3,
  kLiteRtOmniOutputTypeImage = 4,
} LiteRtOmniOutputType;

// Opaque handle for a multimodal session output item.
// Release owned outputs with `litert_omni_output_delete` (do NOT delete
// borrowed outputs obtained from `litert_omni_stream_chunk_get_output`).
//
// Added in version 0.1.0.
typedef struct LiteRtOmniOutput LiteRtOmniOutput;

// Returns the variant type of `output`.
//
// @param output The output handle.
// @param out_type On success, receives the output variant type; untouched on
//   failure.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if `output` or `out_type` is NULL.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_output_get_type(
    const LiteRtOmniOutput* output, LiteRtOmniOutputType* out_type);

// Returns the confirmed and unconfirmed UTF-8 text strings from a
// `kLiteRtOmniOutputTypeText` output.
//
// The returned pointers are null-terminated UTF-8 C strings borrowed from
// `output` (consistent with LiteRT-LM's C API; embedded NUL bytes, if any,
// terminate the C string).
//
// @param output The output handle.
// @param out_confirmed_text On success, receives the confirmed UTF-8 text
//   string borrowed from `output`. Set to NULL on failure whenever non-NULL.
// @param out_unconfirmed_text On success, receives the unconfirmed hypothesis
//   UTF-8 text string borrowed from `output`. Set to NULL on failure whenever
//   non-NULL.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if any argument is NULL or `output` is not a text output.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_output_get_text(
    const LiteRtOmniOutput* output, const char** out_confirmed_text,
    const char** out_unconfirmed_text);

// Returns the mono float32 PCM sample buffer (normalized to `[-1.0, 1.0]`),
// sample count, and serialized `litert.lm.proto.OmniAudioOutputMetadata`
// protobuf from a `kLiteRtOmniOutputTypeAudio` output.
//
// @param output The output handle.
// @param out_samples On success, receives a borrowed pointer to the float32
//   sample array (or NULL if the audio output contains 0 samples). Set to NULL
//   on failure whenever non-NULL.
// @param out_num_samples On success, receives the number of float32 samples;
//   untouched on failure.
// @param out_metadata_proto On success, receives a borrowed pointer to the
//   serialized `OmniAudioOutputMetadata` bytes (valid while `output` is alive).
//   Set to NULL on failure whenever non-NULL.
// @param out_metadata_proto_size On success, receives the byte length of
//   `*out_metadata_proto`; untouched on failure.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if any argument is NULL or `output` is not an audio output.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_output_get_audio(
    const LiteRtOmniOutput* output, const float** out_samples,
    size_t* out_num_samples, const uint8_t** out_metadata_proto,
    size_t* out_metadata_proto_size);

// Returns the row-major interleaved RGB888 pixel byte buffer
// (`height x width x channels`), byte length, and serialized
// `litert.lm.proto.OmniImageOutputMetadata` protobuf from a
// `kLiteRtOmniOutputTypeImage` output.
//
// @param output The output handle.
// @param out_data On success, receives a borrowed pointer to the byte array
//   (or NULL if the image output contains 0 bytes). Set to NULL on failure
//   whenever non-NULL.
// @param out_num_bytes On success, receives the byte length of `*out_data`;
//   untouched on failure.
// @param out_metadata_proto On success, receives a borrowed pointer to the
//   serialized `OmniImageOutputMetadata` bytes (valid while `output` is alive).
//   Set to NULL on failure whenever non-NULL.
// @param out_metadata_proto_size On success, receives the byte length of
//   `*out_metadata_proto`; untouched on failure.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if any argument is NULL or `output` is not an image output.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_output_get_image(
    const LiteRtOmniOutput* output, const uint8_t** out_data,
    size_t* out_num_bytes, const uint8_t** out_metadata_proto,
    size_t* out_metadata_proto_size);

// Destroys an owned `LiteRtOmniOutput`. Safe to call with NULL.
//
// Do NOT call this on a borrowed `LiteRtOmniOutput` returned by
// `litert_omni_stream_chunk_get_output`.
//
// @param output The output to destroy.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
void litert_omni_output_delete(LiteRtOmniOutput* output);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_C_OUTPUT_H_
