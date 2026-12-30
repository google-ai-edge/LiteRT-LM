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

// LiteRT-Omni engine lifecycle and session creation C99 API.

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_C_ENGINE_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_C_ENGINE_H_

#include <stddef.h>
#include <stdint.h>

#if defined(__APPLE__)
#include "api_export.h"      // NOLINT
#include "error_reporter.h"  // NOLINT
#include "input_source.h"    // NOLINT
#include "session.h"         // NOLINT
#else
#include "omni/c/api_export.h"
#include "omni/c/error_reporter.h"
#include "omni/c/input_source.h"
#include "omni/c/session.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

// See `api.h` for the threading model and canonical C99 usage examples.

// Opaque handle for a LiteRT-Omni engine.
// Release with `litert_omni_engine_delete`.
//
// Added in version 0.1.0.
typedef struct LiteRtOmniEngine LiteRtOmniEngine;

// Creates a LiteRT-Omni engine, mirroring C++
// `OmniEngine::Create(model_name, settings, session_config, metadata)`.
//
// When `model_name` is NULL or empty and `settings.model_path` is set, the
// model name is inferred from `settings.model_path` via
// `OmniRegistry::FindModelNameForPath`.
//
// The optional `session_config_proto` and `metadata_proto` arguments carry
// serialized `google.protobuf.Any` messages unpacking the 4 standard Omni task
// families (`Speech2Text`, `Text2Speech`, `Text2Image`, `Any2Any`). Custom
// out-of-tree models attach custom metadata inside the respective
// `*_model_type.custom_model` (`google.protobuf.Any`) field, which is
// preserved opaquely.
//
// @param model_name Optional null-terminated UTF-8 registered model name (may
//   be NULL or empty if `settings.model_path` identifies a registered model).
// @param settings_proto Optional pointer to serialized
//   `litert.lm.proto.OmniEngineSettings` bytes (may be NULL only when
//   `settings_proto_size == 0`, which uses default C++ runtime settings).
// @param settings_proto_size Byte length of `settings_proto`.
// @param session_config_proto Optional pointer to serialized
//   `google.protobuf.Any` bytes carrying a task session config (may be NULL
//   only when `session_config_proto_size == 0`, meaning no override).
// @param session_config_proto_size Byte length of `session_config_proto`.
// @param metadata_proto Optional pointer to serialized `google.protobuf.Any`
//   bytes carrying a task metadata override (may be NULL only when
//   `metadata_proto_size == 0`, meaning no override).
// @param metadata_proto_size Byte length of `metadata_proto`.
// @param out_engine On success, receives the created engine, owned by the
//   caller; release with `litert_omni_engine_delete`. Set to NULL on failure.
// @return kLiteRtOmniStatusOk on success, kLiteRtOmniStatusInvalidArgument if
//   `out_engine` is NULL, any proto pointer is NULL with non-zero size,
//   parsing fails, enum/numeric fields or `Any` payloads are invalid, or
//   neither `model_name` nor `settings.model_path` is set,
//   kLiteRtOmniStatusOutOfRange if any proto size exceeds `INT_MAX`,
//   kLiteRtOmniStatusNotFound if no matching model is registered, or the
//   underlying runtime error code.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_engine_create(
    const char* model_name, const uint8_t* settings_proto,
    size_t settings_proto_size, const uint8_t* session_config_proto,
    size_t session_config_proto_size, const uint8_t* metadata_proto,
    size_t metadata_proto_size, LiteRtOmniEngine** out_engine);

// Returns the resolved model name of an engine.
//
// @param engine The engine handle.
// @param out_model_name On success, receives a null-terminated UTF-8 string
//   borrowed from `engine` (valid until `litert_omni_engine_delete(engine)`).
//   Set to NULL on failure.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if `engine` or `out_model_name` is NULL.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_engine_get_model_name(
    const LiteRtOmniEngine* engine, const char** out_model_name);

// Creates a new `LiteRtOmniSession` bound to `input_source`.
//
// Each `LiteRtOmniInputSource` may be passed to `create_session` at most once:
// the underlying source stage is consumed even if session creation fails
// (subsequent pushes on `input_source` return
// `kLiteRtOmniStatusFailedPrecondition`, and `input_source` cannot be rebound).
// Some model factories (for example, TTS, image generation, and any-to-any
// models) enforce a one-live-session-per-engine lease and fail if a second
// concurrent session is created while one is still alive, whereas others (such
// as ASR models) allow multiple sessions on one engine that share worker
// threads and must not run concurrent async processing; callers should check
// the returned status code.
//
// Callers remain responsible for deleting `engine`, `input_source`, and
// `*out_session`, which may be deleted in any order; pushing to or resetting
// `input_source` after deleting `*out_session` safely returns
// `kLiteRtOmniStatusFailedPrecondition`.
//
// @param engine The engine handle.
// @param input_source The input source to bind to the new session.
// @param out_session On success, receives the created session, owned by the
//   caller; release with `litert_omni_session_delete`. Set to NULL on failure.
// @return kLiteRtOmniStatusOk on success, kLiteRtOmniStatusInvalidArgument if
//   any argument is NULL, kLiteRtOmniStatusFailedPrecondition if `input_source`
//   was already bound/consumed, or the underlying session creation error code.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_engine_create_session(
    LiteRtOmniEngine* engine, LiteRtOmniInputSource* input_source,
    LiteRtOmniSession** out_session);

// Destroys a `LiteRtOmniEngine`. Safe to call with NULL.
//
// May be called before or after deleting sessions created from this engine;
// existing sessions retain an internal reference to the engine until destroyed.
//
// @param engine The engine to destroy.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
void litert_omni_engine_delete(LiteRtOmniEngine* engine);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_C_ENGINE_H_
