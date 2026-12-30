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

// Synchronous and asynchronous streaming inference session API for
// LiteRT-Omni.

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_C_SESSION_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_C_SESSION_H_

#include <stdbool.h>

#if defined(__APPLE__)
#include "api_export.h"      // NOLINT
#include "error_reporter.h"  // NOLINT
#include "output.h"          // NOLINT
#else
#include "omni/c/api_export.h"
#include "omni/c/error_reporter.h"
#include "omni/c/output.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle for a LiteRT-Omni inference session.
// Release with `litert_omni_session_delete`.
//
// Added in version 0.1.0.
typedef struct LiteRtOmniSession LiteRtOmniSession;

// Opaque handle for a single streaming callback event.
// Valid ONLY for the duration of the `LiteRtOmniStreamCallback` invocation.
//
// Added in version 0.1.0.
typedef struct LiteRtOmniStreamChunk LiteRtOmniStreamChunk;

// Callback invoked for each output chunk and at most once with a final chunk
// during `litert_omni_session_process_async`.
//
// Mirrors C++ `OmniSession::ProcessAsync`: invocations run on internal worker
// threads without extra wrapper serialization, and a non-final output chunk
// already being drained on the scheduler loop may race with (or follow) a final
// error chunk reported from another pool thread. Callers must synchronize
// shared state in `callback_data`, keep `callback_data` alive until a
// subsequent `litert_omni_session_process_next`, `litert_omni_session_flush`,
// `litert_omni_session_reset`, or `litert_omni_session_delete` returns, return
// promptly, marshal work back to their own thread as needed, and MUST NOT call
// any C API functions on the engine, session, or bound input source
// (`litert_omni_input_source_*`). `chunk` (and any `LiteRtOmniOutput*` or error
// string retrieved from it) is valid ONLY for the duration of the callback
// invocation.
//
// Added in version 0.1.0.
typedef void (*LiteRtOmniStreamCallback)(void* callback_data,
                                         const LiteRtOmniStreamChunk* chunk);

// Returns the borrowed output carried by `chunk`, or NULL on terminal/error
// chunks.
//
// @param chunk The stream chunk handle.
// @param out_output On success, receives a borrowed `LiteRtOmniOutput*` valid
//   only during the callback (do NOT pass to `litert_omni_output_delete`), or
//   NULL if `chunk` carries no output. Set to NULL on failure.
// @return kLiteRtOmniStatusOk on success (including when no output is present),
//   or kLiteRtOmniStatusInvalidArgument if `chunk` or `out_output` is NULL.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_stream_chunk_get_output(
    const LiteRtOmniStreamChunk* chunk, const LiteRtOmniOutput** out_output);

// Returns whether `chunk` is the final chunk of the async stream.
//
// A `litert_omni_session_process_async` stream that runs to completion or
// encounters a runtime error emits at most one terminal chunk with
// `*out_is_final == true`. Stopping an active async stream early via
// `litert_omni_session_process_next`, `litert_omni_session_flush`,
// `litert_omni_session_reset`, or `litert_omni_session_delete` stops the
// underlying scheduler without emitting a synthetic cancelled chunk (an
// in-flight completion or error chunk may still arrive before stopping
// finishes).
//
// @param chunk The stream chunk handle.
// @param out_is_final On success, receives true if final, false otherwise;
//   untouched on failure.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if `chunk` or `out_is_final` is NULL.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_stream_chunk_is_final(
    const LiteRtOmniStreamChunk* chunk, bool* out_is_final);

// Returns the error message carried by `chunk`, or NULL when the chunk carries
// no error.
//
// @param chunk The stream chunk handle.
// @param out_error On success, receives a borrowed null-terminated UTF-8 string
//   valid only during the callback, or NULL if no error occurred. Set to NULL
//   on failure.
// @return kLiteRtOmniStatusOk on success (including when no error occurred), or
//   kLiteRtOmniStatusInvalidArgument if `chunk` or `out_error` is NULL.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_stream_chunk_get_error(
    const LiteRtOmniStreamChunk* chunk, const char** out_error);

// Returns the status code carried by `chunk` (`kLiteRtOmniStatusOk` when no
// error occurred, or the runtime error code on failure).
//
// @param chunk The stream chunk handle.
// @param out_status On success, receives the chunk's status code; untouched on
//   failure.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if `chunk` or `out_status` is NULL.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_stream_chunk_get_status_code(
    const LiteRtOmniStreamChunk* chunk, LiteRtOmniStatusCode* out_status);

// Synchronously advances the session pipeline and returns one output item.
//
// `kLiteRtOmniStatusNotFound` (more input needed) and
// `kLiteRtOmniStatusOutOfRange` (end-of-stream reached) are normal synchronous
// control-flow return codes; like all non-OK status returns, they also update
// the calling thread's last error message.
//
// If an async stream is currently active, this call blocks to stop the
// underlying async scheduler (waiting up to its bounded 3-second stop timeout
// for in-flight stages and callbacks to finish, aborting the process on
// timeout, and stopping async processing without emitting a synthetic cancelled
// chunk — an in-flight completion or error chunk may still arrive before
// stopping finishes) before running synchronously. MUST NOT be called from
// inside `LiteRtOmniStreamCallback`.
//
// @param session The session handle.
// @param out_output On success, receives the newly allocated output, owned by
//   the caller; release with `litert_omni_output_delete`. Set to NULL on
//   failure (including `NotFound` and `OutOfRange`).
// @return kLiteRtOmniStatusOk when an output is produced,
//   kLiteRtOmniStatusNotFound when more input is needed (or `flush` should be
//   called), kLiteRtOmniStatusOutOfRange when end-of-stream is reached,
//   kLiteRtOmniStatusInvalidArgument if `session` or `out_output` is NULL, or
//   the underlying runtime error code.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_session_process_next(
    LiteRtOmniSession* session, LiteRtOmniOutput** out_output);

// Starts asynchronous processing on `session`, delivering output chunks and at
// most one final chunk to `callback` via C++ `OmniSession::ProcessAsync`.
//
// Returns once scheduling begins (blocking briefly if draining a prior
// completed scheduler). Push all inputs into the bound `LiteRtOmniInputSource`
// before calling this function (pushing during `process_async` races with
// empty-queue end-of-stream). Errors occurring after scheduling starts are
// reported via the final chunk. `callback_data` must remain valid until a
// subsequent `litert_omni_session_process_next`, `litert_omni_session_flush`,
// `litert_omni_session_reset`, or `litert_omni_session_delete` returns. Call
// `litert_omni_session_reset` before starting another `process_async` stream if
// the model pipeline marks its input source finished on flush.
//
// MUST NOT be called from inside `LiteRtOmniStreamCallback`.
//
// @param session The session handle.
// @param callback Callback function invoked for each chunk and at stream
//   completion or error.
// @param callback_data Opaque user pointer forwarded to `callback`.
// @return kLiteRtOmniStatusOk on success, kLiteRtOmniStatusInvalidArgument if
//   `session` or `callback` is NULL, kLiteRtOmniStatusAlreadyExists if async
//   processing is already active, or the underlying startup error code.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_session_process_async(
    LiteRtOmniSession* session, LiteRtOmniStreamCallback callback,
    void* callback_data);

// Flushes remaining buffered output at the end of a stream without resetting
// internal session state.
//
// If an async stream is currently active, this call blocks to stop the
// underlying async scheduler (waiting up to its bounded 3-second stop timeout
// for in-flight stages and callbacks to finish, aborting the process on
// timeout, and stopping async processing without emitting a synthetic cancelled
// chunk — an in-flight completion or error chunk may still arrive before
// stopping finishes) before flushing. MUST NOT be called from inside
// `LiteRtOmniStreamCallback`.
//
// @param session The session handle.
// @param out_output On success, receives the flushed output (may have type
//   `kLiteRtOmniOutputTypeEndOfOutput` if nothing remained buffered), owned by
//   the caller; release with `litert_omni_output_delete`. Set to NULL on
//   failure.
// @return kLiteRtOmniStatusOk on success, kLiteRtOmniStatusInvalidArgument if
//   `session` or `out_output` is NULL, or the underlying runtime error code.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_session_flush(LiteRtOmniSession* session,
                                               LiteRtOmniOutput** out_output);

// Stops any active async processing and resets session and input source state
// for a fresh stream.
//
// If an async stream is currently active, this call blocks to stop the
// underlying async scheduler (waiting up to its bounded 3-second stop timeout
// for in-flight stages and callbacks to finish, aborting the process on
// timeout, and stopping async processing without emitting a synthetic cancelled
// chunk — an in-flight completion or error chunk may still arrive before
// stopping finishes) before resetting. MUST NOT be called from inside
// `LiteRtOmniStreamCallback`.
//
// @param session The session handle.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if `session` is NULL.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_session_reset(LiteRtOmniSession* session);

// Stops any active async processing (blocking up to the underlying scheduler's
// bounded 3-second stop timeout for in-flight stages and callbacks to finish,
// aborting the process on timeout, and stopping async processing without
// emitting a synthetic cancelled chunk — an in-flight completion or error chunk
// may still arrive before stopping finishes, and zero callbacks run after this
// function returns) and destroys `session`. Safe to call with NULL.
//
// May be called in any order relative to `litert_omni_engine_delete` and
// `litert_omni_input_source_delete` (pushing to or resetting the bound
// `LiteRtOmniInputSource` after deleting `session` safely returns
// `kLiteRtOmniStatusFailedPrecondition`). MUST NOT be called from inside
// `LiteRtOmniStreamCallback`.
//
// @param session The session to destroy.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
void litert_omni_session_delete(LiteRtOmniSession* session);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_C_SESSION_H_
