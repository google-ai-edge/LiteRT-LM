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

// Umbrella header for the LiteRT-Omni C99 API.
//
// =============================================================================
// WARNING: The LiteRT-Omni C API is EXPERIMENTAL and subject to change or
// removal without notice. API/ABI stability and backward compatibility are not
// guaranteed.
// =============================================================================
//
// Threading model
// ---------------
// * Thin wrapper over C++ `OmniEngine`, `OmniSession`, and `PushInputSource`.
// * All C API functions on the same handles must be called from a single thread
//   (or externally synchronized). A `LiteRtOmniInputSource` and its bound
//   `LiteRtOmniSession` form a single synchronization domain: calls on either
//   handle must run on the same thread or be externally synchronized together.
// * `LiteRtOmniStreamCallback` runs on internal C++ worker threads (mirroring
//   `OmniSession::ProcessAsync`). Callers must synchronize any shared state in
//   `callback_data`, return promptly (session stop/teardown waits with a
//   bounded timeout before aborting), marshal work back to their own thread as
//   needed, and must NOT call any C API functions on the engine, session, or
//   bound input source (`litert_omni_input_source_*`).
// * `LiteRtOmniEngine`, `LiteRtOmniInputSource`, and `LiteRtOmniSession` may be
//   deleted in any order. Calling `litert_omni_input_source_push_*` or
//   `litert_omni_input_source_reset` after deleting the bound
//   `LiteRtOmniSession` (or after a failed `litert_omni_engine_create_session`)
//   safely returns `kLiteRtOmniStatusFailedPrecondition`. `callback_data` must
//   remain valid until a subsequent `litert_omni_session_process_next`,
//   `litert_omni_session_flush`, `litert_omni_session_reset`, or
//   `litert_omni_session_delete` returns; the last error is thread-local (see
//   `error_reporter.h`).
//
// Canonical C99 examples
// ----------------------
// Shared output helper used by both examples below:
//
//   #include <pthread.h>
//   #include <stdbool.h>
//   #include <stdio.h>
//   #include <string.h>
//   #include "omni/c/api.h"
//
//   static void print_text_output(const LiteRtOmniOutput* output) {
//     LiteRtOmniOutputType type = kLiteRtOmniOutputTypeEndOfOutput;
//     if (litert_omni_output_get_type(output, &type) ==
//             kLiteRtOmniStatusOk &&
//         type == kLiteRtOmniOutputTypeText) {
//       const char* confirmed = NULL;
//       const char* unconfirmed = NULL;
//       if (litert_omni_output_get_text(output, &confirmed, &unconfirmed) ==
//           kLiteRtOmniStatusOk) {
//         printf("%s", confirmed);
//       }
//     }
//   }
//
// 1. Synchronous API example (`process_next` loop + `flush`):
//
//   int run_omni_sync_example(const char* model_name, const char* prompt) {
//     LiteRtOmniEngine* engine = NULL;
//     LiteRtOmniInputSource* source = NULL;
//     LiteRtOmniSession* session = NULL;
//     LiteRtOmniStatusCode status = kLiteRtOmniStatusOk;
//
//     status = litert_omni_engine_create(
//         model_name, /*settings_proto=*/NULL, 0,
//         /*session_config_proto=*/NULL, 0, /*metadata_proto=*/NULL, 0,
//         &engine);
//     if (status != kLiteRtOmniStatusOk) goto cleanup;
//
//     status = litert_omni_input_source_create(&source);
//     if (status != kLiteRtOmniStatusOk) goto cleanup;
//
//     status = litert_omni_engine_create_session(engine, source, &session);
//     if (status != kLiteRtOmniStatusOk) goto cleanup;
//
//     status =
//         litert_omni_input_source_push_text(source, prompt, strlen(prompt));
//     if (status != kLiteRtOmniStatusOk) goto cleanup;
//     status = litert_omni_input_source_push_end_of_input(source);
//     if (status != kLiteRtOmniStatusOk) goto cleanup;
//
//     for (;;) {
//       LiteRtOmniOutput* output = NULL;
//       status = litert_omni_session_process_next(session, &output);
//       if (status == kLiteRtOmniStatusOutOfRange ||
//           status == kLiteRtOmniStatusNotFound) {
//         status = kLiteRtOmniStatusOk;
//         break;
//       }
//       if (status != kLiteRtOmniStatusOk) goto cleanup;
//       print_text_output(output);
//       litert_omni_output_delete(output);
//     }
//
//     {
//       LiteRtOmniOutput* flushed = NULL;
//       status = litert_omni_session_flush(session, &flushed);
//       if (status == kLiteRtOmniStatusOk) {
//         print_text_output(flushed);
//         litert_omni_output_delete(flushed);
//       }
//     }
//
//   cleanup:
//     if (status != kLiteRtOmniStatusOk) {
//       const char* err = litert_omni_get_last_error_message();
//       fprintf(stderr, "LiteRT-Omni error (%d): %s\n", (int)status,
//               err != NULL ? err : "unknown");
//     }
//     litert_omni_session_delete(session);
//     litert_omni_input_source_delete(source);
//     litert_omni_engine_delete(engine);
//     return status == kLiteRtOmniStatusOk ? 0 : 1;
//   }
//
// 2. Asynchronous API example (`process_async`, using POSIX `<pthread.h>`):
//
//   typedef struct AsyncState {
//     pthread_mutex_t mu;
//     pthread_cond_t cv;
//     bool done;
//     LiteRtOmniStatusCode stream_status;
//   } AsyncState;
//
//   static void on_stream_chunk(void* callback_data,
//                               const LiteRtOmniStreamChunk* chunk) {
//     AsyncState* state = (AsyncState*)callback_data;
//     bool is_final = false;
//     LiteRtOmniStatusCode chunk_status = kLiteRtOmniStatusOk;
//     const char* err = NULL;
//     const LiteRtOmniOutput* output = NULL;
//
//     litert_omni_stream_chunk_is_final(chunk, &is_final);
//     litert_omni_stream_chunk_get_status_code(chunk, &chunk_status);
//     litert_omni_stream_chunk_get_error(chunk, &err);
//     litert_omni_stream_chunk_get_output(chunk, &output);
//
//     pthread_mutex_lock(&state->mu);
//     if (is_final) {
//       state->stream_status = chunk_status;
//       if (err != NULL) {
//         fprintf(stderr, "Stream error (%d): %s\n", (int)chunk_status, err);
//       }
//       state->done = true;
//       pthread_cond_signal(&state->cv);
//     } else if (output != NULL) {
//       print_text_output(output);
//     }
//     pthread_mutex_unlock(&state->mu);
//   }
//
//   int run_omni_async_example(const char* model_name, const char* prompt) {
//     AsyncState state;
//     pthread_mutex_init(&state.mu, NULL);
//     pthread_cond_init(&state.cv, NULL);
//     state.done = false;
//     state.stream_status = kLiteRtOmniStatusOk;
//
//     LiteRtOmniEngine* engine = NULL;
//     LiteRtOmniInputSource* source = NULL;
//     LiteRtOmniSession* session = NULL;
//     LiteRtOmniStatusCode status = kLiteRtOmniStatusOk;
//
//     status = litert_omni_engine_create(
//         model_name, /*settings_proto=*/NULL, 0,
//         /*session_config_proto=*/NULL, 0, /*metadata_proto=*/NULL, 0,
//         &engine);
//     if (status != kLiteRtOmniStatusOk) goto cleanup;
//
//     status = litert_omni_input_source_create(&source);
//     if (status != kLiteRtOmniStatusOk) goto cleanup;
//
//     status = litert_omni_engine_create_session(engine, source, &session);
//     if (status != kLiteRtOmniStatusOk) goto cleanup;
//
//     // Push all inputs before starting `process_async`.
//     status =
//         litert_omni_input_source_push_text(source, prompt, strlen(prompt));
//     if (status != kLiteRtOmniStatusOk) goto cleanup;
//     status = litert_omni_input_source_push_end_of_input(source);
//     if (status != kLiteRtOmniStatusOk) goto cleanup;
//
//     status =
//         litert_omni_session_process_async(session, on_stream_chunk, &state);
//     if (status != kLiteRtOmniStatusOk) goto cleanup;
//
//     pthread_mutex_lock(&state.mu);
//     while (!state.done) {
//       pthread_cond_wait(&state.cv, &state.mu);
//     }
//     pthread_mutex_unlock(&state.mu);
//
//   cleanup:
//     if (status != kLiteRtOmniStatusOk) {
//       const char* err = litert_omni_get_last_error_message();
//       fprintf(stderr, "LiteRT-Omni error (%d): %s\n", (int)status,
//               err != NULL ? err : "unknown");
//     }
//     // Delete `session` BEFORE destroying `callback_data` (`state`), so all
//     // worker callbacks finish before `state` is torn down.
//     litert_omni_session_delete(session);
//     litert_omni_input_source_delete(source);
//     litert_omni_engine_delete(engine);
//     pthread_cond_destroy(&state.cv);
//     pthread_mutex_destroy(&state.mu);
//     return (status == kLiteRtOmniStatusOk &&
//             state.stream_status == kLiteRtOmniStatusOk)
//                ? 0
//                : 1;
//   }

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_C_API_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_C_API_H_

#if defined(__APPLE__)
#include "api_export.h"      // NOLINT
#include "common.h"          // NOLINT
#include "engine.h"          // NOLINT
#include "error_reporter.h"  // NOLINT
#include "input_source.h"    // NOLINT
#include "output.h"          // NOLINT
#include "registry.h"        // NOLINT
#include "session.h"         // NOLINT
#else
#include "omni/c/api_export.h"  // IWYU pragma: export
#include "omni/c/common.h"  // IWYU pragma: export
#include "omni/c/engine.h"  // IWYU pragma: export
#include "omni/c/error_reporter.h"  // IWYU pragma: export
#include "omni/c/input_source.h"  // IWYU pragma: export
#include "omni/c/output.h"    // IWYU pragma: export
#include "omni/c/registry.h"  // IWYU pragma: export
#include "omni/c/session.h"   // IWYU pragma: export
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_C_API_H_
