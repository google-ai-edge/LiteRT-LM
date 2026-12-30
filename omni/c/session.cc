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

#include "omni/c/session.h"

#include <string>
#include <utility>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "omni/base/io_types.h"
#include "omni/c/error_reporter.h"
#include "omni/c/error_reporter_internal.h"
#include "omni/c/omni_c_internal.h"
#include "omni/c/output.h"

namespace {

using ::litert::omni::c::MakeOmniOutput;
using ::litert::omni::c::ToCStatus;
using ::litert::omni::c::ToLiteRtOmniStatusCode;

ABSL_ATTRIBUTE_NO_SANITIZE_CFI void InvokeStreamCallback(
    LiteRtOmniStreamCallback callback, void* callback_data,
    const LiteRtOmniStreamChunk& chunk) {
  callback(callback_data, &chunk);
}

}  // namespace

extern "C" {

LiteRtOmniStatusCode litert_omni_stream_chunk_get_output(
    const LiteRtOmniStreamChunk* chunk, const LiteRtOmniOutput** out_output) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_output);
  *out_output = nullptr;
  LITERT_OMNI_C_RETURN_IF_NULL(chunk);
  *out_output = chunk->output;
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_stream_chunk_is_final(
    const LiteRtOmniStreamChunk* chunk, bool* out_is_final) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_is_final);
  LITERT_OMNI_C_RETURN_IF_NULL(chunk);
  *out_is_final = chunk->is_final;
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_stream_chunk_get_error(
    const LiteRtOmniStreamChunk* chunk, const char** out_error) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_error);
  *out_error = nullptr;
  LITERT_OMNI_C_RETURN_IF_NULL(chunk);
  *out_error = chunk->error_message;
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_stream_chunk_get_status_code(
    const LiteRtOmniStreamChunk* chunk, LiteRtOmniStatusCode* out_status) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_status);
  LITERT_OMNI_C_RETURN_IF_NULL(chunk);
  *out_status = chunk->status_code;
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_session_process_next(
    LiteRtOmniSession* session, LiteRtOmniOutput** out_output) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_output);
  *out_output = nullptr;
  LITERT_OMNI_C_RETURN_IF_NULL(session);
  LITERT_OMNI_C_ASSIGN_OR_RETURN(litert::omni::Output result,
                                 session->session->ProcessNext());
  *out_output = new LiteRtOmniOutput(MakeOmniOutput(std::move(result)));
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_session_process_async(
    LiteRtOmniSession* session, LiteRtOmniStreamCallback callback,
    void* callback_data) {
  LITERT_OMNI_C_RETURN_IF_NULL(session);
  LITERT_OMNI_C_RETURN_IF_NULL(callback);
  absl::Status status = session->session->ProcessAsync(
      [callback, callback_data](
          absl::StatusOr<litert::omni::Output> result) -> absl::Status {
        if (!result.ok()) {
          if (absl::IsOutOfRange(result.status())) {
            LiteRtOmniStreamChunk chunk;
            chunk.output = nullptr;
            chunk.is_final = true;
            chunk.error_message = nullptr;
            chunk.status_code = kLiteRtOmniStatusOk;
            InvokeStreamCallback(callback, callback_data, chunk);
            return absl::OkStatus();
          }
          const std::string err_str = result.status().ToString();
          LiteRtOmniStreamChunk chunk;
          chunk.output = nullptr;
          chunk.is_final = true;
          chunk.error_message = err_str.c_str();
          chunk.status_code = ToLiteRtOmniStatusCode(result.status().code());
          InvokeStreamCallback(callback, callback_data, chunk);
          return result.status();
        }

        LiteRtOmniOutput wrapped_output = MakeOmniOutput(*std::move(result));
        LiteRtOmniStreamChunk chunk;
        chunk.output = &wrapped_output;
        chunk.is_final = false;
        chunk.error_message = nullptr;
        chunk.status_code = kLiteRtOmniStatusOk;
        InvokeStreamCallback(callback, callback_data, chunk);
        return absl::OkStatus();
      });
  return ToCStatus(status);
}

LiteRtOmniStatusCode litert_omni_session_flush(LiteRtOmniSession* session,
                                               LiteRtOmniOutput** out_output) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_output);
  *out_output = nullptr;
  LITERT_OMNI_C_RETURN_IF_NULL(session);
  LITERT_OMNI_C_ASSIGN_OR_RETURN(litert::omni::Output result,
                                 session->session->Flush());
  *out_output = new LiteRtOmniOutput(MakeOmniOutput(std::move(result)));
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_session_reset(LiteRtOmniSession* session) {
  LITERT_OMNI_C_RETURN_IF_NULL(session);
  session->session->Reset();
  return kLiteRtOmniStatusOk;
}

void litert_omni_session_delete(LiteRtOmniSession* session) { delete session; }

}  // extern "C"
