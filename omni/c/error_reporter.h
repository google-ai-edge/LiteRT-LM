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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_C_ERROR_REPORTER_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_C_ERROR_REPORTER_H_

#include <stdint.h>

#if defined(__APPLE__)
#include "api_export.h"  // NOLINT
#else
#include "omni/c/api_export.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Error Handling Model and Conventions
// =============================================================================
//
// LiteRT-Omni C API uses thread-local error reporting modeled after standard
// POSIX errno conventions:
//
// 1. Thread Locality:
//    Errors are stored in thread-local storage. Each thread maintains its own
//    independent error message. Concurrent calls across different threads do
//    not overwrite or interfere with each other's error state.
//
// 2. Error Setting on Failure Only:
//    The error state is updated ONLY when an API function fails. Functions
//    that succeed DO NOT clear, reset, or modify the existing error state.
//
// 3. User Expectations & Error Extraction Logic:
//    - Callers MUST check the status code returned by an API function first
//      (see "Return Shape" below) to determine whether an operation actually
//      failed.
//    - Callers MUST NOT rely on `litert_omni_get_last_error_message() != NULL`
//      to infer failure, because a successful call following a failed one will
//      leave the prior error message intact in thread-local storage.
//    - Error retrieval must be performed on the SAME thread that called the
//      failing API function before that thread encounters another failure or
//      clears the error.
//
// 4. Memory Ownership and Lifetime:
//    - The error message string returned by
//      `litert_omni_get_last_error_message` is owned by the library and resides
//      in thread-local storage.
//    - The caller MUST NOT attempt to free, delete, or modify this pointer.
//    - The pointer remains valid only until the next failing LiteRT-Omni C API
//      call on the same thread, until `litert_omni_clear_last_error` is called,
//      or until the calling thread terminates.
//    - If the error message needs to be retained across subsequent API calls or
//      transferred to another thread, callers MUST create a copy (e.g., via
//      strdup()).
//
// 5. Error Clearing Logic (Optional / Defensive):
//    - Calling `litert_omni_clear_last_error` explicitly resets the calling
//      thread's error state (message = NULL).
//    - Calling this function is NOT required during normal error handling:
//      callers determine failure from API return values, and subsequent
//      errors will automatically overwrite previous error state.
//    - This function is provided as an optional utility for defensive
//      programming (e.g., resetting state before a call sequence or between
//      test cases, analogous to setting `errno = 0` in POSIX) or to release
//      thread-local error message memory on long-lived threads.
//
// 6. Return Shape:
//    - Every function that can fail returns a `LiteRtOmniStatusCode`:
//      `kLiteRtOmniStatusOk` (0) on success, or another (positive) code on
//      failure. Negative values are never returned.
//    - Results are delivered through trailing out-parameters named `out_*`.
//      Passing NULL for an out-parameter yields
//      `kLiteRtOmniStatusInvalidArgument`. Pointer out-parameters (`T**`,
//      `const char**`) are set to NULL on entry and written only on success, so
//      failure always leaves NULL. Scalar out-parameters (`int*`, `int32_t*`,
//      `bool*`, `size_t*`, enums) are written only on success and are left
//      untouched on failure.
//    - A value that is legitimately absent is a success: the function returns
//      `kLiteRtOmniStatusOk` and writes NULL to the out-parameter (for example,
//      a terminal stream chunk with no error or no output).
//    - Every non-OK return also records the calling thread's last error
//      message, which can be retrieved immediately afterwards via
//      `litert_omni_get_last_error_message()`.
//    - The only functions that do not return a status are the NULL-safe
//      `litert_omni_*_delete` destructors and the error-reporter functions
//      declared in this header.
// =============================================================================

// =============================================================================
// Status Codes
// =============================================================================
//
// Canonical status codes returned by LiteRT-Omni C API functions.
//
// These values are 1:1 identical to Google canonical error codes
// (`absl::StatusCode` / `google.rpc.Code`).
//
// Notes:
//   - This API is experimental; no API/ABI stability or backward-compatibility
//     guarantees are provided yet.
//   - Callers that switch on the value SHOULD provide a `default:` branch and
//     treat any unrecognized value as `kLiteRtOmniStatusUnknown`.
//   - Values always cross the ABI as a non-negative `int`. Do not test for
//     negative values: a C enum whose enumerators are all non-negative may be
//     given an unsigned underlying type, which makes `value < 0` always false.
//
// Added in version 0.1.0.
typedef enum LiteRtOmniStatusCode {
  kLiteRtOmniStatusOk = 0,
  kLiteRtOmniStatusCancelled = 1,
  kLiteRtOmniStatusUnknown = 2,
  kLiteRtOmniStatusInvalidArgument = 3,
  kLiteRtOmniStatusDeadlineExceeded = 4,
  kLiteRtOmniStatusNotFound = 5,
  kLiteRtOmniStatusAlreadyExists = 6,
  kLiteRtOmniStatusPermissionDenied = 7,
  kLiteRtOmniStatusResourceExhausted = 8,
  kLiteRtOmniStatusFailedPrecondition = 9,
  kLiteRtOmniStatusAborted = 10,
  kLiteRtOmniStatusOutOfRange = 11,
  kLiteRtOmniStatusUnimplemented = 12,
  kLiteRtOmniStatusInternal = 13,
  kLiteRtOmniStatusUnavailable = 14,
  kLiteRtOmniStatusDataLoss = 15,
  kLiteRtOmniStatusUnauthenticated = 16,
} LiteRtOmniStatusCode;

// Returns the last error message recorded on the calling thread.
//
// Callers should only call this function AFTER an API function has signaled
// failure by returning a status code other than `kLiteRtOmniStatusOk`.
// Functions that succeed DO NOT clear or modify the error state.
//
// The returned pointer is owned by the library (pointing to internal
// thread-local storage). The caller MUST NOT free, modify, or deallocate it.
// The pointer remains valid until the next LiteRT-Omni C API error occurs on
// the same thread, until `litert_omni_clear_last_error` is called on that
// thread, or until the thread terminates.
//
// @return A null-terminated UTF-8 string containing the error description, or
//   NULL if no error has occurred on the calling thread or if the error state
//   has been cleared.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
const char* litert_omni_get_last_error_message(void);

// Clears the last error recorded on the calling thread, resetting the error
// message to NULL and releasing any thread-local error message buffer.
//
// Clears only the error state for the calling thread. Error states on other
// threads remain unaffected.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
void litert_omni_clear_last_error(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_C_ERROR_REPORTER_H_
