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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_C_ERROR_REPORTER_INTERNAL_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_C_ERROR_REPORTER_INTERNAL_H_

#include <cstring>
#include <type_traits>
#include <utility>  // IWYU pragma: keep, used by LITERT_OMNI_C_ASSIGN_OR_RETURN

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "omni/c/error_reporter.h"

namespace litert::omni::c {

// Reads the raw integer representation of a C API enum argument without loading
// it as `EnumT`. C callers can pass any `int` across the ABI, and loading an
// out-of-range value as a C++ enum without a fixed underlying type is undefined
// behavior (and traps under `-fsanitize=enum`).
template <typename EnumT>
int RawEnumValue(const EnumT& value) {
  static_assert(std::is_enum_v<EnumT>);
  static_assert(sizeof(EnumT) == sizeof(int));
  int raw = 0;
  std::memcpy(&raw, &value, sizeof(raw));
  return raw;
}

// Maps a canonical `absl::StatusCode` to the corresponding
// `LiteRtOmniStatusCode`. Any value outside the canonical range is mapped to
// `kLiteRtOmniStatusUnknown`.
LiteRtOmniStatusCode ToLiteRtOmniStatusCode(absl::StatusCode code);

// Sets the thread-local last error from an `absl::Status`.
// If `status` is OK, clears the thread-local error.
void SetLastError(const absl::Status& status);

// Sets the thread-local last error with a specific `StatusCode` and `message`.
void SetLastError(absl::StatusCode code, absl::string_view message);

// Converts `status` into the `LiteRtOmniStatusCode` that a C API entry point
// returns. A non-OK status is recorded as the calling thread's last error and
// its code is returned. An OK status returns `kLiteRtOmniStatusOk` and leaves
// the thread-local error state untouched.
LiteRtOmniStatusCode ToCStatus(const absl::Status& status);

// Records an error with `code` and `message` as the calling thread's last error
// and returns `code` as the `LiteRtOmniStatusCode` that a C API entry point
// returns.
LiteRtOmniStatusCode ReturnError(absl::StatusCode code,
                                 absl::string_view message);

}  // namespace litert::omni::c

// The macros below are for use inside `LiteRtOmniStatusCode`-returning C API
// entry points only.

// Returns `kLiteRtOmniStatusInvalidArgument` from the enclosing function, after
// recording an error naming `arg`, if `arg` is NULL.
#define LITERT_OMNI_C_RETURN_IF_NULL(arg)                                   \
  do {                                                                      \
    if ((arg) == nullptr) {                                                 \
      return ::litert::omni::c::ReturnError(                                \
          ::absl::StatusCode::kInvalidArgument, #arg " must not be NULL."); \
    }                                                                       \
  } while (false)

// Evaluates `expr`, which must yield an `absl::Status`. If it is not OK,
// records it as the last error and returns its code from the enclosing
// function.
#define LITERT_OMNI_C_RETURN_IF_ERROR(expr)                       \
  do {                                                            \
    const ::absl::Status litert_omni_c_status_ = (expr);          \
    if (!litert_omni_c_status_.ok()) {                            \
      return ::litert::omni::c::ToCStatus(litert_omni_c_status_); \
    }                                                             \
  } while (false)

#define LITERT_OMNI_C_INTERNAL_CONCAT_IMPL(a, b) a##b
#define LITERT_OMNI_C_INTERNAL_CONCAT(a, b) \
  LITERT_OMNI_C_INTERNAL_CONCAT_IMPL(a, b)

// Evaluates `rexpr`, which must yield an `absl::StatusOr<T>`. On error, records
// it as the last error and returns its code from the enclosing function.
// Otherwise moves the value into `lhs`, which may be a declaration.
#define LITERT_OMNI_C_ASSIGN_OR_RETURN(lhs, rexpr)                           \
  LITERT_OMNI_C_INTERNAL_ASSIGN_OR_RETURN_IMPL(                              \
      LITERT_OMNI_C_INTERNAL_CONCAT(litert_omni_c_statusor_, __LINE__), lhs, \
      rexpr)

#define LITERT_OMNI_C_INTERNAL_ASSIGN_OR_RETURN_IMPL(statusor, lhs, rexpr) \
  auto statusor = (rexpr);                                                 \
  if (!statusor.ok()) {                                                    \
    return ::litert::omni::c::ToCStatus(statusor.status());                \
  }                                                                        \
  lhs = *std::move(statusor)

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_C_ERROR_REPORTER_INTERNAL_H_
