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

#include "omni/c/error_reporter.h"

#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "omni/c/error_reporter_internal.h"

namespace {

struct ThreadLocalError {
  std::string message;
};

ThreadLocalError& GetThreadLocalError() {
  static thread_local ThreadLocalError error;
  return error;
}

// Releases the buffer rather than just resetting the size, so that a thread
// that once reported a large error message does not hold onto that allocation
// for its entire lifetime.
void ResetThreadLocalError(ThreadLocalError& error) {
  std::string().swap(error.message);
}

}  // namespace

namespace litert::omni::c {

static_assert(kLiteRtOmniStatusOk == static_cast<int>(absl::StatusCode::kOk));
static_assert(kLiteRtOmniStatusCancelled ==
              static_cast<int>(absl::StatusCode::kCancelled));
static_assert(kLiteRtOmniStatusUnknown ==
              static_cast<int>(absl::StatusCode::kUnknown));
static_assert(kLiteRtOmniStatusInvalidArgument ==
              static_cast<int>(absl::StatusCode::kInvalidArgument));
static_assert(kLiteRtOmniStatusDeadlineExceeded ==
              static_cast<int>(absl::StatusCode::kDeadlineExceeded));
static_assert(kLiteRtOmniStatusNotFound ==
              static_cast<int>(absl::StatusCode::kNotFound));
static_assert(kLiteRtOmniStatusAlreadyExists ==
              static_cast<int>(absl::StatusCode::kAlreadyExists));
static_assert(kLiteRtOmniStatusPermissionDenied ==
              static_cast<int>(absl::StatusCode::kPermissionDenied));
static_assert(kLiteRtOmniStatusResourceExhausted ==
              static_cast<int>(absl::StatusCode::kResourceExhausted));
static_assert(kLiteRtOmniStatusFailedPrecondition ==
              static_cast<int>(absl::StatusCode::kFailedPrecondition));
static_assert(kLiteRtOmniStatusAborted ==
              static_cast<int>(absl::StatusCode::kAborted));
static_assert(kLiteRtOmniStatusOutOfRange ==
              static_cast<int>(absl::StatusCode::kOutOfRange));
static_assert(kLiteRtOmniStatusUnimplemented ==
              static_cast<int>(absl::StatusCode::kUnimplemented));
static_assert(kLiteRtOmniStatusInternal ==
              static_cast<int>(absl::StatusCode::kInternal));
static_assert(kLiteRtOmniStatusUnavailable ==
              static_cast<int>(absl::StatusCode::kUnavailable));
static_assert(kLiteRtOmniStatusDataLoss ==
              static_cast<int>(absl::StatusCode::kDataLoss));
static_assert(kLiteRtOmniStatusUnauthenticated ==
              static_cast<int>(absl::StatusCode::kUnauthenticated));

LiteRtOmniStatusCode ToLiteRtOmniStatusCode(absl::StatusCode code) {
  const int value = static_cast<int>(code);
  if (value < static_cast<int>(kLiteRtOmniStatusOk) ||
      value > static_cast<int>(kLiteRtOmniStatusUnauthenticated)) {
    return kLiteRtOmniStatusUnknown;
  }
  return static_cast<LiteRtOmniStatusCode>(value);
}

void SetLastError(const absl::Status& status) {
  ThreadLocalError& error = GetThreadLocalError();
  if (status.ok()) {
    ResetThreadLocalError(error);
    return;
  }
  error.message = status.ToString();
}

void SetLastError(absl::StatusCode code, absl::string_view message) {
  (void)code;
  ThreadLocalError& error = GetThreadLocalError();
  error.message = std::string(message);
}

LiteRtOmniStatusCode ToCStatus(const absl::Status& status) {
  if (status.ok()) {
    return kLiteRtOmniStatusOk;
  }
  SetLastError(status);
  return ToLiteRtOmniStatusCode(status.code());
}

LiteRtOmniStatusCode ReturnError(absl::StatusCode code,
                                 absl::string_view message) {
  SetLastError(code, message);
  return ToLiteRtOmniStatusCode(code);
}

}  // namespace litert::omni::c

extern "C" {

const char* litert_omni_get_last_error_message(void) {
  const ThreadLocalError& error = GetThreadLocalError();
  if (error.message.empty()) {
    return nullptr;
  }
  return error.message.c_str();
}

void litert_omni_clear_last_error(void) {
  ResetThreadLocalError(GetThreadLocalError());
}

}  // extern "C"
