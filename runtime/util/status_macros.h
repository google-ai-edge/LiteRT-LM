// Copyright 2025 The ODML Authors.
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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_STATUS_MACROS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_STATUS_MACROS_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/cord.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "support/util/status_macros.h"  // IWYU pragma: export

namespace litert::lm {

// Type URL attached via `absl::Status::SetPayload` when an operation fails
// because the input or output exceeds the session's context window (KV-cache
// token capacity), distinguishing recoverable context-window exhaustion from
// other `RESOURCE_EXHAUSTED` failures such as GPU or host out-of-memory errors.
inline constexpr absl::string_view kContextLimitReachedPayloadUrl =
    "type.googleapis.com/odml.litert_lm.ContextLimitReached";

// Type URL attached via `absl::Status::SetPayload` when a task is skipped in
// `TaskState::kDependentTaskFailed` because an earlier task on the same session
// failed.
inline constexpr absl::string_view kDependentTaskFailedPayloadUrl =
    "type.googleapis.com/odml.litert_lm.DependentTaskFailed";

// Returns a `RESOURCE_EXHAUSTED` status tagged with
// `kContextLimitReachedPayloadUrl`.
inline absl::Status ContextLimitReachedError(absl::string_view message) {
  absl::Status status = absl::ResourceExhaustedError(message);
  status.SetPayload(kContextLimitReachedPayloadUrl, absl::Cord());
  return status;
}

// Returns true if `status` was tagged as a context-window (KV-cache) capacity
// error via `ContextLimitReachedError`.
inline bool IsContextLimitReachedError(const absl::Status& status) {
  return absl::IsResourceExhausted(status) &&
         status.GetPayload(kContextLimitReachedPayloadUrl).has_value();
}

// Returns an `INTERNAL` status tagged with `kDependentTaskFailedPayloadUrl`.
inline absl::Status DependentTaskFailedError(absl::string_view message) {
  absl::Status status = absl::InternalError(message);
  status.SetPayload(kDependentTaskFailedPayloadUrl, absl::Cord());
  return status;
}

// Returns true if `status` was tagged as a `TaskState::kDependentTaskFailed`
// skip via `DependentTaskFailedError`.
inline bool IsDependentTaskFailedError(const absl::Status& status) {
  return absl::IsInternal(status) &&
         status.GetPayload(kDependentTaskFailedPayloadUrl).has_value();
}

namespace internal {
using StreamToStatusHelper = ::litert::support::internal::StreamToStatusHelper;
}  // namespace internal

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_STATUS_MACROS_H_
