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

#include "omni/c/common.h"

#include <cstdint>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "omni/c/error_reporter.h"
#include "omni/c/error_reporter_internal.h"
#include "omni/c/omni_c_internal.h"
#include "runtime/util/logging.h"

namespace litert::omni::c {

LiteRtOmniStatusCode ValidatePositiveInt32(int32_t value,
                                           absl::string_view name) {
  if (value <= 0) {
    return ReturnError(absl::StatusCode::kInvalidArgument,
                       absl::StrFormat("%s must be > 0, got %d.", name, value));
  }
  return kLiteRtOmniStatusOk;
}

}  // namespace litert::omni::c

namespace {

using ::litert::omni::c::RawEnumValue;
using ::litert::omni::c::ReturnError;

}  // namespace

extern "C" {

LiteRtOmniStatusCode litert_omni_get_api_version(int* out_major, int* out_minor,
                                                 int* out_patch) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_major);
  LITERT_OMNI_C_RETURN_IF_NULL(out_minor);
  LITERT_OMNI_C_RETURN_IF_NULL(out_patch);
  *out_major = LITERT_OMNI_C_API_VERSION_MAJOR;
  *out_minor = LITERT_OMNI_C_API_VERSION_MINOR;
  *out_patch = LITERT_OMNI_C_API_VERSION_PATCH;
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_set_min_log_level(
    LiteRtOmniLogSeverity level) {
  litert::lm::LogSeverity severity;
  switch (RawEnumValue(level)) {
    case kLiteRtOmniLogSeverityVerbose:
      severity = litert::lm::LogSeverity::kVerbose;
      break;
    case kLiteRtOmniLogSeverityDebug:
      severity = litert::lm::LogSeverity::kDebug;
      break;
    case kLiteRtOmniLogSeverityInfo:
      severity = litert::lm::LogSeverity::kInfo;
      break;
    case kLiteRtOmniLogSeverityWarning:
      severity = litert::lm::LogSeverity::kWarning;
      break;
    case kLiteRtOmniLogSeverityError:
      severity = litert::lm::LogSeverity::kError;
      break;
    case kLiteRtOmniLogSeverityFatal:
      severity = litert::lm::LogSeverity::kFatal;
      break;
    case kLiteRtOmniLogSeveritySilent:
      severity = litert::lm::LogSeverity::kSilent;
      break;
    default:
      return ReturnError(absl::StatusCode::kInvalidArgument,
                         absl::StrFormat("Unknown LiteRtOmniLogSeverity: %d.",
                                         RawEnumValue(level)));
  }
  litert::lm::SetMinLogSeverity(severity);
  return kLiteRtOmniStatusOk;
}

}  // extern "C"
