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

// Version macros, runtime version query, and logging configuration for the
// LiteRT-Omni C99 API.

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_C_COMMON_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_C_COMMON_H_

#if defined(__APPLE__)
#include "api_export.h"      // NOLINT
#include "error_reporter.h"  // NOLINT
#else
#include "omni/c/api_export.h"
#include "omni/c/error_reporter.h"
#endif

// Version of the LiteRT-Omni C API declared by these headers.
//
// These are plain integer literals usable in preprocessor conditionals. They
// describe the headers the caller was compiled against; use
// `litert_omni_get_api_version` to query the library loaded at run time.
//
// Experimental v0.1 API: no API/ABI stability or backward-compatibility
// guarantees are provided yet; breaking changes may occur without notice.
//
// Added in version 0.1.0.
#define LITERT_OMNI_C_API_VERSION_MAJOR 0
#define LITERT_OMNI_C_API_VERSION_MINOR 1
#define LITERT_OMNI_C_API_VERSION_PATCH 0

#ifdef __cplusplus
extern "C" {
#endif

// Returns the version of the loaded LiteRT-Omni C API library.
//
// Allows callers to detect header/library skew (subject to change while
// experimental).
//
// @param out_major On success, receives the major version; untouched on
//   failure.
// @param out_minor On success, receives the minor version; untouched on
//   failure.
// @param out_patch On success, receives the patch version; untouched on
//   failure.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if any out-parameter is NULL.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_get_api_version(int* out_major, int* out_minor,
                                                 int* out_patch);

// Log severity levels for `litert_omni_set_min_log_level`.
//
// Added in version 0.1.0.
typedef enum LiteRtOmniLogSeverity {
  kLiteRtOmniLogSeverityVerbose = 0,
  kLiteRtOmniLogSeverityDebug = 1,
  kLiteRtOmniLogSeverityInfo = 2,
  kLiteRtOmniLogSeverityWarning = 3,
  kLiteRtOmniLogSeverityError = 4,
  kLiteRtOmniLogSeverityFatal = 5,
  kLiteRtOmniLogSeveritySilent = 1000,
} LiteRtOmniLogSeverity;

// Sets the minimum log severity for LiteRT-Omni and underlying LiteRT
// components. Applied when new environments are created.
//
// @param level The minimum log severity level.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if `level` is not a recognized `LiteRtOmniLogSeverity`.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_set_min_log_level(LiteRtOmniLogSeverity level);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_C_COMMON_H_
