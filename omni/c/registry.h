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

// Read-only registry introspection API for querying registered LiteRT-Omni
// models in the current process.

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_C_REGISTRY_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_C_REGISTRY_H_

#include <stdbool.h>
#include <stddef.h>

#if defined(__APPLE__)
#include "api_export.h"      // NOLINT
#include "error_reporter.h"  // NOLINT
#else
#include "omni/c/api_export.h"
#include "omni/c/error_reporter.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle holding an owned list of null-terminated UTF-8 strings.
// Release with `litert_omni_string_list_delete`.
//
// Added in version 0.1.0.
typedef struct LiteRtOmniStringList LiteRtOmniStringList;

// Checks whether a model name (or alias) is registered in the process-wide
// OmniRegistry.
//
// @param model_name Null-terminated UTF-8 model name to look up.
// @param out_registered On success, receives true if registered, false
//   otherwise; untouched on failure.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if `model_name` or `out_registered` is NULL.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_is_model_registered(const char* model_name,
                                                     bool* out_registered);

// Lists all model names (and aliases) currently registered in OmniRegistry,
// sorted lexicographically.
//
// @param out_list On success, receives the newly allocated string list, owned
//   by the caller; release with `litert_omni_string_list_delete`. Set to NULL
//   on failure.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if `out_list` is NULL.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_list_registered_models(
    LiteRtOmniStringList** out_list);

// Returns the number of strings in a `LiteRtOmniStringList`.
//
// @param list The string list handle.
// @param out_count On success, receives the number of strings; untouched on
//   failure.
// @return kLiteRtOmniStatusOk on success, or kLiteRtOmniStatusInvalidArgument
//   if `list` or `out_count` is NULL.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_string_list_get_count(
    const LiteRtOmniStringList* list, size_t* out_count);

// Returns the string at `index` in a `LiteRtOmniStringList`.
//
// @param list The string list handle.
// @param index Zero-based index into `list`.
// @param out_str On success, receives a null-terminated UTF-8 string borrowed
//   from `list` (valid until `litert_omni_string_list_delete(list)`). Set to
//   NULL on failure.
// @return kLiteRtOmniStatusOk on success, kLiteRtOmniStatusInvalidArgument if
//   `list` or `out_str` is NULL, or kLiteRtOmniStatusOutOfRange if `index` is
//   out of bounds.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
LiteRtOmniStatusCode litert_omni_string_list_get_at(
    const LiteRtOmniStringList* list, size_t index, const char** out_str);

// Destroys a `LiteRtOmniStringList`. Safe to call with NULL.
//
// @param list The string list to destroy.
//
// Added in version 0.1.0.
LITERT_OMNI_C_API_EXPORT
void litert_omni_string_list_delete(LiteRtOmniStringList* list);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_C_REGISTRY_H_
