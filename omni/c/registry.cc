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

#include "omni/c/registry.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "omni/c/error_reporter.h"
#include "omni/c/error_reporter_internal.h"
#include "omni/omni_registry.h"

struct LiteRtOmniStringList {
  std::vector<std::string> items;
};

namespace {

using ::litert::omni::OmniRegistry;
using ::litert::omni::c::ReturnError;

}  // namespace

extern "C" {

LiteRtOmniStatusCode litert_omni_is_model_registered(const char* model_name,
                                                     bool* out_registered) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_registered);
  LITERT_OMNI_C_RETURN_IF_NULL(model_name);
  *out_registered = OmniRegistry::Get().IsModelRegistered(model_name);
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_list_registered_models(
    LiteRtOmniStringList** out_list) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_list);
  *out_list = nullptr;
  std::vector<std::string> models = OmniRegistry::Get().GetRegisteredModels();
  absl::c_sort(models);
  *out_list = new LiteRtOmniStringList{std::move(models)};
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_string_list_get_count(
    const LiteRtOmniStringList* list, size_t* out_count) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_count);
  LITERT_OMNI_C_RETURN_IF_NULL(list);
  *out_count = list->items.size();
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_string_list_get_at(
    const LiteRtOmniStringList* list, size_t index, const char** out_str) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_str);
  *out_str = nullptr;
  LITERT_OMNI_C_RETURN_IF_NULL(list);
  if (index >= list->items.size()) {
    return ReturnError(
        absl::StatusCode::kOutOfRange,
        absl::StrFormat("String list index %zu is out of range (size %zu).",
                        index, list->items.size()));
  }
  *out_str = list->items[index].c_str();
  return kLiteRtOmniStatusOk;
}

void litert_omni_string_list_delete(LiteRtOmniStringList* list) { delete list; }

}  // extern "C"
