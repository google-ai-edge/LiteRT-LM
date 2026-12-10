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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_LITERT_ENVIRONMENT_OPTIONS_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_LITERT_ENVIRONMENT_OPTIONS_UTIL_H_

#include <variant>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_environment_options.h"  // from @litert

namespace litert::lm {

// Returns the runtime library directory configured in `env_options`, or an
// empty string_view if not set or not a string.
inline absl::string_view GetRuntimeLibraryDir(
    const ::litert::EnvironmentOptions& env_options
        ABSL_ATTRIBUTE_LIFETIME_BOUND) {
  auto dir_opt = env_options.GetOption(
      ::litert::EnvironmentOptions::Tag::kRuntimeLibraryDir);
  if (!dir_opt) {
    return "";
  }
  if (const auto* str = std::get_if<const char*>(&*dir_opt);
      str != nullptr && *str != nullptr) {
    return *str;
  }
  return "";
}

absl::string_view GetRuntimeLibraryDir(
    const ::litert::EnvironmentOptions&&) = delete;

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_LITERT_ENVIRONMENT_OPTIONS_UTIL_H_
