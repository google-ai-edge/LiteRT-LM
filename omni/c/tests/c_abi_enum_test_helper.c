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

#ifdef __cplusplus
#error "This file must be compiled as C, not C++."
#endif

#include "omni/c/tests/c_abi_enum_test_helper.h"

#include "omni/c/common.h"
#include "omni/c/error_reporter.h"

LiteRtOmniStatusCode c_abi_omni_test_set_min_log_level(int raw_level) {
  return litert_omni_set_min_log_level((LiteRtOmniLogSeverity)raw_level);
}
