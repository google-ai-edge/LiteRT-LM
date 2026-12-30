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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_C_TESTS_C_ABI_ENUM_TEST_HELPER_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_C_TESTS_C_ABI_ENUM_TEST_HELPER_H_

#include "omni/c/error_reporter.h"

#ifdef __cplusplus
extern "C" {
#endif

// Pure-C ABI wrapper that passes an arbitrary `int` as `LiteRtOmniLogSeverity`
// without invoking C++ out-of-range enum cast undefined behavior in tests.
LiteRtOmniStatusCode c_abi_omni_test_set_min_log_level(int raw_level);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_C_TESTS_C_ABI_ENUM_TEST_HELPER_H_
