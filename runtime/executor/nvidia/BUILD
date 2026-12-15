# Copyright 2026 The ODML Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Speculative decoding with drafter models on NVIDIA's backend. Only the
# desktop command line tools link these targets: nothing here is a dependency
# of the core runtime libraries.

# [Google-internal load of `cc_library`]

package(
    default_hdrs_check = "strict",
    default_visibility = ["//runtime/executor/nvidia:__subpackages__"],
)

licenses(["notice"])

cc_library(
    name = "nvidia_tensor_buffer_copier",
    srcs = ["nvidia_tensor_buffer_copier.cc"],
    hdrs = ["nvidia_tensor_buffer_copier.h"],
    deps = [
        ":tensor_buffer_copier",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_common",
        "@litert//litert/cc/internal:litert_shared_library",
        "//runtime/util:file_util",
        "//runtime/util:nvidia_dispatch_library",
    ],
)

cc_test(
    name = "nvidia_tensor_buffer_copier_test",
    srcs = ["nvidia_tensor_buffer_copier_test.cc"],
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":nvidia_tensor_buffer_copier",
        ":tensor_buffer_copier",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_common",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "tensor_buffer_copier",
    srcs = ["tensor_buffer_copier.cc"],
    hdrs = ["tensor_buffer_copier.h"],
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/util:litert_status_util",
    ],
)

cc_test(
    name = "tensor_buffer_copier_test",
    srcs = ["tensor_buffer_copier_test.cc"],
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":tensor_buffer_copier",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/test:matchers",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
    ],
)
