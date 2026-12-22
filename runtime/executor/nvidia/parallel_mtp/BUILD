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

# A speculative drafter that drafts all the tokens of a round in one pass of
# its model, for the NVIDIA speculative backend.

# [Google-internal load of `cc_library`]

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//runtime/executor/nvidia:__subpackages__",
    ],
)

licenses(["notice"])

cc_library(
    name = "parallel_mtp_masks",
    srcs = ["parallel_mtp_masks.cc"],
    hdrs = ["parallel_mtp_masks.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "parallel_mtp_masks_test",
    srcs = ["parallel_mtp_masks_test.cc"],
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":parallel_mtp_masks",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:fixed_array",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/test:matchers",
        "//runtime/executor:litert_compiled_model_executor_utils",
        "//runtime/proto:executor_metadata_cc_proto",
    ],
)

cc_library(
    name = "top_k_candidates",
    srcs = ["top_k_candidates.cc"],
    hdrs = ["top_k_candidates.h"],
    deps = [
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_common",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc/internal:litert_shared_library",
        "@litert//litert/vendors/nvidia/dispatch:topk_candidates_c_api",
        "//runtime/executor:nvidia_mtp_drafter_support",
        "//runtime/util:litert_status_util",
    ],
)

cc_test(
    name = "top_k_candidates_test",
    srcs = ["top_k_candidates_test.cc"],
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":top_k_candidates",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_common",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/vendors/nvidia/dispatch:topk_candidates_c_api",
        "//runtime/util:convert_tensor_buffer",
    ],
)
