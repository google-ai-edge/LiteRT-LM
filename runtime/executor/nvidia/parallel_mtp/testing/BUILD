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

# [Google-internal load of `cc_library`]

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//runtime/executor/nvidia:__subpackages__",
    ],
)

licenses(["notice"])

cc_library(
    name = "fake_model_test_utils",
    testonly = True,
    srcs = ["fake_model_test_utils.cc"],
    hdrs = ["fake_model_test_utils.h"],
    deps = [
        "@com_google_googletest//:gtest_for_library",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "//runtime/components:model_resources",
        "//runtime/executor/nvidia/parallel_mtp:parallel_mtp_masks",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:litert_status_util",
        "//support/tokenizer",
    ],
)

cc_test(
    name = "fake_models_test",
    srcs = ["fake_models_test.cc"],
    data = [
        "//runtime/executor/nvidia/parallel_mtp/testdata:fake_models",
    ],
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":fake_model_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/test:matchers",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor/litert:state",
        "//runtime/executor/nvidia/parallel_mtp:parallel_mtp_masks",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
    ],
)
