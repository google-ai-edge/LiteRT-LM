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
    name = "parallel_mtp_drafter",
    srcs = ["parallel_mtp_drafter.cc"],
    hdrs = ["parallel_mtp_drafter.h"],
    deps = [
        ":parallel_mtp_masks",
        ":top_k_candidates",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_expected",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_requirements",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "//runtime/components:model_resources",
        "//runtime/components:random_state",
        "//runtime/components:sampler",
        "//runtime/components:sampler_params_util",
        "//runtime/components:sampling_uniforms",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/constrained_decoding:logit_mask",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:litert_compiled_model_executor_utils",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:llm_executor_settings_utils",
        "//runtime/executor:llm_litert_mtp_drafter",
        "//runtime/executor:llm_litert_verifier",
        "//runtime/executor:nvidia_mtp_drafter_support",
        "//runtime/executor:run_options",
        "//runtime/executor:state_interface",
        "//runtime/executor/litert:state",
        "//runtime/executor/nvidia:positional_drafter",
        "//runtime/executor/nvidia:speculative_drafter",
        "//runtime/executor/nvidia:speculative_drafter_kind",
        "//runtime/executor/nvidia:tensor_buffer_copier",
        "//runtime/executor/nvidia/stateful_mtp:rolling_state_verifier",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
    ],
)

cc_test(
    name = "parallel_mtp_drafter_test",
    srcs = ["parallel_mtp_drafter_test.cc"],
    data = [
        "//runtime/executor/nvidia/parallel_mtp/testdata:fake_models",
        "//runtime/executor/nvidia/stateful_mtp/testdata:fake_models",
    ],
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":parallel_mtp_drafter",
        ":parallel_mtp_masks",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/test:matchers",
        "//runtime/components:model_resources",
        "//runtime/components:random_state",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/constrained_decoding:logit_mask",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:litert_compiled_model_executor_utils",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:state_interface",
        "//runtime/executor/litert:state",
        "//runtime/executor/nvidia:speculative_drafter",
        "//runtime/executor/nvidia:speculative_drafter_kind",
        "//runtime/executor/nvidia:tensor_buffer_copier",
        "//runtime/executor/nvidia/parallel_mtp/testing:fake_model_test_utils",
        "//runtime/executor/nvidia/stateful_mtp:fake_model_test_utils",
        "//runtime/executor/nvidia/stateful_mtp:stateful_mtp_drafter",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
        "//runtime/util:test_utils",
        "@litert//tflite/schema:schema_fbs",
    ],
)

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
        "//runtime/executor/nvidia/parallel_mtp/testing:fake_model_test_utils",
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
