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
    name = "ring_attention_mask",
    srcs = ["ring_attention_mask.cc"],
    hdrs = ["ring_attention_mask.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "ring_attention_mask_test",
    srcs = ["ring_attention_mask_test.cc"],
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":ring_attention_mask",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "rolling_state_verifier",
    srcs = ["rolling_state_verifier.cc"],
    hdrs = ["rolling_state_verifier.h"],
    deps = [
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_requirements",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "//runtime/components:random_state",
        "//runtime/components:sampling_uniforms",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor:litert_compiled_model_executor_utils",
        "//runtime/executor:llm_litert_verifier",
        "//runtime/executor:state_interface",
        "//runtime/executor/litert:state",
        "//runtime/executor/nvidia:speculative_drafter_kind",
        "//runtime/executor/nvidia:tensor_buffer_copier",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:litert_status_util",
    ],
)

cc_library(
    name = "stateful_mtp_drafter",
    srcs = ["stateful_mtp_drafter.cc"],
    hdrs = ["stateful_mtp_drafter.h"],
    deps = [
        ":ring_attention_mask",
        ":rolling_state_verifier",
        ":verify_prepare_bridge",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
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
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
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
        "//runtime/components:sampling_uniforms",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:constraint",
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
        "//runtime/executor/nvidia:positional_drafter",
        "//runtime/executor/nvidia:speculative_drafter",
        "//runtime/executor/nvidia:speculative_drafter_kind",
        "//runtime/executor/nvidia:state_digest",
        "//runtime/executor/nvidia:tensor_buffer_copier",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
    ],
)

cc_library(
    name = "verify_prepare_bridge",
    hdrs = ["verify_prepare_bridge.h"],
    deps = [
        ":rolling_state_verifier",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/types:span",
        "//runtime/executor:state_interface",
        "//runtime/executor/nvidia:tensor_buffer_copier",
    ],
)

cc_library(
    name = "recording_verify_prepare_hooks",
    testonly = True,
    hdrs = ["recording_verify_prepare_hooks.h"],
    deps = [
        ":rolling_state_verifier",
        ":verify_prepare_bridge",
        "@com_google_absl//absl/status",
        "//runtime/executor:state_interface",
    ],
)

cc_test(
    name = "verify_prepare_bridge_test",
    srcs = ["verify_prepare_bridge_test.cc"],
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":rolling_state_verifier",
        ":verify_prepare_bridge",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "//runtime/executor:state_interface",
        "//runtime/executor/nvidia:tensor_buffer_copier",
    ],
)

cc_library(
    name = "fake_model_test_utils",
    testonly = True,
    srcs = ["fake_model_test_utils.cc"],
    hdrs = ["fake_model_test_utils.h"],
    deps = [
        "@com_google_googletest//:gtest_for_library",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "//runtime/components:model_resources",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:litert_status_util",
    ],
)

cc_test(
    name = "rolling_state_verifier_test",
    srcs = ["rolling_state_verifier_test.cc"],
    data = [
        "//runtime/executor/nvidia/stateful_mtp/testdata:fake_models",
    ],
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":fake_model_test_utils",
        ":rolling_state_verifier",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_common",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "//runtime/components:random_state",
        "//runtime/components/constrained_decoding:fake_constraint",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:llm_litert_verifier",
        "//runtime/executor:state_interface",
        "//runtime/executor/litert:state",
        "//runtime/executor/nvidia:speculative_drafter_kind",
        "//runtime/executor/nvidia:tensor_buffer_copier",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
    ],
)

cc_test(
    name = "stateful_mtp_drafter_test",
    srcs = ["stateful_mtp_drafter_test.cc"],
    data = [
        "//runtime/executor/nvidia/stateful_mtp/testdata:fake_models",
    ],
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":fake_model_test_utils",
        ":stateful_mtp_drafter",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "//runtime/components:random_state",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:fake_constraint",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor/litert:state",
        "//runtime/executor/nvidia:positional_drafter",
        "//runtime/executor/nvidia:speculative_drafter",
        "//runtime/executor/nvidia:speculative_drafter_kind",
        "//runtime/executor/nvidia:tensor_buffer_copier",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
    ],
)

cc_test(
    name = "fake_models_test",
    srcs = ["fake_models_test.cc"],
    data = [
        "//runtime/executor/nvidia/stateful_mtp/testdata:fake_models",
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
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/test:matchers",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor/litert:state",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
    ],
)
