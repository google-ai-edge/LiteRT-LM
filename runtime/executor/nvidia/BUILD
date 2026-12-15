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
    name = "executor_internals",
    hdrs = ["executor_internals.h"],
    deps = [
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@litert//litert/cc:litert_compiled_model",
        "//runtime/components:random_state",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor:executor_stats",
        "//runtime/executor:litert_compiled_model_executor_utils",
        "//runtime/executor:llm_executor_io_types",
        "//runtime/executor:llm_executor_processed_tokens",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:llm_litert_compiled_model_executor",
        "//runtime/executor:llm_litert_verifier",
        "//runtime/executor:run_options",
        "//runtime/executor:state_interface",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
    ],
)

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
    name = "scripted_drafter",
    testonly = True,
    hdrs = ["scripted_drafter.h"],
    deps = [
        ":speculative_drafter",
        ":speculative_drafter_kind",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components:model_resources",
        "//runtime/components:random_state",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/executor:llm_litert_verifier",
        "//runtime/executor:run_options",
        "//runtime/executor:state_interface",
        "//runtime/executor/litert:state",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:litert_status_util",
    ],
)

cc_library(
    name = "speculative_drafter",
    hdrs = ["speculative_drafter.h"],
    deps = [
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components:random_state",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/executor:run_options",
        "//runtime/executor:state_interface",
        "//runtime/proto:sampler_params_cc_proto",
    ],
)

cc_library(
    name = "speculative_drafter_executor",
    srcs = ["speculative_drafter_executor.cc"],
    hdrs = ["speculative_drafter_executor.h"],
    deps = [
        ":executor_internals",
        ":positional_drafter",
        ":speculative_drafter",
        ":speculative_drafter_kind",
        ":tensor_buffer_copier",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components:model_resources",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/components/embedding_lookup:embedding_lookup_text",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:executor_stats",
        "//runtime/executor:litert_compiled_model_executor_utils",
        "//runtime/executor:llm_executor",
        "//runtime/executor:llm_executor_io_types",
        "//runtime/executor:llm_executor_processed_tokens",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:llm_litert_compiled_model_executor",
        "//runtime/executor:mtp_gating_policy",
        "//runtime/executor:run_options",
        "//runtime/executor:speculative_decoding_controller",
        "//runtime/executor:speculative_decoding_mode",
        "//runtime/executor:state_interface",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:litert_status_util",
        "//runtime/util:litert_util",
    ],
)

cc_test(
    name = "speculative_drafter_executor_test",
    srcs = ["speculative_drafter_executor_test.cc"],
    data = ["//runtime/testdata:checksum_fake_lm_models"],
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":positional_drafter",
        ":scripted_drafter",
        ":speculative_drafter",
        ":speculative_drafter_executor",
        ":speculative_drafter_kind",
        ":tensor_buffer_copier",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/test:matchers",
        "//runtime/components:model_resources",
        "//runtime/components:random_state",
        "//runtime/components:sampler_params_util",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:fake_constraint",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:executor_stats",
        "//runtime/executor:llm_executor",
        "//runtime/executor:llm_executor_io_types",
        "//runtime/executor:llm_executor_processed_tokens",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:llm_litert_compiled_model_executor",
        "//runtime/executor:mtp_gating_policy",
        "//runtime/executor:run_options",
        "//runtime/executor:speculative_decoding_mode",
        "//runtime/executor:state_interface",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_util",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "speculative_drafter_kind",
    hdrs = ["speculative_drafter_kind.h"],
    deps = [
        ":speculative_drafter",
        ":tensor_buffer_copier",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "//runtime/components:model_resources",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:llm_litert_verifier",
        "//runtime/executor:state_interface",
        "//runtime/proto:executor_metadata_cc_proto",
    ],
)

cc_library(
    name = "positional_drafter",
    hdrs = ["positional_drafter.h"],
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
