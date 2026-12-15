# Copyright 2025 The ODML Authors.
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
# [Google-internal load of `cc_test`]

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//:__subpackages__",
    ],
)

licenses(["notice"])

cc_library(
    name = "execution_manager",
    hdrs = ["execution_manager.h"],
    deps = [
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components:random_state",
        "//runtime/components:sampler",
        "//runtime/components:stop_token_detector",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/constrained_decoding:no_repeat_ngram_config",
        "//runtime/components/constrained_decoding:repetition_penalty_config",
        "//runtime/components/constrained_decoding:suppress_tokens_config",
        "//runtime/engine:engine_settings",
        "//runtime/engine:io_types",
        "//runtime/executor:llm_executor_io_types",
        "//runtime/framework/resource_management/context_handler",
    ],
)

THREADED_EXECUTION_MANAGER_COMMON_DEPS = [
    ":execution_manager",
    "@com_google_absl//absl/base:core_headers",
    "@com_google_absl//absl/base:nullability",
    "@com_google_absl//absl/container:flat_hash_map",
    "@com_google_absl//absl/container:flat_hash_set",
    "@com_google_absl//absl/functional:any_invocable",
    "@com_google_absl//absl/log:absl_log",
    "@com_google_absl//absl/memory",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:status_macros",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/strings",
    "@com_google_absl//absl/synchronization",
    "@com_google_absl//absl/time",
    "@litert//litert/cc:litert_environment",
    "@litert//litert/cc:litert_macros",
    "@litert//litert/cc:litert_tensor_buffer",
    "//runtime/components/constrained_decoding:constraint",
    "//runtime/components/constrained_decoding:no_repeat_ngram_config",
    "//runtime/components/constrained_decoding:repetition_penalty_config",
    "//runtime/components/constrained_decoding:suppress_tokens_config",
    "//runtime/components:model_resources",
    "//runtime/components:random_state",
    "//runtime/components:sampler",
    "//runtime/components:sampler_factory",
    "//runtime/components:stop_token_detector",
    "//runtime/core:tasks",
    "//runtime/engine:engine_interface",
    "//runtime/engine:engine_settings",
    "//runtime/engine:io_types",
    "//runtime/executor:audio_executor",
    "//runtime/executor:audio_executor_settings",
    "//runtime/executor:executor_settings_base",
    "//runtime/executor:executor_stats",
    "//runtime/executor:llm_executor",
    "//runtime/executor:llm_executor_io_types",
    "//runtime/executor:llm_executor_processed_tokens",
    "//runtime/executor:vision_executor",
    "//runtime/executor:vision_executor_settings",
    "//runtime/framework:thread_options",
    "//runtime/framework:threadpool",
    "//runtime/util:convert_tensor_buffer",
    "//runtime/util:executor_data_util",
    "//runtime/util:litert_status_util",
    "//runtime/util:runtime_debugger",
    "//runtime/util:tensor_buffer_util",
]

cc_library(
    name = "threaded_execution_manager",
    srcs = ["threaded_execution_manager.cc"],
    hdrs = ["threaded_execution_manager.h"],
    deps = THREADED_EXECUTION_MANAGER_COMMON_DEPS + [
        ":resource_manager",
    ],
)

# Lite variant of :threaded_execution_manager that links :resource_manager_lite
# instead of :resource_manager to exclude legacy Artisan GPU/Audio executors.
cc_library(
    name = "threaded_execution_manager_lite",
    srcs = ["threaded_execution_manager.cc"],
    hdrs = ["threaded_execution_manager.h"],
    deps = THREADED_EXECUTION_MANAGER_COMMON_DEPS + [
        ":resource_manager_lite",
    ],
)

SERIAL_EXECUTION_MANAGER_COMMON_DEPS = [
    ":execution_manager",
    "@com_google_absl//absl/base:core_headers",
    "@com_google_absl//absl/base:nullability",
    "@com_google_absl//absl/container:flat_hash_map",
    "@com_google_absl//absl/container:flat_hash_set",
    "@com_google_absl//absl/functional:any_invocable",
    "@com_google_absl//absl/log:absl_log",
    "@com_google_absl//absl/memory",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:status_macros",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/strings",
    "@com_google_absl//absl/time",
    "@litert//litert/cc:litert_environment",
    "@litert//litert/cc:litert_macros",
    "@litert//litert/cc:litert_tensor_buffer",
    "//runtime/components/constrained_decoding:constraint",
    "//runtime/components/constrained_decoding:no_repeat_ngram_config",
    "//runtime/components/constrained_decoding:repetition_penalty_config",
    "//runtime/components/constrained_decoding:suppress_tokens_config",
    "//runtime/components:model_resources",
    "//runtime/components:random_state",
    "//runtime/components:sampler",
    "//runtime/components:sampler_factory",
    "//runtime/components:stop_token_detector",
    "//runtime/core:tasks",
    "//runtime/engine:engine_settings",
    "//runtime/engine:io_types",
    "//runtime/executor:audio_executor",
    "//runtime/executor:audio_executor_settings",
    "//runtime/executor:executor_settings_base",
    "//runtime/executor:executor_stats",
    "//runtime/executor:llm_executor",
    "//runtime/executor:llm_executor_io_types",
    "//runtime/executor:llm_executor_processed_tokens",
    "//runtime/executor:vision_executor",
    "//runtime/executor:vision_executor_settings",
    "//runtime/util:convert_tensor_buffer",
    "//runtime/util:executor_data_util",
    "//runtime/util:litert_status_util",
    "//runtime/util:runtime_debugger",
    "//runtime/util:tensor_buffer_util",
]

cc_library(
    name = "serial_execution_manager",
    srcs = ["serial_execution_manager.cc"],
    hdrs = ["serial_execution_manager.h"],
    deps = SERIAL_EXECUTION_MANAGER_COMMON_DEPS + [
        ":resource_manager",
    ],
)

# Lite variant of :serial_execution_manager that links :resource_manager_lite
# instead of :resource_manager to exclude legacy Artisan GPU/Audio executors.
cc_library(
    name = "serial_execution_manager_lite",
    srcs = ["serial_execution_manager.cc"],
    hdrs = ["serial_execution_manager.h"],
    deps = SERIAL_EXECUTION_MANAGER_COMMON_DEPS + [
        ":resource_manager_lite",
    ],
)

cc_test(
    name = "execution_manager_test",
    srcs = ["execution_manager_test.cc"],
    deps = [
        ":execution_manager",
        ":serial_execution_manager",
        ":threaded_execution_manager",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components:model_resources",
        "//runtime/components:random_state",
        "//runtime/components/constrained_decoding:fake_constraint",
        "//runtime/components/constrained_decoding:no_repeat_ngram_config",
        "//runtime/components/constrained_decoding:repetition_penalty_config",
        "//runtime/components/constrained_decoding:suppress_tokens_config",
        "//runtime/engine:engine_settings",
        "//runtime/engine:io_types",
        "//runtime/executor:audio_executor",
        "//runtime/executor:audio_executor_settings",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:executor_stats",
        "//runtime/executor:fake_llm_executor",
        "//runtime/executor:llm_executor_io_types",
        "//runtime/executor:llm_executor_processed_tokens",
        "//runtime/executor:llm_executor_settings",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/proto:token_cc",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
        "//runtime/util:runtime_debugger",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
        "//support/tokenizer",
    ],
)

RESOURCE_MANAGER_DEPS = [
    "@com_google_absl//absl/base:core_headers",
    "@com_google_absl//absl/base:nullability",
    "@com_google_absl//absl/container:flat_hash_map",
    "@com_google_absl//absl/functional:function_ref",
    "@com_google_absl//absl/log:absl_log",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/strings",
    "@com_google_absl//absl/synchronization",
    "@com_google_absl//absl/types:span",
    "//runtime/components:model_resources",
    "//runtime/engine:engine_settings",
    "//runtime/engine:io_types",
    "//runtime/executor:audio_executor",
    "//runtime/executor:audio_executor_settings",
    "//runtime/executor:audio_litert_compiled_model_executor",
    "//runtime/executor:executor_settings_base",
    "//runtime/executor:executor_stats",
    "//runtime/executor:litert_compiled_model_executor_utils",
    "//runtime/executor:llm_executor",
    "//runtime/executor:llm_executor_io_types",
    "//runtime/executor:llm_executor_processed_tokens",
    "//runtime/executor:llm_executor_settings",
    "//runtime/executor:run_options",
    "//runtime/executor:vision_executor",
    "//runtime/executor:vision_executor_settings",
    "//runtime/executor:vision_litert_compiled_model_executor",
    "//runtime/framework/resource_management/context_handler",
    "//runtime/framework/resource_management/utils:movable_mutex_lock",
    "//runtime/framework/resource_management/utils:resource_manager_utils",
    "//runtime/util:convert_tensor_buffer",
    "//runtime/util:litert_status_util",
    "//runtime/util:logging",
    "//runtime/util:scoped_file",
]

cc_library(
    name = "resource_manager",
    srcs = ["resource_manager.cc"],
    hdrs = ["resource_manager.h"],
    defines = ["LITERT_LM_EXCLUDE_LEGACY_EXECUTORS=1"],
    deps = RESOURCE_MANAGER_DEPS + [
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_environment_options",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
    ],
)

# Lite variant of :resource_manager that excludes legacy Artisan GPU/Audio
# executors and links :huggingface_tokenizer_noop by default.
cc_library(
    name = "resource_manager_lite",
    srcs = ["resource_manager.cc"],
    hdrs = ["resource_manager.h"],
    defines = ["LITERT_LM_EXCLUDE_LEGACY_EXECUTORS=1"],
    deps = RESOURCE_MANAGER_DEPS + [
        "@com_google_absl//absl/status:status_macros",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_environment_options",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//support/tokenizer:huggingface_tokenizer_noop",
    ],
)

cc_test(
    name = "resource_manager_checksum_fake_lm_test",
    srcs = ["resource_manager_checksum_fake_lm_test.cc"],
    data = ["//runtime/testdata:checksum_fake_lm_models"],
    deps = [
        ":resource_manager",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/test:matchers",
        "//runtime/components:model_resources",
        "//runtime/components:sampler_params_util",
        "//runtime/engine:engine_settings",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor",
        "//runtime/executor:llm_executor_io_types",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:llm_litert_compiled_model_executor",
        "//runtime/framework/resource_management/context_handler",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//support/util:test_utils",
    ],
)

cc_test(
    name = "resource_manager_test",
    srcs = ["resource_manager_test.cc"],
    data = ["//runtime/testdata"],
    deps = [
        ":resource_manager",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_options",
        "//runtime/engine:engine_settings",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:executor_stats",
        "//runtime/executor:fake_llm_executor",
        "//runtime/executor:llm_executor",
        "//runtime/executor:llm_executor_io_types",
        "//runtime/executor:llm_executor_processed_tokens",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:run_options",
        "//runtime/executor:state_interface",
        "//runtime/executor:vision_executor_settings",
        "//runtime/framework/resource_management/context_handler",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
    ],
)
