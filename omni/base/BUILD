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
# [Google-internal load of `cc_test`]

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "io_types",
    hdrs = ["io_types.h"],
)

cc_library(
    name = "custom_model_utils",
    hdrs = ["custom_model_utils.h"],
    deps = [
        "@com_google_protobuf//:any_cc_proto",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_protobuf//:protobuf_lite",
    ],
)

cc_test(
    name = "custom_model_utils_test",
    srcs = ["custom_model_utils_test.cc"],
    deps = [
        ":custom_model_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "//runtime/proto:any2any_metadata_cc_proto",
        "//runtime/proto:any2any_model_type_cc_proto",
        "//runtime/proto:image_gen_model_type_cc_proto",
        "//runtime/proto:speech2text_metadata_cc_proto",
        "//runtime/proto:speech2text_model_type_cc_proto",
        "//runtime/proto:text2image_metadata_cc_proto",
        "//runtime/proto:text2speech_metadata_cc_proto",
        "//runtime/proto:text2speech_model_type_cc_proto",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "model_resources",
    srcs = ["model_resources.cc"],
    hdrs = ["model_resources.h"],
    deps = [
        ":litert_lm_runner",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components:model_resources",
    ],
)

cc_test(
    name = "model_resources_test",
    srcs = ["model_resources_test.cc"],
    deps = [
        ":litert_lm_runner",
        ":model_resources",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "//runtime/executor:llm_executor_io_types",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "model_cache",
    srcs = ["model_cache.cc"],
    hdrs = ["model_cache.h"],
    deps = [
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/c:litert_common",
        "@litert//litert/c/options:litert_gpu_options",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc/options:litert_cpu_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "//runtime/util:file_util",
    ],
)

cc_test(
    name = "model_cache_test",
    srcs = ["model_cache_test.cc"],
    deps = [
        ":model_cache",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@litert//litert/c:litert_common",
        "@litert//litert/c/options:litert_gpu_options",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc/options:litert_cpu_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "@litert//litert/test:matchers",
        "//runtime/util:file_util",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "nvidia_npu",
    srcs = ["nvidia_npu.cc"],
    hdrs = ["nvidia_npu.h"],
    deps = [
        ":model_cache",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "//runtime/executor:executor_settings_base",
        "//runtime/util:nvidia_cache_env",
        "//runtime/util:nvidia_dispatch_library",
    ],
)

cc_test(
    name = "nvidia_npu_test",
    srcs = ["nvidia_npu_test.cc"],
    deps = [
        ":model_cache",
        ":nvidia_npu",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "//runtime/executor:executor_settings_base",
        "//runtime/util:nvidia_cache_env",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "nvidia_cuda_copy",
    srcs = ["nvidia_cuda_copy.cc"],
    hdrs = ["nvidia_cuda_copy.h"],
    linkopts = select({
        "@platforms//os:linux": ["-ldl"],
        "//conditions:default": [],
    }),
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_tensor_buffer_types",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/vendors/nvidia:cache_layout",
    ],
)

cc_test(
    name = "nvidia_cuda_copy_test",
    srcs = ["nvidia_cuda_copy_test.cc"],
    deps = [
        ":nvidia_cuda_copy",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_tensor_buffer_types",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/vendors/nvidia:cache_layout",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "model_utils",
    srcs = ["model_utils.cc"],
    hdrs = ["model_utils.h"],
    linkopts = select({
        "@platforms//os:android": ["-ldl"],
        "//conditions:default": [],
    }),
    deps = [
        ":litert_lm_engine_runner",
        ":litert_lm_runner",
        ":model_cache",
        ":model_resources",
        ":nvidia_npu",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c/options:litert_gpu_options",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc/options:litert_compiler_options",
        "@litert//litert/cc/options:litert_cpu_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "@litert//litert/cc/options:litert_runtime_options",
        "@litert//litert/experimental/custom_ops/bidirectional_lstm:bidirectional_lstm_custom_op",
        "//omni:omni_engine_header",
        "//runtime/components:model_resources",
        "//runtime/components:model_resources_litert_lm",
        "//runtime/components:model_resources_task",
        "//runtime/engine:engine_factory",
        "//runtime/engine:engine_interface",
        "//runtime/engine:engine_settings",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:litert_compiled_model_executor_utils",
        "//runtime/executor:llm_executor_io_types",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:llm_litert_compiled_model_executor_factory",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:token_cc_proto",
        "//runtime/util:file_format_util",
        "//runtime/util:litert_lm_loader",
        "//runtime/util:model_asset_bundle_resources",
        "//runtime/util:scoped_file",
        "//support/tokenizer",
        "//support/util:convert_tensor_buffer",
        "@litert//tflite/delegates/xnnpack:xnnpack_delegate_hdrs_only",
    ] + select({
        "//build_config:disable_huggingface_tokenizer": [
            "//support/tokenizer:huggingface_tokenizer_noop",
        ],
        "//conditions:default": [
            "//support/tokenizer:huggingface_tokenizer",
        ],
    }),
)

cc_test(
    name = "model_utils_test",
    srcs = ["model_utils_test.cc"],
    data = ["//runtime/testdata:test_lm_tflite_weights.litertlm"],
    deps = [
        ":model_cache",
        ":model_resources",
        ":model_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_common",
        "@litert//litert/c/options:litert_gpu_options",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/cc/options:litert_cpu_options",
        "@litert//litert/cc/options:litert_google_tensor_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "@litert//litert/cc/options:litert_qualcomm_options",
        "//omni:omni_engine_header",
        "//omni/testing:test_bundle_utils",
        "//runtime/components:model_resources",
        "//runtime/core:engine_advanced_impl",  # buildcleaner: keep
        "//runtime/engine:engine_settings",
        "//runtime/executor:executor_settings_base",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:speech2text_metadata_cc_proto",
        "//runtime/proto:text2image_metadata_cc_proto",
        "//support/util:test_utils",
        "@litert//tflite/delegates/xnnpack:xnnpack_delegate_hdrs_only",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "stage",
    hdrs = ["stage.h"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_test(
    name = "stage_test",
    srcs = ["stage_test.cc"],
    deps = [
        ":stage",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "sequenced",
    hdrs = ["sequenced.h"],
    deps = [
        "@com_google_absl//absl/status",
    ],
)

cc_library(
    name = "fan_out_stage",
    hdrs = [
        "fan_out_stage.h",
    ],
    deps = [
        ":sequenced",
        ":stage",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_library(
    name = "fan_in_stage",
    hdrs = [
        "fan_in_stage.h",
    ],
    deps = [
        ":sequenced",
        ":stage",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_test(
    name = "fan_out_fan_in_test",
    srcs = ["fan_out_fan_in_test.cc"],
    deps = [
        ":fan_in_stage",
        ":fan_out_stage",
        ":sequenced",
        ":stage",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "async_stage_scheduler",
    hdrs = ["async_stage_scheduler.h"],
    deps = [
        ":stage",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "//runtime/framework:threadpool",
    ],
)

cc_test(
    name = "async_stage_scheduler_test",
    srcs = ["async_stage_scheduler_test.cc"],
    deps = [
        ":async_stage_scheduler",
        ":stage",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "//runtime/framework:threadpool",
    ],
)

cc_library(
    name = "litert_runner",
    srcs = ["litert_runner.cc"],
    hdrs = ["litert_runner.h"],
    deps = [
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
    ],
)

cc_library(
    name = "mock_litert_runner",
    testonly = 1,
    hdrs = ["mock_litert_runner.h"],
    deps = [
        ":litert_runner",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_tensor_buffer",
    ],
)

cc_library(
    name = "litert_lm_runner",
    srcs = ["litert_lm_runner.cc"],
    hdrs = ["litert_lm_runner.h"],
    deps = [
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components:model_resources",
        "//runtime/executor:llm_executor_base",
        "//runtime/executor:llm_executor_io_types",
    ],
)

cc_library(
    name = "litert_lm_engine_runner",
    srcs = ["litert_lm_engine_runner.cc"],
    hdrs = ["litert_lm_engine_runner.h"],
    deps = [
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "//runtime/components:model_resources",
        "//runtime/engine:engine_interface",
        "//runtime/engine:engine_settings",
        "//runtime/engine:io_types",
    ],
)

cc_library(
    name = "mock_litert_lm_runner",
    testonly = 1,
    hdrs = ["mock_litert_lm_runner.h"],
    deps = [
        ":litert_lm_runner",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/executor:llm_executor_io_types",
    ],
)

cc_test(
    name = "litert_lm_runner_test",
    srcs = ["litert_lm_runner_test.cc"],
    deps = [
        ":mock_litert_lm_runner",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/executor:llm_executor_io_types",
    ],
)

cc_test(
    name = "litert_lm_engine_runner_test",
    srcs = ["litert_lm_engine_runner_test.cc"],
    deps = [
        ":litert_lm_engine_runner",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "//runtime/engine:engine_interface",
        "//runtime/engine:engine_settings",
        "//runtime/engine:io_types",
    ],
)

cc_library(
    name = "stateful_litert_runner",
    srcs = ["stateful_litert_runner.cc"],
    hdrs = ["stateful_litert_runner.h"],
    deps = [
        ":litert_runner",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
    ],
)

cc_library(
    name = "mock_stateful_litert_runner",
    testonly = 1,
    hdrs = ["mock_stateful_litert_runner.h"],
    deps = [
        ":stateful_litert_runner",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_tensor_buffer",
    ],
)

cc_test(
    name = "stateful_litert_runner_test",
    srcs = ["stateful_litert_runner_test.cc"],
    deps = [
        ":mock_litert_runner",
        ":stateful_litert_runner",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
    ],
)
