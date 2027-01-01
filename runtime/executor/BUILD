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
load("@bazel_skylib//lib:selects.bzl", "selects")
load("@bazel_skylib//rules:common_settings.bzl", "string_flag")

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//visibility:public",
    ],
)

licenses(["notice"])

cc_library(
    name = "audio_executor_settings",
    srcs = ["audio/audio_executor_settings.cc"],
    hdrs = ["audio/audio_executor_settings.h"],
    deps = [
        ":executor_settings_base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "//runtime/util:litert_status_util",
        "//runtime/util:scoped_file",
    ],
)

cc_test(
    name = "audio_executor_settings_test",
    srcs = ["audio/audio_executor_settings_test.cc"],
    deps = [
        ":audio_executor_settings",
        ":executor_settings_base",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/cc/internal:scoped_file",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "vision_executor_settings",
    srcs = ["vision/vision_executor_settings.cc"],
    hdrs = ["vision/vision_executor_settings.h"],
    deps = [
        ":executor_settings_base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "//runtime/util:litert_status_util",
        "//runtime/util:scoped_file",
    ],
)

cc_test(
    name = "vision_executor_settings_test",
    srcs = ["vision/vision_executor_settings_test.cc"],
    deps = [
        ":executor_settings_base",
        ":vision_executor_settings",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@litert//litert/cc/internal:scoped_file",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "executor_settings_base",
    srcs = ["executor_settings_base.cc"],
    hdrs = ["executor_settings_base.h"],
    defines = select({
        "//build_config:enable_apple_coreai": [
            "LITERT_LM_APPLE_COREAI_ENABLED",
        ],
        "//conditions:default": [],
    }),
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_common",
        "//runtime/util:data_stream",
        "//runtime/util:file_util",
        "//runtime/util:litert_status_util",
        "//runtime/util:memory_mapped_file",
        "//runtime/util:scoped_file",
    ],
)

cc_library(
    name = "executor_backend_registry",
    srcs = ["executor_backend_registry.cc"],
    hdrs = ["executor_backend_registry.h"],
    deps = [
        ":executor_settings_base",
        ":llm_executor",
        ":llm_executor_settings",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "//runtime/components:model_resources",
        "//runtime/util:litert_status_util",
        "//runtime/util:memory_mapped_file",
        "//runtime/util:scoped_file",
    ],
)

cc_test(
    name = "executor_backend_registry_test",
    srcs = ["executor_backend_registry_test.cc"],
    deps = [
        ":executor_backend_registry",
        ":executor_settings_base",
        ":llm_executor",
        ":llm_executor_io_types",
        ":llm_executor_settings",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "//runtime/components:model_resources",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:memory_mapped_file",
        "//runtime/util:test_utils",
    ],
)

cc_test(
    name = "executor_settings_base_test",
    srcs = ["executor_settings_base_test.cc"],
    data = ["//runtime/testdata"],
    deps = [
        ":executor_settings_base",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "//runtime/util:file_data_stream",
        "//runtime/util:file_util",
        "//runtime/util:memory_mapped_file",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "litert_compiled_model_executor_utils",
    srcs = ["litert_compiled_model_executor_utils.cc"],
    hdrs = ["litert_compiled_model_executor_utils.h"],
    defines = select({
        ":gpu_accelerator_webgpu_requested": ["LITERT_USE_WEBGPU_ACCELERATOR"],
        "//conditions:default": [],
    }),
    deps = [
        ":executor_settings_base",
        ":executor_stats",
        ":llm_executor_io_types",
        ":llm_executor_settings",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",  # build_cleaner: keep
        "@litert//litert/c:litert_any",
        "@litert//litert/c:litert_common",
        "@litert//litert/c:litert_compiled_model",
        "@litert//litert/c:litert_metrics",
        "@litert//litert/c/options:litert_gpu_options",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_expected",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/cc/options:litert_cpu_options",
        "@litert//litert/cc/options:litert_google_tensor_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "@litert//litert/cc/options:litert_mediatek_options",
        "@litert//litert/cc/options:litert_qualcomm_options",
        "//runtime/components:model_resources",
        "//runtime/components:model_resources_litert_lm",
        "//runtime/components:model_resources_task",
        "//runtime/components/embedding_lookup:embedding_lookup_end_of_multi_modal",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/components/embedding_lookup:embedding_lookup_text",
        "//runtime/proto:embedding_metadata_cc_proto",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:file_format_util",
        "//runtime/util:file_util",
        "//runtime/util:litert_lm_loader",
        "//runtime/util:litert_status_util",
        "//runtime/util:memory_mapped_file",
        "//runtime/util:model_asset_bundle_resources",
        "//runtime/util:scoped_file",
        "//runtime/util:tensor_buffer_util",
        "//schema/core:litertlm_header_schema",
        "@litert//tflite/delegates/xnnpack:xnnpack_delegate_hdrs_only",
        "@litert//tflite/schema:schema_fbs",
        "@litert//tflite/types:half",
    ] + select({
        "//build_config:enable_apple_coreai": [
            "@litert//litert/cc/options:litert_apple_coreai_options",
            "@litert//litert/tools/flags/vendors:apple_coreai_flags",
        ],
        "//conditions:default": [],
    }),
)

# Flags to configure the static GPU accelerator backend for Apple targets (iOS and macOS)
# and Android.
# By default, iOS uses Metal ("metal"), macOS uses WebGPU ("webgpu"), and Android uses OpenCL/OpenGL.
# Pass --//runtime/executor:gpu_accelerator=webgpu, =metal, or =none to
# override. Passing =none omits LiteRT-LM's default GPU accelerator dependency so downstream
# libraries can link their own LiteRT GPU accelerator target without duplicate
# LiteRtAcceleratorImpl symbols. Note that with =none, :default_static_gpu_samplers keeps the
# platform default GPU sampler; downstream callers whose accelerator publishes a different GPU
# backend must link a matching sampler or GPU sampling will silently fall back to CPU.
# This flag selects both the inference accelerator (below) and the GPU sampler linked by
# //runtime/components:default_static_gpu_samplers; the two must always
# agree on the backend.
string_flag(
    name = "gpu_accelerator",
    build_setting_default = "default",
    values = [
        "default",
        "metal",
        "none",
        "webgpu",
    ],
    visibility = ["//visibility:public"],
)

config_setting(
    name = "gpu_accelerator_none_setting",
    flag_values = {
        ":gpu_accelerator": "none",
    },
    visibility = ["//visibility:public"],
)

config_setting(
    name = "gpu_accelerator_webgpu_setting",
    flag_values = {
        ":gpu_accelerator": "webgpu",
    },
)

config_setting(
    name = "gpu_accelerator_webgpu_define",
    define_values = {"LITERT_GPU_ACCELERATOR": "webgpu"},
)

config_setting(
    name = "gpu_accelerator_webgpu_copt",
    values = {"copt": "-DLITERT_USE_WEBGPU_ACCELERATOR"},
)

selects.config_setting_group(
    name = "gpu_accelerator_webgpu_requested",
    match_any = [
        ":gpu_accelerator_webgpu_setting",
        ":gpu_accelerator_webgpu_define",
        ":gpu_accelerator_webgpu_copt",
    ],
)

config_setting(
    name = "gpu_accelerator_metal_setting",
    flag_values = {
        ":gpu_accelerator": "metal",
    },
)

config_setting(
    name = "gpu_accelerator_metal_define",
    define_values = {"LITERT_GPU_ACCELERATOR": "metal"},
)

selects.config_setting_group(
    name = "gpu_accelerator_metal_requested",
    match_any = [
        ":gpu_accelerator_metal_setting",
        ":gpu_accelerator_metal_define",
    ],
)

selects.config_setting_group(
    name = "android_webgpu",
    match_all = [
        "@platforms//os:android",
        ":gpu_accelerator_webgpu_requested",
    ],
)

selects.config_setting_group(
    name = "ios_webgpu",
    match_all = [
        "@platforms//os:ios",
        ":gpu_accelerator_webgpu_requested",
    ],
)

selects.config_setting_group(
    name = "macos_metal",
    match_all = [
        "@platforms//os:macos",
        ":gpu_accelerator_metal_requested",
    ],
)

# Dynamic GPU accelerator shared libraries bundled as runtime data when
# litert_runtime_link_mode=dynamic. Do not depend on this target directly; use
# :default_gpu_accelerator instead.
cc_library(
    name = "default_dynamic_gpu_accelerator",
    data = select({
        ":gpu_accelerator_none_setting": [],
        ":android_webgpu": [
            "@litert//litert/runtime/accelerators/gpu:ml_drift_gpu_accelerator_so",
        ],
        "@platforms//os:android": [
            "@litert//litert/runtime/accelerators/gpu:ml_drift_cl_gl_accelerator_so",
        ],
        ":macos_metal": [
            "@litert//litert/runtime/accelerators/gpu:ml_drift_metal_accelerator_dylib",
        ],
        "@platforms//os:macos": [
            "@litert//litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator_dylib",
        ],
        "@platforms//os:windows": [
            "@litert//litert/runtime/accelerators/gpu:libLiteRtWebGpuAccelerator",
        ],
        "@platforms//os:linux": [
            "@litert//litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator_so",
        ],
        "//conditions:default": [],
    }),
    tags = ["manual"],
    visibility = ["//visibility:private"],
    # Device TensorBuffer copies (e.g. `:webgpu_tensor_buffer_copy`) are
    # intentionally not linked here: they cast the accelerator's native buffer
    # handles, which must not cross the dynamically loaded accelerator library
    # boundary, so dynamic builds keep the host-memory copy until LiteRT
    # provides a TensorBuffer device copy API (b/582556349).
)

# Statically linked GPU accelerator libraries used by default when
# litert_runtime_link_mode is not dynamic. Do not depend on this target
# directly; use :default_gpu_accelerator instead.
cc_library(
    name = "default_static_gpu_accelerator",
    visibility = ["//visibility:private"],
    deps = select({
        ":gpu_accelerator_none_setting": [],
        ":android_webgpu": [
            "@litert//litert/runtime/accelerators/gpu:ml_drift_gpu_accelerator",
            "//runtime/util:webgpu_tensor_buffer_copy",
        ],
        "@platforms//os:android": [
            "@litert//litert/runtime/accelerators/gpu:ml_drift_cl_gl_accelerator",
        ],
        ":ios_webgpu": [
            "@litert//litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator",
            "//runtime/util:webgpu_tensor_buffer_copy",
        ],
        ":macos_metal": [
            "@litert//litert/runtime/accelerators/gpu:ml_drift_metal_accelerator",
        ],
        "@platforms//os:ios": [
            "@litert//litert/runtime/accelerators/gpu:ml_drift_metal_accelerator",
        ],
        "//conditions:default": [
            "@litert//litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator",
            "//runtime/util:webgpu_tensor_buffer_copy",
        ],
    }),
)

# Default GPU accelerator target for LiteRT-LM. Selects the dynamic GPU
# accelerator shared library when litert_runtime_link_mode=dynamic and the
# statically linked GPU accelerator otherwise.
alias(
    name = "default_gpu_accelerator",
    actual = select({
        # If CAPI is linked dynamically, need to link the accelerator dynamically as well.
        "@litert//litert:litert_runtime_link_mode_dynamic": ":default_dynamic_gpu_accelerator",
        "//conditions:default": ":default_static_gpu_accelerator",
    }),
)

cc_library(
    name = "llm_litert_compiled_model_cache_utils",
    srcs = ["llm_litert_compiled_model_cache_utils.cc"],
    hdrs = ["llm_litert_compiled_model_cache_utils.h"],
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_expected",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
    ],
)

cc_test(
    name = "litert_compiled_model_executor_utils_test",
    srcs = ["litert_compiled_model_executor_utils_test.cc"],
    data = [
        "//runtime/components/testdata",
        "//runtime/testdata",
    ],
    deps = [
        ":executor_settings_base",
        ":litert_compiled_model_executor_utils",
        "@com_google_googletest//:gtest_main",
        "@litert//litert/test:matchers",
        "@litert//tflite/converter:allocation",
        "@litert//tflite/schema:schema_fbs",
        "//runtime/components:model_resources",
        "//runtime/util:litert_lm_loader",
        "//runtime/util:memory_mapped_file",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
    ],
)

cc_test(
    name = "llm_litert_compiled_model_cache_utils_test",
    srcs = ["llm_litert_compiled_model_cache_utils_test.cc"],
    deps = [
        ":llm_litert_compiled_model_cache_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/test:matchers",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "llm_litert_compiled_model_executor",
    srcs = ["llm_litert_compiled_model_executor.cc"],
    hdrs = ["llm_litert_compiled_model_executor.h"],
    deps = [
        ":common_utils",
        ":executor_settings_base",
        ":executor_stats",
        ":litert_compiled_model_executor_utils",
        ":llm_executor",
        ":llm_executor_io_types",
        ":llm_executor_processed_tokens",
        ":llm_executor_settings",
        ":llm_executor_settings_utils",
        ":llm_litert_compiled_model_cache_utils",
        ":llm_litert_mtp_drafter",
        ":llm_litert_verifier",
        ":llm_processed_context",
        ":mtp_gating_policy",
        ":nvidia_mtp_drafter_support",
        ":nvidia_token_table_support",
        ":nvidia_vision_init_order_latch",
        ":nvidia_weight_streaming_support",
        ":run_options",
        ":speculative_decoding_controller",
        ":speculative_decoding_mode",
        ":state_interface",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_common",  # buildcleaner: keep
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_expected",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_profiler",  # buildcleaner: keep
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/cc/internal:litert_handle",  # buildcleaner: keep
        "@litert//litert/cc/options:litert_google_tensor_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "@litert//litert/cc/options:litert_intel_openvino_options",
        "@litert//litert/cc/options:litert_mediatek_options",
        "@litert//litert/cc/options:litert_qualcomm_options",
        "@litert//litert/cc/options:litert_samsung_options",
        "//runtime/components:lora_manager",
        "//runtime/components:model_resources",
        "//runtime/components:random_state",
        "//runtime/components:sampler",
        "//runtime/components:sampler_params_util",
        "//runtime/components:sampling_uniforms",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor/litert:state",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
        "//runtime/util:log_tensor_buffer",
        "//runtime/util:lora_util",
        "//runtime/util:tensor_buffer_util",
    ],
)

cc_test(
    name = "llm_litert_compiled_model_executor_test",
    size = "large",
    srcs = ["llm_litert_compiled_model_executor_test.cc"],
    data = [
        "//runtime/testdata",
    ],
    tags = [
        # Runs in presubmit as the GPU executor smoke test; other GPU tests are
        # nopresubmit.
        "noasan",
        "nomsan",
        "notsan",
        "nowindows",
        "requires-gpu-sm90-full",
    ],
    deps = [
        ":default_gpu_accelerator",
        ":executor_settings_base",
        ":executor_stats",
        ":litert_compiled_model_executor_utils",
        ":llm_executor_io_types",
        ":llm_executor_settings",
        ":llm_executor_settings_utils",
        ":llm_litert_compiled_model_executor",
        ":llm_litert_mtp_drafter",
        ":llm_litert_verifier",
        ":run_options_test_util",
        ":speculative_decoding_mode",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/test:matchers",
        "//runtime/components:model_resources",
        "//runtime/components:model_resources_litert_lm",
        "//runtime/components:random_state",
        "//runtime/components:sampler",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:fake_constraint",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_lm_loader",
        "//runtime/util:litert_status_util",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "llm_litert_compiled_model_executor_checksum_fake_lm_test",
    srcs = ["llm_litert_compiled_model_executor_checksum_fake_lm_test.cc"],
    data = ["//runtime/testdata:checksum_fake_lm_models"],
    deps = [
        ":executor_settings_base",
        ":executor_stats",
        ":llm_executor_base",
        ":llm_executor_io_types",
        ":llm_executor_settings",
        ":llm_litert_compiled_model_executor",
        ":speculative_decoding_mode",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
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
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/constrained_decoding:fake_constraint",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "llm_processed_context",
    hdrs = ["llm_processed_context.h"],
    deps = [
        ":llm_executor_io_types",
        ":llm_executor_processed_tokens",
        ":state_interface",
    ],
)

cc_library(
    name = "llm_litert_compiled_model_executor_factory",
    srcs = ["llm_litert_compiled_model_executor_factory.cc"],
    hdrs = ["llm_litert_compiled_model_executor_factory.h"],
    defines = select({
        "//build_config:disable_npu_backend": ["LITERT_DISABLE_NPU"],
        "//conditions:default": [],
    }),
    deps = [
        ":executor_settings_base",
        ":litert_compiled_model_executor_utils",
        ":llm_executor",
        ":llm_executor_settings",
        ":llm_litert_compiled_model_executor",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "//runtime/components:model_resources",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:litert_status_util",
    ] + select({
        "//build_config:disable_npu_backend": [],
        "//conditions:default": [":llm_litert_npu_compiled_model_executor"],
    }),
)

cc_test(
    name = "llm_litert_compiled_model_executor_factory_test",
    srcs = ["llm_litert_compiled_model_executor_factory_test.cc"],
    data = [
        "//runtime/testdata",
    ],
    deps = [
        ":executor_settings_base",
        ":litert_compiled_model_executor_utils",
        ":llm_executor_settings",
        ":llm_executor_settings_utils",
        ":llm_litert_compiled_model_executor_factory",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_model",
        "@litert//litert/test:matchers",
        "//runtime/components:model_resources",
        "//runtime/components:model_resources_litert_lm",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:litert_lm_loader",
        "//runtime/util:litert_status_util",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "fake_llm_executor",
    testonly = 1,
    srcs = ["fake_llm_executor.cc"],
    hdrs = ["fake_llm_executor.h"],
    deps = [
        ":executor_settings_base",
        ":llm_executor",
        ":llm_executor_io_types",
        ":llm_executor_processed_tokens",
        ":llm_executor_settings",
        ":speculative_decoding_mode",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
    ],
)

cc_test(
    name = "fake_llm_executor_test",
    srcs = ["fake_llm_executor_test.cc"],
    tags = ["requires-mac-inputs:hard"],  # Required for running on Forge on Mac.
    deps = [
        ":fake_llm_executor",
        ":llm_executor_base",
        ":llm_executor_io_types",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/test:matchers",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/constrained_decoding:fake_constraint",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "llm_executor",
    hdrs = ["llm_executor.h"],
    deps = [
        ":llm_executor_base",
    ],
)

cc_library(
    name = "llm_executor_base",
    hdrs = ["llm_executor_base.h"],
    deps = [
        ":executor_stats",
        ":llm_executor_io_types",
        ":llm_executor_processed_tokens",
        ":llm_executor_settings",
        ":run_options",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_tensor_buffer",
        "//support/util:io_types",
    ],
)

cc_library(
    name = "run_options",
    hdrs = ["run_options.h"],
    deps = [
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@litert//litert/cc:litert_options",
    ],
)

cc_library(
    name = "run_options_test_util",
    testonly = True,
    hdrs = ["run_options_test_util.h"],
    deps = [
        ":run_options",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@litert//litert/c:litert_opaque_options",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_opaque_options",
        "@litert//litert/cc:litert_options",
    ],
)

cc_test(
    name = "run_options_test",
    srcs = ["run_options_test.cc"],
    deps = [
        ":run_options",
        ":run_options_test_util",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@litert//litert/cc:litert_options",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "llm_litert_npu_compiled_model_executor",
    srcs = ["llm_litert_npu_compiled_model_executor.cc"],
    hdrs = ["llm_litert_npu_compiled_model_executor.h"],
    deps = [
        ":executor_settings_base",
        ":litert_compiled_model_executor_utils",
        ":llm_executor",
        ":llm_executor_io_types",
        ":llm_executor_processed_tokens",
        ":llm_executor_settings",
        ":llm_processed_context",
        ":run_options",
        ":speculative_decoding_mode",
        ":state_interface",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_common",
        "@litert//litert/c:litert_model_types",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_expected",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "//runtime/components:model_resources",
        "//runtime/components:random_state",
        "//runtime/components:sampler",
        "//runtime/components:sampler_factory",
        "//runtime/components:sampler_params_util",
        "//runtime/components:sampling_uniforms",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/executor/litert:legacy_map_state",
        "//runtime/executor/npu:llm_litert_npu_compiled_model_executor_utils",
        "//runtime/executor/npu:llm_litert_npu_dynamism",
        "//runtime/executor/npu:llm_litert_npu_embedder",
        "//runtime/executor/npu:llm_litert_npu_kv_cache",
        "//runtime/executor/npu:llm_litert_npu_mask",
        "//runtime/executor/npu:llm_litert_npu_ring_buffer_state",
        "//runtime/executor/npu:llm_litert_npu_rope",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:llm_model_type_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
        "//runtime/util:tensor_buffer_util",
    ],
)

cc_test(
    name = "llm_litert_npu_compiled_model_executor_test",
    srcs = ["llm_litert_npu_compiled_model_executor_test.cc"],
    deps = [
        ":executor_settings_base",
        ":llm_executor_io_types",
        ":llm_executor_processed_tokens",
        ":llm_executor_settings",
        ":llm_litert_npu_compiled_model_executor",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_environment_options",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "//runtime/components:model_resources",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:fake_constraint",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:test_utils",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "llm_executor_processed_tokens",
    srcs = ["llm_executor_processed_tokens.cc"],
    hdrs = ["llm_executor_processed_tokens.h"],
    deps = [
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "llm_executor_processed_tokens_test",
    srcs = ["llm_executor_processed_tokens_test.cc"],
    deps = [
        ":llm_executor_processed_tokens",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "llm_executor_settings",
    srcs = ["llm_executor_settings.cc"],
    hdrs = ["llm_executor_settings.h"],
    deps = [
        ":executor_settings_base",
        ":mtp_gating_policy",
        ":speculative_decoding_mode",
        ":ynnpack_mode",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:litert_status_util",
        "//runtime/util:logging",
    ],
)

cc_test(
    name = "llm_executor_settings_test",
    srcs = ["llm_executor_settings_test.cc"],
    data = ["//runtime/testdata"],
    deps = [
        ":executor_settings_base",
        ":llm_executor_settings",
        ":mtp_gating_policy",
        ":speculative_decoding_mode",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "llm_executor_settings_utils",
    srcs = ["llm_executor_settings_utils.cc"],
    hdrs = ["llm_executor_settings_utils.h"],
    # LiteRT links YNNPACK under the same setting, so YnnpackMode::kAuto enables
    # YNNPACK only in builds that have it.
    local_defines = select({
        "@litert//litert/build_common:litert_enable_ynnpack": ["LITERT_HAS_YNNPACK"],
        "//conditions:default": [],
    }),
    deps = [
        ":executor_settings_base",
        ":litert_compiled_model_executor_utils",
        ":llm_executor_settings",
        ":ynnpack_mode",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc/options:litert_cpu_options",
        "@litert//litert/cc/options:litert_google_tensor_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "@litert//litert/cc/options:litert_intel_openvino_options",
        "@litert//litert/cc/options:litert_mediatek_options",
        "@litert//litert/cc/options:litert_qualcomm_options",
        "@litert//litert/cc/options:litert_samsung_options",
        "@litert//litert/experimental/custom_ops/gated_delta_net:gated_delta_update_litert_custom_op",
        "//runtime/components:model_resources",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:file_util",
        "//runtime/util:litert_status_util",
        "//runtime/util:model_type_utils",
    ],
)

cc_test(
    name = "llm_executor_settings_utils_test",
    srcs = ["llm_executor_settings_utils_test.cc"],
    data = ["//runtime/testdata"],
    local_defines = select({
        "@litert//litert/build_common:litert_enable_ynnpack": ["LITERT_HAS_YNNPACK"],
        "//conditions:default": [],
    }),
    deps = [
        ":executor_settings_base",
        ":llm_executor_settings",
        ":llm_executor_settings_utils",
        ":ynnpack_mode",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers",
        "@litert//litert/c:litert_common",
        "@litert//litert/c/options:litert_gpu_options",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc/options:litert_cpu_options",
        "@litert//litert/cc/options:litert_google_tensor_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "@litert//litert/cc/options:litert_intel_openvino_options",
        "@litert//litert/cc/options:litert_mediatek_options",
        "@litert//litert/cc/options:litert_qualcomm_options",
        "@litert//litert/cc/options:litert_samsung_options",
        "@litert//litert/test:matchers",
        "//runtime/components:model_resources",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:llm_model_type_cc_proto",
        "//runtime/util:file_util",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
        "@litert//tflite/schema:schema_fbs",
    ] + select({
        "//build_config:enable_apple_coreai": [
            "@litert//litert/cc/options:litert_apple_coreai_options",
        ],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "speculative_decoding_mode",
    hdrs = ["speculative_decoding_mode.h"],
    deps = [
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "ynnpack_mode",
    hdrs = ["ynnpack_mode.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "ynnpack_mode_test",
    srcs = ["ynnpack_mode_test.cc"],
    deps = [
        ":ynnpack_mode",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "llm_executor_io_types",
    srcs = ["llm_executor_io_types.cc"],
    hdrs = ["llm_executor_io_types.h"],
    deps = [
        ":llm_executor_processed_tokens",
        ":llm_executor_settings",
        ":speculative_decoding_mode",
        ":state_interface",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components:random_state",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/util:logging_tensor_buffer",
    ],
)

cc_test(
    name = "llm_executor_io_types_test",
    srcs = ["llm_executor_io_types_test.cc"],
    deps = [
        ":llm_executor_io_types",
        ":speculative_decoding_mode",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_tensor_buffer_types",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components:random_state",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:fake_constraint",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "vision_executor",
    hdrs = ["vision/vision_executor.h"],
    deps = [":vision_executor_base"],
)

cc_library(
    name = "executor_stats",
    srcs = ["executor_stats.cc"],
    hdrs = ["executor_stats.h"],
    deps = [
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
    ],
)

cc_test(
    name = "executor_stats_test",
    srcs = ["executor_stats_test.cc"],
    deps = [
        ":executor_stats",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/time",
    ],
)

cc_library(
    name = "vision_executor_base",
    hdrs = ["vision/vision_executor_base.h"],
    deps = [
        ":executor_settings_base",
        ":executor_stats",
        ":llm_executor_io_types",
        ":run_options",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/engine:io_types",
    ],
)

cc_library(
    name = "vision_litert_compiled_model_executor",
    srcs = [
        "nvidia_vision_executor_support.cc",
        "vision_litert_compiled_model_executor.cc",
    ],
    hdrs = [
        "nvidia_vision_executor_support.h",
        "vision_litert_compiled_model_executor.h",
    ],
    deps = [
        ":cancellation_latch",
        ":executor_settings_base",
        ":executor_stats",
        ":litert_compiled_model_executor_utils",
        ":llm_executor_io_types",
        ":nvidia_vision_init_order_latch",
        ":run_options",
        ":vision_executor",
        ":vision_executor_settings",
        ":vision_executor_utils",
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
        "@com_google_absl//absl/types:span",
        "@litert//litert/c/options:litert_gpu_options",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_environment_options",
        "@litert//litert/cc:litert_expected",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/cc/options:litert_cpu_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "@litert//litert/cc/options:litert_qualcomm_options",
        "//runtime/components:model_resources",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/engine:io_types",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
        "//runtime/util:nvidia_cache_env",
        "//runtime/util:nvidia_dispatch_library",
    ],
)

cc_library(
    name = "cancellation_latch",
    srcs = ["cancellation_latch.cc"],
    hdrs = ["cancellation_latch.h"],
    deps = [
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_compiled_model",
    ],
)

cc_test(
    name = "cancellation_latch_test",
    srcs = ["cancellation_latch_test.cc"],
    deps = [
        ":cancellation_latch",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "vision_litert_compiled_model_executor_test",
    srcs = ["vision_litert_compiled_model_executor_test.cc"],
    data = ["//runtime/testdata"],
    deps = [
        ":executor_settings_base",
        ":executor_stats",
        ":llm_executor_io_types",
        ":run_options_test_util",
        ":vision_executor_settings",
        ":vision_litert_compiled_model_executor",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/test:matchers",
        "//runtime/components:model_resources",
        "//runtime/components:model_resources_litert_lm",
        "//runtime/util:litert_lm_loader",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "audio_executor",
    hdrs = ["audio/audio_executor.h"],
    deps = [":audio_executor_base"],
)

cc_library(
    name = "audio_executor_base",
    hdrs = ["audio/audio_executor_base.h"],
    deps = [
        ":executor_settings_base",
        ":executor_stats",
        ":llm_executor_io_types",
        ":run_options",
        "@com_google_absl//absl/status:statusor",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/engine:io_types",
    ],
)

cc_library(
    name = "embedding_executor_settings",
    srcs = ["embedding/embedding_executor_settings.cc"],
    hdrs = ["embedding/embedding_executor_settings.h"],
    deps = [
        ":executor_settings_base",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "//runtime/util:scoped_file",
    ],
)

cc_test(
    name = "embedding_executor_settings_test",
    srcs = ["embedding/embedding_executor_settings_test.cc"],
    deps = [
        ":embedding_executor_settings",
        ":executor_settings_base",
        "@com_google_googletest//:gtest_main",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "embedding_executor_base",
    hdrs = ["embedding/embedding_executor_base.h"],
    deps = [
        ":executor_stats",
        ":llm_executor_io_types",
        ":run_options",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/cc:litert_environment",
    ],
)

cc_library(
    name = "embedding_litert_compiled_model_executor_utils",
    srcs = ["embedding_litert_compiled_model_executor_utils.cc"],
    hdrs = ["embedding_litert_compiled_model_executor_utils.h"],
    visibility = ["//visibility:private"],
    deps = [
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
    ],
)

cc_test(
    name = "embedding_litert_compiled_model_executor_utils_test",
    srcs = ["embedding_litert_compiled_model_executor_utils_test.cc"],
    deps = [
        ":embedding_litert_compiled_model_executor_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/util:test_utils",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "embedding_litert_compiled_model_executor",
    srcs = ["embedding_litert_compiled_model_executor.cc"],
    hdrs = ["embedding_litert_compiled_model_executor.h"],
    deps = [
        ":cancellation_latch",
        ":embedding_executor_base",
        ":embedding_executor_settings",
        ":embedding_litert_compiled_model_executor_utils",
        ":executor_settings_base",
        ":executor_stats",
        ":litert_compiled_model_executor_utils",
        ":llm_executor_io_types",
        ":run_options",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:btree",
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
        "@litert//litert/c:litert_common",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_expected",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc/options:litert_cpu_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "@litert//litert/cc/options:litert_qualcomm_options",
        "//runtime/components:model_resources",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/components/embedding_lookup:embedding_lookup_text",
        "//runtime/proto:embedding_metadata_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:data_stream",
        "//runtime/util:litert_status_util",
        "//runtime/util:streamed_weights_uploader",
    ],
)

cc_test(
    name = "embedding_litert_compiled_model_executor_test",
    srcs = ["embedding_litert_compiled_model_executor_test.cc"],
    deps = [
        ":embedding_executor_base",
        ":embedding_executor_settings",
        ":embedding_litert_compiled_model_executor",
        ":executor_settings_base",
        ":executor_stats",
        ":llm_executor_io_types",
        ":run_options_test_util",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
        "@litert//litert/c:litert_tensor_buffer_types",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/test:matchers",
        "//runtime/components:model_resources",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "audio_litert_compiled_model_executor",
    srcs = ["audio_litert_compiled_model_executor.cc"],
    hdrs = ["audio_litert_compiled_model_executor.h"],
    deps = [
        ":audio_executor",
        ":audio_executor_settings",
        ":audio_executor_utils",
        ":common_utils",
        ":executor_settings_base",
        ":executor_stats",
        ":litert_compiled_model_executor_utils",
        ":llm_executor_io_types",
        ":run_options",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c/options:litert_gpu_options",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/cc/options:litert_cpu_options",
        "@litert//litert/cc/options:litert_google_tensor_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "@litert//litert/cc/options:litert_qualcomm_options",
        "//runtime/components:lora_manager",
        "//runtime/components:model_resources",
        "//runtime/engine:io_types",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
        "//runtime/util:lora_util",
        "@litert//tflite/types:half",
    ],
)

cc_test(
    name = "audio_litert_compiled_model_executor_test",
    srcs = ["audio_litert_compiled_model_executor_test.cc"],
    data = ["//runtime/testdata"],
    tags = ["requires-mac-inputs:hard"],  # Required for running on Forge on Mac.
    deps = [
        ":audio_executor_settings",
        ":audio_litert_compiled_model_executor",
        ":executor_settings_base",
        ":executor_stats",
        ":llm_executor_io_types",
        ":run_options_test_util",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_common",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "//runtime/components:model_resources",
        "//runtime/components:model_resources_litert_lm",
        "//runtime/util:litert_lm_loader",
        "//runtime/util:litert_status_util",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "audio_executor_utils",
    srcs = ["audio/audio_executor_utils.cc"],
    hdrs = ["audio/audio_executor_utils.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "//runtime/components:model_resources",
        "//runtime/engine:io_types",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:litert_status_util",
    ],
)

cc_test(
    name = "audio_executor_utils_test",
    srcs = ["audio/audio_executor_utils_test.cc"],
    data = ["//runtime/testdata"],
    deps = [
        ":audio_executor_utils",
        ":executor_settings_base",
        ":litert_compiled_model_executor_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/cc:litert_model",
        "//runtime/components:model_resources",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "vision_executor_utils",
    srcs = ["vision/vision_executor_utils.cc"],
    hdrs = ["vision/vision_executor_utils.h"],
    deps = [
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "//runtime/components:model_resources",
        "//runtime/engine:io_types",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:litert_status_util",
    ],
)

cc_test(
    name = "vision_executor_utils_test",
    srcs = ["vision/vision_executor_utils_test.cc"],
    data = ["//runtime/testdata"],
    deps = [
        ":executor_settings_base",
        ":litert_compiled_model_executor_utils",
        ":vision_executor_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers//:runtime_cc",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_model",
        "@litert//litert/test:matchers",
        "//runtime/components:model_resources",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "model_signature_utils",
    srcs = ["model_signature_utils.cc"],
    hdrs = ["model_signature_utils.h"],
    deps = [
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "//runtime/components:model_resources",
        "//runtime/proto:embedding_metadata_cc_proto",
        "//runtime/util:litert_status_util",
    ],
)

cc_test(
    name = "model_signature_utils_test",
    srcs = ["model_signature_utils_test.cc"],
    deps = [
        ":model_signature_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@flatbuffers//:runtime_cc",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_model",
        "@litert//litert/test:matchers",
        "//runtime/components:model_resources",
        "//runtime/proto:embedding_metadata_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",  # buildcleaner: keep
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "magic_number_configs_helper",
    srcs = ["magic_number_configs_helper.cc"],
    hdrs = ["magic_number_configs_helper.h"],
    deps = [
        ":llm_executor_settings",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@litert//litert/c:litert_common",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_environment_options",
        "@litert//litert/cc:litert_expected",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc/options:litert_magic_number_options",
        "//runtime/components:model_resources",
        "//runtime/proto:llm_metadata_cc_proto",
    ],
)

cc_test(
    name = "magic_number_configs_helper_test",
    srcs = ["magic_number_configs_helper_test.cc"],
    data = ["//runtime/testdata"],
    deps = [
        ":executor_settings_base",
        ":llm_executor_settings",
        ":magic_number_configs_helper",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "//runtime/components:model_resources",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:litert_status_util",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",  # buildcleaner: keep
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "nvidia_mtp_drafter_support",
    srcs = ["nvidia_mtp_drafter_support.cc"],
    hdrs = ["nvidia_mtp_drafter_support.h"],
    deps = [
        ":executor_settings_base",
        ":litert_compiled_model_executor_utils",
        ":llm_executor_settings",
        ":nvidia_vision_init_order_latch",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_layout",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_environment_options",
        "@litert//litert/cc:litert_expected",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_opaque_options",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_requirements",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/cc/internal:litert_shared_library",
        "@litert//litert/vendors/nvidia:cache_layout",
        "@litert//litert/vendors/nvidia/dispatch:greedy_sampler_c_api",
        "@litert//litert/vendors/nvidia/dispatch:step_sampler_c_api",
        "@litert//litert/vendors/nvidia/dispatch:topk_candidates_c_api",
        "//runtime/components:sampler",
        "//runtime/components:sampler_factory",
        "//runtime/components:sampler_params_util",
        "//runtime/components:sampling_cpu_util",
        "//runtime/components:sampling_uniforms",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:litert_status_util",
        "//runtime/util:nvidia_cache_env",
        "//runtime/util:nvidia_dispatch_library",
    ],
)

cc_library(
    name = "nvidia_token_table_support",
    srcs = ["nvidia_token_table_support.cc"],
    hdrs = ["nvidia_token_table_support.h"],
    deps = [
        ":litert_compiled_model_executor_utils",
        ":nvidia_mtp_drafter_support",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/c:litert_common",
        "@litert//litert/c:litert_model",
        "@litert//litert/c:litert_model_types",
        "@litert//litert/c:litert_op_code",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc/internal:litert_shared_library",
        "@litert//litert/vendors/nvidia/dispatch:token_table_c_api",
        "//runtime/components:model_resources",
        "//runtime/proto:llm_metadata_cc_proto",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "nvidia_weight_streaming_support",
    srcs = ["nvidia_weight_streaming_support.cc"],
    hdrs = ["nvidia_weight_streaming_support.h"],
    deps = [
        ":llm_executor_settings",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc/options:litert_weight_streaming_options",
        "@litert//weight_loader/streaming:stream_packing",
        "//runtime/components:model_resources",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:litert_status_util",
        "//runtime/util:logging",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "nvidia_weight_streaming_support_test",
    srcs = ["nvidia_weight_streaming_support_test.cc"],
    data = ["//runtime/testdata"],
    deps = [
        ":executor_settings_base",
        ":litert_compiled_model_executor_utils",
        ":llm_executor_settings",
        ":llm_executor_settings_utils",
        ":llm_litert_compiled_model_executor",
        ":nvidia_weight_streaming_support",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers",
        "@litert//litert/c:litert_common",
        "@litert//litert/c:litert_opaque_options",
        "@litert//litert/c:litert_options",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc/options:litert_weight_streaming_options",
        "@litert//litert/core:options",
        "@litert//litert/test:matchers",
        "@litert//weight_loader/streaming:stream_packing",
        "//runtime/components:model_resources",
        "//runtime/components:model_resources_litert_lm",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:litert_lm_loader",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
        "//support/tokenizer",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "nvidia_pixtral_image_preprocess",
    srcs = ["nvidia_pixtral_image_preprocess.cc"],
    hdrs = ["nvidia_pixtral_image_preprocess.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "//runtime/components/preprocessor:image_preprocessor",
        "//runtime/components/preprocessor:pil_resize",
    ],
)

cc_test(
    name = "nvidia_pixtral_image_preprocess_test",
    srcs = ["nvidia_pixtral_image_preprocess_test.cc"],
    deps = [
        ":nvidia_pixtral_image_preprocess",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "//runtime/components/preprocessor:image_preprocessor",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "nvidia_radio_image_preprocess",
    srcs = ["nvidia_radio_image_preprocess.cc"],
    hdrs = ["nvidia_radio_image_preprocess.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "//runtime/components/preprocessor:image_preprocessor",
        "//runtime/components/preprocessor:pil_resize",
    ],
)

cc_test(
    name = "nvidia_radio_image_preprocess_test",
    srcs = ["nvidia_radio_image_preprocess_test.cc"],
    deps = [
        ":nvidia_radio_image_preprocess",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "//runtime/components/preprocessor:image_preprocessor",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "nvidia_vision_frontend_image_preprocessor",
    srcs = ["nvidia_vision_frontend_image_preprocessor.cc"],
    hdrs = ["nvidia_vision_frontend_image_preprocessor.h"],
    deps = [
        ":nvidia_pixtral_image_preprocess",
        ":nvidia_radio_image_preprocess",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components/preprocessor:image_preprocessor",
        "//runtime/util:convert_tensor_buffer",
        "//support/util:io_types",
    ],
)

cc_test(
    name = "nvidia_vision_frontend_image_preprocessor_test",
    srcs = ["nvidia_vision_frontend_image_preprocessor_test.cc"],
    deps = [
        ":nvidia_pixtral_image_preprocess",
        ":nvidia_radio_image_preprocess",
        ":nvidia_vision_frontend_image_preprocessor",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/test:matchers",
        "//runtime/components/preprocessor:image_preprocessor",
        "//runtime/components/preprocessor:image_preprocessor_impl",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
        "//support/util:io_types",
    ],
)

cc_library(
    name = "nvidia_vision_frontend_metadata",
    srcs = ["nvidia_vision_frontend_metadata.cc"],
    hdrs = ["nvidia_vision_frontend_metadata.h"],
    deps = [
        ":nvidia_pixtral_image_preprocess",
        ":nvidia_radio_image_preprocess",
        ":nvidia_vision_frontend_image_preprocessor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "//runtime/components/preprocessor:image_preprocessor",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:llm_model_type_cc_proto",
    ],
)

cc_test(
    name = "nvidia_vision_frontend_metadata_test",
    srcs = ["nvidia_vision_frontend_metadata_test.cc"],
    deps = [
        ":nvidia_vision_frontend_metadata",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@nlohmann_json//:json",
        "@litert//litert/cc:litert_layout",
        "//runtime/conversation:io_types",
        "//runtime/conversation/model_data_processor:generic_data_processor",
        "//runtime/conversation/model_data_processor:generic_data_processor_config",
        "//runtime/conversation/model_data_processor:model_data_processor_factory",
        "//runtime/conversation/model_data_processor:multimodal_processor_helper",
        "//runtime/conversation/model_data_processor:processor_test_utils",
        "//runtime/engine:io_types",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:llm_model_type_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "nvidia_vision_init_order_latch",
    srcs = ["nvidia_vision_init_order_latch.cc"],
    hdrs = ["nvidia_vision_init_order_latch.h"],
    deps = [
        ":executor_settings_base",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "//runtime/util:nvidia_cache_env",
    ],
)

cc_test(
    name = "nvidia_vision_init_order_latch_test",
    srcs = ["nvidia_vision_init_order_latch_test.cc"],
    deps = [
        ":executor_settings_base",
        ":nvidia_vision_init_order_latch",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "//runtime/util:nvidia_cache_env",
        "//runtime/util:test_utils",
    ],
)

cc_test(
    name = "nvidia_vision_executor_support_test",
    srcs = ["nvidia_vision_executor_support_test.cc"],
    deps = [
        ":executor_settings_base",
        ":llm_executor_io_types",
        ":vision_executor_settings",
        ":vision_litert_compiled_model_executor",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/test:matchers",
        "//runtime/components:model_resources",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:nvidia_cache_env",
        "//runtime/util:test_utils",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "nvidia_token_table_support_test",
    srcs = ["nvidia_token_table_support_test.cc"],
    deps = [
        ":nvidia_token_table_support",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_model",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "nvidia_mtp_drafter_support_test",
    srcs = ["nvidia_mtp_drafter_support_test.cc"],
    data = [
        "//runtime/testdata",
    ],
    deps = [
        ":executor_settings_base",
        ":llm_executor_settings",
        ":nvidia_mtp_drafter_support",
        ":nvidia_vision_init_order_latch",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_environment_options",
        "@litert//litert/cc:litert_expected",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_opaque_options",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_requirements",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/test:matchers",
        "@litert//litert/vendors/nvidia:cache_layout",
        "//runtime/components:sampler_factory",
        "//runtime/components:sampling_cpu_util",
        "//runtime/components:sampling_uniforms",
        "//runtime/components:top_p_cpu_sampler",
        "//runtime/components/constrained_decoding:litert_logit_mask_runner",
        "//runtime/components/constrained_decoding:logit_mask",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
        "@litert//tflite/types:half",
    ],
)

cc_test(
    name = "nvidia_mtp_candidates_integration_test",
    srcs = ["nvidia_mtp_candidates_integration_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":executor_settings_base",
        ":nvidia_mtp_drafter_support",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/log:globals",
        "@com_google_absl//absl/log:log_entry",
        "@com_google_absl//absl/log:log_sink",
        "@com_google_absl//absl/log:log_sink_registry",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "@litert//litert/c/internal:litert_runtime_context_testonly",
        "@litert//litert/c/internal:litert_tensor_buffer_registry",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_environment_options",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/cc/internal:litert_shared_library",
        "@litert//litert/test:matchers",
        "@litert//litert/vendors/c:litert_dispatch_c_api_testonly",
        "@litert//litert/vendors/nvidia:cache_layout",
        "//runtime/components:sampler",
        "//runtime/components:sampling_uniforms",
        "//runtime/components:top_p_cpu_sampler",
        "//runtime/components/constrained_decoding:litert_logit_mask_runner",
        "//runtime/components/constrained_decoding:logit_mask",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
        "@litert//tflite/types:half",
    ],
)

cc_library(
    name = "mtp_gating_policy",
    srcs = ["mtp_gating_policy.cc"],
    hdrs = ["mtp_gating_policy.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
    ],
)

cc_test(
    name = "mtp_gating_policy_test",
    srcs = ["mtp_gating_policy_test.cc"],
    deps = [
        ":mtp_gating_policy",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/time",
    ],
)

cc_library(
    name = "speculative_decoding_controller",
    srcs = ["speculative_decoding_controller.cc"],
    hdrs = ["speculative_decoding_controller.h"],
    deps = [
        ":mtp_gating_policy",
        ":speculative_decoding_mode",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "//runtime/components:sampler_params_util",
        "//runtime/proto:sampler_params_cc_proto",
    ],
)

cc_test(
    name = "speculative_decoding_controller_test",
    srcs = ["speculative_decoding_controller_test.cc"],
    deps = [
        ":mtp_gating_policy",
        ":speculative_decoding_controller",
        ":speculative_decoding_mode",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "mtp_draft_proposer",
    hdrs = ["mtp_draft_proposer.h"],
    deps = [
        ":llm_executor_settings",
        ":llm_litert_verifier",
        ":run_options",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status:statusor",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor/litert:state",
        "//runtime/proto:executor_metadata_cc_proto",
    ],
)

cc_library(
    name = "mtp_drafter_signature_runner",
    srcs = ["mtp_drafter_signature_runner.cc"],
    hdrs = ["mtp_drafter_signature_runner.h"],
    deps = [
        ":litert_compiled_model_executor_utils",
        ":run_options",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/executor/litert:state",
    ],
)

cc_library(
    name = "sequential_mtp_draft_proposer",
    srcs = ["sequential_mtp_draft_proposer.cc"],
    hdrs = ["sequential_mtp_draft_proposer.h"],
    deps = [
        ":executor_settings_base",
        ":litert_compiled_model_executor_utils",
        ":llm_executor_settings",
        ":llm_executor_settings_utils",
        ":llm_litert_verifier",
        ":mtp_draft_proposer",
        ":mtp_drafter_signature_runner",
        ":nvidia_mtp_drafter_support",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components:sampler",
        "//runtime/components:sampler_params_util",
        "//runtime/components/constrained_decoding:litert_logit_mask_runner",
        "//runtime/components/constrained_decoding:logit_mask",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor/litert:state",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
    ],
)

cc_test(
    name = "sequential_mtp_draft_proposer_test",
    srcs = ["sequential_mtp_draft_proposer_test.cc"],
    data = [
        "//runtime/testdata",
    ],
    deps = [
        ":executor_settings_base",
        ":llm_executor_settings",
        ":mtp_draft_proposer",
        ":sequential_mtp_draft_proposer",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers//:runtime_cc",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_model",
        "@litert//litert/test:matchers",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/util:test_utils",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "llm_litert_mtp_drafter",
    srcs = ["llm_litert_mtp_drafter.cc"],
    hdrs = ["llm_litert_mtp_drafter.h"],
    deps = [
        ":executor_settings_base",
        ":litert_compiled_model_executor_utils",
        ":llm_executor_settings",
        ":llm_executor_settings_utils",
        ":llm_litert_verifier",
        ":mtp_draft_proposer",
        ":nvidia_mtp_drafter_support",
        ":run_options",
        ":sequential_mtp_draft_proposer",
        ":state_interface",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc/options:litert_google_tensor_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "@litert//litert/cc/options:litert_intel_openvino_options",
        "@litert//litert/cc/options:litert_mediatek_options",
        "@litert//litert/cc/options:litert_qualcomm_options",
        "@litert//litert/cc/options:litert_samsung_options",
        "//runtime/components:model_resources",
        "//runtime/components:random_state",
        "//runtime/components:sampling_uniforms",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor/litert:state",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:litert_status_util",
    ],
)

cc_test(
    name = "llm_litert_mtp_drafter_test",
    srcs = ["llm_litert_mtp_drafter_test.cc"],
    data = [
        "//runtime/testdata",
    ],
    deps = [
        ":executor_settings_base",
        ":llm_executor_settings",
        ":llm_litert_mtp_drafter",
        ":llm_litert_verifier",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/test:matchers",
        "//runtime/components:model_resources",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor/litert:state",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "llm_litert_verifier",
    srcs = ["llm_litert_verifier.cc"],
    hdrs = ["llm_litert_verifier.h"],
    deps = [
        ":executor_settings_base",
        ":litert_compiled_model_executor_utils",
        ":llm_executor_settings",
        ":llm_executor_settings_utils",
        ":nvidia_mtp_drafter_support",
        ":state_interface",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components:random_state",
        "//runtime/components:sampler",
        "//runtime/components:sampler_params_util",
        "//runtime/components:sampling_uniforms",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/constrained_decoding:litert_logit_mask_runner",
        "//runtime/components/constrained_decoding:logit_mask",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor/litert:state",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
        "//runtime/util:lora_util",
    ],
)

cc_test(
    name = "llm_litert_verifier_test",
    srcs = ["llm_litert_verifier_test.cc"],
    data = ["//runtime/testdata:checksum_fake_lm_models"],
    deps = [
        ":executor_settings_base",
        ":llm_executor_settings",
        ":llm_litert_verifier",
        ":state_interface",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/test:matchers",
        "//runtime/components:random_state",
        "//runtime/components:sampler_params_util",
        "//runtime/components/constrained_decoding:composite_constraint",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/constrained_decoding:fake_constraint",
        "//runtime/components/constrained_decoding:logit_mask",
        "//runtime/components/constrained_decoding:suppress_tokens_constraint",
        "//runtime/components/embedding_lookup:embedding_lookup_manager",
        "//runtime/executor/litert:state",
        "//runtime/proto:executor_metadata_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:test_utils",
        "@litert//tflite/types:half",
    ],
)

# ==================================================================================================
# Interfaces
# ==================================================================================================
cc_library(
    name = "state_record",
    srcs = ["state_record.cc"],
    hdrs = ["state_record.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_element_type",
    ],
)

cc_test(
    name = "state_record_test",
    srcs = ["state_record_test.cc"],
    deps = [
        ":state_record",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@litert//litert/cc:litert_element_type",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "state_interface",
    hdrs = ["state_interface.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

# ==================================================================================================
# Common Utils shared across all implementations
# ==================================================================================================

cc_library(
    name = "common_utils",
    srcs = ["common_utils.cc"],
    hdrs = ["common_utils.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/util:litert_status_util",
    ],
)

cc_test(
    name = "common_utils_test",
    srcs = ["common_utils_test.cc"],
    tags = ["requires-mac-inputs:hard"],  # Required for running on Forge on Mac.
    deps = [
        ":common_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/test:matchers",
        "//runtime/util:test_utils",
    ],
)
