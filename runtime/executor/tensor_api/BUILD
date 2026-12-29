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

# LiteRT-LM executor for LiteRT Tensor API models.

# [Google-internal load of `cc_library`]
# [Google-internal load of `cc_test`]
load(":tensor_api_runner.bzl", "tensor_api_litert_lm_binary")

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//visibility:public",
    ],
)

licenses(["notice"])

exports_files(
    ["tensor_api_runner.bzl"],
    visibility = [
        "//visibility:public",
    ],
)

_NOT_WINDOWS = select({
    "@platforms//os:windows": ["@platforms//:incompatible"],
    "//conditions:default": [],
})

config_setting(
    name = "windows_litert_runtime_link_mode_dynamic",
    constraint_values = ["@platforms//os:windows"],
    values = {"define": "litert_runtime_link_mode=dynamic"},
)

# TAP requests affected targets explicitly, so incompatible targets must also be
# filtered out of the buildable units of other platforms via tags.
_TEST_TAGS = [
    "noandroid",
    "noios",
    "nomacos",
    "nowindows",
]

# The `tensor_api_cpu` and `tensor_api_gpu` executor backends for Tensor API
# model directories, standalone `.gguf` files, and `.litertlm` bundles, without models: link the
# decoders to run with them, as `:tensor_api_backend` does.
cc_library(
    name = "tensor_api_llm_executor",
    srcs = [
        "tensor_api_llm_executor.cc",
        "tensor_api_model_resources.cc",
    ],
    hdrs = [
        "tensor_api_llm_executor.h",
        "tensor_api_model_resources.h",
    ],
    # Keep OSS excluded on Windows until
    # `@litert//tensor/examples/utils:safetensor_loader` gates `@perfetto`
    # (whose v53.0 `bazel/rules.bzl` passes
    # `-Wno-pragma-system-header-outside-header`, rejected by MSVC `cl.exe`).
    tags = ["nowindows"],
    target_compatible_with = _NOT_WINDOWS,
    deps = [
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@nlohmann_json//:json",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//tensor/models/common:gguf_metadata",
        "@litert//tensor/models/common:tensor_api_decoder",
        "@litert//tensor/models/common:text_decoder_runtime",
        "@litert//tensor/models/common:tflite_weight_source",
        "@litert//tensor/models/common:weight_hooks",
        "//runtime/components:model_resources",
        "//runtime/components:model_resources_hf_dir",
        "//runtime/components:model_resources_task",
        "//runtime/components:prompt_template",
        "//runtime/components:random_state",
        "//runtime/components:sampler",
        "//runtime/components:sampler_factory",
        "//runtime/components:sampler_params_util",
        "//runtime/components:sampling_cpu_util",
        "//runtime/components:sampling_uniforms",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/executor:executor_backend_registry",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor",
        "//runtime/executor:llm_executor_io_types",
        "//runtime/executor:llm_executor_processed_tokens",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:ynnpack_mode",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:llm_model_type_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/proto:token_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:file_util",
        "//runtime/util:litert_status_util",
        "//runtime/util:memory_mapped_file",
        "//runtime/util:scoped_file",
        "//support/tokenizer:huggingface_tokenizer",  # buildcleaner: keep
    ] + select({
        "//build_config:disable_sentencepiece_tokenizer": [],
        "//conditions:default": [
            "//support/tokenizer:sentencepiece_tokenizer",
        ],
    }),
    alwayslink = 1,
)

# The Tensor API backends with the models they run. Supporting another model
# family takes its `<model>_decoder` target here.
cc_library(
    name = "tensor_api_backend",
    tags = ["nowindows"],
    target_compatible_with = _NOT_WINDOWS,
    deps = [
        ":tensor_api_llm_executor",
        "@litert//tensor/models/gemma4:gemma4_decoder",
        "@litert//tensor/models/lfm2:lfm2_decoder",
        "@litert//tensor/models/qwen3:qwen3_decoder",
        "@litert//tensor/models/qwen3_5:qwen3_5_decoder",
    ],
)

cc_library(
    name = "test_util",
    testonly = 1,
    srcs = ["test_util.cc"],
    hdrs = ["test_util.h"],
    # `MakeTempDir` uses POSIX `mkdir`; every test using it is Linux-only.
    tags = _TEST_TAGS,
    target_compatible_with = ["@platforms//os:linux"],
    deps = [
        "@com_google_googletest//:gtest_for_library",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "tensor_api_model_resources_test",
    srcs = ["tensor_api_model_resources_test.cc"],
    tags = _TEST_TAGS,
    target_compatible_with = ["@platforms//os:linux"],
    deps = [
        ":tensor_api_llm_executor",
        ":test_util",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert//tensor/models/common:gguf_metadata",
        "//runtime/components:model_resources",
        "//runtime/executor:executor_backend_registry",
        "//runtime/executor:executor_settings_base",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:llm_model_type_cc_proto",
        "//runtime/proto:token_cc_proto",
        "//runtime/util:file_util",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
        "//support/tokenizer",
        "//support/tokenizer:huggingface_tokenizer",
    ],
)

cc_test(
    name = "gemma4_tokenizer_parity_test",
    srcs = ["gemma4_tokenizer_parity_test.cc"],
    linkstatic = True,
    tags = _TEST_TAGS,
    target_compatible_with = [
        "@platforms//os:linux",
    ] + select({
        "//build_config:disable_sentencepiece_tokenizer": [
            "@platforms//:incompatible",
        ],
        "//conditions:default": [],
    }),
    deps = [
        ":tensor_api_backend",
        ":tensor_api_llm_executor",
        ":test_util",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@litert//tensor/models/common:gguf_metadata",
        "//runtime/components:model_resources",
        "//runtime/core:engine_advanced_impl",  # buildcleaner: keep
        "//runtime/engine:engine_factory",
        "//runtime/engine:engine_interface",
        "//runtime/engine:engine_settings",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor_settings",
        "//runtime/util:test_utils",
        "//support/tokenizer",
        "//support/tokenizer:huggingface_tokenizer",
        "//support/tokenizer:sentencepiece_tokenizer",
    ],
)

cc_test(
    name = "tensor_api_llm_executor_test",
    srcs = ["tensor_api_llm_executor_test.cc"],
    tags = _TEST_TAGS,
    target_compatible_with = ["@platforms//os:linux"],
    deps = [
        ":tensor_api_llm_executor",
        ":test_util",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//tensor/models/common:tensor_api_decoder",
        "@litert//tensor/models/common:text_decoder_runtime",
        "@litert//tensor/models/common:tflite_weight_source",
        "@litert//tensor/models/common:weight_hooks",
        "//runtime/components:model_resources",
        "//runtime/components:model_resources_hf_dir",
        "//runtime/components:model_resources_litert_lm",
        "//runtime/components:model_resources_task",
        "//runtime/components:random_state",
        "//runtime/components/constrained_decoding:constrained_decoder",
        "//runtime/components/constrained_decoding:fake_constraint",
        "//runtime/executor:executor_backend_registry",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor",
        "//runtime/executor:llm_executor_io_types",
        "//runtime/executor:llm_executor_processed_tokens",
        "//runtime/executor:llm_executor_settings",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:llm_model_type_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:file_util",
        "//runtime/util:litert_lm_loader",
        "//runtime/util:model_asset_bundle_resources",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
        "//schema/core:litertlm_header",
        "//schema/core:litertlm_header_schema",
    ],
)

_ENGINE_TEST_DEPS = [
    ":tensor_api_backend",
    ":test_util",
    "@com_google_googletest//:gtest_main",
    "@com_google_absl//absl/flags:flag",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:status_macros",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/strings",
    "@com_google_absl//absl/strings:string_view",
    "@nlohmann_json//:json",
    "@litert//tensor/models/common:tensor_api_decoder",
    "//runtime/conversation",
    "//runtime/conversation:io_types",
    "//runtime/core:engine_advanced_impl",  # buildcleaner: keep
    "//runtime/engine:engine_factory",
    "//runtime/engine:engine_interface",
    "//runtime/engine:engine_settings",
    "//runtime/engine:io_types",
    "//runtime/executor:executor_settings_base",
    "//runtime/executor:llm_executor_settings",
    "//runtime/proto:llm_metadata_cc_proto",
    "//runtime/proto:sampler_params_cc_proto",
    "//runtime/proto:token_cc_proto",
    "//runtime/util:test_utils",
]

cc_test(
    name = "tensor_api_engine_test",
    size = "medium",
    srcs = ["tensor_api_engine_test.cc"],
    linkstatic = True,
    tags = _TEST_TAGS,
    target_compatible_with = ["@platforms//os:linux"],
    deps = _ENGINE_TEST_DEPS,
)

# ML Drift on an OpenCL GPU.
cc_test(
    name = "tensor_api_engine_gpu_test",
    size = "medium",
    srcs = ["tensor_api_engine_test.cc"],
    args = ["--tensor_api_hardware=gpu"],
    linkstatic = True,
    tags = _TEST_TAGS + [
        "nomsan",
        "notsan",
        "requires-gpu-sm90",  # OpenCL/MIG-compatible
    ],
    target_compatible_with = ["@platforms//os:linux"],
    deps = _ENGINE_TEST_DEPS,
)

tensor_api_litert_lm_binary(
    name = "tensor_api_litert_lm_minimal_test_bin",
    testonly = True,
)
