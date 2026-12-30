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

# [Google-internal load of `cc_binary`]
# [Google-internal load of `cc_library`]
# [Google-internal load of `cc_test`]

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//visibility:public",
    ],
)

licenses(["notice"])

cc_library(
    name = "engine_interface",
    hdrs = ["engine.h"],
    deps = [
        ":engine_settings",
        ":io_types",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@litert//litert/cc:litert_environment",
        "//runtime/components:model_resources",
        "//runtime/proto:llm_metadata_cc_proto",
        "//support/tokenizer",
    ],
)

cc_library(
    name = "embedding_engine_settings",
    srcs = ["embedding_engine_settings.cc"],
    hdrs = ["embedding_engine_settings.h"],
    deps = [
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "//runtime/executor:audio_executor_settings",
        "//runtime/executor:embedding_executor_settings",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:vision_executor_settings",
        "//runtime/proto:embedding_metadata_cc_proto",
        "//runtime/proto:engine_cc_proto",
        "//runtime/util:file_util",
        "//runtime/util:litert_status_util",
    ],
)

cc_library(
    name = "embedding_engine",
    hdrs = ["embedding_engine.h"],
    deps = [
        ":io_types",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:optional",
        "//runtime/executor:embedding_executor_base",
        "//runtime/executor:model_signature_utils",
        "//runtime/proto:embedding_metadata_cc_proto",
    ],
)

cc_library(
    name = "decision_engine",
    hdrs = ["decision_engine.h"],
    deps = [
        ":io_types",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "engine_factory",
    hdrs = ["engine_factory.h"],
    deps = [
        ":cpu_affinity_utils",
        ":engine_interface",
        ":engine_settings",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "//runtime/executor:executor_backend_registry",
        "//runtime/executor:executor_settings_base",
    ],
)

# The selected engine implementations based on the build flags.
cc_library(
    name = "engine_impl_selected",
    deps = ["//runtime/core:engine_advanced_impl"],
    alwayslink = 1,
)

# The selected CPU-only engine implementations based on the build flags.
cc_library(
    name = "engine_impl_cpu_only_selected",
    deps = ["//runtime/core:engine_advanced_impl_cpu_only"],
    alwayslink = 1,
)

cc_library(
    name = "cpu_affinity_utils",
    srcs = ["cpu_affinity_utils.cc"],
    hdrs = ["cpu_affinity_utils.h"],
    deps = [
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "//runtime/util:litert_status_util",
    ],
)

cc_library(
    name = "io_types",
    srcs = ["io_types.cc"],
    hdrs = ["io_types.h"],
    deps = [
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_macros",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/constrained_decoding:no_repeat_ngram_config",
        "//runtime/components/constrained_decoding:repetition_penalty_config",
        "//runtime/components/constrained_decoding:suppress_tokens_config",
        "//runtime/executor:executor_stats",
        "//runtime/proto:engine_cc_proto",
        "//support/util:io_types",
    ],
)

cc_test(
    name = "io_types_test",
    srcs = ["io_types_test.cc"],
    tags = ["requires-mac-inputs:hard"],  # Required for running on Forge on Mac.
    deps = [
        ":io_types",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/time",
        "@litert//litert/test:matchers",
        "//runtime/components/constrained_decoding:fake_constraint",
        "//runtime/executor:executor_stats",
        "//runtime/proto:engine_cc_proto",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "memory_usage_formatter",
    srcs = ["memory_usage_formatter.cc"],
    hdrs = ["memory_usage_formatter.h"],
    deps = [
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/core/util/memory_profiling:accelerator_memory_monitor",
        "@litert//litert/core/util/memory_profiling:memory_monitor",
    ],
)

cc_test(
    name = "memory_usage_formatter_test",
    srcs = ["memory_usage_formatter_test.cc"],
    deps = [
        ":memory_usage_formatter",
        "@com_google_googletest//:gtest_main",
        "@litert//litert/core/util/memory_profiling:accelerator_memory_monitor",
        "@litert//litert/core/util/memory_profiling:memory_monitor",
        "@litert//litert/core/util/memory_profiling:memory_snapshot",
    ],
)

cc_library(
    name = "litert_lm_lib",
    srcs = ["litert_lm_lib.cc"],
    hdrs = ["litert_lm_lib.h"],
    deps = [
        ":engine_factory",
        ":engine_impl_selected",
        ":engine_interface",
        ":engine_settings",
        ":io_types",
        ":memory_usage_formatter",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/log:log_entry",
        "@com_google_absl//absl/log:log_sink",
        "@com_google_absl//absl/log:log_sink_registry",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@nlohmann_json//:json",
        "@litert//litert/cc/internal:scoped_file",
        "@litert//litert/core/util/memory_profiling:accelerator_memory_monitor",
        "@litert//litert/core/util/memory_profiling:memory_monitor",
        "@litert//litert/core/util/memory_profiling:memory_snapshot",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/constrained_decoding:constraint_provider_factory",
        "//runtime/components/constrained_decoding:llg_constraint_config",
        "//runtime/components/constrained_decoding:no_repeat_ngram_config",
        "//runtime/components/constrained_decoding:repetition_penalty_config",
        "//runtime/components/constrained_decoding:suppress_tokens_config",
        "//runtime/conversation",
        "//runtime/conversation:end_of_turn",
        "//runtime/conversation:io_types",
        "//runtime/conversation:thinking_config",
        "//runtime/conversation/model_data_processor:gemma4_data_processor_config",
        "//runtime/conversation/model_data_processor:generic_data_processor_config",
        "//runtime/conversation/model_data_processor:qwen4_data_processor_config",
        "//runtime/executor:executor_backend_registry",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:mtp_gating_policy",
        "//runtime/executor:speculative_decoding_mode",
        "//runtime/executor:ynnpack_mode",
        "//runtime/proto:llm_model_type_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/util:litert_status_util",
        "//runtime/util:scoped_file",
        "@com_googlesource_code_re2//:re2",
    ] + select({
        "@platforms//os:linux": [
        ],
        "//conditions:default": [],
    }) + select({
        "//conditions:default": [],
    }) + select({
        "//build_config:enable_tensor_api": [
            "//runtime/executor/tensor_api:tensor_api_backend",
        ],
        "//conditions:default": [],
    }) + select({
        "//conditions:default": [],
    }) + select({
        "//conditions:default": [],
    }),
)

cc_library(
    name = "shared_flags",
    srcs = ["shared_flags.cc"],
    hdrs = ["shared_flags.h"],
    deps = [
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:mtp_gating_policy",
        "//runtime/executor:speculative_decoding_mode",
        "//runtime/executor:ynnpack_mode",
    ],
    alwayslink = 1,
)

cc_test(
    name = "shared_flags_test",
    srcs = ["shared_flags_test.cc"],
    deps = [
        ":shared_flags",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/time",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:mtp_gating_policy",
        "//runtime/executor:speculative_decoding_mode",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "litert_lm_main_flags",
    srcs = ["litert_lm_main_flags.cc"],
    hdrs = ["litert_lm_main_flags.h"],
    deps = [
        ":engine_settings",
        ":shared_flags",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:mtp_gating_policy",
        "//runtime/executor:speculative_decoding_mode",
    ],
)

cc_test(
    name = "litert_lm_main_test",
    srcs = ["litert_lm_main_test.cc"],
    deps = [
        ":engine_settings",
        ":litert_lm_main_flags",
        ":shared_flags",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:mtp_gating_policy",
        "//runtime/executor:speculative_decoding_mode",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "litert_lm_main_lib",
    srcs = ["litert_lm_main.cc"],
    deps = [
        ":engine_factory",
        ":engine_impl_selected",
        ":engine_interface",
        ":engine_settings",
        ":io_types",
        ":litert_lm_main_flags",
        ":shared_flags",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/log:globals",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@nlohmann_json//:json",
        "@litert//litert/cc/internal:scoped_file",
        "//runtime/conversation",
        "//runtime/conversation:end_of_turn",
        "//runtime/conversation:io_types",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor_settings",
        "//runtime/util:litert_status_util",
    ],
    # Provides main() without hdrs; required by buildifier/build_cleaner.
    alwayslink = 1,
)

cc_binary(
    name = "litert_lm_main",
    additional_linker_inputs = select({
        "@platforms//os:windows": [
            "@litert//litert/c:windows_exported_symbols.def",
        ],
        "@platforms//os:linux": [":litert_lm_main.exported_symbols"],
        "//conditions:default": [],
    }),
    linkopts = select({
        "@litert//litert:litert_runtime_link_mode_dynamic": [],
        # Export LiteRt* symbols for LiteRt accelerator shlibs.
        "@platforms//os:ios": ["-Wl,-exported_symbol,_LiteRt*"],
        "@platforms//os:macos": ["-Wl,-exported_symbol,_LiteRt*"],
        "@platforms//os:windows": [
            "/DEF:$(location @litert//litert/c:windows_exported_symbols.def)",
        ],
        "@platforms//os:linux": ["-Wl,--dynamic-list=$(location :litert_lm_main.exported_symbols)"],
        "//conditions:default": ["-Wl,--export-dynamic-symbol=LiteRt*"],
    }) + select({
        "@platforms//os:android": ["-lEGL", "-lGLESv3"],
        "//conditions:default": [],
    }),
    deps = [
        ":litert_lm_main_lib",
    ] + select({
        "//conditions:default": [],
    }) + select({
        "//build_config:enable_tensor_api": [
            "//runtime/executor/tensor_api:tensor_api_backend",
        ],
        "//conditions:default": [],
    }) + select({
        "//conditions:default": [],
    }) + select({
        "//conditions:default": [],
    }),
)

cc_binary(
    name = "litert_lm_advanced_main",
    srcs = ["litert_lm_advanced_main.cc"],
    additional_linker_inputs = select({
        "@platforms//os:windows": [
            "@litert//litert/c:windows_exported_symbols.def",
        ],
        "@platforms//os:linux": [":litert_lm_main.exported_symbols"],
        "//conditions:default": [],
    }),
    linkopts = select({
        "@litert//litert:litert_runtime_link_mode_dynamic": [],
        # Export LiteRt* symbols for LiteRt accelerator shlibs.
        "@platforms//os:ios": ["-Wl,-exported_symbol,_LiteRt*"],
        "@platforms//os:macos": [
            "-Wl,-exported_symbol,_LiteRt*",
            "-framework",
            "IOKit",
        ],
        "@platforms//os:windows": [
            "/DEF:$(location @litert//litert/c:windows_exported_symbols.def)",
        ],
        "@platforms//os:linux": ["-Wl,--dynamic-list=$(location :litert_lm_main.exported_symbols)"],
        "//conditions:default": ["-Wl,--export-dynamic-symbol=LiteRt*"],
    }) + select({
        "@platforms//os:android": ["-lEGL", "-lGLESv3"],
        "//conditions:default": [],
    }),
    local_defines = select({
        "//build_config:enable_nvidia_speculative": ["LITERT_LM_NVIDIA_SPECULATIVE_BACKEND"],
        "//conditions:default": [],
    }),
    deps = [
        ":litert_lm_lib",
        ":shared_flags",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "//runtime/components/constrained_decoding:no_repeat_ngram_config",
        "//runtime/components/constrained_decoding:repetition_penalty_config",
        "//runtime/components/constrained_decoding:suppress_tokens_config",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:speculative_decoding_mode",
        "//runtime/proto:litert_lm_metrics_cc_proto",
        "//runtime/util:litert_status_util",
        "//runtime/util:logging",
        "//runtime/util:metrics_util",
    ] + select({
        "@platforms//os:windows": [
        ],
        "//conditions:default": [
        ],
    }) + select({
        "//build_config:enable_nvidia_speculative": [
            "//runtime/executor/nvidia:speculative_backend",
        ],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "embedding_litert_lm_lib",
    srcs = ["embedding_litert_lm_lib.cc"],
    hdrs = ["embedding_litert_lm_lib.h"],
    deps = [
        ":embedding_engine",
        ":embedding_engine_settings",
        ":io_types",
        ":memory_usage_formatter",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/log:globals",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@nlohmann_json//:json",
        "@litert//litert/core/util/memory_profiling:memory_monitor",
        "//runtime/components:model_resources",
        "//runtime/core:embedding_engine_impl",
        "//runtime/executor:embedding_executor_base",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:litert_compiled_model_executor_utils",
        "//runtime/proto:embedding_metadata_cc_proto",
        "//runtime/util:litert_status_util",
        "//runtime/util:litert_util",
        "//runtime/util:memory_mapped_file",
        "//runtime/util:scoped_file",
        "//support/preprocessor:audio_preprocessor_miniaudio",  # buildcleaner: keep
        "//support/preprocessor:image_preprocessor_impl",  # buildcleaner: keep
        "//support/tokenizer",
    ],
)

cc_test(
    name = "embedding_litert_lm_lib_test",
    srcs = ["embedding_litert_lm_lib_test.cc"],
    data = [
        "//runtime/testdata:test_embedding.litertlm",
    ],
    deps = [
        ":embedding_litert_lm_lib",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/log:globals",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "//runtime/executor:executor_settings_base",
        "//runtime/util:test_utils",
        "@com_googlesource_code_re2//:re2",
    ],
)

cc_binary(
    name = "embedding_litert_lm_main",
    srcs = ["embedding_litert_lm_main.cc"],
    linkopts = select({
        "@platforms//os:android": ["-lEGL", "-lGLESv3"],
        "//conditions:default": [],
    }),
    deps = [
        ":embedding_litert_lm_lib",
        ":shared_flags",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "//runtime/executor:default_gpu_accelerator",
        "//runtime/executor:executor_settings_base",
    ],
)

cc_library(
    name = "engine_defaults",
    hdrs = ["engine_defaults.h"],
)

cc_library(
    name = "engine_settings",
    srcs = ["engine_settings.cc"],
    hdrs = ["engine_settings.h"],
    deps = [
        ":engine_defaults",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "//runtime/components:model_resources",
        "//runtime/components/constrained_decoding:suppress_tokens_config",
        "//runtime/core:version",
        "//runtime/executor:audio_executor_settings",
        "//runtime/executor:executor_backend_registry",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:speculative_decoding_mode",
        "//runtime/executor:vision_executor_settings",
        "//runtime/executor:ynnpack_mode",
        "//runtime/proto:engine_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:llm_model_type_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/proto:token_cc_proto",
        "//runtime/util:file_util",
        "//runtime/util:litert_lm_loader",
        "//runtime/util:litert_lm_streaming_loader",
        "//runtime/util:litert_status_util",
        "//runtime/util:model_type_utils",
        "//runtime/util:scoped_file",
        "//schema/core:litertlm_header_schema",
        "//support/tokenizer",
    ],
)

cc_test(
    name = "engine_settings_test",
    srcs = ["engine_settings_test.cc"],
    deps = [
        ":engine_settings",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
        "@litert//litert/cc/internal:scoped_file",
        "//runtime/components/constrained_decoding:suppress_tokens_config",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor_io_types",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:speculative_decoding_mode",
        "//runtime/executor:ynnpack_mode",
        "//runtime/proto:engine_cc_proto",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:llm_model_type_cc_proto",
        "//runtime/proto:sampler_params_cc_proto",
        "//runtime/proto:token_cc_proto",
        "//runtime/util:file_data_stream",
        "//runtime/util:litert_lm_streaming_loader",
        "//runtime/util:test_utils",
        "//schema/core:litertlm_header",
        "//schema/core:litertlm_header_schema",
        "//support/tokenizer",
    ],
)

cc_test(
    name = "embedding_engine_settings_test",
    srcs = ["embedding_engine_settings_test.cc"],
    deps = [
        ":embedding_engine_settings",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "@litert//litert/cc:litert_buffer_ref",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_model",
        "@litert//litert/test:matchers",
        "//runtime/components:model_resources",
        "//runtime/executor:embedding_executor_settings",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:model_signature_utils",
        "//runtime/executor:vision_executor_settings",
        "//runtime/proto:embedding_metadata_cc_proto",
        "//runtime/proto:embedding_model_type_cc_proto",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
        "@litert//tflite/schema:schema_fbs",
    ],
)
