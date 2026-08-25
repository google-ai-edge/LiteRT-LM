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

# [Google-internal load of `cc_binary`]
# [Google-internal load of `cc_library`]
# [Google-internal load of `cc_test`]
load("//:version.bzl", "C_API_VERSION")

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//visibility:public",
    ],
)

licenses(["notice"])

exports_files([
    "api_export.h",
    "conversation.cc",
    "conversation.h",
    "decision_engine.cc",
    "decision_engine.h",
    "embedding_engine.cc",
    "embedding_engine.h",
    "engine.cc",
    "engine.h",
    "error_reporter.cc",
    "error_reporter.h",
    "experimental.cc",
    "experimental.h",
    "model_info.cc",
    "model_info.h",
    "model_sync.cc",
    "model_sync.h",
])

ENGINE_LITE_COMMON_DEPS = [
    ":c_api_internal",
    ":engine_internal",
    ":error_reporter",
    ":error_reporter_headers",
    ":error_reporter_internal",
    "@com_google_absl//absl/base:core_headers",
    "@com_google_absl//absl/base:log_severity",
    "@com_google_absl//absl/container:flat_hash_set",
    "@com_google_absl//absl/functional:any_invocable",
    "@com_google_absl//absl/log:absl_log",
    "@com_google_absl//absl/log:initialize",
    "@com_google_absl//absl/log:log_sink_registry",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/strings:str_format",
    "@com_google_absl//absl/strings:string_view",
    "@com_google_absl//absl/time",
    "//support/tokenizer",
    "//runtime/components/constrained_decoding:no_repeat_ngram_config",
    "//runtime/components/constrained_decoding:repetition_penalty_config",
    "//runtime/components/constrained_decoding:suppress_tokens_config",
    "//runtime/engine:engine_factory",
    "//runtime/engine:engine_interface",
    "//runtime/engine:engine_settings",
    "//runtime/engine:io_types",
    "//runtime/executor:executor_settings_base",
    "//runtime/executor:llm_executor_settings",
    "//runtime/executor:speculative_decoding_mode",
    "//runtime/proto:engine_cc_proto",
    "//runtime/proto:llm_metadata_cc_proto",
    "//runtime/proto:sampler_params_cc_proto",
    "//runtime/proto:token_cc_proto",
    "//runtime/util:logging",
    "//runtime/util:scoped_file",
]

CONVERSATION_DEPS = [
    ":conversation_internal",
    "@nlohmann_json//:json",
    "//runtime/components:prompt_template",
    "//runtime/components/constrained_decoding:llg_constraint_config",
    "//runtime/components/constrained_decoding:tool_choice",
    "//runtime/conversation",
    "//runtime/conversation:end_of_turn",
    "//runtime/conversation:io_types",
    "//runtime/conversation:thinking_config",
    "//runtime/conversation/model_data_processor:config_registry",
    "//runtime/conversation/model_data_processor:gemma4_data_processor_config",
    "//runtime/conversation/model_data_processor:qwen4_data_processor_config",
]

EMBEDDING_ENGINE_DEPS = [
    ":embedding_engine_internal",
    "//runtime/components:model_resources",
    "//runtime/core:embedding_engine_impl",
    "//runtime/engine:embedding_engine",
    "//runtime/engine:embedding_engine_settings",
    "//runtime/executor:embedding_executor_base",
    "//runtime/executor:litert_compiled_model_executor_utils",
    "//runtime/proto:embedding_metadata_cc_proto",
]

DECISION_ENGINE_DEPS = [
    "//runtime/core:llm_decision_engine",
    "//runtime/engine:decision_engine",
]

MODEL_INFO_DEPS = [
    "//schema/model_info",
]

EXPERIMENTAL_DEPS = [
    ":experimental_internal",
]

# Standalone .tflite text-embedding runner (see tflite_embed.h). Runs
# self-contained embedding graphs (EmbeddingGemma published tflites) through
# LiteRT directly, with SentencePiece tokenization.
TFLITE_EMBED_DEPS = [
    "@com_google_absl//absl/log:absl_log",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/strings:strings",
    "@com_google_absl//absl/types:span",
    "@litert//litert/cc:litert_compiled_model",
    "@litert//litert/cc:litert_environment",
    "@litert//litert/cc:litert_model",
    "@litert//litert/cc:litert_options",
    "//support/tokenizer:sentencepiece_tokenizer",
]

ENGINE_COMMON_DEPS = (
    ENGINE_LITE_COMMON_DEPS +
    CONVERSATION_DEPS +
    EMBEDDING_ENGINE_DEPS +
    DECISION_ENGINE_DEPS +
    MODEL_INFO_DEPS +
    EXPERIMENTAL_DEPS
)

# Header library defining the LiteRT LM C API export macro.
cc_library(
    name = "api_export_headers",
    hdrs = ["api_export.h"],
    visibility = ["//visibility:public"],
)

# Header library for error reporter C API.
cc_library(
    name = "error_reporter_headers",
    hdrs = ["error_reporter.h"],
    visibility = ["//visibility:public"],
    deps = [":api_export_headers"],
)

# Header library for internal error reporter helper.
cc_library(
    name = "error_reporter_internal",
    hdrs = ["error_reporter_internal.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":error_reporter_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:string_view",
    ],
)

# Implementation library for error reporter C API.
cc_library(
    name = "error_reporter",
    srcs = ["error_reporter.cc"],
    hdrs = ["error_reporter.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":error_reporter_headers",
        ":error_reporter_internal",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = True,
)

# Header library for engine + session C API.
cc_library(
    name = "engine_headers",
    hdrs = ["engine.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":error_reporter_headers",
    ],
)

# Header library for engine + session + conversation C API.
cc_library(
    name = "conversation_headers",
    hdrs = ["conversation.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":engine_headers",
        ":error_reporter_headers",
    ],
)

# Header library for model info C API.
cc_library(
    name = "model_info_headers",
    hdrs = ["model_info.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":engine_headers",
        ":error_reporter_headers",
    ],
)

# Header library for model sync C API.
cc_library(
    name = "model_sync_headers",
    hdrs = ["model_sync.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":error_reporter_headers",
    ],
)

# Header library for embedding engine C API.
cc_library(
    name = "embedding_engine_headers",
    hdrs = ["embedding_engine.h"],
    defines = select({
        "//build_config:enable_apple_coreai": [
            "LITERT_LM_APPLE_COREAI_ENABLED",
        ],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":engine_headers",
        ":error_reporter_headers",
    ],
)

# Header library for decision engine C API.
cc_library(
    name = "decision_engine_headers",
    hdrs = ["decision_engine.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":engine_headers",
        ":error_reporter_headers",
    ],
)

# Header library for experimental C API.
cc_library(
    name = "experimental_headers",
    hdrs = ["experimental.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":conversation_headers",
        ":engine_headers",
        ":error_reporter_headers",
    ],
)

# Checks that all public C API headers compile together as C. Outside Windows,
# it uses strict C99 so that C11-only constructs (such as a repeated typedef)
# and declarations without prototypes fail the build.
cc_test(
    name = "litert_lm_c_api_common_test",
    srcs = ["litert_lm_c_api_common_test.c"],
    copts = select({
        # clang-cl has no C99 mode, so Windows uses the toolchain defaults.
        "@platforms//os:windows": [],
        "//conditions:default": [
            "-std=c99",
            "-pedantic-errors",
            "-Wstrict-prototypes",
            "-Werror",
            # The toolchain may treat headers under third_party/ as system
            # headers, which hides the diagnostics above. Check these headers
            # like user code.
            "--no-system-header-prefix=c/",
        ],
    }),
    target_compatible_with = select({
        "@platforms//os:ios": [],
        "@platforms//os:linux": [],
        "@platforms//os:osx": [],
        "@platforms//os:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":api_export_headers",
        ":conversation_headers",
        ":decision_engine_headers",
        ":embedding_engine_headers",
        ":engine_headers",
        ":error_reporter_headers",
        ":experimental_headers",
        ":model_info_headers",
        ":model_sync_headers",
    ],
)

cc_library(
    name = "c_api_internal",
    srcs = ["c_api_internal.cc"],
    hdrs = ["c_api_internal.h"],
    visibility = ["//visibility:private"],
    deps = [
        ":engine_headers",
        ":engine_internal",
        ":error_reporter_internal",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "//runtime/engine:engine_settings",
        "//runtime/engine:io_types",
        "//runtime/executor:audio_executor_settings",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:vision_executor_settings",
    ],
)

cc_library(
    name = "engine_internal",
    hdrs = ["engine_internal.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":engine_headers",
        ":error_reporter_headers",
        "//runtime/components/constrained_decoding:no_repeat_ngram_config",
        "//runtime/components/constrained_decoding:repetition_penalty_config",
        "//runtime/components/constrained_decoding:suppress_tokens_config",
        "//runtime/engine:engine_interface",
        "//runtime/engine:engine_settings",
        "//runtime/engine:io_types",
        "//runtime/executor:speculative_decoding_mode",
        "//runtime/proto:token_cc_proto",
    ],
)

cc_library(
    name = "conversation_internal",
    hdrs = ["conversation_internal.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":conversation_headers",
        ":error_reporter_internal",
        "@com_google_absl//absl/status",
        "//runtime/components/constrained_decoding:no_repeat_ngram_config",
        "//runtime/components/constrained_decoding:repetition_penalty_config",
        "//runtime/components/constrained_decoding:suppress_tokens_config",
        "//runtime/components/constrained_decoding:tool_choice",
        "//runtime/conversation",
        "//runtime/conversation:thinking_config",
        "//runtime/engine:engine_settings",
    ],
)

cc_library(
    name = "embedding_engine_internal",
    hdrs = ["embedding_engine_internal.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":embedding_engine_headers",
        "//runtime/engine:embedding_engine",
        "//runtime/engine:embedding_engine_settings",
        "//runtime/engine:io_types",
        "//support/preprocessor:image_preprocessor",
    ],
)

cc_library(
    name = "experimental_internal",
    hdrs = ["experimental_internal.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":experimental_headers",
        "//runtime/engine:io_types",
    ],
)

# LiteRT LM C API target for Engine + Session only.
# Use this target when only low-level engine and session APIs (prefill, decode, scoring)
# are required, avoiding expensive conversation dependencies (prompt templates, JSON handling, etc.).
cc_library(
    name = "engine_lite",
    srcs = [
        "engine.cc",
    ],
    hdrs = [
        "api_export.h",
        "engine.h",
        "error_reporter.h",
    ],
    visibility = ["//visibility:public"],
    deps = ENGINE_LITE_COMMON_DEPS + [
        "//runtime/engine:engine_impl_selected",
    ],
    alwayslink = True,
)

# CPU-only variant of :engine_lite for Engine + Session functionality.
cc_library(
    name = "engine_lite_cpu",
    srcs = [
        "engine.cc",
    ],
    hdrs = [
        "api_export.h",
        "engine.h",
        "error_reporter.h",
    ],
    visibility = ["//visibility:public"],
    deps = ENGINE_LITE_COMMON_DEPS + [
        "//runtime/engine:engine_impl_cpu_only_selected",
    ],
    alwayslink = True,
)

cc_test(
    name = "engine_lite_test",
    srcs = ["engine_lite_test.cc"],
    data = [
        "//runtime/testdata",
    ],
    tags = ["requires-mac-inputs:hard"],
    target_compatible_with = select({
        "@platforms//os:ios": [],
        "@platforms//os:linux": [],
        "@platforms//os:osx": [],
        "@platforms//os:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":engine_internal",
        ":engine_lite",
        "@com_google_googletest//:gtest_main",
        "//runtime/engine:engine_settings",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor_settings",
    ],
)

# LiteRT LM C API target for Engine + Session + Conversation.
# Use this target when full conversation capabilities (message management, system prompts,
# tool calls, constrained decoding, thinking config) are required.
cc_library(
    name = "engine",
    srcs = [
        "conversation.cc",
        "decision_engine.cc",
        "embedding_engine.cc",
        "engine.cc",
        "experimental.cc",
        "model_info.cc",
    ],
    hdrs = [
        "api_export.h",
        "conversation.h",
        "decision_engine.h",
        "embedding_engine.h",
        "engine.h",
        "error_reporter.h",
        "experimental.h",
        "model_info.h",
        "model_sync.h",
    ],
    visibility = ["//visibility:public"],
    deps = ENGINE_COMMON_DEPS + [
        ":model_sync",
        "//runtime/engine:engine_impl_selected",
    ],
    alwayslink = True,
)

# CPU-only variant of :engine for Engine + Session + Conversation functionality.
cc_library(
    name = "engine_cpu",
    srcs = [
        "conversation.cc",
        "decision_engine.cc",
        "embedding_engine.cc",
        "engine.cc",
        "experimental.cc",
        "model_info.cc",
    ],
    hdrs = [
        "api_export.h",
        "conversation.h",
        "decision_engine.h",
        "embedding_engine.h",
        "engine.h",
        "error_reporter.h",
        "experimental.h",
        "model_info.h",
        "model_sync.h",
    ],
    visibility = ["//visibility:public"],
    deps = ENGINE_COMMON_DEPS + [
        ":model_sync",
        "//runtime/engine:engine_impl_cpu_only_selected",
    ],
    alwayslink = True,
)

cc_library(
    name = "c_abi_enum_test_helper",
    testonly = True,
    srcs = ["c_abi_enum_test_helper.c"],
    hdrs = ["c_abi_enum_test_helper.h"],
    copts = select({
        "@platforms//os:windows": [],
        "//conditions:default": [
            "-std=c99",
            "-pedantic-errors",
            "-Wstrict-prototypes",
            "-Werror",
        ],
    }),
    visibility = ["//visibility:private"],
    deps = [
        ":conversation_headers",
        ":embedding_engine_headers",
        ":engine",
        ":engine_headers",
        ":error_reporter_headers",
        ":experimental_headers",
        ":model_info_headers",
    ],
)

cc_test(
    name = "model_info_test",
    srcs = ["model_info_test.cc"],
    data = [
        "//runtime/testdata",
    ],
    tags = ["requires-mac-inputs:hard"],
    target_compatible_with = select({
        "@platforms//os:ios": [],
        "@platforms//os:linux": [],
        "@platforms//os:osx": [],
        "@platforms//os:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":c_abi_enum_test_helper",
        ":engine",
        ":model_info_headers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "model_sync",
    srcs = ["model_sync.cc"],
    hdrs = ["model_sync.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":error_reporter",
        ":error_reporter_headers",
        ":error_reporter_internal",
        ":model_sync_headers",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:string_view",
        "//sync:model_sync",
    ],
    alwayslink = True,
)

cc_test(
    name = "model_sync_test",
    srcs = ["model_sync_test.cc"],
    tags = ["requires-mac-inputs:hard"],
    target_compatible_with = select({
        "@platforms//os:ios": [],
        "@platforms//os:linux": [],
        "@platforms//os:osx": [],
        "@platforms//os:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":error_reporter_headers",
        ":model_sync",
        ":model_sync_headers",
        "@com_google_googletest//:gtest_main",
        "//schema/core:litertlm_header_schema",
        "//sync:test_utils",
    ],
)

cc_test(
    name = "engine_test",
    srcs = ["engine_test.cc"],
    data = [
        "//runtime/testdata",
    ],
    # Lets the test check that the version macros in engine.h match version.bzl.
    local_defines = [
        'LITERT_LM_EXPECTED_C_API_VERSION=\\"' + C_API_VERSION + '\\"',
    ],
    tags = ["requires-mac-inputs:hard"],
    target_compatible_with = select({
        "@platforms//os:ios": [],
        "@platforms//os:linux": [],
        "@platforms//os:osx": [],
        "@platforms//os:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":c_abi_enum_test_helper",
        ":conversation_headers",
        ":conversation_internal",
        ":engine",
        ":engine_headers",
        ":engine_internal",
        ":experimental_headers",
        ":experimental_internal",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/log:scoped_mock_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@nlohmann_json//:json",
        "//runtime/components/constrained_decoding:tool_choice",
        "//runtime/conversation",
        "//runtime/conversation:io_types",
        "//runtime/conversation:thinking_config",
        "//runtime/engine:engine_settings",
        "//runtime/engine:io_types",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor_settings",
        "//runtime/executor:speculative_decoding_mode",
        "//runtime/util:test_utils",
    ],
)

cc_test(
    name = "embedding_engine_test",
    srcs = ["embedding_engine_test.cc"],
    data = [
        "//runtime/testdata",
    ],
    tags = ["requires-mac-inputs:hard"],
    target_compatible_with = select({
        "@platforms//os:ios": [],
        "@platforms//os:linux": [],
        "@platforms//os:osx": [],
        "@platforms//os:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":c_abi_enum_test_helper",
        ":embedding_engine_headers",
        ":engine",
        ":engine_headers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "decision_engine_test",
    srcs = ["decision_engine_test.cc"],
    data = [
        "//runtime/testdata",
    ],
    tags = ["requires-mac-inputs:hard"],
    target_compatible_with = select({
        "@platforms//os:ios": [],
        "@platforms//os:linux": [],
        "@platforms//os:osx": [],
        "@platforms//os:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":decision_engine_headers",
        ":engine",
        ":engine_headers",
        ":error_reporter_headers",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/strings",
    ],
)

cc_test(
    name = "error_reporter_test",
    srcs = ["error_reporter_test.cc"],
    data = [
        "//runtime/testdata",
    ],
    tags = ["requires-mac-inputs:hard"],
    target_compatible_with = select({
        "@platforms//os:ios": [],
        "@platforms//os:linux": [],
        "@platforms//os:osx": [],
        "@platforms//os:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":engine",
        ":engine_headers",
        ":error_reporter_headers",
        ":error_reporter_internal",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_binary(
    name = "litert-lm",
    srcs = [
        "conversation.cc",
        "decision_engine.cc",
        "embedding_engine.cc",
        "engine.cc",
        "experimental.cc",
        "model_info.cc",
        "model_sync.cc",
        "tflite_embed.cc",
    ],
    # Used only on Linux and Android; see the default branch of `linkopts`.
    additional_linker_inputs = [":litert_lm_c_api_linux.lds"],
    copts = ["-fvisibility=hidden"],
    features = ["-legacy_whole_archive"],
    linkopts = select({
        "@platforms//os:macos": [
            # Export only the public C API symbols to hide internal C++ symbols.
            "-Wl,-exported_symbol,_litert_lm_*",
            # Remove unreachable code and data to reduce library size.
            "-Wl,-dead_strip",
            # Leave room in the Mach-O header so consumers can rewrite the
            # install name and rpaths with install_name_tool.
            "-Wl,-headerpad_max_install_names",
        ],
        "@platforms//os:ios": [
            # Export only the public C API symbols to hide internal C++ symbols.
            "-Wl,-exported_symbol,_litert_lm_*",
            # Remove unreachable code and data to reduce library size.
            "-Wl,-dead_strip",
            # Leave room in the Mach-O header so consumers can rewrite the
            # install name and rpaths with install_name_tool.
            "-Wl,-headerpad_max_install_names",
        ],
        "@platforms//os:windows": [],
        "//conditions:default": [
            # Report unresolved symbol references as errors during linking.
            "-Wl,--no-undefined",
            # Remove unused sections/functions to further reduce library size.
            "-Wl,--gc-sections",
            # Ensure symbols are resolved internally first.
            "-Wl,-Bsymbolic",
            # Update the rpath
            "-Wl,-rpath,$$ORIGIN",
            # Set DT_SONAME so downstream binaries record liblitert-lm.so in
            # DT_NEEDED rather than a build-time path (required by Android's
            # dynamic linker when symbol versioning is enabled).
            "-Wl,-soname=liblitert-lm.so",
            # Export only the public C API symbols, in version node
            # LITERT_LM_C_API_1.0, to hide internal C++ symbols. -fvisibility
            # above does not apply to statically linked dependencies.
            "-Wl,--version-script=$(execpath :litert_lm_c_api_linux.lds)",
        ],
    }) + select({
        "//build_config:with_keep_symbols": [],
        "//build_config:macos_with_keep_symbols": [],
        "//build_config:ios_with_keep_symbols": [],
        # Strip non-global Mach-O symbol and string table entries.
        "@platforms//os:macos": ["-Wl,-x"],
        # Strip non-global Mach-O symbol and string table entries.
        "@platforms//os:ios": ["-Wl,-x"],
        "@platforms//os:windows": [],
        # Strip all symbols to reduce library size (debug info is removed).
        "//conditions:default": ["-Wl,--strip-all"],
    }),
    linkshared = 1,
    deps = ENGINE_COMMON_DEPS + [
        ":conversation_headers",
        ":decision_engine_headers",
        ":embedding_engine_headers",
        ":engine_headers",
        ":experimental_headers",
        ":model_info_headers",
        ":model_sync_headers",
        ":tflite_embed_internal",
        "//runtime/engine:engine_impl_selected",
        "//sync:model_sync",
    ] + select({
        "//conditions:default": [],
    }),
)

cc_library(
    name = "tflite_embed_internal",
    hdrs = ["tflite_embed.h"],
    visibility = ["//visibility:public"],
    deps = [":engine_headers"] + TFLITE_EMBED_DEPS,
)
