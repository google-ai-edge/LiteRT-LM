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

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//visibility:public",
    ],
)

licenses(["notice"])

_PUBLIC_HEADERS = [
    "api.h",
    "api_export.h",
    "common.h",
    "engine.h",
    "error_reporter.h",
    "input_source.h",
    "output.h",
    "registry.h",
    "session.h",
]

exports_files([
    "BUILD",
    "api.h",
    "api_export.h",
    "common.h",
    "engine.h",
    "error_reporter.h",
    "input_source.h",
    "omni_c_api_linux.lds",
    "omni_c_api_symbols.txt",
    "output.h",
    "registry.h",
    "session.h",
])

# Header library defining the LiteRT-Omni C API export macros.
cc_library(
    name = "api_export_headers",
    hdrs = ["api_export.h"],
    visibility = ["//visibility:public"],
)

# Header library for the LiteRT-Omni C API error reporter.
cc_library(
    name = "error_reporter_headers",
    hdrs = ["error_reporter.h"],
    visibility = ["//visibility:public"],
    deps = [":api_export_headers"],
)

# Header library for version and logging definitions.
cc_library(
    name = "common_headers",
    hdrs = ["common.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":error_reporter_headers",
    ],
)

# Header library for read-only model registry introspection.
cc_library(
    name = "registry_headers",
    hdrs = ["registry.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":error_reporter_headers",
    ],
)

# Header library for typed multimodal outputs and zero-copy accessors.
cc_library(
    name = "output_headers",
    hdrs = ["output.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":error_reporter_headers",
    ],
)

# Header library for push-based multimodal input sources.
cc_library(
    name = "input_source_headers",
    hdrs = ["input_source.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":error_reporter_headers",
    ],
)

# Header library for synchronous and streaming inference sessions.
cc_library(
    name = "session_headers",
    hdrs = ["session.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":error_reporter_headers",
        ":output_headers",
    ],
)

# Header library for engine lifecycle and session creation.
cc_library(
    name = "engine_headers",
    hdrs = ["engine.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":error_reporter_headers",
        ":input_source_headers",
        ":session_headers",
    ],
)

# Umbrella header library for all public LiteRT-Omni C API headers.
cc_library(
    name = "omni_c_api_headers",
    hdrs = _PUBLIC_HEADERS,
    visibility = ["//visibility:public"],
)

# Internal C++ helpers for thread-local error reporting and enum validation.
cc_library(
    name = "error_reporter_internal",
    hdrs = ["error_reporter_internal.h"],
    deps = [
        ":error_reporter_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:string_view",
    ],
)

# Private shared C++ structs and internal declarations for omni/c/*.cc.
cc_library(
    name = "omni_c_internal",
    hdrs = ["omni_c_internal.h"],
    visibility = ["//visibility:private"],
    deps = [
        ":error_reporter_headers",
        ":output_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "//omni:omni_engine",
        "//omni:omni_session",
        "//omni/base:io_types",
    ],
)

# Implementation library for the LiteRT-Omni C API error reporter.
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

# Model-free static library implementing the complete LiteRT-Omni C API.
# Downstream targets link this library together with their selected `alwayslink`
# Omni model factory libraries.
cc_library(
    name = "omni_c_api_lib",
    srcs = [
        "common.cc",
        "engine.cc",
        "input_source.cc",
        "output.cc",
        "registry.cc",
        "session.cc",
    ],
    hdrs = _PUBLIC_HEADERS,
    visibility = ["//visibility:public"],
    deps = [
        ":api_export_headers",
        ":common_headers",
        ":engine_headers",
        ":error_reporter",
        ":error_reporter_headers",
        ":error_reporter_internal",
        ":input_source_headers",
        ":omni_c_internal",
        ":output_headers",
        ":registry_headers",
        ":session_headers",
        "@com_google_protobuf//:any_cc_proto",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/cc/options:litert_gpu_options",
        "//omni:omni_engine",
        "//omni:omni_registry",
        "//omni:omni_session",
        "//omni/base:io_types",
        "//runtime/proto:any2any_metadata_cc_proto",
        "//runtime/proto:any2any_session_config_cc_proto",
        "//runtime/proto:omni_engine_settings_cc_proto",
        "//runtime/proto:omni_io_cc_proto",
        "//runtime/proto:speech2text_metadata_cc_proto",
        "//runtime/proto:speech2text_session_config_cc_proto",
        "//runtime/proto:text2image_metadata_cc_proto",
        "//runtime/proto:text2image_session_config_cc_proto",
        "//runtime/proto:text2speech_metadata_cc_proto",
        "//runtime/proto:text2speech_session_config_cc_proto",
        "//runtime/util:logging",
    ],
    alwayslink = True,
)

# Shared linker flags exporting only `litert_omni_*` symbols.
_OMNI_STRIP_LINKOPTS = select({
    "//build_config:with_keep_symbols": [],
    "//build_config:macos_with_keep_symbols": [],
    "//build_config:ios_with_keep_symbols": [],
    "@platforms//os:macos": ["-Wl,-x"],
    "@platforms//os:ios": ["-Wl,-x"],
    "@platforms//os:windows": [],
    "//conditions:default": ["-Wl,--strip-all"],
})

# Batteries-included LiteRT-Omni shared library linking all built-in models.
cc_binary(
    name = "litert-omni",
    additional_linker_inputs = [":omni_c_api_linux.lds"],
    features = ["-legacy_whole_archive"],
    linkopts = select({
        "@platforms//os:macos": [
            "-Wl,-exported_symbol,_litert_omni_*",
            "-Wl,-dead_strip",
            "-Wl,-headerpad_max_install_names",
        ],
        "@platforms//os:ios": [
            "-Wl,-exported_symbol,_litert_omni_*",
            "-Wl,-dead_strip",
            "-Wl,-headerpad_max_install_names",
        ],
        "@platforms//os:windows": [],
        "//conditions:default": [
            "-Wl,--no-undefined",
            "-Wl,--gc-sections",
            "-Wl,-Bsymbolic",
            "-Wl,-rpath,$$ORIGIN",
            "-Wl,-soname=liblitert-omni.so",
            "-Wl,--version-script=$(execpath :omni_c_api_linux.lds)",
        ],
    }) + _OMNI_STRIP_LINKOPTS,
    linkshared = 1,
    deps = [
        ":omni_c_api_lib",  # build_cleaner: keep
        "//omni/any2any:minicpm_o",  # build_cleaner: keep
        "//omni/any2any:qwen_omni_cc",  # build_cleaner: keep
        "//omni/speech2text:moonshine",  # build_cleaner: keep
        "//omni/speech2text:parakeet_ctc",  # build_cleaner: keep
        "//omni/speech2text:parakeet_tdt",  # build_cleaner: keep
        "//omni/speech2text:qwen3_asr",  # build_cleaner: keep
        "//omni/speech2text:whisper",  # build_cleaner: keep
        "//omni/text2image:bonsai_flux2",  # build_cleaner: keep
        "//omni/text2image:flux2_klein",  # build_cleaner: keep
        "//omni/text2image:flux3_klein",  # build_cleaner: keep
        "//omni/text2speech:kokoro",  # build_cleaner: keep
        "//omni/text2speech:qwen3_tts",  # build_cleaner: keep
        "//runtime/executor:default_gpu_accelerator",  # build_cleaner: keep
    ],
)
