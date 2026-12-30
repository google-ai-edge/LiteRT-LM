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
load("@rules_python//python:defs.bzl", "py_test")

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

_C99_HEADER_STEMS = [
    "api",
    "api_export",
    "common",
    "engine",
    "error_reporter",
    "input_source",
    "output",
    "registry",
    "session",
]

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

# Test-only fake Omni model factories for fast host C++ and Python tests.
cc_library(
    name = "fake_test_factory",
    testonly = True,
    srcs = ["fake_test_factory.cc"],
    deps = [
        "@com_google_protobuf//:any_cc_proto",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_options",
        "//omni:multi_staged_session",
        "//omni:omni_engine",
        "//omni:omni_registry",
        "//omni:omni_session",
        "//omni/base:io_types",
        "//omni/base:stage",
        "//runtime/components:model_resources",
        "//runtime/framework:threadpool",
        "//runtime/proto:any2any_metadata_cc_proto",
        "//runtime/proto:any2any_model_type_cc_proto",
        "//runtime/proto:any2any_session_config_cc_proto",
        "//runtime/proto:image_gen_model_type_cc_proto",
        "//runtime/proto:speech2text_metadata_cc_proto",
        "//runtime/proto:speech2text_model_type_cc_proto",
        "//runtime/proto:speech2text_session_config_cc_proto",
        "//runtime/proto:text2image_metadata_cc_proto",
        "//runtime/proto:text2image_session_config_cc_proto",
        "//runtime/proto:text2speech_metadata_cc_proto",
        "//runtime/proto:text2speech_model_type_cc_proto",
        "//runtime/proto:text2speech_session_config_cc_proto",
    ],
    alwayslink = True,
)

# Lightweight test shared library linking `omni/c:omni_c_api_lib` + `:fake_test_factory`.
cc_binary(
    name = "litert-omni-test",
    testonly = True,
    additional_linker_inputs = ["//omni/c:omni_c_api_linux.lds"],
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
            "-Wl,-soname=liblitert-omni-test.so",
            "-Wl,--version-script=$(execpath //omni/c:omni_c_api_linux.lds)",
        ],
    }) + _OMNI_STRIP_LINKOPTS,
    linkshared = 1,
    deps = [
        ":fake_test_factory",  # build_cleaner: keep
        "//omni/c:omni_c_api_lib",  # build_cleaner: keep
    ],
)

# Pure-C ABI helper passing arbitrary integers to enum-taking C API functions.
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
        "//omni/c:common_headers",
        "//omni/c:error_reporter_headers",
        "//omni/c:omni_c_api_lib",
    ],
)

# Generates 9 tiny C99 translation units, each including one public header
# standalone, verifying strict self-containment under C99.
genrule(
    name = "gen_standalone_c99_header_checks",
    testonly = True,
    outs = ["check_%s_c99.c" % h for h in _C99_HEADER_STEMS],
    cmd = "\n".join([
        'printf \'#include "omni/c/%s.h"\\nint litert_omni_c99_check_%s(void) { return 0; }\\n\' > $(execpath check_%s_c99.c)' % (h, h, h)
        for h in _C99_HEADER_STEMS
    ]),
)

cc_library(
    name = "standalone_c99_headers_check",
    testonly = True,
    srcs = [":gen_standalone_c99_header_checks"],
    copts = select({
        "@platforms//os:windows": [],
        "//conditions:default": [
            "-std=c99",
            "-pedantic-errors",
            "-Wstrict-prototypes",
            "-Werror",
            "--no-system-header-prefix=omni/c/",
        ],
    }),
    visibility = ["//visibility:private"],
    deps = ["//omni/c:omni_c_api_headers"],
    alwayslink = True,
)

# Strict C99 header compilation (umbrella + all standalone headers) and link test.
cc_test(
    name = "omni_c_api_c99_test",
    srcs = ["omni_c_api_c99_test.c"],
    copts = select({
        "@platforms//os:windows": [],
        "//conditions:default": [
            "-std=c99",
            "-pedantic-errors",
            "-Wstrict-prototypes",
            "-Werror",
            "--no-system-header-prefix=omni/c/",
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
        ":standalone_c99_headers_check",  # build_cleaner: keep
        "//omni/c:omni_c_api_headers",
        "//omni/c:omni_c_api_lib",
    ],
)

# Comprehensive C API contract, protobuf decoding, concurrency, and lifetime unit test.
cc_test(
    name = "omni_c_api_test",
    srcs = ["omni_c_api_test.cc"],
    target_compatible_with = select({
        "@platforms//os:ios": [],
        "@platforms//os:linux": [],
        "@platforms//os:osx": [],
        "@platforms//os:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":c_abi_enum_test_helper",
        ":fake_test_factory",  # build_cleaner: keep
        "@com_google_protobuf//:any_cc_proto",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "//omni/c:error_reporter_internal",
        "//omni/c:omni_c_api_headers",
        "//omni/c:omni_c_api_lib",
        "//runtime/proto:any2any_metadata_cc_proto",
        "//runtime/proto:any2any_model_type_cc_proto",
        "//runtime/proto:any2any_session_config_cc_proto",
        "//runtime/proto:image_gen_model_type_cc_proto",
        "//runtime/proto:omni_engine_settings_cc_proto",
        "//runtime/proto:omni_io_cc_proto",
        "//runtime/proto:speech2text_metadata_cc_proto",
        "//runtime/proto:speech2text_model_type_cc_proto",
        "//runtime/proto:speech2text_session_config_cc_proto",
        "//runtime/proto:text2image_metadata_cc_proto",
        "//runtime/proto:text2image_session_config_cc_proto",
        "//runtime/proto:text2speech_metadata_cc_proto",
        "//runtime/proto:text2speech_model_type_cc_proto",
        "//runtime/proto:text2speech_session_config_cc_proto",
        "//runtime/util:logging",
    ],
)

_ABI_TEST_ARGS = [
    "--build_file=$(rlocationpath //omni/c:BUILD)",
    "--symbols=$(rlocationpath //omni/c:omni_c_api_symbols.txt)",
] + ["--header=$(rlocationpath //omni/c:%s)" % h for h in _PUBLIC_HEADERS]

_ABI_TEST_DATA = [
    "//omni/c:BUILD",
    "//omni/c:omni_c_api_symbols.txt",
] + ["//omni/c:%s" % h for h in _PUBLIC_HEADERS]

# Verifies that all public headers are included by `api.h`, every exported
# symbol has a valid version tag, and declarations match `omni_c_api_symbols.txt`.
py_test(
    name = "omni_c_api_abi_test",
    srcs = ["omni_c_api_abi_test.py"],
    args = _ABI_TEST_ARGS,
    data = _ABI_TEST_DATA,
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "nowindows",
    ],
    target_compatible_with = select({
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "@rules_python//python/runfiles",
        "@absl_py//absl/flags",
        "@absl_py//absl/testing:absltest",
    ],
)

# Verifies that the linked Linux shared library exports exactly the symbols in
# `omni_c_api_symbols.txt` under version node `LITERT_OMNI_C_API_0.1` with zero
# leaked non-C-API symbols.
py_test(
    name = "omni_c_api_so_symbols_test",
    srcs = ["omni_c_api_abi_test.py"],
    args = _ABI_TEST_ARGS + [
        "--shared_lib=$(rlocationpath :litert-omni-test)",
    ],
    data = _ABI_TEST_DATA + [":litert-omni-test"],
    main = "omni_c_api_abi_test.py",
    tags = [
        "noandroid",
        "noasan",
        "noios",
        "nomacos",
        "nomsan",
        "notsan",
        "nowindows",
    ],
    target_compatible_with = select({
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "@rules_python//python/runfiles",
        "@absl_py//absl/flags",
        "@absl_py//absl/testing:absltest",
    ],
)
