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

load("@bazel_skylib//lib:selects.bzl", "selects")
load("@bazel_skylib//rules:copy_file.bzl", "copy_file")
load("@litert//third_party/intel_openvino:openvino_version.bzl", "OPENVINO_PEP440_VERSION")
load("@rules_python//python:packaging.bzl", "py_package", "py_wheel")
load("//:version.bzl", "VERSION")
load("@rules_python//python:defs.bzl", "py_library")
load("@rules_python//python:defs.bzl", "py_test")

package(default_visibility = ["//visibility:public"])

py_library(
    name = "_npu",
    srcs = ["_npu.py"],
    visibility = ["//visibility:private"],
)

py_library(
    name = "interfaces",
    srcs = ["interfaces.py"],
    deps = [
        ":_ffi",
        ":_messages",
        ":_npu",
    ],
)

py_library(
    name = "model_info",
    srcs = ["model_info.py"],
    deps = [
        ":_ffi",
        ":interfaces",
    ],
)

py_library(
    name = "_messages",
    srcs = ["_messages.py"],
)

py_library(
    name = "tools",
    srcs = ["tools.py"],
    deps = [":interfaces"],
)

py_library(
    name = "_ffi",
    srcs = ["_ffi.py"],
    data = select({
        ":use_prebuilt_c_api": [":prebuilt_litert_lm_lib"],
        "//conditions:default": [":default_libs"],
    }),
)

py_library(
    name = "utils",
    srcs = ["utils.py"],
    deps = [
        ":_ffi",
        ":interfaces",
    ],
)

py_library(
    name = "_lifecycle",
    srcs = ["_lifecycle.py"],
    deps = [":_ffi"],
)

py_library(
    name = "session",
    srcs = ["session.py"],
    deps = [
        ":_ffi",
        ":_lifecycle",
        ":interfaces",
    ],
)

py_library(
    name = "conversation",
    srcs = ["conversation.py"],
    deps = [
        ":_ffi",
        ":_lifecycle",
        ":_messages",
        ":interfaces",
        ":utils",
    ],
)

py_library(
    name = "_experimental_flags",
    srcs = ["_experimental_flags.py"],
    visibility = ["//visibility:private"],
)

py_library(
    name = "engine",
    srcs = ["engine.py"],
    deps = [
        ":_experimental_flags",
        ":_ffi",
        ":_lifecycle",
        ":_messages",
        ":conversation",
        ":interfaces",
        ":session",
        ":tools",
        ":utils",
    ],
)

py_library(
    name = "embedding_engine",
    srcs = ["embedding_engine.py"],
    deps = [
        ":_ffi",
        ":_messages",
        ":interfaces",
    ],
)

py_library(
    name = "benchmark",
    srcs = ["benchmark.py"],
    deps = [
        ":_experimental_flags",
        ":_ffi",
        ":interfaces",
        ":utils",
    ],
)

config_setting(
    name = "use_prebuilt_c_api",
    define_values = {
        "use_prebuilt_c_api": "true",
    },
)

py_library(
    name = "litert_lm",
    srcs = ["__init__.py"],
    deps = [
        ":_experimental_flags",
        ":_ffi",
        ":_messages",
        ":_npu",
        ":benchmark",
        ":conversation",
        ":embedding_engine",
        ":engine",
        ":interfaces",
        ":model_info",
        ":session",
        ":tools",
    ],
)

py_test(
    name = "engine_test",
    srcs = ["engine_test.py"],
    data = [
        "//models/gemma4:chat_template_e2b_e4b.jinja",
        "//runtime/components/testdata",
        "//runtime/testdata",
    ],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":litert_lm",
        "@absl_py//absl/flags",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "model_info_test",
    srcs = ["model_info_test.py"],
    data = ["//runtime/testdata"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":litert_lm",
        "@absl_py//absl/flags",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "debug_artifacts_test",
    srcs = ["debug_artifacts_test.py"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":interfaces",
        ":litert_lm",
        ":session",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "embedding_engine_test",
    srcs = ["embedding_engine_test.py"],
    data = ["//runtime/testdata"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":litert_lm",
        "@absl_py//absl/flags",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "tool_test",
    srcs = ["tool_test.py"],
    data = ["//runtime/testdata"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":litert_lm",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "end_of_turn_test",
    srcs = ["end_of_turn_test.py"],
    data = ["//runtime/testdata:end_of_turn_json"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":litert_lm",
        "@absl_py//absl/flags",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "aliases_test",
    srcs = ["aliases_test.py"],
    data = ["//runtime/testdata"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":litert_lm",
        "@absl_py//absl/flags",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "errors_test",
    srcs = ["errors_test.py"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":litert_lm",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "lifecycle_test",
    srcs = ["lifecycle_test.py"],
    data = ["//runtime/testdata"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":litert_lm",
        "@absl_py//absl/flags",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "messages_test",
    srcs = ["messages_test.py"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":litert_lm",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

# Prebuilt shared libraries staged alongside liblitert-lm.{so,dylib,dll} so
# they can be resolved via $ORIGIN / @loader_path / same-directory lookup at
# runtime.
_PREBUILT_LIBS = [
    "libwebgpu_dawn",
]

_WINDOWS_PREBUILT_LIBS = [
    "webgpu_dawn",
]

genrule(
    name = "copy_prebuilt_libs_so",
    srcs = select({
        "//build_config:linux_x86_64": ["//prebuilt/linux_x86_64:" + lib + ".so" for lib in _PREBUILT_LIBS],
        "//build_config:linux_arm64": ["//prebuilt/linux_arm64:" + lib + ".so" for lib in _PREBUILT_LIBS],
        "//conditions:default": [],
    }),
    outs = [lib + ".so" for lib in _PREBUILT_LIBS],
    cmd = """
        SRCS_ARRAY=($(SRCS))
        OUTS_ARRAY=($(OUTS))
        if [ $${#SRCS_ARRAY[@]} -gt 0 ]; then
            for i in $${!SRCS_ARRAY[@]}; do
                cp $${SRCS_ARRAY[$$i]} $${OUTS_ARRAY[$$i]}
                # Set the rpath to '$$ORIGIN'
                $(location //build_config:patchelf_exe) --set-rpath '$$ORIGIN' $${OUTS_ARRAY[$$i]}
            done
        else
            for out in $${OUTS_ARRAY[@]}; do
                touch $$out
            done
        fi
    """,
    tags = ["manual"],
    tools = ["//build_config:patchelf_exe"],
)

genrule(
    name = "copy_prebuilt_libs_dylib",
    srcs = select({
        "@platforms//os:macos": ["//prebuilt/macos_arm64:" + lib + ".dylib" for lib in _PREBUILT_LIBS],
        "//conditions:default": [],
    }),
    outs = [lib + ".dylib" for lib in _PREBUILT_LIBS],
    cmd = """
        SRCS_ARRAY=($(SRCS))
        OUTS_ARRAY=($(OUTS))
        if [ $${#SRCS_ARRAY[@]} -gt 0 ]; then
            for i in $${!SRCS_ARRAY[@]}; do
                cp $${SRCS_ARRAY[$$i]} $${OUTS_ARRAY[$$i]}
            done
        else
            for out in $${OUTS_ARRAY[@]}; do
                touch $$out
            done
        fi
    """,
    tags = ["manual"],
)

genrule(
    name = "copy_windows_prebuilt_libs_dll",
    srcs = select({
        "//build_config:windows_arm64": ["//prebuilt/windows_arm64:" + lib + ".dll" for lib in _WINDOWS_PREBUILT_LIBS],
        "@platforms//os:windows": ["//prebuilt/windows_x86_64:" + lib + ".dll" for lib in _WINDOWS_PREBUILT_LIBS],
        "//conditions:default": [],
    }),
    outs = [lib + ".dll" for lib in _WINDOWS_PREBUILT_LIBS],
    cmd = """
        SRCS_ARRAY=($(SRCS))
        OUTS_ARRAY=($(OUTS))
        if [ $${#SRCS_ARRAY[@]} -gt 0 ]; then
            for i in $${!SRCS_ARRAY[@]}; do
                cp $${SRCS_ARRAY[$$i]} $${OUTS_ARRAY[$$i]}
            done
        else
            for out in $${OUTS_ARRAY[@]}; do
                touch $$out
            done
        fi
    """,
    tags = ["manual"],
)

# Windows ARM64 libraries are bundled either when packaging the win_arm64 wheel
# (on any host, see "wheel_platform_*" below) or when building on Windows
# ARM64.
selects.config_setting_group(
    name = "windows_arm64_libs",
    match_any = [
        ":wheel_platform_windows_arm64",
        "//build_config:windows_arm64",
    ],
)

copy_file(
    name = "copy_dxcompiler_dll",
    src = select({
        ":windows_arm64_libs": "@directx_shader_compiler//:dxcompiler_arm64",
        "//conditions:default": "@directx_shader_compiler//:dxcompiler",
    }),
    out = "dxcompiler.dll",
)

copy_file(
    name = "copy_dxil_dll",
    src = select({
        ":windows_arm64_libs": "@directx_shader_compiler//:dxil_arm64",
        "//conditions:default": "@directx_shader_compiler//:dxil",
    }),
    out = "dxil.dll",
)

copy_file(
    name = "copy_openvino_dispatch_dll",
    src = "@litert//litert/vendors/intel_openvino/dispatch:LiteRtDispatch",
    out = "vendors/intel_openvino/dispatch/LiteRtDispatch.dll",
)

copy_file(
    name = "copy_qualcomm_dispatch_dll",
    src = "@litert//litert/vendors/qualcomm/dispatch:LiteRtDispatch_Qualcomm",
    out = "vendors/qualcomm/dispatch/LiteRtDispatch_Qualcomm.dll",
    tags = ["manual"],
)

filegroup(
    name = "copy_prebuilt_libs_dll",
    srcs = [
        ":copy_dxcompiler_dll",
        ":copy_dxil_dll",
        ":copy_windows_prebuilt_libs_dll",
    ] + select({
        # OpenVINO does not support Windows ARM64; bundle Qualcomm dispatch instead.
        "//build_config:windows_arm64": [":copy_qualcomm_dispatch_dll"],
        "//conditions:default": [":copy_openvino_dispatch_dll"],
    }),
    tags = ["manual"],
)

filegroup(
    name = "prebuilt_litert_lm_so_sources",
    srcs = select({
        ":wheel_platform_linux_x86_64": ["//prebuilt/linux_x86_64:liblitert-lm.so"],
        ":wheel_platform_linux_arm64": ["//prebuilt/linux_arm64:liblitert-lm.so"],
        ":wheel_platform_android_arm64": ["//prebuilt/android_arm64:liblitert-lm.so"],
        ":wheel_platform_android_x86_64": ["//prebuilt/android_x86_64:liblitert-lm.so"],
        "//conditions:default": [],
    }),
)

filegroup(
    name = "prebuilt_litert_lm_dylib_sources",
    srcs = select({
        ":wheel_platform_macos_arm64": ["//prebuilt/macos_arm64:liblitert-lm.dylib"],
        "//conditions:default": [],
    }),
)

filegroup(
    name = "prebuilt_litert_lm_dll_sources",
    srcs = select({
        ":wheel_platform_windows_x86_64": ["//prebuilt/windows_x86_64:litert-lm.dll"],
        ":wheel_platform_windows_arm64": ["//prebuilt/windows_arm64:litert-lm.dll"],
        "//conditions:default": [],
    }),
)

genrule(
    name = "copy_litert_lm_so",
    srcs = select({
        ":use_prebuilt_c_api": [":prebuilt_litert_lm_so_sources"],
        "//conditions:default": ["//c:litert-lm"],
    }),
    outs = ["liblitert-lm.so"],
    cmd = """
        SRCS_ARRAY=($(SRCS))
        OUTS_ARRAY=($(OUTS))
        if [ $${#SRCS_ARRAY[@]} -gt 0 ]; then
            cp $${SRCS_ARRAY[0]} $${OUTS_ARRAY[0]}
        else
            touch $${OUTS_ARRAY[0]}
        fi
    """,
)

genrule(
    name = "copy_litert_lm_dylib",
    srcs = select({
        ":use_prebuilt_c_api": [":prebuilt_litert_lm_dylib_sources"],
        "//conditions:default": ["//c:litert-lm"],
    }),
    outs = ["liblitert-lm.dylib"],
    cmd = """
        SRCS_ARRAY=($(SRCS))
        OUTS_ARRAY=($(OUTS))
        if [ $${#SRCS_ARRAY[@]} -gt 0 ]; then
            cp $${SRCS_ARRAY[0]} $${OUTS_ARRAY[0]}
        else
            touch $${OUTS_ARRAY[0]}
        fi
    """,
)

genrule(
    name = "copy_litert_lm_dll",
    srcs = select({
        ":use_prebuilt_c_api": [":prebuilt_litert_lm_dll_sources"],
        "//conditions:default": ["//c:litert-lm"],
    }),
    outs = ["litert-lm.dll"],
    cmd = """
        SRCS_ARRAY=($(SRCS))
        OUTS_ARRAY=($(OUTS))
        if [ $${#SRCS_ARRAY[@]} -gt 0 ]; then
            cp $${SRCS_ARRAY[0]} $${OUTS_ARRAY[0]}
        else
            touch $${OUTS_ARRAY[0]}
        fi
    """,
)

selects.config_setting_group(
    name = "windows_arm64_qualcomm_dispatch",
    match_all = [
        ":wheel_platform_windows_arm64",
        "//build_config:windows_arm64",
    ],
)

filegroup(
    name = "prebuilt_litert_lm_lib",
    srcs = select({
        # Use "wheel_platform_*" as condition to allow cross-compilation since
        # no native binaries is built.
        ":wheel_platform_macos_arm64": [":copy_litert_lm_dylib"],
        ":wheel_platform_windows_x86_64": [
            ":copy_dxcompiler_dll",
            ":copy_dxil_dll",
            ":copy_litert_lm_dll",
            ":copy_openvino_dispatch_dll",
        ],
        ":wheel_platform_windows_arm64": [
            ":copy_dxcompiler_dll",
            ":copy_dxil_dll",
            ":copy_litert_lm_dll",
        ],
        ":wheel_platform_linux_x86_64": [":copy_litert_lm_so"],
        ":wheel_platform_linux_arm64": [":copy_litert_lm_so"],
        ":wheel_platform_android_arm64": [":copy_litert_lm_so"],
        ":wheel_platform_android_x86_64": [":copy_litert_lm_so"],
        # default is empty since the prebuilt_litert_lm_lib might not exist.
        "//conditions:default": [],
    }) + select({
        # LiteRtDispatch_Qualcomm is built from source for Windows ARM64, so
        # include it only when targeting Windows ARM64 (omitted when
        # cross-packaging dev wheels from Linux).
        ":windows_arm64_qualcomm_dispatch": [":copy_qualcomm_dispatch_dll"],
        "//conditions:default": [],
    }),
)

filegroup(
    name = "default_libs",
    srcs = select({
        "@platforms//os:windows": [":copy_litert_lm_dll"],
        "@platforms//os:macos": [":copy_litert_lm_dylib"],
        "//conditions:default": [":copy_litert_lm_so"],
    }) + select({
        "@platforms//os:macos": [":copy_prebuilt_libs_dylib"],
        "@platforms//os:windows": [":copy_prebuilt_libs_dll"],
        "@platforms//os:linux": [":copy_prebuilt_libs_so"],
        "//conditions:default": [],
    }),
)

# Use "wheel_platform" to allow cross-compliling the wheel package.
config_setting(
    name = "wheel_platform_linux_x86_64",
    define_values = {"wheel_platform": "linux_x86_64"},
)

config_setting(
    name = "wheel_platform_linux_arm64",
    define_values = {"wheel_platform": "linux_arm64"},
)

config_setting(
    name = "wheel_platform_windows_x86_64",
    define_values = {"wheel_platform": "windows_x86_64"},
)

config_setting(
    name = "wheel_platform_windows_arm64",
    define_values = {"wheel_platform": "windows_arm64"},
)

config_setting(
    name = "wheel_platform_macos_arm64",
    define_values = {"wheel_platform": "macos_arm64"},
)

config_setting(
    name = "wheel_platform_android_arm64",
    define_values = {"wheel_platform": "android_arm64"},
)

config_setting(
    name = "wheel_platform_android_x86_64",
    define_values = {"wheel_platform": "android_x86_64"},
)

py_package(
    name = "package",
    # Explicitly specify packages to avoid including transitively linked shared
    # libraries (like duplicate .so files in _solib_*/...) in the wheel.
    packages = ["python.litert_lm"],
    deps = [
        ":litert_lm",
        "//python/litert_lm/model_sync",
    ],
)

# To build normal wheel:
# $ bazel build -c opt //python/litert_lm:wheel
#
# To build nightly wheel:
# $ DATE=$(date +'%Y%m%d')
# $ bazel build \
#     --define=DEV_BUILD=1 \
#     --define=DEV_VERSION=${DATE} \
#     -c opt //python/litert_lm:wheel
py_wheel(
    name = "wheel",
    abi = "none",
    classifiers = [
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: POSIX :: Linux",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: MacOS :: MacOS X",
    ],
    description_file = "README.md",
    distribution = select({
        "//python:dev_build": "litert-lm-api-nightly",
        "//conditions:default": "litert-lm-api",
    }),
    # `pip install "litert-lm-api[intel]"` installs the OpenVINO runtime that
    # the bundled Intel OpenVINO dispatch library is built against. The
    # version comes from the same @litert commit as that library. Only the
    # win_amd64 wheel bundles the library, so the marker limits the
    # requirement to Windows x64; on other platforms the extra installs
    # nothing.
    extra_requires = {
        "intel": [
            "openvino==" + OPENVINO_PEP440_VERSION +
            "; sys_platform == 'win32' and platform_machine == 'AMD64'",
        ],
    },
    homepage = "https://github.com/google-ai-edge/LiteRT-LM",
    license = "Apache-2.0",
    platform = select({
        ":wheel_platform_linux_x86_64": "manylinux_2_27_x86_64",
        ":wheel_platform_linux_arm64": "manylinux_2_27_aarch64",
        ":wheel_platform_macos_arm64": "macosx_12_0_arm64",
        ":wheel_platform_windows_x86_64": "win_amd64",
        ":wheel_platform_windows_arm64": "win_arm64",
        ":wheel_platform_android_arm64": "android_23_arm64_v8a",
        ":wheel_platform_android_x86_64": "android_23_x86_64",
        "//conditions:default": "any",
    }),
    python_requires = ">=3.11",
    python_tag = "py3",
    strip_path_prefixes = ["python"],
    summary = "LiteRT-LM inference library",
    version = select({
        "//python:dev_build": VERSION + ".dev$(DEV_VERSION)",
        "//conditions:default": VERSION,
    }),
    deps = [":package"],
)
