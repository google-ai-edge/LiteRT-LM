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

load("@custom_pip_deps//:requirements.bzl", "requirement")
load("@rules_python//python:packaging.bzl", "py_package", "py_wheel")
load("@rules_python//python:defs.bzl", "py_binary")
load("@rules_python//python:defs.bzl", "py_library")
load("@rules_python//python:defs.bzl", "py_test")
load("//:version.bzl", "VERSION")

package(
    default_visibility = ["//python/litert_lm_cli:__subpackages__"],
)

version = select({
    "//python:dev_build": VERSION + ".dev$(DEV_VERSION)",
    "//conditions:default": VERSION,
})

genrule(
    name = "version_py",
    outs = ["version.py"],
    cmd = "echo 'VERSION = \"'" + version + "'\"' > $@",
)

py_library(
    name = "config",
    srcs = ["config.py"],
    data = ["config_schema.json"],
    imports = [".."],
    deps = [
        requirement("click"),
    ],
)

py_library(
    name = "model",
    srcs = ["model.py"],
    imports = [".."],
    deps = [
        ":config",
        "//python/litert_lm",
        "//python/litert_lm_builder:litertlm_peek",
        "//runtime/proto:llm_metadata_py_pb2",
        requirement("click"),
    ],
)

py_library(
    name = "help_formatter",
    srcs = ["help_formatter.py"],
    imports = [".."],
    deps = [requirement("click")],
)

py_test(
    name = "help_formatter_test",
    srcs = ["help_formatter_test.py"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":help_formatter",
        "@absl_py//absl/testing:absltest",
        requirement("click"),
    ],
)

py_library(
    name = "venv_manager",
    srcs = ["venv_manager.py"],
    imports = [".."],
    deps = [requirement("click")],
)

py_library(
    name = "common",
    srcs = ["common.py"],
    imports = [".."],
    deps = [
        ":config",
        requirement("click"),
    ],
)

py_library(
    name = "huggingface_download",
    srcs = ["huggingface_download.py"],
    imports = [".."],
    deps = [
        ":common",
        ":model",
        requirement("click"),
    ],
)

py_test(
    name = "venv_manager_test",
    srcs = ["venv_manager_test.py"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":venv_manager",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "common_test",
    srcs = ["common_test.py"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":common",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        requirement("click"),
    ],
)

py_test(
    name = "model_test",
    srcs = ["model_test.py"],
    tags = ["nowindows"],
    deps = [
        ":config",
        ":model",
        "//python/litert_lm",
        "//runtime/proto:llm_metadata_py_pb2",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "config_test",
    srcs = ["config_test.py"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":common",
        ":config",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        requirement("click"),
        requirement("jsonschema"),
    ],
)

py_test(
    name = "huggingface_download_test",
    srcs = ["huggingface_download_test.py"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":common",
        ":huggingface_download",
        ":model",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        requirement("click"),
    ],
)

py_library(
    name = "cli_helpers",
    srcs = ["cli_helpers.py"],
    imports = [".."],
    deps = [
        ":huggingface_download",
        ":model",
        requirement("click"),
        requirement("prompt_toolkit"),
        requirement("questionary"),
    ],
)

py_test(
    name = "cli_helpers_test",
    srcs = ["cli_helpers_test.py"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":cli_helpers",
        ":huggingface_download",
        ":model",
        "@absl_py//absl/testing:absltest",
        requirement("click"),
        requirement("prompt_toolkit"),
        requirement("questionary"),
    ],
)

py_library(
    name = "version",
    srcs = [":version_py"],
)

py_library(
    name = "main_lib",
    srcs = ["main.py"],
    imports = [".."],
    deps = [
        ":common",
        ":help_formatter",
        ":version",
        "//python/litert_lm",
        "//python/litert_lm_cli/commands:benchmark",
        "//python/litert_lm_cli/commands:convert",
        "//python/litert_lm_cli/commands:delete",
        "//python/litert_lm_cli/commands:describe",
        "//python/litert_lm_cli/commands:import",  # fixdeps: keep
        "//python/litert_lm_cli/commands:list",
        "//python/litert_lm_cli/commands:pack",
        "//python/litert_lm_cli/commands:rename",
        "//python/litert_lm_cli/commands:run",
        "//python/litert_lm_cli/commands:unpack",
        "//python/litert_lm_cli/commands/serve",
        requirement("click"),
    ],
)

py_test(
    name = "main_test",
    srcs = ["main_test.py"],
    imports = [".."],
    tags = [
        "nowindows",
    ],
    deps = [
        ":common",
        ":main_lib",
        "//python/litert_lm",
        "//python/litert_lm_cli/commands:run",
        "@absl_py//absl/testing:absltest",
        requirement("click"),
        requirement("prompt_toolkit"),
    ],
)

py_binary(
    name = "litert-lm",
    srcs = [
        "main.py",
    ],
    imports = [".."],
    main = "main.py",
    tags = [
        "noios",
        "nowindows",
    ],
    visibility = [
        "//learning/language/tunelab/gemma:__subpackages__",
        "//:__subpackages__",
    ],
    deps = [
        ":main_lib",
    ],
)

py_package(
    name = "package",
    packages = ["python.litert_lm_cli"],
    deps = [":litert-lm"],
)

py_wheel(
    name = "wheel",
    abi = "none",
    classifiers = [
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
    ],
    description_file = "README.md",
    distribution = select({
        "//python:dev_build": "litert-lm-nightly",
        "//conditions:default": "litert-lm",
    }),
    entry_points = {
        "console_scripts": [
            "litert-lm = litert_lm_cli.main:main",
        ],
    },
    # `pip install "litert-lm[intel]"` forwards the `intel` extra (the matching
    # OpenVINO runtime) to litert-lm-api.
    extra_requires_files = {":gen_intel_requires": "intel"},
    homepage = "https://github.com/google-ai-edge/LiteRT-LM",
    license = "Apache-2.0",
    platform = "any",
    python_requires = ">=3.11",
    python_tag = "py3",
    requires_file = ":gen_requires",
    strip_path_prefixes = ["python"],
    summary = "LiteRT-LM command line tool",
    version = version,
    deps = [":package"],
)

genrule(
    name = "gen_requires",
    outs = ["requires.txt"],
    cmd = select({
        "//python:dev_build": "echo 'litert-lm-api-nightly==" + VERSION + ".dev$(DEV_VERSION)' > $@ && echo 'litert-lm-builder-nightly==" + VERSION + ".dev$(DEV_VERSION)' >> $@",
        "//conditions:default": "echo 'litert-lm-api==" + VERSION + "' > $@ && echo 'litert-lm-builder==" + VERSION + "' >> $@",
    }) + """
        echo 'click' >> $@
        echo 'prompt_toolkit' >> $@
        echo 'typing-extensions' >> $@
        echo 'questionary' >> $@
    """,
)

genrule(
    name = "gen_intel_requires",
    outs = ["intel_requires.txt"],
    cmd = select({
        "//python:dev_build": "echo 'litert-lm-api-nightly[intel]==" + VERSION + ".dev$(DEV_VERSION)' > $@",
        "//conditions:default": "echo 'litert-lm-api[intel]==" + VERSION + "' > $@",
    }),
)
