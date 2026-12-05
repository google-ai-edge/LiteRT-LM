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
load("@rules_python//python:defs.bzl", "py_test")
load(
    "@org_tensorflow//tensorflow:pytype.default.bzl",
    "pytype_strict_library",
)

package(default_visibility = ["//visibility:public"])

pytype_strict_library(
    name = "convert",
    srcs = ["convert.py"],
    imports = [".."],
    deps = [
        "//python/litert_lm_cli:help_formatter",
        "//python/litert_lm_cli:model",
        "//python/litert_lm_cli:venv_manager",
        requirement("click"),
    ],
)

pytype_strict_library(
    name = "list",
    srcs = ["list.py"],
    imports = [".."],
    deps = [
        "//python/litert_lm_cli:help_formatter",
        "//python/litert_lm_cli:model",
        requirement("click"),
    ],
)

pytype_strict_library(
    name = "import",
    srcs = ["import.py"],
    imports = [".."],
    deps = [
        "//python/litert_lm/model_sync",
        "//python/litert_lm_cli:cli_helpers",
        "//python/litert_lm_cli:common",
        "//python/litert_lm_cli:help_formatter",
        "//python/litert_lm_cli:huggingface_download",
        "//python/litert_lm_cli:model",
        requirement("click"),
    ],
)

pytype_strict_library(
    name = "describe",
    srcs = ["describe.py"],
    imports = [".."],
    deps = [
        "//python/litert_lm",
        "//python/litert_lm_cli:cli_helpers",
        "//python/litert_lm_cli:common",
        "//python/litert_lm_cli:help_formatter",
        "//python/litert_lm_cli:huggingface_download",
        "//python/litert_lm_cli:model",
        requirement("click"),
    ],
)

pytype_strict_library(
    name = "delete",
    srcs = ["delete.py"],
    imports = [".."],
    deps = [
        "//python/litert_lm_cli:help_formatter",
        "//python/litert_lm_cli:model",
        requirement("click"),
    ],
)

pytype_strict_library(
    name = "rename",
    srcs = ["rename.py"],
    imports = [".."],
    deps = [
        "//python/litert_lm_cli:help_formatter",
        "//python/litert_lm_cli:model",
        requirement("click"),
    ],
)

pytype_strict_library(
    name = "pack",
    srcs = ["pack.py"],
    imports = [".."],
    deps = [
        "//python/litert_lm_builder:litertlm_builder",
        "//python/litert_lm_cli:common",
        "//python/litert_lm_cli:help_formatter",
        requirement("click"),
    ],
)

pytype_strict_library(
    name = "unpack",
    srcs = ["unpack.py"],
    imports = [".."],
    deps = [
        "//python/litert_lm_builder:litertlm_builder",
        "//python/litert_lm_cli:help_formatter",
        "//python/litert_lm_cli:model",
        requirement("click"),
    ],
)

pytype_strict_library(
    name = "benchmark",
    srcs = ["benchmark.py"],
    imports = [".."],
    deps = [
        "//python/litert_lm",
        "//python/litert_lm_cli:cli_helpers",
        "//python/litert_lm_cli:common",
        "//python/litert_lm_cli:help_formatter",
        "//python/litert_lm_cli:huggingface_download",
        "//python/litert_lm_cli:model",
        requirement("click"),
    ] + select({
        "//conditions:default": [],
    }),
)

pytype_strict_library(
    name = "run",
    srcs = ["run.py"],
    imports = [".."],
    deps = [
        "//python/litert_lm",
        "//python/litert_lm_cli:cli_helpers",
        "//python/litert_lm_cli:common",
        "//python/litert_lm_cli:help_formatter",
        "//python/litert_lm_cli:huggingface_download",
        "//python/litert_lm_cli:model",
        "//runtime/proto:llm_metadata_py_pb2",
        requirement("click"),
        requirement("prompt_toolkit"),
    ] + select({
        "//conditions:default": [],
    }),
)

py_test(
    name = "import_test",
    srcs = ["import_test.py"],
    tags = [
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":import",  # fixdeps: keep
        "@flatbuffers//:runtime_py",
        "//python/litert_lm_builder:litertlm_header_schema_py",
        "//python/litert_lm_cli:cli_helpers",
        "//python/litert_lm_cli:huggingface_download",  # fixdeps: keep
        "//python/litert_lm_cli:model",  # fixdeps: keep
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        requirement("click"),
    ],
)

py_test(
    name = "describe_test",
    srcs = ["describe_test.py"],
    tags = [
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":describe",
        "//python/litert_lm",
        "//python/litert_lm_cli:model",
        "@absl_py//absl/testing:absltest",
        requirement("click"),
    ],
)

py_test(
    name = "run_test",
    srcs = ["run_test.py"],
    tags = [
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":run",
        "//python/litert_lm",
        "//python/litert_lm_cli:model",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        requirement("prompt_toolkit"),
    ],
)
