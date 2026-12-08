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

load("@rules_python//python:defs.bzl", "py_binary")

py_binary(
    name = "multimodal_main",
    srcs = ["multimodal_main.py"],
    imports = ["../.."],
    tags = ["notap"],
    deps = [
        "//python/litert_lm",
        "@absl_py//absl:app",
        "@absl_py//absl/flags",
    ],
)

py_binary(
    name = "tool_main",
    srcs = ["tool_main.py"],
    imports = ["../.."],
    tags = ["notap"],
    deps = [
        "//python/litert_lm",
        "@absl_py//absl:app",
        "@absl_py//absl/flags",
    ],
)
