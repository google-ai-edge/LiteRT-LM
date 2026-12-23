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

"""Bazel macro for defining LiteRT-LM CLI binaries with Tensor API models."""

# [Google-internal load of `cc_binary`]
load("@rules_cc//cc:defs.bzl", "cc_binary")

_LITERT_LM_MAIN_LIB = Label("//runtime/engine:litert_lm_main_lib")
_TENSOR_API_EXECUTOR = Label("//runtime/executor/tensor_api:tensor_api_llm_executor")
_NOT_WINDOWS = select({
    "@platforms//os:windows": ["@platforms//:incompatible"],
    "//conditions:default": [],
})

def tensor_api_litert_lm_binary(
        name,
        models = [],
        deps = [],
        tags = None,
        target_compatible_with = None,
        **kwargs):
    """Defines a `cc_binary` reusing `litert_lm_main` with selected Tensor API models.

    Links the model-free `litert_lm_main_lib` entrypoint and
    `tensor_api_llm_executor` (`tensor_api_cpu` / `tensor_api_gpu` backends)
    together with the `alwayslink = 1` decoder libraries in `models` (each
    registering via `LITERT_TENSOR_REGISTER_DECODER`), so prototype and
    out-of-tree Tensor API models can run through LiteRT-LM without modifying
    `//`.

    Args:
      name: Name of the generated `cc_binary` target.
      models: List (or `select`) of `<model>_decoder` `cc_library` labels
        (typically with `alwayslink = 1`) to register in `DecoderRegistry`.
      deps: Additional C++ library dependencies for the binary.
      tags: Optional tags; `"nowindows"` is added automatically if not present.
      target_compatible_with: Optional platform constraint (defaults to non-Windows).
      **kwargs: Additional keyword arguments forwarded to `cc_binary`
        (e.g., `copts`, `linkopts`, `visibility`, `data`, `testonly`).
    """
    all_deps = [_LITERT_LM_MAIN_LIB, _TENSOR_API_EXECUTOR]
    if models != None:
        all_deps = all_deps + models
    if deps != None:
        all_deps = all_deps + deps

    all_tags = list(tags) if tags != None else []
    if "nowindows" not in all_tags:
        all_tags.append("nowindows")

    cc_binary(
        name = name,
        deps = all_deps,
        tags = all_tags,
        target_compatible_with = (
            target_compatible_with if target_compatible_with != None else _NOT_WINDOWS
        ),
        **kwargs
    )
