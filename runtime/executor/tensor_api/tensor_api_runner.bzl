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
_WIN_OS = Label("@platforms//os:windows")
_INCOMPATIBLE = Label("@platforms//:incompatible")
_WIN_DEF = Label("@litert//litert/c:windows_exported_symbols.def")
_WIN_DYNAMIC_LINK = Label("//runtime/executor/tensor_api:windows_litert_runtime_link_mode_dynamic")

_NOT_WINDOWS = select({
    _WIN_OS: [_INCOMPATIBLE],
    "//conditions:default": [],
})
_WIN_LINKER_INPUTS = select({
    _WIN_DYNAMIC_LINK: [],
    _WIN_OS: [_WIN_DEF],
    "//conditions:default": [],
})
_WIN_LINKOPTS = select({
    _WIN_DYNAMIC_LINK: [],
    _WIN_OS: [
        "/DEF:$(location {})".format(_WIN_DEF),
    ],
    "//conditions:default": [],
})

def tensor_api_litert_lm_binary(
        name,
        models = [],
        deps = [],
        tags = None,
        target_compatible_with = None,
        additional_linker_inputs = None,
        linkopts = None,
        allow_windows = False,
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
      tags: Optional tags; `"nowindows"` is added automatically unless
        `allow_windows` is True.
      target_compatible_with: Optional platform constraint (defaults to
        non-Windows unless `allow_windows` is True).
      additional_linker_inputs: Optional linker inputs; Windows `.def` symbol
        exports for LiteRT accelerator shlibs are appended on Windows when
        `allow_windows` is True.
      linkopts: Optional linker flags; `/DEF:` for LiteRT symbol exports is
        appended on Windows static-runtime builds when `allow_windows` is True.
      allow_windows: If True, drops the default Windows exclusion and appends
        Windows LiteRT C API `.def` linker exports. Static-runtime callers
        must have visibility to `@litert//litert/c:windows_exported_symbols.def`
        (currently scoped to `litert_c_users`).
      **kwargs: Additional keyword arguments forwarded to `cc_binary`
        (e.g., `copts`, `visibility`, `data`, `testonly`).
    """
    all_deps = [_LITERT_LM_MAIN_LIB, _TENSOR_API_EXECUTOR]
    if models != None:
        all_deps = all_deps + models
    if deps != None:
        all_deps = all_deps + deps

    if allow_windows:
        all_tags = tags
        all_compat = target_compatible_with
        all_linker_inputs = (
            additional_linker_inputs if additional_linker_inputs != None else []
        ) + _WIN_LINKER_INPUTS
        all_linkopts = (linkopts if linkopts != None else []) + _WIN_LINKOPTS
    else:
        all_tags = list(tags) if tags != None else []
        if "nowindows" not in all_tags:
            all_tags.append("nowindows")
        all_compat = target_compatible_with if target_compatible_with != None else _NOT_WINDOWS
        all_linker_inputs = additional_linker_inputs
        all_linkopts = linkopts

    cc_binary(
        name = name,
        additional_linker_inputs = all_linker_inputs,
        linkopts = all_linkopts,
        tags = all_tags,
        target_compatible_with = all_compat,
        deps = all_deps,
        **kwargs,
    )
