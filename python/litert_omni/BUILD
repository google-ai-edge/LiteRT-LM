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

load("@rules_python//python:defs.bzl", "py_library")
load("@rules_python//python:defs.bzl", "py_test")

package(default_visibility = ["//visibility:public"])

py_library(
    name = "interfaces",
    srcs = ["interfaces.py"],
)

py_library(
    name = "_ffi",
    srcs = ["_ffi.py"],
    deps = [
        ":interfaces",  # build_cleaner: keep
        "//runtime/proto:omni_io_py_pb2",
    ],
)

py_library(
    name = "_lifecycle",
    srcs = ["_lifecycle.py"],
)

py_library(
    name = "input_source",
    srcs = ["input_source.py"],
    deps = [
        ":_ffi",  # build_cleaner: keep
        ":_lifecycle",  # build_cleaner: keep
        ":interfaces",  # build_cleaner: keep
        "//runtime/proto:omni_io_py_pb2",
    ],
)

py_library(
    name = "session",
    srcs = ["session.py"],
    deps = [
        ":_ffi",  # build_cleaner: keep
        ":_lifecycle",  # build_cleaner: keep
        ":input_source",  # build_cleaner: keep
        ":interfaces",  # build_cleaner: keep
    ],
)

py_library(
    name = "engine",
    srcs = ["engine.py"],
    deps = [
        ":_ffi",  # build_cleaner: keep
        ":_lifecycle",  # build_cleaner: keep
        ":input_source",  # build_cleaner: keep
        ":interfaces",  # build_cleaner: keep
        ":session",  # build_cleaner: keep
        "//runtime/proto:omni_engine_settings_py_pb2",
        "@com_google_protobuf//:protobuf_python",
    ],
)

# Model-free Python package (does not bundle `//omni/c:litert-omni` in `data`).
# Used by hermetic tests with `//omni/c/tests:litert-omni-test` and by callers
# that load a custom shared library via `load_library()`.
py_library(
    name = "litert_omni_core",
    srcs = ["__init__.py"],
    deps = [
        ":_ffi",  # build_cleaner: keep
        ":engine",  # build_cleaner: keep
        ":input_source",  # build_cleaner: keep
        ":interfaces",  # build_cleaner: keep
        ":session",  # build_cleaner: keep
    ],
)

# Default batteries-included LiteRT-Omni Python package bundling all built-in
# Omni models via `//omni/c:litert-omni`.
py_library(
    name = "litert_omni",
    srcs = ["__init__.py"],
    data = ["//omni/c:litert-omni"],
    deps = [
        ":_ffi",  # build_cleaner: keep
        ":engine",  # build_cleaner: keep
        ":input_source",  # build_cleaner: keep
        ":interfaces",  # build_cleaner: keep
        ":session",  # build_cleaner: keep
    ],
)

py_test(
    name = "errors_test",
    srcs = ["errors_test.py"],
    data = ["//omni/c/tests:litert-omni-test"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":_ffi",
        ":litert_omni_core",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@com_google_protobuf//:protobuf_python",
    ],
)

py_test(
    name = "lifecycle_test",
    srcs = ["lifecycle_test.py"],
    data = ["//omni/c/tests:litert-omni-test"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":_ffi",
        ":_lifecycle",
        ":input_source",
        ":litert_omni_core",
        ":session",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "engine_test",
    srcs = ["engine_test.py"],
    data = ["//omni/c/tests:litert-omni-test"],
    imports = [".."],
    tags = ["nowindows"],
    deps = [
        ":_ffi",
        ":litert_omni_core",
        "//runtime/proto:any2any_metadata_py_pb2",
        "//runtime/proto:any2any_model_type_py_pb2",
        "//runtime/proto:any2any_session_config_py_pb2",
        "//runtime/proto:image_gen_model_type_py_pb2",
        "//runtime/proto:speech2text_metadata_py_pb2",
        "//runtime/proto:speech2text_model_type_py_pb2",
        "//runtime/proto:speech2text_session_config_py_pb2",
        "//runtime/proto:text2image_metadata_py_pb2",
        "//runtime/proto:text2image_session_config_py_pb2",
        "//runtime/proto:text2speech_metadata_py_pb2",
        "//runtime/proto:text2speech_model_type_py_pb2",
        "//runtime/proto:text2speech_session_config_py_pb2",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@com_google_protobuf//:protobuf_python",
    ],
)
