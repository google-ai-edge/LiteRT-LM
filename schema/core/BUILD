# Copyright 2025 The ODML Authors.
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

# [Google-internal load of `cc_library`]
# [Google-internal load of `cc_test`]
load("@flatbuffers//:build_defs.bzl", "flatbuffer_cc_library", "flatbuffer_py_library")

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//visibility:public",
    ],
)

licenses(["notice"])

cc_library(
    name = "litertlm_utils",
    srcs = ["litertlm_utils.cc"],
    hdrs = ["litertlm_utils.h"],
    deps = [":litertlm_header_schema"],
)

cc_library(
    name = "litertlm_section_info",
    srcs = ["litertlm_section_info.cc"],
    hdrs = ["litertlm_section_info.h"],
    deps = [
        ":litertlm_header",
        ":litertlm_header_schema",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers",
    ],
)

cc_test(
    name = "litertlm_section_info_test",
    srcs = ["litertlm_section_info_test.cc"],
    data = [
        "//schema:testdata",
    ],
    deps = [
        ":litertlm_header",
        ":litertlm_header_schema",
        ":litertlm_read",
        ":litertlm_section_info",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "litertlm_read",
    srcs = ["litertlm_read.cc"],
    hdrs = ["litertlm_read.h"],
    deps = [
        ":litertlm_header",
        ":litertlm_header_schema",
        ":litertlm_utils",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@flatbuffers",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:litert_status_util",
        "//runtime/util:memory_mapped_file",
        "//runtime/util:scoped_file",
        "@zlib//:zlib",
        "@sentencepiece//:sentencepiece_processor",
        "@litert//tflite:framework",
    ],
)

cc_test(
    name = "litertlm_read_test",
    srcs = ["litertlm_read_test.cc"],
    data = [
        "//schema:testdata",
    ],
    deps = [
        ":litertlm_header",
        ":litertlm_header_schema",
        ":litertlm_read",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:memory_mapped_file",
        "//runtime/util:test_utils",
        "@sentencepiece//:sentencepiece_processor",
        "@litert//tflite:framework",
        "@litert//tflite:framework_stable",
        "@litert//tflite/c:common",
        "@litert//tflite/kernels:builtin_ops",
    ],
)

cc_library(
    name = "litertlm_writer",
    srcs = ["litertlm_writer.cc"],
    hdrs = ["litertlm_writer.h"],
    deps = [
        ":litertlm_header",
        ":litertlm_header_schema",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers",
        "//runtime/util:scoped_file",
        "//runtime/util:scoped_file_io",
    ],
)

cc_test(
    name = "litertlm_writer_test",
    srcs = ["litertlm_writer_test.cc"],
    deps = [
        ":litertlm_header",
        ":litertlm_header_schema",
        ":litertlm_read",
        ":litertlm_writer",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:string_view",
        "@litert//litert/cc:litert_buffer_ref",
        "//runtime/util:litert_lm_loader",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "litertlm_header",
    hdrs = ["litertlm_header.h"],
    deps = [
        ":litertlm_header_schema",
        "@flatbuffers",
    ],
)

cc_library(
    name = "litertlm_section",
    hdrs = ["litertlm_section.h"],
    deps = [
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "//runtime/util:litert_status_util",
        "@zlib//:zlib",
    ],
)

cc_test(
    name = "litertlm_section_test",
    srcs = ["litertlm_section_test.cc"],
    data = [
        "//schema:testdata",
    ],
    deps = [
        ":litertlm_section",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:token_cc_proto",
    ],
)

flatbuffer_cc_library(
    name = "litertlm_header_schema",
    srcs = ["litertlm_header_schema.fbs"],
    flatc_args = [
        "--gen-mutable",
        "--gen-object-api",
    ],
)

cc_test(
    name = "litertlm_header_test",
    srcs = ["litertlm_header_test.cc"],
    deps = [
        ":litertlm_header",
        ":litertlm_header_schema",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/log:absl_log",
        "@flatbuffers",
    ],
)

cc_library(
    name = "litertlm_print",
    srcs = ["litertlm_print.cc"],
    hdrs = ["litertlm_print.h"],
    deps = [
        ":litertlm_header_schema",
        ":litertlm_read",
        ":litertlm_utils",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
    ],
)

cc_test(
    name = "litertlm_print_test",
    srcs = ["litertlm_print_test.cc"],
    data = [
        "//schema:testdata",
    ],
    deps = [
        ":litertlm_print",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
    ],
)

cc_test(
    name = "litertlm_utils_test",
    srcs = ["litertlm_utils_test.cc"],
    deps = [
        ":litertlm_header_schema",
        ":litertlm_utils",
        "@com_google_googletest//:gtest_main",
    ],
)

flatbuffer_py_library(
    name = "litertlm_header_schema_py",
    srcs = ["litertlm_header_schema.fbs"],
)

# For litert_lm_builder PyPI packaging.
exports_files(["litertlm_header_schema.fbs"])
