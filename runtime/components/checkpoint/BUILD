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

# Reading and writing of session checkpoint files.

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//:__subpackages__",
    ],
)

licenses(["notice"])

cc_library(
    name = "checkpoint_file",
    srcs = ["checkpoint_file.cc"],
    hdrs = ["checkpoint_file.h"],
    deps = [
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/crc:crc32c",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_element_type",
        "//runtime/executor:state_record",
        "//runtime/proto:checkpoint_manifest_cc_proto",
        "//runtime/util:memory_mapped_file",
        "//runtime/util:scoped_file",
        "//schema/core:litertlm_header",
        "//schema/core:litertlm_header_schema",
        "//schema/core:litertlm_read",
        "//schema/core:litertlm_writer",
    ],
)

cc_test(
    name = "checkpoint_file_test",
    srcs = ["checkpoint_file_test.cc"],
    deps = [
        ":checkpoint_file",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/crc:crc32c",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers",
        "@litert//litert/cc:litert_element_type",
        "//runtime/executor:state_record",
        "//runtime/proto:checkpoint_manifest_cc_proto",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
        "//schema/core:litertlm_header",
        "//schema/core:litertlm_header_schema",
        "//schema/core:litertlm_writer",
    ],
)

cc_library(
    name = "model_identity",
    srcs = ["model_identity.cc"],
    hdrs = ["model_identity.h"],
    deps = [
        "@com_google_absl//absl/crc:crc32c",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "//runtime/proto:checkpoint_manifest_cc_proto",
        "//runtime/util:memory_mapped_file",
        "//runtime/util:scoped_file",
    ],
)

cc_test(
    name = "model_identity_test",
    srcs = ["model_identity_test.cc"],
    deps = [
        ":model_identity",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/crc:crc32c",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "//runtime/proto:checkpoint_manifest_cc_proto",
        "//runtime/util:scoped_file",
        "//runtime/util:test_utils",
    ],
)
