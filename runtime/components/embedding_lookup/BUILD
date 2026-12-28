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

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//:__subpackages__",
    ],
)

licenses(["notice"])

cc_library(
    name = "embedding_lookup",
    hdrs = ["embedding_lookup.h"],
    visibility = [
        "//:__subpackages__",
    ],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_tensor_buffer",
    ],
)

cc_library(
    name = "embedding_lookup_text",
    srcs = ["embedding_lookup_text.cc"],
    hdrs = ["embedding_lookup_text.h"],
    deps = [
        ":embedding_lookup",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
        "@litert//litert/c:litert_common",
        "@litert//litert/c:litert_model",
        "@litert//litert/c:litert_model_types",
        "@litert//litert/c:litert_op_code",
        "@litert//litert/c:litert_op_options",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_model_types",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc/internal:scoped_file",
        "@litert//litert/cc/options:litert_google_tensor_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "@litert//litert/cc/options:litert_intel_openvino_options",
        "@litert//litert/cc/options:litert_mediatek_options",
        "@litert//litert/cc/options:litert_qualcomm_options",
        "@litert//litert/cc/options:litert_samsung_options",
        "//runtime/util:litert_status_util",
        "//runtime/util:memory_mapped_file",
        "@litert//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "embedding_lookup_multi_modal",
    srcs = ["embedding_lookup_multi_modal.cc"],
    hdrs = ["embedding_lookup_multi_modal.h"],
    deps = [
        ":embedding_lookup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
        "@litert//tflite:framework_stable",
        "@litert//tflite/c:c_api_types",
        "@litert//tflite/c:common",
        "@litert//tflite/core:framework",
        "@litert//tflite/kernels:builtin_ops",
    ],
)

cc_library(
    name = "embedding_lookup_end_of_multi_modal",
    srcs = ["embedding_lookup_end_of_multi_modal.cc"],
    hdrs = ["embedding_lookup_end_of_multi_modal.h"],
    visibility = [
        "//:__subpackages__",
    ],
    deps = [
        ":embedding_lookup",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_common",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc/internal:scoped_file",
        "@litert//litert/cc/options:litert_qualcomm_options",
        "//runtime/util:litert_status_util",
        "@litert//tflite:framework_stable",
        "@litert//tflite/c:c_api_types",
    ],
)

cc_library(
    name = "embedding_lookup_manager",
    srcs = ["embedding_lookup_manager.cc"],
    hdrs = ["embedding_lookup_manager.h"],
    deps = [
        ":embedding_lookup_end_of_multi_modal",
        ":embedding_lookup_multi_modal",
        ":embedding_lookup_text",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_model",
        "@litert//litert/cc:litert_options",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/executor:llm_executor_io_types",
        "//runtime/util:litert_status_util",
        "//runtime/util:scoped_file",
        "@litert//tflite:framework_stable",
        "@litert//tflite/c:c_api_types",
        "@litert//tflite/c:common",
        "@litert//tflite/core:framework",
        "@litert//tflite/kernels:builtin_ops",
    ],
)
