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

# [Google-internal load of `cc_library`]
# [Google-internal load of `cc_test`]
load(
    "@org_tensorflow//tensorflow/core/platform:build_config.bzl",
    "tf_proto_library",
)

package(default_visibility = ["//visibility:public"])

licenses(["notice"])

tf_proto_library(
    name = "flux3_image_klein",
    srcs = ["flux3_image_klein.proto"],
)

alias(
    name = "flux3_image_klein_proto",
    actual = ":flux3_image_klein",
)

alias(
    name = "flux3_image_klein_cc_proto",
    actual = ":flux3_image_klein_cc",
)

cc_library(
    name = "flux3_model_config",
    srcs = ["flux3_model_config.cc"],
    hdrs = ["flux3_model_config.h"],
    deps = [
        ":flux3_image_klein_cc_proto",
        "@com_google_protobuf//:any_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc/options:litert_gpu_options",
        "//runtime/executor:executor_settings_base",
        "//runtime/proto:image_gen_model_type_cc_proto",
        "//runtime/proto:text2image_metadata_cc_proto",
    ],
)

cc_test(
    name = "flux3_model_config_test",
    srcs = ["flux3_model_config_test.cc"],
    deps = [
        ":flux3_image_klein_cc_proto",
        ":flux3_model_config",
        "@com_google_protobuf//:any_cc_proto",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "//runtime/proto:image_gen_model_type_cc_proto",
        "//runtime/proto:text2image_metadata_cc_proto",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "flux3_math",
    srcs = ["flux3_math.cc"],
    hdrs = ["flux3_math.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "flux3_math_test",
    srcs = ["flux3_math_test.cc"],
    deps = [
        ":flux3_math",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "flux3_text_encoder_stage",
    srcs = ["flux3_text_encoder_stage.cc"],
    hdrs = ["flux3_text_encoder_stage.h"],
    deps = [
        ":flux3_math",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_tensor_buffer_types",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/vendors/nvidia:cache_layout",
        "//omni/base:io_types",
        "//omni/base:litert_runner",
        "//omni/base:nvidia_cuda_copy",
        "//omni/base:nvidia_npu",
        "//omni/base:stage",
        "//omni/text2image:prompt_source",
        "//omni/text2image:stage_dump",
        "//omni/text2image:text_encoder_stage",
        "//omni/text2image/flux2:flux2_math",
        "//omni/utils:tensor_utils",
        "//support/tokenizer",
    ],
)

cc_test(
    name = "flux3_text_encoder_stage_test",
    srcs = ["flux3_text_encoder_stage_test.cc"],
    deps = [
        ":flux3_denoiser_stage",
        ":flux3_math",
        ":flux3_text_encoder_stage",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_tensor_buffer_types",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "//omni/base:io_types",
        "//omni/base:litert_runner",
        "//omni/base:mock_litert_runner",
        "//omni/base:nvidia_cuda_copy",
        "//omni/text2image:prompt_source",
        "//omni/text2image:text_encoder_stage",
        "//omni/text2image/flux2:flux2_math",
        "//omni/utils:npy_reader",
        "//support/tokenizer",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "flux3_denoiser_stage",
    srcs = ["flux3_denoiser_stage.cc"],
    hdrs = ["flux3_denoiser_stage.h"],
    deps = [
        ":flux3_math",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_tensor_buffer_types",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/vendors/nvidia:cache_layout",
        "//omni/base:io_types",
        "//omni/base:litert_runner",
        "//omni/base:nvidia_cuda_copy",
        "//omni/base:nvidia_npu",
        "//omni/base:stage",
        "//omni/text2image:io_types",
        "//omni/text2image:stage_dump",
        "//omni/text2image:text2image_math",
        "//omni/text2image:text_encoder_stage",
        "//omni/text2image/flux2:flux2_math",
        "//omni/utils:tensor_utils",
    ],
)

cc_test(
    name = "flux3_denoiser_stage_test",
    srcs = ["flux3_denoiser_stage_test.cc"],
    deps = [
        ":flux3_denoiser_stage",
        ":flux3_math",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_tensor_buffer_types",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "//omni/base:io_types",
        "//omni/base:mock_litert_runner",
        "//omni/base:nvidia_cuda_copy",
        "//omni/base:stage",
        "//omni/text2image:io_types",
        "//omni/text2image:text_encoder_stage",
        "//omni/utils:npy_reader",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "flux3_factory",
    srcs = ["flux3_factory.cc"],
    hdrs = ["flux3_factory.h"],
    deps = [
        ":flux3_denoiser_stage",
        ":flux3_model_config",
        ":flux3_text_encoder_stage",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_compiled_model",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc/options:litert_gpu_options",
        "//omni:omni_session",
        "//omni/base:io_types",
        "//omni/base:litert_runner",
        "//omni/base:model_resources",
        "//omni/base:model_utils",
        "//omni/base:nvidia_cuda_copy",
        "//omni/base:nvidia_npu",
        "//omni/base:stage",
        "//omni/text2image:io_types",
        "//omni/text2image:prompt_source",
        "//omni/text2image:t2i_compile_utils",
        "//omni/text2image:text2image_session",
        "//omni/text2image:vae_decoder_stage",
        "//omni/text2image/flux2:flux2_math",
        "//runtime/components:model_resources",
        "//runtime/executor:executor_settings_base",
        "//runtime/proto:embedding_metadata_cc_proto",
        "//runtime/proto:text2image_metadata_cc_proto",
        "//runtime/proto:text2image_session_config_cc_proto",
        "//support/tokenizer",
    ],
)

cc_test(
    name = "flux3_factory_test",
    srcs = ["flux3_factory_test.cc"],
    deps = [
        ":flux3_factory",
        ":flux3_image_klein_cc_proto",
        ":flux3_model_config",
        "@com_google_protobuf//:any_cc_proto",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:log_entry",
        "@com_google_absl//absl/log:log_sink",
        "@com_google_absl//absl/log:log_sink_registry",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@litert//litert/cc:litert_environment",
        "//omni:omni_engine",
        "//omni:omni_registry",
        "//omni:omni_session",
        "//omni/base:io_types",
        "//omni/base:model_resources",
        "//omni/base:model_utils",
        "//omni/base:nvidia_npu",
        "//omni/testing:test_bundle_utils",
        "//omni/text2image:flux3_klein",  # build_cleaner: keep
        "//omni/text2image:t2i_compile_utils",
        "//runtime/components:model_resources",
        "//runtime/executor:executor_settings_base",
        "//runtime/proto:image_gen_model_type_cc_proto",
        "//runtime/proto:text2image_metadata_cc_proto",
        "//runtime/proto:text2image_session_config_cc_proto",
        "//runtime/util:nvidia_cache_env",
        "//schema/core:litertlm_header_schema",
        "//support/util:test_utils",
    ],
)
