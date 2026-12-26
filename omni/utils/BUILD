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

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "audio_resampler",
    srcs = ["audio_resampler.cc"],
    hdrs = ["audio_resampler.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ] + select({
        "@platforms//os:ios": ["@miniaudio//:miniaudio_objc"],
        "@platforms//os:macos": ["@miniaudio//:miniaudio_objc"],
        "//conditions:default": ["@miniaudio"],
    }),
)

cc_test(
    name = "audio_resampler_test",
    srcs = ["audio_resampler_test.cc"],
    deps = [
        ":audio_resampler",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "audio_utils",
    srcs = ["audio_utils.cc"],
    hdrs = ["audio_utils.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "//support/preprocessor:audio_preprocessor",
    ],
)

cc_test(
    name = "audio_utils_test",
    srcs = ["audio_utils_test.cc"],
    deps = [
        ":audio_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "//support/preprocessor:audio_preprocessor",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "whisper_log_mel_extractor",
    srcs = ["whisper_log_mel_extractor.cc"],
    hdrs = ["whisper_log_mel_extractor.h"],
    deps = [
        ":audio_utils",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "//support/preprocessor:audio_preprocessor_miniaudio",
        "//support/util:io_types",
    ],
)

cc_test(
    name = "whisper_log_mel_extractor_test",
    srcs = ["whisper_log_mel_extractor_test.cc"],
    deps = [
        ":whisper_log_mel_extractor",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "diffusion_utils",
    srcs = ["diffusion_utils.cc"],
    hdrs = ["diffusion_utils.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "diffusion_utils_test",
    srcs = ["diffusion_utils_test.cc"],
    deps = [
        ":diffusion_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "unipc_multistep_scheduler",
    srcs = ["unipc_multistep_scheduler.cc"],
    hdrs = ["unipc_multistep_scheduler.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "unipc_multistep_scheduler_test",
    srcs = ["unipc_multistep_scheduler_test.cc"],
    deps = [
        ":unipc_multistep_scheduler",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "image_utils",
    srcs = ["image_utils.cc"],
    hdrs = ["image_utils.h"],
    deps = [
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "//runtime/components/preprocessor:image_preprocessor",
    ],
)

cc_test(
    name = "image_utils_test",
    srcs = ["image_utils_test.cc"],
    deps = [
        ":image_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "//omni/testing:test_bundle_utils",
        "//runtime/components/preprocessor:image_preprocessor",
        "//runtime/components/preprocessor:image_preprocessor_impl",  # build_cleaner: keep
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "npy_reader",
    srcs = ["npy_reader.cc"],
    hdrs = ["npy_reader.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "npy_reader_test",
    srcs = ["npy_reader_test.cc"],
    deps = [
        ":npy_reader",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "tensor_utils",
    srcs = ["tensor_utils.cc"],
    hdrs = ["tensor_utils.h"],
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/c:litert_tensor_buffer_types",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
    ],
)

cc_test(
    name = "tensor_utils_test",
    srcs = ["tensor_utils_test.cc"],
    deps = [
        ":tensor_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "@litert//litert/cc/internal:litert_handle",
        "//support/util:test_utils",
    ],
)

cc_library(
    name = "streaming_word_boundary_emitter",
    srcs = ["streaming_word_boundary_emitter.cc"],
    hdrs = ["streaming_word_boundary_emitter.h"],
    deps = [
        ":text_utils",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "streaming_word_boundary_emitter_test",
    srcs = ["streaming_word_boundary_emitter_test.cc"],
    deps = [
        ":streaming_word_boundary_emitter",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "text_utils",
    srcs = ["text_utils.cc"],
    hdrs = ["text_utils.h"],
    deps = [
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "text_utils_test",
    srcs = ["text_utils_test.cc"],
    deps = [
        ":text_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "token_embedder_utils",
    srcs = ["token_embedder_utils.cc"],
    hdrs = ["token_embedder_utils.h"],
    deps = [
        ":tensor_utils",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "//omni/base:litert_runner",
        "//support/tokenizer",
    ],
)

cc_test(
    name = "token_embedder_utils_test",
    srcs = ["token_embedder_utils_test.cc"],
    deps = [
        ":token_embedder_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_element_type",
        "@litert//litert/cc:litert_environment",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_ranked_tensor_type",
        "@litert//litert/cc:litert_tensor_buffer",
        "@litert//litert/cc:litert_tensor_buffer_types",
        "//omni/base:mock_litert_runner",
        "//support/tokenizer",
        "//support/util:test_utils",
    ],
)
