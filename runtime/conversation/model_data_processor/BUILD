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
load(
    "//runtime/conversation/model_data_processor:gemma_data_processor.bzl",
    "gemma_data_processor_libraries",
)

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//visibility:public",
    ],
)

# LLGuidance is the default (--//build_config:enable_llguidance=true).
# Pass --//build_config:enable_fst_constraints=true
# to opt in to the legacy FST constraint provider instead.
alias(
    name = "litert_lm_fst_constraints_disabled",
    actual = "//build_config:disable_fst_constraints",
)

cc_library(
    name = "config_registry",
    hdrs = [
        "config_registry.h",
    ],
    deps = [
        ":fastvlm_data_processor_config",
        ":function_gemma_data_processor_config",
        ":gemma3_data_processor_config",
        ":gemma4_data_processor_config",
        ":generic_data_processor_config",
        ":lfm2_data_processor_config",
        ":minicpm5_data_processor_config",
        ":minicpmv_data_processor_config",
        ":qwen3_data_processor_config",
        ":qwen4_data_processor_config",
    ],
)

cc_library(
    name = "data_utils",
    srcs = ["data_utils.cc"],
    hdrs = ["data_utils.h"],
    deps = [
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@nlohmann_json//:json",
        "//runtime/components/tool_use:parser_utils_hdrs",
        "//runtime/conversation:io_types",
        "//runtime/util:litert_status_util",
        "//runtime/util:memory_mapped_file",
    ],
)

cc_test(
    name = "data_utils_test",
    srcs = ["data_utils_test.cc"],
    deps = [
        ":data_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@nlohmann_json//:json",
        "//runtime/components/tool_use:parser_utils",
        "//runtime/conversation:io_types",
        "//runtime/util:memory_mapped_file",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "processor_test_utils",
    testonly = True,
    srcs = ["test_utils.cc"],
    hdrs = ["test_utils.h"],
    deps = [
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//runtime/util:convert_tensor_buffer",
    ],
)

cc_library(
    name = "multimodal_processor_helper",
    srcs = ["multimodal_processor_helper.cc"],
    hdrs = ["multimodal_processor_helper.h"],
    deps = [
        ":data_utils",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@nlohmann_json//:json",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/engine:io_types",
        "//runtime/util:litert_status_util",
        "//runtime/util:memory_mapped_file",
        "//support/preprocessor:audio_preprocessor",
        "//support/preprocessor:image_preprocessor",
        "//support/preprocessor:image_preprocessor_utils",
        "@com_googlesource_code_re2//:re2",
    ],
)

cc_test(
    name = "multimodal_processor_helper_test",
    srcs = ["multimodal_processor_helper_test.cc"],
    data = [
        "//support/preprocessor/testdata",
    ],
    deps = [
        ":multimodal_processor_helper",
        ":processor_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@nlohmann_json//:json",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components/tool_use:parser_utils_lite",
        "//runtime/engine:io_types",
        "//runtime/util:test_utils",
        "//support/preprocessor:audio_preprocessor",
        "//support/preprocessor:audio_preprocessor_miniaudio",
        "//support/preprocessor:image_preprocessor",
        "//support/preprocessor:image_preprocessor_impl",
    ],
)

cc_library(
    name = "gemma3_data_processor_config",
    hdrs = [
        "gemma3_data_processor_config.h",
    ],
)

cc_library(
    name = "function_gemma_data_processor_config",
    hdrs = ["function_gemma_data_processor_config.h"],
)

cc_library(
    name = "generic_data_processor_config",
    hdrs = [
        "generic_data_processor_config.h",
    ],
    deps = [
        ":multimodal_processor_helper",
        "//runtime/proto:llm_metadata_cc_proto",
        "//support/preprocessor:audio_preprocessor",
        "//support/preprocessor:image_preprocessor",
    ],
)

cc_library(
    name = "qwen3_data_processor_config",
    hdrs = [
        "qwen3_data_processor_config.h",
    ],
)

cc_library(
    name = "fastvlm_data_processor_config",
    hdrs = [
        "fastvlm_data_processor_config.h",
    ],
)

cc_library(
    name = "lfm2_data_processor_config",
    hdrs = [
        "lfm2_data_processor_config.h",
    ],
)

cc_library(
    name = "model_data_processor",
    hdrs = ["model_data_processor.h"],
    deps = [
        ":config_registry",
        ":data_utils",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@nlohmann_json//:json",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/constrained_decoding:tool_choice",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//support/preprocessor:audio_preprocessor",
        "//support/preprocessor:audio_preprocessor_miniaudio",
        "//support/preprocessor:image_preprocessor",
        "//support/preprocessor:stb_image_preprocessor",
        "//support/tokenizer",
        "//support/tokenizer:sentencepiece_tokenizer",
    ],
)

cc_library(
    name = "model_data_processor_factory_common",
    srcs = ["model_data_processor_factory_common.cc"],
    hdrs = ["model_data_processor_factory_common.h"],
    deps = [
        ":config_registry",
        ":gemma3_data_processor_config",
        ":gemma4_data_processor_config",
        ":generic_data_processor_config",
        ":generic_data_processor_hdrs",
        ":qwen4_data_processor_config",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert//litert/cc:litert_layout",
        "//runtime/conversation:io_types",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:llm_model_type_cc_proto",
        "//runtime/proto:token_cc_proto",
        "//support/preprocessor:audio_preprocessor",
        "//support/preprocessor:image_preprocessor",
    ],
)

MODEL_DATA_PROCESSOR_FACTORY_COMMON_DEPS = [
    ":config_registry",
    ":fastvlm_data_processor_config",
    ":function_gemma_data_processor_config",
    ":gemma3_data_processor_config",
    ":gemma4_data_processor_config",
    ":generic_data_processor",
    ":generic_data_processor_config",
    ":lfm2_data_processor_config",
    ":minicpm5_data_processor_config",
    ":minicpmv_data_processor_config",
    ":model_data_processor",
    ":model_data_processor_factory_common",
    ":qwen3_data_processor_config",
    ":qwen4_data_processor_config",
    "@com_google_absl//absl/base",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:status_macros",
    "@com_google_absl//absl/status:statusor",
    "//runtime/conversation:io_types",
    "//runtime/proto:llm_metadata_cc_proto",
    "//runtime/proto:llm_model_type_cc_proto",
    "//support/tokenizer",
]

cc_library(
    name = "model_data_processor_factory",
    srcs = ["model_data_processor_factory.cc"],
    hdrs = ["model_data_processor_factory.h"],
    deps = MODEL_DATA_PROCESSOR_FACTORY_COMMON_DEPS + select({
        "//build_config:enable_gemma_processors_setting": [
            ":function_gemma_data_processor",
            ":gemma3_data_processor",
            ":gemma4_data_processor",
        ],
        "//conditions:default": [],
    }) + select({
        "//build_config:enable_qwen_processor_setting": [
            ":qwen3_data_processor",
            ":qwen4_data_processor",
        ],
        "//conditions:default": [],
    }) + select({
        "//build_config:enable_fastvlm_processor_setting": [
            ":fastvlm_data_processor",
        ],
        "//conditions:default": [],
    }) + select({
        "//build_config:enable_lfm2_processor_setting": [
            ":lfm2_data_processor",
        ],
        "//conditions:default": [],
    }) + select({
        "//build_config:enable_minicpm_processor_setting": [
            ":minicpm5_data_processor",
            ":minicpmv_data_processor",
        ],
        "//conditions:default": [],
    }),
)

# Lightweight factory that links only Gemma3DataProcessor (lite),
# Gemma4DataProcessor (lite), TinyGemmaDataProcessor, and GenericDataProcessor,
# excluding non-Gemma model processors, FST constrained decoding, and ANTLR
# Rust tool-use parsers.
cc_library(
    name = "model_data_processor_factory_lite",
    srcs = ["model_data_processor_factory_lite.cc"],
    hdrs = ["model_data_processor_factory.h"],
    deps = [
        ":config_registry",
        ":gemma3_data_processor_config",
        ":gemma3_data_processor_lite",
        ":gemma4_data_processor_config",
        ":gemma4_data_processor_lite",
        ":generic_data_processor_config",
        ":generic_data_processor_lite",
        ":model_data_processor",
        ":model_data_processor_factory_common",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "//runtime/conversation:io_types",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:llm_model_type_cc_proto",
    ],
)

cc_test(
    name = "model_data_processor_factory_test",
    srcs = ["model_data_processor_factory_test.cc"],
    data = ["//runtime/components/testdata"],
    deps = [
        ":config_registry",
        ":fastvlm_data_processor_config",
        ":function_gemma_data_processor_config",
        ":gemma3_data_processor_config",
        ":gemma4_data_processor_config",
        ":generic_data_processor_config",
        ":lfm2_data_processor_config",
        ":model_data_processor",
        ":model_data_processor_factory",
        ":model_data_processor_factory_common",
        ":qwen3_data_processor_config",
        ":qwen4_data_processor_config",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@nlohmann_json//:json",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/proto:llm_model_type_cc_proto",
        "//runtime/util:test_utils",
    ],
)

GENERIC_DATA_PROCESSOR_COMMON_DEPS = [
    ":data_utils",
    ":generic_data_processor_config",
    ":model_data_processor",
    ":multimodal_processor_helper",
    "@com_google_absl//absl/memory",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:status_macros",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/strings",
    "@com_google_absl//absl/strings:string_view",
    "@nlohmann_json//:json",
    "//runtime/components/constrained_decoding:constraint",
    "//runtime/components/constrained_decoding:constraint_provider",
    "//runtime/components/constrained_decoding:tool_choice",
    "//runtime/components/tool_use:parser_utils_hdrs",
    "//runtime/conversation:io_types",
    "//runtime/engine:io_types",
    "//runtime/proto:llm_metadata_cc_proto",
    "//support/preprocessor:audio_preprocessor",
    "//support/preprocessor:image_preprocessor",
    "//support/tokenizer",
    "//support/util:io_types",
    "@com_googlesource_code_re2//:re2",
]

cc_library(
    name = "generic_data_processor_hdrs",
    hdrs = ["generic_data_processor.h"],
    deps = GENERIC_DATA_PROCESSOR_COMMON_DEPS,
)

cc_library(
    name = "generic_data_processor",
    srcs = ["generic_data_processor.cc"],
    hdrs = ["generic_data_processor.h"],
    deps = GENERIC_DATA_PROCESSOR_COMMON_DEPS + [
        "//runtime/components/constrained_decoding:llg_constraint_config",
        "//runtime/components/constrained_decoding:llg_constraint_provider_or_noop",
        "//runtime/components/constrained_decoding:llguidance_schema_utils",
    ],
)

cc_library(
    name = "generic_data_processor_lite",
    srcs = ["generic_data_processor.cc"],
    hdrs = ["generic_data_processor.h"],
    defines = ["LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED"],
    deps = GENERIC_DATA_PROCESSOR_COMMON_DEPS,
)

cc_test(
    name = "generic_data_processor_test",
    srcs = ["generic_data_processor_test.cc"],
    data = [
        "//runtime/components/testdata",
        "//support/preprocessor/testdata",
    ],
    deps = [
        ":generic_data_processor",
        ":generic_data_processor_config",
        ":multimodal_processor_helper",
        ":processor_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@nlohmann_json//:json",
        "@litert//litert/cc:litert_layout",
        "//runtime/components:prompt_template",
        "//runtime/components/constrained_decoding:bitmap",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/constrained_decoding:tool_choice",
        "//runtime/components/preprocessor:audio_preprocessor",
        "//runtime/components/preprocessor:audio_preprocessor_miniaudio",
        "//runtime/components/preprocessor:image_preprocessor",
        "//runtime/components/tool_use:parser_utils",  # buildcleaner: keep
        "//runtime/conversation:io_types",
        "//runtime/conversation:prompt_utils",
        "//runtime/engine:io_types",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:test_utils",
        "//support/tokenizer",
    ],
)

cc_library(
    name = "fastvlm_data_processor",
    srcs = ["fastvlm_data_processor.cc"],
    hdrs = ["fastvlm_data_processor.h"],
    defines = ["ENABLE_FASTVLM_DATA_PROCESSOR"],
    deps = [
        ":fastvlm_data_processor_config",
        ":model_data_processor",
        ":multimodal_processor_helper",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@nlohmann_json//:json",
        "@litert//litert/cc:litert_layout",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//support/preprocessor:image_preprocessor",
        "//support/preprocessor:stb_image_preprocessor",
    ],
)

cc_library(
    name = "qwen3_data_processor",
    srcs = ["qwen3_data_processor.cc"],
    hdrs = ["qwen3_data_processor.h"],
    defines = ["ENABLE_QWEN3_DATA_PROCESSOR"],
    deps = [
        ":data_utils",
        ":model_data_processor",
        ":qwen3_data_processor_config",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@nlohmann_json//:json",
        "//runtime/components/tool_use:parser_utils",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
    ],
)

cc_library(
    name = "minicpm5_data_processor_config",
    hdrs = ["minicpm5_data_processor_config.h"],
)

cc_library(
    name = "minicpm5_data_processor",
    srcs = ["minicpm5_data_processor.cc"],
    hdrs = ["minicpm5_data_processor.h"],
    defines = ["ENABLE_MINICPM5_DATA_PROCESSOR"],
    deps = [
        ":minicpm5_data_processor_config",
        ":model_data_processor",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@nlohmann_json//:json",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "@com_googlesource_code_re2//:re2",
    ],
)

cc_test(
    name = "minicpm5_data_processor_test",
    srcs = ["minicpm5_data_processor_test.cc"],
    data = [
        "//models/minicpm5:chat_template.jinja",
    ],
    deps = [
        ":minicpm5_data_processor",
        ":minicpm5_data_processor_config",
        ":processor_test_utils",
        "@com_google_googletest//:gtest_main",
        "@nlohmann_json//:json",
        "//runtime/components:prompt_template",
        "//runtime/components/tool_use:parser_utils_lite",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "minicpmv_data_processor_config",
    hdrs = ["minicpmv_data_processor_config.h"],
)

cc_library(
    name = "minicpmv_data_processor",
    srcs = ["minicpmv_data_processor.cc"],
    hdrs = ["minicpmv_data_processor.h"],
    defines = ["ENABLE_MINICPMV_DATA_PROCESSOR"],
    deps = [
        ":data_utils",
        ":minicpmv_data_processor_config",
        ":model_data_processor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@nlohmann_json//:json",
        "@litert//litert/cc:litert_layout",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components/preprocessor:image_preprocessor",
        "//runtime/components/preprocessor:minicpmv_image_preprocess",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:litert_status_util",
        "//runtime/util:memory_mapped_file",
    ],
)

cc_test(
    name = "minicpmv_data_processor_test",
    srcs = ["minicpmv_data_processor_test.cc"],
    deps = [
        ":minicpmv_data_processor",
        ":minicpmv_data_processor_config",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/strings",
        "@nlohmann_json//:json",
        "//runtime/components/preprocessor:minicpmv_image_preprocess",
        "//runtime/components/tool_use:parser_utils_lite",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//runtime/util:test_utils",
    ],
)

cc_test(
    name = "qwen3_data_processor_test",
    srcs = ["qwen3_data_processor_test.cc"],
    deps = [
        ":qwen3_data_processor",
        ":qwen3_data_processor_config",
        "@com_google_googletest//:gtest_main",
        "@nlohmann_json//:json",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "lfm2_data_processor",
    srcs = ["lfm2_data_processor.cc"],
    hdrs = ["lfm2_data_processor.h"],
    defines = ["ENABLE_LFM2_DATA_PROCESSOR"],
    deps = [
        ":data_utils",
        ":lfm2_data_processor_config",
        ":model_data_processor",
        ":multimodal_processor_helper",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@nlohmann_json//:json",
        "@litert//litert/cc:litert_layout",
        "//runtime/components/tool_use:parser_utils",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//support/preprocessor:image_preprocessor",
        "//support/preprocessor:stb_image_preprocessor",
    ],
)

cc_test(
    name = "lfm2_data_processor_test",
    srcs = ["lfm2_data_processor_test.cc"],
    deps = [
        ":lfm2_data_processor",
        ":lfm2_data_processor_config",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@nlohmann_json//:json",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//runtime/util:test_utils",
    ],
)

GEMMA3_DATA_PROCESSOR_COMMON_DEPS = [
    ":data_utils",
    ":gemma3_data_processor_config",
    ":generic_data_processor_config",
    ":model_data_processor",
    ":multimodal_processor_helper",
    "@com_google_absl//absl/log:absl_log",
    "@com_google_absl//absl/memory",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:status_macros",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/strings",
    "@com_google_absl//absl/strings:string_view",
    "@nlohmann_json//:json",
    "@litert//litert/cc:litert_layout",
    "//runtime/components/constrained_decoding:constraint",
    "//runtime/components/constrained_decoding:constraint_provider",
    "//runtime/components/constrained_decoding:tool_choice",
    "//runtime/components/tool_use:python_tool_format_utils",
    "//runtime/conversation:io_types",
    "//runtime/engine:io_types",
    "//runtime/util:litert_status_util",
    "//runtime/util:memory_mapped_file",
    "//support/preprocessor:audio_preprocessor",
    "//support/preprocessor:audio_preprocessor_miniaudio",
    "//support/preprocessor:image_preprocessor",
    "//support/preprocessor:image_preprocessor_impl",
    "//support/tokenizer",
    "@com_googlesource_code_re2//:re2",
    "@sentencepiece//:sentencepiece_model_cc_proto",
]

gemma_data_processor_libraries(
    name = "gemma3_data_processor",
    srcs = ["gemma3_data_processor.cc"],
    hdrs = ["gemma3_data_processor.h"],
    common_deps = GEMMA3_DATA_PROCESSOR_COMMON_DEPS,
    enable_define = "ENABLE_GEMMA3_DATA_PROCESSOR",
)

cc_test(
    name = "gemma3_data_processor_test",
    srcs = ["gemma3_data_processor_test.cc"],
    data = [
        "//runtime/components/testdata",
        "//support/preprocessor/testdata",
    ],
    deps = [
        ":gemma3_data_processor",
        ":gemma3_data_processor_config",
        ":model_data_processor",
        ":processor_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@nlohmann_json//:json",
        "@litert//litert/cc:litert_layout",
        "//runtime/components:prompt_template",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//runtime/util:test_utils",
        "//support/preprocessor:audio_preprocessor_miniaudio",
        "//support/preprocessor:image_preprocessor",
        "//support/tokenizer",
    ],
)

cc_library(
    name = "function_gemma_data_processor",
    srcs = ["function_gemma_data_processor.cc"],
    hdrs = ["function_gemma_data_processor.h"],
    defines = ["ENABLE_FUNCTION_GEMMA_DATA_PROCESSOR"] + select({
        ":litert_lm_fst_constraints_disabled": [],
        "//conditions:default": ["LITERT_LM_USE_FST_TOOL_CALL_CONSTRAINTS"],
    }),
    deps = [
        ":data_utils",
        ":function_gemma_data_processor_config",
        ":model_data_processor",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@nlohmann_json//:json",
        "//runtime/components/constrained_decoding:constraint",
        "//runtime/components/constrained_decoding:constraint_provider",
        "//runtime/components/constrained_decoding:tool_choice",
        "//runtime/components/tool_use:fc_tool_format_utils",
        "//runtime/components/tool_use:parser_utils",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//runtime/util:litert_status_util",
        "//support/tokenizer",
        "@sentencepiece//:sentencepiece_model_cc_proto",
    ] + select({
        ":litert_lm_fst_constraints_disabled": [
            "//runtime/components/constrained_decoding:llg_constraint_config",
            "//runtime/components/constrained_decoding:llg_constraint_provider_or_noop",
            "//runtime/components/constrained_decoding:llguidance_schema_utils",
        ],
        "//conditions:default": [
            "//runtime/components/constrained_decoding:gemma_model_constraint_provider_lib",
        ],
    }),
)

cc_test(
    name = "function_gemma_data_processor_test",
    srcs = ["function_gemma_data_processor_test.cc"],
    data = [
        "//runtime/components/testdata",
    ],
    shard_count = 32,
    deps = [
        ":function_gemma_data_processor",
        ":function_gemma_data_processor_config",
        ":model_data_processor",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@nlohmann_json//:json",
        "//runtime/components:prompt_template",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//runtime/util:test_utils",
        "//support/tokenizer",
    ],
)

cc_library(
    name = "qwen4_data_processor_config",
    hdrs = ["qwen4_data_processor_config.h"],
    deps = [
        "//runtime/proto:llm_metadata_cc_proto",
    ],
)

cc_library(
    name = "qwen4_data_processor",
    srcs = ["qwen4_data_processor.cc"],
    hdrs = ["qwen4_data_processor.h"],
    defines = ["ENABLE_QWEN4_DATA_PROCESSOR"],
    deps = [
        ":data_utils",
        ":generic_data_processor",
        ":model_data_processor",
        ":multimodal_processor_helper",
        ":qwen4_data_processor_config",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@nlohmann_json//:json",
        "//runtime/components/tool_use:parser_utils",
        "//runtime/conversation:io_types",
        "//runtime/engine:io_types",
        "//runtime/proto:llm_metadata_cc_proto",
        "//support/preprocessor:image_preprocessor",
        "@com_googlesource_code_re2//:re2",
    ],
)

cc_test(
    name = "qwen4_data_processor_test",
    srcs = ["qwen4_data_processor_test.cc"],
    data = [
        "//models/qwen4:chat_template.jinja",
        "//runtime/components/testdata",
        "//support/preprocessor/testdata",
    ],
    deps = [
        ":processor_test_utils",
        ":qwen4_data_processor",
        ":qwen4_data_processor_config",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@nlohmann_json//:json",
        "//runtime/components:prompt_template",
        "//runtime/components/preprocessor:image_preprocessor",
        "//runtime/components/tool_use:parser_utils_lite",  # buildcleaner: keep
        "//runtime/conversation:io_types",
        "//runtime/conversation:prompt_utils",
        "//runtime/engine:io_types",
        "//runtime/proto:llm_metadata_cc_proto",
        "//runtime/util:convert_tensor_buffer",
        "//runtime/util:test_utils",
    ],
)

cc_library(
    name = "gemma4_data_processor_config",
    hdrs = ["gemma4_data_processor_config.h"],
)

GEMMA4_DATA_PROCESSOR_COMMON_DEPS = [
    ":data_utils",
    ":gemma4_data_processor_config",
    ":model_data_processor",
    ":multimodal_processor_helper",
    "@com_google_absl//absl/log:absl_log",
    "@com_google_absl//absl/memory",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:status_macros",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/strings",
    "@com_google_absl//absl/strings:string_view",
    "@nlohmann_json//:json",
    "//runtime/components/constrained_decoding:constraint",
    "//runtime/components/constrained_decoding:constraint_provider",
    "//runtime/components/constrained_decoding:tool_choice",
    "//runtime/conversation:io_types",
    "//runtime/engine:io_types",
    "//runtime/util:litert_status_util",
    "//runtime/util:memory_mapped_file",
    "//support/preprocessor:audio_preprocessor",
    "//support/preprocessor:audio_preprocessor_miniaudio",
    "//support/preprocessor:image_preprocessor",
    "//support/preprocessor:stb_image_preprocessor",
    "//support/tokenizer",
    "@com_googlesource_code_re2//:re2",
    "@sentencepiece//:sentencepiece_model_cc_proto",
]

gemma_data_processor_libraries(
    name = "gemma4_data_processor",
    srcs = ["gemma4_data_processor.cc"],
    hdrs = ["gemma4_data_processor.h"],
    common_deps = GEMMA4_DATA_PROCESSOR_COMMON_DEPS,
    enable_define = "ENABLE_GEMMA4_DATA_PROCESSOR",
)

# Convenience bundle of lightweight Gemma data processors (Gemma3, Gemma4, and
# TinyGemma) with FST constrained decoding and ANTLR Rust tool-use parsers
# excluded.
cc_library(
    name = "gemma_data_processors_lite",
    deps = [
        ":gemma3_data_processor_lite",
        ":gemma4_data_processor_lite",
    ],
)
