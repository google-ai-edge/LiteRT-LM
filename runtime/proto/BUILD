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

load(
    "@org_tensorflow//tensorflow/core/platform:build_config.bzl",
    "tf_proto_library",
)

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//visibility:public",
    ],
)

licenses(["notice"])

tf_proto_library(
    name = "checkpoint_manifest",
    srcs = ["checkpoint_manifest.proto"],
    deps = [
        ":llm_metadata",
        ":sampler_params",
        ":token",
    ],
)

alias(
    name = "checkpoint_manifest_proto",
    actual = ":checkpoint_manifest",
)

alias(
    name = "checkpoint_manifest_cc_proto",
    actual = ":checkpoint_manifest_cc",
)

tf_proto_library(
    name = "engine",
    srcs = ["engine.proto"],
)

alias(
    name = "engine_proto",
    actual = ":engine",
)

alias(
    name = "engine_cc_proto",
    actual = ":engine_cc",
)

tf_proto_library(
    name = "sampler_params",
    srcs = ["sampler_params.proto"],
)

alias(
    name = "sampler_params_proto",
    actual = ":sampler_params",
)

alias(
    name = "sampler_params_cc_proto",
    actual = ":sampler_params_cc",
)

alias(
    name = "sampler_params_py_pb2",
    actual = ":sampler_params_py_proto",
)

tf_proto_library(
    name = "llm_metadata",
    srcs = ["llm_metadata.proto"],
    deps = [
        ":llm_model_type_proto",
        ":sampler_params",
        ":token_proto",
    ],
)

alias(
    name = "llm_metadata_proto",
    actual = ":llm_metadata",
)

alias(
    name = "llm_metadata_cc_proto",
    actual = ":llm_metadata_cc",
)

alias(
    name = "llm_metadata_py_pb2",
    actual = ":llm_metadata_py_proto",
)

tf_proto_library(
    name = "token",
    srcs = ["token.proto"],
)

alias(
    name = "token_proto",
    actual = ":token",
)

alias(
    name = "token_cc_proto",
    actual = ":token_cc",
)

alias(
    name = "token_py_pb2",
    actual = ":token_py_proto",
)

tf_proto_library(
    name = "llm_model_type",
    srcs = ["llm_model_type.proto"],
    deps = [":token_proto"],
)

alias(
    name = "llm_model_type_proto",
    actual = ":llm_model_type",
)

alias(
    name = "llm_model_type_cc_proto",
    actual = ":llm_model_type_cc",
)

alias(
    name = "llm_model_type_py_pb2",
    actual = ":llm_model_type_py_proto",
)

tf_proto_library(
    name = "executor_metadata",
    srcs = ["executor_metadata.proto"],
)

alias(
    name = "executor_metadata_proto",
    actual = ":executor_metadata",
)

alias(
    name = "executor_metadata_cc_proto",
    actual = ":executor_metadata_cc",
)

alias(
    name = "executor_metadata_py_pb2",
    actual = ":executor_metadata_py_proto",
)

tf_proto_library(
    name = "litert_lm_metrics",
    srcs = ["litert_lm_metrics.proto"],
    deps = [":engine_proto"],
)

alias(
    name = "litert_lm_metrics_proto",
    actual = ":litert_lm_metrics",
)

alias(
    name = "litert_lm_metrics_cc_proto",
    actual = ":litert_lm_metrics_cc",
)

alias(
    name = "litert_lm_metrics_py_pb2",
    actual = ":litert_lm_metrics_py_proto",
)

tf_proto_library(
    name = "embedding_model_type",
    srcs = ["embedding_model_type.proto"],
    deps = [":token"],
)

alias(
    name = "embedding_model_type_proto",
    actual = ":embedding_model_type",
)

alias(
    name = "embedding_model_type_cc_proto",
    actual = ":embedding_model_type_cc",
)

alias(
    name = "embedding_model_type_py_pb2",
    actual = ":embedding_model_type_py_proto",
)

tf_proto_library(
    name = "embedding_metadata",
    srcs = ["embedding_metadata.proto"],
    deps = [
        ":embedding_model_type",
        ":token",
    ],
)

alias(
    name = "embedding_metadata_proto",
    actual = ":embedding_metadata",
)

alias(
    name = "embedding_metadata_cc_proto",
    actual = ":embedding_metadata_cc",
)

alias(
    name = "embedding_metadata_py_pb2",
    actual = ":embedding_metadata_py_proto",
)

tf_proto_library(
    name = "text2speech_model_type",
    srcs = ["text2speech_model_type.proto"],
    deps = ["@com_google_protobuf//:any_proto"],
)

alias(
    name = "text2speech_model_type_proto",
    actual = ":text2speech_model_type",
)

alias(
    name = "text2speech_model_type_cc_proto",
    actual = ":text2speech_model_type_cc",
)

alias(
    name = "text2speech_model_type_py_pb2",
    actual = ":text2speech_model_type_py_proto",
)

tf_proto_library(
    name = "text2speech_metadata",
    srcs = ["text2speech_metadata.proto"],
    deps = [":text2speech_model_type"],
)

alias(
    name = "text2speech_metadata_proto",
    actual = ":text2speech_metadata",
)

alias(
    name = "text2speech_metadata_cc_proto",
    actual = ":text2speech_metadata_cc",
)

alias(
    name = "text2speech_metadata_py_pb2",
    actual = ":text2speech_metadata_py_proto",
)

tf_proto_library(
    name = "text2speech_session_config",
    srcs = ["text2speech_session_config.proto"],
)

alias(
    name = "text2speech_session_config_proto",
    actual = ":text2speech_session_config",
)

alias(
    name = "text2speech_session_config_cc_proto",
    actual = ":text2speech_session_config_cc",
)

alias(
    name = "text2speech_session_config_py_pb2",
    actual = ":text2speech_session_config_py_proto",
)

tf_proto_library(
    name = "speech2text_model_type",
    srcs = ["speech2text_model_type.proto"],
    deps = ["@com_google_protobuf//:any_proto"],
)

alias(
    name = "speech2text_model_type_proto",
    actual = ":speech2text_model_type",
)

alias(
    name = "speech2text_model_type_cc_proto",
    actual = ":speech2text_model_type_cc",
)

alias(
    name = "speech2text_model_type_py_pb2",
    actual = ":speech2text_model_type_py_proto",
)

tf_proto_library(
    name = "speech2text_metadata",
    srcs = ["speech2text_metadata.proto"],
    deps = [":speech2text_model_type"],
)

alias(
    name = "speech2text_metadata_proto",
    actual = ":speech2text_metadata",
)

alias(
    name = "speech2text_metadata_cc_proto",
    actual = ":speech2text_metadata_cc",
)

alias(
    name = "speech2text_metadata_py_pb2",
    actual = ":speech2text_metadata_py_proto",
)

tf_proto_library(
    name = "speech2text_session_config",
    srcs = ["speech2text_session_config.proto"],
)

alias(
    name = "speech2text_session_config_proto",
    actual = ":speech2text_session_config",
)

alias(
    name = "speech2text_session_config_cc_proto",
    actual = ":speech2text_session_config_cc",
)

alias(
    name = "speech2text_session_config_py_pb2",
    actual = ":speech2text_session_config_py_proto",
)

tf_proto_library(
    name = "image_gen_model_type",
    srcs = ["image_gen_model_type.proto"],
    deps = ["@com_google_protobuf//:any_proto"],
)

alias(
    name = "image_gen_model_type_proto",
    actual = ":image_gen_model_type",
)

alias(
    name = "image_gen_model_type_cc_proto",
    actual = ":image_gen_model_type_cc",
)

alias(
    name = "image_gen_model_type_py_pb2",
    actual = ":image_gen_model_type_py_proto",
)

tf_proto_library(
    name = "text2image_metadata",
    srcs = ["text2image_metadata.proto"],
    deps = [":image_gen_model_type"],
)

alias(
    name = "text2image_metadata_proto",
    actual = ":text2image_metadata",
)

alias(
    name = "text2image_metadata_cc_proto",
    actual = ":text2image_metadata_cc",
)

alias(
    name = "text2image_metadata_py_pb2",
    actual = ":text2image_metadata_py_proto",
)

tf_proto_library(
    name = "text2image_session_config",
    srcs = ["text2image_session_config.proto"],
)

alias(
    name = "text2image_session_config_proto",
    actual = ":text2image_session_config",
)

alias(
    name = "text2image_session_config_cc_proto",
    actual = ":text2image_session_config_cc",
)

alias(
    name = "text2image_session_config_py_pb2",
    actual = ":text2image_session_config_py_proto",
)

tf_proto_library(
    name = "any2any_model_type",
    srcs = ["any2any_model_type.proto"],
    deps = ["@com_google_protobuf//:any_proto"],
)

alias(
    name = "any2any_model_type_proto",
    actual = ":any2any_model_type",
)

alias(
    name = "any2any_model_type_cc_proto",
    actual = ":any2any_model_type_cc",
)

alias(
    name = "any2any_model_type_py_pb2",
    actual = ":any2any_model_type_py_proto",
)

tf_proto_library(
    name = "any2any_metadata",
    srcs = ["any2any_metadata.proto"],
    deps = [":any2any_model_type"],
)

alias(
    name = "any2any_metadata_proto",
    actual = ":any2any_metadata",
)

alias(
    name = "any2any_metadata_cc_proto",
    actual = ":any2any_metadata_cc",
)

alias(
    name = "any2any_metadata_py_pb2",
    actual = ":any2any_metadata_py_proto",
)

tf_proto_library(
    name = "any2any_session_config",
    srcs = ["any2any_session_config.proto"],
)

alias(
    name = "any2any_session_config_proto",
    actual = ":any2any_session_config",
)

alias(
    name = "any2any_session_config_cc_proto",
    actual = ":any2any_session_config_cc",
)

alias(
    name = "any2any_session_config_py_pb2",
    actual = ":any2any_session_config_py_proto",
)

tf_proto_library(
    name = "omni_engine_settings",
    srcs = ["omni_engine_settings.proto"],
)

alias(
    name = "omni_engine_settings_proto",
    actual = ":omni_engine_settings",
)

alias(
    name = "omni_engine_settings_cc_proto",
    actual = ":omni_engine_settings_cc",
)

alias(
    name = "omni_engine_settings_py_pb2",
    actual = ":omni_engine_settings_py_proto",
)

tf_proto_library(
    name = "omni_io",
    srcs = ["omni_io.proto"],
)

alias(
    name = "omni_io_proto",
    actual = ":omni_io",
)

alias(
    name = "omni_io_cc_proto",
    actual = ":omni_io_cc",
)

alias(
    name = "omni_io_py_pb2",
    actual = ":omni_io_py_proto",
)
