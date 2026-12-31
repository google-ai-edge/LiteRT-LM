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

# [Google-internal load of `cc_test`]

licenses(["notice"])

package(
    default_visibility = ["//visibility:public"],
)

exports_files([
    "chat_template.jinja",
    "LlmMetadataProto.pbtext",
])

# Match the host platforms supported by chat_template_test.bzl. These tests
# read pbtext using TextFormat, which requires the full protobuf runtime.
_MODEL_TEST_TAGS = [
    "noandroid",
    "noios",
    "nomacos",
    "nowindows",
]

# The chat_template_test macro can only use the standard schema or skip
# validation. Run the same test runner with the two extra context keys declared.
_MODEL_DIR = package_name() + "/"

cc_test(
    name = "chat_template_test",
    size = "small",
    args = [
        "--chat_template=" + _MODEL_DIR + "chat_template.jinja",
        "--input_schema=" + _MODEL_DIR + "testdata/chat_template_input_schema.json",
        "--input_dir=" + _MODEL_DIR + "testdata/input",
        "--golden_dir=" + _MODEL_DIR + "testdata/golden",
        "--pbtext_files=" + _MODEL_DIR + "LlmMetadataProto.pbtext",
    ],
    data = [
        "LlmMetadataProto.pbtext",
        "chat_template.jinja",
        "testdata/chat_template_input_schema.json",
        "//models:chat_template_input_schema.json",
    ] + glob([
        "testdata/golden/*.txt",
        "testdata/input/*.json",
    ]),
    tags = _MODEL_TEST_TAGS,
    deps = ["//models:chat_template_test_runner_lib"],
)

cc_test(
    name = "tekken_tokenizer_test",
    size = "small",
    srcs = ["tekken_tokenizer_test.cc"],
    data = [
        "LlmMetadataProto.pbtext",
        "testdata/tekken_v15_tokenizer.json",
    ],
    tags = _MODEL_TEST_TAGS,
    deps = [
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@nlohmann_json//:json",
        "//runtime/components:prompt_template",
        "//runtime/proto:llm_metadata_cc_proto",
        "//support/tokenizer:huggingface_tokenizer",
        "//support/util:test_utils",
        "@com_google_protobuf//:protobuf",
    ],
)
