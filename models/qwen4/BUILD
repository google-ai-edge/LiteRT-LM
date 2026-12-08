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

load("//models:chat_template_test.bzl", "chat_template_test")

licenses(["notice"])

package(
    default_visibility = ["//visibility:public"],
)

exports_files([
    "chat_template.jinja",
    "LlmMetadataProto.pbtext",
])

# Reference specification:
# https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/tokenizer-compat/chat_template.jinja
chat_template_test(
    name = "chat_template_test",
    chat_template = "chat_template.jinja",
    pbtext_files = ["LlmMetadataProto.pbtext"],
    # Uses internal extra_context variables (add_vision_id, preserve_thinking, reasoning_effort).
    use_non_standard_inputs_and_api_might_not_work = True,
)
