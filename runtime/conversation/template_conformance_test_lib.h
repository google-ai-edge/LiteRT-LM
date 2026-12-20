// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_TEMPLATE_CONFORMANCE_TEST_LIB_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_TEMPLATE_CONFORMANCE_TEST_LIB_H_

#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "runtime/components/prompt_template.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/model_data_processor.h"

namespace litert::lm {

// Returns the standard tools preface used by VerifyPromptTemplateConformance.
// Callers testing tool round-trips should pass this preface when constructing
// their ModelDataProcessor so `ToMessage()` parses tool calls.
Preface MakeConformanceToolsPreface();

// Options controlling which conformance invariants are enforced for a given
// prompt template and ModelDataProcessor pair.
struct PromptTemplateConformanceOptions {
  // Whether the template supports tool declarations and tool call/response
  // round trips.
  bool supports_tools = true;

  // Whether the template supports multimodal image inputs.
  bool supports_image = true;

  // Whether the template supports multimodal audio inputs.
  bool supports_audio = true;

  // Whether the template supports `enable_thinking` reasoning channels.
  bool supports_thinking = false;

  // Whether the template emits `empty_thought_marker` on generation prompts
  // when `enable_thinking` is false (for example, Gemma 4 12B+).
  bool expects_empty_thought_when_not_thinking = false;

  // Substring expected in the rendered prompt when `enable_thinking` is true.
  std::string thinking_token = "<|think|>";

  // Substring expected when `expects_empty_thought_when_not_thinking` is true.
  std::string empty_thought_marker = "<|channel>thought\n<channel|>";

  // Sample model-generated tool call response text for `get_weather` with
  // `location = "Tokyo"`, parsed through `ModelDataProcessor::ToMessage()` when
  // `supports_tools` is true.
  std::string sample_model_tool_call_response =
      "<|tool_call>call:get_weather{location:<|\"|>Tokyo<|\"|>}<tool_call|>";
};

// Verifies that `prompt_template` conforms to the single-turn / multi-prefill
// contract expected by Conversation and `processor`:
//   1. Compiles cleanly and reports `supports_single_turn == true`.
//   2. Renders system prompt + user turn.
//   3. Renders tool declarations without a system message.
//   4. Renders multimodal image/audio items that `processor.ToInputDataVector`
//      parses into `InputImage` / `InputAudio` under `dry_run = true`.
//   5. Round-trips a model tool call and tool response through `processor`.
//   6. Enforces `enable_thinking` and empty-thought channel invariants.
//   7. Produces identical output between incremental single-turn rendering
//      (`RenderSingleTurnTemplate` and multi-turn `is_appending_to_prefill`)
//      and one-pass full-history rendering.
absl::Status VerifyPromptTemplateConformance(
    const PromptTemplate& prompt_template, const ModelDataProcessor& processor,
    const PromptTemplateConformanceOptions& options);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_TEMPLATE_CONFORMANCE_TEST_LIB_H_
