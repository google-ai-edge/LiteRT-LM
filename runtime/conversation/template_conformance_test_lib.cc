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

#include "runtime/conversation/template_conformance_test_lib.h"

#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/prompt_template.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/model_data_processor.h"
#include "runtime/conversation/prompt_utils.h"
#include "runtime/engine/io_types.h"

namespace litert::lm {
namespace {

using json = nlohmann::ordered_json;

// Minimal valid 1x1 24-bit RGB BMP (58 bytes).
std::vector<uint8_t> MakeMinimalBmp() {
  return {// BITMAPFILEHEADER (14 bytes)
          'B', 'M', 58, 0, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0,
          // BITMAPINFOHEADER (40 bytes): width=1, height=1, planes=1, bpp=24
          40, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 24, 0, 0, 0, 0, 0, 4, 0, 0,
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
          // 1 pixel BGR + 1 byte row padding
          0, 0, 255, 0};
}

// Minimal valid 16 kHz mono 16-bit PCM WAV with 160 samples (10 ms).
std::vector<uint8_t> MakeMinimalWav() {
  constexpr uint32_t kNumSamples = 160;
  constexpr uint32_t kDataSize = kNumSamples * 2;
  constexpr uint32_t kRiffSize = 36 + kDataSize;
  std::vector<uint8_t> wav = {
      'R',
      'I',
      'F',
      'F',
      static_cast<uint8_t>(kRiffSize & 0xFF),
      static_cast<uint8_t>((kRiffSize >> 8) & 0xFF),
      static_cast<uint8_t>((kRiffSize >> 16) & 0xFF),
      static_cast<uint8_t>((kRiffSize >> 24) & 0xFF),
      'W',
      'A',
      'V',
      'E',
      'f',
      'm',
      't',
      ' ',
      16,
      0,
      0,
      0,  // PCM chunk size
      1,
      0,  // PCM format
      1,
      0,  // 1 channel
      0x80,
      0x3E,
      0,
      0,  // 16000 Hz
      0x00,
      0x7D,
      0,
      0,  // byte rate = 32000
      2,
      0,  // block align
      16,
      0,  // bits per sample
      'd',
      'a',
      't',
      'a',
      static_cast<uint8_t>(kDataSize & 0xFF),
      static_cast<uint8_t>((kDataSize >> 8) & 0xFF),
      static_cast<uint8_t>((kDataSize >> 16) & 0xFF),
      static_cast<uint8_t>((kDataSize >> 24) & 0xFF),
  };
  wav.resize(wav.size() + kDataSize, 0);
  return wav;
}

json MakeTextMessage(absl::string_view role, absl::string_view text) {
  if (text.empty()) {
    return json{{"role", role}, {"content", json::array()}};
  }
  return json{{"role", role},
              {"content", json::array({{{"type", "text"}, {"text", text}}})}};
}

json MakeWeatherTools() {
  return json::array({
      {
          {"type", "function"},
          {"function",
           {
               {"name", "get_weather"},
               {"description", "Get current weather for a location."},
               {"parameters",
                {
                    {"type", "object"},
                    {"properties",
                     {
                         {"location",
                          {
                              {"type", "string"},
                              {"description", "City name"},
                          }},
                     }},
                    {"required", json::array({"location"})},
                }},
           }},
      },
  });
}

absl::Status VerifyCapabilitiesAndSmoke(const PromptTemplate& prompt_template) {
  if (!prompt_template.GetCapabilities().supports_single_turn) {
    return absl::FailedPreconditionError(
        "PromptTemplate reports supports_single_turn == false.");
  }
  PromptTemplateInput smoke_input;
  smoke_input.add_generation_prompt = true;
  smoke_input.extra_context = {
      {"message", MakeTextMessage("user", "Hello")},
      {"is_appending_to_prefill", true},
      {"is_first_part", true},
      {"is_last_part", true},
      {"enable_thinking", false},
  };
  ABSL_ASSIGN_OR_RETURN(std::string rendered,
                        prompt_template.Apply(smoke_input));
  if (!absl::StrContains(rendered, "Hello")) {
    return absl::FailedPreconditionError(
        absl::StrCat("Single-turn smoke render omitted user text: ", rendered));
  }
  return absl::OkStatus();
}

absl::Status VerifySystemAndUserTurn(const PromptTemplate& prompt_template,
                                     const ModelDataProcessor& processor) {
  std::vector<Message> history;
  Preface preface = JsonPreface{
      .messages = json::array({MakeTextMessage("system", "You are helpful.")}),
  };
  Message user_msg = MakeTextMessage("user", "Hello");
  ABSL_ASSIGN_OR_RETURN(
      SingleTurnTemplateRenderResult result,
      RenderSingleTurnTemplate(processor, history, preface, user_msg,
                               prompt_template,
                               /*current_is_appending_message=*/false,
                               /*append_message=*/false));
  if (!absl::StrContains(result.text, "You are helpful.") ||
      !absl::StrContains(result.text, "Hello")) {
    return absl::FailedPreconditionError(absl::StrCat(
        "System + user render missing expected content: ", result.text));
  }
  return absl::OkStatus();
}

absl::Status VerifyToolsWithoutSystem(const PromptTemplate& prompt_template,
                                      const ModelDataProcessor& processor) {
  std::vector<Message> history;
  Preface preface = JsonPreface{
      .tools = MakeWeatherTools(),
  };
  Message user_msg = MakeTextMessage("user", "What is the weather in Tokyo?");
  ABSL_ASSIGN_OR_RETURN(
      SingleTurnTemplateRenderResult result,
      RenderSingleTurnTemplate(processor, history, preface, user_msg,
                               prompt_template,
                               /*current_is_appending_message=*/false,
                               /*append_message=*/false));
  if (!absl::StrContains(result.text, "get_weather") ||
      !absl::StrContains(result.text, "What is the weather in Tokyo?")) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Tools-without-system render missing expected content: ", result.text));
  }
  return absl::OkStatus();
}

absl::Status VerifyMultimodal(const PromptTemplate& prompt_template,
                              const ModelDataProcessor& processor,
                              const PromptTemplateConformanceOptions& options) {
  if (!options.supports_image && !options.supports_audio) {
    return absl::OkStatus();
  }
  json content = json::array();
  if (options.supports_image) {
    content.push_back(
        {{"type", "image"}, {"blob", json::binary(MakeMinimalBmp())}});
  }
  if (options.supports_audio) {
    content.push_back(
        {{"type", "audio"}, {"blob", json::binary(MakeMinimalWav())}});
  }
  content.push_back({{"type", "text"}, {"text", "Describe the media."}});
  Message multimodal_msg = {{"role", "user"}, {"content", content}};

  std::vector<Message> history;
  Preface preface = JsonPreface{};
  ABSL_ASSIGN_OR_RETURN(
      SingleTurnTemplateRenderResult rendered,
      RenderSingleTurnTemplate(processor, history, preface, multimodal_msg,
                               prompt_template,
                               /*current_is_appending_message=*/false,
                               /*append_message=*/false));

  ABSL_ASSIGN_OR_RETURN(DataProcessorArguments dry_run_args,
                        processor.WithDryRun(DataProcessorArguments{}));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<InputData> input_data,
      processor.ToInputDataVector(rendered.text, json::array({multimodal_msg}),
                                  dry_run_args));

  bool saw_image = false;
  bool saw_audio = false;
  for (const InputData& item : input_data) {
    if (std::holds_alternative<InputImage>(item)) {
      saw_image = true;
    } else if (std::holds_alternative<InputAudio>(item)) {
      saw_audio = true;
    }
  }
  if (options.supports_image && !saw_image) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Multimodal render did not produce an InputImage: ", rendered.text));
  }
  if (options.supports_audio && !saw_audio) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Multimodal render did not produce an InputAudio: ", rendered.text));
  }
  return absl::OkStatus();
}

absl::Status VerifyToolRoundTrip(
    const PromptTemplate& prompt_template, const ModelDataProcessor& processor,
    const PromptTemplateConformanceOptions& options) {
  Responses model_response(TaskState::kDone,
                           {options.sample_model_tool_call_response});
  ABSL_ASSIGN_OR_RETURN(
      Message assistant_msg,
      processor.ToMessage(model_response, DataProcessorArguments{}));
  if (!assistant_msg.contains("tool_calls") ||
      !assistant_msg["tool_calls"].is_array() ||
      assistant_msg["tool_calls"].empty()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "ModelDataProcessor::ToMessage failed to parse tool call: ",
        assistant_msg.dump()));
  }

  Message tool_msg = {
      {"role", "tool"},
      {"content", json::array({{{"name", "get_weather"},
                                {"response", {{"weather", "sunny"}}}}})},
  };

  std::vector<Message> history = {
      MakeTextMessage("user", "What is the weather in Tokyo?"),
      assistant_msg,
  };
  Preface preface = JsonPreface{.tools = MakeWeatherTools()};
  ABSL_ASSIGN_OR_RETURN(
      SingleTurnTemplateRenderResult tool_result,
      RenderSingleTurnTemplate(processor, history, preface, tool_msg,
                               prompt_template,
                               /*current_is_appending_message=*/false,
                               /*append_message=*/false));
  if (!absl::StrContains(tool_result.text, "sunny")) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Tool response render missing expected result: ", tool_result.text));
  }

  // Also verify one-pass rendering of the full tool-call / tool-response flow.
  PromptTemplateInput full_input;
  ABSL_RETURN_IF_ERROR(
      FillPrefaceForPromptTemplateInput(preface, &processor, full_input));
  ABSL_ASSIGN_OR_RETURN(json user_tmpl,
                        processor.MessageToTemplateInput(history[0]));
  ABSL_ASSIGN_OR_RETURN(json assistant_tmpl,
                        processor.MessageToTemplateInput(assistant_msg));
  ABSL_ASSIGN_OR_RETURN(json tool_tmpl,
                        processor.MessageToTemplateInput(tool_msg));
  full_input.messages = json::array({user_tmpl, assistant_tmpl, tool_tmpl});
  full_input.add_generation_prompt = true;
  ABSL_ASSIGN_OR_RETURN(std::string full_rendered,
                        prompt_template.Apply(full_input));
  if (!absl::StrContains(full_rendered, "get_weather") ||
      !absl::StrContains(full_rendered, "sunny")) {
    return absl::FailedPreconditionError(
        absl::StrCat("Full tool round-trip render missing expected content: ",
                     full_rendered));
  }
  return absl::OkStatus();
}

absl::Status VerifyThinkingChannels(
    const PromptTemplate& prompt_template, const ModelDataProcessor& processor,
    const PromptTemplateConformanceOptions& options) {
  if (!options.supports_thinking) {
    return absl::OkStatus();
  }
  auto render_with_thinking =
      [&](bool enable_thinking) -> absl::StatusOr<std::string> {
    std::vector<Message> history;
    Preface preface = JsonPreface{
        .extra_context = {{"enable_thinking", enable_thinking}},
    };
    Message user_msg = MakeTextMessage("user", "Solve 2 + 2.");
    ABSL_ASSIGN_OR_RETURN(
        SingleTurnTemplateRenderResult result,
        RenderSingleTurnTemplate(processor, history, preface, user_msg,
                                 prompt_template,
                                 /*current_is_appending_message=*/false,
                                 /*append_message=*/false,
                                 json{{"enable_thinking", enable_thinking}}));
    return result.text;
  };

  ABSL_ASSIGN_OR_RETURN(std::string thinking_on, render_with_thinking(true));
  if (!absl::StrContains(thinking_on, options.thinking_token)) {
    return absl::FailedPreconditionError(
        absl::StrCat("Thinking-enabled render missing thinking token '",
                     options.thinking_token, "': ", thinking_on));
  }

  ABSL_ASSIGN_OR_RETURN(std::string thinking_off, render_with_thinking(false));
  if (absl::StrContains(thinking_off, options.thinking_token)) {
    return absl::FailedPreconditionError(
        absl::StrCat("Thinking-disabled render unexpectedly emitted '",
                     options.thinking_token, "': ", thinking_off));
  }
  const bool has_empty_thought =
      absl::StrContains(thinking_off, options.empty_thought_marker);
  if (has_empty_thought != options.expects_empty_thought_when_not_thinking) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Empty-thought marker mismatch when enable_thinking=false (expected=",
        options.expects_empty_thought_when_not_thinking,
        ", actual=", has_empty_thought, "): ", thinking_off));
  }
  return absl::OkStatus();
}

absl::Status VerifyMultiPrefillEquivalence(
    const PromptTemplate& prompt_template, const ModelDataProcessor& processor,
    bool enable_thinking) {
  const json extra_context = {{"enable_thinking", enable_thinking}};
  // 1. Verify RenderSingleTurnTemplate incremental chunking (append + close)
  // equals one-pass rendering of the same user turn.
  std::vector<Message> history;
  Preface preface = JsonPreface{};
  if (enable_thinking) {
    // Only populate preface.extra_context when thinking is enabled so
    // non-thinking processors with PushDummyUserMessageToPreface() do not emit
    // an extra dummy user turn.
    preface = JsonPreface{.extra_context = extra_context};
  }
  std::string streamed_via_util;
  bool is_appending = false;

  const Message chunk1 = MakeTextMessage("user", "Hello ");
  ABSL_ASSIGN_OR_RETURN(
      SingleTurnTemplateRenderResult r1,
      RenderSingleTurnTemplate(processor, history, preface, chunk1,
                               prompt_template, is_appending,
                               /*append_message=*/true, extra_context));
  streamed_via_util += r1.text;
  is_appending = r1.is_appending_message;
  history.push_back(chunk1);

  const Message chunk2 = MakeTextMessage("user", "world");
  ABSL_ASSIGN_OR_RETURN(
      SingleTurnTemplateRenderResult r2,
      RenderSingleTurnTemplate(processor, history, preface, chunk2,
                               prompt_template, is_appending,
                               /*append_message=*/true, extra_context));
  streamed_via_util += r2.text;
  is_appending = r2.is_appending_message;
  history.push_back(chunk2);

  const Message close_chunk = MakeTextMessage("user", "");
  ABSL_ASSIGN_OR_RETURN(
      SingleTurnTemplateRenderResult r3,
      RenderSingleTurnTemplate(processor, history, preface, close_chunk,
                               prompt_template, is_appending,
                               /*append_message=*/false, extra_context));
  streamed_via_util += r3.text;

  PromptTemplateInput single_turn_one_pass;
  ABSL_ASSIGN_OR_RETURN(
      json single_turn_tmpl,
      processor.MessageToTemplateInput(MakeTextMessage("user", "Hello world")));
  single_turn_one_pass.messages = json::array({single_turn_tmpl});
  single_turn_one_pass.add_generation_prompt = true;
  single_turn_one_pass.extra_context = extra_context;
  ABSL_ASSIGN_OR_RETURN(std::string expected_single_turn,
                        prompt_template.Apply(single_turn_one_pass));
  if (streamed_via_util != expected_single_turn) {
    return absl::FailedPreconditionError(absl::StrCat(
        "RenderSingleTurnTemplate incremental output diverged from one-pass "
        "(enable_thinking=",
        enable_thinking, ").\nIncremental: ", streamed_via_util,
        "\nOne-pass:    ", expected_single_turn));
  }

  // 2. Verify multi-turn (user split 3 ways + assistant + user) incremental
  // equivalence via PromptTemplate::Apply().
  auto apply_chunk = [&](const json& msg, bool first, bool last,
                         bool add_gen) -> absl::StatusOr<std::string> {
    PromptTemplateInput input;
    input.add_generation_prompt = add_gen;
    input.extra_context = {
        {"message", msg},
        {"is_appending_to_prefill", true},
        {"is_first_part", first},
        {"is_last_part", last},
        {"enable_thinking", enable_thinking},
    };
    return prompt_template.Apply(input);
  };

  std::string incremental;
  if (enable_thinking) {
    // Render the preface separately so thinking-enabled templates emit their
    // thinking header before `is_appending_to_prefill` chunks.
    PromptTemplateInput preface_input;
    preface_input.add_generation_prompt = false;
    preface_input.extra_context = extra_context;
    ABSL_ASSIGN_OR_RETURN(incremental, prompt_template.Apply(preface_input));
  }
  ABSL_ASSIGN_OR_RETURN(
      std::string p1,
      apply_chunk(MakeTextMessage("user", "Hello "), true, false, false));
  ABSL_ASSIGN_OR_RETURN(
      std::string p2,
      apply_chunk(MakeTextMessage("user", "world"), false, false, false));
  ABSL_ASSIGN_OR_RETURN(std::string p3, apply_chunk(MakeTextMessage("user", ""),
                                                    false, true, false));
  ABSL_ASSIGN_OR_RETURN(
      std::string p4,
      apply_chunk(MakeTextMessage("assistant", "Hi"), true, true, false));
  ABSL_ASSIGN_OR_RETURN(
      std::string p5,
      apply_chunk(MakeTextMessage("user", "Bye"), true, true, true));
  absl::StrAppend(&incremental, p1, p2, p3, p4, p5);

  PromptTemplateInput multi_turn_one_pass;
  multi_turn_one_pass.messages = json::array({
      MakeTextMessage("user", "Hello world"),
      MakeTextMessage("assistant", "Hi"),
      MakeTextMessage("user", "Bye"),
  });
  multi_turn_one_pass.add_generation_prompt = true;
  multi_turn_one_pass.extra_context = extra_context;
  ABSL_ASSIGN_OR_RETURN(std::string expected_multi_turn,
                        prompt_template.Apply(multi_turn_one_pass));
  if (incremental != expected_multi_turn) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Multi-turn incremental output diverged from one-pass "
        "(enable_thinking=",
        enable_thinking, ").\nIncremental: ", incremental,
        "\nOne-pass:    ", expected_multi_turn));
  }
  return absl::OkStatus();
}

}  // namespace

Preface MakeConformanceToolsPreface() {
  return JsonPreface{.tools = MakeWeatherTools()};
}

absl::Status VerifyPromptTemplateConformance(
    const PromptTemplate& prompt_template, const ModelDataProcessor& processor,
    const PromptTemplateConformanceOptions& options) {
  ABSL_RETURN_IF_ERROR(VerifyCapabilitiesAndSmoke(prompt_template));
  ABSL_RETURN_IF_ERROR(VerifySystemAndUserTurn(prompt_template, processor));
  if (options.supports_tools) {
    ABSL_RETURN_IF_ERROR(VerifyToolsWithoutSystem(prompt_template, processor));
  }
  ABSL_RETURN_IF_ERROR(VerifyMultimodal(prompt_template, processor, options));
  if (options.supports_tools) {
    ABSL_RETURN_IF_ERROR(
        VerifyToolRoundTrip(prompt_template, processor, options));
  }
  ABSL_RETURN_IF_ERROR(
      VerifyThinkingChannels(prompt_template, processor, options));
  ABSL_RETURN_IF_ERROR(VerifyMultiPrefillEquivalence(
      prompt_template, processor, /*enable_thinking=*/false));
  if (options.supports_thinking) {
    ABSL_RETURN_IF_ERROR(VerifyMultiPrefillEquivalence(
        prompt_template, processor, /*enable_thinking=*/true));
  }
  return absl::OkStatus();
}

}  // namespace litert::lm
