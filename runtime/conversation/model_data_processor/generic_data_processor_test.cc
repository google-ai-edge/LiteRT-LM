// Copyright 2025 The ODML Authors.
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

#include "runtime/conversation/model_data_processor/generic_data_processor.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_layout.h"  // from @litert
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/constrained_decoding/bitmap.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/tool_choice.h"
#include "runtime/components/preprocessor/audio_preprocessor.h"
#include "runtime/components/preprocessor/audio_preprocessor_miniaudio.h"
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "runtime/components/prompt_template.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/generic_data_processor_config.h"
#include "runtime/conversation/model_data_processor/multimodal_processor_helper.h"
#include "runtime/conversation/model_data_processor/test_utils.h"
#include "runtime/conversation/prompt_utils.h"
#include "runtime/engine/io_types.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/test_utils.h"  // NOLINT
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {
namespace {

using json = nlohmann::ordered_json;
using ::testing::ElementsAre;


TEST(GenericDataProcessorTest, ToInputDataVector) {
  ASSERT_OK_AND_ASSIGN(auto processor, GenericDataProcessor::Create());
  const std::string rendered_template_prompt =
      "<start_of_turn>user\ntest "
      "prompt\n<end_of_turn>\n<start_of_turn>assistant\ntest "
      "response\n<end_of_turn>";
  const nlohmann::ordered_json messages = {
      {"role", "user"},
      {"content", "test prompt"},
      {"role", "assistant"},
      {"content", "test response"},
  };
  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      processor->ToInputDataVector(rendered_template_prompt, messages, {}));

  InputText expected_text(
      "<start_of_turn>user\ntest "
      "prompt\n<end_of_turn>\n<start_of_turn>assistant\ntest "
      "response\n<end_of_turn>");
  EXPECT_THAT(input_data, ElementsAre(HasInputText(&expected_text)));
}

TEST(GenericDataProcessorTest, ToMessageDefault) {
  ASSERT_OK_AND_ASSIGN(auto processor, GenericDataProcessor::Create());

  ASSERT_OK_AND_ASSIGN(
      const Message message,
      processor->ToMessage(Responses(TaskState::kProcessing, {"test response"}),
                           std::monostate{}));

  EXPECT_EQ(
      message,
      json({{"role", "assistant"},
            {"content", {{{"type", "text"}, {"text", "test response"}}}}}));
}

TEST(GenericDataProcessorTest, ToTemplateInputNormalizesStringToTypedContent) {
  ASSERT_OK_AND_ASSIGN(auto processor, GenericDataProcessor::Create());
  ASSERT_OK_AND_ASSIGN(const json template_input_1,
                       processor->MessageToTemplateInput(json(
                           {{"role", "user"}, {"content", "test prompt"}})));
  EXPECT_EQ(template_input_1,
            json({{"role", "user"},
                  {"content", {{{"type", "text"}, {"text", "test prompt"}}}}}));
  ASSERT_OK_AND_ASSIGN(
      const json template_input_2,
      processor->MessageToTemplateInput(
          json({{"role", "user"},
                {"content", {{{"type", "text"}, {"text", "test prompt"}}}}})));
  EXPECT_EQ(template_input_2,
            json({{"role", "user"},
                  {"content", {{{"type", "text"}, {"text", "test prompt"}}}}}));
}

TEST(GenericDataProcessorTest, ToInputDataVectorMultimodal) {
  std::string image_path = GetImageTestdataPath("apple.bmp");
  std::string audio_path = GetImageTestdataPath("audio_sample.wav");

  ImagePreprocessParameter image_preprocess_parameter;
  image_preprocess_parameter.SetTargetDimensions(Dimensions({1, 224, 128, 3}));

  auto audio_config = AudioPreprocessorConfig::Create(
      /*sample_rate_hz=*/16000,
      /*num_channels=*/1,
      /*frame_length=*/320,
      /*hop_length=*/160,
      /*fft_length=*/512,
      /*input_scale=*/1.0,
      /*pre_emphasis_factor=*/0.0,
      /*num_mel_bins=*/128,
      /*mel_low_hz=*/0.0,
      /*mel_high_hz=*/8000.0,
      /*mel_floor=*/1e-3,
      /*normalize_mel=*/false,
      /*add_floor_to_mel_before_log=*/true,
      /*semicausal_padding=*/true,
      /*non_zero_hanning=*/false,
      /*periodic_hanning=*/true,
      /*fft_padding_type=*/AudioPreprocessorConfig::FftPaddingType::kRight,
      /*skip_mel_spectrogram_extraction=*/false
  );

  GenericDataProcessorConfig config = {
      .multimodal = MultimodalConfig{
          .image_enabled = true,
          .image_preprocess_parameter = std::move(image_preprocess_parameter),
          .audio_enabled = true,
          .audio_preprocessor_config = std::move(audio_config),
          .processing_config = MultimodalPromptProcessingConfig{
              .delimiter_regex = "(<img>|<audio>)",
              .image_token_regex = "<img>",
              .audio_token_regex = "<audio>",
              .boi_token = "<boi>",
              .eoi_token = "<eoi>",
              .image_prefix = "img_",
              .image_suffix = "_img",
              .add_image_end = false,
              .boa_token = "<boa>",
              .eoa_token = "<eoa>",
              .audio_prefix = "aud_",
              .audio_suffix = "_aud",
              .add_audio_end = true,
          }}};

  ASSERT_OK_AND_ASSIGN(auto processor, GenericDataProcessor::Create(config));

  const std::string prompt = "Show: <img>, Listen: <audio>. Finish.";
  const json messages = json::array({
      {{"role", "user"},
       {"content",
        {{{"type", "text"}, {"text", "Show: "}},
         {{"type", "image"}, {"path", image_path}},
         {{"type", "text"}, {"text", ", Listen: "}},
         {{"type", "audio"}, {"path", audio_path}},
         {{"type", "text"}, {"text", ". Finish."}}}}}
  });

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      processor->ToInputDataVector(prompt, messages, {}));

  InputText expected_text1("Show: img_<boi>");
  auto image_preprocessor = ImagePreprocessor::Create();
  ImagePreprocessParameter img_params;
  img_params.SetTargetDimensions(Dimensions({1, 224, 128, 3}));
  ASSERT_OK_AND_ASSIGN(InputImage expected_image,
                       image_preprocessor->Preprocess(
                           InputImage(ReadFile(image_path)), img_params));
  InputText expected_img_suffix("_img");
  InputText expected_text2(", Listen: aud_<boa>");
  auto audio_preprocessor = AudioPreprocessorMiniAudio::Create(
      config.multimodal->audio_preprocessor_config);
  ASSERT_OK(audio_preprocessor);
  ASSERT_OK_AND_ASSIGN(
      InputAudio expected_audio,
      (*audio_preprocessor)->Preprocess(InputAudio(ReadFile(audio_path))));
  InputText expected_aud_suffix("_aud");
  InputText expected_rest(". Finish.");

  EXPECT_THAT(input_data, ElementsAre(HasInputText(&expected_text1),
                                      HasInputImage(&expected_image),
                                      HasInputText(&expected_img_suffix),
                                      HasInputText(&expected_text2),
                                      HasInputAudio(&expected_audio),
                                      HasInputAudioEnd(),
                                      HasInputText(&expected_aud_suffix),
                                      HasInputText(&expected_rest)));
}

TEST(GenericDataProcessorTest, CloneStateMultimodal) {
  auto audio_config = AudioPreprocessorConfig::Create(
      /*sample_rate_hz=*/16000,
      /*num_channels=*/1,
      /*frame_length=*/320,
      /*hop_length=*/160,
      /*fft_length=*/512,
      /*input_scale=*/1.0,
      /*pre_emphasis_factor=*/0.0,
      /*num_mel_bins=*/128,
      /*mel_low_hz=*/0.0,
      /*mel_high_hz=*/8000.0,
      /*mel_floor=*/1e-3,
      /*normalize_mel=*/false,
      /*add_floor_to_mel_before_log=*/true,
      /*semicausal_padding=*/true,
      /*non_zero_hanning=*/false,
      /*periodic_hanning=*/true,
      /*fft_padding_type=*/AudioPreprocessorConfig::FftPaddingType::kRight,
      /*skip_mel_spectrogram_extraction=*/false
  );
  GenericDataProcessorConfig config = {
      .multimodal = MultimodalConfig{
          .audio_enabled = true,
          .audio_preprocessor_config = std::move(audio_config),
      }
  };

  ASSERT_OK_AND_ASSIGN(auto processor1, GenericDataProcessor::Create(config));
  ASSERT_OK_AND_ASSIGN(auto processor2, GenericDataProcessor::Create(config));

  // Verify that CloneState succeeds.
  EXPECT_OK(processor2->CloneState(*processor1));
}

TEST(GenericDataProcessorTest, RenderSingleTurnTemplateAppendUser) {
  const std::string test_file_path =
      GetTestdataPath("generic-model-multi-prefill.jinja");
  ASSERT_OK_AND_ASSIGN(const std::string template_content,
                       GetContents(test_file_path));
  PromptTemplate prompt_template(template_content);

  ASSERT_OK_AND_ASSIGN(auto processor, GenericDataProcessor::Create());

  std::vector<Message> history;
  Preface preface =
      JsonPreface{.messages = {{{"role", "system"},
                                {"content", "You are a helpful assistant."}}}};

  // 1. Append user message (first part)
  Message message1 = {{"role", "user"}, {"content", "Hello"}};
  {
    ASSERT_OK_AND_ASSIGN(
        auto result,
        RenderSingleTurnTemplate(*processor, history, preface, message1,
                                 prompt_template,
                                 /*current_is_appending_message=*/false,
                                 /*append_message=*/true,
                                 /*extra_context=*/std::nullopt));
    EXPECT_EQ(
        result.text,
        "<start_of_turn>system\nYou are a helpful assistant.<end_of_turn>\n"
        "<start_of_turn>user\nHello");
    EXPECT_TRUE(result.is_appending_message);
  }
  history.push_back(message1);

  // 2. Append user message (last part)
  Message message2 = {{"role", "user"}, {"content", " world!"}};
  {
    ASSERT_OK_AND_ASSIGN(auto result, RenderSingleTurnTemplate(
                                          *processor, history, preface,
                                          message2, prompt_template,
                                          /*current_is_appending_message=*/true,
                                          /*append_message=*/false,
                                          /*extra_context=*/std::nullopt));
    EXPECT_EQ(result.text, " world!<end_of_turn>\n<start_of_turn>model\n");
    EXPECT_FALSE(result.is_appending_message);
  }
  history.push_back(message2);
}

TEST(GenericDataProcessorTest, ToMessageWithRegexToolCall) {
  proto::ToolCallConfig tool_call_config;
  tool_call_config.set_fence_start("<tool_call>");
  tool_call_config.set_fence_end("</tool_call>");
  tool_call_config.mutable_regex_syntax()->set_tool_call_regex(
      R"((?s)<function=([^>]+)>(.*?)</function>)");
  tool_call_config.mutable_regex_syntax()->set_argument_regex(
      R"((?s)<parameter=([^>]+)>\s*(.*?)\s*</parameter>)");
  GenericDataProcessorConfig config = {
      .tool_call_config = tool_call_config,
  };
  Preface preface = JsonPreface{.tools = json::parse(R"json([
        {
          "type": "function",
          "function": {
            "name": "get_weather",
            "parameters": {
              "type": "object",
              "properties": {
                "location": {"type": "string"},
                "zip_code": {"type": "string"},
                "days": {"type": "integer"}
              }
            }
          }
        }
      ])json")};
  ASSERT_OK_AND_ASSIGN(auto processor,
                       GenericDataProcessor::Create(config, preface));
  EXPECT_EQ(processor->CodeFenceStart(), "<tool_call>");
  EXPECT_EQ(processor->CodeFenceEnd(), "</tool_call>");

  ASSERT_OK_AND_ASSIGN(
      const Message message,
      processor->ToMessage(Responses(TaskState::kProcessing, {R"(<tool_call>
<function=get_weather>
<parameter=location>
Paris
</parameter>
<parameter=zip_code>
12345
</parameter>
<parameter=days>
3
</parameter>
</function>
</tool_call>)"}),
                           std::monostate{}));

  EXPECT_EQ(message, json::parse(R"json({
              "role": "assistant",
              "tool_calls": [
                {
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "arguments": {
                      "location": "Paris",
                      "zip_code": "12345",
                      "days": 3
                    }
                  }
                }
              ]
            })json"));
}

TEST(GenericDataProcessorTest, ToMessageWithMiniCpm5RegexToolCall) {
  proto::ToolCallConfig tool_call_config;
  tool_call_config.set_fence_start("<function");
  tool_call_config.set_fence_end("</function>");
  tool_call_config.mutable_regex_syntax()->set_tool_call_regex(
      R"((?s)\s*name\s*=\s*["']([^"']+)["']\s*>(.*))");
  tool_call_config.mutable_regex_syntax()->set_argument_regex(
      R"((?s)<param\s+name\s*=\s*["']([^"']+)["']\s*>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</param>)");
  GenericDataProcessorConfig config = {
      .tool_call_config = tool_call_config,
  };
  Preface preface = JsonPreface{.tools = json::parse(R"json([
        {
          "type": "function",
          "function": {
            "name": "execute_code",
            "parameters": {
              "type": "object",
              "properties": {
                "code": {"type": "string"},
                "timeout": {"type": "integer"}
              }
            }
          }
        }
      ])json")};
  ASSERT_OK_AND_ASSIGN(auto processor,
                       GenericDataProcessor::Create(config, preface));
  EXPECT_EQ(processor->CodeFenceStart(), "<function");
  EXPECT_EQ(processor->CodeFenceEnd(), "</function>");

  ASSERT_OK_AND_ASSIGN(
      const Message message,
      processor->ToMessage(
          Responses(
              TaskState::kProcessing,
              {R"(<function name="execute_code"><param name="code"><![CDATA[x < 1 && y > 2]]></param><param name="timeout">10</param></function>)"}),
          std::monostate{}));

  EXPECT_EQ(message, json::parse(R"json({
              "role": "assistant",
              "tool_calls": [
                {
                  "type": "function",
                  "function": {
                    "name": "execute_code",
                    "arguments": {
                      "code": "x < 1 && y > 2",
                      "timeout": 10
                    }
                  }
                }
              ]
            })json"));
}

TEST(GenericDataProcessorTest, InvalidToolCallConfigReturnsError) {
  // Empty fence_start / fence_end.
  {
    proto::ToolCallConfig tool_call_config;
    tool_call_config.mutable_regex_syntax()->set_tool_call_regex(
        R"((?s)<function=([^>]+)>(.*?)</function>)");
    EXPECT_FALSE(
        GenericDataProcessor::Create({.tool_call_config = tool_call_config})
            .ok());
  }

  // Unset syntax_config.
  {
    proto::ToolCallConfig tool_call_config;
    tool_call_config.set_fence_start("<tool_call>");
    tool_call_config.set_fence_end("</tool_call>");
    EXPECT_FALSE(
        GenericDataProcessor::Create({.tool_call_config = tool_call_config})
            .ok());
  }

  // Invalid tool_call_regex (fewer than 2 capture groups).
  {
    proto::ToolCallConfig tool_call_config;
    tool_call_config.set_fence_start("<tool_call>");
    tool_call_config.set_fence_end("</tool_call>");
    tool_call_config.mutable_regex_syntax()->set_tool_call_regex(
        R"(<function=([^>]+)>)");
    EXPECT_FALSE(
        GenericDataProcessor::Create({.tool_call_config = tool_call_config})
            .ok());
  }

  // Empty FcSyntax escape_tag.
  {
    proto::ToolCallConfig tool_call_config;
    tool_call_config.set_fence_start("<tool_call>");
    tool_call_config.set_fence_end("</tool_call>");
    tool_call_config.mutable_fc_syntax();
    EXPECT_FALSE(
        GenericDataProcessor::Create({.tool_call_config = tool_call_config})
            .ok());
  }
}

TEST(GenericDataProcessorTest, ToMessageWithFcToolCall) {
  proto::ToolCallConfig tool_call_config;
  tool_call_config.set_fence_start("<|tool_call>");
  tool_call_config.set_fence_end("<tool_call|>");
  tool_call_config.mutable_fc_syntax()->set_escape_tag("<|\"|>");
  Preface preface = JsonPreface{.tools = json::parse(R"json([
    {"type": "function", "function": {"name": "get_weather"}}
  ])json")};
  ASSERT_OK_AND_ASSIGN(auto processor,
                       GenericDataProcessor::Create(
                           {.tool_call_config = tool_call_config}, preface));
  EXPECT_EQ(processor->CodeFenceStart(), "<|tool_call>");
  EXPECT_EQ(processor->CodeFenceEnd(), "<tool_call|>");

  ASSERT_OK_AND_ASSIGN(
      const Message message,
      processor->ToMessage(
          Responses(TaskState::kProcessing,
                    {"Sure.<|tool_call>call:get_weather{location:<|\"|>Paris"
                     "<|\"|>,days:3}<tool_call|>"}),
          std::monostate{}));

  EXPECT_EQ(message, json::parse(R"json({
              "role": "assistant",
              "content": [
                {
                  "type": "text",
                  "text": "Sure."
                }
              ],
              "tool_calls": [
                {
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "arguments": {
                      "location": "Paris",
                      "days": 3
                    }
                  }
                }
              ]
            })json"));
}

TEST(GenericDataProcessorTest, ToMessageWithJsonToolCall) {
  proto::ToolCallConfig tool_call_config;
  tool_call_config.set_fence_start("<tool_call>");
  tool_call_config.set_fence_end("</tool_call>");
  tool_call_config.mutable_json_syntax();
  Preface preface = JsonPreface{.tools = json::parse(R"json([
    {"type": "function", "function": {"name": "get_weather"}}
  ])json")};
  ASSERT_OK_AND_ASSIGN(
      auto processor,
      GenericDataProcessor::Create({.tool_call_config = tool_call_config},
                                   preface));
  EXPECT_EQ(processor->CodeFenceStart(), "<tool_call>");
  EXPECT_EQ(processor->CodeFenceEnd(), "</tool_call>");

  ASSERT_OK_AND_ASSIGN(
      const Message message,
      processor->ToMessage(
          Responses(
              TaskState::kProcessing,
              {R"(Sure.<tool_call>{"name":"get_weather","args":{"city":"Paris"}}</tool_call>)"}),
          std::monostate{}));

  EXPECT_EQ(message, json::parse(R"json({
    "role": "assistant",
    "content": [{"type": "text", "text": "Sure."}],
    "tool_calls": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "arguments": {"city": "Paris"}
      }
    }]
  })json"));
}

TEST(GenericDataProcessorTest,
     ToMessageWithTextContentConfigAndJsonPayloadMarker) {
  proto::ToolCallConfig tool_call_config;
  tool_call_config.set_fence_start("<|message_model|>");
  tool_call_config.set_fence_end("<|end_message|>");
  tool_call_config.mutable_json_syntax()->set_payload_marker(
      "<|content_invoke_tool_json|>");

  proto::TextContentConfig text_content_config;
  text_content_config.set_start("<|message_model|><|content_text|>");
  text_content_config.set_end("<|end_message|>");

  Preface preface = JsonPreface{.tools = json::parse(R"json([
    {"type": "function", "function": {"name": "get_weather"}}
  ])json")};
  ASSERT_OK_AND_ASSIGN(
      auto processor,
      GenericDataProcessor::Create(
          {.tool_call_config = tool_call_config,
           .text_content_config = text_content_config},
          preface));
  EXPECT_EQ(processor->TextContentStart(), "<|message_model|><|content_text|>");
  EXPECT_EQ(processor->TextContentEnd(), "<|end_message|>");

  // Interleaved text (including a prose mention of the payload marker) and
  // parallel tool calls.
  ASSERT_OK_AND_ASSIGN(
      const Message message,
      processor->ToMessage(
          Responses(
              TaskState::kProcessing,
              {"<|message_model|><|content_text|>Use "
               "<|content_invoke_tool_json|> carefully.<|end_message|>"
               "<|message_model|>get_weather<|content_invoke_tool_json|>"
               R"({"name":"get_weather","args":{"city":"Tokyo"}}<|end_message|>)"
               "<|message_model|>get_weather<|content_invoke_tool_json|>"
               R"({"name":"get_weather","args":{"city":"Paris"}}<|end_message|>)"}),
          std::monostate{}));
  EXPECT_EQ(message, json::parse(R"json({
    "role": "assistant",
    "content": [{
      "type": "text",
      "text": "Use <|content_invoke_tool_json|> carefully."
    }],
    "tool_calls": [
      {
        "type": "function",
        "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}
      },
      {
        "type": "function",
        "function": {"name": "get_weather", "arguments": {"city": "Paris"}}
      }
    ]
  })json"));

  // Truncated text segment and empty response.
  ASSERT_OK_AND_ASSIGN(
      const Message truncated,
      processor->ToMessage(
          Responses(TaskState::kProcessing,
                    {"<|message_model|><|content_text|>Partial"}),
          std::monostate{}));
  EXPECT_EQ(truncated, json::parse(R"json({
    "role": "assistant",
    "content": [{"type": "text", "text": "Partial"}]
  })json"));

  ASSERT_OK_AND_ASSIGN(
      const Message empty,
      processor->ToMessage(Responses(TaskState::kProcessing, {""}),
                           std::monostate{}));
  EXPECT_EQ(empty, json::parse(R"json({
    "role": "assistant",
    "content": [{"type": "text", "text": ""}]
  })json"));

  // Without tools declared, text segments still unwrap cleanly.
  ASSERT_OK_AND_ASSIGN(
      auto no_tools_processor,
      GenericDataProcessor::Create(
          {.tool_call_config = tool_call_config,
           .text_content_config = text_content_config}));
  ASSERT_OK_AND_ASSIGN(
      const Message plain,
      no_tools_processor->ToMessage(
          Responses(TaskState::kProcessing,
                    {"<|message_model|><|content_text|>Hi!<|end_message|>"}),
          std::monostate{}));
  EXPECT_EQ(plain, json::parse(R"json({
    "role": "assistant",
    "content": [{"type": "text", "text": "Hi!"}]
  })json"));
}

TEST(GenericDataProcessorTest, InvalidTextContentConfigReturnsError) {
  {
    proto::TextContentConfig cfg;
    cfg.set_start("<|message_model|><|content_text|>");
    EXPECT_FALSE(
        GenericDataProcessor::Create({.text_content_config = cfg}).ok());
  }
  {
    proto::TextContentConfig cfg;
    cfg.set_end("<|end_message|>");
    EXPECT_FALSE(
        GenericDataProcessor::Create({.text_content_config = cfg}).ok());
  }
  {
    proto::TextContentConfig text_cfg;
    text_cfg.set_start("<|message_model|>");
    text_cfg.set_end("<|end_message|>");
    proto::ToolCallConfig tool_cfg;
    tool_cfg.set_fence_start("<|message_model|>");
    tool_cfg.set_fence_end("<|end_message|>");
    tool_cfg.mutable_json_syntax();
    EXPECT_FALSE(
        GenericDataProcessor::Create(
            {.tool_call_config = tool_cfg, .text_content_config = text_cfg})
            .ok());
  }
}

class SimpleXmlTokenizer : public ::litert::support::Tokenizer {
 public:
  static constexpr int kEosId = 1;
  static constexpr int kVocabSize = 310;

  SimpleXmlTokenizer() {
    for (int i = 2; i < 128; ++i) {
      std::string s(1, static_cast<char>(i));
      vocab_[s] = i;
      id_to_piece_[i] = s;
    }
    Add("<pad>", 0);
    Add("<|im_end|>", kEosId);
    Add("<tool_call>", 300);
    Add("</tool_call>", 301);
    Add("<think>", 302);
    Add("</think>", 303);
  }

  ::litert::support::TokenizerType GetTokenizerType() const override {
    return ::litert::support::TokenizerType::kHuggingFace;
  }

  absl::StatusOr<::litert::support::TokenIds> TextToTokenIds(
      absl::string_view text) override {
    ::litert::support::TokenIds ids;
    absl::string_view rem = text;
    while (!rem.empty()) {
      int best_len = 0;
      int best_id = -1;
      for (int len = static_cast<int>(std::min<size_t>(rem.size(), 16));
           len >= 1; --len) {
        auto it = vocab_.find(std::string(rem.substr(0, len)));
        if (it != vocab_.end()) {
          best_len = len;
          best_id = it->second;
          break;
        }
      }
      if (best_id < 0) return absl::InternalError("Cannot tokenize");
      ids.push_back(best_id);
      rem.remove_prefix(best_len);
    }
    return ids;
  }

  absl::StatusOr<int> TokenToId(absl::string_view token) override {
    auto it = vocab_.find(std::string(token));
    if (it == vocab_.end()) return absl::NotFoundError("not found");
    return it->second;
  }

  absl::StatusOr<std::string> TokenIdsToText(
      absl::Span<const int> ids, bool /*skip_special_tokens*/) override {
    std::string out;
    for (int id : ids) {
      auto it = id_to_piece_.find(id);
      if (it != id_to_piece_.end()) out.append(it->second);
    }
    return out;
  }

  std::vector<std::string> GetTokens() const override {
    std::vector<std::string> out(kVocabSize);
    for (int i = 0; i < kVocabSize; ++i) {
      auto it = id_to_piece_.find(i);
      out[i] = it != id_to_piece_.end() ? it->second
                                        : "<u" + std::to_string(i) + ">";
    }
    return out;
  }

  int GetVocabSize() const override { return kVocabSize; }

 private:
  void Add(const std::string& t, int id) {
    vocab_[t] = id;
    id_to_piece_[id] = t;
  }
  std::unordered_map<std::string, int> vocab_;
  std::unordered_map<int, std::string> id_to_piece_;
};

bool ConstraintAcceptsText(SimpleXmlTokenizer& tokenizer,
                           Constraint& constraint, absl::string_view text) {
  auto ids = tokenizer.TextToTokenIds(text);
  if (!ids.ok()) return false;
  auto state = constraint.Start();
  for (int tok : *ids) {
    auto bm = constraint.ComputeBitmap(*state);
    if (!bm.ok() || !(*bm)->Get(tok)) return false;
    auto next = constraint.ComputeNext(*state, tok);
    if (!next.ok()) return false;
    state = std::move(*next);
  }
  auto eos_bm = constraint.ComputeBitmap(*state);
  return eos_bm.ok() && (*eos_bm)->Get(SimpleXmlTokenizer::kEosId);
}

TEST(GenericDataProcessorTest, CreateConstraintRegexXmlToolCalls) {
  SimpleXmlTokenizer tokenizer;
  proto::ToolCallConfig tool_cfg;
  tool_cfg.set_fence_start("<tool_call>");
  tool_cfg.set_fence_end("</tool_call>");
  tool_cfg.mutable_regex_syntax()->set_tool_call_regex(
      R"((?s)<function=([^>]+)>(.*?)</function>)");
  tool_cfg.mutable_regex_syntax()->set_argument_regex(
      R"((?s)<parameter=([^>]+)>\s*(.*?)\s*</parameter>)");

  GenericDataProcessorConfig cfg;
  cfg.tool_call_config = tool_cfg;
  cfg.channel_start = "<think>";
  cfg.channel_end = "</think>";

  const json tools = json::parse(R"json([
    {
      "type": "function",
      "function": {
        "name": "create_order",
        "parameters": {
          "type": "object",
          "properties": {
            "item": {"type": "string"},
            "quantity": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "postal_code": {"type": "string"}
          },
          "required": ["item", "quantity", "tags", "postal_code"]
        }
      }
    }
  ])json");

  ASSERT_OK_AND_ASSIGN(
      auto processor,
      GenericDataProcessor::Create(cfg, JsonPreface{.tools = tools}, &tokenizer,
                                   {{SimpleXmlTokenizer::kEosId}},
                                   /*enable_constrained_decoding=*/true));

  // Default (Auto) accepts both plain text and valid XML calls with thinking.
  ASSERT_OK_AND_ASSIGN(auto auto_c, processor->CreateConstraint(tools));
  ASSERT_NE(auto_c, nullptr);
  EXPECT_TRUE(ConstraintAcceptsText(tokenizer, *auto_c, "Plain answer."));
  EXPECT_TRUE(ConstraintAcceptsText(
      tokenizer, *auto_c,
      "<think>Ordering.</think>\n<tool_call>\n<function=create_order>\n"
      "<parameter=item>Mug</parameter>\n<parameter=quantity>3</parameter>\n"
      "<parameter=tags>[\"gift\"]</parameter>\n"
      "<parameter=postal_code>02139</parameter>\n</function>\n</tool_call>"));
  // Rejects wrong-case parameter name ("Tags" vs "tags").
  EXPECT_FALSE(ConstraintAcceptsText(
      tokenizer, *auto_c,
      "<tool_call><function=create_order>"
      "<parameter=item>Mug</parameter><parameter=quantity>3</parameter>"
      "<parameter=Tags>[\"gift\"]</parameter>"
      "<parameter=postal_code>02139</parameter></function></tool_call>"));

  // Required rejects plain text.
  ASSERT_OK_AND_ASSIGN(
      auto req_c,
      processor->CreateConstraint(tools, ToolChoice{ToolChoice::Required{}}));
  ASSERT_NE(req_c, nullptr);
  EXPECT_FALSE(ConstraintAcceptsText(tokenizer, *req_c, "Plain answer."));
  EXPECT_TRUE(ConstraintAcceptsText(
      tokenizer, *req_c,
      "<tool_call><function=create_order>"
      "<parameter=item>Mug</parameter><parameter=quantity>3</parameter>"
      "<parameter=tags>[\"gift\"]</parameter>"
      "<parameter=postal_code>02139</parameter></function></tool_call>"));

  // None rejects tool calls.
  ASSERT_OK_AND_ASSIGN(auto none_c, processor->CreateConstraint(
                                        tools, ToolChoice{ToolChoice::None{}}));
  ASSERT_NE(none_c, nullptr);
  EXPECT_TRUE(ConstraintAcceptsText(tokenizer, *none_c, "Plain answer."));
  EXPECT_FALSE(ConstraintAcceptsText(
      tokenizer, *none_c,
      "<tool_call><function=create_order>"
      "<parameter=item>Mug</parameter><parameter=quantity>3</parameter>"
      "<parameter=tags>[\"gift\"]</parameter>"
      "<parameter=postal_code>02139</parameter></function></tool_call>"));
}

TEST(GenericDataProcessorTest, NonXmlRegexSyntaxReturnsNullConstraint) {
  SimpleXmlTokenizer tokenizer;
  GenericDataProcessorConfig cfg;
  auto& tc = cfg.tool_call_config.emplace();
  tc.set_fence_start("<tool_call>");
  tc.set_fence_end("</tool_call>");
  // RegexSyntax with empty argument_regex (e.g. JSON args) or custom syntax
  // must not be constrained with the XML <parameter=...> grammar.
  tc.mutable_regex_syntax()->set_tool_call_regex(
      R"(call:([a-zA-Z0-9_]+)\((.*)\))");

  nlohmann::ordered_json tools = nlohmann::ordered_json::parse(R"json([
    {
      "type": "function",
      "function": {
        "name": "ping",
        "parameters": {"type": "object", "properties": {}}
      }
    }
  ])json");

  ASSERT_OK_AND_ASSIGN(
      auto processor,
      GenericDataProcessor::Create(cfg, JsonPreface{.tools = tools}, &tokenizer,
                                   {{SimpleXmlTokenizer::kEosId}},
                                   /*enable_constrained_decoding=*/true));
  ASSERT_OK_AND_ASSIGN(auto constraint, processor->CreateConstraint(tools));
  EXPECT_EQ(constraint, nullptr);
}

}  // namespace
}  // namespace litert::lm

