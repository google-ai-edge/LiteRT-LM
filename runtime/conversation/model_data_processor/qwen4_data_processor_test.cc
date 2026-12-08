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

#include "runtime/conversation/model_data_processor/qwen4_data_processor.h"

#include <filesystem>  // NOLINT
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/escaping.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "runtime/components/prompt_template.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/qwen4_data_processor_config.h"
#include "runtime/conversation/model_data_processor/test_utils.h"
#include "runtime/conversation/prompt_utils.h"
#include "runtime/engine/io_types.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // NOLINT

namespace litert::lm {
namespace {

using ::absl_testing::StatusIs;
using json = nlohmann::ordered_json;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::SizeIs;

std::string GetQwen4TemplatePath() {
  return (std::filesystem::path(::testing::SrcDir()) /
          "litert_lm/models/qwen4/chat_template.jinja")
      .string();
}

proto::ToolCallConfig CreateCanonicalQwen4ToolCallConfig() {
  proto::ToolCallConfig tool_call_config;
  tool_call_config.set_fence_start("<tool_call>");
  tool_call_config.set_fence_end("</tool_call>");
  tool_call_config.mutable_regex_syntax()->set_tool_call_regex(
      R"((?s)<function=([^>\n]+)>(.*?)</function>)");
  tool_call_config.mutable_regex_syntax()->set_argument_regex(
      R"((?s)<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>)");
  return tool_call_config;
}

TEST(Qwen4DataProcessorTest, DefaultsWithoutToolCallConfig) {
  ASSERT_OK_AND_ASSIGN(auto processor, Qwen4DataProcessor::Create());
  EXPECT_THAT(processor->CodeFenceStart(), IsEmpty());
  EXPECT_THAT(processor->CodeFenceEnd(), IsEmpty());

  const std::string rendered_prompt =
      "<|im_start|>user\nHello Qwen4!<|im_end|>\n"
      "<|im_start|>assistant\n<think>\n";
  const json messages = json::array({
      {{"role", "user"}, {"content", "Hello Qwen4!"}},
  });
  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      processor->ToInputDataVector(rendered_prompt, messages,
                                   Qwen4DataProcessorArguments{}));

  InputText expected_text(rendered_prompt);
  EXPECT_THAT(input_data, ElementsAre(HasInputText(&expected_text)));

  // Without tool_call_config, response text is returned verbatim as assistant
  // text content.
  ASSERT_OK_AND_ASSIGN(
      const Message msg,
      processor->ToMessage(Responses(TaskState::kProcessing, {"Hello back!"}),
                           Qwen4DataProcessorArguments{}));
  EXPECT_EQ(msg, json::parse(R"json({
              "role": "assistant",
              "content": [
                {
                  "type": "text",
                  "text": "Hello back!"
                }
              ]
            })json"));
}

TEST(Qwen4DataProcessorTest,
     MultimodalVisionWithCanonicalQwen4TemplateAndXmlToolCalling) {
  const std::string image_path = GetImageTestdataPath("apple.bmp");
  const std::string template_source = ReadFile(GetQwen4TemplatePath());
  PromptTemplate prompt_template(template_source);

  const json tools = json::parse(R"json([
    {
      "type": "function",
      "function": {
        "name": "crop_region",
        "parameters": {
          "type": "object",
          "properties": {
            "label": {"type": "string"},
            "box": {"type": "array"}
          }
        }
      }
    }
  ])json");

  const json messages = json::array({
      {{"role", "user"},
       {"content",
        {{{"type", "image"}, {"path", image_path}},
         {{"type", "text"}, {"text", "Crop the apple."}}}}},
  });

  Qwen4DataProcessorConfig config;
  config.patch_width = 16;
  config.patch_height = 16;
  config.max_num_patches = 256;
  config.pooling_kernel_size = 2;
  config.tool_call_config = CreateCanonicalQwen4ToolCallConfig();

  Preface preface = JsonPreface{.tools = tools};
  ASSERT_OK_AND_ASSIGN(auto processor,
                       Qwen4DataProcessor::Create(config, preface));
  EXPECT_EQ(processor->CodeFenceStart(), "<tool_call>");
  EXPECT_EQ(processor->CodeFenceEnd(), "</tool_call>");

  PromptTemplateInput tmpl_input;
  ASSERT_OK(FillPrefaceForPromptTemplateInput(preface, processor.get(),
                                              tmpl_input));
  tmpl_input.messages = messages;
  tmpl_input.add_generation_prompt = true;
  tmpl_input.extra_context = {{"add_vision_id", true}};
  ASSERT_OK_AND_ASSIGN(const std::string rendered_prompt,
                       prompt_template.Apply(tmpl_input));

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      processor->ToInputDataVector(rendered_prompt, messages,
                                   Qwen4DataProcessorArguments{}));

  ImagePreprocessParameter expected_params;
  expected_params.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 256,
      .pooling_kernel_size = 2,
      .merge_patches = true,
  });
  expected_params.SetNormalizationConfig(
      ImagePreprocessParameter::NormalizationConfig{
          .mean = {0.5f, 0.5f, 0.5f},
          .std = {0.5f, 0.5f, 0.5f},
          .rescale_factor = 1.0f / 255.0f,
      });
  auto image_preprocessor = ImagePreprocessor::Create();
  ASSERT_OK_AND_ASSIGN(
      InputImage expected_image,
      image_preprocessor->Preprocess(InputImage(ReadFile(image_path)),
                                     expected_params));

  ASSERT_EQ(input_data.size(), 3);
  EXPECT_THAT(input_data[1], HasInputImage(&expected_image));
  ASSERT_TRUE(std::holds_alternative<InputText>(input_data[0]));
  ASSERT_OK_AND_ASSIGN(absl::string_view prefix_text,
                       std::get<InputText>(input_data[0]).GetRawTextString());
  EXPECT_THAT(prefix_text, testing::EndsWith("Picture 1: <|vision_start|>"));
  ASSERT_TRUE(std::holds_alternative<InputText>(input_data[2]));
  ASSERT_OK_AND_ASSIGN(absl::string_view suffix_text,
                       std::get<InputText>(input_data[2]).GetRawTextString());
  EXPECT_EQ(suffix_text,
            "<|vision_end|>Crop the apple.<|im_end|>\n"
            "<|im_start|>assistant\n<think>");

  // Parse Qwen4 XML tool call response.
  ASSERT_OK_AND_ASSIGN(
      const Message assistant_msg,
      processor->ToMessage(
          Responses(
              TaskState::kProcessing,
              {"Let me crop that.\n\n<tool_call>\n<function=crop_region>\n"
               "<parameter=label>\n  12345\n</parameter>\n"
               "<parameter=box>\n[10, 20, 50, 60]\n</parameter>\n"
               "</function>\n</tool_call>"}),
          Qwen4DataProcessorArguments{}));
  EXPECT_EQ(assistant_msg, json::parse(R"json({
              "role": "assistant",
              "content": [
                {
                  "type": "text",
                  "text": "Let me crop that.\n\n"
                }
              ],
              "tool_calls": [
                {
                  "type": "function",
                  "function": {
                    "name": "crop_region",
                    "arguments": {
                      "label": "  12345",
                      "box": [10, 20, 50, 60]
                    }
                  }
                }
              ]
            })json"));
}

// LiteRT-LM renders multi-turn conversations incrementally: the rendering of
// the history must be a prefix of the rendering of history + new messages.
// Checks this for every `preserve_thinking` setting, across a new user turn
// and inside a tool loop.
TEST(Qwen4DataProcessorTest, MultiTurnRenderingIsPrefixStable) {
  PromptTemplate prompt_template(ReadFile(GetQwen4TemplatePath()));
  const json user1 = {
      {"role", "user"},
      {"content",
       json::array({{{"type", "text"}, {"text", "What is 6 * 7?"}}})},
  };
  const json assistant1 = {
      {"role", "assistant"},
      {"reasoning_content", "6 * 7 = 42."},
      {"content", json::array({{{"type", "text"}, {"text", "42."}}})},
  };
  const json user2 = {
      {"role", "user"},
      {"content", json::array({{{"type", "text"}, {"text", "And plus 8?"}}})},
  };
  const json tool_call_turn = {
      {"role", "assistant"},
      {"reasoning_content", "I should call the tool."},
      {"content", json::array()},
      {"tool_calls",
       json::array({{{"type", "function"},
                     {"function",
                      {{"name", "add"},
                       {"arguments", {{"a", 42}, {"b", 8}}}}}}})},
  };
  const json tool_result = {
      {"role", "tool"},
      {"content",
       json::array({{{"type", "tool_response"},
                     {"name", "add"},
                     {"response", 50}}})},
  };

  const std::vector<std::pair<json, json>> cases = {
      {json::array({user1, assistant1}), json::array({user2})},
      {json::array({user1, assistant1, user2, tool_call_turn}),
       json::array({tool_result})},
  };
  for (const json& extra_context :
       {json::object(), json{{"preserve_thinking", true}},
        json{{"preserve_thinking", false}}}) {
    for (const auto& [history, new_messages] : cases) {
      PromptTemplateInput old_input;
      old_input.messages = history;
      old_input.add_generation_prompt = false;
      old_input.extra_context = extra_context;
      ASSERT_OK_AND_ASSIGN(const std::string old_prompt,
                           prompt_template.Apply(old_input));

      PromptTemplateInput new_input = old_input;
      for (const json& message : new_messages) {
        new_input.messages.push_back(message);
      }
      new_input.add_generation_prompt = true;
      ASSERT_OK_AND_ASSIGN(const std::string new_prompt,
                           prompt_template.Apply(new_input));
      EXPECT_THAT(new_prompt, testing::StartsWith(old_prompt))
          << "extra_context=" << extra_context.dump()
          << " history=" << history.dump();
    }
  }
}

TEST(Qwen4DataProcessorTest, ParallelXmlToolCalls) {
  Preface preface = JsonPreface{.tools = json::parse(R"json([
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"},
            "days": {"type": "integer"}
          }
        }
      }
    }
  ])json")};

  Qwen4DataProcessorConfig config;
  config.tool_call_config = CreateCanonicalQwen4ToolCallConfig();
  ASSERT_OK_AND_ASSIGN(auto processor,
                       Qwen4DataProcessor::Create(config, preface));

  ASSERT_OK_AND_ASSIGN(
      const Message xml_msg,
      processor->ToMessage(
          Responses(
              TaskState::kProcessing,
              {"<tool_call>\n<function=get_weather>\n"
               "<parameter=location>\nTokyo\n</parameter>\n"
               "<parameter=days>\n3\n</parameter>\n"
               "</function>\n</tool_call>\n"
               "<tool_call>\n<function=get_weather>\n"
               "<parameter=location>\nParis\n</parameter>\n"
               "<parameter=days>\n5\n</parameter>\n"
               "</function>\n</tool_call>"}),
          Qwen4DataProcessorArguments{}));
  EXPECT_EQ(xml_msg, json::parse(R"json({
              "role": "assistant",
              "content": [
                {
                  "type": "text",
                  "text": "\n"
                }
              ],
              "tool_calls": [
                {
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "arguments": {
                      "location": "Tokyo",
                      "days": 3
                    }
                  }
                },
                {
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "arguments": {
                      "location": "Paris",
                      "days": 5
                    }
                  }
                }
              ]
            })json"));
}

TEST(Qwen4DataProcessorTest, CustomToolCallConfigAndValidation) {
  proto::ToolCallConfig custom_tool_config;
  custom_tool_config.set_fence_start("<function");
  custom_tool_config.set_fence_end("</function>");
  custom_tool_config.mutable_regex_syntax()->set_tool_call_regex(
      R"regex((?s)\s+name="([^"]+)">(.*))regex");
  custom_tool_config.mutable_regex_syntax()->set_argument_regex(
      R"regex((?s)<param\s+name="([^"]+)">(.*?)</param>)regex");

  Qwen4DataProcessorConfig config;
  config.tool_call_config = custom_tool_config;

  Preface preface = JsonPreface{.tools = json::parse(R"json([
    {"type": "function", "function": {"name": "search"}}
  ])json")};
  ASSERT_OK_AND_ASSIGN(auto processor,
                       Qwen4DataProcessor::Create(config, preface));
  EXPECT_EQ(processor->CodeFenceStart(), "<function");
  EXPECT_EQ(processor->CodeFenceEnd(), "</function>");

  ASSERT_OK_AND_ASSIGN(
      const Message msg,
      processor->ToMessage(
          Responses(
              TaskState::kProcessing,
              {R"(<function name="search"><param name="q">qwen4</param></function>)"}),
          Qwen4DataProcessorArguments{}));
  EXPECT_EQ(msg, json::parse(R"json({
              "role": "assistant",
              "tool_calls": [
                {
                  "type": "function",
                  "function": {
                    "name": "search",
                    "arguments": {
                      "q": "qwen4"
                    }
                  }
                }
              ]
            })json"));

  // Invalid ToolCallConfig fails Create().
  Qwen4DataProcessorConfig bad_config;
  proto::ToolCallConfig bad_tool_config;
  bad_tool_config.set_fence_start("<tool_call>");
  bad_tool_config.set_fence_end("</tool_call>");
  bad_tool_config.mutable_regex_syntax()->set_tool_call_regex("(");
  bad_config.tool_call_config = bad_tool_config;
  EXPECT_THAT(Qwen4DataProcessor::Create(bad_config),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // FcSyntax is not supported.
  Qwen4DataProcessorConfig fc_config;
  proto::ToolCallConfig fc_tool_config;
  fc_tool_config.set_fence_start("<tool_call>");
  fc_tool_config.set_fence_end("</tool_call>");
  fc_tool_config.mutable_fc_syntax()->set_escape_tag("<escape>");
  fc_config.tool_call_config = fc_tool_config;
  EXPECT_THAT(Qwen4DataProcessor::Create(fc_config),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

constexpr absl::string_view kVideoPrompt =
    "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>"
    "What happens?<|im_end|>\n<|im_start|>assistant\n";

Qwen4DataProcessorConfig CreateVideoQwen4Config() {
  Qwen4DataProcessorConfig config;
  config.max_num_patches = 256;
  config.temporal_patch_size = 2;
  return config;
}

json CreateVideoMessages(const json& video_item) {
  return json::array({
      {{"role", "user"},
       {"content",
        json::array(
            {video_item, {{"type", "text"}, {"text", "What happens?"}}})}},
  });
}

// Returns a base64 RGB888 frame of `width` x `height` filled with `value`.
std::string CreateRawFrameBase64(int width, int height, char value) {
  return absl::Base64Escape(std::string(width * height * 3, value));
}

// Returns the dimensions of tensor `name` of the patchified `image`.
std::vector<int> GetImageTensorDimensions(const InputImage& image,
                                          absl::string_view name) {
  auto tensor_map = image.GetPreprocessedImageTensorMap();
  EXPECT_OK(tensor_map);
  if (!tensor_map.ok()) return {};
  const auto it = (*tensor_map)->find(name);
  if (it == (*tensor_map)->end()) return {};
  auto tensor_type = it->second.TensorType();
  EXPECT_TRUE(tensor_type.HasValue());
  if (!tensor_type.HasValue()) return {};
  const auto dimensions = tensor_type->Layout().Dimensions();
  return std::vector<int>(dimensions.begin(), dimensions.end());
}

std::string GetText(const InputData& input) {
  auto text = std::get<InputText>(input).GetRawTextString();
  EXPECT_OK(text);
  return text.ok() ? std::string(*text) : "";
}

TEST(Qwen4DataProcessorTest, VideoExpandsToTimestampedFramePairs) {
  const std::string image_path = GetImageTestdataPath("apple.bmp");
  ASSERT_OK_AND_ASSIGN(auto processor,
                       Qwen4DataProcessor::Create(CreateVideoQwen4Config()));
  // Three frames are padded to four (the last frame repeats) and grouped into
  // two pairs at mean timestamps 0.25 -> "0.2" and 1.0, matching HF
  // `Qwen3VLProcessor` (`f"<{t:.1f} seconds>"`).
  const json messages = CreateVideoMessages({
      {"type", "video"},
      {"frames", json::array({{{"path", image_path}, {"timestamp", 0.0}},
                              {{"path", image_path}, {"timestamp", 0.5}},
                              {{"path", image_path}, {"timestamp", 1.0}}})},
  });

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      processor->ToInputDataVector(std::string(kVideoPrompt), messages,
                                   Qwen4DataProcessorArguments{}));

  ASSERT_EQ(input_data.size(), 8);
  EXPECT_EQ(GetText(input_data[0]), "<|im_start|>user\n");
  EXPECT_EQ(GetText(input_data[1]), "<0.2 seconds><|vision_start|>");
  EXPECT_EQ(GetText(input_data[3]), "<|vision_end|>");
  EXPECT_EQ(GetText(input_data[4]), "<1.0 seconds><|vision_start|>");
  EXPECT_EQ(GetText(input_data[6]), "<|vision_end|>");
  EXPECT_EQ(GetText(input_data[7]),
            "What happens?<|im_end|>\n<|im_start|>assistant\n");
  for (int index : {2, 5}) {
    ASSERT_TRUE(std::holds_alternative<InputImage>(input_data[index]));
    const auto& pair = std::get<InputImage>(input_data[index]);
    const std::vector<int> images_dims =
        GetImageTensorDimensions(pair, "images");
    ASSERT_THAT(images_dims, SizeIs(3));
    EXPECT_EQ(images_dims[2], 32 * 32 * 3);
    EXPECT_EQ(GetImageTensorDimensions(pair, "images_t1"), images_dims);
    EXPECT_THAT(GetImageTensorDimensions(pair, "positions_xy"),
                ElementsAre(1, images_dims[1], 2));
  }
}

TEST(Qwen4DataProcessorTest, VideoDryRunEmitsPatchPositionsPerPair) {
  const std::string image_path = GetImageTestdataPath("apple.bmp");
  ASSERT_OK_AND_ASSIGN(auto processor,
                       Qwen4DataProcessor::Create(CreateVideoQwen4Config()));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> real_inputs,
      processor->ToInputDataVector(
          std::string(kVideoPrompt),
          CreateVideoMessages(
              {{"type", "video"},
               {"frames", json::array({{{"path", image_path}},
                                       {{"path", image_path}},
                                       {{"path", image_path}}})}}),
          Qwen4DataProcessorArguments{}));
  const std::vector<int> real_positions = GetImageTensorDimensions(
      std::get<InputImage>(real_inputs[2]), "positions_xy");

  // Encoded and raw frames: a dry run must not need the `images` tensors.
  const std::string raw = CreateRawFrameBase64(64, 32, 1);
  for (const json& frame :
       {json{{"path", image_path}},
        json{{"pixels", raw}, {"width", 64}, {"height", 32}}}) {
    const json messages = CreateVideoMessages(
        {{"type", "video"}, {"frames", json::array({frame, frame, frame})}});
    ASSERT_OK_AND_ASSIGN(const std::vector<InputData> input_data,
                         processor->ToInputDataVector(
                             std::string(kVideoPrompt), messages,
                             Qwen4DataProcessorArguments{.dry_run = true}));

    // Same layout as a real run: two pairs, each one positions-only image.
    ASSERT_EQ(input_data.size(), 8) << frame.dump();
    for (int index : {2, 5}) {
      ASSERT_TRUE(std::holds_alternative<InputImage>(input_data[index]));
      const auto& pair = std::get<InputImage>(input_data[index]);
      EXPECT_THAT(GetImageTensorDimensions(pair, "positions_xy"), SizeIs(3));
    }
    if (frame.contains("path")) {
      EXPECT_EQ(GetImageTensorDimensions(std::get<InputImage>(input_data[2]),
                                         "positions_xy"),
                real_positions);
    }
  }
}

TEST(Qwen4DataProcessorTest, VideoScalesPerFrameResolutionToVideoBudget) {
  Qwen4DataProcessorConfig config = CreateVideoQwen4Config();
  config.max_num_patches = 256;
  config.video_max_num_patches = 256;
  ASSERT_OK_AND_ASSIGN(auto processor, Qwen4DataProcessor::Create(config));

  // 16 frames -> 8 pairs. With a 256-patch video budget (64 merged tokens
  // total), each pair gets at most 256 / 8 = 32 patches (8 merged tokens),
  // rather than 8 * 256 patches.
  const std::string raw = CreateRawFrameBase64(256, 256, 1);
  json frames = json::array();
  for (int i = 0; i < 16; ++i) {
    frames.push_back({{"pixels", raw}, {"width", 256}, {"height", 256}});
  }
  const json messages =
      CreateVideoMessages({{"type", "video"}, {"frames", frames}});

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      processor->ToInputDataVector(std::string(kVideoPrompt), messages,
                                   Qwen4DataProcessorArguments{}));
  int total_tokens = 0;
  int pair_count = 0;
  for (const InputData& input : input_data) {
    if (const auto* image = std::get_if<InputImage>(&input)) {
      const std::vector<int> dims =
          GetImageTensorDimensions(*image, "positions_xy");
      ASSERT_THAT(dims, SizeIs(3));
      EXPECT_LE(dims[1], 8);
      total_tokens += dims[1];
      ++pair_count;
    }
  }
  EXPECT_EQ(pair_count, 8);
  EXPECT_LE(total_tokens, 64);

  // `visual_token_budget` also caps the whole video (divided across pairs).
  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> budgeted_inputs,
      processor->ToInputDataVector(
          std::string(kVideoPrompt), messages,
          Qwen4DataProcessorArguments{.visual_token_budget = 32}));
  int budgeted_tokens = 0;
  for (const InputData& input : budgeted_inputs) {
    if (const auto* image = std::get_if<InputImage>(&input)) {
      const std::vector<int> dims =
          GetImageTensorDimensions(*image, "positions_xy");
      ASSERT_THAT(dims, SizeIs(3));
      EXPECT_LE(dims[1], 4);
      budgeted_tokens += dims[1];
    }
  }
  EXPECT_LE(budgeted_tokens, 32);
}

TEST(Qwen4DataProcessorTest, VideoFramesWithoutTimestampsUseFps) {
  ASSERT_OK_AND_ASSIGN(auto processor,
                       Qwen4DataProcessor::Create(CreateVideoQwen4Config()));
  const std::string frame = CreateRawFrameBase64(64, 32, 100);
  const json messages = CreateVideoMessages({
      {"type", "video"},
      {"fps", 4.0},
      {"frames",
       json::array({{{"pixels", frame}, {"width", 64}, {"height", 32}},
                    {{"pixels", frame}, {"width", 64}, {"height", 32}},
                    {{"pixels", frame}, {"width", 64}, {"height", 32}},
                    {{"pixels", frame}, {"width", 64}, {"height", 32}}})},
  });

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      processor->ToInputDataVector(std::string(kVideoPrompt), messages,
                                   Qwen4DataProcessorArguments{}));

  // Frames at 0, 0.25, 0.5, 0.75 s -> pairs at 0.125 -> "0.1" and 0.625 ->
  // "0.6" (round half to even, like Python's `.1f`).
  ASSERT_EQ(input_data.size(), 8);
  EXPECT_EQ(GetText(input_data[1]), "<0.1 seconds><|vision_start|>");
  EXPECT_EQ(GetText(input_data[4]), "<0.6 seconds><|vision_start|>");
  // Raw RGB frames are patchified like encoded ones (resized to fit the
  // patch budget, keeping the 2:1 aspect ratio).
  const auto& pair = std::get<InputImage>(input_data[2]);
  const std::vector<int> positions_dims =
      GetImageTensorDimensions(pair, "positions_xy");
  ASSERT_THAT(positions_dims, SizeIs(3));
  EXPECT_GT(positions_dims[1], 0);
  EXPECT_EQ(GetImageTensorDimensions(pair, "images_t1"),
            GetImageTensorDimensions(pair, "images"));
}

TEST(Qwen4DataProcessorTest, VideoRejectsFramesOfDifferentSizes) {
  ASSERT_OK_AND_ASSIGN(auto processor,
                       Qwen4DataProcessor::Create(CreateVideoQwen4Config()));
  const json messages = CreateVideoMessages({
      {"type", "video"},
      {"frames", json::array({{{"pixels", CreateRawFrameBase64(64, 32, 1)},
                               {"width", 64},
                               {"height", 32}},
                              {{"pixels", CreateRawFrameBase64(64, 64, 1)},
                               {"width", 64},
                               {"height", 64}}})},
  });
  EXPECT_THAT(processor->ToInputDataVector(std::string(kVideoPrompt), messages,
                                           Qwen4DataProcessorArguments{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Qwen4DataProcessorTest, VideoRejectsMalformedItems) {
  ASSERT_OK_AND_ASSIGN(auto processor,
                       Qwen4DataProcessor::Create(CreateVideoQwen4Config()));
  for (const json& video_item : {
           json{{"type", "video"}},
           json{{"type", "video"}, {"frames", json::array()}},
           json{{"type", "video"},
                {"fps", 0},
                {"frames",
                 json::array(
                     {{{"pixels", "AAAA"}, {"width", 1}, {"height", 1}}})}},
           json{{"type", "video"},
                {"frames", json::array({{{"pixels", "AAAA"}}})}},
       }) {
    EXPECT_THAT(processor->ToInputDataVector(std::string(kVideoPrompt),
                                             CreateVideoMessages(video_item),
                                             Qwen4DataProcessorArguments{}),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << video_item.dump();
  }
}

TEST(Qwen4DataProcessorTest, VideoRequiresTemporalEncoderInputs) {
  // The default config (`temporal_patch_size = 1`) is a single-frame encoder.
  ASSERT_OK_AND_ASSIGN(auto processor, Qwen4DataProcessor::Create());
  const json messages = CreateVideoMessages({
      {"type", "video"},
      {"frames", json::array({{{"pixels", CreateRawFrameBase64(32, 32, 1)},
                               {"width", 32},
                               {"height", 32}}})},
  });
  EXPECT_THAT(processor->ToInputDataVector(std::string(kVideoPrompt), messages,
                                           Qwen4DataProcessorArguments{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(Qwen4DataProcessorTest, VideoCountMustMatchPlaceholders) {
  ASSERT_OK_AND_ASSIGN(auto processor,
                       Qwen4DataProcessor::Create(CreateVideoQwen4Config()));
  const json messages = CreateVideoMessages({
      {"type", "video"},
      {"frames", json::array({{{"pixels", CreateRawFrameBase64(32, 32, 1)},
                               {"width", 32},
                               {"height", 32}}})},
  });
  EXPECT_THAT(processor->ToInputDataVector(
                  "<|im_start|>user\nWhat happens?<|im_end|>\n", messages,
                  Qwen4DataProcessorArguments{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Qwen4DataProcessorTest, StillImageRepeatsFrameForTemporalEncoder) {
  const std::string image_path = GetImageTestdataPath("apple.bmp");
  const json messages = json::array({
      {{"role", "user"},
       {"content", json::array({{{"type", "image"}, {"path", image_path}},
                                {{"type", "text"}, {"text", "What is it?"}}})}},
  });
  const std::string prompt =
      "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
      "What is it?<|im_end|>\n";

  // Single-frame encoder: no `images_t1`.
  ASSERT_OK_AND_ASSIGN(auto single_frame, Qwen4DataProcessor::Create());
  ASSERT_OK_AND_ASSIGN(const std::vector<InputData> single_frame_inputs,
                       single_frame->ToInputDataVector(
                           prompt, messages, Qwen4DataProcessorArguments{}));
  ASSERT_EQ(single_frame_inputs.size(), 3);
  EXPECT_THAT(GetImageTensorDimensions(
                  std::get<InputImage>(single_frame_inputs[1]), "images_t1"),
              IsEmpty());

  // Two-frame encoder: `images_t1` repeats `images`.
  ASSERT_OK_AND_ASSIGN(auto temporal,
                       Qwen4DataProcessor::Create(CreateVideoQwen4Config()));
  ASSERT_OK_AND_ASSIGN(const std::vector<InputData> temporal_inputs,
                       temporal->ToInputDataVector(
                           prompt, messages, Qwen4DataProcessorArguments{}));
  ASSERT_EQ(temporal_inputs.size(), 3);
  const auto& image = std::get<InputImage>(temporal_inputs[1]);
  ASSERT_OK_AND_ASSIGN(const auto* tensor_map,
                       image.GetPreprocessedImageTensorMap());
  ASSERT_TRUE(tensor_map->contains("images_t1"));
  auto images = CopyFromTensorBuffer<float>(tensor_map->at("images"));
  auto images_t1 = CopyFromTensorBuffer<float>(tensor_map->at("images_t1"));
  ASSERT_TRUE(images.HasValue());
  ASSERT_TRUE(images_t1.HasValue());
  EXPECT_EQ(*images, *images_t1);
}

}  // namespace
}  // namespace litert::lm
