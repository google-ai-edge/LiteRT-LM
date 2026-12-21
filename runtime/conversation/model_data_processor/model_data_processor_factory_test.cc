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

#include "runtime/conversation/model_data_processor/model_data_processor_factory.h"

#include <cstddef>
#include <filesystem>  // NOLINT
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl  // IWYU pragma: keep
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/config_registry.h"
#include "runtime/conversation/model_data_processor/fastvlm_data_processor_config.h"
#include "runtime/conversation/model_data_processor/function_gemma_data_processor_config.h"
#include "runtime/conversation/model_data_processor/gemma3_data_processor_config.h"
#include "runtime/conversation/model_data_processor/gemma4_data_processor_config.h"
#include "runtime/conversation/model_data_processor/generic_data_processor_config.h"
#include "runtime/conversation/model_data_processor/lfm2_data_processor_config.h"
#include "runtime/conversation/model_data_processor/model_data_processor.h"
#include "runtime/conversation/model_data_processor/model_data_processor_factory_common.h"
#include "runtime/conversation/model_data_processor/qwen3_data_processor_config.h"
#include "runtime/conversation/model_data_processor/qwen4_data_processor_config.h"
#include "runtime/engine/io_types.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::absl_testing::StatusIs;
using ::testing::Not;

constexpr char kTestdataDir[] =
    "litert_lm/runtime/components/testdata/";

class ModelDataProcessorFactoryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto tokenizer = SentencePieceTokenizer::CreateFromFile(
        (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
         "sentencepiece.model")
            .string());
    ASSERT_OK(tokenizer);
    tokenizer_ = std::move(*tokenizer);
  }

  std::unique_ptr<Tokenizer> tokenizer_;
};

TEST_F(ModelDataProcessorFactoryTest, CreateGenericModelDataProcessor) {
  proto::LlmModelType llm_model_type;
  llm_model_type.mutable_generic_model();
  ASSERT_OK_AND_ASSIGN(
      auto config, CreateDataProcessorConfigFromLlmModelType(llm_model_type));
  ASSERT_TRUE(std::holds_alternative<GenericDataProcessorConfig>(config));
  ASSERT_OK_AND_ASSIGN(auto processor, CreateModelDataProcessor(config));
  EXPECT_OK(processor->ToInputDataVector("test prompt", {},
                                         GenericDataProcessorArguments()));
  EXPECT_THAT(processor->ToInputDataVector("test prompt", {},
                                           Gemma3DataProcessorArguments()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_OK(
      processor->ToMessage(Responses(TaskState::kProcessing, {"test response"}),
                           GenericDataProcessorArguments()));

  EXPECT_THAT(processor->ToInputDataVector("test prompt", {},
                                           Gemma3DataProcessorArguments()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(ModelDataProcessorFactoryTest,
       CreateGenericModelDataProcessorWithFcToolCallConfig) {
  proto::LlmModelType llm_model_type;
  llm_model_type.mutable_generic_model();
  proto::ToolCallConfig tool_call_config;
  tool_call_config.set_fence_start("<|tool_call>");
  tool_call_config.set_fence_end("<tool_call|>");
  tool_call_config.mutable_fc_syntax()->set_escape_tag("<|\"|>");

  ASSERT_OK_AND_ASSIGN(auto config, CreateDataProcessorConfigFromLlmModelType(
                                        llm_model_type, tool_call_config));
  ASSERT_TRUE(std::holds_alternative<GenericDataProcessorConfig>(config));
  const auto& generic_config = std::get<GenericDataProcessorConfig>(config);
  ASSERT_TRUE(generic_config.tool_call_config.has_value());
  EXPECT_EQ(generic_config.tool_call_config->fc_syntax().escape_tag(),
            "<|\"|>");
}

TEST_F(ModelDataProcessorFactoryTest,
       CreateGenericModelDataProcessorWithToolCallConfig) {
  proto::LlmModelType llm_model_type;
  llm_model_type.mutable_generic_model();
  proto::ToolCallConfig tool_call_config;
  tool_call_config.set_fence_start("<tool_call>");
  tool_call_config.set_fence_end("</tool_call>");
  tool_call_config.mutable_regex_syntax()->set_tool_call_regex(
      R"((?s)<function=([^>]+)>(.*?)</function>)");
  tool_call_config.mutable_regex_syntax()->set_argument_regex(
      R"((?s)<parameter=([^>]+)>\s*(.*?)\s*</parameter>)");

  ASSERT_OK_AND_ASSIGN(auto config, CreateDataProcessorConfigFromLlmModelType(
                                        llm_model_type, tool_call_config));
  ASSERT_TRUE(std::holds_alternative<GenericDataProcessorConfig>(config));
  const auto& generic_config = std::get<GenericDataProcessorConfig>(config);
  ASSERT_TRUE(generic_config.tool_call_config.has_value());
  EXPECT_EQ(generic_config.tool_call_config->fence_start(), "<tool_call>");
  EXPECT_EQ(generic_config.tool_call_config->fence_end(), "</tool_call>");
  EXPECT_TRUE(generic_config.tool_call_config->has_regex_syntax());
  EXPECT_EQ(generic_config.tool_call_config->regex_syntax().tool_call_regex(),
            R"((?s)<function=([^>]+)>(.*?)</function>)");
  EXPECT_EQ(generic_config.tool_call_config->regex_syntax().argument_regex(),
            R"((?s)<parameter=([^>]+)>\s*(.*?)\s*</parameter>)");

  Preface preface = JsonPreface{
      .tools = nlohmann::ordered_json::parse(
          R"json([{"type": "function", "function": {"name": "get_weather"}}])json")};
  ASSERT_OK_AND_ASSIGN(auto processor,
                       CreateModelDataProcessor(config, preface));
  ASSERT_OK_AND_ASSIGN(
      const Message message,
      processor->ToMessage(
          Responses(
              TaskState::kProcessing,
              {"<tool_call>\n<function=get_weather>\n<parameter=location>\n"
               "Paris\n</parameter>\n</function>\n</tool_call>"}),
          GenericDataProcessorArguments()));
  EXPECT_EQ(message, nlohmann::ordered_json::parse(R"json({
              "role": "assistant",
              "tool_calls": [
                {
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "arguments": {
                      "location": "Paris"
                    }
                  }
                }
              ]
            })json"));
}

TEST_F(ModelDataProcessorFactoryTest, ToolCallConfigValidation) {
  proto::ToolCallConfig valid_tool_call_config;
  valid_tool_call_config.set_fence_start("<tool_call>");
  valid_tool_call_config.set_fence_end("</tool_call>");
  valid_tool_call_config.mutable_regex_syntax()->set_tool_call_regex(
      R"((?s)<function=([^>]+)>(.*?)</function>)");

  // Rejects tool_call_config on non-generic_model.
  proto::LlmModelType gemma3_model_type;
  gemma3_model_type.mutable_gemma3();
  EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(gemma3_model_type,
                                                        valid_tool_call_config),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Rejects invalid tool_call_config on generic_model.
  proto::LlmModelType generic_model_type;
  generic_model_type.mutable_generic_model();
  proto::ToolCallConfig invalid_tool_call_config;
  invalid_tool_call_config.set_fence_start("<tool_call>");
  invalid_tool_call_config.set_fence_end("</tool_call>");
  EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(
                  generic_model_type, invalid_tool_call_config),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(ModelDataProcessorFactoryTest,
       CreateGenericModelDataProcessorWithJsonToolCallAndTextContentConfig) {
  proto::LlmModelType llm_model_type;
  llm_model_type.mutable_generic_model();

  proto::ToolCallConfig tool_call_config;
  tool_call_config.set_fence_start("<|message_model|>");
  tool_call_config.set_fence_end("<|end_message|>");
  tool_call_config.mutable_json_syntax()->set_payload_marker(
      "<|content_invoke_tool_json|>");

  proto::TextContentConfig text_content_config;
  text_content_config.set_start("<|message_model|><|content_text|>");
  text_content_config.set_end("<|end_message|>");

  ASSERT_OK_AND_ASSIGN(
      auto config,
      CreateDataProcessorConfigFromLlmModelType(
          llm_model_type, tool_call_config, /*channels=*/{},
          text_content_config));
  ASSERT_TRUE(std::holds_alternative<GenericDataProcessorConfig>(config));
  const auto& generic_config = std::get<GenericDataProcessorConfig>(config);
  ASSERT_TRUE(generic_config.tool_call_config.has_value());
  EXPECT_EQ(generic_config.tool_call_config->json_syntax().payload_marker(),
            "<|content_invoke_tool_json|>");
  ASSERT_TRUE(generic_config.text_content_config.has_value());
  EXPECT_EQ(generic_config.text_content_config->start(),
            "<|message_model|><|content_text|>");
  EXPECT_EQ(generic_config.text_content_config->end(), "<|end_message|>");

  // Rejects text_content_config on non-generic_model.
  proto::LlmModelType gemma3_model_type;
  gemma3_model_type.mutable_gemma3();
  EXPECT_THAT(
      CreateDataProcessorConfigFromLlmModelType(
          gemma3_model_type, /*tool_call_config=*/std::nullopt,
          /*channels=*/{}, text_content_config),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // Rejects invalid text_content_config on generic_model.
  proto::TextContentConfig invalid_text_config;
  invalid_text_config.set_start("<|message_model|><|content_text|>");
  EXPECT_THAT(
      CreateDataProcessorConfigFromLlmModelType(
          llm_model_type, /*tool_call_config=*/std::nullopt,
          /*channels=*/{}, invalid_text_config),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // Rejects identical text_content_config.start and
  // tool_call_config.fence_start.
  proto::TextContentConfig colliding_text_config;
  colliding_text_config.set_start("<|message_model|>");
  colliding_text_config.set_end("<|end_message|>");
  EXPECT_THAT(
      CreateDataProcessorConfigFromLlmModelType(
          llm_model_type, tool_call_config, /*channels=*/{},
          colliding_text_config),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(ModelDataProcessorFactoryTest,
       CreateGenericModelDataProcessorMultimodal) {
  proto::LlmModelType llm_model_type;
  auto* generic_model = llm_model_type.mutable_generic_model();
  generic_model->set_image_enabled(true);
  generic_model->set_audio_enabled(true);
  generic_model->set_image_tensor_height(224);
  generic_model->set_image_tensor_width(128);
  generic_model->set_audio_sample_rate_hz(16000);
  generic_model->set_audio_fft_padding_type(proto::FFT_PADDING_TYPE_CENTER);

  ASSERT_OK_AND_ASSIGN(
      auto config, CreateDataProcessorConfigFromLlmModelType(llm_model_type));
  ASSERT_TRUE(std::holds_alternative<GenericDataProcessorConfig>(config));

  const auto& generic_config = std::get<GenericDataProcessorConfig>(config);
  ASSERT_TRUE(generic_config.multimodal.has_value());
  EXPECT_TRUE(generic_config.multimodal->image_enabled);
  EXPECT_TRUE(generic_config.multimodal->audio_enabled);

  // Check target dimensions are set correctly.
  const auto& dims = generic_config.multimodal->image_preprocess_parameter
                         .GetTargetDimensions();
  ASSERT_GE(dims.size(), 3);
  EXPECT_EQ(dims[1], 224);
  EXPECT_EQ(dims[2], 128);

  // Check audio config fft padding type is set correctly.
  EXPECT_EQ(
      generic_config.multimodal->audio_preprocessor_config.GetFftPaddingType(),
      AudioPreprocessorConfig::FftPaddingType::kCenter);

  ASSERT_OK_AND_ASSIGN(auto processor, CreateModelDataProcessor(config));
  EXPECT_NE(processor, nullptr);
}

TEST_F(ModelDataProcessorFactoryTest,
       CreateGenericModelDataProcessorPatchifyAndNormalization) {
  proto::LlmModelType llm_model_type;
  auto* generic_model = llm_model_type.mutable_generic_model();
  generic_model->set_image_enabled(true);
  generic_model->set_delimiter_regex(R"((<\|unused_200054\|>))");
  generic_model->set_image_token_regex(R"((<\|unused_200054\|>))");
  generic_model->set_patch_width(20);
  generic_model->set_patch_height(20);
  generic_model->set_max_num_patches(2304);
  generic_model->set_pooling_kernel_size(2);
  generic_model->set_merge_patches(true);
  auto* norm_proto = generic_model->mutable_normalization_config();
  for (int i = 0; i < 3; ++i) {
    norm_proto->add_mean(0.5f);
    norm_proto->add_std(0.5f);
  }
  norm_proto->set_rescale_factor(1.0f / 255.0f);

  ASSERT_OK_AND_ASSIGN(
      auto config, CreateDataProcessorConfigFromLlmModelType(llm_model_type));
  ASSERT_TRUE(std::holds_alternative<GenericDataProcessorConfig>(config));

  const auto& generic_config = std::get<GenericDataProcessorConfig>(config);
  ASSERT_TRUE(generic_config.multimodal.has_value());
  const auto& img_params =
      generic_config.multimodal->image_preprocess_parameter;
  // Unset image_tensor_height/width must leave TargetDimensions empty so
  // aspect-ratio-preserving patchify resize runs.
  EXPECT_TRUE(img_params.GetTargetDimensions().empty());

  ASSERT_TRUE(img_params.GetPatchifyConfig().has_value());
  const auto& patchify = *img_params.GetPatchifyConfig();
  EXPECT_EQ(patchify.patch_width, 20);
  EXPECT_EQ(patchify.patch_height, 20);
  EXPECT_EQ(patchify.max_num_patches, 2304);
  EXPECT_EQ(patchify.pooling_kernel_size, 2);
  // Defaults to true when emit_positions is unset.
  EXPECT_TRUE(patchify.emit_positions);
  EXPECT_TRUE(patchify.merge_patches);

  ASSERT_TRUE(img_params.GetNormalizationConfig().has_value());
  const auto& norm = *img_params.GetNormalizationConfig();
  EXPECT_THAT(norm.mean, testing::ElementsAre(0.5f, 0.5f, 0.5f));
  EXPECT_THAT(norm.std, testing::ElementsAre(0.5f, 0.5f, 0.5f));
  EXPECT_FLOAT_EQ(norm.rescale_factor, 1.0f / 255.0f);

  // Explicit emit_positions=false is respected.
  generic_model->set_emit_positions(false);
  ASSERT_OK_AND_ASSIGN(
      auto config_no_pos,
      CreateDataProcessorConfigFromLlmModelType(llm_model_type));
  const auto& generic_no_pos =
      std::get<GenericDataProcessorConfig>(config_no_pos);
  ASSERT_TRUE(generic_no_pos.multimodal.has_value());
  ASSERT_TRUE(generic_no_pos.multimodal->image_preprocess_parameter
                  .GetPatchifyConfig()
                  .has_value());
  EXPECT_FALSE(generic_no_pos.multimodal->image_preprocess_parameter
                   .GetPatchifyConfig()
                   ->emit_positions);
}

TEST_F(ModelDataProcessorFactoryTest,
       GenericModelPatchifyAndNormalizationValidation) {
  auto make_valid = []() {
    proto::LlmModelType llm_model_type;
    auto* gm = llm_model_type.mutable_generic_model();
    gm->set_image_enabled(true);
    gm->set_patch_width(16);
    gm->set_patch_height(16);
    gm->set_max_num_patches(256);
    return llm_model_type;
  };

  // Unset pooling_kernel_size defaults to 1.
  {
    auto model_type = make_valid();
    ASSERT_OK_AND_ASSIGN(auto config,
                         CreateDataProcessorConfigFromLlmModelType(model_type));
    const auto& gm_cfg = std::get<GenericDataProcessorConfig>(config);
    ASSERT_TRUE(gm_cfg.multimodal.has_value());
    ASSERT_TRUE(
        gm_cfg.multimodal->image_preprocess_parameter.GetPatchifyConfig()
            .has_value());
    EXPECT_EQ(gm_cfg.multimodal->image_preprocess_parameter.GetPatchifyConfig()
                  ->pooling_kernel_size,
              1);
  }

  // Non-positive patchify parameters are rejected.
  {
    auto model_type = make_valid();
    model_type.mutable_generic_model()->set_pooling_kernel_size(0);
    EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(model_type),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto model_type = make_valid();
    model_type.mutable_generic_model()->set_max_num_patches(-1);
    EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(model_type),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto model_type = make_valid();
    model_type.mutable_generic_model()->set_patch_width(0);
    EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(model_type),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Overflowing patchify parameters are rejected.
  {
    auto model_type = make_valid();
    model_type.mutable_generic_model()->set_pooling_kernel_size(65536);
    EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(model_type),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto model_type = make_valid();
    auto* gm = model_type.mutable_generic_model();
    gm->set_patch_width(50000);
    gm->set_patch_height(50000);
    EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(model_type),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // Overflowing 3-channel model_patch_dim (37838 * 37838 * 3 > INT_MAX) is
  // rejected even when patch_width * patch_height <= INT_MAX.
  {
    auto model_type = make_valid();
    auto* gm = model_type.mutable_generic_model();
    gm->set_patch_width(37838);
    gm->set_patch_height(37838);
    gm->set_max_num_patches(1);
    gm->set_pooling_kernel_size(1);
    EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(model_type),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto model_type = make_valid();
    auto* gm = model_type.mutable_generic_model();
    gm->set_patch_width(18919);
    gm->set_patch_height(18919);
    gm->set_max_num_patches(4);
    gm->set_pooling_kernel_size(2);
    gm->set_merge_patches(true);
    EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(model_type),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Partial normalization config fills neutral 3-channel defaults.
  {
    auto model_type = make_valid();
    model_type.mutable_generic_model()
        ->mutable_normalization_config()
        ->set_rescale_factor(1.0f / 255.0f);
    ASSERT_OK_AND_ASSIGN(auto config,
                         CreateDataProcessorConfigFromLlmModelType(model_type));
    const auto& gm_cfg = std::get<GenericDataProcessorConfig>(config);
    ASSERT_TRUE(gm_cfg.multimodal.has_value());
    ASSERT_TRUE(
        gm_cfg.multimodal->image_preprocess_parameter.GetNormalizationConfig()
            .has_value());
    const auto& norm =
        *gm_cfg.multimodal->image_preprocess_parameter.GetNormalizationConfig();
    EXPECT_THAT(norm.mean, testing::ElementsAre(0.0f, 0.0f, 0.0f));
    EXPECT_THAT(norm.std, testing::ElementsAre(1.0f, 1.0f, 1.0f));
    EXPECT_FLOAT_EQ(norm.rescale_factor, 1.0f / 255.0f);
  }

  // Wrong channel counts, zero std, and non-finite values are rejected.
  {
    auto model_type = make_valid();
    model_type.mutable_generic_model()
        ->mutable_normalization_config()
        ->add_mean(0.5f);
    EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(model_type),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto model_type = make_valid();
    model_type.mutable_generic_model()->mutable_normalization_config()->add_std(
        1.0f);
    EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(model_type),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto model_type = make_valid();
    auto* norm =
        model_type.mutable_generic_model()->mutable_normalization_config();
    norm->add_std(1.0f);
    norm->add_std(0.0f);
    norm->add_std(1.0f);
    EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(model_type),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto model_type = make_valid();
    model_type.mutable_generic_model()
        ->mutable_normalization_config()
        ->set_rescale_factor(std::numeric_limits<float>::infinity());
    EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(model_type),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto model_type = make_valid();
    auto* norm =
        model_type.mutable_generic_model()->mutable_normalization_config();
    norm->add_mean(std::numeric_limits<float>::quiet_NaN());
    norm->add_mean(0.0f);
    norm->add_mean(0.0f);
    EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(model_type),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST_F(ModelDataProcessorFactoryTest, CreateGemma3DataProcessor) {
  proto::LlmModelType llm_model_type;
  llm_model_type.mutable_gemma3n();
  ASSERT_OK_AND_ASSIGN(
      auto config, CreateDataProcessorConfigFromLlmModelType(llm_model_type));
  ASSERT_TRUE(std::holds_alternative<Gemma3DataProcessorConfig>(config));
  ASSERT_OK_AND_ASSIGN(
      auto processor,
      CreateModelDataProcessor(
          config,
          JsonPreface{
              .messages = {{{"role", "system"},
                            {"content", "You are a helpful assistant."}}}}));
  EXPECT_OK(processor->ToInputDataVector("test prompt", {},
                                         Gemma3DataProcessorArguments()));
  EXPECT_THAT(processor->ToInputDataVector("test prompt", {},
                                           GenericDataProcessorArguments()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_OK(
      processor->ToMessage(Responses(TaskState::kProcessing, {"test response"}),
                           Gemma3DataProcessorArguments()));
  EXPECT_THAT(processor->ToInputDataVector("test prompt", {},
                                           GenericDataProcessorArguments()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  llm_model_type.mutable_gemma3();
  ASSERT_OK_AND_ASSIGN(
      config, CreateDataProcessorConfigFromLlmModelType(llm_model_type));
  ASSERT_TRUE(std::holds_alternative<Gemma3DataProcessorConfig>(config));
  ASSERT_OK_AND_ASSIGN(processor, CreateModelDataProcessor(config));
  EXPECT_OK(processor->ToInputDataVector("test prompt", {},
                                         Gemma3DataProcessorArguments()));
}

TEST_F(ModelDataProcessorFactoryTest,
       CreateGemma3DataProcessorWithConstrainedDecoding) {
  auto tokenizer = SentencePieceTokenizer::CreateFromFile(
      (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
       "gemma3_sentencepiece.model")
          .string());
  ASSERT_OK(tokenizer);

  proto::LlmModelType llm_model_type;
  llm_model_type.mutable_gemma3n();
  ASSERT_OK_AND_ASSIGN(
      auto config, CreateDataProcessorConfigFromLlmModelType(llm_model_type));
  ASSERT_TRUE(std::holds_alternative<Gemma3DataProcessorConfig>(config));
  ASSERT_OK_AND_ASSIGN(
      auto processor,
      CreateModelDataProcessor(config, /*preface=*/std::nullopt,
                               (*tokenizer).get(), {},
                               /*enable_constrained_decoding=*/true));
  EXPECT_OK(processor->ToInputDataVector("test prompt", {},
                                         Gemma3DataProcessorArguments()));
}

TEST_F(ModelDataProcessorFactoryTest, CreateQwen3ModelDataProcessor) {
  proto::LlmModelType llm_model_type;
  llm_model_type.mutable_qwen3();
  ASSERT_OK_AND_ASSIGN(
      auto config, CreateDataProcessorConfigFromLlmModelType(llm_model_type));
  ASSERT_TRUE(std::holds_alternative<Qwen3DataProcessorConfig>(config));
  ASSERT_OK_AND_ASSIGN(auto processor, CreateModelDataProcessor(config));
  EXPECT_OK(processor->ToInputDataVector("test prompt", {},
                                         Qwen3DataProcessorArguments()));
  EXPECT_THAT(processor->ToInputDataVector("test prompt", {},
                                           Gemma3DataProcessorArguments()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_OK(
      processor->ToMessage(Responses(TaskState::kProcessing, {"test response"}),
                           Qwen3DataProcessorArguments()));

  EXPECT_THAT(processor->ToInputDataVector("test prompt", {},
                                           Gemma3DataProcessorArguments()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(ModelDataProcessorFactoryTest, CreateFunctionGemmaDataProcessor) {
  auto tokenizer = SentencePieceTokenizer::CreateFromFile(
      (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
       "function_gemma_sentencepiece.model")
          .string());
  ASSERT_OK(tokenizer);

  proto::LlmModelType llm_model_type;
  auto* function_gemma = llm_model_type.mutable_function_gemma();
  function_gemma->set_open_quote("<<");
  function_gemma->set_close_quote(">>");
  function_gemma->set_function_response_start("<resp>");
  ASSERT_OK_AND_ASSIGN(
      auto config, CreateDataProcessorConfigFromLlmModelType(llm_model_type));
  ASSERT_TRUE(std::holds_alternative<FunctionGemmaDataProcessorConfig>(config));
  const auto& fg_config = std::get<FunctionGemmaDataProcessorConfig>(config);
  EXPECT_EQ(fg_config.open_quote, "<<");
  EXPECT_EQ(fg_config.close_quote, ">>");
  EXPECT_EQ(fg_config.function_response_start, "<resp>");
  ASSERT_OK_AND_ASSIGN(
      auto processor,
      CreateModelDataProcessor(config, /*preface=*/std::nullopt,
                               (*tokenizer).get(), /*stop_token_ids=*/{},
                               /*enable_constrained_decoding=*/true));
  EXPECT_OK(processor->ToInputDataVector(
      "test prompt", {}, FunctionGemmaDataProcessorArguments()));
  EXPECT_THAT(processor->ToInputDataVector("test prompt", {},
                                           GenericDataProcessorArguments()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(ModelDataProcessorFactoryTest, CreateGemma4DataProcessor) {
  auto tokenizer = SentencePieceTokenizer::CreateFromFile(
      (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
       "gemma3_sentencepiece.model")
          .string());
  ASSERT_OK(tokenizer);

  proto::LlmModelType llm_model_type;
  llm_model_type.mutable_gemma4();
  ASSERT_OK_AND_ASSIGN(
      auto config, CreateDataProcessorConfigFromLlmModelType(llm_model_type));
  ASSERT_TRUE(std::holds_alternative<Gemma4DataProcessorConfig>(config));
  ASSERT_OK_AND_ASSIGN(
      auto processor,
      CreateModelDataProcessor(config, /*preface=*/std::nullopt,
                               (*tokenizer).get(), {},
                               /*enable_constrained_decoding=*/false));
  EXPECT_OK(processor->ToInputDataVector("test prompt", {},
                                         Gemma4DataProcessorArguments()));
  EXPECT_THAT(processor->ToInputDataVector("test prompt", {},
                                           GenericDataProcessorArguments()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Ensure the config from the proto will override the default values.
  llm_model_type.mutable_gemma4()->set_max_num_patches(1280);
  llm_model_type.mutable_gemma4()->set_patch_width(8);
  llm_model_type.mutable_gemma4()->set_patch_height(8);

  ASSERT_OK_AND_ASSIGN(
      auto config2, CreateDataProcessorConfigFromLlmModelType(llm_model_type));
  ASSERT_TRUE(std::holds_alternative<Gemma4DataProcessorConfig>(config2));
  auto gemma4_config = std::get<Gemma4DataProcessorConfig>(config2);
  EXPECT_EQ(gemma4_config.max_num_patches, 1280);
  EXPECT_EQ(gemma4_config.patch_width, 8);
  EXPECT_EQ(gemma4_config.patch_height, 8);
  // Without channels, the tool call constraints don't accept a channel.
  EXPECT_THAT(gemma4_config.channel_start, testing::IsEmpty());
  EXPECT_THAT(gemma4_config.channel_end, testing::IsEmpty());
}

// The channel that the model may open at the start of its turn comes from the
// channels, e.g. in the model metadata. The first one is the thinking channel.
TEST_F(ModelDataProcessorFactoryTest, CreateGemma4DataProcessorConfigChannels) {
  proto::LlmModelType llm_model_type;
  llm_model_type.mutable_gemma4();
  const std::vector<Channel> channels = {
      {.channel_name = "thought",
       .start = "<|channel>thought\n",
       .end = "<channel|>"},
      {.channel_name = "other", .start = "<other>", .end = "</other>"}};
  ASSERT_OK_AND_ASSIGN(auto config,
                       CreateDataProcessorConfigFromLlmModelType(
                           llm_model_type, /*tool_call_config=*/std::nullopt,
                           channels));
  ASSERT_TRUE(std::holds_alternative<Gemma4DataProcessorConfig>(config));
  const auto& gemma4_config = std::get<Gemma4DataProcessorConfig>(config);
  EXPECT_EQ(gemma4_config.channel_start, "<|channel>thought\n");
  EXPECT_EQ(gemma4_config.channel_end, "<channel|>");
}

TEST_F(ModelDataProcessorFactoryTest, CreateFastVlmDataProcessor) {
  proto::LlmModelType llm_model_type;
  llm_model_type.mutable_fast_vlm();
  ASSERT_OK_AND_ASSIGN(
      auto config, CreateDataProcessorConfigFromLlmModelType(llm_model_type));
  ASSERT_TRUE(std::holds_alternative<FastVlmDataProcessorConfig>(config));
  ASSERT_OK_AND_ASSIGN(auto processor, CreateModelDataProcessor(config));
  EXPECT_OK(processor->ToInputDataVector("test prompt", {},
                                         FastVlmDataProcessorArguments()));
  EXPECT_THAT(processor->ToInputDataVector("test prompt", {},
                                           GenericDataProcessorArguments()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_OK(
      processor->ToMessage(Responses(TaskState::kProcessing, {"test response"}),
                           FastVlmDataProcessorArguments()));

  auto fastvlm_config = std::get<FastVlmDataProcessorConfig>(config);
  EXPECT_EQ(fastvlm_config.image_tensor_height, 1024);
  EXPECT_EQ(fastvlm_config.image_tensor_width, 1024);
}

TEST_F(ModelDataProcessorFactoryTest, CreateLfm2DataProcessor) {
  proto::LlmModelType llm_model_type;
  llm_model_type.mutable_lfm2();
  ASSERT_OK_AND_ASSIGN(
      auto config, CreateDataProcessorConfigFromLlmModelType(llm_model_type));
  ASSERT_TRUE(std::holds_alternative<Lfm2DataProcessorConfig>(config));
  ASSERT_OK_AND_ASSIGN(auto processor, CreateModelDataProcessor(config));
  EXPECT_OK(processor->ToInputDataVector("test prompt", {},
                                         Lfm2DataProcessorArguments()));
  EXPECT_THAT(processor->ToInputDataVector("test prompt", {},
                                           GenericDataProcessorArguments()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_OK(
      processor->ToMessage(Responses(TaskState::kProcessing, {"test response"}),
                           Lfm2DataProcessorArguments()));

  auto lfm2_config = std::get<Lfm2DataProcessorConfig>(config);
  EXPECT_EQ(lfm2_config.patch_width, 16);
  EXPECT_EQ(lfm2_config.patch_height, 16);
}

TEST_F(ModelDataProcessorFactoryTest,
       UnregisteredProcessorReturnsUnimplemented) {
  ModelDataProcessorRegistry empty_registry;
  DataProcessorConfig config = GenericDataProcessorConfig();
  EXPECT_THAT(empty_registry.Create(config, /*preface=*/std::nullopt,
                                    /*tokenizer=*/nullptr,
                                    /*stop_token_ids=*/{},
                                    /*enable_constrained_decoding=*/false),
              StatusIs(absl::StatusCode::kUnimplemented));

  ASSERT_OK(CreateModelDataProcessor(config));
  struct DummyGenericDataProcessor {
    static absl::StatusOr<std::unique_ptr<ModelDataProcessor>> Create(
        const GenericDataProcessorConfig&) {
      return absl::UnimplementedError("dummy");
    }
  };
  // Duplicate registration for the same ConfigT should return false and not
  // overwrite the existing creator.
  EXPECT_FALSE(
      (ModelDataProcessorRegistry::Instance()
           .Register<DummyGenericDataProcessor, GenericDataProcessorConfig>()));
}

TEST_F(ModelDataProcessorFactoryTest, CreateQwen4ModelDataProcessor) {
  proto::LlmModelType llm_model_type;
  auto* qwen4 = llm_model_type.mutable_qwen4();
  qwen4->set_patch_width(16);
  qwen4->set_patch_height(16);
  qwen4->set_max_num_patches(256);
  qwen4->set_pooling_kernel_size(2);

  proto::ToolCallConfig tool_call_config;
  tool_call_config.set_fence_start("<tool_call>");
  tool_call_config.set_fence_end("</tool_call>");
  tool_call_config.mutable_regex_syntax()->set_tool_call_regex(
      R"((?s)<function=([^>\n]+)>(.*?)</function>)");
  tool_call_config.mutable_regex_syntax()->set_argument_regex(
      R"((?s)<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>)");

  ASSERT_OK_AND_ASSIGN(auto config, CreateDataProcessorConfigFromLlmModelType(
                                        llm_model_type, tool_call_config));
  ASSERT_TRUE(std::holds_alternative<Qwen4DataProcessorConfig>(config));
  const auto& qwen4_config = std::get<Qwen4DataProcessorConfig>(config);
  EXPECT_TRUE(qwen4_config.tool_call_config.has_value());
  EXPECT_EQ(qwen4_config.patch_width, 16);
  EXPECT_EQ(qwen4_config.patch_height, 16);
  EXPECT_EQ(qwen4_config.max_num_patches, 256);
  EXPECT_EQ(qwen4_config.pooling_kernel_size, 2);
  // Unset `temporal_patch_size` keeps the single folded `images` input.
  EXPECT_EQ(qwen4_config.temporal_patch_size, 1);

  ASSERT_OK_AND_ASSIGN(auto model_data_processor,
                       CreateModelDataProcessor(config));
  ASSERT_OK(model_data_processor->ToInputDataVector(
      "test prompt", nlohmann::ordered_json::array(),
      Qwen4DataProcessorArguments()));

  EXPECT_OK(ValidateVisualTokenBudget(
      Qwen4DataProcessorArguments{.visual_token_budget = 64},
      /*max_vision_tokens_per_image=*/64));
  EXPECT_THAT(ValidateVisualTokenBudget(
                  Qwen4DataProcessorArguments{.visual_token_budget = 128},
                  /*max_vision_tokens_per_image=*/64),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(ModelDataProcessorFactoryTest, Qwen4TemporalPatchSize) {
  proto::LlmModelType llm_model_type;
  llm_model_type.mutable_qwen4()->set_temporal_patch_size(2);
  ASSERT_OK_AND_ASSIGN(auto config, CreateDataProcessorConfigFromLlmModelType(
                                        llm_model_type, std::nullopt));
  ASSERT_TRUE(std::holds_alternative<Qwen4DataProcessorConfig>(config));
  EXPECT_EQ(std::get<Qwen4DataProcessorConfig>(config).temporal_patch_size, 2);

  llm_model_type.mutable_qwen4()->set_temporal_patch_size(3);
  EXPECT_THAT(
      CreateDataProcessorConfigFromLlmModelType(llm_model_type, std::nullopt),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

template <std::size_t... Is>
std::vector<DataProcessorConfig> AllDefaultDataProcessorConfigs(
    std::index_sequence<Is...>) {
  return {DataProcessorConfig(std::in_place_index<Is>)...};
}

TEST_F(ModelDataProcessorFactoryTest,
       AllRegisteredProcessorsAcceptConstrainedDecodingEnabled) {
  auto gemma_tokenizer = SentencePieceTokenizer::CreateFromFile(
      (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
       "gemma3_sentencepiece.model")
          .string());
  ASSERT_OK(gemma_tokenizer);

  const nlohmann::ordered_json sample_tools = nlohmann::ordered_json::parse(
      R"json([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}}])json");
  const auto configs = AllDefaultDataProcessorConfigs(
      std::make_index_sequence<std::variant_size_v<DataProcessorConfig>>{});

  for (std::size_t i = 0; i < configs.size(); ++i) {
    SCOPED_TRACE(testing::Message() << "DataProcessorConfig index " << i);
    ASSERT_OK_AND_ASSIGN(
        auto processor,
        CreateModelDataProcessor(configs[i], /*preface=*/std::nullopt,
                                 (*gemma_tokenizer).get(),
                                 /*stop_token_ids=*/{},
                                 /*enable_constrained_decoding=*/true));
    // Processors that do not support constrained decoding must inherit the
    // base UNIMPLEMENTED behavior (not FAILED_PRECONDITION) so Conversation
    // can fall back to unconstrained decoding.
    EXPECT_THAT(processor->CreateConstraint(sample_tools).status(),
                Not(StatusIs(absl::StatusCode::kFailedPrecondition)));
  }
}

}  // namespace
}  // namespace litert::lm
