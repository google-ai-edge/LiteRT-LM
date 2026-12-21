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

#include <filesystem>  // NOLINT
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/config_registry.h"
#include "runtime/conversation/model_data_processor/generic_data_processor_config.h"
#include "runtime/conversation/model_data_processor/model_data_processor_factory.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "google/protobuf/text_format.h"  // from @com_google_protobuf

namespace litert::lm {
namespace {

constexpr char kModelsDir[] =
    "litert_lm/models/";

absl::StatusOr<proto::LlmMetadata> ParseMetadataPbtext(
    absl::string_view model_dir) {
  const std::filesystem::path path =
      std::filesystem::path(::testing::SrcDir()) / kModelsDir / model_dir /
      "LlmMetadataProto.pbtext";
  std::ifstream input(path);
  if (!input.is_open()) {
    return absl::NotFoundError(
        absl::StrCat("Could not open pbtext: ", path.string()));
  }
  const std::string content((std::istreambuf_iterator<char>(input)),
                            std::istreambuf_iterator<char>());
  proto::LlmMetadata metadata;
  if (!google::protobuf::TextFormat::ParseFromString(content, &metadata)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to parse LlmMetadata pbtext: ", path.string()));
  }
  return metadata;
}

absl::StatusOr<DataProcessorConfig> BuildConfigFromMetadata(
    const proto::LlmMetadata& metadata) {
  std::optional<proto::ToolCallConfig> tool_call_config;
  if (metadata.has_tool_call_config()) {
    tool_call_config = metadata.tool_call_config();
  }
  std::optional<proto::TextContentConfig> text_content_config;
  if (metadata.has_text_content_config()) {
    text_content_config = metadata.text_content_config();
  }
  std::vector<Channel> channels;
  channels.reserve(metadata.channels_size());
  for (const auto& ch : metadata.channels()) {
    channels.push_back(Channel{
        .channel_name = ch.channel_name(),
        .start = ch.start(),
        .end = ch.end(),
    });
  }
  return CreateDataProcessorConfigFromLlmModelType(metadata.llm_model_type(),
                                                   tool_call_config, channels,
                                                   text_content_config);
}

TEST(ModelMetadataPbtextTest, CheckedInModelPbtextsValidateInFactory) {
  for (absl::string_view model_dir : {
           "gemma4",
           "granite4_2",
           "inkling2",
           "lfm2",
           "minicpm5",
           "prem_1b_sql",
           "qwen2_5",
           "qwen3",
           "qwen3_5",
           "qwen4",
       }) {
    SCOPED_TRACE(model_dir);
    ASSERT_OK_AND_ASSIGN(proto::LlmMetadata metadata,
                         ParseMetadataPbtext(model_dir));
    ASSERT_OK_AND_ASSIGN(DataProcessorConfig config,
                         BuildConfigFromMetadata(metadata));
    EXPECT_OK(CreateModelDataProcessor(config));
  }
}

TEST(ModelMetadataPbtextTest, Inkling2PbtextPopulatesGenericMultimodalConfig) {
  ASSERT_OK_AND_ASSIGN(proto::LlmMetadata metadata,
                       ParseMetadataPbtext("inkling2"));
  ASSERT_OK_AND_ASSIGN(DataProcessorConfig config,
                       BuildConfigFromMetadata(metadata));
  ASSERT_TRUE(std::holds_alternative<GenericDataProcessorConfig>(config));

  const auto& gm = std::get<GenericDataProcessorConfig>(config);
  ASSERT_TRUE(gm.multimodal.has_value());
  EXPECT_TRUE(gm.multimodal->image_enabled);
  EXPECT_FALSE(gm.multimodal->audio_enabled);
  EXPECT_FALSE(gm.multimodal->processing_config.add_image_end);
  EXPECT_TRUE(
      gm.multimodal->image_preprocess_parameter.GetTargetDimensions().empty());

  ASSERT_TRUE(gm.multimodal->image_preprocess_parameter.GetPatchifyConfig()
                  .has_value());
  const auto& patchify =
      *gm.multimodal->image_preprocess_parameter.GetPatchifyConfig();
  EXPECT_EQ(patchify.patch_width, 20);
  EXPECT_EQ(patchify.patch_height, 20);
  EXPECT_EQ(patchify.max_num_patches, 2304);
  EXPECT_EQ(patchify.pooling_kernel_size, 2);
  EXPECT_TRUE(patchify.emit_positions);
  EXPECT_TRUE(patchify.merge_patches);

  ASSERT_TRUE(gm.multimodal->image_preprocess_parameter.GetNormalizationConfig()
                  .has_value());
  const auto& norm =
      *gm.multimodal->image_preprocess_parameter.GetNormalizationConfig();
  EXPECT_THAT(norm.mean, testing::ElementsAre(0.5f, 0.5f, 0.5f));
  EXPECT_THAT(norm.std, testing::ElementsAre(0.5f, 0.5f, 0.5f));
  EXPECT_FLOAT_EQ(norm.rescale_factor, 1.0f / 255.0f);

  ASSERT_TRUE(gm.tool_call_config.has_value());
  EXPECT_EQ(gm.tool_call_config->fence_start(), "<|message_model|>");
  EXPECT_EQ(gm.tool_call_config->fence_end(), "<|end_message|>");
  EXPECT_EQ(gm.tool_call_config->json_syntax().payload_marker(),
            "<|content_invoke_tool_json|>");

  ASSERT_TRUE(gm.text_content_config.has_value());
  EXPECT_EQ(gm.text_content_config->start(),
            "<|message_model|><|content_text|>");
  EXPECT_EQ(gm.text_content_config->end(), "<|end_message|>");
}

}  // namespace
}  // namespace litert::lm
