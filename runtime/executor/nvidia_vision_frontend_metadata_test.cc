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

#include "runtime/executor/nvidia_vision_frontend_metadata.h"

#include <cstdint>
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
#include "litert/cc/litert_layout.h"  // from @litert
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/generic_data_processor.h"
#include "runtime/conversation/model_data_processor/generic_data_processor_config.h"
#include "runtime/conversation/model_data_processor/model_data_processor_factory.h"
#include "runtime/conversation/model_data_processor/multimodal_processor_helper.h"
#include "runtime/conversation/model_data_processor/test_utils.h"
#include "runtime/engine/io_types.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

// The tests go through the entry points of the data processor that read the
// metadata of a bundle: the configuration of the generic model, and the
// processor that it creates.
namespace litert::lm {
namespace {

using json = nlohmann::ordered_json;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;

json ImageMessage() {
  // A 2x1 black BMP: 54-byte header and one aligned 24-bit scanline.
  std::vector<uint8_t> bmp(54 + 8, 0);
  bmp[0] = 'B';
  bmp[1] = 'M';
  bmp[2] = static_cast<uint8_t>(bmp.size());
  bmp[10] = 54;  // Pixel offset.
  bmp[14] = 40;  // DIB header size.
  bmp[18] = 2;   // Width.
  bmp[22] = 1;   // Height.
  bmp[26] = 1;   // Planes.
  bmp[28] = 24;  // Bits per pixel.
  const json image = {{"type", "image"},
                      {"blob", json::binary(std::move(bmp))}};
  return json::array({{{"role", "user"}, {"content", json::array({image})}}});
}

proto::LlmModelType ImageModel() {
  proto::LlmModelType model;
  auto* generic = model.mutable_generic_model();
  generic->set_image_enabled(true);
  generic->set_delimiter_regex("(<image>)");
  generic->set_image_token_regex("<image>");
  return model;
}

TEST(VisionFrontendMetadataTest, PixtralMetadataProducesBucketAndRowLayout) {
  auto model = ImageModel();
  proto::VisionFrontendConfig frontend;
  auto* pixtral = frontend.mutable_pixtral();
  pixtral->set_patch_size(2);
  pixtral->set_spatial_merge_size(1);
  pixtral->set_image_token_id(41);
  pixtral->set_image_break_token_id(42);
  pixtral->set_image_end_token_id(43);
  auto* bucket = pixtral->add_buckets();
  bucket->set_height(4);
  bucket->set_width(6);
  ASSERT_OK_AND_ASSIGN(
      auto config,
      CreateDataProcessorConfigFromLlmModelType(
          model, /*tool_call_config=*/std::nullopt, /*channels=*/{},
          /*text_content_config=*/std::nullopt, frontend));
  ASSERT_OK_AND_ASSIGN(auto processor,
                       GenericDataProcessor::Create(
                           std::get<GenericDataProcessorConfig>(config)));

  ASSERT_OK_AND_ASSIGN(
      auto inputs, processor->ToInputDataVector("<image>", ImageMessage(), {}));
  ASSERT_EQ(inputs.size(), 1);
  const auto* image = std::get_if<InputImage>(&inputs.front());
  ASSERT_NE(image, nullptr);
  ASSERT_OK_AND_ASSIGN(const auto* map, image->GetPreprocessedImageTensorMap());
  ASSERT_TRUE(map->contains("images"));
  auto type = map->at("images").TensorType();
  ASSERT_TRUE(type.HasValue());
  EXPECT_THAT(type->Layout().Dimensions(), ElementsAre(1, 4, 6, 3));
  ASSERT_TRUE(map->contains("token_layout"));
  auto ids = CopyFromTensorBuffer<int32_t>(map->at("token_layout"));
  ASSERT_TRUE(ids.HasValue());
  EXPECT_THAT(*ids, ElementsAre(-1, -1, -1, 42, -1, -1, -1, 43));
}

TEST(VisionFrontendMetadataTest, RadioMetadataWrapsAllTilesOnce) {
  auto model = ImageModel();
  auto* generic = model.mutable_generic_model();
  generic->set_image_prefix("<img>");
  generic->set_image_suffix("</img>");
  proto::VisionFrontendConfig frontend;
  auto* radio = frontend.mutable_radio();
  radio->set_tile_size(4);
  radio->set_patch_size(2);
  radio->set_min_tiles(2);
  radio->set_max_tiles(2);
  radio->set_use_thumbnail(false);
  auto* normalization = generic->mutable_normalization_config();
  for (int i = 0; i < 3; ++i) {
    normalization->add_mean(0.25f);
    normalization->add_std(0.5f);
  }
  ASSERT_OK_AND_ASSIGN(
      auto config,
      CreateDataProcessorConfigFromLlmModelType(
          model, /*tool_call_config=*/std::nullopt, /*channels=*/{},
          /*text_content_config=*/std::nullopt, frontend));
  ASSERT_OK_AND_ASSIGN(auto processor,
                       GenericDataProcessor::Create(
                           std::get<GenericDataProcessorConfig>(config)));

  ASSERT_OK_AND_ASSIGN(
      auto inputs, processor->ToInputDataVector("<image>", ImageMessage(), {}));
  InputText prefix("<img>");
  InputText suffix("</img>");
  ASSERT_THAT(inputs, ElementsAre(HasInputText(&prefix), testing::_,
                                  HasInputText(&suffix)));
  const auto* image = std::get_if<InputImage>(&inputs[1]);
  ASSERT_NE(image, nullptr);
  ASSERT_OK_AND_ASSIGN(const auto* map, image->GetPreprocessedImageTensorMap());
  EXPECT_FALSE(map->contains("token_layout"));
  ASSERT_TRUE(map->contains("images"));
  auto type = map->at("images").TensorType();
  ASSERT_TRUE(type.HasValue());
  // Two tiles, no thumbnail. Every black channel maps to (0 - 0.25) / 0.5.
  EXPECT_THAT(type->Layout().Dimensions(), ElementsAre(2, 4, 4, 3));
  auto pixels = CopyFromTensorBuffer<float>(map->at("images"));
  ASSERT_TRUE(pixels.HasValue());
  EXPECT_THAT(*pixels, testing::Each(-0.5f));
}

TEST(VisionFrontendMetadataTest, GenericImageFrontendRequiresOptIn) {
  proto::LlmModelType type;
  auto* generic = type.mutable_generic_model();
  generic->set_image_enabled(true);
  ASSERT_OK_AND_ASSIGN(auto config,
                       CreateDataProcessorConfigFromLlmModelType(type));
  const auto& multimodal =
      std::get<GenericDataProcessorConfig>(config).multimodal;
  ASSERT_TRUE(multimodal.has_value());
  EXPECT_FALSE(multimodal->image_frontend);

  generic->set_image_enabled(false);
  proto::VisionFrontendConfig frontend;
  frontend.mutable_pixtral();
  ASSERT_OK_AND_ASSIGN(
      auto disabled,
      CreateDataProcessorConfigFromLlmModelType(
          type, /*tool_call_config=*/std::nullopt, /*channels=*/{},
          /*text_content_config=*/std::nullopt, frontend));
  EXPECT_FALSE(
      std::get<GenericDataProcessorConfig>(disabled).multimodal.has_value());
}

TEST(VisionFrontendMetadataTest, FrontendRejectsConflictingOptions) {
  proto::LlmModelType type;
  auto* generic = type.mutable_generic_model();
  generic->set_image_enabled(true);
  proto::VisionFrontendConfig frontend;
  frontend.mutable_radio();
  generic->set_image_tensor_width(8);
  generic->set_image_tensor_height(8);
  EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(
                  type, /*tool_call_config=*/std::nullopt, /*channels=*/{},
                  /*text_content_config=*/std::nullopt, frontend),
              StatusIs(absl::StatusCode::kInvalidArgument));

  generic->clear_image_tensor_width();
  generic->clear_image_tensor_height();
  generic->mutable_normalization_config()->set_rescale_factor(0.5f);
  EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(
                  type, /*tool_call_config=*/std::nullopt, /*channels=*/{},
                  /*text_content_config=*/std::nullopt, frontend),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(VisionFrontendMetadataTest, FrontendRejectsNonGenericModel) {
  proto::LlmModelType type;
  type.mutable_gemma3();
  proto::VisionFrontendConfig frontend;
  frontend.mutable_pixtral();
  EXPECT_THAT(CreateDataProcessorConfigFromLlmModelType(
                  type, /*tool_call_config=*/std::nullopt, /*channels=*/{},
                  /*text_content_config=*/std::nullopt, frontend),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::lm
