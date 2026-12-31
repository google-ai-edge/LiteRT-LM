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

#include "runtime/engine/engine_settings.h"

#include <cstdint>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/internal/scoped_file.h"  // from @litert  // IWYU pragma: keep
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/ynnpack_mode.h"
#include "runtime/proto/engine.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/proto/token.pb.h"
#include "runtime/util/file_data_stream.h"
#include "runtime/util/litert_lm_streaming_loader.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {

using Tokenizer = ::litert::support::Tokenizer;
using TokenizerType = ::litert::support::TokenizerType;

namespace {

using ::litert::lm::EngineSettings;
using ::testing::ContainsRegex;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Return;
using ::testing::UnorderedElementsAre;
using ::testing::status::StatusIs;

class MockTokenizer : public Tokenizer {
 public:
  MOCK_METHOD(absl::StatusOr<std::string>, TokenIdsToText,
              (absl::Span<const int> token_ids, bool skip_special_tokens),
              (override));
  MOCK_METHOD(absl::StatusOr<std::vector<int>>, TextToTokenIds,
              (absl::string_view text), (const, override));
  MOCK_METHOD(absl::StatusOr<int>, TokenToId, (absl::string_view token),
              (override));
  MOCK_METHOD(TokenizerType, GetTokenizerType, (), (const, override));
  MOCK_METHOD(std::vector<std::string>, GetTokens, (), (const, override));
  MOCK_METHOD(int, GetVocabSize, (), (const, override));
};

proto::LlmMetadata CreateLlmMetadata() {
  proto::LlmMetadata llm_metadata;
  llm_metadata.mutable_start_token()->mutable_token_ids()->add_ids(2);
  llm_metadata.mutable_stop_tokens()->Add()->set_token_str("<eos>");
  llm_metadata.mutable_stop_tokens()->Add()->set_token_str("<end_of_turn>");
  llm_metadata.mutable_stop_tokens()->Add()->set_token_str("<ctrl>");
  llm_metadata.mutable_sampler_params()->set_type(
      proto::SamplerParameters::TOP_P);
  llm_metadata.mutable_sampler_params()->set_k(1);
  llm_metadata.mutable_sampler_params()->set_p(0.95f);
  llm_metadata.mutable_sampler_params()->set_temperature(1.0f);
  llm_metadata.mutable_sampler_params()->set_seed(0);

  llm_metadata.mutable_prompt_templates()->mutable_user()->set_prefix(
      "<start>user");
  llm_metadata.mutable_prompt_templates()->mutable_user()->set_suffix("<end>");
  llm_metadata.mutable_prompt_templates()->mutable_model()->set_prefix(
      "<start>model");
  llm_metadata.mutable_prompt_templates()->mutable_model()->set_suffix("<end>");
  return llm_metadata;
}

TEST(EngineSettingsTest, MainExecutorSettingsGetModelPath) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(settings);

  auto model_path =
      settings->GetMainExecutorSettings().GetModelAssets().GetPath();
  ASSERT_OK(model_path);
  EXPECT_EQ(*model_path, "test_model_path_1");
}

TEST(EngineSettingsTest, MainExecutorSettingsSetAndGetCacheDir) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(settings);
  settings->GetMutableMainExecutorSettings().SetCacheDir("test_cache_dir");
  EXPECT_EQ(settings->GetMainExecutorSettings().GetCacheDir(),
            "test_cache_dir");
}

TEST(EngineSettingsTest, MainExecutorSettingsSetAndGetMaxNumTokens) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);

  auto settings = EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(settings);
  settings->GetMutableMainExecutorSettings().SetMaxNumTokens(128);
  EXPECT_EQ(settings->GetMainExecutorSettings().GetMaxNumTokens(), 128);
}

TEST(EngineSettingsTest, MainExecutorSettingsSetAndGetExecutorBackend) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);

  auto settings = EngineSettings::CreateDefault(*model_assets, Backend::GPU);
  ASSERT_OK(settings);
  EXPECT_OK(
      settings->GetMutableMainExecutorSettings().SetBackend(Backend::GPU));
  EXPECT_THAT(settings->GetMainExecutorSettings().GetBackend(),
              Eq(Backend::GPU));
}

TEST(EngineSettingsTest, MainExecutorSettingsDefaultExecutorBackend) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);
  EXPECT_THAT(settings->GetMainExecutorSettings().GetBackend(),
              Eq(Backend::CPU));
}

TEST(EngineSettingsTest, UnspecifiedBackendResolvesToDefaultBackend) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings =
      EngineSettings::CreateDefault(*model_assets, Backend::UNSPECIFIED);
  ASSERT_OK(settings);
  EXPECT_THAT(settings->GetMainExecutorSettings().GetBackend(),
              Eq(GetDefaultBackend()));
  EXPECT_THAT(settings->GetMainExecutorSettings().GetBackend(),
              Eq(Backend::CPU));
  EXPECT_FALSE(settings->GetVisionExecutorSettings().has_value());
  EXPECT_FALSE(settings->GetAudioExecutorSettings().has_value());
}

std::string WriteLitertLmWithModelTypes(
    absl::string_view filename,
    absl::Span<const absl::string_view> model_types) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<schema::SectionObject>> sections;
  uint64_t offset = 16384;
  for (absl::string_view model_type : model_types) {
    std::vector<flatbuffers::Offset<schema::KeyValuePair>> items = {
        schema::CreateKeyValuePair(builder, "model_type",
                                   std::string(model_type)),
    };
    sections.push_back(schema::CreateSectionObject(
        builder, builder.CreateVector(items), /*begin_offset=*/offset,
        /*end_offset=*/offset + 64, schema::AnySectionDataType_TFLiteModel));
    offset += 64;
  }
  auto section_metadata =
      schema::CreateSectionMetadata(builder, builder.CreateVector(sections));
  builder.Finish(schema::CreateLiteRTLMMetaData(builder, /*system_metadata=*/0,
                                                section_metadata));

  std::string path = absl::StrCat(::testing::TempDir(), "/", filename);
  std::ofstream file(path, std::ios::binary);
  file.write("LITERTLM", 8);
  file.write(reinterpret_cast<const char*>(&schema::LITERTLM_MAJOR_VERSION),
             sizeof(uint32_t));
  file.write(reinterpret_cast<const char*>(&schema::LITERTLM_MINOR_VERSION),
             sizeof(uint32_t));
  file.write(reinterpret_cast<const char*>(&schema::LITERTLM_PATCH_VERSION),
             sizeof(uint32_t));
  const uint32_t padding = 0;
  file.write(reinterpret_cast<const char*>(&padding), sizeof(uint32_t));
  const uint64_t header_end_offset = 32 + builder.GetSize();
  file.write(reinterpret_cast<const char*>(&header_end_offset),
             sizeof(uint64_t));
  file.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),
             builder.GetSize());
  return path;
}

TEST(EngineSettingsTest,
     ArtisanModelSwitchesAudioToGpuArtisanWithoutLiteRtAudioEncoder) {
  const std::string model_path = WriteLitertLmWithModelTypes(
      "artisan_only.litertlm", {"tf_lite_artisan_text_decoder"});
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(model_path));

  ASSERT_OK_AND_ASSIGN(
      EngineSettings settings,
      EngineSettings::CreateDefault(model_assets, /*backend=*/Backend::GPU,
                                    /*vision_backend=*/std::nullopt,
                                    /*audio_backend=*/Backend::GPU));

  EXPECT_EQ(settings.GetMainExecutorSettings().GetBackend(),
            Backend::GPU_ARTISAN);
  ASSERT_TRUE(settings.GetAudioExecutorSettings().has_value());
  EXPECT_EQ(settings.GetAudioExecutorSettings()->GetBackend(),
            Backend::GPU_ARTISAN);
}

TEST(EngineSettingsTest, ArtisanModelKeepsGpuAudioForLiteRtAudioEncoder) {
  const std::string model_path = WriteLitertLmWithModelTypes(
      "artisan_with_litert_audio.litertlm",
      {"tf_lite_artisan_text_decoder", "tf_lite_audio_encoder_hw"});
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(model_path));

  ASSERT_OK_AND_ASSIGN(
      EngineSettings settings,
      EngineSettings::CreateDefault(model_assets, /*backend=*/Backend::GPU,
                                    /*vision_backend=*/std::nullopt,
                                    /*audio_backend=*/Backend::GPU));

  EXPECT_EQ(settings.GetMainExecutorSettings().GetBackend(),
            Backend::GPU_ARTISAN);
  ASSERT_TRUE(settings.GetAudioExecutorSettings().has_value());
  EXPECT_EQ(settings.GetAudioExecutorSettings()->GetBackend(), Backend::GPU);
}

TEST(EngineSettingsTest,
     ArtisanModelStreamSwitchesAudioToGpuArtisanWithoutLiteRtAudioEncoder) {
  const std::string model_path = WriteLitertLmWithModelTypes(
      "artisan_only_stream.litertlm", {"tf_lite_artisan_text_decoder"});
  ASSERT_OK_AND_ASSIGN(auto data_stream, FileDataStream::Create(model_path));
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(data_stream));

  ASSERT_OK_AND_ASSIGN(
      EngineSettings settings,
      EngineSettings::CreateDefault(model_assets, /*backend=*/Backend::GPU,
                                    /*vision_backend=*/std::nullopt,
                                    /*audio_backend=*/Backend::GPU));

  EXPECT_EQ(settings.GetMainExecutorSettings().GetBackend(),
            Backend::GPU_ARTISAN);
  ASSERT_TRUE(settings.GetAudioExecutorSettings().has_value());
  EXPECT_EQ(settings.GetAudioExecutorSettings()->GetBackend(),
            Backend::GPU_ARTISAN);
}

TEST(EngineSettingsTest, ArtisanModelStreamKeepsGpuAudioForLiteRtAudioEncoder) {
  const std::string model_path = WriteLitertLmWithModelTypes(
      "artisan_with_litert_audio_stream.litertlm",
      {"tf_lite_artisan_text_decoder", "tf_lite_audio_encoder_hw"});
  ASSERT_OK_AND_ASSIGN(auto data_stream, FileDataStream::Create(model_path));
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(data_stream));

  ASSERT_OK_AND_ASSIGN(
      EngineSettings settings,
      EngineSettings::CreateDefault(model_assets, /*backend=*/Backend::GPU,
                                    /*vision_backend=*/std::nullopt,
                                    /*audio_backend=*/Backend::GPU));

  EXPECT_EQ(settings.GetMainExecutorSettings().GetBackend(),
            Backend::GPU_ARTISAN);
  ASSERT_TRUE(settings.GetAudioExecutorSettings().has_value());
  EXPECT_EQ(settings.GetAudioExecutorSettings()->GetBackend(), Backend::GPU);
}

TEST(EngineSettingsTest, VisionExecutorSettingsNotSet) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(settings);
  EXPECT_FALSE(settings->GetVisionExecutorSettings().has_value());
  EXPECT_EQ(settings->GetMainExecutorSettings().GetMaxNumImages(),
            kDefaultMaxNumImages);
}

TEST(EngineSettingsTest, CreateDefaultWithVisionSetsDefaultMaxNumImages) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU, Backend::GPU);
  ASSERT_OK(settings);
  EXPECT_EQ(settings->GetMainExecutorSettings().GetMaxNumImages(),
            kDefaultMaxNumImages);
}

TEST(EngineSettingsTest, NpuVisionEncoderDefaultsToCpuAdapter) {
  ASSERT_OK_AND_ASSIGN(auto assets, ModelAssets::Create("model.litertlm"));
  ASSERT_OK_AND_ASSIGN(auto settings, EngineSettings::CreateDefault(
                                          assets, Backend::NPU, Backend::NPU));
  const auto& vision = settings.GetVisionExecutorSettings();
  ASSERT_TRUE(vision.has_value());
  EXPECT_EQ(vision->GetEncoderBackend(), Backend::NPU);
  EXPECT_EQ(vision->GetAdapterBackend(), Backend::CPU);
}

TEST(EngineSettingsTest, VisionExecutorSettingsSetAndGetBackend) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU, Backend::GPU);
  ASSERT_OK(settings);
  ASSERT_TRUE(settings->GetVisionExecutorSettings().has_value());
  EXPECT_EQ(settings->GetVisionExecutorSettings()->GetBackend(), Backend::GPU);

  EXPECT_OK(
      settings->GetMutableVisionExecutorSettings()->SetBackend(Backend::NPU));
  EXPECT_EQ(settings->GetVisionExecutorSettings()->GetBackend(), Backend::NPU);
}

TEST(EngineSettingsTest, VisionExecutorSettingsSetAndGetCacheDir) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU, Backend::GPU);
  ASSERT_OK(settings);
  ASSERT_TRUE(settings->GetVisionExecutorSettings().has_value());
  settings->GetMutableVisionExecutorSettings()->SetCacheDir("vision_cache_dir");
  EXPECT_EQ(settings->GetVisionExecutorSettings()->GetCacheDir(),
            "vision_cache_dir");
}

TEST(EngineSettingsTest, VisionExecutorSettingsGetModelPath) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU, Backend::GPU);
  ASSERT_OK(settings);
  ASSERT_TRUE(settings->GetVisionExecutorSettings().has_value());
  auto model_path =
      settings->GetVisionExecutorSettings()->GetModelAssets().GetPath();
  ASSERT_OK(model_path);
  EXPECT_EQ(*model_path, "test_model_path_1");
}

TEST(EngineSettingsTest, AudioExecutorSettingsNotSet) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, EngineSettings::CreateDefault(
                                          *model_assets,
                                          /*backend=*/Backend::CPU,
                                          /*vision_backend=*/std::nullopt,
                                          /*audio_backend=*/std::nullopt));
  EXPECT_FALSE(settings.GetAudioExecutorSettings().has_value());
}

TEST(EngineSettingsTest, AudioExecutorSettingsSetAndGetBackend) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, EngineSettings::CreateDefault(
                                          *model_assets,
                                          /*backend=*/Backend::CPU,
                                          /*vision_backend=*/std::nullopt,
                                          /*audio_backend=*/Backend::CPU));
  EXPECT_EQ(settings.GetAudioExecutorSettings()->GetBackend(), Backend::CPU);
}

TEST(EngineSettingsTest, AudioExecutorSettingsSetAndGetCacheDir) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, EngineSettings::CreateDefault(
                                          *model_assets,
                                          /*backend=*/Backend::CPU,
                                          /*vision_backend=*/std::nullopt,
                                          /*audio_backend=*/Backend::CPU));
  ASSERT_TRUE(settings.GetAudioExecutorSettings().has_value());
  settings.GetMutableAudioExecutorSettings()->SetCacheDir("audio_cache_dir");
  EXPECT_EQ(settings.GetAudioExecutorSettings()->GetCacheDir(),
            "audio_cache_dir");
}

TEST(EngineSettingsTest, AudioExecutorSettingsGetModelPath) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, EngineSettings::CreateDefault(
                                          *model_assets,
                                          /*backend=*/Backend::CPU,
                                          /*vision_backend=*/std::nullopt,
                                          /*audio_backend=*/Backend::CPU));
  ASSERT_TRUE(settings.GetAudioExecutorSettings().has_value());
  auto model_path =
      settings.GetAudioExecutorSettings()->GetModelAssets().GetPath();
  ASSERT_OK(model_path);
  EXPECT_EQ(*model_path, "test_model_path_1");
}

TEST(EngineSettingsTest, VisionAudioBackendConstraintNoConstraint) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(
      *model_assets, /*backend=*/Backend::CPU, /*vision_backend=*/Backend::GPU,
      /*audio_backend=*/Backend::GPU);
  ASSERT_OK(settings);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  // No vision backend constraint means it's compatible with all backends, so it
  // should be OK even if the vision / audio models requires a backend.
  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, nullptr, "",
                                             /*text_backend_constraint=*/{},
                                             /*vision_backend_constraint=*/{},
                                             /*audio_backend_constraint=*/{}));
}

TEST(EngineSettingsTest, VisionBackendConstraintMatch) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(
      *model_assets, /*backend=*/Backend::CPU, /*vision_backend=*/Backend::GPU);
  ASSERT_OK(settings);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  // The vision backend constraint matches the vision model backend, so it
  // should be OK.
  EXPECT_OK(settings->MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/"gpu",
      /*audio_backend_constraint=*/{}));
}

TEST(EngineSettingsTest, VisionBackendConstraintMatchCaseInsensitive) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(
      *model_assets, /*backend=*/Backend::CPU, /*vision_backend=*/Backend::GPU);
  ASSERT_OK(settings);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  // The vision backend constraint matches (case insensitive) the vision model
  // backend, so it should be OK.
  EXPECT_OK(settings->MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/"GPU",
      /*audio_backend_constraint=*/{}));
}

TEST(EngineSettingsTest, VisionBackendConstraintMultiMatch) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(
      *model_assets, /*backend=*/Backend::CPU, /*vision_backend=*/Backend::NPU);
  ASSERT_OK(settings);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  // The vision backend constraint matches one of the vision model backends,
  // NPU in this case, so it should be OK.
  EXPECT_OK(settings->MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/"gpu,npu",
      /*audio_backend_constraint=*/{}));
}

TEST(EngineSettingsTest, VisionBackendConstraintStripsWhitespace) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(
      *model_assets, /*backend=*/Backend::CPU, /*vision_backend=*/Backend::GPU);
  ASSERT_OK(settings);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));

  EXPECT_OK(settings->MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/"cpu, gpu",
      /*audio_backend_constraint=*/{}));
  EXPECT_OK(settings->MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/" GPU , npu ",
      /*audio_backend_constraint=*/{}));
  EXPECT_THAT(settings->MaybeUpdateAndValidate(
                  &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
                  /*vision_backend_constraint=*/"cpu, npu",
                  /*audio_backend_constraint=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EngineSettingsTest, VisionBackendConstraintNoMatch) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(
      *model_assets, /*backend=*/Backend::CPU, /*vision_backend=*/Backend::GPU);
  ASSERT_OK(settings);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  // The vision backend constraint does not match the vision model backend, so
  // it should be an error.
  EXPECT_THAT(settings->MaybeUpdateAndValidate(
                  &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
                  /*vision_backend_constraint=*/"npu",
                  /*audio_backend_constraint=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EngineSettingsTest, VisionBackendConstraintMultiNoMatch) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(
      *model_assets, /*backend=*/Backend::CPU, /*vision_backend=*/Backend::GPU);
  ASSERT_OK(settings);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  // The vision backend constraint does not match any of the vision model
  // backends, so it should be an error.
  EXPECT_THAT(settings->MaybeUpdateAndValidate(
                  &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
                  /*vision_backend_constraint=*/"cpu,npu",
                  /*audio_backend_constraint=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EngineSettingsTest, AudioBackendConstraintNoConstraint) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU,
                                    /*vision_backend=*/Backend::GPU,
                                    /*audio_backend=*/Backend::GPU));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  // No audio backend constraint means it's compatible with all backends, so it
  // should be OK even if the audio models requires a backend.
  EXPECT_OK(settings.MaybeUpdateAndValidate(&tokenizer, nullptr, "",
                                            /*text_backend_constraint=*/{},
                                            /*vision_backend_constraint=*/{},
                                            /*audio_backend_constraint=*/{}));
}

TEST(EngineSettingsTest, AudioBackendConstraintMatch) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU,
                                    /*vision_backend=*/{},
                                    /*audio_backend=*/Backend::CPU));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));

  // The audio backend constraint matches the audio model backend, so it should
  // be OK.
  EXPECT_OK(settings.MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/{}, /*audio_backend_constraint=*/"cpu"));
}

TEST(EngineSettingsTest, AudioBackendConstraintMatchCaseInsensitive) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU,
                                    /*vision_backend=*/{},
                                    /*audio_backend=*/Backend::CPU));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  // The audio backend constraint matches (case insensitive) the audio model
  // backend, so it should be OK.
  EXPECT_OK(settings.MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/{}, /*audio_backend_constraint=*/"CPU"));
}

TEST(EngineSettingsTest, AudioBackendConstraintMultiMatch) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU,
                                    /*vision_backend=*/{},
                                    /*audio_backend=*/Backend::CPU));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  // The audio backend constraint matches one of the audio model backends, CPU
  // in this case, so it should be OK.
  EXPECT_OK(settings.MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/{},
      /*audio_backend_constraint=*/"gpu,cpu"));
}

TEST(EngineSettingsTest, AudioBackendConstraintNoMatch) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU,
                                    /*vision_backend=*/{},
                                    /*audio_backend=*/Backend::CPU));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  // The audio backend constraint does not match the audio model backend, so
  // it should be an error.
  EXPECT_THAT(settings.MaybeUpdateAndValidate(
                  &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
                  /*vision_backend_constraint=*/{},
                  /*audio_backend_constraint=*/"npu"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EngineSettingsTest, AudioBackendConstraintMultiNoMatch) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU,
                                    /*vision_backend=*/{},
                                    /*audio_backend=*/Backend::CPU));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));

  // The audio backend constraint does not match any of the audio model
  // backends, so it should be an error.
  EXPECT_THAT(settings.MaybeUpdateAndValidate(
                  &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
                  /*vision_backend_constraint=*/{},
                  /*audio_backend_constraint=*/"gpu,npu"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EngineSettingsTest, TextBackendConstraintNoMatch) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU,
                                    /*vision_backend=*/{},
                                    /*audio_backend=*/{}));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  // The text backend constraint does not match the text model backend, so
  // it should be an error.
  EXPECT_THAT(settings.MaybeUpdateAndValidate(
                  &tokenizer, nullptr, "", /*text_backend_constraint=*/"gpu"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EngineSettingsTest, TextPreferActivationTypeOverride) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));

  EXPECT_OK(settings.MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/{}, /*audio_backend_constraint=*/{},
      /*text_prefer_activation_type=*/"fp32"));
  EXPECT_EQ(settings.GetMainExecutorSettings().GetActivationDataType().value(),
            ActivationDataType::FLOAT32);
}

TEST(EngineSettingsTest, TextPreferActivationTypeNoOverride) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU));
  settings.GetMutableMainExecutorSettings().SetActivationDataType(
      ActivationDataType::FLOAT32);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));

  // The activation data type should not be overridden when the activation data
  // type is already set in the main executor settings.
  EXPECT_OK(settings.MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/{}, /*audio_backend_constraint=*/{},
      /*text_prefer_activation_type=*/"fp16"));
  EXPECT_EQ(settings.GetMainExecutorSettings().GetActivationDataType().value(),
            ActivationDataType::FLOAT32);
}

TEST(EngineSettingsTest, VisionPreferActivationTypeOverride) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU,
                                    /*vision_backend=*/Backend::GPU));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));

  EXPECT_OK(settings.MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/{}, /*audio_backend_constraint=*/{},
      /*text_prefer_activation_type=*/{},
      /*vision_prefer_activation_type=*/"fp16"));
  EXPECT_EQ(
      settings.GetVisionExecutorSettings()->GetActivationDataType().value(),
      ActivationDataType::FLOAT16);
}

TEST(EngineSettingsTest, VisionPreferActivationTypeNoOverride) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU,
                                    /*vision_backend=*/Backend::GPU));
  settings.GetMutableVisionExecutorSettings()->SetActivationDataType(
      ActivationDataType::FLOAT32);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));

  EXPECT_OK(settings.MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/{}, /*audio_backend_constraint=*/{},
      /*text_prefer_activation_type=*/{},
      /*vision_prefer_activation_type=*/"fp16"));

  // The activation data type should not be overridden when the activation data
  // type is already set in the vision executor settings.
  EXPECT_EQ(
      settings.GetVisionExecutorSettings()->GetActivationDataType().value(),
      ActivationDataType::FLOAT32);
}

TEST(EngineSettingsTest, AudioPreferActivationTypeOverride) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU,
                                    /*vision_backend=*/{},
                                    /*audio_backend=*/Backend::GPU));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));

  EXPECT_OK(settings.MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/{}, /*audio_backend_constraint=*/{},
      /*text_prefer_activation_type=*/{}, /*vision_prefer_activation_type=*/{},
      /*audio_prefer_activation_type=*/"fp16"));
  EXPECT_EQ(
      settings.GetAudioExecutorSettings()->GetActivationDataType().value(),
      ActivationDataType::FLOAT16);
}

TEST(EngineSettingsTest, AudioPreferActivationTypeNoOverride) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU,
                                    /*vision_backend=*/{},
                                    /*audio_backend=*/Backend::GPU));
  settings.GetMutableAudioExecutorSettings()->SetActivationDataType(
      ActivationDataType::FLOAT32);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));

  // The activation data type should not be overridden when the activation data
  // type is already set in the audio executor settings.
  EXPECT_OK(settings.MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/{}, /*audio_backend_constraint=*/{},
      /*text_prefer_activation_type=*/{}, /*vision_prefer_activation_type=*/{},
      /*audio_prefer_activation_type=*/"fp16"));
  EXPECT_EQ(
      settings.GetAudioExecutorSettings()->GetActivationDataType().value(),
      ActivationDataType::FLOAT32);
}

TEST(EngineSettingsTest, MixedPrecisionOverride) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(*model_assets, /*backend=*/Backend::CPU));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));

  EXPECT_OK(settings.MaybeUpdateAndValidate(
      &tokenizer, nullptr, "", /*text_backend_constraint=*/{},
      /*vision_backend_constraint=*/{}, /*audio_backend_constraint=*/{},
      /*text_prefer_activation_type=*/"fp32_fp16"));
  EXPECT_EQ(settings.GetMainExecutorSettings().GetActivationDataType().value(),
            ActivationDataType::FLOAT32);
  EXPECT_TRUE(settings.GetMainExecutorSettings().IsMixedPrecisionEnabled());
}

TEST(EngineSettingsTest, Fp32AccumPerSectionAndCallerPrecedence) {
  ASSERT_OK_AND_ASSIGN(auto assets, ModelAssets::Create("test_model_path_1"));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  for (bool caller_mixed : {false, true}) {
    ASSERT_OK_AND_ASSIGN(auto settings,
                         EngineSettings::CreateDefault(
                             assets, Backend::GPU, Backend::GPU, Backend::GPU));
    settings.GetMutableMainExecutorSettings().SetEnableMixedPrecision(
        caller_mixed);
    settings.GetMutableVisionExecutorSettings()->SetActivationDataType(
        ActivationDataType::FLOAT32);
    ASSERT_OK(settings.MaybeUpdateAndValidate(&tokenizer, nullptr, "", {}, {},
                                              {}, "fp16_fp32_accum",
                                              "fp16_fp32_accum", "fp32_fp16"));
    const auto& text = settings.GetMainExecutorSettings();
    EXPECT_EQ(text.GetActivationDataType(), ActivationDataType::FLOAT32);
    EXPECT_EQ(text.UsesGpuFp16WithFp32Accum(), !caller_mixed);
    EXPECT_FALSE(
        settings.GetVisionExecutorSettings()->UsesGpuFp16WithFp32Accum());
    EXPECT_TRUE(settings.GetAudioExecutorSettings()->IsMixedPrecisionEnabled());
    EXPECT_FALSE(
        settings.GetAudioExecutorSettings()->UsesGpuFp16WithFp32Accum());
  }
}

TEST(EngineSettingsTest, BenchmarkParams) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);
  EXPECT_FALSE(settings->IsBenchmarkEnabled());

  proto::BenchmarkParams& benchmark_params =
      settings->GetMutableBenchmarkParams();
  benchmark_params.set_num_decode_tokens(100);
  benchmark_params.set_num_prefill_tokens(100);
  EXPECT_TRUE(settings->IsBenchmarkEnabled());
  EXPECT_EQ(settings->GetBenchmarkParams()->num_decode_tokens(), 100);
  EXPECT_EQ(settings->GetBenchmarkParams()->num_prefill_tokens(), 100);
}

TEST(EngineSettingsTest, GenericGpuKernelBatchSizeRespectsOverride) {
  ASSERT_OK_AND_ASSIGN(auto assets, ModelAssets::Create("test_model_path_1"));
  auto metadata = CreateLlmMetadata();
  metadata.mutable_llm_model_type()->mutable_generic_model();
  for (const std::optional<int> size :
       {std::optional<int>{}, std::optional<int>{0}, std::optional<int>{16}}) {
    ASSERT_OK_AND_ASSIGN(auto settings,
                         EngineSettings::CreateDefault(assets, Backend::GPU));
    AdvancedSettings advanced;
    advanced.hint_waiting_for_completion = false;
    settings.GetMutableMainExecutorSettings().SetAdvancedSettings(advanced);
    if (size.has_value()) {
      ASSERT_OK(settings.SetExperimentalGpuKernelBatchSize(*size));
    }
    ASSERT_OK(settings.MaybeUpdateAndValidate(nullptr, &metadata));
    const auto& resolved =
        settings.GetMainExecutorSettings().GetAdvancedSettings();
    ASSERT_TRUE(resolved.has_value());
    EXPECT_EQ(resolved->hint_kernel_batch_size, size.value_or(4));
    EXPECT_EQ(resolved->hint_waiting_for_completion, false);
  }
}

TEST(EngineSettingsTest, RejectsInvalidGpuKernelBatchSizeOverrides) {
  ASSERT_OK_AND_ASSIGN(auto assets, ModelAssets::Create("test_model_path_1"));
  ASSERT_OK_AND_ASSIGN(auto gpu,
                       EngineSettings::CreateDefault(assets, Backend::GPU));
  EXPECT_THAT(gpu.SetExperimentalGpuKernelBatchSize(-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ASSERT_OK_AND_ASSIGN(auto cpu,
                       EngineSettings::CreateDefault(assets, Backend::CPU));
  EXPECT_THAT(cpu.SetExperimentalGpuKernelBatchSize(0),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EngineSettingsTest, BenchmarkParamsUpdateAdvancedSettings) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings,
                       EngineSettings::CreateDefault(*model_assets));

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  EXPECT_OK(settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_FALSE(
      settings.GetMainExecutorSettings().GetAdvancedSettings()->is_benchmark);

  proto::BenchmarkParams& benchmark_params =
      settings.GetMutableBenchmarkParams();
  benchmark_params.set_num_decode_tokens(100);
  benchmark_params.set_num_prefill_tokens(100);

  EXPECT_OK(settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_TRUE(
      settings.GetMainExecutorSettings().GetAdvancedSettings()->is_benchmark);
}

TEST(EngineSettingsTest, LlmMetadata) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);
  EXPECT_FALSE(settings->GetLlmMetadata().has_value());

  proto::LlmMetadata& llm_metadata = settings->GetMutableLlmMetadata();
  llm_metadata.mutable_start_token()->set_token_str("test_token_str");
  EXPECT_TRUE(settings->GetLlmMetadata().has_value());
  EXPECT_EQ(settings->GetLlmMetadata().value().start_token().token_str(),
            "test_token_str");
}

TEST(EngineSettingsTest, ParallelFileSectionLoading) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  // Default value should be true.
  EXPECT_TRUE(settings->GetParallelFileSectionLoading());

  settings->SetParallelFileSectionLoading(false);
  EXPECT_FALSE(settings->GetParallelFileSectionLoading());

  settings->SetParallelFileSectionLoading(true);
  EXPECT_TRUE(settings->GetParallelFileSectionLoading());
}

TEST(EngineSettingsTest, SingleThreadedExecution) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  // Default value should be false.
  EXPECT_FALSE(settings->GetSingleThreadedExecution());

  settings->SetSingleThreadedExecution(true);
  EXPECT_TRUE(settings->GetSingleThreadedExecution());

  settings->SetSingleThreadedExecution(false);
  EXPECT_FALSE(settings->GetSingleThreadedExecution());
}

TEST(EngineSettingsTest, EnableDebuggerRequiresCacheDir) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  EXPECT_FALSE(settings->GetEnableDebugger());
  settings->SetEnableDebugger(true);

  for (const char* cache_dir : {"", ":nocache", ":memory"}) {
    settings->GetMutableMainExecutorSettings().SetCacheDir(cache_dir);
    EXPECT_THAT(settings->MaybeUpdateAndValidate(&tokenizer, nullptr),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         ContainsRegex("AI Edge Debugger requires a cache "
                                       "directory")))
        << "cache_dir=" << cache_dir;
  }
  // Without the debugger, the same sentinel cache dir is accepted.
  settings->SetEnableDebugger(false);
  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, nullptr));
  settings->SetEnableDebugger(true);

  settings->GetMutableMainExecutorSettings().SetCacheDir(::testing::TempDir());
  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, nullptr));
}

TEST(EngineSettingsTest, MaxVisionTokensPerImage) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  EXPECT_FALSE(settings->GetMaxVisionTokensPerImage().has_value());

  settings->SetMaxVisionTokensPerImage(200);
  EXPECT_TRUE(settings->GetMaxVisionTokensPerImage().has_value());
  EXPECT_EQ(settings->GetMaxVisionTokensPerImage().value(), 200);
}

TEST(EngineSettingsTest, MinVisionTokensPerImage) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  EXPECT_FALSE(settings->GetMinVisionTokensPerImage().has_value());

  settings->SetMinVisionTokensPerImage(140);
  EXPECT_EQ(settings->GetMinVisionTokensPerImage(), 140);
}

absl::Status IsExpectedLlmMetadata(const proto::LlmMetadata& llm_metadata) {
  if (!llm_metadata.has_start_token() ||
      llm_metadata.start_token().token_ids().ids_size() != 1 ||
      llm_metadata.start_token().token_ids().ids(0) != 2) {
    return absl::InvalidArgumentError("Start token is not set correctly.");
  }
  if (llm_metadata.stop_tokens_size() != 3) {
    return absl::InvalidArgumentError("Stop tokens size is not 3.");
  }
  if (llm_metadata.stop_tokens(0).token_ids().ids_size() != 1 ||
      llm_metadata.stop_tokens(0).token_ids().ids(0) != 1) {
    return absl::InvalidArgumentError("Stop tokens 0 is not set correctly.");
  }
  if (llm_metadata.stop_tokens(1).token_ids().ids_size() != 1 ||
      llm_metadata.stop_tokens(1).token_ids().ids(0) != 1) {
    return absl::InvalidArgumentError("Stop tokens 1 is not set correctly.");
  }
  if (llm_metadata.stop_tokens(2).token_ids().ids_size() != 1 ||
      llm_metadata.stop_tokens(2).token_ids().ids(0) != 1) {
    return absl::InvalidArgumentError("Stop tokens 2 is not set correctly.");
  }
  if (!llm_metadata.has_sampler_params() ||
      llm_metadata.sampler_params().type() != proto::SamplerParameters::TOP_P ||
      llm_metadata.sampler_params().k() != 1 ||
      llm_metadata.sampler_params().p() != 0.95f ||
      llm_metadata.sampler_params().temperature() != 1.0f ||
      llm_metadata.sampler_params().seed() != 0) {
    return absl::InvalidArgumentError("Sampler params is not set correctly.");
  }
  if (llm_metadata.llm_model_type().model_type_case() !=
      proto::LlmModelType::kGenericModel) {
    return absl::InvalidArgumentError("LLM model type is not set correctly.");
  }
  return absl::OkStatus();
}

TEST(EngineSettingsTest, MaybeUpdateAndValidate) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_OK(IsExpectedLlmMetadata(settings->GetLlmMetadata().value()));
}

TEST(EngineSettingsTest, MaybeUpdateAndValidateInvalidCacheDirReturnsError) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);
  settings->GetMutableMainExecutorSettings().SetCacheDir(
      "/non_existent_directory_for_test/12345");

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  EXPECT_THAT(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EngineSettingsTest, MaybeUpdateAndValidateTokenToIdReturnsError) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId)
      .WillRepeatedly(Return(absl::NotFoundError("")));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_OK(IsExpectedLlmMetadata(settings->GetLlmMetadata().value()));
}

TEST(EngineSettingsTest, MaybeUpdateAndValidatePadTokenStr) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId("<pad>")).WillRepeatedly(Return(10));
  EXPECT_CALL(tokenizer, TokenToId("<eos>")).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TokenToId("<end_of_turn>")).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TokenToId("<ctrl>")).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  llm_metadata.mutable_pad_token()->set_token_str("<pad>");

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_EQ(settings->GetMainExecutorSettings().GetPadTokenId(), 10);
}

TEST(EngineSettingsTest,
     MaybeUpdateAndValidatePadTokenStrFallbackToTextToTokenIds) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  EXPECT_CALL(tokenizer, TokenToId("<pad>"))
      .WillRepeatedly(Return(absl::NotFoundError("")));
  EXPECT_CALL(tokenizer, TextToTokenIds("<pad>"))
      .WillRepeatedly(Return(std::vector<int>{10}));
  EXPECT_CALL(tokenizer, TokenToId("<eos>")).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TokenToId("<end_of_turn>")).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TokenToId("<ctrl>")).WillRepeatedly(Return(1));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  llm_metadata.mutable_pad_token()->set_token_str("<pad>");

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_EQ(settings->GetMainExecutorSettings().GetPadTokenId(), 10);
}

TEST(EngineSettingsTest, MaybeUpdateAndValidatePadTokenIds) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  llm_metadata.mutable_pad_token()->mutable_token_ids()->add_ids(42);

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_EQ(settings->GetMainExecutorSettings().GetPadTokenId(), 42);
}

TEST(EngineSettingsTest,
     MaybeUpdateAndValidatePadTokenNotOverwritingUserConfig) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);
  settings->GetMutableMainExecutorSettings().SetPadTokenId(99);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  llm_metadata.mutable_pad_token()->mutable_token_ids()->add_ids(42);

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_EQ(settings->GetMainExecutorSettings().GetPadTokenId(), 99);
}

TEST(EngineSettingsTest,
     MaybeUpdateAndValidatePadTokenMultipleIdsReturnsError) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  llm_metadata.mutable_pad_token()->mutable_token_ids()->add_ids(42);
  llm_metadata.mutable_pad_token()->mutable_token_ids()->add_ids(43);

  EXPECT_THAT(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EngineSettingsTest,
     MaybeUpdateAndValidatePadTokenStrMultipleIdsReturnsError) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  EXPECT_CALL(tokenizer, TokenToId("<pad>"))
      .WillRepeatedly(Return(absl::NotFoundError("")));
  EXPECT_CALL(tokenizer, TextToTokenIds("<pad>"))
      .WillRepeatedly(Return(std::vector<int>{10, 20}));
  EXPECT_CALL(tokenizer, TokenToId("<eos>")).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TokenToId("<end_of_turn>")).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TokenToId("<ctrl>")).WillRepeatedly(Return(1));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  llm_metadata.mutable_pad_token()->set_token_str("<pad>");

  EXPECT_THAT(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EngineSettingsTest, MaybeUpdateAndValidateNPU) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets, Backend::NPU);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_EQ(settings->GetLlmMetadata().value().sampler_params().type(),
            proto::SamplerParameters::TOP_P);
}

TEST(EngineSettingsTest, CreateDefaultWithSamplerBackend) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(
      *model_assets, Backend::CPU, std::nullopt, std::nullopt, Backend::GPU);
  ASSERT_OK(settings);
  EXPECT_EQ(settings->GetMainExecutorSettings().GetBackend(), Backend::CPU);
  EXPECT_EQ(settings->GetMainExecutorSettings().GetSamplerBackend(),
            Backend::GPU);
}

TEST(EngineSettingsTest, PrintOperator) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);
  proto::LlmMetadata& llm_metadata = settings->GetMutableLlmMetadata();
  llm_metadata.mutable_start_token()->set_token_str("test_token_str");
  proto::BenchmarkParams& benchmark_params =
      settings->GetMutableBenchmarkParams();
  benchmark_params.set_num_decode_tokens(100);
  benchmark_params.set_num_prefill_tokens(100);
  std::stringstream oss;
  oss << *settings;
}

TEST(SessionConfigTest, CreateDefault) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_EQ(session_config.GetSamplerParams().type(),
            proto::SamplerParameters::TYPE_UNSPECIFIED);
  EXPECT_EQ(session_config.GetSamplerBackend(), Backend::UNSPECIFIED);
}

TEST(SessionConfigTest, SetAndGetAudioModalityEnabled) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_FALSE(session_config.AudioModalityEnabled());
  session_config.SetAudioModalityEnabled(true);
  EXPECT_TRUE(session_config.AudioModalityEnabled());
}

TEST(SessionConfigTest, SetAndGetVisionModalityEnabled) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_FALSE(session_config.VisionModalityEnabled());
  session_config.SetVisionModalityEnabled(true);
  EXPECT_TRUE(session_config.VisionModalityEnabled());
}

TEST(SessionConfigTest, SetAndGetEnableAudioSessionAdvanced) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_FALSE(session_config.EnableAudioSessionAdvanced());
  session_config.SetEnableAudioSessionAdvanced(true);
  EXPECT_TRUE(session_config.EnableAudioSessionAdvanced());
}

TEST(SessionConfigTest, SetAndGetSamplerParams) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  proto::SamplerParameters& sampler_params =
      session_config.GetMutableSamplerParams();
  sampler_params.set_type(proto::SamplerParameters::TOP_K);
  sampler_params.set_k(10);
  EXPECT_EQ(session_config.GetSamplerParams().type(),
            proto::SamplerParameters::TOP_K);
  EXPECT_EQ(session_config.GetSamplerParams().k(), 10);

  // Mutable sampler params.
  session_config.GetMutableSamplerParams().set_type(
      proto::SamplerParameters::TYPE_UNSPECIFIED);
  EXPECT_EQ(session_config.GetSamplerParams().type(),
            proto::SamplerParameters::TYPE_UNSPECIFIED);
}

TEST(SessionConfigTest, SetAndGetStopTokenIds) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableStopTokenIds() = {{0}, {1, 2}};
  EXPECT_EQ(session_config.GetStopTokenIds().size(), 2);
  EXPECT_THAT(session_config.GetStopTokenIds()[0], ElementsAre(0));
  EXPECT_THAT(session_config.GetStopTokenIds()[1], ElementsAre(1, 2));
}

TEST(SessionConfigTest, SetAndGetNumOutputCandidates) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_EQ(session_config.GetNumOutputCandidates(), 1);
  session_config.SetNumOutputCandidates(2);
  EXPECT_EQ(session_config.GetNumOutputCandidates(), 2);
}

TEST(SessionConfigTest, SetAndGetStartTokenId) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_EQ(session_config.GetStartTokenId(), -1);
  session_config.SetStartTokenId(1);
  EXPECT_EQ(session_config.GetStartTokenId(), 1);
}

TEST(SessionConfigTest, SetAndGetLlmModelType) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_EQ(session_config.GetLlmModelType().model_type_case(),
            proto::LlmModelType::MODEL_TYPE_NOT_SET);
  session_config.GetMutableLlmModelType().mutable_gemma3n();
  EXPECT_EQ(session_config.GetLlmModelType().model_type_case(),
            proto::LlmModelType::kGemma3N);
}

TEST(SessionConfigTest, SetAndGetSuppressTokensConfig) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_FALSE(session_config.GetSuppressTokensConfig().enabled());

  session_config.SetSuppressTokensConfig(
      SuppressTokensConfig(absl::flat_hash_set<int>{1, 2}));
  EXPECT_TRUE(session_config.GetSuppressTokensConfig().enabled());
  EXPECT_THAT(session_config.GetSuppressTokensConfig().suppress_tokens(),
              UnorderedElementsAre(1, 2));
}

TEST(SessionConfigTest, SetAndGetScopedLoraFile) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_EQ(session_config.GetScopedLoraFile(), nullptr);
  const std::string lora_path =
      ::testing::TempDir() + "/set_and_get_scoped_lora_file.bin";
  {
    // Create an empty file.
    std::ofstream ofs(lora_path);
  }
  ASSERT_OK_AND_ASSIGN(::litert::ScopedFile scoped_file,
                       ::litert::ScopedFile::Open(lora_path));
  auto file_ptr =
      std::make_shared<::litert::ScopedFile>(std::move(scoped_file));
  session_config.SetScopedLoraFile(file_ptr);
  EXPECT_EQ(session_config.GetScopedLoraFile(), file_ptr);
  session_config.SetScopedLoraFile(nullptr);
  EXPECT_EQ(session_config.GetScopedLoraFile(), nullptr);
}

TEST(SessionConfigTest, SetAndGetAudioScopedLoraFile) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_EQ(session_config.GetAudioScopedLoraFile(), nullptr);
  const std::string lora_path =
      ::testing::TempDir() + "/set_and_get_audio_scoped_lora_file.bin";
  {
    // Create an empty file.
    std::ofstream ofs(lora_path);
  }
  ASSERT_OK_AND_ASSIGN(::litert::ScopedFile scoped_file,
                       ::litert::ScopedFile::Open(lora_path));
  auto file_ptr =
      std::make_shared<::litert::ScopedFile>(std::move(scoped_file));
  session_config.SetAudioScopedLoraFile(file_ptr);
  EXPECT_EQ(session_config.GetAudioScopedLoraFile(), file_ptr);
  session_config.SetAudioScopedLoraFile(nullptr);
  EXPECT_EQ(session_config.GetAudioScopedLoraFile(), nullptr);
}

TEST(SessionConfigTest, MaybeUpdateAndValidate) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  auto session_config = SessionConfig::CreateDefault();
  ASSERT_OK(settings);
  // We didn't call MaybeUpdateAndValidate on EngineSettings, so some of the
  // required fields are not set. So the validation should fail.
  EXPECT_THAT(session_config.MaybeUpdateAndValidate(*settings),
              testing::status::StatusIs(absl::StatusCode::kInvalidArgument));

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  // The validation should pass now.
  EXPECT_OK(session_config.MaybeUpdateAndValidate(*settings));
  EXPECT_EQ(session_config.GetSamplerBackend(), Backend::CPU);
  EXPECT_EQ(session_config.GetLlmModelType().model_type_case(),
            proto::LlmModelType::kGenericModel);
}

TEST(SessionConfigTest, MaybeUpdateAndValidatePickGpuAsSamplerBackend) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings,
                       EngineSettings::CreateDefault(*model_assets));
  EXPECT_OK(settings.GetMutableMainExecutorSettings().SetBackend(Backend::GPU));
  auto session_config = SessionConfig::CreateDefault();
  // We didn't call MaybeUpdateAndValidate on EngineSettings, so some of the
  // required fields are not set. So the validation should fail.
  EXPECT_THAT(session_config.MaybeUpdateAndValidate(settings),
              testing::status::StatusIs(absl::StatusCode::kInvalidArgument));

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  EXPECT_OK(settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  // The validation should pass now.
  EXPECT_OK(session_config.MaybeUpdateAndValidate(settings));
  EXPECT_EQ(session_config.GetSamplerBackend(), Backend::GPU);
}

TEST(SessionConfigTest, MaybeUpdateAndValidateSamplerBackendFromMetadata) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create("test_model_path_1"));
  ASSERT_OK_AND_ASSIGN(auto settings,
                       EngineSettings::CreateDefault(model_assets));
  EXPECT_EQ(settings.GetMainExecutorSettings().GetBackend(), Backend::CPU);

  auto session_config = SessionConfig::CreateDefault();

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  llm_metadata.mutable_sampler_params()->set_backend(
      proto::SamplerParameters::GPU);

  EXPECT_OK(settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_OK(session_config.MaybeUpdateAndValidate(settings));
  EXPECT_EQ(session_config.GetSamplerBackend(), Backend::GPU);
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidateSamplerBackendNotOverwrittenFromCreation) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create("test_model_path_1"));
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      EngineSettings::CreateDefault(model_assets, /*backend=*/Backend::CPU));
  EXPECT_EQ(settings.GetMainExecutorSettings().GetBackend(), Backend::CPU);

  auto session_config = SessionConfig::CreateDefault();
  // Explicitly set the sampler backend to CPU during session config creation
  // from user.
  session_config.SetSamplerBackend(Backend::CPU);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  llm_metadata.mutable_sampler_params()->set_backend(
      proto::SamplerParameters::GPU);

  EXPECT_OK(settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_OK(session_config.MaybeUpdateAndValidate(settings));
  // When the user explicitly sets the sampler backend during engine creation,
  // the sampler backend from metadata should not overwrite it.
  EXPECT_EQ(session_config.GetSamplerBackend(), Backend::CPU);
}

TEST(SessionConfigTest, MaybeUpdateAndValidateSuppressTokensFromMetadata) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create("test_model_path_1"));
  ASSERT_OK_AND_ASSIGN(auto settings,
                       EngineSettings::CreateDefault(model_assets));

  auto session_config = SessionConfig::CreateDefault();

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  EXPECT_FALSE(llm_metadata.has_suppress_tokens());
  llm_metadata.mutable_suppress_tokens()->add_ids(3);
  llm_metadata.mutable_suppress_tokens()->add_ids(4);

  EXPECT_OK(settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_OK(session_config.MaybeUpdateAndValidate(settings));

  // The suppress tokens from metadata are set to the session config.
  EXPECT_THAT(session_config.GetSuppressTokensConfig().suppress_tokens(),
              UnorderedElementsAre(3, 4));
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidateSamplerBackendFromMetadataWithCustomParams) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create("test_model_path_1"));
  ASSERT_OK_AND_ASSIGN(auto settings,
                       EngineSettings::CreateDefault(model_assets));
  EXPECT_EQ(settings.GetMainExecutorSettings().GetBackend(), Backend::CPU);

  auto session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams().set_type(
      proto::SamplerParameters::TOP_P);
  session_config.GetMutableSamplerParams().set_k(10);
  session_config.GetMutableSamplerParams().set_p(0.5f);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  llm_metadata.mutable_sampler_params()->set_backend(
      proto::SamplerParameters::GPU);

  EXPECT_OK(settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_OK(session_config.MaybeUpdateAndValidate(settings));
  // The users provided custom sampler params are retained, and the sampler
  // backend from metadata is used.
  EXPECT_EQ(session_config.GetSamplerBackend(), Backend::GPU);
  EXPECT_EQ(session_config.GetSamplerParams().type(),
            proto::SamplerParameters::TOP_P);
  EXPECT_EQ(session_config.GetSamplerParams().k(), 10);
  EXPECT_EQ(session_config.GetSamplerParams().p(), 0.5f);
}

// Returns TOP_P sampler params with k = 40, p = 0.9, temperature = 0.7, and
// seed = 7.
proto::SamplerParameters TopPModelSampler() {
  proto::SamplerParameters sampler;
  sampler.set_type(proto::SamplerParameters::TOP_P);
  sampler.set_k(40);
  sampler.set_p(0.9f);
  sampler.set_temperature(0.7f);
  sampler.set_seed(7);
  return sampler;
}

// Returns CPU engine settings validated against metadata whose sampler params
// are `model_sampler`.
absl::StatusOr<EngineSettings> CreateSettingsWithModelSampler(
    const proto::SamplerParameters& model_sampler) {
  absl::StatusOr<ModelAssets> model_assets =
      ModelAssets::Create("test_model_path_1");
  if (!model_assets.ok()) {
    return model_assets.status();
  }
  absl::StatusOr<EngineSettings> settings =
      EngineSettings::CreateDefault(*model_assets);
  if (!settings.ok()) {
    return settings.status();
  }
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  *llm_metadata.mutable_sampler_params() = model_sampler;
  if (absl::Status status =
          settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata);
      !status.ok()) {
    return status;
  }
  return settings;
}

TEST(SessionConfigTest, MaybeUpdateAndValidateNoSamplerFieldSetKeepsModel) {
  ASSERT_OK_AND_ASSIGN(EngineSettings settings,
                       CreateSettingsWithModelSampler(TopPModelSampler()));
  auto session_config = SessionConfig::CreateDefault();

  ASSERT_OK(session_config.MaybeUpdateAndValidate(settings));

  const proto::SamplerParameters& params = session_config.GetSamplerParams();
  EXPECT_EQ(params.type(), proto::SamplerParameters::TOP_P);
  EXPECT_EQ(params.k(), 40);
  EXPECT_FLOAT_EQ(params.p(), 0.9f);
  EXPECT_FLOAT_EQ(params.temperature(), 0.7f);
  EXPECT_EQ(params.seed(), 7);
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidateOneSamplerFieldSetKeepsOthersFromModel) {
  ASSERT_OK_AND_ASSIGN(EngineSettings settings,
                       CreateSettingsWithModelSampler(TopPModelSampler()));
  auto session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams().set_temperature(0.2f);

  ASSERT_OK(session_config.MaybeUpdateAndValidate(settings));

  const proto::SamplerParameters& params = session_config.GetSamplerParams();
  EXPECT_EQ(params.type(), proto::SamplerParameters::TOP_P);
  EXPECT_EQ(params.k(), 40);
  EXPECT_FLOAT_EQ(params.p(), 0.9f);
  EXPECT_FLOAT_EQ(params.temperature(), 0.2f);
  EXPECT_EQ(params.seed(), 7);
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidateSamplerFieldSetToZeroOverridesModel) {
  ASSERT_OK_AND_ASSIGN(EngineSettings settings,
                       CreateSettingsWithModelSampler(TopPModelSampler()));
  auto session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams().set_temperature(0.0f);
  session_config.GetMutableSamplerParams().set_seed(0);

  ASSERT_OK(session_config.MaybeUpdateAndValidate(settings));

  const proto::SamplerParameters& params = session_config.GetSamplerParams();
  EXPECT_FLOAT_EQ(params.temperature(), 0.0f);
  EXPECT_EQ(params.seed(), 0);
  EXPECT_EQ(params.k(), 40);
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidateSamplerTypeSetKeepsUnsetFieldsFromModel) {
  ASSERT_OK_AND_ASSIGN(EngineSettings settings,
                       CreateSettingsWithModelSampler(TopPModelSampler()));
  auto session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams().set_type(
      proto::SamplerParameters::TOP_K);
  session_config.GetMutableSamplerParams().set_k(5);

  ASSERT_OK(session_config.MaybeUpdateAndValidate(settings));

  const proto::SamplerParameters& params = session_config.GetSamplerParams();
  EXPECT_EQ(params.type(), proto::SamplerParameters::TOP_K);
  EXPECT_EQ(params.k(), 5);
  EXPECT_FLOAT_EQ(params.temperature(), 0.7f);
  EXPECT_EQ(params.seed(), 7);
}

TEST(SessionConfigTest, MaybeUpdateAndValidateAllSamplerFieldsSetOverrideAll) {
  ASSERT_OK_AND_ASSIGN(EngineSettings settings,
                       CreateSettingsWithModelSampler(TopPModelSampler()));
  auto session_config = SessionConfig::CreateDefault();
  proto::SamplerParameters& session_sampler =
      session_config.GetMutableSamplerParams();
  session_sampler.set_type(proto::SamplerParameters::TOP_P);
  session_sampler.set_k(3);
  session_sampler.set_p(0.5f);
  session_sampler.set_temperature(0.1f);
  session_sampler.set_seed(1234);

  ASSERT_OK(session_config.MaybeUpdateAndValidate(settings));

  const proto::SamplerParameters& params = session_config.GetSamplerParams();
  EXPECT_EQ(params.type(), proto::SamplerParameters::TOP_P);
  EXPECT_EQ(params.k(), 3);
  EXPECT_FLOAT_EQ(params.p(), 0.5f);
  EXPECT_FLOAT_EQ(params.temperature(), 0.1f);
  EXPECT_EQ(params.seed(), 1234);
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidateTopPSetOnTopKModelSamplesWithTopP) {
  proto::SamplerParameters model_sampler;
  model_sampler.set_type(proto::SamplerParameters::TOP_K);
  model_sampler.set_k(40);
  model_sampler.set_temperature(0.7f);
  model_sampler.set_seed(7);
  ASSERT_OK_AND_ASSIGN(EngineSettings settings,
                       CreateSettingsWithModelSampler(model_sampler));
  auto session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams().set_p(0.5f);

  ASSERT_OK(session_config.MaybeUpdateAndValidate(settings));

  const proto::SamplerParameters& params = session_config.GetSamplerParams();
  EXPECT_EQ(params.type(), proto::SamplerParameters::TOP_P);
  EXPECT_EQ(params.k(), 40);
  EXPECT_FLOAT_EQ(params.p(), 0.5f);
  EXPECT_FLOAT_EQ(params.temperature(), 0.7f);
  EXPECT_EQ(params.seed(), 7);
}

TEST(SessionConfigTest, MaybeUpdateAndValidateSeedSetKeepsModelSamplerType) {
  proto::SamplerParameters model_sampler;
  model_sampler.set_type(proto::SamplerParameters::TOP_K);
  model_sampler.set_k(40);
  model_sampler.set_temperature(0.7f);
  ASSERT_OK_AND_ASSIGN(EngineSettings settings,
                       CreateSettingsWithModelSampler(model_sampler));
  auto session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams().set_seed(3);

  ASSERT_OK(session_config.MaybeUpdateAndValidate(settings));

  const proto::SamplerParameters& params = session_config.GetSamplerParams();
  EXPECT_EQ(params.type(), proto::SamplerParameters::TOP_K);
  EXPECT_EQ(params.k(), 40);
  EXPECT_FLOAT_EQ(params.temperature(), 0.7f);
  EXPECT_EQ(params.seed(), 3);
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidateTemperatureSetOnGreedyModelStaysGreedy) {
  proto::SamplerParameters model_sampler;
  model_sampler.set_type(proto::SamplerParameters::GREEDY);
  ASSERT_OK_AND_ASSIGN(EngineSettings settings,
                       CreateSettingsWithModelSampler(model_sampler));
  auto session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams().set_temperature(0.8f);

  ASSERT_OK(session_config.MaybeUpdateAndValidate(settings));

  // Greedy expressed as top-p: only the top-1 token can be picked, while
  // keeping p > 0 so TopPSamplerCpu accepts the parameters.
  const proto::SamplerParameters& params = session_config.GetSamplerParams();
  EXPECT_EQ(params.type(), proto::SamplerParameters::TOP_P);
  EXPECT_EQ(params.k(), 1);
  EXPECT_FLOAT_EQ(params.p(), 1.0f);
  EXPECT_FLOAT_EQ(params.temperature(), 0.8f);
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidateAllSamplerFieldsSetOnGreedyModelSample) {
  proto::SamplerParameters model_sampler;
  model_sampler.set_type(proto::SamplerParameters::GREEDY);
  ASSERT_OK_AND_ASSIGN(EngineSettings settings,
                       CreateSettingsWithModelSampler(model_sampler));
  auto session_config = SessionConfig::CreateDefault();
  proto::SamplerParameters& session_sampler =
      session_config.GetMutableSamplerParams();
  session_sampler.set_k(40);
  session_sampler.set_p(0.95f);
  session_sampler.set_temperature(0.8f);

  ASSERT_OK(session_config.MaybeUpdateAndValidate(settings));

  const proto::SamplerParameters& params = session_config.GetSamplerParams();
  EXPECT_EQ(params.type(), proto::SamplerParameters::TOP_P);
  EXPECT_EQ(params.k(), 40);
  EXPECT_FLOAT_EQ(params.p(), 0.95f);
  EXPECT_FLOAT_EQ(params.temperature(), 0.8f);
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidateInvalidOverridesWithUnspecifiedModelTypeRejected) {
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create("test_model_path_1"));
  ASSERT_OK_AND_ASSIGN(
      EngineSettings settings,
      EngineSettings::CreateDefault(model_assets, Backend::GPU_ARTISAN));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  llm_metadata.clear_sampler_params();
  ASSERT_OK(settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  ASSERT_EQ(settings.GetLlmMetadata()->sampler_params().type(),
            proto::SamplerParameters::TYPE_UNSPECIFIED);

  {
    auto session_config = SessionConfig::CreateDefault();
    session_config.GetMutableSamplerParams().set_k(0);
    EXPECT_THAT(session_config.MaybeUpdateAndValidate(settings),
                testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto session_config = SessionConfig::CreateDefault();
    session_config.GetMutableSamplerParams().set_p(-0.1f);
    EXPECT_THAT(session_config.MaybeUpdateAndValidate(settings),
                testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto session_config = SessionConfig::CreateDefault();
    session_config.GetMutableSamplerParams().set_p(
        std::numeric_limits<float>::quiet_NaN());
    EXPECT_THAT(session_config.MaybeUpdateAndValidate(settings),
                testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto session_config = SessionConfig::CreateDefault();
    session_config.GetMutableSamplerParams().set_temperature(-1.0f);
    EXPECT_THAT(session_config.MaybeUpdateAndValidate(settings),
                testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto session_config = SessionConfig::CreateDefault();
    session_config.GetMutableSamplerParams().set_temperature(
        std::numeric_limits<float>::infinity());
    EXPECT_THAT(session_config.MaybeUpdateAndValidate(settings),
                testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(SessionConfigTest, MaybeUpdateAndValidateMaxNumTokens) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  auto session_config = SessionConfig::CreateDefault();
  ASSERT_OK(settings);
  EXPECT_EQ(settings->GetMainExecutorSettings().GetMaxNumTokens(), 0);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  llm_metadata.set_max_num_tokens(1280);
  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_EQ(settings->GetMainExecutorSettings().GetMaxNumTokens(), 1280);

  llm_metadata.set_max_num_tokens(4096);
  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  EXPECT_EQ(settings->GetMainExecutorSettings().GetMaxNumTokens(), 1280);
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidateMaxNumTokensPrefillBatchSizeFromShortInputPrompt) {
  constexpr int kNumInputPromptTokens = 1024;
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  auto session_config = SessionConfig::CreateDefault();
  ASSERT_OK(settings);
  EXPECT_EQ(settings->GetMainExecutorSettings().GetMaxNumTokens(), 0);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>(kNumInputPromptTokens, 1)));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata, " "));
  const auto& main_settings1 = settings->GetMainExecutorSettings();
  EXPECT_EQ(main_settings1.GetMaxNumTokens(), 4096);
  EXPECT_TRUE(main_settings1.GetAdvancedSettings().has_value());
  EXPECT_EQ(main_settings1.GetAdvancedSettings()->prefill_batch_sizes.size(),
            1);
  EXPECT_EQ(*main_settings1.GetAdvancedSettings()->prefill_batch_sizes.begin(),
            kNumInputPromptTokens + /*margin=*/2);
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidateMaxNumTokensPrefillBatchSizeFromLongInputPrompt) {
  constexpr int kNumInputPromptTokens = 4096 - 100;
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  auto session_config = SessionConfig::CreateDefault();
  ASSERT_OK(settings);
  EXPECT_EQ(settings->GetMainExecutorSettings().GetMaxNumTokens(), 0);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>(kNumInputPromptTokens, 1)));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata, " "));
  const auto& main_settings1 = settings->GetMainExecutorSettings();
  EXPECT_EQ(main_settings1.GetMaxNumTokens(), 8192);
  EXPECT_TRUE(main_settings1.GetAdvancedSettings().has_value());
  EXPECT_EQ(main_settings1.GetAdvancedSettings()->prefill_batch_sizes.size(),
            1);
  EXPECT_EQ(*main_settings1.GetAdvancedSettings()->prefill_batch_sizes.begin(),
            kNumInputPromptTokens + /*margin=*/2);
}

TEST(SessionConfigTest, MaybeUpdateAndValidateLlmGemma3N) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  auto session_config = SessionConfig::CreateDefault();
  ASSERT_OK(settings);
  // We didn't call MaybeUpdateAndValidate on EngineSettings, so some of the
  // required fields are not set. So the validation should fail.
  EXPECT_THAT(session_config.MaybeUpdateAndValidate(*settings),
              testing::status::StatusIs(absl::StatusCode::kInvalidArgument));

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TextToTokenIds("<eos>"))
      .WillRepeatedly(Return(std::vector<int>({1})));
  EXPECT_CALL(tokenizer, TextToTokenIds("<ctrl>"))
      .WillRepeatedly(Return(std::vector<int>({1})));
  EXPECT_CALL(tokenizer, TextToTokenIds("<end_of_turn>"))
      .WillRepeatedly(Return(std::vector<int>({1})));
  EXPECT_CALL(tokenizer, TokenIdsToText(::testing::ElementsAre(105), false))
      .WillRepeatedly(Return("<start_of_turn>"));
  EXPECT_CALL(tokenizer, TextToTokenIds("<start_of_audio>"))
      .WillRepeatedly(Return(std::vector<int>({256000})));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  // The validation should pass now.
  EXPECT_OK(session_config.MaybeUpdateAndValidate(*settings));
  EXPECT_EQ(session_config.GetSamplerBackend(), Backend::CPU);
  EXPECT_EQ(session_config.GetLlmModelType().model_type_case(),
            proto::LlmModelType::kGemma3N);
}

TEST(SessionConfigTest, MaybeUpdateAndValidateLlmGemma3) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  auto session_config = SessionConfig::CreateDefault();
  ASSERT_OK(settings);
  // We didn't call MaybeUpdateAndValidate on EngineSettings, so some of the
  // required fields are not set. So the validation should fail.
  EXPECT_THAT(session_config.MaybeUpdateAndValidate(*settings),
              testing::status::StatusIs(absl::StatusCode::kInvalidArgument));

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TextToTokenIds("<eos>"))
      .WillRepeatedly(Return(std::vector<int>({1})));
  EXPECT_CALL(tokenizer, TextToTokenIds("<ctrl>"))
      .WillRepeatedly(Return(std::vector<int>({1})));
  EXPECT_CALL(tokenizer, TextToTokenIds("<end_of_turn>"))
      .WillRepeatedly(Return(std::vector<int>({1})));
  EXPECT_CALL(tokenizer, TokenIdsToText(::testing::ElementsAre(105), false))
      .WillRepeatedly(Return("<start_of_turn>"));
  EXPECT_CALL(tokenizer, TextToTokenIds("<start_of_audio>"))
      .WillRepeatedly(Return(
          // The encoded ids for "<start_of_audio>" in the Gemma3 1B tokenizer.
          std::vector<int>{236820, 3041, 236779, 1340, 236779, 20156, 236813}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  // The validation should pass now.
  EXPECT_OK(session_config.MaybeUpdateAndValidate(*settings));
  EXPECT_EQ(session_config.GetSamplerBackend(), Backend::CPU);
  EXPECT_EQ(session_config.GetLlmModelType().model_type_case(),
            proto::LlmModelType::kGemma3);
}

TEST(SessionConfigTest, PrintOperator) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams().set_type(
      proto::SamplerParameters::TOP_K);
  session_config.GetMutableSamplerParams().set_k(10);
  session_config.SetStartTokenId(1);
  session_config.GetMutableStopTokenIds() = {{0}, {1, 2}};
  session_config.SetNumOutputCandidates(2);
  std::stringstream oss;
  oss << session_config;
}

TEST(SessionConfigTest, SetAndGetSamplerBackend) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_EQ(session_config.GetSamplerBackend(), Backend::UNSPECIFIED);
  session_config.SetSamplerBackend(Backend::CPU);
  EXPECT_EQ(session_config.GetSamplerBackend(), Backend::CPU);
  session_config.SetSamplerBackend(Backend::GPU);
  EXPECT_EQ(session_config.GetSamplerBackend(), Backend::GPU);
}

TEST(SessionConfigTest, SetAndGetSpeculativeDecodingConfig) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_FALSE(session_config.GetSpeculativeDecodingConfig().mode.has_value());
  {
    std::stringstream oss;
    oss << session_config;
    EXPECT_THAT(oss.str(), ContainsRegex("  SpeculativeDecodingConfig: "
                                         "SpeculativeDecodingConfig\\{mode: "
                                         "Not set, lenience: Not set\\}\n"));
  }

  session_config.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kAdaptive});
  EXPECT_EQ(session_config.GetSpeculativeDecodingConfig().mode,
            SpeculativeDecodingMode::kAdaptive);
  {
    std::stringstream oss;
    oss << session_config;
    EXPECT_THAT(oss.str(), ContainsRegex("  SpeculativeDecodingConfig: "
                                         "SpeculativeDecodingConfig\\{mode: "
                                         "ADAPTIVE, lenience: Not set\\}\n"));
  }

  session_config.SetSpeculativeDecodingConfig({});
  EXPECT_FALSE(session_config.GetSpeculativeDecodingConfig().mode.has_value());
}

TEST(SessionConfigTest, SetAndGetSpeculativeLenience) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_FALSE(
      session_config.GetSpeculativeDecodingConfig().lenience.has_value());

  session_config.SetSpeculativeDecodingConfig({.lenience = 0.25f});
  EXPECT_EQ(session_config.GetSpeculativeDecodingConfig().lenience, 0.25f);
  {
    std::stringstream oss;
    oss << session_config;
    EXPECT_THAT(oss.str(), ContainsRegex("  SpeculativeDecodingConfig: "
                                         "SpeculativeDecodingConfig\\{mode: "
                                         "Not set, lenience: 0.25\\}\n"));
  }

  session_config.SetSpeculativeDecodingConfig({});
  EXPECT_FALSE(
      session_config.GetSpeculativeDecodingConfig().lenience.has_value());
}

TEST(SessionConfigTest, MaybeUpdateAndValidateChecksSpeculativeLenience) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  ASSERT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));

  for (const float valid : {0.0f, 0.5f, 1.0f}) {
    SessionConfig session_config = SessionConfig::CreateDefault();
    session_config.SetSpeculativeDecodingConfig({.lenience = valid});
    EXPECT_OK(session_config.MaybeUpdateAndValidate(*settings));
  }
  for (const float invalid :
       {-0.1f, 1.5f, std::numeric_limits<float>::quiet_NaN()}) {
    SessionConfig session_config = SessionConfig::CreateDefault();
    session_config.SetSpeculativeDecodingConfig({.lenience = invalid});
    EXPECT_THAT(session_config.MaybeUpdateAndValidate(*settings),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(SessionConfigTest, MaybeUpdateAndValidateRejectsInvalidSamplerParams) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  constexpr float kInf = std::numeric_limits<float>::infinity();
  struct InvalidParams {
    int k = 40;
    float p = 0.95f;
    float temperature = 1.0f;
  };
  const InvalidParams invalid_params[] = {
      {.k = 0},
      {.k = -1},
      {.p = kNan},
      {.p = -0.1f},
      {.p = 1.1f},
      {.temperature = kNan},
      {.temperature = -1.0f},
      {.temperature = kInf},
  };

  for (const InvalidParams& invalid : invalid_params) {
    SCOPED_TRACE(absl::StrCat("k: ", invalid.k, ", p: ", invalid.p,
                              ", temperature: ", invalid.temperature));
    // Invalid params set on the session.
    auto settings = EngineSettings::CreateDefault(*model_assets);
    ASSERT_OK(settings);
    proto::LlmMetadata llm_metadata = CreateLlmMetadata();
    ASSERT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
    SessionConfig session_config = SessionConfig::CreateDefault();
    proto::SamplerParameters& params = session_config.GetMutableSamplerParams();
    params.set_type(proto::SamplerParameters::TOP_P);
    params.set_k(invalid.k);
    params.set_p(invalid.p);
    params.set_temperature(invalid.temperature);
    EXPECT_THAT(session_config.MaybeUpdateAndValidate(*settings),
                StatusIs(absl::StatusCode::kInvalidArgument));

    // Invalid params inherited from the model's default sampler parameters.
    auto model_settings = EngineSettings::CreateDefault(*model_assets);
    ASSERT_OK(model_settings);
    proto::LlmMetadata invalid_metadata = CreateLlmMetadata();
    invalid_metadata.mutable_sampler_params()->set_k(invalid.k);
    invalid_metadata.mutable_sampler_params()->set_p(invalid.p);
    invalid_metadata.mutable_sampler_params()->set_temperature(
        invalid.temperature);
    ASSERT_OK(
        model_settings->MaybeUpdateAndValidate(&tokenizer, &invalid_metadata));
    SessionConfig default_config = SessionConfig::CreateDefault();
    EXPECT_THAT(default_config.MaybeUpdateAndValidate(*model_settings),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  auto valid_settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(valid_settings);
  proto::LlmMetadata valid_metadata = CreateLlmMetadata();
  ASSERT_OK(
      valid_settings->MaybeUpdateAndValidate(&tokenizer, &valid_metadata));

  // TOP_K requires k >= 1 and finite temperature >= 0, while ignoring p.
  for (const int invalid_k : {0, -1}) {
    SessionConfig top_k_config = SessionConfig::CreateDefault();
    proto::SamplerParameters& params = top_k_config.GetMutableSamplerParams();
    params.set_type(proto::SamplerParameters::TOP_K);
    params.set_k(invalid_k);
    params.set_temperature(1.0f);
    EXPECT_THAT(top_k_config.MaybeUpdateAndValidate(*valid_settings),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    SessionConfig top_k_config = SessionConfig::CreateDefault();
    proto::SamplerParameters& params = top_k_config.GetMutableSamplerParams();
    params.set_type(proto::SamplerParameters::TOP_K);
    params.set_k(10);
    params.set_p(2.0f);  // Ignored for TOP_K.
    params.set_temperature(0.8f);
    EXPECT_OK(top_k_config.MaybeUpdateAndValidate(*valid_settings));
  }

  // GREEDY ignores k, p, and temperature.
  {
    SessionConfig greedy_config = SessionConfig::CreateDefault();
    proto::SamplerParameters& params = greedy_config.GetMutableSamplerParams();
    params.set_type(proto::SamplerParameters::GREEDY);
    params.set_k(0);
    params.set_p(-1.0f);
    params.set_temperature(-1.0f);
    EXPECT_OK(greedy_config.MaybeUpdateAndValidate(*valid_settings));
  }

  // Unknown sampler types are rejected.
  {
    SessionConfig unknown_config = SessionConfig::CreateDefault();
    unknown_config.GetMutableSamplerParams().set_type(
        static_cast<proto::SamplerParameters::Type>(99));
    EXPECT_THAT(unknown_config.MaybeUpdateAndValidate(*valid_settings),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidatePromptTemplates_NoSessionTemplate) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));

  // SessionConfig has no promptTemplate: Use default from llm metadata.
  auto session_config = SessionConfig::CreateDefault();
  EXPECT_OK(session_config.MaybeUpdateAndValidate(*settings));
  EXPECT_EQ(session_config.GetPromptTemplates().user().prefix(), "<start>user");
  EXPECT_EQ(session_config.GetPromptTemplates().model().prefix(),
            "<start>model");
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidatePromptTemplates_SessionTemplateSet) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));

  // SessionConfig has non-empty template: Use that.
  auto session_config = SessionConfig::CreateDefault();
  session_config.GetMutablePromptTemplates().mutable_user()->set_prefix(
      "session_user");
  EXPECT_OK(session_config.MaybeUpdateAndValidate(*settings));
  EXPECT_EQ(session_config.GetPromptTemplates().user().prefix(),
            "session_user");
  EXPECT_FALSE(session_config.GetPromptTemplates().has_model());
  EXPECT_FALSE(session_config.GetPromptTemplates().has_system());
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidatePromptTemplates_SessionTemplateSetEmpty) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));

  // SessionConfig has non-empty template: Use that.
  auto session_config = SessionConfig::CreateDefault();
  session_config.GetMutablePromptTemplates().mutable_user()->set_prefix("");
  EXPECT_OK(session_config.MaybeUpdateAndValidate(*settings));
  EXPECT_EQ(session_config.GetPromptTemplates().user().prefix(), "");
  EXPECT_FALSE(session_config.GetPromptTemplates().has_model());
  EXPECT_FALSE(session_config.GetPromptTemplates().has_system());
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidatePromptTemplates_MetadataTemplateMissing) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  llm_metadata.clear_prompt_templates();
  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));

  // LlmMetadata has no promptTemplate: SessionConfig template remains default.
  auto session_config = SessionConfig::CreateDefault();
  EXPECT_OK(session_config.MaybeUpdateAndValidate(*settings));
  EXPECT_FALSE(session_config.GetPromptTemplates().has_user());
  EXPECT_FALSE(session_config.GetPromptTemplates().has_model());
  EXPECT_FALSE(session_config.GetPromptTemplates().has_system());
}

TEST(EngineSettingsTest, MaybeUpdateAndValidate_RuntimeVersionCompatible) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  EXPECT_CALL(tokenizer, TokenIdsToText)
      .WillRepeatedly(Return(absl::NotFoundError("not found")));

  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  // Current runtime is 0.17.0, model requires 0.11.0. This should succeed.
  llm_metadata.set_min_runtime_version("0.11.0");

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
}

TEST(EngineSettingsTest,
     MaybeUpdateAndValidate_RuntimeVersionIncompatible_LogsWarning) {
  auto model_assets = ModelAssets::Create("test_model_path_1");
  ASSERT_OK(model_assets);
  auto settings = EngineSettings::CreateDefault(*model_assets);
  ASSERT_OK(settings);

  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  EXPECT_CALL(tokenizer, TokenIdsToText)
      .WillRepeatedly(Return(absl::NotFoundError("not found")));

  proto::LlmMetadata llm_metadata = CreateLlmMetadata();
  // Current runtime is 0.17.0, model requires 0.18.0. Should not fail, but log
  // a warning.
  llm_metadata.set_min_runtime_version("0.18.0");

  EXPECT_OK(settings->MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
}

TEST(EngineSettingsTest,
     MaybeUpdateAndValidate_GreedyMetadataDoesNotInflateGpuMaxTopK) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create("test_model_path_1"));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));

  // GREEDY ignores k, so a large stale k in metadata does not raise GpuConfig's
  // max_top_k.
  ASSERT_OK_AND_ASSIGN(
      EngineSettings greedy_settings,
      EngineSettings::CreateDefault(model_assets, Backend::GPU));
  ASSERT_OK_AND_ASSIGN(
      const GpuConfig initial_gpu_config,
      greedy_settings.GetMainExecutorSettings().GetBackendConfig<GpuConfig>());
  proto::LlmMetadata greedy_metadata = CreateLlmMetadata();
  greedy_metadata.mutable_sampler_params()->set_type(
      proto::SamplerParameters::GREEDY);
  greedy_metadata.mutable_sampler_params()->set_k(128);
  ASSERT_OK(
      greedy_settings.MaybeUpdateAndValidate(&tokenizer, &greedy_metadata));
  ASSERT_OK_AND_ASSIGN(
      const GpuConfig updated_greedy_config,
      greedy_settings.GetMainExecutorSettings().GetBackendConfig<GpuConfig>());
  EXPECT_EQ(updated_greedy_config.max_top_k, initial_gpu_config.max_top_k);

  // Non-GREEDY metadata (e.g. TOP_K) with the same k raises max_top_k.
  ASSERT_OK_AND_ASSIGN(
      EngineSettings top_k_settings,
      EngineSettings::CreateDefault(model_assets, Backend::GPU));
  proto::LlmMetadata top_k_metadata = CreateLlmMetadata();
  top_k_metadata.mutable_sampler_params()->set_type(
      proto::SamplerParameters::TOP_K);
  top_k_metadata.mutable_sampler_params()->set_k(128);
  ASSERT_OK(top_k_settings.MaybeUpdateAndValidate(&tokenizer, &top_k_metadata));
  ASSERT_OK_AND_ASSIGN(
      const GpuConfig updated_top_k_config,
      top_k_settings.GetMainExecutorSettings().GetBackendConfig<GpuConfig>());
  EXPECT_EQ(updated_top_k_config.max_top_k, 128u);
}

TEST(EngineSettingsTest,
     MaybeUpdateAndValidateRejectsNegativeBenchmarkTokenCounts) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create("test_model_path_1"));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  {
    ASSERT_OK_AND_ASSIGN(EngineSettings settings,
                         EngineSettings::CreateDefault(model_assets));
    settings.GetMutableBenchmarkParams().set_num_prefill_tokens(-1);
    EXPECT_THAT(settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ASSERT_OK_AND_ASSIGN(EngineSettings settings,
                         EngineSettings::CreateDefault(model_assets));
    settings.GetMutableBenchmarkParams().set_num_decode_tokens(-1);
    EXPECT_THAT(settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(EngineSettingsTest,
     MaybeUpdateAndValidateRejectsSpeculativeDecodingWithFixedTokenBenchmark) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create("test_model_path_1"));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  struct BenchmarkCase {
    int prefill_tokens;
    int decode_tokens;
  };
  for (const SpeculativeDecodingMode mode :
       {SpeculativeDecodingMode::kOn, SpeculativeDecodingMode::kAdaptive}) {
    for (const BenchmarkCase& bc :
         {BenchmarkCase{16, 128}, BenchmarkCase{16, 0},
          BenchmarkCase{0, 128}}) {
      SCOPED_TRACE(absl::StrCat("mode=", mode, ", p=", bc.prefill_tokens,
                                ", d=", bc.decode_tokens));
      ASSERT_OK_AND_ASSIGN(EngineSettings settings,
                           EngineSettings::CreateDefault(model_assets));
      settings.SetSpeculativeDecodingConfig({.mode = mode});
      settings.GetMutableBenchmarkParams().set_num_prefill_tokens(
          bc.prefill_tokens);
      settings.GetMutableBenchmarkParams().set_num_decode_tokens(
          bc.decode_tokens);
      EXPECT_THAT(settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata),
                  StatusIs(absl::StatusCode::kInvalidArgument));
    }

    // Real-prompt benchmarking (`0` / `0`) with speculative decoding is
    // allowed.
    ASSERT_OK_AND_ASSIGN(EngineSettings real_prompt_settings,
                         EngineSettings::CreateDefault(model_assets));
    real_prompt_settings.SetSpeculativeDecodingConfig({.mode = mode});
    real_prompt_settings.GetMutableBenchmarkParams().set_num_prefill_tokens(0);
    real_prompt_settings.GetMutableBenchmarkParams().set_num_decode_tokens(0);
    EXPECT_OK(
        real_prompt_settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  }

  // Legacy `AdvancedSettings::enable_speculative_decoding` is also rejected.
  {
    ASSERT_OK_AND_ASSIGN(EngineSettings legacy_settings,
                         EngineSettings::CreateDefault(model_assets));
    AdvancedSettings advanced_settings;
    advanced_settings.enable_speculative_decoding = true;
    legacy_settings.GetMutableMainExecutorSettings().SetAdvancedSettings(
        advanced_settings);
    legacy_settings.GetMutableBenchmarkParams().set_num_prefill_tokens(16);
    legacy_settings.GetMutableBenchmarkParams().set_num_decode_tokens(128);
    EXPECT_THAT(
        legacy_settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Disabling or leaving speculative decoding unset still allows fixed-token
  // benchmarking.
  for (const std::optional<SpeculativeDecodingMode> mode :
       {std::optional<SpeculativeDecodingMode>{std::nullopt},
        std::optional<SpeculativeDecodingMode>{
            SpeculativeDecodingMode::kOff}}) {
    ASSERT_OK_AND_ASSIGN(EngineSettings settings,
                         EngineSettings::CreateDefault(model_assets));
    if (mode.has_value()) {
      settings.SetSpeculativeDecodingConfig({.mode = *mode});
    }
    settings.GetMutableBenchmarkParams().set_num_prefill_tokens(16);
    settings.GetMutableBenchmarkParams().set_num_decode_tokens(128);
    EXPECT_OK(settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  }
}

TEST(SessionConfigTest,
     MaybeUpdateAndValidateRejectsSpeculativeDecodingWithFixedTokenBenchmark) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create("test_model_path_1"));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  proto::LlmMetadata llm_metadata = CreateLlmMetadata();

  ASSERT_OK_AND_ASSIGN(EngineSettings fixed_token_settings,
                       EngineSettings::CreateDefault(model_assets));
  fixed_token_settings.GetMutableBenchmarkParams().set_num_prefill_tokens(16);
  fixed_token_settings.GetMutableBenchmarkParams().set_num_decode_tokens(128);
  ASSERT_OK(
      fixed_token_settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata));

  for (const SpeculativeDecodingMode mode :
       {SpeculativeDecodingMode::kOn, SpeculativeDecodingMode::kAdaptive}) {
    SessionConfig session_config = SessionConfig::CreateDefault();
    session_config.SetSpeculativeDecodingConfig({.mode = mode});
    EXPECT_THAT(session_config.MaybeUpdateAndValidate(fixed_token_settings),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  SessionConfig off_config = SessionConfig::CreateDefault();
  off_config.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOff});
  EXPECT_OK(off_config.MaybeUpdateAndValidate(fixed_token_settings));

  // Real-prompt benchmarking (`0` / `0`) allows session-level speculative
  // decoding.
  ASSERT_OK_AND_ASSIGN(EngineSettings real_prompt_settings,
                       EngineSettings::CreateDefault(model_assets));
  real_prompt_settings.GetMutableBenchmarkParams().set_num_prefill_tokens(0);
  real_prompt_settings.GetMutableBenchmarkParams().set_num_decode_tokens(0);
  ASSERT_OK(
      real_prompt_settings.MaybeUpdateAndValidate(&tokenizer, &llm_metadata));
  SessionConfig on_config = SessionConfig::CreateDefault();
  on_config.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOn});
  EXPECT_OK(on_config.MaybeUpdateAndValidate(real_prompt_settings));
}

TEST(EngineSettingsTest,
     MaybeUpdateAndValidate_DisablesAutoYnnpackForGemmaModels) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create("test_model_path_1"));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));

  std::vector<proto::LlmModelType> gemma_types;
  {
    proto::LlmModelType mt;
    mt.mutable_gemma3();
    gemma_types.push_back(mt);
  }
  {
    proto::LlmModelType mt;
    mt.mutable_gemma3n();
    gemma_types.push_back(mt);
  }
  {
    proto::LlmModelType mt;
    mt.mutable_function_gemma();
    gemma_types.push_back(mt);
  }
  {
    proto::LlmModelType mt;
    mt.mutable_gemma4();
    gemma_types.push_back(mt);
  }

  for (const auto& gemma_type : gemma_types) {
    ASSERT_OK_AND_ASSIGN(
        EngineSettings settings,
        EngineSettings::CreateDefault(model_assets, Backend::CPU));
    ASSERT_OK_AND_ASSIGN(CpuConfig cpu_config,
                         settings.GetMutableMainExecutorSettings()
                             .MutableBackendConfig<CpuConfig>());
    cpu_config.enable_ynnpack = YnnpackMode::kAuto;
    settings.GetMutableMainExecutorSettings().SetBackendConfig(cpu_config);

    proto::LlmMetadata metadata = CreateLlmMetadata();
    *metadata.mutable_llm_model_type() = gemma_type;
    ASSERT_OK(settings.MaybeUpdateAndValidate(&tokenizer, &metadata));

    ASSERT_OK_AND_ASSIGN(
        const CpuConfig updated_config,
        settings.GetMainExecutorSettings().GetBackendConfig<CpuConfig>());
    EXPECT_EQ(updated_config.enable_ynnpack, YnnpackMode::kOff);
  }

  // Also verify legacy Gemma bundles where llm_model_type is inferred from the
  // tokenizer rather than set explicitly in LlmMetadata.
  MockTokenizer gemma_tokenizer;
  EXPECT_CALL(gemma_tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(gemma_tokenizer, TextToTokenIds("<eos>"))
      .WillRepeatedly(Return(std::vector<int>{1}));
  EXPECT_CALL(gemma_tokenizer, TextToTokenIds("<ctrl>"))
      .WillRepeatedly(Return(std::vector<int>{1}));
  EXPECT_CALL(gemma_tokenizer, TextToTokenIds("<end_of_turn>"))
      .WillRepeatedly(Return(std::vector<int>{1}));
  EXPECT_CALL(gemma_tokenizer,
              TokenIdsToText(::testing::ElementsAre(105), false))
      .WillRepeatedly(Return("<start_of_turn>"));
  EXPECT_CALL(gemma_tokenizer, TextToTokenIds("<start_of_audio>"))
      .WillRepeatedly(Return(std::vector<int>{236820, 3041}));

  ASSERT_OK_AND_ASSIGN(
      EngineSettings inferred_settings,
      EngineSettings::CreateDefault(model_assets, Backend::CPU));
  ASSERT_OK_AND_ASSIGN(CpuConfig inferred_cpu_config,
                       inferred_settings.GetMutableMainExecutorSettings()
                           .MutableBackendConfig<CpuConfig>());
  inferred_cpu_config.enable_ynnpack = YnnpackMode::kAuto;
  inferred_settings.GetMutableMainExecutorSettings().SetBackendConfig(
      inferred_cpu_config);

  proto::LlmMetadata legacy_metadata = CreateLlmMetadata();
  ASSERT_FALSE(legacy_metadata.has_llm_model_type());
  ASSERT_OK(inferred_settings.MaybeUpdateAndValidate(&gemma_tokenizer,
                                                     &legacy_metadata));
  ASSERT_OK_AND_ASSIGN(const CpuConfig updated_inferred_config,
                       inferred_settings.GetMainExecutorSettings()
                           .GetBackendConfig<CpuConfig>());
  EXPECT_EQ(updated_inferred_config.enable_ynnpack, YnnpackMode::kOff);
}

TEST(EngineSettingsTest,
     MaybeUpdateAndValidate_PreservesAutoForNonGemmaAndExplicitOnForGemma) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create("test_model_path_1"));
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));

  // Non-Gemma models keep YnnpackMode::kAuto.
  std::vector<proto::LlmModelType> non_gemma_types;
  {
    proto::LlmModelType mt;
    mt.mutable_generic_model();
    non_gemma_types.push_back(mt);
  }
  {
    proto::LlmModelType mt;
    mt.mutable_qwen3();
    non_gemma_types.push_back(mt);
  }
  for (const auto& non_gemma_type : non_gemma_types) {
    ASSERT_OK_AND_ASSIGN(
        EngineSettings settings,
        EngineSettings::CreateDefault(model_assets, Backend::CPU));
    ASSERT_OK_AND_ASSIGN(CpuConfig cpu_config,
                         settings.GetMutableMainExecutorSettings()
                             .MutableBackendConfig<CpuConfig>());
    cpu_config.enable_ynnpack = YnnpackMode::kAuto;
    settings.GetMutableMainExecutorSettings().SetBackendConfig(cpu_config);

    proto::LlmMetadata metadata = CreateLlmMetadata();
    *metadata.mutable_llm_model_type() = non_gemma_type;
    ASSERT_OK(settings.MaybeUpdateAndValidate(&tokenizer, &metadata));

    ASSERT_OK_AND_ASSIGN(
        const CpuConfig updated_config,
        settings.GetMainExecutorSettings().GetBackendConfig<CpuConfig>());
    EXPECT_EQ(updated_config.enable_ynnpack, YnnpackMode::kAuto);
  }

  // Explicit YnnpackMode::kOn on a Gemma model is not overridden.
  ASSERT_OK_AND_ASSIGN(
      EngineSettings explicit_on_settings,
      EngineSettings::CreateDefault(model_assets, Backend::CPU));
  ASSERT_OK_AND_ASSIGN(CpuConfig explicit_on_config,
                       explicit_on_settings.GetMutableMainExecutorSettings()
                           .MutableBackendConfig<CpuConfig>());
  explicit_on_config.enable_ynnpack = YnnpackMode::kOn;
  explicit_on_settings.GetMutableMainExecutorSettings().SetBackendConfig(
      explicit_on_config);

  proto::LlmMetadata gemma_metadata = CreateLlmMetadata();
  gemma_metadata.mutable_llm_model_type()->mutable_gemma4();
  ASSERT_OK(
      explicit_on_settings.MaybeUpdateAndValidate(&tokenizer, &gemma_metadata));
  ASSERT_OK_AND_ASSIGN(const CpuConfig updated_on_config,
                       explicit_on_settings.GetMainExecutorSettings()
                           .GetBackendConfig<CpuConfig>());
  EXPECT_EQ(updated_on_config.enable_ynnpack, YnnpackMode::kOn);
}

}  // namespace
}  // namespace litert::lm
