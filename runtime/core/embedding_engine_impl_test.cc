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

#include "runtime/core/embedding_engine_impl.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <functional>
#include <future>  // NOLINT(build/c++11)
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/vector.h"  // from @flatbuffers
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/components/model_resources_litert_lm.h"
#include "runtime/engine/embedding_engine.h"
#include "runtime/engine/embedding_engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/audio/audio_executor.h"
#include "runtime/executor/embedding/embedding_executor_base.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/vision/vision_executor.h"
#include "runtime/proto/embedding_metadata.pb.h"
#include "runtime/proto/embedding_model_type.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/token.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/file_data_stream.h"
#include "runtime/util/litert_lm_loader.h"
#include "runtime/util/litert_util.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "support/preprocessor/image_preprocessor.h"
#include "support/tokenizer/tokenizer.h"
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

using ::litert::Environment;
using ::litert::support::ImagePreprocessor;
using ::litert::support::ImagePreprocessParameter;
using ::litert::support::Tokenizer;
using ::litert::support::TokenizerType;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Key;
using ::testing::Pointwise;
using ::testing::Return;
using ::testing::status::StatusIs;

constexpr absl::string_view kTestEmbeddingModelPath =
    "litert_lm/runtime/testdata/test_embedding.litertlm";
// `test_embedding.litertlm` with every weight moved into TFLiteWeights
// sections by `tools/externalize_litertlm.py --num_elements_threshold=0`.
constexpr absl::string_view kTestEmbeddingExternalWeightsModelPath =
    "litert_lm/runtime/testdata/test_embedding_external_weights.litertlm";
constexpr absl::string_view kTestAudioModelPath =
    "litert_lm/runtime/testdata/dummy_audio_only.litertlm";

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

class FakeModelResources : public ModelResources {
 public:
  explicit FakeModelResources(
      std::unique_ptr<ModelResources> delegate, bool has_vision = false,
      bool has_audio = false,
      std::optional<const proto::EmbeddingMetadata*> metadata = std::nullopt,
      const litert::Model* vision_model = nullptr,
      const litert::Model* vision_adapter_model = nullptr)
      : delegate_(std::move(delegate)),
        has_vision_(has_vision),
        has_audio_(has_audio),
        metadata_(metadata),
        vision_model_(vision_model),
        vision_adapter_model_(vision_adapter_model) {}
  ~FakeModelResources() override = default;

  // Serves the audio models (`tf_lite_audio_*`) from `audio_resources`, which
  // must outlive this object.
  void SetAudioResources(ModelResources* audio_resources) {
    audio_resources_ = audio_resources;
  }

  using ModelResources::GetTFLiteModel;
  using ModelResources::GetTFLiteModelBackendConstraint;
  using ModelResources::GetTFLiteModelBuffer;
  using ModelResources::GetTFLiteModelPreferActivationType;
  using ModelResources::GetTFLiteModelSectionFileRegion;
  using ModelResources::GetWeightsSectionOffset;
  using ModelResources::HasTFLiteModel;

  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType model_type) override {
    return HasTFLiteModel(TfLiteModelTypeToWireString(model_type));
  }

  bool HasTFLiteModel(absl::string_view model_type) override {
    if (model_type == "tf_lite_vision_encoder" &&
        (vision_model_ != nullptr || has_vision_)) {
      return true;
    }
    if (model_type == "tf_lite_vision_adapter" &&
        vision_adapter_model_ != nullptr) {
      return true;
    }
    if ((model_type == "tf_lite_audio_encoder_hw" ||
         model_type == "tf_lite_audio_frontend") &&
        has_audio_) {
      return true;
    }
    if (audio_resources_ != nullptr &&
        absl::StartsWith(model_type, "tf_lite_audio")) {
      return audio_resources_->HasTFLiteModel(model_type);
    }
    return delegate_->HasTFLiteModel(model_type);
  }

  absl::StatusOr<const litert::Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return GetTFLiteModel(TfLiteModelTypeToWireString(model_type));
  }

  absl::StatusOr<const litert::Model*> GetTFLiteModel(
      absl::string_view model_type) override {
    ++get_tflite_model_call_counts_[model_type];
    if (model_type == "tf_lite_vision_encoder") {
      if (vision_model_ != nullptr) {
        return vision_model_;
      }
      if (has_vision_) {
        return nullptr;
      }
    }
    if (model_type == "tf_lite_vision_adapter") {
      if (vision_adapter_model_ != nullptr) {
        return vision_adapter_model_;
      }
    }
    if ((model_type == "tf_lite_audio_encoder_hw" ||
         model_type == "tf_lite_audio_frontend") &&
        has_audio_) {
      return nullptr;
    }
    if (audio_resources_ != nullptr &&
        absl::StartsWith(model_type, "tf_lite_audio")) {
      return audio_resources_->GetTFLiteModel(model_type);
    }
    return delegate_->GetTFLiteModel(model_type);
  }

  // Returns how many times GetTFLiteModel() was called for `model_type`.
  int GetTFLiteModelCallCount(
      proto::LlmMetadata::TfLiteModelType model_type) const {
    const auto it = get_tflite_model_call_counts_.find(
        TfLiteModelTypeToWireString(model_type));
    return it == get_tflite_model_call_counts_.end() ? 0 : it->second;
  }

  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return delegate_->GetTFLiteModelBuffer(model_type);
  }

  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      absl::string_view model_type) override {
    return delegate_->GetTFLiteModelBuffer(model_type);
  }

  absl::StatusOr<std::reference_wrapper<ScopedFile>> GetScopedFile() override {
    return delegate_->GetScopedFile();
  }

  absl::StatusOr<std::pair<size_t, size_t>> GetWeightsSectionOffset(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return delegate_->GetWeightsSectionOffset(model_type);
  }

  absl::StatusOr<std::pair<size_t, size_t>> GetWeightsSectionOffset(
      absl::string_view model_type) override {
    return delegate_->GetWeightsSectionOffset(model_type);
  }

  std::optional<std::string> GetTFLiteModelBackendConstraint(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return delegate_->GetTFLiteModelBackendConstraint(model_type);
  }

  std::optional<std::string> GetTFLiteModelBackendConstraint(
      absl::string_view model_type) override {
    return delegate_->GetTFLiteModelBackendConstraint(model_type);
  }

  std::optional<std::string> GetTFLiteModelPreferActivationType(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return delegate_->GetTFLiteModelPreferActivationType(model_type);
  }

  std::optional<std::string> GetTFLiteModelPreferActivationType(
      absl::string_view model_type) override {
    return delegate_->GetTFLiteModelPreferActivationType(model_type);
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return delegate_->GetTokenizer();
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return delegate_->GetLlmMetadata();
  }

  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    return delegate_->GetExecutorMetadata();
  }

  absl::StatusOr<const proto::EmbeddingMetadata*> GetEmbeddingMetadata()
      override {
    if (metadata_.has_value()) {
      return *metadata_;
    }
    return delegate_->GetEmbeddingMetadata();
  }

  absl::StatusOr<FileRegion> GetTFLiteModelSectionFileRegion(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return delegate_->GetTFLiteModelSectionFileRegion(model_type);
  }

  absl::StatusOr<FileRegion> GetTFLiteModelSectionFileRegion(
      absl::string_view model_type) override {
    return delegate_->GetTFLiteModelSectionFileRegion(model_type);
  }

 private:
  std::unique_ptr<ModelResources> delegate_;
  bool has_vision_;
  bool has_audio_;
  std::optional<const proto::EmbeddingMetadata*> metadata_;
  absl::flat_hash_map<std::string, int> get_tflite_model_call_counts_;
  const litert::Model* vision_model_ = nullptr;
  const litert::Model* vision_adapter_model_ = nullptr;
  ModelResources* audio_resources_ = nullptr;
};

// Builds a dummy vision encoder model with one signature per entry in
// `signature_keys`. Each signature takes `images` of shape
// [1, num_tokens * 4, image_channels] and returns `features` of shape
// [1, num_tokens, feature_dim] via MEAN (over axes 1 and 2 with keep_dims=true)
// followed by TILE, so the runtime output shape matches the declared output
// shape for any `num_tokens`, `image_channels`, and `feature_dim`.
std::vector<uint8_t> BuildDummyVisionModelBuffer(
    const std::vector<std::string>& signature_keys,
    const std::vector<int32_t>& num_tokens_vec, int feature_dim,
    int image_channels = 3) {
  flatbuffers::FlatBufferBuilder builder;

  const flatbuffers::Offset<tflite::OperatorCode> mean_opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_MEAN);
  const flatbuffers::Offset<tflite::OperatorCode> tile_opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_TILE);
  const flatbuffers::Offset<
      flatbuffers::Vector<flatbuffers::Offset<tflite::OperatorCode>>>
      opcodes_vec = builder.CreateVector({mean_opcode, tile_opcode});

  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  // Buffer 0: empty buffer for non-constant tensors.
  buffers.push_back(tflite::CreateBuffer(builder));

  // Buffer 1: constant reduction axes {1, 2} shared by all subgraphs.
  constexpr std::array<int32_t, 2> kReduceAxes = {1, 2};
  buffers.push_back(tflite::CreateBuffer(
      builder,
      builder.CreateVector(reinterpret_cast<const uint8_t*>(kReduceAxes.data()),
                           sizeof(kReduceAxes))));

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;

  for (size_t i = 0; i < signature_keys.size(); ++i) {
    const int32_t num_tokens = num_tokens_vec[i];
    const std::vector<int32_t> image_dims = {1, num_tokens * 4, image_channels};
    const std::vector<int32_t> axes_dims = {2};
    const std::vector<int32_t> reduced_dims = {1, 1, 1};
    const std::vector<int32_t> shape_dims = {3};
    const std::vector<int32_t> output_dims = {1, num_tokens, feature_dim};

    const uint32_t shape_buffer_index = static_cast<uint32_t>(buffers.size());
    buffers.push_back(tflite::CreateBuffer(
        builder,
        builder.CreateVector(
            reinterpret_cast<const uint8_t*>(output_dims.data()),
            output_dims.size() * sizeof(int32_t))));

    const flatbuffers::Offset<tflite::Tensor> image_tensor =
        tflite::CreateTensor(builder, builder.CreateVector(image_dims),
                             tflite::TensorType_FLOAT32, /*buffer=*/0,
                             builder.CreateString(absl::StrCat("images_", i)));
    const flatbuffers::Offset<tflite::Tensor> axes_tensor =
        tflite::CreateTensor(builder, builder.CreateVector(axes_dims),
                             tflite::TensorType_INT32, /*buffer=*/1,
                             builder.CreateString(absl::StrCat("axes_", i)));
    const flatbuffers::Offset<tflite::Tensor> reduced_tensor =
        tflite::CreateTensor(builder, builder.CreateVector(reduced_dims),
                             tflite::TensorType_FLOAT32, /*buffer=*/0,
                             builder.CreateString(absl::StrCat("reduced_", i)));
    const flatbuffers::Offset<tflite::Tensor> shape_tensor =
        tflite::CreateTensor(
            builder, builder.CreateVector(shape_dims), tflite::TensorType_INT32,
            /*buffer=*/shape_buffer_index,
            builder.CreateString(absl::StrCat("out_shape_", i)));
    const flatbuffers::Offset<tflite::Tensor> features_tensor =
        tflite::CreateTensor(
            builder, builder.CreateVector(output_dims),
            tflite::TensorType_FLOAT32, /*buffer=*/0,
            builder.CreateString(absl::StrCat("features_", i)));
    const flatbuffers::Offset<
        flatbuffers::Vector<flatbuffers::Offset<tflite::Tensor>>>
        tensors_vec = builder.CreateVector({image_tensor, axes_tensor,
                                            reduced_tensor, shape_tensor,
                                            features_tensor});

    const std::vector<int32_t> mean_inputs = {0, 1};
    const std::vector<int32_t> mean_outputs = {2};
    const flatbuffers::Offset<tflite::Operator> mean_op =
        tflite::CreateOperator(
            builder, /*opcode_index=*/0, builder.CreateVector(mean_inputs),
            builder.CreateVector(mean_outputs),
            tflite::BuiltinOptions_ReducerOptions,
            tflite::CreateReducerOptions(builder, /*keep_dims=*/true).Union());

    const std::vector<int32_t> tile_inputs = {2, 3};
    const std::vector<int32_t> tile_outputs = {4};
    const flatbuffers::Offset<tflite::Operator> tile_op =
        tflite::CreateOperator(builder, /*opcode_index=*/1,
                               builder.CreateVector(tile_inputs),
                               builder.CreateVector(tile_outputs));

    const flatbuffers::Offset<
        flatbuffers::Vector<flatbuffers::Offset<tflite::Operator>>>
        ops_vec = builder.CreateVector({mean_op, tile_op});

    const std::vector<int32_t> sg_inputs = {0};
    const std::vector<int32_t> sg_outputs = {4};
    const flatbuffers::Offset<tflite::SubGraph> subgraph =
        tflite::CreateSubGraph(
            builder, tensors_vec, builder.CreateVector(sg_inputs),
            builder.CreateVector(sg_outputs), ops_vec,
            builder.CreateString(absl::StrCat("subgraph_", i)));
    subgraphs.push_back(subgraph);

    const flatbuffers::Offset<tflite::TensorMap> image_map =
        tflite::CreateTensorMap(builder, builder.CreateString("images"), 0);
    const flatbuffers::Offset<tflite::TensorMap> features_map =
        tflite::CreateTensorMap(builder, builder.CreateString("features"), 4);
    const flatbuffers::Offset<
        flatbuffers::Vector<flatbuffers::Offset<tflite::TensorMap>>>
        inputs_map_vec = builder.CreateVector({image_map});
    const flatbuffers::Offset<
        flatbuffers::Vector<flatbuffers::Offset<tflite::TensorMap>>>
        outputs_map_vec = builder.CreateVector({features_map});

    const flatbuffers::Offset<tflite::SignatureDef> sig_def =
        tflite::CreateSignatureDef(
            builder, inputs_map_vec, outputs_map_vec,
            builder.CreateString(signature_keys[i]), /*subgraph_index=*/i);
    sig_defs.push_back(sig_def);
  }

  const flatbuffers::Offset<
      flatbuffers::Vector<flatbuffers::Offset<tflite::SubGraph>>>
      subgraphs_vec = builder.CreateVector(subgraphs);
  const flatbuffers::Offset<
      flatbuffers::Vector<flatbuffers::Offset<tflite::SignatureDef>>>
      sig_defs_vec = builder.CreateVector(sig_defs);
  const flatbuffers::Offset<
      flatbuffers::Vector<flatbuffers::Offset<tflite::Buffer>>>
      buffers_vec = builder.CreateVector(buffers);

  const flatbuffers::Offset<tflite::Model> model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, subgraphs_vec,
      builder.CreateString("dummy_vision_model"), buffers_vec,
      /*metadata_buffer=*/0, /*metadata=*/0, sig_defs_vec);
  tflite::FinishModelBuffer(builder, model);

  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

absl::StatusOr<std::unique_ptr<ModelResources>> CreateTestModelResources(
    absl::string_view model_path) {
  LITERT_ASSIGN_OR_RETURN(auto model_file, ScopedFile::Open(model_path));
  LITERT_ASSIGN_OR_RETURN(auto loader,
                          LitertLmLoader::Create(std::move(model_file)));
  return ModelResourcesLitertLm::Create(std::move(loader));
}

absl::StatusOr<std::unique_ptr<OwnedEnvironment>> CreateTestEnvironment() {
  LITERT_ASSIGN_OR_RETURN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  return std::make_unique<OwnedEnvironment>(OwnedEnvironment{
      /*magic_number_configs_helper=*/nullptr, std::move(env)});
}

TEST(EmbeddingEngineImplTest, CreateWithNullResourcesFails) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  EXPECT_THAT(
      EmbeddingEngineImpl::Create(/*resources=*/nullptr, std::move(env),
                                  std::move(tokenizer), std::move(settings)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("ModelResources cannot be null.")));
}

TEST(EmbeddingEngineImplTest, CreateWithNullEnvironmentFails) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  auto tokenizer = std::make_unique<MockTokenizer>();

  EXPECT_THAT(
      EmbeddingEngineImpl::Create(std::move(resources), /*env=*/nullptr,
                                  std::move(tokenizer), std::move(settings)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("OwnedEnvironment cannot be null.")));
}

TEST(EmbeddingEngineImplTest, CreateWithNullTokenizerSuccess) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  // 3-arg overload without Tokenizer parameter.
  EXPECT_OK(EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                        std::move(settings)));

  // 4-arg overload with explicit nullptr Tokenizer.
  ASSERT_OK_AND_ASSIGN(auto resources2, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env2, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto settings2, EmbeddingEngineSettings::CreateDefault(
                                           model_assets, Backend::CPU));
  EXPECT_OK(EmbeddingEngineImpl::Create(std::move(resources2), std::move(env2),
                                        /*tokenizer=*/nullptr,
                                        std::move(settings2)));
}

TEST(EmbeddingEngineImplTest, CreateWithAsyncTokenizerFromResourcesSuccess) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  // The tokenizer is created from the resources on another thread while the
  // engine creates the executors from the same resources.
  std::future<absl::StatusOr<std::unique_ptr<Tokenizer>>> tokenizer_future =
      std::async(std::launch::async, [resources_ptr = resources.get()] {
        return resources_ptr->GetTokenizer();
      });
  EXPECT_OK(EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                        std::move(tokenizer_future),
                                        std::move(settings)));
}

TEST(EmbeddingEngineImplTest, CreateWithAsyncTokenizerErrorFails) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  std::future<absl::StatusOr<std::unique_ptr<Tokenizer>>> tokenizer_future =
      std::async(std::launch::async,
                 []() -> absl::StatusOr<std::unique_ptr<Tokenizer>> {
                   return absl::NotFoundError("No tokenizer.");
                 });
  EXPECT_THAT(
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer_future),
                                  std::move(settings)),
      StatusIs(absl::StatusCode::kNotFound, HasSubstr("No tokenizer.")));
}

TEST(EmbeddingEngineImplTest, CreateWithInvalidTokenizerFutureFails) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  EXPECT_THAT(EmbeddingEngineImpl::Create(
                  std::move(resources), std::move(env),
                  std::future<absl::StatusOr<std::unique_ptr<Tokenizer>>>(),
                  std::move(settings)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Tokenizer future must be valid.")));
}

// The task creating the tokenizer may borrow the model resources, so Create()
// must wait for it before returning, also when it fails.
TEST(EmbeddingEngineImplTest, CreateFailureWaitsForAsyncTokenizer) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  // Unlike the future of `std::async`, the future of a `std::promise` does not
  // block on destruction, so this checks that Create() itself waits.
  std::promise<absl::StatusOr<std::unique_ptr<Tokenizer>>> tokenizer_promise;
  std::atomic<bool> tokenizer_done = false;
  std::thread tokenizer_thread(
      [&tokenizer_promise, &tokenizer_done, resources_ptr = resources.get()] {
        absl::SleepFor(absl::Milliseconds(100));
        auto tokenizer = resources_ptr->GetTokenizer();
        tokenizer_done.store(true, std::memory_order_release);
        tokenizer_promise.set_value(std::move(tokenizer));
      });

  EXPECT_THAT(EmbeddingEngineImpl::Create(std::move(resources), /*env=*/nullptr,
                                          tokenizer_promise.get_future(),
                                          std::move(settings)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("OwnedEnvironment cannot be null.")));
  EXPECT_TRUE(tokenizer_done.load(std::memory_order_acquire));
  tokenizer_thread.join();
}

TEST(EmbeddingEngineImplTest, CreateWithSettingsAndBenchmarkRecordsTokenizer) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  settings.GetMutableBenchmarkParams();

  ASSERT_OK_AND_ASSIGN(auto engine,
                       EmbeddingEngineImpl::Create(std::move(settings)));

  auto benchmark_info = engine->GetBenchmarkInfo();
  ASSERT_TRUE(benchmark_info.has_value());
  const auto& init_phases = benchmark_info->GetInitPhases();
  EXPECT_THAT(init_phases, Contains(Key("Init Total")));
  EXPECT_THAT(init_phases, Contains(Key("Init Executor")));
  EXPECT_THAT(init_phases, Contains(Key("Init Tokenizer")));
}

TEST(EmbeddingEngineImplTest, CreateStreamingWeightsSuccess) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto file_stream, FileDataStream::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  EXPECT_OK(EmbeddingEngineImpl::CreateStreamingWeights(std::move(settings)));
}

// Regression test: on the CPU backend, the text encoder's external weights must
// be read into host memory rather than left as a weights stream, which only the
// GPU backends can consume.
TEST(EmbeddingEngineImplTest,
     CreateStreamingWeightsWithExternalWeightsOnCpuMatchesInlineWeights) {
  const std::string external_model_path =
      (std::filesystem::path(::testing::SrcDir()) /
       std::string(kTestEmbeddingExternalWeightsModelPath))
          .string();
  ASSERT_OK_AND_ASSIGN(auto file_stream,
                       FileDataStream::Create(external_model_path));
  ASSERT_OK_AND_ASSIGN(auto external_model_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(auto external_settings,
                       EmbeddingEngineSettings::CreateDefault(
                           external_model_assets, Backend::CPU));
  ASSERT_OK_AND_ASSIGN(auto external_engine,
                       EmbeddingEngineImpl::CreateStreamingWeights(
                           std::move(external_settings)));

  const std::string inline_model_path =
      (std::filesystem::path(::testing::SrcDir()) /
       std::string(kTestEmbeddingModelPath))
          .string();
  ASSERT_OK_AND_ASSIGN(auto inline_model_assets,
                       ModelAssets::Create(inline_model_path));
  ASSERT_OK_AND_ASSIGN(auto inline_resources,
                       CreateTestModelResources(inline_model_path));
  ASSERT_OK_AND_ASSIGN(auto inline_env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto inline_settings,
                       EmbeddingEngineSettings::CreateDefault(
                           inline_model_assets, Backend::CPU));
  ASSERT_OK_AND_ASSIGN(auto inline_engine,
                       EmbeddingEngineImpl::Create(std::move(inline_resources),
                                                   std::move(inline_env),
                                                   std::move(inline_settings)));

  EmbeddingOptions options;
  options.normalize = false;
  auto make_contents = []() -> absl::StatusOr<std::vector<InputData>> {
    LITERT_ASSIGN_OR_RETURN(auto token_tensor,
                            litert::support::Tokenizer::TokenIdsToTensorBuffer(
                                std::vector<int>{1, 2, 3}));
    std::vector<InputData> contents;
    contents.push_back(InputText(std::move(token_tensor)));
    return contents;
  };
  ASSERT_OK_AND_ASSIGN(auto external_contents, make_contents());
  ASSERT_OK_AND_ASSIGN(
      auto external_response,
      external_engine->ComputeEmbedding(external_contents, options));
  ASSERT_OK_AND_ASSIGN(auto inline_contents, make_contents());
  ASSERT_OK_AND_ASSIGN(auto inline_response, inline_engine->ComputeEmbedding(
                                                 inline_contents, options));

  EXPECT_FALSE(external_response.embedding.empty());
  EXPECT_THAT(external_response.embedding,
              Pointwise(FloatNear(1e-5), inline_response.embedding));
}

// Regression test: max_input_length coming from the embedding metadata must
// reach text encoder signature auto-selection on the streaming path.
TEST(EmbeddingEngineImplTest,
     CreateStreamingWeightsWithMetadataMaxInputLengthAutoSelectsSignatures) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto file_stream, FileDataStream::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  ASSERT_FALSE(settings.GetMaxInputLength().has_value());
  proto::EmbeddingMetadata metadata;
  metadata.set_max_input_length(128);
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(auto engine, EmbeddingEngineImpl::CreateStreamingWeights(
                                        std::move(settings)));
  ASSERT_NE(engine, nullptr);
  const auto& text_sig_info = engine->GetSelectedTextSignaturesInfo();
  ASSERT_TRUE(text_sig_info.has_value());
  EXPECT_FALSE(text_sig_info->signature_names.empty());
  for (int length : text_sig_info->signature_lengths) {
    EXPECT_EQ(length, 128);
  }
}

// Regression test: min_input_length must reach text encoder signature
// auto-selection on the streaming path, which used to drop it entirely.
TEST(EmbeddingEngineImplTest,
     CreateStreamingWeightsWithMetadataMinInputLengthAutoSelectsSignatures) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto file_stream, FileDataStream::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  ASSERT_FALSE(settings.GetMinInputLength().has_value());
  proto::EmbeddingMetadata metadata;
  metadata.set_min_input_length(128);
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(auto engine, EmbeddingEngineImpl::CreateStreamingWeights(
                                        std::move(settings)));
  ASSERT_NE(engine, nullptr);
  const auto& text_sig_info = engine->GetSelectedTextSignaturesInfo();
  ASSERT_TRUE(text_sig_info.has_value());
  EXPECT_FALSE(text_sig_info->signature_names.empty());
  for (int length : text_sig_info->signature_lengths) {
    EXPECT_GE(length, 128);
  }
}

TEST(EmbeddingEngineImplTest,
     CreateStreamingWeightsWithSettingsMinInputLengthAutoSelectsSignatures) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto file_stream, FileDataStream::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  settings.SetMinInputLength(128);

  ASSERT_OK_AND_ASSIGN(auto engine, EmbeddingEngineImpl::CreateStreamingWeights(
                                        std::move(settings)));
  ASSERT_NE(engine, nullptr);
  const auto& text_sig_info = engine->GetSelectedTextSignaturesInfo();
  ASSERT_TRUE(text_sig_info.has_value());
  EXPECT_FALSE(text_sig_info->signature_names.empty());
  for (int length : text_sig_info->signature_lengths) {
    EXPECT_GE(length, 128);
  }
}

TEST(EmbeddingEngineImplTest,
     CreateStreamingWeightsWithInvalidMinInputLengthReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto file_stream, FileDataStream::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  settings.SetMinInputLength(-1);

  EXPECT_THAT(EmbeddingEngineImpl::CreateStreamingWeights(std::move(settings)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EmbeddingEngineImplTest,
     CreateStreamingWeightsWithMinGreaterThanMaxReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto file_stream, FileDataStream::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  settings.SetMinInputLength(512);
  settings.SetMaxInputLength(128);

  EXPECT_THAT(EmbeddingEngineImpl::CreateStreamingWeights(std::move(settings)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EmbeddingEngineImplTest,
     CreateStreamingWeightsWithInvalidMaxInputLengthReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto file_stream, FileDataStream::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  settings.SetMaxInputLength(-1);

  EXPECT_THAT(EmbeddingEngineImpl::CreateStreamingWeights(std::move(settings)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EmbeddingEngineImplTest,
     CreateStreamingWeightsWithMaxInputLengthExceedingSignaturesReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto file_stream, FileDataStream::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  settings.SetMaxInputLength(1000);

  EXPECT_THAT(
      EmbeddingEngineImpl::CreateStreamingWeights(std::move(settings)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("exceeds maximum available signature length")));
}

TEST(EmbeddingEngineImplTest,
     CreateStreamingWeightsWithMinInputLengthExceedingSignaturesReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto file_stream, FileDataStream::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  settings.SetMinInputLength(1000);

  EXPECT_THAT(EmbeddingEngineImpl::CreateStreamingWeights(std::move(settings)),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(EmbeddingEngineImplTest,
     CreateWithNullTokenizerAndTokenStrInMetadataSuccess) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto real_resources,
                       CreateTestModelResources(model_path));
  proto::EmbeddingMetadata expected_metadata;
  expected_metadata.mutable_bos_token()->set_token_str("<bos>");
  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false,
      &expected_metadata);
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(auto engine, EmbeddingEngineImpl::Create(
                                        std::move(resources), std::move(env),
                                        std::move(settings)));
  auto* engine_impl = dynamic_cast<EmbeddingEngineImpl*>(engine.get());
  ASSERT_NE(engine_impl, nullptr);
  EXPECT_TRUE(engine_impl->GetSpecialTokens().bos_token_ids.empty());
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithNullTokenizerAndTokenIdsSuccess) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(auto engine, EmbeddingEngineImpl::Create(
                                        std::move(resources), std::move(env),
                                        std::move(settings)));

  ASSERT_OK_AND_ASSIGN(auto token_tensor,
                       litert::support::Tokenizer::TokenIdsToTensorBuffer(
                           std::vector<int>{1, 2, 3}));
  std::vector<InputData> contents;
  contents.push_back(InputText(std::move(token_tensor)));

  EmbeddingOptions options;
  options.normalize = false;

  ASSERT_OK_AND_ASSIGN(auto response,
                       engine->ComputeEmbedding(contents, options));
  EXPECT_FALSE(response.embedding.empty());
  EXPECT_EQ(response.input_length, 3);
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingBatchWithNullTokenizerAndTokenIdsSuccess) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(auto engine, EmbeddingEngineImpl::Create(
                                        std::move(resources), std::move(env),
                                        std::move(settings)));

  ASSERT_OK_AND_ASSIGN(auto token_tensor1,
                       litert::support::Tokenizer::TokenIdsToTensorBuffer(
                           std::vector<int>{1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(auto token_tensor2,
                       litert::support::Tokenizer::TokenIdsToTensorBuffer(
                           std::vector<int>{4, 5}));

  std::vector<std::vector<InputData>> batch_contents;
  std::vector<InputData> contents1;
  contents1.push_back(InputText(std::move(token_tensor1)));
  batch_contents.push_back(std::move(contents1));

  std::vector<InputData> contents2;
  contents2.push_back(InputText(std::move(token_tensor2)));
  batch_contents.push_back(std::move(contents2));

  EmbeddingOptions options;
  options.normalize = false;

  ASSERT_OK_AND_ASSIGN(auto responses,
                       engine->ComputeEmbeddingBatch(batch_contents, options));
  EXPECT_EQ(responses.size(), 2);
  EXPECT_FALSE(responses[0].embedding.empty());
  EXPECT_EQ(responses[0].input_length, 3);
  EXPECT_FALSE(responses[1].embedding.empty());
  EXPECT_EQ(responses[1].input_length, 2);
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithNullTokenizerAndRawTextFails) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(auto engine, EmbeddingEngineImpl::Create(
                                        std::move(resources), std::move(env),
                                        std::move(settings)));

  std::vector<InputData> contents;
  contents.push_back(InputText("hello world"));

  EmbeddingOptions options;
  options.normalize = false;

  EXPECT_THAT(engine->ComputeEmbedding(contents, options),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Raw text input requires a tokenizer, but no "
                                 "tokenizer was provided.")));
}

TEST(EmbeddingEngineImplTest, CreateSuccess) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  auto engine =
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings));
  EXPECT_OK(engine.status());
}

TEST(EmbeddingEngineImplTest, CreateWithBenchmarkEnabledSuccess) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  settings.GetMutableBenchmarkParams();

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  auto benchmark_info = engine->GetBenchmarkInfo();

  const auto& init_phases = benchmark_info->GetInitPhases();
  EXPECT_THAT(init_phases, Contains(Key("Init Total")));
  EXPECT_THAT(init_phases, Contains(Key("Init Executor")));
}

TEST(EmbeddingEngineImplTest, BenchmarkDisabledReturnsNulllopt) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  EXPECT_THAT(engine->GetBenchmarkInfo(), testing::Eq(std::nullopt));
}

TEST(EmbeddingEngineImplTest, CreateWithSettingsSuccess) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  auto engine = EmbeddingEngineImpl::Create(std::move(settings));
  EXPECT_OK(engine.status());
}

TEST(EmbeddingEngineImplTest, GetEmbeddingMetadataFromSettings) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  proto::EmbeddingMetadata expected_metadata;
  expected_metadata.mutable_embedding_model_type();
  settings.GetMutableEmbeddingMetadata() = expected_metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  const auto& metadata = engine->GetEmbeddingMetadata();
  ASSERT_TRUE(metadata.has_value());
  EXPECT_TRUE(metadata->has_embedding_model_type());
}

TEST(EmbeddingEngineImplTest, GetEmbeddingMetadataFromResources) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto real_resources,
                       CreateTestModelResources(model_path));
  proto::EmbeddingMetadata expected_metadata;
  expected_metadata.mutable_embedding_model_type();
  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false,
      &expected_metadata);
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  const auto& metadata = engine->GetEmbeddingMetadata();
  ASSERT_TRUE(metadata.has_value());
  EXPECT_TRUE(metadata->has_embedding_model_type());
}

TEST(EmbeddingEngineImplTest, GetEmbeddingMetadataNullByDefault) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto real_resources,
                       CreateTestModelResources(model_path));
  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false,
      /*metadata=*/nullptr);
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  const auto& metadata = engine->GetEmbeddingMetadata();
  EXPECT_FALSE(metadata.has_value());
}

TEST(EmbeddingEngineImplTest, DefaultEmbeddingOptions) {
  EmbeddingOptions options;
  EXPECT_TRUE(options.normalize);
  EXPECT_TRUE(options.insert_special_tokens);
  EXPECT_EQ(options.input_overflow_strategy, InputOverflowStrategy::kError);
  EXPECT_FALSE(options.vision_tokens_per_image.has_value());
  EXPECT_EQ(options.output_size, std::nullopt);
}

TEST(EmbeddingEngineImplTest, ComputeEmbeddingSuccess) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  MockTokenizer* mock_tokenizer = tokenizer.get();

  EXPECT_CALL(*mock_tokenizer, TextToTokenIds("hello"))
      .WillOnce(Return(std::vector<int>{1, 2, 3}));

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  std::vector<InputData> contents;
  contents.push_back(InputText(
      std::variant<std::string, ::litert::TensorBuffer>(std::string("hello"))));

  EmbeddingOptions options;
  options.normalize = false;

  ASSERT_OK_AND_ASSIGN(auto response,
                       engine->ComputeEmbedding(contents, options));
  EXPECT_FALSE(response.embedding.empty());
  EXPECT_EQ(response.input_length, 3);
  EXPECT_EQ(response.truncated_length, std::nullopt);
  EXPECT_EQ(response.num_chunks, 1);
}

TEST(EmbeddingEngineImplTest, ComputeEmbeddingWithNormalization) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  MockTokenizer* mock_tokenizer = tokenizer.get();

  EXPECT_CALL(*mock_tokenizer, TextToTokenIds("hello"))
      .WillOnce(Return(std::vector<int>{1, 2, 3}));

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  std::vector<InputData> contents;
  contents.push_back(InputText(
      std::variant<std::string, ::litert::TensorBuffer>(std::string("hello"))));

  EmbeddingOptions options;
  options.normalize = true;

  ASSERT_OK_AND_ASSIGN(auto response,
                       engine->ComputeEmbedding(contents, options));
  EXPECT_FALSE(response.embedding.empty());
  EXPECT_EQ(response.input_length, 3);
  EXPECT_EQ(response.truncated_length, std::nullopt);
  EXPECT_EQ(response.num_chunks, 1);

  float sum_sq = 0.0f;
  for (float val : response.embedding) {
    sum_sq += val * val;
  }
  EXPECT_NEAR(sum_sq, 1.0f, 1e-5f);
}

TEST(EmbeddingEngineImplTest, ComputeEmbeddingBatchSuccess) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  MockTokenizer* mock_tokenizer = tokenizer.get();

  EXPECT_CALL(*mock_tokenizer, TextToTokenIds("hello"))
      .WillOnce(Return(std::vector<int>{1, 2, 3}));
  EXPECT_CALL(*mock_tokenizer, TextToTokenIds("world"))
      .WillOnce(Return(std::vector<int>{4, 5}));

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  std::vector<std::vector<InputData>> batch_contents;
  std::vector<InputData> contents1;
  contents1.push_back(InputText(
      std::variant<std::string, ::litert::TensorBuffer>(std::string("hello"))));
  batch_contents.push_back(std::move(contents1));

  std::vector<InputData> contents2;
  contents2.push_back(InputText(
      std::variant<std::string, ::litert::TensorBuffer>(std::string("world"))));
  batch_contents.push_back(std::move(contents2));

  EmbeddingOptions options;
  options.normalize = false;

  ASSERT_OK_AND_ASSIGN(auto responses,
                       engine->ComputeEmbeddingBatch(batch_contents, options));
  EXPECT_EQ(responses.size(), 2);
  EXPECT_FALSE(responses[0].embedding.empty());
  EXPECT_EQ(responses[0].input_length, 3);
  EXPECT_EQ(responses[0].truncated_length, std::nullopt);
  EXPECT_EQ(responses[0].num_chunks, 1);
  EXPECT_FALSE(responses[1].embedding.empty());
  EXPECT_EQ(responses[1].input_length, 2);
  EXPECT_EQ(responses[1].truncated_length, std::nullopt);
  EXPECT_EQ(responses[1].num_chunks, 1);
}

TEST(EmbeddingEngineImplTest, ComputeEmbeddingWithBenchmarkEnabled) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  MockTokenizer* mock_tokenizer = tokenizer.get();

  EXPECT_CALL(*mock_tokenizer, TextToTokenIds("hello"))
      .WillOnce(Return(std::vector<int>{1, 2, 3}));

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  settings.GetMutableBenchmarkParams();

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  std::vector<InputData> contents;
  contents.push_back(InputText(
      std::variant<std::string, ::litert::TensorBuffer>(std::string("hello"))));

  EmbeddingOptions options;
  options.normalize = false;

  ASSERT_OK(engine->ComputeEmbedding(contents, options).status());

  auto benchmark_info = engine->GetBenchmarkInfo();
  ASSERT_TRUE(benchmark_info.has_value());
  EXPECT_EQ(benchmark_info->GetTotalPrefillTurns(), 1);
  ASSERT_OK_AND_ASSIGN(auto turn, benchmark_info->GetPrefillTurn(0));
  EXPECT_EQ(turn.num_tokens, 3);
  EXPECT_GT(turn.duration, absl::ZeroDuration());
}

TEST(EmbeddingEngineImplTest, ComputeEmbeddingWithNumPrefillTokens) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  MockTokenizer* mock_tokenizer = tokenizer.get();

  EXPECT_CALL(*mock_tokenizer, TextToTokenIds("hello"))
      .WillOnce(Return(std::vector<int>{1, 2, 3}));

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  settings.GetMutableBenchmarkParams().set_num_prefill_tokens(5);

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  std::vector<InputData> contents;
  contents.push_back(InputText(
      std::variant<std::string, ::litert::TensorBuffer>(std::string("hello"))));

  EmbeddingOptions options;
  options.normalize = false;

  ASSERT_OK(engine->ComputeEmbedding(contents, options).status());

  auto benchmark_info = engine->GetBenchmarkInfo();
  ASSERT_TRUE(benchmark_info.has_value());
  EXPECT_EQ(benchmark_info->GetTotalPrefillTurns(), 1);
  ASSERT_OK_AND_ASSIGN(auto turn, benchmark_info->GetPrefillTurn(0));
  EXPECT_EQ(turn.num_tokens, 5);
}

TEST(EmbeddingEngineImplTest, ComputeEmbeddingBatchWithBenchmarkEnabled) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  MockTokenizer* mock_tokenizer = tokenizer.get();

  EXPECT_CALL(*mock_tokenizer, TextToTokenIds("hello"))
      .WillOnce(Return(std::vector<int>{1, 2, 3}));
  EXPECT_CALL(*mock_tokenizer, TextToTokenIds("world"))
      .WillOnce(Return(std::vector<int>{4, 5}));

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  settings.GetMutableBenchmarkParams();

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  std::vector<std::vector<InputData>> batch_contents;
  std::vector<InputData> contents1;
  contents1.push_back(InputText(
      std::variant<std::string, ::litert::TensorBuffer>(std::string("hello"))));
  batch_contents.push_back(std::move(contents1));

  std::vector<InputData> contents2;
  contents2.push_back(InputText(
      std::variant<std::string, ::litert::TensorBuffer>(std::string("world"))));
  batch_contents.push_back(std::move(contents2));

  EmbeddingOptions options;
  options.normalize = false;

  ASSERT_OK(engine->ComputeEmbeddingBatch(batch_contents, options).status());

  auto benchmark_info = engine->GetBenchmarkInfo();
  ASSERT_TRUE(benchmark_info.has_value());
  EXPECT_EQ(benchmark_info->GetTotalPrefillTurns(), 1);
  ASSERT_OK_AND_ASSIGN(auto turn, benchmark_info->GetPrefillTurn(0));
  EXPECT_EQ(turn.num_tokens, 5);
  EXPECT_GT(turn.duration, absl::ZeroDuration());
}

class FakeImagePreprocessor : public ::litert::support::ImagePreprocessor {
 public:
  explicit FakeImagePreprocessor(::litert::TensorBuffer tensor_buffer)
      : tensor_buffer_(std::move(tensor_buffer)) {}

  absl::StatusOr<InputImage> Preprocess(
      const InputImage& input_image,
      const ::litert::support::ImagePreprocessParameter& parameter) override {
    last_parameter_ = parameter;
    LITERT_ASSIGN_OR_RETURN(auto duplicate, tensor_buffer_.Duplicate());
    return InputImage(std::move(duplicate));
  }

  const std::optional<::litert::support::ImagePreprocessParameter>&
  GetLastParameter() const {
    return last_parameter_;
  }

 private:
  ::litert::TensorBuffer tensor_buffer_;
  std::optional<::litert::support::ImagePreprocessParameter> last_parameter_;
};

absl::StatusOr<::litert::TensorBuffer> CreateDummyTensorBuffer(
    const ::litert::Environment& env, const std::vector<int>& dimensions) {
  size_t num_elements = 1;
  for (int dim : dimensions) {
    num_elements *= dim;
  }
  ::litert::RankedTensorType tensor_type(
      ::litert::ElementType::Float32,
      ::litert::Layout(
          ::litert::Dimensions(dimensions.begin(), dimensions.end())));
  auto tensor = ::litert::TensorBuffer::CreateManaged(
      env, ::litert::TensorBufferType::kHostMemory, tensor_type,
      num_elements * sizeof(float));
  if (!tensor.HasValue()) {
    return absl::InternalError("Failed to create tensor buffer");
  }
  return std::move(*tensor);
}

TEST(EmbeddingEngineImplTest,
     CreateWithVisionModelButNoVisionSettingsSucceedsButComputeFails) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto real_resources,
                       CreateTestModelResources(model_path));
  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/true, /*has_audio=*/false);
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  std::vector<InputData> contents;
  contents.push_back(InputImage("dummy"));

  EmbeddingOptions options;
  options.normalize = false;

  EXPECT_THAT(engine->ComputeEmbedding(contents, options),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Vision executor is not available")));
}

TEST(EmbeddingEngineImplTest,
     CreateWithAudioModelButNoAudioSettingsSucceedsButComputeFails) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto real_resources,
                       CreateTestModelResources(model_path));
  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/true);
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  std::vector<InputData> contents;
  contents.push_back(InputAudio(std::string("dummy")));

  EmbeddingOptions options;
  options.normalize = false;

  EXPECT_THAT(engine->ComputeEmbedding(contents, options),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Audio executor is not available")));
}

TEST(EmbeddingEngineImplTest, MultimodalEncodersAreReadDuringCreateByDefault) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto real_resources,
                       CreateTestModelResources(model_path));
  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false);
  FakeModelResources* resources_ptr = resources.get();
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU,
                                          /*vision_backend=*/Backend::CPU,
                                          /*audio_backend=*/Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  EXPECT_GT(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_VISION_ENCODER),
            0);
  EXPECT_GT(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW),
            0);
}

TEST(EmbeddingEngineImplTest,
     LazyLoadMultimodalEncodersDefersEncoderLoadToFirstUse) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto real_resources,
                       CreateTestModelResources(model_path));
  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false);
  FakeModelResources* resources_ptr = resources.get();
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU,
                                          /*vision_backend=*/Backend::CPU,
                                          /*audio_backend=*/Backend::CPU));
  settings.SetLazyLoadMultimodalEncoders(true);

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  // Neither encoder is read while the engine is created.
  EXPECT_EQ(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_VISION_ENCODER),
            0);
  EXPECT_EQ(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW),
            0);

  EmbeddingOptions options;
  options.normalize = false;

  // The first image input triggers the load of the vision encoder. The test
  // model does not bundle one, so the request fails, but only after the engine
  // attempted to read the vision encoder.
  std::vector<InputData> image_contents;
  image_contents.push_back(InputImage("dummy"));
  EXPECT_THAT(engine->ComputeEmbedding(image_contents, options),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Vision executor is not available")));
  EXPECT_GT(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_VISION_ENCODER),
            0);
  EXPECT_EQ(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW),
            0);

  // Likewise, the first audio input triggers the load of the audio encoder.
  std::vector<InputData> audio_contents;
  audio_contents.push_back(InputAudio(std::string("dummy")));
  EXPECT_THAT(engine->ComputeEmbedding(audio_contents, options),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Audio executor is not available")));
  EXPECT_GT(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW),
            0);
}

TEST(EmbeddingEngineImplTest,
     LazyLoadMultimodalEncodersSuccessfullyCompilesVisionOnFirstImage) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto real_resources,
                       CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  auto vision_buffer =
      BuildDummyVisionModelBuffer({"vision_70"}, {70}, /*feature_dim=*/64);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto vision_model,
      ::litert::Model::CreateFromBuffer(
          env->env, ::litert::BufferRef<uint8_t>(vision_buffer.data(),
                                                 vision_buffer.size())));

  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false,
      /*metadata=*/std::nullopt, /*vision_model=*/&vision_model);
  FakeModelResources* resources_ptr = resources.get();

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU,
                                          /*vision_backend=*/Backend::CPU,
                                          /*audio_backend=*/Backend::CPU));
  settings.SetVisionTokensPerImage(70);
  settings.SetLazyLoadMultimodalEncoders(true);

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  // Right after Create(), the vision encoder is not compiled and signature info
  // is std::nullopt.
  EXPECT_EQ(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_VISION_ENCODER),
            0);
  EXPECT_FALSE(engine->GetSelectedVisionSignatureInfo().has_value());

  EmbeddingOptions options;
  options.normalize = false;

  // Process the first image. The vision encoder is lazily loaded and compiled,
  // and the signature info becomes populated.
  std::vector<InputData> image_contents;
  image_contents.push_back(InputImage("dummy"));
  (void)engine->ComputeEmbedding(image_contents, options);

  EXPECT_TRUE(engine->GetSelectedVisionSignatureInfo().has_value());
  EXPECT_EQ(engine->GetSelectedVisionSignatureInfo()->max_num_patches, 70);
  const int call_count_after_first = resources_ptr->GetTFLiteModelCallCount(
      proto::LlmMetadata::TF_LITE_VISION_ENCODER);
  EXPECT_GT(call_count_after_first, 0);

  // Subsequent image inputs reuse the compiled vision executor without
  // reloading.
  (void)engine->ComputeEmbedding(image_contents, options);
  EXPECT_EQ(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_VISION_ENCODER),
            call_count_after_first);
}

TEST(EmbeddingEngineImplTest, UnloadVisionEncoderReloadsOnNextImage) {
  const std::string model_path = (std::filesystem::path(::testing::SrcDir()) /
                                  std::string(kTestEmbeddingModelPath))
                                     .string();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> real_resources,
                       CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OwnedEnvironment> env,
                       CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  // The dummy vision encoder produces embeddings of the same dimension as the
  // input embeddings of the text encoder in the test embedding model, so that
  // the image embeddings can be fed to the text encoder.
  constexpr int kTextEncoderInputEmbeddingDim = 512;
  constexpr int kVisionTokensPerImage = 70;
  const std::vector<uint8_t> vision_buffer = BuildDummyVisionModelBuffer(
      {"vision_70"}, {kVisionTokensPerImage},
      /*feature_dim=*/kTextEncoderInputEmbeddingDim,
      /*image_channels=*/kTextEncoderInputEmbeddingDim);
  LITERT_ASSERT_OK_AND_ASSIGN(
      ::litert::Model vision_model,
      ::litert::Model::CreateFromBuffer(
          env->env, ::litert::BufferRef<uint8_t>(vision_buffer.data(),
                                                 vision_buffer.size())));

  // Declared before the input tensor buffers so that it is destroyed after
  // them: the engine takes the ownership of `env`, and a TensorBuffer created
  // from `env` calls into the environment when it is destroyed.
  std::unique_ptr<EmbeddingEngine> engine;

  // A pre-processed image matching the input of the dummy vision encoder, so
  // that the request succeeds end-to-end without an image preprocessor.
  ASSERT_OK_AND_ASSIGN(
      ::litert::TensorBuffer images_tensor,
      CreateDummyTensorBuffer(env->env, {1, kVisionTokensPerImage * 4,
                                         kTextEncoderInputEmbeddingDim}));
  absl::flat_hash_map<std::string, ::litert::TensorBuffer> image_tensor_map;
  image_tensor_map.emplace("images", std::move(images_tensor));
  std::vector<InputData> image_contents;
  image_contents.push_back(InputImage(std::move(image_tensor_map)));

  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false,
      /*metadata=*/std::nullopt, /*vision_model=*/&vision_model);
  FakeModelResources* resources_ptr = resources.get();

  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(
      EmbeddingEngineSettings settings,
      EmbeddingEngineSettings::CreateDefault(model_assets, Backend::CPU,
                                             /*vision_backend=*/Backend::CPU,
                                             /*audio_backend=*/Backend::CPU));
  settings.SetVisionTokensPerImage(kVisionTokensPerImage);
  settings.SetLazyLoadMultimodalEncoders(true);

  ASSERT_OK_AND_ASSIGN(
      engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  // Unloading encoders that are not loaded yet is a no-op.
  EXPECT_OK(engine->UnloadVisionEncoder());
  EXPECT_OK(engine->UnloadAudioEncoder());
  EXPECT_EQ(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_VISION_ENCODER),
            0);

  EmbeddingOptions options;
  options.normalize = false;

  // The first image input loads the vision encoder.
  EXPECT_OK(engine->ComputeEmbedding(image_contents, options));
  const int call_count_after_load = resources_ptr->GetTFLiteModelCallCount(
      proto::LlmMetadata::TF_LITE_VISION_ENCODER);
  EXPECT_GT(call_count_after_load, 0);

  // After the vision encoder is unloaded, the next image input reloads it from
  // the model resources, which are still alive, and runs it successfully.
  EXPECT_OK(engine->UnloadVisionEncoder());
  EXPECT_OK(engine->ComputeEmbedding(image_contents, options));
  EXPECT_GT(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_VISION_ENCODER),
            call_count_after_load);
  EXPECT_TRUE(engine->GetSelectedVisionSignatureInfo().has_value());
  EXPECT_EQ(engine->GetSelectedVisionSignatureInfo()->max_num_patches,
            kVisionTokensPerImage);
}

TEST(EmbeddingEngineImplTest, UnloadAudioEncoderReloadsOnNextAudio) {
  const std::string model_path = (std::filesystem::path(::testing::SrcDir()) /
                                  std::string(kTestEmbeddingModelPath))
                                     .string();
  const std::string audio_model_path =
      (std::filesystem::path(::testing::SrcDir()) /
       std::string(kTestAudioModelPath))
          .string();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> real_resources,
                       CreateTestModelResources(model_path));
  // Serves the audio encoder and adapter of the dummy audio model.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> audio_resources,
                       CreateTestModelResources(audio_model_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OwnedEnvironment> env,
                       CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  // Declared before the input tensor buffers so that it is destroyed after
  // them: the engine takes the ownership of `env`, and a TensorBuffer created
  // from `env` calls into the environment when it is destroyed.
  std::unique_ptr<EmbeddingEngine> engine;

  // A pre-processed mel spectrogram matching the input of the dummy audio
  // encoder ([1, sequence_length, frequency_slots]).
  ASSERT_OK_AND_ASSIGN(::litert::TensorBuffer spectrogram_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 10, 8}));
  std::vector<InputData> audio_contents;
  audio_contents.push_back(InputAudio(std::move(spectrogram_tensor)));

  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false);
  resources->SetAudioResources(audio_resources.get());
  FakeModelResources* resources_ptr = resources.get();

  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(
      EmbeddingEngineSettings settings,
      EmbeddingEngineSettings::CreateDefault(model_assets, Backend::CPU,
                                             /*vision_backend=*/Backend::CPU,
                                             /*audio_backend=*/Backend::CPU));
  settings.SetLazyLoadMultimodalEncoders(true);

  ASSERT_OK_AND_ASSIGN(
      engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_EQ(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW),
            0);

  EmbeddingOptions options;
  options.normalize = false;

  // The dummy audio model produces 6-dimensional embeddings, while the text
  // encoder of the test embedding model takes 512-dimensional ones. So each
  // request fails when the audio embeddings are fed to the text encoder, which
  // happens only after the audio encoder was loaded and run successfully.
  const auto fails_in_text_encoder = StatusIs(
      absl::StatusCode::kInvalidArgument,
      HasSubstr("The embedding buffer is not large enough to contain the "
                "number of requested tokens."));

  // The first audio input loads the audio encoder.
  EXPECT_THAT(engine->ComputeEmbedding(audio_contents, options),
              fails_in_text_encoder);
  const int call_count_after_load = resources_ptr->GetTFLiteModelCallCount(
      proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW);
  EXPECT_GT(call_count_after_load, 0);

  // Subsequent audio inputs reuse the loaded audio encoder, which shows that
  // it was loaded successfully.
  EXPECT_THAT(engine->ComputeEmbedding(audio_contents, options),
              fails_in_text_encoder);
  EXPECT_EQ(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW),
            call_count_after_load);

  // After the audio encoder is unloaded, the next audio input reloads it from
  // the model resources, which are still alive, and runs it.
  EXPECT_OK(engine->UnloadAudioEncoder());
  EXPECT_THAT(engine->ComputeEmbedding(audio_contents, options),
              fails_in_text_encoder);
  const int call_count_after_reload = resources_ptr->GetTFLiteModelCallCount(
      proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW);
  EXPECT_GT(call_count_after_reload, call_count_after_load);

  // The reloaded audio encoder is reused as well.
  EXPECT_THAT(engine->ComputeEmbedding(audio_contents, options),
              fails_in_text_encoder);
  EXPECT_EQ(resources_ptr->GetTFLiteModelCallCount(
                proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW),
            call_count_after_reload);
}

TEST(EmbeddingEngineImplTest, UnloadEncodersRequiresLazyLoading) {
  const std::string model_path = (std::filesystem::path(::testing::SrcDir()) /
                                  std::string(kTestEmbeddingModelPath))
                                     .string();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> real_resources,
                       CreateTestModelResources(model_path));
  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OwnedEnvironment> env,
                       CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(
      EmbeddingEngineSettings settings,
      EmbeddingEngineSettings::CreateDefault(model_assets, Backend::CPU,
                                             /*vision_backend=*/Backend::CPU,
                                             /*audio_backend=*/Backend::CPU));
  ASSERT_FALSE(settings.GetLazyLoadMultimodalEncoders());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<EmbeddingEngine> engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  EXPECT_THAT(engine->UnloadVisionEncoder(),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("requires lazy loading")));
  EXPECT_THAT(engine->UnloadAudioEncoder(),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("requires lazy loading")));
}

class FakeEmbeddingExecutor : public EmbeddingExecutorBase {
 public:
  using EmbeddingExecutorBase::ComputeEmbedding;
  using EmbeddingExecutorBase::ComputeEmbeddingBatch;

  absl::StatusOr<EmbeddingOutput> ComputeEmbedding(
      const ExecutorInputs& inputs,
      const ComputeEmbeddingOptions& options) override {
    auto text_token_ids = inputs.GetTextTokenIdsPtr();
    int input_length = 0;
    if (text_token_ids.ok() && *text_token_ids != nullptr) {
      auto span = ReferTensorBufferAsSpan<int>(**text_token_ids);
      if (span.HasValue()) {
        last_token_ids_.assign(span->begin(), span->end());
        input_length = static_cast<int>(last_token_ids_.size());
      }
    }
    last_options_ = options;
    return EmbeddingOutput{
        .embedding = std::vector<float>{1.0f, 2.0f, 3.0f},
        .input_length = input_length,
        .truncated_length = std::nullopt,
        .num_chunks = 1,
    };
  }

  absl::StatusOr<std::vector<EmbeddingOutput>> ComputeEmbeddingBatch(
      const std::vector<ExecutorInputs>& batch_inputs,
      const ComputeEmbeddingOptions& options) override {
    batch_sizes_.push_back(batch_inputs.size());
    std::vector<EmbeddingOutput> results;
    for (const auto& inputs : batch_inputs) {
      LITERT_ASSIGN_OR_RETURN(auto result, ComputeEmbedding(inputs, options));
      results.push_back(std::move(result));
    }
    return results;
  }

  // The size of every batch passed to `ComputeEmbeddingBatch`.
  const std::vector<size_t>& GetBatchSizes() const { return batch_sizes_; }

  absl::string_view ExecutorBackendName() const override { return "Fake"; }

  absl::StatusOr<std::vector<int>> GetExpectedInputDimension() const override {
    return std::vector<int>{1, 512};
  }

  absl::StatusOr<int> GetEmbeddingDimension() const override {
    return embedding_dimension_;
  }

  // Sets the value returned by `GetEmbeddingDimension`, e.g. -1 for a dynamic
  // output dimension.
  void SetEmbeddingDimension(int embedding_dimension) {
    embedding_dimension_ = embedding_dimension;
  }

  ::litert::Environment* GetEnvironment() const override { return nullptr; }

  const std::vector<int>& GetLastTokenIds() const { return last_token_ids_; }

  const ComputeEmbeddingOptions& GetLastOptions() const {
    return last_options_;
  }

  absl::Status StartProfiling() override { return absl::OkStatus(); }

  absl::StatusOr<ExecutorStats> StopProfiling() override {
    ExecutorStats stats;
    stats.module_name = "Embedding";
    stats.Accumulate(kTotalLatency, absl::Milliseconds(10));
    return stats;
  }

 private:
  std::vector<int> last_token_ids_;
  ComputeEmbeddingOptions last_options_;
  std::vector<size_t> batch_sizes_;
  int embedding_dimension_ = 3;
};

class FakeVisionExecutor : public VisionExecutor {
 public:
  absl::StatusOr<ExecutorVisionData> Encode(
      const ::litert::TensorBuffer& input_image_tensor) override {
    struct alignas(::litert::kHostMemoryBufferAlignment) {
      float d[12] = {1.0f, 2.0f, 3.0f, 4.0f,  5.0f,  6.0f,
                     7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
    } data;
    auto tensor = ::litert::TensorBuffer::CreateFromHostMemory(
        ::litert::RankedTensorType(
            ::litert::ElementType::Float32,
            ::litert::Layout(::litert::Dimensions({1, 4, 3}))),
        data.d, sizeof(data.d));
    if (!tensor.HasValue()) {
      return absl::InternalError("Failed to create tensor buffer");
    }
    return ExecutorVisionData(std::move(*tensor), std::nullopt);
  }

  absl::StatusOr<ExecutorVisionData> Encode(
      const absl::flat_hash_map<std::string, ::litert::TensorBuffer>&
          input_tensors) override {
    return absl::UnimplementedError("Not implemented.");
  }

  absl::StatusOr<std::vector<int>> GetExpectedInputDimension() const override {
    return std::vector<int>{1, 224, 224, 3};
  }

  absl::Status StartProfiling() override { return absl::OkStatus(); }

  absl::StatusOr<ExecutorStats> StopProfiling() override {
    ExecutorStats stats;
    stats.module_name = "Vision";
    stats.Accumulate(kTotalLatency, absl::Milliseconds(5));
    return stats;
  }
};

class FakeAudioExecutor : public AudioExecutor {
 public:
  absl::StatusOr<ExecutorAudioData> Encode(
      const ::litert::TensorBuffer& spectrogram_tensor) override {
    struct alignas(::litert::kHostMemoryBufferAlignment) {
      float d[9] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f};
    } data;
    auto tensor = ::litert::TensorBuffer::CreateFromHostMemory(
        ::litert::RankedTensorType(
            ::litert::ElementType::Float32,
            ::litert::Layout(::litert::Dimensions({1, 1, 3, 3}))),
        data.d, sizeof(data.d));
    if (!tensor.HasValue()) {
      return absl::InternalError("Failed to create tensor buffer");
    }
    return ExecutorAudioData(std::move(*tensor), std::nullopt,
                             /*valid_tokens=*/3);
  }

  absl::Status StartProfiling() override { return absl::OkStatus(); }

  absl::StatusOr<ExecutorStats> StopProfiling() override {
    ExecutorStats stats;
    stats.module_name = "Audio";
    stats.Accumulate(kTotalLatency, absl::Milliseconds(3));
    return stats;
  }
};

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithInsertSpecialTokensImageTrue) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto image_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 224, 224, 3}));
  auto tokenizer = std::make_unique<MockTokenizer>();
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  SpecialTokens special_tokens;
  special_tokens.start_of_image_token_ids = {101};
  special_tokens.end_of_image_token_ids = {102};

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor),
                             std::make_unique<FakeVisionExecutor>(),
                             /*audio_executor=*/nullptr,
                             /*benchmark_info=*/std::nullopt, special_tokens);

  std::vector<InputData> contents;
  contents.push_back(InputImage(std::move(image_tensor)));

  EmbeddingOptions options;
  options.insert_special_tokens = true;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  EXPECT_THAT(raw_executor->GetLastTokenIds(),
              ElementsAre(101, -1, -1, -1, -1, 102));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithInsertSpecialTokensImageFalse) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto image_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 224, 224, 3}));
  auto tokenizer = std::make_unique<MockTokenizer>();
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  SpecialTokens special_tokens;
  special_tokens.start_of_image_token_ids = {101};
  special_tokens.end_of_image_token_ids = {102};

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor),
                             std::make_unique<FakeVisionExecutor>(),
                             /*audio_executor=*/nullptr,
                             /*benchmark_info=*/std::nullopt, special_tokens);

  std::vector<InputData> contents;
  contents.push_back(InputImage(std::move(image_tensor)));

  EmbeddingOptions options;
  options.insert_special_tokens = false;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  EXPECT_THAT(raw_executor->GetLastTokenIds(), ElementsAre(-1, -1, -1, -1));
}

TEST(EmbeddingEngineImplTest, ComputeEmbeddingWithOutputSize) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ON_CALL(*tokenizer, TextToTokenIds(::testing::_))
      .WillByDefault(Return(std::vector<int>{1, 2, 3}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor));

  std::vector<InputData> contents;
  contents.push_back(InputText(std::string("hello")));

  EmbeddingOptions options;
  options.normalize = false;
  options.output_size = 2;

  ASSERT_OK_AND_ASSIGN(auto response,
                       engine.ComputeEmbedding(contents, options));
  EXPECT_THAT(response.embedding, ElementsAre(1.0f, 2.0f));
}

TEST(EmbeddingEngineImplTest, ComputeEmbeddingWithOutputSizeAndNormalization) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ON_CALL(*tokenizer, TextToTokenIds(::testing::_))
      .WillByDefault(Return(std::vector<int>{1, 2, 3}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor));

  std::vector<InputData> contents;
  contents.push_back(InputText(std::string("hello")));

  EmbeddingOptions options;
  options.normalize = true;
  options.output_size = 2;

  ASSERT_OK_AND_ASSIGN(auto response,
                       engine.ComputeEmbedding(contents, options));
  ASSERT_EQ(response.embedding.size(), 2);
  const float norm = std::sqrt(1.0f * 1.0f + 2.0f * 2.0f);
  EXPECT_NEAR(response.embedding[0], 1.0f / norm, 1e-5f);
  EXPECT_NEAR(response.embedding[1], 2.0f / norm, 1e-5f);
  const float sum_sq = response.embedding[0] * response.embedding[0] +
                       response.embedding[1] * response.embedding[1];
  EXPECT_NEAR(sum_sq, 1.0f, 1e-5f);
}

TEST(EmbeddingEngineImplTest, ComputeEmbeddingWithOutputSizeEqualToDefault) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ON_CALL(*tokenizer, TextToTokenIds(::testing::_))
      .WillByDefault(Return(std::vector<int>{1, 2, 3}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor));

  std::vector<InputData> contents;
  contents.push_back(InputText(std::string("hello")));

  EmbeddingOptions options;
  options.normalize = false;
  options.output_size = 3;

  ASSERT_OK_AND_ASSIGN(auto response,
                       engine.ComputeEmbedding(contents, options));
  EXPECT_THAT(response.embedding, ElementsAre(1.0f, 2.0f, 3.0f));
}

TEST(EmbeddingEngineImplTest, ComputeEmbeddingWithOutputSizeZero) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ON_CALL(*tokenizer, TextToTokenIds(::testing::_))
      .WillByDefault(Return(std::vector<int>{1, 2, 3}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor));

  std::vector<InputData> contents;
  contents.push_back(InputText(std::string("hello")));

  EmbeddingOptions options;
  options.output_size = 0;

  ASSERT_OK_AND_ASSIGN(auto response,
                       engine.ComputeEmbedding(contents, options));
  EXPECT_TRUE(response.embedding.empty());
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithOutputSizeNegativeReturnsError) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ON_CALL(*tokenizer, TextToTokenIds(::testing::_))
      .WillByDefault(Return(std::vector<int>{1, 2, 3}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor));

  std::vector<InputData> contents;
  contents.push_back(InputText(std::string("hello")));

  EmbeddingOptions options;
  options.output_size = -1;

  EXPECT_THAT(engine.ComputeEmbedding(contents, options),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("cannot be negative")));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithOutputSizeLargerThanDefaultReturnsError) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ON_CALL(*tokenizer, TextToTokenIds(::testing::_))
      .WillByDefault(Return(std::vector<int>{1, 2, 3}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor));

  std::vector<InputData> contents;
  contents.push_back(InputText(std::string("hello")));

  EmbeddingOptions options;
  options.output_size = 5;

  EXPECT_THAT(
      engine.ComputeEmbedding(contents, options),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("cannot be larger than default output embedding size")));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingBatchWithOutputSizeAndNormalization) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ON_CALL(*tokenizer, TextToTokenIds(::testing::_))
      .WillByDefault(Return(std::vector<int>{1, 2, 3}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor));

  std::vector<std::vector<InputData>> contents;
  std::vector<InputData> contents1;
  contents1.push_back(InputText(std::string("hello")));
  contents.push_back(std::move(contents1));
  std::vector<InputData> contents2;
  contents2.push_back(InputText(std::string("world")));
  contents.push_back(std::move(contents2));

  EmbeddingOptions options;
  options.normalize = true;
  options.output_size = 2;

  ASSERT_OK_AND_ASSIGN(auto responses,
                       engine.ComputeEmbeddingBatch(contents, options));
  ASSERT_EQ(responses.size(), 2);
  const float norm = std::sqrt(1.0f * 1.0f + 2.0f * 2.0f);
  for (const auto& response : responses) {
    ASSERT_EQ(response.embedding.size(), 2);
    EXPECT_NEAR(response.embedding[0], 1.0f / norm, 1e-5f);
    EXPECT_NEAR(response.embedding[1], 2.0f / norm, 1e-5f);
  }
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingBatchPassesTextRequestsToExecutorInOneCall) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ON_CALL(*tokenizer, TextToTokenIds(::testing::_))
      .WillByDefault(Return(std::vector<int>{1, 2, 3}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  const FakeEmbeddingExecutor* executor = fake_embedding_executor.get();

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor));

  std::vector<std::vector<InputData>> contents(3);
  for (auto& request : contents) {
    request.push_back(InputText(std::string("hello")));
  }

  ASSERT_OK_AND_ASSIGN(auto responses, engine.ComputeEmbeddingBatch(
                                           contents, EmbeddingOptions()));
  EXPECT_EQ(responses.size(), 3);
  EXPECT_THAT(executor->GetBatchSizes(), ElementsAre(3));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingBatchWithImageRequestKeepsResponseOrder) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto image_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 224, 224, 3}));
  auto tokenizer = std::make_unique<MockTokenizer>();
  ON_CALL(*tokenizer, TextToTokenIds(::testing::Eq("text a")))
      .WillByDefault(Return(std::vector<int>{1, 2}));
  ON_CALL(*tokenizer, TextToTokenIds(::testing::Eq("text b")))
      .WillByDefault(Return(std::vector<int>{3, 4, 5, 6, 7}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  const FakeEmbeddingExecutor* executor = fake_embedding_executor.get();

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor),
                             std::make_unique<FakeVisionExecutor>());

  std::vector<std::vector<InputData>> contents(3);
  contents[0].push_back(InputText(std::string("text a")));
  contents[1].push_back(InputImage(std::move(image_tensor)));
  contents[2].push_back(InputText(std::string("text b")));

  EmbeddingOptions options;
  options.insert_special_tokens = false;
  ASSERT_OK_AND_ASSIGN(auto responses,
                       engine.ComputeEmbeddingBatch(contents, options));
  ASSERT_EQ(responses.size(), 3);
  EXPECT_EQ(responses[0].input_length, 2);
  // FakeVisionExecutor generates 4 soft tokens.
  EXPECT_EQ(responses[1].input_length, 4);
  EXPECT_EQ(responses[2].input_length, 5);
  // The image request runs on its own; the two text requests are batched.
  EXPECT_THAT(executor->GetBatchSizes(), ElementsAre(2));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingBatchPassesTextRequestsToExecutorInBoundedWindows) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ON_CALL(*tokenizer, TextToTokenIds(::testing::_))
      .WillByDefault(Return(std::vector<int>{1, 2, 3}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  const FakeEmbeddingExecutor* executor = fake_embedding_executor.get();

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor));

  constexpr size_t kWindow =
      EmbeddingEngineImpl::kMaxTextRequestsPerExecutorBatch;
  std::vector<std::vector<InputData>> contents(2 * kWindow + 1);
  for (auto& request : contents) {
    request.push_back(InputText(std::string("hello")));
  }

  ASSERT_OK_AND_ASSIGN(auto responses, engine.ComputeEmbeddingBatch(
                                           contents, EmbeddingOptions()));
  EXPECT_EQ(responses.size(), contents.size());
  EXPECT_THAT(executor->GetBatchSizes(), ElementsAre(kWindow, kWindow, 1));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingBatchWithInvalidOutputSizeFailsBeforeRunning) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ON_CALL(*tokenizer, TextToTokenIds(::testing::_))
      .WillByDefault(Return(std::vector<int>{1, 2, 3}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  const FakeEmbeddingExecutor* executor = fake_embedding_executor.get();

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor));

  std::vector<std::vector<InputData>> contents(2);
  for (auto& request : contents) {
    request.push_back(InputText(std::string("hello")));
  }

  EmbeddingOptions options;
  options.output_size = 5;
  EXPECT_THAT(
      engine.ComputeEmbeddingBatch(contents, options),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("cannot be larger than default output embedding size")));
  options.output_size = -1;
  EXPECT_THAT(engine.ComputeEmbeddingBatch(contents, options),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("cannot be negative")));
  EXPECT_THAT(executor->GetBatchSizes(), IsEmpty());
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingBatchWithDynamicEmbeddingDimensionChecksOutputSizeLate) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  ON_CALL(*tokenizer, TextToTokenIds(::testing::_))
      .WillByDefault(Return(std::vector<int>{1, 2, 3}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  fake_embedding_executor->SetEmbeddingDimension(-1);

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor));

  std::vector<std::vector<InputData>> contents(2);
  for (auto& request : contents) {
    request.push_back(InputText(std::string("hello")));
  }

  // The fake executor returns 3-dimensional embeddings.
  EmbeddingOptions options;
  options.output_size = 2;
  ASSERT_OK_AND_ASSIGN(auto responses,
                       engine.ComputeEmbeddingBatch(contents, options));
  ASSERT_EQ(responses.size(), 2);
  for (const auto& response : responses) {
    EXPECT_EQ(response.embedding.size(), 2);
  }

  options.output_size = 5;
  EXPECT_THAT(
      engine.ComputeEmbeddingBatch(contents, options),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("cannot be larger than default output embedding size")));
  options.output_size = -1;
  EXPECT_THAT(engine.ComputeEmbeddingBatch(contents, options),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("cannot be negative")));
}

TEST(EmbeddingEngineImplTest, ComputeEmbeddingWithRawImageSuccess) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto image_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 224, 224, 3}));
  auto tokenizer = std::make_unique<MockTokenizer>();
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  auto fake_image_preprocessor =
      std::make_unique<FakeImagePreprocessor>(std::move(image_tensor));
  auto* raw_image_preprocessor = fake_image_preprocessor.get();

  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 2520,
      .pooling_kernel_size = 3,
  });

  EmbeddingEngineImpl engine(
      std::move(env), std::move(tokenizer), std::move(fake_embedding_executor),
      std::make_unique<FakeVisionExecutor>(),
      /*audio_executor=*/nullptr,
      /*benchmark_info=*/std::nullopt,
      /*special_tokens=*/{},
      std::move(fake_image_preprocessor), parameter);

  std::vector<InputData> contents;
  contents.push_back(InputImage(std::string("raw_image_bytes")));

  EmbeddingOptions options;
  options.insert_special_tokens = false;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  EXPECT_THAT(raw_executor->GetLastTokenIds(), ElementsAre(-1, -1, -1, -1));
  ASSERT_TRUE(raw_image_preprocessor->GetLastParameter().has_value());
  EXPECT_EQ(raw_image_preprocessor->GetLastParameter()
                ->GetPatchifyConfig()
                ->patch_width,
            16);
  EXPECT_EQ(raw_image_preprocessor->GetLastParameter()
                ->GetPatchifyConfig()
                ->patch_height,
            16);
  EXPECT_EQ(raw_image_preprocessor->GetLastParameter()
                ->GetPatchifyConfig()
                ->max_num_patches,
            2520);
  EXPECT_EQ(raw_image_preprocessor->GetLastParameter()
                ->GetPatchifyConfig()
                ->pooling_kernel_size,
            3);
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithRawImageOverridingVisionTokensPerImage) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto image_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 224, 224, 3}));
  auto tokenizer = std::make_unique<MockTokenizer>();
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  auto fake_image_preprocessor =
      std::make_unique<FakeImagePreprocessor>(std::move(image_tensor));
  auto* raw_image_preprocessor = fake_image_preprocessor.get();

  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 2520,
      .pooling_kernel_size = 3,
  });

  EmbeddingEngineImpl engine(
      std::move(env), std::move(tokenizer), std::move(fake_embedding_executor),
      std::make_unique<FakeVisionExecutor>(),
      /*audio_executor=*/nullptr,
      /*benchmark_info=*/std::nullopt,
      /*special_tokens=*/{}, std::move(fake_image_preprocessor), parameter);

  std::vector<InputData> contents;
  contents.push_back(InputImage(std::string("raw_image_bytes")));

  EmbeddingOptions options;
  options.insert_special_tokens = false;
  options.vision_tokens_per_image = 70;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  EXPECT_THAT(raw_executor->GetLastTokenIds(), ElementsAre(-1, -1, -1, -1));
  ASSERT_TRUE(raw_image_preprocessor->GetLastParameter().has_value());
  EXPECT_EQ(raw_image_preprocessor->GetLastParameter()
                ->GetPatchifyConfig()
                ->patch_width,
            16);
  EXPECT_EQ(raw_image_preprocessor->GetLastParameter()
                ->GetPatchifyConfig()
                ->patch_height,
            16);
  // max_num_patches = vision_tokens_per_image (70) * pooling_kernel_size^2 (9)
  // = 630.
  EXPECT_EQ(raw_image_preprocessor->GetLastParameter()
                ->GetPatchifyConfig()
                ->max_num_patches,
            630);
  EXPECT_EQ(raw_image_preprocessor->GetLastParameter()
                ->GetPatchifyConfig()
                ->pooling_kernel_size,
            3);
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithInvalidVisionTokensPerImageFails) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto image_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 224, 224, 3}));
  auto tokenizer = std::make_unique<MockTokenizer>();
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto fake_image_preprocessor =
      std::make_unique<FakeImagePreprocessor>(std::move(image_tensor));

  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 2520,
      .pooling_kernel_size = 3,
  });

  EmbeddingEngineImpl engine(
      std::move(env), std::move(tokenizer), std::move(fake_embedding_executor),
      std::make_unique<FakeVisionExecutor>(),
      /*audio_executor=*/nullptr,
      /*benchmark_info=*/std::nullopt,
      /*special_tokens=*/{}, std::move(fake_image_preprocessor), parameter);

  std::vector<InputData> contents;
  contents.push_back(InputImage(std::string("raw_image_bytes")));

  EmbeddingOptions options_zero;
  options_zero.vision_tokens_per_image = 0;
  EXPECT_THAT(engine.ComputeEmbedding(contents, options_zero),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EmbeddingOptions options_negative;
  options_negative.vision_tokens_per_image = -5;
  EXPECT_THAT(engine.ComputeEmbedding(contents, options_negative),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithRawImageNoPreprocessorFails) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();

  ImagePreprocessParameter parameter;
  EmbeddingEngineImpl engine(
      std::move(env), std::move(tokenizer), std::move(fake_embedding_executor),
      std::make_unique<FakeVisionExecutor>(),
      /*audio_executor=*/nullptr,
      /*benchmark_info=*/std::nullopt,
      /*special_tokens=*/{},
      /*image_preprocessor=*/nullptr, parameter);

  std::vector<InputData> contents;
  contents.push_back(InputImage(std::string("raw_image_bytes")));

  EmbeddingOptions options;
  EXPECT_THAT(engine.ComputeEmbedding(contents, options),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Image preprocessor is not available")));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithRawImageNoPreprocessParameterFails) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto image_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 224, 224, 3}));
  auto tokenizer = std::make_unique<MockTokenizer>();
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto fake_image_preprocessor =
      std::make_unique<FakeImagePreprocessor>(std::move(image_tensor));

  EmbeddingEngineImpl engine(
      std::move(env), std::move(tokenizer), std::move(fake_embedding_executor),
      std::make_unique<FakeVisionExecutor>(),
      /*audio_executor=*/nullptr,
      /*benchmark_info=*/std::nullopt,
      /*special_tokens=*/{},
      std::move(fake_image_preprocessor),
      /*image_preprocess_parameter=*/std::nullopt);

  std::vector<InputData> contents;
  contents.push_back(InputImage(std::string("raw_image_bytes")));

  EmbeddingOptions options;
  EXPECT_THAT(
      engine.ComputeEmbedding(contents, options),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("Image preprocess parameter is not available")));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithRawImageAndInsertSpecialTokens) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto image_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 224, 224, 3}));
  auto tokenizer = std::make_unique<MockTokenizer>();
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  auto fake_image_preprocessor =
      std::make_unique<FakeImagePreprocessor>(std::move(image_tensor));

  SpecialTokens special_tokens;
  special_tokens.start_of_image_token_ids = {101};
  special_tokens.end_of_image_token_ids = {102};

  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 2520,
      .pooling_kernel_size = 3,
  });

  EmbeddingEngineImpl engine(
      std::move(env), std::move(tokenizer), std::move(fake_embedding_executor),
      std::make_unique<FakeVisionExecutor>(),
      /*audio_executor=*/nullptr,
      /*benchmark_info=*/std::nullopt, special_tokens,
      std::move(fake_image_preprocessor), parameter);

  std::vector<InputData> contents;
  contents.push_back(InputImage(std::string("raw_image_bytes")));

  EmbeddingOptions options;
  options.insert_special_tokens = true;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  EXPECT_THAT(raw_executor->GetLastTokenIds(),
              ElementsAre(101, -1, -1, -1, -1, 102));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithInsertSpecialTokensAudioTrue) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto audio_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 1, 100, 80}));
  auto tokenizer = std::make_unique<MockTokenizer>();
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  SpecialTokens special_tokens;
  special_tokens.start_of_audio_token_ids = {201};
  special_tokens.end_of_audio_token_ids = {202};

  EmbeddingEngineImpl engine(
      std::move(env), std::move(tokenizer), std::move(fake_embedding_executor),
      /*vision_executor=*/nullptr, std::make_unique<FakeAudioExecutor>(),
      /*benchmark_info=*/std::nullopt, special_tokens);

  std::vector<InputData> contents;
  contents.push_back(InputAudio(std::move(audio_tensor)));

  EmbeddingOptions options;
  options.insert_special_tokens = true;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  EXPECT_THAT(raw_executor->GetLastTokenIds(),
              ElementsAre(201, -2, -2, -2, 202));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithInsertSpecialTokensAudioFalse) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto audio_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 1, 100, 80}));
  auto tokenizer = std::make_unique<MockTokenizer>();
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  SpecialTokens special_tokens;
  special_tokens.start_of_audio_token_ids = {201};
  special_tokens.end_of_audio_token_ids = {202};

  EmbeddingEngineImpl engine(
      std::move(env), std::move(tokenizer), std::move(fake_embedding_executor),
      /*vision_executor=*/nullptr, std::make_unique<FakeAudioExecutor>(),
      /*benchmark_info=*/std::nullopt, special_tokens);

  std::vector<InputData> contents;
  contents.push_back(InputAudio(std::move(audio_tensor)));

  EmbeddingOptions options;
  options.insert_special_tokens = false;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  EXPECT_THAT(raw_executor->GetLastTokenIds(), ElementsAre(-2, -2, -2));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithInsertSpecialTokensMultimodal) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto image_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 224, 224, 3}));
  ASSERT_OK_AND_ASSIGN(auto audio_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 1, 100, 80}));
  auto tokenizer = std::make_unique<MockTokenizer>();
  EXPECT_CALL(*tokenizer, TextToTokenIds("hello"))
      .WillRepeatedly(Return(std::vector<int>{1, 2}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  SpecialTokens special_tokens;
  special_tokens.start_of_image_token_ids = {101};
  special_tokens.end_of_image_token_ids = {102};
  special_tokens.start_of_audio_token_ids = {201};
  special_tokens.end_of_audio_token_ids = {202};

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor),
                             std::make_unique<FakeVisionExecutor>(),
                             std::make_unique<FakeAudioExecutor>(),
                             /*benchmark_info=*/std::nullopt, special_tokens);

  std::vector<InputData> contents;
  contents.push_back(InputText(std::string("hello")));
  contents.push_back(InputImage(std::move(image_tensor)));
  contents.push_back(InputAudio(std::move(audio_tensor)));

  EmbeddingOptions options;
  options.insert_special_tokens = true;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  EXPECT_THAT(
      raw_executor->GetLastTokenIds(),
      ElementsAre(1, 2, 101, -1, -1, -1, -1, 102, 201, -2, -2, -2, 202));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithInsertSpecialTokensImageEndOfVisionSubmodel) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto image_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 224, 224, 3}));
  auto tokenizer = std::make_unique<MockTokenizer>();
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  SpecialTokens special_tokens;
  special_tokens.start_of_image_token_ids = {101};
  special_tokens.end_of_image_token_ids = {102};
  special_tokens.has_end_of_vision_model = true;

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor),
                             std::make_unique<FakeVisionExecutor>(),
                             /*audio_executor=*/nullptr,
                             /*benchmark_info=*/std::nullopt, special_tokens);

  std::vector<InputData> contents;
  contents.push_back(InputImage(std::move(image_tensor)));

  EmbeddingOptions options;
  options.insert_special_tokens = true;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  EXPECT_THAT(raw_executor->GetLastTokenIds(),
              ElementsAre(101, -1, -1, -1, -1, -3));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithInsertSpecialTokensAudioEndOfAudioSubmodel) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto audio_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 1, 100, 80}));
  auto tokenizer = std::make_unique<MockTokenizer>();
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  SpecialTokens special_tokens;
  special_tokens.start_of_audio_token_ids = {201};
  special_tokens.end_of_audio_token_ids = {202};
  special_tokens.has_end_of_audio_model = true;

  EmbeddingEngineImpl engine(
      std::move(env), std::move(tokenizer), std::move(fake_embedding_executor),
      /*vision_executor=*/nullptr, std::make_unique<FakeAudioExecutor>(),
      /*benchmark_info=*/std::nullopt, special_tokens);

  std::vector<InputData> contents;
  contents.push_back(InputAudio(std::move(audio_tensor)));

  EmbeddingOptions options;
  options.insert_special_tokens = true;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  EXPECT_THAT(raw_executor->GetLastTokenIds(),
              ElementsAre(201, -2, -2, -2, -4));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithInsertSpecialTokensBosEosTrue) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  EXPECT_CALL(*tokenizer, TextToTokenIds("hello"))
      .WillRepeatedly(Return(std::vector<int>{10, 11}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  SpecialTokens special_tokens;
  special_tokens.bos_token_ids = {2};
  special_tokens.eos_token_ids = {1};

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor),
                             /*vision_executor=*/nullptr,
                             /*audio_executor=*/nullptr,
                             /*benchmark_info=*/std::nullopt, special_tokens);

  std::vector<InputData> contents;
  contents.push_back(InputText(std::string("hello")));

  EmbeddingOptions options;
  options.insert_special_tokens = true;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  EXPECT_THAT(raw_executor->GetLastTokenIds(), ElementsAre(2, 10, 11, 1));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithInsertSpecialTokensBosEosFalse) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  EXPECT_CALL(*tokenizer, TextToTokenIds("hello"))
      .WillRepeatedly(Return(std::vector<int>{10, 11}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  SpecialTokens special_tokens;
  special_tokens.bos_token_ids = {2};
  special_tokens.eos_token_ids = {1};

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor),
                             /*vision_executor=*/nullptr,
                             /*audio_executor=*/nullptr,
                             /*benchmark_info=*/std::nullopt, special_tokens);

  std::vector<InputData> contents;
  contents.push_back(InputText(std::string("hello")));

  EmbeddingOptions options;
  options.insert_special_tokens = false;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  EXPECT_THAT(raw_executor->GetLastTokenIds(), ElementsAre(10, 11));
  EXPECT_THAT(raw_executor->GetLastOptions().eos_token_ids, ElementsAre());
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithInsertSpecialTokensPassesEosTokenIdsToExecutor) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  EXPECT_CALL(*tokenizer, TextToTokenIds("hello"))
      .WillRepeatedly(Return(std::vector<int>{10, 11}));
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  SpecialTokens special_tokens;
  special_tokens.bos_token_ids = {2};
  special_tokens.eos_token_ids = {1};

  EmbeddingEngineImpl engine(std::move(env), std::move(tokenizer),
                             std::move(fake_embedding_executor),
                             /*vision_executor=*/nullptr,
                             /*audio_executor=*/nullptr,
                             /*benchmark_info=*/std::nullopt, special_tokens);

  std::vector<InputData> contents;
  contents.push_back(InputText(std::string("hello")));

  EmbeddingOptions options;
  options.insert_special_tokens = true;
  options.input_overflow_strategy = InputOverflowStrategy::kTruncate;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  EXPECT_THAT(raw_executor->GetLastTokenIds(), ElementsAre(2, 10, 11, 1));
  EXPECT_THAT(raw_executor->GetLastOptions().eos_token_ids, ElementsAre(1));
  EXPECT_EQ(raw_executor->GetLastOptions().input_overflow_strategy,
            InputOverflowStrategy::kTruncate);
}

TEST(EmbeddingEngineImplTest,
     CreateWithEmbeddingMetadataExtractsSpecialTokens) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  EXPECT_CALL(*tokenizer, TextToTokenIds("<eos>"))
      .WillRepeatedly(Return(std::vector<int>{1}));
  EXPECT_CALL(*tokenizer, TextToTokenIds("<image|>"))
      .WillRepeatedly(Return(std::vector<int>{102}));
  EXPECT_CALL(*tokenizer, TextToTokenIds("<|audio>"))
      .WillRepeatedly(Return(std::vector<int>{201}));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  proto::EmbeddingMetadata metadata;
  metadata.mutable_bos_token()->mutable_token_ids()->add_ids(2);
  metadata.mutable_eos_token()->set_token_str("<eos>");
  auto* gemma_v2 =
      metadata.mutable_embedding_model_type()->mutable_embedding_gemma_v2();
  gemma_v2->mutable_start_of_image_token()->mutable_token_ids()->add_ids(101);
  gemma_v2->mutable_end_of_image_token()->set_token_str("<image|>");
  gemma_v2->mutable_start_of_audio_token()->set_token_str("<|audio>");
  gemma_v2->mutable_end_of_audio_token()->mutable_token_ids()->add_ids(202);
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  auto* engine_impl = dynamic_cast<EmbeddingEngineImpl*>(engine.get());
  ASSERT_NE(engine_impl, nullptr);
  EXPECT_THAT(engine_impl->GetSpecialTokens().bos_token_ids, ElementsAre(2));
  EXPECT_THAT(engine_impl->GetSpecialTokens().eos_token_ids, ElementsAre(1));
  EXPECT_THAT(engine_impl->GetSpecialTokens().start_of_image_token_ids,
              ElementsAre(101));
  EXPECT_THAT(engine_impl->GetSpecialTokens().end_of_image_token_ids,
              ElementsAre(102));
  EXPECT_THAT(engine_impl->GetSpecialTokens().start_of_audio_token_ids,
              ElementsAre(201));
  EXPECT_THAT(engine_impl->GetSpecialTokens().end_of_audio_token_ids,
              ElementsAre(202));
}

TEST(EmbeddingEngineImplTest,
     CreateWithNullTokenizerDoesNotExtractSpecialTokens) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  proto::EmbeddingMetadata metadata;
  metadata.mutable_bos_token()->mutable_token_ids()->add_ids(2);
  metadata.mutable_eos_token()->set_token_str("<eos>");
  auto* gemma_v2 =
      metadata.mutable_embedding_model_type()->mutable_embedding_gemma_v2();
  gemma_v2->mutable_start_of_image_token()->mutable_token_ids()->add_ids(101);
  gemma_v2->mutable_end_of_image_token()->set_token_str("<image|>");
  gemma_v2->mutable_start_of_audio_token()->set_token_str("<|audio>");
  gemma_v2->mutable_end_of_audio_token()->mutable_token_ids()->add_ids(202);
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(auto engine, EmbeddingEngineImpl::Create(
                                        std::move(resources), std::move(env),
                                        std::move(settings)));

  auto* engine_impl = dynamic_cast<EmbeddingEngineImpl*>(engine.get());
  ASSERT_NE(engine_impl, nullptr);
  EXPECT_TRUE(engine_impl->GetSpecialTokens().bos_token_ids.empty());
  EXPECT_TRUE(engine_impl->GetSpecialTokens().eos_token_ids.empty());
  EXPECT_TRUE(engine_impl->GetSpecialTokens().start_of_image_token_ids.empty());
  EXPECT_TRUE(engine_impl->GetSpecialTokens().end_of_image_token_ids.empty());
  EXPECT_TRUE(engine_impl->GetSpecialTokens().start_of_audio_token_ids.empty());
  EXPECT_TRUE(engine_impl->GetSpecialTokens().end_of_audio_token_ids.empty());
}

TEST(EmbeddingEngineImplTest,
     CreateWithEmbeddingMetadataExtractsImagePreprocessParameter) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  proto::EmbeddingMetadata metadata;
  auto* gemma_v2 =
      metadata.mutable_embedding_model_type()->mutable_embedding_gemma_v2();
  gemma_v2->set_patch_width(16);
  gemma_v2->set_patch_height(16);
  gemma_v2->set_max_num_patches(2520);
  gemma_v2->set_pooling_kernel_size(3);
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  auto* engine_impl = dynamic_cast<EmbeddingEngineImpl*>(engine.get());
  ASSERT_NE(engine_impl, nullptr);
  EXPECT_NE(engine_impl->GetImagePreprocessor(), nullptr);
  ASSERT_TRUE(engine_impl->GetImagePreprocessParameter().has_value());
  const auto& param = *engine_impl->GetImagePreprocessParameter();
  ASSERT_TRUE(param.GetPatchifyConfig().has_value());
  EXPECT_EQ(param.GetPatchifyConfig()->patch_width, 16);
  EXPECT_EQ(param.GetPatchifyConfig()->patch_height, 16);
  EXPECT_EQ(param.GetPatchifyConfig()->max_num_patches, 2520);
  EXPECT_EQ(param.GetPatchifyConfig()->pooling_kernel_size, 3);
}

TEST(EmbeddingEngineImplTest,
     CreateWithEmbeddingMetadataExtractsAudioPreprocessor) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  proto::EmbeddingMetadata metadata;
  auto* miniaudio = metadata.mutable_audio_preprocessor()->mutable_miniaudio();
  miniaudio->set_sample_rate_hz(16000);
  miniaudio->set_num_channels(1);
  miniaudio->set_frame_length(320);
  miniaudio->set_hop_length(160);
  miniaudio->set_fft_length(512);
  miniaudio->set_input_scale(1.0);
  miniaudio->set_pre_emphasis_factor(0.0);
  miniaudio->set_num_mel_bins(128);
  miniaudio->set_mel_low_hz(0.0);
  miniaudio->set_mel_high_hz(8000.0);
  miniaudio->set_mel_floor(1e-3);
  miniaudio->set_normalize_mel(false);
  miniaudio->set_add_floor_to_mel_before_log(true);
  miniaudio->set_semicausal_padding(true);
  miniaudio->set_non_zero_hanning(false);
  miniaudio->set_periodic_hanning(true);
  miniaudio->set_fft_padding_type(
      proto::MiniAudioPreprocessorConfig::FFT_PADDING_TYPE_CENTER);
  miniaudio->set_skip_mel_spectrogram_extraction(false);
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  auto* engine_impl = dynamic_cast<EmbeddingEngineImpl*>(engine.get());
  ASSERT_NE(engine_impl, nullptr);
  EXPECT_NE(engine_impl->GetAudioPreprocessor(), nullptr);
}

TEST(EmbeddingEngineImplTest,
     CreateWithEmbeddingGemmaV2WithoutAudioConfigUsesDefaultGemma4Config) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  proto::EmbeddingMetadata metadata;
  // Set model type to embedding_gemma_v2 without audio_preprocessor config.
  metadata.mutable_embedding_model_type()->mutable_embedding_gemma_v2();
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  auto* engine_impl = dynamic_cast<EmbeddingEngineImpl*>(engine.get());
  ASSERT_NE(engine_impl, nullptr);
  EXPECT_NE(engine_impl->GetAudioPreprocessor(), nullptr);
}

TEST(EmbeddingEngineImplTest,
     CreateWithoutAudioParametersDoesNotInitializeAudioPreprocessor) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  proto::EmbeddingMetadata metadata;
  // Metadata has generic_model and no audio_preprocessor.
  metadata.mutable_embedding_model_type()->mutable_generic_model();
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  auto* engine_impl = dynamic_cast<EmbeddingEngineImpl*>(engine.get());
  ASSERT_NE(engine_impl, nullptr);
  EXPECT_EQ(engine_impl->GetAudioPreprocessor(), nullptr);
}

TEST(EmbeddingEngineImplTest,
     CreateWithoutVisionParametersDoesNotInitializeImagePreprocessor) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  proto::EmbeddingMetadata metadata;
  // Metadata has no vision parameters.
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));

  auto* engine_impl = dynamic_cast<EmbeddingEngineImpl*>(engine.get());
  ASSERT_NE(engine_impl, nullptr);
  EXPECT_EQ(engine_impl->GetImagePreprocessor(), nullptr);
  EXPECT_EQ(engine_impl->GetImagePreprocessParameter(), std::nullopt);
}

TEST(EmbeddingEngineImplTest,
     Profiling_BenchmarkInfo_AutoRecordsExecutorStats) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();
  EXPECT_CALL(*tokenizer, TextToTokenIds("hello"))
      .WillRepeatedly(Return(std::vector<int>{1, 2}));
  ASSERT_OK_AND_ASSIGN(auto image_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 224, 224, 3}));
  ASSERT_OK_AND_ASSIGN(auto audio_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 1, 100, 80}));

  EmbeddingEngineImpl engine(
      std::move(env), std::move(tokenizer),
      std::make_unique<FakeEmbeddingExecutor>(),
      std::make_unique<FakeVisionExecutor>(),
      std::make_unique<FakeAudioExecutor>(),
      /*benchmark_info=*/BenchmarkInfo((proto::BenchmarkParams())),
      /*special_tokens=*/{});

  std::vector<InputData> contents;
  contents.push_back(InputText(std::string("hello")));
  contents.push_back(InputImage(std::move(image_tensor)));
  contents.push_back(InputAudio(std::move(audio_tensor)));

  EmbeddingOptions options;
  options.insert_special_tokens = false;
  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());

  auto benchmark_info = engine.GetBenchmarkInfo();
  ASSERT_TRUE(benchmark_info.has_value());
  ASSERT_TRUE(benchmark_info->GetExecutorStats().has_value());
  const auto& stats = *benchmark_info->GetExecutorStats();
  EXPECT_EQ(stats.module_name, "Embedding");
  EXPECT_EQ(stats.GetTotalLatency(), absl::Milliseconds(10));
  ASSERT_EQ(stats.substats.size(), 2);
  EXPECT_EQ(stats.substats[0].module_name, "Vision");
  EXPECT_EQ(stats.substats[0].GetTotalLatency(), absl::Milliseconds(5));
  EXPECT_EQ(stats.substats[1].module_name, "Audio");
  EXPECT_EQ(stats.substats[1].GetTotalLatency(), absl::Milliseconds(3));
}

TEST(EmbeddingEngineImplTest, CreateWithMaxInputLengthAutoSelectsSignatures) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  settings.SetMaxInputLength(128);

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_NE(engine, nullptr);
  const auto& text_sig_info = engine->GetSelectedTextSignaturesInfo();
  ASSERT_TRUE(text_sig_info.has_value());
  EXPECT_FALSE(text_sig_info->signature_names.empty());
  EXPECT_EQ(engine->GetSelectedVisionSignatureInfo(), std::nullopt);
}

TEST(EmbeddingEngineImplTest,
     CreateWithMetadataMaxInputLengthAutoSelectsSignatures) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  proto::EmbeddingMetadata metadata;
  metadata.set_max_input_length(128);
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_NE(engine, nullptr);
  const auto& text_sig_info = engine->GetSelectedTextSignaturesInfo();
  ASSERT_TRUE(text_sig_info.has_value());
  EXPECT_FALSE(text_sig_info->signature_names.empty());
  EXPECT_EQ(engine->GetSelectedVisionSignatureInfo(), std::nullopt);
}

TEST(EmbeddingEngineImplTest,
     CreateWithResourceMetadataMaxInputLengthAutoSelectsSignatures) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto real_resources,
                       CreateTestModelResources(model_path));
  proto::EmbeddingMetadata metadata;
  metadata.set_max_input_length(128);
  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false,
      &metadata);
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_NE(engine, nullptr);
  const auto& text_sig_info = engine->GetSelectedTextSignaturesInfo();
  ASSERT_TRUE(text_sig_info.has_value());
  EXPECT_FALSE(text_sig_info->signature_names.empty());
}

TEST(EmbeddingEngineImplTest,
     CreateWithSettingsMaxInputLengthOverridesMetadata) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  proto::EmbeddingMetadata metadata;
  metadata.set_max_input_length(64);
  settings.GetMutableEmbeddingMetadata() = metadata;
  settings.SetMaxInputLength(128);

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_NE(engine, nullptr);
  const auto& text_sig_info = engine->GetSelectedTextSignaturesInfo();
  ASSERT_TRUE(text_sig_info.has_value());
  EXPECT_FALSE(text_sig_info->signature_names.empty());
}

TEST(EmbeddingEngineImplTest,
     CreateWithInvalidMetadataMaxInputLengthReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  proto::EmbeddingMetadata metadata;
  metadata.set_max_input_length(-1);
  settings.GetMutableEmbeddingMetadata() = metadata;

  EXPECT_THAT(
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EmbeddingEngineImplTest,
     CreateWithMetadataMinInputLengthAutoSelectsSignatures) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  proto::EmbeddingMetadata metadata;
  metadata.set_min_input_length(128);
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_NE(engine, nullptr);
  const auto& text_sig_info = engine->GetSelectedTextSignaturesInfo();
  ASSERT_TRUE(text_sig_info.has_value());
  EXPECT_FALSE(text_sig_info->signature_names.empty());
  for (int length : text_sig_info->signature_lengths) {
    EXPECT_GE(length, 128);
  }
}

TEST(EmbeddingEngineImplTest,
     CreateWithResourceMetadataMinInputLengthAutoSelectsSignatures) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto real_resources,
                       CreateTestModelResources(model_path));
  proto::EmbeddingMetadata metadata;
  metadata.set_min_input_length(128);
  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false,
      &metadata);
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_NE(engine, nullptr);
  const auto& text_sig_info = engine->GetSelectedTextSignaturesInfo();
  ASSERT_TRUE(text_sig_info.has_value());
  EXPECT_FALSE(text_sig_info->signature_names.empty());
  for (int length : text_sig_info->signature_lengths) {
    EXPECT_GE(length, 128);
  }
}

TEST(EmbeddingEngineImplTest,
     CreateWithSettingsMinInputLengthOverridesMetadata) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  proto::EmbeddingMetadata metadata;
  metadata.set_min_input_length(64);
  settings.GetMutableEmbeddingMetadata() = metadata;
  settings.SetMinInputLength(128);

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_NE(engine, nullptr);
  const auto& text_sig_info = engine->GetSelectedTextSignaturesInfo();
  ASSERT_TRUE(text_sig_info.has_value());
  EXPECT_FALSE(text_sig_info->signature_names.empty());
  for (int length : text_sig_info->signature_lengths) {
    EXPECT_GE(length, 128);
  }
}

TEST(EmbeddingEngineImplTest,
     CreateWithZeroMetadataMinInputLengthAutoSelectsSignatures) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  proto::EmbeddingMetadata metadata;
  metadata.set_min_input_length(0);
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_NE(engine, nullptr);
  const auto& text_sig_info = engine->GetSelectedTextSignaturesInfo();
  ASSERT_TRUE(text_sig_info.has_value());
  EXPECT_FALSE(text_sig_info->signature_names.empty());
  for (int length : text_sig_info->signature_lengths) {
    EXPECT_GE(length, 0);
  }
}

TEST(EmbeddingEngineImplTest,
     CreateWithInvalidMetadataMinInputLengthReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  proto::EmbeddingMetadata metadata;
  metadata.set_min_input_length(-1);
  settings.GetMutableEmbeddingMetadata() = metadata;

  EXPECT_THAT(
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EmbeddingEngineImplTest,
     CreateWithoutAutoSelectionHasNulloptSignaturesInfo) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_NE(engine, nullptr);
  EXPECT_EQ(engine->GetSelectedTextSignaturesInfo(), std::nullopt);
  EXPECT_EQ(engine->GetSelectedVisionSignatureInfo(), std::nullopt);
}

TEST(EmbeddingEngineImplTest, CreateWithInvalidMaxInputLengthReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  settings.SetMaxInputLength(0);

  EXPECT_THAT(
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EmbeddingEngineImplTest,
     CreateWithVisionTokensPerImageWithoutVisionBackendReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  settings.SetVisionTokensPerImage(70);

  EXPECT_THAT(
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)),
      StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(EmbeddingEngineImplTest,
     CreateWithInvalidVisionTokensPerImageReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU,
                                          Backend::CPU, std::nullopt));
  settings.SetVisionTokensPerImage(0);

  EXPECT_THAT(
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EmbeddingEngineImplTest, ComputeEmbeddingWithBenchmarkEnabledImageInput) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto image_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 224, 224, 3}));
  auto fake_image_preprocessor =
      std::make_unique<FakeImagePreprocessor>(std::move(image_tensor));
  auto tokenizer = std::make_unique<MockTokenizer>();
  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();

  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 2520,
      .pooling_kernel_size = 3,
  });

  BenchmarkInfo benchmark_info(proto::BenchmarkParams{});

  EmbeddingEngineImpl engine(
      std::move(env), std::move(tokenizer), std::move(fake_embedding_executor),
      std::make_unique<FakeVisionExecutor>(),
      /*audio_executor=*/nullptr, benchmark_info,
      /*special_tokens=*/{}, std::move(fake_image_preprocessor), parameter);

  std::vector<InputData> contents;
  contents.push_back(InputImage(std::string("raw_image_bytes")));

  EmbeddingOptions options;
  options.insert_special_tokens = false;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  auto recorded_info = engine.GetBenchmarkInfo();
  ASSERT_TRUE(recorded_info.has_value());
  EXPECT_TRUE(recorded_info->GetMarkDurations().contains("image_preprocessor"));
  EXPECT_TRUE(recorded_info->GetMarkDurations().contains("vision_executor"));
}

TEST(EmbeddingEngineImplTest,
     ComputeEmbeddingWithBenchmarkPrefillTokensMultimodal) {
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  ASSERT_OK_AND_ASSIGN(auto image_tensor,
                       CreateDummyTensorBuffer(env->env, {1, 224, 224, 3}));
  auto fake_image_preprocessor =
      std::make_unique<FakeImagePreprocessor>(std::move(image_tensor));
  auto tokenizer = std::make_unique<MockTokenizer>();
  EXPECT_CALL(*tokenizer, TextToTokenIds("hello"))
      .WillOnce(Return(std::vector<int>{1, 2, 3}));

  auto fake_embedding_executor = std::make_unique<FakeEmbeddingExecutor>();
  auto* raw_executor = fake_embedding_executor.get();

  ImagePreprocessParameter parameter;
  parameter.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 2520,
      .pooling_kernel_size = 3,
  });

  proto::BenchmarkParams params;
  params.set_num_prefill_tokens(5);
  BenchmarkInfo benchmark_info(params);

  EmbeddingEngineImpl engine(
      std::move(env), std::move(tokenizer), std::move(fake_embedding_executor),
      std::make_unique<FakeVisionExecutor>(),
      /*audio_executor=*/nullptr, benchmark_info,
      /*special_tokens=*/{}, std::move(fake_image_preprocessor), parameter);

  std::vector<InputData> contents;
  contents.push_back(InputText(std::string("hello")));
  contents.push_back(InputImage(std::string("raw_image_bytes")));

  EmbeddingOptions options;
  options.insert_special_tokens = false;

  ASSERT_OK(engine.ComputeEmbedding(contents, options).status());
  // FakeVisionExecutor generates 4 tokens (kSpecialToken = -1).
  // Text generates 3 tokens {1, 2, 3} resized to 5 tokens {1, 2, 3, 0, 0}.
  // Total tokens must be 5 + 4 = 9 tokens, neither truncated!
  EXPECT_EQ(raw_executor->GetLastTokenIds().size(), 9);
  auto recorded_info = engine.GetBenchmarkInfo();
  ASSERT_TRUE(recorded_info.has_value());
  EXPECT_EQ(recorded_info->GetTotalPrefillTurns(), 1);
  ASSERT_OK_AND_ASSIGN(auto turn, recorded_info->GetPrefillTurn(0));
  EXPECT_EQ(turn.num_tokens, 9);
}

TEST(EmbeddingEngineImplTest,
     CreateWithMetadataMaxNumPatchesWithVisionBackendSucceedsIfNoVisionModel) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU,
                                          Backend::CPU, std::nullopt));
  // Vision metadata on a model without a vision encoder must not prevent the
  // engine from being created for text-only use.
  proto::EmbeddingMetadata metadata;
  auto* gemma_v2 =
      metadata.mutable_embedding_model_type()->mutable_embedding_gemma_v2();
  gemma_v2->set_max_num_patches(630);
  gemma_v2->set_pooling_kernel_size(3);
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_NE(engine, nullptr);
  EXPECT_EQ(engine->GetSelectedVisionSignatureInfo(), std::nullopt);

  // Image input is still rejected with a clear error rather than a crash.
  // ComputeEmbedding() wraps the precondition failure as INTERNAL.
  std::vector<InputData> image_contents;
  image_contents.push_back(InputImage("dummy"));
  EXPECT_THAT(engine->ComputeEmbedding(image_contents, EmbeddingOptions()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Vision executor is not available")));
}

TEST(EmbeddingEngineImplTest,
     CreateWithVisionTokensPerImageSucceedsIfNoVisionModel) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU,
                                          Backend::CPU, std::nullopt));
  settings.SetVisionTokensPerImage(70);

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_NE(engine, nullptr);
  EXPECT_EQ(engine->GetSelectedVisionSignatureInfo(), std::nullopt);
}

TEST(EmbeddingEngineImplTest,
     CreateStreamingWeightsWithVisionTokensPerImageSucceedsIfNoVisionModel) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto file_stream, FileDataStream::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU,
                                          Backend::CPU, std::nullopt));
  settings.SetVisionTokensPerImage(70);

  ASSERT_OK_AND_ASSIGN(auto engine, EmbeddingEngineImpl::CreateStreamingWeights(
                                        std::move(settings)));
  EXPECT_NE(engine, nullptr);
  EXPECT_EQ(engine->GetSelectedVisionSignatureInfo(), std::nullopt);
}

TEST(
    EmbeddingEngineImplTest,
    CreateWithMetadataMaxNumPatchesWithoutVisionBackendIgnoresVisionSignatures) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  proto::EmbeddingMetadata metadata;
  auto* gemma_v2 =
      metadata.mutable_embedding_model_type()->mutable_embedding_gemma_v2();
  gemma_v2->set_max_num_patches(630);
  gemma_v2->set_pooling_kernel_size(3);
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_NE(engine, nullptr);
  EXPECT_EQ(engine->GetSelectedVisionSignatureInfo(), std::nullopt);
}

TEST(EmbeddingEngineImplTest,
     CreateWithZeroMetadataMaxNumPatchesDoesNotSetVisionTokens) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  proto::EmbeddingMetadata metadata;
  auto* gemma_v2 =
      metadata.mutable_embedding_model_type()->mutable_embedding_gemma_v2();
  gemma_v2->set_max_num_patches(0);
  gemma_v2->set_pooling_kernel_size(3);
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  EXPECT_NE(engine, nullptr);
  EXPECT_EQ(engine->GetSelectedVisionSignatureInfo(), std::nullopt);
}

TEST(EmbeddingEngineImplTest,
     CreateWithMetadataMaxNumPatchesDefaultsPoolingKernelSize) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto real_resources,
                       CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  auto vision_buffer =
      BuildDummyVisionModelBuffer({"vision_280"}, {280}, /*feature_dim=*/64);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto vision_model,
      ::litert::Model::CreateFromBuffer(
          env->env, ::litert::BufferRef<uint8_t>(vision_buffer.data(),
                                                 vision_buffer.size())));

  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false,
      /*metadata=*/std::nullopt, /*vision_model=*/&vision_model);

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU,
                                          Backend::CPU, std::nullopt));
  proto::EmbeddingMetadata metadata;
  auto* gemma_v2 =
      metadata.mutable_embedding_model_type()->mutable_embedding_gemma_v2();
  gemma_v2->set_max_num_patches(2520);
  settings.GetMutableEmbeddingMetadata() = metadata;

  ASSERT_OK_AND_ASSIGN(
      auto engine,
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)));
  ASSERT_TRUE(engine->GetSelectedVisionSignatureInfo().has_value());
  EXPECT_EQ(engine->GetSelectedVisionSignatureInfo()->max_signature_length,
            280);
  EXPECT_THAT(engine->GetSelectedVisionSignatureInfo()->signature_lengths,
              ElementsAre(280));
  EXPECT_EQ(engine->GetSelectedVisionSignatureInfo()->max_num_patches, 2520);
}

TEST(EmbeddingEngineImplTest,
     CreateWithMaxInputLengthExceedingAvailableSignaturesReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  settings.SetMaxInputLength(1000);

  EXPECT_THAT(
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("exceeds maximum available signature length")));
}

TEST(EmbeddingEngineImplTest,
     CreateWithVisionTokensExceedingVisionEncoderSignaturesReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto real_resources,
                       CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  auto vision_buffer =
      BuildDummyVisionModelBuffer({"vision_70"}, {70}, /*feature_dim=*/64);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto vision_model,
      ::litert::Model::CreateFromBuffer(
          env->env, ::litert::BufferRef<uint8_t>(vision_buffer.data(),
                                                 vision_buffer.size())));

  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false,
      /*metadata=*/std::nullopt, /*vision_model=*/&vision_model);

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU,
                                          Backend::CPU, std::nullopt));
  settings.SetVisionTokensPerImage(100);

  EXPECT_THAT(
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("exceeds maximum available signature length")));
}

TEST(EmbeddingEngineImplTest,
     CreateWithVisionTokensExceedingVisionAdapterSignaturesReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto real_resources,
                       CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  auto vision_buffer =
      BuildDummyVisionModelBuffer({"vision_280"}, {280}, /*feature_dim=*/64);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto vision_model,
      ::litert::Model::CreateFromBuffer(
          env->env, ::litert::BufferRef<uint8_t>(vision_buffer.data(),
                                                 vision_buffer.size())));

  auto adapter_buffer =
      BuildDummyVisionModelBuffer({"adapter_70"}, {70}, /*feature_dim=*/64);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto adapter_model,
      ::litert::Model::CreateFromBuffer(
          env->env, ::litert::BufferRef<uint8_t>(adapter_buffer.data(),
                                                 adapter_buffer.size())));

  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false,
      /*metadata=*/std::nullopt, /*vision_model=*/&vision_model,
      /*vision_adapter_model=*/&adapter_model);

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU,
                                          Backend::CPU, std::nullopt));
  settings.SetVisionTokensPerImage(100);

  EXPECT_THAT(
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("exceeds maximum available signature length")));
}

// Creates an engine on a vision encoder with 70, 140 and 280 token signatures,
// and returns the lengths of the selected vision signatures.
absl::StatusOr<std::vector<int>> CreateAndGetSelectedVisionSignatureLengths(
    std::optional<int> vision_tokens_per_image,
    std::optional<int> min_vision_tokens_per_image,
    bool lazy_load_multimodal_encoders = false,
    Backend vision_backend = Backend::CPU,
    std::optional<proto::EmbeddingMetadata> metadata = std::nullopt) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  LITERT_ASSIGN_OR_RETURN(auto model_assets, ModelAssets::Create(model_path));
  LITERT_ASSIGN_OR_RETURN(auto real_resources,
                          CreateTestModelResources(model_path));
  LITERT_ASSIGN_OR_RETURN(auto env, CreateTestEnvironment());

  auto vision_buffer = BuildDummyVisionModelBuffer(
      {"vision_70", "vision_140", "vision_280"}, {70, 140, 280},
      /*feature_dim=*/64);
  LITERT_ASSIGN_OR_RETURN(
      auto vision_model,
      ::litert::Model::CreateFromBuffer(
          env->env, ::litert::BufferRef<uint8_t>(vision_buffer.data(),
                                                 vision_buffer.size())));

  auto resources = std::make_unique<FakeModelResources>(
      std::move(real_resources), /*has_vision=*/false, /*has_audio=*/false,
      /*metadata=*/std::nullopt, /*vision_model=*/&vision_model);

  LITERT_ASSIGN_OR_RETURN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                             model_assets, Backend::CPU,
                                             vision_backend, std::nullopt));
  if (metadata.has_value()) {
    settings.GetMutableEmbeddingMetadata() = *metadata;
  }
  settings.SetVisionTokensPerImage(vision_tokens_per_image);
  settings.SetMinVisionTokensPerImage(min_vision_tokens_per_image);
  settings.SetLazyLoadMultimodalEncoders(lazy_load_multimodal_encoders);

  LITERT_ASSIGN_OR_RETURN(
      auto engine, EmbeddingEngineImpl::Create(
                       std::move(resources), std::move(env),
                       std::make_unique<MockTokenizer>(), std::move(settings)));
  if (lazy_load_multimodal_encoders) {
    // The vision signatures are selected when the first image is processed.
    std::vector<InputData> image_contents;
    image_contents.push_back(InputImage("dummy"));
    (void)engine->ComputeEmbedding(image_contents, EmbeddingOptions());
  }
  if (!engine->GetSelectedVisionSignatureInfo().has_value()) {
    return absl::NotFoundError("No vision signatures were selected.");
  }
  return engine->GetSelectedVisionSignatureInfo()->signature_lengths;
}

TEST(EmbeddingEngineImplTest,
     CreateWithoutMinVisionTokensLoadsAllSmallerVisionSignatures) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> signature_lengths,
                       CreateAndGetSelectedVisionSignatureLengths(
                           /*vision_tokens_per_image=*/280,
                           /*min_vision_tokens_per_image=*/std::nullopt));
  EXPECT_THAT(signature_lengths, ElementsAre(70, 140, 280));
}

TEST(EmbeddingEngineImplTest,
     CreateOnGpuWithoutMinVisionTokensLoadsAllSmallerVisionSignatures) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> signature_lengths,
                       CreateAndGetSelectedVisionSignatureLengths(
                           /*vision_tokens_per_image=*/280,
                           /*min_vision_tokens_per_image=*/std::nullopt,
                           /*lazy_load_multimodal_encoders=*/true,
                           Backend::GPU));
  EXPECT_THAT(signature_lengths, ElementsAre(70, 140, 280));
}

TEST(EmbeddingEngineImplTest,
     CreateOnNpuWithoutMinVisionTokensLoadsSingleSignature) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> signature_lengths,
                       CreateAndGetSelectedVisionSignatureLengths(
                           /*vision_tokens_per_image=*/280,
                           /*min_vision_tokens_per_image=*/std::nullopt,
                           /*lazy_load_multimodal_encoders=*/true,
                           Backend::NPU));
  EXPECT_THAT(signature_lengths, ElementsAre(280));

  // A budget between signature capacities selects only the smallest signature
  // that fits it.
  ASSERT_OK_AND_ASSIGN(std::vector<int> intermediate_lengths,
                       CreateAndGetSelectedVisionSignatureLengths(
                           /*vision_tokens_per_image=*/100,
                           /*min_vision_tokens_per_image=*/std::nullopt,
                           /*lazy_load_multimodal_encoders=*/true,
                           Backend::NPU));
  EXPECT_THAT(intermediate_lengths, ElementsAre(140));
}

TEST(EmbeddingEngineImplTest,
     CreateOnNpuWithZeroMinVisionTokensLoadsAllSmallerSignatures) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> signature_lengths,
                       CreateAndGetSelectedVisionSignatureLengths(
                           /*vision_tokens_per_image=*/280,
                           /*min_vision_tokens_per_image=*/0,
                           /*lazy_load_multimodal_encoders=*/true,
                           Backend::NPU));
  EXPECT_THAT(signature_lengths, ElementsAre(70, 140, 280));
}

TEST(EmbeddingEngineImplTest,
     CreateOnNpuWithExplicitMinVisionTokensRespectsOverride) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> signature_lengths,
                       CreateAndGetSelectedVisionSignatureLengths(
                           /*vision_tokens_per_image=*/280,
                           /*min_vision_tokens_per_image=*/140,
                           /*lazy_load_multimodal_encoders=*/true,
                           Backend::NPU));
  EXPECT_THAT(signature_lengths, ElementsAre(140, 280));
}

TEST(EmbeddingEngineImplTest,
     CreateOnNpuWithMetadataVisionTokensLoadsSingleSignature) {
  // 2520 patches with a 3x3 pooling kernel gives 280 vision tokens per image.
  proto::EmbeddingMetadata metadata;
  auto* gemma_v2 =
      metadata.mutable_embedding_model_type()->mutable_embedding_gemma_v2();
  gemma_v2->set_max_num_patches(2520);
  gemma_v2->set_pooling_kernel_size(3);

  ASSERT_OK_AND_ASSIGN(std::vector<int> signature_lengths,
                       CreateAndGetSelectedVisionSignatureLengths(
                           /*vision_tokens_per_image=*/std::nullopt,
                           /*min_vision_tokens_per_image=*/std::nullopt,
                           /*lazy_load_multimodal_encoders=*/true, Backend::NPU,
                           metadata));
  EXPECT_THAT(signature_lengths, ElementsAre(280));
}

TEST(EmbeddingEngineImplTest,
     CreateWithMinVisionTokensSkipsSmallerVisionSignatures) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> signature_lengths,
                       CreateAndGetSelectedVisionSignatureLengths(
                           /*vision_tokens_per_image=*/280,
                           /*min_vision_tokens_per_image=*/140));
  EXPECT_THAT(signature_lengths, ElementsAre(140, 280));
}

TEST(EmbeddingEngineImplTest,
     CreateWithMinVisionTokensEqualToVisionTokensLoadsSingleSignature) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> signature_lengths,
                       CreateAndGetSelectedVisionSignatureLengths(
                           /*vision_tokens_per_image=*/140,
                           /*min_vision_tokens_per_image=*/140));
  EXPECT_THAT(signature_lengths, ElementsAre(140));
}

TEST(EmbeddingEngineImplTest,
     LazyLoadMultimodalEncodersAppliesMinVisionTokensOnFirstImage) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> signature_lengths,
                       CreateAndGetSelectedVisionSignatureLengths(
                           /*vision_tokens_per_image=*/280,
                           /*min_vision_tokens_per_image=*/140,
                           /*lazy_load_multimodal_encoders=*/true));
  EXPECT_THAT(signature_lengths, ElementsAre(140, 280));
}

TEST(EmbeddingEngineImplTest,
     CreateWithMinVisionTokensGreaterThanVisionTokensReturnsError) {
  EXPECT_THAT(CreateAndGetSelectedVisionSignatureLengths(
                  /*vision_tokens_per_image=*/140,
                  /*min_vision_tokens_per_image=*/280),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("cannot be greater than "
                                 "vision_tokens_per_image")));
}

TEST(EmbeddingEngineImplTest,
     CreateWithMinVisionTokensGreaterThanMetadataVisionTokensReturnsError) {
  const std::string& model_path = (std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestEmbeddingModelPath))
                                      .string();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto resources, CreateTestModelResources(model_path));
  ASSERT_OK_AND_ASSIGN(auto env, CreateTestEnvironment());
  auto tokenizer = std::make_unique<MockTokenizer>();

  ASSERT_OK_AND_ASSIGN(auto settings, EmbeddingEngineSettings::CreateDefault(
                                          model_assets, Backend::CPU,
                                          Backend::CPU, std::nullopt));
  // 630 patches with a 3x3 pooling kernel gives 70 vision tokens per image.
  proto::EmbeddingMetadata metadata;
  auto* gemma_v2 =
      metadata.mutable_embedding_model_type()->mutable_embedding_gemma_v2();
  gemma_v2->set_max_num_patches(630);
  gemma_v2->set_pooling_kernel_size(3);
  settings.GetMutableEmbeddingMetadata() = metadata;
  settings.SetMinVisionTokensPerImage(140);

  EXPECT_THAT(
      EmbeddingEngineImpl::Create(std::move(resources), std::move(env),
                                  std::move(tokenizer), std::move(settings)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("min_vision_tokens_per_image (140) cannot be greater "
                         "than vision_tokens_per_image (70)")));
}

// Tests that every signature in BuildDummyVisionModelBuffer() produces runtime
// output shapes matching its declared flatbuffer output shapes and runs with
// buffers sized from those declared shapes.
TEST(EmbeddingEngineImplTest,
     DummyVisionModelDeclaredOutputShapeMatchesRuntimeShape) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OwnedEnvironment> env,
                       CreateTestEnvironment());

  struct DummyModelConfig {
    std::vector<std::string> signature_keys;
    std::vector<int32_t> num_tokens;
    int feature_dim;
    int image_channels;
  };
  const std::vector<DummyModelConfig> configs = {
      {{"vision_70", "vision_140"}, {70, 140}, /*feature_dim=*/64,
       /*image_channels=*/3},
      {{"vision_70"}, {70}, /*feature_dim=*/512, /*image_channels=*/512},
  };

  for (const DummyModelConfig& config : configs) {
    const std::vector<uint8_t> vision_buffer = BuildDummyVisionModelBuffer(
        config.signature_keys, config.num_tokens, config.feature_dim,
        config.image_channels);
    LITERT_ASSERT_OK_AND_ASSIGN(::litert::Options options,
                                ::litert::Options::Create());
    LITERT_ASSERT_OK(
        options.SetHardwareAccelerators(::litert::HwAccelerators::kCpu));
    LITERT_ASSERT_OK_AND_ASSIGN(
        ::litert::CompiledModel compiled_model,
        ::litert::CompiledModel::Create(
            env->env,
            ::litert::BufferRef<uint8_t>(vision_buffer.data(),
                                         vision_buffer.size()),
            options));

    for (size_t sig_idx = 0; sig_idx < config.signature_keys.size();
         ++sig_idx) {
      LITERT_ASSERT_OK_AND_ASSIGN(
          ::litert::RankedTensorType declared_output,
          compiled_model.GetOutputTensorType(sig_idx, "features"));
      EXPECT_THAT(declared_output.Layout().Dimensions(),
                  ElementsAre(1, config.num_tokens[sig_idx],
                              config.feature_dim));

      LITERT_ASSERT_OK_AND_ASSIGN(
          std::vector<::litert::Layout> runtime_outputs,
          compiled_model.GetOutputTensorLayouts(sig_idx,
                                                /*update_allocation=*/true));
      ASSERT_EQ(runtime_outputs.size(), 1);
      EXPECT_THAT(runtime_outputs[0].Dimensions(),
                  ElementsAre(1, config.num_tokens[sig_idx],
                              config.feature_dim));

      LITERT_ASSERT_OK_AND_ASSIGN(
          std::vector<::litert::TensorBuffer> input_buffers,
          compiled_model.CreateInputBuffers(sig_idx));
      LITERT_ASSERT_OK_AND_ASSIGN(
          std::vector<::litert::TensorBuffer> output_buffers,
          compiled_model.CreateOutputBuffers(sig_idx));
      LITERT_ASSERT_OK(
          compiled_model.Run(sig_idx, input_buffers, output_buffers));
    }
  }
}
}  // namespace
}  // namespace litert::lm
