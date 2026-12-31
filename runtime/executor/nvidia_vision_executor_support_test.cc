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

#include "runtime/executor/nvidia_vision_executor_support.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/vision/vision_executor_settings.h"
#include "runtime/executor/vision_litert_compiled_model_executor.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/nvidia_cache_env.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

using ::litert::ElementType;
using ::litert::Environment;
using ::litert::Layout;
using ::litert::Model;
using ::litert::RankedTensorType;
using ::litert::TensorBuffer;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

// Sets the switch of the vision prewarm to `value`, or unsets it for nullopt,
// until the end of the scope.
class ScopedPrewarmSwitch {
 public:
  explicit ScopedPrewarmSwitch(std::optional<std::string> value)
      : original_(GetNvidiaEnvValue(kNvidiaVisionPrewarmEnvVar)) {
    Set(value);
  }
  ~ScopedPrewarmSwitch() { Set(original_); }

 private:
  static void Set(const std::optional<std::string>& value) {
    if (value.has_value()) {
      SetNvidiaEnvValue(kNvidiaVisionPrewarmEnvVar, *value);
    } else {
      UnsetNvidiaEnvValue(kNvidiaVisionPrewarmEnvVar);
    }
  }

  const std::optional<std::string> original_;
};

// The two helpers of vision_litert_compiled_model_executor_test.cc.
template <typename T>
absl::StatusOr<TensorBuffer> CreateTensorBuffer(
    absl::Span<T> data, RankedTensorType ranked_tensor_type) {
  auto output_expected = TensorBuffer::CreateManagedHostMemory(
      ranked_tensor_type, data.size() * sizeof(T));
  if (!output_expected) {
    return absl::InternalError("Failed to create TensorBuffer");
  }
  auto output = std::move(*output_expected);
  LITERT_RETURN_IF_ERROR(output.template Write<T>(absl::MakeSpan(data)));
  return output;
}

template <typename T>
absl::StatusOr<std::vector<T>> ReadTensorBuffer(
    litert::TensorBuffer& tensor_buffer) {
  LITERT_ASSIGN_OR_RETURN(auto tensor_type, tensor_buffer.TensorType());
  LITERT_ASSIGN_OR_RETURN(const size_t size,
                          tensor_type.Layout().NumElements());
  std::vector<T> data(size);
  LITERT_RETURN_IF_ERROR(tensor_buffer.Read<T>(absl::MakeSpan(data)));
  return data;
}

// One RGB feature per pixel. The second bucket also adds a scalar bias per
// pixel, so the test can observe whether the mask reached the encoder.
std::vector<uint8_t> BuildBucketEncoder() {
  flatbuffers::FlatBufferBuilder b;
  auto opcodes = b.CreateVector({
      tflite::CreateOperatorCode(b, tflite::BuiltinOperator_RESHAPE),
      tflite::CreateOperatorCode(b, tflite::BuiltinOperator_ADD),
  });
  auto tensor = [&](const char* name, const std::vector<int32_t>& shape) {
    return tflite::CreateTensor(b, b.CreateVector(shape),
                                tflite::TensorType_FLOAT32, /*buffer=*/0,
                                b.CreateString(name));
  };
  auto reshape = [&](int32_t input, int32_t output,
                     const std::vector<int32_t>& shape) {
    return tflite::CreateOperator(
        b, /*opcode_index=*/0, b.CreateVector<int32_t>({input}),
        b.CreateVector<int32_t>({output}),
        tflite::BuiltinOptions_ReshapeOptions,
        tflite::CreateReshapeOptions(b, b.CreateVector(shape)).Union());
  };
  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> signatures;
  auto add_bucket = [&](const char* key, int32_t height, int32_t width,
                        bool masked) {
    const int32_t pixels = height * width;
    std::vector<int32_t> inputs = {0};
    std::vector<flatbuffers::Offset<tflite::TensorMap>> input_maps = {
        tflite::CreateTensorMap(b, b.CreateString("images"), 0)};
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
        tensor("images", {1, height, width, 3}),
        tensor(masked ? "pixels" : "features", {1, pixels, 3})};
    std::vector<flatbuffers::Offset<tflite::Operator>> ops = {
        reshape(0, 1, {1, pixels, 3})};
    if (masked) {
      inputs.push_back(2);
      input_maps.push_back(tflite::CreateTensorMap(
          b, b.CreateString("patch_attention_mask"), 2));
      tensors.push_back(tensor("patch_attention_mask", {pixels}));
      tensors.push_back(tensor("bias", {1, pixels, 1}));
      tensors.push_back(tensor("features", {1, pixels, 3}));
      ops.push_back(reshape(2, 3, {1, pixels, 1}));
      ops.push_back(tflite::CreateOperator(
          b, /*opcode_index=*/1, b.CreateVector<int32_t>({1, 3}),
          b.CreateVector<int32_t>({4}), tflite::BuiltinOptions_AddOptions,
          tflite::CreateAddOptions(b).Union()));
    }
    const int32_t output = masked ? 4 : 1;
    auto name = b.CreateString(key);
    subgraphs.push_back(tflite::CreateSubGraph(
        b, b.CreateVector(tensors), b.CreateVector(inputs),
        b.CreateVector<int32_t>({output}), b.CreateVector(ops), name));
    auto features =
        tflite::CreateTensorMap(b, b.CreateString("features"), output);
    signatures.push_back(tflite::CreateSignatureDef(
        b, b.CreateVector(input_maps), b.CreateVector({features}), name,
        /*subgraph_index=*/signatures.size()));
  };
  // Neither key encodes a token count or image size.
  add_bucket("first", 1, 2, /*masked=*/false);
  add_bucket("second", 2, 3, /*masked=*/true);
  tflite::FinishModelBuffer(
      b,
      tflite::CreateModel(b, /*version=*/3, opcodes, b.CreateVector(subgraphs),
                          b.CreateString("buckets"),
                          b.CreateVector({tflite::CreateBuffer(b)}), 0, 0,
                          b.CreateVector(signatures)));
  return {b.GetBufferPointer(), b.GetBufferPointer() + b.GetSize()};
}

// GATHER maps token IDs 0 and 1 to distinct three-channel embeddings.
std::vector<uint8_t> BuildLayoutEmbedder() {
  flatbuffers::FlatBufferBuilder b;
  constexpr float kRows[] = {101, 102, 103, 201, 202, 203};
  auto data =
      b.CreateVector(reinterpret_cast<const uint8_t*>(kRows), sizeof(kRows));
  auto buffers =
      b.CreateVector({tflite::CreateBuffer(b), tflite::CreateBuffer(b, data)});
  auto tokens = b.CreateString("tokens");
  auto embeddings = b.CreateString("embeddings");
  auto tensors = b.CreateVector({
      tflite::CreateTensor(b, b.CreateVector<int32_t>({1, 1}),
                           tflite::TensorType_INT32, 0, tokens),
      tflite::CreateTensor(b, b.CreateVector<int32_t>({2, 3}),
                           tflite::TensorType_FLOAT32, 1,
                           b.CreateString("table")),
      tflite::CreateTensor(b, b.CreateVector<int32_t>({1, 1, 3}),
                           tflite::TensorType_FLOAT32, 0, embeddings),
  });
  auto outputs = b.CreateVector<int32_t>({2});
  auto gather = tflite::CreateOperator(
      b, /*opcode_index=*/0, b.CreateVector<int32_t>({1, 0}), outputs,
      tflite::BuiltinOptions_GatherOptions,
      tflite::CreateGatherOptions(b, /*axis=*/0).Union());
  auto name = b.CreateString("embedder");
  auto graph = tflite::CreateSubGraph(b, tensors, b.CreateVector<int32_t>({0}),
                                      outputs, b.CreateVector({gather}), name);
  auto signature = tflite::CreateSignatureDef(
      b, b.CreateVector({tflite::CreateTensorMap(b, tokens, 0)}),
      b.CreateVector({tflite::CreateTensorMap(b, embeddings, 2)}), name, 0);
  auto opcode = tflite::CreateOperatorCode(b, tflite::BuiltinOperator_GATHER);
  tflite::FinishModelBuffer(
      b, tflite::CreateModel(b, /*version=*/3, b.CreateVector({opcode}),
                             b.CreateVector({graph}), name, buffers, 0, 0,
                             b.CreateVector({signature})));
  return {b.GetBufferPointer(), b.GetBufferPointer() + b.GetSize()};
}

class BucketResources : public ModelResources {
 public:
  using Type = proto::LlmMetadata::TfLiteModelType;
  using ModelResources::GetTFLiteModel;
  using ModelResources::GetTokenizer;
  using ModelResources::HasTFLiteModel;

  absl::Status Add(Type type, std::vector<uint8_t> bytes) {
    const auto& buffer = buffers_.emplace(type, std::move(bytes)).first->second;
    ABSL_ASSIGN_OR_RETURN(auto model, CreateLiteRtModelFromBuffer(
                                          {buffer.data(), buffer.size()}));
    models_.emplace(type, std::move(model));
    return absl::OkStatus();
  }
  bool HasTFLiteModel(Type type) override { return models_.contains(type); }
  absl::StatusOr<const Model*> GetTFLiteModel(Type type) override {
    auto it = models_.find(type);
    if (it == models_.end()) return absl::NotFoundError("No such model");
    return &it->second;
  }
  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("No tokenizer");
  }
  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("No metadata");
  }

 private:
  // Models borrow their serialized bytes.
  absl::flat_hash_map<Type, std::vector<uint8_t>> buffers_;
  absl::flat_hash_map<Type, Model> models_;
};

class BucketEncoderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    LITERT_ASSERT_OK_AND_ASSIGN(
        env_, Environment::Create(std::vector<Environment::Option>()));
  }

  absl::StatusOr<std::unique_ptr<VisionLiteRtCompiledModelExecutor>>
  CreateExecutor(bool with_embedder = false, bool prewarm = false,
                 std::vector<std::string> selected = {}) {
    auto resources = std::make_shared<BucketResources>();
    ABSL_RETURN_IF_ERROR(resources->Add(
        proto::LlmMetadata::TF_LITE_VISION_ENCODER, BuildBucketEncoder()));
    if (with_embedder) {
      ABSL_RETURN_IF_ERROR(resources->Add(proto::LlmMetadata::TF_LITE_EMBEDDER,
                                          BuildLayoutEmbedder()));
    }
    ABSL_ASSIGN_OR_RETURN(auto assets, ModelAssets::Create(""));
    ABSL_ASSIGN_OR_RETURN(auto settings,
                          VisionExecutorSettings::CreateDefault(
                              assets, Backend::CPU, Backend::CPU));
    settings.SetEncoderSelectedSignatures(std::move(selected));
    settings.SetCacheDir(":nocache");
    // The switch is on while a prewarmed executor is created.
    std::optional<ScopedPrewarmSwitch> prewarm_switch;
    if (prewarm) {
      prewarm_switch.emplace("1");
    }
    return VisionLiteRtCompiledModelExecutor::Create(settings, *env_,
                                                     resources);
  }

  std::optional<Environment> env_;
};

absl::StatusOr<absl::flat_hash_map<std::string, TensorBuffer>> MakeBucketInputs(
    litert::Dimensions shape, std::vector<float> images,
    std::vector<int32_t> valid_grid = {}, std::vector<float> mask = {},
    std::vector<int32_t> layout = {}) {
  absl::flat_hash_map<std::string, TensorBuffer> inputs;
  auto add = [&](const char* name, auto& values, ElementType type,
                 litert::Dimensions dims = {}) -> absl::Status {
    if (values.empty()) return absl::OkStatus();
    if (dims.empty()) dims.push_back(static_cast<int32_t>(values.size()));
    ABSL_ASSIGN_OR_RETURN(
        auto tensor, CreateTensorBuffer(absl::MakeSpan(values),
                                        RankedTensorType(type, Layout(dims))));
    inputs.emplace(name, std::move(tensor));
    return absl::OkStatus();
  };
  ABSL_RETURN_IF_ERROR(add("images", images, ElementType::Float32, shape));
  ABSL_RETURN_IF_ERROR(add("valid_grid", valid_grid, ElementType::Int32));
  ABSL_RETURN_IF_ERROR(add("patch_attention_mask", mask, ElementType::Float32));
  ABSL_RETURN_IF_ERROR(add("token_layout", layout, ElementType::Int32));
  return inputs;
}

TEST_F(BucketEncoderTest, PrewarmsLargestFirstWithoutChangingOutput) {
  ASSERT_OK_AND_ASSIGN(auto cold, CreateExecutor());
  ASSERT_OK_AND_ASSIGN(auto warm, CreateExecutor(/*with_embedder=*/false,
                                                 /*prewarm=*/true));
  EXPECT_THAT(NvidiaVisionExecutorSupport::PrewarmedSignatures(*cold),
              IsEmpty());
  EXPECT_THAT(NvidiaVisionExecutorSupport::PrewarmedSignatures(*warm),
              ElementsAre("second", "first"));

  ASSERT_OK_AND_ASSIGN(
      auto inputs,
      MakeBucketInputs({2, 1, 2, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));
  ASSERT_OK_AND_ASSIGN(auto before, cold->Encode(inputs));
  ASSERT_OK_AND_ASSIGN(auto after, warm->Encode(inputs));
  ASSERT_OK_AND_ASSIGN(auto* expected, before.GetMutableEmbeddingsPtr());
  ASSERT_OK_AND_ASSIGN(auto* actual, after.GetMutableEmbeddingsPtr());
  ASSERT_OK_AND_ASSIGN(auto expected_values,
                       ReadTensorBuffer<float>(*expected));
  ASSERT_OK_AND_ASSIGN(auto actual_values, ReadTensorBuffer<float>(*actual));
  ASSERT_EQ(expected_values.size(), 12);
  ASSERT_EQ(actual_values.size(), expected_values.size());
  EXPECT_EQ(std::memcmp(actual_values.data(), expected_values.data(),
                        actual_values.size() * sizeof(float)),
            0);
}

TEST_F(BucketEncoderTest, OnlyPrewarmsAndEncodesSelectedBuckets) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor(/*with_embedder=*/false,
                                                     /*prewarm=*/true,
                                                     /*selected=*/{"second"}));
  EXPECT_THAT(NvidiaVisionExecutorSupport::PrewarmedSignatures(*executor),
              ElementsAre("second"));
  ASSERT_OK_AND_ASSIGN(auto small,
                       MakeBucketInputs({1, 1, 2, 3}, std::vector<float>(6)));
  EXPECT_THAT(executor->Encode(small),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ASSERT_OK_AND_ASSIGN(auto large,
                       MakeBucketInputs({1, 2, 3, 3}, std::vector<float>(18)));
  EXPECT_OK(executor->Encode(large));
}

TEST_F(BucketEncoderTest, PrewarmIsOffByDefaultAndFollowsTheSwitch) {
  {
    // A CPU encoder does not prewarm by the rule.
    ScopedPrewarmSwitch unset(std::nullopt);
    ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor());
    EXPECT_THAT(NvidiaVisionExecutorSupport::PrewarmedSignatures(*executor),
                IsEmpty());
  }
  {
    ScopedPrewarmSwitch off("0");
    ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor());
    EXPECT_THAT(NvidiaVisionExecutorSupport::PrewarmedSignatures(*executor),
                IsEmpty());
  }
  {
    ScopedPrewarmSwitch on("1");
    ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor());
    EXPECT_THAT(NvidiaVisionExecutorSupport::PrewarmedSignatures(*executor),
                ElementsAre("second", "first"));
  }
}

TEST(ShouldPrewarmNvidiaVisionTest, OnlyWhenBothBackendsUseNvidiaDispatch) {
  const auto dir = std::filesystem::path(testing::TempDir()) / "prewarm";
  const auto nvidia = dir / "nvidia";
  const auto other = dir / "other";
  std::filesystem::create_directories(nvidia);
  std::filesystem::create_directories(other);
  ASSERT_TRUE(std::ofstream(nvidia / "libLiteRtDispatch_Nvidia.so").good());
  ASSERT_TRUE(std::ofstream(other / "libLiteRtDispatch_Other.so").good());

  // The rows of the engine settings that the rule replaces: the backend of the
  // vision encoder, whether the LLM runs on NVIDIA's backend, and the
  // directory that the environment takes its dispatch library from.
  struct TestCase {
    Backend encoder_backend;
    bool nvidia_llm;
    std::filesystem::path dispatch_dir;
    bool prewarm;
  };
  const TestCase cases[] = {
      {Backend::NPU, true, nvidia, true},
      {Backend::NPU, true, nvidia, true},
      {Backend::NPU, false, other, false},
      {Backend::NPU, false, other, false},
      {Backend::CPU, true, nvidia, false},
      {Backend::GPU, true, nvidia, false},
      {Backend::NPU, false, nvidia, false},
      {Backend::NPU, false, nvidia, false},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(absl::StrCat(
        "encoder=", static_cast<int>(test.encoder_backend), " nvidia_llm=",
        test.nvidia_llm, " dispatch=", test.dispatch_dir.string()));
    EXPECT_EQ(ShouldPrewarmNvidiaVision(test.encoder_backend, test.nvidia_llm,
                                        test.dispatch_dir.string()),
              test.prewarm);
  }
  // An environment that names no directory does not prewarm.
  EXPECT_FALSE(ShouldPrewarmNvidiaVision(Backend::NPU, true, ""));
}

TEST_F(BucketEncoderTest, SelectsBucketByShapeAndConcatenatesTilesInOrder) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor());
  ASSERT_OK_AND_ASSIGN(
      auto inputs,
      MakeBucketInputs({2, 1, 2, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));

  ASSERT_OK_AND_ASSIGN(auto output, executor->Encode(inputs));
  ASSERT_OK_AND_ASSIGN(auto* features, output.GetMutableEmbeddingsPtr());
  LITERT_ASSERT_OK_AND_ASSIGN(auto type, features->TensorType());
  EXPECT_THAT(type.Layout().Dimensions(), ElementsAre(1, 4, 3));
  EXPECT_THAT(ReadTensorBuffer<float>(*features),
              IsOkAndHolds(ElementsAre(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)));
}

TEST_F(BucketEncoderTest, BindsMaskAndCropsEachRowOfSecondBucket) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor());
  // Bias two retained pixels to distinguish binding the mask from ignoring it.
  ASSERT_OK_AND_ASSIGN(
      auto inputs,
      MakeBucketInputs(
          {1, 2, 3, 3},
          {1, 2, 3, 4, 5, 6, 0, 0, 0, 10, 11, 12, 13, 14, 15, 0, 0, 0},
          /*valid_grid=*/{2, 2}, /*mask=*/{0, -1, -100, -2, 0, -100}));

  ASSERT_OK_AND_ASSIGN(auto output, executor->Encode(inputs));
  ASSERT_OK_AND_ASSIGN(auto* features, output.GetMutableEmbeddingsPtr());
  EXPECT_THAT(
      ReadTensorBuffer<float>(*features),
      IsOkAndHolds(ElementsAre(1, 2, 3, 3, 4, 5, 8, 9, 10, 13, 14, 15)));
}

TEST_F(BucketEncoderTest, InsertsRowBreakAndEndEmbeddingsAfterCropping) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor(/*with_embedder=*/true));
  ASSERT_OK_AND_ASSIGN(
      auto inputs,
      MakeBucketInputs(
          {1, 2, 3, 3}, {1, 2, 3, 0, 0, 0, 0, 0, 0, 4, 5, 6, 0, 0, 0, 0, 0, 0},
          /*valid_grid=*/{2, 1}, /*mask=*/{0, -100, -100, 0, -100, -100},
          /*layout=*/{-1, 0, -1, 1}));

  ASSERT_OK_AND_ASSIGN(auto output, executor->Encode(inputs));
  ASSERT_OK_AND_ASSIGN(auto* features, output.GetMutableEmbeddingsPtr());
  LITERT_ASSERT_OK_AND_ASSIGN(auto type, features->TensorType());
  EXPECT_THAT(type.Layout().Dimensions(), ElementsAre(1, 4, 3));
  EXPECT_THAT(ReadTensorBuffer<float>(*features),
              IsOkAndHolds(
                  ElementsAre(1, 2, 3, 101, 102, 103, 4, 5, 6, 201, 202, 203)));
}

TEST_F(BucketEncoderTest, RejectsPaddingWhenBucketHasNoMaskInput) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor());
  ASSERT_OK_AND_ASSIGN(
      auto inputs, MakeBucketInputs({1, 1, 2, 3}, {1, 2, 3, 0, 0, 0},
                                    /*valid_grid=*/{1, 1}, /*mask=*/{0, -100}));
  EXPECT_THAT(executor->Encode(inputs),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(BucketEncoderTest, RejectsWrongMaskLength) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor());
  ASSERT_OK_AND_ASSIGN(auto inputs,
                       MakeBucketInputs({1, 2, 3, 3}, std::vector<float>(18),
                                        /*valid_grid=*/{2, 2},
                                        /*mask=*/{0, 0, -100, 0, 0}));
  EXPECT_THAT(executor->Encode(inputs),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(BucketEncoderTest, OnlyTextIdsRequireAnEmbedder) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor());
  ASSERT_OK_AND_ASSIGN(
      auto vision, MakeBucketInputs({1, 1, 2, 3}, {1, 2, 3, 4, 5, 6}, {}, {},
                                    /*layout=*/{-1, -1}));
  ASSERT_OK_AND_ASSIGN(
      auto mixed, MakeBucketInputs({1, 1, 2, 3}, {1, 2, 3, 4, 5, 6}, {}, {},
                                   /*layout=*/{-1, -1, 1}));
  EXPECT_OK(executor->Encode(vision));
  EXPECT_THAT(executor->Encode(mixed),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_F(BucketEncoderTest, RejectsWrongFeatureCountOrUnknownSentinel) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor(/*with_embedder=*/true));
  for (const auto& layout :
       std::vector<std::vector<int32_t>>{{-1}, {-1, -1, -1}, {-1, -2, -1}}) {
    SCOPED_TRACE(::testing::PrintToString(layout));
    ASSERT_OK_AND_ASSIGN(
        auto inputs,
        MakeBucketInputs({1, 1, 2, 3}, {1, 2, 3, 4, 5, 6}, {}, {}, layout));
    EXPECT_THAT(executor->Encode(inputs),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST_F(BucketEncoderTest, RejectsTransposedShapeAndListsAvailableBuckets) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor());
  ASSERT_OK_AND_ASSIGN(auto inputs,
                       MakeBucketInputs({1, 2, 1, 3}, {1, 2, 3, 4, 5, 6}));
  EXPECT_THAT(executor->Encode(inputs),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("1x2"), HasSubstr("2x3"))));
}

TEST_F(BucketEncoderTest, ReportsLargestPixelBucketWithoutShrinkingTokens) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor());
  ASSERT_OK_AND_ASSIGN(auto properties,
                       executor->GetVisionExecutorProperties());
  EXPECT_EQ(properties.num_tokens_per_image, 6);
  EXPECT_EQ(properties.patch_num_shrink_factor, 1);
}

}  // namespace
}  // namespace litert::lm
