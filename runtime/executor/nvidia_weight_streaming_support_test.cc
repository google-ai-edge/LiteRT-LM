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

#include "runtime/executor/nvidia_weight_streaming_support.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/vector.h"  // from @flatbuffers
#include "litert/c/litert_common.h"  // from @litert
#include "litert/c/litert_opaque_options.h"  // from @litert
#include "litert/c/litert_options.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_weight_streaming_options.h"  // from @litert
#include "litert/core/options.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "weight_loader/streaming/stream_packing.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/components/model_resources_litert_lm.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/litert_lm_loader.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "support/tokenizer/tokenizer.h"
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

using ::testing::HasSubstr;
using ::testing::status::StatusIs;

// The model path of the tests. No file of this name is read.
constexpr char kModelPath[] = "model.tflite";

// Keeps `settings` in the table for `model_path` until the end of the scope.
class ScopedWeightStreamingSettings {
 public:
  ScopedWeightStreamingSettings(absl::string_view model_path,
                                WeightStreamingSettings settings)
      : model_path_(model_path) {
    SetNvidiaWeightStreamingSettings(model_path_, std::move(settings));
  }
  ~ScopedWeightStreamingSettings() {
    ClearNvidiaWeightStreamingSettings(model_path_);
  }

  // Replaces the settings of the model path.
  void Set(WeightStreamingSettings settings) {
    SetNvidiaWeightStreamingSettings(model_path_, std::move(settings));
  }

 private:
  const std::string model_path_;
};

// A fake ModelResources whose weight-section lookup and backing file can be
// configured per test. Only the members exercised by
// AddNvidiaWeightStreamingOptions and SetExternalWeightOptions are meaningful;
// all other lookups return errors.
class FakeExternalWeightModelResources : public ModelResources {
 public:
  FakeExternalWeightModelResources(
      absl::StatusOr<std::pair<size_t, size_t>> section_offset,
      std::optional<ScopedFile> scoped_file)
      : section_offset_(std::move(section_offset)),
        scoped_file_(std::move(scoped_file)) {}
  ~FakeExternalWeightModelResources() override = default;

  // Serves `model_buffer` from GetTFLiteModelBuffer so that the external
  // buffer groups declared by the model drive the section lookup.
  void SetModelBuffer(std::string model_buffer) {
    model_buffer_ = std::move(model_buffer);
  }

  absl::StatusOr<std::pair<size_t, size_t>> GetWeightsSectionOffset(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return section_offset_;
  }

  absl::StatusOr<std::reference_wrapper<ScopedFile>> GetScopedFile() override {
    if (!scoped_file_.has_value()) {
      return absl::UnimplementedError("No scoped file.");
    }
    return std::ref(*scoped_file_);
  }

  absl::StatusOr<const litert::Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return absl::UnimplementedError("Unimplemented");
  }

  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    if (!model_buffer_.has_value()) {
      return absl::UnimplementedError("Unimplemented");
    }
    return absl::string_view(*model_buffer_);
  }

  absl::StatusOr<FileRegion> GetTFLiteModelSectionFileRegion(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return absl::UnimplementedError("Unimplemented");
  }

  std::optional<std::string> GetTFLiteModelBackendConstraint(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return std::nullopt;
  }

  std::optional<std::string> GetTFLiteModelPreferActivationType(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return std::nullopt;
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("Unimplemented");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("Unimplemented");
  }

  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    return absl::UnimplementedError("Unimplemented");
  }

 private:
  absl::StatusOr<std::pair<size_t, size_t>> section_offset_;
  std::optional<ScopedFile> scoped_file_;
  std::optional<std::string> model_buffer_;
};

// Serializes the groups and optional (group index, packing) pairs.
std::string BuildModelWithExternalBufferGroups(
    const std::vector<std::string>& group_names,
    const std::vector<std::pair<uint32_t, std::string>>& buffers = {}) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<tflite::ExternalBufferGroup>> groups;
  groups.reserve(group_names.size());
  for (const std::string& name : group_names) {
    groups.push_back(
        tflite::CreateExternalBufferGroup(builder, builder.CreateString(name)));
  }
  flatbuffers::Offset<
      flatbuffers::Vector<flatbuffers::Offset<tflite::ExternalBufferGroup>>>
      groups_vector;
  if (!groups.empty()) {
    groups_vector = builder.CreateVector(groups);
  }
  std::vector<flatbuffers::Offset<tflite::ExternalBuffer>> external_buffers;
  for (const auto& [group, packing] : buffers) {
    external_buffers.push_back(tflite::CreateExternalBuffer(
        builder, /*id=*/external_buffers.size() + 1, group,
        /*offset=*/external_buffers.size() * 64, /*length=*/64,
        builder.CreateString(packing)));
  }
  auto buffers_vector = builder.CreateVector(external_buffers);
  tflite::ModelBuilder model_builder(builder);
  model_builder.add_version(3);
  if (!groups.empty()) {
    model_builder.add_external_buffer_groups(groups_vector);
  }
  if (!external_buffers.empty()) {
    model_builder.add_external_buffers(buffers_vector);
  }
  tflite::FinishModelBuffer(builder, model_builder.Finish());
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

// Returns the path to the shared test .task model.
std::string TestModelPath() {
  return (std::filesystem::path(::testing::SrcDir()) /
          "litert_lm/runtime/testdata/test_lm.task")
      .string();
}

// Resources of a model that does not expose its model buffer.
FakeExternalWeightModelResources ResourcesWithoutModelBuffer() {
  return FakeExternalWeightModelResources(
      absl::NotFoundError("No weights section."), /*scoped_file=*/std::nullopt);
}

// The settings of an executor of the model at kModelPath.
absl::StatusOr<LlmExecutorSettings> CreateSettings(
    Backend backend = Backend::CPU) {
  auto assets = ModelAssets::Create(kModelPath);
  if (!assets.ok()) {
    return assets.status();
  }
  auto settings =
      LlmExecutorSettings::CreateDefault(std::move(*assets), backend);
  if (settings.ok()) {
    settings->SetCacheDir(":nocache");
  }
  return settings;
}

// The compilation options of the stock executor for `settings`, followed by
// the weight streaming options of the model's table entry: what the LLM
// executor builds when it compiles its model.
absl::StatusOr<litert::Options> CreateOptions(
    const LlmExecutorSettings& settings, ActivationDataType activation,
    ModelResources& resources) {
  auto options = CreateCompilationOptions(settings, activation,
                                          /*signatures=*/std::nullopt);
  if (!options.ok()) {
    return options.status();
  }
  if (auto status =
          AddNvidiaWeightStreamingOptions(settings, resources, *options);
      !status.ok()) {
    return status;
  }
  return options;
}

// What the LLM executor does with the options of its prefill-decode model:
// the weight streaming options, then the stock external weight options.
absl::Status AddStreamingAndExternalWeightOptions(
    const LlmExecutorSettings& settings, ModelResources& resources,
    litert::Options& options) {
  if (auto status =
          AddNvidiaWeightStreamingOptions(settings, resources, options);
      !status.ok()) {
    return status;
  }
  return SetExternalWeightOptions(
      resources, proto::LlmMetadata::TF_LITE_PREFILL_DECODE, options);
}

// Whether `options` holds weight streaming options. GetOptions cannot tell: it
// would create them.
bool HasWeightStreamingOptions(litert::Options& options) {
  auto env = litert::Environment::Create({});
  if (!env.HasValue()) {
    ADD_FAILURE() << "No environment.";
    return false;
  }
  auto handle = ::litert::internal::LiteRtOptionsPtrBuilder::Build(
      options, env->GetHolder());
  if (!handle.HasValue()) {
    ADD_FAILURE() << "The options do not build.";
    return false;
  }
  LiteRtOpaqueOptions opaque = nullptr;
  if (LiteRtGetOpaqueOptions(handle->get(), &opaque) != kLiteRtStatusOk) {
    return false;
  }
  void* payload = nullptr;
  return LiteRtFindOpaqueOptionsData(opaque,
                                     WeightStreamingOptions::Discriminator(),
                                     &payload) == kLiteRtStatusOk;
}

TEST(NvidiaWeightStreamingSupportTest, WeightStreamingSettingsDefaultIsUnset) {
  EXPECT_FALSE(GetNvidiaWeightStreamingSettings(kModelPath).has_value());
  EXPECT_FALSE(GetNvidiaWeightStreamingSettings("").has_value());

  {
    ScopedWeightStreamingSettings scoped(kModelPath, {.io_threads = 2});
    EXPECT_TRUE(GetNvidiaWeightStreamingSettings(kModelPath).has_value());
    // The table is keyed by the model file.
    EXPECT_FALSE(GetNvidiaWeightStreamingSettings("other.tflite").has_value());
  }
  EXPECT_FALSE(GetNvidiaWeightStreamingSettings(kModelPath).has_value());
}

TEST(NvidiaWeightStreamingSupportTest,
     WeightStreamingSettingsRoundTripAndPrint) {
  ScopedWeightStreamingSettings scoped(
      kModelPath, {
                      .device_cache_bytes = 0,
                      .host_staging_bytes = 8192,
                      .io_threads = 2,
                      .direct_io = WeightStreamingSettings::DirectIo::kRequired,
                      .banks = {{"experts", "weights.bin", 64, 128}},
                  });

  const auto streaming = GetNvidiaWeightStreamingSettings(kModelPath);
  ASSERT_TRUE(streaming.has_value());
  std::ostringstream output;
  output << *streaming;

  EXPECT_EQ(streaming->device_cache_bytes, 0);
  EXPECT_EQ(streaming->host_staging_bytes, 8192);
  EXPECT_EQ(streaming->io_threads, 2);
  EXPECT_EQ(streaming->direct_io, WeightStreamingSettings::DirectIo::kRequired);
  ASSERT_EQ(streaming->banks.size(), 1);
  EXPECT_EQ(streaming->banks.front().group_name, "experts");
  EXPECT_EQ(output.str(), R"(device_cache_bytes: 0
host_staging_bytes: 8192
io_threads: 2
direct_io: required
bank: experts, path: weights.bin, offset: 64, length: 128
)");
}

TEST(NvidiaWeightStreamingSupportTest,
     NoStreamingSettingsAddsNoStreamingOptions) {
  ASSERT_OK_AND_ASSIGN(auto settings, CreateSettings());
  auto resources = ResourcesWithoutModelBuffer();

  ASSERT_OK_AND_ASSIGN(
      auto options,
      CreateOptions(settings, ActivationDataType::FLOAT32, resources));

  // GetOptions would create the very option we are checking is absent.
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto handle, ::litert::internal::LiteRtOptionsPtrBuilder::Build(
                       options, env.GetHolder()));
  LiteRtOpaqueOptions opaque = nullptr;
  LITERT_ASSERT_OK(LiteRtGetOpaqueOptions(handle.get(), &opaque));
  void* payload = nullptr;
  EXPECT_EQ(LiteRtFindOpaqueOptionsData(
                opaque, WeightStreamingOptions::Discriminator(), &payload),
            kLiteRtStatusErrorNotFound);
}

TEST(NvidiaWeightStreamingSupportTest,
     StreamingSettingsBecomeWeightStreamingOptions) {
  ASSERT_OK_AND_ASSIGN(auto settings, CreateSettings());
  auto resources = ResourcesWithoutModelBuffer();
  ScopedWeightStreamingSettings scoped(
      kModelPath, {
                      .device_cache_bytes = 1LL << 33,
                      .host_staging_bytes = 8192,
                      .io_threads = 64,
                      .direct_io = WeightStreamingSettings::DirectIo::kOff,
                  });

  ASSERT_OK_AND_ASSIGN(
      auto options,
      CreateOptions(settings, ActivationDataType::FLOAT32, resources));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto& streaming, options.GetOptions<litert::WeightStreamingOptions>());
  EXPECT_THAT(streaming.GetDeviceCacheBytes(),
              ::testing::litert::IsOkAndHolds(1LL << 33));
  EXPECT_THAT(streaming.GetHostStagingBytes(),
              ::testing::litert::IsOkAndHolds(8192));
  EXPECT_THAT(streaming.GetIoThreads(), ::testing::litert::IsOkAndHolds(64));
  EXPECT_THAT(
      streaming.GetDirectIo(),
      ::testing::litert::IsOkAndHolds(WeightStreamingOptions::DirectIo::kOff));

  // An explicit zero is different from leaving sizing to the backend.
  scoped.Set({.device_cache_bytes = 0});
  ASSERT_OK_AND_ASSIGN(
      auto partial,
      CreateOptions(settings, ActivationDataType::FLOAT32, resources));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto& overrides, partial.GetOptions<litert::WeightStreamingOptions>());
  EXPECT_THAT(overrides.GetDeviceCacheBytes(),
              ::testing::litert::IsOkAndHolds(0));
  EXPECT_THAT(overrides.GetHostStagingBytes(),
              ::testing::litert::IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(overrides.GetIoThreads(),
              ::testing::litert::IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(overrides.GetDirectIo(),
              ::testing::litert::IsError(kLiteRtStatusErrorNotFound));
}

TEST(NvidiaWeightStreamingSupportTest, SidecarBanksAreAdded) {
  ASSERT_OK_AND_ASSIGN(auto settings, CreateSettings(Backend::NPU));
  auto resources = ResourcesWithoutModelBuffer();
  ScopedWeightStreamingSettings scoped(
      kModelPath,
      {
          .banks = {{"first", "weights.bin", 64, 128}, {"second", "other.bin"}},
      });

  ASSERT_OK_AND_ASSIGN(
      auto options,
      CreateOptions(settings, ActivationDataType::FLOAT16, resources));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto& streaming, options.GetOptions<litert::WeightStreamingOptions>());
  LITERT_ASSERT_OK_AND_ASSIGN(auto banks, streaming.GetBanks());

  ASSERT_EQ(banks.size(), 2);
  EXPECT_EQ(banks[0].group_name, "first");
  EXPECT_EQ(banks[0].path, "weights.bin");
  EXPECT_EQ(banks[0].offset, 64);
  EXPECT_EQ(banks[0].length, 128);
  EXPECT_EQ(banks[1].group_name, "second");
  EXPECT_EQ(banks[1].path, "other.bin");
  EXPECT_EQ(banks[1].offset, 0);
  EXPECT_EQ(banks[1].length, 0);
  EXPECT_THAT(streaming.GetDeviceCacheBytes(),
              ::testing::litert::IsError(kLiteRtStatusErrorNotFound));
}

TEST(NvidiaWeightStreamingSupportTest, InvalidValuesAreRejected) {
  ASSERT_OK_AND_ASSIGN(auto settings, CreateSettings());
  auto resources = ResourcesWithoutModelBuffer();
  ScopedWeightStreamingSettings scoped(kModelPath, {.device_cache_bytes = -1});
  EXPECT_THAT(CreateOptions(settings, ActivationDataType::FLOAT32, resources),
              StatusIs(absl::StatusCode::kInvalidArgument));
  scoped.Set({.host_staging_bytes = -1});
  EXPECT_THAT(CreateOptions(settings, ActivationDataType::FLOAT32, resources),
              StatusIs(absl::StatusCode::kInvalidArgument));
  scoped.Set({.io_threads = 0});
  EXPECT_THAT(CreateOptions(settings, ActivationDataType::FLOAT32, resources),
              StatusIs(absl::StatusCode::kInvalidArgument));
  scoped.Set({.io_threads = 65});
  EXPECT_THAT(CreateOptions(settings, ActivationDataType::FLOAT32, resources),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(NvidiaWeightStreamingSupportTest,
     StreamedModelGetsAnOptionsNodeAndOthersDoNot) {
  ASSERT_OK_AND_ASSIGN(auto settings, CreateSettings());
  FakeExternalWeightModelResources resources(
      std::pair<size_t, size_t>(100, 250), /*scoped_file=*/std::nullopt);

  // A model with a streamed group gets the options without any settings: they
  // are part of the key of the compiled model's cache.
  resources.SetModelBuffer(BuildModelWithExternalBufferGroups(
      {"", "tflite_weights"},
      {{1, weight_loader::streaming::kLutMoeRecordsPackingV1}}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto streamed, litert::Options::Create());
  ASSERT_OK(AddNvidiaWeightStreamingOptions(settings, resources, streamed));
  EXPECT_TRUE(HasWeightStreamingOptions(streamed));

  // A model whose external buffers are all plain gets none.
  resources.SetModelBuffer(
      BuildModelWithExternalBufferGroups({"", "tflite_weights"}, {{1, ""}}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto plain, litert::Options::Create());
  ASSERT_OK(AddNvidiaWeightStreamingOptions(settings, resources, plain));
  EXPECT_FALSE(HasWeightStreamingOptions(plain));

  // Neither does a model without external buffers.
  resources.SetModelBuffer(BuildModelWithExternalBufferGroups({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto embedded, litert::Options::Create());
  ASSERT_OK(AddNvidiaWeightStreamingOptions(settings, resources, embedded));
  EXPECT_FALSE(HasWeightStreamingOptions(embedded));
}

TEST(NvidiaWeightStreamingSupportTest,
     StreamedGroupInAWeightsSectionNeedsNoBank) {
  ASSERT_OK_AND_ASSIGN(auto settings, CreateSettings());
  ASSERT_OK_AND_ASSIGN(auto file, ScopedFile::Open(TestModelPath()));
  FakeExternalWeightModelResources resources(
      std::pair<size_t, size_t>(100, 250), std::move(file));
  resources.SetModelBuffer(BuildModelWithExternalBufferGroups(
      {"", "tflite_weights"},
      {{1, weight_loader::streaming::kLutMoeRecordsPackingV1}}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());

  ASSERT_OK(AddStreamingAndExternalWeightOptions(settings, resources, options));
  // Building the options transfers ownership of the file to the handle.
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto handle, ::litert::internal::LiteRtOptionsPtrBuilder::Build(
                       options, env.GetHolder()));

  ASSERT_NE(handle->scoped_weight_source, nullptr);
  const auto& sections = handle->scoped_weight_source->sections;
  ASSERT_TRUE(sections.contains("tflite_weights"));
  EXPECT_EQ(sections.at("tflite_weights").offset, 100);
  EXPECT_EQ(sections.at("tflite_weights").length, 150);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto& streaming, options.GetOptions<litert::WeightStreamingOptions>());
  EXPECT_THAT(streaming.GetBanks(),
              ::testing::litert::IsOkAndHolds(::testing::IsEmpty()));
}

TEST(NvidiaWeightStreamingSupportTest, UnknownStreamedGroupIsAnError) {
  ASSERT_OK_AND_ASSIGN(auto settings, CreateSettings());
  FakeExternalWeightModelResources resources(
      absl::NotFoundError("No weights section."), /*scoped_file=*/std::nullopt);
  resources.SetModelBuffer(BuildModelWithExternalBufferGroups(
      {"", "unknown"},
      {{1, weight_loader::streaming::kLutMoeRecordsPackingV1}}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto& streaming, options.GetOptions<litert::WeightStreamingOptions>());
  LITERT_ASSERT_OK(streaming.AddBank("other", "other.bin"));

  EXPECT_THAT(
      AddStreamingAndExternalWeightOptions(settings, resources, options),
      StatusIs(absl::StatusCode::kNotFound, HasSubstr("unknown")));
}

TEST(NvidiaWeightStreamingSupportTest,
     MissingWeightsSectionIsAnErrorForStreamedGroups) {
  ASSERT_OK_AND_ASSIGN(auto settings, CreateSettings());
  FakeExternalWeightModelResources resources(
      absl::NotFoundError("No weights section."), /*scoped_file=*/std::nullopt);
  resources.SetModelBuffer(BuildModelWithExternalBufferGroups(
      {"", "tflite_weights"},
      {{1, weight_loader::streaming::kExpertRecordsPackingV2}}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());

  EXPECT_THAT(
      AddNvidiaWeightStreamingOptions(settings, resources, options),
      StatusIs(absl::StatusCode::kNotFound, HasSubstr("tflite_weights")));
}

TEST(NvidiaWeightStreamingSupportTest,
     SidecarKeepsTheSectionForPlainBuffersInTheSameGroup) {
  ASSERT_OK_AND_ASSIGN(auto settings, CreateSettings());
  ASSERT_OK_AND_ASSIGN(auto file, ScopedFile::Open(TestModelPath()));
  FakeExternalWeightModelResources resources(
      std::pair<size_t, size_t>(100, 250), std::move(file));
  resources.SetModelBuffer(BuildModelWithExternalBufferGroups(
      {"", "tflite_weights"},
      {{1, weight_loader::streaming::kLutMoeRecordsPackingV1}, {1, ""}}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto& streaming, options.GetOptions<litert::WeightStreamingOptions>());
  LITERT_ASSERT_OK(streaming.AddBank("tflite_weights", "bank.bin"));

  ASSERT_OK(AddStreamingAndExternalWeightOptions(settings, resources, options));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto handle, ::litert::internal::LiteRtOptionsPtrBuilder::Build(
                       options, env.GetHolder()));

  ASSERT_NE(handle->scoped_weight_source, nullptr);
  EXPECT_TRUE(
      handle->scoped_weight_source->sections.contains("tflite_weights"));
}

TEST(NvidiaWeightStreamingSupportTest, InvalidStreamedGroupIndexIsAnError) {
  ASSERT_OK_AND_ASSIGN(auto settings, CreateSettings());
  FakeExternalWeightModelResources resources(
      absl::NotFoundError("No weights section."), /*scoped_file=*/std::nullopt);
  resources.SetModelBuffer(BuildModelWithExternalBufferGroups(
      {"tflite_weights"},
      {{1, weight_loader::streaming::kExpertRecordsPackingV1}}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());

  EXPECT_THAT(
      AddNvidiaWeightStreamingOptions(settings, resources, options),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("index 1")));
}

TEST(NvidiaWeightStreamingSupportTest,
     SettingsReachTheModelThatTheExecutorCompiles) {
  const std::string model_path =
      (std::filesystem::path(::testing::SrcDir()) /
       "litert_lm/runtime/testdata/test_lm.litertlm")
          .string();
  ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(model_path));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(scoped_file)));
  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       ModelResourcesLitertLm::Create(std::move(loader)));
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(32);
  CpuConfig config;
  config.number_of_threads = 4;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  // The executor asks for the settings of its model file when it compiles: a
  // value that LiteRT refuses fails the creation.
  {
    ScopedWeightStreamingSettings scoped(model_path, {.io_threads = 0});
    EXPECT_THAT(LlmLiteRtCompiledModelExecutorStatic::Create(
                    executor_settings, env, *model_resources),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Without settings the same model compiles.
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  EXPECT_NE(executor, nullptr);
}

}  // namespace
}  // namespace litert::lm
