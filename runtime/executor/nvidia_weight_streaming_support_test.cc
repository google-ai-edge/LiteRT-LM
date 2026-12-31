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
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/c/litert_opaque_options.h"  // from @litert
#include "litert/c/litert_options.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_weight_streaming_options.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {
namespace {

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

}  // namespace
}  // namespace litert::lm
