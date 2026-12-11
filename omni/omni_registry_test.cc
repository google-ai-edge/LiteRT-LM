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

#include "omni/omni_registry.h"

#include <cstdint>
#include <filesystem>  // NOLINT
#include <fstream>
#include <ios>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "google/protobuf/any.pb.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/c/litert_common.h"  // from @litert
#include "litert/c/options/litert_gpu_options.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_cpu_options.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#if !defined(LITERT_DISABLE_NPU)
#include "litert/cc/options/litert_google_tensor_options.h"  // from @litert
#include "litert/cc/options/litert_qualcomm_options.h"  // from @litert
#endif  // !defined(LITERT_DISABLE_NPU)
#include "omni/base/model_utils.h"
#include "omni/omni_engine.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "runtime/proto/any2any_session_config.pb.h"
#include "runtime/proto/image_gen_model_type.pb.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "runtime/proto/speech2text_session_config.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "runtime/proto/text2speech_metadata.pb.h"
#include "runtime/proto/text2speech_model_type.pb.h"
#include "runtime/proto/text2speech_session_config.pb.h"
#include "runtime/util/file_util.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::EndsWith;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::NotNull;
using ::testing::StartsWith;

void WriteTestLitertLmWithMetadataSection(
    const std::string& path, lm::schema::AnySectionDataType section_type,
    const MessageLite& embedded_metadata) {
  const std::string serialized = embedded_metadata.SerializeAsString();
  constexpr uint64_t kDataOffset = 512;

  flatbuffers::FlatBufferBuilder builder(256);
  auto meta_section = lm::schema::CreateSectionObject(
      builder, /*items=*/0, /*begin_offset=*/kDataOffset,
      /*end_offset=*/kDataOffset + serialized.size(), section_type);
  std::vector<flatbuffers::Offset<lm::schema::SectionObject>> sections = {
      meta_section};
  auto section_metadata = lm::schema::CreateSectionMetadata(
      builder, builder.CreateVector(sections));
  auto metadata =
      lm::schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);
  builder.Finish(metadata);

  std::ofstream file(path, std::ios::binary);
  file.write("LITERTLM", 8);
  uint32_t major_version = 1;
  uint32_t minor_version = 0;
  uint32_t patch_version = 0;
  uint32_t padding = 0;
  file.write(reinterpret_cast<const char*>(&major_version), sizeof(uint32_t));
  file.write(reinterpret_cast<const char*>(&minor_version), sizeof(uint32_t));
  file.write(reinterpret_cast<const char*>(&patch_version), sizeof(uint32_t));
  file.write(reinterpret_cast<const char*>(&padding), sizeof(uint32_t));
  uint64_t header_end_offset = 32 + builder.GetSize();
  file.write(reinterpret_cast<const char*>(&header_end_offset),
             sizeof(uint64_t));
  file.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),
             builder.GetSize());
  std::string pad(kDataOffset - header_end_offset, '\0');
  file.write(pad.data(), pad.size());
  file.write(serialized.data(), serialized.size());
}

void WriteTestLitertLmWithSpeech2TextMetadata(
    const std::string& path,
    const lm::proto::Speech2TextMetadata& embedded_metadata) {
  WriteTestLitertLmWithMetadataSection(
      path, lm::schema::AnySectionDataType_Speech2TextMetadataProto,
      embedded_metadata);
}

void WriteTestLitertLmWithAny2AnyMetadata(
    const std::string& path,
    const lm::proto::Any2AnyMetadata& embedded_metadata) {
  WriteTestLitertLmWithMetadataSection(
      path, lm::schema::AnySectionDataType_Any2AnyMetadataProto,
      embedded_metadata);
}

void WriteTestLitertLmWithText2SpeechMetadata(
    const std::string& path,
    const lm::proto::Text2SpeechMetadata& embedded_metadata) {
  WriteTestLitertLmWithMetadataSection(
      path, lm::schema::AnySectionDataType_Text2SpeechMetadataProto,
      embedded_metadata);
}

void WriteTestLitertLmWithText2ImageMetadata(
    const std::string& path,
    const lm::proto::Text2ImageMetadata& embedded_metadata) {
  WriteTestLitertLmWithMetadataSection(
      path, lm::schema::AnySectionDataType_Text2ImageMetadataProto,
      embedded_metadata);
}

class FakeSessionFactory : public OmniSessionFactory {
 public:
  absl::StatusOr<std::unique_ptr<OmniSession>> Create(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull
      /*input_source*/) override {
    return absl::UnimplementedError("FakeSessionFactory::Create");
  }
};

TEST(OmniRegistryTest, ResolvesSessionConfigAndMetadataProtoTypeIds) {
  auto& registry = OmniRegistry::Get();
  EXPECT_THAT(registry.ResolveSessionConfigProtoTypeId("Speech2Text"),
              IsOkAndHolds("litert.lm.proto.Speech2TextSessionConfig"));
  EXPECT_THAT(registry.ResolveMetadataProtoTypeId("Speech2Text", ""),
              IsOkAndHolds("litert.lm.proto.Speech2TextMetadata"));

  EXPECT_THAT(registry.ResolveMetadataProtoTypeId("Speech2Text", "Custom"),
              IsOkAndHolds("litert.lm.proto.CustomMetadata"));
  EXPECT_THAT(
      registry.ResolveMetadataProtoTypeId("Speech2Text", "a.b.c.MyMetadata"),
      IsOkAndHolds("a.b.c.MyMetadata"));

  EXPECT_THAT(registry.ResolveSessionConfigProtoTypeId("d.e.f.MySessionConfig"),
              IsOkAndHolds("d.e.f.MySessionConfig"));
  EXPECT_THAT(registry.ResolveMetadataProtoTypeId("d.e.f.MySessionConfig",
                                                  /*metadata_type=*/""),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(registry.ResolveMetadataProtoTypeId("d.e.f.MySessionConfig",
                                                  "a.b.c.MyMetadata"),
              IsOkAndHolds("a.b.c.MyMetadata"));
}

TEST(OmniRegistryTest,
     RegisterSessionFactoryForwardsSettingsAndValidatesTypes) {
  auto& registry = OmniRegistry::Get();
  OmniEngine::Settings captured_settings;
  LiteRtDelegatePrecision captured_gpu_precision =
      kLiteRtDelegatePrecisionDefault;
  float captured_overlap_ratio = 0.0f;
  int captured_input_milliseconds = 0;

  ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
      .model_names = {"custom-registry-test-model",
                      "custom-registry-test-model-alias"},
      .get_session_factory =
          [&](absl::string_view /*model_name*/,
              const OmniEngine::Settings& settings,
              const MessageLite* absl_nullable session_cfg,
              const MessageLite* absl_nullable metadata,
              ::litert::Environment& /*env*/, ::litert::Options& options,
              std::shared_ptr<lm::ModelResources> absl_nullable
              /*lm_resources*/)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        captured_settings = settings;
        captured_gpu_precision = kLiteRtDelegatePrecisionDefault;
        if (auto gpu_options = options.GetOptions<::litert::GpuOptions>();
            gpu_options) {
          LrtGetGpuAcceleratorCompilationOptionsPrecision(
              &captured_gpu_precision, gpu_options->Get());
        }
        if (session_cfg != nullptr) {
          const auto* asr_cfg =
              static_cast<const lm::proto::Speech2TextSessionConfig*>(
                  session_cfg);
          captured_overlap_ratio = asr_cfg->overlap_ratio();
        }
        if (metadata != nullptr) {
          const auto* asr_meta =
              static_cast<const lm::proto::Speech2TextMetadata*>(metadata);
          captured_input_milliseconds = asr_meta->input_milliseconds();
        }
        return std::make_unique<FakeSessionFactory>();
      },
      .session_config_type_id = "Speech2Text",
      .model_remote_url = "https://example.com/custom_test_model.litertlm",
  }));

  absl::Cleanup cleanup = [&] {
    registry.UnregisterModel("custom-registry-test-model");
    registry.UnregisterModel("custom-registry-test-model-alias");
  };

  EXPECT_TRUE(registry.IsModelRegistered("custom-registry-test-model"));
  EXPECT_TRUE(registry.IsModelRegistered("custom-registry-test-model-alias"));
  ASSERT_OK_AND_ASSIGN(auto reg_model, registry.GetRegisteredModel(
                                           "custom-registry-test-model-alias"));
  EXPECT_EQ(reg_model.model_name, "custom-registry-test-model-alias");
  EXPECT_EQ(reg_model.canonical_model_name, "custom-registry-test-model");
  EXPECT_EQ(reg_model.model_remote_url,
            "https://example.com/custom_test_model.litertlm");
  EXPECT_EQ(reg_model.session_config_proto_type_id,
            "litert.lm.proto.Speech2TextSessionConfig");
  EXPECT_EQ(reg_model.metadata_proto_type_id,
            "litert.lm.proto.Speech2TextMetadata");

  OmniEngine::Settings caller_settings{
      .backend = OmniEngine::Settings::Backend::kGpu,
      .cache_dir = "/custom/cache",
      .num_threads = 8,
      .gpu_precision = ::litert::GpuOptions::Precision::kFp32,
  };
  lm::proto::Speech2TextSessionConfig caller_session_config;
  caller_session_config.set_overlap_ratio(0.5f);
  lm::proto::Speech2TextMetadata caller_metadata;
  caller_metadata.set_input_milliseconds(3000);

  ASSERT_OK_AND_ASSIGN(auto factory,
                       registry.CreateSessionFactory(
                           "custom-registry-test-model", caller_settings,
                           &caller_session_config, &caller_metadata));
  EXPECT_THAT(factory, NotNull());
  EXPECT_EQ(captured_settings.backend, OmniEngine::Settings::Backend::kGpu);
  EXPECT_EQ(captured_settings.cache_dir, "/custom/cache");
  EXPECT_EQ(captured_settings.num_threads, 8);
  EXPECT_EQ(captured_settings.gpu_precision,
            ::litert::GpuOptions::Precision::kFp32);
  EXPECT_EQ(EffectiveGpuPrecision(captured_settings),
            ::litert::GpuOptions::Precision::kFp32);
  EXPECT_EQ(captured_gpu_precision, kLiteRtDelegatePrecisionFp32);
  EXPECT_FLOAT_EQ(captured_overlap_ratio, 0.5f);
  EXPECT_EQ(captured_input_milliseconds, 3000);

  caller_settings.gpu_precision =
      ::litert::GpuOptions::Precision::kFp16WithFp32Accum;
  ASSERT_OK_AND_ASSIGN(auto factory_fp16_32,
                       registry.CreateSessionFactory(
                           "custom-registry-test-model", caller_settings,
                           &caller_session_config, &caller_metadata));
  EXPECT_THAT(factory_fp16_32, NotNull());
  EXPECT_EQ(EffectiveGpuPrecision(captured_settings),
            ::litert::GpuOptions::Precision::kFp16WithFp32Accum);
  EXPECT_EQ(captured_gpu_precision, kLiteRtDelegatePrecisionFp16WithFp32Accum);

  caller_settings.gpu_precision.reset();
  ASSERT_OK_AND_ASSIGN(auto factory_fp16,
                       registry.CreateSessionFactory(
                           "custom-registry-test-model", caller_settings,
                           &caller_session_config, &caller_metadata));
  EXPECT_THAT(factory_fp16, NotNull());
  EXPECT_EQ(EffectiveGpuPrecision(captured_settings), std::nullopt);
  EXPECT_EQ(captured_gpu_precision, kLiteRtDelegatePrecisionFp16);

  // Legacy compatibility: deprecated `force_fp32_on_gpu` maps to FP32 when
  // `gpu_precision` is unset, and explicit `gpu_precision` takes precedence.
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
  caller_settings.force_fp32_on_gpu = true;
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
  ASSERT_OK_AND_ASSIGN(auto factory_legacy_fp32,
                       registry.CreateSessionFactory(
                           "custom-registry-test-model", caller_settings,
                           &caller_session_config, &caller_metadata));
  EXPECT_THAT(factory_legacy_fp32, NotNull());
  EXPECT_EQ(EffectiveGpuPrecision(captured_settings),
            ::litert::GpuOptions::Precision::kFp32);
  EXPECT_EQ(captured_gpu_precision, kLiteRtDelegatePrecisionFp32);

  caller_settings.gpu_precision = ::litert::GpuOptions::Precision::kFp16;
  ASSERT_OK_AND_ASSIGN(auto factory_override_legacy,
                       registry.CreateSessionFactory(
                           "custom-registry-test-model", caller_settings,
                           &caller_session_config, &caller_metadata));
  EXPECT_THAT(factory_override_legacy, NotNull());
  EXPECT_EQ(EffectiveGpuPrecision(captured_settings),
            ::litert::GpuOptions::Precision::kFp16);
  EXPECT_EQ(captured_gpu_precision, kLiteRtDelegatePrecisionFp16);
}

TEST(OmniRegistryTest, ConfiguresWeightCachesOnlyForWritableCacheDir) {
  auto& registry = OmniRegistry::Get();
  std::string captured_cache_path;
  std::string captured_gpu_cache_key;
  std::string captured_gpu_serialization_dir;
  std::string captured_model_path;
  ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
      .model_names = {"weight-cache-test-model"},
      .get_session_factory =
          [&](absl::string_view /*model_name*/,
              const OmniEngine::Settings& settings,
              const MessageLite* absl_nullable /*session_cfg*/,
              const MessageLite* absl_nullable /*metadata*/,
              ::litert::Environment& /*env*/, ::litert::Options& options,
              std::shared_ptr<lm::ModelResources> absl_nullable
              /*lm_resources*/)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        captured_cache_path.clear();
        captured_gpu_cache_key.clear();
        captured_gpu_serialization_dir.clear();
        captured_model_path = settings.model_path;
        auto cpu_options = options.GetOptions<::litert::CpuOptions>();
        if (cpu_options) {
          auto path = cpu_options->GetXNNPackWeightCachePath();
          if (path) {
            captured_cache_path = std::string(*path);
          }
        }
        if (settings.backend == OmniEngine::Settings::Backend::kGpu) {
          auto gpu_options = options.GetOptions<::litert::GpuOptions>();
          if (gpu_options) {
            const char* key = nullptr;
            if (LrtGetGpuAcceleratorCompilationOptionsModelCacheKey(
                    &key, gpu_options->Get()) == kLiteRtStatusOk &&
                key != nullptr) {
              captured_gpu_cache_key = key;
            }
            const char* dir = nullptr;
            if (LrtGetGpuAcceleratorCompilationOptionsSerializationDir(
                    &dir, gpu_options->Get()) == kLiteRtStatusOk &&
                dir != nullptr) {
              captured_gpu_serialization_dir = dir;
            }
          }
        }
        return std::make_unique<FakeSessionFactory>();
      },
      .session_config_type_id = "Speech2Text",
  }));
  absl::Cleanup cleanup = [&] {
    registry.UnregisterModel("weight-cache-test-model");
  };

  // Caches are only configured for an existing model file.
  const std::filesystem::path root =
      std::filesystem::path(::testing::TempDir()) / "omni_registry_cache";
  std::filesystem::remove_all(root);
  const std::filesystem::path model_dir = root / "models";
  std::filesystem::create_directories(model_dir);
  const std::string model_path = (model_dir / "model.tflite").string();
  std::ofstream(model_path) << "model";
  const std::string cache_dir = (root / "cache").string();

  // An explicit cache directory is created and holds a model-specific cache.
  ASSERT_OK(registry.CreateSessionFactory(
      "weight-cache-test-model",
      OmniEngine::Settings{.cache_dir = cache_dir, .model_path = model_path}));
  EXPECT_THAT(captured_cache_path,
              StartsWith(cache_dir + "/weight-cache-test-model_"));
  EXPECT_THAT(captured_cache_path, EndsWith(".xnnpack_cache"));

  // On GPU, programs and GPU-layout weights are serialized under the same
  // directory with the same model-specific key.
  ASSERT_OK(registry.CreateSessionFactory(
      "weight-cache-test-model",
      OmniEngine::Settings{.backend = OmniEngine::Settings::Backend::kGpu,
                           .cache_dir = cache_dir,
                           .model_path = model_path}));
  EXPECT_EQ(captured_gpu_serialization_dir, cache_dir);
  EXPECT_THAT(captured_gpu_cache_key, StartsWith("weight-cache-test-model_"));
  EXPECT_THAT(captured_gpu_cache_key, testing::EndsWith("_fp16"));
  const std::string fp16_key = captured_gpu_cache_key;

  ASSERT_OK(registry.CreateSessionFactory(
      "weight-cache-test-model",
      OmniEngine::Settings{
          .backend = OmniEngine::Settings::Backend::kGpu,
          .cache_dir = cache_dir,
          .gpu_precision = ::litert::GpuOptions::Precision::kFp16WithFp32Accum,
          .model_path = model_path}));
  EXPECT_THAT(captured_gpu_cache_key, testing::EndsWith("_fp16_32"));
  EXPECT_NE(captured_gpu_cache_key, fp16_key);

  ASSERT_OK(registry.CreateSessionFactory(
      "weight-cache-test-model",
      OmniEngine::Settings{
          .backend = OmniEngine::Settings::Backend::kGpu,
          .cache_dir = cache_dir,
          .gpu_precision = ::litert::GpuOptions::Precision::kFp32,
          .model_path = model_path}));
  EXPECT_THAT(captured_gpu_cache_key, testing::EndsWith("_fp32"));
  EXPECT_NE(captured_gpu_cache_key, fp16_key);

  // An empty cache directory puts caches next to the model file.
  ASSERT_OK(registry.CreateSessionFactory(
      "weight-cache-test-model",
      OmniEngine::Settings{.model_path = model_path}));
  EXPECT_THAT(captured_cache_path,
              StartsWith(model_dir.string() + "/weight-cache-test-model_"));

  // An explicit cache directory that cannot be created is an error.
  EXPECT_THAT(registry.CreateSessionFactory(
                  "weight-cache-test-model",
                  OmniEngine::Settings{.cache_dir = "/non/existent/cache/dir",
                                       .model_path = model_path}),
              StatusIs(absl::StatusCode::kPermissionDenied));

  // A read-only cache directory that holds the model file (e.g. pre-installed
  // models) loads without caches; one without the model is still an error.
  const std::filesystem::path read_only_dir = root / "read_only";
  std::filesystem::create_directories(read_only_dir);
  const std::string read_only_model = (read_only_dir / "model.tflite").string();
  std::ofstream(read_only_model) << "model";
  std::filesystem::permissions(read_only_dir,
                               std::filesystem::perms::owner_write |
                                   std::filesystem::perms::group_write |
                                   std::filesystem::perms::others_write,
                               std::filesystem::perm_options::remove);
  if (!lm::IsDirectoryWritable(read_only_dir.string())) {  // Not as root.
    ASSERT_OK(registry.CreateSessionFactory(
        "weight-cache-test-model",
        OmniEngine::Settings{.cache_dir = read_only_dir.string(),
                             .model_path = read_only_model}));
    EXPECT_THAT(captured_cache_path, IsEmpty());
    EXPECT_THAT(registry.CreateSessionFactory(
                    "weight-cache-test-model",
                    OmniEngine::Settings{.cache_dir = read_only_dir.string(),
                                         .model_path = model_path}),
                StatusIs(absl::StatusCode::kPermissionDenied));
  }
  std::filesystem::permissions(read_only_dir,
                               std::filesystem::perms::owner_write,
                               std::filesystem::perm_options::add);

  // ":nocache" disables the caches but still resolves the model file under the
  // default download directory.
  ASSERT_OK(registry.CreateSessionFactory(
      "weight-cache-test-model",
      OmniEngine::Settings{.cache_dir = ":nocache"}));
  EXPECT_THAT(captured_cache_path, IsEmpty());
  EXPECT_THAT(captured_model_path, StartsWith("/tmp/omni_models/"));
  ASSERT_OK(registry.CreateSessionFactory(
      "weight-cache-test-model",
      OmniEngine::Settings{.backend = OmniEngine::Settings::Backend::kGpu,
                           .cache_dir = ":nocache",
                           .model_path = model_path}));
  EXPECT_THAT(captured_gpu_cache_key, IsEmpty());
  EXPECT_THAT(captured_gpu_serialization_dir, IsEmpty());
}

TEST(OmniRegistryTest, DeletesOnlyStaleCachesOfTheSameModel) {
  auto& registry = OmniRegistry::Get();
  ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
      .model_names = {"stale-cache-test-model"},
      .get_session_factory =
          [](absl::string_view, const OmniEngine::Settings&,
             const MessageLite* absl_nullable, const MessageLite* absl_nullable,
             ::litert::Environment&, ::litert::Options&,
             std::shared_ptr<lm::ModelResources> absl_nullable)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        return std::make_unique<FakeSessionFactory>();
      },
      .session_config_type_id = "Speech2Text",
  }));
  absl::Cleanup cleanup = [&] {
    registry.UnregisterModel("stale-cache-test-model");
  };
  const std::filesystem::path dir =
      std::filesystem::path(::testing::TempDir()) / "omni_registry_stale";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string model_path = (dir / "model.tflite").string();
  std::ofstream(model_path) << "model";
  const auto touch = [&](absl::string_view name) {
    std::ofstream((dir / std::string(name)).string()) << "x";
  };
  // Built from an older version of the same model file: deleted.
  touch("stale-cache-test-model_1_2.xnnpack_cache");
  // Another model whose name starts with "stale-cache-test-model_": kept.
  touch("stale-cache-test-model_v2_1_2.xnnpack_cache");
  // Unrelated file: kept.
  touch("other-model_1_2.xnnpack_cache");

  ASSERT_OK(registry.CreateSessionFactory(
      "stale-cache-test-model",
      OmniEngine::Settings{.cache_dir = dir.string(),
                           .model_path = model_path}));

  EXPECT_FALSE(std::filesystem::exists(
      dir / "stale-cache-test-model_1_2.xnnpack_cache"));
  EXPECT_TRUE(std::filesystem::exists(
      dir / "stale-cache-test-model_v2_1_2.xnnpack_cache"));
  EXPECT_TRUE(std::filesystem::exists(dir / "other-model_1_2.xnnpack_cache"));
}

TEST(OmniRegistryTest, FindModelNameForPathMatchesLongestRegisteredName) {
  auto& registry = OmniRegistry::Get();
  const auto factory = [](absl::string_view, const OmniEngine::Settings&,
                          const MessageLite* absl_nullable,
                          const MessageLite* absl_nullable,
                          ::litert::Environment&, ::litert::Options&,
                          std::shared_ptr<lm::ModelResources> absl_nullable)
      -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
    return std::make_unique<FakeSessionFactory>();
  };
  ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
      .model_names = {"find-test-model", "find-test-model-v2"},
      .get_session_factory = factory,
      .session_config_type_id = "Speech2Text",
  }));
  absl::Cleanup cleanup = [&] {
    registry.UnregisterModel("find-test-model");
    registry.UnregisterModel("find-test-model-v2");
  };

  EXPECT_THAT(registry.FindModelNameForPath("/x/Find_Test_Model_int8.litertlm"),
              IsOkAndHolds("find-test-model"));
  EXPECT_THAT(
      registry.FindModelNameForPath("/x/find_test_model_v2_int8_gpu.litertlm"),
      IsOkAndHolds("find-test-model-v2"));
  // File stem takes precedence over parent directory name.
  EXPECT_THAT(registry.FindModelNameForPath(
                  "/x/find_test_model_v2_dir/find_test_model_int8.litertlm"),
              IsOkAndHolds("find-test-model"));
  // Generic file name falls back to parent directory name.
  EXPECT_THAT(
      registry.FindModelNameForPath("/x/find_test_model_v2_dir/model.litertlm"),
      IsOkAndHolds("find-test-model-v2"));
  EXPECT_THAT(registry.FindModelNameForPath("/x/unrelated.litertlm"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(OmniRegistryTest, FindModelNameForPathHandlesVersionDotsAndExtensions) {
  auto& registry = OmniRegistry::Get();
  const auto factory = [](absl::string_view, const OmniEngine::Settings&,
                          const MessageLite* absl_nullable,
                          const MessageLite* absl_nullable,
                          ::litert::Environment&, ::litert::Options&,
                          std::shared_ptr<lm::ModelResources> absl_nullable)
      -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
    return std::make_unique<FakeSessionFactory>();
  };
  ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
      .model_names = {"dot-qwen2", "dot-qwen2.5-omni-3b", "dot-minicpm-o",
                      "dot-minicpm-o-4.5", "litert", "fooext", "dot-prefix",
                      "dot-prefix.l", "dot.named.model"},
      .get_session_factory = factory,
      .session_config_type_id = "Any2Any",
  }));
  absl::Cleanup cleanup = [&] {
    registry.UnregisterModel("dot-qwen2");
    registry.UnregisterModel("dot-qwen2.5-omni-3b");
    registry.UnregisterModel("dot-minicpm-o");
    registry.UnregisterModel("dot-minicpm-o-4.5");
    registry.UnregisterModel("litert");
    registry.UnregisterModel("fooext");
    registry.UnregisterModel("dot-prefix");
    registry.UnregisterModel("dot-prefix.l");
    registry.UnregisterModel("dot.named.model");
  };

  // Directory paths with version dots and no trailing slash must not lose the
  // suffix after `.` to `path::stem()`, and must prefer the longer versioned
  // model over shorter prefix aliases (e.g. `dot-qwen2`, `dot-minicpm-o`).
  EXPECT_THAT(registry.FindModelNameForPath("/x/dot-qwen2.5-omni-3b"),
              IsOkAndHolds("dot-qwen2.5-omni-3b"));
  EXPECT_THAT(registry.FindModelNameForPath("/x/dot-qwen2.5-omni-3b/"),
              IsOkAndHolds("dot-qwen2.5-omni-3b"));
  EXPECT_THAT(registry.FindModelNameForPath("/x/dot-qwen2.5-omni-3b//"),
              IsOkAndHolds("dot-qwen2.5-omni-3b"));
  EXPECT_THAT(registry.FindModelNameForPath("dot-qwen2.5-omni-3b"),
              IsOkAndHolds("dot-qwen2.5-omni-3b"));
  EXPECT_THAT(registry.FindModelNameForPath("/x/dot-qwen2.5-omni-3b_int8"),
              IsOkAndHolds("dot-qwen2.5-omni-3b"));
  EXPECT_THAT(registry.FindModelNameForPath("/x/dot-qwen2.5-omni-3b_int8/"),
              IsOkAndHolds("dot-qwen2.5-omni-3b"));
  EXPECT_THAT(registry.FindModelNameForPath("/x/dot-minicpm-o-4.5"),
              IsOkAndHolds("dot-minicpm-o-4.5"));
  EXPECT_THAT(registry.FindModelNameForPath("/x/dot-minicpm-o-4.5/"),
              IsOkAndHolds("dot-minicpm-o-4.5"));
  EXPECT_THAT(registry.FindModelNameForPath("/x/dot-minicpm-o-4.5_fp16"),
              IsOkAndHolds("dot-minicpm-o-4.5"));
  EXPECT_THAT(registry.FindModelNameForPath("/x/v1.0_dot-minicpm-o"),
              IsOkAndHolds("dot-minicpm-o"));
  EXPECT_THAT(registry.FindModelNameForPath("/x/prefix_dot.named.model_v2"),
              IsOkAndHolds("dot.named.model"));

  // `.litertlm` file names with version dots and generic filenames under a
  // dotted parent directory.
  EXPECT_THAT(
      registry.FindModelNameForPath("/x/foo/dot-qwen2.5-omni-3b.litertlm"),
      IsOkAndHolds("dot-qwen2.5-omni-3b"));
  EXPECT_THAT(
      registry.FindModelNameForPath("/x/dot-qwen2.5-omni-3b/model.litertlm"),
      IsOkAndHolds("dot-qwen2.5-omni-3b"));
  EXPECT_THAT(
      registry.FindModelNameForPath("dot-qwen2.5-omni-3b/model.litertlm"),
      IsOkAndHolds("dot-qwen2.5-omni-3b"));
  EXPECT_THAT(registry.FindModelNameForPath("/x/dot-qwen2.5-omni-3b/weights/"),
              IsOkAndHolds("dot-qwen2.5-omni-3b"));

  // File extensions must not trigger spurious matches (both known extensions
  // like `.litertlm` and unknown extensions like `.fooext`).
  EXPECT_THAT(registry.FindModelNameForPath("/x/unrelated/model.litertlm"),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(registry.FindModelNameForPath("/x/dot-prefix.litertlm"),
              IsOkAndHolds("dot-prefix"));
  EXPECT_THAT(registry.FindModelNameForPath("/x/unrelated/model.fooext"),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(
      registry.FindModelNameForPath("/x/dot-qwen2.5-omni-3b/model.fooext"),
      IsOkAndHolds("dot-qwen2.5-omni-3b"));

  // Trailing slashes do not widen matching to grandparent directories.
  EXPECT_THAT(
      registry.FindModelNameForPath("/x/dot-qwen2.5-omni-3b/other/unrelated/"),
      StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(registry.FindModelNameForPath(""),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(registry.FindModelNameForPath("/"),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(registry.FindModelNameForPath("///"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(OmniRegistryTest, CaseInsensitiveLookupForRegisteredModels) {
  auto& registry = OmniRegistry::Get();
  std::string captured_model_name;
  std::string captured_model_path;
  ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
      .model_names = {"case-lookup-test-model", "Mixed/Case-Model",
                      "case-exact-pair", "Case-Exact-Pair"},
      .get_session_factory = [&](absl::string_view model_name,
                                 const OmniEngine::Settings& settings,
                                 const MessageLite*, const MessageLite*,
                                 ::litert::Environment&, ::litert::Options&,
                                 std::shared_ptr<lm::ModelResources>)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        captured_model_name = std::string(model_name);
        captured_model_path = settings.model_path;
        return std::make_unique<FakeSessionFactory>();
      },
      .session_config_type_id = "Any2Any",
  }));
  absl::Cleanup cleanup = [&] {
    registry.UnregisterModel("case-lookup-test-model");
    registry.UnregisterModel("Mixed/Case-Model");
    registry.UnregisterModel("case-exact-pair");
    registry.UnregisterModel("Case-Exact-Pair");
  };

  const OmniEngine::Settings settings{.cache_dir = ":nocache"};

  // Lowercase registered name matched by mixed/uppercase queries.
  EXPECT_TRUE(registry.IsModelRegistered("Case-Lookup-Test-Model"));
  ASSERT_OK_AND_ASSIGN(OmniRegistry::RegisteredModel reg,
                       registry.GetRegisteredModel("CASE-LOOKUP-TEST-MODEL"));
  EXPECT_EQ(reg.model_name, "case-lookup-test-model");
  EXPECT_EQ(reg.canonical_model_name, "case-lookup-test-model");
  ASSERT_OK(registry.CreateSessionFactory("CASE-LOOKUP-TEST-MODEL", settings));
  EXPECT_EQ(captured_model_name, "case-lookup-test-model");

  // Mixed-case registered alias matched by lowercase queries and forwarded
  // with its registered casing (not treated as a raw path despite '/').
  EXPECT_TRUE(registry.IsModelRegistered("mixed/case-model"));
  ASSERT_OK_AND_ASSIGN(OmniRegistry::RegisteredModel mixed_reg,
                       registry.GetRegisteredModel("mixed/case-model"));
  EXPECT_EQ(mixed_reg.model_name, "Mixed/Case-Model");
  EXPECT_EQ(mixed_reg.canonical_model_name, "case-lookup-test-model");
  ASSERT_OK(registry.CreateSessionFactory("mixed/case-model", settings));
  EXPECT_EQ(captured_model_name, "Mixed/Case-Model");
  EXPECT_NE(captured_model_path, "mixed/case-model");

  // Exact match takes precedence over case-insensitive fallback.
  ASSERT_OK_AND_ASSIGN(OmniRegistry::RegisteredModel exact_lower,
                       registry.GetRegisteredModel("case-exact-pair"));
  EXPECT_EQ(exact_lower.model_name, "case-exact-pair");
  ASSERT_OK_AND_ASSIGN(OmniRegistry::RegisteredModel exact_mixed,
                       registry.GetRegisteredModel("Case-Exact-Pair"));
  EXPECT_EQ(exact_mixed.model_name, "Case-Exact-Pair");
}

TEST(OmniRegistryTest, ResolvesModelByPathWhenModelNameNotExact) {
  auto& registry = OmniRegistry::Get();
  std::string resolved_name;

  ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
      .model_names = {"whisper-resolve-test"},
      .get_session_factory =
          [&](absl::string_view model_name,
              const OmniEngine::Settings& /*settings*/,
              const MessageLite* /*session_cfg*/,
              const MessageLite* /*metadata*/, ::litert::Environment& /*env*/,
              ::litert::Options& /*options*/,
              std::shared_ptr<lm::ModelResources> /*lm_resources*/)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        resolved_name = std::string(model_name);
        return std::make_unique<FakeSessionFactory>();
      },
      .session_config_type_id = "Speech2Text",
  }));
  absl::Cleanup cleanup = [&] {
    registry.UnregisterModel("whisper-resolve-test");
  };

  OmniEngine::Settings path_settings{
      .model_path = "/tmp/my_whisper_resolve_test_v1.litertlm",
  };
  ASSERT_OK_AND_ASSIGN(
      auto factory_by_path,
      registry.CreateSessionFactory(/*model_name=*/"", path_settings));
  EXPECT_THAT(factory_by_path, NotNull());
  EXPECT_EQ(resolved_name, "whisper-resolve-test");
}

TEST(OmniRegistryTest, RejectsMismatchedProtoTypesAtFactoryCreation) {
  auto& registry = OmniRegistry::Get();
  ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
      .model_names = {"proto-type-check-model"},
      .get_session_factory = [](absl::string_view, const OmniEngine::Settings&,
                                const MessageLite*, const MessageLite*,
                                ::litert::Environment&, ::litert::Options&,
                                std::shared_ptr<lm::ModelResources>)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        return std::make_unique<FakeSessionFactory>();
      },
      .session_config_type_id = "Speech2Text",
  }));
  absl::Cleanup cleanup = [&] {
    registry.UnregisterModel("proto-type-check-model");
  };

  lm::proto::Text2SpeechSessionConfig wrong_session_config;
  EXPECT_THAT(registry.CreateSessionFactory("proto-type-check-model", {},
                                            &wrong_session_config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("litert.lm.proto.Speech2TextSessionConfig")));
}

TEST(OmniRegistryTest,
     MergesEmbeddedSpeech2TextMetadataAndReplacesDecodeStartTokens) {
  auto& registry = OmniRegistry::Get();
  lm::proto::Speech2TextMetadata captured_metadata;

  ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
      .model_names = {"asr-metadata-merge-test-model"},
      .get_session_factory =
          [&](absl::string_view /*model_name*/,
              const OmniEngine::Settings& /*settings*/,
              const MessageLite* /*session_cfg*/,
              const MessageLite* absl_nullable metadata,
              ::litert::Environment& /*env*/, ::litert::Options& /*options*/,
              std::shared_ptr<lm::ModelResources> /*lm_resources*/)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        if (metadata != nullptr) {
          captured_metadata.CheckTypeAndMergeFrom(*metadata);
        }
        return std::make_unique<FakeSessionFactory>();
      },
      .session_config_type_id = "Speech2Text",
  }));
  absl::Cleanup cleanup = [&] {
    registry.UnregisterModel("asr-metadata-merge-test-model");
  };

  const std::string test_model_path =
      absl::StrCat(::testing::TempDir(), "/asr_metadata_merge_test.litertlm");
  lm::proto::Speech2TextMetadata embedded_metadata;
  embedded_metadata.set_input_milliseconds(30000);
  embedded_metadata.set_decode_stop_token_id(50257);
  embedded_metadata.add_decode_start_token_ids(50258);
  embedded_metadata.add_decode_start_token_ids(50259);
  WriteTestLitertLmWithSpeech2TextMetadata(test_model_path, embedded_metadata);

  OmniEngine::Settings settings{.model_path = test_model_path};

  // 1. Caller provides custom decode_start_token_ids: should replace embedded
  // decode_start_token_ids rather than appending, while preserving embedded
  // scalar fields not set by caller.
  lm::proto::Speech2TextMetadata caller_metadata;
  caller_metadata.add_decode_start_token_ids(999);
  ASSERT_OK_AND_ASSIGN(auto factory1,
                       registry.CreateSessionFactory(
                           "asr-metadata-merge-test-model", settings,
                           /*session_config=*/nullptr, &caller_metadata));
  EXPECT_THAT(factory1, NotNull());
  EXPECT_EQ(captured_metadata.input_milliseconds(), 30000);
  EXPECT_EQ(captured_metadata.decode_stop_token_id(), 50257);
  EXPECT_THAT(captured_metadata.decode_start_token_ids(), ElementsAre(999));

  // 2. Caller omits decode_start_token_ids: embedded decode_start_token_ids
  // should be preserved.
  captured_metadata.Clear();
  lm::proto::Speech2TextMetadata caller_metadata_no_tokens;
  caller_metadata_no_tokens.set_input_milliseconds(15000);
  ASSERT_OK_AND_ASSIGN(
      auto factory2,
      registry.CreateSessionFactory("asr-metadata-merge-test-model", settings,
                                    /*session_config=*/nullptr,
                                    &caller_metadata_no_tokens));
  EXPECT_THAT(factory2, NotNull());
  EXPECT_EQ(captured_metadata.input_milliseconds(), 15000);
  EXPECT_EQ(captured_metadata.decode_stop_token_id(), 50257);
  EXPECT_THAT(captured_metadata.decode_start_token_ids(),
              ElementsAre(50258, 50259));
}

TEST(OmniRegistryTest,
     MergesEmbeddedAny2AnyMetadataAndForwardsAny2AnySessionConfig) {
  auto& registry = OmniRegistry::Get();
  lm::proto::Any2AnySessionConfig captured_session_config;
  lm::proto::Any2AnyMetadata captured_metadata;

  ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
      .model_names = {"any2any-metadata-merge-test-model"},
      .get_session_factory =
          [&](absl::string_view /*model_name*/,
              const OmniEngine::Settings& /*settings*/,
              const MessageLite* absl_nullable session_cfg,
              const MessageLite* absl_nullable metadata,
              ::litert::Environment& /*env*/, ::litert::Options& /*options*/,
              std::shared_ptr<lm::ModelResources> /*lm_resources*/)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        captured_session_config.Clear();
        captured_metadata.Clear();
        if (session_cfg != nullptr) {
          captured_session_config.CheckTypeAndMergeFrom(*session_cfg);
        }
        if (metadata != nullptr) {
          captured_metadata.CheckTypeAndMergeFrom(*metadata);
        }
        return std::make_unique<FakeSessionFactory>();
      },
      .session_config_type_id = "Any2Any",
  }));
  absl::Cleanup cleanup = [&] {
    registry.UnregisterModel("any2any-metadata-merge-test-model");
  };

  const std::string test_model_path = absl::StrCat(
      ::testing::TempDir(), "/any2any_metadata_merge_test.litertlm");
  lm::proto::Any2AnyMetadata embedded_metadata;
  embedded_metadata.set_input_sample_rate_hz(16000);
  embedded_metadata.set_output_sample_rate_hz(24000);
  embedded_metadata.set_system_prompt("Default system prompt");
  WriteTestLitertLmWithAny2AnyMetadata(test_model_path, embedded_metadata);

  OmniEngine::Settings settings{
      .cache_dir = ":nocache",
      .model_path = test_model_path,
  };

  // 1. Embedded Any2AnyMetadata is merged with caller Any2AnyMetadata and
  // Any2AnySessionConfig is validated and forwarded.
  lm::proto::Any2AnySessionConfig caller_session_config;
  caller_session_config.set_generate_audio(true);
  caller_session_config.set_max_new_tokens(128);
  lm::proto::Any2AnyMetadata caller_metadata;
  caller_metadata.set_system_prompt("Caller override prompt");
  ASSERT_OK_AND_ASSIGN(auto factory1,
                       registry.CreateSessionFactory(
                           "any2any-metadata-merge-test-model", settings,
                           &caller_session_config, &caller_metadata));
  EXPECT_THAT(factory1, NotNull());
  EXPECT_TRUE(captured_session_config.generate_audio());
  EXPECT_EQ(captured_session_config.max_new_tokens(), 128);
  EXPECT_EQ(captured_metadata.input_sample_rate_hz(), 16000);
  EXPECT_EQ(captured_metadata.output_sample_rate_hz(), 24000);
  EXPECT_EQ(captured_metadata.system_prompt(), "Caller override prompt");

  // 2. When caller metadata is nullptr, embedded Any2AnyMetadata is forwarded.
  ASSERT_OK_AND_ASSIGN(auto factory2,
                       registry.CreateSessionFactory(
                           "any2any-metadata-merge-test-model", settings));
  EXPECT_THAT(factory2, NotNull());
  EXPECT_EQ(captured_metadata.input_sample_rate_hz(), 16000);
  EXPECT_EQ(captured_metadata.output_sample_rate_hz(), 24000);
  EXPECT_EQ(captured_metadata.system_prompt(), "Default system prompt");

  // 3. Mismatched session_config or metadata proto types are rejected.
  lm::proto::Speech2TextSessionConfig wrong_session_config;
  EXPECT_THAT(registry.CreateSessionFactory("any2any-metadata-merge-test-model",
                                            settings, &wrong_session_config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("litert.lm.proto.Any2AnySessionConfig")));
  lm::proto::Speech2TextMetadata wrong_metadata;
  EXPECT_THAT(registry.CreateSessionFactory(
                  "any2any-metadata-merge-test-model", settings,
                  /*session_config=*/nullptr, &wrong_metadata),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("litert.lm.proto.Any2AnyMetadata")));
}

TEST(OmniRegistryTest, ConfiguresNpuEnvironmentAndCompilationOptions) {
  auto& registry = OmniRegistry::Get();
  std::string captured_dispatch_dir;
  std::string captured_compiler_plugin_dir;
  std::string captured_settings_dispatch_dir;
  int captured_accelerators = 0;
#if !defined(LITERT_DISABLE_NPU)
  qualcomm::QualcommOptions::HtpPerformanceMode captured_qnn_perf =
      qualcomm::QualcommOptions::HtpPerformanceMode::kDefault;
  qualcomm::QualcommOptions::HtpPerfCtrlMode captured_qnn_ctrl =
      qualcomm::QualcommOptions::HtpPerfCtrlMode::kAuto;
  google_tensor::GoogleTensorOptions::PerformanceMode captured_gt_perf =
      google_tensor::GoogleTensorOptions::PerformanceMode::kBalanced;
#endif  // !defined(LITERT_DISABLE_NPU)

  ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
      .model_names = {"npu-options-test-model"},
      .get_session_factory =
          [&](absl::string_view /*model_name*/,
              const OmniEngine::Settings& settings,
              const MessageLite* /*session_cfg*/,
              const MessageLite* /*metadata*/, Environment& env,
              Options& options,
              std::shared_ptr<lm::ModelResources> /*lm_resources*/)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        captured_dispatch_dir.clear();
        captured_compiler_plugin_dir.clear();
        captured_settings_dispatch_dir = settings.litert_dispatch_lib_dir;
        captured_accelerators = 0;
        if (auto env_opts = env.GetOptions(); env_opts.HasValue()) {
          if (auto opt = env_opts->GetOption(
                  EnvironmentOptions::Tag::kDispatchLibraryDir);
              opt.HasValue() && std::holds_alternative<const char*>(*opt)) {
            captured_dispatch_dir = std::get<const char*>(*opt);
          }
          if (auto opt = env_opts->GetOption(
                  EnvironmentOptions::Tag::kCompilerPluginLibraryDir);
              opt.HasValue() && std::holds_alternative<const char*>(*opt)) {
            captured_compiler_plugin_dir = std::get<const char*>(*opt);
          }
        }
        if (auto accel = options.GetHardwareAccelerators(); accel.HasValue()) {
          captured_accelerators = *accel;
        }
#if !defined(LITERT_DISABLE_NPU)
        if (auto qnn_opts = options.GetOptions<qualcomm::QualcommOptions>();
            qnn_opts.HasValue()) {
          captured_qnn_perf = qnn_opts->GetHtpPerformanceMode();
          captured_qnn_ctrl = qnn_opts->GetHtpPerfCtrlMode();
        }
        if (auto gt_opts =
                options.GetOptions<google_tensor::GoogleTensorOptions>();
            gt_opts.HasValue()) {
          captured_gt_perf = gt_opts->GetPerformanceMode();
        }
#endif  // !defined(LITERT_DISABLE_NPU)
        return std::make_unique<FakeSessionFactory>();
      },
      .session_config_type_id = "Speech2Text",
  }));
  absl::Cleanup cleanup = [&] {
    registry.UnregisterModel("npu-options-test-model");
  };

  // 1. When litert_dispatch_lib_dir is empty, library_dir defaults to the
  // parent directory of the resolved model_path.
  OmniEngine::Settings default_npu_settings{
      .backend = OmniEngine::Settings::Backend::kNpu,
      .cache_dir = ":nocache",
      .model_path = "/data/local/tmp/npu_options_test_model.litertlm",
  };
  ASSERT_OK_AND_ASSIGN(auto factory1,
                       registry.CreateSessionFactory("npu-options-test-model",
                                                     default_npu_settings));
  EXPECT_THAT(factory1, NotNull());
  EXPECT_EQ(captured_dispatch_dir, "/data/local/tmp");
  EXPECT_EQ(captured_compiler_plugin_dir, "/data/local/tmp");
  EXPECT_EQ(captured_settings_dispatch_dir, "/data/local/tmp");
  EXPECT_EQ(captured_accelerators,
            (HwAccelerators::kNpu | HwAccelerators::kCpu).value);
#if !defined(LITERT_DISABLE_NPU)
  EXPECT_EQ(captured_qnn_perf,
            qualcomm::QualcommOptions::HtpPerformanceMode::kBurst);
  EXPECT_EQ(captured_qnn_ctrl,
            qualcomm::QualcommOptions::HtpPerfCtrlMode::kManual);
  EXPECT_EQ(captured_gt_perf,
            google_tensor::GoogleTensorOptions::PerformanceMode::kBurst);
#endif  // !defined(LITERT_DISABLE_NPU)

  // 2. When litert_dispatch_lib_dir is explicitly set, it overrides the model
  // parent directory.
  OmniEngine::Settings explicit_npu_settings = default_npu_settings;
  explicit_npu_settings.litert_dispatch_lib_dir = "/custom/dispatch/libs";
  ASSERT_OK_AND_ASSIGN(auto factory2,
                       registry.CreateSessionFactory("npu-options-test-model",
                                                     explicit_npu_settings));
  EXPECT_THAT(factory2, NotNull());
  EXPECT_EQ(captured_dispatch_dir, "/custom/dispatch/libs");
  EXPECT_EQ(captured_compiler_plugin_dir, "/custom/dispatch/libs");
  EXPECT_EQ(captured_settings_dispatch_dir, "/custom/dispatch/libs");
}

TEST(OmniRegistryTest, MergesEmbeddedCustomModelAnyAcrossAllOmniMetadataTypes) {
  auto& registry = OmniRegistry::Get();

  lm::proto::Any2AnySessionConfig embedded_payload;
  embedded_payload.set_max_new_tokens(321);
  embedded_payload.set_system_prompt("embedded-custom-config");
  lm::proto::Any2AnySessionConfig override_payload;
  override_payload.set_max_new_tokens(999);

  // 1. Any2AnyMetadata: preserve embedded custom_model when caller omits
  // any2any_model_type, and overwrite it when caller supplies custom_model.
  {
    lm::proto::Any2AnyMetadata captured;
    ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
        .model_names = {"custom-any-a2a-model"},
        .get_session_factory =
            [&](absl::string_view, const OmniEngine::Settings&,
                const MessageLite*, const MessageLite* absl_nullable metadata,
                ::litert::Environment&, ::litert::Options&,
                std::shared_ptr<lm::ModelResources>)
            -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
          captured.Clear();
          if (metadata != nullptr) {
            captured.CheckTypeAndMergeFrom(*metadata);
          }
          return std::make_unique<FakeSessionFactory>();
        },
        .session_config_type_id = "Any2Any",
    }));
    absl::Cleanup c = [&] { registry.UnregisterModel("custom-any-a2a-model"); };

    const std::string path =
        absl::StrCat(::testing::TempDir(), "/custom_any_a2a.litertlm");
    lm::proto::Any2AnyMetadata embedded;
    embedded.set_input_sample_rate_hz(16000);
    ASSERT_TRUE(
        embedded.mutable_any2any_model_type()->mutable_custom_model()->PackFrom(
            embedded_payload));
    WriteTestLitertLmWithAny2AnyMetadata(path, embedded);
    const OmniEngine::Settings settings{.cache_dir = ":nocache",
                                        .model_path = path};

    lm::proto::Any2AnyMetadata scalar_override;
    scalar_override.set_system_prompt("caller-prompt");
    ASSERT_OK(registry.CreateSessionFactory("custom-any-a2a-model", settings,
                                            /*session_config=*/nullptr,
                                            &scalar_override));
    EXPECT_EQ(captured.input_sample_rate_hz(), 16000);
    EXPECT_EQ(captured.system_prompt(), "caller-prompt");
    ASSERT_TRUE(captured.any2any_model_type().has_custom_model());
    EXPECT_TRUE(captured.any2any_model_type()
                    .custom_model()
                    .Is<lm::proto::Any2AnySessionConfig>());
    lm::proto::Any2AnySessionConfig unpacked;
    ASSERT_TRUE(
        captured.any2any_model_type().custom_model().UnpackTo(&unpacked));
    EXPECT_EQ(unpacked.max_new_tokens(), 321);
    EXPECT_EQ(unpacked.system_prompt(), "embedded-custom-config");

    lm::proto::Any2AnyMetadata custom_override;
    ASSERT_TRUE(custom_override.mutable_any2any_model_type()
                    ->mutable_custom_model()
                    ->PackFrom(override_payload));
    ASSERT_OK(registry.CreateSessionFactory("custom-any-a2a-model", settings,
                                            /*session_config=*/nullptr,
                                            &custom_override));
    ASSERT_TRUE(captured.any2any_model_type().has_custom_model());
    lm::proto::Any2AnySessionConfig unpacked_override;
    ASSERT_TRUE(captured.any2any_model_type().custom_model().UnpackTo(
        &unpacked_override));
    EXPECT_EQ(unpacked_override.max_new_tokens(), 999);
    EXPECT_FALSE(unpacked_override.has_system_prompt());
  }

  // 2. Speech2TextMetadata: preserve and replace custom_model.
  {
    lm::proto::Speech2TextMetadata captured;
    ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
        .model_names = {"custom-any-asr-model"},
        .get_session_factory =
            [&](absl::string_view, const OmniEngine::Settings&,
                const MessageLite*, const MessageLite* absl_nullable metadata,
                ::litert::Environment&, ::litert::Options&,
                std::shared_ptr<lm::ModelResources>)
            -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
          captured.Clear();
          if (metadata != nullptr) {
            captured.CheckTypeAndMergeFrom(*metadata);
          }
          return std::make_unique<FakeSessionFactory>();
        },
        .session_config_type_id = "Speech2Text",
    }));
    absl::Cleanup c = [&] { registry.UnregisterModel("custom-any-asr-model"); };

    const std::string path =
        absl::StrCat(::testing::TempDir(), "/custom_any_asr.litertlm");
    lm::proto::Speech2TextMetadata embedded;
    embedded.set_sample_rate_hz(16000);
    ASSERT_TRUE(
        embedded.mutable_asr_model_type()->mutable_custom_model()->PackFrom(
            embedded_payload));
    WriteTestLitertLmWithSpeech2TextMetadata(path, embedded);
    const OmniEngine::Settings settings{.cache_dir = ":nocache",
                                        .model_path = path};

    lm::proto::Speech2TextMetadata scalar_override;
    scalar_override.set_input_milliseconds(5000);
    ASSERT_OK(registry.CreateSessionFactory("custom-any-asr-model", settings,
                                            /*session_config=*/nullptr,
                                            &scalar_override));
    ASSERT_TRUE(captured.asr_model_type().has_custom_model());
    lm::proto::Any2AnySessionConfig unpacked;
    ASSERT_TRUE(captured.asr_model_type().custom_model().UnpackTo(&unpacked));
    EXPECT_EQ(unpacked.max_new_tokens(), 321);

    lm::proto::Speech2TextMetadata custom_override;
    ASSERT_TRUE(custom_override.mutable_asr_model_type()
                    ->mutable_custom_model()
                    ->PackFrom(override_payload));
    ASSERT_OK(registry.CreateSessionFactory("custom-any-asr-model", settings,
                                            /*session_config=*/nullptr,
                                            &custom_override));
    lm::proto::Any2AnySessionConfig unpacked_override;
    ASSERT_TRUE(
        captured.asr_model_type().custom_model().UnpackTo(&unpacked_override));
    EXPECT_EQ(unpacked_override.max_new_tokens(), 999);
    EXPECT_FALSE(unpacked_override.has_system_prompt());
  }

  // 3. Text2SpeechMetadata: preserve and replace custom_model.
  {
    lm::proto::Text2SpeechMetadata captured;
    ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
        .model_names = {"custom-any-tts-model"},
        .get_session_factory =
            [&](absl::string_view, const OmniEngine::Settings&,
                const MessageLite*, const MessageLite* absl_nullable metadata,
                ::litert::Environment&, ::litert::Options&,
                std::shared_ptr<lm::ModelResources>)
            -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
          captured.Clear();
          if (metadata != nullptr) {
            captured.CheckTypeAndMergeFrom(*metadata);
          }
          return std::make_unique<FakeSessionFactory>();
        },
        .session_config_type_id = "Text2Speech",
    }));
    absl::Cleanup c = [&] { registry.UnregisterModel("custom-any-tts-model"); };

    const std::string path =
        absl::StrCat(::testing::TempDir(), "/custom_any_tts.litertlm");
    lm::proto::Text2SpeechMetadata embedded;
    embedded.set_output_sample_rate(24000);
    ASSERT_TRUE(
        embedded.mutable_tts_model_type()->mutable_custom_model()->PackFrom(
            embedded_payload));
    WriteTestLitertLmWithText2SpeechMetadata(path, embedded);
    const OmniEngine::Settings settings{.cache_dir = ":nocache",
                                        .model_path = path};

    ASSERT_OK(registry.CreateSessionFactory("custom-any-tts-model", settings));
    ASSERT_TRUE(captured.tts_model_type().has_custom_model());
    lm::proto::Any2AnySessionConfig unpacked;
    ASSERT_TRUE(captured.tts_model_type().custom_model().UnpackTo(&unpacked));
    EXPECT_EQ(unpacked.max_new_tokens(), 321);

    lm::proto::Text2SpeechMetadata custom_override;
    ASSERT_TRUE(custom_override.mutable_tts_model_type()
                    ->mutable_custom_model()
                    ->PackFrom(override_payload));
    ASSERT_OK(registry.CreateSessionFactory("custom-any-tts-model", settings,
                                            /*session_config=*/nullptr,
                                            &custom_override));
    lm::proto::Any2AnySessionConfig unpacked_override;
    ASSERT_TRUE(
        captured.tts_model_type().custom_model().UnpackTo(&unpacked_override));
    EXPECT_EQ(unpacked_override.max_new_tokens(), 999);
    EXPECT_FALSE(unpacked_override.has_system_prompt());
  }

  // 4. Text2ImageMetadata: preserve and replace custom_model.
  {
    lm::proto::Text2ImageMetadata captured;
    ASSERT_OK(registry.RegisterSessionFactory(RegistrySpec{
        .model_names = {"custom-any-t2i-model"},
        .get_session_factory =
            [&](absl::string_view, const OmniEngine::Settings&,
                const MessageLite*, const MessageLite* absl_nullable metadata,
                ::litert::Environment&, ::litert::Options&,
                std::shared_ptr<lm::ModelResources>)
            -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
          captured.Clear();
          if (metadata != nullptr) {
            captured.CheckTypeAndMergeFrom(*metadata);
          }
          return std::make_unique<FakeSessionFactory>();
        },
        .session_config_type_id = "Text2Image",
    }));
    absl::Cleanup c = [&] { registry.UnregisterModel("custom-any-t2i-model"); };

    const std::string path =
        absl::StrCat(::testing::TempDir(), "/custom_any_t2i.litertlm");
    lm::proto::Text2ImageMetadata embedded;
    ASSERT_TRUE(embedded.mutable_image_gen_model_type()
                    ->mutable_custom_model()
                    ->PackFrom(embedded_payload));
    WriteTestLitertLmWithText2ImageMetadata(path, embedded);
    const OmniEngine::Settings settings{.cache_dir = ":nocache",
                                        .model_path = path};

    ASSERT_OK(registry.CreateSessionFactory("custom-any-t2i-model", settings));
    ASSERT_TRUE(captured.image_gen_model_type().has_custom_model());
    lm::proto::Any2AnySessionConfig unpacked;
    ASSERT_TRUE(
        captured.image_gen_model_type().custom_model().UnpackTo(&unpacked));
    EXPECT_EQ(unpacked.max_new_tokens(), 321);

    lm::proto::Text2ImageMetadata custom_override;
    ASSERT_TRUE(custom_override.mutable_image_gen_model_type()
                    ->mutable_custom_model()
                    ->PackFrom(override_payload));
    ASSERT_OK(registry.CreateSessionFactory("custom-any-t2i-model", settings,
                                            /*session_config=*/nullptr,
                                            &custom_override));
    lm::proto::Any2AnySessionConfig unpacked_override;
    ASSERT_TRUE(captured.image_gen_model_type().custom_model().UnpackTo(
        &unpacked_override));
    EXPECT_EQ(unpacked_override.max_new_tokens(), 999);
    EXPECT_FALSE(unpacked_override.has_system_prompt());
  }
}

}  // namespace
}  // namespace litert::omni
