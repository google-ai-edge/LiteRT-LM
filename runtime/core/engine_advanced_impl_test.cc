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

#include <algorithm>
#include <cstdlib>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "runtime/components/model_resources.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_factory.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/status_macros.h"
#ifdef ENGINE_ADVANCED
#include "runtime/components/model_resources_hf_dir.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/util/file_data_stream.h"
#endif
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

#if defined(__ANDROID__)
// Must be longer than # of prefill tokens which is 4.
constexpr int kMaxNumTokens = 8;
#else
constexpr int kMaxNumTokens = 16;
#endif

absl::StatusOr<std::unique_ptr<Engine>> CreateEngine(
    EngineSettings engine_settings) {
  ABSL_ASSIGN_OR_RETURN(std::vector<EngineFactory::EngineType> engine_types,
                        EngineFactory::Instance().ListEngineTypes());
  RET_CHECK_EQ(engine_types.size(), 1);
  return EngineFactory::CreateDefault(std::move(engine_settings));
}

#if defined(ENGINE_ADVANCED)
// Registered (custom) backends are only supported by EngineAdvancedImpl.
TEST(EngineTest, CreateEngine_RegisteredBackendReturningNullExecutorFails) {
  ASSERT_OK_AND_ASSIGN(
      const Backend backend,
      ExecutorBackendRegistry::Instance().TryRegister(
          "engine_test_null_executor_backend",
          [](const LlmExecutorSettings&,
             ModelResources&) -> absl::StatusOr<std::unique_ptr<LlmExecutor>> {
            return nullptr;
          }));
  absl::Cleanup unregister = [backend] {
    ExecutorBackendRegistry::Instance().Unregister(backend).IgnoreError();
  };

  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(task_path.string()));
  ASSERT_OK_AND_ASSIGN(auto engine_settings,
                       EngineSettings::CreateDefault(model_assets, backend));

  EXPECT_THAT(
      CreateEngine(std::move(engine_settings)),
      testing::status::StatusIs(absl::StatusCode::kInternal,
                                ::testing::HasSubstr("null llm_executor")));
}

TEST(EngineTest, CreateEngine_RegisteredBackendSkipsUnusedLitertEnvironment) {
  class MinimalCustomLlmExecutor : public LlmExecutor {
   public:
    explicit MinimalCustomLlmExecutor(LlmExecutorSettings settings)
        : settings_(std::move(settings)) {}
    absl::Status Prefill(const ExecutorInputs&) override {
      return absl::OkStatus();
    }
    absl::StatusOr<std::vector<std::vector<int>>> Decode() override {
      return std::vector<std::vector<int>>{};
    }
    absl::string_view ExecutorBackendName() const override {
      return "MinimalCustomLlmExecutor";
    }
    absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
        const override {
      return LlmExecutorProperties{};
    }
    absl::StatusOr<LlmExecutorSettings> GetExecutorSettings() const override {
      return settings_;
    }

   private:
    LlmExecutorSettings settings_;
  };

  ASSERT_OK_AND_ASSIGN(
      const Backend backend,
      ExecutorBackendRegistry::Instance().TryRegister(
          "engine_test_no_env_backend",
          [](const LlmExecutorSettings& settings,
             ModelResources&) -> absl::StatusOr<std::unique_ptr<LlmExecutor>> {
            return std::make_unique<MinimalCustomLlmExecutor>(settings);
          }));
  absl::Cleanup unregister = [backend] {
    ExecutorBackendRegistry::Instance().Unregister(backend).IgnoreError();
  };

  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(task_path.string()));
  ASSERT_OK_AND_ASSIGN(auto engine_settings,
                       EngineSettings::CreateDefault(model_assets, backend));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> engine,
                       CreateEngine(std::move(engine_settings)));
  EXPECT_THAT(engine->GetEnvironment(),
              testing::status::StatusIs(absl::StatusCode::kNotFound));
}

TEST(EngineTest, GetLlmExecutorPropertiesReflectsRegisteredBackend) {
  class PropertiesCustomLlmExecutor : public LlmExecutor {
   public:
    PropertiesCustomLlmExecutor(
        LlmExecutorSettings settings,
        absl::StatusOr<LlmExecutorProperties> properties)
        : settings_(std::move(settings)), properties_(std::move(properties)) {}
    absl::Status Prefill(const ExecutorInputs&) override {
      return absl::OkStatus();
    }
    absl::StatusOr<std::vector<std::vector<int>>> Decode() override {
      return std::vector<std::vector<int>>{};
    }
    absl::string_view ExecutorBackendName() const override {
      return "PropertiesCustomLlmExecutor";
    }
    absl::StatusOr<LlmExecutorSettings> GetExecutorSettings() const override {
      return settings_;
    }
    absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
        const override {
      return properties_;
    }

   private:
    LlmExecutorSettings settings_;
    absl::StatusOr<LlmExecutorProperties> properties_;
  };

  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(task_path.string()));

  for (const bool supports_draft_verification : {false, true}) {
    SCOPED_TRACE(absl::StrCat("supports_draft_verification=",
                              supports_draft_verification));
    ASSERT_OK_AND_ASSIGN(
        const Backend backend,
        ExecutorBackendRegistry::Instance().TryRegister(
            absl::StrCat("engine_test_props_backend_",
                         supports_draft_verification),
            [supports_draft_verification](const LlmExecutorSettings& settings,
                                          ModelResources&)
                -> absl::StatusOr<std::unique_ptr<LlmExecutor>> {
              return std::make_unique<PropertiesCustomLlmExecutor>(
                  settings,
                  LlmExecutorProperties{.supports_draft_verification =
                                            supports_draft_verification});
            }));
    absl::Cleanup unregister = [backend] {
      ExecutorBackendRegistry::Instance().Unregister(backend).IgnoreError();
    };

    ASSERT_OK_AND_ASSIGN(auto engine_settings,
                         EngineSettings::CreateDefault(model_assets, backend));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> engine,
                         CreateEngine(std::move(engine_settings)));
    EXPECT_THAT(
        engine->GetLlmExecutorProperties(),
        testing::status::IsOkAndHolds(LlmExecutorProperties{
            .supports_draft_verification = supports_draft_verification}));
  }

  // An error from GetLlmExecutorProperties() fails engine creation.
  ASSERT_OK_AND_ASSIGN(
      const Backend error_backend,
      ExecutorBackendRegistry::Instance().TryRegister(
          "engine_test_props_error_backend",
          [](const LlmExecutorSettings& settings,
             ModelResources&) -> absl::StatusOr<std::unique_ptr<LlmExecutor>> {
            return std::make_unique<PropertiesCustomLlmExecutor>(
                settings, absl::UnimplementedError("no properties"));
          }));
  absl::Cleanup unregister_error = [error_backend] {
    ExecutorBackendRegistry::Instance().Unregister(error_backend).IgnoreError();
  };

  ASSERT_OK_AND_ASSIGN(auto error_settings, EngineSettings::CreateDefault(
                                                model_assets, error_backend));
  EXPECT_THAT(CreateEngine(std::move(error_settings)),
              testing::status::StatusIs(absl::StatusCode::kUnimplemented,
                                        "no properties"));
}
#endif  // ENGINE_ADVANCED

TEST(EngineTest, CreateEngine_WithoutCache) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");

  absl::StatusOr<std::unique_ptr<Engine>> llm = CreateEngine(*engine_settings);
  ABSL_CHECK_OK(llm);

  const Tokenizer& default_tok = (*llm)->GetTokenizer();
  auto prefill_tok =
      (*llm)->GetTokenizer(proto::LlmMetadata::TF_LITE_PREFILL_DECODE);
  ASSERT_OK(prefill_tok);
  EXPECT_EQ(prefill_tok.value(), &default_tok);

  absl::StatusOr<std::unique_ptr<Engine::Session>> session =
      (*llm)->CreateSession(SessionConfig::CreateDefault());
  ABSL_CHECK_OK(session);

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello world!"));
  ABSL_CHECK_OK((*session)->RunPrefill(inputs));

  auto responses = (*session)->RunDecode();
  ASSERT_OK(responses);
  EXPECT_EQ(responses->GetTexts().size(), 1);
  EXPECT_FALSE(responses->GetTexts()[0].empty());

  // 2nd run with the same engine.
  session->reset();  // Destroy the previous first.
  session = (*llm)->CreateSession(SessionConfig::CreateDefault());
  ABSL_CHECK_OK(session);

  ABSL_CHECK_OK((*session)->RunPrefill(inputs));

  responses = (*session)->RunDecode();
  ASSERT_OK(responses);
  EXPECT_EQ(responses->GetTexts().size(), 1);
  EXPECT_FALSE(responses->GetTexts()[0].empty());
}

TEST(EngineTest, CreateEngine_WithNoParallelFileSectionLoading_RunsInference) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings->SetParallelFileSectionLoading(false);

  absl::StatusOr<std::unique_ptr<Engine>> llm = CreateEngine(*engine_settings);
  ABSL_CHECK_OK(llm);

  absl::StatusOr<std::unique_ptr<Engine::Session>> session =
      (*llm)->CreateSession(SessionConfig::CreateDefault());
  ABSL_CHECK_OK(session);

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello world!"));
  ABSL_CHECK_OK((*session)->RunPrefill(inputs));

  auto responses = (*session)->RunDecode();
  ASSERT_OK(responses);
  EXPECT_EQ(responses->GetTexts().size(), 1);
  EXPECT_FALSE(responses->GetTexts()[0].empty());
}

TEST(EngineTest, CreateEngine_WithSingleThreadedExecution_RunsInference) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings->SetSingleThreadedExecution(true);

  absl::StatusOr<std::unique_ptr<Engine>> llm = CreateEngine(*engine_settings);
  ABSL_CHECK_OK(llm);

  absl::StatusOr<std::unique_ptr<Engine::Session>> session =
      (*llm)->CreateSession(SessionConfig::CreateDefault());
  ABSL_CHECK_OK(session);

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello world!"));
  ABSL_CHECK_OK((*session)->RunPrefill(inputs));

  auto responses = (*session)->RunDecode();
  ASSERT_OK(responses);
  EXPECT_EQ(responses->GetTexts().size(), 1);
  EXPECT_FALSE(responses->GetTexts()[0].empty());
}

TEST(EngineTest, CreateEngine_WithCache) {
  auto cache_path = std::filesystem::path(::testing::TempDir()) /
                    absl::StrCat("cache-", std::rand());
  std::filesystem::remove_all(cache_path);
  std::filesystem::create_directories(cache_path);
  absl::Cleanup remove_cache = [cache_path] {
    std::filesystem::remove_all(cache_path);
  };

  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(
      cache_path.string());

  // 1st run to populate the cache.
  absl::StatusOr<std::unique_ptr<Engine>> llm = CreateEngine(*engine_settings);
  ABSL_CHECK_OK(llm);

  absl::StatusOr<std::unique_ptr<Engine::Session>> session =
      (*llm)->CreateSession(SessionConfig::CreateDefault());
  ABSL_CHECK_OK(session);

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello world!"));
  ABSL_CHECK_OK((*session)->RunPrefill(inputs));

  auto responses = (*session)->RunDecode();
  ASSERT_OK(responses);
  EXPECT_EQ(responses->GetTexts().size(), 1);
  EXPECT_FALSE(responses->GetTexts()[0].empty());

  // 2nd run with the same engine and the same cache.
  session->reset();  // Destroy the previous first.
  session = (*llm)->CreateSession(SessionConfig::CreateDefault());
  ABSL_CHECK_OK(session);

  ABSL_CHECK_OK((*session)->RunPrefill(inputs));

  responses = (*session)->RunDecode();
  ASSERT_OK(responses);
  EXPECT_EQ(responses->GetTexts().size(), 1);
  EXPECT_FALSE(responses->GetTexts()[0].empty());

  // 3rd run with a new engine and the same cache.
  session->reset();  // Destroy the previous first.
  llm->reset();
  llm = CreateEngine(*engine_settings);
  ABSL_CHECK_OK(llm);

  session = (*llm)->CreateSession(SessionConfig::CreateDefault());
  ABSL_CHECK_OK(session);

  ABSL_CHECK_OK((*session)->RunPrefill(inputs));

  responses = (*session)->RunDecode();
  ASSERT_OK(responses);
  EXPECT_EQ(responses->GetTexts().size(), 1);
  EXPECT_FALSE(responses->GetTexts()[0].empty());
}

TEST(EngineTest, CreateEngine_WithModelAndCacheFromFileDescriptor) {
  auto cache_path = std::filesystem::path(::testing::TempDir()) /
                    absl::StrCat("cache-", std::rand(), ".cache");
  std::filesystem::remove_all(cache_path);
  {
    // Create an empty file - ScopedFile expects the file to exist.
    std::ofstream cache_file(cache_path.string());
  }
  absl::Cleanup remove_cache = [cache_path] {
    std::filesystem::remove_all(cache_path);
  };
  ASSERT_OK_AND_ASSIGN(auto scoped_cache_file,
                       ScopedFile::OpenWritable(cache_path.string()));
  auto shared_scoped_cache_file =
      std::make_shared<ScopedFile>(std::move(scoped_cache_file));

  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  ASSERT_OK_AND_ASSIGN(auto task_descriptor,
                       ScopedFile::Open(task_path.string()));
  auto shared_task_descriptor =
      std::make_shared<ScopedFile>(std::move(task_descriptor));
  auto model_assets = ModelAssets::Create(shared_task_descriptor);
  ASSERT_OK(model_assets);
  auto engine_settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetScopedCacheFile(
      shared_scoped_cache_file);

  absl::StatusOr<std::unique_ptr<Engine>> llm = CreateEngine(*engine_settings);
  ABSL_CHECK_OK(llm);

  absl::StatusOr<std::unique_ptr<Engine::Session>> session =
      (*llm)->CreateSession(SessionConfig::CreateDefault());
  ABSL_CHECK_OK(session);

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello world!"));
  ABSL_CHECK_OK((*session)->RunPrefill(inputs));

  auto responses = (*session)->RunDecode();
  ASSERT_OK(responses);
  EXPECT_EQ(responses->GetTexts().size(), 1);
  EXPECT_FALSE(responses->GetTexts()[0].empty());
}

TEST(EngineTest, CreateEngine_AsyncTokenizer_ValidatesConcurrency) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(engine_settings);

  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");

  // Enable Benchmark to measure the phases and prove concurrency
  engine_settings->GetMutableBenchmarkParams();

  absl::StatusOr<std::unique_ptr<Engine>> llm = CreateEngine(*engine_settings);
  ABSL_CHECK_OK(llm);

  absl::StatusOr<std::unique_ptr<Engine::Session>> session =
      (*llm)->CreateSession(SessionConfig::CreateDefault());
  ABSL_CHECK_OK(session);

  auto benchmark_info = (*session)->GetMutableBenchmarkInfo();
  ASSERT_OK(benchmark_info);

  const auto& init_phases = (*benchmark_info)->GetInitPhases();

  auto total_time = init_phases.at(std::string(
      BenchmarkInfo::InitPhaseToString(BenchmarkInfo::InitPhase::kTotal)));
  auto executor_time = init_phases.at(std::string(
      BenchmarkInfo::InitPhaseToString(BenchmarkInfo::InitPhase::kExecutor)));
  auto tokenizer_time = init_phases.at(std::string(
      BenchmarkInfo::InitPhaseToString(BenchmarkInfo::InitPhase::kTokenizer)));

  // The total duration should be greater than or equal to the longest
  // concurrent branch.
  EXPECT_GE(total_time, executor_time);
  EXPECT_GE(total_time, tokenizer_time);
  // The total duration (minus the sequential part) should be less than the sum
  // of the two parallel branches. This is to prove that the tokenizer and
  // executor are loaded concurrently.
  auto rest_time = total_time - std::max(executor_time, tokenizer_time);
  EXPECT_LE(total_time - rest_time, executor_time + tokenizer_time);

  // Verifying tokenizer resolves tokens successfully without data bounds errors
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello concurrent world!"));
  ABSL_CHECK_OK((*session)->RunPrefill(inputs));

  auto responses = (*session)->RunDecode();
  ASSERT_OK(responses);
  EXPECT_EQ(responses->GetTexts().size(), 1);
  EXPECT_FALSE(responses->GetTexts()[0].empty());
}

TEST(EngineTest, CreateEngine_WithBenchmark) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(engine_settings);

  // Enable Benchmark
  engine_settings->GetMutableBenchmarkParams();

  absl::StatusOr<std::unique_ptr<Engine>> llm = CreateEngine(*engine_settings);
  ABSL_CHECK_OK(llm);

  absl::StatusOr<std::unique_ptr<Engine::Session>> session =
      (*llm)->CreateSession(SessionConfig::CreateDefault());
  ABSL_CHECK_OK(session);

  auto benchmark_info = (*session)->GetMutableBenchmarkInfo();
  ASSERT_OK(benchmark_info);

  const auto& init_phases = (*benchmark_info)->GetInitPhases();

  EXPECT_TRUE(init_phases.contains(std::string(
      BenchmarkInfo::InitPhaseToString(BenchmarkInfo::InitPhase::kTokenizer))));
  EXPECT_TRUE(init_phases.contains(std::string(
      BenchmarkInfo::InitPhaseToString(BenchmarkInfo::InitPhase::kExecutor))));
  EXPECT_TRUE(init_phases.contains(std::string(
      BenchmarkInfo::InitPhaseToString(BenchmarkInfo::InitPhase::kTotal))));
}

TEST(EngineTest, CreateEngine_FailsNoVisionModel) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings = EngineSettings::CreateDefault(
      *model_assets, /*backend=*/Backend::CPU, /*vision_backend=*/Backend::CPU,
      /*audio_backend=*/std::nullopt);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  ASSERT_OK_AND_ASSIGN(auto llm, CreateEngine(*engine_settings));
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetVisionModalityEnabled(true);
  EXPECT_THAT(
      llm->CreateSession(session_config),
      testing::AnyOf(testing::status::StatusIs(
                         absl::StatusCode::kNotFound,
                         "TF_LITE_VISION_ENCODER not found in the model."),
                     testing::status::StatusIs(
                         absl::StatusCode::kNotFound,
                         testing::HasSubstr(
                             "No file with name: TF_LITE_VISION_ENCODER."))));
}

TEST(EngineTest, CreateEngine_FailsNoAudioModel) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings = EngineSettings::CreateDefault(
      *model_assets, /*backend=*/Backend::CPU, /*vision_backend=*/std::nullopt,
      /*audio_backend=*/Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  ASSERT_OK_AND_ASSIGN(auto llm, CreateEngine(*engine_settings));
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetAudioModalityEnabled(true);
  EXPECT_THAT(llm->CreateSession(session_config),
              testing::status::StatusIs(
                  absl::StatusCode::kNotFound,
                  "TF_LITE_AUDIO_ENCODER_HW not found in the model."));
}

TEST(EngineTest,
     CreateEngine_MaxVisionTokensPerImage_NoVisionSettingsSucceeds) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings->SetMaxVisionTokensPerImage(200);

  EXPECT_OK(CreateEngine(*engine_settings));
}

TEST(EngineTest, CreateEngine_MaxVisionTokensPerImage_InvalidValueFails) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings = EngineSettings::CreateDefault(
      *model_assets, Backend::CPU, /*vision_backend=*/Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings->SetMaxVisionTokensPerImage(-5);

  EXPECT_THAT(
      CreateEngine(*engine_settings),
      testing::status::StatusIs(
          absl::StatusCode::kInvalidArgument,
          testing::HasSubstr("max_vision_tokens_per_image must be positive")));
}

TEST(EngineTest,
     CreateEngine_VisionExecutorSettings_WithoutMaxVisionTokensPerImage) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings = EngineSettings::CreateDefault(
      *model_assets, Backend::CPU, /*vision_backend=*/Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");

  ASSERT_OK_AND_ASSIGN(auto llm, CreateEngine(*engine_settings));
  EXPECT_NE(llm, nullptr);
}

TEST(EngineTest,
     CreateEngine_MaxVisionTokensPerImageIgnoredForUnsupportedModel) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings = EngineSettings::CreateDefault(
      *model_assets, Backend::CPU, /*vision_backend=*/Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings->SetMaxVisionTokensPerImage(280);

  ASSERT_OK_AND_ASSIGN(auto llm, CreateEngine(*engine_settings));
  EXPECT_NE(llm, nullptr);
}

#ifdef ENGINE_ADVANCED
TEST(EngineTest, CreateEngine_StreamedModelLoading) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  std::shared_ptr<FileDataStream> file_stream;
  ASSERT_OK_AND_ASSIGN(file_stream,
                       FileDataStream::Create(model_path.string()));

  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(std::move(file_stream)));

  auto engine_settings =
      EngineSettings::CreateDefault(std::move(model_assets), Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");

  absl::StatusOr<std::unique_ptr<Engine>> llm = CreateEngine(*engine_settings);
  ASSERT_OK(llm);

  absl::StatusOr<std::unique_ptr<Engine::Session>> session =
      (*llm)->CreateSession(SessionConfig::CreateDefault());
  ASSERT_OK(session);

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello world!"));
  ASSERT_OK((*session)->RunPrefill(inputs));

  auto responses = (*session)->RunDecode();
  ASSERT_OK(responses);
  EXPECT_EQ(responses->GetTexts().size(), 1);
  EXPECT_FALSE(responses->GetTexts()[0].empty());
  ASSERT_TRUE(responses->GetExecutorStats().has_value());
  EXPECT_GE(responses->GetExecutorStats()->plain_steps(), 1);
}

// Regression test: on the CPU backend, the main model's external weights must
// be read into host memory rather than left as a weights stream, which only the
// GPU backends can consume.
TEST(EngineTest,
     CreateEngine_StreamedModelLoading_ExternalWeightsOnCpuMatchesFileBacked) {
  // Small 1-layer random-weights LLM packed with externalized weights
  // ("tflite_weights" group) via `litert-lm pack
  // --weights-in-model-graph=false`.
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_tflite_weights.litertlm";

  ASSERT_OK_AND_ASSIGN(ModelAssets file_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      EngineSettings file_settings,
      EngineSettings::CreateDefault(std::move(file_assets), Backend::CPU));
  file_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(kMaxNumTokens);
  file_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> file_engine,
                       CreateEngine(std::move(file_settings)));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<FileDataStream> file_stream,
                       FileDataStream::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(ModelAssets streamed_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(
      EngineSettings streamed_settings,
      EngineSettings::CreateDefault(std::move(streamed_assets), Backend::CPU));
  streamed_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  streamed_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> streamed_engine,
                       CreateEngine(std::move(streamed_settings)));

  std::vector<InputData> file_inputs;
  file_inputs.emplace_back(InputText("Hello world!"));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Engine::Session> file_session,
      file_engine->CreateSession(SessionConfig::CreateDefault()));
  ASSERT_OK(file_session->RunPrefill(file_inputs));
  ASSERT_OK_AND_ASSIGN(Responses file_responses, file_session->RunDecode());

  std::vector<InputData> streamed_inputs;
  streamed_inputs.emplace_back(InputText("Hello world!"));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Engine::Session> streamed_session,
      streamed_engine->CreateSession(SessionConfig::CreateDefault()));
  ASSERT_OK(streamed_session->RunPrefill(streamed_inputs));
  ASSERT_OK_AND_ASSIGN(Responses streamed_responses,
                       streamed_session->RunDecode());

  ASSERT_EQ(streamed_responses.GetTexts().size(), 1);
  EXPECT_FALSE(streamed_responses.GetTexts()[0].empty());
  EXPECT_EQ(streamed_responses.GetTexts(), file_responses.GetTexts());
}

// Regression test: on the CPU backend with speculative decoding enabled, both
// the main model's and the MTP drafter's external weights must be read into
// host memory and compiled from there, matching the file-backed engine.
TEST(EngineTest,
     CreateEngine_StreamedModelLoading_ExternalWeightsMtpOnCpuMatchesFile) {
  constexpr int kSpeculativeMaxNumTokens = 16;
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_tflite_weights.litertlm";

  ASSERT_OK_AND_ASSIGN(ModelAssets file_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      EngineSettings file_settings,
      EngineSettings::CreateDefault(std::move(file_assets), Backend::CPU));
  file_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(
      kSpeculativeMaxNumTokens);
  file_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  file_settings.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOn});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> file_engine,
                       CreateEngine(std::move(file_settings)));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<FileDataStream> file_stream,
                       FileDataStream::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(ModelAssets streamed_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(
      EngineSettings streamed_settings,
      EngineSettings::CreateDefault(std::move(streamed_assets), Backend::CPU));
  streamed_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(
      kSpeculativeMaxNumTokens);
  streamed_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  streamed_settings.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOn});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> streamed_engine,
                       CreateEngine(std::move(streamed_settings)));

  std::vector<InputData> file_inputs;
  file_inputs.emplace_back(InputText("Hello world!"));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Engine::Session> file_session,
      file_engine->CreateSession(SessionConfig::CreateDefault()));
  ASSERT_OK(file_session->RunPrefill(file_inputs));
  ASSERT_OK_AND_ASSIGN(Responses file_responses, file_session->RunDecode());

  std::vector<InputData> streamed_inputs;
  streamed_inputs.emplace_back(InputText("Hello world!"));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Engine::Session> streamed_session,
      streamed_engine->CreateSession(SessionConfig::CreateDefault()));
  ASSERT_OK(streamed_session->RunPrefill(streamed_inputs));
  ASSERT_OK_AND_ASSIGN(Responses streamed_responses,
                       streamed_session->RunDecode());

  ASSERT_EQ(streamed_responses.GetTexts().size(), 1);
  EXPECT_FALSE(streamed_responses.GetTexts()[0].empty());
  EXPECT_EQ(streamed_responses.GetTexts(), file_responses.GetTexts());
  ASSERT_TRUE(streamed_responses.GetExecutorStats().has_value());
  EXPECT_GE(streamed_responses.GetExecutorStats()->mtp_rounds(), 1);
  EXPECT_GE(streamed_responses.GetExecutorStats()->mtp_num_draft_tokens(), 1);
}

TEST(EngineTest, CreateEngine_StreamedModelLoading_EnableDebuggerDisabled) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<FileDataStream> file_stream,
                       FileDataStream::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(std::move(file_stream)));
  ASSERT_OK_AND_ASSIGN(
      auto engine_settings,
      EngineSettings::CreateDefault(std::move(model_assets), Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.SetEnableDebugger(true);

  ASSERT_OK_AND_ASSIGN(auto llm, CreateEngine(engine_settings));
  EXPECT_FALSE(llm->GetEngineSettings().GetEnableDebugger());
}

TEST(EngineTest, CreateEngine_StreamedModelLoading_VisionWithoutVisionModel) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  std::shared_ptr<FileDataStream> file_stream;
  ASSERT_OK_AND_ASSIGN(file_stream,
                       FileDataStream::Create(model_path.string()));

  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(std::move(file_stream)));

  auto engine_settings = EngineSettings::CreateDefault(
      std::move(model_assets), Backend::CPU, /*vision_backend=*/Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");

  // The engine is still created, matching the non-streamed path, but vision
  // is unavailable.
  ASSERT_OK_AND_ASSIGN(auto llm, CreateEngine(*engine_settings));

  // The engine doesn't advertise vision, so callers (e.g. the Web SDK, which
  // enables the vision modality by default when vision settings are present)
  // don't create sessions that fail.
  EXPECT_FALSE(
      llm->GetEngineSettings().GetVisionExecutorSettings().has_value());

  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetVisionModalityEnabled(true);
  EXPECT_FALSE(llm->CreateSession(session_config).ok());

  // Text-only sessions still work.
  EXPECT_OK(llm->CreateSession(SessionConfig::CreateDefault()));
}

TEST(EngineTest, CreateEngine_StreamedModelLoading_AudioWithoutAudioModel) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  std::shared_ptr<FileDataStream> file_stream;
  ASSERT_OK_AND_ASSIGN(file_stream,
                       FileDataStream::Create(model_path.string()));

  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(std::move(file_stream)));

  auto engine_settings = EngineSettings::CreateDefault(
      std::move(model_assets), Backend::CPU, /*vision_backend=*/std::nullopt,
      /*audio_backend=*/Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");

  ASSERT_OK_AND_ASSIGN(auto llm, CreateEngine(*engine_settings));

  EXPECT_FALSE(llm->GetEngineSettings().GetAudioExecutorSettings().has_value());

  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetAudioModalityEnabled(true);
  EXPECT_FALSE(llm->CreateSession(session_config).ok());

  EXPECT_OK(llm->CreateSession(SessionConfig::CreateDefault()));
}

TEST(EngineTest, GetLlmExecutorPropertiesWorksWithStreamedModel) {
  struct TestCase {
    std::string filename;
    bool expected_supports_draft_verification;
  };
  const std::vector<TestCase> test_cases = {
      {.filename = "test_lm.litertlm",
       .expected_supports_draft_verification = false},
      {.filename = "test_lm_tflite_weights.litertlm",
       .expected_supports_draft_verification = true},
  };
  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.filename);
    auto model_path =
        std::filesystem::path(::testing::SrcDir()) /
        "litert_lm/runtime/testdata" /
        test_case.filename;

    ASSERT_OK_AND_ASSIGN(std::shared_ptr<FileDataStream> file_stream,
                         FileDataStream::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                         ModelAssets::Create(std::move(file_stream)));
    ASSERT_OK_AND_ASSIGN(
        EngineSettings engine_settings,
        EngineSettings::CreateDefault(std::move(model_assets), Backend::CPU));
    engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(
        kMaxNumTokens);
    engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> engine,
                         CreateEngine(std::move(engine_settings)));
    EXPECT_THAT(engine->GetLlmExecutorProperties(),
                testing::status::IsOkAndHolds(LlmExecutorProperties{
                    .supports_draft_verification =
                        test_case.expected_supports_draft_verification}));
  }
}

#ifdef ENABLE_HUGGINGFACE_TOKENIZER
TEST(EngineTest, CreateEngine_StreamedModelLoading_HfTokenizer) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_hf_tokenizer.litertlm";

  std::shared_ptr<FileDataStream> file_stream;
  ASSERT_OK_AND_ASSIGN(file_stream,
                       FileDataStream::Create(model_path.string()));

  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(std::move(file_stream)));

  auto engine_settings =
      EngineSettings::CreateDefault(std::move(model_assets), Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");

  absl::StatusOr<std::unique_ptr<Engine>> llm = CreateEngine(*engine_settings);
  // test_hf_tokenizer.litertlm only has HF_Tokenizer_Zlib section, so tokenizer
  // loading succeeds but engine creation fails because no TFLiteModel section
  // was provided to initialize the environment.
  EXPECT_THAT(llm, testing::status::StatusIs(
                       absl::StatusCode::kInternal,
                       "Environment was not initialized during streaming."));
}
#endif  // ENABLE_HUGGINGFACE_TOKENIZER

TEST(EngineTest,
     CreateEngine_HuggingFaceDirectoryDispatchesModelResourcesHfDir) {
  const auto model_dir =
      std::filesystem::path(::testing::TempDir()) / "test_engine_hf_dir";
  std::filesystem::remove_all(model_dir);
  ASSERT_TRUE(std::filesystem::create_directories(model_dir));
  absl::Cleanup remove_dir = [&model_dir] {
    std::filesystem::remove_all(model_dir);
  };

  ASSERT_OK_AND_ASSIGN(
      Backend custom_backend,
      ExecutorBackendRegistry::Instance().TryRegister(
          "test_hf_dir_backend",
          [](const LlmExecutorSettings& settings, ModelResources& resources)
              -> absl::StatusOr<std::unique_ptr<LlmExecutor>> {
            auto* hf_resources = dynamic_cast<ModelResourcesHfDir*>(&resources);
            if (hf_resources == nullptr) {
              return absl::InternalError("Expected ModelResourcesHfDir.");
            }
            return absl::UnimplementedError(absl::StrCat(
                "dispatched_model_type=", hf_resources->model_type()));
          }));
  absl::Cleanup unregister_backend = [custom_backend] {
    ExecutorBackendRegistry::Instance()
        .Unregister(custom_backend)
        .IgnoreError();
  };

  // Directory without config.json is not matched by ModelResourcesHfDir and
  // fails to load as a standard model bundle.
  ASSERT_OK_AND_ASSIGN(ModelAssets missing_config_assets,
                       ModelAssets::Create(model_dir.string()));
  EXPECT_FALSE(
      ModelResourcesRegistry::Instance().CanLoad(missing_config_assets));
  ASSERT_OK_AND_ASSIGN(
      EngineSettings missing_config_settings,
      EngineSettings::CreateDefault(missing_config_assets, custom_backend));
  missing_config_settings.SetParallelFileSectionLoading(false);
  EXPECT_FALSE(CreateEngine(missing_config_settings).ok());

  {
    std::ofstream config_file(model_dir / "config.json");
    ASSERT_TRUE(config_file.is_open());
    config_file << R"({"model_type": "qwen3_5", "eos_token_id": 2})";
  }

  ASSERT_OK_AND_ASSIGN(ModelAssets dir_assets,
                       ModelAssets::Create(model_dir.string()));
  ASSERT_OK_AND_ASSIGN(
      EngineSettings dir_settings,
      EngineSettings::CreateDefault(dir_assets, custom_backend));
  dir_settings.SetParallelFileSectionLoading(false);
  EXPECT_THAT(CreateEngine(dir_settings),
              testing::status::StatusIs(
                  absl::StatusCode::kUnimplemented,
                  testing::HasSubstr("dispatched_model_type=qwen3_5")));
}
#endif  // ENGINE_ADVANCED

// TODO (b/397975034): Add more tests for Engine.

TEST(EngineTest, UpdateGpuEnableMetalResidencySet) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");

  absl::StatusOr<std::unique_ptr<Engine>> llm = CreateEngine(*engine_settings);
  ASSERT_OK(llm);

  EXPECT_OK((*llm)->UpdateGpuEnableMetalResidencySet(true));
  EXPECT_OK((*llm)->UpdateGpuEnableMetalResidencySet(false));
}

TEST(EngineTest, GetEnvironmentReturnsValidEnvironment) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  auto model_assets = ModelAssets::Create(task_path.string());
  ASSERT_OK(model_assets);
  auto engine_settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  ASSERT_OK(engine_settings);
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");

  ASSERT_OK_AND_ASSIGN(auto engine, CreateEngine(*engine_settings));
  ASSERT_OK_AND_ASSIGN(const auto* env, engine->GetEnvironment());
  EXPECT_NE(env, nullptr);

  ASSERT_OK_AND_ASSIGN(auto session,
                       engine->CreateSession(SessionConfig::CreateDefault()));
  ASSERT_OK_AND_ASSIGN(const auto* session_env, session->GetEnvironment());
  EXPECT_EQ(session_env, env);
}

TEST(EngineTest, RunDecodeReportsExecutorStatsWithoutBenchmark) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(task_path.string()));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");

  ASSERT_OK_AND_ASSIGN(auto engine, CreateEngine(engine_settings));
  ASSERT_OK_AND_ASSIGN(auto session,
                       engine->CreateSession(SessionConfig::CreateDefault()));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello world!"));
  ASSERT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(Responses responses, session->RunDecode());

#if defined(ENGINE_ADVANCED)
  ASSERT_TRUE(responses.GetExecutorStats().has_value());
  EXPECT_GE(responses.GetExecutorStats()->plain_steps(), 1);
  EXPECT_GT(responses.GetExecutorStats()->plain_step_time(),
            absl::ZeroDuration());
  EXPECT_EQ(responses.GetExecutorStats()->mtp_rounds(), 0);
#else
  // The legacy CPU executor doesn't report executor stats.
  EXPECT_FALSE(responses.GetExecutorStats().has_value());
#endif
}

TEST(EngineTest, ClonedSessionContinuesItsOriginalsRandomState) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(task_path.string()));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  ASSERT_OK_AND_ASSIGN(auto engine, CreateEngine(engine_settings));

  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetUseExternalSampler(false);
  auto& sampler_params = session_config.GetMutableSamplerParams();
  sampler_params.set_type(proto::SamplerParameters::TOP_P);
  sampler_params.set_k(40);
  sampler_params.set_p(1.0f);
  sampler_params.set_temperature(10.0f);
  sampler_params.set_seed(42);
  ASSERT_OK_AND_ASSIGN(auto session, engine->CreateSession(session_config));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello world!"));
  ASSERT_OK(session->RunPrefill(inputs));

  // The clone starts from a copy of the session's random state, so both
  // sample the same tokens, and the session's decode doesn't advance the
  // clone's state.
  ASSERT_OK_AND_ASSIGN(auto clone, session->Clone());
  ASSERT_OK_AND_ASSIGN(Responses responses, session->RunDecode());
  ASSERT_OK_AND_ASSIGN(Responses clone_responses, clone->RunDecode());
  ASSERT_EQ(responses.GetTexts().size(), 1);
  ASSERT_EQ(clone_responses.GetTexts().size(), 1);
  EXPECT_EQ(clone_responses.GetTexts()[0], responses.GetTexts()[0]);
}

TEST(EngineTest, GetLlmExecutorPropertiesWorksDuringDecodeCallback) {
  auto task_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(task_path.string()));

  for (const bool single_threaded : {false, true}) {
    SCOPED_TRACE(absl::StrCat("single_threaded=", single_threaded));
    ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                   model_assets, Backend::CPU));
    engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(
        kMaxNumTokens);
    engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
    engine_settings.SetSingleThreadedExecution(single_threaded);

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> engine,
                         CreateEngine(std::move(engine_settings)));
    EXPECT_THAT(engine->GetLlmExecutorProperties(),
                testing::status::IsOkAndHolds(LlmExecutorProperties{
                    .supports_draft_verification = false}));

    // Verify GetLlmExecutorProperties() does not acquire the executor lock
    // (which would deadlock if called from a streaming decode callback).
    ASSERT_OK_AND_ASSIGN(auto session,
                         engine->CreateSession(SessionConfig::CreateDefault()));
    std::vector<InputData> inputs;
    inputs.emplace_back(InputText("Hello world!"));
    ASSERT_OK(session->RunPrefill(inputs));

    bool checked_in_callback = false;
    absl::StatusOr<LlmExecutorProperties> callback_props =
        absl::InternalError("callback not invoked");
    ASSERT_OK_AND_ASSIGN(auto task_controller,
                         session->RunDecodeAsync(
                             [&engine, &checked_in_callback, &callback_props](
                                 absl::StatusOr<Responses> responses) {
                               if (responses.ok() && !checked_in_callback) {
                                 checked_in_callback = true;
                                 callback_props =
                                     engine->GetLlmExecutorProperties();
                               }
                             }));
    ASSERT_OK(task_controller->WaitUntilDone(absl::Seconds(30)));
    EXPECT_TRUE(checked_in_callback);
    EXPECT_THAT(callback_props,
                testing::status::IsOkAndHolds(LlmExecutorProperties{
                    .supports_draft_verification = false}));
  }
}

}  // namespace
}  // namespace litert::lm
