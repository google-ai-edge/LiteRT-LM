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

// Engines on the CPU test route (LITERT_NVIDIA_MTP_TEST_BACKEND=cpu) of a
// binary that links :speculative_backend_registration: the engine creates its
// executor with the creator that the binary registered when it was loaded,
// engines of two models created at the same time on two threads give what
// each model gives alone, and a run with everything off is the stock run.

#include <atomic>
#include <cstddef>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT: The test creates engines on threads of its own.
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "runtime/components/model_resources.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_factory.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/nvidia/host_test_util.h"
#include "runtime/executor/nvidia/prefill_host_executor.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_backend_test_util.h"
#include "runtime/executor/nvidia/speculative_backend_testing.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::IsEmpty;
using ::testing::Not;

constexpr char kTestdataDir[] =
    "litert_lm/runtime/testdata";

constexpr char kHostLine[] =
    "NVIDIA prefill host: running the stock executor with the prefill options "
    "of the environment.";

// A model file of the test data and the prompt of its runs.
struct ModelRun {
  std::string file_name;
  std::string prompt;
};

const ModelRun kRuns[] = {
    {"test_lm.litertlm", "Hello world!"},
    {"test_lm_multi_prefill.litertlm", "What is the tallest building?"},
};

ExecutorBackendRegistry& Registry() {
  return ExecutorBackendRegistry::Instance();
}

absl::StatusOr<EngineSettings> SettingsOf(const ModelRun& run) {
  const std::string path = (std::filesystem::path(::testing::SrcDir()) /
                            kTestdataDir / run.file_name)
                               .string();
  auto model_assets = ModelAssets::Create(path);
  if (!model_assets.ok()) {
    return model_assets.status();
  }
  auto engine_settings =
      EngineSettings::CreateDefault(*model_assets, Backend::CPU);
  if (!engine_settings.ok()) {
    return engine_settings.status();
  }
  engine_settings->GetMutableMainExecutorSettings().SetMaxNumTokens(32);
  engine_settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  return engine_settings;
}

// Creates an engine of the model of `run` as an application does, generates
// greedily after its prompt, and destroys the engine. Returns the text.
absl::StatusOr<std::string> GenerateWithANewEngine(const ModelRun& run) {
  auto engine_settings = SettingsOf(run);
  if (!engine_settings.ok()) {
    return engine_settings.status();
  }
  auto engine = EngineFactory::CreateDefault(*std::move(engine_settings));
  if (!engine.ok()) {
    return engine.status();
  }
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = GreedySamplerParams();
  auto session = (*engine)->CreateSession(session_config);
  if (!session.ok()) {
    return session.status();
  }
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText(run.prompt));
  if (absl::Status status = (*session)->RunPrefill(inputs); !status.ok()) {
    return status;
  }
  auto responses = (*session)->RunDecode();
  if (!responses.ok()) {
    return responses.status();
  }
  if (responses->GetTexts().size() != 1) {
    return absl::InternalError("Expected one text.");
  }
  return responses->GetTexts()[0];
}

class SpeculativeBackendCpuRouteTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_TRUE(Registry().IsRegistered(Backend::NPU));
    ASSERT_TRUE(Registry().IsRegistered(Backend::CPU));
  }

  void TearDown() override {
    // Leaves the registry as the binary had it when it was loaded.
    UnregisterSpeculativeBackendForTesting();
    ASSERT_TRUE(RegisterSpeculativeBackend());
  }

  // The texts of the models from engines that take the engine's own stock
  // path, created one after the other.
  static std::vector<std::string> StockTexts() {
    std::vector<std::string> texts;
    UnregisterSpeculativeBackendForTesting();
    EXPECT_FALSE(Registry().IsRegistered(Backend::CPU));
    LinesOfAllThreads log("NVIDIA");
    for (const ModelRun& run : kRuns) {
      auto text = GenerateWithANewEngine(run);
      EXPECT_OK(text);
      texts.push_back(text.ok() ? *text : std::string());
    }
    EXPECT_THAT(log.lines(), IsEmpty());
    EXPECT_TRUE(RegisterSpeculativeBackend());
    return texts;
  }
};

// Runs first, before anything here has called the registration.
TEST_F(SpeculativeBackendCpuRouteTest,
       TheBinaryRegistersTheCreatorForTheNpuRouteAndTheCpu) {
  EXPECT_TRUE(TestsOnCpuFromEnvironment());
  for (const Backend backend : {Backend::NPU, Backend::CPU}) {
    ASSERT_TRUE(Registry().IsRegistered(backend));
    const std::optional<BackendTraits> traits = Registry().GetTraits(backend);
    ASSERT_TRUE(traits.has_value());
    EXPECT_FALSE(traits->use_external_sampler);
    EXPECT_EQ(traits->default_sampler_backend, Backend::CPU);
    EXPECT_THAT(traits->accepted_common_options, IsEmpty());
  }
  EXPECT_FALSE(Registry().IsRegistered(Backend::GPU));
}

TEST_F(SpeculativeBackendCpuRouteTest,
       TwoEnginesOfTwoModelsOnTwoThreadsGiveWhatEachModelGivesAlone) {
  constexpr int kRounds = 8;
  const size_t num_runs = std::size(kRuns);
  const std::vector<std::string> stock = StockTexts();
  ASSERT_EQ(stock.size(), num_runs);
  for (const std::string& text : stock) {
    ASSERT_THAT(text, Not(IsEmpty()));
  }
  // The models are told apart by what they generate.
  ASSERT_NE(stock[0], stock[1]);

  // The engine creates the executor of each of them with the creator: the
  // stock executor behind the executor of the prefill host.
  for (const ModelRun& run : kRuns) {
    SCOPED_TRACE(run.file_name);
    ASSERT_OK_AND_ASSIGN(const EngineSettings engine_settings, SettingsOf(run));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ModelResources> resources,
        BuildLiteRtCompiledModelResources(
            engine_settings.GetMainExecutorSettings().GetModelAssets()));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        Registry().Create(Backend::CPU,
                          engine_settings.GetMainExecutorSettings(),
                          *resources));
    EXPECT_NE(dynamic_cast<PrefillHostExecutor*>(executor.get()), nullptr);
  }

  LinesOfAllThreads log("NVIDIA prefill host");
  std::vector<std::vector<std::string>> texts(num_runs);
  std::vector<std::vector<std::string>> errors(num_runs);
  for (int round = 0; round < kRounds; ++round) {
    absl::Notification start;
    std::atomic<int> ready = 0;
    std::vector<std::thread> threads;
    for (size_t i = 0; i < num_runs; ++i) {
      threads.emplace_back([&, i] {
        ++ready;
        start.WaitForNotification();
        auto text = GenerateWithANewEngine(kRuns[i]);
        if (text.ok()) {
          texts[i].push_back(*std::move(text));
        } else {
          errors[i].push_back(std::string(text.status().message()));
        }
      });
    }
    while (ready < static_cast<int>(num_runs)) {
      std::this_thread::yield();
    }
    start.Notify();
    for (std::thread& thread : threads) {
      thread.join();
    }
  }

  for (size_t i = 0; i < num_runs; ++i) {
    SCOPED_TRACE(kRuns[i].file_name);
    EXPECT_THAT(errors[i], IsEmpty());
    EXPECT_EQ(texts[i], std::vector<std::string>(kRounds, stock[i]));
  }
  // Every one of those engines got its executor from the creator.
  EXPECT_EQ(log.Count(kHostLine), kRounds * static_cast<int>(num_runs));
}

TEST_F(SpeculativeBackendCpuRouteTest, ARunWithEverythingOffIsTheStockRun) {
  const std::vector<std::string> stock = StockTexts();
  ASSERT_EQ(stock.size(), std::size(kRuns));

  const ScopedEnvironmentVariable fast_embeddings_off(
      "LITERT_NVIDIA_FAST_EMBEDDINGS", "0");
  ASSERT_TRUE(Registry().IsRegistered(Backend::CPU));
  for (size_t i = 0; i < std::size(kRuns); ++i) {
    SCOPED_TRACE(kRuns[i].file_name);
    LinesOfAllThreads log("NVIDIA");
    ASSERT_OK_AND_ASSIGN(const std::string text,
                         GenerateWithANewEngine(kRuns[i]));
    EXPECT_EQ(text, stock[i]);
    EXPECT_THAT(log.lines(), IsEmpty());
  }
}

}  // namespace
}  // namespace litert::lm::nvidia
