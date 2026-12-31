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

// The registration that a binary gets from :speculative_backend_registration
// when it is loaded, with nothing in its environment: the creator is
// registered for the NPU route, configures engines as the stock route does,
// gives a run that is not this package's the stock executor, and never takes
// the place of another executor.

#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/components/model_resources.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor_factory.h"
#include "runtime/executor/nvidia/host_test_util.h"
#include "runtime/executor/nvidia/prefill_host.h"
#include "runtime/executor/nvidia/prefill_host_executor.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_backend_test_util.h"
#include "runtime/executor/nvidia/speculative_backend_testing.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/util/litert_util.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::status::StatusIs;

ExecutorBackendRegistry& Registry() {
  return ExecutorBackendRegistry::Instance();
}

// A creator of someone else, which fails with Aborted.
ExecutorBackendRegistry::CreatorFunc CreatorOfSomeoneElse() {
  return [](const LlmExecutorSettings&,
            ModelResources&) -> absl::StatusOr<std::unique_ptr<LlmExecutor>> {
    return absl::AbortedError("The executor of someone else.");
  };
}

// The settings of an executor of the fake base model on the NPU route. The
// directory of the model holds no dispatch library of NVIDIA.
LlmExecutorSettings NpuSettings(
    SpeculativeDecodingMode mode = SpeculativeDecodingMode::kOff) {
  auto model_assets = ModelAssets::Create(FakeModelPath("fake_base.tflite"));
  ABSL_CHECK_OK(model_assets);
  auto settings =
      LlmExecutorSettings::CreateDefault(*model_assets, Backend::NPU);
  ABSL_CHECK_OK(settings);
  settings->SetCacheDir(":nocache");
  settings->SetMaxNumTokens(kFakeContextSize);
  settings->SetSpeculativeDecodingConfig(
      SpeculativeDecodingConfig{.mode = mode});
  return *settings;
}

// What a run of an executor gave: the error of its creation, or of the run,
// or else its tokens and the step that it is at after them.
struct RunResult {
  absl::Status status;
  std::vector<int> tokens;
  int step = -1;

  friend bool operator==(const RunResult& a, const RunResult& b) {
    return a.status == b.status && a.tokens == b.tokens && a.step == b.step;
  }
  friend std::ostream& operator<<(std::ostream& os, const RunResult& result) {
    os << result.status << ", step " << result.step << ", tokens";
    for (const int token : result.tokens) {
      os << " " << token;
    }
    return os;
  }
};

RunResult RunOf(absl::StatusOr<std::unique_ptr<LlmExecutor>> executor) {
  RunResult result;
  if (!executor.ok()) {
    result.status = executor.status();
    return result;
  }
  result.status = StartGreedyContext(**executor);
  if (result.status.ok()) {
    result.status = PrefillTokens(**executor, FakePrompt(11));
  }
  if (result.status.ok()) {
    auto tokens = DecodeTokens(**executor, 16);
    result.status = tokens.status();
    if (tokens.ok()) {
      result.tokens = *std::move(tokens);
    }
  }
  if (result.status.ok()) {
    auto step = (*executor)->GetCurrentStep();
    result.status = step.status();
    if (step.ok()) {
      result.step = *step;
    }
  }
  return result;
}

// The run of the stock executor for `settings`, created as the engine creates
// it for a backend that no executor is registered for.
RunResult StockRunOf(const LlmExecutorSettings& settings,
                     ModelResources& resources) {
  RunResult result;
  auto engine_settings = EngineSettings::CreateDefault(
      settings.GetModelAssets(), settings.GetBackend());
  if (!engine_settings.ok()) {
    result.status = engine_settings.status();
    return result;
  }
  engine_settings->GetMutableMainExecutorSettings() = settings;
  auto environment = CreateEnvironment(*engine_settings, &resources);
  if (!environment.ok()) {
    result.status = environment.status();
    return result;
  }
  return RunOf(CreateLlmLiteRtCompiledModelExecutor(settings, environment->env,
                                                    resources));
}

class SpeculativeBackendRegistrationTest : public ::testing::Test {
 protected:
  void TearDown() override {
    // Leaves the registry as the binary had it when it was loaded.
    UnregisterSpeculativeBackendForTesting();
    ASSERT_TRUE(RegisterSpeculativeBackend());
  }
};

// Runs first, before anything here has called the registration.
TEST_F(SpeculativeBackendRegistrationTest,
       TheBinaryRegistersTheCreatorForTheNpuRouteWhenItIsLoaded) {
  ASSERT_EQ(std::getenv("LITERT_NVIDIA_SPECULATIVE_BACKEND"), nullptr);
  ASSERT_EQ(std::getenv("LITERT_NVIDIA_MTP_TEST_BACKEND"), nullptr);
  ASSERT_EQ(std::getenv("LITERT_NVIDIA_EXECUTOR_SLOTS"), nullptr);

  ASSERT_TRUE(Registry().IsRegistered(Backend::NPU));
  // With the traits of the stock route.
  const std::optional<BackendTraits> traits =
      Registry().GetTraits(Backend::NPU);
  ASSERT_TRUE(traits.has_value());
  EXPECT_FALSE(traits->use_external_sampler);
  EXPECT_EQ(traits->default_sampler_backend, Backend::CPU);
  EXPECT_THAT(traits->accepted_common_options, IsEmpty());
  // And for no other backend.
  EXPECT_FALSE(Registry().IsRegistered(Backend::CPU));
  EXPECT_FALSE(Registry().IsRegistered(Backend::GPU));
  EXPECT_FALSE(TestsOnCpuFromEnvironment());
}

TEST_F(SpeculativeBackendRegistrationTest, TheRegistrationChangesNoSettings) {
  ASSERT_TRUE(Registry().IsRegistered(Backend::NPU));
  const std::string with_registration =
      DefaultEngineAndSessionSettings(Backend::NPU);
  ASSERT_THAT(with_registration, Not(IsEmpty()));

  UnregisterSpeculativeBackendForTesting();
  ASSERT_FALSE(Registry().IsRegistered(Backend::NPU));
  EXPECT_EQ(DefaultEngineAndSessionSettings(Backend::NPU), with_registration);
}

TEST_F(SpeculativeBackendRegistrationTest,
       AnNpuRunOfAnotherVendorIsTheStockRun) {
  ASSERT_OK_AND_ASSIGN(auto resources, FakeStatefulModelResources::Create());
  for (const SpeculativeDecodingMode mode :
       {SpeculativeDecodingMode::kOff, SpeculativeDecodingMode::kOn}) {
    SCOPED_TRACE(mode == SpeculativeDecodingMode::kOn
                     ? "speculative decoding on"
                     : "speculative decoding off");
    const LlmExecutorSettings settings = NpuSettings(mode);
    ASSERT_FALSE(SpeculativeBackendRequestOf(settings, /*test_on_cpu=*/false)
                     .has_nvidia_dispatch_library);
    // What the engine gets without this package, on this machine.
    const RunResult stock = StockRunOf(settings, *resources);

    // As the engine creates the executor of a registered backend. Nothing of
    // this package is logged for the run.
    LinesOfAllThreads log("NVIDIA");
    absl::StatusOr<std::unique_ptr<LlmExecutor>> executor =
        Registry().Create(Backend::NPU, settings, *resources);
    if (executor.ok()) {
      // The stock executor behind the executor that only forwards.
      EXPECT_NE(dynamic_cast<PrefillHostExecutor*>(executor->get()), nullptr);
    }
    EXPECT_EQ(RunOf(std::move(executor)), stock);
    EXPECT_THAT(log.lines(), IsEmpty());
  }
}

TEST_F(SpeculativeBackendRegistrationTest,
       ARunThatIsNotThisPackagesNeverLooksAtTheModel) {
  const std::vector<SpeculativeDrafterKind> builtin =
      BuiltinSpeculativeDrafterKinds();
  const PrefillHostOptions fast_embeddings{.fast_embeddings = true};
  // Another backend, and the NPU route without NVIDIA's dispatch library,
  // with speculative decoding asked for.
  auto model_assets = ModelAssets::Create(FakeModelPath("fake_base.tflite"));
  ASSERT_OK(model_assets);
  for (const Backend backend : {Backend::CPU, Backend::GPU, Backend::NPU}) {
    SCOPED_TRACE(static_cast<int>(backend));
    ASSERT_OK_AND_ASSIGN(
        LlmExecutorSettings settings,
        LlmExecutorSettings::CreateDefault(*model_assets, backend));
    settings.SetSpeculativeDecodingConfig(
        SpeculativeDecodingConfig{.mode = SpeculativeDecodingMode::kOn});
    CountingModelResources resources(/*has_drafter=*/true);
    EXPECT_EQ(ChooseSpeculativeBackendExecutor(
                  SpeculativeBackendRequestOf(settings, /*test_on_cpu=*/false),
                  fast_embeddings, resources, builtin),
              SpeculativeBackendChoice::kStockExecutor);
    EXPECT_EQ(resources.calls(), 0);
  }
  // A run on NVIDIA's route that asks for nothing.
  for (const std::optional<SpeculativeDecodingMode> mode :
       {std::optional<SpeculativeDecodingMode>(SpeculativeDecodingMode::kOff),
        std::optional<SpeculativeDecodingMode>()}) {
    CountingModelResources resources(/*has_drafter=*/true);
    EXPECT_EQ(
        ChooseSpeculativeBackendExecutor(
            SpeculativeBackendRequest{.backend = Backend::NPU,
                                      .mode = mode,
                                      .has_nvidia_dispatch_library = true},
            PrefillHostOptions(), resources, builtin),
        SpeculativeBackendChoice::kStockExecutor);
    EXPECT_EQ(resources.calls(), 0);
  }
}

TEST_F(SpeculativeBackendRegistrationTest,
       NeverTakesThePlaceOfTheExecutorOfSomeoneElse) {
  UnregisterSpeculativeBackendForTesting();
  ASSERT_OK(Registry().TryRegister(Backend::NPU, CreatorOfSomeoneElse()));

  {
    LinesOfAllThreads log("NVIDIA");
    EXPECT_FALSE(RegisterSpeculativeBackend());
    EXPECT_THAT(log.lines(),
                ElementsAre("NVIDIA speculative backend: another executor is "
                            "registered for NPU; not registered."));
  }

  // The executor of someone else is still the one of the backend.
  ASSERT_OK_AND_ASSIGN(auto resources, FakeStatefulModelResources::Create());
  EXPECT_THAT(Registry().Create(Backend::NPU, NpuSettings(), *resources),
              StatusIs(absl::StatusCode::kAborted));
  const std::optional<BackendTraits> traits =
      Registry().GetTraits(Backend::NPU);
  ASSERT_TRUE(traits.has_value());
  EXPECT_TRUE(traits->use_external_sampler);
  ASSERT_OK(Registry().Unregister(Backend::NPU));
}

TEST_F(SpeculativeBackendRegistrationTest,
       RegistersNothingSilentlyAndOnlyForTheNpuRoute) {
  UnregisterSpeculativeBackendForTesting();
  ASSERT_FALSE(Registry().IsRegistered(Backend::NPU));
  LinesOfAllThreads log("");
  EXPECT_TRUE(RegisterSpeculativeBackend());
  EXPECT_THAT(log.lines(), IsEmpty());
  EXPECT_TRUE(Registry().IsRegistered(Backend::NPU));
  EXPECT_FALSE(Registry().IsRegistered(Backend::CPU));
  EXPECT_FALSE(Registry().IsRegistered(Backend::GPU));
}

TEST(ExecutorSlotsAskForContinuousBatchingTest,
     AreTheValuesThatTheExecutorOfContinuousBatchingRegistersFor) {
  // Unset, empty and zeros turn continuous batching off.
  EXPECT_FALSE(ExecutorSlotsAskForContinuousBatching(nullptr));
  EXPECT_FALSE(ExecutorSlotsAskForContinuousBatching(""));
  EXPECT_FALSE(ExecutorSlotsAskForContinuousBatching("0"));
  EXPECT_FALSE(ExecutorSlotsAskForContinuousBatching("00"));
  // A number of slots, in its range or not, and what is no number: the
  // executor of continuous batching reports those at the creation of an
  // engine.
  EXPECT_TRUE(ExecutorSlotsAskForContinuousBatching("1"));
  EXPECT_TRUE(ExecutorSlotsAskForContinuousBatching("8"));
  EXPECT_TRUE(ExecutorSlotsAskForContinuousBatching("9"));
  EXPECT_TRUE(ExecutorSlotsAskForContinuousBatching("abc"));
  EXPECT_TRUE(ExecutorSlotsAskForContinuousBatching(" 1"));
  EXPECT_TRUE(ExecutorSlotsAskForContinuousBatching("-1"));
  EXPECT_TRUE(ExecutorSlotsAskForContinuousBatching("010"));
  EXPECT_TRUE(ExecutorSlotsAskForContinuousBatching("0 "));
}

}  // namespace
}  // namespace litert::lm::nvidia
