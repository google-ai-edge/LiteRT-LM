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

// The creator that is registered when the binary is loaded, on the fake model
// families and on the CPU test route (LITERT_NVIDIA_MTP_TEST_BACKEND=cpu):
// which executor it decides for, what it creates, and that engines created at
// the same time on different threads share nothing.

#include <atomic>
#include <cstddef>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT: The test creates executors on threads of its own.
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor_factory.h"
#include "runtime/executor/nvidia/host_test_util.h"
#include "runtime/executor/nvidia/parallel_mtp/testing/fake_model_test_utils.h"
#include "runtime/executor/nvidia/prefill_host.h"
#include "runtime/executor/nvidia/prefill_host_executor.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_backend_test_util.h"
#include "runtime/executor/nvidia/speculative_drafter_executor.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/util/nvidia_dispatch_library.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::SizeIs;

constexpr char kHostLine[] =
    "NVIDIA prefill host: running the stock executor with the prefill options "
    "of the environment.";

ExecutorBackendRegistry& Registry() {
  return ExecutorBackendRegistry::Instance();
}

// A request on NVIDIA's route that asks for speculative decoding.
SpeculativeBackendRequest NvidiaRequest() {
  return SpeculativeBackendRequest{.backend = Backend::NPU,
                                   .mode = SpeculativeDecodingMode::kOn,
                                   .has_nvidia_dispatch_library = true};
}

// The same on the CPU route of the tests.
SpeculativeBackendRequest TestRouteRequest() {
  return SpeculativeBackendRequest{.backend = Backend::CPU,
                                   .mode = SpeculativeDecodingMode::kOn,
                                   .test_on_cpu = true};
}

constexpr PrefillHostOptions kNoHostOptions = {};
constexpr PrefillHostOptions kFastEmbeddings = {.fast_embeddings = true};

// The decision, row by row.

TEST(ChooseSpeculativeBackendExecutorTest, ARunOffTheRouteIsTheStockRun) {
  const std::vector<SpeculativeDrafterKind> kinds = {
      CountingKindThatMatches(true)};
  std::vector<SpeculativeBackendRequest> off_the_route;
  // Another backend, with everything else asked for.
  for (const Backend backend : {Backend::GPU, Backend::CPU}) {
    SpeculativeBackendRequest request = NvidiaRequest();
    request.backend = backend;
    off_the_route.push_back(request);
  }
  // The NPU route of another vendor.
  SpeculativeBackendRequest other_vendor = NvidiaRequest();
  other_vendor.has_nvidia_dispatch_library = false;
  off_the_route.push_back(other_vendor);
  // The test route takes the CPU only.
  for (const Backend backend : {Backend::GPU, Backend::NPU}) {
    SpeculativeBackendRequest request = TestRouteRequest();
    request.backend = backend;
    off_the_route.push_back(request);
  }

  for (const SpeculativeBackendRequest& request : off_the_route) {
    SCOPED_TRACE(absl::StrCat("Backend ", static_cast<int>(request.backend),
                              request.test_on_cpu ? " on the test route" : ""));
    EXPECT_FALSE(OnSpeculativeBackendRoute(request));
    for (const PrefillHostOptions& options :
         {kNoHostOptions, kFastEmbeddings,
          PrefillHostOptions{.digest = true, .fast_prefill_mask = true}}) {
      CountingModelResources resources(/*has_drafter=*/true);
      EXPECT_EQ(
          ChooseSpeculativeBackendExecutor(request, options, resources, kinds),
          SpeculativeBackendChoice::kStockExecutor);
      // Such a run never looks at the model.
      EXPECT_EQ(resources.calls(), 0);
    }
  }
}

TEST(ChooseSpeculativeBackendExecutorTest, ADrafterOfAKindIsRunByItsExecutor) {
  int asked_first = 0;
  int asked_second = 0;
  const std::vector<SpeculativeDrafterKind> kinds = {
      CountingKindThatMatches(false, &asked_first),
      CountingKindThatMatches(true, &asked_second)};
  for (const SpeculativeBackendRequest& request :
       {NvidiaRequest(), TestRouteRequest()}) {
    EXPECT_TRUE(OnSpeculativeBackendRoute(request));
    // With or without prefill host options: the executor of the drafter
    // applies them itself.
    for (const PrefillHostOptions& options :
         {kNoHostOptions, kFastEmbeddings}) {
      CountingModelResources resources(/*has_drafter=*/true);
      EXPECT_EQ(
          ChooseSpeculativeBackendExecutor(request, options, resources, kinds),
          SpeculativeBackendChoice::kSpeculativeDrafterExecutor);
    }
  }
  EXPECT_EQ(asked_first, 4);
  EXPECT_EQ(asked_second, 4);

  // The adaptive mode asks for speculative decoding too.
  SpeculativeBackendRequest adaptive = NvidiaRequest();
  adaptive.mode = SpeculativeDecodingMode::kAdaptive;
  CountingModelResources resources(/*has_drafter=*/true);
  EXPECT_EQ(ChooseSpeculativeBackendExecutor(adaptive, kNoHostOptions,
                                             resources, kinds),
            SpeculativeBackendChoice::kSpeculativeDrafterExecutor);
}

TEST(ChooseSpeculativeBackendExecutorTest,
     ARunWithoutSuchADrafterGetsThePrefillHostIfItAsksForOne) {
  struct Case {
    std::string name;
    SpeculativeBackendRequest request;
    bool has_drafter;
    std::vector<SpeculativeDrafterKind> kinds;
  };
  SpeculativeBackendRequest off = NvidiaRequest();
  off.mode = SpeculativeDecodingMode::kOff;
  SpeculativeBackendRequest unset = NvidiaRequest();
  unset.mode.reset();
  SpeculativeBackendRequest test_route_off = TestRouteRequest();
  test_route_off.mode = SpeculativeDecodingMode::kOff;
  const std::vector<Case> cases = {
      {"speculative decoding is off",
       off,
       true,
       {CountingKindThatMatches(true)}},
      {"no mode is set", unset, true, {CountingKindThatMatches(true)}},
      {"off on the test route",
       test_route_off,
       true,
       {CountingKindThatMatches(true)}},
      {"no drafter model",
       NvidiaRequest(),
       false,
       {CountingKindThatMatches(true)}},
      {"a drafter of no kind",
       NvidiaRequest(),
       true,
       {CountingKindThatMatches(false)}},
      {"no kinds", NvidiaRequest(), true, {}},
      {"no drafter on the test route",
       TestRouteRequest(),
       false,
       {CountingKindThatMatches(true)}},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    // Each option alone asks for the prefill host executor.
    for (const PrefillHostOptions& options :
         {PrefillHostOptions{.digest = true}, kFastEmbeddings,
          PrefillHostOptions{.fast_prefill_mask = true}}) {
      ASSERT_TRUE(options.Any());
      CountingModelResources resources(test_case.has_drafter);
      EXPECT_EQ(ChooseSpeculativeBackendExecutor(test_case.request, options,
                                                 resources, test_case.kinds),
                SpeculativeBackendChoice::kPrefillHostExecutor);
    }
    // And without an option the run is the stock run.
    CountingModelResources resources(test_case.has_drafter);
    EXPECT_EQ(
        ChooseSpeculativeBackendExecutor(test_case.request, kNoHostOptions,
                                         resources, test_case.kinds),
        SpeculativeBackendChoice::kStockExecutor);
  }
}

TEST(ChooseSpeculativeBackendExecutorTest,
     LooksAtTheModelOnlyForARunThatAsksForSpeculativeDecoding) {
  int asked = 0;
  const std::vector<SpeculativeDrafterKind> kinds = {
      CountingKindThatMatches(true, &asked)};
  for (SpeculativeBackendRequest request :
       {NvidiaRequest(), TestRouteRequest()}) {
    for (const std::optional<SpeculativeDecodingMode> mode :
         {std::optional<SpeculativeDecodingMode>(SpeculativeDecodingMode::kOff),
          std::optional<SpeculativeDecodingMode>()}) {
      request.mode = mode;
      for (const PrefillHostOptions& options :
           {kNoHostOptions, kFastEmbeddings}) {
        CountingModelResources resources(/*has_drafter=*/true);
        ChooseSpeculativeBackendExecutor(request, options, resources, kinds);
        EXPECT_EQ(resources.calls(), 0);
      }
    }
  }
  EXPECT_EQ(asked, 0);

  // A run that asks for it is told by the model.
  CountingModelResources resources(/*has_drafter=*/true);
  ChooseSpeculativeBackendExecutor(NvidiaRequest(), kNoHostOptions, resources,
                                   kinds);
  EXPECT_GT(resources.calls(), 0);
  EXPECT_EQ(asked, 1);
}

// What a run asks for, from the settings of its executor.

class SpeculativeBackendRequestOfTest : public ::testing::Test {
 protected:
  // A new directory, with the file `file_name` if it is not empty.
  static std::string DirectoryWith(absl::string_view name,
                                   absl::string_view file_name) {
    const std::filesystem::path directory =
        std::filesystem::path(::testing::TempDir()) / std::string(name);
    std::filesystem::remove_all(directory);
    ABSL_CHECK(std::filesystem::create_directories(directory));
    if (!file_name.empty()) {
      std::ofstream(directory / std::string(file_name)) << "not a library";
    }
    return directory.string();
  }

  static LlmExecutorSettings Settings(Backend backend,
                                      const std::string& model_directory) {
    auto model_assets = ModelAssets::Create(
        (std::filesystem::path(model_directory) / "model.litertlm").string());
    ABSL_CHECK_OK(model_assets);
    auto settings = LlmExecutorSettings::CreateDefault(*model_assets, backend);
    ABSL_CHECK_OK(settings);
    return *settings;
  }
};

TEST_F(SpeculativeBackendRequestOfTest, TakesTheBackendAndTheEffectiveMode) {
  const std::string empty_directory = DirectoryWith("request_empty", "");
  for (const Backend backend : {Backend::CPU, Backend::GPU, Backend::NPU}) {
    LlmExecutorSettings settings = Settings(backend, empty_directory);
    SpeculativeBackendRequest request =
        SpeculativeBackendRequestOf(settings, /*test_on_cpu=*/false);
    EXPECT_EQ(request.backend, backend);
    EXPECT_EQ(request.mode, SpeculativeDecodingMode::kOff);
    EXPECT_FALSE(request.deprecated_enable);
    EXPECT_FALSE(request.has_nvidia_dispatch_library);
    EXPECT_FALSE(request.test_on_cpu);

    for (const SpeculativeDecodingMode mode :
         {SpeculativeDecodingMode::kOn, SpeculativeDecodingMode::kAdaptive,
          SpeculativeDecodingMode::kOff}) {
      settings.SetSpeculativeDecodingConfig(
          SpeculativeDecodingConfig{.mode = mode});
      request = SpeculativeBackendRequestOf(settings, /*test_on_cpu=*/true);
      EXPECT_EQ(request.mode, mode);
      EXPECT_TRUE(request.test_on_cpu);
    }
  }
}

TEST_F(SpeculativeBackendRequestOfTest,
       FindsNvidiasDispatchLibraryWhereLiteRtLoadsItFrom) {
  const std::string empty_directory = DirectoryWith("request_none", "");
  for (const absl::string_view library : kNvidiaDispatchLibraryFileNames) {
    SCOPED_TRACE(library);
    const std::string with_library = DirectoryWith("request_nvidia", library);

    // In the directory of the model, unless the settings name another one.
    LlmExecutorSettings settings = Settings(Backend::NPU, with_library);
    EXPECT_TRUE(SpeculativeBackendRequestOf(settings, false)
                    .has_nvidia_dispatch_library);
    settings.SetLitertDispatchLibDir(empty_directory);
    EXPECT_FALSE(SpeculativeBackendRequestOf(settings, false)
                     .has_nvidia_dispatch_library);

    settings = Settings(Backend::NPU, empty_directory);
    EXPECT_FALSE(SpeculativeBackendRequestOf(settings, false)
                     .has_nvidia_dispatch_library);
    settings.SetLitertDispatchLibDir(with_library);
    EXPECT_TRUE(SpeculativeBackendRequestOf(settings, false)
                    .has_nvidia_dispatch_library);

    // Only the NPU route loads a dispatch library.
    for (const Backend backend : {Backend::CPU, Backend::GPU}) {
      settings = Settings(backend, with_library);
      settings.SetLitertDispatchLibDir(with_library);
      EXPECT_FALSE(SpeculativeBackendRequestOf(settings, true)
                       .has_nvidia_dispatch_library);
    }
  }
  // The library of another vendor is not NVIDIA's.
  const std::string other_vendor =
      DirectoryWith("request_other", "libLiteRtDispatch_Qualcomm.so");
  EXPECT_FALSE(
      SpeculativeBackendRequestOf(Settings(Backend::NPU, other_vendor), false)
          .has_nvidia_dispatch_library);
}

// The executors that the creator creates, on the fake models.

// A fake model with the settings of its executor, and the tokens that plain
// greedy decoding gives after `prompt`.
struct FakeRun {
  std::string name;
  std::unique_ptr<ModelResources> resources;
  LlmExecutorSettings settings;
  std::vector<int> prompt;
  std::vector<int> expected;
};

LlmExecutorSettings ParallelSettings(SpeculativeDecodingMode mode) {
  auto model_assets =
      ModelAssets::Create(FakeParallelModelPath("fake_parallel_base.tflite"));
  ABSL_CHECK_OK(model_assets);
  auto settings =
      LlmExecutorSettings::CreateDefault(*model_assets, Backend::CPU);
  ABSL_CHECK_OK(settings);
  settings->SetCacheDir(":nocache");
  settings->SetMaxNumTokens(kFakeParallelFamilyL.global_context);
  CpuConfig cpu_config;
  cpu_config.number_of_threads = 1;
  settings->SetBackendConfig(cpu_config);
  settings->SetSpeculativeDecodingConfig(
      SpeculativeDecodingConfig{.mode = mode});
  return *settings;
}

// The model with a stateful MTP drafter, with speculative decoding `mode`.
FakeRun StatefulRun(SpeculativeDecodingMode mode) {
  auto resources = FakeStatefulModelResources::Create(
      FakeStatefulModelBundle{.drafter_file = "fake_drafter_exact.tflite"});
  ABSL_CHECK_OK(resources);
  const std::vector<int> prompt = {2, 5, 1, 7, 3};
  return FakeRun{
      .name = "stateful_mtp",
      .resources = std::move(*resources),
      .settings = FakeBaseSettings(
          mode, {"prefill_8", "decode", "verify", "verify_2", "verify_3"}),
      .prompt = prompt,
      .expected = FakeBaseTokensAfter(prompt, 20),
  };
}

// The model with a parallel MTP drafter, with speculative decoding `mode`.
FakeRun ParallelRun(SpeculativeDecodingMode mode) {
  auto resources =
      FakeParallelModelResources::Create(FakeParallelModelBundleForFamily(
          kFakeParallelFamilyL, "fake_parallel_drafter_markov.tflite"));
  ABSL_CHECK_OK(resources);
  const std::vector<int> prompt = {1, 4, 2, 6, 3, 5};
  const int num_tokens =
      kFakeParallelFamilyL.global_context - static_cast<int>(prompt.size()) - 2;
  const std::vector<int> full =
      FakeParallelContinuation(kFakeParallelFamilyL, prompt, num_tokens);
  return FakeRun{
      .name = "parallel_mtp",
      .resources = std::move(*resources),
      .settings = ParallelSettings(mode),
      .prompt = prompt,
      .expected = std::vector<int>(full.begin() + prompt.size(), full.end()),
  };
}

// The model without a drafter.
FakeRun PlainRun(SpeculativeDecodingMode mode = SpeculativeDecodingMode::kOff) {
  auto resources = FakeStatefulModelResources::Create();
  ABSL_CHECK_OK(resources);
  const std::vector<int> prompt = FakePrompt(11);
  return FakeRun{
      .name = "no drafter",
      .resources = std::move(*resources),
      .settings = FakeBaseSettings(mode),
      .prompt = prompt,
      .expected = FakeBaseTokensAfter(prompt, 16),
  };
}

// The tokens that `executor` decodes greedily after the prompt of `run`.
absl::StatusOr<std::vector<int>> Generate(LlmExecutor& executor,
                                          const FakeRun& run) {
  if (absl::Status status = StartGreedyContext(executor); !status.ok()) {
    return status;
  }
  if (absl::Status status = PrefillTokens(executor, run.prompt); !status.ok()) {
    return status;
  }
  return DecodeTokens(executor, static_cast<int>(run.expected.size()));
}

// The tokens of the stock executor without speculative decoding, created as
// a test creates it, and the step that it is at after them if `step` is not
// null.
absl::StatusOr<std::vector<int>> GenerateWithTheStockExecutor(
    const FakeRun& run, int* step = nullptr) {
  LITERT_ASSIGN_OR_RETURN(auto env, Environment::Create({}));
  LlmExecutorSettings settings = run.settings;
  settings.SetSpeculativeDecodingConfig(
      SpeculativeDecodingConfig{.mode = SpeculativeDecodingMode::kOff});
  auto executor =
      CreateLlmLiteRtCompiledModelExecutor(settings, env, *run.resources);
  if (!executor.ok()) {
    return executor.status();
  }
  auto tokens = Generate(**executor, run);
  if (tokens.ok() && step != nullptr) {
    auto current_step = (*executor)->GetCurrentStep();
    if (!current_step.ok()) {
      return current_step.status();
    }
    *step = *current_step;
  }
  return tokens;
}

class SpeculativeBackendCreatorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // The registration of the binary, for the test route of its environment.
    ASSERT_TRUE(TestsOnCpuFromEnvironment());
    ASSERT_TRUE(Registry().IsRegistered(Backend::NPU));
    ASSERT_TRUE(Registry().IsRegistered(Backend::CPU));
  }

  const std::vector<SpeculativeDrafterKind> builtin_ =
      BuiltinSpeculativeDrafterKinds();
};

TEST_F(SpeculativeBackendCreatorTest, TheStockRunIsTheStockExecutorUnchanged) {
  struct Case {
    std::string name;
    FakeRun run;
    bool test_on_cpu;
    PrefillHostOptions options;
  };
  std::vector<Case> cases;
  // Off the route: the CPU outside the tests, whatever is asked for.
  cases.push_back({"off the route", PlainRun(), false, kFastEmbeddings});
  cases.push_back({"off the route with a drafter",
                   StatefulRun(SpeculativeDecodingMode::kOff), false,
                   PrefillHostOptions{.digest = true}});
  // On the route, and nothing is asked for.
  cases.push_back({"nothing asked", PlainRun(), true, kNoHostOptions});
  cases.push_back({"a drafter and nothing asked",
                   StatefulRun(SpeculativeDecodingMode::kOff), true,
                   kNoHostOptions});
  for (Case& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    FakeRun& run = test_case.run;
    int stock_step = -1;
    ASSERT_OK_AND_ASSIGN(const std::vector<int> stock,
                         GenerateWithTheStockExecutor(run, &stock_step));
    ASSERT_EQ(stock, run.expected);

    // Nothing of this package is logged for such a run.
    LinesOfAllThreads log("NVIDIA");
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                         CreateSpeculativeBackendExecutor(
                             run.settings, *run.resources, builtin_,
                             test_case.test_on_cpu, test_case.options));
    // The executor that only forwards, with the stock executor's settings in
    // a LiteRT environment of its own.
    ASSERT_NE(dynamic_cast<PrefillHostExecutor*>(executor.get()), nullptr);
    EXPECT_NE(executor->GetEnvironment(), nullptr);
    ASSERT_OK_AND_ASSIGN(const LlmExecutorSettings settings,
                         executor->GetExecutorSettings());
    EXPECT_EQ(settings.GetBackend(), run.settings.GetBackend());
    EXPECT_EQ(settings.GetEffectiveSpeculativeDecodingMode(),
              run.settings.GetEffectiveSpeculativeDecodingMode());
    EXPECT_EQ(settings.GetMaxNumTokens(), run.settings.GetMaxNumTokens());

    ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens,
                         Generate(*executor, run));
    EXPECT_EQ(tokens, stock);
    ASSERT_OK_AND_ASSIGN(const int step, executor->GetCurrentStep());
    EXPECT_EQ(step, stock_step);
    EXPECT_THAT(log.lines(), IsEmpty());
  }
}

TEST_F(SpeculativeBackendCreatorTest,
       ARunThatAsksForAnOptionGetsThePrefillHost) {
  FakeRun run = PlainRun();
  LinesOfAllThreads log("NVIDIA prefill");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      CreateSpeculativeBackendExecutor(run.settings, *run.resources, builtin_,
                                       /*test_on_cpu=*/true,
                                       PrefillHostOptions{.digest = true}));
  ASSERT_NE(dynamic_cast<PrefillHostExecutor*>(executor.get()), nullptr);
  ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens, Generate(*executor, run));
  EXPECT_EQ(tokens, run.expected);
  // The line of the executor, and the digest of the turn that was asked for.
  ASSERT_THAT(log.lines(), SizeIs(2));
  EXPECT_EQ(log.lines()[0], kHostLine);
  EXPECT_THAT(log.lines()[1], testing::StartsWith("NVIDIA prefill digest"));
}

TEST_F(SpeculativeBackendCreatorTest, ADrafterOfABuiltinKindIsRun) {
  for (const bool parallel : {false, true}) {
    FakeRun run = parallel ? ParallelRun(SpeculativeDecodingMode::kOn)
                           : StatefulRun(SpeculativeDecodingMode::kOn);
    SCOPED_TRACE(run.name);
    LinesOfAllThreads log("NVIDIA speculative backend");
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        CreateSpeculativeBackendExecutor(run.settings, *run.resources, builtin_,
                                         /*test_on_cpu=*/true, kNoHostOptions));
    ASSERT_NE(dynamic_cast<SpeculativeDrafterExecutor*>(executor.get()),
              nullptr);
    EXPECT_THAT(log.lines(), ElementsAre(absl::StrCat(
                                 "NVIDIA speculative backend: running the ",
                                 run.name, " drafter.")));
    ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens,
                         Generate(*executor, run));
    EXPECT_EQ(tokens, run.expected);
    const std::optional<ExecutorStats> stats = executor->GetExecutorStats();
    ASSERT_TRUE(stats.has_value());
    EXPECT_GT(stats->mtp_num_accepted_tokens(), 0);
  }
}

TEST_F(SpeculativeBackendCreatorTest,
       TheRegisteredCreatorDecidesForEachEngine) {
  // The creator of the registry reads the environment: the fast embeddings
  // are on unless their variable is 0.
  {
    FakeRun run = PlainRun();
    LinesOfAllThreads log("NVIDIA prefill host");
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        Registry().Create(Backend::CPU, run.settings, *run.resources));
    ASSERT_NE(dynamic_cast<PrefillHostExecutor*>(executor.get()), nullptr);
    EXPECT_THAT(log.lines(), ElementsAre(kHostLine));
    ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens,
                         Generate(*executor, run));
    EXPECT_EQ(tokens, run.expected);
  }
  {
    const ScopedEnvironmentVariable off("LITERT_NVIDIA_FAST_EMBEDDINGS", "0");
    FakeRun run = PlainRun();
    LinesOfAllThreads log("NVIDIA");
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        Registry().Create(Backend::CPU, run.settings, *run.resources));
    ASSERT_NE(dynamic_cast<PrefillHostExecutor*>(executor.get()), nullptr);
    ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens,
                         Generate(*executor, run));
    EXPECT_EQ(tokens, run.expected);
    EXPECT_THAT(log.lines(), IsEmpty());
  }
  for (const bool parallel : {false, true}) {
    FakeRun run = parallel ? ParallelRun(SpeculativeDecodingMode::kOn)
                           : StatefulRun(SpeculativeDecodingMode::kOn);
    SCOPED_TRACE(run.name);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        Registry().Create(Backend::CPU, run.settings, *run.resources));
    ASSERT_NE(dynamic_cast<SpeculativeDrafterExecutor*>(executor.get()),
              nullptr);
    ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens,
                         Generate(*executor, run));
    EXPECT_EQ(tokens, run.expected);
  }
  // The same models with speculative decoding off are not for a drafter.
  for (const bool parallel : {false, true}) {
    FakeRun run = parallel ? ParallelRun(SpeculativeDecodingMode::kOff)
                           : StatefulRun(SpeculativeDecodingMode::kOff);
    SCOPED_TRACE(run.name);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        Registry().Create(Backend::CPU, run.settings, *run.resources));
    ASSERT_NE(dynamic_cast<PrefillHostExecutor*>(executor.get()), nullptr);
    ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens,
                         Generate(*executor, run));
    EXPECT_EQ(tokens, run.expected);
  }
}

TEST_F(SpeculativeBackendCreatorTest, AnErrorOfTheCreationIsTheErrorOfTheRun) {
  // A drafter kind that fails where it prepares the settings fails the run:
  // the creator does not fall back to another executor.
  FakeRun run = StatefulRun(SpeculativeDecodingMode::kOn);
  SpeculativeDrafterKind kind = CountingKindThatMatches(true);
  kind.prepare_base_settings = [](ModelResources&, LlmExecutorSettings&) {
    return absl::DataLossError("The kind cannot prepare the settings.");
  };
  EXPECT_THAT(
      CreateSpeculativeBackendExecutor(run.settings, *run.resources, {kind},
                                       /*test_on_cpu=*/true, kNoHostOptions),
      testing::status::StatusIs(absl::StatusCode::kDataLoss));
}

// Engines of different models, created at the same time.

// What one thread found.
struct ThreadResult {
  int runs = 0;
  std::vector<std::string> errors;
};

TEST_F(SpeculativeBackendCreatorTest,
       EnginesOfDifferentModelsCreatedAtTheSameTimeShareNothing) {
  constexpr int kIterations = 20;
  // A model for each thread: its own resources, as each engine has its own.
  std::vector<FakeRun> runs;
  runs.push_back(StatefulRun(SpeculativeDecodingMode::kOn));
  runs.push_back(ParallelRun(SpeculativeDecodingMode::kOn));
  runs.push_back(PlainRun());
  const std::vector<bool> speculates = {true, true, false};

  // The reference of each model: one thread, one executor at a time, and the
  // stock executor.
  for (FakeRun& run : runs) {
    SCOPED_TRACE(run.name);
    ASSERT_OK_AND_ASSIGN(const std::vector<int> stock,
                         GenerateWithTheStockExecutor(run));
    ASSERT_EQ(stock, run.expected);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        Registry().Create(Backend::CPU, run.settings, *run.resources));
    ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens,
                         Generate(*executor, run));
    ASSERT_EQ(tokens, run.expected);
  }

  LinesOfAllThreads log("NVIDIA");
  absl::Notification start;
  std::atomic<int> ready = 0;
  std::vector<ThreadResult> results(runs.size());
  std::vector<std::thread> threads;
  for (size_t i = 0; i < runs.size(); ++i) {
    threads.emplace_back([&, i] {
      const FakeRun& run = runs[i];
      ThreadResult& result = results[i];
      ++ready;
      start.WaitForNotification();
      for (int iteration = 0; iteration < kIterations; ++iteration) {
        // As the engine creates the executor of a registered backend.
        auto executor =
            Registry().Create(Backend::CPU, run.settings, *run.resources);
        if (!executor.ok()) {
          result.errors.push_back(std::string(executor.status().message()));
          continue;
        }
        const bool is_drafter_executor =
            dynamic_cast<SpeculativeDrafterExecutor*>(executor->get()) !=
            nullptr;
        const bool is_host_executor =
            dynamic_cast<PrefillHostExecutor*>(executor->get()) != nullptr;
        if (is_drafter_executor != speculates[i] ||
            is_host_executor == speculates[i]) {
          result.errors.push_back("The executor is of another type.");
        }
        auto tokens = Generate(**executor, run);
        if (!tokens.ok()) {
          result.errors.push_back(std::string(tokens.status().message()));
        } else if (*tokens != run.expected) {
          result.errors.push_back("The tokens are not those of the model.");
        }
        ++result.runs;
      }
    });
  }
  while (ready < static_cast<int>(runs.size())) {
    std::this_thread::yield();
  }
  start.Notify();
  for (std::thread& thread : threads) {
    thread.join();
  }

  for (size_t i = 0; i < runs.size(); ++i) {
    SCOPED_TRACE(runs[i].name);
    EXPECT_EQ(results[i].runs, kIterations);
    EXPECT_THAT(results[i].errors, IsEmpty());
  }
  // Each drafter was run by its own kind, each time, and the model without a
  // drafter by the prefill host executor.
  EXPECT_EQ(
      log.Count(
          "NVIDIA speculative backend: running the stateful_mtp drafter."),
      kIterations);
  EXPECT_EQ(
      log.Count(
          "NVIDIA speculative backend: running the parallel_mtp drafter."),
      kIterations);
  EXPECT_EQ(log.Count(kHostLine), kIterations);
}

}  // namespace
}  // namespace litert::lm::nvidia
