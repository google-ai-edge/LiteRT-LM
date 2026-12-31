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

#include <atomic>
#include <cstdint>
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
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/components/sampler.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/llm_litert_compiled_model_executor_factory.h"
#include "runtime/executor/nvidia/host_test_util.h"
#include "runtime/executor/nvidia/prefill_host.h"
#include "runtime/executor/nvidia/prefill_host_executor.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_backend_testing.h"
#include "runtime/executor/nvidia/speculative_drafter_executor.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::status::StatusIs;

constexpr char kDigestVariable[] = "LITERT_NVIDIA_PREFILL_DIGEST";

// Every line that the prefill host logs starts with this.
constexpr char kHostPrefix[] = "NVIDIA prefill";

ExecutorBackendRegistry& Registry() {
  return ExecutorBackendRegistry::Instance();
}

// The request of a run on the CPU test route without speculative decoding.
SpeculativeBackendRequest PlainTestRequest() {
  return SpeculativeBackendRequest{.backend = Backend::CPU,
                                   .mode = SpeculativeDecodingMode::kOff,
                                   .test_on_cpu = true};
}

class PrefillHostExecutorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_FALSE(Registry().IsRegistered(Backend::NPU));
    ASSERT_FALSE(Registry().IsRegistered(Backend::CPU));
    ASSERT_OK_AND_ASSIGN(resources_, FakeStatefulModelResources::Create());
  }

  void TearDown() override {
    // Removes the registration that a test left.
    UpdateSpeculativeBackendRegistration(SpeculativeBackendRequest(),
                                         /*resources=*/nullptr, /*kinds=*/{});
    EXPECT_FALSE(Registry().IsRegistered(Backend::NPU));
    EXPECT_FALSE(Registry().IsRegistered(Backend::CPU));
  }

  // What the creator decides for a run of the command line tool on the CPU
  // test route of the fake base model, with the mode `mode` and the prefill
  // host options of the environment.
  SpeculativeBackendChoice ChoiceForTheTool(SpeculativeDecodingMode mode) {
    const std::vector<SpeculativeDrafterKind> kinds =
        BuiltinSpeculativeDrafterKinds();
    return ChooseSpeculativeBackendExecutor(
        SpeculativeBackendRequestOf(FakeBaseSettings(mode),
                                    /*test_on_cpu=*/true),
        PrefillHostOptions::FromEnvironment(), *resources_, kinds);
  }

  // The executor that the creator creates for such a run.
  absl::StatusOr<std::unique_ptr<LlmExecutor>> CreateForTheTool(
      SpeculativeDecodingMode mode) {
    const std::vector<SpeculativeDrafterKind> kinds =
        BuiltinSpeculativeDrafterKinds();
    return CreateSpeculativeBackendExecutor(
        FakeBaseSettings(mode), *resources_, kinds, /*test_on_cpu=*/true,
        PrefillHostOptions::FromEnvironment());
  }

  // The fast embeddings are on unless their variable is 0, and a run on the
  // route then gets the executor. With them off, these tests see what the
  // other options ask for.
  const ScopedEnvironmentVariable fast_embeddings_off_{
      "LITERT_NVIDIA_FAST_EMBEDDINGS", "0"};
  std::unique_ptr<FakeStatefulModelResources> resources_;
};

// When the executor runs a run.

TEST_F(PrefillHostExecutorTest, IsChosenUnlessTheFastEmbeddingsAreOff) {
  EXPECT_EQ(ChoiceForTheTool(SpeculativeDecodingMode::kOff),
            SpeculativeBackendChoice::kStockExecutor);
  for (const char* value : {static_cast<const char*>(nullptr), "", "1"}) {
    SCOPED_TRACE(value == nullptr ? std::string("unset")
                                  : absl::StrCat("'", value, "'"));
    const ScopedEnvironmentVariable variable("LITERT_NVIDIA_FAST_EMBEDDINGS",
                                             value);
    EXPECT_TRUE(PrefillHostOptions::FromEnvironment().fast_embeddings);
    ASSERT_EQ(ChoiceForTheTool(SpeculativeDecodingMode::kOff),
              SpeculativeBackendChoice::kPrefillHostExecutor);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                         CreateForTheTool(SpeculativeDecodingMode::kOff));
    EXPECT_NE(dynamic_cast<PrefillHostExecutor*>(executor.get()), nullptr);
  }
}

TEST_F(PrefillHostExecutorTest, IsNotChosenWithoutAVariable) {
  LoggedLines log(kHostPrefix);
  for (const char* value : {static_cast<const char*>(nullptr), "", "0"}) {
    SCOPED_TRACE(value == nullptr ? std::string("unset")
                                  : absl::StrCat("'", value, "'"));
    const ScopedEnvironmentVariable variable(kDigestVariable, value);
    EXPECT_EQ(ChoiceForTheTool(SpeculativeDecodingMode::kOff),
              SpeculativeBackendChoice::kStockExecutor);
    EXPECT_FALSE(UpdatePrefillHostBackendRegistration(PlainTestRequest()));
    EXPECT_FALSE(Registry().IsRegistered(Backend::CPU));
    // The stock executor of such a run logs nothing of the prefill host.
    ASSERT_OK(CreateForTheTool(SpeculativeDecodingMode::kOff));
  }
  EXPECT_THAT(log.lines(), IsEmpty());
}

TEST_F(PrefillHostExecutorTest, IsChosenForARunThatAsksForAnOption) {
  const ScopedEnvironmentVariable variable(kDigestVariable, "1");
  LoggedLines log(kHostPrefix);
  ASSERT_EQ(ChoiceForTheTool(SpeculativeDecodingMode::kOff),
            SpeculativeBackendChoice::kPrefillHostExecutor);
  EXPECT_THAT(log.lines(), IsEmpty());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                       CreateForTheTool(SpeculativeDecodingMode::kOff));
  EXPECT_NE(dynamic_cast<PrefillHostExecutor*>(executor.get()), nullptr);
  EXPECT_THAT(log.lines(),
              ElementsAre("NVIDIA prefill host: running the stock executor "
                          "with the prefill options of the environment."));

  // A later run without the variable is the stock run: nothing is kept.
  {
    const ScopedEnvironmentVariable unset(kDigestVariable, nullptr);
    EXPECT_EQ(ChoiceForTheTool(SpeculativeDecodingMode::kOff),
              SpeculativeBackendChoice::kStockExecutor);
  }
}

TEST_F(PrefillHostExecutorTest, IsChosenForAModelWithoutADrafterToRun) {
  // The fake base model has no drafter: a run that asks for speculative
  // decoding is left to the stock executor, and with an option to this one.
  const ScopedEnvironmentVariable variable(kDigestVariable, "1");
  ASSERT_EQ(ChoiceForTheTool(SpeculativeDecodingMode::kOn),
            SpeculativeBackendChoice::kPrefillHostExecutor);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      CreatePrefillHostExecutor(FakeBaseSettings(), *resources_));
  EXPECT_NE(dynamic_cast<PrefillHostExecutor*>(executor.get()), nullptr);

  // With the mode of the run, the stock executor fails to load the model, and
  // so does the creation of this executor, with the stock executor's error.
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  const absl::Status stock_status =
      CreateLlmLiteRtCompiledModelExecutor(
          FakeBaseSettings(SpeculativeDecodingMode::kOn), env, *resources_)
          .status();
  EXPECT_FALSE(stock_status.ok());
  EXPECT_EQ(CreateForTheTool(SpeculativeDecodingMode::kOn).status(),
            stock_status);
}

TEST_F(PrefillHostExecutorTest, LeavesARunWithADrafterToItsExecutor) {
  const ScopedEnvironmentVariable variable(kDigestVariable, "1");
  ASSERT_OK_AND_ASSIGN(
      auto with_drafter,
      FakeStatefulModelResources::Create(FakeStatefulModelBundle{
          .drafter_file = "fake_drafter_exact.tflite"}));
  SpeculativeBackendRequest request = PlainTestRequest();
  request.mode = SpeculativeDecodingMode::kOn;
  ASSERT_TRUE(UpdateSpeculativeBackendRegistration(
      request, with_drafter.get(), BuiltinSpeculativeDrafterKinds()));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      Registry().Create(Backend::CPU,
                        FakeBaseSettings(SpeculativeDecodingMode::kOn,
                                         {"prefill_8", "decode", "verify",
                                          "verify_2", "verify_3"}),
                        *with_drafter));
  EXPECT_NE(dynamic_cast<SpeculativeDrafterExecutor*>(executor.get()), nullptr);
}

TEST_F(PrefillHostExecutorTest, IsOnlyForNvidiasBackend) {
  const ScopedEnvironmentVariable variable(kDigestVariable, "1");
  // The CPU without the test route, the NPU without NVIDIA's dispatch
  // library, and another backend.
  EXPECT_FALSE(UpdatePrefillHostBackendRegistration(
      SpeculativeBackendRequest{.backend = Backend::CPU}));
  EXPECT_FALSE(UpdatePrefillHostBackendRegistration(
      SpeculativeBackendRequest{.backend = Backend::NPU}));
  EXPECT_FALSE(UpdatePrefillHostBackendRegistration(
      SpeculativeBackendRequest{.backend = Backend::GPU,
                                .has_nvidia_dispatch_library = true,
                                .test_on_cpu = true}));
  EXPECT_FALSE(Registry().IsRegistered(Backend::CPU));
  EXPECT_FALSE(Registry().IsRegistered(Backend::NPU));
  EXPECT_FALSE(Registry().IsRegistered(Backend::GPU));

  // The NPU with NVIDIA's dispatch library is NVIDIA's backend.
  EXPECT_TRUE(UpdatePrefillHostBackendRegistration(SpeculativeBackendRequest{
      .backend = Backend::NPU, .has_nvidia_dispatch_library = true}));
  EXPECT_TRUE(Registry().IsRegistered(Backend::NPU));
}

TEST_F(PrefillHostExecutorTest, LeavesTheExecutorOfSomeoneElseRegistered) {
  const ScopedEnvironmentVariable variable(kDigestVariable, "1");
  ASSERT_OK(Registry().TryRegister(
      Backend::CPU,
      [](const LlmExecutorSettings&,
         ModelResources&) -> absl::StatusOr<std::unique_ptr<LlmExecutor>> {
        return absl::UnimplementedError("The executor of someone else.");
      }));
  EXPECT_FALSE(UpdatePrefillHostBackendRegistration(PlainTestRequest()));
  EXPECT_THAT(Registry().Create(Backend::CPU, FakeBaseSettings(), *resources_),
              StatusIs(absl::StatusCode::kUnimplemented));
  ASSERT_OK(Registry().Unregister(Backend::CPU));
}

// What the executor does.

// What an executor decoded and reports after a prefill.
struct RunResult {
  std::vector<int> tokens;
  std::vector<int> tokens_after_clone;
  std::vector<int> tokens_after_restore;
  int current_step = 0;
  int processed_tokens = 0;
  std::vector<std::pair<std::string, MetricValue>> metrics;
  std::vector<std::string> latency_names;
  std::string backend_name;
};

// Prefills `prompt` and decodes, also from a clone of the context that is
// restored after some steps.
void RunPrompt(LlmExecutor& executor, const std::vector<int>& prompt,
               RunResult& run) {
  ASSERT_OK(StartGreedyContext(executor));
  ASSERT_OK(PrefillTokens(executor, prompt));
  ASSERT_OK_AND_ASSIGN(run.tokens, DecodeTokens(executor, 6));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> clone,
                       executor.CloneContext());
  ASSERT_OK_AND_ASSIGN(run.tokens_after_clone, DecodeTokens(executor, 5));
  ASSERT_OK(executor.RestoreContext(std::move(clone)));
  ASSERT_OK_AND_ASSIGN(run.tokens_after_restore, DecodeTokens(executor, 5));
  ASSERT_OK_AND_ASSIGN(run.current_step, executor.GetCurrentStep());
  ASSERT_OK_AND_ASSIGN(const ProcessedTokens* processed_tokens,
                       executor.GetProcessedTokens());
  run.processed_tokens = processed_tokens->TokenCount();
  const std::optional<ExecutorStats> stats = executor.GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  run.metrics = stats->metrics;
  for (const auto& [name, duration] : stats->latencies) {
    run.latency_names.push_back(name);
  }
  run.backend_name = std::string(executor.ExecutorBackendName());
}

TEST_F(PrefillHostExecutorTest, RunsLikeTheStockExecutor) {
  for (const int prompt_size : {5, 16, 17, 40}) {
    SCOPED_TRACE(absl::StrCat("A prompt of ", prompt_size, " tokens"));
    const std::vector<int> prompt = FakePrompt(prompt_size);

    RunResult stock_run;
    {
      LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
      ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> stock,
                           CreateLlmLiteRtCompiledModelExecutor(
                               FakeBaseSettings(), env, *resources_));
      RunPrompt(*stock, prompt, stock_run);
    }
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(stock_run.tokens, FakeBaseTokensAfter(prompt, 6));
    EXPECT_EQ(stock_run.tokens_after_restore, stock_run.tokens_after_clone);

    RunResult host_run;
    {
      const ScopedEnvironmentVariable variable(kDigestVariable, "1");
      ASSERT_TRUE(UpdatePrefillHostBackendRegistration(PlainTestRequest()));
      ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<LlmExecutor> host,
          Registry().Create(Backend::CPU, FakeBaseSettings(), *resources_));
      ASSERT_NE(dynamic_cast<PrefillHostExecutor*>(host.get()), nullptr);
      RunPrompt(*host, prompt, host_run);
    }
    ASSERT_FALSE(HasFatalFailure());

    EXPECT_EQ(host_run.tokens, stock_run.tokens);
    EXPECT_EQ(host_run.tokens_after_clone, stock_run.tokens_after_clone);
    EXPECT_EQ(host_run.tokens_after_restore, stock_run.tokens_after_restore);
    EXPECT_EQ(host_run.current_step, stock_run.current_step);
    EXPECT_EQ(host_run.processed_tokens, stock_run.processed_tokens);
    EXPECT_EQ(host_run.metrics, stock_run.metrics);
    EXPECT_EQ(host_run.latency_names, stock_run.latency_names);
    EXPECT_EQ(host_run.backend_name, stock_run.backend_name);
  }
}

TEST_F(PrefillHostExecutorTest, KeepsTheSettingsOfTheCaller) {
  const ScopedEnvironmentVariable variable(kDigestVariable, "1");
  LlmExecutorSettings settings = FakeBaseSettings();
  settings.SetMaxNumTokens(kFakeContextSize / 2);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> host,
                       CreatePrefillHostExecutor(settings, *resources_));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> stock,
      CreateLlmLiteRtCompiledModelExecutor(settings, env, *resources_));

  ASSERT_OK_AND_ASSIGN(const LlmExecutorSettings host_settings,
                       host->GetExecutorSettings());
  ASSERT_OK_AND_ASSIGN(const LlmExecutorSettings stock_settings,
                       stock->GetExecutorSettings());
  const auto text = [](const LlmExecutorSettings& settings) {
    std::ostringstream stream;
    stream << settings;
    return stream.str();
  };
  EXPECT_EQ(text(host_settings), text(stock_settings));
  EXPECT_EQ(host_settings.GetMaxNumTokens(), kFakeContextSize / 2);
  // The executor has an environment of its own.
  ASSERT_NE(host->GetEnvironment(), nullptr);
  EXPECT_NE(host->GetEnvironment(), stock->GetEnvironment());
}

// A sampler that samples nothing: the test only counts how many are created.
class IdleSampler : public Sampler {
 public:
  absl::Status SampleToIdAndScoreBuffer(const TensorBuffer&, TensorBuffer&,
                                        TensorBuffer*,
                                        absl::Span<const float>) override {
    return absl::UnimplementedError("The idle sampler does not sample.");
  }
  absl::Status UpdateConfig(const proto::SamplerParameters&, int) override {
    return absl::OkStatus();
  }
};

TEST_F(PrefillHostExecutorTest, CreatesTheSamplerWhenTheStatisticsAreReset) {
  // A benchmark resets the statistics before its first decode step, and
  // creates the sampler of a stock executor then, which it knows by its type:
  // this executor creates it at the reset.
  const ScopedEnvironmentVariable variable(kDigestVariable, "1");
  int num_samplers = 0;
  LlmExecutorSettings settings = FakeBaseSettings();
  settings.SetSamplerFactoryForTesting(
      [&num_samplers](ActivationDataType, const TensorBuffer&,
                      const auto&) -> std::unique_ptr<Sampler> {
        ++num_samplers;
        return std::make_unique<IdleSampler>();
      });
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> host,
                       CreatePrefillHostExecutor(settings, *resources_));
  ASSERT_OK(StartGreedyContext(*host));
  ASSERT_OK(PrefillTokens(*host, FakePrompt(5)));
  EXPECT_EQ(num_samplers, 0);

  host->ResetExecutorStats();
  EXPECT_EQ(num_samplers, 1);
  EXPECT_FALSE(host->GetExecutorStats().has_value());
}

TEST_F(PrefillHostExecutorTest,
       SetsNoGraphRunCallbackForTheFastEmbeddingsAlone) {
  // The fast embeddings are what every run on the route has. The stock
  // executor may bind a run more slowly while a graph run callback is set, so
  // the executor sets one only for an option that looks at the model runs.
  for (const bool digest : {false, true}) {
    SCOPED_TRACE(digest ? "With the digest" : "The fast embeddings alone");
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> stock,
                         CreateLlmLiteRtCompiledModelExecutor(
                             FakeBaseSettings(), env, *resources_));
    auto* base = dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(stock.get());
    ASSERT_NE(base, nullptr);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PrefillHost> prefill_host,
        PrefillHost::Create(
            PrefillHostOptions{.digest = digest, .fast_embeddings = true},
            *base, *resources_));
    EXPECT_EQ(prefill_host->SeesGraphRuns(), digest);
    ASSERT_FALSE(base->HasGraphRunCallbacks());
    {
      ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<PrefillHostExecutor> executor,
          PrefillHostExecutor::Create(/*owned_env=*/nullptr, std::move(stock),
                                      std::move(prefill_host)));
      EXPECT_EQ(base->HasGraphRunCallbacks(), digest);
      // `base` is alive until the executor is gone.
      ASSERT_OK(executor->Reset());
    }
  }
}

TEST_F(PrefillHostExecutorTest, NeedsAStockExecutorForAPrefillHost) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> stock,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources_));
  auto* base = dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(stock.get());
  ASSERT_NE(base, nullptr);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PrefillHost> prefill_host,
                       PrefillHost::Create(PrefillHostOptions{.digest = true},
                                           *base, *resources_));
  // An executor that is not a stock one, around the stock one.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PrefillHostExecutor> forwarding,
      PrefillHostExecutor::Create(/*owned_env=*/nullptr, std::move(stock),
                                  /*prefill_host=*/nullptr));
  EXPECT_THAT(
      PrefillHostExecutor::Create(/*owned_env=*/nullptr, std::move(forwarding),
                                  std::move(prefill_host)),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(
      PrefillHostExecutor::Create(/*owned_env=*/nullptr, /*inner=*/nullptr,
                                  /*prefill_host=*/nullptr),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

// An executor that records its calls and answers each with an error that
// names the call, or with a value that does.
class RecordingExecutor : public LlmExecutor {
 public:
  const std::vector<std::string>& calls() const { return calls_; }
  void ClearCalls() { calls_.clear(); }

  absl::Status Prefill(const ExecutorInputs&) override {
    return Called("Prefill");
  }
  absl::Status Prefill(const ExecutorInputs&,
                       const ExecutorPrefillParams& params) override {
    return Called(absl::StrCat("Prefill wait=", params.GetWaitForCompletion()));
  }
  absl::StatusOr<std::vector<std::vector<int>>> Decode() override {
    return Called("Decode");
  }
  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      const ExecutorDecodeParams& params) override {
    return Called(absl::StrCat("Decode max=",
                               params.GetMaxNumTokensToEmit().value_or(-1)));
  }
  absl::Status Decode(const ExecutorInputs&, ::litert::TensorBuffer&) override {
    return Called("Decode to logits");
  }
  absl::StatusOr<::litert::TensorBuffer> DecodeLogits(
      const ExecutorInputs&) override {
    return Called("DecodeLogits");
  }
  absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
      const override {
    return Called("GetLlmExecutorProperties");
  }
  absl::StatusOr<DraftVerificationResult> VerifyDraft(
      absl::Span<const int> draft_token_ids,
      const ExecutorDecodeParams&) override {
    return Called(absl::StrCat("VerifyDraft ", draft_token_ids.size()));
  }
  absl::string_view ExecutorBackendName() const override {
    Called("ExecutorBackendName").IgnoreError();
    return "recording";
  }
  absl::StatusOr<int> GetVocabSize() override { return Called("GetVocabSize"); }
  absl::StatusOr<int> GetCurrentStep() const override {
    return Called("GetCurrentStep");
  }
  absl::Status SetCurrentStep(int current_step) override {
    return Called(absl::StrCat("SetCurrentStep ", current_step));
  }
  absl::StatusOr<LlmExecutorSettings> GetExecutorSettings() const override {
    return Called("GetExecutorSettings");
  }
  absl::Status ValidateConfig(
      const LlmExecutorSettings& settings) const override {
    return Called(absl::StrCat("ValidateConfig ", settings.GetMaxNumTokens()));
  }
  absl::Status UpdateExecutorSettings(
      const LlmExecutorSettings& settings) override {
    return Called(
        absl::StrCat("UpdateExecutorSettings ", settings.GetMaxNumTokens()));
  }
  absl::StatusOr<RuntimeConfig> GetRuntimeConfig() const override {
    return Called("GetRuntimeConfig");
  }
  absl::Status UpdateRuntimeConfig(const RuntimeConfig& config) override {
    return Called(
        absl::StrCat("UpdateRuntimeConfig ", config.output_heads.value_or(-1)));
  }
  absl::StatusOr<RuntimeState> GetRuntimeState() const override {
    return Called("GetRuntimeState");
  }
  absl::Status UpdateRuntimeState(const RuntimeState& state) override {
    return Called(absl::StrCat("UpdateRuntimeState ", state.current_step));
  }
  absl::StatusOr<const ProcessedTokens*> GetProcessedTokens() const override {
    return Called("GetProcessedTokens");
  }
  ::litert::Environment* GetEnvironment() const override {
    Called("GetEnvironment").IgnoreError();
    return nullptr;
  }
  absl::Status SetRunOptions(RunOptionsFactory factory) override {
    return Called(absl::StrCat("SetRunOptions ", factory != nullptr));
  }
  absl::Status FillVisionEmbeddings(const ExecutorVisionData&,
                                    int image_index) override {
    return Called(absl::StrCat("FillVisionEmbeddings ", image_index));
  }
  absl::Status Reset() override { return Called("Reset"); }
  absl::StatusOr<std::unique_ptr<LlmContext>> CreateNewContext(
      std::optional<uint32_t> lora_id, RuntimeConfig) const override {
    return Called(absl::StrCat("CreateNewContext ", lora_id.value_or(0)));
  }
  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext() const override {
    return Called("CloneContext");
  }
  absl::Status RestoreContext(std::unique_ptr<LlmContext> context) override {
    return Called(absl::StrCat("RestoreContext ", context != nullptr));
  }
  absl::StatusOr<std::unique_ptr<ProcessedContext>> SaveContext()
      const override {
    return Called("SaveContext");
  }
  absl::Status RestoreContext(
      std::unique_ptr<ProcessedContext> context) override {
    return Called(
        absl::StrCat("RestoreContext processed ", context != nullptr));
  }
  absl::Status StartProfiling() override { return Called("StartProfiling"); }
  absl::Status StopProfiling() override { return Called("StopProfiling"); }
  absl::StatusOr<std::string> GetProfileSummary() override {
    return Called("GetProfileSummary");
  }
  std::optional<ExecutorStats> GetExecutorStats() const override {
    Called("GetExecutorStats").IgnoreError();
    return ExecutorStats{.module_name = "recorded"};
  }
  void ResetExecutorStats() override {
    Called("ResetExecutorStats").IgnoreError();
  }
  std::optional<ExecutorStats> GetCumulativeExecutorStats() const override {
    Called("GetCumulativeExecutorStats").IgnoreError();
    return ExecutorStats{.module_name = "recorded since creation"};
  }

 private:
  absl::Status Called(absl::string_view call) const {
    calls_.emplace_back(call);
    return absl::UnknownError(call);
  }

  mutable std::vector<std::string> calls_;
};

// Whether a status or a StatusOr is the error that names `call`.
MATCHER_P(Answers, call, absl::StrCat("is the answer of ", call)) {
  return testing::ExplainMatchResult(
      StatusIs(absl::StatusCode::kUnknown, std::string(call)), arg,
      result_listener);
}

TEST_F(PrefillHostExecutorTest, ForwardsEveryCall) {
  auto recording = std::make_unique<RecordingExecutor>();
  RecordingExecutor* inner = recording.get();
  ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<PrefillHostExecutor> executor,
      PrefillHostExecutor::Create(/*owned_env=*/nullptr, std::move(recording),
                                  /*prefill_host=*/nullptr));
  const ExecutorInputs inputs;
  ExecutorPrefillParams prefill_params;
  prefill_params.SetWaitForCompletion(true);
  ExecutorDecodeParams decode_params;
  decode_params.SetMaxNumTokensToEmit(3);
  ::litert::TensorBuffer buffer;
  LlmExecutorSettings settings = FakeBaseSettings();
  settings.SetMaxNumTokens(48);
  RuntimeConfig runtime_config;
  runtime_config.output_heads = 2;
  RuntimeState runtime_state;
  runtime_state.current_step = 9;
  const std::vector<int> draft = {1, 2, 3, 4};

  EXPECT_THAT(executor->Prefill(inputs), Answers("Prefill"));
  EXPECT_THAT(executor->Prefill(inputs, prefill_params),
              Answers("Prefill wait=1"));
  EXPECT_THAT(executor->Decode(), Answers("Decode"));
  EXPECT_THAT(executor->Decode(decode_params), Answers("Decode max=3"));
  EXPECT_THAT(executor->Decode(inputs, buffer), Answers("Decode to logits"));
  EXPECT_THAT(executor->DecodeLogits(inputs), Answers("DecodeLogits"));
  EXPECT_THAT(executor->GetLlmExecutorProperties(),
              Answers("GetLlmExecutorProperties"));
  EXPECT_THAT(executor->VerifyDraft(draft, decode_params),
              Answers("VerifyDraft 4"));
  EXPECT_EQ(executor->ExecutorBackendName(), "recording");
  EXPECT_THAT(executor->GetVocabSize(), Answers("GetVocabSize"));
  EXPECT_THAT(executor->GetCurrentStep(), Answers("GetCurrentStep"));
  EXPECT_THAT(executor->SetCurrentStep(7), Answers("SetCurrentStep 7"));
  EXPECT_THAT(executor->GetExecutorSettings(), Answers("GetExecutorSettings"));
  EXPECT_THAT(executor->ValidateConfig(settings), Answers("ValidateConfig 48"));
  EXPECT_THAT(executor->UpdateExecutorSettings(settings),
              Answers("UpdateExecutorSettings 48"));
  EXPECT_THAT(executor->GetRuntimeConfig(), Answers("GetRuntimeConfig"));
  EXPECT_THAT(executor->UpdateRuntimeConfig(runtime_config),
              Answers("UpdateRuntimeConfig 2"));
  EXPECT_THAT(executor->GetRuntimeState(), Answers("GetRuntimeState"));
  EXPECT_THAT(executor->UpdateRuntimeState(runtime_state),
              Answers("UpdateRuntimeState 9"));
  EXPECT_THAT(executor->GetProcessedTokens(), Answers("GetProcessedTokens"));
  EXPECT_EQ(executor->GetEnvironment(), nullptr);
  EXPECT_THAT(executor->SetRunOptions(RunOptionsFactory()),
              Answers("SetRunOptions 0"));
  EXPECT_THAT(executor->FillVisionEmbeddings(ExecutorVisionData(), 5),
              Answers("FillVisionEmbeddings 5"));
  EXPECT_THAT(executor->Reset(), Answers("Reset"));
  EXPECT_THAT(executor->CreateNewContext(11, runtime_config),
              Answers("CreateNewContext 11"));
  EXPECT_THAT(executor->CloneContext(), Answers("CloneContext"));
  EXPECT_THAT(executor->RestoreContext(std::unique_ptr<LlmContext>()),
              Answers("RestoreContext 0"));
  EXPECT_THAT(executor->SaveContext(), Answers("SaveContext"));
  EXPECT_THAT(executor->RestoreContext(std::unique_ptr<ProcessedContext>()),
              Answers("RestoreContext processed 0"));
  EXPECT_THAT(executor->StartProfiling(), Answers("StartProfiling"));
  EXPECT_THAT(executor->StopProfiling(), Answers("StopProfiling"));
  EXPECT_THAT(executor->GetProfileSummary(), Answers("GetProfileSummary"));
  EXPECT_EQ(executor->GetExecutorStats()->module_name, "recorded");
  executor->ResetExecutorStats();
  EXPECT_EQ(executor->GetCumulativeExecutorStats()->module_name,
            "recorded since creation");
  EXPECT_THAT(
      inner->calls(),
      ElementsAre(
          "Prefill", "Prefill wait=1", "Decode", "Decode max=3",
          "Decode to logits", "DecodeLogits", "GetLlmExecutorProperties",
          "VerifyDraft 4", "ExecutorBackendName", "GetVocabSize",
          "GetCurrentStep", "SetCurrentStep 7", "GetExecutorSettings",
          "ValidateConfig 48", "UpdateExecutorSettings 48", "GetRuntimeConfig",
          "UpdateRuntimeConfig 2", "GetRuntimeState", "UpdateRuntimeState 9",
          "GetProcessedTokens", "GetEnvironment", "SetRunOptions 0",
          "FillVisionEmbeddings 5", "Reset", "CreateNewContext 11",
          "CloneContext", "RestoreContext 0", "SaveContext",
          "RestoreContext processed 0", "StartProfiling", "StopProfiling",
          "GetProfileSummary", "GetExecutorStats", "ResetExecutorStats",
          "GetCumulativeExecutorStats"));
}

}  // namespace
}  // namespace litert::lm::nvidia
