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

// Tests the executor of a speculative drafter with a scripted drafter on the
// checksum fake LM (testdata/checksum_fake_lm.tflite), whose next token is a
// checksum of its context: whatever the drafter drafts, the executor must
// emit the tokens of plain decoding.

#include "runtime/executor/nvidia/speculative_drafter_executor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <functional>
#include <ios>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/mtp_gating_policy.h"
#include "runtime/executor/nvidia/positional_drafter.h"
#include "runtime/executor/nvidia/scripted_drafter.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/nvidia/stateful_mtp/stateful_mtp_drafter.h"
#include "runtime/executor/nvidia/stateful_mtp_e2e_test_utils.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/litert_util.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert  // NOLINT(misc-include-cleaner)

namespace litert::lm::nvidia {
namespace {

using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;
using ::testing::StartsWith;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

constexpr char kFakeLmModel[] =
    "litert_lm/runtime/testdata/checksum_fake_lm.tflite";

// Vocabulary and KV cache sizes of the fake LM.
constexpr int kVocabSize = 32;
constexpr int kContextSize = 64;

std::string FakeLmModelPath() {
  return (std::filesystem::path(::testing::SrcDir()) / kFakeLmModel).string();
}

// Returns the token that the fake LM predicts after `context`.
int FakeLmNextToken(absl::Span<const int> context) {
  const int sum = std::accumulate(context.begin(), context.end(), 0);
  return (sum + static_cast<int>(context.size()) - 1) % kVocabSize;
}

// Serves the fake LM as the prefill/decode model of a bundle.
class FakeLmModelResources : public ModelResources {
 public:
  static absl::StatusOr<std::unique_ptr<FakeLmModelResources>> Create() {
    LITERT_ASSIGN_OR_RETURN(auto model,
                            Model::CreateFromFile(FakeLmModelPath()));
    return absl::WrapUnique(new FakeLmModelResources(std::move(model)));
  }

  using ModelResources::HasTFLiteModel;
  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType model_type) override {
    return model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE;
  }

  using ModelResources::GetTFLiteModel;
  absl::StatusOr<const Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    if (model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE) {
      return &model_;
    }
    return absl::NotFoundError("The fake LM bundle has no such model.");
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("The fake LM has no tokenizer.");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("The fake LM has no LLM metadata.");
  }

  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    return absl::UnimplementedError("The fake LM has no executor metadata.");
  }

 private:
  explicit FakeLmModelResources(Model model) : model_(std::move(model)) {}

  Model model_;
};

// An executor that is not the stock compiled model executor.
class OtherExecutor : public LlmExecutor {
 public:
  absl::Status Prefill(const ExecutorInputs& inputs) override {
    return absl::OkStatus();
  }
  absl::StatusOr<std::vector<std::vector<int>>> Decode() override {
    return std::vector<std::vector<int>>();
  }
  absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
      const override {
    return LlmExecutorProperties{};
  }
  absl::string_view ExecutorBackendName() const override { return "other"; }
};

// Wraps `ScriptedDrafter` with the optional `PositionalDrafter` capability.
class PositionalScriptedDrafter : public SpeculativeDrafter,
                                  public PositionalDrafter {
 public:
  PositionalScriptedDrafter(std::unique_ptr<ScriptedDrafter> inner,
                            std::function<int(int)> max_drafts_at)
      : inner_(std::move(inner)), max_drafts_at_(std::move(max_drafts_at)) {}

  int MaxDraftTokensAt(int position) const override {
    return max_drafts_at_(position);
  }

  absl::Status OnPrefill(
      const absl::flat_hash_map<absl::string_view, TensorBuffer>&
          prefill_output_buffers,
      int start_step, absl::Span<const int> row_tokens,
      int next_token) override {
    return inner_->OnPrefill(prefill_output_buffers, start_step, row_tokens,
                             next_token);
  }

  absl::Status Prime(int position, int token_id,
                     const absl::flat_hash_map<absl::string_view, TensorBuffer>&
                         decode_output_buffers) override {
    return inner_->Prime(position, token_id, decode_output_buffers);
  }

  absl::StatusOr<std::vector<std::vector<int>>> Draft(
      int position, int token_id, StateInterface& state,
      RandomState* absl_nullable random_state,
      ConstrainedDecoder* absl_nullable constrained_decoder,
      absl::Span<const int> preceding_tokens) override {
    return inner_->Draft(position, token_id, state, random_state,
                         constrained_decoder, preceding_tokens);
  }

  void Reset() override { inner_->Reset(); }

  absl::Status UpdateVerifierSamplerConfig(
      const proto::SamplerParameters& sampler_params) override {
    return inner_->UpdateVerifierSamplerConfig(sampler_params);
  }

  absl::Status SetLenience(float lenience) override {
    return inner_->SetLenience(lenience);
  }
  float lenience() const override { return inner_->lenience(); }
  int num_draft_steps() const override { return inner_->num_draft_steps(); }
  int max_round_tokens() const override { return inner_->max_round_tokens(); }
  const SpeculativeRoundStats& last_round_stats() const override {
    return inner_->last_round_stats();
  }
  void SetRunOptionsFactory(
      const RunOptionsFactory* absl_nullable run_options_factory) override {
    inner_->SetRunOptionsFactory(run_options_factory);
  }

 private:
  std::unique_ptr<ScriptedDrafter> inner_;
  std::function<int(int)> max_drafts_at_;
};

class SpeculativeDrafterExecutorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(resources_, FakeLmModelResources::Create());
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    env_ = std::make_unique<Environment>(std::move(env));
    ASSERT_NO_FATAL_FAILURE(CreateExecutor(SpeculativeDecodingMode::kOn));
  }

  // The settings of a caller that asks for speculative decoding `mode`.
  LlmExecutorSettings CallerSettings(SpeculativeDecodingMode mode) {
    auto model_assets = ModelAssets::Create(FakeLmModelPath());
    ABSL_CHECK_OK(model_assets);
    auto settings =
        LlmExecutorSettings::CreateDefault(*model_assets, Backend::CPU);
    ABSL_CHECK_OK(settings);
    settings->SetCacheDir(":nocache");
    settings->SetMaxNumTokens(kContextSize);
    CpuConfig cpu_config;
    cpu_config.number_of_threads = 1;
    settings->SetBackendConfig(cpu_config);
    settings->SetSpeculativeDecodingConfig(
        SpeculativeDecodingConfig{.mode = mode});
    return *settings;
  }

  // The stock executor that a drafter executor wraps for `caller_settings`.
  std::unique_ptr<LlmExecutor> CreateStockExecutor(
      const LlmExecutorSettings& caller_settings) {
    auto executor = LlmLiteRtCompiledModelExecutorStatic::Create(
        SpeculativeDrafterExecutor::BaseExecutorSettings(caller_settings),
        *env_, *resources_);
    EXPECT_OK(executor);
    return executor.ok() ? std::move(*executor) : nullptr;
  }

  // (Re)creates `executor_` for a caller that asks for `mode`, with a greedy
  // session, and clears `context_` and `log_`.
  void CreateExecutor(SpeculativeDecodingMode mode) {
    CreateExecutor(CallerSettings(mode));
  }

  // As above, for a caller with `settings`.
  void CreateExecutor(const LlmExecutorSettings& settings) {
    CreateExecutor(settings,
                   ScriptedDrafterKind(
                       [this](int position, int token_id, int num_drafts) {
                         return Drafts(position, token_id, num_drafts);
                       },
                       &log_));
  }

  // As above, for a caller with `settings` and a custom drafter `kind`.
  void CreateExecutor(const LlmExecutorSettings& settings,
                      const SpeculativeDrafterKind& kind) {
    executor_.reset();
    context_.clear();
    log_ = ScriptedDrafter::Log();
    ASSERT_OK_AND_ASSIGN(
        executor_,
        SpeculativeDrafterExecutor::Create(
            /*owned_env=*/nullptr, CreateStockExecutor(settings),
            CreateHostTensorBufferCopier(), kind, *resources_, settings));
    RuntimeConfig runtime_config;
    runtime_config.sampler_params = GreedySamplerParams();
    ASSERT_OK_AND_ASSIGN(auto context, executor_->CreateNewContext(
                                           std::nullopt, runtime_config));
    ASSERT_OK(executor_->RestoreContext(std::move(context)));
    log_ = ScriptedDrafter::Log();
  }

  // (Re)creates `executor_` with a `PositionalDrafter` whose draft budget at
  // each position is `max_drafts_at(position)`.
  void CreatePositionalExecutor(const LlmExecutorSettings& settings,
                                std::function<int(int)> max_drafts_at) {
    SpeculativeDrafterKind kind{
        .name = "positional_scripted",
        .matches = [](ModelResources&) { return true; },
        .prepare_base_settings = nullptr,
        .create = [this, max_drafts_at = std::move(max_drafts_at)](
                      const SpeculativeDrafterHost& host)
            -> absl::StatusOr<std::unique_ptr<SpeculativeDrafter>> {
          auto inner = ScriptedDrafter::Create(
              host,
              [this, max_drafts_at](int position, int token_id,
                                    int num_drafts) {
                const int allowed =
                    std::max(0, std::min(num_drafts, max_drafts_at(position)));
                return Drafts(position, token_id, allowed);
              },
              &log_);
          if (!inner.ok()) return inner.status();
          return std::make_unique<PositionalScriptedDrafter>(std::move(*inner),
                                                             max_drafts_at);
        },
    };
    CreateExecutor(settings, kind);
  }

  // The script of the drafter: the fake LM's tokens after the pending token
  // `token_id` at `position`, with a wrong token at `wrong_draft_` if set (the
  // drafts after it continue from the wrong one).
  std::vector<int> Drafts(int position, int token_id, int num_drafts) {
    num_drafts_ = num_drafts;
    if (draft_zero_tokens_) {
      return {};
    }
    if (!scripted_tokens_.empty()) {
      // The tokens after the pending one, which is at `position`.
      return std::vector<int>(
          scripted_tokens_.begin() + position + 1,
          scripted_tokens_.begin() + position + 1 + num_drafts);
    }
    std::vector<int> context(context_.begin(), context_.begin() + position);
    context.push_back(token_id);
    std::vector<int> drafts;
    for (int i = 0; i < num_drafts; ++i) {
      int draft = FakeLmNextToken(context);
      if (wrong_draft_ == i) {
        draft = (draft + 1) % kVocabSize;
      }
      drafts.push_back(draft);
      context.push_back(draft);
    }
    return drafts;
  }

  // Prefills `tokens` and appends them to `context_`.
  absl::Status Prefill(absl::Span<const int> tokens) {
    LITERT_ASSIGN_OR_RETURN(
        auto tokens_buffer,
        CopyToTensorBuffer<int>(tokens, {1, static_cast<int>(tokens.size())}));
    ExecutorInputs inputs;
    inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
    ABSL_RETURN_IF_ERROR(executor_->Prefill(inputs));
    context_.insert(context_.end(), tokens.begin(), tokens.end());
    return absl::OkStatus();
  }

  // Runs a decode step that asks for `mode`, expecting its tokens to be the
  // fake LM's and the executor's step to count the context, and returns how
  // many tokens it emitted. -1 if the step failed.
  int Decode(SpeculativeDecodingMode mode) {
    ExecutorDecodeParams params;
    params.SetSpeculativeDecodingConfig(
        SpeculativeDecodingConfig{.mode = mode});
    auto tokens = executor_->Decode(params);
    EXPECT_OK(tokens);
    if (!tokens.ok() || tokens->size() != 1) {
      ADD_FAILURE() << "Expected the tokens of one candidate.";
      return -1;
    }
    for (int token : (*tokens)[0]) {
      EXPECT_EQ(token, FakeLmNextToken(context_))
          << "Context size: " << context_.size();
      context_.push_back(token);
    }
    EXPECT_THAT(
        executor_->GetCurrentStep(),
        ::testing::status::IsOkAndHolds(static_cast<int>(context_.size())));
    return static_cast<int>((*tokens)[0].size());
  }

  ExecutorStats Stats() {
    return executor_->GetExecutorStats().value_or(ExecutorStats());
  }

  std::unique_ptr<FakeLmModelResources> resources_;
  std::unique_ptr<Environment> env_;
  // The calls that the drafter of `executor_` got. Outlives the executor.
  ScriptedDrafter::Log log_;
  std::unique_ptr<SpeculativeDrafterExecutor> executor_;
  // The tokens that the executor has processed or holds pending.
  std::vector<int> context_;
  // The index of the draft token of every round that is wrong, if any.
  std::optional<int> wrong_draft_;
  bool draft_zero_tokens_ = false;
  // The number of draft tokens of the last round.
  int num_drafts_ = 0;
  // If not empty, the drafter drafts the tokens of this context instead of the
  // fake LM's.
  std::vector<int> scripted_tokens_;

  // A decode step that asks for a speculative round.
  static ExecutorDecodeParams RoundParams() {
    ExecutorDecodeParams params;
    params.SetSpeculativeDecodingConfig(
        SpeculativeDecodingConfig{.mode = SpeculativeDecodingMode::kOn});
    return params;
  }

  // Makes the session sample with top-p from the `k` best tokens.
  void SampleWithTopP(int k, float p, float temperature = 1.0f) {
    proto::SamplerParameters sampler_params;
    sampler_params.set_type(proto::SamplerParameters::TOP_P);
    sampler_params.set_k(k);
    sampler_params.set_p(p);
    sampler_params.set_temperature(temperature);
    ASSERT_OK_AND_ASSIGN(RuntimeConfig runtime_config,
                         executor_->GetRuntimeConfig());
    runtime_config.sampler_params = sampler_params;
    ASSERT_OK(executor_->UpdateRuntimeConfig(runtime_config));
  }

  // Expects the drafter to have been reset `num_resets` times and to need a
  // priming decode, and the next round, primed again, to go on from
  // `context_`.
  void ExpectForgottenRound(int num_resets) {
    EXPECT_FALSE(executor_->primed_for_testing());
    EXPECT_EQ(log_.num_resets, num_resets);
    const size_t num_primes = log_.primes.size();
    EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1 + num_drafts_ + 1);
    EXPECT_THAT(log_.primes, SizeIs(num_primes + 1));
  }
};

TEST_F(SpeculativeDrafterExecutorTest, FailsForAnExecutorOfAnotherType) {
  const LlmExecutorSettings settings =
      CallerSettings(SpeculativeDecodingMode::kOn);
  EXPECT_THAT(SpeculativeDrafterExecutor::Create(
                  /*owned_env=*/nullptr, std::make_unique<OtherExecutor>(),
                  CreateHostTensorBufferCopier(),
                  ScriptedDrafterKind(nullptr, &log_), *resources_, settings),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_F(SpeculativeDrafterExecutorTest, FailsWithoutACopierOrADrafterFactory) {
  const LlmExecutorSettings settings =
      CallerSettings(SpeculativeDecodingMode::kOn);
  EXPECT_THAT(SpeculativeDrafterExecutor::Create(
                  /*owned_env=*/nullptr, CreateStockExecutor(settings),
                  /*copier=*/nullptr, ScriptedDrafterKind(nullptr, &log_),
                  *resources_, settings),
              StatusIs(absl::StatusCode::kInvalidArgument));
  SpeculativeDrafterKind kind = ScriptedDrafterKind(nullptr, &log_);
  kind.create = nullptr;
  EXPECT_THAT(SpeculativeDrafterExecutor::Create(
                  /*owned_env=*/nullptr, CreateStockExecutor(settings),
                  CreateHostTensorBufferCopier(), kind, *resources_, settings),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(SpeculativeDrafterExecutorTest, FailsWithAnEnvironmentOfItsOwn) {
  // The stock executor lives in the environment that the drafter executor
  // would own: a creation that fails has both to destroy, the executor first.
  const LlmExecutorSettings settings =
      CallerSettings(SpeculativeDecodingMode::kOn);
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  auto owned_env = std::make_unique<OwnedEnvironment>(OwnedEnvironment{
      .magic_number_configs_helper = nullptr, .env = std::move(env)});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> stock_executor,
      LlmLiteRtCompiledModelExecutorStatic::Create(
          SpeculativeDrafterExecutor::BaseExecutorSettings(settings),
          owned_env->env, *resources_));

  EXPECT_THAT(SpeculativeDrafterExecutor::Create(
                  std::move(owned_env), std::move(stock_executor),
                  /*copier=*/nullptr, ScriptedDrafterKind(nullptr, &log_),
                  *resources_, settings),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(SpeculativeDrafterExecutorTest, CreatesTheStockExecutorWithoutDrafter) {
  LlmExecutorSettings caller = CallerSettings(SpeculativeDecodingMode::kOn);
  SpeculativeDecodingConfig config = caller.GetSpeculativeDecodingConfig();
  config.lenience = 0.25f;
  caller.SetSpeculativeDecodingConfig(config);

  const LlmExecutorSettings base =
      SpeculativeDrafterExecutor::BaseExecutorSettings(caller);

  EXPECT_EQ(base.GetEffectiveSpeculativeDecodingMode(),
            SpeculativeDecodingMode::kOff);
  EXPECT_EQ(base.GetSpeculativeDecodingConfig().lenience, 0.25f);
  ASSERT_TRUE(base.GetAdvancedSettings().has_value());
  EXPECT_FALSE(base.GetAdvancedSettings()->sampler_handles_input);
  EXPECT_EQ(base.GetMaxNumTokens(), caller.GetMaxNumTokens());
}

TEST_F(SpeculativeDrafterExecutorTest, ReturnsTheSettingsOfTheCaller) {
  ASSERT_OK_AND_ASSIGN(const LlmExecutorSettings settings,
                       executor_->GetExecutorSettings());

  EXPECT_EQ(settings.GetEffectiveSpeculativeDecodingMode(),
            SpeculativeDecodingMode::kOn);
  ASSERT_TRUE(settings.GetAdvancedSettings().has_value());
  EXPECT_TRUE(settings.GetAdvancedSettings()->sampler_handles_input);
  EXPECT_EQ(settings.GetMaxNumTokens(), kContextSize);
  EXPECT_EQ(executor_->ExecutorBackendName(), "LiteRT Compiled Model");
}

TEST_F(SpeculativeDrafterExecutorTest, EmitsAllDraftsThatAreRight) {
  ASSERT_OK(Prefill({1, 2, 3}));

  // The first round follows a priming decode, which emits a token too.
  const int first = Decode(SpeculativeDecodingMode::kOn);
  ASSERT_GE(num_drafts_, 2);
  EXPECT_EQ(first, 1 + num_drafts_ + 1);
  EXPECT_TRUE(executor_->primed_for_testing());
  // The round verifies the token of the priming decode, at the step after
  // the prompt.
  ASSERT_THAT(log_.primes, SizeIs(1));
  EXPECT_EQ(log_.primes[0].position, 3);
  EXPECT_EQ(log_.primes[0].token_id, context_[3]);
  ASSERT_THAT(log_.drafts, SizeIs(1));
  EXPECT_EQ(log_.drafts[0].position, 3);
  EXPECT_EQ(log_.drafts[0].token_id, context_[3]);

  // The next rounds continue without one.
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), num_drafts_ + 1);
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), num_drafts_ + 1);
  EXPECT_THAT(log_.primes, SizeIs(1));
  ASSERT_THAT(log_.drafts, SizeIs(3));
  EXPECT_EQ(log_.drafts[1].position, 3 + num_drafts_ + 1);
  EXPECT_EQ(log_.drafts[1].token_id, context_[3 + num_drafts_ + 1]);
  EXPECT_EQ(log_.num_resets, 0);

  const ExecutorStats stats = Stats();
  EXPECT_EQ(stats.mtp_rounds(), 3);
  EXPECT_EQ(stats.mtp_num_draft_tokens(), 3 * num_drafts_);
  EXPECT_EQ(stats.mtp_num_accepted_tokens(), 3 * num_drafts_);
  EXPECT_EQ(stats.mtp_emitted_tokens(), 3 * (num_drafts_ + 1));
  EXPECT_EQ(stats.plain_steps(), 1);
}

TEST_F(SpeculativeDrafterExecutorTest, EmitsTheModelsTokenForAWrongFirstDraft) {
  wrong_draft_ = 0;
  ASSERT_OK(Prefill({4, 5}));

  // The priming decode's token and the verifier's correction.
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 2);
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1);
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1);

  const ExecutorStats stats = Stats();
  EXPECT_EQ(stats.mtp_rounds(), 3);
  EXPECT_EQ(stats.mtp_num_draft_tokens(), 3 * num_drafts_);
  EXPECT_EQ(stats.mtp_num_accepted_tokens(), 0);
  EXPECT_EQ(stats.mtp_emitted_tokens(), 3);
}

TEST_F(SpeculativeDrafterExecutorTest, EmitsTheDraftsBeforeAWrongOne) {
  wrong_draft_ = 1;
  ASSERT_OK(Prefill({6}));

  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 3);
  ASSERT_GE(num_drafts_, 2);
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 2);
  // A round whose drafts are all right, between two that are not.
  wrong_draft_.reset();
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), num_drafts_ + 1);
  wrong_draft_ = num_drafts_ - 1;
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), num_drafts_);

  const ExecutorStats stats = Stats();
  EXPECT_EQ(stats.mtp_rounds(), 4);
  EXPECT_EQ(stats.mtp_num_accepted_tokens(),
            1 + 1 + num_drafts_ + (num_drafts_ - 1));
}

TEST_F(SpeculativeDrafterExecutorTest, DecodesPlainlyWhenAStepAsksForIt) {
  ASSERT_OK(Prefill({7, 8, 9}));

  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOff), 1);
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOff), 1);

  EXPECT_FALSE(executor_->primed_for_testing());
  EXPECT_THAT(log_.primes, IsEmpty());
  EXPECT_THAT(log_.drafts, IsEmpty());
  const ExecutorStats stats = Stats();
  EXPECT_EQ(stats.mtp_rounds(), 0);
  EXPECT_EQ(stats.plain_steps(), 2);
}

TEST_F(SpeculativeDrafterExecutorTest, FollowsTheModeOfTheCallerByDefault) {
  ASSERT_OK(Prefill({1, 1}));
  ASSERT_OK_AND_ASSIGN(auto tokens, executor_->Decode());
  ASSERT_THAT(tokens, SizeIs(1));
  EXPECT_THAT(tokens[0], SizeIs(1 + num_drafts_ + 1));
  EXPECT_THAT(log_.drafts, SizeIs(1));

  ASSERT_NO_FATAL_FAILURE(CreateExecutor(SpeculativeDecodingMode::kOff));
  ASSERT_OK(Prefill({1, 1}));
  ASSERT_OK_AND_ASSIGN(tokens, executor_->Decode());
  ASSERT_THAT(tokens, SizeIs(1));
  EXPECT_THAT(tokens[0], SizeIs(1));
  EXPECT_THAT(log_.drafts, IsEmpty());
}

TEST_F(SpeculativeDrafterExecutorTest, PrimesTheDrafterAgainAfterAPlainStep) {
  ASSERT_OK(Prefill({2, 3}));
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1 + num_drafts_ + 1);
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOff), 1);
  EXPECT_FALSE(executor_->primed_for_testing());

  const int step = static_cast<int>(context_.size());
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1 + num_drafts_ + 1);

  ASSERT_THAT(log_.primes, SizeIs(2));
  EXPECT_EQ(log_.primes[1].position, step);
  EXPECT_EQ(log_.primes[1].token_id, context_[step]);
  ASSERT_THAT(log_.drafts, SizeIs(2));
  EXPECT_EQ(log_.drafts[1].position, step);
}

TEST_F(SpeculativeDrafterExecutorTest, PrimesTheDrafterWithTheDecodeOutputs) {
  ASSERT_OK(Prefill({2, 3}));
  Decode(SpeculativeDecodingMode::kOn);

  // The outputs of the decode pass, without the KV cache.
  ASSERT_THAT(log_.primes, SizeIs(1));
  EXPECT_THAT(log_.primes[0].output_names, Contains("logits"));
  EXPECT_THAT(log_.primes[0].output_names, Not(Contains(StartsWith("kv_"))));
}

TEST_F(SpeculativeDrafterExecutorTest, VerifiesWithTheSamplerOfTheSession) {
  ASSERT_OK(Prefill({2, 3}));
  Decode(SpeculativeDecodingMode::kOn);
  Decode(SpeculativeDecodingMode::kOn);

  // Once, as the session's sampler parameters do not change.
  ASSERT_THAT(log_.sampler_configs, SizeIs(1));
  EXPECT_EQ(log_.sampler_configs[0].k(), GreedySamplerParams().k());
}

TEST_F(SpeculativeDrafterExecutorTest, ADraftersErrorLeavesTheContextAsItWas) {
  ASSERT_OK(Prefill({5, 5, 5}));
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1 + num_drafts_ + 1);
  log_.next_draft_error = absl::DataLossError("The drafter failed.");

  ExecutorDecodeParams params;
  params.SetSpeculativeDecodingConfig(
      SpeculativeDecodingConfig{.mode = SpeculativeDecodingMode::kOn});
  EXPECT_THAT(executor_->Decode(params),
              StatusIs(absl::StatusCode::kDataLoss, "The drafter failed."));

  EXPECT_FALSE(executor_->primed_for_testing());
  EXPECT_EQ(log_.num_resets, 1);
  EXPECT_THAT(
      executor_->GetCurrentStep(),
      ::testing::status::IsOkAndHolds(static_cast<int>(context_.size())));
  // The next steps go on from the same context.
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOff), 1);
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1 + num_drafts_ + 1);
}

// The prefill passes that the drafter is told of.

TEST_F(SpeculativeDrafterExecutorTest, TellsTheDrafterOfThePrefilledTokens) {
  ASSERT_OK(Prefill({1, 2, 3}));

  // The pass ran the tokens before the last one, which is pending.
  ASSERT_THAT(log_.prefills, SizeIs(1));
  EXPECT_EQ(log_.prefills[0].start_step, 0);
  EXPECT_THAT(log_.prefills[0].row_tokens, ElementsAre(1, 2));
  EXPECT_EQ(log_.prefills[0].next_token, 3);
  EXPECT_THAT(log_.prefills[0].output_names, Not(Contains(StartsWith("kv_"))));
}

TEST_F(SpeculativeDrafterExecutorTest, TellsTheDrafterOfAPrefillAfterADecode) {
  ASSERT_OK(Prefill({1, 2, 3}));
  ASSERT_EQ(Decode(SpeculativeDecodingMode::kOff), 1);
  const int decoded_token = context_.back();
  ASSERT_OK(Prefill({7, 8}));

  // The pass starts with the token that the decode step left pending.
  ASSERT_THAT(log_.prefills, SizeIs(2));
  EXPECT_EQ(log_.prefills[1].start_step, 3);
  EXPECT_THAT(log_.prefills[1].row_tokens, ElementsAre(decoded_token, 7));
  EXPECT_EQ(log_.prefills[1].next_token, 8);
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1 + num_drafts_ + 1);
}

TEST_F(SpeculativeDrafterExecutorTest, APrefillOfOneTokenRunsNoPassToTellOf) {
  ASSERT_OK(Prefill({5}));
  EXPECT_THAT(log_.prefills, IsEmpty());

  ASSERT_OK(Prefill({6}));
  ASSERT_THAT(log_.prefills, SizeIs(1));
  EXPECT_EQ(log_.prefills[0].start_step, 0);
  EXPECT_THAT(log_.prefills[0].row_tokens, ElementsAre(5));
  EXPECT_EQ(log_.prefills[0].next_token, 6);
}

TEST_F(SpeculativeDrafterExecutorTest, TellsTheDrafterOfTheLastPassOfAPrefill) {
  std::vector<int> prompt;
  for (int i = 0; i < 40; ++i) {
    prompt.push_back(1 + i % 7);
  }
  ASSERT_OK(Prefill(prompt));

  // However many passes the prefill took, the rows of the last one end right
  // before the pending token.
  ASSERT_THAT(log_.prefills, SizeIs(1));
  const ScriptedDrafter::PrefillCall& call = log_.prefills[0];
  ASSERT_THAT(call.row_tokens, Not(IsEmpty()));
  ASSERT_EQ(call.start_step + call.row_tokens.size(), 39);
  EXPECT_THAT(
      call.row_tokens,
      ElementsAreArray(prompt.begin() + call.start_step, prompt.begin() + 39));
  EXPECT_EQ(call.next_token, prompt[39]);
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1 + num_drafts_ + 1);
}

// What ends a round's validity: the next round primes the drafter again.

TEST_F(SpeculativeDrafterExecutorTest, APrefillEndsTheRound) {
  ASSERT_OK(Prefill({1, 2, 3}));
  Decode(SpeculativeDecodingMode::kOn);
  ASSERT_TRUE(executor_->primed_for_testing());

  ASSERT_OK(Prefill({4, 5}));

  // The drafter keeps what it has: the prefill only adds to the context.
  ExpectForgottenRound(/*num_resets=*/0);
}

TEST_F(SpeculativeDrafterExecutorTest, AVerificationOfADraftEndsTheRound) {
  ASSERT_OK(Prefill({1, 2, 3}));
  Decode(SpeculativeDecodingMode::kOn);
  ASSERT_OK(CheckSupportsDraftVerification(*executor_));
  const std::vector<int> draft = {FakeLmNextToken(context_)};

  ASSERT_OK_AND_ASSIGN(const DraftVerificationResult result,
                       executor_->VerifyDraft(draft, ExecutorDecodeParams()));
  context_.insert(context_.end(), result.tokens.begin(), result.tokens.end());

  EXPECT_EQ(result.num_accepted, 1);
  ExpectForgottenRound(/*num_resets=*/0);
}

TEST_F(SpeculativeDrafterExecutorTest, AResetForgetsTheRound) {
  ASSERT_OK(Prefill({1, 2, 3}));
  Decode(SpeculativeDecodingMode::kOn);

  ASSERT_TRUE(executor_->primed_for_testing());

  ASSERT_OK(executor_->Reset());
  context_.clear();
  // Checked before the prefill, which ends a round by itself.
  EXPECT_FALSE(executor_->primed_for_testing());
  EXPECT_EQ(log_.num_resets, 1);
  ASSERT_OK(Prefill({9, 9}));

  ExpectForgottenRound(/*num_resets=*/1);
}

TEST_F(SpeculativeDrafterExecutorTest, ARewindForgetsTheRound) {
  ASSERT_OK(Prefill({3, 1, 4, 1, 5, 9}));
  Decode(SpeculativeDecodingMode::kOn);
  Decode(SpeculativeDecodingMode::kOn);
  ASSERT_GT(context_.size(), 8);

  // Into the tokens of the rounds, then into the prompt.
  ASSERT_OK(executor_->SetCurrentStep(8));
  context_.resize(8);
  ExpectForgottenRound(/*num_resets=*/1);
  ASSERT_OK(executor_->SetCurrentStep(3));
  context_.resize(3);
  ExpectForgottenRound(/*num_resets=*/2);
}

TEST_F(SpeculativeDrafterExecutorTest, RestoringASavedContextForgetsTheRound) {
  ASSERT_OK(Prefill({3, 1, 4, 1, 5, 9}));
  Decode(SpeculativeDecodingMode::kOn);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ProcessedContext> saved_context,
                       executor_->SaveContext());
  const std::vector<int> saved_tokens = context_;
  Decode(SpeculativeDecodingMode::kOn);
  Decode(SpeculativeDecodingMode::kOn);

  ASSERT_OK(executor_->RestoreContext(std::move(saved_context)));
  context_ = saved_tokens;

  ExpectForgottenRound(/*num_resets=*/1);
}

TEST_F(SpeculativeDrafterExecutorTest, SwitchingToAClonedContextForgetsIt) {
  ASSERT_OK(Prefill({3, 1, 4, 1, 5, 9}));
  Decode(SpeculativeDecodingMode::kOn);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> cloned_context,
                       executor_->CloneContext());
  const std::vector<int> cloned_tokens = context_;
  Decode(SpeculativeDecodingMode::kOn);

  ASSERT_OK(executor_->RestoreContext(std::move(cloned_context)));
  context_ = cloned_tokens;

  ExpectForgottenRound(/*num_resets=*/1);
}

TEST_F(SpeculativeDrafterExecutorTest, UpdatingTheRuntimeStateForgetsTheRound) {
  ASSERT_OK(Prefill({3, 1, 4}));
  Decode(SpeculativeDecodingMode::kOn);
  ASSERT_OK_AND_ASSIGN(const RuntimeState runtime_state,
                       executor_->GetRuntimeState());

  ASSERT_OK(executor_->UpdateRuntimeState(runtime_state));

  ExpectForgottenRound(/*num_resets=*/1);
}

TEST_F(SpeculativeDrafterExecutorTest, ResettingTheStatsKeepsTheRound) {
  ASSERT_OK(Prefill({3, 1, 4}));
  Decode(SpeculativeDecodingMode::kOn);

  executor_->ResetExecutorStats();

  EXPECT_FALSE(executor_->GetExecutorStats().has_value());
  ASSERT_TRUE(executor_->GetCumulativeExecutorStats().has_value());
  EXPECT_EQ(executor_->GetCumulativeExecutorStats()->mtp_rounds(), 1);
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), num_drafts_ + 1);
  EXPECT_EQ(Stats().mtp_rounds(), 1);
  EXPECT_EQ(Stats().plain_steps(), 0);
  EXPECT_EQ(executor_->GetCumulativeExecutorStats()->mtp_rounds(), 2);
}

// Where a round does not fit, and how its steps are decided.

TEST_F(SpeculativeDrafterExecutorTest, DecodesPlainlyAtTheEndOfTheContext) {
  ASSERT_OK(Prefill({3, 1, 4, 1, 5, 9, 2, 6, 5, 3}));

  // Until the context holds as many tokens as the KV cache, the last one
  // pending. No round may write past it.
  int num_single_token_steps = 0;
  while (context_.size() < kContextSize) {
    const int num_tokens = Decode(SpeculativeDecodingMode::kOn);
    ASSERT_GE(num_tokens, 1);
    num_single_token_steps += num_tokens == 1 ? 1 : 0;
  }

  EXPECT_EQ(context_.size(), kContextSize);
  const ExecutorStats stats = Stats();
  EXPECT_GT(stats.mtp_rounds(), 0);
  // The priming decode, and the steps at the end where no round fits.
  EXPECT_GT(num_single_token_steps, 0);
  EXPECT_EQ(stats.plain_steps(), 1 + num_single_token_steps);
  EXPECT_EQ(stats.mtp_emitted_tokens() + stats.plain_steps(),
            kContextSize - 10);
}

TEST_F(SpeculativeDrafterExecutorTest, AdaptiveStepsEmitTheModelsTokens) {
  ASSERT_OK(Prefill({2, 7, 1, 8}));
  EXPECT_EQ(executor_->controller_for_testing().gating_policy(), nullptr);

  int num_tokens = 0;
  for (int step = 0; step < 12 && context_.size() + 8 < kContextSize; ++step) {
    num_tokens += Decode(SpeculativeDecodingMode::kAdaptive);
  }

  // The policy decided the steps, whichever way.
  EXPECT_NE(executor_->controller_for_testing().gating_policy(), nullptr);
  const ExecutorStats stats = Stats();
  EXPECT_EQ(stats.mtp_emitted_tokens() + stats.plain_steps(), num_tokens);
}

// Rounds under a constraint, with a sampler that draws, and with lenience.

TEST_F(SpeculativeDrafterExecutorTest, AConstraintForcesTheTokensOfTheRounds) {
  const std::vector<int> forced_tokens = {5,  6,  7,  8,  9,  10, 11,
                                          12, 13, 14, 15, 16, 17, 18};
  for (const bool drafts_follow_constraint : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "Drafts follow the constraint: "
                                      << drafts_follow_constraint);
    ASSERT_NO_FATAL_FAILURE(CreateExecutor(SpeculativeDecodingMode::kOn));
    ASSERT_OK(Prefill({3, 1, 4}));
    // The context that the constraint forces: the drafter drafts either its
    // tokens, or the fake LM's, which the constraint disallows.
    std::vector<int> forced_context = context_;
    forced_context.insert(forced_context.end(), forced_tokens.begin(),
                          forced_tokens.end());
    scripted_tokens_ =
        drafts_follow_constraint ? forced_context : std::vector<int>();
    FakeConstraint constraint(forced_tokens, kVocabSize);
    ASSERT_OK_AND_ASSIGN(auto decoder,
                         ConstrainedDecoder::CreateForHost(&constraint));
    ExecutorDecodeParams params = RoundParams();
    params.SetConstrainedDecoder(decoder.get());

    std::vector<int> emitted_tokens;
    for (int step = 0; step < 3; ++step) {
      ASSERT_OK_AND_ASSIGN(auto tokens, executor_->Decode(params));
      ASSERT_THAT(tokens, SizeIs(1));
      emitted_tokens.insert(emitted_tokens.end(), tokens[0].begin(),
                            tokens[0].end());
      context_.insert(context_.end(), tokens[0].begin(), tokens[0].end());
    }

    EXPECT_THAT(emitted_tokens, ElementsAreArray(forced_tokens.begin(),
                                                 forced_tokens.begin() +
                                                     emitted_tokens.size()));
    EXPECT_EQ(Stats().mtp_rounds(), 3);
    EXPECT_EQ(Stats().mtp_num_accepted_tokens(),
              drafts_follow_constraint ? 3 * num_drafts_ : 0);
    scripted_tokens_.clear();
  }
}

TEST_F(SpeculativeDrafterExecutorTest, ASamplerThatDrawsNeedsTheRandomState) {
  ASSERT_OK(Prefill({3, 1, 4}));
  ASSERT_NO_FATAL_FAILURE(SampleWithTopP(/*k=*/8, /*p=*/0.5f));

  EXPECT_THAT(executor_->Decode(RoundParams()),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Nothing ran.
  EXPECT_THAT(log_.primes, IsEmpty());
  EXPECT_THAT(executor_->GetCurrentStep(), IsOkAndHolds(3));
}

TEST_F(SpeculativeDrafterExecutorTest, VerifiesWithASamplerThatDraws) {
  ASSERT_OK(Prefill({3, 1, 4}));
  // The nucleus of p = 0 is the best token alone: the sampler draws from the
  // session's random state, and still picks the tokens of greedy decoding.
  ASSERT_NO_FATAL_FAILURE(SampleWithTopP(/*k=*/8, /*p=*/0.0f));
  RandomState random_state = RandomState::FromSeed(42);
  ExecutorDecodeParams params = RoundParams();
  params.SetRandomState(&random_state);

  for (int step = 0; step < 3; ++step) {
    ASSERT_OK_AND_ASSIGN(auto tokens, executor_->Decode(params));
    ASSERT_THAT(tokens, SizeIs(1));
    for (int token : tokens[0]) {
      EXPECT_EQ(token, FakeLmNextToken(context_));
      context_.push_back(token);
    }
  }

  EXPECT_EQ(Stats().mtp_num_accepted_tokens(), 3 * num_drafts_);
  ASSERT_THAT(log_.sampler_configs, SizeIs(1));
  EXPECT_EQ(log_.sampler_configs[0].k(), 8);
}

TEST_F(SpeculativeDrafterExecutorTest, TellsTheDrafterOfANewSampler) {
  ASSERT_OK(Prefill({3, 1, 4}));
  Decode(SpeculativeDecodingMode::kOn);
  ASSERT_THAT(log_.sampler_configs, SizeIs(1));
  ASSERT_NO_FATAL_FAILURE(SampleWithTopP(/*k=*/8, /*p=*/0.0f));
  RandomState random_state = RandomState::FromSeed(42);
  ExecutorDecodeParams params = RoundParams();
  params.SetRandomState(&random_state);

  ASSERT_OK(executor_->Decode(params));

  ASSERT_THAT(log_.sampler_configs, SizeIs(2));
  EXPECT_EQ(log_.sampler_configs[1].k(), 8);
}

TEST_F(SpeculativeDrafterExecutorTest, LenienceNeedsTheRandomState) {
  ASSERT_OK(Prefill({3, 1, 4}));
  ExecutorDecodeParams params;
  params.SetSpeculativeDecodingConfig(SpeculativeDecodingConfig{
      .mode = SpeculativeDecodingMode::kOn, .lenience = 1.0f});

  EXPECT_THAT(executor_->Decode(params),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(log_.primes, IsEmpty());

  // A plain step has no use for the lenience.
  params.SetSpeculativeDecodingConfig(SpeculativeDecodingConfig{
      .mode = SpeculativeDecodingMode::kOff, .lenience = 1.0f});
  EXPECT_OK(executor_->Decode(params));
}

TEST_F(SpeculativeDrafterExecutorTest, LenienceAcceptsWrongDrafts) {
  wrong_draft_ = 0;
  ASSERT_OK(Prefill({3, 1, 4}));
  RandomState random_state = RandomState::FromSeed(42);
  ExecutorDecodeParams params;
  params.SetSpeculativeDecodingConfig(SpeculativeDecodingConfig{
      .mode = SpeculativeDecodingMode::kOn, .lenience = 1.0f});
  params.SetRandomState(&random_state);

  ASSERT_OK_AND_ASSIGN(auto tokens, executor_->Decode(params));

  // The priming decode's token, every draft, and the token after them.
  ASSERT_THAT(tokens, SizeIs(1));
  EXPECT_THAT(tokens[0], SizeIs(1 + num_drafts_ + 1));
  EXPECT_NE(tokens[0][1], FakeLmNextToken({3, 1, 4, tokens[0][0]}));
  EXPECT_EQ(Stats().mtp_num_accepted_tokens(), num_drafts_);
  EXPECT_GE(Stats().mtp_lenient_accepted_tokens(), 1);
  EXPECT_THAT(executor_->GetCurrentStep(),
              IsOkAndHolds(3 + static_cast<int>(tokens[0].size())));
}

// Adaptive steps whose regime the policy switches, a prompt with an id that
// is no token, and a sampler whose draws change the tokens.

TEST_F(SpeculativeDrafterExecutorTest, CountsTheRegimeSwitchesOfThePolicy) {
  // A policy that switches the regime every second step, whatever it sees.
  LlmExecutorSettings settings = CallerSettings(SpeculativeDecodingMode::kOff);
  AdvancedSettings advanced_settings =
      settings.GetAdvancedSettings().value_or(AdvancedSettings());
  advanced_settings.mtp_gating_config =
      MtpGatingConfig{.forced_switch_period = 2};
  settings.SetAdvancedSettings(advanced_settings);
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(settings));
  ASSERT_OK(Prefill({2, 7, 1, 8}));

  for (int step = 0; step < 8; ++step) {
    ASSERT_GE(Decode(SpeculativeDecodingMode::kAdaptive), 1);
  }

  // Both regimes ran, and the switches between them are in the statistics.
  const ExecutorStats stats = Stats();
  EXPECT_GE(stats.mtp_mode_switches(), 2);
  EXPECT_GT(stats.mtp_rounds(), 0);
  EXPECT_LT(stats.mtp_rounds(), 8);
  ASSERT_NE(executor_->controller_for_testing().gating_policy(), nullptr);
  EXPECT_EQ(
      executor_->controller_for_testing().gating_policy()->stats().switches,
      stats.mtp_mode_switches());
}

TEST_F(SpeculativeDrafterExecutorTest, TellsTheDrafterOfAnIdThatIsNoToken) {
  // A negative id stands for input that is not text. The drafter gets it as
  // it is.
  ASSERT_OK(Prefill({3, -7, 4, 5}));

  ASSERT_THAT(log_.prefills, SizeIs(1));
  EXPECT_EQ(log_.prefills[0].start_step, 0);
  EXPECT_THAT(log_.prefills[0].row_tokens, ElementsAre(3, -7, 4));
  EXPECT_EQ(log_.prefills[0].next_token, 5);
}

TEST_F(SpeculativeDrafterExecutorTest, SampledRoundsRepeatWithTheSameSeed) {
  // A wide nucleus at a high temperature: the draws decide the tokens, so the
  // tokens are not those of plain decoding. The same seed gives them again.
  std::vector<std::vector<int>> runs;
  for (int run = 0; run < 2; ++run) {
    ASSERT_NO_FATAL_FAILURE(CreateExecutor(SpeculativeDecodingMode::kOn));
    ASSERT_OK(Prefill({3, 1, 4}));
    ASSERT_NO_FATAL_FAILURE(
        SampleWithTopP(/*k=*/kVocabSize, /*p=*/1.0f, /*temperature=*/10.0f));
    RandomState random_state = RandomState::FromSeed(7);
    ExecutorDecodeParams params = RoundParams();
    params.SetRandomState(&random_state);
    std::vector<int> emitted_tokens;
    for (int step = 0; step < 6; ++step) {
      ASSERT_OK_AND_ASSIGN(auto tokens, executor_->Decode(params));
      ASSERT_THAT(tokens, SizeIs(1));
      emitted_tokens.insert(emitted_tokens.end(), tokens[0].begin(),
                            tokens[0].end());
      context_.insert(context_.end(), tokens[0].begin(), tokens[0].end());
    }
    EXPECT_THAT(executor_->GetCurrentStep(),
                IsOkAndHolds(static_cast<int>(context_.size())));
    EXPECT_EQ(Stats().mtp_rounds(), 6);
    runs.push_back(std::move(emitted_tokens));
  }

  EXPECT_EQ(runs[0], runs[1]);
  // The sampler did draw: greedy decoding gives other tokens.
  std::vector<int> greedy_context = {3, 1, 4};
  std::vector<int> greedy_tokens;
  for (size_t i = 0; i < runs[0].size(); ++i) {
    greedy_tokens.push_back(FakeLmNextToken(greedy_context));
    greedy_context.push_back(greedy_tokens.back());
  }
  EXPECT_NE(runs[0], greedy_tokens);
}

TEST_F(SpeculativeDrafterExecutorTest, CountsZeroDraftRoundsAndTimingTotals) {
  log_.round_drafting_time = absl::Milliseconds(3);
  log_.round_verify_time = absl::Milliseconds(5);

  ASSERT_OK(Prefill({3, 1, 4}));
  // First call primes (1 plain token) and runs a full round; second runs a
  // zero-draft round (1 emitted token, stays primed).
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1 + (num_drafts_ + 1));
  draft_zero_tokens_ = true;
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1);

  EXPECT_TRUE(executor_->primed_for_testing());
  EXPECT_EQ(executor_->zero_draft_rounds_for_testing(), 1);
  EXPECT_EQ(executor_->guard_plain_steps_for_testing(), 0);
  EXPECT_EQ(executor_->drafting_time_for_testing(), absl::Milliseconds(6));
  EXPECT_EQ(executor_->verify_time_for_testing(), absl::Milliseconds(10));
  EXPECT_GE(executor_->round_time_for_testing(), absl::ZeroDuration());
}

// Positional drafter capability: plain decode step where no draft is allowed.

TEST_F(SpeculativeDrafterExecutorTest,
       TakesPlainStepWherePositionalDrafterAllowsNoDraft) {
  // Block drafting at `pos % 4 == 2` and at consecutive position `7`, and allow
  // 1 draft elsewhere so rounds reliably hit both single and consecutive
  // no-draft positions.
  ASSERT_NO_FATAL_FAILURE(CreatePositionalExecutor(
      CallerSettings(SpeculativeDecodingMode::kOn),
      [](int pos) { return (pos % 4 == 2 || pos == 7) ? 0 : 1; }));
  ASSERT_OK(Prefill({1, 2, 3, 4}));

  // Call 1 (!primed): primes at pos 4 and runs a round (1 draft + bonus ->
  // pending moves to pos 6, where 6 % 4 == 2).
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 3);
  EXPECT_TRUE(executor_->primed_for_testing());
  ASSERT_THAT(log_.primes, SizeIs(1));
  EXPECT_EQ(log_.primes[0].position, 4);
  ASSERT_THAT(log_.drafts, SizeIs(1));
  EXPECT_EQ(log_.drafts[0].position, 4);
  EXPECT_EQ(executor_->guard_plain_steps_for_testing(), 0);

  // Call 2 (primed, pending pos 6 -> 0 drafts): guard plain step advances to
  // pos 7 and calls Prime(7) with the decode outputs.
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1);
  EXPECT_TRUE(executor_->primed_for_testing());
  ASSERT_THAT(log_.primes, SizeIs(2));
  EXPECT_EQ(log_.primes[1].position, 7);
  EXPECT_EQ(log_.primes[1].token_id, context_[7]);
  EXPECT_THAT(log_.primes[1].output_names, Contains("logits"));
  EXPECT_THAT(log_.primes[1].output_names, Not(Contains(StartsWith("kv_"))));
  EXPECT_THAT(log_.drafts, SizeIs(1));
  EXPECT_EQ(executor_->guard_plain_steps_for_testing(), 1);

  // Call 3 (primed, pending pos 7 -> 0 drafts): second consecutive guard plain
  // step advances to pos 8 and calls Prime(8) contiguously.
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1);
  EXPECT_TRUE(executor_->primed_for_testing());
  ASSERT_THAT(log_.primes, SizeIs(3));
  EXPECT_EQ(log_.primes[2].position, 8);
  EXPECT_EQ(log_.primes[2].token_id, context_[8]);
  EXPECT_THAT(log_.drafts, SizeIs(1));
  EXPECT_EQ(executor_->guard_plain_steps_for_testing(), 2);

  // Call 4 (primed, pending pos 8 -> 1 draft): resumes speculative rounds
  // without re-priming.
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 2);
  EXPECT_TRUE(executor_->primed_for_testing());
  EXPECT_THAT(log_.primes, SizeIs(3));
  ASSERT_THAT(log_.drafts, SizeIs(2));
  EXPECT_EQ(log_.drafts[1].position, 8);

  // Several more steps hit further `pos % 4 == 2` positions.
  int total_emitted = static_cast<int>(context_.size()) - 4;
  for (int step = 0; step < 8; ++step) {
    const int n = Decode(SpeculativeDecodingMode::kOn);
    ASSERT_GE(n, 1);
    total_emitted += n;
    EXPECT_TRUE(executor_->primed_for_testing());
  }

  for (const ScriptedDrafter::DraftCall& call : log_.drafts) {
    EXPECT_NE(call.position % 4, 2);
    EXPECT_NE(call.position, 7);
  }
  EXPECT_EQ(executor_->zero_draft_rounds_for_testing(), 0);
  EXPECT_GT(executor_->guard_plain_steps_for_testing(), 2);
  const ExecutorStats stats = Stats();
  EXPECT_EQ(stats.mtp_rounds(), static_cast<int64_t>(log_.drafts.size()));
  EXPECT_EQ(stats.plain_steps(),
            1 + executor_->guard_plain_steps_for_testing());
  EXPECT_EQ(stats.mtp_emitted_tokens() + stats.plain_steps(), total_emitted);
}

TEST_F(SpeculativeDrafterExecutorTest,
       PrimingOntoNoDraftPositionReturnsPrimingTokenAndStaysPrimed) {
  ASSERT_NO_FATAL_FAILURE(
      CreatePositionalExecutor(CallerSettings(SpeculativeDecodingMode::kOn),
                               [](int pos) { return pos == 2 ? 0 : 1; }));
  // Pending token is at position 1, so the priming decode advances to pos 2.
  ASSERT_OK(Prefill({1, 2}));

  // Call 1 (!primed): priming decode lands on pos 2 (0 drafts); returns only
  // the priming token and leaves the drafter primed for the next call.
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1);
  EXPECT_TRUE(executor_->primed_for_testing());
  ASSERT_THAT(log_.primes, SizeIs(1));
  EXPECT_EQ(log_.primes[0].position, 2);
  EXPECT_EQ(log_.primes[0].token_id, context_[2]);
  EXPECT_THAT(log_.drafts, IsEmpty());
  EXPECT_EQ(executor_->guard_plain_steps_for_testing(), 0);
  EXPECT_EQ(Stats().plain_steps(), 1);
  EXPECT_EQ(Stats().mtp_rounds(), 0);

  // Call 2 (primed, pending pos 2): takes the guard plain step and primes pos 3
  // contiguously.
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 1);
  EXPECT_TRUE(executor_->primed_for_testing());
  ASSERT_THAT(log_.primes, SizeIs(2));
  EXPECT_EQ(log_.primes[1].position, 3);
  EXPECT_EQ(log_.primes[1].token_id, context_[3]);
  EXPECT_THAT(log_.drafts, IsEmpty());
  EXPECT_EQ(executor_->guard_plain_steps_for_testing(), 1);
  EXPECT_EQ(Stats().plain_steps(), 2);
  EXPECT_EQ(Stats().mtp_rounds(), 0);

  // Call 3 (primed, pending pos 3): runs a speculative round with 1 draft.
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kOn), 2);
  EXPECT_TRUE(executor_->primed_for_testing());
  EXPECT_THAT(log_.primes, SizeIs(2));
  ASSERT_THAT(log_.drafts, SizeIs(1));
  EXPECT_EQ(log_.drafts[0].position, 3);
  EXPECT_EQ(executor_->zero_draft_rounds_for_testing(), 0);
  EXPECT_EQ(executor_->guard_plain_steps_for_testing(), 1);
  EXPECT_EQ(Stats().mtp_rounds(), 1);
}

TEST_F(SpeculativeDrafterExecutorTest,
       AdaptiveModeObservesGuardPlainStepInSpeculativeRegime) {
  LlmExecutorSettings settings =
      CallerSettings(SpeculativeDecodingMode::kAdaptive);
  AdvancedSettings advanced_settings =
      settings.GetAdvancedSettings().value_or(AdvancedSettings());
  advanced_settings.mtp_gating_config = MtpGatingConfig{.min_samples = 16};
  settings.SetAdvancedSettings(advanced_settings);
  ASSERT_NO_FATAL_FAILURE(CreatePositionalExecutor(
      settings, [](int pos) { return pos == 6 ? 0 : 1; }));
  ASSERT_OK(Prefill({1, 2, 3, 4}));

  // Step 1 (!primed): primes at pos 4 and runs a round -> pending pos 6.
  // First step after prefill is skipped from EMA estimates.
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kAdaptive), 3);
  ASSERT_NE(executor_->controller_for_testing().gating_policy(), nullptr);
  EXPECT_EQ(executor_->controller_for_testing()
                .gating_policy()
                ->stats()
                .steps_speculated,
            1);
  EXPECT_EQ(
      executor_->controller_for_testing().gating_policy()->stats().steps_plain,
      0);

  // Step 2 (primed, pending pos 6): guard plain step emits 1 token and is
  // observed as a speculative-regime step (first EMA sample -> exactly 1.0).
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kAdaptive), 1);
  EXPECT_TRUE(executor_->primed_for_testing());
  EXPECT_EQ(executor_->guard_plain_steps_for_testing(), 1);
  const MtpGatingStats after_guard =
      executor_->controller_for_testing().gating_policy()->stats();
  EXPECT_EQ(after_guard.steps_speculated, 2);
  EXPECT_EQ(after_guard.steps_plain, 0);
  EXPECT_DOUBLE_EQ(after_guard.ema_round_tokens, 1.0);
  EXPECT_GT(after_guard.ema_round_ms, 0.0);

  // Step 3 (primed, pending pos 7): speculative round emits 2 tokens -> running
  // mean of {1, 2} is 1.5.
  EXPECT_EQ(Decode(SpeculativeDecodingMode::kAdaptive), 2);
  const MtpGatingStats after_round =
      executor_->controller_for_testing().gating_policy()->stats();
  EXPECT_EQ(after_round.steps_speculated, 3);
  EXPECT_EQ(after_round.steps_plain, 0);
  EXPECT_DOUBLE_EQ(after_round.ema_round_tokens, 1.5);
}

TEST_F(SpeculativeDrafterExecutorTest, GuardPlainStepRespectsConstraints) {
  ASSERT_NO_FATAL_FAILURE(
      CreatePositionalExecutor(CallerSettings(SpeculativeDecodingMode::kOn),
                               [](int pos) { return pos % 4 == 2 ? 0 : 1; }));
  ASSERT_OK(Prefill({1, 2, 3, 4}));
  const std::vector<int> forced_tokens = {5,  6,  7,  8,  9,  10, 11,
                                          12, 13, 14, 15, 16, 17, 18};
  std::vector<int> forced_context = context_;
  forced_context.insert(forced_context.end(), forced_tokens.begin(),
                        forced_tokens.end());
  scripted_tokens_ = forced_context;
  FakeConstraint constraint(forced_tokens, kVocabSize);
  ASSERT_OK_AND_ASSIGN(auto decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));
  ExecutorDecodeParams params = RoundParams();
  params.SetConstrainedDecoder(decoder.get());

  std::vector<int> emitted_tokens;
  for (int step = 0; step < 5; ++step) {
    ASSERT_OK_AND_ASSIGN(auto tokens, executor_->Decode(params));
    ASSERT_THAT(tokens, SizeIs(1));
    emitted_tokens.insert(emitted_tokens.end(), tokens[0].begin(),
                          tokens[0].end());
    context_.insert(context_.end(), tokens[0].begin(), tokens[0].end());
  }

  EXPECT_THAT(emitted_tokens,
              ElementsAreArray(forced_tokens.begin(),
                               forced_tokens.begin() + emitted_tokens.size()));
  EXPECT_GT(executor_->guard_plain_steps_for_testing(), 0);
  EXPECT_EQ(executor_->zero_draft_rounds_for_testing(), 0);
  EXPECT_GT(Stats().mtp_rounds(), 0);
  scripted_tokens_.clear();
}

TEST_F(SpeculativeDrafterExecutorTest,
       EndOfContextWithPositionalDrafterDecodesPlainly) {
  ASSERT_NO_FATAL_FAILURE(
      CreatePositionalExecutor(CallerSettings(SpeculativeDecodingMode::kOn),
                               [](int pos) { return pos % 4 == 2 ? 0 : 1; }));
  ASSERT_OK(Prefill({3, 1, 4, 1, 5, 9, 2, 6, 5, 3}));

  while (context_.size() < kContextSize) {
    ASSERT_GE(Decode(SpeculativeDecodingMode::kOn), 1);
  }

  EXPECT_EQ(context_.size(), kContextSize);
  EXPECT_FALSE(executor_->primed_for_testing());
  EXPECT_GT(executor_->guard_plain_steps_for_testing(), 0);
  EXPECT_EQ(executor_->zero_draft_rounds_for_testing(), 0);
  const ExecutorStats stats = Stats();
  EXPECT_GT(stats.mtp_rounds(), 0);
  EXPECT_EQ(stats.mtp_emitted_tokens() + stats.plain_steps(),
            kContextSize - 10);
}

// What is forwarded to the stock executor.

// A round emits all its tokens at once, the priming token of a drafter that
// is not primed among them. Where the caller takes fewer tokens than that, the
// step is a plain one: a response never gets a token beyond its last.
TEST_F(SpeculativeDrafterExecutorTest, EmitsNoMoreTokensThanTheCallerTakes) {
  ASSERT_OK(Prefill({3, 1, 4, 1, 5, 9}));
  // A step of a response that has `budget` tokens left: the number of tokens
  // that it emits, which are the fake LM's.
  const auto decode = [this](int budget) {
    ExecutorDecodeParams params = RoundParams();
    params.SetMaxNumTokensToEmit(budget);
    auto tokens = executor_->Decode(params);
    EXPECT_OK(tokens);
    if (!tokens.ok() || tokens->size() != 1) {
      ADD_FAILURE() << "Expected the tokens of one candidate.";
      return -1;
    }
    for (int token : (*tokens)[0]) {
      EXPECT_EQ(token, FakeLmNextToken(context_))
          << "Context size: " << context_.size();
      context_.push_back(token);
    }
    return static_cast<int>((*tokens)[0].size());
  };

  // A step without a limit: the priming token, the drafts, and one more.
  ASSERT_EQ(Decode(SpeculativeDecodingMode::kOn), 1 + num_drafts_ + 1);
  ASSERT_TRUE(executor_->primed_for_testing());
  // The most tokens of a round of a primed drafter.
  const int round_tokens = num_drafts_ + 1;
  ASSERT_GT(round_tokens, 1);

  // Room for a round: a round.
  const int64_t rounds = Stats().mtp_rounds();
  EXPECT_EQ(decode(round_tokens), round_tokens);
  EXPECT_EQ(Stats().mtp_rounds(), rounds + 1);
  EXPECT_TRUE(executor_->primed_for_testing());
  // One token less: a plain step, after which the drafter is not primed.
  EXPECT_EQ(decode(round_tokens - 1), 1);
  EXPECT_EQ(Stats().mtp_rounds(), rounds + 1);
  EXPECT_FALSE(executor_->primed_for_testing());
  // A round now emits its priming token too, and needs room for it.
  EXPECT_EQ(decode(round_tokens), 1);
  EXPECT_EQ(Stats().mtp_rounds(), rounds + 1);
  EXPECT_EQ(decode(round_tokens + 1), round_tokens + 1);
  EXPECT_EQ(Stats().mtp_rounds(), rounds + 2);

  // Responses of every short length, as a session generates them: each step
  // is told what is left, and none overshoots it.
  for (int length = 1; length <= round_tokens + 2; ++length) {
    int left = length;
    while (left > 0) {
      const int emitted = decode(left);
      ASSERT_GE(emitted, 1);
      ASSERT_LE(emitted, left) << "Response of " << length << " tokens.";
      left -= emitted;
    }
  }
  EXPECT_GT(Stats().mtp_rounds(), rounds + 2);
  // The end of the context, where steps are plain too, was not what limited
  // them.
  EXPECT_LT(context_.size() + round_tokens + 1, kContextSize);
}

TEST_F(SpeculativeDrafterExecutorTest, ForwardsTheOtherCalls) {
  ASSERT_OK(Prefill({3, 1, 4}));

  EXPECT_THAT(executor_->GetVocabSize(), IsOkAndHolds(kVocabSize));
  EXPECT_EQ(executor_->GetEnvironment(), env_.get());
  EXPECT_OK(CheckSupportsDraftVerification(*executor_));
  ASSERT_OK_AND_ASSIGN(const ProcessedTokens* processed_tokens,
                       executor_->GetProcessedTokens());
  EXPECT_EQ(processed_tokens->TokenCount(), 3);
  ASSERT_OK_AND_ASSIGN(const RuntimeConfig runtime_config,
                       executor_->GetRuntimeConfig());
  ASSERT_TRUE(runtime_config.sampler_params.has_value());
  EXPECT_EQ(runtime_config.sampler_params->k(), GreedySamplerParams().k());
  ASSERT_OK_AND_ASSIGN(const RuntimeState runtime_state,
                       executor_->GetRuntimeState());
  EXPECT_EQ(runtime_state.current_step, 3);
}

// The class that declares the member function that `T` points to.
template <typename T>
struct ClassOf;
template <typename R, typename C, typename... Args>
struct ClassOf<R (C::*)(Args...)> {
  using Type = C;
};
template <typename R, typename C, typename... Args>
struct ClassOf<R (C::*)(Args...) const> {
  using Type = C;
};

// Fails to compile if the drafter executor inherits `name` instead of
// overriding it. For the virtual functions of the executor interface with one
// declaration; this cannot tell of a virtual function that the interface gains.
#define EXPECT_OVERRIDDEN(name)                                       \
  static_assert(                                                      \
      std::is_same_v<                                                 \
          ClassOf<decltype(&SpeculativeDrafterExecutor::name)>::Type, \
          SpeculativeDrafterExecutor>,                                \
      "The drafter executor must forward " #name ".")

EXPECT_OVERRIDDEN(DecodeLogits);
EXPECT_OVERRIDDEN(GetLlmExecutorProperties);
EXPECT_OVERRIDDEN(VerifyDraft);
EXPECT_OVERRIDDEN(ExecutorBackendName);
EXPECT_OVERRIDDEN(GetVocabSize);
EXPECT_OVERRIDDEN(GetCurrentStep);
EXPECT_OVERRIDDEN(SetCurrentStep);
EXPECT_OVERRIDDEN(GetExecutorSettings);
EXPECT_OVERRIDDEN(ValidateConfig);
EXPECT_OVERRIDDEN(UpdateExecutorSettings);
EXPECT_OVERRIDDEN(GetRuntimeConfig);
EXPECT_OVERRIDDEN(UpdateRuntimeConfig);
EXPECT_OVERRIDDEN(GetRuntimeState);
EXPECT_OVERRIDDEN(UpdateRuntimeState);
EXPECT_OVERRIDDEN(GetProcessedTokens);
EXPECT_OVERRIDDEN(GetEnvironment);
EXPECT_OVERRIDDEN(SetRunOptions);
EXPECT_OVERRIDDEN(FillVisionEmbeddings);
EXPECT_OVERRIDDEN(Reset);
EXPECT_OVERRIDDEN(CreateNewContext);
EXPECT_OVERRIDDEN(CloneContext);
EXPECT_OVERRIDDEN(SaveContext);
EXPECT_OVERRIDDEN(StartProfiling);
EXPECT_OVERRIDDEN(StopProfiling);
EXPECT_OVERRIDDEN(GetProfileSummary);
EXPECT_OVERRIDDEN(GetExecutorStats);
EXPECT_OVERRIDDEN(ResetExecutorStats);
EXPECT_OVERRIDDEN(GetCumulativeExecutorStats);

// The tests below run the executor over the stateful MTP drafter and the fake
// models of `stateful_mtp/testdata`, where the tests above run it over a
// scripted drafter: they check what the executor and a real drafter have to
// get right together.

// An executor over the fake base model with the stateful MTP drafter, and
// the drafter, which the executor owns.
struct StatefulExecutor {
  std::unique_ptr<FakeStatefulModelResources> resources;
  // The passes of the base model that the drafter's verifier started.
  int verifier_passes = 0;
  StatefulMtpDrafter* drafter = nullptr;
  std::unique_ptr<LlmExecutor> executor;
  SpeculativeDrafterExecutor* speculative = nullptr;

  // The tokens of `num_steps` decode steps that ask for speculative rounds.
  absl::StatusOr<std::vector<int>> Decode(int num_steps) {
    ExecutorDecodeParams params;
    params.SetSpeculativeDecodingConfig(
        SpeculativeDecodingConfig{.mode = SpeculativeDecodingMode::kOn});
    std::vector<int> tokens;
    for (int step = 0; step < num_steps; ++step) {
      ABSL_ASSIGN_OR_RETURN(auto step_tokens, executor->Decode(params));
      if (step_tokens.size() != 1 || step_tokens[0].empty()) {
        return absl::InternalError("Expected one non-empty candidate.");
      }
      tokens.insert(tokens.end(), step_tokens[0].begin(), step_tokens[0].end());
    }
    return tokens;
  }
};

// What a `StatefulExecutor` is created with: the files of the base model and
// of the drafter model, and the options of the drafter.
struct StatefulExecutorOptions {
  std::string base_file = "fake_base.tflite";
  std::string drafter_file = "fake_drafter_exact.tflite";
  StatefulMtpDrafterOptions drafter;
};

// Creates a `StatefulExecutor`. Heap-allocated: the drafter kind keeps
// pointers into it.
std::unique_ptr<StatefulExecutor> CreateStatefulExecutor(
    const StatefulExecutorOptions& options = {}) {
  auto stateful = std::make_unique<StatefulExecutor>();
  FakeStatefulModelBundle bundle;
  bundle.base_model_file = options.base_file;
  bundle.drafter_file = options.drafter_file;
  auto resources = FakeStatefulModelResources::Create(bundle);
  EXPECT_OK(resources);
  if (!resources.ok()) {
    return nullptr;
  }
  stateful->resources = std::move(*resources);
  SpeculativeDrafterKind kind =
      KindWithOptions(options.drafter, &stateful->drafter);
  // Counts the passes that the drafter starts on the base model.
  kind.create = [create = kind.create, counter = &stateful->verifier_passes](
                    const SpeculativeDrafterHost& host)
      -> absl::StatusOr<std::unique_ptr<SpeculativeDrafter>> {
    SpeculativeDrafterHost counted = host;
    counted.make_verify_pass_runner = [make = host.make_verify_pass_runner,
                                       counter] {
      return LlmLiteRtVerifier::PassRunner(
          [runner = make(), counter](
              absl::string_view signature_key,
              absl::flat_hash_map<absl::string_view, TensorBuffer>& inputs,
              absl::flat_hash_map<absl::string_view, TensorBuffer>&
                  outputs) mutable -> absl::Status {
            ++*counter;
            return runner(signature_key, inputs, outputs);
          });
    };
    return create(counted);
  };
  const std::vector<SpeculativeDrafterKind> kinds = {kind};
  auto executor = CreateSpeculativeDrafterExecutor(
      FakeExecutorSettings(SpeculativeDecodingMode::kOn, AllFakeSignatures()),
      *stateful->resources, kinds);
  EXPECT_OK(executor);
  if (!executor.ok()) {
    return nullptr;
  }
  stateful->executor = std::move(*executor);
  stateful->speculative =
      dynamic_cast<SpeculativeDrafterExecutor*>(stateful->executor.get());
  if (stateful->speculative == nullptr || stateful->drafter == nullptr) {
    ADD_FAILURE() << "Expected the executor of the stateful MTP drafter.";
    return nullptr;
  }
  return stateful;
}

// The executor comes with its drafter, and creating the two runs no model:
// no graph of the base model and none of the drafter. On a device, whatever
// budgets its memory at the first run of the base model finds the drafter in
// place, and nothing of the drafter that has run.
TEST(SpeculativeDrafterExecutorStatefulTest, CreatingTheExecutorRunsNoModel) {
  const std::unique_ptr<StatefulExecutor> stateful = CreateStatefulExecutor();
  ASSERT_NE(stateful, nullptr);

  // No prefill or decode graph of the stock executor.
  const ExecutorStats stats =
      stateful->executor->GetExecutorStats().value_or(ExecutorStats());
  EXPECT_EQ(stats.plain_steps(), 0);
  EXPECT_EQ(stats.mtp_rounds(), 0);
  EXPECT_THAT(stateful->executor->GetCurrentStep(), IsOkAndHolds(0));
  const SpeculativeDrafterExecutor::StepStats steps =
      stateful->speculative->step_stats();
  EXPECT_EQ(steps.decode_calls, 0);
  EXPECT_EQ(steps.priming_steps, 0);
  EXPECT_EQ(steps.rounds, 0);
  EXPECT_FALSE(stateful->speculative->primed_for_testing());
  // No verify pass of the base model, and no run of the drafter.
  EXPECT_EQ(stateful->verifier_passes, 0);
  EXPECT_EQ(stateful->drafter->timing_stats().prime_runs, 0);
  EXPECT_EQ(stateful->drafter->timing_stats().step_runs, 0);
  EXPECT_EQ(stateful->drafter->policy_stats().drafter_runs, 0);
  EXPECT_EQ(stateful->drafter->policy_stats().verify_passes, 0);
  EXPECT_THAT(stateful->drafter->slot_positions(), ::testing::Each(-1));

  // The same counters count the runs of the first rounds.
  const std::vector<int> prompt = PromptOfLength(5);
  ASSERT_OK(StartContext(*stateful->executor, prompt));
  ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens, stateful->Decode(3));
  EXPECT_EQ(tokens, ExpectedTokens(prompt, static_cast<int>(tokens.size())));
  EXPECT_GT(stateful->verifier_passes, 0);
  EXPECT_GT(stateful->drafter->policy_stats().drafter_runs, 0);
  EXPECT_GT(stateful->speculative->step_stats().rounds, 0);
  EXPECT_GT(stateful->executor->GetExecutorStats()
                .value_or(ExecutorStats())
                .mtp_rounds(),
            0);
}

// What a conversation does when it filters the channels of a reply: it saves
// the context before the reply, generates the reply in speculative rounds,
// restores the saved context, and prefills the filtered reply and then the
// next turn in its place. The drafter starts over from the restored context:
// it keeps nothing of the reply that was generated, is primed again, and the
// executor goes on as one that never generated that reply.
TEST(SpeculativeDrafterExecutorStatefulTest,
     RefillingAFilteredReplyStartsTheDrafterOver) {
  const std::vector<int> prompt = PromptOfLength(6);
  const std::vector<int> next_turn = {7, 8, 9};

  const std::unique_ptr<StatefulExecutor> stateful = CreateStatefulExecutor();
  ASSERT_NE(stateful, nullptr);
  ASSERT_OK(StartContext(*stateful->executor, prompt));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ProcessedContext> saved_context,
                       stateful->executor->SaveContext());
  ASSERT_OK_AND_ASSIGN(const std::vector<int> reply, stateful->Decode(6));
  ASSERT_EQ(reply, ExpectedTokens(prompt, static_cast<int>(reply.size())));
  ASSERT_GE(reply.size(), 6);
  ASSERT_TRUE(stateful->speculative->primed_for_testing());
  // The rounds left positions of the reply in the drafter's KV cache.
  ASSERT_THAT(
      stateful->drafter->slot_positions(),
      ::testing::Contains(::testing::Ge(static_cast<int>(prompt.size()))));

  ASSERT_OK(stateful->executor->RestoreContext(std::move(saved_context)));
  // Nothing of before the restore is left: no slot holds a position.
  EXPECT_FALSE(stateful->speculative->primed_for_testing());
  EXPECT_THAT(stateful->drafter->slot_positions(), ::testing::Each(-1));

  // The reply without some of its tokens, as a filter leaves it.
  std::vector<int> filtered_reply;
  for (size_t i = 0; i < reply.size(); ++i) {
    if (i % 3 != 1) {
      filtered_reply.push_back(reply[i]);
    }
  }
  ASSERT_LT(filtered_reply.size(), reply.size());
  const int64_t priming_steps =
      stateful->speculative->step_stats().priming_steps;
  ASSERT_OK(PrefillTokens(*stateful->executor, filtered_reply));
  ASSERT_OK(PrefillTokens(*stateful->executor, next_turn));
  ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens, stateful->Decode(4));
  // The first step after the refill primed the drafter again.
  EXPECT_EQ(stateful->speculative->step_stats().priming_steps,
            priming_steps + 1);

  // The tokens of the model after the context that was prefilled in the end.
  std::vector<int> context = prompt;
  context.insert(context.end(), filtered_reply.begin(), filtered_reply.end());
  context.insert(context.end(), next_turn.begin(), next_turn.end());
  EXPECT_EQ(tokens, ExpectedTokens(context, static_cast<int>(tokens.size())));

  // An executor that prefilled the same context and never generated the reply
  // gives the same tokens, and its drafter holds the same positions.
  const std::unique_ptr<StatefulExecutor> fresh = CreateStatefulExecutor();
  ASSERT_NE(fresh, nullptr);
  ASSERT_OK(StartContext(*fresh->executor, prompt));
  ASSERT_OK(PrefillTokens(*fresh->executor, filtered_reply));
  ASSERT_OK(PrefillTokens(*fresh->executor, next_turn));
  ASSERT_OK_AND_ASSIGN(const std::vector<int> fresh_tokens, fresh->Decode(4));
  EXPECT_EQ(tokens, fresh_tokens);
  EXPECT_THAT(stateful->drafter->slot_positions(),
              ::testing::ElementsAreArray(fresh->drafter->slot_positions()));
  // Every position that the drafter holds is one of the refilled context.
  EXPECT_THAT(stateful->drafter->slot_positions(),
              ::testing::Each(::testing::AnyOf(
                  -1, ::testing::Ge(static_cast<int>(prompt.size())))));
}

// Writes the fake base model without the per-row outputs of its verify
// signatures to a file of the test, and returns its path: a model whose
// recurrent states and position ring the verifier has nothing but checkpoint
// and replay to roll back with.
std::string WriteFakeBaseWithoutPerRowOutputs() {
  std::ifstream in(FakeModelPath("fake_base.tflite"), std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
  ABSL_CHECK(!bytes.empty());
  const std::unique_ptr<tflite::ModelT> model =
      tflite::UnPackModel(bytes.data());
  int num_removed = 0;
  for (const auto& signature : model->signature_defs) {
    std::vector<int32_t>& subgraph_outputs =
        model->subgraphs[signature->subgraph_index]->outputs;
    auto& outputs = signature->outputs;
    for (auto output = outputs.begin(); output != outputs.end();) {
      if (!absl::StartsWith((*output)->name, "kv_cache_vstep")) {
        ++output;
        continue;
      }
      const int32_t tensor = static_cast<int32_t>((*output)->tensor_index);
      subgraph_outputs.erase(
          std::remove(subgraph_outputs.begin(), subgraph_outputs.end(), tensor),
          subgraph_outputs.end());
      output = outputs.erase(output);
      ++num_removed;
    }
  }
  ABSL_CHECK_GT(num_removed, 0);
  flatbuffers::FlatBufferBuilder builder;
  tflite::FinishModelBuffer(builder, tflite::Model::Pack(builder, model.get()));
  const std::string path = (std::filesystem::path(::testing::TempDir()) /
                            "fake_base_without_per_row_outputs.tflite")
                               .string();
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),
            static_cast<std::streamsize>(builder.GetSize()));
  out.close();
  ABSL_CHECK(out.good());
  return path;
}

// A base model whose verify signatures have no per-row outputs: the drafter's
// verifier rolls the states back by checkpoint and replay, with the runner of
// the stock executor and the windowed per-layer embeddings of the fake model.
// The executor emits the tokens of plain decoding whatever the drafter gets
// wrong, and no round is cut short at the end of a micro-block: the replay
// restores the position ring too.
TEST(SpeculativeDrafterExecutorStatefulTest, IsExactWithoutPerRowOutputs) {
  const std::string base_file = WriteFakeBaseWithoutPerRowOutputs();
  for (const bool exact_drafter : {true, false}) {
    for (const int drafts : {1, 3}) {
      SCOPED_TRACE(::testing::Message() << (exact_drafter ? "exact" : "partial")
                                        << " drafter, " << drafts << " drafts");
      StatefulExecutorOptions options;
      options.base_file = base_file;
      options.drafter_file = exact_drafter ? "fake_drafter_exact.tflite"
                                           : "fake_drafter_partial.tflite";
      options.drafter.requested_draft_tokens = drafts;
      const std::unique_ptr<StatefulExecutor> stateful =
          CreateStatefulExecutor(options);
      ASSERT_NE(stateful, nullptr);

      for (const int prompt_length : {1, 4, 7}) {
        const std::vector<int> prompt = PromptOfLength(prompt_length);
        ASSERT_OK_AND_ASSIGN(
            const std::vector<int> tokens,
            GenerateTokens(*stateful->executor, prompt, /*num_tokens=*/30));
        EXPECT_EQ(tokens, ExpectedTokens(prompt, 30))
            << "Prompt of " << prompt_length << " tokens.";
      }

      // Every round drafted as many tokens as it may: with per-row outputs
      // of everything but the position ring, the micro-block guard would
      // have cut some of them short.
      const StatefulMtpDrafter::PolicyStats& policy =
          stateful->drafter->policy_stats();
      ASSERT_THAT(policy.rounds_by_drafts, SizeIs(drafts + 1));
      EXPECT_GT(policy.rounds, 0);
      EXPECT_EQ(policy.rounds_by_drafts[drafts], policy.rounds);
      EXPECT_EQ(stateful->speculative->guard_plain_steps_for_testing(), 0);
      // The drafter that gets tokens wrong made the verifier roll back.
      if (!exact_drafter) {
        EXPECT_GT(stateful->drafter->timing_stats().rollbacks, 0);
      }
    }
  }
}

}  // namespace
}  // namespace litert::lm::nvidia
