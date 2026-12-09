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

#include "runtime/core/tasks.h"

#include <atomic>
#include <cmath>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_expected.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/constrained_decoding/no_repeat_ngram_config.h"
#include "runtime/components/constrained_decoding/repetition_penalty_config.h"
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler.h"
#include "runtime/components/sampling_uniforms.h"
#include "runtime/components/stop_token_detector.h"
#include "runtime/components/top_p_cpu_sampler.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/fake_llm_executor.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/framework/threadpool.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/status_macros.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "support/tokenizer/sentencepiece_tokenizer.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {
namespace {

using ::litert::support::SentencePieceTokenizer;
using ::litert::support::Tokenizer;
using ::litert::support::TokenizerType;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FloatNear;
using ::testing::HasSubstr;
using ::testing::Optional;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

constexpr char kTestdataDir[] =
    "litert_lm/runtime/components/testdata/";

class BytePairEncodingTokenizer : public Tokenizer {
 public:
  MOCK_METHOD(absl::StatusOr<std::vector<int>>, TextToTokenIds,
              (absl::string_view text), (override));
  MOCK_METHOD(absl::StatusOr<std::string>, TokenIdsToText,
              (absl::Span<const int> token_ids, bool skip_special_tokens),
              (override));
  MOCK_METHOD(absl::StatusOr<int>, TokenToId, (absl::string_view token),
              (override));
  MOCK_METHOD(TokenizerType, GetTokenizerType, (), (const, override));
  MOCK_METHOD(std::vector<std::string>, GetTokens, (), (const, override));
  MOCK_METHOD(int, GetVocabSize, (), (const, override));
};

absl::AnyInvocable<void(absl::StatusOr<Responses>)> CreateTestCallback(
    std::vector<std::string>& responses_ref, absl::Status& status_ref,
    bool& done_ref, bool delay_on_next = false) {
  return [&responses_ref, &status_ref, &done_ref,
          delay_on_next](absl::StatusOr<Responses> responses) mutable {
    // If the responses is not ok, the error status is returned.
    if (!responses.ok()) {
      status_ref = std::move(responses.status());
      done_ref = true;
      return;
    }
    // If the responses is done, the done reference is set to true.
    if (responses->GetTaskState() == TaskState::kDone ||
        responses->GetTaskState() == TaskState::kMaxNumTokensReached) {
      if (responses->GetTaskState() == TaskState::kMaxNumTokensReached) {
        status_ref = absl::InternalError(
            "Maximum kv-cache size reached. Please exit and re-start.");
      }
      EXPECT_FALSE(done_ref);
      done_ref = true;
      return;
    }
    // Accumulate the responses.
    for (int i = 0; i < responses->GetTexts().size(); ++i) {
      responses_ref[i] += responses->GetTexts()[i];
    }
    if (delay_on_next) {
      absl::SleepFor(absl::Milliseconds(50));
    }
  };
}

class TasksTest : public testing::Test {
 protected:
  void SetUp() override {
    auto tokenizer = SentencePieceTokenizer::CreateFromFile(
        (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
         "sentencepiece.model")
            .string());
    ASSERT_OK(tokenizer);
    tokenizer_ = std::move(*tokenizer);

    auto gemma3_tokenizer = SentencePieceTokenizer::CreateFromFile(
        (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
         "gemma3_sentencepiece.model")
            .string());
    ASSERT_OK(gemma3_tokenizer);
    gemma3_tokenizer_ = std::move(*gemma3_tokenizer);

    // The prefill tokens are the expected tokens that will be passed in at each
    // time the Tasks::Prefill function is called. The values are the token ids
    // of the input prompt "Hello World!" prepended with the bos token id (2).
    std::vector<std::vector<int>> prefill_tokens = {
        {2, 90, 547, 58, 735, 210, 466, 2294}};
    // The decode tokens are the expected tokens that will be returned by the
    // Decode function. The values are the token ids of the output response
    // "How's it going?" followed by the stop token id (2294).
    std::vector<std::vector<int>> decode_tokens = {{224}, {24}, {8},    {66},
                                                   {246}, {18}, {2295}, {2294}};

    executor_ = std::make_unique<FakeLlmExecutor>(
        tokenizer_->GetVocabSize(), prefill_tokens, decode_tokens);
  }

  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<Tokenizer> gemma3_tokenizer_;
  std::unique_ptr<FakeLlmExecutor> executor_;
  // The session's random state, which the tasks draw from.
  RandomState random_state_;
};

TEST_F(TasksTest, PrefillTooLong) {
  const std::string prompt = "Hello World!";
  // Set the max number of tokens to 3.
  executor_->GetMutableExecutorSettings().value()->SetMaxNumTokens(3);
  std::optional<BenchmarkInfo> benchmark_info;

  ASSERT_OK_AND_ASSIGN(std::vector<int> token_ids,
                       tokenizer_->TextToTokenIds(prompt));
  // Prepend the bos token id.
  token_ids.insert(token_ids.begin(), 2);
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);

  auto task_responses = Tasks::Prefill(*executor_, inputs,
                                       /*wait_for_completion=*/true,
                                       benchmark_info, random_state_);

  EXPECT_THAT(task_responses, StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(IsContextLimitReachedError(task_responses.status()));
}

TEST_F(TasksTest, PrefillExceedsRemainingContext) {
  const std::string prompt = "Hello World!";
  std::optional<BenchmarkInfo> benchmark_info;

  ASSERT_OK_AND_ASSIGN(std::vector<int> token_ids,
                       tokenizer_->TextToTokenIds(prompt));
  // Prepend the bos token id.
  token_ids.insert(token_ids.begin(), 2);
  // The input alone fits, but not together with the tokens already in the
  // context (e.g. from previous turns).
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       executor_->GetExecutorSettings());
  executor_settings.SetMaxNumTokens(token_ids.size() + 4);
  ASSERT_OK(executor_->UpdateExecutorSettings(executor_settings));
  ASSERT_OK(executor_->SetCurrentStep(5));
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);

  auto task_responses = Tasks::Prefill(*executor_, inputs,
                                       /*wait_for_completion=*/true,
                                       benchmark_info, random_state_);

  EXPECT_THAT(task_responses, StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(IsContextLimitReachedError(task_responses.status()));
  // The prefill must not have reached the executor.
  ASSERT_OK_AND_ASSIGN(int current_step, executor_->GetCurrentStep());
  EXPECT_EQ(current_step, 5);
}

TEST_F(TasksTest, PrefillFillingRemainingContextFails) {
  const std::string prompt = "Hello World!";
  std::optional<BenchmarkInfo> benchmark_info;

  ASSERT_OK_AND_ASSIGN(std::vector<int> token_ids,
                       tokenizer_->TextToTokenIds(prompt));
  // Prepend the bos token id.
  token_ids.insert(token_ids.begin(), 2);
  // The input exactly fills the space left in the context, so no room would be
  // left for the decode that follows.
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       executor_->GetExecutorSettings());
  executor_settings.SetMaxNumTokens(5 + token_ids.size());
  ASSERT_OK(executor_->UpdateExecutorSettings(executor_settings));
  ASSERT_OK(executor_->SetCurrentStep(5));
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);

  auto task_responses = Tasks::Prefill(*executor_, inputs,
                                       /*wait_for_completion=*/true,
                                       benchmark_info, random_state_);

  EXPECT_THAT(task_responses, StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(IsContextLimitReachedError(task_responses.status()));
  // The prefill must not have reached the executor.
  ASSERT_OK_AND_ASSIGN(int current_step, executor_->GetCurrentStep());
  EXPECT_EQ(current_step, 5);
}

TEST_F(TasksTest, PrefillLeavingOneTokenForDecodeSucceeds) {
  const std::string prompt = "Hello World!";
  std::optional<BenchmarkInfo> benchmark_info;

  ASSERT_OK_AND_ASSIGN(std::vector<int> token_ids,
                       tokenizer_->TextToTokenIds(prompt));
  // Prepend the bos token id.
  token_ids.insert(token_ids.begin(), 2);
  // After the input, one token is left in the context for the decode.
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       executor_->GetExecutorSettings());
  executor_settings.SetMaxNumTokens(5 + token_ids.size() + 1);
  ASSERT_OK(executor_->UpdateExecutorSettings(executor_settings));
  ASSERT_OK(executor_->SetCurrentStep(5));
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);

  ASSERT_OK_AND_ASSIGN(auto task_response,
                       Tasks::Prefill(*executor_, inputs,
                                      /*wait_for_completion=*/true,
                                      benchmark_info, random_state_));

  EXPECT_EQ(task_response.GetTaskState(), TaskState::kDone);
  ASSERT_OK_AND_ASSIGN(int current_step, executor_->GetCurrentStep());
  EXPECT_EQ(current_step, 5 + static_cast<int>(token_ids.size()));
}

TEST_F(TasksTest, PrefillSucceed) {
  const std::string prompt = "Hello World!";
  std::optional<BenchmarkInfo> benchmark_info;

  ASSERT_OK_AND_ASSIGN(std::vector<int> token_ids,
                       tokenizer_->TextToTokenIds(prompt));
  // Prepend the bos token id.
  token_ids.insert(token_ids.begin(), 2);
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);

  ASSERT_OK_AND_ASSIGN(auto task_response,
                       Tasks::Prefill(*executor_, inputs,
                                      /*wait_for_completion=*/true,
                                      benchmark_info, random_state_));

  EXPECT_EQ(task_response.GetTaskState(), TaskState::kDone);
}

TEST_F(TasksTest, PrefillWithBenchmarkReportsMaxNumTokens) {
  ASSERT_OK_AND_ASSIGN(auto* executor_settings,
                       executor_->GetMutableExecutorSettings());
  executor_settings->SetMaxNumTokens(512);
  std::optional<BenchmarkInfo> benchmark_info(std::in_place,
                                              proto::BenchmarkParams());
  EXPECT_EQ(benchmark_info->GetMaxNumTokens(), 0);

  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  EXPECT_EQ(benchmark_info->GetMaxNumTokens(), 512);
}

TEST_F(TasksTest, DecodeSucceed) {
  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor_, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info,
                    /*sampler=*/nullptr, random_state_,
                    RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
                    /*callback=*/callback, /*cancelled=*/nullptr));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
  // The response is " How's it going?" since "!" is the stop token which is
  // not included in the response.
  EXPECT_EQ(task_responses.GetTexts().size(), 1);
  EXPECT_EQ(task_responses.GetTexts()[0], "How's it going?");
  EXPECT_EQ(task_responses.GetTokenIds().size(), 1);
  EXPECT_THAT(task_responses.GetTokenIds()[0],
              ElementsAre(224, 24, 8, 66, 246, 18, 2295));
}

// A fake executor that records the bound on the tokens the loop takes that
// each decode step receives.
class BoundFakeLlmExecutor : public FakeLlmExecutor {
 public:
  using FakeLlmExecutor::FakeLlmExecutor;

  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      const ExecutorDecodeParams& decode_params) override {
    bounds_.push_back(decode_params.GetMaxNumTokensToEmit().value_or(-1));
    return FakeLlmExecutor::Decode(decode_params);
  }

  std::vector<int> bounds_;
};

TEST_F(TasksTest, DecodeTellsEachStepTheTokensLeft) {
  std::vector<std::vector<int>> prefill_tokens = {
      {2, 90, 547, 58, 735, 210, 466, 2294}};
  std::vector<std::vector<int>> decode_tokens = {{224}, {24}, {8},    {66},
                                                 {246}, {18}, {2295}, {2294}};
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  // The output limit (4), then the context's (11 holds 8 prefilled and 3
  // decoded): the tokens left before each step.
  for (const auto& [max_num_tokens, max_output_tokens, bounds] :
       std::vector<std::tuple<int, int, std::vector<int>>>{
           {512, 4, {4, 3, 2, 1}}, {11, 100, {3, 2, 1}}}) {
    BoundFakeLlmExecutor executor(tokenizer_->GetVocabSize(), prefill_tokens,
                                  decode_tokens);
    executor.GetMutableExecutorSettings().value()->SetMaxNumTokens(
        max_num_tokens);
    std::optional<BenchmarkInfo> benchmark_info;
    ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                         tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
    ExecutorInputs inputs(ExecutorTextData(std::move(token_ids_buffer)),
                          std::nullopt, std::nullopt);
    ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                             benchmark_info, random_state_));
    StopTokenDetector stop_token_detector(/*batch_size=*/1);
    ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;
    ASSERT_OK(Tasks::Decode(
        executor, *tokenizer_, stop_token_detector, /*num_output_candidates=*/1,
        benchmark_info, /*sampler=*/nullptr, random_state_,
        RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
        SuppressTokensConfig::Default(), /*constraint=*/nullptr,
        /*decoded_ids=*/std::nullopt, callback, /*cancelled=*/nullptr,
        max_output_tokens));
    EXPECT_EQ(executor.bounds_, bounds) << max_num_tokens;
  }
}

// A fake executor that reports executor stats and counts stat resets.
class StatsFakeLlmExecutor : public FakeLlmExecutor {
 public:
  using FakeLlmExecutor::FakeLlmExecutor;

  std::optional<ExecutorStats> GetExecutorStats() const override {
    return stats_;
  }
  void ResetExecutorStats() override {
    ++num_resets_;
    stats_ = ExecutorStats{.module_name = std::string(kLlmModuleName)};
    stats_.AccumulatePlainStep(absl::Milliseconds(10));
  }

  ExecutorStats stats_{.module_name = "stale"};
  int num_resets_ = 0;
};

TEST_F(TasksTest, DecodeWithBenchmarkResetsAndReportsExecutorStats) {
  StatsFakeLlmExecutor executor(
      tokenizer_->GetVocabSize(),
      {{2, 90, 547, 58, 735, 210, 466, 2294}, {2, 90}},
      {{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}, {224}, {2294}});
  std::optional<BenchmarkInfo> benchmark_info(std::in_place,
                                              proto::BenchmarkParams());
  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));

  const auto run_turn = [&](const std::vector<int>& prefill_token_ids) {
    ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                         tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
    ExecutorTextData text_data(std::move(token_ids_buffer));
    ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
    ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                             benchmark_info, random_state_));
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;
    ASSERT_OK(Tasks::Decode(
        executor, *tokenizer_, stop_token_detector, kNumOutputCandidates,
        benchmark_info,
        /*sampler=*/nullptr, random_state_, RepetitionPenaltyConfig::Default(),
        NoRepeatNgramConfig::Default(), SuppressTokensConfig::Default(),
        /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
        /*callback=*/callback, /*cancelled=*/nullptr));
  };

  run_turn({2, 90, 547, 58, 735, 210, 466, 2294});
  // The stale stats from before the first decode turn are discarded.
  EXPECT_EQ(executor.num_resets_, 1);
  ASSERT_TRUE(benchmark_info->GetExecutorStats().has_value());
  EXPECT_EQ(benchmark_info->GetExecutorStats()->module_name, kLlmModuleName);
  EXPECT_EQ(benchmark_info->GetExecutorStats()->plain_steps(), 1);

  // Later turns keep accumulating: no reset, and the latest stats are copied.
  executor.stats_.AccumulatePlainStep(absl::Milliseconds(10));
  run_turn({2, 90});
  EXPECT_EQ(executor.num_resets_, 1);
  ASSERT_TRUE(benchmark_info->GetExecutorStats().has_value());
  EXPECT_EQ(benchmark_info->GetExecutorStats()->plain_steps(), 2);
}

TEST_F(TasksTest, DecodeWithBenchmarkRecordsInitToFirstTokenOnce) {
  StatsFakeLlmExecutor executor(
      tokenizer_->GetVocabSize(),
      {{2, 90, 547, 58, 735, 210, 466, 2294}, {2, 90}},
      {{224}, {24}, {2294}, {224}, {2294}});
  std::optional<BenchmarkInfo> benchmark_info(std::in_place,
                                              proto::BenchmarkParams());
  ASSERT_OK(
      benchmark_info->TimeInitPhaseStart(BenchmarkInfo::InitPhase::kTotal));
  ASSERT_OK(benchmark_info->TimeInitPhaseEnd(BenchmarkInfo::InitPhase::kTotal));
  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));

  const auto run_turn = [&](const std::vector<int>& prefill_token_ids) {
    ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                         tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
    ExecutorTextData text_data(std::move(token_ids_buffer));
    ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
    ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                             benchmark_info, random_state_));
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;
    ASSERT_OK(Tasks::Decode(
        executor, *tokenizer_, stop_token_detector, kNumOutputCandidates,
        benchmark_info,
        /*sampler=*/nullptr, random_state_, RepetitionPenaltyConfig::Default(),
        NoRepeatNgramConfig::Default(), SuppressTokensConfig::Default(),
        /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
        /*callback=*/callback, /*cancelled=*/nullptr));
  };

  run_turn({2, 90, 547, 58, 735, 210, 466, 2294});
  const absl::Duration first_recorded =
      benchmark_info->GetInitToFirstTokenTime();
  EXPECT_GT(first_recorded, absl::ZeroDuration());

  // Subsequent decode turns must preserve the first-turn measurement.
  run_turn({2, 90});
  EXPECT_EQ(benchmark_info->GetInitToFirstTokenTime(), first_recorded);
}

TEST_F(TasksTest, DecodeCancelledWithBenchmarkReportsExecutorStats) {
  StatsFakeLlmExecutor executor(tokenizer_->GetVocabSize(),
                                {{2, 90, 547, 58, 735, 210, 466, 2294}},
                                {{224}, {2294}});
  std::optional<BenchmarkInfo> benchmark_info(std::in_place,
                                              proto::BenchmarkParams());

  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;
  // Cancel before the first step so that the decode loop takes the
  // cancellation path deterministically.
  std::atomic<bool> cancelled = true;
  EXPECT_THAT(
      Tasks::Decode(executor, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info,
                    /*sampler=*/nullptr, random_state_,
                    RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
                    /*callback=*/callback, &cancelled),
      testing::status::StatusIs(absl::StatusCode::kCancelled));

  EXPECT_EQ(executor.num_resets_, 1);
  ASSERT_TRUE(benchmark_info->GetExecutorStats().has_value());
  EXPECT_EQ(benchmark_info->GetExecutorStats()->module_name, kLlmModuleName);
  EXPECT_EQ(benchmark_info->GetExecutorStats()->plain_steps(), 1);
}

TEST_F(TasksTest, DecodeWithoutBenchmarkDoesNotResetExecutorStats) {
  StatsFakeLlmExecutor executor(
      tokenizer_->GetVocabSize(), {{2, 90, 547, 58, 735, 210, 466, 2294}},
      {{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  std::optional<BenchmarkInfo> benchmark_info;

  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;
  ASSERT_OK(Tasks::Decode(
      executor, *tokenizer_, stop_token_detector, kNumOutputCandidates,
      benchmark_info,
      /*sampler=*/nullptr, random_state_, RepetitionPenaltyConfig::Default(),
      NoRepeatNgramConfig::Default(), SuppressTokensConfig::Default(),
      /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
      /*callback=*/callback, /*cancelled=*/nullptr));

  EXPECT_EQ(executor.num_resets_, 0);
}

TEST_F(TasksTest, DecodeForwardsSpeculativeDecodingMode) {
  std::optional<BenchmarkInfo> benchmark_info;
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK(Tasks::Decode(
      *executor_, *tokenizer_, stop_token_detector, kNumOutputCandidates,
      benchmark_info,
      /*sampler=*/nullptr, random_state_, RepetitionPenaltyConfig::Default(),
      NoRepeatNgramConfig::Default(), SuppressTokensConfig::Default(),
      /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
      /*callback=*/callback, /*cancelled=*/nullptr,
      /*max_output_tokens=*/std::numeric_limits<int>::max(),
      /*thinking_token_budget=*/std::nullopt,
      /*thinking_end_token_ids=*/{}, /*thinking_start_token_ids=*/{},
      /*speculative_decoding_config=*/
      {.mode = SpeculativeDecodingMode::kAdaptive}));
  EXPECT_EQ(executor_->last_decode_speculative_decoding_config().mode,
            SpeculativeDecodingMode::kAdaptive);
  // Lenience defaults to unset (exact acceptance).
  EXPECT_FALSE(executor_->last_decode_speculative_decoding_config()
                   .lenience.has_value());
}

TEST_F(TasksTest, DecodeForwardsSpeculativeLenience) {
  std::optional<BenchmarkInfo> benchmark_info;
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK(Tasks::Decode(
      *executor_, *tokenizer_, stop_token_detector, kNumOutputCandidates,
      benchmark_info,
      /*sampler=*/nullptr, random_state_, RepetitionPenaltyConfig::Default(),
      NoRepeatNgramConfig::Default(), SuppressTokensConfig::Default(),
      /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
      /*callback=*/callback, /*cancelled=*/nullptr,
      /*max_output_tokens=*/std::numeric_limits<int>::max(),
      /*thinking_token_budget=*/std::nullopt,
      /*thinking_end_token_ids=*/{}, /*thinking_start_token_ids=*/{},
      /*speculative_decoding_config=*/
      {.mode = SpeculativeDecodingMode::kOn, .lenience = 0.25f}));
  EXPECT_EQ(executor_->last_decode_speculative_decoding_config().lenience,
            0.25f);
}

TEST_F(TasksTest, DecodeWithCancellation) {
  std::optional<BenchmarkInfo> benchmark_info;

  // Create local CancelableFakeLlmExecutor
  std::vector<std::vector<int>> prefill_tokens = {
      {2, 90, 547, 58, 735, 210, 466, 2294}};
  std::vector<std::vector<int>> decode_tokens = {{224}, {24}, {8},    {66},
                                                 {246}, {18}, {2295}, {2294}};
  DiffusionLlmFakeLlmExecutor executor(tokenizer_->GetVocabSize(),
                                       prefill_tokens, decode_tokens);

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  auto prefill_responses =
      Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                     benchmark_info, random_state_);
  EXPECT_OK(prefill_responses);

  // Set the delay on the cancelable executor
  executor.SetMockDecodeDelay(absl::Milliseconds(1000));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  EXPECT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  std::atomic<bool> cancelled = false;

  ThreadPool pool("test_pool", 1);
  absl::StatusOr<Responses> task_responses;

  ASSERT_OK(pool.Schedule([&]() {
    task_responses = Tasks::Decode(
        executor, *tokenizer_, stop_token_detector, kNumOutputCandidates,
        benchmark_info,
        /*sampler=*/nullptr, random_state_, RepetitionPenaltyConfig::Default(),
        NoRepeatNgramConfig::Default(), SuppressTokensConfig::Default(),
        /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
        /*callback=*/callback, &cancelled);
  }));

  // Wait until the executor actually enters the Decode method
  while (!executor.HasDecodeStarted()) {
    absl::SleepFor(absl::Milliseconds(1));
  }

  // Cancel the decoding process.
  cancelled = true;

  EXPECT_OK(pool.WaitUntilDone(absl::Seconds(5)));
  EXPECT_THAT(task_responses,
              testing::status::StatusIs(
                  absl::StatusCode::kCancelled,
                  testing::HasSubstr("Fake executor cancelled during delay")));
}

TEST_F(TasksTest, DecodeWithTwoStopTokens) {
  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2295, 2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto responses,
      Tasks::Decode(*executor_, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info, /*sampler=*/nullptr,
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
                    /*callback=*/callback, /*cancelled=*/nullptr));
  // The response is " How's it going" since "?!" is the stop token which is
  // not included in the response.
  EXPECT_EQ(responses.GetTexts().size(), 1);
  EXPECT_EQ(responses.GetTexts()[0], "How's it going");
}

// A fake executor whose `Decode()` emits several tokens per call, as a
// speculative decoding round does. `decode_steps[i]` holds the tokens of the
// i-th call, and the current step advances by their number.
class MultiTokenFakeLlmExecutor : public FakeLlmExecutor {
 public:
  MultiTokenFakeLlmExecutor(int vocab_size,
                            const std::vector<std::vector<int>>& prefill_tokens,
                            std::vector<std::vector<int>> decode_steps)
      : FakeLlmExecutor(vocab_size, prefill_tokens,
                        /*decode_tokens_set=*/{{0}}),
        decode_steps_(std::move(decode_steps)) {}

  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      const ExecutorDecodeParams& decode_params) override {
    if (num_decode_calls_ >= decode_steps_.size()) {
      return absl::InvalidArgumentError("Unexpected decode call.");
    }
    const std::vector<int>& tokens = decode_steps_[num_decode_calls_++];
    ABSL_ASSIGN_OR_RETURN(int current_step, GetCurrentStep());
    ABSL_RETURN_IF_ERROR(FakeLlmExecutor::SetCurrentStep(
        current_step + static_cast<int>(tokens.size())));
    return std::vector<std::vector<int>>{tokens};
  }

  absl::Status SetCurrentStep(int current_step) override {
    ++num_set_current_step_calls_;
    return FakeLlmExecutor::SetCurrentStep(current_step);
  }

  int num_decode_calls() const { return num_decode_calls_; }
  int num_set_current_step_calls() const { return num_set_current_step_calls_; }

 private:
  std::vector<std::vector<int>> decode_steps_;
  int num_decode_calls_ = 0;
  int num_set_current_step_calls_ = 0;
};

// Prefills `prefill_token_ids`, then decodes one candidate until
// `stop_token_detector` stops.
absl::StatusOr<Responses> PrefillAndDecode(
    LlmExecutor& executor, Tokenizer& tokenizer,
    const std::vector<int>& prefill_token_ids,
    const StopTokenDetector& stop_token_detector) {
  std::optional<BenchmarkInfo> benchmark_info;
  RandomState random_state;
  ABSL_ASSIGN_OR_RETURN(auto token_ids_buffer,
                        tokenizer.TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorInputs inputs(ExecutorTextData(std::move(token_ids_buffer)),
                        std::nullopt, std::nullopt);
  ABSL_RETURN_IF_ERROR(Tasks::Prefill(executor, inputs,
                                      /*wait_for_completion=*/false,
                                      benchmark_info, random_state)
                           .status());
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;
  return Tasks::Decode(
      executor, tokenizer, stop_token_detector, /*num_output_candidates=*/1,
      benchmark_info, /*sampler=*/nullptr, random_state,
      RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
      SuppressTokensConfig::Default(), /*constraint=*/nullptr,
      /*decoded_ids=*/std::nullopt, callback, /*cancelled=*/nullptr);
}

TEST_F(TasksTest, DecodeMultiTokenStepsLeaveStopTokenPending) {
  const std::vector<int> prefill_token_ids = {2,   90,  547, 58,
                                              735, 210, 466, 2294};
  struct TestCase {
    std::string name;
    std::vector<int> stop_sequence;
    std::vector<std::vector<int>> decode_steps;
    std::vector<int> expected_token_ids;
    // Decoded tokens left in the context, up to and including the stop
    // sequence: the same as if every token was decoded in its own step.
    int expected_num_decoded_tokens;
  };
  const std::vector<TestCase> test_cases = {
      {"StopInMiddleOfStep",
       {2294},
       {{224, 24, 8}, {66, 2294, 246, 18}},
       {224, 24, 8, 66},
       5},
      {"StopAtStartOfStep", {2294}, {{224}, {2294, 24, 8}}, {224}, 2},
      {"StopAtEndOfStep", {2294}, {{224, 24}, {8, 2294}}, {224, 24, 8}, 4},
      {"StopSequenceAcrossSteps",
       {2295, 2294},
       {{224, 2295}, {2294, 18, 246}},
       {224},
       3},
  };
  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.name);
    MultiTokenFakeLlmExecutor executor(tokenizer_->GetVocabSize(),
                                       {prefill_token_ids},
                                       test_case.decode_steps);
    StopTokenDetector stop_token_detector(/*batch_size=*/1);
    ASSERT_OK(
        stop_token_detector.AddStopTokenSequence(test_case.stop_sequence));

    ASSERT_OK_AND_ASSIGN(
        Responses responses,
        PrefillAndDecode(executor, *tokenizer_, prefill_token_ids,
                         stop_token_detector));

    EXPECT_EQ(responses.GetTaskState(), TaskState::kDone);
    ASSERT_EQ(responses.GetTokenIds().size(), 1);
    EXPECT_THAT(responses.GetTokenIds()[0],
                ElementsAreArray(test_case.expected_token_ids));
    ASSERT_OK_AND_ASSIGN(int current_step, executor.GetCurrentStep());
    EXPECT_EQ(current_step,
              prefill_token_ids.size() + test_case.expected_num_decoded_tokens);
  }
}

TEST_F(TasksTest, DecodeMultiTokenStepEndsLikeSingleTokenSteps) {
  const std::vector<int> prefill_token_ids = {2,   90,  547, 58,
                                              735, 210, 466, 2294};
  StopTokenDetector stop_token_detector(/*batch_size=*/1);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  MultiTokenFakeLlmExecutor multi_token_executor(
      tokenizer_->GetVocabSize(), {prefill_token_ids},
      {{224, 24, 8}, {66, 2294, 246, 18}});
  FakeLlmExecutor single_token_executor(tokenizer_->GetVocabSize(),
                                        {prefill_token_ids},
                                        {{224}, {24}, {8}, {66}, {2294}});

  ASSERT_OK_AND_ASSIGN(
      Responses multi_token_responses,
      PrefillAndDecode(multi_token_executor, *tokenizer_, prefill_token_ids,
                       stop_token_detector));
  ASSERT_OK_AND_ASSIGN(
      Responses single_token_responses,
      PrefillAndDecode(single_token_executor, *tokenizer_, prefill_token_ids,
                       stop_token_detector));

  EXPECT_EQ(multi_token_responses.GetTokenIds(),
            single_token_responses.GetTokenIds());
  EXPECT_EQ(multi_token_responses.GetTexts(),
            single_token_responses.GetTexts());
  ASSERT_OK_AND_ASSIGN(int multi_token_step,
                       multi_token_executor.GetCurrentStep());
  ASSERT_OK_AND_ASSIGN(int single_token_step,
                       single_token_executor.GetCurrentStep());
  EXPECT_EQ(multi_token_step, single_token_step);
}

class TasksMultiTokenDecodeTest : public TasksTest {
 protected:
  // The prompt "Hello World!" prepended with the bos token id (2).
  static constexpr int kNumPrefillTokens = 8;

  absl::StatusOr<Responses> PrefillAndDecode(
      MultiTokenFakeLlmExecutor& executor, int max_output_tokens,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)>& callback,
      std::optional<BenchmarkInfo>* benchmark_info = nullptr) {
    std::optional<BenchmarkInfo> local_benchmark_info;
    std::optional<BenchmarkInfo>& effective_benchmark_info =
        benchmark_info != nullptr ? *benchmark_info : local_benchmark_info;
    std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
    ABSL_ASSIGN_OR_RETURN(
        auto token_ids_buffer,
        tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
    ExecutorInputs inputs(ExecutorTextData(std::move(token_ids_buffer)),
                          std::nullopt, std::nullopt);
    ABSL_RETURN_IF_ERROR(Tasks::Prefill(executor, inputs,
                                        /*wait_for_completion=*/true,
                                        effective_benchmark_info, random_state_)
                             .status());

    StopTokenDetector stop_token_detector(/*batch_size=*/1);
    ABSL_RETURN_IF_ERROR(stop_token_detector.AddStopTokenSequence({2294}));
    return Tasks::Decode(
        executor, *tokenizer_, stop_token_detector,
        /*num_output_candidates=*/1, effective_benchmark_info,
        /*sampler=*/nullptr, random_state_, RepetitionPenaltyConfig::Default(),
        NoRepeatNgramConfig::Default(), SuppressTokensConfig::Default(),
        /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt, callback,
        /*cancelled=*/nullptr, max_output_tokens);
  }
};

TEST_F(TasksMultiTokenDecodeTest, MaxOutputTokensCapsTokensNotSteps) {
  // The second step would take the turn past the budget of 4 tokens.
  MultiTokenFakeLlmExecutor executor(tokenizer_->GetVocabSize(),
                                     {{2, 90, 547, 58, 735, 210, 466, 2294}},
                                     {{224, 24, 8}, {66, 246, 18}, {2295}});
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      Responses responses,
      PrefillAndDecode(executor, /*max_output_tokens=*/4, callback));

  EXPECT_EQ(responses.GetTaskState(), TaskState::kDone);
  EXPECT_EQ(executor.num_decode_calls(), 2);
  ASSERT_EQ(responses.GetTokenIds().size(), 1);
  EXPECT_THAT(responses.GetTokenIds()[0], ElementsAre(224, 24, 8, 66));
  // The dropped tokens are rolled back: the last emitted token is the
  // executor's last (pending) token.
  ASSERT_OK_AND_ASSIGN(int current_step, executor.GetCurrentStep());
  EXPECT_EQ(current_step, kNumPrefillTokens + 4);
}

TEST_F(TasksMultiTokenDecodeTest, MaxOutputTokensOnStepBoundaryDropsNothing) {
  MultiTokenFakeLlmExecutor executor(tokenizer_->GetVocabSize(),
                                     {{2, 90, 547, 58, 735, 210, 466, 2294}},
                                     {{224, 24, 8}, {66, 246, 18}, {2295}});
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      Responses responses,
      PrefillAndDecode(executor, /*max_output_tokens=*/6, callback));

  EXPECT_EQ(executor.num_decode_calls(), 2);
  ASSERT_EQ(responses.GetTokenIds().size(), 1);
  EXPECT_THAT(responses.GetTokenIds()[0], ElementsAre(224, 24, 8, 66, 246, 18));
  ASSERT_OK_AND_ASSIGN(int current_step, executor.GetCurrentStep());
  EXPECT_EQ(current_step, kNumPrefillTokens + 6);
}

TEST_F(TasksMultiTokenDecodeTest, MaxNumTokensCapsTokensNotSteps) {
  // The second step would take the context past its 12 tokens.
  MultiTokenFakeLlmExecutor executor(tokenizer_->GetVocabSize(),
                                     {{2, 90, 547, 58, 735, 210, 466, 2294}},
                                     {{224, 24, 8}, {66, 246, 18}, {2295}});
  constexpr int kMaxNumTokens = kNumPrefillTokens + 4;
  ASSERT_OK_AND_ASSIGN(auto* executor_settings,
                       executor.GetMutableExecutorSettings());
  executor_settings->SetMaxNumTokens(kMaxNumTokens);
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      Responses responses,
      PrefillAndDecode(executor,
                       /*max_output_tokens=*/std::numeric_limits<int>::max(),
                       callback));

  EXPECT_EQ(responses.GetTaskState(), TaskState::kMaxNumTokensReached);
  EXPECT_EQ(executor.num_decode_calls(), 2);
  ASSERT_EQ(responses.GetTokenIds().size(), 1);
  EXPECT_THAT(responses.GetTokenIds()[0], ElementsAre(224, 24, 8, 66));
  ASSERT_OK_AND_ASSIGN(int current_step, executor.GetCurrentStep());
  EXPECT_EQ(current_step, kMaxNumTokens);
}

TEST_F(TasksMultiTokenDecodeTest, StreamingChunksCarrySeveralTokens) {
  // With multi-token steps, a streaming chunk holds all the tokens that a step
  // emits, so callers must count tokens (`GetTokenIds()`), not chunks. The
  // tokens beyond `max_output_tokens` are never streamed.
  MultiTokenFakeLlmExecutor executor(tokenizer_->GetVocabSize(),
                                     {{2, 90, 547, 58, 735, 210, 466, 2294}},
                                     {{224, 24, 8}, {66, 246, 18}, {2295}});
  int num_chunks = 0;
  std::vector<int> streamed_token_ids;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      [&](absl::StatusOr<Responses> responses) {
        ASSERT_OK(responses);
        if (responses->GetTaskState() != TaskState::kProcessing) return;
        ++num_chunks;
        streamed_token_ids.insert(streamed_token_ids.end(),
                                  responses->GetTokenIds()[0].begin(),
                                  responses->GetTokenIds()[0].end());
      };

  ASSERT_OK(PrefillAndDecode(executor, /*max_output_tokens=*/4, callback));

  EXPECT_THAT(streamed_token_ids, ElementsAre(224, 24, 8, 66));
  EXPECT_LT(num_chunks, static_cast<int>(streamed_token_ids.size()));
}

TEST_F(TasksMultiTokenDecodeTest,
       BenchmarkWithDecodeTokenCountDoesNotRollBackOnStopToken) {
  // Multi-token rounds emit a stop token (2294) early and continue emitting
  // multi-token rounds to reach `num_decode_tokens = 6`.
  MultiTokenFakeLlmExecutor executor(tokenizer_->GetVocabSize(),
                                     {{2, 90, 547, 58, 735, 210, 466, 2294}},
                                     {{224, 2294, 8}, {66, 246, 18}});
  proto::BenchmarkParams benchmark_params;
  benchmark_params.set_num_decode_tokens(6);
  std::optional<BenchmarkInfo> benchmark_info(std::in_place, benchmark_params);
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      Responses responses,
      PrefillAndDecode(executor,
                       /*max_output_tokens=*/std::numeric_limits<int>::max(),
                       callback, &benchmark_info));

  EXPECT_EQ(responses.GetTaskState(), TaskState::kDone);
  EXPECT_EQ(executor.num_decode_calls(), 2);
  EXPECT_EQ(executor.num_set_current_step_calls(), 0);
  ASSERT_EQ(responses.GetTokenIds().size(), 1);
  EXPECT_THAT(responses.GetTokenIds()[0], ElementsAre(224));
  ASSERT_OK_AND_ASSIGN(int current_step, executor.GetCurrentStep());
  EXPECT_EQ(current_step, kNumPrefillTokens + 6);
  ASSERT_OK_AND_ASSIGN(BenchmarkTurnData decode_turn,
                       benchmark_info->GetDecodeTurn(0));
  EXPECT_EQ(decode_turn.num_tokens, 6);
}

TEST_F(TasksMultiTokenDecodeTest,
       BenchmarkWithZeroDecodeTokenCountStillStopsAndRollsBackOnStopToken) {
  MultiTokenFakeLlmExecutor executor(tokenizer_->GetVocabSize(),
                                     {{2, 90, 547, 58, 735, 210, 466, 2294}},
                                     {{224, 2294, 8}, {66, 246, 18}});
  proto::BenchmarkParams benchmark_params;
  benchmark_params.set_num_decode_tokens(0);
  std::optional<BenchmarkInfo> benchmark_info(std::in_place, benchmark_params);
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      Responses responses,
      PrefillAndDecode(executor,
                       /*max_output_tokens=*/std::numeric_limits<int>::max(),
                       callback, &benchmark_info));

  EXPECT_EQ(responses.GetTaskState(), TaskState::kDone);
  EXPECT_EQ(executor.num_decode_calls(), 1);
  EXPECT_EQ(executor.num_set_current_step_calls(), 1);
  ASSERT_EQ(responses.GetTokenIds().size(), 1);
  EXPECT_THAT(responses.GetTokenIds()[0], ElementsAre(224));
  ASSERT_OK_AND_ASSIGN(int current_step, executor.GetCurrentStep());
  EXPECT_EQ(current_step, kNumPrefillTokens + 2);
}

TEST_F(TasksMultiTokenDecodeTest,
       BenchmarkWithDecodeTokenCountStillRespectsMaxNumTokensAfterStopToken) {
  MultiTokenFakeLlmExecutor executor(tokenizer_->GetVocabSize(),
                                     {{2, 90, 547, 58, 735, 210, 466, 2294}},
                                     {{224, 2294, 8}, {66, 246, 18}});
  constexpr int kMaxNumTokens = kNumPrefillTokens + 4;
  ASSERT_OK_AND_ASSIGN(auto* executor_settings,
                       executor.GetMutableExecutorSettings());
  executor_settings->SetMaxNumTokens(kMaxNumTokens);
  proto::BenchmarkParams benchmark_params;
  benchmark_params.set_num_decode_tokens(10);
  std::optional<BenchmarkInfo> benchmark_info(std::in_place, benchmark_params);
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      Responses responses,
      PrefillAndDecode(executor,
                       /*max_output_tokens=*/std::numeric_limits<int>::max(),
                       callback, &benchmark_info));

  EXPECT_EQ(responses.GetTaskState(), TaskState::kMaxNumTokensReached);
  EXPECT_EQ(executor.num_decode_calls(), 2);
  ASSERT_OK_AND_ASSIGN(int current_step, executor.GetCurrentStep());
  EXPECT_EQ(current_step, kMaxNumTokens);
}

// The token ids of "Hello World!", with the bos token id (2) first.
std::vector<int> HelloWorldTokenIds() {
  return {2, 90, 547, 58, 735, 210, 466, 2294};
}

// The decode tokens of "How's it going?", then the stop token id (2294).
std::vector<std::vector<int>> HowsItGoingDecodeTokens() {
  return {{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}};
}

// Returns a fake executor that can verify drafts and whose model predicts
// `decode_tokens`, after a prefill of "Hello World!".
absl::StatusOr<std::unique_ptr<FakeLlmExecutor>> CreatePrefilledDraftExecutor(
    Tokenizer& tokenizer, const std::vector<std::vector<int>>& decode_tokens,
    absl::Status draft_verification_support = absl::OkStatus(),
    int max_num_tokens = 1024) {
  // The vocabulary covers the token ids of the tests.
  auto executor = std::make_unique<FakeLlmExecutor>(
      /*vocab_size=*/2560, std::vector<std::vector<int>>{HelloWorldTokenIds()},
      decode_tokens);
  executor->SetDraftVerificationSupport(std::move(draft_verification_support));
  ABSL_ASSIGN_OR_RETURN(LlmExecutorSettings * settings,
                        executor->GetMutableExecutorSettings());
  settings->SetMaxNumTokens(max_num_tokens);
  std::optional<BenchmarkInfo> benchmark_info;
  RandomState random_state;
  ABSL_ASSIGN_OR_RETURN(auto token_ids_buffer,
                        tokenizer.TokenIdsToTensorBuffer(HelloWorldTokenIds()));
  ExecutorInputs inputs(ExecutorTextData(std::move(token_ids_buffer)),
                        std::nullopt, std::nullopt);
  ABSL_RETURN_IF_ERROR(Tasks::Prefill(*executor, inputs,
                                      /*wait_for_completion=*/false,
                                      benchmark_info, random_state)
                           .status());
  return executor;
}

// Decodes one candidate until the stop token id 2294, starting with the
// verification of `draft_token_ids`.
absl::StatusOr<Responses> DecodeWithDraft(
    LlmExecutor& executor, Tokenizer& tokenizer,
    absl::Span<const int> draft_token_ids,
    int max_output_tokens = std::numeric_limits<int>::max(),
    Constraint* constraint = nullptr,
    const SpeculativeDecodingConfig& speculative_decoding_config = {}) {
  std::optional<BenchmarkInfo> benchmark_info;
  RandomState random_state;
  StopTokenDetector stop_token_detector(/*batch_size=*/1);
  ABSL_RETURN_IF_ERROR(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;
  return Tasks::Decode(
      executor, tokenizer, stop_token_detector, /*num_output_candidates=*/1,
      benchmark_info, /*sampler=*/nullptr, random_state,
      RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
      SuppressTokensConfig::Default(), constraint,
      /*decoded_ids=*/std::nullopt, callback, /*cancelled=*/nullptr,
      max_output_tokens, /*thinking_token_budget=*/std::nullopt,
      /*thinking_end_token_ids=*/{}, /*thinking_start_token_ids=*/{},
      speculative_decoding_config, draft_token_ids);
}

TEST_F(TasksTest, DecodeVerifiesTheDraftFirst) {
  const std::vector<std::vector<int>> drafts = {
      // Accepted, then the token after it.
      {224, 24, 8},
      // Rejected at the first or a later token, then the correction.
      {7},
      {224, 24, 9, 66},
      // The whole response, without and with the stop token.
      {224, 24, 8, 66, 246, 18, 2295},
      {224, 24, 8, 66, 246, 18, 2295, 2294},
  };
  for (const std::vector<int>& draft : drafts) {
    SCOPED_TRACE(testing::PrintToString(draft));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<FakeLlmExecutor> executor,
        CreatePrefilledDraftExecutor(*tokenizer_, HowsItGoingDecodeTokens()));

    ASSERT_OK_AND_ASSIGN(Responses responses,
                         DecodeWithDraft(*executor, *tokenizer_, draft));

    EXPECT_THAT(executor->verified_drafts(), ElementsAre(draft));
    // The same response and context as without a draft.
    EXPECT_EQ(responses.GetTaskState(), TaskState::kDone);
    EXPECT_THAT(responses.GetTexts(), ElementsAre("How's it going?"));
    EXPECT_THAT(responses.GetTokenIds(),
                ElementsAre(ElementsAre(224, 24, 8, 66, 246, 18, 2295)));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(8 + 8));
  }
}

TEST_F(TasksTest, DecodeKeepsTheStopTokenOfAVerifiedDraftPending) {
  // The model continues after the stop token.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FakeLlmExecutor> executor,
                       CreatePrefilledDraftExecutor(
                           *tokenizer_, {{224}, {24}, {2294}, {8}, {66}}));

  ASSERT_OK_AND_ASSIGN(
      Responses responses,
      DecodeWithDraft(*executor, *tokenizer_, {224, 24, 2294, 8}));

  EXPECT_THAT(responses.GetTokenIds(), ElementsAre(ElementsAre(224, 24)));
  // As after single-token steps, the stop token is the pending token.
  EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(8 + 3));
}

TEST_F(TasksTest, DecodeStreamsTheVerifiedTokensAsOneStep) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<FakeLlmExecutor> executor,
      CreatePrefilledDraftExecutor(*tokenizer_, HowsItGoingDecodeTokens()));
  std::optional<BenchmarkInfo> benchmark_info;
  StopTokenDetector stop_token_detector(/*batch_size=*/1);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  std::vector<std::vector<int>> streamed_token_ids;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      [&streamed_token_ids](absl::StatusOr<Responses> responses) {
        ASSERT_OK(responses);
        ASSERT_EQ(responses->GetTokenIds().size(), 1);
        streamed_token_ids.push_back(responses->GetTokenIds()[0]);
      };
  const std::vector<int> draft = {224, 24, 8};

  ASSERT_OK(Tasks::Decode(
      *executor, *tokenizer_, stop_token_detector, /*num_output_candidates=*/1,
      benchmark_info, /*sampler=*/nullptr, random_state_,
      RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
      SuppressTokensConfig::Default(), /*constraint=*/nullptr,
      /*decoded_ids=*/std::nullopt, callback, /*cancelled=*/nullptr,
      /*max_output_tokens=*/std::numeric_limits<int>::max(),
      /*thinking_token_budget=*/std::nullopt, /*thinking_end_token_ids=*/{},
      /*thinking_start_token_ids=*/{}, /*speculative_decoding_config=*/{},
      draft));

  // The verified tokens arrive in one response, except the last one: the
  // detokenizer releases every token one token later.
  EXPECT_THAT(
      streamed_token_ids,
      ElementsAre(ElementsAre(224, 24, 8), ElementsAre(66), ElementsAre(246),
                  ElementsAre(18), ElementsAre(2295)));
}

TEST_F(TasksTest, DecodeFailsIfTheDraftCantBeVerified) {
  struct TestCase {
    std::string name;
    absl::Status draft_verification_support = absl::OkStatus();
    bool external_sampling = false;
    int num_output_candidates = 1;
    std::vector<int> draft = {224, 24, 8};
    // A budget of 1 token cuts the whole draft, and 3 tokens its last token.
    int max_output_tokens = std::numeric_limits<int>::max();
    absl::StatusCode expected_code = absl::StatusCode::kFailedPrecondition;
  };
  const std::vector<TestCase> test_cases = {
      {.name = "Unsupported",
       .draft_verification_support = absl::FailedPreconditionError("No.")},
      {.name = "UnsupportedWithoutRoomForTheDraft",
       .draft_verification_support = absl::FailedPreconditionError("No."),
       .max_output_tokens = 1},
      {.name = "ExternalSampling", .external_sampling = true},
      {.name = "MultipleOutputCandidates", .num_output_candidates = 2},
      {.name = "NegativeTokenId",
       .draft = {224, -1},
       .expected_code = absl::StatusCode::kInvalidArgument},
      {.name = "TokenIdOutsideOfTheVocabulary",
       .draft = {224, 2560},
       .expected_code = absl::StatusCode::kInvalidArgument},
      {.name = "InvalidTokenIdWithoutRoomForIt",
       .draft = {224, 24, -1},
       .max_output_tokens = 3,
       .expected_code = absl::StatusCode::kInvalidArgument},
  };
  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.name);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<FakeLlmExecutor> executor,
        CreatePrefilledDraftExecutor(*tokenizer_, HowsItGoingDecodeTokens(),
                                     test_case.draft_verification_support));
    std::optional<BenchmarkInfo> benchmark_info;
    StopTokenDetector stop_token_detector(test_case.num_output_candidates);
    ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;
    // The check doesn't use the sampler.
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<TopPSampler> unused_sampler,
        TopPSampler::Create(/*k=*/1, /*p=*/0.0f, /*temperature=*/1.0f,
                            test_case.num_output_candidates,
                            /*sequence_size=*/1));
    Sampler* sampler =
        test_case.external_sampling ? unused_sampler.get() : nullptr;

    EXPECT_THAT(
        Tasks::Decode(*executor, *tokenizer_, stop_token_detector,
                      test_case.num_output_candidates, benchmark_info, sampler,
                      random_state_, RepetitionPenaltyConfig::Default(),
                      NoRepeatNgramConfig::Default(),
                      SuppressTokensConfig::Default(),
                      /*constraint=*/nullptr,
                      /*decoded_ids=*/std::nullopt, callback,
                      /*cancelled=*/nullptr, test_case.max_output_tokens,
                      /*thinking_token_budget=*/std::nullopt,
                      /*thinking_end_token_ids=*/{},
                      /*thinking_start_token_ids=*/{},
                      /*speculative_decoding_config=*/{}, test_case.draft),
        StatusIs(test_case.expected_code));

    EXPECT_THAT(executor->verified_drafts(), testing::IsEmpty());
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(8));
  }
}

TEST_F(TasksTest, DecodeVerifiesTheDraftTokensThatFitIntoTheBudgets) {
  struct TestCase {
    std::string name;
    int max_output_tokens = std::numeric_limits<int>::max();
    int max_num_tokens = 1024;
    std::vector<int> expected_verified_draft;
    std::vector<int> expected_token_ids;
    TaskState expected_state;
  };
  // A draft of 3 tokens that the model accepts emits 4 tokens.
  const std::vector<TestCase> test_cases = {
      {.name = "AllOutputTokens",
       .max_output_tokens = 4,
       .expected_verified_draft = {224, 24, 8},
       .expected_token_ids = {224, 24, 8, 66},
       .expected_state = TaskState::kDone},
      {.name = "FewerOutputTokens",
       .max_output_tokens = 3,
       .expected_verified_draft = {224, 24},
       .expected_token_ids = {224, 24, 8},
       .expected_state = TaskState::kDone},
      {.name = "AllContext",
       .max_num_tokens = 8 + 4,
       .expected_verified_draft = {224, 24, 8},
       .expected_token_ids = {224, 24, 8, 66},
       .expected_state = TaskState::kMaxNumTokensReached},
      {.name = "LessContext",
       .max_num_tokens = 8 + 3,
       .expected_verified_draft = {224, 24},
       .expected_token_ids = {224, 24, 8},
       .expected_state = TaskState::kMaxNumTokensReached},
  };
  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.name);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<FakeLlmExecutor> executor,
                         CreatePrefilledDraftExecutor(
                             *tokenizer_, HowsItGoingDecodeTokens(),
                             absl::OkStatus(), test_case.max_num_tokens));
    ASSERT_OK_AND_ASSIGN(Responses responses,
                         DecodeWithDraft(*executor, *tokenizer_, {224, 24, 8},
                                         test_case.max_output_tokens));
    EXPECT_THAT(executor->verified_drafts(),
                ElementsAre(test_case.expected_verified_draft));
    EXPECT_EQ(responses.GetTaskState(), test_case.expected_state);
    EXPECT_THAT(responses.GetTokenIds(),
                ElementsAre(test_case.expected_token_ids));
  }
}

TEST_F(TasksTest, DecodeDecodesIfNoDraftTokenFitsIntoTheBudget) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<FakeLlmExecutor> executor,
      CreatePrefilledDraftExecutor(*tokenizer_, HowsItGoingDecodeTokens()));
  ASSERT_OK_AND_ASSIGN(Responses responses,
                       DecodeWithDraft(*executor, *tokenizer_, {224, 24, 8},
                                       /*max_output_tokens=*/1));
  EXPECT_THAT(executor->verified_drafts(), testing::IsEmpty());
  EXPECT_THAT(responses.GetTokenIds(), ElementsAre(ElementsAre(224)));
}

TEST_F(TasksTest, DecodeKeepsMtpOnAfterAVerifiedDraftUnderAConstraint) {
  // The constraint forces the response, so its state must follow the verified
  // tokens. The executor's decoder carries it into the MTP rounds that follow.
  FakeConstraint constraint({224, 24, 8, 66, 246, 18, 2295, 2294},
                            /*vocabulary_size=*/2560);
  struct TestCase {
    std::string name;
    std::vector<int> draft;
    Constraint* constraint;
  };
  const std::vector<TestCase> test_cases = {
      {"DraftAndConstraint", {224, 24, 8}, &constraint},
      {"DraftOnly", {224, 24, 8}, nullptr},
      {"ConstraintOnly", {}, &constraint},
  };
  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.name);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<FakeLlmExecutor> executor,
        CreatePrefilledDraftExecutor(*tokenizer_, HowsItGoingDecodeTokens()));

    ASSERT_OK_AND_ASSIGN(
        Responses responses,
        DecodeWithDraft(*executor, *tokenizer_, test_case.draft,
                        /*max_output_tokens=*/std::numeric_limits<int>::max(),
                        test_case.constraint,
                        {.mode = SpeculativeDecodingMode::kOn}));

    EXPECT_THAT(responses.GetTexts(), ElementsAre("How's it going?"));
    EXPECT_EQ(executor->last_decode_speculative_decoding_config().mode,
              SpeculativeDecodingMode::kOn);
  }
}

TEST_F(TasksTest, DecodeReachMaxNumTokens) {
  // Set the max number of tokens to 11.
  executor_->GetMutableExecutorSettings().value()->SetMaxNumTokens(11);
  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor_, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info, /*sampler=*/nullptr,
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
                    /*callback=*/callback, /*cancelled=*/nullptr));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kMaxNumTokensReached);
  // The response is truncated at the max number of tokens.
  EXPECT_EQ(task_responses.GetTexts().size(), 1);
  EXPECT_EQ(task_responses.GetTexts()[0], "How's");
}

TEST_F(TasksTest, DecodeWithMaxOutputTokens) {
  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor_, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info, /*sampler=*/nullptr,
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
                    /*callback=*/callback, /*cancelled=*/nullptr,
                    /*max_output_tokens=*/3));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
  // The response is truncated at max_output_tokens.
  EXPECT_EQ(task_responses.GetTexts().size(), 1);
  EXPECT_EQ(task_responses.GetTexts()[0], "How's");
}

TEST_F(TasksTest, DecodeWithMultipleOutputCandidates) {
  constexpr int kNumOutputCandidates = 3;
  // Rebuild the executor with multiple output candidates with the same prefill
  // and decode tokens.
  std::vector<std::vector<int>> prefill_tokens = {
      {2, 90, 547, 58, 735, 210, 466, 2294}};
  // "How's it going?", "Hello World", "How's it going?"
  std::vector<std::vector<int>> decode_tokens = {
      {224, 90, 224},  {24, 547, 24}, {8, 58, 8},         {66, 735, 66},
      {246, 210, 246}, {18, 466, 18}, {2295, 2294, 2295}, {2294, 0, 2294}};
  executor_ = std::make_unique<FakeLlmExecutor>(
      /*vocab_size=*/2560, prefill_tokens, decode_tokens, kNumOutputCandidates);

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor_, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info, /*sampler=*/nullptr,
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
                    /*callback=*/callback, /*cancelled=*/nullptr));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
  EXPECT_EQ(task_responses.GetTexts().size(), 3);
  EXPECT_EQ(task_responses.GetTexts()[0], "How's it going?");
  EXPECT_EQ(task_responses.GetTexts()[1], "Hello World");
  EXPECT_EQ(task_responses.GetTexts()[2], "How's it going?");
}

TEST_F(TasksTest, DecodeWithoutPrefillFailed) {
  std::optional<BenchmarkInfo> benchmark_info;
  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  auto task_responses = Tasks::Decode(
      *executor_, *tokenizer_, stop_token_detector, kNumOutputCandidates,
      benchmark_info, /*sampler=*/nullptr, random_state_,
      RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
      SuppressTokensConfig::Default(),
      /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
      /*callback=*/callback, /*cancelled=*/nullptr);

  EXPECT_THAT(task_responses, StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_F(TasksTest, DecodeWithRepetitionPenaltyConfig) {
  std::optional<BenchmarkInfo> benchmark_info;

  // Simply pass the `BOS` token as the prefill tokens.
  std::vector<std::vector<int>> prefill_tokens = {{2}};
  // The decode tokens are set up with repeating tokens " go" (246).
  std::vector<std::vector<int>> decode_tokens = {{224}, {24},  {8},   {66},
                                                 {246}, {246}, {246}, {2294}};

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  // 1. Original decoding without repetition penalty config.
  // The output should contain the repeating tokens.
  {
    auto executor = std::make_unique<FakeLlmExecutor>(
        tokenizer_->GetVocabSize(), prefill_tokens, decode_tokens,
        /*batch_size=*/1, /*audio_embedding=*/std::nullopt);
    executor->SetDecodeLogitsOptions(
        FakeLlmExecutor::DecodeLogitsOptions{.match_value = 10.0f,
                                             .mismatch_value = -10.0f,
                                             .end_token_id = 2294,
                                             .mismatch_end_token_value = 0.0f});

    // Run prefill first.
    std::vector<int> prefill_token_ids = {2};
    ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                         tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
    ExecutorTextData text_data(std::move(token_ids_buffer));
    ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
    ASSERT_OK(Tasks::Prefill(*executor, inputs, /*wait_for_completion=*/true,
                             benchmark_info, random_state_));

    ASSERT_OK_AND_ASSIGN(
        auto responses,
        Tasks::Decode(*executor, *tokenizer_, stop_token_detector,
                      kNumOutputCandidates, benchmark_info, /*sampler=*/nullptr,
                      random_state_, RepetitionPenaltyConfig::Default(),
                      NoRepeatNgramConfig::Default(),
                      SuppressTokensConfig::Default(),
                      /*constraint=*/nullptr,
                      /*decoded_ids=*/std::nullopt, /*callback=*/callback,
                      /*cancelled=*/nullptr));
    EXPECT_EQ(responses.GetTexts().size(), 1);
    EXPECT_EQ(responses.GetTexts()[0], "How's it go go go");
  }

  // 2. Decoding with repetition penalty config.
  // The repeating tokens should be penalized and not appear in the output.
  {
    auto executor = std::make_unique<FakeLlmExecutor>(
        tokenizer_->GetVocabSize(), prefill_tokens, decode_tokens,
        /*batch_size=*/1, /*audio_embedding=*/std::nullopt);
    executor->SetDecodeLogitsOptions(
        FakeLlmExecutor::DecodeLogitsOptions{.match_value = 10.0f,
                                             .mismatch_value = -10.0f,
                                             .end_token_id = 2294,
                                             .mismatch_end_token_value = 0.0f});

    // Run prefill first.
    std::vector<int> prefill_token_ids = {2};
    ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                         tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
    ExecutorTextData text_data(std::move(token_ids_buffer));
    ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
    ASSERT_OK(Tasks::Prefill(*executor, inputs, /*wait_for_completion=*/true,
                             benchmark_info, random_state_));

    // Create a config with penalties strong enough to suppress the repetition.
    RepetitionPenaltyConfig config(/*repetition_penalty=*/2.0f,
                                   /*presence_penalty=*/5.0f,
                                   /*frequency_penalty=*/1.0f,
                                   /*window_size=*/5);

    ASSERT_OK_AND_ASSIGN(
        auto responses,
        Tasks::Decode(*executor, *tokenizer_, stop_token_detector,
                      kNumOutputCandidates, benchmark_info, /*sampler=*/nullptr,
                      random_state_, config, NoRepeatNgramConfig::Default(),
                      SuppressTokensConfig::Default(),
                      /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
                      /*callback=*/callback, /*cancelled=*/nullptr));
    EXPECT_EQ(responses.GetTexts().size(), 1);
    EXPECT_EQ(responses.GetTexts()[0], "How's it go");
  }
}

TEST_F(TasksTest, DecodeWithNoRepeatNgramConfig) {
  std::optional<BenchmarkInfo> benchmark_info;

  // Simply pass the `BOS` token as the prefill tokens.
  std::vector<std::vector<int>> prefill_tokens = {{2}};
  // The decode tokens are set up with repeating sequences:
  // " go" (246), " go" (246), " go" (246)
  std::vector<std::vector<int>> decode_tokens = {{224}, {24},  {8},   {66},
                                                 {246}, {246}, {246}, {2294}};

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  // 1. Original decoding without no repeat ngram config.
  // The output should contain the repeating tokens.
  {
    auto executor = std::make_unique<FakeLlmExecutor>(
        tokenizer_->GetVocabSize(), prefill_tokens, decode_tokens,
        /*batch_size=*/1, /*audio_embedding=*/std::nullopt);
    executor->SetDecodeLogitsOptions(
        FakeLlmExecutor::DecodeLogitsOptions{.match_value = 10.0f,
                                             .mismatch_value = -10.0f,
                                             .end_token_id = 2294,
                                             .mismatch_end_token_value = 0.0f});

    // Run prefill first.
    std::vector<int> prefill_token_ids = {2};
    ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                         tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
    ExecutorTextData text_data(std::move(token_ids_buffer));
    ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
    ASSERT_OK(Tasks::Prefill(*executor, inputs, /*wait_for_completion=*/true,
                             benchmark_info, random_state_));

    ASSERT_OK_AND_ASSIGN(
        auto responses,
        Tasks::Decode(*executor, *tokenizer_, stop_token_detector,
                      kNumOutputCandidates, benchmark_info, /*sampler=*/nullptr,
                      random_state_, RepetitionPenaltyConfig::Default(),
                      NoRepeatNgramConfig::Default(),
                      SuppressTokensConfig::Default(),
                      /*constraint=*/nullptr,
                      /*decoded_ids=*/std::nullopt, /*callback=*/callback,
                      /*cancelled=*/nullptr));
    EXPECT_EQ(responses.GetTexts().size(), 1);
    EXPECT_EQ(responses.GetTexts()[0], "How's it go go go");
  }

  // 2. Decoding with no repeat ngram config (ngram size = 2, i.e. the third
  // "go" should be banned).
  {
    auto executor = std::make_unique<FakeLlmExecutor>(
        tokenizer_->GetVocabSize(), prefill_tokens, decode_tokens,
        /*batch_size=*/1, /*audio_embedding=*/std::nullopt);
    executor->SetDecodeLogitsOptions(
        FakeLlmExecutor::DecodeLogitsOptions{.match_value = 10.0f,
                                             .mismatch_value = -10.0f,
                                             .end_token_id = 2294,
                                             .mismatch_end_token_value = 0.0f});

    // Run prefill first.
    std::vector<int> prefill_token_ids = {2};
    ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                         tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
    ExecutorTextData text_data(std::move(token_ids_buffer));
    ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
    ASSERT_OK(Tasks::Prefill(*executor, inputs, /*wait_for_completion=*/true,
                             benchmark_info, random_state_));

    // Create a config that bans the repetition of bigrams.
    NoRepeatNgramConfig config(/*no_repeat_ngram_size=*/2, /*window_size=*/5);

    ASSERT_OK_AND_ASSIGN(
        auto responses,
        Tasks::Decode(*executor, *tokenizer_, stop_token_detector,
                      kNumOutputCandidates, benchmark_info,
                      /*sampler=*/nullptr, random_state_,
                      RepetitionPenaltyConfig::Default(), config,
                      SuppressTokensConfig::Default(),
                      /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
                      /*callback=*/callback, /*cancelled=*/nullptr));
    EXPECT_EQ(responses.GetTexts().size(), 1);
    EXPECT_EQ(responses.GetTexts()[0], "How's it go go");
  }
}

TEST_F(TasksTest, DecodeWithSuppressTokensConfig) {
  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor_, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info,
                    /*sampler=*/nullptr, random_state_,
                    RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig(/*suppress_tokens=*/{
                        18,
                        2295,
                    }),
                    /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
                    /*callback=*/callback, /*cancelled=*/nullptr));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
  // The response is " How's it go" since "going?" is suppressed.
  EXPECT_EQ(task_responses.GetTexts().size(), 1);
  EXPECT_EQ(task_responses.GetTexts()[0], "How's it go");
  EXPECT_EQ(task_responses.GetTokenIds().size(), 1);
  EXPECT_THAT(task_responses.GetTokenIds()[0],
              ElementsAre(224, 24, 8, 66, 246));
}

TEST_F(TasksTest, DecodeWithConstrainedDecoding) {
  // Fake constraint that expects " How's it".
  std::vector<int> expected_token_ids = {224, 24, 8, 66, 0};
  auto constraint = std::make_unique<FakeConstraint>(expected_token_ids,
                                                     /*vocabulary_size=*/2560);

  std::vector<std::vector<int>> prefill_tokens = {{2}};
  // The decode tokens are the expected tokens that will be returned by the
  // Decode function. The decoded tokens are " How's it going?!"
  std::vector<std::vector<int>> decode_tokens = {
      {224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}, {0}};
  // Vocab size needs to at least be larger than the largest token id 2295.
  auto executor = std::make_unique<FakeLlmExecutor>(
      /*vocab_size=*/2560, prefill_tokens, decode_tokens, /*batch_size=*/1);

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill with <bos> token.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info, /*sampler=*/nullptr,
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(), constraint.get(),
                    /*decoded_ids=*/std::nullopt, /*callback=*/callback,
                    /*cancelled=*/nullptr));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
  EXPECT_EQ(task_responses.GetTexts().size(), 1);
  EXPECT_EQ(task_responses.GetTexts()[0], "How's it");
}

TEST_F(TasksTest, DecodeStreaming) {
  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));

  std::vector<std::string> responses(kNumOutputCandidates);
  absl::Status status;
  bool done = false;
  auto callback = CreateTestCallback(responses, status, done);

  ASSERT_OK_AND_ASSIGN(
      auto task_status,
      Tasks::Decode(
          *executor_, *tokenizer_, stop_token_detector, kNumOutputCandidates,
          benchmark_info,
          /*sampler=*/nullptr, random_state_,
          RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
          SuppressTokensConfig::Default(),
          /*constraint=*/nullptr,
          /*decoded_ids=*/std::nullopt, callback, /*cancelled=*/nullptr));
  callback(task_status);

  EXPECT_EQ(task_status.GetTaskState(), TaskState::kDone);

  // The response is " How's it going?" since "!" is the stop token which is
  // not included in the response.
  EXPECT_EQ(responses[0], "How's it going?");
  EXPECT_TRUE(done);
  ASSERT_OK(status);
}

TEST_F(TasksTest, DecodeStreamingReachMaxNumTokens) {
  // Set the max number of tokens to 11.
  executor_->GetMutableExecutorSettings().value()->SetMaxNumTokens(11);
  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));

  std::vector<std::string> responses(kNumOutputCandidates);
  absl::Status status;
  bool done = false;
  auto callback = CreateTestCallback(responses, status, done);

  ASSERT_OK_AND_ASSIGN(
      auto task_status,
      Tasks::Decode(
          *executor_, *tokenizer_, stop_token_detector, kNumOutputCandidates,
          benchmark_info,
          /*sampler=*/nullptr, random_state_,
          RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
          SuppressTokensConfig::Default(),
          /*constraint=*/nullptr,
          /*decoded_ids=*/std::nullopt, callback, /*cancelled=*/nullptr));
  callback(task_status);

  EXPECT_EQ(task_status.GetTaskState(), TaskState::kMaxNumTokensReached);

  // The response is truncated at the max number of tokens.
  EXPECT_EQ(responses[0], "How's");
  EXPECT_TRUE(done);
}

TEST_F(TasksTest, DecodeStreamingWithMaxOutputTokens) {
  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));

  std::vector<std::string> responses(kNumOutputCandidates);
  absl::Status status;
  bool done = false;
  auto callback = CreateTestCallback(responses, status, done);

  ASSERT_OK_AND_ASSIGN(
      auto task_status,
      Tasks::Decode(
          *executor_, *tokenizer_, stop_token_detector, kNumOutputCandidates,
          benchmark_info,
          /*sampler=*/nullptr, random_state_,
          RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
          SuppressTokensConfig::Default(),
          /*constraint=*/nullptr,
          /*decoded_ids=*/std::nullopt, callback, /*cancelled=*/nullptr,
          /*max_output_tokens=*/3));
  callback(task_status);

  EXPECT_EQ(task_status.GetTaskState(), TaskState::kDone);

  // The response is truncated at max_output_tokens.
  EXPECT_EQ(responses[0], "How's");
  EXPECT_TRUE(done);
  ASSERT_OK(status);
}

TEST_F(TasksTest, DecodeStreamingWithConstrainedDecoding) {
  // Fake constraint that expects " How's it".
  std::vector<int> expected_token_ids = {224, 24, 8, 66, 0};
  auto constraint = std::make_unique<FakeConstraint>(expected_token_ids,
                                                     /*vocabulary_size=*/2560);

  std::vector<std::vector<int>> prefill_tokens = {{2}};
  // The decode tokens are the expected tokens that will be returned by the
  // Decode function. The decoded tokens are " How's it going?!"
  std::vector<std::vector<int>> decode_tokens = {
      {224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}, {0}};
  // Vocab size needs to at least be larger than the largest token id 2295.
  auto executor = std::make_unique<FakeLlmExecutor>(
      /*vocab_size=*/2560, prefill_tokens, decode_tokens, /*batch_size=*/1);

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill with <bos> token.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));

  std::vector<std::string> responses(kNumOutputCandidates);
  absl::Status status;
  bool done = false;
  auto callback = CreateTestCallback(responses, status, done);

  ASSERT_OK_AND_ASSIGN(
      auto task_status,
      Tasks::Decode(
          *executor, *tokenizer_, stop_token_detector, kNumOutputCandidates,
          benchmark_info,
          /*sampler=*/nullptr, random_state_,
          RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
          SuppressTokensConfig::Default(),
          /*constraint=*/constraint.get(),
          /*decoded_ids=*/std::nullopt, callback, /*cancelled=*/nullptr));
  callback(task_status);

  EXPECT_EQ(task_status.GetTaskState(), TaskState::kDone);

  EXPECT_EQ(responses[0], "How's it");
  EXPECT_TRUE(done);
}

TEST_F(TasksTest, DecodeBytePairEncodingTokens) {
  auto tokenizer = std::make_unique<BytePairEncodingTokenizer>();
  // Pretend the first and second tokens are incomplete.
  EXPECT_CALL(*tokenizer, TokenIdsToText(ElementsAre(224), false))
      .WillOnce(testing::Return(""));
  EXPECT_CALL(*tokenizer, TokenIdsToText(ElementsAre(224, 24), false))
      .WillOnce(testing::Return(""));
  EXPECT_CALL(*tokenizer, TokenIdsToText(ElementsAre(224, 24, 8), false))
      .WillOnce(testing::Return(" How's"));
  EXPECT_CALL(*tokenizer, TokenIdsToText(ElementsAre(224, 24, 8, 66), false))
      .WillOnce(testing::Return(" How's "));
  EXPECT_CALL(*tokenizer,
              TokenIdsToText(ElementsAre(224, 24, 8, 66, 246), false))
      .WillOnce(testing::Return(" How's it"));
  EXPECT_CALL(*tokenizer,
              TokenIdsToText(ElementsAre(224, 24, 8, 66, 246, 18), false))
      .WillOnce(testing::Return(" How's it "));
  EXPECT_CALL(*tokenizer,
              TokenIdsToText(ElementsAre(224, 24, 8, 66, 246, 18, 2295), false))
      .WillOnce(testing::Return(" How's it going?"));

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor_, *tokenizer, stop_token_detector,
                    kNumOutputCandidates, benchmark_info, /*sampler=*/nullptr,
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
                    /*callback=*/callback, /*cancelled=*/nullptr));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
  // The response is " How's it going?" since "!" is the stop token which is
  // not included in the response.
  EXPECT_EQ(task_responses.GetTexts().size(), 1);
  EXPECT_EQ(task_responses.GetTexts()[0], " How's it going?");
}

TEST_F(TasksTest, DecodeStopTokenIsPartialBytePairEncodingTokens) {
  auto tokenizer = std::make_unique<BytePairEncodingTokenizer>();
  // Pretend the first and second tokens are incomplete.
  EXPECT_CALL(*tokenizer, TokenIdsToText(testing::_, false)).Times(0);

  // No need to call the tokenizer again as the stop token is encoded as a
  // partial byte pair encoding token.

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({224, 24}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor_, *tokenizer, stop_token_detector,
                    kNumOutputCandidates, benchmark_info, /*sampler=*/nullptr,
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
                    /*callback=*/callback, /*cancelled=*/nullptr));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
  // Empty response as the stop token is encoded as a partial byte pair encoding
  // token.
  EXPECT_EQ(task_responses.GetTexts().size(), 1);
  EXPECT_EQ(task_responses.GetTexts()[0], "");
}

TEST_F(TasksTest, DecodeConsecutiveByteTokens) {
  constexpr int kNumOutputCandidates = 1;
  constexpr int kVocabSize = 262144;
  std::vector<std::vector<int>> prefill_tokens = {{2}};
  // <0xC2> (432), <0xB0> (414) -> "°"
  std::vector<std::vector<int>> decode_tokens = {{432}, {414}, {0}};

  auto executor = std::make_unique<FakeLlmExecutor>(
      kVocabSize, prefill_tokens, decode_tokens, kNumOutputCandidates);

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(
      auto token_ids_buffer,
      gemma3_tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));

  std::vector<std::string> step_results;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      [&](absl::StatusOr<Responses> responses) {
        ASSERT_OK(responses);
        if (responses->GetTaskState() == TaskState::kProcessing) {
          ASSERT_EQ(responses->GetTexts().size(), 1);
          step_results.push_back(responses->GetTexts()[0]);
        }
      };

  auto task_responses = Tasks::Decode(
      *executor, *gemma3_tokenizer_, stop_token_detector, kNumOutputCandidates,
      benchmark_info, /*sampler=*/nullptr, random_state_,
      RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
      SuppressTokensConfig::Default(),
      /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
      /*callback=*/callback, /*cancelled=*/nullptr);

  ASSERT_OK(task_responses);

  // 432 -> buffered, output ""
  // 414 -> flushed "°"
  ASSERT_EQ(step_results.size(), 1);
  EXPECT_EQ(step_results[0], "°");
}

TEST_F(TasksTest, DecodeConsecutiveByteTokensWithNonByteTokens) {
  constexpr int kNumOutputCandidates = 1;
  constexpr int kVocabSize = 262144;
  std::vector<std::vector<int>> prefill_tokens = {{2}};
  // <0x6B> (345), <0x6D> (347), <0xC2> (432), <0xB2> (416) -> km²
  std::vector<std::vector<int>> decode_tokens = {
      {345}, {347}, {432}, {416}, {0}};

  auto executor = std::make_unique<FakeLlmExecutor>(
      kVocabSize, prefill_tokens, decode_tokens, kNumOutputCandidates);

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(
      auto token_ids_buffer,
      gemma3_tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));

  std::vector<std::string> step_results;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      [&](absl::StatusOr<Responses> responses) {
        ASSERT_OK(responses);
        if (responses->GetTaskState() == TaskState::kProcessing) {
          ASSERT_EQ(responses->GetTexts().size(), 1);
          step_results.push_back(responses->GetTexts()[0]);
        }
      };

  auto task_responses = Tasks::Decode(
      *executor, *gemma3_tokenizer_, stop_token_detector, kNumOutputCandidates,
      benchmark_info, /*sampler=*/nullptr, random_state_,
      RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
      SuppressTokensConfig::Default(),
      /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
      /*callback=*/callback, /*cancelled=*/nullptr);

  ASSERT_OK(task_responses);

  // 345 -> "k"
  // 347 -> "m"
  // 432 -> ""
  // 416 -> "²"
  ASSERT_EQ(step_results.size(), 3);
  EXPECT_EQ(step_results[0], "k");
  EXPECT_EQ(step_results[1], "m");
  EXPECT_EQ(step_results[2], "²");
}

TEST_F(TasksTest, DecodeFullwidthCurrencyByteTokens) {
  constexpr int kNumOutputCandidates = 1;
  constexpr int kVocabSize = 262144;
  std::vector<std::vector<int>> prefill_tokens = {{2}};
  // <0xEF> (477), <0xBF> (429), <0xA1> (399) -> "￡" (U+FFE1)
  // <0xEF> (477), <0xBF> (429), <0xA6> (404) -> "￦" (U+FFE6)
  std::vector<std::vector<int>> decode_tokens = {{477}, {429}, {399}, {477},
                                                 {429}, {404}, {0}};

  auto executor = std::make_unique<FakeLlmExecutor>(
      kVocabSize, prefill_tokens, decode_tokens, kNumOutputCandidates);

  std::optional<BenchmarkInfo> benchmark_info;

  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(
      auto token_ids_buffer,
      gemma3_tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));

  std::vector<std::string> step_results;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      [&](absl::StatusOr<Responses> responses) {
        ASSERT_OK(responses);
        if (responses->GetTaskState() == TaskState::kProcessing) {
          ASSERT_EQ(responses->GetTexts().size(), 1);
          step_results.push_back(responses->GetTexts()[0]);
        }
      };

  auto task_responses = Tasks::Decode(
      *executor, *gemma3_tokenizer_, stop_token_detector, kNumOutputCandidates,
      benchmark_info, /*sampler=*/nullptr, random_state_,
      RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
      SuppressTokensConfig::Default(),
      /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
      /*callback=*/callback, /*cancelled=*/nullptr);

  ASSERT_OK(task_responses);

  ASSERT_EQ(step_results.size(), 2);
  EXPECT_EQ(step_results[0], "￡");
  EXPECT_EQ(step_results[1], "￦");
}

TEST_F(TasksTest, DecodeConsecutiveByteTokensWithPartialBpeIgnored) {
  constexpr int kNumOutputCandidates = 1;
  constexpr int kVocabSize = 262144;
  std::vector<std::vector<int>> prefill_tokens = {{2}};
  // <0x6B> (345), <0x6D> (347), <0xC2> (432), <0xB2> (416) -> "km²"
  // Ignore 416 as it is after the stop token 0.
  std::vector<std::vector<int>> decode_tokens = {
      {345}, {347}, {432}, {0}, {416}};

  auto executor = std::make_unique<FakeLlmExecutor>(
      kVocabSize, prefill_tokens, decode_tokens, kNumOutputCandidates);

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(
      auto token_ids_buffer,
      gemma3_tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));

  std::vector<std::string> step_results;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      [&](absl::StatusOr<Responses> responses) {
        ASSERT_OK(responses);
        if (responses->GetTaskState() == TaskState::kProcessing) {
          ASSERT_EQ(responses->GetTexts().size(), 1);
          step_results.push_back(responses->GetTexts()[0]);
        }
      };

  auto task_responses = Tasks::Decode(
      *executor, *gemma3_tokenizer_, stop_token_detector, kNumOutputCandidates,
      benchmark_info, /*sampler=*/nullptr, random_state_,
      RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
      SuppressTokensConfig::Default(),
      /*constraint=*/nullptr, /*decoded_ids=*/std::nullopt,
      /*callback=*/callback, /*cancelled=*/nullptr);

  ASSERT_OK(task_responses);

  // 345 -> "k"
  // 347 -> "m"
  // 432 -> "\xef\xbf\xbd" (replacement character because it is incomplete)
  ASSERT_EQ(step_results.size(), 3);
  EXPECT_EQ(step_results[0], "k");
  EXPECT_EQ(step_results[1], "m");
  EXPECT_EQ(step_results[2], "\xef\xbf\xbd");
}

class TasksCustomSamplingTest : public testing::Test {
 protected:
  void SetUp() override {
    auto tokenizer = SentencePieceTokenizer::CreateFromFile(
        (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
         "sentencepiece.model")
            .string());
    ASSERT_OK(tokenizer);
    tokenizer_ = std::move(*tokenizer);

    auto gemma3_tokenizer = SentencePieceTokenizer::CreateFromFile(
        (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
         "gemma3_sentencepiece.model")
            .string());
    ASSERT_OK(gemma3_tokenizer);
    gemma3_tokenizer_ = std::move(*gemma3_tokenizer);
  }

  FakeLlmExecutor CreateFakeLlmExecutor(
      // The expected prefill tokens that after stop tokens are found in
      // decoding with CustomSampling. That is, the last sampled tokens at
      // stop condition.
      const std::vector<std::vector<int>>& prefill_tokens = {},
      // The expected decode tokens that will be returned by the Decode
      // function.
      const std::vector<std::vector<int>>& decode_tokens = {},
      // Vocab size needs to at least be larger than the largest token id 2295.
      int vocab_size = 2560, int batch_size = 2) {
    return FakeLlmExecutor(vocab_size, prefill_tokens, decode_tokens,
                           batch_size);
  }

  absl::StatusOr<Responses> ApplyScore(
      const std::vector<std::vector<int>>& prefill_tokens,
      const std::vector<std::vector<int>>& decode_tokens, int vocab_size,
      int batch_size, const std::vector<absl::string_view>& target_texts,
      bool store_token_lengths = false) {
    auto decoded_ids = CreateTensorBuffer<int>(/*dimensions=*/{batch_size, 1});
    if (!decoded_ids.HasValue()) {
      return absl::InternalError("Failed to create tensor buffer");
    }

    StopTokenDetector stop_token_detector(batch_size);
    auto status =
        stop_token_detector.AddStopTokenSequence(/*stop_sequence=*/{0});
    ABSL_RETURN_IF_ERROR(status);
    auto executor = CreateFakeLlmExecutor(prefill_tokens, decode_tokens,
                                          vocab_size, batch_size);

    std::optional<BenchmarkInfo> benchmark_info;

    // Run prefill with <bos> token.
    std::vector<int> prefill_token_ids = {2};
    ABSL_ASSIGN_OR_RETURN(
        auto token_ids_buffer,
        tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
    ExecutorTextData text_data(std::move(token_ids_buffer));
    ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
    ABSL_RETURN_IF_ERROR(Tasks::Prefill(executor, inputs,
                                        /*wait_for_completion=*/true,
                                        benchmark_info, random_state_)
                             .status());

    return Tasks::Score(executor, *tokenizer_, target_texts,
                        /*temperature=*/1.0f, std::move(decoded_ids.Value()),
                        store_token_lengths);
  }

  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<Tokenizer> gemma3_tokenizer_;
  // The session's random state, which the tasks draw from.
  RandomState random_state_;
};

TEST_F(TasksCustomSamplingTest, PrefillSucceed) {
  const std::string prompt = "Hello World!";
  std::optional<BenchmarkInfo> benchmark_info;
  ASSERT_OK_AND_ASSIGN(std::vector<int> token_ids,
                       tokenizer_->TextToTokenIds(prompt));
  // Prepend the bos token id.
  token_ids.insert(token_ids.begin(), 2);
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);

  auto executor = CreateFakeLlmExecutor(
      // "Hello World!" prepended with the bos token id (2).
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}});
  ASSERT_OK_AND_ASSIGN(auto task_responses,
                       Tasks::Prefill(executor, inputs,
                                      /*wait_for_completion=*/true,
                                      benchmark_info, random_state_));
  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
}

TEST_F(TasksCustomSamplingTest, PrefillTooLong) {
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!" prepended with the bos token id (2).
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}});
  // Set the max number of tokens to 3.
  executor.GetMutableExecutorSettings().value()->SetMaxNumTokens(3);
  const std::string prompt = "Hello World!";
  std::optional<BenchmarkInfo> benchmark_info;
  ASSERT_OK_AND_ASSIGN(std::vector<int> token_ids,
                       tokenizer_->TextToTokenIds(prompt));
  // Prepend the bos token id.
  token_ids.insert(token_ids.begin(), 2);
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);

  auto task_responses = Tasks::Prefill(executor, inputs,
                                       /*wait_for_completion=*/true,
                                       benchmark_info, random_state_);
  EXPECT_THAT(task_responses, StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(IsContextLimitReachedError(task_responses.status()));
}

TEST_F(TasksCustomSamplingTest, ScoreExceedsContextLimitReturnsTaggedError) {
  // 1. Target alone exceeds `max_num_tokens`.
  {
    auto executor = CreateFakeLlmExecutor(
        /*prefill_tokens=*/{{2}}, /*decode_tokens=*/{}, /*vocab_size=*/2560,
        /*batch_size=*/1);
    ASSERT_OK_AND_ASSIGN(LlmExecutorSettings* executor_settings,
                         executor.GetMutableExecutorSettings());
    executor_settings->SetMaxNumTokens(3);
    auto decoded_ids = CreateTensorBuffer<int>({1, 1});
    ASSERT_TRUE(decoded_ids.HasValue());
    auto responses =
        Tasks::Score(executor, *tokenizer_, {"Hello World!"},
                     /*temperature=*/1.0f, std::move(decoded_ids.Value()),
                     /*store_token_lengths=*/false);
    EXPECT_THAT(responses, StatusIs(absl::StatusCode::kResourceExhausted));
    EXPECT_TRUE(IsContextLimitReachedError(responses.status()));
  }

  // 2. Target fits in an empty context, but `current_step + target_tokens`
  // exceeds `max_num_tokens`.
  {
    ASSERT_OK_AND_ASSIGN(std::vector<int> target_ids,
                         tokenizer_->TextToTokenIds("Hello World!"));
    auto executor = CreateFakeLlmExecutor(
        /*prefill_tokens=*/{{2}}, /*decode_tokens=*/{}, /*vocab_size=*/2560,
        /*batch_size=*/1);
    ASSERT_OK_AND_ASSIGN(LlmExecutorSettings* executor_settings,
                         executor.GetMutableExecutorSettings());
    executor_settings->SetMaxNumTokens(static_cast<int>(target_ids.size()) + 4);
    ASSERT_OK(executor.SetCurrentStep(5));
    auto decoded_ids = CreateTensorBuffer<int>({1, 1});
    ASSERT_TRUE(decoded_ids.HasValue());
    auto responses =
        Tasks::Score(executor, *tokenizer_, {"Hello World!"},
                     /*temperature=*/1.0f, std::move(decoded_ids.Value()),
                     /*store_token_lengths=*/false);
    EXPECT_THAT(responses, StatusIs(absl::StatusCode::kResourceExhausted));
    EXPECT_TRUE(IsContextLimitReachedError(responses.status()));
  }
}

TEST_F(TasksCustomSamplingTest, DecodeCustomSampling) {
  ASSERT_OK_AND_ASSIGN(
      auto sampler, TopPSampler::Create(/*k=*/1, /*p=*/0.5, /*temperature=*/1.0,
                                        /*batch_size=*/2, /*sequence_size=*/1));

  auto decoded_ids = CreateTensorBuffer<int>({2, 1});
  ASSERT_TRUE(decoded_ids.HasValue());
  std::optional<BenchmarkInfo> benchmark_info;
  StopTokenDetector stop_token_detector(2);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));

  auto executor = CreateFakeLlmExecutor(
      // The expected prefill tokens that after stop tokens are found in
      // decoding with CustomSampling. That is, the last sampled tokens at stop
      // condition.
      /*prefill_tokens=*/{{2}, {0, 0}},
      // " How's it going?!" and " Hello World!" followed by the stop token id
      // (0).
      /*decode_tokens=*/{{224, 90},
                         {24, 547},
                         {8, 58},
                         {66, 735},
                         {246, 210},
                         {18, 466},
                         {2295, 2294},
                         {2294, 0},
                         {0, 0}});

  // Run Prefill with <bos> token.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(executor, *tokenizer_, stop_token_detector,
                    /*num_output_candidates=*/2, benchmark_info, sampler.get(),
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, std::move(decoded_ids.Value()),
                    /*callback=*/callback,
                    /*cancelled=*/nullptr));
  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
  EXPECT_EQ(task_responses.GetTexts().size(), 2);
  // First candidate: " How's it going?!".
  EXPECT_EQ(task_responses.GetTexts()[0], "How's it going?!");
  // Second candidate: " Hello World!".
  EXPECT_EQ(task_responses.GetTexts()[1], "Hello World!");

  // The scores are all equal to 0.0f (log(1.0f)).
  EXPECT_EQ(task_responses.GetScores().size(), 2);
  EXPECT_EQ(task_responses.GetScores()[0], 0.0f);
  EXPECT_EQ(task_responses.GetScores()[1], 0.0f);

  // Each of the 9 decode steps drew one uniform per candidate from the
  // session's random state.
  std::default_random_engine expected_rng;
  std::vector<float> uniforms(2);
  for (int step = 0; step < 9; ++step) {
    DrawUniforms(expected_rng, absl::MakeSpan(uniforms));
  }
  EXPECT_EQ(random_state_.sampling, expected_rng);
}

TEST_F(TasksCustomSamplingTest,
       PrefillLastSampledTokensLendsSessionRandomState) {
  class PrefillRandomStateFakeLlmExecutor : public FakeLlmExecutor {
   public:
    using FakeLlmExecutor::FakeLlmExecutor;

    absl::Status Prefill(const ExecutorInputs& inputs,
                         const ExecutorPrefillParams& prefill_params) override {
      prefill_random_states_.push_back(prefill_params.GetRandomState());
      return FakeLlmExecutor::Prefill(inputs, prefill_params);
    }

    std::vector<RandomState*> prefill_random_states_;
  };

  ASSERT_OK_AND_ASSIGN(
      auto sampler, TopPSampler::Create(/*k=*/1, /*p=*/0.5, /*temperature=*/1.0,
                                        /*batch_size=*/2, /*sequence_size=*/1));
  StopTokenDetector stop_token_detector(2);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));

  auto run_decode = [&](std::vector<int> expected_pending_tokens,
                        bool cancel) -> absl::StatusOr<Responses> {
    stop_token_detector.ResetBatch(2);
    PrefillRandomStateFakeLlmExecutor executor(
        /*vocab_size=*/2560,
        /*prefill_tokens_set=*/{{2}, std::move(expected_pending_tokens)},
        /*decode_tokens_set=*/{{224, 90}, {0, 0}}, /*batch_size=*/2);
    ABSL_ASSIGN_OR_RETURN(auto token_ids_buffer,
                          tokenizer_->TokenIdsToTensorBuffer({2}));
    ExecutorInputs inputs(ExecutorTextData(std::move(token_ids_buffer)),
                          std::nullopt, std::nullopt);
    std::optional<BenchmarkInfo> benchmark_info;
    ABSL_RETURN_IF_ERROR(Tasks::Prefill(executor, inputs,
                                        /*wait_for_completion=*/true,
                                        benchmark_info, random_state_)
                             .status());

    auto decoded_ids = CreateTensorBuffer<int>({2, 1});
    if (!decoded_ids.HasValue()) {
      return absl::InternalError(decoded_ids.Error().Message());
    }
    if (cancel) {
      decoded_ids->Write<int>({224, 90});
    }
    std::atomic<bool> cancelled = cancel;
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;
    auto responses = Tasks::Decode(
        executor, *tokenizer_, stop_token_detector, /*num_output_candidates=*/2,
        benchmark_info, sampler.get(), random_state_,
        RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
        SuppressTokensConfig::Default(), /*constraint=*/nullptr,
        std::move(decoded_ids.Value()), callback, &cancelled);
    EXPECT_THAT(executor.prefill_random_states_,
                ElementsAre(&random_state_, &random_state_));
    return responses;
  };

  // Normal completion and cancellation both re-pend the last sampled tokens via
  // `PrefillLastSampledTokens`, lending the session's random state.
  EXPECT_OK(run_decode(/*expected_pending_tokens=*/{0, 0}, /*cancel=*/false));
  EXPECT_THAT(
      run_decode(/*expected_pending_tokens=*/{224, 90}, /*cancel=*/true),
      StatusIs(absl::StatusCode::kCancelled));
}

TEST_F(TasksCustomSamplingTest, DecodeCustomSamplingWithConstrainedDecoding) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TopPSampler> sampler,
      TopPSampler::Create(/*k=*/1, /*p=*/0.5, /*temperature=*/1.0,
                          /*batch_size=*/2, /*sequence_size=*/1));

  // Fake constraint that expects " How's it".
  std::vector<int> expected_token_ids = {224, 24, 8, 66, 0};
  auto constraint = std::make_unique<FakeConstraint>(expected_token_ids,
                                                     /*vocabulary_size=*/2560);

  // Vocab size needs to at least be larger than the largest token id 2295.
  auto executor = CreateFakeLlmExecutor(
      // The expected prefill tokens that after stop tokens are found in
      // decoding with CustomSampling. That is, the last sampled tokens at stop
      // condition.
      /*prefill_tokens=*/{{2}, {0, 0}},
      // " How's it going?!" for both two batches because the constraint is
      // applied.
      /*decode_tokens=*/{{224, 224},
                         {24, 24},
                         {8, 8},
                         {66, 66},
                         {246, 246},
                         {18, 18},
                         {2295, 2295},
                         {2294, 2294},
                         {0, 0}}

  );

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill with <bos> token.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  auto decoded_ids = CreateTensorBuffer<int>({2, 1});
  ASSERT_TRUE(decoded_ids.HasValue());
  // Populate with the last pre-filled token.
  decoded_ids->Write<int>({224, 224});
  StopTokenDetector stop_token_detector(2);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(executor, *tokenizer_, stop_token_detector,
                    /*num_output_candidates=*/2, benchmark_info, sampler.get(),
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(), constraint.get(),
                    std::move(decoded_ids.Value()), /*callback=*/callback,
                    /*cancelled=*/nullptr));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
  EXPECT_EQ(task_responses.GetTexts().size(), 2);
  // First candidate: " How's it".
  EXPECT_EQ(task_responses.GetTexts()[0], "How's it");
  // Second candidate: " How's it".
  EXPECT_EQ(task_responses.GetTexts()[1], "How's it");
}

TEST_F(TasksCustomSamplingTest,
       DecodeCustomSamplingWithPartialBytePairEncodingTokens) {
  ASSERT_OK_AND_ASSIGN(
      auto sampler, TopPSampler::Create(/*k=*/1, /*p=*/0.5,
                                        /*temperature=*/0.0,
                                        /*batch_size=*/2, /*sequence_size=*/1));

  // <432, 416> --> "km²"
  // <432, 414> --> "°"
  auto executor = CreateFakeLlmExecutor(
      // The expected prefill tokens that after stop tokens are found in
      // decoding with CustomSampling. That is, the last sampled tokens at stop
      // condition.
      /*prefill_tokens=*/{{2}, {0, 0}},
      /*decode_tokens=*/{{345, 345}, {347, 432}, {432, 414}, {416, 0}, {0, 0}});

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(
      auto token_ids_buffer,
      gemma3_tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  StopTokenDetector stop_token_detector(2);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));
  auto decoded_ids = CreateTensorBuffer<int>({2, 1});
  ASSERT_TRUE(decoded_ids.HasValue());
  decoded_ids->Write<int>({345, 345});

  std::vector<std::string> step_results;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(executor, *gemma3_tokenizer_, stop_token_detector,
                    /*num_output_candidates=*/2, benchmark_info, sampler.get(),
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, std::move(decoded_ids.Value()),
                    /*callback=*/callback,
                    /*cancelled=*/nullptr));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
  EXPECT_EQ(task_responses.GetTexts().size(), 2);
  EXPECT_EQ(task_responses.GetTexts()[0], "km²");
  EXPECT_EQ(task_responses.GetTexts()[1], "k°");
}

TEST_F(TasksCustomSamplingTest,
       ScoreCustomSamplingSingleBatchWithoutTokenLengths) {
  const auto responses_without_token_lengths = ApplyScore(
      /*prefill_tokens=*/{{2}},
      /*decode_tokens=*/{{90}, {547}, {58}, {735}, {210}, {466}, {2294}, {0}},
      /*vocab_size=*/2560,
      /*batch_size=*/1, /*target_texts=*/{"Hello World!"},
      /*store_token_lengths=*/false);
  ASSERT_OK(responses_without_token_lengths);
  // Expect a single output candidate.
  EXPECT_EQ(responses_without_token_lengths->GetScores().size(), 1);
  // The fake executor returns the decode tokens deterministically.
  // This corresponds to the log probability of the target text "Hello World!"
  // being generated by the model. The log probability is 0.0f because the
  // decode tokens are the same as the target text.
  EXPECT_EQ(responses_without_token_lengths->GetScores()[0], 0.0f);
  EXPECT_FALSE(responses_without_token_lengths->GetTokenLengths().has_value());
  ASSERT_TRUE(responses_without_token_lengths->GetTokenScores().has_value());
  EXPECT_EQ(responses_without_token_lengths->GetTokenScores()->size(), 1);
  EXPECT_EQ(responses_without_token_lengths->GetTokenScores()->at(0).size(), 7);
  EXPECT_THAT(responses_without_token_lengths->GetTokenScores()->at(0),
              testing::Each(0.0f));
}

TEST_F(TasksCustomSamplingTest,
       ScoreCustomSamplingSingleBatchWithTokenLengths) {
  const auto responses_with_token_lengths = ApplyScore(
      /*prefill_tokens=*/{{2}},
      /*decode_tokens=*/{{90}, {547}, {58}, {735}, {210}, {466}, {2294}, {0}},
      /*vocab_size=*/2560,
      /*batch_size=*/1, /*target_texts=*/{"Hello World!"},
      /*store_token_lengths=*/true);
  ASSERT_OK(responses_with_token_lengths);
  // Expect a single output candidate.
  EXPECT_EQ(responses_with_token_lengths->GetScores().size(), 1);
  // The fake executor returns the decode tokens deterministically.
  // This corresponds to the log probability of the target text "Hello World!"
  // being generated by the model. The log probability is 0.0f because the
  // decode tokens are the same as the target text.
  EXPECT_EQ(responses_with_token_lengths->GetScores()[0], 0.0f);
  EXPECT_TRUE(responses_with_token_lengths->GetTokenLengths().has_value());
  EXPECT_EQ(responses_with_token_lengths->GetTokenLengths()->size(), 1);
  EXPECT_EQ((*responses_with_token_lengths->GetTokenLengths())[0], 7);
  ASSERT_TRUE(responses_with_token_lengths->GetTokenScores().has_value());
  EXPECT_EQ(responses_with_token_lengths->GetTokenScores()->size(), 1);
  EXPECT_EQ(responses_with_token_lengths->GetTokenScores()->at(0).size(), 7);
  EXPECT_THAT(responses_with_token_lengths->GetTokenScores()->at(0),
              testing::Each(0.0f));
}

TEST_F(TasksCustomSamplingTest,
       ScoreCustomSamplingMultiBatchWithoutTokenLengths) {
  const auto task_responses_without_token_lengths = ApplyScore(
      /*prefill_tokens=*/{{2}},
      /*decode_tokens=*/
      {{224, 90},
       {24, 547},
       {8, 58},
       {66, 735},
       {246, 210},
       {18, 466},
       {2295, 2294},
       {2294, 0},
       {0, 0}},
      /*vocab_size=*/2560,
      /*batch_size=*/2, /*target_texts=*/{"How's it going?", "Hello World!"},
      /*store_token_lengths=*/false);
  ASSERT_OK(task_responses_without_token_lengths);
  EXPECT_EQ(task_responses_without_token_lengths->GetTaskState(),
            TaskState::kDone);
  // Expect a single output candidate.
  EXPECT_EQ(task_responses_without_token_lengths->GetScores().size(), 2);
  // The fake executor returns the decode tokens deterministically.
  // These correspond to the log probabilities of the target texts
  // "How's it going?" and "Hello World!" being generated by the model. The
  // log probabilities are 0.0f because the decode tokens are the same as the
  // target texts.
  EXPECT_EQ(task_responses_without_token_lengths->GetScores()[0], 0.0f);
  EXPECT_EQ(task_responses_without_token_lengths->GetScores()[1], 0.0f);
  EXPECT_FALSE(
      task_responses_without_token_lengths->GetTokenLengths().has_value());
  ASSERT_TRUE(
      task_responses_without_token_lengths->GetTokenScores().has_value());
  EXPECT_EQ(task_responses_without_token_lengths->GetTokenScores()->size(), 2);
  EXPECT_EQ(
      task_responses_without_token_lengths->GetTokenScores()->at(0).size(), 7);
  EXPECT_THAT(task_responses_without_token_lengths->GetTokenScores()->at(0),
              testing::Each(0.0f));
  EXPECT_EQ(
      task_responses_without_token_lengths->GetTokenScores()->at(1).size(), 7);
  EXPECT_THAT(task_responses_without_token_lengths->GetTokenScores()->at(1),
              testing::Each(0.0f));
}

TEST_F(TasksCustomSamplingTest, ScoreSingleTokenTargetsInOneDecodeStep) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> how_ids,
                       tokenizer_->TextToTokenIds("How"));
  ASSERT_OK_AND_ASSIGN(std::vector<int> it_ids,
                       tokenizer_->TextToTokenIds("it"));
  ASSERT_EQ(how_ids.size(), 1);
  ASSERT_EQ(it_ids.size(), 1);

  // The fake executor allows a single decode step, which puts all of the
  // probability on "How".
  ASSERT_OK_AND_ASSIGN(
      const Responses responses,
      ApplyScore(/*prefill_tokens=*/{{2}}, /*decode_tokens=*/{{how_ids[0]}},
                 /*vocab_size=*/2560, /*batch_size=*/1,
                 /*target_texts=*/{"How", "it"},
                 /*store_token_lengths=*/true));
  EXPECT_EQ(responses.GetTaskState(), TaskState::kDone);
  EXPECT_THAT(responses.GetScores(),
              ElementsAre(0.0f, -std::numeric_limits<float>::infinity()));
  EXPECT_THAT(responses.GetTokenLengths(),
              testing::Optional(ElementsAre(1, 1)));
  ASSERT_TRUE(responses.GetTokenScores().has_value());
  EXPECT_THAT(
      *responses.GetTokenScores(),
      ElementsAre(ElementsAre(0.0f),
                  ElementsAre(-std::numeric_limits<float>::infinity())));
}

// A fake executor with a compact output logits head whose vocab size differs
// from the tokenizer vocab size. Records the token IDs fed into DecodeLogits
// at each step so tests can verify original tokenizer IDs are preserved.
class TrimmedHeadFakeLlmExecutor : public FakeLlmExecutor {
 public:
  TrimmedHeadFakeLlmExecutor(
      int output_vocab_size,
      const std::vector<std::vector<int>>& prefill_tokens,
      std::vector<std::vector<float>> step_logits, int batch_size = 1,
      bool report_vocab_size = true)
      : FakeLlmExecutor(output_vocab_size, prefill_tokens,
                        /*decode_tokens_set=*/{}, batch_size),
        output_vocab_size_(output_vocab_size),
        batch_size_(batch_size),
        report_vocab_size_(report_vocab_size),
        step_logits_(std::move(step_logits)) {}

  absl::StatusOr<int> GetVocabSize() override {
    if (!report_vocab_size_) {
      return absl::UnimplementedError("Vocab size unavailable.");
    }
    return FakeLlmExecutor::GetVocabSize();
  }

  absl::StatusOr<litert::TensorBuffer> DecodeLogits(
      const ExecutorInputs& inputs) override {
    const int call_idx = decode_logits_calls_++;
    if (call_idx >= static_cast<int>(step_logits_.size())) {
      return absl::OutOfRangeError("Unexpected DecodeLogits call.");
    }
    ABSL_ASSIGN_OR_RETURN(const litert::TensorBuffer* text_token_ids,
                          inputs.GetTextTokenIdsPtr());
    litert::Expected<absl::Span<int>> input_span =
        ReferTensorBufferAsSpan<int>(*text_token_ids);
    if (!input_span.HasValue()) {
      return absl::InternalError("Failed to read input token IDs.");
    }
    recorded_inputs_.emplace_back(input_span->begin(), input_span->end());

    litert::Expected<litert::TensorBuffer> logits_buffer =
        CopyToTensorBuffer<float>(step_logits_[call_idx],
                                  {batch_size_, 1, output_vocab_size_});
    if (!logits_buffer.HasValue()) {
      return absl::InternalError("Failed to create logits tensor buffer.");
    }
    return std::move(logits_buffer.Value());
  }

  int decode_logits_calls() const { return decode_logits_calls_; }
  const std::vector<std::vector<int>>& recorded_inputs() const {
    return recorded_inputs_;
  }

 private:
  int output_vocab_size_;
  int batch_size_;
  bool report_vocab_size_;
  std::vector<std::vector<float>> step_logits_;
  int decode_logits_calls_ = 0;
  std::vector<std::vector<int>> recorded_inputs_;
};

float LogSumExp(absl::Span<const float> values) {
  float sum = 0.0f;
  for (float v : values) {
    sum += std::exp(v);
  }
  return std::log(sum);
}

absl::StatusOr<Responses> PrefillBosAndScore(
    TrimmedHeadFakeLlmExecutor& executor, Tokenizer& tokenizer,
    RandomState& random_state, const std::vector<absl::string_view>& targets,
    absl::Span<const int> output_vocab_token_ids, int batch_size = 1) {
  std::optional<BenchmarkInfo> benchmark_info;
  ABSL_ASSIGN_OR_RETURN(litert::TensorBuffer prefill_buf,
                        tokenizer.TokenIdsToTensorBuffer({2}));
  ExecutorInputs prefill_inputs(ExecutorTextData(std::move(prefill_buf)),
                                std::nullopt, std::nullopt);
  ABSL_RETURN_IF_ERROR(Tasks::Prefill(executor, prefill_inputs,
                                      /*wait_for_completion=*/true,
                                      benchmark_info, random_state)
                           .status());
  litert::Expected<litert::TensorBuffer> decoded_ids =
      CopyToTensorBuffer<int>(std::vector<int>(batch_size, 2), {batch_size, 1});
  if (!decoded_ids.HasValue()) {
    return absl::InternalError("Failed to create decoded_ids.");
  }
  return Tasks::Score(executor, tokenizer, targets, /*temperature=*/1.0f,
                      std::move(decoded_ids.Value()),
                      /*store_token_lengths=*/true, output_vocab_token_ids);
}

TEST_F(TasksCustomSamplingTest, ScoreSingleTokenTargetsWithOutputVocabIds) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> how_ids,
                       tokenizer_->TextToTokenIds("How"));
  ASSERT_OK_AND_ASSIGN(std::vector<int> it_ids,
                       tokenizer_->TextToTokenIds("it"));
  ASSERT_EQ(how_ids.size(), 1);
  ASSERT_EQ(it_ids.size(), 1);

  // Compact 3-row output head: row 0 = "it", row 1 = "How", row 2 = unused.
  const std::vector<int> output_vocab_token_ids = {it_ids[0], how_ids[0], 999};
  const std::vector<float> logits = {0.0f, 2.0f, 1.0f};
  TrimmedHeadFakeLlmExecutor executor(/*output_vocab_size=*/3,
                                      /*prefill_tokens=*/{{2}}, {logits});
  ASSERT_OK_AND_ASSIGN(
      const Responses responses,
      PrefillBosAndScore(executor, *tokenizer_, random_state_, {"How", "it"},
                         output_vocab_token_ids));
  EXPECT_EQ(executor.decode_logits_calls(), 1);
  const float log_z = LogSumExp(logits);
  EXPECT_THAT(responses.GetScores(),
              ElementsAre(FloatNear(2.0f - log_z, 1e-5f),
                          FloatNear(0.0f - log_z, 1e-5f)));
  EXPECT_THAT(responses.GetTokenLengths(), Optional(ElementsAre(1, 1)));
  // Responses still report the original tokenizer token IDs.
  EXPECT_THAT(responses.GetTokenIds(),
              ElementsAre(ElementsAre(how_ids[0]), ElementsAre(it_ids[0])));
}

TEST_F(TasksCustomSamplingTest,
       ScoreMultiTokenTargetWithOutputVocabIdsPreservesOriginalInputIds) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> hows_ids,
                       tokenizer_->TextToTokenIds("How'"));
  ASSERT_EQ(hows_ids.size(), 2);

  // Compact 3-row output head: row 0 = unused, row 1 = "'", row 2 = "How".
  const std::vector<int> output_vocab_token_ids = {999, hows_ids[1],
                                                   hows_ids[0]};
  const std::vector<float> step0_logits = {0.0f, 1.0f, 3.0f};
  const std::vector<float> step1_logits = {0.5f, 2.5f, -0.5f};
  TrimmedHeadFakeLlmExecutor executor(/*output_vocab_size=*/3,
                                      /*prefill_tokens=*/{{2}},
                                      {step0_logits, step1_logits});
  ASSERT_OK_AND_ASSIGN(
      const Responses responses,
      PrefillBosAndScore(executor, *tokenizer_, random_state_, {"How'"},
                         output_vocab_token_ids));
  EXPECT_EQ(executor.decode_logits_calls(), 2);
  // Step 1 must feed the original tokenizer ID for "How", not compact row 2.
  ASSERT_EQ(executor.recorded_inputs().size(), 2);
  EXPECT_THAT(executor.recorded_inputs()[1], ElementsAre(hows_ids[0]));

  const float expected_step0 = 3.0f - LogSumExp(step0_logits);
  const float expected_step1 = 2.5f - LogSumExp(step1_logits);
  EXPECT_THAT(responses.GetScores(),
              ElementsAre(FloatNear(expected_step0 + expected_step1, 1e-5f)));
  EXPECT_THAT(responses.GetTokenScores(),
              Optional(ElementsAre(ElementsAre(FloatNear(expected_step0, 1e-5f),
                                               FloatNear(expected_step1,
                                                         1e-5f)))));
  EXPECT_THAT(responses.GetTokenLengths(), Optional(ElementsAre(2)));
  EXPECT_THAT(responses.GetTokenIds(),
              ElementsAre(ElementsAre(hows_ids[0], hows_ids[1])));
}

TEST_F(TasksCustomSamplingTest,
       ScoreMultiBatchUnequalLengthTargetsWithOutputVocabIds) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> how_ids,
                       tokenizer_->TextToTokenIds("How"));
  ASSERT_OK_AND_ASSIGN(std::vector<int> hows_ids,
                       tokenizer_->TextToTokenIds("How'"));
  ASSERT_EQ(how_ids.size(), 1);
  ASSERT_EQ(hows_ids.size(), 2);

  // Compact 3-row output head omitting token ID 0: row 0 = unused, row 1 = "'",
  // row 2 = "How". Exercises batch_size == 2 padding on the shorter target.
  const std::vector<int> output_vocab_token_ids = {999, hows_ids[1],
                                                   hows_ids[0]};
  const std::vector<float> step0_logits = {
      0.0f, 1.0f, 3.0f,  // batch 0 ("How")
      0.0f, 1.0f, 2.0f,  // batch 1 ("How'")
  };
  const std::vector<float> step1_logits = {
      0.0f, 0.0f, 0.0f,   // batch 0 (padded, ignored)
      0.5f, 2.5f, -0.5f,  // batch 1 ("'")
  };
  TrimmedHeadFakeLlmExecutor executor(
      /*output_vocab_size=*/3, /*prefill_tokens=*/{{2}},
      {step0_logits, step1_logits}, /*batch_size=*/2);
  ASSERT_OK_AND_ASSIGN(
      const Responses responses,
      PrefillBosAndScore(executor, *tokenizer_, random_state_, {"How", "How'"},
                         output_vocab_token_ids, /*batch_size=*/2));
  EXPECT_EQ(executor.decode_logits_calls(), 2);
  const float log_z_b0 = LogSumExp({0.0f, 1.0f, 3.0f});
  const float log_z_b1_s0 = LogSumExp({0.0f, 1.0f, 2.0f});
  const float log_z_b1_s1 = LogSumExp({0.5f, 2.5f, -0.5f});
  EXPECT_THAT(responses.GetScores(),
              ElementsAre(FloatNear(3.0f - log_z_b0, 1e-5f),
                          FloatNear((2.0f - log_z_b1_s0) + (2.5f - log_z_b1_s1),
                                    1e-5f)));
  EXPECT_THAT(responses.GetTokenLengths(), Optional(ElementsAre(1, 2)));
}

struct TrimmedScoreAttempt {
  absl::StatusOr<Responses> responses;
  int decode_logits_calls = 0;
};

TrimmedScoreAttempt RunTrimmedHeadScoreAttempt(
    Tokenizer& tokenizer, int executor_vocab_size,
    absl::Span<const int> output_vocab_token_ids,
    const std::vector<absl::string_view>& targets, bool report_vocab_size,
    int num_steps) {
  std::vector<std::vector<float>> steps(
      num_steps, std::vector<float>(executor_vocab_size, 0.0f));
  TrimmedHeadFakeLlmExecutor executor(
      executor_vocab_size, /*prefill_tokens=*/{{2}}, std::move(steps),
      /*batch_size=*/1, report_vocab_size);
  litert::Expected<litert::TensorBuffer> decoded_ids =
      CopyToTensorBuffer<int>({2}, {1, 1});
  if (!decoded_ids.HasValue()) {
    return {absl::InternalError("Failed to create decoded_ids."), 0};
  }
  absl::StatusOr<Responses> responses = Tasks::Score(
      executor, tokenizer, targets, /*temperature=*/1.0f,
      std::move(decoded_ids.Value()), /*store_token_lengths=*/false,
      output_vocab_token_ids);
  return {std::move(responses), executor.decode_logits_calls()};
}

TEST_F(TasksCustomSamplingTest, ScoreRejectsTargetTokenNotInOutputVocab) {
  TrimmedScoreAttempt attempt = RunTrimmedHeadScoreAttempt(
      *tokenizer_, /*executor_vocab_size=*/2, {10, 20}, {"How"},
      /*report_vocab_size=*/true, /*num_steps=*/1);
  EXPECT_THAT(attempt.responses, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(attempt.decode_logits_calls, 0);
}

TEST_F(TasksCustomSamplingTest, ScoreRejectsOutputVocabSizeMismatchPreDecode) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> how_ids,
                       tokenizer_->TextToTokenIds("How"));
  ASSERT_EQ(how_ids.size(), 1);
  TrimmedScoreAttempt attempt = RunTrimmedHeadScoreAttempt(
      *tokenizer_, /*executor_vocab_size=*/3, {how_ids[0], 20}, {"How"},
      /*report_vocab_size=*/true, /*num_steps=*/1);
  EXPECT_THAT(attempt.responses, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(attempt.decode_logits_calls, 0);
}

TEST_F(TasksCustomSamplingTest, ScoreRejectsDuplicateOutputVocabTokenId) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> how_ids,
                       tokenizer_->TextToTokenIds("How"));
  ASSERT_EQ(how_ids.size(), 1);
  TrimmedScoreAttempt attempt = RunTrimmedHeadScoreAttempt(
      *tokenizer_, /*executor_vocab_size=*/2, {how_ids[0], how_ids[0]}, {"How"},
      /*report_vocab_size=*/true, /*num_steps=*/1);
  EXPECT_THAT(attempt.responses, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(attempt.decode_logits_calls, 0);
}

TEST_F(TasksCustomSamplingTest, ScoreRejectsNegativeOutputVocabTokenId) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> how_ids,
                       tokenizer_->TextToTokenIds("How"));
  ASSERT_EQ(how_ids.size(), 1);
  TrimmedScoreAttempt attempt = RunTrimmedHeadScoreAttempt(
      *tokenizer_, /*executor_vocab_size=*/2, {how_ids[0], -1}, {"How"},
      /*report_vocab_size=*/true, /*num_steps=*/1);
  EXPECT_THAT(attempt.responses, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(attempt.decode_logits_calls, 0);
}

TEST_F(TasksCustomSamplingTest,
       ScoreRejectsSingleTokenLogitsDimensionMismatchPostDecode) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> how_ids,
                       tokenizer_->TextToTokenIds("How"));
  ASSERT_OK_AND_ASSIGN(std::vector<int> it_ids,
                       tokenizer_->TextToTokenIds("it"));
  ASSERT_EQ(how_ids.size(), 1);
  ASSERT_EQ(it_ids.size(), 1);
  TrimmedScoreAttempt attempt = RunTrimmedHeadScoreAttempt(
      *tokenizer_, /*executor_vocab_size=*/3, {how_ids[0], it_ids[0]},
      {"How", "it"}, /*report_vocab_size=*/false, /*num_steps=*/1);
  EXPECT_THAT(
      attempt.responses,
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("does not match model logits dimension")));
  EXPECT_EQ(attempt.decode_logits_calls, 1);
}

TEST_F(TasksCustomSamplingTest,
       ScoreRejectsMultiTokenLogitsDimensionMismatchPostDecode) {
  ASSERT_OK_AND_ASSIGN(std::vector<int> hows_ids,
                       tokenizer_->TextToTokenIds("How'"));
  ASSERT_EQ(hows_ids.size(), 2);
  TrimmedScoreAttempt attempt = RunTrimmedHeadScoreAttempt(
      *tokenizer_, /*executor_vocab_size=*/3, {hows_ids[0], hows_ids[1]},
      {"How'"}, /*report_vocab_size=*/false, /*num_steps=*/2);
  EXPECT_THAT(
      attempt.responses,
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("does not match model logits dimension")));
  EXPECT_EQ(attempt.decode_logits_calls, 1);
}

TEST_F(TasksCustomSamplingTest, ScoreCustomSamplingMultiBatchWithTokenLengths) {
  const auto task_responses_with_token_lengths = ApplyScore(
      /*prefill_tokens=*/{{2}},
      /*decode_tokens=*/
      {{224, 90},
       {24, 547},
       {8, 58},
       {66, 735},
       {246, 210},
       {18, 466},
       {2295, 2294},
       {2294, 0},
       {0, 0}},
      /*vocab_size=*/2560,
      /*batch_size=*/2, /*target_texts=*/{"How's it going?", "Hello World!"},
      /*store_token_lengths=*/true);
  ASSERT_OK(task_responses_with_token_lengths);
  EXPECT_EQ(task_responses_with_token_lengths->GetTaskState(),
            TaskState::kDone);
  // Expect a single output candidate.
  EXPECT_EQ(task_responses_with_token_lengths->GetScores().size(), 2);
  // The fake executor returns the decode tokens deterministically.
  // These correspond to the log probabilities of the target texts
  // "How's it going?" and "Hello World!" being generated by the model. The
  // log probabilities are 0.0f because the decode tokens are the same as the
  // target texts.
  EXPECT_EQ(task_responses_with_token_lengths->GetScores()[0], 0.0f);
  EXPECT_EQ(task_responses_with_token_lengths->GetScores()[1], 0.0f);
  EXPECT_TRUE(task_responses_with_token_lengths->GetTokenLengths().has_value());
  EXPECT_EQ(task_responses_with_token_lengths->GetTokenLengths()->size(), 2);
  EXPECT_EQ((*task_responses_with_token_lengths->GetTokenLengths())[0], 7);
  EXPECT_EQ((*task_responses_with_token_lengths->GetTokenLengths())[1], 7);
  ASSERT_TRUE(task_responses_with_token_lengths->GetTokenScores().has_value());
  EXPECT_EQ(task_responses_with_token_lengths->GetTokenScores()->size(), 2);
  EXPECT_EQ(task_responses_with_token_lengths->GetTokenScores()->at(0).size(),
            7);
  EXPECT_THAT(task_responses_with_token_lengths->GetTokenScores()->at(0),
              testing::Each(0.0f));
  EXPECT_EQ(task_responses_with_token_lengths->GetTokenScores()->at(1).size(),
            7);
  EXPECT_THAT(task_responses_with_token_lengths->GetTokenScores()->at(1),
              testing::Each(0.0f));
  EXPECT_EQ(task_responses_with_token_lengths->GetTokenIds().size(), 2);
  EXPECT_THAT(task_responses_with_token_lengths->GetTokenIds()[0],
              ElementsAre(224, 24, 8, 66, 246, 18, 2295));
  EXPECT_THAT(task_responses_with_token_lengths->GetTokenIds()[1],
              ElementsAre(90, 547, 58, 735, 210, 466, 2294));
}

TEST_F(TasksCustomSamplingTest, DecodeCustomSamplingReachMaxNumTokens) {
  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2}, {8, 58}},
      /*decode_tokens=*/{{224, 90},
                         {24, 547},
                         {8, 58},  // Stop here because of max num tokens.
                         {66, 735},
                         {246, 210},
                         {18, 466},
                         {2295, 2294},
                         {2294, 0},
                         {0, 0}});
  // Set the max number of tokens to 4.
  executor.GetMutableExecutorSettings().value()->SetMaxNumTokens(4);

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill with <bos> token.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  ASSERT_OK_AND_ASSIGN(
      auto sampler, TopPSampler::Create(/*k=*/1, /*p=*/0.5, /*temperature=*/1.0,
                                        /*batch_size=*/2, /*sequence_size=*/1));

  auto decoded_ids = CreateTensorBuffer<int>({2, 1});
  ASSERT_TRUE(decoded_ids.HasValue());
  StopTokenDetector stop_token_detector(2);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(executor, *tokenizer_, stop_token_detector,
                    /*num_output_candidates=*/2, benchmark_info, sampler.get(),
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, std::move(decoded_ids.Value()),
                    /*callback=*/callback,
                    /*cancelled=*/nullptr));
  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kMaxNumTokensReached);
  EXPECT_EQ(task_responses.GetTexts().size(), 2);
  // First candidate truncated at max number of tokens: " How's".
  EXPECT_EQ(task_responses.GetTexts()[0], "How's");
  // Second candidate truncated at max number of tokens: " Hello".
  EXPECT_EQ(task_responses.GetTexts()[1], "Hello");
}

TEST_F(TasksCustomSamplingTest, DecodeCustomSamplingWithMaxOutputTokens) {
  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2}, {8, 58}},
      /*decode_tokens=*/{{224, 90},
                         {24, 547},
                         {8, 58},  // Stop here because of max output tokens.
                         {66, 735},
                         {246, 210},
                         {18, 466},
                         {2295, 2294},
                         {2294, 0},
                         {0, 0}});

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill with <bos> token.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  ASSERT_OK_AND_ASSIGN(
      auto sampler, TopPSampler::Create(/*k=*/1, /*p=*/0.5, /*temperature=*/1.0,
                                        /*batch_size=*/2, /*sequence_size=*/1));

  auto decoded_ids = CreateTensorBuffer<int>({2, 1});
  ASSERT_TRUE(decoded_ids.HasValue());
  StopTokenDetector stop_token_detector(2);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(executor, *tokenizer_, stop_token_detector,
                    /*num_output_candidates=*/2, benchmark_info, sampler.get(),
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, std::move(decoded_ids.Value()),
                    /*callback=*/callback,
                    /*cancelled=*/nullptr,
                    /*max_output_tokens=*/3));
  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
  EXPECT_EQ(task_responses.GetTexts().size(), 2);
  // First candidate truncated at max output tokens: " How's".
  EXPECT_EQ(task_responses.GetTexts()[0], "How's");
  // Second candidate truncated at max output tokens: " Hello".
  EXPECT_EQ(task_responses.GetTexts()[1], "Hello");
}

TEST_F(TasksCustomSamplingTest, DecodeCustomSamplingStreaming) {
  ASSERT_OK_AND_ASSIGN(
      auto sampler, TopPSampler::Create(/*k=*/1, /*p=*/0.5, /*temperature=*/1.0,
                                        /*batch_size=*/2, /*sequence_size=*/1));

  auto decoded_ids = CreateTensorBuffer<int>({2, 1});
  ASSERT_TRUE(decoded_ids.HasValue());
  std::optional<BenchmarkInfo> benchmark_info;

  StopTokenDetector stop_token_detector(2);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2295, 2294}));

  std::vector<std::string> responses(2);
  absl::Status status;
  bool done = false;
  auto executor = CreateFakeLlmExecutor(
      // The expected prefill tokens that after stop tokens are found in
      // decoding with CustomSampling. That is, the last sampled tokens at stop
      // condition.
      /*prefill_tokens=*/{{2}, {2294, 0}},
      // " How's it going?!" and " Hello World!" followed by the stop token id
      // (0)
      /*decode_tokens=*/
      {{224, 90},
       {24, 547},
       {8, 58},
       {66, 735},
       {246, 210},
       {18, 466},
       {2295, 2294},
       {2294, 0},  // should stop decoding here
       {0, 0}},
      /*vocab_size=*/2560,
      /*batch_size=*/2);

  // Run prefill with <bos> token.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      CreateTestCallback(responses, status, done);

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(executor, *tokenizer_, stop_token_detector,
                    /*num_output_candidates=*/2, benchmark_info, sampler.get(),
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, std::move(decoded_ids.Value()),
                    /*callback=*/callback,
                    /*cancelled=*/nullptr));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);

  callback(task_responses);
  // First candidate: " How's it going" - ("?!") are stop tokens that is not
  // included in the output.
  EXPECT_EQ(responses[0], "How's it going");
  // Second candidate: " Hello World!"
  EXPECT_EQ(responses[1], "Hello World!");
}

TEST_F(TasksCustomSamplingTest,
       DecodeCustomSamplingStreamingReachMaxNumTokens) {
  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2}, {8, 58}},
      /*decode_tokens=*/{{224, 90},
                         {24, 547},
                         {8, 58},  // Stop here because of max num tokens.
                         {66, 735},
                         {246, 210},
                         {18, 466},
                         {2295, 2294},
                         {2294, 0},
                         {0, 0}});
  // Set the max number of tokens to 4.
  executor.GetMutableExecutorSettings().value()->SetMaxNumTokens(4);

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill with <bos> token.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  ASSERT_OK_AND_ASSIGN(
      auto sampler, TopPSampler::Create(/*k=*/1, /*p=*/0.5, /*temperature=*/1.0,
                                        /*batch_size=*/2, /*sequence_size=*/1));

  auto decoded_ids = CreateTensorBuffer<int>({2, 1});
  ASSERT_TRUE(decoded_ids.HasValue());

  StopTokenDetector stop_token_detector(2);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));

  absl::Status status;
  std::vector<std::string> responses(2);
  bool done = false;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      CreateTestCallback(responses, status, done);

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(executor, *tokenizer_, stop_token_detector,
                    /*num_output_candidates=*/2, benchmark_info, sampler.get(),
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, std::move(decoded_ids.Value()),
                    /*callback=*/callback,
                    /*cancelled=*/nullptr));
  callback(task_responses);

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kMaxNumTokensReached);

  // First candidate truncated at max number of tokens: " How's".
  EXPECT_EQ(responses[0], "How's");
  // Second candidate truncated at max number of tokens: " Hello".
  EXPECT_EQ(responses[1], "Hello");
}

TEST_F(TasksCustomSamplingTest,
       DecodeCustomSamplingStreamingWithMaxOutputTokens) {
  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2}, {8, 58}},
      /*decode_tokens=*/{{224, 90},
                         {24, 547},
                         {8, 58},  // Stop here because of max output tokens.
                         {66, 735},
                         {246, 210},
                         {18, 466},
                         {2295, 2294},
                         {2294, 0},
                         {0, 0}});

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill with <bos> token.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  ASSERT_OK_AND_ASSIGN(
      auto sampler, TopPSampler::Create(/*k=*/1, /*p=*/0.5, /*temperature=*/1.0,
                                        /*batch_size=*/2, /*sequence_size=*/1));

  auto decoded_ids = CreateTensorBuffer<int>({2, 1});
  ASSERT_TRUE(decoded_ids.HasValue());

  StopTokenDetector stop_token_detector(2);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));

  absl::Status status;
  std::vector<std::string> responses(2);
  bool done = false;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      CreateTestCallback(responses, status, done);

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(executor, *tokenizer_, stop_token_detector,
                    /*num_output_candidates=*/2, benchmark_info, sampler.get(),
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, std::move(decoded_ids.Value()),
                    /*callback=*/callback,
                    /*cancelled=*/nullptr,
                    /*max_output_tokens=*/3));
  callback(task_responses);

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);

  // First candidate truncated at max output tokens: " How's".
  EXPECT_EQ(responses[0], "How's");
  // Second candidate truncated at max output tokens: " Hello".
  EXPECT_EQ(responses[1], "Hello");
}

TEST_F(TasksCustomSamplingTest, DecodeComplexStopTokenDetector) {
  ASSERT_OK_AND_ASSIGN(
      auto sampler, TopPSampler::Create(/*k=*/1, /*p=*/0.5, /*temperature=*/1.0,
                                        /*batch_size=*/2, /*sequence_size=*/1));

  auto decoded_ids = CreateTensorBuffer<int>({2, 1});
  ASSERT_TRUE(decoded_ids.HasValue());
  std::optional<BenchmarkInfo> benchmark_info;
  StopTokenDetector stop_token_detector(2);
  // This is only a partial stop token sequence matched for the first batch.
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({24, 8, 9}));
  // This is a partial stop token sequence matched for the first batch,
  // overlapping with the previous stop token sequence.
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({224, 24, 9}));
  // This is a full stop token sequence matched for the first batch
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));

  // This will be a full match for the second batch.
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({90, 547, 58}));
  // This will be a partial match for the second batch, overlapping with the
  // previous stop token sequence.
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({90, 548}));

  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2}, {0, 0}},
      /*decode_tokens=*/{{224, 90},
                         {24, 547},
                         {8, 58},
                         {66, 735},
                         {246, 210},
                         {18, 466},
                         {2295, 2294},
                         {2294, 0},
                         {0, 0}});

  // Run prefill with <bos> token.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(executor, *tokenizer_, stop_token_detector,
                    /*num_output_candidates=*/2, benchmark_info, sampler.get(),
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(),
                    /*constraint=*/nullptr, std::move(decoded_ids.Value()),
                    /*callback=*/callback,
                    /*cancelled=*/nullptr));

  // Expect two output candidates.
  EXPECT_EQ(task_responses.GetTexts().size(), 2);
  // First candidate: " How's it going?!".
  EXPECT_EQ(task_responses.GetTexts()[0], "How's it going?!");
  // Second candidate: "" since the stop token sequence is matched at
  // the beginning of the second batch.
  EXPECT_EQ(task_responses.GetTexts()[1], "");

  // The scores are equal to 0.0f (log(1.0f)).
  EXPECT_EQ(task_responses.GetScores().size(), 2);
  EXPECT_EQ(task_responses.GetScores()[0], 0.0f);
  // The second candidate doesn't have any tokens decoded so the score is set to
  // -inf.
  EXPECT_EQ(task_responses.GetScores()[1],
            -std::numeric_limits<float>::infinity());
}

TEST_F(TasksCustomSamplingTest, DecodeCustomSamplingStreamingWithCancellation) {
  std::vector<std::vector<int>> decode_tokens;
  for (int i = 0; i < 100; ++i) {
    decode_tokens.push_back({1, 1});
  }
  auto delayed_executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2}, {224, 90}},
      /*decode_tokens=*/{{224, 90},
                         {24, 547},
                         {8, 58},
                         {66, 735},
                         {246, 210},
                         {18, 466},
                         {2295, 2294},
                         {2294, 0},
                         {0, 0}});

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill with <bos> token.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(delayed_executor, inputs,
                           /*wait_for_completion=*/true, benchmark_info,
                           random_state_));

  // Set the delay long enough not to be flaky.
  delayed_executor.SetDecodeDelay(absl::Milliseconds(1000));

  ASSERT_OK_AND_ASSIGN(
      auto sampler, TopPSampler::Create(/*k=*/1, /*p=*/0.5, /*temperature=*/1.0,
                                        /*batch_size=*/2, /*sequence_size=*/1));

  auto decoded_ids = CreateTensorBuffer<int>({2, 1});
  ASSERT_TRUE(decoded_ids.HasValue());

  StopTokenDetector stop_token_detector(2);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));

  std::atomic<bool> cancelled = false;

  ThreadPool pool("test_pool", 1);
  absl::StatusOr<Responses> task_responses;
  absl::Status callback_status;
  std::vector<std::string> responses(2);
  bool done = false;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      CreateTestCallback(responses, callback_status, done,
                         /*delay_on_next=*/true);

  ASSERT_OK(pool.Schedule([&]() {
    task_responses = Tasks::Decode(
        delayed_executor, *tokenizer_, stop_token_detector,

        /*num_output_candidates=*/2, benchmark_info, sampler.get(),
        random_state_, RepetitionPenaltyConfig::Default(),
        NoRepeatNgramConfig::Default(), SuppressTokensConfig::Default(),
        /*constraint=*/nullptr, std::move(decoded_ids.Value()),
        /*callback=*/callback, &cancelled);
    callback(task_responses);
  }));

  // Wait for a short time to ensure the decoding has started.
  absl::SleepFor(absl::Milliseconds(50));

  // Cancel the decoding process.
  cancelled = true;

  ASSERT_OK(pool.WaitUntilDone(absl::Seconds(5)));
  EXPECT_THAT(task_responses,
              testing::status::StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(callback_status,
              testing::status::StatusIs(absl::StatusCode::kCancelled));
}

TEST_F(TasksCustomSamplingTest,
       DecodeCustomSamplingStreamingWithConstrainedDecoding) {
  ASSERT_OK_AND_ASSIGN(
      auto sampler, TopPSampler::Create(/*k=*/1, /*p=*/0.5, /*temperature=*/1.0,
                                        /*batch_size=*/2, /*sequence_size=*/1));

  auto decoded_ids = CreateTensorBuffer<int>({2, 1});
  ASSERT_TRUE(decoded_ids.HasValue());
  // Populate with the last pre-filled token.
  decoded_ids->Write<int>({2, 2});
  absl::Status callback_status;
  std::vector<std::string> responses(2);
  bool done = false;
  std::optional<BenchmarkInfo> benchmark_info;

  // Fake constraint that expects " Hello World".
  std::vector<int> expected_token_ids = {90, 547, 58, 735, 210, 466, 0};
  auto constraint = std::make_unique<FakeConstraint>(expected_token_ids,
                                                     /*vocabulary_size=*/2560);

  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2}, {0, 0}},
      // " Hello World!" for both batch because constraint is set.
      /*decode_tokens=*/{{90, 90},
                         {547, 547},
                         {58, 58},
                         {735, 735},
                         {210, 210},
                         {466, 466},
                         {2294, 2294},  // Stop here because constraint is set.
                         {0, 0},
                         {0, 0}});

  // Run prefill with <bos> token.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  StopTokenDetector stop_token_detector(2);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      CreateTestCallback(responses, callback_status, done);

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(
          executor, *tokenizer_, stop_token_detector,
          /*num_output_candidates=*/2, benchmark_info, sampler.get(),
          random_state_, RepetitionPenaltyConfig::Default(),
          NoRepeatNgramConfig::Default(), SuppressTokensConfig::Default(),
          /*constraint=*/constraint.get(), std::move(decoded_ids.Value()),
          /*callback=*/callback,
          /*cancelled=*/nullptr));
  callback(task_responses);

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);

  EXPECT_EQ(responses[0], "Hello World");
  EXPECT_EQ(responses[1], "Hello World");
}

TEST_F(TasksCustomSamplingTest, DecodeStopTokenAndBPEDetector) {
  ASSERT_OK_AND_ASSIGN(
      auto sampler, TopPSampler::Create(/*k=*/1, /*p=*/0.5,
                                        /*temperature=*/1.0,
                                        /*batch_size=*/2, /*sequence_size=*/1));

  auto tokenizer = std::make_unique<BytePairEncodingTokenizer>();
  // batch 1: 224, 24, 8, 66
  EXPECT_CALL(*tokenizer, TokenIdsToText(ElementsAre(224), false))
      .WillOnce(testing::Return(""));
  EXPECT_CALL(*tokenizer, TokenIdsToText(ElementsAre(224, 24), false))
      .WillOnce(testing::Return(""));
  EXPECT_CALL(*tokenizer, TokenIdsToText(ElementsAre(224, 24, 8), false))
      .WillOnce(testing::Return("BPE"));

  EXPECT_CALL(*tokenizer, TokenIdsToText(ElementsAre(90), false))
      .WillOnce(testing::Return("a"));

  std::optional<BenchmarkInfo> benchmark_info;
  StopTokenDetector stop_token_detector(2);
  // Stop right after the BPE sequence.
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({66}));
  // Partial stop token sequence, no 544 token - should output
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({90, 544}));
  // This will stop the decoding.
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({547, 58}));

  auto executor = CreateFakeLlmExecutor(
      // The expected prefill tokens that after stop tokens are found in
      // decoding with CustomSampling. That is, the last sampled tokens at
      // stop condition.
      /*prefill_tokens=*/{{2}, {66, 735}},
      /*decode_tokens=*/
      {{224, 90},
       {24, 547},
       {8, 58},
       {66, 735},  // Stop here because of BPE.
       {2294, 2294},
       {0, 0}});

  // Run prefill with <bos> token.
  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  auto decoded_ids = CreateTensorBuffer<int>({2, 1});
  ASSERT_TRUE(decoded_ids.HasValue());
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(executor, *tokenizer, stop_token_detector,
                    /*num_output_candidates=*/2, benchmark_info, sampler.get(),
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(), /*constraint=*/nullptr,
                    std::move(decoded_ids.Value()), /*callback=*/callback,
                    /*cancelled=*/nullptr));

  EXPECT_EQ(task_responses.GetTexts().size(), 2);
  EXPECT_EQ(task_responses.GetTexts()[0], "BPE");
  EXPECT_EQ(task_responses.GetTexts()[1], "a");
}

using TasksCallbackTest = TasksTest;

TEST_F(TasksCallbackTest, DecodeStreaming_SuccessfulCompletion) {
  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::Status status;
  std::vector<std::string> responses(kNumOutputCandidates);
  bool done = false;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      CreateTestCallback(responses, status, done);

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor_, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info,
                    /*sampler=*/nullptr, random_state_,
                    RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(), /*constraint=*/nullptr,
                    /*decoded_ids=*/std::nullopt, /*callback=*/callback,
                    /*cancelled=*/nullptr));
  callback(task_responses);

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);

  EXPECT_EQ(responses[0], "How's it going?");
  EXPECT_TRUE(done);
  ASSERT_OK(status);
}

TEST_F(TasksCallbackTest, DecodeStreaming_ErrorCompletion) {
  // Set the max number of tokens to 11 to trigger an error.
  executor_->GetMutableExecutorSettings().value()->SetMaxNumTokens(11);
  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::Status status;
  std::vector<std::string> responses(kNumOutputCandidates);
  bool done = false;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      CreateTestCallback(responses, status, done);

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor_, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info,
                    /*sampler=*/nullptr, random_state_,
                    RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(), /*constraint=*/nullptr,
                    /*decoded_ids=*/std::nullopt, /*callback=*/callback,
                    /*cancelled=*/nullptr));
  callback(task_responses);

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kMaxNumTokensReached);

  EXPECT_EQ(responses[0], "How's");
  EXPECT_TRUE(done);
}

TEST_F(TasksCallbackTest,
       DecodeStreaming_SuccessfulCompletion_WithMultipleCandidates) {
  constexpr int kNumOutputCandidates = 3;
  // Rebuild the executor with multiple output candidates with the same prefill
  // and decode tokens.
  std::vector<std::vector<int>> prefill_tokens = {
      {2, 90, 547, 58, 735, 210, 466, 2294}};
  // "How's it going?", "Hello World", "How's it going?"
  std::vector<std::vector<int>> decode_tokens = {
      {224, 90, 224},  {24, 547, 24}, {8, 58, 8},         {66, 735, 66},
      {246, 210, 246}, {18, 466, 18}, {2295, 2294, 2295}, {2294, 0, 2294}};
  executor_ = std::make_unique<FakeLlmExecutor>(
      /*vocab_size=*/2560, prefill_tokens, decode_tokens, kNumOutputCandidates);

  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::Status status;
  std::vector<std::string> responses(kNumOutputCandidates);
  bool done = false;
  auto callback = CreateTestCallback(responses, status, done);

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor_, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info,
                    /*sampler=*/nullptr, random_state_,
                    RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(), /*constraint=*/nullptr,
                    /*decoded_ids=*/std::nullopt, /*callback=*/callback,
                    /*cancelled=*/nullptr));
  callback(task_responses);

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);

  EXPECT_EQ(responses[0], "How's it going?");
  EXPECT_EQ(responses[1], "Hello World");
  EXPECT_EQ(responses[2], "How's it going?");
  EXPECT_TRUE(done);
  ASSERT_OK(status);
}

TEST_F(TasksTest, DecodeWithThinkingTokenBudget) {
  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));

  std::vector<std::string> step_texts;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      [&](absl::StatusOr<Responses> responses) {
        ASSERT_OK(responses);
        if (responses->GetTaskState() == TaskState::kProcessing) {
          ASSERT_EQ(responses->GetTexts().size(), 1);
          step_texts.push_back(responses->GetTexts()[0]);
        }
      };

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor_, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info,
                    /*sampler=*/nullptr, random_state_,
                    RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(), /*constraint=*/nullptr,
                    /*decoded_ids=*/std::nullopt, /*callback=*/callback,
                    /*cancelled=*/nullptr,
                    /*max_output_tokens=*/std::numeric_limits<int>::max(),
                    /*thinking_token_budget=*/3,
                    /*thinking_end_token_ids=*/{2294}));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);

  EXPECT_EQ(step_texts.size(), 3);
  EXPECT_EQ(step_texts[0], "How");
  EXPECT_EQ(step_texts[1], "'");
  EXPECT_EQ(step_texts[2], "s");
}

TEST_F(TasksTest, DecodeWithThinkingTokenBudgetNotReached) {
  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor_, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info,
                    /*sampler=*/nullptr, random_state_,
                    RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(), /*constraint=*/nullptr,
                    /*decoded_ids=*/std::nullopt, /*callback=*/callback,
                    /*cancelled=*/nullptr,
                    /*max_output_tokens=*/std::numeric_limits<int>::max(),
                    /*thinking_token_budget=*/10,
                    /*thinking_end_token_ids=*/{8}));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
  EXPECT_EQ(task_responses.GetTexts().size(), 1);
  EXPECT_EQ(task_responses.GetTexts()[0], "How's it going?");
}

TEST_F(TasksTest, DecodeWithThinkingTokenBudgetUnlimited) {
  std::optional<BenchmarkInfo> benchmark_info;

  // Run prefill first.
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor_, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor_, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info,
                    /*sampler=*/nullptr, random_state_,
                    RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(), /*constraint=*/nullptr,
                    /*decoded_ids=*/std::nullopt, /*callback=*/callback,
                    /*cancelled=*/nullptr,
                    /*max_output_tokens=*/std::numeric_limits<int>::max(),
                    /*thinking_token_budget=*/-1,
                    /*thinking_end_token_ids=*/{8}));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);
  EXPECT_EQ(task_responses.GetTexts().size(), 1);
  EXPECT_EQ(task_responses.GetTexts()[0], "How's it going?");
}

TEST_F(TasksTest, DecodeWithThinkingTokenBudgetAndUserConstraint) {
  std::vector<int> expected_content_token_ids = {224, 24, 8, 66, 0};
  auto user_constraint = std::make_unique<FakeConstraint>(
      expected_content_token_ids, /*vocabulary_size=*/2560);

  std::vector<std::vector<int>> prefill_tokens = {{2}};
  std::vector<std::vector<int>> decode_tokens = {
      {10}, {11}, {12}, {2294}, {224}, {24}, {8}, {66}, {0}};

  auto executor = std::make_unique<FakeLlmExecutor>(
      /*vocab_size=*/2560, prefill_tokens, decode_tokens, /*batch_size=*/1);

  std::optional<BenchmarkInfo> benchmark_info;

  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto responses,
      Tasks::Decode(*executor, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info, /*sampler=*/nullptr,
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(), user_constraint.get(),
                    /*decoded_ids=*/std::nullopt,
                    /*callback=*/callback, /*cancelled=*/nullptr,
                    /*max_output_tokens=*/std::numeric_limits<int>::max(),
                    /*thinking_token_budget=*/3,
                    /*thinking_end_token_ids=*/{2294}));

  EXPECT_EQ(responses.GetTaskState(), TaskState::kDone);
}

TEST_F(TasksTest, DecodeWithThinkingTokenBudgetUnlimitedAndUserConstraint) {
  std::vector<int> expected_content_token_ids = {224, 24, 8, 66, 0};
  auto user_constraint = std::make_unique<FakeConstraint>(
      expected_content_token_ids, /*vocabulary_size=*/2560);

  std::vector<std::vector<int>> prefill_tokens = {{2}};
  std::vector<std::vector<int>> decode_tokens = {
      {10}, {11}, {12}, {2294}, {224}, {24}, {8}, {66}, {0}};

  auto executor = std::make_unique<FakeLlmExecutor>(
      /*vocab_size=*/2560, prefill_tokens, decode_tokens, /*batch_size=*/1);

  std::optional<BenchmarkInfo> benchmark_info;

  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({0}));
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback = nullptr;

  ASSERT_OK_AND_ASSIGN(
      auto responses,
      Tasks::Decode(*executor, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info, /*sampler=*/nullptr,
                    random_state_, RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(), user_constraint.get(),
                    /*decoded_ids=*/std::nullopt,
                    /*callback=*/callback, /*cancelled=*/nullptr,
                    /*max_output_tokens=*/std::numeric_limits<int>::max(),
                    /*thinking_token_budget=*/-1,
                    /*thinking_end_token_ids=*/{2294}));

  EXPECT_EQ(responses.GetTaskState(), TaskState::kDone);
}

TEST_F(TasksTest, DecodeWithThinkingTokenBudgetAndStartTokens) {
  // Delimiter tokens: 90, 547 (" He", "ll")
  // Thinking tokens: 224, 24, 8 (" How", "'", "s")
  // What would be next if no budget: 66 (" it")
  // Forced end token: 2294
  std::vector<std::vector<int>> prefill_tokens = {{2}};
  std::vector<std::vector<int>> decode_tokens = {{90}, {547}, {224}, {24},
                                                 {8},  {66},  {2294}};

  auto executor = std::make_unique<FakeLlmExecutor>(
      /*vocab_size=*/2560, prefill_tokens, decode_tokens, /*batch_size=*/1);

  std::optional<BenchmarkInfo> benchmark_info;

  std::vector<int> prefill_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(*executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));

  std::vector<std::string> step_texts;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      [&](absl::StatusOr<Responses> responses) {
        ASSERT_OK(responses);
        if (responses->GetTaskState() == TaskState::kProcessing) {
          ASSERT_EQ(responses->GetTexts().size(), 1);
          step_texts.push_back(responses->GetTexts()[0]);
        }
      };

  ASSERT_OK_AND_ASSIGN(
      auto task_responses,
      Tasks::Decode(*executor, *tokenizer_, stop_token_detector,
                    kNumOutputCandidates, benchmark_info,
                    /*sampler=*/nullptr, random_state_,
                    RepetitionPenaltyConfig::Default(),
                    NoRepeatNgramConfig::Default(),
                    SuppressTokensConfig::Default(), /*constraint=*/nullptr,
                    /*decoded_ids=*/std::nullopt, /*callback=*/callback,
                    /*cancelled=*/nullptr,
                    /*max_output_tokens=*/std::numeric_limits<int>::max(),
                    /*thinking_token_budget=*/3,
                    /*thinking_end_token_ids=*/{2294},
                    /*thinking_start_token_ids=*/{90, 547}));

  EXPECT_EQ(task_responses.GetTaskState(), TaskState::kDone);

  // We expect:
  // " He" (90) - start token 1
  // "ll" (547) - start token 2
  // " How" (224) - think 1
  // "'" (24) - think 2
  // "s" (8) - think 3
  // Total 5 tokens before budget hit and forced stop.
  EXPECT_EQ(step_texts.size(), 5);
  EXPECT_EQ(step_texts[0], "He");
  EXPECT_EQ(step_texts[1], "ll");
  EXPECT_EQ(step_texts[2], " How");
  EXPECT_EQ(step_texts[3], "'");
  EXPECT_EQ(step_texts[4], "s");
}

TEST_F(TasksTest, DecodeCancelledDuringStepDoesNotInvokeStreamingCallback) {
  class CancelDuringDecodeExecutor : public FakeLlmExecutor {
   public:
    CancelDuringDecodeExecutor(int vocab_size,
                               std::vector<std::vector<int>> prefill_tokens,
                               std::vector<std::vector<int>> decode_tokens,
                               std::atomic<bool>* cancelled)
        : FakeLlmExecutor(vocab_size, std::move(prefill_tokens),
                          std::move(decode_tokens)),
          cancelled_(cancelled) {}

    absl::StatusOr<std::vector<std::vector<int>>> Decode(
        const ExecutorDecodeParams& decode_params) override {
      auto tokens = FakeLlmExecutor::Decode(decode_params);
      cancelled_->store(true, std::memory_order_release);
      return tokens;
    }

   private:
    std::atomic<bool>* cancelled_;
  };

  std::atomic<bool> cancelled{false};
  CancelDuringDecodeExecutor executor(
      tokenizer_->GetVocabSize(),
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      /*decode_tokens=*/{{224}, {2294}}, &cancelled);

  std::optional<BenchmarkInfo> benchmark_info;
  std::vector<int> prefill_token_ids = {2, 90, 547, 58, 735, 210, 466, 2294};
  ASSERT_OK_AND_ASSIGN(auto token_ids_buffer,
                       tokenizer_->TokenIdsToTensorBuffer(prefill_token_ids));
  ExecutorTextData text_data(std::move(token_ids_buffer));
  ExecutorInputs inputs(std::move(text_data), std::nullopt, std::nullopt);
  ASSERT_OK(Tasks::Prefill(executor, inputs, /*wait_for_completion=*/true,
                           benchmark_info, random_state_));

  constexpr int kNumOutputCandidates = 1;
  StopTokenDetector stop_token_detector(kNumOutputCandidates);
  ASSERT_OK(stop_token_detector.AddStopTokenSequence({2294}));

  int streaming_callbacks = 0;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback =
      [&streaming_callbacks](absl::StatusOr<Responses> responses) {
        ++streaming_callbacks;
      };
  EXPECT_THAT(
      Tasks::Decode(
          executor, *tokenizer_, stop_token_detector, kNumOutputCandidates,
          benchmark_info,
          /*sampler=*/nullptr, random_state_,
          RepetitionPenaltyConfig::Default(), NoRepeatNgramConfig::Default(),
          SuppressTokensConfig::Default(), /*constraint=*/nullptr,
          /*decoded_ids=*/std::nullopt, callback, &cancelled),
      testing::status::StatusIs(absl::StatusCode::kCancelled));
  EXPECT_EQ(streaming_callbacks, 0);
}

}  // namespace
}  // namespace litert::lm
