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

// The statistics line and the state digests of the NVIDIA stateful MTP
// drafter and of its executor (`LITERT_NVIDIA_MTP_POLICY_STATS=1`,
// `LITERT_NVIDIA_MTP_STATE_DIGEST=1`), end to end over the fake models.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"  // from @com_google_absl
#include "absl/log/scoped_mock_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_drafter_executor.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/state_digest.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/nvidia/stateful_mtp/stateful_mtp_drafter.h"
#include "runtime/executor/nvidia/stateful_mtp_e2e_test_utils.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::_;
using ::testing::AllOf;
using ::testing::ContainsRegex;
using ::testing::EndsWith;
using ::testing::HasSubstr;
using ::testing::MatchesRegex;
using ::testing::StartsWith;
using ::testing::status::StatusIs;

// A number as `absl::StrCat` writes a count or a time in milliseconds.
constexpr char kNumber[] = "[0-9.e+-]+";

// The line of the executor, with the token digest or without.
std::string ExecutorLineRegex(bool with_digest) {
  return absl::StrCat(
      "NVIDIA speculative backend policy: decode_calls=", kNumber,
      " decode_ms=", kNumber, " priming_steps=", kNumber,
      " priming_ms=", kNumber, " guard_plain_steps=", kNumber,
      " guard_plain_ms=", kNumber, " plain_steps=", kNumber,
      " plain_ms=", kNumber, " round_calls=", kNumber, " round_ms=", kNumber,
      " emitted=", kNumber, with_digest ? " token_digest=[0-9a-f]{16}" : "");
}

// The line of the drafter, with the digest of the hidden rows or without.
std::string DrafterLineRegex(bool with_digest) {
  return absl::StrCat(
      "StatefulMtpDrafter policy: rounds=", kNumber,
      " rounds_by_drafts=[0-9/]+ verify=[a-z_0-9]+:", kNumber, ":", kNumber,
      " drafter_runs=", kNumber, " drafter_ms=", kNumber, " round_ms=", kNumber,
      " emitted=", kNumber,
      with_digest ? " hidden_digest=[0-9a-f]{16} digest_rows=[0-9]+" : "");
}

// The steps of the executor by kind and the rounds of the drafter account for
// every decode call and every token, and the summary of the drafter has them.
TEST(StatefulMtpPolicyE2eTest, PolicyStatsAttributeEveryRoundAndStep) {
  struct Case {
    std::string drafter_file;
    std::vector<int> prompt;
    bool expect_rejections;
  };
  const std::vector<Case> cases = {
      {"fake_drafter_exact.tflite", {2, 5, 1, 7}, false},
      {"fake_drafter_partial.tflite", {1, 4, 2, 6, 3, 5}, true},
      {"fake_drafter_no_prime.tflite", {3, 1, 4, 1, 5}, false},
  };
  constexpr int kNumTokens = 40;
  for (const Case& c : cases) {
    SCOPED_TRACE(c.drafter_file);
    ASSERT_OK_AND_ASSIGN(
        auto resources,
        FakeStatefulModelResources::Create(
            FakeStatefulModelBundle{.drafter_file = c.drafter_file}));
    StatefulMtpDrafter* drafter = nullptr;
    const std::vector<SpeculativeDrafterKind> kinds = {KindWithOptions(
        StatefulMtpDrafterOptions{.policy_options = {.log_stats = true}},
        &drafter)};
    std::unique_ptr<LlmExecutor> executor;
    {
      // The executor reads the variables as it is created.
      const ScopedEnv e_stats(kEnvPolicyStats, "1");
      const ScopedEnv e_digest(kEnvStateDigest, nullptr);
      ASSERT_OK_AND_ASSIGN(
          executor, CreateSpeculativeDrafterExecutor(FakeExecutorSettings(),
                                                     *resources, kinds));
    }
    auto* speculative =
        dynamic_cast<SpeculativeDrafterExecutor*>(executor.get());
    ASSERT_NE(speculative, nullptr);
    ASSERT_NE(drafter, nullptr);

    // Speculative calls, with two calls in the middle that ask for a plain
    // step.
    ASSERT_OK(StartContext(*executor, c.prompt));
    ExecutorDecodeParams plain_params;
    plain_params.SetSpeculativeDecodingConfig(
        SpeculativeDecodingConfig{.mode = SpeculativeDecodingMode::kOff});
    std::vector<int> tokens;
    int64_t decode_calls = 0;
    int64_t plain_calls = 0;
    while (static_cast<int>(tokens.size()) < kNumTokens) {
      const bool plain = decode_calls == 5 || decode_calls == 6;
      ASSERT_OK_AND_ASSIGN(
          auto step_tokens,
          plain ? executor->Decode(plain_params) : executor->Decode());
      ASSERT_EQ(step_tokens.size(), 1);
      ASSERT_FALSE(step_tokens[0].empty());
      tokens.insert(tokens.end(), step_tokens[0].begin(), step_tokens[0].end());
      ++decode_calls;
      plain_calls += plain ? 1 : 0;
    }
    // The statistics change no token.
    EXPECT_EQ(tokens,
              ExpectedTokens(c.prompt, static_cast<int>(tokens.size())));

    // The executor's steps by kind: every call and every token is one of them.
    const std::optional<ExecutorStats> executor_stats =
        executor->GetExecutorStats();
    ASSERT_TRUE(executor_stats.has_value());
    const SpeculativeDrafterExecutor::StepStats steps =
        speculative->step_stats();
    EXPECT_EQ(steps.decode_calls, decode_calls);
    EXPECT_EQ(steps.emitted_tokens, static_cast<int64_t>(tokens.size()));
    EXPECT_EQ(steps.plain_steps, plain_calls);
    EXPECT_EQ(steps.rounds, executor_stats->mtp_rounds());
    EXPECT_EQ(steps.guard_plain_steps,
              speculative->guard_plain_steps_for_testing());
    EXPECT_GT(steps.rounds, 0);
    EXPECT_GT(steps.priming_steps, 0);
    EXPECT_GT(steps.guard_plain_steps, 0);
    // A call is a round, a guard step or a plain step, or ends with its
    // priming step where no draft may follow it.
    const int64_t priming_only_calls =
        steps.decode_calls -
        (steps.rounds + steps.guard_plain_steps + steps.plain_steps);
    EXPECT_GE(priming_only_calls, 0);
    EXPECT_LE(priming_only_calls, steps.priming_steps);
    // A plain step of any kind emits one token.
    EXPECT_EQ(steps.emitted_tokens,
              steps.priming_steps + steps.guard_plain_steps +
                  steps.plain_steps + executor_stats->mtp_emitted_tokens());
    // The parts take time, and no more than the calls.
    EXPECT_GT(steps.priming_time, absl::ZeroDuration());
    EXPECT_GT(steps.guard_plain_time, absl::ZeroDuration());
    EXPECT_GT(steps.plain_time, absl::ZeroDuration());
    EXPECT_GT(steps.round_time, absl::ZeroDuration());
    EXPECT_EQ(steps.round_time, speculative->round_time_for_testing());
    EXPECT_GE(steps.decode_time, steps.priming_time + steps.guard_plain_time +
                                     steps.plain_time + steps.round_time);

    // The drafter saw every round.
    const StatefulMtpDrafter::PolicyStats& policy = drafter->policy_stats();
    ASSERT_EQ(policy.rounds_by_drafts.size(), 2);
    EXPECT_EQ(policy.rounds, steps.rounds);
    EXPECT_EQ(policy.rounds_by_drafts[0], 0);
    EXPECT_EQ(policy.rounds_by_drafts[1],
              executor_stats->mtp_num_draft_tokens());
    EXPECT_EQ(policy.emitted, executor_stats->mtp_emitted_tokens());
    if (c.expect_rejections) {
      EXPECT_LT(executor_stats->mtp_num_accepted_tokens(),
                executor_stats->mtp_num_draft_tokens());
    } else {
      EXPECT_EQ(executor_stats->mtp_num_accepted_tokens(),
                executor_stats->mtp_num_draft_tokens());
    }
    EXPECT_EQ(policy.verify_passes, steps.rounds);
    EXPECT_GT(policy.verify_time, absl::ZeroDuration());
    // A round runs the drafter, except right after a plain step that primed
    // it: that run is part of the plain step.
    EXPECT_GT(policy.drafter_runs, 0);
    EXPECT_GE(policy.drafter_runs,
              policy.rounds - steps.priming_steps - steps.guard_plain_steps);
    EXPECT_LT(policy.drafter_runs, drafter->timing_stats().prime_runs +
                                       drafter->timing_stats().step_runs);
    EXPECT_GT(policy.drafting_time, absl::ZeroDuration());
    EXPECT_GE(policy.round_time, policy.drafting_time + policy.verify_time);
    EXPECT_LE(policy.round_time, steps.round_time);

    EXPECT_THAT(
        drafter->PolicyStatsSummary(),
        AllOf(MatchesRegex(DrafterLineRegex(/*with_digest=*/false)),
              StartsWith(absl::StrCat(
                  "StatefulMtpDrafter policy: rounds=", policy.rounds,
                  " rounds_by_drafts=", policy.rounds_by_drafts[1],
                  " verify=verify_2:", policy.verify_passes, ":")),
              HasSubstr(absl::StrCat(" drafter_runs=", policy.drafter_runs,
                                     " drafter_ms=")),
              ContainsRegex(absl::StrCat(" round_ms=", kNumber, " emitted=",
                                         policy.emitted, "( |$)"))));
    // Without the digest option nothing is hashed.
    EXPECT_EQ(drafter->digest_rows(), 0);
    EXPECT_EQ(drafter->hidden_digest(), Fnv1a64().value());
    EXPECT_EQ(speculative->token_digest(), Fnv1a64().value());
  }
}

// Creates an executor with the built-in drafter kinds under the two
// variables, decodes, and expects the lines of the variables, or none, when it
// is destroyed. The lines that are logged without the variables are there in
// every case.
void ExpectLifetimeLogLines(const char* policy_stats, const char* state_digest,
                            bool expect_lines, bool expect_digests) {
  SCOPED_TRACE(absl::StrCat(
      "policy_stats=", policy_stats == nullptr ? "(unset)" : policy_stats,
      " state_digest=", state_digest == nullptr ? "(unset)" : state_digest));
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      FakeStatefulModelResources::Create(FakeStatefulModelBundle{
          .drafter_file = "fake_drafter_partial.tflite"}));
  const std::vector<int> prompt = {1, 4, 2, 6, 3, 5};
  std::unique_ptr<LlmExecutor> executor;
  {
    // The variables are read when the executor and its drafter are created,
    // and not after.
    const ScopedEnv e_drafts(kEnvDraftTokens, nullptr);
    const ScopedEnv e_guard(kEnvRingGuard, nullptr);
    const ScopedEnv e_stats(kEnvPolicyStats, policy_stats);
    const ScopedEnv e_digest(kEnvStateDigest, state_digest);
    ASSERT_OK_AND_ASSIGN(executor, CreateSpeculativeDrafterExecutor(
                                       FakeExecutorSettings(), *resources,
                                       BuiltinSpeculativeDrafterKinds()));
  }
  const ScopedEnv stats_after_creation(kEnvPolicyStats,
                                       expect_lines ? nullptr : "1");
  const ScopedEnv digest_after_creation(kEnvStateDigest,
                                        expect_digests ? nullptr : "1");
  auto* speculative = dynamic_cast<SpeculativeDrafterExecutor*>(executor.get());
  ASSERT_NE(speculative, nullptr);
  EXPECT_EQ(speculative->state_digest_enabled(), expect_digests);
  ASSERT_OK(StartContext(*executor, prompt));
  std::vector<int> tokens;
  while (tokens.size() < 20) {
    ASSERT_OK_AND_ASSIGN(auto step_tokens, executor->Decode());
    ASSERT_EQ(step_tokens.size(), 1);
    tokens.insert(tokens.end(), step_tokens[0].begin(), step_tokens[0].end());
  }
  EXPECT_EQ(tokens, ExpectedTokens(prompt, static_cast<int>(tokens.size())));

  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  // The lines that are there without the variables.
  EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, _,
                       StartsWith("NVIDIA speculative backend: rounds=")))
      .Times(1);
  EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, _,
                       StartsWith("StatefulMtpDrafter timing: prime_runs=")))
      .Times(1);
  // The lines of the variables: whole, with the digests only if asked for.
  EXPECT_CALL(log, Log(_, _, HasSubstr("backend policy:"))).Times(0);
  EXPECT_CALL(log, Log(_, _, HasSubstr("Drafter policy:"))).Times(0);
  if (expect_lines) {
    EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, _,
                         MatchesRegex(ExecutorLineRegex(expect_digests))))
        .Times(1);
    EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, _,
                         MatchesRegex(DrafterLineRegex(expect_digests))))
        .Times(1);
  }
  log.StartCapturingLogs();
  executor.reset();
  log.StopCapturingLogs();
}

TEST(StatefulMtpPolicyE2eTest, LogsThePolicyLinesOnlyWithAnOptIn) {
  ExpectLifetimeLogLines(nullptr, nullptr, /*expect_lines=*/false,
                         /*expect_digests=*/false);
  ExpectLifetimeLogLines("", "", /*expect_lines=*/false,
                         /*expect_digests=*/false);
  ExpectLifetimeLogLines("0", "0", /*expect_lines=*/false,
                         /*expect_digests=*/false);
  ExpectLifetimeLogLines("1", nullptr, /*expect_lines=*/true,
                         /*expect_digests=*/false);
  ExpectLifetimeLogLines("1", "0", /*expect_lines=*/true,
                         /*expect_digests=*/false);
  ExpectLifetimeLogLines(nullptr, "1", /*expect_lines=*/true,
                         /*expect_digests=*/true);
  ExpectLifetimeLogLines("1", "1", /*expect_lines=*/true,
                         /*expect_digests=*/true);
}

// The variables are `0`, `1`, empty or unset; anything else fails the
// creation with the name of the variable.
TEST(StatefulMtpPolicyE2eTest, RejectsOtherValuesOfTheVariables) {
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      FakeStatefulModelResources::Create(FakeStatefulModelBundle{
          .drafter_file = "fake_drafter_exact.tflite"}));
  for (const char* name : {kEnvPolicyStats, kEnvStateDigest}) {
    const char* other =
        name == kEnvPolicyStats ? kEnvStateDigest : kEnvPolicyStats;
    const ScopedEnv e_other(other, nullptr);
    for (const char* value : {"2", "true", "on", " 1", "banana"}) {
      SCOPED_TRACE(absl::StrCat(name, "=", value));
      const ScopedEnv env(name, value);
      EXPECT_THAT(StatefulMtpPolicyOptionsFromEnv(),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           AllOf(HasSubstr(name), HasSubstr(value))));
      EXPECT_THAT(
          CreateSpeculativeDrafterExecutor(FakeExecutorSettings(), *resources,
                                           BuiltinSpeculativeDrafterKinds()),
          StatusIs(absl::StatusCode::kInvalidArgument,
                   AllOf(HasSubstr(name), HasSubstr(value))));
    }
    for (const char* value : {"", "0"}) {
      SCOPED_TRACE(absl::StrCat(name, "=", value));
      const ScopedEnv env(name, value);
      ASSERT_OK_AND_ASSIGN(const StatefulMtpPolicyOptions options,
                           StatefulMtpPolicyOptionsFromEnv());
      EXPECT_FALSE(options.log_stats);
      EXPECT_FALSE(options.state_digest);
    }
    const ScopedEnv env(name, "1");
    ASSERT_OK_AND_ASSIGN(const StatefulMtpPolicyOptions options,
                         StatefulMtpPolicyOptionsFromEnv());
    EXPECT_EQ(options.log_stats, name == kEnvPolicyStats);
    EXPECT_EQ(options.state_digest, name == kEnvStateDigest);
  }
}

// What a run with the state digests leaves behind.
struct DigestRun {
  // Every token that `Decode()` returned, and those of the plain steps that
  // the caller asked for.
  std::vector<int> tokens;
  int64_t plain_step_tokens = 0;
  std::vector<std::pair<std::string, MetricValue>> metrics;
  SpeculativeDrafterExecutor::StepStats steps;
  int64_t guard_plain_steps = 0;
  StatefulMtpDrafter::PolicyStats policy;
  uint64_t hidden_digest = 0;
  int64_t digest_rows = 0;
  uint64_t token_digest = 0;
};

// Decodes at least `num_tokens` tokens after `prompt` with 2 requested
// drafts; the calls of `plain_calls` ask for a plain step. With
// `check_destruction_logs`, expects the digests in the lines that are logged
// when the executor is destroyed.
absl::StatusOr<DigestRun> RunWithDigests(
    const std::string& drafter_file, const std::vector<int>& prompt,
    int num_tokens, bool state_digest, const std::vector<int>& plain_calls = {},
    ConstrainedDecoder* decoder = nullptr,
    bool check_destruction_logs = false) {
  ABSL_ASSIGN_OR_RETURN(
      auto resources,
      FakeStatefulModelResources::Create(
          FakeStatefulModelBundle{.drafter_file = drafter_file}));
  StatefulMtpDrafterOptions options;
  options.requested_draft_tokens = 2;
  options.policy_options.state_digest = state_digest;
  StatefulMtpDrafter* drafter = nullptr;
  const std::vector<SpeculativeDrafterKind> kinds = {
      KindWithOptions(options, &drafter)};
  std::unique_ptr<LlmExecutor> executor;
  {
    const ScopedEnv e_stats(kEnvPolicyStats, nullptr);
    const ScopedEnv e_digest(kEnvStateDigest, state_digest ? "1" : nullptr);
    ABSL_ASSIGN_OR_RETURN(executor,
                          CreateSpeculativeDrafterExecutor(
                              FakeExecutorSettings(SpeculativeDecodingMode::kOn,
                                                   AllFakeSignatures()),
                              *resources, kinds));
  }
  auto* spec = dynamic_cast<SpeculativeDrafterExecutor*>(executor.get());
  if (spec == nullptr || drafter == nullptr) {
    return absl::InternalError("Expected executor and drafter.");
  }

  ABSL_RETURN_IF_ERROR(StartContext(*executor, prompt));
  ExecutorDecodeParams params;
  if (decoder != nullptr) params.SetConstrainedDecoder(decoder);
  ExecutorDecodeParams plain_params = params;
  plain_params.SetSpeculativeDecodingConfig(
      SpeculativeDecodingConfig{.mode = SpeculativeDecodingMode::kOff});
  DigestRun run;
  for (int call = 0; static_cast<int>(run.tokens.size()) < num_tokens; ++call) {
    bool plain = false;
    for (int plain_call : plain_calls) plain = plain || plain_call == call;
    ABSL_ASSIGN_OR_RETURN(auto step_tokens,
                          executor->Decode(plain ? plain_params : params));
    if (step_tokens.size() != 1 || step_tokens[0].empty()) {
      return absl::InternalError("Expected one non-empty candidate.");
    }
    run.tokens.insert(run.tokens.end(), step_tokens[0].begin(),
                      step_tokens[0].end());
    if (plain) {
      run.plain_step_tokens += static_cast<int64_t>(step_tokens[0].size());
    }
  }
  run.metrics = executor->GetExecutorStats()->metrics;
  run.steps = spec->step_stats();
  run.guard_plain_steps = spec->guard_plain_steps_for_testing();
  run.policy = drafter->policy_stats();
  run.hidden_digest = drafter->hidden_digest();
  run.digest_rows = drafter->digest_rows();
  run.token_digest = spec->token_digest();
  if (check_destruction_logs) {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log,
                Log(absl::LogSeverity::kInfo, _,
                    AllOf(MatchesRegex(DrafterLineRegex(/*with_digest=*/true)),
                          ContainsRegex(absl::StrCat(
                              " hidden_digest=", FormatHex64(run.hidden_digest),
                              " digest_rows=", run.digest_rows, "( |$)")))))
        .Times(1);
    EXPECT_CALL(
        log, Log(absl::LogSeverity::kInfo, _,
                 AllOf(MatchesRegex(ExecutorLineRegex(/*with_digest=*/true)),
                       EndsWith(absl::StrCat(" token_digest=",
                                             FormatHex64(run.token_digest))))))
        .Times(1);
    log.StartCapturingLogs();
    executor.reset();
    log.StopCapturingLogs();
  }
  return run;
}

// The digests repeat for a setting, the digest of the hidden rows separates
// two drafters that emit the same tokens through other passes, and the token
// digest separates two runs that differ in one token.
TEST(StatefulMtpPolicyE2eTest, DigestRepeatsAndSeparates) {
  const std::vector<int> prompt = {1, 4, 2, 6, 3, 5};
  constexpr int kNumTokens = 24;

  ASSERT_OK_AND_ASSIGN(
      const DigestRun exact_1,
      RunWithDigests("fake_drafter_exact.tflite", prompt, kNumTokens,
                     /*state_digest=*/true, /*plain_calls=*/{},
                     /*decoder=*/nullptr, /*check_destruction_logs=*/true));
  ASSERT_OK_AND_ASSIGN(const DigestRun exact_2,
                       RunWithDigests("fake_drafter_exact.tflite", prompt,
                                      kNumTokens, /*state_digest=*/true));
  EXPECT_EQ(exact_1.tokens, exact_2.tokens);
  EXPECT_GT(exact_1.digest_rows, 0);
  EXPECT_EQ(exact_1.digest_rows, exact_2.digest_rows);
  EXPECT_EQ(exact_1.hidden_digest, exact_2.hidden_digest);
  EXPECT_EQ(exact_1.token_digest, exact_2.token_digest);
  EXPECT_NE(exact_1.hidden_digest, Fnv1a64().value());
  EXPECT_NE(exact_1.token_digest, Fnv1a64().value());

  // Another drafter changes the rows of the verify passes and keeps the
  // greedy tokens: the digest of the hidden rows separates the two.
  ASSERT_OK_AND_ASSIGN(const DigestRun partial,
                       RunWithDigests("fake_drafter_partial.tflite", prompt,
                                      kNumTokens, /*state_digest=*/true));
  const size_t common = std::min(partial.tokens.size(), exact_1.tokens.size());
  ASSERT_GE(common, static_cast<size_t>(kNumTokens));
  EXPECT_EQ(
      std::vector<int>(partial.tokens.begin(), partial.tokens.begin() + common),
      std::vector<int>(exact_1.tokens.begin(),
                       exact_1.tokens.begin() + common));
  EXPECT_NE(partial.hidden_digest, exact_1.hidden_digest);

  // One other token, forced by a constraint, changes the token digest.
  std::vector<int> forced = ExpectedTokens(prompt, kNumTokens + 6);
  forced[3] = (forced[3] + 1) % kFakeVocabSize;
  FakeConstraint constraint(forced, kFakeVocabSize);
  ASSERT_OK_AND_ASSIGN(auto decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));
  ASSERT_OK_AND_ASSIGN(
      const DigestRun changed,
      RunWithDigests("fake_drafter_exact.tflite", prompt, kNumTokens,
                     /*state_digest=*/true, /*plain_calls=*/{}, decoder.get()));
  EXPECT_NE(changed.tokens, exact_1.tokens);
  EXPECT_NE(changed.token_digest, exact_1.token_digest);
}

// The token digest is the FNV-1a 64 of every token that `Decode()` returned,
// as int32 in the order of emission, and a row is hashed for every token of
// a step that speculates.
TEST(StatefulMtpPolicyE2eTest, TokenDigestIsTheDigestOfTheEmittedTokens) {
  const std::vector<int> prompt = {1, 4, 2, 6, 3, 5};
  for (const char* drafter_file :
       {"fake_drafter_exact.tflite", "fake_drafter_partial.tflite"}) {
    SCOPED_TRACE(drafter_file);
    ASSERT_OK_AND_ASSIGN(
        const DigestRun run,
        RunWithDigests(drafter_file, prompt, /*num_tokens=*/32,
                       /*state_digest=*/true, /*plain_calls=*/{3, 4, 9}));
    Fnv1a64 expected;
    for (int token : run.tokens) {
      expected.UpdateInt32(static_cast<int32_t>(token));
    }
    EXPECT_EQ(run.token_digest, expected.value());
    EXPECT_EQ(run.steps.emitted_tokens,
              static_cast<int64_t>(run.tokens.size()));
    EXPECT_EQ(run.plain_step_tokens, 3);
    EXPECT_EQ(run.steps.plain_steps, 3);
    // The rows of the rounds and of the plain steps that prime the drafter;
    // a plain step that the caller asked for hashes no row.
    EXPECT_EQ(run.digest_rows,
              run.steps.emitted_tokens - run.plain_step_tokens);
    EXPECT_EQ(run.digest_rows, run.policy.emitted + run.steps.priming_steps +
                                   run.steps.guard_plain_steps);
  }
}

// The digests observe: with them, the tokens, the statistics of the executor
// and the counters are those of the run without.
TEST(StatefulMtpPolicyE2eTest, DigestObservesOnly) {
  const std::vector<int> prompt = {1, 4, 2, 6, 3, 5};
  ASSERT_OK_AND_ASSIGN(const DigestRun off,
                       RunWithDigests("fake_drafter_partial.tflite", prompt,
                                      /*num_tokens=*/32,
                                      /*state_digest=*/false));
  ASSERT_OK_AND_ASSIGN(const DigestRun on,
                       RunWithDigests("fake_drafter_partial.tflite", prompt,
                                      /*num_tokens=*/32,
                                      /*state_digest=*/true));
  EXPECT_EQ(on.tokens, off.tokens);
  EXPECT_EQ(on.metrics, off.metrics);
  EXPECT_EQ(on.steps.decode_calls, off.steps.decode_calls);
  EXPECT_EQ(on.steps.priming_steps, off.steps.priming_steps);
  EXPECT_EQ(on.steps.plain_steps, off.steps.plain_steps);
  EXPECT_EQ(on.steps.rounds, off.steps.rounds);
  EXPECT_EQ(on.guard_plain_steps, off.guard_plain_steps);
  EXPECT_EQ(on.policy.rounds, off.policy.rounds);
  EXPECT_EQ(on.policy.rounds_by_drafts, off.policy.rounds_by_drafts);
  EXPECT_EQ(on.policy.verify_passes, off.policy.verify_passes);
  EXPECT_EQ(on.policy.drafter_runs, off.policy.drafter_runs);
  EXPECT_EQ(on.policy.emitted, off.policy.emitted);
  EXPECT_GT(on.policy.rounds, 0);
  // Nothing is hashed without the option.
  EXPECT_GT(on.digest_rows, 0);
  EXPECT_EQ(off.digest_rows, 0);
  EXPECT_EQ(off.hidden_digest, Fnv1a64().value());
  EXPECT_EQ(off.token_digest, Fnv1a64().value());
}

// The digests and the counters of the prompts of `RunPromptMatrix()` with the
// exact drafter are those of the chain in which the digests were introduced
// and with which the device runs were made: the same rows and the same tokens
// are hashed in the same order.
TEST(StatefulMtpPolicyE2eTest, DigestsOfThePromptMatrixAreUnchanged) {
  struct Expected {
    int requested_drafts;
    std::string verify_signature;
    int64_t decode_calls;
    int64_t priming_steps;
    int64_t guard_plain_steps;
    int64_t plain_steps;
    int64_t emitted_tokens;
    int64_t rounds;
    std::vector<int64_t> rounds_by_drafts;
    int64_t drafter_runs;
    int64_t round_emitted;
    uint64_t token_digest;
    uint64_t hidden_digest;
    int64_t digest_rows;
  };
  const std::vector<Expected> expected_runs = {
      {1,
       "verify_2",
       211,
       10,
       4,
       0,
       424,
       205,
       {0, 205},
       193,
       410,
       0x8e2c2391cb911417ULL,
       0xafca2fc5c0df7436ULL,
       424},
      {2,
       "verify_3",
       207,
       10,
       96,
       1,
       427,
       108,
       {0, 4, 104},
       110,
       320,
       0x2e874d7ac26d3a44ULL,
       0x8315c9933ecee03fULL,
       426},
      {3,
       "verify",
       112,
       10,
       2,
       0,
       434,
       108,
       {0, 4, 2, 102},
       304,
       422,
       0xaacf136f6dc15b2bULL,
       0xf2538f4a19277357ULL,
       434},
  };
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      FakeStatefulModelResources::Create(FakeStatefulModelBundle{
          .drafter_file = "fake_drafter_exact.tflite"}));
  for (const Expected& expected : expected_runs) {
    SCOPED_TRACE(absl::StrCat("drafts=", expected.requested_drafts));
    StatefulMtpDrafterOptions options;
    options.requested_draft_tokens = expected.requested_drafts;

    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    // The line of the drafter names the verify signature and ends with the
    // digest.
    EXPECT_CALL(
        log,
        Log(absl::LogSeverity::kInfo, _,
            AllOf(MatchesRegex(DrafterLineRegex(/*with_digest=*/true)),
                  HasSubstr(absl::StrCat(" verify=", expected.verify_signature,
                                         ":", expected.rounds, ":")),
                  ContainsRegex(absl::StrCat(
                      " hidden_digest=", FormatHex64(expected.hidden_digest),
                      " digest_rows=", expected.digest_rows, "( |$)")))))
        .Times(1);
    EXPECT_CALL(
        log,
        Log(absl::LogSeverity::kInfo, _,
            AllOf(MatchesRegex(ExecutorLineRegex(/*with_digest=*/true)),
                  EndsWith(absl::StrCat(" token_digest=",
                                        FormatHex64(expected.token_digest))))))
        .Times(1);
    log.StartCapturingLogs();
    const absl::StatusOr<MatrixRun> matrix_run =
        RunPromptMatrix(*resources, options);
    log.StopCapturingLogs();
    ASSERT_OK(matrix_run);
    const MatrixRun& run = *matrix_run;

    EXPECT_EQ(run.tokens, ExpectedMatrixTokens());
    EXPECT_EQ(run.steps.decode_calls, expected.decode_calls);
    EXPECT_EQ(run.steps.priming_steps, expected.priming_steps);
    EXPECT_EQ(run.steps.guard_plain_steps, expected.guard_plain_steps);
    EXPECT_EQ(run.steps.plain_steps, expected.plain_steps);
    EXPECT_EQ(run.steps.emitted_tokens, expected.emitted_tokens);
    EXPECT_EQ(run.steps.rounds, expected.rounds);
    EXPECT_EQ(run.rounds, expected.rounds);
    EXPECT_EQ(run.guard_plain_steps, expected.guard_plain_steps);
    EXPECT_EQ(run.policy.rounds, expected.rounds);
    EXPECT_EQ(run.policy.rounds_by_drafts, expected.rounds_by_drafts);
    EXPECT_EQ(run.policy.verify_passes, expected.rounds);
    EXPECT_EQ(run.policy.drafter_runs, expected.drafter_runs);
    EXPECT_EQ(run.policy.emitted, expected.round_emitted);
    EXPECT_EQ(run.emitted, expected.round_emitted);
    EXPECT_EQ(FormatHex64(run.token_digest),
              FormatHex64(expected.token_digest));
    EXPECT_EQ(FormatHex64(run.hidden_digest),
              FormatHex64(expected.hidden_digest));
    EXPECT_EQ(run.digest_rows, expected.digest_rows);
  }
}

}  // namespace
}  // namespace litert::lm::nvidia
