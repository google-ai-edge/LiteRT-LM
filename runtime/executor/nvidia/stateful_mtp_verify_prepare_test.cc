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

// The prepared verify pass of the NVIDIA stateful MTP drafter, end to end over
// the fake models: when a pass is prepared, the order of the calls of a
// prepared round, and what the drafter says of it. The tests say through the
// options of the verifier whether it can prepare a pass, so that they do not
// depend on the variable that it reads once per process.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_drafter_executor.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/nvidia/stateful_mtp/recording_verify_prepare_hooks.h"
#include "runtime/executor/nvidia/stateful_mtp/rolling_state_verifier.h"
#include "runtime/executor/nvidia/stateful_mtp/stateful_mtp_drafter.h"
#include "runtime/executor/nvidia/stateful_mtp_e2e_test_utils.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::EndsWith;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::MatchesRegex;
using ::testing::Not;
using ::testing::status::StatusIs;

// Options of a drafter whose verifier is told whether it can prepare a pass,
// and logs its timing line.
StatefulMtpDrafterOptions DrafterOptions(int requested_drafts,
                                         bool verifier_prepares) {
  StatefulMtpDrafterOptions options;
  options.requested_draft_tokens = requested_drafts;
  options.verifier_options.prepare = verifier_prepares;
  options.verifier_options.timing_stats = true;
  return options;
}

// The counters and digests of `with` are those of `without`.
void ExpectSameRun(const MatrixRun& with, const MatrixRun& without) {
  EXPECT_EQ(with.tokens, without.tokens);
  EXPECT_EQ(with.rounds, without.rounds);
  EXPECT_EQ(with.drafted, without.drafted);
  EXPECT_EQ(with.accepted, without.accepted);
  EXPECT_EQ(with.emitted, without.emitted);
  EXPECT_EQ(with.guard_plain_steps, without.guard_plain_steps);
  EXPECT_EQ(with.steps.decode_calls, without.steps.decode_calls);
  EXPECT_EQ(with.steps.priming_steps, without.steps.priming_steps);
  EXPECT_EQ(with.steps.plain_steps, without.steps.plain_steps);
  EXPECT_EQ(with.policy.rounds_by_drafts, without.policy.rounds_by_drafts);
  EXPECT_EQ(with.policy.drafter_runs, without.policy.drafter_runs);
  EXPECT_EQ(with.hidden_digest, without.hidden_digest);
  EXPECT_EQ(with.digest_rows, without.digest_rows);
  EXPECT_EQ(with.token_digest, without.token_digest);
  EXPECT_GT(with.rounds, 0);
  EXPECT_GT(with.digest_rows, 0);
  EXPECT_EQ(SumOfCounter(with.verifier_timing_lines, " passes="),
            SumOfCounter(without.verifier_timing_lines, " passes="));
}

// The prepared passes of the prompts of `RunPromptMatrix()` at 1, 2 and 3
// requested drafts: every round with a draft and a drafter run of its own.
int64_t ExpectedPreparedPasses(const std::string& drafter, int drafts) {
  if (drafter == "exact") {
    return drafts == 1 ? 193 : 104;
  }
  return drafts == 1 ? 132 : drafts == 2 ? 170 : 169;
}

// A drafter whose verifier can prepare a pass and whose copier defers runs
// prepares its passes through its own bridge: every prepared pass is in a
// scope of the copier, the verifier completes every one of them as prepared,
// and the tokens, the counters and the digests are those of the run without.
TEST(StatefulMtpVerifyPrepareTest, PreparesThroughTheCopierAndTheVerifier) {
  const std::vector<std::vector<int>> plain_tokens = ExpectedMatrixTokens();
  for (const char* drafter : {"exact", "partial"}) {
    ASSERT_OK_AND_ASSIGN(
        auto resources,
        FakeStatefulModelResources::Create(
            FakeStatefulModelBundle{.drafter_file = absl::StrCat(
                                        "fake_drafter_", drafter, ".tflite")}));
    for (const int requested_drafts : {1, 2, 3}) {
      SCOPED_TRACE(absl::StrCat(drafter, " drafts=", requested_drafts));
      ASSERT_OK_AND_ASSIGN(
          const MatrixRun without,
          RunPromptMatrix(*resources, DrafterOptions(requested_drafts,
                                                     /*verifier_prepares=*/
                                                     false)));
      ASSERT_OK_AND_ASSIGN(
          const MatrixRun with,
          RunPromptMatrix(*resources,
                          DrafterOptions(requested_drafts,
                                         /*verifier_prepares=*/true),
                          /*with_scope_copier=*/true));

      EXPECT_EQ(with.tokens, plain_tokens);
      EXPECT_EQ(without.tokens, plain_tokens);
      ExpectSameRun(with, without);

      // Not asked for: no line, nothing prepared.
      EXPECT_FALSE(without.verify_prepare_requested);
      EXPECT_FALSE(without.verify_prepare_available);
      EXPECT_THAT(without.verify_prepare_lines, IsEmpty());
      EXPECT_EQ(without.prepared_rounds, 0);
      EXPECT_EQ(without.prepared_passes, 0);
      EXPECT_EQ(SumOfCounter(without.verifier_timing_lines, " prepared="), 0);

      // Asked for and taken.
      EXPECT_TRUE(with.verify_prepare_requested);
      EXPECT_TRUE(with.verify_prepare_available);
      EXPECT_THAT(with.verify_prepare_lines,
                  ElementsAre("StatefulMtpDrafter: verify prepare: on "
                              "(deferred runs 1, verifiers that can prepare 1 "
                              "of 1)"));
      EXPECT_EQ(with.prepared_passes,
                ExpectedPreparedPasses(drafter, requested_drafts));
      EXPECT_EQ(with.prepared_rounds, with.prepared_passes);
      // One scope of the copier for every prepared pass.
      EXPECT_EQ(with.copier_begin_calls, with.prepared_passes);
      EXPECT_EQ(with.copier_end_calls, with.prepared_passes);
      EXPECT_EQ(with.copier_nested_scopes, 0);
      EXPECT_EQ(with.copier_unmatched_ends, 0);
      // The verifier completed every prepared pass as prepared.
      ASSERT_EQ(with.verifier_timing_lines.size(), 1);
      EXPECT_EQ(SumOfCounter(with.verifier_timing_lines, " prepared="),
                with.prepared_passes);
    }
  }
}

// A verifier that can prepare a pass without a copier that defers runs: the
// drafter says that the pass was asked for, and prepares nothing.
TEST(StatefulMtpVerifyPrepareTest, AskedForWithoutDeferredRunsChangesNothing) {
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      FakeStatefulModelResources::Create(FakeStatefulModelBundle{
          .drafter_file = "fake_drafter_partial.tflite"}));
  for (const int requested_drafts : {1, 3}) {
    SCOPED_TRACE(absl::StrCat("drafts=", requested_drafts));
    ASSERT_OK_AND_ASSIGN(
        const MatrixRun without,
        RunPromptMatrix(*resources, DrafterOptions(requested_drafts,
                                                   /*verifier_prepares=*/
                                                   false)));
    ASSERT_OK_AND_ASSIGN(
        const MatrixRun with,
        RunPromptMatrix(*resources, DrafterOptions(requested_drafts,
                                                   /*verifier_prepares=*/
                                                   true)));
    ExpectSameRun(with, without);
    EXPECT_TRUE(with.verify_prepare_requested);
    EXPECT_FALSE(with.verify_prepare_available);
    EXPECT_THAT(with.verify_prepare_lines,
                ElementsAre("StatefulMtpDrafter: verify prepare: on (deferred "
                            "runs 0, verifiers that can prepare 0 of 1)"));
    EXPECT_EQ(with.prepared_rounds, 0);
    EXPECT_EQ(with.prepared_passes, 0);
    EXPECT_EQ(SumOfCounter(with.verifier_timing_lines, " prepared="), 0);
  }
}

// Creates an executor with a drafter of `options` and, for a non-null
// `scope_copier`, a copier that defers runs.
struct DrafterUnderTest {
  std::unique_ptr<LlmExecutor> executor;
  SpeculativeDrafterExecutor* speculative = nullptr;
  StatefulMtpDrafter* drafter = nullptr;
};

absl::StatusOr<DrafterUnderTest> CreateDrafterUnderTest(
    ModelResources& resources, const StatefulMtpDrafterOptions& options,
    std::unique_ptr<ScopeRecordingCopier>* scope_copier = nullptr) {
  DrafterUnderTest result;
  const std::vector<SpeculativeDrafterKind> kinds = {
      KindWithOptions(options, &result.drafter, scope_copier)};
  // The statistics line of the drafter is that of its options.
  const ScopedEnv e_stats(kEnvPolicyStats, nullptr);
  const ScopedEnv e_digest(kEnvStateDigest, nullptr);
  ABSL_ASSIGN_OR_RETURN(result.executor,
                        CreateSpeculativeDrafterExecutor(
                            FakeExecutorSettings(SpeculativeDecodingMode::kOn,
                                                 AllFakeSignatures()),
                            resources, kinds));
  result.speculative =
      dynamic_cast<SpeculativeDrafterExecutor*>(result.executor.get());
  if (result.speculative == nullptr || result.drafter == nullptr) {
    return absl::InternalError("Expected executor and drafter.");
  }
  return result;
}

// The statistics line has the fields of the prepared verify pass where the
// pass was asked for, and only there.
TEST(StatefulMtpVerifyPrepareTest, StatisticsLineHasTheFieldsWhereAskedFor) {
  const std::vector<int> prompt = {1, 4, 2, 6, 3, 5};
  constexpr int kNumTokens = 24;
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      FakeStatefulModelResources::Create(FakeStatefulModelBundle{
          .drafter_file = "fake_drafter_exact.tflite"}));

  // Not asked for: the line of the statistics alone.
  {
    StatefulMtpDrafterOptions options =
        DrafterOptions(/*requested_drafts=*/2, /*verifier_prepares=*/false);
    options.policy_options.log_stats = true;
    ASSERT_OK_AND_ASSIGN(DrafterUnderTest under_test,
                         CreateDrafterUnderTest(*resources, options));
    ASSERT_OK_AND_ASSIGN(
        const std::vector<int> tokens,
        GenerateTokens(*under_test.executor, prompt, kNumTokens));
    EXPECT_EQ(tokens, ExpectedTokens(prompt, kNumTokens));
    EXPECT_FALSE(under_test.drafter->verify_prepare_requested());
    EXPECT_FALSE(under_test.drafter->verify_prepare_available());
    EXPECT_THAT(under_test.drafter->PolicyStatsSummary(),
                AllOf(MatchesRegex(DrafterLineRegex(
                          /*with_digest=*/false, VerifyPrepareFields::kNone)),
                      Not(HasSubstr("verify_prepare"))));
  }

  // Asked for by the verifier, with a copier that does not defer runs: the
  // fields say that nothing is prepared.
  {
    StatefulMtpDrafterOptions options =
        DrafterOptions(/*requested_drafts=*/2, /*verifier_prepares=*/true);
    options.policy_options.log_stats = true;
    ASSERT_OK_AND_ASSIGN(DrafterUnderTest under_test,
                         CreateDrafterUnderTest(*resources, options));
    ASSERT_OK_AND_ASSIGN(
        const std::vector<int> tokens,
        GenerateTokens(*under_test.executor, prompt, kNumTokens));
    EXPECT_EQ(tokens, ExpectedTokens(prompt, kNumTokens));
    EXPECT_TRUE(under_test.drafter->verify_prepare_requested());
    EXPECT_FALSE(under_test.drafter->verify_prepare_available());
    EXPECT_THAT(under_test.drafter->PolicyStatsSummary(),
                AllOf(MatchesRegex(DrafterLineRegex(/*with_digest=*/false,
                                                    VerifyPrepareFields::kOff)),
                      EndsWith(" verify_prepare=off prepared_rounds=0 "
                               "prepared_passes=0 prepare_ms=0")));
  }

  // Asked for and taken, with the digest: the fields come last, and are those
  // of the passes that were prepared.
  {
    StatefulMtpDrafterOptions options =
        DrafterOptions(/*requested_drafts=*/2, /*verifier_prepares=*/true);
    options.policy_options.state_digest = true;
    std::unique_ptr<ScopeRecordingCopier> scope_copier;
    ASSERT_OK_AND_ASSIGN(
        DrafterUnderTest under_test,
        CreateDrafterUnderTest(*resources, options, &scope_copier));
    ASSERT_OK_AND_ASSIGN(
        const std::vector<int> tokens,
        GenerateTokens(*under_test.executor, prompt, kNumTokens));
    EXPECT_EQ(tokens, ExpectedTokens(prompt, kNumTokens));
    EXPECT_TRUE(under_test.drafter->verify_prepare_requested());
    EXPECT_TRUE(under_test.drafter->verify_prepare_available());
    const int64_t prepared_passes = under_test.drafter->prepared_passes();
    EXPECT_GT(prepared_passes, 0);
    EXPECT_EQ(under_test.drafter->prepared_rounds(), prepared_passes);
    EXPECT_GT(under_test.drafter->prepare_time(), absl::ZeroDuration());
    EXPECT_THAT(
        under_test.drafter->PolicyStatsSummary(),
        AllOf(MatchesRegex(DrafterLineRegex(/*with_digest=*/true,
                                            VerifyPrepareFields::kOn)),
              HasSubstr(absl::StrCat(
                  " digest_rows=", under_test.drafter->digest_rows(),
                  " verify_prepare=on prepared_rounds=", prepared_passes,
                  " prepared_passes=", prepared_passes, " prepare_ms="))));
    under_test.executor.reset();
    EXPECT_EQ(scope_copier->begin_calls(), prepared_passes);
    EXPECT_EQ(scope_copier->end_calls(), prepared_passes);
  }
}

// The events of a run, in the order of the calls: `BeginDeferred`, `Prepare`
// and `EndDeferred` of the hooks, `StartMtp` and `ReadDraftId` of every
// drafter run, and `Verify` of every round. Checks that every prepared pass is
// `BeginDeferred, StartMtp, Prepare, EndDeferred, ReadDraftId, Verify`, the
// run under which it is prepared being the last of its round, and that every
// other run is `StartMtp, ReadDraftId`. Returns the number of prepared passes.
int64_t ExpectPreparedRoundOrder(const std::vector<std::string>& events) {
  int64_t prepared_passes = 0;
  size_t i = 0;
  while (i < events.size()) {
    const std::string& event = events[i];
    if (event == "BeginDeferred") {
      const std::vector<std::string> expected = {"BeginDeferred", "StartMtp",
                                                 "Prepare",       "EndDeferred",
                                                 "ReadDraftId",   "Verify"};
      if (i + expected.size() > events.size()) {
        ADD_FAILURE() << "A prepared pass is cut short at event " << i << ".";
        return prepared_passes;
      }
      const std::vector<std::string> actual(
          events.begin() + i, events.begin() + i + expected.size());
      if (actual != expected) {
        ADD_FAILURE() << "The prepared pass at event " << i << " is "
                      << ::testing::PrintToString(actual) << ".";
        return prepared_passes;
      }
      ++prepared_passes;
      i += expected.size();
    } else if (event == "StartMtp") {
      if (i + 1 >= events.size() || events[i + 1] != "ReadDraftId") {
        ADD_FAILURE() << "The run at event " << i
                      << " is not followed by the read of its draft id.";
        return prepared_passes;
      }
      i += 2;
    } else if (event == "Verify") {
      ++i;
    } else {
      ADD_FAILURE() << "Event " << i << " is " << event
                    << " outside a prepared pass.";
      return prepared_passes;
    }
  }
  return prepared_passes;
}

// The calls of a prepared round are in the order of the contract of a
// deferred run, and `Prepare()` is told the pass that follows: the position,
// the pending token, the drafts that are known, and how many the pass has.
TEST(StatefulMtpVerifyPrepareTest, PreparedRoundCallOrder) {
  const std::vector<int> prompt = {2, 5, 1, 7};
  constexpr int kNumTokens = 40;
  for (const char* drafter_name : {"exact", "partial", "no_prime"}) {
    ASSERT_OK_AND_ASSIGN(
        auto resources,
        FakeStatefulModelResources::Create(FakeStatefulModelBundle{
            .drafter_file =
                absl::StrCat("fake_drafter_", drafter_name, ".tflite")}));
    for (const int requested_drafts : {1, 2, 3}) {
      SCOPED_TRACE(absl::StrCat(drafter_name, " drafts=", requested_drafts));
      RecordingVerifyPrepareHooks hooks;
      StatefulMtpDrafterOptions options =
          DrafterOptions(requested_drafts, /*verifier_prepares=*/false);
      options.policy_options.verify_prepare_hooks_for_testing = &hooks;
      options.policy_options.round_events_for_testing = &hooks.events;
      ASSERT_OK_AND_ASSIGN(DrafterUnderTest under_test,
                           CreateDrafterUnderTest(*resources, options));
      EXPECT_TRUE(under_test.drafter->verify_prepare_requested());
      EXPECT_TRUE(under_test.drafter->verify_prepare_available());

      // Every token of one context, so that a position is an index into the
      // prompt and the tokens.
      ASSERT_OK(StartContext(*under_test.executor, prompt));
      std::vector<int> context = prompt;
      while (static_cast<int>(context.size() - prompt.size()) < kNumTokens) {
        ASSERT_OK_AND_ASSIGN(auto step_tokens, under_test.executor->Decode());
        ASSERT_EQ(step_tokens.size(), 1);
        ASSERT_FALSE(step_tokens[0].empty());
        context.insert(context.end(), step_tokens[0].begin(),
                       step_tokens[0].end());
      }
      EXPECT_EQ(context,
                FakeBaseContinuation(
                    prompt, static_cast<int>(context.size() - prompt.size())));

      const int64_t prepared_passes = ExpectPreparedRoundOrder(hooks.events);
      EXPECT_GT(prepared_passes, 0);
      EXPECT_EQ(under_test.drafter->prepared_passes(), prepared_passes);
      EXPECT_EQ(under_test.drafter->prepared_rounds(), prepared_passes);
      EXPECT_EQ(static_cast<int64_t>(hooks.prepare_calls.size()),
                prepared_passes);
      EXPECT_EQ(hooks.begin_calls, prepared_passes);
      EXPECT_EQ(hooks.end_calls, prepared_passes);
      EXPECT_EQ(hooks.open_scopes, 0);
      EXPECT_EQ(hooks.nested_scopes, 0);
      EXPECT_EQ(hooks.unmatched_ends, 0);
      // Rounds are prepared, and not all of them: a round right after a plain
      // step has no drafter run of its own at one draft.
      EXPECT_LE(prepared_passes, under_test.drafter->policy_stats().rounds);
      if (requested_drafts == 1) {
        EXPECT_LT(prepared_passes, under_test.drafter->policy_stats().rounds);
      }

      for (const RecordingVerifyPrepareHooks::PrepareCall& call :
           hooks.prepare_calls) {
        ASSERT_TRUE(call.in_scope);
        ASSERT_NE(call.verifier, nullptr);
        ASSERT_NE(call.state, nullptr);
        ASSERT_EQ(call.verifier_width, requested_drafts + 1);
        ASSERT_GE(call.round_drafts, 1);
        ASSERT_LE(call.round_drafts, requested_drafts);
        // All drafts but the last are known.
        ASSERT_EQ(static_cast<int>(call.known_drafts.size()),
                  call.round_drafts - 1);
        // The pass starts at the pending token.
        ASSERT_GE(call.position, static_cast<int>(prompt.size()));
        ASSERT_LT(static_cast<size_t>(call.position), context.size());
        ASSERT_EQ(call.pending_token, context[call.position]);
        if (std::string(drafter_name) != "partial") {
          // These drafters draft the tokens of the base model.
          for (size_t k = 0; k < call.known_drafts.size(); ++k) {
            ASSERT_LT(call.position + 1 + k, context.size());
            ASSERT_EQ(call.known_drafts[k], context[call.position + 1 + k]);
          }
        }
      }
    }
  }
}

// Hooks that do not defer runs, or that cannot prepare a pass of the
// verifier, prepare nothing.
TEST(StatefulMtpVerifyPrepareTest, HooksThatCannotPrepareAreNotCalled) {
  const std::vector<int> prompt = {2, 5, 1, 7};
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      FakeStatefulModelResources::Create(FakeStatefulModelBundle{
          .drafter_file = "fake_drafter_exact.tflite"}));
  for (const bool supports_deferred_runs : {false, true}) {
    SCOPED_TRACE(absl::StrCat("deferred runs ", supports_deferred_runs));
    RecordingVerifyPrepareHooks hooks;
    hooks.supports_deferred_runs = supports_deferred_runs;
    hooks.can_prepare = [](RollingStateVerifier&) { return false; };
    StatefulMtpDrafterOptions options =
        DrafterOptions(/*requested_drafts=*/3, /*verifier_prepares=*/false);
    options.policy_options.verify_prepare_hooks_for_testing = &hooks;
    options.policy_options.round_events_for_testing = &hooks.events;
    ASSERT_OK_AND_ASSIGN(DrafterUnderTest under_test,
                         CreateDrafterUnderTest(*resources, options));
    ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens,
                         GenerateTokens(*under_test.executor, prompt, 24));
    EXPECT_EQ(tokens, ExpectedTokens(prompt, 24));
    EXPECT_GT(under_test.drafter->policy_stats().rounds, 0);
    EXPECT_GT(hooks.can_prepare_calls, 0);
    EXPECT_EQ(hooks.begin_calls, 0);
    EXPECT_THAT(hooks.prepare_calls, IsEmpty());
    EXPECT_EQ(ExpectPreparedRoundOrder(hooks.events), 0);
    EXPECT_EQ(under_test.drafter->prepared_rounds(), 0);
    EXPECT_EQ(under_test.drafter->prepared_passes(), 0);
  }
}

// A pass under a constraint and a pass with lenience are not prepared; the
// other passes of the same drafter are.
TEST(StatefulMtpVerifyPrepareTest, NotPreparedWithAConstraintOrLenience) {
  const std::vector<int> prompt = {2, 5, 1, 7};
  constexpr int kNumTokens = 24;
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      FakeStatefulModelResources::Create(FakeStatefulModelBundle{
          .drafter_file = "fake_drafter_exact.tflite"}));
  RecordingVerifyPrepareHooks hooks;
  StatefulMtpDrafterOptions options =
      DrafterOptions(/*requested_drafts=*/3, /*verifier_prepares=*/false);
  options.policy_options.verify_prepare_hooks_for_testing = &hooks;
  ASSERT_OK_AND_ASSIGN(DrafterUnderTest under_test,
                       CreateDrafterUnderTest(*resources, options));
  StatefulMtpDrafter* drafter = under_test.drafter;
  LlmExecutor& executor = *under_test.executor;

  // The constraint differs from the base model at one token.
  std::vector<int> forced = ExpectedTokens(prompt, kNumTokens + 6);
  forced[5] = (forced[5] + 5) % kFakeVocabSize;
  std::vector<int> forced_prefix = prompt;
  forced_prefix.insert(forced_prefix.end(), forced.begin(), forced.begin() + 6);
  for (size_t i = 6; i < forced.size(); ++i) {
    forced[i] = FakeBaseNextToken(forced_prefix);
    forced_prefix.push_back(forced[i]);
  }
  FakeConstraint constraint(forced, kFakeVocabSize);
  ASSERT_OK_AND_ASSIGN(auto decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<int> constrained_tokens,
      GenerateTokens(executor, prompt, kNumTokens, GreedySamplerParams(),
                     nullptr, decoder.get()));
  EXPECT_EQ(constrained_tokens,
            std::vector<int>(forced.begin(), forced.begin() + kNumTokens));
  EXPECT_GT(drafter->policy_stats().rounds, 0);
  EXPECT_EQ(hooks.begin_calls, 0);
  EXPECT_THAT(hooks.prepare_calls, IsEmpty());
  EXPECT_EQ(drafter->prepared_rounds(), 0);

  // Lenience. The exact drafter's drafts are the base model's tokens, so the
  // tokens are exact all the same.
  const int64_t rounds_before_lenience = drafter->policy_stats().rounds;
  RandomState lenient_rng = RandomState::FromSeed(7);
  ASSERT_OK_AND_ASSIGN(
      const std::vector<int> lenient_tokens,
      GenerateTokens(executor, prompt, kNumTokens, GreedySamplerParams(),
                     &lenient_rng, nullptr, /*lenience=*/0.5f));
  EXPECT_EQ(lenient_tokens, ExpectedTokens(prompt, kNumTokens));
  EXPECT_GT(drafter->policy_stats().rounds, rounds_before_lenience);
  EXPECT_EQ(hooks.begin_calls, 0);
  EXPECT_THAT(hooks.prepare_calls, IsEmpty());
  EXPECT_EQ(drafter->prepared_rounds(), 0);

  // Without either, the passes of the same executor are prepared.
  ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens,
                       GenerateTokens(executor, prompt, kNumTokens));
  EXPECT_EQ(tokens, ExpectedTokens(prompt, kNumTokens));
  EXPECT_GT(hooks.begin_calls, 0);
  EXPECT_EQ(hooks.begin_calls, hooks.end_calls);
  EXPECT_GT(drafter->prepared_rounds(), 0);
  EXPECT_EQ(hooks.open_scopes, 0);
}

// A round that fails in the interface fails its decode call with the scope
// closed and no run in flight; the next call primes the drafter again, and no
// token is lost or changed.
TEST(StatefulMtpVerifyPrepareTest, ErrorsEndTheScopeAndTheRun) {
  enum class Failure { kBegin, kPrepare, kEnd };
  const std::vector<int> prompt = {1, 4, 2, 6, 3};
  constexpr int kNumTokens = 36;
  for (const std::string& drafter_file :
       {"fake_drafter_exact.tflite", "fake_drafter_partial.tflite"}) {
    ASSERT_OK_AND_ASSIGN(
        auto resources,
        FakeStatefulModelResources::Create(
            FakeStatefulModelBundle{.drafter_file = drafter_file}));
    for (Failure failure :
         {Failure::kBegin, Failure::kPrepare, Failure::kEnd}) {
      for (int requested_drafts : {1, 2, 3}) {
        SCOPED_TRACE(absl::StrCat(drafter_file, " failure ",
                                  static_cast<int>(failure),
                                  " drafts=", requested_drafts));
        RecordingVerifyPrepareHooks hooks;
        StatefulMtpDrafterOptions options =
            DrafterOptions(requested_drafts, /*verifier_prepares=*/false);
        options.policy_options.verify_prepare_hooks_for_testing = &hooks;
        options.policy_options.round_events_for_testing = &hooks.events;
        ASSERT_OK_AND_ASSIGN(DrafterUnderTest under_test,
                             CreateDrafterUnderTest(*resources, options));
        LlmExecutor& executor = *under_test.executor;

        ASSERT_OK(StartContext(executor, prompt));
        std::vector<int> tokens;
        auto decode_into_tokens = [&]() -> absl::Status {
          ABSL_ASSIGN_OR_RETURN(auto step_tokens, executor.Decode());
          if (step_tokens.size() != 1 || step_tokens[0].empty()) {
            return absl::InternalError("Expected one non-empty candidate.");
          }
          tokens.insert(tokens.end(), step_tokens[0].begin(),
                        step_tokens[0].end());
          return absl::OkStatus();
        };
        // The first calls prime the drafter and run rounds.
        for (int call = 0; call < 3; ++call) {
          ASSERT_OK(decode_into_tokens());
        }
        ASSERT_TRUE(under_test.speculative->primed_for_testing());

        // The next round that prepares its pass fails once. The call that
        // runs it returns the error, with no token.
        bool* fail_next = nullptr;
        switch (failure) {
          case Failure::kBegin:
            fail_next = &hooks.fail_next_begin;
            break;
          case Failure::kPrepare:
            fail_next = &hooks.fail_next_prepare;
            break;
          case Failure::kEnd:
            fail_next = &hooks.fail_next_end;
            break;
        }
        *fail_next = true;
        int failed_calls = 0;
        for (int call = 0; call < 12 && failed_calls == 0; ++call) {
          const size_t events_before = hooks.events.size();
          const absl::Status status = decode_into_tokens();
          if (!status.ok()) {
            ++failed_calls;
            EXPECT_THAT(status, StatusIs(absl::StatusCode::kInternal,
                                         HasSubstr("failed for the test")));
            // The scope is closed, and the drafter is to be primed again.
            EXPECT_EQ(hooks.open_scopes, 0);
            EXPECT_FALSE(under_test.speculative->primed_for_testing());
            // A run that was started had its draft id read, and the pass of
            // the round was not run.
            const std::vector<std::string> failed_events(
                hooks.events.begin() + events_before, hooks.events.end());
            int started = 0;
            int read = 0;
            for (const std::string& event : failed_events) {
              started += event == "StartMtp" ? 1 : 0;
              read += event == "ReadDraftId" ? 1 : 0;
            }
            EXPECT_EQ(started, read);
            EXPECT_THAT(failed_events, Not(::testing::Contains("Verify")));
            switch (failure) {
              case Failure::kBegin:
                EXPECT_EQ(failed_events.back(), "BeginDeferred");
                break;
              case Failure::kPrepare:
              case Failure::kEnd:
                EXPECT_EQ(failed_events.back(), "ReadDraftId");
                break;
            }
            // Drop the events of the failed round for the order check below.
            hooks.events.resize(events_before);
          }
        }
        ASSERT_EQ(failed_calls, 1);
        ASSERT_FALSE(*fail_next);

        // The calls after it continue where the failed round stood.
        while (static_cast<int>(tokens.size()) < kNumTokens) {
          ASSERT_OK(decode_into_tokens());
        }
        EXPECT_EQ(tokens,
                  ExpectedTokens(prompt, static_cast<int>(tokens.size())));
        EXPECT_EQ(hooks.open_scopes, 0);
        EXPECT_EQ(hooks.nested_scopes, 0);
        EXPECT_EQ(hooks.unmatched_ends, 0);
        EXPECT_GT(under_test.drafter->prepared_rounds(), 0);
        EXPECT_GT(ExpectPreparedRoundOrder(hooks.events), 0);
      }
    }
  }
}

}  // namespace
}  // namespace litert::lm::nvidia
