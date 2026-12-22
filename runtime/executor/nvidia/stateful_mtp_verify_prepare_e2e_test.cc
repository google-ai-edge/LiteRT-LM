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

// The prepared verify pass of the NVIDIA stateful MTP drafter as a run turns
// it on: by the variables of the verifier, LITERT_NVIDIA_MTP_VERIFY_PREPARE=1
// and LITERT_NVIDIA_MTP_STATS=1, which the verifier reads once per process.
// The target sets them for the process of this test (`env` in BUILD), so the
// tests here set no option of the verifier.

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/nvidia/stateful_mtp/recording_verify_prepare_hooks.h"
#include "runtime/executor/nvidia/stateful_mtp/rolling_state_verifier.h"
#include "runtime/executor/nvidia/stateful_mtp/stateful_mtp_drafter.h"
#include "runtime/executor/nvidia/stateful_mtp/verify_prepare_bridge.h"
#include "runtime/executor/nvidia/stateful_mtp_e2e_test_utils.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::ElementsAre;

bool EnvIsOne(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && std::string(value) == "1";
}

// Whether the process has the variables of the target. A run that sets other
// values for them (`--test_env`) asks for something else than these tests are
// about, and they are skipped.
bool HasTheVariablesOfTheTarget() {
  return EnvIsOne(kEnvVerifyPrepare) && EnvIsOne(kEnvMtpStats);
}

// Hooks that record the calls like the stand-in, ask the verifier whether it
// can prepare a pass, and prepare the pass with the verifier. The scopes are
// recorded only: the drafter run has finished when `Prepare()` is called.
struct RealPrepareHooks : public RecordingVerifyPrepareHooks {
  RealPrepareHooks() {
    can_prepare = [](RollingStateVerifier& verifier) {
      return verify_prepare_bridge::CanPrepare(verifier);
    };
  }

  absl::Status Prepare(RollingStateVerifier& verifier,
                       const VerifyPrepareArgs& args) override {
    ABSL_RETURN_IF_ERROR(RecordingVerifyPrepareHooks::Prepare(verifier, args));
    ABSL_RETURN_IF_ERROR(verify_prepare_bridge::Prepare(verifier, args));
    ++verifier_prepare_calls;
    return absl::OkStatus();
  }

  // The calls of the verifier's `Prepare()` that returned OK.
  int64_t verifier_prepare_calls = 0;
};

// The prepared passes of the prompts of `RunPromptMatrix()` at 1, 2 and 3
// requested drafts: every round with a draft and a drafter run of its own.
int64_t ExpectedPreparedPasses(const std::string& drafter, int drafts) {
  if (drafter == "exact") {
    return drafts == 1 ? 193 : 104;
  }
  return drafts == 1 ? 132 : drafts == 2 ? 170 : 169;
}

// The counters and digests of `with` are those of `without`, and both runs
// emitted the tokens of plain decoding.
void ExpectSameExactRun(const MatrixRun& with, const MatrixRun& without) {
  const std::vector<std::vector<int>> plain_tokens = ExpectedMatrixTokens();
  EXPECT_EQ(with.tokens, plain_tokens);
  EXPECT_EQ(without.tokens, plain_tokens);
  EXPECT_EQ(with.rounds, without.rounds);
  EXPECT_EQ(with.drafted, without.drafted);
  EXPECT_EQ(with.accepted, without.accepted);
  EXPECT_EQ(with.emitted, without.emitted);
  EXPECT_EQ(with.guard_plain_steps, without.guard_plain_steps);
  EXPECT_EQ(with.hidden_digest, without.hidden_digest);
  EXPECT_EQ(with.digest_rows, without.digest_rows);
  EXPECT_EQ(with.token_digest, without.token_digest);
  EXPECT_GT(with.rounds, 0);
  EXPECT_GT(with.digest_rows, 0);
  // One verifier, with a timing line, and the same passes.
  ASSERT_EQ(with.verifier_timing_lines.size(), 1);
  ASSERT_EQ(without.verifier_timing_lines.size(), 1);
  EXPECT_EQ(SumOfCounter(with.verifier_timing_lines, " passes="),
            SumOfCounter(without.verifier_timing_lines, " passes="));
}

// The run without a prepared pass, in this process: the verifier can prepare
// a pass, the copier of the CPU does not defer runs, and nothing is prepared.
void ExpectAskedForAndNotTaken(const MatrixRun& without) {
  EXPECT_TRUE(without.verify_prepare_requested);
  EXPECT_FALSE(without.verify_prepare_available);
  EXPECT_THAT(without.verify_prepare_lines,
              ElementsAre("StatefulMtpDrafter: verify prepare: on (deferred "
                          "runs 0, verifiers that can prepare 0 of 1)"));
  EXPECT_EQ(without.prepared_rounds, 0);
  EXPECT_EQ(without.prepared_passes, 0);
  EXPECT_EQ(SumOfCounter(without.verifier_timing_lines, " prepared="), 0);
}

// Every pass that the drafter prepares with the verifier's own `Prepare()` is
// a pass that the verifier's `Verify()` completes as prepared, and the run has
// the tokens, the counters and the digests of the same run without.
TEST(StatefulMtpVerifyPrepareE2eTest, RealPrepareCompletesEveryPreparedPass) {
  if (!HasTheVariablesOfTheTarget()) {
    GTEST_SKIP() << "Needs " << kEnvVerifyPrepare << "=1 and " << kEnvMtpStats
                 << "=1, which the target sets.";
  }
  int64_t total_prepared_passes = 0;
  for (const char* drafter : {"exact", "partial"}) {
    ASSERT_OK_AND_ASSIGN(
        auto resources,
        FakeStatefulModelResources::Create(
            FakeStatefulModelBundle{.drafter_file = absl::StrCat(
                                        "fake_drafter_", drafter, ".tflite")}));
    for (const int requested_drafts : {1, 2, 3}) {
      const std::string name =
          absl::StrCat(drafter, "_drafts_", requested_drafts);
      SCOPED_TRACE(name);
      StatefulMtpDrafterOptions options;
      options.requested_draft_tokens = requested_drafts;

      ASSERT_OK_AND_ASSIGN(const MatrixRun without,
                           RunPromptMatrix(*resources, options));
      RealPrepareHooks hooks;
      options.policy_options.verify_prepare_hooks_for_testing = &hooks;
      ASSERT_OK_AND_ASSIGN(const MatrixRun with,
                           RunPromptMatrix(*resources, options));

      const int64_t prepared_by_verifier =
          SumOfCounter(with.verifier_timing_lines, " prepared=");
      RecordProperty(
          name, absl::StrCat(
                    "rounds=", with.rounds, " drafted=", with.drafted,
                    " accepted=", with.accepted, " emitted=", with.emitted,
                    " guard_plain_steps=", with.guard_plain_steps,
                    " digest_rows=", with.digest_rows,
                    " prepared_rounds=", with.prepared_rounds,
                    " prepared_passes=", with.prepared_passes,
                    " verifier_prepare_calls=", hooks.verifier_prepare_calls,
                    " verifier_passes=",
                    SumOfCounter(with.verifier_timing_lines, " passes="),
                    " verifier_prepared=", prepared_by_verifier,
                    " verifier_prepared_without=",
                    SumOfCounter(without.verifier_timing_lines, " prepared=")));

      ExpectSameExactRun(with, without);
      ExpectAskedForAndNotTaken(without);

      // Passes were prepared, by the verifier itself.
      EXPECT_TRUE(with.verify_prepare_available);
      EXPECT_THAT(with.verify_prepare_lines,
                  ElementsAre("StatefulMtpDrafter: verify prepare: on "
                              "(deferred runs 1, verifiers that can prepare 1 "
                              "of 1)"));
      EXPECT_GT(with.prepared_passes, 0)
          << "No pass was prepared: the verifier of the fake model cannot "
             "prepare a pass (`CanPrepare()` is false).";
      EXPECT_EQ(with.prepared_passes,
                ExpectedPreparedPasses(drafter, requested_drafts));
      EXPECT_EQ(with.prepared_rounds, with.prepared_passes);
      EXPECT_EQ(hooks.verifier_prepare_calls, with.prepared_passes);
      EXPECT_EQ(static_cast<int64_t>(hooks.prepare_calls.size()),
                with.prepared_passes);
      EXPECT_EQ(hooks.begin_calls, with.prepared_passes);
      EXPECT_EQ(hooks.end_calls, with.prepared_passes);
      EXPECT_EQ(hooks.open_scopes, 0);
      EXPECT_EQ(hooks.nested_scopes, 0);
      EXPECT_EQ(hooks.unmatched_ends, 0);
      // And `Verify()` completed every one of them as prepared: the verifier
      // counts as many prepared passes as the drafter.
      EXPECT_EQ(prepared_by_verifier, with.prepared_passes);

      total_prepared_passes += with.prepared_passes;
    }
  }
  RecordProperty("total_prepared_passes", total_prepared_passes);
}

// The same with nothing of a test between the drafter and the verifier: the
// variable makes the verifier able to prepare a pass, the copier says that it
// defers runs, and the drafter prepares its passes through its own bridge to
// the two.
TEST(StatefulMtpVerifyPrepareE2eTest, TheVariableAndADeferringCopierPrepare) {
  if (!HasTheVariablesOfTheTarget()) {
    GTEST_SKIP() << "Needs " << kEnvVerifyPrepare << "=1 and " << kEnvMtpStats
                 << "=1, which the target sets.";
  }
  int64_t total_prepared_passes = 0;
  for (const char* drafter : {"exact", "partial"}) {
    ASSERT_OK_AND_ASSIGN(
        auto resources,
        FakeStatefulModelResources::Create(
            FakeStatefulModelBundle{.drafter_file = absl::StrCat(
                                        "fake_drafter_", drafter, ".tflite")}));
    for (const int requested_drafts : {1, 2, 3}) {
      const std::string name =
          absl::StrCat(drafter, "_drafts_", requested_drafts, "_own_bridge");
      SCOPED_TRACE(name);
      StatefulMtpDrafterOptions options;
      options.requested_draft_tokens = requested_drafts;

      ASSERT_OK_AND_ASSIGN(const MatrixRun without,
                           RunPromptMatrix(*resources, options));
      ASSERT_OK_AND_ASSIGN(const MatrixRun with,
                           RunPromptMatrix(*resources, options,
                                           /*with_scope_copier=*/true));

      const int64_t prepared_by_verifier =
          SumOfCounter(with.verifier_timing_lines, " prepared=");
      RecordProperty(name,
                     absl::StrCat("rounds=", with.rounds,
                                  " prepared_rounds=", with.prepared_rounds,
                                  " prepared_passes=", with.prepared_passes,
                                  " copier_scopes=", with.copier_begin_calls,
                                  " verifier_prepared=", prepared_by_verifier));

      ExpectSameExactRun(with, without);
      ExpectAskedForAndNotTaken(without);

      EXPECT_TRUE(with.verify_prepare_requested);
      EXPECT_TRUE(with.verify_prepare_available);
      EXPECT_THAT(with.verify_prepare_lines,
                  ElementsAre("StatefulMtpDrafter: verify prepare: on "
                              "(deferred runs 1, verifiers that can prepare 1 "
                              "of 1)"));
      EXPECT_EQ(with.prepared_passes,
                ExpectedPreparedPasses(drafter, requested_drafts));
      EXPECT_EQ(with.prepared_rounds, with.prepared_passes);
      EXPECT_EQ(with.copier_begin_calls, with.prepared_passes);
      EXPECT_EQ(with.copier_end_calls, with.prepared_passes);
      EXPECT_EQ(with.copier_nested_scopes, 0);
      EXPECT_EQ(with.copier_unmatched_ends, 0);
      EXPECT_EQ(prepared_by_verifier, with.prepared_passes);

      total_prepared_passes += with.prepared_passes;
    }
  }
  RecordProperty("total_prepared_passes_own_bridge", total_prepared_passes);
}

}  // namespace
}  // namespace litert::lm::nvidia
