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

#include "runtime/executor/nvidia/stateful_mtp/verify_prepare_bridge.h"

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/executor/nvidia/stateful_mtp/rolling_state_verifier.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/state_interface.h"

namespace litert::lm::nvidia {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

// Set in the joined build, where the real copier and verifier must have the
// members that the bridge calls.
constexpr char kEnvExpectInterface[] =
    "LITERT_NVIDIA_MTP_EXPECT_VERIFY_PREPARE_INTERFACE";

// A state that is only passed by reference.
class FakeState : public StateInterface {
 public:
  int GetNumEntries() const override { return 0; }
  int GetBatchSize() const override { return 1; }
  absl::StatusOr<std::string> Serialize() const override {
    return std::string();
  }
  absl::Status Load(absl::string_view /*serialized_state*/) override {
    return absl::OkStatus();
  }
  absl::Status SelectAndCopyFrom(StateInterface& /*other*/,
                                 int /*batch_index*/) override {
    return absl::OkStatus();
  }
  absl::Status BroadcastAndCopyFrom(StateInterface& /*other*/) override {
    return absl::OkStatus();
  }
  absl::StatusOr<std::unique_ptr<StateInterface>> DeepCopy() const override {
    return absl::UnimplementedError("Not copied.");
  }
  bool IsRewindable() const override { return false; }
  bool Contains(absl::string_view /*tensor_name*/) const override {
    return false;
  }
  absl::Status Clear() override { return absl::OkStatus(); }
};

// Copiers with deferred runs whose members return nothing and are const
// where they can be, and whose members return a status and are not const.
struct VoidCopier {
  bool SupportsDeferredRuns() const { return supports; }
  void BeginDeferred() { calls->push_back("BeginDeferred"); }
  void EndDeferred() { calls->push_back("EndDeferred"); }

  bool supports = true;
  std::vector<std::string>* calls = nullptr;
};

struct StatusCopier {
  bool SupportsDeferredRuns() { return supports; }
  absl::Status BeginDeferred() {
    calls->push_back("BeginDeferred");
    return begin_status;
  }
  absl::Status EndDeferred() {
    calls->push_back("EndDeferred");
    return end_status;
  }

  bool supports = true;
  absl::Status begin_status;
  absl::Status end_status;
  std::vector<std::string>* calls = nullptr;
};

// Copiers without deferred runs: no member, and not all of them.
struct PlainCopier {};

struct CopierWithoutEnd {
  bool SupportsDeferredRuns() const { return true; }
  void BeginDeferred() {}
};

// What a fake verifier's `Prepare()` was called with.
struct PrepareRecord {
  int position = 0;
  int pending_token = 0;
  std::vector<int> known_drafts;
  int round_drafts = 0;
  const StateInterface* state = nullptr;
  std::vector<int> preceding_tokens;
};

// Verifiers that can prepare a pass, with the two shapes of the members.
struct VoidVerifier {
  bool CanPrepare() const { return can_prepare; }
  void Prepare(int position, int pending_token,
               absl::Span<const int> known_drafts, int round_drafts,
               StateInterface& state, absl::Span<const int> preceding_tokens) {
    calls->push_back("Prepare");
    records.push_back(PrepareRecord{
        .position = position,
        .pending_token = pending_token,
        .known_drafts =
            std::vector<int>(known_drafts.begin(), known_drafts.end()),
        .round_drafts = round_drafts,
        .state = &state,
        .preceding_tokens =
            std::vector<int>(preceding_tokens.begin(), preceding_tokens.end()),
    });
  }

  bool can_prepare = true;
  std::vector<PrepareRecord> records;
  std::vector<std::string>* calls = nullptr;
};

struct StatusVerifier {
  bool CanPrepare() { return can_prepare; }
  absl::Status Prepare(int position, int pending_token,
                       absl::Span<const int> known_drafts, int round_drafts,
                       StateInterface& state,
                       absl::Span<const int> preceding_tokens) const {
    calls->push_back("Prepare");
    records->push_back(PrepareRecord{
        .position = position,
        .pending_token = pending_token,
        .known_drafts =
            std::vector<int>(known_drafts.begin(), known_drafts.end()),
        .round_drafts = round_drafts,
        .state = &state,
        .preceding_tokens =
            std::vector<int>(preceding_tokens.begin(), preceding_tokens.end()),
    });
    return prepare_status;
  }

  bool can_prepare = true;
  absl::Status prepare_status;
  std::vector<PrepareRecord>* records = nullptr;
  std::vector<std::string>* calls = nullptr;
};

// Verifiers that cannot: no member; a `Prepare()` with other parameters (no
// draft count); and no `CanPrepare()`.
struct PlainVerifier {};

struct VerifierWithOtherParameters {
  bool CanPrepare() const { return true; }
  void Prepare(int /*position*/, int /*pending_token*/,
               absl::Span<const int> /*known_drafts*/,
               StateInterface& /*state*/,
               absl::Span<const int> /*preceding_tokens*/) {
    ++calls;
  }

  int calls = 0;
};

struct VerifierWithoutCanPrepare {
  void Prepare(int /*position*/, int /*pending_token*/,
               absl::Span<const int> /*known_drafts*/, int /*round_drafts*/,
               StateInterface& /*state*/,
               absl::Span<const int> /*preceding_tokens*/) {}
};

// The detection is a compile-time constant.
static_assert(verify_prepare_bridge::kHasDeferredRuns<VoidCopier>);
static_assert(verify_prepare_bridge::kHasDeferredRuns<StatusCopier>);
static_assert(!verify_prepare_bridge::kHasDeferredRuns<PlainCopier>);
static_assert(!verify_prepare_bridge::kHasDeferredRuns<CopierWithoutEnd>);
static_assert(verify_prepare_bridge::kHasPrepare<VoidVerifier>);
static_assert(verify_prepare_bridge::kHasPrepare<StatusVerifier>);
static_assert(!verify_prepare_bridge::kHasPrepare<PlainVerifier>);
static_assert(!verify_prepare_bridge::kHasPrepare<VerifierWithOtherParameters>);
static_assert(!verify_prepare_bridge::kHasPrepare<VerifierWithoutCanPrepare>);
static_assert(kVerifyPrepareCompiledIn ==
              (verify_prepare_bridge::kHasDeferredRuns<TensorBufferCopier> &&
               verify_prepare_bridge::kHasPrepare<RollingStateVerifier>));
// The copier and the verifier of this build have the members: the bridge
// finds the interface that it is to call.
static_assert(kVerifyPrepareCompiledIn);

// T-VP1.
TEST(VerifyPrepareBridgeTest, DetectsTheMembers) {
  // Members that return nothing or a status, const or not.
  EXPECT_TRUE(verify_prepare_bridge::kHasDeferredRuns<VoidCopier>);
  EXPECT_TRUE(verify_prepare_bridge::kHasDeferredRuns<StatusCopier>);
  EXPECT_TRUE(verify_prepare_bridge::kHasPrepare<VoidVerifier>);
  EXPECT_TRUE(verify_prepare_bridge::kHasPrepare<StatusVerifier>);

  // Types without the members, or without all of them.
  EXPECT_FALSE(verify_prepare_bridge::kHasDeferredRuns<PlainCopier>);
  EXPECT_FALSE(verify_prepare_bridge::kHasDeferredRuns<CopierWithoutEnd>);
  EXPECT_FALSE(verify_prepare_bridge::kHasPrepare<PlainVerifier>);
  EXPECT_FALSE(verify_prepare_bridge::kHasPrepare<VerifierWithoutCanPrepare>);

  // A `Prepare()` with other parameters is not the member.
  EXPECT_FALSE(verify_prepare_bridge::kHasPrepare<VerifierWithOtherParameters>);

  // The two capabilities are detected apart.
  EXPECT_FALSE(verify_prepare_bridge::kHasPrepare<VoidCopier>);
  EXPECT_FALSE(verify_prepare_bridge::kHasDeferredRuns<VoidVerifier>);
}

// T-VP2.
TEST(VerifyPrepareBridgeTest, ForwardsCallsAndStatuses) {
  FakeState state;
  const std::vector<int> known_drafts = {11, 12};
  const std::vector<int> preceding_tokens = {5, 6, 7};
  const VerifyPrepareArgs args{.position = 9,
                               .pending_token = 4,
                               .known_drafts = known_drafts,
                               .round_drafts = 3,
                               .state = &state,
                               .preceding_tokens = preceding_tokens};
  std::vector<std::string> calls;

  // Members that return nothing: OK.
  {
    VoidCopier copier{.calls = &calls};
    VoidVerifier verifier{.calls = &calls};
    EXPECT_TRUE(verify_prepare_bridge::SupportsDeferredRuns(copier));
    EXPECT_TRUE(verify_prepare_bridge::CanPrepare(verifier));
    EXPECT_THAT(verify_prepare_bridge::BeginDeferred(copier), IsOk());
    EXPECT_THAT(verify_prepare_bridge::Prepare(verifier, args), IsOk());
    EXPECT_THAT(verify_prepare_bridge::EndDeferred(copier), IsOk());
    EXPECT_THAT(calls, ElementsAre("BeginDeferred", "Prepare", "EndDeferred"));
    // The arguments arrive unchanged, the state by address.
    ASSERT_EQ(verifier.records.size(), 1);
    EXPECT_EQ(verifier.records[0].position, 9);
    EXPECT_EQ(verifier.records[0].pending_token, 4);
    EXPECT_EQ(verifier.records[0].known_drafts, known_drafts);
    EXPECT_EQ(verifier.records[0].round_drafts, 3);
    EXPECT_EQ(verifier.records[0].state, &state);
    EXPECT_EQ(verifier.records[0].preceding_tokens, preceding_tokens);

    copier.supports = false;
    verifier.can_prepare = false;
    EXPECT_FALSE(verify_prepare_bridge::SupportsDeferredRuns(copier));
    EXPECT_FALSE(verify_prepare_bridge::CanPrepare(verifier));
  }

  // Members that return a status: that status.
  {
    calls.clear();
    std::vector<PrepareRecord> records;
    StatusCopier copier{.calls = &calls};
    StatusVerifier verifier{.records = &records, .calls = &calls};
    EXPECT_TRUE(verify_prepare_bridge::SupportsDeferredRuns(copier));
    EXPECT_TRUE(verify_prepare_bridge::CanPrepare(verifier));
    EXPECT_THAT(verify_prepare_bridge::BeginDeferred(copier), IsOk());
    EXPECT_THAT(verify_prepare_bridge::Prepare(verifier, args), IsOk());
    EXPECT_THAT(verify_prepare_bridge::EndDeferred(copier), IsOk());
    ASSERT_EQ(records.size(), 1);
    EXPECT_EQ(records[0].position, 9);
    EXPECT_EQ(records[0].known_drafts, known_drafts);
    EXPECT_EQ(records[0].state, &state);

    copier.begin_status = absl::UnavailableError("begin");
    copier.end_status = absl::DataLossError("end");
    verifier.prepare_status = absl::AbortedError("prepare");
    EXPECT_THAT(verify_prepare_bridge::BeginDeferred(copier),
                StatusIs(absl::StatusCode::kUnavailable));
    EXPECT_THAT(verify_prepare_bridge::Prepare(verifier, args),
                StatusIs(absl::StatusCode::kAborted));
    EXPECT_THAT(verify_prepare_bridge::EndDeferred(copier),
                StatusIs(absl::StatusCode::kDataLoss));
    EXPECT_THAT(calls, ElementsAre("BeginDeferred", "Prepare", "EndDeferred",
                                   "BeginDeferred", "Prepare", "EndDeferred"));

    // A pass is prepared for a state.
    VerifyPrepareArgs no_state = args;
    no_state.state = nullptr;
    EXPECT_THAT(verify_prepare_bridge::Prepare(verifier, no_state),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_EQ(records.size(), 2);
  }

  // Types without the members: false, FailedPrecondition, and no call.
  {
    PlainCopier copier;
    PlainVerifier verifier;
    VerifierWithOtherParameters other_verifier;
    EXPECT_FALSE(verify_prepare_bridge::SupportsDeferredRuns(copier));
    EXPECT_THAT(verify_prepare_bridge::BeginDeferred(copier),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    EXPECT_THAT(verify_prepare_bridge::EndDeferred(copier),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    EXPECT_FALSE(verify_prepare_bridge::CanPrepare(verifier));
    EXPECT_THAT(verify_prepare_bridge::Prepare(verifier, args),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    EXPECT_FALSE(verify_prepare_bridge::CanPrepare(other_verifier));
    EXPECT_THAT(verify_prepare_bridge::Prepare(other_verifier, args),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    EXPECT_EQ(other_verifier.calls, 0);
  }

  // The hooks over a copier and a verifier: a pass can be prepared only if
  // both say so, and a scope with a preparation in it reaches them in order.
  {
    calls.clear();
    VoidCopier copier{.calls = &calls};
    VoidVerifier verifier{.calls = &calls};
    BridgedVerifyPrepareHooks<VoidCopier, VoidVerifier> hooks(copier);
    EXPECT_TRUE(hooks.SupportsDeferredRuns());
    EXPECT_TRUE(hooks.CanPrepare(verifier));
    verifier.can_prepare = false;
    EXPECT_FALSE(hooks.CanPrepare(verifier));
    verifier.can_prepare = true;
    copier.supports = false;
    EXPECT_FALSE(hooks.SupportsDeferredRuns());
    EXPECT_FALSE(hooks.CanPrepare(verifier));
    copier.supports = true;

    VerifyPrepareHooksFor<VoidVerifier>& base_hooks = hooks;
    {
      DeferredRunScope<VerifyPrepareHooksFor<VoidVerifier>> scope(base_hooks);
      ASSERT_THAT(scope.Begin(), IsOk());
      EXPECT_THAT(base_hooks.Prepare(verifier, args), IsOk());
      EXPECT_THAT(scope.End(), IsOk());
    }
    EXPECT_THAT(calls, ElementsAre("BeginDeferred", "Prepare", "EndDeferred"));
    ASSERT_EQ(verifier.records.size(), 1);
    EXPECT_EQ(verifier.records[0].state, &state);
    EXPECT_EQ(verifier.records[0].round_drafts, 3);
  }

  // The hooks over types without the members can prepare nothing.
  {
    PlainCopier copier;
    PlainVerifier verifier;
    BridgedVerifyPrepareHooks<PlainCopier, PlainVerifier> hooks(copier);
    EXPECT_FALSE(hooks.SupportsDeferredRuns());
    EXPECT_FALSE(hooks.CanPrepare(verifier));
    EXPECT_THAT(hooks.BeginDeferred(),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    EXPECT_THAT(hooks.Prepare(verifier, args),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    EXPECT_THAT(hooks.EndDeferred(),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }
}

// T-VP3.
TEST(VerifyPrepareBridgeTest, DeferredRunScopeEndsOnce) {
  using Hooks = BridgedVerifyPrepareHooks<StatusCopier, StatusVerifier>;
  std::vector<std::string> calls;

  // `End()`, then destruction: one `EndDeferred()`.
  {
    StatusCopier copier{.calls = &calls};
    Hooks hooks(copier);
    {
      DeferredRunScope<Hooks> scope(hooks);
      ASSERT_THAT(scope.Begin(), IsOk());
      EXPECT_THAT(scope.End(), IsOk());
      // A scope that was closed is not closed again.
      EXPECT_THAT(scope.End(), StatusIs(absl::StatusCode::kFailedPrecondition));
    }
    EXPECT_THAT(calls, ElementsAre("BeginDeferred", "EndDeferred"));
  }

  // Destruction without `End()`: one.
  {
    calls.clear();
    StatusCopier copier{.calls = &calls};
    Hooks hooks(copier);
    {
      DeferredRunScope<Hooks> scope(hooks);
      ASSERT_THAT(scope.Begin(), IsOk());
      // A scope is not opened twice.
      EXPECT_THAT(scope.Begin(),
                  StatusIs(absl::StatusCode::kFailedPrecondition));
    }
    EXPECT_THAT(calls, ElementsAre("BeginDeferred", "EndDeferred"));
  }

  // A scope that was never opened, and one whose `Begin()` failed: none.
  {
    calls.clear();
    StatusCopier copier{.calls = &calls};
    Hooks hooks(copier);
    {
      DeferredRunScope<Hooks> scope(hooks);
    }
    EXPECT_THAT(calls, IsEmpty());

    copier.begin_status = absl::UnavailableError("begin");
    {
      DeferredRunScope<Hooks> scope(hooks);
      EXPECT_THAT(scope.Begin(), StatusIs(absl::StatusCode::kUnavailable));
      EXPECT_THAT(scope.End(), StatusIs(absl::StatusCode::kFailedPrecondition));
    }
    EXPECT_THAT(calls, ElementsAre("BeginDeferred"));
  }

  // A failing `EndDeferred()` is what `End()` returns, and the scope is
  // closed all the same.
  {
    calls.clear();
    StatusCopier copier{.calls = &calls};
    copier.end_status = absl::DataLossError("end");
    Hooks hooks(copier);
    {
      DeferredRunScope<Hooks> scope(hooks);
      ASSERT_THAT(scope.Begin(), IsOk());
      EXPECT_THAT(scope.End(), StatusIs(absl::StatusCode::kDataLoss));
    }
    EXPECT_THAT(calls, ElementsAre("BeginDeferred", "EndDeferred"));
  }

  // A failing `EndDeferred()` at destruction is dropped.
  {
    calls.clear();
    StatusCopier copier{.calls = &calls};
    copier.end_status = absl::DataLossError("end");
    Hooks hooks(copier);
    {
      DeferredRunScope<Hooks> scope(hooks);
      ASSERT_THAT(scope.Begin(), IsOk());
    }
    EXPECT_THAT(calls, ElementsAre("BeginDeferred", "EndDeferred"));
  }
}

// T-VP4.
TEST(VerifyPrepareBridgeTest, RealTypesHaveTheMembersWhenJoined) {
  const bool deferred_run_copier =
      verify_prepare_bridge::kHasDeferredRuns<TensorBufferCopier>;
  const bool preparable_verifier =
      verify_prepare_bridge::kHasPrepare<RollingStateVerifier>;
  RecordProperty("deferred_run_copier", deferred_run_copier ? 1 : 0);
  RecordProperty("preparable_verifier", preparable_verifier ? 1 : 0);
  EXPECT_EQ(kVerifyPrepareCompiledIn,
            deferred_run_copier && preparable_verifier);

  // With the members there are hooks over a copier, also over one that does
  // not defer runs.
  std::unique_ptr<TensorBufferCopier> copier = CreateHostTensorBufferCopier();
  ASSERT_NE(copier, nullptr);
  EXPECT_EQ(CreateVerifyPrepareHooks(*copier) != nullptr,
            kVerifyPrepareCompiledIn);

  // Where the real copier and verifier are to have the members, a member that
  // the bridge does not find would leave the opt-in off without a word.
  const char* expect_interface = std::getenv(kEnvExpectInterface);
  if (expect_interface != nullptr &&
      absl::string_view(expect_interface) == "1") {
    EXPECT_TRUE(deferred_run_copier)
        << "TensorBufferCopier lacks SupportsDeferredRuns(), BeginDeferred() "
           "or EndDeferred() as verify_prepare_bridge.h calls them.";
    EXPECT_TRUE(preparable_verifier)
        << "RollingStateVerifier lacks CanPrepare() or Prepare() as "
           "verify_prepare_bridge.h calls them.";
  }
}

}  // namespace
}  // namespace litert::lm::nvidia
