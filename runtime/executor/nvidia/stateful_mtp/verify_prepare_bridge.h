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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_VERIFY_PREPARE_BRIDGE_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_VERIFY_PREPARE_BRIDGE_H_

// The bridge to the prepared verify pass: the host work of a verify pass, done
// while the round's last drafter run is in flight.
//
// The pass is prepared with members of `TensorBufferCopier` (deferred runs)
// and of `RollingStateVerifier` (prepare) that those classes may or may not
// declare. This header is the one place that names them. It finds out at
// compile time whether they exist, so that the same source compiles either
// way: without them, the bridge reports the interface as absent and calls
// nothing.
//
// The members, as the bridge calls them:
//
//   copier.SupportsDeferredRuns()   -> bool
//   copier.BeginDeferred()          -> void or absl::Status
//   copier.EndDeferred()            -> void or absl::Status
//   verifier.CanPrepare()           -> bool
//   verifier.Prepare(int position, int pending_token,
//                    absl::Span<const int> known_drafts, int round_drafts,
//                    StateInterface& state,
//                    absl::Span<const int> preceding_tokens)
//                                   -> void or absl::Status
//
// A member with another return type does not compile here. A member with
// other parameters counts as absent.

#include <memory>
#include <type_traits>
#include <utility>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/executor/nvidia/stateful_mtp/rolling_state_verifier.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/state_interface.h"

namespace litert::lm::nvidia {

// What `Prepare()` is told of the verify pass that follows it. The pass
// verifies `known_drafts` and one more draft, which is not known yet.
struct VerifyPrepareArgs {
  int position = 0;
  int pending_token = 0;
  // The drafts of the pass but the last.
  absl::Span<const int> known_drafts;
  // The number of drafts of the pass: `known_drafts.size() + 1`.
  int round_drafts = 0;
  // Not owned, not null.
  StateInterface* state = nullptr;
  absl::Span<const int> preceding_tokens;
};

namespace verify_prepare_bridge {

// Whether `Copier` has deferred runs.
template <typename Copier>
inline constexpr bool kHasDeferredRuns = requires(Copier& copier) {
  copier.SupportsDeferredRuns();
  copier.BeginDeferred();
  copier.EndDeferred();
};

// Whether `Verifier` can prepare a verify pass.
template <typename Verifier>
inline constexpr bool kHasPrepare =
    requires(Verifier& verifier, StateInterface& state) {
      verifier.CanPrepare();
      verifier.Prepare(int{}, int{}, absl::Span<const int>(), int{}, state,
                       absl::Span<const int>());
    };

// The status of a bridged call that returns nothing or a status. Any other
// return type does not compile: a mismatch must not pass silently.
template <typename Call>
absl::Status StatusOf(Call&& call) {
  if constexpr (std::is_void_v<std::invoke_result_t<Call>>) {
    std::forward<Call>(call)();
    return absl::OkStatus();
  } else {
    return std::forward<Call>(call)();
  }
}

// False for a copier without deferred runs.
template <typename Copier>
bool SupportsDeferredRuns(Copier& copier) {
  if constexpr (kHasDeferredRuns<Copier>) {
    return copier.SupportsDeferredRuns();
  } else {
    return false;
  }
}

// FailedPrecondition, and no call, for a copier without deferred runs.
template <typename Copier>
absl::Status BeginDeferred(Copier& copier) {
  if constexpr (kHasDeferredRuns<Copier>) {
    return StatusOf([&copier] { return copier.BeginDeferred(); });
  } else {
    return absl::FailedPreconditionError("This copier has no deferred runs.");
  }
}

template <typename Copier>
absl::Status EndDeferred(Copier& copier) {
  if constexpr (kHasDeferredRuns<Copier>) {
    return StatusOf([&copier] { return copier.EndDeferred(); });
  } else {
    return absl::FailedPreconditionError("This copier has no deferred runs.");
  }
}

// False for a verifier that cannot prepare a pass.
template <typename Verifier>
bool CanPrepare(Verifier& verifier) {
  if constexpr (kHasPrepare<Verifier>) {
    return verifier.CanPrepare();
  } else {
    return false;
  }
}

// FailedPrecondition, and no call, for a verifier that cannot prepare a pass.
template <typename Verifier>
absl::Status Prepare(Verifier& verifier, const VerifyPrepareArgs& args) {
  if constexpr (kHasPrepare<Verifier>) {
    if (args.state == nullptr) {
      return absl::InvalidArgumentError(
          "A verify pass is prepared for a state.");
    }
    return StatusOf([&verifier, &args] {
      return verifier.Prepare(args.position, args.pending_token,
                              args.known_drafts, args.round_drafts, *args.state,
                              args.preceding_tokens);
    });
  } else {
    return absl::FailedPreconditionError(
        "This verifier cannot prepare a pass.");
  }
}

}  // namespace verify_prepare_bridge

// The deferred-run and prepare calls of a round, behind one interface: the
// bridge over the real copier and verifiers, or a stand-in in tests.
template <typename Verifier>
class VerifyPrepareHooksFor {
 public:
  virtual ~VerifyPrepareHooksFor() = default;

  // Whether the copier defers runs.
  virtual bool SupportsDeferredRuns() = 0;

  // Whether a pass of `verifier` can be prepared now: the copier defers runs
  // and the verifier can prepare.
  virtual bool CanPrepare(Verifier& verifier) = 0;

  // Opens and closes the scope of one deferred drafter run. Scopes do not
  // nest.
  virtual absl::Status BeginDeferred() = 0;
  virtual absl::Status EndDeferred() = 0;

  // Prepares the next verify pass of `verifier`, inside a scope.
  virtual absl::Status Prepare(Verifier& verifier,
                               const VerifyPrepareArgs& args) = 0;
};

// What the drafter holds.
using VerifyPrepareHooks = VerifyPrepareHooksFor<RollingStateVerifier>;

// The hooks over a copier and verifiers of the given types, through the
// functions of `verify_prepare_bridge`. `copier` must outlive them.
template <typename Copier, typename Verifier>
class BridgedVerifyPrepareHooks final : public VerifyPrepareHooksFor<Verifier> {
 public:
  explicit BridgedVerifyPrepareHooks(Copier& copier) : copier_(copier) {}

  bool SupportsDeferredRuns() override {
    return verify_prepare_bridge::SupportsDeferredRuns(copier_);
  }
  bool CanPrepare(Verifier& verifier) override {
    return verify_prepare_bridge::SupportsDeferredRuns(copier_) &&
           verify_prepare_bridge::CanPrepare(verifier);
  }
  absl::Status BeginDeferred() override {
    return verify_prepare_bridge::BeginDeferred(copier_);
  }
  absl::Status EndDeferred() override {
    return verify_prepare_bridge::EndDeferred(copier_);
  }
  absl::Status Prepare(Verifier& verifier,
                       const VerifyPrepareArgs& args) override {
    return verify_prepare_bridge::Prepare(verifier, args);
  }

 private:
  Copier& copier_;
};

// Whether this build's copier and verifier have the members.
inline constexpr bool kVerifyPrepareCompiledIn =
    verify_prepare_bridge::kHasDeferredRuns<TensorBufferCopier> &&
    verify_prepare_bridge::kHasPrepare<RollingStateVerifier>;

// The bridged hooks over `copier`, which must outlive them. Null if this
// build's copier and verifier lack the members.
inline std::unique_ptr<VerifyPrepareHooks> CreateVerifyPrepareHooks(
    TensorBufferCopier& copier) {
  if (!kVerifyPrepareCompiledIn) {
    return nullptr;
  }
  return std::make_unique<
      BridgedVerifyPrepareHooks<TensorBufferCopier, RollingStateVerifier>>(
      copier);
}

// The scope of one deferred run: `BeginDeferred()` at `Begin()`, and
// `EndDeferred()` at `End()`, or at destruction if `End()` was not reached.
// The status of an `EndDeferred()` at destruction is dropped: an error is on
// its way out already. `hooks` must outlive the scope.
template <typename Hooks>
class DeferredRunScope {
 public:
  explicit DeferredRunScope(Hooks& hooks) : hooks_(hooks) {}
  DeferredRunScope(const DeferredRunScope&) = delete;
  DeferredRunScope& operator=(const DeferredRunScope&) = delete;
  ~DeferredRunScope() {
    if (open_) {
      hooks_.EndDeferred().IgnoreError();
    }
  }

  // Opens the scope. A scope whose `Begin()` failed is not open.
  absl::Status Begin() {
    if (open_) {
      return absl::FailedPreconditionError(
          "The deferred run scope is open already.");
    }
    ABSL_RETURN_IF_ERROR(hooks_.BeginDeferred());
    open_ = true;
    return absl::OkStatus();
  }

  // Closes the scope, whatever `EndDeferred()` returns.
  absl::Status End() {
    if (!open_) {
      return absl::FailedPreconditionError(
          "The deferred run scope is not open.");
    }
    open_ = false;
    return hooks_.EndDeferred();
  }

 private:
  Hooks& hooks_;
  bool open_ = false;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_VERIFY_PREPARE_BRIDGE_H_
