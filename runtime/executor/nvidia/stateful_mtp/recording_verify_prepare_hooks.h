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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_RECORDING_VERIFY_PREPARE_HOOKS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_RECORDING_VERIFY_PREPARE_HOOKS_H_

#include <functional>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "runtime/executor/nvidia/stateful_mtp/rolling_state_verifier.h"
#include "runtime/executor/nvidia/stateful_mtp/verify_prepare_bridge.h"
#include "runtime/executor/state_interface.h"

namespace litert::lm::nvidia {

// A stand-in for the deferred-run and prepare interface, for tests of the
// order of the calls of a round: it records the calls and does nothing else.
// A verify pass after its `Prepare()` runs like any other.
//
// The calls are appended to `events` as `BeginDeferred`, `Prepare` and
// `EndDeferred`. A test gives the drafter the same list
// (`StatefulMtpPolicyOptions::round_events_for_testing`), so that the calls of
// both are in one order.
struct RecordingVerifyPrepareHooks : public VerifyPrepareHooks {
  // A `Prepare()` call, with copies of what its arguments referred to.
  struct PrepareCall {
    // The verifier of the call, which may be gone by the time a test looks at
    // the call, and the width of its verify pass.
    RollingStateVerifier* verifier = nullptr;
    int verifier_width = 0;
    int position = 0;
    int pending_token = 0;
    std::vector<int> known_drafts;
    int round_drafts = 0;
    StateInterface* state = nullptr;
    std::vector<int> preceding_tokens;
    // Whether the call was made inside a scope.
    bool in_scope = false;
  };

  bool SupportsDeferredRuns() override { return supports_deferred_runs; }

  bool CanPrepare(RollingStateVerifier& verifier) override {
    ++can_prepare_calls;
    return supports_deferred_runs &&
           (can_prepare == nullptr || can_prepare(verifier));
  }

  absl::Status BeginDeferred() override {
    events.push_back("BeginDeferred");
    ++begin_calls;
    if (fail_next_begin) {
      fail_next_begin = false;
      return absl::InternalError("BeginDeferred failed for the test.");
    }
    if (open_scopes > 0) {
      ++nested_scopes;
    }
    ++open_scopes;
    return absl::OkStatus();
  }

  absl::Status EndDeferred() override {
    events.push_back("EndDeferred");
    ++end_calls;
    if (open_scopes == 0) {
      ++unmatched_ends;
    } else {
      --open_scopes;
    }
    if (fail_next_end) {
      fail_next_end = false;
      return absl::InternalError("EndDeferred failed for the test.");
    }
    return absl::OkStatus();
  }

  absl::Status Prepare(RollingStateVerifier& verifier,
                       const VerifyPrepareArgs& args) override {
    events.push_back("Prepare");
    prepare_calls.push_back(PrepareCall{
        .verifier = &verifier,
        .verifier_width = verifier.width(),
        .position = args.position,
        .pending_token = args.pending_token,
        .known_drafts = std::vector<int>(args.known_drafts.begin(),
                                         args.known_drafts.end()),
        .round_drafts = args.round_drafts,
        .state = args.state,
        .preceding_tokens = std::vector<int>(args.preceding_tokens.begin(),
                                             args.preceding_tokens.end()),
        .in_scope = open_scopes > 0,
    });
    if (fail_next_prepare) {
      fail_next_prepare = false;
      return absl::InternalError("Prepare failed for the test.");
    }
    return absl::OkStatus();
  }

  // What the hooks answer.
  bool supports_deferred_runs = true;
  // Whether a verifier can prepare; every verifier if null.
  std::function<bool(RollingStateVerifier&)> can_prepare;
  // The next call of the kind fails, once.
  bool fail_next_begin = false;
  bool fail_next_prepare = false;
  bool fail_next_end = false;

  // What the hooks saw.
  std::vector<std::string> events;
  std::vector<PrepareCall> prepare_calls;
  int can_prepare_calls = 0;
  int begin_calls = 0;
  int end_calls = 0;
  // Scopes that are open now, scopes that were opened inside another, and
  // `EndDeferred()` calls without an open scope.
  int open_scopes = 0;
  int nested_scopes = 0;
  int unmatched_ends = 0;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_RECORDING_VERIFY_PREPARE_HOOKS_H_
