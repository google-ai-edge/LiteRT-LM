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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_ROLLING_STATE_VERIFIER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_ROLLING_STATE_VERIFIER_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/random_state.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/sampler_params.pb.h"

namespace litert::lm::nvidia {

// Selected verify signature and its static pass width W >= 2.
struct SelectedVerifySignature {
  std::string key;
  int width = 0;
};

// Selects one verify signature from `base_model`:
//   - If `requested_draft_tokens` is unset, picks the narrowest verify
//     signature with width W >= 2.
//   - If `requested_draft_tokens` is set (>= 1), picks the narrowest verify
//     signature with width W >= *requested_draft_tokens + 1.
// If `selected_signatures` is non-empty, only signatures present in it are
// considered.
absl::StatusOr<SelectedVerifySignature> SelectRollingVerifySignature(
    const Model& base_model, std::optional<int> requested_draft_tokens,
    absl::Span<const std::string> selected_signatures = {});
absl::StatusOr<SelectedVerifySignature> SelectRollingVerifySignature(
    const CompiledModel& base_model, std::optional<int> requested_draft_tokens,
    absl::Span<const std::string> selected_signatures = {});

// Per-tensor buffer-type compatibility check for one compiled signature.
struct StateBufferCompatibilityCheck {
  absl::string_view tensor_name;
  // Shared state buffer type (e.g. from `decode`/`prefill*` or `mtp_step`
  // input). `TensorBufferType::kHostMemory` trivially passes.
  TensorBufferType state_type = TensorBufferType::kHostMemory;
  absl::Span<const TensorBufferType> input_supported_types;
  absl::Span<const TensorBufferType> output_supported_types;
};

// Resolves a shared state tensor's non-host buffer type from candidate
// reference signatures' supported type lists (in priority order, e.g. `decode`
// then active `prefill*`). Returns the first non-host primary (`[0]`) type, or
// `TensorBufferType::kHostMemory` when all reference signatures are host-only
// or empty.
TensorBufferType ResolvePreferredStateBufferType(
    absl::Span<const absl::Span<const TensorBufferType>>
        reference_supported_types);

// Verifies that every non-host state tensor in `checks` can share its device
// buffer type across `signature_key`'s input and output buffer requirements.
// Returns `FailedPreconditionError` naming `signature_key`, the mismatch count,
// and the first mismatching tensor when any non-host state cannot be shared.
absl::Status CheckStateBufferCompatibility(
    absl::string_view signature_key,
    absl::Span<const StateBufferCompatibilityCheck> checks);

// Wraps one `LlmLiteRtVerifier` for a verify signature that emits per-row
// rolling verify states (`kv_cache_vstep<t>_<suffix>`) and/or maintains
// micro-block position rings without step outputs.
//
// Rolling state rollbacks go through `TensorBufferCopier` (one batched copy per
// non-full pass). Position rings lacking step outputs are protected without
// extra copies by `max_draft_tokens(position)`, which ensures a draft row never
// completes a micro-block.
class RollingStateVerifier {
 public:
  // Creation options for `RollingStateVerifier`.
  struct Options {
    std::optional<int> requested_draft_tokens;
    // Enables the micro-block guard (`max_draft_tokens(position)`) for rank-3
    // position-ring states lacking step outputs. Set false only for
    // measurements or tests verifying corruption without the guard.
    bool enable_ring_guard = true;
    // When true, binds scratch copies of rolling states as verify inputs to
    // avoid in-place read-after-write aliasing on backends that require it.
    bool copy_rolling_inputs = false;
  };

  // Counts of each state class discovered in the verify signature.
  struct StatePlanSummary {
    int rolling_states = 0;
    int position_ring_states = 0;
    int position_indexed_states = 0;
  };

  // Outcome of one `Verify()` pass.
  struct Result {
    int num_accepted = 0;
    // The verifier's sampled token after the accepted prefix.
    int next_token = -1;
    int num_lenient_accepted = 0;
    std::unique_ptr<Constraint::State> constraint_state;
  };

  static absl::StatusOr<std::unique_ptr<RollingStateVerifier>> Create(
      const SpeculativeDrafterHost& host,
      std::optional<int> requested_draft_tokens);
  static absl::StatusOr<std::unique_ptr<RollingStateVerifier>> Create(
      const SpeculativeDrafterHost& host, const Options& options);

  ~RollingStateVerifier();

  absl::string_view signature_key() const { return verifier_->signature_key(); }
  int width() const { return verifier_->width(); }
  const StatePlanSummary& state_plan_summary() const {
    return state_plan_summary_;
  }
  int64_t rollbacks() const { return rollbacks_; }
  absl::Duration rollback_time() const { return rollback_time_; }

  // Returns the maximum number of draft tokens a round starting at `position`
  // may verify (`0 .. width() - 1`). Equals `width() - 1` when no unstepped
  // position ring exists or the micro-block guard is disabled; otherwise caps
  // real rows so no draft row completes a micro-block (0 at `position % R == R
  // - 2`).
  int max_draft_tokens(int position) const;

  absl::Status UpdateSamplerConfig(const proto::SamplerParameters& params);
  const proto::SamplerParameters& sampler_params() const {
    return verifier_->sampler_params();
  }

  // Verifies `drafts` (holding `0 .. max_draft_tokens(position)` tokens) after
  // `pending_token` at `position`, samples with the configured session
  // sampler, and rolls rolling states back to the accepted prefix.
  absl::StatusOr<Result> Verify(
      int position, int pending_token, absl::Span<const int> drafts,
      StateInterface& state,
      DraftConstraintStates* absl_nullable constraint_states,
      RandomState* absl_nullable random_state, float lenience,
      absl::Span<const int> preceding_tokens);

  // Returns a non-state output buffer of the last verify pass (e.g.
  // `mtp_hidden`). Rows `[0, 1 + num_accepted)` remain valid until the next
  // pass.
  absl::StatusOr<TensorBuffer*> GetOutputBuffer(absl::string_view name);

 private:
  struct PassContext;

  RollingStateVerifier(CompiledModel& base_model, TensorBufferCopier& copier,
                       bool enable_ring_guard,
                       StatePlanSummary state_plan_summary,
                       std::vector<int> ring_sizes,
                       std::unique_ptr<PassContext> pass_context,
                       std::unique_ptr<LlmLiteRtVerifier> verifier);

  CompiledModel& base_model_;
  TensorBufferCopier& copier_;
  bool enable_ring_guard_ = true;
  StatePlanSummary state_plan_summary_;
  std::vector<int> ring_sizes_;
  // Declared before `verifier_` so `verifier_`'s persistent buffer maps and
  // pass runner wrapper always see live state-key storage and `PassContext`.
  std::set<std::string, std::less<>> owned_state_keys_;
  std::unique_ptr<PassContext> pass_context_;
  std::unique_ptr<LlmLiteRtVerifier> verifier_;
  int64_t rollbacks_ = 0;
  absl::Duration rollback_time_ = absl::ZeroDuration();
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_ROLLING_STATE_VERIFIER_H_
