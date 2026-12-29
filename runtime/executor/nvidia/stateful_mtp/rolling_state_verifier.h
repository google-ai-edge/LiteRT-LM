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
#include <random>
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

// Where the successful `Verify()` calls of a `RollingStateVerifier` spent
// their time, with `RollingStateVerifier::Options::timing_stats`. The times of
// a call add up to the call: `prep_time`, `pass_time`, the rollback,
// `commit_time`. Those of a pass add up to the pass: `pass_time` is
// `fill_time`, `bind_time`, `run_time` and `sample_time`, and `bind_time` is
// `vstep_bind_time`, `input_copy_time` and `ple_refill_time`.
struct RollingStateVerifierTimingStats {
  int64_t passes = 0;
  // Passes that rolled the rolling states back.
  int64_t rollbacks = 0;
  // Passes that kept every row.
  int64_t full = 0;
  // `kept[i]`: passes that kept `i + 1` rows (the pending token and `i`
  // drafts). `width()` entries.
  std::vector<int64_t> kept;
  // From the start of `Verify()` to the pass.
  absl::Duration prep_time = absl::ZeroDuration();
  // The pass of the base model's verifier: filling its inputs, the run,
  // sampling, acceptance.
  absl::Duration pass_time = absl::ZeroDuration();
  // Of `pass_time`: binding the buffers of this verifier before the run.
  absl::Duration bind_time = absl::ZeroDuration();
  // Of `pass_time`: the run of the verify signature.
  absl::Duration run_time = absl::ZeroDuration();
  // The rollback copies: `rollback_time()`.
  absl::Duration rollback_time = absl::ZeroDuration();
  // Committing the run to the state, after the rollback.
  absl::Duration commit_time = absl::ZeroDuration();
  // The bytes that the rollbacks copied.
  int64_t rollback_bytes = 0;
  // Of `pass_time`: from the start of the pass to the binding of this
  // verifier's buffers, in which the base model's verifier fills the inputs
  // of the pass.
  absl::Duration fill_time = absl::ZeroDuration();
  // Of `bind_time`: binding the outputs of the per-row rolling states.
  absl::Duration vstep_bind_time = absl::ZeroDuration();
  // Of `bind_time`: copying the rolling states to scratch inputs
  // (`Options::copy_rolling_inputs`).
  absl::Duration input_copy_time = absl::ZeroDuration();
  // Of `bind_time`: refilling windowed per-layer embeddings.
  absl::Duration ple_refill_time = absl::ZeroDuration();
  // Of `pass_time`: from the end of the run to the end of the pass, in
  // which the base model's verifier samples the rows and accepts drafts.
  absl::Duration sample_time = absl::ZeroDuration();
  // Passes that `Verify()` completed from what `Prepare()` prepared. Their
  // `prep_time`, `fill_time` and `bind_time` were spent in `Prepare()`, and
  // their `pass_time` leaves out `late_time`.
  int64_t prepared = 0;
  // Filling in, at `Verify()`, the rows of the draft tokens that `Prepare()`
  // did not know.
  absl::Duration late_time = absl::ZeroDuration();
};

// Wraps one `LlmLiteRtVerifier` for a verify signature that emits per-row
// rolling verify states (`kv_cache_vstep<t>_<suffix>`) and/or maintains
// micro-block position rings without step outputs.
//
// Every state of the signature (an input that the base model's state holds
// and that is also an output) is one of, in this order:
//   - rolling: it has the per-row outputs `kv_cache_vstep<t>_<suffix>` for
//     every t in [0, W - 2], where the state is `kv_cache_<suffix>`. An
//     incomplete set is an error.
//   - a position ring: `ring` is a token of its name, and it is of rank 3 with
//     a first dimension of 1.
//   - indexed by position: the executor metadata declares it a global key or
//     value cache, or its name starts with one of `kv_cache_k_`,
//     `kv_cache_v_`, `k_cache_`, `v_cache_`, `kv_cache_idx_k_`,
//     `kv_cache_idx_blk_`, `kv_cache_idx_block_k_`. The entries that rejected
//     rows wrote are never read.
//   - a checkpoint state: any other state. Nothing says that it is safe to
//     leave the rows of rejected drafts in it, and it has no per-row outputs to
//     take them out with.
//
// Without a checkpoint state, the verifier rolls back by rows
// (`RollbackMode::kRows`): rolling state rollbacks go through
// `TensorBufferCopier` (one batched copy per non-full pass). Position rings
// lacking step outputs are protected without extra copies by
// `max_draft_tokens(position)`, which ensures a draft row never completes a
// micro-block.
//
// With a checkpoint state, it rolls back by checkpoint and replay
// (`RollbackMode::kReplay`), which is exact for every state and costs more:
// before every pass, one batched copy saves every state that is not indexed
// by position (the rolling states and the position rings too). A pass that
// keeps every row is committed as it is. Any other pass is not committed: one
// batched copy restores the saved states, and the `decode` signature runs
// the kept rows again, one row at a time (`replay_rows()`), without sampling.
// So a partially accepted round costs as many extra decode passes as it keeps
// rows; per-row outputs in the model remove that cost. The micro-block guard
// is off in this mode (`max_draft_tokens()` is `width() - 1`), and nothing is
// prepared ahead (`CanPrepare()` is false). `Create()` fails with
// FailedPrecondition, naming the tensor, if a checkpoint state exists and
// `Options::allow_checkpoint_replay` is off, the `decode` signature is not
// among the selected ones, or the saved states exceed 1 GiB.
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
    // Times the parts of every pass (`TimingStats`) and logs them in one line
    // when the verifier is destroyed. Unset: as LITERT_NVIDIA_MTP_STATS=1 asks
    // for, which is read once per process. Without it, the verifier reads no
    // clock beyond the one around a rollback and logs no such line.
    std::optional<bool> timing_stats;
    // Lets `Prepare()` prepare a pass ahead of its `Verify()` call. Unset: as
    // LITERT_NVIDIA_MTP_VERIFY_PREPARE=1 asks for, which is read once per
    // process. Without it, `Prepare()` does nothing.
    std::optional<bool> prepare;
    // Lets a verifier with a checkpoint state (see the class comment) roll
    // back by checkpoint and replay. Off: `Create()` fails for such a model.
    // Unset: on, unless LITERT_NVIDIA_MTP_CHECKPOINT_REPLAY=0 turns it off,
    // which is read once per process.
    std::optional<bool> allow_checkpoint_replay;
  };

  // How the verifier takes the rows of rejected drafts out of the states; see
  // the class comment.
  enum class RollbackMode {
    kRows,
    kReplay,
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

  // Where the successful `Verify()` calls spent their time, with
  // `Options::timing_stats`.
  using TimingStats = RollingStateVerifierTimingStats;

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
  RollbackMode rollback_mode() const {
    return replay_ != nullptr ? RollbackMode::kReplay : RollbackMode::kRows;
  }
  // The number of checkpoint states of the signature; 0 with
  // `RollbackMode::kRows`. `state_plan_summary()` does not count them.
  int checkpoint_states() const { return checkpoint_states_; }
  // The rows that the passes so far ran again on the `decode` signature, and
  // the time that took, which `rollback_time()` and the timing statistics
  // leave out. Zero with `RollbackMode::kRows`.
  int64_t replay_rows() const { return replay_rows_; }
  absl::Duration replay_time() const { return replay_time_; }
  // The step-state outputs that the passes bound so far: all of them in every
  // pass.
  int64_t step_output_binds() const;

  // The statistics so far; nullopt without `Options::timing_stats`.
  std::optional<TimingStats> timing_stats() const;

  // The line that a verifier with `Options::timing_stats` logs when it is
  // destroyed:
  //   RollingStateVerifier timing: passes=<n> rollbacks=<n> full=<n>
  //   kept=[<n>,...] prep_ms=<x> pass_ms=<x> bind_ms=<x> run_ms=<x>
  //   rollback_ms=<x> commit_ms=<x> fill_ms=<x> vstep_bind_ms=<x>
  //   input_copy_ms=<x> ple_refill_ms=<x> sample_ms=<x> prepared=<n>
  //   late_ms=<x> rollback_bytes=<n>
  static std::string FormatTimingStats(const TimingStats& stats);

  // Returns the maximum number of draft tokens a round starting at `position`
  // may verify (`0 .. width() - 1`). Equals `width() - 1` when no unstepped
  // position ring exists, the micro-block guard is disabled, or the verifier
  // rolls back by checkpoint and replay; otherwise caps real rows so no draft
  // row completes a micro-block (0 at `position % R == R - 2`).
  int max_draft_tokens(int position) const;

  absl::Status UpdateSamplerConfig(const proto::SamplerParameters& params);
  const proto::SamplerParameters& sampler_params() const {
    return verifier_->sampler_params();
  }

  // Verifies `drafts` (holding `0 .. max_draft_tokens(position)` tokens) after
  // `pending_token` at `position`, samples with the configured session
  // sampler, and leaves the states with the rows of the pending token and of
  // the accepted drafts only: by rolling the rolling states back to the
  // accepted prefix or, with `RollbackMode::kReplay`, by restoring the saved
  // states and running those rows again.
  absl::StatusOr<Result> Verify(
      int position, int pending_token, absl::Span<const int> drafts,
      StateInterface& state,
      DraftConstraintStates* absl_nullable constraint_states,
      RandomState* absl_nullable random_state, float lenience,
      absl::Span<const int> preceding_tokens);

  // Whether `Prepare()` does anything: with `Options::prepare`, for a verify
  // signature that takes embeddings (one that takes token ids is never
  // prepared), without checkpoint and replay (the checkpoint would be taken at
  // `Prepare()`), and without `Options::copy_rolling_inputs`: the scratch
  // copies of the rolling states would be taken at `Prepare()`, before the
  // state has the contents that the `Verify()` call finds.
  bool CanPrepare() const;

  // Prepares the pass that the next `Verify()` call runs, without running the
  // model: everything that does not depend on the draft tokens after
  // `known_drafts`, so that this work can overlap with whatever still computes
  // those. `num_drafts` is the number of draft tokens that the `Verify()` call
  // will carry:
  //   known_drafts.size() <= num_drafts <= max_draft_tokens(position).
  //
  // A `Verify()` call with this position, pending token, state and preceding
  // tokens, with `num_drafts` drafts that start with `known_drafts`, without
  // constraint states and with lenience 0, completes the prepared pass, with
  // the result and the state of a call that nothing was prepared for. Any
  // other `Verify()` call drops what was prepared and runs as if `Prepare()`
  // had not been called, as does one that finds other state buffers than
  // `Prepare()` did. A second `Prepare()` replaces the first.
  //
  // Returns OK and does nothing without `CanPrepare()`.
  absl::Status Prepare(int position, int pending_token,
                       absl::Span<const int> known_drafts, int num_drafts,
                       StateInterface& state,
                       absl::Span<const int> preceding_tokens);

  // Returns a non-state output buffer of the last verify pass (e.g.
  // `mtp_hidden`). Rows `[0, 1 + num_accepted)` remain valid until the next
  // pass.
  absl::StatusOr<TensorBuffer*> GetOutputBuffer(absl::string_view name);

 private:
  struct PassContext;
  struct PreparedPass;
  struct ReplayContext;

  // With `RollbackMode::kReplay`: runs `rows`, the kept tokens of a pass that
  // started at `position`, on the `decode` signature again, one committed run
  // each, and waits for the last one.
  absl::Status ReplayRows(int position, absl::Span<const int> rows,
                          LitertState& state,
                          absl::Span<const int> preceding_tokens);

  // Completes `prepared` for `drafts`, which it was prepared for: fills in the
  // rows of the drafts that `Prepare()` did not know, runs the pass, samples
  // its rows with `rng` and accepts drafts, as the base model's verifier does
  // for a pass without constraint and lenience.
  absl::StatusOr<VerifyPassResult> CompletePreparedPass(
      PreparedPass& prepared, absl::Span<const int> drafts,
      std::default_random_engine* absl_nullable rng);

  RollingStateVerifier(CompiledModel& base_model, TensorBufferCopier& copier,
                       bool enable_ring_guard, bool timing_stats, bool prepare,
                       StatePlanSummary state_plan_summary,
                       std::vector<int> ring_sizes,
                       std::unique_ptr<PassContext> pass_context,
                       std::unique_ptr<ReplayContext> replay,
                       int checkpoint_states,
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
  // With `RollbackMode::kReplay`: the saved states and the verifier of the
  // `decode` signature that replays rows. Declared after `owned_state_keys_`
  // for the same reason as `verifier_`.
  std::unique_ptr<ReplayContext> replay_;
  int checkpoint_states_ = 0;
  int64_t replay_rows_ = 0;
  absl::Duration replay_time_ = absl::ZeroDuration();
  std::unique_ptr<LlmLiteRtVerifier> verifier_;
  // `Options::prepare`.
  bool prepare_ = false;
  // What `Prepare()` prepared for the next `Verify()` call, if anything.
  std::unique_ptr<PreparedPass> prepared_;
  int64_t rollbacks_ = 0;
  absl::Duration rollback_time_ = absl::ZeroDuration();
  // Engaged with `Options::timing_stats`. Its `rollbacks` and `rollback_time`
  // are kept above and filled in by `timing_stats()`.
  std::optional<TimingStats> timing_;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_ROLLING_STATE_VERIFIER_H_
