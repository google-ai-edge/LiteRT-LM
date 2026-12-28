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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_STATEFUL_MTP_DRAFTER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_STATEFUL_MTP_DRAFTER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/inlined_vector.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/nvidia/positional_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/state_digest.h"
#include "runtime/executor/nvidia/stateful_mtp/rolling_state_verifier.h"
#include "runtime/executor/nvidia/stateful_mtp/verify_prepare_bridge.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/sampler_params.pb.h"

namespace litert::lm::nvidia {

// Default maximum prefill prompt-tail rows primed into the drafter KV ring.
inline constexpr int kDefaultStatefulMtpPromptRows = 64;

// What a `StatefulMtpDrafter` reports of its rounds. None of these options
// changes the tokens that are emitted.
struct StatefulMtpPolicyOptions {
  // Logs the lifetime statistics of the rounds when the drafter is destroyed
  // (`LITERT_NVIDIA_MTP_POLICY_STATS=1`). Changes nothing else.
  bool log_stats = false;
  // Computes a lifetime FNV-1a 64 digest over the kept `mtp_hidden` rows and
  // logs the statistics with `hidden_digest` and `digest_rows`
  // (`LITERT_NVIDIA_MTP_STATE_DIGEST=1`). Observation only.
  bool state_digest = false;
  // Test-only (never set by `StatefulMtpPolicyOptionsFromEnv()`): the
  // deferred-run and prepare interface in place of the copier's and the
  // verifier's. With it the verify passes are prepared through it, whatever
  // the copier and the verifier say. Not owned; must outlive the drafter.
  VerifyPrepareHooks* verify_prepare_hooks_for_testing = nullptr;
  // Test-only: if set, a round appends `StartMtp`, `ReadDraftId` and `Verify`
  // to it as it makes these calls. Not owned; must outlive the drafter.
  std::vector<std::string>* round_events_for_testing = nullptr;
};

// Reads the options from the environment: off where a variable is unset,
// empty or `0`. Fails with InvalidArgument, naming the variable, for a value
// that is not valid. Reads `LITERT_NVIDIA_MTP_POLICY_STATS` and
// `LITERT_NVIDIA_MTP_STATE_DIGEST`.
absl::StatusOr<StatefulMtpPolicyOptions> StatefulMtpPolicyOptionsFromEnv();

// Options for `StatefulMtpDrafter::Create()`.
struct StatefulMtpDrafterOptions {
  // Requested drafts per round (nullopt selects narrowest verify width - 1).
  std::optional<int> requested_draft_tokens;
  // Maximum prompt-tail rows primed from `OnPrefill()` (0 disables).
  int prompt_rows = kDefaultStatefulMtpPromptRows;
  // Drafter KV binding policy (nullopt defaults to true on NPU, false else).
  std::optional<bool> kv_in_place;
  // Additional options forwarded to `RollingStateVerifier`.
  RollingStateVerifier::Options verifier_options;
  // What the drafter reports of its rounds.
  StatefulMtpPolicyOptions policy_options;
};

// Returns true iff `drafter_model` exposes the stateful MTP drafter contract:
// signature `mtp_step` with inputs `hidden`, `cache_slot`, `input_pos`, `mask`,
// `embeddings`, and >= 1 `mtp_kv*` state, and outputs `draft_ids`, `projected`.
// `mtp_prime` is optional.
bool IsStatefulMtpDrafterModel(const Model& drafter_model);

// If `base_settings.GetSelectedSignatures()` is non-empty, removes every
// `verify*` signature except the one chosen for `requested_draft_tokens` (or
// the narrowest verify signature if unset).
absl::Status PrepareStatefulMtpBaseSettings(
    ModelResources& resources, LlmExecutorSettings& base_settings,
    std::optional<int> requested_draft_tokens = std::nullopt);

// Returns the `SpeculativeDrafterKind` for stateful MTP drafters. Reads
// optional environment knobs `LITERT_NVIDIA_MTP_DRAFT_TOKENS`,
// `LITERT_NVIDIA_MTP_PROMPT_ROWS`, `LITERT_NVIDIA_MTP_KV_IN_PLACE`,
// `LITERT_NVIDIA_MTP_RING_GUARD`, and those of
// `StatefulMtpPolicyOptionsFromEnv()`, once per drafter that it creates.
SpeculativeDrafterKind StatefulMtpDrafterKind();

// Per-KV-tensor supported buffer types for drafter creation checks.
struct DrafterKvBufferCheck {
  absl::string_view tensor_name;
  // Buffer type of the `mtp_kv_*` buffer created from `mtp_step`'s input.
  TensorBufferType kv_type = TensorBufferType::kHostMemory;
  absl::Span<const TensorBufferType> step_input_supported_types;
  absl::Span<const TensorBufferType> step_output_supported_types;
  // Ignored when `has_prime` is false.
  absl::Span<const TensorBufferType> prime_input_supported_types;
  absl::Span<const TensorBufferType> prime_output_supported_types;
};

// Verifies that every non-host `mtp_kv_*` buffer can share its device buffer
// type across `mtp_step`'s inputs/outputs and, when `has_prime` is true,
// `mtp_prime`'s inputs/outputs.
absl::Status CheckDrafterKvBufferCompatibility(
    absl::Span<const DrafterKvBufferCheck> checks, bool has_prime);

// Stateful multi-token prediction drafter maintaining its own ring KV cache
// (`mtp_kv_*`) and verifying proposals through `RollingStateVerifier`.
//
// All hidden-state and rolling-state transfers go through `TensorBufferCopier`;
// the host locks only drafter scalar/embedding inputs and `draft_ids`.
class StatefulMtpDrafter : public SpeculativeDrafter, public PositionalDrafter {
 public:
  static absl::StatusOr<std::unique_ptr<StatefulMtpDrafter>> Create(
      const SpeculativeDrafterHost& host,
      const StatefulMtpDrafterOptions& options = {});

  ~StatefulMtpDrafter() override;

  absl::Status OnPrefill(
      const absl::flat_hash_map<absl::string_view, TensorBuffer>&
          prefill_output_buffers,
      int start_step, absl::Span<const int> row_tokens,
      int next_token) override;

  absl::Status Prime(int position, int token_id,
                     const absl::flat_hash_map<absl::string_view, TensorBuffer>&
                         decode_output_buffers) override;

  absl::StatusOr<std::vector<std::vector<int>>> Draft(
      int position, int token_id, StateInterface& state,
      RandomState* absl_nullable random_state,
      ConstrainedDecoder* absl_nullable constrained_decoder,
      absl::Span<const int> preceding_tokens) override;

  void Reset() override;

  absl::Status UpdateVerifierSamplerConfig(
      const proto::SamplerParameters& sampler_params) override;

  absl::Status SetLenience(float lenience) override;
  float lenience() const override { return lenience_; }

  int num_draft_steps() const override { return num_draft_steps_; }
  int max_round_tokens() const override { return verifier_->width(); }
  int MaxDraftTokensAt(int position) const override {
    return verifier_->max_draft_tokens(position);
  }

  const SpeculativeRoundStats& last_round_stats() const override {
    return last_round_stats_;
  }

  void SetRunOptionsFactory(
      const RunOptionsFactory* absl_nullable run_options_factory) override {
    run_options_factory_ = run_options_factory;
  }

  // Lifetime counters and component timings logged on destruction.
  struct TimingStats {
    int64_t prime_runs = 0;
    int64_t step_runs = 0;
    int64_t prompt_rows_primed = 0;
    int64_t rollbacks = 0;
    absl::Duration rollback_time = absl::ZeroDuration();
    absl::Duration hidden_copy_time = absl::ZeroDuration();
    absl::Duration host_fill_time = absl::ZeroDuration();
  };

  int ring_size() const { return ring_size_; }
  int prime_rows() const { return prime_.has_value() ? prime_->rows : 0; }
  bool kv_in_place() const { return kv_in_place_; }
  absl::Span<const int> slot_positions() const { return slot_pos_; }
  TimingStats timing_stats() const;

  // The lifetime statistics of the rounds.
  struct PolicyStats {
    // The rounds, and `rounds_by_drafts[k]` of them with `k` drafts, for `k`
    // in `[0, num_draft_steps()]`.
    int64_t rounds = 0;
    std::vector<int64_t> rounds_by_drafts;
    // The verify passes and their time.
    int64_t verify_passes = 0;
    absl::Duration verify_time = absl::ZeroDuration();
    // The drafter runs of the rounds and the time of drafting. A run of
    // `Prime()` belongs to the plain step that it follows, and is not here.
    int64_t drafter_runs = 0;
    absl::Duration drafting_time = absl::ZeroDuration();
    // The time of the rounds, and the tokens that they emitted.
    absl::Duration round_time = absl::ZeroDuration();
    int64_t emitted = 0;
  };
  const PolicyStats& policy_stats() const { return policy_stats_; }
  // The text that is logged for them on destruction with
  // `StatefulMtpPolicyOptions::log_stats` or `state_digest`.
  std::string PolicyStatsSummary() const;
  const StatefulMtpPolicyOptions& policy_options() const {
    return policy_options_;
  }
  // With `StatefulMtpPolicyOptions::state_digest`: the digest of the kept
  // `mtp_hidden` rows, and their number.
  uint64_t hidden_digest() const { return hidden_digest_.value(); }
  int64_t digest_rows() const { return digest_rows_; }

  // The prepared verify pass: the host work of a round's verify pass, done
  // while the round's last drafter run is in flight. There is no option of
  // the drafter for it. It is asked for where the verifier can prepare a pass
  // (`LITERT_NVIDIA_MTP_VERIFY_PREPARE=1`), and it is taken where the copier
  // also defers runs (`LITERT_NVIDIA_MTP_DEFERRED_RUNS=1`): the same passes
  // with the same inputs, in another order of host calls.
  //
  // Whether it was asked for: the statistics then have its fields.
  bool verify_prepare_requested() const { return verify_prepare_requested_; }
  // Whether verify passes are prepared where they can be.
  bool verify_prepare_available() const {
    return verify_prepare_hooks_ != nullptr;
  }
  // The rounds whose verify pass was prepared, the prepared verify passes,
  // and the time of the calls that prepared them.
  int64_t prepared_rounds() const { return prepared_rounds_; }
  int64_t prepared_passes() const { return prepared_passes_; }
  absl::Duration prepare_time() const { return prepare_time_; }

 private:
  struct SignatureBuffers {
    int rows = 0;
    absl::flat_hash_map<std::string, TensorBuffer> inputs;
    absl::flat_hash_map<std::string, TensorBuffer> outputs;
  };

  struct PrefillRecord {
    TensorBuffer mtp_hidden;
    int start_step = -1;
    std::vector<int> row_tokens;
    int next_token = -1;
  };

  struct PendingVerifyPrime {
    int start_pos = -1;
    int num_rows = 0;
    std::vector<int> accepted_drafts;
    int next_token = -1;
  };

  // A drafter run that was started, until its draft id has been read. It owns
  // what the run was started with.
  struct MtpRun {
    // The signature of the run. Not owned.
    SignatureBuffers* sig = nullptr;
    // The number of rows of the run that hold tokens.
    int num_rows = 0;
    absl::InlinedVector<TensorBufferRegionCopy, 2> hidden_copies;
    absl::flat_hash_map<absl::string_view, TensorBuffer> inputs;
    absl::flat_hash_map<absl::string_view, TensorBuffer> outputs;
    std::optional<::litert::Options> run_options;
  };

  // A verify pass to prepare while a drafter run is in flight.
  struct PreparedPass {
    VerifyPrepareArgs args;
  };

  StatefulMtpDrafter(CompiledModel mtp_model,
                     EmbeddingLookupManager& embedding_lookup,
                     TensorBufferCopier& copier,
                     std::unique_ptr<RollingStateVerifier> verifier,
                     int num_draft_steps, int hidden_dim, int ring_size,
                     int prompt_rows, bool kv_in_place, SignatureBuffers step,
                     std::optional<SignatureBuffers> prime,
                     std::vector<std::string> kv_names,
                     std::vector<TensorBuffer> kv_bank_a,
                     std::vector<TensorBuffer> kv_bank_b,
                     const StatefulMtpPolicyOptions& policy_options,
                     bool verify_prepare_requested,
                     std::unique_ptr<VerifyPrepareHooks> owned_hooks,
                     VerifyPrepareHooks* absl_nullable verify_prepare_hooks);

  // With `StatefulMtpPolicyOptions::state_digest`, adds `position`,
  // `num_rows` and the bytes of rows `[0, num_rows)` of `hidden_buf` to the
  // digest.
  absl::Status RecordHiddenDigest(int position, int num_rows,
                                  const TensorBuffer& hidden_buf);

  void RecordRoundEvent(absl::string_view event);

  // Starts a drafter run into `run`: the copies of the hidden rows, the host
  // inputs and the run itself, with the bookkeeping of the ring and of the KV
  // banks. `run` must stay alive until `FinishMtp()` has read the run's draft
  // id; on an error no run was started.
  absl::Status StartMtp(bool use_prime, absl::Span<const int> positions,
                        absl::Span<const int> tokens,
                        absl::Span<const TensorBufferRegionCopy> hidden_copies,
                        MtpRun& run);

  // Reads the draft id of the last row of a run that `StartMtp()` started.
  absl::StatusOr<int> FinishMtp(MtpRun& run);

  // Runs the drafter and returns its draft id. With `prepared`, the run is
  // deferred and the verify pass `*prepared` is prepared while it is in
  // flight: the scope of the deferred run holds the start of the run and the
  // preparation, and the draft id is read after it. The scope is closed and
  // the draft id is read on every path on which the run was started.
  absl::StatusOr<int> RunMtpWithHiddenCopies(
      bool use_prime, absl::Span<const int> positions,
      absl::Span<const int> tokens,
      absl::Span<const TensorBufferRegionCopy> hidden_copies,
      const PreparedPass* absl_nullable prepared = nullptr);

  absl::StatusOr<int> RunMtp(
      bool use_prime, absl::Span<const int> positions,
      absl::Span<const int> tokens, TensorBuffer& hidden_src,
      int src_row_offset, const PreparedPass* absl_nullable prepared = nullptr);

  // `prepared` applies to the last chunk.
  absl::StatusOr<int> RunMtpChunks(
      absl::Span<const int> positions, absl::Span<const int> tokens,
      TensorBuffer& hidden_src, int src_row_offset,
      TensorBuffer*& last_proj_buf, int& last_proj_row,
      const PreparedPass* absl_nullable prepared = nullptr);

  CompiledModel mtp_model_;
  EmbeddingLookupManager& embedding_lookup_;
  TensorBufferCopier& copier_;
  std::unique_ptr<RollingStateVerifier> verifier_;
  const int num_draft_steps_;
  const int hidden_dim_;
  const size_t hidden_row_bytes_;
  const int ring_size_;
  const int prompt_rows_;
  const bool kv_in_place_;

  SignatureBuffers step_;
  std::optional<SignatureBuffers> prime_;
  std::vector<std::string> kv_names_;
  std::vector<TensorBuffer> kv_bank_a_;
  std::vector<TensorBuffer> kv_bank_b_;
  bool kv_current_is_a_ = true;

  std::vector<int> slot_pos_;
  std::vector<float> mask_scratch_;

  std::optional<PrefillRecord> prefill_record_;
  std::optional<PendingVerifyPrime> pending_verify_prime_;
  std::optional<int> primed_first_draft_;
  int primed_for_position_ = -1;
  int primed_token_id_ = -1;
  bool primed_from_prime_ = false;
  int primed_proj_row_ = 0;

  float lenience_ = 0.0f;
  const RunOptionsFactory* absl_nullable run_options_factory_ = nullptr;
  SpeculativeRoundStats last_round_stats_;
  int64_t prime_runs_ = 0;
  int64_t step_runs_ = 0;
  int64_t prompt_rows_primed_ = 0;
  absl::Duration hidden_copy_time_ = absl::ZeroDuration();
  absl::Duration host_fill_time_ = absl::ZeroDuration();

  const StatefulMtpPolicyOptions policy_options_;
  PolicyStats policy_stats_;
  // Lifetime FNV-1a 64 digest over kept `mtp_hidden` rows
  // (`LITERT_NVIDIA_MTP_STATE_DIGEST=1`).
  Fnv1a64 hidden_digest_;
  int64_t digest_rows_ = 0;

  // Whether the prepared verify pass was asked for, and the deferred-run and
  // prepare interface if verify passes are prepared: the bridge over the
  // copier and the verifier (owned), or a test's.
  const bool verify_prepare_requested_;
  std::unique_ptr<VerifyPrepareHooks> owned_verify_prepare_hooks_;
  VerifyPrepareHooks* absl_nullable verify_prepare_hooks_ = nullptr;
  int64_t prepared_rounds_ = 0;
  int64_t prepared_passes_ = 0;
  absl::Duration prepare_time_ = absl::ZeroDuration();
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_STATEFUL_MTP_DRAFTER_H_
