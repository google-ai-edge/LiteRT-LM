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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LLM_LITERT_STATEFUL_MTP_DRAFTER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LLM_LITERT_STATEFUL_MTP_DRAFTER_H_

#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/speculative_drafter.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"

namespace litert::lm {

// Configuration for `LlmLiteRtStatefulMtpDrafter`.
struct StatefulMtpDrafterConfig {
  // Maximum number of draft tokens per round. 0 means `verify width - 1`.
  int max_draft_tokens = 0;

  // Signature names inside the compiled stateful MTP drafter model.
  std::string step_signature_key = "mtp_step";
  std::string prime_signature_key = "mtp_prime";

  // Output tensor name on the target model's `decode` / `verify` / `prefill`
  // signatures carrying the target hidden states consumed by the MTP module.
  // If the default `"mtp_hidden"` is absent on the verify signature, creation
  // falls back to `"activations"` when available.
  std::string target_hidden_output_name = "mtp_hidden";

  // Maximum number of trailing prefill rows to prime into the drafter's ring
  // KV cache when `Prime()` follows a contiguous prefill pass.
  int prompt_tail_rows = 64;
};

// Detailed statistics of the last successful
// `LlmLiteRtStatefulMtpDrafter::Draft()` round.
struct StatefulMtpRoundStats {
  int drafted_tokens = 0;
  int accepted_tokens = 0;
  int emitted_tokens = 0;
  int lenient_accepted_tokens = 0;
  int primed_rows = 0;
  absl::Duration prime_time;
  absl::Duration drafting_time;
  absl::Duration verify_time;
};

// Fills the additive attention mask `[num_rows, ring]` (row-major) of one
// stateful MTP drafter call. `slot_pos[s]` is the target position held by ring
// slot `s` after the call's writes (-1 for empty). Row `r` (query position
// `query_pos[r]`) attends the slots holding positions in
// `(query_pos[r] - ring, query_pos[r]]`. Rows `>= num_valid_rows` are padding
// and attend slot `fallback_slot` only, so that no row is fully masked.
// Returns `InvalidArgumentError` if `mask` has fewer than
// `query_pos.size() * slot_pos.size()` elements (or if that product overflows).
absl::Status FillMtpRingMask(absl::Span<const int> slot_pos,
                             absl::Span<const int> query_pos,
                             int num_valid_rows, int fallback_slot,
                             float masked_value, absl::Span<float> mask);

// Speculative drafter for a stateful multi-token prediction (MTP) module with
// its own ring-buffer KV cache (`mtp_step` and `mtp_prime` signatures) running
// on top of the target model's hidden-state outputs.
//
// Each MTP row combines the target hidden state `h_p` of position `p` with the
// embedding of the token at `p + 1`, writes its own ring KV entry at `p`, and
// predicts the token at `p + 2`. A round:
//   1. primes the MTP KV ring with every target row that became exact since
//      the last round (rows of the last verify pass up to the accepted prefix,
//      or cached prefill tail + priming decode row),
//   2. runs `K - 1` recursive `mtp_step` calls fed with the MTP's own output
//      hidden states to propose `K` draft tokens,
//   3. verifies them with the target `verify` (or narrower `verify_<W>`)
//      signature, rolling per-row recurrent/conv states back to the accepted
//      prefix when `LlmLiteRtVerifier::has_step_states()` is true, and
//   4. queues the accepted rows for the next round.
class LlmLiteRtStatefulMtpDrafter : public SpeculativeDrafter {
 public:
  ~LlmLiteRtStatefulMtpDrafter() override;

  // Returns true if `model` contains the configured `mtp_step` and `mtp_prime`
  // signatures.
  static bool IsStatefulMtpModel(const Model& model,
                                 const StatefulMtpDrafterConfig& config = {});

  // Creates the drafter from `ModelResources` (`TF_LITE_MTP_DRAFTER` section).
  static absl::StatusOr<std::unique_ptr<LlmLiteRtStatefulMtpDrafter>> Create(
      Environment& env, ModelResources& resources,
      const StatefulMtpDrafterConfig& config,
      const LlmExecutorSettings& executor_settings, CompiledModel& base_model,
      EmbeddingLookupManager& embedding_manager,
      EmbeddingLookupManager* absl_nullable ple_manager,
      const proto::ExecutorMetadata* executor_metadata = nullptr,
      LlmLiteRtVerifier::PassRunner verify_pass_runner = nullptr);

  // Creates the drafter from a compiled stateful MTP model.
  static absl::StatusOr<std::unique_ptr<LlmLiteRtStatefulMtpDrafter>> Create(
      Environment& env, CompiledModel mtp_model,
      const StatefulMtpDrafterConfig& config,
      const LlmExecutorSettings& executor_settings, CompiledModel& base_model,
      EmbeddingLookupManager& embedding_manager,
      EmbeddingLookupManager* absl_nullable ple_manager,
      const proto::ExecutorMetadata* executor_metadata = nullptr,
      LlmLiteRtVerifier::PassRunner verify_pass_runner = nullptr);

  // Queues `num_rows` exact target rows `[start_pos, start_pos + num_rows)`
  // read from `hidden` (a `[1, S, hidden_dim]` float buffer) starting at row
  // `row_offset`. `next_tokens[i]` is the token at `start_pos + i + 1`; the
  // last one may be -1 if unknown yet (it is set by the next `Draft()`).
  absl::Status AppendTargetRows(const TensorBuffer& hidden, int row_offset,
                                int start_pos, int num_rows,
                                absl::Span<const int> next_tokens);

  // `SpeculativeDrafter` interface implementation.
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

  // Forgets the MTP KV ring, queued rows, and cached prefill outputs.
  void Reset() override;

  absl::Status UpdateVerifierSamplerConfig(
      const proto::SamplerParameters& sampler_params) override;

  absl::Status SetLenience(float lenience) override;
  float lenience() const override { return lenience_; }

  int num_draft_steps() const override { return num_draft_tokens_; }
  int max_round_tokens() const override { return verifier_->width(); }
  int num_draft_tokens() const { return num_draft_tokens_; }
  int ring_size() const { return ring_size_; }
  int prime_width() const { return prime_width_; }
  int hidden_dim() const { return hidden_dim_; }
  int num_queued_rows() const { return static_cast<int>(queue_.size()); }

  const SpeculativeRoundStats& last_round_stats() const override {
    return last_speculative_stats_;
  }
  const StatefulMtpRoundStats& last_stateful_round_stats() const {
    return last_round_stats_;
  }

  void SetRunOptionsFactory(
      const RunOptionsFactory* absl_nullable run_options_factory) override {
    run_options_factory_ = run_options_factory;
  }

 private:
  // A target row waiting to be written into the MTP KV ring.
  struct TargetRow {
    int pos = 0;
    int next_token = -1;
    std::vector<float> hidden;
  };

  // Cached hidden-state output from the most recent base-model prefill pass.
  struct CachedPrefill {
    std::optional<TensorBuffer> hidden;
    int start_step = -1;
    std::vector<int> row_tokens;
    int next_token = -1;
  };

  // Input / output buffers of one MTP signature (KV excluded).
  struct SignatureBuffers {
    int rows = 0;
    absl::flat_hash_map<std::string, TensorBuffer> inputs;
    absl::flat_hash_map<std::string, TensorBuffer> outputs;
  };

  LlmLiteRtStatefulMtpDrafter(
      CompiledModel mtp_model, StatefulMtpDrafterConfig config,
      CompiledModel& base_model, EmbeddingLookupManager& embedding_manager,
      std::unique_ptr<LlmLiteRtVerifier> verifier, int num_draft_tokens,
      int embed_dim, int hidden_dim, int ring_size, SignatureBuffers step,
      SignatureBuffers prime, std::vector<std::string> kv_names,
      std::vector<TensorBuffer> kv_bank_a, std::vector<TensorBuffer> kv_bank_b);

  void ResetRingAndQueue();
  void ClearCachedPrefill();

  // Runs one MTP call over `positions.size()` rows with token embeddings of
  // `tokens` and target/projected hidden rows `hidden_rows`. Returns the draft
  // token of the last valid row and copies its projected hidden state into
  // `last_streams`.
  absl::StatusOr<int> RunMtp(bool use_prime, absl::Span<const int> positions,
                             absl::Span<const int> tokens,
                             absl::Span<const float* const> hidden_rows,
                             std::vector<float>& last_streams);

  CompiledModel mtp_model_;
  StatefulMtpDrafterConfig config_;
  const RunOptionsFactory* run_options_factory_ = nullptr;
  CompiledModel& base_model_;
  EmbeddingLookupManager& embedding_manager_;
  std::unique_ptr<LlmLiteRtVerifier> verifier_;

  const int num_draft_tokens_;
  const int embed_dim_;
  const int hidden_dim_;
  const int ring_size_;
  const int prime_width_;

  SignatureBuffers step_;
  SignatureBuffers prime_;

  // Ping-pong MTP KV banks: the current bank is the input of the next call.
  std::vector<std::string> kv_names_;
  std::vector<TensorBuffer> kv_bank_a_;
  std::vector<TensorBuffer> kv_bank_b_;
  bool kv_current_is_a_ = true;

  // Target position held by each ring slot (-1 = empty).
  std::vector<int> slot_pos_;
  std::deque<TargetRow> queue_;
  CachedPrefill cached_prefill_;

  std::vector<float> mask_scratch_;
  std::vector<float> embed_scratch_;

  float lenience_ = 0.0f;
  int64_t total_drafted_tokens_ = 0;
  int64_t total_accepted_tokens_ = 0;
  SpeculativeRoundStats last_speculative_stats_;
  StatefulMtpRoundStats last_round_stats_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LLM_LITERT_STATEFUL_MTP_DRAFTER_H_
