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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PARALLEL_MTP_PARALLEL_MTP_DRAFTER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PARALLEL_MTP_PARALLEL_MTP_DRAFTER_H_

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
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
#include "runtime/components/sampler.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/nvidia/parallel_mtp/parallel_mtp_masks.h"
#include "runtime/executor/nvidia/parallel_mtp/top_k_candidates.h"
#include "runtime/executor/nvidia/positional_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/sampler_params.pb.h"

// A speculative drafter whose model drafts all the tokens of a round in one
// pass, for the NVIDIA speculative backend.
//
// The drafter model has a signature `mtp_drafter` with a fixed number of
// slots, one per drafted token. It takes
//   - `embeddings [1, 1, D]`: the embedding of the pending token,
//   - `activations [1, 1, D']`: the base model's activations of the token
//     before it,
//   - `input_pos [slots]`, `mask` and (if the base model has a local KV cache)
//     `local_mask`: see parallel_mtp_masks.h,
//   - the base model's KV caches (`kv_cache_*`), which it reads and does not
//     write,
// and returns the logits of the drafted tokens, in one of two forms:
//   - `logits [1, slots, V]`: slot i drafts the token with its largest logit.
//   - `logits [1, 1, V]` for the first token and `base_logits [1, slots-1, V]`
//     for the others, which a second signature of the model refines one token
//     at a time: `markov_ar_head` takes the k largest base logits of a slot
//     and their token ids (`logits [1, K]`, `topk_indices [1, K]`) and the
//     token drafted before (`prev_token [1]`), and returns their
//     `refined_logits [1, K]`, whose largest gives the slot's token.
//
// The drafts are verified with one pass of the base model's `verify`
// signature, which also gives the token after the accepted ones and the
// activations for the next round. The drafter keeps no state of its own
// besides the position that its `activations` are for: nothing is rolled back
// after a rejection, because the masks of the next round hide what the verify
// pass wrote for the rejected tokens.
namespace litert::lm::nvidia {

// Options for `ParallelMtpDrafter::Create()`.
struct ParallelMtpDrafterOptions {
  // The number of tokens to draft per round. Unset: as many as a verify pass
  // verifies and the drafter has slots for. A number that the model cannot
  // draft fails the creation.
  std::optional<int> requested_draft_steps;

  // Whether the candidates of the refinement head are selected on the device
  // that holds the logits, where NVIDIA's dispatch library can do that.
  bool device_top_k = true;

  // Whether rounds whose verify pass would run over the end of the base
  // model's local KV cache ring are left to plain decode steps (see
  // `MaxParallelMtpDraftsAt()`).
  bool ring_wrap_guard = false;

  // The conventions of the drafter's masks. Unset: the default ones.
  std::optional<ParallelMtpMaskConvention> mask_convention;
};

// Reads the options from the environment:
//   LITERT_NVIDIA_PARALLEL_MTP_STEPS            integer >= 1
//   LITERT_NVIDIA_PARALLEL_MTP_DEVICE_TOPK      0 | 1
//   LITERT_NVIDIA_PARALLEL_MTP_RING_GUARD       0 | 1
//   LITERT_NVIDIA_PARALLEL_MTP_MASK_CONVENTION  see
//                                               ParseParallelMtpMaskConvention
// A variable that is unset or empty leaves its option at the default. Any
// other value is an InvalidArgument error. `get_env` returns the value of a
// variable, or null if it is unset; the process environment by default.
absl::StatusOr<ParallelMtpDrafterOptions> ParallelMtpDrafterOptionsFromEnv();
absl::StatusOr<ParallelMtpDrafterOptions> ParallelMtpDrafterOptionsFromEnv(
    absl::FunctionRef<const char* absl_nullable(const char*)> get_env);

// Returns whether `drafter_model` is a parallel MTP drafter, from the names,
// ranks and element types of its `mtp_drafter` signature: the inputs
// `embeddings` and `activations` (float32 [1, 1, *]), `input_pos` (int32
// [slots], at least 2 slots), `mask` (bool, rank 4), key and value caches
// (`kv_cache_k_*`, `kv_cache_v_*`) and the output `logits`. Drafters of the
// other kinds are told apart by what only they have: `projected_activations`
// (a sequential drafter), or `hidden`, `cache_slot` and caches of its own (a
// stateful one).
bool IsParallelMtpDrafterModel(const Model& drafter_model);

// If `base_settings` selects signatures, makes them include the base model's
// `verify` signature and no other verify signature: the drafter verifies with
// that one. Fails with FailedPrecondition for a base model without it.
absl::Status PrepareParallelMtpBaseSettings(ModelResources& resources,
                                            LlmExecutorSettings& base_settings);

// The kind of the parallel MTP drafters, with the options of the environment.
SpeculativeDrafterKind ParallelMtpDrafterKind();

// A KV cache input of the drafter's `mtp_drafter` signature: its name in the
// signature, which is the name of the base model's state, and the name of its
// tensor in the drafter's graph.
struct ParallelMtpCacheInput {
  std::string name;
  std::string tensor_name;
};

// Returns the KV cache inputs of the `mtp_drafter` signature of
// `drafter_model`, sorted by name. The signature is found by its key: it need
// not be the model's first one.
absl::StatusOr<std::vector<ParallelMtpCacheInput>> ParallelMtpCacheInputs(
    const Model& drafter_model);

// Tells NVIDIA's compiler, for a drafter that is compiled for `backend`
// `Backend::NPU`, which inputs of the drafter are KV caches that the base
// model keeps in place, and which of them it stores transposed: adds the
// options for them to `compilation_options`. Does nothing for other backends.
absl::Status AddParallelMtpSharedCacheOptions(Backend backend,
                                              const Model& drafter_model,
                                              CompiledModel& base_model,
                                              Options& compilation_options);

// The buffer types of a state tensor of the base model that a signature
// shares with it.
struct SharedStateBufferTypes {
  std::string tensor_name;

  // The buffer types that the base model's signatures which allocate the
  // state take for it, in the order of their preference: of `decode`, then of
  // the prefill signatures. The first type of the first list that is not host
  // memory is the type of the state's buffer.
  std::vector<std::vector<TensorBufferType>> reference_supported_types;

  // The buffer types that the sharing signature takes for the tensor as an
  // input and as an output. A signature that only reads the state has its
  // input types in both.
  std::vector<TensorBufferType> input_supported_types;
  std::vector<TensorBufferType> output_supported_types;
};

// Returns FailedPrecondition if the signature `signature_key` cannot share
// the device buffer of one of `states`: if it does not take the buffer's type
// for the tensor (NVIDIA's compiler then runs the tensor on the CPU). States
// in host memory are shared by every signature.
absl::Status CheckSharedStateBufferTypes(
    absl::string_view signature_key,
    absl::Span<const SharedStateBufferTypes> states);

// The drafter. Not thread-safe.
class ParallelMtpDrafter : public SpeculativeDrafter, public PositionalDrafter {
 public:
  // Lifetime counters and timings, which the destructor logs.
  struct TimingStats {
    int64_t rounds = 0;
    int64_t drafted_tokens = 0;
    int64_t accepted_tokens = 0;
    int64_t emitted_tokens = 0;
    // `accepted_by_position[k]` counts the rounds that accepted more than k
    // draft tokens, `drafted_by_position[k]` those that drafted more than k.
    std::vector<int64_t> accepted_by_position;
    std::vector<int64_t> drafted_by_position;
    // The number of accepted draft tokens of the first rounds.
    std::vector<int> accepted_per_round;
    int64_t drafter_runs = 0;
    int64_t head_runs = 0;
    int64_t device_topk_rounds = 0;
    int64_t host_topk_rounds = 0;
    int64_t constrained_rounds = 0;
    // The rounds that drafted fewer tokens than they were to.
    int64_t truncated_rounds = 0;
    int64_t primes = 0;
    absl::Duration host_fill_time;
    absl::Duration activation_copy_time;
    absl::Duration drafter_time;
    absl::Duration topk_time;
    absl::Duration head_time;
    absl::Duration verify_time;
  };

  // Creates the drafter of the model of `host.resources` for the base model
  // of `host`: compiles the drafter model, creates the verifier of the base
  // model's `verify` signature, and checks that the two models fit together.
  //
  // Returns InvalidArgument without a copier, FailedPrecondition for a model
  // that the drafter cannot run (the message names the tensor and what was
  // expected of it), and Unimplemented for a base model whose per-layer
  // embeddings take a window of tokens.
  static absl::StatusOr<std::unique_ptr<ParallelMtpDrafter>> Create(
      const SpeculativeDrafterHost& host,
      const ParallelMtpDrafterOptions& options = {});

  ~ParallelMtpDrafter() override;

  // Copies the activations of the decode step, which are those of the token
  // before the pending one at `position`.
  absl::Status Prime(int position, int token_id,
                     const absl::flat_hash_map<absl::string_view, TensorBuffer>&
                         decode_output_buffers) override;

  // Fails with FailedPrecondition, before anything changes, unless the
  // drafter is primed for `position`, and for a round that draws random
  // numbers without `random_state`.
  absl::StatusOr<std::vector<std::vector<int>>> Draft(
      int position, int token_id, StateInterface& state,
      RandomState* absl_nullable random_state,
      ConstrainedDecoder* absl_nullable constrained_decoder,
      absl::Span<const int> preceding_tokens) override;

  void Reset() override { primed_position_ = -1; }

  absl::Status UpdateVerifierSamplerConfig(
      const proto::SamplerParameters& sampler_params) override;

  absl::Status SetLenience(float lenience) override;
  float lenience() const override { return lenience_; }

  int num_draft_steps() const override { return num_draft_steps_; }
  int max_round_tokens() const override { return verifier_->width(); }
  int MaxDraftTokensAt(int position) const override;

  const SpeculativeRoundStats& last_round_stats() const override {
    return last_round_stats_;
  }

  void SetRunOptionsFactory(
      const RunOptionsFactory* absl_nullable run_options_factory) override {
    run_options_factory_ = run_options_factory;
  }

  const TimingStats& timing_stats() const { return stats_; }

  // The dimensions of the drafter's masks.
  const ParallelMtpGeometry& geometry() const { return geometry_; }
  const ParallelMtpMaskConvention& mask_convention() const {
    return convention_;
  }
  // The number of tokens of a verify pass.
  int verify_width() const { return verifier_->width(); }
  // The number of slots of the base model's local KV cache ring; 0 without.
  int base_local_ring() const { return base_local_ring_; }
  bool has_markov_head() const { return head_model_.has_value(); }
  // The number of candidates that the refinement head takes; 0 without one.
  int num_candidates() const { return top_k_ != nullptr ? top_k_->k() : 0; }
  bool selects_candidates_on_device() const {
    return top_k_ != nullptr && top_k_->uses_device();
  }
  bool ring_wrap_guard() const { return ring_wrap_guard_; }
  // The position that the drafter is primed for, or -1.
  int primed_position() const { return primed_position_; }

 private:
  struct Parts;

  explicit ParallelMtpDrafter(Parts parts);

  // Fills the positions, the masks and the embedding of a round.
  absl::Status FillInputs(int position, int token_id);

  // Runs the drafter model on the base model's KV caches.
  absl::Status RunDrafter(const LitertState::StateBuffers& state_buffers);

  // Drafts the tokens of the round into `drafts_`, from the outputs of the
  // drafter model. Drafts fewer tokens than `num_draft_steps_` where a token
  // cannot be drafted.
  absl::Status DraftTokens(DraftConstraintStates* absl_nullable constraints);
  absl::Status DraftUnconstrained();
  absl::Status DraftConstrained(DraftConstraintStates& constraints);

  // Returns the token that the refinement head picks among the candidates
  // `ids` with the base logits `values`, after the token `prev_token`; -1 if
  // it picks none.
  absl::StatusOr<int> RunHead(absl::Span<const int32_t> ids,
                              absl::Span<const float> values, int prev_token);

  // Whether `token` is a token of the vocabulary.
  bool IsToken(int token) const { return token >= 0 && token < vocab_size_; }

  // `LlmLiteRtVerifier` keeps the keys of the state buffers of its last pass,
  // which are views of names that the state object owns; a restored context
  // replaces that object. The names are kept here instead. Declared before
  // `verifier_`, which refers to them: destroyed after it.
  std::set<std::string, std::less<>> state_names_;
  LitertState::StateBuffers OwnStateBufferKeys(LitertState::StateBuffers raw);

  CompiledModel& base_model_;
  EmbeddingLookupManager& embedding_lookup_;
  TensorBufferCopier& copier_;

  std::unique_ptr<LlmLiteRtVerifier> verifier_;
  CompiledModel drafter_model_;
  std::optional<CompiledModel> head_model_;

  const ParallelMtpGeometry geometry_;
  const ParallelMtpMaskConvention convention_;
  const int base_local_ring_;
  const bool ring_wrap_guard_;
  const int num_draft_steps_;
  const int vocab_size_;
  const size_t activation_bytes_;

  // The inputs of `mtp_drafter` other than the KV caches.
  TensorBuffer embeddings_;
  TensorBuffer activations_;
  TensorBuffer input_pos_;
  TensorBuffer mask_;
  std::optional<TensorBuffer> local_mask_;
  // Its outputs.
  TensorBuffer logits_;
  std::optional<TensorBuffer> base_logits_;

  // The names of the KV cache inputs, and of outputs that the drafter does
  // not read: the keys of the maps below that are not constants.
  std::vector<std::string> kv_names_;
  std::list<std::string> other_output_names_;
  // The buffers of a run: duplicates of the above, the KV caches of the
  // round, and the buffers of the other outputs.
  absl::flat_hash_map<absl::string_view, TensorBuffer> active_inputs_;
  absl::flat_hash_map<absl::string_view, TensorBuffer> active_outputs_;

  // Picks the token with the largest logit of every row of `logits_`.
  std::unique_ptr<Sampler> sampler_;
  TensorBuffer sampled_ids_tensor_;
  std::vector<int32_t> sampled_ids_;
  std::vector<float> sampler_uniforms_;

  // The refinement head: the candidates of its steps, and its buffers.
  std::unique_ptr<TopKCandidateSelector> top_k_;
  absl::flat_hash_map<absl::string_view, TensorBuffer> head_inputs_;
  absl::flat_hash_map<absl::string_view, TensorBuffer> head_outputs_;
  std::vector<float> refined_logits_;

  // The logits of a round under a constraint's masks, on the host.
  std::vector<float> host_logits_;

  // The draft tokens of the round.
  std::vector<int> drafts_;

  // The position that `activations_` is valid for: that of the pending token
  // of the next round. -1: not primed.
  int primed_position_ = -1;

  float lenience_ = 0.0f;
  const RunOptionsFactory* absl_nullable run_options_factory_ = nullptr;
  SpeculativeRoundStats last_round_stats_;
  TimingStats stats_;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PARALLEL_MTP_PARALLEL_MTP_DRAFTER_H_
