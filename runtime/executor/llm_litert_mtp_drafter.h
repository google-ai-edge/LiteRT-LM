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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LLM_LITERT_MTP_DRAFTER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LLM_LITERT_MTP_DRAFTER_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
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
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/litert_logit_mask_runner.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/speculative_drafter.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/sampler_params.pb.h"

namespace litert::lm {

// Statistics of the last successful `LlmLiteRtMtpDrafter::Draft()` call.
using MtpRoundStats = SpeculativeRoundStats;

class LlmLiteRtMtpDrafter : public SpeculativeDrafter {
 public:
  ~LlmLiteRtMtpDrafter() override;

  // Creates an LlmLiteRtMtpDrafter from model resources.
  //
  // The executor_settings is used to create the MTP drafter model and its
  // sampler.
  // The base_model is used for verification. The model is expected to have a
  // "verify" signature and be invokable when Draft is called (i.e., not busy).
  // The verify passes start with `verify_pass_runner`, e.g. the executor's, so
  // that they run like its other graph runs; see `LlmLiteRtVerifier::Create()`.
  static absl::StatusOr<std::unique_ptr<LlmLiteRtMtpDrafter>> Create(
      Environment& env, ModelResources& resources,
      const LlmExecutorSettings& executor_settings, CompiledModel& base_model,
      EmbeddingLookupManager& embedding_manager,
      std::optional<std::reference_wrapper<EmbeddingLookupManager>> ple_manager,
      const proto::ExecutorMetadata* executor_metadata = nullptr,
      LlmLiteRtVerifier::PassRunner verify_pass_runner = nullptr);

  // Creates an LlmLiteRtMtpDrafter directly from a pre-compiled
  // litert::CompiledModel.
  //
  // This is primarily intended for use with pre-compiled models, where the
  // caller compiles the model beforehand and constructs the drafter directly.
  // In this case, the caller will also need to call UpdateCompilationOptions
  // to ensure that the compilation options are set correctly before compiling
  // the model themselves.
  static absl::StatusOr<std::unique_ptr<LlmLiteRtMtpDrafter>> Create(
      Environment& env, CompiledModel mtp_drafter_model,
      const LlmExecutorSettings& executor_settings, CompiledModel& base_model,
      const Model& base_model_desc, EmbeddingLookupManager& embedding_manager,
      std::optional<std::reference_wrapper<EmbeddingLookupManager>>
          ple_manager = std::nullopt,
      const proto::ExecutorMetadata* executor_metadata = nullptr,
      LlmLiteRtVerifier::PassRunner verify_pass_runner = nullptr);

  // Draft the next set of tokens using the MTP drafter model.
  // Inputs:
  //   position: The current position of the input sequence.
  //   token_id: The id of the last input token.
  //   activations: Activations corresponding to the token_id. This is only
  //    required for the first invocation of the drafter.
  //   state: The model's runtime KV cache state.
  //   random_state: The session's random state. The verify pass samples with
  //    `sampling` and the lenient acceptance test draws from
  //    `drafter_lenience`. May be null only for greedy, exact rounds.
  //   constrained_decoder: Optional decoder of the constraint to apply during
  //    drafting and verification. Like a decode step, the round feeds it
  //    `token_id` first, so its state must be the one `token_id` was sampled
  //    under, with the mask computed. It leaves the decoder at the state after
  //    the accepted draft tokens, which the next step feeds the bonus token to.
  // Outputs:
  //   The drafted tokens from the MTP drafter model with the shape:
  //   [batch_size, num_tokens].
  absl::StatusOr<std::vector<std::vector<int>>> Draft(
      int position, int token_id, std::optional<TensorBuffer> activations,
      StateInterface& state, RandomState* absl_nullable random_state,
      ConstrainedDecoder* constrained_decoder = nullptr,
      absl::Span<const int> preceding_tokens = {});

  // `SpeculativeDrafter` interface implementation.
  absl::Status Prime(int position, int token_id,
                     const absl::flat_hash_map<absl::string_view, TensorBuffer>&
                         decode_output_buffers) override;
  absl::StatusOr<std::vector<std::vector<int>>> Draft(
      int position, int token_id, StateInterface& state,
      RandomState* absl_nullable random_state,
      ConstrainedDecoder* absl_nullable constrained_decoder,
      absl::Span<const int> preceding_tokens) override;
  void Reset() override { pending_priming_activations_.reset(); }

  // Reconfigures the verifier sampler to sample from `sampler_params`
  // (typically the session sampler's configuration), recreating the sampler
  // if its top-k capacity is too small. The drafter sampler stays greedy,
  // which keeps the exact-match acceptance lossless with respect to the
  // verifier's distribution.
  absl::Status UpdateVerifierSamplerConfig(
      const proto::SamplerParameters& sampler_params) override;

  // Sets the lenience factor c in [0, 1] of the acceptance test. With c > 0,
  // a draft token that the verifier's sample disagrees with is still accepted
  // with probability c. c = 0 (the default) is exact.
  // This is a quality/speed trade-off chosen by the caller.
  absl::Status SetLenience(float lenience) override;
  float lenience() const override { return lenience_; }

  const MtpRoundStats& last_round_stats() const override {
    return last_round_stats_;
  }

  // Returns the number of tokens drafted per round (γ). A round verifies
  // `num_draft_steps() + 1` positions.
  int num_draft_steps() const override { return num_draft_steps_; }

  // Sets the factory of the LiteRT options of the drafter model runs, or
  // nullptr (the default) to use the compile-time options. The factory is not
  // owned and must outlive the drafter; it may be changed in place between
  // rounds (e.g. by the executor's SetRunOptions()).
  void SetRunOptionsFactory(
      const RunOptionsFactory* absl_nullable run_options_factory) override {
    run_options_factory_ = run_options_factory;
  }

 private:
  LlmLiteRtMtpDrafter(
      CompiledModel mtp_drafter_model, SimpleSignature drafter_signature,
      CompiledModel& base_model, const Model& base_model_desc,
      EmbeddingLookupManager& embedding_manager,
      std::unique_ptr<LlmLiteRtVerifier> verifier,
      std::unique_ptr<Sampler> drafter_sampler,
      std::vector<std::string> kv_cache_input_names,
      absl::flat_hash_map<absl::string_view, TensorBuffer>
          drafter_input_buffers,
      absl::flat_hash_map<absl::string_view, TensorBuffer>
          drafter_output_buffers,
      TensorBuffer drafter_id_tensor, int num_draft_steps,
      ModelSignatures drafter_signatures, AttentionMaskParams attn_params,
      std::unique_ptr<LiteRtLogitMaskRunner> drafter_mask_runner)
      : mtp_drafter_model_(std::move(mtp_drafter_model)),
        drafter_signature_(std::move(drafter_signature)),
        base_model_(base_model),
        base_model_desc_(base_model_desc),
        embedding_manager_(embedding_manager),
        verifier_(std::move(verifier)),
        drafter_sampler_(std::move(drafter_sampler)),
        kv_cache_input_names_(std::move(kv_cache_input_names)),
        drafter_input_buffers_(std::move(drafter_input_buffers)),
        drafter_output_buffers_(std::move(drafter_output_buffers)),
        drafter_id_tensor_(std::move(drafter_id_tensor)),
        num_draft_steps_(num_draft_steps),
        drafter_signatures_(std::move(drafter_signatures)),
        attn_params_(attn_params),
        drafter_mask_runner_(std::move(drafter_mask_runner)) {
    for (const auto& [name, buffer] : drafter_input_buffers_) {
      auto expected = buffer.Duplicate();
      active_drafter_input_buffers_.insert_or_assign(
          name, std::move(expected.Value()));
    }
    for (const auto& [name, buffer] : drafter_output_buffers_) {
      auto expected = buffer.Duplicate();
      active_drafter_output_buffers_.insert_or_assign(
          name, std::move(expected.Value()));
    }
  }

  absl::Status PrepareDrafterInputBuffers(
      int position, absl::flat_hash_map<absl::string_view, TensorBuffer>&
                        output_kv_cache_buffers);

  absl::Status PrepareDrafterOutputBuffers();

  // Drafts `num_draft_steps_` tokens after `token_id` and returns them. With
  // `constraint_states`, each drafted token is sampled under its mask and
  // appended to them.
  absl::StatusOr<std::vector<int>> RunDraftingLoop(
      int token_id, std::optional<TensorBuffer>& activations,
      DraftConstraintStates* constraint_states);

  // The MTP drafter model.
  CompiledModel mtp_drafter_model_;
  SimpleSignature drafter_signature_;

  // The factory of the LiteRT options of the drafter model runs (not owned),
  // or nullptr. See SetRunOptionsFactory().
  const RunOptionsFactory* run_options_factory_ = nullptr;

  // The base model, used for verification. The model is owned by the base
  // LiteRtCompiledModelExecutor.
  CompiledModel& base_model_;
  const Model& base_model_desc_;

  EmbeddingLookupManager& embedding_manager_;

  // Runs the passes of the base model's "verify" signature. Its sampler is
  // greedy unless reconfigured by `UpdateVerifierSamplerConfig()`.
  std::unique_ptr<LlmLiteRtVerifier> verifier_;

  // Greedy sampler with batch size 1.
  std::unique_ptr<Sampler> drafter_sampler_;

  // The lenience factor of the acceptance test.
  float lenience_ = 0.0f;

  // The names of the key/value cache input tensors for the MTP drafter model.
  std::vector<std::string> kv_cache_input_names_;

  // MTP drafter owned buffers. This includes tokens, positions, results.
  //   - input_position [batch, sequence_length]
  //   - mask [batch, 1, sequence_length = 1, context]
  //   - activations [batch, sequence_length = 1, hidden_size * 2]
  absl::flat_hash_map<absl::string_view, TensorBuffer> drafter_input_buffers_;
  //   - logits [batch, sequence_length, vocab_size]
  //   - projected_logits [batch, sequence_length, hidden_size]
  absl::flat_hash_map<absl::string_view, TensorBuffer> drafter_output_buffers_;

  // Cached maps for Run to avoid map creation overhead.
  absl::flat_hash_map<absl::string_view, TensorBuffer>
      active_drafter_input_buffers_;
  absl::flat_hash_map<absl::string_view, TensorBuffer>
      active_drafter_output_buffers_;

  // Pre-allocated temporary tensor for sampling.
  TensorBuffer drafter_id_tensor_;

  // The number of draft steps.
  const int num_draft_steps_;

  // Model signatures for the drafter.
  ModelSignatures drafter_signatures_;

  // The index of the last verified token in the verifier output buffers.
  int last_verified_token_id_idx_ = -1;

  // Misc statistics for the MTP drafter.
  // The number of tokens drafted by the MTP drafter model, regardless of
  // whether they are verified or not - does not include the bonus token.
  int64_t num_drafted_tokens_ = 0;
  // The number of tokens verified by the base model (i.e., accepted) - does not
  // include the bonus token.
  int64_t num_verified_tokens_ = 0;

  MtpRoundStats last_round_stats_;

  // Attention mask params.
  AttentionMaskParams attn_params_;

  std::unique_ptr<LiteRtLogitMaskRunner> drafter_mask_runner_;

  // Activations captured by `Prime()` and consumed on the next `Draft()` call.
  std::optional<TensorBuffer> pending_priming_activations_;
};

// Updates existing LiteRT compilation options for the MTP drafter model with
// external tensor and buffer storage patterns from the executor settings.
absl::Status UpdateCompilationOptions(
    const LlmExecutorSettings& executor_settings,
    litert::Options& compilation_options);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LLM_LITERT_MTP_DRAFTER_H_
