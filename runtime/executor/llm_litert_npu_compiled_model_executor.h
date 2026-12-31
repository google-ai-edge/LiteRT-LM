// Copyright 2025 The ODML Authors.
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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LITERT_NPU_COMPILED_MODEL_EXECUTOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LITERT_NPU_COMPILED_MODEL_EXECUTOR_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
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
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/npu/llm_litert_npu_compiled_model_executor_utils.h"
#include "runtime/executor/npu/llm_litert_npu_embedder.h"
#include "runtime/executor/npu/llm_litert_npu_kv_cache.h"
#include "runtime/executor/npu/llm_litert_npu_mask.h"
#include "runtime/executor/npu/llm_litert_npu_rope.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/state_interface.h"

namespace litert::lm {

// Holds the context for the drafter auxiliary model (MTP RoPE & Mask).
//
// The RoPE builder does not depend on the context size and is shared by all
// text decoder context groups. The drafter mask builder's output shape follows
// the KV cache length, so multi-context models provide one mask signature per
// context size (see `ResolveMtpMaskSignature`). Both write straight into the
// drafter's input buffers; `BindContextGroup` selects the mask signature and
// layout of the active context group and re-points the outputs at the
// drafter's currently bound input buffers.
struct DrafterAuxContext {
  ::litert::CompiledModel mtp_aux_compiled_model;
  NpuRope drafter_rope;
  NpuMask drafter_mask;
  // Drafter mask signature per text decoder context group, in the same order
  // as the executor's context groups.
  std::vector<std::string> mask_signatures;
  // Drafter mask signature of the currently bound context group.
  std::string mask_signature;
  // Optional centroid (masked-embedding) drafter head. When the MTP auxiliary
  // model has a `drafter_scan` signature, it turns the drafter's centroid
  // outputs into the draft token id on the CPU, instead of an argmax over the
  // drafter's full-vocabulary logits. The scan's inputs alias the drafter's
  // output buffers of the same names.
  bool has_drafter_scan = false;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      scan_input_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      scan_output_buffers;

  DrafterAuxContext(::litert::CompiledModel mtp_aux_compiled_model,
                    NpuRope drafter_rope, NpuMask drafter_mask,
                    std::vector<std::string> mask_signatures)
      : mtp_aux_compiled_model(std::move(mtp_aux_compiled_model)),
        drafter_rope(std::move(drafter_rope)),
        drafter_mask(std::move(drafter_mask)),
        mask_signatures(std::move(mask_signatures)) {
    this->drafter_rope.SetCompiledModel(&this->mtp_aux_compiled_model);
    this->drafter_mask.SetCompiledModel(&this->mtp_aux_compiled_model);
  }
  DrafterAuxContext(DrafterAuxContext&& other) noexcept
      : mtp_aux_compiled_model(std::move(other.mtp_aux_compiled_model)),
        drafter_rope(std::move(other.drafter_rope)),
        drafter_mask(std::move(other.drafter_mask)),
        mask_signatures(std::move(other.mask_signatures)),
        mask_signature(std::move(other.mask_signature)),
        has_drafter_scan(other.has_drafter_scan),
        scan_input_buffers(std::move(other.scan_input_buffers)),
        scan_output_buffers(std::move(other.scan_output_buffers)) {
    drafter_rope.SetCompiledModel(&mtp_aux_compiled_model);
    drafter_mask.SetCompiledModel(&mtp_aux_compiled_model);
  }
  DrafterAuxContext& operator=(DrafterAuxContext&& other) noexcept {
    if (this != &other) {
      mtp_aux_compiled_model = std::move(other.mtp_aux_compiled_model);
      drafter_rope = std::move(other.drafter_rope);
      drafter_mask = std::move(other.drafter_mask);
      mask_signatures = std::move(other.mask_signatures);
      mask_signature = std::move(other.mask_signature);
      has_drafter_scan = other.has_drafter_scan;
      scan_input_buffers = std::move(other.scan_input_buffers);
      scan_output_buffers = std::move(other.scan_output_buffers);
      drafter_rope.SetCompiledModel(&mtp_aux_compiled_model);
      drafter_mask.SetCompiledModel(&mtp_aux_compiled_model);
    }
    return *this;
  }

  // Compiles the MTP auxiliary model and initializes drafter_rope and
  // drafter_mask, bound to the first context group (the one `drafter_context`
  // starts out bound to). `context_groups` are the text decoder context groups
  // `drafter_context` was created with; `drafter_mask` retains a pointer to the
  // bound group's `layout`, so the `context_groups` elements must remain at
  // stable addresses for as long as they remain bound.
  static absl::StatusOr<DrafterAuxContext> Create(
      ::litert::Environment& env, const litert::Model& mtp_aux_model,
      const DrafterContext& drafter_context,
      absl::Span<const NpuContextGroup> context_groups,
      MaskUpdateMethod mtp_mask_update_method);

  // Binds the RoPE and mask builders to the text decoder context group
  // `context_group`, the `index`-th context group the drafter was created
  // with: selects the drafter mask signature and layout of that group and
  // points the builders' outputs at `drafter_input_buffers`, the input buffers
  // of the drafter after `DrafterContext::BindContextGroup(index, ...)`.
  // `drafter_mask` retains a pointer to `context_group.layout`, so
  // `context_group` must outlive the binding at a stable address (until the
  // next `BindContextGroup` call or the destruction of `this`).
  absl::Status BindContextGroup(
      size_t index, const NpuContextGroup& context_group,
      const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          drafter_input_buffers);
};

// Component intended to be used with an NPU variant of Gemma3.
class LlmLiteRtNpuCompiledModelExecutor : public LlmExecutor {
 public:
  struct LogitsQuantizationParams {
    float scale = 1.0f;
    int32_t zero_point = 0;
  };

  // Creates an executor from the resources.
  static absl::StatusOr<std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor>>
  Create(const LlmExecutorSettings& executor_settings,
         ModelResources& resources, Environment& env);

  ~LlmLiteRtNpuCompiledModelExecutor() override;

  // Input APIs:
  // Basic API to trigger the "prefill" or "prefix" process.
  // Input is token ids with shape `[batch, sequence_length]`
  absl::Status Prefill(const ExecutorInputs& inputs) override;

  // Advanced API to allow customized query parameters.
  // Input is token ids with shape `[batch, sequence_length]`
  absl::Status Prefill(const ExecutorInputs& inputs,
                       const ExecutorPrefillParams& params) override;

  // Output APIs:
  // Basic API to trigger the "decode" process.
  absl::StatusOr<std::vector<std::vector<int>>> Decode() override;

  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      const ExecutorDecodeParams& decode_params) override;

  absl::StatusOr<::litert::TensorBuffer> DecodeLogits(
      const ExecutorInputs& inputs) override;

  absl::StatusOr<::litert::TensorBuffer> DecodeLogits(
      const ExecutorInputs& inputs, const ExecutorDecodeParams& decode_params);

  absl::string_view ExecutorBackendName() const override {
    return "LiteRT NPU Compiled Model";
  }

  absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
      const override {
    return LlmExecutorProperties{};
  }

  // Set the current step of the executor.
  absl::Status SetCurrentStep(int new_step) override;

  absl::StatusOr<const ProcessedTokens*> GetProcessedTokens() const override;

  // Updates the runtime configuration.
  absl::Status UpdateRuntimeConfig(
      const RuntimeConfig& runtime_config) override {
    if (runtime_config.sampler_params.has_value()) {
      sampler_params_ = *runtime_config.sampler_params;
    }
    return absl::OkStatus();
  }

  // Gets the runtime configuration: only the sampler parameters are tracked.
  // Used by the resource manager to clone the loaded context handler (e.g. for
  // `Conversation::Clone()`) and to switch between context handlers that share
  // one processed context (a clone and its source).
  absl::StatusOr<RuntimeConfig> GetRuntimeConfig() const override {
    RuntimeConfig runtime_config;
    runtime_config.sampler_params = sampler_params_;
    return runtime_config;
  }

  // Gets the runtime state: the current step, whether the last step was a
  // decode, and, for models with a ring buffer KV cache (sliding window
  // layers) or a recurrent state (`kv_cache_c_*`), a host memory copy of the
  // ring buffers and the recurrent state as `local_state`.
  //
  // The resource manager stores the runtime state of a context handler when it
  // switches to another handler that shares the processed context (a clone and
  // its source), and gives it back to `UpdateRuntimeState` when it switches
  // back. The global KV cache entries before the handler's step are position
  // indexed, so the other handler does not overwrite them, but it overwrites
  // ring buffer entries the handler still needs once the ring buffer wraps
  // around, and the recurrent state (`kv_cache_c_*`) on every step, hence the
  // copy (see `RingBufferState`). It is taken on every call, also when the
  // ring buffer may never wrap around: copying a bit more keeps this simple.
  absl::StatusOr<RuntimeState> GetRuntimeState() const override;

  // Switches to the runtime state of another context handler that shares the
  // processed context of the loaded one (see `GetRuntimeState`): moves the
  // step, backward or forward up to the processed tokens (which are rolled
  // back lazily by the next prefill or decode, so that the resource manager
  // can still tell which handler is the longest), and restores the ring
  // buffers and the recurrent state from `local_state`. Without `local_state`
  // (e.g. a runtime state that another executor created), the next prefill or
  // decode fails if the ring buffer may have wrapped around, like after
  // `SetCurrentStep`.
  absl::Status UpdateRuntimeState(const RuntimeState& runtime_state) override;

  // Gets the current step of the executor.
  // Public API, the return value is the current step that user expects (e.g.
  // users prefill 100 tokens, then they expect the current step to be 100).
  absl::StatusOr<int> GetCurrentStep() const override { return current_step_; }

  absl::StatusOr<int> GetVocabSize() override;

  absl::StatusOr<LlmExecutorSettings> GetExecutorSettings() const override {
    return executor_settings_;
  };

  ::litert::Environment* GetEnvironment() const override { return &env_; }

  // The options are passed to the runs of the NPU models (text decoder and MTP
  // drafter); the CPU auxiliary models keep their compile-time options.
  absl::Status SetRunOptions(RunOptionsFactory run_options_factory) override {
    run_options_factory_ = std::move(run_options_factory);
    return absl::OkStatus();
  }

  // Prints the latency stats for the executor.  Intended to be used for
  // profiling.
  const LatencyStats& GetLatencyStats() const;

  // Resets all of the internal states.
  absl::Status Reset() override;

  absl::StatusOr<std::unique_ptr<LlmContext>> CreateNewContext(
      std::optional<uint32_t> lora_id,
      RuntimeConfig runtime_config) const override;

  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext() const override;

  absl::Status RestoreContext(
      std::unique_ptr<LlmContext> context_data) override;

  // Saves the ring buffer KV cache of the sliding window layers, the recurrent
  // state of hybrid models (see npu/llm_litert_npu_ring_buffer_state.h) and the
  // processed tokens in an `LlmProcessedContext`, like
  // `LlmLiteRtCompiledModelExecutorBase`, so that rolling back more than one
  // token after the ring buffer has wrapped around, or in a model with a
  // recurrent state, can be undone with `RestoreContext(ProcessedContext)`.
  //
  // Used by Conversation with rewinding disabled
  // (`ConversationConfig::enable_rewinding()`), the default for the NPU
  // backend. Both settings roll back, e.g. to remove a thought from the KV
  // cache: "rewinding" (`Session::SaveCheckpoint` / `RewindToCheckpoint`) only
  // rolls back the step with `SetCurrentStep`, which is enough as long as the
  // later steps did not overwrite the state of the earlier ones. With rewinding
  // disabled, `Session::SaveContext` / `RestoreContext` also save and restore
  // the state that later steps overwrite (here the ring buffers and the
  // recurrent state):
  // `SessionAdvanced::RestoreContext` calls `SetCurrentStep` and then
  // `RestoreContext(ProcessedContext)`.
  absl::StatusOr<std::unique_ptr<ProcessedContext>> SaveContext()
      const override;

  // Restores a context saved by `SaveContext()`: the ring buffers, the
  // recurrent state, the processed tokens and the step after them. Changes no
  // state if the saved buffers don't match the active context group's.
  absl::Status RestoreContext(
      std::unique_ptr<ProcessedContext> processed_context) override;

 private:
  enum class SpeculativeDecodingType {
    kNone,
    kMTP,
  };

 protected:
  LlmLiteRtNpuCompiledModelExecutor(
      LlmExecutorSettings executor_settings, Environment& llm_env,
      NpuAuxiliaryContext npu_auxiliary_context,
      ::litert::CompiledModel text_decoder_compiled_model,
      std::vector<NpuContextGroup> context_groups,
      std::vector<int> sorted_supported_context_sizes,
      SortedPrefillSignatureMap prefill_signature_map,
      ResolvedPrefillSignatures prefill_signatures,
      LogitsQuantizationParams quantization_params, int64_t kv_cache_init_value,
      SpeculativeDecodingType speculative_decoding_type,
      std::optional<DrafterContext> drafter_context,
      std::optional<DrafterAuxContext> drafter_aux_context,
      NpuEmbedder main_embedder, NpuRope main_rope, NpuMask main_mask,
      NpuKVCache main_cache, const litert::Model* text_decoder_model,
      const proto::LlmMetadata* llm_metadata,
      const proto::ExecutorMetadata* executor_metadata, bool is_dynamic_model,
      int dynamic_kv_cache_capacity, NpuGraphLayout layout = {})
      : executor_settings_(std::move(executor_settings)),
        env_(llm_env),
        layout_(std::move(layout)),
        main_embedder_(std::move(main_embedder)),
        main_rope_(std::move(main_rope)),
        main_mask_(std::move(main_mask)),
        main_cache_(std::move(main_cache)),
        npu_auxiliary_context_(std::move(npu_auxiliary_context)),
        text_decoder_compiled_model_(std::move(text_decoder_compiled_model)),
        context_groups_(std::move(context_groups)),
        sorted_supported_context_sizes_(
            std::move(sorted_supported_context_sizes)),
        prefill_signature_map_(std::move(prefill_signature_map)),
        prefill_signatures_(std::move(prefill_signatures)),
        speculative_decoding_type_(speculative_decoding_type),
        drafter_context_(std::move(drafter_context)),
        drafter_aux_context_(std::move(drafter_aux_context)),
        per_tensor_logits_scale_(quantization_params.scale),
        per_tensor_logits_zero_point_(quantization_params.zero_point),
        kv_cache_init_value_(kv_cache_init_value),
        text_decoder_model_(text_decoder_model),
        llm_metadata_(llm_metadata),
        executor_metadata_(executor_metadata),
        is_dynamic_model_(is_dynamic_model),
        dynamic_kv_cache_capacity_(dynamic_kv_cache_capacity) {
    auto npu_config_status = executor_settings_.GetBackendConfig<NpuConfig>();
    if (npu_config_status.ok()) {
      npu_config_ = *npu_config_status;
    }
    if (main_embedder_.HasPerLayerEmbeddings()) {
      latency_stats_.prefill_embedder_per_layer_inference_latency_us = 0;
      latency_stats_.decode_embedder_per_layer_inference_latency_us = 0;
    }
    const NpuGraphLayout* active_layout =
        !context_groups_.empty() ? &context_groups_[0].layout : &layout_;
    main_mask_.SetLayout(active_layout);
    main_cache_.SetLayout(active_layout);
    main_rope_.SetCompiledModel(
        &npu_auxiliary_context_.npu_auxiliary_compiled_model);
    main_mask_.SetCompiledModel(
        &npu_auxiliary_context_.npu_auxiliary_compiled_model);
    main_cache_.SetCompiledModel(
        &npu_auxiliary_context_.npu_auxiliary_compiled_model);
    if (drafter_aux_context_.has_value()) {
      drafter_aux_context_->drafter_mask.SetLayout(active_layout);
      drafter_aux_context_->drafter_rope.SetCompiledModel(
          &drafter_aux_context_->mtp_aux_compiled_model);
      drafter_aux_context_->drafter_mask.SetCompiledModel(
          &drafter_aux_context_->mtp_aux_compiled_model);
    }
  }

 private:
  friend class LlmLiteRtNpuCloneContextTest;
  friend class LlmLiteRtNpuCompiledModelExecutorTest;
  friend class LlmLiteRtNpuInferenceContextTest;
  friend class LlmLiteRtNpuDecodeStepTest;
  friend class LlmLiteRtNpuRunDrafterLoopTest;
  friend class LlmLiteRtNpuWarmupTest;

  const NpuContextGroup& ActiveContextGroup() const {
    return context_groups_[active_context_group_index_];
  }
  NpuContextGroup& ActiveContextGroup() {
    return context_groups_[active_context_group_index_];
  }
  NpuContextGroup& MutableActiveContextGroup() {
    return context_groups_[active_context_group_index_];
  }

  // Ensures that the active context group can hold `required_tokens` tokens.
  // - Static multi-context models: switches to the smallest context group that
  //   fits (copying the KV cache if needed).
  // - Dynamic models: grows the KV cache on demand (see
  //   GrowDynamicKVCache).
  absl::Status SwitchContextSizeIfRequired(int required_tokens);

  // Dynamic models only; returns an error if called for a static model.
  // No-op if `required_tokens` fits in the currently allocated capacity.
  // Otherwise re-allocates the single context group for at least
  // `required_tokens` tokens (growing by at least the configured dynamic KV
  // cache growth step and at most up to
  // `max_num_tokens`), migrates the processed KV cache entries, re-resolves the
  // layout, resizes the auxiliary mask signatures and re-binds all
  // sub-components.
  absl::Status GrowDynamicKVCache(int required_tokens);

  // Re-binds the KV cache, mask, RoPE, embedder and drafter sub-components to
  // the buffers of the active context group.
  absl::Status RebindActiveContextGroup();

  // Prefill internal implementation, for one prefill call to the Interpreter
  // with a certain length.
  absl::Status PrefillInternal(absl::string_view prefill_signature,
                               absl::Span<const int> ids);

  // Prefill internal implementation using embeddings as input.
  absl::Status PrefillInternalFromEmbeddings(
      absl::string_view prefill_signature,
      absl::Span<const int32_t> sliced_tokens,
      absl::Span<const float> embeddings,
      absl::Span<const float> ple_embeddings,
      absl::Span<const int32_t> seq_positions);

  // Runs the common downstream prefill pipeline (RoPE, Masking, LLM execution,
  // and KV Cache updates) using the pre-populated active buffers.
  absl::Status PrefillCommonPipeline(const ResolvedPrefillSignatures& sigs);

  // Decode internal implementation. Uses the specified 'token' as the input
  // token and uses the specified 'step' as the current time step.  The
  // logits from the decode step are stored in the 'logits' output buffer of
  // the transformer model when this function returns absl::OkStatus().
  //
  // Arguments:
  // - step: The current time step.
  // - token: The input token to decode.
  absl::Status DecodeInternal(int step, std::shared_ptr<TokenData> token);

  // Helper to extract token data and execute DecodeInternal for a single token
  // index.
  absl::Status DecodeSingleToken(size_t idx,
                                 absl::Span<const int32_t> seq_pos_span,
                                 absl::Span<const int32_t> tokens_span,
                                 absl::Span<const float> embeddings,
                                 size_t embedding_dim,
                                 absl::Span<const float> ple_embeddings,
                                 size_t ple_dim);

  // Standard non-speculative decode step.
  absl::StatusOr<std::vector<std::vector<int>>> DecodeNonSpeculative(
      const ExecutorDecodeParams& decode_params, absl::Time start_time);

  // Run the drafter loop for MTP.
  // Persistent buffer to store the sliced activations from the last verifier
  // run, to be used as input for the next speculative cycle.
  std::vector<uint8_t> last_verify_activations_;
  bool has_valid_verify_activations_ = false;

  // Queue of token IDs that have been accepted by the verifier but not yet
  // returned to the engine.
  std::vector<int> pending_accepted_tokens_;

  // Pops the next token from pending_accepted_tokens_, updates state, and
  // returns it.
  absl::StatusOr<std::vector<std::vector<int>>> PopPendingAcceptedToken(
      absl::Time start_time);

  // Discards the state an MTP cycle carries over to the next decode step: the
  // accepted tokens not returned yet and the verifier activations seeding the
  // next drafter run. Must be called whenever the next decode step does not
  // continue the last MTP cycle (new input is prefilled, the context is reset,
  // restored or rolled back), so that the next MTP cycle starts cold. Otherwise
  // the next decode step would return tokens accepted before the new input,
  // e.g. the end-of-turn token of the previous turn.
  void DiscardSpeculativeState();

  // Rolls back `processed_tokens_` to `current_step_` (`SetCurrentStep` and
  // `UpdateRuntimeState` only move the step), before a prefill or decode
  // reads the pending input token. The token before the step becomes the
  // pending input token again, to be processed again by the next prefill or
  // decode, if `need_pending_input_token` (a decode needs an input token), or
  // if the ring buffers were restored at the current step
  // (`repend_token_before_current_step_`). Its embedding is looked up, since
  // `NpuEmbedder::RunPrefill` / `RunDecode` expect the embedding of a pending
  // input token to be cached.
  absl::Status RollBackProcessedTokens(bool need_pending_input_token);

  // Restores the ring buffers of the active context group from a
  // `RuntimeState::local_state` taken by `GetRuntimeState` at `step`.
  absl::Status RestoreRingBuffersAtStep(const StateInterface& saved, int step);

  // Run the drafter loop for MTP, returning the draft tokens. `start_step` is
  // the position of `current_token_id` after the `[0, start_step - 1]` KV cache
  // prefix; the drafter queries at `start_step - 1`.
  absl::StatusOr<std::vector<int>> RunDrafterLoop(int start_step,
                                                  int current_token_id);
  // Run the verifier batch for MTP.
  absl::Status RunVerifierBatch(int start_step, int current_token_id,
                                const std::vector<int>& draft_tokens);

  // Rejection sampling for MTP. Returns (num_accepted, bonus_token_id).
  struct RejectionSamplingResult {
    int num_accepted;
    int bonus_token_id;
  };
  absl::StatusOr<RejectionSamplingResult> PerformRejectionSampling(
      const std::vector<int>& draft_tokens,
      const ::litert::TensorBuffer& verifier_logits_buffer);

  // Commits the KV cache of the first `num_valid_tokens` verify tokens (the
  // input token and the accepted drafts) for MTP. The rejected drafts are not
  // committed.
  absl::Status CommitVerifiedKVCache(int start_step, int num_valid_tokens);

  // Determines the logical maximum sequence length (`max_num_tokens`) for the
  // NPU model.
  //
  // - For dynamic models, uses `executor_settings.GetMaxNumTokens()` if set,
  //   clamped to the `LlmMetadata` limit if defined. If unset, falls back to
  //   the `LlmMetadata` limit. Fails if neither is available.
  // - For static models, inspects `LlmMetadata`, falls back to model KV cache
  //   tensor dimensions, and clamps user-provided limits.
  static absl::StatusOr<int> DetermineSequenceLength(
      const LlmExecutorSettings& executor_settings, ModelResources& resources,
      const litert::Model& text_decoder_model);

  // Determines the maximum sequence length for a static (fixed-size) model.
  static absl::StatusOr<int> DetermineMaxSequenceLengthStaticModel(
      const LlmExecutorSettings& executor_settings, ModelResources& resources,
      const litert::Model& text_decoder_model);

  // Queries the maximum sequence length limit (if any) for a dynamic model from
  // LlmMetadata.
  static std::optional<int> DetermineMaxSequenceLengthDynamicModel(
      ModelResources& resources);

  // A context group together with the context size the hardware actually
  // allocated for it (may be larger than requested due to bucketing; 0 when
  // unknown, e.g. static models without context-size suffixed signatures).
  struct BuiltContextGroup {
    NpuContextGroup group;
    int resolved_context_size = 0;
  };

  // Allocates all text decoder buffers for one set of prefill/decode/verify
  // signatures and assembles them into a NpuContextGroup.
  // - context_size: Recorded in `NpuContextGroup::context_size` (used to
  // resolve
  //   context-size suffixed signature names; 0 for unsuffixed signatures).
  // - input_kv_cache_buffers: If non-empty, used as the persistent KV cache
  //   (e.g. aliases of a master group's buffers) instead of fresh allocations.
  // - requested_context_size: Dynamic models only; the text decoder signatures
  //   are resized to this many tokens before buffers are allocated.
  // - executor_metadata: Used to resolve `NpuContextGroup::layout`; may be
  // null,
  //   in which case the layout is derived from the allocated buffers alone.
  //
  // The group's layout is resolved here, against the buffers that were
  // actually allocated, so that it always describes the group it belongs to.
  static absl::StatusOr<BuiltContextGroup> BuildContextGroup(
      ::litert::Environment& env, const litert::Model* text_decoder_model,
      ::litert::CompiledModel& text_decoder_compiled_model,
      const ResolvedPrefillSignatures& prefill_signatures,
      absl::string_view decode_signature, absl::string_view verify_signature,
      int context_size,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
          input_kv_cache_buffers,
      absl::flat_hash_map<absl::string_view, HWQuantParams>& kv_quant_params,
      int64_t kv_cache_init_value, std::optional<int> requested_context_size,
      const proto::ExecutorMetadata* executor_metadata);

  // Creates the context groups for a static model: the largest context size
  // owns the master hardware buffers, smaller context sizes (if any) alias
  // into them. Groups are ordered like `sorted_supported_context_sizes`.
  static absl::StatusOr<std::vector<NpuContextGroup>> CreateStaticContextGroups(
      ::litert::Environment& env, const litert::Model* text_decoder_model,
      ::litert::CompiledModel& text_decoder_compiled_model,
      const std::vector<int>& sorted_supported_context_sizes, int prefill_size,
      absl::flat_hash_map<absl::string_view, HWQuantParams>& kv_quant_params,
      int64_t kv_cache_init_value,
      const proto::ExecutorMetadata* executor_metadata);

  // Creates the single context group of a dynamic model, resized to hold
  // `requested_context_size` tokens. Dynamic models have exactly one set of
  // unsuffixed signatures; the KV cache size is selected by resizing.
  static absl::StatusOr<BuiltContextGroup> CreateDynamicContextGroup(
      ::litert::Environment& env, const litert::Model* text_decoder_model,
      ::litert::CompiledModel& text_decoder_compiled_model, int prefill_size,
      absl::flat_hash_map<absl::string_view, HWQuantParams>& kv_quant_params,
      int64_t kv_cache_init_value, int requested_context_size,
      const proto::ExecutorMetadata* executor_metadata);

  // Resizes the dynamic mask inputs of the auxiliary model's prefill, decode
  // and (if present) verify mask signatures of `group` to `context_size`.
  static absl::Status ResizeAuxiliaryMaskInputs(
      ::litert::CompiledModel& npu_auxiliary_compiled_model,
      const NpuContextGroup& group, int context_size);

  // Creates the context for the text decoder model.
  static absl::StatusOr<InferenceContext> CreateTextDecoderInferenceContext(
      ::litert::Environment& env,
      ::litert::CompiledModel& text_decoder_compiled_model,
      const ResolvedPrefillSignatures& prefill_signatures,
      absl::string_view decode_signature, absl::string_view verify_signature,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          input_kv_cache_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          prefill_output_kv_cache_slice_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          decode_output_kv_cache_slice_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          verify_output_kv_cache_slice_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          text_decoder_prefill_input_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          text_decoder_decode_input_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          text_decoder_verify_input_buffers);

  // Runs a warmup inference of the first context group's (the smallest
  // context size, which a session starts in) prefill, decode and auxiliary
  // signatures. The larger context groups run for the first time when a
  // session grows into them.
  static absl::Status WarmupInference(
      ::litert::CompiledModel& text_decoder_compiled_model,
      std::vector<NpuContextGroup>& context_groups,
      ::litert::CompiledModel& compiled_model_auxiliary,
      const InferenceContext& rope_inference_context,
      const InferenceContext& mask_inference_context,
      const InferenceContext& cache_update_inference_context,
      MaskUpdateMethod mask_update_method = MaskUpdateMethod::kModel,
      KVCacheUpdateMethod cache_update_method = KVCacheUpdateMethod::kModel);

  // Runs a 'warmup' inference of the drafter model and its RoPE/mask builders
  // for the first text decoder context group and leaves the drafter bound to
  // it. This is intended to be called before the first actual inference.
  static absl::Status WarmupDrafterInference(
      DrafterContext& drafter_context, DrafterAuxContext& drafter_aux_context,
      absl::Span<const NpuContextGroup> context_groups);

  // Returns true iff non-greedy sampling is enabled in `npu_config_` and
  // `sampler_params_` requests a non-greedy sampler.
  bool UseNonGreedySampling() const;

  // Samples a token from host float32 logits using the configured non-greedy
  // CPU sampler (`sampler_params_`) and the session's lent `random_state`.
  absl::StatusOr<int> SampleFromFloatLogits(
      const ::litert::TensorBuffer& float_logits,
      RandomState* absl_nullable random_state);

  // Clears all buffers in the provided 'buffers' map that belong to the KV
  // cache.
  absl::Status ClearKVCache(
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& buffers)
      const;

  // Allocates input and output buffers for the text decoder compiled model:
  // - text_decoder_{prefill,decode,verify}_input_buffers: Non-KV input tensor
  //   buffers (embeddings, attention masks, RoPE, sequence positions) that will
  //   later be shared with the outputs of auxiliary subgraphs (Embedder, Mask,
  //   RoPE).
  // - input_kv_cache_buffers: Persistent full KV cache input tensor buffers
  //   (K, V, and compressed KV) across all layers, shared across all phases and
  //   initialized via FillKVCacheBuffer.
  // - {prefill,decode,verify}_output_kv_cache_slice_buffers: The newly computed
  //   KV cache slice outputs generated by the text decoder, to be written into
  //   input_kv_cache_buffers during the KV cache update step.
  // - requested_context_size: The target sequence/context length used to resize
  //   dynamic input tensors (e.g. for dynamic shape models). If not set, no
  //   dynamic resizing is performed.
  static absl::StatusOr<int> AllocateTextDecoderBuffers(
      litert::Environment& env, const litert::Model* text_decoder_model,
      CompiledModel& text_decoder_compiled_model,
      const ResolvedPrefillSignatures& prefill_signatures,
      absl::string_view decode_signature, absl::string_view verify_signature,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          text_decoder_prefill_input_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          text_decoder_decode_input_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          text_decoder_verify_input_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          input_kv_cache_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          prefill_output_kv_cache_slice_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          decode_output_kv_cache_slice_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          verify_output_kv_cache_slice_buffers,
      absl::flat_hash_map<absl::string_view, HWQuantParams>& kv_quant_params,
      int64_t kv_cache_init_value,
      std::optional<int> requested_context_size = std::nullopt);

  LlmExecutorSettings executor_settings_;
  ::litert::Environment& env_;
  NpuGraphLayout layout_;
  NpuConfig npu_config_;
  NpuEmbedder main_embedder_;
  NpuRope main_rope_;
  NpuMask main_mask_;
  NpuKVCache main_cache_;

  LatencyStats latency_stats_;
  NpuAuxiliaryContext npu_auxiliary_context_;
  ::litert::CompiledModel text_decoder_compiled_model_;
  std::vector<NpuContextGroup> context_groups_;
  std::vector<int> sorted_supported_context_sizes_;
  int active_context_group_index_ = 0;
  SortedPrefillSignatureMap prefill_signature_map_;
  // The prefill-family signature names resolved for the prefill length the
  // model was compiled with.
  ResolvedPrefillSignatures prefill_signatures_;

  // MTP / Speculative Decoding members.
  SpeculativeDecodingType speculative_decoding_type_ =
      SpeculativeDecodingType::kNone;
  std::optional<DrafterContext> drafter_context_;
  std::optional<DrafterAuxContext> drafter_aux_context_;

  // The sampler parameters to use for internal sampling.
  proto::SamplerParameters sampler_params_;
  // Lazily initialized CPU sampler and scratch buffers for non-greedy sampling.
  std::unique_ptr<Sampler> sampler_;
  proto::SamplerParameters active_sampler_params_;
  std::optional<::litert::TensorBuffer> sampling_logits_buffer_;
  std::optional<::litert::TensorBuffer> sampled_ids_buffer_;

  // Internal timestep.
  int current_step_ = 0;

  // Per-tensor quantization parameters for the logits tensor of the 'decode'
  // signature.
  float per_tensor_logits_scale_;
  int32_t per_tensor_logits_zero_point_;

  // The processed tokens.  This is also used to store the pending input token
  // for next prefill or decode steps.
  litert::lm::ProcessedTokens processed_tokens_;

  // Tracks whether a decode step was run so we know how to update the
  // constraint state.
  bool ran_decode_ = false;

  // Set when `SetCurrentStep` rolled back more than one token after the ring
  // buffer KV cache wrapped around, until `RestoreContext(ProcessedContext)`
  // restored the ring buffer (or `RestoreContext(LlmContext)` the whole KV
  // cache). Prefill, decode, `SaveContext` and `CloneContext` fail while it is
  // set, since the ring buffer holds the entries of the rolled back steps. It
  // is not part of `LlmContext`, which is why `CloneContext` fails instead.
  // This checks that the caller (e.g. Conversation through `Session`) restores
  // the ring buffer after rolling back, instead of continuing with a KV cache
  // that silently does not match the processed tokens; see
  // `CheckRingBufferRestored` for how the other executors handle this.
  bool ring_buffer_restore_required_ = false;

  // Set when `UpdateRuntimeState` switched to another step, or it or
  // `RestoreContext(LlmContext)` restored the ring buffers from a copy taken
  // by `GetRuntimeState` at the current step: the token before the step was
  // the handler's pending input token when the copy was taken (after its last
  // prefill or decode), so the copy does not hold its ring buffer entry, and
  // the next prefill or decode processes it again, as the handler would have
  // without the switch (see `RollBackProcessedTokens`). This also splits the
  // handler's next prefill into the same chunks, with the same numerics.
  bool repend_token_before_current_step_ = false;

  // The step at which the ring buffers were last restored from a copy taken by
  // `GetRuntimeState`, until the next prefill or decode. The ring buffer
  // entries after it are those of the copy, not of the processed tokens after
  // it, so `SetCurrentStep` can't move the step forward past it (e.g. to reuse
  // the KV cache of processed tokens that match the next prefill).
  std::optional<int> ring_buffer_restored_step_;

  // Returns a FailedPrecondition error if `ring_buffer_restore_required_` is
  // set.
  absl::Status CheckRingBufferRestored() const;
  int64_t kv_cache_init_value_ = 0;

  // The text decoder model (owned by ModelResources, which outlives the
  // executor). Needed to re-allocate buffers when the dynamic KV cache grows.
  const litert::Model* text_decoder_model_ = nullptr;
  // LlmMetadata of the model (owned by ModelResources); may be null.
  const proto::LlmMetadata* llm_metadata_ = nullptr;
  // ExecutorMetadata of the model (owned by ModelResources); may be null.
  // Retained so that the model layout can be re-resolved when the dynamic KV
  // cache is re-allocated, using exactly the same inputs as `Create()`.
  const proto::ExecutorMetadata* executor_metadata_ = nullptr;
  // Whether the text decoder has a resizable (dynamic) KV cache.
  bool is_dynamic_model_ = false;
  // Dynamic models only: the number of tokens the KV cache is currently
  // allocated for. This is the physical capacity, as opposed to the logical
  // limit `executor_settings_.GetMaxNumTokens()`. Note that
  // `NpuContextGroup::context_size` stays 0 for dynamic models because it
  // selects context-size suffixed signature names, which dynamic models do not
  // have.
  int dynamic_kv_cache_capacity_ = 0;

  // The factory of the LiteRT options of the NPU model runs (see
  // SetRunOptions()), or empty to use the compile-time options.
  RunOptionsFactory run_options_factory_;

  absl::Mutex execution_mutex_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LITERT_NPU_COMPILED_MODEL_EXECUTOR_H_
