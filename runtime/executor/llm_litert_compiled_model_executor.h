// Copyright 2024 The ODML Authors.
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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LLM_LITERT_COMPILED_MODEL_EXECUTOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LLM_LITERT_COMPILED_MODEL_EXECUTOR_H_

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_profiler.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_mtp_drafter.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/llm_processed_context.h"
#include "runtime/executor/mtp_gating_policy.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/speculative_decoding_controller.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"

namespace litert::lm {

// Test-only access to the cached decode plan of an executor. Defined in
// llm_litert_compiled_model_executor_test.cc.
class CachedDecodePlanTestPeer;

// GPU executor that implements the shared functionalities for all GPU backends
// (OpenCl/WebGpu/Metal/etc.). Note that this class itself is not instantiable,
// since the Create() function is not implemented.
// TODO: b/361667248 - Add test for LlmTfLiteGpuExecutor.
class LlmLiteRtCompiledModelExecutorBase : public LlmExecutor {
 public:
  using LlmExecutor::Prefill;

  // Input APIs:
  // Basic API to trigger the "prefill" or "prefix" process.
  // Input is token ids with shape `[batch, sequence_length]`
  absl::Status Prefill(const ExecutorInputs& inputs) override {
    ExecutorPrefillParams params;
    return Prefill(inputs, params);
  };

  // Output APIs:
  // Basic API to trigger the "decode" process.
  absl::StatusOr<std::vector<std::vector<int>>> Decode() override;

  // Advanced API to allow customized query parameters.
  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      const ExecutorDecodeParams& decode_params) override;

  // Basic API to trigger the "decode" process but without sampling.
  // Input is token ids with shape `[batch, sequence_length]`
  // Output is logits with shape `[batch, sequence_length, vocab_size]`
  // Each successful call is recorded as a logits step in the executor stats.
  // TODO: b/355310550 - Shall we change the function naming here to not
  // overload Decode?
  absl::Status Decode(const ExecutorInputs& inputs,
                      TensorBuffer& output_logits) override;

  // Decodes one step and returns the logits without sampling. Each successful
  // call is recorded as a logits step in the executor stats.
  absl::StatusOr<TensorBuffer> DecodeLogits(
      const ExecutorInputs& inputs) override;

  absl::StatusOr<TensorBuffer> DecodeLogits(
      const ExecutorInputs& inputs, const ExecutorDecodeParams& decode_params);

  // State/context management APIs:
  absl::StatusOr<std::unique_ptr<LlmContext>> CreateNewContext(
      std::optional<uint32_t> lora_id,
      RuntimeConfig runtime_config) const override;

  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext() const override;

  absl::Status RestoreContext(
      std::unique_ptr<LlmContext> context_data) override;

  absl::StatusOr<std::unique_ptr<ProcessedContext>> SaveContext()
      const override;

  absl::Status RestoreContext(
      std::unique_ptr<ProcessedContext> processed_context) override;

  absl::string_view ExecutorBackendName() const override {
    return "LiteRT Compiled Model";
  }

  absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
      const override {
    return LlmExecutorProperties{};
  }

  // Gets the executor settings.
  absl::StatusOr<LlmExecutorSettings> GetExecutorSettings() const override {
    return executor_settings_;
  }

  // Update executor settings.
  absl::Status UpdateExecutorSettings(
      const LlmExecutorSettings& executor_settings) override;

  // Gets the current step of the executor.
  // Public API, the return value is the current step that user expects (e.g.
  // users prefill 100 tokens, then they expect the current step to be 100). It
  // is different from the internal current step.
  absl::StatusOr<int> GetCurrentStep() const override {
    return llm_context_->runtime_state().current_step;
  }

  // ------------Getter and setter APIs------------:
  // Gets the runtime configuration.
  absl::StatusOr<RuntimeConfig> GetRuntimeConfig() const override {
    return llm_context_->runtime_config();
  }

  // Updates the runtime configuration, keeping the session sampler and MTP
  // verifier in sync if already initialized.
  absl::Status UpdateRuntimeConfig(
      const RuntimeConfig& runtime_config) override;

  // Gets the runtime state.
  absl::StatusOr<RuntimeState> GetRuntimeState() const override {
    return llm_context_->runtime_state();
  }

  // Updates the runtime state. The resource manager calls this, instead of
  // `RestoreContext()`, to switch to a session that shares the processed
  // context of the current one (e.g. a clone of it).
  absl::Status UpdateRuntimeState(const RuntimeState& runtime_state) override;

  // Sets the current step of the executor.
  absl::Status SetCurrentStep(int new_step) override;

  absl::StatusOr<const ProcessedTokens*> GetProcessedTokens() const override {
    return &llm_context_->processed_context().processed_tokens();
  }

  // Resets all of the internal states.
  absl::Status Reset() override;

  absl::StatusOr<int> GetVocabSize() override;

  // Initializes the sampler.
  // `logits_data_type` is optional because the executor usually knows the
  // logits data type from initialization. If it is not provided, the executor
  // uses the internally stored `logits_data_type_`.
  absl::Status InitializeSampler(
      std::optional<ActivationDataType> logits_data_type = std::nullopt);

  // Updates the sampler's config.
  absl::Status UpdateSamplerConfig();

  // Profiling APIs.
  absl::Status StartProfiling() override;
  absl::Status StopProfiling() override;
  absl::StatusOr<std::string> GetProfileSummary() override;

  // Returns the accumulated executor statistics (e.g. MTP and plain decode
  // metrics and latencies) since creation or the last `ResetExecutorStats()`.
  std::optional<ExecutorStats> GetExecutorStats() const override {
    ExecutorStats stats =
        SubtractExecutorStats(executor_stats_, executor_stats_at_reset_);
    if (stats.empty()) {
      return std::nullopt;
    }
    return stats;
  }

  // Restarts `GetExecutorStats()` from empty statistics. Doesn't clear
  // `GetCumulativeExecutorStats()`.
  void ResetExecutorStats() override {
    executor_stats_at_reset_ = executor_stats_;
  }

  std::optional<ExecutorStats> GetCumulativeExecutorStats() const override {
    return executor_stats_;
  }

  using LogitsDataType = ActivationDataType;

  // For testing only: Returns whether the MTP drafter holds valid state for the
  // next speculative round.
  bool mtp_primed_for_testing() const { return mtp_primed_; }
  // For testing only: Overrides the primed state so that tests can check that
  // non-speculative steps invalidate it.
  void set_mtp_primed_for_testing(bool primed) { mtp_primed_ = primed; }

  // Returns the adaptive speculative decoding policy, or nullptr if no decode
  // step has used `SpeculativeDecodingMode::kAdaptive` gating yet.
  const MtpGatingPolicy* mtp_gating_policy_for_testing() const {
    return speculative_decoding_controller_.gating_policy();
  }

  const ProcessedTokens& processed_tokens_for_testing() const {
    return llm_context_->processed_context().processed_tokens();
  }

  // Callback signature for inspecting or modifying tensor buffers before or
  // after an individual computation graph (signature runner like "prefill_128"
  // or "decode") is executed.
  //
  // Parameters:
  // - signature_name: The name of the signature/subgraph being executed.
  // - current_step: The current step index in the inference execution.
  // - tensor_buffers: Map of input or output tensor buffers for the graph run
  // (mutable).
  using GraphRunCallback = absl::AnyInvocable<void(
      absl::string_view signature_name, int current_step,
      absl::flat_hash_map<absl::string_view, TensorBuffer>& tensor_buffers)>;

  void UpdatePreGraphRunCallback(GraphRunCallback callback) {
    pre_graph_run_callback_ = std::move(callback);
  }

  void UpdatePostGraphRunCallback(GraphRunCallback callback) {
    post_graph_run_callback_ = std::move(callback);
  }

  bool HasGraphRunCallbacks() const {
    return pre_graph_run_callback_ != nullptr ||
           post_graph_run_callback_ != nullptr;
  }

  ::litert::Environment* GetEnvironment() const override { return &env_; }

  // The options replace the default run options built from the executor
  // settings (see GetRunOptions()). They are also used by the MTP drafter.
  absl::Status SetRunOptions(RunOptionsFactory run_options_factory) override {
    run_options_factory_ = std::move(run_options_factory);
    return absl::OkStatus();
  }

 protected:
  LlmLiteRtCompiledModelExecutorBase(
      LlmExecutorSettings executor_settings, Environment& env,
      std::unique_ptr<CompiledModel> compiled_model,
      absl::flat_hash_map<absl::string_view, TensorBuffer> decode_input_buffers,
      absl::flat_hash_map<absl::string_view, TensorBuffer>
          decode_output_buffers,
      std::unique_ptr<StateInterface> state,
      std::unique_ptr<StateInterface> decode_state, ModelSignatures signatures,
      int output_batch_size, std::string weight_cache_path,
      std::unique_ptr<EmbeddingLookupManager> embedding_lookup,
      std::unique_ptr<EmbeddingLookupManager> per_layer_embedding_lookup,
      bool use_fp16_precision, std::optional<LogitsDataType> logits_data_type,
      const proto::ExecutorMetadata* executor_metadata = nullptr,
      GraphRunCallback pre_graph_run_callback = nullptr,
      GraphRunCallback post_graph_run_callback = nullptr,
      ModelResources* resources = nullptr)
      : executor_settings_(std::move(executor_settings)),
        env_(env),
        compiled_model_(std::move(compiled_model)),
        decode_input_buffers_(std::move(decode_input_buffers)),
        decode_output_buffers_(std::move(decode_output_buffers)),
        state_(std::move(state)),
        decode_state_(std::move(decode_state)),
        signatures_(signatures),
        prefill_signatures_(
            GetPrefillModelSignatures(compiled_model_.get(), signatures)),
        weight_cache_path_(std::move(weight_cache_path)),
        embedding_lookup_(std::move(embedding_lookup)),
        per_layer_embedding_lookup_(std::move(per_layer_embedding_lookup)),
        use_fp16_precision_(use_fp16_precision),
        logits_data_type_(logits_data_type),
        gpu_optimized_single_buffer_cache_(
            signatures_.input_int32_param.has_value()),
        executor_metadata_(executor_metadata),
        pre_graph_run_callback_(std::move(pre_graph_run_callback)),
        post_graph_run_callback_(std::move(post_graph_run_callback)),
        resources_(resources),
        // Steps that request no mode (sessions always do, see
        // `SessionConfig::MaybeUpdateAndValidate()`) follow the creation-time
        // configuration, even after a drafter is lazily loaded for another
        // session: the engine's mode if the drafter was loaded at creation,
        // plain decoding otherwise.
        speculative_decoding_controller_(
            executor_settings_.GetAdvancedSettings()
                .value_or(AdvancedSettings())
                .mtp_gating_config.value_or(MtpGatingConfig()),
            resources != nullptr
                ? executor_settings_.GetEffectiveSpeculativeDecodingMode()
                : SpeculativeDecodingMode::kOff) {
    auto processed_context = std::make_unique<LlmProcessedContext>(
        std::nullopt, nullptr, ProcessedTokens());
    auto runtime_config = std::make_unique<RuntimeConfig>();
    runtime_config->output_heads = output_batch_size;
    auto runtime_state = std::make_unique<RuntimeState>();
    llm_context_ = std::make_unique<LlmContext>(std::move(processed_context),
                                                std::move(runtime_config),
                                                std::move(runtime_state));
    if (executor_settings_.GetAdvancedSettings().has_value()) {
      gpu_enable_metal_residency_set_ =
          executor_settings_.GetAdvancedSettings()
              ->gpu_enable_metal_residency_set;
    }
  }

 protected:
  // Lazily initializes and loads the MTP drafter if it has not already been
  // loaded.
  absl::Status EnsureMtpDrafterLoaded();

  // Configures the MTP drafter's verifier sampler to match the session
  // sampler, or greedy if the session has no sampler parameters. No-op until
  // both the drafter and the session sampler exist.
  absl::Status MaybeUpdateVerifierSamplerConfig();

  // Returns the sampler parameters that verify passes sample with: the session
  // sampler's, so that the accepted tokens follow the session's distribution.
  proto::SamplerParameters GetVerifierSamplerParams() const;

  // Fails with FailedPrecondition if a call without the session's
  // `random_state` would have to draw: to sample (unless greedy), or for a
  // lenient acceptance test (`lenience` > 0). Checked before the call runs the
  // model.
  absl::Status CheckRandomState(const RandomState* absl_nullable random_state,
                                float lenience) const;

  // Attempts to create a compiled model for the MTP drafter.
  // Returns a unique_ptr to the compiled model if the resource is found, or
  // nullptr if the drafter model is optional and missing.
  static absl::StatusOr<std::unique_ptr<CompiledModel>>
  CreateMtpDrafterCompiledModel(ModelResources& resources, Environment& lrt_env,
                                Options& compilation_options);

  // Rolls back the processed tokens to the current step.
  absl::Status RollBackProcessedTokens();

  // Populates `token`'s embedding and per-layer embedding via `LookupPrefill`
  // when the model takes embeddings as input and `token`'s embeddings are
  // empty. Existing embeddings are kept. No-op for models that take token IDs.
  // Returns FailedPrecondition if an embedding is missing and the matching
  // lookup is null.
  absl::Status LookupPendingTokenEmbeddings(TokenData& token);

  // Swaps the input tensors before Sampling when the sampler handles input.
  // Current input_pos and mask tensors in decode_input_buffers_ are swapped
  // with decode_prev_input_pos_, decode_prev_mask_, and decode_prev_param_,
  // i.e. current ones become previous ones, and new current ones will be
  // calculated from the previous ones by the sampler.
  absl::Status SwapSamplerInputTensors();
  // Sets or resets the input tensors and inference function for the sampler.
  absl::Status SetSamplerInputHandling(bool reset);

  // Samples output logits and write to ids_tensor, with uniforms from the
  // session's `random_state` (see `DrawSampleLogitsUniforms()`).
  absl::Status SampleLogits(const TensorBuffer& logits,
                            TensorBuffer& ids_tensor,
                            RandomState* absl_nullable random_state);

  // Draws the uniforms of a `SampleLogits()` call from the session's
  // `random_state`, or returns zeros without advancing it for greedy
  // sampling. Fails with FailedPrecondition without a random state, unless
  // the sampling is greedy. The span is valid until the next call.
  absl::StatusOr<absl::Span<const float>> DrawSampleLogitsUniforms(
      RandomState* absl_nullable random_state);

  // Prefill internal implementation, for one prefill call to the Interpreter
  // with a certain length synchronously or asynchronously.
  absl::Status PrefillInternal(
      absl::string_view prefill_signature,
      absl::flat_hash_map<absl::string_view /*input_name*/, TensorBuffer>&
          prefill_input_buffers,
      absl::flat_hash_map<absl::string_view /*output_name*/, TensorBuffer>&
          prefill_output_buffers,
      absl::Span<const int> ids, bool async,
      const ExecutorInputs* inputs = nullptr,
      absl::Span<const MropePosition> mrope_positions = {});

  // Helper function of PrefillInternal to bind input/output tensors for prefill
  // and run prefill signature.
  absl::Status BindTensorsAndRunPrefill(
      absl::string_view prefill_signature,
      absl::flat_hash_map<absl::string_view /*input_name*/, TensorBuffer>&
          prefill_input_buffers,
      absl::flat_hash_map<absl::string_view /*output_name*/, TensorBuffer>&
          prefill_output_buffers,
      bool async);

  // Decode internal implementation. Uses the specified 'token' as the input
  // token and uses the specified 'step' as the current time step.  The
  // logits from the decode step are stored in the 'logits' output buffer of
  // the transformer model when this function returns absl::OkStatus().
  virtual absl::Status DecodeInternal(
      const std::vector<std::shared_ptr<TokenData>>& token,
      TensorBuffer& output_logits);

  // Implementation of `DecodeLogits()` that records no executor stats. Used
  // by `Decode(const ExecutorDecodeParams&)`, which times its own steps
  // (including sampling), so that a step is never counted twice.
  absl::StatusOr<TensorBuffer> DecodeLogitsImpl(
      const ExecutorInputs& inputs, const ExecutorDecodeParams& decode_params);

  // Helper function of DecodeInternal to bind input/output tensors for decode
  // and run decode signature.
  absl::Status BindTensorsAndRunDecode(TensorBuffer* output_logits);
  // Static version of BindTensorsAndRunDecode to be used as a callback for
  // sampler.
  static int BindTensorsAndRunDecodeStatic(void* arg);

  // Runs `signature` once with `input_buffers` and `output_buffers`, which
  // hold all the inputs and outputs of the run, including the KV cache, with
  // the run options, and calls the graph run callbacks before and after the
  // run. Every prefill, decode and verify pass of the model runs through here.
  absl::Status RunSignature(
      absl::string_view signature,
      absl::flat_hash_map<absl::string_view, TensorBuffer>& input_buffers,
      absl::flat_hash_map<absl::string_view, TensorBuffer>& output_buffers,
      bool async);

  // Returns a pass runner for the verifiers of the model (the draft
  // verifiers and the MTP drafter's) that starts their passes with
  // `RunSignature()`.
  LlmLiteRtVerifier::PassRunner CreateVerifyPassRunner();

  // Binds zero-initialized LoRA weight buffers (and a populated
  // lora_param_tensor channel range) in `signature_name` when no LoRA is
  // active.
  absl::Status BindZeroLoRABuffers(
      absl::string_view signature_name,
      absl::flat_hash_map<absl::string_view, TensorBuffer>& input_buffers);

  // Creates Prefill input buffers for a given signature.
  absl::Status CreatePrefillInputBuffers(
      absl::string_view prefill_signature, int sequence_length,
      int context_length,
      absl::flat_hash_map<absl::string_view, TensorBuffer>&
          prefill_input_buffers);

  // Creates Prefill output buffers for a given signature.
  absl::Status CreatePrefillOutputBuffers(
      absl::string_view prefill_signature, int sequence_length,
      absl::flat_hash_map<absl::string_view, TensorBuffer>&
          prefill_output_buffers);

  // Fills the input buffer from the unprocessed token. Writes the token ID
  // when `write_token_id` is true or the token has no embedding, e.g. for a
  // decode signature that takes tokens while the pending token still carries
  // the embedding looked up for an embeddings-input prefill.
  //
  // args:
  //   unprocessed_token: The per-batch unprocessed tokens to write into
  //     `input_buffer`.
  //   input_buffer: The target input tensor buffer to populate.
  //   is_per_layer_embedding: Whether to write the per-layer embedding instead
  //     of the token embedding when writing embeddings.
  //   write_token_id: Whether to write the token ID even if `unprocessed_token`
  //     already contains a pre-computed embedding.
  // returns:
  //   `absl::OkStatus()` on success, or an error status if `unprocessed_token`
  //   is empty or locking/writing `input_buffer` fails.
  absl::Status FillInputBufferWithToken(
      const std::vector<std::shared_ptr<TokenData>>& unprocessed_token,
      TensorBuffer& input_buffer, bool is_per_layer_embedding = false,
      bool write_token_id = false);

  // Prepares the first prefill step possibly after decode.
  // When output_batch_size_ > 1, It selects only one set of KV cache buffers.
  absl::Status PrepareFirstPrefillAfterDecode(int token_index_to_reduce);

  // Drops the executor state that belongs to the previous context, when
  // `RestoreContext()` or `UpdateRuntimeState()` switches to another one.
  absl::Status OnContextSwitch();

  // Prepares the first decode step.
  // When output_batch_size_ > 1, It broadcasts KV cache buffers to
  // output_batch_size_ times for the rest of the decode steps.
  // When output_batch_size_ == 1, It doesn't do anything.
  absl::Status PrepareFirstDecode();

  // Gets the token to decode. If there is id provided in the inputs, it will be
  // returned as the token to decode. Otherwise, the next unprocessed token will
  // be returned.
  absl::StatusOr<ProcessedTokens::StepAndToken> GetTokenToDecode(
      const ExecutorInputs& inputs);

  // Mark the pending token as processed if there is one, or adds the token as a
  // processed token.
  absl::Status ConsumePendingOrAddProcessedToken(
      const std::vector<std::shared_ptr<TokenData>>& token);

  // Gets the prefill signature key from the compiled model.
  absl::StatusOr<std::string> GetPrefillSignatureKey() const;

  // Returns the signatures of the first prefill signature of `compiled_model`,
  // or `decode_signatures` if `compiled_model` is null or has no prefill
  // signature.
  //
  // args:
  //   compiled_model: The compiled model, or null.
  //   decode_signatures: The signatures derived from the decode signature.
  // returns:
  //   The prefill signatures.
  static ModelSignatures GetPrefillModelSignatures(
      const CompiledModel* compiled_model,
      const ModelSignatures& decode_signatures);

  // Returns whether the decode signature takes token IDs and looks up their
  // embeddings in the graph, so that a GPU sampler can feed the sampled token
  // straight into the next decode step.
  //
  // returns:
  //   True if `signatures_.input_tokens` is non-empty and
  //   `signatures_.input_embeddings` is not present.
  bool DecodeTakesTokens() const;

  absl::StatusOr<litert::Profiler> GetProfiler() const;

  // Clones the KV cache state.
  absl::StatusOr<std::unique_ptr<StateInterface>> CloneState() const;

  absl::Status RestoreState(std::unique_ptr<StateInterface> state);

  // Clones the non-rewindable local sliding-window KV cache and recurrent
  // (linear/conv attention) state buffers.
  absl::StatusOr<std::unique_ptr<StateInterface>> CloneLocalOrRecurrentState()
      const;

  absl::Status RestoreLocalOrRecurrentState(
      std::unique_ptr<StateInterface> state);

  // Gets the LiteRT run options based on the current executor settings.
  litert::Options GetRunOptions() const;

  // The factory set with SetRunOptions(), or empty to use GetRunOptions(). The
  // MTP drafter refers to it.
  RunOptionsFactory run_options_factory_;

  LlmExecutorSettings executor_settings_;
  std::atomic<bool> gpu_enable_metal_residency_set_ = false;
  Environment& env_;
  std::unique_ptr<CompiledModel> compiled_model_;

  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_input_buffers_;
  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_output_buffers_;
  std::unique_ptr<StateInterface> state_;
  std::unique_ptr<StateInterface> decode_state_;

  // The signatures of the model, derived from the decode signature.
  ModelSignatures signatures_;

  // The signatures of the prefill signatures. They differ from `signatures_`
  // only when prefill and decode take different inputs, e.g. a model whose
  // prefill takes `embeddings` (so that multimodal embeddings can be
  // interleaved on the CPU) while decode takes `tokens` and looks up the
  // embedding in the graph.
  ModelSignatures prefill_signatures_;

  // The context of the executor, which contains
  // 1. The configuration settings.
  // 2. The internal states.
  // 3. The processed tokens.(e.g. KVCache)
  std::unique_ptr<LlmContext> llm_context_;

  // Whether the executor needs to prepare the kvcache buffers before execution.
  bool force_prepare_needed_ = false;

  // Sampler for internal sampling.
  std::unique_ptr<Sampler> sampler_;
  // The uniforms of the current `SampleLogits()` call.
  std::vector<float> sampling_uniforms_;
  int gpu_sampler_max_top_k_ = 0;
  bool sampler_handles_input_ = true;

  // Extra input tensors to swap for decode when sampler handles input tensors.
  TensorBuffer decode_prev_input_pos_;
  TensorBuffer decode_prev_mask_;
  TensorBuffer decode_prev_param_;

  // The path to the weight cache directory. Executor will take the ownership of
  // this path to maintain the path lifecycle.
  std::string weight_cache_path_;

  // The embedding lookup for the optional embedder model.
  std::unique_ptr<EmbeddingLookupManager> embedding_lookup_;

  // The embedding lookup for the optional per layer embedder model.
  std::unique_ptr<EmbeddingLookupManager> per_layer_embedding_lookup_;

  // Cached zero-initialized LoRA buffers per signature used when no LoRA is
  // active on a LoRA-capable model.
  absl::flat_hash_map<std::string,
                      absl::flat_hash_map<std::string, TensorBuffer>>
      zero_lora_buffers_by_signature_;

  // Whether to use FP16 precision for the calculation.
  bool use_fp16_precision_;

  // The logits data type of the model, used to determine the data type of the
  // logits tensor for gpu sampling.
  std::optional<LogitsDataType> logits_data_type_;

  // GPU optimized single buffer cache
  bool gpu_optimized_single_buffer_cache_ = false;

  // The MTP drafter model.
  std::unique_ptr<LlmLiteRtMtpDrafter> mtp_drafter_;

  // The executor metadata.
  const proto::ExecutorMetadata* executor_metadata_ = nullptr;

  // Callback invoked immediately before executing an individual computation
  // graph/subgraph (signature runner like "prefill_128" or "decode"). Allows
  // inspecting or modifying input buffers.
  GraphRunCallback pre_graph_run_callback_;

  // Callback invoked immediately after executing an individual computation
  // graph/subgraph (signature runner like "prefill_128" or "decode"). Allows
  // inspecting or dumping output buffers.
  GraphRunCallback post_graph_run_callback_;

  // Pointer to model resources for lazy loading of components (e.g. MTP
  // drafter).
  ModelResources* resources_ = nullptr;

  // Accumulated executor statistics across decode steps, since creation.
  ExecutorStats executor_stats_{.module_name = std::string(kLlmModuleName)};

  // `executor_stats_` at the last `ResetExecutorStats()`.
  ExecutorStats executor_stats_at_reset_{.module_name =
                                             std::string(kLlmModuleName)};

  // Whether the MTP drafter's internal state (the verifier activations of the
  // last verified token) is valid for the next speculative round. It is only
  // true right after a successful MTP round; any plain decode step, prefill,
  // state/context restore, step change or failed round invalidates it, and the
  // next MTP round then goes through the priming path.
  bool mtp_primed_ = false;

  // Pre-ordered signature input/output buffer vectors for single-head static
  // decode steps, avoiding per-step flat_hash_map allocations, TensorBuffer
  // duplications, and string-keyed signature lookups across all state tensors.
  struct CachedDecodePlan {
    const StateInterface* state = nullptr;
    size_t signature_index = 0;
    std::array<std::vector<TensorBuffer>, 2> inputs;
    std::array<std::vector<TensorBuffer>, 2> outputs;
    std::array<bool, 2> populated = {false, false};
    std::vector<std::pair<absl::string_view, const void*>> input_handles;
    std::vector<std::pair<absl::string_view, const void*>> output_handles;
  };
  std::optional<CachedDecodePlan> cached_decode_plan_;

  // The state for which building `cached_decode_plan_` failed, e.g. because the
  // decode signature has a tensor that nothing binds (the KV cache inputs that
  // `LitertState::AllocationPolicy::kGpuOptimizedInplace` leaves to the GPU
  // delegate). Decode steps with this state go straight to the generic binding
  // path instead of rebuilding, and failing, the plan on every token. It lives
  // outside the plan because the plan itself is dropped on every sampler input
  // swap. Only compared, never dereferenced; a stale value costs speed, never
  // correctness. Cleared by `InvalidateCachedDecodePlan()`.
  const StateInterface* decode_plan_unsupported_state_ = nullptr;

  // Number of attempts to build the cached decode plan for a state bank. Only
  // touched when a plan is built, never on the cached hit path. Read by tests.
  size_t cached_decode_plan_build_count_ = 0;

  // Drops the cached decode plan and forgets a remembered build failure. Must
  // be called whenever the state object bound by decode steps may be replaced:
  // the plan and the failure memo are keyed by its address, which a new state
  // may reuse.
  void InvalidateCachedDecodePlan() {
    cached_decode_plan_.reset();
    decode_plan_unsupported_state_ = nullptr;
  }

  // Reusable [1, 1] int32 output token buffer for single-head Decode() steps.
  std::optional<TensorBuffer> decode_output_tokens_;

  // Decides, for every decode step, whether to run an MTP round, according to
  // the requested `SpeculativeDecodingMode`.
  // Note: the executor, and hence the adaptive gating policy and its
  // estimates, is shared by all sessions using it. Guarded by the
  // ResourceManager executor lock (the executor is only ever driven through
  // `LockedLlmExecutor`).
  SpeculativeDecodingController speculative_decoding_controller_;

 private:
  // Tests read and drive the cached decode plan through this peer, which takes
  // the executor by reference (no test subclass, no downcast).
  friend class CachedDecodePlanTestPeer;

  // Initializes and fills global (and optional local) attention mask buffers
  // in `input_buffers` for `[start_timestep, start_timestep + steps)`, unless
  // causal host-mask filling can be skipped for the active GPU configuration.
  absl::Status PrepareAttentionMasks(
      absl::flat_hash_map<absl::string_view, TensorBuffer>& input_buffers,
      int start_timestep, int steps,
      RingBufferAttentionMaskMode local_mask_mode);
};

// The static executor for the prefill-decode compiled model.
// This variant is instantiated when the model is statically shaped.
class LlmLiteRtCompiledModelExecutorStatic
    : public LlmLiteRtCompiledModelExecutorBase {
 public:
  static absl::StatusOr<std::unique_ptr<LlmLiteRtCompiledModelExecutorStatic>>
  Create(LlmExecutorSettings executor_settings, Environment& lrt_env,
         ModelResources& resources);

  static absl::StatusOr<std::unique_ptr<LlmLiteRtCompiledModelExecutorStatic>>
  Create(LlmExecutorSettings executor_settings, Environment& lrt_env,
         std::unique_ptr<CompiledModel> compiled_model,
         ModelResources* resources = nullptr,
         std::unique_ptr<EmbeddingLookupManager> embedding_lookup = nullptr,
         std::unique_ptr<EmbeddingLookupManager> per_layer_embedding_lookup =
             nullptr,
         std::unique_ptr<CompiledModel> compiled_mtp_drafter_model = nullptr);

  using LlmLiteRtCompiledModelExecutorBase::Prefill;

  absl::Status Prefill(const ExecutorInputs& inputs,
                       const ExecutorPrefillParams& params) override;

  absl::Status UpdateExecutorSettings(
      const LlmExecutorSettings& executor_settings) override;

  absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
      const override;

  absl::StatusOr<DraftVerificationResult> VerifyDraft(
      absl::Span<const int> draft_token_ids,
      const ExecutorDecodeParams& decode_params) override;

 private:
  LlmLiteRtCompiledModelExecutorStatic(
      LlmExecutorSettings executor_settings, Environment& env,
      std::unique_ptr<CompiledModel> compiled_model,
      absl::flat_hash_map<absl::string_view, TensorBuffer> decode_input_buffers,
      absl::flat_hash_map<absl::string_view, TensorBuffer>
          decode_output_buffers,
      std::unique_ptr<StateInterface> state,
      std::unique_ptr<StateInterface> decode_state,
      SortedPrefillSignatureMap prefill_signature_map,
      ModelSignatures signatures, int output_batch_size,
      std::string weight_cache_path,
      std::unique_ptr<EmbeddingLookupManager> embedding_lookup = nullptr,
      std::unique_ptr<EmbeddingLookupManager> per_layer_embedding_lookup =
          nullptr,
      bool use_fp16_precision = true,
      std::optional<LogitsDataType> logits_data_type = LogitsDataType::FLOAT32,
      const proto::ExecutorMetadata* executor_metadata = nullptr,
      ModelResources* resources = nullptr)
      : LlmLiteRtCompiledModelExecutorBase(
            std::move(executor_settings), env, std::move(compiled_model),
            std::move(decode_input_buffers), std::move(decode_output_buffers),
            std::move(state), std::move(decode_state), signatures,
            output_batch_size, std::move(weight_cache_path),
            std::move(embedding_lookup), std::move(per_layer_embedding_lookup),
            use_fp16_precision, logits_data_type, executor_metadata,
            /*pre_graph_run_callback=*/nullptr,
            /*post_graph_run_callback=*/nullptr, resources),
        prefill_signature_map_(std::move(prefill_signature_map)) {}

  SortedPrefillSignatureMap prefill_signature_map_;

  // Verifies drafts with the model's verify signatures.
  std::unique_ptr<LlmLiteRtDraftVerifier> draft_verifier_;

  // Signature names are unique across all signatures in a model so it is safe
  // to refer to them by just their unique name.
  absl::flat_hash_map<
      std::string /*prefill_signature_name*/,
      absl::flat_hash_map<absl::string_view /*input_name*/, TensorBuffer>>
      prefill_input_buffers_;
  // Map of non-KV-cache prefill output buffers, keyed by prefill signature
  // name.
  absl::flat_hash_map<
      std::string /*prefill_signature_name*/,
      absl::flat_hash_map<absl::string_view /*output_name*/, TensorBuffer>>
      prefill_output_buffers_;
  std::optional<bool> do_prefill_sync_;
};

// The dynamic executor for the prefill-decode compiled model.
// This variant is instantiated when the model is dynamically shaped, in
// particular, input sequence length and KV cache size are dynamic.
class LlmLiteRtCompiledModelExecutorDynamic
    : public LlmLiteRtCompiledModelExecutorBase {
 public:
  static absl::StatusOr<std::unique_ptr<LlmLiteRtCompiledModelExecutorDynamic>>
  Create(LlmExecutorSettings executor_settings, Environment& lrt_env,
         ModelResources& resources);

  static absl::StatusOr<std::unique_ptr<LlmLiteRtCompiledModelExecutorDynamic>>
  Create(LlmExecutorSettings executor_settings, Environment& lrt_env,
         std::unique_ptr<CompiledModel> compiled_model,
         ModelResources* resources = nullptr,
         std::unique_ptr<EmbeddingLookupManager> embedding_lookup = nullptr,
         std::unique_ptr<EmbeddingLookupManager> per_layer_embedding_lookup =
             nullptr,
         std::unique_ptr<CompiledModel> compiled_mtp_drafter_model = nullptr);

  using LlmLiteRtCompiledModelExecutorBase::Prefill;

  absl::Status Prefill(const ExecutorInputs& inputs,
                       const ExecutorPrefillParams& params) override;

  absl::Status Reset() override;

 private:
  LlmLiteRtCompiledModelExecutorDynamic(
      LlmExecutorSettings executor_settings, Environment& env,
      std::unique_ptr<CompiledModel> compiled_model,
      absl::flat_hash_map<absl::string_view, TensorBuffer> decode_input_buffers,
      absl::flat_hash_map<absl::string_view, TensorBuffer>
          decode_output_buffers,
      std::unique_ptr<StateInterface> state, int prefill_chunk_size,
      int kv_increament_size, ModelSignatures signatures, int output_batch_size,
      std::string weight_cache_path,
      std::unique_ptr<EmbeddingLookupManager> embedding_lookup = nullptr,
      std::unique_ptr<EmbeddingLookupManager> per_layer_embedding_lookup =
          nullptr,
      bool use_fp16_precision = true,
      LogitsDataType logits_data_type = LogitsDataType::FLOAT32,
      const proto::ExecutorMetadata* executor_metadata = nullptr,
      ModelResources* resources = nullptr)
      : LlmLiteRtCompiledModelExecutorBase(
            std::move(executor_settings), env, std::move(compiled_model),
            std::move(decode_input_buffers), std::move(decode_output_buffers),
            std::move(state), /*decode_state=*/nullptr, signatures,
            output_batch_size, std::move(weight_cache_path),
            std::move(embedding_lookup), std::move(per_layer_embedding_lookup),
            use_fp16_precision, logits_data_type, executor_metadata,
            /*pre_graph_run_callback=*/nullptr,
            /*post_graph_run_callback=*/nullptr, resources),
        prefill_chunk_size_(prefill_chunk_size),
        kv_increament_size_(kv_increament_size) {}

  absl::Status PrefillInternal(
      absl::Span<int> ids, const ExecutorPrefillParams& params,
      absl::Span<const MropePosition> mrope_positions = {});

  // Extends the base class DecodeInternal to handle KV cache buffers.
  absl::Status DecodeInternal(
      const std::vector<std::shared_ptr<TokenData>>& token,
      TensorBuffer& output_logits) override;

  int prefill_chunk_size_;
  uint32_t kv_increament_size_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LLM_LITERT_COMPILED_MODEL_EXECUTOR_H_
