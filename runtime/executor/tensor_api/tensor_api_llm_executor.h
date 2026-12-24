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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_TENSOR_API_TENSOR_API_LLM_EXECUTOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_TENSOR_API_TENSOR_API_LLM_EXECUTOR_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "tensor/models/common/tensor_api_decoder.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/proto/sampler_params.pb.h"

namespace litert::lm {

// Per-session context state saved and restored by `TensorApiLlmExecutor`: the
// token history (`ProcessedTokens`) of one conversation context and, right
// after `Prefill`, the cached [vocab_size] logits at the last prompt position.
// When `Decode` samples a token internally, it is appended directly to
// `processed_tokens_` (without using `ProcessedTokens` pending-token state) and
// `has_unrun_decoded_token_` records that its forward pass is deferred until
// the next `Decode` or `Prefill` call.
//
// Model sequence state (per-layer attention KV caches, Gated DeltaNet conv and
// recurrent states for Qwen 3.5, and short-convolution states for LFM 2) is not
// stored in `TensorApiProcessedContext` yet: it lives inside the active
// `TensorApiDecoder`'s `TextDecoderRuntime` / `RuntimeBackend` (host
// `SharedXnnpackState` buffers on XNNPACK CPU, or persistent device-resident
// `MlDriftDeviceState` tensors on OpenCL/Metal GPU). When switching or
// restoring a context, `TensorApiLlmExecutor` reconciles the decoder with
// `processed_tokens_` on the next step by keeping any shared token prefix and
// truncating or re-prefilling the remainder.
//
// TODO(b/577601974): Add per-layer state buffer snapshot/restore on
// `TensorApiDecoder` so `SaveContext`, `RestoreContext`, and `CloneContext`
// snapshot and restore KV-cache, conv, and recurrent buffers directly without
// token replay.
class TensorApiProcessedContext : public ProcessedContext {
 public:
  TensorApiProcessedContext() = default;
  TensorApiProcessedContext(const TensorApiProcessedContext&) = default;
  TensorApiProcessedContext& operator=(const TensorApiProcessedContext&) =
      default;
  ~TensorApiProcessedContext() override = default;

  std::optional<uint32_t> lora_id() const override { return lora_id_; }
  void set_lora_id(std::optional<uint32_t> lora_id) override {
    lora_id_ = lora_id;
  }
  ProcessedTokens& processed_tokens() override { return processed_tokens_; }
  const ProcessedTokens& processed_tokens() const { return processed_tokens_; }

  // The logits after the last processed token, [vocab_size]. Valid only when
  // `has_cached_logits()`.
  const std::vector<float>& cached_logits() const { return cached_logits_; }
  bool has_cached_logits() const { return has_cached_logits_; }
  void SetCachedLogits(std::vector<float> logits) {
    cached_logits_ = std::move(logits);
    has_cached_logits_ = true;
    cached_next_token_.reset();
    cached_top_k_.reset();
    has_unrun_decoded_token_ = false;
  }
  // The greedy argmax token after the last processed token when `Prefill` ran
  // with on-device argmax (`AppendNextTokenToDecoder`).
  std::optional<int> cached_next_token() const { return cached_next_token_; }
  void SetCachedNextToken(int token) {
    cached_next_token_ = token;
    cached_logits_.clear();
    has_cached_logits_ = false;
    cached_top_k_.reset();
    has_unrun_decoded_token_ = false;
  }
  // The top-k logits and token IDs after the last processed token when
  // `Prefill` ran with on-device top-k (`AppendTopKToDecoder`).
  const std::optional<::litert::tensor::models::common::TopKLogits>&
  cached_top_k() const {
    return cached_top_k_;
  }
  void SetCachedTopK(::litert::tensor::models::common::TopKLogits top_k) {
    cached_top_k_ = std::move(top_k);
    cached_logits_.clear();
    has_cached_logits_ = false;
    cached_next_token_.reset();
    has_unrun_decoded_token_ = false;
  }
  void ClearCachedLogits() {
    cached_logits_.clear();
    has_cached_logits_ = false;
    cached_next_token_.reset();
    cached_top_k_.reset();
  }

  // Whether `processed_tokens_` ends with a token sampled by internal `Decode`
  // whose forward pass through `decoder_` has not run yet.
  bool has_unrun_decoded_token() const { return has_unrun_decoded_token_; }
  void set_has_unrun_decoded_token(bool value) {
    has_unrun_decoded_token_ = value;
  }

 private:
  std::optional<uint32_t> lora_id_;
  ProcessedTokens processed_tokens_;
  std::vector<float> cached_logits_;
  bool has_cached_logits_ = false;
  std::optional<int> cached_next_token_;
  std::optional<::litert::tensor::models::common::TopKLogits> cached_top_k_;
  bool has_unrun_decoded_token_ = false;
};

// LlmExecutor that runs a LiteRT Tensor API text decoder: a model whose
// runtime is registered with the Tensor API `DecoderRegistry` (Qwen 3.5,
// LFM 2, ...), on CPU (XNNPACK) or GPU (ML Drift: Metal on Apple platforms,
// OpenCL elsewhere).
//
// Registered as the `tensor_api_cpu` and `tensor_api_gpu` executor backends,
// for Hugging Face model directories loaded by `ModelResourcesHfDir`,
// standalone `.gguf` files loaded by `TensorApiModelResources`, and
// `.litertlm` bundles loaded by `ModelResources` (currently Gemma 4). The
// executor samples (`Decode`): greedy sampling, the default, picks the token
// on the device when the backend can, so the logits stay there; other sampler
// parameters and constrained decoding sample on the CPU from the logits, with
// LiteRT-LM's sampler. `DecodeLogits` returns [1, 1, vocab_size] FP32 logits
// for callers that sample themselves.
// TODO(b/577601974): Expose device-backed `litert::TensorBuffer` logits from
// `TensorApiDecoder` so `TensorApiLlmExecutor` can use LiteRT-LM's GPU
// `Sampler` and GPU `ConstrainedDecoder` without copying logits to the host.
//
// Steps follow the LiteRT-LM executor protocol without `ProcessedTokens`
// pending input tokens:
//   - `Prefill` runs its prompt tokens (plus any prior unrun token sampled by
//     `Decode`), appends the prompt to `processed_tokens`, sets `current_step`
//     to `TokenCount()`, and caches the logits after the last prompt token,
//     which the first decode step consumes without re-running the decoder.
//   - Internal `Decode` appends each sampled token directly to
//     `processed_tokens` (`current_step == TokenCount()`) and runs its forward
//     pass on the following `Decode` or `Prefill` call.
//   - External `DecodeLogits` / `Decode(inputs, output_logits)` advances
//     `current_step` to `TokenCount() + 1` while waiting for the caller to
//     supply the externally sampled token on the next step.
//
// Model sequence state ownership (`KV cache` and hybrid recurrent state):
// `decoder_` (`TextDecoderRuntime` -> `RuntimeBackend`) owns the live sequence
// state buffers for a single active sequence—per-layer attention KV caches plus
// any hybrid recurrent/conv state (`SharedXnnpackState` on XNNPACK CPU;
// device-resident `MlDriftDeviceState` tensors on ML Drift OpenCL/Metal GPU).
// `decoder_tokens_` records the exact token prefix currently materialized in
// `decoder_`. Before each forward pass, `PrepareDecoder` reconciles `decoder_`
// with the active context's tokens:
//   - If `decoder_tokens_` is a prefix of the active context, only the new
//     suffix tokens are appended against the existing KV/recurrent state.
//   - On a rewind (`SetCurrentStep`) or context switch (`RestoreContext`), the
//     decoder keeps the longest common prefix and calls `decoder_->Truncate(k)`
//     in place when `DecoderInfo::supports_truncate` is true (attention-only
//     KV-cache models), or resets via `decoder_->Truncate(0)` and replays from
//     token 0 when `supports_truncate` is false (hybrid Gated DeltaNet /
//     short-convolution models whose recurrent state cannot be sliced back).
//   - `Reset()` eagerly calls `decoder_->Truncate(0)` to zero all KV-cache,
//     conv, and recurrent state buffers in the decoder runtime, and clears the
//     active context.
// TODO(b/577601974): Support direct KV-cache and recurrent state save/restore
// in `TensorApiProcessedContext` via `TensorApiDecoder` state snapshots.
class TensorApiLlmExecutor : public LlmExecutor {
 public:
  // An executor that runs `decoder`, which holds no tokens yet. Warm the
  // decoder up first to keep compilation out of the first requests.
  static absl::StatusOr<std::unique_ptr<TensorApiLlmExecutor>> Create(
      LlmExecutorSettings executor_settings,
      std::unique_ptr<::litert::tensor::models::common::TensorApiDecoder>
          decoder);

  // The factory of the `tensor_api_cpu` and `tensor_api_gpu` backends:
  // validates that `model_resources` (a `ModelResourcesHfDir`,
  // `TensorApiModelResources` for `.gguf`, or a `.litertlm` `ModelResources`
  // with `tf_lite_prefill_decode` and `llm_model_type`) resolves to a
  // `model_type` registered in `DecoderRegistry`, creates and warms up its
  // decoder on `hardware`, and returns an executor that runs it.
  static absl::StatusOr<std::unique_ptr<LlmExecutor>> CreateFromModelResources(
      const LlmExecutorSettings& executor_settings,
      ModelResources& model_resources,
      ::litert::tensor::models::common::DecoderHardware hardware);

  ~TensorApiLlmExecutor() override = default;

  absl::string_view ExecutorBackendName() const override {
    return "TensorApiExecutor";
  }

  absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
      const override {
    return LlmExecutorProperties{};
  }

  absl::Status Prefill(const ExecutorInputs& inputs) override;
  absl::Status Prefill(const ExecutorInputs& inputs,
                       const ExecutorPrefillParams& params) override;

  // Runs a decode step and samples the next token with the sampler parameters
  // of the runtime config (drawing from `decode_params.GetRandomState()` when
  // not greedy), under the constraint of `decode_params` if any.
  absl::StatusOr<std::vector<std::vector<int>>> Decode() override {
    return Decode(ExecutorDecodeParams());
  }
  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      const ExecutorDecodeParams& decode_params) override;
  absl::Status Decode(const ExecutorInputs& inputs,
                      ::litert::TensorBuffer& output_logits) override;
  absl::StatusOr<::litert::TensorBuffer> DecodeLogits(
      const ExecutorInputs& inputs) override;

  absl::StatusOr<int> GetVocabSize() override {
    return decoder_->info().vocab_size;
  }

  absl::StatusOr<LlmExecutorSettings> GetExecutorSettings() const override {
    return executor_settings_;
  }
  // Fails when the settings need more tokens than the decoder holds.
  absl::Status UpdateExecutorSettings(
      const LlmExecutorSettings& executor_settings) override;

  absl::StatusOr<int> GetCurrentStep() const override {
    return runtime_state_.current_step;
  }
  // Moves the current step to `new_step`, at most the number of processed
  // tokens. The processed tokens after it are dropped when the context next
  // runs.
  absl::Status SetCurrentStep(int new_step) override;

  absl::StatusOr<const ProcessedTokens*> GetProcessedTokens() const override {
    return &active_context_->processed_tokens();
  }

  // Resets the active context to step 0 and eagerly resets `decoder_`
  // (`Truncate(0)`), zeroing all KV-cache, conv, and recurrent state buffers.
  absl::Status Reset() override;

  absl::StatusOr<std::unique_ptr<LlmContext>> CreateNewContext(
      std::optional<uint32_t> lora_id,
      RuntimeConfig runtime_config) const override;
  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext() const override;
  absl::Status RestoreContext(std::unique_ptr<LlmContext> context) override;
  absl::StatusOr<std::unique_ptr<ProcessedContext>> SaveContext()
      const override;
  absl::Status RestoreContext(
      std::unique_ptr<ProcessedContext> processed_context) override;

  absl::StatusOr<RuntimeConfig> GetRuntimeConfig() const override {
    return runtime_config_;
  }
  absl::Status UpdateRuntimeConfig(
      const RuntimeConfig& runtime_config) override {
    runtime_config_ = runtime_config;
    return absl::OkStatus();
  }

  absl::StatusOr<RuntimeState> GetRuntimeState() const override {
    return runtime_state_;
  }
  absl::Status UpdateRuntimeState(const RuntimeState& runtime_state) override {
    runtime_state_ = runtime_state;
    return absl::OkStatus();
  }

  const ::litert::tensor::models::common::TensorApiDecoder& decoder() const {
    return *decoder_;
  }

 private:
  TensorApiLlmExecutor(
      LlmExecutorSettings executor_settings,
      std::unique_ptr<::litert::tensor::models::common::TensorApiDecoder>
          decoder,
      ::litert::TensorBuffer output_logits_buffer,
      ::litert::TensorBuffer sampled_ids_buffer);

  // Plan for a single decode step: either consumes the post-`Prefill` cached
  // output (`token_to_append == std::nullopt`) or runs a 1-token forward pass
  // appending `token_to_append` after `context_tokens`.
  struct DecodeStep {
    // Active context tokens preceding this decode step (excluding the last
    // processed token when `replaces_last_token` or
    // `already_in_processed_tokens` is true).
    std::vector<int> context_tokens;
    std::optional<int> token_to_append;
    bool replaces_last_token = false;
    bool already_in_processed_tokens = false;
  };

  // Returns the active context's processed tokens after rolling back any tokens
  // past `runtime_state_.current_step`.
  absl::StatusOr<std::vector<int>> ActiveContextTokens();

  // Resolves which decode step case applies for `input_token` (an explicit
  // caller token for `DecodeLogits`, or `std::nullopt` for internal `Decode`).
  absl::StatusOr<DecodeStep> PlanDecodeStep(std::optional<int> input_token);
  // Executes `step` (or reads cached post-`Prefill` logits) and writes the
  // resulting `[1, 1, vocab_size]` FP32 logits into `output_logits`.
  absl::Status RunDecodeStep(const DecodeStep& step,
                             ::litert::TensorBuffer& output_logits);
  // Commits `step` (and `sampled_token` when internal `Decode` sampled a new
  // token) to `active_context_` and updates `current_step`.
  absl::Status CommitDecodeStep(const DecodeStep& step,
                                std::optional<int> sampled_token);
  // Samples a token from `output_logits_buffer_` with `sampler_params`, with
  // the uniform drawn from the session's `random_state` (which only greedy
  // sampling can do without).
  absl::StatusOr<int> SampleFromLogits(
      const proto::SamplerParameters& sampler_params,
      RandomState* absl_nullable random_state);

  // Samples a token from device-computed top-k logits/tokens using
  // `sampler_params` and `random_state`.
  absl::StatusOr<int> SampleFromTopK(
      const ::litert::tensor::models::common::TopKLogits& top_k,
      const proto::SamplerParameters& sampler_params,
      RandomState* absl_nullable random_state);

  // Brings the decoder to the longest prefix of `context_tokens` that it can
  // keep, and returns the tokens to append after it: the rest of
  // `context_tokens`, then `tokens`.
  absl::StatusOr<std::vector<int>> PrepareDecoder(
      absl::Span<const int> context_tokens, absl::Span<const int> tokens);
  // Brings the decoder to `context_tokens` followed by `tokens` (not empty),
  // and returns the logits after the last token.
  absl::StatusOr<std::vector<float>> AppendToDecoder(
      absl::Span<const int> context_tokens, absl::Span<const int> tokens);
  // Like `AppendToDecoder`, but returns the greedy token after the last token.
  absl::StatusOr<int> AppendNextTokenToDecoder(
      absl::Span<const int> context_tokens, absl::Span<const int> tokens);
  // Like `AppendToDecoder`, but returns the top-`top_k` logits and token IDs
  // after the last token.
  absl::StatusOr<::litert::tensor::models::common::TopKLogits>
  AppendTopKToDecoder(absl::Span<const int> context_tokens,
                      absl::Span<const int> tokens, int top_k);

  // Forgets the decoder state, which a failed call may have left partially
  // updated.
  void DiscardDecoderState();

  LlmExecutorSettings executor_settings_;
  std::unique_ptr<::litert::tensor::models::common::TensorApiDecoder> decoder_;
  // The tokens the decoder holds, valid when `decoder_state_valid_`.
  std::vector<int> decoder_tokens_;
  bool decoder_state_valid_ = true;

  std::unique_ptr<TensorApiProcessedContext> active_context_;
  RuntimeConfig runtime_config_;
  RuntimeState runtime_state_;

  // Reused [1, 1, vocab_size] logits of `DecodeLogits` and of sampling on the
  // CPU.
  ::litert::TensorBuffer output_logits_buffer_;
  // Reused [1, 1] token of sampling on the CPU.
  ::litert::TensorBuffer sampled_ids_buffer_;
  // The CPU sampler of non-greedy sampling and its parameters.
  std::unique_ptr<Sampler> sampler_;
  proto::SamplerParameters sampler_params_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_TENSOR_API_TENSOR_API_LLM_EXECUTOR_H_
