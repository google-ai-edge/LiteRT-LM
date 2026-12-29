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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_EXECUTOR_INTERNALS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_EXECUTOR_INTERNALS_H_

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/random_state.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"

namespace litert::lm::nvidia {

// The parts of the stock compiled model executor that NVIDIA-only executors
// (speculative drafters and continuous batching slots) work with, and that the
// stock executor keeps protected.
//
// This is the one place that names protected members of
// `LlmLiteRtCompiledModelExecutorBase`. The class is never instantiated: it
// derives from the stock executor only to be allowed to form pointers to its
// protected members, which the accessors below apply to any stock executor.
// If the stock executor renames or retypes one of them, this header stops
// compiling, and nothing else.
//
// The accessors return the executor's current objects. The executor replaces
// its context and its state when a context is restored, so callers fetch them
// on every use instead of keeping them.
class ExecutorInternals : public LlmLiteRtCompiledModelExecutorBase {
 public:
  using Executor = LlmLiteRtCompiledModelExecutorBase;

  ExecutorInternals() = delete;

  static CompiledModel& compiled_model(Executor& executor) {
    return *(executor.*&ExecutorInternals::compiled_model_);
  }

  // The KV cache state of the prefill and single-candidate decode steps.
  static StateInterface& state(Executor& executor) {
    return *(executor.*&ExecutorInternals::state_);
  }

  // Mutable handle to the KV cache state, for swapping a slot's state in and
  // out of a shared stock executor.
  static std::unique_ptr<StateInterface>& state_ptr(Executor& executor) {
    return executor.*&ExecutorInternals::state_;
  }

  static LlmContext& context(Executor& executor) {
    return *(executor.*&ExecutorInternals::llm_context_);
  }

  // Mutable handle to the executor's context, for swapping a slot's context in
  // and out of a shared stock executor.
  static std::unique_ptr<LlmContext>& context_ptr(Executor& executor) {
    return executor.*&ExecutorInternals::llm_context_;
  }

  // The settings the executor runs with, e.g. with its maximum number of
  // tokens clamped to the KV cache size.
  static const LlmExecutorSettings& executor_settings(
      const Executor& executor) {
    return executor.*&ExecutorInternals::executor_settings_;
  }

  // Null if the model has no embedding lookup.
  static EmbeddingLookupManager* absl_nullable embedding_lookup(
      Executor& executor) {
    return (executor.*&ExecutorInternals::embedding_lookup_).get();
  }

  // Null if the model has no per-layer embedding lookup.
  static EmbeddingLookupManager* absl_nullable per_layer_embedding_lookup(
      Executor& executor) {
    return (executor.*&ExecutorInternals::per_layer_embedding_lookup_).get();
  }

  // Null if the model file has no executor metadata.
  static const proto::ExecutorMetadata* absl_nullable executor_metadata(
      const Executor& executor) {
    return executor.*&ExecutorInternals::executor_metadata_;
  }

  // The statistics behind the executor's three statistics getters.
  static ExecutorStats& executor_stats(Executor& executor) {
    return executor.*&ExecutorInternals::executor_stats_;
  }

  // The names of the inputs and outputs of the decode signature by role.
  static const ModelSignatures& signatures(const Executor& executor) {
    return executor.*&ExecutorInternals::signatures_;
  }

  // The names of the inputs and outputs of the prefill signatures by role.
  static const ModelSignatures& prefill_signatures(const Executor& executor) {
    return executor.*&ExecutorInternals::prefill_signatures_;
  }

  // The same, to change a role: without the mask role the executor fills no
  // mask of a prefill signature (see fast_prefill_mask.h).
  static ModelSignatures& mutable_prefill_signatures(Executor& executor) {
    return executor.*&ExecutorInternals::prefill_signatures_;
  }

  // Whether the model computes in FP16, which decides the values that the
  // executor writes into a float mask.
  static bool use_fp16_precision(const Executor& executor) {
    return executor.*&ExecutorInternals::use_fp16_precision_;
  }

  // The factory of the run options of the executor's model runs. The executor
  // changes it in place (`SetRunOptions()`), so the pointer stays valid for
  // the executor's lifetime.
  static const RunOptionsFactory* run_options_factory(Executor& executor) {
    return &(executor.*&ExecutorInternals::run_options_factory_);
  }

  // A runner that starts verify passes like the executor's other model runs.
  static LlmLiteRtVerifier::PassRunner VerifyPassRunner(Executor& executor) {
    return (executor.*&ExecutorInternals::CreateVerifyPassRunner)();
  }

  // The sampler parameters that verify passes sample with: the session's.
  static proto::SamplerParameters VerifierSamplerParams(
      const Executor& executor) {
    return (executor.*&ExecutorInternals::GetVerifierSamplerParams)();
  }

  // Fails if a step without the session's random state would have to draw.
  static absl::Status CheckSessionRandomState(
      const Executor& executor, const RandomState* absl_nullable random_state,
      float lenience) {
    return (executor.*&ExecutorInternals::CheckRandomState)(random_state,
                                                            lenience);
  }

  // The pending token and its step.
  static absl::StatusOr<ProcessedTokens::StepAndToken> PendingToken(
      Executor& executor) {
    return (executor.*&ExecutorInternals::GetTokenToDecode)(ExecutorInputs());
  }

  // Whether the model uses the single-buffer KV cache parameter tensor.
  static bool gpu_optimized_single_buffer_cache(const Executor& executor) {
    return executor.*&ExecutorInternals::gpu_optimized_single_buffer_cache_;
  }

  // The logits activation data type observed when creating the executor.
  static std::optional<Executor::LogitsDataType> logits_data_type(
      const Executor& executor) {
    return executor.*&ExecutorInternals::logits_data_type_;
  }

  // Marks the pending token as processed.
  static absl::Status ConsumePendingToken(
      Executor& executor,
      const std::vector<std::shared_ptr<TokenData>>& token) {
    return (executor.*
            &ExecutorInternals::ConsumePendingOrAddProcessedToken)(token);
  }

  // Runs `signature` once through the stock executor with `input_buffers` and
  // `output_buffers` (including state buffers).
  static absl::Status RunSignature(
      Executor& executor, absl::string_view signature,
      absl::flat_hash_map<absl::string_view, TensorBuffer>& input_buffers,
      absl::flat_hash_map<absl::string_view, TensorBuffer>& output_buffers,
      bool async) {
    return (executor.*Access::kRunSignature)(signature, input_buffers,
                                             output_buffers, async);
  }

  // Writes `unprocessed_token` (token ID or embedding) into `input_buffer`.
  static absl::Status FillInputBufferWithToken(
      Executor& executor,
      const std::vector<std::shared_ptr<TokenData>>& unprocessed_token,
      TensorBuffer& input_buffer, bool is_per_layer_embedding = false,
      bool write_token_id = false) {
    return (executor.*Access::kFillInputBufferWithToken)(
        unprocessed_token, input_buffer, is_per_layer_embedding,
        write_token_id);
  }

  // Returns the first selected prefill signature key of the compiled model.
  static absl::StatusOr<std::string> GetPrefillSignatureKey(
      const Executor& executor) {
    return (executor.*Access::kGetPrefillSignatureKey)();
  }

 private:
  // Keeps the stock member names unshadowed so the public static methods above
  // can carry the same names as the protected methods they forward to.
  struct Access : public Executor {
    static constexpr auto kRunSignature = &Access::RunSignature;
    static constexpr auto kFillInputBufferWithToken =
        &Access::FillInputBufferWithToken;
    static constexpr auto kGetPrefillSignatureKey =
        &Access::GetPrefillSignatureKey;
  };
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_EXECUTOR_INTERNALS_H_
