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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PREFILL_HOST_EXECUTOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PREFILL_HOST_EXECUTOR_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/nvidia/prefill_host.h"
#include "runtime/executor/run_options.h"
#include "runtime/util/litert_util.h"

namespace litert::lm::nvidia {

// The executor of a run without a speculative drafter that asks for
// `PrefillHostOptions`: the stock compiled model executor, with a
// `PrefillHost` on its prefill.
//
// Every call is forwarded to the stock executor unchanged. A `Prefill()` call
// is run as a turn of the `PrefillHost`, which also sees the inputs of the
// stock executor's model runs. Not thread-safe, like the stock executor.
class PrefillHostExecutor : public LlmExecutor {
 public:
  // Creates the executor around `inner`.
  //
  // `owned_env` is the LiteRT environment of `inner` if this executor is to
  // own it, or null if the caller keeps it alive. `prefill_host` is the one
  // created for `inner`, or null to only forward: then `inner` can be any
  // executor.
  //
  // Fails with FailedPrecondition if there is a `prefill_host` and `inner` is
  // not a stock compiled model executor.
  static absl::StatusOr<std::unique_ptr<PrefillHostExecutor>> Create(
      std::unique_ptr<OwnedEnvironment> owned_env,
      std::unique_ptr<LlmExecutor> inner,
      std::unique_ptr<PrefillHost> prefill_host);

  ~PrefillHostExecutor() override;

  absl::Status Prefill(const ExecutorInputs& inputs) override;
  absl::Status Prefill(const ExecutorInputs& inputs,
                       const ExecutorPrefillParams& prefill_params) override;

  absl::StatusOr<std::vector<std::vector<int>>> Decode() override {
    return inner_->Decode();
  }
  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      const ExecutorDecodeParams& decode_params) override {
    return inner_->Decode(decode_params);
  }
  absl::Status Decode(const ExecutorInputs& inputs,
                      ::litert::TensorBuffer& output_logits) override {
    return inner_->Decode(inputs, output_logits);
  }
  absl::StatusOr<::litert::TensorBuffer> DecodeLogits(
      const ExecutorInputs& inputs) override {
    return inner_->DecodeLogits(inputs);
  }

  absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
      const override {
    return inner_->GetLlmExecutorProperties();
  }
  absl::StatusOr<DraftVerificationResult> VerifyDraft(
      absl::Span<const int> draft_token_ids,
      const ExecutorDecodeParams& decode_params) override {
    return inner_->VerifyDraft(draft_token_ids, decode_params);
  }

  absl::string_view ExecutorBackendName() const override {
    return inner_->ExecutorBackendName();
  }
  absl::StatusOr<int> GetVocabSize() override { return inner_->GetVocabSize(); }
  absl::StatusOr<int> GetCurrentStep() const override {
    return inner_->GetCurrentStep();
  }
  absl::Status SetCurrentStep(int current_step) override {
    return inner_->SetCurrentStep(current_step);
  }

  absl::StatusOr<LlmExecutorSettings> GetExecutorSettings() const override {
    return inner_->GetExecutorSettings();
  }
  absl::Status ValidateConfig(
      const LlmExecutorSettings& executor_settings) const override {
    return inner_->ValidateConfig(executor_settings);
  }
  absl::Status UpdateExecutorSettings(
      const LlmExecutorSettings& executor_settings) override {
    return inner_->UpdateExecutorSettings(executor_settings);
  }

  absl::StatusOr<RuntimeConfig> GetRuntimeConfig() const override {
    return inner_->GetRuntimeConfig();
  }
  absl::Status UpdateRuntimeConfig(
      const RuntimeConfig& runtime_config) override {
    return inner_->UpdateRuntimeConfig(runtime_config);
  }
  absl::StatusOr<RuntimeState> GetRuntimeState() const override {
    return inner_->GetRuntimeState();
  }
  absl::Status UpdateRuntimeState(const RuntimeState& runtime_state) override {
    return inner_->UpdateRuntimeState(runtime_state);
  }
  absl::StatusOr<const ProcessedTokens*> GetProcessedTokens() const override {
    return inner_->GetProcessedTokens();
  }
  ::litert::Environment* GetEnvironment() const override {
    return inner_->GetEnvironment();
  }
  absl::Status SetRunOptions(RunOptionsFactory run_options_factory) override {
    return inner_->SetRunOptions(std::move(run_options_factory));
  }
  absl::Status FillVisionEmbeddings(const ExecutorVisionData& vision_input,
                                    int image_index) override {
    return inner_->FillVisionEmbeddings(vision_input, image_index);
  }
  absl::Status Reset() override { return inner_->Reset(); }

  absl::StatusOr<std::unique_ptr<LlmContext>> CreateNewContext(
      std::optional<uint32_t> lora_id,
      RuntimeConfig runtime_config) const override {
    return inner_->CreateNewContext(lora_id, std::move(runtime_config));
  }
  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext() const override {
    return inner_->CloneContext();
  }
  absl::Status RestoreContext(
      std::unique_ptr<LlmContext> context_data) override {
    return inner_->RestoreContext(std::move(context_data));
  }
  absl::StatusOr<std::unique_ptr<ProcessedContext>> SaveContext()
      const override {
    return inner_->SaveContext();
  }
  absl::Status RestoreContext(
      std::unique_ptr<ProcessedContext> processed_context) override {
    return inner_->RestoreContext(std::move(processed_context));
  }

  absl::Status StartProfiling() override { return inner_->StartProfiling(); }
  absl::Status StopProfiling() override { return inner_->StopProfiling(); }
  absl::StatusOr<std::string> GetProfileSummary() override {
    return inner_->GetProfileSummary();
  }

  std::optional<ExecutorStats> GetExecutorStats() const override {
    return inner_->GetExecutorStats();
  }
  // Also creates the stock executor's sampler, so that the first decode step
  // after it is timed like the others.
  void ResetExecutorStats() override;
  std::optional<ExecutorStats> GetCumulativeExecutorStats() const override {
    return inner_->GetCumulativeExecutorStats();
  }

 private:
  PrefillHostExecutor(std::unique_ptr<OwnedEnvironment> owned_env,
                      std::unique_ptr<LlmExecutor> inner,
                      LlmLiteRtCompiledModelExecutorBase* stock,
                      std::unique_ptr<PrefillHost> prefill_host);

  // The LiteRT environment of the stock executor, if this executor owns it.
  // Declared first: destroyed last.
  std::unique_ptr<OwnedEnvironment> owned_env_;

  // The executor that every call is forwarded to, and the same as a stock
  // executor if it is one.
  std::unique_ptr<LlmExecutor> inner_;
  LlmLiteRtCompiledModelExecutorBase* stock_;

  // Declared after the stock executor, which it refers to: destroyed before
  // it.
  std::unique_ptr<PrefillHost> prefill_host_;
};

// Creates the executor of a run that asks for `PrefillHostOptions` in its
// environment, for the model of `resources`: the stock compiled model
// executor for `executor_settings`, unchanged, in a LiteRT environment of its
// own, with the `PrefillHost` of those options. `resources` must outlive the
// executor.
absl::StatusOr<std::unique_ptr<LlmExecutor>> CreatePrefillHostExecutor(
    const LlmExecutorSettings& executor_settings, ModelResources& resources);

// As above, with `options` in place of those of the environment. With options
// that ask for nothing, the executor only forwards to the stock executor,
// which it creates as the engine creates it for a backend that no executor is
// registered for, and nothing is logged: that is the stock run.
absl::StatusOr<std::unique_ptr<LlmExecutor>> CreatePrefillHostExecutor(
    const LlmExecutorSettings& executor_settings, ModelResources& resources,
    const PrefillHostOptions& options);

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PREFILL_HOST_EXECUTOR_H_
