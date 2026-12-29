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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SLOT_EXECUTOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SLOT_EXECUTOR_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/nvidia/slot_pool.h"
#include "runtime/executor/run_options.h"

namespace litert::lm::nvidia {

// An `LlmExecutor` handle representing one sequence slot in a shared
// `SlotPool`.
//
// Each `Engine` created under `LITERT_NVIDIA_EXECUTOR_SLOTS=N` owns one
// `SlotExecutor`. Non-decode operations (`Prefill`, context management,
// `Reset`, `SetCurrentStep`) swap this slot's `LlmContext` and `LitertState`
// into the pool's shared stock executor under `stock_mu_`. Plain `Decode`
// steps run slot-natively without `stock_mu_` and batch active slots together
// through the pool's `SlotStepRunner`.
//
// Releases its slot back to the pool upon destruction; the pool itself dies
// when the last `SlotExecutor` referencing it is destroyed.
class SlotExecutor : public LlmExecutor {
 public:
  SlotExecutor(std::shared_ptr<SlotPool> pool, int slot_id);
  ~SlotExecutor() override;

  SlotExecutor(const SlotExecutor&) = delete;
  SlotExecutor& operator=(const SlotExecutor&) = delete;

  int slot_id() const { return slot_id_; }
  const std::shared_ptr<SlotPool>& pool() const { return pool_; }

  using LlmExecutor::Decode;
  using LlmExecutor::Prefill;

  absl::Status Prefill(const ExecutorInputs& inputs) override;
  absl::Status Prefill(const ExecutorInputs& inputs,
                       const ExecutorPrefillParams& prefill_params) override;

  absl::StatusOr<std::vector<std::vector<int>>> Decode() override;
  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      const ExecutorDecodeParams& decode_params) override;
  absl::Status Decode(const ExecutorInputs& inputs,
                      ::litert::TensorBuffer& output_logits) override;
  absl::StatusOr<::litert::TensorBuffer> DecodeLogits(
      const ExecutorInputs& inputs) override;

  absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
      const override;
  absl::StatusOr<DraftVerificationResult> VerifyDraft(
      absl::Span<const int> draft_token_ids,
      const ExecutorDecodeParams& decode_params) override;

  absl::string_view ExecutorBackendName() const override;
  absl::StatusOr<int> GetVocabSize() override;
  absl::StatusOr<int> GetCurrentStep() const override;
  absl::Status SetCurrentStep(int current_step) override;

  absl::StatusOr<LlmExecutorSettings> GetExecutorSettings() const override;
  absl::Status ValidateConfig(
      const LlmExecutorSettings& executor_settings) const override;
  absl::Status UpdateExecutorSettings(
      const LlmExecutorSettings& executor_settings) override;

  absl::StatusOr<RuntimeConfig> GetRuntimeConfig() const override;
  absl::Status UpdateRuntimeConfig(
      const RuntimeConfig& runtime_config) override;
  absl::StatusOr<RuntimeState> GetRuntimeState() const override;
  absl::Status UpdateRuntimeState(const RuntimeState& runtime_state) override;
  absl::StatusOr<const ProcessedTokens*> GetProcessedTokens() const override;
  ::litert::Environment* GetEnvironment() const override;
  absl::Status SetRunOptions(RunOptionsFactory run_options_factory) override;
  absl::Status FillVisionEmbeddings(const ExecutorVisionData& vision_input,
                                    int image_index) override;
  absl::Status Reset() override;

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

  absl::Status StartProfiling() override;
  absl::Status StopProfiling() override;
  absl::StatusOr<std::string> GetProfileSummary() override;

  std::optional<ExecutorStats> GetExecutorStats() const override;
  void ResetExecutorStats() override;
  std::optional<ExecutorStats> GetCumulativeExecutorStats() const override;

 private:
  std::shared_ptr<SlotPool> pool_;
  int slot_id_;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SLOT_EXECUTOR_H_
