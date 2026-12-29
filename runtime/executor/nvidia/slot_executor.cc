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

#include "runtime/executor/nvidia/slot_executor.h"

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

SlotExecutor::SlotExecutor(std::shared_ptr<SlotPool> pool, int slot_id)
    : pool_(std::move(pool)), slot_id_(slot_id) {}

SlotExecutor::~SlotExecutor() {
  if (pool_ != nullptr) {
    pool_->ReleaseSlot(slot_id_);
  }
}

absl::Status SlotExecutor::Prefill(const ExecutorInputs& inputs) {
  ExecutorPrefillParams params;
  return Prefill(inputs, params);
}

absl::Status SlotExecutor::Prefill(const ExecutorInputs& inputs,
                                   const ExecutorPrefillParams& prefill_params) {
  return pool_->Prefill(slot_id_, inputs, prefill_params);
}

absl::StatusOr<std::vector<std::vector<int>>> SlotExecutor::Decode() {
  return Decode(ExecutorDecodeParams());
}

absl::StatusOr<std::vector<std::vector<int>>> SlotExecutor::Decode(
    const ExecutorDecodeParams& decode_params) {
  return pool_->Decode(slot_id_, decode_params);
}

absl::Status SlotExecutor::Decode(const ExecutorInputs& /*inputs*/,
                                  ::litert::TensorBuffer& /*output_logits*/) {
  return absl::UnimplementedError(
      "LITERT_NVIDIA_EXECUTOR_SLOTS: DecodeLogits / external sampler is not "
      "supported with continuous batching.");
}

absl::StatusOr<::litert::TensorBuffer> SlotExecutor::DecodeLogits(
    const ExecutorInputs& /*inputs*/) {
  return absl::UnimplementedError(
      "LITERT_NVIDIA_EXECUTOR_SLOTS: DecodeLogits / external sampler / text "
      "scoring is not supported with continuous batching.");
}

absl::StatusOr<LlmExecutorProperties> SlotExecutor::GetLlmExecutorProperties()
    const {
  return LlmExecutorProperties{.supports_draft_verification = false};
}

absl::StatusOr<DraftVerificationResult> SlotExecutor::VerifyDraft(
    absl::Span<const int> /*draft_token_ids*/,
    const ExecutorDecodeParams& /*decode_params*/) {
  return absl::UnimplementedError(
      "LITERT_NVIDIA_EXECUTOR_SLOTS: speculative decoding (MTP) / VerifyDraft "
      "is not supported with continuous batching.");
}

absl::string_view SlotExecutor::ExecutorBackendName() const {
  return pool_->backend_name();
}

absl::StatusOr<int> SlotExecutor::GetVocabSize() { return pool_->vocab_size(); }

absl::StatusOr<int> SlotExecutor::GetCurrentStep() const {
  return pool_->slot(slot_id_).context->runtime_state().current_step;
}

absl::Status SlotExecutor::SetCurrentStep(int current_step) {
  return pool_->SetCurrentStep(slot_id_, current_step);
}

absl::StatusOr<LlmExecutorSettings> SlotExecutor::GetExecutorSettings() const {
  return pool_->GetExecutorSettings();
}

absl::Status SlotExecutor::ValidateConfig(
    const LlmExecutorSettings& executor_settings) const {
  return ValidateSlotPoolExecutorSettings(executor_settings);
}

absl::Status SlotExecutor::UpdateExecutorSettings(
    const LlmExecutorSettings& executor_settings) {
  return pool_->UpdateExecutorSettings(slot_id_, executor_settings);
}

absl::StatusOr<RuntimeConfig> SlotExecutor::GetRuntimeConfig() const {
  return pool_->slot(slot_id_).context->runtime_config();
}

absl::Status SlotExecutor::UpdateRuntimeConfig(
    const RuntimeConfig& runtime_config) {
  return pool_->UpdateRuntimeConfig(slot_id_, runtime_config);
}

absl::StatusOr<RuntimeState> SlotExecutor::GetRuntimeState() const {
  return pool_->slot(slot_id_).context->runtime_state();
}

absl::Status SlotExecutor::UpdateRuntimeState(
    const RuntimeState& runtime_state) {
  return pool_->UpdateRuntimeState(slot_id_, runtime_state);
}

absl::StatusOr<const ProcessedTokens*> SlotExecutor::GetProcessedTokens()
    const {
  return &pool_->slot(slot_id_).context->processed_context().processed_tokens();
}

::litert::Environment* SlotExecutor::GetEnvironment() const {
  return &pool_->env();
}

absl::Status SlotExecutor::SetRunOptions(
    RunOptionsFactory run_options_factory) {
  return pool_->SetRunOptions(std::move(run_options_factory));
}

absl::Status SlotExecutor::FillVisionEmbeddings(
    const ExecutorVisionData& /*vision_input*/, int /*image_index*/) {
  return absl::UnimplementedError(
      "LITERT_NVIDIA_EXECUTOR_SLOTS: vision inputs are not supported with "
      "continuous batching.");
}

absl::Status SlotExecutor::Reset() { return pool_->Reset(slot_id_); }

absl::StatusOr<std::unique_ptr<LlmContext>> SlotExecutor::CreateNewContext(
    std::optional<uint32_t> lora_id, RuntimeConfig runtime_config) const {
  return pool_->CreateNewContext(lora_id, std::move(runtime_config));
}

absl::StatusOr<std::unique_ptr<LlmContext>> SlotExecutor::CloneContext() const {
  return pool_->CloneContext(slot_id_);
}

absl::Status SlotExecutor::RestoreContext(
    std::unique_ptr<LlmContext> context_data) {
  return pool_->RestoreContext(slot_id_, std::move(context_data));
}

absl::StatusOr<std::unique_ptr<ProcessedContext>> SlotExecutor::SaveContext()
    const {
  return pool_->SaveContext(slot_id_);
}

absl::Status SlotExecutor::RestoreContext(
    std::unique_ptr<ProcessedContext> processed_context) {
  return pool_->RestoreContext(slot_id_, std::move(processed_context));
}

absl::Status SlotExecutor::StartProfiling() { return pool_->StartProfiling(); }

absl::Status SlotExecutor::StopProfiling() { return pool_->StopProfiling(); }

absl::StatusOr<std::string> SlotExecutor::GetProfileSummary() {
  return pool_->GetProfileSummary();
}

std::optional<ExecutorStats> SlotExecutor::GetExecutorStats() const {
  const SlotPool::Slot& s = pool_->slot(slot_id_);
  ExecutorStats stats =
      SubtractExecutorStats(s.executor_stats, s.executor_stats_at_reset);
  if (stats.empty()) {
    return std::nullopt;
  }
  return stats;
}

void SlotExecutor::ResetExecutorStats() {
  SlotPool::Slot& s = pool_->slot(slot_id_);
  s.executor_stats_at_reset = s.executor_stats;
}

std::optional<ExecutorStats> SlotExecutor::GetCumulativeExecutorStats() const {
  return pool_->slot(slot_id_).executor_stats;
}

}  // namespace litert::lm::nvidia
