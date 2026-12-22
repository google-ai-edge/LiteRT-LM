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

#include "runtime/framework/resource_management/resource_manager.h"

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/audio/audio_executor.h"
#include "runtime/executor/audio/audio_executor_settings.h"
#include "runtime/executor/audio_litert_compiled_model_executor.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/vision/vision_executor.h"
#include "runtime/executor/vision/vision_executor_settings.h"
#include "runtime/executor/vision_litert_compiled_model_executor.h"
#include "runtime/framework/resource_management/context_handler/context_handler.h"
#include "runtime/framework/resource_management/utils/movable_mutex_lock.h"
#include "runtime/framework/resource_management/utils/resource_manager_utils.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/logging.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {
namespace {

std::string GetScopedLoraKey(
    absl::string_view prefix,
    const std::shared_ptr<const ScopedFile>& scoped_file) {
  if (scoped_file == nullptr || !scoped_file->IsValid()) {
    return "";
  }
#if defined(_WIN32)
  BY_HANDLE_FILE_INFORMATION file_info;
  if (::GetFileInformationByHandle(scoped_file->file(), &file_info)) {
    return absl::StrCat(
        prefix, "vol:", file_info.dwVolumeSerialNumber,
        ":idx:", file_info.nFileIndexHigh, ":", file_info.nFileIndexLow,
        ":size:", file_info.nFileSizeHigh, ":", file_info.nFileSizeLow);
  }
#else
  struct stat st;
  if (fstat(scoped_file->file(), &st) == 0 && st.st_ino != 0) {
    return absl::StrCat(prefix, "dev:", st.st_dev, ":ino:", st.st_ino,
                        ":size:", st.st_size, ":mtime:", st.st_mtime);
  }
#endif
  return "";
}

// Saves the current processed context within the llm_executor to the previous
// handler's shared_processed_context, and link the current handler to an
// empty processed_context, which represents the current handler's processed
// context is already loaded in the llm_executor. Notice that the
// context_handler is assumed to be loaded in the llm_executor via the
// AcquireWithContext method, meaning the context_handler should not own any
// RuntimeState, RuntimeConfig and actual ProcessedContext within it, as they
// are all owned by the llm_executor at this point.
absl::Status SaveProcessedContextAndSeparateLoadedHandler(
    std::shared_ptr<ContextHandler> context_handler,
    std::shared_ptr<LlmExecutor> llm_executor) {
  RET_CHECK_EQ(
      context_handler->HasRuntimeConfig() ||
          context_handler->HasRuntimeState() ||
          context_handler->shared_processed_context()->HasProcessedContext(),
      false)
      << "The context_handler "
         "should not own any RuntimeState, RuntimeConfig and actual "
         "ProcessedContext within it, as they should all be owned by the "
         "llm_executor when calling "
         "SaveProcessedContextAndSeparateLoadedHandler.";
  ABSL_ASSIGN_OR_RETURN(auto llm_context, llm_executor->CloneContext());
  ABSL_ASSIGN_OR_RETURN(auto current_processed_context,
                        llm_context->RetrieveProcessedContext());
  ABSL_RETURN_IF_ERROR(
      context_handler->shared_processed_context()->SetProcessedContext(
          std::move(current_processed_context)));

  auto new_shared_processed_context =
      std::make_shared<ContextHandler::SharedProcessedContext>(nullptr);
  ABSL_RETURN_IF_ERROR(context_handler->UpdateSharedProcessedContext(
      new_shared_processed_context));
  return absl::OkStatus();
}

}  // namespace

class LockedVisionExecutor : public VisionExecutor {
 public:
  LockedVisionExecutor(std::shared_ptr<VisionExecutor> vision_executor,
                       MovableMutexLock lock)
      : vision_executor_(std::move(vision_executor)), lock_(std::move(lock)) {}

  absl::StatusOr<ExecutorVisionData> Encode(
      const TensorBuffer& input_image_tensor) override {
    return vision_executor_->Encode(input_image_tensor);
  }

  absl::StatusOr<ExecutorVisionData> Encode(
      const absl::flat_hash_map<std::string, TensorBuffer>& input_tensors)
      override {
    return vision_executor_->Encode(std::move(input_tensors));
  }

  absl::StatusOr<std::vector<int>> GetExpectedInputDimension() const override {
    return vision_executor_->GetExpectedInputDimension();
  }

  absl::StatusOr<VisionExecutorProperties> GetVisionExecutorProperties()
      const override {
    return vision_executor_->GetVisionExecutorProperties();
  }

  absl::Status SetRunOptions(RunOptionsFactory run_options_factory) override {
    return vision_executor_->SetRunOptions(std::move(run_options_factory));
  }

 private:
  std::shared_ptr<VisionExecutor> vision_executor_;
  // The mutex lock.
  MovableMutexLock lock_;
};

class LockedAudioExecutor : public AudioExecutor {
 public:
  LockedAudioExecutor(std::shared_ptr<AudioExecutor> audio_executor,
                      MovableMutexLock lock)
      : audio_executor_(std::move(audio_executor)), lock_(std::move(lock)) {}

  absl::StatusOr<ExecutorAudioData> Encode(
      const TensorBuffer& input_spectrogram_tensor) override {
    return audio_executor_->Encode(input_spectrogram_tensor);
  }

  absl::Status Reset() override { return audio_executor_->Reset(); }

  absl::StatusOr<ExecutorAudioData> Flush() override {
    return audio_executor_->Flush();
  }

  absl::StatusOr<AudioExecutorProperties> GetAudioExecutorProperties()
      const override {
    return audio_executor_->GetAudioExecutorProperties();
  }

  absl::StatusOr<std::unique_ptr<AudioContext>> CreateNewContext() override {
    return audio_executor_->CreateNewContext();
  }

  absl::StatusOr<std::unique_ptr<AudioContext>> CloneContext() override {
    return audio_executor_->CloneContext();
  }

  absl::StatusOr<std::unique_ptr<AudioContext>> CloneContext(
      const AudioContext& audio_context) override {
    return audio_executor_->CloneContext(audio_context);
  }

  absl::Status RestoreContext(
      std::unique_ptr<AudioContext> audio_context) override {
    return audio_executor_->RestoreContext(std::move(audio_context));
  }

  absl::Status LoadLoRA(uint32_t lora_id,
                        const ModelAssets& model_assets) override {
    return audio_executor_->LoadLoRA(lora_id, model_assets);
  }

  absl::Status UseLoRA(std::optional<uint32_t> lora_id) override {
    return audio_executor_->UseLoRA(lora_id);
  }

  absl::Status SetRunOptions(RunOptionsFactory run_options_factory) override {
    return audio_executor_->SetRunOptions(std::move(run_options_factory));
  }

 private:
  std::shared_ptr<AudioExecutor> audio_executor_;
  // The mutex lock.
  MovableMutexLock lock_;
};

// LockedLlmExecutor's behavior should be the same as LlmExecutor, but instead
// wraps the llm executor, the corresponding mutex lock, and some additional
// optimization logic before forwarding the request to the llm executor.
// The Optimization includes:
// 1(remove matching tokens): Update the input_ids and current_step by
// removing
//    the matching tokens from the processed tokens.
// 2(Copy on write): If the current handler is not the longest handler,
// retrieve
//    the processed_context for the previous handler, and update the current
//    handler's shared_processed_context.
// For more details, please refer to go/llm_resource_manager.
class LockedLlmExecutor : public LlmExecutor {
 public:
  // LockedLlmExecutor takes ownership of the mutex lock and holds the
  // shared_ptr to the executor.
  LockedLlmExecutor(std::shared_ptr<LlmExecutor> executor,
                    MovableMutexLock lock,
                    std::shared_ptr<ContextHandler> current_handler = nullptr)
      : current_handler_(current_handler),
        llm_executor_(std::move(executor)),
        lock_(std::move(lock)) {}

  absl::string_view ExecutorBackendName() const override {
    return llm_executor_->ExecutorBackendName();
  }

  absl::Status Prefill(const ExecutorInputs& inputs) override {
    return Prefill(inputs, ExecutorPrefillParams());
  }

  absl::Status Prefill(const ExecutorInputs& inputs,
                       const ExecutorPrefillParams& prefill_params) override {
    // If the executor is not acquired by any handler, forward the prefill
    // request to the executor directly.
    if (current_handler_ == nullptr) {
      return llm_executor_->Prefill(inputs, prefill_params);
    }
    // Check if the input token is 1 batch. Currently only support 1 batch per
    // prefill.
    ABSL_ASSIGN_OR_RETURN(auto token_ids, inputs.GetTextTokenIdsPtr());
    LITERT_ASSIGN_OR_RETURN(auto token_ids_tensor_type,
                            token_ids->TensorType());
    RET_CHECK_EQ(token_ids_tensor_type.Layout().Dimensions()[0], 1);
    if (token_ids_tensor_type.Layout().Dimensions()[1] == 0) {
      return absl::OkStatus();
    }
    ABSL_ASSIGN_OR_RETURN(int current_step, llm_executor_->GetCurrentStep());
    if (prefill_params.GetCurrentStep() != -1) {
      current_step = prefill_params.GetCurrentStep();
    }
    ABSL_ASSIGN_OR_RETURN(const ProcessedTokens* processed_tokens,
                          llm_executor_->GetProcessedTokens());
    // If the current_step is pointing at the step right after the last
    // processed token, call executor directly, no optimization for the
    // input can be done.
    if (processed_tokens->TokenCount() == current_step) {
      return llm_executor_->Prefill(inputs, prefill_params);
    }

    LITERT_ASSIGN_OR_RETURN(
        auto input_ids_vec,
        CopyFromTensorBuffer<int32_t>(*(*inputs.GetTextTokenIdsPtr())));

    // If the current_step is not pointing at the step right after the last
    // processed token, update the input_ids and current_step by removing
    // the matching tokens, and then call llm_executor_->Prefill with the
    // optimized inputs and time step.

    // See if GPU artisan ringbuffers are in use.
    bool uses_ringbuffers = false;
    auto llm_executor_settings = llm_executor_->GetExecutorSettings();
    if (llm_executor_settings.ok()) {
      if (llm_executor_settings->GetBackend() ==
          litert::lm::Backend::GPU_ARTISAN) {
        LITERT_ASSIGN_OR_RETURN(
            GpuArtisanConfig gpu_artisan_config,
            llm_executor_settings->GetBackendConfig<GpuArtisanConfig>());
        uses_ringbuffers = gpu_artisan_config.use_autosized_ringbuffers;
      } else if (llm_executor_settings->GetBackend() ==
                 litert::lm::Backend::NPU) {
        // The NPU executor may use a ring buffer KV cache (sliding window
        // layers). After it switched to a context handler that shares the
        // processed context of another one (`UpdateRuntimeState`), it holds
        // the handler's own ring buffers at its step, without the entries of
        // the processed tokens after it, so it can't move forward over them.
        // TODO: b/581158376 - Gate this on whether the NPU model uses ring
        // buffers so non-ring-buffer NPU models can still reuse matching
        // prefixes.
        uses_ringbuffers = true;
      }
    }
    // If the processed tokens size is larger than the current step, update
    // the input_ids and current_step by removing the matching tokens. This
    // must currently be skipped when GPU artisan ringbuffers are enabled.
    if (!uses_ringbuffers) {
      ABSL_RETURN_IF_ERROR(
          RemoveMatchingTokens(processed_tokens->GetCopyOfTokens()[0],
                               &input_ids_vec, &current_step));
    }
    // If the updated input_ids is empty, meaning all required prefill
    // tokens have been processed previously, just set the current step and
    // return.
    if (input_ids_vec.empty()) {
      ABSL_RETURN_IF_ERROR(llm_executor_->SetCurrentStep(current_step));
      return absl::OkStatus();
    }

    // TODO: b/409401231 - Add unit tests for the new_inputs creation.
    LITERT_ASSIGN_OR_RETURN(
        auto new_inputs_token_ids,
        CopyToTensorBuffer(absl::MakeConstSpan(input_ids_vec),
                           {1, static_cast<int>(input_ids_vec.size())}));
    std::optional<ExecutorVisionData> new_vision_data = std::nullopt;
    std::optional<ExecutorAudioData> new_audio_data = std::nullopt;
    if (inputs.GetVisionDataPtr().ok()) {
      LITERT_ASSIGN_OR_RETURN(new_vision_data,
                              (*inputs.GetVisionDataPtr())->Duplicate());
    }
    if (inputs.GetAudioDataPtr().ok()) {
      LITERT_ASSIGN_OR_RETURN(new_audio_data,
                              (*inputs.GetAudioDataPtr())->Duplicate());
    }
    auto new_inputs =
        ExecutorInputs(ExecutorTextData(std::move(new_inputs_token_ids)),
                       std::move(new_vision_data), std::move(new_audio_data));

    auto new_prefill_query_params = prefill_params;
    new_prefill_query_params.SetCurrentStep(current_step);
    // If the current_step is pointing at the step following the last
    // processed token after removing the matching tokens, call executor
    // directly.
    if (processed_tokens->TokenCount() == current_step) {
      ABSL_RETURN_IF_ERROR(llm_executor_->SetCurrentStep(current_step));
      return llm_executor_->Prefill(new_inputs, new_prefill_query_params);
    }
    // If the updated current_steps_ is still less than the processed tokens
    // size, meaning part of the processed tokens does not match the
    // input_ids.
    // Confirm if the current handler is the longest handler. If not,
    // cloning processed context is required to avoid modifying the
    // processed context of other handlers.
    ABSL_ASSIGN_OR_RETURN(
        int largest_time_step,
        current_handler_->shared_processed_context()->LongestHandlerTimeStep(
            *llm_executor_));
    if (largest_time_step != current_step) {
      // If the current handler is not the longest handler, retrieve the
      // processed_context for the previous handler, and update the current
      // handler's shared_processed_context.
      ABSL_RETURN_IF_ERROR(SaveProcessedContextAndSeparateLoadedHandler(
          current_handler_, llm_executor_));
    }
    // Update the current step since the new processed context (set above)
    // might not match the executor's current step, and the processed
    // context may need to be truncated.
    // TODO: b/418002952 - Consider setting the current step within Prefill
    // rather than relying on the caller.
    ABSL_RETURN_IF_ERROR(llm_executor_->SetCurrentStep(current_step));
    return llm_executor_->Prefill(new_inputs, new_prefill_query_params);
  }

  absl::StatusOr<std::vector<std::vector<int>>> Decode() override {
    return Decode(ExecutorDecodeParams());
  }

  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      const ExecutorDecodeParams& decode_params) override {
    ABSL_RETURN_IF_ERROR(MaybeTruncateProcessedTokens());
    return llm_executor_->Decode(decode_params);
  }

  absl::Status Decode(const ExecutorInputs& inputs,
                      TensorBuffer& output_logits) override {
    ABSL_RETURN_IF_ERROR(MaybeTruncateProcessedTokens());
    ABSL_ASSIGN_OR_RETURN(output_logits, llm_executor_->DecodeLogits(inputs));
    return absl::OkStatus();
  }

  absl::StatusOr<TensorBuffer> DecodeLogits(
      const ExecutorInputs& inputs) override {
    ABSL_RETURN_IF_ERROR(MaybeTruncateProcessedTokens());
    return llm_executor_->DecodeLogits(inputs);
  }

  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext() const override {
    return llm_executor_->CloneContext();
  }

  absl::Status RestoreContext(
      std::unique_ptr<LlmContext> llm_context) override {
    ABSL_RETURN_IF_ERROR(CopyContextIfShared());
    return llm_executor_->RestoreContext(std::move(llm_context));
  }

  absl::StatusOr<std::unique_ptr<ProcessedContext>> SaveContext()
      const override {
    return llm_executor_->SaveContext();
  }

  absl::Status RestoreContext(
      std::unique_ptr<ProcessedContext> processed_context) override {
    ABSL_RETURN_IF_ERROR(CopyContextIfShared());
    return llm_executor_->RestoreContext(std::move(processed_context));
  }

  absl::Status UpdateRuntimeConfig(
      const RuntimeConfig& runtime_config) override {
    return llm_executor_->UpdateRuntimeConfig(runtime_config);
  }

  absl::StatusOr<RuntimeConfig> GetRuntimeConfig() const override {
    return llm_executor_->GetRuntimeConfig();
  }

  absl::Status UpdateRuntimeState(const RuntimeState& runtime_state) override {
    return llm_executor_->UpdateRuntimeState(runtime_state);
  }

  absl::StatusOr<RuntimeState> GetRuntimeState() const override {
    return llm_executor_->GetRuntimeState();
  }

  absl::StatusOr<LlmExecutorSettings> GetExecutorSettings() const override {
    return llm_executor_->GetExecutorSettings();
  }

  absl::Status UpdateExecutorSettings(
      const LlmExecutorSettings& executor_settings) override {
    return llm_executor_->UpdateExecutorSettings(executor_settings);
  }

  absl::StatusOr<int> GetCurrentStep() const override {
    return llm_executor_->GetCurrentStep();
  }

  absl::Status SetCurrentStep(int new_step) override {
    ABSL_ASSIGN_OR_RETURN(int current_step, llm_executor_->GetCurrentStep());
    if (new_step < current_step) {
      // A rewind diverges from a shared context, so the handler gets its own
      // copy first. This does not depend on when the executor's rewind
      // changes the context.
      ABSL_RETURN_IF_ERROR(CopyContextIfShared());
    }
    return llm_executor_->SetCurrentStep(new_step);
  }

  absl::StatusOr<const ProcessedTokens*> GetProcessedTokens() const override {
    return llm_executor_->GetProcessedTokens();
  }

  absl::StatusOr<std::string> GetProfileSummary() override {
    return llm_executor_->GetProfileSummary();
  }

  std::optional<ExecutorStats> GetExecutorStats() const override {
    return llm_executor_->GetExecutorStats();
  }

  void ResetExecutorStats() override { llm_executor_->ResetExecutorStats(); }

  std::optional<ExecutorStats> GetCumulativeExecutorStats() const override {
    return llm_executor_->GetCumulativeExecutorStats();
  }

  absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
      const override {
    return llm_executor_->GetLlmExecutorProperties();
  }

  absl::StatusOr<DraftVerificationResult> VerifyDraft(
      absl::Span<const int> draft_token_ids,
      const ExecutorDecodeParams& decode_params) override {
    ABSL_RETURN_IF_ERROR(MaybeTruncateProcessedTokens());
    return llm_executor_->VerifyDraft(draft_token_ids, decode_params);
  }

  absl::Status Reset() override {
    ABSL_RETURN_IF_ERROR(CopyContextIfShared());
    return llm_executor_->Reset();
  }

  absl::StatusOr<int> GetVocabSize() override {
    return llm_executor_->GetVocabSize();
  }

  ::litert::Environment* GetEnvironment() const override {
    return llm_executor_->GetEnvironment();
  }

  absl::Status SetRunOptions(RunOptionsFactory run_options_factory) override {
    return llm_executor_->SetRunOptions(std::move(run_options_factory));
  }

 private:
  absl::Status MaybeTruncateProcessedTokens() {
    if (current_handler_ == nullptr) {
      return absl::OkStatus();
    }
    ABSL_ASSIGN_OR_RETURN(int current_step, llm_executor_->GetCurrentStep());
    ABSL_ASSIGN_OR_RETURN(const ProcessedTokens* processed_tokens,
                          llm_executor_->GetProcessedTokens());
    if (processed_tokens->TokenCount() == current_step) {
      return absl::OkStatus();
    }

    // Confirm if the current handler is the longest handler. If not,
    // cloning processed context is required to avoid modifying the
    // processed context of other handlers.
    ABSL_ASSIGN_OR_RETURN(
        int largest_time_step,
        current_handler_->shared_processed_context()->LongestHandlerTimeStep(
            *llm_executor_));
    if (largest_time_step != current_step) {
      // If the current handler is not the longest handler, retrieve the
      // processed_context for the previous handler, and update the current
      // handler's shared_processed_context.
      ABSL_RETURN_IF_ERROR(SaveProcessedContextAndSeparateLoadedHandler(
          current_handler_, llm_executor_));
    }
    // Update the current step since the new processed context (set above)
    // might not match the executor's current step, and the processed
    // context may need to be truncated.
    // TODO: b/418002952 - Consider setting the current step within Decode
    // rather than relying on the caller.
    return llm_executor_->SetCurrentStep(current_step);
  }

  // Enforces that handlers sharing a context never change it for each other.
  // Called before the current handler rewinds, resets or restores its context:
  // the other handlers keep the shared context as it is, and the current
  // handler goes on with its own copy.
  absl::Status CopyContextIfShared() {
    if (current_handler_ == nullptr ||
        !current_handler_->shared_processed_context()->HasMultipleHandlers()) {
      return absl::OkStatus();
    }
    return SaveProcessedContextAndSeparateLoadedHandler(current_handler_,
                                                        llm_executor_);
  }

  // The current context handler;
  std::shared_ptr<ContextHandler> current_handler_;

  // The executor.
  std::shared_ptr<LlmExecutor> llm_executor_;

  // The mutex lock.
  MovableMutexLock lock_;
};

ResourceManager::~ResourceManager() {
  {
    absl::MutexLock lock(vision_executor_mutex_);
    vision_executor_.reset();
  }
  {
    absl::MutexLock lock(audio_executor_mutex_);
    audio_executor_.reset();
  }
  {
    absl::MutexLock lock(executor_mutex_);
    llm_executor_.reset();
  }

  // Environment is only released after all the executors are destroyed.
  backup_litert_env_.reset();
}

ResourceManager::ResourceManager(
    ModelResources* absl_nullable model_resources,
    std::unique_ptr<LlmExecutor> llm_executor,
    std::unique_ptr<VisionExecutorSettings> vision_executor_settings,
    std::unique_ptr<AudioExecutorSettings> audio_executor_settings,
    LlmExecutorSettings llm_executor_settings,
    ::litert::Environment* absl_nullable litert_env,
    std::unique_ptr<AudioExecutor> audio_executor,
    std::unique_ptr<VisionExecutor> vision_executor)
    :  // dummy comment to prevent clang-format from moving the next line here
      llm_executor_(std::move(llm_executor)),
      vision_executor_(std::move(vision_executor)),
      vision_executor_settings_(std::move(vision_executor_settings)),
      audio_executor_(std::move(audio_executor)),
      audio_executor_settings_(std::move(audio_executor_settings)),
      litert_env_(litert_env),
      llm_executor_settings_(std::move(llm_executor_settings)) {
}

std::optional<uint32_t> ResourceManager::AssignLoraId(
    std::string lora_path, bool has_scoped_lora_file) {
  absl::MutexLock lock(lora_mutex_);
  return AssignLoraIdLocked(std::move(lora_path), has_scoped_lora_file);
}

std::optional<uint32_t> ResourceManager::AssignLoraIdLocked(
    std::string lora_path, bool has_scoped_lora_file) {
  if (lora_path.empty() && !has_scoped_lora_file) {
    return std::nullopt;
  }
  std::optional<uint32_t> lora_id;
  // If this session is using a new lora, assign a new unique lora id. Else,
  // assign the corresponding lora id according to the provided lora path in
  // the session config.
  if (!lora_path.empty()) {
    // Lora provided by both path and scoped file will use lora path as the
    // reference key if provided.
    if (lora_hash_to_id_.find(lora_path) == lora_hash_to_id_.end()) {
      // If the lora is new, assign the id.
      const uint32_t next_id = lora_hash_to_id_.size();
      lora_hash_to_id_[lora_path] = next_id;
    }
    lora_id = lora_hash_to_id_[lora_path];
  } else if (has_scoped_lora_file) {
    // Lora provided by scoped file but without lora path will be assumed to
    // be used only once. Assign a unique id for this session only.
    // TODO: b/346421150 - Extend support to map from scoped file to hash
    // key, for multiple same scoped file use case.
    const uint32_t next_id = lora_hash_to_id_.size();
    lora_id = next_id;
    lora_hash_to_id_[absl::StrCat("scoped_lora:", next_id)] = next_id;
  }
  return lora_id;
}

absl::Status ResourceManager::MaybeCreateLitertEnv() {
  if (litert_env_ != nullptr) {
    return absl::OkStatus();
  }
  std::vector<::litert::EnvironmentOptions::Option> env_options;
  if (auto severity = GetMinLogSeverity()) {
    env_options.push_back(::litert::EnvironmentOptions::Option{
        ::litert::EnvironmentOptions::Tag::kMinLoggerSeverity,
        ToLiteRtLogSeverityInt8(*severity)});
  }
  LITERT_ASSIGN_OR_RETURN(
      auto new_litert_env,
      litert::Environment::Create(::litert::EnvironmentOptions(env_options)));
  backup_litert_env_ =
      std::make_unique<litert::Environment>(std::move(new_litert_env));
  litert_env_ = backup_litert_env_.get();
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<ContextHandler>>
ResourceManager::CreateContextHandler(const SessionConfig& session_config) {
  std::optional<uint32_t> lora_id;
  if (session_config.GetScopedLoraFile() != nullptr) {
    absl::MutexLock lora_lock(lora_mutex_);
    const std::string lora_key =
        GetScopedLoraKey("scoped_lora:", session_config.GetScopedLoraFile());
    const bool lora_is_loaded =
        !lora_key.empty() && lora_hash_to_id_.contains(lora_key);
    const uint32_t candidate_lora_id = lora_is_loaded
                                           ? lora_hash_to_id_.at(lora_key)
                                           : lora_hash_to_id_.size();
    if (!lora_is_loaded) {
      ABSL_ASSIGN_OR_RETURN(
          ModelAssets model_assets,
          ModelAssets::Create(session_config.GetScopedLoraFile(),
                              /*model_path=*/""));
      return absl::InvalidArgumentError("Lora is not supported.");
    }
    lora_id = AssignLoraIdLocked(
        /*lora_path=*/lora_key,
        /*has_scoped_lora_file=*/true);
  }

  // Find the audio lora id.
  if (session_config.GetAudioScopedLoraFile() != nullptr) {
    ABSL_RETURN_IF_ERROR(TryLoadingAudioExecutor());
    absl::MutexLock lora_lock(lora_mutex_);
    ABSL_ASSIGN_OR_RETURN(auto audio_executor, AcquireAudioExecutor());
    const std::string audio_lora_key = GetScopedLoraKey(
        "scoped_audio_lora:", session_config.GetAudioScopedLoraFile());
    const bool audio_lora_is_loaded =
        !audio_lora_key.empty() && lora_hash_to_id_.contains(audio_lora_key);
    const uint32_t candidate_audio_lora_id =
        audio_lora_is_loaded ? lora_hash_to_id_.at(audio_lora_key)
                             : lora_hash_to_id_.size();
    if (!audio_lora_is_loaded) {
      ABSL_ASSIGN_OR_RETURN(
          ModelAssets lora_model_assets,
          ModelAssets::Create(session_config.GetAudioScopedLoraFile(),
                              /*model_path=*/""));
      ABSL_RETURN_IF_ERROR(
          audio_executor->LoadLoRA(candidate_audio_lora_id, lora_model_assets));
    }
    std::optional<uint32_t> audio_lora_id = AssignLoraIdLocked(
        /*lora_path=*/audio_lora_key,
        /*has_scoped_lora_file=*/true);
    ABSL_RETURN_IF_ERROR(audio_executor->UseLoRA(audio_lora_id.value()));
  }

  auto runtime_config = RuntimeConfig{
      .sampler_params = session_config.GetSamplerParams(),
      .output_heads = session_config.GetNumOutputCandidates(),
      // b/368348506 - Make tokens_per_decode configurable.
      .tokens_per_decode = 1,
  };

  std::unique_ptr<litert::lm::LlmContext> llm_context;
  {
    MovableMutexLock lock(&executor_mutex_);
    ABSL_ASSIGN_OR_RETURN(llm_context,
                          llm_executor_->CreateNewContext(
                              std::move(lora_id), std::move(runtime_config)));
  }
  std::unique_ptr<AudioContext> audio_context;
  if (session_config.AudioModalityEnabled()) {
    ABSL_RETURN_IF_ERROR(TryLoadingAudioExecutor());
    ABSL_ASSIGN_OR_RETURN(auto audio_executor, AcquireAudioExecutor());
    if (session_config.GetAudioScopedLoraFile() == nullptr) {
      auto use_lora_status = audio_executor->UseLoRA(std::nullopt);
      if (!use_lora_status.ok() && !absl::IsUnimplemented(use_lora_status)) {
        return use_lora_status;
      }
    }
    auto audio_executor_properties =
        audio_executor->GetAudioExecutorProperties();
    if (audio_executor_properties.ok()) {
      if (audio_executor_properties->is_streaming_model) {
        ABSL_ASSIGN_OR_RETURN(audio_context,
                              audio_executor->CreateNewContext());
      }
    } else if (!absl::IsUnimplemented(audio_executor_properties.status())) {
      return audio_executor_properties.status();
    }
  }
  return ContextHandler::Create(std::move(llm_context),
                                std::move(audio_context));
}

absl::StatusOr<std::unique_ptr<ContextHandler>>
ResourceManager::CloneContextHandler(
    std::shared_ptr<const ContextHandler> llm_context_handler) {
  RET_CHECK_NE(llm_context_handler, nullptr)
      << "The provided context handler should not be null.";

  MovableMutexLock lock(&executor_mutex_);

  RuntimeConfig runtime_config;
  RuntimeState runtime_state;

  // If the context handler has the runtime config and runtime state, use
  // them directly.
  if (llm_context_handler->HasRuntimeConfig() &&
      llm_context_handler->HasRuntimeState()) {
    ABSL_ASSIGN_OR_RETURN(runtime_config,
                          llm_context_handler->GetRuntimeConfig());
    ABSL_ASSIGN_OR_RETURN(runtime_state,
                          llm_context_handler->GetRuntimeState());
  } else {
    // Otherwise, assume the context handler is loaded by the manager to the
    // executor, and get the runtime config and runtime state from the
    // executor.
    RET_CHECK_EQ(current_handler_, llm_context_handler)
        << "The provided context handler does not have the runtime config "
           "and "
           "runtime state, assuming it is loaded by the manager, but the "
           "manager does not have the same handler.";
    ABSL_ASSIGN_OR_RETURN(runtime_config, llm_executor_->GetRuntimeConfig());
    ABSL_ASSIGN_OR_RETURN(runtime_state, llm_executor_->GetRuntimeState());
  }
  auto processed_context = llm_context_handler->shared_processed_context();

  std::unique_ptr<AudioContext> audio_context;
  if (llm_context_handler->HasAudioContext()) {
    ABSL_ASSIGN_OR_RETURN(auto audio_executor, AcquireAudioExecutor());
    if (llm_context_handler == current_handler_) {
      // The audio executor holds the live audio state of the currently loaded
      // context handler, so clone it directly from the executor instead of
      // from the (possibly stale) context stored in the handler.
      ABSL_ASSIGN_OR_RETURN(audio_context, audio_executor->CloneContext());
    } else {
      ABSL_ASSIGN_OR_RETURN(
          audio_context,
          audio_executor->CloneContext(llm_context_handler->GetAudioContext()));
    }
  }
  return ContextHandler::Bundle(
      processed_context, std::make_unique<RuntimeConfig>(runtime_config),
      std::make_unique<RuntimeState>(runtime_state), std::move(audio_context));
}

absl::StatusOr<std::unique_ptr<LlmExecutor>>
ResourceManager::AcquireExecutor() {
  MovableMutexLock lock(&executor_mutex_);

  if (llm_executor_ == nullptr) {
    return absl::InvalidArgumentError(
        "Llm executor should not be null, please do not delete the shared "
        "executor "
        "in ResourceManager at any time.");
  }

  return std::make_unique<LockedLlmExecutor>(llm_executor_, std::move(lock));
}

absl::StatusOr<std::unique_ptr<LlmExecutor>>
ResourceManager::AcquireExecutorWithContextHandler(
    std::shared_ptr<ContextHandler> new_context_handler) {
  RET_CHECK_NE(new_context_handler, nullptr)
      << "The provided context handler should not be null.";

  MovableMutexLock lock(&executor_mutex_);
  RET_CHECK_NE(llm_executor_, nullptr) << "Llm executor should not be null, "
                                          "please do not delete the shared "
                                          "executor in ResourceManager at "
                                          "any time.";

  // If the new handler is the same as the current handler, return the
  // executor directly.
  if (new_context_handler == current_handler_) {
    return std::make_unique<LockedLlmExecutor>(llm_executor_, std::move(lock),
                                               current_handler_);
  }

  // A released handler needs no snapshot once the manager is its only
  // owner and no other handler shares its processed context.
  const bool discard_current_handler =
      current_handler_ != nullptr && current_handler_.use_count() == 1 &&
      current_handler_->shared_processed_context()->NumHandlers() == 1;

  // If both handler are sharing the same processed context, save the
  // runtime config and runtime state back to the current handler. Then
  // update the executor with the new handler.
  if (current_handler_ != nullptr &&
      new_context_handler->shared_processed_context() ==
          current_handler_->shared_processed_context()) {
    ABSL_ASSIGN_OR_RETURN(auto current_runtime_config,
                          llm_executor_->GetRuntimeConfig());
    ABSL_ASSIGN_OR_RETURN(auto current_runtime_state,
                          llm_executor_->GetRuntimeState());
    ABSL_RETURN_IF_ERROR(current_handler_->SetRuntimeConfig(
        std::make_unique<RuntimeConfig>(current_runtime_config)));
    ABSL_RETURN_IF_ERROR(current_handler_->SetRuntimeState(
        std::make_unique<RuntimeState>(current_runtime_state)));

    ABSL_ASSIGN_OR_RETURN(auto new_runtime_config,
                          new_context_handler->RetrieveRuntimeConfig());
    ABSL_ASSIGN_OR_RETURN(auto new_runtime_state,
                          new_context_handler->RetrieveRuntimeState());
    ABSL_RETURN_IF_ERROR(
        llm_executor_->UpdateRuntimeConfig(*new_runtime_config));
    ABSL_RETURN_IF_ERROR(llm_executor_->UpdateRuntimeState(*new_runtime_state));
  } else {
    // Save the outgoing context if it can still be used, then restore the
    // incoming context.
    if (current_handler_ != nullptr && !discard_current_handler) {
      ABSL_ASSIGN_OR_RETURN(auto current_llm_context,
                            llm_executor_->CloneContext());
      ABSL_ASSIGN_OR_RETURN(auto current_runtime_config,
                            current_llm_context->RetrieveRuntimeConfig());
      ABSL_ASSIGN_OR_RETURN(auto current_runtime_state,
                            current_llm_context->RetrieveRuntimeState());
      ABSL_ASSIGN_OR_RETURN(auto current_processed_context,
                            current_llm_context->RetrieveProcessedContext());

      ABSL_RETURN_IF_ERROR(current_handler_->SetRuntimeConfig(
          std::move(current_runtime_config)));
      ABSL_RETURN_IF_ERROR(
          current_handler_->SetRuntimeState(std::move(current_runtime_state)));
      ABSL_RETURN_IF_ERROR(
          current_handler_->shared_processed_context()->SetProcessedContext(
              std::move(current_processed_context)));
    }

    ABSL_ASSIGN_OR_RETURN(auto new_runtime_config,
                          new_context_handler->RetrieveRuntimeConfig());
    ABSL_ASSIGN_OR_RETURN(auto new_runtime_state,
                          new_context_handler->RetrieveRuntimeState());
    ABSL_ASSIGN_OR_RETURN(auto new_processed_context,
                          new_context_handler->shared_processed_context()
                              ->RetrieveProcessedContext());
    auto llm_context = std::make_unique<LlmContext>(
        std::move(new_processed_context), std::move(new_runtime_config),
        std::move(new_runtime_state));
    ABSL_RETURN_IF_ERROR(llm_executor_->RestoreContext(std::move(llm_context)));
  }

  // Save the outgoing audio context if its handler is still needed.
  if (current_handler_ != nullptr && !discard_current_handler &&
      current_handler_->HasAudioContext()) {
    ABSL_ASSIGN_OR_RETURN(auto audio_executor, AcquireAudioExecutor());
    ABSL_ASSIGN_OR_RETURN(auto current_audio_context,
                          audio_executor->CloneContext());
    ABSL_RETURN_IF_ERROR(
        current_handler_->SetAudioContext(std::move(current_audio_context)));
  }

  // If the new handler has an audio context, audio executor will restore
  // the audio context from the new handler.
  if (new_context_handler->HasAudioContext()) {
    ABSL_ASSIGN_OR_RETURN(auto audio_executor, AcquireAudioExecutor());
    ABSL_ASSIGN_OR_RETURN(
        auto audio_context_cloned,
        audio_executor->CloneContext(new_context_handler->GetAudioContext()));
    ABSL_RETURN_IF_ERROR(
        audio_executor->RestoreContext(std::move(audio_context_cloned)));
  }

  current_handler_ = new_context_handler;

  return std::make_unique<LockedLlmExecutor>(llm_executor_, std::move(lock),
                                             current_handler_);
}

absl::Status ResourceManager::TryLoadingVisionExecutor() {
  absl::MutexLock lock(vision_executor_mutex_);
  if (vision_executor_ != nullptr) {
    return absl::OkStatus();
  }
  if (!vision_executor_settings_) {
    return absl::InvalidArgumentError("Vision options should not be null.");
  }

  ABSL_RETURN_IF_ERROR(MaybeCreateLitertEnv());
  RET_CHECK_NE(litert_env_, nullptr);
  ABSL_ASSIGN_OR_RETURN(vision_executor_,
                        VisionLiteRtCompiledModelExecutor::Create(
                            *vision_executor_settings_, *litert_env_));
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<VisionExecutor>>
ResourceManager::AcquireVisionExecutor() {
  MovableMutexLock lock(&vision_executor_mutex_);
  if (vision_executor_ == nullptr) {
    return absl::InvalidArgumentError(
        "Vision executor should not be null, please TryLoadingVisionExecutor() "
        "first.");
  }
  return std::make_unique<LockedVisionExecutor>(vision_executor_,
                                                std::move(lock));
}

absl::Status ResourceManager::TryLoadingAudioExecutor() {
  bool is_llm_gpu_artisan = false;
  if (audio_executor_settings_ && audio_executor_settings_->GetBackend() ==
                                      litert::lm::Backend::GPU_ARTISAN) {
    RET_CHECK(llm_executor_settings_.has_value());
    is_llm_gpu_artisan =
        (llm_executor_settings_->GetBackend() == Backend::GPU_ARTISAN);
  }

  absl::MutexLock lock(audio_executor_mutex_);
  if (audio_executor_ != nullptr) {
    return absl::OkStatus();
  }
  if (!audio_executor_settings_) {
    return absl::InvalidArgumentError("Audio options should not be null.");
  }
  {
    ABSL_RETURN_IF_ERROR(MaybeCreateLitertEnv());
    RET_CHECK_NE(litert_env_, nullptr);
    ABSL_ASSIGN_OR_RETURN(audio_executor_,
                          litert::lm::AudioLiteRtCompiledModelExecutor::Create(
                              *audio_executor_settings_, *litert_env_));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<AudioExecutor>>
ResourceManager::AcquireAudioExecutor() {
  MovableMutexLock lock(&audio_executor_mutex_);
  if (audio_executor_ == nullptr) {
    return absl::InvalidArgumentError(
        "Audio executor should not be null, please TryLoadingAudioExecutor() "
        "first.");
  }
  return std::make_unique<LockedAudioExecutor>(audio_executor_,
                                               std::move(lock));
}

absl::StatusOr<std::unique_ptr<ResourceManager>> ResourceManager::Create(
    ModelResources* absl_nullable model_resources,
    std::unique_ptr<LlmExecutor> absl_nonnull llm_executor,
    std::unique_ptr<VisionExecutorSettings> absl_nullable
    vision_executor_settings,
    std::unique_ptr<litert::lm::AudioExecutorSettings> absl_nullable
    audio_executor_settings,
    ::litert::Environment* absl_nullable litert_env,
    std::unique_ptr<AudioExecutor> absl_nullable audio_executor,
    std::unique_ptr<VisionExecutor> absl_nullable vision_executor) {
  if (llm_executor == nullptr) {
    return absl::InvalidArgumentError("Llm executor is null.");
  }
  ABSL_ASSIGN_OR_RETURN(LlmExecutorSettings llm_executor_settings,
                        llm_executor->GetExecutorSettings());
  const bool warmup_vision_on_create =
      vision_executor == nullptr && vision_executor_settings != nullptr &&
      vision_executor_settings->GetWarmupOnCreate();
  auto llm_resource_manager = std::make_unique<ResourceManager>(
      model_resources, std::move(llm_executor),
      std::move(vision_executor_settings), std::move(audio_executor_settings),
      std::move(llm_executor_settings), litert_env, std::move(audio_executor),
      std::move(vision_executor));
  if (warmup_vision_on_create) {
    // The vision executor warms up inside its Create(), so load it eagerly
    // here to pay the warm-up cost at engine creation rather than at the
    // first image session. Failure is non-fatal: the first image session
    // retries the load lazily.
    if (absl::Status status = llm_resource_manager->TryLoadingVisionExecutor();
        !status.ok()) {
      ABSL_LOG(WARNING) << "Failed to load vision executor at creation, "
                           "will retry lazily: "
                        << status;
    }
  }
  return llm_resource_manager;
}

absl::StatusOr<AudioExecutorProperties>
ResourceManager::GetAudioExecutorProperties() {
  ABSL_RETURN_IF_ERROR(TryLoadingAudioExecutor());
  MovableMutexLock lock(&audio_executor_mutex_);
  return audio_executor_->GetAudioExecutorProperties();
}

absl::StatusOr<VisionExecutorProperties>
ResourceManager::GetVisionExecutorProperties() {
  ABSL_RETURN_IF_ERROR(TryLoadingVisionExecutor());
  absl::MutexLock lock(vision_executor_mutex_);
  return vision_executor_->GetVisionExecutorProperties();
}

void ResourceManager::ResetCurrentHandler() {
  ResetCurrentHandlerIf([] { return true; });
}

void ResourceManager::ResetCurrentHandlerIf(
    absl::FunctionRef<bool()> should_reset) {
  absl::MutexLock lock(executor_mutex_);
  if (!should_reset()) {
    return;
  }
  if (llm_executor_ != nullptr) {
    llm_executor_->Reset().IgnoreError();
  }
  current_handler_ = nullptr;
}

absl::Status ResourceManager::UpdateGpuEnableMetalResidencySet(
    bool enable_metal_residency_set) {
  ABSL_ASSIGN_OR_RETURN(auto executor, AcquireExecutor());
  ABSL_ASSIGN_OR_RETURN(auto executor_settings,
                        executor->GetExecutorSettings());
  auto advanced_settings =
      executor_settings.GetAdvancedSettings().value_or(AdvancedSettings());
  advanced_settings.gpu_enable_metal_residency_set = enable_metal_residency_set;
  executor_settings.SetAdvancedSettings(advanced_settings);
  return executor->UpdateExecutorSettings(executor_settings);
}

absl::Status ResourceManager::UpdateExecutorSettings(
    const LlmExecutorSettings& executor_settings) {
  ABSL_ASSIGN_OR_RETURN(auto executor, AcquireExecutor());
  return executor->UpdateExecutorSettings(executor_settings);
}

}  // namespace litert::lm
