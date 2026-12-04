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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_MOCK_LLM_EXECUTOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_MOCK_LLM_EXECUTOR_H_

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/speculative_decoding_mode.h"

namespace litert::lm {

// Fake LLM executor for testing.
class FakeLlmExecutor : public LlmExecutor {
 public:
  struct DecodeLogitsOptions {
    float match_value = std::numeric_limits<float>::max();
    float mismatch_value = std::numeric_limits<float>::lowest();
    int end_token_id = -1;
    float mismatch_end_token_value = std::numeric_limits<float>::lowest();
  };

  // Creates a fake LLM executor with the given prefill and decode tokens.
  // - vocab_size: The vocabulary size of the LLM. It is used to determine the
  //   shape of the output logits TensorBuffer.
  // - prefill_tokens_set:The prefill tokens ([num_calls, num_tokens]) are the
  //   tokens that are expected to be passed in at each time. The Prefill
  //   function will only return OkStatus if the input tokens match the expected
  //   tokens.
  // - decode_tokens_set: The decode tokens ([num_calls, batch_size]) are the
  //   tokens that will be returned at each time the Decode function is called.
  // - batch_size: The batch size of the LLM. It is used to determine the shape
  //   of the output logits TensorBuffer.
  // - audio_embedding: The audio embedding ([num_calls, num_tokens,
  //   embedding_dim]) is the expected audio embedding that will be passed in
  //   at each time the Prefill function is called. The Prefill function will
  //   only return OkStatus if the input audio embedding matches the expected
  //   audio embedding.
  FakeLlmExecutor(int vocab_size,
                  const std::vector<std::vector<int>>& prefill_tokens_set,
                  const std::vector<std::vector<int>>& decode_tokens_set,
                  int batch_size = 1,
                  std::optional<std::vector<float>> projected_audio_embedding =
                      std::nullopt);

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

  // Returns the status set with `SetDraftVerificationSupport()`, or else the
  // default of `LlmExecutor`.
  absl::Status CheckDraftVerificationSupport() const override;

  // Verifies the draft against the decode tokens, which stand for the tokens
  // that the model predicts: accepts the longest prefix of the draft that the
  // next decode steps would return, then returns the decode token after it.
  // Stops early when the decode tokens run out. Like `Decode()`, advances a
  // constrained decoder by the processed tokens, but doesn't mask. Supports
  // batch size 1 only.
  absl::StatusOr<DraftVerificationResult> VerifyDraft(
      absl::Span<const int> draft_token_ids,
      const ExecutorDecodeParams& decode_params) override;

  absl::string_view ExecutorBackendName() const override {
    return "FakeLlmExecutorBackend";
  };

  absl::StatusOr<int> GetVocabSize() override { return vocab_size_; }

  ::litert::Environment* GetEnvironment() const override;

  absl::StatusOr<LlmExecutorSettings> GetExecutorSettings() const override {
    return executor_settings_;
  };
  absl::Status UpdateExecutorSettings(
      const LlmExecutorSettings& executor_settings) override {
    executor_settings_ = executor_settings;
    return absl::OkStatus();
  }
  absl::StatusOr<LlmExecutorSettings*> GetMutableExecutorSettings() {
    return &executor_settings_;
  };
  absl::StatusOr<int> GetCurrentStep() const override { return current_step_; }

  absl::StatusOr<std::unique_ptr<LlmContext>> CreateNewContext(
      std::optional<uint32_t> lora_id,
      RuntimeConfig runtime_config) const override {
    return std::make_unique<LlmContext>(
        nullptr, std::make_unique<RuntimeConfig>(std::move(runtime_config)),
        std::make_unique<RuntimeState>());
  };

  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext() const override {
    auto processed_context = std::make_unique<FakeProcessedContext>();
    processed_context->processed_tokens() = processed_tokens_;
    return std::make_unique<LlmContext>(
        std::move(processed_context), std::make_unique<RuntimeConfig>(),
        std::make_unique<RuntimeState>(
            RuntimeState{.current_step = current_step_}));
  }

  absl::Status RestoreContext(
      std::unique_ptr<LlmContext> llm_context) override {
    return absl::OkStatus();
  };

  class FakeProcessedContext : public ProcessedContext {
   public:
    std::optional<uint32_t> lora_id() const override { return lora_id_; }
    void set_lora_id(std::optional<uint32_t> lora_id) override {
      lora_id_ = lora_id;
    }
    ProcessedTokens& processed_tokens() override { return processed_tokens_; }

   private:
    std::optional<uint32_t> lora_id_;
    ProcessedTokens processed_tokens_;
  };

  absl::StatusOr<std::unique_ptr<ProcessedContext>> SaveContext()
      const override {
    return std::make_unique<FakeProcessedContext>();
  }

  absl::Status RestoreContext(
      std::unique_ptr<ProcessedContext> processed_context) override {
    if (dynamic_cast<FakeProcessedContext*>(processed_context.get()) ==
        nullptr) {
      return absl::InvalidArgumentError("Invalid processed context.");
    }
    return absl::OkStatus();
  }

  absl::StatusOr<const ProcessedTokens*> GetProcessedTokens() const override {
    return &processed_tokens_;
  }

  absl::Status SetCurrentStep(int current_step) override {
    current_step_ = current_step;
    if (current_step >= prefill_tokens_total_) {
      decode_times_ = current_step - prefill_tokens_total_;
    } else {
      decode_times_ = 0;
    }
    return absl::OkStatus();
  }

  absl::Status UpdateRuntimeConfig(
      const RuntimeConfig& runtime_config) override {
    return absl::OkStatus();
  }

  // Sets the status to be returned by the Prefill function.
  void SetPrefillStatus(const absl::Status& status) {
    prefill_status_ = status;
  }

  // Sets the status to be returned by the Decode function.
  void SetDecodeStatus(const absl::Status& status) { decode_status_ = status; }

  // Sets the delay before decoding. Useful for testing the cancellation
  // logic. The default value is 0, which means no delay.
  void SetDecodeDelay(absl::Duration delay) { decode_delay_ = delay; }

  // Sets the options for the DecodeIdsToLogits function.
  void SetDecodeLogitsOptions(const DecodeLogitsOptions& options) {
    decode_logits_options_ = options;
  }

  // Sets the status that `CheckDraftVerificationSupport()` returns, e.g. OK to
  // let the executor verify drafts.
  void SetDraftVerificationSupport(absl::Status status) {
    draft_verification_support_ = std::move(status);
  }

  // Returns the drafts that `VerifyDraft()` received.
  const std::vector<std::vector<int>>& verified_drafts() const {
    return verified_drafts_;
  }

  absl::Status Reset() override;

  // Returns the effective speculative decoding mode of the last
  // `Decode(const ExecutorDecodeParams&)` call.
  const SpeculativeDecodingConfig& last_decode_speculative_decoding_config()
      const {
    return last_decode_speculative_decoding_config_;
  }

 private:
  // Util function to try to sleep for the decode delay duration (if set). This
  // is used to simulate a long-running task.
  void TryDecodeDelay();

  int vocab_size_;
  std::vector<std::vector<int>> prefill_tokens_set_;
  std::vector<std::vector<int>> decode_tokens_set_;
  std::optional<std::vector<float>> projected_audio_embedding_set_;
  int batch_size_;

  // The number of times the Prefill function has been called.
  int prefill_times_;
  // The number of times the Decode function has been called.
  int decode_times_;

  // The executor settings.
  LlmExecutorSettings executor_settings_;

  // The current step of the executor.
  int current_step_;

  // The total number of prefill tokens processed.
  int prefill_tokens_total_ = 0;

  // The processed tokens of the executor.
  ProcessedTokens processed_tokens_;

  // The status to be returned by the Prefill function.
  absl::Status prefill_status_ = absl::OkStatus();
  // The status to be returned by the Decode function.
  absl::Status decode_status_ = absl::OkStatus();

  // The delay before decoding. Useful for testing the cancellation logic.
  // The default value is 0, which means no delay.
  absl::Duration decode_delay_;

  // The options for the DecodeIdsToLogits function.
  DecodeLogitsOptions decode_logits_options_;

  enum class LastOp {
    kNone,
    kPrefill,
    kDecode,
  };
  LastOp last_op_ = LastOp::kNone;

  SpeculativeDecodingConfig last_decode_speculative_decoding_config_;

  // The status that `CheckDraftVerificationSupport()` returns, if set.
  std::optional<absl::Status> draft_verification_support_;
  // The drafts that `VerifyDraft()` received.
  std::vector<std::vector<int>> verified_drafts_;

  mutable std::optional<::litert::Environment> env_;
};

class DiffusionLlmFakeLlmExecutor : public FakeLlmExecutor {
 public:
  using FakeLlmExecutor::FakeLlmExecutor;

  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      const ExecutorDecodeParams& decode_params) override;

  void SetMockDecodeDelay(absl::Duration delay) { mock_decode_delay_ = delay; }

  bool HasDecodeStarted() const { return decode_started_.load(); }
  void ResetDecodeStarted() { decode_started_.store(false); }

 private:
  absl::Duration mock_decode_delay_ = absl::ZeroDuration();
  std::atomic<bool> decode_started_ = false;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_MOCK_LLM_EXECUTOR_H_
