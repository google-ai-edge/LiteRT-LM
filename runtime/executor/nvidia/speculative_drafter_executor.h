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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_DRAFTER_EXECUTOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_DRAFTER_EXECUTOR_H_

#include <atomic>
#include <cstdint>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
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
#include "runtime/executor/nvidia/positional_drafter.h"
#include "runtime/executor/nvidia/prefill_host.h"
#include "runtime/executor/nvidia/speculative_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/state_digest.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/speculative_decoding_controller.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/util/litert_util.h"

namespace litert::lm::nvidia {

// An executor that decodes speculatively with a `SpeculativeDrafter`, around
// the stock compiled model executor of the base model.
//
// Every call is forwarded to the stock executor, which runs the prefill, the
// plain decode steps, the sampling and the context management unchanged. Only
// a decode step that speculates is run here: a round of the drafter, which
// drafts tokens and verifies them with the base model, in place of the stock
// executor's own drafter. The stock executor is created with speculative
// decoding off (`BaseExecutorSettings()`), so it never loads a drafter itself.
//
// A round is run the way the stock executor runs one with its own drafter:
// the same decision (`SpeculativeDecodingController`), the same fallback to a
// plain step at the end of the context, the same priming decode before the
// first round, the same token bookkeeping and statistics.
//
// Not thread-safe, like the stock executor.
class SpeculativeDrafterExecutor : public LlmExecutor {
 public:
  // Returns the settings to create the stock executor with for a caller that
  // asks for `caller_settings`: the same, with speculative decoding off and
  // with a sampler that does not start the next decode step by itself (a
  // round's verify pass has to come first).
  static LlmExecutorSettings BaseExecutorSettings(
      const LlmExecutorSettings& caller_settings);

  // Creates the executor around `inner`, which must be a stock compiled model
  // executor created with `BaseExecutorSettings(caller_settings)` (and with
  // what `kind.prepare_base_settings` changed), for the model of `resources`.
  // The drafter is created with `kind.create`, and copies buffers with
  // `copier`.
  //
  // `owned_env` is the LiteRT environment of `inner` if this executor is to
  // own it, or null if the caller keeps it alive. `resources` must outlive the
  // executor.
  //
  // `prefill_host` is the one created for `inner`, if the run asks for
  // `PrefillHostOptions`: the prefills of `inner` are then run as its turns,
  // and it sees the inputs of the model runs of `inner` first.
  //
  // Fails with FailedPrecondition if `inner` is not a stock compiled model
  // executor.
  static absl::StatusOr<std::unique_ptr<SpeculativeDrafterExecutor>> Create(
      std::unique_ptr<OwnedEnvironment> owned_env,
      std::unique_ptr<LlmExecutor> inner,
      std::unique_ptr<TensorBufferCopier> copier,
      const SpeculativeDrafterKind& kind, ModelResources& resources,
      const LlmExecutorSettings& caller_settings,
      std::unique_ptr<PrefillHost> prefill_host = nullptr);

  ~SpeculativeDrafterExecutor() override;

  using LlmExecutor::Decode;
  using LlmExecutor::Prefill;

  absl::Status Prefill(const ExecutorInputs& inputs) override;
  absl::Status Prefill(const ExecutorInputs& inputs,
                       const ExecutorPrefillParams& prefill_params) override;

  absl::StatusOr<std::vector<std::vector<int>>> Decode() override;
  // Runs a speculative round or a plain step, as the mode of `decode_params`
  // (or the mode the executor was created with) asks for. A round emits all
  // its tokens at once, so the step is a plain one where a round could emit
  // more tokens than the context has room for, or than
  // `decode_params.GetMaxNumTokensToEmit()`, if set, says the caller takes.
  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      const ExecutorDecodeParams& decode_params) override;
  absl::Status Decode(const ExecutorInputs& inputs,
                      ::litert::TensorBuffer& output_logits) override {
    primed_ = false;
    return inner_->Decode(inputs, output_logits);
  }
  absl::StatusOr<::litert::TensorBuffer> DecodeLogits(
      const ExecutorInputs& inputs) override {
    primed_ = false;
    return inner_->DecodeLogits(inputs);
  }

  absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
      const override {
    return inner_->GetLlmExecutorProperties();
  }
  absl::StatusOr<DraftVerificationResult> VerifyDraft(
      absl::Span<const int> draft_token_ids,
      const ExecutorDecodeParams& decode_params) override {
    primed_ = false;
    return inner_->VerifyDraft(draft_token_ids, decode_params);
  }

  absl::string_view ExecutorBackendName() const override {
    return inner_->ExecutorBackendName();
  }
  absl::StatusOr<int> GetVocabSize() override { return inner_->GetVocabSize(); }
  absl::StatusOr<int> GetCurrentStep() const override {
    return inner_->GetCurrentStep();
  }
  absl::Status SetCurrentStep(int current_step) override;

  // The stock executor's settings, with the caller's speculative decoding
  // configuration and sampler input handling in place of those of
  // `BaseExecutorSettings()`.
  absl::StatusOr<LlmExecutorSettings> GetExecutorSettings() const override;
  absl::Status ValidateConfig(
      const LlmExecutorSettings& executor_settings) const override;
  absl::Status UpdateExecutorSettings(
      const LlmExecutorSettings& executor_settings) override;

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
  absl::Status UpdateRuntimeState(const RuntimeState& runtime_state) override;
  absl::StatusOr<const ProcessedTokens*> GetProcessedTokens() const override {
    return inner_->GetProcessedTokens();
  }
  ::litert::Environment* GetEnvironment() const override {
    return inner_->GetEnvironment();
  }
  // The drafter runs with the stock executor's factory, which this changes in
  // place.
  absl::Status SetRunOptions(RunOptionsFactory run_options_factory) override {
    return inner_->SetRunOptions(std::move(run_options_factory));
  }
  absl::Status FillVisionEmbeddings(const ExecutorVisionData& vision_input,
                                    int image_index) override {
    return inner_->FillVisionEmbeddings(vision_input, image_index);
  }
  absl::Status Reset() override;

  absl::StatusOr<std::unique_ptr<LlmContext>> CreateNewContext(
      std::optional<uint32_t> lora_id,
      RuntimeConfig runtime_config) const override {
    return inner_->CreateNewContext(lora_id, std::move(runtime_config));
  }
  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext() const override {
    return inner_->CloneContext();
  }
  absl::Status RestoreContext(
      std::unique_ptr<LlmContext> context_data) override;
  absl::StatusOr<std::unique_ptr<ProcessedContext>> SaveContext()
      const override {
    return inner_->SaveContext();
  }
  absl::Status RestoreContext(
      std::unique_ptr<ProcessedContext> processed_context) override;

  absl::Status StartProfiling() override { return inner_->StartProfiling(); }
  absl::Status StopProfiling() override { return inner_->StopProfiling(); }
  absl::StatusOr<std::string> GetProfileSummary() override {
    return inner_->GetProfileSummary();
  }

  // The statistics are the stock executor's own, which the rounds are
  // accumulated into.
  std::optional<ExecutorStats> GetExecutorStats() const override {
    return inner_->GetExecutorStats();
  }
  // Also creates the stock executor's sampler, so that the first decode step
  // after it is timed like the others.
  void ResetExecutorStats() override;
  std::optional<ExecutorStats> GetCumulativeExecutorStats() const override {
    return inner_->GetCumulativeExecutorStats();
  }

  // Whether the drafter is primed for a round without a priming decode.
  bool primed_for_testing() const { return primed_; }

  const SpeculativeDecodingController& controller_for_testing() const {
    return controller_;
  }

  int64_t zero_draft_rounds_for_testing() const {
    return num_zero_draft_rounds_;
  }
  int64_t guard_plain_steps_for_testing() const {
    return num_guard_plain_steps_;
  }
  absl::Duration drafting_time_for_testing() const { return drafting_time_; }
  absl::Duration verify_time_for_testing() const { return verify_time_; }
  absl::Duration round_time_for_testing() const { return round_time_; }

  // What the decode calls did and how long they took, by kind of step. Logged
  // on destruction if `LITERT_NVIDIA_MTP_POLICY_STATS=1` or
  // `LITERT_NVIDIA_MTP_STATE_DIGEST=1` was set when the executor was created.
  struct StepStats {
    // The `Decode()` calls that decode a step, with or without success, and
    // the tokens that they returned.
    int64_t decode_calls = 0;
    absl::Duration decode_time;
    int64_t emitted_tokens = 0;
    // The plain decode steps that prime the drafter before a round, with the
    // drafter's `Prime()`.
    int64_t priming_steps = 0;
    absl::Duration priming_time;
    // The plain decode steps taken in place of a round without drafts, with
    // the drafter's `Prime()`.
    int64_t guard_plain_steps = 0;
    absl::Duration guard_plain_time;
    // The plain decode steps of the calls that do not speculate.
    int64_t plain_steps = 0;
    absl::Duration plain_time;
    // The rounds of the drafter.
    int64_t rounds = 0;
    absl::Duration round_time;
  };
  StepStats step_stats() const;
  // Whether `LITERT_NVIDIA_MTP_STATE_DIGEST=1` was set when the executor was
  // created, and the FNV-1a 64 digest of the token ids that `Decode()`
  // returned since, in their order; the digest of nothing without it.
  bool state_digest_enabled() const { return state_digest_; }
  uint64_t token_digest() const { return token_digest_.value(); }

 private:

  // The outputs of a model run of the stock executor, without its state:
  // duplicates of the buffers, by name.
  struct RunOutputs {
    // Owns the names that `buffers` refers to.
    std::list<std::string> names;
    absl::flat_hash_map<absl::string_view, TensorBuffer> buffers;
  };

  // A prefill pass of the stock executor.
  struct PrefillPass {
    // The position of the pass's first row.
    int first_position = 0;
    // The number of rows of the pass's signature.
    int width = 0;
    RunOutputs outputs;
  };

  SpeculativeDrafterExecutor(std::unique_ptr<OwnedEnvironment> owned_env,
                             std::unique_ptr<LlmExecutor> inner_owner,
                             LlmLiteRtCompiledModelExecutorBase* inner,
                             std::unique_ptr<TensorBufferCopier> copier,
                             const LlmExecutorSettings& caller_settings,
                             bool log_policy_stats, bool state_digest);

  // Remembers the caller's settings that `BaseExecutorSettings()` replaces.
  void KeepCallerSettings(const LlmExecutorSettings& caller_settings);

  // The graph run callbacks of the stock executor, which see the inputs of
  // every prefill, decode and verify pass before it starts, and its outputs
  // once it has started.
  void OnGraphRunStart(
      absl::string_view signature,
      absl::flat_hash_map<absl::string_view, TensorBuffer>& input_buffers);
  void OnGraphRunStarted(
      absl::string_view signature,
      absl::flat_hash_map<absl::string_view, TensorBuffer>& output_buffers);

  // Forgets what the drafter knows of the context: the next round primes it
  // again.
  void InvalidateDrafter();

  // Tells the drafter of the last prefill pass of a `Prefill()` call that
  // returned OK, if the rows of the pass are the tokens right before the
  // pending one. Other prefills go untold: the drafter is primed without them.
  absl::Status ObservePrefill();

  // Runs a plain decode step of the stock executor: `decode_params` with
  // speculative decoding off, emitting at most `max_num_tokens_to_emit` tokens
  // if set.
  absl::StatusOr<std::vector<std::vector<int>>> PlainStep(
      const ExecutorDecodeParams& decode_params,
      std::optional<int> max_num_tokens_to_emit = std::nullopt);

  // Runs one plain decode step with budget 1, captures its outputs, and primes
  // the drafter at the new pending step. Returns the emitted token.
  absl::StatusOr<int> PrimeWithPlainStep(
      const ExecutorDecodeParams& decode_params);

  // Runs a speculative round, after a priming decode unless `primed`. Returns
  // the tokens of the priming decode and of the round.
  absl::StatusOr<std::vector<std::vector<int>>> SpeculativeStep(
      const ExecutorDecodeParams& decode_params, bool primed, float lenience);

  // Decodes one step for `Decode()`, which times it.
  absl::StatusOr<std::vector<std::vector<int>>> DecodeStep(
      const ExecutorDecodeParams& decode_params);

  // The LiteRT environment of the stock executor, if this executor owns it.
  // Declared first: destroyed last.
  std::unique_ptr<OwnedEnvironment> owned_env_;

  // The stock executor of the base model.
  std::unique_ptr<LlmExecutor> inner_owner_;
  LlmLiteRtCompiledModelExecutorBase* inner_;

  // What the run's `PrefillHostOptions` ask of the stock executor's prefill,
  // or null. Declared after the stock executor, which it refers to.
  std::unique_ptr<PrefillHost> prefill_host_;

  // Copies between the buffers of the base model and of the drafter.
  std::unique_ptr<TensorBufferCopier> copier_;

  // The drafter. Declared after the stock executor and the copier, which it
  // refers to: destroyed before them.
  std::unique_ptr<SpeculativeDrafter> drafter_;

  // Optional positional capability of `drafter_`, discovered once at creation.
  const PositionalDrafter* positional_drafter_ = nullptr;

  // Decides, for every decode step, whether it speculates.
  SpeculativeDecodingController controller_;

  // The caller's settings that `BaseExecutorSettings()` replaces.
  SpeculativeDecodingConfig caller_speculative_decoding_config_;
  bool caller_sampler_handles_input_ = true;

  // Whether the drafter can run a round without a priming decode: only right
  // after a round.
  bool primed_ = false;

  // The serialized sampler parameters that the drafter's verifier has.
  std::optional<std::string> verifier_sampler_params_;

  // The prefill pass that is starting, without its outputs yet.
  std::optional<PrefillPass> starting_prefill_;

  // The last prefill pass of the `Prefill()` call in progress.
  std::optional<PrefillPass> last_prefill_;

  // Whether the outputs of the next decode pass are kept in `decode_outputs_`.
  bool keep_outputs_ = false;
  std::optional<RunOutputs> decode_outputs_;

  // Totals for the log line of the destructor.
  int64_t num_rounds_ = 0;
  int64_t num_zero_draft_rounds_ = 0;
  int64_t num_guard_plain_steps_ = 0;
  int64_t num_drafted_tokens_ = 0;
  int64_t num_accepted_tokens_ = 0;
  int64_t num_emitted_tokens_ = 0;
  int64_t num_plain_steps_ = 0;
  absl::Duration drafting_time_;
  absl::Duration verify_time_;
  absl::Duration round_time_;

  // Opt-ins read from the environment once, at creation.
  const bool log_policy_stats_;
  const bool state_digest_;

  // Totals for the log line of the opt-ins; the others of `StepStats` are
  // above.
  int64_t num_decode_calls_ = 0;
  int64_t num_decoded_tokens_ = 0;
  int64_t num_priming_steps_ = 0;
  int64_t num_controller_plain_steps_ = 0;
  absl::Duration decode_time_;
  absl::Duration priming_time_;
  absl::Duration guard_plain_time_;
  absl::Duration controller_plain_time_;

  // Lifetime FNV-1a 64 digest over emitted token ids
  // (`LITERT_NVIDIA_MTP_STATE_DIGEST=1`).
  Fnv1a64 token_digest_;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_DRAFTER_EXECUTOR_H_
