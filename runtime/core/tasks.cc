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

#include "runtime/core/tasks.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/constrained_decoding/composite_constraint.h"
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/no_repeat_ngram_config.h"
#include "runtime/components/constrained_decoding/no_repeat_ngram_constraint.h"
#include "runtime/components/constrained_decoding/repetition_penalty_config.h"
#include "runtime/components/constrained_decoding/repetition_penalty_constraint.h"
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/components/constrained_decoding/suppress_tokens_constraint.h"
#include "runtime/components/constrained_decoding/thinking_budget_constraint.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler.h"
#include "runtime/components/sampling_uniforms.h"
#include "runtime/components/scoring_cpu_util.h"
#include "runtime/components/stop_token_detector.h"
#include "runtime/engine/engine_defaults.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/status_macros.h"  //NOLINT
#include "support/tokenizer/buffered_streaming_detokenizer.h"
#include "tflite/types/half.h"  // from @litert

namespace litert::lm::Tasks {
namespace {

// Converts a span of fp16 values to a vector of fp32 values.
// TODO: b/499304966 - move this to a common util file and add tests.
void ConvertFp16ToFp32(absl::Span<const tflite::half> fp16_values,
                       std::vector<float>& out) {
  out.resize(fp16_values.size());
  for (int i = 0; i < fp16_values.size(); ++i) {
    out[i] = static_cast<float>(fp16_values[i]);
  }
}

// TODO(b/423364170): all LLM Executors should respect the max number of tokens
// returned by the model. We should remove this default value once all Executors
// are compliant with the max number of tokens.
int TryGetMaxNumTokens(const LlmExecutor& executor) {
  auto settings = executor.GetExecutorSettings();
  if (!settings.ok()) {
    // If the executor settings are not available, we will use the default
    // value.
    ABSL_LOG(WARNING) << "Failed to get executor settings: "
                      << settings.status();
    return kDefaultMaxNumTokens;
  }
  return settings->GetMaxNumTokens();
}

// Returns the logits of one decode step, which have shape
// [batch_size, 1, vocab_size], as floats. `float_logits` stores the values when
// the logits are not float32 or cannot be referenced in place. When
// `expected_logits_vocab_size > 0`, validates `vocab_size` against it.
absl::StatusOr<absl::Span<const float>> GetLogitsAsFloats(
    litert::TensorBuffer& output_logits, int batch_size,
    int expected_logits_vocab_size, std::vector<float>& float_logits) {
  LITERT_ASSIGN_OR_RETURN(auto logits_tensor_type, output_logits.TensorType());
  auto logits_dims = logits_tensor_type.Layout().Dimensions();
  // Logits dims are {batch, seq, vocab}, where `vocab` is the full tokenizer
  // vocabulary size or `output_vocab_token_ids.size()` for a trimmed head.
  RET_CHECK_EQ(logits_dims.size(), 3)
      << "Output logits must have shape [batch, seq, vocab].";
  RET_CHECK_EQ(logits_dims[0], batch_size)
      << "Logits batch size does not match the input batch size.";
  RET_CHECK_EQ(logits_dims[1], 1) << "Scoring expects a single decode step.";
  if (expected_logits_vocab_size > 0 &&
      logits_dims[2] != expected_logits_vocab_size) {
    return absl::InvalidArgumentError(absl::StrCat(
        "output_vocab_token_ids size (", expected_logits_vocab_size,
        ") does not match model logits dimension (", logits_dims[2], ")."));
  }

  absl::Span<const float> logits_data;
  if (logits_tensor_type.ElementType() == litert::ElementType::Float32) {
    auto logits_data_or = ReferTensorBufferAsSpan<float>(output_logits);
    if (!logits_data_or) {
      LITERT_ASSIGN_OR_RETURN(float_logits,
                              CopyFromTensorBuffer<float>(output_logits));
      logits_data = absl::MakeConstSpan(float_logits);
    } else {
      logits_data = *logits_data_or;
    }
  } else if (logits_tensor_type.ElementType() == litert::ElementType::Float16) {
    LITERT_ASSIGN_OR_RETURN(auto logits_data_f16,
                            CopyFromTensorBuffer<tflite::half>(output_logits));
    ConvertFp16ToFp32(absl::MakeConstSpan(logits_data_f16), float_logits);
    logits_data = absl::MakeConstSpan(float_logits);
  } else {
    return absl::InvalidArgumentError(
        absl::StrCat("Unsupported logits element type for scoring: ",
                     logits_tensor_type.ElementType()));
  }
  RET_CHECK_EQ(logits_data.size(), batch_size * logits_dims[2])
      << "Logits buffer size does not match logits tensor shape.";
  return logits_data;
}

// Check whether the decoding loop should stop.
bool ShouldStop(bool hit_stop_tokens, int benchmark_decode_token_count,
                int num_decoded_steps, int current_step, int max_num_tokens,
                int max_output_tokens) {
  // Stopping conditions.
  if (hit_stop_tokens && benchmark_decode_token_count == 0) {
    // Only early stop if no decode step
    // is requested by benchmark.
    return true;
  } else if (benchmark_decode_token_count > 0 &&
             num_decoded_steps >= benchmark_decode_token_count) {
    // Stop when the number of decode steps is equal to the
    // benchmark_decode_token_count (when specified).
    return true;
  } else if (current_step >= max_num_tokens) {
    // Reaching maximum number of kv-cache size.
    return true;
  } else if (num_decoded_steps >= max_output_tokens) {
    // Reaching maximum number of output tokens.
    return true;
  }
  return false;
}

// A helper class to filter the token stream based on stop tokens.
//
// This filter is needed because detokenization is typically streaming and
// incremental. Once a token is fed to the detokenizer, it may release
// corresponding text immediately. If we were to feed a token that is part of a
// stop sequence (or a partial stop sequence), the detokenizer might release
// text that should have been suppressed. Since we cannot "un-release" text
// during streaming, we must buffer tokens that potentially match a stop
// sequence until they are confirmed to be either a complete stop sequence (in
// which case they are discarded) or not a stop sequence (in which case they are
// safe to feed to the detokenizer).
class StopTokenStreamFilter {
 public:
  StopTokenStreamFilter(StopTokenDetector* absl_nonnull detector,
                        int num_candidates)
      : detector_(*detector),
        stop_token_buffer_(num_candidates),
        candidate_stopped_(num_candidates, false) {}

  absl::StatusOr<std::vector<std::vector<int>>> ProcessStep(
      const std::vector<std::vector<int>>& step_tokens) {
    int num_candidates = stop_token_buffer_.size();
    std::vector<std::vector<int>> tokens_to_feed(num_candidates);

    ABSL_RETURN_IF_ERROR(detector_.ProcessTokens(step_tokens));

    for (int i = 0; i < num_candidates; ++i) {
      if (candidate_stopped_[i]) {
        tokens_to_feed[i] = {};
        continue;
      }

      // Append new tokens to buffer first.
      stop_token_buffer_[i].insert(stop_token_buffer_[i].end(),
                                   step_tokens[i].begin(),
                                   step_tokens[i].end());

      if (detector_.GetStopTokensFound()[i]) {
        // JUST matched stop token.
        int L = detector_.GetStepsBeforeStopTokens()[i];
        int num_to_feed = stop_token_buffer_[i].size() - L;
        if (num_to_feed > 0) {
          tokens_to_feed[i].assign(stop_token_buffer_[i].begin(),
                                   stop_token_buffer_[i].begin() + num_to_feed);
        } else {
          tokens_to_feed[i] = {};
        }
        stop_token_buffer_[i].clear();  // Discard stop token.
        candidate_stopped_[i] = true;
      } else {
        int max_length = detector_.MaxPartialStopTokenLength(i);
        if (max_length > 0) {
          // Partial match. Keep last `max_length` tokens in buffer.
          int num_to_feed = stop_token_buffer_[i].size() - max_length;
          if (num_to_feed > 0) {
            tokens_to_feed[i].assign(
                stop_token_buffer_[i].begin(),
                stop_token_buffer_[i].begin() + num_to_feed);
            stop_token_buffer_[i].erase(
                stop_token_buffer_[i].begin(),
                stop_token_buffer_[i].begin() + num_to_feed);
          } else {
            tokens_to_feed[i] = {};
          }
        } else {
          // No match. Feed everything.
          tokens_to_feed[i] = std::move(stop_token_buffer_[i]);
          stop_token_buffer_[i].clear();
        }
      }
    }
    return tokens_to_feed;
  }

 private:
  // Detector used to match tokens against stop sequences.
  StopTokenDetector& detector_;
  // Per-candidate buffer holding tokens that may be part of a stop sequence.
  std::vector<std::vector<int>> stop_token_buffer_;
  // Per-candidate flag tracking whether a stop sequence has been encountered.
  std::vector<bool> candidate_stopped_;
};

// A wrapper class to run one step of the decode process, handling both internal
// and external sampling.
class DecodeOneStep {
 private:
  DecodeOneStep(LlmExecutor* absl_nonnull executor,
                Tokenizer* absl_nonnull tokenizer, int num_output_candidates,
                const StopTokenDetector& stop_token_detector,
                std::optional<BenchmarkInfo>& benchmark_info,
                Sampler* absl_nullable sampler,
                RandomState* absl_nullable random_state,
                std::unique_ptr<CompositeConstraint> composite_constraint,
                std::unique_ptr<ConstrainedDecoder> constrained_decoder,
                std::optional<litert::TensorBuffer> scores_tensor,
                const std::atomic<bool>* cancelled,
                const SpeculativeDecodingConfig& speculative_decoding_config,
                std::vector<int> draft_token_ids)
      : executor_(*executor),
        tokenizer_(*tokenizer),
        detokenizer_(&tokenizer_, num_output_candidates),
        num_output_candidates_(num_output_candidates),
        sampler_(sampler),
        random_state_(random_state),
        composite_constraint_(std::move(composite_constraint)),
        constrained_decoder_(std::move(constrained_decoder)),
        benchmark_info_(benchmark_info),
        stop_on_stop_tokens_(
            !benchmark_info_.has_value() ||
            benchmark_info_->GetBenchmarkParams().num_decode_tokens() <= 0),
        stop_token_detector_(stop_token_detector),
        stop_token_filter_(&stop_token_detector_, num_output_candidates),
        result_text_(num_output_candidates, ""),
        result_token_ids_(num_output_candidates),
        cancelled_(cancelled),
        speculative_decoding_config_(speculative_decoding_config),
        draft_token_ids_(std::move(draft_token_ids)) {
    if (scores_tensor.has_value()) {
      scores_tensor_ = std::move(*scores_tensor);
    }
  }

 public:
  static absl::StatusOr<std::unique_ptr<DecodeOneStep>> Create(
      LlmExecutor* absl_nonnull executor, Tokenizer* absl_nonnull tokenizer,
      int num_output_candidates, const StopTokenDetector& stop_token_detector,
      std::optional<BenchmarkInfo>& benchmark_info,
      Sampler* absl_nullable sampler, RandomState* absl_nullable random_state,
      RepetitionPenaltyConfig repetition_penalty_config,
      NoRepeatNgramConfig no_repeat_ngram_config,
      SuppressTokensConfig suppress_tokens_config, Constraint* constraint,
      const std::atomic<bool>* cancelled =
          nullptr,  // Add cancelled signal for one decode step (eg.
                    // for diffusion-llm)
      const SpeculativeDecodingConfig& speculative_decoding_config = {},
      std::vector<int> draft_token_ids = {}) {
    RET_CHECK(sampler == nullptr || random_state != nullptr)
        << "External sampling needs a random state.";
    ABSL_ASSIGN_OR_RETURN(auto composite_constraint,
                          CompositeConstraint::Create());
    if (repetition_penalty_config.enabled()) {
      ABSL_RETURN_IF_ERROR(composite_constraint->AddConstraint(
          std::make_unique<RepetitionPenaltyConstraint>(
              tokenizer->GetVocabSize(),
              std::move(repetition_penalty_config))));
    }
    if (no_repeat_ngram_config.enabled()) {
      ABSL_RETURN_IF_ERROR(composite_constraint->AddConstraint(
          std::make_unique<NoRepeatNgramConstraint>(
              tokenizer->GetVocabSize(), std::move(no_repeat_ngram_config))));
    }
    if (suppress_tokens_config.enabled()) {
      ABSL_RETURN_IF_ERROR(composite_constraint->AddConstraint(
          std::make_unique<SuppressTokensConstraint>(
              tokenizer->GetVocabSize(), std::move(suppress_tokens_config))));
    }
    if (constraint != nullptr) {
      ABSL_RETURN_IF_ERROR(
          composite_constraint->AddUnownedConstraint(constraint));
    }
    std::unique_ptr<ConstrainedDecoder> constrained_decoder;
    if (!composite_constraint->empty()) {
      ABSL_ASSIGN_OR_RETURN(const auto settings,
                            executor->GetExecutorSettings());
      const litert::HwAccelerators accelerator =
          GetHwAcceleratorForBackend(settings.GetBackend());
      auto* env = executor->GetEnvironment();
      if (env == nullptr || accelerator == litert::HwAccelerators::kNone) {
        ABSL_ASSIGN_OR_RETURN(
            constrained_decoder,
            ConstrainedDecoder::CreateForHost(composite_constraint.get(),
                                              num_output_candidates));
      } else {
        ABSL_ASSIGN_OR_RETURN(constrained_decoder,
                              ConstrainedDecoder::Create(
                                  composite_constraint.get(),
                                  num_output_candidates, *env, accelerator));
      }
    }
    std::optional<litert::TensorBuffer> scores_tensor;
    if (sampler != nullptr) {  // External sampling setup
      LITERT_ASSIGN_OR_RETURN(
          scores_tensor, CreateTensorBuffer<float>({num_output_candidates}));
    }
    return std::unique_ptr<DecodeOneStep>(new DecodeOneStep(
        executor, tokenizer, num_output_candidates, stop_token_detector,
        benchmark_info, sampler, random_state, std::move(composite_constraint),
        std::move(constrained_decoder), std::move(scores_tensor), cancelled,
        speculative_decoding_config, std::move(draft_token_ids)));
  }

  // Runs one step of the decode process and returns whether stop tokens ended
  // decoding for all candidates (always false when fixed-length benchmark
  // decoding ignores stop tokens).
  // For external sampling, `decoded_ids` must be provided and will be updated.
  // For internal sampling, `decoded_ids` is ignored.
  // A step can produce several tokens per candidate (e.g. a speculative
  // decoding round). At most `max_num_tokens_to_emit` (> 0) of them are
  // emitted; the rest are rolled back in the executor.
  absl::StatusOr<bool> Run(
      std::optional<litert::TensorBuffer> decoded_ids = std::nullopt,
      int max_num_tokens_to_emit = std::numeric_limits<int>::max()) {
    RET_CHECK_GT(max_num_tokens_to_emit, 0);
    if (static_cast<int>(draft_token_ids_.size()) >= max_num_tokens_to_emit) {
      // Like a decode at the end of its budget, verifies only the draft tokens
      // that leave room for the token after them.
      draft_token_ids_.resize(max_num_tokens_to_emit - 1);
    }
    ABSL_ASSIGN_OR_RETURN(
        auto token_ids,
        DecodeAndSample(std::move(decoded_ids), max_num_tokens_to_emit));

    size_t sequence_length = token_ids[0].size();
    for (size_t i = 1; i < token_ids.size(); ++i) {
      RET_CHECK_EQ(token_ids[i].size(), sequence_length)
          << "The current implementation of ProcessTokens() requires that "
             "latest_tokens must contain sequences of the same length.";
    }

    if (sequence_length > static_cast<size_t>(max_num_tokens_to_emit)) {
      // Drop the tokens beyond the budget from the executor, so that the last
      // emitted token becomes its pending input token, as after a single-token
      // step.
      const int num_dropped = sequence_length - max_num_tokens_to_emit;
      ABSL_ASSIGN_OR_RETURN(int current_step, executor_.GetCurrentStep());
      ABSL_RETURN_IF_ERROR(
          executor_.SetCurrentStep(current_step - num_dropped));
      sequence_length = max_num_tokens_to_emit;
    }

    for (int i = 0; i < num_output_candidates_; ++i) {
      result_text_[i].clear();
      result_token_ids_[i].clear();
    }

    for (size_t step = 0; step < sequence_length; ++step) {
      std::vector<std::vector<int>> step_tokens;
      step_tokens.reserve(num_output_candidates_);
      for (int batch = 0; batch < num_output_candidates_; ++batch) {
        step_tokens.push_back({token_ids[batch][step]});
      }

      ABSL_ASSIGN_OR_RETURN(auto tokens_to_feed,
                            stop_token_filter_.ProcessStep(step_tokens));

      ABSL_ASSIGN_OR_RETURN(auto released_outputs,
                            detokenizer_.ProcessStep(tokens_to_feed));

      for (int i = 0; i < num_output_candidates_; ++i) {
        if (!released_outputs[i].text.empty()) {
          result_text_[i] += released_outputs[i].text;
          result_token_ids_[i].insert(result_token_ids_[i].end(),
                                      released_outputs[i].token_ids.begin(),
                                      released_outputs[i].token_ids.end());
        }
      }

      if (sampler_ != nullptr) {
        LITERT_ASSIGN_OR_RETURN(scores_span_,
                                ReferTensorBufferAsSpan<float>(scores_tensor_));
      }

      is_first_step_ = false;
      if (stop_on_stop_tokens_) {
        ABSL_ASSIGN_OR_RETURN(bool all_done, stop_token_detector_.AllDone());
        if (all_done) {
          // A multi-token step (e.g. a speculative decoding round) can emit
          // tokens after the one that completes the stop sequence. Roll back
          // only those, so that the executor ends up as after single-token
          // steps: the stop token is the pending input token.
          const int num_tokens_after_stop =
              static_cast<int>(sequence_length - 1 - step);
          if (num_tokens_after_stop > 0) {
            ABSL_ASSIGN_OR_RETURN(int current_step, executor_.GetCurrentStep());
            ABSL_RETURN_IF_ERROR(
                executor_.SetCurrentStep(current_step - num_tokens_after_stop));
          }
          return true;
        }
      }
    }
    return false;
  }

  // Flushes any remaining withheld text and token IDs from the detokenizer.
  // Overwrites `result_text_` and `result_token_ids_` with only the newly
  // released outputs (incremental delta) from this flush operation.
  absl::StatusOr<std::vector<std::string>> Flush() {
    ABSL_ASSIGN_OR_RETURN(auto released_outputs, detokenizer_.Flush());
    std::vector<std::string> released_texts(num_output_candidates_);
    for (int i = 0; i < num_output_candidates_; ++i) {
      result_text_[i] = released_outputs[i].text;
      result_token_ids_[i] = released_outputs[i].token_ids;
      released_texts[i] = released_outputs[i].text;
    }
    return released_texts;
  }

  absl::Span<float> GetScores() { return scores_span_; }

  // Returns the released text delta for the most recent step or Flush().
  const std::vector<std::string>& GetResultText() const { return result_text_; }

  // Returns the released token IDs delta for the most recent step or Flush().
  const std::vector<std::vector<int>>& GetResultTokenIds() const {
    return result_token_ids_;
  }

  // This function is only supported for external sampling.
  // It computes the log likelihoods for the sampled ids corresponding to the
  // ids of a batch and returns it as a vector of floats.
  // step_input_ids: Original tokenizer IDs for the batch, written to
  //                 `decoded_ids` so subsequent decode steps consume reference
  //                 tokenizer IDs.
  // step_score_ids: Output logit row indices corresponding to `step_input_ids`
  //                 (identical to `step_input_ids` unless a trimmed output head
  //                 is configured).
  // decoded_ids: The decoded id tensor buffer in which `step_input_ids` are
  //              written so that the model uses reference text in future steps.
  // expected_logits_vocab_size: Expected per-batch output logit dimension when
  //                             scoring against a trimmed output head, or 0 for
  //                             standard full-vocabulary models.
  // Returns: A vector of log likelihoods for `step_score_ids`.
  // TODO: b/499304966 - Add tests for the float16 path.
  absl::StatusOr<std::vector<float>> RunScoreStep(
      const float temperature, const std::vector<int>& step_input_ids,
      absl::Span<const int> step_score_ids, litert::TensorBuffer decoded_ids,
      int expected_logits_vocab_size) {
    LITERT_ASSIGN_OR_RETURN(auto duplicate_decoded_ids,
                            decoded_ids.Duplicate());
    const ExecutorInputs inputs(
        ExecutorTextData(std::move(duplicate_decoded_ids)),
        /*vision_data=*/std::nullopt,
        /*audio_data=*/std::nullopt);
    // Decoding section.
    if (benchmark_info_.has_value()) {
      ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta("executor_decode"));
    }
    ABSL_ASSIGN_OR_RETURN(auto output_logits, executor_.DecodeLogits(inputs));
    if (benchmark_info_.has_value()) {
      ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta("executor_decode"));
    }
    decoded_ids.Write<int>(step_input_ids);
    const int batch_size = step_input_ids.size();
    std::vector<float> float_logits;
    ABSL_ASSIGN_OR_RETURN(
        absl::Span<const float> logits_data,
        GetLogitsAsFloats(output_logits, batch_size, expected_logits_vocab_size,
                          float_logits));
    return ComputeLogLikelihood(logits_data, step_score_ids, temperature);
  }

 private:
  // Runs the core decoding and sampling step, for either internal or external
  // sampling. Returns a pointer to the tensor buffer containing the next token
  // IDs.
  absl::StatusOr<std::vector<std::vector<int>>> DecodeAndSample(
      std::optional<litert::TensorBuffer> decoded_ids,
      int max_num_tokens_to_emit) {
    if (sampler_ != nullptr) {  // External sampling path
      if (!decoded_ids) {
        return absl::InternalError(
            "decoded_ids must be provided for external sampling.");
      }
      LITERT_ASSIGN_OR_RETURN(auto duplicate_decoded_ids,
                              decoded_ids->Duplicate());
      ExecutorInputs inputs(ExecutorTextData(std::move(duplicate_decoded_ids)),
                            std::nullopt, std::nullopt);
      // Update the constraint state only with decode ids.
      // If this is the first step, last_token_ids comes from prefill, therefore
      // should be ignored.
      if (!is_first_step_ && constrained_decoder_ != nullptr) {
        LITERT_ASSIGN_OR_RETURN(auto last_token_ids, decoded_ids->Duplicate());
        ABSL_RETURN_IF_ERROR(constrained_decoder_->UpdateState(last_token_ids));
      }
      // Decoding section.
      if (benchmark_info_.has_value()) {
        ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta("executor_decode"));
      }
      ABSL_ASSIGN_OR_RETURN(auto output_logits, executor_.DecodeLogits(inputs));
      if (benchmark_info_.has_value()) {
        ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta("executor_decode"));
      }
      // If constraints are active, process the logits based on the current
      // state.
      if (constrained_decoder_ != nullptr) {
        ABSL_RETURN_IF_ERROR(
            constrained_decoder_->ProcessLogits(output_logits));
      }

      // Sampling section.
      if (benchmark_info_.has_value()) {
        ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta("sampling"));
      }
      RET_CHECK(random_state_ != nullptr);
      // One uniform per output candidate. Drawn even for greedy sampling,
      // which ignores them.
      uniforms_.resize(num_output_candidates_);
      DrawUniforms(random_state_->sampling, absl::MakeSpan(uniforms_));
      ABSL_RETURN_IF_ERROR(sampler_->SampleToIdAndScoreBuffer(
          output_logits, decoded_ids.value(), &scores_tensor_, uniforms_));
      if (benchmark_info_.has_value()) {
        ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta("sampling"));
      }

      ABSL_ASSIGN_OR_RETURN(auto token_ids, tokenizer_.TensorBufferToTokenIds(
                                                decoded_ids.value()));
      return token_ids;
    } else {  // Internal sampling path
      // Benchmark executor_decode_and_sample section.
      if (benchmark_info_.has_value()) {
        ABSL_RETURN_IF_ERROR(
            benchmark_info_->TimeMarkDelta("executor_decode_and_sample"));
      }
      std::vector<std::vector<int>> output_tokens;
      auto decode_params = ExecutorDecodeParams();
      // Convey the cancellation token for the decode process.
      decode_params.SetCancelled(cancelled_);
      decode_params.SetSpeculativeDecodingConfig(speculative_decoding_config_);
      decode_params.SetRandomState(random_state_);
      if (max_num_tokens_to_emit < std::numeric_limits<int>::max()) {
        decode_params.SetMaxNumTokensToEmit(max_num_tokens_to_emit);
      }
      if (constrained_decoder_ != nullptr) {
        decode_params.SetConstrainedDecoder(constrained_decoder_.get());
      }
      if (!draft_token_ids_.empty()) {
        const std::vector<int> draft_token_ids =
            std::exchange(draft_token_ids_, {});
        ABSL_ASSIGN_OR_RETURN(
            DraftVerificationResult result,
            executor_.VerifyDraft(draft_token_ids, decode_params));
        output_tokens = {std::move(result.tokens)};
      } else {
        ABSL_ASSIGN_OR_RETURN(output_tokens, executor_.Decode(decode_params));
      }
      if (benchmark_info_.has_value()) {
        ABSL_RETURN_IF_ERROR(
            benchmark_info_->TimeMarkDelta("executor_decode_and_sample"));
      }
      return output_tokens;
    }
  }

  LlmExecutor& executor_;
  Tokenizer& tokenizer_;
  litert::support::BufferedStreamingDetokenizer detokenizer_;
  const int num_output_candidates_;
  Sampler* absl_nullable sampler_;
  RandomState* absl_nullable random_state_;
  // The uniforms of the current external sampling call.
  std::vector<float> uniforms_;
  std::unique_ptr<CompositeConstraint> composite_constraint_;
  std::unique_ptr<ConstrainedDecoder> constrained_decoder_;
  std::optional<BenchmarkInfo> benchmark_info_;
  const bool stop_on_stop_tokens_;
  StopTokenDetector stop_token_detector_;
  StopTokenStreamFilter stop_token_filter_;

  // For external sampling.
  // Holds the scores for the output candidates. Dim: {num_output_candidates}
  litert::TensorBuffer scores_tensor_;
  absl::Span<float> scores_span_;

  // Stores the incremental delta (newly released text and token IDs) produced
  // during the most recent `Run()` step or `Flush()` call.
  std::vector<std::string> result_text_;
  std::vector<std::vector<int>> result_token_ids_;

  bool is_first_step_ = true;
  const std::atomic<bool>* cancelled_ = nullptr;
  SpeculativeDecodingConfig speculative_decoding_config_;

  // The draft tokens that the first step verifies, if any.
  std::vector<int> draft_token_ids_;
};

// Prefills the tokens sampled by the external sampler at the last decode step
// again, at the step that the decode already counted for them, so that the
// executor holds them as pending input tokens. This does not take more space in
// the context window, so unlike `Prefill()`, it does not leave room for a
// following decode step.
absl::Status PrefillLastSampledTokens(LlmExecutor& executor,
                                      const litert::TensorBuffer& decoded_ids,
                                      RandomState& random_state) {
  LITERT_ASSIGN_OR_RETURN(auto duplicated_decoded_ids, decoded_ids.Duplicate());
  ExecutorInputs inputs;
  inputs.SetTextData(ExecutorTextData(std::move(duplicated_decoded_ids)));
  ABSL_ASSIGN_OR_RETURN(int current_step, executor.GetCurrentStep());
  ABSL_RETURN_IF_ERROR(executor.SetCurrentStep(current_step - 1));
  ExecutorPrefillParams params;
  params.SetWaitForCompletion(true);
  params.SetRandomState(&random_state);
  return executor.Prefill(inputs, params);
}

// Maps target tokenizer token IDs to compact output logit row indices.
absl::StatusOr<std::vector<std::vector<int>>> MapTargetIdsToOutputVocab(
    absl::Span<const std::vector<int>> target_ids_batch,
    absl::Span<const int> output_vocab_token_ids) {
  absl::flat_hash_map<int, int> token_to_row;
  token_to_row.reserve(output_vocab_token_ids.size());
  for (int row = 0; row < static_cast<int>(output_vocab_token_ids.size());
       ++row) {
    const int token_id = output_vocab_token_ids[row];
    if (token_id < 0 || !token_to_row.emplace(token_id, row).second) {
      return absl::InvalidArgumentError(absl::StrCat(
          "output_vocab_token_ids must contain unique non-negative token IDs, "
          "got: ",
          token_id));
    }
  }
  std::vector<std::vector<int>> mapped_batch;
  mapped_batch.reserve(target_ids_batch.size());
  for (const std::vector<int>& ids : target_ids_batch) {
    std::vector<int> mapped_ids;
    mapped_ids.reserve(ids.size());
    for (int token_id : ids) {
      auto it = token_to_row.find(token_id);
      if (it == token_to_row.end()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Target token id ", token_id,
            " is not present in output_vocab_token_ids."));
      }
      mapped_ids.push_back(it->second);
    }
    mapped_batch.push_back(std::move(mapped_ids));
  }
  return mapped_batch;
}

// Scores targets that are each a single token with one decode step: they are
// all next-token candidates at the same step, so they share its logits.
// `decoded_ids` holds a single candidate.
absl::StatusOr<Responses> ScoreSingleTokenTargets(
    LlmExecutor& executor, std::vector<std::vector<int>> target_ids,
    const float temperature, litert::TensorBuffer decoded_ids,
    bool store_token_lengths,
    absl::Span<const std::vector<int>> mapped_target_ids,
    int expected_logits_vocab_size) {
  const ExecutorInputs inputs(ExecutorTextData(std::move(decoded_ids)),
                              /*vision_data=*/std::nullopt,
                              /*audio_data=*/std::nullopt);
  ABSL_ASSIGN_OR_RETURN(auto output_logits, executor.DecodeLogits(inputs));
  std::vector<float> float_logits;
  ABSL_ASSIGN_OR_RETURN(
      absl::Span<const float> logits_data,
      GetLogitsAsFloats(output_logits, /*batch_size=*/1,
                        expected_logits_vocab_size, float_logits));

  std::vector<float> scores;
  std::vector<std::vector<float>> token_scores;
  scores.reserve(target_ids.size());
  token_scores.reserve(target_ids.size());
  for (size_t i = 0; i < target_ids.size(); ++i) {
    // Same computation as scoring each target on its own.
    const int score_id = mapped_target_ids.empty() ? target_ids[i][0]
                                                   : mapped_target_ids[i][0];
    ABSL_ASSIGN_OR_RETURN(
        std::vector<float> log_likelihood,
        ComputeLogLikelihood(logits_data, {score_id}, temperature));
    scores.push_back(log_likelihood[0]);
    token_scores.push_back({log_likelihood[0]});
  }
  std::vector<int> token_lengths;
  if (store_token_lengths) {
    token_lengths.assign(target_ids.size(), 1);
  }
  auto responses =
      Responses(TaskState::kDone, /*response_texts=*/{}, std::move(scores),
                std::move(token_lengths), std::move(target_ids));
  responses.GetMutableTokenScores() = std::move(token_scores);
  return responses;
}

}  // namespace

absl::StatusOr<Responses> Prefill(
    LlmExecutor& executor, ExecutorInputs& inputs, bool wait_for_completion,
    std::optional<BenchmarkInfo>& benchmark_info, RandomState& random_state,
    std::atomic<uint64_t>* absl_nullable progress_counter) {
  const int max_num_tokens = TryGetMaxNumTokens(executor);
  ABSL_ASSIGN_OR_RETURN(auto text_data, inputs.GetTextDataPtr());
  RET_CHECK(text_data != nullptr) << "text_data must not be null.";
  LITERT_ASSIGN_OR_RETURN(auto token_id_tensor_type,
                          text_data->GetTokenIds().TensorType());
  auto num_tokens = token_id_tensor_type.Layout().Dimensions().back();
  if (num_tokens >= max_num_tokens) {
    return ContextLimitReachedError(absl::StrCat(
        "Input token ids are too long. Exceeding the maximum number of tokens "
        "allowed: ",
        num_tokens, " >= ", max_num_tokens));
  }
  // The input is appended after the tokens already in the context (e.g.
  // previous turns), so they count against the limit too. As above, at least
  // one token must remain for the decode that follows, which runs a step before
  // it checks the limit. Otherwise the prefill or that decode step would go
  // past `max_num_tokens`.
  if (auto current_step = executor.GetCurrentStep();
      current_step.ok() && *current_step + num_tokens >= max_num_tokens) {
    return ContextLimitReachedError(absl::StrCat(
        "Not enough space left in the context window for the input: ",
        *current_step, " tokens in the context + ", num_tokens,
        " input tokens >= ", max_num_tokens, " max number of tokens."));
  }
  size_t num_token_ids;
  {
    LITERT_ASSIGN_OR_RETURN(
        auto ids_buffer_span,
        ReferTensorBufferAsSpan<int>(text_data->GetTokenIds()));
    if (ids_buffer_span.empty()) {
      return absl::InternalError("Input token ids are empty.");
    }
    num_token_ids = ids_buffer_span.size();
  }
  ExecutorPrefillParams params;
  // Wait for prefill to complete if benchmark mode is enabled.
  params.SetWaitForCompletion(wait_for_completion | benchmark_info.has_value());
  params.SetRandomState(&random_state);
  params.SetProgressCounter(progress_counter);
  if (benchmark_info.has_value()) {
    ABSL_RETURN_IF_ERROR(benchmark_info->TimePrefillTurnStart());
  }
  ABSL_RETURN_IF_ERROR(executor.Prefill(inputs, params));
  if (benchmark_info.has_value()) {
    ABSL_RETURN_IF_ERROR(benchmark_info->TimePrefillTurnEnd(num_token_ids));
    // Unlike TryGetMaxNumTokens(), don't fall back to a default value: report
    // only the max number of tokens that the executor actually resolved.
    if (auto settings = executor.GetExecutorSettings(); settings.ok()) {
      benchmark_info->SetMaxNumTokens(settings->GetMaxNumTokens());
    }
    auto profile_summary = executor.GetProfileSummary();
    if (profile_summary.ok()) {
      if (profile_summary->empty()) {
        ABSL_LOG(WARNING) << "Prefill profile summary is empty!";
      } else {
        benchmark_info->SetProfileSummary(*profile_summary);
      }
    } else if (profile_summary.status().code() ==
               absl::StatusCode::kFailedPrecondition) {
      ABSL_VLOG(1) << "Profiling is not enabled.";
    } else {
      ABSL_LOG(WARNING) << "Failed to get prefill profile summary: "
                        << profile_summary.status();
    }
  }
  return Responses(TaskState::kDone);
}

absl::StatusOr<Responses> Decode(
    LlmExecutor& executor, Tokenizer& tokenizer,
    const StopTokenDetector& stop_token_detector, int num_output_candidates,
    std::optional<BenchmarkInfo>& benchmark_info,
    Sampler* absl_nullable sampler, RandomState& random_state,
    RepetitionPenaltyConfig repetition_penalty_config,
    NoRepeatNgramConfig no_repeat_ngram_config,
    SuppressTokensConfig suppress_tokens_config, Constraint* constraint,
    std::optional<litert::TensorBuffer> decoded_ids,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)>& callback,
    std::atomic<bool>* cancelled, int max_output_tokens,
    std::optional<int> thinking_token_budget,
    const std::vector<int>& thinking_end_token_ids,
    const std::vector<int>& thinking_start_token_ids,
    const SpeculativeDecodingConfig& speculative_decoding_config,
    absl::Span<const int> draft_token_ids) {
  const bool is_streaming = callback != nullptr;
  const bool is_custom_sampling = sampler != nullptr;
  if (!draft_token_ids.empty()) {
    // The budgets may cut the draft, even to nothing, before `VerifyDraft()`
    // sees it. Checks the whole draft here, so that the turn fails the same way
    // whatever its budgets.
    if (is_custom_sampling) {
      // The external sampler's decode steps can't verify drafts.
      return absl::FailedPreconditionError(
          "Draft verification doesn't support external sampling.");
    }
    if (num_output_candidates != 1) {
      return absl::FailedPreconditionError(
          "Draft verification supports a single output candidate only.");
    }
    ABSL_RETURN_IF_ERROR(executor.CheckDraftVerificationSupport());
    ABSL_ASSIGN_OR_RETURN(const int vocab_size, executor.GetVocabSize());
    ABSL_RETURN_IF_ERROR(ValidateDraftTokenIds(draft_token_ids, vocab_size));
  }

  int benchmark_decode_token_count = 0;
  if (benchmark_info.has_value()) {
    if (benchmark_info->GetTotalDecodeTurns() == 0) {
      // Stats are executor-wide; this also clears steps of other sessions
      // sharing the executor. Benchmarks are expected to run single-session.
      executor.ResetExecutorStats();
    }
    // Initialize sampler early if the executor supports it.
    auto* compiled_model_executor =
        dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(&executor);
    if (compiled_model_executor != nullptr) {
      compiled_model_executor->InitializeSampler().IgnoreError();
    }
    benchmark_decode_token_count =
        benchmark_info->GetBenchmarkParams().num_decode_tokens();
    ABSL_RETURN_IF_ERROR(benchmark_info->TimeDecodeTurnStart());
  }

  // The final decoded texts for each candidate.
  std::vector<std::string> final_texts(num_output_candidates);
  // The final token IDs for each candidate.
  std::vector<std::vector<int>> final_token_ids(num_output_candidates);
  // The final scores for each candidate.
  std::vector<float> final_scores(num_output_candidates);
  // The accumulated scores for each candidate (for custom sampling).
  std::vector<float> accumulated_scores(num_output_candidates);
  // The number of decoded tokens for each candidate (for custom sampling).
  std::vector<int> num_decoded_tokens(num_output_candidates);

  ABSL_ASSIGN_OR_RETURN(int executor_step_before_decode,
                        executor.GetCurrentStep());
  const int max_num_tokens = TryGetMaxNumTokens(executor);

  // Copies the executor's profile summary and stats into `benchmark_info` at
  // the end of a decode turn, whether it completed or was cancelled.
  auto record_executor_benchmark_info = [&]() {
    auto profile_summary = executor.GetProfileSummary();
    if (profile_summary.ok()) {
      if (profile_summary->empty()) {
        ABSL_LOG(WARNING) << "Decode profile summary is empty!";
      } else {
        benchmark_info->SetProfileSummary(*profile_summary);
      }
    } else if (profile_summary.status().code() ==
               absl::StatusCode::kFailedPrecondition) {
      ABSL_VLOG(1) << "Profiling is not enabled.";
    } else {
      ABSL_LOG(WARNING) << "Failed to get decode profile summary: "
                        << profile_summary.status();
    }
    if (auto stats = executor.GetExecutorStats(); stats.has_value()) {
      benchmark_info->SetExecutorStats(*std::move(stats));
    }
  };

  std::unique_ptr<Constraint> thinking_budget_constraint;

  // Apply the thinking budget constraint whenever thinking is enabled (budget
  // != 0). Even if the budget is -1 (unlimited), the constraint is required to
  // suspend any active user_constraint until the thinking phase ends.
  if (thinking_token_budget.has_value() && *thinking_token_budget != 0) {
    if (thinking_end_token_ids.empty()) {
      ABSL_LOG(WARNING)
          << "Thinking budget is set but thinking_end_token_ids is empty. "
             "Ignoring thinking budget constraint.";
    } else {
      thinking_budget_constraint = std::make_unique<ThinkingBudgetConstraint>(
          constraint, *thinking_token_budget, thinking_start_token_ids,
          thinking_end_token_ids, tokenizer.GetTokens().size());
      constraint = thinking_budget_constraint.get();
    }
  }

  ABSL_ASSIGN_OR_RETURN(
      auto run_one_step,
      DecodeOneStep::Create(
          &executor, &tokenizer, num_output_candidates, stop_token_detector,
          benchmark_info, sampler, &random_state,
          std::move(repetition_penalty_config),
          std::move(no_repeat_ngram_config), std::move(suppress_tokens_config),
          constraint, cancelled, speculative_decoding_config,
          std::vector<int>(draft_token_ids.begin(), draft_token_ids.end())));
  bool first_decode_step_timed = false;
  while (true) {
    if (cancelled != nullptr && cancelled->load()) {
      if (benchmark_info.has_value()) {
        ABSL_ASSIGN_OR_RETURN(int current_step, executor.GetCurrentStep());
        int num_decode_steps = current_step - executor_step_before_decode;
        // If the process is cancelled, we need to end this benchmark phase.
        ABSL_RETURN_IF_ERROR(benchmark_info->TimeDecodeTurnEnd(
            num_decode_steps * num_output_candidates));
        record_executor_benchmark_info();
      }
      if (is_custom_sampling) {
        // For external sampling, the sampled tokens are provided by the
        // sampler. We must run one prefill to add the last token as pending
        // token in the LLM Executor when cancellation happens.
        ABSL_RETURN_IF_ERROR(
            PrefillLastSampledTokens(executor, *decoded_ids, random_state));
      }
      return absl::CancelledError("Process cancelled.");
    }
    std::optional<litert::TensorBuffer> decoded_ids_to_use = std::nullopt;
    if (decoded_ids.has_value()) {
      LITERT_ASSIGN_OR_RETURN(decoded_ids_to_use, decoded_ids->Duplicate());
    }
    // `max_output_tokens` and `max_num_tokens` count tokens, not decode steps:
    // a speculative decoding step can emit several tokens, and must not take
    // the turn past either limit.
    // The executor step is the KV-cache position, i.e. the number of tokens
    // already in the context window.
    ABSL_ASSIGN_OR_RETURN(int tokens_in_context, executor.GetCurrentStep());
    const int tokens_decoded_this_turn =
        tokens_in_context - executor_step_before_decode;
    const int output_budget_left = max_output_tokens - tokens_decoded_this_turn;
    const int context_budget_left = max_num_tokens - tokens_in_context;
    // Always allow at least one token so that the step can make progress;
    // `ShouldStop` below ends the turn once a limit is reached.
    const int max_tokens_this_step =
        std::max(1, std::min(output_budget_left, context_budget_left));
    absl::StatusOr<bool> all_done =
        run_one_step->Run(std::move(decoded_ids_to_use), max_tokens_this_step);
    if (!all_done.ok()) {
      return all_done.status();
    }
    if (cancelled != nullptr && cancelled->load(std::memory_order_acquire)) {
      continue;
    }
    if (benchmark_info.has_value() && !first_decode_step_timed) {
      benchmark_info->TimeInitToFirstTokenEnd();
      first_decode_step_timed = true;
    }
    std::vector<std::string> step_texts;
    std::vector<std::vector<int>> step_token_ids;
    std::vector<float> step_scores;
    if (is_streaming) {
      step_texts.resize(num_output_candidates);
      step_token_ids.resize(num_output_candidates);
      step_scores.resize(num_output_candidates);
    }
    bool any_updates = false;
    for (int j = 0; j < num_output_candidates; ++j) {
      std::string output_text = run_one_step->GetResultText()[j];
      if (output_text.empty()) {
        // No output text for this candidate - could be due to
        // 1. early stopping.
        // 2. partial BPE sequence.
        // 3. matching partial stop tokens.
        continue;
      }
      any_updates = true;
      if (is_streaming) {
        step_texts[j] = output_text;
        step_token_ids[j] = run_one_step->GetResultTokenIds()[j];
        if (is_custom_sampling) {
          step_scores[j] = run_one_step->GetScores()[j];
        }
      } else {
        final_texts[j] += output_text;
        final_token_ids[j].insert(final_token_ids[j].end(),
                                  run_one_step->GetResultTokenIds()[j].begin(),
                                  run_one_step->GetResultTokenIds()[j].end());
        if (is_custom_sampling) {
          accumulated_scores[j] += run_one_step->GetScores()[j];
          num_decoded_tokens[j]++;
        }
      }
    }

    if (is_streaming && any_updates) {
      callback(Responses(TaskState::kProcessing, std::move(step_texts),
                         std::move(step_scores), /*token_lengths=*/{},
                         std::move(step_token_ids)));
    }

    ABSL_ASSIGN_OR_RETURN(int current_step, executor.GetCurrentStep());
    int num_decode_steps = current_step - executor_step_before_decode;
    if (ShouldStop(*all_done, benchmark_decode_token_count, num_decode_steps,
                   current_step, max_num_tokens, max_output_tokens)) {
      break;
    }
  }

  {
    ABSL_ASSIGN_OR_RETURN(std::vector<std::string> flushed_texts,
                          run_one_step->Flush());

    if (is_streaming) {
      bool any_updates = false;
      std::vector<std::string> step_texts(num_output_candidates);
      std::vector<std::vector<int>> step_token_ids(num_output_candidates);
      for (int j = 0; j < num_output_candidates; ++j) {
        if (!flushed_texts[j].empty()) {
          any_updates = true;
          step_texts[j] = flushed_texts[j];
          step_token_ids[j] = run_one_step->GetResultTokenIds()[j];
        }
      }
      if (any_updates && (cancelled == nullptr ||
                          !cancelled->load(std::memory_order_acquire))) {
        callback(Responses(TaskState::kProcessing, std::move(step_texts),
                           /*scores=*/{}, /*token_lengths=*/{},
                           std::move(step_token_ids)));
      }
    } else {
      for (int j = 0; j < num_output_candidates; ++j) {
        if (!flushed_texts[j].empty()) {
          final_texts[j] += flushed_texts[j];
          final_token_ids[j].insert(
              final_token_ids[j].end(),
              run_one_step->GetResultTokenIds()[j].begin(),
              run_one_step->GetResultTokenIds()[j].end());
        }
      }
    }
  }

  int num_decode_steps =
      executor.GetCurrentStep().value() - executor_step_before_decode;
  if (benchmark_info.has_value()) {
    ABSL_RETURN_IF_ERROR(benchmark_info->TimeDecodeTurnEnd(
        num_decode_steps * num_output_candidates));
    record_executor_benchmark_info();
  }

  if (is_custom_sampling) {
    // For external sampling, the sampled tokens are provided by the sampler. We
    // must run one prefill to add the stop token as pending token in the LLM
    // Executor when stop condition is met.
    ABSL_RETURN_IF_ERROR(
        PrefillLastSampledTokens(executor, *decoded_ids, random_state));
  }

  if (is_streaming) {
    if (executor.GetCurrentStep().value() >= max_num_tokens) {
      return Responses(TaskState::kMaxNumTokensReached);
    }
    return Responses(TaskState::kDone);
  }

  // Finalize scores for non-streaming custom sampling.
  if (is_custom_sampling) {
    for (int j = 0; j < num_output_candidates; ++j) {
      if (num_decoded_tokens[j] > 0) {
        final_scores[j] = accumulated_scores[j] / num_decoded_tokens[j];
      } else {
        final_scores[j] = -std::numeric_limits<float>::infinity();
      }
    }
  }
  TaskState task_state = executor.GetCurrentStep().value() >= max_num_tokens
                             ? TaskState::kMaxNumTokensReached
                             : TaskState::kDone;
  return Responses(std::move(task_state), std::move(final_texts),
                   std::move(final_scores), /*token_lengths=*/{},
                   std::move(final_token_ids));
}

absl::StatusOr<Responses> Score(
    LlmExecutor& executor, Tokenizer& tokenizer,
    const std::vector<absl::string_view>& target_texts, const float temperature,
    litert::TensorBuffer decoded_ids, bool store_token_lengths,
    absl::Span<const int> output_vocab_token_ids) {
  const int num_output_candidates = target_texts.size();
  const int max_num_tokens = TryGetMaxNumTokens(executor);
  std::vector<std::vector<int>> ids_for_each_target_in_batch;
  ids_for_each_target_in_batch.reserve(target_texts.size());
  int max_num_tokens_of_target_texts = 0;
  for (const auto& target : target_texts) {
    ABSL_ASSIGN_OR_RETURN(std::vector<int> ids,
                          tokenizer.TextToTokenIds(target));
    max_num_tokens_of_target_texts =
        std::max(max_num_tokens_of_target_texts, static_cast<int>(ids.size()));
    ids_for_each_target_in_batch.push_back(std::move(ids));
  }
  if (max_num_tokens_of_target_texts >= max_num_tokens) {
    return ContextLimitReachedError(
        absl::StrCat("Input token ids are too long. "
                     "Exceeding the maximum number of tokens allowed: ",
                     max_num_tokens_of_target_texts, " >= ", max_num_tokens));
  }
  if (auto current_step = executor.GetCurrentStep();
      current_step.ok() &&
      *current_step + max_num_tokens_of_target_texts > max_num_tokens) {
    return ContextLimitReachedError(absl::StrCat(
        "Not enough space left in the context window to score target: ",
        *current_step, " tokens in the context + ",
        max_num_tokens_of_target_texts, " target tokens > ", max_num_tokens,
        " max number of tokens."));
  }

  const int expected_logits_vocab_size =
      static_cast<int>(output_vocab_token_ids.size());
  std::vector<std::vector<int>> mapped_ids_for_each_target_in_batch;
  if (!output_vocab_token_ids.empty()) {
    if (absl::StatusOr<int> vocab_size = executor.GetVocabSize();
        vocab_size.ok() && *vocab_size != expected_logits_vocab_size) {
      return absl::InvalidArgumentError(absl::StrCat(
          "output_vocab_token_ids size (", expected_logits_vocab_size,
          ") does not match model logits dimension (", *vocab_size, ")."));
    }
    ABSL_ASSIGN_OR_RETURN(
        mapped_ids_for_each_target_in_batch,
        MapTargetIdsToOutputVocab(ids_for_each_target_in_batch,
                                  output_vocab_token_ids));
  }

  // Several single-token targets are all scored from one decode step.
  const bool all_targets_single_token = std::all_of(
      ids_for_each_target_in_batch.begin(), ids_for_each_target_in_batch.end(),
      [](const std::vector<int>& ids) { return ids.size() == 1; });
  if (num_output_candidates > 1 && all_targets_single_token) {
    LITERT_ASSIGN_OR_RETURN(auto decoded_ids_type, decoded_ids.TensorType());
    const auto decoded_ids_dims = decoded_ids_type.Layout().Dimensions();
    if (!decoded_ids_dims.empty() && decoded_ids_dims[0] == 1) {
      return ScoreSingleTokenTargets(
          executor, std::move(ids_for_each_target_in_batch), temperature,
          std::move(decoded_ids), store_token_lengths,
          mapped_ids_for_each_target_in_batch, expected_logits_vocab_size);
    }
  }

  std::optional<BenchmarkInfo> benchmark_info;
  // Create a dummy StopTokenDetector as it's not used in ScoreCustomSampling.
  StopTokenDetector dummy_stop_token_detector(num_output_candidates);
  ABSL_ASSIGN_OR_RETURN(
      auto run_one_step,
      DecodeOneStep::Create(&executor, &tokenizer,
                            /*num_output_candidates=*/num_output_candidates,
                            dummy_stop_token_detector, benchmark_info,
                            /*sampler=*/nullptr, /*random_state=*/nullptr,
                            RepetitionPenaltyConfig::Default(),
                            NoRepeatNgramConfig::Default(),
                            SuppressTokensConfig::Default(),
                            /*constraint=*/nullptr));

  // The scores for each candidate. The scores are accumulated over the course
  // of the decoding process.
  std::vector<float> scores(num_output_candidates);
  std::vector<std::vector<float>> token_scores(num_output_candidates);
  // We support multiple targets by padding the targets with a null token which
  // does not exist in the vocabulary and thus does not contribute to the
  // perplexity.
  std::vector<int> decoded_ids_for_each_target_in_batch(num_output_candidates,
                                                        0);
  std::vector<int> score_ids_for_each_target_in_batch(num_output_candidates, 0);
  for (int i = 0; i < max_num_tokens_of_target_texts; ++i) {
    for (int j = 0; j < num_output_candidates; ++j) {
      const int size_of_jth_target = ids_for_each_target_in_batch[j].size();
      if (i < size_of_jth_target) {
        decoded_ids_for_each_target_in_batch[j] =
            ids_for_each_target_in_batch[j][i];
        score_ids_for_each_target_in_batch[j] =
            mapped_ids_for_each_target_in_batch.empty()
                ? ids_for_each_target_in_batch[j][i]
                : mapped_ids_for_each_target_in_batch[j][i];
      } else {
        // Pad the target with a null token. Ignore the result at this step.
        decoded_ids_for_each_target_in_batch[j] = 0;
        score_ids_for_each_target_in_batch[j] = 0;
      }
    }
    LITERT_ASSIGN_OR_RETURN(auto decoded_ids_copy, decoded_ids.Duplicate());
    ABSL_ASSIGN_OR_RETURN(std::vector<float> step_log_likelihoods,
                          run_one_step->RunScoreStep(
                              temperature, decoded_ids_for_each_target_in_batch,
                              score_ids_for_each_target_in_batch,
                              std::move(decoded_ids_copy),
                              expected_logits_vocab_size));
    for (int j = 0; j < num_output_candidates; ++j) {
      const int size_of_jth_target = ids_for_each_target_in_batch[j].size();
      // Only add the log likelihood of the non-padded tokens to the score.
      if (i < size_of_jth_target) {
        scores[j] += step_log_likelihoods[j];
        token_scores[j].push_back(step_log_likelihoods[j]);
      }
    }
  }
  std::vector<int> token_lengths;
  if (store_token_lengths) {
    // Store the token lengths of the target texts for each candidate into
    // `Responses`. This is optional.
    token_lengths.reserve(num_output_candidates);
    for (int j = 0; j < num_output_candidates; ++j) {
      token_lengths.push_back(ids_for_each_target_in_batch[j].size());
    }
  }
  auto responses = Responses(TaskState::kDone, /*response_texts=*/{},
                             std::move(scores), std::move(token_lengths),
                             std::move(ids_for_each_target_in_batch));
  responses.GetMutableTokenScores() = std::move(token_scores);
  return responses;
}

}  // namespace litert::lm::Tasks
