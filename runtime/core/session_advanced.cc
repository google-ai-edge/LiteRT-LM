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

#include "runtime/core/session_advanced.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/log/log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert  // IWYU pragma: keep
#include "runtime/core/session_utils.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/framework/resource_management/execution_manager.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/runtime_debugger.h"
#include "runtime/util/status_macros.h"  // IWYU pragma: keep
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {
namespace {

using TaskController = SessionInterface::TaskController;

// Text scoring takes one target, or several targets that are each a single
// token, which are all scored from the same decode step. Several targets need a
// session with one output candidate, so that the decode step has one row.
absl::Status ValidateScoringTargets(
    const std::vector<absl::string_view>& target_text,
    support::Tokenizer& tokenizer, int num_output_candidates) {
  if (target_text.empty()) {
    return absl::InvalidArgumentError("Target text must not be empty.");
  }
  if (target_text.size() == 1) {
    return absl::OkStatus();
  }
  if (num_output_candidates != 1) {
    return absl::InvalidArgumentError(
        "Scoring several target texts requires num_output_candidates == 1.");
  }
  const bool all_single_token =
      std::all_of(target_text.begin(), target_text.end(),
                  [&tokenizer](absl::string_view text) {
                    absl::StatusOr<support::TokenIds> token_ids =
                        tokenizer.TextToTokenIds(text);
                    return token_ids.ok() && token_ids->size() == 1;
                  });
  if (!all_single_token) {
    return absl::InvalidArgumentError(
        "Target text size should be 1 unless every target text is a single "
        "token.");
  }
  return absl::OkStatus();
}

// Returns whether `task_state` is the end state of a task that was cancelled,
// either directly or because a task it depends on was cancelled.
bool IsTaskCancelled(TaskState task_state) {
  return task_state == TaskState::kCancelled ||
         task_state == TaskState::kDependentTaskCancelled;
}

// Returns the status of a blocking call whose task was cancelled.
absl::Status TaskCancelledError() {
  return absl::CancelledError("Task cancelled");
}

}  // namespace

absl::Status SessionAdvanced::CheckNotCancelled() const {
  if (process_cancelled_.load(std::memory_order_acquire)) {
    // Callers match on this text (e.g. "cancelled"); keep it stable.
    return absl::FailedPreconditionError(
        "Session was cancelled by CancelProcess(); delete it.");
  }
  return absl::OkStatus();
}

void SessionAdvanced::CancelProcess() {
  ABSL_VLOG(1) << "SessionAdvanced::CancelProcess";
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    ABSL_LOG(ERROR) << "Execution manager is not available.";
    return;
  }
  // A task counts as in flight until its last callback returns, so a cancel
  // between two tasks of a call (e.g. after the prefill of
  // GenerateContentStream and before its decode starts) still interrupts it.
  if (!execution_manager_lock->HasActiveTasks(session_id_)) {
    ABSL_LOG(WARNING) << "Ignoring CancelProcess() on session " << session_id_
                      << ": nothing is running.";
    return;
  }
  CancelInFlightWork();
}

void SessionAdvanced::CancelIfSessionCancelled(
    std::atomic<bool>& task_cancelled) const {
  if (process_cancelled_.load(std::memory_order_acquire)) {
    task_cancelled.store(true, std::memory_order_release);
  }
}

void SessionAdvanced::CancelInFlightWork() {
  process_cancelled_.store(true, std::memory_order_release);
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    ABSL_LOG(ERROR) << "Execution manager is not available.";
    return;
  }
  auto status = execution_manager_lock->CancelAllTasksInSession(session_id_);
  if (!status.ok()) {
    ABSL_LOG(ERROR) << "Failed to cancel all tasks in session: " << status;
  }
}

// static
absl::StatusOr<std::unique_ptr<SessionAdvanced>> SessionAdvanced::Create(
    std::weak_ptr<ExecutionManager> execution_manager,
    support::Tokenizer* absl_nonnull tokenizer,
    const SessionConfig& session_config,
    std::optional<BenchmarkInfo> benchmark_info,
    std::atomic<int>* living_sessions_count, const Engine* engine) {
  auto execution_manager_lock = execution_manager.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }
  SessionConfig config = session_config;
  if (benchmark_info.has_value() &&
      benchmark_info->GetBenchmarkParams().num_prefill_tokens() > 0 &&
      config.GetApplyPromptTemplateInSession()) {
    ABSL_LOG(INFO) << "Benchmark has num_prefill_tokens > 0; forcing "
                      "apply_prompt_template_in_session to false.";
    config.SetApplyPromptTemplateInSession(false);
  }
  ABSL_ASSIGN_OR_RETURN(
      auto session_id,
      execution_manager_lock->RegisterNewSession(config, benchmark_info));
  ABSL_ASSIGN_OR_RETURN(auto session_info_,
                        execution_manager_lock->GetSessionInfo(session_id));
  return absl::WrapUnique(new SessionAdvanced(
      session_id, execution_manager, tokenizer, session_info_,
      /*session_state=*/SessionState::kFresh,
      /*last_task_ids=*/{}, living_sessions_count, engine));
}

absl::AnyInvocable<void(absl::StatusOr<Responses>)>
SessionAdvanced::ForgetPrefillIfInputDoesNotFit(
    TaskId task_id,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
  return [this, task_id, state_before_prefill = session_state_,
          task_ids_before_prefill = last_task_ids_,
          callback = std::move(callback)](
             absl::StatusOr<Responses> responses) mutable {
    if (absl::IsResourceExhausted(responses.status())) {
      absl::MutexLock lock(mutex_);
      if (last_task_ids_.size() == 1 && last_task_ids_.contains(task_id)) {
        session_state_ = state_before_prefill;
        last_task_ids_ = std::move(task_ids_before_prefill);
      }
    }
    if (callback != nullptr) {
      callback(std::move(responses));
    }
  };
}

absl::Status SessionAdvanced::RunPrefill(
    const std::vector<InputData>& contents) {
  auto status = std::make_shared<absl::Status>(absl::OkStatus());
  ABSL_RETURN_IF_ERROR(
      RunPrefillAsync(contents, [status](absl::StatusOr<Responses> responses) {
        if (responses.ok() && IsTaskCancelled(responses->GetTaskState())) {
          *status = TaskCancelledError();
        } else {
          *status = responses.status();
        }
      }).status());
  // Waits on the session, whose timeout restarts on progress, rather than on
  // the task, whose timeout is a total deadline.
  if (absl::Status wait_status = WaitUntilDone(); !wait_status.ok()) {
    CancelInFlightWork();
    return wait_status;
  }
  return *status;
}

absl::StatusOr<std::unique_ptr<TaskController>>
SessionAdvanced::RunPrefillAsync(
    const std::vector<InputData>& contents,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
  ABSL_RETURN_IF_ERROR(CheckNotCancelled());
  if (contents.empty()) {
    return absl::InvalidArgumentError("Input is empty.");
  }
  absl::MutexLock lock(mutex_);
  auto cancelled = std::make_shared<std::atomic<bool>>(false);

  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }

  std::vector<InputData> preprocessed_contents;
  if (session_info_->benchmark_info.has_value() &&
      session_info_->benchmark_info->GetBenchmarkParams().num_prefill_tokens() >
          0) {
    ABSL_ASSIGN_OR_RETURN(
        preprocessed_contents,
        PreprocessContents(contents, session_info_->session_config, *tokenizer_,
                           session_info_->benchmark_info));
  } else {
    bool is_first_turn = session_state_ == SessionState::kFresh;
    ContentType content_type;
    if (session_info_->session_config.GetApplyPromptTemplateInSession()) {
      content_type = (is_first_turn || session_state_ == SessionState::kDecoded)
                         ? ContentType::kFirst
                         : ContentType::kMiddle;
    } else {
      content_type = ContentType::kNA;
    }
    ABSL_ASSIGN_OR_RETURN(std::vector<InputData> templated_contents,
                          ApplyPromptTemplates(contents, content_type,
                                               session_info_->session_config,
                                               *tokenizer_, is_first_turn));
    ABSL_ASSIGN_OR_RETURN(
        preprocessed_contents,
        PreprocessContents(templated_contents, session_info_->session_config,
                           *tokenizer_, session_info_->benchmark_info));
  }
  ABSL_ASSIGN_OR_RETURN(auto task_id, execution_manager_lock->GetNewTaskId());
  ABSL_RETURN_IF_ERROR(execution_manager_lock->AddPrefillTask(
      session_id_, task_id, std::move(preprocessed_contents), last_task_ids_,
      cancelled, ForgetPrefillIfInputDoesNotFit(task_id, std::move(callback))));
  session_state_ = SessionState::kPrefilled;
  last_task_ids_ = {task_id};
  CancelIfSessionCancelled(*cancelled);

  return std::make_unique<AdvancedTaskController>(
      task_id, cancelled, execution_manager_, wait_timed_out_);
}

absl::StatusOr<std::unique_ptr<TaskController>>
SessionAdvanced::PrefillPreprocessedContents(
    std::vector<InputData> preprocessed_contents,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
  ABSL_RETURN_IF_ERROR(CheckNotCancelled());
  absl::MutexLock lock(mutex_);
  auto cancelled = std::make_shared<std::atomic<bool>>(false);
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }

  ABSL_ASSIGN_OR_RETURN(auto task_id, execution_manager_lock->GetNewTaskId());
  ABSL_RETURN_IF_ERROR(execution_manager_lock->AddPrefillTask(
      session_id_, task_id, std::move(preprocessed_contents), last_task_ids_,
      cancelled, ForgetPrefillIfInputDoesNotFit(task_id, std::move(callback))));
  session_state_ = SessionState::kPrefilled;
  last_task_ids_ = {task_id};
  CancelIfSessionCancelled(*cancelled);

  return std::make_unique<AdvancedTaskController>(
      task_id, cancelled, execution_manager_, wait_timed_out_);
}

absl::StatusOr<Responses> SessionAdvanced::RunDecode() {
  return RunDecode(DecodeConfig::CreateDefault());
}

absl::StatusOr<Responses> SessionAdvanced::RunDecode(
    const DecodeConfig& decode_config) {
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }

  struct DecodeSyncState {
    absl::StatusOr<Responses> collected_responses;
    int num_decode_tokens = 0;
  };
  auto state = std::make_shared<DecodeSyncState>();
  int num_candidates = session_info_->session_config.GetNumOutputCandidates();
  state->collected_responses =
      Responses(TaskState::kCreated,
                /*response_texts=*/std::vector<std::string>(num_candidates),
                /*scores=*/std::vector<float>(num_candidates),
                /*token_lengths=*/{},
                /*token_ids=*/std::vector<std::vector<int>>(num_candidates));
  auto decode_sync_callback = [state](absl::StatusOr<Responses> responses) {
    auto& collected_responses = state->collected_responses;
    if (!collected_responses.ok()) return;
    if (!responses.ok()) {
      collected_responses = responses.status();
      return;
    }
    collected_responses->SetTaskState(responses->GetTaskState());
    // If the task is not completed and there is no text or score, we can
    // return early.
    if (!IsTaskEndState(responses->GetTaskState()) &&
        responses->GetTexts().empty() && responses->GetScores().empty()) {
      return;
    }
    // Accumulating the scores if it is provided.
    if (collected_responses->GetMutableScores().size() ==
        responses->GetScores().size()) {
      for (int i = 0; i < responses->GetScores().size(); ++i) {
        collected_responses->GetMutableScores()[i] += responses->GetScores()[i];
      }
    }
    // Accumulating the texts.
    if (collected_responses->GetMutableTexts().size() ==
        responses->GetTexts().size()) {
      state->num_decode_tokens += 1;
      for (int i = 0; i < responses->GetTexts().size(); ++i) {
        collected_responses->GetMutableTexts()[i] += responses->GetTexts()[i];
      }
    } else if (!responses->GetTexts().empty()) {
      collected_responses = absl::InternalError(
          absl::StrCat("Decode responses size mismatch: ",
                       collected_responses->GetTexts().size(), " vs ",
                       responses->GetTexts().size()));
    }
    // Accumulating the token IDs.
    if (collected_responses->GetMutableTokenIds().size() ==
        responses->GetTokenIds().size()) {
      for (int i = 0; i < responses->GetTokenIds().size(); ++i) {
        collected_responses->GetMutableTokenIds()[i].insert(
            collected_responses->GetMutableTokenIds()[i].end(),
            responses->GetTokenIds()[i].begin(),
            responses->GetTokenIds()[i].end());
      }
    }
    // Normalizing the scores by the number of decode tokens if the task is
    // completed.
    if (IsTaskEndState(responses->GetTaskState())) {
      collected_responses->SetExecutorStats(responses->GetExecutorStats());
      for (int i = 0; i < responses->GetScores().size(); ++i) {
        collected_responses->GetMutableScores()[i] /=
            std::max(1, state->num_decode_tokens);
      }
    }
  };

  ABSL_RETURN_IF_ERROR(
      RunDecodeAsync(std::move(decode_sync_callback), decode_config).status());
  if (absl::Status wait_status = WaitUntilDone(); !wait_status.ok()) {
    CancelInFlightWork();
    return wait_status;
  }
  // A cancelled decode returns CANCELLED rather than the partial output.
  if (state->collected_responses.ok() &&
      IsTaskCancelled(state->collected_responses->GetTaskState())) {
    return TaskCancelledError();
  }
  return std::move(state->collected_responses);
}

absl::StatusOr<std::unique_ptr<TaskController>> SessionAdvanced::RunDecodeAsync(
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
  return RunDecodeAsync(std::move(callback), DecodeConfig::CreateDefault());
}

absl::StatusOr<std::unique_ptr<TaskController>> SessionAdvanced::RunDecodeAsync(
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
    const DecodeConfig& decode_config) {
  ABSL_RETURN_IF_ERROR(CheckNotCancelled());
  absl::MutexLock lock(mutex_);
  if (session_state_ != SessionState::kPrefilled) {
    return absl::InternalError("Session is not prefilled yet.");
  }

  auto cancelled = std::make_shared<std::atomic<bool>>(false);

  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }

  // We need to do a last prefill before initializing the decode, to make sure
  // the prompt is correctly set up for decode.
  if (session_info_->session_config.GetApplyPromptTemplateInSession()) {
    std::vector<InputData> contents;
    contents.emplace_back(InputText(""));
    ABSL_ASSIGN_OR_RETURN(
        std::vector<InputData> templated_contents,
        ApplyPromptTemplates(contents, ContentType::kLast,
                             session_info_->session_config, *tokenizer_,
                             /*is_first_turn=*/false));
    if (!templated_contents.empty()) {
      ABSL_ASSIGN_OR_RETURN(
          std::vector<InputData> preprocessed_contents,
          PreprocessContents(templated_contents, session_info_->session_config,
                             *tokenizer_, session_info_->benchmark_info));
      auto noop_callback = [](absl::StatusOr<Responses> responses) {};
      ABSL_ASSIGN_OR_RETURN(auto task_id,
                            execution_manager_lock->GetNewTaskId());
      ABSL_RETURN_IF_ERROR(execution_manager_lock->AddPrefillTask(
          session_id_, task_id, std::move(preprocessed_contents),
          last_task_ids_, cancelled, std::move(noop_callback)));
      last_task_ids_ = {task_id};
    }
  }
  session_state_ = SessionState::kDecoded;

  ABSL_ASSIGN_OR_RETURN(auto task_id, execution_manager_lock->GetNewTaskId());

  ABSL_RETURN_IF_ERROR(execution_manager_lock->AddDecodeTask(
      session_id_, task_id, last_task_ids_,
      decode_config.GetRepetitionPenaltyConfig(),
      decode_config.GetNoRepeatNgramConfig(),
      decode_config.GetSuppressTokensConfig().value_or(
          session_info_->session_config.GetSuppressTokensConfig()),
      decode_config.GetConstraint(), cancelled, std::move(callback),
      decode_config.GetMaxOutputTokens().value_or(
          session_info_->session_config.GetMaxOutputTokens()),
      decode_config.GetThinkingTokenBudget(),
      decode_config.GetThinkingStartTokenIds(),
      decode_config.GetThinkingEndTokenIds(),
      decode_config.GetDraftTokenIds(),
      decode_config.GetThinkingEmptyBodyEndTokenIds()));

  last_task_ids_ = {task_id};
  CancelIfSessionCancelled(*cancelled);

  return std::make_unique<AdvancedTaskController>(
      task_id, cancelled, execution_manager_, wait_timed_out_);
}

absl::StatusOr<Responses> SessionAdvanced::RunTextScoring(
    const std::vector<absl::string_view>& target_text,
    bool store_token_lengths) {
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }

  auto collected_responses = std::make_shared<absl::StatusOr<Responses>>();
  auto scoring_sync_callback =
      [collected_responses](absl::StatusOr<Responses> responses) {
        *collected_responses = std::move(responses);
      };

  ABSL_RETURN_IF_ERROR(RunTextScoringAsync(target_text,
                                           std::move(scoring_sync_callback),
                                           store_token_lengths)
                           .status());
  if (absl::Status wait_status = WaitUntilDone(); !wait_status.ok()) {
    CancelInFlightWork();
    return wait_status;
  }
  if (collected_responses->ok() &&
      IsTaskCancelled((*collected_responses)->GetTaskState())) {
    return TaskCancelledError();
  }
  return std::move(*collected_responses);
}

absl::StatusOr<std::unique_ptr<SessionInterface::TaskController>>
SessionAdvanced::RunTextScoringAsync(
    const std::vector<absl::string_view>& target_text,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
    bool store_token_lengths) {
  ABSL_RETURN_IF_ERROR(CheckNotCancelled());
  absl::MutexLock lock(mutex_);
  ABSL_RETURN_IF_ERROR(ValidateScoringTargets(
      target_text, *tokenizer_,
      session_info_->session_config.GetNumOutputCandidates()));
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }

  auto cancelled = std::make_shared<std::atomic<bool>>(false);
  ABSL_ASSIGN_OR_RETURN(auto task_id, execution_manager_lock->GetNewTaskId());
  ABSL_RETURN_IF_ERROR(execution_manager_lock->AddTextScoringTask(
      session_id_, task_id, last_task_ids_, target_text, store_token_lengths,
      cancelled, std::move(callback)));
  CancelIfSessionCancelled(*cancelled);

  return std::make_unique<AdvancedTaskController>(
      task_id, cancelled, execution_manager_, wait_timed_out_);
}

absl::StatusOr<Responses> SessionAdvanced::GenerateContent(
    const std::vector<InputData>& contents) {
  ABSL_RETURN_IF_ERROR(RunPrefill(contents));
  return RunDecode();
}

absl::Status SessionAdvanced::GenerateContentStream(
    const std::vector<InputData>& contents,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
  return GenerateContentStream(contents, std::move(callback),
                               DecodeConfig::CreateDefault());
}

absl::Status SessionAdvanced::GenerateContentStream(
    const std::vector<InputData>& contents,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
    const DecodeConfig& decode_config) {
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> prefill_callback =
      [this, decode_config, stream_callback = std::move(callback)](
          absl::StatusOr<Responses> prefill_responses) mutable {
        if (!prefill_responses.ok()) {
          stream_callback(prefill_responses.status());
          return;
        }
        if (prefill_responses->GetTaskState() == TaskState::kDone) {
          // Keep the callback reachable, so that the stream still ends if the
          // decode task cannot be started.
          auto shared_stream_callback = std::make_shared<
              absl::AnyInvocable<void(absl::StatusOr<Responses>)>>(
              std::move(stream_callback));
          auto decode_task_controller = RunDecodeAsync(
              [shared_stream_callback](absl::StatusOr<Responses> responses) {
                (*shared_stream_callback)(std::move(responses));
              },
              decode_config);
          if (!decode_task_controller.ok()) {
            ABSL_LOG(ERROR) << "Failed to start decode task: "
                            << decode_task_controller.status();
            // CancelProcess() called after the prefill finished ends the
            // in-flight stream with CANCELLED, like a cancelled decode.
            (*shared_stream_callback)(
                process_cancelled_.load(std::memory_order_acquire)
                    ? TaskCancelledError()
                    : decode_task_controller.status());
          }
        } else if (IsTaskEndState(prefill_responses->GetTaskState())) {
          stream_callback(absl::CancelledError(
              "Prefill task finished in cancelled state."));
        }
      };

  ABSL_ASSIGN_OR_RETURN(auto task_controller,
                        RunPrefillAsync(contents, std::move(prefill_callback)));

  return absl::OkStatus();
}

absl::StatusOr<BenchmarkInfo> SessionAdvanced::GetBenchmarkInfo() {
  // Intentionally does not acquire `mutex_`: `session_info_` is an immutable
  // pointer and `mutex_` does not guard `benchmark_info` contents. More
  // importantly, this method is called from streaming callbacks that run on
  // the execution thread while it holds the executor lock, whereas
  // `SaveCheckpoint`/`RewindToStep`/`RestoreContext` acquire the executor lock
  // while holding `mutex_`. Taking `mutex_` here creates a lock-order inversion
  // that can deadlock.
  if (session_info_->benchmark_info.has_value()) {
    return session_info_->benchmark_info.value();
  }
  return absl::InternalError(
      "Benchmark is not enabled. Please make sure the BenchmarkParams is set "
      "in the EngineSettings.");
}

absl::StatusOr<BenchmarkInfo*> SessionAdvanced::GetMutableBenchmarkInfo() {
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }
  return execution_manager_lock->GetMutableBenchmarkInfo(session_id_);
}

absl::StatusOr<std::unique_ptr<SessionInterface>> SessionAdvanced::Clone() {
  ABSL_RETURN_IF_ERROR(CheckNotCancelled());
  auto status = std::make_shared<absl::Status>(absl::OkStatus());
  std::unique_ptr<SessionInterface> session;
  {
    absl::MutexLock lock(mutex_);
    ABSL_ASSIGN_OR_RETURN(
        session,
        CloneAsyncLocked([status](absl::StatusOr<Responses> responses) {
          if (responses.ok() && IsTaskCancelled(responses->GetTaskState())) {
            *status = TaskCancelledError();
          } else {
            *status = responses.status();
          }
        }));
  }
  if (absl::Status wait_status = session->WaitUntilDone(); !wait_status.ok()) {
    // `CloneAsyncLocked()` always creates a `SessionAdvanced`.
    static_cast<SessionAdvanced*>(session.get())->CancelInFlightWork();
    return wait_status;
  }
  ABSL_RETURN_IF_ERROR(*status);
  return session;
}

absl::StatusOr<std::unique_ptr<SessionInterface>> SessionAdvanced::CloneAsync(
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
  ABSL_RETURN_IF_ERROR(CheckNotCancelled());
  absl::MutexLock lock(mutex_);
  return CloneAsyncLocked(std::move(callback));
}

absl::StatusOr<std::unique_ptr<SessionInterface>>
SessionAdvanced::CloneAsyncLocked(
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }

  ABSL_ASSIGN_OR_RETURN(auto task_id, execution_manager_lock->GetNewTaskId());

  ABSL_ASSIGN_OR_RETURN(
      auto session_id,
      execution_manager_lock->RegisterNewSession(
          session_info_->session_config, session_info_->benchmark_info));

  auto cancelled = std::make_shared<std::atomic<bool>>(false);
  ABSL_RETURN_IF_ERROR(execution_manager_lock->AddCloneSessionTask(
      session_id_, task_id, last_task_ids_, session_id, cancelled,
      std::move(callback)));
  CancelIfSessionCancelled(*cancelled);

  last_task_ids_ = {task_id};

  ABSL_ASSIGN_OR_RETURN(auto session_info,
                        execution_manager_lock->GetSessionInfo(session_id));

  return absl::WrapUnique(new SessionAdvanced(
      session_id, execution_manager_, tokenizer_, session_info, session_state_,
      last_task_ids_, living_sessions_count_, engine_));
}

SessionAdvanced::~SessionAdvanced() {
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    ABSL_LOG(ERROR) << "Execution manager is not available.";
    return;
  }
  if (wait_timed_out_->load(std::memory_order_acquire)) {
    ABSL_LOG(WARNING)
        << "Session " << session_id_
        << " already timed out waiting for in-flight tasks; cancelling and "
           "releasing without waiting again.";
    execution_manager_lock->CancelAllTasksInSession(session_id_).IgnoreError();
  } else {
    if (execution_manager_lock->HasActiveTasks(session_id_)) {
      ABSL_LOG(WARNING)
          << "Session " << session_id_
          << " destroyed before in-flight tasks finished; waiting for "
             "completion before releasing the session.";
    }
    if (absl::Status wait_status = execution_manager_lock->WaitUntilSessionDone(
            session_id_, Engine::kDefaultTimeout);
        !wait_status.ok()) {
      ABSL_LOG(WARNING)
          << "Waiting for in-flight tasks during ~SessionAdvanced() failed: "
          << wait_status;
      execution_manager_lock->CancelAllTasksInSession(session_id_)
          .IgnoreError();
    }
  }
  auto status = execution_manager_lock->ReleaseSession(session_id_);
  if (!status.ok()) {
    ABSL_LOG(ERROR) << "Error occurred when releasing session: " << status;
  }
  if (living_sessions_count_) {
    (*living_sessions_count_)--;
  }
}

absl::Status SessionAdvanced::SaveCheckpoint(absl::string_view label) {
  ABSL_RETURN_IF_ERROR(CheckNotCancelled());
  absl::MutexLock lock(mutex_);
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }
  ABSL_ASSIGN_OR_RETURN(int current_step,
                        execution_manager_lock->GetCurrentStep(*session_info_));
  checkpoint_map_[label] = {current_step, session_state_, last_task_ids_};
  return absl::OkStatus();
}

absl::Status SessionAdvanced::RewindToCheckpoint(absl::string_view label) {
  ABSL_RETURN_IF_ERROR(CheckNotCancelled());
  absl::MutexLock lock(mutex_);

  // Look up the checkpoint step.
  auto it = checkpoint_map_.find(label);
  if (it == checkpoint_map_.end()) {
    return absl::NotFoundError(absl::StrCat("Checkpoint not found: ", label));
  }
  int target_step = it->second.step;
  session_state_ = it->second.state;
  // Restore the task dependencies. This is necessary to prevent task-dependency
  // errors when a task is failed before the rewind. Otherwise, if the task
  // failed, because of the dependency chain, all tasks after the rewind point
  // would be considered as failed then finished immediately.
  last_task_ids_ = it->second.last_task_ids;

  // Remove all checkpoints after the current step.
  absl::erase_if(checkpoint_map_, [target_step](const auto& pair) {
    return pair.second.step > target_step;
  });

  // Get the execution manager and set the current step.
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }
  return execution_manager_lock->SetCurrentStep(session_id_, target_step);
}

absl::Status SessionAdvanced::SaveContext(absl::string_view label) {
  ABSL_RETURN_IF_ERROR(CheckNotCancelled());
  absl::MutexLock lock(mutex_);
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }
  ABSL_ASSIGN_OR_RETURN(int current_step,
                        execution_manager_lock->GetCurrentStep(*session_info_));
  // Release the context saved with the same label first, so that it is not
  // alive at the same time as the new one (e.g. two copies of the NPU
  // executor's ring buffer KV cache).
  if (auto it = checkpoint_map_.find(label); it != checkpoint_map_.end()) {
    it->second.processed_context.reset();
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ProcessedContext> processed_context,
                        execution_manager_lock->SaveContext(*session_info_));
  checkpoint_map_[label] = {current_step, session_state_, last_task_ids_,
                            std::move(processed_context)};
  return absl::OkStatus();
}

absl::Status SessionAdvanced::RestoreContext(absl::string_view label) {
  ABSL_RETURN_IF_ERROR(CheckNotCancelled());
  absl::MutexLock lock(mutex_);

  // Look up the checkpoint step.
  auto it = checkpoint_map_.find(label);
  if (it == checkpoint_map_.end()) {
    return absl::NotFoundError(absl::StrCat("Checkpoint not found: ", label));
  }
  if (it->second.processed_context == nullptr) {
    return absl::FailedPreconditionError(
        absl::StrCat("Checkpoint does not contain context: ", label));
  }
  int target_step = it->second.step;
  session_state_ = it->second.state;
  // Restore the task dependencies. This is necessary to prevent task-dependency
  // errors when a task is failed before the rewind. Otherwise, if the task
  // failed, because of the dependency chain, all tasks after the rewind point
  // would be considered as failed then finished immediately.
  last_task_ids_ = it->second.last_task_ids;
  std::unique_ptr<ProcessedContext> processed_context =
      std::move(it->second.processed_context);
  checkpoint_map_.erase(it);

  // Remove all checkpoints after the current step.
  absl::erase_if(checkpoint_map_, [target_step](const auto& pair) {
    return pair.second.step > target_step;
  });

  // Get the execution manager, set the current step, and restore context.
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }
  ABSL_RETURN_IF_ERROR(
      execution_manager_lock->SetCurrentStep(session_id_, target_step));
  return execution_manager_lock->RestoreContext(session_id_,
                                                std::move(processed_context));
}

absl::Status SessionAdvanced::RewindToStep(int step) {
  ABSL_RETURN_IF_ERROR(CheckNotCancelled());
  absl::MutexLock lock(mutex_);
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }
  if (step > 0) {
    session_state_ = SessionState::kPrefilled;
  } else {
    session_state_ = SessionState::kFresh;
  }

  // Break dependency chain on raw step rewind. This is necessary to prevent
  // task-dependency errors when a task is failed before the rewind. Otherwise,
  // if the task failed, because of the dependency chain, all tasks after the
  // rewind point would be considered as failed then finished immediately.
  last_task_ids_.clear();

  // Remove all checkpoints after the current step.
  absl::erase_if(checkpoint_map_,
                 [step](const auto& pair) { return pair.second.step > step; });

  return execution_manager_lock->SetCurrentStep(session_id_, step);
}

absl::StatusOr<int> SessionAdvanced::GetCurrentStep() const {
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }
  return execution_manager_lock->GetCurrentStep(*session_info_);
}

std::optional<SessionDebugInfo> SessionAdvanced::GetSessionDebugInfo() const {
  auto execution_manager_lock = execution_manager_.lock();
  if (execution_manager_lock == nullptr ||
      !execution_manager_lock->IsDebuggerEnabled()) {
    return std::nullopt;
  }
  SessionDebugInfo debug_info;
  debug_info.capture_dir = RuntimeDebugger::GetSessionCaptureDir(session_id_);
  return debug_info;
}

absl::Status SessionAdvanced::DeleteDebugCaptures() {
  // Holding `mutex_` blocks new tasks of this session from being created while
  // its captures are being deleted.
  absl::MutexLock lock(mutex_);
  std::shared_ptr<ExecutionManager> execution_manager =
      execution_manager_.lock();
  if (execution_manager == nullptr) {
    return absl::FailedPreconditionError("Execution manager is not available.");
  }
  return execution_manager->DeleteSessionDebugCaptures(session_id_);
}

absl::StatusOr<const ::litert::Environment*> SessionAdvanced::GetEnvironment()
    const {
  if (engine_ == nullptr) {
    return absl::NotFoundError("Engine is not available.");
  }
  return engine_->GetEnvironment();
}

}  // namespace litert::lm
