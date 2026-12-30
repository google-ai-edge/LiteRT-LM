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

#include "runtime/framework/resource_management/threaded_execution_manager.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/no_repeat_ngram_config.h"
#include "runtime/components/constrained_decoding/repetition_penalty_config.h"
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler.h"
#include "runtime/components/sampler_factory.h"
#include "runtime/components/stop_token_detector.h"
#include "runtime/core/tasks.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/audio/audio_executor.h"
#include "runtime/executor/audio/audio_executor_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/vision/vision_executor.h"
#include "runtime/executor/vision/vision_executor_settings.h"
#include "runtime/framework/resource_management/execution_manager.h"
#include "runtime/framework/resource_management/resource_manager.h"
#include "runtime/framework/thread_options.h"
#include "runtime/framework/threadpool.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/executor_data_util.h"
#include "runtime/util/runtime_debugger.h"
#include "runtime/util/status_macros.h"
#include "runtime/util/tensor_buffer_util.h"

namespace litert::lm {
namespace {

// The execution thread runs the model. YNNPACK puts buffers of up to 64 KiB on
// the stack and can nest many of them, which overflows the 512 KiB default
// stack of a secondary thread on Apple platforms. Unused stack pages take no
// memory.
constexpr size_t kExecutionThreadStackSize = 1024 * 1024;

struct ActiveCallbackContext {
  const ThreadedExecutionManager* runner = nullptr;
  const std::vector<TaskId>* task_ids = nullptr;
  const std::vector<SessionId>* session_ids = nullptr;
};

// Tracks the callback closure currently executing on this thread so re-entrant
// WaitUntilDone / WaitUntilSessionDone calls do not self-deadlock.
thread_local ActiveCallbackContext active_callback_context;

// Makes the last token of the context that `executor` holds the token that the
// next decode of the session starts from. After a prefill, that is the last
// token of the prefill; after a rewind, it is the last token that remains.
// That token can be one that a decode sampled: a decode ends with its last
// sampled token as the pending input token of the executor.
// An external sampler takes this token from the session, not from the
// executor, so it has to follow every change of the context.
absl::Status UpdateLastPrefillTokenId(LlmExecutor& executor,
                                      SessionInfo& session_info) {
  ABSL_ASSIGN_OR_RETURN(const int current_step, executor.GetCurrentStep());
  if (current_step <= 0) {
    // An empty context has no token to start from, like a new session.
    session_info.last_prefill_token_id = 0;
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(const ProcessedTokens* processed_tokens,
                        executor.GetProcessedTokens());
  const std::vector<int> token_ids =
      processed_tokens->GetTokenAtStep(current_step - 1);
  if (token_ids.empty()) {
    return absl::InternalError(
        absl::StrCat("The executor is at step ", current_step,
                     ", but it holds no token for the step before it."));
  }
  // A decode step holds one token per output candidate. The session continues
  // from the first candidate, like the compiled model executor when it
  // prefills after a decode.
  session_info.last_prefill_token_id = token_ids[0];
  return absl::OkStatus();
}

}  // namespace

ThreadedExecutionManager::ThreadedExecutionManager(
    Tokenizer* absl_nonnull tokenizer,
    std::unique_ptr<ResourceManager> absl_nonnull resource_manager,
    ::litert::Environment* absl_nullable litert_env,
    std::shared_ptr<RuntimeDebugger> absl_nullable runtime_debugger)
    : tokenizer_(std::move(tokenizer)),
      resource_manager_(std::move(resource_manager)),
      litert_env_(litert_env),
      runtime_debugger_(std::move(runtime_debugger)) {
  execution_thread_pool_ = std::make_unique<ThreadPool>(
      /*name_prefix=*/"execution_thread_pool",
      /*max_num_threads=*/1,
      ThreadOptions().set_stack_size(kExecutionThreadStackSize));
  callback_thread_pool_ =
      std::make_unique<ThreadPool>(/*name_prefix=*/"callback_thread_pool",
                                   /*max_num_threads=*/1);
}

ThreadedExecutionManager::~ThreadedExecutionManager() {
  WaitUntilAllDone(Engine::kDefaultTimeout).IgnoreError();
  {
    absl::MutexLock lock(session_and_task_lookup_mutex_);

    if (!session_lookup_.empty()) {
      ABSL_LOG(ERROR) << "Not all sessions are released before the execution "
                         "manager is destroyed.";
    }

    absl::erase_if(task_lookup_, [](const auto& kv) {
      return IsTaskEndState(kv.second.task_state);
    });

    if (!task_lookup_.empty()) {
      ABSL_LOG(ERROR)
          << "Not all tasks are done before the execution manager is "
             "destroyed.";
      for (const auto& [task_id, task_info] : task_lookup_) {
        ABSL_LOG(ERROR) << "Task " << task_id
                        << " is not done. State: " << task_info.task_state;
      }
    }
  }

  // Workaround to avoid nonnull warning when releasing the resources.
  std::unique_ptr<ThreadPool> execution_thread_pool =
      std::move(execution_thread_pool_);
  execution_thread_pool.reset();

  std::unique_ptr<ThreadPool> callback_thread_pool =
      std::move(callback_thread_pool_);
  callback_thread_pool.reset();

  std::unique_ptr<ResourceManager> resource_manager =
      std::move(resource_manager_);
  resource_manager.reset();
}

absl::StatusOr<SessionId> ThreadedExecutionManager::RegisterNewSession(
    SessionConfig session_config, std::optional<BenchmarkInfo> benchmark_info) {
  ABSL_ASSIGN_OR_RETURN(
      auto context_handler,
      resource_manager_->CreateContextHandler(session_config));
  std::unique_ptr<Sampler> sampler;
  if (session_config.UseExternalSampler()) {
    if (session_config.GetSamplerBackend() != Backend::CPU) {
      return absl::InvalidArgumentError(
          "External sampler currently only supports CPU backend.");
    }
    ABSL_ASSIGN_OR_RETURN(
        sampler,
        CreateSampler(
            session_config.GetSamplerBackend(),
            session_config.GetNumOutputCandidates(),
            session_config.GetSamplerParams(),
            litert_env_ == nullptr
                ? std::nullopt
                : std::optional<
                      std::reference_wrapper<const ::litert::Environment>>(
                      *litert_env_)));
  }
  auto stop_token_detector = std::make_unique<StopTokenDetector>(1);
  for (const auto& stop_token_sequence : session_config.GetStopTokenIds()) {
    auto status =
        stop_token_detector->AddStopTokenSequence(stop_token_sequence);
    if (!status.ok()) {
      ABSL_LOG(ERROR) << "Failed to add stop token sequence: " << status;
    }
  }
  // Read before `session_config` is moved into the session info.
  const int sampler_seed = session_config.GetSamplerParams().seed();
  SessionId session_id = next_session_id_.fetch_add(1);
  auto session_info = std::make_shared<SessionInfo>(SessionInfo{
      .session_config = std::move(session_config),
      .context_handler = std::move(context_handler),
      .sampler = std::move(sampler),
      .random_state = RandomState::FromSeed(sampler_seed),
      .stop_token_detector = std::move(stop_token_detector),
      .benchmark_info = std::move(benchmark_info),
  });
  if (session_info->session_config.AudioModalityEnabled()) {
    ABSL_RETURN_IF_ERROR(resource_manager_->TryLoadingAudioExecutor());
  }
  if (session_info->session_config.VisionModalityEnabled()) {
    ABSL_RETURN_IF_ERROR(resource_manager_->TryLoadingVisionExecutor());
  }
  {
    absl::MutexLock lock(session_and_task_lookup_mutex_);
    if (session_lookup_.contains(session_id)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Session ", session_id, " already exists in session list."));
    }
    session_lookup_.insert({session_id, std::move(session_info)});
    if (runtime_debugger_ != nullptr) {
      runtime_debugger_->RegisterDebugSession(session_id);
    }
  }
  return session_id;
}

absl::Status ThreadedExecutionManager::ReleaseSession(SessionId session_id) {
  bool should_reset_audio = false;
  bool should_reset_current_handler = false;
  {
    absl::MutexLock lock(session_and_task_lookup_mutex_);
    const auto it = session_lookup_.find(session_id);
    if (it == session_lookup_.end()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Session ", session_id, " not found in session list."));
    }
    if (it->second->is_released != nullptr) {
      it->second->is_released->store(true, std::memory_order_release);
    }
    // If the session is the only session and it is audio modality enabled, we
    // need to reset the audio executor, so the streaming audio executor would
    // have a clean state for the next usage.
    should_reset_audio =
        it->second->session_config.AudioModalityEnabled() &&
        session_lookup_.size() == 1;
    absl::erase_if(task_lookup_, [session_id](const auto& kv) {
      return kv.second.session_id == session_id;
    });
    if (runtime_debugger_ != nullptr) {
      runtime_debugger_->UnregisterDebugSession(session_id);
    }
    session_lookup_.erase(it);
    should_reset_current_handler = session_lookup_.empty();
  }
  // Release `session_and_task_lookup_mutex_` before calling into
  // `resource_manager_` so lock acquisition always follows the order
  // `ResourceManager` mutexes -> `session_and_task_lookup_mutex_` (matching
  // streaming decode callbacks that may call back into
  // `ThreadedExecutionManager` while `executor_mutex_` is held).
  absl::Status audio_reset_status = absl::OkStatus();
  if (should_reset_audio) {
    auto audio_executor = resource_manager_->AcquireAudioExecutor();
    if (audio_executor.ok()) {
      bool is_empty = false;
      {
        absl::MutexLock lock(session_and_task_lookup_mutex_);
        is_empty = session_lookup_.empty();
      }
      if (is_empty) {
        (*audio_executor)->Reset().IgnoreError();
      }
    } else {
      audio_reset_status = audio_executor.status();
    }
  }
  if (should_reset_current_handler) {
    resource_manager_->ResetCurrentHandlerIf([this]() {
      absl::MutexLock lock(session_and_task_lookup_mutex_);
      return session_lookup_.empty();
    });
  }
  return audio_reset_status;
}

absl::Status ThreadedExecutionManager::UpdateGpuEnableMetalResidencySet(
    bool enable_metal_residency_set) {
  return resource_manager_->UpdateGpuEnableMetalResidencySet(
      enable_metal_residency_set);
}

absl::Status ThreadedExecutionManager::CancelAllTasksInSession(
    SessionId session_id) {
  absl::MutexLock lock(session_and_task_lookup_mutex_);
  if (!session_lookup_.contains(session_id)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Session ", session_id, " not found in session list."));
  }
  for (TaskId task_id : session_lookup_.at(session_id)->active_tasks) {
    task_lookup_.at(task_id).cancelled->store(true);
  }
  return absl::OkStatus();
}

bool ThreadedExecutionManager::HasActiveTasks(SessionId session_id) const {
  const int current_callback_count =
      (active_callback_context.runner == this &&
       active_callback_context.session_ids != nullptr)
          ? static_cast<int>(std::count(
                active_callback_context.session_ids->begin(),
                active_callback_context.session_ids->end(), session_id))
          : 0;
  absl::MutexLock lock(session_and_task_lookup_mutex_);
  auto it = session_lookup_.find(session_id);
  if (it == session_lookup_.end()) {
    return false;
  }
  if (!it->second->active_tasks.empty()) {
    return true;
  }
  auto cb_it = pending_callback_sessions_.find(session_id);
  if (cb_it == pending_callback_sessions_.end()) {
    return false;
  }
  return cb_it->second > current_callback_count;
}

absl::StatusOr<std::shared_ptr<const SessionInfo>>
ThreadedExecutionManager::GetSessionInfo(SessionId session_id) {
  absl::MutexLock lock(session_and_task_lookup_mutex_);
  if (!session_lookup_.contains(session_id)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Session ", session_id, " not found in session list."));
  }
  return session_lookup_.at(session_id);
}

absl::StatusOr<BenchmarkInfo*>
ThreadedExecutionManager::GetMutableBenchmarkInfo(SessionId session_id) {
  absl::MutexLock lock(session_and_task_lookup_mutex_);
  if (!session_lookup_.contains(session_id)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Session ", session_id, " not found in session list."));
  }
  if (!session_lookup_.at(session_id)->benchmark_info.has_value()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Session ", session_id, " does not have benchmark info."));
  }
  return &session_lookup_.at(session_id)->benchmark_info.value();
}

absl::StatusOr<TaskId> ThreadedExecutionManager::GetNewTaskId() {
  return next_task_id_.fetch_add(1);
}

absl::Status ThreadedExecutionManager::CreateTask(
    SessionId session_id, TaskId task_id,
    absl::AnyInvocable<void()> absl_nonnull task,
    absl::flat_hash_set<TaskId> dependent_tasks,
    std::shared_ptr<std::atomic<bool>> absl_nonnull cancelled,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> absl_nonnull callback) {
  absl::MutexLock lock(session_and_task_lookup_mutex_);
  if (!session_lookup_.contains(session_id)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Session ", session_id, " not found in session list. Task ", task_id,
        " cannot be created."));
  }
  if (task_lookup_.contains(task_id)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Task ", task_id, " already exists in task list."));
  }

  TaskState task_state = TaskState::kCreated;
  for (auto it = dependent_tasks.begin(); it != dependent_tasks.end();) {
    TaskId dep_task_id = *it;

    bool erase_dependency = false;
    auto task_it = task_lookup_.find(dep_task_id);
    if (task_it == task_lookup_.end()) {
      if (dep_task_id >= next_task_id_.load()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Dependency task ", dep_task_id, " is invalid."));
      }
      erase_dependency = true;
    } else {
      TaskInfo& dep_task_info = task_it->second;

      if (IsTaskEndState(dep_task_info.task_state)) {
        switch (dep_task_info.task_state) {
          case TaskState::kFailed:
            ABSL_FALLTHROUGH_INTENDED;
          case TaskState::kDependentTaskFailed:
            task_state = TaskState::kDependentTaskFailed;
            break;
          case TaskState::kCancelled:
            ABSL_FALLTHROUGH_INTENDED;
          case TaskState::kDependentTaskCancelled:
            if (task_state != TaskState::kDependentTaskFailed) {
              task_state = TaskState::kDependentTaskCancelled;
            }
            break;
          case TaskState::kDone:
            break;
          case TaskState::kMaxNumTokensReached:
            if (task_state == TaskState::kCreated) {
              task_state = TaskState::kMaxNumTokensReached;
            }
            break;
          default:
            return absl::InvalidArgumentError(
                absl::StrCat("Dependency task ", dep_task_id,
                             " is in end state ", dep_task_info.task_state,
                             " but not in Done or Cancelled or Failed state."));
        }
        erase_dependency = true;
      } else if (dep_task_info.task_state == TaskState::kLastCallbackQueued) {
        erase_dependency = true;
      } else {
        // Dependency task is not finished, so this new task must follow it.
        dep_task_info.following_tasks.insert(task_id);
      }
    }

    // `erase()` will invalidate `it`, so advance `it` first.
    auto copy_it = it++;
    if (erase_dependency) {
      dependent_tasks.erase(copy_it);
    }
  }

  if (!IsTaskEndState(task_state)) {
    session_lookup_.at(session_id)->active_tasks.insert(task_id);
  }

  TaskInfo task_info;
  task_info.session_id = session_id;
  task_info.task_state = task_state;
  task_info.task = std::move(task);
  task_info.dependent_tasks = std::move(dependent_tasks);
  task_info.cancelled = cancelled;
  task_info.callback = std::move(callback);
  task_lookup_.insert({task_id, std::move(task_info)});

  task_lookup_.at(task_id).callback(Responses(task_state));

  // If there are no dependency tasks, we can queue the task immediately.
  // Otherwise, the task will be queued when all dependency tasks are done.
  if (task_state == TaskState::kCreated &&
      task_lookup_.at(task_id).dependent_tasks.empty()) {
    ABSL_RETURN_IF_ERROR(QueueTask(task_id));
  }
  return absl::OkStatus();
}

absl::Status ThreadedExecutionManager::QueueTask(TaskId task_id) {
  if (!task_lookup_.contains(task_id)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Task ", task_id, " not found in task list."));
  }
  if (task_lookup_.at(task_id).task_state != TaskState::kCreated) {
    auto error_status = absl::FailedPreconditionError(
        absl::StrCat("Task ", task_id, " is not in Created state."));
    task_lookup_.at(task_id).callback(error_status);
    return error_status;
  }
  if (!task_lookup_.at(task_id).dependent_tasks.empty()) {
    auto error_status = absl::InvalidArgumentError(
        absl::StrCat("Task ", task_id, " has dependent tasks not finished."));
    task_lookup_.at(task_id).callback(error_status);
    return error_status;
  }

  auto task = std::move(task_lookup_.at(task_id).task);

  if (execution_thread_pool_ != nullptr) {
    ABSL_RETURN_IF_ERROR(execution_thread_pool_->Schedule(std::move(task)));
  } else {
    ABSL_LOG(ERROR) << "Execution thread pool is null, skipping task: "
                    << task_id;
  }

  task_lookup_.at(task_id).callback(Responses(TaskState::kQueued));
  ABSL_RETURN_IF_ERROR(UpdateTaskState(task_id, TaskState::kQueued));

  return absl::OkStatus();
}

absl::StatusOr<
    std::tuple<std::shared_ptr<SessionInfo>, std::shared_ptr<std::atomic<bool>>,
               absl::AnyInvocable<void(absl::StatusOr<Responses>)>>>
ThreadedExecutionManager::StartTask(TaskId task_id) {
  absl::MutexLock lock(session_and_task_lookup_mutex_);
  if (!task_lookup_.contains(task_id)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Task ", task_id, " not found in task list."));
  }
  // If the task is cancelled, we don't need to start it.
  if (task_lookup_.at(task_id).task_state == TaskState::kCancelled) {
    return std::make_tuple(nullptr, nullptr, nullptr);
  }
  if (task_lookup_.at(task_id).callback == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("Task ", task_id, " has no callback."));
  }
  if (task_lookup_.at(task_id).task_state != TaskState::kQueued) {
    auto error_status = absl::FailedPreconditionError(
        absl::StrCat("Task ", task_id, " is not in Queued state."));
    task_lookup_.at(task_id).callback(error_status);
    return error_status;
  }
  task_lookup_.at(task_id).callback(Responses(TaskState::kProcessing));
  ABSL_RETURN_IF_ERROR(UpdateTaskState(task_id, TaskState::kProcessing));

  if (!session_lookup_.contains(task_lookup_.at(task_id).session_id)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Session ", task_lookup_.at(task_id).session_id,
                     " not found in session list."));
  }
  std::shared_ptr<SessionInfo> session_info =
      session_lookup_.at(task_lookup_.at(task_id).session_id);
  return std::make_tuple(session_info, task_lookup_.at(task_id).cancelled,
                         std::move(task_lookup_.at(task_id).callback));
}

absl::Status ThreadedExecutionManager::FinishTask(
    TaskId task_id, absl::StatusOr<Responses> responses,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> absl_nonnull callback) {
  auto invoke_callback_and_return =
      [&](absl::Status status) ABSL_EXCLUSIVE_LOCKS_REQUIRED(
          session_and_task_lookup_mutex_) -> absl::Status {
    callback(status);
    ABSL_RETURN_IF_ERROR(UpdateTaskState(task_id, TaskState::kFailed));
    return status;
  };
  {
    absl::MutexLock lock(session_and_task_lookup_mutex_);
    if (!task_lookup_.contains(task_id)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Task ", task_id, " not found in task list."));
    }
    if (task_lookup_.at(task_id).task_state != TaskState::kProcessing) {
      auto error_status = absl::FailedPreconditionError(
          absl::StrCat("Task ", task_id, " is not in Processing state."));
      return invoke_callback_and_return(error_status);
    }
    std::vector<std::pair<SessionId,
                          absl::AnyInvocable<void(absl::StatusOr<Responses>)>>>
        dependent_callbacks;
    TaskState dependent_task_state = TaskState::kDependentTaskFailed;
    const SessionId task_session_id = task_lookup_.at(task_id).session_id;
    std::vector<TaskId> callback_task_ids = {task_id};
    std::vector<SessionId> callback_session_ids = {task_session_id};
    if (!responses.ok() || responses->GetTaskState() == TaskState::kCancelled) {
      auto following_waiting_tasks = FollowingWaitingTasks(task_id);
      if (!following_waiting_tasks.ok()) {
        return invoke_callback_and_return(following_waiting_tasks.status());
      }
      for (TaskId dep_task_id : *following_waiting_tasks) {
        callback_task_ids.push_back(dep_task_id);
        if (auto it = task_lookup_.find(dep_task_id);
            it != task_lookup_.end()) {
          callback_session_ids.push_back(it->second.session_id);
        }
      }
      dependent_task_state = responses.ok()
                                 ? TaskState::kDependentTaskCancelled
                                 : TaskState::kDependentTaskFailed;
      auto callbacks = UpdateAllTasksToState(*following_waiting_tasks,
                                             dependent_task_state);
      if (!callbacks.ok()) {
        return invoke_callback_and_return(callbacks.status());
      }
      dependent_callbacks = *std::move(callbacks);
    } else if (responses->GetTaskState() == TaskState::kDone ||
               responses->GetTaskState() == TaskState::kMaxNumTokensReached) {
      for (TaskId following_task_id :
           task_lookup_.at(task_id).following_tasks) {
        if (!task_lookup_.contains(following_task_id)) {
          auto error_status = absl::InvalidArgumentError(
              absl::StrCat("Following task ", following_task_id,
                           " not found in task list."));
          return invoke_callback_and_return(error_status);
        }
        if (IsTaskEndState(task_lookup_.at(following_task_id).task_state)) {
          continue;
        }
        if (task_lookup_.at(following_task_id).task_state !=
            TaskState::kCreated) {
          auto error_status = absl::InvalidArgumentError(
              absl::StrCat("Following task ", following_task_id,
                           " is not in Created state. Task state: ",
                           task_lookup_.at(following_task_id).task_state));
          return invoke_callback_and_return(error_status);
        }
        if (!task_lookup_.at(following_task_id)
                 .dependent_tasks.contains(task_id)) {
          auto error_status = absl::InvalidArgumentError(
              absl::StrCat("Following task ", following_task_id,
                           " does not depend on task ", task_id));
          return invoke_callback_and_return(error_status);
        }
        task_lookup_.at(following_task_id).dependent_tasks.erase(task_id);
        if (task_lookup_.at(following_task_id).dependent_tasks.empty()) {
          ABSL_RETURN_IF_ERROR(QueueTask(following_task_id));
        }
      }
    } else if (!IsTaskEndState(responses->GetTaskState())) {
      return invoke_callback_and_return(absl::InvalidArgumentError(absl::StrCat(
          "Expected task state for responses to be end state, but got ",
          responses->GetTaskState())));
    }

    TaskState next_task_state =
        responses.ok() ? responses->GetTaskState() : TaskState::kFailed;
    ABSL_RETURN_IF_ERROR(UpdateTaskState(task_id, next_task_state));
    if (callback_thread_pool_ != nullptr) {
      for (TaskId id : callback_task_ids) {
        active_callback_task_ids_.insert(id);
      }
      for (SessionId sid : callback_session_ids) {
        pending_callback_sessions_[sid]++;
      }
      absl::Status schedule_status = callback_thread_pool_->Schedule(
          [callback = std::move(callback),
           dependent_callbacks = std::move(dependent_callbacks),
           dependent_task_state, responses = std::move(responses),
           task_session_id, callback_task_ids, callback_session_ids,
           this]() mutable {
            const ActiveCallbackContext prev_context = active_callback_context;
            active_callback_context = ActiveCallbackContext{
                .runner = this,
                .task_ids = &callback_task_ids,
                .session_ids = &callback_session_ids,
            };
            auto is_session_alive = [this](SessionId sid) {
              absl::MutexLock lock(session_and_task_lookup_mutex_);
              return session_lookup_.contains(sid);
            };
            if (is_session_alive(task_session_id)) {
              callback(std::move(responses));
            }
            for (auto& [dep_session_id, dep_callback] : dependent_callbacks) {
              if (is_session_alive(dep_session_id)) {
                dep_callback(Responses(dependent_task_state));
              }
            }
            active_callback_context = prev_context;
            {
              absl::MutexLock lock(session_and_task_lookup_mutex_);
              for (TaskId id : callback_task_ids) {
                active_callback_task_ids_.erase(id);
              }
              for (SessionId sid : callback_session_ids) {
                if (auto it = pending_callback_sessions_.find(sid);
                    it != pending_callback_sessions_.end() &&
                    --it->second == 0) {
                  pending_callback_sessions_.erase(it);
                }
              }
            }
          });
      if (!schedule_status.ok()) {
        for (TaskId id : callback_task_ids) {
          active_callback_task_ids_.erase(id);
        }
        for (SessionId sid : callback_session_ids) {
          if (auto it = pending_callback_sessions_.find(sid);
              it != pending_callback_sessions_.end() && --it->second == 0) {
            pending_callback_sessions_.erase(it);
          }
        }
        return schedule_status;
      }
    } else {
      callback(
          absl::InternalError("Callback thread pool is null, skipping "
                              "callback and ignoring task state."));
      for (auto& [dep_session_id, dep_callback] : dependent_callbacks) {
        dep_callback(
            absl::InternalError("Callback thread pool is null, skipping "
                                "callback and ignoring task state."));
      }
    }
  }

  if (callback_thread_pool_ != nullptr) {
    // Wait for the scheduled callback to finish before starting the next task
    // on execution_thread_pool_, unless the active callback on
    // callback_thread_pool_ blocks in WaitUntilDone / WaitUntilSessionDone
    // waiting for execution_thread_pool_ to execute an active task.
    auto callback_done_or_yielded = [this, task_id]()
        ABSL_SHARED_LOCKS_REQUIRED(session_and_task_lookup_mutex_) {
          return !active_callback_task_ids_.contains(task_id) ||
                 active_callback_waiting_for_execution_;
        };
    absl::MutexLock lock(session_and_task_lookup_mutex_);
    if (!session_and_task_lookup_mutex_.AwaitWithTimeout(
            absl::Condition(&callback_done_or_yielded), absl::Seconds(10))) {
      return absl::DeadlineExceededError(
          "Timed out waiting for callback thread pool to become done.");
    }
  }

  return absl::OkStatus();
}

void ThreadedExecutionManager::FinishTaskAndLogErrors(
    TaskId task_id, absl::StatusOr<Responses> responses,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> absl_nonnull callback) {
  auto status = FinishTask(task_id, std::move(responses), std::move(callback));
  if (!status.ok()) {
    ABSL_LOG(ERROR) << "Failed to finish task: " << status
                    << " with task id: " << task_id;
  }
}

absl::StatusOr<absl::flat_hash_set<TaskId>>
ThreadedExecutionManager::FollowingWaitingTasks(TaskId task_id) {
  absl::flat_hash_set<TaskId> following_waiting_tasks;
  for (TaskId following_task_id : task_lookup_.at(task_id).following_tasks) {
    if (!task_lookup_.contains(following_task_id)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Following task ", following_task_id, " not found in task list."));
    }
    if (!task_lookup_.at(following_task_id).dependent_tasks.contains(task_id)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Following task ", following_task_id,
                       " does not depend on task ", task_id));
    }
    if (!IsTaskEndState(task_lookup_.at(following_task_id).task_state)) {
      following_waiting_tasks.insert(following_task_id);
      ABSL_ASSIGN_OR_RETURN(auto next_following_waiting_tasks,
                            FollowingWaitingTasks(following_task_id));
      following_waiting_tasks.insert(next_following_waiting_tasks.begin(),
                                     next_following_waiting_tasks.end());
    }
  }
  return following_waiting_tasks;
}

absl::Status ThreadedExecutionManager::UpdateTaskState(TaskId task_id,
                                                       TaskState task_state) {
  if (!task_lookup_.contains(task_id)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Task ", task_id, " not found in task list."));
  }
  if (!IsTaskEndState(task_lookup_.at(task_id).task_state) &&
      IsTaskEndState(task_state)) {
    SessionId session_id = task_lookup_.at(task_id).session_id;
    if (session_lookup_.contains(session_id) &&
        session_lookup_.at(session_id)->active_tasks.contains(task_id)) {
      session_lookup_.at(task_lookup_.at(task_id).session_id)
          ->active_tasks.erase(task_id);
    } else {
      auto error_status = absl::InternalError(absl::StrCat(
          "Task ", task_id, " is not in active tasks of session ", session_id));
      if (task_lookup_.at(task_id).callback != nullptr) {
        task_lookup_.at(task_id).callback(error_status);
      }
      return error_status;
    }
  }
  task_lookup_.at(task_id).task_state = task_state;
  if (IsTaskEndState(task_state)) {
    progress_count_.fetch_add(1, std::memory_order_relaxed);
  }
  return absl::OkStatus();
}

void ThreadedExecutionManager::RecordProgress() {
  progress_count_.fetch_add(1, std::memory_order_relaxed);
}

absl::StatusOr<std::vector<
    std::pair<SessionId, absl::AnyInvocable<void(absl::StatusOr<Responses>)>>>>
ThreadedExecutionManager::UpdateAllTasksToState(
    const absl::flat_hash_set<TaskId>& task_ids, TaskState task_state) {
  std::vector<std::pair<SessionId,
                        absl::AnyInvocable<void(absl::StatusOr<Responses>)>>>
      callbacks_to_invoke;
  callbacks_to_invoke.reserve(task_ids.size());
  for (TaskId task_id : task_ids) {
    auto it = task_lookup_.find(task_id);
    if (it == task_lookup_.end()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Task ", task_id, " not found in task list."));
    }
    it->second.dependent_tasks.clear();
    if (it->second.callback != nullptr) {
      callbacks_to_invoke.emplace_back(it->second.session_id,
                                       std::move(it->second.callback));
    }
    ABSL_RETURN_IF_ERROR(UpdateTaskState(task_id, task_state));
  }
  return callbacks_to_invoke;
}

absl::StatusOr<ExecutorInputs>
ThreadedExecutionManager::ProcessAndCombineContents(
    const std::vector<InputData>& preprocessed_contents,
    std::optional<BenchmarkInfo>& benchmark_info) {
  std::vector<int> combined_token_ids;
  std::vector<ExecutorVisionData> all_image_data;
  std::vector<ExecutorAudioData> all_audio_data;
  for (const auto& preprocessed_content : preprocessed_contents) {
    if (const auto* input_text =
            std::get_if<InputText>(&preprocessed_content)) {
      ABSL_ASSIGN_OR_RETURN(const auto* token_ids,
                            input_text->GetPreprocessedTextTensor());
      if (token_ids == nullptr) {
        return absl::InvalidArgumentError(
            "Token IDs is null in preprocessed_contents.");
      }
      LITERT_ASSIGN_OR_RETURN(auto ids_buffer_span,
                              ReferTensorBufferAsSpan<int>(*token_ids));
      combined_token_ids.insert(combined_token_ids.end(),
                                ids_buffer_span.begin(), ids_buffer_span.end());
    } else if (const auto* input_image =
                   std::get_if<InputImage>(&preprocessed_content)) {
      if (benchmark_info.has_value()) {
        ABSL_RETURN_IF_ERROR(benchmark_info->TimeMarkDelta("vision_executor"));
      }
      ExecutorVisionData single_image_data;
      if (input_image->IsTensorBuffer()) {
        ABSL_ASSIGN_OR_RETURN(auto tensor_buffer,
                              input_image->GetPreprocessedImageTensor());
        ABSL_ASSIGN_OR_RETURN(auto vision_executor,
                              resource_manager_->AcquireVisionExecutor());
        ABSL_ASSIGN_OR_RETURN(single_image_data,
                              vision_executor->Encode(*tensor_buffer));
      } else if (input_image->IsTensorBufferMap()) {
        ABSL_ASSIGN_OR_RETURN(auto tensor_buffer_map,
                              input_image->GetPreprocessedImageTensorMap());
        ABSL_ASSIGN_OR_RETURN(auto vision_executor,
                              resource_manager_->AcquireVisionExecutor());
        ABSL_ASSIGN_OR_RETURN(single_image_data,
                              vision_executor->Encode(*tensor_buffer_map));
      } else {
        return absl::FailedPreconditionError(
            "Image tensor or tensor map is null in preprocessed_contents.");
      }
      if (benchmark_info.has_value()) {
        ABSL_RETURN_IF_ERROR(benchmark_info->TimeMarkDelta("vision_executor"));
      }
      RecordProgress();
      ABSL_ASSIGN_OR_RETURN(auto embeddings_ptr,
                            single_image_data.GetEmbeddingsPtr());
      ABSL_ASSIGN_OR_RETURN(const auto& dimensions,
                            TensorBufferDims(*embeddings_ptr));
      // The last two dimensions are [..., image_token_num, model_dimension].
      const int image_token_num = dimensions.at(dimensions.size() - 2);
      combined_token_ids.insert(combined_token_ids.end(), image_token_num,
                                ExecutorVisionData::kSpecialToken);
      all_image_data.push_back(std::move(single_image_data));
    } else if (std::holds_alternative<InputImageEnd>(preprocessed_content)) {
      combined_token_ids.push_back(ExecutorVisionData::kEndToken);
    } else if (const auto* input_audio =
                   std::get_if<InputAudio>(&preprocessed_content)) {
      ExecutorAudioData single_audio_data;
      if (input_audio->IsAudioEmbeddings()) {
        ABSL_ASSIGN_OR_RETURN(const auto* tensor,
                              input_audio->GetPreprocessedAudioTensor());
        LITERT_ASSIGN_OR_RETURN(auto dup, tensor->Duplicate());
        ABSL_ASSIGN_OR_RETURN(const auto& dimensions, TensorBufferDims(dup));
        int valid_tokens = 0;
        if (dimensions.size() == 5) {
          // 5D tensor in BHWDC format: W is sequence length.
          valid_tokens = dimensions[2];
        } else if (dimensions.size() >= 2) {
          valid_tokens = dimensions[dimensions.size() - 2];
        }
        single_audio_data.SetProjectedAudioEmbeddings(std::move(dup));
        single_audio_data.SetValidTokens(valid_tokens);
      } else {
        if (!input_audio->IsTensorBuffer()) {
          return absl::FailedPreconditionError(
              "The audio is not a preprocessed tensor.");
        }
        ABSL_ASSIGN_OR_RETURN(const auto* spectrogram_tensor,
                              input_audio->GetPreprocessedAudioTensor());
        if (benchmark_info.has_value()) {
          ABSL_RETURN_IF_ERROR(benchmark_info->TimeMarkDelta("audio_executor"));
        }
        ABSL_ASSIGN_OR_RETURN(auto audio_executor,
                              resource_manager_->AcquireAudioExecutor());
        ABSL_ASSIGN_OR_RETURN(single_audio_data,
                              audio_executor->Encode(*spectrogram_tensor));
        if (benchmark_info.has_value()) {
          ABSL_RETURN_IF_ERROR(benchmark_info->TimeMarkDelta("audio_executor"));
        }
        RecordProgress();
      }
      const int num_audio_tokens = single_audio_data.GetValidTokens();
      if (num_audio_tokens > 0) {
        all_audio_data.push_back(std::move(single_audio_data));
        combined_token_ids.insert(combined_token_ids.end(), num_audio_tokens,
                                  ExecutorAudioData::kSpecialToken);
      }
    } else if (std::holds_alternative<InputAudioEnd>(preprocessed_content)) {
      // We allow audio end token even if the audio executor is not
      // available.
      auto audio_executor = resource_manager_->AcquireAudioExecutor();
      if (audio_executor.ok()) {
        // Flush any remaining buffered spectrogram frames from streaming
        // Encode() calls.
        auto flushed_audio_data = (*audio_executor)->Flush();
        if (flushed_audio_data.ok()) {
          const int flushed_tokens = flushed_audio_data->GetValidTokens();
          if (flushed_tokens > 0) {
            all_audio_data.push_back(std::move(*flushed_audio_data));
            combined_token_ids.insert(combined_token_ids.end(), flushed_tokens,
                                      ExecutorAudioData::kSpecialToken);
          }
        } else if (!absl::IsUnimplemented(flushed_audio_data.status())) {
          return flushed_audio_data.status();
        }
      }
      combined_token_ids.push_back(ExecutorAudioData::kEndToken);
    } else {
      return absl::InvalidArgumentError(
          "Unsupported input type in preprocessed_contents.");
    }
  }

  if (combined_token_ids.empty()) {
    return absl::InvalidArgumentError(
        "No token IDs found in preprocessed_contents.");
  }

  std::optional<ExecutorVisionData> combined_image_data = std::nullopt;
  if (!all_image_data.empty()) {
    ABSL_ASSIGN_OR_RETURN(combined_image_data,
                          CombineExecutorVisionData(all_image_data));
  }
  std::optional<ExecutorAudioData> combined_audio_data = std::nullopt;
  if (!all_audio_data.empty()) {
    ABSL_ASSIGN_OR_RETURN(combined_audio_data,
                          CombineExecutorAudioData(all_audio_data));
  }

  last_prefill_token_id_ = combined_token_ids.back();

  ABSL_ASSIGN_OR_RETURN(auto token_ids_buffer,
                        tokenizer_->TokenIdsToTensorBuffer(combined_token_ids));

  ExecutorInputs inputs(ExecutorTextData(std::move(token_ids_buffer)),
                        std::move(combined_image_data),
                        std::move(combined_audio_data));
  return inputs;
}

absl::StatusOr<std::unique_ptr<ThreadedExecutionManager>>
ThreadedExecutionManager::Create(
    Tokenizer* absl_nonnull tokenizer,
    ModelResources* absl_nullable model_resources,
    std::unique_ptr<LlmExecutor> absl_nonnull llm_executor,
    std::unique_ptr<VisionExecutorSettings> absl_nullable
    vision_executor_settings,
    std::unique_ptr<AudioExecutorSettings> absl_nullable
    audio_executor_settings,
    ::litert::Environment* absl_nullable litert_env,
    std::unique_ptr<AudioExecutor> absl_nullable audio_executor,
    std::shared_ptr<RuntimeDebugger> absl_nullable runtime_debugger,
    std::unique_ptr<VisionExecutor> absl_nullable vision_executor) {
  ABSL_ASSIGN_OR_RETURN(
      auto resource_manager,
      ResourceManager::Create(model_resources, std::move(llm_executor),
                              std::move(vision_executor_settings),
                              std::move(audio_executor_settings), litert_env,
                              std::move(audio_executor),
                              std::move(vision_executor)));
  return absl::WrapUnique(
      new ThreadedExecutionManager(tokenizer, std::move(resource_manager),
                                   litert_env, std::move(runtime_debugger)));
}

absl::Status ThreadedExecutionManager::WaitUntilDone(TaskId task_id,
                                                     absl::Duration timeout) {
  const bool is_callback_thread = (active_callback_context.runner == this);
  const bool is_reentrant_task_callback =
      is_callback_thread && active_callback_context.task_ids != nullptr &&
      std::find(active_callback_context.task_ids->begin(),
                active_callback_context.task_ids->end(),
                task_id) != active_callback_context.task_ids->end();
  auto task_done = [this, task_id, is_reentrant_task_callback]() {
    session_and_task_lookup_mutex_.AssertReaderHeld();
    auto it = task_lookup_.find(task_id);
    return it != task_lookup_.end() &&
           IsTaskEndState(it->second.task_state) &&
           (is_reentrant_task_callback ||
            !active_callback_task_ids_.contains(task_id));
  };
  absl::MutexLock lock(session_and_task_lookup_mutex_);
  if (task_done()) {
    return absl::OkStatus();
  }
  if (is_callback_thread) {
    active_callback_waiting_for_execution_ = true;
  }
  bool completed = session_and_task_lookup_mutex_.AwaitWithTimeout(
      absl::Condition(&task_done), timeout);
  if (is_callback_thread) {
    active_callback_waiting_for_execution_ = false;
  }
  return completed
             ? absl::OkStatus()
             : absl::DeadlineExceededError(absl::StrCat(
                   "Task ", task_id, " did not complete within the timeout of ",
                   absl::FormatDuration(timeout), "."));
}

absl::Status ThreadedExecutionManager::WaitUntilSessionDone(
    SessionId session_id, absl::Duration stall_timeout) {
  const bool is_callback_thread = (active_callback_context.runner == this);
  const bool is_reentrant_session_callback =
      is_callback_thread && active_callback_context.session_ids != nullptr &&
      std::find(active_callback_context.session_ids->begin(),
                active_callback_context.session_ids->end(),
                session_id) != active_callback_context.session_ids->end();
  auto session_done = [this, session_id, is_reentrant_session_callback]() {
    session_and_task_lookup_mutex_.AssertReaderHeld();
    auto it = session_lookup_.find(session_id);
    return it != session_lookup_.end() &&
           it->second->active_tasks.empty() &&
           (is_reentrant_session_callback ||
            !pending_callback_sessions_.contains(session_id));
  };
  absl::MutexLock lock(session_and_task_lookup_mutex_);
  if (session_done()) {
    return absl::OkStatus();
  }
  if (is_callback_thread) {
    active_callback_waiting_for_execution_ = true;
  }
  // Wait in rounds of `stall_timeout`, and fail only if a whole round made no
  // progress. Since `progress_count_` is not updated under the mutex, a round
  // may only notice progress when it times out, so a stall is detected after
  // between `stall_timeout` and twice that.
  bool completed = true;
  while (!session_done()) {
    const uint64_t seen_progress_count =
        progress_count_.load(std::memory_order_relaxed);
    auto done_or_progressed = [this, &session_done, seen_progress_count]() {
      session_and_task_lookup_mutex_.AssertReaderHeld();
      return session_done() ||
             progress_count_.load(std::memory_order_relaxed) !=
                 seen_progress_count;
    };
    if (!session_and_task_lookup_mutex_.AwaitWithTimeout(
            absl::Condition(&done_or_progressed), stall_timeout)) {
      completed = false;
      break;
    }
  }
  if (is_callback_thread) {
    active_callback_waiting_for_execution_ = false;
  }
  return completed ? absl::OkStatus()
                   : absl::DeadlineExceededError(absl::StrCat(
                         "Session ", session_id, " made no progress for ",
                         absl::FormatDuration(stall_timeout), "."));
}

absl::Status ThreadedExecutionManager::WaitUntilAllDone(
    absl::Duration timeout) {
  ABSL_RETURN_IF_ERROR(execution_thread_pool_->WaitUntilDone(timeout));
  ABSL_RETURN_IF_ERROR(callback_thread_pool_->WaitUntilDone(timeout));
  return absl::OkStatus();
}

absl::Status ThreadedExecutionManager::AddPrefillTask(
    SessionId session_id, TaskId task_id, std::vector<InputData> inputs,
    absl::flat_hash_set<TaskId> dep_tasks,
    std::shared_ptr<std::atomic<bool>> absl_nonnull cancelled,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
  if (callback == nullptr) {
    callback = [](absl::StatusOr<Responses> responses) {};
  }

  auto task = [this, task_id, session_id,
               inputs = std::move(inputs)]() mutable -> void {
    auto task_info = StartTask(task_id);
    if (!task_info.ok()) {
      FinishTaskAndLogErrors(task_id, task_info.status(),
                             [](absl::StatusOr<Responses> responses) {});
      return;
    }
    auto [session_info, cancelled, callback] = std::move(task_info.value());
    // If the session info is nullptr, it means the task is cancelled before it
    // is started.
    if (session_info == nullptr) {
      return;
    }

    if (cancelled != nullptr && cancelled->load()) {
      FinishTaskAndLogErrors(task_id, Responses(TaskState::kCancelled),
                             std::move(callback));
      return;
    }

    // Note AcquireExecutorWithContextHandler include context switching logic,
    // so it should be called before any executor running.
    auto llm_executor = resource_manager_->AcquireExecutorWithContextHandler(
        session_info->context_handler);
    if (!llm_executor.ok()) {
      FinishTaskAndLogErrors(task_id, llm_executor.status(),
                             std::move(callback));
      return;
    }

    if (cancelled != nullptr && cancelled->load()) {
      llm_executor.value().reset();
      FinishTaskAndLogErrors(task_id, Responses(TaskState::kCancelled),
                             std::move(callback));
      return;
    }

    auto executor_inputs =
        ProcessAndCombineContents(inputs, session_info->benchmark_info);
    if (!executor_inputs.ok()) {
      llm_executor.value().reset();
      if (executor_inputs.status().message() ==
              "No token IDs found in preprocessed_contents." &&
          session_info->session_config.AudioModalityEnabled()) {
        {
          auto audio_executor = resource_manager_->AcquireAudioExecutor();
          if (!audio_executor.ok()) {
            FinishTaskAndLogErrors(task_id, audio_executor.status(),
                                   std::move(callback));
            return;
          }
          auto audio_executor_properties =
              (*audio_executor)->GetAudioExecutorProperties();
          if (!audio_executor_properties.ok()) {
            audio_executor.value().reset();
            FinishTaskAndLogErrors(task_id, audio_executor_properties.status(),
                                   std::move(callback));
            return;
          }
          if (!audio_executor_properties->is_streaming_model) {
            audio_executor.value().reset();
            FinishTaskAndLogErrors(task_id, executor_inputs.status(),
                                   std::move(callback));
            return;
          }
        }
        ABSL_VLOG(1)
            << "Input audio chunk is smaller than the audio encoder input "
               "size. The input audio chunk is buffered and will be processed "
               "together with the next input audio chunk. Skipping prefill.";
        // We allow empty input for streaming audio use case, so we mark the
        // task as done.
        FinishTaskAndLogErrors(task_id, Responses(TaskState::kDone),
                               std::move(callback));
        return;
      }
      FinishTaskAndLogErrors(task_id, executor_inputs.status(),
                             std::move(callback));
      return;
    }

    if (cancelled != nullptr && cancelled->load()) {
      llm_executor.value().reset();
      FinishTaskAndLogErrors(task_id, Responses(TaskState::kCancelled),
                             std::move(callback));
      return;
    }

    if (runtime_debugger_ != nullptr) {
      runtime_debugger_->SetActiveDebugSession(session_id);
    }

    auto responses =
        Tasks::Prefill(*llm_executor.value(), *executor_inputs,
                       /*wait_for_completion=*/true,
                       /*benchmark_info=*/session_info->benchmark_info,
                       session_info->random_state, &progress_count_);
    if (!responses.ok()) {
      llm_executor.value().reset();
      FinishTaskAndLogErrors(task_id, responses.status(), std::move(callback));
      return;
    }

    if (cancelled != nullptr && cancelled->load()) {
      responses = Responses(TaskState::kCancelled);
    } else if (absl::Status status = UpdateLastPrefillTokenId(
                   *llm_executor.value(), *session_info);
               !status.ok()) {
      responses = std::move(status);
    }

    llm_executor.value().reset();
    FinishTaskAndLogErrors(task_id, std::move(responses), std::move(callback));
    return;
  };

  return CreateTask(session_id, task_id, std::move(task), std::move(dep_tasks),
                    cancelled, std::move(callback));
}

absl::Status ThreadedExecutionManager::AddDecodeTask(
    SessionId session_id, TaskId task_id, absl::flat_hash_set<TaskId> dep_tasks,
    RepetitionPenaltyConfig repetition_penalty_config,
    NoRepeatNgramConfig no_repeat_ngram_config,
    SuppressTokensConfig suppress_tokens_config,
    Constraint* absl_nullable constraint,
    std::shared_ptr<std::atomic<bool>> absl_nonnull cancelled,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
    int max_output_tokens, std::optional<int> thinking_token_budget,
    std::vector<int> thinking_start_token_ids,
    std::vector<int> thinking_end_token_ids, std::vector<int> draft_token_ids,
    std::vector<int> thinking_empty_body_end_token_ids) {
  if (callback == nullptr) {
    callback = [](absl::StatusOr<Responses> responses) {};
  }

  if (runtime_debugger_ != nullptr) {
    callback = [this, session_id, cb = std::move(callback)](
                   absl::StatusOr<Responses> responses) mutable {
      if (responses.ok() && runtime_debugger_ != nullptr) {
        runtime_debugger_->ObserveTokens(session_id, *responses);
      }
      cb(std::move(responses));
    };
  }

  auto task = [this, task_id, session_id,
               repetition_penalty_config = std::move(repetition_penalty_config),
               no_repeat_ngram_config = std::move(no_repeat_ngram_config),
               suppress_tokens_config = std::move(suppress_tokens_config),
               constraint, cancelled, max_output_tokens, thinking_token_budget,
               thinking_start_token_ids = std::move(thinking_start_token_ids),
               thinking_end_token_ids = std::move(thinking_end_token_ids),
               draft_token_ids = std::move(draft_token_ids),
               thinking_empty_body_end_token_ids = std::move(
                   thinking_empty_body_end_token_ids)]() mutable -> void {
    auto task_info = StartTask(task_id);
    if (!task_info.ok()) {
      FinishTaskAndLogErrors(task_id, task_info.status(),
                             [](absl::StatusOr<Responses> responses) {});
      return;
    }
    auto [session_info, cancelled, callback] = std::move(task_info.value());
    // If the session info is nullptr, it means the task is cancelled before it
    // is started.
    if (session_info == nullptr) {
      return;
    }

    if (cancelled != nullptr && cancelled->load()) {
      FinishTaskAndLogErrors(task_id, Responses(TaskState::kCancelled),
                             std::move(callback));
      return;
    }

    auto llm_executor = resource_manager_->AcquireExecutorWithContextHandler(
        session_info->context_handler);
    if (!llm_executor.ok()) {
      FinishTaskAndLogErrors(task_id, llm_executor.status(),
                             std::move(callback));
      return;
    }

    if (cancelled != nullptr && cancelled->load()) {
      llm_executor.value().reset();
      FinishTaskAndLogErrors(task_id, Responses(TaskState::kCancelled),
                             std::move(callback));
      return;
    }

    auto num_output_candidates =
        session_info->session_config.GetNumOutputCandidates();
    session_info->stop_token_detector->ResetBatch(num_output_candidates);
    Sampler* external_sampler = nullptr;
    std::optional<litert::TensorBuffer> decoded_ids_buffer = std::nullopt;
      if (session_info->sampler != nullptr) {
        external_sampler = session_info->sampler.get();
        std::vector<int> decoded_ids(num_output_candidates,
                                     session_info->last_prefill_token_id);
        auto decoded_ids_buffer_or =
            CopyToTensorBuffer<int>(decoded_ids, {num_output_candidates, 1});
        if (!decoded_ids_buffer_or.HasValue()) {
          llm_executor.value().reset();
          FinishTaskAndLogErrors(
              task_id,
              absl::InternalError(decoded_ids_buffer_or.Error().Message()),
              std::move(callback));
          return;
        }
        decoded_ids_buffer = std::move(decoded_ids_buffer_or.Value());
      }

    if (runtime_debugger_ != nullptr) {
      runtime_debugger_->SetActiveDebugSession(session_id);
    }

    // The executor stays acquired until the turn ends, so the difference of
    // the two snapshots holds this turn's steps only.
    const std::optional<ExecutorStats> stats_before_decode =
        llm_executor.value()->GetCumulativeExecutorStats();
    // Records each decode step as progress for WaitUntilSessionDone and skips
    // streaming callbacks once the task is cancelled or the session is
    // released. Uses the atomic `is_released` flag rather than locking
    // `session_and_task_lookup_mutex_` because the executor mutex is held here.
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> decode_callback;
    if (callback != nullptr) {
      std::shared_ptr<std::atomic<bool>> session_released =
          session_info->is_released;
      decode_callback = [this, session_released = std::move(session_released),
                         &cancelled,
                         &callback](absl::StatusOr<Responses> responses) {
        RecordProgress();
        if ((cancelled != nullptr &&
             cancelled->load(std::memory_order_acquire)) ||
            (session_released != nullptr &&
             session_released->load(std::memory_order_acquire))) {
          return;
        }
        callback(std::move(responses));
      };
    }
    auto responses = Tasks::Decode(
        *llm_executor.value(), *tokenizer_, *session_info->stop_token_detector,
        num_output_candidates, session_info->benchmark_info, external_sampler,
        session_info->random_state, std::move(repetition_penalty_config),
        std::move(no_repeat_ngram_config), std::move(suppress_tokens_config),
        constraint, std::move(decoded_ids_buffer), decode_callback,
        cancelled.get(), max_output_tokens, thinking_token_budget,
        thinking_end_token_ids, thinking_start_token_ids,
        session_info->session_config.GetSpeculativeDecodingConfig(),
        draft_token_ids, thinking_empty_body_end_token_ids);
    if (!responses.ok() && absl::IsCancelled(responses.status())) {
      responses = Responses(TaskState::kCancelled);
    }

    if (cancelled != nullptr && cancelled->load()) {
      responses = Responses(TaskState::kCancelled);
    }

    if (responses.ok() && stats_before_decode.has_value()) {
      if (std::optional<ExecutorStats> stats_after_decode =
              llm_executor.value()->GetCumulativeExecutorStats();
          stats_after_decode.has_value()) {
        // A turn cancelled before its first step has no stats, as if it had
        // been cancelled before it started.
        ExecutorStats turn_stats =
            SubtractExecutorStats(*stats_after_decode, *stats_before_decode);
        if (!turn_stats.empty()) {
          responses->SetExecutorStats(std::move(turn_stats));
        }
      }
    }

    llm_executor.value().reset();
    FinishTaskAndLogErrors(task_id, std::move(responses), std::move(callback));
    return;
  };

  return CreateTask(session_id, task_id, std::move(task), std::move(dep_tasks),
                    cancelled, std::move(callback));
}

absl::Status ThreadedExecutionManager::AddCloneSessionTask(
    SessionId session_id, TaskId task_id, absl::flat_hash_set<TaskId> dep_tasks,
    SessionId cloned_session_id,
    std::shared_ptr<std::atomic<bool>> absl_nonnull cancelled,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
  if (callback == nullptr) {
    callback = [](absl::StatusOr<Responses> responses) {};
  }

  auto task = [this, task_id, session_id, cloned_session_id]() mutable -> void {
    auto task_info = StartTask(task_id);
    if (!task_info.ok()) {
      FinishTaskAndLogErrors(task_id, task_info.status(),
                             [](absl::StatusOr<Responses> responses) {});
      return;
    }
    auto [session_info, cancelled, callback] = std::move(task_info.value());
    // If the session info is nullptr, it means the task is cancelled before it
    // is started.
    if (session_info == nullptr) {
      return;
    }

    if (cancelled != nullptr && cancelled->load()) {
      FinishTaskAndLogErrors(task_id, Responses(TaskState::kCancelled),
                             std::move(callback));
      return;
    }

    absl::StatusOr<Responses> result = Responses(TaskState::kDone);
    [&] {
      std::shared_ptr<const SessionInfo> original_session_info;
      {
        absl::MutexLock lock(session_and_task_lookup_mutex_);
        if (!session_lookup_.contains(session_id)) {
          result = absl::InvalidArgumentError(absl::StrCat(
              "Session ", session_id, " not found in session list."));
          return;
        }
        original_session_info = session_lookup_.at(session_id);
      }

      // A rewind of the session runs on its caller's thread. `rewind_mutex_`
      // keeps it out until the clone has both the context and the token that
      // a decode of that context starts from.
      absl::MutexLock rewind_lock(rewind_mutex_);
      auto cloned_context_handler_or = resource_manager_->CloneContextHandler(
          original_session_info->context_handler);
      if (!cloned_context_handler_or.ok()) {
        result = cloned_context_handler_or.status();
        return;
      }

      std::unique_ptr<Sampler> cloned_sampler;
      if (original_session_info->sampler != nullptr) {
        auto sampler = CreateSampler(
            original_session_info->session_config.GetSamplerBackend(),
            original_session_info->session_config.GetNumOutputCandidates(),
            original_session_info->session_config.GetSamplerParams());
        if (!sampler.ok()) {
          result = sampler.status();
          return;
        }
        cloned_sampler = std::move(*sampler);
      }

      auto cloned_stop_token_detector = std::make_unique<StopTokenDetector>(1);
      for (const auto& stop_token_sequence :
           original_session_info->session_config.GetStopTokenIds()) {
        auto status = cloned_stop_token_detector->AddStopTokenSequence(
            stop_token_sequence);
        if (!status.ok()) {
          result = status;
          return;
        }
      }

      {
        absl::MutexLock lock(session_and_task_lookup_mutex_);
        if (!session_lookup_.contains(cloned_session_id)) {
          result = absl::InvalidArgumentError(
              absl::StrCat("Cloned session ", cloned_session_id,
                           " not found in session list."));
          return;
        }
        session_lookup_.at(cloned_session_id)->session_config =
            original_session_info->session_config;
        session_lookup_.at(cloned_session_id)->context_handler =
            std::move(cloned_context_handler_or.value());
        session_lookup_.at(cloned_session_id)->sampler =
            std::move(cloned_sampler);
        // The clone continues from the original's random state.
        session_lookup_.at(cloned_session_id)->random_state =
            original_session_info->random_state;
        session_lookup_.at(cloned_session_id)->last_prefill_token_id =
            original_session_info->last_prefill_token_id;
        session_lookup_.at(cloned_session_id)->stop_token_detector =
            std::move(cloned_stop_token_detector);
        session_lookup_.at(cloned_session_id)->benchmark_info =
            original_session_info->benchmark_info;
      }
    }();

    if (cancelled != nullptr && cancelled->load()) {
      result = Responses(TaskState::kCancelled);
    }

    FinishTaskAndLogErrors(task_id, result, std::move(callback));
    return;
  };

  return CreateTask(cloned_session_id, task_id, std::move(task),
                    std::move(dep_tasks), cancelled, std::move(callback));
}

absl::Status ThreadedExecutionManager::AddTextScoringTask(
    SessionId session_id, TaskId task_id, absl::flat_hash_set<TaskId> dep_tasks,
    const std::vector<absl::string_view>& target_text, bool store_token_lengths,
    std::shared_ptr<std::atomic<bool>> absl_nonnull cancelled,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
  if (callback == nullptr) {
    callback = [](absl::StatusOr<Responses> responses) {};
  }

  // Copy the targets: the task can still run after this function's caller has
  // returned (for example after a timed-out wait), so it must not borrow the
  // caller's strings.
  std::vector<std::string> target_text_str;
  target_text_str.reserve(target_text.size());
  for (const auto& text : target_text) {
    target_text_str.push_back(std::string(text));
  }

  auto task = [this, task_id, target_text_str = std::move(target_text_str),
               store_token_lengths]() mutable -> void {
    auto task_info = StartTask(task_id);
    if (!task_info.ok()) {
      FinishTaskAndLogErrors(task_id, task_info.status(),
                             [](absl::StatusOr<Responses> responses) {});
      return;
    }
    auto [session_info, cancelled, callback] = std::move(task_info.value());
    // If the session info is nullptr, it means the task is cancelled before it
    // is started.
    if (session_info == nullptr) {
      return;
    }

    if (cancelled != nullptr && cancelled->load()) {
      FinishTaskAndLogErrors(task_id, Responses(TaskState::kCancelled),
                             std::move(callback));
      return;
    }

    auto llm_executor = resource_manager_->AcquireExecutorWithContextHandler(
        session_info->context_handler);
    if (!llm_executor.ok()) {
      FinishTaskAndLogErrors(task_id, llm_executor.status(),
                             std::move(callback));
      return;
    }

    if (cancelled != nullptr && cancelled->load()) {
      llm_executor.value().reset();
      FinishTaskAndLogErrors(task_id, Responses(TaskState::kCancelled),
                             std::move(callback));
      return;
    }

    const int num_output_candidates =
        session_info->session_config.GetNumOutputCandidates();
    std::vector<int> decoded_ids(num_output_candidates,
                                 session_info->last_prefill_token_id);
    auto decoded_ids_buffer =
        CopyToTensorBuffer<int>(decoded_ids, {num_output_candidates, 1});
    if (!decoded_ids_buffer.HasValue()) {
      llm_executor.value().reset();
      FinishTaskAndLogErrors(
          task_id, absl::InternalError(decoded_ids_buffer.Error().Message()),
          std::move(callback));
      return;
    }

    // TODO(b/435040163): Handle the temperature. Should it be calculated from
    // the sampler or the sampler parameters? For now, hardcode it to 1.0f for
    // testing.
    auto temperature = 1.0f;
    std::vector<absl::string_view> target_text_views(target_text_str.begin(),
                                                     target_text_str.end());
    auto responses = Tasks::Score(
        *llm_executor.value(), *tokenizer_, target_text_views, temperature,
        std::move(decoded_ids_buffer.Value()), store_token_lengths);

    if (cancelled != nullptr && cancelled->load()) {
      responses = Responses(TaskState::kCancelled);
    }

    llm_executor.value().reset();
    FinishTaskAndLogErrors(task_id, std::move(responses), std::move(callback));
    return;
  };

  return CreateTask(session_id, task_id, std::move(task), std::move(dep_tasks),
                    cancelled, std::move(callback));
}

absl::StatusOr<int> ThreadedExecutionManager::GetCurrentStep(
    const SessionInfo& session_info) {
  ABSL_ASSIGN_OR_RETURN(auto llm_executor,
                        resource_manager_->AcquireExecutorWithContextHandler(
                            session_info.context_handler));
  return llm_executor->GetCurrentStep();
}

absl::Status ThreadedExecutionManager::SetCurrentStep(SessionId session_id,
                                                      int target_step) {
  ABSL_ASSIGN_OR_RETURN(const std::shared_ptr<SessionInfo> session_info,
                        GetMutableSessionInfo(session_id));
  absl::MutexLock rewind_lock(rewind_mutex_);
  ABSL_ASSIGN_OR_RETURN(auto llm_executor,
                        resource_manager_->AcquireExecutorWithContextHandler(
                            session_info->context_handler));
  ABSL_ASSIGN_OR_RETURN(int current_step, llm_executor->GetCurrentStep());
  if (target_step > current_step) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Target step is greater than the current step: ", current_step));
  }
  ABSL_RETURN_IF_ERROR(llm_executor->SetCurrentStep(target_step));
  return UpdateLastPrefillTokenId(*llm_executor, *session_info);
}

absl::StatusOr<std::unique_ptr<ProcessedContext>>
ThreadedExecutionManager::SaveContext(const SessionInfo& session_info) {
  ABSL_ASSIGN_OR_RETURN(auto llm_executor,
                        resource_manager_->AcquireExecutorWithContextHandler(
                            session_info.context_handler));
  return llm_executor->SaveContext();
}

absl::Status ThreadedExecutionManager::RestoreContext(
    SessionId session_id, std::unique_ptr<ProcessedContext> processed_context) {
  ABSL_ASSIGN_OR_RETURN(const std::shared_ptr<SessionInfo> session_info,
                        GetMutableSessionInfo(session_id));
  absl::MutexLock rewind_lock(rewind_mutex_);
  ABSL_ASSIGN_OR_RETURN(auto llm_executor,
                        resource_manager_->AcquireExecutorWithContextHandler(
                            session_info->context_handler));
  ABSL_RETURN_IF_ERROR(
      llm_executor->RestoreContext(std::move(processed_context)));
  return UpdateLastPrefillTokenId(*llm_executor, *session_info);
}

absl::StatusOr<std::shared_ptr<SessionInfo>>
ThreadedExecutionManager::GetMutableSessionInfo(SessionId session_id) {
  absl::MutexLock lock(session_and_task_lookup_mutex_);
  auto it = session_lookup_.find(session_id);
  if (it == session_lookup_.end()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Session ", session_id, " not found in session list."));
  }
  return it->second;
}

absl::StatusOr<AudioExecutorProperties>
ThreadedExecutionManager::GetAudioExecutorProperties() const {
  return resource_manager_->GetAudioExecutorProperties();
}

absl::StatusOr<ExecutorAudioData> ThreadedExecutionManager::EncodeAudio(
    const SessionInfo& session_info, const TensorBuffer& spectrogram_tensor) {
  ABSL_ASSIGN_OR_RETURN(auto llm_executor,
                        resource_manager_->AcquireExecutorWithContextHandler(
                            session_info.context_handler));
  ABSL_ASSIGN_OR_RETURN(auto audio_executor,
                        resource_manager_->AcquireAudioExecutor());
  // The audio context is not cloned back to the context handler here. The
  // audio executor keeps the live state for the currently loaded context
  // handler, and the resource manager saves it lazily when switching to a
  // different context handler or when cloning the context handler.
  return audio_executor->Encode(spectrogram_tensor);
}

absl::Status ThreadedExecutionManager::ResetAudio(
    const SessionInfo& session_info) {
  ABSL_ASSIGN_OR_RETURN(auto llm_executor,
                        resource_manager_->AcquireExecutorWithContextHandler(
                            session_info.context_handler));
  ABSL_ASSIGN_OR_RETURN(auto audio_executor,
                        resource_manager_->AcquireAudioExecutor());
  // See EncodeAudio() for why the audio context is not updated in the context
  // handler here.
  auto reset_status = audio_executor->Reset();
  if (!reset_status.ok() && !absl::IsUnimplemented(reset_status)) {
    return reset_status;
  }
  return absl::OkStatus();
}

absl::StatusOr<ExecutorAudioData> ThreadedExecutionManager::FlushAudio(
    const SessionInfo& session_info) {
  ABSL_ASSIGN_OR_RETURN(auto llm_executor,
                        resource_manager_->AcquireExecutorWithContextHandler(
                            session_info.context_handler));
  ABSL_ASSIGN_OR_RETURN(auto audio_executor,
                        resource_manager_->AcquireAudioExecutor());
  auto audio_data = audio_executor->Flush();
  if (!audio_data.ok() && !absl::IsUnimplemented(audio_data.status())) {
    return audio_data.status();
  }
  // See EncodeAudio() for why the audio context is not cloned back here.
  if (!audio_data.ok()) {
    ExecutorAudioData empty_audio_data;
    empty_audio_data.SetValidTokens(0);
    return empty_audio_data;
  }
  return audio_data;
}

absl::StatusOr<VisionExecutorProperties>
ThreadedExecutionManager::GetVisionExecutorProperties() const {
  return resource_manager_->GetVisionExecutorProperties();
}

absl::Status ThreadedExecutionManager::DeleteSessionDebugCaptures(
    SessionId session_id) {
  constexpr absl::Duration kCallbackDrainTimeout = absl::Seconds(1);
  // FinishTask() invokes the user's terminal callback on
  // `callback_thread_pool_` before erasing the task from `active_tasks`. If a
  // caller woken by that callback calls DeleteSessionDebugCaptures()
  // immediately, wait briefly for `kLastCallbackQueued` tasks to finish
  // draining rather than failing with FailedPreconditionError.
  auto callbacks_drained = [this, session_id]() {
    session_and_task_lookup_mutex_.AssertReaderHeld();
    const auto session_it = session_lookup_.find(session_id);
    if (session_it == session_lookup_.end() ||
        session_it->second->active_tasks.empty()) {
      return true;
    }
    for (const TaskId task_id : session_it->second->active_tasks) {
      const auto task_it = task_lookup_.find(task_id);
      if (task_it == task_lookup_.end() ||
          task_it->second.task_state != TaskState::kLastCallbackQueued) {
        return true;
      }
    }
    return false;
  };
  {
    absl::MutexLock lock(session_and_task_lookup_mutex_);
    session_and_task_lookup_mutex_.AwaitWithTimeout(
        absl::Condition(&callbacks_drained), kCallbackDrainTimeout);
    const auto session_it = session_lookup_.find(session_id);
    if (session_it == session_lookup_.end()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Session ", session_id, " not found in session list."));
    }
    if (!session_it->second->active_tasks.empty()) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Session ", session_id,
          " has active tasks; wait until they finish before deleting debugger "
          "captures."));
    }
  }
  // Delete the files without holding `session_and_task_lookup_mutex_` so that
  // other sessions are not blocked on disk I/O.
  if (runtime_debugger_ == nullptr) {
    return absl::OkStatus();
  }
  return runtime_debugger_->DeleteSessionCaptures(session_id);
}

}  // namespace litert::lm
