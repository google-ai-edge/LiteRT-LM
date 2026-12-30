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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_FRAMEWORK_RESOURCE_MANAGEMENT_EXECUTION_MANAGER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_FRAMEWORK_RESOURCE_MANAGEMENT_EXECUTION_MANAGER_H_

#include <atomic>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/no_repeat_ngram_config.h"
#include "runtime/components/constrained_decoding/repetition_penalty_config.h"
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler.h"
#include "runtime/components/stop_token_detector.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/framework/resource_management/context_handler/context_handler.h"

namespace litert::lm {

using SessionId = int;
using TaskId = int;

// All the information about a session.
// - session_config: The config of the session.
// - context_handler: The context handler of the session.
// - sampler: The sampler of the session.
// - random_state: The random state of the session, which every task that can
//   sample draws from. A cloned session starts from a copy of it.
// - last_prefill_token_id: The last prefill token ID of the session.
// - stop_token_detector: The stop token detector of the session.
// - benchmark_info: The benchmark info of the session.
// - active_tasks: The active tasks of the session.
struct SessionInfo {
  SessionConfig session_config;
  std::shared_ptr<ContextHandler> context_handler;
  std::unique_ptr<Sampler> sampler;
  RandomState random_state;
  int last_prefill_token_id = 0;
  std::unique_ptr<StopTokenDetector> stop_token_detector;
  std::optional<BenchmarkInfo> benchmark_info = std::nullopt;
  absl::flat_hash_set<TaskId> active_tasks = {};
  // Set to true when ReleaseSession() is called so streaming callbacks running
  // under the executor lock can check session liveness without acquiring
  // session_and_task_lookup_mutex_.
  std::shared_ptr<std::atomic<bool>> is_released =
      std::make_shared<std::atomic<bool>>(false);
};

// All the information about a task.
// - session_id: The ID of the session that created the task.
// - task: The task function. This is the function that will be executed by the
//   execution manager. Will be retrieved and moved by the queue task function.
// - task_state: The state of the task.
// - dependent_tasks: The dependent tasks that should be done before the task
//   starts.
// - following_tasks: The following tasks that are waiting for the task to
//   finish.
// - callback: The callback function. This is the function that will be called
//   when the task is done. Will be retrieved and moved by the start task
//   function.
struct TaskInfo {
  SessionId session_id;
  absl::AnyInvocable<void()> task;
  TaskState task_state = TaskState::kUnknown;
  absl::flat_hash_set<TaskId> dependent_tasks = {};
  absl::flat_hash_set<TaskId> following_tasks = {};
  std::shared_ptr<std::atomic<bool>> cancelled = nullptr;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback;
};

// The execution manager is responsible for managing the execution of the tasks.
// It will handle the scheduling of the tasks and the dependencies between them.
// Note: The execution manager interface defines the methods for managing tasks
// and sessions.
class ExecutionManager {
 public:
  virtual ~ExecutionManager() = default;

  // Waits until the task is done or the timeout is reached.
  // Returns:
  // - OK if the task is done.
  // - DEADLINE_EXCEEDED if the timeout is reached.
  // - Other errors if the task is failed.
  virtual absl::Status WaitUntilDone(TaskId task_id,
                                     absl::Duration timeout) = 0;

  // Waits until all tasks of the session are done.
  // `stall_timeout` is not a total deadline: it restarts whenever any task of
  // the execution manager makes progress (e.g. a decode step or a finished
  // task), so a long but progressing session never times out.
  // Returns:
  // - OK if all tasks of the session are done.
  // - DEADLINE_EXCEEDED if no task made progress for at least `stall_timeout`
  //   (implementations may take up to twice that to notice).
  virtual absl::Status WaitUntilSessionDone(SessionId session_id,
                                            absl::Duration stall_timeout) = 0;

  // Updates whether to enable Metal residency set on GPU at runtime.
  virtual absl::Status UpdateGpuEnableMetalResidencySet(
      bool enable_metal_residency_set) {
    return absl::UnimplementedError(
        "UpdateGpuEnableMetalResidencySet not implemented.");
  }

  // Waits until all tasks are done or the timeout is reached.
  // Returns:
  // - OK if all tasks are done.
  // - DEADLINE_EXCEEDED if the timeout is reached.
  // - Other errors if any of the tasks is failed.
  virtual absl::Status WaitUntilAllDone(absl::Duration timeout) = 0;

  // Returns a new session ID.
  // The returned session ID is guaranteed to be unique.
  virtual absl::StatusOr<SessionId> RegisterNewSession(
      SessionConfig session_config,
      std::optional<BenchmarkInfo> benchmark_info) = 0;

  absl::StatusOr<SessionId> RegisterNewSession(SessionConfig session_config) {
    return RegisterNewSession(std::move(session_config), std::nullopt);
  }

  // Releases the session with the given session ID.
  virtual absl::Status ReleaseSession(SessionId session_id) = 0;

  // Cancels all tasks in the session with the given session ID.
  virtual absl::Status CancelAllTasksInSession(SessionId session_id) = 0;

  // Returns true if the session currently has any active tasks or pending
  // terminal callbacks (excluding callbacks in the batch currently executing
  // on this thread when called re-entrantly).
  virtual bool HasActiveTasks(SessionId session_id) const = 0;

  // Returns the session info with the given session ID.
  // Returns:
  // - The session info.
  // - INVALID_ARGUMENT if the session ID is not found.
  virtual absl::StatusOr<std::shared_ptr<const SessionInfo>> GetSessionInfo(
      SessionId session_id) = 0;

  // Returns the mutable benchmark info with the given session ID.
  // Note: The returned benchmark info is not thread-safe and should be used
  // with care to record appropriate metrics.
  // Returns:
  // - The mutable benchmark info.
  // - INVALID_ARGUMENT if the session ID is not found.
  virtual absl::StatusOr<BenchmarkInfo*> GetMutableBenchmarkInfo(
      SessionId session_id) = 0;

  // Returns a new task ID.
  // The returned task ID is guaranteed to be unique.
  virtual absl::StatusOr<TaskId> GetNewTaskId() = 0;

  // Adds a prefill task to the execution manager.
  // - session_id: The ID of the session that created the task.
  // - task_id: The task ID of the task.
  // - inputs: The inputs of the prefill task.
  // - dep_tasks: The dependent tasks that should be done before the prefill
  //   task starts.
  // - cancelled: The cancelled flag for the prefill task.
  // - callback: The callback function.
  virtual absl::Status AddPrefillTask(
      SessionId session_id, TaskId task_id, std::vector<InputData> inputs,
      absl::flat_hash_set<TaskId> dep_tasks,
      std::shared_ptr<std::atomic<bool>> absl_nonnull cancelled,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) = 0;

  // Adds a decode task to the execution manager.
  // - session_id: The ID of the session that created the task.
  // - task_id: The task ID of the task.
  // - dep_tasks: The dependent tasks that should be done before the decode
  //   task starts.
  // - repetition_penalty_config: The repetition penalty config for the decode
  //   task.
  // - no_repeat_ngram_config: The no repeat ngram config for the decode task.
  // - suppress_tokens_config: The suppress tokens config for the decode task.
  // - constraint: The constraint for the decode task.
  // - cancelled: The cancelled flag for the decode task.
  // - callback: The callback function. The terminal responses of the turn carry
  //   its executor stats, if the executor reports them and the turn ran a step.
  // - draft_token_ids: The draft tokens that the decode task verifies first,
  //   if any (see `Tasks::Decode()`).
  virtual absl::Status AddDecodeTask(
      SessionId session_id, TaskId task_id,
      absl::flat_hash_set<TaskId> dep_tasks,
      RepetitionPenaltyConfig repetition_penalty_config,
      NoRepeatNgramConfig no_repeat_ngram_config,
      SuppressTokensConfig suppress_tokens_config,
      Constraint* absl_nullable constraint,
      std::shared_ptr<std::atomic<bool>> absl_nonnull cancelled,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
      int max_output_tokens,
      std::optional<int> thinking_token_budget = std::nullopt,
      std::vector<int> thinking_start_token_ids = {},
      std::vector<int> thinking_end_token_ids = {},
      std::vector<int> draft_token_ids = {},
      std::vector<int> thinking_empty_body_end_token_ids = {}) = 0;

  // Adds a decode task to the execution manager with the maximum output tokens
  // set to infinity.
  absl::Status AddDecodeTask(
      SessionId session_id, TaskId task_id,
      absl::flat_hash_set<TaskId> dep_tasks,
      RepetitionPenaltyConfig repetition_penalty_config,
      NoRepeatNgramConfig no_repeat_ngram_config,
      SuppressTokensConfig suppress_tokens_config,
      Constraint* absl_nullable constraint,
      std::shared_ptr<std::atomic<bool>> absl_nonnull cancelled,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
    return AddDecodeTask(session_id, task_id, std::move(dep_tasks),
                         std::move(repetition_penalty_config),
                         std::move(no_repeat_ngram_config),
                         std::move(suppress_tokens_config), constraint,
                         std::move(cancelled), std::move(callback),
                         std::numeric_limits<int>::max(), std::nullopt, {}, {});
  }

  // Adds a clone session task to the execution manager.
  // - session_id: The ID of the session that created the task.
  // - task_id: The task ID of the task.
  // - dep_tasks: The dependent tasks that should be done before the clone
  //   session task starts.
  // - cloned_session_id: The ID of the cloned session.
  // - callback: The callback function.
  // TODO b/409401231 - Add unit tests for this function.
  virtual absl::Status AddCloneSessionTask(
      SessionId session_id, TaskId task_id,
      absl::flat_hash_set<TaskId> dep_tasks, SessionId cloned_session_id,
      std::shared_ptr<std::atomic<bool>> absl_nonnull cancelled,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) = 0;

  // Adds a text scoring task to the execution manager.
  // - session_id: The ID of the session that created the task.
  // - task_id: The task ID of the task.
  // - dep_tasks: The dependent tasks that should be done before the text
  //   scoring task starts.
  // - target_text: The target text to be scored.
  // - store_token_lengths: Whether to store the token lengths in the
  //   responses.
  // - cancelled: The cancelled flag for the text scoring task.
  // - callback: The callback function.
  virtual absl::Status AddTextScoringTask(
      SessionId session_id, TaskId task_id,
      absl::flat_hash_set<TaskId> dep_tasks,
      const std::vector<absl::string_view>& target_text,
      bool store_token_lengths,
      std::shared_ptr<std::atomic<bool>> absl_nonnull cancelled,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) = 0;

  // Returns the current step of the session.
  // - session_info: The session info of the session.
  // Returns:
  // - The current step of the session.
  virtual absl::StatusOr<int> GetCurrentStep(
      const SessionInfo& session_info) = 0;

  // Sets the current step of the session to the target step. The last token
  // of the context at that step becomes the token that the next decode of the
  // session starts from, as it is after a prefill.
  // - session_id: The ID of the session.
  // - target_step: The step to set the executor's current step to.
  // Returns:
  // - OK if the current step is set successfully.
  // - INVALID_ARGUMENT if the session ID is not found, or if the target step
  //   is greater than the current step.
  virtual absl::Status SetCurrentStep(SessionId session_id,
                                      int target_step) = 0;

  // Saves the processed context of the session.
  virtual absl::StatusOr<std::unique_ptr<ProcessedContext>> SaveContext(
      const SessionInfo& session_info) = 0;

  // Restores the processed context of the session. The last token of the
  // restored context at the executor's step becomes the token that the next
  // decode of the session starts from.
  // An executor may leave its step unchanged when it restores a context, so
  // the caller first sets the step at which the context was saved
  // (`SetCurrentStep()`).
  // Returns INVALID_ARGUMENT if the session ID is not found.
  virtual absl::Status RestoreContext(
      SessionId session_id,
      std::unique_ptr<ProcessedContext> processed_context) = 0;

  // Returns the audio executor properties.
  virtual absl::StatusOr<AudioExecutorProperties> GetAudioExecutorProperties()
      const = 0;

  // Synchronously encodes an audio spectrogram tensor into audio soft tokens
  // within the context of the given session.
  virtual absl::StatusOr<ExecutorAudioData> EncodeAudio(
      const SessionInfo& session_info,
      const TensorBuffer& spectrogram_tensor) = 0;

  // Resets the audio executor for the given session.
  virtual absl::Status ResetAudio(const SessionInfo& session_info) = 0;

  // Flushes remaining buffered audio frames from the audio executor for the
  // given session.
  virtual absl::StatusOr<ExecutorAudioData> FlushAudio(
      const SessionInfo& session_info) = 0;

  // Returns the vision executor properties.
  virtual absl::StatusOr<VisionExecutorProperties> GetVisionExecutorProperties()
      const = 0;

  // Returns true if the AI Edge Debugger is active for this execution manager,
  // i.e. it captures tensors and token traces for its sessions.
  virtual bool IsDebuggerEnabled() const { return false; }

  // Deletes all AI Edge Debugger captures of `session_id` while keeping the
  // session open for subsequent turns. Fails with InvalidArgumentError if
  // `session_id` is not found, or FailedPreconditionError while the session
  // has active tasks. Succeeds without doing anything when the debugger is not
  // enabled. Must not be called from inside a task callback.
  virtual absl::Status DeleteSessionDebugCaptures(SessionId session_id) {
    return absl::OkStatus();
  }
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_FRAMEWORK_RESOURCE_MANAGEMENT_EXECUTION_MANAGER_H_
