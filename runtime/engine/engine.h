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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_ENGINE_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_ENGINE_H_

#include <memory>
#include <optional>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {

// Engine is the interface for the LLM runtime. It is responsible for
// - Initializing the LLM model and related resources, e.g. tokenizer,
//   embedder, etc.
// - Providing the APIs to create the Session.
//
// The Session is responsible for hosting the internal state (e.g. conversation
// history) of each separate interaction with LLM. It is created by the Engine
// and is responsible for:
// - Generating content from the input prompt/query.
// - Running the prefill and decode processes.
//
// Example usage:
//   // Create the model assets.
//   auto model_assets = ModelAssets::Create(model_path);
//   CHECK_OK(model_assets);
//
//   // Create the engine.
//   auto engine = Engine::CreateEngine(EngineSettings::CreateDefault(
//       model_assets, litert::lm::Backend::CPU));
//   CHECK_OK(engine);
//
//   // Create the session.
//   auto session = engine->CreateSession(SessionConfig::CreateDefault());
//   CHECK_OK(session);
//
//   // Run generate content.
//   auto responses = (*session)->GenerateContent({InputText("What's the tallest
//   building in the world?")});
//   CHECK_OK(responses);
//
//   // Print the response.
//   std::cout << *responses << std::endl;
// SessionInterface is responsible for hosting the internal state (e.g.
// conversation history) of each separate interaction with LLM. It is created
// by the Engine and is responsible for:
// - Generating content from the input prompt/query.
// - Running the prefill and decode processes.
class SessionInterface {
 public:
  // The TaskController is responsible for controlling the async task
  // execution.
  class TaskController {
   public:
    TaskController() = default;

    // The TaskController is not copyable. This is to avoid
    // the user from accidentally copying the TaskController and calling the
    // CancelProcess function multiple times.
    TaskController(const TaskController&) = delete;
    TaskController& operator=(const TaskController&) = delete;

    // The TaskController is movable.
    TaskController(TaskController&&) = default;
    TaskController& operator=(TaskController&&) = default;

    // The TaskController destructor.
    virtual ~TaskController() = default;

    // Waits until all the tasks are done or the timeout is reached. The
    // function will return error if the timeout is reached.
    virtual absl::Status WaitUntilDone(absl::Duration timeout) {
      return absl::UnimplementedError("Not implemented.");
    };

    // Cancels the ongoing inference process. Note that if this function is
    // called after the inference process is done, the function will be a
    // no-op.
    virtual absl::Status Cancel() {
      return absl::UnimplementedError("Not implemented.");
    };
  };

  virtual ~SessionInterface() = default;

  // High-level API to generate content from the input prompt/query. This
  // function will handle the prefill and decode processes internally and
  // the usage is similar to the Gemini Text Generation API
  // (https://ai.google.dev/gemini-api/docs/text-generation).
  //
  // DEPRECATED: Prefer using the Conversation API (Conversation::SendMessage /
  // SendMessageStream) for chat and context management. For fine-grained
  // control over execution steps or single-turn inference, use RunPrefill and
  // RunDecode.
  // - contents: The input data for generation.
  // Returns CANCELLED, without partial output, if `CancelProcess()` interrupts
  // it, and FAILED_PRECONDITION if earlier work of the session was
  // interrupted.
  ABSL_DEPRECATED(
      "Prefer Conversation API for chat/context management, or RunPrefill and "
      "RunDecode for fine-grained execution control.")
  virtual absl::StatusOr<Responses> GenerateContent(
      const std::vector<InputData>& contents) = 0;

  // This is a not blocking call and the function will return right away. The
  // result will be streamed through the callback.
  //
  // DEPRECATED: Prefer using the Conversation API (Conversation::SendMessage /
  // SendMessageStream) for chat and context management. For fine-grained
  // control over execution steps or single-turn inference, use RunPrefill and
  // RunDecode.
  //
  // - contents: The input data for generation.
  // - callback: Callback to receive streamed results.
  //   Note:
  //     - If the generation is done successfully, the callback will be
  //       called with empty responses to signal the completion.
  //     - If there is an error during the streaming process, the callback
  //       will be called with the error status and no further results will be
  //       sent.
  //     - If the generation is cancelled, the callback will be called
  //       with a Cancellation error.
  ABSL_DEPRECATED(
      "Prefer Conversation API for chat/context management, or RunPrefill and "
      "RunDecode for fine-grained execution control.")
  virtual absl::Status GenerateContentStream(
      const std::vector<InputData>& contents,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) = 0;

  // Same as above, but with a custom decode config.
  //
  // DEPRECATED: Prefer using the Conversation API (Conversation::SendMessage /
  // SendMessageStream) for chat and context management. For fine-grained
  // control over execution steps or single-turn inference, use RunPrefill and
  // RunDecode.
  // - decode_config: configuration for the model decode process.
  ABSL_DEPRECATED(
      "Prefer Conversation API for chat/context management, or RunPrefill and "
      "RunDecode for fine-grained execution control.")
  virtual absl::Status GenerateContentStream(
      const std::vector<InputData>& contents,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
      const DecodeConfig& decode_config) = 0;

  // Scores the target text after the prefill process is done. This function
  // only runs decode steps to fetch the output logits that are used to
  // calculate the score of each target text.
  // Every call changes the model memory: it consumes the pending input token,
  // and for a multi-token target it also writes every target token except the
  // last one. Rewind the session (for example to a checkpoint) before running
  // further prefill or decode on it.
  // - target_text: The target text to score. Pass one target text, or several
  //   target texts that are each a single token; any other list returns
  //   kInvalidArgument. Several targets are all scored from the logits of one
  //   decode step and need a session with one output candidate.
  // - store_token_lengths: Whether to store the token lengths of the target
  //   texts in `Responses`.
  // - returns: This function returns the score associated with each target
  // text, in the order of `target_text`. Each score is the log likelihood of
  // the target text given the prefilled context: the sum of the log
  // probabilities of its tokens.
  // Returns CANCELLED if `CancelProcess()` interrupts it, and
  // FAILED_PRECONDITION if earlier work of the session was interrupted.
  // If waiting for completion fails (for example, on stall timeout), active
  // tasks in the session are cancelled (see `CancelProcess()`).
  virtual absl::StatusOr<Responses> RunTextScoring(
      const std::vector<absl::string_view>& target_text,
      bool store_token_lengths) = 0;

  // Similar to the above RunTextScoring function, but this is a not blocking
  // call and the function will return right away. The processing status will
  // be signaled through the callback. The same rules for `target_text` apply,
  // and an invalid `target_text` is rejected before any work is queued.
  // - target_text: The target text to score.
  // - callback: Callback to receive the scoring results.
  // - store_token_lengths: Whether to store the token lengths of the target
  //   texts in `Responses`.
  virtual absl::StatusOr<std::unique_ptr<TaskController>> RunTextScoringAsync(
      const std::vector<absl::string_view>& target_text,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
      bool store_token_lengths) {
    return absl::UnimplementedError("Not implemented.");
  }

  // Adds the input prompt/query to the model for starting the prefilling
  // process. Note that the user can break down their prompt/query into
  // multiple chunks and call this function multiple times.
  //
  // This is a blocking call and the function will return when the prefill
  // process is done. Returns CANCELLED if `CancelProcess()` interrupts it, and
  // FAILED_PRECONDITION if earlier work of the session was interrupted. If
  // waiting for completion fails (for example, on stall timeout), active tasks
  // in the session are cancelled (see `CancelProcess()`).
  virtual absl::Status RunPrefill(const std::vector<InputData>& contents) = 0;

  // This is a not blocking call and the function will return right away. The
  // processing status will be signaled through the callback.
  virtual absl::StatusOr<std::unique_ptr<TaskController>> RunPrefillAsync(
      const std::vector<InputData>& contents,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
    return absl::UnimplementedError("Not implemented.");
  }

  // Similar to RunPrefillAsync, but accepts preprocessed (e.g., tokenized)
  // contents.
  // This is a non-blocking call and the function will return right away. The
  // processing status will be signaled through the callback.
  // - preprocessed_contents: The preprocessed input data.
  // - callback: Callback to receive the prefill results.
  virtual absl::StatusOr<std::unique_ptr<TaskController>>
  PrefillPreprocessedContents(
      std::vector<InputData> preprocessed_contents,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
    return absl::UnimplementedError("Not implemented.");
  }

  // Starts the decoding process for the model to predict the response based
  // on the input prompt/query added after using RunPrefill* functions.
  // This is a blocking call and the function will return when the decoding
  // process is done. Returns CANCELLED, without the partial output, if
  // `CancelProcess()` interrupts it, and FAILED_PRECONDITION if earlier work
  // of the session was interrupted. If waiting for completion fails (for
  // example, on stall timeout), active tasks in the session are cancelled (see
  // `CancelProcess()`).
  virtual absl::StatusOr<Responses> RunDecode() = 0;

  // Same as above, but with a custom decode config.
  // - decode_config: configuration for the model decode process.
  virtual absl::StatusOr<Responses> RunDecode(
      const DecodeConfig& decode_config) = 0;

  // Startes the decoding process for the model to predict the response based
  // on the input prompt/query added after using RunPrefill* functions.
  // This is a not blocking call and the function will return right away. The
  // result will be streamed through the callback.
  // - callback: Callback to receive streamed results.
  virtual absl::StatusOr<std::unique_ptr<TaskController>> RunDecodeAsync(
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
    return absl::UnimplementedError("Not implemented.");
  }

  // Same as above, but with a custom decode config.
  // - decode_config: configuration for the model decode process.
  virtual absl::StatusOr<std::unique_ptr<TaskController>> RunDecodeAsync(
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
      const DecodeConfig& decode_config) {
    return absl::UnimplementedError("Not implemented.");
  }

  // Returns the benchmark info for the session. Returns error if the
  // benchmark is not enabled.
  virtual absl::StatusOr<BenchmarkInfo> GetBenchmarkInfo() = 0;

  // Returns the mutable benchmark info for the session. Returns error if the
  // benchmark is not enabled.
  virtual absl::StatusOr<BenchmarkInfo*> GetMutableBenchmarkInfo() = 0;

  // Cancels the ongoing inference process. A blocking call that it interrupts
  // (`RunPrefill`, `RunDecode`, `GenerateContent`, `RunTextScoring`) returns
  // CANCELLED, without partial output. A stream that it interrupts ends with
  // CANCELLED (or a `Responses` in a cancelled `TaskState` for the `*Async`
  // functions).
  //
  // It only requests the cancellation and does not wait for it, and it may be
  // called from a stream callback of the session while handling a chunk that
  // is not the last one. It can be called again; a later call doesn't change
  // the result.
  //
  // If the session has no in-flight task, it does nothing and the session
  // stays usable. This includes a cancel that lands just before a call starts:
  // that call then runs to the end.
  //
  // A session whose work was interrupted can't be reused: every later call
  // that runs or changes the session (prefill, decode, scoring, clone,
  // checkpoints and rewinds) returns FAILED_PRECONDITION. Only delete it;
  // calls that only read its state or wait for it (e.g. `WaitUntilDone()`,
  // `GetBenchmarkInfo()`) keep working. To try again, clone the session before
  // running the call that may be cancelled, or create a new one. The same
  // applies after a blocking call fails because waiting for it timed out.
  virtual void CancelProcess() {
    ABSL_LOG(FATAL) << "CancelProcess is not implemented.";
  }

  // Waits until all the tasks of the session are done. Fails with
  // DEADLINE_EXCEEDED only if no task made progress (e.g. a decode step) for
  // `Engine::kDefaultTimeout`, so long but progressing generations finish.
  virtual absl::Status WaitUntilDone() = 0;

  // Clones the session.
  // The cloned session have all the settings and context
  // of the original session up to the point that the clone function is
  // called. Returns FAILED_PRECONDITION if work of the session was interrupted
  // (see `CancelProcess()`). If waiting for completion fails (for example, on
  // stall timeout), active tasks in the cloned session are cancelled (see
  // `CancelProcess()`).
  // - callback: Callback to when the streamed results.
  //
  // Example usage:
  //   Session session1 = engine->CreateSession(...);
  //   session1->Prefill("What is the tallest building ");
  //   Session session2 = session1->Clone();
  //   session1->Prefill("in the world?");
  //   session1->Decode();
  //   session2->Prefill("in France?");
  //   session2->Decode();
  virtual absl::StatusOr<std::unique_ptr<SessionInterface>> Clone() {
    return absl::UnimplementedError("Not implemented.");
  };

  // Clones the session asynchronously.
  // The cloned session have all the settings and context
  // of the original session up to the point that the clone function is
  // called.
  // - callback: Callback to when the streamed results.
  //
  // Example usage:
  //   Session session1 = engine->CreateSession(...);
  //   session1->RunPrefillAsync("What is the tallest building ", ...);
  //   Session session2 = session1->CloneAsync(...);
  //   session1->RunPrefillAsync("in the world?", ...);
  //   session1->RunDecodeAsync(...);
  //   session2->RunPrefillAsync("in France?", ...);
  //   session2->RunDecodeAsync(...);
  virtual absl::StatusOr<std::unique_ptr<SessionInterface>> CloneAsync(
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
    return absl::UnimplementedError("Not implemented.");
  };
  // Save the current step with the name `label`. You can later rewind to this
  // checkpoint using `RewindToCheckpoint(label)`. If the checkpoint name
  // already exists, the step number will be overwritten.
  virtual absl::Status SaveCheckpoint(absl::string_view label) {
    return absl::UnimplementedError("SaveCheckpoint not implemented.");
  }

  // Rewinds the session to the given checkpoint. Checkpoints after the
  // restored step will be removed. Returns an error if the checkpoint name
  // does not exist.
  virtual absl::Status RewindToCheckpoint(absl::string_view label) {
    return absl::UnimplementedError("RewindToCheckpoint not implemented.");
  }

  // Save the current step and processed context with the name `label`. You can
  // later restore to this context using `RestoreContext(label)`.
  // Saved contexts are single-use and are consumed upon restore.
  // If the label already exists, it will be overwritten.
  virtual absl::Status SaveContext(absl::string_view label) {
    return absl::UnimplementedError("SaveContext not implemented.");
  }

  // Restores the session to the given saved context, restoring and consuming
  // the processed context. The saved context itself and any checkpoints after
  // the restored step will be removed. Returns an error if the label does not
  // exist.
  virtual absl::Status RestoreContext(absl::string_view label) {
    return absl::UnimplementedError("RestoreContext not implemented.");
  }

  // Rewinds the session to a specific step number.
  virtual absl::Status RewindToStep(int step) {
    return absl::UnimplementedError("RewindToStep not implemented.");
  }

  // Get the current step of the session.
  virtual absl::StatusOr<int> GetCurrentStep() const {
    return absl::UnimplementedError("GetCurrentStep not implemented.");
  }

  // Get the reference to the session config for the session.
  virtual const SessionConfig& GetSessionConfig() const = 0;

  // Returns the debug info for the session, or nullopt if unsupported
  // or debugger is disabled.
  virtual std::optional<SessionDebugInfo> GetSessionDebugInfo() const {
    return std::nullopt;
  }

  // Deletes all AI Edge Debugger captures of this session while keeping the
  // session open. Call it between turns to keep only the latest captures, since
  // captures grow over long sessions, or before closing the session so that its
  // user-derived captures and empty capture directory are removed. Fails with
  // FailedPreconditionError while the session has active tasks. Succeeds
  // without doing anything when the debugger is not enabled or not supported by
  // the session. Must not be called from inside a task callback.
  virtual absl::Status DeleteDebugCaptures() { return absl::OkStatus(); }

  // Returns the LiteRT environment associated with this session, if available.
  // The returned pointer is non-owning and guaranteed valid as long as the
  // parent Engine is alive.
  virtual absl::StatusOr<const Environment*> GetEnvironment() const {
    return absl::UnimplementedError("GetEnvironment is not implemented.");
  }
};

// EngineT is the templated interface for the LLM runtime.
//
// By templating on `SessionT`, this interface allows custom implementations
// of the engine to yield specialized session types that don't necessarily
// adhere to or inherit from the default `SessionInterface`.
//
// This is particularly useful for advanced or custom use cases where consumers
// need access to specialized methods or extended state tracking not exposed by
// standard interfaces. It allows users to interact with custom sessions
// directly without having to perform dynamic casting or type erasure on the
// returned session pointer.
template <typename SessionT>
class EngineT {
 public:
  virtual ~EngineT() = default;

  using Session = SessionT;

  // Method to create the Session.
  virtual absl::StatusOr<std::unique_ptr<SessionT>> CreateSession(
      const SessionConfig& session_config) = 0;

  // Waits until the engine is done with all the tasks. The function will
  // return error if the timeout is reached.
  virtual absl::Status WaitUntilDone(absl::Duration timeout) {
    return absl::UnimplementedError("Not implemented.");
  }

  // Returns the EngineSettings currently used by the engine.
  virtual const EngineSettings& GetEngineSettings() const = 0;

  // Get the reference to the tokenizer for the engine.
  virtual const support::Tokenizer& GetTokenizer() const = 0;

  // Get the reference to the tokenizer for the engine for a specific model
  // type. Defaults to GetTokenizer() for kTfLitePrefillDecode.
  virtual absl::StatusOr<const support::Tokenizer*> GetTokenizer(
      proto::LlmMetadata::TfLiteModelType model_type) const {
    if (model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE) {
      return &GetTokenizer();
    }
    return absl::UnimplementedError(
        absl::StrCat("GetTokenizer for model type ",
                     proto::LlmMetadata::TfLiteModelType_Name(model_type),
                     " is not implemented."));
  }

  // Get the audio model properties for the session. This is only available
  // if the engine is created with audio modality enabled.
  virtual absl::StatusOr<AudioExecutorProperties> GetAudioExecutorProperties()
      const = 0;

  // Get the vision model properties for the session. This is only available
  // if the engine is created with vision modality enabled.
  virtual absl::StatusOr<VisionExecutorProperties> GetVisionExecutorProperties()
      const = 0;

  // Returns the immutable properties of the LLM executor, captured at engine
  // creation. Lock-free and safe to call during active decode turns or
  // streaming callbacks.
  virtual absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
      const = 0;

  // Updates whether to enable Metal residency set on GPU at runtime.
  //
  // To configure this setting during initialization, configure
  // AdvancedSettings::gpu_enable_metal_residency_set in EngineSettings before
  // creating the engine.
  //
  // When enabled on Apple platforms (macOS and iOS with Metal GPU backend),
  // this uses Apple's MTLResidencySet API to ensure model weights and
  // allocations remain resident in GPU memory, preventing memory swapping and
  // reducing allocation overhead.
  //
  // This setting is only supported on Apple platforms (macOS / iOS) with the
  // GPU backend. On other platforms (e.g. Linux, Android, Windows) or non-GPU
  // backends, this setting has no effect and is safely ignored.
  virtual absl::Status UpdateGpuEnableMetalResidencySet(
      bool enable_metal_residency_set) {
    return absl::UnimplementedError(
        "UpdateGpuEnableMetalResidencySet not implemented.");
  }

  // Returns the LiteRT environment managed by the engine.
  // The returned pointer is non-owning and guaranteed valid for the lifetime
  // of this engine.
  virtual absl::StatusOr<const Environment*> GetEnvironment() const {
    return absl::UnimplementedError("GetEnvironment is not implemented.");
  }

  // Default timeout duration for the engine/session processes. For
  // `Session::WaitUntilDone()`, it is a stall timeout that restarts whenever a
  // task makes progress; explicit `WaitUntilDone(timeout)` overloads treat
  // their argument as a total deadline.
  static constexpr absl::Duration kDefaultTimeout = absl::Minutes(10);
};

// Default Engine implementation using the standard SessionInterface.
//
// This alias maintains backward compatibility for existing code that expects a
// non-templated `Engine` type.
//
// DESIGN PATTERN:
// - Most standard use cases should use this `Engine` alias and the
//   corresponding
//   `SessionInterface` (accessible as `Engine::Session`).
// - Advanced users requiring custom Session APIs can instantiate `EngineT` with
//   their custom Session type (e.g., `EngineT<MyCustomSession>`). This allows
//   extending the Session capability without altering the core Engine interface
//   or resort to runtime type checks/casting.
using Engine = EngineT<SessionInterface>;

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_ENGINE_H_
