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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_CONVERSATION_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_CONVERSATION_H_

#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "nlohmann/json_fwd.hpp"  // from @nlohmann_json
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/constraint_provider.h"
#include "runtime/components/constrained_decoding/constraint_provider_config.h"
#include "runtime/components/constrained_decoding/no_repeat_ngram_config.h"
#include "runtime/components/constrained_decoding/repetition_penalty_config.h"
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/components/constrained_decoding/tool_choice.h"
#include "runtime/components/prompt_template.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/config_registry.h"
#include "runtime/conversation/model_data_processor/model_data_processor.h"
#include "runtime/conversation/thinking_config.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {

// Configuration for the Conversation instance. This class is used to initialize
// the Conversation instance.
//
// To create a ConversationConfig, use ConversationConfig::CreateDefault() to
// create a default config, or use the ConversationConfig::Builder() to build a
// custom config.
//
// Note: Consider to remove ConversationConfig and use ConversationBuilder to
// build Conversation.
class ConversationConfig {
 public:
  // Creates a default ConversationConfig from the given Engine.
  // Args:
  // - `engine`: The Engine instance to be used for creating the default config.
  static absl::StatusOr<ConversationConfig> CreateDefault(const Engine& engine);

  // Returns the SessionConfig used for creating the ConversationConfig.
  const SessionConfig& GetSessionConfig() const { return session_config_; }

  // Returns the Preface used for creating the ConversationConfig.
  const Preface& GetPreface() const { return preface_; }

  // Returns the PromptTemplate used for creating the ConversationConfig.
  const PromptTemplate& GetPromptTemplate() const { return prompt_template_; }

  // Returns the DataProcessorConfig used for creating the ConversationConfig.
  const DataProcessorConfig& GetProcessorConfig() const {
    return processor_config_;
  }

  // Returns whether constrained decoding is enabled.
  bool constrained_decoding_enabled() const {
    return constrained_decoding_enabled_;
  }

  // Returns whether the preface should be prefilled when the Conversation is
  // created. This will make the first response faster, but take longer to
  // initialize.
  bool prefill_preface_on_init() const { return prefill_preface_on_init_; }

  // Returns the channels configured for the conversation.
  const std::vector<Channel>& GetChannels() const { return channels_; }

  // Returns whether to filter channel content from the KV cache.
  bool filter_channel_content_from_kv_cache() const {
    return filter_channel_content_from_kv_cache_;
  }

  // Returns whether to defer the end-of-turn callback until the post-turn
  // channel-filter KV-cache refill finishes.
  bool wait_for_channel_content_refill() const {
    return wait_for_channel_content_refill_;
  }

  // Returns whether to return an error status when a tool call fails to parse.
  bool return_error_on_parse_failure() const {
    return return_error_on_parse_failure_;
  }

  // Returns whether a reply that is cut off at the max number of tokens fails
  // with an error. See `Builder::SetReturnErrorOnMaxTokensReached()`.
  bool return_error_on_max_tokens_reached() const {
    return return_error_on_max_tokens_reached_;
  }

  // Returns the thinking configuration.
  std::optional<ThinkingConfig> thinking_config() const {
    return thinking_config_;
  }

  // Returns whether thinking/reasoning generation is enabled.
  bool enable_thinking() const {
    return thinking_config_.has_value() && thinking_config_->enable_thinking();
  }

  // Returns whether to stream tool call tokens.
  bool stream_tool_calls() const { return stream_tool_calls_; }

  // Returns the channel name for tool call tokens if they are streamed.
  const std::string& stream_tool_calls_channel_name() const {
    return stream_tool_calls_channel_name_;
  }

  // Returns whether to enable rewinding behavior (moving backwards in context
  // without fully resetting to the beginning of the conversation).
  bool enable_rewinding() const { return enable_rewinding_; }

  // Returns whether loading media from filesystem paths ("path") is allowed.
  bool allow_file_paths() const { return allow_file_paths_; }

 public:
  // Builder class for ConversationConfig.
  //
  // Example usage:
  //   // Create a ConversationConfig instance using the Builder.
  //   ABSL_ASSIGN_OR_RETURN(auto conversation_config,
  //                    ConversationConfig::Builder()
  //                        .SetEnableConstrainedDecoding(true)
  //                        .SetPrefillPrefaceOnInit(true)
  //                        .Build(*engine));
  class Builder {
   public:
    // Sets the SessionConfig to be used for creating the ConversationConfig.
    Builder& SetSessionConfig(const SessionConfig& session_config) {
      session_config_ = session_config;
      return *this;
    }

    // Sets the Preface for the conversation. The Preface provides
    // the initial background for the conversation, tool uses and extra
    // context for the conversation. If not provided, the conversation will
    // start with an empty Preface.
    Builder& SetPreface(const Preface& preface) {
      preface_ = preface;
      return *this;
    }

    // Sets the PromptTemplate instance to be used for the conversation. If
    // not provided, the conversation will use the template read from the model
    // metadata.
    Builder& SetOverwritePromptTemplate(
        const PromptTemplate& overwrite_prompt_template) {
      overwrite_prompt_template_ = overwrite_prompt_template;
      return *this;
    }

    // Sets the configuration for the model data processor. If not provided,
    // the default config for the model type's data processor will be used.
    // Most of the time, the users don't need to provide the data processor
    // config.
    Builder& SetOverwriteProcessorConfig(
        const DataProcessorConfig& overwrite_processor_config) {
      overwrite_processor_config_ = overwrite_processor_config;
      return *this;
    }

    // Sets whether to enable constrained decoding. If true, constrained
    // decoding will be used, primarily for function calling.
    Builder& SetEnableConstrainedDecoding(bool enable_constrained_decoding) {
      enable_constrained_decoding_ = enable_constrained_decoding;
      return *this;
    }

    // Sets whether to prefill the preface on init. If true, the preface will
    // be prefilled on init, which will make the first response faster, but
    // take longer to initialize.
    Builder& SetPrefillPrefaceOnInit(bool prefill_preface_on_init) {
      prefill_preface_on_init_ = prefill_preface_on_init;
      return *this;
    }

    // Sets the configuration for the constraint provider.
    Builder& SetConstraintProviderConfig(
        const ConstraintProviderConfig& constraint_provider_config) {
      constraint_provider_config_ = constraint_provider_config;
      return *this;
    }

    // Sets the channels for the conversation.
    Builder& SetChannels(const std::vector<Channel>& channels) {
      channels_ = channels;
      return *this;
    }

    // Sets whether to filter channel content from the KV cache. This is useful
    // when the model responds with "channel" content, e.g. thinking/reasoning
    // tokens, that should not be persisted in the KV cache.
    //
    // It is ignored, i.e. channel content is not filtered, when the engine
    // benchmarks a fixed number of prefill tokens
    // (`BenchmarkParams.num_prefill_tokens > 0`), so that the prompt stays the
    // last prefill turn of the benchmark.
    Builder& SetFilterChannelContentFromKvCache(
        bool filter_channel_content_from_kv_cache) {
      filter_channel_content_from_kv_cache_ =
          filter_channel_content_from_kv_cache;
      return *this;
    }

    // Sets whether to defer the end-of-turn callback until the post-turn
    // channel-filter KV-cache refill finishes (only applies when
    // `filter_channel_content_from_kv_cache` is true). Defaults to false so
    // end-of-turn fires immediately while the refill runs in the background.
    // Set to true so `GetTokenCount()` inside the end-of-turn callback observes
    // the settled post-refill step; if the refill fails or is cancelled, the
    // error status replaces the end-of-turn message in `SendMessageAsync()`
    // (and fails synchronous `SendMessage()`), even though streamed chunks have
    // already been emitted and the reply has already been committed to
    // conversation history.
    Builder& SetWaitForChannelContentRefill(
        bool wait_for_channel_content_refill) {
      wait_for_channel_content_refill_ = wait_for_channel_content_refill;
      return *this;
    }

    // Sets whether to return an error status when a tool call fails to parse.
    Builder& SetReturnErrorOnParseFailure(bool return_error_on_parse_failure) {
      return_error_on_parse_failure_ = return_error_on_parse_failure;
      return *this;
    }

    // Sets what happens when the model's reply is cut off because the
    // conversation reaches the max number of tokens (the size of the context
    // window):
    // - false (default): the reply generated so far is returned as a
    //   successful response.
    // - true: the message fails with a RESOURCE_EXHAUSTED error and is removed
    //   from the history.
    //
    // This setting only applies to the reply. If the input of a message does
    // not fit in the space left in the context window (e.g. because an earlier
    // reply filled it), the message always fails with RESOURCE_EXHAUSTED and
    // is removed from the history, regardless of this setting, because no
    // reply was generated that could be returned.
    Builder& SetReturnErrorOnMaxTokensReached(
        bool return_error_on_max_tokens_reached) {
      return_error_on_max_tokens_reached_ = return_error_on_max_tokens_reached;
      return *this;
    }

    // Sets the thinking configuration.
    Builder& SetThinkingConfig(ThinkingConfig thinking_config) {
      thinking_config_ = thinking_config;
      return *this;
    }

    // Sets whether to stream tool call tokens.
    Builder& SetStreamToolCalls(bool stream_tool_calls,
                                const std::string& channel_name = "tool_call") {
      stream_tool_calls_ = stream_tool_calls;
      stream_tool_calls_channel_name_ = channel_name;
      return *this;
    }

    // Sets whether to enable rewinding (`SaveCheckpoint` /
    // `RewindToCheckpoint`) instead of context saving/restoring (`SaveContext`
    // / `RestoreContext`). If not explicitly set, defaults to `false` on
    // `Backend::CPU`, `Backend::GPU`, `Backend::NPU`, and
    // `Backend::GPU_ARTISAN` when `use_autosized_ringbuffers` is enabled, and
    // `true` otherwise.
    Builder& SetEnableRewinding(bool enable_rewinding) {
      enable_rewinding_ = enable_rewinding;
      return *this;
    }

    // Sets whether loading media from filesystem paths ("path") in messages is
    // allowed. Should be set to false when processing untrusted messages.
    Builder& SetAllowFilePaths(bool allow_file_paths) {
      allow_file_paths_ = allow_file_paths;
      return *this;
    }

    absl::StatusOr<ConversationConfig> Build(const Engine& engine) {
      return ConversationConfig::CreateInternal(
          engine, session_config_, preface_, overwrite_prompt_template_,
          overwrite_processor_config_, enable_constrained_decoding_,
          prefill_preface_on_init_, constraint_provider_config_, channels_,
          filter_channel_content_from_kv_cache_,
          wait_for_channel_content_refill_, return_error_on_parse_failure_,
          return_error_on_max_tokens_reached_, thinking_config_,
          stream_tool_calls_, stream_tool_calls_channel_name_,
          enable_rewinding_, allow_file_paths_);
    }

    // Returns a unique pointer to a ConversationConfig.
    absl::StatusOr<std::unique_ptr<ConversationConfig>> BuildUnique(
        const Engine& engine) {
      ABSL_ASSIGN_OR_RETURN(ConversationConfig config, Build(engine));
      return std::make_unique<ConversationConfig>(std::move(config));
    }

   private:
    SessionConfig session_config_ = SessionConfig::CreateDefault();
    std::optional<Preface> preface_;
    std::optional<PromptTemplate> overwrite_prompt_template_;
    std::optional<DataProcessorConfig> overwrite_processor_config_;
    bool enable_constrained_decoding_ = false;
    bool prefill_preface_on_init_ = false;
    std::optional<ConstraintProviderConfig> constraint_provider_config_;
    std::optional<std::vector<Channel>> channels_ = std::nullopt;
    bool filter_channel_content_from_kv_cache_ = true;
    bool wait_for_channel_content_refill_ = false;
    bool return_error_on_parse_failure_ = true;
    bool return_error_on_max_tokens_reached_ = false;
    std::optional<ThinkingConfig> thinking_config_ = std::nullopt;
    bool stream_tool_calls_ = false;
    std::string stream_tool_calls_channel_name_ = "tool_call";
    std::optional<bool> enable_rewinding_ = std::nullopt;
    bool allow_file_paths_ = true;
  };

  // Returns the constrained decoding config.
  const std::optional<ConstraintProviderConfig>& constraint_provider_config()
      const {
    return constraint_provider_config_;
  }

 private:
  // Creates a ConversationConfig.
  // Args:
  // - `engine`: The Engine instance to be used to validate the SessionConfig.
  // - `session_config`: The SessionConfig to be used for creating the
  //     ConversationConfig.
  // - `preface`: Optional Preface for the conversation. The Preface provides
  //     the initial background for the conversation, tool uses and extra
  //     context for the conversation. If not provided, the conversation will
  //     start with an empty Preface.
  // - `overwrite_prompt_template`: Optional PromptTemplate instance to be used
  //     for the conversation. If not provided, the conversation will use the
  //     template read from the model metadata "jinja_prompt_template". If not
  //     provided, LiteRT-LM will try to generate a default one based on the llm
  //     model type.
  // - `overwrite_processor_config`: Optional configuration for the model data
  //     processor, if not provided, the default config for the model type's
  //     data processor will be used. Most of the time, the users don't need to
  //     provide the data processor config.
  // - `enable_constrained_decoding`: Whether to enable constrained decoding. If
  //     true, constrained decoding will be used, primarily for function
  //     calling.
  // - `prefill_preface_on_init`: Whether to prefill the preface on init. If
  //     true, the preface will be prefilled on init, which will make the first
  //     response faster, but take longer to initialize.
  // - `channels`: The channels configured for the conversation.
  static absl::StatusOr<ConversationConfig> CreateInternal(
      const Engine& engine, const SessionConfig& session_config,
      std::optional<Preface> preface = std::nullopt,
      std::optional<PromptTemplate> overwrite_prompt_template = std::nullopt,
      std::optional<DataProcessorConfig> overwrite_processor_config =
          std::nullopt,
      bool enable_constrained_decoding = false,
      bool prefill_preface_on_init = false,
      std::optional<ConstraintProviderConfig> constraint_provider_config =
          std::nullopt,
      std::optional<std::vector<Channel>> channels = std::nullopt,
      bool filter_channel_content_from_kv_cache = false,
      bool wait_for_channel_content_refill = false,
      bool return_error_on_parse_failure = true,
      bool return_error_on_max_tokens_reached = false,
      std::optional<ThinkingConfig> thinking_config = std::nullopt,
      bool stream_tool_calls = false,
      const std::string& stream_tool_calls_channel_name = "tool_call",
      std::optional<bool> enable_rewinding = std::nullopt,
      bool allow_file_paths = true);

  explicit ConversationConfig(
      SessionConfig session_config, Preface preface,
      PromptTemplate prompt_template, DataProcessorConfig processor_config,
      bool constrained_decoding_enabled = false,
      bool prefill_preface_on_init = false,
      std::optional<ConstraintProviderConfig> constraint_provider_config =
          std::nullopt,
      std::vector<Channel> channels = {},
      bool filter_channel_content_from_kv_cache = false,
      bool wait_for_channel_content_refill = false,
      bool return_error_on_parse_failure = true,
      bool return_error_on_max_tokens_reached = false,
      std::optional<ThinkingConfig> thinking_config = std::nullopt,
      bool stream_tool_calls = false,
      const std::string& stream_tool_calls_channel_name = "tool_call",
      bool enable_rewinding = true, bool allow_file_paths = true)
      : session_config_(std::move(session_config)),
        preface_(std::move(preface)),
        prompt_template_(std::move(prompt_template)),
        processor_config_(std::move(processor_config)),
        constrained_decoding_enabled_(constrained_decoding_enabled),
        prefill_preface_on_init_(prefill_preface_on_init),
        constraint_provider_config_(std::move(constraint_provider_config)),
        channels_(std::move(channels)),
        filter_channel_content_from_kv_cache_(
            filter_channel_content_from_kv_cache),
        wait_for_channel_content_refill_(wait_for_channel_content_refill),
        return_error_on_parse_failure_(return_error_on_parse_failure),
        return_error_on_max_tokens_reached_(return_error_on_max_tokens_reached),
        thinking_config_(thinking_config),
        stream_tool_calls_(stream_tool_calls),
        stream_tool_calls_channel_name_(stream_tool_calls_channel_name),
        enable_rewinding_(enable_rewinding),
        allow_file_paths_(allow_file_paths) {}

  SessionConfig session_config_;
  Preface preface_;
  PromptTemplate prompt_template_;
  DataProcessorConfig processor_config_;
  bool constrained_decoding_enabled_;
  bool prefill_preface_on_init_;
  std::optional<ConstraintProviderConfig> constraint_provider_config_;
  std::vector<Channel> channels_;
  bool filter_channel_content_from_kv_cache_;
  bool wait_for_channel_content_refill_;
  bool return_error_on_parse_failure_;
  bool return_error_on_max_tokens_reached_;
  std::optional<ThinkingConfig> thinking_config_;
  bool stream_tool_calls_;
  std::string stream_tool_calls_channel_name_;
  bool enable_rewinding_;
  bool allow_file_paths_;
};

// Optional arguments for sending a message to the LLM.
struct OptionalArgs {
  // Whether there is a pending message to be sent. If true, only the prefill
  // stage of LLM will be triggered, and the following decode stage will be
  // skipped. This is useful for the case where we need to append multiple
  // messages to the conversation, but only want to generate a response once.
  //
  // To also trigger the decode stage, set this field to false. Or to explicitly
  // trigger the decode stage only, set this field to false and send an empty
  // content message.
  //
  // Note: this option is only valid for model templates and
  // ModelDataProcessor that supports single turn prompt rendering.
  //
  // Example usages:
  //
  // Append multiple messages to the conversation without triggering the decode
  // stage.
  //
  // ASSERT_OK(conversation->SendMessage(
  //   Message{{"role", "user"}, {"content", "Hello world!"}},
  //   {.has_pending_message = true}));
  //
  // ASSERT_OK(conversation->SendMessage(
  //   Message{{"role", "user"}, {"content", " This is a long message."}},
  //   {.has_pending_message = true}));
  //
  // By sending a message with has_pending_message set to false, the decode
  // stage will be triggered, and the decode result will be returned.
  //
  // ASSERT_OK(conversation->SendMessage(
  //   Message{{"role", "user"}, {"content", " This is the last message."}},
  //   {.has_pending_message = false}));
  //
  // Alternatively, send an empty message with has_pending_message set to false
  // to only trigger the decode stage.
  //
  // ASSERT_OK(conversation->SendMessage(
  //   Message{{"role", "user"}, {"content", " This is the last message."}},
  //   {.has_pending_message = true}));
  //
  // ASSERT_OK(conversation->SendMessage(
  //   Message{{"role", "user"}, {"content", ""}},
  //   {.has_pending_message = false}));
  bool has_pending_message = false;

  // The repetition penalty config to be used during decode.
  std::optional<RepetitionPenaltyConfig> repetition_penalty_config =
      std::nullopt;

  // The no repeat ngram config to be used during decode.
  std::optional<NoRepeatNgramConfig> no_repeat_ngram_config = std::nullopt;

  // The suppress tokens config to be used during decode. This overrides the
  // suppress tokens config in the ConversationConfig.
  std::optional<SuppressTokensConfig> suppress_tokens_config = std::nullopt;

  // The constraint to be used for constrained decoding.
  std::optional<ConstraintArg> decoding_constraint = std::nullopt;

  // Whether the model may, must, or must not call the tools for this message,
  // and which of them it may call. It only applies to this message, and only
  // when constrained decoding is enabled and the preface has tools. Without
  // it, the model's default tool call constraint is used.
  // `decoding_constraint` takes precedence over it.
  std::optional<ToolChoice> tool_choice = std::nullopt;

  // The arguments for the model data processor. Most of the time, the users
  // don't need to provide this argument.
  std::optional<DataProcessorArguments> args = std::nullopt;

  // The maximum number of tokens to generate during decode. For thinking
  // models, both thinking (reasoning) tokens and the final response tokens
  // count towards this limit.
  std::optional<int> max_output_tokens = std::nullopt;

  // The task group id for asynchronous tasks. If provided, the task
  // controller will be stored and can be cancelled by calling
  // `Conversation::CancelGroup(task_group_id)`.
  std::optional<std::string> task_group_id = std::nullopt;

  // The extra template context passed into PromptTemplateInput. This extra
  // context only applies to a single message and is merged with the extra
  // context provided in the Preface, overwriting existing keys.
  std::optional<nlohmann::ordered_json> extra_context = std::nullopt;

  // The thinking configuration. If provided, this value overrides the default
  // value in `ConversationConfig`.
  std::optional<ThinkingConfig> thinking_config = std::nullopt;
};

// A multi-turn centric stateful Conversation API for high-level user
// interaction. Conversation maintains the history for users, so the users'
// messages will be used as the LLM context through the conversation.
//
// Conversation handles the complex data processing logic for Session usage,
// including:
// - Prompt template rendering.
// - Role-based messages handling.
// - Multimodal input processing.
// - History management.
// - Model-specific data processing.
//
// Example usage:
//
//   // Create an Engine instance.
//   ABSL_ASSIGN_OR_RETURN(auto engine, Engine::Create(model_assets));
//
//   // Create a ConversationConfig instance from the Engine.
//   ABSL_ASSIGN_OR_RETURN(auto conversation_config,
//                    ConversationConfig::CreateDefault(*engine));
//
//   // Create a Conversation instance.
//   ABSL_ASSIGN_OR_RETURN(auto conversation,
//       Conversation::Create(*engine, conversation_config));
//
//   // Send a message to the LLM and returns the complete message.
//   ABSL_ASSIGN_OR_RETURN(const Message message,
//                    conversation->SendMessage(Message{
//                        {"role", "user"}, {"content", "Hello world!"}}));
//
//   // Send a message to the LLM and process the asynchronous message results
//   // via the user_callback. The user_callback is a user-defined callback
//   // function that handles the message results.
//   EXPECT_OK(conversation->SendMessageAsync(
//       Message{{"role", "user"}, {"content", "Hello world!"}},
//       [](absl::StatusOr<Message> message) {
//         // Handle the message results.
//         if (message.ok()) {
//           std::cout << "Message: " << std::endl;
//         }
//       });
//
class Conversation {
 public:
  // Waits for any in-flight session tasks and callbacks to finish while
  // `session_` and all Conversation members remain alive.
  ~Conversation();

  // Creates a Conversation instance from the the Engine and ConversationConfig.
  // Args:
  // - `engine`: The Engine instance to be used for creating the Conversation.
  // - `config`: The ConversationConfig instance to be used for creating the
  // Conversation.
  static absl::StatusOr<std::unique_ptr<Conversation>> Create(
      Engine& engine, const ConversationConfig& config);

  // Sends a message to the LLM and returns the complete message.
  // Args:
  // - `message`: The message (a JSON object) to be sent to the LLM.
  // - `optional_args`: The optional arguments for sending the message. See the
  //    definition of `OptionalArgs` for more details.
  // Returns :
  // - The complete message from the LLM, with the `finish_reason` and
  //   `executor_stats` of the end-of-turn message (see `end_of_turn.h`). The
  //   history keeps the message without them. When appending a message
  //   without a response, the end-of-turn message itself.
  // - RESOURCE_EXHAUSTED if the input of the message does not fit in the space
  //   left in the context window; the message is then removed from the history
  //   and the conversation can still be used for a message that fits.
  // - CANCELLED if `CancelProcess()` interrupts the message, and
  //   FAILED_PRECONDITION if an earlier message was interrupted.
  // If waiting for completion fails (for example, on stall timeout), active
  // tasks in the session are cancelled (see `CancelProcess()`).
  absl::StatusOr<Message> SendMessage(
      const Message& message, OptionalArgs optional_args = OptionalArgs());

  // Sends a message to the LLM and process the asynchronous message results via
  // the user_callback.
  // Args:
  // - `message`: The message (a JSON object) to be sent to the LLM.
  // - `user_callback`: The callback to receive the message events. The
  //    user_callback will be invoked in the following conditions:
  //    - On every new message chunk.
  //    - When the generation is complete, the user_callback will be invoked
  //      with the end-of-turn message, e.g. `{"role": "assistant",
  //      "finish_reason": "stop", "executor_stats": {...}}`. Detect it with
  //      `IsEndOfTurnMessage()` and read its stats with `GetExecutorStats()`
  //      (see `end_of_turn.h`).
  //    - When the generation is cancelled, the user_callback will be invoked
  //      with absl::CancelledError.
  //    - When an error occurs, the user_callback will be invoked with the error
  //      status.
  // - `optional_args`: The optional arguments for sending the message. See the
  //    definition of `OptionalArgs` for more details.
  // Returns :
  // - absl::OkStatus if the message is sent and processing successfully,
  //   otherwise the error status. FAILED_PRECONDITION if an earlier message was
  //   interrupted by `CancelProcess()`.
  absl::Status SendMessageAsync(
      const Message& message,
      absl::AnyInvocable<void(absl::StatusOr<Message>)> user_callback,
      OptionalArgs optional_args = OptionalArgs());

  // Triggers execution of, and waits for, all pending tasks in the session.
  //
  // This is required when the engine runs with single-threaded execution
  // enabled: work queued by the asynchronous APIs above only makes progress
  // while a caller drives it. With multi-threaded execution this simply blocks
  // until the pending work completes.
  absl::Status WaitUntilDone() {
    absl::Status status = session_->WaitUntilDone();
    if (absl::IsDeadlineExceeded(status)) {
      wait_timed_out_.store(true, std::memory_order_release);
    } else if (status.ok()) {
      wait_timed_out_.store(false, std::memory_order_release);
    }
    return status;
  }

  // Scores the target text after the prefill process is done. This function
  // will run the decode process (with the existing context history) by feeding
  // in the provided target text tokens and fetch the decode output logits that
  // corresponds to the target text tokens. This is useful for running certain
  // scoring metrics, e.g. perplexity.
  // Note that the function will NOT update the conversation history or the
  // internal state of the Conversation. The existing context history will
  // remain the same after the function call.
  // Note also that the function will NOT apply any additional prompt template
  // to the target text as the goal is to get the score of the raw target text.
  // Args:
  //   - target_text: The target text to score. Pass one target text, or
  //     several target texts that are each a single token; several targets
  //     are all scored from the logits of one decode step and need a session
  //     with one output candidate.
  //   - returns: This function returns the score associated with each of the
  //     target texts, in the order of `target_text`. The scores are the log
  //     likelihood of the target text given the existing context history.
  absl::StatusOr<Responses> RunTextScoring(
      const std::vector<absl::string_view>& target_text,
      OptionalArgs optional_args = OptionalArgs());

  // Similar to the above RunTextScoring function, but this is a not blocking
  // call and the function will return right away. The processing status will
  // be signaled through the callback.
  absl::Status RunTextScoringAsync(
      const std::vector<absl::string_view>& target_text,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
      OptionalArgs optional_args = OptionalArgs());

  // Returns the history of the conversation.
  // Note: the return value is a copy of the history, which may be expensive
  // for large history.
  std::vector<Message> GetHistory() const {
    absl::MutexLock lock(&history_mutex_);  // NOLINT
    return history_;
  }

  // Provides safe access to the conversation history without copying.
  // The provided visitor function is executed while the history mutex is held.
  // Args:
  // - visitor: The visitor function takes a const reference to the history
  //  vector.
  //
  // Example usage:
  //
  //   Message assistant_message;
  //   conversation->AccessHistory(
  //       [&assistant_message](const std::vector<Message>& history) {
  //         // Copy the last message to assistant_message. So we don't need to
  //         // copy the whole history, if we only need the last message.
  //         assistant_message = history.back();
  //       });
  void AccessHistory(absl::AnyInvocable<void(const std::vector<Message>&) const>
                         visitor) const {
    absl::MutexLock lock(&history_mutex_);  // NOLINT
    visitor(history_);
  }

  // Returns the configuration used for creating the Conversation.
  const ConversationConfig& GetConfig() const { return config_; }

  // Returns the number of tokens in the conversation KV Cache (prefill +
  // decode). This call does not wait for in-flight session tasks and is safe
  // to call from within `SendMessageAsync` callbacks. When channel content
  // filtering is enabled, either call `WaitUntilDone()` from a non-callback
  // thread before reading the token count, or configure
  // `ConversationConfig::Builder::SetWaitForChannelContentRefill(true)` to
  // observe the post-refill count inside the end-of-turn callback.
  absl::StatusOr<int> GetTokenCount() const;

  // Returns the number of tokens the given messages would consume if added
  // to the conversation, including template tokens and media (vision/audio)
  // soft tokens. This does not mutate the conversation or the KV cache.
  //
  // Args:
  // - `messages`: The messages (each a JSON object) to count tokens for.
  // - `optional_args`: Optional arguments for template rendering.
  absl::StatusOr<int> CountTokens(
      const std::vector<Message>& messages,
      const OptionalArgs& optional_args = OptionalArgs()) const;

  // Returns the benchmark info for the conversation. Under the hood, this
  // method triggers the benchmark info collection from the Session. This call
  // does not block on in-flight tasks and is safe to call from within
  // `SendMessageAsync` callbacks (e.g. on the first token to read TTFT).
  // Returns:
  // - The benchmark info for the conversation.
  absl::StatusOr<BenchmarkInfo> GetBenchmarkInfo();

  // Returns the mutable benchmark info for the conversation. Under the hood,
  // this method triggers the mutable benchmark info collection from the
  // Session. Returns:
  // - The mutable benchmark info for the conversation.
  absl::StatusOr<BenchmarkInfo*> GetMutableBenchmarkInfo();

  // Cancels the ongoing inference process, for asynchronous inference.
  //
  // It only requests the cancellation and does not wait for it, and it may be
  // called from the `SendMessageAsync` callback while handling a message that
  // is not the end-of-turn message. It can be called again; a later call
  // doesn't change the result.
  //
  // If no turn is in progress, it does nothing and the Conversation stays
  // usable. This includes a cancel that lands just before a call starts: that
  // call then runs to the end.
  //
  // A message that it interrupts ends with CANCELLED: `SendMessage` returns it
  // and `SendMessageAsync` delivers it to the callback.
  //
  // A Conversation whose turn was interrupted can't be reused: every later
  // `SendMessage`, `SendMessageAsync`, `RunTextScoring`, `RunTextScoringAsync`
  // and `Clone` returns FAILED_PRECONDITION. Only delete it; functions that
  // only read its state (e.g. `GetHistory()`, `GetTokenCount()`) or wait for it
  // keep working. To try again, clone the Conversation before sending the
  // message that may be cancelled, or create a new one. The same applies after
  // `SendMessage` fails because waiting for the session timed out.
  void CancelProcess();

  // Clones the conversation. The cloned conversation will be independent of the
  // original conversation, including the history, state, etc.
  //
  // Note that the cloned conversation will not clone the group_id of the
  // ongoing tasks. Returns FAILED_PRECONDITION if a message was interrupted by
  // `CancelProcess()`.
  absl::StatusOr<std::unique_ptr<Conversation>> Clone();

  // Cancels all ongoing asynchronous tasks with the given task_group_id.
  // Args:
  // - `task_group_id`: The id of the task group to cancel.
  // Note: after the cancellation, there is no guarantee that the internal state
  // of the Conversation is intact and therefore it is recommended to not
  // continue using the Conversation after cancellation.
  void CancelGroup(absl::string_view task_group_id);

  // Renders the message into a string for testing and logging purposes.
  //
  // This function does not need to be called for actual message sending, as the
  // `SendMessage` and `SendMessageAsync` functions will handle rendering
  // internally.
  absl::StatusOr<std::string> RenderMessageIntoString(
      const Message& message, OptionalArgs optional_args);

  // Renders the preface into a string for testing and logging purposes.
  absl::StatusOr<std::string> RenderPrefaceIntoString(
      OptionalArgs optional_args);

  // Returns debug info for this conversation's underlying session.
  std::optional<SessionDebugInfo> GetSessionDebugInfo() const {
    if (session_ != nullptr) {
      return session_->GetSessionDebugInfo();
    }
    return std::nullopt;
  }

  // Deletes all AI Edge Debugger captures of this conversation's underlying
  // session while keeping the conversation open for subsequent turns. Waits for
  // in-flight tasks of the session (including a background KV-cache refill
  // after channel content filtering) to finish before deleting. Succeeds
  // without doing anything when the debugger is not enabled. Must not be called
  // from within `SendMessageAsync` callbacks.
  absl::Status DeleteDebugCaptures() {
    if (session_ == nullptr) {
      return absl::FailedPreconditionError("Session is not available.");
    }
    ABSL_RETURN_IF_ERROR(session_->WaitUntilDone());
    return session_->DeleteDebugCaptures();
  }

 private:
  explicit Conversation(
      Engine& engine, std::unique_ptr<Engine::Session> session,
      std::unique_ptr<ModelDataProcessor> model_data_processor, Preface preface,
      PromptTemplate prompt_template, ConversationConfig config,
      std::unique_ptr<ConstraintProvider> constraint_provider = nullptr)
      : engine_(engine),
        model_data_processor_(std::move(model_data_processor)),
        preface_(preface),
        prompt_template_(std::move(prompt_template)),
        config_(config),
        constraint_provider_(std::move(constraint_provider)),
        session_(std::move(session)) {
    model_data_processor_->SetReturnErrorOnParseFailure(
        config_.return_error_on_parse_failure());
    model_data_processor_->SetAllowFilePaths(config_.allow_file_paths());
  }

  absl::StatusOr<std::string> GetSingleTurnText(
      const Message& message, const OptionalArgs& optional_args);

  absl::StatusOr<std::string> GetSingleTurnTextFromFullHistory(
      const Message& message, const OptionalArgs& optional_args);

  absl::StatusOr<std::string> GetSingleTurnTextFromSingleTurnTemplate(
      const Message& message, const OptionalArgs& optional_args);

  // Creates a `DecodeConfig` from the session/conversation parameters and
  // optional runtime overrides.
  //
  // `open_channel_name`: Indicates the name of an open channel tag right at the
  // end of the prefilled prompt text (if any), as determined by checking
  // whether the rendered prompt ends after a channel start tag (e.g.
  // `<think>\n`) without a matching end tag. When sending a message where the
  // thinking channel is prefilled (`open_channel_name ==
  // thinking_channel->channel_name`), this should be passed so that
  // `SetThinkingStartTokenIds` is configured empty (`{}`) and the constrained
  // decoder starts immediately in active thinking state without waiting for
  // duplicate start tokens.
  absl::StatusOr<DecodeConfig> CreateDecodeConfig(
      std::optional<RepetitionPenaltyConfig> repetition_penalty_config =
          std::nullopt,
      std::optional<NoRepeatNgramConfig> no_repeat_ngram_config = std::nullopt,
      std::optional<SuppressTokensConfig> suppress_tokens_config = std::nullopt,
      std::optional<ConstraintArg> decoding_constraint = std::nullopt,
      std::optional<ToolChoice> tool_choice = std::nullopt,
      std::optional<int> max_output_tokens = std::nullopt,
      std::optional<ThinkingConfig> thinking_config = std::nullopt,
      std::optional<absl::string_view> open_channel_name = std::nullopt);

  // Adds a task controller to the task_controllers_ map if task_group_id is
  // provided.
  // Args:
  // - `task_group_id`: The id of the task group to add the controller to.
  // - `task_controller`: The task controller to add.
  void AddTaskController(
      const std::optional<std::string>& task_group_id,
      std::unique_ptr<Engine::Session::TaskController> task_controller);

  // Returns the prefill text for the given messages.
  //
  // The prefill text is obtained by taking the difference between the rendered
  // string when the template context contains only the old message and the
  // rendered string when the template context contains both the new and old
  // messages.
  //
  // Args:
  // - `old_messages`: The old messages that have already been prefilled.
  // - `new_messages`: The new messages to be prefilled.
  // - `optional_args`: The optional arguments for template rendering.
  // - `include_preface`: Include the preface in the returned text when
  //   `old_messages` is empty.
  // - `add_generation_prompt_to_old`: Whether to set `add_generation_prompt`
  //   when rendering `old_messages` into `old_string` (which is subtracted from
  //   `new_string`). Set to true when rewinding to a checkpoint taken after
  //   prefilling the user turn, because the KV cache at that checkpoint already
  //   contains the generation prompt (e.g. `<|turn>model\n`) and subtracting it
  //   from `new_string` avoids duplicating the assistant turn header. If
  //   `new_string` does not start with `old_string` because the generation
  //   prompt appended a closed channel block omitted on completed assistant
  //   turns (e.g. Gemma 4's `<|channel>thought\n<channel|>` or Qwen's
  //   `<think>\n\n</think>\n\n`), stripping those trailing closed channel
  //   block(s) recovers the remaining assistant refill text.
  absl::StatusOr<std::string> GetPrefillTextForMessages(
      absl::Span<const Message> old_messages,
      absl::Span<const Message> new_messages,
      const OptionalArgs& optional_args = OptionalArgs(),
      bool include_preface = true, bool add_generation_prompt_to_old = false);

  // Returns the input data vector for the given messages.
  //
  // Gets the prefill text for `new_messages` and converts it to an input data
  // vector for `Session::RunPrefill`.
  //
  // Args:
  // - `old_messages`: The old messages that have already been prefilled.
  // - `new_messages`: The new messages to be prefilled.
  // - `optional_args`: The optional arguments for template rendering.
  // - `include_preface`: Include the preface in the returned input data vector
  //   when `old_messages` is empty.
  // - `add_generation_prompt_to_old`: Whether to set `add_generation_prompt`
  //   when rendering `old_messages` into the prefix subtracted from
  //   `new_string`.
  absl::StatusOr<std::vector<InputData>> GetInputDataVectorForMessages(
      absl::Span<const Message> old_messages,
      absl::Span<const Message> new_messages,
      const OptionalArgs& optional_args = OptionalArgs(),
      bool include_preface = true, bool add_generation_prompt_to_old = false);

  // Rewinds the session to the checkpoint after the most recent channel content
  // and return the input data vector for all messages from that point onward.
  absl::StatusOr<std::vector<InputData>> RewindAndGetInputDataVector(
      const OptionalArgs& optional_args = OptionalArgs())
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(history_mutex_);

  // Applies the prompt template to the given input. This function will strip
  // heavy blobs from the input before applying the template.
  absl::StatusOr<std::string> ApplyTemplate(PromptTemplateInput& input);

  // Returns FAILED_PRECONDITION if `CancelProcess()` interrupted a turn, since
  // such a Conversation can only be deleted.
  absl::Status CheckNotCancelled() const;

  // Cancels the in-flight work of the session, even if nothing is running,
  // and marks the Conversation as cancelled. Used when waiting for the session
  // fails (e.g. on stall timeout).
  void CancelInFlightWork();

  // Cancels the task of `task_controller`, which was just scheduled, if
  // `CancelProcess()` was called meanwhile; that cancel may have found no
  // session task to cancel yet.
  void CancelIfConversationCancelled(
      Engine::Session::TaskController* task_controller);

  // Returns the status to end an in-flight message with when a session call
  // made for it fails: CANCELLED if the session call failed because
  // `CancelProcess()` was called during the message, otherwise `status`.
  absl::Status InFlightStatus(absl::Status status) const;

  // Keep a reference to the creator engine to enable access to the shared
  // resources that might be required for features like cloning.
  Engine& engine_;
  std::unique_ptr<ModelDataProcessor> model_data_processor_;
  Preface preface_;
  PromptTemplate prompt_template_;
  // The constraint is currently created from the tools defined in the preface,
  // if any.
  std::unique_ptr<Constraint> constraint_;
  // The constraint for the current message's tool choice, if any. It is kept
  // apart from `constraint_`, so the next message without a tool choice uses
  // the default constraint again.
  std::unique_ptr<Constraint> tool_choice_constraint_;
  const ConversationConfig config_;
  std::unique_ptr<ConstraintProvider> constraint_provider_ = nullptr;
  mutable absl::Mutex history_mutex_;
  std::vector<Message> history_ ABSL_GUARDED_BY(history_mutex_);

  // Whether the current conversation is in message appending state.
  bool is_appending_message_ ABSL_GUARDED_BY(history_mutex_) = false;

  // Mutex for task_controllers_.
  mutable absl::Mutex task_controllers_mutex_;
  // Map of task group id to task controllers.
  absl::flat_hash_map<
      std::string,
      std::vector<std::unique_ptr<Engine::Session::TaskController>>>
      task_controllers_ ABSL_GUARDED_BY(task_controllers_mutex_);

  // The index of the message you have to rewind to in order to remove channel
  // content from the KV cache. nullopt means no rewind is needed.
  std::optional<int> checkpoint_message_index_ ABSL_GUARDED_BY(history_mutex_) =
      std::nullopt;

  // Whether the saved channel content checkpoint was taken after prefilling the
  // user turn (including the generation prompt).
  bool checkpoint_after_user_prefill_ ABSL_GUARDED_BY(history_mutex_) = false;

  // Set when WaitUntilDone() times out so ~Conversation() cancels without
  // waiting a second Engine::kDefaultTimeout.
  std::atomic<bool> wait_timed_out_{false};

  // Set when `CancelProcess()` interrupts a turn (or waiting for the session
  // fails). Once set, the Conversation only accepts calls that read its state,
  // wait for it, or delete it.
  std::atomic<bool> cancelled_{false};

  // The number of turns in progress: from `SendMessageAsync` until the turn
  // ends, including the KV-cache refill after channel filtering. Shared with
  // the callbacks of the turns.
  std::shared_ptr<std::atomic<int>> active_turns_ =
      std::make_shared<std::atomic<int>>(0);

  // Declare the session last so it is destroyed before any members referenced
  // by session tasks or callbacks.
  std::unique_ptr<Engine::Session> session_;
};
}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_CONVERSATION_H_
