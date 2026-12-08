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

#include "runtime/conversation/conversation.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/constrained_decoding/constraint_provider.h"
#include "runtime/components/constrained_decoding/constraint_provider_config.h"
#include "runtime/components/constrained_decoding/constraint_provider_factory.h"
#include "runtime/components/constrained_decoding/no_repeat_ngram_config.h"
#include "runtime/components/constrained_decoding/repetition_penalty_config.h"
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/components/constrained_decoding/tool_choice.h"
#include "runtime/components/prompt_template.h"
#include "runtime/conversation/channel_util.h"
#include "runtime/conversation/end_of_turn.h"
#include "runtime/conversation/internal_callback_util.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/config_registry.h"
#include "runtime/conversation/model_data_processor/gemma3_data_processor_config.h"
#include "runtime/conversation/model_data_processor/gemma4_data_processor_config.h"
#include "runtime/conversation/model_data_processor/model_data_processor.h"
#include "runtime/conversation/model_data_processor/model_data_processor_factory.h"
#include "runtime/conversation/model_data_processor/multimodal_processor_helper.h"
#include "runtime/conversation/prompt_utils.h"
#include "runtime/conversation/thinking_config.h"
#include "runtime/core/session_utils.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "runtime/util/model_type_utils.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {

namespace {

constexpr absl::string_view kChannelsKey = "channels";
constexpr absl::string_view kChannelContentCheckpoint =
    "channel_content_checkpoint";

bool IsEmptyInputError(const absl::Status& status) {
  return absl::IsInvalidArgument(status) &&
         absl::StrContains(status.message(), "Input is empty");
}

// Ignores the invalid argument error when Session Prefill is called with empty
// input.
absl::Status IgnoreEmptyInputError(const absl::Status& status) {
  return IsEmptyInputError(status) ? absl::OkStatus() : status;
}

// Returns whether a prefill did not run because its input does not fit in the
// context window. This is the case when the context window has no space left
// for the input, or when it was already full: the prefill then inherits the
// `kMaxNumTokensReached` end state of the decode that filled it.
bool IsContextWindowFull(const absl::StatusOr<Responses>& responses) {
  if (!responses.ok()) {
    return IsContextLimitReachedError(responses.status());
  }
  return responses->GetTaskState() == TaskState::kMaxNumTokensReached;
}

// Returns the error to report for a prefill for which `IsContextWindowFull()`
// is true.
absl::Status ContextWindowFullError(
    const absl::StatusOr<Responses>& responses) {
  if (!responses.ok()) {
    return responses.status();
  }
  return ContextLimitReachedError(
      "Max number of tokens reached, the context window is full.");
}

// Returns whether `message` carries no user content, e.g. the empty message
// with `has_pending_message = false` that closes an appended turn.
bool HasEmptyContent(const Message& message) {
  const auto content = message.find("content");
  if (content == message.end() || content->is_null()) {
    return true;
  }
  if (content->is_string()) {
    return content->get_ref<const std::string&>().empty();
  }
  if (!content->is_array()) {
    return false;
  }
  for (const auto& item : *content) {
    if (!item.is_object() || item.value("type", "") != "text") {
      return false;
    }
    const auto text = item.find("text");
    if (text != item.end() && text->is_string() &&
        !text->get_ref<const std::string&>().empty()) {
      return false;
    }
  }
  return true;
}

// Replaces raw text inputs with their token ids. A benchmark with
// `num_prefill_tokens > 0` resizes the last raw text input of every prefill to
// that many tokens, while token id inputs are prefilled as is.
absl::Status ConvertRawTextInputsToTokenIds(Tokenizer& tokenizer,
                                            std::vector<InputData>& inputs) {
  for (auto& input : inputs) {
    const auto* input_text = std::get_if<InputText>(&input);
    if (input_text == nullptr || input_text->IsTensorBuffer()) {
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(absl::string_view raw_text,
                          input_text->GetRawTextString());
    if (raw_text.empty()) {
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(std::vector<int> token_ids,
                          tokenizer.TextToTokenIds(raw_text));
    ABSL_ASSIGN_OR_RETURN(auto token_ids_buffer,
                          Tokenizer::TokenIdsToTensorBuffer(token_ids));
    input = InputText(std::move(token_ids_buffer));
  }
  return absl::OkStatus();
}

bool IsEmptyPreface(const Preface& preface) {
  auto json_preface = std::get<JsonPreface>(preface);
  return (json_preface.messages.is_null() || json_preface.messages.empty()) &&
         (json_preface.tools.is_null() || json_preface.tools.empty()) &&
         (json_preface.extra_context.is_null() ||
          json_preface.extra_context.empty());
}

std::optional<ThinkingConfig> ResolveThinkingConfig(
    const ConversationConfig& config, const OptionalArgs& optional_args) {
  if (optional_args.thinking_config.has_value()) {
    return optional_args.thinking_config;
  }
  if (config.thinking_config().has_value()) {
    return config.thinking_config();
  }
  return std::nullopt;
}

absl::string_view TaskStateToString(TaskState task_state) {
  switch (task_state) {
    case TaskState::kUnknown:
      return "Unknown";
    case TaskState::kCreated:
      return "Created";
    case TaskState::kQueued:
      return "Queued";
    case TaskState::kProcessing:
      return "Processing";
    case TaskState::kDone:
      return "Done";
    case TaskState::kMaxNumTokensReached:
      return "MaxNumTokensReached";
    case TaskState::kFailed:
      return "Failed";
    case TaskState::kDependentTaskFailed:
      return "DependentTaskFailed";
    case TaskState::kCancelled:
      return "Cancelled";
    case TaskState::kDependentTaskCancelled:
      return "DependentTaskCancelled";
    case TaskState::kLastCallbackQueued:
      return "LastCallbackQueued";
  }
  return "Unknown";
}

// Validates the visual token budget in `optional_args`, if any, against the
// max vision tokens per image of `engine`, if set.
absl::Status ValidateVisualTokenBudgetForEngine(
    const OptionalArgs& optional_args, const Engine& engine) {
  if (optional_args.args.has_value() &&
      engine.GetEngineSettings().GetMaxVisionTokensPerImage().has_value()) {
    return ValidateVisualTokenBudget(
        *optional_args.args,
        *engine.GetEngineSettings().GetMaxVisionTokensPerImage());
  }
  return absl::OkStatus();
}

// Lightweight C++ fallback for rendering turn-based prompts when the Minijinja
// template engine is disabled (e.g., in `:conversation_lite`).
std::string ApplyFallbackPromptTemplate(
    const PromptTemplateInput& input, const ConversationConfig& config,
    const std::optional<MultimodalDelimiterSanitizer>& multimodal_sanitizer) {
  const proto::PromptTemplates& prompt_templates =
      config.GetSessionConfig().GetPromptTemplates();
  const proto::LlmModelType& model_type =
      config.GetSessionConfig().GetLlmModelType();
  const DataProcessorConfig& processor_config = config.GetProcessorConfig();

  const bool is_gemma4 =
      model_type.model_type_case() == proto::LlmModelType::kGemma4 ||
      std::holds_alternative<Gemma4DataProcessorConfig>(processor_config);
  const bool is_gemma3 =
      model_type.model_type_case() == proto::LlmModelType::kGemma3 ||
      model_type.model_type_case() == proto::LlmModelType::kGemma3N ||
      std::holds_alternative<Gemma3DataProcessorConfig>(processor_config);

  std::string user_prefix = prompt_templates.user().prefix();
  std::string user_suffix = prompt_templates.user().suffix();
  std::string model_prefix = prompt_templates.model().prefix();
  std::string model_suffix = prompt_templates.model().suffix();
  std::string system_prefix = prompt_templates.system().prefix();
  std::string system_suffix = prompt_templates.system().suffix();

  if (is_gemma4) {
    if (!prompt_templates.has_user()) {
      user_prefix = "<|turn>user\n";
      user_suffix = "<turn|>\n";
    }
    if (!prompt_templates.has_model()) {
      model_prefix = "<|turn>model\n";
      model_suffix = "<turn|>\n";
    }
    if (!prompt_templates.has_system()) {
      system_prefix = "<|turn>system\n";
      system_suffix = "<turn|>\n";
    }
  } else if (is_gemma3) {
    if (!prompt_templates.has_user()) {
      user_prefix = "<start_of_turn>user\n";
      user_suffix = "<end_of_turn>\n";
    }
    if (!prompt_templates.has_model()) {
      model_prefix = "<start_of_turn>model\n";
      model_suffix = "<end_of_turn>\n";
    }
    if (!prompt_templates.has_system()) {
      system_prefix = "<start_of_turn>system\n";
      system_suffix = "<end_of_turn>\n";
    }
  }

  std::string output;
  if (input.bos_token.is_string()) {
    absl::StrAppend(&output, input.bos_token.get<std::string>());
  }
  if (input.messages.is_array()) {
    for (const auto& message : input.messages) {
      if (!message.is_object()) {
        continue;
      }
      const std::string role = message.value("role", "");
      if (role == "user") {
        absl::StrAppend(&output, user_prefix);
      } else if (role == "assistant" || role == "model") {
        absl::StrAppend(&output, model_prefix);
      } else if (role == "system") {
        absl::StrAppend(&output, system_prefix);
      }

      if (message.contains("content")) {
        const auto& content = message["content"];
        if (content.is_string()) {
          absl::StrAppend(&output, content.get<std::string>());
        } else if (content.is_array()) {
          for (const auto& item : content) {
            if (item.is_string()) {
              absl::StrAppend(&output, item.get<std::string>());
            } else if (item.is_object()) {
              const std::string type = item.value("type", "");
              if (type == "text" && item.contains("text") &&
                  item["text"].is_string()) {
                absl::StrAppend(&output, item["text"].get<std::string>());
              } else if (type == "image") {
                absl::StrAppend(
                    &output,
                    multimodal_sanitizer.has_value()
                        ? multimodal_sanitizer->fallback_image_placeholder()
                        : "<start_of_image>");
              } else if (type == "audio") {
                absl::StrAppend(
                    &output,
                    multimodal_sanitizer.has_value()
                        ? multimodal_sanitizer->fallback_audio_placeholder()
                        : "<start_of_audio>");
              }
            }
          }
        }
      }

      if (role == "user") {
        absl::StrAppend(&output, user_suffix);
      } else if (role == "assistant" || role == "model") {
        absl::StrAppend(&output, model_suffix);
      } else if (role == "system") {
        absl::StrAppend(&output, system_suffix);
      }
    }
  }
  if (input.add_generation_prompt) {
    absl::StrAppend(&output, model_prefix);
  }
  return output;
}

// Returns whether `Conversation` should use step-only checkpoint rewinding
// (`Session::SaveCheckpoint` / `Session::RewindToCheckpoint`) by default when
// filtering channel content from the KV cache.
//
// Returning `false` routes checkpointing through `Session::SaveContext` and
// `Session::RestoreContext`, which delegates to the executor's context saving:
// - If the model has non-rewindable local sliding-window ring buffers or
//   recurrent states, those buffers are snapshotted and restored alongside the
//   token step counter.
// - If the model only has position-indexed global KV cache buffers, no buffers
//   are copied and `SaveContext` / `RestoreContext` simply saves and rewinds
//   the token step counter.
bool ShouldEnableRewindingByDefault(const EngineSettings& engine_settings) {
  const auto& main_settings = engine_settings.GetMainExecutorSettings();
  switch (main_settings.GetBackend()) {
    case Backend::CPU:
    case Backend::GPU:
    // The NPU executor can only roll back more than one step after its ring
    // buffer KV cache wrapped around by restoring a context saved with
    // `SaveContext` (see `LlmLiteRtNpuCompiledModelExecutor::SaveContext`).
    case Backend::NPU:
      return false;
    case Backend::GPU_ARTISAN: {
      auto gpu_artisan_config =
          main_settings.GetBackendConfig<GpuArtisanConfig>();
      return !(gpu_artisan_config.ok() &&
               gpu_artisan_config->use_autosized_ringbuffers);
    }
    default:
      return true;
  }
}

// Builds the JSON array of messages passed to
// `ModelDataProcessor::ToInputDataVector`. If `include_preface` is true and
// `preface` is a `JsonPreface`, its messages are prepended to `messages` so
// that media referenced by the rendered preface is also extracted.
nlohmann::ordered_json BuildMessagesForConversion(
    const Preface& preface, absl::Span<const Message> messages,
    bool include_preface) {
  nlohmann::ordered_json messages_for_conversion =
      nlohmann::ordered_json::array();
  if (include_preface && std::holds_alternative<JsonPreface>(preface)) {
    const auto& json_preface = std::get<JsonPreface>(preface);
    if (json_preface.messages.is_array()) {
      for (const auto& preface_message : json_preface.messages) {
        messages_for_conversion.push_back(preface_message);
      }
    } else if (!json_preface.messages.is_null()) {
      messages_for_conversion.push_back(json_preface.messages);
    }
  }
  for (const auto& message : messages) {
    messages_for_conversion.push_back(message);
  }
  return messages_for_conversion;
}

}  // namespace

absl::StatusOr<ConversationConfig> ConversationConfig::CreateDefault(
    const Engine& engine) {
  return ConversationConfig::Builder().Build(engine);
}

absl::StatusOr<ConversationConfig> ConversationConfig::CreateInternal(
    const Engine& engine, const SessionConfig& session_config,
    std::optional<Preface> preface,
    std::optional<PromptTemplate> overwrite_prompt_template,
    std::optional<DataProcessorConfig> overwrite_processor_config,
    bool enable_constrained_decoding, bool prefill_preface_on_init,
    std::optional<ConstraintProviderConfig> constraint_provider_config,
    std::optional<std::vector<Channel>> overwrite_channels,
    bool filter_channel_content_from_kv_cache,
    bool return_error_on_parse_failure, bool return_error_on_max_tokens_reached,
    std::optional<ThinkingConfig> thinking_config, bool stream_tool_calls,
    const std::string& stream_tool_calls_channel_name,
    std::optional<bool> enable_rewinding, bool sanitize_multimodal_delimiters) {
  if (preface.has_value() && !std::holds_alternative<JsonPreface>(*preface)) {
    return absl::InvalidArgumentError("Only JsonPreface is supported for now.");
  }

  SessionConfig session_config_copy = session_config;
  session_config_copy.SetApplyPromptTemplateInSession(false);
  ABSL_RETURN_IF_ERROR(
      session_config_copy.MaybeUpdateAndValidate(engine.GetEngineSettings()));

  auto metadata = engine.GetEngineSettings().GetLlmMetadata();
  PromptTemplate prompt_template("");
  if (overwrite_prompt_template.has_value()) {
    prompt_template = *overwrite_prompt_template;
  } else if (metadata.has_value()) {
    if (metadata->has_jinja_prompt_template()) {
      prompt_template = PromptTemplate(metadata->jinja_prompt_template());
    } else if (metadata->has_prompt_templates()) {
      ABSL_ASSIGN_OR_RETURN(
          std::string jinja_source,
          GetDefaultJinjaPromptTemplate(metadata->prompt_templates(),
                                        metadata->llm_model_type()));
      prompt_template = PromptTemplate(jinja_source);
    } else {
      return absl::InvalidArgumentError(
          "Failed to select jinja prompt template from llm metadata.");
    }
  } else {
    return absl::InvalidArgumentError(
        "Failed to select jinja prompt template. No llm metadata provided.");
  }

  std::vector<Channel> channels;
  if (overwrite_channels.has_value()) {
    channels = *std::move(overwrite_channels);
  } else if (metadata.has_value()) {
    for (const auto& channel : metadata->channels()) {
      channels.push_back(litert::lm::Channel{
          .channel_name = channel.channel_name(),
          .start = channel.start(),
          .end = channel.end(),
          .is_reasoning_channel = channel.is_reasoning_channel()});
    }
  }

  for (const auto& channel : channels) {
    if (channel.channel_name.empty()) {
      return absl::InvalidArgumentError(
          "Custom channel must have a non-empty channel_name.");
    }
  }

  // A benchmark with `num_prefill_tokens > 0` resizes every prefill to that
  // many tokens. Prefilling a reply again without its channel content would
  // then prefill that many tokens of a truncated or padded history, and record
  // it as the last prefill turn of the benchmark instead of the prompt.
  const EngineSettings& engine_settings = engine.GetEngineSettings();
  if (engine_settings.IsBenchmarkEnabled() &&
      engine_settings.GetBenchmarkParams()->num_prefill_tokens() > 0) {
    filter_channel_content_from_kv_cache = false;
  }

  DataProcessorConfig processor_config;
  if (overwrite_processor_config.has_value()) {
    // Use the overwrite processor config if provided.
    processor_config = *overwrite_processor_config;
  } else {
    // Build the processor config from the model metadata.
    std::optional<proto::ToolCallConfig> tool_call_config = std::nullopt;
    if (metadata.has_value() && metadata->has_tool_call_config()) {
      tool_call_config = metadata->tool_call_config();
    }
    ABSL_ASSIGN_OR_RETURN(
        processor_config,
        CreateDataProcessorConfigFromLlmModelType(
            session_config_copy.GetLlmModelType(), tool_call_config, channels));
  }

  const bool resolved_enable_rewinding = enable_rewinding.value_or(
      ShouldEnableRewindingByDefault(engine_settings));

  return ConversationConfig(
      session_config_copy, preface.value_or(JsonPreface()), prompt_template,
      processor_config, enable_constrained_decoding, prefill_preface_on_init,
      std::move(constraint_provider_config), std::move(channels),
      filter_channel_content_from_kv_cache, return_error_on_parse_failure,
      return_error_on_max_tokens_reached, thinking_config, stream_tool_calls,
      stream_tool_calls_channel_name, resolved_enable_rewinding,
      sanitize_multimodal_delimiters);
}

absl::StatusOr<std::string>
Conversation::GetSingleTurnTextFromSingleTurnTemplate(
    const Message& message, const OptionalArgs& optional_args) {
  absl::MutexLock lock(history_mutex_);  // NOLINT
  std::optional<nlohmann::ordered_json> extra_context =
      optional_args.extra_context;
  if (!extra_context.has_value()) {
    extra_context = nlohmann::ordered_json::object();
  }
  std::optional<ThinkingConfig> thinking_config =
      ResolveThinkingConfig(config_, optional_args);

  if (thinking_config.has_value() &&
      !extra_context->contains("enable_thinking")) {
    (*extra_context)["enable_thinking"] = thinking_config->enable_thinking();
  }
  ABSL_ASSIGN_OR_RETURN(
      auto result,
      RenderSingleTurnTemplate(
          *model_data_processor_, history_,
          config_.prefill_preface_on_init() ? JsonPreface() : preface_, message,
          prompt_template_,
          /*current_is_appending_message=*/is_appending_message_,
          /*append_message=*/optional_args.has_pending_message, extra_context));
  is_appending_message_ = result.is_appending_message;
  return result.text;
}

absl::StatusOr<std::string> Conversation::GetSingleTurnTextFromFullHistory(
    const Message& message, const OptionalArgs& optional_args) {
  PromptTemplateInput old_tmpl_input;
  ABSL_RETURN_IF_ERROR(FillPrefaceForPromptTemplateInput(
      preface_, model_data_processor_.get(), old_tmpl_input));

  std::optional<ThinkingConfig> thinking_config =
      ResolveThinkingConfig(config_, optional_args);

  if (thinking_config.has_value()) {
    old_tmpl_input.extra_context["enable_thinking"] =
        thinking_config->enable_thinking();
  }

  // Merge extra context for the message into the extra context provided in the
  // preface. Existing keys will be overwritten.
  if (optional_args.extra_context.has_value()) {
    for (const auto& [key, value] : optional_args.extra_context->items()) {
      old_tmpl_input.extra_context[key] = value;
    }
  }

  absl::MutexLock lock(history_mutex_);  // NOLINT
  for (const auto& history_msg : history_) {
    ABSL_ASSIGN_OR_RETURN(
        nlohmann::ordered_json message_tmpl_input,
        model_data_processor_->MessageToTemplateInput(history_msg));
    old_tmpl_input.messages.push_back(message_tmpl_input);
  }
  ABSL_ASSIGN_OR_RETURN(nlohmann::ordered_json message_tmpl_input,
                        model_data_processor_->MessageToTemplateInput(message));
  if (history_.empty() && !config_.prefill_preface_on_init()) {
    PromptTemplateInput new_tmpl_input = std::move(old_tmpl_input);
    new_tmpl_input.messages.push_back(std::move(message_tmpl_input));
    new_tmpl_input.add_generation_prompt = true;
    return ApplyTemplate(new_tmpl_input);
  }

  std::string old_string;
  if (!IsEmptyPreface(preface_) || !history_.empty()) {
    old_tmpl_input.add_generation_prompt = false;
    ABSL_ASSIGN_OR_RETURN(old_string, ApplyTemplate(old_tmpl_input));
  }

  PromptTemplateInput new_tmpl_input = std::move(old_tmpl_input);
  new_tmpl_input.messages.push_back(std::move(message_tmpl_input));
  new_tmpl_input.add_generation_prompt = true;
  ABSL_ASSIGN_OR_RETURN(const std::string& new_string,
                        ApplyTemplate(new_tmpl_input));
  if (new_string.substr(0, old_string.size()) != old_string) {
    return absl::InternalError(absl::StrCat(
        "The new rendered template string does not start with the previous "
        "rendered template string. \nold_string: ",
        old_string, "\nnew_string: ", new_string));
  }
  return {new_string.substr(old_string.size(),
                            new_string.size() - old_string.size())};
}

absl::StatusOr<std::string> Conversation::GetSingleTurnText(
    const Message& message, const OptionalArgs& optional_args) {
  if (!message.is_object()) {
    return absl::InvalidArgumentError("Message must be a JSON object.");
  }
  if (!prompt_template_.GetCapabilities().supports_single_turn &&
      optional_args.has_pending_message) {
    return absl::InvalidArgumentError(
        "The prompt template does not support single turn template, but "
        "has_pending_message is true. `has_pending_message` is only valid for "
        "model templates and ModelDataProcessor that supports single turn "
        "prompt rendering.");
  }
  if (prompt_template_.GetCapabilities().supports_single_turn) {
    return GetSingleTurnTextFromSingleTurnTemplate(message, optional_args);
  }
  return GetSingleTurnTextFromFullHistory(message, optional_args);
}

absl::StatusOr<DecodeConfig> Conversation::CreateDecodeConfig(
    std::optional<RepetitionPenaltyConfig> repetition_penalty_config,
    std::optional<NoRepeatNgramConfig> no_repeat_ngram_config,
    std::optional<SuppressTokensConfig> suppress_tokens_config,
    std::optional<ConstraintArg> decoding_constraint,
    std::optional<ToolChoice> tool_choice, std::optional<int> max_output_tokens,
    std::optional<ThinkingConfig> thinking_config,
    std::optional<absl::string_view> open_channel_name) {
  auto decode_config = DecodeConfig::CreateDefault();

  if (repetition_penalty_config.has_value()) {
    decode_config.SetRepetitionPenaltyConfig(
        *std::move(repetition_penalty_config));
  }

  if (no_repeat_ngram_config.has_value()) {
    decode_config.SetNoRepeatNgramConfig(*std::move(no_repeat_ngram_config));
  }

  if (suppress_tokens_config.has_value()) {
    decode_config.SetSuppressTokensConfig(*std::move(suppress_tokens_config));
  }

  if (max_output_tokens.has_value()) {
    decode_config.SetMaxOutputTokens(max_output_tokens.value());
  }
  if (thinking_config.has_value() && thinking_config->enable_thinking()) {
    decode_config.SetThinkingTokenBudget(
        thinking_config->thinking_token_budget());
    const Channel* thinking_channel = nullptr;
    // We assume the thinking channel is the first channel configured for the
    // conversation.
    // TODO(b/521921341): Support dynamically identifying or specifying the
    // thinking channel when multiple channels are present.
    if (!config_.GetChannels().empty()) {
      thinking_channel = &config_.GetChannels().front();
    }
    if (thinking_channel != nullptr) {
      if (open_channel_name.has_value() &&
          *open_channel_name == thinking_channel->channel_name) {
        decode_config.SetThinkingStartTokenIds({});
      } else {
        ABSL_ASSIGN_OR_RETURN(auto start_token_ids,
                              const_cast<Tokenizer&>(engine_.GetTokenizer())
                                  .TextToTokenIds(thinking_channel->start));
        decode_config.SetThinkingStartTokenIds(std::move(start_token_ids));
      }
      ABSL_ASSIGN_OR_RETURN(auto end_token_ids,
                            const_cast<Tokenizer&>(engine_.GetTokenizer())
                                .TextToTokenIds(thinking_channel->end));
      decode_config.SetThinkingEndTokenIds(std::move(end_token_ids));
    }
  } else {
    // If the prompt already opened a channel, e.g. Gemma 4's thought channel
    // after a tool response when only the extra context enables thinking, hold
    // the constraint back until the model closes it, as for thinking. The tool
    // call constraints only accept channels that the model opens itself.
    const Channel* open_channel = nullptr;
    if (open_channel_name.has_value() &&
        (decoding_constraint.has_value() ||
         config_.constrained_decoding_enabled())) {
      for (const Channel& channel : config_.GetChannels()) {
        if (channel.channel_name == *open_channel_name) {
          open_channel = &channel;
          break;
        }
      }
    }
    if (open_channel != nullptr) {
      decode_config.SetThinkingTokenBudget(-1);  // Unlimited.
      decode_config.SetThinkingStartTokenIds({});
      ABSL_ASSIGN_OR_RETURN(auto end_token_ids,
                            const_cast<Tokenizer&>(engine_.GetTokenizer())
                                .TextToTokenIds(open_channel->end));
      decode_config.SetThinkingEndTokenIds(std::move(end_token_ids));
    } else {
      decode_config.SetThinkingTokenBudget(0);
    }
  }
  if (decoding_constraint.has_value() && constraint_provider_ != nullptr) {
    ABSL_ASSIGN_OR_RETURN(constraint_,
                          constraint_provider_->CreateConstraint(
                              std::move(decoding_constraint).value()));
  } else if (config_.constrained_decoding_enabled() &&
             std::holds_alternative<JsonPreface>(preface_)) {
    // Create a constraint from the tools defined in the preface, if any.
    const nlohmann::ordered_json& tools = std::get<JsonPreface>(preface_).tools;
    if (!tools.is_null() && tool_choice.has_value()) {
      // The tool choice only applies to this message, so its constraint doesn't
      // replace the default one.
      auto constraint = model_data_processor_->CreateConstraint(
          tools, std::move(tool_choice));
      if (constraint.ok()) {
        tool_choice_constraint_ = std::move(constraint.value());
        decode_config.SetConstraint(tool_choice_constraint_.get());
        return decode_config;
      }
      if (!absl::IsUnimplemented(constraint.status())) {
        return constraint.status();
      }
    } else if (!tools.is_null() && constraint_ == nullptr) {
      auto constraint = model_data_processor_->CreateConstraint(tools);
      if (constraint.ok()) {
        constraint_ = std::move(constraint.value());
      } else if (!absl::IsUnimplemented(constraint.status())) {
        return constraint.status();
      }
    }
  }
  decode_config.SetConstraint(constraint_.get());
  return decode_config;
}

absl::StatusOr<std::unique_ptr<Conversation>> Conversation::Create(
    Engine& engine, const ConversationConfig& config) {
  absl::Time start_time = absl::Now();
  if (!std::holds_alternative<JsonPreface>(config.GetPreface())) {
    return absl::InvalidArgumentError("Only JsonPreface is supported for now.");
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Engine::Session> session,
                        engine.CreateSession(config.GetSessionConfig()));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<ModelDataProcessor> model_data_processor,
      CreateModelDataProcessor(config.GetProcessorConfig(), config.GetPreface(),
                               &engine.GetTokenizer(),
                               session->GetSessionConfig().GetStopTokenIds(),
                               config.constrained_decoding_enabled()));
  PromptTemplate prompt_template = config.GetPromptTemplate();
  std::optional<MultimodalDelimiterSanitizer> multimodal_sanitizer;
  if (config.sanitize_multimodal_delimiters()) {
    const MultimodalTokenRegexes token_regexes =
        model_data_processor->GetMultimodalTokenRegexes();
    if (!token_regexes.IsEmpty()) {
      ABSL_ASSIGN_OR_RETURN(
          multimodal_sanitizer,
          MultimodalDelimiterSanitizer::Create(
              prompt_template.GetTemplateSource(), token_regexes));
      if (multimodal_sanitizer->rewritten_template() !=
          prompt_template.GetTemplateSource()) {
        prompt_template =
            PromptTemplate(multimodal_sanitizer->rewritten_template());
      }
      model_data_processor->SetMultimodalDelimiterNonces(
          multimodal_sanitizer->nonces());
    }
  }
  std::unique_ptr<ConstraintProvider> constraint_provider;
  if (config.constraint_provider_config().has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        constraint_provider,
        CreateConstraintProvider(
            config.constraint_provider_config().value(), engine.GetTokenizer(),
            session->GetSessionConfig().GetStopTokenIds()));
  }
  auto conversation = absl::WrapUnique(new Conversation(
      engine, std::move(session), std::move(model_data_processor),
      config.GetPreface(), std::move(prompt_template), config,
      std::move(constraint_provider), std::move(multimodal_sanitizer)));
  if (config.prefill_preface_on_init() &&
      !IsEmptyPreface(config.GetPreface())) {
    std::string single_turn_text;
    if (conversation->prompt_template_.GetCapabilities().supports_single_turn) {
      std::vector<Message> tmp_history;
      std::optional<nlohmann::ordered_json> extra_context = std::nullopt;
      if (config.thinking_config().has_value()) {
        extra_context = nlohmann::ordered_json::object(
            {{"enable_thinking", config.thinking_config()->enable_thinking()}});
      }
      ABSL_ASSIGN_OR_RETURN(
          const auto render_result,
          RenderSingleTurnTemplate(*conversation->model_data_processor_,
                                   tmp_history, config.GetPreface(), Message(),
                                   conversation->prompt_template_,
                                   /*current_is_appending_message=*/false,
                                   /*append_message=*/false, extra_context));
      single_turn_text = render_result.text;
    } else {
      // Fallback to the old way of prefilling the preface.
      PromptTemplateInput tmpl_input;
      ABSL_RETURN_IF_ERROR(FillPrefaceForPromptTemplateInput(
          config.GetPreface(), conversation->model_data_processor_.get(),
          tmpl_input));
      if (config.thinking_config().has_value()) {
        tmpl_input.extra_context["enable_thinking"] =
            config.thinking_config()->enable_thinking();
      }
      tmpl_input.add_generation_prompt = false;
      ABSL_ASSIGN_OR_RETURN(single_turn_text,
                            conversation->ApplyTemplate(tmpl_input));
    }
    ABSL_ASSIGN_OR_RETURN(
        const auto session_inputs,
        conversation->model_data_processor_->ToInputDataVector(
            single_turn_text,
            std::get<JsonPreface>(config.GetPreface()).messages,
            std::monostate()));
    if (!session_inputs.empty()) {
      ABSL_RETURN_IF_ERROR(conversation->session_->RunPrefill(session_inputs));
    }
  }

  if (engine.GetEngineSettings().IsBenchmarkEnabled()) {
    ABSL_ASSIGN_OR_RETURN(BenchmarkInfo * benchmark_info,
                          conversation->GetMutableBenchmarkInfo());
    ABSL_RETURN_IF_ERROR(benchmark_info->InitPhaseRecord(
        BenchmarkInfo::InitPhase::kConversation, absl::Now() - start_time));
  }

  return conversation;
}

void Conversation::AddTaskController(
    const std::optional<std::string>& task_group_id,
    std::unique_ptr<Engine::Session::TaskController> task_controller) {
  if (task_group_id.has_value() && task_controller != nullptr) {
    absl::MutexLock lock(task_controllers_mutex_);
    task_controllers_[*task_group_id].emplace_back(std::move(task_controller));
  }
}

absl::StatusOr<Message> Conversation::SendMessage(const Message& message,
                                                  OptionalArgs optional_args) {
  absl::Notification done;
  absl::Status error_status;
  Message end_of_turn;
  const bool appending = optional_args.has_pending_message;

  absl::Status status = SendMessageAsync(
      message,
      [&](absl::StatusOr<Message> message) {
        if (!message.ok()) {
          // If the message is an error, set the error status and notify done.
          error_status = message.status();
          if (!done.HasBeenNotified()) {
            done.Notify();
          }
          return;
        }

        if (IsEndOfTurnMessage(*message)) {
          if (!done.HasBeenNotified()) {
            end_of_turn = *std::move(message);
            done.Notify();
          }
        }
      },
      std::move(optional_args));

  if (!status.ok()) {
    return status;
  }

  // Trigger tasks to run in the execution manager. Necessary for the serial
  // executor, which lazily runs tasks only when they're waited on.
  // This should not slow down the threaded execution manager since it will
  // need to wait for all the session's tasks to complete anyway.
  ABSL_RETURN_IF_ERROR(session_->WaitUntilDone());
  done.WaitForNotification();

  if (!error_status.ok()) {
    return error_status;
  }

  if (appending) {
    return end_of_turn;
  }

  Message response;
  {
    absl::MutexLock lock(history_mutex_);
    if (history_.empty()) {
      return absl::InternalError("History is empty after SendMessage");
    }
    response = history_.back();
  }
  // The returned message also carries the end-of-turn fields, which the
  // history leaves out so that they never reach the prompt.
  if (response.is_object() && end_of_turn.is_object()) {
    for (absl::string_view key : {kFinishReasonKey, kExecutorStatsKey}) {
      if (auto it = end_of_turn.find(key); it != end_of_turn.end()) {
        response[key] = std::move(*it);
      }
    }
  }
  return response;
}

absl::Status Conversation::SendMessageAsync(
    const Message& message,
    absl::AnyInvocable<void(absl::StatusOr<Message>)> user_callback,
    OptionalArgs optional_args) {
  if (!message.is_object()) {
    return absl::InvalidArgumentError("Message must be a JSON object.");
  }
  ABSL_RETURN_IF_ERROR(
      ValidateVisualTokenBudgetForEngine(optional_args, engine_));

  bool prev_is_appending_message = false;
  {
    absl::MutexLock lock(history_mutex_);  // NOLINT
    prev_is_appending_message = is_appending_message_;
  }
  ABSL_ASSIGN_OR_RETURN(std::string single_turn_text,
                        GetSingleTurnText(message, optional_args));
  auto open_channel_name =
      GetOpenChannelName(single_turn_text, config_.GetChannels());

  bool was_history_empty = false;
  bool is_appending_message = false;
  {
    absl::MutexLock lock(history_mutex_);  // NOLINT
    was_history_empty = history_.empty();
    history_.push_back(message);
    is_appending_message = is_appending_message_;
  }

  // Removes the messages of this turn from the history, e.g. when the turn is
  // cancelled or its input could not be prefilled.
  auto remove_turn_from_history = [this, prev_is_appending_message]() {
    absl::MutexLock lock(history_mutex_);
    if (!history_.empty()) {
      history_.pop_back();
    }
    is_appending_message_ = prev_is_appending_message;
    checkpoint_message_index_ = std::nullopt;
    checkpoint_after_user_prefill_ = false;
  };

  // If the prompt template itself opens a channel at the end of the user
  // prefill (e.g. `<think>\n`), save the checkpoint before prefilling the user
  // message so that the open channel start tag can also be stripped on rewind.
  // Otherwise, the checkpoint is saved after prefilling the user message
  // (PostUserPrefill) right before decoding starts.
  if (config_.filter_channel_content_from_kv_cache() &&
      !config_.GetChannels().empty() && !is_appending_message &&
      open_channel_name.has_value()) {
    // `SaveCheckpoint` and `SaveContext` read session state synchronously on
    // the calling thread rather than scheduling a dependent task, so wait for
    // any background KV-cache refill task from the previous turn to finish
    // first.
    ABSL_RETURN_IF_ERROR(session_->WaitUntilDone());
    if (config_.enable_rewinding()) {
      ABSL_RETURN_IF_ERROR(session_->SaveCheckpoint(kChannelContentCheckpoint));
    } else {
      ABSL_RETURN_IF_ERROR(session_->SaveContext(kChannelContentCheckpoint));
    }
    absl::MutexLock lock(history_mutex_);
    checkpoint_message_index_ = history_.size() - 1;
    checkpoint_after_user_prefill_ = false;
  }

  const nlohmann::ordered_json messages_for_conversion =
      BuildMessagesForConversion(preface_, absl::MakeConstSpan(&message, 1),
                                 /*include_preface=*/was_history_empty &&
                                     !config_.prefill_preface_on_init());

  ABSL_ASSIGN_OR_RETURN(auto session_inputs,
                        model_data_processor_->ToInputDataVector(
                            single_turn_text, messages_for_conversion,
                            optional_args.args.value_or(std::monostate())));

  // An empty message that closes an appended turn only prefills the closing
  // prompt template tokens. Prefill them as token ids so that a benchmark with
  // `num_prefill_tokens > 0` does not pad them to that many tokens and record
  // them as an extra full-size prefill turn.
  const EngineSettings& engine_settings = engine_.GetEngineSettings();
  if (prev_is_appending_message && !optional_args.has_pending_message &&
      engine_settings.IsBenchmarkEnabled() &&
      engine_settings.GetBenchmarkParams()->num_prefill_tokens() > 0 &&
      HasEmptyContent(message)) {
    ABSL_RETURN_IF_ERROR(ConvertRawTextInputsToTokenIds(
        const_cast<Tokenizer&>(engine_.GetTokenizer()), session_inputs));
  }

  if (is_appending_message) {
    if (session_inputs.empty()) {
      user_callback(CreateEndOfTurnMessage(FinishReason::kAppended,
                                           /*executor_stats=*/std::nullopt));
      return absl::OkStatus();
    }
    ABSL_ASSIGN_OR_RETURN(
        auto task_controller,
        session_->RunPrefillAsync(
            session_inputs,
            [callback = std::move(user_callback), remove_turn_from_history](
                absl::StatusOr<Responses> responses) mutable {
              if (IsContextWindowFull(responses)) {
                // The input was not prefilled, so it is not part of the
                // conversation.
                remove_turn_from_history();
                callback(ContextWindowFullError(responses));
                return;
              }
              if (!responses.ok()) {
                auto status = IgnoreEmptyInputError(responses.status());
                if (!status.ok()) {
                  if (absl::IsCancelled(status)) {
                    remove_turn_from_history();
                  }
                  callback(status);
                } else {
                  callback(
                      CreateEndOfTurnMessage(FinishReason::kAppended,
                                             /*executor_stats=*/std::nullopt));
                }
                return;
              }
              if (responses->GetTaskState() == TaskState::kDone) {
                callback(CreateEndOfTurnMessage(
                    FinishReason::kAppended, /*executor_stats=*/std::nullopt));
              } else if (responses->GetTaskState() == TaskState::kCancelled ||
                         responses->GetTaskState() ==
                             TaskState::kDependentTaskCancelled) {
                remove_turn_from_history();
                callback(absl::CancelledError("Task cancelled"));
              } else if (responses->GetTaskState() ==
                         TaskState::kDependentTaskFailed) {
                remove_turn_from_history();
                callback(DependentTaskFailedError(absl::StrCat(
                    "Prefill failed with task state: ",
                    TaskStateToString(responses->GetTaskState()))));
              } else if (IsTaskEndState(responses->GetTaskState())) {
                callback(absl::InternalError(absl::StrCat(
                    "Prefill failed with task state: ",
                    TaskStateToString(responses->GetTaskState()))));
              }
            }));
    AddTaskController(optional_args.task_group_id, std::move(task_controller));
    return absl::OkStatus();
  }

  ABSL_ASSIGN_OR_RETURN(
      auto decode_config,
      CreateDecodeConfig(
          std::move(optional_args.repetition_penalty_config),
          std::move(optional_args.no_repeat_ngram_config),
          std::move(optional_args.suppress_tokens_config),
          std::move(optional_args.decoding_constraint),
          std::move(optional_args.tool_choice), optional_args.max_output_tokens,
          ResolveThinkingConfig(config_, optional_args), open_channel_name));

  auto shared_user_callback =
      std::make_shared<absl::AnyInvocable<void(absl::StatusOr<Message>)>>(
          std::move(user_callback));
  // `SendCompleteMessage` in `internal_callback_util.cc` invokes
  // `complete_message_callback` synchronously before sending the end-of-turn
  // message (see `IsEndOfTurnMessage()`). When channel content must be
  // stripped from the KV cache, `complete_message_callback` rewinds to the
  // checkpoint and schedules the refill `RunPrefillAsync` task asynchronously
  // in the background without blocking the end-of-turn message (unless
  // scheduling the refill fails synchronously, in which case
  // `*suppress_completion = true` prevents sending the end-of-turn message
  // after the error status).
  auto suppress_completion = std::make_shared<bool>(false);

  absl::AnyInvocable<void(absl::StatusOr<Message>)> wrapped_user_callback =
      [shared_user_callback,
       suppress_completion](absl::StatusOr<Message> message) {
        if (message.ok() && IsEndOfTurnMessage(*message) &&
            *suppress_completion) {
          return;
        }
        (*shared_user_callback)(std::move(message));
      };

  auto data_processor_args = optional_args.args.value_or(std::monostate());
  auto task_group_id = optional_args.task_group_id;

  absl::AnyInvocable<void(Message)> complete_message_callback =
      [this, shared_user_callback, suppress_completion,
       optional_args =
           std::move(optional_args)](const Message& complete_message) {
        absl::StatusOr<std::vector<InputData>> refill_session_inputs;
        {
          absl::MutexLock lock(history_mutex_);
          history_.push_back(complete_message);
          if (!config_.filter_channel_content_from_kv_cache() ||
              !complete_message.contains(kChannelsKey)) {
            checkpoint_message_index_ = std::nullopt;
            checkpoint_after_user_prefill_ = false;
            return;
          }

          // Rewind to the checkpoint and schedule refilling the model response
          // without channel content asynchronously in the background.
          refill_session_inputs = RewindAndGetInputDataVector(optional_args);
        }
        if (!refill_session_inputs.ok()) {
          *suppress_completion = true;
          (*shared_user_callback)(refill_session_inputs.status());
          return;
        }
        if (refill_session_inputs->empty()) {
          return;
        }

        auto refill_task_controller = session_->RunPrefillAsync(
            *refill_session_inputs, [](absl::StatusOr<Responses> responses) {
              if (!responses.ok()) {
                ABSL_LOG(ERROR)
                    << "Failed to refill KV cache after channel filtering: "
                    << responses.status();
              }
            });
        if (refill_task_controller.ok()) {
          AddTaskController(optional_args.task_group_id,
                            std::move(*refill_task_controller));
        } else {
          *suppress_completion = true;
          (*shared_user_callback)(refill_task_controller.status());
        }
      };

  auto internal_callback =
      std::make_shared<absl::AnyInvocable<void(absl::StatusOr<Responses>)>>(
          CreateInternalCallback(
              *model_data_processor_, std::move(data_processor_args),
              config_.GetChannels(), std::move(wrapped_user_callback),
              remove_turn_from_history, std::move(complete_message_callback),
              open_channel_name, config_.return_error_on_max_tokens_reached(),
              config_.stream_tool_calls(),
              config_.stream_tool_calls_channel_name()));

  if (session_inputs.empty()) {
    auto decode_task_controller = session_->RunDecodeAsync(
        [callback = internal_callback](absl::StatusOr<Responses> responses) {
          (*callback)(responses);
        },
        decode_config);
    if (decode_task_controller.ok()) {
      AddTaskController(task_group_id, std::move(*decode_task_controller));
    } else {
      (*internal_callback)(decode_task_controller.status());
    }
    return absl::OkStatus();
  }

  ABSL_ASSIGN_OR_RETURN(
      auto prefill_task_controller,
      session_->RunPrefillAsync(
          session_inputs,
          [this, callback = internal_callback, decode_config,
           open_channel_name = std::move(open_channel_name), task_group_id,
           remove_turn_from_history = std::move(remove_turn_from_history)](
              absl::StatusOr<Responses> responses) mutable {
            // First, check if prefill returned an error. Ignore errors
            // caused by empty input, as this is a valid case for triggering
            // decode only.
            auto status = IgnoreEmptyInputError(responses.status());
            if (IsContextWindowFull(responses)) {
              // The input was not prefilled, so it is not part of the
              // conversation.
              remove_turn_from_history();
              (*callback)(ContextWindowFullError(responses));
            } else if (!status.ok()) {
              // Scenario 1: Prefill failed with an unexpected error.
              // If prefill failed, invoke the callback with the error
              // status and do not proceed to decode.
              (*callback)(responses.status());
            } else if (responses.ok() &&
                       IsTaskEndState(responses->GetTaskState()) &&
                       responses->GetTaskState() != TaskState::kDone) {
              if (responses->GetTaskState() ==
                  TaskState::kDependentTaskFailed) {
                remove_turn_from_history();
              }
              (*callback)(responses);
            } else if (IsEmptyInputError(responses.status()) ||
                       (responses.ok() &&
                        responses->GetTaskState() == TaskState::kDone)) {
              // Scenario 2: Prefill was skipped due to empty input, or
              // prefill completed successfully. In either case, we can now
              // start the decode process.
              if (config_.filter_channel_content_from_kv_cache() &&
                  !config_.GetChannels().empty() &&
                  !open_channel_name.has_value()) {
                auto save_status =
                    config_.enable_rewinding()
                        ? session_->SaveCheckpoint(kChannelContentCheckpoint)
                        : session_->SaveContext(kChannelContentCheckpoint);
                if (!save_status.ok()) {
                  (*callback)(save_status);
                  return;
                }
                absl::MutexLock lock(history_mutex_);
                checkpoint_message_index_ = history_.size();
                checkpoint_after_user_prefill_ = true;
              }

              // Run decode.
              auto decode_task_controller = session_->RunDecodeAsync(
                  [callback](absl::StatusOr<Responses> responses) {
                    (*callback)(responses);
                  },
                  decode_config);
              // If RunDecodeAsync returns a task controller, it means the
              // decode task was scheduled successfully. Add the controller
              // to our map if a task_group_id was provided, so it can be
              // cancelled later.
              if (decode_task_controller.ok()) {
                AddTaskController(task_group_id,
                                  std::move(*decode_task_controller));
              } else {
                // If !decode_task_controller.ok(), it means
                // RunDecodeAsync failed to schedule. Invoke the callback
                // with the error status.
                (*callback)(decode_task_controller.status());
              }
            }
          }));
  AddTaskController(task_group_id, std::move(prefill_task_controller));

  return absl::OkStatus();
};

absl::StatusOr<Responses> Conversation::RunTextScoring(
    const std::vector<absl::string_view>& target_text,
    OptionalArgs optional_args) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Engine::Session> cloned_session,
                        session_->Clone());
  return cloned_session->RunTextScoring(target_text,
                                        /*store_token_lengths=*/true);
}

absl::Status Conversation::RunTextScoringAsync(
    const std::vector<absl::string_view>& target_text,
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
    OptionalArgs optional_args) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Engine::Session> cloned_session,
                        session_->CloneAsync(nullptr));
  ABSL_ASSIGN_OR_RETURN(
      auto task_controller,
      cloned_session->RunTextScoringAsync(target_text, std::move(callback),
                                          /*store_token_lengths=*/true));
  AddTaskController(optional_args.task_group_id, std::move(task_controller));
  return absl::OkStatus();
}

absl::StatusOr<int> Conversation::GetTokenCount() const {
  // Do NOT wait for in-flight session tasks here. Clients call this from
  // inside `SendMessageAsync` callbacks (e.g. on the final message), which run
  // while the producing task is still registered as active in the execution
  // manager; waiting for the session to become idle from that context
  // deadlocks until `Engine::kDefaultTimeout` expires. Callers that need the
  // token count to reflect the background KV-cache refill scheduled after
  // channel filtering should call `WaitUntilDone()` first from a non-callback
  // thread.
  return session_->GetCurrentStep();
}

absl::StatusOr<int> Conversation::CountTokens(
    const std::vector<Message>& messages,
    const OptionalArgs& optional_args) const {
  for (const auto& message : messages) {
    if (!message.is_object()) {
      return absl::InvalidArgumentError("Message must be a JSON object.");
    }
  }
  absl::MutexLock lock(history_mutex_);  // NOLINT

  ABSL_RETURN_IF_ERROR(
      ValidateVisualTokenBudgetForEngine(optional_args, engine_));
  if (messages.empty()) {
    return 0;
  }

  // Only what is needed to count the tokens of any media is computed, so the
  // expensive parts of media preprocessing are skipped.
  ABSL_ASSIGN_OR_RETURN(DataProcessorArguments dry_run_args,
                        model_data_processor_->WithDryRun(
                            optional_args.args.value_or(std::monostate())));

  // const_cast is needed because GetPrefillTextForMessages() is non-const,
  // even though rendering the prefill text does not mutate conversation state.
  const bool include_preface =
      history_.empty() && !config_.prefill_preface_on_init();
  ABSL_ASSIGN_OR_RETURN(
      std::string prefill_text,
      const_cast<Conversation*>(this)->GetPrefillTextForMessages(
          history_, messages, optional_args, include_preface));
  const nlohmann::ordered_json messages_for_conversion =
      BuildMessagesForConversion(preface_, messages, include_preface);
  ABSL_ASSIGN_OR_RETURN(
      std::vector<InputData> input_data,
      model_data_processor_->ToInputDataVector(
          prefill_text, messages_for_conversion, dry_run_args));

  return CalculateInputDataTokens(input_data, engine_);
}

absl::StatusOr<BenchmarkInfo> Conversation::GetBenchmarkInfo() {
  // Must stay non-blocking: clients query the prefill benchmark from the
  // streaming callback on the first token (TTFT), while the decode task is
  // still running on the execution thread.
  return session_->GetBenchmarkInfo();
}

absl::StatusOr<BenchmarkInfo*> Conversation::GetMutableBenchmarkInfo() {
  return session_->GetMutableBenchmarkInfo();
}

void Conversation::CancelProcess() { session_->CancelProcess(); }

void Conversation::CancelGroup(absl::string_view task_group_id) {
  absl::MutexLock lock(task_controllers_mutex_);
  if (auto it = task_controllers_.find(task_group_id);
      it != task_controllers_.end()) {
    for (auto& task_controller : it->second) {
      if (task_controller != nullptr) {
        task_controller->Cancel().IgnoreError();
      }
    }
    task_controllers_.erase(it);
  }
}

absl::StatusOr<std::unique_ptr<Conversation>> Conversation::Clone() {
  ABSL_ASSIGN_OR_RETURN(auto session, session_->Clone());
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<ModelDataProcessor> model_data_processor,
      CreateModelDataProcessor(config_.GetProcessorConfig(),
                               config_.GetPreface(), &engine_.GetTokenizer(),
                               session->GetSessionConfig().GetStopTokenIds(),
                               config_.constrained_decoding_enabled()));
  auto status = model_data_processor->CloneState(*model_data_processor_);
  if (!status.ok() && !absl::IsUnimplemented(status)) {
    return status;
  }
  std::unique_ptr<ConstraintProvider> constraint_provider;
  if (config_.constraint_provider_config().has_value()) {
    ABSL_ASSIGN_OR_RETURN(constraint_provider,
                          CreateConstraintProvider(
                              config_.constraint_provider_config().value(),
                              engine_.GetTokenizer(),
                              session->GetSessionConfig().GetStopTokenIds()));
  }
  auto new_conversation = absl::WrapUnique(new Conversation(
      engine_, std::move(session), std::move(model_data_processor),
      config_.GetPreface(), prompt_template_, config_,
      std::move(constraint_provider), multimodal_sanitizer_));
  {
    absl::MutexLock lock(history_mutex_);  // NOLINT
    new_conversation->is_appending_message_ = is_appending_message_;
    new_conversation->history_ = history_;
  }
  return new_conversation;
}

absl::StatusOr<std::string> Conversation::RenderMessageIntoString(
    const Message& message, OptionalArgs optional_args) {
  ABSL_ASSIGN_OR_RETURN(std::string rendered,
                        GetSingleTurnText(message, optional_args));
  if (!multimodal_sanitizer_.has_value()) {
    return rendered;
  }
  return multimodal_sanitizer_->RestoreDelimiters(std::move(rendered));
}

absl::StatusOr<std::string> Conversation::RenderPrefaceIntoString(
    OptionalArgs optional_args) {
  PromptTemplateInput tmpl_input;
  ABSL_RETURN_IF_ERROR(FillPrefaceForPromptTemplateInput(
      preface_, model_data_processor_.get(), tmpl_input));

  std::optional<ThinkingConfig> resolved_thinking_config = std::nullopt;
  if (optional_args.thinking_config.has_value()) {
    resolved_thinking_config = optional_args.thinking_config;
  } else if (config_.thinking_config().has_value()) {
    resolved_thinking_config = config_.thinking_config();
  }

  if (resolved_thinking_config.has_value()) {
    tmpl_input.extra_context["enable_thinking"] =
        resolved_thinking_config->enable_thinking();
  }

  if (optional_args.extra_context.has_value()) {
    for (const auto& [key, value] : optional_args.extra_context->items()) {
      tmpl_input.extra_context[key] = value;
    }
  }

  tmpl_input.add_generation_prompt = false;
  ABSL_ASSIGN_OR_RETURN(std::string rendered, ApplyTemplate(tmpl_input));
  if (!multimodal_sanitizer_.has_value()) {
    return rendered;
  }
  return multimodal_sanitizer_->RestoreDelimiters(std::move(rendered));
}

absl::StatusOr<std::string> Conversation::GetPrefillTextForMessages(
    absl::Span<const Message> old_messages,
    absl::Span<const Message> new_messages, const OptionalArgs& optional_args,
    bool include_preface, bool add_generation_prompt_to_old) {
  // Create the template context for the `old` string.
  PromptTemplateInput old_context;
  old_context.add_generation_prompt = add_generation_prompt_to_old;

  // Fill the `old` template context with the preface.
  ABSL_RETURN_IF_ERROR(FillPrefaceForPromptTemplateInput(
      preface_, model_data_processor_.get(), old_context));

  std::optional<ThinkingConfig> resolved_thinking_config = std::nullopt;
  if (optional_args.thinking_config.has_value()) {
    resolved_thinking_config = optional_args.thinking_config;
  } else if (config_.thinking_config().has_value()) {
    resolved_thinking_config = config_.thinking_config();
  }

  if (resolved_thinking_config.has_value()) {
    old_context.extra_context["enable_thinking"] =
        resolved_thinking_config->enable_thinking();
  }

  // Merge extra context for the message into the extra context provided in the
  // preface. Existing keys will be overwritten.
  if (optional_args.extra_context.has_value()) {
    for (const auto& [key, value] : optional_args.extra_context->items()) {
      old_context.extra_context[key] = value;
    }
  }

  // Add old messages to the `old` template context.
  for (const auto& message : old_messages) {
    ABSL_ASSIGN_OR_RETURN(
        nlohmann::ordered_json message_tmpl_input,
        model_data_processor_->MessageToTemplateInput(message));
    old_context.messages.push_back(message_tmpl_input);
  }

  // Render the `old` string.
  //
  // When `old_messages` is empty, the behavior depends on the value of
  // `include_preface`.
  // - If `include_preface` is true, `old_string` will be empty so that the
  // preface will be *included* in the returned text.
  // - If `include_preface` is false, `old_string` will contain the preface
  // text, so the preface text will be *subtracted* from the returned text.
  std::string old_string;
  if (!old_messages.empty() || !include_preface) {
    ABSL_ASSIGN_OR_RETURN(old_string, ApplyTemplate(old_context));
  }

  // Copy the `old` template context to the `new` template context.
  PromptTemplateInput new_context = old_context;
  new_context.add_generation_prompt = false;

  // Add new messages to the `new` template context.
  nlohmann::ordered_json prefill_messages = nlohmann::ordered_json::array();
  for (const auto& message : new_messages) {
    prefill_messages.push_back(message);
    ABSL_ASSIGN_OR_RETURN(
        nlohmann::ordered_json message_tmpl_input,
        model_data_processor_->MessageToTemplateInput(message));
    new_context.messages.push_back(message_tmpl_input);
  }

  // Render the `new` string.
  ABSL_ASSIGN_OR_RETURN(std::string new_string, ApplyTemplate(new_context));

  if (old_string.length() > new_string.length()) {
    return absl::InternalError(
        absl::StrCat("The new rendered string is shorter than the previous "
                     "rendered string. \nold_string: ",
                     old_string, "\nnew_string: ", new_string));
  }

  if (new_string.substr(0, old_string.size()) != old_string) {
    return absl::InternalError(
        absl::StrCat("The new rendered string does not start with the previous "
                     "rendered string. \nold_string: ",
                     old_string, "\nnew_string: ", new_string));
  }

  return new_string.substr(old_string.length());
}

absl::StatusOr<std::vector<InputData>>
Conversation::GetInputDataVectorForMessages(
    absl::Span<const Message> old_messages,
    absl::Span<const Message> new_messages, const OptionalArgs& optional_args,
    bool include_preface, bool add_generation_prompt_to_old) {
  ABSL_ASSIGN_OR_RETURN(
      std::string prefill_text,
      GetPrefillTextForMessages(old_messages, new_messages, optional_args,
                                include_preface, add_generation_prompt_to_old));

  const nlohmann::ordered_json prefill_messages = BuildMessagesForConversion(
      preface_, new_messages,
      /*include_preface=*/old_messages.empty() && include_preface);

  return model_data_processor_->ToInputDataVector(
      prefill_text, prefill_messages,
      optional_args.args.value_or(std::monostate()));
}

absl::StatusOr<std::vector<InputData>>
Conversation::RewindAndGetInputDataVector(const OptionalArgs& optional_args) {
  if (!checkpoint_message_index_.has_value()) {
    // If no rewind is needed, return early with empty InputData vector.
    return std::vector<InputData>();
  }

  bool add_generation_prompt_to_old = checkpoint_after_user_prefill_;

  // If rewinding enabled, rewind the session to the saved checkpoint.
  if (config_.enable_rewinding()) {
    ABSL_RETURN_IF_ERROR(
        session_->RewindToCheckpoint(kChannelContentCheckpoint));
  } else {
    // Otherwise restore the saved context.
    ABSL_RETURN_IF_ERROR(session_->RestoreContext(kChannelContentCheckpoint));
  }

  // Get the InputData vector for the messages from the checkpoint onward.
  ABSL_ASSIGN_OR_RETURN(
      std::vector<InputData> input_data_vector,
      GetInputDataVectorForMessages(
          absl::MakeSpan(history_).subspan(0, *checkpoint_message_index_),
          absl::MakeSpan(history_).subspan(*checkpoint_message_index_),
          optional_args,
          /*include_preface=*/!config_.prefill_preface_on_init(),
          add_generation_prompt_to_old));

  // Clear the checkpoint message index.
  checkpoint_message_index_ = std::nullopt;
  checkpoint_after_user_prefill_ = false;

  return input_data_vector;
}

absl::StatusOr<std::string> Conversation::ApplyTemplate(
    PromptTemplateInput& input) {
  StripBlobsFromTemplateInput(input);
  absl::StatusOr<std::string> rendered = prompt_template_.Apply(input);
  if (absl::IsUnimplemented(rendered.status())) {
    return ApplyFallbackPromptTemplate(input, config_, multimodal_sanitizer_);
  }
  return rendered;
}

}  // namespace litert::lm
