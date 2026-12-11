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

#include "runtime/conversation/model_data_processor/generic_data_processor.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json_fwd.hpp"  // from @nlohmann_json
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/constraint_provider.h"
#include "runtime/components/constrained_decoding/tool_choice.h"
#if !defined(LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED)
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "runtime/components/constrained_decoding/llg_constraint_config.h"
#include "runtime/components/constrained_decoding/llg_constraint_provider.h"
#include "runtime/components/constrained_decoding/llg_xml_tool_calls.h"
#include "runtime/components/constrained_decoding/llguidance_schema_utils.h"
#endif  // !LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED
#include "runtime/components/tool_use/parser_utils.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/data_utils.h"
#include "runtime/conversation/model_data_processor/generic_data_processor_config.h"
#include "runtime/conversation/model_data_processor/model_data_processor.h"
#include "runtime/conversation/model_data_processor/multimodal_processor_helper.h"
#include "runtime/engine/io_types.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "re2/re2.h"  // from @com_googlesource_code_re2

namespace litert::lm {
namespace {

absl::Status ValidateAndCompileToolCallConfig(
    const proto::ToolCallConfig& tool_call_config,
    std::unique_ptr<RE2>* tool_call_re = nullptr,
    std::unique_ptr<RE2>* argument_re = nullptr) {
  if (tool_call_config.fence_start().empty() ||
      tool_call_config.fence_end().empty()) {
    return absl::InvalidArgumentError(
        "ToolCallConfig must specify non-empty fence_start and fence_end.");
  }
  switch (tool_call_config.syntax_config_case()) {
    case proto::ToolCallConfig::kRegexSyntax: {
      const auto& regex_syntax = tool_call_config.regex_syntax();
      if (regex_syntax.tool_call_regex().empty()) {
        return absl::InvalidArgumentError(
            "tool_call_regex must not be empty for RegexSyntax.");
      }
      auto compiled_tool_call_re =
          std::make_unique<RE2>(regex_syntax.tool_call_regex());
      if (!compiled_tool_call_re->ok() ||
          compiled_tool_call_re->NumberOfCapturingGroups() < 2) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Invalid tool_call_regex: ", regex_syntax.tool_call_regex()));
      }
      std::unique_ptr<RE2> compiled_argument_re;
      if (!regex_syntax.argument_regex().empty()) {
        compiled_argument_re =
            std::make_unique<RE2>(regex_syntax.argument_regex());
        if (!compiled_argument_re->ok() ||
            compiled_argument_re->NumberOfCapturingGroups() < 2) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Invalid argument_regex: ", regex_syntax.argument_regex()));
        }
      }
      if (tool_call_re != nullptr) {
        *tool_call_re = std::move(compiled_tool_call_re);
      }
      if (argument_re != nullptr) {
        *argument_re = std::move(compiled_argument_re);
      }
      return absl::OkStatus();
    }
    case proto::ToolCallConfig::kFcSyntax:
      if (tool_call_config.fc_syntax().escape_tag().empty()) {
        return absl::InvalidArgumentError(
            "escape_tag must not be empty for FcSyntax.");
      }
      return absl::OkStatus();
    case proto::ToolCallConfig::kJsonSyntax:
      return absl::OkStatus();
    case proto::ToolCallConfig::SYNTAX_CONFIG_NOT_SET:
      return absl::InvalidArgumentError(
          "ToolCallConfig must specify a syntax_config.");
  }
  return absl::InvalidArgumentError(
      "Unsupported ToolCallConfig syntax_config.");
}

bool HasDeclaredTools(const std::optional<Preface>& preface) {
  return preface.has_value() &&
         std::holds_alternative<JsonPreface>(*preface) &&
         !std::get<JsonPreface>(*preface).tools.empty();
}

// Returns true if the compiled RegexSyntax patterns match the XML tag format
// emitted by `CreateLarkGrammarForXmlToolCalls`:
//   <function=NAME><parameter=KEY>VALUE</parameter></function>
bool MatchesXmlToolCallSyntax(const RE2* tool_call_re, const RE2* argument_re) {
  if (tool_call_re == nullptr || argument_re == nullptr) {
    return false;
  }
  absl::string_view fn_name;
  absl::string_view fn_args;
  if (!RE2::PartialMatch("<function=f><parameter=k>v</parameter></function>",
                         *tool_call_re, &fn_name, &fn_args) ||
      fn_name != "f") {
    return false;
  }
  absl::string_view arg_key;
  absl::string_view arg_val;
  return RE2::PartialMatch(fn_args, *argument_re, &arg_key, &arg_val) &&
         arg_key == "k" && arg_val == "v";
}

#if !defined(LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED)
bool IsLarkSpecialToken(absl::string_view token) {
  if (token.size() < 3 || token.front() != '<' || token.back() != '>') {
    return false;
  }
  for (const char c : token.substr(1, token.size() - 2)) {
    if (c == '<' || c == '>' || absl::ascii_isspace(c)) {
      return false;
    }
  }
  return true;
}

bool IsSingleLarkSpecialToken(const Tokenizer& tokenizer,
                              absl::string_view text) {
  if (!IsLarkSpecialToken(text)) {
    return false;
  }
  Tokenizer& mutable_tokenizer = const_cast<Tokenizer&>(tokenizer);
  absl::StatusOr<int> id = mutable_tokenizer.TokenToId(text);
  return id.ok() && *id >= 0;
}
#endif  // !LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED

}  // namespace

absl::Status GenericDataProcessor::ValidateToolCallConfig(
    const proto::ToolCallConfig& tool_call_config) {
  return ValidateAndCompileToolCallConfig(tool_call_config);
}

absl::Status GenericDataProcessor::ValidateTextContentConfig(
    const proto::TextContentConfig& text_content_config) {
  if (text_content_config.start().empty() ||
      text_content_config.end().empty()) {
    return absl::InvalidArgumentError(
        "TextContentConfig must specify non-empty start and end.");
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<ModelDataProcessor>>
GenericDataProcessor::Create(GenericDataProcessorConfig config,
                             std::optional<Preface> preface,
                             const Tokenizer* tokenizer,
                             const std::vector<std::vector<int>>& stop_token_ids,
                             bool enable_constrained_decoding) {
  std::unique_ptr<ImagePreprocessor> image_preprocessor = nullptr;
  std::unique_ptr<AudioPreprocessor> audio_preprocessor = nullptr;
  std::unique_ptr<RE2> tool_call_re = nullptr;
  std::unique_ptr<RE2> argument_re = nullptr;
  std::unique_ptr<ConstraintProvider> constraint_provider = nullptr;
  bool use_special_token_fences = false;
  std::string channel_start_token;
  std::string channel_end_token;

  if (config.tool_call_config.has_value()) {
    ABSL_RETURN_IF_ERROR(ValidateAndCompileToolCallConfig(
        *config.tool_call_config, &tool_call_re, &argument_re));
  }
  if (config.text_content_config.has_value()) {
    ABSL_RETURN_IF_ERROR(
        ValidateTextContentConfig(*config.text_content_config));
    if (config.tool_call_config.has_value() &&
        config.text_content_config->start() ==
            config.tool_call_config->fence_start()) {
      return absl::InvalidArgumentError(
          "text_content_config.start and tool_call_config.fence_start must not "
          "be equal.");
    }
  }

  if (enable_constrained_decoding && config.tool_call_config.has_value() &&
      config.tool_call_config->has_regex_syntax() &&
      MatchesXmlToolCallSyntax(tool_call_re.get(), argument_re.get())) {
#if defined(LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED)
    return absl::FailedPreconditionError(
        "Constrained decoding was disabled at build time.");
#else
    if (tokenizer == nullptr) {
      return absl::InvalidArgumentError(
          "Tokenizer must not be null when constrained decoding is enabled.");
    }
    std::vector<std::string> special_tokens;
    const std::string& fence_start = config.tool_call_config->fence_start();
    const std::string& fence_end = config.tool_call_config->fence_end();
    if (IsSingleLarkSpecialToken(*tokenizer, fence_start) &&
        IsSingleLarkSpecialToken(*tokenizer, fence_end)) {
      use_special_token_fences = true;
      special_tokens.push_back(fence_start);
      special_tokens.push_back(fence_end);
    }
    if (!config.channel_start.empty() && !config.channel_end.empty() &&
        IsSingleLarkSpecialToken(*tokenizer, config.channel_start) &&
        IsSingleLarkSpecialToken(*tokenizer, config.channel_end)) {
      channel_start_token = config.channel_start;
      channel_end_token = config.channel_end;
      special_tokens.push_back(channel_start_token);
      special_tokens.push_back(channel_end_token);
    }
    absl::string_view fallback_eos = "<|im_end|>";
    if (!const_cast<Tokenizer*>(tokenizer)->TokenToId(fallback_eos).ok()) {
      fallback_eos = "<eos>";
    }
    ABSL_ASSIGN_OR_RETURN(
        constraint_provider,
        CreateLlgToolCallConstraintProvider(tokenizer, stop_token_ids,
                                            fallback_eos,
                                            std::move(special_tokens)));
#endif  // LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED
  }

  if (config.multimodal.has_value()) {
    if (config.multimodal->image_enabled) {
      image_preprocessor = ImagePreprocessor::Create();
    }
    if (config.multimodal->audio_enabled) {
      ABSL_ASSIGN_OR_RETURN(audio_preprocessor,
                            AudioPreprocessorMiniAudio::Create(
                                config.multimodal->audio_preprocessor_config));
    }
  }

  return absl::WrapUnique(new GenericDataProcessor(
      std::move(config), std::move(preface), std::move(image_preprocessor),
      std::move(audio_preprocessor), std::move(tool_call_re),
      std::move(argument_re), std::move(constraint_provider),
      use_special_token_fences, std::move(channel_start_token),
      std::move(channel_end_token)));
}

absl::StatusOr<std::unique_ptr<Constraint>>
GenericDataProcessor::CreateConstraint(
    const nlohmann::ordered_json& tools,
    std::optional<ToolChoice> tool_choice) const {
#if defined(LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED)
  return absl::FailedPreconditionError(
      "Constrained decoding is disabled at build time, but it was requested "
      "for inference.");
#else
  if (!tools.is_array()) {
    return absl::InvalidArgumentError("Tools must be an array.");
  }
  if (constraint_provider_ == nullptr || !config_.tool_call_config.has_value() ||
      !config_.tool_call_config->has_regex_syntax() ||
      !MatchesXmlToolCallSyntax(tool_call_re_.get(), argument_re_.get())) {
    return nullptr;
  }
  nlohmann::ordered_json functions = nlohmann::ordered_json::array();
  for (const auto& tool : tools) {
    if (tool.contains("function")) {
      functions.push_back(tool["function"]);
    } else {
      functions.push_back(tool);
    }
  }

  LlgConstraintsOptions options;
  options.funcall_format = FuncallFormat::kXml;
  options.constraint_mode = LlgConstraintMode::kTextAndOrFunctionCalls;
  options.code_fence_start = config_.tool_call_config->fence_start();
  options.code_fence_end = config_.tool_call_config->fence_end();
  options.use_special_token_fences = use_special_token_fences_;
  options.channel_start = channel_start_token_;
  options.channel_end = channel_end_token_;
  options.allowed_function_names = config_.allowed_function_names;

  if (tool_choice.has_value()) {
    ABSL_RETURN_IF_ERROR(ApplyToolChoiceToOptions(*tool_choice, options));
  }

  ABSL_ASSIGN_OR_RETURN(std::string lark_grammar,
                        CreateLarkGrammarForXmlToolCalls(functions, options));
  return constraint_provider_->CreateConstraint(
      LlGuidanceConstraintArg{.constraint_type = LlgConstraintType::kLark,
                              .constraint_string = std::move(lark_grammar)});
#endif  // LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED
}

absl::StatusOr<std::vector<InputData>>
GenericDataProcessor::ToInputDataVectorImpl(
    const std::string& rendered_template_prompt,
    const nlohmann::ordered_json& messages,
    const GenericDataProcessorArguments& args) const {
  if (!config_.multimodal.has_value()) {
    std::vector<InputData> input_data;
    input_data.emplace_back(InputText(rendered_template_prompt));
    return input_data;
  }

  return ProcessMultimodalPrompt(
      rendered_template_prompt, messages, image_preprocessor_.get(),
      audio_preprocessor_.get(), config_.multimodal->processing_config,
      config_.multimodal->image_preprocess_parameter, args.visual_token_budget,
      args.dry_run);
}

absl::StatusOr<Message> GenericDataProcessor::ToMessageImpl(
    const Responses& responses,
    const GenericDataProcessorArguments& args) const {
  if (responses.GetTexts().empty()) {
    return absl::InternalError("No response text found.");
  }
  absl::string_view response_text = responses.GetTexts()[0];
  if (!config_.tool_call_config.has_value() &&
      !config_.text_content_config.has_value()) {
    return nlohmann::ordered_json::object(
        {{"role", "assistant"},
         {"content",
          nlohmann::ordered_json::array(
              {{{"type", "text"}, {"text", std::string(response_text)}}})}});
  }

  SyntaxType syntax_type = SyntaxType::kUnknown;
  ParserOptions options;
  options.return_error_on_parse_failure = ReturnErrorOnParseFailure();
  if (config_.tool_call_config.has_value()) {
    const auto& tool_call_config = *config_.tool_call_config;
    switch (tool_call_config.syntax_config_case()) {
      case proto::ToolCallConfig::kRegexSyntax:
        syntax_type = SyntaxType::kRegex;
        options.regex_options = RegexParserOptions{
            .tool_call_regex = tool_call_re_.get(),
            .argument_regex = argument_re_.get(),
        };
        break;
      case proto::ToolCallConfig::kFcSyntax:
        syntax_type = SyntaxType::kFc;
        options.fc_escape_tag = tool_call_config.fc_syntax().escape_tag();
        break;
      case proto::ToolCallConfig::kJsonSyntax:
        syntax_type = SyntaxType::kJson;
        options.json_payload_marker =
            tool_call_config.json_syntax().payload_marker();
        break;
      case proto::ToolCallConfig::SYNTAX_CONFIG_NOT_SET:
        break;
    }
  }

  if (!config_.text_content_config.has_value()) {
    const auto& tool_call_config = *config_.tool_call_config;
    return ResponseTextToMessage(
        response_text, preface_, tool_call_config.fence_start(),
        tool_call_config.fence_end(), syntax_type, options);
  }

  nlohmann::ordered_json message = {{"role", "assistant"}};
  if (response_text.empty()) {
    message["content"] =
        nlohmann::ordered_json::array({{{"type", "text"}, {"text", ""}}});
    return message;
  }

  const absl::string_view text_start = config_.text_content_config->start();
  const absl::string_view text_end = config_.text_content_config->end();
  const bool parse_tools =
      config_.tool_call_config.has_value() && HasDeclaredTools(preface_);
  const absl::string_view fence_start =
      parse_tools ? absl::string_view(config_.tool_call_config->fence_start())
                  : absl::string_view();
  const absl::string_view fence_end =
      parse_tools ? absl::string_view(config_.tool_call_config->fence_end())
                  : absl::string_view();

  if (parse_tools && options.regex_options.has_value() &&
      options.regex_options->tools.empty()) {
    options.regex_options->tools = std::get<JsonPreface>(*preface_).tools;
  }

  std::string accumulated_text;
  nlohmann::ordered_json content_items = nlohmann::ordered_json::array();
  nlohmann::ordered_json tool_calls = nlohmann::ordered_json::array();
  auto flush_text = [&]() {
    if (!accumulated_text.empty()) {
      content_items.push_back({{"type", "text"}, {"text", accumulated_text}});
      accumulated_text.clear();
    }
  };

  size_t pos = 0;
  while (pos < response_text.size()) {
    const size_t text_pos = response_text.find(text_start, pos);
    const size_t tool_pos =
        parse_tools ? response_text.find(fence_start, pos)
                    : absl::string_view::npos;
    if (text_pos == absl::string_view::npos &&
        tool_pos == absl::string_view::npos) {
      accumulated_text.append(response_text.substr(pos));
      break;
    }

    const bool pick_text =
        text_pos != absl::string_view::npos &&
        (tool_pos == absl::string_view::npos || text_pos < tool_pos ||
         (text_pos == tool_pos && text_start.size() >= fence_start.size()));

    if (pick_text) {
      if (text_pos > pos) {
        accumulated_text.append(response_text.substr(pos, text_pos - pos));
      }
      const size_t body_start = text_pos + text_start.size();
      const size_t end_pos = response_text.find(text_end, body_start);
      if (end_pos == absl::string_view::npos) {
        accumulated_text.append(response_text.substr(body_start));
        break;
      }
      accumulated_text.append(
          response_text.substr(body_start, end_pos - body_start));
      pos = end_pos + text_end.size();
      continue;
    }

    if (tool_pos > pos) {
      accumulated_text.append(response_text.substr(pos, tool_pos - pos));
    }
    const size_t body_start = tool_pos + fence_start.size();
    const size_t end_pos = response_text.find(fence_end, body_start);
    if (end_pos == absl::string_view::npos) {
      accumulated_text.append(response_text.substr(tool_pos));
      break;
    }
    const size_t block_end = end_pos + fence_end.size();
    ABSL_ASSIGN_OR_RETURN(
        nlohmann::ordered_json parsed,
        ParseTextAndToolCalls(
            response_text.substr(tool_pos, block_end - tool_pos), fence_start,
            fence_end, syntax_type, options));
    if (parsed.contains("content") && parsed["content"].is_array() &&
        !parsed["content"].empty()) {
      flush_text();
      for (const auto& item : parsed["content"]) {
        content_items.push_back(item);
      }
    }
    if (parsed.contains("tool_calls") && parsed["tool_calls"].is_array()) {
      for (const auto& tc : parsed["tool_calls"]) {
        tool_calls.push_back(tc);
      }
    }
    pos = block_end;
  }

  flush_text();
  if (!content_items.empty()) {
    message["content"] = std::move(content_items);
  }
  if (!tool_calls.empty()) {
    message["tool_calls"] = std::move(tool_calls);
  }
  return message;
}

absl::Status GenericDataProcessor::CloneStateImpl(
    const TypeSafeModelDataProcessor<GenericDataProcessorConfig,
                                     GenericDataProcessorArguments>& other) {
  const auto& generic_other = static_cast<const GenericDataProcessor&>(other);
  if (generic_other.audio_preprocessor_ != nullptr) {
    if (audio_preprocessor_ == nullptr) {
      const auto& multi_config = *generic_other.config_.multimodal;
      ABSL_ASSIGN_OR_RETURN(audio_preprocessor_,
                            AudioPreprocessorMiniAudio::Create(
                                multi_config.audio_preprocessor_config));
    }
    *static_cast<AudioPreprocessorMiniAudio*>(audio_preprocessor_.get()) =
        *static_cast<AudioPreprocessorMiniAudio*>(
            generic_other.audio_preprocessor_.get());
  }
  return absl::OkStatus();
}

}  // namespace litert::lm
