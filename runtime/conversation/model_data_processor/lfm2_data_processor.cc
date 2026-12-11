// Copyright (C) 2026 Samsung Electronics Co. LTD.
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
#include "runtime/conversation/model_data_processor/lfm2_data_processor.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "litert/cc/litert_layout.h"  // from @litert
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/constraint_provider.h"
#include "runtime/components/constrained_decoding/tool_choice.h"
#if !defined(LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED)
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "runtime/components/constrained_decoding/llg_constraint_config.h"
#include "runtime/components/constrained_decoding/llg_constraint_provider.h"
#include "runtime/components/constrained_decoding/llg_python_tool_calls.h"
#include "runtime/components/constrained_decoding/llguidance_schema_utils.h"
#endif  // !LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED
#include "runtime/components/tool_use/parser_utils.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/data_utils.h"
#include "runtime/conversation/model_data_processor/lfm2_data_processor_config.h"
#include "runtime/conversation/model_data_processor/model_data_processor.h"
#include "runtime/conversation/model_data_processor/multimodal_processor_helper.h"
#include "runtime/engine/io_types.h"
#include "support/preprocessor/image_preprocessor.h"
#include "support/preprocessor/stb_image_preprocessor.h"  // IWYU pragma: keep

namespace litert::lm {

namespace {
using ::nlohmann::ordered_json;

// The number of channels (RGB) the image encoder expects.
constexpr int kImageChannels = 3;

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

bool IsSingleLarkSpecialToken(const ::litert::support::Tokenizer& tokenizer,
                              absl::string_view text) {
  if (!IsLarkSpecialToken(text)) {
    return false;
  }
  auto& mutable_tokenizer =
      const_cast<::litert::support::Tokenizer&>(tokenizer);
  absl::StatusOr<int> id = mutable_tokenizer.TokenToId(text);
  return id.ok() && *id >= 0;
}
#endif  // !LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED
}  // namespace

absl::StatusOr<std::unique_ptr<Lfm2DataProcessor>> Lfm2DataProcessor::Create(
    Lfm2DataProcessorConfig config, std::optional<Preface> preface,
    const ::litert::support::Tokenizer* tokenizer,
    const std::vector<std::vector<int>>& stop_token_ids,
    bool enable_constrained_decoding) {
  std::unique_ptr<ConstraintProvider> constraint_provider = nullptr;
  bool use_special_token_fences = false;
  std::string channel_start_token;
  std::string channel_end_token;
  if (enable_constrained_decoding) {
#if defined(LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED)
    return absl::FailedPreconditionError(
        "Constrained decoding was disabled at build time.");
#else
    if (tokenizer == nullptr) {
      return absl::InvalidArgumentError(
          "Tokenizer must not be null when constrained decoding is enabled.");
    }
    std::vector<std::string> special_tokens;
    if (IsSingleLarkSpecialToken(*tokenizer, config.code_fence_start) &&
        IsSingleLarkSpecialToken(*tokenizer, config.code_fence_end)) {
      use_special_token_fences = true;
      special_tokens.push_back(config.code_fence_start);
      special_tokens.push_back(config.code_fence_end);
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
    if (!const_cast<::litert::support::Tokenizer*>(tokenizer)
             ->TokenToId(fallback_eos)
             .ok()) {
      fallback_eos = "<eos>";
    }
    ABSL_ASSIGN_OR_RETURN(
        constraint_provider,
        CreateLlgToolCallConstraintProvider(tokenizer, stop_token_ids,
                                            fallback_eos,
                                            std::move(special_tokens)));
#endif  // LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED
  }
  return absl::WrapUnique(new Lfm2DataProcessor(
      std::move(config), preface, std::make_unique<StbImagePreprocessor>(),
      std::move(constraint_provider), use_special_token_fences,
      std::move(channel_start_token), std::move(channel_end_token)));
}

absl::StatusOr<std::unique_ptr<Constraint>> Lfm2DataProcessor::CreateConstraint(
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
  if (constraint_provider_ == nullptr) {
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
  options.funcall_format = FuncallFormat::kPython;
  options.constraint_mode = LlgConstraintMode::kTextAndOrFunctionCalls;
  options.code_fence_start = config_.code_fence_start;
  options.code_fence_end = config_.code_fence_end;
  options.use_special_token_fences = use_special_token_fences_;
  options.use_bracketed_list = true;
  options.channel_start = channel_start_token_;
  options.channel_end = channel_end_token_;
  options.allowed_function_names = config_.allowed_function_names;

  if (tool_choice.has_value()) {
    ABSL_RETURN_IF_ERROR(ApplyToolChoiceToOptions(*tool_choice, options));
  }

  ABSL_ASSIGN_OR_RETURN(
      std::string lark_grammar,
      CreateLarkGrammarForPythonToolCalls(functions, options));
  return constraint_provider_->CreateConstraint(
      LlGuidanceConstraintArg{.constraint_type = LlgConstraintType::kLark,
                              .constraint_string = std::move(lark_grammar)});
#endif  // LITERT_LM_TOOL_CALL_CONSTRAINTS_DISABLED
}

absl::string_view Lfm2DataProcessor::CodeFenceStart() const {
  return config_.code_fence_start;
}

absl::string_view Lfm2DataProcessor::CodeFenceEnd() const {
  return config_.code_fence_end;
}

absl::StatusOr<std::vector<InputData>> Lfm2DataProcessor::ToInputDataVectorImpl(
    const std::string& rendered_template_prompt, const ordered_json& messages,
    const Lfm2DataProcessorArguments& args) const {
  MultimodalPromptProcessingConfig multi_config{
      .delimiter_regex = R"regex((<\|image_start\|>|<image>))regex",
      .image_token_regex = R"regex((<\|image_start\|>|<image>))regex",
      .boi_token = config_.boi_token,
      .image_suffix = config_.eoi_token,
      .add_image_end = false,
  };
  using ImageParam = ::litert::support::ImagePreprocessParameter;
  ImageParam image_params;
  image_params.SetPatchifyConfig(ImageParam::PatchifyConfig{
      .patch_width = config_.patch_width,
      .patch_height = config_.patch_height,
      .max_num_patches = config_.max_num_patches,
      .pooling_kernel_size = config_.pooling_kernel_size,
      // LFM2 VL has a single image encoder input and does not consume
      // the per-patch positions tensor.
      .emit_positions = false});
  image_params.SetTargetDimensions(
      Dimensions{1, config_.image_height, config_.image_width, kImageChannels});
  image_params.SetNormalizationConfig(ImageParam::NormalizationConfig{
      .mean = config_.normalization_mean,
      .std = config_.normalization_std,
      .rescale_factor = config_.normalization_rescale_factor});
  return ProcessMultimodalPrompt(
      rendered_template_prompt, messages, image_preprocessor_.get(),
      /*audio_preprocessor=*/nullptr, multi_config, image_params,
      /*visual_token_budget=*/std::nullopt, args.dry_run);
}

absl::StatusOr<Message> Lfm2DataProcessor::ToMessageImpl(
    const Responses& responses, const Lfm2DataProcessorArguments& args) const {
  return ResponseTextToMessage(
      responses.GetTexts()[0], preface_, config_.code_fence_start,
      config_.code_fence_end, SyntaxType::kPython,
      {.escape_fence_strings = config_.escape_fence_strings,
       .return_error_on_parse_failure = ReturnErrorOnParseFailure()});
}

}  // namespace litert::lm
