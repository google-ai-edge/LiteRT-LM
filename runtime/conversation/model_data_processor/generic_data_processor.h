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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_GENERIC_DATA_PROCESSOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_GENERIC_DATA_PROCESSOR_H_

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json_fwd.hpp"  // from @nlohmann_json
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/constraint_provider.h"
#include "runtime/components/constrained_decoding/tool_choice.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/generic_data_processor_config.h"
#include "runtime/conversation/model_data_processor/model_data_processor.h"
#include "support/preprocessor/audio_preprocessor.h"
#include "support/preprocessor/image_preprocessor.h"
#include "support/util/io_types.h"
#include "re2/re2.h"  // from @com_googlesource_code_re2

namespace litert::lm {

// GenericDataProcessor is a ModelDataProcessor that is used for models that
// do not have any specific data processing requirements. It is a simple
// pass-through processor that does not perform any preprocessing or
// postprocessing on the data, and only support text modality.
class GenericDataProcessor
    : public TypeSafeModelDataProcessor<GenericDataProcessorConfig,
                                        GenericDataProcessorArguments> {
 public:
  static absl::StatusOr<std::unique_ptr<ModelDataProcessor>> Create(
      GenericDataProcessorConfig config = GenericDataProcessorConfig(),
      std::optional<Preface> preface = std::nullopt,
      const Tokenizer* tokenizer = nullptr,
      const std::vector<std::vector<int>>& stop_token_ids = {},
      bool enable_constrained_decoding = false);

  absl::StatusOr<std::unique_ptr<Constraint>> CreateConstraint(
      const nlohmann::ordered_json& tools,
      std::optional<ToolChoice> tool_choice) const override;

  absl::StatusOr<std::unique_ptr<Constraint>> CreateConstraint(
      const nlohmann::ordered_json& tools) const override {
    return CreateConstraint(tools, std::nullopt);
  }

  // Validates a ToolCallConfig proto (fences, syntax_config, and regexes).
  static absl::Status ValidateToolCallConfig(
      const proto::ToolCallConfig& tool_call_config);

  // Validates a TextContentConfig proto (non-empty start and end delimiters).
  static absl::Status ValidateTextContentConfig(
      const proto::TextContentConfig& text_content_config);

  // Returns the config of the model data processor.
  const GenericDataProcessorConfig& GetConfig() const override {
    return config_;
  }

  absl::string_view CodeFenceStart() const override {
    return config_.tool_call_config.has_value()
               ? config_.tool_call_config->fence_start()
               : absl::string_view();
  }

  absl::string_view CodeFenceEnd() const override {
    return config_.tool_call_config.has_value()
               ? config_.tool_call_config->fence_end()
               : absl::string_view();
  }

  absl::string_view TextContentStart() const override {
    return config_.text_content_config.has_value()
               ? config_.text_content_config->start()
               : absl::string_view();
  }

  absl::string_view TextContentEnd() const override {
    return config_.text_content_config.has_value()
               ? config_.text_content_config->end()
               : absl::string_view();
  }

 private:
  explicit GenericDataProcessor(
      GenericDataProcessorConfig config, std::optional<Preface> preface,
      std::unique_ptr<ImagePreprocessor> image_preprocessor = nullptr,
      std::unique_ptr<AudioPreprocessor> audio_preprocessor = nullptr,
      std::unique_ptr<RE2> tool_call_re = nullptr,
      std::unique_ptr<RE2> argument_re = nullptr,
      std::unique_ptr<ConstraintProvider> constraint_provider = nullptr,
      bool use_special_token_fences = false,
      std::string channel_start_token = "", std::string channel_end_token = "")
      : config_(std::move(config)),
        preface_(std::move(preface)),
        image_preprocessor_(std::move(image_preprocessor)),
        audio_preprocessor_(std::move(audio_preprocessor)),
        tool_call_re_(std::move(tool_call_re)),
        argument_re_(std::move(argument_re)),
        constraint_provider_(std::move(constraint_provider)),
        use_special_token_fences_(use_special_token_fences),
        channel_start_token_(std::move(channel_start_token)),
        channel_end_token_(std::move(channel_end_token)) {};

  absl::StatusOr<std::vector<InputData>> ToInputDataVectorImpl(
      const std::string& rendered_template_prompt,
      const nlohmann::ordered_json& messages,
      const GenericDataProcessorArguments& args) const override;

  absl::StatusOr<Message> ToMessageImpl(
      const Responses& responses,
      const GenericDataProcessorArguments& args) const override;

  absl::Status CloneStateImpl(
      const TypeSafeModelDataProcessor<GenericDataProcessorConfig,
                                       GenericDataProcessorArguments>& other)
      override;

  GenericDataProcessorConfig config_;
  std::optional<Preface> preface_;
  std::unique_ptr<ImagePreprocessor> image_preprocessor_;
  std::unique_ptr<AudioPreprocessor> audio_preprocessor_;
  std::unique_ptr<RE2> tool_call_re_;
  std::unique_ptr<RE2> argument_re_;
  std::unique_ptr<ConstraintProvider> constraint_provider_;
  bool use_special_token_fences_ = false;
  std::string channel_start_token_;
  std::string channel_end_token_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_GENERIC_DATA_PROCESSOR_H_
