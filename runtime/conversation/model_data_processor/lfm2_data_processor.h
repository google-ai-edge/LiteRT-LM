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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_LFM2_DATA_PROCESSOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_LFM2_DATA_PROCESSOR_H_

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl      // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json           // from @nlohmann_json
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/constraint_provider.h"
#include "runtime/components/constrained_decoding/tool_choice.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/lfm2_data_processor_config.h"
#include "runtime/conversation/model_data_processor/model_data_processor.h"
#include "runtime/engine/io_types.h"
#include "support/preprocessor/image_preprocessor.h"

namespace litert::support {
class Tokenizer;
}  // namespace litert::support

namespace litert::lm {
// Lfm2DataProcessor is a model data processor for Lfm2 models.
class Lfm2DataProcessor
    : public TypeSafeModelDataProcessor<Lfm2DataProcessorConfig,
                                        Lfm2DataProcessorArguments> {
 public:
  // Creates a Lfm2DataProcessor instance.
  static absl::StatusOr<std::unique_ptr<Lfm2DataProcessor>> Create(
      Lfm2DataProcessorConfig config = Lfm2DataProcessorConfig(),
      std::optional<Preface> preface = std::nullopt,
      const ::litert::support::Tokenizer* tokenizer = nullptr,
      const std::vector<std::vector<int>>& stop_token_ids = {},
      bool enable_constrained_decoding = false);

  // Returns the config of the Lfm2DataProcessor.
  const Lfm2DataProcessorConfig& GetConfig() const override { return config_; }

  absl::StatusOr<std::unique_ptr<Constraint>> CreateConstraint(
      const nlohmann::ordered_json& tools,
      std::optional<ToolChoice> tool_choice) const override;

  absl::StatusOr<std::unique_ptr<Constraint>> CreateConstraint(
      const nlohmann::ordered_json& tools) const override {
    return CreateConstraint(tools, std::nullopt);
  }

  // Returns the start of tool call blocks.
  absl::string_view CodeFenceStart() const override;

  // Returns the end of tool call blocks.
  absl::string_view CodeFenceEnd() const override;

 private:
  explicit Lfm2DataProcessor(
      const Lfm2DataProcessorConfig& config = Lfm2DataProcessorConfig(),
      std::optional<Preface> preface = std::nullopt,
      std::unique_ptr<::litert::support::ImagePreprocessor> image_preprocessor =
          nullptr,
      std::unique_ptr<ConstraintProvider> constraint_provider = nullptr,
      bool use_special_token_fences = false,
      std::string channel_start_token = "", std::string channel_end_token = "")
      : config_(config),
        preface_(preface),
        image_preprocessor_(std::move(image_preprocessor)),
        constraint_provider_(std::move(constraint_provider)),
        use_special_token_fences_(use_special_token_fences),
        channel_start_token_(std::move(channel_start_token)),
        channel_end_token_(std::move(channel_end_token)) {}

  absl::StatusOr<std::vector<InputData>> ToInputDataVectorImpl(
      const std::string& rendered_template_prompt,
      const nlohmann::ordered_json& messages,
      const Lfm2DataProcessorArguments& args) const override;

  absl::StatusOr<Message> ToMessageImpl(
      const Responses& responses,
      const Lfm2DataProcessorArguments& args) const override;

  Lfm2DataProcessorConfig config_;
  std::optional<Preface> preface_;
  std::unique_ptr<::litert::support::ImagePreprocessor> image_preprocessor_;
  std::unique_ptr<ConstraintProvider> constraint_provider_;
  bool use_special_token_fences_ = false;
  std::string channel_start_token_;
  std::string channel_end_token_;
};

}  // namespace litert::lm
#endif  // LITERT_LM_LFM2_DATA_PROCESSOR_H
