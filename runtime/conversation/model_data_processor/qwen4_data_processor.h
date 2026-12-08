// Copyright 2026 The ODML Authors.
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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_QWEN4_DATA_PROCESSOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_QWEN4_DATA_PROCESSOR_H_

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json_fwd.hpp"  // from @nlohmann_json
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/model_data_processor.h"
#include "runtime/conversation/model_data_processor/qwen4_data_processor_config.h"
#include "runtime/engine/io_types.h"
#include "support/preprocessor/image_preprocessor.h"
#include "re2/re2.h"  // from @com_googlesource_code_re2

namespace litert::lm {

// Qwen4DataProcessor is a ModelDataProcessor for Qwen4 models supporting ViT
// vision preprocessing and `ToolCallConfig`-configured tool calling.
class Qwen4DataProcessor
    : public TypeSafeModelDataProcessor<Qwen4DataProcessorConfig,
                                        Qwen4DataProcessorArguments> {
 public:
  static absl::StatusOr<std::unique_ptr<ModelDataProcessor>> Create(
      Qwen4DataProcessorConfig config = Qwen4DataProcessorConfig(),
      std::optional<Preface> preface = std::nullopt);

  const Qwen4DataProcessorConfig& GetConfig() const override { return config_; }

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

 private:
  explicit Qwen4DataProcessor(
      Qwen4DataProcessorConfig config, std::optional<Preface> preface,
      std::unique_ptr<::litert::support::ImagePreprocessor> image_preprocessor,
      std::unique_ptr<RE2> tool_call_re = nullptr,
      std::unique_ptr<RE2> argument_re = nullptr)
      : config_(std::move(config)),
        preface_(std::move(preface)),
        image_preprocessor_(std::move(image_preprocessor)),
        tool_call_re_(std::move(tool_call_re)),
        argument_re_(std::move(argument_re)) {}

  absl::StatusOr<std::vector<InputData>> ToInputDataVectorImpl(
      const std::string& rendered_template_prompt,
      const nlohmann::ordered_json& messages,
      const Qwen4DataProcessorArguments& args) const override;

  absl::StatusOr<Message> ToMessageImpl(
      const Responses& responses,
      const Qwen4DataProcessorArguments& args) const override;

  Qwen4DataProcessorConfig config_;
  std::optional<Preface> preface_;
  std::unique_ptr<::litert::support::ImagePreprocessor> image_preprocessor_;
  std::unique_ptr<RE2> tool_call_re_;
  std::unique_ptr<RE2> argument_re_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_QWEN4_DATA_PROCESSOR_H_
