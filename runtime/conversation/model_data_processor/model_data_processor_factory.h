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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_MODEL_DATA_PROCESSOR_FACTORY_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_MODEL_DATA_PROCESSOR_FACTORY_H_

#include <memory>
#include <optional>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/config_registry.h"
#include "runtime/conversation/model_data_processor/model_data_processor.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"

namespace litert::lm {

// Creates a ModelDataProcessor instance based on the given model type and
// config.
// - config: The config for the model data processor.
// - preface: The preface for the conversation.
// - tokenizer: The tokenizer used by the LLM model.
// - stop_token_ids: The stop token ids used by the LLM model.
// - enable_constrained_decoding: Whether to enable constrained decoding.
absl::StatusOr<std::unique_ptr<ModelDataProcessor>> CreateModelDataProcessor(
    const DataProcessorConfig& config,
    std::optional<Preface> preface = std::nullopt,
    const Tokenizer* tokenizer = nullptr,
    const std::vector<std::vector<int>>& stop_token_ids = {},
    bool enable_constrained_decoding = false);

// Creates data processor config from the given LlmModelType, optional
// ToolCallConfig, response channels, optional TextContentConfig, and optional
// VisionFrontendConfig, e.g. from the model metadata. The DataProcessorConfig
// has default values if the corresponding fields are not set in the
// LlmModelType.
absl::StatusOr<DataProcessorConfig> CreateDataProcessorConfigFromLlmModelType(
    const proto::LlmModelType& llm_model_type,
    const std::optional<proto::ToolCallConfig>& tool_call_config =
        std::nullopt,
    const std::vector<Channel>& channels = {},
    const std::optional<proto::TextContentConfig>& text_content_config =
        std::nullopt,
    const std::optional<proto::VisionFrontendConfig>& vision_frontend_config =
        std::nullopt);

absl::Status ValidateVisualTokenBudget(const DataProcessorArguments& args,
                                       int max_vision_tokens_per_image);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_MODEL_DATA_PROCESSOR_FACTORY_H_
