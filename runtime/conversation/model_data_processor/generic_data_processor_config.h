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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_GENERIC_DATA_PROCESSOR_CONFIG_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_GENERIC_DATA_PROCESSOR_CONFIG_H_

#include <optional>
#include <string>
#include <vector>

#include "runtime/conversation/model_data_processor/multimodal_processor_helper.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "support/preprocessor/audio_preprocessor.h"
#include "support/preprocessor/image_preprocessor.h"

namespace litert::lm {

using ImagePreprocessParameter = ::litert::support::ImagePreprocessParameter;
using AudioPreprocessorConfig = ::litert::support::AudioPreprocessorConfig;

// Configuration for multimodal processing in the generic data processor.
struct MultimodalConfig {
  // Image modality related config.
  // Whether to enable image modality.
  bool image_enabled = false;
  // Parameters for image preprocessing.
  ImagePreprocessParameter image_preprocess_parameter;

  // Audio modality related config.
  // Whether to enable audio modality.
  bool audio_enabled = false;
  // Configuration for audio preprocessing.
  AudioPreprocessorConfig audio_preprocessor_config =
      AudioPreprocessorConfig::CreateDefaultUsmConfig();

  // Configuration for prompt processing.
  MultimodalPromptProcessingConfig processing_config;
};

struct GenericDataProcessorConfig {
  // When set, the generic processor operates in multimodal mode
  std::optional<MultimodalConfig> multimodal;

  // When set, the generic processor parses tool calls from model responses.
  std::optional<proto::ToolCallConfig> tool_call_config;

  // When set, the generic processor unwraps assistant text segments delimited
  // by `start` and `end`.
  std::optional<proto::TextContentConfig> text_content_config;

  // Start and end markup of the channel that the model may open at the start
  // of its turn (e.g. "<think>" and "</think>"). Populated from the metadata's
  // first channel so tool call constraints accept thinking blocks.
  std::string channel_start;
  std::string channel_end;

  // If non-empty, restricts constrained tool calling to these function names.
  std::vector<std::string> allowed_function_names;
};

struct GenericDataProcessorArguments {
  std::optional<int> visual_token_budget;

  // Whether to only dry run the media preprocessing, to count the tokens the
  // input consumes. See ModelDataProcessor::WithDryRun().
  bool dry_run = false;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_GENERIC_DATA_PROCESSOR_CONFIG_H_
