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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_MODEL_RESOURCES_HF_DIR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_MODEL_RESOURCES_HF_DIR_H_

#include <memory>
#include <string>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/llm_metadata.pb.h"

namespace litert::lm {

// `ModelResources` implementation for unconverted Hugging Face checkpoint
// directories (`config.json` plus optional `*.safetensors`, `tokenizer.json` or
// `tokenizer.model`, `tokenizer_config.json`, `generation_config.json`, and
// `chat_template.jinja`, with `tokenizer-compat/` fallback for tokenizer and
// chat-template files).
//
// Registers itself with `ModelResourcesRegistry` under `kFormatName` using
// `CanLoad` as a predicate matcher (local filesystem directory paths containing
// `config.json`; `ScopedFile`, `MemoryMappedFile`, and `DataStream` assets are
// not matched). Linking `:model_resources_hf_dir` (`alwayslink = 1`) enables
// automatic dispatch during `Engine` initialization without coupling core
// engine builds to Hugging Face directory dependencies.
//
// Only checkpoint metadata (including raw Jinja chat template text populated
// into `LlmMetadata::jinja_prompt_template` for `PromptTemplate` to render) and
// the tokenizer are loaded here; executor backends validate `model_type()` and
// load the model weights inside their `Create` factory methods.
class ModelResourcesHfDir : public ModelResources {
 public:
  static constexpr absl::string_view kFormatName = "hf_dir";

  // Returns true if `model_assets` refers to a local directory containing
  // `config.json`.
  static bool CanLoad(const ModelAssets& model_assets);

  static absl::StatusOr<std::unique_ptr<ModelResourcesHfDir>> Create(
      const ModelAssets& model_assets);

  ~ModelResourcesHfDir() override = default;

  using ModelResources::GetTokenizer;

  // Loads `tokenizer.json` (Hugging Face) from `model_dir()` (or
  // `tokenizer-compat/`), falling back to `tokenizer.model` (SentencePiece,
  // when enabled) in `model_dir()` (or `tokenizer-compat/`) if `tokenizer.json`
  // is absent.
  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override;

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return &llm_metadata_;
  }

  absl::string_view model_dir() const { return model_dir_; }

  // Value of `model_type` in `config.json` (or `text_config.model_type`), or
  // empty if `config.json` does not declare one.
  absl::string_view model_type() const { return model_type_; }

 private:
  ModelResourcesHfDir(std::string model_dir, std::string model_type,
                      proto::LlmMetadata llm_metadata);

  std::string model_dir_;
  std::string model_type_;
  proto::LlmMetadata llm_metadata_;
};

// Populates model-family-specific fields of `metadata` (`llm_model_type`,
// reasoning channels, and tool-call config) from a Hugging Face or GGUF
// `model_type` string. Recognized Qwen4 variants configure
// `LlmModelType::qwen4`, the `<think>` reasoning channel, and XML tool calling;
// unrecognized or empty model types default to `LlmModelType::generic_model`.
void PopulateLlmMetadataForModelType(absl::string_view model_type,
                                     proto::LlmMetadata& metadata);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_MODEL_RESOURCES_HF_DIR_H_
