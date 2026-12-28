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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_TENSOR_API_TENSOR_API_MODEL_RESOURCES_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_TENSOR_API_TENSOR_API_MODEL_RESOURCES_H_

#include <memory>
#include <string>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/llm_metadata.pb.h"

namespace litert::lm {

// Model resources for a standalone `.gguf` file, synthesizing `LlmMetadata`
// and `HuggingFaceTokenizer` directly from the `.gguf` header metadata without
// sidecar JSON files on disk.
//
// Registered with `ModelResourcesRegistry` via the `".gguf"` extension and
// `"GGUF"` magic header bytes. Note that while `"GGUF"` magic-byte matching in
// `ModelResourcesRegistry::CanLoad` also matches `ScopedFile` assets (e.g.,
// when both a `ScopedFile` and path are set for a non-`.gguf` filename),
// `Create()` requires a filesystem path (`model_assets.GetPath()`) for the
// underlying GGUF metadata and weight loaders, so fd-only `ScopedFile` assets
// without a path fail in `Create()` with `InvalidArgumentError`. Only header
// metadata and tokenizer data are loaded here; `TensorApiLlmExecutor` validates
// architecture support against `DecoderRegistry` and loads the weights.
class TensorApiModelResources : public ModelResources {
 public:
  static absl::StatusOr<std::unique_ptr<TensorApiModelResources>> Create(
      const ModelAssets& model_assets);

  // Logs a warning if LiteRT-LM's Minijinja engine cannot render
  // `chat_template` on a minimal conversation.
  static void WarnIfChatTemplateUnsupported(absl::string_view model_source,
                                            absl::string_view chat_template);

  ~TensorApiModelResources() override = default;

  using ModelResources::GetTokenizer;
  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override;

  void SetTokenizerCachePath(absl::string_view cache_path) {
    tokenizer_cache_path_ = std::string(cache_path);
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return &llm_metadata_;
  }

  absl::string_view gguf_path() const { return gguf_path_; }
  // Hugging Face `model_type` resolved from the `.gguf` header (e.g.
  // "qwen3_5", "lfm2").
  absl::string_view model_type() const { return model_type_; }

 private:
  TensorApiModelResources(std::string gguf_path, std::string model_type,
                          proto::LlmMetadata llm_metadata);

  std::string gguf_path_;
  std::string model_type_;
  std::string tokenizer_cache_path_;
  proto::LlmMetadata llm_metadata_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_TENSOR_API_TENSOR_API_MODEL_RESOURCES_H_
