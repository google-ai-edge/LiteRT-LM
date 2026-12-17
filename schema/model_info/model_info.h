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

#ifndef THIRD_PARTY_ODML_LITERT_LM_SCHEMA_MODEL_INFO_MODEL_INFO_H_
#define THIRD_PARTY_ODML_LITERT_LM_SCHEMA_MODEL_INFO_MODEL_INFO_H_

#include <cstdint>
#include <istream>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::lm::schema::model_info {

// Input and output modalities supported by the model.
enum class Modality {
  kText = 0,
  kVision = 1,
  kAudio = 2,
  kVideo = 3,
};

// Represents the set of supported input/output modalities.
struct SupportedModalities {
  bool text = false;
  bool vision = false;
  bool audio = false;
  bool video = false;
};

// The strategy used by the sampler to pick the next token.
enum class SamplerType {
  kUnspecified = 0,
  kTopK = 1,
  kTopP = 2,
  kGreedy = 3,
};

// Parameters for the decoding strategy.
struct SamplerParameters {
  SamplerType type = SamplerType::kUnspecified;
  int k = 0;
  float p = 0.0;
  float temperature = 0.0;
};

// NPU brands supported by the model.
enum class NpuBrand {
  kUnknown = 0,
  kQualcomm = 1,
  kGoogleTensor = 2,
  kMediaTek = 3,
  kIntel = 4,
  kSamsung = 5,
};

// Hardware backend types supported by LiteRT-LM.
enum class BackendType {
  kUnspecified = 0,
  kCpu = 1,
  kGpu = 2,
  kNpu = 3,
};

// Hardware backends and chipset details supported for a specific modality.
struct SupportedBackends {
  // Ordered list of supported hardware backends (the first entry is the
  // default / highest-priority backend, followed by fallback backends).
  std::vector<BackendType> preferred_backends;

  // Whether the CPU backend is supported.
  bool cpu = false;

  // Whether the GPU backend is supported (e.g. OpenCL/Vulkan/Metal).
  bool gpu = false;

  // Whether an NPU backend is supported.
  bool npu = false;

  // The detected NPU brand (e.g., Qualcomm, Google Tensor, MediaTek, Intel,
  // Samsung).
  NpuBrand npu_brand = NpuBrand::kUnknown;

  // The specific NPU SoC name / chipset identifier (e.g., "SM8750", "SM8850",
  // "Tensor_G5", "MT6989"), extracted from model metadata or flexbuffers.
  // Empty if the model is not targeted to a specific SoC or not compiled for
  // NPU.
  std::string soc_name;

  // The preferred default backend derived from model constraints or compiler
  // flags (e.g., the first entry in comma-separated backend constraints).
  BackendType default_backend = BackendType::kUnspecified;
};

// Extracted capabilities and configurations for Large Language Models (LLM).
struct LlmInferenceCapability {
  // Input modalities supported by the model (e.g. Text, Vision, Audio, Video).
  SupportedModalities input_modalities;

  // Output modalities supported by the model (typically just Text).
  SupportedModalities output_modalities;

  // Whether the model supports function calling / tool usage.
  bool supports_function_calling = false;

  // Whether the model supports thinking / internal reasoning steps.
  bool supports_thinking = false;

  // Whether the model supports speculative decoding (either via an auxiliary
  // drafter section or via an embedded drafter declared in the main LLM
  // section metadata).
  bool supports_speculative_decoding = false;

  // Whether the model supports draft verification (requires a `verify`
  // signature in the prefill decode model).
  bool supports_draft_verification = false;

  // Maximum vision token budget for multimodal inputs. Defaults to -1 if not
  // defined or if the model does not support vision.
  int max_vision_token_budget = -1;

  // Vision signature selection capacities, representing the discrete vision
  // token budgets supported by each signature (e.g. [64, 256, 1024]).
  // std::nullopt if the model does not support vision or does not define
  // signature capacities.
  std::optional<std::vector<int>> vision_signature_selection;

  // Default sampler parameters for the model.
  SamplerParameters default_sampler_params;
  // Modality-specific hardware backends.
  // When a modality is not supported (e.g. input_modalities.vision == false),
  // all backend flags (cpu, gpu, npu) in the corresponding struct remain false.
  SupportedBackends text_supported_backends;
  SupportedBackends vision_supported_backends;
  SupportedBackends audio_supported_backends;
  SupportedBackends video_supported_backends;

  // The minimum LiteRT-LM runtime version required to run this model.
  std::string min_runtime_version;

  // Default context size (in tokens) for initializing the model, from
  // LlmMetadata max_num_tokens. If LlmMetadata does not set it, this is the
  // engine's default (4096), capped by the KV-cache size of a static main
  // TFLite graph, or 0 if the graph is static without KV-cache inputs or can't
  // be read (e.g. hand-written models).
  uint32_t max_context_tokens = 0;

  // Whether the model has dynamic context.
  // Dynamic context means the context size can be configured by the caller
  // at initialization time. Always determined from the main TFLite graph (a
  // magic-number context length or dynamic KV-cache dimensions), never from
  // LlmMetadata.
  bool is_dynamic_context = false;
};

// Extracted capabilities and configurations for Embedding Models.
struct EmbeddingInferenceCapability {
  // The output embedding vector dimension (e.g. 256, 768, 1024, 3072).
  int embedding_dimension = 0;

  // Maximum supported context tokens for the embedding model.
  // - If is_dynamic_context is false (static model), this is the fixed
  //   context size.
  // - If is_dynamic_context is true (dynamic model), this is the largest
  //   context size that can be set.
  uint32_t max_context_tokens = 0;

  // Whether the model has dynamic context.
  // Dynamic context means the context size can be configured by the caller
  // up to the maximum limit at initialization time.
  bool is_dynamic_context = false;

  // Maximum vision token budget for multimodal inputs. Defaults to -1 if not
  // defined or if the model does not support vision.
  int max_vision_token_budget = -1;

  // Vision signature selection capacities, representing the discrete vision
  // token budgets supported by each signature (e.g. [64, 256, 1024]).
  // std::nullopt if the model does not support vision or does not define
  // signature capacities.
  std::optional<std::vector<int>> vision_signature_selection;

  // Discrete supported input signature token lengths if defined by the model
  // (e.g. [128, 256, 512, 1024]).
  std::optional<std::vector<int>> supported_signature_lengths;

  // The minimum LiteRT-LM runtime version required to run this model.
  std::string min_runtime_version;

  // Input modalities supported by the model (e.g. Text, Vision, Audio, Video).
  SupportedModalities input_modalities;

  // Output modalities supported by the model (typically just embedding vector).
  SupportedModalities output_modalities;

  // Modality-specific hardware backends for the embedding encoder.
  SupportedBackends text_supported_backends;
  SupportedBackends vision_supported_backends;
  SupportedBackends audio_supported_backends;
  SupportedBackends video_supported_backends;
};

// Container for overall model metadata and capabilities.
// This wrapper supports various model types (LLMs, Embeddings, Classifiers)
// by adding new optional capability fields without breaking the API.
struct ModelInfo {
  // LLM capabilities and configuration parameters, if available.
  std::optional<LlmInferenceCapability> llm_capability;

  // Embedding model capabilities and configuration parameters, if available.
  std::optional<EmbeddingInferenceCapability> embedding_capability;
};

// Extracts model metadata and capabilities from the given LiteRT-LM file
// stream. Inspected sub-model sections are copied into memory, which can take
// hundreds of MB for large models; prefer the file path overload for files.
absl::StatusOr<ModelInfo> GetModelInfo(std::istream& litertlm_stream);

// Extracts model metadata and capabilities from the given LiteRT-LM file path.
// Sub-model sections are memory-mapped where possible instead of being copied.
absl::StatusOr<ModelInfo> GetModelInfo(absl::string_view litertlm_path);

std::ostream& operator<<(std::ostream& os,
                         const SupportedModalities& modalities);
std::ostream& operator<<(std::ostream& os, const NpuBrand& brand);
std::ostream& operator<<(std::ostream& os, const BackendType& backend);
std::ostream& operator<<(std::ostream& os, const SupportedBackends& backends);
std::ostream& operator<<(std::ostream& os,
                         const LlmInferenceCapability& llm_cap);
std::ostream& operator<<(std::ostream& os,
                         const EmbeddingInferenceCapability& embed_cap);
std::ostream& operator<<(std::ostream& os, const ModelInfo& model_info);

}  // namespace litert::lm::schema::model_info

#endif  // THIRD_PARTY_ODML_LITERT_LM_SCHEMA_MODEL_INFO_MODEL_INFO_H_
