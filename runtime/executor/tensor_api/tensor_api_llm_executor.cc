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

#include "runtime/executor/tensor_api/tensor_api_llm_executor.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "tensor/models/common/tensor_api_decoder.h"  // from @litert
#include "tensor/models/common/text_decoder_runtime.h"  // from @litert
#include "tensor/models/common/tflite_weight_source.h"  // from @litert
#include "tensor/models/common/weight_hooks.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/model_resources_hf_dir.h"
#include "runtime/components/model_resources_task.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler_factory.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/components/sampling_cpu_util.h"
#include "runtime/components/sampling_uniforms.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/tensor_api/tensor_api_model_resources.h"
#include "runtime/executor/ynnpack_mode.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/file_util.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {
namespace {

// The `tensor_api_gpu.gpu_api` name of the platform's native GPU API.
#if defined(__APPLE__)
constexpr absl::string_view kNativeGpuApiName = "metal";
#else
constexpr absl::string_view kNativeGpuApiName = "opencl";
#endif

namespace tensor_api = ::litert::tensor::models::common;

// Sequence capacity when the executor settings leave it unset.
constexpr int kDefaultMaxNumTokens = 4096;

absl::StatusOr<tensor_api::WeightQuantization> ParseWeightQuantizationOption(
    absl::string_view option_name, absl::string_view value) {
  if (value == "int8" || value == "int8_channel") {
    return tensor_api::WeightQuantization::kInt8Channel;
  }
  if (value == "q4_0") {
    return tensor_api::WeightQuantization::kQ4_0;
  }
  if (value == "int4" || value == "int4_channel" || value == "qc4") {
    return tensor_api::WeightQuantization::kInt4Channel;
  }
  if (value == "mixed_q2_q4" || value == "q2_q4") {
    return tensor_api::WeightQuantization::kMixedQ2Q4Channel;
  }
  if (value == "mixed_q2_channel_q4" || value == "q2c_q4" ||
      value == "mixed_q2c_q4") {
    return tensor_api::WeightQuantization::kMixedQ2ChannelQ4;
  }
  if (value == "none" || value == "fp32") {
    return tensor_api::WeightQuantization::kNone;
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Invalid Tensor API ", option_name, " option: '", value, "'"));
}

absl::string_view WeightQuantizationTag(tensor_api::WeightQuantization q) {
  switch (q) {
    case tensor_api::WeightQuantization::kNone:
      return "none";
    case tensor_api::WeightQuantization::kInt8Channel:
      return "int8";
    case tensor_api::WeightQuantization::kQ4_0:
      return "q4_0";
    case tensor_api::WeightQuantization::kInt4Channel:
      return "int4";
    case tensor_api::WeightQuantization::kMixedQ2Q4Channel:
      return "q2q4";
    case tensor_api::WeightQuantization::kMixedQ2ChannelQ4:
      return "q2cq4";
  }
  return "none";
}

absl::StatusOr<int> ParseQ4BlockSizeOption(absl::string_view option_name,
                                           absl::string_view value,
                                           bool allow_zero) {
  int parsed = 0;
  if (!absl::SimpleAtoi(value, &parsed)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid Tensor API ", option_name, " option: '", value, "'"));
  }
  if ((allow_zero && parsed == 0) || parsed == 32 || parsed == 64 ||
      parsed == 128 || parsed == 256) {
    return parsed;
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Invalid Tensor API ", option_name, " option: '", value, "' (expected ",
      allow_zero ? "0, " : "", "32, 64, 128, or 256)"));
}

std::vector<int> TokensOf(const ProcessedTokens& processed_tokens) {
  return processed_tokens.GetCopyOfTokens()[0];
}

absl::Status CheckTextOnly(const ExecutorInputs& inputs) {
  if (inputs.GetVisionDataPtr().ok() || inputs.GetAudioDataPtr().ok()) {
    return absl::UnimplementedError(
        "TensorApiLlmExecutor takes text inputs only.");
  }
  return absl::OkStatus();
}

// Extracts and validates the prompt token IDs from `Prefill` `inputs` (expected
// shape `[1, num_tokens]` or `[num_tokens]`, batch size 1, with all IDs in
// `[0, vocab_size)`). Copies via `CopyFromTensorBuffer` so `inputs` may reside
// in host memory or any LiteRT accelerator buffer (OpenCL, Metal, GL, AHWB,
// etc.).
absl::StatusOr<std::vector<int>> ReadPrefillTokenIds(
    const ExecutorInputs& inputs, int vocab_size) {
  ABSL_RETURN_IF_ERROR(CheckTextOnly(inputs));
  if (!inputs.GetTextDataPtr().ok()) {
    return absl::InvalidArgumentError("Prefill needs input token ids.");
  }
  ABSL_ASSIGN_OR_RETURN(const ::litert::TensorBuffer* token_ids_buffer,
                        inputs.GetTextTokenIdsPtr());
  LITERT_ASSIGN_OR_RETURN(const auto tensor_type,
                          token_ids_buffer->TensorType());
  const auto dimensions = tensor_type.Layout().Dimensions();
  if (dimensions.size() > 1 && dimensions[0] != 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("TensorApiLlmExecutor runs a batch of one, got ",
                     dimensions[0], " sequences."));
  }
  LITERT_ASSIGN_OR_RETURN(std::vector<int> token_ids,
                          CopyFromTensorBuffer<int>(*token_ids_buffer));
  for (const int token_id : token_ids) {
    if (token_id < 0 || token_id >= vocab_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("Token id ", token_id, " is not in the vocabulary [0, ",
                       vocab_size, ")."));
    }
  }
  return token_ids;
}

// Extracts the optional single token ID from `Decode(inputs, output_logits)`.
// Unlike `ReadPrefillTokenIds` (which requires a non-empty prompt sequence),
// `Decode` callers may omit text inputs (`std::nullopt`)—for example on the
// first decode step right after `Prefill` when consuming cached logits—or pass
// a negative sentinel ID (`std::nullopt`), or pass the single `[1, 1]` token ID
// sampled at the previous step. Supports both host and device `TensorBuffer`s.
absl::StatusOr<std::optional<int>> ReadDecodeTokenId(
    const ExecutorInputs& inputs, int vocab_size) {
  ABSL_RETURN_IF_ERROR(CheckTextOnly(inputs));
  if (!inputs.GetTextDataPtr().ok()) {
    return std::nullopt;
  }
  ABSL_ASSIGN_OR_RETURN(const ::litert::TensorBuffer* token_ids_buffer,
                        inputs.GetTextTokenIdsPtr());
  LITERT_ASSIGN_OR_RETURN(const std::vector<int> token_ids,
                          CopyFromTensorBuffer<int>(*token_ids_buffer));
  if (token_ids.size() > 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Decode takes at most one input token, got ", token_ids.size(), "."));
  }
  if (token_ids.empty() || token_ids[0] < 0) {
    return std::nullopt;
  }
  if (token_ids[0] >= vocab_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("Token id ", token_ids[0],
                     " is not in the vocabulary [0, ", vocab_size, ")."));
  }
  return token_ids[0];
}

// Writes `logits` into `output_logits`, supporting both host-memory and
// device-backed `TensorBuffer`s via `TensorBuffer::Write` lock/unlock sync.
absl::Status WriteLogits(absl::Span<const float> logits,
                         ::litert::TensorBuffer& output_logits) {
  LITERT_ASSIGN_OR_RETURN(const auto tensor_type, output_logits.TensorType());
  if (tensor_type.ElementType() != ElementTypeFor<float>::kType) {
    return absl::InvalidArgumentError(
        "The output logits buffer must have Float32 element type.");
  }
  LITERT_ASSIGN_OR_RETURN(const size_t num_elements,
                          tensor_type.Layout().NumElements());
  if (num_elements < logits.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The output logits hold ", num_elements,
        " values, fewer than the vocabulary size ", logits.size(), "."));
  }
  LITERT_RETURN_IF_ERROR(output_logits.Write<float>(logits));
  return absl::OkStatus();
}

int ArgMaxOf(absl::Span<const float> logits) {
  return static_cast<int>(absl::c_max_element(logits) - logits.begin());
}

// Whether `sampler_params` always pick the token with the largest logit: the
// default (unspecified) sampler, greedy sampling, and top-k / top-p sampling
// of one token or at zero temperature, which LiteRT-LM's samplers clamp to an
// argmax.
bool IsGreedy(const proto::SamplerParameters& sampler_params) {
  switch (sampler_params.type()) {
    case proto::SamplerParameters::TYPE_UNSPECIFIED:
    case proto::SamplerParameters::GREEDY:
      return true;
    case proto::SamplerParameters::TOP_K:
    case proto::SamplerParameters::TOP_P:
      return sampler_params.k() == 1 || sampler_params.temperature() <= 0.0f;
    default:
      return false;
  }
}

bool CanUseDeviceTopK(const proto::SamplerParameters& sampler_params,
                      int max_device_top_k, int vocab_size) {
  if (max_device_top_k <= 0 || IsGreedy(sampler_params) ||
      sampler_params.compute_exact_log_probs()) {
    return false;
  }
  switch (sampler_params.type()) {
    case proto::SamplerParameters::TOP_K:
    case proto::SamplerParameters::TOP_P: {
      const int k = sampler_params.k();
      return k > 1 && k <= max_device_top_k && k < vocab_size;
    }
    default:
      return false;
  }
}

bool SameSampler(const proto::SamplerParameters& a,
                 const proto::SamplerParameters& b) {
  return a.type() == b.type() && a.k() == b.k() && a.p() == b.p() &&
         a.temperature() == b.temperature() &&
         a.compute_exact_log_probs() == b.compute_exact_log_probs();
}

absl::StatusOr<std::string> MapLitertLmModelType(
    const proto::LlmMetadata& llm_metadata) {
  if (!llm_metadata.has_llm_model_type()) {
    return absl::InvalidArgumentError(
        "LiteRT-LM ModelResources is missing llm_model_type metadata.");
  }
  switch (llm_metadata.llm_model_type().model_type_case()) {
    case proto::LlmModelType::kGemma4:
      return "gemma4";
    case proto::LlmModelType::kQwen4:
      return "qwen4";
    default:
      return absl::UnimplementedError(absl::StrCat(
          "Unsupported LiteRT-LM model_type_case (",
          static_cast<int>(llm_metadata.llm_model_type().model_type_case()),
          ") for Tensor API executor; supported .litertlm model types: "
          "Gemma4, Qwen4."));
  }
}

struct TfliteSectionKeepalive {
  std::vector<std::unique_ptr<MemoryMappedFile>> mapped_sections;
  // unique_ptr keeps string storage addresses stable across pushes and SSO.
  std::vector<std::unique_ptr<std::string>> owned_buffers;
};

absl::StatusOr<absl::string_view> MapFileRegion(
    ScopedFile::PlatformFile file, size_t offset, size_t size,
    TfliteSectionKeepalive& keepalive) {
  if (size == 0) {
    return absl::InvalidArgumentError("Cannot map empty file region.");
  }
  if (size > std::numeric_limits<size_t>::max() - offset) {
    return absl::InvalidArgumentError("File region size overflow.");
  }
  // Map read-only to avoid copy-on-write private commit on Windows and skip
  // eager POSIX MADV_WILLNEED readahead over multi-GB weight sections.
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<MemoryMappedFile> mapped,
      MemoryMappedFile::Create(file, offset, size, /*key=*/"",
                               MemoryMappedFile::Access::kRead));
  if (mapped == nullptr || mapped->data() == nullptr ||
      mapped->length() < size) {
    return absl::InternalError(absl::StrCat("Failed to memory-map region [",
                                            offset, ", ", offset + size, ")."));
  }
  const char* ptr = static_cast<const char*>(mapped->data());
  keepalive.mapped_sections.push_back(std::move(mapped));
  return absl::string_view(ptr, size);
}

// A TFLite section of a `.litertlm` and whether it is a span of a read-only
// file mapping (`TfliteModelBuffers::is_file_backed_mmap`) or a heap copy.
struct ExtractedTfliteSection {
  absl::string_view span;
  bool is_file_backed_mmap = false;
};

absl::StatusOr<ExtractedTfliteSection> ExtractTfliteSection(
    ModelResources& model_resources,
    proto::LlmMetadata::TfLiteModelType section_type,
    std::optional<ScopedFile::PlatformFile> platform_file,
    TfliteSectionKeepalive& keepalive) {
  if (platform_file.has_value()) {
    absl::StatusOr<FileRegion> region =
        model_resources.GetTFLiteModelSectionFileRegion(section_type);
    if (region.ok()) {
      ABSL_ASSIGN_OR_RETURN(absl::string_view span,
                            MapFileRegion(*platform_file, region->offset,
                                          region->size, keepalive));
      return ExtractedTfliteSection{.span = span, .is_file_backed_mmap = true};
    }
    if (region.status().code() != absl::StatusCode::kUnimplemented) {
      return region.status();
    }
  }
  ABSL_ASSIGN_OR_RETURN(absl::string_view raw,
                        model_resources.GetTFLiteModelBuffer(section_type));
  if (raw.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Empty TFLite buffer for section ", static_cast<int>(section_type)));
  }
  keepalive.owned_buffers.push_back(std::make_unique<std::string>(raw));
  return ExtractedTfliteSection{.span = *keepalive.owned_buffers.back(),
                                .is_file_backed_mmap = false};
}

absl::StatusOr<tensor_api::TfliteModelBuffers> BuildTfliteModelsFromResources(
    ModelResources& model_resources) {
  auto keepalive = std::make_shared<TfliteSectionKeepalive>();
  tensor_api::TfliteModelBuffers buffers;
  bool all_file_backed_mmap = true;

  std::optional<ScopedFile::PlatformFile> platform_file;
  if (auto scoped_file = model_resources.GetScopedFile();
      scoped_file.ok() && scoped_file->get().IsValid()) {
    platform_file = scoped_file->get().file();
  }

  const auto extract = [&](proto::LlmMetadata::TfLiteModelType section_type,
                           absl::string_view& span) -> absl::Status {
    ABSL_ASSIGN_OR_RETURN(ExtractedTfliteSection section,
                          ExtractTfliteSection(model_resources, section_type,
                                               platform_file, *keepalive));
    span = section.span;
    all_file_backed_mmap = all_file_backed_mmap && section.is_file_backed_mmap;
    return absl::OkStatus();
  };
  const auto extract_weights =
      [&](proto::LlmMetadata::TfLiteModelType section_type,
          absl::string_view& span) -> absl::Status {
    if (!platform_file.has_value()) {
      return absl::OkStatus();
    }
    absl::StatusOr<std::pair<size_t, size_t>> weights_loc =
        model_resources.GetWeightsSectionOffset(section_type);
    if (weights_loc.ok()) {
      if (weights_loc->second < weights_loc->first) {
        return absl::InvalidArgumentError(
            absl::StrCat("Invalid TFLite weights section bounds [",
                         weights_loc->first, ", ", weights_loc->second, ")."));
      }
      const size_t weights_size = weights_loc->second - weights_loc->first;
      if (weights_size > 0) {
        ABSL_ASSIGN_OR_RETURN(span,
                              MapFileRegion(*platform_file, weights_loc->first,
                                            weights_size, *keepalive));
      }
    } else if (weights_loc.status().code() != absl::StatusCode::kNotFound &&
               weights_loc.status().code() !=
                   absl::StatusCode::kUnimplemented) {
      return weights_loc.status();
    }
    return absl::OkStatus();
  };

  ABSL_RETURN_IF_ERROR(extract(proto::LlmMetadata::TF_LITE_PREFILL_DECODE,
                               buffers.prefill_decode));
  ABSL_RETURN_IF_ERROR(
      extract_weights(proto::LlmMetadata::TF_LITE_PREFILL_DECODE,
                      buffers.prefill_decode_weights));
  if (model_resources.HasTFLiteModel(proto::LlmMetadata::TF_LITE_EMBEDDER)) {
    ABSL_RETURN_IF_ERROR(
        extract(proto::LlmMetadata::TF_LITE_EMBEDDER, buffers.embedder));
    ABSL_RETURN_IF_ERROR(extract_weights(proto::LlmMetadata::TF_LITE_EMBEDDER,
                                         buffers.embedder_weights));
  }
  if (model_resources.HasTFLiteModel(
          proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER)) {
    ABSL_RETURN_IF_ERROR(extract(proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER,
                                 buffers.per_layer_embedder));
    ABSL_RETURN_IF_ERROR(
        extract_weights(proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER,
                        buffers.per_layer_embedder_weights));
  }

  buffers.keepalive = std::move(keepalive);
  buffers.is_file_backed_mmap = all_file_backed_mmap;
  return buffers;
}

}  // namespace

absl::StatusOr<std::unique_ptr<TensorApiLlmExecutor>>
TensorApiLlmExecutor::Create(
    LlmExecutorSettings executor_settings,
    std::unique_ptr<tensor_api::TensorApiDecoder> decoder) {
  if (decoder == nullptr) {
    return absl::InvalidArgumentError("TensorApiLlmExecutor needs a decoder.");
  }
  if (decoder->position() != 0) {
    return absl::InvalidArgumentError(
        "TensorApiLlmExecutor needs a decoder that holds no tokens.");
  }
  const tensor_api::DecoderInfo& info = decoder->info();
  const int max_num_tokens =
      static_cast<int>(executor_settings.GetMaxNumTokens());
  if (max_num_tokens == 0) {
    executor_settings.SetMaxNumTokens(info.max_seq_len);
  } else if (max_num_tokens > info.max_seq_len) {
    return absl::InvalidArgumentError(
        absl::StrCat("The executor settings need ", max_num_tokens,
                     " tokens, but the decoder holds ", info.max_seq_len, "."));
  }
  LITERT_ASSIGN_OR_RETURN(::litert::TensorBuffer output_logits_buffer,
                          CreateTensorBuffer<float>({1, 1, info.vocab_size}));
  LITERT_ASSIGN_OR_RETURN(::litert::TensorBuffer sampled_ids_buffer,
                          CreateTensorBuffer<int>({1, 1}));
  return absl::WrapUnique(new TensorApiLlmExecutor(
      std::move(executor_settings), std::move(decoder),
      std::move(output_logits_buffer), std::move(sampled_ids_buffer)));
}

absl::StatusOr<std::unique_ptr<LlmExecutor>>
TensorApiLlmExecutor::CreateFromModelResources(
    const LlmExecutorSettings& executor_settings,
    ModelResources& model_resources, tensor_api::DecoderHardware hardware) {
  std::string model_dir;
  std::string gguf_path;
  std::string model_type;
  std::string model_source;
  bool is_litertlm = false;
  if (auto* hf_resources =
          dynamic_cast<ModelResourcesHfDir*>(&model_resources)) {
    model_dir = std::string(hf_resources->model_dir());
    model_type = std::string(hf_resources->model_type());
    model_source = model_dir;
    if (absl::StatusOr<const proto::LlmMetadata*> meta =
            hf_resources->GetLlmMetadata();
        meta.ok() && *meta != nullptr && (*meta)->has_jinja_prompt_template()) {
      TensorApiModelResources::WarnIfChatTemplateUnsupported(
          model_dir, (*meta)->jinja_prompt_template());
    }
    if (model_type.empty()) {
      ABSL_ASSIGN_OR_RETURN(model_type,
                            tensor_api::ReadModelType(model_source));
    }
  } else if (auto* gguf_resources =
                 dynamic_cast<TensorApiModelResources*>(&model_resources)) {
    gguf_path = std::string(gguf_resources->gguf_path());
    model_type = std::string(gguf_resources->model_type());
    model_source = gguf_path;
    if (model_type.empty()) {
      ABSL_ASSIGN_OR_RETURN(model_type,
                            tensor_api::ReadModelType(model_source));
    }
  } else {
    is_litertlm = true;
    if (dynamic_cast<const ModelResourcesTask*>(&model_resources) != nullptr) {
      return absl::InvalidArgumentError(
          "The Tensor API backends do not support .task bundles "
          "(ModelResourcesTask); pass a Hugging Face directory, .gguf, or "
          ".litertlm model instead.");
    }
    if (!model_resources.HasTFLiteModel(
            proto::LlmMetadata::TF_LITE_PREFILL_DECODE)) {
      return absl::InvalidArgumentError(
          "The Tensor API backends run Hugging Face checkpoint directories "
          "(ModelResourcesHfDir), standalone .gguf files "
          "(TensorApiModelResources), or .litertlm bundles containing "
          "tf_lite_prefill_decode whose model_type has a registered "
          "Tensor API decoder.");
    }
    ABSL_ASSIGN_OR_RETURN(const proto::LlmMetadata* llm_metadata,
                          model_resources.GetLlmMetadata());
    if (llm_metadata == nullptr) {
      return absl::InvalidArgumentError(
          "LiteRT-LM ModelResources returned null LlmMetadata.");
    }
    ABSL_ASSIGN_OR_RETURN(model_type, MapLitertLmModelType(*llm_metadata));
    if (auto path = executor_settings.GetModelAssets().GetPath();
        path.ok() && !path->empty()) {
      model_source = std::string(*path);
    } else {
      model_source = "<litertlm>";
    }
  }
  const tensor_api::DecoderRegistry& registry =
      tensor_api::DecoderRegistry::Instance();
  if (!registry.IsRegistered(model_type)) {
    return absl::NotFoundError(
        absl::StrCat("No Tensor API decoder is registered for model_type '",
                     model_type, "' of ", model_source, "; registered: [",
                     absl::StrJoin(registry.ModelTypes(), ", "), "]"));
  }

  tensor_api::DecoderOptions options;
  options.model_dir = model_dir;
  options.gguf_path = gguf_path;
  if (is_litertlm) {
    ABSL_ASSIGN_OR_RETURN(options.tflite_models,
                          BuildTfliteModelsFromResources(model_resources));
  }
  options.hardware = hardware;
  const int max_num_tokens =
      static_cast<int>(executor_settings.GetMaxNumTokens());
  options.max_seq_len =
      max_num_tokens > 0 ? max_num_tokens : kDefaultMaxNumTokens;
  if (const auto& adv = executor_settings.GetAdvancedSettings();
      adv.has_value() && !adv->prefill_batch_sizes.empty()) {
    constexpr int kMaxBucket = 1024;
    // `prefill_batch_sizes` is sorted, so capped duplicates are adjacent.
    for (const int batch_size : adv->prefill_batch_sizes) {
      if (batch_size <= 0 || batch_size > options.max_seq_len) continue;
      const int bucket = std::min(batch_size, kMaxBucket);
      if (options.prefill_buckets.empty() ||
          options.prefill_buckets.back() != bucket) {
        options.prefill_buckets.push_back(bucket);
      }
    }
  }
  // LiteRT-LM tokenizes; the decoder does not need its own tokenizer.
  options.load_tokenizer = false;
  bool has_explicit_threads = false;
  bool has_explicit_decode_threads = false;
  if (const absl::StatusOr<const CpuConfig> cpu_config =
          executor_settings.GetBackendConfig<CpuConfig>();
      cpu_config.ok()) {
    if (cpu_config->number_of_threads > 0) {
      options.num_threads = static_cast<int>(cpu_config->number_of_threads);
      has_explicit_threads = true;
    }
    if (hardware == tensor_api::DecoderHardware::kCpu &&
        cpu_config->enable_ynnpack.is_on()) {
      options.use_ynnpack = true;
    }
  }
  if (const absl::StatusOr<const CustomBackendConfig> custom_config =
          executor_settings.GetBackendConfig<CustomBackendConfig>();
      custom_config.ok()) {
    const CustomBackendConfig& custom_cfg = *custom_config;
    const absl::string_view prefix =
        hardware == tensor_api::DecoderHardware::kGpu ? "tensor_api_gpu."
                                                      : "tensor_api_cpu.";
    const auto get_opt =
        [&](absl::string_view key) -> std::optional<absl::string_view> {
      if (auto v = custom_cfg.GetOption(key); v.has_value()) return v;
      return custom_cfg.GetOption(absl::StrCat(prefix, key));
    };
    if (const auto v = get_opt("num_threads"); v.has_value()) {
      int parsed = 0;
      if (!absl::SimpleAtoi(*v, &parsed) || parsed <= 0) {
        return absl::InvalidArgumentError(
            absl::StrCat("Invalid Tensor API num_threads option: '", *v, "'"));
      }
      options.num_threads = parsed;
      has_explicit_threads = true;
    }
    if (const auto v = get_opt("decode_threads"); v.has_value()) {
      int parsed = 0;
      if (!absl::SimpleAtoi(*v, &parsed) || parsed < 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Invalid Tensor API decode_threads option: '", *v, "'"));
      }
      options.decode_num_threads = parsed;
      has_explicit_decode_threads = true;
    }
    if (const auto v = get_opt("enable_ynnpack"); v.has_value()) {
      ABSL_ASSIGN_OR_RETURN(const YnnpackMode mode, ParseYnnpackMode(*v));
      options.use_ynnpack =
          hardware == tensor_api::DecoderHardware::kCpu && mode.is_on();
    }
    if (const auto v = get_opt("gpu_api"); v.has_value()) {
      if (*v == "webgpu") {
        options.gpu_api = tensor_api::DecoderGpuApi::kWebGpu;
      } else if (*v == "native" || *v == kNativeGpuApiName) {
        options.gpu_api = tensor_api::DecoderGpuApi::kNative;
      } else if (*v == "auto") {
        options.gpu_api = tensor_api::DecoderGpuApi::kAuto;
      } else if (*v == "opencl" || *v == "metal") {
        // The other platforms' native API: don't silently run this one's.
        return absl::InvalidArgumentError(
            absl::StrCat("Tensor API gpu_api '", *v,
                         "' is not available on this platform; "
                         "use 'native' (",
                         kNativeGpuApiName, "), 'webgpu' or 'auto'"));
      } else {
        return absl::InvalidArgumentError(
            absl::StrCat("Invalid Tensor API gpu_api option: '", *v, "'"));
      }
    }
    if (const auto v = get_opt("weights"); v.has_value()) {
      ABSL_ASSIGN_OR_RETURN(options.weight_quantization,
                            ParseWeightQuantizationOption("weights", *v));
    }
    if (const auto v = get_opt("head_weights"); v.has_value()) {
      ABSL_ASSIGN_OR_RETURN(options.head_weight_quantization,
                            ParseWeightQuantizationOption("head_weights", *v));
    }
    if (const auto v = get_opt("ple_weights"); v.has_value()) {
      ABSL_ASSIGN_OR_RETURN(options.ple_weight_quantization,
                            ParseWeightQuantizationOption("ple_weights", *v));
    }
    if (const auto v = get_opt("q4_block_size"); v.has_value()) {
      ABSL_ASSIGN_OR_RETURN(
          options.q4_block_size,
          ParseQ4BlockSizeOption("q4_block_size", *v, /*allow_zero=*/false));
    }
    if (const auto v = get_opt("moe_q4_block_size"); v.has_value()) {
      ABSL_ASSIGN_OR_RETURN(options.moe_q4_block_size,
                            ParseQ4BlockSizeOption("moe_q4_block_size", *v,
                                                   /*allow_zero=*/true));
    }
  }
  if (is_litertlm &&
      (options.weight_quantization != tensor_api::WeightQuantization::kNone ||
       options.head_weight_quantization.has_value() ||
       options.ple_weight_quantization.has_value() ||
       options.q4_block_size != 0 || options.moe_q4_block_size != 0)) {
    ABSL_LOG(WARNING) << "Ignoring weight quantization custom options for "
                         ".litertlm native QAT model.";
    options.weight_quantization = tensor_api::WeightQuantization::kNone;
    options.head_weight_quantization.reset();
    options.ple_weight_quantization.reset();
    options.q4_block_size = 0;
    options.moe_q4_block_size = 0;
  }
  if (!has_explicit_threads && hardware == tensor_api::DecoderHardware::kCpu) {
    options.num_threads =
        options.use_ynnpack
            ? tensor_api::DefaultCpuThreads()
            : tensor_api::DefaultCpuPrefillThreads(options.weight_quantization);
  }
  if (!has_explicit_decode_threads &&
      hardware == tensor_api::DecoderHardware::kCpu && !options.use_ynnpack) {
    const int default_decode = tensor_api::DefaultCpuDecodeThreads(
        options.num_threads, options.weight_quantization);
    if (!has_explicit_threads || default_decode <= options.num_threads) {
      options.decode_num_threads = default_decode;
    }
  }
  std::string quant_suffix;
  if (is_litertlm) {
    quant_suffix = ".qat";
  } else {
    // Not empty: on a cache miss `GetWeightCacheFile` deletes the files of
    // this model ending with the suffix, i.e. those of every scheme for a
    // bare ".xnwc" / ".mdwc".
    quant_suffix =
        absl::StrCat(".", WeightQuantizationTag(options.weight_quantization));
    if (options.head_weight_quantization.has_value()) {
      absl::StrAppend(&quant_suffix, "_h",
                      WeightQuantizationTag(*options.head_weight_quantization));
    }
    if (options.ple_weight_quantization.has_value()) {
      absl::StrAppend(&quant_suffix, "_p",
                      WeightQuantizationTag(*options.ple_weight_quantization));
    }
    if (options.q4_block_size != 0) {
      absl::StrAppend(&quant_suffix, "_b", options.q4_block_size);
    }
    if (options.moe_q4_block_size != 0) {
      absl::StrAppend(&quant_suffix, "_mb", options.moe_q4_block_size);
    }
  }
  std::string token_source_path = !gguf_path.empty() ? gguf_path : model_dir;
  if (token_source_path.empty() && is_litertlm) {
    if (auto asset_path = executor_settings.GetModelAssets().GetPath();
        asset_path.ok() && !asset_path->empty()) {
      token_source_path = std::string(*asset_path);
    }
  }
  if (!token_source_path.empty()) {
    // `<mtime>_<size>` of the model file or directory fingerprint, so that a
    // changed checkpoint misses its weight cache. On stat/scan errors, leave
    // the token empty so backends fall back to weight content hashing.
    const absl::StatusOr<std::string> file_identifier =
        !model_dir.empty() ? GetDirectoryCacheIdentifier(token_source_path)
                           : GetFileCacheIdentifier(token_source_path);
    if (file_identifier.ok()) {
      options.weight_cache_model_token =
          absl::StrCat(token_source_path, "|file=", *file_identifier,
                       "|weights=", quant_suffix,
                       "|tied_head=", options.quantize_tied_head ? 1 : 0);
    }
  }
  if (is_litertlm && options.weight_cache_model_token.empty()) {
    options.weight_cache_model_token = absl::StrCat(
        "litertlm|pd=", options.tflite_models.prefill_decode.size(),
        "|emb=", options.tflite_models.embedder.size(),
        "|ple=", options.tflite_models.per_layer_embedder.size(),
        "|weights=", options.tflite_models.prefill_decode_weights.size());
    if (!options.tflite_models.embedder_weights.empty()) {
      absl::StrAppend(&options.weight_cache_model_token, "|emb_weights=",
                      options.tflite_models.embedder_weights.size());
    }
    if (!options.tflite_models.per_layer_embedder_weights.empty()) {
      absl::StrAppend(&options.weight_cache_model_token, "|ple_weights=",
                      options.tflite_models.per_layer_embedder_weights.size());
    }
    absl::StrAppend(&options.weight_cache_model_token,
                    "|scheme=", quant_suffix);
  }
  // Fake weights: deterministic synthetic weights for the config.json, for
  // tests and benchmarks without a checkpoint.
  options.synthetic_weights =
      !is_litertlm && executor_settings.GetModelAssets().fake_weights_mode() !=
                          FakeWeightsMode::FAKE_WEIGHTS_NONE;
  // Synthetic weights must neither load, overwrite nor clean up (a cache miss
  // deletes stale caches) the checkpoint's weight and program caches.
  if (!options.synthetic_weights &&
      hardware == tensor_api::DecoderHardware::kCpu && !options.use_ynnpack) {
    if (auto cache_file = executor_settings.GetWeightCacheFile(
            absl::StrCat(quant_suffix, ".xnwc"), /*check_and_clean=*/true);
        cache_file.ok()) {
      if (const auto* path = std::get_if<std::string>(&*cache_file);
          path != nullptr && !path->empty()) {
        options.weight_cache_path = *path;
      }
    }
  } else if (!options.synthetic_weights &&
             hardware == tensor_api::DecoderHardware::kGpu) {
    const char* const gpu_api_env = std::getenv("LRT_GPU_API");
    const bool webgpu = options.gpu_api == tensor_api::DecoderGpuApi::kWebGpu ||
                        (options.gpu_api == tensor_api::DecoderGpuApi::kAuto &&
                         gpu_api_env != nullptr &&
                         absl::EqualsIgnoreCase(gpu_api_env, "webgpu"));
    // Separate weight caches per GPU API, so that switching between OpenCL and
    // WebGPU doesn't rebuild the (multi-GB) cache every time. Not ending in
    // ".mdwc", so the stale-cache cleanup of one never deletes the other.
    if (auto cache_file = executor_settings.GetWeightCacheFile(
            absl::StrCat(quant_suffix, webgpu ? ".wgpumdwc" : ".mdwc"),
            /*check_and_clean=*/true);
        cache_file.ok()) {
      if (const auto* path = std::get_if<std::string>(&*cache_file);
          path != nullptr && !path->empty()) {
        options.weight_cache_path = *path;
      }
    }
    // OpenCL program binaries, or the Dawn pipeline cache on WebGPU.
    if (auto prog_file = executor_settings.GetProgramCacheFile(
            webgpu ? ".wgpucache" : ".clcache", /*check_and_clean=*/true);
        prog_file.ok()) {
      if (const auto* path = std::get_if<std::string>(&*prog_file);
          path != nullptr && !path->empty()) {
        options.program_cache_path = *path;
      }
    }
  }
  if (hardware == tensor_api::DecoderHardware::kGpu) {
    const auto& adv = executor_settings.GetAdvancedSettings();
    options.convert_weights_on_gpu =
        adv.has_value() ? adv->convert_weights_on_gpu : true;
  }
  if (executor_settings.GetActivationDataType().has_value()) {
    options.use_fp16 = *executor_settings.GetActivationDataType() !=
                       ActivationDataType::FLOAT32;
  }

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<tensor_api::TensorApiDecoder> decoder,
                        registry.Create(model_type, options));
  ABSL_RETURN_IF_ERROR(decoder->Warmup());
  const tensor_api::DecoderInfo& info = decoder->info();
  ABSL_LOG(INFO) << "Tensor API executor: " << info.model_name << " ("
                 << info.model_type << ") on " << info.backend_name
                 << ", num_threads=" << options.num_threads
                 << ", decode_threads=" << options.decode_num_threads
                 << ", max_seq_len=" << info.max_seq_len
                 << ", prefill buckets ["
                 << absl::StrJoin(info.prefill_buckets, ", ") << "], "
                 << (info.supports_truncate ? "truncates" : "re-prefills")
                 << " on rewinds.";

  LlmExecutorSettings settings = executor_settings;
  settings.SetMaxNumTokens(options.max_seq_len);
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<TensorApiLlmExecutor> executor,
                        Create(std::move(settings), std::move(decoder)));
  return std::unique_ptr<LlmExecutor>(std::move(executor));
}

TensorApiLlmExecutor::TensorApiLlmExecutor(
    LlmExecutorSettings executor_settings,
    std::unique_ptr<tensor_api::TensorApiDecoder> decoder,
    ::litert::TensorBuffer output_logits_buffer,
    ::litert::TensorBuffer sampled_ids_buffer)
    : executor_settings_(std::move(executor_settings)),
      decoder_(std::move(decoder)),
      active_context_(std::make_unique<TensorApiProcessedContext>()),
      output_logits_buffer_(std::move(output_logits_buffer)),
      sampled_ids_buffer_(std::move(sampled_ids_buffer)) {}

absl::Status TensorApiLlmExecutor::Prefill(const ExecutorInputs& inputs) {
  return Prefill(inputs, ExecutorPrefillParams());
}

absl::Status TensorApiLlmExecutor::Prefill(
    const ExecutorInputs& inputs, const ExecutorPrefillParams& params) {
  if (const std::atomic_bool* cancel = params.GetCancelFlag();
      cancel != nullptr && cancel->load(std::memory_order_acquire)) {
    return absl::CancelledError("Prefill was cancelled.");
  }
  ABSL_ASSIGN_OR_RETURN(
      const std::vector<int> tokens,
      ReadPrefillTokenIds(inputs, decoder_->info().vocab_size));
  if (tokens.empty()) {
    return absl::InvalidArgumentError("Prefill needs at least one token.");
  }
  // `ExecutorPrefillParams::GetCurrentStep()` defaults to -1 when unset.
  // Callers such as `ResourceManager` pass a non-negative start step here
  // (without calling `SetCurrentStep` separately) after stripping a shared
  // token prefix from `inputs`, so apply that target step before resolving
  // `ActiveContextTokens()`.
  if (params.GetCurrentStep() >= 0) {
    ABSL_RETURN_IF_ERROR(SetCurrentStep(params.GetCurrentStep()));
  }
  ABSL_ASSIGN_OR_RETURN(const std::vector<int> context_tokens,
                        ActiveContextTokens());
  ABSL_VLOG(1) << "Prefill of " << tokens.size() << " tokens after "
               << context_tokens.size() << ".";
  std::optional<int> next_token;
  std::optional<tensor_api::TopKLogits> top_k;
  std::vector<float> logits;
  if (runtime_config_.sampler_params.has_value() &&
      IsGreedy(*runtime_config_.sampler_params)) {
    ABSL_ASSIGN_OR_RETURN(next_token,
                          AppendNextTokenToDecoder(context_tokens, tokens));
  } else if (runtime_config_.sampler_params.has_value() &&
             CanUseDeviceTopK(*runtime_config_.sampler_params,
                              decoder_->MaxDeviceTopK(),
                              decoder_->info().vocab_size)) {
    ABSL_ASSIGN_OR_RETURN(
        top_k, AppendTopKToDecoder(context_tokens, tokens,
                                   runtime_config_.sampler_params->k()));
  } else {
    ABSL_ASSIGN_OR_RETURN(logits, AppendToDecoder(context_tokens, tokens));
  }

  ProcessedTokens& processed_tokens = active_context_->processed_tokens();
  processed_tokens.AddProcessedTokens(tokens);
  if (next_token.has_value()) {
    active_context_->SetCachedNextToken(*next_token);
  } else if (top_k.has_value()) {
    active_context_->SetCachedTopK(std::move(*top_k));
  } else {
    active_context_->SetCachedLogits(std::move(logits));
  }
  runtime_state_.current_step = processed_tokens.TokenCount();
  runtime_state_.ran_decode = false;
  return absl::OkStatus();
}

absl::StatusOr<TensorApiLlmExecutor::DecodeStep>
TensorApiLlmExecutor::PlanDecodeStep(std::optional<int> input_token) {
  DecodeStep step;
  ABSL_ASSIGN_OR_RETURN(step.context_tokens, ActiveContextTokens());
  const int num_processed = static_cast<int>(step.context_tokens.size());
  if (runtime_state_.current_step == num_processed + 1) {
    // Case 1 (continuing external `DecodeLogits`): The previous external
    // decode step returned logits for `context_tokens.back()` and advanced
    // `current_step` to `num_processed + 1` while waiting for the caller's
    // sampled `input_token`.
    if (!input_token.has_value()) {
      return absl::FailedPreconditionError(
          "Decode needs the token sampled at the previous step.");
    }
    step.token_to_append = *input_token;
  } else if (num_processed > 0 && active_context_->has_unrun_decoded_token()) {
    // Case 2 (continuing after internal `Decode`): The previous `Decode` step
    // appended its sampled token to `processed_tokens`
    // (`context_tokens.back()`) and set `current_step = num_processed` without
    // running its forward pass yet. Run that token now (or replace it if an
    // external caller explicitly passes a different `input_token`).
    const int unrun_token = step.context_tokens.back();
    step.context_tokens.pop_back();
    if (!input_token.has_value() || *input_token == unrun_token) {
      step.token_to_append = unrun_token;
      step.already_in_processed_tokens = true;
    } else {
      step.token_to_append = *input_token;
      step.replaces_last_token = true;
    }
  } else if (num_processed > 0 &&
             (active_context_->has_cached_logits() ||
              active_context_->cached_next_token().has_value() ||
              active_context_->cached_top_k().has_value()) &&
             (!input_token.has_value() ||
              *input_token == step.context_tokens.back())) {
    // Case 3 (first decode right after `Prefill`): `Prefill` already ran the
    // prompt (`current_step == num_processed`) and cached the logits (or
    // on-device greedy next token) after `context_tokens.back()`. `Decode`
    // omits `input_token` and external sampler loops pass
    // `last_prefill_token_id` in `inputs`; reuse that cached post-prefill
    // output (`step.token_to_append = std::nullopt`) without re-running the
    // decoder.
  } else {
    // Case 4 (cold decode without `Prefill`, decode after `SetCurrentStep`
    // rewound and cleared cached logits, or caller overriding the last prompt
    // token with a different `input_token`): run a 1-token forward pass for
    // `input_token` (or re-evaluate `context_tokens.back()` if `input_token`
    // was omitted after a rewind), replacing the last processed token when
    // `num_processed > 0`.
    if (!input_token.has_value() && num_processed == 0) {
      return absl::FailedPreconditionError(
          "Decode needs an input token or a preceding Prefill.");
    }
    step.token_to_append =
        input_token.has_value() ? *input_token : step.context_tokens.back();
    if (num_processed > 0) {
      step.context_tokens.pop_back();
      step.replaces_last_token = true;
    }
  }
  return step;
}

absl::Status TensorApiLlmExecutor::RunDecodeStep(
    const DecodeStep& step, ::litert::TensorBuffer& output_logits) {
  if (!step.token_to_append.has_value()) {
    if (active_context_->has_cached_logits()) {
      return WriteLogits(active_context_->cached_logits(), output_logits);
    }
    // `Prefill` cached only the greedy argmax token on device, so recompute the
    // logits of the last context token when the caller requests full logits.
    // Note: because `ConstrainedDecoder` is supplied per-step in
    // `ExecutorDecodeParams` (not visible in `RuntimeConfig` during `Prefill`),
    // a greedy session that passes a `ConstrainedDecoder` to `Decode` enters
    // this fallback on the first decode step. On hybrid recurrent or short-conv
    // decoders where `supports_truncate == false` (e.g., Qwen 3.5 Gated
    // DeltaNet, LFM2), `PrepareDecoder()` rewinds `keep` to 0 and re-prefills
    // the full prompt.
    if (step.context_tokens.empty()) {
      return absl::FailedPreconditionError(
          "Decode needs a preceding Prefill with at least one token.");
    }
    const absl::Span<const int> all_tokens = step.context_tokens;
    ABSL_ASSIGN_OR_RETURN(
        const std::vector<float> logits,
        AppendToDecoder(all_tokens.first(all_tokens.size() - 1),
                        all_tokens.last(1)));
    return WriteLogits(logits, output_logits);
  }
  ABSL_ASSIGN_OR_RETURN(
      const std::vector<float> logits,
      AppendToDecoder(step.context_tokens,
                      absl::MakeConstSpan(&*step.token_to_append, 1)));
  return WriteLogits(logits, output_logits);
}

absl::Status TensorApiLlmExecutor::CommitDecodeStep(
    const DecodeStep& step, std::optional<int> sampled_token) {
  ProcessedTokens& processed_tokens = active_context_->processed_tokens();
  if (step.replaces_last_token) {
    ABSL_RETURN_IF_ERROR(processed_tokens.RollBackToStep(
        static_cast<int>(step.context_tokens.size())));
  }
  if (step.token_to_append.has_value() && !step.already_in_processed_tokens) {
    processed_tokens.AddProcessedTokens({*step.token_to_append});
  }
  active_context_->ClearCachedLogits();
  if (sampled_token.has_value()) {
    processed_tokens.AddProcessedTokens({*sampled_token});
    active_context_->set_has_unrun_decoded_token(true);
    runtime_state_.current_step = processed_tokens.TokenCount();
  } else {
    active_context_->set_has_unrun_decoded_token(false);
    runtime_state_.current_step = processed_tokens.TokenCount() + 1;
  }
  runtime_state_.ran_decode = true;
  return absl::OkStatus();
}

absl::StatusOr<std::vector<std::vector<int>>> TensorApiLlmExecutor::Decode(
    const ExecutorDecodeParams& decode_params) {
  if (const std::atomic<bool>* cancelled = decode_params.GetCancelled();
      cancelled != nullptr && cancelled->load(std::memory_order_acquire)) {
    return absl::CancelledError("Decode was cancelled.");
  }
  const proto::SamplerParameters sampler_params =
      runtime_config_.sampler_params.value_or(proto::SamplerParameters());
  RandomState* random_state = decode_params.GetRandomState();
  if (random_state == nullptr && !IsGreedy(sampler_params)) {
    return absl::FailedPreconditionError(
        "Sampling that isn't greedy needs the session's random state "
        "(`ExecutorDecodeParams::SetRandomState`).");
  }
  ABSL_ASSIGN_OR_RETURN(const DecodeStep step,
                        PlanDecodeStep(/*input_token=*/std::nullopt));
  ConstrainedDecoder* constrained_decoder =
      decode_params.GetConstrainedDecoder();

  int token = 0;
  if (constrained_decoder == nullptr && IsGreedy(sampler_params)) {
    // Picks the token without copying the logits off the device.
    if (step.token_to_append.has_value()) {
      ABSL_ASSIGN_OR_RETURN(
          token, AppendNextTokenToDecoder(
                     step.context_tokens,
                     absl::MakeConstSpan(&*step.token_to_append, 1)));
    } else if (active_context_->cached_next_token().has_value()) {
      token = *active_context_->cached_next_token();
    } else if (active_context_->cached_top_k().has_value() &&
               !active_context_->cached_top_k()->tokens.empty()) {
      token = active_context_->cached_top_k()->tokens[0];
    } else {
      token = ArgMaxOf(active_context_->cached_logits());
    }
  } else if (constrained_decoder == nullptr &&
             CanUseDeviceTopK(sampler_params, decoder_->MaxDeviceTopK(),
                              decoder_->info().vocab_size)) {
    // Runs top-k reduction on device and samples from the k candidates on CPU,
    // avoiding a full vocab-size GPU->CPU logits transfer and CPU sort.
    const int k = sampler_params.k();
    tensor_api::TopKLogits top_k;
    if (step.token_to_append.has_value()) {
      ABSL_ASSIGN_OR_RETURN(
          top_k, AppendTopKToDecoder(
                     step.context_tokens,
                     absl::MakeConstSpan(&*step.token_to_append, 1), k));
    } else if (active_context_->cached_top_k().has_value() &&
               static_cast<int>(
                   active_context_->cached_top_k()->tokens.size()) >= k) {
      top_k = *active_context_->cached_top_k();
    } else if (active_context_->has_cached_logits()) {
      top_k =
          tensor_api::ExtractTopKLogits(active_context_->cached_logits(), k);
    } else {
      if (step.context_tokens.empty()) {
        return absl::FailedPreconditionError(
            "Decode needs a preceding Prefill with at least one token.");
      }
      const absl::Span<const int> all_tokens = step.context_tokens;
      ABSL_ASSIGN_OR_RETURN(
          top_k, AppendTopKToDecoder(all_tokens.first(all_tokens.size() - 1),
                                     all_tokens.last(1), k));
    }
    ABSL_ASSIGN_OR_RETURN(token,
                          SampleFromTopK(top_k, sampler_params, random_state));
  } else {
    ABSL_RETURN_IF_ERROR(RunDecodeStep(step, output_logits_buffer_));
    if (constrained_decoder != nullptr) {
      // As in the LiteRT compiled-model executor: the constraint follows the
      // decoded tokens, not the prompt.
      if (runtime_state_.ran_decode && step.token_to_append.has_value()) {
        int decoded_token = *step.token_to_append;
        ABSL_RETURN_IF_ERROR(constrained_decoder->UpdateState(
            absl::MakeSpan(&decoded_token, 1)));
      }
      ABSL_RETURN_IF_ERROR(
          constrained_decoder->ProcessLogits(output_logits_buffer_));
    }
    ABSL_ASSIGN_OR_RETURN(token,
                          SampleFromLogits(sampler_params, random_state));
  }
  ABSL_RETURN_IF_ERROR(CommitDecodeStep(step, token));
  return std::vector<std::vector<int>>{{token}};
}

absl::Status TensorApiLlmExecutor::Decode(
    const ExecutorInputs& inputs, ::litert::TensorBuffer& output_logits) {
  ABSL_ASSIGN_OR_RETURN(const std::optional<int> input_token,
                        ReadDecodeTokenId(inputs, decoder_->info().vocab_size));
  ABSL_ASSIGN_OR_RETURN(const DecodeStep step, PlanDecodeStep(input_token));
  ABSL_RETURN_IF_ERROR(RunDecodeStep(step, output_logits));
  return CommitDecodeStep(step, /*sampled_token=*/std::nullopt);
}

absl::StatusOr<int> TensorApiLlmExecutor::SampleFromLogits(
    const proto::SamplerParameters& sampler_params,
    RandomState* absl_nullable random_state) {
  if (IsGreedy(sampler_params)) {
    LITERT_ASSIGN_OR_RETURN(
        const absl::Span<float> logits,
        ReferTensorBufferAsSpan<float>(output_logits_buffer_));
    return ArgMaxOf(logits);
  }
  // LiteRT-LM's CPU sampler implements top-p after top-k; normalizing lowers
  // `TOP_K` to `TOP_P` with `p = 1`.
  const proto::SamplerParameters cpu_sampler_params =
      NormalizeSamplerParams(sampler_params);
  if (sampler_ == nullptr ||
      !SameSampler(sampler_params_, cpu_sampler_params)) {
    ABSL_ASSIGN_OR_RETURN(
        sampler_,
        CreateSampler(Backend::CPU, /*batch_size=*/1, cpu_sampler_params,
                      /*env=*/std::nullopt, /*sequence_size=*/1,
                      decoder_->info().vocab_size));
    sampler_params_ = cpu_sampler_params;
  }
  if (sampler_ == nullptr) {
    return absl::InternalError("No CPU sampler for the sampler parameters.");
  }
  float uniform;
  ABSL_RETURN_IF_ERROR(DrawSamplingUniforms(
      cpu_sampler_params,
      random_state != nullptr ? &random_state->sampling : nullptr,
      absl::MakeSpan(&uniform, 1)));
  ABSL_RETURN_IF_ERROR(
      sampler_->UpdateConfig(cpu_sampler_params, /*batch_size=*/1));
  ABSL_RETURN_IF_ERROR(sampler_->SampleToIdAndScoreBuffer(
      output_logits_buffer_, sampled_ids_buffer_, /*scores_tensor=*/nullptr,
      absl::MakeConstSpan(&uniform, 1)));
  LITERT_ASSIGN_OR_RETURN(const absl::Span<int> sampled_ids,
                          ReferTensorBufferAsSpan<int>(sampled_ids_buffer_));
  const int token = sampled_ids[0];
  if (token < 0 || token >= decoder_->info().vocab_size) {
    return absl::InternalError(
        absl::StrCat("The sampler returned token ", token,
                     ", which is not in the vocabulary."));
  }
  return token;
}

absl::StatusOr<int> TensorApiLlmExecutor::SampleFromTopK(
    const tensor_api::TopKLogits& top_k,
    const proto::SamplerParameters& sampler_params,
    RandomState* absl_nullable random_state) {
  if (top_k.logits.empty() || top_k.logits.size() != top_k.tokens.size()) {
    return absl::InternalError("Invalid top-k logits returned by decoder.");
  }
  const proto::SamplerParameters cpu_sampler_params =
      NormalizeSamplerParams(sampler_params);
  // Rejects NaN / out-of-range `p` and NaN / infinite temperatures, as the
  // CPU samplers do through `TopPSampler::Create`.
  ABSL_RETURN_IF_ERROR(ValidateTopPSamplingParams(
      cpu_sampler_params.type(), cpu_sampler_params.k(), cpu_sampler_params.p(),
      cpu_sampler_params.temperature()));
  const int k = std::min<int>(cpu_sampler_params.k(),
                              static_cast<int>(top_k.logits.size()));
  float uniform = 0.0f;
  ABSL_RETURN_IF_ERROR(DrawSamplingUniforms(
      cpu_sampler_params,
      random_state != nullptr ? &random_state->sampling : nullptr,
      absl::MakeSpan(&uniform, 1)));
  std::vector<std::vector<float>> sampled_scores;
  ABSL_ASSIGN_OR_RETURN(
      const std::vector<std::vector<int>> sampled_indices,
      TopKTopPSampling(absl::MakeConstSpan(top_k.logits).first(k), k,
                       cpu_sampler_params.p(), cpu_sampler_params.temperature(),
                       absl::MakeConstSpan(&uniform, 1), /*batch_size=*/1,
                       /*sequence_size=*/1, sampled_scores));
  const int idx = sampled_indices[0][0];
  if (idx < 0 || idx >= k) {
    return absl::InternalError(
        absl::StrCat("Top-k sampler returned out-of-range index ", idx, "."));
  }
  const int token = top_k.tokens[idx];
  if (token < 0 || token >= decoder_->info().vocab_size) {
    return absl::InternalError(
        absl::StrCat("The sampler returned token ", token,
                     ", which is not in the vocabulary."));
  }
  return token;
}

absl::StatusOr<::litert::TensorBuffer> TensorApiLlmExecutor::DecodeLogits(
    const ExecutorInputs& inputs) {
  ABSL_RETURN_IF_ERROR(Decode(inputs, output_logits_buffer_));
  LITERT_ASSIGN_OR_RETURN(::litert::TensorBuffer output_logits,
                          output_logits_buffer_.Duplicate());
  return output_logits;
}

absl::Status TensorApiLlmExecutor::UpdateExecutorSettings(
    const LlmExecutorSettings& executor_settings) {
  const int max_num_tokens =
      static_cast<int>(executor_settings.GetMaxNumTokens());
  if (max_num_tokens > decoder_->info().max_seq_len) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The executor settings need ", max_num_tokens,
        " tokens, but the decoder holds ", decoder_->info().max_seq_len, "."));
  }
  executor_settings_ = executor_settings;
  return absl::OkStatus();
}

absl::Status TensorApiLlmExecutor::SetCurrentStep(int new_step) {
  if (new_step == runtime_state_.current_step) {
    return absl::OkStatus();
  }
  const int num_processed = active_context_->processed_tokens().TokenCount();
  if (new_step < 0 || new_step > num_processed) {
    return absl::InvalidArgumentError(
        absl::StrCat("The step must be in [0, ", num_processed,
                     "], the processed tokens; got ", new_step, "."));
  }
  runtime_state_.current_step = new_step;
  return absl::OkStatus();
}

absl::Status TensorApiLlmExecutor::Reset() {
  auto context = std::make_unique<TensorApiProcessedContext>();
  context->set_lora_id(active_context_->lora_id());
  active_context_ = std::move(context);
  runtime_state_ = RuntimeState();
  decoder_tokens_.clear();
  // Eagerly reset the decoder runtime (`TextDecoderRuntime::ResetSequence()` ->
  // `backend_->ResetState()`), zeroing all per-layer attention KV caches as
  // well as Qwen 3.5 Gated DeltaNet conv/recurrent states and LFM 2 short-conv
  // states on CPU or GPU.
  if (const absl::Status status = decoder_->Truncate(0); !status.ok()) {
    decoder_state_valid_ = false;
    return status;
  }
  decoder_state_valid_ = true;
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<LlmContext>>
TensorApiLlmExecutor::CreateNewContext(std::optional<uint32_t> lora_id,
                                       RuntimeConfig runtime_config) const {
  if (lora_id.has_value()) {
    return absl::UnimplementedError(
        "TensorApiLlmExecutor does not support LoRA.");
  }
  if (runtime_config.output_heads.value_or(1) != 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("TensorApiLlmExecutor decodes one candidate, got ",
                     *runtime_config.output_heads, "."));
  }
  return std::make_unique<LlmContext>(
      std::make_unique<TensorApiProcessedContext>(),
      std::make_unique<RuntimeConfig>(std::move(runtime_config)),
      std::make_unique<RuntimeState>());
}

absl::StatusOr<std::unique_ptr<LlmContext>> TensorApiLlmExecutor::CloneContext()
    const {
  return std::make_unique<LlmContext>(
      std::make_unique<TensorApiProcessedContext>(*active_context_),
      std::make_unique<RuntimeConfig>(runtime_config_),
      std::make_unique<RuntimeState>(runtime_state_));
}

absl::Status TensorApiLlmExecutor::RestoreContext(
    std::unique_ptr<LlmContext> context) {
  if (context == nullptr) {
    return absl::InvalidArgumentError("The context to restore is null.");
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ProcessedContext> processed_context,
                        context->RetrieveProcessedContext());
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<RuntimeConfig> runtime_config,
                        context->RetrieveRuntimeConfig());
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<RuntimeState> runtime_state,
                        context->RetrieveRuntimeState());
  if (runtime_config == nullptr || runtime_state == nullptr) {
    return absl::InvalidArgumentError(
        "The context to restore has no runtime config or state.");
  }
  ABSL_RETURN_IF_ERROR(RestoreContext(std::move(processed_context)));
  runtime_config_ = *std::move(runtime_config);
  runtime_state_ = *std::move(runtime_state);
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<ProcessedContext>>
TensorApiLlmExecutor::SaveContext() const {
  return std::make_unique<TensorApiProcessedContext>(*active_context_);
}

absl::Status TensorApiLlmExecutor::RestoreContext(
    std::unique_ptr<ProcessedContext> processed_context) {
  auto* context =
      dynamic_cast<TensorApiProcessedContext*>(processed_context.get());
  if (context == nullptr) {
    return absl::InvalidArgumentError(
        "The context to restore is not a TensorApiProcessedContext.");
  }
  processed_context.release();
  active_context_.reset(context);
  return absl::OkStatus();
}

absl::StatusOr<std::vector<int>> TensorApiLlmExecutor::ActiveContextTokens() {
  ProcessedTokens& processed_tokens = active_context_->processed_tokens();
  const int num_tokens = processed_tokens.TokenCount();
  const int step = runtime_state_.current_step;
  if (step < num_tokens) {
    ABSL_RETURN_IF_ERROR(processed_tokens.RollBackToStep(step));
    active_context_->ClearCachedLogits();
    active_context_->set_has_unrun_decoded_token(false);
  } else if (step > num_tokens + 1) {
    return absl::FailedPreconditionError(
        absl::StrCat("The current step ", step, " is past the ", num_tokens,
                     " processed tokens."));
  }
  return TokensOf(processed_tokens);
}

absl::StatusOr<std::vector<int>> TensorApiLlmExecutor::PrepareDecoder(
    absl::Span<const int> context_tokens, absl::Span<const int> tokens) {
  const int max_seq_len = decoder_->info().max_seq_len;
  if (context_tokens.size() + tokens.size() >
      static_cast<size_t>(max_seq_len)) {
    return ContextLimitReachedError(
        absl::StrCat("The context holds ", context_tokens.size(),
                     " tokens and ", tokens.size(), " more do not fit the ",
                     max_seq_len, " tokens of the decoder."));
  }

  // Keep the longest prefix of the decoder tokens that the context shares.
  size_t keep = 0;
  if (decoder_state_valid_) {
    const size_t limit =
        std::min(decoder_tokens_.size(), context_tokens.size());
    while (keep < limit && decoder_tokens_[keep] == context_tokens[keep]) {
      ++keep;
    }
  }
  if (!decoder_state_valid_ || keep < decoder_tokens_.size()) {
    if (keep > 0 && !decoder_->info().supports_truncate) {
      keep = 0;
    }
    ABSL_VLOG(1) << "Rewinding the decoder from " << decoder_tokens_.size()
                 << " to " << keep << " tokens, then appending "
                 << context_tokens.size() - keep + tokens.size() << ".";
    if (const absl::Status status = decoder_->Truncate(static_cast<int>(keep));
        !status.ok()) {
      DiscardDecoderState();
      return status;
    }
    decoder_tokens_.resize(keep);
    decoder_state_valid_ = true;
  }

  std::vector<int> to_append(context_tokens.begin() + keep,
                             context_tokens.end());
  to_append.insert(to_append.end(), tokens.begin(), tokens.end());
  return to_append;
}

absl::StatusOr<std::vector<float>> TensorApiLlmExecutor::AppendToDecoder(
    absl::Span<const int> context_tokens, absl::Span<const int> tokens) {
  ABSL_ASSIGN_OR_RETURN(const std::vector<int> to_append,
                        PrepareDecoder(context_tokens, tokens));
  absl::StatusOr<std::vector<float>> logits = decoder_->Append(to_append);
  if (!logits.ok()) {
    DiscardDecoderState();
    return logits.status();
  }
  decoder_tokens_.insert(decoder_tokens_.end(), to_append.begin(),
                         to_append.end());
  return logits;
}

absl::StatusOr<int> TensorApiLlmExecutor::AppendNextTokenToDecoder(
    absl::Span<const int> context_tokens, absl::Span<const int> tokens) {
  ABSL_ASSIGN_OR_RETURN(const std::vector<int> to_append,
                        PrepareDecoder(context_tokens, tokens));
  absl::StatusOr<int> token = decoder_->AppendNextToken(to_append);
  if (!token.ok()) {
    DiscardDecoderState();
    return token.status();
  }
  decoder_tokens_.insert(decoder_tokens_.end(), to_append.begin(),
                         to_append.end());
  return token;
}

absl::StatusOr<tensor_api::TopKLogits>
TensorApiLlmExecutor::AppendTopKToDecoder(absl::Span<const int> context_tokens,
                                          absl::Span<const int> tokens,
                                          int top_k) {
  ABSL_ASSIGN_OR_RETURN(const std::vector<int> to_append,
                        PrepareDecoder(context_tokens, tokens));
  absl::StatusOr<tensor_api::TopKLogits> result =
      decoder_->AppendTopK(to_append, top_k);
  if (!result.ok()) {
    DiscardDecoderState();
    return result.status();
  }
  decoder_tokens_.insert(decoder_tokens_.end(), to_append.begin(),
                         to_append.end());
  return result;
}

void TensorApiLlmExecutor::DiscardDecoderState() {
  decoder_tokens_.clear();
  decoder_state_valid_ = decoder_->Truncate(0).ok();
}

LITERT_LM_REGISTER_EXECUTOR_BACKEND(
    "tensor_api_cpu",
    [](const LlmExecutorSettings& settings, ModelResources& resources)
        -> absl::StatusOr<std::unique_ptr<LlmExecutor>> {
      return TensorApiLlmExecutor::CreateFromModelResources(
          settings, resources, tensor_api::DecoderHardware::kCpu);
    },
    BackendTraits{
        .use_external_sampler = false,
        .default_sampler_backend = Backend::CPU,
        .accepted_common_options = {
            std::string(kCommonBackendOptionNumThreads),
            std::string(kCommonBackendOptionEnableYnnpack)},
    });

LITERT_LM_REGISTER_EXECUTOR_BACKEND(
    "tensor_api_gpu",
    [](const LlmExecutorSettings& settings, ModelResources& resources)
        -> absl::StatusOr<std::unique_ptr<LlmExecutor>> {
      return TensorApiLlmExecutor::CreateFromModelResources(
          settings, resources, tensor_api::DecoderHardware::kGpu);
    },
    // GPU-only: `--num_cpu_threads` / `--enable_ynnpack` are not forwarded.
    BackendTraits{
        .use_external_sampler = false,
        .default_sampler_backend = Backend::CPU,
    });

}  // namespace litert::lm
