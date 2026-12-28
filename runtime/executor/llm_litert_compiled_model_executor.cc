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

#include "runtime/executor/llm_litert_compiled_model_executor.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/cc/internal/litert_handle.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_expected.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_profiler.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#if defined(__APPLE__)
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#endif  // defined(__APPLE__)
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/components/sampling_uniforms.h"
#include "runtime/executor/common_utils.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/executor/llm_litert_compiled_model_cache_utils.h"
#include "runtime/executor/llm_litert_mtp_drafter.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/nvidia_mtp_drafter_support.h"
#include "runtime/executor/nvidia_token_table_support.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/speculative_decoding_controller.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/log_tensor_buffer.h"
#include "runtime/util/lora_util.h"
#include "runtime/util/status_macros.h"  // IWYU pragma: keep
#include "runtime/util/tensor_buffer_util.h"

namespace litert::lm {

namespace {

using ::absl::Span;

// Names of the signature runners, used to get the signature runners from the
// interpreter.
constexpr absl::string_view kPrefillSignatureRunner = "prefill";
constexpr absl::string_view kDecodeSignatureRunner = "decode";
constexpr int kDynamicDimValue = -1;

std::optional<ActivationDataType> SamplerDataType(ElementType type) {
  if (type == ElementType::Float16) return ActivationDataType::FLOAT16;
  if (type == ElementType::Float32) return ActivationDataType::FLOAT32;
  return std::nullopt;
}

void ClampMaxNumTokens(LlmExecutorSettings& executor_settings,
                       int model_max_num_tokens) {
  if (model_max_num_tokens > 0 &&
      model_max_num_tokens != std::numeric_limits<int>::max()) {
    if (executor_settings.GetMaxNumTokens() >
        static_cast<uint32_t>(model_max_num_tokens)) {
      ABSL_LOG(WARNING) << "Passed in max_num_tokens ("
                        << executor_settings.GetMaxNumTokens()
                        << ") is larger than what the static model supports ("
                        << model_max_num_tokens << "). Using model limit.";
      executor_settings.SetMaxNumTokens(model_max_num_tokens);
    } else if (executor_settings.GetMaxNumTokens() == 0) {
      executor_settings.SetMaxNumTokens(model_max_num_tokens);
    }
  }
}

absl::StatusOr<bool> HasDynamicDim(const CompiledModel& compiled_model,
                                   absl::string_view signature,
                                   absl::string_view tensor_name) {
  LITERT_ASSIGN_OR_RETURN(
      const RankedTensorType ranked_tensor_type,
      compiled_model.GetInputTensorType(signature, tensor_name));
  for (int dim : ranked_tensor_type.Layout().Dimensions()) {
    if (dim == kDynamicDimValue) {
      return true;
    }
  }
  return false;
}

absl::Status ResolveDynamicShape(CompiledModel& compiled_model,
                                 absl::string_view signature,
                                 absl::string_view tensor_name, int new_value) {
  LITERT_ASSIGN_OR_RETURN(
      const RankedTensorType ranked_tensor_type,
      compiled_model.GetInputTensorType(signature, tensor_name));
  auto dimensions = ranked_tensor_type.Layout().Dimensions();

  bool has_dynamic_dim = false;
  std::vector<int> new_shape;
  new_shape.reserve(dimensions.size());
  for (int i = 0; i < dimensions.size(); ++i) {
    if (dimensions[i] == kDynamicDimValue) {
      has_dynamic_dim = true;
      new_shape.push_back(new_value);
    } else {
      new_shape.push_back(dimensions[i]);
    }
  }

  if (has_dynamic_dim) {
    LITERT_RETURN_IF_ERROR(
        compiled_model.ResizeInputTensor(signature, tensor_name, new_shape));
  }

  return absl::OkStatus();
}

absl::Status CopyOrAssignTensorBuffer(const TensorBuffer& src,
                                      TensorBuffer& dst) {
  LITERT_ASSIGN_OR_RETURN(auto src_type, src.BufferType());
  LITERT_ASSIGN_OR_RETURN(auto dst_type, dst.BufferType());
  LITERT_ASSIGN_OR_RETURN(auto in_size, src.PackedSize());
  LITERT_ASSIGN_OR_RETURN(auto out_size, dst.PackedSize());
  if (src_type == dst_type && in_size == out_size) {
    auto src_tensor_type = src.TensorType();
    auto dst_tensor_type = dst.TensorType();
    if (src_tensor_type.HasValue() && dst_tensor_type.HasValue() &&
        *src_tensor_type == *dst_tensor_type) {
      LITERT_ASSIGN_OR_RETURN(dst, src.Duplicate());
      return absl::OkStatus();
    }
  }
  LITERT_ASSIGN_OR_RETURN(auto in_lock,
                          TensorBufferScopedLock::Create<const char>(
                              src, TensorBuffer::LockMode::kRead));
  LITERT_ASSIGN_OR_RETURN(auto out_lock,
                          TensorBufferScopedLock::Create<char>(
                              dst, TensorBuffer::LockMode::kWrite));
  size_t bytes_to_copy = std::min(in_size, out_size);
  std::memcpy(out_lock.second, in_lock.second, bytes_to_copy);
  if (out_size > bytes_to_copy) {
    std::memset(out_lock.second + bytes_to_copy, 0, out_size - bytes_to_copy);
  }
  return absl::OkStatus();
}

// Builds the output tensor type for the embedding lookup. The output tensor
// type is the same as the input tensor type, except the first dimension is the
// number of tokens.
absl::StatusOr<RankedTensorType> GetEmbeddingLookupOutputTensorType(
    int num_tokens, const RankedTensorType& output_element_type) {
  if (num_tokens == 1) {
    return output_element_type;
  } else if (num_tokens == 0) {
    return absl::InvalidArgumentError(
        "Number of tokens must be greater than 0.");
  }

  const auto& dims = output_element_type.Layout().Dimensions();
  if (dims.size() < 3) {
    return absl::InvalidArgumentError("Tensor type must have rank 3 or more.");
  }
  if (dims[0] != 1 || dims[1] != 1) {
    return absl::InvalidArgumentError(
        "Element type must have first two dimensions as 1.");
  }
  Dimensions embedding_dims(dims.begin(), dims.end());
  embedding_dims[1] = num_tokens;
  return RankedTensorType(output_element_type.ElementType(),
                          Layout(std::move(embedding_dims)));
}

// Returns a subspan of the given span for a chunk at the given index.
template <typename T>
absl::Span<const T> GetSpanForChunk(absl::Span<T> span, int num_chunks,
                                    int chunk_index) {
  size_t total_size = span.size();
  size_t chunk_size = total_size / num_chunks;
  return span.subspan(chunk_size * chunk_index, chunk_size);
}

absl::StatusOr<TensorBuffer> CreateHostOutputBuffer(
    Environment& env, CompiledModel& compiled_model, size_t signature_index,
    size_t output_index, RankedTensorType tensor_type) {
  LITERT_ASSIGN_OR_RETURN(
      std::vector<Layout> runtime_layouts,
      compiled_model.GetOutputTensorLayouts(signature_index,
                                            /*update_allocation=*/true));
  Layout runtime_layout = runtime_layouts[output_index];
  LITERT_ASSIGN_OR_RETURN(auto requirements,
                          compiled_model.GetOutputBufferRequirements(
                              signature_index, output_index));
  LITERT_ASSIGN_OR_RETURN(auto strides, requirements.Strides());
  if (!strides.empty()) {
    auto dims = runtime_layout.Dimensions();
    runtime_layout = Layout(litert::Dimensions(dims.begin(), dims.end()),
                            litert::Strides(strides.begin(), strides.end()));
  }
  RankedTensorType host_tensor_type(tensor_type.ElementType(),
                                    std::move(runtime_layout));
  LITERT_ASSIGN_OR_RETURN(size_t size, requirements.BufferSize());
  LITERT_ASSIGN_OR_RETURN(auto buffer, TensorBuffer::CreateManaged(
                                           env, TensorBufferType::kHostMemory,
                                           std::move(host_tensor_type), size));
  return buffer;
}

absl::StatusOr<std::pair<const TensorBuffer*, int /*placeholder_token_id*/>>
GetEmbeddingsFromInputs(const ExecutorInputs& inputs) {
  if (auto vision_emb = inputs.GetVisionEmbeddingsPtr(); vision_emb.ok()) {
    return std::make_pair(*vision_emb, ExecutorVisionData::kSpecialToken);
  }
  if (auto proj_audio = inputs.GetProjectedAudioEmbeddingsPtr();
      proj_audio.ok()) {
    return std::make_pair(*proj_audio, ExecutorAudioData::kSpecialToken);
  }
  if (auto audio_emb = inputs.GetAudioEmbeddingsPtr(); audio_emb.ok()) {
    return std::make_pair(*audio_emb, ExecutorAudioData::kSpecialToken);
  }
  return absl::NotFoundError("No embeddings found in inputs.");
}

absl::StatusOr<std::pair<const TensorBuffer*, int /*placeholder_token_id*/>>
GetPerLayerEmbeddingsFromInputs(const ExecutorInputs& inputs) {
  if (auto vision_per_layer = inputs.GetVisionPerLayerEmbeddingsPtr();
      vision_per_layer.ok()) {
    return std::make_pair(*vision_per_layer, ExecutorVisionData::kSpecialToken);
  }
  if (auto audio_per_layer = inputs.GetAudioPerLayerEmbeddingsPtr();
      audio_per_layer.ok()) {
    return std::make_pair(*audio_per_layer, ExecutorAudioData::kSpecialToken);
  }
  return absl::NotFoundError("No per-layer embeddings found in inputs.");
}

size_t GetTokenWindowSize(const EmbeddingLookupManager* lookup) {
  if (lookup == nullptr) return 1;
  const EmbeddingLookupText* text_lookup = lookup->GetTextEmbeddingLookup();
  return text_lookup == nullptr ? 1 : text_lookup->GetTokenWindowSize();
}

// Collects up to `num_tokens` preceding token IDs from `processed_tokens`,
// excluding the last `num_trailing_tokens_to_skip` tokens.
std::vector<int> GetPrecedingTokens(const ProcessedTokens& processed_tokens,
                                    int num_tokens,
                                    int num_trailing_tokens_to_skip = 0,
                                    int candidate_index = 0) {
  if (num_tokens <= 0) return {};
  const int end = processed_tokens.TokenCount() - num_trailing_tokens_to_skip;
  if (end <= 0) return {};
  std::vector<int> preceding;
  preceding.reserve(num_tokens);
  for (int step = std::max(0, end - num_tokens); step < end; ++step) {
    const std::vector<int> token = processed_tokens.GetTokenAtStep(step);
    preceding.push_back(candidate_index >= 0 &&
                                candidate_index < static_cast<int>(token.size())
                            ? token[candidate_index]
                            : -1);
  }
  return preceding;
}

// Populates `out_embedding` for the last token of a prefill batch
// (`ids.back()`). Uses `lookup` when available; otherwise slices the final
// token's embedding from the caller-supplied `inputs` tensor buffer of shape
// [1, num_tokens, dim].
absl::Status PopulateLastTokenEmbedding(
    int token_id, size_t num_tokens, EmbeddingLookupManager* lookup,
    const ExecutorInputs* inputs,
    absl::StatusOr<std::pair<const TensorBuffer*, int>> (*get_from_inputs)(
        const ExecutorInputs&),
    std::vector<float>& out_embedding,
    absl::Span<const int> preceding_tokens = {}) {
  if (lookup != nullptr) {
    if (preceding_tokens.empty()) {
      return lookup->LookupPrefill(token_id, out_embedding);
    }
    std::vector<int> window(preceding_tokens.begin(), preceding_tokens.end());
    window.push_back(token_id);
    return lookup->LookupPrefill(window, out_embedding);
  }
  if (inputs == nullptr) {
    return absl::InvalidArgumentError(
        "Prefill requires inputs when embedding lookup is null.");
  }
  LITERT_ASSIGN_OR_RETURN(auto emb_and_token, get_from_inputs(*inputs));
  if (emb_and_token.first == nullptr) {
    return absl::InvalidArgumentError(
        "Prefill requires embeddings in inputs when embedding lookup is null.");
  }
  if (num_tokens > 0) {
    LITERT_ASSIGN_OR_RETURN(
        auto emb_span, ReferTensorBufferAsSpan<float>(*emb_and_token.first));
    absl::Span<const float> last_tok_emb =
        GetSpanForChunk(emb_span, num_tokens, num_tokens - 1);
    out_embedding.assign(last_tok_emb.begin(), last_tok_emb.end());
  }
  return absl::OkStatus();
}

// Resolves the context's optional `SamplerParameters` into concrete parameters
// for the executor's sampler and verifier: unset / `TYPE_UNSPECIFIED` defaults
// to greedy (`GreedySamplerParams()`), and `GREEDY` / `TOP_K` are normalized to
// their `TOP_P` equivalents.
proto::SamplerParameters ResolveExecutorSamplerParams(
    const std::optional<proto::SamplerParameters>& sampler_params) {
  if (!sampler_params.has_value() ||
      sampler_params->type() == proto::SamplerParameters::TYPE_UNSPECIFIED) {
    return GreedySamplerParams();
  }
  return NormalizeSamplerParams(*sampler_params);
}

absl::Status InitializeAuxiliaryExecutorComponents(
    ::litert::Environment& lrt_env, ModelResources* resources,
    std::unique_ptr<EmbeddingLookupManager>& embedding_lookup,
    std::unique_ptr<EmbeddingLookupManager>& per_layer_embedding_lookup,
    const proto::ExecutorMetadata*& executor_metadata) {
  if (resources != nullptr) {
    auto executor_metadata_or = resources->GetExecutorMetadata();
    if (executor_metadata_or.ok()) {
      executor_metadata = *executor_metadata_or;
    }
  }
  if (embedding_lookup == nullptr && resources != nullptr) {
    ABSL_RETURN_IF_ERROR(InitializeEmbeddingLookups(
        lrt_env, *resources, embedding_lookup, per_layer_embedding_lookup));
    // The NVIDIA decode step that feeds itself reads the embedder's tables.
    RegisterNvidiaTokenTables(lrt_env, *resources, executor_metadata);
  }
  return absl::OkStatus();
}

// Whether the executor's `Create()` loads the MTP drafter right after
// construction, instead of lazily on the first speculative step.
bool LoadsMtpDrafterAtCreation(const LlmExecutorSettings& executor_settings,
                               const ModelResources* resources) {
  return resources != nullptr &&
         executor_settings.GetEffectiveSpeculativeDecodingMode() !=
             SpeculativeDecodingMode::kOff;
}

// Creates the MTP drafter of `base_model`, whose verify passes start with
// `verify_pass_runner`. The drafter model is `compiled_mtp_drafter_model` if
// not null, or else loaded from `resources` and compiled.
absl::StatusOr<std::unique_ptr<LlmLiteRtMtpDrafter>> CreateMtpDrafter(
    Environment& env, ModelResources& resources,
    const LlmExecutorSettings& executor_settings, CompiledModel& base_model,
    EmbeddingLookupManager* embedding_lookup,
    EmbeddingLookupManager* per_layer_embedding_lookup,
    const proto::ExecutorMetadata* executor_metadata,
    LlmLiteRtVerifier::PassRunner verify_pass_runner,
    std::unique_ptr<CompiledModel> compiled_mtp_drafter_model) {
  RET_CHECK_NE(embedding_lookup, nullptr)
      << "Speculative decoding requires embedding lookup.";
  std::optional<std::reference_wrapper<EmbeddingLookupManager>> ple_manager_opt;
  if (per_layer_embedding_lookup != nullptr) {
    ple_manager_opt = std::ref(*per_layer_embedding_lookup);
  }
  if (compiled_mtp_drafter_model == nullptr) {
    return LlmLiteRtMtpDrafter::Create(
        env, resources, executor_settings, base_model, *embedding_lookup,
        ple_manager_opt, executor_metadata, std::move(verify_pass_runner));
  }
  ABSL_ASSIGN_OR_RETURN(
      const litert::Model* base_model_desc,
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  return LlmLiteRtMtpDrafter::Create(
      env, std::move(*compiled_mtp_drafter_model), executor_settings,
      base_model, *base_model_desc, *embedding_lookup, ple_manager_opt,
      executor_metadata, std::move(verify_pass_runner));
}

const TensorBuffer* FindBufferOrNull(
    const absl::flat_hash_map<absl::string_view, TensorBuffer>& buffers,
    const std::optional<std::string>& name) {
  if (!name.has_value()) {
    return nullptr;
  }
  if (const auto it = buffers.find(*name); it != buffers.end()) {
    return &it->second;
  }
  return nullptr;
}

}  // namespace

absl::Status LlmLiteRtCompiledModelExecutorBase::CreatePrefillInputBuffers(
    absl::string_view prefill_signature, int sequence_length,
    int context_length,
    absl::flat_hash_map<absl::string_view, TensorBuffer>&
        prefill_input_buffers) {
  auto dyn_shape_resolver = [&](absl::string_view tensor_name) -> absl::Status {
    return ResolveDynamicShape(*compiled_model_, prefill_signature, tensor_name,
                               sequence_length);
  };
  // Create input_token, positions and attn_mask buffers after determining
  // the prefill length.
  if (!prefill_signatures_.input_tokens.empty()) {
    ABSL_RETURN_IF_ERROR(dyn_shape_resolver(prefill_signatures_.input_tokens));
    LITERT_ASSIGN_OR_RETURN(
        auto tokens_buffer,
        compiled_model_->CreateInputBuffer(prefill_signature,
                                           prefill_signatures_.input_tokens));
    prefill_input_buffers.insert_or_assign(prefill_signatures_.input_tokens,
                                           std::move(tokens_buffer));
  } else {
    // If input_tokens is empty, we must have input_embeddings.
    if (!prefill_signatures_.input_embeddings.has_value()) {
      return absl::FailedPreconditionError(
          "Input tokens or embeddings must be provided.");
    }
    ABSL_RETURN_IF_ERROR(
        dyn_shape_resolver(prefill_signatures_.input_embeddings.value()));
    LITERT_ASSIGN_OR_RETURN(
        auto embeddings_buffer,
        compiled_model_->CreateInputBuffer(
            prefill_signature, prefill_signatures_.input_embeddings.value()));
    prefill_input_buffers.insert_or_assign(
        prefill_signatures_.input_embeddings.value(),
        std::move(embeddings_buffer));

    // We may have per layer embedding as well.
    if (prefill_signatures_.input_per_layer_embeddings.has_value()) {
      ABSL_RETURN_IF_ERROR(dyn_shape_resolver(
          prefill_signatures_.input_per_layer_embeddings.value()));
      LITERT_ASSIGN_OR_RETURN(
          auto per_layer_embeddings_buffer,
          compiled_model_->CreateInputBuffer(
              prefill_signature,
              prefill_signatures_.input_per_layer_embeddings.value()));
      prefill_input_buffers.insert_or_assign(
          prefill_signatures_.input_per_layer_embeddings.value(),
          std::move(per_layer_embeddings_buffer));
    }
  }
  ABSL_RETURN_IF_ERROR(dyn_shape_resolver(prefill_signatures_.input_positions));
  LITERT_ASSIGN_OR_RETURN(
      auto positions_buffer,
      compiled_model_->CreateInputBuffer(prefill_signature,
                                         prefill_signatures_.input_positions));
  prefill_input_buffers.insert_or_assign(prefill_signatures_.input_positions,
                                         std::move(positions_buffer));

  if (prefill_signatures_.input_mrope_positions.has_value()) {
    ABSL_RETURN_IF_ERROR(
        dyn_shape_resolver(prefill_signatures_.input_mrope_positions.value()));
    LITERT_ASSIGN_OR_RETURN(
        auto mrope_positions_buffer,
        compiled_model_->CreateInputBuffer(
            prefill_signature,
            prefill_signatures_.input_mrope_positions.value()));
    prefill_input_buffers.insert_or_assign(
        prefill_signatures_.input_mrope_positions.value(),
        std::move(mrope_positions_buffer));
  }

  if (prefill_signatures_.input_attn_mask.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        bool is_attn_dyn,
        HasDynamicDim(*compiled_model_, prefill_signature,
                      prefill_signatures_.input_attn_mask.value()));
    if (is_attn_dyn) {
      std::vector<int> new_shape = {1, 1, sequence_length, context_length};
      LITERT_RETURN_IF_ERROR(compiled_model_->ResizeInputTensor(
          prefill_signature, prefill_signatures_.input_attn_mask.value(),
          new_shape));
    }

    LITERT_ASSIGN_OR_RETURN(
        auto attn_mask_buffer,
        compiled_model_->CreateInputBuffer(
            prefill_signature, prefill_signatures_.input_attn_mask.value()));
    prefill_input_buffers.insert_or_assign(
        prefill_signatures_.input_attn_mask.value(),
        std::move(attn_mask_buffer));
    if (prefill_signatures_.input_attn_mask_local.has_value()) {
      LITERT_ASSIGN_OR_RETURN(
          auto attn_mask_local_buffer,
          compiled_model_->CreateInputBuffer(
              prefill_signature,
              prefill_signatures_.input_attn_mask_local.value()));
      prefill_input_buffers.insert_or_assign(
          prefill_signatures_.input_attn_mask_local.value(),
          std::move(attn_mask_local_buffer));
    }
  }
  if (prefill_signatures_.input_int32_param.has_value()) {
    gpu_optimized_single_buffer_cache_ = true;
    LITERT_ASSIGN_OR_RETURN(
        auto param_tensor_buffer,
        compiled_model_->CreateInputBuffer(
            prefill_signature, prefill_signatures_.input_int32_param.value()));
    prefill_input_buffers.insert_or_assign(
        prefill_signatures_.input_int32_param.value(),
        std::move(param_tensor_buffer));
  }
  return absl::OkStatus();
}

// Allocates and initializes non-KV-cache output buffers for a given prefill
// signature. KV-cache buffers are skipped as they are managed independently
// by LitertState.
absl::Status LlmLiteRtCompiledModelExecutorBase::CreatePrefillOutputBuffers(
    absl::string_view prefill_signature, int sequence_length,
    absl::flat_hash_map<absl::string_view, TensorBuffer>&
        prefill_output_buffers) {
  LITERT_ASSIGN_OR_RETURN(auto signature,
                          compiled_model_->FindSignature(prefill_signature));

  for (auto output_name : signature.OutputNames()) {
    // Skip KV-cache state tensors; their lifecycle and memory allocation are
    // owned and maintained entirely by LitertState.
    if (IsKVCacheTensor(output_name)) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(
        auto output_buffer,
        compiled_model_->CreateOutputBuffer(prefill_signature, output_name));
    prefill_output_buffers.insert_or_assign(output_name,
                                            std::move(output_buffer));
  }
  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::FillInputBufferWithToken(
    const std::vector<std::shared_ptr<TokenData>>& unprocessed_token,
    TensorBuffer& input_buffer, bool is_per_layer_embedding,
    bool write_token_id) {
  if (unprocessed_token.empty()) {
    return absl::InvalidArgumentError("Unprocessed token is null.");
  }

  LITERT_ASSIGN_OR_RETURN(auto input_buffer_lock_and_addr,
                          TensorBufferScopedLock::Create(
                              input_buffer, TensorBuffer::LockMode::kWrite));
  LITERT_ASSIGN_OR_RETURN(size_t packed_size, input_buffer.PackedSize());
  size_t stride = packed_size / unprocessed_token.size();
  char* input_buffer_ptr =
      static_cast<char*>(input_buffer_lock_and_addr.second);
  for (const auto& token : unprocessed_token) {
    size_t size_to_fill = 0;
    if (write_token_id || token->embedding().empty()) {
      size_to_fill = sizeof(int32_t);
      RET_CHECK_GE(stride, size_to_fill);
      // If the token has no embedding, the input_buffer should takes token id.
      *reinterpret_cast<int32_t*>(input_buffer_ptr) = token->id();
    } else if (is_per_layer_embedding) {
      size_to_fill = token->per_layer_embedding().size() * sizeof(float);
      RET_CHECK_GE(stride, size_to_fill);
      memcpy(input_buffer_ptr, token->per_layer_embedding().data(),
             size_to_fill);
    } else {
      size_to_fill = token->embedding().size() * sizeof(float);
      RET_CHECK_GE(stride, size_to_fill);
      memcpy(input_buffer_ptr, token->embedding().data(), size_to_fill);
    }

    if (stride > size_to_fill) {
      memset(input_buffer_ptr + size_to_fill, 0, stride - size_to_fill);
    }
    input_buffer_ptr += stride;
  }
  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::LookupPendingTokenEmbeddings(
    TokenData& token) {
  if (!prefill_signatures_.input_tokens.empty()) {
    return absl::OkStatus();
  }
  // `FillInputBufferWithToken` writes the token ID into the embedding buffer
  // when the embedding is empty, so fail instead of feeding it to the model.
  if (token.embedding().empty()) {
    if (embedding_lookup_ == nullptr) {
      return absl::FailedPreconditionError(
          "Pending input token requires embedding_lookup_ when "
          "input_embeddings are used, but embedding_lookup_ is null.");
    }
    ABSL_RETURN_IF_ERROR(embedding_lookup_->LookupPrefill(
        token.id(), token.mutable_embedding()));
  }
  if (prefill_signatures_.input_per_layer_embeddings.has_value() &&
      token.per_layer_embedding().empty()) {
    if (per_layer_embedding_lookup_ == nullptr) {
      return absl::FailedPreconditionError(
          "Pending input token requires per_layer_embedding_lookup_ when "
          "required by signature, but per_layer_embedding_lookup_ is null.");
    }
    const int history_size = static_cast<int>(GetTokenWindowSize(
                                 per_layer_embedding_lookup_.get())) -
                             1;
    if (history_size > 0) {
      const ProcessedTokens& processed_tokens =
          llm_context_->processed_context().processed_tokens();
      const ProcessedTokens::StepAndToken next_unprocessed_token =
          processed_tokens.GetNextUnprocessedToken();
      // Skipping the pending token (if any) assumes that it is `token` itself,
      // which holds for all callers: the window must end before `token`.
      const int skip = !next_unprocessed_token.token.empty() ? 1 : 0;
      const auto& pending_tokens = next_unprocessed_token.token;
      RET_CHECK(pending_tokens.empty() ||
                absl::c_any_of(pending_tokens,
                               [&token](const std::shared_ptr<TokenData>& t) {
                                 return t.get() == &token;
                               }))
          << "Pending token embeddings must be looked up for the pending token "
             "itself.";
      std::vector<int> window =
          GetPrecedingTokens(processed_tokens, history_size, skip);
      window.push_back(token.id());
      ABSL_RETURN_IF_ERROR(per_layer_embedding_lookup_->LookupPrefill(
          window, token.mutable_per_layer_embedding()));
    } else {
      ABSL_RETURN_IF_ERROR(per_layer_embedding_lookup_->LookupPrefill(
          token.id(), token.mutable_per_layer_embedding()));
    }
  }
  return absl::OkStatus();
}

namespace {

absl::StatusOr<size_t> ValidateMropeBuffer(const TensorBuffer& mrope_buf) {
  LITERT_ASSIGN_OR_RETURN(auto tensor_type, mrope_buf.TensorType());
  RET_CHECK(tensor_type.ElementType() == ElementType::Int32)
      << "mrope_pos must have Int32 element type.";
  const auto& dims = tensor_type.Layout().Dimensions();
  RET_CHECK_EQ(dims.size(), 2) << "mrope_pos must have rank 2 ([3, T]).";
  RET_CHECK_EQ(dims[0], 3) << "mrope_pos dim 0 must be 3 ([T, H, W]).";
  RET_CHECK_GT(dims[1], 0) << "mrope_pos dim 1 must be positive.";
  const size_t seq_stride = static_cast<size_t>(dims[1]);
  LITERT_ASSIGN_OR_RETURN(auto mrope_size, mrope_buf.PackedSize());
  RET_CHECK_GT(mrope_size, 0) << "mrope_pos packed size must be positive.";
  const uint64_t expected_bytes =
      uint64_t{3} * static_cast<uint64_t>(seq_stride) * sizeof(int32_t);
  RET_CHECK_EQ(static_cast<uint64_t>(mrope_size), expected_bytes)
      << "mrope_pos packed size does not match [3, T] int32.";
  return seq_stride;
}

void CommitMropePrefix(RuntimeState& runtime_state,
                       const MropePositionResult& mrope_result,
                       int mrope_start_phys) {
  const int committed =
      std::clamp(runtime_state.current_step - mrope_start_phys, 0,
                 static_cast<int>(mrope_result.positions.size()));
  if (committed == 0) {
    return;
  }
  while (static_cast<int>(runtime_state.mrope_delta_after_step.size()) <
         mrope_start_phys) {
    runtime_state.mrope_delta_after_step.push_back(
        runtime_state.mrope_position_delta);
  }
  runtime_state.mrope_delta_after_step.resize(mrope_start_phys);
  runtime_state.mrope_delta_after_step.insert(
      runtime_state.mrope_delta_after_step.end(),
      mrope_result.deltas_after_step.begin(),
      mrope_result.deltas_after_step.begin() + committed);

  while (static_cast<int>(runtime_state.mrope_pos_history.size()) <
         mrope_start_phys) {
    const int32_t p =
        static_cast<int32_t>(runtime_state.mrope_pos_history.size()) +
        runtime_state.mrope_position_delta;
    runtime_state.mrope_pos_history.push_back(MropePosition{p, p, p});
  }
  runtime_state.mrope_pos_history.resize(mrope_start_phys);
  runtime_state.mrope_pos_history.insert(
      runtime_state.mrope_pos_history.end(), mrope_result.positions.begin(),
      mrope_result.positions.begin() + committed);

  if (committed == static_cast<int>(mrope_result.positions.size())) {
    runtime_state.mrope_position_delta =
        mrope_result.next_rope_pos - runtime_state.current_step;
  } else {
    runtime_state.mrope_position_delta =
        mrope_result.deltas_after_step[committed - 1];
  }
}

}  // namespace

absl::Status LlmLiteRtCompiledModelExecutorBase::RollBackProcessedTokens() {
  int current_step = llm_context_->runtime_state().current_step;
  ProcessedTokens& processed_tokens =
      llm_context_->processed_context().processed_tokens();
  if (current_step == processed_tokens.TokenCount()) {
    return absl::OkStatus();
  }
  auto& runtime_state = llm_context_->runtime_state();
  if (current_step == 0) {
    ABSL_RETURN_IF_ERROR(processed_tokens.RollBackToStep(0));
    runtime_state.mrope_position_delta = 0;
    runtime_state.mrope_delta_after_step.clear();
    runtime_state.mrope_pos_history.clear();
    runtime_state.pending_mrope_pos.reset();
  } else {
    auto token_at_step = processed_tokens.GetTokenAtStep(current_step - 1);
    ABSL_RETURN_IF_ERROR(processed_tokens.RollBackToStep(current_step - 1));
    if (current_step <=
        static_cast<int>(runtime_state.mrope_delta_after_step.size())) {
      runtime_state.mrope_position_delta =
          runtime_state.mrope_delta_after_step[current_step - 1];
      runtime_state.mrope_delta_after_step.resize(current_step);
    }
    if (current_step <=
        static_cast<int>(runtime_state.mrope_pos_history.size())) {
      runtime_state.mrope_pos_history.resize(current_step);
    }
    if (!token_at_step.empty()) {
      RET_CHECK_EQ(token_at_step.size(), 1);
      // Multimodal input (negative sentinel token IDs) cannot become a pending
      // input token.
      if (token_at_step.at(0) >= 0) {
        auto pending_token = std::make_shared<TokenData>(token_at_step.at(0));
        ABSL_RETURN_IF_ERROR(LookupPendingTokenEmbeddings(*pending_token));
        ABSL_RETURN_IF_ERROR(
            processed_tokens.AddPendingInputToken({std::move(pending_token)}));
        if (current_step <=
            static_cast<int>(runtime_state.mrope_pos_history.size())) {
          runtime_state.pending_mrope_pos =
              runtime_state.mrope_pos_history[current_step - 1];
        } else {
          runtime_state.pending_mrope_pos.reset();
        }
      } else {
        processed_tokens.AddProcessedTokens({token_at_step.at(0)});
        runtime_state.pending_mrope_pos.reset();
      }
    }
  }

  // Reset sampler input handling as the step is rolled back.
  if (sampler_ != nullptr && sampler_->HandlesInput()) {
    ABSL_RETURN_IF_ERROR(SetSamplerInputHandling(/*reset=*/true));
  }

  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::PrepareFirstPrefillAfterDecode(
    int token_index_to_reduce) {
  mtp_primed_ = false;
  // A prefill into an empty KV cache starts a new conversation (a new session,
  // or a session that was reset).
  speculative_decoding_controller_.OnPrefill(
      /*new_conversation=*/llm_context_->runtime_state().current_step == 0);
  if (!llm_context_->runtime_state().ran_decode && !force_prepare_needed_) {
    return absl::OkStatus();
  }

  force_prepare_needed_ = false;
  llm_context_->runtime_state().ran_decode = false;

  int output_heads = 1;
  if (llm_context_->runtime_config().output_heads.has_value()) {
    output_heads = llm_context_->runtime_config().output_heads.value();
  }

  if (output_heads > 1) {
    LITERT_RETURN_IF_ERROR(llm_context_->processed_context()
                               .processed_tokens()
                               .ReduceTokenCandidates(token_index_to_reduce));
    RET_CHECK(state_ != nullptr);
    RET_CHECK(decode_state_ != nullptr);
    LITERT_RETURN_IF_ERROR(
        state_->SelectAndCopyFrom(*decode_state_, token_index_to_reduce));
  }

  // Reset sampler input handling if it handles input for next decode.
  if (sampler_ != nullptr && sampler_->HandlesInput()) {
    ABSL_RETURN_IF_ERROR(SetSamplerInputHandling(/*reset=*/true));
  }

  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::OnContextSwitch() {
  // The drafter's activations and the adaptive policy's content estimates come
  // from the previous context's decode steps.
  mtp_primed_ = false;
  speculative_decoding_controller_.OnContextSwitch();
  if (sampler_ != nullptr && sampler_->HandlesInput()) {
    ABSL_RETURN_IF_ERROR(SetSamplerInputHandling(/*reset=*/true));
  }
  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::UpdateRuntimeConfig(
    const RuntimeConfig& runtime_config) {
  const int previous_output_heads =
      llm_context_->runtime_config().output_heads.value_or(1);
  llm_context_->runtime_config() = runtime_config;
  ABSL_RETURN_IF_ERROR(UpdateSamplerConfig());
  if (previous_output_heads != runtime_config.output_heads.value_or(1) &&
      sampler_ != nullptr && sampler_->HandlesInput()) {
    ABSL_RETURN_IF_ERROR(SetSamplerInputHandling(/*reset=*/true));
  }
  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::UpdateRuntimeState(
    const RuntimeState& runtime_state) {
  llm_context_->runtime_state() = runtime_state;
  return OnContextSwitch();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::PrefillInternal(
    absl::string_view prefill_signature,
    absl::flat_hash_map<absl::string_view, TensorBuffer>& prefill_input_buffers,
    absl::flat_hash_map<absl::string_view, TensorBuffer>&
        prefill_output_buffers,
    Span<const int> ids, bool async, const ExecutorInputs* inputs,
    Span<const MropePosition> mrope_positions) {
  ABSL_RETURN_IF_ERROR(RollBackProcessedTokens());

  auto [internal_start_step_initial, pending_input_token_initial] =
      llm_context_->processed_context()
          .processed_tokens()
          .GetNextUnprocessedToken();

  {
    // Fill the input buffers with scoped locks.
    auto& prefill_input_pos =
        prefill_input_buffers[prefill_signatures_.input_positions];
    LITERT_ASSIGN_OR_RETURN(auto prefill_input_pos_size,
                            prefill_input_pos.PackedSize());
    LITERT_ASSIGN_OR_RETURN(
        auto prefill_input_pos_lock_and_addr,
        TensorBufferScopedLock::Create(prefill_input_pos,
                                       TensorBuffer::LockMode::kWrite));
    auto* prefill_input_pos_ptr =
        static_cast<int32_t*>(prefill_input_pos_lock_and_addr.second);

    memset(prefill_input_pos_ptr, 0, prefill_input_pos_size);
    // TODO(b/425396146): Add the unit tests for checking the prefill length.
    // We always hold one pending token in the input ids for the next
    // prefill or decode step.
    int prefill_length = ids.size() - 1;

    // Check if have a pending input token. Note that 'internal_start_step' is
    // always equal to the number of processed tokens plus 1.
    auto [internal_start_step, pending_input_token] =
        llm_context_->processed_context()
            .processed_tokens()
            .GetNextUnprocessedToken();
    RET_CHECK_LE(pending_input_token.size(), 1);
    const int start_step = internal_start_step;
    const bool has_pending_input_token = !pending_input_token.empty();
    const bool use_token_as_lookup = !prefill_signatures_.input_tokens.empty();
    const bool use_per_layer_embedding =
        prefill_signatures_.input_per_layer_embeddings.has_value();
    // If there is no pending input token and no input token to prefill, we can
    // skip the prefill by storing the token as a pending input token.
    bool skip_prefill = !has_pending_input_token && prefill_length == 0;
    if (!skip_prefill) {
      int input_idx = 0;
      if (has_pending_input_token) {
        if (use_token_as_lookup) {
          ABSL_RETURN_IF_ERROR(FillInputBufferWithToken(
              pending_input_token,
              prefill_input_buffers[prefill_signatures_.input_tokens],
              /*is_per_layer_embedding=*/false, /*write_token_id=*/true));
        } else {
          ABSL_RETURN_IF_ERROR(
              LookupPendingTokenEmbeddings(*pending_input_token[0]));
          ABSL_RETURN_IF_ERROR(FillInputBufferWithToken(
              pending_input_token,
              prefill_input_buffers[prefill_signatures_.input_embeddings
                                        .value()]));
          if (use_per_layer_embedding) {
            ABSL_RETURN_IF_ERROR(FillInputBufferWithToken(
                pending_input_token,
                prefill_input_buffers[prefill_signatures_
                                          .input_per_layer_embeddings.value()],
                /*is_per_layer_embedding=*/true));
          }
        }
        prefill_input_pos_ptr[input_idx] = internal_start_step;
        ABSL_RETURN_IF_ERROR(llm_context_->processed_context()
                                 .processed_tokens()
                                 .MarkPendingInputTokenAsProcessed());
        llm_context_->runtime_state().current_step = internal_start_step + 1;

        ++prefill_input_pos_ptr;
        ++input_idx;
      }
      std::transform(prefill_input_pos_ptr,
                     prefill_input_pos_ptr + prefill_length,
                     prefill_input_pos_ptr, [&](int token) mutable {
                       return llm_context_->runtime_state().current_step++;
                     });
      if (prefill_signatures_.input_mrope_positions.has_value()) {
        auto& mrope_buf =
            prefill_input_buffers[*prefill_signatures_.input_mrope_positions];
        ABSL_ASSIGN_OR_RETURN(const size_t seq_stride,
                              ValidateMropeBuffer(mrope_buf));
        LITERT_ASSIGN_OR_RETURN(
            auto mrope_lock_and_addr,
            TensorBufferScopedLock::Create(mrope_buf,
                                           TensorBuffer::LockMode::kWrite));
        auto* mrope_ptr = static_cast<int32_t*>(mrope_lock_and_addr.second);
        memset(mrope_ptr, 0, 3 * seq_stride * sizeof(int32_t));
        auto write_mrope = [&](size_t slot, const MropePosition& pos) {
          if (slot < seq_stride) {
            mrope_ptr[0 * seq_stride + slot] = pos.t;
            mrope_ptr[1 * seq_stride + slot] = pos.h;
            mrope_ptr[2 * seq_stride + slot] = pos.w;
          }
        };
        auto& runtime_state = llm_context_->runtime_state();
        if (has_pending_input_token) {
          const int32_t fallback_pos =
              internal_start_step + runtime_state.mrope_position_delta;
          const MropePosition pending_pos =
              runtime_state.pending_mrope_pos.value_or(
                  MropePosition{fallback_pos, fallback_pos, fallback_pos});
          write_mrope(0, pending_pos);
        }
        for (int k = 0; k < prefill_length; ++k) {
          if (k < static_cast<int>(mrope_positions.size())) {
            write_mrope(input_idx + k, mrope_positions[k]);
          } else {
            const int32_t p =
                start_step + input_idx + k + runtime_state.mrope_position_delta;
            write_mrope(input_idx + k, MropePosition{p, p, p});
          }
        }
      }
      std::vector<int> processed_input_tokens(ids.begin(),
                                              ids.begin() + prefill_length);
      llm_context_->processed_context().processed_tokens().AddProcessedTokens(
          processed_input_tokens);

      if (use_token_as_lookup) {
        auto& prefill_input_buffer =
            prefill_input_buffers[prefill_signatures_.input_tokens];
        LITERT_ASSIGN_OR_RETURN(
            auto prefill_input_lock_and_addr,
            TensorBufferScopedLock::Create(prefill_input_buffer,
                                           TensorBuffer::LockMode::kWrite));
        int32_t* prefill_input_ptr =
            static_cast<int32_t*>(prefill_input_lock_and_addr.second);
        LITERT_ASSIGN_OR_RETURN(auto prefill_input_size,
                                prefill_input_buffer.PackedSize());
        memcpy(prefill_input_ptr + input_idx, processed_input_tokens.data(),
               processed_input_tokens.size() * sizeof(int32_t));
        int pad_token_id = executor_settings_.GetPadTokenId();
        if (pad_token_id == -1) {
          pad_token_id = 0;
        }
        int active_tokens = input_idx + processed_input_tokens.size();
        int total_elements = prefill_input_size / sizeof(int32_t);
        ABSL_VLOG(1) << "Prefill padding with token " << pad_token_id
                     << " from index " << active_tokens << " to "
                     << total_elements;
        std::fill(prefill_input_ptr + active_tokens,
                  prefill_input_ptr + total_elements, pad_token_id);
      } else {
        // If not using token as lookup, we must have input_embeddings.
        TensorBuffer* prefill_input_embeddings_buffer =
            &(prefill_input_buffers[prefill_signatures_.input_embeddings
                                        .value()]);
        if (embedding_lookup_ != nullptr) {
          ABSL_RETURN_IF_ERROR(embedding_lookup_->LookupPrefill(
              processed_input_tokens, prefill_input_embeddings_buffer,
              /*offset=*/input_idx));
        } else if (inputs == nullptr) {
          return absl::InvalidArgumentError(
              "Prefill requires inputs when embedding_lookup_ is null.");
        } else {
          LITERT_ASSIGN_OR_RETURN(auto embeddings,
                                  GetEmbeddingsFromInputs(*inputs));
          if (embeddings.first == nullptr) {
            return absl::InvalidArgumentError(
                "Prefill requires embeddings in inputs when embedding_lookup_ "
                "is null.");
          }
          ABSL_RETURN_IF_ERROR(CopyOrAssignTensorBuffer(
              *embeddings.first, *prefill_input_embeddings_buffer));
        }

        // We may have per layer embedding as well.
        if (prefill_signatures_.input_per_layer_embeddings) {
          TensorBuffer* prefill_input_per_layer_embeddings_buffer =
              &(prefill_input_buffers[prefill_signatures_
                                          .input_per_layer_embeddings.value()]);
          if (per_layer_embedding_lookup_ != nullptr) {
            const int history_size = static_cast<int>(GetTokenWindowSize(
                                         per_layer_embedding_lookup_.get())) -
                                     1;
            if (history_size > 0) {
              const std::vector<int> preceding_tokens = GetPrecedingTokens(
                  llm_context_->processed_context().processed_tokens(),
                  history_size,
                  /*num_trailing_tokens_to_skip=*/
                  static_cast<int>(processed_input_tokens.size()));
              ABSL_RETURN_IF_ERROR(per_layer_embedding_lookup_->LookupPrefill(
                  processed_input_tokens,
                  prefill_input_per_layer_embeddings_buffer,
                  /*offset=*/input_idx, preceding_tokens));
            } else {
              ABSL_RETURN_IF_ERROR(per_layer_embedding_lookup_->LookupPrefill(
                  processed_input_tokens,
                  prefill_input_per_layer_embeddings_buffer,
                  /*offset=*/input_idx));
            }
          } else if (inputs == nullptr) {
            return absl::InvalidArgumentError(
                "Prefill requires inputs when per_layer_embedding_lookup_ is "
                "null.");
          } else {
            LITERT_ASSIGN_OR_RETURN(auto per_layer,
                                    GetPerLayerEmbeddingsFromInputs(*inputs));
            if (per_layer.first == nullptr) {
              return absl::InvalidArgumentError(
                  "Prefill requires per_layer_embeddings in inputs when "
                  "per_layer_embedding_lookup_ is null.");
            }
            ABSL_RETURN_IF_ERROR(CopyOrAssignTensorBuffer(
                *per_layer.first, *prefill_input_per_layer_embeddings_buffer));
          }
        }
      }
      ABSL_RETURN_IF_ERROR(
          PrepareAttentionMasks(prefill_input_buffers, start_step,
                                /*steps=*/prefill_length + input_idx,
                                RingBufferAttentionMaskMode::kPrefill));
      if (gpu_optimized_single_buffer_cache_) {
        LITERT_RETURN_IF_ERROR(
            prefill_signatures_.input_int32_param.has_value());
        ABSL_RETURN_IF_ERROR(FillSingleBufferCacheParamTensor(
            prefill_input_buffers[prefill_signatures_.input_int32_param
                                      .value()],
            start_step, ids.size()));
      }
    }

    // Add the last token of the current input as a pending input token, to be
    // used in the next prefill or decode. Look up or slice its embeddings now
    // so multimodal embeddings are consumed in the correct order.
    auto last_input_token = std::make_shared<TokenData>(ids.back());
    if (!use_token_as_lookup) {
      ABSL_RETURN_IF_ERROR(PopulateLastTokenEmbedding(
          last_input_token->id(), ids.size(), embedding_lookup_.get(), inputs,
          GetEmbeddingsFromInputs, last_input_token->mutable_embedding()));
      if (use_per_layer_embedding) {
        const int history_size = static_cast<int>(GetTokenWindowSize(
                                     per_layer_embedding_lookup_.get())) -
                                 1;
        const std::vector<int> preceding_tokens = GetPrecedingTokens(
            llm_context_->processed_context().processed_tokens(), history_size);
        ABSL_RETURN_IF_ERROR(PopulateLastTokenEmbedding(
            last_input_token->id(), ids.size(),
            per_layer_embedding_lookup_.get(), inputs,
            GetPerLayerEmbeddingsFromInputs,
            last_input_token->mutable_per_layer_embedding(), preceding_tokens));
      }
    }
    // Add the last input token to the pending input token list.
    ABSL_RETURN_IF_ERROR(
        llm_context_->processed_context()
            .processed_tokens()
            .AddPendingInputToken({std::move(last_input_token)}));
    ++llm_context_->runtime_state().current_step;
    if (prefill_signatures_.input_mrope_positions.has_value()) {
      if (!mrope_positions.empty()) {
        llm_context_->runtime_state().pending_mrope_pos =
            mrope_positions.back();
      } else {
        llm_context_->runtime_state().pending_mrope_pos.reset();
      }
    }
    if (skip_prefill) {
      return absl::OkStatus();
    }
  }
  return BindTensorsAndRunPrefill(prefill_signature, prefill_input_buffers,
                                  prefill_output_buffers, async);
}

absl::Status LlmLiteRtCompiledModelExecutorBase::BindTensorsAndRunPrefill(
    absl::string_view prefill_signature,
    absl::flat_hash_map<absl::string_view, TensorBuffer>& prefill_input_buffers,
    absl::flat_hash_map<absl::string_view, TensorBuffer>&
        prefill_output_buffers,
    bool async) {
  absl::flat_hash_map<absl::string_view, TensorBuffer> input_buffers;
  for (const auto& [input_name, input_buffer] : prefill_input_buffers) {
    LITERT_ASSIGN_OR_RETURN(auto input_buffer_dup, input_buffer.Duplicate());
    input_buffers.insert_or_assign(input_name, std::move(input_buffer_dup));
  }

  LitertState* litert_state = nullptr;
  if (state_ != nullptr) {
    litert_state = dynamic_cast<LitertState*>(state_.get());
    RET_CHECK(litert_state != nullptr);
  }

  absl::flat_hash_map<absl::string_view, TensorBuffer> output_buffers;

  if (litert_state != nullptr) {
    LITERT_ASSIGN_OR_RETURN(
        auto state_buffers,
        litert_state->GetStateBuffers(*compiled_model_, prefill_signature));
    for (auto& [name, buffer] : state_buffers.input_buffers) {
      input_buffers.insert_or_assign(name, std::move(buffer));
    }
    for (auto& [name, buffer] : state_buffers.output_buffers) {
      buffer.ClearEvent();
      output_buffers.insert_or_assign(name, std::move(buffer));
    }
  }
  // Bind non-KV-cache output buffers to the final output buffers map.
  // Duplicate buffer handles and clear completion events so they are ready
  // for the upcoming graph execution.
  for (const auto& [output_name, output_buffer] : prefill_output_buffers) {
    LITERT_ASSIGN_OR_RETURN(auto output_buffer_dup, output_buffer.Duplicate());
    output_buffer_dup.ClearEvent();
    output_buffers.insert_or_assign(output_name, std::move(output_buffer_dup));
  }

  ABSL_RETURN_IF_ERROR(
      RunSignature(prefill_signature, input_buffers, output_buffers, async));
  if (litert_state != nullptr) {
    litert_state->CommitRun();
  }
  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::RunSignature(
    absl::string_view signature,
    absl::flat_hash_map<absl::string_view, TensorBuffer>& input_buffers,
    absl::flat_hash_map<absl::string_view, TensorBuffer>& output_buffers,
    bool async) {
  // Tracks whether the internal-only LoRA manager bound an active adapter so
  // OSS builds (where the block below is stripped) still bind zero buffers.
  bool bound_active_lora = false;
  if (!bound_active_lora) {
    ABSL_RETURN_IF_ERROR(BindZeroLoRABuffers(signature, input_buffers));
  }

  ABSL_ASSIGN_OR_RETURN(const int current_step, GetCurrentStep());
  if (pre_graph_run_callback_) {
    pre_graph_run_callback_(signature, current_step, input_buffers);
  }

  // The options of SetRunOptions() replace the ones built from the executor
  // settings.
  ABSL_ASSIGN_OR_RETURN(std::optional<litert::Options> run_options,
                        CreateRunOptions(run_options_factory_));
  if (!run_options.has_value()) {
    run_options.emplace(GetRunOptions());
  }
  if (async) {
    LITERT_RETURN_IF_ERROR(compiled_model_->RunAsync(
        signature, input_buffers, output_buffers, async, &*run_options));
  } else {
    LITERT_RETURN_IF_ERROR(compiled_model_->Run(signature, input_buffers,
                                                output_buffers, &*run_options));
  }

  if (post_graph_run_callback_) {
    post_graph_run_callback_(signature, current_step, output_buffers);
  }

  return absl::OkStatus();
}

LlmLiteRtVerifier::PassRunner
LlmLiteRtCompiledModelExecutorBase::CreateVerifyPassRunner() {
  using BufferMap = absl::flat_hash_map<absl::string_view, TensorBuffer>;
  return [this](absl::string_view signature_key, BufferMap& input_buffers,
                BufferMap& output_buffers) {
    return RunSignature(signature_key, input_buffers, output_buffers,
                        /*async=*/true);
  };
}

absl::StatusOr<ProcessedTokens::StepAndToken>
LlmLiteRtCompiledModelExecutorBase::GetTokenToDecode(
    const ExecutorInputs& inputs) {
  ABSL_RETURN_IF_ERROR(RollBackProcessedTokens());

  if (inputs.GetTextDataPtr().ok()) {
    LITERT_ASSIGN_OR_RETURN(auto token_ids_buffer, inputs.GetTextTokenIdsPtr());
    auto input_tensor_size = token_ids_buffer->PackedSize();
    if (input_tensor_size && *input_tensor_size != 0) {
      int output_heads = 1;
      if (llm_context_->runtime_config().output_heads.has_value()) {
        output_heads = llm_context_->runtime_config().output_heads.value();
      }
      // Input token ids provided, so use it regardless of whether next input
      // token id is set.
      RET_CHECK_EQ(*input_tensor_size, output_heads * sizeof(int32_t));
      LITERT_ASSIGN_OR_RETURN(
          auto ids, ReferTensorBufferAsSpan<int32_t>(*token_ids_buffer));
      if (ids[0] >= 0) {
        // If the input token id is >= 0, it means the input token is provided
        // by the user. In this case, we should invalidate the pending input
        // token and add the input token as a pending input token.
        llm_context_->processed_context()
            .processed_tokens()
            .InvalidatePendingInputToken();
        std::vector<std::shared_ptr<TokenData>> token;
        token.reserve(output_heads);
        for (int i = 0; i < output_heads; ++i) {
          token.push_back(std::make_shared<TokenData>(ids[i]));
        }
        ABSL_RETURN_IF_ERROR(llm_context_->processed_context()
                                 .processed_tokens()
                                 .AddPendingInputToken(token));
      }
    }
  }

  // If multimodal embeddings (such as vision or audio embeddings) are provided
  // directly in the input, extract them and populate a pending input token to
  // be consumed during decoding.
  auto embeddings = GetEmbeddingsFromInputs(inputs);
  if (embeddings.ok() && embeddings->first != nullptr) {
    auto& emb_buffer = *embeddings->first;
    LITERT_ASSIGN_OR_RETURN(auto lock,
                            TensorBufferScopedLock::Create<const float>(
                                emb_buffer, TensorBuffer::LockMode::kRead));
    LITERT_ASSIGN_OR_RETURN(auto size, emb_buffer.Size());
    int num_floats = size / sizeof(float);
    std::vector<float> emb_vec(lock.second, lock.second + num_floats);
    auto token = std::make_shared<TokenData>(
        embeddings->second, std::move(emb_vec), std::vector<float>{});
    llm_context_->processed_context()
        .processed_tokens()
        .InvalidatePendingInputToken();
    ABSL_RETURN_IF_ERROR(llm_context_->processed_context()
                             .processed_tokens()
                             .AddPendingInputToken({token}));
  }

  // Here we must have a pending input token to decode that's either coming from
  // the previous prefill or decode, or we just added one from the inputs.
  const ProcessedTokens& processed_tokens =
      llm_context_->processed_context().processed_tokens();
  const auto& pending_tokens = processed_tokens.GetNextUnprocessedToken().token;
  for (size_t i = 0; i < pending_tokens.size(); ++i) {
    const auto& token = pending_tokens[i];
    // If the token has no embedding, we will look up the embedding for the
    // token here. This reduces the complexity for internal or external
    // sampling.
    if (signatures_.input_embeddings.has_value() &&
        token->mutable_embedding().empty()) {
      if (embedding_lookup_ == nullptr) {
        return absl::FailedPreconditionError(
            "Decode requires embedding_lookup_ when input_embeddings are used, "
            "but embedding_lookup_ is null.");
      }
      ABSL_RETURN_IF_ERROR(embedding_lookup_->LookupDecode(
          token->id(), token->mutable_embedding()));
      if (signatures_.input_per_layer_embeddings.has_value()) {
        if (per_layer_embedding_lookup_ == nullptr) {
          return absl::FailedPreconditionError(
              "Decode requires per_layer_embedding_lookup_ when required by "
              "signature, but per_layer_embedding_lookup_ is null.");
        }
        const int history_size = static_cast<int>(GetTokenWindowSize(
                                     per_layer_embedding_lookup_.get())) -
                                 1;
        if (history_size > 0) {
          std::vector<int> window =
              GetPrecedingTokens(processed_tokens, history_size,
                                 /*num_trailing_tokens_to_skip=*/1,
                                 /*candidate_index=*/static_cast<int>(i));
          window.push_back(token->id());
          ABSL_RETURN_IF_ERROR(per_layer_embedding_lookup_->LookupDecode(
              window, token->mutable_per_layer_embedding()));
        } else {
          ABSL_RETURN_IF_ERROR(per_layer_embedding_lookup_->LookupDecode(
              token->id(), token->mutable_per_layer_embedding()));
        }
      }
    }
  }
  return llm_context_->processed_context()
      .processed_tokens()
      .GetNextUnprocessedToken();
}

absl::Status
LlmLiteRtCompiledModelExecutorBase::ConsumePendingOrAddProcessedToken(
    const std::vector<std::shared_ptr<TokenData>>& token) {
  auto status = llm_context_->processed_context()
                    .processed_tokens()
                    .MarkPendingInputTokenAsProcessed();
  if (status.ok() || status.code() != absl::StatusCode::kNotFound) {
    return status;
  }

  // If the pending input token was not used, we should add the token to the
  // processed tokens.
  std::vector<int> processed_tokens;
  int output_heads = 1;
  if (llm_context_->runtime_config().output_heads.has_value()) {
    output_heads = llm_context_->runtime_config().output_heads.value();
  }
  processed_tokens.reserve(output_heads);
  for (const auto& t : token) {
    processed_tokens.push_back(t->id());
  }
  llm_context_->processed_context().processed_tokens().AddProcessedTokens(
      processed_tokens);
  ++llm_context_->runtime_state().current_step;
  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::DecodeInternal(
    const std::vector<std::shared_ptr<TokenData>>& token,
    TensorBuffer& output_logits) {
  int step = llm_context_->runtime_state().current_step - 1;
  if (sampler_ && sampler_->HandlesInput()) {
    // The sampler has already been running decode for this step. Check if
    // output_logits is the one used last time, i.e. by
    // BindTensorsAndRunDecodeStatic().
    LITERT_RETURN_IF_ERROR(
        output_logits.Get() ==
        decode_output_buffers_[signatures_.output_logits].Get());
    return absl::OkStatus();
  }

  const bool use_token_as_lookup = !signatures_.input_tokens.empty();
  const bool use_per_layer_embedding =
      signatures_.input_per_layer_embeddings.has_value();

  // Fill the input buffers with scoped locks.
  if (use_token_as_lookup) {
    ABSL_RETURN_IF_ERROR(FillInputBufferWithToken(
        token, decode_input_buffers_[signatures_.input_tokens],
        /*is_per_layer_embedding=*/false, /*write_token_id=*/true));
  } else {
    if (!signatures_.input_embeddings.has_value()) {
      return absl::InvalidArgumentError(
          "Input tokens or embeddings must be provided.");
    }
    ABSL_RETURN_IF_ERROR(FillInputBufferWithToken(
        token, decode_input_buffers_[signatures_.input_embeddings.value()]));
    if (use_per_layer_embedding) {
      ABSL_RETURN_IF_ERROR(FillInputBufferWithToken(
          token,
          decode_input_buffers_[signatures_.input_per_layer_embeddings.value()],
          /*is_per_layer_embedding=*/true));
    }
  }

  {
    LITERT_ASSIGN_OR_RETURN(
        auto input_pos_type,
        decode_input_buffers_[signatures_.input_positions].TensorType());
    LITERT_ASSIGN_OR_RETURN(
        auto input_pos_lock_and_addr,
        TensorBufferScopedLock::Create(
            decode_input_buffers_[signatures_.input_positions],
            TensorBuffer::LockMode::kWrite));
    auto* input_pos_ptr = static_cast<int32_t*>(input_pos_lock_and_addr.second);
    if (input_pos_type.Layout().Dimensions()[0] == 1) {
      *input_pos_ptr = step;
    } else {
      int output_heads = 1;
      if (llm_context_->runtime_config().output_heads.has_value()) {
        output_heads = llm_context_->runtime_config().output_heads.value();
      }
      RET_CHECK_EQ(input_pos_type.Layout().Dimensions()[0], output_heads);
      LITERT_ASSIGN_OR_RETURN(
          auto input_pos_size,
          decode_input_buffers_[signatures_.input_positions].PackedSize());
      size_t offset = input_pos_size / output_heads / sizeof(int32_t);
      for (int i = 0; i < output_heads; ++i) {
        input_pos_ptr[i * offset] = step;
      }
    }
  }

  {
    auto& runtime_state = llm_context_->runtime_state();
    const std::optional<MropePosition> pending_mrope =
        runtime_state.pending_mrope_pos;
    // Always clear pending_mrope_pos on decode so asymmetric prefill/decode
    // signatures cannot leak stale pending positions.
    runtime_state.pending_mrope_pos.reset();
    if (signatures_.input_mrope_positions.has_value()) {
      auto& mrope_buf =
          decode_input_buffers_[*signatures_.input_mrope_positions];
      ABSL_ASSIGN_OR_RETURN(const size_t stride,
                            ValidateMropeBuffer(mrope_buf));
      LITERT_ASSIGN_OR_RETURN(
          auto mrope_lock_and_addr,
          TensorBufferScopedLock::Create(mrope_buf,
                                         TensorBuffer::LockMode::kWrite));
      auto* mrope_ptr = static_cast<int32_t*>(mrope_lock_and_addr.second);
      const int32_t default_pos = step + runtime_state.mrope_position_delta;
      const MropePosition mrope_pos = pending_mrope.value_or(
          MropePosition{default_pos, default_pos, default_pos});
      for (size_t i = 0; i < stride; ++i) {
        mrope_ptr[0 * stride + i] = mrope_pos.t;
        mrope_ptr[1 * stride + i] = mrope_pos.h;
        mrope_ptr[2 * stride + i] = mrope_pos.w;
      }
      if (step >= 0) {
        while (static_cast<int>(runtime_state.mrope_pos_history.size()) <
               step) {
          const int32_t p =
              static_cast<int32_t>(runtime_state.mrope_pos_history.size()) +
              runtime_state.mrope_position_delta;
          runtime_state.mrope_pos_history.push_back(MropePosition{p, p, p});
        }
        if (static_cast<int>(runtime_state.mrope_pos_history.size()) == step) {
          runtime_state.mrope_pos_history.push_back(mrope_pos);
        } else {
          runtime_state.mrope_pos_history[step] = mrope_pos;
        }
        if (static_cast<int>(runtime_state.mrope_delta_after_step.size()) <=
            step) {
          runtime_state.mrope_delta_after_step.resize(
              step + 1, runtime_state.mrope_position_delta);
        }
        runtime_state.mrope_delta_after_step[step] =
            runtime_state.mrope_position_delta;
      }
    }
  }

  ABSL_RETURN_IF_ERROR(
      PrepareAttentionMasks(decode_input_buffers_, step, /*steps=*/1,
                            RingBufferAttentionMaskMode::kDecode));
  if (gpu_optimized_single_buffer_cache_) {
    LITERT_RETURN_IF_ERROR(signatures_.input_int32_param.has_value());
    ABSL_RETURN_IF_ERROR(FillSingleBufferCacheParamTensor(
        decode_input_buffers_[signatures_.input_int32_param.value()], step, 1));
  }

  return BindTensorsAndRunDecode(&output_logits);
}

absl::Status LlmLiteRtCompiledModelExecutorBase::PrepareAttentionMasks(
    absl::flat_hash_map<absl::string_view, TensorBuffer>& input_buffers,
    int start_timestep, int steps,
    RingBufferAttentionMaskMode local_mask_mode) {
  const ModelSignatures& signatures =
      local_mask_mode == RingBufferAttentionMaskMode::kPrefill
          ? prefill_signatures_
          : signatures_;
  const AttentionMaskParams attn_params =
      GetAttentionMaskParams(executor_metadata_);
  const TensorBuffer* attn_mask_buffer =
      FindBufferOrNull(input_buffers, signatures.input_attn_mask);
  const TensorBuffer* attn_mask_local_buffer =
      FindBufferOrNull(input_buffers, signatures.input_attn_mask_local);
  const bool skip_cpu_global_causal_mask = ShouldSkipGlobalCausalAttentionMask(
      executor_settings_.GetBackend(), gpu_optimized_single_buffer_cache_,
      signatures, attn_params, attn_mask_buffer, attn_mask_local_buffer);
  if (!signatures.input_attn_mask.has_value() || skip_cpu_global_causal_mask) {
    return absl::OkStatus();
  }

  const bool needs_token_ids =
      attn_params.global_type ==
          proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL ||
      (signatures.input_attn_mask_local.has_value() &&
       attn_params.local_type ==
           proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL);
  std::vector<std::vector<int>> tokens_copy;
  std::optional<absl::Span<const int>> token_ids_span = std::nullopt;
  if (needs_token_ids) {
    tokens_copy =
        llm_context_->processed_context().processed_tokens().GetCopyOfTokens();
    token_ids_span = tokens_copy.empty() ? absl::Span<const int>()
                                         : absl::MakeConstSpan(tokens_copy[0]);
  }

  ABSL_RETURN_IF_ERROR(InitializeAndFillAttentionMask(
      input_buffers[*signatures.input_attn_mask], use_fp16_precision_,
      start_timestep, steps, attn_params.global_type, token_ids_span));
  if (signatures.input_attn_mask_local.has_value()) {
    ABSL_RETURN_IF_ERROR(InitializeAndFillAttentionMask(
        input_buffers[*signatures.input_attn_mask_local], use_fp16_precision_,
        start_timestep, steps, attn_params.local_type, token_ids_span,
        attn_params.sliding_window_size, local_mask_mode));
  }
  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::BindTensorsAndRunDecode(
    TensorBuffer* output_logits) {
  int output_heads = 1;
  if (llm_context_->runtime_config().output_heads.has_value()) {
    output_heads = llm_context_->runtime_config().output_heads.value();
  }
  StateInterface* active_state =
      (output_heads > 1) ? decode_state_.get() : state_.get();
  RET_CHECK(active_state != nullptr);

  auto* litert_state = dynamic_cast<LitertState*>(active_state);
  RET_CHECK(litert_state != nullptr);

  bool has_active_lora = false;

  const auto logits_it = decode_output_buffers_.find(signatures_.output_logits);
  const bool uses_default_logits =
      output_logits == nullptr ||
      (logits_it != decode_output_buffers_.end() &&
       output_logits->Get() == logits_it->second.Get());
  const bool can_use_cached_plan =
      output_heads == 1 && !has_active_lora && !pre_graph_run_callback_ &&
      !post_graph_run_callback_ && !run_options_factory_ &&
      uses_default_logits && !litert_state->HasDynamicShapes();

  if (can_use_cached_plan) {
    auto handles_match = [](const auto& map, const auto& saved) -> bool {
      if (map.size() != saved.size()) return false;
      for (const auto& [name, ptr] : saved) {
        auto it = map.find(name);
        if (it == map.end() || it->second.Get() != ptr) return false;
      }
      return true;
    };
    if (!cached_decode_plan_.has_value() ||
        cached_decode_plan_->state != litert_state ||
        !handles_match(decode_input_buffers_,
                       cached_decode_plan_->input_handles) ||
        !handles_match(decode_output_buffers_,
                       cached_decode_plan_->output_handles)) {
      cached_decode_plan_.reset();
      // A state whose plan could not be built stays on the generic path below
      // until the next `InvalidateCachedDecodePlan()`, instead of rebuilding
      // (and failing) the plan on every decode step.
      if (decode_plan_unsupported_state_ != litert_state) {
        auto sig_idx =
            compiled_model_->GetSignatureIndex(kDecodeSignatureRunner);
        if (sig_idx.HasValue()) {
          CachedDecodePlan plan;
          plan.state = litert_state;
          plan.signature_index = *sig_idx;
          plan.input_handles.reserve(decode_input_buffers_.size());
          for (const auto& [name, buf] : decode_input_buffers_) {
            plan.input_handles.emplace_back(name, buf.Get());
          }
          plan.output_handles.reserve(decode_output_buffers_.size());
          for (const auto& [name, buf] : decode_output_buffers_) {
            plan.output_handles.emplace_back(name, buf.Get());
          }
          cached_decode_plan_ = std::move(plan);
        } else {
          decode_plan_unsupported_state_ = litert_state;
        }
      }
    }

    if (cached_decode_plan_.has_value()) {
      const int bank = litert_state->ActiveInputBankIndex();
      if (!cached_decode_plan_->populated[bank]) {
        ++cached_decode_plan_build_count_;
        absl::flat_hash_map<absl::string_view, TensorBuffer>
            decode_input_buffers;
        for (const auto& [input_name, input_buffer] : decode_input_buffers_) {
          LITERT_ASSIGN_OR_RETURN(auto input_buffer_dup,
                                  input_buffer.Duplicate());
          decode_input_buffers.insert_or_assign(input_name,
                                                std::move(input_buffer_dup));
        }
        absl::flat_hash_map<absl::string_view, TensorBuffer>
            decode_output_buffers;
        for (const auto& [output_name, output_buffer] :
             decode_output_buffers_) {
          auto output_buffer_dup = output_buffer.Duplicate();
          RET_CHECK(output_buffer_dup) << "Failed to duplicate output buffer.";
          decode_output_buffers.insert_or_assign(output_name,
                                                 std::move(*output_buffer_dup));
        }
        LITERT_ASSIGN_OR_RETURN(
            auto state_buffers,
            litert_state->GetStateBuffers(*compiled_model_,
                                          kDecodeSignatureRunner));
        for (auto& [name, buffer] : state_buffers.input_buffers) {
          decode_input_buffers.insert_or_assign(name, std::move(buffer));
        }
        for (auto& [name, buffer] : state_buffers.output_buffers) {
          decode_output_buffers.insert_or_assign(name, std::move(buffer));
        }
        ABSL_RETURN_IF_ERROR(
            BindZeroLoRABuffers(kDecodeSignatureRunner, decode_input_buffers));

        auto input_names =
            compiled_model_->GetSignatureInputNames(kDecodeSignatureRunner);
        auto output_names =
            compiled_model_->GetSignatureOutputNames(kDecodeSignatureRunner);
        if (input_names.HasValue() && output_names.HasValue()) {
          std::vector<TensorBuffer> ordered_inputs;
          ordered_inputs.reserve(input_names->size());
          bool all_found = true;
          for (absl::string_view name : *input_names) {
            auto it = decode_input_buffers.find(name);
            // A buffer that an earlier position took is a name that the
            // signature repeats: there is only one buffer for it.
            if (it == decode_input_buffers.end() || !it->second) {
              all_found = false;
              break;
            }
            ordered_inputs.push_back(std::move(it->second));
          }
          std::vector<TensorBuffer> ordered_outputs;
          if (all_found) {
            ordered_outputs.reserve(output_names->size());
            for (absl::string_view name : *output_names) {
              auto it = decode_output_buffers.find(name);
              // As above: a signature may repeat an output name.
              if (it == decode_output_buffers.end() || !it->second) {
                all_found = false;
                break;
              }
              ordered_outputs.push_back(std::move(it->second));
            }
          }
          if (all_found) {
            cached_decode_plan_->inputs[bank] = std::move(ordered_inputs);
            cached_decode_plan_->outputs[bank] = std::move(ordered_outputs);
            cached_decode_plan_->populated[bank] = true;
          } else {
            // A signature tensor that nothing binds, e.g. the KV cache inputs
            // that `LitertState::AllocationPolicy::kGpuOptimizedInplace` leaves
            // to the GPU delegate, or a name that the signature repeats. This
            // depends on the signature and on the state's allocation policy
            // only, so it holds for both banks. The partly emptied maps above
            // are local to this block: the generic path below builds its own.
            cached_decode_plan_.reset();
            decode_plan_unsupported_state_ = litert_state;
          }
        } else {
          cached_decode_plan_.reset();
          decode_plan_unsupported_state_ = litert_state;
        }
      }

      if (cached_decode_plan_.has_value() &&
          cached_decode_plan_->populated[bank]) {
        for (auto& output_buf : cached_decode_plan_->outputs[bank]) {
          if (output_buf.HasEvent()) {
            output_buf.ClearEvent();
          }
        }
        bool async = true;
        // Keep in sync with `GetRunOptions()`: it only fills in options on
        // Apple platforms (Metal residency set). Elsewhere it returns empty
        // options, so none are passed, which makes LiteRT use the compile-time
        // options and saves creating an options object per token. If
        // `GetRunOptions()` starts setting options on another platform, pass
        // them here as well.
#if defined(__APPLE__)
        litert::Options run_options = GetRunOptions();
        LITERT_RETURN_IF_ERROR(compiled_model_->RunAsync(
            cached_decode_plan_->signature_index,
            cached_decode_plan_->inputs[bank],
            cached_decode_plan_->outputs[bank], async, &run_options));
#else
        LITERT_RETURN_IF_ERROR(compiled_model_->RunAsync(
            cached_decode_plan_->signature_index,
            cached_decode_plan_->inputs[bank],
            cached_decode_plan_->outputs[bank], async));
#endif
        litert_state->CommitRun();
        return absl::OkStatus();
      }
    }
  }

  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_input_buffers;
  for (const auto& [input_name, input_buffer] : decode_input_buffers_) {
    LITERT_ASSIGN_OR_RETURN(auto input_buffer_dup, input_buffer.Duplicate());
    decode_input_buffers.insert_or_assign(input_name,
                                          std::move(input_buffer_dup));
  }

  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_output_buffers;
  for (const auto& [output_name, output_buffer] : decode_output_buffers_) {
    // LITERT_ASSIGN_OR_RETURN() causes a compilation error on windows.
    auto output_buffer_dup =
        output_logits && output_name == signatures_.output_logits
            ? output_logits->Duplicate()
            : output_buffer.Duplicate();
    RET_CHECK(output_buffer_dup) << "Failed to duplicate output buffer.";
    output_buffer_dup->ClearEvent();
    decode_output_buffers.insert_or_assign(output_name,
                                           std::move(*output_buffer_dup));
  }

  LITERT_ASSIGN_OR_RETURN(
      auto state_buffers,
      litert_state->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  for (auto& [name, buffer] : state_buffers.input_buffers) {
    decode_input_buffers.insert_or_assign(name, std::move(buffer));
  }
  for (auto& [name, buffer] : state_buffers.output_buffers) {
    buffer.ClearEvent();
    decode_output_buffers.insert_or_assign(name, std::move(buffer));
  }

  ABSL_RETURN_IF_ERROR(RunSignature(kDecodeSignatureRunner,
                                    decode_input_buffers, decode_output_buffers,
                                    /*async=*/true));
  litert_state->CommitRun();
  return absl::OkStatus();
}

int LlmLiteRtCompiledModelExecutorBase::BindTensorsAndRunDecodeStatic(
    void* arg) {
  auto self = static_cast<LlmLiteRtCompiledModelExecutorBase*>(arg);
  // Run decode with default output_logits.
  auto status = self->BindTensorsAndRunDecode(/*output_logits=*/nullptr);
  if (!status.ok()) {
    ABSL_LOG(ERROR) << "Failed to bind tensors and run decode: " << status;
  }
  return status.raw_code();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::PrepareFirstDecode() {
  if (llm_context_->runtime_state().ran_decode && !force_prepare_needed_) {
    return absl::OkStatus();
  }
  force_prepare_needed_ = false;
  // Mark that we have run decode at least once.
  llm_context_->runtime_state().ran_decode = true;

  int output_heads = 1;
  if (llm_context_->runtime_config().output_heads.has_value()) {
    output_heads = llm_context_->runtime_config().output_heads.value();
  }

  if (output_heads <= 1) {
    return absl::OkStatus();
  }

  LITERT_RETURN_IF_ERROR(llm_context_->processed_context()
                             .processed_tokens()
                             .BroadcastTokenCandidates(output_heads));

  RET_CHECK(state_ != nullptr);
  RET_CHECK(decode_state_ != nullptr);
  LITERT_RETURN_IF_ERROR(decode_state_->BroadcastAndCopyFrom(*state_));

  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::EnsureMtpDrafterLoaded() {
  if (mtp_drafter_ != nullptr) {
    return absl::OkStatus();
  }
  if (resources_ == nullptr) {
    return absl::FailedPreconditionError(
        "Cannot lazily load MTP drafter: ModelResources is not available.");
  }
  int output_heads = 1;
  if (llm_context_->runtime_config().output_heads.has_value()) {
    output_heads = llm_context_->runtime_config().output_heads.value();
  }
  RET_CHECK_EQ(output_heads, 1)
      << "Speculative decoding (MTP) only supports a single output head.";
  ABSL_ASSIGN_OR_RETURN(
      mtp_drafter_,
      CreateMtpDrafter(env_, *resources_, executor_settings_, *compiled_model_,
                       embedding_lookup_.get(),
                       per_layer_embedding_lookup_.get(), executor_metadata_,
                       CreateVerifyPassRunner(),
                       /*compiled_mtp_drafter_model=*/nullptr));
  mtp_drafter_->SetRunOptionsFactory(&run_options_factory_);
  // Speculative rounds sample and verify on their own, so the sampler must no
  // longer start the next decode step by itself.
  if (sampler_handles_input_) {
    sampler_handles_input_ = false;
    if (sampler_ != nullptr && sampler_->HandlesInput()) {
      ABSL_RETURN_IF_ERROR(SetSamplerInputHandling(/*reset=*/true));
    }
  }
  return MaybeUpdateVerifierSamplerConfig();
}

absl::Status
LlmLiteRtCompiledModelExecutorBase::MaybeUpdateVerifierSamplerConfig() {
  if (mtp_drafter_ == nullptr || sampler_ == nullptr) {
    return absl::OkStatus();
  }
  return mtp_drafter_->UpdateVerifierSamplerConfig(GetVerifierSamplerParams());
}

proto::SamplerParameters
LlmLiteRtCompiledModelExecutorBase::GetVerifierSamplerParams() const {
  return ResolveExecutorSamplerParams(
      llm_context_->runtime_config().sampler_params);
}

absl::Status LlmLiteRtCompiledModelExecutorBase::CheckRandomState(
    const RandomState* absl_nullable random_state, float lenience) const {
  if (random_state == nullptr &&
      (SamplingDrawsUniforms(GetVerifierSamplerParams()) || lenience > 0.0f)) {
    return absl::FailedPreconditionError(
        "Sampling that isn't greedy, and lenient speculative decoding, need "
        "the session's random state (`ExecutorDecodeParams::SetRandomState`).");
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<std::vector<int>>>
LlmLiteRtCompiledModelExecutorBase::Decode() {
  return Decode(ExecutorDecodeParams());
}

absl::StatusOr<std::vector<std::vector<int>>>
LlmLiteRtCompiledModelExecutorBase::Decode(
    const ExecutorDecodeParams& decode_params) {
  // The NVIDIA decode step that feeds itself runs no steps ahead past them.
  if (executor_settings_.GetBackend() == Backend::NPU) {
    TellNvidiaDecodeBudget(env_, decode_params.GetMaxNumTokensToEmit());
  }

  // The drafter can only continue from its own last verified state if the
  // previous step was a successful MTP round. Invalidate the flag up front so
  // that every error exit below leaves it cleared; it is set again only after
  // a fully committed speculative round.
  const bool was_mtp_primed = mtp_primed_;
  mtp_primed_ = false;

  // Plain steps and MTP rounds sample with the session's random state.
  RandomState* random_state = decode_params.GetRandomState();

  ABSL_ASSIGN_OR_RETURN(
      SpeculativeDecodingController::Decision speculation,
      speculative_decoding_controller_.Decide(
          decode_params.GetSpeculativeDecodingConfig().mode,
          /*drafter_loaded=*/mtp_drafter_ != nullptr,
          /*load_drafter=*/[this] { return EnsureMtpDrafterLoaded(); },
          llm_context_->runtime_config().sampler_params));
  const bool drafter_is_primed =
      llm_context_->runtime_state().ran_decode && was_mtp_primed;
  // A speculative round advances the current step by up to
  // `num_draft_steps() + 1` tokens: the drafted tokens plus one from the
  // verifier. If the drafter is not primed, the round first runs a plain decode
  // step to produce the activations the drafter needs, which adds one more
  // token. Near the end of the context window, decode plainly instead of going
  // past it. Such steps are not reported to the adaptive policy.
  if (speculation.speculate) {
    if (signatures_.input_mrope_positions.has_value() ||
        prefill_signatures_.input_mrope_positions.has_value()) {
      return absl::UnimplementedError(
          "Speculative decoding is not yet supported for 3D mRoPE models.");
    }
    const int max_round_tokens =
        mtp_drafter_->num_draft_steps() + (drafter_is_primed ? 1 : 2);
    const int remaining_tokens =
        static_cast<int>(executor_settings_.GetMaxNumTokens()) -
        llm_context_->runtime_state().current_step;
    if (max_round_tokens > remaining_tokens) {
      speculation = SpeculativeDecodingController::Decision();
    }
  }
  const bool enable_mtp_drafter = speculation.speculate;
  const float lenience =
      enable_mtp_drafter
          ? decode_params.GetSpeculativeDecodingConfig().lenience.value_or(0.0f)
          : 0.0f;
  ABSL_RETURN_IF_ERROR(CheckRandomState(random_state, lenience));

  std::vector<std::vector<int>> output_tokens_vector;
  absl::Duration step_elapsed;
  if (!enable_mtp_drafter) {
    const absl::Time plain_start = absl::Now();
    ABSL_ASSIGN_OR_RETURN(auto decoded_logits,
                          DecodeLogitsImpl(ExecutorInputs(), decode_params));
    std::optional<TensorBuffer> transient_output_tokens;
    TensorBuffer* output_tokens_ptr = nullptr;
    {
      LITERT_ASSIGN_OR_RETURN(auto decoded_logits_type,
                              decoded_logits.TensorType());
      auto dimensions = decoded_logits_type.Layout().Dimensions();
      // Shape of decoded_logits is [batch_size, Token_length, vocab_size].
      RET_CHECK_EQ(dimensions.size(), 3);
      if (dimensions[0] == 1 && dimensions[1] == 1) {
        if (!decode_output_tokens_.has_value()) {
          LITERT_ASSIGN_OR_RETURN(decode_output_tokens_,
                                  CreateTensorBuffer<int>({1, 1}));
        }
        output_tokens_ptr = &*decode_output_tokens_;
      } else {
        LITERT_ASSIGN_OR_RETURN(
            transient_output_tokens,
            CreateTensorBuffer<int>({dimensions[0], dimensions[1]}));
        output_tokens_ptr = &*transient_output_tokens;
      }
    }
    ABSL_RETURN_IF_ERROR(
        SampleLogits(decoded_logits, *output_tokens_ptr, random_state));
    LITERT_ASSIGN_OR_RETURN(output_tokens_vector,
                            CopyFromTensorBuffer2D<int>(*output_tokens_ptr));
    step_elapsed = absl::Now() - plain_start;
    executor_stats_.AccumulatePlainStep(step_elapsed);
  } else {
    const absl::Time round_start = absl::Now();
    absl::Duration priming_time = absl::ZeroDuration();

    ABSL_RETURN_IF_ERROR(mtp_drafter_->SetLenience(lenience));

    // MTP keeps an internal state of the last time it was called and will
    // use those projected activations to kick off the next draft steps. As
    // such, we need to do a single decode step on the first decode call after
    // prefill and provide the projected activations to the MTP drafted only
    // once.
    StateInterface* active_state = state_.get();
    RET_CHECK(active_state != nullptr);

    ConstrainedDecoder* constrained_decoder =
        decode_params.GetConstrainedDecoder();

    if (drafter_is_primed) {
      ABSL_ASSIGN_OR_RETURN(auto step_and_token,
                            GetTokenToDecode(ExecutorInputs()));
      ABSL_RETURN_IF_ERROR(
          ConsumePendingOrAddProcessedToken(step_and_token.token));
      // Output: [Batch, drafted and verified tokens]
      LITERT_ASSIGN_OR_RETURN(
          output_tokens_vector,
          mtp_drafter_->Draft(step_and_token.step,
                              step_and_token.token[0]->id(),
                              /*activations=*/std::nullopt, *active_state,
                              random_state, constrained_decoder));
      RET_CHECK_EQ(output_tokens_vector.size(), 1);
      llm_context_->runtime_state().current_step +=
          output_tokens_vector[0].size();
    } else {
      int token_id = -1;
      // The priming decode is a plain step: it is recorded as one so that the
      // MTP round stats below cover only the speculative round itself.
      const absl::Time priming_start = absl::Now();
      {
        ABSL_ASSIGN_OR_RETURN(
            auto decoded_logits,
            DecodeLogitsImpl(ExecutorInputs(), decode_params));
        LITERT_ASSIGN_OR_RETURN(auto decoded_logits_type,
                                decoded_logits.TensorType());
        auto dimensions = decoded_logits_type.Layout().Dimensions();
        // Shape of decoded_logits is [batch_size, Token_length, vocab_size].
        RET_CHECK_EQ(dimensions.size(), 3);
        LITERT_ASSIGN_OR_RETURN(
            auto output_tokens,
            CreateTensorBuffer<int>({dimensions[0], dimensions[1]}));
        ABSL_RETURN_IF_ERROR(
            SampleLogits(decoded_logits, output_tokens, random_state));
        LITERT_ASSIGN_OR_RETURN(output_tokens_vector,
                                CopyFromTensorBuffer2D<int>(output_tokens));
        RET_CHECK_EQ(output_tokens_vector.size(), 1);
        RET_CHECK_EQ(output_tokens_vector[0].size(), 1);
        token_id = output_tokens_vector[0][0];
      }
      priming_time = absl::Now() - priming_start;
      executor_stats_.AccumulatePlainStep(priming_time);

      RET_CHECK(decode_output_buffers_.contains("activations"));
      LITERT_ASSIGN_OR_RETURN(
          auto activations, decode_output_buffers_["activations"].Duplicate());
      // Note: Position remains the same as the prefill step. However,
      // current_step is incremented in DecodeLogits and as such needs to be
      // decremented.
      LITERT_ASSIGN_OR_RETURN(
          output_tokens_vector,
          mtp_drafter_->Draft(llm_context_->runtime_state().current_step - 1,
                              token_id, std::move(activations), *active_state,
                              random_state, constrained_decoder));
      llm_context_->runtime_state().current_step +=
          output_tokens_vector[0].size();
      output_tokens_vector[0].insert(output_tokens_vector[0].begin(), token_id);
    }
    step_elapsed = absl::Now() - round_start;
    const auto& round_stats = mtp_drafter_->last_round_stats();
    executor_stats_.AccumulateMtpRound(
        round_stats.drafted_tokens, round_stats.accepted_tokens,
        round_stats.emitted_tokens, round_stats.drafting_time,
        round_stats.verify_time, step_elapsed - priming_time);
    executor_stats_.AccumulateMtpLenientAccepted(
        round_stats.lenient_accepted_tokens);
  }

  if (speculation.adaptive) {
    RET_CHECK(!output_tokens_vector.empty());
    const int64_t switches = speculative_decoding_controller_.Observe(
        speculation,
        /*tokens_emitted=*/static_cast<int>(output_tokens_vector[0].size()),
        step_elapsed);
    if (switches > 0) {
      executor_stats_.Accumulate(kMtpModeSwitchesMetric, switches);
    }
  }

  // Check for any invalid token ids and set them to zero, if any.
  bool has_invalid_output_token = false;
  for (int batch = 0; batch < output_tokens_vector.size(); ++batch) {
    for (int token_idx = 0; token_idx < output_tokens_vector[batch].size();
         ++token_idx) {
      if (output_tokens_vector[batch][token_idx] < 0) {
        has_invalid_output_token = true;
        output_tokens_vector[batch][token_idx] = 0;
      }
    }
  }
  if (has_invalid_output_token) {
    const auto& advanced_settings = executor_settings_.GetAdvancedSettings();
    if (advanced_settings.has_value() &&
        advanced_settings->error_on_invalid_sampled_token_id) {
      return absl::InternalError(
          "Invalid decode and sample result. The sampled token is negative. "
          "This is caused by invalid sampling or sampling from an invalid "
          "logits tensor, usually an overflowed logits tensor.");
    }
    ABSL_LOG(WARNING) << "Invalid decode and sample result. The sampled token "
                         "is casted to 0 to avoid crash.";
  }

  // Update context with the assumption that there is one output per head.
  // We must change this when doing drafter based decoding.
  std::vector<int> processed_tokens;
  std::vector<std::shared_ptr<TokenData>> pending_tokens;
  for (auto& output_head_tokens : output_tokens_vector) {
    for (int i = 0; i < output_head_tokens.size(); ++i) {
      // Last token is reserved as pending input token.
      if (i == output_head_tokens.size() - 1) {
        pending_tokens.push_back(
            std::make_shared<TokenData>(output_head_tokens[i]));
      } else {
        processed_tokens.push_back(output_head_tokens[i]);
      }
    }
  }
  if (!processed_tokens.empty()) {
    llm_context_->processed_context().processed_tokens().AddProcessedTokens(
        processed_tokens);
  }
  ABSL_RETURN_IF_ERROR(
      llm_context_->processed_context().processed_tokens().AddPendingInputToken(
          pending_tokens));

  mtp_primed_ = enable_mtp_drafter;
  return output_tokens_vector;
}

absl::Status LlmLiteRtCompiledModelExecutorBase::Decode(
    const ExecutorInputs& inputs, TensorBuffer& output_logits) {
  const absl::Time start = absl::Now();
  mtp_primed_ = false;
  ABSL_RETURN_IF_ERROR(PrepareFirstDecode());
  ABSL_ASSIGN_OR_RETURN(auto step_and_token, GetTokenToDecode(inputs));
  ABSL_RETURN_IF_ERROR(DecodeInternal(step_and_token.token, output_logits));
  ABSL_RETURN_IF_ERROR(ConsumePendingOrAddProcessedToken(step_and_token.token));
  ++llm_context_->runtime_state().current_step;
  executor_stats_.AccumulateLogitsStep(absl::Now() - start);
  return absl::OkStatus();
}

absl::StatusOr<TensorBuffer> LlmLiteRtCompiledModelExecutorBase::DecodeLogits(
    const ExecutorInputs& inputs) {
  return DecodeLogits(inputs, ExecutorDecodeParams());
}

absl::StatusOr<TensorBuffer> LlmLiteRtCompiledModelExecutorBase::DecodeLogits(
    const ExecutorInputs& inputs, const ExecutorDecodeParams& decode_params) {
  const absl::Time start = absl::Now();
  ABSL_ASSIGN_OR_RETURN(auto output_logits,
                        DecodeLogitsImpl(inputs, decode_params));
  executor_stats_.AccumulateLogitsStep(absl::Now() - start);
  return output_logits;
}

absl::StatusOr<TensorBuffer>
LlmLiteRtCompiledModelExecutorBase::DecodeLogitsImpl(
    const ExecutorInputs& inputs, const ExecutorDecodeParams& decode_params) {
  LITERT_ASSIGN_OR_RETURN(
      auto output_logits,
      decode_output_buffers_[signatures_.output_logits].Duplicate());

  bool last_run_is_decode = llm_context_->runtime_state().ran_decode;
  mtp_primed_ = false;
  ABSL_RETURN_IF_ERROR(PrepareFirstDecode());
  ABSL_ASSIGN_OR_RETURN(auto step_and_token, GetTokenToDecode(inputs));
  ABSL_RETURN_IF_ERROR(DecodeInternal(step_and_token.token, output_logits));
  ABSL_RETURN_IF_ERROR(ConsumePendingOrAddProcessedToken(step_and_token.token));

  if (ConstrainedDecoder* constrained_decoder =
          decode_params.GetConstrainedDecoder();
      constrained_decoder != nullptr && !step_and_token.token.empty()) {
    std::vector<int> current_token_ids;
    current_token_ids.reserve(step_and_token.token.size());
    for (const auto& token : step_and_token.token) {
      current_token_ids.push_back(token->id());
    }
    // Update constraint state only with decode ids.
    if (last_run_is_decode) {
      ABSL_RETURN_IF_ERROR(
          constrained_decoder->UpdateState(absl::MakeSpan(current_token_ids)));
    }
    // Process logits based on the current constraint state.
    ABSL_RETURN_IF_ERROR(constrained_decoder->ProcessLogits(output_logits));
  }

  ++llm_context_->runtime_state().current_step;

  const auto& advanced_settings = executor_settings_.GetAdvancedSettings();
  if (advanced_settings &&
      advanced_settings->num_logits_to_print_after_decode > 0) {
    LogTensor(output_logits,
              advanced_settings->num_logits_to_print_after_decode, "Logits")
        .IgnoreError();
  }
  return output_logits;
}

absl::StatusOr<std::string>
LlmLiteRtCompiledModelExecutorBase::GetPrefillSignatureKey() const {
  std::string prefill_signature_key;
  const auto& selected = executor_settings_.GetSelectedSignatures();
  for (int i = 0; i < compiled_model_->GetNumSignatures(); ++i) {
    LITERT_ASSIGN_OR_RETURN(auto sig, compiled_model_->GetSignature(i));
    absl::string_view key = sig.Key();
    if (absl::StartsWith(key, kPrefillSignatureRunner) &&
        (selected.empty() || absl::c_find(selected, key) != selected.end())) {
      prefill_signature_key = key;
      break;
    }
  }
  RET_CHECK(!prefill_signature_key.empty());
  return prefill_signature_key;
}

// static
ModelSignatures LlmLiteRtCompiledModelExecutorBase::GetPrefillModelSignatures(
    const CompiledModel* compiled_model,
    const ModelSignatures& decode_signatures) {
  if (compiled_model == nullptr) {
    return decode_signatures;
  }
  for (int i = 0; i < compiled_model->GetNumSignatures(); ++i) {
    auto signature = compiled_model->GetSignature(i);
    if (!signature ||
        !absl::StartsWith(signature->Key(), kPrefillSignatureRunner)) {
      continue;
    }
    auto prefill_signatures = GetModelSignaturesFromInputOutputNames(
        signature->InputNames(), signature->OutputNames(), /*strict=*/false);
    if (!prefill_signatures.ok() ||
        (prefill_signatures->input_tokens.empty() &&
         !prefill_signatures->input_embeddings.has_value())) {
      return decode_signatures;
    }
    // Prefill has no logits output, and decode has the outputs the executor
    // reads.
    prefill_signatures->output_logits = decode_signatures.output_logits;
    return *std::move(prefill_signatures);
  }
  return decode_signatures;
}

bool LlmLiteRtCompiledModelExecutorBase::DecodeTakesTokens() const {
  return !signatures_.input_tokens.empty() &&
         !signatures_.input_embeddings.has_value();
}

absl::StatusOr<std::unique_ptr<StateInterface>>
LlmLiteRtCompiledModelExecutorBase::CloneState() const {
  int output_heads = 1;
  if (llm_context_->runtime_config().output_heads.has_value()) {
    output_heads = llm_context_->runtime_config().output_heads.value();
  }
  StateInterface* active_state =
      (output_heads > 1) ? decode_state_.get() : state_.get();
  if (active_state == nullptr) {
    return nullptr;
  }
  return active_state->DeepCopy();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::RestoreState(
    std::unique_ptr<StateInterface> state) {
  mtp_primed_ = false;
  if (sampler_ != nullptr && sampler_->HandlesInput()) {
    ABSL_RETURN_IF_ERROR(SetSamplerInputHandling(/*reset=*/true));
  }
  if (state == nullptr) {
    return absl::OkStatus();
  }
  // Prefill always executes with batch size 1 (`state_`). When multi-candidate
  // decoding (`output_heads > 1`) is configured, decode allocates a separate
  // batched `decode_state_` (`GetBatchSize() == output_heads`) which
  // `CloneState()` snapshots; single-head decoding (`output_heads == 1`) leaves
  // `decode_state_` null and shares `state_` across prefill and decode.
  std::unique_ptr<StateInterface>& target =
      state->GetBatchSize() > 1 ? decode_state_ : state_;

  // Restore into the existing hardware state buffers in place instead of
  // swapping in the restored buffer objects:
  // - `CloneState()` snapshots shared NPU/DMA state buffers (`Ahwb`, `Ion`,
  //   `DmaBuf`, `FastRpc`) into host memory via `LitertState::DeepCopy()`, and
  //   hardware delegates must not lose their bound device buffer handles.
  // - GPU accelerators may prepare command buffers in advance
  //   (`SetNumStepsOfCommandBufferPreparations()`), which is only valid while
  //   the GPU resource bindings stay the same as in previous steps. Swapping
  //   the KV cache buffer objects on every context switch breaks that and,
  //   depending on the GPU backend, either re-records command buffers or
  //   replays command buffers bound to another context's KV cache.
  // CPU state buffers are swapped since no bindings are cached for them, and
  // so are GPU state buffers whose layout changed (e.g. a resized dynamic KV
  // cache), which the GPU accelerator detects as a binding change. Host memory
  // snapshots are always copied in place, even if their layout changed:
  // swapping them in would hand host buffers to the hardware delegate, so
  // `CopyContentsFrom()` returns an error for a layout mismatch instead.
  auto* current = dynamic_cast<LitertState*>(target.get());
  auto* restored = dynamic_cast<LitertState*>(state.get());
  if (current != nullptr && restored != nullptr && !current->IsHostMemory() &&
      (restored->IsHostMemory() || current->CanCopyContentsFrom(*restored))) {
    return current->CopyContentsFrom(*restored);
  }

  InvalidateCachedDecodePlan();
  target = std::move(state);
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<StateInterface>>
LlmLiteRtCompiledModelExecutorBase::CloneLocalOrRecurrentState() const {
  const int output_heads =
      llm_context_->runtime_config().output_heads.value_or(1);
  // `state_` always has batch size 1 and is used during `Prefill` and
  // single-candidate `Decode`. When `output_heads > 1`, `decode_state_` holds
  // the multi-candidate state (batch size `output_heads`) during `Decode`,
  // while `ran_decode` tracks whether the most recent step updated
  // `decode_state_` (`true`) or `state_` (`false`).
  const bool use_decode_state = output_heads > 1 &&
                                llm_context_->runtime_state().ran_decode &&
                                decode_state_ != nullptr;
  StateInterface* active_state =
      use_decode_state ? decode_state_.get() : state_.get();
  if (active_state == nullptr) {
    return nullptr;
  }
  return active_state->CopyLocalOrRecurrentState();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::RestoreLocalOrRecurrentState(
    std::unique_ptr<StateInterface> state) {
  mtp_primed_ = false;
  if (sampler_ != nullptr && sampler_->HandlesInput()) {
    ABSL_RETURN_IF_ERROR(SetSamplerInputHandling(/*reset=*/true));
  }
  if (state == nullptr) {
    return absl::OkStatus();
  }
  // Select the destination state container matching the saved state's batch
  // size (`state_` for batch size 1, `decode_state_` for multi-candidate
  // batch size > 1), independent of what `ran_decode` was before restoring.
  std::unique_ptr<StateInterface>& target =
      state->GetBatchSize() > 1 ? decode_state_ : state_;
  RET_CHECK(target != nullptr);
  return target->RestoreLocalOrRecurrentState(*state);
}

absl::StatusOr<std::unique_ptr<LlmContext>>
LlmLiteRtCompiledModelExecutorBase::CreateNewContext(
    std::optional<uint32_t> lora_id, RuntimeConfig runtime_config) const {
  std::unique_ptr<ProcessedContext> processed_context =
      std::make_unique<LlmProcessedContext>(lora_id, nullptr);

  return std::make_unique<LlmContext>(
      std::move(processed_context),
      std::make_unique<RuntimeConfig>(std::move(runtime_config)),
      std::make_unique<RuntimeState>());
}

absl::StatusOr<std::unique_ptr<LlmContext>>
LlmLiteRtCompiledModelExecutorBase::CloneContext() const {
  std::optional<uint32_t> lora_id;
  ABSL_ASSIGN_OR_RETURN(auto state, CloneState());
  ProcessedTokens new_processed_tokens =
      llm_context_->processed_context().processed_tokens();
  auto new_processed_context = std::make_unique<LlmProcessedContext>(
      std::move(lora_id), std::move(state), std::move(new_processed_tokens));
  auto new_runtime_config =
      std::make_unique<RuntimeConfig>(llm_context_->runtime_config());
  auto new_runtime_state =
      std::make_unique<RuntimeState>(llm_context_->runtime_state());
  return std::make_unique<LlmContext>(std::move(new_processed_context),
                                      std::move(new_runtime_config),
                                      std::move(new_runtime_state));
}

absl::Status LlmLiteRtCompiledModelExecutorBase::RestoreContext(
    std::unique_ptr<LlmContext> context_data) {
  llm_context_ = std::move(context_data);
  ABSL_RETURN_IF_ERROR(OnContextSwitch());

  // A context at step 0 has no state of its own: reset the state buffers
  // instead of restoring them.
  if (llm_context_->runtime_state().current_step > 0) {
    auto restored_state = std::move(
        static_cast<LlmProcessedContext&>(llm_context_->processed_context())
            .state());
    ABSL_RETURN_IF_ERROR(RestoreState(std::move(restored_state)));
  } else {
    ABSL_RETURN_IF_ERROR(Reset());
  }

  if (sampler_ != nullptr) {
    ABSL_RETURN_IF_ERROR(UpdateSamplerConfig());
  }

  force_prepare_needed_ = true;

  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<ProcessedContext>>
LlmLiteRtCompiledModelExecutorBase::SaveContext() const {
  std::optional<uint32_t> lora_id;
  ABSL_ASSIGN_OR_RETURN(auto state, CloneLocalOrRecurrentState());
  const auto& runtime_state = llm_context_->runtime_state();
  return std::make_unique<LlmProcessedContext>(
      std::move(lora_id), std::move(state),
      llm_context_->processed_context().processed_tokens(),
      runtime_state.ran_decode, runtime_state.mrope_position_delta,
      runtime_state.mrope_delta_after_step, runtime_state.mrope_pos_history,
      runtime_state.pending_mrope_pos);
}

absl::Status LlmLiteRtCompiledModelExecutorBase::RestoreContext(
    std::unique_ptr<ProcessedContext> processed_context) {
  RET_CHECK(processed_context != nullptr)
          .SetCode(absl::StatusCode::kInvalidArgument)
      << "ProcessedContext cannot be null.";
  auto* llm_processed_context =
      dynamic_cast<LlmProcessedContext*>(processed_context.get());
  RET_CHECK(llm_processed_context != nullptr)
          .SetCode(absl::StatusCode::kInvalidArgument)
      << "ProcessedContext must be an LlmProcessedContext.";

  const std::optional<uint32_t> lora_id = llm_processed_context->lora_id();
  llm_context_->processed_context().set_lora_id(lora_id);

  const int restored_step =
      llm_processed_context->processed_tokens().TokenCount();
  ABSL_RETURN_IF_ERROR(
      RestoreLocalOrRecurrentState(std::move(llm_processed_context->state())));

  llm_context_->processed_context().processed_tokens() =
      std::move(llm_processed_context->processed_tokens());
  llm_context_->runtime_state().current_step = restored_step;
  llm_context_->runtime_state().ran_decode =
      llm_processed_context->ran_decode();
  llm_context_->runtime_state().mrope_position_delta =
      llm_processed_context->mrope_position_delta();
  llm_context_->runtime_state().mrope_delta_after_step =
      llm_processed_context->mrope_delta_after_step();
  llm_context_->runtime_state().mrope_pos_history =
      llm_processed_context->mrope_pos_history();
  llm_context_->runtime_state().pending_mrope_pos =
      llm_processed_context->pending_mrope_pos();
  force_prepare_needed_ = false;

  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::InitializeSampler(
    std::optional<ActivationDataType> logits_data_type) {
  if (sampler_ != nullptr) {
    return absl::OkStatus();
  }

  // Use the provided activation data type if available, otherwise fallback to
  // the member variable.
  if (!logits_data_type.has_value()) logits_data_type = logits_data_type_;
  if (!logits_data_type.has_value()) {
    return absl::InvalidArgumentError(
        "Unsupported logits data type for sampler");
  }

  ABSL_ASSIGN_OR_RETURN(auto vocab_size, GetVocabSize());
  ABSL_ASSIGN_OR_RETURN(auto sampler_backend,
                        GetSamplerBackend(executor_settings_));
  int output_heads = 1;
  if (llm_context_->runtime_config().output_heads.has_value()) {
    output_heads = llm_context_->runtime_config().output_heads.value();
  }
  proto::SamplerParameters sampler_params = ResolveExecutorSamplerParams(
      llm_context_->runtime_config().sampler_params);

  const int sampler_top_k = sampler_params.k();
  if (executor_settings_.GetSamplerFactoryForTesting()) {
    sampler_ = executor_settings_.GetSamplerFactoryForTesting()(
        *logits_data_type, decode_output_buffers_.at(signatures_.output_logits),
        decode_input_buffers_);
  } else {
    ABSL_ASSIGN_OR_RETURN(
        sampler_, CreateExecutorSampler(
                      executor_settings_.GetBackend(), sampler_backend,
                      output_heads, std::move(sampler_params), env_,
                      /*sequence_size=*/1, vocab_size, *logits_data_type));
  }
  gpu_sampler_max_top_k_ = sampler_top_k;

  // The sampler can feed the sampled token straight into the next decode step
  // only when the decode signature looks up the token embedding in the graph.
  // Models whose prefill takes embeddings (e.g. for multimodal interleaving)
  // still qualify as long as their decode signature takes tokens.
  //
  // Speculative decoding runs its own draft / verify passes after sampling,
  // so it must not race with a decode step the sampler already started.
  const bool speculative_decoding_off =
      mtp_drafter_ == nullptr &&
      (resources_ == nullptr ||
       executor_settings_.GetEffectiveSpeculativeDecodingMode() ==
           SpeculativeDecodingMode::kOff);

  // If the sampler can handle input, prepare the input tensors for it.
  bool sampler_handles_input = true;
  if (executor_settings_.GetAdvancedSettings().has_value()) {
    sampler_handles_input =
        executor_settings_.GetAdvancedSettings()->sampler_handles_input;
  }
  const AttentionMaskParams sampler_attn_params =
      GetAttentionMaskParams(executor_metadata_);
  const TensorBuffer* decode_attn_mask_buffer =
      FindBufferOrNull(decode_input_buffers_, signatures_.input_attn_mask);
  const TensorBuffer* decode_attn_mask_local_buffer = FindBufferOrNull(
      decode_input_buffers_, signatures_.input_attn_mask_local);
  // True when the GPU graph computes the causal masks from `param_tensor`, so
  // neither mask needs to be updated per step.
  const bool skip_sampler_global_causal_mask =
      ShouldSkipGlobalCausalAttentionMask(
          executor_settings_.GetBackend(), gpu_optimized_single_buffer_cache_,
          signatures_, sampler_attn_params, decode_attn_mask_buffer,
          decode_attn_mask_local_buffer);
  // The sampler cannot update a local (sliding window) mask, so it is allowed
  // only when the GPU graph does not consume it.
  const bool local_mask_ok = !signatures_.input_attn_mask_local.has_value() ||
                             skip_sampler_global_causal_mask;
  sampler_handles_input_ = sampler_handles_input &&
                           sampler_->CanHandleInput() && DecodeTakesTokens() &&
                           speculative_decoding_off && local_mask_ok &&
                           !signatures_.input_mrope_positions.has_value();
  ABSL_LOG(INFO) << "Sampler handles decode input: " << sampler_handles_input_
                 << " (can_handle_input=" << sampler_->CanHandleInput()
                 << ", decode_takes_tokens=" << DecodeTakesTokens()
                 << ", speculative_decoding_off=" << speculative_decoding_off
                 << ", local_mask_ok=" << local_mask_ok << ")";
  if (sampler_handles_input_) {
    ABSL_LOG(INFO) << "Sampler will handle decode input tensors.";
    if (!decode_prev_input_pos_) {
      LITERT_ASSIGN_OR_RETURN(
          decode_prev_input_pos_,
          compiled_model_->CreateInputBuffer(kDecodeSignatureRunner,
                                             signatures_.input_positions));
    }
    if (!decode_prev_mask_ && signatures_.input_attn_mask.has_value() &&
        !skip_sampler_global_causal_mask) {
      LITERT_ASSIGN_OR_RETURN(
          decode_prev_mask_,
          compiled_model_->CreateInputBuffer(kDecodeSignatureRunner,
                                             *signatures_.input_attn_mask));
    }
    if (!decode_prev_param_ && signatures_.input_int32_param.has_value()) {
      LITERT_ASSIGN_OR_RETURN(
          decode_prev_param_,
          compiled_model_->CreateInputBuffer(kDecodeSignatureRunner,
                                             *signatures_.input_int32_param));
    }
    // Set, then reset the input handling to get the underlying model ready, but
    // not to bind the input tensors.
    ABSL_RETURN_IF_ERROR(SetSamplerInputHandling(/*reset=*/false));
    ABSL_RETURN_IF_ERROR(SetSamplerInputHandling(/*reset=*/true));
  }

  return MaybeUpdateVerifierSamplerConfig();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::UpdateSamplerConfig() {
  if (sampler_ == nullptr) {
    return absl::OkStatus();
  }

  const proto::SamplerParameters sampler_params = ResolveExecutorSamplerParams(
      llm_context_->runtime_config().sampler_params);
  int output_heads = 1;
  if (llm_context_->runtime_config().output_heads.has_value()) {
    output_heads = llm_context_->runtime_config().output_heads.value();
  }
  ABSL_ASSIGN_OR_RETURN(auto sampler_backend,
                        GetSamplerBackend(executor_settings_));
  if (sampler_backend == Backend::GPU &&
      sampler_params.k() > gpu_sampler_max_top_k_) {
    ABSL_VLOG(1) << "Recreating sampler due to incompatible config change.";
    sampler_ = nullptr;
    return InitializeSampler();
  }

  ABSL_RETURN_IF_ERROR(sampler_->UpdateConfig(sampler_params, output_heads));
  return MaybeUpdateVerifierSamplerConfig();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::SwapSamplerInputTensors() {
  // The swapped buffer handles are part of the cached plan. A remembered plan
  // build failure (`decode_plan_unsupported_state_`) is deliberately kept: it
  // comes from a signature tensor that nothing binds, which swapping the
  // handles of bound tensors cannot change.
  cached_decode_plan_.reset();
  // Move the input_pos and mask to previous ones.
  std::swap(decode_prev_input_pos_,
            decode_input_buffers_[signatures_.input_positions]);
  if (signatures_.input_attn_mask.has_value() && decode_prev_mask_) {
    std::swap(decode_prev_mask_,
              decode_input_buffers_[*signatures_.input_attn_mask]);
  }
  if (signatures_.input_int32_param.has_value()) {
    std::swap(decode_prev_param_,
              decode_input_buffers_[*signatures_.input_int32_param]);
  }
  return SetSamplerInputHandling(/*reset=*/false);
}

absl::Status LlmLiteRtCompiledModelExecutorBase::SetSamplerInputHandling(
    bool reset) {
  if (reset) {
    return sampler_->SetInferenceFuncAndInputTensors(nullptr, nullptr, nullptr,
                                                     nullptr, nullptr, nullptr,
                                                     nullptr, nullptr, nullptr);
  }

  bool has_input_attn_mask = signatures_.input_attn_mask.has_value() &&
                             static_cast<bool>(decode_prev_mask_);
  bool has_input_int32_param = signatures_.input_int32_param.has_value();
  return sampler_->SetInferenceFuncAndInputTensors(
      BindTensorsAndRunDecodeStatic, this,
      &decode_input_buffers_[signatures_.input_tokens], &decode_prev_input_pos_,
      &decode_input_buffers_[signatures_.input_positions],
      has_input_attn_mask ? &decode_prev_mask_ : nullptr,
      has_input_attn_mask ? &decode_input_buffers_[*signatures_.input_attn_mask]
                          : nullptr,
      has_input_int32_param ? &decode_prev_param_ : nullptr,
      has_input_int32_param
          ? &decode_input_buffers_[*signatures_.input_int32_param]
          : nullptr);
}

absl::Status LlmLiteRtCompiledModelExecutorBase::SampleLogits(
    const TensorBuffer& logits, TensorBuffer& ids_tensor,
    RandomState* absl_nullable random_state) {
  if (sampler_ == nullptr) {
    LITERT_ASSIGN_OR_RETURN(auto logits_tensor_type, logits.TensorType());
    auto logits_data_type = SamplerDataType(logits_tensor_type.ElementType());
    if (!logits_data_type.has_value()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported logits data type for sampler: ",
                       static_cast<int>(logits_tensor_type.ElementType())));
    }

    ABSL_RETURN_IF_ERROR(InitializeSampler(logits_data_type));
  }

  if (sampler_handles_input_) {
    ABSL_RETURN_IF_ERROR(SwapSamplerInputTensors());
  }

  ABSL_ASSIGN_OR_RETURN(absl::Span<const float> uniforms,
                        DrawSampleLogitsUniforms(random_state));
  ABSL_RETURN_IF_ERROR(sampler_->SampleToIdAndScoreBuffer(
      logits, ids_tensor, /*scores_tensor=*/nullptr, uniforms));
  return absl::OkStatus();
}

absl::StatusOr<absl::Span<const float>>
LlmLiteRtCompiledModelExecutorBase::DrawSampleLogitsUniforms(
    RandomState* absl_nullable random_state) {
  // Default parameters sample greedily, as in `InitializeSampler()`.
  const proto::SamplerParameters sampler_params = ResolveExecutorSamplerParams(
      llm_context_->runtime_config().sampler_params);
  const int output_heads =
      llm_context_->runtime_config().output_heads.value_or(1);
  // One uniform per output head; `SampleLogits()` samples one position.
  sampling_uniforms_.resize(output_heads);
  ABSL_RETURN_IF_ERROR(DrawSamplingUniforms(
      sampler_params,
      random_state != nullptr ? &random_state->sampling : nullptr,
      absl::MakeSpan(sampling_uniforms_)));
  // The NVIDIA decode step that feeds itself samples its steps ahead with the
  // draws that come next (greedy sampling draws none).
  if (executor_settings_.GetBackend() == Backend::NPU &&
      sampler_params.k() > 1 && random_state != nullptr) {
    TellNvidiaStepDraws(env_, sampler_params, random_state->sampling);
  }

  return absl::MakeConstSpan(sampling_uniforms_);
}

absl::Status LlmLiteRtCompiledModelExecutorBase::UpdateExecutorSettings(
    const LlmExecutorSettings& executor_settings) {
  executor_settings_ = executor_settings;
  if (executor_settings_.GetAdvancedSettings().has_value()) {
    gpu_enable_metal_residency_set_.store(
        executor_settings_.GetAdvancedSettings()
            ->gpu_enable_metal_residency_set,
        std::memory_order_relaxed);
  }
  return absl::OkStatus();
}

litert::Options LlmLiteRtCompiledModelExecutorBase::GetRunOptions() const {
  // Keep in sync with the cached decode plan in `BindTensorsAndRunDecode()`,
  // which only passes these options on platforms where they are filled in.
  litert::Options run_options;
#if defined(__APPLE__)
  auto gpu_options = run_options.GetOptions<::litert::GpuOptions>();
  if (gpu_options.HasValue()) {
    (void)gpu_options->EnableMetalResidencySet(gpu_enable_metal_residency_set_);
  }
#endif
  return run_options;
}

absl::Status LlmLiteRtCompiledModelExecutorBase::SetCurrentStep(int new_step) {
  ABSL_ASSIGN_OR_RETURN(auto old_step, GetCurrentStep());
  if (old_step == new_step) {
    return absl::OkStatus();
  }
  // Moving the step (e.g. rewinding) invalidates the MTP drafter state.
  mtp_primed_ = false;

  int max_step = old_step;
  ABSL_ASSIGN_OR_RETURN(auto processed_tokens, GetProcessedTokens());
  max_step = processed_tokens->TokenCount();
  RET_CHECK_LE(new_step, max_step).SetCode(absl::StatusCode::kInvalidArgument)
      << "New step cannot be greater than the max step: " << max_step;
  RET_CHECK_GE(new_step, 0).SetCode(absl::StatusCode::kInvalidArgument)
      << "New step cannot be negative.";
  auto restore_mrope_state = [&](int target_step, bool restore_pending) {
    auto& runtime_state = llm_context_->runtime_state();
    if (target_step > 0 && !runtime_state.mrope_delta_after_step.empty()) {
      const int delta_idx =
          std::min(target_step,
                   static_cast<int>(
                       runtime_state.mrope_delta_after_step.size())) -
          1;
      runtime_state.mrope_position_delta =
          runtime_state.mrope_delta_after_step[delta_idx];
    }
    // Keep `mrope_delta_after_step` and `mrope_pos_history` untrimmed here
    // because `ProcessedTokens` rolls back lazily in
    // `RollBackProcessedTokens()`.
    if (restore_pending && target_step > 0 &&
        target_step <=
            static_cast<int>(runtime_state.mrope_pos_history.size())) {
      runtime_state.pending_mrope_pos =
          runtime_state.mrope_pos_history[target_step - 1];
    } else {
      runtime_state.pending_mrope_pos.reset();
    }
  };
  if (new_step == max_step) {
    llm_context_->runtime_state().current_step = new_step;
    const bool has_pending_token =
        !processed_tokens->GetNextUnprocessedToken().token.empty();
    restore_mrope_state(new_step, /*restore_pending=*/has_pending_token);
    return absl::OkStatus();
  }
  if (new_step == 0) {
    // Rewinding to the start begins a new sequence.
    return Reset();
  }
  RET_CHECK_LE(new_step, max_step).SetCode(absl::StatusCode::kInvalidArgument)
      << "New step cannot be greater than the max step: " << max_step;
  if (new_step < 0) {
    // Current step is negative after rolling back. This can only happen when
    // the user wants to set the step to 0 while there is a pending input token.
    // Thus we can roll back executor state to step 0.
    return Reset();
  }
  llm_context_->runtime_state().current_step = new_step;
  restore_mrope_state(new_step, /*restore_pending=*/true);

  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::Reset() {
  InvalidateCachedDecodePlan();
  llm_context_->runtime_state().current_step = 0;
  llm_context_->runtime_state().ran_decode = false;
  llm_context_->runtime_state().mrope_position_delta = 0;
  llm_context_->runtime_state().mrope_delta_after_step.clear();
  llm_context_->runtime_state().mrope_pos_history.clear();
  llm_context_->runtime_state().pending_mrope_pos.reset();
  llm_context_->processed_context().processed_tokens() = ProcessedTokens();
  force_prepare_needed_ = false;
  mtp_primed_ = false;
  if (sampler_ != nullptr && sampler_->HandlesInput()) {
    ABSL_RETURN_IF_ERROR(SetSamplerInputHandling(/*reset=*/true));
  }
  // Reset state for a new sequence.
  auto reset_state = [](StateInterface* state) -> absl::Status {
    if (state == nullptr) {
      return absl::OkStatus();
    }
    if (auto* litert_state = dynamic_cast<LitertState*>(state);
        litert_state != nullptr) {
      return litert_state->Reset();
    }
    return state->Clear();
  };
  ABSL_RETURN_IF_ERROR(reset_state(state_.get()));
  ABSL_RETURN_IF_ERROR(reset_state(decode_state_.get()));
  return absl::OkStatus();
}

absl::StatusOr<int> LlmLiteRtCompiledModelExecutorBase::GetVocabSize() {
  if (!decode_output_buffers_.contains(signatures_.output_logits)) {
    return absl::NotFoundError("Output logits info not found.");
  }

  LITERT_ASSIGN_OR_RETURN(
      auto logits_tensor_type,
      decode_output_buffers_[signatures_.output_logits].TensorType());
  RET_CHECK_EQ(logits_tensor_type.Layout().Dimensions().size(), 3);
  return logits_tensor_type.Layout().Dimensions()[2];
}

absl::StatusOr<litert::Profiler>
LlmLiteRtCompiledModelExecutorBase::GetProfiler() const {
  if (compiled_model_ == nullptr) {
    return absl::FailedPreconditionError("Compiled model is null.");
  }
  auto holder = env_.GetHolder();
  if (holder.runtime == nullptr) {
    return absl::FailedPreconditionError(
        "LiteRT runtime proxy is null in environment.");
  }
  if (holder.handle == nullptr) {
    return absl::FailedPreconditionError("LiteRT environment handle is null.");
  }
  LiteRtProfiler profiler = nullptr;
  LITERT_RETURN_IF_ERROR(holder.runtime->CompiledModelGetProfiler(
      compiled_model_->Get(), &profiler));
  return litert::Profiler(profiler, litert::OwnHandle::kNo);
}

absl::Status LlmLiteRtCompiledModelExecutorBase::StartProfiling() {
  ABSL_ASSIGN_OR_RETURN(auto profiler, GetProfiler());
  if (!profiler || profiler.Get() == nullptr) {
    return absl::FailedPreconditionError("Profiling is not enabled.");
  }
  LITERT_RETURN_IF_ERROR(profiler.StartProfiling());
  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorBase::StopProfiling() {
  ABSL_ASSIGN_OR_RETURN(auto profiler, GetProfiler());
  if (!profiler || profiler.Get() == nullptr) {
    return absl::FailedPreconditionError("Profiling is not enabled.");
  }
  LITERT_RETURN_IF_ERROR(profiler.StopProfiling());
  return absl::OkStatus();
}

absl::StatusOr<std::string>
LlmLiteRtCompiledModelExecutorBase::GetProfileSummary() {
  ABSL_ASSIGN_OR_RETURN(auto profiler, GetProfiler());
  if (!profiler || profiler.Get() == nullptr) {
    return absl::FailedPreconditionError("Profiling is not enabled.");
  }
  LITERT_ASSIGN_OR_RETURN(auto summary,
                          profiler.GetProfileSummary(compiled_model_->Get()));
  return summary;
}

absl::Status LlmLiteRtCompiledModelExecutorBase::BindZeroLoRABuffers(
    absl::string_view signature_name,
    absl::flat_hash_map<absl::string_view, TensorBuffer>& input_buffers) {
  auto sig_it = zero_lora_buffers_by_signature_.find(signature_name);
  if (sig_it == zero_lora_buffers_by_signature_.end()) {
    LITERT_ASSIGN_OR_RETURN(
        auto signature_input_names,
        compiled_model_->GetSignatureInputNames(signature_name));
    absl::flat_hash_map<std::string, TensorBuffer> signature_buffers;
    for (const auto& input_name : signature_input_names) {
      if (!IsLoRABufferInputName(input_name)) {
        continue;
      }
      const TensorBuffer* reusable = nullptr;
      auto requirements = compiled_model_->GetInputBufferRequirements(
          signature_name, input_name);
      if (requirements) {
        auto supported_types = requirements->SupportedTypes();
        if (supported_types) {
          for (const auto& [other_sig, other_buffers] :
               zero_lora_buffers_by_signature_) {
            auto other_it = other_buffers.find(input_name);
            if (other_it != other_buffers.end()) {
              auto buffer_type = other_it->second.BufferType();
              if (buffer_type &&
                  std::find(supported_types->begin(), supported_types->end(),
                            *buffer_type) != supported_types->end()) {
                reusable = &other_it->second;
                break;
              }
            }
          }
        }
      }
      if (reusable != nullptr) {
        LITERT_ASSIGN_OR_RETURN(auto dup, reusable->Duplicate());
        signature_buffers.insert_or_assign(input_name, std::move(dup));
      } else if (input_name == kLoRAParamTensorName) {
        LITERT_ASSIGN_OR_RETURN(
            TensorBuffer buffer,
            compiled_model_->CreateInputBuffer(signature_name, input_name));
        ABSL_RETURN_IF_ERROR(
            PopulateLoRAParamTensor(*compiled_model_, signature_name, buffer));
        signature_buffers.insert_or_assign(input_name, std::move(buffer));
      } else {
        LITERT_ASSIGN_OR_RETURN(
            TensorBuffer buffer,
            compiled_model_->CreateInputBuffer(signature_name, input_name));
        {
          LITERT_ASSIGN_OR_RETURN(auto lock_and_addr,
                                  litert::TensorBufferScopedLock::Create(
                                      buffer, TensorBuffer::LockMode::kWrite));
          LITERT_ASSIGN_OR_RETURN(auto packed_size, buffer.PackedSize());
          memset(lock_and_addr.second, 0, packed_size);
        }
        signature_buffers.insert_or_assign(input_name, std::move(buffer));
      }
    }
    sig_it = zero_lora_buffers_by_signature_
                 .emplace(signature_name, std::move(signature_buffers))
                 .first;
  }
  for (const auto& [lora_name, lora_buffer] : sig_it->second) {
    LITERT_ASSIGN_OR_RETURN(auto dup, lora_buffer.Duplicate());
    input_buffers.insert_or_assign(lora_name, std::move(dup));
  }
  return absl::OkStatus();
}

/* ===========================================================================*/
/* LlmLiteRtCompiledModelExecutorStatic */
/* ===========================================================================*/

absl::Status LlmLiteRtCompiledModelExecutorStatic::Prefill(
    const ExecutorInputs& inputs, const ExecutorPrefillParams& params) {

  int output_heads = 1;
  if (llm_context_->runtime_config().output_heads.has_value()) {
    output_heads = llm_context_->runtime_config().output_heads.value();
  }

  // For now, we reduce the input and processed tokens for prefill only with
  // the first input and processed tokens. This should be updated if user select
  // the decode output candidate.
  constexpr int kTokenIndexToReduce = 0;
  LITERT_RETURN_IF_ERROR(PrepareFirstPrefillAfterDecode(kTokenIndexToReduce));

  LITERT_ASSIGN_OR_RETURN(auto token_ids_buffer, inputs.GetTextTokenIdsPtr());
  LITERT_ASSIGN_OR_RETURN(auto tensor_type, token_ids_buffer->TensorType());
  // Accept batch size 1 or output_heads though prefill handles only the
  // first batch element.
  int32_t input_batch_size = tensor_type.Layout().Dimensions()[0];
  if (input_batch_size != 1) {
    RET_CHECK_EQ(input_batch_size, output_heads);
  }
  RET_CHECK_GT(tensor_type.Layout().Dimensions()[1], 0)
      << "Prefill token ids must be non-empty.";

  if (embedding_lookup_ != nullptr) {
    ABSL_RETURN_IF_ERROR(embedding_lookup_->UpdateMultiModalEmbeddings(inputs));
  }

  LITERT_ASSIGN_OR_RETURN(auto ids,
                          ReferTensorBufferAsSpan<int32_t>(*token_ids_buffer));
  // Reduce the input ids only with one user selected.
  auto input_length = ids.size() / input_batch_size;
  ids = ids.subspan(kTokenIndexToReduce * input_length, input_length);
  int remaining_capacity =
      state_->GetNumEntries() - llm_context_->runtime_state().current_step;

  const bool is_cpu = executor_settings_.GetBackend() == Backend::CPU;
  ABSL_ASSIGN_OR_RETURN(auto work_groups, GetOptimizedPrefillWorkGroups(
                                              prefill_signature_map_,
                                              ids.size(), remaining_capacity,
                                              /*use_greedy_chunking=*/is_cpu));
  std::optional<MropePositionResult> mrope_result;
  int mrope_start_phys = 0;
  if (prefill_signatures_.input_mrope_positions.has_value()) {
    ABSL_RETURN_IF_ERROR(RollBackProcessedTokens());
    mrope_start_phys = llm_context_->runtime_state().current_step;
    const int start_rope =
        mrope_start_phys + llm_context_->runtime_state().mrope_position_delta;
    absl::Span<const VisionGridSize> vision_grids;
    if (auto vision_data = inputs.GetVisionDataPtr(); vision_data.ok()) {
      vision_grids = (*vision_data)->GetVisionGridSizes();
    }
    mrope_result =
        ComputeMropePositions(ids, vision_grids, mrope_start_phys, start_rope);
  }
  absl::Cleanup commit_mrope = [&] {
    if (mrope_result.has_value()) {
      CommitMropePrefix(llm_context_->runtime_state(), *mrope_result,
                        mrope_start_phys);
    }
  };
  size_t mrope_offset = 0;
  for (int i = 0; i < work_groups.size(); ++i) {
    const auto& prefill_signature = work_groups[i].first;
    int prefill_length = work_groups[i].second;
    // Keep track of the signatures that have already had their buffers
    // created only create them once.
    if (!prefill_input_buffers_.contains(prefill_signature)) {
      prefill_input_buffers_[prefill_signature] = {};
      ABSL_RETURN_IF_ERROR(CreatePrefillInputBuffers(
          prefill_signature, prefill_length, prefill_length,
          prefill_input_buffers_[prefill_signature]));
    }
    if (!prefill_output_buffers_.contains(prefill_signature)) {
      prefill_output_buffers_[prefill_signature] = {};
      ABSL_RETURN_IF_ERROR(CreatePrefillOutputBuffers(
          prefill_signature, prefill_length,
          prefill_output_buffers_[prefill_signature]));
    }

    // TODO: b/494284915 - Switch to use async prefill for Metal backend.
    if (!do_prefill_sync_.has_value()) {
      do_prefill_sync_ = std::any_of(
          prefill_input_buffers_[prefill_signature].begin(),
          prefill_input_buffers_[prefill_signature].end(),
          [](const auto& pair) { return pair.second.IsMetalMemory(); });
    }
    bool async = !*do_prefill_sync_ &&
                 (i < work_groups.size() - 1 || !params.GetWaitForCompletion());
    absl::Span<const MropePosition> chunk_mrope;
    if (mrope_result.has_value()) {
      chunk_mrope = absl::MakeConstSpan(mrope_result->positions)
                        .subspan(mrope_offset, prefill_length);
      mrope_offset += prefill_length;
    }
    ABSL_RETURN_IF_ERROR(PrefillInternal(
        prefill_signature, prefill_input_buffers_[prefill_signature],
        prefill_output_buffers_[prefill_signature],
        ids.subspan(/*pos=*/0, prefill_length), async, &inputs, chunk_mrope));
    ids = ids.subspan(/*pos=*/prefill_length);
    params.RecordProgress();
  }
  RET_CHECK_EQ(ids.size(), 0).SetCode(absl::StatusCode::kInternal)
      << "Work groups not covering the entire prefill input.";
  std::move(commit_mrope).Invoke();

  if (embedding_lookup_ != nullptr) {
    ABSL_RETURN_IF_ERROR(embedding_lookup_->CleanupMultiModalEmbeddings());
  }

  return absl::OkStatus();
}

// static
// Creates a LlmLiteRtCompiledModelExecutorStatic from a LiteRt model.
absl::StatusOr<std::unique_ptr<LlmLiteRtCompiledModelExecutorStatic>>
LlmLiteRtCompiledModelExecutorStatic::Create(
    LlmExecutorSettings executor_settings, Environment& lrt_env,
    ModelResources& resources) {
  ABSL_ASSIGN_OR_RETURN(
      auto litert_model,
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  if (!litert_model || !*litert_model) {
    return absl::InternalError("Failed to build LiteRt model");
  }
  auto activation_data_type = ActivationDataType::FLOAT16;
  // TODO: b/433590109 - Some GPUs do not support FP16, so we need to check the
  // capabilities of the GPU and set the activation data type accordingly.
  if (executor_settings.GetActivationDataType().has_value()) {
    activation_data_type = executor_settings.GetActivationDataType().value();
  }
  LITERT_ASSIGN_OR_RETURN(auto decode_signature,
                          litert_model->FindSignature(kDecodeSignatureRunner));
  ABSL_ASSIGN_OR_RETURN(
      ModelSignatures signatures,
      GetModelSignaturesFromInputOutputNames(decode_signature.InputNames(),
                                             decode_signature.OutputNames()));
  // On the NPU route, NVIDIA's backend compiles a default selection of the
  // signatures for a caller that selected none.
  if (executor_settings.GetBackend() == Backend::NPU) {
    ABSL_RETURN_IF_ERROR(SelectDefaultNvidiaSignatures(
        lrt_env, *litert_model, signatures.input_positions, executor_settings));
  }
  LITERT_ASSIGN_OR_RETURN(
      auto compilation_options,
      CreateCompilationOptions(executor_settings, activation_data_type,
                               &signatures, /*cache_suffix=*/std::nullopt,
                               &resources));

  ABSL_RETURN_IF_ERROR(SetExternalWeightOptions(
      resources, proto::LlmMetadata::TF_LITE_PREFILL_DECODE,
      compilation_options));

  LITERT_ASSIGN_OR_RETURN(
      auto compiled_model,
      CompiledModel::Create(lrt_env, litert_model->Get(), compilation_options));

  return Create(std::move(executor_settings), lrt_env,
                std::make_unique<CompiledModel>(std::move(compiled_model)),
                &resources);
}

absl::StatusOr<std::unique_ptr<LlmLiteRtCompiledModelExecutorStatic>>
LlmLiteRtCompiledModelExecutorStatic::Create(
    LlmExecutorSettings executor_settings, Environment& lrt_env,
    std::unique_ptr<CompiledModel> compiled_model, ModelResources* resources,
    std::unique_ptr<EmbeddingLookupManager> embedding_lookup,
    std::unique_ptr<EmbeddingLookupManager> per_layer_embedding_lookup,
    std::unique_ptr<CompiledModel> compiled_mtp_drafter_model) {
  const proto::ExecutorMetadata* executor_metadata = nullptr;
  ABSL_RETURN_IF_ERROR(InitializeAuxiliaryExecutorComponents(
      lrt_env, resources, embedding_lookup, per_layer_embedding_lookup,
      executor_metadata));
  std::string cache_path = executor_settings.GetCacheDir();
  const Backend backend = executor_settings.GetBackend();
  bool use_generic_npu_compiler_plugin = false;
  if (backend == Backend::NPU) {
    auto npu_config = executor_settings.GetBackendConfig<NpuConfig>();
    use_generic_npu_compiler_plugin =
        npu_config.ok() && npu_config->use_generic_litert_compiler_plugin;
  }
  const bool use_fp16_precision = executor_settings.UsesGpuFp16Buffers();

  std::string prefill_signature_key;
  const auto& selected = executor_settings.GetSelectedSignatures();
  LITERT_ASSIGN_OR_RETURN(auto signature_keys,
                          compiled_model->GetSignatureKeys());
  for (absl::string_view key : signature_keys) {
    if (absl::StartsWith(key, kPrefillSignatureRunner) &&
        (selected.empty() || absl::c_find(selected, key) != selected.end())) {
      prefill_signature_key = std::string(key);
      break;
    }
  }
  if (prefill_signature_key.empty() ||
      (!selected.empty() &&
       absl::c_find(selected, kDecodeSignatureRunner) == selected.end())) {
    return absl::InvalidArgumentError(
        "Selected signatures must include decode and an available prefill.");
  }

  LITERT_ASSIGN_OR_RETURN(auto decode_signature, compiled_model->FindSignature(
                                                     kDecodeSignatureRunner));
  ABSL_ASSIGN_OR_RETURN(
      ModelSignatures signatures,
      GetModelSignaturesFromInputOutputNames(decode_signature.InputNames(),
                                             decode_signature.OutputNames()));

  LitertState::AllocationPolicy allocation_policy =
      LitertState::AllocationPolicy::kInplace;
  if (backend == Backend::GPU) {
    if (signatures.input_int32_param.has_value()) {
      allocation_policy = LitertState::AllocationPolicy::kGpuOptimizedInplace;
    } else {
      allocation_policy = LitertState::AllocationPolicy::kPingPong;
    }
  }

  bool clear_kv_cache_before_prefill =
      !executor_settings.GetAdvancedSettings() ||
      executor_settings.GetAdvancedSettings()->clear_kv_cache_before_prefill;

  LITERT_ASSIGN_OR_RETURN(
      auto state,
      LitertState::Create(lrt_env, *compiled_model, prefill_signature_key,
                          executor_metadata, allocation_policy,
                          /*batch_size=*/1, clear_kv_cache_before_prefill));
  ClampMaxNumTokens(executor_settings, state->GetNumEntries());

  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_input_buffers;
  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_output_buffers;
  for (auto input_name : decode_signature.InputNames()) {
    if (IsLoRABufferInputName(input_name)) {
      // We let LoraManager or BindZeroLoRABuffers handle LoRA inputs.
      continue;
    }
    if (state->Contains(input_name)) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(
        auto input_buffer,
        compiled_model->CreateInputBuffer(kDecodeSignatureRunner, input_name));
    decode_input_buffers.insert_or_assign(input_name, std::move(input_buffer));
  }
  LITERT_ASSIGN_OR_RETURN(
      size_t decode_signature_index,
      compiled_model->GetSignatureIndex(kDecodeSignatureRunner));
  for (size_t i = 0; i < decode_signature.OutputNames().size(); ++i) {
    auto output_name = decode_signature.OutputNames()[i];
    if (state->Contains(output_name)) {
      continue;
    }
    // If we are using the GPU sampler and the model is compiled with FP16
    // precision, we force the output logits to be FP16 as the
    // GPU sampler supports FP16 inputs.
    // If we use CPU sampler or the model is executed with FP32
    // precision, we will keep the logits in FP32
    auto sampler_backend = GetSamplerBackend(executor_settings);

    if (output_name == signatures.output_logits && use_fp16_precision &&
        sampler_backend.ok() && *sampler_backend == Backend::GPU) {
      LITERT_ASSIGN_OR_RETURN(
          size_t signature_index,
          compiled_model->GetSignatureIndex(kDecodeSignatureRunner));
      LITERT_ASSIGN_OR_RETURN(
          auto output_buffer,
          CreateFP16OutputBuffer(lrt_env, *compiled_model, signature_index,
                                 output_name, i));
      decode_output_buffers.insert_or_assign(output_name,
                                             std::move(output_buffer));
    } else {
      auto output_buffer_or = compiled_model->CreateOutputBuffer(
          kDecodeSignatureRunner, output_name);
      if (output_buffer_or) {
        decode_output_buffers.insert_or_assign(output_name,
                                               std::move(*output_buffer_or));
        continue;
      }
      if (!use_generic_npu_compiler_plugin) {
        LITERT_RETURN_IF_ERROR(::litert::Unexpected(output_buffer_or.Error()));
      }
      ABSL_LOG(WARNING) << "Falling back to host memory for NPU decode output '"
                        << output_name
                        << "' after compiled-model output buffer allocation "
                        << "failed: " << output_buffer_or.Error().Message();
      LITERT_ASSIGN_OR_RETURN(auto output_tensor_type,
                              decode_signature.OutputTensorType(i));
      ABSL_ASSIGN_OR_RETURN(
          auto output_buffer,
          CreateHostOutputBuffer(lrt_env, *compiled_model,
                                 decode_signature_index, i,
                                 std::move(output_tensor_type)));
      decode_output_buffers.insert_or_assign(output_name,
                                             std::move(output_buffer));
    }
  }

  LITERT_ASSIGN_OR_RETURN(
      auto output_logits_buffer,
      decode_output_buffers[signatures.output_logits].Duplicate());
  LITERT_ASSIGN_OR_RETURN(auto output_logits_buffer_tensor_type,
                          output_logits_buffer.TensorType());
  RET_CHECK(output_logits_buffer_tensor_type.Layout().Dimensions().size() == 3)
      << "Output logits must be (batch, seq, vocab)";
  int batch_size = output_logits_buffer_tensor_type.Layout().Dimensions()[0];
  const bool load_mtp_drafter =
      LoadsMtpDrafterAtCreation(executor_settings, resources);
  if (load_mtp_drafter) {
    RET_CHECK_EQ(batch_size, 1)
        << "Speculative decoding (MTP) only supports a single output head.";
  }

  std::unique_ptr<LitertState> decode_state;
  if (batch_size > 1) {
    ABSL_VLOG(1) << "Decode batch size is larger than 1. Allocate decode "
                 << "only KV cache buffers.";
    LITERT_ASSIGN_OR_RETURN(
        decode_state,
        LitertState::Create(lrt_env, *compiled_model, kDecodeSignatureRunner,
                            executor_metadata, allocation_policy, batch_size,
                            clear_kv_cache_before_prefill));
  }

  const ModelSignatures prefill_signatures =
      GetPrefillModelSignatures(compiled_model.get(), signatures);
  ABSL_ASSIGN_OR_RETURN(
      auto prefill_runner_set,
      GetPrefillRunnerSetFromModel(
          *compiled_model, kPrefillSignatureRunner,
          /*input_positions_name=*/prefill_signatures.input_positions,
          executor_settings.GetSelectedSignatures()));
  RET_CHECK(!prefill_runner_set.empty()) << "No prefill runner available.";
  bool enable_profiling =
      executor_settings.GetAdvancedSettings() &&
      executor_settings.GetAdvancedSettings()->enable_profiling;
  auto executor = absl::WrapUnique(new LlmLiteRtCompiledModelExecutorStatic(
      std::move(executor_settings), lrt_env, std::move(compiled_model),
      std::move(decode_input_buffers), std::move(decode_output_buffers),
      std::move(state), std::move(decode_state), std::move(prefill_runner_set),
      signatures, batch_size, std::move(cache_path),
      std::move(embedding_lookup), std::move(per_layer_embedding_lookup),
      use_fp16_precision,
      SamplerDataType(output_logits_buffer_tensor_type.ElementType()),
      executor_metadata, resources));
  ABSL_ASSIGN_OR_RETURN(
      executor->draft_verifier_,
      LlmLiteRtDraftVerifier::Create(
          lrt_env, *executor->compiled_model_, kDecodeSignatureRunner,
          *executor->state_, executor->executor_settings_,
          executor->embedding_lookup_.get(),
          executor->per_layer_embedding_lookup_.get(), executor_metadata,
          executor->CreateVerifyPassRunner()));
  if (load_mtp_drafter) {
    // Created after the executor, so that the drafter's verify passes run
    // with the executor's pass runner.
    ABSL_ASSIGN_OR_RETURN(
        executor->mtp_drafter_,
        CreateMtpDrafter(lrt_env, *resources, executor->executor_settings_,
                         *executor->compiled_model_,
                         executor->embedding_lookup_.get(),
                         executor->per_layer_embedding_lookup_.get(),
                         executor_metadata, executor->CreateVerifyPassRunner(),
                         std::move(compiled_mtp_drafter_model)));
    executor->mtp_drafter_->SetRunOptionsFactory(
        &executor->run_options_factory_);
  }

  if (enable_profiling) {
    auto status = executor->StartProfiling();
    if (!status.ok()) {
      ABSL_LOG(WARNING) << "Failed to start profiling: " << status;
    }
  }
  return executor;
}

absl::Status LlmLiteRtCompiledModelExecutorStatic::UpdateExecutorSettings(
    const LlmExecutorSettings& executor_settings) {
  ABSL_RETURN_IF_ERROR(
      LlmLiteRtCompiledModelExecutorBase::UpdateExecutorSettings(
          executor_settings));
  if (state_ != nullptr) {
    ClampMaxNumTokens(executor_settings_, state_->GetNumEntries());
  }
  return absl::OkStatus();
}

absl::StatusOr<LlmExecutorProperties>
LlmLiteRtCompiledModelExecutorStatic::GetLlmExecutorProperties() const {
  if (signatures_.input_mrope_positions.has_value() ||
      prefill_signatures_.input_mrope_positions.has_value()) {
    return LlmExecutorProperties{.supports_draft_verification = false};
  }
  RET_CHECK(draft_verifier_ != nullptr);
  return LlmExecutorProperties{.supports_draft_verification =
                                   draft_verifier_->IsSupported()};
}

absl::StatusOr<DraftVerificationResult>
LlmLiteRtCompiledModelExecutorStatic::VerifyDraft(
    absl::Span<const int> draft_token_ids,
    const ExecutorDecodeParams& decode_params) {

  // Checks everything that can fail before any state changes.
  if (signatures_.input_mrope_positions.has_value() ||
      prefill_signatures_.input_mrope_positions.has_value()) {
    return absl::UnimplementedError(
        "Draft verification is not yet supported for 3D mRoPE models.");
  }
  RET_CHECK(draft_verifier_ != nullptr);
  ABSL_RETURN_IF_ERROR(draft_verifier_->CheckSupport());
  if (llm_context_->runtime_config().output_heads.value_or(1) != 1) {
    return absl::FailedPreconditionError(
        "Draft verification supports a single output candidate only.");
  }
  ABSL_ASSIGN_OR_RETURN(const int vocab_size, GetVocabSize());
  ABSL_RETURN_IF_ERROR(ValidateDraftTokenIds(draft_token_ids, vocab_size));
  const float lenience =
      decode_params.GetSpeculativeDecodingConfig().lenience.value_or(0.0f);
  ABSL_RETURN_IF_ERROR(draft_verifier_->SetLenience(lenience));
  ABSL_RETURN_IF_ERROR(
      CheckRandomState(decode_params.GetRandomState(), lenience));
  // Applies a pending rewind, as a decode would.
  ABSL_RETURN_IF_ERROR(RollBackProcessedTokens());
  const ProcessedTokens::StepAndToken pending =
      llm_context_->processed_context()
          .processed_tokens()
          .GetNextUnprocessedToken();
  if (pending.token.size() != 1) {
    return absl::FailedPreconditionError(
        "Draft verification needs a pending token from a prefill or decode.");
  }
  // On embedding-input models (`signatures_.input_embeddings.has_value()`),
  // `LlmLiteRtVerifier::FillEmbeddings` looks up `[pending_token_id, draft...]`
  // via `EmbeddingLookupManager::LookupPrefill`, which resolves text token IDs
  // (>= 0) as well as the end-of-audio (`ExecutorAudioData::kEndToken`) and
  // end-of-vision (`ExecutorVisionData::kEndToken`) sentinel tokens via
  // `end_of_multi_modal_embedding_lookups_`, but cannot resolve raw multimodal
  // soft-token placeholders (`kSpecialToken`). Token-input models write `ids`
  // directly into an int32 token tensor and require `pending_id >= 0`.
  const int pending_id = pending.token[0]->id();
  const bool is_end_of_multimodal_token =
      (pending_id == ExecutorAudioData::kEndToken ||
       pending_id == ExecutorVisionData::kEndToken) &&
      signatures_.input_embeddings.has_value();
  if (pending_id < 0 && !is_end_of_multimodal_token) {
    return absl::FailedPreconditionError(
        "Draft verification can't follow multimodal input directly.");
  }
  // Like the MTP rounds of `Decode()`, stays within the context, so that the
  // new pending token has a KV cache slot.
  const int current_step = llm_context_->runtime_state().current_step;
  const int max_num_tokens =
      static_cast<int>(executor_settings_.GetMaxNumTokens());
  if (current_step + static_cast<int>(draft_token_ids.size()) + 1 >
      max_num_tokens) {
    return ContextLimitReachedError(absl::StrCat(
        "The draft of ", draft_token_ids.size(),
        " tokens leaves no room for the token after it in the context: ",
        current_step, " of ", max_num_tokens, " tokens are used."));
  }
  // Near the end of the KV cache, verifies as many passes as fit, as a decode
  // stops at the end of the context.
  const int kv_cache_size = state_->GetNumEntries();
  if (!draft_verifier_->PassFits(pending.step, kv_cache_size)) {
    return ContextLimitReachedError(
        absl::StrCat("No verify pass fits into the KV cache of ", kv_cache_size,
                     " entries at position ", pending.step, "."));
  }
  auto* litert_state = dynamic_cast<LitertState*>(state_.get());
  RET_CHECK(litert_state != nullptr);

  // Prepares like a decode step, which feeds the pending token to the
  // constraint only if a decode produced it. `PrepareFirstDecode()`, which
  // marks the pending token as decoded, waits for the first committed pass, so
  // that a cancelled or failed verification leaves a prefilled one as it is.
  const absl::Time start_time = absl::Now();
  bool feed_pending_token = llm_context_->runtime_state().ran_decode;
  mtp_primed_ = false;
  ABSL_RETURN_IF_ERROR(InitializeSampler());
  // The verify passes don't run the decode that the sampler may have already
  // run for the pending token, and a committed pass changes the pending token.
  // Reset before the first pass, so that a decode after a cancelled or failed
  // verification doesn't reuse the stale logits.
  if (sampler_ != nullptr && sampler_->HandlesInput()) {
    ABSL_RETURN_IF_ERROR(SetSamplerInputHandling(/*reset=*/true));
  }
  draft_verifier_->SetSamplerConfig(GetVerifierSamplerParams());

  DraftVerificationResult result;
  int num_passes = 0;
  int num_verified_drafts = draft_token_ids.size();
  int num_lenient_accepted = 0;
  // The draft tokens that remain.
  absl::Span<const int> drafts = draft_token_ids;
  while (true) {
    if (decode_params.GetCancelled() != nullptr &&
        decode_params.GetCancelled()->load(std::memory_order_relaxed)) {
      if (num_passes == 0) {
        return absl::CancelledError("Draft verification was cancelled.");
      }
      // Returns the tokens that the completed passes committed, so that the
      // caller sees every token of the context before it notices the
      // cancellation. Only completed verifications count in the stats.
      return result;
    }
    // Unlike a decode step, a pass only needs the pending token's id: it looks
    // up the embeddings of all its tokens itself.
    const ProcessedTokens::StepAndToken step_and_token =
        llm_context_->processed_context()
            .processed_tokens()
            .GetNextUnprocessedToken();
    RET_CHECK_EQ(step_and_token.token.size(), 1);
    if (num_passes > 0 &&
        !draft_verifier_->PassFits(step_and_token.step, kv_cache_size)) {
      // The draft tokens that remain aren't verified.
      num_verified_drafts -= drafts.size();
      break;
    }
    ABSL_ASSIGN_OR_RETURN(
        const VerifyPassOutcome outcome,
        draft_verifier_->VerifyPass(
            step_and_token.step, step_and_token.token[0]->id(), drafts,
            *litert_state, decode_params.GetConstrainedDecoder(),
            feed_pending_token, decode_params.GetRandomState()));
    ++num_passes;

    // Commits the pass: the pending token and the accepted draft inputs are
    // processed, and the last new token is pending.
    std::vector<int> new_tokens(drafts.begin(),
                                drafts.begin() + outcome.num_accepted);
    if (outcome.next_token.has_value()) {
      new_tokens.push_back(*outcome.next_token);
    }
    RET_CHECK(!new_tokens.empty());
    ABSL_RETURN_IF_ERROR(PrepareFirstDecode());
    ABSL_RETURN_IF_ERROR(
        ConsumePendingOrAddProcessedToken(step_and_token.token));
    if (new_tokens.size() > 1) {
      llm_context_->processed_context().processed_tokens().AddProcessedTokens(
          std::vector<int>(new_tokens.begin(), new_tokens.end() - 1));
    }
    ABSL_RETURN_IF_ERROR(llm_context_->processed_context()
                             .processed_tokens()
                             .AddPendingInputToken({std::make_shared<TokenData>(
                                 new_tokens.back())}));
    llm_context_->runtime_state().current_step += new_tokens.size();
    feed_pending_token = true;
    result.tokens.insert(result.tokens.end(), new_tokens.begin(),
                         new_tokens.end());
    result.num_accepted += outcome.num_accepted;
    num_lenient_accepted += outcome.num_lenient_accepted;
    drafts.remove_prefix(outcome.num_accepted);
    if (outcome.next_token.has_value() || drafts.empty()) {
      break;
    }
  }

  executor_stats_.AccumulateDraftVerification(
      num_passes, num_verified_drafts, result.num_accepted,
      result.tokens.size(), absl::Now() - start_time);
  executor_stats_.AccumulateDraftVerifyLenientAccepted(num_lenient_accepted);
  return result;
}

/* ===========================================================================*/
/* LlmLiteRtCompiledModelExecutorDynamic */
/* ===========================================================================*/

absl::Status LlmLiteRtCompiledModelExecutorDynamic::Reset() {
  InvalidateCachedDecodePlan();
  state_.reset();
  ABSL_RETURN_IF_ERROR(LlmLiteRtCompiledModelExecutorBase::Reset());
  LITERT_ASSIGN_OR_RETURN(
      state_, LitertState::Create(
                  env_, *compiled_model_, "prefill", executor_metadata_,
                  LitertState::AllocationPolicy::kInplace,
                  /*batch_size=*/1, /*clear_kv_cache_before_prefill=*/true));
  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorDynamic::Prefill(
    const ExecutorInputs& inputs, const ExecutorPrefillParams& params) {

  // Only accept batch size 1 for now.
  LITERT_RETURN_IF_ERROR(PrepareFirstPrefillAfterDecode(0));

  if (embedding_lookup_ != nullptr) {
    ABSL_RETURN_IF_ERROR(embedding_lookup_->UpdateMultiModalEmbeddings(inputs));
  }
  auto cleanup = absl::MakeCleanup([this]() {
    if (embedding_lookup_ != nullptr) {
      embedding_lookup_->CleanupMultiModalEmbeddings().IgnoreError();
    }
  });

  LITERT_ASSIGN_OR_RETURN(auto token_ids_buffer, inputs.GetTextTokenIdsPtr());
  LITERT_ASSIGN_OR_RETURN(auto tensor_type, token_ids_buffer->TensorType());
  RET_CHECK_EQ(tensor_type.Layout().Dimensions()[0], 1);
  RET_CHECK_GT(tensor_type.Layout().Dimensions()[1], 0)
      << "Prefill token ids must be non-empty.";
  LITERT_ASSIGN_OR_RETURN(absl::Span<int> ids,
                          ReferTensorBufferAsSpan<int32_t>(*token_ids_buffer));

  std::optional<MropePositionResult> mrope_result;
  int mrope_start_phys = 0;
  if (prefill_signatures_.input_mrope_positions.has_value()) {
    ABSL_RETURN_IF_ERROR(RollBackProcessedTokens());
    mrope_start_phys = llm_context_->runtime_state().current_step;
    const int start_rope =
        mrope_start_phys + llm_context_->runtime_state().mrope_position_delta;
    absl::Span<const VisionGridSize> vision_grids;
    if (auto vision_data = inputs.GetVisionDataPtr(); vision_data.ok()) {
      vision_grids = (*vision_data)->GetVisionGridSizes();
    }
    mrope_result =
        ComputeMropePositions(ids, vision_grids, mrope_start_phys, start_rope);
  }

  absl::Cleanup commit_mrope = [&] {
    if (mrope_result.has_value()) {
      CommitMropePrefix(llm_context_->runtime_state(), *mrope_result,
                        mrope_start_phys);
    }
  };

  if (prefill_chunk_size_ <= 0) {
    absl::Span<const MropePosition> chunk_mrope =
        mrope_result.has_value() ? absl::MakeConstSpan(mrope_result->positions)
                                 : absl::Span<const MropePosition>{};
    ABSL_RETURN_IF_ERROR(PrefillInternal(ids, params, chunk_mrope));
    std::move(commit_mrope).Invoke();
    params.RecordProgress();
    return absl::OkStatus();
  }

  size_t mrope_offset = 0;
  while (!ids.empty()) {
    int chunk_size =
        std::min(static_cast<int>(ids.size()), prefill_chunk_size_);
    absl::Span<int> chunk_ids = ids.first(chunk_size);
    ids = ids.subspan(chunk_size);
    absl::Span<const MropePosition> chunk_mrope;
    if (mrope_result.has_value()) {
      chunk_mrope = absl::MakeConstSpan(mrope_result->positions)
                        .subspan(mrope_offset, chunk_size);
      mrope_offset += chunk_size;
    }
    ABSL_RETURN_IF_ERROR(PrefillInternal(chunk_ids, params, chunk_mrope));
    params.RecordProgress();
  }
  std::move(commit_mrope).Invoke();
  return absl::OkStatus();
}

absl::Status LlmLiteRtCompiledModelExecutorDynamic::PrefillInternal(
    absl::Span<int> ids, const ExecutorPrefillParams& params,
    absl::Span<const MropePosition> mrope_positions) {
  ABSL_RETURN_IF_ERROR(RollBackProcessedTokens());
  // Check if have a pending input token. Note that 'internal_start_step' is
  // always equal to the number of processed tokens plus 1.
  ProcessedTokens::StepAndToken step_and_token =
      llm_context_->processed_context()
          .processed_tokens()
          .GetNextUnprocessedToken();
  bool has_pending_input_token = !step_and_token.token.empty();
  int prefill_length = has_pending_input_token ? ids.size() : ids.size() - 1;
  // If there is no pending input token and no input token to prefill, we can
  // return early by storing the token as a pending input token.
  if (!has_pending_input_token && prefill_length == 0) {
    auto pending_token = std::make_shared<TokenData>(ids[0]);
    ABSL_RETURN_IF_ERROR(LookupPendingTokenEmbeddings(*pending_token));
    ABSL_RETURN_IF_ERROR(llm_context_->processed_context()
                             .processed_tokens()
                             .AddPendingInputToken({std::move(pending_token)}));
    if (prefill_signatures_.input_mrope_positions.has_value()) {
      auto& runtime_state = llm_context_->runtime_state();
      if (!mrope_positions.empty()) {
        runtime_state.pending_mrope_pos = mrope_positions[0];
      } else {
        const int32_t p =
            runtime_state.current_step + runtime_state.mrope_position_delta;
        runtime_state.pending_mrope_pos = MropePosition{p, p, p};
      }
    }
    ++llm_context_->runtime_state().current_step;
    return absl::OkStatus();
  }

  auto* litert_state = dynamic_cast<LitertState*>(state_.get());
  RET_CHECK(litert_state != nullptr);

  int kv_length = litert_state->GetNumEntries();
  if (kv_length == 1 && step_and_token.step == 0) {
    LITERT_RETURN_IF_ERROR(litert_state->Resize(
        *compiled_model_, kPrefillSignatureRunner, prefill_length));
    kv_length = prefill_length;
  } else {
    int free_kv_entries = kv_length - step_and_token.step;
    if (prefill_length > free_kv_entries) {
      int new_kv_seq_len = kv_length + prefill_length;
      LITERT_RETURN_IF_ERROR(litert_state->Resize(
          *compiled_model_, kPrefillSignatureRunner, new_kv_seq_len));
      kv_length = new_kv_seq_len;
    }
  }

  absl::flat_hash_map<absl::string_view, TensorBuffer> prefill_input_buffers;
  ABSL_RETURN_IF_ERROR(CreatePrefillInputBuffers(
      "prefill", prefill_length, kv_length, prefill_input_buffers));
  absl::flat_hash_map<absl::string_view, TensorBuffer> prefill_output_buffers;
  ABSL_RETURN_IF_ERROR(CreatePrefillOutputBuffers("prefill", prefill_length,
                                                  prefill_output_buffers));

  bool async = !params.GetWaitForCompletion();
  return LlmLiteRtCompiledModelExecutorBase::PrefillInternal(
      "prefill", prefill_input_buffers, prefill_output_buffers, ids, async,
      /*inputs=*/nullptr, mrope_positions);
}

absl::Status LlmLiteRtCompiledModelExecutorDynamic::DecodeInternal(
    const std::vector<std::shared_ptr<TokenData>>& token,
    TensorBuffer& output_logits) {
  auto* litert_state = dynamic_cast<LitertState*>(state_.get());
  RET_CHECK(litert_state != nullptr);

  int current_kv_len = litert_state->GetNumEntries();

  if (current_kv_len <= llm_context_->runtime_state().current_step - 1) {
    int entries_to_add = kv_increament_size_;
    int new_kv_len = current_kv_len + entries_to_add;
    LITERT_RETURN_IF_ERROR(litert_state->Resize(
        *compiled_model_, kDecodeSignatureRunner, new_kv_len));
    current_kv_len = new_kv_len;
  }

  ABSL_RETURN_IF_ERROR(ResolveDynamicShape(*compiled_model_, "decode",
                                           signatures_.input_attn_mask.value(),
                                           current_kv_len));
  LITERT_ASSIGN_OR_RETURN(auto attn_mask_buffer,
                          compiled_model_->CreateInputBuffer(
                              "decode", signatures_.input_attn_mask.value()));
  decode_input_buffers_.insert_or_assign(signatures_.input_attn_mask.value(),
                                         std::move(attn_mask_buffer));

  return LlmLiteRtCompiledModelExecutorBase::DecodeInternal(token,
                                                            output_logits);
}

// static
// Creates a LlmLiteRtCompiledModelExecutorDynamic from a LiteRt model.
absl::StatusOr<std::unique_ptr<LlmLiteRtCompiledModelExecutorDynamic>>
LlmLiteRtCompiledModelExecutorDynamic::Create(
    LlmExecutorSettings executor_settings, Environment& lrt_env,
    ModelResources& resources) {
  if (executor_settings.UsesGpuFp16WithFp32Accum()) {
    return absl::UnimplementedError(
        "fp16_fp32_accum requires a static GPU LLM executor.");
  }
  ABSL_ASSIGN_OR_RETURN(
      auto litert_model,
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  if (!litert_model || !*litert_model) {
    return absl::InternalError("Failed to build LiteRt model");
  }
  ABSL_ASSIGN_OR_RETURN(
      auto compilation_options,
      CreateCompilationOptions(executor_settings, ActivationDataType::FLOAT32,
                               /*signatures=*/std::nullopt,
                               /*cache_suffix=*/std::nullopt, &resources));

  ABSL_RETURN_IF_ERROR(SetExternalWeightOptions(
      resources, proto::LlmMetadata::TF_LITE_PREFILL_DECODE,
      compilation_options));

  LITERT_ASSIGN_OR_RETURN(
      auto compiled_model,
      CompiledModel::Create(lrt_env, litert_model->Get(), compilation_options));

  return Create(std::move(executor_settings), lrt_env,
                std::make_unique<CompiledModel>(std::move(compiled_model)),
                &resources);
}

absl::StatusOr<std::unique_ptr<LlmLiteRtCompiledModelExecutorDynamic>>
LlmLiteRtCompiledModelExecutorDynamic::Create(
    LlmExecutorSettings executor_settings, Environment& lrt_env,
    std::unique_ptr<CompiledModel> compiled_model, ModelResources* resources,
    std::unique_ptr<EmbeddingLookupManager> embedding_lookup,
    std::unique_ptr<EmbeddingLookupManager> per_layer_embedding_lookup,
    std::unique_ptr<CompiledModel> compiled_mtp_drafter_model) {
  if (executor_settings.UsesGpuFp16WithFp32Accum()) {
    return absl::UnimplementedError(
        "fp16_fp32_accum requires a static GPU LLM executor.");
  }
  const proto::ExecutorMetadata* executor_metadata = nullptr;
  ABSL_RETURN_IF_ERROR(InitializeAuxiliaryExecutorComponents(
      lrt_env, resources, embedding_lookup, per_layer_embedding_lookup,
      executor_metadata));

  std::string weight_cache_path = executor_settings.GetCacheDir();

  const Backend backend = executor_settings.GetBackend();
  RET_CHECK_EQ(backend, Backend::CPU)
      << "LlmLiteRtCompiledModelExecutorDynamic only supports CPU backend.";
  uint32_t kv_increament_size = 0;
  int prefill_chunk_size = -1;
  {
    ABSL_ASSIGN_OR_RETURN(const auto& cpu_config,
                          executor_settings.GetBackendConfig<CpuConfig>());
    kv_increament_size = cpu_config.kv_increment_size;
    prefill_chunk_size = cpu_config.prefill_chunk_size;
    RET_CHECK_GT(kv_increament_size, 0)
        << "KV increment size must be greater than 0.";
  }

  LITERT_ASSIGN_OR_RETURN(auto decode_signature, compiled_model->FindSignature(
                                                     kDecodeSignatureRunner));
  ABSL_ASSIGN_OR_RETURN(
      ModelSignatures signatures,
      GetModelSignaturesFromInputOutputNames(decode_signature.InputNames(),
                                             decode_signature.OutputNames()));

  LITERT_ASSIGN_OR_RETURN(
      const SimpleSignature& output_logits_sig,
      compiled_model->FindSignature(kDecodeSignatureRunner));
  LITERT_ASSIGN_OR_RETURN(
      const RankedTensorType output_logits_tensor_type,
      output_logits_sig.OutputTensorType(signatures.output_logits));
  RET_CHECK(output_logits_tensor_type.Layout().Dimensions().size() == 3)
      << "Output logits must be (batch, seq, vocab)";
  int batch_size = output_logits_tensor_type.Layout().Dimensions()[0];
  RET_CHECK_EQ(batch_size, 1) << "Only support batch size 1 for now.";

  bool clear_kv_cache_before_prefill =
      !executor_settings.GetAdvancedSettings() ||
      executor_settings.GetAdvancedSettings()->clear_kv_cache_before_prefill;

  LITERT_ASSIGN_OR_RETURN(
      auto state, LitertState::Create(
                      lrt_env, *compiled_model, "prefill", executor_metadata,
                      LitertState::AllocationPolicy::kInplace, batch_size,
                      clear_kv_cache_before_prefill));

  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_input_buffers;
  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_output_buffers;

  for (auto input_name : decode_signature.InputNames()) {
    if (IsLoRABufferInputName(input_name)) {
      // We let LoraManager or BindZeroLoRABuffers handle LoRA inputs.
      continue;
    }
    if (state->Contains(input_name)) {
      continue;
    }
    bool is_attn_mask_input =
        signatures.input_attn_mask.has_value() &&
        absl::StartsWith(input_name, signatures.input_attn_mask.value());
    if (!is_attn_mask_input) {
      LITERT_ASSIGN_OR_RETURN(auto input_buffer,
                              compiled_model->CreateInputBuffer(
                                  kDecodeSignatureRunner, input_name));
      decode_input_buffers.insert_or_assign(input_name,
                                            std::move(input_buffer));
    }
  }
  for (auto output_name : decode_signature.OutputNames()) {
    if (state->Contains(output_name)) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(auto output_buffer,
                            compiled_model->CreateOutputBuffer(
                                kDecodeSignatureRunner, output_name));
    decode_output_buffers.insert_or_assign(output_name,
                                           std::move(output_buffer));
  }

  bool enable_profiling =
      executor_settings.GetAdvancedSettings() &&
      executor_settings.GetAdvancedSettings()->enable_profiling;
  auto executor = absl::WrapUnique(new LlmLiteRtCompiledModelExecutorDynamic(
      std::move(executor_settings), lrt_env, std::move(compiled_model),
      std::move(decode_input_buffers), std::move(decode_output_buffers),
      std::move(state), prefill_chunk_size, kv_increament_size, signatures,
      batch_size, std::move(weight_cache_path), std::move(embedding_lookup),
      std::move(per_layer_embedding_lookup),
      /*use_fp16_precision=*/false,
      /*logits_data_type=*/LogitsDataType::FLOAT32, executor_metadata,
      resources));
  if (LoadsMtpDrafterAtCreation(executor->executor_settings_, resources)) {
    // Created after the executor, so that the drafter's verify passes run
    // with the executor's pass runner.
    ABSL_ASSIGN_OR_RETURN(
        executor->mtp_drafter_,
        CreateMtpDrafter(lrt_env, *resources, executor->executor_settings_,
                         *executor->compiled_model_,
                         executor->embedding_lookup_.get(),
                         executor->per_layer_embedding_lookup_.get(),
                         executor_metadata, executor->CreateVerifyPassRunner(),
                         std::move(compiled_mtp_drafter_model)));
    executor->mtp_drafter_->SetRunOptionsFactory(
        &executor->run_options_factory_);
  }
  if (enable_profiling) {
    auto status = executor->StartProfiling();
    if (!status.ok()) {
      ABSL_LOG(WARNING) << "Failed to start profiling: " << status;
    }
  }
  return executor;
}

}  // namespace litert::lm
