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

#include "runtime/executor/llm_litert_npu_compiled_model_executor.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/log/log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/c/litert_model_types.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_expected.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler_factory.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/components/sampling_uniforms.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/legacy_map_state.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_processed_context.h"
#include "runtime/executor/npu/llm_litert_npu_compiled_model_executor_utils.h"
#include "runtime/executor/npu/llm_litert_npu_dynamism.h"
#include "runtime/executor/npu/llm_litert_npu_embedder.h"
#include "runtime/executor/npu/llm_litert_npu_kv_cache.h"
#include "runtime/executor/npu/llm_litert_npu_mask.h"
#include "runtime/executor/npu/llm_litert_npu_ring_buffer_state.h"
#include "runtime/executor/npu/llm_litert_npu_rope.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/status_macros.h"  // NOLINT
#include "runtime/util/tensor_buffer_util.h"

namespace litert::lm {

namespace {
using ::litert::CompiledModel;
using ::litert::Environment;
using ::litert::Expected;
using ::litert::Model;
using ::litert::Options;
using ::litert::TensorBuffer;

bool IsGreedySampler(const proto::SamplerParameters& params) {
  if (params.type() == proto::SamplerParameters::TYPE_UNSPECIFIED ||
      params.type() == proto::SamplerParameters::GREEDY) {
    return true;
  }
  const proto::SamplerParameters normalized = NormalizeSamplerParams(params);
  return normalized.k() <= 1 || normalized.temperature() <= 0.0f;
}

class CompiledModelWrapper : public ::litert::CompiledModel {
 public:
  static ::litert::Expected<::litert::CompiledModel> Create(
      ::litert::Environment& env, const LiteRtModel litert_model,
      ::litert::Options& compilation_options) {
    return ::litert::CompiledModel::Create(env, litert_model,
                                           compilation_options);
  }
  static ::litert::Expected<::litert::CompiledModel> Create(
      ::litert::Environment& env, const LiteRtModel litert_model,
      litert::HwAccelerators accelerators) {
    return ::litert::CompiledModel::Create(env, litert_model, accelerators);
  }
};

using LogitsQuantizationParams =
    LlmLiteRtNpuCompiledModelExecutor::LogitsQuantizationParams;

constexpr absl::string_view kv_cache_k_root_name = kKvCacheKRootName;
constexpr absl::string_view kv_cache_v_root_name = kKvCacheVRootName;
constexpr absl::string_view kv_cache_c_root_name = kKvCacheCRootName;
constexpr absl::string_view kv_cache_slice_k_root_name = kKvCacheSliceKRootName;
constexpr absl::string_view kv_cache_slice_v_root_name = kKvCacheSliceVRootName;
constexpr absl::string_view kv_cache_slice_c_root_name = kKvCacheSliceCRootName;

constexpr char cache_k31[] = "kv_cache_k_31";
constexpr char cache_k25[] = "kv_cache_k_25";
constexpr char cache_v25[] = "kv_cache_v_25";
constexpr char cache_k23[] = "kv_cache_k_23";
constexpr char cache_v23[] = "kv_cache_v_23";
constexpr char cache_k17[] = "kv_cache_k_17";
constexpr char cache_v17[] = "kv_cache_v_17";

// Dynamic (resizable) KV cache allocation settings. These only apply to models
// exported with a dynamic KV cache and are ignored for static models.
// TODO: b/565760564 - For now these are read from environment variables; read
// them from `NpuConfig` once the corresponding config fields are available.
constexpr char kDynamicKvCacheInitialSizeEnvVar[] =
    "LITERT_LM_NPU_DYNAMIC_KV_CACHE_INITIAL_SIZE";
constexpr char kDynamicKvCacheGrowthStepEnvVar[] =
    "LITERT_LM_NPU_DYNAMIC_KV_CACHE_GROWTH_STEP";

// Returns the integer value of the environment variable `name`, or
// `default_value` if it is unset or not a valid integer.
int GetIntFromEnvOrDefault(const char* name, int default_value) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    return default_value;
  }
  int parsed = 0;
  if (!absl::SimpleAtoi(value, &parsed)) {
    ABSL_LOG(WARNING) << "Ignoring invalid value '" << value << "' for " << name
                      << "; using " << default_value << ".";
    return default_value;
  }
  return parsed;
}

// Number of tokens the dynamic KV cache is allocated for when the executor is
// created. 0 (default) allocates the full `max_num_tokens` up front; a positive
// value allocates only this many tokens and grows the KV cache on demand.
int GetDynamicKvCacheInitialSize() {
  return GetIntFromEnvOrDefault(kDynamicKvCacheInitialSizeEnvVar,
                                /*default_value=*/0);
}

// Minimum number of tokens by which the dynamic KV cache is grown whenever it
// runs out of capacity.
int GetDynamicKvCacheGrowthStep() {
  return GetIntFromEnvOrDefault(kDynamicKvCacheGrowthStepEnvVar,
                                /*default_value=*/512);
}

bool IsQuantizedIntegerElementType(::litert::ElementType type) {
  switch (type) {
    case ::litert::ElementType::Int2:
    case ::litert::ElementType::Int4:
    case ::litert::ElementType::UInt4:
    case ::litert::ElementType::Int8:
    case ::litert::ElementType::UInt8:
    case ::litert::ElementType::Int16:
    case ::litert::ElementType::UInt16:
      return true;
    default:
      return false;
  }
}
// Duplicates the buffer named `name` in `preferred`, or `fallback` if
// `preferred` has no buffer of that name.
::litert::Expected<::litert::TensorBuffer> DuplicatePreferring(
    const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        preferred,
    absl::string_view name, const ::litert::TensorBuffer& fallback) {
  auto it = preferred.find(name);
  return (it != preferred.end() ? it->second : fallback).Duplicate();
}

}  // namespace

LlmLiteRtNpuCompiledModelExecutor::~LlmLiteRtNpuCompiledModelExecutor() {
  ABSL_VLOG(1) << "LatencyStats: " << GetLatencyStats();
}

// Allocates input and output buffers for the text decoder compiled model:
// - text_decoder_{prefill,decode,verify}_input_buffers: Stores all non-KV-cache
//   input buffers (embeddings, attention masks, RoPE, sequence positions) that
//   will be shared with auxiliary model outputs (Embedder, Mask, RoPE).
// - input_kv_cache_buffers: Stores persistent full KV cache input tensor
//   buffers across all layers, shared across all execution stages.
// - {prefill,decode,verify}_output_kv_cache_slice_buffers: Stores the newly
//   computed KV cache slices output by the text decoder, to be written into the
//   persistent input_kv_cache_buffers during cache update.
absl::StatusOr<int>
LlmLiteRtNpuCompiledModelExecutor::AllocateTextDecoderBuffers(
    litert::Environment& env, const litert::Model* text_decoder_model,
    CompiledModel& text_decoder_compiled_model,
    const ResolvedPrefillSignatures& prefill_signatures,
    absl::string_view decode_signature, absl::string_view verify_signature,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        text_decoder_prefill_input_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        text_decoder_decode_input_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        text_decoder_verify_input_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        input_kv_cache_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        prefill_output_kv_cache_slice_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        decode_output_kv_cache_slice_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        verify_output_kv_cache_slice_buffers,
    absl::flat_hash_map<absl::string_view, HWQuantParams>& kv_quant_params,
    int64_t kv_cache_init_value, std::optional<int> requested_context_size) {
  int resolved_context_size = 0;
  if (requested_context_size.has_value()) {
    LITERT_ASSIGN_OR_RETURN(
        resolved_context_size,
        NpuDynamismHelper::ResizeDynamicInputs(text_decoder_compiled_model,
                                               prefill_signatures.prefill,
                                               *requested_context_size));
    LITERT_ASSIGN_OR_RETURN(resolved_context_size,
                            NpuDynamismHelper::ResizeDynamicInputs(
                                text_decoder_compiled_model, decode_signature,
                                resolved_context_size));
  } else {
    auto decode_sig = text_decoder_model->FindSignature(decode_signature);
    if (decode_sig.HasValue()) {
      for (auto input_name : decode_sig->InputNames()) {
        if (absl::StartsWith(input_name, kv_cache_k_root_name) ||
            absl::StartsWith(input_name, kv_cache_v_root_name) ||
            absl::StartsWith(input_name, kv_cache_c_root_name)) {
          auto tensor = decode_sig->InputTensor(input_name);
          if (tensor.HasValue()) {
            auto type = tensor->RankedTensorType();
            if (type.HasValue()) {
              for (auto dim : type->Layout().Dimensions()) {
                resolved_context_size = std::max(resolved_context_size, dim);
              }
            }
          }
        }
      }
    }
  }

  // Initialize kv_quant_params from the prefill signature output tensors if
  // available.
  LITERT_ASSIGN_OR_RETURN(auto prefill_sig, text_decoder_model->FindSignature(
                                                prefill_signatures.prefill));
  for (auto output_name : prefill_sig.OutputNames()) {
    if (absl::StartsWith(output_name, kv_cache_slice_k_root_name) ||
        absl::StartsWith(output_name, kv_cache_slice_v_root_name)) {
      auto tensor_expected = prefill_sig.OutputTensor(output_name);
      if (tensor_expected.HasValue()) {
        HWQuantParams q_params;
        if (tensor_expected->HasQuantization()) {
          auto pq = tensor_expected->PerTensorQuantization();
          q_params.scale = pq.scale;
          q_params.zero_point = pq.zero_point;
        }
        kv_quant_params[output_name] = q_params;
      }
    }
  }

  // Create input buffers for decode signature. We create input_kv_cache_buffers
  // from decode_sig first so that all layers (including the last layer, which
  // may have float32 dummy inputs in prefill) receive the correct decode dtype
  // (e.g. int16_t) and NPU buffer requirements for persistent decoding and
  // cache updates. Any size/dtype mismatch in prefill will be corrected in
  // CreateTextDecoderInferenceContext.
  LITERT_ASSIGN_OR_RETURN(auto decode_sig,
                          text_decoder_model->FindSignature(decode_signature));
  // Insert with insert_or_assign: operator[] default-constructs
  // TensorBuffer(), which creates LiteRT's default Environment.
  for (auto input_name : decode_sig.InputNames()) {
    if (absl::StartsWith(input_name, kv_cache_k_root_name) ||
        absl::StartsWith(input_name, kv_cache_v_root_name) ||
        absl::StartsWith(input_name, kv_cache_c_root_name)) {
      if (!input_kv_cache_buffers.contains(input_name)) {
        LITERT_ASSIGN_OR_RETURN(auto kv_buf,
                                text_decoder_compiled_model.CreateInputBuffer(
                                    decode_signature, input_name));
        LITERT_RETURN_IF_ERROR(FillKVCacheBuffer(kv_buf, kv_cache_init_value));
        input_kv_cache_buffers.insert_or_assign(input_name, std::move(kv_buf));
      }
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(auto decode_in_buf,
                            text_decoder_compiled_model.CreateInputBuffer(
                                decode_signature, input_name));
    decode_in_buf.Clear();
    text_decoder_decode_input_buffers.insert_or_assign(
        input_name, std::move(decode_in_buf));
  }

  // Create input buffers for prefill signature. Skip kv cache input buffers as
  // they are already created with the decode signature.
  for (auto input_name : prefill_sig.InputNames()) {
    if (absl::StartsWith(input_name, kv_cache_k_root_name) ||
        absl::StartsWith(input_name, kv_cache_v_root_name) ||
        absl::StartsWith(input_name, kv_cache_c_root_name)) {
      if (!input_kv_cache_buffers.contains(input_name)) {
        LITERT_ASSIGN_OR_RETURN(auto kv_buf,
                                text_decoder_compiled_model.CreateInputBuffer(
                                    prefill_signatures.prefill, input_name));
        LITERT_RETURN_IF_ERROR(FillKVCacheBuffer(kv_buf, kv_cache_init_value));
        input_kv_cache_buffers.insert_or_assign(input_name, std::move(kv_buf));
      }
    } else {
      LITERT_ASSIGN_OR_RETURN(auto prefill_in_buf,
                              text_decoder_compiled_model.CreateInputBuffer(
                                  prefill_signatures.prefill, input_name));
      prefill_in_buf.Clear();
      text_decoder_prefill_input_buffers.insert_or_assign(
          input_name, std::move(prefill_in_buf));
    }
  }

  // Create output buffers for prefill signature.
  for (auto output_name : prefill_sig.OutputNames()) {
    if (absl::StartsWith(output_name, kv_cache_slice_k_root_name) ||
        absl::StartsWith(output_name, kv_cache_slice_v_root_name) ||
        absl::StartsWith(output_name, kv_cache_slice_c_root_name)) {
      LITERT_ASSIGN_OR_RETURN(auto slice_buf,
                              text_decoder_compiled_model.CreateOutputBuffer(
                                  prefill_signatures.prefill, output_name));
      prefill_output_kv_cache_slice_buffers.insert_or_assign(
          output_name, std::move(slice_buf));
    }
  }
  // Create output buffers for decode signature.
  for (auto output_name : decode_sig.OutputNames()) {
    if (absl::StartsWith(output_name, kv_cache_slice_k_root_name) ||
        absl::StartsWith(output_name, kv_cache_slice_v_root_name) ||
        absl::StartsWith(output_name, kv_cache_slice_c_root_name)) {
      LITERT_ASSIGN_OR_RETURN(auto slice_buf,
                              text_decoder_compiled_model.CreateOutputBuffer(
                                  decode_signature, output_name));
      decode_output_kv_cache_slice_buffers.insert_or_assign(
          output_name, std::move(slice_buf));
    }
  }

  // Create input/output buffers for verify signature if it exists.
  auto verify_sig = text_decoder_model->FindSignature(verify_signature);
  if (verify_sig) {
    for (auto input_name : verify_sig->InputNames()) {
      LITERT_ASSIGN_OR_RETURN(auto verify_in_buf,
                              text_decoder_compiled_model.CreateInputBuffer(
                                  verify_signature, input_name));
      verify_in_buf.Clear();
      text_decoder_verify_input_buffers.insert_or_assign(
          input_name, std::move(verify_in_buf));
    }
    for (auto output_name : verify_sig->OutputNames()) {
      if (absl::StartsWith(output_name, kv_cache_slice_k_root_name) ||
          absl::StartsWith(output_name, kv_cache_slice_v_root_name) ||
          absl::StartsWith(output_name, kv_cache_slice_c_root_name)) {
        LITERT_ASSIGN_OR_RETURN(auto slice_buf,
                                text_decoder_compiled_model.CreateOutputBuffer(
                                    verify_signature, output_name));
        verify_output_kv_cache_slice_buffers.insert_or_assign(
            output_name, std::move(slice_buf));
      }
    }
  }

  return resolved_context_size;
}

absl::StatusOr<InferenceContext>
LlmLiteRtNpuCompiledModelExecutor::CreateTextDecoderInferenceContext(
    ::litert::Environment& env,
    ::litert::CompiledModel& text_decoder_compiled_model,
    const ResolvedPrefillSignatures& prefill_signatures,
    absl::string_view decode_signature, absl::string_view verify_signature,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        input_kv_cache_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        prefill_output_kv_cache_slice_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        decode_output_kv_cache_slice_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        verify_output_kv_cache_slice_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        text_decoder_prefill_input_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        text_decoder_decode_input_buffers,
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        text_decoder_verify_input_buffers) {
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      prefill_input_buffers;
  {
    for (const auto& [key, value] : text_decoder_prefill_input_buffers) {
      LITERT_ASSIGN_OR_RETURN(auto dup, value.Duplicate());
      prefill_input_buffers.insert_or_assign(key, std::move(dup));
    }
    // Duplicate all kv cache buffers to prefill inputs.
    LITERT_ASSIGN_OR_RETURN(
        size_t prefill_sig_idx,
        text_decoder_compiled_model.GetSignatureIndex(
            prefill_signatures.prefill));
    LITERT_ASSIGN_OR_RETURN(
        auto prefill_input_names,
        text_decoder_compiled_model.GetSignatureInputNames(prefill_sig_idx));
    for (const auto& [key, value] : input_kv_cache_buffers) {
      // Check if the kv cache buffer is used in the prefill signature.
      auto it = absl::c_find(prefill_input_names, key);
      if (it == prefill_input_names.end()) {
        continue;
      }
      const size_t input_index =
          static_cast<size_t>(it - prefill_input_names.begin());

      LITERT_ASSIGN_OR_RETURN(
          auto prefill_tensor_type,
          text_decoder_compiled_model.GetInputTensorType(prefill_sig_idx,
                                                         input_index));
      // Models that support dynamic resizing mark their resizable dimensions
      // (e.g., the KV cache context length) with -1 in the TFLite signature, so
      // GetInputTensorType() still reports -1 here.
      // AllocateTextDecoderBuffers() resized the litert::CompiledModel to the
      // actual context length, so read the layout from the CompiledModel, which
      // carries the actual (resized) shape, and compare that against decode's
      // allocated KV cache buffer.
      if (auto prefill_layout =
              text_decoder_compiled_model.GetInputTensorLayout(prefill_sig_idx,
                                                               input_index);
          prefill_layout.HasValue()) {
        prefill_tensor_type =
            RankedTensorType(prefill_tensor_type.ElementType(),
                             std::move(prefill_layout.Value()));
      }
      LITERT_ASSIGN_OR_RETURN(auto decode_tensor_type, value.TensorType());
      if (prefill_tensor_type == decode_tensor_type) {
        LITERT_ASSIGN_OR_RETURN(auto dup, value.Duplicate());
        prefill_input_buffers.insert_or_assign(key, std::move(dup));
      } else if (prefill_tensor_type.Layout() == decode_tensor_type.Layout() &&
                 prefill_tensor_type.ElementType() ==
                     ::litert::ElementType::Float32 &&
                 IsQuantizedIntegerElementType(
                     decode_tensor_type.ElementType())) {
        // TODO(b/416702118): Unconnected KV cache inputs in the prefill
        // signature (e.g. last-layer KV cache tensors) may remain Float32 after
        // quantization while the decode signature quantizes them to an integer
        // type. Allocate a separate cleared buffer for prefill until the
        // exporter strips or matches these inputs.
        ABSL_LOG(WARNING)
            << "KV cache input '" << key << "' has mismatched element types "
            << "between prefill ("
            << static_cast<int>(prefill_tensor_type.ElementType())
            << ") and decode ("
            << static_cast<int>(decode_tensor_type.ElementType())
            << "); allocating a separate cleared prefill buffer.";
        LITERT_ASSIGN_OR_RETURN(auto prefill_buf,
                                text_decoder_compiled_model.CreateInputBuffer(
                                    prefill_signatures.prefill, key));
        prefill_buf.Clear();
        prefill_input_buffers.insert_or_assign(key, std::move(prefill_buf));
      } else {
        return absl::InvalidArgumentError(absl::StrCat(
            "Incompatible KV cache tensor types for '", key,
            "' between prefill (element_type=",
            static_cast<int>(prefill_tensor_type.ElementType()), ", dims=[",
            absl::StrJoin(prefill_tensor_type.Layout().Dimensions(), ", "),
            "]) and decode (element_type=",
            static_cast<int>(decode_tensor_type.ElementType()), ", dims=[",
            absl::StrJoin(decode_tensor_type.Layout().Dimensions(), ", "),
            "])."));
      }
    }
  }
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      prefill_output_buffers;
  {
    // Duplicate all output kv cache slice buffers to prefill output
    // buffers.
    for (const auto& [key, value] : prefill_output_kv_cache_slice_buffers) {
      LITERT_ASSIGN_OR_RETURN(auto dup, value.Duplicate());
      prefill_output_buffers.insert_or_assign(key, std::move(dup));
    }
  }
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      decode_input_buffers;
  {
    for (const auto& [key, value] : text_decoder_decode_input_buffers) {
      LITERT_ASSIGN_OR_RETURN(auto dup, value.Duplicate());
      decode_input_buffers.insert_or_assign(key, std::move(dup));
    }
    // Duplicate all kv cache buffers to decode inputs.
    for (const auto& [key, value] : input_kv_cache_buffers) {
      LITERT_ASSIGN_OR_RETURN(auto dup, value.Duplicate());
      decode_input_buffers.insert_or_assign(key, std::move(dup));
    }
  }
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      decode_output_buffers;
  {
    // Duplicate all output kv cache slice buffers to decode output
    // buffers.
    for (const auto& [key, value] : decode_output_kv_cache_slice_buffers) {
      LITERT_ASSIGN_OR_RETURN(auto dup, value.Duplicate());
      decode_output_buffers.insert_or_assign(key, std::move(dup));
    }

    LITERT_ASSIGN_OR_RETURN(
        auto decode_output_names,
        text_decoder_compiled_model.GetSignatureOutputNames(decode_signature));

    for (const auto& name : decode_output_names) {
      if (name == TextDecoderSignatures::kDecodeLogitsOutput) {
        LITERT_ASSIGN_OR_RETURN(
            auto out_buf,
            text_decoder_compiled_model.CreateOutputBuffer(
                decode_signature, TextDecoderSignatures::kDecodeLogitsOutput));
        decode_output_buffers.insert_or_assign(
            TextDecoderSignatures::kDecodeLogitsOutput, std::move(out_buf));
      } else if (name == TextDecoderSignatures::kLastLayerActivationsOutput) {
        LITERT_ASSIGN_OR_RETURN(
            auto out_buf,
            text_decoder_compiled_model.CreateOutputBuffer(
                decode_signature,
                TextDecoderSignatures::kLastLayerActivationsOutput));
        decode_output_buffers.insert_or_assign(
            TextDecoderSignatures::kLastLayerActivationsOutput,
            std::move(out_buf));
      }
    }
  }

  auto verify_sig = text_decoder_compiled_model.FindSignature(verify_signature);
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      verify_input_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      verify_output_buffers;
  if (verify_sig) {
    for (const auto& [key, value] : text_decoder_verify_input_buffers) {
      LITERT_ASSIGN_OR_RETURN(auto dup, value.Duplicate());
      verify_input_buffers.insert_or_assign(key, std::move(dup));
    }
    // Duplicate all kv cache buffers to verify inputs.
    LITERT_ASSIGN_OR_RETURN(
        auto verify_input_names,
        text_decoder_compiled_model.GetSignatureInputNames(verify_signature));
    for (const auto& [key, value] : input_kv_cache_buffers) {
      if (absl::c_find(verify_input_names, std::string(key)) !=
          verify_input_names.end()) {
        LITERT_ASSIGN_OR_RETURN(auto dup, value.Duplicate());
        verify_input_buffers.insert_or_assign(key, std::move(dup));
      }
    }

    for (const auto& [key, value] : verify_output_kv_cache_slice_buffers) {
      LITERT_ASSIGN_OR_RETURN(auto dup, value.Duplicate());
      verify_output_buffers.insert_or_assign(key, std::move(dup));
    }

    LITERT_ASSIGN_OR_RETURN(
        auto verify_output_names,
        text_decoder_compiled_model.GetSignatureOutputNames(verify_signature));

    for (const auto& name : verify_output_names) {
      if (name == TextDecoderSignatures::kDecodeLogitsOutput) {
        LITERT_ASSIGN_OR_RETURN(
            auto out_buf,
            text_decoder_compiled_model.CreateOutputBuffer(
                verify_signature, TextDecoderSignatures::kDecodeLogitsOutput));
        verify_output_buffers.insert_or_assign(
            TextDecoderSignatures::kDecodeLogitsOutput, std::move(out_buf));
      } else if (name == TextDecoderSignatures::kLastLayerActivationsOutput) {
        LITERT_ASSIGN_OR_RETURN(
            auto out_buf,
            text_decoder_compiled_model.CreateOutputBuffer(
                verify_signature,
                TextDecoderSignatures::kLastLayerActivationsOutput));
        verify_output_buffers.insert_or_assign(
            TextDecoderSignatures::kLastLayerActivationsOutput,
            std::move(out_buf));
      }
    }
  }

  return InferenceContext(
      std::move(prefill_input_buffers), std::move(prefill_output_buffers),
      std::move(decode_input_buffers), std::move(decode_output_buffers),
      std::move(verify_input_buffers), std::move(verify_output_buffers));
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::WarmupInference(
    ::litert::CompiledModel& text_decoder_compiled_model,
    std::vector<NpuContextGroup>& context_groups,
    ::litert::CompiledModel& compiled_model_auxiliary,
    const InferenceContext& rope_inference_context,
    const InferenceContext& mask_inference_context,
    const InferenceContext& cache_update_inference_context,
    MaskUpdateMethod mask_update_method,
    KVCacheUpdateMethod cache_update_method) {
  // We need to fill the embedding input buffers with non-zero values because
  // some of the Gemma3 models contain embedding lookup preprocessing that
  // quantize a float embedding tensor into a quantized embedding tensor and use
  // 'DIV' operations in the process. Without this we risk running into: ERROR:
  // third_party/tensorflow/lite/kernels/div.cc:242 data[i] != 0 was not true.
  // ERROR: Node number 21 (DIV) failed to invoke.

  // Only the context group a session starts in (the smallest context size) is
  // warmed up. The larger groups run for the first time when a session grows
  // into them, so that executor creation does not pay their first-run costs.
  if (!context_groups.empty()) {
    auto& group = context_groups.front();
    if (group.text_decoder_inference_context.decode_input_buffers.contains(
            TextDecoderSignatures::kInputEmbeddings)) {
      LITERT_RETURN_IF_ERROR(Fill(
          group.text_decoder_inference_context
              .decode_input_buffers[TextDecoderSignatures::kInputEmbeddings],
          1));
    }
    if (group.text_decoder_inference_context.prefill_input_buffers.contains(
            TextDecoderSignatures::kInputEmbeddings)) {
      LITERT_RETURN_IF_ERROR(Fill(
          group.text_decoder_inference_context
              .prefill_input_buffers[TextDecoderSignatures::kInputEmbeddings],
          1));
    }
    auto result = text_decoder_compiled_model.Run(
        group.prefill_signatures.prefill,
        group.text_decoder_inference_context.prefill_input_buffers,
        group.text_decoder_inference_context.prefill_output_buffers);
    RET_CHECK(result)
        << "Inference warmup run for Text Decoder (prefill) failed: "
        << result.Error().Message();
    result = text_decoder_compiled_model.Run(
        group.decode_signature,
        group.text_decoder_inference_context.decode_input_buffers,
        group.text_decoder_inference_context.decode_output_buffers);
    RET_CHECK(result)
        << "Inference warmup run for Text Decoder (decode) failed: "
        << result.Error().Message();

    if (compiled_model_auxiliary.FindSignature(group.prefill_signatures.rope)) {
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> rope_out;
      for (const auto& [k, v] : rope_inference_context.prefill_output_buffers) {
        LITERT_ASSIGN_OR_RETURN(
            auto dup,
            DuplicatePreferring(
                group.text_decoder_inference_context.prefill_input_buffers, k,
                v));
        rope_out.insert_or_assign(k, std::move(dup));
      }
      result = compiled_model_auxiliary.Run(
          group.prefill_signatures.rope,
          rope_inference_context.prefill_input_buffers, rope_out);
      RET_CHECK(result)
          << "Inference warmup run for RoPE signature (prefill) failed: "
          << result.Error().Message();
    }

    if (mask_update_method != MaskUpdateMethod::kWH &&
        compiled_model_auxiliary.FindSignature(group.prefill_signatures.mask)) {
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> mask_out;
      for (const auto& [k, v] : mask_inference_context.prefill_output_buffers) {
        LITERT_ASSIGN_OR_RETURN(
            auto dup,
            DuplicatePreferring(
                group.text_decoder_inference_context.prefill_input_buffers, k,
                v));
        mask_out.insert_or_assign(k, std::move(dup));
      }
      result = compiled_model_auxiliary.Run(
          group.prefill_signatures.mask,
          mask_inference_context.prefill_input_buffers, mask_out);
      RET_CHECK(result)
          << "Inference warmup run for mask signature (prefill) failed: "
          << result.Error().Message();
    }

    if (cache_update_method != KVCacheUpdateMethod::kWH &&
        compiled_model_auxiliary.FindSignature(
            group.prefill_signatures.cache_update)) {
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> cu_in;
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> cu_out;
      for (const auto& [k, v] :
           cache_update_inference_context.prefill_input_buffers) {
        LITERT_ASSIGN_OR_RETURN(
            auto dup, DuplicatePreferring(group.input_kv_cache_buffers, k, v));
        cu_in.insert_or_assign(k, std::move(dup));
      }
      for (const auto& [k, v] :
           cache_update_inference_context.prefill_output_buffers) {
        LITERT_ASSIGN_OR_RETURN(
            auto dup, DuplicatePreferring(group.input_kv_cache_buffers, k, v));
        cu_out.insert_or_assign(k, std::move(dup));
      }
      result = compiled_model_auxiliary.Run(
          group.prefill_signatures.cache_update, cu_in, cu_out);
      RET_CHECK(result)
          << "Inference warmup run for cache update signature (prefill) "
             "failed: "
          << result.Error().Message();
    }

    if (compiled_model_auxiliary.FindSignature(
            group.decode_aux_signatures.rope)) {
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> rope_out;
      for (const auto& [k, v] : rope_inference_context.decode_output_buffers) {
        LITERT_ASSIGN_OR_RETURN(
            auto dup,
            DuplicatePreferring(
                group.text_decoder_inference_context.decode_input_buffers, k,
                v));
        rope_out.insert_or_assign(k, std::move(dup));
      }
      result = compiled_model_auxiliary.Run(
          group.decode_aux_signatures.rope,
          rope_inference_context.decode_input_buffers, rope_out);
      RET_CHECK(result)
          << "Inference warmup run for RoPE signature (decode) failed: "
          << result.Error().Message();
    }

    if (mask_update_method != MaskUpdateMethod::kWH &&
        compiled_model_auxiliary.FindSignature(
            group.decode_aux_signatures.mask)) {
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> mask_out;
      for (const auto& [k, v] : mask_inference_context.decode_output_buffers) {
        LITERT_ASSIGN_OR_RETURN(
            auto dup,
            DuplicatePreferring(
                group.text_decoder_inference_context.decode_input_buffers, k,
                v));
        mask_out.insert_or_assign(k, std::move(dup));
      }
      result = compiled_model_auxiliary.Run(
          group.decode_aux_signatures.mask,
          mask_inference_context.decode_input_buffers, mask_out);
      RET_CHECK(result)
          << "Inference warmup run for mask signature (decode) failed: "
          << result.Error().Message();
    }

    if (cache_update_method != KVCacheUpdateMethod::kWH &&
        compiled_model_auxiliary.FindSignature(
            group.decode_aux_signatures.cache_update)) {
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> cu_in;
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> cu_out;
      for (const auto& [k, v] :
           cache_update_inference_context.decode_input_buffers) {
        LITERT_ASSIGN_OR_RETURN(
            auto dup, DuplicatePreferring(group.input_kv_cache_buffers, k, v));
        cu_in.insert_or_assign(k, std::move(dup));
      }
      for (const auto& [k, v] :
           cache_update_inference_context.decode_output_buffers) {
        LITERT_ASSIGN_OR_RETURN(
            auto dup, DuplicatePreferring(group.input_kv_cache_buffers, k, v));
        cu_out.insert_or_assign(k, std::move(dup));
      }
      result = compiled_model_auxiliary.Run(
          group.decode_aux_signatures.cache_update, cu_in, cu_out);
      RET_CHECK(result)
          << "Inference warmup run for cache update signature (decode) "
          << "failed: " << result.Error().Message();
    }

    // Warmup verify signatures for group if present.
    if (text_decoder_compiled_model.FindSignature(group.verify_signature)) {
      result = text_decoder_compiled_model.Run(
          group.verify_signature,
          group.text_decoder_inference_context.verify_input_buffers,
          group.text_decoder_inference_context.verify_output_buffers);
      RET_CHECK(result) << "Inference warmup run for MTP verify failed: "
                        << result.Error().Message();
    }
  }

  if (compiled_model_auxiliary.FindSignature(RopeSignatures::kVerifyRope)) {
    auto result = compiled_model_auxiliary.Run(
        RopeSignatures::kVerifyRope,
        rope_inference_context.verify_input_buffers,
        rope_inference_context.verify_output_buffers);
    RET_CHECK(result)
        << "Inference warmup run for RoPE signature (verify) failed."
        << result.Error().Message();
  }

  if (mask_update_method != MaskUpdateMethod::kWH &&
      compiled_model_auxiliary.FindSignature(MaskSignatures::kVerifyMask)) {
    auto result = compiled_model_auxiliary.Run(
        MaskSignatures::kVerifyMask,
        mask_inference_context.verify_input_buffers,
        mask_inference_context.verify_output_buffers);
    RET_CHECK(result)
        << "Inference warmup run for mask signature (verify) failed."
        << result.Error().Message();
  }

  if (cache_update_method != KVCacheUpdateMethod::kWH &&
      compiled_model_auxiliary.FindSignature(
          CacheUpdateSignatures::kVerifyCacheUpdate)) {
    auto result = compiled_model_auxiliary.Run(
        CacheUpdateSignatures::kVerifyCacheUpdate,
        cache_update_inference_context.verify_input_buffers,
        cache_update_inference_context.verify_output_buffers);
    RET_CHECK(result)
        << "Inference warmup run for cache update signature (verify) failed."
        << result.Error().Message();
  }

  // Clear the master KV cache buffers on the largest context group after
  // warmup. Because all smaller groups are aliased views sharing the same
  // physical memory, clearing the largest group initializes all physical
  // memory in a single pass.
  if (!context_groups.empty()) {
    LITERT_RETURN_IF_ERROR(ClearKVCacheBuffers(
        context_groups.back()
            .text_decoder_inference_context.decode_input_buffers));
    LITERT_RETURN_IF_ERROR(ClearKVCacheBuffers(
        context_groups.back()
            .text_decoder_inference_context.prefill_input_buffers));
  }
  return absl::OkStatus();
}

absl::StatusOr<DrafterAuxContext> DrafterAuxContext::Create(
    ::litert::Environment& env, const litert::Model& mtp_aux_model,
    const DrafterContext& drafter_context,
    absl::Span<const NpuContextGroup> context_groups,
    MaskUpdateMethod mtp_mask_update_method) {
  RET_CHECK(!context_groups.empty())
      << "At least one text decoder context group is required.";
  RET_CHECK_EQ(drafter_context.context_bindings.size(), context_groups.size())
      << "The drafter must be created with the same text decoder context "
         "groups.";
  const NpuGraphLayout* layout = &context_groups.front().layout;
  LITERT_ASSIGN_OR_RETURN(
      auto mtp_aux_compiled_model,
      CompiledModelWrapper::Create(env, mtp_aux_model.Get(),
                                   litert::HwAccelerators::kCpu));
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      rope_input_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      rope_output_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      mask_input_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      mask_output_buffers;

  // The RoPE embeddings and masks are written straight into the drafter's
  // input buffers.
  const auto& drafter_input_buffers = drafter_context.mtp_input_buffers;

  // Drafter aux rope signature.
  LITERT_ASSIGN_OR_RETURN(
      auto rope_pos_buf,
      mtp_aux_compiled_model.CreateInputBuffer(MtpSignatures::kMtpRope,
                                               MtpSignatures::kInputPos));
  rope_pos_buf.Clear();
  rope_input_buffers.insert_or_assign(MtpSignatures::kInputPos,
                                      std::move(rope_pos_buf));

  LITERT_ASSIGN_OR_RETURN(
      auto rope_output_names,
      mtp_aux_compiled_model.GetSignatureOutputNames(MtpSignatures::kMtpRope));
  for (const auto& name : rope_output_names) {
    auto drafter_input_it = drafter_input_buffers.find(name);
    if (drafter_input_it == drafter_input_buffers.end()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "MTP drafter signature \"", drafter_context.signature,
          "\" has no input \"", name,
          "\" for the output of drafter RoPE signature \"",
          MtpSignatures::kMtpRope, "\"."));
    }
    LITERT_ASSIGN_OR_RETURN(auto dup, drafter_input_it->second.Duplicate());
    rope_output_buffers.insert_or_assign(name, std::move(dup));
  }

  // Drafter aux mask signatures: one per text decoder context group. The mask
  // outputs must match the drafter inputs of the same context group, which is
  // where the mask of that group is written to.
  std::vector<std::string> mask_signatures;
  mask_signatures.reserve(context_groups.size());
  for (size_t i = 0; i < context_groups.size(); ++i) {
    std::string mask_signature =
        ResolveMtpMaskSignature(mtp_aux_model, context_groups[i].context_size);
    if (!mtp_aux_compiled_model.FindSignature(mask_signature)) {
      return MissingContextSignatureError(
          "MTP auxiliary model", MtpSignatures::kMtpMask, mask_signature,
          context_groups[i].context_size);
    }
    LITERT_ASSIGN_OR_RETURN(
        auto mask_output_names,
        mtp_aux_compiled_model.GetSignatureOutputNames(mask_signature));
    const auto& drafter_inputs =
        drafter_context.context_bindings[i].input_buffers;
    for (absl::string_view name : mask_output_names) {
      auto drafter_input_it = drafter_inputs.find(name);
      if (drafter_input_it == drafter_inputs.end()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "MTP drafter signature \"",
            drafter_context.context_bindings[i].signature, "\" has no input \"",
            name, "\" for the output of drafter mask signature \"",
            mask_signature, "\"."));
      }
      LITERT_ASSIGN_OR_RETURN(auto drafter_input_type,
                              drafter_input_it->second.TensorType());
      LITERT_ASSIGN_OR_RETURN(
          auto mask_output_type,
          mtp_aux_model.GetOutputTensorType(mask_signature, name));
      if (!IsCompatibleTensorType(mask_output_type, drafter_input_type)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Drafter mask signature \"", mask_signature, "\" produces \"", name,
            "\" with shape [",
            absl::StrJoin(mask_output_type.Layout().Dimensions(), ", "),
            "] but MTP drafter signature \"",
            drafter_context.context_bindings[i].signature, "\" expects shape [",
            absl::StrJoin(drafter_input_type.Layout().Dimensions(), ", "),
            "]. The MTP auxiliary model must provide a drafter mask signature "
            "per text decoder context size."));
      }
    }
    mask_signatures.push_back(std::move(mask_signature));
  }

  // The mask inputs do not depend on the context size; the outputs are bound
  // to the drafter inputs of the context group the drafter is bound to.
  const std::string& first_mask_signature = mask_signatures.front();
  LITERT_ASSIGN_OR_RETURN(
      auto time_step_buf,
      mtp_aux_compiled_model.CreateInputBuffer(first_mask_signature,
                                               MtpSignatures::kInputTimeStep));
  time_step_buf.Clear();
  mask_input_buffers.insert_or_assign(MtpSignatures::kInputTimeStep,
                                      std::move(time_step_buf));

  // The token ids are not consumed by every drafter mask builder; converters
  // that drop unused inputs leave them out of the signature.
  LITERT_ASSIGN_OR_RETURN(
      auto mask_input_names,
      mtp_aux_compiled_model.GetSignatureInputNames(first_mask_signature));
  if (absl::c_find(mask_input_names, MtpSignatures::kInputTokens) !=
      mask_input_names.end()) {
    LITERT_ASSIGN_OR_RETURN(
        auto tokens_buf,
        mtp_aux_compiled_model.CreateInputBuffer(first_mask_signature,
                                                 MtpSignatures::kInputTokens));
    mask_input_buffers.insert_or_assign(MtpSignatures::kInputTokens,
                                        std::move(tokens_buf));
  }

  LITERT_ASSIGN_OR_RETURN(
      auto mask_output_names,
      mtp_aux_compiled_model.GetSignatureOutputNames(first_mask_signature));
  for (const auto& name : mask_output_names) {
    LITERT_ASSIGN_OR_RETURN(auto dup,
                            drafter_input_buffers.at(name).Duplicate());
    mask_output_buffers.insert_or_assign(name, std::move(dup));
  }

  LITERT_ASSIGN_OR_RETURN(
      auto drafter_rope,
      NpuRope::CreateForDrafter(&mtp_aux_compiled_model,
                                std::move(rope_input_buffers),
                                std::move(rope_output_buffers)));

  LITERT_ASSIGN_OR_RETURN(
      auto drafter_mask,
      NpuMask::CreateForDrafter(mtp_mask_update_method, &mtp_aux_compiled_model,
                                std::move(mask_input_buffers),
                                std::move(mask_output_buffers), layout));

  DrafterAuxContext drafter_aux_context(
      std::move(mtp_aux_compiled_model), std::move(drafter_rope),
      std::move(drafter_mask), std::move(mask_signatures));

  // Two kinds of MTP drafter heads are supported:
  //
  // 1. Full-vocabulary head (the default): the drafter projects onto the whole
  //    vocabulary and outputs `logits`, one per possible next token.
  //    `RunDrafterLoop` takes the draft token by greedy sampling of `logits`.
  // 2. Centroid (masked-embedding) head: the drafter only outputs logits for
  //    clusters of tokens ("centroids"), plus its last hidden state. An extra
  //    signature of the MTP auxiliary model, `drafter_scan`, turns those
  //    outputs into the draft token id (`draft_token_id`) on the CPU. This
  //    keeps the large vocabulary projection off the NPU.
  //
  // A centroid head is detected by the presence of the `drafter_scan`
  // signature in the MTP auxiliary model. Its inputs are bound by name to the
  // drafter's output buffers of the same names, so the runtime does not need to
  // know their names; each binding is checked for a matching element type and
  // shape, and `draft_token_id` must be a single int32.
  ::litert::CompiledModel& aux_model =
      drafter_aux_context.mtp_aux_compiled_model;
  if (aux_model.FindSignature(MtpSignatures::kDrafterScan)) {
    LITERT_ASSIGN_OR_RETURN(
        std::vector<absl::string_view> scan_input_names,
        aux_model.GetSignatureInputNames(MtpSignatures::kDrafterScan));
    for (absl::string_view name : scan_input_names) {
      if (!drafter_context.mtp_output_buffers.contains(name)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "MTP drafter signature \"", drafter_context.signature,
            "\" has no output \"", name, "\" for the input of signature \"",
            MtpSignatures::kDrafterScan, "\" of the MTP auxiliary model."));
      }
      const ::litert::TensorBuffer& drafter_output_buffer =
          drafter_context.mtp_output_buffers.at(name);
      LITERT_ASSIGN_OR_RETURN(
          ::litert::RankedTensorType scan_input_type,
          aux_model.GetInputTensorType(MtpSignatures::kDrafterScan, name));
      LITERT_ASSIGN_OR_RETURN(::litert::RankedTensorType drafter_output_type,
                              drafter_output_buffer.TensorType());
      if (!IsCompatibleTensorType(scan_input_type, drafter_output_type)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Signature \"", MtpSignatures::kDrafterScan,
            "\" of the MTP auxiliary model expects \"", name, "\" with shape [",
            absl::StrJoin(scan_input_type.Layout().Dimensions(), ", "),
            "] but MTP drafter signature \"", drafter_context.signature,
            "\" outputs shape [",
            absl::StrJoin(drafter_output_type.Layout().Dimensions(), ", "),
            "] or a different element type."));
      }
      // The scan input aliases the drafter's output buffer.
      LITERT_ASSIGN_OR_RETURN(::litert::TensorBuffer scan_input_buffer,
                              drafter_output_buffer.Duplicate());
      drafter_aux_context.scan_input_buffers.insert_or_assign(
          name, std::move(scan_input_buffer));
    }
    LITERT_ASSIGN_OR_RETURN(
        ::litert::TensorBuffer draft_token_id_buffer,
        aux_model.CreateOutputBuffer(MtpSignatures::kDrafterScan,
                                     MtpSignatures::kOutputDraftTokenId));
    // `RunDrafterLoop` reads the draft token as a single int32.
    LITERT_ASSIGN_OR_RETURN(::litert::RankedTensorType draft_token_id_type,
                            draft_token_id_buffer.TensorType());
    LITERT_ASSIGN_OR_RETURN(size_t draft_token_id_num_elements,
                            draft_token_id_type.Layout().NumElements());
    if (draft_token_id_type.ElementType() != ::litert::ElementType::Int32 ||
        draft_token_id_num_elements != 1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Output \"", MtpSignatures::kOutputDraftTokenId, "\" of signature \"",
          MtpSignatures::kDrafterScan,
          "\" of the MTP auxiliary model must be a single int32, but has ",
          draft_token_id_num_elements, " elements of element type ",
          static_cast<int>(draft_token_id_type.ElementType()), "."));
    }
    drafter_aux_context.scan_output_buffers.insert_or_assign(
        MtpSignatures::kOutputDraftTokenId, std::move(draft_token_id_buffer));
    drafter_aux_context.has_drafter_scan = true;
  }

  LITERT_RETURN_IF_ERROR(drafter_aux_context.BindContextGroup(
      0, context_groups.front(), drafter_input_buffers));
  return drafter_aux_context;
}

absl::Status DrafterAuxContext::BindContextGroup(
    size_t index, const NpuContextGroup& context_group,
    const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        drafter_input_buffers) {
  RET_CHECK_LT(index, mask_signatures.size())
      << "Drafter context group index out of range.";
  mask_signature = mask_signatures[index];
  // The mask builder reads the cache lengths of the bound context group from
  // its layout (e.g. to build the mask on the CPU in kWH mode), so the
  // signature and the layout are always switched together.
  drafter_mask.SetLayout(&context_group.layout);
  LITERT_RETURN_IF_ERROR(drafter_rope.UpdateOutputBuffers(
      /*text_decoder_prefill_input_buffers=*/{}, drafter_input_buffers,
      /*text_decoder_verify_input_buffers=*/{}));
  LITERT_RETURN_IF_ERROR(drafter_mask.UpdateOutputBuffers(
      /*text_decoder_prefill_input_buffers=*/{}, drafter_input_buffers,
      /*text_decoder_verify_input_buffers=*/{}));
  return absl::OkStatus();
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::WarmupDrafterInference(
    DrafterContext& drafter_context, DrafterAuxContext& drafter_aux_context,
    absl::Span<const NpuContextGroup> context_groups) {
  RET_CHECK(!context_groups.empty()) << "No text decoder context groups.";
  // Like the text decoder, only the first context group (the one a session
  // starts in) is warmed up. This also leaves the drafter bound to it.
  LITERT_RETURN_IF_ERROR(
      drafter_context.BindContextGroup(0, context_groups.front()));
  LITERT_RETURN_IF_ERROR(drafter_aux_context.BindContextGroup(
      0, context_groups.front(), drafter_context.mtp_input_buffers));

  auto result = drafter_context.mtp_compiled_model.Run(
      drafter_context.signature, drafter_context.mtp_input_buffers,
      drafter_context.mtp_output_buffers);
  RET_CHECK(result) << "Inference warmup run for MTP failed."
                    << result.Error().Message();

  auto mask_result = drafter_aux_context.drafter_mask.RunDrafter(
      drafter_aux_context.mask_signature);
  RET_CHECK(mask_result.ok())
      << "Inference warmup run for MTP mask failed." << mask_result.message();

  auto rope_result = drafter_aux_context.drafter_rope.RunDrafter();
  RET_CHECK(rope_result.ok())
      << "Inference warmup run for MTP rope failed." << rope_result.message();
  return absl::OkStatus();
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::Prefill(
    const ExecutorInputs& inputs) {
  return Prefill(inputs, ExecutorPrefillParams());
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::Prefill(
    const ExecutorInputs& inputs, const ExecutorPrefillParams& params) {
  std::optional<absl::MutexLock> lock;
  if (IsNpuSyncWorkaroundEnabled()) {
    lock.emplace(&execution_mutex_);
  }
  ran_decode_ = false;
  ABSL_RETURN_IF_ERROR(CheckRingBufferRestored());
  // Roll back the processed tokens before the prefill work groups below read
  // the pending input token.
  ABSL_RETURN_IF_ERROR(
      RollBackProcessedTokens(/*need_pending_input_token=*/false));
  // The prefilled tokens follow the last returned token, so tokens an MTP cycle
  // accepted beyond it (e.g. after the end-of-turn token) are not part of the
  // sequence anymore, and the next MTP cycle has to start cold from the
  // prefill's output.
  DiscardSpeculativeState();
  auto start = absl::Now();
  LITERT_ASSIGN_OR_RETURN(const auto* text_token_ids,
                          inputs.GetTextTokenIdsPtr());
  LITERT_ASSIGN_OR_RETURN(auto tensor_type, text_token_ids->TensorType());
  // Only accept batch size 1 for now.
  RET_CHECK_EQ(tensor_type.Layout().Dimensions()[0], 1);
  RET_CHECK_GT(tensor_type.Layout().Dimensions()[1], 0)
      << "Prefill token ids must be non-empty.";
  LITERT_RETURN_IF_ERROR(main_embedder_.UpdateMultiModalEmbeddings(inputs));
  LITERT_ASSIGN_OR_RETURN(auto ids,
                          ReferTensorBufferAsSpan<int32_t>(*text_token_ids));

  // Prefill chunks are aligned to images for models with vision-bidirectional
  // attention masks (e.g. Gemma4 12B), see `GetNpuPrefillWorkGroups`.
  std::optional<int> pending_token_id;
  if (const auto next = processed_tokens_.GetNextUnprocessedToken();
      !next.token.empty()) {
    pending_token_id = next.token[0]->id();
  }
  LITERT_ASSIGN_OR_RETURN(auto work_groups,
                          GetNpuPrefillWorkGroups(prefill_signature_map_,
                                                  ActiveContextGroup().layout,
                                                  ids, pending_token_id));
  NPU_EXECUTOR_LOG(INFO) << "Prefill work group sizes: "
                         << absl::StrJoin(
                                work_groups, ", ",
                                [](std::string* out, const auto& work_group) {
                                  absl::StrAppend(out, work_group.second);
                                });

  if (is_dynamic_model_) {
    // Grow the KV cache once for the whole request rather than chunk by chunk
    // inside PrefillInternal. Padding of the last chunk up to its signature
    // size is still covered by the per-chunk capacity check in PrefillInternal.
    LITERT_RETURN_IF_ERROR(GrowDynamicKVCache(current_step_ + ids.size()));
  }

  for (const auto& [prefill_signature, prefill_length] : work_groups) {
    LITERT_RETURN_IF_ERROR(PrefillInternal(
        prefill_signature, ids.subspan(/*pos=*/0, prefill_length)));
    ids = ids.subspan(/*pos=*/prefill_length);
    latency_stats_.prefill_num_tokens += prefill_length;
    params.RecordProgress();
  }
  RET_CHECK_EQ(ids.size(), 0).SetCode(absl::StatusCode::kInternal)
      << "Work groups not covering the entire prefill input.";

  LITERT_RETURN_IF_ERROR(main_embedder_.CleanupMultiModalEmbeddings());
  latency_stats_.prefill_e2e_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start);
  return absl::OkStatus();
}

absl::StatusOr<::litert::TensorBuffer>
LlmLiteRtNpuCompiledModelExecutor::DecodeLogits(const ExecutorInputs& inputs) {
  return DecodeLogits(inputs, ExecutorDecodeParams());
}

absl::StatusOr<::litert::TensorBuffer>
LlmLiteRtNpuCompiledModelExecutor::DecodeLogits(
    const ExecutorInputs& inputs, const ExecutorDecodeParams& decode_params) {

  ABSL_RETURN_IF_ERROR(CheckRingBufferRestored());
  if (current_step_ >= executor_settings_.GetMaxNumTokens()) {
    return ContextLimitReachedError("Reached maximum number of tokens.");
  }

  std::optional<int> input_token_id;
  if (inputs.GetTextDataPtr().ok()) {
    auto token_ids_buffer = inputs.GetTextTokenIdsPtr();
    if (token_ids_buffer.ok()) {
      auto input_tensor_size = (*token_ids_buffer)->PackedSize();
      if (input_tensor_size && *input_tensor_size != 0) {
        RET_CHECK_EQ(*input_tensor_size, sizeof(int32_t));
        LITERT_ASSIGN_OR_RETURN(
            auto ids, ReferTensorBufferAsSpan<int32_t>(**token_ids_buffer));
        if (ids[0] >= 0) {
          input_token_id = ids[0];
        }
      }
    }
  }
  if (input_token_id.has_value() && ring_buffer_restored_step_.has_value()) {
    // The input token would replace the token before the step, which has to be
    // processed again after the ring buffers were restored.
    return absl::FailedPreconditionError(
        "DecodeLogits with an input token is not supported right after "
        "switching to a context handler with a ring buffer KV cache; prefill "
        "or decode without an input token first.");
  }
  ABSL_RETURN_IF_ERROR(RollBackProcessedTokens(
      /*need_pending_input_token=*/!input_token_id.has_value()));
  if (input_token_id.has_value()) {
    processed_tokens_.InvalidatePendingInputToken();
    std::shared_ptr<TokenData> token =
        std::make_shared<TokenData>(*input_token_id);
    LITERT_RETURN_IF_ERROR(processed_tokens_.AddPendingInputToken({token}));
  }

  auto [internal_start_step, pending_input_token] =
      processed_tokens_.GetNextUnprocessedToken();
  if (pending_input_token.empty()) {
    return absl::InvalidArgumentError("No id available to be decoded.");
  }

  bool last_run_is_decode = ran_decode_;

  std::shared_ptr<TokenData> token = pending_input_token[0];
  LITERT_RETURN_IF_ERROR(main_embedder_.LookupDecode(token.get()));

  LITERT_RETURN_IF_ERROR(DecodeInternal(internal_start_step, token));
  LITERT_RETURN_IF_ERROR(processed_tokens_.MarkPendingInputTokenAsProcessed());

  const auto& src_buffer =
      ActiveContextGroup()
          .text_decoder_inference_context
          .decode_output_buffers[TextDecoderSignatures::kDecodeLogitsOutput];

  LITERT_ASSIGN_OR_RETURN(auto vocab_size, GetVocabSize());
  // Pass env_ explicitly to avoid creating a default Environment.
  LITERT_ASSIGN_OR_RETURN(
      auto output_logits,
      CreateTensorBuffer<float>({1, 1, vocab_size},
                                ::litert::TensorBufferType::kHostMemory, env_));

  LITERT_RETURN_IF_ERROR(
      DequantizeLogits(src_buffer, output_logits, per_tensor_logits_scale_,
                       per_tensor_logits_zero_point_, false));

  if (ConstrainedDecoder* constrained_decoder =
          decode_params.GetConstrainedDecoder();
      constrained_decoder != nullptr) {
    std::vector<int> current_token_ids = {token->id()};
    if (last_run_is_decode) {
      LITERT_RETURN_IF_ERROR(
          constrained_decoder->UpdateState(absl::MakeSpan(current_token_ids)));
    }
    LITERT_RETURN_IF_ERROR(constrained_decoder->ProcessLogits(output_logits));
  }

  // `current_step_` counts the pending input token. The decoded token was
  // either that pending token or the input token that replaced it, so it was
  // already counted, unless there was no pending token before this call. No
  // new pending token is added here: the caller passes the next token in the
  // next call (or `DecodeNonSpeculative` adds the sampled one). The decode
  // positions match the CPU executor's; only GetCurrentStep differs, because
  // the CPU executor also counts the slot of the not yet sampled output token.
  // Note: the external-sampler path of `Tasks::Decode` assumes the CPU
  // executor's count; the NPU executor doesn't support external sampling (it
  // isn't registered with `use_external_sampler`).
  current_step_ = processed_tokens_.TokenCount();
  ran_decode_ = true;

  return output_logits;
}

bool LlmLiteRtNpuCompiledModelExecutor::UseNonGreedySampling() const {
  return npu_config_.enable_npu_non_greedy_sampling.value_or(false) &&
         !IsGreedySampler(sampler_params_);
}

absl::StatusOr<int> LlmLiteRtNpuCompiledModelExecutor::SampleFromFloatLogits(
    const ::litert::TensorBuffer& float_logits,
    RandomState* absl_nullable random_state) {
  const proto::SamplerParameters normalized =
      NormalizeSamplerParams(sampler_params_);
  if (sampler_ == nullptr ||
      !SamplerParamsEquivalent(active_sampler_params_, normalized,
                               /*ignore_seed=*/true)) {
    LITERT_ASSIGN_OR_RETURN(auto logits_type, float_logits.TensorType());
    const auto dims = logits_type.Layout().Dimensions();
    RET_CHECK(!dims.empty());
    const int vocab_size = dims.back();
    ABSL_ASSIGN_OR_RETURN(
        sampler_,
        CreateSampler(Backend::CPU, /*batch_size=*/1, normalized,
                      /*env=*/std::nullopt, /*sequence_size=*/1, vocab_size));
    active_sampler_params_ = normalized;
  }
  if (!sampled_ids_buffer_.has_value()) {
    LITERT_ASSIGN_OR_RETURN(
        sampled_ids_buffer_,
        CreateTensorBuffer<int>(
            {1, 1}, ::litert::TensorBufferType::kHostMemory, env_));
  }
  float uniform = 0.0f;
  ABSL_RETURN_IF_ERROR(DrawSamplingUniforms(
      normalized, random_state != nullptr ? &random_state->sampling : nullptr,
      absl::MakeSpan(&uniform, 1)));
  ABSL_RETURN_IF_ERROR(sampler_->SampleToIdAndScoreBuffer(
      float_logits, *sampled_ids_buffer_, /*scores_tensor=*/nullptr,
      absl::MakeConstSpan(&uniform, 1)));
  LITERT_ASSIGN_OR_RETURN(
      const absl::Span<int> sampled_ids,
      ReferTensorBufferAsSpan<int>(*sampled_ids_buffer_));
  return sampled_ids[0];
}

absl::StatusOr<std::vector<std::vector<int>>>
LlmLiteRtNpuCompiledModelExecutor::DecodeNonSpeculative(
    const ExecutorDecodeParams& decode_params, absl::Time start_time) {
  int max_index = kInvalidTokenId;
  const bool use_greedy = !UseNonGreedySampling();

  if (decode_params.GetConstrainedDecoder() != nullptr) {
    LITERT_ASSIGN_OR_RETURN(auto masked_logits,
                            DecodeLogits(ExecutorInputs(), decode_params));
    auto start_sample = absl::Now();
    if (use_greedy) {
      LITERT_ASSIGN_OR_RETURN(
          max_index,
          ApplyGreedySampling(
              masked_logits,
              npu_config_.enable_neon_for_npu_greedy_sampling.value_or(false)));
    } else {
      LITERT_ASSIGN_OR_RETURN(
          max_index,
          SampleFromFloatLogits(masked_logits, decode_params.GetRandomState()));
    }
    latency_stats_.decode_sampling_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start_sample);
  } else {
    auto start_get_token = absl::Now();
    auto [internal_start_step, pending_input_token] =
        processed_tokens_.GetNextUnprocessedToken();
    latency_stats_.decode_token_queue_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start_get_token);

    if (pending_input_token.empty()) {
      return absl::InvalidArgumentError("No id available to be decoded.");
    }

    NPU_EXECUTOR_LOG(INFO)
        << "Step " << internal_start_step
        << ": Running Main Decode Signature (Non-Speculative)";
    LITERT_RETURN_IF_ERROR(
        DecodeInternal(internal_start_step, pending_input_token[0]));

    auto start_mark = absl::Now();
    LITERT_RETURN_IF_ERROR(
        processed_tokens_.MarkPendingInputTokenAsProcessed());
    latency_stats_.decode_token_queue_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start_mark);

    // Sample the output of the main decode.
    auto start_sample = absl::Now();
    auto& decode_logits_buf =
        ActiveContextGroup()
            .text_decoder_inference_context.decode_output_buffers
                [TextDecoderSignatures::kDecodeLogitsOutput];
    if (use_greedy) {
      LITERT_ASSIGN_OR_RETURN(
          max_index,
          ApplyGreedySampling(
              decode_logits_buf,
              npu_config_.enable_neon_for_npu_greedy_sampling.value_or(false)));
    } else {
      if (!sampling_logits_buffer_.has_value()) {
        LITERT_ASSIGN_OR_RETURN(int vocab_size, GetVocabSize());
        LITERT_ASSIGN_OR_RETURN(
            sampling_logits_buffer_,
            CreateTensorBuffer<float>(
                {1, 1, vocab_size}, ::litert::TensorBufferType::kHostMemory,
                env_));
      }
      LITERT_RETURN_IF_ERROR(DequantizeLogits(
          decode_logits_buf, *sampling_logits_buffer_, per_tensor_logits_scale_,
          per_tensor_logits_zero_point_, false));
      LITERT_ASSIGN_OR_RETURN(
          max_index, SampleFromFloatLogits(*sampling_logits_buffer_,
                                           decode_params.GetRandomState()));
    }
    latency_stats_.decode_sampling_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start_sample);
    ran_decode_ = true;
  }

  std::shared_ptr<TokenData> last_output_token =
      std::make_shared<TokenData>(max_index);

  auto start_lookup = absl::Now();
  LITERT_RETURN_IF_ERROR(main_embedder_.LookupDecode(last_output_token.get()));
  latency_stats_.decode_embedder_inference_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_lookup);

  auto start_add = absl::Now();
  LITERT_RETURN_IF_ERROR(
      processed_tokens_.AddPendingInputToken({std::move(last_output_token)}));
  latency_stats_.decode_token_queue_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_add);
  ++current_step_;

  latency_stats_.decode_e2e_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_time);
  latency_stats_.decode_num_tokens++;
  return std::vector<std::vector<int>>{{max_index}};
}

absl::StatusOr<std::vector<std::vector<int>>>
LlmLiteRtNpuCompiledModelExecutor::PopPendingAcceptedToken(
    absl::Time start_time) {
  auto start_queue = absl::Now();
  int next_token_id = pending_accepted_tokens_.front();
  pending_accepted_tokens_.erase(pending_accepted_tokens_.begin());

  NPU_EXECUTOR_LOG(INFO) << "Decode returning token from queue: "
                         << next_token_id << " (Remaining in queue: "
                         << pending_accepted_tokens_.size() << ")";

  std::shared_ptr<TokenData> next_token =
      std::make_shared<TokenData>(next_token_id);
  auto start_lookup = absl::Now();
  LITERT_RETURN_IF_ERROR(main_embedder_.LookupDecode(next_token.get()));
  latency_stats_.decode_embedder_inference_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_lookup);
  // We must add it as a pending input token so that the NEXT Decode call
  // can find it via GetNextUnprocessedToken if the queue is empty.
  auto mark_status = processed_tokens_.MarkPendingInputTokenAsProcessed();
  if (!mark_status.ok() && !absl::IsNotFound(mark_status)) {
    return mark_status;
  }
  LITERT_RETURN_IF_ERROR(
      processed_tokens_.AddPendingInputToken({std::move(next_token)}));
  current_step_++;
  latency_stats_.decode_token_queue_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_queue);

  latency_stats_.decode_e2e_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_time);
  latency_stats_.decode_num_tokens++;
  return std::vector<std::vector<int>>{{next_token_id}};
}

void LlmLiteRtNpuCompiledModelExecutor::DiscardSpeculativeState() {
  if (!pending_accepted_tokens_.empty()) {
    NPU_EXECUTOR_LOG(INFO) << "Discarding " << pending_accepted_tokens_.size()
                           << " accepted but not returned MTP tokens.";
  }
  pending_accepted_tokens_.clear();
  last_verify_activations_.clear();
  has_valid_verify_activations_ = false;
}

absl::StatusOr<std::vector<std::vector<int>>>
LlmLiteRtNpuCompiledModelExecutor::Decode() {
  return Decode(ExecutorDecodeParams());
}

absl::StatusOr<std::vector<std::vector<int>>>
LlmLiteRtNpuCompiledModelExecutor::Decode(
    const ExecutorDecodeParams& decode_params) {
  auto start = absl::Now();
  ABSL_RETURN_IF_ERROR(CheckRingBufferRestored());

  if (current_step_ >= executor_settings_.GetMaxNumTokens()) {
    return ContextLimitReachedError("Reached maximum number of tokens.");
  }

  {
    auto start_queue = absl::Now();
    ABSL_RETURN_IF_ERROR(
        RollBackProcessedTokens(/*need_pending_input_token=*/true));
    latency_stats_.decode_token_queue_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start_queue);
  }

  if (!pending_accepted_tokens_.empty()) {
    return PopPendingAcceptedToken(start);
  }

  // Early return for non-speculative decode if MTP is not enabled, explicitly
  // disabled in decode params, constrained decoding is requested, or non-greedy
  // sampling is active (MTP verification is greedy-only).
  const std::optional<SpeculativeDecodingMode>& speculative_decoding_mode =
      decode_params.GetSpeculativeDecodingConfig().mode;
  if (speculative_decoding_type_ != SpeculativeDecodingType::kMTP &&
      speculative_decoding_mode.has_value() &&
      *speculative_decoding_mode != SpeculativeDecodingMode::kOff) {
    ABSL_LOG_FIRST_N(WARNING, 1)
        << "Speculative decoding was requested, but no MTP drafter was loaded "
           "when the engine was created (the engine's speculative decoding "
           "mode was off, or the model has no MTP drafter), and the NPU "
           "executor cannot load it lazily; decoding without speculation.";
  }
  if (speculative_decoding_type_ != SpeculativeDecodingType::kMTP ||
      speculative_decoding_mode == SpeculativeDecodingMode::kOff ||
      decode_params.GetConstrainedDecoder() != nullptr ||
      UseNonGreedySampling()) {
    return DecodeNonSpeculative(decode_params, start);
  }
  if (speculative_decoding_mode == SpeculativeDecodingMode::kAdaptive) {
    ABSL_LOG_FIRST_N(WARNING, 1)
        << "Adaptive speculative decoding is not supported by the NPU "
           "executor; speculative decoding is always on.";
  }
  if (decode_params.GetSpeculativeDecodingConfig().lenience.value_or(0.0f) >
      0.0f) {
    ABSL_LOG_FIRST_N(WARNING, 1)
        << "Speculative lenience is not supported by the NPU executor; "
           "speculative decoding is exact.";
  }

  // Speculative MTP cycle.
  auto start_get_token = absl::Now();
  auto [internal_start_step, pending_input_token] =
      processed_tokens_.GetNextUnprocessedToken();
  latency_stats_.decode_token_queue_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_get_token);

  if (pending_input_token.empty()) {
    return absl::InvalidArgumentError("No id available to be decoded.");
  }

  int mtp_start_token_id = pending_input_token[0]->id();

  auto start_mark = absl::Now();
  LITERT_RETURN_IF_ERROR(processed_tokens_.MarkPendingInputTokenAsProcessed());
  latency_stats_.decode_token_queue_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_mark);

  // On a cold start the main decode below produces the anchor token at
  // `internal_start_step`, and the MTP drafter starts from the position after
  // it. On a warm cycle the drafter starts from `internal_start_step` itself.
  const int mtp_start_step =
      has_valid_verify_activations_ ? internal_start_step
                                    : internal_start_step + 1;

  // Ensure the active context group can accommodate the entire MTP cycle
  // before any of its KV cache positions is written: the anchor token at
  // `mtp_start_step` followed by N draft tokens occupy N + 1 positions, so
  // N + 1 more positions must fit (the same convention as `step + 1` for a
  // single decode token). This must happen before the cold start decode:
  // that decode writes the anchor's K/V at `internal_start_step` while
  // `current_step_` is only advanced at the end of the cycle, so a context
  // switch after it would migrate one position too few and the drafter would
  // read the new group's never-written decode outputs.
  LITERT_ASSIGN_OR_RETURN(
      RankedTensorType verify_output_tensor_type,
      ActiveContextGroup()
          .text_decoder_inference_context
          .verify_output_buffers[MtpSignatures::kInputActivations]
          .TensorType());
  const int drafter_sequence_length =
      verify_output_tensor_type.Layout().Dimensions()[1] - 1;
  LITERT_RETURN_IF_ERROR(SwitchContextSizeIfRequired(
      mtp_start_step + drafter_sequence_length + 1));

  if (!has_valid_verify_activations_) {
    // Cold start (e.g. right after prefill): we run the main model decode once
    // to produce the initial anchor token and seed activations.
    NPU_EXECUTOR_LOG(INFO) << "Step " << internal_start_step
                           << ": Cold start - Running Main Decode";
    LITERT_RETURN_IF_ERROR(
        DecodeInternal(internal_start_step, pending_input_token[0]));

    // Sample the output of the main decode to get the 'good' token for MTP.
    auto start_sample = absl::Now();
    LITERT_ASSIGN_OR_RETURN(
        mtp_start_token_id,
        ApplyGreedySampling(
            ActiveContextGroup()
                .text_decoder_inference_context.decode_output_buffers
                    [TextDecoderSignatures::kDecodeLogitsOutput],
            npu_config_.enable_neon_for_npu_greedy_sampling.value_or(false)));
    latency_stats_.decode_sampling_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start_sample);
  } else {
    // Warm cycle: Skip main decode entirely. RunDrafterLoop directly consumes
    // the cached last_verify_activations_ and writes them to the drafter input
    // buffer.
    NPU_EXECUTOR_LOG(INFO)
        << "Step " << internal_start_step
        << ": Skipping Main Decode (Using verify activations)";
  }

  NPU_EXECUTOR_LOG(INFO) << "Step " << mtp_start_step
                         << ": Starting MTP Speculative Cycle";
  NPU_EXECUTOR_LOG(INFO) << "    [Verify] Step -1 at pos " << mtp_start_step - 1
                         << ": Good token ID " << mtp_start_token_id;

  LITERT_ASSIGN_OR_RETURN(std::vector<int> draft_tokens,
                          RunDrafterLoop(mtp_start_step, mtp_start_token_id));
  auto start_verify = absl::Now();
  LITERT_RETURN_IF_ERROR(
      RunVerifierBatch(mtp_start_step, mtp_start_token_id, draft_tokens));
  latency_stats_.decode_llm_inference_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_verify);

  auto start_rs = absl::Now();
  LITERT_ASSIGN_OR_RETURN(
      auto rs_result,
      PerformRejectionSampling(
          draft_tokens,
          ActiveContextGroup()
              .text_decoder_inference_context.verify_output_buffers
                  [TextDecoderSignatures::kVerifyLogitsOutput]));
  latency_stats_.decode_mtp_rejection_sampling_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_rs);

  NPU_EXECUTOR_LOG(INFO) << "  MTP Accepted " << rs_result.num_accepted
                         << " draft tokens. Bonus: "
                         << rs_result.bonus_token_id;

  auto start_commit = absl::Now();
  // Commit only the input token and the accepted drafts: with a ring buffer, a
  // rejected draft would overwrite a slot that is still in the window.
  LITERT_RETURN_IF_ERROR(
      CommitVerifiedKVCache(mtp_start_step, rs_result.num_accepted + 1));
  latency_stats_.decode_cache_update_inference_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_commit);

  // Prepare tokens to be returned.
  std::vector<int> all_accepted;
  if (!has_valid_verify_activations_) {
    all_accepted.push_back(mtp_start_token_id);
  }

  for (int i = 0; i < rs_result.num_accepted; ++i) {
    all_accepted.push_back(draft_tokens[i]);
  }
  all_accepted.push_back(rs_result.bonus_token_id);

  // Prepare next activation slice.
  {
    auto start_act_copy = absl::Now();
    const auto& verify_activations_buffer =
        ActiveContextGroup()
            .text_decoder_inference_context.verify_output_buffers
                [TextDecoderSignatures::kLastLayerActivationsOutput];
    LITERT_ASSIGN_OR_RETURN(
        auto full_activations,
        CopyRawBytesFromTensorBuffer(verify_activations_buffer));
    // Divide total bytes by the sequence length (1 current token + N draft
    // tokens) to get the number of bytes per token activation.
    size_t dratfer_seq_len = draft_tokens.size() + 1;
    size_t hidden_size_in_bytes = full_activations.size() / dratfer_seq_len;
    last_verify_activations_.resize(hidden_size_in_bytes);
    memcpy(
        last_verify_activations_.data(),
        full_activations.data() + rs_result.num_accepted * hidden_size_in_bytes,
        hidden_size_in_bytes);
    has_valid_verify_activations_ = true;
    latency_stats_.decode_mtp_activation_copy_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start_act_copy);
  }

  // Return the first token now, queue the rest for future Decode() calls.
  int first_token_id = all_accepted[0];
  for (size_t i = 1; i < all_accepted.size(); ++i) {
    pending_accepted_tokens_.push_back(all_accepted[i]);
  }

  NPU_EXECUTOR_LOG(INFO) << "MTP cycle returning first token: "
                         << first_token_id
                         << " (Queued: " << pending_accepted_tokens_.size()
                         << ")";

  std::shared_ptr<TokenData> first_token =
      std::make_shared<TokenData>(first_token_id);
  auto start_lookup = absl::Now();
  LITERT_RETURN_IF_ERROR(main_embedder_.LookupDecode(first_token.get()));
  latency_stats_.decode_embedder_inference_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_lookup);
  // For MTP, we need to mark them as processed so the next step's
  // GetNextUnprocessedToken works correctly.
  LITERT_RETURN_IF_ERROR(
      processed_tokens_.AddPendingInputToken({std::move(first_token)}));
  current_step_++;

  latency_stats_.decode_num_tokens++;
  latency_stats_.decode_e2e_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start);
  return std::vector<std::vector<int>>{{first_token_id}};
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::SwitchContextSizeIfRequired(
    int required_tokens) {
  if (is_dynamic_model_) {
    return GrowDynamicKVCache(required_tokens);
  }
  if (sorted_supported_context_sizes_.empty() || context_groups_.size() <= 1) {
    return absl::OkStatus();
  }
  int current_context_size = ActiveContextGroup().context_size;
  int target_capacity = required_tokens;
  if (target_capacity <= current_context_size) {
    return absl::OkStatus();
  }

  int new_index = -1;
  for (size_t i = 0; i < sorted_supported_context_sizes_.size(); ++i) {
    if (sorted_supported_context_sizes_[i] >= target_capacity) {
      new_index = i;
      break;
    }
  }

  if (new_index == -1) {
    return ContextLimitReachedError(
        absl::StrCat("Required tokens (", required_tokens,
                     ") exceeds maximum supported NPU context size (",
                     sorted_supported_context_sizes_.back(), ")."));
  }

  int old_index = active_context_group_index_;
  int old_size = current_context_size;
  int new_size = sorted_supported_context_sizes_[new_index];

  if (current_step_ > 0 && new_size > old_size) {
    auto start = absl::Now();
    LITERT_RETURN_IF_ERROR(main_cache_.CopyKVCache(
        context_groups_[old_index].input_kv_cache_buffers,
        context_groups_[new_index].input_kv_cache_buffers, current_step_));
    auto end = absl::Now();
    ABSL_LOG(INFO) << "CopyKVCache took "
                   << absl::ToDoubleMilliseconds(end - start) << " ms for "
                   << current_step_ << " elements.";
  }

  active_context_group_index_ = new_index;
  LITERT_RETURN_IF_ERROR(RebindActiveContextGroup());

  ABSL_LOG(INFO) << "Switched context size from " << old_size << " to "
                 << new_size << ". Selected prefill signature: \""
                 << ActiveContextGroup().prefill_signatures.prefill
                 << "\", decode signature: \""
                 << ActiveContextGroup().decode_signature << "\".";
  return absl::OkStatus();
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::GrowDynamicKVCache(
    int required_tokens) {
  RET_CHECK(is_dynamic_model_)
      << "GrowDynamicKVCache must only be called for dynamic models.";
  if (required_tokens <= dynamic_kv_cache_capacity_) {
    return absl::OkStatus();
  }
  const int max_num_tokens = executor_settings_.GetMaxNumTokens();
  if (required_tokens > max_num_tokens) {
    return ContextLimitReachedError(
        absl::StrCat("Required tokens (", required_tokens,
                     ") exceeds max_num_tokens (", max_num_tokens, ")."));
  }
  RET_CHECK(text_decoder_model_ != nullptr);
  RET_CHECK_EQ(context_groups_.size(), 1)
      << "Dynamic models are expected to have exactly one context group.";
  // Grow by at least the configured step to amortize re-allocations, but never
  // beyond the logical limit.
  const int growth_step = std::max(GetDynamicKvCacheGrowthStep(), 1);
  const int target_context_size = std::min(
      std::max(required_tokens, dynamic_kv_cache_capacity_ + growth_step),
      max_num_tokens);
  const auto start = absl::Now();
  const int old_capacity = dynamic_kv_cache_capacity_;
  NpuContextGroup& old_group = context_groups_[0];

  // 1. Resize the text decoder signatures and allocate a fresh context group.
  // The KV quantization parameters do not change with the context size, so the
  // ones collected here are discarded. `BuildContextGroup` also re-resolves the
  // group's layout against the newly allocated buffers, so the cache length
  // and per-buffer info the mask and KV cache components read stay in sync with
  // the hardware allocation.
  absl::flat_hash_map<absl::string_view, HWQuantParams> unused_kv_quant_params;
  BuiltContextGroup built;
  {
    LITERT_ASSIGN_OR_RETURN(
        built,
        CreateDynamicContextGroup(
            env_, text_decoder_model_, text_decoder_compiled_model_,
            prefill_signatures_.size, unused_kv_quant_params,
            kv_cache_init_value_, target_context_size, executor_metadata_));
  }
  built.group.decode_aux_signatures = old_group.decode_aux_signatures;
  built.group.verify_aux_signatures = old_group.verify_aux_signatures;

  // 2. Resize the auxiliary mask signatures to the new context size when the
  // compiled auxiliary mask subgraphs are active.
  if (main_mask_.GetMethod() != MaskUpdateMethod::kWH) {
    LITERT_RETURN_IF_ERROR(ResizeAuxiliaryMaskInputs(
        npu_auxiliary_context_.npu_auxiliary_compiled_model, built.group,
        built.resolved_context_size));
    // Dynamic mask signatures take extra `local_context_length` /
    // `global_context_length` inputs whose values are never read: they only
    // carry the context size through their shape so that the mask outputs can
    // be resized. After resizing the signatures above, the existing buffers no
    // longer match the signature's expected shape, and the compiled model
    // rejects them on Run(). Re-create only the ones whose shape changed.
    LITERT_RETURN_IF_ERROR(main_mask_.RecreateContextLengthInputBuffers(
        built.group.prefill_signatures.mask,
        built.group.decode_aux_signatures.mask,
        built.group.verify_aux_signatures.mask));
  }

  // 3. Migrate the processed tokens into the new KV cache. The destination
  // buffers are fresh allocations rather than aliases, so every KV cache buffer
  // is migrated, including any whose shape did not change.
  if (current_step_ > 0) {
    LITERT_RETURN_IF_ERROR(main_cache_.CopyKVCache(
        old_group.input_kv_cache_buffers, built.group.input_kv_cache_buffers,
        current_step_));
  }

  // 4. Swap in the new group and re-bind all sub-components. The old group is
  // kept alive until re-binding is complete.
  NpuContextGroup retired_group = std::move(old_group);
  context_groups_[0] = std::move(built.group);
  active_context_group_index_ = 0;
  LITERT_RETURN_IF_ERROR(RebindActiveContextGroup());
  dynamic_kv_cache_capacity_ = built.resolved_context_size;

  ABSL_LOG(INFO) << "Dynamic KV cache grown from " << old_capacity << " to "
                 << dynamic_kv_cache_capacity_
                 << " tokens (requested: " << target_context_size
                 << ", migrated " << current_step_ << " tokens) in "
                 << absl::ToDoubleMilliseconds(absl::Now() - start) << " ms.";
  return absl::OkStatus();
}

// Prefill internal implementation, for one prefill call to the compiled model
// with a certain length.
absl::Status LlmLiteRtNpuCompiledModelExecutor::PrefillInternal(
    absl::string_view prefill_signature, absl::Span<const int> ids) {
  // 1. Validate actual token count against user-configured maximum tokens.
  if (current_step_ + ids.size() > executor_settings_.GetMaxNumTokens()) {
    return ContextLimitReachedError(
        absl::StrCat("Prefill length (", ids.size(), ") plus current step (",
                     current_step_, ") exceeds max sequence length (",
                     executor_settings_.GetMaxNumTokens(), ")."));
  }

  // `processed_tokens_` is rolled back lazily: see `RollBackProcessedTokens`.
  // This has to happen before reading the pending input token and its step:
  // rolling back drops the pending input token (it belongs to a rolled back
  // step), and moves the step of the next unprocessed token back to
  // `current_step_`. Applying it before the padded context-window checks also
  // allows holding back a single token when no pending token exists without
  // running an empty padded prefill.
  ABSL_RETURN_IF_ERROR(
      RollBackProcessedTokens(/*need_pending_input_token=*/false));
  auto [internal_start_step, pending_input_token] =
      processed_tokens_.GetNextUnprocessedToken();
  if (pending_input_token.empty() && ids.size() == 1) {
    auto last_input_token = std::make_shared<TokenData>(ids.back());
    LITERT_RETURN_IF_ERROR(
        main_embedder_.LookupPrefill(last_input_token.get()));
    LITERT_RETURN_IF_ERROR(
        processed_tokens_.AddPendingInputToken({std::move(last_input_token)}));
    ++current_step_;
    return absl::OkStatus();
  }

  // 2. Extract runner size from signature (or fallback to ids.size()).
  int runner_size = ids.size();
  if (absl::StartsWith(prefill_signature, "prefill_")) {
    absl::string_view rest = prefill_signature.substr(8);
    size_t under = rest.find('_');
    absl::string_view num_str =
        (under != absl::string_view::npos) ? rest.substr(0, under) : rest;
    int parsed = 0;
    if (absl::SimpleAtoi(num_str, &parsed) && parsed > 0) {
      runner_size = parsed;
    }
  }

  // 3. Switch context size based on total required physical tokens (including
  // chunk padding).
  LITERT_RETURN_IF_ERROR(
      SwitchContextSizeIfRequired(current_step_ + runner_size));

  // 4. Verify that the padded chunk fits in the active hardware context size.
  if (ActiveContextGroup().context_size > 0 &&
      current_step_ + runner_size > ActiveContextGroup().context_size) {
    return ContextLimitReachedError(absl::StrCat(
        "Padded prefill length (", runner_size, ") plus current step (",
        current_step_, ") exceeds NPU context size (",
        ActiveContextGroup().context_size, ")."));
  }

  const ResolvedPrefillSignatures active_sigs = BuildResolvedPrefillSignatures(
      runner_size, ActiveContextGroup().context_size);

  auto start_prepare_inputs = absl::Now();
  std::vector<int> tokens_to_embed;
  tokens_to_embed.reserve(ids.size());

  // Check if we have a pending input token, e.g. because we are running a
  // multi-turn conversation or a multi-chunk prefill.
  std::vector<int32_t> prefill_positions;
  prefill_positions.reserve(ids.size());
  if (!pending_input_token.empty()) {
    tokens_to_embed.push_back(pending_input_token[0]->id());
    prefill_positions.push_back(internal_start_step);
    LITERT_RETURN_IF_ERROR(
        processed_tokens_.MarkPendingInputTokenAsProcessed());
  }

  std::vector<int> processed_input_tokens;
  // We will not fill the last token of the current input into the compiled
  // model input buffers just yet. It will be stored in the
  // 'processed_tokens_' and used in the next prefill or decode.
  processed_input_tokens.reserve(ids.size() - 1);
  for (int i = 0; i < ids.size() - 1; ++i, ++current_step_) {
    tokens_to_embed.push_back(ids[i]);
    prefill_positions.push_back(current_step_);
    processed_input_tokens.push_back(ids[i]);
  }
  processed_tokens_.AddProcessedTokens(processed_input_tokens);
  if (!processed_input_tokens.empty()) {
    NPU_EXECUTOR_LOG(INFO) << "Prefill tokens: "
                           << FormatFirstN<int>(processed_input_tokens);
  }

  // Set prefill RoPE positions.
  LITERT_RETURN_IF_ERROR(main_rope_.SetPrefillPositions(prefill_positions));
  // Set prefill mask inputs (timestep, tokens, valid mask).
  LITERT_RETURN_IF_ERROR(
      main_mask_.SetPrefillInput(internal_start_step, tokens_to_embed));
  // Set prefill cache inputs (positions, valid mask).
  LITERT_RETURN_IF_ERROR(main_cache_.SetPrefillPositions(prefill_positions));

  latency_stats_.prefill_prepare_input_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_prepare_inputs);

  // Add the last token of the current input as a pending input token, to be
  // used in the next prefill or decode.
  auto last_input_token = std::make_shared<TokenData>(ids.back());

  auto start_embedder = absl::Now();
  LITERT_RETURN_IF_ERROR(main_embedder_.RunPrefill(
      active_sigs.embedder,
      pending_input_token.empty() ? nullptr : pending_input_token[0].get(),
      processed_input_tokens, last_input_token.get()));
  latency_stats_.prefill_embedder_inference_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_embedder);

  // Add the last input token to the pending input token list.
  LITERT_RETURN_IF_ERROR(
      processed_tokens_.AddPendingInputToken({std::move(last_input_token)}));
  ++current_step_;

  // Invoke embedder per layer signature if it exists.
  if (main_embedder_.HasPerLayerEmbeddings()) {
    auto start = absl::Now();
    LITERT_RETURN_IF_ERROR(main_embedder_.RunPrefillPerLayer(
        active_sigs.embedder_per_layer, tokens_to_embed));
    latency_stats_.prefill_embedder_per_layer_inference_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start);
  }

  return PrefillCommonPipeline(active_sigs);
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::PrefillInternalFromEmbeddings(
    absl::string_view prefill_signature,
    absl::Span<const int32_t> sliced_tokens, absl::Span<const float> embeddings,
    absl::Span<const float> ple_embeddings,
    absl::Span<const int32_t> seq_positions) {
  // 1. Validate actual token count against user-configured maximum tokens.
  if (current_step_ + seq_positions.size() >
      executor_settings_.GetMaxNumTokens()) {
    return ContextLimitReachedError(absl::StrCat(
        "Prefill length (", seq_positions.size(), ") plus current step (",
        current_step_, ") exceeds max sequence length (",
        executor_settings_.GetMaxNumTokens(), ")."));
  }

  // 2. Extract runner size from signature (or fallback to
  // seq_positions.size()).
  int runner_size = seq_positions.size();
  if (absl::StartsWith(prefill_signature, "prefill_")) {
    absl::string_view rest = prefill_signature.substr(8);
    size_t under = rest.find('_');
    absl::string_view num_str =
        (under != absl::string_view::npos) ? rest.substr(0, under) : rest;
    int parsed = 0;
    if (absl::SimpleAtoi(num_str, &parsed) && parsed > 0) {
      runner_size = parsed;
    }
  }

  // 3. Switch context size based on total required physical tokens (including
  // chunk padding).
  LITERT_RETURN_IF_ERROR(
      SwitchContextSizeIfRequired(current_step_ + runner_size));

  // 4. Verify that the padded chunk fits in the active hardware context size.
  if (ActiveContextGroup().context_size > 0 &&
      current_step_ + runner_size > ActiveContextGroup().context_size) {
    return ContextLimitReachedError(absl::StrCat(
        "Padded prefill length (", runner_size, ") plus current step (",
        current_step_, ") exceeds NPU context size (",
        ActiveContextGroup().context_size, ")."));
  }

  const ResolvedPrefillSignatures active_sigs = BuildResolvedPrefillSignatures(
      runner_size, ActiveContextGroup().context_size);

  NPU_EXECUTOR_LOG(INFO)
      << "PrefillInternalFromEmbeddings called: PLE config: type="
      << static_cast<int>(main_embedder_.PleParams().output_type)
      << ", mul_scale=" << main_embedder_.PleParams().mul_scale
      << ", output_scale=" << main_embedder_.PleParams().output_scale
      << ", zero_point=" << main_embedder_.PleParams().final_zero_point;
  if (!sliced_tokens.empty()) {
    NPU_EXECUTOR_LOG(INFO) << "Prefill tokens: " << FormatFirstN(sliced_tokens);
  }
  if (!embeddings.empty()) {
    NPU_EXECUTOR_LOG(INFO) << "Prefill embeddings: "
                           << FormatFirstN(embeddings);
  }
  if (!ple_embeddings.empty()) {
    NPU_EXECUTOR_LOG(INFO) << "Prefill PLE embeddings: "
                           << FormatFirstN(ple_embeddings);
  }
  // Set prefill input embeddings.
  {
    auto& buffer =
        ActiveContextGroup()
            .text_decoder_inference_context
            .prefill_input_buffers[TextDecoderSignatures::kInputEmbeddings];
    LITERT_ASSIGN_OR_RETURN(auto tensor_type, buffer.TensorType());
    NPU_EXECUTOR_LOG(INFO) << "Embeddings buffer element type: "
                           << static_cast<int>(tensor_type.ElementType());
    const auto elem_type = tensor_type.ElementType();
    const size_t elem_size = elem_type == litert::ElementType::Float16
                                 ? sizeof(tflite::half)
                                 : sizeof(float);

    LITERT_ASSIGN_OR_RETURN(size_t buffer_size, buffer.PackedSize());
    RET_CHECK_GE(buffer_size, embeddings.size() * elem_size);

    LITERT_ASSIGN_OR_RETURN(
        auto lock_and_addr,
        ::litert::TensorBufferScopedLock::Create(
            buffer, ::litert::TensorBuffer::LockMode::kWrite));

    const std::vector<float> default_emb =
        main_embedder_.GetDefaultEmbeddingVector();

    const auto& dims = tensor_type.Layout().Dimensions();
    if (dims.size() < 3) {
      return absl::InternalError(
          "Prefill input embeddings tensor has unexpected shape.");
    }
    const size_t embedding_dim =
        default_emb.empty() ? dims[2] : default_emb.size();
    size_t starting_token = embeddings.size() / embedding_dim;
    size_t num_tokens_to_fill = buffer_size / (embedding_dim * elem_size);

    if (elem_type == litert::ElementType::Float16) {
      tflite::half* buffer_ptr =
          static_cast<tflite::half*>(lock_and_addr.second);
      for (size_t i = 0; i < embeddings.size(); ++i) {
        buffer_ptr[i] = tflite::half(embeddings[i]);
      }
      tflite::half* padding_ptr = buffer_ptr + starting_token * embedding_dim;
      std::vector<tflite::half> fp16_default_emb(embedding_dim,
                                                 tflite::half(0.0f));
      if (default_emb.size() == embedding_dim) {
        for (size_t i = 0; i < embedding_dim; ++i) {
          fp16_default_emb[i] = tflite::half(default_emb[i]);
        }
      }
      for (size_t i = starting_token; i < num_tokens_to_fill; ++i) {
        std::memcpy(padding_ptr, fp16_default_emb.data(),
                    embedding_dim * sizeof(tflite::half));
        padding_ptr += embedding_dim;
      }
    } else {
      float* buffer_ptr = static_cast<float*>(lock_and_addr.second);
      std::memcpy(buffer_ptr, embeddings.data(),
                  embeddings.size() * sizeof(float));
      float* padding_ptr = buffer_ptr + starting_token * embedding_dim;
      if (default_emb.size() == embedding_dim) {
        for (size_t i = starting_token; i < num_tokens_to_fill; ++i) {
          std::memcpy(padding_ptr, default_emb.data(),
                      embedding_dim * sizeof(float));
          padding_ptr += embedding_dim;
        }
      } else {
        std::memset(padding_ptr, 0,
                    (num_tokens_to_fill - starting_token) * embedding_dim *
                        sizeof(float));
      }
    }
  }

  // Set prefill positions.
  LITERT_RETURN_IF_ERROR(main_rope_.SetPrefillPositions(seq_positions));

  // Set prefill per-layer embeddings if provided.
  if (!ple_embeddings.empty()) {
    LITERT_RETURN_IF_ERROR(
        main_embedder_.WriteAndPadPleEmbeddings(env_, ple_embeddings));
  }

  // Set prefill mask input (timestep, tokens, valid mask).
  LITERT_RETURN_IF_ERROR(
      main_mask_.SetPrefillInput(seq_positions[0], sliced_tokens));

  // Set prefill cache inputs (positions, valid mask).
  LITERT_RETURN_IF_ERROR(main_cache_.SetPrefillPositions(seq_positions));

  return PrefillCommonPipeline(active_sigs);
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::PrefillCommonPipeline(
    const ResolvedPrefillSignatures& sigs) {
  {
    auto start = absl::Now();
    LITERT_RETURN_IF_ERROR(main_rope_.RunPrefill(sigs.rope));
    latency_stats_.prefill_rope_inference_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start);
  }

  {
    auto start = absl::Now();
    LITERT_RETURN_IF_ERROR(main_mask_.RunPrefill(sigs.mask));
    latency_stats_.prefill_mask_inference_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start);
  }

  {
    ABSL_ASSIGN_OR_RETURN(std::optional<::litert::Options> run_options,
                          CreateRunOptions(run_options_factory_));
    auto start = absl::Now();
    auto res = text_decoder_compiled_model_.Run(
        sigs.prefill,
        ActiveContextGroup()
            .text_decoder_inference_context.prefill_input_buffers,
        ActiveContextGroup()
            .text_decoder_inference_context.prefill_output_buffers,
        GetRunOptionsPtr(run_options));
    RET_CHECK(res) << "Failed to run text decoder model."
                   << res.Error().Message();
    latency_stats_.prefill_llm_inference_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start);
  }

  {
    auto start = absl::Now();
    LITERT_RETURN_IF_ERROR(main_cache_.RunPrefill(sigs.cache_update));
    latency_stats_.prefill_cache_update_inference_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start);
  }

  return absl::OkStatus();
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::DecodeInternal(
    int step, std::shared_ptr<TokenData> token) {
  if (step >= executor_settings_.GetMaxNumTokens()) {
    return ContextLimitReachedError("Reached maximum number of tokens.");
  }
  LITERT_RETURN_IF_ERROR(SwitchContextSizeIfRequired(step + 1));
  int id = token->id();
  auto start_prepare_inputs = absl::Now();

  if (id == kInvalidTokenId && token->embedding().empty()) {
    return absl::InvalidArgumentError("No id available to be decoded.");
  }

  // Always update decode input position and timestep, even if
  // run_rope_and_mask is false. The LLM and Cache Update models still need to
  // know the current step.

  // 1. RoPE position
  LITERT_RETURN_IF_ERROR(main_rope_.SetDecodePosition(step));

  // 2. Mask inputs (timestep, token, valid_mask)
  LITERT_RETURN_IF_ERROR(main_mask_.SetDecodeInput(step, id));

  // 3. Cache update position
  LITERT_RETURN_IF_ERROR(main_cache_.SetDecodePosition(step));

  latency_stats_.decode_prepare_input_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_prepare_inputs);

  auto start_embedder = absl::Now();
  LITERT_RETURN_IF_ERROR(main_embedder_.RunDecode(*token));
  latency_stats_.decode_embedder_inference_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_embedder);

  {
    if (!token->per_layer_embedding().empty()) {
      LITERT_RETURN_IF_ERROR(main_embedder_.WriteDecodePleEmbeddings(
          token->per_layer_embedding()));
    } else if (main_embedder_.HasPerLayerEmbeddings()) {
      auto start = absl::Now();
      LITERT_RETURN_IF_ERROR(main_embedder_.RunDecodePerLayer(token->id()));
      latency_stats_.decode_embedder_per_layer_inference_latency_us +=
          absl::ToInt64Microseconds(absl::Now() - start);
    }
  }

  {
    auto start = absl::Now();
    LITERT_RETURN_IF_ERROR(
        main_rope_.RunDecode(ActiveContextGroup().decode_aux_signatures.rope));
    latency_stats_.decode_rope_inference_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start);
  }

  {
    auto start = absl::Now();
    LITERT_RETURN_IF_ERROR(
        main_mask_.RunDecode(ActiveContextGroup().decode_aux_signatures.mask));
    latency_stats_.decode_mask_inference_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start);
  }

  {
    ABSL_ASSIGN_OR_RETURN(std::optional<::litert::Options> run_options,
                          CreateRunOptions(run_options_factory_));
    auto start = absl::Now();
    auto res = text_decoder_compiled_model_.Run(
        ActiveContextGroup().decode_signature,
        ActiveContextGroup()
            .text_decoder_inference_context.decode_input_buffers,
        ActiveContextGroup()
            .text_decoder_inference_context.decode_output_buffers,
        GetRunOptionsPtr(run_options));
    latency_stats_.decode_llm_inference_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start);
    RET_CHECK(res) << "Failed to run text decoder model."
                   << res.Error().Message();
  }

  {
    auto start = absl::Now();
    LITERT_RETURN_IF_ERROR(main_cache_.RunDecode(
        ActiveContextGroup().decode_aux_signatures.cache_update));
    latency_stats_.decode_cache_update_inference_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start);
  }
  return absl::OkStatus();
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::DecodeSingleToken(
    size_t idx, absl::Span<const int32_t> seq_pos_span,
    absl::Span<const int32_t> tokens_span, absl::Span<const float> embeddings,
    size_t embedding_dim, absl::Span<const float> ple_embeddings,
    size_t ple_dim) {
  int step = seq_pos_span[idx];
  int token_id = tokens_span.empty() ? -1 : tokens_span[idx];
  auto token = std::make_shared<TokenData>(token_id);
  if (!embeddings.empty()) {
    token->mutable_embedding() =
        std::vector<float>(embeddings.begin() + idx * embedding_dim,
                           embeddings.begin() + (idx + 1) * embedding_dim);
  }
  if (!ple_embeddings.empty()) {
    token->mutable_per_layer_embedding() =
        std::vector<float>(ple_embeddings.begin() + idx * ple_dim,
                           ple_embeddings.begin() + (idx + 1) * ple_dim);
  }

  LITERT_RETURN_IF_ERROR(DecodeInternal(step, token));
  current_step_ = step + 1;
  return absl::OkStatus();
}

absl::StatusOr<std::vector<int>>
LlmLiteRtNpuCompiledModelExecutor::RunDrafterLoop(int start_step,
                                                  int current_token_id) {
  if (!drafter_context_.has_value() || !drafter_aux_context_.has_value()) {
    return absl::InternalError("Drafter contexts not initialized.");
  }
  RET_CHECK_GT(start_step, 0)
      << "MTP drafter requires at least one cached token before start_step.";
  // At the start of drafting, the KV cache holds positions [0, start_step - 1],
  // `current_token_id` is at `start_step` (not yet written to the KV cache),
  // and the input activations come from `start_step - 1`. Query drafter RoPE,
  // attention mask, and `input_pos` at `start_step - 1`.
  const int drafter_step = start_step - 1;
  // Get model drafter sequence length.
  LITERT_ASSIGN_OR_RETURN(
      RankedTensorType verify_output_tensor_type,
      ActiveContextGroup()
          .text_decoder_inference_context
          .verify_output_buffers[MtpSignatures::kInputActivations]
          .TensorType());
  const int drafter_sequence_length =
      verify_output_tensor_type.Layout().Dimensions()[1] - 1;
  auto& ctx = drafter_context_.value();
  auto& aux_ctx = drafter_aux_context_.value();

  std::vector<int> draft_tokens;

  // Initial activations from the last layer of the text decoder (or previous
  // cycle).
  std::vector<uint8_t> current_activations;
  if (!has_valid_verify_activations_) {
    LITERT_ASSIGN_OR_RETURN(
        current_activations,
        CopyRawBytesFromTensorBuffer(
            ActiveContextGroup()
                .text_decoder_inference_context.decode_output_buffers
                    [TextDecoderSignatures::kLastLayerActivationsOutput]));
  } else {
    current_activations = last_verify_activations_;
  }

  int input_token_id = current_token_id;

  // Set drafter RoPE position.
  LITERT_RETURN_IF_ERROR(aux_ctx.drafter_rope.SetDecodePosition(drafter_step));

  // Set drafter mask input.
  LITERT_RETURN_IF_ERROR(
      aux_ctx.drafter_mask.SetDecodeInput(drafter_step, input_token_id));

  // Set drafter input position.
  LITERT_RETURN_IF_ERROR(ctx.SetInputPos(drafter_step));

  // // Run Rope/Mask for drafter.
  auto start = absl::Now();
  LITERT_RETURN_IF_ERROR(aux_ctx.drafter_rope.RunDrafter());
  latency_stats_.decode_rope_inference_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start);

  start = absl::Now();
  LITERT_RETURN_IF_ERROR(
      aux_ctx.drafter_mask.RunDrafter(aux_ctx.mask_signature));
  latency_stats_.decode_mask_inference_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start);

  for (int i = 0; i < drafter_sequence_length; ++i) {
    std::vector<float> draft_embedding;
    auto start = absl::Now();
    LITERT_RETURN_IF_ERROR(
        main_embedder_.LookupDecode(input_token_id, draft_embedding));
    latency_stats_.decode_embedder_inference_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start);
    RET_CHECK(!draft_embedding.empty())
        << "Embedding lookup not available for MTP.";

    {
      // Lock the drafter activations buffer for writing.
      LITERT_ASSIGN_OR_RETURN(
          auto drafter_activations_lock_and_addr,
          ::litert::TensorBufferScopedLock::Create(
              ctx.mtp_input_buffers[MtpSignatures::kInputActivations],
              ::litert::TensorBuffer::LockMode::kWrite));

      uint8_t* base_ptr =
          static_cast<uint8_t*>(drafter_activations_lock_and_addr.second);

      // Copy embedding FIRST.
      memcpy(base_ptr, draft_embedding.data(),
             draft_embedding.size() * sizeof(float));
      // Copy activations SECOND.
      memcpy(base_ptr + draft_embedding.size() * sizeof(float),
             current_activations.data(), current_activations.size());
    }
    ABSL_ASSIGN_OR_RETURN(std::optional<::litert::Options> run_options,
                          CreateRunOptions(run_options_factory_));
    start = absl::Now();
    LITERT_RETURN_IF_ERROR(ctx.mtp_compiled_model.Run(
        ctx.signature, ctx.mtp_input_buffers, ctx.mtp_output_buffers,
        GetRunOptionsPtr(run_options)));
    latency_stats_.decode_drafter_inference_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start);

    start = absl::Now();
    // Get the draft token from the drafter's outputs (see the two kinds of
    // drafter heads in `DrafterAuxContext::Create`).
    int draft_id = kInvalidTokenId;
    if (aux_ctx.has_drafter_scan) {
      // Centroid head: the drafter output centroid logits and its last hidden
      // state, which the `drafter_scan` signature of the MTP auxiliary model
      // turns into the draft token id.
      LITERT_RETURN_IF_ERROR(aux_ctx.mtp_aux_compiled_model.Run(
          MtpSignatures::kDrafterScan, aux_ctx.scan_input_buffers,
          aux_ctx.scan_output_buffers));
      LITERT_ASSIGN_OR_RETURN(
          (std::pair<::litert::TensorBufferScopedLock, int32_t*>
               draft_token_id_lock),
          ::litert::TensorBufferScopedLock::Create<int32_t>(
              aux_ctx.scan_output_buffers[MtpSignatures::kOutputDraftTokenId],
              ::litert::TensorBuffer::LockMode::kRead));
      draft_id = *draft_token_id_lock.second;
    } else {
      // Full-vocabulary head: the drafter already output the logits of every
      // token, so the draft token is the greedy sample of `logits`.
      LITERT_ASSIGN_OR_RETURN(
          draft_id,
          ApplyGreedySampling(
              ctx.mtp_output_buffers[MtpSignatures::kOutputLogits],
              npu_config_.enable_neon_for_npu_greedy_sampling.value_or(false)));
    }
    latency_stats_.decode_sampling_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start);
    draft_tokens.push_back(draft_id);

    NPU_EXECUTOR_LOG(INFO) << "    [Drafter] Step " << i << " (cond pos "
                           << drafter_step << ", gen pos " << start_step + i
                           << "): Generated Token ID " << draft_id;
    if (i < drafter_sequence_length - 1) {
      LITERT_ASSIGN_OR_RETURN(
          current_activations,
          CopyRawBytesFromTensorBuffer(
              ctx.mtp_output_buffers[MtpSignatures::kOutputActivations]));
      input_token_id = draft_id;
    }
  }

  return draft_tokens;
}

namespace {
// Helper to sample from a slice of logits pointer directly without
// acquiring/releasing locks.
absl::StatusOr<int> SampleLogitsSliceFromLockedPtr(
    ::litert::ElementType element_type, const uint8_t* base_ptr, int batch_idx,
    int vocab_size, size_t element_size, bool enable_neon_sampling) {
  const uint8_t* logits_ptr =
      base_ptr + (batch_idx * vocab_size * element_size);

  auto find_max_index_plain = [&](auto ptr) {
    int max_idx = 0;
    auto max_val = ptr[0];
    for (int i = 1; i < vocab_size; ++i) {
      if (ptr[i] > max_val) {
        max_val = ptr[i];
        max_idx = i;
      }
    }
    return max_idx;
  };

  if (element_type == ::litert::ElementType::Float32) {
#if defined(__ARM_NEON)
    if (enable_neon_sampling) {
      return FindMaxIndexFloatNeon(reinterpret_cast<const float*>(logits_ptr),
                                   vocab_size);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (enable_neon_sampling) {
      return FindMaxIndexSse2Float(reinterpret_cast<const float*>(logits_ptr),
                                   vocab_size);
    }
#endif
    return find_max_index_plain(reinterpret_cast<const float*>(logits_ptr));
  } else if (element_type == ::litert::ElementType::Int16) {
#if defined(__ARM_NEON)
    if (enable_neon_sampling) {
      return FindMaxIndexInt16Neon(reinterpret_cast<const int16_t*>(logits_ptr),
                                   vocab_size);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (enable_neon_sampling) {
      return FindMaxIndexSse2Int16(reinterpret_cast<const int16_t*>(logits_ptr),
                                   vocab_size);
    }
#endif
    return find_max_index_plain(reinterpret_cast<const int16_t*>(logits_ptr));
  } else if (element_type == ::litert::ElementType::Int8) {
#if defined(__ARM_NEON)
    if (enable_neon_sampling) {
      return FindMaxIndexInt8Neon(reinterpret_cast<const int8_t*>(logits_ptr),
                                  vocab_size);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (enable_neon_sampling) {
      return FindMaxIndexSse2Int8(reinterpret_cast<const int8_t*>(logits_ptr),
                                  vocab_size);
    }
#endif
    return find_max_index_plain(reinterpret_cast<const int8_t*>(logits_ptr));
  }

  return absl::UnimplementedError("Unsupported logit type for batch sampling.");
}

// Workarounds for legacy models with mismatched KV cache buffer signatures
// between prefill and decode (e.g. float vs int16_t).
// These workarounds only apply to single cache signature models of specific
// model types.
absl::Status ApplyLegacyKvCacheWorkarounds(
    const CompiledModel& text_decoder_compiled_model,
    absl::string_view prefill_signature, const proto::LlmMetadata* llm_metadata,
    absl::Span<const int> sorted_supported_context_sizes,
    bool has_per_layer_embeddings, int64_t kv_cache_init_value,
    bool enable_npu_debug_logging,
    InferenceContext& text_decoder_inference_context) {
  if (sorted_supported_context_sizes.size() != 1) {
    return absl::OkStatus();
  }

  bool is_gemma3 = false;
  bool is_gemma3n = false;
  bool is_fast_vlm = false;

  // If the model specifies a known model type, only apply workarounds if it is
  // one of the legacy models that actually requires it.
  if (llm_metadata != nullptr && llm_metadata->has_llm_model_type()) {
    const auto& model_type = llm_metadata->llm_model_type();
    is_gemma3 = model_type.has_gemma3();
    is_gemma3n = model_type.has_gemma3n();
    is_fast_vlm = model_type.has_fast_vlm();
    bool needs_workaround = is_gemma3 || is_gemma3n || is_fast_vlm;
    if (!needs_workaround) {
      return absl::OkStatus();
    }
  } else {
    // Fallback when LlmModelType metadata is not present in legacy models:
    if (has_per_layer_embeddings) {
      is_gemma3n = true;
    } else if (text_decoder_inference_context.prefill_input_buffers.contains(
                   cache_k31)) {
      // For models with 32 layers. Do nothing.
      return absl::OkStatus();
    } else if (text_decoder_inference_context.prefill_input_buffers.contains(
                   cache_k25)) {
      is_gemma3 = true;
    } else if (text_decoder_inference_context.prefill_input_buffers.contains(
                   cache_k23)) {
      is_fast_vlm = true;
    } else {
      return absl::OkStatus();
    }
  }

  // Workaround for mismatched prefill KV cache buffer sizes (e.g. float32
  // tensors in prefill signature for unconnected layers in Gemma3 and Gemma3n):
  auto correct_mismatched_prefill_buffers = [&]() -> absl::Status {
    for (auto& [key, buffer] :
         text_decoder_inference_context.prefill_input_buffers) {
      auto input_tensor_type = text_decoder_compiled_model.GetInputTensorType(
          prefill_signature, key);
      if (input_tensor_type.HasValue()) {
        auto input_tensor_size = input_tensor_type->Bytes();
        if (input_tensor_size.HasValue()) {
          LITERT_ASSIGN_OR_RETURN(auto input_buffer_size, buffer.Size());
          if (*input_tensor_size != input_buffer_size) {
            ABSL_LOG_IF(INFO, enable_npu_debug_logging)
                << "Correcting mismatched prefill KV cache buffer for " << key;
            LITERT_ASSIGN_OR_RETURN(
                auto corrected_input_buffer,
                text_decoder_compiled_model.CreateInputBuffer(prefill_signature,
                                                              key));
            corrected_input_buffer.Clear();
            buffer = std::move(corrected_input_buffer);
          }
        }
      }
    }
    return absl::OkStatus();
  };

  if (is_gemma3) {
    LITERT_RETURN_IF_ERROR(correct_mismatched_prefill_buffers());
    if (text_decoder_inference_context.prefill_input_buffers.contains(
            cache_k25)) {
      // Gemma3 specific fix:
      //
      // TODO(b/416702118): Buffers kv_cache_{k,v}_25 have float element type
      // for the prefill signature but int16_t for the decode signature.
      // Therefore, unlike for the other KV cache tensors, we can not re-use the
      // same tensor during prefill and decode (because trying to register a
      // tensor of element type float for the decode signature that expects it
      // in int16_t will fail). Luckily these buffers are not used, so we can
      // simply create new ones to satisfy the compiled model run API.  We can
      // remove this workaround once we have a model that removes these buffers.
      ABSL_LOG_IF(INFO, enable_npu_debug_logging)
          << "Applying Gemma3 layer 25 KV cache workaround.";
      LITERT_ASSIGN_OR_RETURN(auto buffer_k,
                              text_decoder_compiled_model.CreateInputBuffer(
                                  kDecodeSignature, cache_k25));
      LITERT_RETURN_IF_ERROR(FillKVCacheBuffer(buffer_k, kv_cache_init_value));
      text_decoder_inference_context.decode_input_buffers.insert_or_assign(
          cache_k25, std::move(buffer_k));
      LITERT_ASSIGN_OR_RETURN(auto buffer_v,
                              text_decoder_compiled_model.CreateInputBuffer(
                                  kDecodeSignature, cache_v25));
      LITERT_RETURN_IF_ERROR(FillKVCacheBuffer(buffer_v, kv_cache_init_value));
      text_decoder_inference_context.decode_input_buffers.insert_or_assign(
          cache_v25, std::move(buffer_v));
    } else if (text_decoder_inference_context.prefill_input_buffers.contains(
                   cache_k17)) {
      // Gemma3 270M specific fix:
      ABSL_LOG_IF(INFO, enable_npu_debug_logging)
          << "Applying Gemma3 layer 17 KV cache workaround.";
      LITERT_ASSIGN_OR_RETURN(auto buffer_k,
                              text_decoder_compiled_model.CreateInputBuffer(
                                  kDecodeSignature, cache_k17));
      LITERT_RETURN_IF_ERROR(FillKVCacheBuffer(buffer_k, kv_cache_init_value));
      text_decoder_inference_context.decode_input_buffers.insert_or_assign(
          cache_k17, std::move(buffer_k));
      LITERT_ASSIGN_OR_RETURN(auto buffer_v,
                              text_decoder_compiled_model.CreateInputBuffer(
                                  kDecodeSignature, cache_v17));
      LITERT_RETURN_IF_ERROR(FillKVCacheBuffer(buffer_v, kv_cache_init_value));
      text_decoder_inference_context.decode_input_buffers.insert_or_assign(
          cache_v17, std::move(buffer_v));
    }
  } else if (is_gemma3n) {
    LITERT_RETURN_IF_ERROR(correct_mismatched_prefill_buffers());
  } else if (is_fast_vlm) {
    LITERT_RETURN_IF_ERROR(correct_mismatched_prefill_buffers());
    if (text_decoder_inference_context.prefill_input_buffers.contains(
            cache_k23)) {
      // Fast VLM model specific fix:
      ABSL_LOG_IF(INFO, enable_npu_debug_logging)
          << "Applying Fast VLM layer 23 KV cache workaround.";
      LITERT_ASSIGN_OR_RETURN(auto buffer_k,
                              text_decoder_compiled_model.CreateInputBuffer(
                                  kDecodeSignature, cache_k23));
      LITERT_RETURN_IF_ERROR(FillKVCacheBuffer(buffer_k, kv_cache_init_value));
      text_decoder_inference_context.decode_input_buffers.insert_or_assign(
          cache_k23, std::move(buffer_k));
      LITERT_ASSIGN_OR_RETURN(auto buffer_v,
                              text_decoder_compiled_model.CreateInputBuffer(
                                  kDecodeSignature, cache_v23));
      LITERT_RETURN_IF_ERROR(FillKVCacheBuffer(buffer_v, kv_cache_init_value));
      text_decoder_inference_context.decode_input_buffers.insert_or_assign(
          cache_v23, std::move(buffer_v));
    }
  }

  return absl::OkStatus();
}
}  // namespace

absl::Status LlmLiteRtNpuCompiledModelExecutor::RunVerifierBatch(
    int start_step, int current_token_id,
    const std::vector<int>& draft_tokens) {
  std::vector<int32_t> verify_ids;
  verify_ids.push_back(current_token_id);
  for (int id : draft_tokens) {
    verify_ids.push_back(id);
  }

  auto start_embedder = absl::Now();
  LITERT_RETURN_IF_ERROR(main_embedder_.RunVerify(verify_ids));
  latency_stats_.decode_embedder_inference_latency_us +=
      absl::ToInt64Microseconds(absl::Now() - start_embedder);

  if (main_embedder_.HasPerLayerEmbeddings()) {
    auto start = absl::Now();
    LITERT_RETURN_IF_ERROR(main_embedder_.RunVerifyPerLayer(verify_ids));
    latency_stats_.decode_embedder_per_layer_inference_latency_us +=
        absl::ToInt64Microseconds(absl::Now() - start);
  }

  {
    LITERT_RETURN_IF_ERROR(
        main_rope_.SetVerifyPositions(start_step, verify_ids.size()));
    NPU_EXECUTOR_LOG(INFO) << "    [Verify] Input Token IDs: ["
                           << absl::StrJoin(verify_ids, ", ") << "]";

    LITERT_RETURN_IF_ERROR(main_mask_.SetVerifyInput(start_step, verify_ids));
  }

  LITERT_RETURN_IF_ERROR(
      main_rope_.RunVerify(ActiveContextGroup().verify_aux_signatures.rope));
  LITERT_RETURN_IF_ERROR(
      main_mask_.RunVerify(ActiveContextGroup().verify_aux_signatures.mask));

  ABSL_ASSIGN_OR_RETURN(std::optional<::litert::Options> run_options,
                        CreateRunOptions(run_options_factory_));
  LITERT_RETURN_IF_ERROR(text_decoder_compiled_model_.Run(
      ActiveContextGroup().verify_signature,
      ActiveContextGroup().text_decoder_inference_context.verify_input_buffers,
      ActiveContextGroup().text_decoder_inference_context.verify_output_buffers,
      GetRunOptionsPtr(run_options)));

  return absl::OkStatus();
}

absl::StatusOr<LlmLiteRtNpuCompiledModelExecutor::RejectionSamplingResult>
LlmLiteRtNpuCompiledModelExecutor::PerformRejectionSampling(
    const std::vector<int>& draft_tokens,
    const ::litert::TensorBuffer& verifier_logits_buffer) {
  int num_accepted = 0;
  int bonus_token_id = kInvalidTokenId;

  LITERT_ASSIGN_OR_RETURN(RankedTensorType tensor_type,
                          verifier_logits_buffer.TensorType());
  if (tensor_type.Layout().Dimensions().size() < 3) {
    return absl::InvalidArgumentError(
        "Logits tensor must have at least 3 dimensions.");
  }
  const int vocab_size = tensor_type.Layout().Dimensions()[2];
  if (vocab_size == 0) {
    return absl::InvalidArgumentError("Vocab size cannot be 0.");
  }
  size_t element_size = 0;
  switch (tensor_type.ElementType()) {
    case ::litert::ElementType::Float32:
      element_size = sizeof(float);
      break;
    case ::litert::ElementType::Int16:
      element_size = sizeof(int16_t);
      break;
    case ::litert::ElementType::Int8:
      element_size = sizeof(int8_t);
      break;
    default:
      return absl::UnimplementedError(
          "Unsupported logit type for element size.");
  }

  LITERT_ASSIGN_OR_RETURN(
      auto lock_and_addr,
      ::litert::TensorBufferScopedLock::Create(
          verifier_logits_buffer, ::litert::TensorBuffer::LockMode::kRead));
  const uint8_t* base_ptr = static_cast<const uint8_t*>(lock_and_addr.second);

  // Log all sampled tokens from the verifier for transparency.
  std::vector<int> all_verifier_sampled;
  all_verifier_sampled.reserve(draft_tokens.size() + 1);
  for (int i = 0; i < draft_tokens.size() + 1; ++i) {
    LITERT_ASSIGN_OR_RETURN(
        int sampled_token,
        SampleLogitsSliceFromLockedPtr(
            tensor_type.ElementType(), base_ptr, i, vocab_size, element_size,
            npu_config_.enable_neon_for_npu_greedy_sampling.value_or(false)));
    all_verifier_sampled.push_back(sampled_token);
  }
  NPU_EXECUTOR_LOG(INFO) << "    [RS] Verifier Sampled Tokens: ["
                         << absl::StrJoin(all_verifier_sampled, ", ") << "]";

  for (int i = 0; i < draft_tokens.size(); ++i) {
    int sampled_verifier_token = all_verifier_sampled[i];

    NPU_EXECUTOR_LOG(INFO) << "    [RS] Step " << i << ": Drafter Token "
                           << draft_tokens[i] << " vs Verifier Sampled Token "
                           << sampled_verifier_token;

    if (sampled_verifier_token == draft_tokens[i]) {
      num_accepted++;
    } else {
      bonus_token_id = sampled_verifier_token;
      break;
    }
  }

  if (num_accepted == draft_tokens.size()) {
    bonus_token_id = all_verifier_sampled[num_accepted];
  }
  latency_stats_.mtp_num_draft_tokens += draft_tokens.size();
  latency_stats_.mtp_num_accepted_tokens += num_accepted;

  return RejectionSamplingResult{num_accepted, bonus_token_id};
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::CommitVerifiedKVCache(
    int start_step, int num_valid_tokens) {
  return main_cache_.CommitVerifiedKVCache(
      start_step, num_valid_tokens,
      ActiveContextGroup().verify_aux_signatures.cache_update);
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::SetCurrentStep(int new_step) {
  std::optional<absl::MutexLock> lock;
  if (IsNpuSyncWorkaroundEnabled()) {
    lock.emplace(&execution_mutex_);
  }
  if (new_step == current_step_) {
    // Nothing is rolled back, e.g. when `SessionAdvanced::RestoreContext` or
    // the resource manager sets the step the executor is already at.
    return absl::OkStatus();
  }
  const int max_step = processed_tokens_.TokenCount();
  if (new_step < 0 || new_step > max_step) {
    return absl::InvalidArgumentError(absl::StrCat(
        "NPU executor's SetCurrentStep only supports steps up to the processed "
        "tokens, got step ",
        new_step, " with ", max_step, " processed tokens."));
  }
  // Like in the other executors (`LlmLiteRtCompiledModelExecutorBase`,
  // `LlmGpuArtisanExecutor`), this only moves the step: the processed tokens
  // after it are dropped by the next prefill or decode. Until then, the step
  // can also be moved forward again, up to the processed tokens: e.g. after
  // rolling back, the resource manager moves the step forward over the
  // processed tokens that match the next prefill (`RemoveMatchingTokens`), to
  // reuse their KV cache entries.
  //
  // While the ring buffer has to be restored (`ring_buffer_restore_required_`,
  // see below), the ring buffer holds the entries of the rolled back steps, so
  // the step can't be moved anywhere but to itself (see above), so that
  // `SessionAdvanced::RestoreContext`, which calls `SetCurrentStep(saved step)`
  // right before `RestoreContext`, can still restore a context saved at the
  // current step.
  if (ring_buffer_restore_required_) {
    return CheckRingBufferRestored();
  }
  // After the ring buffers were restored from a copy taken at the current step
  // (`UpdateRuntimeState`), their entries after it are the copy's, not those
  // of the processed tokens after it.
  if (ring_buffer_restored_step_.has_value() &&
      new_step > *ring_buffer_restored_step_) {
    return absl::FailedPreconditionError(absl::StrCat(
        "The NPU executor can't move forward to step ", new_step, " past step ",
        *ring_buffer_restored_step_,
        " where it restored the ring buffer KV cache, since the ring buffer "
        "does not hold the entries of the processed tokens after it."));
  }

  // Rolling back more than one token, e.g. when Conversation rewinds a model
  // turn to refill it as rendered by the prompt template. The KV cache entries
  // of the rolled back steps are overwritten by the next steps. With a ring
  // buffer KV cache (sliding window layers), once the ring buffer may have
  // wrapped around, the rolled back steps have also overwritten the entries of
  // the steps one ring buffer earlier, so the ring buffer has to be restored
  // from a context saved with `SaveContext()` at the new step (as
  // `SessionAdvanced::RestoreContext` does right after this call) before the
  // next prefill or decode. At step 0 no prior KV cache entries are needed, so
  // a restore is unnecessary. The entries written so far reach up to the
  // processed tokens (including the lazily rolled back ones), and up to a
  // prefill chunk further, e.g. when a prefill writes the KV cache of its whole
  // padded chunk.
  const NpuGraphLayout& layout = ActiveContextGroup().layout;
  ring_buffer_restore_required_ =
      new_step > 0 && new_step < max_step - 1 && layout.uses_ringbuffer &&
      layout.local_cache_length.has_value() &&
      max_step + layout.prefill_chunk_size > *layout.local_cache_length;
  if (new_step < current_step_) {
    // The entry of the token before the new step is older than the restored
    // copy (if any), so it does not have to be processed again.
    repend_token_before_current_step_ = false;
  }
  current_step_ = new_step;
  ran_decode_ = false;
  DiscardSpeculativeState();
  return absl::OkStatus();
}

absl::StatusOr<RuntimeState>
LlmLiteRtNpuCompiledModelExecutor::GetRuntimeState() const {
  RuntimeState runtime_state;
  runtime_state.current_step = current_step_;
  runtime_state.ran_decode = ran_decode_;
  const NpuContextGroup& group = ActiveContextGroup();
  if (group.layout.uses_ringbuffer) {
    // A copy of the ring buffers that the steps after `current_step_` have
    // overwritten would not be the handler's.
    ABSL_RETURN_IF_ERROR(CheckRingBufferRestored());
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<LegacyMapState> ring_buffers,
                          RingBufferState::Save(env_, group.layout,
                                                group.input_kv_cache_buffers));
    runtime_state.local_state = std::move(ring_buffers);
  }
  return runtime_state;
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::UpdateRuntimeState(
    const RuntimeState& runtime_state) {
  const int new_step = runtime_state.current_step;
  const int max_step = processed_tokens_.TokenCount();
  if (new_step < 0 || new_step > max_step) {
    return absl::InvalidArgumentError(absl::StrCat(
        "NPU executor's UpdateRuntimeState only supports steps up to the "
        "processed tokens of the shared processed context, got step ",
        new_step, " with ", max_step, " processed tokens."));
  }
  if (runtime_state.local_state != nullptr) {
    // The handler's own ring buffers at its step: this also undoes a pending
    // `ring_buffer_restore_required_`.
    ABSL_RETURN_IF_ERROR(
        RestoreRingBuffersAtStep(*runtime_state.local_state, new_step));
    ring_buffer_restore_required_ = false;
    current_step_ = new_step;
  } else {
    // No copy of the ring buffers (none for models without a ring buffer):
    // like `SetCurrentStep`, which also checks whether the ring buffer may
    // have wrapped around since (forward moves included).
    if (new_step != current_step_) {
      ring_buffer_restored_step_.reset();
      ABSL_RETURN_IF_ERROR(SetCurrentStep(new_step));
      const NpuGraphLayout& layout = ActiveContextGroup().layout;
      if (layout.uses_ringbuffer && layout.local_cache_length.has_value() &&
          max_step + layout.prefill_chunk_size > *layout.local_cache_length) {
        ring_buffer_restore_required_ = true;
      }
      // The token before the step was the handler's pending input token when
      // the resource manager parked it (after its last prefill or decode):
      // process it again, as the handler would have, so that the next
      // prefill is split into the same chunks (with the same numerics) as
      // without the switch.
      repend_token_before_current_step_ = true;
    }
  }
  ran_decode_ = runtime_state.ran_decode;
  DiscardSpeculativeState();
  return absl::OkStatus();
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::RestoreRingBuffersAtStep(
    const StateInterface& saved, int step) {
  const auto* ring_buffers = dynamic_cast<const LegacyMapState*>(&saved);
  RET_CHECK(ring_buffers != nullptr).SetCode(absl::StatusCode::kInvalidArgument)
      << "Expected a RuntimeState::local_state taken by GetRuntimeState().";
  // All context groups alias the KV cache buffers of the largest one, and the
  // ring buffers have the same shape (and so memory layout) in every context
  // group, so a copy taken in a smaller context group is restored into the
  // active one (see `RestoreContext(ProcessedContext)`).
  NpuContextGroup& group = ActiveContextGroup();
  ABSL_RETURN_IF_ERROR(RingBufferState::Restore(*ring_buffers, group.layout,
                                                group.input_kv_cache_buffers));
  repend_token_before_current_step_ = true;
  ring_buffer_restored_step_ = step;
  return absl::OkStatus();
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::RollBackProcessedTokens(
    bool need_pending_input_token) {
  const bool repend = repend_token_before_current_step_;
  const bool ring_buffer_restored = ring_buffer_restored_step_.has_value();
  if (processed_tokens_.TokenCount() != current_step_) {
    LITERT_RETURN_IF_ERROR(processed_tokens_.RollBackToStep(current_step_));
  }
  auto pending_input_token = processed_tokens_.GetNextUnprocessedToken().token;
  if (pending_input_token.empty() && (need_pending_input_token || repend) &&
      current_step_ > 0) {
    // Rolling back marks the tokens up to the step as processed: their KV
    // cache entries were written when the steps after them were processed.
    // Make the token before the step the pending input token again, which the
    // next prefill or decode processes again (rewriting its KV cache entries
    // with the same values).
    const std::vector<int> token =
        processed_tokens_.GetTokenAtStep(current_step_ - 1);
    RET_CHECK_EQ(token.size(), 1);
    if (token[0] < 0) {
      // A vision or audio token can't be embedded again from its id.
      if (ring_buffer_restored) {
        return absl::FailedPreconditionError(
            "The NPU executor restored the ring buffer KV cache at a step "
            "right after a vision or audio token, whose KV cache entry it "
            "can't compute again.");
      }
      repend_token_before_current_step_ = false;
      ring_buffer_restored_step_.reset();
      return absl::OkStatus();
    }
    LITERT_RETURN_IF_ERROR(processed_tokens_.RollBackToStep(current_step_ - 1));
    pending_input_token = {std::make_shared<TokenData>(token[0])};
    LITERT_RETURN_IF_ERROR(
        processed_tokens_.AddPendingInputToken(pending_input_token));
  }
  if (!pending_input_token.empty() && pending_input_token[0]->id() >= 0) {
    // `NpuEmbedder::RunPrefill` / `RunDecode` use the cached embedding of the
    // pending input token (looked up when it was held back by a prefill or
    // returned by a decode); a no-op if it is already cached.
    LITERT_RETURN_IF_ERROR(
        main_embedder_.LookupDecode(pending_input_token[0].get()));
  }
  repend_token_before_current_step_ = false;
  ring_buffer_restored_step_.reset();
  return absl::OkStatus();
}

absl::StatusOr<const ProcessedTokens*>
LlmLiteRtNpuCompiledModelExecutor::GetProcessedTokens() const {
  return &processed_tokens_;
}

absl::StatusOr<std::unique_ptr<ProcessedContext>>
LlmLiteRtNpuCompiledModelExecutor::SaveContext() const {
  // Like `LlmLiteRtCompiledModelExecutorBase::SaveContext`: only the state that
  // later steps overwrite before they are rolled back is saved, here the ring
  // buffer KV cache of the sliding window layers (none for models without a
  // ring buffer).
  ABSL_RETURN_IF_ERROR(CheckRingBufferRestored());
  // `processed_tokens_` is rolled back lazily (by the next prefill or decode),
  // so roll back the saved copy like they would, e.g. after `SetCurrentStep`.
  ProcessedTokens processed_tokens = processed_tokens_;
  if (processed_tokens.TokenCount() != current_step_) {
    ABSL_RETURN_IF_ERROR(processed_tokens.RollBackToStep(current_step_));
  }
  if (repend_token_before_current_step_ && current_step_ > 0 &&
      processed_tokens.GetNextUnprocessedToken().token.empty()) {
    // The token before the step has to be processed again (see
    // `repend_token_before_current_step_`, e.g. the ring buffers were restored
    // at the current step and may not hold its entry), so the saved copy has
    // it as the pending input token, to be processed again after restoring.
    const std::vector<int> token =
        processed_tokens.GetTokenAtStep(current_step_ - 1);
    RET_CHECK_EQ(token.size(), 1);
    if (token[0] >= 0) {
      ABSL_RETURN_IF_ERROR(processed_tokens.RollBackToStep(current_step_ - 1));
      ABSL_RETURN_IF_ERROR(processed_tokens.AddPendingInputToken(
          {std::make_shared<TokenData>(token[0])}));
    }
  }
  const NpuContextGroup& group = ActiveContextGroup();
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<LegacyMapState> ring_buffers,
      RingBufferState::Save(env_, group.layout, group.input_kv_cache_buffers));
  return std::make_unique<LlmProcessedContext>(
      /*lora_id=*/std::nullopt, std::move(ring_buffers),
      std::move(processed_tokens));
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::RestoreContext(
    std::unique_ptr<ProcessedContext> processed_context) {
  auto* llm_processed_context =
      dynamic_cast<LlmProcessedContext*>(processed_context.get());
  RET_CHECK(llm_processed_context != nullptr)
          .SetCode(absl::StatusCode::kInvalidArgument)
      << "Expected a ProcessedContext saved by SaveContext().";
  auto* ring_buffers =
      dynamic_cast<LegacyMapState*>(llm_processed_context->state().get());
  RET_CHECK(ring_buffers != nullptr).SetCode(absl::StatusCode::kInvalidArgument)
      << "Expected a ProcessedContext saved by SaveContext().";

  // The executor only switches to larger context groups, and stays in the
  // active one when rolling back. All context groups alias the KV cache
  // buffers of the largest one, and the ring buffers have the same shape (and
  // so memory layout) in every context group, so a context saved in a smaller
  // context group is restored into the active one.
  NpuContextGroup& group = ActiveContextGroup();
  ABSL_RETURN_IF_ERROR(RingBufferState::Restore(*ring_buffers, group.layout,
                                                group.input_kv_cache_buffers));
  // Restore the processed tokens as saved, including the pending input token:
  // it was not processed (and its KV cache entries not written) when the
  // context was saved, so the restored ring buffers do not contain it, and it
  // has to be processed again by the next prefill or decode.
  processed_tokens_ = std::move(llm_processed_context->processed_tokens());
  current_step_ = processed_tokens_.TokenCount();
  ring_buffer_restore_required_ = false;
  repend_token_before_current_step_ = false;
  ring_buffer_restored_step_.reset();
  DiscardSpeculativeState();
  return absl::OkStatus();
}

// Implementation notes: how the executors handle rolling back
// (`SetCurrentStep`) past state that the rolled back steps overwrote (sliding
// window ring buffers, or recurrent state), which only a context saved with
// `SaveContext()` can restore:
// - `LlmLiteRtCompiledModelExecutorBase` (CPU and GPU):
//   `SetCurrentStep` only moves the step, and does not check whether the
//   local or recurrent state still matches it. The caller has to restore it
//   with `RestoreContext(ProcessedContext)`, which is why Conversation
//   disables rewinding by default on CPU and GPU.
// - `LlmGpuArtisanExecutor` (GPU_ARTISAN): `SetCurrentStep` only moves the
//   step too. The next prefill cleans the KV cache after the step
//   (`LlmGpuRunner::CleanCache`), which fails ("Cannot rewind to time_step
//   ...") if the ring buffer wrapped around too far since.
//   `RestoreContext(ProcessedContext)` skips this check
//   (`skip_ringbuffer_delta_check`) and restores the ring buffers. Conversation
//   disables rewinding by default when `use_autosized_ringbuffers` is enabled.
// - This executor follows GPU_ARTISAN: rolling back past a wrap-around
//   succeeds, prefill and decode then fail until `RestoreContext` restored the
//   ring buffer, and Conversation disables rewinding by default on NPU. The
//   difference is that it decides in `SetCurrentStep` (conservatively, see
//   there), and also fails `SaveContext()` and `CloneContext()`, which would
//   save the overwritten ring buffer.
// Rolling back one token at the end of decode (the only roll back this
// executor supported before) never requires a restore.
absl::Status LlmLiteRtNpuCompiledModelExecutor::CheckRingBufferRestored()
    const {
  if (ring_buffer_restore_required_) {
    return absl::FailedPreconditionError(
        "The NPU executor rolled back more than one token after its ring "
        "buffer KV cache wrapped around, so the ring buffer has to be restored "
        "with RestoreContext() first (e.g. by using "
        "ConversationConfig::Builder::SetEnableRewinding(false)).");
  }
  return absl::OkStatus();
}

absl::StatusOr<int> LlmLiteRtNpuCompiledModelExecutor::GetVocabSize() {
  LITERT_ASSIGN_OR_RETURN(
      auto logits_tensor_type,
      ActiveContextGroup()
          .text_decoder_inference_context
          .decode_output_buffers[TextDecoderSignatures::kDecodeLogitsOutput]
          .TensorType());
  const auto rank = logits_tensor_type.Layout().Dimensions().size();
  RET_CHECK(rank == 2 || rank == 3) << "Logits must be a 2D or 3D tensor.";
  return logits_tensor_type.Layout().Dimensions()[rank - 1];
}

const LatencyStats& LlmLiteRtNpuCompiledModelExecutor::GetLatencyStats() const {
  return latency_stats_;
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::Reset() {
  NPU_EXECUTOR_LOG(INFO) << "Custom NPU execution latency stats:\n"
                         << latency_stats_;
  current_step_ = 0;
  ring_buffer_restore_required_ = false;
  repend_token_before_current_step_ = false;
  ring_buffer_restored_step_.reset();
  ran_decode_ = false;
  active_context_group_index_ = 0;
  if (!context_groups_.empty()) {
    // Re-bind all sub-components (including the drafter's signature, KV cache
    // aliases and mask layout) to the first context group, like
    // RestoreContext() does for an empty context.
    LITERT_RETURN_IF_ERROR(RebindActiveContextGroup());
  }
  LITERT_RETURN_IF_ERROR(processed_tokens_.RollBackToStep(0));
  latency_stats_ = {};
  DiscardSpeculativeState();

  for (auto& group : context_groups_) {
    LITERT_RETURN_IF_ERROR(ClearKVCache(
        group.text_decoder_inference_context.decode_input_buffers));
    LITERT_RETURN_IF_ERROR(ClearKVCache(
        group.text_decoder_inference_context.prefill_input_buffers));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<LlmContext>>
LlmLiteRtNpuCompiledModelExecutor::CreateNewContext(
    std::optional<uint32_t> lora_id, RuntimeConfig runtime_config) const {
  std::unique_ptr<ProcessedContext> processed_context =
      std::make_unique<LlmProcessedContext>(
          lora_id,
          std::make_unique<LegacyMapState>(
              absl::flat_hash_map<std::string, ::litert::TensorBuffer>()));

  return std::make_unique<LlmContext>(
      std::move(processed_context),
      std::make_unique<RuntimeConfig>(std::move(runtime_config)),
      std::make_unique<RuntimeState>());
}

absl::StatusOr<std::unique_ptr<LlmContext>>
LlmLiteRtNpuCompiledModelExecutor::CloneContext() const {
  // The cloned context would hold the ring buffer entries of the rolled back
  // steps, without `ring_buffer_restore_required_`.
  ABSL_RETURN_IF_ERROR(CheckRingBufferRestored());
  absl::flat_hash_map<std::string, ::litert::TensorBuffer> kv_cache_buffers;
  for (const auto& [name, buffer] :
       ActiveContextGroup().input_kv_cache_buffers) {
    if (absl::StartsWith(name, kv_cache_k_root_name) ||
        absl::StartsWith(name, kv_cache_v_root_name) ||
        absl::StartsWith(name, kv_cache_c_root_name)) {
      LITERT_ASSIGN_OR_RETURN(auto buffer_copy, CopyTensorBuffer(env_, buffer));
      kv_cache_buffers.insert_or_assign(name, std::move(buffer_copy));
    }
  }

  std::unique_ptr<ProcessedContext> processed_context =
      std::make_unique<LlmProcessedContext>(
          /*lora_id=*/std::nullopt,
          std::make_unique<LegacyMapState>(std::move(kv_cache_buffers)),
          processed_tokens_);

  RuntimeConfig runtime_config;
  runtime_config.sampler_params = sampler_params_;

  // Also with the copy of the ring buffers (`GetRuntimeState`): a clone of a
  // context handler parked with this context shares the processed context and
  // gets the runtime state, so that switching between them later
  // (`UpdateRuntimeState`) restores the ring buffers of each.
  ABSL_ASSIGN_OR_RETURN(RuntimeState runtime_state, GetRuntimeState());

  return std::make_unique<LlmContext>(
      std::move(processed_context),
      std::make_unique<RuntimeConfig>(std::move(runtime_config)),
      std::make_unique<RuntimeState>(std::move(runtime_state)));
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::RestoreContext(
    std::unique_ptr<LlmContext> context_data) {
  DiscardSpeculativeState();
  // The whole KV cache, including the ring buffers, is restored below.
  ring_buffer_restore_required_ = false;
  repend_token_before_current_step_ = false;
  ring_buffer_restored_step_.reset();
  current_step_ = context_data->runtime_state().current_step;
  ran_decode_ = context_data->runtime_state().ran_decode;
  processed_tokens_ = context_data->processed_context().processed_tokens();
  if (context_data->runtime_config().sampler_params.has_value()) {
    sampler_params_ = *context_data->runtime_config().sampler_params;
  }

  // The processed context may hold more processed tokens than the handler's
  // step: those of another handler that shares it (a clone that went ahead),
  // which can switch to them later (`UpdateRuntimeState`). So the KV cache is
  // restored up to the processed tokens, not only up to the step.
  const int kv_cache_length =
      std::max(current_step_, processed_tokens_.TokenCount());
  if (kv_cache_length > 0) {
    auto& processed_ctx =
        static_cast<LlmProcessedContext&>(context_data->processed_context());
    auto* map_state =
        dynamic_cast<LegacyMapState*>(processed_ctx.state().get());
    RET_CHECK(map_state != nullptr)
        << "Expected LegacyMapState in RestoreContext";
    const auto& saved_kv_buffers = map_state->buffers();

    // 1. Determine the target active context group index.
    int target_group_idx = 0;
    for (size_t i = 0; i < sorted_supported_context_sizes_.size(); ++i) {
      if (sorted_supported_context_sizes_[i] >= kv_cache_length) {
        target_group_idx = i;
        break;
      }
    }
    active_context_group_index_ = target_group_idx;
    // Dynamic models: make sure the (single) group can hold the restored
    // context.
    if (is_dynamic_model_) {
      LITERT_RETURN_IF_ERROR(GrowDynamicKVCache(kv_cache_length));
    }
    auto& active_group = context_groups_[target_group_idx];

    // 2. Restore KV cache buffers into the target active context group.
    // The saved buffers are always distinct allocations (they were copied out
    // in GetContext), so they are migrated even when their shape matches the
    // target buffer. The sequence axis comes from the active group's layout;
    // buffers the layout does not describe fall back to shape inference.
    const auto& layout = active_group.layout;
    for (const auto& [name, saved_buffer] : saved_kv_buffers) {
      if (active_group.input_kv_cache_buffers.contains(name)) {
        auto& target_buffer = active_group.input_kv_cache_buffers[name];
        int sequence_axis = -1;
        if (auto it = layout.kv_cache_buffers.find(name);
            it != layout.kv_cache_buffers.end()) {
          sequence_axis = it->second.sequence_axis;
        }
        LITERT_RETURN_IF_ERROR(NpuKVCache::CopySingleKVCacheBuffer(
            saved_buffer, target_buffer, kv_cache_length, kv_cache_init_value_,
            sequence_axis));
      }
    }
  } else {
    for (auto& group : context_groups_) {
      LITERT_RETURN_IF_ERROR(ClearKVCache(
          group.text_decoder_inference_context.decode_input_buffers));
      LITERT_RETURN_IF_ERROR(ClearKVCache(
          group.text_decoder_inference_context.prefill_input_buffers));
    }
    active_context_group_index_ = 0;
  }

  // 3. Re-bind all modular sub-components to the restored active context group.
  LITERT_RETURN_IF_ERROR(RebindActiveContextGroup());

  // 4. The handler's own ring buffers at its step (`GetRuntimeState`): the
  // processed context may be shared with another handler (a clone), whose
  // ring buffers it then holds, e.g. after the resource manager separated the
  // handlers when one of them diverged.
  if (current_step_ > 0 &&
      context_data->runtime_state().local_state != nullptr) {
    ABSL_RETURN_IF_ERROR(RestoreRingBuffersAtStep(
        *context_data->runtime_state().local_state, current_step_));
  }
  return absl::OkStatus();
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::RebindActiveContextGroup() {
  auto& active_group = ActiveContextGroup();
  main_mask_.SetLayout(&active_group.layout);
  main_cache_.SetLayout(&active_group.layout);
  LITERT_RETURN_IF_ERROR(main_cache_.UpdateKVCacheBuffers(
      active_group.input_kv_cache_buffers,
      active_group.text_decoder_inference_context.prefill_output_buffers,
      active_group.text_decoder_inference_context.decode_output_buffers,
      active_group.text_decoder_inference_context.verify_output_buffers));
  LITERT_RETURN_IF_ERROR(main_mask_.UpdateOutputBuffers(
      active_group.text_decoder_inference_context.prefill_input_buffers,
      active_group.text_decoder_inference_context.decode_input_buffers,
      active_group.text_decoder_inference_context.verify_input_buffers));
  LITERT_RETURN_IF_ERROR(main_rope_.UpdateOutputBuffers(
      active_group.text_decoder_inference_context.prefill_input_buffers,
      active_group.text_decoder_inference_context.decode_input_buffers,
      active_group.text_decoder_inference_context.verify_input_buffers));
  LITERT_RETURN_IF_ERROR(main_embedder_.UpdateOutputBuffers(
      active_group.text_decoder_inference_context.prefill_input_buffers,
      active_group.text_decoder_inference_context.decode_input_buffers,
      active_group.text_decoder_inference_context.verify_input_buffers));
  if (drafter_context_.has_value()) {
    // Select the drafter signature of the active context group and re-alias
    // its KV cache buffers, then bind the drafter RoPE/mask builders to that
    // group (mask signature, layout) and point their outputs at the
    // drafter's input buffers for that group.
    LITERT_RETURN_IF_ERROR(drafter_context_->BindContextGroup(
        active_context_group_index_, active_group));
    LITERT_RETURN_IF_ERROR(drafter_aux_context_->BindContextGroup(
        active_context_group_index_, active_group,
        drafter_context_->mtp_input_buffers));
  }
  return absl::OkStatus();
}

std::optional<int>
LlmLiteRtNpuCompiledModelExecutor::DetermineMaxSequenceLengthDynamicModel(
    ModelResources& resources) {
  if (auto metadata_status = resources.GetLlmMetadata(); metadata_status.ok()) {
    const proto::LlmMetadata* metadata = *metadata_status;
    if (metadata && metadata->max_num_tokens() > 0) {
      return metadata->max_num_tokens();
    }
  }
  return std::nullopt;
}

absl::StatusOr<int>
LlmLiteRtNpuCompiledModelExecutor::DetermineMaxSequenceLengthStaticModel(
    const LlmExecutorSettings& executor_settings, ModelResources& resources,
    const litert::Model& text_decoder_model) {
  int ans = 0;

  // (1) Check for the presence of the max_num_tokens in the LlmMetadata
  if (auto metadata_status = resources.GetLlmMetadata(); metadata_status.ok()) {
    const proto::LlmMetadata* metadata = *metadata_status;
    if (metadata && metadata->max_num_tokens() > 0) {
      ans = metadata->max_num_tokens();
    }
  }

  // (2) If not present fall back to iterate through all KV cache input buffers
  // of the text_decoder_model and get the maximum number.
  if (ans <= 0) {
    // We need to go through all KV cache layers because in sliding window
    // attention models various layers will have a smaller (ringbuffer) cache,
    // and instead we need to find the true global KV cache.
    // Once the "Executor metadata" design is implemented the information can
    // instead be taken from there.
    LITERT_ASSIGN_OR_RETURN(const int prefill_size,
                            DetectPrefillSize(text_decoder_model));
    LITERT_ASSIGN_OR_RETURN(const std::vector<int> context_sizes,
                            DetectSupportedContextSizes(text_decoder_model));
    const int ctx_size = context_sizes.empty() ? 0 : context_sizes.back();
    const ResolvedPrefillSignatures prefill_sigs =
        BuildResolvedPrefillSignatures(prefill_size, ctx_size);
    LITERT_ASSIGN_OR_RETURN(
        SimpleSignature prefill_signature,
        text_decoder_model.FindSignature(prefill_sigs.prefill));
    for (auto input_name : prefill_signature.InputNames()) {
      if (absl::StartsWith(input_name, kv_cache_k_root_name) ||
          absl::StartsWith(input_name, kv_cache_v_root_name) ||
          absl::StartsWith(input_name, kv_cache_c_root_name)) {
        LITERT_ASSIGN_OR_RETURN(const litert::SimpleTensor& tensor,
                                prefill_signature.InputTensor(input_name));
        LITERT_ASSIGN_OR_RETURN(::litert::RankedTensorType type,
                                tensor.RankedTensorType());
        for (auto dim : type.Layout().Dimensions()) {
          ans = std::max(ans, dim);
        }
      }
    }
  }

  // (3) Check the passed in executor setting max num tokens field.
  int settings_max_num_tokens = executor_settings.GetMaxNumTokens();
  if (settings_max_num_tokens > 0) {
    if (ans > 0) {
      if (settings_max_num_tokens > ans) {
        ABSL_LOG(WARNING) << "Passed in max_num_tokens ("
                          << settings_max_num_tokens
                          << ") is larger than what the model supports (" << ans
                          << "). Using model limit.";
      } else {
        ans = settings_max_num_tokens;
      }
    } else {
      ans = settings_max_num_tokens;
    }
  }

  if (ans <= 0) {
    return absl::InternalError("Failed to determine max sequence length.");
  }

  return ans;
}

absl::StatusOr<int> LlmLiteRtNpuCompiledModelExecutor::DetermineSequenceLength(
    const LlmExecutorSettings& executor_settings, ModelResources& resources,
    const litert::Model& text_decoder_model) {
  if (NpuDynamismHelper::HasDynamicKVCache(text_decoder_model)) {
    const int requested_tokens = executor_settings.GetMaxNumTokens();
    std::optional<int> model_max_limit =
        DetermineMaxSequenceLengthDynamicModel(resources);

    if (requested_tokens <= 0) {
      if (!model_max_limit.has_value()) {
        return absl::InvalidArgumentError(
            "Dynamic KV cache models require max_num_tokens to be specified in "
            "executor settings (or LlmMetadata.max_num_tokens in the model) to "
            "determine the maximum context size.");
      }
      ABSL_LOG(INFO) << "max_num_tokens not specified for dynamic KV cache "
                        "model; using model limit ("
                     << *model_max_limit << ").";
      return *model_max_limit;
    }

    if (model_max_limit.has_value() && requested_tokens > *model_max_limit) {
      ABSL_LOG(WARNING) << "Passed in max_num_tokens (" << requested_tokens
                        << ") is larger than what the dynamic model supports ("
                        << *model_max_limit << "). Using model limit.";
      return *model_max_limit;
    }

    return requested_tokens;
  }

  return DetermineMaxSequenceLengthStaticModel(executor_settings, resources,
                                               text_decoder_model);
}

// static
absl::StatusOr<LlmLiteRtNpuCompiledModelExecutor::BuiltContextGroup>
LlmLiteRtNpuCompiledModelExecutor::BuildContextGroup(
    Environment& env, const litert::Model* text_decoder_model,
    CompiledModel& text_decoder_compiled_model,
    const ResolvedPrefillSignatures& prefill_signatures,
    absl::string_view decode_signature, absl::string_view verify_signature,
    int context_size,
    absl::flat_hash_map<absl::string_view, TensorBuffer> input_kv_cache_buffers,
    absl::flat_hash_map<absl::string_view, HWQuantParams>& kv_quant_params,
    int64_t kv_cache_init_value, std::optional<int> requested_context_size,
    const proto::ExecutorMetadata* executor_metadata) {
  absl::flat_hash_map<absl::string_view, TensorBuffer> prefill_in;
  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_in;
  absl::flat_hash_map<absl::string_view, TensorBuffer> verify_in;
  absl::flat_hash_map<absl::string_view, TensorBuffer> prefill_out_slices;
  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_out_slices;
  absl::flat_hash_map<absl::string_view, TensorBuffer> verify_out_slices;

  LITERT_ASSIGN_OR_RETURN(
      const int resolved_context_size,
      AllocateTextDecoderBuffers(
          env, text_decoder_model, text_decoder_compiled_model,
          prefill_signatures, decode_signature, verify_signature, prefill_in,
          decode_in, verify_in, input_kv_cache_buffers, prefill_out_slices,
          decode_out_slices, verify_out_slices, kv_quant_params,
          kv_cache_init_value, requested_context_size));

  LITERT_ASSIGN_OR_RETURN(
      auto inference_context,
      CreateTextDecoderInferenceContext(
          env, text_decoder_compiled_model, prefill_signatures,
          decode_signature, verify_signature, input_kv_cache_buffers,
          prefill_out_slices, decode_out_slices, verify_out_slices, prefill_in,
          decode_in, verify_in));

  BuiltContextGroup built;
  built.group.context_size = context_size;
  built.group.prefill_signatures = prefill_signatures;
  built.group.decode_signature = std::string(decode_signature);
  built.group.verify_signature = std::string(verify_signature);
  built.group.input_kv_cache_buffers = std::move(input_kv_cache_buffers);
  built.group.text_decoder_inference_context = std::move(inference_context);
  built.resolved_context_size = resolved_context_size;

  // Resolve the layout against the buffers this group actually owns. For
  // dynamic models the hardware buckets the request, so `resolved_context_size`
  // (not the requested size) is the real cache length; static models report 0
  // here and use their nominal `context_size`.
  const int layout_cache_length =
      resolved_context_size > 0 ? resolved_context_size : context_size;
  built.group.layout = NpuGraphLayout::Resolve(
      prefill_signatures.size, layout_cache_length,
      built.group.input_kv_cache_buffers, executor_metadata);
  return built;
}

// static
absl::StatusOr<std::vector<NpuContextGroup>>
LlmLiteRtNpuCompiledModelExecutor::CreateStaticContextGroups(
    Environment& env, const litert::Model* text_decoder_model,
    CompiledModel& text_decoder_compiled_model,
    const std::vector<int>& sorted_supported_context_sizes, int prefill_size,
    absl::flat_hash_map<absl::string_view, HWQuantParams>& kv_quant_params,
    int64_t kv_cache_init_value,
    const proto::ExecutorMetadata* executor_metadata) {
  RET_CHECK(!sorted_supported_context_sizes.empty());
  const bool multi_context = sorted_supported_context_sizes.size() > 1;
  auto decode_signature_for = [&](int context_size) {
    return multi_context ? absl::StrCat("decode_cache_", context_size)
                         : std::string(kDecodeSignature);
  };
  auto verify_signature_for = [&](int context_size) {
    return multi_context ? absl::StrCat("verify_cache_", context_size)
                         : std::string(TextDecoderSignatures::kVerify);
  };

  std::vector<NpuContextGroup> context_groups(
      sorted_supported_context_sizes.size());

  // =========================================================================
  // Phase 1: Allocate Largest Context Group (Owns All Master Hardware Buffers)
  // =========================================================================
  const int largest_group_idx = sorted_supported_context_sizes.size() - 1;
  const int max_context_size = sorted_supported_context_sizes.back();
  {
    const std::string decode_sig = decode_signature_for(max_context_size);
    const std::string verify_sig = verify_signature_for(max_context_size);
    LITERT_ASSIGN_OR_RETURN(
        BuiltContextGroup built,
        BuildContextGroup(
            env, text_decoder_model, text_decoder_compiled_model,
            BuildResolvedPrefillSignatures(prefill_size, max_context_size),
            decode_sig, verify_sig, max_context_size,
            /*input_kv_cache_buffers=*/{}, kv_quant_params, kv_cache_init_value,
            /*requested_context_size=*/std::nullopt, executor_metadata));
    context_groups[largest_group_idx] = std::move(built.group);
  }

  // =========================================================================
  // Phase 2: Create Aliased Context Groups for Smaller Context Sizes
  // =========================================================================
  const auto& master_kv_buffers =
      context_groups[largest_group_idx].input_kv_cache_buffers;

  for (size_t i = 0; i + 1 < sorted_supported_context_sizes.size(); ++i) {
    const int ctx_size = sorted_supported_context_sizes[i];
    const std::string decode_sig = decode_signature_for(ctx_size);
    const std::string verify_sig = verify_signature_for(ctx_size);

    LITERT_ASSIGN_OR_RETURN(auto decode_signature,
                            text_decoder_model->FindSignature(decode_sig));

    // Alias all KV cache tensors from the master buffers.
    absl::flat_hash_map<absl::string_view, TensorBuffer> aliased_kv_buffers;
    for (const auto& [name, master_buf] : master_kv_buffers) {
      auto input_tensor = decode_signature.InputTensor(name);
      if (!input_tensor.HasValue()) {
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(auto target_type,
                              input_tensor->RankedTensorType());
      LITERT_ASSIGN_OR_RETURN(auto alias_buf,
                              CreateAliasBuffer(env, master_buf, target_type));
      aliased_kv_buffers.insert_or_assign(name, std::move(alias_buf));
    }

    LITERT_ASSIGN_OR_RETURN(
        BuiltContextGroup built,
        BuildContextGroup(
            env, text_decoder_model, text_decoder_compiled_model,
            BuildResolvedPrefillSignatures(prefill_size, ctx_size), decode_sig,
            verify_sig, ctx_size, std::move(aliased_kv_buffers),
            kv_quant_params, kv_cache_init_value,
            /*requested_context_size=*/std::nullopt, executor_metadata));
    context_groups[i] = std::move(built.group);
  }

  return context_groups;
}

// static
absl::StatusOr<LlmLiteRtNpuCompiledModelExecutor::BuiltContextGroup>
LlmLiteRtNpuCompiledModelExecutor::CreateDynamicContextGroup(
    Environment& env, const litert::Model* text_decoder_model,
    CompiledModel& text_decoder_compiled_model, int prefill_size,
    absl::flat_hash_map<absl::string_view, HWQuantParams>& kv_quant_params,
    int64_t kv_cache_init_value, int requested_context_size,
    const proto::ExecutorMetadata* executor_metadata) {
  RET_CHECK_GT(requested_context_size, 0);
  // Dynamic models expose a single set of signatures without a context-size
  // suffix (hence `context_size` 0 for signature resolution); the KV cache size
  // is selected by resizing the signatures' dynamic inputs.
  //
  // Note on local (sliding-window) layers: when no ExecutorMetadata is
  // available, `NpuGraphLayout::Resolve` classifies a KV cache buffer as local
  // only if it is physically smaller than the global cache length. That is a
  // statement about the allocation, not about the attention pattern: a layer
  // can use a local mask to restrict what it attends to while still being
  // allocated at full context length. The dynamic (fabric) models we currently
  // run allocate every layer at the same size, so no buffer is classified as
  // local and every buffer grows together on resize.
  // TODO: Add coverage for a dynamic model that has physically smaller local
  // layers, where a resize grows only a subset of the KV cache buffers.
  return BuildContextGroup(
      env, text_decoder_model, text_decoder_compiled_model,
      BuildResolvedPrefillSignatures(prefill_size, /*context_size=*/0),
      kDecodeSignature, TextDecoderSignatures::kVerify, /*context_size=*/0,
      /*input_kv_cache_buffers=*/{}, kv_quant_params, kv_cache_init_value,
      requested_context_size, executor_metadata);
}

// static
absl::Status LlmLiteRtNpuCompiledModelExecutor::ResizeAuxiliaryMaskInputs(
    CompiledModel& npu_auxiliary_compiled_model, const NpuContextGroup& group,
    int context_size) {
  LITERT_RETURN_IF_ERROR(NpuDynamismHelper::ResizeDynamicMaskInputs(
      npu_auxiliary_compiled_model, group.prefill_signatures.mask,
      context_size));
  LITERT_RETURN_IF_ERROR(NpuDynamismHelper::ResizeDynamicMaskInputs(
      npu_auxiliary_compiled_model, group.decode_aux_signatures.mask,
      context_size));
  if (!group.verify_aux_signatures.mask.empty() &&
      npu_auxiliary_compiled_model.FindSignature(
          group.verify_aux_signatures.mask)) {
    LITERT_RETURN_IF_ERROR(NpuDynamismHelper::ResizeDynamicMaskInputs(
        npu_auxiliary_compiled_model, group.verify_aux_signatures.mask,
        context_size));
  }
  return absl::OkStatus();
}

// static
absl::StatusOr<std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor>>
LlmLiteRtNpuCompiledModelExecutor::Create(
    const LlmExecutorSettings& executor_settings, ModelResources& resources,
    Environment& env) {
  LlmExecutorSettings mutable_settings = executor_settings;

  auto executor_metadata_status = resources.GetExecutorMetadata();
  if (executor_metadata_status.ok() && *executor_metadata_status != nullptr) {
    const auto* executor_metadata = *executor_metadata_status;
    if (executor_metadata->has_llm_npu_executor_metadata()) {
      // Failing to apply model metadata is not fatal: fall back to the user
      // settings / runtime defaults, as before NPU metadata existed.
      if (absl::Status status = mutable_settings.ResolveNpuSettings(
              executor_metadata->llm_npu_executor_metadata());
          !status.ok()) {
        ABSL_LOG(WARNING) << "Ignoring NPU executor metadata: " << status;
      }
    }
  }

  bool enable_npu_debug_logging = false;
  auto npu_config_status = mutable_settings.GetBackendConfig<NpuConfig>();
  if (npu_config_status.ok()) {
    enable_npu_debug_logging = npu_config_status->enable_npu_debug_logging;
    ABSL_LOG_IF(INFO, enable_npu_debug_logging)
        << "Resolved NPU Settings:\n"
        << "  enable_neon_for_npu_greedy_sampling: "
        << npu_config_status->enable_neon_for_npu_greedy_sampling.value_or(
               false)
        << "\n"
        << "  use_hw_masking_for_npu: "
        << npu_config_status->use_hw_masking_for_npu.value_or(false) << "\n"
        << "  use_hw_cache_update_for_npu: "
        << npu_config_status->use_hw_cache_update_for_npu.value_or(false)
        << "\n"
        << "  use_hw_ple_for_npu: "
        << npu_config_status->use_hw_ple_for_npu.value_or(false) << "\n"
        << "  enable_npu_non_greedy_sampling: "
        << npu_config_status->enable_npu_non_greedy_sampling.value_or(false);
  }

  const proto::LlmMetadata* llm_metadata = nullptr;
  if (auto metadata_status = resources.GetLlmMetadata(); metadata_status.ok()) {
    llm_metadata = *metadata_status;
  }
  if (llm_metadata && llm_metadata->has_llm_model_type()) {
    ABSL_LOG_IF(INFO, enable_npu_debug_logging)
        << "Detected LLM model type case: "
        << llm_metadata->llm_model_type().model_type_case();
  } else {
    ABSL_LOG_IF(INFO, enable_npu_debug_logging)
        << "No LlmModelType found in LlmMetadata.";
  }

  LITERT_ASSIGN_OR_RETURN(
      const litert::Model* text_decoder_model,
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE));

  LITERT_ASSIGN_OR_RETURN(int max_sequence_length,
                          DetermineSequenceLength(mutable_settings, resources,
                                                  *text_decoder_model));

  // `DetermineMaxSequenceLength` resolves the effective limit by taking the
  // minimum of the user-requested limit (if > 0) and the model-supported limit.
  // If they differ (e.g. user limit is 0 or larger than what the model
  // supports), we override the settings. If the user requested a smaller limit,
  // it is respected and not overridden.
  if (mutable_settings.GetMaxNumTokens() != max_sequence_length) {
    ABSL_LOG(WARNING) << "Overriding executor settings max_num_tokens ("
                      << mutable_settings.GetMaxNumTokens()
                      << ") with NPU model max sequence length: ("
                      << max_sequence_length << ")";
    mutable_settings.SetMaxNumTokens(max_sequence_length);
  }

  // Detect supported context sizes.
  LITERT_ASSIGN_OR_RETURN(std::vector<int> sorted_supported_context_sizes,
                          DetectSupportedContextSizes(*text_decoder_model));
  if (sorted_supported_context_sizes.empty()) {
    sorted_supported_context_sizes = {0};
  }

  // Initialize logits quantization parameters using the primary 'decode'
  // signature.
  LogitsQuantizationParams quantization_params = {.scale = 1.0f,
                                                  .zero_point = 0};
  const std::string default_decode_sig =
      sorted_supported_context_sizes.size() > 1
          ? absl::StrCat("decode_cache_",
                         sorted_supported_context_sizes.front())
          : std::string(kDecodeSignature);
  LITERT_ASSIGN_OR_RETURN(
      auto decode_signature,
      text_decoder_model->FindSignature(default_decode_sig));
  LITERT_ASSIGN_OR_RETURN(auto logits_tensor,
                          decode_signature.OutputTensor(
                              TextDecoderSignatures::kDecodeLogitsOutput));
  if (logits_tensor.HasQuantization()) {
    auto q_params = logits_tensor.PerTensorQuantization();
    quantization_params.scale = q_params.scale;
    quantization_params.zero_point = static_cast<int32_t>(q_params.zero_point);
    ABSL_LOG_IF(INFO, enable_npu_debug_logging)
        << "Logits quantization params from '" << default_decode_sig
        << "' signature: scale=" << quantization_params.scale
        << " zero_point=" << quantization_params.zero_point;
  } else {
    ABSL_LOG_IF(WARNING, enable_npu_debug_logging)
        << "No quantization for logits in '" << default_decode_sig
        << "' signature (using default scale= " << quantization_params.scale
        << ", zero_point= " << quantization_params.zero_point << ").";
  }

  // Detect the prefill length the model was compiled with (e.g. 128 or 256) and
  // resolve all prefill-family signature names from it.
  LITERT_ASSIGN_OR_RETURN(const int prefill_size,
                          DetectPrefillSize(*text_decoder_model));
  const int max_context_size = sorted_supported_context_sizes.back();
  const ResolvedPrefillSignatures max_prefill_signatures =
      BuildResolvedPrefillSignatures(prefill_size, max_context_size);
  ABSL_LOG(INFO) << "Detected NPU prefill size: " << prefill_size
                 << " (signature \"" << max_prefill_signatures.prefill
                 << "\").";

  // For the lack of a better way to identify the model variants, we use the
  // presence of per-layer embeddings as the signal for Gemma3n.
  LITERT_ASSIGN_OR_RETURN(
      const bool has_per_layer_embeddings,
      HasPerLayerEmbedder(*text_decoder_model, max_prefill_signatures.prefill));

  const bool is_dynamic_model =
      NpuDynamismHelper::HasDynamicKVCache(*text_decoder_model);

  int64_t kv_cache_init_value = GetKvCacheInitValue(resources);
  // If the model is fully AOT compiled for NPU, NPU accelerator is used
  // automatically.
  LITERT_ASSIGN_OR_RETURN(
      auto options, CreateLiteRtNpuOptions(mutable_settings, is_dynamic_model));
  LITERT_ASSIGN_OR_RETURN(
      CompiledModel text_decoder_compiled_model,
      CompiledModel::Create(env, text_decoder_model->Get(), options));

  absl::flat_hash_map<absl::string_view, HWQuantParams> kv_quant_params;

  // For dynamic models: the number of tokens the KV cache is allocated for.
  // Stays 0 for static models.
  int resolved_context_size = 0;
  const proto::ExecutorMetadata* executor_metadata = nullptr;
  auto executor_metadata_or = resources.GetExecutorMetadata();
  if (executor_metadata_or.ok()) {
    executor_metadata = *executor_metadata_or;
  }

  std::vector<NpuContextGroup> context_groups;

  if (is_dynamic_model) {
    // Dynamic models have a single set of signatures and choose the KV cache
    // size by resizing. Two allocation modes are supported:
    // - Full: allocate the whole logical limit (`max_num_tokens`) at creation
    //   time so that all allocation cost is paid during initialization.
    // - Deferred: allocate only the configured initial size (see
    //   GetDynamicKvCacheInitialSize) now and grow on demand once the actual
    //   prefill/decode length is known (see GrowDynamicKVCache).
    const int logical_max_tokens = mutable_settings.GetMaxNumTokens();
    // The initial capacity must at least hold one (padded) prefill chunk.
    const int configured_initial_size = GetDynamicKvCacheInitialSize();
    const int initial_size =
        configured_initial_size > 0
            ? std::max(configured_initial_size, prefill_size)
            : 0;
    const bool deferred_allocation =
        initial_size > 0 && initial_size < logical_max_tokens;
    const int requested_context_size =
        deferred_allocation ? initial_size : logical_max_tokens;

    LITERT_ASSIGN_OR_RETURN(
        BuiltContextGroup built,
        CreateDynamicContextGroup(env, text_decoder_model,
                                  text_decoder_compiled_model, prefill_size,
                                  kv_quant_params, kv_cache_init_value,
                                  requested_context_size, executor_metadata));
    resolved_context_size = built.resolved_context_size;
    context_groups.push_back(std::move(built.group));

    if (deferred_allocation) {
      ABSL_LOG(INFO) << "Dynamic KV cache: deferred allocation. Allocated "
                     << resolved_context_size
                     << " tokens (requested: " << requested_context_size
                     << ") of logical max_num_tokens " << logical_max_tokens
                     << "; the KV cache grows on demand during prefill/decode.";
    } else if (resolved_context_size != requested_context_size) {
      // Fully allocated up front: the bucketed hardware size becomes the
      // effective limit.
      ABSL_LOG(INFO) << "Dynamic KV cache resized to bucket size: "
                     << resolved_context_size
                     << " (requested: " << requested_context_size << ").";
      mutable_settings.SetMaxNumTokens(resolved_context_size);
    }
  } else {
    LITERT_ASSIGN_OR_RETURN(
        context_groups,
        CreateStaticContextGroups(
            env, text_decoder_model, text_decoder_compiled_model,
            sorted_supported_context_sizes, prefill_size, kv_quant_params,
            kv_cache_init_value, executor_metadata));
  }

  LITERT_RETURN_IF_ERROR(ApplyLegacyKvCacheWorkarounds(
      text_decoder_compiled_model, context_groups[0].prefill_signatures.prefill,
      llm_metadata, sorted_supported_context_sizes, has_per_layer_embeddings,
      kv_cache_init_value, enable_npu_debug_logging,
      context_groups[0].text_decoder_inference_context));

  LITERT_ASSIGN_OR_RETURN(
      auto npu_auxiliary_lrt_model,
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_AUX));

  MaskUpdateMethod mask_update_method = MaskUpdateMethod::kModel;
  // Models with a ringbuffer must use the handwritten KV cache update path
  // because they do not use dynamic_update_slice and reuse the same KV cache
  // buffers on model input and output.
  KVCacheUpdateMethod cache_update_method =
      context_groups[0].layout.uses_ringbuffer ? KVCacheUpdateMethod::kWH
                                               : KVCacheUpdateMethod::kModel;
  if (npu_config_status.ok()) {
    if (npu_config_status->use_hw_masking_for_npu.value_or(false)) {
      mask_update_method = MaskUpdateMethod::kWH;
    }
    if (context_groups[0].layout.uses_ringbuffer) {
      if (npu_config_status->use_hw_cache_update_for_npu.has_value() &&
          !*npu_config_status->use_hw_cache_update_for_npu) {
        ABSL_LOG(WARNING)
            << "Overriding use_hw_cache_update_for_npu=false to true because "
               "models with a ringbuffer require handwritten KV cache updates.";
      }
      cache_update_method = KVCacheUpdateMethod::kWH;
    } else if (npu_config_status->use_hw_cache_update_for_npu.value_or(false)) {
      cache_update_method = KVCacheUpdateMethod::kWH;
    }
  }

  // Resolve auxiliary signatures and snapshot signature metadata BEFORE
  // creating the compiled model: when JIT-compiling with a compiler plugin and
  // selected signatures, LiteRT prunes unselected signatures from
  // `*npu_auxiliary_lrt_model` in place (`PruneModelToSignatures`).
  for (auto& group : context_groups) {
    group.decode_aux_signatures = BuildResolvedDecodeAuxiliarySignatures(
        *npu_auxiliary_lrt_model, group.context_size);
    group.verify_aux_signatures = BuildResolvedVerifyAuxiliarySignatures(
        *npu_auxiliary_lrt_model, group.context_size);
  }

  LITERT_ASSIGN_OR_RETURN(
      const AuxSignatureMetadataMap aux_signature_metadata,
      SnapshotAuxSignatureMetadata(*npu_auxiliary_lrt_model));

  std::vector<std::string> selected_aux_signatures;
  if (mask_update_method == MaskUpdateMethod::kWH ||
      cache_update_method == KVCacheUpdateMethod::kWH) {
    LITERT_ASSIGN_OR_RETURN(auto all_keys,
                            npu_auxiliary_lrt_model->GetSignatureKeys());
    std::vector<absl::string_view> key_views;
    key_views.reserve(all_keys.size());
    for (const auto& k : all_keys) {
      key_views.emplace_back(k.data(), k.size());
    }
    selected_aux_signatures = SelectActiveAuxiliarySignatures(
        key_views, context_groups,
        /*skip_mask_signatures=*/mask_update_method == MaskUpdateMethod::kWH,
        /*skip_cache_update_signatures=*/cache_update_method ==
            KVCacheUpdateMethod::kWH);
  }

  LITERT_ASSIGN_OR_RETURN(
      auto npu_auxiliary_context,
      CreateNpuAuxiliaryContext(env, *npu_auxiliary_lrt_model, mutable_settings,
                                is_dynamic_model, selected_aux_signatures));

  // We create the auxiliary components and start out with the smallest context
  // size.
  const auto& first_prefill_sigs = context_groups[0].prefill_signatures;
  const auto& first_decode_aux_sigs = context_groups[0].decode_aux_signatures;
  const auto& first_verify_aux_sigs = context_groups[0].verify_aux_signatures;
  auto& first_prefill_in =
      context_groups[0].text_decoder_inference_context.prefill_input_buffers;
  auto& first_decode_in =
      context_groups[0].text_decoder_inference_context.decode_input_buffers;
  auto& first_verify_in =
      context_groups[0].text_decoder_inference_context.verify_input_buffers;

  if (is_dynamic_model && mask_update_method != MaskUpdateMethod::kWH) {
    LITERT_RETURN_IF_ERROR(ResizeAuxiliaryMaskInputs(
        npu_auxiliary_context.npu_auxiliary_compiled_model, context_groups[0],
        resolved_context_size));
  }

  LITERT_ASSIGN_OR_RETURN(
      auto main_mask,
      NpuMask::Create(mask_update_method, env,
                      &npu_auxiliary_context.npu_auxiliary_compiled_model,
                      aux_signature_metadata, first_prefill_sigs.mask,
                      first_decode_aux_sigs.mask, first_verify_aux_sigs.mask,
                      first_prefill_in, first_decode_in, first_verify_in,
                      &context_groups[0].layout));

  LITERT_ASSIGN_OR_RETURN(
      auto main_rope,
      NpuRope::Create(&npu_auxiliary_context.npu_auxiliary_compiled_model,
                      first_prefill_sigs.rope, first_decode_aux_sigs.rope,
                      first_verify_aux_sigs.rope, first_prefill_in,
                      first_decode_in, first_verify_in));

  LITERT_ASSIGN_OR_RETURN(
      auto main_cache,
      NpuKVCache::Create(
          cache_update_method, env,
          &npu_auxiliary_context.npu_auxiliary_compiled_model,
          aux_signature_metadata, first_prefill_sigs.cache_update,
          first_decode_aux_sigs.cache_update,
          first_verify_aux_sigs.cache_update,
          context_groups[0].input_kv_cache_buffers,
          context_groups[0]
              .text_decoder_inference_context.prefill_output_buffers,
          context_groups[0]
              .text_decoder_inference_context.decode_output_buffers,
          context_groups[0]
              .text_decoder_inference_context.verify_output_buffers,
          kv_quant_params, &context_groups[0].layout, kv_cache_init_value));

  // Initialize NpuEmbedder (encapsulating all PLE parsing and embedding lookup
  // manager).
  LITERT_ASSIGN_OR_RETURN(
      auto main_embedder,
      NpuEmbedder::Create(env, resources, mutable_settings, first_prefill_sigs,
                          first_prefill_in, first_decode_in, first_verify_in,
                          has_per_layer_embeddings));

  // For now we only support one prefill length in the model.
  SortedPrefillSignatureMap prefill_runner_set;
  prefill_runner_set[first_prefill_sigs.size] = first_prefill_sigs.prefill;

  SpeculativeDecodingType speculative_decoding_type =
      SpeculativeDecodingType::kNone;
  std::optional<DrafterContext> drafter_context = std::nullopt;
  std::optional<DrafterAuxContext> drafter_aux_context = std::nullopt;

  if (mutable_settings.GetEffectiveSpeculativeDecodingMode() !=
      SpeculativeDecodingMode::kOff) {
    auto mtp_drafter_model =
        resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_MTP_DRAFTER);
    auto mtp_aux_model =
        resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_MTP_AUX);

    if (mtp_drafter_model.ok() && mtp_aux_model.ok()) {
      if (!has_per_layer_embeddings) {
        return absl::InvalidArgumentError(
            "Speculative decoding is not supported for model without per layer "
            "embedding.");
      }
      // The drafter follows the text decoder's context groups: it is created
      // for all of them and starts out bound to the same (smallest) one.
      LITERT_ASSIGN_OR_RETURN(
          drafter_context,
          DrafterContext::Create(env, **mtp_drafter_model, context_groups,
                                 mutable_settings, is_dynamic_model));
      MaskUpdateMethod mtp_mask_update_method = MaskUpdateMethod::kModel;
      if (npu_config_status.ok() &&
          npu_config_status->use_hw_masking_for_npu.value_or(false)) {
        mtp_mask_update_method = MaskUpdateMethod::kWH;
      }
      LITERT_ASSIGN_OR_RETURN(
          drafter_aux_context,
          DrafterAuxContext::Create(env, **mtp_aux_model, *drafter_context,
                                    context_groups, mtp_mask_update_method));
      speculative_decoding_type = SpeculativeDecodingType::kMTP;

      LITERT_RETURN_IF_ERROR(WarmupDrafterInference(
          *drafter_context, *drafter_aux_context, context_groups));
    }
  }

  LITERT_RETURN_IF_ERROR(WarmupInference(
      text_decoder_compiled_model, context_groups,
      npu_auxiliary_context.npu_auxiliary_compiled_model, main_rope.Context(),
      main_mask.Context(), main_cache.Context(), mask_update_method,
      cache_update_method));

  NpuGraphLayout initial_layout = context_groups[0].layout;
  return absl::WrapUnique(new LlmLiteRtNpuCompiledModelExecutor(
      mutable_settings, env, std::move(npu_auxiliary_context),
      std::move(text_decoder_compiled_model), std::move(context_groups),
      std::move(sorted_supported_context_sizes), std::move(prefill_runner_set),
      first_prefill_sigs, quantization_params, kv_cache_init_value,
      speculative_decoding_type, std::move(drafter_context),
      std::move(drafter_aux_context), std::move(main_embedder),
      std::move(main_rope), std::move(main_mask), std::move(main_cache),
      text_decoder_model, llm_metadata, executor_metadata, is_dynamic_model,
      resolved_context_size, std::move(initial_layout)));
}

absl::Status LlmLiteRtNpuCompiledModelExecutor::ClearKVCache(
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>& buffers)
    const {
  return ClearKVCacheBuffers(buffers, kv_cache_init_value_);
}

}  // namespace litert::lm
