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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_LLM_LITERT_NPU_COMPILED_MODEL_EXECUTOR_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_LLM_LITERT_NPU_COMPILED_MODEL_EXECUTOR_UTILS_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/log/log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_expected.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {

// Holds the latency breakdown stats for the executor.
// TODO: b/405424188 - Use 'litert::lm::BenchmarkInfo' instead.
struct LatencyStats {
  // Prefill latency stats.
  uint64_t prefill_e2e_latency_us = 0;
  int prefill_num_tokens = 0;
  uint64_t prefill_prepare_input_latency_us = 0;
  uint64_t prefill_embedder_inference_latency_us = 0;
  uint64_t prefill_embedder_per_layer_inference_latency_us = 0;
  uint64_t prefill_mask_inference_latency_us = 0;
  uint64_t prefill_rope_inference_latency_us = 0;
  uint64_t prefill_llm_inference_latency_us = 0;
  uint64_t prefill_cache_update_inference_latency_us = 0;

  // Decode latency stats.
  uint64_t decode_e2e_latency_us = 0;
  int decode_num_tokens = 0;
  uint64_t decode_prepare_input_latency_us = 0;
  uint64_t decode_embedder_inference_latency_us = 0;
  uint64_t decode_embedder_per_layer_inference_latency_us = 0;
  uint64_t decode_mask_inference_latency_us = 0;
  uint64_t decode_rope_inference_latency_us = 0;
  uint64_t decode_llm_inference_latency_us = 0;
  uint64_t decode_drafter_inference_latency_us = 0;
  uint64_t decode_cache_update_inference_latency_us = 0;
  uint64_t decode_sampling_latency_us = 0;
  uint64_t decode_mtp_rejection_sampling_latency_us = 0;
  uint64_t decode_mtp_activation_copy_latency_us = 0;
  uint64_t decode_token_queue_latency_us = 0;

  // MTP / Speculative Decoding latency stats.
  int mtp_num_draft_tokens = 0;
  int mtp_num_accepted_tokens = 0;
};

std::ostream& operator<<(std::ostream& os, const LatencyStats& stats);

// The prefill family of signature names resolved for the prefill length the
// model was compiled with (e.g. 128 or 256) and optional context size (e.g.
// 640).
struct ResolvedPrefillSignatures {
  int size = 0;
  int context_size = 0;
  std::string prefill;
  std::string embedder;
  std::string embedder_per_layer;
  std::string mask;
  std::string rope;
  std::string cache_update;
};

// Signature names for the Text Decoder signatures.
struct TextDecoderSignatures {
  static constexpr absl::string_view kDecode = "decode";
  static constexpr absl::string_view kVerify = "verify";
  static constexpr absl::string_view kInputEmbeddings = "embeddings";
  static constexpr absl::string_view kDecodeLogitsOutput = "logits";
  static constexpr absl::string_view kVerifyLogitsOutput = "logits";
  static constexpr absl::string_view kLastLayerActivationsOutput =
      "activations";
};
using LlmSignatures = TextDecoderSignatures;

// Signature names for MTP speculative decoding signatures.
//
// Multi-context models follow the same convention as the text decoder: the
// drafter (`kMtpDrafter`) and its attention mask builder (`kMtpMask`) exist
// once per supported context size with a "_cache_<N>" suffix, e.g.
// "mtp_drafter_cache_640" / "mask_cache_640", while the context independent
// RoPE builder (`kMtpRope`) exists once. See `ResolveMtpDrafterSignature` and
// `ResolveMtpMaskSignature`.
struct MtpSignatures {
  static constexpr absl::string_view kMtpDrafter = "mtp_drafter";
  static constexpr absl::string_view kMtpRope = "rope";
  static constexpr absl::string_view kMtpMask = "mask";
  static constexpr absl::string_view kInputActivations = "activations";
  static constexpr absl::string_view kInputPos = "input_pos";
  static constexpr absl::string_view kInputTokens = "input_tokens";
  static constexpr absl::string_view kInputTimeStep = "time_step";
  static constexpr absl::string_view kOutputLogits = "logits";
  static constexpr absl::string_view kOutputActivations =
      "projected_activations";
  // Optional centroid (masked-embedding) drafter head: the drafter outputs
  // centroid logits and its last hidden state instead of `kOutputLogits`, and
  // the `kDrafterScan` signature of the MTP auxiliary model takes those
  // outputs (bound by name) and returns `kOutputDraftTokenId`.
  static constexpr absl::string_view kDrafterScan = "drafter_scan";
  static constexpr absl::string_view kOutputDraftTokenId = "draft_token_id";
};

// Returns the drafter signature to use for a text decoder context group of
// `context_size`: "mtp_drafter_cache_<context_size>" when the drafter model
// provides per-context signatures, otherwise the single-context "mtp_drafter".
std::string ResolveMtpDrafterSignature(const litert::Model& mtp_drafter_model,
                                       int context_size);

// Returns the drafter attention mask signature of the MTP auxiliary model to
// use for a text decoder context group of `context_size`:
// "mask_cache_<context_size>" when present, otherwise the single-context
// "mask".
std::string ResolveMtpMaskSignature(const litert::Model& mtp_aux_model,
                                    int context_size);

// Returns the InvalidArgument error for `model_description` (e.g. "MTP drafter
// model") lacking `resolved_signature`, the result of
// `ResolveMtpDrafterSignature` / `ResolveMtpMaskSignature` for
// `base_signature` and `context_size`. Names both candidates when the
// per-context "<base>_cache_<context_size>" signature was looked up as well.
absl::Status MissingContextSignatureError(absl::string_view model_description,
                                          absl::string_view base_signature,
                                          absl::string_view resolved_signature,
                                          int context_size);

// Returns true when a tensor buffer of `buffer_type` can be bound to a
// signature tensor of `signature_type`: same element type and rank, and equal
// sizes in every dimension that is static in `signature_type`. Dynamic
// signature dimensions (negative sizes) accept any size, as the compiled model
// resizes them on run.
bool IsCompatibleTensorType(const ::litert::RankedTensorType& signature_type,
                            const ::litert::RankedTensorType& buffer_type);

// On Windows, `ERROR` is defined as a macro, which can cause issues if it is
// expanded prematurely where the literal token `ERROR` is expected.
//
// To work around this, we use token concatenation (`##`) to construct the
// underlying macro name. Because `severity` is pasted (##), it is NOT expanded
// to its macro value first. For example, `NPU_EXECUTOR_LOG(ERROR)` simply
// pastes `NPU_EXECUTOR_LOG_` and `ERROR` to form `NPU_EXECUTOR_LOG_ERROR`,
// which then safely expands to `ABSL_LOG_IF(ERROR, ...)`.
#define NPU_EXECUTOR_LOG_INFO \
  ABSL_LOG_IF(INFO, npu_config_.enable_npu_debug_logging)
#define NPU_EXECUTOR_LOG_ERROR \
  ABSL_LOG_IF(ERROR, npu_config_.enable_npu_debug_logging)
#define NPU_EXECUTOR_LOG_WARNING \
  ABSL_LOG_IF(WARNING, npu_config_.enable_npu_debug_logging)
#define NPU_EXECUTOR_LOG(severity) NPU_EXECUTOR_LOG_##severity

inline constexpr int kInvalidTokenId = -1;

inline constexpr absl::string_view kPrefillSignatureBase = "prefill";
inline constexpr absl::string_view kPrefillEmbedderBase = "prefill_embedder";
inline constexpr absl::string_view kPrefillEmbedderPerLayerBase =
    "prefill_per_layer_embedder";
inline constexpr absl::string_view kPrefillMaskBase = "prefill_mask";
inline constexpr absl::string_view kPrefillRopeBase = "prefill_rope";
inline constexpr absl::string_view kPrefillCacheUpdateBase =
    "prefill_cache_update";
inline constexpr char kDecodeSignature[] = "decode";
inline constexpr absl::string_view kDecodeMaskBase = "decode_mask";
inline constexpr absl::string_view kDecodeRopeBase = "decode_rope";
inline constexpr absl::string_view kDecodeCacheUpdateBase =
    "decode_cache_update";
inline constexpr absl::string_view kVerifyMaskBase = "verify_mask";
inline constexpr absl::string_view kVerifyRopeBase = "verify_rope";
inline constexpr absl::string_view kVerifyCacheUpdateBase =
    "verify_cache_update";

inline constexpr absl::string_view kKvCacheKRootName = "kv_cache_k_";
inline constexpr absl::string_view kKvCacheVRootName = "kv_cache_v_";
inline constexpr absl::string_view kKvCacheCRootName = "kv_cache_c_";

inline constexpr absl::string_view kKvCacheSliceKRootName = "kv_slice_k_";
inline constexpr absl::string_view kKvCacheSliceVRootName = "kv_slice_v_";
inline constexpr absl::string_view kKvCacheSliceCRootName = "kv_slice_c_";

bool IsNpuSyncWorkaroundEnabled();

// Fills a TensorBuffer with a specific uint16 value across all supported types.
absl::Status Fill(::litert::TensorBuffer& tensor_buffer, uint16_t value);

// Copies raw bytes from the tensor buffer.
absl::StatusOr<std::vector<uint8_t>> CopyRawBytesFromTensorBuffer(
    const ::litert::TensorBuffer& buffer);

// Layout parameters of the NPU text decoder graph, resolved from executor
// metadata or tensor heuristics.
struct NpuGraphLayout {
  // Stores metadata describing a KV cache buffer (e.g. sequence axis,
  // ringbuffer capacity).
  struct KVCacheBuffer {
    int sequence_axis = -1;
    bool is_local = false;
    int min_sequence_length = 0;
    int max_sequence_length = 0;
  };

  int prefill_chunk_size = 0;
  int global_cache_length = 0;
  std::optional<int> local_cache_length = std::nullopt;
  int sliding_window_size = 512;
  bool uses_ringbuffer = false;
  // Attention mask types of the global and local (sliding window) attention
  // layers, read from ExecutorMetadata.attention_mask_settings. E.g. Gemma4
  // 12B uses a causal global mask and a vision-bidirectional local mask.
  proto::AttentionMaskType global_mask_type = proto::ATTENTION_MASK_TYPE_CAUSAL;
  proto::AttentionMaskType local_mask_type = proto::ATTENTION_MASK_TYPE_CAUSAL;
  absl::flat_hash_map<std::string, KVCacheBuffer> kv_cache_buffers;

  // Resolves the graph layout giving preference to ExecutorMetadata when
  // present and falling back to LlmMetadata / tensor shapes.
  static NpuGraphLayout Resolve(
      int prefill_chunk_size, int global_cache_length,
      const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          input_kv_cache_buffers,
      const proto::ExecutorMetadata* executor_metadata = nullptr);
};

// Extracts KV cache buffer info from executor metadata, falling back to
// tensor shape heuristics for any buffers missing metadata.
absl::flat_hash_map<std::string, NpuGraphLayout::KVCacheBuffer>
ExtractKVCacheBufferInfoMap(
    const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        input_kv_cache_buffers,
    int global_cache_length, const proto::ExecutorMetadata* executor_metadata);

// Detect if the model uses ringbuffer KV caches.
// If executor_metadata is provided and contains state buffers, it checks
// whether any buffer is TYPE_LOCAL_KEY_CACHE or TYPE_LOCAL_VALUE_CACHE.
// Otherwise, it falls back to checking if there are different KV cache sizes
// across layers (mixed local/global attention).
bool DetectUsesRingbuffer(
    const absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
        input_kv_cache_buffers,
    const proto::ExecutorMetadata* executor_metadata = nullptr);

// Builds a prefill signature name from its base and the prefill length, e.g.
// PrefillSig("prefill_mask", 256) -> "prefill_mask_256".
std::string PrefillSig(absl::string_view base, int prefill_size);

// Detects the prefill length the transformer model was compiled with by
// scanning its signatures for the bare LLM prefill signature named
// "prefill_<N>" (excluding the prefill_mask/rope/embedder/cache_update family),
// and returns <N>.
absl::StatusOr<int> DetectPrefillSize(const litert::Model& transformer_model);

// Detects all supported context sizes by scanning transformer signatures for
// "_cache_<N>" pattern. Returns sorted vector of context sizes in ascending
// order. Returns empty vector if no dynamic context sizes are found.
absl::StatusOr<std::vector<int>> DetectSupportedContextSizes(
    const litert::Model& transformer_model);

// Builds the prefill family of signature names for a given prefill length and
// optional context length.
ResolvedPrefillSignatures BuildResolvedPrefillSignatures(int prefill_size,
                                                         int context_size = 0);

// Returns whether the prefill chunk boundaries affect the attention of a model
// with `layout`: with a vision-bidirectional attention mask, an image token
// attends to the later tokens of its image only if they are in the same prefill
// chunk. Causal attention gives the same result for any chunking.
bool NeedsVisionAlignedPrefillChunks(const NpuGraphLayout& layout);

// Plans the prefill work groups, i.e. (prefill signature, number of `ids`)
// pairs in order, so that every run of vision tokens
// (`ExecutorVisionData::kSpecialToken`) in `ids` is processed in a single
// prefill chunk, as vision-bidirectional attention requires. The chunk before
// an image that would otherwise be split ends early instead (and is padded),
// and the image starts a new chunk. Images longer than the largest prefill
// signature are still split.
//
// In practice, models should be exported with a prefill length equal to the
// sliding window (ring buffer) size, e.g. 1024 for Gemma4 12B. Then every image
// that the sliding window attention can attend over as a whole fits in one
// prefill chunk, so the chunking imposes no further restriction: an image
// longer than the sliding window is not attended over as a whole by any
// executor.
//
// A prefill chunk of the NPU executor processes the pending input token of the
// previous prefill or decode step (`pending_token_id`, if any) followed by all
// but the last of its work group's ids; the last id becomes the next pending
// input token. The plan accounts for this one-token offset, and treats a
// pending vision token as part of the image that follows it.
//
// Each work group uses the smallest prefill signature that fits it.
absl::StatusOr<std::vector<std::pair<std::string, int>>>
PlanVisionAlignedPrefillWorkGroups(
    const SortedPrefillSignatureMap& prefill_signature_map,
    absl::Span<const int> ids, std::optional<int> pending_token_id);

// Returns the prefill work groups for `ids`: aligned to images with
// `PlanVisionAlignedPrefillWorkGroups` if the model needs it
// (`NeedsVisionAlignedPrefillChunks`) and `ids` contain vision tokens,
// otherwise `GetOptimizedPrefillWorkGroups`.
absl::StatusOr<std::vector<std::pair<std::string, int>>>
GetNpuPrefillWorkGroups(const SortedPrefillSignatureMap& prefill_signature_map,
                        const NpuGraphLayout& layout, absl::Span<const int> ids,
                        std::optional<int> pending_token_id);

static constexpr absl::string_view kPerLayerEmbedderTensor =
    "per_layer_embeddings";

// Returns true if the transformer model has a per layer embedder input buffer.
litert::Expected<bool> HasPerLayerEmbedder(
    const litert::Model& transformer_model,
    absl::string_view prefill_signature);


// Creates CPU options for LiteRT compiled models.
litert::Expected<litert::Options> CreateLiteRtCpuOptions(
    const LlmExecutorSettings& settings);

// Creates LiteRT options for NPU accelerator.
litert::Expected<litert::Options> CreateLiteRtNpuOptions(
    const LlmExecutorSettings& settings, bool is_dynamic_model = false);

// Formats the first N elements of a span as a comma-separated list inside
// brackets, e.g., "[1, 2, 3, ...]".
template <typename T>
std::string FormatFirstN(absl::Span<const T> span, size_t n = 10) {
  return absl::StrFormat("[%s%s]", absl::StrJoin(span.subspan(0, n), ", "),
                         span.size() > n ? ", ..." : "");
}

// Quantizes a float value to a quantized type T.
template <typename T>
T Quantize(float value, float scale, int32_t zero_point) {
  static_assert(std::is_same_v<T, int16_t> || std::is_same_v<T, int8_t>,
                "Unsupported quantization type.");
  int32_t qval = std::round(value / scale) + zero_point;
  return static_cast<T>(
      std::clamp(qval, static_cast<int32_t>(std::numeric_limits<T>::min()),
                 static_cast<int32_t>(std::numeric_limits<T>::max())));
}
#if defined(__ARM_NEON)
int FindMaxIndexFloatNeon(const float* data, int size);
int FindMaxIndexInt16Neon(const int16_t* data, int size);
int FindMaxIndexInt8Neon(const int8_t* data, int size);
#endif
#if defined(__x86_64__) || defined(_M_X64)
int FindMaxIndexSse2Float(const float* data, int size);
int FindMaxIndexSse2Int16(const int16_t* data, int size);
int FindMaxIndexSse2Int8(const int8_t* data, int size);
#endif

// Generic function to find the index of the maximum value in a TensorBuffer.
// Uses NEON optimizations if available.
template <typename T>
absl::StatusOr<int> FindMaxIndex(::litert::TensorBuffer& decoded_logits,
                                 bool use_neon_sampling) {
  LITERT_ASSIGN_OR_RETURN(auto tensor_type, decoded_logits.TensorType());
  LITERT_ASSIGN_OR_RETURN(size_t num_elements,
                          tensor_type.Layout().NumElements());
  if (num_elements == 0) {
    return absl::InvalidArgumentError("Logits buffer is empty.");
  }
  LITERT_ASSIGN_OR_RETURN(
      auto lock_and_addr,
      ::litert::TensorBufferScopedLock::Create(
          const_cast<::litert::TensorBuffer&>(decoded_logits),
          ::litert::TensorBuffer::LockMode::kRead));
  const T* data = static_cast<const T*>(lock_and_addr.second);

  LITERT_ASSIGN_OR_RETURN(size_t size, tensor_type.Layout().NumElements());

  if (size == 0) {
    return absl::InvalidArgumentError("Logits buffer is empty.");
  }

#if defined(__ARM_NEON)
  if (use_neon_sampling) {
    if constexpr (std::is_same_v<T, float>) {
      return FindMaxIndexFloatNeon(data, static_cast<int>(size));
    } else if constexpr (std::is_same_v<T, int16_t>) {
      return FindMaxIndexInt16Neon(data, static_cast<int>(size));
    } else if constexpr (std::is_same_v<T, int8_t>) {
      return FindMaxIndexInt8Neon(data, static_cast<int>(size));
    }
  }
#endif
#if defined(__x86_64__) || defined(_M_X64)
  if (use_neon_sampling) {
    if constexpr (std::is_same_v<T, float>) {
      return FindMaxIndexSse2Float(data, static_cast<int>(size));
    } else if constexpr (std::is_same_v<T, int16_t>) {
      return FindMaxIndexSse2Int16(data, static_cast<int>(size));
    } else if constexpr (std::is_same_v<T, int8_t>) {
      return FindMaxIndexSse2Int8(data, static_cast<int>(size));
    }
  }
#endif

  int max_index = 0;
  T max_value = data[0];
  for (size_t i = 1; i < num_elements; ++i) {
    if (data[i] > max_value) {
      max_value = data[i];
      max_index = static_cast<int>(i);
    }
  }
  return max_index;
}

// Applies greedy sampling (argmax) to the decoded logits.
absl::StatusOr<int> ApplyGreedySampling(::litert::TensorBuffer& decoded_logits,
                                        bool use_neon_sampling);

struct HWQuantParams {
  float scale = 1.0f;
  int64_t zero_point = 0;
};


// Context holding input and output tensor buffers for an inference phase.
struct InferenceContext {
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      prefill_input_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      prefill_output_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      decode_input_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      decode_output_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      verify_input_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      verify_output_buffers;

  InferenceContext() = default;
  InferenceContext(const InferenceContext&) = delete;
  InferenceContext& operator=(const InferenceContext&) = delete;
  InferenceContext(InferenceContext&&) = default;
  InferenceContext& operator=(InferenceContext&&) = default;

  InferenceContext(
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
          prefill_input_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
          prefill_output_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
          decode_input_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
          decode_output_buffers,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
          verify_input_buffers = {},
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
          verify_output_buffers = {})
      : prefill_input_buffers(std::move(prefill_input_buffers)),
        prefill_output_buffers(std::move(prefill_output_buffers)),
        decode_input_buffers(std::move(decode_input_buffers)),
        decode_output_buffers(std::move(decode_output_buffers)),
        verify_input_buffers(std::move(verify_input_buffers)),
        verify_output_buffers(std::move(verify_output_buffers)) {}
};

// Holds pre-resolved signatures for auxiliary models (Mask, RoPE, Cache
// Update).
struct ResolvedAuxiliarySignatures {
  std::string mask;
  std::string rope;
  std::string cache_update;
};

// Holds model signatures and tensor buffer bindings for a specific context
// size.
struct NpuContextGroup {
  int context_size = 0;
  ResolvedPrefillSignatures prefill_signatures;
  std::string decode_signature;
  ResolvedAuxiliarySignatures decode_aux_signatures;
  std::string verify_signature;
  ResolvedAuxiliarySignatures verify_aux_signatures;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      input_kv_cache_buffers;
  InferenceContext text_decoder_inference_context;
  NpuGraphLayout layout;
};

ResolvedAuxiliarySignatures BuildResolvedDecodeAuxiliarySignatures(
    const ::litert::CompiledModel& aux_model, int context_size);

ResolvedAuxiliarySignatures BuildResolvedVerifyAuxiliarySignatures(
    const ::litert::CompiledModel& aux_model, int context_size);

inline absl::Status SetFirstElement(::litert::TensorBuffer& buffer,
                                    int32_t value) {
  LITERT_ASSIGN_OR_RETURN(
      auto lock_and_addr,
      ::litert::TensorBufferScopedLock::Create(
          buffer, ::litert::TensorBuffer::LockMode::kWrite));
  static_cast<int32_t*>(lock_and_addr.second)[0] = value;
  return absl::OkStatus();
}




// Holds the context for the NPU auxiliary model, which contains several
// signatures for Mask, RoPE and KV cache update computation.
struct NpuAuxiliaryContext {
  ::litert::CompiledModel npu_auxiliary_compiled_model;
  explicit NpuAuxiliaryContext(
      ::litert::CompiledModel npu_auxiliary_compiled_model)
      : npu_auxiliary_compiled_model(std::move(npu_auxiliary_compiled_model)) {}

  static absl::StatusOr<NpuAuxiliaryContext> Create(
      ::litert::Environment& env, const litert::Model& npu_auxiliary_model,
      const LlmExecutorSettings& settings, bool is_dynamic_model = false,
      absl::Span<const std::string> selected_signatures = {});
};

// Returns the subset of auxiliary signature keys that must still be compiled
// when handwritten mask and/or KV cache update paths bypass the corresponding
// auxiliary model subgraphs. Returns an empty vector when all signatures should
// be compiled (either nothing is skipped or no active signatures would remain).
std::vector<std::string> SelectActiveAuxiliarySignatures(
    absl::Span<const absl::string_view> all_signature_keys,
    bool skip_mask_signatures, bool skip_cache_update_signatures);

// Checks whether `signature` exists on the auxiliary model (via `model`
// metadata when `use_model_metadata` is true, or `compiled_model` otherwise).
bool HasAuxSignature(const ::litert::Model* model,
                     const ::litert::CompiledModel& compiled_model,
                     bool use_model_metadata, absl::string_view signature);

// Returns signature input/output names via `model` metadata when
// `use_model_metadata` is true, or `compiled_model` otherwise.
absl::StatusOr<std::vector<absl::string_view>> GetAuxSignatureInputNames(
    const ::litert::Model* model, const ::litert::CompiledModel& compiled_model,
    bool use_model_metadata, absl::string_view signature);
absl::StatusOr<std::vector<absl::string_view>> GetAuxSignatureOutputNames(
    const ::litert::Model* model, const ::litert::CompiledModel& compiled_model,
    bool use_model_metadata, absl::string_view signature);

// Creates a host-memory input buffer from `model` tensor metadata when
// `use_model_metadata` is true, or delegates to
// `compiled_model.CreateInputBuffer` otherwise.
absl::StatusOr<::litert::TensorBuffer> CreateAuxInputBuffer(
    ::litert::Environment* env, const ::litert::Model* model,
    const ::litert::CompiledModel& compiled_model, bool use_model_metadata,
    absl::string_view signature, absl::string_view input_name);

// Creates the context for the NPU auxiliary model.
absl::StatusOr<NpuAuxiliaryContext> CreateNpuAuxiliaryContext(
    ::litert::Environment& env, const litert::Model& npu_auxiliary_model,
    const LlmExecutorSettings& settings, bool is_dynamic_model = false,
    absl::Span<const std::string> selected_signatures = {});

// Holds the context for the drafter model.
//
// The drafter attends over the text decoder's KV cache: its `kv_cache_*`
// inputs alias the text decoder's KV cache buffers instead of owning their
// own. Text decoders with multiple context sizes therefore pair with a drafter
// that has one signature per context size (see `ResolveMtpDrafterSignature`).
// `BindContextGroup` binds the drafter to the text decoder's active context
// group: it selects the matching signature, aliases that group's KV cache
// buffers and swaps in the input buffers whose shape depends on the context
// size (the attention masks). All other inputs and all outputs are shared
// across context groups.
struct DrafterContext {
  // Drafter signature and non-KV-cache input buffers of one text decoder
  // context group.
  struct ContextBinding {
    std::string signature;
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
        input_buffers;
  };

  ::litert::CompiledModel mtp_compiled_model;
  // One binding per text decoder context group, in the same order.
  std::vector<ContextBinding> context_bindings;
  // Signature and input buffers of the currently bound context group.
  std::string signature;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      mtp_input_buffers;
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      mtp_output_buffers;

  DrafterContext(::litert::CompiledModel mtp_compiled_model,
                 std::vector<ContextBinding> context_bindings,
                 absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
                     mtp_output_buffers)
      : mtp_compiled_model(std::move(mtp_compiled_model)),
        context_bindings(std::move(context_bindings)),
        mtp_output_buffers(std::move(mtp_output_buffers)) {}

  // Sets the drafter step position in
  // mtp_input_buffers[MtpSignatures::kInputPos]. No-op for drafter signatures
  // without that input (externalized RoPE and masks make it unused, and
  // converters may drop unused inputs).
  absl::Status SetInputPos(int32_t pos);

  // Binds the drafter to the text decoder context group `context_group`, the
  // `index`-th context group it was created with. Always re-aliases the
  // group's current KV cache buffers, so this must also be called after the
  // text decoder re-allocated the KV cache of a context group.
  absl::Status BindContextGroup(size_t index,
                                const NpuContextGroup& context_group);

  // Allocates the MTP drafter buffers for every text decoder context group and
  // creates the DrafterContext bound to the first context group.
  static absl::StatusOr<DrafterContext> Create(
      ::litert::Environment& env, const litert::Model& mtp_drafter_model,
      absl::Span<const NpuContextGroup> context_groups);

  // As above, but compiles the drafter with the NPU options of `settings`
  // (hardware accelerators and vendor options), like the text decoder. The
  // overload above compiles it for the CPU accelerator only, so a pre-compiled
  // drafter would not get the vendor options.
  static absl::StatusOr<DrafterContext> Create(
      ::litert::Environment& env, const litert::Model& mtp_drafter_model,
      absl::Span<const NpuContextGroup> context_groups,
      const LlmExecutorSettings& settings, bool is_dynamic_model);

 private:
  static absl::StatusOr<DrafterContext> CreateWithCompiledModel(
      ::litert::CompiledModel mtp_compiled_model,
      const litert::Model& mtp_drafter_model,
      absl::Span<const NpuContextGroup> context_groups);
};

// Dequantize logits to float32.
absl::Status DequantizeLogits(const ::litert::TensorBuffer& src,
                              ::litert::TensorBuffer& dst, float scale,
                              int32_t zero_point, bool should_dump);

// Creates a zero-copy alias of `source_buffer` with a smaller `target_type`
// layout. Supports LiteRT platform buffer backends (AHWB, DMA-BUF, ION,
// FastRPC, Host).
absl::StatusOr<::litert::TensorBuffer> CreateAliasBuffer(
    const ::litert::Environment& env,
    const ::litert::TensorBuffer& source_buffer,
    const ::litert::RankedTensorType& target_type);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_LLM_LITERT_NPU_COMPILED_MODEL_EXECUTOR_UTILS_H_
