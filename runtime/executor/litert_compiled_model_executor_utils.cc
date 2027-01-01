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

#include "runtime/executor/litert_compiled_model_executor_utils.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT: Required for std::filesystem::path.
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#if defined(LITERT_LM_APPLE_COREAI_ENABLED)
#include <system_error>  // NOLINT
#endif                   // defined(LITERT_LM_APPLE_COREAI_ENABLED)
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/btree_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "litert/c/litert_any.h"  // from @litert
#include "litert/c/litert_common.h"  // from @litert
#include "litert/c/litert_compiled_model.h"  // from @litert
#include "litert/c/litert_metrics.h"  // from @litert
#include "litert/c/options/litert_gpu_options.h"  // from @litert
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
#include "litert/cc/options/litert_cpu_options.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#if !defined(LITERT_DISABLE_NPU)
#include "litert/cc/options/litert_google_tensor_options.h"  // from @litert
#include "litert/cc/options/litert_mediatek_options.h"  // from @litert
#include "litert/cc/options/litert_qualcomm_options.h"  // from @litert
#endif  // !defined(LITERT_DISABLE_NPU)
#include "runtime/components/embedding_lookup/embedding_lookup_end_of_multi_modal.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/embedding_lookup/embedding_lookup_text.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/util/status_macros.h"  // IWYU pragma: keep NOLINT
#if defined(LITERT_LM_APPLE_COREAI_ENABLED)
#include "litert/cc/options/litert_apple_coreai_options.h"  // from @litert
#include "litert/tools/flags/vendors/apple_coreai_flags.h"  // from @litert
#endif  // defined(LITERT_LM_APPLE_COREAI_ENABLED)
#include "runtime/components/model_resources_litert_lm.h"  // IWYU pragma: keep
#include "runtime/components/model_resources_task.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/file_format_util.h"
#include "runtime/util/file_util.h"
#include "runtime/util/litert_lm_loader.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/model_asset_bundle_resources.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/tensor_buffer_util.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "tflite/delegates/xnnpack/xnnpack_delegate.h"  // from @litert
#include "tflite/schema/schema_generated.h"  // from @litert
#include "tflite/types/half.h"  // from @litert

namespace litert::lm {

namespace {

// The name of the prefill decode model in the task bundle.
constexpr char kPrefilDecodeModelNameInTaskBundle[] = "TF_LITE_PREFILL_DECODE";
// Possible input tokens names:
constexpr std::array<absl::string_view, 2> kInputTokensNames = {"token_ids",
                                                                "tokens"};
// Possible input positions names:
constexpr std::array<absl::string_view, 2> kInputPositionsNames = {"positions",
                                                                   "input_pos"};
// Possible input attention mask names:
constexpr std::array<absl::string_view, 2> kInputAttnMaskNames = {"attn_mask",
                                                                  "mask"};
// Possible local input attention mask names:
constexpr std::array<absl::string_view, 3> kInputLocalAttnMaskNames = {
    "local_mask", "attn_mask_local", "local_attn_mask"};
// Possible embedding names:
constexpr std::array<absl::string_view, 1> kEmbeddingNames = {"embeddings"};
// Possible per layer embedding names:
constexpr std::array<absl::string_view, 1> kPerLayerEmbeddingNames = {
    "per_layer_embeddings"};
// Possible input int32 param names:
constexpr std::array<absl::string_view, 1> kInputInt32ParamNames = {
    "param_tensor"};
// Possible 3D mRoPE position input names:
constexpr std::array<absl::string_view, 1> kInputMropePositionsNames = {
    "mrope_pos"};
// Possible output logits names:
constexpr std::array<absl::string_view, 1> kOutputLogitsNames = {"logits"};

absl::StatusOr<std::unique_ptr<ModelResources>>
BuildModelResourcesFromTaskFormat(const ModelAssets& model_assets) {
  std::unique_ptr<ModelAssetBundleResources> resources;
  if (model_assets.HasMemoryMappedFile()) {
    ABSL_ASSIGN_OR_RETURN(auto memory_mapped_file,
                          model_assets.GetMemoryMappedFile());
    ABSL_ASSIGN_OR_RETURN(resources, ModelAssetBundleResources::Create(
                                         /*tag=*/"", memory_mapped_file));
  } else {
    ABSL_ASSIGN_OR_RETURN(auto scoped_file,
                          model_assets.GetOrCreateScopedFile());
    ABSL_ASSIGN_OR_RETURN(resources, ModelAssetBundleResources::Create(
                                         /*tag=*/"", scoped_file));
  }
  auto files_list = resources->ListFiles();
  RET_CHECK(std::find(files_list.begin(), files_list.end(),
                      kPrefilDecodeModelNameInTaskBundle) != files_list.end())
      << kPrefilDecodeModelNameInTaskBundle
      << " model file not found in task bundle.";
  return ModelResourcesTask::Create(std::move(resources));
}

absl::StatusOr<std::unique_ptr<ModelResources>>
BuildModelResourcesFromLitertLmFormat(const ModelAssets& model_assets,
                                      bool enable_file_backed_model_loading,
                                      bool enable_file_backed_for_aot_npu) {
  std::unique_ptr<LitertLmLoader> loader;
  // The NVIDIA weight store on Windows recovers file offsets from one
  // zero-offset view of the model, so map the whole file once on NPU.
#if defined(_WIN32)
  const bool map_whole_file = enable_file_backed_for_aot_npu;
#else
  const bool map_whole_file = false;
#endif
  if (model_assets.HasMemoryMappedFile()) {
    ABSL_ASSIGN_OR_RETURN(auto memory_mapped_file,
                          model_assets.GetMemoryMappedFile());
    // Sections are served from the mapping, but some features (external
    // weights) additionally need a descriptor for the same file. Attach one
    // when we can; it is optional, so a failure here is not fatal.
    auto scoped_file = model_assets.GetOrCreateScopedFile();
    ABSL_ASSIGN_OR_RETURN(
        loader,
        LitertLmLoader::Create(memory_mapped_file,
                               scoped_file.ok() ? *scoped_file : nullptr));
  } else if (map_whole_file) {
    ABSL_ASSIGN_OR_RETURN(auto scoped_file,
                          model_assets.GetOrCreateScopedFile());
    // The view is read-only. Windows charges a copy-on-write view its whole
    // size against the commit limit when it is mapped, and this view has the
    // size of the model file. LiteRT makes the ranges of a model that it
    // writes to copy-on-write (MakeModelBufferWritable).
    ABSL_ASSIGN_OR_RETURN(
        std::shared_ptr<MemoryMappedFile> whole_file,
        MemoryMappedFile::Create(scoped_file->file(), /*offset=*/0,
                                 /*length=*/0, /*key=*/"",
                                 MemoryMappedFile::Access::kRead));
    ABSL_ASSIGN_OR_RETURN(
        loader,
        LitertLmLoader::Create(std::move(whole_file), std::move(scoped_file)));
  } else {
    ABSL_ASSIGN_OR_RETURN(auto scoped_file,
                          model_assets.GetOrCreateScopedFile());
    ABSL_ASSIGN_OR_RETURN(loader,
                          LitertLmLoader::Create(std::move(scoped_file)));
  }
  // AOT NPU models carry a non-empty TF_LITE_AUX and do not use magic-number
  // replacement, so they can retain the file-backed model source even when
  // magic-number configuration is enabled globally. Generic compiler-plugin
  // models omit TF_LITE_AUX and must remain buffer-backed so their flatbuffer
  // can be mutated in place.
  if (!enable_file_backed_model_loading && enable_file_backed_for_aot_npu) {
    auto aux_section = loader->GetSectionLocation(
        BufferKey(schema::AnySectionDataType_TFLiteModel,
                  proto::LlmMetadata::TF_LITE_AUX));
    enable_file_backed_model_loading =
        aux_section.ok() && aux_section->second > aux_section->first;
  }
  return ModelResourcesLitertLm::Create(
      std::move(loader), enable_file_backed_model_loading);
}

// Helper function to fill a contiguous range [start, end) of elements in the
// mask buffer with the unmasked value (true for bool, 0.0f for float).
void FillRange(litert::ElementType type, void* addr, int start, int end) {
  if (type == litert::ElementType::Bool) {
    bool* ptr = static_cast<bool*>(addr);
    std::fill(ptr + start, ptr + end, true);
  } else if (type == litert::ElementType::Float16) {
    tflite::half* ptr = static_cast<tflite::half*>(addr);
    std::fill(ptr + start, ptr + end, tflite::half(0.0f));
  } else {
    float* ptr = static_cast<float*>(addr);
    std::fill(ptr + start, ptr + end, 0.0f);
  }
}

// Helper function to fill ring buffer prefill attention mask with shape
// [batch_size, 1, chunk_len, ring_buffer_size + chunk_len].
//
// The prefill mask consists of two horizontal segments:
// 1. Left mask (columns [0, ring_buffer_size - 1]): past KV cache keys in the
//    ring buffer. A key at cache column `col` is unmasked if it falls within
//    the sliding window [query_step - window_size + 1, query_step] and has
//    already been written to the cache (col_step < start_timestep).
// 2. Right mask (columns [ring_buffer_size, ring_buffer_size + steps - 1]):
//    keys in the current prefill chunk. Vision tokens attend bidirectionally to
//    contiguous vision tokens within the sliding window, bidirectional tokens
//    attend to all keys in the chunk, and causal tokens attend causally.
//
// Arguments:
//   elem_type: Element type of the mask tensor (Bool, Float16, or Float32).
//   mask_ptr: Pointer to the raw mask buffer memory.
//   batch_size: Number of batches.
//   batch_offset: Element stride between consecutive batches.
//   context_size: Total columns in the mask (ring_buffer_size + steps).
//   start_timestep: Starting sequence position of this prefill chunk.
//   steps: Number of tokens in the current prefill chunk.
//   ring_buffer_size: Size of the ring buffer KV cache (excluding current
//   chunk). sliding_window_size: Effective sliding window size.
//   attention_mask_type: Attention mask type (causal, bidirectional, or
//                        vision bidirectional).
//   token_ids: Token IDs of the context (required for vision bidirectional
//              type).
void FillRingBufferPrefillAttentionMask(
    litert::ElementType elem_type, void* mask_ptr, int batch_size,
    int batch_offset, int context_size, int start_timestep, int steps,
    int ring_buffer_size, int sliding_window_size,
    proto::AttentionMaskType attention_mask_type,
    std::optional<absl::Span<const int>> token_ids) {
  const int window_size = sliding_window_size;

  for (int batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
    for (int step_idx = 0; step_idx < steps; ++step_idx) {
      int query_step = start_timestep + step_idx;
      int offset = batch_idx * batch_offset + step_idx * context_size;

      // Left mask: cache columns [0, ring_buffer_size - 1].
      if (start_timestep > 0) {
        int last_cached_step = start_timestep - 1;
        int current_cache_col =
            ((last_cached_step % ring_buffer_size) + ring_buffer_size) %
            ring_buffer_size;
        for (int col = 0; col < ring_buffer_size; ++col) {
          int raw_diff = current_cache_col - col;
          int wrapped_diff =
              (raw_diff >= 0) ? raw_diff : (raw_diff + ring_buffer_size);
          int col_step = last_cached_step - wrapped_diff;
          bool is_valid_cached_col =
              (col_step >= 0) && (col_step < start_timestep);
          bool is_causal = (col_step <= query_step);
          bool is_within_window = (col_step >= query_step - window_size + 1);
          if (is_valid_cached_col && is_causal && is_within_window) {
            FillRange(elem_type, mask_ptr, offset + col, offset + col + 1);
          }
        }
      }

      // Right mask: current prefill chunk columns [ring_buffer_size,
      // ring_buffer_size + steps - 1].
      if (attention_mask_type ==
              proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL &&
          token_ids.has_value() && query_step < token_ids->size() &&
          (*token_ids)[query_step] == ExecutorVisionData::kSpecialToken) {
        int start_chunk_idx = std::max(0, step_idx - window_size + 1);
        int end_token_idx =
            std::min<int>(token_ids->size(), query_step + window_size);
        const int first_future_non_vision_token =
            std::find_if(token_ids->begin() + query_step,
                         token_ids->begin() + end_token_idx,
                         [](int token_id) {
                           return token_id != ExecutorVisionData::kSpecialToken;
                         }) -
            token_ids->begin();
        int end_chunk_idx =
            std::min(steps, first_future_non_vision_token - start_timestep);
        if (end_chunk_idx > start_chunk_idx) {
          FillRange(elem_type, mask_ptr,
                    offset + ring_buffer_size + start_chunk_idx,
                    offset + ring_buffer_size + end_chunk_idx);
        }
      } else {
        for (int chunk_key_idx = 0; chunk_key_idx < steps; ++chunk_key_idx) {
          bool is_causal = (chunk_key_idx <= step_idx);
          if (attention_mask_type == proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL) {
            is_causal = true;
          }
          bool is_within_window =
              (chunk_key_idx >= step_idx - window_size + 1) &&
              (chunk_key_idx <= step_idx + window_size - 1);
          if (is_causal && is_within_window) {
            FillRange(elem_type, mask_ptr,
                      offset + ring_buffer_size + chunk_key_idx,
                      offset + ring_buffer_size + chunk_key_idx + 1);
          }
        }
      }
    }
  }
}

// Helper function to fill ring buffer decode/verifier attention mask with shape
// [batch_size, 1, steps, ring_buffer_size].
//
// In decode/verifier mode, query tokens at timesteps [start_timestep,
// start_timestep + steps - 1] attend to keys in the circular KV cache ring
// buffer that are within the sliding window distance
// (<= window_size - 1) and have already been populated (<= query_step) and have
// not been overwritten by subsequent steps (distance <= ring_buffer_size -
// steps).
//
// Arguments:
//   elem_type: Element type of the mask tensor (Bool, Float16, or Float32).
//   mask_ptr: Pointer to the raw mask buffer memory.
//   batch_size: Number of batches.
//   batch_offset: Element stride between consecutive batches.
//   ring_buffer_size: Size of the ring buffer KV cache.
//   start_timestep: Current decode/verifier starting timestep.
//   steps: Number of tokens to verify/decode.
//   sliding_window_size: Effective sliding window size.
void FillRingBufferDecodeAttentionMask(litert::ElementType elem_type,
                                       void* mask_ptr, int batch_size,
                                       int batch_offset, int ring_buffer_size,
                                       int start_timestep, int steps,
                                       int sliding_window_size) {
  const int window_size = sliding_window_size;

  for (int batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
    for (int step_idx = 0; step_idx < steps; ++step_idx) {
      int query_step = start_timestep + step_idx;
      int offset = batch_idx * batch_offset + step_idx * ring_buffer_size;
      for (int col = 0; col < ring_buffer_size; ++col) {
        int diff = query_step - col;
        int distance =
            ((diff % ring_buffer_size) + ring_buffer_size) % ring_buffer_size;
        if (distance <= window_size - 1 && distance <= query_step &&
            distance <= (ring_buffer_size - steps)) {
          FillRange(elem_type, mask_ptr, offset + col, offset + col + 1);
        }
      }
    }
  }
}

// Returns the names of the external buffer groups declared by a serialized
// TFLite model, in declaration order. Returns an empty vector when the model
// has no external buffers (the common case for models with embedded weights).
std::vector<std::string> GetExternalBufferGroupNames(
    absl::string_view model_buffer) {
  std::vector<std::string> names;
  flatbuffers::Verifier::Options verifier_options;
  // Offset-backed TFLiteModel sections can exceed the default 2 GiB cap.
  verifier_options.max_size = std::numeric_limits<size_t>::max();
  flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t*>(model_buffer.data()),
      model_buffer.size(), verifier_options);
  if (!tflite::VerifyModelBuffer(verifier)) {
    return names;
  }
  const tflite::Model* model = tflite::GetModel(model_buffer.data());
  if (model == nullptr || model->external_buffer_groups() == nullptr) {
    return names;
  }
  for (const tflite::ExternalBufferGroup* group :
       *model->external_buffer_groups()) {
    if (group == nullptr || group->name() == nullptr ||
        group->name()->empty()) {
      continue;
    }
    names.push_back(group->name()->str());
  }
  return names;
}

absl::StatusOr<std::vector<std::string>> ReadExternalBufferGroupNames(
    ModelResources& resources, absl::string_view model_type_str) {
  auto region = resources.GetTFLiteModelSectionFileRegion(model_type_str);
  if (region.ok() && !region->is_mapped && region->size != 0) {
    auto file = resources.GetScopedFile();
    if (file.ok() && file->get().IsValid()) {
      if (region->size < sizeof(uint32_t) ||
          region->size > std::numeric_limits<size_t>::max() - region->offset) {
        return absl::InvalidArgumentError("Invalid TFLite model section");
      }
      ABSL_ASSIGN_OR_RETURN(
          auto mapping,
          MemoryMappedFile::Create(file->get().file(), region->offset,
                                   region->size, "",
                                   MemoryMappedFile::Access::kRead));
      const auto* data = static_cast<const char*>(mapping->data());
      return GetExternalBufferGroupNames(absl::string_view(data, region->size));
    }
  }
  ABSL_ASSIGN_OR_RETURN(auto buffer,
                        resources.GetTFLiteModelBuffer(model_type_str));
  return GetExternalBufferGroupNames(buffer);
}

}  // namespace

absl::StatusOr<ModelSignatures> GetModelSignaturesFromInputOutputNames(
    const std::vector<absl::string_view>& input_names,
    const std::vector<absl::string_view>& output_names, bool strict) {
  ModelSignatures model_signatures;
  for (auto input_name : input_names) {
    if (absl::c_linear_search(kInputTokensNames, input_name)) {
      model_signatures.input_tokens = std::string(input_name);
      continue;
    }
    if (absl::c_linear_search(kInputPositionsNames, input_name)) {
      model_signatures.input_positions = std::string(input_name);
      continue;
    }
    if (absl::c_linear_search(kInputAttnMaskNames, input_name)) {
      model_signatures.input_attn_mask = std::string(input_name);
      continue;
    }
    if (absl::c_linear_search(kInputLocalAttnMaskNames, input_name)) {
      model_signatures.input_attn_mask_local = std::string(input_name);
      continue;
    }
    if (absl::c_linear_search(kEmbeddingNames, input_name)) {
      model_signatures.input_embeddings = std::string(input_name);
      continue;
    }
    if (absl::c_linear_search(kPerLayerEmbeddingNames, input_name)) {
      model_signatures.input_per_layer_embeddings = std::string(input_name);
      continue;
    }
    if (absl::c_linear_search(kInputInt32ParamNames, input_name)) {
      model_signatures.input_int32_param = std::string(input_name);
      continue;
    }
    if (absl::c_linear_search(kInputMropePositionsNames, input_name)) {
      model_signatures.input_mrope_positions = std::string(input_name);
      continue;
    }
  }

  for (auto output_name : output_names) {
    if (absl::c_linear_search(kOutputLogitsNames, output_name)) {
      model_signatures.output_logits = std::string(output_name);
      continue;
    }
  }

  if (strict) {
    RET_CHECK(!model_signatures.input_tokens.empty() ||
              model_signatures.input_embeddings.has_value())
            .SetCode(absl::StatusCode::kFailedPrecondition)
        << "Input tokens or embeddings not found.";
    RET_CHECK(!model_signatures.input_positions.empty())
            .SetCode(absl::StatusCode::kFailedPrecondition)
        << "Input positions not found.";
    RET_CHECK(!model_signatures.output_logits.empty())
            .SetCode(absl::StatusCode::kFailedPrecondition)
        << "Output logits not found.";
  }
  return model_signatures;
}

MropePositionResult ComputeMropePositions(
    absl::Span<const int> token_ids,
    absl::Span<const VisionGridSize> vision_grid_sizes,
    int start_physical_step, int start_rope_pos) {
  MropePositionResult result;
  result.positions.resize(token_ids.size());
  result.deltas_after_step.resize(token_ids.size());

  int32_t cur_pos = start_rope_pos;
  int32_t running_max = start_rope_pos - 1;
  size_t grid_idx = 0;
  size_t i = 0;
  while (i < token_ids.size()) {
    if (token_ids[i] != ExecutorVisionData::kSpecialToken) {
      result.positions[i] = MropePosition{cur_pos, cur_pos, cur_pos};
      running_max = std::max(running_max, cur_pos);
      result.deltas_after_step[i] =
          running_max - (start_physical_step + static_cast<int>(i));
      ++cur_pos;
      ++i;
      continue;
    }
    size_t run_end = i;
    while (run_end < token_ids.size() &&
           token_ids[run_end] == ExecutorVisionData::kSpecialToken) {
      ++run_end;
    }
    while (i < run_end) {
      if (grid_idx < vision_grid_sizes.size()) {
        const int grid_h = vision_grid_sizes[grid_idx].height;
        const int grid_w = vision_grid_sizes[grid_idx].width;
        ++grid_idx;
        if (grid_h > 0 && grid_w > 0) {
          const uint64_t grid_tokens =
              static_cast<uint64_t>(grid_h) * static_cast<uint64_t>(grid_w);
          if (grid_tokens <= static_cast<uint64_t>(run_end - i)) {
            for (int h = 0; h < grid_h; ++h) {
              for (int w = 0; w < grid_w; ++w) {
                const MropePosition pos{cur_pos, cur_pos + h, cur_pos + w};
                result.positions[i] = pos;
                running_max =
                    std::max(running_max, std::max({pos.t, pos.h, pos.w}));
                result.deltas_after_step[i] =
                    running_max - (start_physical_step + static_cast<int>(i));
                ++i;
              }
            }
            cur_pos += std::max(grid_h, grid_w);
            continue;
          }
        }
        // Sentinel or mismatched grid entry: fall back to 1D for the rest of
        // this vision run so subsequent runs stay aligned with their grids.
        while (i < run_end) {
          result.positions[i] = MropePosition{cur_pos, cur_pos, cur_pos};
          running_max = std::max(running_max, cur_pos);
          result.deltas_after_step[i] =
              running_max - (start_physical_step + static_cast<int>(i));
          ++cur_pos;
          ++i;
        }
        break;
      }
      // Fallback to 1D sequential positions when grid metadata is unavailable.
      result.positions[i] = MropePosition{cur_pos, cur_pos, cur_pos};
      running_max = std::max(running_max, cur_pos);
      result.deltas_after_step[i] =
          running_max - (start_physical_step + static_cast<int>(i));
      ++cur_pos;
      ++i;
    }
  }
  result.next_rope_pos = cur_pos;
  return result;
}

absl::Status GetKVCacheRootNames(std::vector<absl::string_view> input_names,
                                 std::vector<absl::string_view> output_names,
                                 std::string& k_root_name,
                                 std::string& v_root_name) {
  // First, check for standard key/value cache root names across inputs and
  // outputs. Models with hybrid architectures (e.g. LFM) contain both conv
  // cache (kv_cache_c_) and standard attention KV cache (kv_cache_k_/v_).
  // Standard KV cache prefixes must take priority so k_root_name and
  // v_root_name correctly match the key/value tensors.
  for (auto input_name : input_names) {
    if (absl::StartsWith(input_name, "kv_cache_k_")) {
      k_root_name = "kv_cache_k_";
      v_root_name = "kv_cache_v_";
      return absl::OkStatus();
    } else if (absl::StartsWith(input_name, "k_cache_")) {
      k_root_name = "k_cache_";
      v_root_name = "v_cache_";
      return absl::OkStatus();
    }
  }
  for (auto output_name : output_names) {
    if (absl::StartsWith(output_name, "kv_cache_k_")) {
      k_root_name = "kv_cache_k_";
      v_root_name = "kv_cache_v_";
      return absl::OkStatus();
    } else if (absl::StartsWith(output_name, "k_cache_")) {
      k_root_name = "k_cache_";
      v_root_name = "v_cache_";
      return absl::OkStatus();
    }
  }
  // Fall back to linear attention (conv / recurrent) cache if no standard
  // key/value cache names exist.
  for (auto input_name : input_names) {
    if (absl::StartsWith(input_name, "kv_cache_c_")) {
      k_root_name = "kv_cache_c_";
      v_root_name = "kv_cache_c_";
      return absl::OkStatus();
    } else if (absl::StartsWith(input_name, "kv_cache_r_")) {
      k_root_name = "kv_cache_r_";
      v_root_name = "kv_cache_r_";
      return absl::OkStatus();
    }
  }
  for (auto output_name : output_names) {
    if (absl::StartsWith(output_name, "kv_cache_c_")) {
      k_root_name = "kv_cache_c_";
      v_root_name = "kv_cache_c_";
      return absl::OkStatus();
    } else if (absl::StartsWith(output_name, "kv_cache_r_")) {
      k_root_name = "kv_cache_r_";
      v_root_name = "kv_cache_r_";
      return absl::OkStatus();
    }
  }
  return absl::FailedPreconditionError("No KV cache inputs found.");
}

bool IsLinearAttentionStateName(absl::string_view name) {
  static constexpr absl::string_view kLinearAttentionStatePrefixes[] = {
      "kv_cache_c_",  // Convolution state.
      "kv_cache_r_",  // Recurrent state.
  };
  for (absl::string_view prefix : kLinearAttentionStatePrefixes) {
    if (absl::StartsWith(name, prefix)) {
      return true;
    }
  }
  return false;
}

namespace {

absl::StatusOr<SortedPrefillSignatureMap> GetPrefillRunnerSetFromSignatures(
    absl::Span<const SimpleSignature> signatures,
    absl::string_view signature_name_base,
    absl::string_view input_positions_name,
    absl::Span<const std::string> selected_signatures) {
  SortedPrefillSignatureMap prefill_runner_set;
  for (const auto& signature : signatures) {
    if (!selected_signatures.empty() &&
        absl::c_find(selected_signatures, signature.Key()) ==
            selected_signatures.end()) {
      continue;
    }
    if (auto signature_key = signature.Key();
        absl::StartsWith(signature_key, signature_name_base)) {
      LITERT_ASSIGN_OR_RETURN(auto ranked_tensor_type,
                              signature.InputTensorType(input_positions_name));
      if (ranked_tensor_type.Layout().Rank() == 2) {
        // [batch_size, max_seq_len]
        prefill_runner_set[ranked_tensor_type.Layout().Dimensions()[1]] =
            std::string(signature_key);
      } else if (ranked_tensor_type.Layout().Rank() == 1) {
        // [max_seq_len]
        prefill_runner_set[ranked_tensor_type.Layout().Dimensions()[0]] =
            std::string(signature_key);
      } else {
        return absl::FailedPreconditionError(
            "Unsupported input tokens tensor dimension.");
      }
    }
  }
  return prefill_runner_set;
}

}  // namespace

absl::StatusOr<SortedPrefillSignatureMap> GetPrefillRunnerSetFromModel(
    const ::litert::Model& model, absl::string_view signature_name_base,
    absl::string_view input_positions_name,
    absl::Span<const std::string> selected_signatures) {
  LITERT_ASSIGN_OR_RETURN(auto signatures, model.GetSignatures());
  return GetPrefillRunnerSetFromSignatures(signatures, signature_name_base,
                                           input_positions_name,
                                           selected_signatures);
}

absl::StatusOr<SortedPrefillSignatureMap> GetPrefillRunnerSetFromModel(
    CompiledModel& model, absl::string_view signature_name_base,
    absl::string_view input_positions_name,
    absl::Span<const std::string> selected_signatures) {
  LITERT_ASSIGN_OR_RETURN(auto signatures, model.GetSignatures());
  return GetPrefillRunnerSetFromSignatures(signatures, signature_name_base,
                                           input_positions_name,
                                           selected_signatures);
}

absl::StatusOr<std::vector<std::pair<std::string, int>>>
GetOptimizedPrefillWorkGroups(
    const SortedPrefillSignatureMap& prefill_runner_set, int input_length,
    std::optional<int> max_prefill_sequence_length, bool use_greedy_chunking) {
  SortedPrefillSignatureMap available_runner_set = prefill_runner_set;
  if (max_prefill_sequence_length.has_value()) {
    absl::erase_if(available_runner_set, [&](const auto& pair) {
      return pair.first > max_prefill_sequence_length.value();
    });
    if (available_runner_set.empty()) {
      return ContextLimitReachedError(absl::StrCat(
          "Chosen prefill work group size exceeds available state entries (",
          max_prefill_sequence_length.value(), ")."));
    }
  }

  // A simple greedy approach can cause performance cliffs for devices that
  // perform much better with longer sequence lengths See
  // go/smarter-prefill-chunking for more details.
  //
  // Instead, we use a "cautious greedy" approach. We greedily fill with the
  // largest sequence length possible. For the remainder, we evaluate whether to
  // pack it into smaller chunks or "cautiously" upgrade it. If the remainder is
  // at least half of the current sequence length, it is upgraded to use an
  // extra full-sized chunk to prevent excessive fragmentation.
  //
  // An exception is made for models that have sequence lengths that are within
  // a factor of 2 of each other (e.g. 128 and 256). In these cases, we will
  // default back to standard greedy stacking, provided the remainder
  // comfortably fits into the smaller sequence length. Otherwise the smaller
  // sequence length will not be used.
  //
  // Examples:
  // 1. input_length = 640, prefill_runner_set = {512, 128, 32}
  //    work_groups = {{"sig_512", 512}, {"sig_128", 128}}
  // 2. input_length = 768, prefill_runner_set = {512, 128, 32}
  //    work_groups = {{"sig_512", 512}, {"sig_512", 256}}
  // 3. input_length = 592, prefill_runner_set = {512, 128, 32}
  //    work_groups = {{"sig_512", 512}, {"sig_128", 80}}
  // 4. input_length = 130, prefill_runner_set = {512, 128}
  //    work_groups = {{"sig_128", 128}, {"sig_128", 2}}
  // 5. input_length = 599, prefill_runner_set = {600, 500}
  //    work_groups = {{"sig_600", 599}}

  std::vector<std::pair<std::string, int>> work_groups;
  int current_remaining_capacity =
      max_prefill_sequence_length.value_or(std::numeric_limits<int>::max());

  // Starting with the largest sequence length available and working our way
  // down, we will add work groups to cover the input length.
  for (auto it = available_runner_set.begin(); it != available_runner_set.end();
       ++it) {
    if (input_length <= 0) {
      break;
    }

    int cur_seq_len = it->first;
    if (cur_seq_len > current_remaining_capacity) {
      continue;
    }

    int full_chunks = input_length / cur_seq_len;
    int max_chunks_capacity = current_remaining_capacity / cur_seq_len;
    full_chunks = std::min(full_chunks, max_chunks_capacity);

    int remainder = input_length - (full_chunks * cur_seq_len);

    // 1. Greedily add any full chunks of the current sequence length.
    for (int i = 0; i < full_chunks; ++i) {
      work_groups.push_back(std::make_pair(it->second, cur_seq_len));
      current_remaining_capacity -= cur_seq_len;
    }
    input_length = remainder;

    if (input_length == 0) {
      break;
    }

    // 2. If there's no smaller sequence length available, we must cover the
    // remainder with this runner if capacity allows.
    auto next_it = std::next(it);
    if (next_it == available_runner_set.end()) {
      if (cur_seq_len <= current_remaining_capacity) {
        work_groups.push_back(std::make_pair(it->second, input_length));
        current_remaining_capacity -= cur_seq_len;
        input_length = 0;
      }
      break;
    }

    // When greedy chunking is enabled (e.g., on CPU where compute scales
    // linearly and kernel launch overhead is negligible), allow remainder to
    // cascade to smaller runners to avoid padding waste.
    if (use_greedy_chunking) {
      continue;
    }

    int next_seq_len = next_it->first;

    // 3. We need to decide whether to use the current sequence length
    // runner to cover the remainder, or let the smaller runners take care of
    // the remainder.
    if (next_seq_len * 2 >= cur_seq_len && input_length <= next_seq_len) {
      // Check fallback: if next_seq_len >= cur_seq_len / 2 AND remainder <=
      // next_seq_len
      //   Our sequence lengths are too close, AND the remainder fits
      //   comfortably in the next sequence length, so let the smaller runners
      //   handle it.
      continue;
    } else if (input_length * 2 >= cur_seq_len &&
               cur_seq_len <= current_remaining_capacity) {
      // Check cautious threshold rule: if remainder >= cur_seq_len / 2
      //   Cover with the current sequence length runner.
      work_groups.push_back(std::make_pair(it->second, input_length));
      current_remaining_capacity -= cur_seq_len;
      input_length = 0;
      break;
    }
    // Threshold not met or capacity exceeded: let smaller runners handle
    // remainder.
  }

  if (input_length > 0) {
    return ContextLimitReachedError(
        absl::StrCat("Prefill input length exceeds available state entries "
                     "(remaining capacity: ",
                     max_prefill_sequence_length.value_or(0), ")."));
  }

  return work_groups;
}

namespace {

absl::Status InitializeAttentionMaskBuffer(litert::ElementType element_type,
                                           void* addr, size_t mask_size,
                                           bool is_f16) {
  switch (element_type) {
    case litert::ElementType::Bool:
      // Boolean mask: Default value = false.
      memset(addr, 0, mask_size);
      break;
    case litert::ElementType::Float32: {
      // Float mask: Default value is based on precision.
      // Default value reference:
      // third_party/odml/infra/genai/inference/ml_drift/llm/tasks/apply_attention_mask_test_util.cc
      float* mask_ptr = static_cast<float*>(addr);
      std::fill(mask_ptr, mask_ptr + mask_size / sizeof(float),
                is_f16 ? -45824 : -0.7f * std::numeric_limits<float>::max());
      break;
    }
    case litert::ElementType::Float16: {
      // Float16 mask: Default value is -45824.
      // This value is approximately -0.7 * MaxFloat16 (65504).
      // 0.7 * 65504 = 45852.8. Truncated to 45824.
      // It provides a margin of ~19680 before overflowing to -inf.
      tflite::half* mask_ptr = static_cast<tflite::half*>(addr);
      std::fill(mask_ptr, mask_ptr + mask_size / sizeof(tflite::half),
                tflite::half(-45824.0f));
      break;
    }
    default:
      return absl::InvalidArgumentError(
          "Unsupported attention mask data type.");
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status InitializeAttentionMask(litert::TensorBuffer& mask, bool is_f16) {
  LITERT_ASSIGN_OR_RETURN(auto mask_size, mask.PackedSize());
  LITERT_ASSIGN_OR_RETURN(auto mask_tensor_type, mask.TensorType());
  LITERT_ASSIGN_OR_RETURN(auto mask_lock_and_addr,
                          litert::TensorBufferScopedLock::Create(
                              mask, litert::TensorBuffer::LockMode::kWrite));
  return InitializeAttentionMaskBuffer(mask_tensor_type.ElementType(),
                                       mask_lock_and_addr.second, mask_size,
                                       is_f16);
}

absl::Status FillSingleBufferCacheParamTensor(
    litert::TensorBuffer& param_tensor, int start_index, int update_length) {
  // TODO(sulemanshahid): Local attention optimization is not supported in the
  // OpenCL implementation, enable for WebGPU.
  LITERT_ASSIGN_OR_RETURN(auto packed_size, param_tensor.PackedSize());
  LITERT_ASSIGN_OR_RETURN(auto param_tensor_lock_and_addr,
                          TensorBufferScopedLock::Create(
                              param_tensor, TensorBuffer::LockMode::kWrite));
  std::memset(param_tensor_lock_and_addr.second, 0, packed_size);

  // See parameter definition in ml_drift::LlmRuntimeParams.
  // First 2 parameters are used by add_values_to_cache kernel.
  // 3rd parameter is used by runtime_batched_matmul kernel to check the end
  // channel index, which doesn't have to be aligned as the kernel does that.
  int end_index = start_index + update_length;
  int32_t params[] = {start_index, end_index, end_index};
  LITERT_RETURN_IF_ERROR(sizeof(params) <= packed_size);
  std::memcpy(param_tensor_lock_and_addr.second, params, sizeof(params));
  return absl::OkStatus();
}

absl::StatusOr<TensorBuffer> CreateFP16OutputBuffer(
    Environment& env, CompiledModel& compiled_model, size_t signature_index,
    absl::string_view output_name, size_t output_index) {
  LITERT_ASSIGN_OR_RETURN(
      std::vector<Layout> runtime_layouts,
      compiled_model.GetOutputTensorLayouts(signature_index,
                                            /*update_allocation=*/true));
  // Use runtime layout.
  RET_CHECK_LT(output_index, runtime_layouts.size())
      << "Output index is out of bounds.";
  Layout runtime_layout = runtime_layouts[output_index];
  LITERT_ASSIGN_OR_RETURN(
      auto requirements,
      compiled_model.GetOutputBufferRequirements(signature_index, output_name));
  LITERT_ASSIGN_OR_RETURN(auto strides, requirements.Strides());
  if (!strides.empty()) {
    auto dims = runtime_layout.Dimensions();
    runtime_layout = Layout(litert::Dimensions(dims.begin(), dims.end()),
                            litert::Strides(strides.begin(), strides.end()));
  }
  RankedTensorType new_tensor_type(litert::ElementType::Float16,
                                   std::move(runtime_layout));
  LITERT_ASSIGN_OR_RETURN(size_t size, requirements.BufferSize());
  LITERT_ASSIGN_OR_RETURN(auto buffer_types, requirements.SupportedTypes());
  if (buffer_types.empty()) {
    return absl::InternalError("No supported buffer types found.");
  }
  auto buffer_type = buffer_types[0];
  LITERT_ASSIGN_OR_RETURN(
      auto buffer, TensorBuffer::CreateManaged(
                       env, buffer_type, std::move(new_tensor_type), size));
  return buffer;
}

AttentionMaskParams GetAttentionMaskParams(
    const proto::ExecutorMetadata* executor_metadata) {
  AttentionMaskParams params;
  if (executor_metadata != nullptr &&
      executor_metadata->has_llm_executor_metadata() &&
      executor_metadata->llm_executor_metadata()
          .has_attention_mask_settings()) {
    const auto& mask_settings =
        executor_metadata->llm_executor_metadata().attention_mask_settings();
    if (mask_settings.has_attention_mask_type() &&
        mask_settings.attention_mask_type() !=
            proto::ATTENTION_MASK_TYPE_UNSPECIFIED) {
      params.global_type = mask_settings.attention_mask_type();
    }
    if (mask_settings.has_local_attention_mask_type() &&
        mask_settings.local_attention_mask_type() !=
            proto::ATTENTION_MASK_TYPE_UNSPECIFIED) {
      params.local_type = mask_settings.local_attention_mask_type();
    } else {
      params.local_type = params.global_type;
    }
    if (mask_settings.has_sliding_window_size()) {
      params.sliding_window_size = mask_settings.sliding_window_size();
    }
  }
  return params;
}

namespace {

// Returns true if `buffer` is a boolean mask that fell back to host memory,
// i.e. no GPU consumer registered buffer requirements for it.
bool IsPrunedBoolHostMask(const ::litert::TensorBuffer* buffer) {
  if (buffer == nullptr || !*buffer) {
    return false;
  }
  auto tensor_type = buffer->TensorType();
  if (!tensor_type.HasValue() ||
      tensor_type->ElementType() != ::litert::ElementType::Bool) {
    return false;
  }
  auto buffer_type = buffer->BufferType();
  return buffer_type.HasValue() &&
         *buffer_type == ::litert::TensorBufferType::kHostMemory;
}

bool IsBidirectionalMaskType(proto::AttentionMaskType type) {
  return type == proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL ||
         type == proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL;
}

absl::Status FillAttentionMaskImpl(
    litert::TensorBuffer& mask, std::optional<bool> init_is_f16,
    int start_timestep, int steps, proto::AttentionMaskType attention_mask_type,
    std::optional<absl::Span<const int>> token_ids,
    std::optional<int> sliding_window_size,
    std::optional<RingBufferAttentionMaskMode> mode) {
  LITERT_ASSIGN_OR_RETURN(auto mask_tensor_type, mask.TensorType());
  RET_CHECK_EQ(mask_tensor_type.Layout().Rank(), 4)
          .SetCode(absl::StatusCode::kInvalidArgument)
      << "Attention mask must be 4D.";
  int batch_size = mask_tensor_type.Layout().Dimensions()[0];
  int context_size = mask_tensor_type.Layout().Dimensions()[3];
  LITERT_ASSIGN_OR_RETURN(auto mask_size, mask.PackedSize());
  LITERT_ASSIGN_OR_RETURN(auto mask_lock_and_addr,
                          litert::TensorBufferScopedLock::Create(
                              mask, litert::TensorBuffer::LockMode::kWrite));

  if (init_is_f16.has_value()) {
    ABSL_RETURN_IF_ERROR(InitializeAttentionMaskBuffer(
        mask_tensor_type.ElementType(), mask_lock_and_addr.second, mask_size,
        *init_is_f16));
  }

  int batch_offset = mask_size / batch_size;
  if (mask_tensor_type.ElementType() == litert::ElementType::Bool) {
    batch_offset /= sizeof(bool);
    if (!init_is_f16.has_value()) {
      std::memset(mask_lock_and_addr.second, 0, mask_size);
    }
  } else if (mask_tensor_type.ElementType() == litert::ElementType::Float32) {
    batch_offset /= sizeof(float);
  } else if (mask_tensor_type.ElementType() == litert::ElementType::Float16) {
    batch_offset /= sizeof(tflite::half);
  } else {
    return absl::InvalidArgumentError("Unsupported attention mask data type.");
  }

  const auto& dims = mask_tensor_type.Layout().Dimensions();
  int chunk_len = dims[2];
  int ring_buffer_size = context_size - chunk_len;

  if (sliding_window_size.has_value() && mode.has_value() && dims[1] == 1) {
    if (*mode == RingBufferAttentionMaskMode::kPrefill && dims[2] > 1 &&
        ring_buffer_size > 0 &&
        ring_buffer_size >= sliding_window_size.value()) {
      FillRingBufferPrefillAttentionMask(
          mask_tensor_type.ElementType(), mask_lock_and_addr.second, batch_size,
          batch_offset, context_size, start_timestep, steps, ring_buffer_size,
          sliding_window_size.value_or(ring_buffer_size), attention_mask_type,
          token_ids);
      return absl::OkStatus();
    }
    if (*mode == RingBufferAttentionMaskMode::kDecode && dims[2] == 1 &&
        context_size >= sliding_window_size.value()) {
      FillRingBufferDecodeAttentionMask(
          mask_tensor_type.ElementType(), mask_lock_and_addr.second, batch_size,
          batch_offset, context_size, start_timestep, steps,
          sliding_window_size.value_or(context_size));
      return absl::OkStatus();
    }
    if (*mode == RingBufferAttentionMaskMode::kVerify &&
        context_size >= sliding_window_size.value()) {
      FillRingBufferDecodeAttentionMask(
          mask_tensor_type.ElementType(), mask_lock_and_addr.second, batch_size,
          batch_offset, context_size, start_timestep, steps,
          sliding_window_size.value_or(context_size));
      return absl::OkStatus();
    }
  }

  if (attention_mask_type == proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL &&
      !token_ids.has_value()) {
    return absl::InvalidArgumentError(
        "Empty token ids with vision bidirectional attention mask type is "
        "not allowed.");
  }

  for (int batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
    for (int step_idx = 0; step_idx < steps; ++step_idx) {
      int query_step = start_timestep + step_idx;
      int offset = batch_idx * batch_offset + step_idx * context_size;
      if (attention_mask_type ==
              proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL &&
          query_step < token_ids->size() &&
          (*token_ids)[query_step] == ExecutorVisionData::kSpecialToken) {
        int start_k = 0;
        if (sliding_window_size.has_value()) {
          start_k = std::max(0, query_step - sliding_window_size.value() + 1);
        }
        int end_k = token_ids->size();
        if (sliding_window_size.has_value()) {
          end_k = std::min<int>(end_k,
                                query_step + sliding_window_size.value() + 1);
        }
        // Image tokens can attend to all past tokens, but cannot attend to
        // future non-vision tokens.
        const int first_future_non_vision_token =
            std::find_if(token_ids->begin() + query_step,
                         token_ids->begin() + end_k,
                         [](int token_id) {
                           return token_id != ExecutorVisionData::kSpecialToken;
                         }) -
            token_ids->begin();
        FillRange(mask_tensor_type.ElementType(), mask_lock_and_addr.second,
                  offset + start_k, offset + first_future_non_vision_token);
      } else {
        // Fast path for text queries or other policies.
        int causal_start = 0;
        if (sliding_window_size.has_value()) {
          causal_start =
              std::max(0, query_step - sliding_window_size.value() + 1);
        }
        int causal_end = query_step + 1;
        if (attention_mask_type == proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL) {
          causal_end = std::min<int>(context_size, start_timestep + steps);
          if (sliding_window_size.has_value()) {
            causal_end = std::min<int>(
                causal_end, query_step + sliding_window_size.value());
          }
        }
        FillRange(mask_tensor_type.ElementType(), mask_lock_and_addr.second,
                  offset + causal_start, offset + causal_end);
      }
    }
  }
  return absl::OkStatus();
}

}  // namespace

bool ShouldSkipGlobalCausalAttentionMask(
    Backend backend, bool gpu_optimized_single_buffer_cache,
    const ModelSignatures& signatures, const AttentionMaskParams& attn_params,
    const ::litert::TensorBuffer* attn_mask_buffer,
    const ::litert::TensorBuffer* attn_mask_local_buffer) {
  if (backend != Backend::GPU || !gpu_optimized_single_buffer_cache ||
      !signatures.input_attn_mask.has_value() ||
      !signatures.input_int32_param.has_value() ||
      IsBidirectionalMaskType(attn_params.global_type)) {
    return false;
  }
  // When the GPU delegate consumes the attention mask, it registers GPU buffer
  // requirements for `input_attn_mask`, so `CreateInputBuffer` allocates a
  // device buffer (e.g., Metal, OpenCL, or WebGPU). When all SDPA nodes in the
  // subgraph compute causal masking directly from `param_tensor` and prune the
  // boolean mask consumer from the GPU graph, no GPU buffer requirement is
  // registered and `CreateInputBuffer` falls back to `kHostMemory`.
  //
  // The fallback host buffer is still allocated (`posix_memalign`), but once
  // this returns true the executor never locks, initializes, or fills it, and
  // the GPU graph never reads it. Its pages are therefore never touched and do
  // not become resident, so the cost is address space rather than physical
  // memory. Previously the same buffer was zeroed and filled on every prefill
  // chunk and decode step (e.g. 1024 x 32768 bytes = 32 MB per prefill call),
  // which did commit it.
  if (!IsPrunedBoolHostMask(attn_mask_buffer)) {
    return false;
  }
  // Models without a local mask leave `input_attn_mask_local` unset and pass
  // `attn_mask_local_buffer == nullptr`, which still skips the global mask.
  // When `input_attn_mask_local` is present, the executor initializes and fills
  // both masks under the same guard, so the local mask must also be causal and
  // pruned from the GPU graph.
  if (signatures.input_attn_mask_local.has_value()) {
    return !IsBidirectionalMaskType(attn_params.local_type) &&
           IsPrunedBoolHostMask(attn_mask_local_buffer);
  }
  return true;
}

absl::Status FillAttentionMask(
    litert::TensorBuffer& mask, int start_timestep, int steps,
    proto::AttentionMaskType attention_mask_type,
    std::optional<absl::Span<const int>> token_ids,
    std::optional<int> sliding_window_size,
    std::optional<RingBufferAttentionMaskMode> mode) {
  return FillAttentionMaskImpl(mask, /*init_is_f16=*/std::nullopt,
                               start_timestep, steps, attention_mask_type,
                               token_ids, sliding_window_size, mode);
}

absl::Status InitializeAndFillAttentionMask(
    litert::TensorBuffer& mask, bool is_f16, int start_timestep, int steps,
    proto::AttentionMaskType attention_mask_type,
    std::optional<absl::Span<const int>> token_ids,
    std::optional<int> sliding_window_size,
    std::optional<RingBufferAttentionMaskMode> mode) {
  return FillAttentionMaskImpl(mask, /*init_is_f16=*/is_f16, start_timestep,
                               steps, attention_mask_type, token_ids,
                               sliding_window_size, mode);
}

absl::Status FillParallelDrafterAttentionMask(
    litert::TensorBuffer& mask, bool is_f16, int anchor, int num_drafts,
    std::optional<int> sliding_window_size) {
  LITERT_ASSIGN_OR_RETURN(auto mask_tensor_type, mask.TensorType());
  const auto& dims = mask_tensor_type.Layout().Dimensions();
  if (dims.size() != 4 || dims[0] != 1 || dims[1] != 1 || dims[2] < 1 ||
      dims[3] <= dims[2]) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The attention mask of a parallel drafter must have the shape "
        "[1, 1, slots, context + slots], got [",
        absl::StrJoin(dims, ", "), "]."));
  }
  const int num_slots = dims[2];
  const int row_size = dims[3];
  const int context_size = row_size - num_slots;
  if (num_drafts < 1 || num_drafts > num_slots) {
    return absl::InvalidArgumentError(
        absl::StrCat("The number of drafts must be in [1, ", num_slots,
                     "], got ", num_drafts, "."));
  }
  if (anchor < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("The anchor must not be negative, got ", anchor, "."));
  }
  if (sliding_window_size.has_value() && *sliding_window_size < 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("The sliding window size must be positive, got ",
                     *sliding_window_size, "."));
  }

  LITERT_ASSIGN_OR_RETURN(auto mask_size, mask.PackedSize());
  LITERT_ASSIGN_OR_RETURN(auto mask_lock_and_addr,
                          litert::TensorBufferScopedLock::Create(
                              mask, litert::TensorBuffer::LockMode::kWrite));
  const litert::ElementType element_type = mask_tensor_type.ElementType();
  ABSL_RETURN_IF_ERROR(InitializeAttentionMaskBuffer(
      element_type, mask_lock_and_addr.second, mask_size, is_f16));

  // The cache holds the positions up to the anchor, of which a ring keeps the
  // last `context_size`. The window of the first draft position holds that
  // position and the `window - 1` positions before it.
  int num_visible = std::min(anchor, context_size - 1) + 1;
  if (sliding_window_size.has_value()) {
    num_visible = std::min(num_visible, *sliding_window_size - 1);
  }
  // Position p is in column p % context_size, so the visible entries are the
  // columns [start_col, end_col), where a negative start wraps around to the
  // end of the ring.
  const int end_col = anchor % context_size + 1;
  const int start_col = end_col - num_visible;
  for (int row = 0; row < num_drafts; ++row) {
    const int row_offset = row * row_size;
    FillRange(element_type, mask_lock_and_addr.second,
              row_offset + std::max(start_col, 0), row_offset + end_col);
    if (start_col < 0) {
      FillRange(element_type, mask_lock_and_addr.second,
                row_offset + context_size + start_col,
                row_offset + context_size);
    }
    FillRange(element_type, mask_lock_and_addr.second,
              row_offset + context_size,
              row_offset + context_size + num_drafts);
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<ModelResources>>
BuildLiteRtCompiledModelResources(const ModelAssets& model_assets,
                                  bool enable_file_backed_model_loading,
                                  bool enable_file_backed_for_aot_npu) {
  ABSL_ASSIGN_OR_RETURN(auto format, GetFileFormat(model_assets));
  switch (format) {
    case FileFormat::TASK:
      return BuildModelResourcesFromTaskFormat(model_assets);
    case FileFormat::LITERT_LM:
      return BuildModelResourcesFromLitertLmFormat(
          model_assets, enable_file_backed_model_loading,
          enable_file_backed_for_aot_npu);
    default:
      return absl::InvalidArgumentError("Unsupported file format.");
  }
}

absl::Status GenericComputeTokenEmbeddings(
    const TensorBuffer& input_tokens, absl::Span<float> output_embeddings,
    absl::Span<float> output_ple_embeddings,
    EmbeddingLookupManager* embedding_lookup_manager,
    EmbeddingLookupManager* per_layer_embedding_lookup_manager) {
  LITERT_ASSIGN_OR_RETURN(auto input_tokens_span,
                          ReferTensorBufferAsSpan<int32_t>(input_tokens));
  const int num_tokens = input_tokens_span.size();
  if (embedding_lookup_manager == nullptr) {
    return absl::InvalidArgumentError("Embedding lookup manager is missing.");
  }
  const int embedding_dim =
      embedding_lookup_manager->GetTextEmbeddingLookup()->GetFloatsPerToken();
  auto output_buffer_type =
      embedding_lookup_manager->GetTextEmbeddingLookup()->GetOutputBufferType();
  std::vector<int32_t> dims = {num_tokens, embedding_dim};
  if (output_buffer_type.has_value()) {
    auto span_dims = output_buffer_type->Layout().Dimensions();
    dims.assign(span_dims.begin(), span_dims.end());
    dims[0] = 1;
    dims[1] = num_tokens;
  }
  auto tensor_type = MakeRankedTensorType<float>(dims);
  LITERT_ASSIGN_OR_RETURN(
      auto wrapped_embeddings,
      WrapOrCreateTensorBufferFromHostMemory(tensor_type, output_embeddings));

  ABSL_RETURN_IF_ERROR(embedding_lookup_manager->LookupPrefill(
      input_tokens_span, &wrapped_embeddings.buffer, 0 /*token_offset=*/));
  if (!wrapped_embeddings.wrapped) {
    LITERT_RETURN_IF_ERROR(wrapped_embeddings.buffer.Read(output_embeddings));
  }

  if (per_layer_embedding_lookup_manager != nullptr &&
      !output_ple_embeddings.empty()) {
    auto ple_output_buffer_type =
        per_layer_embedding_lookup_manager->GetTextEmbeddingLookup()
            ->GetOutputBufferType();
    const int ple_embedding_dim =
        per_layer_embedding_lookup_manager->GetTextEmbeddingLookup()
            ->GetFloatsPerToken();
    std::vector<int32_t> ple_dims = {num_tokens, ple_embedding_dim};
    if (ple_output_buffer_type.has_value()) {
      auto ple_span_dims = ple_output_buffer_type->Layout().Dimensions();
      ple_dims.assign(ple_span_dims.begin(), ple_span_dims.end());
      ple_dims[0] = 1;
      ple_dims[1] = num_tokens;
    }
    auto ple_tensor_type = MakeRankedTensorType<float>(ple_dims);
    LITERT_ASSIGN_OR_RETURN(auto wrapped_ple_embeddings,
                            WrapOrCreateTensorBufferFromHostMemory(
                                ple_tensor_type, output_ple_embeddings));
    ABSL_RETURN_IF_ERROR(per_layer_embedding_lookup_manager->LookupPrefill(
        input_tokens_span, &wrapped_ple_embeddings.buffer,
        0 /*token_offset=*/));
    if (!wrapped_ple_embeddings.wrapped) {
      LITERT_RETURN_IF_ERROR(
          wrapped_ple_embeddings.buffer.Read(output_ple_embeddings));
    }
  }
  return absl::OkStatus();
}

absl::Status SetCpuOptions(litert::CpuOptions& cpu_options, int num_threads) {
  cpu_options.SetNumThreads(num_threads);
  auto default_xnn_options = TfLiteXNNPackDelegateOptionsDefault();
  cpu_options.SetXNNPackFlags(
      default_xnn_options.flags |
      TFLITE_XNNPACK_DELEGATE_FLAG_DYNAMIC_FULLY_CONNECTED |
      TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_LATEST_OPERATORS);
  return absl::OkStatus();
}

absl::Status SetCommonGpuOptions(
    const ExecutorSettingsBase& executor_settings,
    litert::GpuOptions& gpu_options,
    std::optional<ActivationDataType> fallback_activation_data_type) {
#if defined(LITERT_USE_WEBGPU_ACCELERATOR)
  gpu_options.SetBackend(GpuOptions::Backend::kWebGpu);
#endif  // defined(LITERT_USE_WEBGPU_ACCELERATOR)
  gpu_options.EnableConstantTensorSharing(true);
  ActivationDataType activation_type =
      executor_settings.GetActivationDataType().has_value()
          ? executor_settings.GetActivationDataType().value()
          : fallback_activation_data_type.value_or(ActivationDataType::FLOAT32);
  if (executor_settings.IsMixedPrecisionEnabled()) {
    gpu_options.SetPrecision(GpuOptions::Precision::kFp32);
  } else if (executor_settings.UsesGpuFp16WithFp32Accum()) {
    gpu_options.SetPrecision(GpuOptions::Precision::kFp16WithFp32Accum);
  } else if (activation_type == ActivationDataType::FLOAT32) {
    gpu_options.SetPrecision(GpuOptions::Precision::kFp32);
  } else {
    // For FLOAT16, INT16, and INT8 activation data types, calculation
    // precision of the GPU delegate is set to fp16.
    gpu_options.SetPrecision(GpuOptions::Precision::kFp16);
  }
#if defined(__APPLE__)
  gpu_options.SetPreferTextureWeights(false);
  // Without Indirect Command Buffers, Metal argument buffers still incur
  // per-dispatch resource registration while adding an extra device-memory
  // pointer indirection inside each shader.
  gpu_options.SetUseMetalArgumentBuffers(false);
#else   // !__APPLE__
  gpu_options.SetPreferTextureWeights(true);
#endif  // !__APPLE__
  gpu_options.SetMadviseOriginalSharedTensors(true);
  gpu_options.SetConvertWeightsOnGpu(true);
  // "default" (unset) currently resolves to disabled.
  LrtSetGpuOptionsUseIrModel(gpu_options.Get(),
                             executor_settings.UseIrModel().value_or(false));
  return absl::OkStatus();
}

#if !defined(LITERT_DISABLE_NPU)
namespace {

// Applies `mode` to the Qualcomm HTP performance mode.
absl::Status SetQualcommPerformanceMode(NpuPerformanceMode mode,
                                        litert::Options& options) {
  using QualcommPerfMode = qualcomm::QualcommOptions::HtpPerformanceMode;

  QualcommPerfMode qualcomm_mode;
  switch (mode) {
    case NpuPerformanceMode::kVendorDefault:
      return absl::OkStatus();
    case NpuPerformanceMode::kExtremePowerSaver:
      qualcomm_mode = QualcommPerfMode::kExtremePowerSaver;
      break;
    case NpuPerformanceMode::kPowerSaver:
      qualcomm_mode = QualcommPerfMode::kPowerSaver;
      break;
    case NpuPerformanceMode::kBalanced:
      qualcomm_mode = QualcommPerfMode::kBalanced;
      break;
    case NpuPerformanceMode::kHighPerformance:
      qualcomm_mode = QualcommPerfMode::kHighPerformance;
      break;
    case NpuPerformanceMode::kSustainedHighPerformance:
      qualcomm_mode = QualcommPerfMode::kSustainedHighPerformance;
      break;
    case NpuPerformanceMode::kBurst:
      qualcomm_mode = QualcommPerfMode::kBurst;
      break;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported NPU performance mode: ", static_cast<int>(mode)));
  }

  LITERT_ASSIGN_OR_RETURN(auto& qualcomm_options,
                          options.GetOptions<qualcomm::QualcommOptions>());
  qualcomm_options.SetHtpPerformanceMode(qualcomm_mode);
  return absl::OkStatus();
}

// Applies `control` to the Qualcomm performance control mode.
absl::Status SetNpuPerformanceControl(NpuPerformanceControl control,
                                      litert::Options& options) {
  using QualcommPerfCtrlMode = qualcomm::QualcommOptions::HtpPerfCtrlMode;

  LITERT_ASSIGN_OR_RETURN(auto& qualcomm_options,
                          options.GetOptions<qualcomm::QualcommOptions>());
  // No `default:`, so that -Wswitch flags a newly added enumerator.
  switch (control) {
    case NpuPerformanceControl::kWhileLoaded:
      qualcomm_options.SetHtpPerfCtrlMode(QualcommPerfCtrlMode::kManual);
      return absl::OkStatus();
    case NpuPerformanceControl::kPerInference:
      qualcomm_options.SetHtpPerfCtrlMode(QualcommPerfCtrlMode::kAuto);
      return absl::OkStatus();
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Unsupported NPU performance control: ", static_cast<int>(control)));
}

// Applies `qualcomm_options` to the Qualcomm NPU options.
absl::Status SetQualcommOptions(const QualcommNpuOptions& qualcomm_options,
                                litert::Options& options) {
  if (!qualcomm_options.htp_context_init_acceleration) {
    return absl::OkStatus();
  }
  LITERT_ASSIGN_OR_RETURN(auto& litert_qualcomm_options,
                          options.GetOptions<qualcomm::QualcommOptions>());
  litert_qualcomm_options.SetHtpContextInitAcceleration(true);
  return absl::OkStatus();
}

// Applies `mode` to the Google Tensor NPU performance mode.
absl::Status SetGoogleTensorPerformanceMode(NpuPerformanceMode mode,
                                            litert::Options& options) {
  using GoogleTensorPerfMode =
      google_tensor::GoogleTensorOptions::PerformanceMode;

  GoogleTensorPerfMode google_tensor_mode;
  switch (mode) {
    case NpuPerformanceMode::kVendorDefault:
      return absl::OkStatus();
    case NpuPerformanceMode::kExtremePowerSaver:
      google_tensor_mode = GoogleTensorPerfMode::kExtremePowerSaver;
      break;
    case NpuPerformanceMode::kPowerSaver:
      google_tensor_mode = GoogleTensorPerfMode::kPowerSaver;
      break;
    case NpuPerformanceMode::kBalanced:
      google_tensor_mode = GoogleTensorPerfMode::kBalanced;
      break;
    case NpuPerformanceMode::kHighPerformance:
      google_tensor_mode = GoogleTensorPerfMode::kHighPerformance;
      break;
    case NpuPerformanceMode::kSustainedHighPerformance:
      google_tensor_mode = GoogleTensorPerfMode::kSustainedPerformance;
      break;
    case NpuPerformanceMode::kBurst:
      google_tensor_mode = GoogleTensorPerfMode::kBurst;
      break;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported NPU performance mode: ", static_cast<int>(mode)));
  }

  LITERT_ASSIGN_OR_RETURN(
      auto& google_tensor_options,
      options.GetOptions<google_tensor::GoogleTensorOptions>());
  google_tensor_options.SetPerformanceMode(google_tensor_mode);
  return absl::OkStatus();
}

}  // namespace

absl::Status SetQualcommNpuOptions(const NpuOptions& npu_options,
                                   litert::Options& options) {
  ABSL_RETURN_IF_ERROR(
      SetQualcommPerformanceMode(npu_options.performance_mode, options));
  ABSL_RETURN_IF_ERROR(
      SetNpuPerformanceControl(npu_options.performance_control, options));
  return SetQualcommOptions(npu_options.qualcomm_options, options);
}

absl::Status SetGoogleTensorNpuOptions(const NpuOptions& npu_options,
                                       litert::Options& options,
                                       bool set_performance_mode) {
  if (set_performance_mode) {
    ABSL_RETURN_IF_ERROR(
        SetGoogleTensorPerformanceMode(npu_options.performance_mode, options));
  }
  return absl::OkStatus();
}

absl::Status SetMediatekNpuOptions(const NpuOptions& npu_options,
                                   litert::Options& options) {
  using SdkVersion = mediatek::MediatekOptions::NeronSDKVersion;

  std::optional<SdkVersion> sdk_version;
  // No `default:`, so that -Wswitch flags a newly added enumerator.
  switch (npu_options.mediatek_options.sdk_version) {
    case MediatekSdkVersion::kDefault:
      return absl::OkStatus();
    case MediatekSdkVersion::kVersion7:
      sdk_version = SdkVersion::kVersion7;
      break;
    case MediatekSdkVersion::kVersion8:
      sdk_version = SdkVersion::kVersion8;
      break;
    case MediatekSdkVersion::kVersion9:
      sdk_version = SdkVersion::kVersion9;
      break;
  }
  if (!sdk_version.has_value()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unsupported MediaTek SDK version: ",
                     static_cast<int>(npu_options.mediatek_options.sdk_version)));
  }
  LITERT_ASSIGN_OR_RETURN(auto& litert_mediatek_options,
                          options.GetOptions<mediatek::MediatekOptions>());
  litert_mediatek_options.SetNeronSDKVersionType(*sdk_version);
  return absl::OkStatus();
}

absl::Status SetNpuOptions(const NpuOptions& npu_options,
                           litert::Options& options) {
  ABSL_RETURN_IF_ERROR(SetQualcommNpuOptions(npu_options, options));
  ABSL_RETURN_IF_ERROR(SetGoogleTensorNpuOptions(npu_options, options));
  return SetMediatekNpuOptions(npu_options, options);
}
#endif  // !defined(LITERT_DISABLE_NPU)

#if defined(LITERT_LM_APPLE_COREAI_ENABLED)
namespace {

litert::apple_coreai::AppleCoreAiOptions::ComputeUnit ToLiteRtComputeUnit(
    AppleCoreAiComputeUnit compute_unit) {
  using ComputeUnit = litert::apple_coreai::AppleCoreAiOptions::ComputeUnit;
  switch (compute_unit) {
    case AppleCoreAiComputeUnit::AUTO:
      return ComputeUnit::kAuto;
    case AppleCoreAiComputeUnit::CPU:
      return ComputeUnit::kCpu;
    case AppleCoreAiComputeUnit::GPU:
      return ComputeUnit::kGpu;
    case AppleCoreAiComputeUnit::NEURAL_ENGINE:
      return ComputeUnit::kNeuralEngine;
  }
  return ComputeUnit::kNeuralEngine;
}

}  // namespace

absl::Status SetAppleCoreAiOptions(
    const ExecutorSettingsBase& executor_settings, litert::Options& options) {
  LITERT_ASSIGN_OR_RETURN(
      auto& apple_options,
      options.GetOptions<litert::apple_coreai::AppleCoreAiOptions>());
  LITERT_RETURN_IF_ERROR(apple_options.SetComputeUnit(ToLiteRtComputeUnit(
      executor_settings.GetAppleCoreAiComputeUnit().value_or(
          AppleCoreAiComputeUnit::NEURAL_ENGINE))));
  if (const std::string& cache_dir = executor_settings.GetCacheDir();
      !cache_dir.empty() && cache_dir != ":nocache") {
    LITERT_RETURN_IF_ERROR(apple_options.SetModelCacheDirectory(cache_dir));
    LITERT_RETURN_IF_ERROR(apple_options.SetKeepModelCache(true));
  } else {
    LITERT_RETURN_IF_ERROR(apple_options.SetKeepModelCache(false));
  }
  LITERT_RETURN_IF_ERROR(
      litert::apple_coreai::UpdateAppleCoreAiOptionsFromFlags(apple_options));
  LITERT_ASSIGN_OR_RETURN(const absl::string_view model_cache_dir,
                          apple_options.GetModelCacheDirectory());
  if (!model_cache_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(std::string(model_cache_dir), ec);
    if (ec) {
      return absl::InternalError(
          absl::StrCat("Failed to create Apple CoreAI model cache directory '",
                       model_cache_dir, "': ", ec.message()));
    }
  }
  return absl::OkStatus();
}
#else
absl::Status SetAppleCoreAiOptions(
    const ExecutorSettingsBase& executor_settings, litert::Options& options) {
  return absl::OkStatus();
}
#endif  // defined(LITERT_LM_APPLE_COREAI_ENABLED)

absl::Status SetCpuCacheOptions(
    const absl::StatusOr<
        std::variant<std::string, std::shared_ptr<litert::lm::ScopedFile>>>&
        weight_cache_file,
    absl::string_view logging_prefix, litert::CpuOptions& cpu_options) {
  if (!weight_cache_file.ok()) {
    ABSL_VLOG(1) << logging_prefix << " does not use cache.";
    return absl::OkStatus();
  }

  if (std::holds_alternative<std::shared_ptr<litert::lm::ScopedFile>>(
          *weight_cache_file)) {
    auto scoped_cache_file =
        std::get<std::shared_ptr<litert::lm::ScopedFile>>(*weight_cache_file);
    if (scoped_cache_file != nullptr) {
      ABSL_ASSIGN_OR_RETURN(auto duplicated, scoped_cache_file->Duplicate());
      ABSL_ASSIGN_OR_RETURN(int fd, duplicated.Release());
      cpu_options.SetXNNPackWeightCacheFileDescriptor(fd);
      ABSL_VLOG(1) << logging_prefix
                   << " use provided cache file descriptor: " << fd;
    }
  } else if (std::holds_alternative<std::string>(*weight_cache_file)) {
    const std::string& weight_cache_path =
        std::get<std::string>(*weight_cache_file);
    cpu_options.SetXNNPackWeightCachePath(weight_cache_path.c_str());
    ABSL_VLOG(1) << logging_prefix << " use cache path: " << weight_cache_path;
  }
  return absl::OkStatus();
}

absl::Status SetGpuCacheOptions(
    const absl::StatusOr<
        std::variant<std::string, std::shared_ptr<litert::lm::ScopedFile>>>&
        weight_cache_file,
    const absl::StatusOr<
        std::variant<std::string, std::shared_ptr<litert::lm::ScopedFile>>>&
        program_cache_file,
    absl::string_view cache_key, absl::string_view logging_prefix,
    bool cache_compiled_shaders_only, litert::GpuOptions& gpu_options) {
  if (!cache_key.empty()) {
    gpu_options.SetModelCacheKey(cache_key.data());
  }
  bool serialization_dir_set = false;
  std::string cache_path;
  if (weight_cache_file.ok()) {
    if (std::holds_alternative<std::string>(*weight_cache_file)) {
      cache_path =
          std::filesystem::path(std::get<std::string>(*weight_cache_file))
              .parent_path()
              .string();
      ABSL_VLOG(1) << (logging_prefix.empty()
                           ? ""
                           : absl::StrCat(logging_prefix, ": "))
                   << "Setting serialization dir: " << cache_path;
      gpu_options.SetSerializationDir(cache_path.c_str());
      serialization_dir_set = true;
    } else {
      auto scoped_cache_file =
          std::get<std::shared_ptr<lm::ScopedFile>>(*weight_cache_file);
      ABSL_ASSIGN_OR_RETURN(auto duplicated, scoped_cache_file->Duplicate());
      ABSL_ASSIGN_OR_RETURN(int fd, duplicated.Release());
      gpu_options.SetWeightCacheFd(fd);
    }
    gpu_options.SetSerializeExternalTensors(true);
  } else {
    gpu_options.SetSerializeExternalTensors(false);
  }

  if (program_cache_file.ok()) {
    if (std::holds_alternative<std::string>(*program_cache_file)) {
      if (!serialization_dir_set) {
        cache_path =
            std::filesystem::path(std::get<std::string>(*program_cache_file))
                .parent_path()
                .string();
        ABSL_VLOG(1) << (logging_prefix.empty()
                             ? ""
                             : absl::StrCat(logging_prefix, ": "))
                     << "Setting program cache dir: " << cache_path;
        gpu_options.SetSerializationDir(cache_path.c_str());
      }
    } else {
      auto scoped_cache_file =
          std::get<std::shared_ptr<lm::ScopedFile>>(*program_cache_file);
      ABSL_ASSIGN_OR_RETURN(auto duplicated, scoped_cache_file->Duplicate());
      ABSL_ASSIGN_OR_RETURN(int fd, duplicated.Release());
      gpu_options.SetProgramCacheFd(fd);
    }
    gpu_options.CacheCompiledProgramsOnly(cache_compiled_shaders_only);
    gpu_options.SetSerializeProgramCache(true);
  } else {
    gpu_options.SetSerializeProgramCache(false);
  }
  return absl::OkStatus();
}

absl::StatusOr<GpuModelCacheData> GetGpuModelCacheData(
    const ExecutorSettingsBase& executor_settings,
    absl::string_view cache_name) {
  GpuModelCacheData cache_data;
  // Skip if cache is explicitly disabled.
  if (executor_settings.GetCacheDir() != ":nocache") {
    auto model_path = executor_settings.GetModelAssets().GetPath().value_or("");
    std::string model_basename = std::string(Basename(model_path));
    cache_data.program_cache_file = executor_settings.GetProgramCacheFile(
        absl::StrCat(cache_name, ExecutorSettingsBase::kMlDriftCacheSuffix),
        /*check_and_clean=*/true);
    cache_data.weight_cache_file = executor_settings.GetWeightCacheFile(
        absl::StrCat(cache_name,
                     ExecutorSettingsBase::kMlDriftWeightCacheSuffix),
        /*check_and_clean=*/true);
    if (!model_path.empty()) {
      absl::StatusOr<std::string> metadata_id_or =
          GetFileCacheIdentifier(model_path);
      if (!metadata_id_or.ok()) {
        // The path cannot be resolved via stat() (e.g. a virtual/relative MDD
        // path in a sandboxed process). Fall back to the model file
        // descriptor, which yields an equivalent (mtime, size) identifier via
        // fstat().
        auto model_scoped_file =
            executor_settings.GetModelAssets().GetScopedFile();
        if (model_scoped_file.ok() && *model_scoped_file != nullptr &&
            (*model_scoped_file)->IsValid()) {
          metadata_id_or = GetFileCacheIdentifier(**model_scoped_file);
        }
      }
      ABSL_ASSIGN_OR_RETURN(std::string metadata_id, std::move(metadata_id_or));
      if (cache_data.program_cache_file.ok() ||
          cache_data.weight_cache_file.ok()) {
        cache_data.cache_key =
            absl::StrCat(model_basename, cache_name, "_", metadata_id);
      }
    } else {
      // If the model path is empty, we should still set a cache key. This
      // cache key should include the file timestamp and size in order
      // to be able to detect changes in the model files.
      LITERT_ASSIGN_OR_RETURN(
          auto scoped_file, executor_settings.GetModelAssets().GetScopedFile());
      bool has_valid_program_cache_fd =
          cache_data.program_cache_file.ok() &&
          std::holds_alternative<std::shared_ptr<litert::lm::ScopedFile>>(
              *cache_data.program_cache_file);
      bool has_valid_weight_cache_fd =
          cache_data.weight_cache_file.ok() &&
          std::holds_alternative<std::shared_ptr<litert::lm::ScopedFile>>(
              *cache_data.weight_cache_file);
      if (scoped_file != nullptr &&
          (has_valid_program_cache_fd || has_valid_weight_cache_fd)) {
        LITERT_ASSIGN_OR_RETURN(std::string metadata_id,
                                GetFileCacheIdentifier(*scoped_file));
        cache_data.cache_key = absl::StrCat("fd_", metadata_id);
      }
    }
  }
  return cache_data;
}

absl::StatusOr<ExternalWeightResources> GetExternalWeightResources(
    ModelResources& resources, absl::string_view model_type_str) {
  ExternalWeightResources external_weights;

  // Determine the external buffer groups the serialized model references. When
  // the serialized model is not available (e.g. a resource format that does
  // not expose model buffers), fall back to the model's own weights group.
  std::vector<std::string> group_names;
  auto names = ReadExternalBufferGroupNames(resources, model_type_str);
  if (names.ok()) {
    group_names = std::move(*names);
  } else if (absl::IsNotFound(names.status()) ||
             absl::IsUnimplemented(names.status())) {
    group_names.emplace_back(kModelWeightGroupName);
  } else {
    return names.status();
  }

  for (const std::string& group_name : group_names) {
    absl::StatusOr<std::pair<size_t, size_t>> section_offset;
    absl::string_view other_model_type = group_name;
    if (group_name == kModelWeightGroupName) {
      section_offset = resources.GetWeightsSectionOffset(model_type_str);
    } else if (absl::ConsumePrefix(&other_model_type, kModelWeightGroupName) &&
               absl::ConsumePrefix(&other_model_type,
                                   kWeightGroupModelTypeSeparator)) {
      section_offset = resources.GetWeightsSectionOffset(other_model_type);
    } else {
      ABSL_LOG(WARNING) << "Model " << model_type_str
                        << " references unsupported external buffer group '"
                        << group_name << "'.";
      continue;
    }
    if (!section_offset.ok()) {
      if (!absl::IsNotFound(section_offset.status()) &&
          !absl::IsUnimplemented(section_offset.status())) {
        return section_offset.status();
      }
      if (group_name != kModelWeightGroupName) {
        ABSL_LOG(WARNING) << "Model " << model_type_str
                          << " references external buffer group '" << group_name
                          << "' but the model container has no matching"
                             " TFLiteWeights section.";
      }
      continue;
    }
    if (section_offset->second <= section_offset->first) {
      return absl::InvalidArgumentError(
          absl::StrCat("Model ", model_type_str,
                       " has an empty or invalid TFLiteWeights "
                       "section for external buffer group '",
                       group_name, "': [", section_offset->first, ", ",
                       section_offset->second, ")."));
    }
    external_weights.sections[group_name] = {
        section_offset->first, section_offset->second - section_offset->first};
  }
  if (external_weights.sections.empty()) {
    return external_weights;
  }

  LITERT_ASSIGN_OR_RETURN(auto scoped_file, resources.GetScopedFile());
  LITERT_ASSIGN_OR_RETURN(auto duplicated_scoped_file,
                          scoped_file.get().Duplicate());
  external_weights.scoped_file = std::move(duplicated_scoped_file);
  return external_weights;
}

absl::Status SetExternalWeightOptions(ModelResources& resources,
                                      absl::string_view model_type_str,
                                      litert::Options& compilation_options) {
  if (const auto* weight_map = resources.GetWeightInMemoryMap(model_type_str);
      weight_map != nullptr) {
    compilation_options.SetWeightInMemoryMap(weight_map);
  }
  ABSL_ASSIGN_OR_RETURN(auto external_weights,
                        GetExternalWeightResources(resources, model_type_str));
  if (!external_weights.scoped_file.has_value()) {
    return absl::OkStatus();
  }
  for (const auto& [group_name, section] : external_weights.sections) {
    ABSL_VLOG(1) << "External weights for model type " << model_type_str
                 << ", group " << group_name << ": offset " << section.offset
                 << ", length " << section.length;
  }
  LITERT_RETURN_IF_ERROR(compilation_options.SetExternalWeightScopedFile(
      *external_weights.scoped_file, external_weights.sections));
  return absl::OkStatus();
}

ModelSdpaOps GetModelSdpaOps(const tflite::Model* model) {
  ModelSdpaOps result;
  if (model == nullptr || model->subgraphs() == nullptr ||
      model->operator_codes() == nullptr) {
    return result;
  }
  const auto* opcodes = model->operator_codes();
  for (const auto* subgraph : *model->subgraphs()) {
    if (subgraph == nullptr || subgraph->operators() == nullptr) {
      continue;
    }
    for (const auto* op : *subgraph->operators()) {
      if (op == nullptr || op->opcode_index() >= opcodes->size()) {
        continue;
      }
      const auto* opcode = opcodes->Get(op->opcode_index());
      if (opcode == nullptr) continue;
      auto builtin_code =
          std::max(static_cast<int32_t>(opcode->builtin_code()),
                   static_cast<int32_t>(opcode->deprecated_builtin_code()));
      absl::string_view op_name;
      if (builtin_code == tflite::BuiltinOperator_CUSTOM) {
        if (opcode->custom_code() != nullptr) {
          op_name = opcode->custom_code()->string_view();
        }
      } else if (builtin_code == tflite::BuiltinOperator_STABLEHLO_COMPOSITE) {
        const auto* schema_params =
            op->builtin_options_2_as_StableHLOCompositeOptions();
        if (schema_params != nullptr && schema_params->name() != nullptr) {
          op_name = schema_params->name()->string_view();
        }
      }
      if (op_name == "odml.scaled_dot_product_attention" ||
          op_name == "odml.sdpa_transposed") {
        result.has_sdpa = true;
      } else if (op_name == "odml.fused_sdpa_cache_update") {
        result.has_fused_sdpa_cache_update = true;
      }
      if (result.has_sdpa && result.has_fused_sdpa_cache_update) {
        return result;
      }
    }
  }
  return result;
}

ModelSdpaOps GetModelResourcesSdpaOps(ModelResources& resources) {
  auto buffer_or = resources.GetTFLiteModelBuffer(
      proto::LlmMetadata::TF_LITE_PREFILL_DECODE);
  if (!buffer_or.ok() || buffer_or->empty()) {
    return {};
  }
  return GetModelSdpaOps(tflite::GetModel(buffer_or->data()));
}

absl::Status InitializeEmbeddingLookups(
    ::litert::Environment& env, ModelResources& resources,
    std::unique_ptr<EmbeddingLookupManager>& embedding_lookup,
    std::unique_ptr<EmbeddingLookupManager>& per_layer_embedding_lookup) {
  absl::flat_hash_map<int, const Model*> end_of_multi_modal_embedding_models;
  absl::flat_hash_map<int, EndOfMultiModalEmbedding::ExternalWeightConfig>
      end_of_multi_modal_external_weights;
  struct EndOfMultiModalModel {
    proto::LlmMetadata::TfLiteModelType model_type;
    int end_token;
  };
  constexpr std::array<EndOfMultiModalModel, 2> kEndOfMultiModalModels = {{
      {proto::LlmMetadata::TF_LITE_END_OF_AUDIO, ExecutorAudioData::kEndToken},
      {proto::LlmMetadata::TF_LITE_END_OF_VISION,
       ExecutorVisionData::kEndToken},
  }};
  for (const auto& [model_type, end_token] : kEndOfMultiModalModels) {
    if (!resources.HasTFLiteModel(model_type)) {
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(const Model* end_of_multi_modal_model,
                          resources.GetTFLiteModel(model_type));
    end_of_multi_modal_embedding_models.insert(
        {end_token, end_of_multi_modal_model});
    ABSL_ASSIGN_OR_RETURN(auto external_weights,
                          GetExternalWeightResources(resources, model_type));
    end_of_multi_modal_external_weights.emplace(
        end_token, EndOfMultiModalEmbedding::ExternalWeightConfig{
                       std::move(external_weights.scoped_file),
                       std::move(external_weights.sections),
                       resources.GetWeightInMemoryMap(model_type)});
  }

  if (resources.HasTFLiteModel(proto::LlmMetadata::TF_LITE_EMBEDDER)) {
    ABSL_ASSIGN_OR_RETURN(
        const Model* text_embedder_model,
        resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_EMBEDDER));
    ABSL_ASSIGN_OR_RETURN(auto external_weights,
                          GetExternalWeightResources(
                              resources, proto::LlmMetadata::TF_LITE_EMBEDDER));
    ABSL_ASSIGN_OR_RETURN(
        embedding_lookup,
        EmbeddingLookupManager::Create(
            env, text_embedder_model, end_of_multi_modal_embedding_models,
            /*fully_supports_multi_modal=*/true,
            /*signature_key=*/std::nullopt,
            std::move(external_weights.scoped_file),
            std::move(external_weights.sections),
            resources.GetWeightInMemoryMap(
                proto::LlmMetadata::TF_LITE_EMBEDDER),
            std::move(end_of_multi_modal_external_weights)));
  }

  // Create per layer embedding lookups from the resources.
  if (resources.HasTFLiteModel(
          proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER)) {
    ABSL_ASSIGN_OR_RETURN(const Model* per_layer_embedder_model,
                          resources.GetTFLiteModel(
                              proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER));
    ABSL_ASSIGN_OR_RETURN(
        auto external_weights,
        GetExternalWeightResources(
            resources, proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER));
    ABSL_ASSIGN_OR_RETURN(
        per_layer_embedding_lookup,
        EmbeddingLookupManager::Create(
            env, per_layer_embedder_model,
            /*fully_supports_multi_modal=*/false,
            /*signature_key=*/std::nullopt,
            std::move(external_weights.scoped_file),
            std::move(external_weights.sections),
            resources.GetWeightInMemoryMap(
                proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER)));
  }

  return absl::OkStatus();
}

void StartCompiledModelMetricsCollection(LiteRtCompiledModel compiled_model,
                                         int detail_level) {
  if (compiled_model == nullptr) {
    return;
  }
  // Triggers metrics collection for delegates (e.g., GPU, NPU) attached to the
  // compiled model.
  LiteRtCompiledModelStartMetricsCollection(compiled_model, detail_level);
}

void CollectCompiledModelMetrics(LiteRtCompiledModel compiled_model,
                                 ExecutorStats& stats,
                                 absl::string_view prefix) {
  if (compiled_model == nullptr) {
    return;
  }
  LiteRtMetrics metrics = nullptr;
  if (LiteRtCreateMetrics(&metrics) != kLiteRtStatusOk) {
    return;
  }
  absl::Cleanup metrics_cleanup = [&] { LiteRtDestroyMetrics(metrics); };

  // Stops metrics collection on attached delegates, retrieves the metrics, and
  // clears the accumulated stats on the delegates.
  if (LiteRtCompiledModelStopMetricsCollection(compiled_model, metrics) !=
      kLiteRtStatusOk) {
    return;
  }

  int num_metrics = 0;
  if (LiteRtGetNumMetrics(metrics, &num_metrics) != kLiteRtStatusOk) {
    return;
  }

  for (int i = 0; i < num_metrics; ++i) {
    LiteRtMetric metric;
    if (LiteRtGetMetric(metrics, i, &metric) != kLiteRtStatusOk) {
      continue;
    }
    std::string metric_name = prefix.empty()
                                  ? std::string(metric.name)
                                  : absl::StrCat(prefix, metric.name);
    switch (metric.value.type) {
      case kLiteRtAnyTypeInt:
        stats.Accumulate(metric_name, metric.value.int_value);
        break;
      case kLiteRtAnyTypeReal:
        stats.Accumulate(metric_name, metric.value.real_value);
        break;
      case kLiteRtAnyTypeBool:
        stats.Accumulate(metric_name,
                         metric.value.bool_value ? int64_t{1} : int64_t{0});
        break;
      default:
        ABSL_LOG(WARNING) << "Unsupported metric type for '" << metric_name
                          << "': " << metric.value.type;
        break;
    }
  }
}

}  // namespace litert::lm
