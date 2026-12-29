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

#include "omni/text2image/flux3/flux3_denoiser_stage.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <ratio>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/vendors/nvidia/cache_layout.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/nvidia_cuda_copy.h"
#include "omni/base/nvidia_npu.h"
#include "omni/base/stage.h"
#include "omni/text2image/flux2/flux2_math.h"
#include "omni/text2image/flux3/flux3_math.h"
#include "omni/text2image/io_types.h"
#include "omni/text2image/stage_dump.h"
#include "omni/text2image/text2image_math.h"
#include "omni/text2image/text_encoder_stage.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::text2image {
namespace {

absl::StatusOr<size_t> GetBufferNumElements(const TensorBuffer& buffer) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType tensor_type,
                          buffer.TensorType());
  LITERT_ASSIGN_OR_RETURN(const size_t num_elements,
                          tensor_type.Layout().NumElements());
  return num_elements;
}

absl::Status ValidateDistinctIndices(absl::Span<const size_t> indices,
                                     size_t num_buffers,
                                     absl::string_view stage_name) {
  if (num_buffers < indices.size()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s expected at least %d input buffers, got %d.", stage_name,
        indices.size(), num_buffers));
  }
  for (size_t i = 0; i < indices.size(); ++i) {
    if (indices[i] >= num_buffers) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s input index %d out of bounds for %d input buffers.", stage_name,
          indices[i], num_buffers));
    }
    for (size_t j = i + 1; j < indices.size(); ++j) {
      if (indices[i] == indices[j]) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "%s input indices must be distinct, got duplicate %d.", stage_name,
            indices[i]));
      }
    }
  }
  return absl::OkStatus();
}

constexpr int kMaxImageSize = 4096;
constexpr int kMaxPackedCh = 4096;
constexpr int kMaxDitDim = 65536;
constexpr int kMaxPromptDim = 65536;
constexpr int kMaxTextWindow = 4096;
constexpr int kMaxPadMultiple = 4096;
constexpr int kMaxSteps = 1000;
constexpr int kMaxRopeAxisDim = 4096;
constexpr size_t kMaxShardCount = 256;

absl::Status ValidateDenoiserConfig(const Flux3DenoiserConfig& config) {
  if (config.img_size <= 0 || config.img_size % 16 != 0 ||
      config.img_size > kMaxImageSize) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3DenoiserStage img_size (%d) must be a positive multiple of 16 "
        "<= %d.",
        config.img_size, kMaxImageSize));
  }
  if (config.packed_ch <= 0 || config.packed_ch > kMaxPackedCh) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3DenoiserStage packed_ch (%d) must be in [1, %d].",
        config.packed_ch, kMaxPackedCh));
  }
  if (config.dit_hidden_dim <= 0 || config.dit_hidden_dim > kMaxDitDim) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3DenoiserStage dit_hidden_dim (%d) must be in [1, %d].",
        config.dit_hidden_dim, kMaxDitDim));
  }
  if (config.prompt_dim <= 0 || config.prompt_dim > kMaxPromptDim) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3DenoiserStage prompt_dim (%d) must be in [1, %d].",
        config.prompt_dim, kMaxPromptDim));
  }
  if (config.text_window <= 0 || config.text_window > kMaxTextWindow) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3DenoiserStage text_window (%d) must be in [1, %d].",
        config.text_window, kMaxTextWindow));
  }
  if (config.pad_multiple <= 0 || config.pad_multiple > kMaxPadMultiple) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3DenoiserStage pad_multiple (%d) must be in [1, %d].",
        config.pad_multiple, kMaxPadMultiple));
  }
  if (config.steps <= 0 || config.steps > kMaxSteps) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3DenoiserStage steps (%d) must be in [1, %d].", config.steps,
        kMaxSteps));
  }
  if (!std::isfinite(config.flow_shift) || config.flow_shift <= 0.0f) {
    return absl::InvalidArgumentError(
        "Flux3DenoiserStage flow_shift must be positive finite.");
  }
  if (config.dit_rope_axes_dim.size() != 4) {
    return absl::InvalidArgumentError(
        "Flux3DenoiserStage dit_rope_axes_dim must have 4 entries.");
  }
  for (const int axis_dim : config.dit_rope_axes_dim) {
    if (axis_dim <= 0 || axis_dim % 2 != 0 || axis_dim > kMaxRopeAxisDim) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Flux3DenoiserStage dit_rope_axes_dim entries must be positive even "
          "<= %d, got %d.",
          kMaxRopeAxisDim, axis_dim));
    }
  }
  if (!std::isfinite(config.dit_rope_theta) || config.dit_rope_theta <= 0.0f) {
    return absl::InvalidArgumentError(
        "Flux3DenoiserStage dit_rope_theta must be positive finite.");
  }
  if (!std::isfinite(config.image_rope_scale) ||
      config.image_rope_scale <= 0.0f) {
    return absl::InvalidArgumentError(
        "Flux3DenoiserStage image_rope_scale must be positive finite.");
  }
  return absl::OkStatus();
}

template <typename T>
absl::Status NormalizeVectorSize(std::vector<T>& vec, size_t expected,
                                 absl::string_view label) {
  if (vec.empty()) {
    vec.resize(expected);
    return absl::OkStatus();
  }
  if (vec.size() != expected) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Flux3DenoiserStage %s count (%d) does not match "
                        "runner count (%d).",
                        label, vec.size(), expected));
  }
  return absl::OkStatus();
}

absl::Status NormalizeResourceNames(std::vector<std::string>& names,
                                    size_t expected, absl::string_view prefix) {
  if (names.empty()) {
    names.reserve(expected);
    for (size_t i = 0; i < expected; ++i) {
      names.push_back(absl::StrCat(prefix, i));
    }
    return absl::OkStatus();
  }
  if (names.size() != expected) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Flux3DenoiserStage %s* resource_names count (%d) does "
                        "not match runner count (%d).",
                        prefix, names.size(), expected));
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::unique_ptr<Flux3DenoiserStage>> Flux3DenoiserStage::Create(
    Stage<TextEncoderOutput>* absl_nonnull text_encoder, Config config,
    Runners runners) {
  return CreateForTesting(text_encoder, std::move(config), std::move(runners),
                          ::litert::nvidia::kNvidiaCudaTensorBufferType);
}

absl::StatusOr<std::unique_ptr<Flux3DenoiserStage>>
Flux3DenoiserStage::CreateForTesting(
    Stage<TextEncoderOutput>* absl_nonnull text_encoder, Config config,
    Runners runners, LiteRtTensorBufferType device_resident_buffer_type) {
  ABSL_RETURN_IF_ERROR(ValidateDenoiserConfig(config));
  if (runners.initial == nullptr || runners.final_stage == nullptr) {
    return absl::InvalidArgumentError(
        "Flux3DenoiserStage initial and final_stage runners must not be null.");
  }
  const size_t num_txt = runners.txt_mode.size();
  const size_t num_img = runners.img_mode.size();
  const size_t num_sgl = runners.single_blocks.size();
  if (num_txt > kMaxShardCount || num_img > kMaxShardCount ||
      num_sgl > kMaxShardCount) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3DenoiserStage shard counts (txt=%d, img=%d, single=%d) must not "
        "exceed %d.",
        num_txt, num_img, num_sgl, kMaxShardCount));
  }
  for (size_t i = 0; i < num_txt; ++i) {
    if (runners.txt_mode[i] == nullptr) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Flux3DenoiserStage txt_mode[%d] runner must not be null.", i));
    }
  }
  for (size_t i = 0; i < num_img; ++i) {
    if (runners.img_mode[i] == nullptr) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Flux3DenoiserStage img_mode[%d] runner must not be null.", i));
    }
  }
  for (size_t i = 0; i < num_sgl; ++i) {
    if (runners.single_blocks[i] == nullptr) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Flux3DenoiserStage single_blocks[%d] runner must not be null.", i));
    }
  }

  ABSL_RETURN_IF_ERROR(NormalizeVectorSize(config.input_indices.txt_mode,
                                           num_txt, "input_indices.txt_mode"));
  ABSL_RETURN_IF_ERROR(NormalizeVectorSize(config.input_indices.img_mode,
                                           num_img, "input_indices.img_mode"));
  ABSL_RETURN_IF_ERROR(NormalizeVectorSize(config.input_indices.single_blocks,
                                           num_sgl,
                                           "input_indices.single_blocks"));
  ABSL_RETURN_IF_ERROR(NormalizeVectorSize(config.output_names.txt_mode,
                                           num_txt, "output_names.txt_mode"));
  ABSL_RETURN_IF_ERROR(NormalizeVectorSize(config.output_names.img_mode,
                                           num_img, "output_names.img_mode"));
  ABSL_RETURN_IF_ERROR(NormalizeVectorSize(config.output_names.single_blocks,
                                           num_sgl,
                                           "output_names.single_blocks"));
  ABSL_RETURN_IF_ERROR(NormalizeResourceNames(config.resource_names.txt_mode,
                                              num_txt, "dit_txt_mode_"));
  ABSL_RETURN_IF_ERROR(NormalizeResourceNames(config.resource_names.img_mode,
                                              num_img, "dit_img_mode_"));
  ABSL_RETURN_IF_ERROR(NormalizeResourceNames(
      config.resource_names.single_blocks, num_sgl, "dit_single_block_"));

  const int grid = config.img_size / 16;
  const int64_t img_tokens64 = static_cast<int64_t>(grid) * grid;
  const int64_t txt_tokens64 = config.text_window;
  const int64_t joint_tokens64 = txt_tokens64 + img_tokens64;
  if (joint_tokens64 > std::numeric_limits<int>::max()) {
    return absl::InvalidArgumentError(
        "Flux3DenoiserStage joint token count overflows int.");
  }
  const int img_tokens = static_cast<int>(img_tokens64);
  const int txt_tokens = static_cast<int>(txt_tokens64);
  const int joint_tokens = static_cast<int>(joint_tokens64);
  const int dit_dim = config.dit_hidden_dim;
  int64_t rope_dim64 = 0;
  for (const int d : config.dit_rope_axes_dim) {
    rope_dim64 += d;
  }
  if (rope_dim64 > std::numeric_limits<int>::max()) {
    return absl::InvalidArgumentError(
        "Flux3DenoiserStage RoPE dimension overflows int.");
  }
  const int rope_dim = static_cast<int>(rope_dim64);

  const size_t latent_elems =
      static_cast<size_t>(img_tokens) * config.packed_ch;
  const size_t enc_elems = static_cast<size_t>(txt_tokens) * config.prompt_dim;
  const size_t img_hidden_elems = static_cast<size_t>(img_tokens) * dit_dim;
  const size_t txt_hidden_elems = static_cast<size_t>(txt_tokens) * dit_dim;
  const size_t txt_rope_elems = static_cast<size_t>(txt_tokens) * rope_dim;
  const size_t img_rope_elems = static_cast<size_t>(img_tokens) * rope_dim;
  const size_t joint_rope_elems = static_cast<size_t>(joint_tokens) * rope_dim;

  Buffers buffers;
  // 1. Validate `dit_initial`.
  ABSL_ASSIGN_OR_RETURN(buffers.initial_in,
                        runners.initial->CreateInputBuffers(""));
  ABSL_ASSIGN_OR_RETURN(buffers.initial_out,
                        runners.initial->CreateOutputBuffers(""));
  const auto& init_idx = config.input_indices.initial;
  const std::array<size_t, 4> init_indices = {
      init_idx.hidden, init_idx.enc, init_idx.sigma_cur, init_idx.sigma_next};
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(
      init_indices, buffers.initial_in.size(), "Flux3DenoiserStage initial"));
  if (buffers.initial_out.size() != 7) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3DenoiserStage initial expected 7 outputs, got %d.",
        buffers.initial_out.size()));
  }
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.initial_in[init_idx.hidden],
                                           latent_elems, "initial hidden"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.initial_in[init_idx.enc],
                                           enc_elems, "initial enc"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.initial_in[init_idx.sigma_cur], 1, "initial sigma_cur"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.initial_in[init_idx.sigma_next], 1, "initial sigma_next"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.initial_out[0],
                                           img_hidden_elems, "initial image"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.initial_out[1],
                                           txt_hidden_elems, "initial text"));

  ElementCounts elem_counts;
  ABSL_ASSIGN_OR_RETURN(elem_counts.img_early_mod,
                        GetBufferNumElements(buffers.initial_out[2]));
  ABSL_ASSIGN_OR_RETURN(elem_counts.txt_early_mod,
                        GetBufferNumElements(buffers.initial_out[3]));
  ABSL_ASSIGN_OR_RETURN(elem_counts.img_single_mod,
                        GetBufferNumElements(buffers.initial_out[4]));
  ABSL_ASSIGN_OR_RETURN(elem_counts.txt_single_mod,
                        GetBufferNumElements(buffers.initial_out[5]));
  ABSL_ASSIGN_OR_RETURN(elem_counts.image_temb,
                        GetBufferNumElements(buffers.initial_out[6]));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.initial_out[2], elem_counts.img_early_mod, "img_early_mod"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.initial_out[3], elem_counts.txt_early_mod, "txt_early_mod"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.initial_out[4], elem_counts.img_single_mod, "img_single_mod"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.initial_out[5], elem_counts.txt_single_mod, "txt_single_mod"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.initial_out[6], elem_counts.image_temb, "image_temb"));

  // 2. Validate `dit_txt_mode_*`.
  buffers.txt_mode_in.resize(num_txt);
  buffers.txt_mode_out.resize(num_txt);
  for (size_t i = 0; i < num_txt; ++i) {
    const std::string label = absl::StrCat("Flux3DenoiserStage txt_mode_", i);
    ABSL_ASSIGN_OR_RETURN(buffers.txt_mode_in[i],
                          runners.txt_mode[i]->CreateInputBuffers(""));
    ABSL_ASSIGN_OR_RETURN(buffers.txt_mode_out[i],
                          runners.txt_mode[i]->CreateOutputBuffers(""));
    const auto& idx = config.input_indices.txt_mode[i];
    const std::array<size_t, 5> idxs = {idx.text, idx.txt_early_mod, idx.cos,
                                        idx.sin, idx.txt_mask};
    ABSL_RETURN_IF_ERROR(
        ValidateDistinctIndices(idxs, buffers.txt_mode_in[i].size(), label));
    if (buffers.txt_mode_out[i].size() != 1) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s expected 1 output, got %d.", label,
          buffers.txt_mode_out[i].size()));
    }
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.txt_mode_in[i][idx.text], txt_hidden_elems,
        absl::StrCat(label, " text")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.txt_mode_in[i][idx.txt_early_mod], elem_counts.txt_early_mod,
        absl::StrCat(label, " txt_early_mod")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.txt_mode_in[i][idx.cos],
                                             txt_rope_elems,
                                             absl::StrCat(label, " cos")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.txt_mode_in[i][idx.sin],
                                             txt_rope_elems,
                                             absl::StrCat(label, " sin")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.txt_mode_in[i][idx.txt_mask], static_cast<size_t>(txt_tokens),
        absl::StrCat(label, " txt_mask")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.txt_mode_out[i][0],
                                             txt_hidden_elems,
                                             absl::StrCat(label, " output")));
  }

  // 3. Validate `dit_img_mode_*`.
  buffers.img_mode_in.resize(num_img);
  buffers.img_mode_out.resize(num_img);
  for (size_t i = 0; i < num_img; ++i) {
    const std::string label = absl::StrCat("Flux3DenoiserStage img_mode_", i);
    ABSL_ASSIGN_OR_RETURN(buffers.img_mode_in[i],
                          runners.img_mode[i]->CreateInputBuffers(""));
    ABSL_ASSIGN_OR_RETURN(buffers.img_mode_out[i],
                          runners.img_mode[i]->CreateOutputBuffers(""));
    const auto& idx = config.input_indices.img_mode[i];
    const std::array<size_t, 4> idxs = {idx.image, idx.img_early_mod, idx.cos,
                                        idx.sin};
    ABSL_RETURN_IF_ERROR(
        ValidateDistinctIndices(idxs, buffers.img_mode_in[i].size(), label));
    if (buffers.img_mode_out[i].size() != 1) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s expected 1 output, got %d.", label,
          buffers.img_mode_out[i].size()));
    }
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.img_mode_in[i][idx.image], img_hidden_elems,
        absl::StrCat(label, " image")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.img_mode_in[i][idx.img_early_mod], elem_counts.img_early_mod,
        absl::StrCat(label, " img_early_mod")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.img_mode_in[i][idx.cos],
                                             img_rope_elems,
                                             absl::StrCat(label, " cos")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.img_mode_in[i][idx.sin],
                                             img_rope_elems,
                                             absl::StrCat(label, " sin")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.img_mode_out[i][0],
                                             img_hidden_elems,
                                             absl::StrCat(label, " output")));
  }

  // 4. Validate `dit_single_block_*`.
  buffers.single_in.resize(num_sgl);
  buffers.single_out.resize(num_sgl);
  for (size_t i = 0; i < num_sgl; ++i) {
    const std::string label =
        absl::StrCat("Flux3DenoiserStage single_block_", i);
    ABSL_ASSIGN_OR_RETURN(buffers.single_in[i],
                          runners.single_blocks[i]->CreateInputBuffers(""));
    ABSL_ASSIGN_OR_RETURN(buffers.single_out[i],
                          runners.single_blocks[i]->CreateOutputBuffers(""));
    const auto& idx = config.input_indices.single_blocks[i];
    const std::array<size_t, 7> idxs = {idx.image,          idx.text,
                                        idx.img_single_mod, idx.txt_single_mod,
                                        idx.cos,            idx.sin,
                                        idx.joint_mask};
    ABSL_RETURN_IF_ERROR(
        ValidateDistinctIndices(idxs, buffers.single_in[i].size(), label));
    if (buffers.single_out[i].size() != 2) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s expected 2 outputs, got %d.", label,
          buffers.single_out[i].size()));
    }
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.single_in[i][idx.image],
                                             img_hidden_elems,
                                             absl::StrCat(label, " image")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.single_in[i][idx.text],
                                             txt_hidden_elems,
                                             absl::StrCat(label, " text")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.single_in[i][idx.img_single_mod], elem_counts.img_single_mod,
        absl::StrCat(label, " img_single_mod")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.single_in[i][idx.txt_single_mod], elem_counts.txt_single_mod,
        absl::StrCat(label, " txt_single_mod")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.single_in[i][idx.cos],
                                             joint_rope_elems,
                                             absl::StrCat(label, " cos")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.single_in[i][idx.sin],
                                             joint_rope_elems,
                                             absl::StrCat(label, " sin")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.single_in[i][idx.joint_mask], static_cast<size_t>(joint_tokens),
        absl::StrCat(label, " joint_mask")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.single_out[i][0], img_hidden_elems,
        absl::StrCat(label, " image output")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.single_out[i][1], txt_hidden_elems,
        absl::StrCat(label, " text output")));
  }

  // 5. Validate `dit_final`.
  ABSL_ASSIGN_OR_RETURN(buffers.final_in,
                        runners.final_stage->CreateInputBuffers(""));
  ABSL_ASSIGN_OR_RETURN(buffers.final_out,
                        runners.final_stage->CreateOutputBuffers(""));
  const auto& final_idx = config.input_indices.final_stage;
  const std::array<size_t, 2> final_indices = {final_idx.image,
                                               final_idx.image_temb};
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(
      final_indices, buffers.final_in.size(), "Flux3DenoiserStage final"));
  if (buffers.final_out.size() != 1) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3DenoiserStage final expected 1 output, got %d.",
        buffers.final_out.size()));
  }
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.final_in[final_idx.image],
                                           img_hidden_elems, "final image"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.final_in[final_idx.image_temb], elem_counts.image_temb,
      "final image_temb"));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(buffers.final_out[0], latent_elems, "final output"));

  // 6. Wire CUDA device-resident buffer links when enabled.
  DeviceResidentLinks links;
  links.txt_text_from_prev.assign(num_txt, false);
  links.txt_mod_from_initial.assign(num_txt, false);
  links.txt_mask_shared_with_first.assign(num_txt, false);
  links.img_image_from_prev.assign(num_img, false);
  links.img_mod_from_initial.assign(num_img, false);
  links.single_image_from_prev.assign(num_sgl, false);
  links.single_text_from_prev.assign(num_sgl, false);
  links.single_img_mod_from_initial.assign(num_sgl, false);
  links.single_txt_mod_from_initial.assign(num_sgl, false);
  links.single_mask_shared_with_first.assign(num_sgl, false);

  std::vector<bool> txt_cos_shared(num_txt, false);
  std::vector<bool> txt_sin_shared(num_txt, false);
  std::vector<bool> img_cos_shared(num_img, false);
  std::vector<bool> img_sin_shared(num_img, false);
  std::vector<bool> sgl_cos_shared(num_sgl, false);
  std::vector<bool> sgl_sin_shared(num_sgl, false);

  if (IsNvidiaOmniDeviceResidentEnabled()) {
    for (size_t i = 0; i < num_txt; ++i) {
      const auto& idx = config.input_indices.txt_mode[i];
      const TensorBuffer& src_txt =
          (i == 0) ? buffers.initial_out[1] : buffers.txt_mode_out[i - 1][0];
      links.txt_text_from_prev[i] = TryLinkDeviceBuffers(
          src_txt, buffers.txt_mode_in[i][idx.text],
          device_resident_buffer_type);
      links.txt_mod_from_initial[i] = TryLinkDeviceBuffers(
          buffers.initial_out[3], buffers.txt_mode_in[i][idx.txt_early_mod],
          device_resident_buffer_type);
      if (i > 0) {
        const auto& idx0 = config.input_indices.txt_mode[0];
        txt_cos_shared[i] = TryLinkDeviceBuffers(
            buffers.txt_mode_in[0][idx0.cos], buffers.txt_mode_in[i][idx.cos],
            device_resident_buffer_type);
        txt_sin_shared[i] = TryLinkDeviceBuffers(
            buffers.txt_mode_in[0][idx0.sin], buffers.txt_mode_in[i][idx.sin],
            device_resident_buffer_type);
        links.txt_mask_shared_with_first[i] = TryLinkDeviceBuffers(
            buffers.txt_mode_in[0][idx0.txt_mask],
            buffers.txt_mode_in[i][idx.txt_mask], device_resident_buffer_type);
      }
    }
    for (size_t i = 0; i < num_img; ++i) {
      const auto& idx = config.input_indices.img_mode[i];
      const TensorBuffer& src_img =
          (i == 0) ? buffers.initial_out[0] : buffers.img_mode_out[i - 1][0];
      links.img_image_from_prev[i] = TryLinkDeviceBuffers(
          src_img, buffers.img_mode_in[i][idx.image],
          device_resident_buffer_type);
      links.img_mod_from_initial[i] = TryLinkDeviceBuffers(
          buffers.initial_out[2], buffers.img_mode_in[i][idx.img_early_mod],
          device_resident_buffer_type);
      if (i > 0) {
        const auto& idx0 = config.input_indices.img_mode[0];
        img_cos_shared[i] = TryLinkDeviceBuffers(
            buffers.img_mode_in[0][idx0.cos], buffers.img_mode_in[i][idx.cos],
            device_resident_buffer_type);
        img_sin_shared[i] = TryLinkDeviceBuffers(
            buffers.img_mode_in[0][idx0.sin], buffers.img_mode_in[i][idx.sin],
            device_resident_buffer_type);
      }
    }
    for (size_t i = 0; i < num_sgl; ++i) {
      const auto& idx = config.input_indices.single_blocks[i];
      const TensorBuffer& src_img =
          (i > 0)
              ? buffers.single_out[i - 1][0]
              : (num_img > 0 ? buffers.img_mode_out.back()[0]
                             : buffers.initial_out[0]);
      const TensorBuffer& src_txt =
          (i > 0)
              ? buffers.single_out[i - 1][1]
              : (num_txt > 0 ? buffers.txt_mode_out.back()[0]
                             : buffers.initial_out[1]);
      links.single_image_from_prev[i] = TryLinkDeviceBuffers(
          src_img, buffers.single_in[i][idx.image],
          device_resident_buffer_type);
      links.single_text_from_prev[i] = TryLinkDeviceBuffers(
          src_txt, buffers.single_in[i][idx.text], device_resident_buffer_type);
      links.single_img_mod_from_initial[i] = TryLinkDeviceBuffers(
          buffers.initial_out[4], buffers.single_in[i][idx.img_single_mod],
          device_resident_buffer_type);
      links.single_txt_mod_from_initial[i] = TryLinkDeviceBuffers(
          buffers.initial_out[5], buffers.single_in[i][idx.txt_single_mod],
          device_resident_buffer_type);
      if (i > 0) {
        const auto& idx0 = config.input_indices.single_blocks[0];
        sgl_cos_shared[i] = TryLinkDeviceBuffers(
            buffers.single_in[0][idx0.cos], buffers.single_in[i][idx.cos],
            device_resident_buffer_type);
        sgl_sin_shared[i] = TryLinkDeviceBuffers(
            buffers.single_in[0][idx0.sin], buffers.single_in[i][idx.sin],
            device_resident_buffer_type);
        links.single_mask_shared_with_first[i] = TryLinkDeviceBuffers(
            buffers.single_in[0][idx0.joint_mask],
            buffers.single_in[i][idx.joint_mask], device_resident_buffer_type);
      }
    }
    const TensorBuffer& final_img_src =
        (num_sgl > 0)
            ? buffers.single_out.back()[0]
            : (num_img > 0 ? buffers.img_mode_out.back()[0]
                           : buffers.initial_out[0]);
    links.final_image_from_prev = TryLinkDeviceBuffers(
        final_img_src, buffers.final_in[final_idx.image],
        device_resident_buffer_type);
    links.final_temb_from_initial = TryLinkDeviceBuffers(
        buffers.initial_out[6], buffers.final_in[final_idx.image_temb],
        device_resident_buffer_type);
  }

  // 7. Precompute static 4D axial RoPE tables and write once.
  const std::vector<float> txt_ids = BuildTextPositionIds(txt_tokens);
  ABSL_ASSIGN_OR_RETURN(
      const std::vector<float> img_ids,
      BuildScaledImagePositionIds(grid, grid, config.image_rope_scale));
  ABSL_ASSIGN_OR_RETURN(
      const auto txt_rope,
      BuildMultiAxisRotaryPosEmbed(txt_ids, txt_tokens,
                                   config.dit_rope_axes_dim,
                                   config.dit_rope_theta));
  ABSL_ASSIGN_OR_RETURN(
      const auto img_rope,
      BuildMultiAxisRotaryPosEmbed(img_ids, img_tokens,
                                   config.dit_rope_axes_dim,
                                   config.dit_rope_theta));

  std::vector<float> joint_cos;
  joint_cos.reserve(joint_rope_elems);
  joint_cos.insert(joint_cos.end(), txt_rope.first.begin(),
                   txt_rope.first.end());
  joint_cos.insert(joint_cos.end(), img_rope.first.begin(),
                   img_rope.first.end());
  std::vector<float> joint_sin;
  joint_sin.reserve(joint_rope_elems);
  joint_sin.insert(joint_sin.end(), txt_rope.second.begin(),
                   txt_rope.second.end());
  joint_sin.insert(joint_sin.end(), img_rope.second.begin(),
                   img_rope.second.end());

  for (size_t i = 0; i < num_txt; ++i) {
    const auto& idx = config.input_indices.txt_mode[i];
    if (!txt_cos_shared[i]) {
      LITERT_RETURN_IF_ERROR(buffers.txt_mode_in[i][idx.cos].Write<float>(
          absl::MakeConstSpan(txt_rope.first)));
    }
    if (!txt_sin_shared[i]) {
      LITERT_RETURN_IF_ERROR(buffers.txt_mode_in[i][idx.sin].Write<float>(
          absl::MakeConstSpan(txt_rope.second)));
    }
  }
  for (size_t i = 0; i < num_img; ++i) {
    const auto& idx = config.input_indices.img_mode[i];
    if (!img_cos_shared[i]) {
      LITERT_RETURN_IF_ERROR(buffers.img_mode_in[i][idx.cos].Write<float>(
          absl::MakeConstSpan(img_rope.first)));
    }
    if (!img_sin_shared[i]) {
      LITERT_RETURN_IF_ERROR(buffers.img_mode_in[i][idx.sin].Write<float>(
          absl::MakeConstSpan(img_rope.second)));
    }
  }
  for (size_t i = 0; i < num_sgl; ++i) {
    const auto& idx = config.input_indices.single_blocks[i];
    if (!sgl_cos_shared[i]) {
      LITERT_RETURN_IF_ERROR(buffers.single_in[i][idx.cos].Write<float>(
          absl::MakeConstSpan(joint_cos)));
    }
    if (!sgl_sin_shared[i]) {
      LITERT_RETURN_IF_ERROR(buffers.single_in[i][idx.sin].Write<float>(
          absl::MakeConstSpan(joint_sin)));
    }
  }

  std::shared_ptr<DeviceBufferHandover> prompt_embeds_handover;
  if (IsNvidiaOmniDeviceResidentEnabled() &&
      TryGetDeviceBufferAddress(buffers.initial_in[init_idx.enc],
                                enc_elems * sizeof(float),
                                device_resident_buffer_type) != 0) {
    if (auto handover =
            DeviceBufferHandover::Create(buffers.initial_in[init_idx.enc]);
        handover.ok()) {
      prompt_embeds_handover = std::move(*handover);
    }
  }

  return absl::WrapUnique(new Flux3DenoiserStage(
      text_encoder, std::move(config), std::move(runners), std::move(buffers),
      elem_counts, std::move(links), std::move(prompt_embeds_handover)));
}

Flux3DenoiserStage::Flux3DenoiserStage(
    Stage<TextEncoderOutput>* absl_nonnull text_encoder, Config config,
    Runners runners, Buffers buffers, ElementCounts elem_counts,
    DeviceResidentLinks device_links,
    std::shared_ptr<DeviceBufferHandover> prompt_embeds_handover)
    : text_encoder_(*text_encoder),
      config_(std::move(config)),
      runners_(std::move(runners)),
      buffers_(std::move(buffers)),
      elem_counts_(elem_counts),
      device_links_(std::move(device_links)),
      prompt_embeds_handover_(std::move(prompt_embeds_handover)) {}

bool Flux3DenoiserStage::NeedScheduleInternal() const {
  return text_encoder_.HasOutput();
}

absl::Status Flux3DenoiserStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  auto cond = text_encoder_.GetOutput();
  if (absl::IsNotFound(cond.status())) {
    return absl::OkStatus();
  }
  if (!cond.ok()) {
    return cond.status();
  }

  DeviceBufferHandover::Lease prompt_device_lease =
      std::move(cond->prompt_embeds_device_lease);
  DeviceBufferHandover::FlightToken prompt_flight_token =
      std::move(cond->prompt_embeds_flight_token);
  absl::Cleanup release_prompt_handles = [&prompt_device_lease,
                                          &prompt_flight_token] {
    prompt_device_lease.reset();
    prompt_flight_token.reset();
  };
  const bool prompt_embeds_on_device =
      prompt_embeds_handover_ != nullptr &&
      cond->prompt_embeds_device_target == prompt_embeds_handover_.get() &&
      prompt_device_lease != nullptr;

  bool enc_host_write_pending = false;
  // Declared AFTER `release_prompt_handles` so LIFO teardown marks the handover
  // dirty while it is still marked in-flight. Avoid calling `TensorBuffer::Clear`
  // here because its `Lock`/`Unlock` fallback can re-dirty deferred CUDA host
  // cache state; instead force the next prompt onto the host path until a
  // successful step-0 `Run()` consumes the host write and clears the flag.
  absl::Cleanup clear_dirty_enc = [&] {
    if (!enc_host_write_pending || prompt_embeds_handover_ == nullptr) {
      return;
    }
    prompt_embeds_handover_->MarkHostWriteDirty(true);
  };

  const int grid = config_.img_size / 16;
  const int img_tokens = grid * grid;
  const int txt_tokens = config_.text_window;
  const int dit_dim = config_.dit_hidden_dim;
  const size_t enc_elems = static_cast<size_t>(txt_tokens) * config_.prompt_dim;
  if (!prompt_embeds_on_device && cond->prompt_embeds.size() != enc_elems) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3DenoiserStage prompt_embeds size (%d) does not match expected "
        "(%d).",
        cond->prompt_embeds.size(), enc_elems));
  }

  const int steps = cond->metadata.num_inference_steps > 0
                        ? cond->metadata.num_inference_steps
                        : config_.steps;
  if (steps <= 0 || steps > kMaxSteps) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3DenoiserStage steps (%d) must be in [1, %d].", steps, kMaxSteps));
  }
  const uint64_t seed =
      (cond->metadata.has_explicit_seed || cond->metadata.seed > 0)
          ? cond->metadata.seed
          : config_.default_seed;
  ABSL_ASSIGN_OR_RETURN(const std::vector<float> sigmas,
                        ComputeFlux3FlowMatchSigmas(steps, config_.flow_shift));

  const auto& init_idx = config_.input_indices.initial;
  int real_len = cond->active_len;
  if (real_len <= 0) {
    if (prompt_embeds_on_device) {
      LITERT_ASSIGN_OR_RETURN(auto enc_lock,
                              TensorBufferScopedLock::Create<const float>(
                                  buffers_.initial_in[init_idx.enc],
                                  TensorBuffer::LockMode::kRead));
      ABSL_ASSIGN_OR_RETURN(real_len,
                            CountActiveCaptionTokens(
                                absl::MakeConstSpan(enc_lock.second, enc_elems),
                                txt_tokens, config_.prompt_dim));
    } else {
      ABSL_ASSIGN_OR_RETURN(
          real_len, CountActiveCaptionTokens(cond->prompt_embeds, txt_tokens,
                                             config_.prompt_dim));
    }
  }
  ABSL_ASSIGN_OR_RETURN(const int natural_window,
                        ComputeFlux3NaturalWindow(
                            real_len, config_.pad_multiple, txt_tokens));

  const size_t num_txt = runners_.txt_mode.size();
  const size_t num_img = runners_.img_mode.size();
  const size_t num_sgl = runners_.single_blocks.size();
  if (natural_window != last_natural_window_) {
    // Invalidate before writing so a partial write error forces a full rewrite
    // on the next image.
    last_natural_window_ = -1;
    ABSL_ASSIGN_OR_RETURN(
        const std::vector<float> txt_mask,
        BuildFlux3StaticWindowTextMask(txt_tokens, natural_window));
    ABSL_ASSIGN_OR_RETURN(const std::vector<float> joint_mask,
                          BuildFlux3StaticWindowJointMask(
                              txt_tokens, natural_window, img_tokens));
    for (size_t i = 0; i < num_txt; ++i) {
      if (!device_links_.txt_mask_shared_with_first[i]) {
        const auto& idx = config_.input_indices.txt_mode[i];
        LITERT_RETURN_IF_ERROR(
            buffers_.txt_mode_in[i][idx.txt_mask].Write<float>(
                absl::MakeConstSpan(txt_mask)));
      }
    }
    for (size_t i = 0; i < num_sgl; ++i) {
      if (!device_links_.single_mask_shared_with_first[i]) {
        const auto& idx = config_.input_indices.single_blocks[i];
        LITERT_RETURN_IF_ERROR(
            buffers_.single_in[i][idx.joint_mask].Write<float>(
                absl::MakeConstSpan(joint_mask)));
      }
    }
    last_natural_window_ = natural_window;
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<float> lat,
      ResolveInitialPackedLatents(cond->metadata, grid, grid, config_.packed_ch,
                                  seed));
  const size_t latent_elems = lat.size();

  std::shared_ptr<StageDumpContext> stage_dump = cond->stage_dump;
  if (stage_dump == nullptr && !cond->metadata.stage_dump_dir.empty()) {
    stage_dump = std::make_shared<StageDumpContext>(
        cond->metadata.stage_dump_dir, cond->metadata.stage_dump_image_index);
  }
  if (stage_dump != nullptr) {
    ABSL_RETURN_IF_ERROR(
        stage_dump->DumpInitLatent(lat, img_tokens, config_.packed_ch));
  }

  bool need_host_img_early_mod = false;
  for (const bool linked : device_links_.img_mod_from_initial) {
    need_host_img_early_mod = need_host_img_early_mod || !linked;
  }
  bool need_host_txt_early_mod = false;
  for (const bool linked : device_links_.txt_mod_from_initial) {
    need_host_txt_early_mod = need_host_txt_early_mod || !linked;
  }
  bool need_host_img_single_mod = false;
  for (const bool linked : device_links_.single_img_mod_from_initial) {
    need_host_img_single_mod = need_host_img_single_mod || !linked;
  }
  bool need_host_txt_single_mod = false;
  for (const bool linked : device_links_.single_txt_mod_from_initial) {
    need_host_txt_single_mod = need_host_txt_single_mod || !linked;
  }
  const bool need_host_image_temb = !device_links_.final_temb_from_initial;
  const bool need_host_initial_image =
      (num_img > 0)
          ? !device_links_.img_image_from_prev[0]
          : (num_sgl > 0 ? !device_links_.single_image_from_prev[0]
                         : !device_links_.final_image_from_prev);
  const bool need_host_initial_text =
      (num_txt > 0)
          ? !device_links_.txt_text_from_prev[0]
          : (num_sgl > 0 ? !device_links_.single_text_from_prev[0] : false);
  bool need_host_image = !device_links_.final_image_from_prev;
  for (const bool linked : device_links_.img_image_from_prev) {
    need_host_image = need_host_image || !linked;
  }
  for (const bool linked : device_links_.single_image_from_prev) {
    need_host_image = need_host_image || !linked;
  }
  bool need_host_text = false;
  for (const bool linked : device_links_.txt_text_from_prev) {
    need_host_text = need_host_text || !linked;
  }
  for (const bool linked : device_links_.single_text_from_prev) {
    need_host_text = need_host_text || !linked;
  }

  const size_t img_hidden_elems = static_cast<size_t>(img_tokens) * dit_dim;
  const size_t txt_hidden_elems = static_cast<size_t>(txt_tokens) * dit_dim;
  std::vector<float> image(need_host_image ? img_hidden_elems : 0, 0.0f);
  std::vector<float> text(need_host_text ? txt_hidden_elems : 0, 0.0f);
  std::vector<float> img_early_mod(
      need_host_img_early_mod ? elem_counts_.img_early_mod : 0, 0.0f);
  std::vector<float> txt_early_mod(
      need_host_txt_early_mod ? elem_counts_.txt_early_mod : 0, 0.0f);
  std::vector<float> img_single_mod(
      need_host_img_single_mod ? elem_counts_.img_single_mod : 0, 0.0f);
  std::vector<float> txt_single_mod(
      need_host_txt_single_mod ? elem_counts_.txt_single_mod : 0, 0.0f);
  std::vector<float> image_temb(
      need_host_image_temb ? elem_counts_.image_temb : 0, 0.0f);

  ImageGenTiming timing = cond->timing.value_or(ImageGenTiming{});
  timing.img_size = config_.img_size;
  timing.steps = steps;
  timing.seed = seed;
  timing.denoise_step_ms.clear();
  timing.denoise_step_ms.reserve(steps);

  for (int step = 0; step < steps; ++step) {
    const auto step_start = std::chrono::steady_clock::now();
    const float sigma_cur = sigmas[static_cast<size_t>(step)];
    const float sigma_next = sigmas[static_cast<size_t>(step) + 1];

    // 1. `dit_initial`. Defer the host `enc` write to step 0 right before
    // `Run()` so setup failures cannot leave deferred `host_dirty_` state
    // unconsumed.
    LITERT_RETURN_IF_ERROR(buffers_.initial_in[init_idx.hidden].Write<float>(
        absl::MakeConstSpan(lat)));
    LITERT_RETURN_IF_ERROR(buffers_.initial_in[init_idx.sigma_cur].Write<float>(
        absl::MakeConstSpan(&sigma_cur, 1)));
    LITERT_RETURN_IF_ERROR(
        buffers_.initial_in[init_idx.sigma_next].Write<float>(
            absl::MakeConstSpan(&sigma_next, 1)));
    if (step == 0 && !prompt_embeds_on_device) {
      enc_host_write_pending = true;
      LITERT_RETURN_IF_ERROR(buffers_.initial_in[init_idx.enc].Write<float>(
          absl::MakeConstSpan(cond->prompt_embeds)));
    }
    ABSL_RETURN_IF_ERROR(
        runners_.initial->Run("", buffers_.initial_in, buffers_.initial_out));
    if (step == 0 && !prompt_embeds_on_device) {
      enc_host_write_pending = false;
      if (prompt_embeds_handover_ != nullptr) {
        prompt_embeds_handover_->MarkHostWriteDirty(false);
      }
    }
    if (stage_dump != nullptr) {
      ABSL_RETURN_IF_ERROR(stage_dump->DumpGraphOutputs(
          config_.resource_names.initial, config_.output_names.initial,
          absl::MakeSpan(buffers_.initial_out)));
    }

    if (need_host_initial_image) {
      LITERT_RETURN_IF_ERROR(
          buffers_.initial_out[0].Read<float>(absl::MakeSpan(image)));
    }
    if (need_host_initial_text) {
      LITERT_RETURN_IF_ERROR(
          buffers_.initial_out[1].Read<float>(absl::MakeSpan(text)));
    }
    if (need_host_img_early_mod) {
      LITERT_RETURN_IF_ERROR(
          buffers_.initial_out[2].Read<float>(absl::MakeSpan(img_early_mod)));
    }
    if (need_host_txt_early_mod) {
      LITERT_RETURN_IF_ERROR(
          buffers_.initial_out[3].Read<float>(absl::MakeSpan(txt_early_mod)));
    }
    if (need_host_img_single_mod) {
      LITERT_RETURN_IF_ERROR(
          buffers_.initial_out[4].Read<float>(absl::MakeSpan(img_single_mod)));
    }
    if (need_host_txt_single_mod) {
      LITERT_RETURN_IF_ERROR(
          buffers_.initial_out[5].Read<float>(absl::MakeSpan(txt_single_mod)));
    }
    if (!device_links_.final_temb_from_initial) {
      LITERT_RETURN_IF_ERROR(
          buffers_.initial_out[6].Read<float>(absl::MakeSpan(image_temb)));
    }

    // 2. `dit_txt_mode_*` (runs every step).
    for (size_t i = 0; i < num_txt; ++i) {
      const auto& idx = config_.input_indices.txt_mode[i];
      if (!device_links_.txt_text_from_prev[i]) {
        LITERT_RETURN_IF_ERROR(
            buffers_.txt_mode_in[i][idx.text].Write<float>(
                absl::MakeConstSpan(text)));
      }
      if (!device_links_.txt_mod_from_initial[i]) {
        LITERT_RETURN_IF_ERROR(
            buffers_.txt_mode_in[i][idx.txt_early_mod].Write<float>(
                absl::MakeConstSpan(txt_early_mod)));
      }
      ABSL_RETURN_IF_ERROR(runners_.txt_mode[i]->Run(
          "", buffers_.txt_mode_in[i], buffers_.txt_mode_out[i]));
      if (stage_dump != nullptr) {
        ABSL_RETURN_IF_ERROR(stage_dump->DumpGraphOutputs(
            config_.resource_names.txt_mode[i],
            config_.output_names.txt_mode[i],
            absl::MakeSpan(buffers_.txt_mode_out[i])));
      }
      const bool next_needs_host_text =
          (i + 1 < num_txt)
              ? !device_links_.txt_text_from_prev[i + 1]
              : (num_sgl > 0 ? !device_links_.single_text_from_prev[0] : false);
      if (next_needs_host_text) {
        LITERT_RETURN_IF_ERROR(
            buffers_.txt_mode_out[i][0].Read<float>(absl::MakeSpan(text)));
      }
    }

    // 3. `dit_img_mode_*`.
    for (size_t i = 0; i < num_img; ++i) {
      const auto& idx = config_.input_indices.img_mode[i];
      if (!device_links_.img_image_from_prev[i]) {
        LITERT_RETURN_IF_ERROR(
            buffers_.img_mode_in[i][idx.image].Write<float>(
                absl::MakeConstSpan(image)));
      }
      if (!device_links_.img_mod_from_initial[i]) {
        LITERT_RETURN_IF_ERROR(
            buffers_.img_mode_in[i][idx.img_early_mod].Write<float>(
                absl::MakeConstSpan(img_early_mod)));
      }
      ABSL_RETURN_IF_ERROR(runners_.img_mode[i]->Run(
          "", buffers_.img_mode_in[i], buffers_.img_mode_out[i]));
      if (stage_dump != nullptr) {
        ABSL_RETURN_IF_ERROR(stage_dump->DumpGraphOutputs(
            config_.resource_names.img_mode[i],
            config_.output_names.img_mode[i],
            absl::MakeSpan(buffers_.img_mode_out[i])));
      }
      const bool next_needs_host_img =
          (i + 1 < num_img)
              ? !device_links_.img_image_from_prev[i + 1]
              : (num_sgl > 0 ? !device_links_.single_image_from_prev[0]
                             : !device_links_.final_image_from_prev);
      if (next_needs_host_img) {
        LITERT_RETURN_IF_ERROR(
            buffers_.img_mode_out[i][0].Read<float>(absl::MakeSpan(image)));
      }
    }

    // 4. `dit_single_block_*`.
    for (size_t i = 0; i < num_sgl; ++i) {
      const auto& idx = config_.input_indices.single_blocks[i];
      if (!device_links_.single_image_from_prev[i]) {
        LITERT_RETURN_IF_ERROR(buffers_.single_in[i][idx.image].Write<float>(
            absl::MakeConstSpan(image)));
      }
      if (!device_links_.single_text_from_prev[i]) {
        LITERT_RETURN_IF_ERROR(buffers_.single_in[i][idx.text].Write<float>(
            absl::MakeConstSpan(text)));
      }
      if (!device_links_.single_img_mod_from_initial[i]) {
        LITERT_RETURN_IF_ERROR(
            buffers_.single_in[i][idx.img_single_mod].Write<float>(
                absl::MakeConstSpan(img_single_mod)));
      }
      if (!device_links_.single_txt_mod_from_initial[i]) {
        LITERT_RETURN_IF_ERROR(
            buffers_.single_in[i][idx.txt_single_mod].Write<float>(
                absl::MakeConstSpan(txt_single_mod)));
      }
      ABSL_RETURN_IF_ERROR(runners_.single_blocks[i]->Run(
          "", buffers_.single_in[i], buffers_.single_out[i]));
      if (stage_dump != nullptr) {
        ABSL_RETURN_IF_ERROR(stage_dump->DumpGraphOutputs(
            config_.resource_names.single_blocks[i],
            config_.output_names.single_blocks[i],
            absl::MakeSpan(buffers_.single_out[i])));
      }
      const bool next_needs_host_img =
          (i + 1 < num_sgl) ? !device_links_.single_image_from_prev[i + 1]
                            : !device_links_.final_image_from_prev;
      if (next_needs_host_img) {
        LITERT_RETURN_IF_ERROR(
            buffers_.single_out[i][0].Read<float>(absl::MakeSpan(image)));
      }
      const bool next_needs_host_text =
          (i + 1 < num_sgl) && !device_links_.single_text_from_prev[i + 1];
      if (next_needs_host_text) {
        LITERT_RETURN_IF_ERROR(
            buffers_.single_out[i][1].Read<float>(absl::MakeSpan(text)));
      }
    }

    // 5. `dit_final`.
    const auto& final_idx = config_.input_indices.final_stage;
    if (!device_links_.final_image_from_prev) {
      LITERT_RETURN_IF_ERROR(buffers_.final_in[final_idx.image].Write<float>(
          absl::MakeConstSpan(image)));
    }
    if (!device_links_.final_temb_from_initial) {
      LITERT_RETURN_IF_ERROR(
          buffers_.final_in[final_idx.image_temb].Write<float>(
              absl::MakeConstSpan(image_temb)));
    }
    ABSL_RETURN_IF_ERROR(
        runners_.final_stage->Run("", buffers_.final_in, buffers_.final_out));
    if (stage_dump != nullptr) {
      ABSL_RETURN_IF_ERROR(stage_dump->DumpGraphOutputs(
          config_.resource_names.final_stage, config_.output_names.final_stage,
          absl::MakeSpan(buffers_.final_out)));
    }

    // 6. Euler step directly from locked velocity output:
    // lat = lat + (sigma_next - sigma_cur) * velocity.
    {
      LITERT_ASSIGN_OR_RETURN(
          auto vel_lock,
          TensorBufferScopedLock::Create<const float>(
              buffers_.final_out[0], TensorBuffer::LockMode::kRead));
      const float* vel = vel_lock.second;
      const float dt = sigma_next - sigma_cur;
      for (size_t k = 0; k < latent_elems; ++k) {
        lat[k] += dt * vel[k];
      }
    }

    const auto step_end = std::chrono::steady_clock::now();
    timing.denoise_step_ms.push_back(
        std::chrono::duration<double, std::milli>(step_end - step_start)
            .count());
  }
  prompt_device_lease.reset();
  prompt_flight_token.reset();

  DenoisedLatents output = BuildDenoisedLatents(
      cond->metadata, config_.img_size, config_.img_size, steps, seed,
      std::move(lat));
  output.timing = std::move(timing);
  output.stage_dump = std::move(stage_dump);
  PushOutput(std::move(output));
  return absl::OkStatus();
}

}  // namespace litert::omni::text2image
