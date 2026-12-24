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

#include "omni/text2image/flux2/klein_denoiser_stage.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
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
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/vendors/nvidia/cache_layout.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/nvidia_cuda_copy.h"
#include "omni/base/nvidia_npu.h"
#include "omni/base/stage.h"
#include "omni/text2image/flux2/flux2_math.h"
#include "omni/text2image/flux2/flux2_model_config.h"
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

// Aliases `double_out_text` onto `joint_a + 0` and `double_out_image` onto
// `joint_a + txt_bytes` so `double_block_1` writes `[text; image]` directly
// into `single_block_0`'s joint input buffer with zero host or device copies.
bool TryAliasDouble1OutputsIntoJoint(const Environment* absl_nullable env,
                                     TensorBuffer& joint_a,
                                     TensorBuffer& double_out_image,
                                     TensorBuffer& double_out_text,
                                     size_t txt_bytes, size_t img_bytes,
                                     LiteRtTensorBufferType target_type,
                                     std::optional<TensorBuffer>& anchor) {
  constexpr size_t kCudaImportAlignment = 256;
  if (env == nullptr || txt_bytes == 0 || img_bytes == 0 ||
      txt_bytes % kCudaImportAlignment != 0 ||
      txt_bytes > std::numeric_limits<size_t>::max() - img_bytes) {
    return false;
  }
  if (!IsTargetDeviceBuffer(joint_a, target_type) ||
      !IsTargetDeviceBuffer(double_out_image, target_type) ||
      !IsTargetDeviceBuffer(double_out_text, target_type)) {
    return false;
  }
  const size_t total_bytes = txt_bytes + img_bytes;
  auto joint_offset = joint_a.Offset();
  auto joint_size = joint_a.Size();
  auto joint_packed = joint_a.PackedSize();
  auto joint_type = joint_a.TensorType();
  auto txt_offset = double_out_text.Offset();
  auto txt_size = double_out_text.Size();
  auto txt_packed = double_out_text.PackedSize();
  auto txt_type = double_out_text.TensorType();
  auto img_offset = double_out_image.Offset();
  auto img_size = double_out_image.Size();
  auto img_packed = double_out_image.PackedSize();
  auto img_type = double_out_image.TensorType();
  if (!joint_offset.HasValue() || *joint_offset != 0 ||
      !joint_size.HasValue() || *joint_size != total_bytes ||
      !joint_packed.HasValue() || *joint_packed != total_bytes ||
      !joint_type.HasValue() ||
      joint_type->ElementType() != ElementType::Float32 ||
      !IsDenseRowMajorLayout(joint_type->Layout()) ||
      !txt_offset.HasValue() || *txt_offset != 0 || !txt_size.HasValue() ||
      *txt_size != txt_bytes || !txt_packed.HasValue() ||
      *txt_packed != txt_bytes || !txt_type.HasValue() ||
      txt_type->ElementType() != ElementType::Float32 ||
      !IsDenseRowMajorLayout(txt_type->Layout()) || !img_offset.HasValue() ||
      *img_offset != 0 || !img_size.HasValue() || *img_size != img_bytes ||
      !img_packed.HasValue() || *img_packed != img_bytes ||
      !img_type.HasValue() ||
      img_type->ElementType() != ElementType::Float32 ||
      !IsDenseRowMajorLayout(img_type->Layout())) {
    return false;
  }
  void* base_ptr = nullptr;
  if (target_type == ::litert::nvidia::kNvidiaCudaTensorBufferType) {
    auto base_handle = joint_a.GetCustomHandle();
    if (!base_handle.HasValue() || *base_handle == nullptr) {
      return false;
    }
    base_ptr = *base_handle;
  } else if (target_type == kLiteRtTensorBufferTypeHostMemory) {
    auto locked = joint_a.Lock(TensorBuffer::LockMode::kReadWrite);
    if (!locked.HasValue() || *locked == nullptr) {
      return false;
    }
    base_ptr = *locked;
    (void)joint_a.Unlock();
  } else {
    return false;
  }
  if (reinterpret_cast<uintptr_t>(base_ptr) % kCudaImportAlignment != 0) {
    return false;
  }
  auto anchor_dup = joint_a.Duplicate();
  if (!anchor_dup.HasValue()) {
    return false;
  }
  auto* img_ptr = static_cast<uint8_t*>(base_ptr) + txt_bytes;
  if (target_type == ::litert::nvidia::kNvidiaCudaTensorBufferType) {
    const auto cuda_buf_type = static_cast<TensorBufferType>(target_type);
    auto txt_view = TensorBuffer::CreateFromCustomHandle(
        *env, *txt_type, cuda_buf_type, base_ptr, txt_bytes);
    if (!txt_view.HasValue()) {
      return false;
    }
    auto img_view = TensorBuffer::CreateFromCustomHandle(
        *env, *img_type, cuda_buf_type, img_ptr, img_bytes);
    if (!img_view.HasValue()) {
      return false;
    }
    anchor = std::move(*anchor_dup);
    double_out_text = std::move(*txt_view);
    double_out_image = std::move(*img_view);
    return true;
  }
  auto txt_view =
      TensorBuffer::CreateFromHostMemory(*env, *txt_type, base_ptr, txt_bytes);
  if (!txt_view.HasValue()) {
    return false;
  }
  auto img_view =
      TensorBuffer::CreateFromHostMemory(*env, *img_type, img_ptr, img_bytes);
  if (!img_view.HasValue()) {
    return false;
  }
  anchor = std::move(*anchor_dup);
  double_out_text = std::move(*txt_view);
  double_out_image = std::move(*img_view);
  return true;
}

}  // namespace

absl::StatusOr<std::unique_ptr<KleinDenoiserStage>> KleinDenoiserStage::Create(
    Stage<TextEncoderOutput>* absl_nonnull text_encoder,
    const Flux2ModelConfig& config, Runners runners,
    InputIndices input_indices, const Environment* absl_nullable env,
    OutputNames output_names,
    const TensorBuffer* absl_nullable shared_joint_a) {
  return CreateForTesting(text_encoder, config, std::move(runners),
                          input_indices, env,
                          ::litert::nvidia::kNvidiaCudaTensorBufferType,
                          std::move(output_names), shared_joint_a);
}

absl::StatusOr<std::unique_ptr<KleinDenoiserStage>>
KleinDenoiserStage::CreateForTesting(
    Stage<TextEncoderOutput>* absl_nonnull text_encoder,
    const Flux2ModelConfig& config, Runners runners,
    InputIndices input_indices, const Environment* absl_nullable env,
    LiteRtTensorBufferType device_resident_buffer_type,
    OutputNames output_names,
    const TensorBuffer* absl_nullable shared_joint_a) {
  ABSL_RETURN_IF_ERROR(ValidateFlux2ModelConfig(config));
  if (runners.initial == nullptr || runners.final_stage == nullptr) {
    return absl::InvalidArgumentError(
        "KleinDenoiserStage initial and final_stage runners must not be null.");
  }
  for (size_t i = 0; i < 2; ++i) {
    if (runners.double_blocks[i] == nullptr) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "KleinDenoiserStage double_blocks[%d] runner must not be null.", i));
    }
  }
  for (size_t i = 0; i < 4; ++i) {
    if (runners.single_blocks[i] == nullptr) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "KleinDenoiserStage single_blocks[%d] runner must not be null.", i));
    }
  }

  Buffers buffers;
  ABSL_ASSIGN_OR_RETURN(buffers.initial_in,
                        runners.initial->CreateInputBuffers(""));
  ABSL_ASSIGN_OR_RETURN(buffers.initial_out,
                        runners.initial->CreateOutputBuffers(""));

  const std::array<size_t, 3> init_indices = {input_indices.initial.hidden,
                                              input_indices.initial.enc,
                                              input_indices.initial.t};
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(
      init_indices, buffers.initial_in.size(), "KleinDenoiserStage initial"));
  if (buffers.initial_out.size() != 5 && buffers.initial_out.size() != 6) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "KleinDenoiserStage initial expected 5 or 6 output buffers, got %d.",
        buffers.initial_out.size()));
  }
  const bool initial_outputs_temb = (buffers.initial_out.size() == 6);

  const size_t grid_dim = static_cast<size_t>(config.img_size / 16);
  const size_t tokens = grid_dim * grid_dim;
  const size_t seq_len = static_cast<size_t>(config.seq_len);
  const size_t joint_tokens = seq_len + tokens;
  const size_t latent_elements = tokens * static_cast<size_t>(config.packed_ch);
  const size_t prompt_elements =
      seq_len * static_cast<size_t>(config.prompt_dim);

  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.initial_in[input_indices.initial.hidden], latent_elements,
      "KleinDenoiserStage initial hidden"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.initial_in[input_indices.initial.enc], prompt_elements,
      "KleinDenoiserStage initial enc"));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(buffers.initial_in[input_indices.initial.t], 1,
                          "KleinDenoiserStage initial t"));

  ABSL_ASSIGN_OR_RETURN(const size_t img_out_elements,
                        GetBufferNumElements(buffers.initial_out[0]));
  if (img_out_elements == 0 || img_out_elements % tokens != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "KleinDenoiserStage initial image output elements (%d) must be a "
        "positive multiple of tokens (%d).",
        img_out_elements, tokens));
  }
  const int dit_hidden_dim = static_cast<int>(img_out_elements / tokens);
  const size_t img_hidden_elements = tokens * dit_hidden_dim;
  const size_t txt_hidden_elements = seq_len * dit_hidden_dim;
  const size_t joint_hidden_elements = joint_tokens * dit_hidden_dim;
  const size_t mod_double_elements = 6 * static_cast<size_t>(dit_hidden_dim);
  const size_t mod_single_elements = 3 * static_cast<size_t>(dit_hidden_dim);

  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.initial_out[0],
                                           img_hidden_elements,
                                           "KleinDenoiserStage initial image"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.initial_out[1],
                                           txt_hidden_elements,
                                           "KleinDenoiserStage initial text"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.initial_out[2], mod_double_elements,
      "KleinDenoiserStage initial mod_img"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.initial_out[3], mod_double_elements,
      "KleinDenoiserStage initial mod_txt"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.initial_out[4], mod_single_elements,
      "KleinDenoiserStage initial mod_single"));
  if (initial_outputs_temb) {
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.initial_out[5], static_cast<size_t>(dit_hidden_dim),
        "KleinDenoiserStage initial temb"));
  }

  int inferred_rope_dim = 0;
  for (size_t i = 0; i < 2; ++i) {
    const std::string label =
        absl::StrCat("KleinDenoiserStage double_block_", i);
    ABSL_ASSIGN_OR_RETURN(buffers.double_in[i],
                          runners.double_blocks[i]->CreateInputBuffers(""));
    ABSL_ASSIGN_OR_RETURN(buffers.double_out[i],
                          runners.double_blocks[i]->CreateOutputBuffers(""));

    const auto& idx = input_indices.double_blocks[i];
    const std::array<size_t, 6> indices = {idx.image, idx.text,    idx.cos,
                                           idx.sin,   idx.mod_img, idx.mod_txt};
    ABSL_RETURN_IF_ERROR(
        ValidateDistinctIndices(indices, buffers.double_in[i].size(), label));
    if (buffers.double_out[i].size() != 2) {
      return absl::InvalidArgumentError(
          absl::StrFormat("%s expected 2 output buffers, got %d.", label,
                          buffers.double_out[i].size()));
    }

    ABSL_ASSIGN_OR_RETURN(const size_t cos_elements,
                          GetBufferNumElements(buffers.double_in[i][idx.cos]));
    if (cos_elements == 0 || cos_elements % joint_tokens != 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s cos elements (%d) must be a positive multiple of joint_tokens "
          "(%d).",
          label, cos_elements, joint_tokens));
    }
    const int rope_dim = static_cast<int>(cos_elements / joint_tokens);
    if (rope_dim % 8 != 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s rope head_dim (%d) must be a multiple of 8.", label, rope_dim));
    }
    if (i == 0) {
      inferred_rope_dim = rope_dim;
    } else if (rope_dim != inferred_rope_dim) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s rope head_dim (%d) does not match double_block_0 (%d).", label,
          rope_dim, inferred_rope_dim));
    }

    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.double_in[i][idx.image], img_hidden_elements,
        absl::StrCat(label, " image")));
    ABSL_RETURN_IF_ERROR(
        ValidateFloatBuffer(buffers.double_in[i][idx.text], txt_hidden_elements,
                            absl::StrCat(label, " text")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.double_in[i][idx.cos],
                                             cos_elements,
                                             absl::StrCat(label, " cos")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.double_in[i][idx.sin],
                                             cos_elements,
                                             absl::StrCat(label, " sin")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.double_in[i][idx.mod_img], mod_double_elements,
        absl::StrCat(label, " mod_img")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.double_in[i][idx.mod_txt], mod_double_elements,
        absl::StrCat(label, " mod_txt")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.double_out[i][0], img_hidden_elements,
        absl::StrCat(label, " output image")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.double_out[i][1], txt_hidden_elements,
        absl::StrCat(label, " output text")));
  }

  const size_t rope_elements = joint_tokens * inferred_rope_dim;
  for (size_t i = 0; i < 4; ++i) {
    const std::string label =
        absl::StrCat("KleinDenoiserStage single_block_", i);
    ABSL_ASSIGN_OR_RETURN(buffers.single_in[i],
                          runners.single_blocks[i]->CreateInputBuffers(""));
    ABSL_ASSIGN_OR_RETURN(buffers.single_out[i],
                          runners.single_blocks[i]->CreateOutputBuffers(""));

    const auto& idx = input_indices.single_blocks[i];
    const std::array<size_t, 4> indices = {idx.joint, idx.cos, idx.sin,
                                           idx.mod_single};
    ABSL_RETURN_IF_ERROR(
        ValidateDistinctIndices(indices, buffers.single_in[i].size(), label));
    if (buffers.single_out[i].size() != 1) {
      return absl::InvalidArgumentError(
          absl::StrFormat("%s expected 1 output buffer, got %d.", label,
                          buffers.single_out[i].size()));
    }

    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.single_in[i][idx.joint], joint_hidden_elements,
        absl::StrCat(label, " joint")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.single_in[i][idx.cos],
                                             rope_elements,
                                             absl::StrCat(label, " cos")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.single_in[i][idx.sin],
                                             rope_elements,
                                             absl::StrCat(label, " sin")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.single_in[i][idx.mod_single], mod_single_elements,
        absl::StrCat(label, " mod_single")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        buffers.single_out[i][0], joint_hidden_elements,
        absl::StrCat(label, " output joint")));
  }

  ABSL_ASSIGN_OR_RETURN(buffers.final_in,
                        runners.final_stage->CreateInputBuffers(""));
  ABSL_ASSIGN_OR_RETURN(buffers.final_out,
                        runners.final_stage->CreateOutputBuffers(""));
  const std::array<size_t, 2> final_indices = {input_indices.final_stage.joint,
                                               input_indices.final_stage.temb};
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(
      final_indices, buffers.final_in.size(), "KleinDenoiserStage final"));
  if (buffers.final_out.size() != 1) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "KleinDenoiserStage final expected 1 output buffer, got %d.",
        buffers.final_out.size()));
  }
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      buffers.final_in[input_indices.final_stage.joint], joint_hidden_elements,
      "KleinDenoiserStage final joint"));
  const size_t expected_final_temb_size =
      initial_outputs_temb ? static_cast<size_t>(dit_hidden_dim) : 1;
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(buffers.final_in[input_indices.final_stage.temb],
                          expected_final_temb_size,
                          "KleinDenoiserStage final temb"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(buffers.final_out[0],
                                           latent_elements,
                                           "KleinDenoiserStage final output"));

  DeviceResidentLinks device_links;
  std::array<bool, 2> double_cos_shared = {false, false};
  std::array<bool, 2> double_sin_shared = {false, false};
  std::array<bool, 4> single_cos_shared = {false, false, false, false};
  std::array<bool, 4> single_sin_shared = {false, false, false, false};

  if (IsNvidiaOmniDeviceResidentEnabled()) {
    // Share RoPE (cos, sin) buffers across all 6 attention block runners.
    const auto& d0_idx = input_indices.double_blocks[0];
    const auto& d1_idx = input_indices.double_blocks[1];
    double_cos_shared[1] = TryLinkDeviceBuffers(
        buffers.double_in[0][d0_idx.cos], buffers.double_in[1][d1_idx.cos],
        device_resident_buffer_type);
    double_sin_shared[1] = TryLinkDeviceBuffers(
        buffers.double_in[0][d0_idx.sin], buffers.double_in[1][d1_idx.sin],
        device_resident_buffer_type);
    for (size_t i = 0; i < 4; ++i) {
      const auto& s_idx = input_indices.single_blocks[i];
      single_cos_shared[i] = TryLinkDeviceBuffers(
          buffers.double_in[0][d0_idx.cos], buffers.single_in[i][s_idx.cos],
          device_resident_buffer_type);
      single_sin_shared[i] = TryLinkDeviceBuffers(
          buffers.double_in[0][d0_idx.sin], buffers.single_in[i][s_idx.sin],
          device_resident_buffer_type);
    }

    // Wire initial_out -> double_0, double_1, single_0..3, and final.
    device_links.double0_image_from_initial = TryLinkDeviceBuffers(
        buffers.initial_out[0], buffers.double_in[0][d0_idx.image],
        device_resident_buffer_type);
    device_links.double0_text_from_initial = TryLinkDeviceBuffers(
        buffers.initial_out[1], buffers.double_in[0][d0_idx.text],
        device_resident_buffer_type);
    for (size_t i = 0; i < 2; ++i) {
      const auto& idx = input_indices.double_blocks[i];
      device_links.double_mod_img_from_initial[i] = TryLinkDeviceBuffers(
          buffers.initial_out[2], buffers.double_in[i][idx.mod_img],
          device_resident_buffer_type);
      device_links.double_mod_txt_from_initial[i] = TryLinkDeviceBuffers(
          buffers.initial_out[3], buffers.double_in[i][idx.mod_txt],
          device_resident_buffer_type);
    }
    for (size_t i = 0; i < 4; ++i) {
      const auto& idx = input_indices.single_blocks[i];
      device_links.single_mod_from_initial[i] = TryLinkDeviceBuffers(
          buffers.initial_out[4], buffers.single_in[i][idx.mod_single],
          device_resident_buffer_type);
    }
    if (initial_outputs_temb) {
      device_links.final_temb_from_initial = TryLinkDeviceBuffers(
          buffers.initial_out[5],
          buffers.final_in[input_indices.final_stage.temb],
          device_resident_buffer_type);
    }

    // Wire double_0 outputs -> double_1 inputs.
    device_links.double1_image_from_double0 = TryLinkDeviceBuffers(
        buffers.double_out[0][0], buffers.double_in[1][d1_idx.image],
        device_resident_buffer_type);
    device_links.double1_text_from_double0 = TryLinkDeviceBuffers(
        buffers.double_out[0][1], buffers.double_in[1][d1_idx.text],
        device_resident_buffer_type);

    bool shared_joint_linked = false;
    if (shared_joint_a != nullptr) {
      shared_joint_linked = TryLinkDeviceBuffers(
          *shared_joint_a,
          buffers.single_in[0][input_indices.single_blocks[0].joint],
          device_resident_buffer_type);
    }

    // Wire single_0..3 -> final with static ping-pong (joint_a / joint_b) when
    // all 4 single blocks have target device buffers, or per-edge links
    // otherwise.
    bool all_single_device = true;
    for (size_t i = 0; i < 4; ++i) {
      const auto& idx = input_indices.single_blocks[i];
      if (!IsTargetDeviceBuffer(buffers.single_in[i][idx.joint],
                                device_resident_buffer_type) ||
          !IsTargetDeviceBuffer(buffers.single_out[i][0],
                                device_resident_buffer_type)) {
        all_single_device = false;
        break;
      }
    }
    if (all_single_device) {
      const TensorBuffer& joint_a =
          buffers.single_in[0][input_indices.single_blocks[0].joint];
      const TensorBuffer& joint_b = buffers.single_out[0][0];
      // single_0: A -> B, single_1: B -> A, single_2: A -> B, single_3: B -> A.
      device_links.single_joint_from_prev[1] = TryLinkDeviceBuffers(
          joint_b, buffers.single_in[1][input_indices.single_blocks[1].joint],
          device_resident_buffer_type);
      if (device_links.single_joint_from_prev[1]) {
        TryLinkDeviceBuffers(joint_a, buffers.single_out[1][0],
                             device_resident_buffer_type);
      }
      device_links.single_joint_from_prev[2] = TryLinkDeviceBuffers(
          buffers.single_out[1][0],
          buffers.single_in[2][input_indices.single_blocks[2].joint],
          device_resident_buffer_type);
      if (device_links.single_joint_from_prev[2] &&
          buffers.single_in[2][input_indices.single_blocks[2].joint].Get() !=
              joint_b.Get()) {
        TryLinkDeviceBuffers(joint_b, buffers.single_out[2][0],
                             device_resident_buffer_type);
      }
      device_links.single_joint_from_prev[3] = TryLinkDeviceBuffers(
          buffers.single_out[2][0],
          buffers.single_in[3][input_indices.single_blocks[3].joint],
          device_resident_buffer_type);
      if (device_links.single_joint_from_prev[3] &&
          buffers.single_in[3][input_indices.single_blocks[3].joint].Get() !=
              joint_a.Get()) {
        TryLinkDeviceBuffers(joint_a, buffers.single_out[3][0],
                             device_resident_buffer_type);
      }
    } else {
      for (size_t i = 1; i < 4; ++i) {
        device_links.single_joint_from_prev[i] = TryLinkDeviceBuffers(
            buffers.single_out[i - 1][0],
            buffers.single_in[i][input_indices.single_blocks[i].joint],
            device_resident_buffer_type);
      }
    }
    device_links.final_joint_from_single3 = TryLinkDeviceBuffers(
        buffers.single_out[3][0],
        buffers.final_in[input_indices.final_stage.joint],
        device_resident_buffer_type);

    // Zero-copy [text; image] concat: alias double_1 outputs directly onto
    // joint_a ([0, txt_bytes) for text, [txt_bytes, txt_bytes+img_bytes) for
    // image) only when static ping-pong is active across all 4 single blocks
    // and any caller-supplied `shared_joint_a` linked cleanly (otherwise a
    // freshly allocated unanchored stage buffer must not be aliased).
    if (all_single_device &&
        (shared_joint_a == nullptr || shared_joint_linked)) {
      device_links.double1_concat_in_place = TryAliasDouble1OutputsIntoJoint(
          env, buffers.single_in[0][input_indices.single_blocks[0].joint],
          /*double_out_image=*/buffers.double_out[1][0],
          /*double_out_text=*/buffers.double_out[1][1],
          txt_hidden_elements * sizeof(float),
          img_hidden_elements * sizeof(float), device_resident_buffer_type,
          buffers.joint_a_anchor);
    }
  }

  // Precompute 4D axial RoPE (cos, sin) for [txt_ids; img_ids] and write into
  // each distinct double/single block RoPE buffer.
  std::vector<float> txt_ids = BuildTextPositionIds(config.seq_len);
  std::vector<float> img_ids =
      BuildImagePositionIds(static_cast<int>(grid_dim),
                            static_cast<int>(grid_dim));
  std::vector<float> joint_ids;
  joint_ids.reserve(txt_ids.size() + img_ids.size());
  joint_ids.insert(joint_ids.end(), txt_ids.begin(), txt_ids.end());
  joint_ids.insert(joint_ids.end(), img_ids.begin(), img_ids.end());

  // TODO(b/568027544): Carry `axes_dim` in `Flux2ModelConfig` if a future
  // variant uses non-uniform RoPE axis dimensions.
  const int axis_dim = inferred_rope_dim / 4;
  const std::array<int, 4> axes_dim = {axis_dim, axis_dim, axis_dim, axis_dim};
  ABSL_ASSIGN_OR_RETURN(
      auto rope,
      BuildMultiAxisRotaryPosEmbed(joint_ids, static_cast<int>(joint_tokens),
                                   axes_dim));
  for (size_t i = 0; i < 2; ++i) {
    const auto& idx = input_indices.double_blocks[i];
    if (!double_cos_shared[i]) {
      LITERT_RETURN_IF_ERROR(buffers.double_in[i][idx.cos].Write<float>(
          absl::MakeConstSpan(rope.first)));
    }
    if (!double_sin_shared[i]) {
      LITERT_RETURN_IF_ERROR(buffers.double_in[i][idx.sin].Write<float>(
          absl::MakeConstSpan(rope.second)));
    }
  }
  for (size_t i = 0; i < 4; ++i) {
    const auto& idx = input_indices.single_blocks[i];
    if (!single_cos_shared[i]) {
      LITERT_RETURN_IF_ERROR(buffers.single_in[i][idx.cos].Write<float>(
          absl::MakeConstSpan(rope.first)));
    }
    if (!single_sin_shared[i]) {
      LITERT_RETURN_IF_ERROR(buffers.single_in[i][idx.sin].Write<float>(
          absl::MakeConstSpan(rope.second)));
    }
  }

  std::shared_ptr<DeviceBufferHandover> prompt_embeds_handover;
  if (IsNvidiaOmniDeviceResidentEnabled() &&
      TryGetDeviceBufferAddress(buffers.initial_in[input_indices.initial.enc],
                                prompt_elements * sizeof(float),
                                device_resident_buffer_type) != 0) {
    if (auto handover = DeviceBufferHandover::Create(
            buffers.initial_in[input_indices.initial.enc]);
        handover.ok()) {
      prompt_embeds_handover = std::move(*handover);
    }
  }

  return absl::WrapUnique(new KleinDenoiserStage(
      text_encoder, config, std::move(runners), input_indices,
      std::move(buffers), dit_hidden_dim, initial_outputs_temb, device_links,
      std::move(prompt_embeds_handover), std::move(output_names)));
}

KleinDenoiserStage::KleinDenoiserStage(
    Stage<TextEncoderOutput>* absl_nonnull text_encoder,
    Flux2ModelConfig config, Runners runners, InputIndices input_indices,
    Buffers buffers, int dit_hidden_dim, bool initial_outputs_temb,
    DeviceResidentLinks device_links,
    std::shared_ptr<DeviceBufferHandover> prompt_embeds_handover,
    OutputNames output_names)
    : text_encoder_(*text_encoder),
      config_(std::move(config)),
      input_indices_(input_indices),
      buffers_(std::move(buffers)),
      runners_(std::move(runners)),
      dit_hidden_dim_(dit_hidden_dim),
      initial_outputs_temb_(initial_outputs_temb),
      device_links_(device_links),
      prompt_embeds_handover_(std::move(prompt_embeds_handover)),
      output_names_(std::move(output_names)) {}

std::optional<TensorBuffer> KleinDenoiserStage::DuplicateJointAAnchor() const {
  if (!buffers_.joint_a_anchor.has_value()) {
    return std::nullopt;
  }
  auto dup = buffers_.joint_a_anchor->Duplicate();
  if (!dup.HasValue()) {
    return std::nullopt;
  }
  return std::move(*dup);
}

bool KleinDenoiserStage::NeedScheduleInternal() const {
  return text_encoder_.HasOutput();
}

absl::Status KleinDenoiserStage::ScheduleInternal() {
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

  const size_t prompt_elements =
      static_cast<size_t>(config_.seq_len) * config_.prompt_dim;
  if (!prompt_embeds_on_device &&
      cond->prompt_embeds.size() != prompt_elements) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "KleinDenoiserStage prompt_embeds size (%zu) does not match expected "
        "(%zu).",
        cond->prompt_embeds.size(), prompt_elements));
  }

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

  const int width = config_.img_size;
  const int height = config_.img_size;
  const int grid_w = width / 16;
  const int grid_h = height / 16;
  const int tokens = grid_h * grid_w;
  const int seq_len = config_.seq_len;
  const int packed_ch = config_.packed_ch;
  const int steps = cond->metadata.num_inference_steps > 0
                        ? cond->metadata.num_inference_steps
                        : config_.steps;
  if (steps != config_.steps) {
    Flux2ModelConfig step_config = config_;
    step_config.steps = steps;
    ABSL_RETURN_IF_ERROR(ValidateFlux2ModelConfig(step_config));
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<float> sigmas,
                        ComputeFlowMatchSigmas(steps, tokens));

  const size_t latent_elements = static_cast<size_t>(tokens) * packed_ch;
  const size_t img_hidden_elements =
      static_cast<size_t>(tokens) * dit_hidden_dim_;
  const size_t txt_hidden_elements =
      static_cast<size_t>(seq_len) * dit_hidden_dim_;
  const size_t joint_hidden_elements =
      img_hidden_elements + txt_hidden_elements;
  const size_t mod_double_elements = 6 * static_cast<size_t>(dit_hidden_dim_);
  const size_t mod_single_elements = 3 * static_cast<size_t>(dit_hidden_dim_);

  const uint64_t seed =
      (cond->metadata.has_explicit_seed || cond->metadata.seed > 0)
          ? cond->metadata.seed
          : config_.default_seed;
  ABSL_ASSIGN_OR_RETURN(
      std::vector<float> lat,
      ResolveInitialPackedLatents(cond->metadata, grid_h, grid_w, packed_ch,
                                  seed));
  std::shared_ptr<StageDumpContext> stage_dump = cond->stage_dump;
  if (stage_dump == nullptr && !cond->metadata.stage_dump_dir.empty()) {
    stage_dump = std::make_shared<StageDumpContext>(
        cond->metadata.stage_dump_dir, cond->metadata.stage_dump_image_index);
  }
  if (stage_dump != nullptr) {
    ABSL_RETURN_IF_ERROR(stage_dump->DumpInitLatent(lat, tokens, packed_ch));
  }

  const bool need_host_initial_image =
      !device_links_.double0_image_from_initial;
  const bool need_host_initial_text = !device_links_.double0_text_from_initial;
  const bool need_host_mod_img =
      !(device_links_.double_mod_img_from_initial[0] &&
        device_links_.double_mod_img_from_initial[1]);
  const bool need_host_mod_txt =
      !(device_links_.double_mod_txt_from_initial[0] &&
        device_links_.double_mod_txt_from_initial[1]);
  const bool need_host_mod_single =
      !(device_links_.single_mod_from_initial[0] &&
        device_links_.single_mod_from_initial[1] &&
        device_links_.single_mod_from_initial[2] &&
        device_links_.single_mod_from_initial[3]);
  const bool need_host_temb =
      initial_outputs_temb_ && !device_links_.final_temb_from_initial;
  const bool need_host_double0_image =
      !device_links_.double1_image_from_double0;
  const bool need_host_double0_text = !device_links_.double1_text_from_double0;
  const bool need_host_double1_concat = !device_links_.double1_concat_in_place;

  std::vector<float> image(
      (need_host_initial_image || need_host_double0_image ||
       need_host_double1_concat)
          ? img_hidden_elements
          : 0,
      0.0f);
  std::vector<float> text(
      (need_host_initial_text || need_host_double0_text ||
       need_host_double1_concat)
          ? txt_hidden_elements
          : 0,
      0.0f);
  std::vector<float> mod_img(need_host_mod_img ? mod_double_elements : 0, 0.0f);
  std::vector<float> mod_txt(need_host_mod_txt ? mod_double_elements : 0, 0.0f);
  std::vector<float> mod_single(
      need_host_mod_single ? mod_single_elements : 0, 0.0f);
  std::vector<float> temb(
      need_host_temb ? static_cast<size_t>(dit_hidden_dim_) : 0, 0.0f);
  const bool need_host_joint =
      need_host_double1_concat || !device_links_.single_joint_from_prev[1] ||
      !device_links_.single_joint_from_prev[2] ||
      !device_links_.single_joint_from_prev[3] ||
      !device_links_.final_joint_from_single3;
  std::vector<float> joint(need_host_joint ? joint_hidden_elements : 0, 0.0f);

  ImageGenTiming timing = cond->timing.value_or(ImageGenTiming{});
  timing.img_size = width;
  timing.steps = steps;
  timing.seed = seed;
  timing.denoise_step_ms.clear();
  timing.denoise_step_ms.reserve(steps);

  for (int step = 0; step < steps; ++step) {
    const auto step_start = std::chrono::steady_clock::now();
    const float sigma_cur = sigmas[step];
    const float sigma_next = sigmas[step + 1];
    const float dt = sigma_next - sigma_cur;

    // 1. Initial embedding and modulation stage. Defer the host `enc` write to
    // step 0 right before `Run()` so setup failures cannot leave deferred
    // `host_dirty_` state unconsumed.
    LITERT_RETURN_IF_ERROR(
        buffers_.initial_in[input_indices_.initial.hidden].Write<float>(
            absl::MakeConstSpan(lat)));
    LITERT_RETURN_IF_ERROR(
        buffers_.initial_in[input_indices_.initial.t].Write<float>(
            absl::MakeConstSpan(&sigma_cur, 1)));
    if (step == 0 && !prompt_embeds_on_device) {
      enc_host_write_pending = true;
      LITERT_RETURN_IF_ERROR(
          buffers_.initial_in[input_indices_.initial.enc].Write<float>(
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
          "flux2_dit_initial", output_names_.initial,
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
    if (need_host_mod_img) {
      LITERT_RETURN_IF_ERROR(
          buffers_.initial_out[2].Read<float>(absl::MakeSpan(mod_img)));
    }
    if (need_host_mod_txt) {
      LITERT_RETURN_IF_ERROR(
          buffers_.initial_out[3].Read<float>(absl::MakeSpan(mod_txt)));
    }
    if (need_host_mod_single) {
      LITERT_RETURN_IF_ERROR(
          buffers_.initial_out[4].Read<float>(absl::MakeSpan(mod_single)));
    }
    if (need_host_temb) {
      LITERT_RETURN_IF_ERROR(
          buffers_.initial_out[5].Read<float>(absl::MakeSpan(temb)));
    }

    // 2. Double-stream transformer block shards (0 and 1).
    for (size_t i = 0; i < 2; ++i) {
      const auto& idx = input_indices_.double_blocks[i];
      const bool image_linked = (i == 0)
                                    ? device_links_.double0_image_from_initial
                                    : device_links_.double1_image_from_double0;
      const bool text_linked = (i == 0)
                                   ? device_links_.double0_text_from_initial
                                   : device_links_.double1_text_from_double0;
      if (!image_linked) {
        LITERT_RETURN_IF_ERROR(buffers_.double_in[i][idx.image].Write<float>(
            absl::MakeConstSpan(image)));
      }
      if (!text_linked) {
        LITERT_RETURN_IF_ERROR(buffers_.double_in[i][idx.text].Write<float>(
            absl::MakeConstSpan(text)));
      }
      if (!device_links_.double_mod_img_from_initial[i]) {
        LITERT_RETURN_IF_ERROR(buffers_.double_in[i][idx.mod_img].Write<float>(
            absl::MakeConstSpan(mod_img)));
      }
      if (!device_links_.double_mod_txt_from_initial[i]) {
        LITERT_RETURN_IF_ERROR(buffers_.double_in[i][idx.mod_txt].Write<float>(
            absl::MakeConstSpan(mod_txt)));
      }

      ABSL_RETURN_IF_ERROR(runners_.double_blocks[i]->Run(
          "", buffers_.double_in[i], buffers_.double_out[i]));
      if (stage_dump != nullptr) {
        ABSL_RETURN_IF_ERROR(stage_dump->DumpGraphOutputs(
            absl::StrCat("flux2_dit_double_", i),
            output_names_.double_blocks[i],
            absl::MakeSpan(buffers_.double_out[i])));
      }

      const bool need_read_image =
          (i == 0) ? need_host_double0_image : need_host_double1_concat;
      const bool need_read_text =
          (i == 0) ? need_host_double0_text : need_host_double1_concat;
      if (need_read_image) {
        LITERT_RETURN_IF_ERROR(
            buffers_.double_out[i][0].Read<float>(absl::MakeSpan(image)));
      }
      if (need_read_text) {
        LITERT_RETURN_IF_ERROR(
            buffers_.double_out[i][1].Read<float>(absl::MakeSpan(text)));
      }
    }

    // 3. Concatenate [text; image] along token dimension into `joint` unless
    // double_1 already wrote directly into `joint_a` via aliased views.
    if (need_host_double1_concat) {
      std::copy_n(text.data(), txt_hidden_elements, joint.data());
      std::copy_n(image.data(), img_hidden_elements,
                  joint.data() + txt_hidden_elements);
    }

    // 4. Single-stream transformer block shards (0..3).
    for (size_t i = 0; i < 4; ++i) {
      const auto& idx = input_indices_.single_blocks[i];
      const bool joint_in_linked =
          (i == 0) ? device_links_.double1_concat_in_place
                   : device_links_.single_joint_from_prev[i];
      if (!joint_in_linked) {
        LITERT_RETURN_IF_ERROR(buffers_.single_in[i][idx.joint].Write<float>(
            absl::MakeConstSpan(joint)));
      }
      if (!device_links_.single_mod_from_initial[i]) {
        LITERT_RETURN_IF_ERROR(
            buffers_.single_in[i][idx.mod_single].Write<float>(
                absl::MakeConstSpan(mod_single)));
      }

      ABSL_RETURN_IF_ERROR(runners_.single_blocks[i]->Run(
          "", buffers_.single_in[i], buffers_.single_out[i]));
      if (stage_dump != nullptr) {
        ABSL_RETURN_IF_ERROR(stage_dump->DumpGraphOutputs(
            absl::StrCat("flux2_dit_single_", i),
            output_names_.single_blocks[i],
            absl::MakeSpan(buffers_.single_out[i])));
      }

      const bool next_linked = (i < 3)
                                   ? device_links_.single_joint_from_prev[i + 1]
                                   : device_links_.final_joint_from_single3;
      if (!next_linked) {
        LITERT_RETURN_IF_ERROR(
            buffers_.single_out[i][0].Read<float>(absl::MakeSpan(joint)));
      }
    }

    // 5. Final norm and output projection stage.
    if (!device_links_.final_joint_from_single3) {
      LITERT_RETURN_IF_ERROR(
          buffers_.final_in[input_indices_.final_stage.joint].Write<float>(
              absl::MakeConstSpan(joint)));
    }
    if (initial_outputs_temb_) {
      if (!device_links_.final_temb_from_initial) {
        LITERT_RETURN_IF_ERROR(
            buffers_.final_in[input_indices_.final_stage.temb].Write<float>(
                absl::MakeConstSpan(temb)));
      }
    } else {
      LITERT_RETURN_IF_ERROR(
          buffers_.final_in[input_indices_.final_stage.temb].Write<float>(
              absl::MakeConstSpan(&sigma_cur, 1)));
    }

    ABSL_RETURN_IF_ERROR(
        runners_.final_stage->Run("", buffers_.final_in, buffers_.final_out));

    // 6. FlowMatch Euler step update directly from locked velocity output.
    {
      LITERT_ASSIGN_OR_RETURN(
          auto vel_lock,
          TensorBufferScopedLock::Create<const float>(
              buffers_.final_out[0], TensorBuffer::LockMode::kRead));
      const float* vel = vel_lock.second;
      for (size_t i = 0; i < latent_elements; ++i) {
        lat[i] += dt * vel[i];
      }
    }
    const auto step_end = std::chrono::steady_clock::now();
    if (stage_dump != nullptr) {
      ABSL_RETURN_IF_ERROR(stage_dump->DumpGraphOutputs(
          "flux2_dit_final", output_names_.final_stage,
          absl::MakeSpan(buffers_.final_out)));
    }
    timing.denoise_step_ms.push_back(
        std::chrono::duration<double, std::milli>(step_end - step_start)
            .count());
  }
  prompt_device_lease.reset();
  prompt_flight_token.reset();

  DenoisedLatents output;
  output.metadata = cond->metadata;
  output.metadata.init_latent.reset();
  output.metadata.width = width;
  output.metadata.height = height;
  output.metadata.num_inference_steps = steps;
  output.metadata.seed = seed;
  output.metadata.has_explicit_seed = true;
  output.packed_latents = std::move(lat);
  output.timing = std::move(timing);
  output.stage_dump = std::move(stage_dump);

  PushOutput(std::move(output));
  return absl::OkStatus();
}

}  // namespace litert::omni::text2image
