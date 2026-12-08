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

#include "omni/text2image/flux3/flux3_text_encoder_stage.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <ratio>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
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
#include "omni/text2image/prompt_source.h"
#include "omni/text2image/stage_dump.h"
#include "omni/text2image/text_encoder_stage.h"
#include "omni/utils/tensor_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::text2image {
namespace {

struct FramedPromptIds {
  std::vector<int32_t> input_ids;
  int real_len = 0;
};

absl::Status ValidateFramingConfig(const TextEncoderConfig& config) {
  const int min_framing_tokens = static_cast<int>(
      config.prefix_token_ids.size() + config.suffix_token_ids.size());
  if (config.seq_len <= min_framing_tokens) {
    return absl::InvalidArgumentError(
        absl::StrCat("Flux3TextEncoderStage seq_len (", config.seq_len,
                     ") must exceed framing token count (", min_framing_tokens,
                     ")."));
  }
  return absl::OkStatus();
}

absl::StatusOr<FramedPromptIds> FramePromptIds(
    absl::Span<const int> user_token_ids, const TextEncoderConfig& config) {
  ABSL_RETURN_IF_ERROR(ValidateFramingConfig(config));
  const int min_framing_tokens = static_cast<int>(
      config.prefix_token_ids.size() + config.suffix_token_ids.size());
  const size_t max_user_tokens =
      static_cast<size_t>(config.seq_len - min_framing_tokens);
  const size_t kept_user_tokens =
      std::min(user_token_ids.size(), max_user_tokens);
  if (user_token_ids.size() > max_user_tokens) {
    ABSL_LOG_EVERY_N_SEC(WARNING, 10)
        << "Prompt token count (" << user_token_ids.size()
        << ") exceeds maximum user token capacity (" << max_user_tokens
        << "); truncating to " << kept_user_tokens << " tokens.";
  }
  const size_t real_len = config.prefix_token_ids.size() + kept_user_tokens +
                          config.suffix_token_ids.size();

  FramedPromptIds framed{
      .input_ids = std::vector<int32_t>(config.seq_len, config.pad_token_id),
      .real_len = static_cast<int>(real_len),
  };
  size_t pos = 0;
  for (const int32_t id : config.prefix_token_ids) {
    framed.input_ids[pos++] = id;
  }
  for (size_t i = 0; i < kept_user_tokens; ++i) {
    framed.input_ids[pos++] = static_cast<int32_t>(user_token_ids[i]);
  }
  for (const int32_t id : config.suffix_token_ids) {
    framed.input_ids[pos++] = id;
  }
  return framed;
}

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

}  // namespace

absl::StatusOr<std::unique_ptr<Flux3TextEncoderStage>>
Flux3TextEncoderStage::Create(
    Stage<Text2ImagePrompt>* absl_nonnull prompt_source,
    std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::vector<std::unique_ptr<LiteRtRunner>> shard_runners,
    absl::string_view embed_table_fp16, Config config) {
  return CreateForTesting(prompt_source, std::move(tokenizer),
                          std::move(shard_runners), embed_table_fp16,
                          std::move(config),
                          ::litert::nvidia::kNvidiaCudaTensorBufferType);
}

absl::StatusOr<std::unique_ptr<Flux3TextEncoderStage>>
Flux3TextEncoderStage::CreateForTesting(
    Stage<Text2ImagePrompt>* absl_nonnull prompt_source,
    std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::vector<std::unique_ptr<LiteRtRunner>> shard_runners,
    absl::string_view embed_table_fp16, Config config,
    LiteRtTensorBufferType device_resident_buffer_type,
    const NvidiaDeviceCopyOps* absl_nullable device_copy_ops) {
  ABSL_RETURN_IF_ERROR(ValidateFramingConfig(config.framing));
  if (shard_runners.empty()) {
    return absl::InvalidArgumentError(
        "Flux3TextEncoderStage requires at least one shard runner.");
  }
  const size_t num_shards = shard_runners.size();
  if (config.prompt_dim <= 0 ||
      config.prompt_dim % static_cast<int>(num_shards) != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3TextEncoderStage prompt_dim (%d) must be a positive multiple of "
        "shard count (%d).",
        config.prompt_dim, num_shards));
  }
  if (!std::isfinite(config.rope_theta) || config.rope_theta <= 0.0f) {
    return absl::InvalidArgumentError(
        "Flux3TextEncoderStage rope_theta must be positive finite.");
  }
  if (config.shard_input_indices.empty()) {
    config.shard_input_indices.resize(num_shards);
  } else if (config.shard_input_indices.size() != num_shards) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3TextEncoderStage shard_input_indices count (%d) does not match "
        "shard count (%d).",
        config.shard_input_indices.size(), num_shards));
  }
  if (config.shard_resource_names.empty()) {
    config.shard_resource_names.reserve(num_shards);
    for (size_t s = 0; s < num_shards; ++s) {
      config.shard_resource_names.push_back(absl::StrCat("text_encoder_", s));
    }
  } else if (config.shard_resource_names.size() != num_shards) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3TextEncoderStage shard_resource_names count (%d) does not match "
        "shard count (%d).",
        config.shard_resource_names.size(), num_shards));
  }
  if (config.shard_output_names.empty()) {
    config.shard_output_names.resize(num_shards);
  } else if (config.shard_output_names.size() != num_shards) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3TextEncoderStage shard_output_names count (%d) does not match "
        "shard count (%d).",
        config.shard_output_names.size(), num_shards));
  }

  const int seq_len = config.framing.seq_len;
  const int hidden_dim = config.prompt_dim / static_cast<int>(num_shards);
  const size_t row_bytes = static_cast<size_t>(hidden_dim) * sizeof(uint16_t);
  if (embed_table_fp16.empty() || embed_table_fp16.size() % row_bytes != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3TextEncoderStage embed_table_fp16 size (%d) must be a positive "
        "multiple of hidden_dim * 2 (%d).",
        embed_table_fp16.size(), row_bytes));
  }

  std::vector<std::vector<TensorBuffer>> shard_input_buffers(num_shards);
  std::vector<std::vector<TensorBuffer>> shard_output_buffers(num_shards);
  int inferred_num_heads = 0;
  int inferred_head_dim = 0;
  const size_t hidden_elements = static_cast<size_t>(seq_len) * hidden_dim;
  const size_t seq_sq = static_cast<size_t>(seq_len) * seq_len;

  for (size_t s = 0; s < num_shards; ++s) {
    if (shard_runners[s] == nullptr) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Flux3TextEncoderStage shard_runners[%d] must not be null.", s));
    }
    const std::string shard_label =
        absl::StrCat("Flux3TextEncoderStage shard_", s);
    ABSL_ASSIGN_OR_RETURN(shard_input_buffers[s],
                          shard_runners[s]->CreateInputBuffers(""));
    ABSL_ASSIGN_OR_RETURN(shard_output_buffers[s],
                          shard_runners[s]->CreateOutputBuffers(""));

    const auto& idx = config.shard_input_indices[s];
    const std::array<size_t, 4> indices = {idx.hidden, idx.attention_mask,
                                           idx.cos, idx.sin};
    ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(
        indices, shard_input_buffers[s].size(), shard_label));
    if (shard_output_buffers[s].size() != 1) {
      return absl::InvalidArgumentError(
          absl::StrFormat("%s expected 1 output buffer, got %d.", shard_label,
                          shard_output_buffers[s].size()));
    }

    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        shard_input_buffers[s][idx.hidden], hidden_elements,
        absl::StrCat(shard_label, " hidden")));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        shard_output_buffers[s][0], hidden_elements,
        absl::StrCat(shard_label, " output")));

    ABSL_ASSIGN_OR_RETURN(
        const size_t mask_elements,
        GetBufferNumElements(shard_input_buffers[s][idx.attention_mask]));
    if (mask_elements == 0 || mask_elements % seq_sq != 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s attention_mask elements (%d) must be a positive multiple of "
          "seq_len^2 (%d).",
          shard_label, mask_elements, seq_sq));
    }
    const int shard_heads = static_cast<int>(mask_elements / seq_sq);
    if (s == 0) {
      inferred_num_heads = shard_heads;
    } else if (shard_heads != inferred_num_heads) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s attention_mask head count (%d) does not match shard_0 (%d).",
          shard_label, shard_heads, inferred_num_heads));
    }
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        shard_input_buffers[s][idx.attention_mask], mask_elements,
        absl::StrCat(shard_label, " attention_mask")));

    ABSL_ASSIGN_OR_RETURN(
        const size_t cos_elements,
        GetBufferNumElements(shard_input_buffers[s][idx.cos]));
    if (cos_elements == 0 || cos_elements % seq_len != 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s cos elements (%d) must be a positive multiple of seq_len (%d).",
          shard_label, cos_elements, seq_len));
    }
    const int shard_head_dim = static_cast<int>(cos_elements / seq_len);
    if (shard_head_dim % 2 != 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s head_dim (%d) must be even.", shard_label, shard_head_dim));
    }
    if (s == 0) {
      inferred_head_dim = shard_head_dim;
    } else if (shard_head_dim != inferred_head_dim) {
      return absl::InvalidArgumentError(
          absl::StrFormat("%s head_dim (%d) does not match shard_0 (%d).",
                          shard_label, shard_head_dim, inferred_head_dim));
    }
    ABSL_RETURN_IF_ERROR(
        ValidateFloatBuffer(shard_input_buffers[s][idx.cos], cos_elements,
                            absl::StrCat(shard_label, " cos")));
    ABSL_RETURN_IF_ERROR(
        ValidateFloatBuffer(shard_input_buffers[s][idx.sin], cos_elements,
                            absl::StrCat(shard_label, " sin")));
  }

  DeviceResidentLinks device_links;
  device_links.mask_shared_with_shard0.assign(num_shards, false);
  device_links.cos_shared_with_shard0.assign(num_shards, false);
  device_links.sin_shared_with_shard0.assign(num_shards, false);
  device_links.hidden_linked_from_prev.assign(num_shards, false);
  if (IsNvidiaOmniDeviceResidentEnabled()) {
    const auto& idx0 = config.shard_input_indices[0];
    for (size_t s = 1; s < num_shards; ++s) {
      const auto& idxs = config.shard_input_indices[s];
      device_links.cos_shared_with_shard0[s] = TryLinkDeviceBuffers(
          shard_input_buffers[0][idx0.cos], shard_input_buffers[s][idxs.cos],
          device_resident_buffer_type);
      device_links.sin_shared_with_shard0[s] = TryLinkDeviceBuffers(
          shard_input_buffers[0][idx0.sin], shard_input_buffers[s][idxs.sin],
          device_resident_buffer_type);
      device_links.mask_shared_with_shard0[s] = TryLinkDeviceBuffers(
          shard_input_buffers[0][idx0.attention_mask],
          shard_input_buffers[s][idxs.attention_mask],
          device_resident_buffer_type);
      device_links.hidden_linked_from_prev[s] = TryLinkDeviceBuffers(
          shard_output_buffers[s - 1][0], shard_input_buffers[s][idxs.hidden],
          device_resident_buffer_type);
    }
  }

  const NvidiaDeviceCopyOps* resolved_copy_ops =
      device_copy_ops != nullptr ? device_copy_ops
                                 : &GetDefaultNvidiaDeviceCopyOps();

  return absl::WrapUnique(new Flux3TextEncoderStage(
      prompt_source, std::move(tokenizer), std::move(shard_runners),
      std::move(shard_input_buffers), std::move(shard_output_buffers),
      embed_table_fp16, std::move(config), hidden_dim, inferred_num_heads,
      inferred_head_dim, std::move(device_links), device_resident_buffer_type,
      resolved_copy_ops));
}

Flux3TextEncoderStage::Flux3TextEncoderStage(
    Stage<Text2ImagePrompt>* absl_nonnull prompt_source,
    std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::vector<std::unique_ptr<LiteRtRunner>> shard_runners,
    std::vector<std::vector<TensorBuffer>> shard_input_buffers,
    std::vector<std::vector<TensorBuffer>> shard_output_buffers,
    absl::string_view embed_table_fp16, Config config, int hidden_dim,
    int num_heads, int head_dim, DeviceResidentLinks device_links,
    LiteRtTensorBufferType device_resident_buffer_type,
    const NvidiaDeviceCopyOps* absl_nonnull device_copy_ops)
    : prompt_source_(*prompt_source),
      tokenizer_(std::move(tokenizer)),
      shard_runners_(std::move(shard_runners)),
      shard_input_buffers_(std::move(shard_input_buffers)),
      shard_output_buffers_(std::move(shard_output_buffers)),
      embed_table_fp16_(embed_table_fp16),
      config_(std::move(config)),
      hidden_dim_(hidden_dim),
      num_heads_(num_heads),
      head_dim_(head_dim),
      device_links_(std::move(device_links)),
      device_resident_buffer_type_(device_resident_buffer_type),
      device_copy_ops_(device_copy_ops) {}

bool Flux3TextEncoderStage::TryLinkPromptEmbedsTarget(
    std::shared_ptr<DeviceBufferHandover> handover,
    const NvidiaDeviceCopyOps* absl_nullable device_copy_ops) {
  if (!IsNvidiaOmniDeviceResidentEnabled() || handover == nullptr) {
    return false;
  }
  const NvidiaDeviceCopyOps* ops =
      device_copy_ops != nullptr ? device_copy_ops : device_copy_ops_;
  if (ops == nullptr || !ops->Available()) {
    return false;
  }
  const size_t seq_len = static_cast<size_t>(config_.framing.seq_len);
  const size_t tap_bytes =
      seq_len * static_cast<size_t>(hidden_dim_) * sizeof(float);
  const size_t dst_bytes =
      seq_len * static_cast<size_t>(config_.prompt_dim) * sizeof(float);
  auto dst_type = handover->buffer().TensorType();
  auto dst_packed = handover->buffer().PackedSize();
  if (!dst_type.HasValue() || dst_type->ElementType() != ElementType::Float32 ||
      !dst_packed.HasValue() || *dst_packed != dst_bytes ||
      TryGetDeviceBufferAddress(handover->buffer(), dst_bytes,
                                device_resident_buffer_type_) == 0) {
    return false;
  }
  for (size_t s = 0; s < shard_output_buffers_.size(); ++s) {
    auto tap_type = shard_output_buffers_[s][0].TensorType();
    auto tap_packed = shard_output_buffers_[s][0].PackedSize();
    if (!tap_type.HasValue() ||
        tap_type->ElementType() != ElementType::Float32 ||
        !tap_packed.HasValue() || *tap_packed != tap_bytes ||
        TryGetDeviceBufferAddress(shard_output_buffers_[s][0], tap_bytes,
                                  device_resident_buffer_type_) == 0) {
      return false;
    }
  }
  prompt_embeds_handover_ = std::move(handover);
  device_copy_ops_ = ops;
  return true;
}

bool Flux3TextEncoderStage::NeedScheduleInternal() const {
  return prompt_source_.HasOutput();
}

absl::Status Flux3TextEncoderStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  auto prompt = prompt_source_.GetOutput();
  if (absl::IsNotFound(prompt.status())) {
    return absl::OkStatus();
  }
  if (!prompt.ok()) {
    return prompt.status();
  }
  const auto encode_start = std::chrono::steady_clock::now();
  const auto duration_ms = [](std::chrono::steady_clock::time_point start,
                              std::chrono::steady_clock::time_point end) {
    return std::max(
        0.0, std::chrono::duration<double, std::milli>(end - start).count());
  };
  const Text2ImagePrompt& prompt_req = *prompt;
  const size_t num_shards = shard_runners_.size();

  TextEncodeTimingBreakdown breakdown;
  breakdown.stage = "flux3_text_encoder";
  if (num_shards > 1) {
    breakdown.handover_ms.reserve(num_shards - 1);
  }
  breakdown.shard_run_ms.reserve(num_shards);
  breakdown.mask_shared = device_links_.mask_shared_with_shard0;
  breakdown.hidden_linked = device_links_.hidden_linked_from_prev;

  ABSL_ASSIGN_OR_RETURN(std::vector<int> user_tokens,
                        tokenizer_->TextToTokenIds(absl::StrCat(
                            config_.framing.prompt_prefix, prompt_req.text)));
  ABSL_ASSIGN_OR_RETURN(FramedPromptIds framed,
                        FramePromptIds(user_tokens, config_.framing));
  const auto tokenize_end = std::chrono::steady_clock::now();
  breakdown.tokenize_ms = duration_ms(encode_start, tokenize_end);

  const int seq_len = config_.framing.seq_len;
  const size_t tap_elements = static_cast<size_t>(seq_len) * hidden_dim_;

  // Write shard 0 token embeddings directly into its locked TensorBuffer.
  {
    const auto& idx0 = config_.shard_input_indices[0];
    LITERT_ASSIGN_OR_RETURN(
        auto hidden_lock,
        TensorBufferScopedLock::Create<float>(
            shard_input_buffers_[0][idx0.hidden],
            TensorBuffer::LockMode::kWrite));
    ABSL_RETURN_IF_ERROR(LookupFp16TokenEmbeddingsInto(
        framed.input_ids, embed_table_fp16_, hidden_dim_,
        absl::MakeSpan(hidden_lock.second, tap_elements)));
  }
  const auto embed_end = std::chrono::steady_clock::now();
  breakdown.embed_ms = duration_ms(tokenize_end, embed_end);

  // Only rewrite the attention mask and pad-position RoPE when `real_len`
  // changes. Prefer uploading a single `[seq_len, seq_len]` plane and
  // broadcasting across `num_heads_` on device, falling back cleanly to host
  // locking when unavailable or on error.
  if (last_real_len_ != framed.real_len) {
    breakdown.mask_updated = true;
    last_real_len_ = -1;
    ABSL_ASSIGN_OR_RETURN(
        auto rope,
        BuildQwen3VlRotaryPosEmbed(seq_len, framed.real_len, head_dim_,
                                   config_.rope_theta,
                                   config_.pad_position_id));
    const size_t plane_elements = static_cast<size_t>(seq_len) * seq_len;
    const size_t mask_elements =
        static_cast<size_t>(num_heads_) * plane_elements;
    bool mask_updated_on_device = false;
    if (!mask_device_broadcast_disabled_ &&
        IsNvidiaOmniDeviceResidentEnabled() && device_copy_ops_ != nullptr &&
        device_copy_ops_->Available()) {
      mask_plane0_.resize(plane_elements);
      ABSL_RETURN_IF_ERROR(FillCausalPaddingAttentionMaskInto(
          seq_len, framed.real_len, /*num_heads=*/1,
          absl::MakeSpan(mask_plane0_)));
      const size_t plane_bytes = plane_elements * sizeof(float);
      mask_updated_on_device = true;
      for (size_t s = 0; s < num_shards; ++s) {
        if (device_links_.mask_shared_with_shard0[s]) {
          continue;
        }
        const auto& idx = config_.shard_input_indices[s];
        if (!BroadcastHostPlaneToDeviceTensor(
                shard_input_buffers_[s][idx.attention_mask],
                mask_plane0_.data(), plane_bytes,
                static_cast<size_t>(num_heads_), *device_copy_ops_,
                device_resident_buffer_type_)) {
          mask_updated_on_device = false;
          mask_device_broadcast_disabled_ = true;
          break;
        }
      }
    }
    for (size_t s = 0; s < num_shards; ++s) {
      const auto& idx = config_.shard_input_indices[s];
      if (!mask_updated_on_device &&
          !device_links_.mask_shared_with_shard0[s]) {
        LITERT_ASSIGN_OR_RETURN(
            auto mask_lock,
            TensorBufferScopedLock::Create<float>(
                shard_input_buffers_[s][idx.attention_mask],
                TensorBuffer::LockMode::kWrite));
        ABSL_RETURN_IF_ERROR(FillCausalPaddingAttentionMaskInto(
            seq_len, framed.real_len, num_heads_,
            absl::MakeSpan(mask_lock.second, mask_elements)));
      }
      if (!device_links_.cos_shared_with_shard0[s]) {
        LITERT_RETURN_IF_ERROR(shard_input_buffers_[s][idx.cos].Write<float>(
            absl::MakeConstSpan(rope.first)));
      }
      if (!device_links_.sin_shared_with_shard0[s]) {
        LITERT_RETURN_IF_ERROR(shard_input_buffers_[s][idx.sin].Write<float>(
            absl::MakeConstSpan(rope.second)));
      }
    }
    last_real_len_ = framed.real_len;
    const auto mask_end = std::chrono::steady_clock::now();
    breakdown.mask_ms = duration_ms(embed_end, mask_end);
  }

  for (size_t s = 0; s < num_shards; ++s) {
    const auto& idx = config_.shard_input_indices[s];
    if (s > 0) {
      if (!device_links_.hidden_linked_from_prev[s]) {
        const auto handover_start = std::chrono::steady_clock::now();
        LITERT_ASSIGN_OR_RETURN(auto prev_lock,
                                TensorBufferScopedLock::Create<float>(
                                    shard_output_buffers_[s - 1][0],
                                    TensorBuffer::LockMode::kRead));
        LITERT_RETURN_IF_ERROR(shard_input_buffers_[s][idx.hidden].Write<float>(
            absl::MakeConstSpan(prev_lock.second, tap_elements)));
        const auto handover_end = std::chrono::steady_clock::now();
        breakdown.handover_ms.push_back(
            duration_ms(handover_start, handover_end));
      } else {
        breakdown.handover_ms.push_back(0.0);
      }
    }

    const auto run_start = std::chrono::steady_clock::now();
    ABSL_RETURN_IF_ERROR(shard_runners_[s]->Run("", shard_input_buffers_[s],
                                                shard_output_buffers_[s]));
    const auto run_end = std::chrono::steady_clock::now();
    breakdown.shard_run_ms.push_back(duration_ms(run_start, run_end));
  }

  // Prefer on-device 2D interleave directly into the downstream denoiser's
  // prompt-embeddings buffer (avoiding D2H prefetch, host staging, and H2D
  // re-upload). Keep host fallback when `real_len <= 0` so downstream caption
  // counting works, or when unlinked, contended, or if device copy fails.
  const auto fetch_start = std::chrono::steady_clock::now();
  const size_t row_bytes = static_cast<size_t>(hidden_dim_) * sizeof(float);
  std::vector<float> prompt_embeds;
  const DeviceBufferHandover* prompt_embeds_device_target = nullptr;
  DeviceBufferHandover::Lease prompt_embeds_device_lease;
  DeviceBufferHandover::FlightToken prompt_embeds_flight_token;
  if (framed.real_len > 0 && prompt_embeds_handover_ != nullptr &&
      device_copy_ops_ != nullptr) {
    if (DeviceBufferHandover::Lease lease =
            prompt_embeds_handover_->TryAcquireLease();
        lease != nullptr) {
      std::vector<const TensorBuffer*> taps;
      taps.reserve(num_shards);
      for (size_t s = 0; s < num_shards; ++s) {
        taps.push_back(&shard_output_buffers_[s][0]);
      }
      if (InterleaveDeviceTapsToDeviceTensor(
              taps, prompt_embeds_handover_->buffer(),
              static_cast<size_t>(seq_len), row_bytes, *device_copy_ops_,
              device_resident_buffer_type_)) {
        prompt_embeds_device_target = prompt_embeds_handover_.get();
        prompt_embeds_device_lease = std::move(lease);
      } else {
        // Acquire host-flight token before dropping the failed lease so the
        // in-flight count never transiently drops to 0.
        prompt_embeds_flight_token = prompt_embeds_handover_->TrackHostPrompt();
      }
    }
  }
  if (prompt_embeds_device_lease == nullptr) {
    if (prompt_embeds_flight_token == nullptr &&
        prompt_embeds_handover_ != nullptr) {
      prompt_embeds_flight_token = prompt_embeds_handover_->TrackHostPrompt();
    }
    prompt_embeds.resize(static_cast<size_t>(seq_len) * config_.prompt_dim);
    for (size_t s = 0; s < num_shards; ++s) {
      LITERT_ASSIGN_OR_RETURN(
          auto tap_lock,
          TensorBufferScopedLock::Create<float>(shard_output_buffers_[s][0],
                                                TensorBuffer::LockMode::kRead));
      const float* src = tap_lock.second;
      for (int t = 0; t < seq_len; ++t) {
        std::memcpy(prompt_embeds.data() +
                        static_cast<size_t>(t) * config_.prompt_dim +
                        s * static_cast<size_t>(hidden_dim_),
                    src + static_cast<size_t>(t) * hidden_dim_, row_bytes);
      }
    }
  }

  const auto encode_end = std::chrono::steady_clock::now();
  breakdown.fetch_ms = duration_ms(fetch_start, encode_end);
  const double total_ms = duration_ms(encode_start, encode_end);
  breakdown.total_ms = total_ms;
  ABSL_LOG(INFO) << FormatTextEncodeTimingLine(breakdown);

  std::shared_ptr<StageDumpContext> stage_dump;
  if (!prompt_req.metadata.stage_dump_dir.empty()) {
    stage_dump = std::make_shared<StageDumpContext>(
        prompt_req.metadata.stage_dump_dir,
        prompt_req.metadata.stage_dump_image_index);
    for (size_t s = 0; s < num_shards; ++s) {
      ABSL_RETURN_IF_ERROR(stage_dump->DumpGraphOutputs(
          config_.shard_resource_names[s], config_.shard_output_names[s],
          absl::MakeSpan(shard_output_buffers_[s])));
    }
  }
  ImageGenTiming timing;
  timing.text_encode_ms = total_ms;
  timing.text_encode_breakdown = std::move(breakdown);
  timing.pipeline_start = encode_start;
  timing.has_pipeline_start = true;

  TextEncoderOutput output;
  output.metadata = prompt_req.metadata;
  output.prompt_embeds = std::move(prompt_embeds);
  output.prompt_embeds_device_target = prompt_embeds_device_target;
  output.prompt_embeds_device_lease = std::move(prompt_embeds_device_lease);
  output.prompt_embeds_flight_token = std::move(prompt_embeds_flight_token);
  output.active_len = framed.real_len;
  output.timing = std::move(timing);
  output.stage_dump = std::move(stage_dump);
  PushOutput(std::move(output));
  return absl::OkStatus();
}

}  // namespace litert::omni::text2image
