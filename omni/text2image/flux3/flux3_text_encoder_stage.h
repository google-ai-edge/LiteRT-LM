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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_TEXT_ENCODER_STAGE_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_TEXT_ENCODER_STAGE_H_

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "omni/base/litert_runner.h"
#include "omni/base/nvidia_cuda_copy.h"
#include "omni/base/stage.h"
#include "omni/text2image/prompt_source.h"
#include "omni/text2image/text_encoder_stage.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::text2image {

// Configuration for `Flux3TextEncoderStage` (variable-shard Qwen3-VL text
// encoder with host-side FP16 embedding lookup and per-prompt pad-position
// RoPE). All model geometry and framing values come from bundle metadata.
struct Flux3TextEncoderConfig {
  struct ShardInputIndices {
    size_t hidden = 0;          // args_0: [1, seq_len, hidden_dim]
    size_t attention_mask = 1;  // args_1: [1, num_heads, seq_len, seq_len]
    size_t cos = 2;             // args_2: [1, seq_len, head_dim]
    size_t sin = 3;             // args_3: [1, seq_len, head_dim]
  };

  // Token framing and static window length from metadata.
  TextEncoderConfig framing;
  // Concatenated N-tap output embedding dimension (`N * hidden_dim`).
  int prompt_dim = 0;
  // Qwen3-VL 1D RoPE base frequency theta from metadata.
  float rope_theta = 0.0f;
  // Position ID assigned to right-padded token slots `>= real_len`.
  int pad_position_id = 0;
  // Per-shard input buffer indices (empty defaults to {0, 1, 2, 3} per shard).
  std::vector<ShardInputIndices> shard_input_indices;
  // Optional resource names per shard for `--stage_dump_dir`.
  std::vector<std::string> shard_resource_names;
  // Optional signature output tensor names per shard for `--stage_dump_dir`.
  std::vector<std::vector<std::string>> shard_output_names;
};

// Stage 1 for FLUX.3-klein text-to-image models:
//   1. Tokenizes and frames the prompt to `framing.seq_len`, recording
//      `active_len = real_len` on `TextEncoderOutput`.
//   2. Looks up initial token embeddings `[1, seq_len, hidden_dim]` from the
//      host-side FP16 embedding table (`embed_table_fp16`).
//   3. Builds the per-prompt causal + padding mask
//      `[1, num_heads, seq_len, seq_len]` and Qwen3-VL 1D RoPE `(cos, sin)`
//      `[1, seq_len, head_dim]` using `pad_position_id` for padded slots.
//   4. Runs `N` encoder shards sequentially and interleaves their tap outputs
//      into `[1, seq_len, N * hidden_dim]`.
class Flux3TextEncoderStage
    : public SingleThreadedStageWithDeque<TextEncoderOutput> {
 public:
  using Config = Flux3TextEncoderConfig;
  using ShardInputIndices = Flux3TextEncoderConfig::ShardInputIndices;

  // Note: `embed_table_fp16` is a non-owning view; the caller must keep the
  // backing buffer alive for the lifetime of this stage.
  static absl::StatusOr<std::unique_ptr<Flux3TextEncoderStage>> Create(
      Stage<Text2ImagePrompt>* absl_nonnull prompt_source,
      std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::vector<std::unique_ptr<LiteRtRunner>> shard_runners,
      absl::string_view embed_table_fp16, Config config);

  // Test-only factory that allows overriding the device-resident buffer type
  // match predicate (defaults to `kNvidiaCudaTensorBufferType` in `Create`)
  // and optional device copy ops.
  static absl::StatusOr<std::unique_ptr<Flux3TextEncoderStage>>
  CreateForTesting(
      Stage<Text2ImagePrompt>* absl_nonnull prompt_source,
      std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::vector<std::unique_ptr<LiteRtRunner>> shard_runners,
      absl::string_view embed_table_fp16, Config config,
      LiteRtTensorBufferType device_resident_buffer_type,
      const NvidiaDeviceCopyOps* absl_nullable device_copy_ops = nullptr);

  // Links a downstream denoiser's device-resident prompt-embeddings buffer so
  // the N shard taps interleave directly on device via 2D device-to-device
  // copies without host staging or PCIe round-trips. Returns true if active;
  // falls back cleanly to host interleave when unavailable or contended.
  bool TryLinkPromptEmbedsTarget(
      std::shared_ptr<DeviceBufferHandover> handover,
      const NvidiaDeviceCopyOps* absl_nullable device_copy_ops = nullptr);

  ~Flux3TextEncoderStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;

  absl::Status ScheduleInternal() override;

 private:
  struct DeviceResidentLinks {
    std::vector<bool> mask_shared_with_shard0;
    std::vector<bool> cos_shared_with_shard0;
    std::vector<bool> sin_shared_with_shard0;
    std::vector<bool> hidden_linked_from_prev;
  };

  Flux3TextEncoderStage(
      Stage<Text2ImagePrompt>* absl_nonnull prompt_source,
      std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::vector<std::unique_ptr<LiteRtRunner>> shard_runners,
      std::vector<std::vector<TensorBuffer>> shard_input_buffers,
      std::vector<std::vector<TensorBuffer>> shard_output_buffers,
      absl::string_view embed_table_fp16, Config config, int hidden_dim,
      int num_heads, int head_dim, DeviceResidentLinks device_links,
      LiteRtTensorBufferType device_resident_buffer_type,
      const NvidiaDeviceCopyOps* absl_nonnull device_copy_ops);

  Stage<Text2ImagePrompt>& prompt_source_;
  const std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer_;
  std::vector<std::unique_ptr<LiteRtRunner>> shard_runners_;
  std::vector<std::vector<TensorBuffer>> shard_input_buffers_;
  std::vector<std::vector<TensorBuffer>> shard_output_buffers_;
  const absl::string_view embed_table_fp16_;
  const Config config_;
  const int hidden_dim_;
  const int num_heads_;
  const int head_dim_;
  const DeviceResidentLinks device_links_;
  const LiteRtTensorBufferType device_resident_buffer_type_;
  const NvidiaDeviceCopyOps* device_copy_ops_;
  std::shared_ptr<DeviceBufferHandover> prompt_embeds_handover_;
  // Reusable single-head `[seq_len, seq_len]` staging plane for on-device mask
  // broadcast (allocated lazily when device mask broadcast is active).
  std::vector<float> mask_plane0_;
  // Latched true if an attention_mask update fell back to host locking, so
  // subsequent updates never mix direct device writes with dirty host caches.
  bool mask_device_broadcast_disabled_ = false;
  // Cached `real_len` currently written to `attention_mask`, `cos`, and `sin`
  // input buffers (`-1` means uninitialized / invalidated).
  int last_real_len_ = -1;
};

}  // namespace litert::omni::text2image

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_TEXT_ENCODER_STAGE_H_
