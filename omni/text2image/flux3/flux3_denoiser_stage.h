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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_DENOISER_STAGE_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_DENOISER_STAGE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "omni/base/litert_runner.h"
#include "omni/base/nvidia_cuda_copy.h"
#include "omni/base/stage.h"
#include "omni/text2image/io_types.h"
#include "omni/text2image/text_encoder_stage.h"

namespace litert::omni::text2image {

// Input buffer indices for the sharded FLUX.3-klein DiT subgraphs.
struct Flux3DenoiserInputIndices {
  struct Initial {
    size_t hidden = 0;      // args_0: [1, T, packed_ch]
    size_t enc = 1;         // args_1: [1, L, prompt_dim]
    size_t sigma_cur = 2;   // args_2: [1]
    size_t sigma_next = 3;  // args_3: [1]
  };
  struct TxtMode {
    size_t text = 0;           // args_0: [1, L, D]
    size_t txt_early_mod = 1;  // args_1: [1, 1, M]
    size_t cos = 2;            // args_2: [1, L, 1, D_rope]
    size_t sin = 3;            // args_3: [1, L, 1, D_rope]
    size_t txt_mask = 4;       // args_4: [1, 1, 1, L]
  };
  struct ImgMode {
    size_t image = 0;          // args_0: [1, T, D]
    size_t img_early_mod = 1;  // args_1: [1, 1, M]
    size_t cos = 2;            // args_2: [1, T, 1, D_rope]
    size_t sin = 3;            // args_3: [1, T, 1, D_rope]
  };
  struct SingleBlock {
    size_t image = 0;           // args_0: [1, T, D]
    size_t text = 1;            // args_1: [1, L, D]
    size_t img_single_mod = 2;  // args_2: [1, 1, M]
    size_t txt_single_mod = 3;  // args_3: [1, 1, M]
    size_t cos = 4;             // args_4: [1, L + T, 1, D_rope]
    size_t sin = 5;             // args_5: [1, L + T, 1, D_rope]
    size_t joint_mask = 6;      // args_6: [1, 1, 1, L + T]
  };
  struct Final {
    size_t image = 0;       // args_0: [1, T, D]
    size_t image_temb = 1;  // args_1: [1, 1, D_temb]
  };

  Initial initial;
  std::vector<TxtMode> txt_mode;
  std::vector<ImgMode> img_mode;
  std::vector<SingleBlock> single_blocks;
  Final final_stage;
};

// Optional signature output tensor names per subgraph for `--stage_dump_dir`.
struct Flux3DenoiserOutputNames {
  std::vector<std::string> initial;
  std::vector<std::vector<std::string>> txt_mode;
  std::vector<std::vector<std::string>> img_mode;
  std::vector<std::vector<std::string>> single_blocks;
  std::vector<std::string> final_stage;
};

// Optional resource names per subgraph for `--stage_dump_dir`.
struct Flux3DenoiserResourceNames {
  std::string initial = "dit_initial";
  std::vector<std::string> txt_mode;
  std::vector<std::string> img_mode;
  std::vector<std::string> single_blocks;
  std::string final_stage = "dit_final";
};

// Geometry, RoPE, masking, and schedule parameters for `Flux3DenoiserStage`,
// populated from bundle metadata.
struct Flux3DenoiserConfig {
  int img_size = 0;
  int packed_ch = 0;
  int dit_hidden_dim = 0;
  int prompt_dim = 0;
  int text_window = 0;
  int pad_multiple = 0;
  int steps = 0;
  uint64_t default_seed = 42;
  float flow_shift = 0.0f;
  std::vector<int> dit_rope_axes_dim;
  float dit_rope_theta = 0.0f;
  float image_rope_scale = 0.0f;
  Flux3DenoiserInputIndices input_indices;
  Flux3DenoiserResourceNames resource_names;
  Flux3DenoiserOutputNames output_names;
};

// Stage 2 for FLUX.3-klein flow-map text-to-image models:
// Orchestrates `dit_initial`, `dit_txt_mode_*` (every step), `dit_img_mode_*`,
// `dit_single_block_*`, and `dit_final` across the constant-shift FlowMatch
// Euler loop to produce denoised packed latents `[1, T, packed_ch]`.
class Flux3DenoiserStage
    : public SingleThreadedStageWithDeque<DenoisedLatents> {
 public:
  using Config = Flux3DenoiserConfig;
  using InputIndices = Flux3DenoiserInputIndices;
  using OutputNames = Flux3DenoiserOutputNames;
  using ResourceNames = Flux3DenoiserResourceNames;

  struct Runners {
    std::unique_ptr<LiteRtRunner> initial;
    std::vector<std::unique_ptr<LiteRtRunner>> txt_mode;
    std::vector<std::unique_ptr<LiteRtRunner>> img_mode;
    std::vector<std::unique_ptr<LiteRtRunner>> single_blocks;
    std::unique_ptr<LiteRtRunner> final_stage;
  };

  static absl::StatusOr<std::unique_ptr<Flux3DenoiserStage>> Create(
      Stage<TextEncoderOutput>* absl_nonnull text_encoder, Config config,
      Runners runners);

  // Test-only factory that allows overriding the device-resident buffer type
  // match predicate (defaults to `kNvidiaCudaTensorBufferType` in `Create`).
  static absl::StatusOr<std::unique_ptr<Flux3DenoiserStage>> CreateForTesting(
      Stage<TextEncoderOutput>* absl_nonnull text_encoder, Config config,
      Runners runners, LiteRtTensorBufferType device_resident_buffer_type);

  // Returns the device-resident prompt-embeddings handover slot targeting
  // `buffers_.initial_in[config_.input_indices.initial.enc]`, or nullptr when
  // device residency is disabled or the input buffer is not a matching device
  // buffer.
  std::shared_ptr<DeviceBufferHandover> GetPromptEmbedsHandover() const {
    return prompt_embeds_handover_;
  }

  ~Flux3DenoiserStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;

  absl::Status ScheduleInternal() override;

 private:
  struct Buffers {
    std::vector<TensorBuffer> initial_in;
    std::vector<TensorBuffer> initial_out;
    std::vector<std::vector<TensorBuffer>> txt_mode_in;
    std::vector<std::vector<TensorBuffer>> txt_mode_out;
    std::vector<std::vector<TensorBuffer>> img_mode_in;
    std::vector<std::vector<TensorBuffer>> img_mode_out;
    std::vector<std::vector<TensorBuffer>> single_in;
    std::vector<std::vector<TensorBuffer>> single_out;
    std::vector<TensorBuffer> final_in;
    std::vector<TensorBuffer> final_out;
  };

  struct ElementCounts {
    size_t img_early_mod = 0;
    size_t txt_early_mod = 0;
    size_t img_single_mod = 0;
    size_t txt_single_mod = 0;
    size_t image_temb = 0;
  };

  struct DeviceResidentLinks {
    std::vector<bool> txt_text_from_prev;
    std::vector<bool> txt_mod_from_initial;
    std::vector<bool> txt_mask_shared_with_first;
    std::vector<bool> img_image_from_prev;
    std::vector<bool> img_mod_from_initial;
    std::vector<bool> single_image_from_prev;
    std::vector<bool> single_text_from_prev;
    std::vector<bool> single_img_mod_from_initial;
    std::vector<bool> single_txt_mod_from_initial;
    std::vector<bool> single_mask_shared_with_first;
    bool final_image_from_prev = false;
    bool final_temb_from_initial = false;
  };

  Flux3DenoiserStage(
      Stage<TextEncoderOutput>* absl_nonnull text_encoder, Config config,
      Runners runners, Buffers buffers, ElementCounts elem_counts,
      DeviceResidentLinks device_links,
      std::shared_ptr<DeviceBufferHandover> prompt_embeds_handover);

  Stage<TextEncoderOutput>& text_encoder_;
  const Config config_;
  Runners runners_;
  Buffers buffers_;
  const ElementCounts elem_counts_;
  const DeviceResidentLinks device_links_;
  std::shared_ptr<DeviceBufferHandover> prompt_embeds_handover_;
  int last_natural_window_ = -1;
};

}  // namespace litert::omni::text2image

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_DENOISER_STAGE_H_
