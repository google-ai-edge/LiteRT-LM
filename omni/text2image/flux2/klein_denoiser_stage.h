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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX2_KLEIN_DENOISER_STAGE_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX2_KLEIN_DENOISER_STAGE_H_

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "omni/base/litert_runner.h"
#include "omni/base/nvidia_cuda_copy.h"
#include "omni/base/stage.h"
#include "omni/text2image/flux2/flux2_model_config.h"
#include "omni/text2image/io_types.h"
#include "omni/text2image/text_encoder_stage.h"

namespace litert::omni::text2image {

// Input buffer indices for the 8 sharded FLUX.2-klein DiT subgraphs.
struct KleinDenoiserInputIndices {
  struct Initial {
    size_t hidden = 0;  // args_0: [1, tokens, packed_ch]
    size_t enc = 1;     // args_1: [1, seq_len, prompt_dim]
    size_t t = 2;       // args_2: [1]
  };
  struct DoubleBlock {
    size_t image = 0;    // args_0: [1, tokens, dit_hidden_dim]
    size_t text = 1;     // args_1: [1, seq_len, dit_hidden_dim]
    size_t cos = 2;      // args_2: [1, seq_len + tokens, 1, head_dim]
    size_t sin = 3;      // args_3: [1, seq_len + tokens, 1, head_dim]
    size_t mod_img = 4;  // args_4: [1, 6 * dit_hidden_dim]
    size_t mod_txt = 5;  // args_5: [1, 6 * dit_hidden_dim]
  };
  struct SingleBlock {
    size_t joint = 0;       // args_0: [1, seq_len + tokens, dit_hidden_dim]
    size_t cos = 1;         // args_1: [1, seq_len + tokens, 1, head_dim]
    size_t sin = 2;         // args_2: [1, seq_len + tokens, 1, head_dim]
    size_t mod_single = 3;  // args_3: [1, 3 * dit_hidden_dim]
  };
  struct Final {
    size_t joint = 0;  // args_0: [1, seq_len + tokens, dit_hidden_dim]
    size_t temb = 1;   // args_1: [1, dit_hidden_dim] (or [1] timestep)
  };

  Initial initial;
  std::array<DoubleBlock, 2> double_blocks = {};
  std::array<SingleBlock, 4> single_blocks = {};
  Final final_stage;
};

// Optional signature output tensor names per subgraph for `--stage_dump_dir`.
struct KleinDenoiserOutputNames {
  std::vector<std::string> initial;
  std::array<std::vector<std::string>, 2> double_blocks = {};
  std::array<std::vector<std::string>, 4> single_blocks = {};
  std::vector<std::string> final_stage;
};

// Stage 2 for sharded FLUX.2-klein models:
// Orchestrates the 8 DiT subgraphs (`dit_initial`, `dit_double_block_0..1`,
// `dit_single_block_0..3`, `dit_final`) across the FlowMatch Euler integration
// loop to produce denoised packed latents `[1, tokens, packed_ch]`.
class KleinDenoiserStage
    : public SingleThreadedStageWithDeque<DenoisedLatents> {
 public:
  using InputIndices = KleinDenoiserInputIndices;
  using OutputNames = KleinDenoiserOutputNames;

  struct Runners {
    std::unique_ptr<LiteRtRunner> initial;
    std::array<std::unique_ptr<LiteRtRunner>, 2> double_blocks;
    std::array<std::unique_ptr<LiteRtRunner>, 4> single_blocks;
    std::unique_ptr<LiteRtRunner> final_stage;
  };

  static absl::StatusOr<std::unique_ptr<KleinDenoiserStage>> Create(
      Stage<TextEncoderOutput>* absl_nonnull text_encoder,
      const Flux2ModelConfig& config, Runners runners,
      InputIndices input_indices = {},
      const Environment* absl_nullable env = nullptr,
      OutputNames output_names = {},
      const TensorBuffer* absl_nullable shared_joint_a = nullptr);

  // Test-only factory that allows overriding the device-resident buffer type
  // match predicate (defaults to `kNvidiaCudaTensorBufferType` in `Create`).
  static absl::StatusOr<std::unique_ptr<KleinDenoiserStage>> CreateForTesting(
      Stage<TextEncoderOutput>* absl_nonnull text_encoder,
      const Flux2ModelConfig& config, Runners runners,
      InputIndices input_indices, const Environment* absl_nullable env,
      LiteRtTensorBufferType device_resident_buffer_type,
      OutputNames output_names = {},
      const TensorBuffer* absl_nullable shared_joint_a = nullptr);

  // Returns a duplicate handle to the backing `joint_a` allocation when
  // zero-copy `[text; image]` aliasing is active so `ModelResources` can keep
  // it alive for the lifetime of its long-lived `CompiledModel`s and reuse it
  // across sessions.
  std::optional<TensorBuffer> DuplicateJointAAnchor() const;

  // Returns the device-resident prompt-embeddings handover slot targeting
  // `buffers_.initial_in[input_indices_.initial.enc]`, or nullptr when device
  // residency is disabled or the input buffer is not a matching device buffer.
  std::shared_ptr<DeviceBufferHandover> GetPromptEmbedsHandover() const {
    return prompt_embeds_handover_;
  }

  ~KleinDenoiserStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;

  absl::Status ScheduleInternal() override;

 private:
  struct Buffers {
    // Declared FIRST (destroyed LAST) so the backing `joint_a` allocation
    // outlives any non-owning offset views stored in `double_out[1]`.
    std::optional<TensorBuffer> joint_a_anchor;
    std::vector<TensorBuffer> initial_in;
    std::vector<TensorBuffer> initial_out;
    std::array<std::vector<TensorBuffer>, 2> double_in;
    std::array<std::vector<TensorBuffer>, 2> double_out;
    std::array<std::vector<TensorBuffer>, 4> single_in;
    std::array<std::vector<TensorBuffer>, 4> single_out;
    std::vector<TensorBuffer> final_in;
    std::vector<TensorBuffer> final_out;
  };

  struct DeviceResidentLinks {
    bool double0_image_from_initial = false;
    bool double0_text_from_initial = false;
    std::array<bool, 2> double_mod_img_from_initial = {false, false};
    std::array<bool, 2> double_mod_txt_from_initial = {false, false};
    std::array<bool, 4> single_mod_from_initial = {false, false, false, false};
    bool final_temb_from_initial = false;
    bool double1_image_from_double0 = false;
    bool double1_text_from_double0 = false;
    bool double1_concat_in_place = false;
    std::array<bool, 4> single_joint_from_prev = {false, false, false, false};
    bool final_joint_from_single3 = false;
  };

  KleinDenoiserStage(
      Stage<TextEncoderOutput>* absl_nonnull text_encoder,
      Flux2ModelConfig config, Runners runners, InputIndices input_indices,
      Buffers buffers, int dit_hidden_dim, bool initial_outputs_temb,
      DeviceResidentLinks device_links,
      std::shared_ptr<DeviceBufferHandover> prompt_embeds_handover,
      OutputNames output_names);

  Stage<TextEncoderOutput>& text_encoder_;
  const Flux2ModelConfig config_;
  const InputIndices input_indices_;
  // Declared BEFORE `runners_` (destroyed AFTER `runners_`) so owned runners
  // release any references to `double_out[1]` offset views before `buffers_`
  // destroys `joint_a_anchor`.
  Buffers buffers_;
  Runners runners_;
  const int dit_hidden_dim_;
  const bool initial_outputs_temb_;
  const DeviceResidentLinks device_links_;
  std::shared_ptr<DeviceBufferHandover> prompt_embeds_handover_;
  const OutputNames output_names_;
};

}  // namespace litert::omni::text2image

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX2_KLEIN_DENOISER_STAGE_H_
