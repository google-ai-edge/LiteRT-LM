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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_MODEL_CONFIG_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_MODEL_CONFIG_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "omni/text2image/flux3/flux3_image_klein.pb.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/text2image_metadata.pb.h"

namespace litert::omni::text2image {

// Model configuration for FLUX.3-klein text-to-image pipelines. All
// architecture, framing, schedule, RoPE, BatchNorm, shard-count, and section
// key fields are populated from the bundle's `Flux3ImageKlein` metadata.
struct Flux3ModelConfig {
  int img_size = 0;
  int packed_ch = 0;
  int dit_dim = 0;
  int prompt_dim = 0;
  std::vector<int> tap_layers;

  int text_window = 0;
  int pad_multiple = 0;
  int pad_position_id = -1;

  int32_t pad_token_id = -1;
  std::string prompt_prefix;
  std::vector<int32_t> prefix_token_ids;
  std::vector<int32_t> suffix_token_ids;

  int steps = 0;
  float flow_shift = 0.0f;
  uint64_t default_seed = 42;

  std::vector<int> rope_axes_dims;
  float rope_theta = 0.0f;
  float image_rope_scale = 0.0f;
  float text_rope_theta = 0.0f;

  std::vector<float> latent_bn_scale;
  std::vector<float> latent_bn_shift;

  int num_text_encoder_shards = 0;
  int num_txt_mode_shards = 0;
  int num_img_mode_shards = 0;
  int num_single_block_shards = 0;
  std::vector<std::string> text_encoder_section_names;
  std::vector<std::string> txt_mode_section_names;
  std::vector<std::string> img_mode_section_names;
  std::vector<std::string> single_block_section_names;
  std::string dit_initial_section_name;
  std::string dit_final_section_name;
  std::string vae_decoder_section_name;
  std::string text_embed_table_key;

  // Optional per-stage backend overrides (defaulting to the engine backend).
  std::optional<lm::Backend> textenc_backend;
  std::optional<lm::Backend> dit_backend;
  std::optional<lm::Backend> vae_backend;

  // Optional generic and per-stage GPU precision overrides.
  std::optional<GpuOptions::Precision> gpu_precision;
  std::optional<GpuOptions::Precision> textenc_gpu_precision;
  std::optional<GpuOptions::Precision> dit_gpu_precision;
  std::optional<GpuOptions::Precision> vae_gpu_precision;
};

// Validates that every architecture, schedule, RoPE, BatchNorm, shard-count,
// and section-name field in `config` is populated and consistent.
absl::Status ValidateFlux3ModelConfig(const Flux3ModelConfig& config);

// Populates `config` from a `Flux3ImageKlein` metadata proto and validates it.
absl::Status PopulateFlux3ConfigFromProto(
    const lm::proto::Flux3ImageKlein& proto, Flux3ModelConfig& config);

// Unpacks `Flux3ImageKlein` from `metadata.image_gen_model_type().custom_model`
// (`google.protobuf.Any`), populates `config`, and validates it.
absl::Status PopulateFlux3ConfigFromMetadata(
    const lm::proto::Text2ImageMetadata& metadata, Flux3ModelConfig& config);

}  // namespace litert::omni::text2image

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2IMAGE_FLUX3_FLUX3_MODEL_CONFIG_H_
