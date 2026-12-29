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

#include "omni/text2image/flux3/flux3_model_config.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "omni/text2image/flux3/flux3_image_klein.pb.h"
#include "runtime/proto/image_gen_model_type.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"

namespace litert::omni::text2image {
namespace {

constexpr int kMaxImageSize = 4096;
constexpr int kMaxSteps = 1000;
constexpr int kMaxTextWindow = 4096;
constexpr int kMaxDitDim = 65536;
constexpr int kMaxPromptDim = 65536;
constexpr int kMaxPadMultiple = 4096;
constexpr int kMaxRopeAxisDim = 4096;
constexpr int kMaxShardCount = 256;

absl::Status ValidateSectionNames(const std::vector<std::string>& names,
                                  int expected_count, absl::string_view label) {
  if (expected_count < 0 || expected_count > kMaxShardCount) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3ModelConfig %s count (%d) must be in [0, %d].", label,
        expected_count, kMaxShardCount));
  }
  if (static_cast<int>(names.size()) != expected_count) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3ModelConfig %s section name count (%d) does not match shard "
        "count (%d).",
        label, names.size(), expected_count));
  }
  for (size_t i = 0; i < names.size(); ++i) {
    if (names[i].empty()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Flux3ModelConfig %s[%d] section name must not be empty.", label, i));
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateFiniteFloatVector(absl::Span<const float> values,
                                       size_t expected_size,
                                       absl::string_view label) {
  if (values.size() != expected_size) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3ModelConfig %s size (%d) must equal packed_ch (%d).", label,
        values.size(), expected_size));
  }
  for (size_t i = 0; i < values.size(); ++i) {
    if (!std::isfinite(values[i])) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Flux3ModelConfig %s[%d] must be finite.", label, i));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status ValidateFlux3ModelConfig(const Flux3ModelConfig& config) {
  if (config.img_size <= 0 || config.img_size % 16 != 0 ||
      config.img_size > kMaxImageSize) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3ModelConfig img_size (%d) must be a positive multiple of 16 "
        "<= %d.",
        config.img_size, kMaxImageSize));
  }
  if (config.packed_ch != 128) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3ModelConfig packed_ch (%d) must be 128 for AutoencoderKLFlux2 "
        "unpatchify.",
        config.packed_ch));
  }
  if (config.dit_dim <= 0 || config.dit_dim > kMaxDitDim) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3ModelConfig dit_dim (%d) must be in [1, %d].", config.dit_dim,
        kMaxDitDim));
  }
  if (config.num_text_encoder_shards <= 0 ||
      config.num_text_encoder_shards > kMaxShardCount) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3ModelConfig num_text_encoder_shards (%d) must be in [1, %d].",
        config.num_text_encoder_shards, kMaxShardCount));
  }
  if (static_cast<int>(config.tap_layers.size()) !=
      config.num_text_encoder_shards) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3ModelConfig tap_layers count (%d) must match "
        "num_text_encoder_shards (%d).",
        config.tap_layers.size(), config.num_text_encoder_shards));
  }
  if (config.prompt_dim <= 0 || config.prompt_dim > kMaxPromptDim ||
      config.prompt_dim % config.num_text_encoder_shards != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3ModelConfig prompt_dim (%d) must be a positive multiple of "
        "num_text_encoder_shards (%d) <= %d.",
        config.prompt_dim, config.num_text_encoder_shards, kMaxPromptDim));
  }
  if (config.text_window <= 0 || config.text_window > kMaxTextWindow) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3ModelConfig text_window (%d) must be in [1, %d].",
        config.text_window, kMaxTextWindow));
  }
  if (config.pad_multiple <= 0 || config.pad_multiple > kMaxPadMultiple) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3ModelConfig pad_multiple (%d) must be in [1, %d].",
        config.pad_multiple, kMaxPadMultiple));
  }
  if (config.pad_position_id < 0) {
    return absl::InvalidArgumentError(
        "Flux3ModelConfig pad_position_id must be >= 0.");
  }
  if (config.pad_token_id < 0) {
    return absl::InvalidArgumentError(
        "Flux3ModelConfig pad_token_id must be >= 0.");
  }
  const size_t min_framing =
      config.prefix_token_ids.size() + config.suffix_token_ids.size();
  if (static_cast<size_t>(config.text_window) <= min_framing) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3ModelConfig text_window (%d) must exceed framing token count "
        "(%d).",
        config.text_window, min_framing));
  }
  if (config.steps <= 0 || config.steps > kMaxSteps) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Flux3ModelConfig steps (%d) must be in [1, %d].", config.steps,
        kMaxSteps));
  }
  if (!std::isfinite(config.flow_shift) || config.flow_shift <= 0.0f) {
    return absl::InvalidArgumentError(
        "Flux3ModelConfig flow_shift must be positive finite.");
  }
  if (config.rope_axes_dims.size() != 4) {
    return absl::InvalidArgumentError(
        "Flux3ModelConfig rope_axes_dims must have 4 entries.");
  }
  for (const int axis_dim : config.rope_axes_dims) {
    if (axis_dim <= 0 || axis_dim % 2 != 0 || axis_dim > kMaxRopeAxisDim) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Flux3ModelConfig rope_axes_dims entries must be positive even "
          "<= %d, got %d.",
          kMaxRopeAxisDim, axis_dim));
    }
  }
  if (!std::isfinite(config.rope_theta) || config.rope_theta <= 0.0f) {
    return absl::InvalidArgumentError(
        "Flux3ModelConfig rope_theta must be positive finite.");
  }
  if (!std::isfinite(config.image_rope_scale) ||
      config.image_rope_scale <= 0.0f) {
    return absl::InvalidArgumentError(
        "Flux3ModelConfig image_rope_scale must be positive finite.");
  }
  if (!std::isfinite(config.text_rope_theta) ||
      config.text_rope_theta <= 0.0f) {
    return absl::InvalidArgumentError(
        "Flux3ModelConfig text_rope_theta must be positive finite.");
  }
  if (absl::Status s = ValidateFiniteFloatVector(
          config.latent_bn_scale, static_cast<size_t>(config.packed_ch),
          "latent_bn_scale");
      !s.ok()) {
    return s;
  }
  if (absl::Status s = ValidateFiniteFloatVector(
          config.latent_bn_shift, static_cast<size_t>(config.packed_ch),
          "latent_bn_shift");
      !s.ok()) {
    return s;
  }
  if (absl::Status s = ValidateSectionNames(config.text_encoder_section_names,
                                            config.num_text_encoder_shards,
                                            "text_encoder");
      !s.ok()) {
    return s;
  }
  if (absl::Status s = ValidateSectionNames(config.txt_mode_section_names,
                                            config.num_txt_mode_shards,
                                            "txt_mode");
      !s.ok()) {
    return s;
  }
  if (absl::Status s = ValidateSectionNames(config.img_mode_section_names,
                                            config.num_img_mode_shards,
                                            "img_mode");
      !s.ok()) {
    return s;
  }
  if (absl::Status s = ValidateSectionNames(config.single_block_section_names,
                                            config.num_single_block_shards,
                                            "single_block");
      !s.ok()) {
    return s;
  }
  if (config.dit_initial_section_name.empty() ||
      config.dit_final_section_name.empty() ||
      config.vae_decoder_section_name.empty() ||
      config.text_embed_table_key.empty()) {
    return absl::InvalidArgumentError(
        "Flux3ModelConfig dit_initial, dit_final, vae_decoder section names "
        "and text_embed_table_key must all be non-empty.");
  }
  return absl::OkStatus();
}

absl::Status PopulateFlux3ConfigFromProto(
    const lm::proto::Flux3ImageKlein& proto, Flux3ModelConfig& config) {
  Flux3ModelConfig next;
  next.default_seed = config.default_seed;
  next.textenc_backend = config.textenc_backend;
  next.dit_backend = config.dit_backend;
  next.vae_backend = config.vae_backend;
  next.gpu_precision = config.gpu_precision;
  next.textenc_gpu_precision = config.textenc_gpu_precision;
  next.dit_gpu_precision = config.dit_gpu_precision;
  next.vae_gpu_precision = config.vae_gpu_precision;

  if (proto.has_img_size()) next.img_size = proto.img_size();
  if (proto.has_packed_ch()) next.packed_ch = proto.packed_ch();
  if (proto.has_dit_dim()) next.dit_dim = proto.dit_dim();
  if (proto.has_prompt_dim()) next.prompt_dim = proto.prompt_dim();
  next.tap_layers.assign(proto.tap_layers().begin(), proto.tap_layers().end());

  if (proto.has_text_window()) next.text_window = proto.text_window();
  if (proto.has_pad_multiple()) next.pad_multiple = proto.pad_multiple();
  if (proto.has_pad_position_id()) {
    next.pad_position_id = proto.pad_position_id();
  }

  if (proto.has_pad_token_id()) next.pad_token_id = proto.pad_token_id();
  if (proto.has_prompt_prefix()) next.prompt_prefix = proto.prompt_prefix();
  next.prefix_token_ids.assign(proto.prefix_token_ids().begin(),
                               proto.prefix_token_ids().end());
  next.suffix_token_ids.assign(proto.suffix_token_ids().begin(),
                               proto.suffix_token_ids().end());

  if (proto.has_default_steps()) next.steps = proto.default_steps();
  if (proto.has_flow_shift()) next.flow_shift = proto.flow_shift();

  next.rope_axes_dims.assign(proto.rope_axes_dims().begin(),
                             proto.rope_axes_dims().end());
  if (proto.has_rope_theta()) next.rope_theta = proto.rope_theta();
  if (proto.has_image_rope_scale()) {
    next.image_rope_scale = proto.image_rope_scale();
  }
  if (proto.has_text_rope_theta()) {
    next.text_rope_theta = proto.text_rope_theta();
  }

  next.latent_bn_scale.assign(proto.latent_bn_scale().begin(),
                              proto.latent_bn_scale().end());
  next.latent_bn_shift.assign(proto.latent_bn_shift().begin(),
                              proto.latent_bn_shift().end());

  if (proto.has_num_text_encoder_shards()) {
    next.num_text_encoder_shards = proto.num_text_encoder_shards();
  }
  if (proto.has_num_txt_mode_shards()) {
    next.num_txt_mode_shards = proto.num_txt_mode_shards();
  }
  if (proto.has_num_img_mode_shards()) {
    next.num_img_mode_shards = proto.num_img_mode_shards();
  }
  if (proto.has_num_single_block_shards()) {
    next.num_single_block_shards = proto.num_single_block_shards();
  }
  next.text_encoder_section_names.assign(
      proto.text_encoder_section_names().begin(),
      proto.text_encoder_section_names().end());
  next.txt_mode_section_names.assign(proto.txt_mode_section_names().begin(),
                                     proto.txt_mode_section_names().end());
  next.img_mode_section_names.assign(proto.img_mode_section_names().begin(),
                                     proto.img_mode_section_names().end());
  next.single_block_section_names.assign(
      proto.single_block_section_names().begin(),
      proto.single_block_section_names().end());
  if (proto.has_dit_initial_section_name()) {
    next.dit_initial_section_name = proto.dit_initial_section_name();
  }
  if (proto.has_dit_final_section_name()) {
    next.dit_final_section_name = proto.dit_final_section_name();
  }
  if (proto.has_vae_decoder_section_name()) {
    next.vae_decoder_section_name = proto.vae_decoder_section_name();
  }
  if (proto.has_text_embed_table_key()) {
    next.text_embed_table_key = proto.text_embed_table_key();
  }
  if (absl::Status status = ValidateFlux3ModelConfig(next); !status.ok()) {
    return status;
  }
  config = std::move(next);
  return absl::OkStatus();
}

absl::Status PopulateFlux3ConfigFromMetadata(
    const lm::proto::Text2ImageMetadata& metadata, Flux3ModelConfig& config) {
  const auto& model_type = metadata.image_gen_model_type();
  if (!model_type.has_custom_model()) {
    return absl::InvalidArgumentError(
        "FLUX.3-klein requires Text2ImageMetadata.image_gen_model_type."
        "custom_model carrying litert.lm.proto.Flux3ImageKlein.");
  }
  if (!model_type.custom_model().Is<lm::proto::Flux3ImageKlein>()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Expected litert.lm.proto.Flux3ImageKlein in custom_model, got '",
        model_type.custom_model().type_url(), "'."));
  }
  lm::proto::Flux3ImageKlein proto;
  if (!model_type.custom_model().UnpackTo(&proto)) {
    return absl::InvalidArgumentError(
        "Failed to unpack Flux3ImageKlein from custom_model.");
  }
  return PopulateFlux3ConfigFromProto(proto, config);
}

}  // namespace litert::omni::text2image
