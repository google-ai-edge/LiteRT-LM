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

#include <string>
#include <vector>

#include "google/protobuf/any.pb.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "omni/text2image/flux3/flux3_image_klein.pb.h"
#include "runtime/proto/image_gen_model_type.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::text2image {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

lm::proto::Flux3ImageKlein MakeSampleProto(int img_size, int text_window,
                                           int num_te_shards,
                                           const std::vector<int>& taps,
                                           int dit_dim, int te_hidden_dim) {
  lm::proto::Flux3ImageKlein p;
  p.set_img_size(img_size);
  p.set_packed_ch(128);
  p.set_dit_dim(dit_dim);
  p.set_prompt_dim(num_te_shards * te_hidden_dim);
  for (const int t : taps) {
    p.add_tap_layers(t);
  }
  p.set_text_window(text_window);
  p.set_pad_multiple(8);
  p.set_pad_position_id(1);
  p.set_pad_token_id(0);
  p.set_prompt_prefix("user\n");
  p.add_prefix_token_ids(1);
  p.add_suffix_token_ids(2);
  p.add_suffix_token_ids(1);
  p.add_suffix_token_ids(3);
  p.set_default_steps(16);
  p.set_flow_shift(6.93f);
  for (const int axis : {4, 4, 4, 4}) {
    p.add_rope_axes_dims(axis);
  }
  p.set_rope_theta(10000.0f);
  p.set_image_rope_scale(0.5f);
  p.set_text_rope_theta(5000000.0f);
  for (int i = 0; i < 128; ++i) {
    p.add_latent_bn_scale(1.0f);
    p.add_latent_bn_shift(0.0f);
  }
  p.set_num_text_encoder_shards(num_te_shards);
  p.set_num_txt_mode_shards(2);
  p.set_num_img_mode_shards(2);
  p.set_num_single_block_shards(2);
  for (int i = 0; i < num_te_shards; ++i) {
    p.add_text_encoder_section_names(absl::StrCat("text_encoder_", i));
  }
  p.add_txt_mode_section_names("dit_txt_mode_0");
  p.add_txt_mode_section_names("dit_txt_mode_1");
  p.add_img_mode_section_names("dit_img_mode_0");
  p.add_img_mode_section_names("dit_img_mode_1");
  p.add_single_block_section_names(
      "tf_lite_diffusion_transformer_single_block_0");
  p.add_single_block_section_names(
      "tf_lite_diffusion_transformer_single_block_1");
  p.set_dit_initial_section_name("tf_lite_diffusion_transformer_initial");
  p.set_dit_final_section_name("tf_lite_diffusion_transformer_final");
  p.set_vae_decoder_section_name("tf_lite_image_decoder");
  p.set_text_embed_table_key("qwen3_vl_embed_fp16.bin");
  return p;
}

TEST(Flux3ModelConfigTest, UnpacksFourTapAndEightTapConfigsFromAnyMetadata) {
  // Config A: 4 taps, 16-token window.
  {
    lm::proto::Text2ImageMetadata meta;
    ASSERT_TRUE(meta.mutable_image_gen_model_type()
                    ->mutable_custom_model()
                    ->PackFrom(MakeSampleProto(32, 16, 4, {1, 2, 3, 4}, 32,
                                               16)));
    Flux3ModelConfig cfg;
    ASSERT_OK(PopulateFlux3ConfigFromMetadata(meta, cfg));
    EXPECT_EQ(cfg.img_size, 32);
    EXPECT_EQ(cfg.text_window, 16);
    EXPECT_EQ(cfg.num_text_encoder_shards, 4);
    EXPECT_EQ(cfg.prompt_dim, 64);
    EXPECT_THAT(cfg.tap_layers, ElementsAre(1, 2, 3, 4));
    EXPECT_FLOAT_EQ(cfg.flow_shift, 6.93f);
    EXPECT_EQ(cfg.steps, 16);
    EXPECT_EQ(cfg.text_embed_table_key, "qwen3_vl_embed_fp16.bin");
  }

  // Config B: 8 taps [4..32], 80-token window, 512x512.
  {
    lm::proto::Text2ImageMetadata meta;
    ASSERT_TRUE(meta.mutable_image_gen_model_type()
                    ->mutable_custom_model()
                    ->PackFrom(MakeSampleProto(
                        512, 80, 8, {4, 8, 12, 16, 20, 24, 28, 32}, 3072,
                        2560)));
    Flux3ModelConfig cfg;
    ASSERT_OK(PopulateFlux3ConfigFromMetadata(meta, cfg));
    EXPECT_EQ(cfg.img_size, 512);
    EXPECT_EQ(cfg.text_window, 80);
    EXPECT_EQ(cfg.num_text_encoder_shards, 8);
    EXPECT_EQ(cfg.prompt_dim, 8 * 2560);
    EXPECT_THAT(cfg.tap_layers, ElementsAre(4, 8, 12, 16, 20, 24, 28, 32));
    EXPECT_EQ(cfg.text_encoder_section_names.size(), 8);
  }
}

TEST(Flux3ModelConfigTest, RejectsMissingOrInvalidMetadataFields) {
  Flux3ModelConfig cfg;
  lm::proto::Text2ImageMetadata empty_meta;
  EXPECT_THAT(PopulateFlux3ConfigFromMetadata(empty_meta, cfg),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Flux3ImageKlein")));

  lm::proto::Flux3ImageKlein bad_taps =
      MakeSampleProto(32, 16, 4, {1, 2, 3}, 32, 16);
  EXPECT_THAT(PopulateFlux3ConfigFromProto(bad_taps, cfg),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("tap_layers")));

  lm::proto::Flux3ImageKlein bad_shift =
      MakeSampleProto(32, 16, 4, {1, 2, 3, 4}, 32, 16);
  bad_shift.set_flow_shift(0.0f);
  EXPECT_THAT(PopulateFlux3ConfigFromProto(bad_shift, cfg),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("flow_shift")));

  lm::proto::Flux3ImageKlein bad_sections =
      MakeSampleProto(32, 16, 4, {1, 2, 3, 4}, 32, 16);
  bad_sections.clear_txt_mode_section_names();
  EXPECT_THAT(PopulateFlux3ConfigFromProto(bad_sections, cfg),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("txt_mode")));

  lm::proto::Flux3ImageKlein huge_window =
      MakeSampleProto(32, 16, 4, {1, 2, 3, 4}, 32, 16);
  huge_window.set_text_window(100000);
  EXPECT_THAT(PopulateFlux3ConfigFromProto(huge_window, cfg),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("text_window")));

  lm::proto::Flux3ImageKlein huge_dit_dim =
      MakeSampleProto(32, 16, 4, {1, 2, 3, 4}, 32, 16);
  huge_dit_dim.set_dit_dim(100000);
  EXPECT_THAT(PopulateFlux3ConfigFromProto(huge_dit_dim, cfg),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("dit_dim")));

  lm::proto::Flux3ImageKlein huge_prompt_dim =
      MakeSampleProto(32, 16, 4, {1, 2, 3, 4}, 32, 16);
  huge_prompt_dim.set_prompt_dim(100000);
  EXPECT_THAT(PopulateFlux3ConfigFromProto(huge_prompt_dim, cfg),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("prompt_dim")));

  lm::proto::Flux3ImageKlein huge_pad =
      MakeSampleProto(32, 16, 4, {1, 2, 3, 4}, 32, 16);
  huge_pad.set_pad_multiple(100000);
  EXPECT_THAT(PopulateFlux3ConfigFromProto(huge_pad, cfg),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("pad_multiple")));

  lm::proto::Flux3ImageKlein huge_rope =
      MakeSampleProto(32, 16, 4, {1, 2, 3, 4}, 32, 16);
  huge_rope.set_rope_axes_dims(0, 10000);
  EXPECT_THAT(PopulateFlux3ConfigFromProto(huge_rope, cfg),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("rope_axes_dims")));

  lm::proto::Flux3ImageKlein huge_shards =
      MakeSampleProto(32, 16, 4, {1, 2, 3, 4}, 32, 16);
  huge_shards.set_num_txt_mode_shards(500);
  EXPECT_THAT(PopulateFlux3ConfigFromProto(huge_shards, cfg),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("txt_mode")));

  lm::proto::Flux3ImageKlein missing_pad_pos =
      MakeSampleProto(32, 16, 4, {1, 2, 3, 4}, 32, 16);
  missing_pad_pos.clear_pad_position_id();
  EXPECT_THAT(PopulateFlux3ConfigFromProto(missing_pad_pos, cfg),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("pad_position_id")));

  lm::proto::Flux3ImageKlein missing_pad_tok =
      MakeSampleProto(32, 16, 4, {1, 2, 3, 4}, 32, 16);
  missing_pad_tok.clear_pad_token_id();
  EXPECT_THAT(PopulateFlux3ConfigFromProto(missing_pad_tok, cfg),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("pad_token_id")));
}

}  // namespace
}  // namespace litert::omni::text2image
