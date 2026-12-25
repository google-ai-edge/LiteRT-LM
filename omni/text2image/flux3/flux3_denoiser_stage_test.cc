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
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/mock_litert_runner.h"
#include "omni/base/nvidia_cuda_copy.h"
#include "omni/base/stage.h"
#include "omni/text2image/flux3/flux3_math.h"
#include "omni/text2image/io_types.h"
#include "omni/text2image/text_encoder_stage.h"
#include "omni/utils/npy_reader.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::text2image {
namespace {

using ::testing::_;

class FakeTextEncoderSource
    : public SingleThreadedStageWithDeque<TextEncoderOutput> {
 public:
  void Push(TextEncoderOutput output) { PushOutput(std::move(output)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

TensorBuffer MakeHostFloatBuffer(const Environment& env,
                                 const std::vector<int32_t>& dims) {
  size_t elems = 1;
  for (const int32_t d : dims) {
    elems *= static_cast<size_t>(d);
  }
  auto buf = TensorBuffer::CreateManaged(
      env, TensorBufferType::kHostMemory,
      RankedTensorType(ElementType::Float32,
                       Layout(Dimensions(dims.begin(), dims.end()))),
      elems * sizeof(float));
  EXPECT_TRUE(buf.HasValue());
  return std::move(*buf);
}

TEST(Flux3DenoiserStageTest,
     TwoTimeInputsMasksDeviceResidentAndEulerUpdateMatchAcrossConfigs) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  const Environment& env = *env_or;

  struct Case {
    int img_size;
    int text_window;
    int real_len;
    int expected_natural_window;
    int dit_dim;
    int prompt_dim;
    int num_txt;
    int num_img;
    int num_sgl;
    int steps;
    LiteRtTensorBufferType buf_type;
  };
  const std::vector<Case> cases = {
      {32, 16, 6, 8, 8, 16, 2, 2, 2, 2, kLiteRtTensorBufferTypeHostMemory},
      {32, 80, 11, 16, 8, 32, 1, 1, 3, 2, kLiteRtTensorBufferTypeUnknown},
  };

  for (const Case& tc : cases) {
    const int grid = tc.img_size / 16;
    const int img_tokens = grid * grid;
    const int joint_tokens = tc.text_window + img_tokens;
    constexpr int kPackedCh = 128;
    constexpr int kRopeDim = 16;

    FakeTextEncoderSource te_source;
    Flux3DenoiserStage::Runners runners;
    std::vector<float> seen_sigma_cur;
    std::vector<float> seen_sigma_next;
    int txt_mode_runs = 0;
    std::vector<float> seen_txt_mask;
    std::vector<float> seen_joint_mask;

    // dit_initial
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, img_tokens, kPackedCh}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, tc.text_window, tc.prompt_dim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1}));
            bufs.push_back(MakeHostFloatBuffer(env, {1}));
            return bufs;
          });
      EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, img_tokens, tc.dit_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, tc.text_window, tc.dit_dim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * tc.dit_dim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * tc.dit_dim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * tc.dit_dim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * tc.dit_dim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, tc.dit_dim}));
            return bufs;
          });
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(tc.steps)
          .WillRepeatedly([&](absl::string_view,
                              absl::Span<const TensorBuffer> ins,
                              absl::Span<const TensorBuffer> outs)
                              -> absl::Status {
            float sc = 0.0f;
            float sn = 0.0f;
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[2])
                            .Read<float>(absl::MakeSpan(&sc, 1))
                            .HasValue());
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[3])
                            .Read<float>(absl::MakeSpan(&sn, 1))
                            .HasValue());
            seen_sigma_cur.push_back(sc);
            seen_sigma_next.push_back(sn);
            std::vector<float> img_out(
                static_cast<size_t>(img_tokens) * tc.dit_dim, 1.0f);
            std::vector<float> txt_out(
                static_cast<size_t>(tc.text_window) * tc.dit_dim, 2.0f);
            std::vector<float> mod_out(3 * tc.dit_dim, 0.5f);
            std::vector<float> temb_out(tc.dit_dim, 0.25f);
            EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                            .Write<float>(absl::MakeConstSpan(img_out))
                            .HasValue());
            EXPECT_TRUE(const_cast<TensorBuffer&>(outs[1])
                            .Write<float>(absl::MakeConstSpan(txt_out))
                            .HasValue());
            for (int m = 2; m <= 5; ++m) {
              EXPECT_TRUE(const_cast<TensorBuffer&>(outs[m])
                              .Write<float>(absl::MakeConstSpan(mod_out))
                              .HasValue());
            }
            EXPECT_TRUE(const_cast<TensorBuffer&>(outs[6])
                            .Write<float>(absl::MakeConstSpan(temb_out))
                            .HasValue());
            return absl::OkStatus();
          });
      runners.initial = std::move(r);
    }

    // dit_txt_mode_*
    for (int i = 0; i < tc.num_txt; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, tc.text_window, tc.dit_dim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * tc.dit_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, tc.text_window, 1, kRopeDim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, tc.text_window, 1, kRopeDim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, 1, 1, tc.text_window}));
            return bufs;
          });
      EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, tc.text_window, tc.dit_dim}));
            return bufs;
          });
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(tc.steps)
          .WillRepeatedly([&, i](absl::string_view,
                                 absl::Span<const TensorBuffer> ins,
                                 absl::Span<const TensorBuffer> outs)
                              -> absl::Status {
            ++txt_mode_runs;
            if (i == 0 && seen_txt_mask.empty()) {
              seen_txt_mask.resize(tc.text_window);
              EXPECT_TRUE(const_cast<TensorBuffer&>(ins[4])
                              .Read<float>(absl::MakeSpan(seen_txt_mask))
                              .HasValue());
            }
            std::vector<float> txt(
                static_cast<size_t>(tc.text_window) * tc.dit_dim);
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[0])
                            .Read<float>(absl::MakeSpan(txt))
                            .HasValue());
            for (float& v : txt) v += 1.0f;
            EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                            .Write<float>(absl::MakeConstSpan(txt))
                            .HasValue());
            return absl::OkStatus();
          });
      runners.txt_mode.push_back(std::move(r));
    }

    // dit_img_mode_*
    for (int i = 0; i < tc.num_img; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, img_tokens, tc.dit_dim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * tc.dit_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, img_tokens, 1, kRopeDim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, img_tokens, 1, kRopeDim}));
            return bufs;
          });
      EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, img_tokens, tc.dit_dim}));
            return bufs;
          });
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(tc.steps)
          .WillRepeatedly([&](absl::string_view,
                              absl::Span<const TensorBuffer> ins,
                              absl::Span<const TensorBuffer> outs)
                              -> absl::Status {
            std::vector<float> img(
                static_cast<size_t>(img_tokens) * tc.dit_dim);
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[0])
                            .Read<float>(absl::MakeSpan(img))
                            .HasValue());
            for (float& v : img) v += 1.0f;
            EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                            .Write<float>(absl::MakeConstSpan(img))
                            .HasValue());
            return absl::OkStatus();
          });
      runners.img_mode.push_back(std::move(r));
    }

    // dit_single_block_*
    for (int i = 0; i < tc.num_sgl; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, img_tokens, tc.dit_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, tc.text_window, tc.dit_dim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * tc.dit_dim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * tc.dit_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, joint_tokens, 1, kRopeDim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, joint_tokens, 1, kRopeDim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 1, joint_tokens}));
            return bufs;
          });
      EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, img_tokens, tc.dit_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, tc.text_window, tc.dit_dim}));
            return bufs;
          });
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(tc.steps)
          .WillRepeatedly([&, i](absl::string_view,
                                 absl::Span<const TensorBuffer> ins,
                                 absl::Span<const TensorBuffer> outs)
                              -> absl::Status {
            if (i == 0 && seen_joint_mask.empty()) {
              seen_joint_mask.resize(joint_tokens);
              EXPECT_TRUE(const_cast<TensorBuffer&>(ins[6])
                              .Read<float>(absl::MakeSpan(seen_joint_mask))
                              .HasValue());
            }
            std::vector<float> img(
                static_cast<size_t>(img_tokens) * tc.dit_dim);
            std::vector<float> txt(
                static_cast<size_t>(tc.text_window) * tc.dit_dim);
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[0])
                            .Read<float>(absl::MakeSpan(img))
                            .HasValue());
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[1])
                            .Read<float>(absl::MakeSpan(txt))
                            .HasValue());
            for (float& v : img) v += 1.0f;
            for (float& v : txt) v += 1.0f;
            EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                            .Write<float>(absl::MakeConstSpan(img))
                            .HasValue());
            EXPECT_TRUE(const_cast<TensorBuffer&>(outs[1])
                            .Write<float>(absl::MakeConstSpan(txt))
                            .HasValue());
            return absl::OkStatus();
          });
      runners.single_blocks.push_back(std::move(r));
    }

    // dit_final: outputs constant velocity equal to image[0] (1 + num_img +
    // num_sgl).
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, img_tokens, tc.dit_dim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, tc.dit_dim}));
            return bufs;
          });
      EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, img_tokens, kPackedCh}));
            return bufs;
          });
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(tc.steps)
          .WillRepeatedly([&](absl::string_view,
                              absl::Span<const TensorBuffer> ins,
                              absl::Span<const TensorBuffer> outs)
                              -> absl::Status {
            std::vector<float> img(
                static_cast<size_t>(img_tokens) * tc.dit_dim);
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[0])
                            .Read<float>(absl::MakeSpan(img))
                            .HasValue());
            std::vector<float> vel(
                static_cast<size_t>(img_tokens) * kPackedCh, img[0]);
            EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                            .Write<float>(absl::MakeConstSpan(vel))
                            .HasValue());
            return absl::OkStatus();
          });
      runners.final_stage = std::move(r);
    }

    Flux3DenoiserStage::Config cfg;
    cfg.img_size = tc.img_size;
    cfg.packed_ch = kPackedCh;
    cfg.dit_hidden_dim = tc.dit_dim;
    cfg.prompt_dim = tc.prompt_dim;
    cfg.text_window = tc.text_window;
    cfg.pad_multiple = 8;
    cfg.steps = tc.steps;
    cfg.default_seed = 7;
    cfg.flow_shift = 6.93f;
    cfg.dit_rope_axes_dim = {4, 4, 4, 4};
    cfg.dit_rope_theta = 10000.0f;
    cfg.image_rope_scale = 0.5f;

    ASSERT_OK_AND_ASSIGN(
        auto stage,
        Flux3DenoiserStage::CreateForTesting(&te_source, cfg,
                                             std::move(runners), tc.buf_type));

    const std::filesystem::path dump_dir =
        std::filesystem::path(::testing::TempDir()) /
        absl::StrFormat("flux3_den_%d_%d", tc.text_window, tc.num_sgl);
    std::filesystem::remove_all(dump_dir);
    absl::Cleanup rm_dump = [&] { std::filesystem::remove_all(dump_dir); };

    TextEncoderOutput te_out;
    te_out.active_len = tc.real_len;
    te_out.prompt_embeds.assign(
        static_cast<size_t>(tc.text_window) * tc.prompt_dim, 0.5f);
    te_out.metadata.num_inference_steps = 0;
    // Config 0 tests direct C++ caller setting seed > 0 without
    // has_explicit_seed; Config 1 tests explicit seed == 0 overriding
    // default_seed (7).
    const uint64_t expected_seed = (tc.text_window == 16) ? 42 : 0;
    te_out.metadata.seed = expected_seed;
    te_out.metadata.has_explicit_seed = (tc.text_window != 16);
    te_out.metadata.stage_dump_dir = dump_dir.string();
    te_out.metadata.stage_dump_image_index = 0;
    te_out.metadata.init_latent = InitLatentTensor{
        .source_shape = {1, kPackedCh, grid, grid},
        .channels = kPackedCh,
        .grid_h = grid,
        .grid_w = grid,
        .nchw_data = std::make_shared<const std::vector<float>>(
            static_cast<size_t>(kPackedCh) * grid * grid, 10.0f),
    };
    te_source.Push(std::move(te_out));
    ASSERT_OK(stage->Schedule());

    ASSERT_OK_AND_ASSIGN(DenoisedLatents denoised, stage->GetOutput());
    ASSERT_OK_AND_ASSIGN(const std::vector<float> expected_sigmas,
                         ComputeFlux3FlowMatchSigmas(tc.steps, 6.93f));
    ASSERT_EQ(seen_sigma_cur.size(), tc.steps);
    ASSERT_EQ(seen_sigma_next.size(), tc.steps);
    for (int s = 0; s < tc.steps; ++s) {
      EXPECT_FLOAT_EQ(seen_sigma_cur[s], expected_sigmas[s]);
      EXPECT_FLOAT_EQ(seen_sigma_next[s], expected_sigmas[s + 1]);
    }
    // `dit_txt_mode_*` runs EVERY step.
    EXPECT_EQ(txt_mode_runs, tc.steps * tc.num_txt);

    // Masks match expected natural window.
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> expected_txt_mask,
        BuildFlux3StaticWindowTextMask(tc.text_window,
                                       tc.expected_natural_window));
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> expected_joint_mask,
        BuildFlux3StaticWindowJointMask(tc.text_window,
                                        tc.expected_natural_window,
                                        img_tokens));
    EXPECT_EQ(seen_txt_mask, expected_txt_mask);
    EXPECT_EQ(seen_joint_mask, expected_joint_mask);

    // Velocity is constant v = 1 + num_img + num_sgl across all steps, and
    // sum(sigma_next - sigma_cur) = 0 - 1 = -1 -> final latent = 10 - v.
    const float expected_lat =
        10.0f - static_cast<float>(1 + tc.num_img + tc.num_sgl);
    ASSERT_EQ(denoised.packed_latents.size(),
              static_cast<size_t>(img_tokens) * kPackedCh);
    EXPECT_NEAR(denoised.packed_latents[0], expected_lat, 1e-4f);
    ASSERT_TRUE(denoised.timing.has_value());
    EXPECT_EQ(denoised.timing->img_size, tc.img_size);
    EXPECT_EQ(denoised.timing->steps, tc.steps);
    EXPECT_EQ(denoised.timing->seed, expected_seed);
    EXPECT_EQ(denoised.timing->denoise_step_ms.size(), tc.steps);

    // Verify `init_latent.npy` was written by `--stage_dump_dir`.
    ASSERT_OK_AND_ASSIGN(
        NpyFloat32Array init_dump,
        ReadNpyFloat32File((dump_dir / "img000" / "init_latent.npy").string()));
    EXPECT_EQ(init_dump.shape,
              (std::vector<int64_t>{1, img_tokens, kPackedCh}));
    EXPECT_FLOAT_EQ(init_dump.data[0], 10.0f);
  }
}

TEST(Flux3DenoiserStageTest, RejectsOversizedConfigBoundsAndPromptSteps) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  const Environment& env = *env_or;

  FakeTextEncoderSource te_source;
  auto make_valid_config = [] {
    Flux3DenoiserStage::Config cfg;
    cfg.img_size = 32;
    cfg.packed_ch = 128;
    cfg.dit_hidden_dim = 8;
    cfg.prompt_dim = 16;
    cfg.text_window = 16;
    cfg.pad_multiple = 8;
    cfg.steps = 2;
    cfg.flow_shift = 6.93f;
    cfg.dit_rope_axes_dim = {4, 4, 4, 4};
    cfg.dit_rope_theta = 10000.0f;
    cfg.image_rope_scale = 0.5f;
    return cfg;
  };

  // Config upper bounds fail before touching runners.
  {
    Flux3DenoiserStage::Config cfg = make_valid_config();
    cfg.text_window = 100000;
    Flux3DenoiserStage::Runners runners;
    runners.initial = std::make_unique<MockLiteRtRunner>();
    runners.final_stage = std::make_unique<MockLiteRtRunner>();
    EXPECT_THAT(Flux3DenoiserStage::Create(&te_source, cfg, std::move(runners)),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                       testing::HasSubstr("text_window")));
  }
  {
    Flux3DenoiserStage::Config cfg = make_valid_config();
    cfg.dit_rope_axes_dim = {10000, 4, 4, 4};
    Flux3DenoiserStage::Runners runners;
    runners.initial = std::make_unique<MockLiteRtRunner>();
    runners.final_stage = std::make_unique<MockLiteRtRunner>();
    EXPECT_THAT(Flux3DenoiserStage::Create(&te_source, cfg, std::move(runners)),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                       testing::HasSubstr("dit_rope_axes_dim")));
  }

  // Per-prompt num_inference_steps > 1000 is rejected before computing sigmas.
  {
    Flux3DenoiserStage::Config cfg = make_valid_config();
    constexpr int kImgTokens = 4;
    constexpr int kPackedCh = 128;
    Flux3DenoiserStage::Runners runners;
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, kImgTokens, kPackedCh}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, cfg.text_window, cfg.prompt_dim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1}));
            bufs.push_back(MakeHostFloatBuffer(env, {1}));
            return bufs;
          });
      EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, kImgTokens, cfg.dit_hidden_dim}));
            bufs.push_back(MakeHostFloatBuffer(
                env, {1, cfg.text_window, cfg.dit_hidden_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, 1, 3 * cfg.dit_hidden_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, 1, 3 * cfg.dit_hidden_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, 1, 3 * cfg.dit_hidden_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, 1, 3 * cfg.dit_hidden_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, 1, cfg.dit_hidden_dim}));
            return bufs;
          });
      runners.initial = std::move(r);
    }
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, kImgTokens, cfg.dit_hidden_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, 1, cfg.dit_hidden_dim}));
            return bufs;
          });
      EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, kImgTokens, kPackedCh}));
            return bufs;
          });
      runners.final_stage = std::move(r);
    }

    ASSERT_OK_AND_ASSIGN(
        auto stage,
        Flux3DenoiserStage::Create(&te_source, cfg, std::move(runners)));
    TextEncoderOutput te_out;
    te_out.active_len = 4;
    te_out.prompt_embeds.assign(
        static_cast<size_t>(cfg.text_window) * cfg.prompt_dim, 0.0f);
    te_out.metadata.num_inference_steps = 1001;
    te_source.Push(std::move(te_out));
    EXPECT_THAT(stage->Schedule(),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                       testing::HasSubstr("1001")));
  }
}

TEST(Flux3DenoiserStageTest,
     DefersHostEncWriteClearsOnRunFailureAndHoldsFlightToken) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  const Environment& env = *env_or;

  constexpr int kImgSize = 32;
  constexpr int kGrid = 2;
  constexpr int kImgTokens = kGrid * kGrid;
  constexpr int kPackedCh = 128;
  constexpr int kDitDim = 8;
  constexpr int kTextWindow = 16;
  constexpr int kPromptDim = 16;
  constexpr size_t kEncElems = kTextWindow * kPromptDim;

  Flux3DenoiserStage::Config cfg;
  cfg.img_size = kImgSize;
  cfg.packed_ch = kPackedCh;
  cfg.dit_hidden_dim = kDitDim;
  cfg.prompt_dim = kPromptDim;
  cfg.text_window = kTextWindow;
  cfg.pad_multiple = 8;
  cfg.steps = 1;
  cfg.flow_shift = 6.93f;
  cfg.dit_rope_axes_dim = {4, 4, 4, 4};
  cfg.dit_rope_theta = 10000.0f;
  cfg.image_rope_scale = 0.5f;

  FakeTextEncoderSource te_source;
  bool fail_initial_run = false;
  std::vector<float> seen_enc(kEncElems, -1.0f);
  Flux3DenoiserStage::Runners runners;
  {
    auto r = std::make_unique<MockLiteRtRunner>();
    EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kImgTokens, kPackedCh}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, kTextWindow, kPromptDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1}));
          bufs.push_back(MakeHostFloatBuffer(env, {1}));
          return bufs;
        });
    EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kImgTokens, kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, kTextWindow, kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, kDitDim}));
          return bufs;
        });
    EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
        .WillRepeatedly([&](absl::string_view,
                            absl::Span<const TensorBuffer> ins,
                            absl::Span<const TensorBuffer> outs)
                            -> absl::Status {
          EXPECT_TRUE(const_cast<TensorBuffer&>(ins[1])
                          .Read<float>(absl::MakeSpan(seen_enc))
                          .HasValue());
          if (fail_initial_run) {
            fail_initial_run = false;
            return absl::UnavailableError("injected initial failure");
          }
          for (const TensorBuffer& out : outs) {
            auto sz = out.PackedSize();
            EXPECT_TRUE(sz.HasValue());
            std::vector<float> zeros(*sz / sizeof(float), 0.0f);
            EXPECT_TRUE(const_cast<TensorBuffer&>(out)
                            .Write<float>(absl::MakeConstSpan(zeros))
                            .HasValue());
          }
          return absl::OkStatus();
        });
    runners.initial = std::move(r);
  }
  {
    auto r = std::make_unique<MockLiteRtRunner>();
    EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kImgTokens, kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, kDitDim}));
          return bufs;
        });
    EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kImgTokens, kPackedCh}));
          return bufs;
        });
    EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
        .WillRepeatedly(testing::Return(absl::OkStatus()));
    runners.final_stage = std::move(r);
  }

  ASSERT_OK_AND_ASSIGN(
      auto stage, Flux3DenoiserStage::CreateForTesting(
                      &te_source, cfg, std::move(runners),
                      kLiteRtTensorBufferTypeHostMemory));
  auto handover = stage->GetPromptEmbedsHandover();
  ASSERT_NE(handover, nullptr);

  // Seed `enc` with a sentinel (42.0f) via handover buffer.
  std::vector<float> sentinel(kEncElems, 42.0f);
  ASSERT_TRUE(const_cast<TensorBuffer&>(handover->buffer())
                  .Write<float>(absl::MakeConstSpan(sentinel))
                  .HasValue());

  // 1. Pre-loop setup failure (bad init_latent) must NOT overwrite `enc` and
  // must release its FlightToken.
  {
    TextEncoderOutput te_out;
    te_out.active_len = 4;
    te_out.prompt_embeds.assign(kEncElems, 77.0f);
    te_out.prompt_embeds_flight_token = handover->TrackHostPrompt();
    te_out.metadata.init_latent = InitLatentTensor{
        .source_shape = {1, kPackedCh, 1, 1},
        .channels = kPackedCh,
        .grid_h = 1,
        .grid_w = 1,
        .nchw_data =
            std::make_shared<const std::vector<float>>(kPackedCh, 1.0f),
    };
    EXPECT_TRUE(handover->IsInUse());
    te_source.Push(std::move(te_out));
    EXPECT_THAT(stage->Schedule(),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_FALSE(handover->IsInUse());
    std::vector<float> buf_after(kEncElems, -1.0f);
    ASSERT_TRUE(const_cast<TensorBuffer&>(handover->buffer())
                    .Read<float>(absl::MakeSpan(buf_after))
                    .HasValue());
    EXPECT_FLOAT_EQ(buf_after[0], 42.0f);
  }

  // 2. Step-0 Run() failure after host Write() must mark deferred host-write
  // state dirty and release the FlightToken so the next prompt is forced onto
  // the host path rather than acquiring a device lease.
  {
    TextEncoderOutput te_out;
    te_out.active_len = 4;
    te_out.prompt_embeds.assign(kEncElems, 99.0f);
    te_out.prompt_embeds_flight_token = handover->TrackHostPrompt();
    fail_initial_run = true;
    te_source.Push(std::move(te_out));
    EXPECT_THAT(stage->Schedule(),
                absl_testing::StatusIs(absl::StatusCode::kUnavailable));
    EXPECT_FALSE(handover->IsInUse());
    EXPECT_TRUE(handover->IsHostWriteDirty());
    EXPECT_EQ(handover->TryAcquireLease(), nullptr);
  }

  // 3. Recovery host-fallback prompt runs step-0 cleanly and clears
  // `IsHostWriteDirty()`.
  {
    TextEncoderOutput te_out;
    te_out.active_len = 4;
    te_out.prompt_embeds.assign(kEncElems, 77.0f);
    te_out.prompt_embeds_flight_token = handover->TrackHostPrompt();
    te_source.Push(std::move(te_out));
    ASSERT_OK(stage->Schedule());
    ASSERT_OK(stage->GetOutput());
    EXPECT_FLOAT_EQ(seen_enc[0], 77.0f);
    EXPECT_FALSE(handover->IsInUse());
    EXPECT_FALSE(handover->IsHostWriteDirty());
  }

  // 4. Subsequent device-handover prompt acquires a lease and sees its own
  // device embeddings.
  {
    DeviceBufferHandover::Lease lease = handover->TryAcquireLease();
    ASSERT_NE(lease, nullptr);
    std::vector<float> dev_vals(kEncElems, 12.5f);
    ASSERT_TRUE(const_cast<TensorBuffer&>(handover->buffer())
                    .Write<float>(absl::MakeConstSpan(dev_vals))
                    .HasValue());
    TextEncoderOutput te_out;
    te_out.active_len = 4;
    te_out.prompt_embeds_device_target = handover.get();
    te_out.prompt_embeds_device_lease = std::move(lease);
    te_source.Push(std::move(te_out));
    ASSERT_OK(stage->Schedule());
    ASSERT_OK(stage->GetOutput());
    EXPECT_FLOAT_EQ(seen_enc[0], 12.5f);
    EXPECT_FALSE(handover->IsInUse());
  }
}

TEST(Flux3DenoiserStageTest,
     CachesStaticWindowMasksOnHitAndUpdatesOnWindowChange) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  const Environment& env = *env_or;

  constexpr int kImgSize = 32;
  constexpr int kGrid = kImgSize / 16;
  constexpr int kImgTokens = kGrid * kGrid;
  constexpr int kTextWindow = 16;
  constexpr int kJointTokens = kTextWindow + kImgTokens;
  constexpr int kDitDim = 8;
  constexpr int kPromptDim = 16;
  constexpr int kPackedCh = 128;
  constexpr int kRopeDim = 16;

  FakeTextEncoderSource te_source;
  Flux3DenoiserStage::Runners runners;
  int prompt_idx = 0;
  std::vector<std::vector<float>> seen_txt_masks;
  std::vector<std::vector<float>> seen_joint_masks;

  // dit_initial
  {
    auto r = std::make_unique<MockLiteRtRunner>();
    EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kImgTokens, kPackedCh}));
          bufs.push_back(
              MakeHostFloatBuffer(env, {1, kTextWindow, kPromptDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1}));
          bufs.push_back(MakeHostFloatBuffer(env, {1}));
          return bufs;
        });
    EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kImgTokens, kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, kTextWindow, kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, kDitDim}));
          return bufs;
        });
    EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
        .Times(3)
        .WillRepeatedly([&](absl::string_view, absl::Span<const TensorBuffer>,
                            absl::Span<const TensorBuffer> outs) {
          std::vector<float> img_out(static_cast<size_t>(kImgTokens) * kDitDim,
                                     2.0f);
          EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                          .Write<float>(absl::MakeConstSpan(img_out))
                          .HasValue());
          return absl::OkStatus();
        });
    runners.initial = std::move(r);
  }

  // 1 txt_mode runner: inspects txt_mask and plants a sentinel after prompt 0
  // to verify prompt 1 (same natural_window) skips rewriting while prompt 2
  // (different natural_window) overwrites it.
  {
    auto r = std::make_unique<MockLiteRtRunner>();
    EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kTextWindow, kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * kDitDim}));
          bufs.push_back(
              MakeHostFloatBuffer(env, {1, kTextWindow, 1, kRopeDim}));
          bufs.push_back(
              MakeHostFloatBuffer(env, {1, kTextWindow, 1, kRopeDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 1, kTextWindow}));
          return bufs;
        });
    EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kTextWindow, kDitDim}));
          return bufs;
        });
    EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
        .Times(3)
        .WillRepeatedly([&](absl::string_view,
                            absl::Span<const TensorBuffer> ins,
                            absl::Span<const TensorBuffer>) {
          std::vector<float> mask(kTextWindow, 0.0f);
          EXPECT_TRUE(const_cast<TensorBuffer&>(ins[4])
                          .Read<float>(absl::MakeSpan(mask))
                          .HasValue());
          seen_txt_masks.push_back(mask);
          if (prompt_idx == 0) {
            // Plant a sentinel after prompt 0 finishes reading its mask.
            mask[0] = 42.0f;
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[4])
                            .Write<float>(absl::MakeConstSpan(mask))
                            .HasValue());
          }
          return absl::OkStatus();
        });
    runners.txt_mode.push_back(std::move(r));
  }

  // 1 single_block runner: same sentinel check for joint_mask.
  {
    auto r = std::make_unique<MockLiteRtRunner>();
    EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kImgTokens, kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, kTextWindow, kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 3 * kDitDim}));
          bufs.push_back(
              MakeHostFloatBuffer(env, {1, kJointTokens, 1, kRopeDim}));
          bufs.push_back(
              MakeHostFloatBuffer(env, {1, kJointTokens, 1, kRopeDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, 1, kJointTokens}));
          return bufs;
        });
    EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kImgTokens, kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, kTextWindow, kDitDim}));
          return bufs;
        });
    EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
        .Times(3)
        .WillRepeatedly([&](absl::string_view,
                            absl::Span<const TensorBuffer> ins,
                            absl::Span<const TensorBuffer> outs) {
          std::vector<float> mask(kJointTokens, 0.0f);
          EXPECT_TRUE(const_cast<TensorBuffer&>(ins[6])
                          .Read<float>(absl::MakeSpan(mask))
                          .HasValue());
          seen_joint_masks.push_back(mask);
          if (prompt_idx == 0) {
            mask[0] = 99.0f;
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[6])
                            .Write<float>(absl::MakeConstSpan(mask))
                            .HasValue());
          }
          std::vector<float> img(static_cast<size_t>(kImgTokens) * kDitDim);
          EXPECT_TRUE(const_cast<TensorBuffer&>(ins[0])
                          .Read<float>(absl::MakeSpan(img))
                          .HasValue());
          EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                          .Write<float>(absl::MakeConstSpan(img))
                          .HasValue());
          return absl::OkStatus();
        });
    runners.single_blocks.push_back(std::move(r));
  }

  // dit_final
  {
    auto r = std::make_unique<MockLiteRtRunner>();
    EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kImgTokens, kDitDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, kDitDim}));
          return bufs;
        });
    EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kImgTokens, kPackedCh}));
          return bufs;
        });
    EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
        .Times(3)
        .WillRepeatedly([&](absl::string_view,
                            absl::Span<const TensorBuffer> ins,
                            absl::Span<const TensorBuffer> outs) {
          std::vector<float> img(static_cast<size_t>(kImgTokens) * kDitDim);
          EXPECT_TRUE(const_cast<TensorBuffer&>(ins[0])
                          .Read<float>(absl::MakeSpan(img))
                          .HasValue());
          std::vector<float> vel(static_cast<size_t>(kImgTokens) * kPackedCh,
                                 img[0]);
          EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                          .Write<float>(absl::MakeConstSpan(vel))
                          .HasValue());
          return absl::OkStatus();
        });
    runners.final_stage = std::move(r);
  }

  Flux3DenoiserStage::Config cfg;
  cfg.img_size = kImgSize;
  cfg.packed_ch = kPackedCh;
  cfg.dit_hidden_dim = kDitDim;
  cfg.prompt_dim = kPromptDim;
  cfg.text_window = kTextWindow;
  cfg.pad_multiple = 8;
  cfg.steps = 1;
  cfg.default_seed = 7;
  cfg.flow_shift = 6.93f;
  cfg.dit_rope_axes_dim = {4, 4, 4, 4};
  cfg.dit_rope_theta = 10000.0f;
  cfg.image_rope_scale = 0.5f;

  ASSERT_OK_AND_ASSIGN(auto stage, Flux3DenoiserStage::CreateForTesting(
                                       &te_source, cfg, std::move(runners),
                                       kLiteRtTensorBufferTypeHostMemory));

  // Prompt 0 (active_len=6 -> natural_window=8),
  // Prompt 1 (active_len=7 -> natural_window=8, cache hit),
  // Prompt 2 (active_len=11 -> natural_window=16, cache miss).
  const std::array<int, 3> active_lens = {6, 7, 11};
  for (int p = 0; p < 3; ++p) {
    prompt_idx = p;
    TextEncoderOutput te_out;
    te_out.active_len = active_lens[p];
    te_out.prompt_embeds.assign(static_cast<size_t>(kTextWindow) * kPromptDim,
                                0.5f);
    te_out.metadata.num_inference_steps = 0;
    te_out.metadata.init_latent = InitLatentTensor{
        .source_shape = {1, kPackedCh, kGrid, kGrid},
        .channels = kPackedCh,
        .grid_h = kGrid,
        .grid_w = kGrid,
        .nchw_data = std::make_shared<const std::vector<float>>(
            static_cast<size_t>(kPackedCh) * kGrid * kGrid, 10.0f),
    };
    te_source.Push(std::move(te_out));
    ASSERT_OK(stage->Schedule());
    ASSERT_OK_AND_ASSIGN(DenoisedLatents denoised, stage->GetOutput());
    EXPECT_NEAR(denoised.packed_latents[0], 8.0f, 1e-4f);
  }

  ASSERT_EQ(seen_txt_masks.size(), 3);
  ASSERT_EQ(seen_joint_masks.size(), 3);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> expected_txt_w8,
                       BuildFlux3StaticWindowTextMask(kTextWindow, 8));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> expected_joint_w8,
      BuildFlux3StaticWindowJointMask(kTextWindow, 8, kImgTokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> expected_txt_w16,
                       BuildFlux3StaticWindowTextMask(kTextWindow, 16));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> expected_joint_w16,
      BuildFlux3StaticWindowJointMask(kTextWindow, 16, kImgTokens));

  EXPECT_EQ(seen_txt_masks[0], expected_txt_w8);
  EXPECT_EQ(seen_joint_masks[0], expected_joint_w8);
  // Prompt 1 hit the cache, so the sentinels planted after prompt 0 remain.
  EXPECT_FLOAT_EQ(seen_txt_masks[1][0], 42.0f);
  EXPECT_FLOAT_EQ(seen_joint_masks[1][0], 99.0f);
  // Prompt 2 missed the cache and overwrote with the full natural_window=16
  // masks.
  EXPECT_EQ(seen_txt_masks[2], expected_txt_w16);
  EXPECT_EQ(seen_joint_masks[2], expected_joint_w16);
}

}  // namespace
}  // namespace litert::omni::text2image
