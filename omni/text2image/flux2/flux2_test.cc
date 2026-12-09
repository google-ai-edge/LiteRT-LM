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

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <initializer_list>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <ratio>
#include <string>
#include <system_error>  // NOLINT
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/log_entry.h"  // from @com_google_absl
#include "absl/log/log_sink.h"  // from @com_google_absl
#include "absl/log/log_sink_registry.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "litert/vendors/nvidia/cache_layout.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/mock_litert_runner.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/nvidia_cuda_copy.h"
#include "omni/base/nvidia_npu.h"
#include "omni/base/stage.h"
#include "omni/testing/test_bundle_utils.h"
#include "omni/text2image/flux2/flux2_denoiser_stage.h"
#include "omni/text2image/flux2/flux2_factory.h"
#include "omni/text2image/flux2/flux2_math.h"
#include "omni/text2image/flux2/flux2_model_config.h"
#include "omni/text2image/flux2/flux2_vae_decoder_stage.h"
#include "omni/text2image/flux2/klein_denoiser_stage.h"
#include "omni/text2image/flux2/klein_text_encoder_stage.h"
#include "omni/text2image/prompt_source.h"
#include "omni/text2image/stage_dump.h"
#include "omni/text2image/text2image_math.h"
#include "omni/text2image/text2image_session.h"
#include "omni/text2image/text_encoder_stage.h"
#include "omni/utils/npy_reader.h"
#include "omni/utils/tensor_utils.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/text2image_session_config.pb.h"
#include "runtime/util/file_util.h"
#include "runtime/util/nvidia_cache_env.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::omni::text2image {
namespace {

using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::HasSubstr;

class FakeTokenizer : public support::Tokenizer {
 public:
  explicit FakeTokenizer(support::TokenIds token_ids)
      : token_ids_(std::move(token_ids)) {}

  support::TokenizerType GetTokenizerType() const override {
    return support::TokenizerType::kHuggingFace;
  }

  absl::StatusOr<support::TokenIds> TextToTokenIds(
      absl::string_view text) const override {
    return token_ids_;
  }

  absl::StatusOr<int> TokenToId(absl::string_view token) override {
    return absl::NotFoundError("not implemented");
  }

  absl::StatusOr<std::string> TokenIdsToText(
      absl::Span<const int> token_ids, bool skip_special_tokens) override {
    return "";
  }

  std::vector<std::string> GetTokens() const override { return {}; }

  int GetVocabSize() const override { return 152000; }

 private:
  support::TokenIds token_ids_;
};

TEST(Flux2MathTest, ComputeFlowMatchSigmasMatchesReference) {
  auto sigmas = ComputeFlowMatchSigmas(/*steps=*/4, /*image_tokens=*/1024);
  ASSERT_OK(sigmas);
  ASSERT_EQ(sigmas->size(), 5);
  EXPECT_FLOAT_EQ((*sigmas)[0], 1.0f);
  EXPECT_FLOAT_EQ((*sigmas)[4], 0.0f);
  for (size_t i = 0; i + 1 < sigmas->size(); ++i) {
    EXPECT_GT((*sigmas)[i], (*sigmas)[i + 1]);
  }
  EXPECT_THAT((*sigmas)[1], FloatNear(0.958085f, 1e-4f));

  // Single-step schedule: [1.0, 0.0].
  auto single_step = ComputeFlowMatchSigmas(/*steps=*/1, /*image_tokens=*/256);
  ASSERT_OK(single_step);
  EXPECT_THAT(*single_step, ElementsAre(1.0f, 0.0f));

  // Above 4300 image tokens uses m200 directly.
  auto high_res = ComputeFlowMatchSigmas(/*steps=*/4, /*image_tokens=*/4301);
  ASSERT_OK(high_res);
  ASSERT_EQ(high_res->size(), 5);
  EXPECT_FLOAT_EQ((*high_res)[0], 1.0f);
  EXPECT_FLOAT_EQ((*high_res)[4], 0.0f);

  EXPECT_THAT(ComputeFlowMatchSigmas(/*steps=*/0, /*image_tokens=*/1024),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ComputeFlowMatchSigmas(/*steps=*/-2, /*image_tokens=*/1024),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ComputeFlowMatchSigmas(/*steps=*/4, /*image_tokens=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ComputeFlowMatchSigmas(/*steps=*/4, /*image_tokens=*/-10),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Flux2MathTest, SampleGaussianLatentsIsDeterministicAndSeedDependent) {
  auto empty = SampleGaussianLatents(/*count=*/0, /*seed=*/42);
  EXPECT_TRUE(empty.empty());

  auto sample_a = SampleGaussianLatents(/*count=*/64, /*seed=*/42);
  auto sample_b = SampleGaussianLatents(/*count=*/64, /*seed=*/42);
  auto sample_c = SampleGaussianLatents(/*count=*/64, /*seed=*/43);
  ASSERT_EQ(sample_a.size(), 64);
  EXPECT_EQ(sample_a, sample_b);
  EXPECT_NE(sample_a, sample_c);
}

TEST(Flux2MathTest, BuildPositionIds) {
  auto img_ids = BuildImagePositionIds(/*grid_h=*/2, /*grid_w=*/3);
  ASSERT_EQ(img_ids.size(), 2 * 3 * 4);
  // Row 1, Col 2 -> index (1*3 + 2)*4 = 20
  EXPECT_FLOAT_EQ(img_ids[20], 0.0f);
  EXPECT_FLOAT_EQ(img_ids[21], 1.0f);
  EXPECT_FLOAT_EQ(img_ids[22], 2.0f);
  EXPECT_FLOAT_EQ(img_ids[23], 0.0f);

  auto txt_ids = BuildTextPositionIds(/*seq_len=*/4);
  ASSERT_EQ(txt_ids.size(), 4 * 4);
  for (int i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(txt_ids[i * 4 + 0], 0.0f);
    EXPECT_FLOAT_EQ(txt_ids[i * 4 + 1], 0.0f);
    EXPECT_FLOAT_EQ(txt_ids[i * 4 + 2], 0.0f);
    EXPECT_FLOAT_EQ(txt_ids[i * 4 + 3], static_cast<float>(i));
  }
}

TEST(Flux2MathTest, UnpatchifyAndConvertNchwToRgb888) {
  // 1x1 patch (grid_h=1, grid_w=1), packed_ch=128 -> unpacked NCHW [1, 32, 2,
  // 2].
  std::vector<float> lat(128, 1.0f);
  std::vector<float> scale(128, 2.0f);
  std::vector<float> shift(128, 0.5f);
  auto unpacked =
      UnpatchifyLatents(lat, /*grid_h=*/1, /*grid_w=*/1, scale, shift);
  ASSERT_OK(unpacked);
  ASSERT_EQ(unpacked->size(), 128);
  for (float v : *unpacked) {
    EXPECT_FLOAT_EQ(v, 2.5f);
  }

  // Verify exact 2x2 spatial unpatchify ordering on a 1x2 patch grid
  // (out_h = 2, out_w = 4).
  std::vector<float> unit_scale(128, 1.0f);
  std::vector<float> zero_shift(128, 0.0f);
  std::vector<float> patterned_lat(2 * 128, 0.0f);
  for (int w = 0; w < 2; ++w) {
    for (int c = 0; c < 32; ++c) {
      for (int ph = 0; ph < 2; ++ph) {
        for (int pw = 0; pw < 2; ++pw) {
          const int p = (c * 2 + ph) * 2 + pw;
          const int y = ph;
          const int x = w * 2 + pw;
          patterned_lat[w * 128 + p] = static_cast<float>(c * 100 + y * 10 + x);
        }
      }
    }
  }
  auto unpacked_grid = UnpatchifyLatents(patterned_lat, /*grid_h=*/1,
                                         /*grid_w=*/2, unit_scale, zero_shift);
  ASSERT_OK(unpacked_grid);
  ASSERT_EQ(unpacked_grid->size(), 32 * 2 * 4);
  for (int c = 0; c < 32; ++c) {
    for (int y = 0; y < 2; ++y) {
      for (int x = 0; x < 4; ++x) {
        EXPECT_FLOAT_EQ((*unpacked_grid)[(c * 2 + y) * 4 + x],
                        static_cast<float>(c * 100 + y * 10 + x));
      }
    }
  }

  // Invalid UnpatchifyLatents arguments.
  EXPECT_THAT(UnpatchifyLatents(lat, /*grid_h=*/0, /*grid_w=*/1, scale, shift),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(UnpatchifyLatents(lat, /*grid_h=*/1, /*grid_w=*/0, scale, shift),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      UnpatchifyLatents(lat, /*grid_h=*/1, /*grid_w=*/1,
                        /*bn_scale=*/std::vector<float>(64, 1.0f), shift),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(UnpatchifyLatents(lat, /*grid_h=*/1, /*grid_w=*/1, scale,
                                /*bn_shift=*/std::vector<float>(64, 0.0f)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(UnpatchifyLatents(lat, /*grid_h=*/2, /*grid_w=*/2, scale, shift),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // NCHW [1, 3, 1, 2] -> 2 pixels: pixel 0 = (-1, 0, 1), pixel 1 = (1, 0, -1),
  // plus out-of-range clamping (-2.5 -> 0, 3.0 -> 255).
  std::vector<float> nchw = {
      -1.0f, 3.0f,  // R
      0.0f,  0.0f,  // G
      1.0f,  -2.5f  // B
  };
  auto rgb = ConvertNchwToRgb888(nchw, /*height=*/1, /*width=*/2);
  ASSERT_OK(rgb);
  EXPECT_THAT(*rgb, ElementsAre(0, 128, 255, 255, 128, 0));

  // Non-finite (NaN / Inf) handling in ConvertNchwToRgb888: NaN maps safely to
  // 0, +Inf clamps to 255, -Inf clamps to 0.
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  const float inf_val = std::numeric_limits<float>::infinity();
  std::vector<float> nonfinite_nchw = {nan_val, inf_val, -inf_val};
  auto nonfinite_rgb =
      ConvertNchwToRgb888(nonfinite_nchw, /*height=*/1, /*width=*/1);
  ASSERT_OK(nonfinite_rgb);
  EXPECT_THAT(*nonfinite_rgb, ElementsAre(0, 255, 0));

  // Invalid ConvertNchwToRgb888 arguments.
  EXPECT_THAT(ConvertNchwToRgb888(nchw, /*height=*/0, /*width=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ConvertNchwToRgb888(nchw, /*height=*/1, /*width=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ConvertNchwToRgb888(nchw, /*height=*/2, /*width=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Flux2MathTest, UnpatchifyLatentsIntoMatchesScalarFormulaAndValidates) {
  constexpr int kGridH = 2;
  constexpr int kGridW = 3;
  constexpr int kOutH = kGridH * 2;
  constexpr int kOutW = kGridW * 2;
  std::vector<float> scale(128);
  std::vector<float> shift(128);
  for (int p = 0; p < 128; ++p) {
    scale[p] = 0.5f + 0.01f * static_cast<float>(p);
    shift[p] = -0.25f + 0.005f * static_cast<float>(p);
  }
  std::vector<float> packed(static_cast<size_t>(kGridH) * kGridW * 128);
  for (size_t i = 0; i < packed.size(); ++i) {
    packed[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.125f;
  }

  std::vector<float> out(packed.size(), -999.0f);
  ASSERT_OK(UnpatchifyLatentsInto(packed, kGridH, kGridW, scale, shift,
                                  absl::MakeSpan(out)));
  ASSERT_OK_AND_ASSIGN(std::vector<float> alloc_out,
                       UnpatchifyLatents(packed, kGridH, kGridW, scale, shift));
  EXPECT_EQ(out, alloc_out);

  // Verify every single element against the exact reference formula.
  for (int h = 0; h < kGridH; ++h) {
    for (int w = 0; w < kGridW; ++w) {
      const size_t tok = static_cast<size_t>(h * kGridW + w);
      for (int c = 0; c < 32; ++c) {
        for (int ph = 0; ph < 2; ++ph) {
          for (int pw = 0; pw < 2; ++pw) {
            const int p = (c * 2 + ph) * 2 + pw;
            const float expected = packed[tok * 128 + p] * scale[p] + shift[p];
            const size_t nchw_idx =
                (static_cast<size_t>(c) * kOutH + (h * 2 + ph)) * kOutW +
                (w * 2 + pw);
            EXPECT_FLOAT_EQ(out[nchw_idx], expected);
          }
        }
      }
    }
  }

  // Output span size mismatch is rejected.
  std::vector<float> wrong_out(packed.size() - 1, 0.0f);
  EXPECT_THAT(UnpatchifyLatentsInto(packed, kGridH, kGridW, scale, shift,
                                    absl::MakeSpan(wrong_out)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Flux2ModelConfigTest, DefaultBnVectorsHave128Elements) {
  EXPECT_EQ(DefaultFlux2LatentBnScale().size(), 128);
  EXPECT_EQ(DefaultFlux2LatentBnShift().size(), 128);

  Flux2ModelConfig default_config;
  EXPECT_EQ(default_config.seq_len, 256);
  EXPECT_EQ(default_config.img_size, 512);
  EXPECT_EQ(default_config.packed_ch, 128);
  EXPECT_EQ(default_config.prompt_dim, 7680);
  EXPECT_EQ(default_config.steps, 4);
  EXPECT_EQ(default_config.latent_bn_scale.size(), 128);
  EXPECT_EQ(default_config.latent_bn_shift.size(), 128);
}

TEST(Flux2ModelConfigTest, PopulateFlux2ConfigFromProtoPopulatesFields) {
  lm::proto::BonsaiFlux2 bonsai_proto;
  auto* params = bonsai_proto.mutable_flux2_params();
  params->set_seq_len(128);
  params->set_img_size(256);
  params->set_packed_ch(128);
  params->set_prompt_dim(7680);
  params->set_default_steps(6);
  params->add_latent_bn_scale(1.25f);
  params->add_latent_bn_scale(2.25f);
  params->add_latent_bn_shift(-0.25f);
  params->add_latent_bn_shift(0.75f);

  Flux2ModelConfig config;
  EXPECT_OK(PopulateFlux2ConfigFromProto(bonsai_proto, config));
  EXPECT_EQ(config.seq_len, 128);
  EXPECT_EQ(config.img_size, 256);
  EXPECT_EQ(config.packed_ch, 128);
  EXPECT_EQ(config.prompt_dim, 7680);
  EXPECT_EQ(config.steps, 6);
  EXPECT_THAT(config.latent_bn_scale, ElementsAre(1.25f, 2.25f));
  EXPECT_THAT(config.latent_bn_shift, ElementsAre(-0.25f, 0.75f));

  lm::proto::Flux2Klein klein_proto;
  *klein_proto.mutable_flux2_params() = *params;
  klein_proto.mutable_flux2_params()->set_default_steps(8);
  Flux2ModelConfig klein_config;
  EXPECT_OK(PopulateFlux2ConfigFromProto(klein_proto, klein_config));
  EXPECT_EQ(klein_config.steps, 8);
  EXPECT_THAT(klein_config.latent_bn_scale, ElementsAre(1.25f, 2.25f));

  // Empty proto leaves existing fields unchanged.
  lm::proto::BonsaiFlux2 empty_proto;
  EXPECT_OK(PopulateFlux2ConfigFromProto(empty_proto, klein_config));
  EXPECT_EQ(klein_config.seq_len, 128);
  EXPECT_EQ(klein_config.img_size, 256);
  EXPECT_EQ(klein_config.steps, 8);
  EXPECT_THAT(klein_config.latent_bn_scale, ElementsAre(1.25f, 2.25f));

  // Out-of-bounds proto values are ignored, preserving valid config values.
  lm::proto::BonsaiFlux2 oversized_proto;
  auto* bad_params = oversized_proto.mutable_flux2_params();
  bad_params->set_seq_len(8192);
  bad_params->set_img_size(8192);
  bad_params->set_packed_ch(2048);
  bad_params->set_prompt_dim(100000);
  bad_params->set_default_steps(2000);
  EXPECT_OK(PopulateFlux2ConfigFromProto(oversized_proto, klein_config));
  EXPECT_EQ(klein_config.seq_len, 128);
  EXPECT_EQ(klein_config.img_size, 256);
  EXPECT_EQ(klein_config.packed_ch, 128);
  EXPECT_EQ(klein_config.prompt_dim, 7680);
  EXPECT_EQ(klein_config.steps, 8);
}

class Flux2StagesTest : public ::testing::Test {
 protected:
  struct BufferSpec {
    ElementType element_type;
    std::vector<int> dims;
    size_t elem_size;
  };

  void SetUp() override {
    auto env = Environment::Create({});
    ASSERT_TRUE(env.HasValue());
    env_ = std::make_unique<Environment>(std::move(*env));
  }

  absl::StatusOr<TensorBuffer> CreateBuffer(ElementType element_type,
                                            const std::vector<int>& dims,
                                            size_t elem_size) {
    RankedTensorType type(element_type,
                          Layout(Dimensions(dims.begin(), dims.end())));
    size_t num_elements = 1;
    for (int d : dims) num_elements *= d;
    LITERT_ASSIGN_OR_RETURN(
        auto buf,
        TensorBuffer::CreateManaged(*env_, TensorBufferType::kHostMemory,
                                    std::move(type), num_elements * elem_size));
    return buf;
  }

  void ExpectBuffers(MockLiteRtRunner& runner,
                     std::vector<BufferSpec> input_specs,
                     std::vector<BufferSpec> output_specs) {
    EXPECT_CALL(runner, CreateInputBuffers(absl::string_view("")))
        .WillOnce(
            [this, input_specs = std::move(input_specs)](absl::string_view)
                -> absl::StatusOr<std::vector<TensorBuffer>> {
              std::vector<TensorBuffer> bufs;
              bufs.reserve(input_specs.size());
              for (const auto& spec : input_specs) {
                ABSL_ASSIGN_OR_RETURN(
                    TensorBuffer buf,
                    CreateBuffer(spec.element_type, spec.dims, spec.elem_size));
                bufs.push_back(std::move(buf));
              }
              return bufs;
            });
    EXPECT_CALL(runner, CreateOutputBuffers(absl::string_view("")))
        .WillOnce(
            [this, output_specs = std::move(output_specs)](absl::string_view)
                -> absl::StatusOr<std::vector<TensorBuffer>> {
              std::vector<TensorBuffer> bufs;
              bufs.reserve(output_specs.size());
              for (const auto& spec : output_specs) {
                ABSL_ASSIGN_OR_RETURN(
                    TensorBuffer buf,
                    CreateBuffer(spec.element_type, spec.dims, spec.elem_size));
                bufs.push_back(std::move(buf));
              }
              return bufs;
            });
  }

  std::unique_ptr<Environment> env_;
};

TEST_F(Flux2StagesTest, EndToEndStagesWithMockRunners) {
  // Use scaled-down dimensions for fast unit testing:
  // seq_len = 16, prompt_dim = 8, img_size = 16 (tokens = 1, grid_h = 1,
  // grid_w = 1), steps = 2.
  Flux2ModelConfig config;
  config.seq_len = 16;
  config.prompt_dim = 8;
  config.img_size = 16;
  config.packed_ch = 128;
  config.steps = 2;

  PushPromptSource prompt_source(ImageGenInputMetadata{
      .width = 16, .height = 16, .num_inference_steps = 2, .seed = 7});

  // 1. Text Encoder Stage
  auto textenc_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *textenc_runner,
      {{ElementType::Int32, {1, config.seq_len}, 4},
       {ElementType::Int32, {1, config.seq_len}, 4}},
      {{ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4}});
  EXPECT_CALL(*textenc_runner, Run(absl::string_view(""), _, _))
      .WillOnce([&config](absl::string_view,
                          absl::Span<const TensorBuffer> inputs,
                          absl::Span<const TensorBuffer> outputs) {
        EXPECT_EQ(inputs.size(), 2);
        EXPECT_EQ(outputs.size(), 1);
        std::vector<float> fake_embeds(config.seq_len * config.prompt_dim,
                                       0.25f);
        auto& out = const_cast<TensorBuffer&>(outputs[0]);
        auto status = out.Write<float>(fake_embeds);
        EXPECT_TRUE(status.HasValue());
        return absl::OkStatus();
      });

  TextEncoderStage::Config textenc_config;
  textenc_config.seq_len = config.seq_len;
  auto textenc_stage = TextEncoderStage::Create(
      &prompt_source,
      std::make_unique<FakeTokenizer>(support::TokenIds{872, 198, 11, 22}),
      std::move(textenc_runner), textenc_config);
  ASSERT_OK(textenc_stage);

  // 2. Denoiser Stage
  auto dit_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *dit_runner,
      {{ElementType::Float32, {1, 1, 128}, 4},
       {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
       {ElementType::Float32, {1}, 4},
       {ElementType::Float32, {1, 4}, 4},
       {ElementType::Float32, {config.seq_len, 4}, 4}},
      {{ElementType::Float32, {1, 1, 128}, 4}});
  int dit_calls = 0;
  EXPECT_CALL(*dit_runner, Run(absl::string_view(""), _, _))
      .WillRepeatedly([&dit_calls](absl::string_view,
                                   absl::Span<const TensorBuffer> inputs,
                                   absl::Span<const TensorBuffer> outputs) {
        ++dit_calls;
        std::vector<float> velocity(128, 0.1f);
        auto& out = const_cast<TensorBuffer&>(outputs[0]);
        auto status = out.Write<float>(velocity);
        EXPECT_TRUE(status.HasValue());
        return absl::OkStatus();
      });

  auto denoiser_stage = Flux2DenoiserStage::Create(textenc_stage->get(), config,
                                                   std::move(dit_runner));
  ASSERT_OK(denoiser_stage);

  // 3. VAE Decoder Stage
  auto vae_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(*vae_runner, {{ElementType::Float32, {1, 32, 2, 2}, 4}},
                {{ElementType::Float32, {1, 3, 16, 16}, 4}});
  EXPECT_CALL(*vae_runner, Run(absl::string_view(""), _, _))
      .WillOnce([](absl::string_view, absl::Span<const TensorBuffer> inputs,
                   absl::Span<const TensorBuffer> outputs) {
        std::vector<float> decoded(3 * 16 * 16, 0.0f);
        auto& out = const_cast<TensorBuffer&>(outputs[0]);
        auto status = out.Write<float>(decoded);
        EXPECT_TRUE(status.HasValue());
        return absl::OkStatus();
      });

  auto vae_stage = Flux2VaeDecoderStage::Create(denoiser_stage->get(), config,
                                                std::move(vae_runner));
  ASSERT_OK(vae_stage);

  // Before any prompt is pushed, downstream stages do not need scheduling and
  // Schedule() is a safe no-op.
  EXPECT_FALSE((*denoiser_stage)->NeedSchedule());
  ASSERT_OK((*denoiser_stage)->Schedule());
  EXPECT_FALSE((*denoiser_stage)->HasOutput());

  EXPECT_FALSE((*vae_stage)->NeedSchedule());
  ASSERT_OK((*vae_stage)->Schedule());
  EXPECT_FALSE((*vae_stage)->HasOutput());

  // Push prompt and drive the 3 stages sequentially.
  ASSERT_OK(prompt_source.PushPrompt("a sunset over mountains"));
  ASSERT_TRUE(prompt_source.HasOutput());

  ASSERT_TRUE((*textenc_stage)->NeedSchedule());
  ASSERT_OK((*textenc_stage)->Schedule());

  ASSERT_TRUE((*denoiser_stage)->NeedSchedule());
  ASSERT_OK((*denoiser_stage)->Schedule());
  EXPECT_EQ(dit_calls, 2);

  ASSERT_TRUE((*vae_stage)->NeedSchedule());
  ASSERT_OK((*vae_stage)->Schedule());

  ASSERT_TRUE((*vae_stage)->HasOutput());
  auto out = (*vae_stage)->GetOutput();
  ASSERT_OK(out);
  ASSERT_TRUE(std::holds_alternative<ImageOutput>(*out));
  const auto& img = std::get<ImageOutput>(*out);
  EXPECT_EQ(img.width, 16);
  EXPECT_EQ(img.height, 16);
  EXPECT_EQ(img.channels, 3);
  EXPECT_EQ(img.rgb_data.size(), 16 * 16 * 3);
  EXPECT_EQ(img.rgb_data[0], 128);
}

TEST_F(Flux2StagesTest, DenoiserVerifiesCustomInputIndicesAndEulerUpdate) {
  Flux2ModelConfig config;
  config.seq_len = 16;
  config.prompt_dim = 8;
  config.img_size = 16;
  config.packed_ch = 128;
  config.steps = 2;
  config.default_seed = 99;

  // Test fallback to config_.steps and config_.default_seed when metadata uses
  // unset/zero values.
  PushPromptSource prompt_source(ImageGenInputMetadata{
      .width = 0, .height = 0, .num_inference_steps = 0, .seed = 0});
  auto textenc_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *textenc_runner,
      {{ElementType::Int32, {1, config.seq_len}, 4},
       {ElementType::Int32, {1, config.seq_len}, 4}},
      {{ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4}});
  EXPECT_CALL(*textenc_runner, Run(absl::string_view(""), _, _))
      .WillOnce([&config](absl::string_view, absl::Span<const TensorBuffer>,
                          absl::Span<const TensorBuffer> outputs) {
        std::vector<float> embeds(config.seq_len * config.prompt_dim, 0.5f);
        auto& out = const_cast<TensorBuffer&>(outputs[0]);
        EXPECT_TRUE(out.Write<float>(embeds).HasValue());
        return absl::OkStatus();
      });

  TextEncoderStage::Config textenc_config;
  textenc_config.seq_len = config.seq_len;
  auto textenc_stage = TextEncoderStage::Create(
      &prompt_source, std::make_unique<FakeTokenizer>(support::TokenIds{1}),
      std::move(textenc_runner), textenc_config);
  ASSERT_OK(textenc_stage);

  // Permuted buffer order: [txt_ids, img_ids, t, enc, hidden]
  Flux2DenoiserStage::InputIndices custom_indices{
      .hidden = 4, .enc = 3, .t = 2, .img_ids = 1, .txt_ids = 0};
  auto dit_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *dit_runner,
      {{ElementType::Float32, {config.seq_len, 4}, 4},
       {ElementType::Float32, {1, 4}, 4},
       {ElementType::Float32, {1}, 4},
       {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
       {ElementType::Float32, {1, 1, 128}, 4}},
      {{ElementType::Float32, {1, 1, 128}, 4}});

  std::vector<float> observed_sigmas;
  constexpr float kConstantVelocity = 2.0f;
  EXPECT_CALL(*dit_runner, Run(absl::string_view(""), _, _))
      .WillRepeatedly([&](absl::string_view,
                          absl::Span<const TensorBuffer> inputs,
                          absl::Span<const TensorBuffer> outputs) {
        float sigma = -1.0f;
        auto& t_buf = const_cast<TensorBuffer&>(inputs[custom_indices.t]);
        EXPECT_TRUE(t_buf.Read<float>(absl::MakeSpan(&sigma, 1)).HasValue());
        observed_sigmas.push_back(sigma);

        std::vector<float> enc_read(config.seq_len * config.prompt_dim, 0.0f);
        auto& enc_buf = const_cast<TensorBuffer&>(inputs[custom_indices.enc]);
        EXPECT_TRUE(enc_buf.Read<float>(absl::MakeSpan(enc_read)).HasValue());
        EXPECT_FLOAT_EQ(enc_read[0], 0.5f);

        std::vector<float> velocity(128, kConstantVelocity);
        auto& out = const_cast<TensorBuffer&>(outputs[0]);
        EXPECT_TRUE(out.Write<float>(velocity).HasValue());
        return absl::OkStatus();
      });

  auto denoiser_stage = Flux2DenoiserStage::Create(
      textenc_stage->get(), config, std::move(dit_runner), custom_indices);
  ASSERT_OK(denoiser_stage);

  ASSERT_OK(prompt_source.PushPrompt("euler check"));
  ASSERT_OK((*textenc_stage)->Schedule());
  ASSERT_OK((*denoiser_stage)->Schedule());

  auto expected_sigmas =
      ComputeFlowMatchSigmas(/*steps=*/2, /*image_tokens=*/1);
  ASSERT_OK(expected_sigmas);
  ASSERT_EQ(observed_sigmas.size(), 2);
  EXPECT_FLOAT_EQ(observed_sigmas[0], (*expected_sigmas)[0]);
  EXPECT_FLOAT_EQ(observed_sigmas[1], (*expected_sigmas)[1]);

  // With constant velocity v across steps from sigma_0=1.0 to sigma_N=0.0,
  // sum(dt * v) = (0.0 - 1.0) * v = -v.
  std::vector<float> init_lat =
      SampleGaussianLatents(/*count=*/128, config.default_seed);
  ASSERT_TRUE((*denoiser_stage)->HasOutput());
  auto out = (*denoiser_stage)->GetOutput();
  ASSERT_OK(out);
  EXPECT_EQ(out->metadata.width, 16);
  EXPECT_EQ(out->metadata.height, 16);
  EXPECT_EQ(out->metadata.num_inference_steps, 2);
  EXPECT_EQ(out->metadata.seed, 99);
  ASSERT_EQ(out->packed_latents.size(), 128);
  for (size_t i = 0; i < 128; ++i) {
    EXPECT_THAT(out->packed_latents[i],
                FloatNear(init_lat[i] - kConstantVelocity, 1e-5f));
  }
}

TEST_F(Flux2StagesTest, DenoiserRespectsPerRequestMetadataOverrides) {
  Flux2ModelConfig config;
  config.seq_len = 16;
  config.prompt_dim = 8;
  config.img_size = 16;
  config.packed_ch = 128;
  config.steps = 1;
  config.default_seed = 10;

  // Request metadata overrides steps=3 and seed=777 (differing from config
  // defaults steps=1 and default_seed=10).
  PushPromptSource prompt_source(ImageGenInputMetadata{
      .width = 16, .height = 16, .num_inference_steps = 3, .seed = 777});
  auto textenc_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *textenc_runner,
      {{ElementType::Int32, {1, config.seq_len}, 4},
       {ElementType::Int32, {1, config.seq_len}, 4}},
      {{ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4}});
  EXPECT_CALL(*textenc_runner, Run(absl::string_view(""), _, _))
      .WillOnce([&config](absl::string_view, absl::Span<const TensorBuffer>,
                          absl::Span<const TensorBuffer> outputs) {
        std::vector<float> embeds(config.seq_len * config.prompt_dim, 0.25f);
        auto& out = const_cast<TensorBuffer&>(outputs[0]);
        EXPECT_TRUE(out.Write<float>(embeds).HasValue());
        return absl::OkStatus();
      });

  TextEncoderStage::Config textenc_config;
  textenc_config.seq_len = config.seq_len;
  auto textenc_stage = TextEncoderStage::Create(
      &prompt_source, std::make_unique<FakeTokenizer>(support::TokenIds{1}),
      std::move(textenc_runner), textenc_config);
  ASSERT_OK(textenc_stage);

  auto dit_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *dit_runner,
      {{ElementType::Float32, {1, 1, 128}, 4},
       {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
       {ElementType::Float32, {1}, 4},
       {ElementType::Float32, {1, 4}, 4},
       {ElementType::Float32, {config.seq_len, 4}, 4}},
      {{ElementType::Float32, {1, 1, 128}, 4}});
  int dit_calls = 0;
  EXPECT_CALL(*dit_runner, Run(absl::string_view(""), _, _))
      .WillRepeatedly([&](absl::string_view, absl::Span<const TensorBuffer>,
                          absl::Span<const TensorBuffer> outputs) {
        ++dit_calls;
        std::vector<float> velocity(128, 0.0f);
        auto& out = const_cast<TensorBuffer&>(outputs[0]);
        EXPECT_TRUE(out.Write<float>(velocity).HasValue());
        return absl::OkStatus();
      });

  auto denoiser_stage = Flux2DenoiserStage::Create(textenc_stage->get(), config,
                                                   std::move(dit_runner));
  ASSERT_OK(denoiser_stage);

  ASSERT_OK(prompt_source.PushPrompt("override check"));
  ASSERT_OK((*textenc_stage)->Schedule());
  ASSERT_OK((*denoiser_stage)->Schedule());
  EXPECT_EQ(dit_calls, 3);

  auto out = (*denoiser_stage)->GetOutput();
  ASSERT_OK(out);
  EXPECT_EQ(out->metadata.num_inference_steps, 3);
  EXPECT_EQ(out->metadata.seed, 777);
  std::vector<float> expected_lat =
      SampleGaussianLatents(/*count=*/128, /*seed=*/777);
  EXPECT_EQ(out->packed_latents, expected_lat);
}

TEST_F(Flux2StagesTest, PropagatesRunnerFailureAndRecoversOnNextRun) {
  Flux2ModelConfig config;
  config.seq_len = 16;
  config.prompt_dim = 8;
  config.img_size = 16;
  config.packed_ch = 128;
  config.steps = 1;

  PushPromptSource prompt_source(ImageGenInputMetadata{
      .width = 16, .height = 16, .num_inference_steps = 1, .seed = 42});
  auto textenc_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *textenc_runner,
      {{ElementType::Int32, {1, config.seq_len}, 4},
       {ElementType::Int32, {1, config.seq_len}, 4}},
      {{ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4}});
  EXPECT_CALL(*textenc_runner, Run(absl::string_view(""), _, _))
      .WillRepeatedly([&config](absl::string_view,
                                absl::Span<const TensorBuffer>,
                                absl::Span<const TensorBuffer> outputs) {
        std::vector<float> embeds(config.seq_len * config.prompt_dim, 0.25f);
        auto& out = const_cast<TensorBuffer&>(outputs[0]);
        EXPECT_TRUE(out.Write<float>(embeds).HasValue());
        return absl::OkStatus();
      });

  TextEncoderStage::Config textenc_config;
  textenc_config.seq_len = config.seq_len;
  auto textenc_stage = TextEncoderStage::Create(
      &prompt_source, std::make_unique<FakeTokenizer>(support::TokenIds{1}),
      std::move(textenc_runner), textenc_config);
  ASSERT_OK(textenc_stage);

  auto dit_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *dit_runner,
      {{ElementType::Float32, {1, 1, 128}, 4},
       {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
       {ElementType::Float32, {1}, 4},
       {ElementType::Float32, {1, 4}, 4},
       {ElementType::Float32, {config.seq_len, 4}, 4}},
      {{ElementType::Float32, {1, 1, 128}, 4}});
  EXPECT_CALL(*dit_runner, Run(absl::string_view(""), _, _))
      .WillOnce([](absl::string_view, absl::Span<const TensorBuffer>,
                   absl::Span<const TensorBuffer>) {
        return absl::InternalError("simulated DiT failure");
      })
      .WillRepeatedly([](absl::string_view, absl::Span<const TensorBuffer>,
                         absl::Span<const TensorBuffer> outputs) {
        std::vector<float> velocity(128, 0.0f);
        auto& out = const_cast<TensorBuffer&>(outputs[0]);
        EXPECT_TRUE(out.Write<float>(velocity).HasValue());
        return absl::OkStatus();
      });

  auto denoiser_stage = Flux2DenoiserStage::Create(textenc_stage->get(), config,
                                                   std::move(dit_runner));
  ASSERT_OK(denoiser_stage);

  auto vae_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(*vae_runner, {{ElementType::Float32, {1, 32, 2, 2}, 4}},
                {{ElementType::Float32, {1, 3, 16, 16}, 4}});
  EXPECT_CALL(*vae_runner, Run(absl::string_view(""), _, _))
      .WillOnce([](absl::string_view, absl::Span<const TensorBuffer>,
                   absl::Span<const TensorBuffer>) {
        return absl::InternalError("simulated VAE failure");
      })
      .WillOnce([](absl::string_view, absl::Span<const TensorBuffer>,
                   absl::Span<const TensorBuffer> outputs) {
        std::vector<float> decoded(3 * 16 * 16, 0.0f);
        auto& out = const_cast<TensorBuffer&>(outputs[0]);
        EXPECT_TRUE(out.Write<float>(decoded).HasValue());
        return absl::OkStatus();
      });

  auto vae_stage = Flux2VaeDecoderStage::Create(denoiser_stage->get(), config,
                                                std::move(vae_runner));
  ASSERT_OK(vae_stage);

  // 1. First prompt: DiT fails, denoiser resets to idle.
  ASSERT_OK(prompt_source.PushPrompt("first"));
  ASSERT_OK((*textenc_stage)->Schedule());
  EXPECT_THAT((*denoiser_stage)->Schedule(),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_TRUE((*denoiser_stage)->IsIdle());
  EXPECT_FALSE((*denoiser_stage)->HasOutput());

  // 2. Second prompt: DiT succeeds, VAE fails and resets to idle.
  ASSERT_OK(prompt_source.PushPrompt("second"));
  ASSERT_OK((*textenc_stage)->Schedule());
  ASSERT_OK((*denoiser_stage)->Schedule());
  EXPECT_THAT((*vae_stage)->Schedule(), StatusIs(absl::StatusCode::kInternal));
  EXPECT_TRUE((*vae_stage)->IsIdle());
  EXPECT_FALSE((*vae_stage)->HasOutput());

  // 3. Third prompt: both DiT and VAE succeed.
  ASSERT_OK(prompt_source.PushPrompt("third"));
  ASSERT_OK((*textenc_stage)->Schedule());
  ASSERT_OK((*denoiser_stage)->Schedule());
  ASSERT_OK((*vae_stage)->Schedule());
  EXPECT_TRUE((*vae_stage)->HasOutput());
}

TEST_F(Flux2StagesTest, RejectsInvalidDenoiserAndVaeConfigs) {
  Flux2ModelConfig config;
  config.seq_len = 16;
  config.prompt_dim = 8;
  config.img_size = 16;
  config.packed_ch = 128;
  config.steps = 2;

  PushPromptSource prompt_source;
  auto textenc_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *textenc_runner,
      {{ElementType::Int32, {1, config.seq_len}, 4},
       {ElementType::Int32, {1, config.seq_len}, 4}},
      {{ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4}});
  TextEncoderStage::Config textenc_config;
  textenc_config.seq_len = config.seq_len;
  auto textenc_stage = TextEncoderStage::Create(
      &prompt_source, std::make_unique<FakeTokenizer>(support::TokenIds{1}),
      std::move(textenc_runner), textenc_config);
  ASSERT_OK(textenc_stage);

  // Valid denoiser stage for VAE decoder tests below.
  auto valid_dit_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *valid_dit_runner,
      {{ElementType::Float32, {1, 1, 128}, 4},
       {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
       {ElementType::Float32, {1}, 4},
       {ElementType::Float32, {1, 4}, 4},
       {ElementType::Float32, {config.seq_len, 4}, 4}},
      {{ElementType::Float32, {1, 1, 128}, 4}});
  auto denoiser_stage = Flux2DenoiserStage::Create(textenc_stage->get(), config,
                                                   std::move(valid_dit_runner));
  ASSERT_OK(denoiser_stage);

  // Null runner on Denoiser and VAE Decoder.
  {
    std::unique_ptr<LiteRtRunner> null_runner;
    EXPECT_THAT(Flux2DenoiserStage::Create(textenc_stage->get(), config,
                                           std::move(null_runner)),
                StatusIs(absl::StatusCode::kInvalidArgument));
    std::unique_ptr<LiteRtRunner> null_vae_runner;
    EXPECT_THAT(Flux2VaeDecoderStage::Create(denoiser_stage->get(), config,
                                             std::move(null_vae_runner)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Invalid img_size (not multiple of 16 or above max) on Denoiser and VAE
  // Decoder.
  {
    Flux2ModelConfig bad_config = config;
    bad_config.img_size = 15;
    EXPECT_THAT(
        Flux2DenoiserStage::Create(textenc_stage->get(), bad_config,
                                   std::make_unique<MockLiteRtRunner>()),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(
        Flux2VaeDecoderStage::Create(denoiser_stage->get(), bad_config,
                                     std::make_unique<MockLiteRtRunner>()),
        StatusIs(absl::StatusCode::kInvalidArgument));

    bad_config.img_size = 8192;
    EXPECT_THAT(
        Flux2DenoiserStage::Create(textenc_stage->get(), bad_config,
                                   std::make_unique<MockLiteRtRunner>()),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(
        Flux2VaeDecoderStage::Create(denoiser_stage->get(), bad_config,
                                     std::make_unique<MockLiteRtRunner>()),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Non-positive or out-of-bounds steps on Denoiser.
  {
    Flux2ModelConfig bad_config = config;
    bad_config.steps = 0;
    EXPECT_THAT(
        Flux2DenoiserStage::Create(textenc_stage->get(), bad_config,
                                   std::make_unique<MockLiteRtRunner>()),
        StatusIs(absl::StatusCode::kInvalidArgument));
    bad_config.steps = 2000;
    EXPECT_THAT(
        Flux2DenoiserStage::Create(textenc_stage->get(), bad_config,
                                   std::make_unique<MockLiteRtRunner>()),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Fewer than 5 input buffers on DiT runner.
  {
    auto dit_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(*dit_runner, {{ElementType::Float32, {1, 1, 128}, 4}},
                  {{ElementType::Float32, {1, 1, 128}, 4}});
    EXPECT_THAT(Flux2DenoiserStage::Create(textenc_stage->get(), config,
                                           std::move(dit_runner)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Out-of-bounds input index on DiT runner.
  {
    auto dit_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *dit_runner,
        {{ElementType::Float32, {1, 1, 128}, 4},
         {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
         {ElementType::Float32, {1}, 4},
         {ElementType::Float32, {1, 4}, 4},
         {ElementType::Float32, {config.seq_len, 4}, 4}},
        {{ElementType::Float32, {1, 1, 128}, 4}});
    Flux2DenoiserStage::InputIndices oob_indices;
    oob_indices.txt_ids = 5;
    EXPECT_THAT(Flux2DenoiserStage::Create(textenc_stage->get(), config,
                                           std::move(dit_runner), oob_indices),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Duplicate input indices on DiT runner.
  {
    auto dit_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *dit_runner,
        {{ElementType::Float32, {1, 1, 128}, 4},
         {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
         {ElementType::Float32, {1}, 4},
         {ElementType::Float32, {1, 4}, 4},
         {ElementType::Float32, {config.seq_len, 4}, 4}},
        {{ElementType::Float32, {1, 1, 128}, 4}});
    Flux2DenoiserStage::InputIndices bad_indices;
    bad_indices.hidden = 0;
    bad_indices.enc = 0;
    EXPECT_THAT(Flux2DenoiserStage::Create(textenc_stage->get(), config,
                                           std::move(dit_runner), bad_indices),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Wrong output buffer count on DiT runner.
  {
    auto dit_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *dit_runner,
        {{ElementType::Float32, {1, 1, 128}, 4},
         {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
         {ElementType::Float32, {1}, 4},
         {ElementType::Float32, {1, 4}, 4},
         {ElementType::Float32, {config.seq_len, 4}, 4}},
        {});
    EXPECT_THAT(Flux2DenoiserStage::Create(textenc_stage->get(), config,
                                           std::move(dit_runner)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Mismatched buffer capacity or element type on DiT runner.
  {
    auto dit_runner_bad_size = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *dit_runner_bad_size,
        {{ElementType::Float32,
          {1, 1, 64},
          4},  // wrong hidden size (64 != 128)
         {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
         {ElementType::Float32, {1}, 4},
         {ElementType::Float32, {1, 4}, 4},
         {ElementType::Float32, {config.seq_len, 4}, 4}},
        {{ElementType::Float32, {1, 1, 128}, 4}});
    EXPECT_THAT(Flux2DenoiserStage::Create(textenc_stage->get(), config,
                                           std::move(dit_runner_bad_size)),
                StatusIs(absl::StatusCode::kInvalidArgument));

    auto dit_runner_bad_type = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *dit_runner_bad_type,
        {{ElementType::Int32, {1, 1, 128}, 4},  // wrong element type
         {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
         {ElementType::Float32, {1}, 4},
         {ElementType::Float32, {1, 4}, 4},
         {ElementType::Float32, {config.seq_len, 4}, 4}},
        {{ElementType::Float32, {1, 1, 128}, 4}});
    EXPECT_THAT(Flux2DenoiserStage::Create(textenc_stage->get(), config,
                                           std::move(dit_runner_bad_type)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Wrong input/output buffer counts and capacities on VAE Decoder runner.
  {
    auto vae_runner_bad_in = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(*vae_runner_bad_in, {},
                  {{ElementType::Float32, {1, 3, 16, 16}, 4}});
    EXPECT_THAT(Flux2VaeDecoderStage::Create(denoiser_stage->get(), config,
                                             std::move(vae_runner_bad_in)),
                StatusIs(absl::StatusCode::kInvalidArgument));

    auto vae_runner_bad_out = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(*vae_runner_bad_out,
                  {{ElementType::Float32, {1, 32, 2, 2}, 4}}, {});
    EXPECT_THAT(Flux2VaeDecoderStage::Create(denoiser_stage->get(), config,
                                             std::move(vae_runner_bad_out)),
                StatusIs(absl::StatusCode::kInvalidArgument));

    auto vae_runner_bad_cap = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(*vae_runner_bad_cap,
                  {{ElementType::Float32, {1, 32, 2, 2}, 4}},
                  {{ElementType::Float32, {1, 3, 8, 8}, 4}});  // 8x8 != 16x16
    EXPECT_THAT(Flux2VaeDecoderStage::Create(denoiser_stage->get(), config,
                                             std::move(vae_runner_bad_cap)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST_F(Flux2StagesTest, FactoryRejectsMissingLmModelResources) {
  auto shared_env = std::make_shared<Environment>(std::move(*env_));
  auto resources = std::make_shared<ModelResources>(shared_env);
  Flux2ModelConfig config;

  EXPECT_THAT(
      InitFlux2Resources(config, "/nonexistent/folder", "", lm::Backend::CPU,
                         /*num_threads=*/2, *shared_env, *resources),
      StatusIs(absl::StatusCode::kNotFound));

  std::vector<std::unique_ptr<internal::StageBase>> stages;
  Stage<Output>* output_stage = nullptr;
  EXPECT_THAT(CreateFlux2Components(config, "/nonexistent/folder",
                                    std::make_unique<PushPromptSource>(),
                                    resources, stages, &output_stage),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(Flux2StagesTest,
       MakeFlux2ComponentBuilderValidatesSquareDimensionsAndForwards) {
  auto shared_env = std::make_shared<Environment>(std::move(*env_));
  auto resources = std::make_shared<ModelResources>(shared_env);
  Flux2ModelConfig base_config;
  LeasedText2ImageSessionFactory::ComponentBuilder builder =
      MakeFlux2ComponentBuilder(base_config, "/nonexistent/folder");

  // Non-square explicit dimensions are rejected before creating components.
  std::vector<std::unique_ptr<internal::StageBase>> stages;
  lm::proto::Text2ImageSessionConfig rect_cfg;
  rect_cfg.set_width(512);
  rect_cfg.set_height(256);
  EXPECT_THAT(builder(rect_cfg, std::make_unique<PushPromptSource>(), resources,
                      stages),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("square image dimensions")));
  EXPECT_TRUE(stages.empty());

  lm::proto::Text2ImageSessionConfig width_only_cfg;
  width_only_cfg.set_width(512);
  EXPECT_THAT(builder(width_only_cfg, std::make_unique<PushPromptSource>(),
                      resources, stages),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("square image dimensions")));

  lm::proto::Text2ImageSessionConfig height_only_cfg;
  height_only_cfg.set_height(256);
  EXPECT_THAT(builder(height_only_cfg, std::make_unique<PushPromptSource>(),
                      resources, stages),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("square image dimensions")));

  // Default (empty) config passes validation and delegates to
  // `CreateFlux2Components`.
  EXPECT_THAT(
      builder(lm::proto::Text2ImageSessionConfig{},
              std::make_unique<PushPromptSource>(), resources, stages),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr(".litertlm")));

  // Valid square override with `num_inference_steps` and explicit `seed`
  // delegates to `CreateFlux2Components`.
  lm::proto::Text2ImageSessionConfig override_cfg;
  override_cfg.set_width(256);
  override_cfg.set_height(256);
  override_cfg.set_num_inference_steps(8);
  override_cfg.set_seed(0);
  EXPECT_THAT(
      builder(override_cfg, std::make_unique<PushPromptSource>(), resources,
              stages),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr(".litertlm")));
}

TEST(Flux2MathTest, Fp16ToFp32AndLookupFp16TokenEmbeddings) {
  EXPECT_FLOAT_EQ(Fp16ToFp32(0x0000), 0.0f);
  EXPECT_FLOAT_EQ(Fp16ToFp32(0x8000), -0.0f);
  EXPECT_TRUE(std::signbit(Fp16ToFp32(0x8000)));
  EXPECT_FLOAT_EQ(Fp16ToFp32(0x3c00), 1.0f);
  EXPECT_FLOAT_EQ(Fp16ToFp32(0xc100), -2.5f);
  // Subnormal: 2^-24 = 0x0001
  EXPECT_FLOAT_EQ(Fp16ToFp32(0x0001), std::ldexp(1.0f, -24));
  // Infinity and NaN
  EXPECT_TRUE(std::isinf(Fp16ToFp32(0x7c00)));
  EXPECT_GT(Fp16ToFp32(0x7c00), 0.0f);
  EXPECT_TRUE(std::isinf(Fp16ToFp32(0xfc00)));
  EXPECT_LT(Fp16ToFp32(0xfc00), 0.0f);
  EXPECT_TRUE(std::isnan(Fp16ToFp32(0x7e00)));

  // Build a 3-row x 2-col FP16 embedding table:
  // row 0: [1.0, -2.5], row 1: [0.5, 2.0], row 2: [-1.0, 0.0]
  const std::vector<uint16_t> table_u16 = {
      0x3c00, 0xc100,  // token 0
      0x3800, 0x4000,  // token 1
      0xbc00, 0x0000,  // token 2
  };
  absl::string_view table_bytes(reinterpret_cast<const char*>(table_u16.data()),
                                table_u16.size() * sizeof(uint16_t));
  const std::vector<int32_t> token_ids = {2, 0, 1};
  auto looked_up =
      LookupFp16TokenEmbeddings(token_ids, table_bytes, /*hidden_dim=*/2);
  ASSERT_OK(looked_up);
  EXPECT_THAT(*looked_up, ElementsAre(-1.0f, 0.0f, 1.0f, -2.5f, 0.5f, 2.0f));

  // Invalid arguments / out of bounds
  EXPECT_THAT(LookupFp16TokenEmbeddings(token_ids, table_bytes,
                                        /*hidden_dim=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(LookupFp16TokenEmbeddings(token_ids, table_bytes.substr(0, 3),
                                        /*hidden_dim=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(LookupFp16TokenEmbeddings({-1}, table_bytes, /*hidden_dim=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(LookupFp16TokenEmbeddings({3}, table_bytes, /*hidden_dim=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Flux2MathTest, BuildCausalPaddingAttentionMaskAndRotaryEmbeds) {
  // 2 heads, seq_len=3, active_len=2 (token 2 is padding).
  constexpr float kNegInf = -1e9f;
  auto mask_4d = BuildCausalPaddingAttentionMask(
      /*seq_len=*/3, /*active_len=*/2, /*num_heads=*/2, kNegInf);
  ASSERT_OK(mask_4d);
  ASSERT_EQ(mask_4d->size(), 2 * 3 * 3);
  for (int h = 0; h < 2; ++h) {
    const size_t base = static_cast<size_t>(h) * 9;
    // Query 0 can attend only to Key 0: [0, -inf, -2*inf]
    EXPECT_FLOAT_EQ((*mask_4d)[base + 0], 0.0f);
    EXPECT_FLOAT_EQ((*mask_4d)[base + 1], kNegInf);
    EXPECT_FLOAT_EQ((*mask_4d)[base + 2], 2.0f * kNegInf);
    // Query 1 can attend to Keys 0 and 1, Key 2 is future/pad: [0, 0, -2*inf]
    EXPECT_FLOAT_EQ((*mask_4d)[base + 3], 0.0f);
    EXPECT_FLOAT_EQ((*mask_4d)[base + 4], 0.0f);
    EXPECT_FLOAT_EQ((*mask_4d)[base + 5], 2.0f * kNegInf);
    // Query 2 can attend to Keys 0 and 1, Key 2 is pad: [0, 0, -inf]
    EXPECT_FLOAT_EQ((*mask_4d)[base + 6], 0.0f);
    EXPECT_FLOAT_EQ((*mask_4d)[base + 7], 0.0f);
    EXPECT_FLOAT_EQ((*mask_4d)[base + 8], kNegInf);
  }
  // Default `neg_inf` uses FP16-safe -1e4f.
  ASSERT_OK_AND_ASSIGN(
      auto default_mask,
      BuildCausalPaddingAttentionMask(/*seq_len=*/3, /*active_len=*/2,
                                      /*num_heads=*/1));
  ASSERT_EQ(default_mask.size(), 9);
  EXPECT_FLOAT_EQ(default_mask[0], 0.0f);
  EXPECT_FLOAT_EQ(default_mask[1], -1e4f);
  EXPECT_FLOAT_EQ(default_mask[2], -2e4f);
  EXPECT_FLOAT_EQ(default_mask[8], -1e4f);
  EXPECT_THAT(BuildCausalPaddingAttentionMask(/*seq_len=*/0, /*active_len=*/1,
                                              /*num_heads=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildCausalPaddingAttentionMask(/*seq_len=*/3, /*active_len=*/2,
                                              /*num_heads=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Qwen3 RoPE
  auto qwen_rope = BuildQwen3RotaryPosEmbed(/*seq_len=*/2, /*head_dim=*/4,
                                            /*theta=*/10000.0f);
  ASSERT_OK(qwen_rope);
  ASSERT_EQ(qwen_rope->first.size(), 8);
  ASSERT_EQ(qwen_rope->second.size(), 8);
  // Position 0: cos=1, sin=0
  for (int i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(qwen_rope->first[i], 1.0f);
    EXPECT_FLOAT_EQ(qwen_rope->second[i], 0.0f);
  }
  // Position 1: freq_0 = 1.0, freq_1 = 10000^(-2/4) = 0.01, duplicated across
  // half_dim=2
  EXPECT_THAT(qwen_rope->first[4], FloatNear(std::cos(1.0f), 1e-6f));
  EXPECT_THAT(qwen_rope->first[5], FloatNear(std::cos(0.01f), 1e-6f));
  EXPECT_THAT(qwen_rope->first[6], FloatNear(std::cos(1.0f), 1e-6f));
  EXPECT_THAT(qwen_rope->first[7], FloatNear(std::cos(0.01f), 1e-6f));
  EXPECT_THAT(BuildQwen3RotaryPosEmbed(/*seq_len=*/0, /*head_dim=*/4),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildQwen3RotaryPosEmbed(/*seq_len=*/2, /*head_dim=*/3),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // InterleaveThreeEncoderTaps: seq_len=2, hidden_dim=2
  const std::vector<float> tap0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> tap1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<float> tap2 = {100.0f, 200.0f, 300.0f, 400.0f};
  auto interleaved = InterleaveThreeEncoderTaps(tap0, tap1, tap2, /*seq_len=*/2,
                                                /*hidden_dim=*/2);
  ASSERT_OK(interleaved);
  EXPECT_THAT(*interleaved,
              ElementsAre(1.0f, 2.0f, 10.0f, 20.0f, 100.0f, 200.0f, 3.0f, 4.0f,
                          30.0f, 40.0f, 300.0f, 400.0f));
  EXPECT_THAT(InterleaveThreeEncoderTaps(tap0, tap1, {1.0f}, /*seq_len=*/2,
                                         /*hidden_dim=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // BuildFlux2RotaryPosEmbed: seq_len=2, grid_h=1, grid_w=2 -> total_tokens=4
  std::vector<float> joint_ids = BuildTextPositionIds(/*seq_len=*/2);
  const std::vector<float> img_ids =
      BuildImagePositionIds(/*grid_h=*/1, /*grid_w=*/2);
  joint_ids.insert(joint_ids.end(), img_ids.begin(), img_ids.end());
  const std::vector<int> axes_dim = {4, 4, 4, 4};
  auto flux_rope = BuildFlux2RotaryPosEmbed(joint_ids, /*num_tokens=*/4,
                                            axes_dim, /*theta=*/2000.0f);
  ASSERT_OK(flux_rope);
  ASSERT_EQ(flux_rope->first.size(), 4 * 16);
  ASSERT_EQ(flux_rope->second.size(), 4 * 16);
  // Token 0 is text token at pos (0, 0, 0, 0) -> all cos=1, sin=0
  for (int d = 0; d < 16; ++d) {
    EXPECT_FLOAT_EQ(flux_rope->first[d], 1.0f);
    EXPECT_FLOAT_EQ(flux_rope->second[d], 0.0f);
  }
  EXPECT_THAT(BuildFlux2RotaryPosEmbed(joint_ids, /*num_tokens=*/0, axes_dim),
              StatusIs(absl::StatusCode::kInvalidArgument));
  const std::vector<int> bad_axes = {4, 4, 4};
  EXPECT_THAT(BuildFlux2RotaryPosEmbed(joint_ids, /*num_tokens=*/4, bad_axes),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(Flux2StagesTest, EndToEndKleinStagesWithMockRunners) {
  // Scaled-down dimensions for fast unit testing:
  // seq_len = 8, hidden_dim = 4 -> prompt_dim = 12, num_heads = 2, head_dim = 4
  // img_size = 16 -> tokens = 1, packed_ch = 128, dit_hidden_dim = 8, steps = 2
  Flux2ModelConfig config;
  config.is_klein = true;
  config.seq_len = 8;
  config.prompt_dim = 12;
  config.img_size = 16;
  config.packed_ch = 128;
  config.steps = 2;

  const int kHiddenDim = 4;
  const int kNumHeads = 2;
  const int kQwenHeadDim = 4;
  const int kDitHiddenDim = 8;
  const int kDitHeadDim = 128;
  const int kJointTokens = config.seq_len + 1;

  // Build a dummy FP16 embedding table with 1024 vocab entries x 4 hidden_dim
  // filled with FP16 0.5 (0x3800).
  std::vector<uint16_t> embed_u16(1024 * kHiddenDim, 0x3800);
  absl::string_view embed_table_bytes(
      reinterpret_cast<const char*>(embed_u16.data()),
      embed_u16.size() * sizeof(uint16_t));

  PushPromptSource prompt_source(ImageGenInputMetadata{
      .width = 16, .height = 16, .num_inference_steps = 2, .seed = 11});

  // 1. KleinTextEncoderStage (3 shards)
  std::array<std::unique_ptr<LiteRtRunner>, 3> textenc_runners;
  for (int i = 0; i < 3; ++i) {
    auto runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *runner,
        {{ElementType::Float32, {1, config.seq_len, kHiddenDim}, 4},
         {ElementType::Float32,
          {1, kNumHeads, config.seq_len, config.seq_len},
          4},
         {ElementType::Float32, {1, config.seq_len, kQwenHeadDim}, 4},
         {ElementType::Float32, {1, config.seq_len, kQwenHeadDim}, 4}},
        {{ElementType::Float32, {1, config.seq_len, kHiddenDim}, 4}});
    EXPECT_CALL(*runner, Run(absl::string_view(""), _, _))
        .WillOnce([i, &config](absl::string_view,
                               absl::Span<const TensorBuffer> inputs,
                               absl::Span<const TensorBuffer> outputs) {
          EXPECT_EQ(inputs.size(), 4);
          EXPECT_EQ(outputs.size(), 1);
          std::vector<float> tap_vals(config.seq_len * kHiddenDim,
                                      static_cast<float>(i + 1));
          auto& tap_out = const_cast<TensorBuffer&>(outputs[0]);
          EXPECT_TRUE(tap_out.Write<float>(tap_vals).HasValue());
          return absl::OkStatus();
        });
    textenc_runners[i] = std::move(runner);
  }

  KleinTextEncoderStage::Config textenc_config;
  textenc_config.framing.seq_len = config.seq_len;
  textenc_config.framing.prefix_token_ids = {1, 2};
  textenc_config.framing.suffix_token_ids = {3};
  textenc_config.framing.pad_token_id = 0;
  textenc_config.prompt_dim = config.prompt_dim;

  auto textenc_stage = KleinTextEncoderStage::Create(
      &prompt_source,
      std::make_unique<FakeTokenizer>(support::TokenIds{10, 20}),
      std::move(textenc_runners), embed_table_bytes, textenc_config);
  ASSERT_OK(textenc_stage);

  // 2. KleinDenoiserStage (8 shards: initial, 2 double, 4 single, final)
  KleinDenoiserStage::Runners dit_runners;

  auto init_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *init_runner,
      {{ElementType::Float32, {1, 1, config.packed_ch}, 4},
       {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
       {ElementType::Float32, {1}, 4}},
      {{ElementType::Float32, {1, 1, kDitHiddenDim}, 4},
       {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4},
       {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
       {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
       {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4},
       {ElementType::Float32, {1, kDitHiddenDim}, 4}});
  EXPECT_CALL(*init_runner, Run(absl::string_view(""), _, _))
      .WillRepeatedly([&](absl::string_view, absl::Span<const TensorBuffer>,
                          absl::Span<const TensorBuffer> outputs) {
        for (size_t idx = 0; idx < outputs.size(); ++idx) {
          auto& out = const_cast<TensorBuffer&>(outputs[idx]);
          auto sz = out.PackedSize();
          EXPECT_TRUE(sz.HasValue());
          std::vector<float> zeros(*sz / sizeof(float), 0.1f);
          EXPECT_TRUE(out.Write<float>(zeros).HasValue());
        }
        return absl::OkStatus();
      });
  dit_runners.initial = std::move(init_runner);

  for (int i = 0; i < 2; ++i) {
    auto dbl_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *dbl_runner,
        {{ElementType::Float32, {1, 1, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
         {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
         {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
         {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4}},
        {{ElementType::Float32, {1, 1, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4}});
    EXPECT_CALL(*dbl_runner, Run(absl::string_view(""), _, _))
        .WillRepeatedly([&](absl::string_view, absl::Span<const TensorBuffer>,
                            absl::Span<const TensorBuffer> outputs) {
          std::vector<float> img_out(1 * kDitHiddenDim, 0.2f);
          std::vector<float> txt_out(config.seq_len * kDitHiddenDim, 0.3f);
          EXPECT_TRUE(const_cast<TensorBuffer&>(outputs[0])
                          .Write<float>(img_out)
                          .HasValue());
          EXPECT_TRUE(const_cast<TensorBuffer&>(outputs[1])
                          .Write<float>(txt_out)
                          .HasValue());
          return absl::OkStatus();
        });
    dit_runners.double_blocks[i] = std::move(dbl_runner);
  }

  for (int i = 0; i < 4; ++i) {
    auto sgl_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *sgl_runner,
        {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
         {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
         {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4}},
        {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4}});
    EXPECT_CALL(*sgl_runner, Run(absl::string_view(""), _, _))
        .WillRepeatedly([&](absl::string_view, absl::Span<const TensorBuffer>,
                            absl::Span<const TensorBuffer> outputs) {
          std::vector<float> joint_out(kJointTokens * kDitHiddenDim, 0.4f);
          EXPECT_TRUE(const_cast<TensorBuffer&>(outputs[0])
                          .Write<float>(joint_out)
                          .HasValue());
          return absl::OkStatus();
        });
    dit_runners.single_blocks[i] = std::move(sgl_runner);
  }

  int final_calls = 0;
  auto final_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(*final_runner,
                {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
                 {ElementType::Float32, {1, kDitHiddenDim}, 4}},
                {{ElementType::Float32, {1, 1, config.packed_ch}, 4}});
  EXPECT_CALL(*final_runner, Run(absl::string_view(""), _, _))
      .WillRepeatedly([&](absl::string_view, absl::Span<const TensorBuffer>,
                          absl::Span<const TensorBuffer> outputs) {
        ++final_calls;
        std::vector<float> vel(config.packed_ch, 0.5f);
        EXPECT_TRUE(
            const_cast<TensorBuffer&>(outputs[0]).Write<float>(vel).HasValue());
        return absl::OkStatus();
      });
  dit_runners.final_stage = std::move(final_runner);

  auto denoiser_stage = KleinDenoiserStage::Create(textenc_stage->get(), config,
                                                   std::move(dit_runners));
  ASSERT_OK(denoiser_stage);

  // 3. Flux2VaeDecoderStage
  auto vae_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(*vae_runner, {{ElementType::Float32, {1, 32, 2, 2}, 4}},
                {{ElementType::Float32, {1, 3, 16, 16}, 4}});
  EXPECT_CALL(*vae_runner, Run(absl::string_view(""), _, _))
      .WillOnce([](absl::string_view, absl::Span<const TensorBuffer>,
                   absl::Span<const TensorBuffer> outputs) {
        std::vector<float> decoded(3 * 16 * 16, 0.0f);
        EXPECT_TRUE(const_cast<TensorBuffer&>(outputs[0])
                        .Write<float>(decoded)
                        .HasValue());
        return absl::OkStatus();
      });
  auto vae_stage = Flux2VaeDecoderStage::Create(denoiser_stage->get(), config,
                                                std::move(vae_runner));
  ASSERT_OK(vae_stage);

  ASSERT_OK(prompt_source.PushPrompt("sharded klein test"));
  ASSERT_OK((*textenc_stage)->Schedule());
  ASSERT_OK((*denoiser_stage)->Schedule());
  EXPECT_EQ(final_calls, 2);
  ASSERT_OK((*vae_stage)->Schedule());

  ASSERT_TRUE((*vae_stage)->HasOutput());
  auto out = (*vae_stage)->GetOutput();
  ASSERT_OK(out);
  const auto& img = std::get<ImageOutput>(*out);
  EXPECT_EQ(img.width, 16);
  EXPECT_EQ(img.height, 16);
  EXPECT_EQ(img.channels, 3);
  EXPECT_EQ(img.rgb_data[0], 128);
}

TEST(Flux2FactoryTest, DefaultsTextEncAndVaeToFp16AndDitToFp32) {
  Flux2ModelConfig config;
  ASSERT_OK_AND_ASSIGN(const Flux2ResolvedGpuPrecisions defaults,
                       ResolveFlux2GpuPrecisionsForTesting(config));
  EXPECT_EQ(defaults.textenc, GpuOptions::Precision::kFp16);
  EXPECT_EQ(defaults.dit, GpuOptions::Precision::kFp32);
  EXPECT_EQ(defaults.vae, GpuOptions::Precision::kFp16);

  // Embedded `.litertlm` metadata supplies stage defaults when unset.
  lm::proto::Text2ImageMetadata bonsai_meta;
  auto* bonsai_params = bonsai_meta.mutable_image_gen_model_type()
                            ->mutable_bonsai_flux2()
                            ->mutable_flux2_params();
  bonsai_params->set_textenc_gpu_precision("fp32");
  bonsai_params->set_dit_gpu_precision("fp16_32");
  bonsai_params->set_vae_gpu_precision("fp32");
  ASSERT_OK_AND_ASSIGN(
      const Flux2ResolvedGpuPrecisions embedded_bonsai,
      ResolveFlux2GpuPrecisionsForTesting(config, &bonsai_meta));
  EXPECT_EQ(embedded_bonsai.textenc, GpuOptions::Precision::kFp32);
  EXPECT_EQ(embedded_bonsai.dit, GpuOptions::Precision::kFp16WithFp32Accum);
  EXPECT_EQ(embedded_bonsai.vae, GpuOptions::Precision::kFp32);

  // `Flux2Klein` embedded metadata is also supported.
  lm::proto::Text2ImageMetadata klein_meta;
  klein_meta.mutable_image_gen_model_type()
      ->mutable_flux2_klein()
      ->mutable_flux2_params()
      ->set_vae_gpu_precision("fp32");
  ASSERT_OK_AND_ASSIGN(
      const Flux2ResolvedGpuPrecisions embedded_klein,
      ResolveFlux2GpuPrecisionsForTesting(config, &klein_meta));
  EXPECT_EQ(embedded_klein.textenc, GpuOptions::Precision::kFp16);
  EXPECT_EQ(embedded_klein.dit, GpuOptions::Precision::kFp32);
  EXPECT_EQ(embedded_klein.vae, GpuOptions::Precision::kFp32);

  // Generic `gpu_precision` beats embedded metadata and hardcoded defaults.
  config.gpu_precision = GpuOptions::Precision::kFp16WithFp32Accum;
  ASSERT_OK_AND_ASSIGN(
      const Flux2ResolvedGpuPrecisions generic_overridden,
      ResolveFlux2GpuPrecisionsForTesting(config, &bonsai_meta));
  EXPECT_EQ(generic_overridden.textenc,
            GpuOptions::Precision::kFp16WithFp32Accum);
  EXPECT_EQ(generic_overridden.dit, GpuOptions::Precision::kFp16WithFp32Accum);
  EXPECT_EQ(generic_overridden.vae, GpuOptions::Precision::kFp16WithFp32Accum);

  // Per-stage overrides take highest precedence.
  config.textenc_gpu_precision = GpuOptions::Precision::kFp32;
  config.dit_gpu_precision = GpuOptions::Precision::kFp16;
  config.vae_gpu_precision = GpuOptions::Precision::kFp32;
  ASSERT_OK_AND_ASSIGN(
      const Flux2ResolvedGpuPrecisions stage_overridden,
      ResolveFlux2GpuPrecisionsForTesting(config, &bonsai_meta));
  EXPECT_EQ(stage_overridden.textenc, GpuOptions::Precision::kFp32);
  EXPECT_EQ(stage_overridden.dit, GpuOptions::Precision::kFp16);
  EXPECT_EQ(stage_overridden.vae, GpuOptions::Precision::kFp32);

  // When `embedded_metadata` is omitted (e.g., session factories using
  // OmniRegistry's merged metadata), cleared fields fall back to hardcoded
  // defaults rather than re-reading raw embedded metadata.
  ASSERT_OK_AND_ASSIGN(
      const Flux2ResolvedGpuPrecisions cleared_resolved,
      ResolveFlux2GpuPrecisionsForTesting(Flux2ModelConfig{}));
  EXPECT_EQ(cleared_resolved.textenc, GpuOptions::Precision::kFp16);
  EXPECT_EQ(cleared_resolved.dit, GpuOptions::Precision::kFp32);
  EXPECT_EQ(cleared_resolved.vae, GpuOptions::Precision::kFp16);

  // Invalid precision inside embedded metadata surfaces InvalidArgumentError
  // when embedded precision defaults are consulted.
  bonsai_params->set_dit_gpu_precision("bad_precision");
  EXPECT_THAT(ResolveFlux2GpuPrecisionsForTesting(Flux2ModelConfig{},
                                                  &bonsai_meta),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Flux2ModelConfigTest,
     PopulateFlux2ArchConfigIgnoresUnrecognizedEmbeddedGpuPrecision) {
  lm::proto::BonsaiFlux2 bonsai;
  auto* bonsai_params = bonsai.mutable_flux2_params();
  bonsai_params->set_img_size(256);
  bonsai_params->set_default_steps(6);
  bonsai_params->set_textenc_gpu_precision("unrecognized_precision");
  bonsai_params->set_dit_gpu_precision("unrecognized_precision");
  bonsai_params->set_vae_gpu_precision("unrecognized_precision");

  Flux2ModelConfig bonsai_cfg;
  bonsai_cfg.dit_gpu_precision = GpuOptions::Precision::kFp16;
  PopulateFlux2ArchConfigFromProto(bonsai, bonsai_cfg);
  EXPECT_FALSE(bonsai_cfg.is_klein);
  EXPECT_EQ(bonsai_cfg.img_size, 256);
  EXPECT_EQ(bonsai_cfg.steps, 6);
  EXPECT_EQ(bonsai_cfg.textenc_gpu_precision, std::nullopt);
  EXPECT_EQ(bonsai_cfg.dit_gpu_precision, GpuOptions::Precision::kFp16);
  EXPECT_EQ(bonsai_cfg.vae_gpu_precision, std::nullopt);

  lm::proto::Flux2Klein klein;
  klein.set_text_embed_table_key("klein_embed.bin");
  klein.mutable_flux2_params()->set_img_size(512);
  klein.mutable_flux2_params()->set_vae_gpu_precision("unrecognized_precision");
  Flux2ModelConfig klein_cfg;
  klein_cfg.vae_gpu_precision = GpuOptions::Precision::kFp32;
  PopulateFlux2ArchConfigFromProto(klein, klein_cfg);
  EXPECT_TRUE(klein_cfg.is_klein);
  EXPECT_EQ(klein_cfg.img_size, 512);
  EXPECT_EQ(klein_cfg.text_embed_table_key, "klein_embed.bin");
  EXPECT_EQ(klein_cfg.vae_gpu_precision, GpuOptions::Precision::kFp32);
}

TEST(Flux2ModelConfigTest, PopulateFlux2ConfigFromProtoParsesGpuPrecision) {
  lm::proto::BonsaiFlux2 bonsai;
  auto* params = bonsai.mutable_flux2_params();
  params->set_img_size(256);
  params->set_default_steps(6);
  params->set_textenc_gpu_precision("fp32");
  params->set_dit_gpu_precision("fp16_32");
  params->set_vae_gpu_precision("");

  Flux2ModelConfig config;
  config.vae_gpu_precision = GpuOptions::Precision::kFp32;
  EXPECT_OK(PopulateFlux2ConfigFromProto(bonsai, config));
  EXPECT_FALSE(config.is_klein);
  EXPECT_EQ(config.img_size, 256);
  EXPECT_EQ(config.steps, 6);
  EXPECT_EQ(config.textenc_gpu_precision, GpuOptions::Precision::kFp32);
  EXPECT_EQ(config.dit_gpu_precision,
            GpuOptions::Precision::kFp16WithFp32Accum);
  // Empty proto field preserves existing override.
  EXPECT_EQ(config.vae_gpu_precision, GpuOptions::Precision::kFp32);

  lm::proto::Flux2Klein klein;
  klein.set_text_embed_table_key("custom_embed.bin");
  klein.mutable_flux2_params()->set_vae_gpu_precision("fp16");
  Flux2ModelConfig klein_cfg;
  EXPECT_OK(PopulateFlux2ConfigFromProto(klein, klein_cfg));
  EXPECT_TRUE(klein_cfg.is_klein);
  EXPECT_EQ(klein_cfg.text_embed_table_key, "custom_embed.bin");
  EXPECT_EQ(klein_cfg.vae_gpu_precision, GpuOptions::Precision::kFp16);

  params->set_dit_gpu_precision("invalid_precision");
  EXPECT_THAT(PopulateFlux2ConfigFromProto(bonsai, config),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

class CapturingLogSink : public absl::LogSink {
 public:
  void Send(const absl::LogEntry& entry) override {
    absl::MutexLock lock(mu_);
    messages_.emplace_back(entry.text_message());
  }

  std::vector<std::string> Messages() const {
    absl::MutexLock lock(mu_);
    return messages_;
  }

 private:
  mutable absl::Mutex mu_;
  std::vector<std::string> messages_ ABSL_GUARDED_BY(mu_);
};

void RestoreEnvVar(absl::string_view name,
                   const std::optional<std::string>& value) {
  if (value.has_value()) {
    lm::SetNvidiaEnvValue(name, *value);
  } else {
    lm::UnsetNvidiaEnvValue(name);
  }
}

absl::Status WriteMinimalKleinTestBundle(const std::filesystem::path& path) {
  const std::string tiny_tflite = BuildMinimalTfliteModelBuffer(
      {TestTensorSpec{.name = "x", .dims = {1, 2}}},
      {TestTensorSpec{
          .name = "y", .dims = {1, 2}, .float_values = {0.f, 0.f}}});
  std::vector<TestBundleSection> sections = {
      MakeGenericBinarySection("qwen_embed_fp16.bin", std::string(16, '\0')),
      MakeTfLiteModelSection("tf_lite_text_encoder_0", tiny_tflite),
      MakeTfLiteModelSection("tf_lite_text_encoder_1", tiny_tflite),
      MakeTfLiteModelSection("tf_lite_text_encoder_2", tiny_tflite),
      MakeTfLiteModelSection("tf_lite_diffusion_transformer_initial",
                             tiny_tflite),
      MakeTfLiteModelSection("tf_lite_diffusion_transformer_double_block_0",
                             tiny_tflite),
      MakeTfLiteModelSection("tf_lite_diffusion_transformer_double_block_1",
                             tiny_tflite),
      MakeTfLiteModelSection("tf_lite_diffusion_transformer_single_block_0",
                             tiny_tflite),
      MakeTfLiteModelSection("tf_lite_diffusion_transformer_single_block_1",
                             tiny_tflite),
      MakeTfLiteModelSection("tf_lite_diffusion_transformer_single_block_2",
                             tiny_tflite),
      MakeTfLiteModelSection("tf_lite_diffusion_transformer_single_block_3",
                             tiny_tflite),
      MakeTfLiteModelSection("tf_lite_diffusion_transformer_final",
                             tiny_tflite),
      MakeTfLiteModelSection("tf_lite_image_decoder", tiny_tflite),
  };
  return WriteLitertLmTestBundle(path, sections);
}

TEST(Flux2NvidiaNpuTest, InitKleinResourcesDrivesAll12GraphsStrictAndFallback) {
  const std::filesystem::path root =
      std::filesystem::path(::testing::TempDir()) / "flux2_nvidia_npu_test";
  std::filesystem::remove_all(root);
  const std::filesystem::path dispatch_dir = root / "dispatch";
  const std::filesystem::path cache_dir = root / "cache";
  const std::filesystem::path read_only_dir = root / "read_only";
  const std::filesystem::path bundle_path = root / "klein_test.litertlm";
  const std::filesystem::path ro_bundle_path =
      read_only_dir / "klein_test.litertlm";
  std::filesystem::create_directories(dispatch_dir);
  std::filesystem::create_directories(cache_dir);
  std::filesystem::create_directories(read_only_dir);
  {
    std::ofstream fake_lib(dispatch_dir / "libLiteRtDispatch_Nvidia.so");
    ASSERT_TRUE(fake_lib.good());
  }
  ASSERT_OK(WriteMinimalKleinTestBundle(bundle_path));
  ASSERT_OK(WriteMinimalKleinTestBundle(ro_bundle_path));

  const std::optional<std::string> orig_policy =
      lm::GetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar);
  absl::Cleanup cleanup = [&] {
    RestoreEnvVar(kNvidiaPartitionPolicyEnvVar, orig_policy);
    std::error_code ec;
    if (std::filesystem::exists(read_only_dir, ec)) {
      std::filesystem::permissions(read_only_dir,
                                   std::filesystem::perms::owner_write,
                                   std::filesystem::perm_options::add, ec);
    }
    std::filesystem::remove_all(root, ec);
  };
  lm::UnsetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar);

  ASSERT_OK_AND_ASSIGN(auto lm_res,
                       CreateLmModelResources(bundle_path.string()));
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  auto shared_env = std::make_shared<Environment>(std::move(*env));

  // 1. Every uncached state (:nocache, empty cache_dir + read-only model dir,
  // bare filename + empty cache_dir) is rejected on NVIDIA NPU with
  // InvalidArgumentError naming --cache_dir; explicit unwritable cache_dir
  // propagates PermissionDeniedError.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = true;
    EXPECT_THAT(
        InitFlux2Resources(
            cfg, bundle_path.string(), ":nocache", lm::Backend::NPU,
            /*num_threads=*/2, *shared_env, *resources,
            /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
            /*npu_allow_cpu_fallback=*/false),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("--cache_dir"), HasSubstr(":nocache"))));

    // Bare filename with empty cache_dir (uncached).
    EXPECT_THAT(
        InitFlux2Resources(
            cfg, "nonexistent_bare_klein.litertlm", /*cache_dir=*/"",
            lm::Backend::NPU, /*num_threads=*/2, *shared_env, *resources,
            /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
            /*npu_allow_cpu_fallback=*/false),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("--cache_dir")));

    // Explicit unwritable cache_dir keeps PermissionDeniedError.
    EXPECT_THAT(
        InitFlux2Resources(
            cfg, bundle_path.string(), "/non/existent/cache/dir",
            lm::Backend::NPU, /*num_threads=*/2, *shared_env, *resources,
            /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
            /*npu_allow_cpu_fallback=*/false),
        StatusIs(absl::StatusCode::kPermissionDenied));

    // Read-only model dir with empty cache_dir.
    std::filesystem::permissions(read_only_dir,
                                 std::filesystem::perms::owner_write |
                                     std::filesystem::perms::group_write |
                                     std::filesystem::perms::others_write,
                                 std::filesystem::perm_options::remove);
    if (!lm::IsDirectoryWritable(read_only_dir.string())) {  // Not as root.
      EXPECT_THAT(
          InitFlux2Resources(
              cfg, ro_bundle_path.string(), /*cache_dir=*/"", lm::Backend::NPU,
              /*num_threads=*/2, *shared_env, *resources,
              /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
              /*npu_allow_cpu_fallback=*/false),
          StatusIs(absl::StatusCode::kInvalidArgument,
                   HasSubstr("--cache_dir")));
    }
    std::filesystem::permissions(read_only_dir,
                                 std::filesystem::perms::owner_write,
                                 std::filesystem::perm_options::add);
  }

  // 2. Strict NVIDIA path via fake compiler: all 12 Klein graphs see
  // LITERT_NVIDIA_TENSORRT_PARTITION_POLICY=diffusion,
  // npu_require_full_acceleration=true, and log OMNI_NPU_GRAPH lines.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = true;
    CapturingLogSink sink;
    absl::AddLogSink(&sink);
    absl::Cleanup remove_sink = [&] { absl::RemoveLogSink(&sink); };

    std::vector<std::string> compiled_names;
    ASSERT_OK(InitFlux2ResourcesForTesting(
        cfg, bundle_path.string(), cache_dir.string(), lm::Backend::NPU,
        /*num_threads=*/2, *shared_env, *resources,
        /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
        /*npu_allow_cpu_fallback=*/false,
        [&](::litert::Environment&, const ModelOptions& opts, absl::string_view,
            absl::string_view resource_name,
            ModelResources&) -> absl::StatusOr<bool> {
          compiled_names.emplace_back(resource_name);
          lm::NvidiaEnvMutex().AssertHeld();
          EXPECT_EQ(lm::GetNvidiaEnvValueLocked(kNvidiaPartitionPolicyEnvVar),
                    "diffusion");
          EXPECT_EQ(opts.litert_dispatch_lib_dir, dispatch_dir.string());
          EXPECT_TRUE(opts.npu_require_full_acceleration);
          return true;
        }));
    // Partition policy env var is restored after compilation.
    EXPECT_EQ(lm::GetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar),
              std::nullopt);
    EXPECT_THAT(
        compiled_names,
        ElementsAre("flux2_textenc_0", "flux2_textenc_1", "flux2_textenc_2",
                    "flux2_dit_initial", "flux2_dit_double_0",
                    "flux2_dit_double_1", "flux2_dit_single_0",
                    "flux2_dit_single_1", "flux2_dit_single_2",
                    "flux2_dit_single_3", "flux2_dit_final", "flux2_vae"));
    int npu_graph_lines = 0;
    for (const std::string& msg : sink.Messages()) {
      if (absl::StrContains(msg, "OMNI_NPU_GRAPH ")) {
        ++npu_graph_lines;
        EXPECT_THAT(msg, HasSubstr("\"fully_accelerated\":true"));
      }
    }
    EXPECT_EQ(npu_graph_lines, 12);
  }

  // 3. Strict mode fails with FailedPreconditionError naming the graph that was
  // not fully accelerated.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = true;
    EXPECT_THAT(
        InitFlux2ResourcesForTesting(
            cfg, bundle_path.string(), cache_dir.string(), lm::Backend::NPU,
            /*num_threads=*/2, *shared_env, *resources,
            /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
            /*npu_allow_cpu_fallback=*/false,
            [](::litert::Environment&, const ModelOptions&, absl::string_view,
               absl::string_view resource_name,
               ModelResources&) -> absl::StatusOr<bool> {
              return resource_name != "flux2_dit_single_2";
            }),
        StatusIs(absl::StatusCode::kFailedPrecondition,
                 HasSubstr("flux2_dit_single_2")));
  }

  // 3b. A compile error preserves the status code and original message while
  // naming the failing graph, adding the --npu_allow_cpu_fallback hint in
  // strict mode, logging OMNI_NPU_GRAPH, and restoring the policy env var.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = true;
    CapturingLogSink sink;
    absl::AddLogSink(&sink);
    absl::Cleanup remove_sink = [&] { absl::RemoveLogSink(&sink); };
    EXPECT_THAT(
        InitFlux2ResourcesForTesting(
            cfg, bundle_path.string(), cache_dir.string(), lm::Backend::NPU,
            /*num_threads=*/2, *shared_env, *resources,
            /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
            /*npu_allow_cpu_fallback=*/false,
            [](::litert::Environment&, const ModelOptions&, absl::string_view,
               absl::string_view resource_name,
               ModelResources&) -> absl::StatusOr<bool> {
              if (resource_name == "flux2_textenc_1") {
                return absl::InternalError("boom");
              }
              return true;
            }),
        StatusIs(absl::StatusCode::kInternal,
                 AllOf(HasSubstr("flux2_textenc_1"), HasSubstr("boom"),
                       HasSubstr("--npu_allow_cpu_fallback"))));
    EXPECT_EQ(lm::GetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar),
              std::nullopt);
    EXPECT_THAT(sink.Messages(),
                Contains("OMNI_NPU_GRAPH {\"name\":\"flux2_textenc_1\","
                         "\"fully_accelerated\":false}"));
  }

  // 3c. Real-path strict compilation (no compiler hook): when LiteRT rejects
  // unaccelerated ops on NPU, the error names flux2_textenc_0, keeps LiteRT's
  // message and --npu_allow_cpu_fallback hint, logs OMNI_NPU_GRAPH, and does
  // not insert the rejected model into `resources`.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = true;
    CapturingLogSink sink;
    absl::AddLogSink(&sink);
    absl::Cleanup remove_sink = [&] { absl::RemoveLogSink(&sink); };

    absl::Status status = InitFlux2Resources(
        cfg, bundle_path.string(), cache_dir.string(), lm::Backend::NPU,
        /*num_threads=*/1, *shared_env, *resources,
        /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
        /*npu_allow_cpu_fallback=*/false);
    ASSERT_FALSE(status.ok());
    EXPECT_FALSE(resources->HasCompiledModel("flux2_textenc_0"));
    EXPECT_THAT(status.message(), HasSubstr("flux2_textenc_0"));
    EXPECT_THAT(status.message(), HasSubstr("--npu_allow_cpu_fallback"));
    EXPECT_THAT(status.message(), HasSubstr("Failed to compile"));
    EXPECT_EQ(lm::GetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar),
              std::nullopt);
    EXPECT_THAT(sink.Messages(),
                Contains("OMNI_NPU_GRAPH {\"name\":\"flux2_textenc_0\","
                         "\"fully_accelerated\":false}"));
  }

  // 4. With npu_allow_cpu_fallback=true, real compilation of all 12 graphs
  // succeeds on CPU fallback and logs 12 OMNI_NPU_GRAPH lines.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = true;
    CapturingLogSink sink;
    absl::AddLogSink(&sink);
    absl::Cleanup remove_sink = [&] { absl::RemoveLogSink(&sink); };

    ASSERT_OK(InitFlux2Resources(
        cfg, bundle_path.string(), cache_dir.string(), lm::Backend::NPU,
        /*num_threads=*/1, *shared_env, *resources,
        /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
        /*npu_allow_cpu_fallback=*/true));
    EXPECT_TRUE(resources->HasCompiledModel("flux2_textenc_0"));
    EXPECT_TRUE(resources->HasCompiledModel("flux2_dit_single_3"));
    EXPECT_TRUE(resources->HasCompiledModel("flux2_vae"));
    int npu_graph_lines = 0;
    for (const std::string& msg : sink.Messages()) {
      if (absl::StrContains(msg, "OMNI_NPU_GRAPH ")) {
        ++npu_graph_lines;
        EXPECT_THAT(msg, HasSubstr("\"fully_accelerated\":false"));
      }
    }
    EXPECT_EQ(npu_graph_lines, 12);
  }
}

absl::Status WriteMinimalBonsaiTestBundle(const std::filesystem::path& path) {
  const std::string tiny_tflite = BuildMinimalTfliteModelBuffer(
      {TestTensorSpec{.name = "x", .dims = {1, 2}}},
      {TestTensorSpec{
          .name = "y", .dims = {1, 2}, .float_values = {0.f, 0.f}}});
  lm::proto::Text2ImageMetadata meta;
  meta.mutable_image_gen_model_type()
      ->mutable_bonsai_flux2()
      ->mutable_flux2_params()
      ->set_img_size(512);
  std::vector<TestBundleSection> sections = {
      TestBundleSection{
          .data_type = lm::schema::AnySectionDataType_Text2ImageMetadataProto,
          .bytes = meta.SerializeAsString(),
      },
      MakeTfLiteModelSection("tf_lite_text_encoder", tiny_tflite),
      MakeTfLiteModelSection("tf_lite_image_denoiser", tiny_tflite),
      MakeTfLiteModelSection("tf_lite_image_decoder", tiny_tflite),
  };
  return WriteLitertLmTestBundle(path, sections);
}

TEST(Flux2NvidiaNpuTest, InitBonsaiResourcesDrivesAll3GraphsStrictAndFallback) {
  const std::filesystem::path root =
      std::filesystem::path(::testing::TempDir()) /
      "flux2_bonsai_nvidia_npu_test";
  std::filesystem::remove_all(root);
  const std::filesystem::path dispatch_dir = root / "dispatch";
  const std::filesystem::path cache_dir = root / "cache";
  const std::filesystem::path read_only_dir = root / "read_only";
  const std::filesystem::path bundle_path = root / "bonsai_test.litertlm";
  const std::filesystem::path ro_bundle_path =
      read_only_dir / "bonsai_test.litertlm";
  std::filesystem::create_directories(dispatch_dir);
  std::filesystem::create_directories(cache_dir);
  std::filesystem::create_directories(read_only_dir);
  {
    std::ofstream fake_lib(dispatch_dir / "libLiteRtDispatch_Nvidia.so");
    ASSERT_TRUE(fake_lib.good());
  }
  ASSERT_OK(WriteMinimalBonsaiTestBundle(bundle_path));
  ASSERT_OK(WriteMinimalBonsaiTestBundle(ro_bundle_path));

  const std::optional<std::string> orig_policy =
      lm::GetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar);
  absl::Cleanup cleanup = [&] {
    RestoreEnvVar(kNvidiaPartitionPolicyEnvVar, orig_policy);
    std::error_code ec;
    if (std::filesystem::exists(read_only_dir, ec)) {
      std::filesystem::permissions(read_only_dir,
                                   std::filesystem::perms::owner_write,
                                   std::filesystem::perm_options::add, ec);
    }
    std::filesystem::remove_all(root, ec);
  };
  lm::UnsetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar);

  ASSERT_OK_AND_ASSIGN(auto lm_res,
                       CreateLmModelResources(bundle_path.string()));
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  auto shared_env = std::make_shared<Environment>(std::move(*env));

  // 1. Every uncached state (:nocache, empty cache_dir + read-only model dir,
  // bare filename + empty cache_dir) is rejected on NVIDIA NPU with
  // InvalidArgumentError naming --cache_dir; explicit unwritable cache_dir
  // propagates PermissionDeniedError.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    EXPECT_THAT(
        InitFlux2Resources(
            cfg, bundle_path.string(), ":nocache", lm::Backend::NPU,
            /*num_threads=*/2, *shared_env, *resources,
            /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
            /*npu_allow_cpu_fallback=*/false),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("--cache_dir"), HasSubstr(":nocache"))));

    // Bare filename with empty cache_dir (uncached).
    EXPECT_THAT(
        InitFlux2Resources(
            cfg, "nonexistent_bare_bonsai.litertlm", /*cache_dir=*/"",
            lm::Backend::NPU, /*num_threads=*/2, *shared_env, *resources,
            /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
            /*npu_allow_cpu_fallback=*/false),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("--cache_dir")));

    // Explicit unwritable cache_dir keeps PermissionDeniedError.
    EXPECT_THAT(
        InitFlux2Resources(
            cfg, bundle_path.string(), "/non/existent/cache/dir",
            lm::Backend::NPU, /*num_threads=*/2, *shared_env, *resources,
            /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
            /*npu_allow_cpu_fallback=*/false),
        StatusIs(absl::StatusCode::kPermissionDenied));

    // Read-only model dir with empty cache_dir.
    std::filesystem::permissions(read_only_dir,
                                 std::filesystem::perms::owner_write |
                                     std::filesystem::perms::group_write |
                                     std::filesystem::perms::others_write,
                                 std::filesystem::perm_options::remove);
    if (!lm::IsDirectoryWritable(read_only_dir.string())) {  // Not as root.
      EXPECT_THAT(
          InitFlux2Resources(
              cfg, ro_bundle_path.string(), /*cache_dir=*/"", lm::Backend::NPU,
              /*num_threads=*/2, *shared_env, *resources,
              /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
              /*npu_allow_cpu_fallback=*/false),
          StatusIs(absl::StatusCode::kInvalidArgument,
                   HasSubstr("--cache_dir")));
    }
    std::filesystem::permissions(read_only_dir,
                                 std::filesystem::perms::owner_write,
                                 std::filesystem::perm_options::add);
  }

  // 2. Strict NVIDIA path via fake compiler: all 3 Bonsai graphs see
  // LITERT_NVIDIA_TENSORRT_PARTITION_POLICY=diffusion,
  // npu_require_full_acceleration=true, and log one OMNI_NPU_GRAPH line each.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    CapturingLogSink sink;
    absl::AddLogSink(&sink);
    absl::Cleanup remove_sink = [&] { absl::RemoveLogSink(&sink); };

    std::vector<std::string> compiled_names;
    ASSERT_OK(InitFlux2ResourcesForTesting(
        cfg, bundle_path.string(), cache_dir.string(), lm::Backend::NPU,
        /*num_threads=*/2, *shared_env, *resources,
        /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
        /*npu_allow_cpu_fallback=*/false,
        [&](::litert::Environment&, const ModelOptions& opts, absl::string_view,
            absl::string_view resource_name,
            ModelResources&) -> absl::StatusOr<bool> {
          compiled_names.emplace_back(resource_name);
          lm::NvidiaEnvMutex().AssertHeld();
          EXPECT_EQ(lm::GetNvidiaEnvValueLocked(kNvidiaPartitionPolicyEnvVar),
                    "diffusion");
          EXPECT_EQ(opts.litert_dispatch_lib_dir, dispatch_dir.string());
          EXPECT_TRUE(opts.npu_require_full_acceleration);
          return true;
        }));
    // Partition policy env var is restored after compilation.
    EXPECT_EQ(lm::GetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar),
              std::nullopt);
    EXPECT_FALSE(cfg.is_klein);
    EXPECT_THAT(compiled_names,
                ElementsAre("flux2_textenc", "flux2_dit", "flux2_vae"));
    int npu_graph_lines = 0;
    const std::vector<std::string> messages = sink.Messages();
    for (const std::string& msg : messages) {
      if (absl::StrContains(msg, "OMNI_NPU_GRAPH ")) {
        ++npu_graph_lines;
        EXPECT_THAT(msg, HasSubstr("\"fully_accelerated\":true"));
      }
    }
    EXPECT_EQ(npu_graph_lines, 3);
    EXPECT_THAT(messages,
                Contains("OMNI_NPU_GRAPH {\"name\":\"flux2_textenc\","
                         "\"fully_accelerated\":true}"));
    EXPECT_THAT(messages, Contains("OMNI_NPU_GRAPH {\"name\":\"flux2_dit\","
                                   "\"fully_accelerated\":true}"));
    EXPECT_THAT(messages, Contains("OMNI_NPU_GRAPH {\"name\":\"flux2_vae\","
                                   "\"fully_accelerated\":true}"));
  }

  // 2b. Per-graph policy scoping: when initially unset, an interleaved CPU
  // graph sees the env var restored to unset immediately after the preceding
  // NVIDIA NPU graph finishes compiling, and the env var is restored again
  // after the final NVIDIA NPU graph. Caller-set overrides are preserved.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    cfg.textenc_backend = lm::Backend::NPU;
    cfg.dit_backend = lm::Backend::CPU;
    cfg.vae_backend = lm::Backend::NPU;

    std::vector<std::pair<std::string, std::string>> observed_policies;
    ASSERT_OK(InitFlux2ResourcesForTesting(
        cfg, bundle_path.string(), cache_dir.string(), lm::Backend::NPU,
        /*num_threads=*/2, *shared_env, *resources,
        /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
        /*npu_allow_cpu_fallback=*/false,
        [&](::litert::Environment&, const ModelOptions& opts, absl::string_view,
            absl::string_view resource_name,
            ModelResources&) -> absl::StatusOr<bool> {
          std::optional<std::string> policy;
          if (IsNvidiaNpu(opts.backend, opts.litert_dispatch_lib_dir)) {
            lm::NvidiaEnvMutex().AssertHeld();
            policy = lm::GetNvidiaEnvValueLocked(kNvidiaPartitionPolicyEnvVar);
          } else {
            policy = lm::GetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar);
          }
          observed_policies.emplace_back(std::string(resource_name),
                                         policy.value_or("<unset>"));
          return true;
        }));
    EXPECT_THAT(observed_policies,
                ElementsAre(std::pair<std::string, std::string>(
                                "flux2_textenc", "diffusion"),
                            std::pair<std::string, std::string>(
                                "flux2_dit", "<unset>"),
                            std::pair<std::string, std::string>(
                                "flux2_vae", "diffusion")));
    EXPECT_EQ(lm::GetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar),
              std::nullopt);
  }

  // 2c. Explicit caller-set policy env var is preserved during and after
  // compilation.
  {
    lm::SetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar, "default");
    absl::Cleanup clear_policy = [&] {
      lm::UnsetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar);
    };
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    ASSERT_OK(InitFlux2ResourcesForTesting(
        cfg, bundle_path.string(), cache_dir.string(), lm::Backend::NPU,
        /*num_threads=*/2, *shared_env, *resources,
        /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
        /*npu_allow_cpu_fallback=*/false,
        [&](::litert::Environment&, const ModelOptions&, absl::string_view,
            absl::string_view, ModelResources&) -> absl::StatusOr<bool> {
          lm::NvidiaEnvMutex().AssertHeld();
          EXPECT_EQ(lm::GetNvidiaEnvValueLocked(kNvidiaPartitionPolicyEnvVar),
                    "default");
          return true;
        }));
    EXPECT_EQ(lm::GetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar), "default");
  }

  // 3. Strict mode fails with FailedPreconditionError naming the graph that was
  // not fully accelerated, and restores the policy env var.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    EXPECT_THAT(
        InitFlux2ResourcesForTesting(
            cfg, bundle_path.string(), cache_dir.string(), lm::Backend::NPU,
            /*num_threads=*/2, *shared_env, *resources,
            /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
            /*npu_allow_cpu_fallback=*/false,
            [](::litert::Environment&, const ModelOptions&, absl::string_view,
               absl::string_view resource_name,
               ModelResources&) -> absl::StatusOr<bool> {
              return resource_name != "flux2_dit";
            }),
        StatusIs(absl::StatusCode::kFailedPrecondition,
                 HasSubstr("flux2_dit")));
    EXPECT_EQ(lm::GetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar),
              std::nullopt);
  }

  // 3b. A compile error preserves the status code and original message while
  // naming the failing graph, adding the --npu_allow_cpu_fallback hint in
  // strict mode, logging OMNI_NPU_GRAPH, and restoring the policy env var.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    CapturingLogSink sink;
    absl::AddLogSink(&sink);
    absl::Cleanup remove_sink = [&] { absl::RemoveLogSink(&sink); };
    EXPECT_THAT(
        InitFlux2ResourcesForTesting(
            cfg, bundle_path.string(), cache_dir.string(), lm::Backend::NPU,
            /*num_threads=*/2, *shared_env, *resources,
            /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
            /*npu_allow_cpu_fallback=*/false,
            [](::litert::Environment&, const ModelOptions&, absl::string_view,
               absl::string_view resource_name,
               ModelResources&) -> absl::StatusOr<bool> {
              if (resource_name == "flux2_dit") {
                return absl::InternalError("boom");
              }
              return true;
            }),
        StatusIs(absl::StatusCode::kInternal,
                 AllOf(HasSubstr("flux2_dit"), HasSubstr("boom"),
                       HasSubstr("--npu_allow_cpu_fallback"))));
    EXPECT_EQ(lm::GetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar),
              std::nullopt);
    EXPECT_THAT(sink.Messages(),
                Contains("OMNI_NPU_GRAPH {\"name\":\"flux2_dit\","
                         "\"fully_accelerated\":false}"));
  }

  // 3c. Real-path strict compilation (no compiler hook): when LiteRT rejects
  // unaccelerated ops on NPU, the error names flux2_textenc, keeps LiteRT's
  // message and --npu_allow_cpu_fallback hint, restores the policy env var,
  // logs OMNI_NPU_GRAPH, and does not insert the rejected model into
  // `resources`.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    CapturingLogSink sink;
    absl::AddLogSink(&sink);
    absl::Cleanup remove_sink = [&] { absl::RemoveLogSink(&sink); };

    absl::Status status = InitFlux2Resources(
        cfg, bundle_path.string(), cache_dir.string(), lm::Backend::NPU,
        /*num_threads=*/1, *shared_env, *resources,
        /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
        /*npu_allow_cpu_fallback=*/false);
    ASSERT_FALSE(status.ok());
    EXPECT_FALSE(resources->HasCompiledModel("flux2_textenc"));
    EXPECT_THAT(status.message(), HasSubstr("flux2_textenc"));
    EXPECT_THAT(status.message(), HasSubstr("--npu_allow_cpu_fallback"));
    EXPECT_THAT(status.message(), HasSubstr("Failed to compile"));
    EXPECT_EQ(lm::GetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar),
              std::nullopt);
    EXPECT_THAT(sink.Messages(),
                Contains("OMNI_NPU_GRAPH {\"name\":\"flux2_textenc\","
                         "\"fully_accelerated\":false}"));
  }

  // 4. With npu_allow_cpu_fallback=true, real compilation of all 3 graphs
  // succeeds on CPU fallback, logs 3 OMNI_NPU_GRAPH lines, and restores the
  // policy env var.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    CapturingLogSink sink;
    absl::AddLogSink(&sink);
    absl::Cleanup remove_sink = [&] { absl::RemoveLogSink(&sink); };

    ASSERT_OK(InitFlux2Resources(
        cfg, bundle_path.string(), cache_dir.string(), lm::Backend::NPU,
        /*num_threads=*/1, *shared_env, *resources,
        /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
        /*npu_allow_cpu_fallback=*/true));
    EXPECT_EQ(lm::GetNvidiaEnvValue(kNvidiaPartitionPolicyEnvVar),
              std::nullopt);
    EXPECT_TRUE(resources->HasCompiledModel("flux2_textenc"));
    EXPECT_TRUE(resources->HasCompiledModel("flux2_dit"));
    EXPECT_TRUE(resources->HasCompiledModel("flux2_vae"));
    int npu_graph_lines = 0;
    const std::vector<std::string> messages = sink.Messages();
    for (const std::string& msg : messages) {
      if (absl::StrContains(msg, "OMNI_NPU_GRAPH ")) {
        ++npu_graph_lines;
        EXPECT_THAT(msg, HasSubstr("\"fully_accelerated\":false"));
      }
    }
    EXPECT_EQ(npu_graph_lines, 3);
    EXPECT_THAT(messages,
                Contains("OMNI_NPU_GRAPH {\"name\":\"flux2_textenc\","
                         "\"fully_accelerated\":false}"));
    EXPECT_THAT(messages, Contains("OMNI_NPU_GRAPH {\"name\":\"flux2_dit\","
                                   "\"fully_accelerated\":false}"));
    EXPECT_THAT(messages, Contains("OMNI_NPU_GRAPH {\"name\":\"flux2_vae\","
                                   "\"fully_accelerated\":false}"));
  }
}

TEST(Flux2NvidiaNpuTest, StageEnvScopesPerStageAndRestoresOnAllExitPaths) {
  const std::filesystem::path root =
      std::filesystem::path(::testing::TempDir()) / "flux2_stage_env_test";
  std::filesystem::remove_all(root);
  const std::filesystem::path dispatch_dir = root / "dispatch";
  const std::filesystem::path cache_dir = root / "cache";
  const std::filesystem::path bonsai_path = root / "bonsai.litertlm";
  const std::filesystem::path klein_path = root / "klein.litertlm";
  std::filesystem::create_directories(dispatch_dir);
  std::filesystem::create_directories(cache_dir);
  {
    std::ofstream fake_lib(dispatch_dir / "libLiteRtDispatch_Nvidia.so");
    ASSERT_TRUE(fake_lib.good());
  }
  ASSERT_OK(WriteMinimalBonsaiTestBundle(bonsai_path));
  ASSERT_OK(WriteMinimalKleinTestBundle(klein_path));

  constexpr absl::string_view kActVar = "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS";
  constexpr absl::string_view kIslVar =
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS";
  constexpr absl::string_view kTeVar = "LITERT_NVIDIA_TENSORRT_TEST_STAGE_TE";
  constexpr absl::string_view kStageEnvKey = kNvidiaOmniStageEnvVar;
  constexpr absl::string_view kPolicyKey = kNvidiaPartitionPolicyEnvVar;

  auto read_opt = [](absl::string_view key) -> std::optional<std::string> {
    return lm::GetNvidiaEnvValue(key);
  };
  auto read_opt_locked =
      [](absl::string_view key) -> std::optional<std::string> {
    lm::NvidiaEnvMutex().AssertHeld();
    return lm::GetNvidiaEnvValueLocked(key);
  };
  auto restore_opt = [](absl::string_view key,
                        const std::optional<std::string>& val) {
    if (val.has_value()) {
      lm::SetNvidiaEnvValue(key, *val);
    } else {
      lm::UnsetNvidiaEnvValue(key);
    }
  };

  const auto orig_stage = read_opt(kStageEnvKey);
  const auto orig_policy = read_opt(kPolicyKey);
  const auto orig_act = read_opt(kActVar);
  const auto orig_isl = read_opt(kIslVar);
  const auto orig_te = read_opt(kTeVar);
  absl::Cleanup cleanup = [&] {
    restore_opt(kStageEnvKey, orig_stage);
    restore_opt(kPolicyKey, orig_policy);
    restore_opt(kActVar, orig_act);
    restore_opt(kIslVar, orig_isl);
    restore_opt(kTeVar, orig_te);
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
  };

  lm::UnsetNvidiaEnvValue(kStageEnvKey);
  lm::UnsetNvidiaEnvValue(kPolicyKey);
  lm::UnsetNvidiaEnvValue(kActVar);
  lm::UnsetNvidiaEnvValue(kIslVar);
  lm::UnsetNvidiaEnvValue(kTeVar);

  ASSERT_OK_AND_ASSIGN(auto bonsai_lm,
                       CreateLmModelResources(bonsai_path.string()));
  ASSERT_OK_AND_ASSIGN(auto klein_lm,
                       CreateLmModelResources(klein_path.string()));
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  auto shared_env = std::make_shared<Environment>(std::move(*env));

  // 1. Applied to ONLY the matching stage graphs (both Bonsai 3-graph and
  // Klein 12-graph), overwriting a caller-set variable and restoring it to
  // itself after each graph compile.
  for (const bool is_klein : {false, true}) {
    lm::SetNvidiaEnvValue(kActVar, "caller_val");
    lm::UnsetNvidiaEnvValue(kIslVar);
    lm::UnsetNvidiaEnvValue(kTeVar);
    lm::SetNvidiaEnvValue(
        kStageEnvKey,
        "textenc:LITERT_NVIDIA_TENSORRT_TEST_STAGE_TE=te_on;"
        "dit:LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS=bf16;"
        "vae:LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS=1");

    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(is_klein ? klein_lm : bonsai_lm);
    Flux2ModelConfig cfg;
    cfg.is_klein = is_klein;
    int seen_te = 0;
    int seen_dit = 0;
    int seen_vae = 0;
    ASSERT_OK(InitFlux2ResourcesForTesting(
        cfg, (is_klein ? klein_path : bonsai_path).string(), cache_dir.string(),
        lm::Backend::NPU, /*num_threads=*/2, *shared_env, *resources,
        /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
        /*npu_allow_cpu_fallback=*/false,
        [&](::litert::Environment&, const ModelOptions&, absl::string_view,
            absl::string_view name, ModelResources&) -> absl::StatusOr<bool> {
          EXPECT_EQ(read_opt_locked(kPolicyKey), "diffusion");
          if (name == "flux2_textenc" ||
              absl::StartsWith(name, "flux2_textenc_")) {
            ++seen_te;
            EXPECT_EQ(read_opt_locked(kTeVar), "te_on");
            EXPECT_EQ(read_opt_locked(kActVar), "caller_val");
            EXPECT_EQ(read_opt_locked(kIslVar), std::nullopt);
          } else if (name == "flux2_dit" ||
                     absl::StartsWith(name, "flux2_dit_")) {
            ++seen_dit;
            EXPECT_EQ(read_opt_locked(kTeVar), std::nullopt);
            EXPECT_EQ(read_opt_locked(kActVar), "bf16");
            EXPECT_EQ(read_opt_locked(kIslVar), std::nullopt);
          } else if (name == "flux2_vae") {
            ++seen_vae;
            EXPECT_EQ(read_opt_locked(kTeVar), std::nullopt);
            EXPECT_EQ(read_opt_locked(kActVar), "caller_val");
            EXPECT_EQ(read_opt_locked(kIslVar), "1");
          } else {
            ADD_FAILURE() << "Unexpected resource name: " << name;
          }
          return true;
        }));
    EXPECT_EQ(seen_te, is_klein ? 3 : 1);
    EXPECT_EQ(seen_dit, is_klein ? 8 : 1);
    EXPECT_EQ(seen_vae, 1);
    EXPECT_EQ(read_opt(kActVar), "caller_val");
    EXPECT_EQ(read_opt(kIslVar), std::nullopt);
    EXPECT_EQ(read_opt(kTeVar), std::nullopt);
    EXPECT_EQ(read_opt(kPolicyKey), std::nullopt);
  }

  // 2. Stage override of PARTITION_POLICY works on dit only and restores
  // cleanly to unset (and to a caller-set value when pre-set) after
  // compilation.
  for (const std::optional<std::string>& initial_policy :
       {std::optional<std::string>(std::nullopt),
        std::optional<std::string>("default")}) {
    restore_opt(kPolicyKey, initial_policy);
    lm::SetNvidiaEnvValue(kStageEnvKey,
                          "dit:LITERT_NVIDIA_TENSORRT_PARTITION_POLICY=all");
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(bonsai_lm);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    std::vector<std::pair<std::string, std::string>> policies;
    ASSERT_OK(InitFlux2ResourcesForTesting(
        cfg, bonsai_path.string(), cache_dir.string(), lm::Backend::NPU,
        /*num_threads=*/2, *shared_env, *resources,
        /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
        /*npu_allow_cpu_fallback=*/false,
        [&](::litert::Environment&, const ModelOptions&, absl::string_view,
            absl::string_view name, ModelResources&) -> absl::StatusOr<bool> {
          auto p = read_opt_locked(kPolicyKey);
          policies.emplace_back(std::string(name), p.value_or("<unset>"));
          return true;
        }));
    const std::string expected_other = initial_policy.value_or("diffusion");
    EXPECT_THAT(
        policies,
        ElementsAre(std::pair<std::string, std::string>("flux2_textenc",
                                                        expected_other),
                    std::pair<std::string, std::string>("flux2_dit", "all"),
                    std::pair<std::string, std::string>("flux2_vae",
                                                        expected_other)));
    EXPECT_EQ(read_opt(kPolicyKey), initial_policy);
  }
  lm::UnsetNvidiaEnvValue(kPolicyKey);

  // 2b. Non-NVIDIA (CPU) graph ignores LITERT_NVIDIA_OMNI_STAGE_ENV.
  {
    lm::SetNvidiaEnvValue(kActVar, "caller_cpu");
    lm::SetNvidiaEnvValue(kStageEnvKey,
                          "dit:LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS=bf16");
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(bonsai_lm);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    cfg.textenc_backend = lm::Backend::NPU;
    cfg.dit_backend = lm::Backend::CPU;
    cfg.vae_backend = lm::Backend::NPU;
    ASSERT_OK(InitFlux2ResourcesForTesting(
        cfg, bonsai_path.string(), cache_dir.string(), lm::Backend::NPU,
        /*num_threads=*/2, *shared_env, *resources,
        /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
        /*npu_allow_cpu_fallback=*/false,
        [&](::litert::Environment&, const ModelOptions& opts, absl::string_view,
            absl::string_view, ModelResources&) -> absl::StatusOr<bool> {
          const auto val =
              IsNvidiaNpu(opts.backend, opts.litert_dispatch_lib_dir)
                  ? read_opt_locked(kActVar)
                  : read_opt(kActVar);
          EXPECT_EQ(val, "caller_cpu");
          return true;
        }));
    EXPECT_EQ(read_opt(kActVar), "caller_cpu");
  }

  // 3. Restores caller-set values and unset vars on compile error.
  {
    lm::SetNvidiaEnvValue(kActVar, "caller_err");
    lm::UnsetNvidiaEnvValue(kIslVar);
    lm::SetNvidiaEnvValue(
        kStageEnvKey,
        "dit:LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS=bf16;"
        "dit:LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS=1");
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(bonsai_lm);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    EXPECT_THAT(
        InitFlux2ResourcesForTesting(
            cfg, bonsai_path.string(), cache_dir.string(), lm::Backend::NPU,
            /*num_threads=*/2, *shared_env, *resources,
            /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
            /*npu_allow_cpu_fallback=*/false,
            [&](::litert::Environment&, const ModelOptions&, absl::string_view,
                absl::string_view name,
                ModelResources&) -> absl::StatusOr<bool> {
              if (name == "flux2_dit") {
                EXPECT_EQ(read_opt_locked(kActVar), "bf16");
                EXPECT_EQ(read_opt_locked(kIslVar), "1");
                return absl::InternalError("dit_compile_boom");
              }
              return true;
            }),
        StatusIs(absl::StatusCode::kInternal, HasSubstr("dit_compile_boom")));
    EXPECT_EQ(read_opt(kActVar), "caller_err");
    EXPECT_EQ(read_opt(kIslVar), std::nullopt);
    EXPECT_EQ(read_opt(kPolicyKey), std::nullopt);
  }

  // 4. Restores caller-set values and unset vars on strict-mode failure.
  {
    lm::SetNvidiaEnvValue(kActVar, "caller_strict");
    lm::UnsetNvidiaEnvValue(kIslVar);
    lm::SetNvidiaEnvValue(
        kStageEnvKey,
        "dit:LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS=bf16;"
        "dit:LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS=1");
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(bonsai_lm);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    EXPECT_THAT(
        InitFlux2ResourcesForTesting(
            cfg, bonsai_path.string(), cache_dir.string(), lm::Backend::NPU,
            /*num_threads=*/2, *shared_env, *resources,
            /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
            /*npu_allow_cpu_fallback=*/false,
            [&](::litert::Environment&, const ModelOptions&, absl::string_view,
                absl::string_view name,
                ModelResources&) -> absl::StatusOr<bool> {
              return name != "flux2_dit";
            }),
        StatusIs(absl::StatusCode::kFailedPrecondition,
                 HasSubstr("flux2_dit")));
    EXPECT_EQ(read_opt(kActVar), "caller_strict");
    EXPECT_EQ(read_opt(kIslVar), std::nullopt);
    EXPECT_EQ(read_opt(kPolicyKey), std::nullopt);
  }

  // 5. Malformed, non-TensorRT, or disallowed stage env entries fail with
  // InvalidArgument naming LITERT_NVIDIA_OMNI_STAGE_ENV before invoking the
  // compiler.
  for (const absl::string_view bad_val :
       {"bogus:LITERT_NVIDIA_TENSORRT_FOO=1",
        "dit:LITERT_NVIDIA_DISPATCH_CUDA_GRAPH=0",
        "dit:LITERT_NVIDIA_TENSORRT_FOO",
        "textenc:LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS=int8"}) {
    lm::SetNvidiaEnvValue(kStageEnvKey, bad_val);
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(bonsai_lm);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    int compiles = 0;
    const absl::Status status = InitFlux2ResourcesForTesting(
        cfg, bonsai_path.string(), cache_dir.string(), lm::Backend::NPU,
        /*num_threads=*/2, *shared_env, *resources,
        /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
        /*npu_allow_cpu_fallback=*/false,
        [&](::litert::Environment&, const ModelOptions&, absl::string_view,
            absl::string_view, ModelResources&) -> absl::StatusOr<bool> {
          ++compiles;
          return true;
        });
    EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument,
                                 HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV")));
    if (absl::StrContains(bad_val, kNvidiaDiffusionNarrowProductsEnvVar)) {
      EXPECT_THAT(status.message(),
                  HasSubstr(kNvidiaDiffusionNarrowProductsEnvVar));
    }
    EXPECT_EQ(compiles, 0);
    EXPECT_EQ(read_opt(kPolicyKey), std::nullopt);
  }

  // 6. Unset LITERT_NVIDIA_OMNI_STAGE_ENV leaves caller values untouched.
  {
    lm::UnsetNvidiaEnvValue(kStageEnvKey);
    lm::SetNvidiaEnvValue(kActVar, "caller_untouched");
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(bonsai_lm);
    Flux2ModelConfig cfg;
    cfg.is_klein = false;
    ASSERT_OK(InitFlux2ResourcesForTesting(
        cfg, bonsai_path.string(), cache_dir.string(), lm::Backend::NPU,
        /*num_threads=*/2, *shared_env, *resources,
        /*use_embedded_precision_defaults=*/false, dispatch_dir.string(),
        /*npu_allow_cpu_fallback=*/false,
        [&](::litert::Environment&, const ModelOptions&, absl::string_view,
            absl::string_view, ModelResources&) -> absl::StatusOr<bool> {
          EXPECT_EQ(read_opt_locked(kActVar), "caller_untouched");
          return true;
        }));
    EXPECT_EQ(read_opt(kActVar), "caller_untouched");
  }
}

TEST_F(Flux2StagesTest, EndToEndStagesRecordAccurateTimingFields) {
  Flux2ModelConfig config;
  config.seq_len = 16;
  config.prompt_dim = 8;
  config.img_size = 16;
  config.packed_ch = 128;
  config.steps = 2;
  config.default_seed = 42;

  static constexpr int kTextSleepMs = 80;
  static constexpr int kStepSleepMs = 60;
  static constexpr int kVaeSleepMs = 80;

  PushPromptSource prompt_source(ImageGenInputMetadata{
      .width = 16, .height = 16, .num_inference_steps = 2, .seed = 42});
  auto textenc_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *textenc_runner,
      {{ElementType::Int32, {1, config.seq_len}, 4},
       {ElementType::Int32, {1, config.seq_len}, 4}},
      {{ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4}});
  EXPECT_CALL(*textenc_runner, Run(absl::string_view(""), _, _))
      .WillOnce([&config](absl::string_view, absl::Span<const TensorBuffer>,
                          absl::Span<const TensorBuffer> outputs) {
        std::this_thread::sleep_for(std::chrono::milliseconds(kTextSleepMs));
        std::vector<float> embeds(config.seq_len * config.prompt_dim, 0.25f);
        auto& out = const_cast<TensorBuffer&>(outputs[0]);
        EXPECT_TRUE(out.Write<float>(embeds).HasValue());
        return absl::OkStatus();
      });

  TextEncoderStage::Config textenc_config;
  textenc_config.seq_len = config.seq_len;
  ASSERT_OK_AND_ASSIGN(
      auto textenc_stage,
      TextEncoderStage::Create(&prompt_source,
                               std::make_unique<FakeTokenizer>(
                                   support::TokenIds{1, 2}),
                               std::move(textenc_runner), textenc_config));

  auto dit_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *dit_runner,
      {{ElementType::Float32, {1, 1, 128}, 4},
       {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
       {ElementType::Float32, {1}, 4},
       {ElementType::Float32, {1, 4}, 4},
       {ElementType::Float32, {config.seq_len, 4}, 4}},
      {{ElementType::Float32, {1, 1, 128}, 4}});
  std::vector<double> actual_step_ms;
  EXPECT_CALL(*dit_runner, Run(absl::string_view(""), _, _))
      .WillRepeatedly(
          [&actual_step_ms](absl::string_view, absl::Span<const TensorBuffer>,
                            absl::Span<const TensorBuffer> outputs) {
        const auto start = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(std::chrono::milliseconds(kStepSleepMs));
        const auto end = std::chrono::steady_clock::now();
        actual_step_ms.push_back(
            std::chrono::duration<double, std::milli>(end - start).count());
        std::vector<float> velocity(128, 0.0f);
        auto& out = const_cast<TensorBuffer&>(outputs[0]);
        EXPECT_TRUE(out.Write<float>(velocity).HasValue());
        return absl::OkStatus();
      });
  ASSERT_OK_AND_ASSIGN(
      auto denoiser_stage,
      Flux2DenoiserStage::Create(textenc_stage.get(), config,
                                 std::move(dit_runner)));

  auto vae_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(*vae_runner, {{ElementType::Float32, {1, 32, 2, 2}, 4}},
                {{ElementType::Float32, {1, 3, 16, 16}, 4}});
  EXPECT_CALL(*vae_runner, Run(absl::string_view(""), _, _))
      .WillOnce([](absl::string_view, absl::Span<const TensorBuffer>,
                   absl::Span<const TensorBuffer> outputs) {
        std::this_thread::sleep_for(std::chrono::milliseconds(kVaeSleepMs));
        std::vector<float> rgb(3 * 16 * 16, 0.0f);
        auto& out = const_cast<TensorBuffer&>(outputs[0]);
        EXPECT_TRUE(out.Write<float>(rgb).HasValue());
        return absl::OkStatus();
      });
  ASSERT_OK_AND_ASSIGN(
      auto vae_stage,
      Flux2VaeDecoderStage::Create(denoiser_stage.get(), config,
                                   std::move(vae_runner)));

  ASSERT_OK(prompt_source.PushPrompt("timing test"));
  const auto t0 = std::chrono::steady_clock::now();
  ASSERT_OK(textenc_stage->Schedule());
  const auto t1 = std::chrono::steady_clock::now();
  ASSERT_OK(denoiser_stage->Schedule());
  const auto t2 = std::chrono::steady_clock::now();
  ASSERT_OK(vae_stage->Schedule());
  const auto t3 = std::chrono::steady_clock::now();

  const double actual_text_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double actual_denoise_ms =
      std::chrono::duration<double, std::milli>(t2 - t1).count();
  const double actual_vae_ms =
      std::chrono::duration<double, std::milli>(t3 - t2).count();
  const double actual_total_ms =
      std::chrono::duration<double, std::milli>(t3 - t0).count();

  ASSERT_OK_AND_ASSIGN(Output out, vae_stage->GetOutput());
  ASSERT_TRUE(std::holds_alternative<ImageOutput>(out));
  const ImageOutput& img = std::get<ImageOutput>(out);
  ASSERT_TRUE(img.timing.has_value());
  const ImageGenTiming& t = *img.timing;
  EXPECT_EQ(t.img_size, 16);
  EXPECT_EQ(t.steps, 2);
  EXPECT_EQ(t.seed, 42);
  ASSERT_EQ(t.denoise_step_ms.size(), 2);
  ASSERT_EQ(actual_step_ms.size(), 2);
  EXPECT_GE(t.text_encode_ms, kTextSleepMs * 0.9);
  EXPECT_LE(t.text_encode_ms, actual_text_ms + 5.0);
  for (size_t i = 0; i < t.denoise_step_ms.size(); ++i) {
    EXPECT_GE(t.denoise_step_ms[i], kStepSleepMs * 0.9);
    EXPECT_GE(t.denoise_step_ms[i], actual_step_ms[i] - 0.5);
  }
  EXPECT_LE(t.denoise_step_ms[0] + t.denoise_step_ms[1],
            actual_denoise_ms + 5.0);
  EXPECT_GE(t.vae_decode_ms, kVaeSleepMs * 0.9);
  EXPECT_LE(t.vae_decode_ms, actual_vae_ms + 5.0);
  const double stage_sum = t.text_encode_ms + t.denoise_step_ms[0] +
                           t.denoise_step_ms[1] + t.vae_decode_ms;
  EXPECT_GE(t.total_ms, stage_sum - 0.5);
  EXPECT_LE(t.total_ms, actual_total_ms + 5.0);
}

TEST_F(Flux2StagesTest, SeedZeroHonouredByKleinAndBonsaiDenoisers) {
  // 1. ResolveDefaultPromptParams marks explicit seed=0.
  {
    lm::proto::Text2ImageSessionConfig base_cfg;
    base_cfg.set_seed(0);
    lm::proto::Text2ImageSessionConfig empty_override;
    ImageGenInputMetadata model_defaults{.width = 256,
                                         .height = 256,
                                         .num_inference_steps = 4,
                                         .seed = 42};
    const ImageGenInputMetadata resolved = ResolveDefaultPromptParams(
        base_cfg, empty_override, model_defaults);
    EXPECT_EQ(resolved.seed, 0);
    EXPECT_TRUE(resolved.has_explicit_seed);
  }

  const std::vector<float> expected_seed0 =
      SampleGaussianLatents(/*count=*/128, /*seed=*/0);
  const std::vector<float> default_seed42 =
      SampleGaussianLatents(/*count=*/128, /*seed=*/42);
  ASSERT_NE(expected_seed0, default_seed42);

  // 2. Bonsai Flux2DenoiserStage honours explicit seed=0 even when
  // config.default_seed is 42.
  {
    Flux2ModelConfig config;
    config.seq_len = 16;
    config.prompt_dim = 8;
    config.img_size = 16;
    config.packed_ch = 128;
    config.steps = 1;
    config.default_seed = 42;

    PushPromptSource prompt_source(ImageGenInputMetadata{
        .width = 16,
        .height = 16,
        .num_inference_steps = 1,
        .seed = 0,
        .has_explicit_seed = true});
    auto textenc_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *textenc_runner,
        {{ElementType::Int32, {1, config.seq_len}, 4},
         {ElementType::Int32, {1, config.seq_len}, 4}},
        {{ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4}});
    EXPECT_CALL(*textenc_runner, Run(absl::string_view(""), _, _))
        .WillOnce([&config](absl::string_view, absl::Span<const TensorBuffer>,
                            absl::Span<const TensorBuffer> outputs) {
          std::vector<float> embeds(config.seq_len * config.prompt_dim, 0.0f);
          auto& out = const_cast<TensorBuffer&>(outputs[0]);
          EXPECT_TRUE(out.Write<float>(embeds).HasValue());
          return absl::OkStatus();
        });
    TextEncoderStage::Config textenc_config;
    textenc_config.seq_len = config.seq_len;
    ASSERT_OK_AND_ASSIGN(
        auto textenc_stage,
        TextEncoderStage::Create(&prompt_source,
                                 std::make_unique<FakeTokenizer>(
                                     support::TokenIds{1}),
                                 std::move(textenc_runner), textenc_config));

    auto dit_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *dit_runner,
        {{ElementType::Float32, {1, 1, 128}, 4},
         {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
         {ElementType::Float32, {1}, 4},
         {ElementType::Float32, {1, 4}, 4},
         {ElementType::Float32, {config.seq_len, 4}, 4}},
        {{ElementType::Float32, {1, 1, 128}, 4}});
    std::vector<float> seen_hidden(128, 0.0f);
    EXPECT_CALL(*dit_runner, Run(absl::string_view(""), _, _))
        .WillOnce([&](absl::string_view, absl::Span<const TensorBuffer> inputs,
                      absl::Span<const TensorBuffer> outputs) {
          EXPECT_TRUE(const_cast<TensorBuffer&>(inputs[0])
                          .Read<float>(absl::MakeSpan(seen_hidden))
                          .HasValue());
          std::vector<float> zero_vel(128, 0.0f);
          EXPECT_TRUE(const_cast<TensorBuffer&>(outputs[0])
                          .Write<float>(zero_vel)
                          .HasValue());
          return absl::OkStatus();
        });
    ASSERT_OK_AND_ASSIGN(
        auto denoiser_stage,
        Flux2DenoiserStage::Create(textenc_stage.get(), config,
                                   std::move(dit_runner)));

    ASSERT_OK(prompt_source.PushPrompt("seed zero bonsai"));
    ASSERT_OK(textenc_stage->Schedule());
    ASSERT_OK(denoiser_stage->Schedule());
    ASSERT_OK_AND_ASSIGN(auto out, denoiser_stage->GetOutput());
    EXPECT_EQ(out.metadata.seed, 0);
    ASSERT_TRUE(out.timing.has_value());
    EXPECT_EQ(out.timing->seed, 0);
    EXPECT_EQ(seen_hidden, expected_seed0);
    EXPECT_EQ(out.packed_latents, expected_seed0);
  }

  // 3. KleinDenoiserStage honours explicit seed=0 even when config.default_seed
  // is 42.
  {
    Flux2ModelConfig config;
    config.is_klein = true;
    config.seq_len = 8;
    config.prompt_dim = 12;
    config.img_size = 16;
    config.packed_ch = 128;
    config.steps = 1;
    config.default_seed = 42;
    constexpr int kHiddenDim = 4;
    constexpr int kNumHeads = 2;
    constexpr int kQwenHeadDim = 4;
    constexpr int kDitHiddenDim = 8;
    constexpr int kDitHeadDim = 128;
    const int kJointTokens = config.seq_len + 1;

    std::vector<uint16_t> embed_u16(1024 * kHiddenDim, 0x3800);
    absl::string_view embed_table_bytes(
        reinterpret_cast<const char*>(embed_u16.data()),
        embed_u16.size() * sizeof(uint16_t));
    PushPromptSource prompt_source(ImageGenInputMetadata{
        .width = 16,
        .height = 16,
        .num_inference_steps = 1,
        .seed = 0,
        .has_explicit_seed = true});

    std::array<std::unique_ptr<LiteRtRunner>, 3> textenc_runners;
    for (int i = 0; i < 3; ++i) {
      auto runner = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *runner,
          {{ElementType::Float32, {1, config.seq_len, kHiddenDim}, 4},
           {ElementType::Float32,
            {1, kNumHeads, config.seq_len, config.seq_len},
            4},
           {ElementType::Float32, {1, config.seq_len, kQwenHeadDim}, 4},
           {ElementType::Float32, {1, config.seq_len, kQwenHeadDim}, 4}},
          {{ElementType::Float32, {1, config.seq_len, kHiddenDim}, 4}});
      EXPECT_CALL(*runner, Run(absl::string_view(""), _, _))
          .WillOnce([&](absl::string_view, absl::Span<const TensorBuffer>,
                        absl::Span<const TensorBuffer> outputs) {
            std::vector<float> zeros(config.seq_len * kHiddenDim, 0.0f);
            EXPECT_TRUE(const_cast<TensorBuffer&>(outputs[0])
                            .Write<float>(zeros)
                            .HasValue());
            return absl::OkStatus();
          });
      textenc_runners[i] = std::move(runner);
    }
    KleinTextEncoderStage::Config textenc_config;
    textenc_config.framing.seq_len = config.seq_len;
    textenc_config.framing.prefix_token_ids = {1};
    textenc_config.framing.suffix_token_ids = {2};
    textenc_config.framing.pad_token_id = 0;
    textenc_config.prompt_dim = config.prompt_dim;
    ASSERT_OK_AND_ASSIGN(
        auto textenc_stage,
        KleinTextEncoderStage::Create(
            &prompt_source,
            std::make_unique<FakeTokenizer>(support::TokenIds{10}),
            std::move(textenc_runners), embed_table_bytes, textenc_config));

    auto write_zeros = [](absl::string_view, absl::Span<const TensorBuffer>,
                          absl::Span<const TensorBuffer> outputs) {
      for (const auto& out_const : outputs) {
        auto& out = const_cast<TensorBuffer&>(out_const);
        auto sz = out.PackedSize();
        EXPECT_TRUE(sz.HasValue());
        std::vector<float> zeros(*sz / sizeof(float), 0.0f);
        EXPECT_TRUE(out.Write<float>(zeros).HasValue());
      }
      return absl::OkStatus();
    };

    KleinDenoiserStage::Runners dit_runners;
    std::vector<float> seen_hidden(128, 0.0f);
    auto init_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *init_runner,
        {{ElementType::Float32, {1, 1, config.packed_ch}, 4},
         {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
         {ElementType::Float32, {1}, 4}},
        {{ElementType::Float32, {1, 1, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
         {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
         {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4},
         {ElementType::Float32, {1, kDitHiddenDim}, 4}});
    EXPECT_CALL(*init_runner, Run(absl::string_view(""), _, _))
        .WillOnce([&](absl::string_view, absl::Span<const TensorBuffer> inputs,
                      absl::Span<const TensorBuffer> outputs) {
          EXPECT_TRUE(const_cast<TensorBuffer&>(inputs[0])
                          .Read<float>(absl::MakeSpan(seen_hidden))
                          .HasValue());
          return write_zeros("", inputs, outputs);
        });
    dit_runners.initial = std::move(init_runner);

    for (int i = 0; i < 2; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, 1, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, 1, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _)).WillOnce(write_zeros);
      dit_runners.double_blocks[i] = std::move(r);
    }
    for (int i = 0; i < 4; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _)).WillOnce(write_zeros);
      dit_runners.single_blocks[i] = std::move(r);
    }
    auto final_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *final_runner,
        {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, kDitHiddenDim}, 4}},
        {{ElementType::Float32, {1, 1, config.packed_ch}, 4}});
    EXPECT_CALL(*final_runner, Run(absl::string_view(""), _, _))
        .WillOnce(write_zeros);
    dit_runners.final_stage = std::move(final_runner);

    ASSERT_OK_AND_ASSIGN(
        auto denoiser_stage,
        KleinDenoiserStage::Create(textenc_stage.get(), config,
                                   std::move(dit_runners)));
    ASSERT_OK(prompt_source.PushPrompt("seed zero klein"));
    ASSERT_OK(textenc_stage->Schedule());
    ASSERT_OK(denoiser_stage->Schedule());
    ASSERT_OK_AND_ASSIGN(auto out, denoiser_stage->GetOutput());
    EXPECT_EQ(out.metadata.seed, 0);
    ASSERT_TRUE(out.timing.has_value());
    EXPECT_EQ(out.timing->seed, 0);
    EXPECT_EQ(seen_hidden, expected_seed0);
    EXPECT_EQ(out.packed_latents, expected_seed0);
  }
}

std::string MakeTestNpyV1Float32(absl::Span<const int64_t> shape,
                                 absl::Span<const float> data) {
  std::string shape_str = "(";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) shape_str.append(", ");
    shape_str.append(std::to_string(shape[i]));
  }
  if (shape.size() == 1) shape_str.push_back(',');
  shape_str.push_back(')');
  std::string dict =
      "{'descr': '<f4', 'fortran_order': False, 'shape': " + shape_str + ", }";
  const size_t pad = (64 - ((10 + dict.size() + 1) % 64)) % 64;
  dict.append(pad, ' ');
  dict.push_back('\n');
  std::string out("\x93NUMPY\x01\x00", 8);
  const uint16_t hlen = static_cast<uint16_t>(dict.size());
  out.push_back(static_cast<char>(hlen & 0xFF));
  out.push_back(static_cast<char>((hlen >> 8) & 0xFF));
  out.append(dict);
  if (!data.empty()) {
    out.append(reinterpret_cast<const char*>(data.data()),
               data.size() * sizeof(float));
  }
  return out;
}

class MutablePromptSource : public PromptSource {
 public:
  void Push(Text2ImagePrompt prompt) { PushOutput(std::move(prompt)); }
  void Finish() override {}

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override {
    SetState(State::kIdle);
    return absl::OkStatus();
  }
};

TEST_F(Flux2StagesTest,
       InitLatentPathInjectsTransposedSliceIntoKleinAndBonsaiDenoisers) {
  // Grid G=2 (img_size=32, 4 spatial tokens), K=3 slices using an RNG-free
  // index pattern: x[k,p,i,j] = k*524288 + p*4096 + i*64 + j.
  constexpr int kK = 3;
  constexpr int kC = 128;
  constexpr int kGrid = 2;
  constexpr int kTokens = kGrid * kGrid;
  constexpr int kLatentElems = kTokens * kC;
  std::vector<float> npy_data(static_cast<size_t>(kK) * kLatentElems);
  for (int k = 0; k < kK; ++k) {
    for (int p = 0; p < kC; ++p) {
      for (int i = 0; i < kGrid; ++i) {
        for (int j = 0; j < kGrid; ++j) {
          const size_t idx =
              (((static_cast<size_t>(k) * kC + p) * kGrid + i) * kGrid) + j;
          npy_data[idx] =
              static_cast<float>(k * 524288 + p * 4096 + i * 64 + j);
        }
      }
    }
  }

  const std::filesystem::path dir =
      std::filesystem::path(::testing::TempDir()) / "flux2_init_latent_test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  absl::Cleanup rm_dir = [&] { std::filesystem::remove_all(dir); };
  const std::filesystem::path npy_path = dir / "latents_k3_g2.npy";
  {
    const std::string bytes =
        MakeTestNpyV1Float32({kK, kC, kGrid, kGrid}, npy_data);
    std::ofstream f(npy_path, std::ios::binary);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(f.good());
  }

  ASSERT_OK_AND_ASSIGN(const NpyFloat32Array loaded,
                       ReadNpyFloat32File(npy_path.string()));
  // Image 4 wraps modulo K=3 to slice k=1.
  ASSERT_OK_AND_ASSIGN(const absl::Span<const float> slice1,
                       GetInitLatentNpySlice(loaded, /*image_index=*/4));
  InitLatentTensor init_tensor{
      .source_shape = loaded.shape,
      .channels = kC,
      .grid_h = kGrid,
      .grid_w = kGrid,
      .nchw_data = std::make_shared<const std::vector<float>>(slice1.begin(),
                                                              slice1.end()),
  };
  std::vector<float> expected_packed(kLatentElems);
  for (int h = 0; h < kGrid; ++h) {
    for (int w = 0; w < kGrid; ++w) {
      for (int p = 0; p < kC; ++p) {
        expected_packed[static_cast<size_t>(h * kGrid + w) * kC + p] =
            static_cast<float>(1 * 524288 + p * 4096 + h * 64 + w);
      }
    }
  }

  // 1. Bonsai Flux2DenoiserStage uses transposed slice, echoes requested seed,
  // and rejects mismatched shape with InvalidArgument.
  {
    Flux2ModelConfig config;
    config.seq_len = 16;
    config.prompt_dim = 8;
    config.img_size = 32;
    config.packed_ch = kC;
    config.steps = 1;
    config.default_seed = 42;

    MutablePromptSource prompt_source;
    auto text_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *text_runner,
        {{ElementType::Int32, {1, config.seq_len}, 4},
         {ElementType::Int32, {1, config.seq_len}, 4}},
        {{ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4}});
    EXPECT_CALL(*text_runner, Run(absl::string_view(""), _, _))
        .Times(2)
        .WillRepeatedly([&](absl::string_view, absl::Span<const TensorBuffer>,
                            absl::Span<const TensorBuffer> outputs) {
          std::vector<float> zeros(config.seq_len * config.prompt_dim, 0.0f);
          EXPECT_TRUE(const_cast<TensorBuffer&>(outputs[0])
                          .Write<float>(zeros)
                          .HasValue());
          return absl::OkStatus();
        });
    TextEncoderStage::Config te_cfg;
    te_cfg.seq_len = config.seq_len;
    ASSERT_OK_AND_ASSIGN(
        auto textenc_stage,
        TextEncoderStage::Create(
            &prompt_source,
            std::make_unique<FakeTokenizer>(support::TokenIds{1}),
            std::move(text_runner), te_cfg));

    std::vector<float> seen_hidden(kLatentElems, 0.0f);
    auto dit_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *dit_runner,
        {{ElementType::Float32, {1, kTokens, kC}, 4},
         {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
         {ElementType::Float32, {1}, 4},
         {ElementType::Float32, {1, kTokens, 4}, 4},
         {ElementType::Float32, {1, config.seq_len, 4}, 4}},
        {{ElementType::Float32, {1, kTokens, kC}, 4}});
    EXPECT_CALL(*dit_runner, Run(absl::string_view(""), _, _))
        .WillOnce([&](absl::string_view, absl::Span<const TensorBuffer> inputs,
                      absl::Span<const TensorBuffer> outputs) {
          EXPECT_TRUE(const_cast<TensorBuffer&>(inputs[0])
                          .Read<float>(absl::MakeSpan(seen_hidden))
                          .HasValue());
          std::vector<float> zero_vel(kLatentElems, 0.0f);
          EXPECT_TRUE(const_cast<TensorBuffer&>(outputs[0])
                          .Write<float>(zero_vel)
                          .HasValue());
          return absl::OkStatus();
        });
    ASSERT_OK_AND_ASSIGN(
        auto denoiser_stage,
        Flux2DenoiserStage::Create(textenc_stage.get(), config,
                                   std::move(dit_runner)));

    prompt_source.Push(Text2ImagePrompt{
        .metadata =
            ImageGenInputMetadata{
                .width = 32,
                .height = 32,
                .num_inference_steps = 1,
                .seed = 46,
                .has_explicit_seed = true,
                .init_latent = init_tensor,
            },
        .text = "init latent bonsai",
    });
    ASSERT_OK(textenc_stage->Schedule());
    ASSERT_OK(denoiser_stage->Schedule());
    ASSERT_OK_AND_ASSIGN(auto out, denoiser_stage->GetOutput());
    EXPECT_EQ(seen_hidden, expected_packed);
    EXPECT_EQ(out.packed_latents, expected_packed);
    EXPECT_EQ(out.metadata.seed, 46);
    ASSERT_TRUE(out.timing.has_value());
    EXPECT_EQ(out.timing->seed, 46);
    EXPECT_FALSE(out.metadata.init_latent.has_value());

    // Mismatched latent shape fails with InvalidArgument naming expected vs
    // actual.
    ImageGenInputMetadata wrong_meta;
    wrong_meta.init_latent = InitLatentTensor{
        .source_shape = {1, kC, 4, 4},
        .channels = kC,
        .grid_h = 4,
        .grid_w = 4,
        .nchw_data =
            std::make_shared<const std::vector<float>>(kC * 4 * 4, 0.0f),
    };
    prompt_source.Push(
        Text2ImagePrompt{.metadata = wrong_meta, .text = "bad shape bonsai"});
    ASSERT_OK(textenc_stage->Schedule());
    EXPECT_THAT(denoiser_stage->Schedule(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         testing::AllOf(HasSubstr("(K>=1, 128, 2, 2)"),
                                        HasSubstr("(1, 128, 4, 4)"))));
  }

  // 2. KleinDenoiserStage uses transposed slice on first hidden input, echoes
  // seed, and leaves unset-flag path byte-identical to RNG.
  {
    Flux2ModelConfig config;
    config.is_klein = true;
    config.seq_len = 8;
    config.prompt_dim = 12;
    config.img_size = 32;
    config.packed_ch = kC;
    config.steps = 1;
    config.default_seed = 42;
    constexpr int kHiddenDim = 4;
    constexpr int kNumHeads = 2;
    constexpr int kQwenHeadDim = 4;
    constexpr int kDitHiddenDim = 8;
    constexpr int kDitHeadDim = 128;
    const int kJointTokens = config.seq_len + kTokens;

    std::vector<uint16_t> embed_u16(1024 * kHiddenDim, 0x3800);
    absl::string_view embed_table_bytes(
        reinterpret_cast<const char*>(embed_u16.data()),
        embed_u16.size() * sizeof(uint16_t));
    MutablePromptSource prompt_source;

    std::array<std::unique_ptr<LiteRtRunner>, 3> textenc_runners;
    for (int i = 0; i < 3; ++i) {
      auto runner = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *runner,
          {{ElementType::Float32, {1, config.seq_len, kHiddenDim}, 4},
           {ElementType::Float32,
            {1, kNumHeads, config.seq_len, config.seq_len},
            4},
           {ElementType::Float32, {1, config.seq_len, kQwenHeadDim}, 4},
           {ElementType::Float32, {1, config.seq_len, kQwenHeadDim}, 4}},
          {{ElementType::Float32, {1, config.seq_len, kHiddenDim}, 4}});
      EXPECT_CALL(*runner, Run(absl::string_view(""), _, _))
          .Times(2)
          .WillRepeatedly([&](absl::string_view, absl::Span<const TensorBuffer>,
                              absl::Span<const TensorBuffer> outputs) {
            std::vector<float> zeros(config.seq_len * kHiddenDim, 0.0f);
            EXPECT_TRUE(const_cast<TensorBuffer&>(outputs[0])
                            .Write<float>(zeros)
                            .HasValue());
            return absl::OkStatus();
          });
      textenc_runners[i] = std::move(runner);
    }
    KleinTextEncoderStage::Config textenc_config;
    textenc_config.framing.seq_len = config.seq_len;
    textenc_config.framing.prefix_token_ids = {1};
    textenc_config.framing.suffix_token_ids = {2};
    textenc_config.framing.pad_token_id = 0;
    textenc_config.prompt_dim = config.prompt_dim;
    ASSERT_OK_AND_ASSIGN(
        auto textenc_stage,
        KleinTextEncoderStage::Create(
            &prompt_source,
            std::make_unique<FakeTokenizer>(support::TokenIds{10}),
            std::move(textenc_runners), embed_table_bytes, textenc_config));

    auto write_zeros = [](absl::string_view, absl::Span<const TensorBuffer>,
                          absl::Span<const TensorBuffer> outputs) {
      for (const auto& out_const : outputs) {
        auto& out = const_cast<TensorBuffer&>(out_const);
        auto sz = out.PackedSize();
        EXPECT_TRUE(sz.HasValue());
        std::vector<float> zeros(*sz / sizeof(float), 0.0f);
        EXPECT_TRUE(out.Write<float>(zeros).HasValue());
      }
      return absl::OkStatus();
    };

    KleinDenoiserStage::Runners dit_runners;
    std::vector<std::vector<float>> seen_hiddens;
    auto init_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *init_runner,
        {{ElementType::Float32, {1, kTokens, kC}, 4},
         {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
         {ElementType::Float32, {1}, 4}},
        {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
         {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
         {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4},
         {ElementType::Float32, {1, kDitHiddenDim}, 4}});
    EXPECT_CALL(*init_runner, Run(absl::string_view(""), _, _))
        .Times(2)
        .WillRepeatedly([&](absl::string_view,
                            absl::Span<const TensorBuffer> inputs,
                            absl::Span<const TensorBuffer> outputs) {
          std::vector<float> buf(kLatentElems, 0.0f);
          EXPECT_TRUE(const_cast<TensorBuffer&>(inputs[0])
                          .Read<float>(absl::MakeSpan(buf))
                          .HasValue());
          seen_hiddens.push_back(std::move(buf));
          return write_zeros("", inputs, outputs);
        });
    dit_runners.initial = std::move(init_runner);

    for (int i = 0; i < 2; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(2)
          .WillRepeatedly(write_zeros);
      dit_runners.double_blocks[i] = std::move(r);
    }
    for (int i = 0; i < 4; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(2)
          .WillRepeatedly(write_zeros);
      dit_runners.single_blocks[i] = std::move(r);
    }
    auto final_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *final_runner,
        {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, kDitHiddenDim}, 4}},
        {{ElementType::Float32, {1, kTokens, kC}, 4}});
    EXPECT_CALL(*final_runner, Run(absl::string_view(""), _, _))
        .Times(2)
        .WillRepeatedly(write_zeros);
    dit_runners.final_stage = std::move(final_runner);

    ASSERT_OK_AND_ASSIGN(
        auto denoiser_stage,
        KleinDenoiserStage::Create(textenc_stage.get(), config,
                                   std::move(dit_runners)));

    // Run 1: with init_latent (slice k=1).
    prompt_source.Push(Text2ImagePrompt{
        .metadata =
            ImageGenInputMetadata{
                .width = 32,
                .height = 32,
                .num_inference_steps = 1,
                .seed = 46,
                .has_explicit_seed = true,
                .init_latent = init_tensor,
            },
        .text = "init latent klein",
    });
    ASSERT_OK(textenc_stage->Schedule());
    ASSERT_OK(denoiser_stage->Schedule());
    ASSERT_OK_AND_ASSIGN(auto out1, denoiser_stage->GetOutput());
    ASSERT_EQ(seen_hiddens.size(), 1);
    EXPECT_EQ(seen_hiddens[0], expected_packed);
    EXPECT_EQ(out1.packed_latents, expected_packed);
    EXPECT_EQ(out1.metadata.seed, 46);
    ASSERT_TRUE(out1.timing.has_value());
    EXPECT_EQ(out1.timing->seed, 46);

    // Run 2: without init_latent -> byte-identical to SampleGaussianLatents.
    prompt_source.Push(Text2ImagePrompt{
        .metadata =
            ImageGenInputMetadata{
                .width = 32,
                .height = 32,
                .num_inference_steps = 1,
                .seed = 46,
                .has_explicit_seed = true,
            },
        .text = "rng fallback klein",
    });
    ASSERT_OK(textenc_stage->Schedule());
    ASSERT_OK(denoiser_stage->Schedule());
    ASSERT_OK_AND_ASSIGN(auto out2, denoiser_stage->GetOutput());
    ASSERT_EQ(seen_hiddens.size(), 2);
    const std::vector<float> expected_rng =
        SampleGaussianLatents(kLatentElems, 46);
    ASSERT_EQ(seen_hiddens[1].size(), expected_rng.size());
    const auto* seen_bytes =
        reinterpret_cast<const uint8_t*>(seen_hiddens[1].data());
    const auto* expected_bytes =
        reinterpret_cast<const uint8_t*>(expected_rng.data());
    EXPECT_TRUE(std::equal(
        seen_bytes, seen_bytes + seen_hiddens[1].size() * sizeof(float),
        expected_bytes));
    EXPECT_EQ(out2.packed_latents, expected_rng);
  }
}

TEST_F(Flux2StagesTest, KleinR512AndR1024MetadataEndToEndWithFakeGraphs) {
  // Verifies R512 (img_size=512, seq_len=512) and R1024 (img_size=1024,
  // seq_len=512) run end-to-end across KleinTextEncoderStage,
  // KleinDenoiserStage, and Flux2VaeDecoderStage with no code changes.
  for (const int img_size : {512, 1024}) {
    lm::proto::Flux2Klein proto;
    auto* params = proto.mutable_flux2_params();
    params->set_img_size(img_size);
    params->set_seq_len(512);
    params->set_packed_ch(128);
    params->set_prompt_dim(12);
    params->set_default_steps(1);

    Flux2ModelConfig config;
    ASSERT_OK(PopulateFlux2ConfigFromProto(proto, config));
    ASSERT_TRUE(config.is_klein);
    ASSERT_EQ(config.img_size, img_size);
    ASSERT_EQ(config.seq_len, 512);

    const int grid = img_size / 16;
    const int tokens = grid * grid;
    const int joint_tokens = config.seq_len + tokens;
    const int latent_h = img_size / 8;
    constexpr int kHiddenDim = 4;
    constexpr int kNumHeads = 1;
    constexpr int kQwenHeadDim = 4;
    constexpr int kDitHiddenDim = 8;
    constexpr int kDitHeadDim = 8;

    std::vector<uint16_t> embed_u16(64 * kHiddenDim, 0x3800);
    absl::string_view embed_table_bytes(
        reinterpret_cast<const char*>(embed_u16.data()),
        embed_u16.size() * sizeof(uint16_t));
    PushPromptSource prompt_source(ImageGenInputMetadata{
        .width = img_size,
        .height = img_size,
        .num_inference_steps = 1,
        .seed = 42,
        .has_explicit_seed = true});

    auto write_zeros = [](absl::string_view, absl::Span<const TensorBuffer>,
                          absl::Span<const TensorBuffer> outputs) {
      for (const auto& out_const : outputs) {
        auto& out = const_cast<TensorBuffer&>(out_const);
        auto sz = out.PackedSize();
        EXPECT_TRUE(sz.HasValue());
        std::vector<float> zeros(*sz / sizeof(float), 0.0f);
        EXPECT_TRUE(out.Write<float>(zeros).HasValue());
      }
      return absl::OkStatus();
    };

    std::array<std::unique_ptr<LiteRtRunner>, 3> textenc_runners;
    for (int i = 0; i < 3; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, config.seq_len, kHiddenDim}, 4},
           {ElementType::Float32,
            {1, kNumHeads, config.seq_len, config.seq_len},
            4},
           {ElementType::Float32, {1, config.seq_len, kQwenHeadDim}, 4},
           {ElementType::Float32, {1, config.seq_len, kQwenHeadDim}, 4}},
          {{ElementType::Float32, {1, config.seq_len, kHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _)).WillOnce(write_zeros);
      textenc_runners[i] = std::move(r);
    }
    KleinTextEncoderStage::Config te_cfg;
    te_cfg.framing.seq_len = config.seq_len;
    te_cfg.framing.prefix_token_ids = {1};
    te_cfg.framing.suffix_token_ids = {2};
    te_cfg.framing.pad_token_id = 0;
    te_cfg.prompt_dim = config.prompt_dim;
    ASSERT_OK_AND_ASSIGN(
        auto textenc_stage,
        KleinTextEncoderStage::Create(
            &prompt_source,
            std::make_unique<FakeTokenizer>(support::TokenIds{10, 11}),
            std::move(textenc_runners), embed_table_bytes, te_cfg));

    KleinDenoiserStage::Runners dit_runners;
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, tokens, config.packed_ch}, 4},
           {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
           {ElementType::Float32, {1}, 4}},
          {{ElementType::Float32, {1, tokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _)).WillOnce(write_zeros);
      dit_runners.initial = std::move(r);
    }
    for (int i = 0; i < 2; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, tokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, joint_tokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, joint_tokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, tokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _)).WillOnce(write_zeros);
      dit_runners.double_blocks[i] = std::move(r);
    }
    for (int i = 0; i < 4; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, joint_tokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, joint_tokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, joint_tokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, joint_tokens, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _)).WillOnce(write_zeros);
      dit_runners.single_blocks[i] = std::move(r);
    }
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, joint_tokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, tokens, config.packed_ch}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _)).WillOnce(write_zeros);
      dit_runners.final_stage = std::move(r);
    }
    ASSERT_OK_AND_ASSIGN(
        auto denoiser_stage,
        KleinDenoiserStage::Create(textenc_stage.get(), config,
                                   std::move(dit_runners)));

    auto vae_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *vae_runner,
        {{ElementType::Float32, {1, 32, latent_h, latent_h}, 4}},
        {{ElementType::Float32, {1, 3, img_size, img_size}, 4}});
    EXPECT_CALL(*vae_runner, Run(absl::string_view(""), _, _))
        .WillOnce(write_zeros);
    ASSERT_OK_AND_ASSIGN(
        auto vae_stage,
        Flux2VaeDecoderStage::Create(denoiser_stage.get(), config,
                                     std::move(vae_runner)));

    ASSERT_OK(prompt_source.PushPrompt("high-res klein test"));
    ASSERT_OK(textenc_stage->Schedule());
    ASSERT_OK(denoiser_stage->Schedule());
    ASSERT_OK(vae_stage->Schedule());
    ASSERT_OK_AND_ASSIGN(auto out, vae_stage->GetOutput());
    const auto& img = std::get<ImageOutput>(out);
    EXPECT_EQ(img.width, img_size);
    EXPECT_EQ(img.height, img_size);
    EXPECT_EQ(img.channels, 3);
    EXPECT_EQ(img.rgb_data.size(),
              static_cast<size_t>(3) * img_size * img_size);
    ASSERT_TRUE(img.timing.has_value());
    EXPECT_EQ(img.timing->img_size, img_size);
    EXPECT_EQ(img.timing->steps, 1);
    EXPECT_EQ(img.timing->seed, 42);
  }
}

TEST(Flux2FactoryTest, EarlySizeMismatchRejectsBeforeAnyGraphCompilation) {
  const std::filesystem::path dir =
      std::filesystem::path(::testing::TempDir()) / "flux2_early_size_test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  absl::Cleanup rm_dir = [&] { std::filesystem::remove_all(dir); };

  const std::string tiny_tflite = BuildMinimalTfliteModelBuffer(
      {TestTensorSpec{.name = "x", .dims = {1, 2}}},
      {TestTensorSpec{
          .name = "y", .dims = {1, 2}, .float_values = {0.f, 0.f}}});

  // 1. Klein bundle with static img_size = 256.
  const std::filesystem::path klein_bundle = dir / "klein_256.litertlm";
  {
    lm::proto::Text2ImageMetadata meta;
    meta.mutable_image_gen_model_type()
        ->mutable_flux2_klein()
        ->mutable_flux2_params()
        ->set_img_size(256);
    TestBundleSection meta_sec{
        .data_type = lm::schema::AnySectionDataType_Text2ImageMetadataProto,
        .bytes = meta.SerializeAsString(),
    };
    std::vector<TestBundleSection> sections = {
        meta_sec,
        MakeGenericBinarySection("qwen_embed_fp16.bin", std::string(16, '\0')),
        MakeTfLiteModelSection("tf_lite_text_encoder_0", tiny_tflite),
        MakeTfLiteModelSection("tf_lite_text_encoder_1", tiny_tflite),
        MakeTfLiteModelSection("tf_lite_text_encoder_2", tiny_tflite),
        MakeTfLiteModelSection("tf_lite_diffusion_transformer_initial",
                               tiny_tflite),
        MakeTfLiteModelSection("tf_lite_diffusion_transformer_double_block_0",
                               tiny_tflite),
        MakeTfLiteModelSection("tf_lite_diffusion_transformer_double_block_1",
                               tiny_tflite),
        MakeTfLiteModelSection("tf_lite_diffusion_transformer_single_block_0",
                               tiny_tflite),
        MakeTfLiteModelSection("tf_lite_diffusion_transformer_single_block_1",
                               tiny_tflite),
        MakeTfLiteModelSection("tf_lite_diffusion_transformer_single_block_2",
                               tiny_tflite),
        MakeTfLiteModelSection("tf_lite_diffusion_transformer_single_block_3",
                               tiny_tflite),
        MakeTfLiteModelSection("tf_lite_diffusion_transformer_final",
                               tiny_tflite),
        MakeTfLiteModelSection("tf_lite_image_decoder", tiny_tflite),
    };
    ASSERT_OK(WriteLitertLmTestBundle(klein_bundle, sections));
  }

  // 2. Bonsai bundle with static img_size = 256.
  const std::filesystem::path bonsai_bundle = dir / "bonsai_256.litertlm";
  {
    lm::proto::Text2ImageMetadata meta;
    meta.mutable_image_gen_model_type()
        ->mutable_bonsai_flux2()
        ->mutable_flux2_params()
        ->set_img_size(256);
    TestBundleSection meta_sec{
        .data_type = lm::schema::AnySectionDataType_Text2ImageMetadataProto,
        .bytes = meta.SerializeAsString(),
    };
    std::vector<TestBundleSection> sections = {
        meta_sec,
        MakeTfLiteModelSection("tf_lite_text_encoder", tiny_tflite),
        MakeTfLiteModelSection("tf_lite_image_denoiser", tiny_tflite),
        MakeTfLiteModelSection("tf_lite_image_decoder", tiny_tflite),
    };
    ASSERT_OK(WriteLitertLmTestBundle(bonsai_bundle, sections));
  }

  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  auto shared_env = std::make_shared<Environment>(std::move(*env));

  for (const bool is_klein : {true, false}) {
    const std::filesystem::path& bundle =
        is_klein ? klein_bundle : bonsai_bundle;
    const int expected_graphs = is_klein ? 12 : 3;
    ASSERT_OK_AND_ASSIGN(auto lm_res, CreateLmModelResources(bundle.string()));

    // Mismatched square --img_size=512 fails with InvalidArgument naming both
    // 512 and 256, with ZERO compile calls.
    {
      auto resources = std::make_shared<ModelResources>(shared_env);
      resources->SetLmModelResources(lm_res);
      Flux2ModelConfig cfg;
      cfg.is_klein = is_klein;
      lm::proto::Text2ImageSessionConfig session_cfg;
      session_cfg.set_width(512);
      session_cfg.set_height(512);
      int compile_calls = 0;
      EXPECT_THAT(
          InitFlux2ResourcesForTesting(
              cfg, bundle.string(), ":nocache", lm::Backend::CPU, 1,
              *shared_env, *resources, false, "", false,
              [&](::litert::Environment&, const ModelOptions&,
                  absl::string_view, absl::string_view,
                  ModelResources&) -> absl::StatusOr<bool> {
                ++compile_calls;
                return true;
              },
              &session_cfg),
          StatusIs(absl::StatusCode::kInvalidArgument,
                   testing::AllOf(HasSubstr("512"), HasSubstr("256"))));
      EXPECT_EQ(compile_calls, 0);
    }

    // Non-square session dims fail with InvalidArgument naming both sizes and
    // ZERO compile calls.
    {
      auto resources = std::make_shared<ModelResources>(shared_env);
      resources->SetLmModelResources(lm_res);
      Flux2ModelConfig cfg;
      cfg.is_klein = is_klein;
      lm::proto::Text2ImageSessionConfig session_cfg;
      session_cfg.set_width(512);
      session_cfg.set_height(256);
      int compile_calls = 0;
      EXPECT_THAT(
          InitFlux2ResourcesForTesting(
              cfg, bundle.string(), ":nocache", lm::Backend::CPU, 1,
              *shared_env, *resources, false, "", false,
              [&](::litert::Environment&, const ModelOptions&,
                  absl::string_view, absl::string_view,
                  ModelResources&) -> absl::StatusOr<bool> {
                ++compile_calls;
                return true;
              },
              &session_cfg),
          StatusIs(absl::StatusCode::kInvalidArgument,
                   testing::AllOf(HasSubstr("512x256"), HasSubstr("256x256"))));
      EXPECT_EQ(compile_calls, 0);
    }

    // Unset (0) and matching (256) sizes proceed to compile all graphs.
    for (const int req_size : {0, 256}) {
      auto resources = std::make_shared<ModelResources>(shared_env);
      resources->SetLmModelResources(lm_res);
      Flux2ModelConfig cfg;
      cfg.is_klein = is_klein;
      lm::proto::Text2ImageSessionConfig session_cfg;
      if (req_size > 0) {
        session_cfg.set_width(req_size);
        session_cfg.set_height(req_size);
      }
      int compile_calls = 0;
      ASSERT_OK(InitFlux2ResourcesForTesting(
          cfg, bundle.string(), ":nocache", lm::Backend::CPU, 1, *shared_env,
          *resources, false, "", false,
          [&](::litert::Environment&, const ModelOptions&, absl::string_view,
              absl::string_view, ModelResources&) -> absl::StatusOr<bool> {
            ++compile_calls;
            return true;
          },
          &session_cfg));
      EXPECT_EQ(compile_calls, expected_graphs);
    }
  }
}

TEST(Flux2FactoryTest, ValidateFlux2SessionImageSizeRejectsMismatchedProto) {
  Flux2ModelConfig cfg;
  cfg.img_size = 512;
  lm::proto::Text2ImageMetadata wrong_proto;
  EXPECT_THAT(ValidateFlux2SessionImageSize(cfg, &wrong_proto),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Text2ImageSessionConfig")));
}

TEST_F(Flux2StagesTest,
       InitLatentThroughFakeIdentityDenoiserWritesMatchingFinalLatentNpy) {
  // Init file (K=3, 128, G=2, G=2) -> fake identity denoiser (velocity=0,
  // so final packed latents == init packed latents before BN/unpatchify) ->
  // VaeDecoderStage with capture_final_latent=true -> NPY 1.0 file equals
  // slice k bit for bit; when capture_final_latent=false, final_latent is
  // unset.
  constexpr int kK = 3;
  constexpr int kC = 128;
  constexpr int kGrid = 2;
  constexpr int kImgSize = kGrid * 16;  // 32
  constexpr int kTokens = kGrid * kGrid;
  constexpr int kLatentElems = kTokens * kC;

  std::vector<float> npy_data(static_cast<size_t>(kK) * kLatentElems);
  for (int k = 0; k < kK; ++k) {
    for (int p = 0; p < kC; ++p) {
      for (int i = 0; i < kGrid; ++i) {
        for (int j = 0; j < kGrid; ++j) {
          const size_t idx =
              (((static_cast<size_t>(k) * kC + p) * kGrid + i) * kGrid) + j;
          npy_data[idx] =
              static_cast<float>(k * 524288 + p * 4096 + i * 64 + j);
        }
      }
    }
  }

  const std::filesystem::path dir =
      std::filesystem::path(::testing::TempDir()) / "flux2_final_latent_test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  absl::Cleanup rm_dir = [&] { std::filesystem::remove_all(dir); };
  const std::filesystem::path init_path = dir / "init_k3.npy";
  const std::filesystem::path final_path = dir / "final_k1.npy";
  ASSERT_OK(WriteNpyV1Float32File(init_path.string(), {kK, kC, kGrid, kGrid},
                                  npy_data));
  ASSERT_OK_AND_ASSIGN(const NpyFloat32Array init_npy,
                       ReadNpyFloat32File(init_path.string()));
  // Slice for image 4 -> k = 4 % 3 = 1.
  ASSERT_OK_AND_ASSIGN(const absl::Span<const float> expected_slice_k1,
                       GetInitLatentNpySlice(init_npy, /*image_index=*/4));

  Flux2ModelConfig config;
  config.is_klein = true;
  config.seq_len = 8;
  config.prompt_dim = 12;
  config.img_size = kImgSize;
  config.packed_ch = kC;
  config.steps = 2;
  constexpr int kHiddenDim = 4;
  constexpr int kNumHeads = 2;
  constexpr int kQwenHeadDim = 4;
  constexpr int kDitHiddenDim = 8;
  constexpr int kDitHeadDim = 8;
  const int kJointTokens = config.seq_len + kTokens;
  const int kLatentH = kImgSize / 8;

  std::vector<uint16_t> embed_u16(1024 * kHiddenDim, 0x3800);
  absl::string_view embed_table_bytes(
      reinterpret_cast<const char*>(embed_u16.data()),
      embed_u16.size() * sizeof(uint16_t));
  MutablePromptSource prompt_source;

  auto write_zeros = [](absl::string_view, absl::Span<const TensorBuffer>,
                        absl::Span<const TensorBuffer> outputs) {
    for (const auto& out_const : outputs) {
      auto& out = const_cast<TensorBuffer&>(out_const);
      auto sz = out.PackedSize();
      EXPECT_TRUE(sz.HasValue());
      std::vector<float> zeros(*sz / sizeof(float), 0.0f);
      EXPECT_TRUE(out.Write<float>(zeros).HasValue());
    }
    return absl::OkStatus();
  };

  std::array<std::unique_ptr<LiteRtRunner>, 3> textenc_runners;
  for (int i = 0; i < 3; ++i) {
    auto r = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *r,
        {{ElementType::Float32, {1, config.seq_len, kHiddenDim}, 4},
         {ElementType::Float32,
          {1, kNumHeads, config.seq_len, config.seq_len},
          4},
         {ElementType::Float32, {1, config.seq_len, kQwenHeadDim}, 4},
         {ElementType::Float32, {1, config.seq_len, kQwenHeadDim}, 4}},
        {{ElementType::Float32, {1, config.seq_len, kHiddenDim}, 4}});
    EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
        .Times(2)
        .WillRepeatedly(write_zeros);
    textenc_runners[i] = std::move(r);
  }
  KleinTextEncoderStage::Config te_cfg;
  te_cfg.framing.seq_len = config.seq_len;
  te_cfg.framing.prefix_token_ids = {1};
  te_cfg.framing.suffix_token_ids = {2};
  te_cfg.framing.pad_token_id = 0;
  te_cfg.prompt_dim = config.prompt_dim;
  ASSERT_OK_AND_ASSIGN(
      auto textenc_stage,
      KleinTextEncoderStage::Create(
          &prompt_source, std::make_unique<FakeTokenizer>(support::TokenIds{5}),
          std::move(textenc_runners), embed_table_bytes, te_cfg));

  KleinDenoiserStage::Runners dit_runners;
  {
    auto r = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *r,
        {{ElementType::Float32, {1, kTokens, kC}, 4},
         {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
         {ElementType::Float32, {1}, 4}},
        {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
         {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
         {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4},
         {ElementType::Float32, {1, kDitHiddenDim}, 4}});
    EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
        .Times(4)
        .WillRepeatedly(write_zeros);
    dit_runners.initial = std::move(r);
  }
  for (int i = 0; i < 2; ++i) {
    auto r = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *r,
        {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
         {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
         {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
         {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4}},
        {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4}});
    EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
        .Times(4)
        .WillRepeatedly(write_zeros);
    dit_runners.double_blocks[i] = std::move(r);
  }
  for (int i = 0; i < 4; ++i) {
    auto r = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *r,
        {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
         {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
         {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4}},
        {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4}});
    EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
        .Times(4)
        .WillRepeatedly(write_zeros);
    dit_runners.single_blocks[i] = std::move(r);
  }
  {
    auto r = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(
        *r,
        {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
         {ElementType::Float32, {1, kDitHiddenDim}, 4}},
        {{ElementType::Float32, {1, kTokens, kC}, 4}});
    EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
        .Times(4)
        .WillRepeatedly(write_zeros);
    dit_runners.final_stage = std::move(r);
  }
  ASSERT_OK_AND_ASSIGN(
      auto denoiser_stage,
      KleinDenoiserStage::Create(textenc_stage.get(), config,
                                 std::move(dit_runners)));

  auto vae_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *vae_runner, {{ElementType::Float32, {1, 32, kLatentH, kLatentH}, 4}},
      {{ElementType::Float32, {1, 3, kImgSize, kImgSize}, 4}});
  EXPECT_CALL(*vae_runner, Run(absl::string_view(""), _, _))
      .Times(2)
      .WillRepeatedly(write_zeros);
  ASSERT_OK_AND_ASSIGN(
      auto vae_stage,
      Flux2VaeDecoderStage::Create(denoiser_stage.get(), config,
                                   std::move(vae_runner)));

  InitLatentTensor slice1_tensor{
      .source_shape = init_npy.shape,
      .channels = kC,
      .grid_h = kGrid,
      .grid_w = kGrid,
      .nchw_data = std::make_shared<const std::vector<float>>(
          expected_slice_k1.begin(), expected_slice_k1.end()),
  };

  // Run 1: capture_final_latent = true -> final .npy equals slice k=1.
  prompt_source.Push(Text2ImagePrompt{
      .metadata =
          ImageGenInputMetadata{
              .width = kImgSize,
              .height = kImgSize,
              .num_inference_steps = 2,
              .seed = 46,
              .has_explicit_seed = true,
              .init_latent = slice1_tensor,
              .capture_final_latent = true,
          },
      .text = "identity capture",
  });
  ASSERT_OK(textenc_stage->Schedule());
  ASSERT_OK(denoiser_stage->Schedule());
  ASSERT_OK(vae_stage->Schedule());
  ASSERT_OK_AND_ASSIGN(auto out1, vae_stage->GetOutput());
  const auto& img1 = std::get<ImageOutput>(out1);
  ASSERT_TRUE(img1.final_latent.has_value());
  EXPECT_EQ(img1.final_latent->channels, kC);
  EXPECT_EQ(img1.final_latent->grid_h, kGrid);
  EXPECT_EQ(img1.final_latent->grid_w, kGrid);
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> final_nchw,
      TransposePackedLatentToNchw(img1.final_latent->packed_data, kC, kGrid,
                                  kGrid));
  ASSERT_OK(WriteNpyV1Float32File(final_path.string(), {1, kC, kGrid, kGrid},
                                  final_nchw));
  ASSERT_OK_AND_ASSIGN(const NpyFloat32Array loaded_final,
                       ReadNpyFloat32File(final_path.string()));
  EXPECT_EQ(loaded_final.shape, (std::vector<int64_t>{1, kC, kGrid, kGrid}));
  EXPECT_EQ(loaded_final.data,
            std::vector<float>(expected_slice_k1.begin(),
                               expected_slice_k1.end()));

  // Run 2: capture_final_latent = false -> final_latent stays nullopt.
  prompt_source.Push(Text2ImagePrompt{
      .metadata =
          ImageGenInputMetadata{
              .width = kImgSize,
              .height = kImgSize,
              .num_inference_steps = 2,
              .seed = 46,
              .has_explicit_seed = true,
              .init_latent = slice1_tensor,
              .capture_final_latent = false,
          },
      .text = "no capture",
  });
  ASSERT_OK(textenc_stage->Schedule());
  ASSERT_OK(denoiser_stage->Schedule());
  ASSERT_OK(vae_stage->Schedule());
  ASSERT_OK_AND_ASSIGN(auto out2, vae_stage->GetOutput());
  const auto& img2 = std::get<ImageOutput>(out2);
  EXPECT_FALSE(img2.final_latent.has_value());
}

TEST_F(Flux2StagesTest,
       KleinDeviceResidentSharesHandlesAndMatchesHostPathBitForBit) {
  const std::optional<std::string> orig_val =
      lm::GetNvidiaEnvValue(kNvidiaOmniDeviceResidentEnvVar);
  absl::Cleanup restore_env = [&] {
    RestoreEnvVar(kNvidiaOmniDeviceResidentEnvVar, orig_val);
  };

  struct RunResult {
    std::vector<float> prompt_embeds;
    std::vector<float> packed_latents;
    std::vector<std::string> call_sequence;
    std::array<LiteRtTensorBuffer, 3> te_hidden_in = {};
    std::array<LiteRtTensorBuffer, 3> te_mask_in = {};
    std::array<LiteRtTensorBuffer, 3> te_cos_in = {};
    std::array<LiteRtTensorBuffer, 3> te_sin_in = {};
    std::array<LiteRtTensorBuffer, 3> te_hidden_out = {};
    std::array<LiteRtTensorBuffer, 6> init_out = {};
    std::array<LiteRtTensorBuffer, 2> dbl_img_in = {};
    std::array<LiteRtTensorBuffer, 2> dbl_txt_in = {};
    std::array<LiteRtTensorBuffer, 2> dbl_cos_in = {};
    std::array<LiteRtTensorBuffer, 2> dbl_sin_in = {};
    std::array<LiteRtTensorBuffer, 2> dbl_mod_img_in = {};
    std::array<LiteRtTensorBuffer, 2> dbl_mod_txt_in = {};
    std::array<LiteRtTensorBuffer, 2> dbl_img_out = {};
    std::array<LiteRtTensorBuffer, 2> dbl_txt_out = {};
    std::array<LiteRtTensorBuffer, 4> sgl_joint_in = {};
    std::array<LiteRtTensorBuffer, 4> sgl_cos_in = {};
    std::array<LiteRtTensorBuffer, 4> sgl_sin_in = {};
    std::array<LiteRtTensorBuffer, 4> sgl_mod_in = {};
    std::array<LiteRtTensorBuffer, 4> sgl_joint_out = {};
    LiteRtTensorBuffer final_joint_in = nullptr;
    LiteRtTensorBuffer final_temb_in = nullptr;
    void* joint_a_ptr = nullptr;
    void* dbl1_txt_out_ptr = nullptr;
    void* dbl1_img_out_ptr = nullptr;
    bool has_joint_a_anchor = false;
  };

  auto run_pipeline =
      [&](const char* env_value, LiteRtTensorBufferType target_buf_type,
          const Environment* denoiser_env,
          const TensorBuffer* shared_joint_a = nullptr,
          bool unaligned_joint_a = false,
          bool mismatched_dbl1_shape = false) -> absl::StatusOr<RunResult> {
    if (env_value == nullptr) {
      lm::UnsetNvidiaEnvValue(kNvidiaOmniDeviceResidentEnvVar);
    } else {
      lm::SetNvidiaEnvValue(kNvidiaOmniDeviceResidentEnvVar, env_value);
    }

    Flux2ModelConfig config;
    config.is_klein = true;
    config.seq_len = 8;
    config.prompt_dim = 12;  // 3 * kHiddenDim
    config.img_size = 32;    // grid=2, tokens=4
    config.packed_ch = 128;
    config.steps = 2;
    config.default_seed = 42;
    constexpr int kHiddenDim = 4;
    constexpr int kNumHeads = 2;
    constexpr int kQwenHeadDim = 4;
    constexpr int kTokens = 4;
    constexpr int kDitHiddenDim = 8;  // txt_bytes = 8 * 8 * 4 = 256 (aligned!)
    constexpr int kDitHeadDim = 8;
    const int kJointTokens = config.seq_len + kTokens;
    const size_t kJointElems =
        static_cast<size_t>(kJointTokens) * kDitHiddenDim;

    // 256-byte aligned backing storage for `single_in[0][joint]` so
    // `TryAliasDouble1OutputsIntoJoint` passes alignment checks cleanly.
    std::vector<uint8_t> aligned_storage(kJointElems * sizeof(float) + 512, 0);
    uintptr_t raw_addr = reinterpret_cast<uintptr_t>(aligned_storage.data());
    uintptr_t aligned_addr = (raw_addr + 255) & ~uintptr_t{255};
    if (unaligned_joint_a) {
      aligned_addr += 64;
    }
    void* joint_a_backing = reinterpret_cast<void*>(aligned_addr);

    std::vector<uint16_t> embed_u16(1024 * kHiddenDim, 0x3C00);  // 1.0f
    for (size_t i = 0; i < embed_u16.size(); ++i) {
      embed_u16[i] = static_cast<uint16_t>((i % 2 == 0) ? 0x3C00 : 0x3800);
    }
    absl::string_view embed_table_bytes(
        reinterpret_cast<const char*>(embed_u16.data()),
        embed_u16.size() * sizeof(uint16_t));
    PushPromptSource prompt_source(ImageGenInputMetadata{
        .width = 32,
        .height = 32,
        .num_inference_steps = 2,
        .seed = 42,
        .has_explicit_seed = true});

    auto read_all = [](const TensorBuffer& buf) {
      auto& mut = const_cast<TensorBuffer&>(buf);
      auto sz = mut.PackedSize();
      EXPECT_TRUE(sz.HasValue());
      std::vector<float> vals(*sz / sizeof(float), 0.0f);
      EXPECT_TRUE(mut.Read<float>(absl::MakeSpan(vals)).HasValue());
      return vals;
    };
    auto write_all = [](const TensorBuffer& buf, absl::Span<const float> vals) {
      auto& mut = const_cast<TensorBuffer&>(buf);
      EXPECT_TRUE(mut.Write<float>(vals).HasValue());
    };
    auto get_host_ptr = [](const TensorBuffer& buf) -> void* {
      auto& mut = const_cast<TensorBuffer&>(buf);
      auto locked = mut.Lock(TensorBuffer::LockMode::kRead);
      EXPECT_TRUE(locked.HasValue());
      void* p = *locked;
      EXPECT_TRUE(mut.Unlock().HasValue());
      return p;
    };

    RunResult res;
    std::array<std::unique_ptr<LiteRtRunner>, 3> textenc_runners;
    for (int s = 0; s < 3; ++s) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, config.seq_len, kHiddenDim}, 4},
           {ElementType::Float32,
            {1, kNumHeads, config.seq_len, config.seq_len},
            4},
           {ElementType::Float32, {1, config.seq_len, kQwenHeadDim}, 4},
           {ElementType::Float32, {1, config.seq_len, kQwenHeadDim}, 4}},
          {{ElementType::Float32, {1, config.seq_len, kHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillOnce([&, s](absl::string_view,
                           absl::Span<const TensorBuffer> ins,
                           absl::Span<const TensorBuffer> outs) {
            res.call_sequence.push_back(absl::StrCat("textenc_", s));
            res.te_hidden_in[s] = ins[0].Get();
            res.te_mask_in[s] = ins[1].Get();
            res.te_cos_in[s] = ins[2].Get();
            res.te_sin_in[s] = ins[3].Get();
            res.te_hidden_out[s] = outs[0].Get();
            auto h = read_all(ins[0]);
            auto mask = read_all(ins[1]);
            auto cos = read_all(ins[2]);
            auto sin = read_all(ins[3]);
            std::vector<float> out_v(h.size());
            for (size_t i = 0; i < h.size(); ++i) {
              out_v[i] = h[i] * 1.1f + 0.01f * (s + 1) +
                         0.001f * cos[i % cos.size()] +
                         0.001f * sin[i % sin.size()] +
                         (mask[i % mask.size()] == 0.0f ? 0.05f : -0.02f);
            }
            write_all(outs[0], out_v);
            return absl::OkStatus();
          });
      textenc_runners[s] = std::move(r);
    }

    KleinTextEncoderStage::Config te_cfg;
    te_cfg.framing.seq_len = config.seq_len;
    te_cfg.framing.prefix_token_ids = {1};
    te_cfg.framing.suffix_token_ids = {2};
    te_cfg.framing.pad_token_id = 0;
    te_cfg.prompt_dim = config.prompt_dim;
    ABSL_ASSIGN_OR_RETURN(
        auto textenc_stage,
        KleinTextEncoderStage::CreateForTesting(
            &prompt_source,
            std::make_unique<FakeTokenizer>(support::TokenIds{7, 9}),
            std::move(textenc_runners), embed_table_bytes, te_cfg,
            target_buf_type));

    KleinDenoiserStage::Runners dit_runners;
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kTokens, config.packed_ch}, 4},
           {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
           {ElementType::Float32, {1}, 4}},
          {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(2)
          .WillRepeatedly([&](absl::string_view,
                              absl::Span<const TensorBuffer> ins,
                              absl::Span<const TensorBuffer> outs) {
            res.call_sequence.push_back("dit_initial");
            for (size_t k = 0; k < 6; ++k) res.init_out[k] = outs[k].Get();
            auto hidden = read_all(ins[0]);
            auto enc = read_all(ins[1]);
            auto t = read_all(ins[2]);
            std::vector<float> img_o(kTokens * kDitHiddenDim);
            for (size_t i = 0; i < img_o.size(); ++i) {
              img_o[i] = hidden[i % hidden.size()] * 0.5f + t[0] * 0.1f;
            }
            std::vector<float> txt_o(config.seq_len * kDitHiddenDim);
            for (size_t i = 0; i < txt_o.size(); ++i) {
              txt_o[i] = enc[i % enc.size()] * 0.25f + t[0] * 0.2f;
            }
            std::vector<float> mod_img(6 * kDitHiddenDim, 0.3f + t[0]);
            std::vector<float> mod_txt(6 * kDitHiddenDim, -0.2f + t[0]);
            std::vector<float> mod_sgl(3 * kDitHiddenDim, 0.4f + t[0]);
            std::vector<float> temb(kDitHiddenDim, 0.5f + t[0]);
            write_all(outs[0], img_o);
            write_all(outs[1], txt_o);
            write_all(outs[2], mod_img);
            write_all(outs[3], mod_txt);
            write_all(outs[4], mod_sgl);
            write_all(outs[5], temb);
            return absl::OkStatus();
          });
      dit_runners.initial = std::move(r);
    }

    for (int d = 0; d < 2; ++d) {
      auto r = std::make_unique<MockLiteRtRunner>();
      // When `mismatched_dbl1_shape` is true, give double_block_1 an
      // equivalent-element-count 2D image input shape `[1, kTokens*kDitHiddenDim]`
      // so `TryLinkDeviceBuffers` rejects the shape mismatch and falls back to
      // host transfer cleanly.
      const std::vector<int32_t> img_in_dims =
          (d == 1 && mismatched_dbl1_shape)
              ? std::vector<int32_t>{1, kTokens * kDitHiddenDim}
              : std::vector<int32_t>{1, kTokens, kDitHiddenDim};
      ExpectBuffers(
          *r,
          {{ElementType::Float32, img_in_dims, 4},
           {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, config.seq_len, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(2)
          .WillRepeatedly([&, d](absl::string_view,
                                 absl::Span<const TensorBuffer> ins,
                                 absl::Span<const TensorBuffer> outs) {
            res.call_sequence.push_back(absl::StrCat("dit_double_", d));
            res.dbl_img_in[d] = ins[0].Get();
            res.dbl_txt_in[d] = ins[1].Get();
            res.dbl_cos_in[d] = ins[2].Get();
            res.dbl_sin_in[d] = ins[3].Get();
            res.dbl_mod_img_in[d] = ins[4].Get();
            res.dbl_mod_txt_in[d] = ins[5].Get();
            res.dbl_img_out[d] = outs[0].Get();
            res.dbl_txt_out[d] = outs[1].Get();
            if (d == 1) {
              res.dbl1_img_out_ptr = get_host_ptr(outs[0]);
              res.dbl1_txt_out_ptr = get_host_ptr(outs[1]);
            }
            auto img = read_all(ins[0]);
            auto txt = read_all(ins[1]);
            auto cos = read_all(ins[2]);
            auto sin = read_all(ins[3]);
            auto mi = read_all(ins[4]);
            auto mt = read_all(ins[5]);
            for (size_t i = 0; i < img.size(); ++i) {
              img[i] = img[i] + 0.1f * mi[i % mi.size()] +
                       0.01f * cos[i % cos.size()] + 0.05f * (d + 1);
            }
            for (size_t i = 0; i < txt.size(); ++i) {
              txt[i] = txt[i] + 0.1f * mt[i % mt.size()] +
                       0.01f * sin[i % sin.size()] - 0.03f * (d + 1);
            }
            write_all(outs[0], img);
            write_all(outs[1], txt);
            return absl::OkStatus();
          });
      dit_runners.double_blocks[d] = std::move(r);
    }

    for (int s = 0; s < 4; ++s) {
      auto r = std::make_unique<MockLiteRtRunner>();
      if (s == 0) {
        // Provide a 256-byte aligned host buffer for `single_in[0][joint]`.
        EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
            .WillOnce([&](absl::string_view)
                          -> absl::StatusOr<std::vector<TensorBuffer>> {
              std::vector<TensorBuffer> bufs;
              auto j_buf = TensorBuffer::CreateFromHostMemory(
                  *env_,
                  RankedTensorType(
                      ElementType::Float32,
                      Layout(Dimensions({1, kJointTokens, kDitHiddenDim}))),
                  joint_a_backing, kJointElems * sizeof(float));
              EXPECT_TRUE(j_buf.HasValue());
              bufs.push_back(std::move(*j_buf));
              auto make_managed = [&](std::initializer_list<int32_t> dims) {
                size_t elems = 1;
                for (int32_t d : dims) elems *= d;
                auto b = TensorBuffer::CreateManaged(
                    *env_, TensorBufferType::kHostMemory,
                    RankedTensorType(ElementType::Float32, Layout(dims)),
                    elems * sizeof(float));
                EXPECT_TRUE(b.HasValue());
                return std::move(*b);
              };
              bufs.push_back(make_managed({1, kJointTokens, 1, kDitHeadDim}));
              bufs.push_back(make_managed({1, kJointTokens, 1, kDitHeadDim}));
              bufs.push_back(make_managed({1, 3 * kDitHiddenDim}));
              return bufs;
            });
        EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
            .WillOnce([&](absl::string_view)
                          -> absl::StatusOr<std::vector<TensorBuffer>> {
              std::vector<TensorBuffer> bufs;
              auto b = TensorBuffer::CreateManaged(
                  *env_, TensorBufferType::kHostMemory,
                  RankedTensorType(
                      ElementType::Float32,
                      Layout(Dimensions({1, kJointTokens, kDitHiddenDim}))),
                  kJointElems * sizeof(float));
              EXPECT_TRUE(b.HasValue());
              bufs.push_back(std::move(*b));
              return bufs;
            });
      } else {
        ExpectBuffers(
            *r,
            {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
             {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
             {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
             {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4}},
            {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4}});
      }
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(2)
          .WillRepeatedly([&, s](absl::string_view,
                                 absl::Span<const TensorBuffer> ins,
                                 absl::Span<const TensorBuffer> outs) {
            res.call_sequence.push_back(absl::StrCat("dit_single_", s));
            res.sgl_joint_in[s] = ins[0].Get();
            res.sgl_cos_in[s] = ins[1].Get();
            res.sgl_sin_in[s] = ins[2].Get();
            res.sgl_mod_in[s] = ins[3].Get();
            res.sgl_joint_out[s] = outs[0].Get();
            if (s == 0) {
              res.joint_a_ptr = get_host_ptr(ins[0]);
            }
            // Input and output buffers must never alias inside one block.
            EXPECT_NE(ins[0].Get(), outs[0].Get());
            auto j = read_all(ins[0]);
            auto cos = read_all(ins[1]);
            auto sin = read_all(ins[2]);
            auto m = read_all(ins[3]);
            std::vector<float> jo(j.size());
            for (size_t i = 0; i < j.size(); ++i) {
              jo[i] = j[i] * 0.95f + 0.05f * m[i % m.size()] +
                      0.005f * (cos[i % cos.size()] - sin[i % sin.size()]) +
                      0.02f * (s + 1);
            }
            write_all(outs[0], jo);
            return absl::OkStatus();
          });
      dit_runners.single_blocks[s] = std::move(r);
    }

    {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, kTokens, config.packed_ch}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(2)
          .WillRepeatedly([&](absl::string_view,
                              absl::Span<const TensorBuffer> ins,
                              absl::Span<const TensorBuffer> outs) {
            res.call_sequence.push_back("dit_final");
            res.final_joint_in = ins[0].Get();
            res.final_temb_in = ins[1].Get();
            auto j = read_all(ins[0]);
            auto temb = read_all(ins[1]);
            std::vector<float> vel(kTokens * config.packed_ch);
            for (size_t i = 0; i < vel.size(); ++i) {
              vel[i] = j[i % j.size()] * 0.2f + temb[i % temb.size()] * 0.1f;
            }
            write_all(outs[0], vel);
            return absl::OkStatus();
          });
      dit_runners.final_stage = std::move(r);
    }

    ABSL_ASSIGN_OR_RETURN(
        auto denoiser_stage,
        KleinDenoiserStage::CreateForTesting(
            textenc_stage.get(), config, std::move(dit_runners), {},
            denoiser_env, target_buf_type, KleinDenoiserStage::OutputNames{},
            shared_joint_a));
    res.has_joint_a_anchor =
        denoiser_stage->DuplicateJointAAnchor().has_value();

    ABSL_RETURN_IF_ERROR(
        prompt_source.PushPrompt("device residency bit exactness"));
    ABSL_RETURN_IF_ERROR(textenc_stage->Schedule());
    ABSL_RETURN_IF_ERROR(denoiser_stage->Schedule());
    ABSL_ASSIGN_OR_RETURN(auto out, denoiser_stage->GetOutput());
    res.packed_latents = std::move(out.packed_latents);
    return res;
  };

  // (a1) Non-CUDA host buffers with production CUDA target type + switch ON:
  // zero links formed (base behavior).
  ASSERT_OK_AND_ASSIGN(
      const RunResult base_non_cuda,
      run_pipeline("1", ::litert::nvidia::kNvidiaCudaTensorBufferType,
                   env_.get()));
  EXPECT_NE(base_non_cuda.te_mask_in[0], base_non_cuda.te_mask_in[1]);
  EXPECT_NE(base_non_cuda.te_hidden_out[0], base_non_cuda.te_hidden_in[1]);
  EXPECT_NE(base_non_cuda.init_out[0], base_non_cuda.dbl_img_in[0]);
  EXPECT_NE(base_non_cuda.sgl_joint_out[0], base_non_cuda.sgl_joint_in[1]);

  auto expect_bit_equal = [](absl::Span<const float> a,
                             absl::Span<const float> b) {
    ASSERT_EQ(a.size(), b.size());
    const auto* ab = reinterpret_cast<const uint8_t*>(a.data());
    const auto* bb = reinterpret_cast<const uint8_t*>(b.data());
    EXPECT_TRUE(std::equal(ab, ab + a.size() * sizeof(float), bb));
  };

  // (a2) Switch OFF (=0) even when buffer type matches: identical call sequence
  // and bit-identical latents, zero links formed.
  ASSERT_OK_AND_ASSIGN(
      const RunResult switch_off,
      run_pipeline("0", kLiteRtTensorBufferTypeHostMemory, env_.get()));
  EXPECT_EQ(switch_off.call_sequence, base_non_cuda.call_sequence);
  expect_bit_equal(switch_off.packed_latents, base_non_cuda.packed_latents);
  EXPECT_NE(switch_off.te_mask_in[0], switch_off.te_mask_in[1]);
  EXPECT_NE(switch_off.init_out[0], switch_off.dbl_img_in[0]);
  EXPECT_NE(switch_off.sgl_joint_out[0], switch_off.sgl_joint_in[1]);

  // (b1) Switch ON (default unset) with matching buffers + env: bit-identical
  // final latents AND all expected handles shared + zero-copy [text; image]
  // aliasing onto joint_a + static ping-pong!
  ASSERT_OK_AND_ASSIGN(
      const RunResult resident_on,
      run_pipeline(nullptr, kLiteRtTensorBufferTypeHostMemory, env_.get()));
  EXPECT_EQ(resident_on.call_sequence, base_non_cuda.call_sequence);
  expect_bit_equal(resident_on.packed_latents, base_non_cuda.packed_latents);
  // Text encoder shared handles.
  EXPECT_EQ(resident_on.te_cos_in[1], resident_on.te_cos_in[0]);
  EXPECT_EQ(resident_on.te_cos_in[2], resident_on.te_cos_in[0]);
  EXPECT_EQ(resident_on.te_sin_in[1], resident_on.te_sin_in[0]);
  EXPECT_EQ(resident_on.te_sin_in[2], resident_on.te_sin_in[0]);
  EXPECT_EQ(resident_on.te_mask_in[1], resident_on.te_mask_in[0]);
  EXPECT_EQ(resident_on.te_mask_in[2], resident_on.te_mask_in[0]);
  EXPECT_EQ(resident_on.te_hidden_in[1], resident_on.te_hidden_out[0]);
  EXPECT_EQ(resident_on.te_hidden_in[2], resident_on.te_hidden_out[1]);
  // Denoiser RoPE + initial fan-out + double chain.
  EXPECT_EQ(resident_on.dbl_cos_in[1], resident_on.dbl_cos_in[0]);
  EXPECT_EQ(resident_on.dbl_sin_in[1], resident_on.dbl_sin_in[0]);
  for (int s = 0; s < 4; ++s) {
    EXPECT_EQ(resident_on.sgl_cos_in[s], resident_on.dbl_cos_in[0]);
    EXPECT_EQ(resident_on.sgl_sin_in[s], resident_on.dbl_sin_in[0]);
    EXPECT_EQ(resident_on.sgl_mod_in[s], resident_on.init_out[4]);
  }
  EXPECT_EQ(resident_on.dbl_img_in[0], resident_on.init_out[0]);
  EXPECT_EQ(resident_on.dbl_txt_in[0], resident_on.init_out[1]);
  EXPECT_EQ(resident_on.dbl_mod_img_in[0], resident_on.init_out[2]);
  EXPECT_EQ(resident_on.dbl_mod_img_in[1], resident_on.init_out[2]);
  EXPECT_EQ(resident_on.dbl_mod_txt_in[0], resident_on.init_out[3]);
  EXPECT_EQ(resident_on.dbl_mod_txt_in[1], resident_on.init_out[3]);
  EXPECT_EQ(resident_on.final_temb_in, resident_on.init_out[5]);
  EXPECT_EQ(resident_on.dbl_img_in[1], resident_on.dbl_img_out[0]);
  EXPECT_EQ(resident_on.dbl_txt_in[1], resident_on.dbl_txt_out[0]);
  // Zero-copy [text; image] concat aliasing onto joint_a.
  ASSERT_TRUE(resident_on.has_joint_a_anchor);
  EXPECT_EQ(resident_on.dbl1_txt_out_ptr, resident_on.joint_a_ptr);
  EXPECT_EQ(resident_on.dbl1_img_out_ptr,
            static_cast<uint8_t*>(resident_on.joint_a_ptr) + 256);
  // Static ping-pong: joint_a (s0.in, s1.out, s2.in, s3.out, final.in) vs
  // joint_b (s0.out, s1.in, s2.out, s3.in).
  const LiteRtTensorBuffer joint_a = resident_on.sgl_joint_in[0];
  const LiteRtTensorBuffer joint_b = resident_on.sgl_joint_out[0];
  EXPECT_NE(joint_a, joint_b);
  EXPECT_EQ(resident_on.sgl_joint_in[1], joint_b);
  EXPECT_EQ(resident_on.sgl_joint_out[1], joint_a);
  EXPECT_EQ(resident_on.sgl_joint_in[2], joint_a);
  EXPECT_EQ(resident_on.sgl_joint_out[2], joint_b);
  EXPECT_EQ(resident_on.sgl_joint_in[3], joint_b);
  EXPECT_EQ(resident_on.sgl_joint_out[3], joint_a);
  EXPECT_EQ(resident_on.final_joint_in, joint_a);

  // (b2) Graceful fallback for [text; image] concat when env == nullptr:
  // other handles stay shared and final latents remain bit-identical.
  ASSERT_OK_AND_ASSIGN(
      const RunResult resident_no_env,
      run_pipeline("1", kLiteRtTensorBufferTypeHostMemory,
                   /*denoiser_env=*/nullptr));
  EXPECT_FALSE(resident_no_env.has_joint_a_anchor);
  EXPECT_NE(resident_no_env.dbl1_txt_out_ptr, resident_no_env.joint_a_ptr);
  EXPECT_EQ(resident_no_env.sgl_joint_in[1], resident_no_env.sgl_joint_out[0]);
  EXPECT_EQ(resident_no_env.final_joint_in, resident_no_env.sgl_joint_out[3]);
  expect_bit_equal(resident_no_env.packed_latents,
                   base_non_cuda.packed_latents);

  // (b3) Unaligned joint_a and shape-mismatched double_block_1 fall back
  // cleanly without linking incompatible handles, preserving bit-exact output.
  ASSERT_OK_AND_ASSIGN(
      const RunResult unaligned_and_mismatched,
      run_pipeline("1", kLiteRtTensorBufferTypeHostMemory, env_.get(),
                   /*shared_joint_a=*/nullptr, /*unaligned_joint_a=*/true,
                   /*mismatched_dbl1_shape=*/true));
  EXPECT_FALSE(unaligned_and_mismatched.has_joint_a_anchor);
  EXPECT_NE(unaligned_and_mismatched.dbl_img_in[1],
            unaligned_and_mismatched.dbl_img_out[0]);
  EXPECT_NE(unaligned_and_mismatched.dbl1_txt_out_ptr,
            unaligned_and_mismatched.joint_a_ptr);
  EXPECT_EQ(unaligned_and_mismatched.packed_latents,
            base_non_cuda.packed_latents);

  // (b4) Reusing a shared_joint_a buffer across a second session pins the exact
  // same backing handle across sessions.
  std::vector<uint8_t> shared_storage(12 * 8 * sizeof(float) + 512, 0);
  uintptr_t shared_addr =
      (reinterpret_cast<uintptr_t>(shared_storage.data()) + 255) &
      ~uintptr_t{255};
  auto shared_joint_buf = TensorBuffer::CreateFromHostMemory(
      *env_,
      RankedTensorType(ElementType::Float32, Layout(Dimensions({1, 12, 8}))),
      reinterpret_cast<void*>(shared_addr), 12 * 8 * sizeof(float));
  ASSERT_TRUE(shared_joint_buf.HasValue());
  ASSERT_OK_AND_ASSIGN(
      const RunResult reused_joint,
      run_pipeline("1", kLiteRtTensorBufferTypeHostMemory, env_.get(),
                   &*shared_joint_buf));
  EXPECT_EQ(reused_joint.sgl_joint_in[0], shared_joint_buf->Get());
  EXPECT_EQ(reused_joint.joint_a_ptr, reinterpret_cast<void*>(shared_addr));
  EXPECT_EQ(reused_joint.dbl1_txt_out_ptr,
            reinterpret_cast<void*>(shared_addr));
  EXPECT_EQ(reused_joint.packed_latents, base_non_cuda.packed_latents);

  // (b5) Incompatible caller-supplied shared_joint_a fails TryLinkDeviceBuffers
  // and must skip zero-copy aliasing instead of aliasing onto an unanchored
  // stage buffer, while preserving bit-exact output.
  auto wrong_shape_joint = TensorBuffer::CreateFromHostMemory(
      *env_,
      RankedTensorType(ElementType::Float32, Layout(Dimensions({1, 6, 8}))),
      reinterpret_cast<void*>(shared_addr), 6 * 8 * sizeof(float));
  ASSERT_TRUE(wrong_shape_joint.HasValue());
  ASSERT_OK_AND_ASSIGN(
      const RunResult incompatible_joint,
      run_pipeline("1", kLiteRtTensorBufferTypeHostMemory, env_.get(),
                   &*wrong_shape_joint));
  EXPECT_FALSE(incompatible_joint.has_joint_a_anchor);
  EXPECT_NE(incompatible_joint.sgl_joint_in[0], wrong_shape_joint->Get());
  EXPECT_NE(incompatible_joint.dbl1_txt_out_ptr,
            incompatible_joint.joint_a_ptr);
  EXPECT_EQ(incompatible_joint.packed_latents, base_non_cuda.packed_latents);
}

TEST_F(Flux2StagesTest, TryLinkDeviceBuffersRejectsShapeSizeAndStrideMismatch) {
  auto make_buf = [&](std::initializer_list<int32_t> dims, size_t bytes,
                      const litert::Strides& strides = {}) {
    Layout layout =
        strides.empty() ? Layout(Dimensions(dims))
                        : Layout(Dimensions(dims), strides);
    auto b = TensorBuffer::CreateManaged(
        *env_, TensorBufferType::kHostMemory,
        RankedTensorType(ElementType::Float32, std::move(layout)), bytes);
    EXPECT_TRUE(b.HasValue());
    return std::move(*b);
  };

  TensorBuffer src = make_buf({1, 2, 4}, 8 * sizeof(float));
  TensorBuffer same = make_buf({1, 2, 4}, 8 * sizeof(float));
  EXPECT_TRUE(
      TryLinkDeviceBuffers(src, same, kLiteRtTensorBufferTypeHostMemory));
  EXPECT_EQ(same.Get(), src.Get());

  // Same element count (8) but different rank/shape must not link.
  TensorBuffer diff_shape = make_buf({1, 8}, 8 * sizeof(float));
  const LiteRtTensorBuffer orig_diff_shape = diff_shape.Get();
  EXPECT_FALSE(
      TryLinkDeviceBuffers(src, diff_shape, kLiteRtTensorBufferTypeHostMemory));
  EXPECT_EQ(diff_shape.Get(), orig_diff_shape);

  // Larger backing byte size must not link.
  TensorBuffer padded = make_buf({1, 2, 4}, 16 * sizeof(float));
  const LiteRtTensorBuffer orig_padded = padded.Get();
  EXPECT_FALSE(
      TryLinkDeviceBuffers(src, padded, kLiteRtTensorBufferTypeHostMemory));
  EXPECT_EQ(padded.Get(), orig_padded);

  // Non-dense strides fail IsDenseRowMajorLayout and TryLinkDeviceBuffers.
  EXPECT_TRUE(IsDenseRowMajorLayout(Layout(Dimensions({1, 2, 4}))));
  EXPECT_TRUE(IsDenseRowMajorLayout(
      Layout(Dimensions({1, 2, 4}), litert::Strides({8, 4, 1}))));
  EXPECT_FALSE(IsDenseRowMajorLayout(
      Layout(Dimensions({1, 2, 4}), litert::Strides({16, 8, 1}))));
}

TEST(StageDumpTest, SanitizesOutputTensorNames) {
  EXPECT_EQ(SanitizeStageDumpOutputName("StatefulPartitionedCall_1:0"),
            "StatefulPartitionedCall_1_0");
  EXPECT_EQ(SanitizeStageDumpOutputName("out/text 1[a-z.0_9]"),
            "out_text_1_a-z.0_9_");
}

TEST_F(Flux2StagesTest,
       StageDumpDisambiguatesCollidingOutputNamesWithoutOverwriting) {
  const std::filesystem::path root =
      std::filesystem::path(::testing::TempDir()) / "stage_dump_collision_test";
  std::filesystem::remove_all(root);
  absl::Cleanup cleanup = [&] { std::filesystem::remove_all(root); };

  std::vector<TensorBuffer> bufs;
  for (int i = 0; i < 3; ++i) {
    auto b = TensorBuffer::CreateManaged(
        *env_, TensorBufferType::kHostMemory,
        RankedTensorType(ElementType::Float32, Layout(Dimensions({1, 2}))),
        2 * sizeof(float));
    ASSERT_TRUE(b.HasValue());
    const std::vector<float> vals = {static_cast<float>(i + 1),
                                     static_cast<float>(i + 10)};
    ASSERT_TRUE(b->Write<float>(vals).HasValue());
    bufs.push_back(std::move(*b));
  }

  StageDumpContext ctx(root.string(), /*image_index=*/0);
  const std::vector<std::string> names = {"out_2", "out", "out"};
  ASSERT_OK(ctx.DumpGraphOutputs("graph", names, absl::MakeSpan(bufs)));

  const std::filesystem::path img0 = root / "img000";
  ASSERT_OK_AND_ASSIGN(
      auto a0, ReadNpyFloat32File((img0 / "000_graph__out_2.npy").string()));
  ASSERT_OK_AND_ASSIGN(
      auto a1, ReadNpyFloat32File((img0 / "000_graph__out.npy").string()));
  ASSERT_OK_AND_ASSIGN(
      auto a2, ReadNpyFloat32File((img0 / "000_graph__out_3.npy").string()));
  EXPECT_EQ(a0.data, (std::vector<float>{1.0f, 10.0f}));
  EXPECT_EQ(a1.data, (std::vector<float>{2.0f, 11.0f}));
  EXPECT_EQ(a2.data, (std::vector<float>{3.0f, 12.0f}));
}

TEST_F(Flux2StagesTest,
       StageDumpDirWritesAllGraphsAndInitLatentForKleinTwoSteps) {
  const std::filesystem::path root =
      std::filesystem::path(::testing::TempDir()) / "flux2_stage_dump_test";
  std::filesystem::remove_all(root);
  absl::Cleanup cleanup = [&] { std::filesystem::remove_all(root); };

  constexpr int kSeqLen = 16;
  constexpr int kTeHiddenDim = 4;
  constexpr int kTeHeadDim = 4;
  constexpr int kTeHeads = 2;
  constexpr int kDitHiddenDim = 4;
  constexpr int kDitHeadDim = 8;
  constexpr int kTokens = 1;
  constexpr int kJointTokens = kSeqLen + kTokens;

  Flux2ModelConfig config;
  config.is_klein = true;
  config.img_size = 16;
  config.seq_len = kSeqLen;
  config.prompt_dim = 3 * kTeHiddenDim;
  config.packed_ch = 128;
  config.steps = 2;
  config.default_seed = 42;

  std::string embed_table(200000 * kTeHiddenDim * 2, '\0');
  {
    const uint16_t one_fp16 = 0x3C00;
    for (size_t off = 0; off < embed_table.size(); off += 2) {
      std::memcpy(embed_table.data() + off, &one_fp16, 2);
    }
  }

  auto write_all = [](const TensorBuffer& buf, absl::Span<const float> vals) {
    auto& mut = const_cast<TensorBuffer&>(buf);
    EXPECT_TRUE(mut.Write<float>(vals).HasValue());
  };
  auto fill_const = [](size_t n, float v) { return std::vector<float>(n, v); };

  KleinTextEncoderStage::Config te_cfg;
  te_cfg.framing.seq_len = kSeqLen;
  te_cfg.prompt_dim = config.prompt_dim;
  te_cfg.shard_output_names[0] = {"StatefulPartitionedCall:0"};
  te_cfg.shard_output_names[1] = {"shard_1/out"};
  te_cfg.shard_output_names[2] = {"tap.2"};

  KleinDenoiserStage::OutputNames dit_out_names;
  dit_out_names.initial = {"img:0",     "txt:1",       "mod_img:2",
                           "mod_txt:3", "mod_sgl:4",   "temb:5"};
  dit_out_names.double_blocks[0] = {"d0 img", "d0/txt"};
  dit_out_names.double_blocks[1] = {"d1_img", "d1_txt"};
  dit_out_names.single_blocks[0] = {"s0:out"};
  dit_out_names.single_blocks[1] = {"s1:out"};
  dit_out_names.single_blocks[2] = {"s2:out"};
  dit_out_names.single_blocks[3] = {"s3:out"};
  dit_out_names.final_stage = {"vel:0"};
  const std::vector<std::string> vae_out_names = {"rgb/out:0"};

  struct PipelineRun {
    std::vector<std::string> call_sequence;
    std::vector<uint8_t> rgb_data;
  };

  const size_t kJointElems = static_cast<size_t>(kJointTokens) * kDitHiddenDim;
  auto run_once =
      [&](const std::string& dump_dir, LiteRtTensorBufferType target_buf_type,
          const Environment* denoiser_env) -> absl::StatusOr<PipelineRun> {
    PipelineRun res;
    std::vector<uint8_t> aligned_storage(kJointElems * sizeof(float) + 512, 0);
    uintptr_t raw_addr = reinterpret_cast<uintptr_t>(aligned_storage.data());
    void* joint_a_backing =
        reinterpret_cast<void*>((raw_addr + 255) & ~uintptr_t{255});
    ImageGenInputMetadata meta{
        .width = 16,
        .height = 16,
        .num_inference_steps = 2,
        .seed = 42,
        .has_explicit_seed = true,
        .stage_dump_dir = dump_dir,
        .stage_dump_image_index = 0,
    };
    PushPromptSource prompt_source(meta);

    std::array<std::unique_ptr<LiteRtRunner>, 3> te_runners;
    for (int s = 0; s < 3; ++s) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(*r,
                    {{ElementType::Float32, {1, kSeqLen, kTeHiddenDim}, 4},
                     {ElementType::Float32, {1, kTeHeads, kSeqLen, kSeqLen}, 4},
                     {ElementType::Float32, {1, kSeqLen, kTeHeadDim}, 4},
                     {ElementType::Float32, {1, kSeqLen, kTeHeadDim}, 4}},
                    {{ElementType::Float32, {1, kSeqLen, kTeHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillOnce([&, s](absl::string_view, absl::Span<const TensorBuffer>,
                           absl::Span<const TensorBuffer> outs) {
            res.call_sequence.push_back(absl::StrCat("te_", s));
            write_all(outs[0], fill_const(kSeqLen * kTeHiddenDim, 1.0f + s));
            return absl::OkStatus();
          });
      te_runners[s] = std::move(r);
    }
    ABSL_ASSIGN_OR_RETURN(
        auto te_stage,
        KleinTextEncoderStage::CreateForTesting(
            &prompt_source,
            std::make_unique<FakeTokenizer>(support::TokenIds{7, 9}),
            std::move(te_runners), embed_table, te_cfg, target_buf_type));

    KleinDenoiserStage::Runners dit_runners;
    int init_step = 0;
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kTokens, config.packed_ch}, 4},
           {ElementType::Float32, {1, kSeqLen, config.prompt_dim}, 4},
           {ElementType::Float32, {1}, 4}},
          {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kSeqLen, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(2)
          .WillRepeatedly([&](absl::string_view, absl::Span<const TensorBuffer>,
                              absl::Span<const TensorBuffer> outs) {
            res.call_sequence.push_back("dit_initial");
            const float base = 10.0f + init_step * 100.0f;
            ++init_step;
            write_all(outs[0], fill_const(kTokens * kDitHiddenDim, base + 0));
            write_all(outs[1], fill_const(kSeqLen * kDitHiddenDim, base + 1));
            write_all(outs[2], fill_const(6 * kDitHiddenDim, base + 2));
            write_all(outs[3], fill_const(6 * kDitHiddenDim, base + 3));
            write_all(outs[4], fill_const(3 * kDitHiddenDim, base + 4));
            write_all(outs[5], fill_const(kDitHiddenDim, base + 5));
            return absl::OkStatus();
          });
      dit_runners.initial = std::move(r);
    }

    std::array<int, 2> dbl_step = {0, 0};
    for (int d = 0; d < 2; ++d) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kSeqLen, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kSeqLen, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(2)
          .WillRepeatedly([&, d](absl::string_view,
                                 absl::Span<const TensorBuffer>,
                                 absl::Span<const TensorBuffer> outs) {
            res.call_sequence.push_back(absl::StrCat("dit_double_", d));
            const float base = 20.0f + d * 10.0f + dbl_step[d] * 100.0f;
            ++dbl_step[d];
            write_all(outs[0], fill_const(kTokens * kDitHiddenDim, base + 0));
            write_all(outs[1], fill_const(kSeqLen * kDitHiddenDim, base + 1));
            return absl::OkStatus();
          });
      dit_runners.double_blocks[d] = std::move(r);
    }

    std::array<int, 4> sgl_step = {0, 0, 0, 0};
    for (int s = 0; s < 4; ++s) {
      auto r = std::make_unique<MockLiteRtRunner>();
      if (s == 0 && target_buf_type == kLiteRtTensorBufferTypeHostMemory &&
          denoiser_env != nullptr) {
        EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
            .WillOnce([&](absl::string_view)
                          -> absl::StatusOr<std::vector<TensorBuffer>> {
              std::vector<TensorBuffer> bufs;
              auto joint_buf = TensorBuffer::CreateFromHostMemory(
                  *env_,
                  RankedTensorType(
                      ElementType::Float32,
                      Layout(Dimensions({1, kJointTokens, kDitHiddenDim}))),
                  joint_a_backing, kJointElems * sizeof(float));
              EXPECT_TRUE(joint_buf.HasValue());
              bufs.push_back(std::move(*joint_buf));
              for (const auto& dims :
                   {Dimensions({1, kJointTokens, 1, kDitHeadDim}),
                    Dimensions({1, kJointTokens, 1, kDitHeadDim}),
                    Dimensions({1, 3 * kDitHiddenDim})}) {
                size_t elems = 1;
                for (int32_t dim : dims) elems *= dim;
                auto b = TensorBuffer::CreateManaged(
                    *env_, TensorBufferType::kHostMemory,
                    RankedTensorType(ElementType::Float32, Layout(dims)),
                    elems * sizeof(float));
                EXPECT_TRUE(b.HasValue());
                bufs.push_back(std::move(*b));
              }
              return bufs;
            });
        EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
            .WillOnce([&](absl::string_view)
                          -> absl::StatusOr<std::vector<TensorBuffer>> {
              std::vector<TensorBuffer> bufs;
              auto b = TensorBuffer::CreateManaged(
                  *env_, TensorBufferType::kHostMemory,
                  RankedTensorType(
                      ElementType::Float32,
                      Layout(Dimensions({1, kJointTokens, kDitHiddenDim}))),
                  kJointElems * sizeof(float));
              EXPECT_TRUE(b.HasValue());
              bufs.push_back(std::move(*b));
              return bufs;
            });
      } else {
        ExpectBuffers(
            *r,
            {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
             {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
             {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
             {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4}},
            {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4}});
      }
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(2)
          .WillRepeatedly([&, s](absl::string_view,
                                 absl::Span<const TensorBuffer>,
                                 absl::Span<const TensorBuffer> outs) {
            res.call_sequence.push_back(absl::StrCat("dit_single_", s));
            const float val = 40.0f + s + sgl_step[s] * 100.0f;
            ++sgl_step[s];
            write_all(outs[0], fill_const(kJointElems, val));
            return absl::OkStatus();
          });
      dit_runners.single_blocks[s] = std::move(r);
    }

    int final_step = 0;
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, kTokens, config.packed_ch}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(2)
          .WillRepeatedly([&](absl::string_view, absl::Span<const TensorBuffer>,
                              absl::Span<const TensorBuffer> outs) {
            res.call_sequence.push_back("dit_final");
            const float val = 50.0f + final_step * 100.0f;
            ++final_step;
            write_all(outs[0], fill_const(kTokens * config.packed_ch, val));
            return absl::OkStatus();
          });
      dit_runners.final_stage = std::move(r);
    }

    ABSL_ASSIGN_OR_RETURN(
        auto denoiser_stage,
        KleinDenoiserStage::CreateForTesting(
            te_stage.get(), config, std::move(dit_runners), {}, denoiser_env,
            target_buf_type, dit_out_names));

    auto vae_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(*vae_runner, {{ElementType::Float32, {1, 32, 2, 2}, 4}},
                  {{ElementType::Float32, {1, 3, 16, 16}, 4}});
    EXPECT_CALL(*vae_runner, Run(absl::string_view(""), _, _))
        .WillOnce([&](absl::string_view, absl::Span<const TensorBuffer>,
                      absl::Span<const TensorBuffer> outs) {
          res.call_sequence.push_back("vae");
          write_all(outs[0], fill_const(3 * 16 * 16, 0.25f));
          return absl::OkStatus();
        });
    ABSL_ASSIGN_OR_RETURN(
        auto vae_stage,
        Flux2VaeDecoderStage::Create(denoiser_stage.get(), config,
                                     std::move(vae_runner), vae_out_names));

    ABSL_RETURN_IF_ERROR(prompt_source.PushPrompt("stage dump test"));
    ABSL_RETURN_IF_ERROR(te_stage->Schedule());
    ABSL_RETURN_IF_ERROR(denoiser_stage->Schedule());
    ABSL_RETURN_IF_ERROR(vae_stage->Schedule());
    ABSL_ASSIGN_OR_RETURN(auto out, vae_stage->GetOutput());
    if (std::holds_alternative<ImageOutput>(out)) {
      res.rgb_data = std::get<ImageOutput>(out).rgb_data;
    }
    return res;
  };

  // 1. Unset: base call sequence, no directory created.
  const std::filesystem::path host_dump = root / "host_dump";
  ASSERT_OK_AND_ASSIGN(
      const PipelineRun unset_run,
      run_once("", ::litert::nvidia::kNvidiaCudaTensorBufferType, env_.get()));
  EXPECT_FALSE(std::filesystem::exists(host_dump));

  // 2. Set (host path): identical call sequence and image output, plus exact
  // 35 NPY files under img000/.
  ASSERT_OK_AND_ASSIGN(
      const PipelineRun host_run,
      run_once(host_dump.string(),
               ::litert::nvidia::kNvidiaCudaTensorBufferType, env_.get()));
  EXPECT_EQ(host_run.call_sequence, unset_run.call_sequence);
  EXPECT_EQ(host_run.rgb_data, unset_run.rgb_data);

  const std::filesystem::path img0_dir = host_dump / "img000";
  std::vector<std::string> actual_files;
  for (const auto& entry : std::filesystem::directory_iterator(img0_dir)) {
    actual_files.push_back(entry.path().filename().string());
  }
  std::sort(actual_files.begin(), actual_files.end());

  const std::vector<std::string> expected_files = {
      "000_flux2_textenc_0__StatefulPartitionedCall_0.npy",
      "001_flux2_textenc_1__shard_1_out.npy",
      "002_flux2_textenc_2__tap.2.npy",
      "003_flux2_dit_initial__img_0.npy",
      "003_flux2_dit_initial__mod_img_2.npy",
      "003_flux2_dit_initial__mod_sgl_4.npy",
      "003_flux2_dit_initial__mod_txt_3.npy",
      "003_flux2_dit_initial__temb_5.npy",
      "003_flux2_dit_initial__txt_1.npy",
      "004_flux2_dit_double_0__d0_img.npy",
      "004_flux2_dit_double_0__d0_txt.npy",
      "005_flux2_dit_double_1__d1_img.npy",
      "005_flux2_dit_double_1__d1_txt.npy",
      "006_flux2_dit_single_0__s0_out.npy",
      "007_flux2_dit_single_1__s1_out.npy",
      "008_flux2_dit_single_2__s2_out.npy",
      "009_flux2_dit_single_3__s3_out.npy",
      "010_flux2_dit_final__vel_0.npy",
      "011_flux2_dit_initial__img_0.npy",
      "011_flux2_dit_initial__mod_img_2.npy",
      "011_flux2_dit_initial__mod_sgl_4.npy",
      "011_flux2_dit_initial__mod_txt_3.npy",
      "011_flux2_dit_initial__temb_5.npy",
      "011_flux2_dit_initial__txt_1.npy",
      "012_flux2_dit_double_0__d0_img.npy",
      "012_flux2_dit_double_0__d0_txt.npy",
      "013_flux2_dit_double_1__d1_img.npy",
      "013_flux2_dit_double_1__d1_txt.npy",
      "014_flux2_dit_single_0__s0_out.npy",
      "015_flux2_dit_single_1__s1_out.npy",
      "016_flux2_dit_single_2__s2_out.npy",
      "017_flux2_dit_single_3__s3_out.npy",
      "018_flux2_dit_final__vel_0.npy",
      "019_flux2_vae__rgb_out_0.npy",
      "init_latent.npy",
  };
  EXPECT_EQ(actual_files, expected_files);

  auto expect_const_npy = [&](const std::filesystem::path& p,
                              const std::vector<int64_t>& shape, float val) {
    ASSERT_OK_AND_ASSIGN(const NpyFloat32Array arr,
                         ReadNpyFloat32File(p.string()));
    EXPECT_EQ(arr.shape, shape) << p;
    ASSERT_FALSE(arr.data.empty()) << p;
    for (float x : arr.data) {
      ASSERT_FLOAT_EQ(x, val) << p;
    }
  };

  // Verify init_latent.npy shape and exact seed-42 Gaussian values.
  {
    ASSERT_OK_AND_ASSIGN(
        const NpyFloat32Array init_arr,
        ReadNpyFloat32File((img0_dir / "init_latent.npy").string()));
    EXPECT_EQ(init_arr.shape, (std::vector<int64_t>{1, kTokens, 128}));
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> expected_init,
        ResolveInitialPackedLatents(ImageGenInputMetadata{}, 1, 1, 128, 42));
    EXPECT_EQ(init_arr.data, expected_init);
  }
  struct ExpectedDump {
    std::string filename;
    std::vector<int64_t> shape;
    float value;
  };
  const std::vector<ExpectedDump> expected_dumps = {
      {"000_flux2_textenc_0__StatefulPartitionedCall_0.npy",
       {1, kSeqLen, kTeHiddenDim},
       1.0f},
      {"001_flux2_textenc_1__shard_1_out.npy",
       {1, kSeqLen, kTeHiddenDim},
       2.0f},
      {"002_flux2_textenc_2__tap.2.npy", {1, kSeqLen, kTeHiddenDim}, 3.0f},
      {"003_flux2_dit_initial__img_0.npy", {1, kTokens, kDitHiddenDim}, 10.0f},
      {"003_flux2_dit_initial__txt_1.npy", {1, kSeqLen, kDitHiddenDim}, 11.0f},
      {"003_flux2_dit_initial__mod_img_2.npy", {1, 6 * kDitHiddenDim}, 12.0f},
      {"003_flux2_dit_initial__mod_txt_3.npy", {1, 6 * kDitHiddenDim}, 13.0f},
      {"003_flux2_dit_initial__mod_sgl_4.npy", {1, 3 * kDitHiddenDim}, 14.0f},
      {"003_flux2_dit_initial__temb_5.npy", {1, kDitHiddenDim}, 15.0f},
      {"004_flux2_dit_double_0__d0_img.npy",
       {1, kTokens, kDitHiddenDim},
       20.0f},
      {"004_flux2_dit_double_0__d0_txt.npy",
       {1, kSeqLen, kDitHiddenDim},
       21.0f},
      {"005_flux2_dit_double_1__d1_img.npy",
       {1, kTokens, kDitHiddenDim},
       30.0f},
      {"005_flux2_dit_double_1__d1_txt.npy",
       {1, kSeqLen, kDitHiddenDim},
       31.0f},
      {"006_flux2_dit_single_0__s0_out.npy",
       {1, kJointTokens, kDitHiddenDim},
       40.0f},
      {"007_flux2_dit_single_1__s1_out.npy",
       {1, kJointTokens, kDitHiddenDim},
       41.0f},
      {"008_flux2_dit_single_2__s2_out.npy",
       {1, kJointTokens, kDitHiddenDim},
       42.0f},
      {"009_flux2_dit_single_3__s3_out.npy",
       {1, kJointTokens, kDitHiddenDim},
       43.0f},
      {"010_flux2_dit_final__vel_0.npy", {1, kTokens, 128}, 50.0f},
      {"011_flux2_dit_initial__img_0.npy", {1, kTokens, kDitHiddenDim}, 110.0f},
      {"011_flux2_dit_initial__txt_1.npy", {1, kSeqLen, kDitHiddenDim}, 111.0f},
      {"011_flux2_dit_initial__mod_img_2.npy", {1, 6 * kDitHiddenDim}, 112.0f},
      {"011_flux2_dit_initial__mod_txt_3.npy", {1, 6 * kDitHiddenDim}, 113.0f},
      {"011_flux2_dit_initial__mod_sgl_4.npy", {1, 3 * kDitHiddenDim}, 114.0f},
      {"011_flux2_dit_initial__temb_5.npy", {1, kDitHiddenDim}, 115.0f},
      {"012_flux2_dit_double_0__d0_img.npy",
       {1, kTokens, kDitHiddenDim},
       120.0f},
      {"012_flux2_dit_double_0__d0_txt.npy",
       {1, kSeqLen, kDitHiddenDim},
       121.0f},
      {"013_flux2_dit_double_1__d1_img.npy",
       {1, kTokens, kDitHiddenDim},
       130.0f},
      {"013_flux2_dit_double_1__d1_txt.npy",
       {1, kSeqLen, kDitHiddenDim},
       131.0f},
      {"014_flux2_dit_single_0__s0_out.npy",
       {1, kJointTokens, kDitHiddenDim},
       140.0f},
      {"015_flux2_dit_single_1__s1_out.npy",
       {1, kJointTokens, kDitHiddenDim},
       141.0f},
      {"016_flux2_dit_single_2__s2_out.npy",
       {1, kJointTokens, kDitHiddenDim},
       142.0f},
      {"017_flux2_dit_single_3__s3_out.npy",
       {1, kJointTokens, kDitHiddenDim},
       143.0f},
      {"018_flux2_dit_final__vel_0.npy", {1, kTokens, 128}, 150.0f},
      {"019_flux2_vae__rgb_out_0.npy", {1, 3, 16, 16}, 0.25f},
  };
  ASSERT_EQ(expected_dumps.size() + 1, expected_files.size());
  for (const ExpectedDump& exp : expected_dumps) {
    expect_const_npy(img0_dir / exp.filename, exp.shape, exp.value);
  }

  // 3. Set with device-resident buffer aliasing enabled (I2-9): exact same 35
  // files, shapes, and byte-identical contents (ping-pong & joint_a views
  // dumped before overwrite).
  const std::filesystem::path dev_dump = root / "dev_dump";
  ASSERT_OK_AND_ASSIGN(
      const PipelineRun dev_run,
      run_once(dev_dump.string(), kLiteRtTensorBufferTypeHostMemory,
               env_.get()));
  EXPECT_EQ(dev_run.call_sequence, unset_run.call_sequence);
  for (const std::string& fname : expected_files) {
    ASSERT_OK_AND_ASSIGN(
        const NpyFloat32Array host_arr,
        ReadNpyFloat32File((host_dump / "img000" / fname).string()));
    ASSERT_OK_AND_ASSIGN(
        const NpyFloat32Array dev_arr,
        ReadNpyFloat32File((dev_dump / "img000" / fname).string()));
    EXPECT_EQ(dev_arr.shape, host_arr.shape) << fname;
    EXPECT_EQ(dev_arr.data, host_arr.data) << fname;
  }
}

TEST_F(Flux2StagesTest,
       KleinTextEncoderReusesBuffersBitIdenticallyAcrossPromptLengths) {
  class SequenceTokenizer : public support::Tokenizer {
   public:
    explicit SequenceTokenizer(std::vector<support::TokenIds> seq)
        : seq_(std::move(seq)) {}
    support::TokenizerType GetTokenizerType() const override {
      return support::TokenizerType::kHuggingFace;
    }
    absl::StatusOr<support::TokenIds> TextToTokenIds(
        absl::string_view) const override {
      const size_t i = std::min(idx_++, seq_.size() - 1);
      return seq_[i];
    }
    absl::StatusOr<int> TokenToId(absl::string_view) override {
      return absl::NotFoundError("unused");
    }
    absl::StatusOr<std::string> TokenIdsToText(absl::Span<const int>,
                                               bool) override {
      return "";
    }
    std::vector<std::string> GetTokens() const override { return {}; }
    int GetVocabSize() const override { return 32; }

   private:
    std::vector<support::TokenIds> seq_;
    mutable size_t idx_ = 0;
  };

  constexpr int kSeqLen = 12;
  constexpr int kHiddenDim = 4;
  constexpr int kNumHeads = 2;
  constexpr int kHeadDim = 8;
  constexpr int kVocab = 32;
  // Build deterministic FP16 embedding table with distinct rows per token ID.
  std::string embed_table(static_cast<size_t>(kVocab) * kHiddenDim * 2, '\0');
  for (int v = 0; v < kVocab; ++v) {
    for (int d = 0; d < kHiddenDim; ++d) {
      const float val = static_cast<float>(v) * 0.5f + 0.125f * d;
      uint32_t bits = 0;
      std::memcpy(&bits, &val, sizeof(bits));
      const uint32_t sign = (bits >> 16) & 0x8000u;
      const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
      const uint32_t mant = bits & 0x7FFFFFu;
      const uint16_t h =
          (exp <= 0) ? static_cast<uint16_t>(sign)
                     : static_cast<uint16_t>(
                           sign | (static_cast<uint32_t>(exp) << 10) |
                           (mant >> 13));
      const size_t off = (static_cast<size_t>(v) * kHiddenDim + d) * 2;
      embed_table[off] = static_cast<char>(h & 0xFFu);
      embed_table[off + 1] = static_cast<char>((h >> 8) & 0xFFu);
    }
  }

  // Test longer -> same length (cached mask hit) -> shorter-after-longer ->
  // longer-after-shorter, on both non-linked and device-linked buffers.
  const std::vector<support::TokenIds> prompt_token_seq = {
      {5, 6, 7, 8, 9},       // active_len = 1 + 5 + 1 = 7
      {10, 11, 12, 13, 14},  // active_len = 7 (same length -> mask cache hit)
      {15},                  // active_len = 3 (shorter after longer!)
      {3, 4, 5, 6, 7, 8},    // active_len = 8 (longer after shorter!)
  };

  for (const LiteRtTensorBufferType link_type :
       {::litert::nvidia::kNvidiaCudaTensorBufferType,
        kLiteRtTensorBufferTypeHostMemory}) {
    PushPromptSource prompt_source;
    std::array<std::unique_ptr<LiteRtRunner>, 3> runners;
    std::vector<std::array<std::vector<float>, 3>> seen_masks(
        prompt_token_seq.size());
    std::vector<std::vector<float>> seen_shard0_hidden(prompt_token_seq.size());
    std::array<size_t, 3> call_idx = {0, 0, 0};

    for (size_t s = 0; s < 3; ++s) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(*r,
                    {{ElementType::Float32, {1, kSeqLen, kHiddenDim}, 4},
                     {ElementType::Float32,
                      {1, kNumHeads, kSeqLen, kSeqLen},
                      4},
                     {ElementType::Float32, {1, kSeqLen, kHeadDim}, 4},
                     {ElementType::Float32, {1, kSeqLen, kHeadDim}, 4}},
                    {{ElementType::Float32, {1, kSeqLen, kHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .Times(static_cast<int>(prompt_token_seq.size()))
          .WillRepeatedly([&, s](absl::string_view,
                                 absl::Span<const TensorBuffer> ins,
                                 absl::Span<const TensorBuffer> outs) {
            const size_t p = call_idx[s]++;
            std::vector<float> h(kSeqLen * kHiddenDim);
            std::vector<float> m(kNumHeads * kSeqLen * kSeqLen);
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[0])
                            .Read<float>(absl::MakeSpan(h))
                            .HasValue());
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[1])
                            .Read<float>(absl::MakeSpan(m))
                            .HasValue());
            if (s == 0) {
              seen_shard0_hidden[p] = h;
            }
            seen_masks[p][s] = m;
            // Deterministic function of hidden and mask so stale masks or
            // stale hidden rows immediately change outputs.
            for (size_t i = 0; i < h.size(); ++i) {
              h[i] = h[i] * 1.25f + static_cast<float>(s + 1) +
                     (m[i % m.size()] == 0.0f ? 0.5f : -0.25f);
            }
            EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                            .Write<float>(absl::MakeConstSpan(h))
                            .HasValue());
            return absl::OkStatus();
          });
      runners[s] = std::move(r);
    }

    KleinTextEncoderStage::Config te_cfg;
    te_cfg.framing.seq_len = kSeqLen;
    te_cfg.framing.prefix_token_ids = {1};
    te_cfg.framing.suffix_token_ids = {2};
    te_cfg.framing.pad_token_id = 0;
    te_cfg.prompt_dim = 3 * kHiddenDim;
    ASSERT_OK_AND_ASSIGN(
        auto stage,
        KleinTextEncoderStage::CreateForTesting(
            &prompt_source,
            std::make_unique<SequenceTokenizer>(prompt_token_seq),
            std::move(runners), embed_table, te_cfg, link_type));

    for (size_t p = 0; p < prompt_token_seq.size(); ++p) {
      ASSERT_OK(prompt_source.PushPrompt("prompt"));
      ASSERT_OK(stage->Schedule());
      ASSERT_OK_AND_ASSIGN(TextEncoderOutput out, stage->GetOutput());

      // Build independent reference for prompt `p`.
      std::vector<int32_t> expected_ids(kSeqLen, 0);
      expected_ids[0] = 1;
      for (size_t i = 0; i < prompt_token_seq[p].size(); ++i) {
        expected_ids[1 + i] = prompt_token_seq[p][i];
      }
      expected_ids[1 + prompt_token_seq[p].size()] = 2;
      const int active_len = static_cast<int>(prompt_token_seq[p].size()) + 2;

      ASSERT_OK_AND_ASSIGN(
          const std::vector<float> expected_hidden,
          LookupFp16TokenEmbeddings(expected_ids, embed_table, kHiddenDim));
      ASSERT_OK_AND_ASSIGN(
          const std::vector<float> expected_mask,
          BuildCausalPaddingAttentionMask(kSeqLen, active_len, kNumHeads));
      EXPECT_EQ(seen_shard0_hidden[p], expected_hidden) << "p=" << p;
      for (size_t s = 0; s < 3; ++s) {
        EXPECT_EQ(seen_masks[p][s], expected_mask)
            << "p=" << p << " s=" << s;
      }

      std::array<std::vector<float>, 3> ref_taps;
      std::vector<float> cur = expected_hidden;
      for (size_t s = 0; s < 3; ++s) {
        for (size_t i = 0; i < cur.size(); ++i) {
          cur[i] = cur[i] * 1.25f + static_cast<float>(s + 1) +
                   (expected_mask[i % expected_mask.size()] == 0.0f ? 0.5f
                                                                    : -0.25f);
        }
        ref_taps[s] = cur;
      }
      ASSERT_OK_AND_ASSIGN(
          const std::vector<float> expected_embeds,
          InterleaveThreeEncoderTaps(ref_taps[0], ref_taps[1], ref_taps[2],
                                     kSeqLen, kHiddenDim));
      ASSERT_EQ(out.prompt_embeds.size(), expected_embeds.size());
      const auto* got_bytes =
          reinterpret_cast<const uint8_t*>(out.prompt_embeds.data());
      const auto* exp_bytes =
          reinterpret_cast<const uint8_t*>(expected_embeds.data());
      EXPECT_TRUE(std::equal(
          got_bytes, got_bytes + expected_embeds.size() * sizeof(float),
          exp_bytes))
          << "p=" << p;
    }
  }
}

TEST_F(Flux2StagesTest, KleinTextEncoderRecordsTimingBreakdownAndLinks) {
  class SequenceTokenizer : public support::Tokenizer {
   public:
    explicit SequenceTokenizer(std::vector<std::vector<int>> seq)
        : seq_(std::move(seq)) {}
    absl::StatusOr<support::TokenIds> TextToTokenIds(
        absl::string_view) const override {
      const size_t i = std::min(idx_++, seq_.size() - 1);
      return seq_[i];
    }
    absl::StatusOr<int> TokenToId(absl::string_view) override {
      return absl::UnimplementedError("unused");
    }
    absl::StatusOr<std::string> TokenIdsToText(absl::Span<const int>,
                                               bool) override {
      return absl::UnimplementedError("unused");
    }
    support::TokenizerType GetTokenizerType() const override {
      return support::TokenizerType::kHuggingFace;
    }
    std::vector<std::string> GetTokens() const override { return {}; }
    int GetVocabSize() const override { return 16; }

   private:
    std::vector<std::vector<int>> seq_;
    mutable size_t idx_ = 0;
  };

  constexpr int kSeqLen = 8;
  constexpr int kHiddenDim = 4;
  constexpr int kNumHeads = 2;
  constexpr int kHeadDim = 4;
  const std::string embed_table(static_cast<size_t>(16) * kHiddenDim * 2, '\0');
  // Prompt 0: active_len=4 (mask updated); prompt 1: active_len=4 (cached);
  // prompt 2: active_len=5 (mask updated again).
  const std::vector<std::vector<int>> prompt_token_seq = {
      {3, 4},
      {5, 6},
      {3, 4, 7},
  };
  const std::array<int, 3> kShardSleepsMs = {10, 18, 26};
  const std::array<bool, 3> kExpectedMaskUpdated = {true, false, true};

  for (const bool linked : {true, false}) {
    const LiteRtTensorBufferType link_type =
        linked ? kLiteRtTensorBufferTypeHostMemory
               : kLiteRtTensorBufferTypeOpenClBuffer;
    PushPromptSource prompt_source;
    std::array<std::unique_ptr<LiteRtRunner>, 3> runners;
    for (size_t s = 0; s < 3; ++s) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kSeqLen, kHiddenDim}, 4},
           {ElementType::Float32, {1, kNumHeads, kSeqLen, kSeqLen}, 4},
           {ElementType::Float32, {1, kSeqLen, kHeadDim}, 4},
           {ElementType::Float32, {1, kSeqLen, kHeadDim}, 4}},
          {{ElementType::Float32, {1, kSeqLen, kHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillRepeatedly(
              [s, kShardSleepsMs](absl::string_view,
                                  absl::Span<const TensorBuffer> ins,
                                  absl::Span<const TensorBuffer> outs) {
                std::this_thread::sleep_for(
                    std::chrono::milliseconds(kShardSleepsMs[s]));
                std::vector<float> h(kSeqLen * kHiddenDim, 0.0f);
                EXPECT_TRUE(const_cast<TensorBuffer&>(ins[0])
                                .Read<float>(absl::MakeSpan(h))
                                .HasValue());
                EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                                .Write<float>(absl::MakeConstSpan(h))
                                .HasValue());
                return absl::OkStatus();
              });
      runners[s] = std::move(r);
    }

    KleinTextEncoderStage::Config te_cfg;
    te_cfg.framing.seq_len = kSeqLen;
    te_cfg.framing.prefix_token_ids = {1};
    te_cfg.framing.suffix_token_ids = {2};
    te_cfg.framing.pad_token_id = 0;
    te_cfg.prompt_dim = 3 * kHiddenDim;
    ASSERT_OK_AND_ASSIGN(
        auto stage, KleinTextEncoderStage::CreateForTesting(
                        &prompt_source,
                        std::make_unique<SequenceTokenizer>(prompt_token_seq),
                        std::move(runners), embed_table, te_cfg, link_type));

    for (size_t p = 0; p < prompt_token_seq.size(); ++p) {
      CapturingLogSink sink;
      absl::AddLogSink(&sink);
      absl::Cleanup remove_sink = [&] { absl::RemoveLogSink(&sink); };
      ASSERT_OK(prompt_source.PushPrompt("prompt"));
      ASSERT_OK(stage->Schedule());
      ASSERT_OK_AND_ASSIGN(TextEncoderOutput out, stage->GetOutput());

      ASSERT_TRUE(out.timing.has_value());
      ASSERT_TRUE(out.timing->text_encode_breakdown.has_value());
      const TextEncodeTimingBreakdown& b = *out.timing->text_encode_breakdown;
      EXPECT_EQ(b.stage, "klein_text_encoder");
      EXPECT_DOUBLE_EQ(b.total_ms, out.timing->text_encode_ms);
      EXPECT_EQ(b.mask_updated, kExpectedMaskUpdated[p]) << "p=" << p;
      if (!kExpectedMaskUpdated[p]) {
        EXPECT_EQ(b.mask_ms, 0.0);
      } else {
        EXPECT_GE(b.mask_ms, 0.0);
      }
      EXPECT_THAT(b.mask_shared, ElementsAre(false, linked, linked));
      EXPECT_THAT(b.hidden_linked, ElementsAre(false, linked, linked));
      ASSERT_EQ(b.handover_ms.size(), 2u);
      ASSERT_EQ(b.shard_run_ms.size(), 3u);
      double sum_parts = b.tokenize_ms + b.embed_ms + b.mask_ms + b.fetch_ms;
      for (double h : b.handover_ms) {
        if (linked) {
          EXPECT_EQ(h, 0.0);
        } else {
          EXPECT_GE(h, 0.0);
        }
        sum_parts += h;
      }
      for (size_t s = 0; s < 3; ++s) {
        EXPECT_GE(b.shard_run_ms[s], kShardSleepsMs[s] * 0.8) << "s=" << s;
        sum_parts += b.shard_run_ms[s];
      }
      EXPECT_GE(b.total_ms, sum_parts - 1.0);
      const std::string line = FormatTextEncodeTimingLine(b);
      EXPECT_TRUE(absl::StartsWith(line, "OMNI_T2I_TEXT_ENCODE_TIMING {"))
          << line;
      EXPECT_THAT(sink.Messages(), ::testing::Contains(line));
    }
  }
}

TEST_F(Flux2StagesTest,
       KleinTextEncoderToDenoiserDeviceResidentHandoverParityAndFallback) {
  class FakeDeviceCopyOps final : public NvidiaDeviceCopyOps {
   public:
    bool Available() const override { return true; }
    bool CopyHostToDevice(uint64_t dst, const void* src,
                          size_t bytes) const override {
      std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst)), src,
                  bytes);
      return true;
    }
    bool CopyDeviceToDevice(uint64_t dst, uint64_t src,
                            size_t bytes) const override {
      std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst)),
                  reinterpret_cast<const void*>(static_cast<uintptr_t>(src)),
                  bytes);
      return true;
    }
    bool Copy2DDeviceToDevice(uint64_t dst_device, size_t dst_pitch,
                              size_t dst_x_bytes, uint64_t src_device,
                              size_t src_pitch, size_t width_bytes,
                              size_t height) const override {
      ++copy2d_calls_;
      if (fail_copy2d_) return false;
      auto* dst =
          reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst_device));
      const auto* src =
          reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(src_device));
      for (size_t r = 0; r < height; ++r) {
        std::memcpy(dst + r * dst_pitch + dst_x_bytes, src + r * src_pitch,
                    width_bytes);
      }
      return true;
    }
    bool Synchronize(uint64_t) const override {
      ++sync_calls_;
      return true;
    }
    bool fail_copy2d_ = false;
    mutable int copy2d_calls_ = 0;
    mutable int sync_calls_ = 0;
  };

  constexpr int kImgSize = 16;
  constexpr int kTokens = 1;
  constexpr int kPackedCh = 128;
  constexpr int kSeqLen = 4;
  constexpr int kHiddenDim = 4;
  constexpr int kPromptDim = 3 * kHiddenDim;
  constexpr int kDitHiddenDim = 8;
  constexpr int kRopeDim = 8;
  constexpr int kNumHeads = 2;
  constexpr int kHeadDim = 4;

  // Build deterministic FP16 embed table of 8 rows x kHiddenDim.
  std::string embed_table(8 * kHiddenDim * sizeof(uint16_t), '\0');
  for (int row = 0; row < 8; ++row) {
    for (int col = 0; col < kHiddenDim; ++col) {
      const uint16_t fp16 =
          static_cast<uint16_t>(0x3800u + row * 0x0100u + col * 0x0010u);
      const size_t off = (static_cast<size_t>(row) * kHiddenDim + col) * 2;
      embed_table[off] = static_cast<char>(fp16 & 0xFF);
      embed_table[off + 1] = static_cast<char>((fp16 >> 8) & 0xFF);
    }
  }

  auto run_pipeline = [&](bool link_device, bool fail_copy2d,
                          bool contend_lease) -> std::vector<float> {
    PushPromptSource prompt_source;
    std::array<std::unique_ptr<LiteRtRunner>, 3> te_runners;
    for (size_t s = 0; s < 3; ++s) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kSeqLen, kHiddenDim}, 4},
           {ElementType::Float32, {1, kNumHeads, kSeqLen, kSeqLen}, 4},
           {ElementType::Float32, {1, kSeqLen, kHeadDim}, 4},
           {ElementType::Float32, {1, kSeqLen, kHeadDim}, 4}},
          {{ElementType::Float32, {1, kSeqLen, kHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillRepeatedly([s](absl::string_view,
                              absl::Span<const TensorBuffer> ins,
                              absl::Span<const TensorBuffer> outs) {
            std::vector<float> h(kSeqLen * kHiddenDim, 0.0f);
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[0])
                            .Read<float>(absl::MakeSpan(h))
                            .HasValue());
            for (float& v : h) v += static_cast<float>(s + 1) * 10.0f;
            EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                            .Write<float>(absl::MakeConstSpan(h))
                            .HasValue());
            return absl::OkStatus();
          });
      te_runners[s] = std::move(r);
    }

    KleinTextEncoderStage::Config te_cfg;
    te_cfg.framing.seq_len = kSeqLen;
    te_cfg.framing.prefix_token_ids = {1};
    te_cfg.framing.suffix_token_ids = {2};
    te_cfg.framing.pad_token_id = 0;
    te_cfg.prompt_dim = kPromptDim;
    FakeDeviceCopyOps copy_ops;
    copy_ops.fail_copy2d_ = fail_copy2d;

    auto te_stage_or = KleinTextEncoderStage::CreateForTesting(
        &prompt_source, std::make_unique<FakeTokenizer>(support::TokenIds{3}),
        std::move(te_runners), embed_table, te_cfg,
        kLiteRtTensorBufferTypeHostMemory, &copy_ops);
    if (!te_stage_or.ok()) {
      ADD_FAILURE() << te_stage_or.status();
      return {};
    }
    auto te_stage = std::move(*te_stage_or);

    std::vector<float> captured_enc(kSeqLen * kPromptDim, -999.0f);
    KleinDenoiserStage::Runners dit_runners;
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(*r,
                    {{ElementType::Float32, {1, kTokens, kPackedCh}, 4},
                     {ElementType::Float32, {1, kSeqLen, kPromptDim}, 4},
                     {ElementType::Float32, {1}, 4}},
                    {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
                     {ElementType::Float32, {1, kSeqLen, kDitHiddenDim}, 4},
                     {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
                     {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
                     {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4},
                     {ElementType::Float32, {1, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillRepeatedly([&captured_enc](absl::string_view,
                                          absl::Span<const TensorBuffer> ins,
                                          absl::Span<const TensorBuffer> outs) {
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[1])
                            .Read<float>(absl::MakeSpan(captured_enc))
                            .HasValue());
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
      dit_runners.initial = std::move(r);
    }
    for (size_t i = 0; i < 2; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kSeqLen, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kSeqLen + kTokens, 1, kRopeDim}, 4},
           {ElementType::Float32, {1, kSeqLen + kTokens, 1, kRopeDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kSeqLen, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillRepeatedly(testing::Return(absl::OkStatus()));
      dit_runners.double_blocks[i] = std::move(r);
    }
    for (size_t i = 0; i < 4; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kSeqLen + kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kSeqLen + kTokens, 1, kRopeDim}, 4},
           {ElementType::Float32, {1, kSeqLen + kTokens, 1, kRopeDim}, 4},
           {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, kSeqLen + kTokens, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillRepeatedly(testing::Return(absl::OkStatus()));
      dit_runners.single_blocks[i] = std::move(r);
    }
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kSeqLen + kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, kTokens, kPackedCh}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillRepeatedly(testing::Return(absl::OkStatus()));
      dit_runners.final_stage = std::move(r);
    }

    Flux2ModelConfig dit_cfg;
    dit_cfg.img_size = kImgSize;
    dit_cfg.seq_len = kSeqLen;
    dit_cfg.prompt_dim = kPromptDim;
    dit_cfg.packed_ch = kPackedCh;
    dit_cfg.steps = 1;
    dit_cfg.is_klein = true;
    auto dit_stage_or = KleinDenoiserStage::CreateForTesting(
        te_stage.get(), dit_cfg, std::move(dit_runners),
        KleinDenoiserStage::InputIndices{}, env_.get(),
        kLiteRtTensorBufferTypeHostMemory);
    if (!dit_stage_or.ok()) {
      ADD_FAILURE() << dit_stage_or.status();
      return {};
    }
    auto dit_stage = std::move(*dit_stage_or);
    auto handover = dit_stage->GetPromptEmbedsHandover();
    EXPECT_NE(handover, nullptr);
    if (link_device) {
      EXPECT_TRUE(te_stage->TryLinkPromptEmbedsTarget(handover, &copy_ops));
    }

    DeviceBufferHandover::Lease contended_lease;
    if (contend_lease) {
      contended_lease = handover->TryAcquireLease();
      EXPECT_NE(contended_lease, nullptr);
    }

    EXPECT_OK(prompt_source.PushPrompt("hello"));
    EXPECT_OK(te_stage->Schedule());
    if (link_device && !fail_copy2d && !contend_lease) {
      EXPECT_TRUE(handover->IsInUse());
      EXPECT_EQ(copy_ops.copy2d_calls_, 3);
      // 1 sync for on-device mask broadcast + 1 sync for 2D prompt interleave.
      EXPECT_EQ(copy_ops.sync_calls_, 2);
    }
    contended_lease.reset();
    EXPECT_OK(dit_stage->Schedule());
    // Lease must be released as soon as the denoiser finishes its Euler loop.
    EXPECT_FALSE(handover->IsInUse());
    auto denoised = dit_stage->GetOutput();
    EXPECT_OK(denoised);
    return captured_enc;
  };

  const std::vector<float> host_enc =
      run_pipeline(/*link_device=*/false, /*fail_copy2d=*/false,
                   /*contend_lease=*/false);
  const std::vector<float> device_enc =
      run_pipeline(/*link_device=*/true, /*fail_copy2d=*/false,
                   /*contend_lease=*/false);
  const std::vector<float> fallback_fail_enc =
      run_pipeline(/*link_device=*/true, /*fail_copy2d=*/true,
                   /*contend_lease=*/false);
  const std::vector<float> fallback_busy_enc =
      run_pipeline(/*link_device=*/true, /*fail_copy2d=*/false,
                   /*contend_lease=*/true);

  EXPECT_EQ(device_enc, host_enc);
  EXPECT_EQ(fallback_fail_enc, host_enc);
  EXPECT_EQ(fallback_busy_enc, host_enc);
}

TEST_F(Flux2StagesTest,
       KleinTextEncoderDeviceBroadcastsMultiHeadMaskAndFallsBack) {
  class SequenceTokenizer : public support::Tokenizer {
   public:
    explicit SequenceTokenizer(std::vector<std::vector<int>> seq)
        : seq_(std::move(seq)) {}
    absl::StatusOr<support::TokenIds> TextToTokenIds(
        absl::string_view) const override {
      const size_t i = std::min(idx_++, seq_.size() - 1);
      return seq_[i];
    }
    absl::StatusOr<int> TokenToId(absl::string_view) override {
      return absl::UnimplementedError("unused");
    }
    absl::StatusOr<std::string> TokenIdsToText(absl::Span<const int>,
                                               bool) override {
      return absl::UnimplementedError("unused");
    }
    support::TokenizerType GetTokenizerType() const override {
      return support::TokenizerType::kHuggingFace;
    }
    std::vector<std::string> GetTokens() const override { return {}; }
    int GetVocabSize() const override { return 8; }

   private:
    std::vector<std::vector<int>> seq_;
    mutable size_t idx_ = 0;
  };

  class TrackingMaskCopyOps final : public NvidiaDeviceCopyOps {
   public:
    bool Available() const override { return true; }
    bool CopyHostToDevice(uint64_t dst, const void* src,
                          size_t bytes) const override {
      ++htod_calls_;
      last_htod_bytes_ = bytes;
      std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst)), src,
                  bytes);
      return true;
    }
    bool CopyDeviceToDevice(uint64_t dst, uint64_t src,
                            size_t bytes) const override {
      ++dtod_calls_;
      if (fail_dtod_) return false;
      std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst)),
                  reinterpret_cast<const void*>(static_cast<uintptr_t>(src)),
                  bytes);
      return true;
    }
    bool Copy2DDeviceToDevice(uint64_t, size_t, size_t, uint64_t, size_t,
                              size_t, size_t) const override {
      return false;
    }
    bool Synchronize(uint64_t) const override {
      ++sync_calls_;
      return true;
    }
    bool fail_dtod_ = false;
    mutable int htod_calls_ = 0;
    mutable int dtod_calls_ = 0;
    mutable int sync_calls_ = 0;
    mutable size_t last_htod_bytes_ = 0;
  };

  constexpr int kSeqLen = 6;
  constexpr int kHiddenDim = 4;
  constexpr int kHeadDim = 4;
  const std::string embed_table(8 * kHiddenDim * sizeof(uint16_t), '\0');

  // Verify exact bit-identity of piecewise `FillCausalPaddingAttentionMaskInto`
  // against the scalar reference across edge active lengths (0, mid, seq_len).
  for (int active_len : {0, 1, 3, kSeqLen - 1, kSeqLen}) {
    const float kCustomNeg = -123.5f;
    ASSERT_OK_AND_ASSIGN(auto mask, BuildCausalPaddingAttentionMask(
                                        kSeqLen, active_len, 3, kCustomNeg));
    for (int h = 0; h < 3; ++h) {
      for (int q = 0; q < kSeqLen; ++q) {
        for (int k = 0; k < kSeqLen; ++k) {
          const float expected = (k > q ? kCustomNeg : 0.0f) +
                                 (k >= active_len ? kCustomNeg : 0.0f);
          EXPECT_FLOAT_EQ(mask[(h * kSeqLen + q) * kSeqLen + k], expected);
        }
      }
    }
  }

  for (const auto& [num_heads, expected_dtod_per_update] :
       std::vector<std::pair<int, int>>{{5, 3}, {32, 5}}) {
    PushPromptSource prompt_source;
    std::vector<float> seen_mask(
        static_cast<size_t>(num_heads) * kSeqLen * kSeqLen, 0.0f);
    std::array<std::unique_ptr<LiteRtRunner>, 3> runners;
    for (size_t s = 0; s < 3; ++s) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kSeqLen, kHiddenDim}, 4},
           {ElementType::Float32, {1, num_heads, kSeqLen, kSeqLen}, 4},
           {ElementType::Float32, {1, kSeqLen, kHeadDim}, 4},
           {ElementType::Float32, {1, kSeqLen, kHeadDim}, 4}},
          {{ElementType::Float32, {1, kSeqLen, kHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillRepeatedly([s, &seen_mask](absl::string_view,
                                          absl::Span<const TensorBuffer> ins,
                                          absl::Span<const TensorBuffer>) {
            if (s == 0) {
              EXPECT_TRUE(const_cast<TensorBuffer&>(ins[1])
                              .Read<float>(absl::MakeSpan(seen_mask))
                              .HasValue());
            }
            return absl::OkStatus();
          });
      runners[s] = std::move(r);
    }

    KleinTextEncoderStage::Config te_cfg;
    te_cfg.framing.seq_len = kSeqLen;
    te_cfg.framing.prefix_token_ids = {1};
    te_cfg.framing.suffix_token_ids = {2};
    te_cfg.framing.pad_token_id = 0;
    te_cfg.prompt_dim = 3 * kHiddenDim;

    TrackingMaskCopyOps copy_ops;
    ASSERT_OK_AND_ASSIGN(
        auto stage,
        KleinTextEncoderStage::CreateForTesting(
            &prompt_source,
            std::make_unique<SequenceTokenizer>(
                std::vector<std::vector<int>>{{3}, {4}, {3, 4}, {3, 4, 5}}),
            std::move(runners), embed_table, te_cfg,
            kLiteRtTensorBufferTypeHostMemory, &copy_ops));

    // Prompt 0 (active_len=3): 1 single-plane H2D + doubling D2D + 1 sync.
    ASSERT_OK(prompt_source.PushPrompt("p0"));
    ASSERT_OK(stage->Schedule());
    ASSERT_OK(stage->GetOutput());
    EXPECT_EQ(copy_ops.htod_calls_, 1);
    EXPECT_EQ(copy_ops.last_htod_bytes_,
              static_cast<size_t>(kSeqLen) * kSeqLen * sizeof(float));
    EXPECT_EQ(copy_ops.dtod_calls_, expected_dtod_per_update);
    EXPECT_EQ(copy_ops.sync_calls_, 1);
    ASSERT_OK_AND_ASSIGN(
        auto expected_len3,
        BuildCausalPaddingAttentionMask(kSeqLen, /*active_len=*/3, num_heads));
    EXPECT_EQ(seen_mask, expected_len3);

    // Prompt 1 (same active_len=3): cache hit -> zero copies.
    ASSERT_OK(prompt_source.PushPrompt("p1"));
    ASSERT_OK(stage->Schedule());
    ASSERT_OK(stage->GetOutput());
    EXPECT_EQ(copy_ops.htod_calls_, 1);
    EXPECT_EQ(copy_ops.dtod_calls_, expected_dtod_per_update);

    // Prompt 2 (active_len=4): second device broadcast.
    ASSERT_OK(prompt_source.PushPrompt("p2"));
    ASSERT_OK(stage->Schedule());
    ASSERT_OK(stage->GetOutput());
    EXPECT_EQ(copy_ops.htod_calls_, 2);
    EXPECT_EQ(copy_ops.dtod_calls_, 2 * expected_dtod_per_update);
    EXPECT_EQ(copy_ops.sync_calls_, 2);
    ASSERT_OK_AND_ASSIGN(
        auto expected_len4,
        BuildCausalPaddingAttentionMask(kSeqLen, /*active_len=*/4, num_heads));
    EXPECT_EQ(seen_mask, expected_len4);

    // Prompt 3 (active_len=5) with injected D2D failure: falls back cleanly to
    // host lock and writes exact bit-identical mask.
    copy_ops.fail_dtod_ = true;
    ASSERT_OK(prompt_source.PushPrompt("p3"));
    ASSERT_OK(stage->Schedule());
    ASSERT_OK(stage->GetOutput());
    ASSERT_OK_AND_ASSIGN(
        auto expected_len5,
        BuildCausalPaddingAttentionMask(kSeqLen, /*active_len=*/5, num_heads));
    EXPECT_EQ(seen_mask, expected_len5);
  }
}

TEST_F(Flux2StagesTest,
       Flux2DenoiserHandoverParityQueuedHostBlockingAndFailureCleanup) {
  class FakeDeviceCopyOps final : public NvidiaDeviceCopyOps {
   public:
    bool Available() const override { return true; }
    bool CopyHostToDevice(uint64_t dst, const void* src,
                          size_t bytes) const override {
      std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst)), src,
                  bytes);
      return true;
    }
    bool CopyDeviceToDevice(uint64_t dst, uint64_t src,
                            size_t bytes) const override {
      ++dtod_calls_;
      if (fail_dtod_) return false;
      std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst)),
                  reinterpret_cast<const void*>(static_cast<uintptr_t>(src)),
                  bytes);
      return true;
    }
    bool Copy2DDeviceToDevice(uint64_t, size_t, size_t, uint64_t, size_t,
                              size_t, size_t) const override {
      return false;
    }
    bool Synchronize(uint64_t) const override {
      ++sync_calls_;
      return true;
    }
    bool fail_dtod_ = false;
    mutable int dtod_calls_ = 0;
    mutable int sync_calls_ = 0;
  };

  constexpr int kImgSize = 16;
  constexpr int kTokens = 1;
  constexpr int kPackedCh = 128;
  constexpr int kSeqLen = 12;
  constexpr int kPromptDim = 4;
  constexpr size_t kPromptElems = kSeqLen * kPromptDim;

  auto run_bonsai_parity = [&](bool link_device,
                               bool fail_dtod) -> std::vector<float> {
    PushPromptSource prompt_source;
    auto te_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(*te_runner,
                  {{ElementType::Int32, {1, kSeqLen}, 4},
                   {ElementType::Int32, {1, kSeqLen}, 4}},
                  {{ElementType::Float32, {1, kSeqLen, kPromptDim}, 4}});
    EXPECT_CALL(*te_runner, Run(absl::string_view(""), _, _))
        .WillRepeatedly([](absl::string_view, absl::Span<const TensorBuffer>,
                           absl::Span<const TensorBuffer> outs) {
          std::vector<float> vals(kPromptElems);
          for (size_t i = 0; i < kPromptElems; ++i) {
            vals[i] = 1.5f + static_cast<float>(i) * 0.25f;
          }
          EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                          .Write<float>(absl::MakeConstSpan(vals))
                          .HasValue());
          return absl::OkStatus();
        });
    FakeDeviceCopyOps copy_ops;
    copy_ops.fail_dtod_ = fail_dtod;
    TextEncoderStage::Config te_cfg;
    te_cfg.seq_len = kSeqLen;
    te_cfg.prefix_token_ids = {1};
    te_cfg.suffix_token_ids = {2};
    auto te_or = TextEncoderStage::Create(
        &prompt_source, std::make_unique<FakeTokenizer>(support::TokenIds{3}),
        std::move(te_runner), te_cfg);
    if (!te_or.ok()) {
      ADD_FAILURE() << te_or.status();
      return {};
    }
    auto te_stage = std::move(*te_or);

    std::vector<float> seen_enc(kPromptElems, -1.0f);
    auto dit_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(*dit_runner,
                  {{ElementType::Float32, {1, kTokens, kPackedCh}, 4},
                   {ElementType::Float32, {1, kSeqLen, kPromptDim}, 4},
                   {ElementType::Float32, {1}, 4},
                   {ElementType::Float32, {kTokens, 4}, 4},
                   {ElementType::Float32, {kSeqLen, 4}, 4}},
                  {{ElementType::Float32, {1, kTokens, kPackedCh}, 4}});
    EXPECT_CALL(*dit_runner, Run(absl::string_view(""), _, _))
        .WillRepeatedly([&seen_enc](absl::string_view,
                                    absl::Span<const TensorBuffer> ins,
                                    absl::Span<const TensorBuffer> outs) {
          EXPECT_TRUE(const_cast<TensorBuffer&>(ins[1])
                          .Read<float>(absl::MakeSpan(seen_enc))
                          .HasValue());
          std::vector<float> zeros(kTokens * kPackedCh, 0.0f);
          EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                          .Write<float>(absl::MakeConstSpan(zeros))
                          .HasValue());
          return absl::OkStatus();
        });

    Flux2ModelConfig cfg;
    cfg.img_size = kImgSize;
    cfg.seq_len = kSeqLen;
    cfg.prompt_dim = kPromptDim;
    cfg.packed_ch = kPackedCh;
    cfg.steps = 1;
    cfg.is_klein = false;
    auto dit_or = Flux2DenoiserStage::CreateForTesting(
        te_stage.get(), cfg, std::move(dit_runner),
        Flux2DenoiserStage::InputIndices{}, kLiteRtTensorBufferTypeHostMemory);
    if (!dit_or.ok()) {
      ADD_FAILURE() << dit_or.status();
      return {};
    }
    auto dit_stage = std::move(*dit_or);
    auto handover = dit_stage->GetPromptEmbedsHandover();
    EXPECT_NE(handover, nullptr);
    if (link_device) {
      EXPECT_TRUE(te_stage->TryLinkPromptEmbedsTarget(
          handover, &copy_ops, kLiteRtTensorBufferTypeHostMemory));
    }

    EXPECT_OK(prompt_source.PushPrompt("bonsai"));
    EXPECT_OK(te_stage->Schedule());
    if (link_device && !fail_dtod) {
      EXPECT_TRUE(handover->IsInUse());
      EXPECT_EQ(copy_ops.dtod_calls_, 1);
      EXPECT_EQ(copy_ops.sync_calls_, 1);
    }
    EXPECT_OK(dit_stage->Schedule());
    EXPECT_FALSE(handover->IsInUse());
    EXPECT_OK(dit_stage->GetOutput());
    return seen_enc;
  };

  const std::vector<float> host_enc =
      run_bonsai_parity(/*link_device=*/false, /*fail_dtod=*/false);
  const std::vector<float> dev_enc =
      run_bonsai_parity(/*link_device=*/true, /*fail_dtod=*/false);
  const std::vector<float> fallback_enc =
      run_bonsai_parity(/*link_device=*/true, /*fail_dtod=*/true);
  EXPECT_EQ(dev_enc, host_enc);
  EXPECT_EQ(fallback_enc, host_enc);

  // Verify (a) queued host-fallback prompt blocks premature device lease for
  // prompt 3 after prompt 1 completes, (b) pre-loop setup failure (bad
  // init_latent) does not write `enc`, and (c) step-0 Run() failure clears
  // `enc` before a subsequent device-handover prompt runs.
  class CustomMetaPromptSource : public PromptSource {
   public:
    void Push(absl::string_view text, ImageGenInputMetadata meta = {}) {
      PushOutput(Text2ImagePrompt{
          .metadata = std::move(meta),
          .text = std::string(text),
      });
    }
    void Finish() override {}

   protected:
    bool NeedScheduleInternal() const override { return false; }
    absl::Status ScheduleInternal() override { return absl::OkStatus(); }
  };
  CustomMetaPromptSource prompt_source;
  auto te_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(*te_runner,
                {{ElementType::Int32, {1, kSeqLen}, 4},
                 {ElementType::Int32, {1, kSeqLen}, 4}},
                {{ElementType::Float32, {1, kSeqLen, kPromptDim}, 4}});
  int te_call = 0;
  EXPECT_CALL(*te_runner, Run(absl::string_view(""), _, _))
      .WillRepeatedly([&te_call](absl::string_view,
                                 absl::Span<const TensorBuffer>,
                                 absl::Span<const TensorBuffer> outs) {
        ++te_call;
        std::vector<float> vals(kPromptElems, static_cast<float>(te_call * 10));
        EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                        .Write<float>(absl::MakeConstSpan(vals))
                        .HasValue());
        return absl::OkStatus();
      });
  FakeDeviceCopyOps copy_ops;
  TextEncoderStage::Config te_cfg;
  te_cfg.seq_len = kSeqLen;
  te_cfg.prefix_token_ids = {1};
  te_cfg.suffix_token_ids = {2};
  ASSERT_OK_AND_ASSIGN(
      auto te_stage,
      TextEncoderStage::Create(
          &prompt_source, std::make_unique<FakeTokenizer>(support::TokenIds{3}),
          std::move(te_runner), te_cfg));

  auto dit_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(*dit_runner,
                {{ElementType::Float32, {1, kTokens, kPackedCh}, 4},
                 {ElementType::Float32, {1, kSeqLen, kPromptDim}, 4},
                 {ElementType::Float32, {1}, 4},
                 {ElementType::Float32, {kTokens, 4}, 4},
                 {ElementType::Float32, {kSeqLen, 4}, 4}},
                {{ElementType::Float32, {1, kTokens, kPackedCh}, 4}});
  bool fail_next_dit_run = false;
  std::vector<float> last_dit_enc(kPromptElems, -1.0f);
  EXPECT_CALL(*dit_runner, Run(absl::string_view(""), _, _))
      .WillRepeatedly([&](absl::string_view,
                          absl::Span<const TensorBuffer> ins,
                          absl::Span<const TensorBuffer> outs) -> absl::Status {
        EXPECT_TRUE(const_cast<TensorBuffer&>(ins[1])
                        .Read<float>(absl::MakeSpan(last_dit_enc))
                        .HasValue());
        if (fail_next_dit_run) {
          fail_next_dit_run = false;
          return absl::UnavailableError("injected step-0 failure");
        }
        std::vector<float> zeros(kTokens * kPackedCh, 0.0f);
        EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                        .Write<float>(absl::MakeConstSpan(zeros))
                        .HasValue());
        return absl::OkStatus();
      });

  Flux2ModelConfig cfg;
  cfg.img_size = kImgSize;
  cfg.seq_len = kSeqLen;
  cfg.prompt_dim = kPromptDim;
  cfg.packed_ch = kPackedCh;
  cfg.steps = 1;
  cfg.is_klein = false;
  ASSERT_OK_AND_ASSIGN(
      auto dit_stage,
      Flux2DenoiserStage::CreateForTesting(
          te_stage.get(), cfg, std::move(dit_runner),
          Flux2DenoiserStage::InputIndices{},
          kLiteRtTensorBufferTypeHostMemory));
  auto handover = dit_stage->GetPromptEmbedsHandover();
  ASSERT_NE(handover, nullptr);
  ASSERT_TRUE(te_stage->TryLinkPromptEmbedsTarget(
      handover, &copy_ops, kLiteRtTensorBufferTypeHostMemory));

  // Prompt 1 (value=10): device handover; Prompt 2 (value=20): queued host
  // fallback while Prompt 1 holds the lease.
  prompt_source.Push("p1");
  ASSERT_OK(te_stage->Schedule());
  EXPECT_EQ(copy_ops.dtod_calls_, 1);
  prompt_source.Push("p2");
  ASSERT_OK(te_stage->Schedule());
  EXPECT_EQ(copy_ops.dtod_calls_, 1);

  // Prompt 1 finishes in denoiser, but Prompt 2 is still queued -> handover
  // MUST remain in use so Prompt 3 (value=30) cannot steal the device buffer.
  ASSERT_OK(dit_stage->Schedule());
  ASSERT_OK(dit_stage->GetOutput());
  EXPECT_FLOAT_EQ(last_dit_enc[0], 10.0f);
  EXPECT_TRUE(handover->IsInUse());

  // Prompt 3 runs in text encoder while Prompt 2 is still queued: must fall
  // back to host (dtod_calls_ remains 1).
  prompt_source.Push("p3");
  ASSERT_OK(te_stage->Schedule());
  EXPECT_EQ(copy_ops.dtod_calls_, 1);

  // Drain Prompt 2 (value=20) and Prompt 3 (value=30) with step-0 Run()
  // failing on Prompt 3 -> handover marks deferred host-write state dirty so
  // the next prompt cannot bypass host upload via a device lease.
  ASSERT_OK(dit_stage->Schedule());
  ASSERT_OK(dit_stage->GetOutput());
  EXPECT_FLOAT_EQ(last_dit_enc[0], 20.0f);
  fail_next_dit_run = true;
  EXPECT_THAT(dit_stage->Schedule(), StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_FALSE(handover->IsInUse());
  EXPECT_TRUE(handover->IsHostWriteDirty());
  EXPECT_EQ(handover->TryAcquireLease(), nullptr);

  // Prompt 4 (value=40): forced onto the host path while `IsHostWriteDirty()`
  // is true (`dtod_calls_` stays 1); its successful step-0 `Run()` consumes
  // the host write and clears `IsHostWriteDirty()`.
  prompt_source.Push("p4");
  ASSERT_OK(te_stage->Schedule());
  EXPECT_EQ(copy_ops.dtod_calls_, 1);
  ASSERT_OK(dit_stage->Schedule());
  ASSERT_OK(dit_stage->GetOutput());
  EXPECT_FLOAT_EQ(last_dit_enc[0], 40.0f);
  EXPECT_FALSE(handover->IsHostWriteDirty());

  // Prompt 5 (value=50): device handover resumes cleanly once dirty state is
  // cleared (`dtod_calls_` increments to 2).
  prompt_source.Push("p5");
  ASSERT_OK(te_stage->Schedule());
  EXPECT_EQ(copy_ops.dtod_calls_, 2);
  ASSERT_OK(dit_stage->Schedule());
  ASSERT_OK(dit_stage->GetOutput());
  EXPECT_FLOAT_EQ(last_dit_enc[0], 50.0f);

  // Prompt 6 (value=60): host fallback that fails pre-loop setup (bad
  // init_latent) must NOT overwrite `enc` (still holds 50.0f) or dirty it.
  copy_ops.fail_dtod_ = true;
  ImageGenInputMetadata bad_meta;
  bad_meta.init_latent = InitLatentTensor{
      .source_shape = {1, kPackedCh, 2, 2},
      .channels = kPackedCh,
      .grid_h = 2,
      .grid_w = 2,
      .nchw_data =
          std::make_shared<const std::vector<float>>(kPackedCh * 4, 1.0f),
  };
  prompt_source.Push("p6", bad_meta);
  ASSERT_OK(te_stage->Schedule());
  EXPECT_THAT(dit_stage->Schedule(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  std::vector<float> after_setup_err(kPromptElems, -1.0f);
  ASSERT_TRUE(const_cast<TensorBuffer&>(handover->buffer())
                  .Read<float>(absl::MakeSpan(after_setup_err))
                  .HasValue());
  EXPECT_FLOAT_EQ(after_setup_err[0], 50.0f);
  EXPECT_FALSE(handover->IsInUse());
  EXPECT_FALSE(handover->IsHostWriteDirty());
}

TEST(Flux2FactoryWiringTest, CreateBonsaiComponentsWiresPromptHandoverCleanly) {
  constexpr int kImgSize = 16;
  constexpr int kGrid = kImgSize / 16;
  constexpr int kTokens = kGrid * kGrid;
  constexpr int kSeqLen = 16;
  constexpr int kPromptDim = 8;
  constexpr int kPackedCh = 128;

  const std::filesystem::path root =
      std::filesystem::path(::testing::TempDir()) / "flux2_bonsai_wiring_test";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  absl::Cleanup rm_root = [&] {
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
  };
  const std::filesystem::path bundle = root / "bonsai.litertlm";
  constexpr absl::string_view kMinimalHfTokenizerJson = R"({
    "version": "1.0",
    "truncation": null,
    "padding": null,
    "added_tokens": [],
    "normalizer": null,
    "pre_tokenizer": {"type": "WhitespaceSplit"},
    "post_processor": null,
    "decoder": null,
    "model": {
      "type": "WordLevel",
      "vocab": {"<|endoftext|>": 0, "user": 1, "fox": 2},
      "unk_token": "<|endoftext|>"
    }
  })";
  ASSERT_OK_AND_ASSIGN(
      TestBundleSection tok_sec,
      MakeZlibTokenizerSection(lm::schema::AnySectionDataType_HF_Tokenizer_Zlib,
                               kMinimalHfTokenizerJson));
  const std::string te_tflite = BuildMinimalTfliteModelBuffer(
      {TestTensorSpec{.name = "args_0",
                      .dims = {1, kSeqLen},
                      .type = tflite::TensorType_INT32},
       TestTensorSpec{.name = "args_1",
                      .dims = {1, kSeqLen},
                      .type = tflite::TensorType_INT32}},
      {TestTensorSpec{.name = "output_0",
                      .dims = {1, kSeqLen, kPromptDim}}});
  const std::string dit_tflite = BuildMinimalTfliteModelBuffer(
      {TestTensorSpec{.name = "args_0", .dims = {1, kTokens, kPackedCh}},
       TestTensorSpec{.name = "args_1", .dims = {1, kSeqLen, kPromptDim}},
       TestTensorSpec{.name = "args_2", .dims = {1}},
       TestTensorSpec{.name = "args_3", .dims = {kTokens, 4}},
       TestTensorSpec{.name = "args_4", .dims = {kSeqLen, 4}}},
      {TestTensorSpec{.name = "output_0", .dims = {1, kTokens, kPackedCh}}});
  const std::string vae_tflite = BuildMinimalTfliteModelBuffer(
      {TestTensorSpec{.name = "args_0", .dims = {1, 32, 2 * kGrid, 2 * kGrid}}},
      {TestTensorSpec{.name = "output_0", .dims = {1, 3, kImgSize, kImgSize}}});
  lm::proto::Text2ImageMetadata meta;
  auto* bonsai_params = meta.mutable_image_gen_model_type()
                            ->mutable_bonsai_flux2()
                            ->mutable_flux2_params();
  bonsai_params->set_img_size(kImgSize);
  bonsai_params->set_seq_len(kSeqLen);
  bonsai_params->set_prompt_dim(kPromptDim);
  bonsai_params->set_packed_ch(kPackedCh);
  bonsai_params->set_default_steps(1);
  ASSERT_OK(WriteLitertLmTestBundle(
      bundle,
      {TestBundleSection{
           .data_type = lm::schema::AnySectionDataType_Text2ImageMetadataProto,
           .bytes = meta.SerializeAsString()},
       std::move(tok_sec),
       MakeTfLiteModelSection("tf_lite_text_encoder", te_tflite),
       MakeTfLiteModelSection("tf_lite_image_denoiser", dit_tflite),
       MakeTfLiteModelSection("tf_lite_image_decoder", vae_tflite)}));

  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  auto shared_env = std::make_shared<Environment>(std::move(*env_or));
  ASSERT_OK_AND_ASSIGN(auto lm_res, CreateLmModelResources(bundle.string()));
  auto resources = std::make_shared<ModelResources>(shared_env);
  resources->SetLmModelResources(lm_res);

  Flux2ModelConfig cfg;
  cfg.img_size = kImgSize;
  cfg.seq_len = kSeqLen;
  cfg.prompt_dim = kPromptDim;
  cfg.packed_ch = kPackedCh;
  cfg.steps = 1;
  cfg.is_klein = false;
  ASSERT_OK(InitFlux2Resources(cfg, bundle.string(), ":nocache",
                               lm::Backend::CPU, /*num_threads=*/1, *shared_env,
                               *resources));
  std::vector<std::unique_ptr<internal::StageBase>> stages;
  Stage<Output>* output_stage = nullptr;
  ASSERT_OK(CreateFlux2Components(cfg, bundle.string(),
                                  std::make_unique<PushPromptSource>(),
                                  resources, stages, &output_stage));
  ASSERT_EQ(stages.size(), 4u);
  ASSERT_NE(output_stage, nullptr);
}

TEST_F(Flux2StagesTest, DenoisersRejectUndersizedPromptEmbedsOnHostPath) {
  class StubTextEncoderStage
      : public SingleThreadedStageWithDeque<TextEncoderOutput> {
   public:
    void Push(TextEncoderOutput out) { PushOutput(std::move(out)); }

   protected:
    bool NeedScheduleInternal() const override { return false; }
    absl::Status ScheduleInternal() override {
      SetState(State::kIdle);
      return absl::OkStatus();
    }
  };

  constexpr int kImgSize = 16;
  constexpr int kTokens = 1;
  constexpr int kSeqLen = 4;
  constexpr int kPromptDim = 8;
  constexpr int kPackedCh = 128;
  constexpr int kDitHiddenDim = 8;
  constexpr int kDitHeadDim = 8;
  constexpr int kJointTokens = kSeqLen + kTokens;

  // 1. Flux2DenoiserStage rejects empty and undersized host prompt_embeds.
  {
    StubTextEncoderStage te_stage;
    auto dit_runner = std::make_unique<MockLiteRtRunner>();
    ExpectBuffers(*dit_runner,
                  {{ElementType::Float32, {1, kTokens, kPackedCh}, 4},
                   {ElementType::Float32, {1, kSeqLen, kPromptDim}, 4},
                   {ElementType::Float32, {1}, 4},
                   {ElementType::Float32, {kTokens, 4}, 4},
                   {ElementType::Float32, {kSeqLen, 4}, 4}},
                  {{ElementType::Float32, {1, kTokens, kPackedCh}, 4}});
    EXPECT_CALL(*dit_runner, Run(_, _, _)).Times(0);

    Flux2ModelConfig cfg;
    cfg.img_size = kImgSize;
    cfg.seq_len = kSeqLen;
    cfg.prompt_dim = kPromptDim;
    cfg.packed_ch = kPackedCh;
    cfg.steps = 1;
    cfg.is_klein = false;
    ASSERT_OK_AND_ASSIGN(
        auto dit_stage,
        Flux2DenoiserStage::Create(&te_stage, cfg, std::move(dit_runner)));

    te_stage.Push(TextEncoderOutput{});
    EXPECT_THAT(dit_stage->Schedule(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("prompt_embeds size")));

    TextEncoderOutput undersized;
    undersized.prompt_embeds.assign(kSeqLen * kPromptDim - 1, 1.0f);
    te_stage.Push(std::move(undersized));
    EXPECT_THAT(dit_stage->Schedule(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("prompt_embeds size")));
  }

  // 2. KleinDenoiserStage rejects empty and undersized host prompt_embeds.
  {
    StubTextEncoderStage te_stage;
    KleinDenoiserStage::Runners runners;
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kTokens, kPackedCh}, 4},
           {ElementType::Float32, {1, kSeqLen, kPromptDim}, 4},
           {ElementType::Float32, {1}, 4}},
          {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kSeqLen, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(_, _, _)).Times(0);
      runners.initial = std::move(r);
    }
    for (int i = 0; i < 2; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kSeqLen, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4},
           {ElementType::Float32, {1, 6 * kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, kTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kSeqLen, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(_, _, _)).Times(0);
      runners.double_blocks[i] = std::move(r);
    }
    for (int i = 0; i < 4; ++i) {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, kJointTokens, 1, kDitHeadDim}, 4},
           {ElementType::Float32, {1, 3 * kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4}});
      EXPECT_CALL(*r, Run(_, _, _)).Times(0);
      runners.single_blocks[i] = std::move(r);
    }
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      ExpectBuffers(
          *r,
          {{ElementType::Float32, {1, kJointTokens, kDitHiddenDim}, 4},
           {ElementType::Float32, {1, kDitHiddenDim}, 4}},
          {{ElementType::Float32, {1, kTokens, kPackedCh}, 4}});
      EXPECT_CALL(*r, Run(_, _, _)).Times(0);
      runners.final_stage = std::move(r);
    }

    Flux2ModelConfig cfg;
    cfg.img_size = kImgSize;
    cfg.seq_len = kSeqLen;
    cfg.prompt_dim = kPromptDim;
    cfg.packed_ch = kPackedCh;
    cfg.steps = 1;
    cfg.is_klein = true;
    ASSERT_OK_AND_ASSIGN(
        auto dit_stage,
        KleinDenoiserStage::Create(&te_stage, cfg, std::move(runners)));

    te_stage.Push(TextEncoderOutput{});
    EXPECT_THAT(dit_stage->Schedule(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("prompt_embeds size")));

    TextEncoderOutput undersized;
    undersized.prompt_embeds.assign(kSeqLen * kPromptDim - 1, 1.0f);
    te_stage.Push(std::move(undersized));
    EXPECT_THAT(dit_stage->Schedule(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("prompt_embeds size")));
  }
}

TEST_F(Flux2StagesTest,
       Flux2DenoiserStagePreservesStaticPositionIdsAcrossPrompts) {
  Flux2ModelConfig config;
  config.seq_len = 8;
  config.prompt_dim = 4;
  config.img_size = 32;  // 2x2 grid = 4 tokens.
  config.packed_ch = 128;
  config.steps = 2;
  config.default_seed = 42;

  constexpr int kGridDim = 2;
  constexpr int kTokens = kGridDim * kGridDim;
  constexpr size_t kLatentElems = static_cast<size_t>(kTokens) * 128;
  const std::vector<float> expected_img_ids =
      BuildImagePositionIds(kGridDim, kGridDim);
  const std::vector<float> expected_txt_ids =
      BuildTextPositionIds(config.seq_len);

  class FakeTeStage : public SingleThreadedStageWithDeque<TextEncoderOutput> {
   public:
    void Push(TextEncoderOutput out) { PushOutput(std::move(out)); }

   protected:
    bool NeedScheduleInternal() const override { return false; }
    absl::Status ScheduleInternal() override { return absl::OkStatus(); }
  };

  FakeTeStage te_stage;
  auto dit_runner = std::make_unique<MockLiteRtRunner>();
  ExpectBuffers(
      *dit_runner,
      {{ElementType::Float32, {1, kTokens, 128}, 4},
       {ElementType::Float32, {1, config.seq_len, config.prompt_dim}, 4},
       {ElementType::Float32, {1}, 4},
       {ElementType::Float32, {kTokens, 4}, 4},
       {ElementType::Float32, {config.seq_len, 4}, 4}},
      {{ElementType::Float32, {1, kTokens, 128}, 4}});

  int run_calls = 0;
  EXPECT_CALL(*dit_runner, Run(absl::string_view(""), _, _))
      .Times(4)  // 2 prompts x 2 steps.
      .WillRepeatedly([&](absl::string_view,
                          absl::Span<const TensorBuffer> inputs,
                          absl::Span<const TensorBuffer> outputs) {
        ++run_calls;
        std::vector<float> got_img_ids(expected_img_ids.size(), -1.0f);
        std::vector<float> got_txt_ids(expected_txt_ids.size(), -1.0f);
        EXPECT_TRUE(const_cast<TensorBuffer&>(inputs[3])
                        .Read<float>(absl::MakeSpan(got_img_ids))
                        .HasValue());
        EXPECT_TRUE(const_cast<TensorBuffer&>(inputs[4])
                        .Read<float>(absl::MakeSpan(got_txt_ids))
                        .HasValue());
        EXPECT_EQ(got_img_ids, expected_img_ids);
        EXPECT_EQ(got_txt_ids, expected_txt_ids);

        // Constant velocity 2.0 on prompt 1 (runs 1-2) and 3.0 on prompt 2
        // (runs 3-4). Sum(dt) = -1 -> final_lat = init_lat - vel.
        const float vel_val = (run_calls <= 2) ? 2.0f : 3.0f;
        std::vector<float> vel(kLatentElems, vel_val);
        EXPECT_TRUE(
            const_cast<TensorBuffer&>(outputs[0]).Write<float>(vel).HasValue());
        return absl::OkStatus();
      });

  ASSERT_OK_AND_ASSIGN(
      auto denoiser,
      Flux2DenoiserStage::Create(&te_stage, config, std::move(dit_runner)));

  for (int p = 0; p < 2; ++p) {
    TextEncoderOutput te_out;
    te_out.prompt_embeds.assign(config.seq_len * config.prompt_dim, 0.25f);
    te_out.metadata.num_inference_steps = 0;
    te_out.metadata.init_latent = InitLatentTensor{
        .source_shape = {1, 128, kGridDim, kGridDim},
        .channels = 128,
        .grid_h = kGridDim,
        .grid_w = kGridDim,
        .nchw_data = std::make_shared<const std::vector<float>>(kLatentElems,
                                                                10.0f),
    };
    te_stage.Push(std::move(te_out));
    ASSERT_OK(denoiser->Schedule());
    ASSERT_OK_AND_ASSIGN(DenoisedLatents out, denoiser->GetOutput());
    ASSERT_EQ(out.packed_latents.size(), kLatentElems);
    EXPECT_NEAR(out.packed_latents[0], (p == 0) ? 8.0f : 7.0f, 1e-4f);
  }
}

TEST(Flux2MathTest, RejectsOversizedOrMismatchedInputsBeforeAllocating) {
  const std::vector<float> bn_scale(128, 1.0f);
  const std::vector<float> bn_shift(128, 0.0f);
  const std::vector<float> small_packed(128, 0.0f);
  std::vector<float> small_out(128, 0.0f);

  // Oversized grid dimensions must fail validation without allocating.
  EXPECT_THAT(UnpatchifyLatents(small_packed, /*grid_h=*/100000,
                                /*grid_w=*/100000, bn_scale, bn_shift),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(UnpatchifyLatentsInto(small_packed, /*grid_h=*/65536,
                                    /*grid_w=*/512, bn_scale, bn_shift,
                                    absl::MakeSpan(small_out)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Patch multiplication overflow (`grid_h * 2 > INT_MAX`).
  EXPECT_THAT(
      UnpatchifyLatents(small_packed,
                        /*grid_h=*/std::numeric_limits<int>::max() / 2 + 1,
                        /*grid_w=*/1, bn_scale, bn_shift),
      StatusIs(absl::StatusCode::kInvalidArgument));
  // Mismatched bn_scale/bn_shift fails before allocation.
  EXPECT_THAT(UnpatchifyLatents(small_packed, /*grid_h=*/100000,
                                /*grid_w=*/100000, std::vector<float>(10, 1.0f),
                                bn_shift),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Oversized causal mask fails before allocation.
  EXPECT_THAT(BuildCausalPaddingAttentionMask(/*seq_len=*/100000,
                                              /*active_len=*/1,
                                              /*num_heads=*/1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildCausalPaddingAttentionMask(/*seq_len=*/4,
                                              /*active_len=*/5,
                                              /*num_heads=*/100000000),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Oversized / invalid embedding lookup fails before allocation.
  const std::vector<int32_t> tokens(1000, 0);
  EXPECT_THAT(LookupFp16TokenEmbeddings(tokens, /*fp16_table_bytes=*/"",
                                        /*hidden_dim=*/100000000),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::text2image
