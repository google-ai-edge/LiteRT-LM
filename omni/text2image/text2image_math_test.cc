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

#include "omni/text2image/text2image_math.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "omni/base/io_types.h"
#include "omni/text2image/io_types.h"
#include "omni/utils/npy_reader.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK_AND_ASSIGN

namespace litert::omni::text2image {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::HasSubstr;

uint32_t FloatToBits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

TEST(Text2ImageMathTest, SampleGaussianLatentsIsDeterministicAndSeedDependent) {
  EXPECT_TRUE(SampleGaussianLatents(/*count=*/0, /*seed=*/42).empty());

  const std::vector<float> a = SampleGaussianLatents(/*count=*/16, /*seed=*/42);
  const std::vector<float> b = SampleGaussianLatents(/*count=*/16, /*seed=*/42);
  const std::vector<float> c = SampleGaussianLatents(/*count=*/16, /*seed=*/99);
  EXPECT_EQ(a.size(), 16);
  EXPECT_EQ(a, b);
  EXPECT_NE(a, c);
}

TEST(Text2ImageMathTest, ConvertNchwToRgb888ClampsAndHandlesNonFinite) {
  // 2 pixels: [-1, 0, 1] -> (0, 128, 255) and [2, 0, -2] -> (255, 128, 0).
  const std::vector<float> nchw = {
      -1.0f, 2.0f,   // R
      0.0f,  0.0f,   // G
      1.0f,  -2.0f,  // B
  };
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> rgb,
                       ConvertNchwToRgb888(nchw, /*height=*/1, /*width=*/2));
  EXPECT_THAT(rgb, ElementsAre(0, 128, 255, 255, 128, 0));

  const std::vector<float> nonfinite = {
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
  };
  ASSERT_OK_AND_ASSIGN(
      std::vector<uint8_t> nonfinite_rgb,
      ConvertNchwToRgb888(nonfinite, /*height=*/1, /*width=*/1));
  EXPECT_THAT(nonfinite_rgb, ElementsAre(0, 255, 0));

  EXPECT_THAT(ConvertNchwToRgb888(nchw, /*height=*/0, /*width=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ConvertNchwToRgb888(nchw, /*height=*/-1, /*width=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ConvertNchwToRgb888(nchw, /*height=*/1, /*width=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ConvertNchwToRgb888(nchw, /*height=*/1, /*width=*/-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ConvertNchwToRgb888(nchw, /*height=*/2, /*width=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  constexpr int kMaxInt = std::numeric_limits<int>::max();
  EXPECT_THAT(
      ConvertNchwToRgb888(/*nchw=*/{}, /*height=*/kMaxInt,
                          /*width=*/kMaxInt),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("overflow")));
}

TEST(Text2ImageMathTest, ConvertNchwToRgb888MatchesLroundReferenceExactly) {
  auto lround_ref = [](float v) -> uint8_t {
    const float clamped = std::clamp(v * 0.5f + 0.5f, 0.0f, 1.0f);
    return static_cast<uint8_t>(
        std::lround(std::isfinite(clamped) ? clamped * 255.0f : 0.0f));
  };

  std::vector<float> samples = {
      std::numeric_limits<float>::quiet_NaN(),
      -std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::max(),
      std::numeric_limits<float>::lowest(),
      std::numeric_limits<float>::denorm_min(),
      -std::numeric_limits<float>::denorm_min(),
      -0.0f,
      0.0f,
      -1.0f,
      1.0f,
      -2.0f,
      2.0f,
  };
  // Include every midpoint `(k + 0.5) / 255` and its +/-2 ULP neighbors
  // (specifically covering `v = -1 + 1/255` where `clamped * 255 == 0.5 - 1ulp`
  // would round up under naive `+ 0.5f`).
  for (int k = 0; k < 255; ++k) {
    const double unit = (static_cast<double>(k) + 0.5) / 255.0;
    const float v_mid = static_cast<float>((unit - 0.5) * 2.0);
    samples.push_back(v_mid);
    float lo = v_mid;
    float hi = v_mid;
    for (int step = 0; step < 2; ++step) {
      lo = std::nextafter(lo, -2.0f);
      hi = std::nextafter(hi, 2.0f);
      samples.push_back(lo);
      samples.push_back(hi);
    }
  }
  // Dense sweep across `[-1.25, 1.25]`.
  for (int i = 0; i <= 2500; ++i) {
    samples.push_back(-1.25f + 2.5f * static_cast<float>(i) / 2500.0f);
  }
  // Pad to a multiple of 3 for NCHW `[1, 3, 1, width]`.
  while (samples.size() % 3 != 0) {
    samples.push_back(0.0f);
  }
  const int width = static_cast<int>(samples.size() / 3);
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> actual,
                       ConvertNchwToRgb888(samples, /*height=*/1, width));
  ASSERT_EQ(actual.size(), samples.size());
  for (int i = 0; i < width; ++i) {
    EXPECT_EQ(actual[i * 3 + 0], lround_ref(samples[i])) << "R idx=" << i;
    EXPECT_EQ(actual[i * 3 + 1], lround_ref(samples[width + i]))
        << "G idx=" << i;
    EXPECT_EQ(actual[i * 3 + 2], lround_ref(samples[2 * width + i]))
        << "B idx=" << i;
  }
}

TEST(Text2ImageMathTest, BuildMultiAxisRotaryPosEmbedValuesAndValidation) {
  // 2 tokens, 3 axes with dimensions [2, 2, 4] -> total dim 8 per token.
  const std::vector<float> joint_ids = {
      0.0f, 0.0f, 0.0f,  // token 0: all angles 0 -> cos=1, sin=0
      1.0f, 2.0f, 3.0f,  // token 1
  };
  const std::vector<int> axes_dim = {2, 2, 4};
  constexpr float kTheta = 256.0f;

  ASSERT_OK_AND_ASSIGN(auto rope,
                       BuildMultiAxisRotaryPosEmbed(joint_ids, /*num_tokens=*/2,
                                                    axes_dim, kTheta));
  const std::vector<float>& cos_vec = rope.first;
  const std::vector<float>& sin_vec = rope.second;
  ASSERT_EQ(cos_vec.size(), 16);
  ASSERT_EQ(sin_vec.size(), 16);

  // Token 0: cos = 1, sin = 0 everywhere.
  for (int i = 0; i < 8; ++i) {
    EXPECT_FLOAT_EQ(cos_vec[i], 1.0f);
    EXPECT_FLOAT_EQ(sin_vec[i], 0.0f);
  }

  // Token 1: repeat_interleave by 2 along each axis.
  EXPECT_THAT(cos_vec[8], FloatNear(std::cos(1.0f), 1e-5f));
  EXPECT_FLOAT_EQ(cos_vec[8], cos_vec[9]);
  EXPECT_THAT(sin_vec[8], FloatNear(std::sin(1.0f), 1e-5f));
  EXPECT_FLOAT_EQ(sin_vec[8], sin_vec[9]);

  EXPECT_THAT(cos_vec[10], FloatNear(std::cos(2.0f), 1e-5f));
  EXPECT_FLOAT_EQ(cos_vec[10], cos_vec[11]);

  const double expected_axis2_j1 = 3.0 / std::pow(256.0, 2.0 / 4.0);
  EXPECT_THAT(
      cos_vec[14],
      FloatNear(static_cast<float>(std::cos(expected_axis2_j1)), 1e-5f));
  EXPECT_FLOAT_EQ(cos_vec[14], cos_vec[15]);
  EXPECT_THAT(
      sin_vec[14],
      FloatNear(static_cast<float>(std::sin(expected_axis2_j1)), 1e-5f));
  EXPECT_FLOAT_EQ(sin_vec[14], sin_vec[15]);

  // Validation errors.
  EXPECT_THAT(BuildMultiAxisRotaryPosEmbed(joint_ids, 0, axes_dim, kTheta),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildMultiAxisRotaryPosEmbed(joint_ids, -1, axes_dim, kTheta),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildMultiAxisRotaryPosEmbed(joint_ids, 2, {}, kTheta),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildMultiAxisRotaryPosEmbed(joint_ids, 2, axes_dim, 0.0f),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildMultiAxisRotaryPosEmbed(joint_ids, 2, axes_dim, -10.0f),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      BuildMultiAxisRotaryPosEmbed(joint_ids, 2, axes_dim,
                                   std::numeric_limits<float>::quiet_NaN()),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      BuildMultiAxisRotaryPosEmbed(joint_ids, 2, axes_dim,
                                   std::numeric_limits<float>::infinity()),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      BuildMultiAxisRotaryPosEmbed(joint_ids, 2, axes_dim,
                                   -std::numeric_limits<float>::infinity()),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildMultiAxisRotaryPosEmbed({0.0f}, 2, axes_dim, kTheta),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildMultiAxisRotaryPosEmbed(joint_ids, 2, {2, 3, 4}, kTheta),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildMultiAxisRotaryPosEmbed(joint_ids, 2, {2, 0, 4}, kTheta),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildMultiAxisRotaryPosEmbed(joint_ids, 2, {2, -2, 4}, kTheta),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Overflow guards on `sum(axes_dim)` and `num_tokens * sum(axes_dim)`.
  constexpr int kMaxInt = std::numeric_limits<int>::max();
  constexpr int kMaxEvenDim = kMaxInt - (kMaxInt % 2);
  EXPECT_THAT(
      BuildMultiAxisRotaryPosEmbed({0.0f, 0.0f}, /*num_tokens=*/1,
                                   {kMaxEvenDim, 2}, kTheta),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("overflow")));
  EXPECT_THAT(
      BuildMultiAxisRotaryPosEmbed(/*joint_ids=*/{},
                                   /*num_tokens=*/kMaxInt, {kMaxEvenDim},
                                   kTheta),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("overflow")));
}

TEST(Text2ImageMathTest,
     BuildMultiAxisRotaryPosEmbedMatchesUnHoistedFormulaBitForBit) {
  auto verify_case = [](absl::Span<const float> joint_ids, int num_tokens,
                        absl::Span<const int> axes_dim, float theta) {
    ASSERT_OK_AND_ASSIGN(
        auto actual,
        BuildMultiAxisRotaryPosEmbed(joint_ids, num_tokens, axes_dim, theta));
    const size_t num_axes = axes_dim.size();
    int total_dim = 0;
    for (int dim : axes_dim) {
      total_dim += dim;
    }
    const size_t total_elements = static_cast<size_t>(num_tokens) * total_dim;
    ASSERT_EQ(actual.first.size(), total_elements);
    ASSERT_EQ(actual.second.size(), total_elements);

    for (int n = 0; n < num_tokens; ++n) {
      const size_t row_base = static_cast<size_t>(n) * total_dim;
      size_t col_offset = 0;
      for (size_t a = 0; a < num_axes; ++a) {
        const int dim = axes_dim[a];
        const int half_dim = dim / 2;
        const double pos = static_cast<double>(
            joint_ids[static_cast<size_t>(n) * num_axes + a]);
        for (int j = 0; j < half_dim; ++j) {
          const double inv_freq =
              1.0 / std::pow(static_cast<double>(theta),
                             static_cast<double>(2 * j) / dim);
          const double angle = pos * inv_freq;
          const float expected_c = static_cast<float>(std::cos(angle));
          const float expected_s = static_cast<float>(std::sin(angle));
          const size_t idx0 =
              row_base + col_offset + static_cast<size_t>(2) * j;
          EXPECT_EQ(FloatToBits(actual.first[idx0]), FloatToBits(expected_c));
          EXPECT_EQ(FloatToBits(actual.first[idx0 + 1]),
                    FloatToBits(expected_c));
          EXPECT_EQ(FloatToBits(actual.second[idx0]), FloatToBits(expected_s));
          EXPECT_EQ(FloatToBits(actual.second[idx0 + 1]),
                    FloatToBits(expected_s));
        }
        col_offset += static_cast<size_t>(dim);
      }
    }
  };

  // FLUX.2-style 4-axis embedding with integer, negative, and fractional IDs.
  const std::vector<float> flux_ids = {
      0.0f,  0.0f,  0.0f,  0.0f,    // token 0
      0.0f,  0.0f,  0.0f,  17.0f,   // token 1
      1.0f,  15.0f, 31.0f, 0.0f,    // token 2
      -2.5f, 3.25f, 64.0f, 255.0f,  // token 3
  };
  verify_case(flux_ids, /*num_tokens=*/4, {32, 32, 32, 32}, /*theta=*/2000.0f);

  // Non-uniform axes dimensions with a non-power-of-two theta.
  const std::vector<float> uneven_ids = {
      0.0f,  -1.0f,  2.5f,  7.0f,   // token 0
      12.0f, 0.125f, -9.0f, 42.0f,  // token 1
      -0.0f, 100.0f, 0.0f,  3.75f,  // token 2
  };
  verify_case(uneven_ids, /*num_tokens=*/3, {2, 4, 6, 8}, /*theta=*/1234.5f);
}

TEST(Text2ImageMathTest, PackUnpackCaptionCountAndBuildDenoisedLatents) {
  // Non-square 1x2x4x6 -> pack(p=2) -> 2x3 tokens * (2*2*2 = 8 packed ch) = 48.
  std::vector<float> nchw(2 * 4 * 6);
  for (size_t i = 0; i < nchw.size(); ++i) {
    nchw[i] = static_cast<float>(i) * 0.25f - 1.0f;
  }
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> packed,
      PackPatchLatents(nchw, /*channels=*/2, /*latent_h=*/4, /*latent_w=*/6,
                       /*patch_size=*/2));
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> roundtrip,
      UnpackPatchLatents(packed, /*channels=*/2, /*latent_h=*/4, /*latent_w=*/6,
                         /*patch_size=*/2));
  EXPECT_THAT(roundtrip, testing::Pointwise(FloatNear(1e-6f), nchw));

  ASSERT_OK_AND_ASSIGN(
      std::vector<float> affine,
      UnpackPatchLatents(packed, 2, 4, 6, 2, /*vae_scaling_factor=*/0.5f,
                         /*vae_shift_factor=*/1.0f));
  std::vector<float> expected_affine(nchw.size());
  for (size_t i = 0; i < nchw.size(); ++i) {
    expected_affine[i] = nchw[i] * 2.0f + 1.0f;
  }
  EXPECT_THAT(affine, testing::Pointwise(FloatNear(1e-5f), expected_affine));

  const std::vector<float> mean = {10.0f, -10.0f};
  const std::vector<float> std = {2.0f, 3.0f};
  ASSERT_OK_AND_ASSIGN(std::vector<float> per_channel,
                       UnpackPatchLatents(packed, 2, 4, 6, 2, mean, std));
  std::vector<float> expected_per_channel(nchw.size());
  for (size_t c = 0; c < 2; ++c) {
    for (size_t i = 0; i < 24; ++i) {
      const size_t idx = c * 24 + i;
      expected_per_channel[idx] = nchw[idx] * std[c] + mean[c];
    }
  }
  EXPECT_THAT(per_channel,
              testing::Pointwise(FloatNear(1e-5f), expected_per_channel));

  const std::vector<float> embeds = {1.0f, 0.0f, 0.0f, -2.0f, 0.0f, 0.0f};
  EXPECT_THAT(CountActiveCaptionTokens(embeds, /*seq_len=*/3, /*hidden_dim=*/2),
              absl_testing::IsOkAndHolds(2));
  const std::vector<float> first_only = {0.5f, 0.0f, 0.0f, 0.0f};
  EXPECT_THAT(CountActiveCaptionTokens(first_only, /*seq_len=*/2,
                                       /*hidden_dim=*/2),
              absl_testing::IsOkAndHolds(1));
  const std::vector<float> all_zero(6, 0.0f);
  EXPECT_THAT(CountActiveCaptionTokens(all_zero, 3, 2),
              absl_testing::IsOkAndHolds(3));

  ImageGenInputMetadata meta;
  DenoisedLatents out = BuildDenoisedLatents(meta, 512, 256, 8, 99ULL, {1.0f});
  EXPECT_EQ(out.metadata.width, 512);
  EXPECT_EQ(out.metadata.height, 256);
  EXPECT_EQ(out.metadata.num_inference_steps, 8);
  EXPECT_EQ(out.metadata.seed, 99ULL);
  EXPECT_THAT(out.packed_latents, ElementsAre(1.0f));
}

TEST(Text2ImageMathTest, PackUnpackAndCaptionCountRejectInvalidInputs) {
  const std::vector<float> buf(32, 0.0f);
  const float kNan = std::numeric_limits<float>::quiet_NaN();
  const float kInf = std::numeric_limits<float>::infinity();

  // Invalid dimensions / non-divisible spatial extents.
  EXPECT_THAT(PackPatchLatents(buf, /*channels=*/0, 4, 4, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PackPatchLatents(buf, 2, /*latent_h=*/0, 4, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PackPatchLatents(buf, 2, 4, /*latent_w=*/-4, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PackPatchLatents(buf, 2, 4, 4, /*patch_size=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PackPatchLatents(buf, 2, /*latent_h=*/3, 4, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PackPatchLatents(buf, 2, 4, /*latent_w=*/3, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Element count overflow / buffer size mismatch.
  EXPECT_THAT(PackPatchLatents(/*latents_nchw=*/{}, 1024, 1024, 1024, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PackPatchLatents({1.0f, 2.0f}, 2, 4, 4, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(UnpackPatchLatents({1.0f, 2.0f}, 2, 4, 4, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(UnpackPatchLatents({1.0f, 2.0f}, 2, 4, 4, 2,
                                 /*channel_mean=*/{0.0f, 0.0f},
                                 /*channel_std=*/{1.0f, 1.0f}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Scalar UnpackPatchLatents invalid scaling/shift parameters.
  EXPECT_THAT(
      UnpackPatchLatents(buf, 2, 4, 4, 2, /*vae_scaling_factor=*/0.0f, 0.0f),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      UnpackPatchLatents(buf, 2, 4, 4, 2, /*vae_scaling_factor=*/-1.0f, 0.0f),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(UnpackPatchLatents(buf, 2, 4, 4, 2, kNan, 0.0f),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(UnpackPatchLatents(buf, 2, 4, 4, 2, 1.0f, kInf),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Per-channel UnpackPatchLatents invalid channel_mean / channel_std.
  EXPECT_THAT(UnpackPatchLatents(buf, 2, 4, 4, 2, /*channel_mean=*/{0.0f},
                                 /*channel_std=*/{1.0f, 1.0f}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(UnpackPatchLatents(buf, 2, 4, 4, 2, /*channel_mean=*/{0.0f, 0.0f},
                                 /*channel_std=*/{1.0f}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(UnpackPatchLatents(buf, 2, 4, 4, 2, /*channel_mean=*/{kNan, 0.0f},
                                 /*channel_std=*/{1.0f, 1.0f}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(UnpackPatchLatents(buf, 2, 4, 4, 2, /*channel_mean=*/{0.0f, 0.0f},
                                 /*channel_std=*/{1.0f, kInf}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // CountActiveCaptionTokens invalid dims and size mismatch.
  EXPECT_THAT(CountActiveCaptionTokens({1.0f, 2.0f}, /*seq_len=*/0, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CountActiveCaptionTokens({1.0f, 2.0f}, 2, /*hidden_dim=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CountActiveCaptionTokens({1.0f, 2.0f}, /*seq_len=*/3,
                                       /*hidden_dim=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Text2ImageMathTest, ResolveInitialPackedLatentsIndexPatternCyclesModuloK) {
  // RNG-free index pattern: x[k,p,i,j] = k*524288 + p*4096 + i*64 + j
  // Tested with K=3 at G=16 (256x256) and G=32 (512x512) for images 0..4
  // (image 4 -> k = 4 mod 3 = 1), checking every element.
  constexpr int kK = 3;
  constexpr int kC = 128;
  for (const int grid : {16, 32}) {
    NpyFloat32Array npy;
    npy.shape = {kK, kC, grid, grid};
    npy.data.resize(static_cast<size_t>(kK) * kC * grid * grid);
    for (int k = 0; k < kK; ++k) {
      for (int p = 0; p < kC; ++p) {
        for (int i = 0; i < grid; ++i) {
          for (int j = 0; j < grid; ++j) {
            const size_t idx =
                (((static_cast<size_t>(k) * kC + p) * grid + i) * grid) + j;
            npy.data[idx] =
                static_cast<float>(k * 524288 + p * 4096 + i * 64 + j);
          }
        }
      }
    }

    for (size_t img = 0; img < 5; ++img) {
      const int expected_k = static_cast<int>(img % kK);
      if (img == 4) {
        ASSERT_EQ(expected_k, 1);
      }
      ASSERT_OK_AND_ASSIGN(const absl::Span<const float> slice_span,
                           GetInitLatentNpySlice(npy, img));
      ImageGenInputMetadata meta;
      meta.seed = 42 + img;
      meta.has_explicit_seed = true;
      meta.init_latent = InitLatentTensor{
          .source_shape = npy.shape,
          .channels = kC,
          .grid_h = grid,
          .grid_w = grid,
          .nchw_data = std::make_shared<const std::vector<float>>(
              slice_span.begin(), slice_span.end()),
      };
      ASSERT_OK_AND_ASSIGN(
          const std::vector<float> packed,
          ResolveInitialPackedLatents(meta, grid, grid, kC, meta.seed));
      ASSERT_EQ(packed.size(), static_cast<size_t>(grid) * grid * kC);
      for (int h = 0; h < grid; ++h) {
        for (int w = 0; w < grid; ++w) {
          for (int p = 0; p < kC; ++p) {
            const size_t packed_idx =
                static_cast<size_t>(h * grid + w) * kC + p;
            const float expected =
                static_cast<float>(expected_k * 524288 + p * 4096 + h * 64 + w);
            ASSERT_EQ(packed[packed_idx], expected)
                << "grid=" << grid << " img=" << img << " h=" << h
                << " w=" << w << " p=" << p;
          }
        }
      }
    }

    // Without init_latent, ResolveInitialPackedLatents is byte-identical to
    // SampleGaussianLatents.
    ImageGenInputMetadata unset_meta;
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> rng_latents,
        ResolveInitialPackedLatents(unset_meta, grid, grid, kC, /*seed=*/42));
    const std::vector<float> base_latents =
        SampleGaussianLatents(static_cast<size_t>(grid) * grid * kC, 42);
    ASSERT_EQ(rng_latents.size(), base_latents.size());
    const auto* rng_bytes = reinterpret_cast<const uint8_t*>(rng_latents.data());
    const auto* base_bytes =
        reinterpret_cast<const uint8_t*>(base_latents.data());
    EXPECT_TRUE(std::equal(
        rng_bytes, rng_bytes + rng_latents.size() * sizeof(float), base_bytes));
  }

  // Shape mismatch returns InvalidArgument naming expected vs actual.
  ImageGenInputMetadata bad_meta;
  bad_meta.init_latent = InitLatentTensor{
      .source_shape = {2, 128, 32, 32},
      .channels = 128,
      .grid_h = 32,
      .grid_w = 32,
      .nchw_data = std::make_shared<const std::vector<float>>(128 * 32 * 32,
                                                              0.0f),
  };
  EXPECT_THAT(ResolveInitialPackedLatents(bad_meta, /*grid_h=*/16,
                                          /*grid_w=*/16, /*packed_ch=*/128, 42),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       testing::AllOf(HasSubstr("(K>=1, 128, 16, 16)"),
                                      HasSubstr("(2, 128, 32, 32)"))));

  // Non-finite value is rejected.
  ImageGenInputMetadata nan_meta;
  nan_meta.init_latent = InitLatentTensor{
      .source_shape = {1, 128, 1, 1},
      .channels = 128,
      .grid_h = 1,
      .grid_w = 1,
      .nchw_data = std::make_shared<const std::vector<float>>(
          128, std::numeric_limits<float>::quiet_NaN()),
  };
  EXPECT_THAT(ResolveInitialPackedLatents(nan_meta, 1, 1, 128, 42),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("non-finite")));

  // Overflowing dimensions on the init_latent path are rejected by
  // CheckedProductAtMost before allocation.
  ImageGenInputMetadata huge_meta;
  huge_meta.init_latent = InitLatentTensor{
      .source_shape = {1, 100000, 100000, 100000},
      .channels = 100000,
      .grid_h = 100000,
      .grid_w = 100000,
      .nchw_data = std::make_shared<const std::vector<float>>(),
  };
  EXPECT_THAT(ResolveInitialPackedLatents(huge_meta, /*grid_h=*/100000,
                                          /*grid_w=*/100000,
                                          /*packed_ch=*/100000, 42),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::text2image
