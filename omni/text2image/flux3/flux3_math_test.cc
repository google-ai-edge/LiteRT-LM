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

#include "omni/text2image/flux3/flux3_math.h"

#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::text2image {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::FloatNear;

TEST(Flux3MathTest, ComputeFlux3FlowMatchSigmasMatchesReference) {
  ASSERT_OK_AND_ASSIGN(std::vector<float> sigmas,
                       ComputeFlux3FlowMatchSigmas(/*steps=*/16,
                                                   /*flow_shift=*/6.93f));
  ASSERT_EQ(sigmas.size(), 17);
  EXPECT_FLOAT_EQ(sigmas[0], 1.0f);
  EXPECT_NEAR(sigmas[1], 0.99047166f, 1e-6f);
  EXPECT_FLOAT_EQ(sigmas[16], 0.0f);
  for (size_t i = 0; i + 1 < sigmas.size(); ++i) {
    EXPECT_GT(sigmas[i], sigmas[i + 1]);
  }

  ASSERT_OK_AND_ASSIGN(std::vector<float> one_step,
                       ComputeFlux3FlowMatchSigmas(/*steps=*/1,
                                                   /*flow_shift=*/6.93f));
  EXPECT_THAT(one_step, ElementsAre(FloatNear(1.0f, 1e-6f), 0.0f));

  EXPECT_THAT(ComputeFlux3FlowMatchSigmas(0, 6.93f),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ComputeFlux3FlowMatchSigmas(4, 0.0f),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      ComputeFlux3FlowMatchSigmas(4, std::numeric_limits<float>::quiet_NaN()),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Flux3MathTest, ComputeFlux3NaturalWindowRoundsUpAndClamps) {
  ASSERT_OK_AND_ASSIGN(int w0, ComputeFlux3NaturalWindow(0, 8, 16));
  EXPECT_EQ(w0, 0);
  ASSERT_OK_AND_ASSIGN(int w6, ComputeFlux3NaturalWindow(6, 8, 16));
  EXPECT_EQ(w6, 8);
  ASSERT_OK_AND_ASSIGN(int w8, ComputeFlux3NaturalWindow(8, 8, 16));
  EXPECT_EQ(w8, 8);
  ASSERT_OK_AND_ASSIGN(int w9, ComputeFlux3NaturalWindow(9, 8, 16));
  EXPECT_EQ(w9, 16);
  ASSERT_OK_AND_ASSIGN(int w75, ComputeFlux3NaturalWindow(75, 8, 80));
  EXPECT_EQ(w75, 80);
  ASSERT_OK_AND_ASSIGN(int w99, ComputeFlux3NaturalWindow(99, 8, 80));
  EXPECT_EQ(w99, 80);
  ASSERT_OK_AND_ASSIGN(
      int w_huge_mult,
      ComputeFlux3NaturalWindow(16, std::numeric_limits<int>::max(), 80));
  EXPECT_EQ(w_huge_mult, 80);
  ASSERT_OK_AND_ASSIGN(
      int w_huge_len,
      ComputeFlux3NaturalWindow(std::numeric_limits<int>::max(), 8, 80));
  EXPECT_EQ(w_huge_len, 80);

  EXPECT_THAT(ComputeFlux3NaturalWindow(-1, 8, 16),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ComputeFlux3NaturalWindow(6, 0, 16),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ComputeFlux3NaturalWindow(6, 8, 0),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Flux3MathTest, BuildQwen3VlRotaryPosEmbedAppliesPadPositionId) {
  constexpr int kSeqLen = 6;
  constexpr int kRealLen = 4;
  constexpr int kHeadDim = 8;
  constexpr float kTheta = 5000000.0f;
  constexpr int kPadPosId = 1;

  ASSERT_OK_AND_ASSIGN(
      auto cos_sin,
      BuildQwen3VlRotaryPosEmbed(kSeqLen, kRealLen, kHeadDim, kTheta,
                                 kPadPosId));
  const auto& [cos_v, sin_v] = cos_sin;
  ASSERT_EQ(cos_v.size(), static_cast<size_t>(kSeqLen) * kHeadDim);
  ASSERT_EQ(sin_v.size(), static_cast<size_t>(kSeqLen) * kHeadDim);

  // Position 0 has angle 0 -> cos=1, sin=0.
  for (int d = 0; d < kHeadDim; ++d) {
    EXPECT_FLOAT_EQ(cos_v[d], 1.0f);
    EXPECT_FLOAT_EQ(sin_v[d], 0.0f);
  }
  // Half-split symmetry: col[i] == col[half + i].
  for (int pos = 0; pos < kSeqLen; ++pos) {
    for (int i = 0; i < kHeadDim / 2; ++i) {
      EXPECT_FLOAT_EQ(cos_v[pos * kHeadDim + i],
                      cos_v[pos * kHeadDim + kHeadDim / 2 + i]);
      EXPECT_FLOAT_EQ(sin_v[pos * kHeadDim + i],
                      sin_v[pos * kHeadDim + kHeadDim / 2 + i]);
    }
  }
  // Padded positions (4, 5) must equal pad_position_id = 1.
  for (int pad_pos : {4, 5}) {
    for (int d = 0; d < kHeadDim; ++d) {
      EXPECT_FLOAT_EQ(cos_v[pad_pos * kHeadDim + d], cos_v[1 * kHeadDim + d]);
      EXPECT_FLOAT_EQ(sin_v[pad_pos * kHeadDim + d], sin_v[1 * kHeadDim + d]);
    }
  }
  // Real position 3 differs from pad_position_id = 1.
  EXPECT_NE(cos_v[3 * kHeadDim], cos_v[1 * kHeadDim]);

  EXPECT_THAT(BuildQwen3VlRotaryPosEmbed(0, 0, 8, kTheta, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildQwen3VlRotaryPosEmbed(4, 5, 8, kTheta, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildQwen3VlRotaryPosEmbed(4, 2, 7, kTheta, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildQwen3VlRotaryPosEmbed(4, 2, 8, -1.0f, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Flux3MathTest, InterleaveEncoderTapsSupportsVariableTapCounts) {
  for (const int num_taps : {4, 8}) {
    constexpr int kSeqLen = 3;
    constexpr int kHiddenDim = 2;
    std::vector<std::vector<float>> storage(num_taps);
    std::vector<absl::Span<const float>> spans;
    spans.reserve(num_taps);
    for (int t = 0; t < num_taps; ++t) {
      storage[t].resize(kSeqLen * kHiddenDim);
      for (int s = 0; s < kSeqLen; ++s) {
        for (int d = 0; d < kHiddenDim; ++d) {
          storage[t][s * kHiddenDim + d] =
              static_cast<float>(t * 100 + s * 10 + d);
        }
      }
      spans.push_back(storage[t]);
    }

    ASSERT_OK_AND_ASSIGN(std::vector<float> interleaved,
                         InterleaveEncoderTaps(spans, kSeqLen, kHiddenDim));
    ASSERT_EQ(interleaved.size(),
              static_cast<size_t>(kSeqLen) * num_taps * kHiddenDim);
    for (int s = 0; s < kSeqLen; ++s) {
      for (int t = 0; t < num_taps; ++t) {
        for (int d = 0; d < kHiddenDim; ++d) {
          const size_t idx =
              (static_cast<size_t>(s) * num_taps + t) * kHiddenDim + d;
          EXPECT_FLOAT_EQ(interleaved[idx],
                          static_cast<float>(t * 100 + s * 10 + d));
        }
      }
    }
  }

  std::vector<float> short_tap(3, 0.0f);
  std::vector<absl::Span<const float>> bad_spans = {short_tap};
  EXPECT_THAT(InterleaveEncoderTaps({}, 2, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(InterleaveEncoderTaps(bad_spans, 2, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Flux3MathTest, BuildScaledImagePositionIdsScalesSpatialAxes) {
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> ids,
      BuildScaledImagePositionIds(/*grid_h=*/2, /*grid_w=*/2,
                                  /*image_rope_scale=*/0.5f));
  EXPECT_THAT(ids, ElementsAre(0.0f, 0.0f, 0.0f, 0.0f,  // (0, 0)
                               0.0f, 0.0f, 0.5f, 0.0f,  // (0, 1)
                               0.0f, 0.5f, 0.0f, 0.0f,  // (1, 0)
                               0.0f, 0.5f, 0.5f, 0.0f   // (1, 1)
                               ));

  EXPECT_THAT(BuildScaledImagePositionIds(0, 2, 0.5f),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildScaledImagePositionIds(
                  2, 2, std::numeric_limits<float>::infinity()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Flux3MathTest, BuildStaticWindowMasksMatchWindowAndImageTokens) {
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> txt_mask,
      BuildFlux3StaticWindowTextMask(/*text_window=*/4, /*natural_window=*/2));
  EXPECT_THAT(txt_mask, ElementsAre(0.0f, 0.0f, -1e4f, -1e4f));

  ASSERT_OK_AND_ASSIGN(
      std::vector<float> joint_mask,
      BuildFlux3StaticWindowJointMask(/*text_window=*/4, /*natural_window=*/2,
                                      /*image_tokens=*/3));
  EXPECT_THAT(joint_mask,
              ElementsAre(0.0f, 0.0f, -1e4f, -1e4f, 0.0f, 0.0f, 0.0f));

  EXPECT_THAT(BuildFlux3StaticWindowTextMask(4, 5),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BuildFlux3StaticWindowJointMask(4, 2, 0),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::text2image
