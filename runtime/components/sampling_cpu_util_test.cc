// Copyright 2025 The ODML Authors.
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

#include "runtime/components/sampling_cpu_util.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/components/sampling_uniforms.h"

namespace litert::lm {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::UnorderedElementsAre;

// Returns `count` uniforms drawn from a generator seeded with 0.
std::vector<float> UniformsFromSeed(int count) {
  std::default_random_engine rng(0);
  std::vector<float> uniforms(count);
  DrawUniforms(rng, absl::MakeSpan(uniforms));
  return uniforms;
}

TEST(SamplingCpuUtilTest, TopKTokenIds_BatchSize1) {
  const std::vector<float> logits = {0.1, 0.5, 0.4, 0.2};
  auto topk_token_ids = TopKTokenIds(absl::MakeConstSpan(logits), /*k=*/2,
                                     /*batch_size=*/1, /*sequence_size=*/1);
  ASSERT_TRUE(topk_token_ids.ok());
  EXPECT_EQ(topk_token_ids->size(), 1);
  EXPECT_THAT((*topk_token_ids)[0], UnorderedElementsAre(1, 2));
}

TEST(SamplingCpuUtilTest, TopKTokenIds_BatchSize2) {
  const std::vector<float> logits = {0.1, 0.5, 0.4, 0.2};
  auto topk_token_ids = TopKTokenIds(absl::MakeConstSpan(logits), /*k=*/1,
                                     /*batch_size=*/2, /*sequence_size=*/1);
  ASSERT_TRUE(topk_token_ids.ok());
  EXPECT_EQ(topk_token_ids->size(), 2);
  EXPECT_THAT((*topk_token_ids)[0], ElementsAre(1));
  EXPECT_THAT((*topk_token_ids)[1], ElementsAre(0));
}

TEST(SamplingCpuUtilTest, TopKTokenIds_SequenceLength2) {
  const std::vector<float> logits = {0.1, 0.5, 0.4, 0.2, 0.6, 0.3};
  auto topk_token_ids = TopKTokenIds(absl::MakeConstSpan(logits), /*k=*/1,
                                     /*batch_size=*/1,
                                     /*sequence_size=*/2);
  ASSERT_TRUE(topk_token_ids.ok());
  EXPECT_EQ(topk_token_ids->size(), 1);
  EXPECT_THAT((*topk_token_ids)[0], ElementsAre(1, 1));
}

TEST(SamplingCpuUtilTest, TopKCandidatesOfRow_OrdersByDescendingLogit) {
  const std::vector<float> logits = {0.1, 0.5, 0.4, 0.2, 0.9};
  auto candidates = TopKCandidatesOfRow(logits, /*k=*/3);
  ASSERT_TRUE(candidates.ok());
  EXPECT_THAT(candidates->token_ids, ElementsAre(4, 1, 2));
  EXPECT_THAT(candidates->logits, ElementsAre(0.9f, 0.5f, 0.4f));
}

TEST(SamplingCpuUtilTest, TopKCandidatesOfRow_BreaksTiesByAscendingTokenId) {
  const std::vector<float> logits = {0.5, 0.1, 0.5, 0.5};
  auto candidates = TopKCandidatesOfRow(logits, /*k=*/2);
  ASSERT_TRUE(candidates.ok());
  EXPECT_THAT(candidates->token_ids, ElementsAre(0, 2));
  EXPECT_THAT(candidates->logits, ElementsAre(0.5f, 0.5f));
}

TEST(SamplingCpuUtilTest, TopKCandidatesOfRow_KeepsTheLowestTokenIdsOfATie) {
  // The 0.9 pushes one of the two 0.5 out of the candidates: the later one.
  const std::vector<float> logits = {0.5, 0.1, 0.5, 0.9};
  auto candidates = TopKCandidatesOfRow(logits, /*k=*/2);
  ASSERT_TRUE(candidates.ok());
  EXPECT_THAT(candidates->token_ids, ElementsAre(3, 0));
  EXPECT_THAT(candidates->logits, ElementsAre(0.9f, 0.5f));
}

TEST(SamplingCpuUtilTest, TopKCandidatesOfRow_MatchesAStableSortOfTheRow) {
  // Rows of a few distinct values, so that most candidates are tied, and of
  // sizes on both sides of the SIMD block size. -inf is the logit of a token
  // that a constraint masks.
  const std::vector<float> values = {-std::numeric_limits<float>::infinity(),
                                     -1.0f, 0.0f, 1.0f, 2.0f};
  std::mt19937 gen(1234);
  std::uniform_int_distribution<int> value_index(0, values.size() - 1);
  for (int size : {1, 7, 33, 129, 1003}) {
    for (int k : {1, 2, 5, 40}) {
      if (k > size) continue;
      for (int trial = 0; trial < 8; ++trial) {
        std::vector<float> logits(size);
        for (float& logit : logits) logit = values[value_index(gen)];
        std::vector<int> expected_token_ids(size);
        std::iota(expected_token_ids.begin(), expected_token_ids.end(), 0);
        absl::c_stable_sort(expected_token_ids, [&](int a, int b) {
          return logits[a] > logits[b];
        });
        expected_token_ids.resize(k);

        auto candidates = TopKCandidatesOfRow(logits, k);
        ASSERT_TRUE(candidates.ok());
        ASSERT_EQ(candidates->token_ids, expected_token_ids)
            << "size=" << size << " k=" << k << " trial=" << trial;
        for (int i = 0; i < k; ++i) {
          ASSERT_EQ(candidates->logits[i], logits[expected_token_ids[i]]);
        }
      }
    }
  }
}

TEST(SamplingCpuUtilTest, TopKCandidatesOfRow_WholeRow) {
  const std::vector<float> logits = {-1.0, 3.0, 2.0};
  auto candidates = TopKCandidatesOfRow(logits, /*k=*/3);
  ASSERT_TRUE(candidates.ok());
  EXPECT_THAT(candidates->token_ids, ElementsAre(1, 2, 0));
  EXPECT_THAT(candidates->logits, ElementsAre(3.0f, 2.0f, -1.0f));
}

TEST(SamplingCpuUtilTest, TopKCandidatesOfRow_RejectsKOutsideTheRow) {
  const std::vector<float> logits = {0.1, 0.5};
  EXPECT_THAT(TopKCandidatesOfRow(logits, /*k=*/3),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TopKCandidatesOfRow(logits, /*k=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TopKCandidatesOfRow(logits, /*k=*/-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TopKCandidatesOfRow({}, /*k=*/1),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(SamplingCpuUtilTest, Softmax_BatchSize1) {
  const std::vector<float> logits = {0.1f, 0.1f};
  const std::vector<int> topk_indices = {0, 1};
  std::vector<std::vector<float>> max_logit_values;
  auto probabilities =
      Softmax(absl::MakeConstSpan(logits), absl::MakeConstSpan(topk_indices),
              /*temperature=*/1.0, /*batch_size=*/1, /*sequence_size=*/1,
              max_logit_values);
  ASSERT_TRUE(probabilities.ok());
  EXPECT_EQ(probabilities->size(), 1);
  EXPECT_THAT((*probabilities)[0], ElementsAre(0.5, 0.5));
  EXPECT_EQ(max_logit_values.size(), 1);
  EXPECT_THAT(max_logit_values[0], ElementsAre(0.1f));
}

TEST(SamplingCpuUtilTest, Softmax_AllZeroLogits) {
  const std::vector<float> logits = {0.0f, 0.0f};
  const std::vector<int> topk_indices = {0, 1};
  std::vector<std::vector<float>> max_logit_values;
  auto probabilities =
      Softmax(absl::MakeConstSpan(logits), absl::MakeConstSpan(topk_indices),
              /*temperature=*/1.0, /*batch_size=*/1, /*sequence_size=*/1,
              max_logit_values);
  ASSERT_TRUE(probabilities.ok());
  EXPECT_EQ(probabilities->size(), 1);
  EXPECT_THAT((*probabilities)[0], ElementsAre(0.5, 0.5));
  EXPECT_EQ(max_logit_values.size(), 1);
  EXPECT_THAT(max_logit_values[0], ElementsAre(0.0f));
}

TEST(SamplingCpuUtilTest, Softmax_TemperatureVerySmall) {
  const std::vector<float> logits = {0.0f, 1.0f, 2.0f};
  const std::vector<int> topk_indices = {0, 1, 2};
  std::vector<std::vector<float>> max_logit_values;
  auto probabilities =
      Softmax(absl::MakeConstSpan(logits), absl::MakeConstSpan(topk_indices),
              /*temperature=*/0.00000001f, /*batch_size=*/1,
              /*sequence_size=*/1, max_logit_values);
  ASSERT_TRUE(probabilities.ok());
  // Very small temperature should mimic greedy sampling.
  EXPECT_EQ(probabilities->size(), 1);
  EXPECT_THAT((*probabilities)[0], ElementsAre(0.0f, 0.0f, 1.0f));
  EXPECT_EQ(max_logit_values.size(), 1);
  EXPECT_THAT(max_logit_values[0], ElementsAre(2.0f));
}

TEST(SamplingCpuUtilTest, Softmax_TemperatureExactlyZero) {
  const std::vector<float> logits = {0.0f, 1.0f, 2.0f};
  const std::vector<int> topk_indices = {0, 1, 2};
  std::vector<std::vector<float>> max_logit_values;
  auto probabilities =
      Softmax(absl::MakeConstSpan(logits), absl::MakeConstSpan(topk_indices),
              /*temperature=*/0.0f, /*batch_size=*/1, /*sequence_size=*/1,
              max_logit_values);
  ASSERT_TRUE(probabilities.ok());
  // Exactly zero temperature should mimic greedy sampling.
  EXPECT_EQ(probabilities->size(), 1);
  EXPECT_THAT((*probabilities)[0], ElementsAre(0.0f, 0.0f, 1.0f));
  EXPECT_EQ(max_logit_values.size(), 1);
  EXPECT_THAT(max_logit_values[0], ElementsAre(2.0f));
}

TEST(SamplingCpuUtilTest, Softmax_TemperatureInf) {
  const std::vector<float> logits = {0.0f, 1.0f, 2.0f, 3.0f};
  const std::vector<int> topk_indices = {0, 1, 2, 3};
  std::vector<std::vector<float>> max_logit_values;
  auto probabilities =
      Softmax(absl::MakeConstSpan(logits), absl::MakeConstSpan(topk_indices),
              /*temperature=*/100000000000.0f, /*batch_size=*/1,
              /*sequence_size=*/1, max_logit_values);
  ASSERT_TRUE(probabilities.ok());
  // Very large temperature should mimic uniform sampling.
  EXPECT_EQ(probabilities->size(), 1);
  EXPECT_THAT((*probabilities)[0], ElementsAre(0.25f, 0.25f, 0.25f, 0.25f));
  EXPECT_EQ(max_logit_values.size(), 1);
  EXPECT_THAT(max_logit_values[0], ElementsAre(3.0f));
}

TEST(SamplingCpuUtilTest, Softmax_BatchSize3) {
  // Batch size of 3, vocab size of 2.
  const std::vector<float> logits = {0.1f, 0.1f, 0.0f, 5.0f, 1.0f, 0.0f};
  absl::Span<const float> logits_span = absl::MakeConstSpan(logits);
  const std::vector<int> topk_indices = {0, 1, 0, 1, 0, 1};
  absl::Span<const int> topk_indices_span = absl::MakeConstSpan(topk_indices);
  std::vector<std::vector<float>> max_logit_values;
  auto probabilities = Softmax(logits_span, topk_indices_span,
                               /*temperature=*/1.0f, /*batch_size=*/3,
                               /*sequence_size=*/1, max_logit_values);
  ASSERT_TRUE(probabilities.ok());
  EXPECT_EQ(probabilities->size(), 3);
  EXPECT_EQ((*probabilities)[0].size(), 2);
  EXPECT_THAT((*probabilities)[0], ElementsAre(0.5f, 0.5f));
  EXPECT_EQ((*probabilities)[1].size(), 2);
  EXPECT_THAT((*probabilities)[1], ElementsAre(0.00669285096f, 0.993307173f));
  EXPECT_EQ((*probabilities)[2].size(), 2);
  EXPECT_THAT((*probabilities)[2], ElementsAre(0.731058598f, 0.268941432f));
  EXPECT_EQ(max_logit_values.size(), 3);
  EXPECT_EQ(max_logit_values[0].size(), 1);
  EXPECT_THAT(max_logit_values[0], ElementsAre(0.1f));
  EXPECT_EQ(max_logit_values[1].size(), 1);
  EXPECT_THAT(max_logit_values[1], ElementsAre(5.0f));
  EXPECT_EQ(max_logit_values[2].size(), 1);
  EXPECT_THAT(max_logit_values[2], ElementsAre(1.0f));
}

TEST(SamplingCpuUtilTest, TopKTopPSampling_InvalidInputs) {
  const std::vector<float> probabilities = {0.0, 0.0, 0.3};
  const std::vector<float> uniforms = UniformsFromSeed(1);
  // Negative k.
  std::vector<std::vector<float>> sampled_scores;
  auto sampled_ids = TopKTopPSampling(
      absl::MakeConstSpan(probabilities), /*k=*/-1,
      /*p=*/0.5,
      /*temperature=*/1.0, absl::MakeConstSpan(uniforms), /*batch_size=*/1,
      /*sequence_size=*/1, sampled_scores);
  EXPECT_FALSE(sampled_ids.ok());
  // Negative p.
  sampled_ids = TopKTopPSampling(absl::MakeConstSpan(probabilities),
                                 /*k=*/1,
                                 /*p=*/-0.5, /*temperature=*/1.0f,
                                 absl::MakeConstSpan(uniforms),
                                 /*batch_size=*/1,
                                 /*sequence_size=*/1, sampled_scores);
  EXPECT_FALSE(sampled_ids.ok());
  // Negative temperature (including greedy k == 1 fast path).
  sampled_ids = TopKTopPSampling(absl::MakeConstSpan(probabilities),
                                 /*k=*/1,
                                 /*p=*/0.5, /*temperature=*/-0.1f,
                                 absl::MakeConstSpan(uniforms),
                                 /*batch_size=*/1,
                                 /*sequence_size=*/1, sampled_scores);
  EXPECT_THAT(sampled_ids, StatusIs(absl::StatusCode::kInvalidArgument));
  // NaN temperature (including greedy k == 1 fast path).
  for (int k : {1, 2}) {
    sampled_ids = TopKTopPSampling(
        absl::MakeConstSpan(probabilities), k, /*p=*/0.5,
        /*temperature=*/std::numeric_limits<float>::quiet_NaN(),
        absl::MakeConstSpan(uniforms), /*batch_size=*/1, /*sequence_size=*/1,
        sampled_scores);
    EXPECT_THAT(sampled_ids, StatusIs(absl::StatusCode::kInvalidArgument))
        << "k=" << k;
  }
}

TEST(SamplingCpuUtilTest, TopKTopPSampling_BatchSize1) {
  const std::vector<float> probabilities = {0.0, 0.0, 0.3};
  const std::vector<float> uniforms = UniformsFromSeed(1);
  std::vector<std::vector<float>> sampled_scores;
  auto sampled_ids = TopKTopPSampling(
      absl::MakeConstSpan(probabilities), /*k=*/1,
      /*p=*/0.5,
      /*temperature=*/1.0f, absl::MakeConstSpan(uniforms), /*batch_size=*/1,
      /*sequence_size=*/1, sampled_scores);
  ASSERT_TRUE(sampled_ids.ok());
  EXPECT_EQ(sampled_ids->size(), 1);
  EXPECT_THAT((*sampled_ids)[0], ElementsAre(2));
  EXPECT_EQ(sampled_scores.size(), 1);
  EXPECT_THAT(sampled_scores[0], ElementsAre(1.0));
}

TEST(SamplingCpuUtilTest, TopKTopPSampling_BatchSize1_TopK) {
  // Test that the sampler does return a sampled token from the top k
  // instead of always returning the first or the last token.
  const std::vector<float> logits = {-1.0e7f, 1.0f, -1e3f};
  const std::vector<float> uniforms = UniformsFromSeed(1);
  std::vector<std::vector<float>> sampled_scores;
  auto sampled_ids =
      TopKTopPSampling(absl::MakeConstSpan(logits), /*k=*/3,
                       /*p=*/1.0,
                       /*temperature=*/1.0f, absl::MakeConstSpan(uniforms),
                       /*batch_size=*/1, /*sequence_size=*/1, sampled_scores);
  ASSERT_TRUE(sampled_ids.ok());
  EXPECT_EQ(sampled_ids->size(), 1);
  EXPECT_THAT((*sampled_ids)[0], ElementsAre(1));
  EXPECT_EQ(sampled_scores.size(), 1);
  EXPECT_THAT(sampled_scores[0], ElementsAre(1.0));
}

TEST(SamplingCpuUtilTest, TopKTopPSamplingWithUniforms_PicksByCumulativeMass) {
  // Probabilities 0.5, 0.3, 0.2 (already in descending order).
  const std::vector<float> logits = {std::log(0.5f), std::log(0.3f),
                                     std::log(0.2f)};
  const std::vector<std::pair<float, int>> uniform_and_expected_id = {
      {0.0f, 0},  {0.1f, 0},  {0.49f, 0}, {0.51f, 1},
      {0.79f, 1}, {0.81f, 2}, {0.999f, 2}};
  for (const auto& [uniform, expected_id] : uniform_and_expected_id) {
    std::vector<std::vector<float>> sampled_scores;
    const std::vector<float> uniforms = {uniform};
    auto sampled_ids = TopKTopPSampling(
        absl::MakeConstSpan(logits), /*k=*/3, /*p=*/1.0f,
        /*temperature=*/1.0f, absl::MakeConstSpan(uniforms), /*batch_size=*/1,
        /*sequence_size=*/1, sampled_scores);
    ASSERT_TRUE(sampled_ids.ok());
    EXPECT_THAT((*sampled_ids)[0], ElementsAre(expected_id))
        << "uniform=" << uniform;
  }
}

TEST(SamplingCpuUtilTest, TopKTopPSamplingWithUniforms_ScalesByNucleusMass) {
  // With p = 0.8 the nucleus is {0, 1} with mass 0.8, so u = 0.7 maps to
  // 0.56 which falls in token 1's range, and token 2 is never picked.
  const std::vector<float> logits = {std::log(0.5f), std::log(0.3f),
                                     std::log(0.2f)};
  std::vector<std::vector<float>> sampled_scores;
  std::vector<float> uniforms = {0.7f};
  auto sampled_ids =
      TopKTopPSampling(absl::MakeConstSpan(logits), /*k=*/3, /*p=*/0.8f,
                       /*temperature=*/1.0f, absl::MakeConstSpan(uniforms),
                       /*batch_size=*/1, /*sequence_size=*/1, sampled_scores);
  ASSERT_TRUE(sampled_ids.ok());
  EXPECT_THAT((*sampled_ids)[0], ElementsAre(1));

  uniforms = {0.999f};
  sampled_ids =
      TopKTopPSampling(absl::MakeConstSpan(logits), /*k=*/3, /*p=*/0.8f,
                       /*temperature=*/1.0f, absl::MakeConstSpan(uniforms),
                       /*batch_size=*/1, /*sequence_size=*/1, sampled_scores);
  ASSERT_TRUE(sampled_ids.ok());
  EXPECT_THAT((*sampled_ids)[0], ElementsAre(1));
}

TEST(SamplingCpuUtilTest, TopKTopPSamplingWithUniforms_PerPositionUniforms) {
  // Batch 2, sequence 2; each (b, s) uses its own uniform.
  const std::vector<float> row = {std::log(0.5f), std::log(0.3f),
                                  std::log(0.2f)};
  std::vector<float> logits;
  for (int i = 0; i < 4; ++i)
    logits.insert(logits.end(), row.begin(), row.end());
  const std::vector<float> uniforms = {0.1f, 0.6f, 0.9f, 0.3f};
  std::vector<std::vector<float>> sampled_scores;
  auto sampled_ids =
      TopKTopPSampling(absl::MakeConstSpan(logits), /*k=*/3, /*p=*/1.0f,
                       /*temperature=*/1.0f, absl::MakeConstSpan(uniforms),
                       /*batch_size=*/2, /*sequence_size=*/2, sampled_scores);
  ASSERT_TRUE(sampled_ids.ok());
  EXPECT_THAT((*sampled_ids)[0], ElementsAre(0, 1));
  EXPECT_THAT((*sampled_ids)[1], ElementsAre(2, 0));
}

TEST(SamplingCpuUtilTest, TopKTopPSamplingWithUniforms_WrongSize) {
  const std::vector<float> logits = {0.1f, 0.2f, 0.3f, 0.1f, 0.2f, 0.3f};
  const std::vector<float> uniforms = {0.5f};
  std::vector<std::vector<float>> sampled_scores;
  auto sampled_ids =
      TopKTopPSampling(absl::MakeConstSpan(logits), /*k=*/3, /*p=*/1.0f,
                       /*temperature=*/1.0f, absl::MakeConstSpan(uniforms),
                       /*batch_size=*/1, /*sequence_size=*/2, sampled_scores);
  EXPECT_THAT(sampled_ids, StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(SamplingCpuUtilTest, TopKTopPSamplingWithUniforms_OutOfRange) {
  const std::vector<float> logits = {0.1f, 0.2f, 0.3f};
  for (float uniform : {-0.1f, 1.0f, 1.5f, std::nanf("")}) {
    const std::vector<float> uniforms = {uniform};
    std::vector<std::vector<float>> sampled_scores;
    auto sampled_ids = TopKTopPSampling(
        absl::MakeConstSpan(logits), /*k=*/3, /*p=*/1.0f,
        /*temperature=*/1.0f, absl::MakeConstSpan(uniforms), /*batch_size=*/1,
        /*sequence_size=*/1, sampled_scores);
    EXPECT_THAT(sampled_ids, StatusIs(absl::StatusCode::kInvalidArgument))
        << "uniform=" << uniform;
  }
}

TEST(SamplingCpuUtilTest, TopKTopPSamplingWithUniforms_GreedyIgnoresUniforms) {
  const std::vector<float> logits = {0.1f, 5.0f, 0.3f};
  for (float uniform : {0.0f, 0.5f, 0.999f}) {
    const std::vector<float> uniforms = {uniform};
    std::vector<std::vector<float>> sampled_scores;
    auto sampled_ids = TopKTopPSampling(
        absl::MakeConstSpan(logits), /*k=*/1, /*p=*/1.0f,
        /*temperature=*/1.0f, absl::MakeConstSpan(uniforms), /*batch_size=*/1,
        /*sequence_size=*/1, sampled_scores);
    ASSERT_TRUE(sampled_ids.ok());
    EXPECT_THAT((*sampled_ids)[0], ElementsAre(1));
  }
}

TEST(SamplingCpuUtilTest, TopKTopPSampling_BatchSize3) {
  // Batch of 3, vocab size of 3. The sampled ids are 2, 1, 0.
  const std::vector<float> logits = {0.0, 0.0, 1.0, 0.0, 1.0,
                                     0.0, 1.0, 0.0, 0.0};
  const std::vector<float> uniforms = UniformsFromSeed(3);
  std::vector<std::vector<float>> sampled_scores;
  auto sampled_ids = TopKTopPSampling(
      absl::MakeConstSpan(logits), /*k=*/2, /*p=*/0.5,
      /*temperature=*/0.00001f, absl::MakeConstSpan(uniforms), /*batch_size=*/3,
      /*sequence_size=*/1, sampled_scores);
  ASSERT_TRUE(sampled_ids.ok());
  EXPECT_EQ(sampled_ids->size(), 3);
  EXPECT_EQ((*sampled_ids)[0][0], 2);
  EXPECT_EQ((*sampled_ids)[1][0], 1);
  EXPECT_EQ((*sampled_ids)[2][0], 0);
  EXPECT_EQ(sampled_scores.size(), 3);
  EXPECT_EQ(sampled_scores[0].size(), 1);
  EXPECT_EQ(sampled_scores[1].size(), 1);
  EXPECT_EQ(sampled_scores[2].size(), 1);
}

TEST(SamplingCpuUtilTest, TopKTopPSampling_LargeVocabIndices) {
  // Tests that sampling works correctly when top-k topk_token_ids are larger
  // than k. This exposes a bug where vocab topk_token_ids were incorrectly used
  // as offsets.
  std::vector<float> logits = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                               1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0};
  const std::vector<float> uniforms = UniformsFromSeed(1);
  std::vector<std::vector<float>> sampled_scores;
  // Top p = 0.0001f, should always return the token with the highest logit,
  // which is the 14th token in this case.
  auto sampled_ids = TopKTopPSampling(
      absl::MakeConstSpan(logits), /*k=*/15, /*p=*/0.0001f,
      /*temperature=*/1.0f, absl::MakeConstSpan(uniforms), /*batch_size=*/1,
      /*sequence_size=*/1, sampled_scores);
  ASSERT_TRUE(sampled_ids.ok());
  // With very small temperature, it should pick the logit with the highest
  // value, which is at index 11.
  EXPECT_EQ(sampled_ids->size(), 1);
  EXPECT_THAT((*sampled_ids)[0], ElementsAre(14));
  EXPECT_EQ(sampled_scores.size(), 1);
  EXPECT_THAT(sampled_scores[0],
              ElementsAre(testing::FloatNear(0.99827528f, 1e-5f)));
}

TEST(SamplingCpuUtilTest, Softmax_BatchSize2SequenceLength2) {
  // Batch size 2, sequence length 2, vocab size 3.
  const std::vector<float> logits = {
      0.1f, 0.1f, 0.2f,  // Batch 0, Sequence 0
      0.0f, 5.0f, 1.0f,  // Batch 0, Sequence 1
      1.0f, 0.0f, 2.0f,  // Batch 1, Sequence 0
      0.0f, 0.0f, 0.0f   // Batch 1, Sequence 1
  };
  absl::Span<const float> logits_span = absl::MakeConstSpan(logits);
  const std::vector<int> topk_indices = {
      1, 2,  // Batch 0, Sequence 0
      1, 2,  // Batch 0, Sequence 1
      0, 2,  // Batch 1, Sequence 0
      0, 1   // Batch 1, Sequence 1
  };
  absl::Span<const int> topk_indices_span = absl::MakeConstSpan(topk_indices);
  std::vector<std::vector<float>> max_logit_values;
  auto probabilities = Softmax(logits_span, topk_indices_span,
                               /*temperature=*/1.0f, /*batch_size=*/2,
                               /*sequence_size=*/2, max_logit_values);
  ASSERT_TRUE(probabilities.ok());
  EXPECT_EQ(probabilities->size(), 2);
  EXPECT_EQ((*probabilities)[0].size(), 4);
  EXPECT_THAT((*probabilities)[0],
              ElementsAre(testing::FloatNear(0.47502f, 1e-4f),
                          testing::FloatNear(0.52498f, 1e-4f),
                          testing::FloatNear(0.98201f, 1e-4f),
                          testing::FloatNear(0.017986f, 1e-4f)));
  EXPECT_EQ((*probabilities)[1].size(), 4);
  EXPECT_THAT((*probabilities)[1],
              ElementsAre(testing::FloatNear(0.26894f, 1e-4f),
                          testing::FloatNear(0.73106f, 1e-4f),
                          testing::FloatNear(0.5f, 1e-4f),
                          testing::FloatNear(0.5f, 1e-4f)));

  EXPECT_EQ(max_logit_values.size(), 2);
  EXPECT_EQ(max_logit_values[0].size(), 2);
  EXPECT_THAT(max_logit_values[0], ElementsAre(0.2f, 5.0f));
  EXPECT_EQ(max_logit_values[1].size(), 2);
  EXPECT_THAT(max_logit_values[1], ElementsAre(2.0f, 0.0f));
}

TEST(SamplingCpuUtilTest, TopKTopPSampling_BatchSize2SequenceLength2) {
  // Batch of 2, sequence length 2, vocab size of 3.
  const std::vector<float> logits = {
      0.0f, 0.0f, 1.0f,  // b0, s0: top is 2
      1.0f, 0.0f, 0.0f,  // b0, s1: top is 0
      0.0f, 1.0f, 0.0f,  // b1, s0: top is 1
      0.0f, 0.0f, 1.0f   // b1, s1: top is 2
  };
  const std::vector<float> uniforms = UniformsFromSeed(4);
  std::vector<std::vector<float>> sampled_scores;
  auto sampled_ids = TopKTopPSampling(
      absl::MakeConstSpan(logits), /*k=*/2, /*p=*/0.5f,
      /*temperature=*/0.00001f, absl::MakeConstSpan(uniforms), /*batch_size=*/2,
      /*sequence_size=*/2, sampled_scores);
  ASSERT_TRUE(sampled_ids.ok());
  EXPECT_EQ(sampled_ids->size(), 2);
  EXPECT_THAT((*sampled_ids)[0], ElementsAre(2, 0));
  EXPECT_THAT((*sampled_ids)[1], ElementsAre(1, 2));

  EXPECT_EQ(sampled_scores.size(), 2);
  EXPECT_EQ(sampled_scores[0].size(), 2);
  EXPECT_EQ(sampled_scores[1].size(), 2);
}

TEST(SamplingCpuUtilTest, BenchmarkTopKTokenIds) {
  constexpr int kVocabSize = 256000;  // Gemma vocab size
  constexpr int kIterations = 10;
  std::vector<float> logits(kVocabSize);
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dis(-5.0f, 5.0f);
  for (float& val : logits) {
    val = dis(gen);
  }

  absl::Time start = absl::Now();
  for (int i = 0; i < kIterations; ++i) {
    auto res = TopKTokenIds(absl::MakeConstSpan(logits), /*k=*/1,
                            /*batch_size=*/1, /*sequence_size=*/1);
    ASSERT_TRUE(res.ok());
  }
  absl::Time end = absl::Now();
  absl::Duration duration = end - start;
  std::printf("\n[BENCHMARK] TopK=1 (greedy) execution took: %.3f ms\n",
              absl::ToDoubleMilliseconds(duration) / kIterations);

  start = absl::Now();
  for (int i = 0; i < kIterations; ++i) {
    auto res = TopKTokenIds(absl::MakeConstSpan(logits), /*k=*/40,
                            /*batch_size=*/1, /*sequence_size=*/1);
    ASSERT_TRUE(res.ok());
  }
  end = absl::Now();
  duration = end - start;
  std::printf("[BENCHMARK] TopK=40 (min-heap) execution took: %.3f ms\n",
              absl::ToDoubleMilliseconds(duration) / kIterations);

  start = absl::Now();
  for (int i = 0; i < kIterations; ++i) {
    auto res = TopKTokenIds(absl::MakeConstSpan(logits), /*k=*/256,
                            /*batch_size=*/1, /*sequence_size=*/1);
    ASSERT_TRUE(res.ok());
  }
  end = absl::Now();
  duration = end - start;
  std::printf("[BENCHMARK] TopK=256 (min-heap) execution took: %.3f ms\n",
              absl::ToDoubleMilliseconds(duration) / kIterations);

  start = absl::Now();
  for (int i = 0; i < kIterations; ++i) {
    auto res = TopKTokenIds(absl::MakeConstSpan(logits), /*k=*/1025,
                            /*batch_size=*/1, /*sequence_size=*/1);
    ASSERT_TRUE(res.ok());
  }
  end = absl::Now();
  duration = end - start;
  std::printf("[BENCHMARK] TopK=1025 (full-sort) execution took: %.3f ms\n\n",
              absl::ToDoubleMilliseconds(duration) / kIterations);
}

// A verbatim copy of the scalar greedy arg max that TopKTokenIds() used before
// it got explicit vectors. TopKTokenIds(k = 1) must return the same index for
// every input, including NaN, signed zeros, infinities and ties.
int ReferenceMaxElement(const float* logits, int size) {
  constexpr int kTileSize = 128;
  constexpr int kLaneCount = 8;
  float max = logits[0];
  int max_idx = 0;
  int i = 0;
  for (; i + kTileSize <= size; i += kTileSize) {
    const float* tile_logits = logits + i;
    float lanes[kLaneCount];
    std::copy_n(tile_logits, kLaneCount, lanes);
    for (int t = kLaneCount; t < kTileSize; t += kLaneCount) {
      for (int j = 0; j < kLaneCount; ++j) {
        lanes[j] = std::max(lanes[j], tile_logits[t + j]);
      }
    }
    const float tile_max = *std::max_element(lanes, lanes + kLaneCount);
    if (tile_max > max) {
      for (int j = 0; j < kTileSize; ++j) {
        if (tile_logits[j] == tile_max) {
          max = tile_max;
          max_idx = i + j;
          break;
        }
      }
    }
  }
  for (; i < size; ++i) {
    if (logits[i] > max) {
      max = logits[i];
      max_idx = i;
    }
  }
  return max_idx;
}

TEST(SamplingCpuUtilTest, TopKTokenIds_GreedyMatchesScalarReference) {
  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  const float kInf = std::numeric_limits<float>::infinity();
  std::mt19937 gen(1234);
  std::uniform_int_distribution<int> special_dis(0, 15);
  std::uniform_int_distribution<int> small_dis(-3, 3);
  std::uniform_real_distribution<float> dis(-5.0f, 5.0f);
  int num_checked = 0;
  for (int size : {1, 7, 8, 127, 128, 129, 255, 256, 1000, 32000, 32003}) {
    for (int trial = 0; trial < 80; ++trial) {
      std::vector<float> logits(size);
      for (float& val : logits) {
        // Trials 0-9: continuous values. 10-29: few distinct values (many
        // ties). 30-39: also NaN, +/-0 and +/-inf. 40-79: continuous values
        // with NaN, +/-0 and +/-inf, so that a NaN at the start of a lane can
        // hide a unique maximum.
        if (trial < 10) {
          val = dis(gen);
        } else {
          val = trial < 40 ? static_cast<float>(small_dis(gen)) : dis(gen);
          if (trial >= 30) {
            switch (special_dis(gen)) {
              case 0:
                val = kNaN;
                break;
              case 1:
                val = 0.0f;
                break;
              case 2:
                val = -0.0f;
                break;
              case 3:
                val = kInf;
                break;
              case 4:
                val = -kInf;
                break;
              default:
                break;
            }
          }
        }
      }
      if (trial >= 40 && std::isnan(logits[0])) {
        // A NaN first element makes every later comparison false. Keep it
        // finite here; trials 30-39 cover that case.
        logits[0] = dis(gen);
      }
      auto ids = TopKTokenIds(absl::MakeConstSpan(logits), /*k=*/1);
      ASSERT_TRUE(ids.ok());
      ASSERT_EQ((*ids)[0][0], ReferenceMaxElement(logits.data(), size))
          << "size " << size << " trial " << trial;
      ++num_checked;
    }
  }
  EXPECT_EQ(num_checked, 11 * 80);

  // A NaN at the start of lane 2 of the second tile hides the unique maximum
  // at index 138 (same lane). Also an earlier -0 and a later +0.
  std::vector<float> logits(256, -1.0f);
  logits[9] = -0.0f;
  logits[17] = 0.0f;
  logits[130] = kNaN;
  logits[138] = 0.5f;
  auto ids = TopKTokenIds(absl::MakeConstSpan(logits), /*k=*/1);
  ASSERT_TRUE(ids.ok());
  EXPECT_EQ((*ids)[0][0], ReferenceMaxElement(logits.data(), 256));
}

// A verbatim copy of the scalar min-heap Top-K selection that TopKTokenIds()
// used for 1 < k <= 1024 before SIMD threshold pruning.
std::vector<int> ReferenceTopKMinHeap(const float* logits, int vocab_size,
                                      int k) {
  struct LogitIndex {
    float logit;
    int index;
  };
  auto min_heap_comp = [](const LogitIndex& l, const LogitIndex& r) {
    return l.logit > r.logit;
  };
  const int actual_k = std::min(k, vocab_size);
  std::vector<LogitIndex> min_heap;
  min_heap.reserve(actual_k);
  for (int i = 0; i < actual_k; ++i) {
    min_heap.push_back({logits[i], i});
  }
  absl::c_make_heap(min_heap, min_heap_comp);
  for (int i = actual_k; i < vocab_size; ++i) {
    const float val = logits[i];
    if (val > min_heap.front().logit) {
      absl::c_pop_heap(min_heap, min_heap_comp);
      min_heap.back() = {val, i};
      absl::c_push_heap(min_heap, min_heap_comp);
    }
  }
  absl::c_sort(min_heap, [](const LogitIndex& a, const LogitIndex& b) {
    if (a.logit != b.logit) {
      return a.logit > b.logit;
    }
    return a.index < b.index;
  });
  std::vector<int> result(k, 0);
  for (int i = 0; i < actual_k; ++i) {
    result[i] = min_heap[i].index;
  }
  return result;
}

TEST(SamplingCpuUtilTest, TopKTokenIds_MinHeapMatchesScalarReference) {
  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  const float kInf = std::numeric_limits<float>::infinity();
  std::mt19937 gen(5678);
  std::uniform_int_distribution<int> special_dis(0, 15);
  std::uniform_int_distribution<int> small_dis(-3, 3);
  std::uniform_real_distribution<float> dis(-5.0f, 5.0f);

  for (int size : {1, 7, 16, 31, 32, 33, 64, 129, 1003, 4099}) {
    for (int k : {2, 5, 16, 40, 256}) {
      for (int trial = 0; trial < 12; ++trial) {
        std::vector<float> logits(size);
        const int actual_k = std::min(k, size);
        for (int idx = 0; idx < size; ++idx) {
          float& val = logits[idx];
          if (trial < 4) {
            val = dis(gen);
          } else if (trial < 8) {
            val = static_cast<float>(small_dis(gen));
          } else {
            val = dis(gen);
            switch (special_dis(gen)) {
              case 0:
                // Only inject NaNs after the initial heap so std::sort's
                // comparator receives a valid strict-weak ordering; verifies
                // SIMD threshold pruning ignores NaNs without hiding larger
                // finite values in the same vector.
                if (idx >= actual_k) {
                  val = kNaN;
                }
                break;
              case 1:
                val = 0.0f;
                break;
              case 2:
                val = -0.0f;
                break;
              case 3:
                val = kInf;
                break;
              case 4:
                val = -kInf;
                break;
              default:
                break;
            }
          }
        }
        auto ids = TopKTokenIds(absl::MakeConstSpan(logits), k);
        ASSERT_TRUE(ids.ok());
        ASSERT_EQ((*ids)[0], ReferenceTopKMinHeap(logits.data(), size, k))
            << "size=" << size << " k=" << k << " trial=" << trial;
      }
    }
  }

  // Multi-batch and multi-sequence parity with shared min_heap reuse.
  constexpr int kBatch = 2;
  constexpr int kSeq = 3;
  constexpr int kVocab = 517;
  constexpr int kTopK = 40;
  std::vector<float> batched_logits(kBatch * kSeq * kVocab);
  for (float& val : batched_logits) {
    val = dis(gen);
  }
  auto batched_ids = TopKTokenIds(absl::MakeConstSpan(batched_logits), kTopK,
                                  kBatch, kSeq);
  ASSERT_TRUE(batched_ids.ok());
  for (int b = 0; b < kBatch; ++b) {
    for (int s = 0; s < kSeq; ++s) {
      const float* row = batched_logits.data() + (b * kSeq + s) * kVocab;
      const std::vector<int> expected =
          ReferenceTopKMinHeap(row, kVocab, kTopK);
      const absl::Span<const int> actual =
          absl::MakeConstSpan((*batched_ids)[b]).subspan(s * kTopK, kTopK);
      EXPECT_THAT(actual, testing::ElementsAreArray(expected))
          << "b=" << b << " s=" << s;
    }
  }
}

namespace {

// Naive full-vocabulary double-precision reference implementation for
// TopKTopPSampling parity.
std::pair<int, float> ReferenceTopKTopPSampleRow(const float* logits,
                                                 int vocab_size, int k, float p,
                                                 float temperature,
                                                 float uniform) {
  k = std::min(k, vocab_size);
  std::vector<int> idx(vocab_size);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [logits](int a, int b) {
    if (logits[a] != logits[b]) return logits[a] > logits[b];
    return a < b;
  });
  idx.resize(k);
  const float max_logit = logits[idx[0]];
  const double temp =
      std::max<double>(temperature, std::numeric_limits<float>::epsilon());
  std::vector<double> probs(k);
  double sum = 0.0;
  for (int i = 0; i < k; ++i) {
    probs[i] = std::exp(static_cast<double>(logits[idx[i]] - max_logit) / temp);
    sum += probs[i];
  }
  if (sum <= std::numeric_limits<double>::epsilon()) {
    std::fill(probs.begin(), probs.end(), 1.0 / static_cast<double>(k));
  } else {
    for (double& pr : probs) pr /= sum;
  }
  double cum = 0.0;
  int n = 0;
  if (p >= 1.0f) {
    cum = 1.0;
    n = k;
  } else {
    for (int i = 0; i < k; ++i) {
      cum += probs[i];
      n = i + 1;
      if (static_cast<float>(cum) >= p) break;
    }
  }
  const double target = static_cast<double>(uniform) * cum;
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    acc += probs[i];
    if (target <= acc) return {idx[i], static_cast<float>(probs[i])};
  }
  return {idx[n - 1], static_cast<float>(probs[n - 1])};
}

}  // namespace

TEST(SamplingCpuUtilTest, TopKTopPSamplingLargeKAndPureTopPMatchesReference) {
  std::mt19937 gen(20261211);
  TopKTopPSamplingScratch scratch;

  // Test both pure top-p (k == vocab_size) and intermediate large k (> 1024)
  // across non-multiple-of-SIMD vocabulary sizes.
  for (int vocab_size : {2048, 4099}) {
    for (int k : {1500, vocab_size}) {
      // Peaked + tail distribution (typical LLM logits).
      std::vector<float> logits(vocab_size);
      std::normal_distribution<float> dist(-15.0f, 4.0f);
      for (float& v : logits) v = dist(gen);
      logits[17] = 12.5f;
      logits[1023] = 11.8f;
      logits[vocab_size - 3] = 11.2f;
      logits[512] = 10.7f;

      for (float temp : {0.3f, 0.7f, 1.5f}) {
        for (float p : {0.5f, 0.95f, 1.0f}) {
          for (float u : {0.0f, 0.25f, 0.7f, 0.99f}) {
            std::vector<std::vector<float>> scores;
            auto ids = TopKTopPSampling(logits, k, p, temp, {u},
                                        /*batch_size=*/1, /*sequence_size=*/1,
                                        scores, scratch);
            ASSERT_TRUE(ids.ok()) << ids.status();
            auto [ref_id, ref_prob] = ReferenceTopKTopPSampleRow(
                logits.data(), vocab_size, k, p, temp, u);
            EXPECT_EQ((*ids)[0][0], ref_id)
                << "V=" << vocab_size << " k=" << k << " T=" << temp
                << " p=" << p << " u=" << u;
            EXPECT_NEAR(scores[0][0], ref_prob, 1e-5f)
                << "V=" << vocab_size << " k=" << k << " T=" << temp
                << " p=" << p << " u=" << u;
          }
        }
      }
    }
  }

  // Multi-batch, multi-sequence pure top-p with shared scratch reuse.
  constexpr int kBatch = 2;
  constexpr int kSeq = 3;
  constexpr int kVocab = 2503;
  std::vector<float> batched(kBatch * kSeq * kVocab);
  std::normal_distribution<float> dist(0.0f, 5.0f);
  for (float& v : batched) v = dist(gen);
  std::vector<float> uniforms = {0.05f, 0.2f, 0.45f, 0.6f, 0.85f, 0.98f};
  std::vector<std::vector<float>> scores;
  auto ids = TopKTopPSampling(batched, kVocab, /*p=*/0.9f, /*temperature=*/0.8f,
                              uniforms, kBatch, kSeq, scores, scratch);
  ASSERT_TRUE(ids.ok());
  for (int b = 0; b < kBatch; ++b) {
    for (int s = 0; s < kSeq; ++s) {
      const float* row = batched.data() + (b * kSeq + s) * kVocab;
      auto [ref_id, ref_prob] = ReferenceTopKTopPSampleRow(
          row, kVocab, kVocab, 0.9f, 0.8f, uniforms[b * kSeq + s]);
      EXPECT_EQ((*ids)[b][s], ref_id) << "b=" << b << " s=" << s;
      EXPECT_NEAR(scores[b][s], ref_prob, 1e-5f) << "b=" << b << " s=" << s;
    }
  }
}

TEST(SamplingCpuUtilTest,
     TopKTopPSampling_LargeVocab262144_MatchesDoubleReference) {
  constexpr int kVocab = 262144;
  std::mt19937 gen(20261217);
  std::normal_distribution<float> dist(0.0f, 3.0f);
  std::vector<float> logits(kVocab);
  for (float& v : logits) v = dist(gen);

  TopKTopPSamplingScratch scratch;
  // Verifies that double accumulation avoids float32 descending-sum truncation
  // at V=262144, p=1.0 (especially in the far tail u=0.9999) and that bounded
  // heap-pop + sort fallback matches the double reference at p=0.95 and p=1.0.
  for (float temp : {0.7f, 1.0f, 1.5f}) {
    for (float p : {0.95f, 1.0f}) {
      for (float u : {0.0f, 0.5f, 0.99f, 0.9999f}) {
        std::vector<std::vector<float>> scores;
        auto ids = TopKTopPSampling(logits, kVocab, p, temp, {u},
                                    /*batch_size=*/1, /*sequence_size=*/1,
                                    scores, scratch);
        ASSERT_TRUE(ids.ok()) << ids.status();
        auto [ref_id, ref_prob] = ReferenceTopKTopPSampleRow(
            logits.data(), kVocab, kVocab, p, temp, u);
        EXPECT_EQ((*ids)[0][0], ref_id)
            << "T=" << temp << " p=" << p << " u=" << u;
        EXPECT_NEAR(scores[0][0], ref_prob, 1e-5f)
            << "T=" << temp << " p=" << p << " u=" << u;
      }
    }
  }

  // Peaked distribution at T=1.0 (95% survivors, tiny nucleus: exercises the
  // max-heap fast path without falling back to sort).
  logits[1000] = 25.0f;
  logits[2000] = 24.5f;
  logits[3000] = 23.8f;
  for (float p : {0.95f, 1.0f}) {
    for (float u : {0.0f, 0.5f, 0.99f}) {
      std::vector<std::vector<float>> scores;
      auto ids = TopKTopPSampling(logits, kVocab, p, /*temperature=*/1.0f, {u},
                                  /*batch_size=*/1, /*sequence_size=*/1, scores,
                                  scratch);
      ASSERT_TRUE(ids.ok()) << ids.status();
      auto [ref_id, ref_prob] = ReferenceTopKTopPSampleRow(
          logits.data(), kVocab, kVocab, p, /*temperature=*/1.0f, u);
      EXPECT_EQ((*ids)[0][0], ref_id) << "peaked p=" << p << " u=" << u;
      EXPECT_NEAR(scores[0][0], ref_prob, 1e-5f)
          << "peaked p=" << p << " u=" << u;
    }
  }
}

TEST(SamplingCpuUtilTest, TopKTopPSamplingLargeKEdgeCases) {
  constexpr int kVocab = 2051;
  TopKTopPSamplingScratch scratch;

  // 1. Uniform logits: all tokens within cutoff; exercises heap-pop fallback to
  // sort for large flat survivor sets at both p < 1 and p == 1.
  {
    std::vector<float> logits(4096, 3.0f);
    for (float p : {0.95f, 1.0f}) {
      for (float u : {0.0f, 0.25f, 0.5f, 0.99f}) {
        std::vector<std::vector<float>> scores;
        auto ids = TopKTopPSampling(logits, 4096, p, /*temperature=*/1.0f, {u},
                                    1, 1, scores, scratch);
        ASSERT_TRUE(ids.ok());
        auto [ref_id, ref_prob] = ReferenceTopKTopPSampleRow(
            logits.data(), 4096, 4096, p, /*temperature=*/1.0f, u);
        EXPECT_EQ((*ids)[0][0], ref_id) << "uniform p=" << p << " u=" << u;
        EXPECT_NEAR(scores[0][0], ref_prob, 1e-6f)
            << "uniform p=" << p << " u=" << u;
      }
    }
  }

  // 2. Temperature = 0.0f with large k picks the argmax (earliest tie).
  {
    std::vector<float> logits(kVocab, -5.0f);
    logits[1234] = 7.0f;
    logits[1500] = 7.0f;
    std::vector<std::vector<float>> scores;
    auto ids =
        TopKTopPSampling(logits, kVocab, /*p=*/0.95f,
                         /*temperature=*/0.0f, {0.0f}, 1, 1, scores, scratch);
    ASSERT_TRUE(ids.ok());
    EXPECT_EQ((*ids)[0][0], 1234);
    EXPECT_TRUE(std::isfinite(scores[0][0]));
  }

  // 3. Extreme temperature causing non-finite cutoff falls back safely.
  {
    std::vector<float> logits(kVocab, 1.0f);
    logits[77] = 2.0f;
    logits[88] = std::numeric_limits<float>::quiet_NaN();
    std::vector<std::vector<float>> scores;
    auto ids =
        TopKTopPSampling(logits, kVocab, /*p=*/0.95f,
                         /*temperature=*/1e38f, {0.0f}, 1, 1, scores, scratch);
    ASSERT_TRUE(ids.ok());
    EXPECT_NE((*ids)[0][0], 88);
    EXPECT_TRUE(std::isfinite(scores[0][0]));
    EXPECT_GT(scores[0][0], 0.0f);
    EXPECT_LE(scores[0][0], 1.0f);
  }

  // 4. Positive infinity logit selects the +inf token with a defined finite
  // score (1.0f, not NaN) for both small k and large k.
  for (int k : {40, kVocab}) {
    std::vector<float> logits(kVocab, 0.0f);
    logits[1900] = std::numeric_limits<float>::infinity();
    std::vector<std::vector<float>> scores;
    auto ids = TopKTopPSampling(logits, k, /*p=*/0.95f, /*temperature=*/0.7f,
                                {0.5f}, 1, 1, scores, scratch);
    ASSERT_TRUE(ids.ok()) << "k=" << k;
    EXPECT_EQ((*ids)[0][0], 1900) << "k=" << k;
    EXPECT_TRUE(std::isfinite(scores[0][0])) << "k=" << k;
    EXPECT_FLOAT_EQ(scores[0][0], 1.0f) << "k=" << k;
  }

  // 5. All -inf logits return token 0 with a defined finite score (not NaN).
  for (int k : {40, kVocab}) {
    std::vector<float> logits(kVocab, -std::numeric_limits<float>::infinity());
    std::vector<std::vector<float>> scores;
    auto ids = TopKTopPSampling(logits, k, /*p=*/0.95f, /*temperature=*/0.7f,
                                {0.5f}, 1, 1, scores, scratch);
    ASSERT_TRUE(ids.ok()) << "k=" << k;
    EXPECT_EQ((*ids)[0][0], 0) << "k=" << k;
    EXPECT_TRUE(std::isfinite(scores[0][0])) << "k=" << k;
    EXPECT_FLOAT_EQ(scores[0][0], 1.0f) << "k=" << k;
  }

  // 6. NaN at index 0 (for both small k and large k) does not corrupt sorting,
  // max_logit, or score.
  for (int k : {40, 2048}) {
    std::vector<float> logits(2048, 0.0f);
    logits[0] = std::numeric_limits<float>::quiet_NaN();
    logits[1900] = 100.0f;
    std::vector<std::vector<float>> scores;
    auto ids = TopKTopPSampling(logits, k, /*p=*/0.95f, /*temperature=*/0.7f,
                                {0.5f}, 1, 1, scores, scratch);
    ASSERT_TRUE(ids.ok()) << "k=" << k;
    EXPECT_EQ((*ids)[0][0], 1900) << "k=" << k;
    EXPECT_TRUE(std::isfinite(scores[0][0])) << "k=" << k;
    EXPECT_NEAR(scores[0][0], 1.0f, 1e-5f) << "k=" << k;
  }

  // 7. NaN at a 128-element tile head (index 1792 = 14 * 128) hides the tile's
  // maximum (index 1900 = 100.0f) from MaxElement; deriving max_logit from the
  // selected candidates prevents exp() overflow and an inf score.
  {
    std::vector<float> logits(2048, 0.0f);
    logits[1792] = std::numeric_limits<float>::quiet_NaN();
    logits[1900] = 100.0f;
    std::vector<std::vector<float>> scores;
    auto ids = TopKTopPSampling(logits, /*k=*/2048, /*p=*/0.95f,
                                /*temperature=*/0.7f, {0.5f}, 1, 1, scores,
                                scratch);
    ASSERT_TRUE(ids.ok());
    EXPECT_EQ((*ids)[0][0], 1900);
    EXPECT_TRUE(std::isfinite(scores[0][0]));
    EXPECT_NEAR(scores[0][0], 1.0f, 1e-5f);
  }

  // 8. All-NaN row returns a defined finite fallback score (not NaN).
  for (int k : {40, 2048}) {
    std::vector<float> logits(2048, std::numeric_limits<float>::quiet_NaN());
    std::vector<std::vector<float>> scores;
    auto ids = TopKTopPSampling(logits, k, /*p=*/0.95f, /*temperature=*/0.7f,
                                {0.5f}, 1, 1, scores, scratch);
    ASSERT_TRUE(ids.ok()) << "k=" << k;
    EXPECT_EQ((*ids)[0][0], 0) << "k=" << k;
    EXPECT_TRUE(std::isfinite(scores[0][0])) << "k=" << k;
    EXPECT_FLOAT_EQ(scores[0][0], 1.0f) << "k=" << k;
  }
}

TEST(SamplingCpuUtilTest, TopKTopPSamplingScratchReuseAcrossVaryingK) {
  constexpr int kVocab = 2053;
  std::mt19937 gen(42);
  std::normal_distribution<float> dist(0.0f, 3.0f);
  std::vector<float> logits(kVocab);
  for (float& v : logits) v = dist(gen);

  TopKTopPSamplingScratch scratch;
  for (int k : {kVocab, 16, 1, 1500, 40}) {
    std::vector<std::vector<float>> scores;
    auto ids = TopKTopPSampling(logits, k, /*p=*/0.9f, /*temperature=*/0.8f,
                                {0.35f}, 1, 1, scores, scratch);
    ASSERT_TRUE(ids.ok()) << "k=" << k;
    auto [ref_id, ref_prob] = ReferenceTopKTopPSampleRow(
        logits.data(), kVocab, k, /*p=*/0.9f, /*temperature=*/0.8f, 0.35f);
    EXPECT_EQ((*ids)[0][0], ref_id) << "k=" << k;
    if (k > 1) {
      EXPECT_NEAR(scores[0][0], ref_prob, 1e-5f) << "k=" << k;
    } else {
      EXPECT_FLOAT_EQ(scores[0][0], 1.0f);
    }
  }
}

}  // namespace
}  // namespace litert::lm
