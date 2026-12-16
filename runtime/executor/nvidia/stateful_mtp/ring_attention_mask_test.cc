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

#include "runtime/executor/nvidia/stateful_mtp/ring_attention_mask.h"

#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::lm::nvidia {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;

constexpr float kM = kRingAttentionMaskedValue;

TEST(RingAttentionMaskTest, CausalAttentionMasksEmptyAndFutureSlots) {
  // Ring of 4 slots holding positions 0, 1, 2 and an empty slot (-1).
  const std::vector<int> slot_pos = {0, 1, 2, -1};
  const std::vector<int> query_pos = {0, 1, 2};
  std::vector<float> mask(query_pos.size() * slot_pos.size(), 1.0f);

  EXPECT_THAT(
      FillRingAttentionMask(slot_pos, query_pos, /*num_valid_rows=*/3,
                            /*fallback_slot=*/0, kM, absl::MakeSpan(mask)),
      IsOk());
  EXPECT_THAT(mask, ElementsAre(0.0f, kM, kM, kM,        // q=0 -> {0}
                                0.0f, 0.0f, kM, kM,      // q=1 -> {0, 1}
                                0.0f, 0.0f, 0.0f, kM));  // q=2 -> {0, 1, 2}
}

TEST(RingAttentionMaskTest, WrapAroundEvictsPositionsAtOrBeforeQueryMinusRing) {
  // Ring of 4: slot 0 holds pos 4, slot 1 holds stale pos 1 (outside window
  // for q=5 since 1 == 5 - 4), slot 2 holds pos 2, slot 3 holds pos 3.
  // For q=5: window is (1, 5], so slots {0 (pos 4), 2 (pos 2), 3 (pos 3)} are
  // attended, while slot 1 (pos 1) is masked.
  const std::vector<int> slot_pos = {4, 1, 2, 3};
  const std::vector<int> query_pos = {5};
  std::vector<float> mask(4, 1.0f);

  EXPECT_THAT(
      FillRingAttentionMask(slot_pos, query_pos, /*num_valid_rows=*/1,
                            /*fallback_slot=*/0, kM, absl::MakeSpan(mask)),
      IsOk());
  EXPECT_THAT(mask, ElementsAre(0.0f, kM, 0.0f, 0.0f));
}

TEST(RingAttentionMaskTest, MasksStaleFutureSlotsLeftByRejectedDrafts) {
  // Suppose a rejected draft previously wrote pos 6 into slot 2; a subsequent
  // prime step runs at q=4 (slot 0). Slot 2 holds p=6 > q=4 and must be masked.
  const std::vector<int> slot_pos = {4, 1, 6, 3};
  const std::vector<int> query_pos = {4};
  std::vector<float> mask(4, 1.0f);

  EXPECT_THAT(
      FillRingAttentionMask(slot_pos, query_pos, /*num_valid_rows=*/1,
                            /*fallback_slot=*/0, kM, absl::MakeSpan(mask)),
      IsOk());
  EXPECT_THAT(mask, ElementsAre(0.0f, 0.0f, kM, 0.0f));
}

TEST(RingAttentionMaskTest, PaddingRowsAttendOnlyFallbackSlot) {
  const std::vector<int> slot_pos = {0, 1, -1, -1};
  const std::vector<int> query_pos = {0, 1, 1, 1};
  std::vector<float> mask(query_pos.size() * slot_pos.size(), 1.0f);

  EXPECT_THAT(
      FillRingAttentionMask(slot_pos, query_pos, /*num_valid_rows=*/2,
                            /*fallback_slot=*/1, kM, absl::MakeSpan(mask)),
      IsOk());
  EXPECT_THAT(mask, ElementsAre(0.0f, kM, kM, kM,    // valid q=0
                                0.0f, 0.0f, kM, kM,  // valid q=1
                                kM, 0.0f, kM, kM,    // pad -> fallback slot 1
                                kM, 0.0f, kM, kM));  // pad -> fallback slot 1
}

TEST(RingAttentionMaskTest, HandlesOutOfRangeFallbackSlotGracefully) {
  const std::vector<int> slot_pos = {0, -1};
  const std::vector<int> query_pos = {0, 0};
  std::vector<float> mask(4, 1.0f);

  EXPECT_THAT(
      FillRingAttentionMask(slot_pos, query_pos, /*num_valid_rows=*/1,
                            /*fallback_slot=*/-1, kM, absl::MakeSpan(mask)),
      IsOk());
  EXPECT_THAT(mask, ElementsAre(0.0f, kM, kM, kM));
}

TEST(RingAttentionMaskTest, RejectsInvalidArguments) {
  const std::vector<int> slot_pos = {0, 1};
  const std::vector<int> query_pos = {0, 1};
  std::vector<float> mask(4, 0.0f);

  EXPECT_THAT(
      FillRingAttentionMask({}, query_pos, 1, 0, kM, absl::MakeSpan(mask)),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      FillRingAttentionMask(slot_pos, {}, 0, 0, kM, absl::MakeSpan(mask)),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(FillRingAttentionMask(slot_pos, query_pos, -1, 0, kM,
                                    absl::MakeSpan(mask)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(FillRingAttentionMask(slot_pos, query_pos, 3, 0, kM,
                                    absl::MakeSpan(mask)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  std::vector<float> short_mask(3, 0.0f);
  EXPECT_THAT(FillRingAttentionMask(slot_pos, query_pos, 2, 0, kM,
                                    absl::MakeSpan(short_mask)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::lm::nvidia
