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

#include "runtime/executor/nvidia/parallel_mtp/parallel_mtp_masks.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/fixed_array.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/nvidia/parallel_mtp/testing/fake_model_test_utils.h"
#include "runtime/proto/executor_metadata.pb.h"

namespace litert::lm::nvidia {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;

using DraftVisibility = ParallelMtpMaskConvention::DraftVisibility;
using LocalWindow = ParallelMtpMaskConvention::LocalWindow;
using UnusedSlots = ParallelMtpMaskConvention::UnusedSlots;

// The inputs of one drafter pass.
struct Inputs {
  explicit Inputs(const ParallelMtpGeometry& geometry)
      : mask_columns(geometry.global_context + geometry.slot_size),
        local_columns(geometry.local_ring > 0
                          ? geometry.local_ring + geometry.slot_size
                          : 0),
        input_pos(geometry.slot_size, -1),
        mask(geometry.slot_size * mask_columns, true),
        local_mask(geometry.slot_size * local_columns, true) {}

  // The row of slot `i` of a mask as a string of 0s and 1s: the context
  // columns, a separator, and the columns of the slots.
  static std::string Row(const absl::FixedArray<bool>& mask, size_t columns,
                         size_t num_slots, int i) {
    std::string row;
    for (size_t c = 0; c < columns; ++c) {
      if (c + num_slots == columns) {
        row += '|';
      }
      row += mask[i * columns + c] ? '1' : '0';
    }
    return row;
  }
  std::string MaskRow(int i) const {
    return Row(mask, mask_columns, input_pos.size(), i);
  }
  std::string LocalRow(int i) const {
    return Row(local_mask, local_columns, input_pos.size(), i);
  }

  size_t mask_columns;
  size_t local_columns;
  std::vector<int32_t> input_pos;
  absl::FixedArray<bool> mask;
  absl::FixedArray<bool> local_mask;
};

absl::Status Fill(const ParallelMtpGeometry& geometry,
                  const ParallelMtpMaskConvention& convention, int position,
                  int num_drafts, Inputs& inputs) {
  return FillParallelMtpInputs(geometry, convention, position, num_drafts,
                               absl::MakeSpan(inputs.input_pos),
                               absl::MakeSpan(inputs.mask),
                               absl::MakeSpan(inputs.local_mask));
}

// The geometry of the golden vectors: 4 slots, 12 global context columns, a
// local ring of 8 slots and a window of 3 positions.
constexpr ParallelMtpGeometry kGolden = {
    .slot_size = 4, .global_context = 12, .local_ring = 8, .sliding_window = 3};

// The convention of a prefill pass of the base model over the slots: causal
// slots, each with the local window that ends at it.
constexpr ParallelMtpMaskConvention kPrefillConvention = {
    .draft_visibility = DraftVisibility::kCausal,
    .local_window = LocalWindow::kQueryRelative,
    .position_offset = 0,
    .unused_slots = UnusedSlots::kMasked};

// T-M1: the golden vector of the default convention.
TEST(ParallelMtpMasksTest, TM1GoldenVector) {
  Inputs inputs(kGolden);

  ASSERT_THAT(Fill(kGolden, {}, /*position=*/10, /*num_drafts=*/3, inputs),
              IsOk());

  EXPECT_THAT(inputs.input_pos, ElementsAre(10, 11, 12, 0));
  // Context columns 0..11, then the slots 0..3: every drafted slot sees the
  // processed positions and all the drafted slots.
  EXPECT_EQ(inputs.MaskRow(0), "111111111100|1110");
  EXPECT_EQ(inputs.MaskRow(1), "111111111100|1110");
  EXPECT_EQ(inputs.MaskRow(2), "111111111100|1110");
  EXPECT_EQ(inputs.MaskRow(3), "000000000000|0000");
  // The ring slots 0..7 hold the positions 8, 9, 2, 3, 4, 5, 6, 7. Every
  // drafted slot sees the context of the window of slot 0 (8, 9), and all
  // the drafted slots.
  EXPECT_EQ(inputs.LocalRow(0), "11000000|1110");
  EXPECT_EQ(inputs.LocalRow(1), "11000000|1110");
  EXPECT_EQ(inputs.LocalRow(2), "11000000|1110");
  EXPECT_EQ(inputs.LocalRow(3), "00000000|0000");
}

TEST(ParallelMtpMasksTest, TM1TheDefaultConventionIsTheDraftersExport) {
  const ParallelMtpMaskConvention convention;

  EXPECT_EQ(convention.draft_visibility, DraftVisibility::kBidirectional);
  EXPECT_EQ(convention.local_window, LocalWindow::kAnchorRelative);
  EXPECT_EQ(convention.position_offset, 0);
  EXPECT_EQ(convention.unused_slots, UnusedSlots::kMasked);
}

TEST(ParallelMtpMasksTest, TM1GoldenVectorOfThePrefillConvention) {
  Inputs inputs(kGolden);

  ASSERT_THAT(Fill(kGolden, kPrefillConvention, /*position=*/10,
                   /*num_drafts=*/3, inputs),
              IsOk());

  EXPECT_THAT(inputs.input_pos, ElementsAre(10, 11, 12, 0));
  EXPECT_EQ(inputs.MaskRow(0), "111111111100|1000");
  EXPECT_EQ(inputs.MaskRow(1), "111111111100|1100");
  EXPECT_EQ(inputs.MaskRow(2), "111111111100|1110");
  EXPECT_EQ(inputs.MaskRow(3), "000000000000|0000");
  EXPECT_EQ(inputs.LocalRow(0), "11000000|1000");  // 10 sees 8, 9, itself.
  EXPECT_EQ(inputs.LocalRow(1), "01000000|1100");  // 11 sees 9, 10, itself.
  EXPECT_EQ(inputs.LocalRow(2), "00000000|1110");  // 12 sees 10, 11, itself.
  EXPECT_EQ(inputs.LocalRow(3), "00000000|0000");
}

// T-M2: the ring slots that a verify pass wrote for rejected draft tokens are
// not visible.
TEST(ParallelMtpMasksTest, TM2GarbageSlotsAreInvisible) {
  // A verify pass of 4 rows at position 6 accepted no draft token: the ring
  // slots of the positions 7, 8 and 9 (7, 0 and 1) hold garbage, and the next
  // round starts at position 7.
  Inputs inputs(kGolden);

  ASSERT_THAT(Fill(kGolden, {}, /*position=*/7, /*num_drafts=*/3, inputs),
              IsOk());

  // The ring slots 0..6 hold the positions 0..6; slot 7 holds none. Every
  // slot sees the positions 5 and 6.
  EXPECT_EQ(inputs.LocalRow(0), "00000110|1110");
  EXPECT_EQ(inputs.LocalRow(1), "00000110|1110");
  EXPECT_EQ(inputs.LocalRow(2), "00000110|1110");
  EXPECT_EQ(inputs.MaskRow(0), "111111100000|1110");

  // With the windows of a prefill pass: 7 sees 5 and 6, 8 sees 6.
  ASSERT_THAT(Fill(kGolden, kPrefillConvention, /*position=*/7,
                   /*num_drafts=*/3, inputs),
              IsOk());
  EXPECT_EQ(inputs.LocalRow(0), "00000110|1000");
  EXPECT_EQ(inputs.LocalRow(1), "00000010|1100");
  EXPECT_EQ(inputs.LocalRow(2), "00000000|1110");
  EXPECT_EQ(inputs.MaskRow(0), "111111100000|1000");
}

// T-M2, for every round of a run: with a ring that has the slack of a verify
// pass, a slot attends to exactly the positions of its window that the base
// model processed, whatever the rejected rows of earlier verify passes wrote.
TEST(ParallelMtpMasksTest, TM2NoRejectedRowIsEverVisible) {
  constexpr int kVerifyWidth = 4;
  constexpr int kGarbage = -1;
  constexpr int kEmpty = -2;
  for (const ParallelMtpMaskConvention& convention :
       {ParallelMtpMaskConvention(), kPrefillConvention}) {
    const bool query_relative =
        convention.local_window == LocalWindow::kQueryRelative;
    for (int window = 1; window <= 5; ++window) {
      // The smallest ring that a rollback without copies needs.
      const ParallelMtpGeometry geometry = {
          .slot_size = 3,
          .global_context = 64,
          .local_ring = window + kVerifyWidth - 1,
          .sliding_window = window};
      Inputs inputs(geometry);
      // What the ring slots hold: a processed position, garbage, or nothing.
      std::vector<int> ring(geometry.local_ring, kEmpty);
      ring[0] = 0;
      // Every round accepts `position % kVerifyWidth` draft tokens.
      for (int position = 1; position + kVerifyWidth <= 64;) {
        SCOPED_TRACE(absl::StrCat(FormatParallelMtpMaskConvention(convention),
                                  " window ", window, " position ", position));
        ASSERT_THAT(
            Fill(geometry, convention, position, /*num_drafts=*/3, inputs),
            IsOk());
        for (int i = 0; i < 3; ++i) {
          std::vector<int> visible;
          for (int c = 0; c < geometry.local_ring; ++c) {
            if (inputs.local_mask[i * inputs.local_columns + c]) {
              visible.push_back(ring[c]);
            }
          }
          // The processed positions of the window that ends at the slot, or
          // at slot 0.
          const int window_end = query_relative ? position + i : position;
          std::vector<int> expected;
          for (int y = position - 1; y >= 0 && y > window_end - window; --y) {
            expected.push_back(y);
          }
          EXPECT_THAT(visible, ::testing::UnorderedElementsAreArray(expected))
              << "slot " << i;
        }
        // The verify pass writes all its rows; the accepted ones stay.
        const int num_accepted = position % kVerifyWidth;
        for (int t = 0; t < kVerifyWidth; ++t) {
          ring[(position + t) % geometry.local_ring] =
              t <= num_accepted ? position + t : kGarbage;
        }
        position += num_accepted + 1;
      }
    }
  }
}

// T-M3: with causal slots and a query-relative window, the local mask is the
// base model's prefill mask for a chunk of the drafted slots at the pending
// token's position, bit for bit.
TEST(ParallelMtpMasksTest, TM3CausalQueryLocalMaskEqualsStockPrefillMask) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));
  for (const int ring : {4, 8, 11}) {
    for (const int num_slots : {2, 3, 5}) {
      const ParallelMtpGeometry base = {.slot_size = num_slots,
                                        .global_context = 3 * ring + 1,
                                        .local_ring = ring};
      Inputs inputs(base);
      LITERT_ASSERT_OK_AND_ASSIGN(
          TensorBuffer stock,
          TensorBuffer::CreateManaged(
              env, TensorBufferType::kHostMemory,
              RankedTensorType(
                  ElementType::Bool,
                  Layout(Dimensions({1, 1, num_slots, ring + num_slots}))),
              inputs.local_mask.size() * sizeof(bool)));
      for (int window = 1; window <= ring; ++window) {
        ParallelMtpGeometry geometry = base;
        geometry.sliding_window = window;
        for (int num_drafts = 1; num_drafts <= num_slots; ++num_drafts) {
          for (int position = 1; position <= base.global_context; ++position) {
            ASSERT_THAT(Fill(geometry, kPrefillConvention, position, num_drafts,
                             inputs),
                        IsOk());
            ASSERT_THAT(InitializeAndFillAttentionMask(
                            stock, /*is_f16=*/false, position, num_drafts,
                            proto::ATTENTION_MASK_TYPE_CAUSAL,
                            /*token_ids=*/std::nullopt, window,
                            RingBufferAttentionMaskMode::kPrefill),
                        IsOk());
            auto lock = TensorBufferScopedLock::Create<bool>(
                stock, TensorBuffer::LockMode::kRead);
            ASSERT_TRUE(lock.HasValue());
            const absl::Span<const bool> expected(lock->second,
                                                  inputs.local_mask.size());
            ASSERT_THAT(inputs.local_mask,
                        ::testing::ElementsAreArray(expected))
                << "ring " << ring << " slots " << num_slots << " window "
                << window << " drafts " << num_drafts << " position "
                << position;
          }
        }
      }
    }
  }
}

TEST(ParallelMtpMasksTest, GlobalOnlyGeometryTakesNoLocalMask) {
  const ParallelMtpGeometry geometry = {.slot_size = 3, .global_context = 6};
  Inputs inputs(geometry);

  ASSERT_THAT(Fill(geometry, {}, /*position=*/6, /*num_drafts=*/2, inputs),
              IsOk());

  EXPECT_THAT(inputs.input_pos, ElementsAre(6, 7, 0));
  EXPECT_EQ(inputs.MaskRow(0), "111111|110");
  EXPECT_EQ(inputs.MaskRow(1), "111111|110");
  EXPECT_EQ(inputs.MaskRow(2), "000000|000");

  ASSERT_THAT(Fill(geometry, kPrefillConvention, /*position=*/6,
                   /*num_drafts=*/3, inputs),
              IsOk());

  EXPECT_THAT(inputs.input_pos, ElementsAre(6, 7, 8));
  EXPECT_EQ(inputs.MaskRow(0), "111111|100");
  EXPECT_EQ(inputs.MaskRow(1), "111111|110");
  EXPECT_EQ(inputs.MaskRow(2), "111111|111");
}

TEST(ParallelMtpMasksTest, AnchoredSlotsSeeAllDraftedSlotsWhateverTheWindow) {
  ParallelMtpGeometry geometry = kGolden;
  geometry.sliding_window = 1;
  Inputs inputs(geometry);

  ASSERT_THAT(Fill(geometry, {}, /*position=*/10, /*num_drafts=*/4, inputs),
              IsOk());

  // A window of slot 0 alone holds no processed position.
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(inputs.LocalRow(i), "00000000|1111") << "slot " << i;
    EXPECT_EQ(inputs.MaskRow(i), "111111111100|1111") << "slot " << i;
  }
}

// The other values of the convention, each with the other fields of the
// prefill convention, against the golden vector.

TEST(ParallelMtpMasksTest, AQuerySlotAttendsToNoMoreThanItsWindowOfSlots) {
  ParallelMtpGeometry geometry = kGolden;
  geometry.sliding_window = 2;
  Inputs inputs(geometry);

  ASSERT_THAT(Fill(geometry, kPrefillConvention, /*position=*/1,
                   /*num_drafts=*/4, inputs),
              IsOk());

  // Only position 0 is processed, in ring slot 0.
  EXPECT_EQ(inputs.LocalRow(0), "10000000|1000");
  EXPECT_EQ(inputs.LocalRow(1), "00000000|1100");
  EXPECT_EQ(inputs.LocalRow(2), "00000000|0110");
  EXPECT_EQ(inputs.LocalRow(3), "00000000|0011");
  // The global mask has no window.
  EXPECT_EQ(inputs.MaskRow(3), "100000000000|1111");
}

TEST(ParallelMtpMasksTest, BidirectionalSlotsSeeAllDraftedSlots) {
  Inputs inputs(kGolden);

  ASSERT_THAT(Fill(kGolden,
                   {.draft_visibility = DraftVisibility::kBidirectional,
                    .local_window = LocalWindow::kQueryRelative},
                   /*position=*/10, /*num_drafts=*/3, inputs),
              IsOk());

  EXPECT_THAT(inputs.input_pos, ElementsAre(10, 11, 12, 0));
  EXPECT_EQ(inputs.MaskRow(0), "111111111100|1110");
  EXPECT_EQ(inputs.MaskRow(2), "111111111100|1110");
  EXPECT_EQ(inputs.MaskRow(3), "000000000000|0000");
  EXPECT_EQ(inputs.LocalRow(0), "11000000|1110");
  EXPECT_EQ(inputs.LocalRow(2), "00000000|1110");
}

TEST(ParallelMtpMasksTest, BidirectionalSlotsStayInTheQueryWindow) {
  ParallelMtpGeometry geometry = kGolden;
  geometry.sliding_window = 2;
  Inputs inputs(geometry);

  ASSERT_THAT(Fill(geometry,
                   {.draft_visibility = DraftVisibility::kBidirectional,
                    .local_window = LocalWindow::kQueryRelative},
                   /*position=*/10, /*num_drafts=*/4, inputs),
              IsOk());

  EXPECT_EQ(inputs.LocalRow(0), "01000000|1100");
  EXPECT_EQ(inputs.LocalRow(1), "00000000|1110");
  EXPECT_EQ(inputs.LocalRow(3), "00000000|0011");
  EXPECT_EQ(inputs.MaskRow(0), "111111111100|1111");
}

TEST(ParallelMtpMasksTest, SelfOnlySlotsSeeNoOtherSlot) {
  Inputs inputs(kGolden);

  ASSERT_THAT(Fill(kGolden,
                   {.draft_visibility = DraftVisibility::kSelfOnly,
                    .local_window = LocalWindow::kQueryRelative},
                   /*position=*/10, /*num_drafts=*/3, inputs),
              IsOk());

  EXPECT_EQ(inputs.MaskRow(1), "111111111100|0100");
  EXPECT_EQ(inputs.MaskRow(2), "111111111100|0010");
  EXPECT_EQ(inputs.LocalRow(1), "01000000|0100");
  EXPECT_EQ(inputs.LocalRow(2), "00000000|0010");
}

TEST(ParallelMtpMasksTest, AnchorRelativeWindowIsThatOfSlotZero) {
  Inputs inputs(kGolden);

  ASSERT_THAT(Fill(kGolden,
                   {.draft_visibility = DraftVisibility::kCausal,
                    .local_window = LocalWindow::kAnchorRelative},
                   /*position=*/10, /*num_drafts=*/4, inputs),
              IsOk());

  // Every slot sees the context of slot 0, and all the slots before it.
  EXPECT_EQ(inputs.LocalRow(0), "11000000|1000");
  EXPECT_EQ(inputs.LocalRow(1), "11000000|1100");
  EXPECT_EQ(inputs.LocalRow(3), "11000000|1111");
  // The global mask has no window.
  EXPECT_EQ(inputs.MaskRow(3), "111111111100|1111");
}

TEST(ParallelMtpMasksTest, PositionOffsetMovesTheSlotsAndTheirWindows) {
  Inputs inputs(kGolden);
  ParallelMtpMaskConvention convention = kPrefillConvention;
  convention.position_offset = -1;

  ASSERT_THAT(
      Fill(kGolden, convention, /*position=*/10, /*num_drafts=*/3, inputs),
      IsOk());

  EXPECT_THAT(inputs.input_pos, ElementsAre(9, 10, 11, 0));
  // What the cache holds does not move: the positions before 10.
  EXPECT_EQ(inputs.MaskRow(0), "111111111100|1000");
  // The windows end one position earlier: 9 sees 7, 8, 9 of the context.
  EXPECT_EQ(inputs.LocalRow(0), "11000001|1000");
  EXPECT_EQ(inputs.LocalRow(1), "11000000|1100");
  EXPECT_EQ(inputs.LocalRow(2), "01000000|1110");

  // The window of slot 0 moves with it, for every slot.
  ASSERT_THAT(Fill(kGolden, {.position_offset = -1}, /*position=*/10,
                   /*num_drafts=*/3, inputs),
              IsOk());

  EXPECT_THAT(inputs.input_pos, ElementsAre(9, 10, 11, 0));
  EXPECT_EQ(inputs.LocalRow(0), "11000001|1110");
  EXPECT_EQ(inputs.LocalRow(2), "11000001|1110");
}

TEST(ParallelMtpMasksTest, FilledUnusedSlotsAreFilledLikeDraftedOnes) {
  Inputs inputs(kGolden);
  ParallelMtpMaskConvention convention = kPrefillConvention;
  convention.unused_slots = UnusedSlots::kFilled;

  ASSERT_THAT(
      Fill(kGolden, convention, /*position=*/10, /*num_drafts=*/2, inputs),
      IsOk());

  EXPECT_THAT(inputs.input_pos, ElementsAre(10, 11, 12, 13));
  EXPECT_EQ(inputs.MaskRow(3), "111111111100|1111");
  EXPECT_EQ(inputs.LocalRow(2), "00000000|1110");
  EXPECT_EQ(inputs.LocalRow(3), "00000000|0111");

  // With the default convention otherwise, all the slots see each other.
  ASSERT_THAT(Fill(kGolden, {.unused_slots = UnusedSlots::kFilled},
                   /*position=*/10, /*num_drafts=*/2, inputs),
              IsOk());

  EXPECT_THAT(inputs.input_pos, ElementsAre(10, 11, 12, 13));
  EXPECT_EQ(inputs.MaskRow(0), "111111111100|1111");
  EXPECT_EQ(inputs.LocalRow(3), "11000000|1111");
}

// T-M4: every convention fills what an independent implementation fills,
// which walks the positions that the base model's caches hold.
TEST(ParallelMtpMasksTest, TM4EveryConventionEqualsTheReferenceMasks) {
  std::vector<ParallelMtpMaskConvention> conventions;
  for (const DraftVisibility draft_visibility :
       {DraftVisibility::kCausal, DraftVisibility::kBidirectional,
        DraftVisibility::kSelfOnly}) {
    for (const LocalWindow local_window :
         {LocalWindow::kQueryRelative, LocalWindow::kAnchorRelative}) {
      for (const int position_offset : {0, -1, 1, -2}) {
        for (const UnusedSlots unused_slots :
             {UnusedSlots::kMasked, UnusedSlots::kFilled}) {
          conventions.push_back({.draft_visibility = draft_visibility,
                                 .local_window = local_window,
                                 .position_offset = position_offset,
                                 .unused_slots = unused_slots});
        }
      }
    }
  }
  // Rings with and without the slack of a verify pass, windows of one
  // position and of the whole ring, and a geometry without a ring.
  std::vector<ParallelMtpGeometry> geometries;
  for (const int num_slots : {1, 2, 4}) {
    geometries.push_back({.slot_size = num_slots, .global_context = 9});
    for (const int ring : {1, 3, 5}) {
      for (const int window : {1, 2, ring}) {
        geometries.push_back({.slot_size = num_slots,
                              .global_context = 3 * ring + 2,
                              .local_ring = ring,
                              .sliding_window = window});
      }
    }
  }
  int num_compared = 0;
  for (const ParallelMtpGeometry& geometry : geometries) {
    Inputs inputs(geometry);
    for (const ParallelMtpMaskConvention& convention : conventions) {
      // From the first position to the last one of the context, which covers
      // every ring offset several times.
      for (int position = 1; position <= geometry.global_context; ++position) {
        for (int num_drafts = 1; num_drafts <= geometry.slot_size;
             ++num_drafts) {
          ASSERT_THAT(Fill(geometry, convention, position, num_drafts, inputs),
                      IsOk());
          const ReferenceParallelMtpMaskData reference =
              ReferenceParallelMtpMasks(geometry, convention, position,
                                        num_drafts);
          const std::string where = absl::StrCat(
              FormatParallelMtpMaskConvention(convention), " slots ",
              geometry.slot_size, " ring ", geometry.local_ring, " window ",
              geometry.sliding_window, " position ", position, " drafts ",
              num_drafts);
          ASSERT_THAT(inputs.input_pos,
                      ::testing::ElementsAreArray(reference.input_pos))
              << where;
          ASSERT_THAT(inputs.mask, ::testing::ElementsAreArray(reference.mask))
              << where;
          ASSERT_THAT(inputs.local_mask,
                      ::testing::ElementsAreArray(reference.local_mask))
              << where;
          ++num_compared;
        }
      }
    }
  }
  EXPECT_GT(num_compared, 10000);
}

// T-M5: invalid arguments, which leave the inputs as they were.
TEST(ParallelMtpMasksTest, TM5InvalidArguments) {
  struct Case {
    std::string name;
    ParallelMtpGeometry geometry = kGolden;
    ParallelMtpMaskConvention convention;
    int position = 10;
    int num_drafts = 3;
    // The sizes of the spans, relative to the right ones.
    int extra_input_pos = 0;
    int extra_mask = 0;
    int extra_local_mask = 0;
  };
  const std::vector<Case> cases = {
      {.name = "position 0", .position = 0},
      {.name = "negative position", .position = -3},
      {.name = "position after the context", .position = 13},
      {.name = "no draft token", .num_drafts = 0},
      {.name = "more draft tokens than slots", .num_drafts = 5},
      {.name = "no slot", .geometry = {.slot_size = 0, .global_context = 12}},
      {.name = "no global context",
       .geometry = {.slot_size = 4, .global_context = 0}},
      {.name = "negative ring",
       .geometry = {.slot_size = 4, .global_context = 12, .local_ring = -8}},
      {.name = "negative window",
       .geometry = {.slot_size = 4,
                    .global_context = 12,
                    .local_ring = 8,
                    .sliding_window = -1}},
      {.name = "short input_pos", .extra_input_pos = -1},
      {.name = "long input_pos", .extra_input_pos = 1},
      {.name = "short mask", .extra_mask = -1},
      {.name = "long mask", .extra_mask = 1},
      {.name = "short local mask", .extra_local_mask = -1},
      {.name = "long local mask", .extra_local_mask = 1},
      {.name = "position offset out of range",
       .convention = {.position_offset = 2147483647}},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    Inputs inputs(kGolden);
    const absl::Status status = FillParallelMtpInputs(
        test_case.geometry, test_case.convention, test_case.position,
        test_case.num_drafts,
        absl::MakeSpan(inputs.input_pos.data(),
                       inputs.input_pos.size() + test_case.extra_input_pos),
        absl::MakeSpan(inputs.mask.data(),
                       inputs.mask.size() + test_case.extra_mask),
        absl::MakeSpan(inputs.local_mask.data(),
                       inputs.local_mask.size() + test_case.extra_local_mask));

    EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(inputs.input_pos, ::testing::Each(-1));
    EXPECT_THAT(inputs.mask, ::testing::Each(true));
    EXPECT_THAT(inputs.local_mask, ::testing::Each(true));
  }
}

TEST(ParallelMtpMasksTest, TM5ALocalMaskWithoutALocalRingIsInvalid) {
  const ParallelMtpGeometry geometry = {.slot_size = 4, .global_context = 12};
  Inputs inputs(kGolden);

  EXPECT_THAT(Fill(geometry, {}, /*position=*/10, /*num_drafts=*/3, inputs),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ParallelMtpMasksTest, TM5TakesTheLastPositionOfTheContext) {
  Inputs inputs(kGolden);

  EXPECT_THAT(Fill(kGolden, {}, /*position=*/12, /*num_drafts=*/1, inputs),
              IsOk());

  EXPECT_THAT(inputs.input_pos, ElementsAre(12, 0, 0, 0));
  EXPECT_EQ(inputs.MaskRow(0), "111111111111|1000");
}

// T-M6: the number of draft steps.
TEST(ParallelMtpMasksTest, TM6ResolveDraftSteps) {
  // No request: as many as the verify pass and the drafter take.
  EXPECT_THAT(ResolveDraftSteps(std::nullopt, /*verify_width=*/5,
                                /*slot_size=*/6),
              IsOkAndHolds(4));
  EXPECT_THAT(ResolveDraftSteps(std::nullopt, 5, 3), IsOkAndHolds(3));
  EXPECT_THAT(ResolveDraftSteps(std::nullopt, 4, 3), IsOkAndHolds(3));
  EXPECT_THAT(ResolveDraftSteps(std::nullopt, 2, 8), IsOkAndHolds(1));
  // A request up to that many.
  EXPECT_THAT(ResolveDraftSteps(1, 5, 6), IsOkAndHolds(1));
  EXPECT_THAT(ResolveDraftSteps(3, 5, 6), IsOkAndHolds(3));
  EXPECT_THAT(ResolveDraftSteps(4, 5, 6), IsOkAndHolds(4));
  EXPECT_THAT(ResolveDraftSteps(3, 5, 3), IsOkAndHolds(3));
  // A request for more is refused, not clamped, with the maximum.
  EXPECT_THAT(
      ResolveDraftSteps(5, 5, 6),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("at most 4")));
  EXPECT_THAT(
      ResolveDraftSteps(4, 5, 3),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("at most 3")));
  EXPECT_THAT(ResolveDraftSteps(0, 5, 6),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveDraftSteps(-1, 5, 6),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // A verify pass of the pending token alone verifies no draft token.
  EXPECT_THAT(ResolveDraftSteps(std::nullopt, 1, 6),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(ResolveDraftSteps(1, 1, 6),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(ResolveDraftSteps(std::nullopt, 5, 0),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

// T-M7: the rounds that the ring wrap guard turns into plain steps.
TEST(ParallelMtpMasksTest, TM7MaxParallelMtpDraftsAtEveryRingOffset) {
  constexpr int kRing = 8;
  constexpr int kVerifyWidth = 4;
  constexpr int kDrafts = 3;
  for (int position = 0; position < 4 * kRing; ++position) {
    SCOPED_TRACE(position);
    // A pass of 4 rows that starts in the ring slots 5, 6 or 7 runs over the
    // end of the ring.
    const int ring_slot = position % kRing;
    const int guarded = ring_slot > kRing - kVerifyWidth ? 0 : kDrafts;
    EXPECT_EQ(MaxParallelMtpDraftsAt(position, kDrafts, kVerifyWidth, kRing,
                                     /*ring_wrap_guard=*/true),
              guarded);
    EXPECT_EQ(MaxParallelMtpDraftsAt(position, kDrafts, kVerifyWidth, kRing,
                                     /*ring_wrap_guard=*/false),
              kDrafts);
    // Without a local ring, nothing wraps.
    EXPECT_EQ(MaxParallelMtpDraftsAt(position, kDrafts, kVerifyWidth,
                                     /*local_ring=*/0,
                                     /*ring_wrap_guard=*/true),
              kDrafts);
  }
}

TEST(ParallelMtpMasksTest, TM7APassThatFillsTheRingToItsEndIsNotGuarded) {
  EXPECT_EQ(MaxParallelMtpDraftsAt(/*position=*/4, /*num_drafts=*/3,
                                   /*verify_width=*/4, /*local_ring=*/8,
                                   /*ring_wrap_guard=*/true),
            3);
  EXPECT_EQ(MaxParallelMtpDraftsAt(/*position=*/5, /*num_drafts=*/3,
                                   /*verify_width=*/4, /*local_ring=*/8,
                                   /*ring_wrap_guard=*/true),
            0);
}

// T-M8: the convention parser.
TEST(ParallelMtpMasksTest, TM8ParsesEverySettingInAnyOrder) {
  EXPECT_THAT(ParseParallelMtpMaskConvention(""),
              IsOkAndHolds(Eq(ParallelMtpMaskConvention())));
  EXPECT_THAT(ParseParallelMtpMaskConvention("  "),
              IsOkAndHolds(Eq(ParallelMtpMaskConvention())));
  EXPECT_THAT(ParseParallelMtpMaskConvention(
                  "draft=bidirectional,window=anchor,pos=0,unused=masked"),
              IsOkAndHolds(Eq(ParallelMtpMaskConvention())));
  EXPECT_THAT(ParseParallelMtpMaskConvention(
                  "draft=causal,window=query,pos=0,unused=masked"),
              IsOkAndHolds(Eq(kPrefillConvention)));
  // A setting replaces its field of the default convention.
  EXPECT_THAT(ParseParallelMtpMaskConvention("draft=causal"),
              IsOkAndHolds(Eq(ParallelMtpMaskConvention{
                  .draft_visibility = DraftVisibility::kCausal,
                  .local_window = LocalWindow::kAnchorRelative})));
  EXPECT_THAT(ParseParallelMtpMaskConvention("window=query"),
              IsOkAndHolds(Eq(ParallelMtpMaskConvention{
                  .draft_visibility = DraftVisibility::kBidirectional,
                  .local_window = LocalWindow::kQueryRelative})));
  EXPECT_THAT(ParseParallelMtpMaskConvention("draft=bidirectional"),
              IsOkAndHolds(Eq(ParallelMtpMaskConvention{
                  .draft_visibility = DraftVisibility::kBidirectional})));
  EXPECT_THAT(ParseParallelMtpMaskConvention("draft=self"),
              IsOkAndHolds(Eq(ParallelMtpMaskConvention{
                  .draft_visibility = DraftVisibility::kSelfOnly})));
  EXPECT_THAT(ParseParallelMtpMaskConvention("window=anchor"),
              IsOkAndHolds(Eq(ParallelMtpMaskConvention{
                  .local_window = LocalWindow::kAnchorRelative})));
  EXPECT_THAT(
      ParseParallelMtpMaskConvention("pos=-1"),
      IsOkAndHolds(Eq(ParallelMtpMaskConvention{.position_offset = -1})));
  EXPECT_THAT(ParseParallelMtpMaskConvention("unused=filled"),
              IsOkAndHolds(Eq(ParallelMtpMaskConvention{
                  .unused_slots = UnusedSlots::kFilled})));
  EXPECT_THAT(ParseParallelMtpMaskConvention(
                  " unused=filled, pos = 2 ,window=anchor,draft=self"),
              IsOkAndHolds(Eq(ParallelMtpMaskConvention{
                  .draft_visibility = DraftVisibility::kSelfOnly,
                  .local_window = LocalWindow::kAnchorRelative,
                  .position_offset = 2,
                  .unused_slots = UnusedSlots::kFilled})));
}

TEST(ParallelMtpMasksTest, TM8RejectsWhatItDoesNotKnow) {
  for (const std::string text :
       {"mask=causal", "draft=", "draft=acausal", "window=slot", "pos=one",
        "pos=1.5", "unused=zero", "draft", "draft=causal,", ",",
        "draft=causal;pos=1", "draft=causal,draft=causal",
        "pos=1,window=anchor,pos=2", "DRAFT=causal"}) {
    EXPECT_THAT(ParseParallelMtpMaskConvention(text),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << "'" << text << "'";
  }
}

TEST(ParallelMtpMasksTest, TM8FormatsWhatItParses) {
  EXPECT_EQ(FormatParallelMtpMaskConvention({}),
            "draft=bidirectional,window=anchor,pos=0,unused=masked");
  EXPECT_EQ(FormatParallelMtpMaskConvention(kPrefillConvention),
            "draft=causal,window=query,pos=0,unused=masked");
  for (const std::string text :
       {"draft=bidirectional,window=anchor,pos=-1,unused=filled",
        "draft=self,window=query,pos=3,unused=masked"}) {
    const absl::StatusOr<ParallelMtpMaskConvention> convention =
        ParseParallelMtpMaskConvention(text);
    ASSERT_THAT(convention, IsOk());
    EXPECT_EQ(FormatParallelMtpMaskConvention(*convention), text);
  }
}

}  // namespace
}  // namespace litert::lm::nvidia
