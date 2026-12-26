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

#include "runtime/executor/nvidia/parallel_mtp/top_k_candidates.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/vendors/nvidia/dispatch/topk_candidates_c_api.h"  // from @litert
#include "runtime/util/convert_tensor_buffer.h"

namespace litert::lm::nvidia {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;

using Path = TopKCandidateSelector::Path;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

// The candidates that `HostTopK()` selects from a row.
struct Candidates {
  std::vector<int32_t> ids;
  std::vector<float> values;
  int num_finite = 0;
};

Candidates SelectOnHost(const std::vector<float>& row, int k) {
  Candidates candidates = {.ids = std::vector<int32_t>(k, -7),
                           .values = std::vector<float>(k, -7.0f)};
  candidates.num_finite = HostTopK(row, k, absl::MakeSpan(candidates.ids),
                                   absl::MakeSpan(candidates.values));
  return candidates;
}

TEST(HostTopKTest, OrdersByValueThenByIndex) {
  const Candidates candidates =
      SelectOnHost({1.0f, 5.0f, 3.0f, 5.0f, 2.0f, 3.0f}, /*k=*/4);

  EXPECT_THAT(candidates.ids, ElementsAre(1, 3, 2, 5));
  EXPECT_THAT(candidates.values, ElementsAre(5.0f, 5.0f, 3.0f, 3.0f));
  EXPECT_EQ(candidates.num_finite, 4);
}

TEST(HostTopKTest, TiesAtTheLastCandidateKeepTheLowestIndices) {
  const Candidates candidates =
      SelectOnHost({2.0f, 9.0f, 2.0f, 2.0f, 2.0f}, /*k=*/3);

  EXPECT_THAT(candidates.ids, ElementsAre(1, 0, 2));
  EXPECT_THAT(candidates.values, ElementsAre(9.0f, 2.0f, 2.0f));
}

TEST(HostTopKTest, SelectsTheWholeRowInOrder) {
  const Candidates candidates =
      SelectOnHost({0.5f, -1.0f, 4.0f, 0.5f}, /*k=*/4);

  EXPECT_THAT(candidates.ids, ElementsAre(2, 0, 3, 1));
  EXPECT_THAT(candidates.values, ElementsAre(4.0f, 0.5f, 0.5f, -1.0f));
  EXPECT_EQ(candidates.num_finite, 4);
}

TEST(HostTopKTest, AnAllEqualRowGivesItsFirstIndices) {
  const Candidates candidates =
      SelectOnHost(std::vector<float>(9, 1.25f), /*k=*/3);

  EXPECT_THAT(candidates.ids, ElementsAre(0, 1, 2));
  EXPECT_THAT(candidates.values, ElementsAre(1.25f, 1.25f, 1.25f));
}

TEST(HostTopKTest, SelectsTheSingleLargestValue) {
  const Candidates candidates = SelectOnHost({1.0f, 3.0f, 3.0f}, /*k=*/1);

  EXPECT_THAT(candidates.ids, ElementsAre(1));
  EXPECT_THAT(candidates.values, ElementsAre(3.0f));
}

TEST(HostTopKTest, NeverSelectsANaN) {
  const Candidates candidates =
      SelectOnHost({kNan, 1.0f, kNan, 2.0f, 0.0f}, /*k=*/2);

  EXPECT_THAT(candidates.ids, ElementsAre(3, 1));
  EXPECT_THAT(candidates.values, ElementsAre(2.0f, 1.0f));
  EXPECT_EQ(candidates.num_finite, 2);
}

TEST(HostTopKTest, PadsWhenNaNsLeaveTooFewValues) {
  const Candidates candidates = SelectOnHost({kNan, 1.0f, kNan, 2.0f}, /*k=*/4);

  EXPECT_THAT(candidates.ids, ElementsAre(3, 1, -1, -1));
  EXPECT_THAT(candidates.values, ElementsAre(2.0f, 1.0f, -kInf, -kInf));
  EXPECT_EQ(candidates.num_finite, 2);
}

TEST(HostTopKTest, SelectsNothingFromARowOfNaNs) {
  const Candidates candidates = SelectOnHost({kNan, kNan, kNan}, /*k=*/2);

  EXPECT_THAT(candidates.ids, ElementsAre(-1, -1));
  EXPECT_EQ(candidates.num_finite, 0);
}

TEST(HostTopKTest, OrdersInfiniteValuesAndDoesNotCountThem) {
  // What a constraint's mask leaves of a row: only two tokens are allowed.
  const Candidates masked =
      SelectOnHost({-kInf, 1.0f, -kInf, 2.0f, -kInf}, /*k=*/4);

  EXPECT_THAT(masked.ids, ElementsAre(3, 1, 0, 2));
  EXPECT_THAT(masked.values, ElementsAre(2.0f, 1.0f, -kInf, -kInf));
  EXPECT_EQ(masked.num_finite, 2);

  const Candidates overflowed = SelectOnHost({1.0f, kInf, 2.0f}, /*k=*/2);

  EXPECT_THAT(overflowed.ids, ElementsAre(1, 2));
  EXPECT_EQ(overflowed.num_finite, 1);
}

TEST(HostTopKTest, SelectsNothingIntoTooFewSlots) {
  const std::vector<float> row = {1.0f, 2.0f, 3.0f};
  std::vector<int32_t> ids(2, -7);
  std::vector<float> values(2, -7.0f);

  EXPECT_EQ(HostTopK(row, /*k=*/3, absl::MakeSpan(ids), absl::MakeSpan(values)),
            0);
  EXPECT_EQ(HostTopK(row, /*k=*/0, absl::MakeSpan(ids), absl::MakeSpan(values)),
            0);

  EXPECT_THAT(ids, ElementsAre(-7, -7));
  EXPECT_THAT(values, ElementsAre(-7.0f, -7.0f));
}

int Keep(std::vector<int32_t>& ids, std::vector<float>& values) {
  return KeepFiniteCandidates(absl::MakeSpan(ids), absl::MakeSpan(values));
}

TEST(KeepFiniteCandidatesTest, LeavesFiniteCandidatesAsTheyAre) {
  std::vector<int32_t> ids = {4, 2, 9};
  std::vector<float> values = {3.0f, 2.0f, -1.0f};

  EXPECT_EQ(Keep(ids, values), 3);

  EXPECT_THAT(ids, ElementsAre(4, 2, 9));
  EXPECT_THAT(values, ElementsAre(3.0f, 2.0f, -1.0f));
}

TEST(KeepFiniteCandidatesTest, RepeatsTheFirstCandidateInPlaceOfMaskedOnes) {
  std::vector<int32_t> ids = {4, 2, 9, 1};
  std::vector<float> values = {3.0f, 2.0f, -kInf, -kInf};

  EXPECT_EQ(Keep(ids, values), 2);

  EXPECT_THAT(ids, ElementsAre(4, 2, 4, 4));
  EXPECT_THAT(values, ElementsAre(3.0f, 2.0f, 3.0f, 3.0f));
}

TEST(KeepFiniteCandidatesTest, MovesFiniteCandidatesToTheFront) {
  std::vector<int32_t> ids = {7, 4, -1, 2};
  std::vector<float> values = {kInf, 3.0f, kNan, 2.0f};

  EXPECT_EQ(Keep(ids, values), 2);

  EXPECT_THAT(ids, ElementsAre(4, 2, 4, 4));
  EXPECT_THAT(values, ElementsAre(3.0f, 2.0f, 3.0f, 3.0f));
}

TEST(KeepFiniteCandidatesTest, LeavesCandidatesWithoutAFiniteOne) {
  std::vector<int32_t> ids = {7, 4};
  std::vector<float> values = {-kInf, -kInf};

  EXPECT_EQ(Keep(ids, values), 0);

  EXPECT_THAT(ids, ElementsAre(7, 4));
}

// A stand-in for the candidate selection of NVIDIA's dispatch library, with
// the library's functions. It selects from `logits`, which a test sets to the
// contents of the buffer that it hands to the selection, by sorting each row.
struct FakeDevice {
  int32_t max_k = 1024;
  LiteRtStatus create_status = kLiteRtStatusOk;
  LiteRtStatus select_status = kLiteRtStatusOk;
  std::vector<float> logits;
  // The rows that the selection flags as holding a NaN.
  std::vector<int> nan_rows;

  int num_created = 0;
  int num_destroyed = 0;
  int num_selections = 0;
};

FakeDevice* fake_device = nullptr;

int32_t FakeMaxK() { return fake_device->max_k; }

LiteRtStatus FakeCreate(LiteRtDispatchNvidiaTopKCandidates* selector) {
  if (fake_device->create_status != kLiteRtStatusOk) {
    return fake_device->create_status;
  }
  ++fake_device->num_created;
  *selector = fake_device;
  return kLiteRtStatusOk;
}

void FakeDestroy(LiteRtDispatchNvidiaTopKCandidates selector) {
  EXPECT_EQ(selector, fake_device);
  ++fake_device->num_destroyed;
}

LiteRtStatus FakeSelect(LiteRtDispatchNvidiaTopKCandidates selector,
                        LiteRtTensorBuffer logits, size_t rows,
                        size_t vocab_size, int32_t k, int32_t* ids,
                        float* values, int32_t* row_flags) {
  EXPECT_EQ(selector, fake_device);
  ++fake_device->num_selections;
  if (fake_device->select_status != kLiteRtStatusOk) {
    return fake_device->select_status;
  }
  EXPECT_EQ(fake_device->logits.size(), rows * vocab_size);
  for (size_t row = 0; row < rows; ++row) {
    if (std::find(fake_device->nan_rows.begin(), fake_device->nan_rows.end(),
                  static_cast<int>(row)) != fake_device->nan_rows.end()) {
      // The candidates of a row with a NaN are unspecified.
      row_flags[row] = LITERT_DISPATCH_NVIDIA_TOPK_CANDIDATES_NAN;
      std::fill_n(ids + row * k, k, -99);
      continue;
    }
    const float* row_logits = fake_device->logits.data() + row * vocab_size;
    std::vector<int32_t> order(vocab_size);
    std::iota(order.begin(), order.end(), 0);
    absl::c_stable_sort(order, [&](int32_t a, int32_t b) {
      return row_logits[a] > row_logits[b];
    });
    for (int32_t i = 0; i < k; ++i) {
      ids[row * k + i] = order[i];
      values[row * k + i] = row_logits[order[i]];
    }
    row_flags[row] = 0;
  }
  return kLiteRtStatusOk;
}

constexpr NvidiaTopKCandidates::Api kFakeApi = {.max_k = FakeMaxK,
                                                .create = FakeCreate,
                                                .destroy = FakeDestroy,
                                                .select = FakeSelect};

class TopKCandidateSelectorTest : public ::testing::Test {
 protected:
  static constexpr int kRows = 3;
  static constexpr int kVocabSize = 6;
  static constexpr int kK = 3;

  void SetUp() override { fake_device = &device_; }
  void TearDown() override { fake_device = nullptr; }

  // A host buffer [1, kRows, kVocabSize] of `logits`, which the fake device
  // gets too.
  TensorBuffer MakeLogits(const std::vector<float>& logits) {
    device_.logits = logits;
    auto buffer = CopyToTensorBuffer<float>(absl::MakeConstSpan(logits),
                                            {1, kRows, kVocabSize});
    EXPECT_TRUE(buffer.HasValue());
    return std::move(*buffer);
  }

  std::unique_ptr<NvidiaTopKCandidates> MakeDevice() {
    auto device = NvidiaTopKCandidates::Create(kFakeApi);
    EXPECT_THAT(device, IsOk());
    return device.ok() ? std::move(*device) : nullptr;
  }

  // Rows without ties among their three largest logits.
  const std::vector<float> logits_ = {
      0.0f, 5.0f, 1.0f, 4.0f, 2.0f,  3.0f,   // 1, 3, 5
      9.0f, 8.0f, 7.0f, 6.0f, 5.0f,  4.0f,   // 0, 1, 2
      1.0f, 1.0f, 2.0f, 2.0f, -3.0f, 6.0f};  // 5, 2, 3

  FakeDevice device_;
};

TEST_F(TopKCandidateSelectorTest, SelectsOnTheHostWithoutADevice) {
  TensorBuffer logits = MakeLogits(logits_);
  TopKCandidateSelector selector(/*device=*/nullptr, kRows, kVocabSize, kK);

  EXPECT_FALSE(selector.uses_device());
  EXPECT_THAT(selector.Select(logits, /*needed_rows=*/kRows),
              IsOkAndHolds(Path::kHost));

  EXPECT_THAT(selector.ids(0), ElementsAre(1, 3, 5));
  EXPECT_THAT(selector.values(0), ElementsAre(5.0f, 4.0f, 3.0f));
  EXPECT_THAT(selector.ids(1), ElementsAre(0, 1, 2));
  EXPECT_THAT(selector.ids(2), ElementsAre(5, 2, 3));
  EXPECT_THAT(selector.values(2), ElementsAre(6.0f, 2.0f, 2.0f));
  EXPECT_EQ(device_.num_selections, 0);
}

TEST_F(TopKCandidateSelectorTest, SelectsOnTheDeviceThatTakesTheLogits) {
  TensorBuffer logits = MakeLogits(logits_);
  TopKCandidateSelector selector(MakeDevice(), kRows, kVocabSize, kK);

  EXPECT_TRUE(selector.uses_device());
  EXPECT_THAT(selector.Select(logits, /*needed_rows=*/kRows),
              IsOkAndHolds(Path::kDevice));
  EXPECT_THAT(selector.Select(logits, /*needed_rows=*/kRows),
              IsOkAndHolds(Path::kDevice));

  EXPECT_EQ(device_.num_selections, 2);
  EXPECT_THAT(selector.ids(0), ElementsAre(1, 3, 5));
  EXPECT_THAT(selector.values(0), ElementsAre(5.0f, 4.0f, 3.0f));
  EXPECT_THAT(selector.ids(2), ElementsAre(5, 2, 3));
}

TEST_F(TopKCandidateSelectorTest, TheHostSelectsWhatTheDeviceSelects) {
  // Rows with ties, with equal values, with a masked token.
  const std::vector<float> logits = {2.0f, 2.0f,  2.0f, 2.0f, 2.0f, 2.0f,  //
                                     1.0f, 7.0f,  7.0f, 0.0f, 7.0f, 7.0f,  //
                                     0.5f, -kInf, 0.5f, 3.0f, 0.5f, -1.0f};
  TensorBuffer buffer = MakeLogits(logits);
  TopKCandidateSelector on_device(MakeDevice(), kRows, kVocabSize, kK);
  TopKCandidateSelector on_host(/*device=*/nullptr, kRows, kVocabSize, kK);

  ASSERT_THAT(on_device.Select(buffer, kRows), IsOkAndHolds(Path::kDevice));
  ASSERT_THAT(on_host.Select(buffer, kRows), IsOkAndHolds(Path::kHost));

  for (int row = 0; row < kRows; ++row) {
    EXPECT_THAT(on_host.ids(row), ElementsAreArray(on_device.ids(row)))
        << "row " << row;
    EXPECT_THAT(on_host.values(row), ElementsAreArray(on_device.values(row)))
        << "row " << row;
  }
  EXPECT_THAT(on_host.ids(1), ElementsAre(1, 2, 4));
}

TEST_F(TopKCandidateSelectorTest, StaysOnTheHostOnceTheDeviceDeclinesLogits) {
  TensorBuffer logits = MakeLogits(logits_);
  TopKCandidateSelector selector(MakeDevice(), kRows, kVocabSize, kK);
  device_.select_status = kLiteRtStatusErrorUnsupported;

  EXPECT_THAT(selector.Select(logits, kRows), IsOkAndHolds(Path::kHost));

  EXPECT_THAT(selector.ids(0), ElementsAre(1, 3, 5));
  EXPECT_FALSE(selector.uses_device());
  EXPECT_EQ(device_.num_selections, 1);
  EXPECT_EQ(device_.num_destroyed, 1);

  // Not asked again, even if it would take the logits now.
  device_.select_status = kLiteRtStatusOk;
  EXPECT_THAT(selector.Select(logits, kRows), IsOkAndHolds(Path::kHost));
  EXPECT_EQ(device_.num_selections, 1);
}

TEST_F(TopKCandidateSelectorTest, ANaNInANeededRowGoesToTheHostForTheRound) {
  std::vector<float> with_nan = logits_;
  with_nan[kVocabSize + 2] = kNan;
  TensorBuffer logits = MakeLogits(with_nan);
  TopKCandidateSelector selector(MakeDevice(), kRows, kVocabSize, kK);
  device_.nan_rows = {1};

  EXPECT_THAT(selector.Select(logits, /*needed_rows=*/2),
              IsOkAndHolds(Path::kHost));

  // The host skips the NaN.
  EXPECT_THAT(selector.ids(0), ElementsAre(1, 3, 5));
  EXPECT_THAT(selector.ids(1), ElementsAre(0, 1, 3));
  EXPECT_THAT(selector.values(1), ElementsAre(9.0f, 8.0f, 6.0f));
  // The next round asks the device again.
  EXPECT_TRUE(selector.uses_device());
  device_.nan_rows = {};
  device_.logits = logits_;
  EXPECT_THAT(selector.Select(logits, /*needed_rows=*/2),
              IsOkAndHolds(Path::kDevice));
  EXPECT_EQ(device_.num_selections, 2);
}

TEST_F(TopKCandidateSelectorTest, ANaNInAnUnusedRowIsIgnored) {
  TensorBuffer logits = MakeLogits(logits_);
  TopKCandidateSelector selector(MakeDevice(), kRows, kVocabSize, kK);
  device_.nan_rows = {2};

  EXPECT_THAT(selector.Select(logits, /*needed_rows=*/2),
              IsOkAndHolds(Path::kDevice));

  EXPECT_THAT(selector.ids(0), ElementsAre(1, 3, 5));
  EXPECT_THAT(selector.ids(1), ElementsAre(0, 1, 2));
  // The row becomes a needed one: the host selects.
  EXPECT_THAT(selector.Select(logits, /*needed_rows=*/3),
              IsOkAndHolds(Path::kHost));
  EXPECT_THAT(selector.ids(2), ElementsAre(5, 2, 3));
}

TEST_F(TopKCandidateSelectorTest, ADeviceFailureFailsTheSelection) {
  TensorBuffer logits = MakeLogits(logits_);
  TopKCandidateSelector selector(MakeDevice(), kRows, kVocabSize, kK);
  device_.select_status = kLiteRtStatusErrorRuntimeFailure;

  EXPECT_THAT(selector.Select(logits, kRows),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_TRUE(selector.uses_device());
}

TEST_F(TopKCandidateSelectorTest, DoesNotUseADeviceThatTakesFewerCandidates) {
  device_.max_k = kK - 1;
  TensorBuffer logits = MakeLogits(logits_);
  TopKCandidateSelector selector(MakeDevice(), kRows, kVocabSize, kK);

  EXPECT_FALSE(selector.uses_device());
  EXPECT_THAT(selector.Select(logits, kRows), IsOkAndHolds(Path::kHost));
  EXPECT_EQ(device_.num_selections, 0);
}

TEST_F(TopKCandidateSelectorTest, RejectsMoreRowsThanTheLogitsHave) {
  TensorBuffer logits = MakeLogits(logits_);
  TopKCandidateSelector selector(/*device=*/nullptr, kRows, kVocabSize, kK);

  EXPECT_THAT(selector.Select(logits, /*needed_rows=*/kRows + 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(selector.Select(logits, /*needed_rows=*/-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(selector.Select(logits, /*needed_rows=*/0),
              IsOkAndHolds(Path::kHost));
}

TEST_F(TopKCandidateSelectorTest, TheHostRejectsLogitsOfAnotherShape) {
  TensorBuffer logits = MakeLogits(logits_);
  TopKCandidateSelector selector(/*device=*/nullptr, kRows + 1, kVocabSize, kK);

  EXPECT_THAT(selector.Select(logits, /*needed_rows=*/1),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(TopKCandidateSelectorTest, TheDeviceSelectorChecksItsArguments) {
  TensorBuffer logits = MakeLogits(logits_);
  std::unique_ptr<NvidiaTopKCandidates> device = MakeDevice();
  ASSERT_NE(device, nullptr);
  std::vector<int32_t> ids_storage(kRows * kK);
  std::vector<float> values_storage(kRows * kK);
  std::vector<int32_t> flags_storage(kRows);
  const absl::Span<int32_t> ids = absl::MakeSpan(ids_storage);
  const absl::Span<float> values = absl::MakeSpan(values_storage);
  const absl::Span<int32_t> flags = absl::MakeSpan(flags_storage);

  EXPECT_EQ(device->max_k(), 1024);
  EXPECT_THAT(device->Select(logits, kRows, kVocabSize, kK, ids, values, flags),
              IsOkAndHolds(true));
  EXPECT_THAT(
      device->Select(logits, kRows, kVocabSize, /*k=*/0, ids, values, flags),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(device->Select(logits, kRows, kVocabSize, /*k=*/kVocabSize + 1,
                             ids, values, flags),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(device->Select(logits, kRows, kVocabSize, kK, ids.first(kK),
                             values, flags),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(device->Select(logits, kRows, kVocabSize, kK, ids, values,
                             flags.first(1)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(device_.num_selections, 1);
}

TEST_F(TopKCandidateSelectorTest, TheDeviceSelectorOwnsItsSelector) {
  {
    std::unique_ptr<NvidiaTopKCandidates> device = MakeDevice();
    EXPECT_EQ(device_.num_created, 1);
    EXPECT_EQ(device_.num_destroyed, 0);
  }
  EXPECT_EQ(device_.num_destroyed, 1);
}

TEST_F(TopKCandidateSelectorTest, NoDeviceSelectorWithoutItsFunctions) {
  NvidiaTopKCandidates::Api api = kFakeApi;
  api.select = nullptr;
  EXPECT_THAT(NvidiaTopKCandidates::Create(api),
              StatusIs(absl::StatusCode::kInvalidArgument));

  device_.create_status = kLiteRtStatusErrorRuntimeFailure;
  EXPECT_THAT(NvidiaTopKCandidates::Create(kFakeApi),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_EQ(device_.num_created, 0);
  EXPECT_EQ(device_.num_destroyed, 0);
}

}  // namespace
}  // namespace litert::lm::nvidia
