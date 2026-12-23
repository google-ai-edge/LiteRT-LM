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

#include "runtime/executor/nvidia/nvidia_tensor_buffer_copier.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::SizeIs;
using ::testing::status::StatusIs;

constexpr size_t kFloat = sizeof(float);

// What the device copy function of the tests was called with, and what it
// answers. It copies nothing: a destination that changed was copied on the
// host.
struct FakeDevice {
  std::vector<std::vector<NvidiaTensorBufferCopy>> calls;
  LiteRtStatus status = kLiteRtStatusOk;
};

FakeDevice& Device() {
  static FakeDevice* const device = new FakeDevice();
  return *device;
}

LiteRtStatus FakeCopyTensorBuffers(const NvidiaTensorBufferCopy* copies,
                                   size_t num_copies) {
  Device().calls.emplace_back(copies, copies + num_copies);
  return Device().status;
}

TensorBuffer MakeBuffer(const std::vector<float>& values) {
  auto buffer = CopyToTensorBuffer<float>(absl::MakeConstSpan(values),
                                          {1, static_cast<int>(values.size())});
  EXPECT_TRUE(buffer.HasValue());
  return std::move(*buffer);
}

std::vector<float> Values(const TensorBuffer& buffer) {
  auto values = CopyFromTensorBuffer<float>(buffer);
  EXPECT_TRUE(values.HasValue());
  return values.HasValue() ? *values : std::vector<float>();
}

class NvidiaTensorBufferCopierTest : public ::testing::Test {
 protected:
  void SetUp() override { Device() = FakeDevice(); }

  // A copy of two elements of `src_` into `dst_`, and one within `dst_`.
  std::vector<TensorBufferRegionCopy> Copies() {
    return {{.src = &src_,
             .src_offset = 1 * kFloat,
             .dst = &dst_,
             .dst_offset = 2 * kFloat,
             .size = 2 * kFloat},
            {.src = &dst_, .dst = &dst_, .dst_offset = kFloat, .size = kFloat}};
  }

  TensorBuffer src_ = MakeBuffer({1.0f, 2.0f, 3.0f, 4.0f});
  TensorBuffer dst_ = MakeBuffer({-1.0f, -2.0f, -3.0f, -4.0f});
  std::unique_ptr<TensorBufferCopier> copier_ =
      CreateNvidiaTensorBufferCopier(&FakeCopyTensorBuffers);
};

TEST_F(NvidiaTensorBufferCopierTest, GivesTheDeviceTheCopiesInOrder) {
  ASSERT_OK(copier_->Copy(Copies()));

  ASSERT_THAT(Device().calls, SizeIs(1));
  const std::vector<NvidiaTensorBufferCopy>& copies = Device().calls[0];
  ASSERT_THAT(copies, SizeIs(2));
  EXPECT_EQ(copies[0].src, src_.Get());
  EXPECT_EQ(copies[0].src_offset, 1 * kFloat);
  EXPECT_EQ(copies[0].dst, dst_.Get());
  EXPECT_EQ(copies[0].dst_offset, 2 * kFloat);
  EXPECT_EQ(copies[0].size, 2 * kFloat);
  EXPECT_EQ(copies[1].src, dst_.Get());
  EXPECT_EQ(copies[1].src_offset, 0);
  EXPECT_EQ(copies[1].dst, dst_.Get());
  EXPECT_EQ(copies[1].dst_offset, kFloat);
  EXPECT_EQ(copies[1].size, kFloat);
  // No host lock copied anything.
  EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));
  EXPECT_TRUE(copier_->stays_on_device());
}

TEST_F(NvidiaTensorBufferCopierTest, DoesNotCallTheDeviceForNoCopies) {
  EXPECT_OK(copier_->Copy({}));

  EXPECT_THAT(Device().calls, IsEmpty());
  EXPECT_TRUE(copier_->stays_on_device());
}

TEST_F(NvidiaTensorBufferCopierTest, RefusesAnInvalidBatchBeforeTheDevice) {
  std::vector<TensorBufferRegionCopy> copies = Copies();
  copies[1].size = 0;

  EXPECT_THAT(copier_->Copy(copies),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(Device().calls, IsEmpty());
  EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));
}

TEST_F(NvidiaTensorBufferCopierTest, CopiesOnTheHostWhatTheDeviceDoesNot) {
  Device().status = kLiteRtStatusErrorUnsupported;

  ASSERT_OK(copier_->Copy(Copies()));

  // The whole batch, in order: elements [1, 3) of the source to [2, 4), then
  // element 0 of the destination to element 1.
  EXPECT_THAT(Device().calls, SizeIs(1));
  EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -1.0f, 2.0f, 3.0f));
  EXPECT_FALSE(copier_->stays_on_device());

  // The next batch is offered to the device again.
  Device().status = kLiteRtStatusOk;
  ASSERT_OK(copier_->Copy(Copies()));
  EXPECT_THAT(Device().calls, SizeIs(2));
  EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -1.0f, 2.0f, 3.0f));
  EXPECT_FALSE(copier_->stays_on_device());
}

TEST_F(NvidiaTensorBufferCopierTest, ReturnsWhatTheDeviceCallsInvalid) {
  Device().status = kLiteRtStatusErrorInvalidArgument;

  EXPECT_THAT(copier_->Copy(Copies()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(Device().calls, SizeIs(1));
  EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));
  EXPECT_TRUE(copier_->stays_on_device());
}

TEST_F(NvidiaTensorBufferCopierTest, NeverRepairsAFailedDeviceCopyOnTheHost) {
  for (const LiteRtStatus status :
       {kLiteRtStatusErrorRuntimeFailure,
        kLiteRtStatusErrorMemoryAllocationFailure}) {
    Device() = FakeDevice{.status = status};

    EXPECT_THAT(copier_->Copy(Copies()), StatusIs(absl::StatusCode::kInternal));

    EXPECT_THAT(Device().calls, SizeIs(1));
    EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));
    EXPECT_TRUE(copier_->stays_on_device());
  }
}

TEST(TensorBufferCopierForNvidiaTest, CopiesOnTheHostWithoutADispatchLibrary) {
  // The test loads no dispatch library, here or anywhere.
  const std::unique_ptr<TensorBufferCopier> copier =
      CreateTensorBufferCopierForNvidia(::testing::TempDir());
  TensorBuffer src = MakeBuffer({1.0f, 2.0f});
  TensorBuffer dst = MakeBuffer({-1.0f, -2.0f});
  const std::vector<TensorBufferRegionCopy> copies = {
      {.src = &src, .dst = &dst, .size = 2 * kFloat}};

  EXPECT_FALSE(copier->stays_on_device());
  ASSERT_OK(copier->Copy(copies));
  EXPECT_THAT(Values(dst), ElementsAre(1.0f, 2.0f));
}

// The function of the device that queues copies without waiting for them,
// apart from the one that waits (`Device()`).
FakeDevice& AsyncDevice() {
  static FakeDevice* const device = new FakeDevice();
  return *device;
}

LiteRtStatus FakeCopyTensorBuffersAsync(const NvidiaTensorBufferCopy* copies,
                                        size_t num_copies) {
  AsyncDevice().calls.emplace_back(copies, copies + num_copies);
  return AsyncDevice().status;
}

class NvidiaTensorBufferCopierOptionsTest
    : public NvidiaTensorBufferCopierTest {
 protected:
  void SetUp() override {
    NvidiaTensorBufferCopierTest::SetUp();
    AsyncDevice() = FakeDevice();
  }

  // A device with both functions.
  static NvidiaDeviceCopyFunctions BothFunctions() {
    return {.copy = &FakeCopyTensorBuffers,
            .copy_async = &FakeCopyTensorBuffersAsync};
  }

  // Expects `copies` to be the two copies of `Copies()`.
  void ExpectTheCopies(const std::vector<NvidiaTensorBufferCopy>& copies) {
    ASSERT_THAT(copies, SizeIs(2));
    EXPECT_EQ(copies[0].src, src_.Get());
    EXPECT_EQ(copies[0].src_offset, 1 * kFloat);
    EXPECT_EQ(copies[0].dst, dst_.Get());
    EXPECT_EQ(copies[0].dst_offset, 2 * kFloat);
    EXPECT_EQ(copies[0].size, 2 * kFloat);
    EXPECT_EQ(copies[1].src, dst_.Get());
    EXPECT_EQ(copies[1].src_offset, 0);
    EXPECT_EQ(copies[1].dst, dst_.Get());
    EXPECT_EQ(copies[1].dst_offset, kFloat);
    EXPECT_EQ(copies[1].size, kFloat);
  }
};

TEST_F(NvidiaTensorBufferCopierOptionsTest,
       DefaultOffCallsOnlyTheBlockingFunctionWithTheSameCopies) {
  // Default options, on a device that could queue copies.
  const std::unique_ptr<TensorBufferCopier> copier =
      CreateNvidiaTensorBufferCopier(BothFunctions(),
                                     NvidiaTensorBufferCopierOptions());

  ASSERT_OK(copier->Copy(Copies()));
  ASSERT_OK(copier->Copy(Copies()));

  EXPECT_THAT(AsyncDevice().calls, IsEmpty());
  ASSERT_THAT(Device().calls, SizeIs(2));
  ExpectTheCopies(Device().calls[0]);
  ExpectTheCopies(Device().calls[1]);
  EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));
  EXPECT_TRUE(copier->stays_on_device());
}

TEST_F(NvidiaTensorBufferCopierOptionsTest,
       DefaultOffIsWhatTheOneFunctionCopierDoes) {
  // The copier of the fixture has the blocking function only.
  ASSERT_OK(copier_->Copy(Copies()));

  EXPECT_THAT(AsyncDevice().calls, IsEmpty());
  ASSERT_THAT(Device().calls, SizeIs(1));
  ExpectTheCopies(Device().calls[0]);
}

TEST_F(NvidiaTensorBufferCopierOptionsTest,
       AsyncCopyCallsOnlyTheAsyncFunctionWithTheSameCopies) {
  const std::unique_ptr<TensorBufferCopier> copier =
      CreateNvidiaTensorBufferCopier(BothFunctions(), {.async_copy = true});

  ASSERT_OK(copier->Copy(Copies()));
  ASSERT_OK(copier->Copy(Copies()));

  EXPECT_THAT(Device().calls, IsEmpty());
  ASSERT_THAT(AsyncDevice().calls, SizeIs(2));
  ExpectTheCopies(AsyncDevice().calls[0]);
  ExpectTheCopies(AsyncDevice().calls[1]);
  // No host lock copied anything.
  EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));
  EXPECT_TRUE(copier->stays_on_device());
}

TEST_F(NvidiaTensorBufferCopierOptionsTest,
       AsyncCopyWithoutTheAsyncFunctionCallsTheBlockingOne) {
  const std::unique_ptr<TensorBufferCopier> copier =
      CreateNvidiaTensorBufferCopier({.copy = &FakeCopyTensorBuffers},
                                     {.async_copy = true});

  ASSERT_OK(copier->Copy(Copies()));

  EXPECT_THAT(AsyncDevice().calls, IsEmpty());
  ASSERT_THAT(Device().calls, SizeIs(1));
  ExpectTheCopies(Device().calls[0]);
  EXPECT_TRUE(copier->stays_on_device());
}

TEST_F(NvidiaTensorBufferCopierOptionsTest,
       AsyncCopyDoesNotCallTheDeviceForNoCopiesOrAnInvalidBatch) {
  const std::unique_ptr<TensorBufferCopier> copier =
      CreateNvidiaTensorBufferCopier(BothFunctions(), {.async_copy = true});
  std::vector<TensorBufferRegionCopy> invalid = Copies();
  invalid[1].size = 0;

  EXPECT_OK(copier->Copy({}));
  EXPECT_THAT(copier->Copy(invalid),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(Device().calls, IsEmpty());
  EXPECT_THAT(AsyncDevice().calls, IsEmpty());
  EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));
}

TEST_F(NvidiaTensorBufferCopierOptionsTest,
       AsyncCopyCopiesOnTheHostWhatTheDeviceDoesNot) {
  const std::unique_ptr<TensorBufferCopier> copier =
      CreateNvidiaTensorBufferCopier(BothFunctions(), {.async_copy = true});
  AsyncDevice().status = kLiteRtStatusErrorUnsupported;

  ASSERT_OK(copier->Copy(Copies()));

  // The whole batch on the host, as after the function that waits; the device
  // was not asked a second time.
  EXPECT_THAT(AsyncDevice().calls, SizeIs(1));
  EXPECT_THAT(Device().calls, IsEmpty());
  EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -1.0f, 2.0f, 3.0f));
  EXPECT_FALSE(copier->stays_on_device());

  // The next batch is offered to the same function again.
  AsyncDevice().status = kLiteRtStatusOk;
  ASSERT_OK(copier->Copy(Copies()));
  EXPECT_THAT(AsyncDevice().calls, SizeIs(2));
  EXPECT_THAT(Device().calls, IsEmpty());
  EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -1.0f, 2.0f, 3.0f));
}

TEST_F(NvidiaTensorBufferCopierOptionsTest,
       AsyncCopyReturnsTheErrorsOfTheDeviceLikeTheBlockingCopy) {
  const std::unique_ptr<TensorBufferCopier> copier =
      CreateNvidiaTensorBufferCopier(BothFunctions(), {.async_copy = true});

  AsyncDevice().status = kLiteRtStatusErrorInvalidArgument;
  EXPECT_THAT(copier->Copy(Copies()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  for (const LiteRtStatus status :
       {kLiteRtStatusErrorRuntimeFailure,
        kLiteRtStatusErrorMemoryAllocationFailure}) {
    AsyncDevice().status = status;
    EXPECT_THAT(copier->Copy(Copies()), StatusIs(absl::StatusCode::kInternal));
  }

  // Never repaired on the host, never retried with the other function.
  EXPECT_THAT(AsyncDevice().calls, SizeIs(3));
  EXPECT_THAT(Device().calls, IsEmpty());
  EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));
  EXPECT_TRUE(copier->stays_on_device());
}

// The statistics lines that the copiers of the tests reported, and the
// dispatch library's counters of the tests.
struct FakeStats {
  std::vector<std::string> lines;
  int get_stats_calls = 0;
  LiteRtStatus get_stats_status = kLiteRtStatusOk;
};

FakeStats& Stats() {
  static FakeStats* const stats = new FakeStats();
  return *stats;
}

void ReportStats(absl::string_view line) { Stats().lines.emplace_back(line); }

LiteRtStatus FakeGetStats(NvidiaTensorBufferCopyStats* stats) {
  ++Stats().get_stats_calls;
  if (Stats().get_stats_status == kLiteRtStatusOk) {
    *stats = NvidiaTensorBufferCopyStats{.queued_calls = 11,
                                         .queued_copies = 12,
                                         .queued_bytes = 13,
                                         .joins = 14,
                                         .joins_that_waited = 15,
                                         .blocking_fallbacks = 16};
  }
  return Stats().get_stats_status;
}

class NvidiaTensorBufferCopierStatsTest
    : public NvidiaTensorBufferCopierOptionsTest {
 protected:
  void SetUp() override {
    NvidiaTensorBufferCopierOptionsTest::SetUp();
    Stats() = FakeStats();
  }

  // A device with every function.
  static NvidiaDeviceCopyFunctions AllFunctions() {
    return {.copy = &FakeCopyTensorBuffers,
            .copy_async = &FakeCopyTensorBuffersAsync,
            .get_stats = &FakeGetStats};
  }
};

TEST_F(NvidiaTensorBufferCopierStatsTest, DefaultOffReportsAndAsksNothing) {
  for (const bool async_copy : {false, true}) {
    std::unique_ptr<TensorBufferCopier> copier = CreateNvidiaTensorBufferCopier(
        AllFunctions(),
        {.async_copy = async_copy, .report_stats = &ReportStats});
    ASSERT_OK(copier->Copy(Copies()));
    copier.reset();
  }

  EXPECT_THAT(Stats().lines, IsEmpty());
  EXPECT_EQ(Stats().get_stats_calls, 0);
}

TEST_F(NvidiaTensorBufferCopierStatsTest, ReportsItsCountsWhenDestroyed) {
  std::unique_ptr<TensorBufferCopier> copier = CreateNvidiaTensorBufferCopier(
      {.copy = &FakeCopyTensorBuffers},
      {.stats = true, .report_stats = &ReportStats});
  std::vector<TensorBufferRegionCopy> invalid = Copies();
  invalid[1].size = 0;

  // Two batches of two copies of 2 and 1 floats; an empty batch and a refused
  // one, which do not count; and a batch that the device leaves to the host.
  ASSERT_OK(copier->Copy(Copies()));
  ASSERT_OK(copier->Copy(Copies()));
  ASSERT_OK(copier->Copy({}));
  EXPECT_THAT(copier->Copy(invalid),
              StatusIs(absl::StatusCode::kInvalidArgument));
  Device().status = kLiteRtStatusErrorUnsupported;
  ASSERT_OK(copier->Copy(Copies()));
  EXPECT_THAT(Stats().lines, IsEmpty());
  copier.reset();

  ASSERT_THAT(Stats().lines, SizeIs(1));
  EXPECT_THAT(Stats().lines[0],
              ::testing::MatchesRegex(
                  "NVIDIA tensor buffer copier: calls=3 copies=6 bytes=36 "
                  "wall_ms=[0-9.e+-]+ host_fallbacks=1 async=0"));
  // Without the function of the dispatch library, nothing of it is reported.
  EXPECT_EQ(Stats().get_stats_calls, 0);
}

TEST_F(NvidiaTensorBufferCopierStatsTest,
       ReportsTheCountsOfTheDispatchLibrary) {
  std::unique_ptr<TensorBufferCopier> copier = CreateNvidiaTensorBufferCopier(
      AllFunctions(),
      {.async_copy = true, .stats = true, .report_stats = &ReportStats});

  ASSERT_OK(copier->Copy(Copies()));
  // The dispatch library is asked once, when the copier is destroyed.
  EXPECT_EQ(Stats().get_stats_calls, 0);
  copier.reset();

  EXPECT_EQ(Stats().get_stats_calls, 1);
  ASSERT_THAT(Stats().lines, SizeIs(1));
  EXPECT_THAT(Stats().lines[0],
              ::testing::MatchesRegex(
                  "NVIDIA tensor buffer copier: calls=1 copies=2 bytes=12 "
                  "wall_ms=[0-9.e+-]+ host_fallbacks=0 async=1 "
                  "queued_calls=11 joins=14 joins_that_waited=15 "
                  "blocking_fallbacks=16"));
}

TEST_F(NvidiaTensorBufferCopierStatsTest,
       ReportsItsOwnCountsWhenTheDispatchLibraryGivesNone) {
  Stats().get_stats_status = kLiteRtStatusErrorUnsupported;
  // Asked for queued copies, on a device that cannot queue them.
  std::unique_ptr<TensorBufferCopier> copier = CreateNvidiaTensorBufferCopier(
      {.copy = &FakeCopyTensorBuffers, .get_stats = &FakeGetStats},
      {.async_copy = true, .stats = true, .report_stats = &ReportStats});

  copier.reset();

  EXPECT_EQ(Stats().get_stats_calls, 1);
  ASSERT_THAT(Stats().lines, SizeIs(1));
  EXPECT_THAT(Stats().lines[0],
              ::testing::MatchesRegex(
                  "NVIDIA tensor buffer copier: calls=0 copies=0 bytes=0 "
                  "wall_ms=0 host_fallbacks=0 async=0"));
}

TEST_F(NvidiaTensorBufferCopierOptionsTest,
       DefaultOffHasNoDeferredRunsAndFeedsNoTokenEmbeddings) {
  // Neither the copier that waits for its copies nor the one that queues them.
  for (const bool async_copy : {false, true}) {
    const std::unique_ptr<TensorBufferCopier> copier =
        CreateNvidiaTensorBufferCopier(BothFunctions(),
                                       {.async_copy = async_copy});

    EXPECT_FALSE(copier->SupportsDeferredRuns());
    EXPECT_THAT(copier->BeginDeferred(),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    EXPECT_THAT(copier->EndDeferred(),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    EXPECT_FALSE(copier->CanFeedTokenEmbeddings(dst_));
    EXPECT_THAT(copier->FeedTokenEmbedding(TokenSource{.id = 3}, dst_,
                                           /*dst_offset=*/0),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // None of it reached the device or changed a buffer.
  EXPECT_THAT(Device().calls, IsEmpty());
  EXPECT_THAT(AsyncDevice().calls, IsEmpty());
  EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));
}

// The deferred scope functions of the tests: how often they were called, and
// what they answer.
struct FakeDeferScope {
  int begins = 0;
  int ends = 0;
  int get_stats_calls = 0;
  LiteRtStatus begin_status = kLiteRtStatusOk;
  LiteRtStatus end_status = kLiteRtStatusOk;
};

FakeDeferScope& DeferScope() {
  static FakeDeferScope* const scope = new FakeDeferScope();
  return *scope;
}

LiteRtStatus FakeDeferBegin() {
  ++DeferScope().begins;
  return DeferScope().begin_status;
}

LiteRtStatus FakeDeferEnd() {
  ++DeferScope().ends;
  return DeferScope().end_status;
}

LiteRtStatus FakeGetDeferStats(NvidiaDeferStats* stats) {
  ++DeferScope().get_stats_calls;
  *stats = NvidiaDeferStats{.scopes = 21,
                            .deferred_runs = 22,
                            .joins = 23,
                            .joins_that_found_runs = 24};
  return kLiteRtStatusOk;
}

class NvidiaTensorBufferCopierDeferredTest
    : public NvidiaTensorBufferCopierStatsTest {
 protected:
  void SetUp() override {
    NvidiaTensorBufferCopierStatsTest::SetUp();
    DeferScope() = FakeDeferScope();
  }

  // A device with every function, those of the deferred scope included.
  static NvidiaDeviceCopyFunctions DeferFunctions() {
    NvidiaDeviceCopyFunctions functions = AllFunctions();
    functions.defer_begin = &FakeDeferBegin;
    functions.defer_end = &FakeDeferEnd;
    functions.get_defer_stats = &FakeGetDeferStats;
    return functions;
  }
};

TEST_F(NvidiaTensorBufferCopierDeferredTest,
       DefaultOffHasNoDeferredRunsAndCallsNoScopeFunction) {
  // Default options, on a device that has the scope.
  for (const bool async_copy : {false, true}) {
    std::unique_ptr<TensorBufferCopier> copier = CreateNvidiaTensorBufferCopier(
        DeferFunctions(),
        {.async_copy = async_copy, .report_stats = &ReportStats});

    EXPECT_FALSE(copier->SupportsDeferredRuns());
    EXPECT_THAT(copier->BeginDeferred(),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    ASSERT_OK(copier->Copy(Copies()));
    EXPECT_THAT(copier->EndDeferred(),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    copier.reset();
  }

  EXPECT_EQ(DeferScope().begins, 0);
  EXPECT_EQ(DeferScope().ends, 0);
  EXPECT_EQ(DeferScope().get_stats_calls, 0);
  EXPECT_THAT(Stats().lines, IsEmpty());
  // The copies went where they go without the scope functions.
  EXPECT_THAT(Device().calls, SizeIs(1));
  EXPECT_THAT(AsyncDevice().calls, SizeIs(1));
}

TEST_F(NvidiaTensorBufferCopierDeferredTest,
       DeferredRunsOpenAndCloseTheScopeOfTheDispatchLibrary) {
  std::unique_ptr<TensorBufferCopier> copier =
      CreateNvidiaTensorBufferCopier(DeferFunctions(), {.deferred_runs = true});

  EXPECT_TRUE(copier->SupportsDeferredRuns());
  EXPECT_EQ(DeferScope().begins, 0);

  ASSERT_OK(copier->BeginDeferred());
  EXPECT_EQ(DeferScope().begins, 1);
  EXPECT_EQ(DeferScope().ends, 0);
  // A copy in the scope is the device's, as outside of it.
  ASSERT_OK(copier->Copy(Copies()));
  ASSERT_THAT(Device().calls, SizeIs(1));
  ExpectTheCopies(Device().calls[0]);
  ASSERT_OK(copier->EndDeferred());
  EXPECT_EQ(DeferScope().begins, 1);
  EXPECT_EQ(DeferScope().ends, 1);

  // The token feed is no part of it.
  EXPECT_FALSE(copier->CanFeedTokenEmbeddings(dst_));
  EXPECT_THAT(copier->FeedTokenEmbedding(TokenSource{.id = 3}, dst_,
                                         /*dst_offset=*/0),
              StatusIs(absl::StatusCode::kUnimplemented));
  // Nothing is left to close.
  copier.reset();
  EXPECT_EQ(DeferScope().ends, 1);
  // No host lock copied anything.
  EXPECT_THAT(Values(dst_), ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));
}

TEST_F(NvidiaTensorBufferCopierDeferredTest,
       DeferredRunsNeedBothScopeFunctions) {
  NvidiaDeviceCopyFunctions no_begin = DeferFunctions();
  no_begin.defer_begin = nullptr;
  NvidiaDeviceCopyFunctions no_end = DeferFunctions();
  no_end.defer_end = nullptr;
  for (const NvidiaDeviceCopyFunctions& functions :
       {no_begin, no_end, AllFunctions()}) {
    std::unique_ptr<TensorBufferCopier> copier =
        CreateNvidiaTensorBufferCopier(functions, {.deferred_runs = true});

    EXPECT_FALSE(copier->SupportsDeferredRuns());
    EXPECT_THAT(copier->BeginDeferred(),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    EXPECT_THAT(copier->EndDeferred(),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    // It copies all the same.
    ASSERT_OK(copier->Copy(Copies()));
    copier.reset();
  }

  EXPECT_EQ(DeferScope().begins, 0);
  EXPECT_EQ(DeferScope().ends, 0);
  EXPECT_THAT(Device().calls, SizeIs(3));
}

TEST_F(NvidiaTensorBufferCopierDeferredTest, HasOneDeferredScopeAtATime) {
  const std::unique_ptr<TensorBufferCopier> copier =
      CreateNvidiaTensorBufferCopier(DeferFunctions(), {.deferred_runs = true});

  // No scope to close, and the dispatch library is not asked.
  EXPECT_THAT(copier->EndDeferred(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(DeferScope().ends, 0);

  ASSERT_OK(copier->BeginDeferred());
  // Not a second one, and the first one stays open.
  EXPECT_THAT(copier->BeginDeferred(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(DeferScope().begins, 1);
  ASSERT_OK(copier->EndDeferred());
  EXPECT_THAT(copier->EndDeferred(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(DeferScope().ends, 1);

  // A new one after the end.
  ASSERT_OK(copier->BeginDeferred());
  ASSERT_OK(copier->EndDeferred());
  EXPECT_EQ(DeferScope().begins, 2);
  EXPECT_EQ(DeferScope().ends, 2);
}

TEST_F(NvidiaTensorBufferCopierDeferredTest,
       ReturnsWhatTheDispatchLibrarySaysOfTheScope) {
  const std::unique_ptr<TensorBufferCopier> copier =
      CreateNvidiaTensorBufferCopier(DeferFunctions(), {.deferred_runs = true});

  // The dispatch library opens no scope: the copier has none either.
  DeferScope().begin_status = kLiteRtStatusErrorRuntimeFailure;
  EXPECT_THAT(copier->BeginDeferred(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(copier->EndDeferred(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(DeferScope().begins, 1);
  EXPECT_EQ(DeferScope().ends, 0);

  // A run of the scope failed: the end says so, and the scope is closed.
  DeferScope().begin_status = kLiteRtStatusOk;
  DeferScope().end_status = kLiteRtStatusErrorRuntimeFailure;
  ASSERT_OK(copier->BeginDeferred());
  EXPECT_THAT(copier->EndDeferred(), StatusIs(absl::StatusCode::kInternal));
  EXPECT_EQ(DeferScope().ends, 1);
  EXPECT_THAT(copier->EndDeferred(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(DeferScope().ends, 1);

  DeferScope().end_status = kLiteRtStatusOk;
  ASSERT_OK(copier->BeginDeferred());
  ASSERT_OK(copier->EndDeferred());
}

TEST_F(NvidiaTensorBufferCopierDeferredTest, ClosesAnOpenScopeWhenDestroyed) {
  std::unique_ptr<TensorBufferCopier> copier =
      CreateNvidiaTensorBufferCopier(DeferFunctions(), {.deferred_runs = true});
  ASSERT_OK(copier->BeginDeferred());

  copier.reset();

  EXPECT_EQ(DeferScope().begins, 1);
  EXPECT_EQ(DeferScope().ends, 1);
}

TEST_F(NvidiaTensorBufferCopierDeferredTest,
       ReportsTheDeferredRunsOfTheDispatchLibrary) {
  std::unique_ptr<TensorBufferCopier> copier = CreateNvidiaTensorBufferCopier(
      DeferFunctions(),
      {.stats = true, .report_stats = &ReportStats, .deferred_runs = true});

  ASSERT_OK(copier->Copy(Copies()));
  // The dispatch library is asked once, when the copier is destroyed.
  EXPECT_EQ(DeferScope().get_stats_calls, 0);
  copier.reset();

  EXPECT_EQ(DeferScope().get_stats_calls, 1);
  ASSERT_THAT(Stats().lines, SizeIs(1));
  EXPECT_THAT(Stats().lines[0],
              ::testing::MatchesRegex(
                  "NVIDIA tensor buffer copier: calls=1 copies=2 bytes=12 "
                  "wall_ms=[0-9.e+-]+ host_fallbacks=0 async=0 "
                  "queued_calls=11 joins=14 joins_that_waited=15 "
                  "blocking_fallbacks=16 deferred_runs=22 defer_joins=23"));
}

TEST_F(NvidiaTensorBufferCopierDeferredTest,
       ReportsTheDeferredRunsWithoutTheOptionAndTheOtherCounts) {
  // The counts are the process's: reported by a copier without deferred runs
  // too, and without the dispatch library's counts of the copies.
  std::unique_ptr<TensorBufferCopier> copier = CreateNvidiaTensorBufferCopier(
      {.copy = &FakeCopyTensorBuffers, .get_defer_stats = &FakeGetDeferStats},
      {.stats = true, .report_stats = &ReportStats});

  copier.reset();

  EXPECT_EQ(DeferScope().get_stats_calls, 1);
  ASSERT_THAT(Stats().lines, SizeIs(1));
  EXPECT_THAT(Stats().lines[0],
              ::testing::MatchesRegex(
                  "NVIDIA tensor buffer copier: calls=0 copies=0 bytes=0 "
                  "wall_ms=0 host_fallbacks=0 async=0 deferred_runs=22 "
                  "defer_joins=23"));
}

}  // namespace
}  // namespace litert::lm::nvidia
