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
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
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

}  // namespace
}  // namespace litert::lm::nvidia
