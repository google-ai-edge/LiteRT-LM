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

#include "omni/base/nvidia_cuda_copy.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/vendors/nvidia/cache_layout.h"  // from @litert
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni {
namespace {

using ::testing::ElementsAre;
using ::testing::FloatEq;
using ::testing::Pointwise;

TensorBuffer MakeHostFloatBuffer(const Environment& env,
                                 const std::vector<int>& dims) {
  const RankedTensorType type(ElementType::Float32,
                              Layout(Dimensions(dims.begin(), dims.end())));
  size_t num_elems = 1;
  for (int d : dims) {
    num_elems *= static_cast<size_t>(d);
  }
  auto buf = TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory,
                                         type, num_elems * sizeof(float));
  EXPECT_TRUE(buf.HasValue());
  return std::move(*buf);
}

class HostBackedFakeDeviceCopyOps final : public NvidiaDeviceCopyOps {
 public:
  bool Available() const override { return available_; }

  bool CopyHostToDevice(uint64_t dst_device, const void* src_host,
                        size_t bytes) const override {
    ++htod_calls_;
    if (fail_htod_at_ > 0 && htod_calls_ == fail_htod_at_) {
      return false;
    }
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst_device)),
                src_host, bytes);
    return true;
  }

  bool CopyDeviceToDevice(uint64_t dst_device, uint64_t src_device,
                          size_t bytes) const override {
    ++dtod_calls_;
    if (fail_dtod_at_ > 0 && dtod_calls_ == fail_dtod_at_) {
      return false;
    }
    std::memcpy(
        reinterpret_cast<void*>(static_cast<uintptr_t>(dst_device)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(src_device)),
        bytes);
    return true;
  }

  bool Copy2DDeviceToDevice(uint64_t dst_device, size_t dst_pitch,
                            size_t dst_x_bytes, uint64_t src_device,
                            size_t src_pitch, size_t width_bytes,
                            size_t height) const override {
    ++copy2d_calls_;
    if (fail_copy2d_at_ > 0 && copy2d_calls_ == fail_copy2d_at_) {
      return false;
    }
    auto* dst = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst_device));
    const auto* src =
        reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(src_device));
    for (size_t r = 0; r < height; ++r) {
      std::memcpy(dst + r * dst_pitch + dst_x_bytes, src + r * src_pitch,
                  width_bytes);
    }
    return true;
  }

  bool Synchronize(uint64_t /*context_hint_device_ptr*/) const override {
    ++sync_calls_;
    return !fail_sync_;
  }

  bool available_ = true;
  int fail_htod_at_ = 0;
  int fail_dtod_at_ = 0;
  int fail_copy2d_at_ = 0;
  bool fail_sync_ = false;
  mutable int htod_calls_ = 0;
  mutable int dtod_calls_ = 0;
  mutable int copy2d_calls_ = 0;
  mutable int sync_calls_ = 0;
};

TEST(NvidiaCudaCopyTest, DeviceBufferHandoverLeaseAcquireContentionAndRelease) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  TensorBuffer buf = MakeHostFloatBuffer(*env, {1, 4});

  ASSERT_OK_AND_ASSIGN(auto handover, DeviceBufferHandover::Create(buf));
  EXPECT_FALSE(handover->IsInUse());

  {
    DeviceBufferHandover::Lease lease = handover->TryAcquireLease();
    ASSERT_NE(lease, nullptr);
    EXPECT_TRUE(handover->IsInUse());
    // Overlapping producer cannot steal the buffer while consumer holds lease.
    EXPECT_EQ(handover->TryAcquireLease(), nullptr);
  }
  // Destroying the lease releases ownership cleanly.
  EXPECT_FALSE(handover->IsInUse());

  // Re-acquiring succeeds even if the caller drops its own shared_ptr while
  // the lease stays alive (no use-after-free).
  DeviceBufferHandover::Lease surviving_lease = handover->TryAcquireLease();
  ASSERT_NE(surviving_lease, nullptr);
  handover.reset();
  surviving_lease.reset();
}

TEST(NvidiaCudaCopyTest,
     DeviceBufferHandoverTracksHostPromptsAndDirtyHostWrites) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  TensorBuffer buf = MakeHostFloatBuffer(*env, {1, 4});

  ASSERT_OK_AND_ASSIGN(auto handover, DeviceBufferHandover::Create(buf));
  EXPECT_FALSE(handover->IsInUse());
  EXPECT_FALSE(handover->IsHostWriteDirty());

  // Prompt 1 takes device lease; prompt 2 falls back to host and attaches a
  // FlightToken; prompt 1 completes while prompt 2 is still queued/running.
  DeviceBufferHandover::Lease lease1 = handover->TryAcquireLease();
  ASSERT_NE(lease1, nullptr);
  EXPECT_EQ(handover->TryAcquireLease(), nullptr);
  DeviceBufferHandover::FlightToken host2 = handover->TrackHostPrompt();
  ASSERT_NE(host2, nullptr);
  lease1.reset();
  // Prompt 2 is still in flight -> prompt 3 cannot acquire a device lease.
  EXPECT_TRUE(handover->IsInUse());
  EXPECT_EQ(handover->TryAcquireLease(), nullptr);

  // Prompt 3 also falls back to host.
  DeviceBufferHandover::FlightToken host3 = handover->TrackHostPrompt();
  ASSERT_NE(host3, nullptr);
  host2.reset();
  EXPECT_TRUE(handover->IsInUse());
  EXPECT_EQ(handover->TryAcquireLease(), nullptr);

  // Once all host prompts complete, device handover resumes.
  host3.reset();
  EXPECT_FALSE(handover->IsInUse());
  EXPECT_NE(handover->TryAcquireLease(), nullptr);

  // Dirty host-write flag blocks device leases even when in_flight == 0 until
  // cleared.
  handover->MarkHostWriteDirty(true);
  EXPECT_TRUE(handover->IsHostWriteDirty());
  EXPECT_FALSE(handover->IsInUse());
  EXPECT_EQ(handover->TryAcquireLease(), nullptr);
  handover->MarkHostWriteDirty(false);
  EXPECT_FALSE(handover->IsHostWriteDirty());
  EXPECT_NE(handover->TryAcquireLease(), nullptr);
}

TEST(NvidiaCudaCopyTest, CopyDeviceTensorToDeviceTensorExactAndSelfNoOp) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  TensorBuffer src = MakeHostFloatBuffer(*env, {1, 4});
  TensorBuffer dst = MakeHostFloatBuffer(*env, {1, 4});
  const std::vector<float> expected = {1.5f, -2.0f, 3.25f, 4.75f};
  ASSERT_TRUE(src.Write<float>(absl::MakeConstSpan(expected)).HasValue());

  HostBackedFakeDeviceCopyOps ops;
  EXPECT_TRUE(
      CopyDeviceTensorToDeviceTensor(src, dst, expected.size() * sizeof(float),
                                     ops, kLiteRtTensorBufferTypeHostMemory));
  EXPECT_EQ(ops.dtod_calls_, 1);
  EXPECT_EQ(ops.sync_calls_, 1);

  std::vector<float> actual(expected.size(), 0.0f);
  ASSERT_TRUE(dst.Read<float>(absl::MakeSpan(actual)).HasValue());
  EXPECT_THAT(actual, Pointwise(FloatEq(), expected));

  // Self-copy is a no-op with zero copy/sync invocations.
  EXPECT_TRUE(
      CopyDeviceTensorToDeviceTensor(src, src, expected.size() * sizeof(float),
                                     ops, kLiteRtTensorBufferTypeHostMemory));
  EXPECT_EQ(ops.dtod_calls_, 1);
  EXPECT_EQ(ops.sync_calls_, 1);

  // Buffer-type mismatch fails cleanly.
  EXPECT_FALSE(CopyDeviceTensorToDeviceTensor(
      src, dst, expected.size() * sizeof(float), ops,
      ::litert::nvidia::kNvidiaCudaTensorBufferType));
}

TEST(NvidiaCudaCopyTest,
     InterleaveDeviceTapsMatchesExpectedLayoutAndFallbacks) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  constexpr size_t kSeqLen = 3;
  constexpr size_t kHiddenDim = 2;
  constexpr size_t kNumTaps = 3;

  TensorBuffer tap0 = MakeHostFloatBuffer(*env, {1, kSeqLen, kHiddenDim});
  TensorBuffer tap1 = MakeHostFloatBuffer(*env, {1, kSeqLen, kHiddenDim});
  TensorBuffer tap2 = MakeHostFloatBuffer(*env, {1, kSeqLen, kHiddenDim});
  TensorBuffer dst =
      MakeHostFloatBuffer(*env, {1, kSeqLen, kNumTaps * kHiddenDim});

  ASSERT_TRUE(tap0.Write<float>({1, 2, 3, 4, 5, 6}).HasValue());
  ASSERT_TRUE(tap1.Write<float>({10, 20, 30, 40, 50, 60}).HasValue());
  ASSERT_TRUE(tap2.Write<float>({100, 200, 300, 400, 500, 600}).HasValue());

  const std::vector<const TensorBuffer*> taps = {&tap0, &tap1, &tap2};
  HostBackedFakeDeviceCopyOps ops;
  EXPECT_TRUE(InterleaveDeviceTapsToDeviceTensor(
      taps, dst, kSeqLen, kHiddenDim * sizeof(float), ops,
      kLiteRtTensorBufferTypeHostMemory));
  EXPECT_EQ(ops.copy2d_calls_, 3);
  EXPECT_EQ(ops.sync_calls_, 1);

  std::vector<float> actual(kSeqLen * kNumTaps * kHiddenDim, 0.0f);
  ASSERT_TRUE(dst.Read<float>(absl::MakeSpan(actual)).HasValue());
  EXPECT_THAT(actual, ElementsAre(1, 2, 10, 20, 100, 200, 3, 4, 30, 40, 300,
                                  400, 5, 6, 50, 60, 500, 600));

  // Mid-way 2D copy failure synchronizes earlier queued copies before returning
  // false; sync failure also returns false cleanly.
  ops.copy2d_calls_ = 0;
  ops.sync_calls_ = 0;
  ops.fail_copy2d_at_ = 2;
  EXPECT_FALSE(InterleaveDeviceTapsToDeviceTensor(
      taps, dst, kSeqLen, kHiddenDim * sizeof(float), ops,
      kLiteRtTensorBufferTypeHostMemory));
  EXPECT_EQ(ops.sync_calls_, 1);
  ops.fail_copy2d_at_ = 0;
  ops.fail_sync_ = true;
  EXPECT_FALSE(InterleaveDeviceTapsToDeviceTensor(
      taps, dst, kSeqLen, kHiddenDim * sizeof(float), ops,
      kLiteRtTensorBufferTypeHostMemory));
}

TEST(NvidiaCudaCopyTest,
     RejectsStridedBuffersOverlappingRangesAndSyncsOnBroadcastMidLoopFailure) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());

  // 1. Strided TensorBuffer is rejected by TryGetDeviceBufferAddress.
  alignas(64) float backing[128] = {};
  const RankedTensorType strided_type(
      ElementType::Float32, Layout(Dimensions({2, 4}), Strides({8, 1})));
  auto strided_or = TensorBuffer::CreateFromHostMemory(
      strided_type, backing, sizeof(backing));
  ASSERT_TRUE(strided_or.HasValue());
  EXPECT_EQ(TryGetDeviceBufferAddress(*strided_or, 8 * sizeof(float),
                                      kLiteRtTensorBufferTypeHostMemory),
            0u);

  // 2. Partially overlapping ranges are rejected by CopyDeviceTensorToDevice
  // and InterleaveDeviceTapsToDeviceTensor with zero copies issued.
  // Offset by 16 floats (64 bytes) to satisfy LiteRT host-memory alignment.
  const RankedTensorType slice_type(ElementType::Float32,
                                    Layout(Dimensions({1, 32})));
  auto view_a = TensorBuffer::CreateFromHostMemory(slice_type, backing,
                                                   32 * sizeof(float));
  auto view_b = TensorBuffer::CreateFromHostMemory(slice_type, backing + 16,
                                                   32 * sizeof(float));
  ASSERT_TRUE(view_a.HasValue());
  ASSERT_TRUE(view_b.HasValue());
  HostBackedFakeDeviceCopyOps ops;
  EXPECT_FALSE(CopyDeviceTensorToDeviceTensor(
      *view_a, *view_b, 32 * sizeof(float), ops,
      kLiteRtTensorBufferTypeHostMemory));
  EXPECT_EQ(ops.dtod_calls_, 0);
  EXPECT_EQ(ops.sync_calls_, 0);

  const RankedTensorType tap_type(ElementType::Float32,
                                  Layout(Dimensions({1, 2, 16})));
  const RankedTensorType dst_type(ElementType::Float32,
                                  Layout(Dimensions({1, 2, 32})));
  auto tap_view = TensorBuffer::CreateFromHostMemory(tap_type, backing + 16,
                                                     32 * sizeof(float));
  auto dst_view = TensorBuffer::CreateFromHostMemory(dst_type, backing,
                                                     64 * sizeof(float));
  ASSERT_TRUE(tap_view.HasValue());
  ASSERT_TRUE(dst_view.HasValue());
  const std::vector<const TensorBuffer*> overlap_taps = {&*tap_view,
                                                         &*tap_view};
  EXPECT_FALSE(InterleaveDeviceTapsToDeviceTensor(
      overlap_taps, *dst_view, /*seq_len=*/2,
      /*hidden_row_bytes=*/16 * sizeof(float), ops,
      kLiteRtTensorBufferTypeHostMemory));
  EXPECT_EQ(ops.copy2d_calls_, 0);
  EXPECT_EQ(ops.sync_calls_, 0);

  // 3. BroadcastHostPlaneToDeviceTensor mid-loop D2D failure synchronizes the
  // already-issued H2D before returning false.
  TensorBuffer broadcast_dst = MakeHostFloatBuffer(*env, {1, 4, 2, 2});
  const std::vector<float> plane0 = {1.0f, 2.0f, 3.0f, 4.0f};
  ops.fail_dtod_at_ = 1;
  EXPECT_FALSE(BroadcastHostPlaneToDeviceTensor(
      broadcast_dst, plane0.data(), plane0.size() * sizeof(float), 4, ops,
      kLiteRtTensorBufferTypeHostMemory));
  EXPECT_EQ(ops.htod_calls_, 1);
  EXPECT_EQ(ops.dtod_calls_, 1);
  EXPECT_EQ(ops.sync_calls_, 1);
}

TEST(NvidiaCudaCopyTest,
     BroadcastHostPlaneDoublingCoversPowerAndNonPowerOfTwo) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  const std::vector<float> plane0 = {0.0f, -1e9f, 0.0f, 0.0f};
  const size_t plane_bytes = plane0.size() * sizeof(float);

  for (const auto& [num_planes, expected_dtod] :
       std::vector<std::pair<size_t, int>>{{1, 0}, {3, 2}, {5, 3}, {32, 5}}) {
    TensorBuffer dst =
        MakeHostFloatBuffer(*env, {1, static_cast<int>(num_planes), 2, 2});
    HostBackedFakeDeviceCopyOps ops;
    EXPECT_TRUE(BroadcastHostPlaneToDeviceTensor(
        dst, plane0.data(), plane_bytes, num_planes, ops,
        kLiteRtTensorBufferTypeHostMemory));
    EXPECT_EQ(ops.htod_calls_, 1);
    EXPECT_EQ(ops.dtod_calls_, expected_dtod);
    EXPECT_EQ(ops.sync_calls_, 1);

    std::vector<float> actual(num_planes * plane0.size(), 99.0f);
    ASSERT_TRUE(dst.Read<float>(absl::MakeSpan(actual)).HasValue());
    for (size_t p = 0; p < num_planes; ++p) {
      for (size_t i = 0; i < plane0.size(); ++i) {
        EXPECT_FLOAT_EQ(actual[p * plane0.size() + i], plane0[i])
            << "num_planes=" << num_planes << " p=" << p << " i=" << i;
      }
    }
  }

  // Overflow, undersized buffer, and unavailable ops fail safely.
  TensorBuffer small = MakeHostFloatBuffer(*env, {1, 2, 2, 2});
  HostBackedFakeDeviceCopyOps ops;
  EXPECT_FALSE(
      BroadcastHostPlaneToDeviceTensor(small, plane0.data(), plane_bytes, 4,
                                       ops, kLiteRtTensorBufferTypeHostMemory));
  EXPECT_FALSE(BroadcastHostPlaneToDeviceTensor(
      small, plane0.data(), std::numeric_limits<size_t>::max() / 2 + 1, 2, ops,
      kLiteRtTensorBufferTypeHostMemory));
  ops.available_ = false;
  EXPECT_FALSE(
      BroadcastHostPlaneToDeviceTensor(small, plane0.data(), plane_bytes, 2,
                                       ops, kLiteRtTensorBufferTypeHostMemory));
}

}  // namespace
}  // namespace litert::omni
