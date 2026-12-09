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

#include "runtime/util/metal_tensor_buffer_copy.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_event_type.h"  // from @litert
#include "litert/cc/litert_any.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_event.h"  // from @litert
#include "litert/cc/litert_expected.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/util/tensor_buffer_util.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

#if !MEMORY_SANITIZER && !THREAD_SANITIZER

namespace litert::lm {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;

struct CountingCustomEvent : public LiteRtCustomEventT {
  std::atomic<int>* wait_counter = nullptr;

  static void NoopRetain(LiteRtCustomEvent event) {}
  static void NoopRelease(LiteRtCustomEvent event) {}
  static void RecordWait(LiteRtCustomEvent event, int64_t timeout_in_ms) {
    auto* self = static_cast<CountingCustomEvent*>(event);
    self->wait_counter->fetch_add(1, std::memory_order_relaxed);
  }
  static int AlwaysSignaled(LiteRtCustomEvent event) { return 1; }
  static void* NullNative(LiteRtCustomEvent event) { return nullptr; }

  explicit CountingCustomEvent(std::atomic<int>* counter) : wait_counter(counter) {
    Retain = &NoopRetain;
    Release = &NoopRelease;
    Wait = &RecordWait;
    IsSignaled = &AlwaysSignaled;
    GetNative = &NullNative;
  }
};

class MetalTensorBufferCopyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    device_ = MTLCreateSystemDefaultDevice();
    if (device_ == nil) {
      GTEST_SKIP() << "Metal device unavailable.";
    }
    queue_ = [device_ newCommandQueue];
    ASSERT_NE(queue_, nil);

    const std::array<::litert::EnvironmentOptions::Option, 2> options = {
        ::litert::EnvironmentOptions::Option(
            ::litert::EnvironmentOptions::Tag::kMetalDevice,
            ::litert::LiteRtVariant((__bridge const void*)(device_))),
        ::litert::EnvironmentOptions::Option(
            ::litert::EnvironmentOptions::Tag::kMetalCommandQueue,
            ::litert::LiteRtVariant((__bridge const void*)(queue_))),
    };
    LITERT_ASSERT_OK_AND_ASSIGN(
        ::litert::Environment env,
        ::litert::Environment::Create(::litert::EnvironmentOptions(absl::MakeConstSpan(options))));
    env_.emplace(std::move(env));
  }

  ::litert::Expected<::litert::TensorBuffer> MakeMetalFloatBuffer(
      absl::Span<const float> values,
      ::litert::TensorBufferType buffer_type = ::litert::TensorBufferType::kMetalBufferPacked,
      std::optional<::litert::Dimensions> dims = std::nullopt) {
    const ::litert::RankedTensorType type(::litert::ElementType::Float32,
                                          ::litert::Layout(dims.value_or(::litert::Dimensions(
                                              {static_cast<int32_t>(values.size())}))));
    LITERT_ASSIGN_OR_RETURN(::litert::TensorBuffer buf,
                            ::litert::TensorBuffer::CreateManaged(*env_, buffer_type, type,
                                                                  values.size() * sizeof(float)));
    LITERT_RETURN_IF_ERROR(buf.Write<float>(values));
    return buf;
  }

  std::vector<float> ReadFloatBuffer(::litert::TensorBuffer& buf, int count) {
    std::vector<float> out(count);
    EXPECT_TRUE(buf.Read<float>(absl::MakeSpan(out)).HasValue());
    return out;
  }

  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  std::optional<::litert::Environment> env_;
};

TEST_F(MetalTensorBufferCopyTest, SupportsFastRollingStateCopyEnabledForMetal) {
  EXPECT_TRUE(SupportsFastRollingStateCopy(::litert::TensorBufferType::kMetalBuffer));
  EXPECT_TRUE(SupportsFastRollingStateCopy(::litert::TensorBufferType::kMetalBufferFp16));
  EXPECT_TRUE(SupportsFastRollingStateCopy(::litert::TensorBufferType::kMetalBufferPacked));
}

TEST_F(MetalTensorBufferCopyTest, CopiesMultipleRegionsOnDevice) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto src0, MakeMetalFloatBuffer({1.0f, 2.0f, 3.0f, 4.0f}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto dst0, MakeMetalFloatBuffer({10.0f, 20.0f, 30.0f, 40.0f}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto src1, MakeMetalFloatBuffer({5.0f, 6.0f}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto dst1, MakeMetalFloatBuffer({50.0f, 60.0f}));

  const std::array<TensorBufferRegionCopy, 2> copies = {{
      {&src0, sizeof(float), &dst0, 2 * sizeof(float), 2 * sizeof(float)},
      {&src1, 0, &dst1, 0, 2 * sizeof(float)},
  }};
  EXPECT_THAT(CopyMetalTensorBufferRegions(*env_, copies), IsOkAndHolds(true));
  EXPECT_THAT(ReadFloatBuffer(dst0, 4), ElementsAre(10.0f, 20.0f, 2.0f, 3.0f));
  EXPECT_THAT(ReadFloatBuffer(dst1, 2), ElementsAre(5.0f, 6.0f));
}

TEST_F(MetalTensorBufferCopyTest, CopiesStandardAndFp16MetalBuffersForRollingStates) {
  // Primary rolling-state buffer types: `kMetalBuffer` (FP32) and
  // `kMetalBufferFp16` (FP16) copied as whole buffers.
  const ::litert::Dimensions dims({1, 1, 1, 4});
  for (::litert::TensorBufferType buffer_type :
       {::litert::TensorBufferType::kMetalBuffer, ::litert::TensorBufferType::kMetalBufferFp16}) {
    const ::litert::RankedTensorType tensor_type(::litert::ElementType::Float32,
                                                 ::litert::Layout(dims));
    const size_t elem_bytes = buffer_type == ::litert::TensorBufferType::kMetalBufferFp16
                                  ? sizeof(uint16_t)
                                  : sizeof(float);
    const size_t buf_bytes = 4 * elem_bytes;
    LITERT_ASSERT_OK_AND_ASSIGN(auto src, ::litert::TensorBuffer::CreateManaged(
                                              *env_, buffer_type, tensor_type, buf_bytes));
    LITERT_ASSERT_OK_AND_ASSIGN(auto dst, ::litert::TensorBuffer::CreateManaged(
                                              *env_, buffer_type, tensor_type, buf_bytes));
    LITERT_ASSERT_OK(src.Write<float>({1.0f, 2.0f, 3.0f, 4.0f}));
    LITERT_ASSERT_OK(dst.Write<float>({9.0f, 9.0f, 9.0f, 9.0f}));
    LITERT_ASSERT_OK_AND_ASSIGN(const size_t src_size, src.Size());

    const std::array<TensorBufferRegionCopy, 1> copies = {{
        {&src, 0, &dst, 0, src_size},
    }};
    EXPECT_THAT(CopyMetalTensorBufferRegions(*env_, copies), IsOkAndHolds(true));
    EXPECT_THAT(ReadFloatBuffer(dst, 4), ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
  }
}

TEST_F(MetalTensorBufferCopyTest, WaitsOnAttachedEventsAndPropagatesErrors) {
  // Declare custom events before `src` and `dst` so they outlive the
  // `LiteRtEventT` handles released by `~TensorBuffer()`.
  std::atomic<int> wait_count{0};
  CountingCustomEvent src_custom_event(&wait_count);
  CountingCustomEvent dst_custom_event(&wait_count);

  LITERT_ASSERT_OK_AND_ASSIGN(auto src, MakeMetalFloatBuffer({1.0f, 2.0f, 3.0f, 4.0f}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto dst, MakeMetalFloatBuffer({0.0f, 0.0f, 0.0f, 0.0f}));

  LITERT_ASSERT_OK_AND_ASSIGN(
      ::litert::Event src_event,
      ::litert::Event::CreateManaged(*env_, ::litert::Event::Type::kCustom));
  LITERT_ASSERT_OK(src_event.SetCustomEvent(&src_custom_event));
  LITERT_ASSERT_OK(src.SetEvent(std::move(src_event)));

  LITERT_ASSERT_OK_AND_ASSIGN(
      ::litert::Event dst_event,
      ::litert::Event::CreateManaged(*env_, ::litert::Event::Type::kCustom));
  LITERT_ASSERT_OK(dst_event.SetCustomEvent(&dst_custom_event));
  LITERT_ASSERT_OK(dst.SetEvent(std::move(dst_event)));

  const std::array<TensorBufferRegionCopy, 1> copies = {{
      {&src, 0, &dst, 0, 4 * sizeof(float)},
  }};
  EXPECT_THAT(CopyMetalTensorBufferRegions(*env_, copies), IsOkAndHolds(true));
  EXPECT_EQ(wait_count.load(std::memory_order_relaxed), 2);
  EXPECT_THAT(ReadFloatBuffer(dst, 4), ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));

  // An unset custom event fails on Wait(), and the failure must propagate.
  LITERT_ASSERT_OK_AND_ASSIGN(
      ::litert::Event unset_event,
      ::litert::Event::CreateManaged(*env_, ::litert::Event::Type::kCustom));
  LITERT_ASSERT_OK(src.SetEvent(std::move(unset_event)));
  EXPECT_FALSE(CopyMetalTensorBufferRegions(*env_, copies).ok());
}

TEST_F(MetalTensorBufferCopyTest, RejectsMismatchedMetalBufferTypes) {
  const ::litert::Dimensions dims({1, 1, 1, 4});
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto packed, MakeMetalFloatBuffer({1.0f, 2.0f, 3.0f, 4.0f},
                                        ::litert::TensorBufferType::kMetalBufferPacked, dims));
  LITERT_ASSERT_OK_AND_ASSIGN(auto standard,
                              MakeMetalFloatBuffer({0.0f, 0.0f, 0.0f, 0.0f},
                                                   ::litert::TensorBufferType::kMetalBuffer, dims));
  const std::array<TensorBufferRegionCopy, 1> mismatched = {{
      {&packed, 0, &standard, 0, 4 * sizeof(float)},
  }};
  EXPECT_THAT(CopyMetalTensorBufferRegions(*env_, mismatched),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(MetalTensorBufferCopyTest, SameBufferOverlappingReturnsFalseAndFallsBack) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto buf, MakeMetalFloatBuffer({1.0f, 2.0f, 3.0f, 4.0f}));
  const std::array<TensorBufferRegionCopy, 1> overlap = {{
      {&buf, 0, &buf, sizeof(float), 3 * sizeof(float)},
  }};
  EXPECT_THAT(CopyMetalTensorBufferRegions(*env_, overlap), IsOkAndHolds(false));

  // Through `CopyTensorBufferRegions`, overlapping same-buffer copy falls back
  // to host-lock `std::memmove`.
  ASSERT_OK(CopyTensorBufferRegions(*env_, overlap));
  EXPECT_THAT(ReadFloatBuffer(buf, 4), ElementsAre(1.0f, 1.0f, 2.0f, 3.0f));
}

TEST_F(MetalTensorBufferCopyTest, RejectsMissingQueueAndNonMetalBuffers) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto empty_env, ::litert::Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto metal_src, MakeMetalFloatBuffer({1.0f, 2.0f}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto metal_dst, MakeMetalFloatBuffer({0.0f, 0.0f}));
  const std::array<TensorBufferRegionCopy, 1> metal_copy = {{
      {&metal_src, 0, &metal_dst, 0, 2 * sizeof(float)},
  }};
  EXPECT_THAT(CopyMetalTensorBufferRegions(empty_env, metal_copy), IsOkAndHolds(false));

  const ::litert::RankedTensorType host_type(::litert::ElementType::Float32,
                                             ::litert::Layout(::litert::Dimensions({2})));
  LITERT_ASSERT_OK_AND_ASSIGN(auto host_src, ::litert::TensorBuffer::CreateManaged(
                                                 *env_, ::litert::TensorBufferType::kHostMemory,
                                                 host_type, 2 * sizeof(float)));
  LITERT_ASSERT_OK_AND_ASSIGN(auto host_dst, ::litert::TensorBuffer::CreateManaged(
                                                 *env_, ::litert::TensorBufferType::kHostMemory,
                                                 host_type, 2 * sizeof(float)));
  const std::array<TensorBufferRegionCopy, 1> host_copy = {{
      {&host_src, 0, &host_dst, 0, 2 * sizeof(float)},
  }};
  EXPECT_THAT(CopyMetalTensorBufferRegions(*env_, host_copy), IsOkAndHolds(false));
}

TEST_F(MetalTensorBufferCopyTest, RejectsOutOfRangeCopy) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto src, MakeMetalFloatBuffer({1.0f, 2.0f}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto dst, MakeMetalFloatBuffer({0.0f, 0.0f}));
  // Exceeds logical `TensorBuffer::Size()` (8 bytes), even if the underlying
  // `MTLBuffer.length` is larger due to alignment/padding.
  const std::array<TensorBufferRegionCopy, 1> bad = {{
      {&src, sizeof(float), &dst, 0, 2 * sizeof(float)},
  }};
  EXPECT_THAT(CopyMetalTensorBufferRegions(*env_, bad), StatusIs(absl::StatusCode::kOutOfRange));
}

}  // namespace
}  // namespace litert::lm

#endif  // !MEMORY_SANITIZER && !THREAD_SANITIZER
