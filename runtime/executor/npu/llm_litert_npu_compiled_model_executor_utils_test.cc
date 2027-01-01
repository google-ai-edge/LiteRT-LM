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

#include "runtime/executor/npu/llm_litert_npu_compiled_model_executor_utils.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>  // IWYU pragma: keep  // NOLINT: Required for path manipulation.
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_expected.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#if defined(LITERT_LM_APPLE_COREAI_ENABLED)
#include "litert/cc/options/litert_apple_coreai_options.h"  // from @litert  // IWYU pragma: keep
#endif  // defined(LITERT_LM_APPLE_COREAI_ENABLED)
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_npu_compiled_model_executor.h"
#include "runtime/executor/npu/llm_litert_npu_embedder.h"
#include "runtime/executor/npu/llm_litert_npu_kv_cache.h"
#include "runtime/executor/npu/llm_litert_npu_mask.h"
#include "runtime/executor/npu/llm_litert_npu_rope.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

using ::litert::ElementType;
using ::litert::Layout;
using ::litert::RankedTensorType;
using ::litert::TensorBuffer;
using ::litert::TensorBufferScopedLock;
using ::testing::_;  // NOLINT: Required by ASSERT_OK_AND_ASSIGN().
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

template <typename T>
int ReferenceFindMaxIndex(const std::vector<T>& data) {
  if (data.empty()) return 0;
  int max_idx = 0;
  T max_val = std::numeric_limits<T>::lowest();
  for (int i = 0; i < (int)data.size(); ++i) {
    if (data[i] > max_val) {
      max_val = data[i];
      max_idx = i;
    }
  }
  return max_idx;
}

class ExecutorUtilsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto env_expected = ::litert::Environment::Create({});
    ASSERT_TRUE(env_expected.HasValue());
    env_.emplace(std::move(*env_expected));
  }

  template <typename T>
  TensorBuffer CreateTensorBuffer(const std::vector<T>& data,
                                  ElementType type) {
    return CreateTensorBufferWithDims(data, type, {1, 1, (int32_t)data.size()});
  }

  template <typename T>
  TensorBuffer CreateTensorBufferWithDims(const std::vector<T>& data,
                                          ElementType type,
                                          std::vector<int32_t> dims) {
    ::litert::Dimensions dimensions;
    for (auto d : dims) dimensions.push_back(d);
    RankedTensorType tensor_type(type, Layout(std::move(dimensions)));
    auto buffer_expected = TensorBuffer::CreateManaged(
        *env_, ::litert::TensorBufferType::kHostMemory, tensor_type,
        data.size() * sizeof(T));
    ABSL_CHECK(buffer_expected.HasValue());
    TensorBuffer buffer = std::move(*buffer_expected);
    auto lock_expected = TensorBufferScopedLock::Create<T>(
        buffer, TensorBuffer::LockMode::kWrite);
    ABSL_CHECK(lock_expected.HasValue());
    std::memcpy(lock_expected->second, data.data(), data.size() * sizeof(T));
    return buffer;
  }

  template <typename T>
  void RunSophisticatedTest(ElementType type, int size) {
    std::vector<T> data(size);
    std::mt19937 gen(42);
    if constexpr (std::is_floating_point_v<T>) {
      std::uniform_real_distribution<T> dis(-100.0, 100.0);
      for (int i = 0; i < size; ++i) data[i] = dis(gen);
    } else {
      std::uniform_int_distribution<int> dis(
          static_cast<int>(std::numeric_limits<T>::lowest()),
          static_cast<int>(std::numeric_limits<T>::max()) - 2);
      for (int i = 0; i < size; ++i) data[i] = static_cast<T>(dis(gen));
    }

    for (bool use_neon : {false, true}) {
      // Edge cases: max at start, middle, end
      for (int pos : {0, size / 2, size - 1}) {
        std::vector<T> current_data = data;
        T current_max =
            *std::max_element(current_data.begin(), current_data.end());
        current_data[pos] = current_max + 1;
        TensorBuffer buffer = CreateTensorBuffer(current_data, type);
        LITERT_ASSERT_OK_AND_ASSIGN(auto max_idx,
                                    FindMaxIndex<T>(buffer, use_neon));
        EXPECT_EQ(max_idx, pos) << "Failed at pos " << pos << " for size "
                                << size << " use_neon=" << use_neon;
      }

      // Multiple occurrences
      std::vector<T> current_data = data;
      T current_max =
          *std::max_element(current_data.begin(), current_data.end());
      int first_pos = size / 4;
      int second_pos = size / 2;
      current_data[first_pos] = current_max + 2;
      current_data[second_pos] = current_max + 2;
      TensorBuffer buffer = CreateTensorBuffer(current_data, type);
      LITERT_ASSERT_OK_AND_ASSIGN(auto max_idx,
                                  FindMaxIndex<T>(buffer, use_neon));
      // Our implementation should return the first occurrence
      EXPECT_EQ(max_idx, first_pos) << "Failed multiple occurrences for size "
                                    << size << " use_neon=" << use_neon;
    }
  }

  std::optional<::litert::Environment> env_;
};

TEST_F(ExecutorUtilsTest, FindMaxIndexFloat32Large) {
  RunSophisticatedTest<float>(ElementType::Float32, 1027);
}

TEST_F(ExecutorUtilsTest, FindMaxIndexInt16Large) {
  RunSophisticatedTest<int16_t>(ElementType::Int16, 1033);
}

TEST_F(ExecutorUtilsTest, FindMaxIndexInt8Large) {
  RunSophisticatedTest<int8_t>(ElementType::Int8, 1041);
}

TEST_F(ExecutorUtilsTest, CrossVerifyFloat32) {
  int size = 512;
  std::vector<float> data(size);
  std::mt19937 gen(123);
  std::uniform_real_distribution<float> dis(-1.0, 1.0);
  for (int i = 0; i < size; ++i) data[i] = dis(gen);

  TensorBuffer buffer = CreateTensorBuffer(data, ElementType::Float32);
  for (bool use_neon : {false, true}) {
    LITERT_ASSERT_OK_AND_ASSIGN(auto max_idx,
                                FindMaxIndex<float>(buffer, use_neon));
    EXPECT_EQ(max_idx, ReferenceFindMaxIndex(data)) << "use_neon=" << use_neon;
  }
}

TEST_F(ExecutorUtilsTest, CrossVerifyInt16) {
  int size = 512;
  std::vector<int16_t> data(size);
  std::mt19937 gen(123);
  std::uniform_int_distribution<int16_t> dis(-1000, 1000);
  for (int i = 0; i < size; ++i) data[i] = dis(gen);

  TensorBuffer buffer = CreateTensorBuffer(data, ElementType::Int16);
  for (bool use_neon : {false, true}) {
    LITERT_ASSERT_OK_AND_ASSIGN(auto max_idx,
                                FindMaxIndex<int16_t>(buffer, use_neon));
    EXPECT_EQ(max_idx, ReferenceFindMaxIndex(data)) << "use_neon=" << use_neon;
  }
}

TEST_F(ExecutorUtilsTest, CrossVerifyInt8) {
  int size = 512;
  std::vector<int8_t> data(size);
  std::mt19937 gen(123);
  std::uniform_int_distribution<int> dis(-100, 100);
  for (int i = 0; i < size; ++i) data[i] = static_cast<int8_t>(dis(gen));

  TensorBuffer buffer = CreateTensorBuffer(data, ElementType::Int8);
  for (bool use_neon : {false, true}) {
    LITERT_ASSERT_OK_AND_ASSIGN(auto max_idx,
                                FindMaxIndex<int8_t>(buffer, use_neon));
    EXPECT_EQ(max_idx, ReferenceFindMaxIndex(data)) << "use_neon=" << use_neon;
  }
}

TEST_F(ExecutorUtilsTest, ApplyGreedySamplingCrossVerify) {
  std::vector<float> data = {0.1f, 0.9f, 0.4f};
  TensorBuffer buffer = CreateTensorBuffer(data, ElementType::Float32);
  for (bool use_neon : {false, true}) {
    LITERT_ASSERT_OK_AND_ASSIGN(auto sample_idx,
                                ApplyGreedySampling(buffer, use_neon));
    EXPECT_EQ(sample_idx, 1) << "use_neon=" << use_neon;
  }
}

#if defined(__x86_64__) || defined(_M_X64)

TEST_F(ExecutorUtilsTest, FindMaxIndexSse2FloatBasic) {
  // 17 elements: 4 SIMD iterations + 1 scalar tail.
  std::vector<float> data = {1.0f,  3.0f, 2.0f,  5.0f, 4.0f, 0.0f,
                             -1.0f, 2.5f, 3.5f,  4.5f, 9.0f, 1.5f,
                             2.0f,  0.5f, -2.0f, 3.0f, 7.0f};
  EXPECT_EQ(FindMaxIndexSse2Float(data.data(), data.size()), 10);
}

TEST_F(ExecutorUtilsTest, FindMaxIndexSse2FloatEdgeCases) {
  // Empty.
  EXPECT_EQ(FindMaxIndexSse2Float(nullptr, 0), 0);

  // Single element.
  std::vector<float> single = {42.0f};
  EXPECT_EQ(FindMaxIndexSse2Float(single.data(), single.size()), 0);

  // Max at start (18 elements: 4 SIMD iterations + 2 scalar tail).
  std::vector<float> start(18, 1.0f);
  start[0] = 10.0f;
  EXPECT_EQ(FindMaxIndexSse2Float(start.data(), start.size()), 0);

  // Max at end.
  std::vector<float> end(18, 1.0f);
  end[17] = 10.0f;
  EXPECT_EQ(FindMaxIndexSse2Float(end.data(), end.size()), 17);

  // Duplicate max returns first occurrence.
  std::vector<float> dup(18, 1.0f);
  dup[5] = 5.0f;
  dup[13] = 5.0f;
  EXPECT_EQ(FindMaxIndexSse2Float(dup.data(), dup.size()), 5);

  // Negative values.
  std::vector<float> neg(18, -5.0f);
  neg[11] = -1.0f;
  EXPECT_EQ(FindMaxIndexSse2Float(neg.data(), neg.size()), 11);
}

TEST_F(ExecutorUtilsTest, FindMaxIndexSse2FloatLarge) {
  int size = 1027;  // Not a multiple of 4 to test scalar tail.
  std::vector<float> data(size);
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dis(-100.0f, 100.0f);
  for (int i = 0; i < size; ++i) data[i] = dis(gen);

  int expected = ReferenceFindMaxIndex(data);
  EXPECT_EQ(FindMaxIndexSse2Float(data.data(), size), expected);

  // Place max at various positions.
  for (int pos : {0, size / 2, size - 1}) {
    std::vector<float> d = data;
    float mx = *std::max_element(d.begin(), d.end());
    d[pos] = mx + 1.0f;
    EXPECT_EQ(FindMaxIndexSse2Float(d.data(), size), pos) << "pos=" << pos;
  }
}

TEST_F(ExecutorUtilsTest, FindMaxIndexSse2Int16Basic) {
  // 35 elements: 4 SIMD iterations + 3 scalar tail.
  std::vector<int16_t> data(35, 0);
  data[27] = 500;
  EXPECT_EQ(FindMaxIndexSse2Int16(data.data(), data.size()), 27);
}

TEST_F(ExecutorUtilsTest, FindMaxIndexSse2Int16EdgeCases) {
  // Empty.
  EXPECT_EQ(FindMaxIndexSse2Int16(nullptr, 0), 0);

  // Single element.
  std::vector<int16_t> single = {42};
  EXPECT_EQ(FindMaxIndexSse2Int16(single.data(), single.size()), 0);

  // Max at start (34 elements: 4 SIMD iterations + 2 scalar tail).
  std::vector<int16_t> start(34, 1);
  start[0] = 1000;
  EXPECT_EQ(FindMaxIndexSse2Int16(start.data(), start.size()), 0);

  // Max at end.
  std::vector<int16_t> end(34, 1);
  end[33] = 1000;
  EXPECT_EQ(FindMaxIndexSse2Int16(end.data(), end.size()), 33);

  // Duplicate max returns first occurrence.
  std::vector<int16_t> dup(34, 1);
  dup[9] = 500;
  dup[25] = 500;
  EXPECT_EQ(FindMaxIndexSse2Int16(dup.data(), dup.size()), 9);

  // Negative values.
  std::vector<int16_t> neg(34, -500);
  neg[20] = -100;
  EXPECT_EQ(FindMaxIndexSse2Int16(neg.data(), neg.size()), 20);

  // Extreme values (34 elements).
  std::vector<int16_t> extreme(34, 0);
  extreme[0] = std::numeric_limits<int16_t>::lowest();
  extreme[17] = std::numeric_limits<int16_t>::max();
  EXPECT_EQ(FindMaxIndexSse2Int16(extreme.data(), extreme.size()), 17);
}

TEST_F(ExecutorUtilsTest, FindMaxIndexSse2Int16Large) {
  int size = 1033;  // Not a multiple of 8 to test scalar tail.
  std::vector<int16_t> data(size);
  std::mt19937 gen(42);
  std::uniform_int_distribution<int16_t> dis(-1000, 1000);
  for (int i = 0; i < size; ++i) data[i] = dis(gen);

  int expected = ReferenceFindMaxIndex(data);
  EXPECT_EQ(FindMaxIndexSse2Int16(data.data(), size), expected);

  // Place max at various positions.
  for (int pos : {0, size / 2, size - 1}) {
    std::vector<int16_t> d = data;
    int16_t mx = *std::max_element(d.begin(), d.end());
    d[pos] = mx + 1;
    EXPECT_EQ(FindMaxIndexSse2Int16(d.data(), size), pos) << "pos=" << pos;
  }
}

TEST_F(ExecutorUtilsTest, FindMaxIndexSse2Int8Basic) {
  // 67 elements: 4 SIMD iterations + 3 scalar tail.
  std::vector<int8_t> data(67, 0);
  data[50] = 100;
  EXPECT_EQ(FindMaxIndexSse2Int8(data.data(), data.size()), 50);
}

TEST_F(ExecutorUtilsTest, FindMaxIndexSse2Int8EdgeCases) {
  // Empty.
  EXPECT_EQ(FindMaxIndexSse2Int8(nullptr, 0), 0);

  // Single element.
  std::vector<int8_t> single = {42};
  EXPECT_EQ(FindMaxIndexSse2Int8(single.data(), single.size()), 0);

  // Max at start (65 elements: 4 SIMD iterations + 1 scalar tail).
  std::vector<int8_t> start(65, 0);
  start[0] = 100;
  EXPECT_EQ(FindMaxIndexSse2Int8(start.data(), start.size()), 0);

  // Max at end.
  std::vector<int8_t> end(65, 0);
  end[64] = 100;
  EXPECT_EQ(FindMaxIndexSse2Int8(end.data(), end.size()), 64);

  // Duplicate max returns first occurrence.
  std::vector<int8_t> dup(65, 1);
  dup[18] = 50;
  dup[45] = 50;
  EXPECT_EQ(FindMaxIndexSse2Int8(dup.data(), dup.size()), 18);

  // Negative values.
  std::vector<int8_t> neg(65, -50);
  neg[40] = -10;
  EXPECT_EQ(FindMaxIndexSse2Int8(neg.data(), neg.size()), 40);

  // Extreme values including signed boundary (65 elements).
  std::vector<int8_t> extreme(65, 0);
  extreme[0] = std::numeric_limits<int8_t>::lowest();
  extreme[33] = std::numeric_limits<int8_t>::max();
  EXPECT_EQ(FindMaxIndexSse2Int8(extreme.data(), extreme.size()), 33);
}

TEST_F(ExecutorUtilsTest, FindMaxIndexSse2Int8Large) {
  int size = 1041;  // Not a multiple of 16 to test scalar tail.
  std::vector<int8_t> data(size);
  std::mt19937 gen(42);
  std::uniform_int_distribution<int> dis(-100, 100);
  for (int i = 0; i < size; ++i) data[i] = static_cast<int8_t>(dis(gen));

  int expected = ReferenceFindMaxIndex(data);
  EXPECT_EQ(FindMaxIndexSse2Int8(data.data(), size), expected);

  // Place max at various positions.
  for (int pos : {0, size / 2, size - 1}) {
    std::vector<int8_t> d = data;
    int8_t mx = *std::max_element(d.begin(), d.end());
    d[pos] = mx + 1;
    EXPECT_EQ(FindMaxIndexSse2Int8(d.data(), size), pos) << "pos=" << pos;
  }
}

#endif  // defined(__x86_64__) || defined(_M_X64)





TEST_F(ExecutorUtilsTest, DequantizeLogitsInt16) {
  std::vector<int16_t> quantized_data = {100, 200, -100, -200};
  float scale = 0.5f;
  int32_t zero_point = 10;

  TensorBuffer src = CreateTensorBuffer(quantized_data, ElementType::Int16);
  TensorBuffer dst =
      CreateTensorBuffer(std::vector<float>(4, 0.0f), ElementType::Float32);

  ASSERT_TRUE(DequantizeLogits(src, dst, scale, zero_point, false).ok());

  auto lock_expected =
      TensorBufferScopedLock::Create<float>(dst, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock_expected.HasValue());
  auto& lock = *lock_expected;

  for (size_t i = 0; i < quantized_data.size(); ++i) {
    float expected =
        scale * (static_cast<float>(quantized_data[i]) - zero_point);
    EXPECT_NEAR(lock.second[i], expected, 1e-5);
  }
}

TEST_F(ExecutorUtilsTest, DequantizeLogitsInt8) {
  std::vector<int8_t> quantized_data = {10, 20, -10, -20};
  float scale = 0.25f;
  int32_t zero_point = -5;

  TensorBuffer src = CreateTensorBuffer(quantized_data, ElementType::Int8);
  TensorBuffer dst =
      CreateTensorBuffer(std::vector<float>(4, 0.0f), ElementType::Float32);

  ASSERT_TRUE(DequantizeLogits(src, dst, scale, zero_point, false).ok());

  auto lock_expected =
      TensorBufferScopedLock::Create<float>(dst, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock_expected.HasValue());
  auto& lock = *lock_expected;

  for (size_t i = 0; i < quantized_data.size(); ++i) {
    float expected =
        scale * (static_cast<float>(quantized_data[i]) - zero_point);
    EXPECT_NEAR(lock.second[i], expected, 1e-5);
  }
}



TEST(ExecutorUtilsQuantizeTest, QuantizeInt16) {
  EXPECT_EQ(Quantize<int16_t>(10.0f, 2.0f, 5), 10);
  EXPECT_EQ(Quantize<int16_t>(9.0f, 2.0f, 5), 10);
  EXPECT_EQ(Quantize<int16_t>(-9.0f, 2.0f, 5), 0);
  EXPECT_EQ(Quantize<int16_t>(100000.0f, 1.0f, 0), 32767);
  EXPECT_EQ(Quantize<int16_t>(-100000.0f, 1.0f, 0), -32768);
}

TEST(ExecutorUtilsQuantizeTest, QuantizeInt8) {
  EXPECT_EQ(Quantize<int8_t>(10.0f, 2.0f, 5), 10);
  EXPECT_EQ(Quantize<int8_t>(9.0f, 2.0f, 5), 10);
  EXPECT_EQ(Quantize<int8_t>(-9.0f, 2.0f, 5), 0);
  EXPECT_EQ(Quantize<int8_t>(1000.0f, 1.0f, 0), 127);
  EXPECT_EQ(Quantize<int8_t>(-1000.0f, 1.0f, 0), -128);
}

TEST(ExecutorUtilsFormatFirstNTest, FormatFirstNEmpty) {
  std::vector<int> empty;
  EXPECT_EQ(FormatFirstN<int>(empty), "[]");
}

TEST(ExecutorUtilsFormatFirstNTest, FormatFirstNLessOrEqualThanLimit) {
  std::vector<int> data = {1, 2, 3, 4, 5};
  EXPECT_EQ(FormatFirstN<int>(data, 5), "[1, 2, 3, 4, 5]");
  EXPECT_EQ(FormatFirstN<int>(data, 10), "[1, 2, 3, 4, 5]");
}

TEST(ExecutorUtilsFormatFirstNTest, FormatFirstNMoreThanLimit) {
  std::vector<int> data = {1, 2, 3, 4, 5, 6};
  EXPECT_EQ(FormatFirstN<int>(data, 3), "[1, 2, 3, ...]");
  EXPECT_EQ(FormatFirstN<int>(data, 5), "[1, 2, 3, 4, 5, ...]");
}

TEST(ExecutorUtilsFormatFirstNTest, FormatFirstNFloat) {
  std::vector<float> data = {1.5f, 2.5f, 3.5f};
  EXPECT_EQ(FormatFirstN<float>(data, 2), "[1.5, 2.5, ...]");
}

TEST_F(ExecutorUtilsTest, DetectUsesRingbuffer_UniformCacheSizesReturnsFalse) {
  absl::flat_hash_map<absl::string_view, TensorBuffer> buffers;
  std::vector<float> data(64, 0.0f);
  TensorBuffer k0 =
      CreateTensorBufferWithDims(data, ElementType::Float32, {1, 1, 16, 4});
  TensorBuffer v0 =
      CreateTensorBufferWithDims(data, ElementType::Float32, {1, 1, 16, 4});
  TensorBuffer k1 =
      CreateTensorBufferWithDims(data, ElementType::Float32, {1, 1, 16, 4});
  TensorBuffer v1 =
      CreateTensorBufferWithDims(data, ElementType::Float32, {1, 1, 16, 4});
  buffers.emplace("kv_cache_k_0", std::move(k0));
  buffers.emplace("kv_cache_v_0", std::move(v0));
  buffers.emplace("kv_cache_k_1", std::move(k1));
  buffers.emplace("kv_cache_v_1", std::move(v1));

  EXPECT_FALSE(DetectUsesRingbuffer(buffers));
}

TEST_F(ExecutorUtilsTest, DetectUsesRingbuffer_MixedCacheSizesReturnsTrue) {
  absl::flat_hash_map<absl::string_view, TensorBuffer> buffers;
  std::vector<float> data_16(64, 0.0f);
  std::vector<float> data_8(32, 0.0f);
  TensorBuffer k0 =
      CreateTensorBufferWithDims(data_16, ElementType::Float32, {1, 1, 16, 4});
  TensorBuffer v0 =
      CreateTensorBufferWithDims(data_16, ElementType::Float32, {1, 1, 16, 4});
  TensorBuffer k1 =
      CreateTensorBufferWithDims(data_8, ElementType::Float32, {1, 1, 8, 4});
  TensorBuffer v1 =
      CreateTensorBufferWithDims(data_8, ElementType::Float32, {1, 1, 8, 4});
  buffers.emplace("kv_cache_k_0", std::move(k0));
  buffers.emplace("kv_cache_v_0", std::move(v0));
  buffers.emplace("kv_cache_k_1", std::move(k1));
  buffers.emplace("kv_cache_v_1", std::move(v1));

  EXPECT_TRUE(DetectUsesRingbuffer(buffers));
}

TEST_F(ExecutorUtilsTest, DetectUsesRingbuffer_MetadataLocalCacheReturnsTrue) {
  absl::flat_hash_map<absl::string_view, TensorBuffer> buffers;
  std::vector<float> data(64, 0.0f);
  TensorBuffer k0 =
      CreateTensorBufferWithDims(data, ElementType::Float32, {1, 1, 16, 4});
  buffers.emplace("kv_cache_k_0", std::move(k0));

  proto::ExecutorMetadata metadata;
  auto* sb = metadata.mutable_llm_executor_metadata()->add_state_buffers();
  sb->set_type(proto::StateBuffer::TYPE_LOCAL_KEY_CACHE);

  EXPECT_TRUE(DetectUsesRingbuffer(buffers, &metadata));
}

TEST_F(ExecutorUtilsTest,
       DetectUsesRingbuffer_MetadataGlobalCacheReturnsFalse) {
  absl::flat_hash_map<absl::string_view, TensorBuffer> buffers;
  std::vector<float> data_16(64, 0.0f);
  std::vector<float> data_8(32, 0.0f);
  TensorBuffer k0 =
      CreateTensorBufferWithDims(data_16, ElementType::Float32, {1, 1, 16, 4});
  TensorBuffer k1 =
      CreateTensorBufferWithDims(data_8, ElementType::Float32, {1, 1, 8, 4});
  buffers.emplace("kv_cache_k_0", std::move(k0));
  buffers.emplace("kv_cache_k_1", std::move(k1));

  proto::ExecutorMetadata metadata;
  auto* sb = metadata.mutable_llm_executor_metadata()->add_state_buffers();
  sb->set_type(proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE);

  // Even though buffer sizes are mixed (16 vs 8), metadata says global, so
  // returns false.
  EXPECT_FALSE(DetectUsesRingbuffer(buffers, &metadata));
}

TEST_F(ExecutorUtilsTest,
       DetectUsesRingbuffer_MetadataNullFallsBackToHeuristic) {
  absl::flat_hash_map<absl::string_view, TensorBuffer> uniform_buffers;
  std::vector<float> data(64, 0.0f);
  uniform_buffers.emplace(
      "kv_cache_k_0",
      CreateTensorBufferWithDims(data, ElementType::Float32, {1, 1, 16, 4}));
  uniform_buffers.emplace(
      "kv_cache_k_1",
      CreateTensorBufferWithDims(data, ElementType::Float32, {1, 1, 16, 4}));

  EXPECT_FALSE(DetectUsesRingbuffer(uniform_buffers, nullptr));

  absl::flat_hash_map<absl::string_view, TensorBuffer> mixed_buffers;
  std::vector<float> data_8(32, 0.0f);
  mixed_buffers.emplace(
      "kv_cache_k_0",
      CreateTensorBufferWithDims(data, ElementType::Float32, {1, 1, 16, 4}));
  mixed_buffers.emplace(
      "kv_cache_k_1",
      CreateTensorBufferWithDims(data_8, ElementType::Float32, {1, 1, 8, 4}));

  EXPECT_TRUE(DetectUsesRingbuffer(mixed_buffers, nullptr));
}

TEST_F(ExecutorUtilsTest, ResolveGraphLayout_Tier3FullMetadata) {
  absl::flat_hash_map<absl::string_view, TensorBuffer> buffers;
  proto::ExecutorMetadata metadata;
  auto* llm_meta = metadata.mutable_llm_executor_metadata();
  auto* sb = llm_meta->add_state_buffers();
  sb->set_type(proto::StateBuffer::TYPE_LOCAL_KEY_CACHE);
  sb->set_minimum_sequence_length(256);
  sb->set_maximum_sequence_length(1024);
  llm_meta->mutable_attention_mask_settings()->set_sliding_window_size(256);

  NpuGraphLayout layout =
      NpuGraphLayout::Resolve(128, 1024, buffers, &metadata);
  EXPECT_EQ(layout.prefill_chunk_size, 128);
  EXPECT_EQ(layout.global_cache_length, 1024);
  EXPECT_TRUE(layout.uses_ringbuffer);
  ASSERT_TRUE(layout.local_cache_length.has_value());
  EXPECT_EQ(*layout.local_cache_length, 256);
  EXPECT_EQ(layout.sliding_window_size, 256);
}

TEST_F(ExecutorUtilsTest,
       ResolveGraphLayout_Tier2PartialMetadataMissingMaskSettings) {
  absl::flat_hash_map<absl::string_view, TensorBuffer> buffers;
  proto::ExecutorMetadata metadata;
  auto* llm_meta = metadata.mutable_llm_executor_metadata();
  auto* sb = llm_meta->add_state_buffers();
  sb->set_type(proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE);
  sb->set_minimum_sequence_length(768);
  sb->set_maximum_sequence_length(2048);

  NpuGraphLayout layout =
      NpuGraphLayout::Resolve(512, 2048, buffers, &metadata);
  EXPECT_EQ(layout.prefill_chunk_size, 512);
  EXPECT_EQ(layout.global_cache_length, 2048);
  EXPECT_TRUE(layout.uses_ringbuffer);
  ASSERT_TRUE(layout.local_cache_length.has_value());
  EXPECT_EQ(*layout.local_cache_length, 768);
  // Default sliding window to local cache length when attention_mask_settings
  // is omitted
  EXPECT_EQ(layout.sliding_window_size, 768);
}

TEST_F(ExecutorUtilsTest, ResolveGraphLayout_Tier1NoMetadataHeuristicFallback) {
  absl::flat_hash_map<absl::string_view, TensorBuffer> buffers;
  std::vector<float> data_global(64, 0.0f);
  std::vector<float> data_local(16, 0.0f);
  buffers.emplace("kv_cache_k_0",
                  CreateTensorBufferWithDims(data_global, ElementType::Float32,
                                             {1, 1, 16, 4}));
  buffers.emplace("kv_cache_k_1",
                  CreateTensorBufferWithDims(data_local, ElementType::Float32,
                                             {1, 1, 4, 4}));

  NpuGraphLayout layout = NpuGraphLayout::Resolve(256, 16, buffers, nullptr);
  EXPECT_EQ(layout.prefill_chunk_size, 256);
  EXPECT_EQ(layout.global_cache_length, 16);
  EXPECT_TRUE(layout.uses_ringbuffer);
  ASSERT_TRUE(layout.local_cache_length.has_value());
  EXPECT_EQ(*layout.local_cache_length, 4);
  EXPECT_EQ(layout.sliding_window_size, 4);
}

TEST_F(ExecutorUtilsTest, ResolveGraphLayout_UniformNoRingbuffer) {
  absl::flat_hash_map<absl::string_view, TensorBuffer> buffers;
  std::vector<float> data(64, 0.0f);
  buffers.emplace(
      "kv_cache_k_0",
      CreateTensorBufferWithDims(data, ElementType::Float32, {1, 1, 16, 4}));
  buffers.emplace(
      "kv_cache_k_1",
      CreateTensorBufferWithDims(data, ElementType::Float32, {1, 1, 16, 4}));

  NpuGraphLayout layout = NpuGraphLayout::Resolve(256, 16, buffers, nullptr);
  EXPECT_EQ(layout.prefill_chunk_size, 256);
  EXPECT_EQ(layout.global_cache_length, 16);
  EXPECT_FALSE(layout.uses_ringbuffer);
  EXPECT_FALSE(layout.local_cache_length.has_value());
  EXPECT_EQ(layout.sliding_window_size, 512);
}

#if defined(LITERT_LM_APPLE_COREAI_ENABLED)
TEST_F(ExecutorUtilsTest, CreateLiteRtNpuOptions_SetsAppleCoreAiOptions) {
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create("dummy_model"));
  ASSERT_OK_AND_ASSIGN(
      auto settings, LlmExecutorSettings::CreateDefault(std::move(model_assets),
                                                        Backend::NPU));
  const std::string cache_dir =
      (std::filesystem::path(::testing::TempDir()) / "aot_npu_cache").string();
  settings.SetCacheDir(cache_dir);

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto options,
      CreateLiteRtNpuOptions(settings, /*is_dynamic_model=*/false));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto& coreai_options,
      options.GetOptions<::litert::apple_coreai::AppleCoreAiOptions>());
  EXPECT_THAT(coreai_options.GetComputeUnit(),
              ::testing::litert::IsOkAndHolds(
                  ::litert::apple_coreai::AppleCoreAiOptions::ComputeUnit::
                      kNeuralEngine));
  EXPECT_THAT(coreai_options.GetModelCacheDirectory(),
              ::testing::litert::IsOkAndHolds(cache_dir));
  EXPECT_THAT(coreai_options.GetKeepModelCache(),
              ::testing::litert::IsOkAndHolds(true));
}
#endif  // defined(LITERT_LM_APPLE_COREAI_ENABLED)

// Builds a drafter-like model with one signature per entry of `signatures`
// (signature key -> context size). Every signature has the inputs
// `activations` [1, 1, 8], `input_pos` [1] (unless `with_input_pos` is false),
// `mask_local` [1, 1, 1, N], `kv_cache_k_0` [1, 1, N, 4] and `kv_cache_v_0`
// [1, 1, 4, N] for context size N, and computes the output `logits` [1, 1, 8]
// as ABS(activations).
std::vector<uint8_t> BuildDrafterModelBuffer(
    const std::vector<std::pair<std::string, int32_t>>& signatures,
    bool with_input_pos = true) {
  flatbuffers::FlatBufferBuilder builder;
  auto opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ABS);
  auto opcodes_vec = builder.CreateVector({opcode});

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;
  for (size_t i = 0; i < signatures.size(); ++i) {
    const int32_t context_size = signatures[i].second;
    auto create_tensor = [&](std::vector<int32_t> dims, tflite::TensorType type,
                             absl::string_view name) {
      return tflite::CreateTensor(
          builder, builder.CreateVector(dims), type,
          /*buffer=*/0, builder.CreateString(name.data(), name.size()));
    };
    auto tensors_vec = builder.CreateVector(
        {create_tensor({1, 1, 8}, tflite::TensorType_FLOAT32, "activations"),
         create_tensor({1}, tflite::TensorType_INT32, "input_pos"),
         create_tensor({1, 1, 1, context_size}, tflite::TensorType_FLOAT32,
                       "mask_local"),
         create_tensor({1, 1, context_size, 4}, tflite::TensorType_FLOAT32,
                       "kv_cache_k_0"),
         create_tensor({1, 1, 4, context_size}, tflite::TensorType_FLOAT32,
                       "kv_cache_v_0"),
         create_tensor({1, 1, 8}, tflite::TensorType_FLOAT32, "logits")});

    std::vector<int32_t> op_inputs = {0};
    std::vector<int32_t> op_outputs = {5};
    auto op = tflite::CreateOperator(builder, /*opcode_index=*/0,
                                     builder.CreateVector(op_inputs),
                                     builder.CreateVector(op_outputs));
    auto ops_vec = builder.CreateVector({op});
    std::vector<int32_t> sg_inputs = {0, 2, 3, 4};
    if (with_input_pos) sg_inputs.insert(sg_inputs.begin() + 1, 1);
    std::vector<int32_t> sg_outputs = {5};
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, tensors_vec, builder.CreateVector(sg_inputs),
        builder.CreateVector(sg_outputs), ops_vec,
        builder.CreateString(signatures[i].first)));

    auto create_map = [&](absl::string_view name, uint32_t tensor_index) {
      return tflite::CreateTensorMap(
          builder, builder.CreateString(name.data(), name.size()),
          tensor_index);
    };
    std::vector<flatbuffers::Offset<tflite::TensorMap>> inputs_map = {
        create_map("activations", 0), create_map("mask_local", 2),
        create_map("kv_cache_k_0", 3), create_map("kv_cache_v_0", 4)};
    if (with_input_pos) inputs_map.push_back(create_map("input_pos", 1));
    auto inputs_map_vec = builder.CreateVector(inputs_map);
    auto outputs_map_vec = builder.CreateVector({create_map("logits", 5)});
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, inputs_map_vec, outputs_map_vec,
        builder.CreateString(signatures[i].first), /*subgraph_index=*/i));
  }

  auto subgraphs_vec = builder.CreateVector(subgraphs);
  auto sig_defs_vec = builder.CreateVector(sig_defs);
  auto buffer = tflite::CreateBuffer(builder);
  auto buffers_vec = builder.CreateVector({buffer});
  auto model =
      tflite::CreateModel(builder, /*version=*/3, opcodes_vec, subgraphs_vec,
                          builder.CreateString("drafter_model"), buffers_vec,
                          /*metadata_buffer=*/0, /*metadata=*/0, sig_defs_vec);
  tflite::FinishModelBuffer(builder, model);
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

RankedTensorType MakeType(ElementType type, const std::vector<int32_t>& dims) {
  ::litert::Dimensions dimensions;
  for (auto d : dims) dimensions.push_back(d);
  return RankedTensorType(type, Layout(std::move(dimensions)));
}

std::vector<int32_t> DimensionsOf(const TensorBuffer& buffer) {
  auto type = buffer.TensorType();
  ABSL_CHECK(type.HasValue());
  auto dims = type->Layout().Dimensions();
  return std::vector<int32_t>(dims.begin(), dims.end());
}

const void* HostAddressOf(const TensorBuffer& buffer) {
  auto lock =
      TensorBufferScopedLock::Create(buffer, TensorBuffer::LockMode::kRead);
  ABSL_CHECK(lock.HasValue());
  return lock->second;
}

// Returns true when both buffers are backed by the same host memory. The
// buffers are locked one after the other as duplicates share a single lock.
bool SharesMemory(const TensorBuffer& a, const TensorBuffer& b) {
  return HostAddressOf(a) == HostAddressOf(b);
}

class DrafterContextTest : public ExecutorUtilsTest {
 protected:
  // Loads `buffer` as a model. The model does not own the bytes, so they are
  // kept alive by the fixture.
  ::litert::Model LoadModel(std::vector<uint8_t> buffer) {
    model_buffers_.push_back(std::move(buffer));
    const std::vector<uint8_t>& stored = model_buffers_.back();
    auto model = ::litert::Model::CreateFromBuffer(
        *env_, ::litert::BufferRef<uint8_t>(stored.data(), stored.size()));
    ABSL_CHECK(model.HasValue()) << model.Error().Message();
    return std::move(*model);
  }

  // A text decoder context group of `context_size` with KV cache buffers
  // matching the drafter model of `BuildDrafterModelBuffer`.
  NpuContextGroup MakeContextGroup(int context_size) {
    NpuContextGroup group;
    group.context_size = context_size;
    group.layout.global_cache_length = context_size;
    std::vector<float> data(context_size * 4, 0.0f);
    group.input_kv_cache_buffers.emplace(
        "kv_cache_k_0", CreateTensorBufferWithDims(data, ElementType::Float32,
                                                   {1, 1, context_size, 4}));
    group.input_kv_cache_buffers.emplace(
        "kv_cache_v_0", CreateTensorBufferWithDims(data, ElementType::Float32,
                                                   {1, 1, 4, context_size}));
    return group;
  }

  std::vector<std::vector<uint8_t>> model_buffers_;
};

TEST_F(DrafterContextTest, ResolveMtpSignaturesPrefersPerContextSignatures) {
  ::litert::Model model =
      LoadModel(BuildDrafterModelBuffer({{"mtp_drafter_cache_640", 640},
                                         {"mtp_drafter_cache_4096", 4096},
                                         {"mask_cache_640", 640},
                                         {"mask", 4096}}));
  EXPECT_EQ(ResolveMtpDrafterSignature(model, 640), "mtp_drafter_cache_640");
  EXPECT_EQ(ResolveMtpDrafterSignature(model, 4096), "mtp_drafter_cache_4096");
  EXPECT_EQ(ResolveMtpMaskSignature(model, 640), "mask_cache_640");
  // Context sizes without a dedicated signature, including the context size 0
  // of dynamic models, resolve to the single-context names.
  EXPECT_EQ(ResolveMtpDrafterSignature(model, 1024), "mtp_drafter");
  EXPECT_EQ(ResolveMtpDrafterSignature(model, 0), "mtp_drafter");
  EXPECT_EQ(ResolveMtpMaskSignature(model, 4096), "mask");
  EXPECT_EQ(ResolveMtpMaskSignature(model, 0), "mask");
}

TEST_F(DrafterContextTest, ResolveMtpSignaturesSingleContextModel) {
  ::litert::Model model =
      LoadModel(BuildDrafterModelBuffer({{"mtp_drafter", 4096}}));
  EXPECT_EQ(ResolveMtpDrafterSignature(model, 4096), "mtp_drafter");
  EXPECT_EQ(ResolveMtpDrafterSignature(model, 640), "mtp_drafter");
  EXPECT_EQ(ResolveMtpMaskSignature(model, 4096), "mask");
}

TEST(IsCompatibleTensorTypeTest, ComparesElementTypeRankAndStaticDimensions) {
  const RankedTensorType static_640 =
      MakeType(ElementType::Float32, {1, 1, 1, 640});
  const RankedTensorType static_4096 =
      MakeType(ElementType::Float32, {1, 1, 1, 4096});
  const RankedTensorType dynamic =
      MakeType(ElementType::Float32, {1, 1, 1, -1});
  const RankedTensorType rank_3 = MakeType(ElementType::Float32, {1, 1, 640});
  const RankedTensorType int8_640 = MakeType(ElementType::Int8, {1, 1, 1, 640});

  EXPECT_TRUE(IsCompatibleTensorType(static_640, static_640));
  EXPECT_FALSE(IsCompatibleTensorType(static_4096, static_640));
  EXPECT_FALSE(IsCompatibleTensorType(static_640, static_4096));
  // A dynamic signature dimension accepts any buffer size, but a static one
  // does not accept a dynamic buffer dimension.
  EXPECT_TRUE(IsCompatibleTensorType(dynamic, static_640));
  EXPECT_TRUE(IsCompatibleTensorType(dynamic, static_4096));
  EXPECT_FALSE(IsCompatibleTensorType(static_640, dynamic));
  EXPECT_FALSE(IsCompatibleTensorType(static_640, rank_3));
  EXPECT_FALSE(IsCompatibleTensorType(static_640, int8_640));
}

TEST_F(DrafterContextTest, CreateBindsOneDrafterSignaturePerContextGroup) {
  ::litert::Model model = LoadModel(BuildDrafterModelBuffer(
      {{"mtp_drafter_cache_640", 640}, {"mtp_drafter_cache_1024", 1024}}));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(640));
  groups.push_back(MakeContextGroup(1024));

  ASSERT_OK_AND_ASSIGN(DrafterContext drafter_context,
                       DrafterContext::Create(*env_, model, groups));

  // Starts out bound to the first context group.
  ASSERT_EQ(drafter_context.context_bindings.size(), 2);
  EXPECT_EQ(drafter_context.context_bindings[0].signature,
            "mtp_drafter_cache_640");
  EXPECT_EQ(drafter_context.context_bindings[1].signature,
            "mtp_drafter_cache_1024");
  EXPECT_EQ(drafter_context.signature, "mtp_drafter_cache_640");
  EXPECT_TRUE(drafter_context.mtp_output_buffers.contains("logits"));

  // KV cache inputs are not allocated by the drafter; the bound ones alias the
  // KV cache buffers of the bound context group.
  EXPECT_FALSE(drafter_context.context_bindings[0].input_buffers.contains(
      "kv_cache_k_0"));
  EXPECT_TRUE(
      SharesMemory(drafter_context.mtp_input_buffers.at("kv_cache_k_0"),
                   groups[0].input_kv_cache_buffers.at("kv_cache_k_0")));
  EXPECT_TRUE(
      SharesMemory(drafter_context.mtp_input_buffers.at("kv_cache_v_0"),
                   groups[0].input_kv_cache_buffers.at("kv_cache_v_0")));
  // Context size dependent inputs get a buffer per context group; the others
  // are shared between the context groups.
  EXPECT_THAT(DimensionsOf(drafter_context.mtp_input_buffers.at("mask_local")),
              ElementsAre(1, 1, 1, 640));
  EXPECT_FALSE(SharesMemory(
      drafter_context.context_bindings[0].input_buffers.at("mask_local"),
      drafter_context.context_bindings[1].input_buffers.at("mask_local")));
  EXPECT_TRUE(SharesMemory(
      drafter_context.context_bindings[0].input_buffers.at("activations"),
      drafter_context.context_bindings[1].input_buffers.at("activations")));
  EXPECT_TRUE(SharesMemory(
      drafter_context.context_bindings[0].input_buffers.at("input_pos"),
      drafter_context.context_bindings[1].input_buffers.at("input_pos")));
  LITERT_EXPECT_OK(drafter_context.mtp_compiled_model.Run(
      drafter_context.signature, drafter_context.mtp_input_buffers,
      drafter_context.mtp_output_buffers));

  // Binding the second context group switches the signature, the KV cache
  // aliases and the context size dependent inputs.
  ASSERT_OK(drafter_context.BindContextGroup(1, groups[1]));
  EXPECT_EQ(drafter_context.signature, "mtp_drafter_cache_1024");
  EXPECT_TRUE(
      SharesMemory(drafter_context.mtp_input_buffers.at("kv_cache_k_0"),
                   groups[1].input_kv_cache_buffers.at("kv_cache_k_0")));
  EXPECT_THAT(DimensionsOf(drafter_context.mtp_input_buffers.at("mask_local")),
              ElementsAre(1, 1, 1, 1024));
  EXPECT_TRUE(SharesMemory(
      drafter_context.mtp_input_buffers.at("activations"),
      drafter_context.context_bindings[0].input_buffers.at("activations")));
  LITERT_EXPECT_OK(drafter_context.mtp_compiled_model.Run(
      drafter_context.signature, drafter_context.mtp_input_buffers,
      drafter_context.mtp_output_buffers));

  // Re-binding picks up re-allocated KV cache buffers of a context group.
  groups[1] = MakeContextGroup(1024);
  ASSERT_OK(drafter_context.BindContextGroup(1, groups[1]));
  EXPECT_TRUE(
      SharesMemory(drafter_context.mtp_input_buffers.at("kv_cache_v_0"),
                   groups[1].input_kv_cache_buffers.at("kv_cache_v_0")));

  EXPECT_THAT(drafter_context.BindContextGroup(2, groups[1]),
              StatusIs(absl::StatusCode::kInternal));
}

TEST_F(DrafterContextTest, CreateSingleContextDrafter) {
  ::litert::Model model =
      LoadModel(BuildDrafterModelBuffer({{"mtp_drafter", 640}}));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(640));

  ASSERT_OK_AND_ASSIGN(DrafterContext drafter_context,
                       DrafterContext::Create(*env_, model, groups));
  EXPECT_EQ(drafter_context.signature, "mtp_drafter");
  EXPECT_TRUE(
      SharesMemory(drafter_context.mtp_input_buffers.at("kv_cache_k_0"),
                   groups[0].input_kv_cache_buffers.at("kv_cache_k_0")));
  LITERT_EXPECT_OK(drafter_context.mtp_compiled_model.Run(
      drafter_context.signature, drafter_context.mtp_input_buffers,
      drafter_context.mtp_output_buffers));
}

// The overload with executor settings compiles the drafter with the NPU
// options of `settings` (`CreateLiteRtNpuOptions`, whose vendor options are
// covered by its own tests) and binds the drafter like the CPU overload. On
// hosts without an NPU, the drafter runs on the CPU fallback.
TEST_F(DrafterContextTest, CreateWithExecutorSettingsBindsContextGroups) {
  ::litert::Model model = LoadModel(BuildDrafterModelBuffer(
      {{"mtp_drafter_cache_640", 640}, {"mtp_drafter_cache_1024", 1024}}));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(640));
  groups.push_back(MakeContextGroup(1024));
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create("dummy_model"));
  ASSERT_OK_AND_ASSIGN(
      auto settings, LlmExecutorSettings::CreateDefault(std::move(model_assets),
                                                        Backend::NPU));

  ASSERT_OK_AND_ASSIGN(DrafterContext drafter_context,
                       DrafterContext::Create(*env_, model, groups, settings,
                                              /*is_dynamic_model=*/false));

  ASSERT_EQ(drafter_context.context_bindings.size(), 2);
  EXPECT_EQ(drafter_context.signature, "mtp_drafter_cache_640");
  EXPECT_TRUE(
      SharesMemory(drafter_context.mtp_input_buffers.at("kv_cache_k_0"),
                   groups[0].input_kv_cache_buffers.at("kv_cache_k_0")));
  LITERT_EXPECT_OK(drafter_context.mtp_compiled_model.Run(
      drafter_context.signature, drafter_context.mtp_input_buffers,
      drafter_context.mtp_output_buffers));

  ASSERT_OK(drafter_context.BindContextGroup(1, groups[1]));
  EXPECT_EQ(drafter_context.signature, "mtp_drafter_cache_1024");
  EXPECT_TRUE(
      SharesMemory(drafter_context.mtp_input_buffers.at("kv_cache_v_0"),
                   groups[1].input_kv_cache_buffers.at("kv_cache_v_0")));
  LITERT_EXPECT_OK(drafter_context.mtp_compiled_model.Run(
      drafter_context.signature, drafter_context.mtp_input_buffers,
      drafter_context.mtp_output_buffers));
}

TEST_F(DrafterContextTest, CreateWithExecutorSettingsRejectsNoContextGroups) {
  ::litert::Model model =
      LoadModel(BuildDrafterModelBuffer({{"mtp_drafter", 640}}));
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create("dummy_model"));
  ASSERT_OK_AND_ASSIGN(
      auto settings, LlmExecutorSettings::CreateDefault(std::move(model_assets),
                                                        Backend::NPU));
  EXPECT_THAT(DrafterContext::Create(*env_, model, /*context_groups=*/{},
                                     settings, /*is_dynamic_model=*/false),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("At least one text decoder context group")));
}

TEST_F(DrafterContextTest, SetInputPosWritesPositionWhenInputExists) {
  ::litert::Model model =
      LoadModel(BuildDrafterModelBuffer({{"mtp_drafter", 640}}));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(640));

  ASSERT_OK_AND_ASSIGN(DrafterContext drafter_context,
                       DrafterContext::Create(*env_, model, groups));
  ASSERT_OK(drafter_context.SetInputPos(42));
  EXPECT_EQ(*static_cast<const int32_t*>(HostAddressOf(
                drafter_context.mtp_input_buffers.at("input_pos"))),
            42);
}

TEST_F(DrafterContextTest, SetInputPosIsNoOpWithoutInputPosInput) {
  // Converters that drop unused inputs leave `input_pos` out of drafters with
  // externalized RoPE and masks.
  ::litert::Model model = LoadModel(BuildDrafterModelBuffer(
      {{"mtp_drafter", 640}}, /*with_input_pos=*/false));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(640));

  ASSERT_OK_AND_ASSIGN(DrafterContext drafter_context,
                       DrafterContext::Create(*env_, model, groups));
  EXPECT_FALSE(drafter_context.mtp_input_buffers.contains("input_pos"));
  EXPECT_OK(drafter_context.SetInputPos(42));
  LITERT_EXPECT_OK(drafter_context.mtp_compiled_model.Run(
      drafter_context.signature, drafter_context.mtp_input_buffers,
      drafter_context.mtp_output_buffers));
}

TEST_F(DrafterContextTest, CreateRejectsDrafterWithoutSignatureForContextSize) {
  ::litert::Model model =
      LoadModel(BuildDrafterModelBuffer({{"mtp_drafter_cache_640", 640}}));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(640));
  groups.push_back(MakeContextGroup(1024));

  EXPECT_THAT(
      DrafterContext::Create(*env_, model, groups),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("neither signature \"mtp_drafter_cache_1024\" nor "
                         "\"mtp_drafter\" for text decoder context size "
                         "1024")));
}

TEST(MissingContextSignatureErrorTest, NamesBothCandidatesForContextSize) {
  EXPECT_THAT(MissingContextSignatureError("MTP drafter model", "mtp_drafter",
                                           "mtp_drafter", 1024),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "MTP drafter model has neither signature "
                       "\"mtp_drafter_cache_1024\" nor \"mtp_drafter\" for "
                       "text decoder context size 1024."));
  // Context size 0 (dynamic models) only ever looks up the base signature.
  EXPECT_THAT(MissingContextSignatureError("MTP auxiliary model", "mask",
                                           "mask", 0),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "MTP auxiliary model has no signature \"mask\" for "
                       "text decoder context size 0."));
  EXPECT_THAT(MissingContextSignatureError("MTP auxiliary model", "mask",
                                           "mask_cache_640", 640),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "MTP auxiliary model has no signature "
                       "\"mask_cache_640\" for text decoder context size "
                       "640."));
}

TEST_F(DrafterContextTest, CreateRejectsKVCacheShapeMismatch) {
  // A single-context drafter built for 4096 tokens cannot attend over the KV
  // cache of a 640 token context group.
  ::litert::Model model =
      LoadModel(BuildDrafterModelBuffer({{"mtp_drafter", 4096}}));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(640));

  EXPECT_THAT(DrafterContext::Create(*env_, model, groups),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("provides shape [1, 1, 640, 4]")));
}

// Builds an MTP auxiliary model with a "rope" signature (`input_pos` [1] ->
// `rope_output_name` [1, 1, 8]) and one mask signature per entry of
// `mask_signatures` (signature key -> context size N, mapping `time_step` [1]
// and optional `input_tokens` [1] to `mask_output_name` [1, 1, 1, N]). Each
// signature casts its scalar int32 position/step input to float32 and adds a
// zero constant of the output shape so the output buffer is filled with the
// scalar input value.
std::vector<uint8_t> BuildMtpAuxModelBuffer(
    const std::vector<std::pair<std::string, int32_t>>& mask_signatures,
    bool with_input_tokens = true,
    absl::string_view rope_output_name = "activations",
    absl::string_view mask_output_name = "mask_local",
    absl::string_view drafter_scan_input_name = "") {
  flatbuffers::FlatBufferBuilder builder;
  auto cast_opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_CAST);
  auto add_opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD);
  auto arg_min_opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ARG_MIN);
  auto opcodes_vec =
      builder.CreateVector({cast_opcode, add_opcode, arg_min_opcode});

  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(builder));  // Buffer 0: empty.
  auto add_zeros_buffer = [&](size_t num_floats) -> uint32_t {
    const std::vector<uint8_t> zero_bytes(num_floats * sizeof(float), 0);
    buffers.push_back(
        tflite::CreateBuffer(builder, builder.CreateVector(zero_bytes)));
    return buffers.size() - 1;
  };
  auto create_tensor = [&](std::vector<int32_t> dims, tflite::TensorType type,
                           uint32_t buffer_idx, absl::string_view name) {
    return tflite::CreateTensor(
        builder, builder.CreateVector(dims), type, buffer_idx,
        builder.CreateString(name.data(), name.size()));
  };
  auto create_map = [&](absl::string_view name, uint32_t tensor_index) {
    return tflite::CreateTensorMap(
        builder, builder.CreateString(name.data(), name.size()), tensor_index);
  };

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;

  // Subgraph 0: "rope".
  {
    const uint32_t zeros_buf = add_zeros_buffer(8);
    auto tensors_vec = builder.CreateVector(
        {create_tensor({1}, tflite::TensorType_INT32, 0, "input_pos"),
         create_tensor({1}, tflite::TensorType_FLOAT32, 0, "pos_f32"),
         create_tensor({1, 1, 8}, tflite::TensorType_FLOAT32, zeros_buf,
                       "rope_zeros"),
         create_tensor({1, 1, 8}, tflite::TensorType_FLOAT32, 0,
                       rope_output_name)});
    auto cast_op = tflite::CreateOperator(builder, /*opcode_index=*/0,
                                          builder.CreateVector<int32_t>({0}),
                                          builder.CreateVector<int32_t>({1}));
    auto add_op = tflite::CreateOperator(builder, /*opcode_index=*/1,
                                         builder.CreateVector<int32_t>({1, 2}),
                                         builder.CreateVector<int32_t>({3}));
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, tensors_vec, builder.CreateVector<int32_t>({0}),
        builder.CreateVector<int32_t>({3}),
        builder.CreateVector({cast_op, add_op}), builder.CreateString("rope")));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector({create_map("input_pos", 0)}),
        builder.CreateVector({create_map(rope_output_name, 3)}),
        builder.CreateString("rope"), /*subgraph_index=*/0));
  }

  // Subgraphs 1..K: mask signatures.
  for (size_t i = 0; i < mask_signatures.size(); ++i) {
    const int32_t context_size = mask_signatures[i].second;
    const uint32_t zeros_buf = add_zeros_buffer(context_size);
    auto tensors_vec = builder.CreateVector(
        {create_tensor({1}, tflite::TensorType_INT32, 0, "time_step"),
         create_tensor({1}, tflite::TensorType_INT32, 0, "input_tokens"),
         create_tensor({1}, tflite::TensorType_FLOAT32, 0, "step_f32"),
         create_tensor({1, 1, 1, context_size}, tflite::TensorType_FLOAT32,
                       zeros_buf, "mask_zeros"),
         create_tensor({1, 1, 1, context_size}, tflite::TensorType_FLOAT32, 0,
                       mask_output_name)});
    auto cast_op = tflite::CreateOperator(builder, /*opcode_index=*/0,
                                          builder.CreateVector<int32_t>({0}),
                                          builder.CreateVector<int32_t>({2}));
    auto add_op = tflite::CreateOperator(builder, /*opcode_index=*/1,
                                         builder.CreateVector<int32_t>({2, 3}),
                                         builder.CreateVector<int32_t>({4}));
    std::vector<int32_t> sg_inputs = {0};
    std::vector<flatbuffers::Offset<tflite::TensorMap>> inputs_map = {
        create_map("time_step", 0)};
    if (with_input_tokens) {
      sg_inputs.push_back(1);
      inputs_map.push_back(create_map("input_tokens", 1));
    }
    const uint32_t subgraph_index = subgraphs.size();
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, tensors_vec, builder.CreateVector(sg_inputs),
        builder.CreateVector<int32_t>({4}),
        builder.CreateVector({cast_op, add_op}),
        builder.CreateString(mask_signatures[i].first)));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector(inputs_map),
        builder.CreateVector({create_map(mask_output_name, 4)}),
        builder.CreateString(mask_signatures[i].first), subgraph_index));
  }

  // Optional "drafter_scan" signature: `draft_token_id` = argmin over the last
  // axis of the [1, 1, 8] input. Argmin (rather than argmax) makes the scan's
  // token distinguishable from greedy sampling over the drafter logits.
  if (!drafter_scan_input_name.empty()) {
    const int32_t kAxis = 2;
    buffers.push_back(tflite::CreateBuffer(
        builder, builder.CreateVector(reinterpret_cast<const uint8_t*>(&kAxis),
                                      sizeof(kAxis))));
    const uint32_t axis_buf = buffers.size() - 1;
    auto tensors_vec = builder.CreateVector(
        {create_tensor({1, 1, 8}, tflite::TensorType_FLOAT32, 0,
                       drafter_scan_input_name),
         create_tensor({1}, tflite::TensorType_INT32, axis_buf, "scan_axis"),
         create_tensor({1, 1}, tflite::TensorType_INT32, 0, "draft_token_id")});
    auto arg_min_op = tflite::CreateOperator(
        builder, /*opcode_index=*/2, builder.CreateVector<int32_t>({0, 1}),
        builder.CreateVector<int32_t>({2}),
        tflite::BuiltinOptions_ArgMinOptions,
        tflite::CreateArgMinOptions(builder, tflite::TensorType_INT32).Union());
    const uint32_t subgraph_index = subgraphs.size();
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, tensors_vec, builder.CreateVector<int32_t>({0}),
        builder.CreateVector<int32_t>({2}), builder.CreateVector({arg_min_op}),
        builder.CreateString("drafter_scan")));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector({create_map(drafter_scan_input_name, 0)}),
        builder.CreateVector({create_map("draft_token_id", 2)}),
        builder.CreateString("drafter_scan"), subgraph_index));
  }

  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, builder.CreateVector(subgraphs),
      builder.CreateString("mtp_aux_model"), builder.CreateVector(buffers),
      /*metadata_buffer=*/0, /*metadata=*/0, builder.CreateVector(sig_defs));
  tflite::FinishModelBuffer(builder, model);
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

TEST_F(DrafterContextTest,
       RunDrafterMaskInvokesExplicitAndDefaultFallbackSignature) {
  const std::vector<uint8_t> aux_buffer =
      BuildMtpAuxModelBuffer({{"mask_cache_640", 640}, {"mask", 640}});
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      ::litert::CompiledModel::Create(
          *env_,
          ::litert::BufferRef<uint8_t>(aux_buffer.data(), aux_buffer.size()),
          ::litert::HwAccelerators::kCpu));

  absl::flat_hash_map<absl::string_view, TensorBuffer> in_buffers;
  absl::flat_hash_map<absl::string_view, TensorBuffer> out_buffers;
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer time_step_buf,
      compiled_model.CreateInputBuffer("mask_cache_640",
                                       MaskSignatures::kMaskInputTimeStep));
  in_buffers.insert_or_assign(MaskSignatures::kMaskInputTimeStep,
                              std::move(time_step_buf));
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer tokens_buf,
      compiled_model.CreateInputBuffer("mask_cache_640",
                                       MaskSignatures::kMaskInputTokens));
  in_buffers.insert_or_assign(MaskSignatures::kMaskInputTokens,
                              std::move(tokens_buf));
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer mask_out_buf,
      compiled_model.CreateOutputBuffer("mask_cache_640", "mask_local"));
  out_buffers.insert_or_assign("mask_local", std::move(mask_out_buf));

  NpuGraphLayout layout;
  layout.global_cache_length = 640;
  ASSERT_OK_AND_ASSIGN(NpuMask mask, NpuMask::CreateForDrafter(
                                         MaskUpdateMethod::kModel,
                                         &compiled_model, std::move(in_buffers),
                                         std::move(out_buffers), &layout));

  ASSERT_OK(mask.SetDecodeInput(/*step=*/7, /*token_id=*/11));
  ASSERT_OK(mask.RunDrafter("mask_cache_640"));
  EXPECT_EQ(*static_cast<const float*>(
                HostAddressOf(mask.Context().decode_output_buffers.at(
                    "mask_local"))),
            7.0f);

  // An empty signature falls back to the single-context "mask" signature.
  ASSERT_OK(mask.SetDecodeInput(/*step=*/13, /*token_id=*/17));
  ASSERT_OK(mask.RunDrafter());
  EXPECT_EQ(*static_cast<const float*>(
                HostAddressOf(mask.Context().decode_output_buffers.at(
                    "mask_local"))),
            13.0f);
}

TEST_F(DrafterContextTest,
       DrafterAuxContextBindsMaskSignaturesAndRealiasesOutputsAcrossGroups) {
  ::litert::Model drafter_model = LoadModel(BuildDrafterModelBuffer(
      {{"mtp_drafter_cache_640", 640}, {"mtp_drafter_cache_1024", 1024}}));
  ::litert::Model aux_model = LoadModel(BuildMtpAuxModelBuffer(
      {{"mask_cache_640", 640}, {"mask_cache_1024", 1024}}));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(640));
  groups.push_back(MakeContextGroup(1024));

  ASSERT_OK_AND_ASSIGN(DrafterContext drafter_context,
                       DrafterContext::Create(*env_, drafter_model, groups));
  ASSERT_OK_AND_ASSIGN(
      DrafterAuxContext drafter_aux_context,
      DrafterAuxContext::Create(*env_, aux_model, drafter_context, groups,
                                MaskUpdateMethod::kModel));

  EXPECT_THAT(drafter_aux_context.mask_signatures,
              ElementsAre("mask_cache_640", "mask_cache_1024"));
  EXPECT_EQ(drafter_aux_context.mask_signature, "mask_cache_640");
  EXPECT_TRUE(SharesMemory(
      drafter_aux_context.drafter_rope.Context().decode_output_buffers.at(
          "activations"),
      drafter_context.mtp_input_buffers.at("activations")));
  EXPECT_TRUE(SharesMemory(
      drafter_aux_context.drafter_mask.Context().decode_output_buffers.at(
          "mask_local"),
      drafter_context.context_bindings[0].input_buffers.at("mask_local")));

  ASSERT_OK(drafter_aux_context.drafter_rope.SetDecodePosition(19));
  ASSERT_OK(drafter_aux_context.drafter_rope.RunDrafter());
  EXPECT_EQ(*static_cast<const float*>(HostAddressOf(
                drafter_context.mtp_input_buffers.at("activations"))),
            19.0f);

  ASSERT_OK(drafter_aux_context.drafter_mask.SetDecodeInput(23, 0));
  ASSERT_OK(drafter_aux_context.drafter_mask.RunDrafter(
      drafter_aux_context.mask_signature));
  EXPECT_EQ(*static_cast<const float*>(HostAddressOf(
                drafter_context.mtp_input_buffers.at("mask_local"))),
            23.0f);

  // Switching to the second context group updates the active mask signature,
  // re-points the mask output at the 1024-token drafter mask input buffer, and
  // updates the layout pointer used by kWH mask generation.
  ASSERT_OK(drafter_context.BindContextGroup(1, groups[1]));
  ASSERT_OK(drafter_aux_context.BindContextGroup(
      1, groups[1], drafter_context.mtp_input_buffers));
  EXPECT_EQ(drafter_aux_context.mask_signature, "mask_cache_1024");
  EXPECT_TRUE(SharesMemory(
      drafter_aux_context.drafter_mask.Context().decode_output_buffers.at(
          "mask_local"),
      drafter_context.context_bindings[1].input_buffers.at("mask_local")));
  ASSERT_OK(drafter_aux_context.drafter_mask.SetDecodeInput(31, 0));
  ASSERT_OK(drafter_aux_context.drafter_mask.RunDrafter(
      drafter_aux_context.mask_signature));
  EXPECT_EQ(*static_cast<const float*>(HostAddressOf(
                drafter_context.mtp_input_buffers.at("mask_local"))),
            31.0f);
}

TEST_F(DrafterContextTest,
       DrafterAuxContextToleratesOmittedInputTokensInMaskSignature) {
  ::litert::Model drafter_model =
      LoadModel(BuildDrafterModelBuffer({{"mtp_drafter", 640}}));
  ::litert::Model aux_model = LoadModel(
      BuildMtpAuxModelBuffer({{"mask", 640}}, /*with_input_tokens=*/false));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(640));

  ASSERT_OK_AND_ASSIGN(DrafterContext drafter_context,
                       DrafterContext::Create(*env_, drafter_model, groups));
  ASSERT_OK_AND_ASSIGN(
      DrafterAuxContext drafter_aux_context,
      DrafterAuxContext::Create(*env_, aux_model, drafter_context, groups,
                                MaskUpdateMethod::kModel));
  EXPECT_FALSE(drafter_aux_context.drafter_mask.Context()
                   .decode_input_buffers.contains("input_tokens"));
  ASSERT_OK(drafter_aux_context.drafter_mask.SetDecodeInput(11, 99));
  ASSERT_OK(drafter_aux_context.drafter_mask.RunDrafter(
      drafter_aux_context.mask_signature));
  EXPECT_EQ(*static_cast<const float*>(HostAddressOf(
                drafter_context.mtp_input_buffers.at("mask_local"))),
            11.0f);
}

TEST_F(DrafterContextTest,
       DrafterAuxContextRejectsMismatchedRopeOrMaskOutputs) {
  ::litert::Model drafter_model = LoadModel(BuildDrafterModelBuffer(
      {{"mtp_drafter_cache_640", 640}, {"mtp_drafter_cache_1024", 1024}}));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(640));
  groups.push_back(MakeContextGroup(1024));
  ASSERT_OK_AND_ASSIGN(DrafterContext drafter_context,
                       DrafterContext::Create(*env_, drafter_model, groups));

  // Missing RoPE output in the drafter inputs.
  ::litert::Model bad_rope_aux = LoadModel(BuildMtpAuxModelBuffer(
      {{"mask_cache_640", 640}, {"mask_cache_1024", 1024}},
      /*with_input_tokens=*/true, /*rope_output_name=*/"unknown_rope_out"));
  EXPECT_THAT(DrafterAuxContext::Create(*env_, bad_rope_aux, drafter_context,
                                        groups, MaskUpdateMethod::kModel),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has no input \"unknown_rope_out\"")));

  // Missing mask output in the drafter inputs.
  ::litert::Model bad_mask_name_aux = LoadModel(BuildMtpAuxModelBuffer(
      {{"mask_cache_640", 640}, {"mask_cache_1024", 1024}},
      /*with_input_tokens=*/true, /*rope_output_name=*/"activations",
      /*mask_output_name=*/"unknown_mask_out"));
  EXPECT_THAT(
      DrafterAuxContext::Create(*env_, bad_mask_name_aux, drafter_context,
                                groups, MaskUpdateMethod::kModel),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("has no input \"unknown_mask_out\"")));

  // Single-context mask signature whose output shape only matches 640 fails
  // validation against the 1024 context group.
  ::litert::Model bad_mask_shape_aux =
      LoadModel(BuildMtpAuxModelBuffer({{"mask", 640}}));
  EXPECT_THAT(
      DrafterAuxContext::Create(*env_, bad_mask_shape_aux, drafter_context,
                                groups, MaskUpdateMethod::kModel),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("produces \"mask_local\" with shape [1, 1, 1, 640] "
                         "but MTP drafter signature \"mtp_drafter_cache_1024\" "
                         "expects shape [1, 1, 1, 1024]")));
}

TEST_F(ExecutorUtilsTest, ResolveGraphLayout_Gemma4_12bAttentionMaskTypes) {
  // Mirrors the attention_mask_settings of the Gemma4 12B executor metadata:
  // causal global layers and vision-bidirectional local (ring buffer) layers.
  absl::flat_hash_map<absl::string_view, TensorBuffer> buffers;
  proto::ExecutorMetadata metadata;
  auto* llm_meta = metadata.mutable_llm_executor_metadata();
  auto* sb = llm_meta->add_state_buffers();
  sb->set_type(proto::StateBuffer::TYPE_LOCAL_KEY_CACHE);
  sb->set_minimum_sequence_length(1024);
  sb->set_maximum_sequence_length(1024);
  auto* mask_settings = llm_meta->mutable_attention_mask_settings();
  mask_settings->set_attention_mask_type(proto::ATTENTION_MASK_TYPE_CAUSAL);
  mask_settings->set_local_attention_mask_type(
      proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL);
  mask_settings->set_sliding_window_size(1024);

  NpuGraphLayout layout =
      NpuGraphLayout::Resolve(1024, 16383, buffers, &metadata);
  EXPECT_TRUE(layout.uses_ringbuffer);
  EXPECT_EQ(layout.sliding_window_size, 1024);
  EXPECT_EQ(layout.global_mask_type, proto::ATTENTION_MASK_TYPE_CAUSAL);
  EXPECT_EQ(layout.local_mask_type,
            proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL);
}

TEST_F(ExecutorUtilsTest,
       ResolveGraphLayout_LocalMaskTypeDefaultsToGlobalMaskType) {
  absl::flat_hash_map<absl::string_view, TensorBuffer> buffers;
  proto::ExecutorMetadata metadata;
  metadata.mutable_llm_executor_metadata()
      ->mutable_attention_mask_settings()
      ->set_attention_mask_type(proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL);

  NpuGraphLayout layout =
      NpuGraphLayout::Resolve(128, 1024, buffers, &metadata);
  EXPECT_EQ(layout.global_mask_type, proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL);
  EXPECT_EQ(layout.local_mask_type, proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL);
}

TEST_F(ExecutorUtilsTest, ResolveGraphLayout_MaskTypesDefaultToCausal) {
  absl::flat_hash_map<absl::string_view, TensorBuffer> buffers;
  NpuGraphLayout layout = NpuGraphLayout::Resolve(128, 1024, buffers, nullptr);
  EXPECT_EQ(layout.global_mask_type, proto::ATTENTION_MASK_TYPE_CAUSAL);
  EXPECT_EQ(layout.local_mask_type, proto::ATTENTION_MASK_TYPE_CAUSAL);
}

void SetFirstFloat(TensorBuffer& buffer, float value) {
  auto lock =
      TensorBufferScopedLock::Create(buffer, TensorBuffer::LockMode::kWrite);
  ABSL_CHECK(lock.HasValue());
  static_cast<float*>(lock->second)[0] = value;
}

float GetFirstFloat(const TensorBuffer& buffer) {
  return *static_cast<const float*>(HostAddressOf(buffer));
}

}  // namespace

// Gives the tests access to the private warm-up functions of
// LlmLiteRtNpuCompiledModelExecutor.
class LlmLiteRtNpuWarmupTest : public DrafterContextTest {
 protected:
  static absl::Status WarmupInference(
      ::litert::CompiledModel& text_decoder_compiled_model,
      std::vector<NpuContextGroup>& context_groups,
      ::litert::CompiledModel& compiled_model_auxiliary) {
    InferenceContext rope_inference_context;
    InferenceContext mask_inference_context;
    InferenceContext cache_update_inference_context;
    return LlmLiteRtNpuCompiledModelExecutor::WarmupInference(
        text_decoder_compiled_model, context_groups, compiled_model_auxiliary,
        rope_inference_context, mask_inference_context,
        cache_update_inference_context);
  }

  static absl::Status WarmupDrafterInference(
      DrafterContext& drafter_context, DrafterAuxContext& drafter_aux_context,
      absl::Span<const NpuContextGroup> context_groups) {
    return LlmLiteRtNpuCompiledModelExecutor::WarmupDrafterInference(
        drafter_context, drafter_aux_context, context_groups);
  }
};

namespace {

TEST_F(LlmLiteRtNpuWarmupTest, WarmupInferenceOnlyRunsFirstContextGroup) {
  // The text decoder only has the signatures of the 640 context group: running
  // any of the 1024 context group's signatures would fail.
  const std::vector<uint8_t> decoder_buffer = BuildDrafterModelBuffer(
      {{"prefill_640", 640}, {"decode_640", 640}});
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto decoder, ::litert::CompiledModel::Create(
                        *env_,
                        ::litert::BufferRef<uint8_t>(decoder_buffer.data(),
                                                     decoder_buffer.size()),
                        ::litert::HwAccelerators::kCpu));
  const std::vector<uint8_t> aux_buffer = BuildMtpAuxModelBuffer({});
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto aux, ::litert::CompiledModel::Create(
                    *env_,
                    ::litert::BufferRef<uint8_t>(aux_buffer.data(),
                                                 aux_buffer.size()),
                    ::litert::HwAccelerators::kCpu));

  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(640));
  groups.push_back(MakeContextGroup(1024));
  groups[0].prefill_signatures.prefill = "prefill_640";
  groups[0].decode_signature = "decode_640";
  groups[1].prefill_signatures.prefill = "prefill_1024";
  groups[1].decode_signature = "decode_1024";
  // The auxiliary model has none of the groups' auxiliary signatures, so their
  // warm-up is skipped.
  for (NpuContextGroup& group : groups) {
    const std::string suffix = absl::StrCat("_", group.context_size);
    group.prefill_signatures.rope = absl::StrCat("prefill_rope", suffix);
    group.prefill_signatures.mask = absl::StrCat("prefill_mask", suffix);
    group.prefill_signatures.cache_update =
        absl::StrCat("prefill_cache_update", suffix);
    group.decode_aux_signatures.rope = absl::StrCat("decode_rope", suffix);
    group.decode_aux_signatures.mask = absl::StrCat("decode_mask", suffix);
    group.decode_aux_signatures.cache_update =
        absl::StrCat("decode_cache_update", suffix);
    group.verify_signature = absl::StrCat("verify", suffix);
  }
  ASSERT_FALSE(decoder.FindSignature(groups[1].prefill_signatures.prefill));
  ASSERT_FALSE(decoder.FindSignature(groups[1].decode_signature));

  InferenceContext& context = groups[0].text_decoder_inference_context;
  for (absl::string_view name : {"activations", "input_pos", "mask_local"}) {
    LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer prefill_in,
                                decoder.CreateInputBuffer("prefill_640", name));
    context.prefill_input_buffers.insert_or_assign(name, std::move(prefill_in));
    LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer decode_in,
                                decoder.CreateInputBuffer("decode_640", name));
    context.decode_input_buffers.insert_or_assign(name, std::move(decode_in));
  }
  for (absl::string_view name : {"kv_cache_k_0", "kv_cache_v_0"}) {
    LITERT_ASSERT_OK_AND_ASSIGN(
        TensorBuffer prefill_kv,
        groups[0].input_kv_cache_buffers.at(name).Duplicate());
    context.prefill_input_buffers.insert_or_assign(name, std::move(prefill_kv));
    LITERT_ASSERT_OK_AND_ASSIGN(
        TensorBuffer decode_kv,
        groups[0].input_kv_cache_buffers.at(name).Duplicate());
    context.decode_input_buffers.insert_or_assign(name, std::move(decode_kv));
  }
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer prefill_logits,
      decoder.CreateOutputBuffer("prefill_640", "logits"));
  context.prefill_output_buffers.insert_or_assign("logits",
                                                  std::move(prefill_logits));
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer decode_logits,
      decoder.CreateOutputBuffer("decode_640", "logits"));
  context.decode_output_buffers.insert_or_assign("logits",
                                                 std::move(decode_logits));
  SetFirstFloat(context.prefill_input_buffers.at("activations"), -2.0f);
  SetFirstFloat(context.decode_input_buffers.at("activations"), -3.0f);

  ASSERT_OK(WarmupInference(decoder, groups, aux));

  // The 640 context group's prefill and decode signatures ran.
  EXPECT_EQ(GetFirstFloat(context.prefill_output_buffers.at("logits")), 2.0f);
  EXPECT_EQ(GetFirstFloat(context.decode_output_buffers.at("logits")), 3.0f);
}

TEST_F(LlmLiteRtNpuWarmupTest, WarmupDrafterInferenceOnlyRunsFirstContextGroup) {
  ::litert::Model drafter_model = LoadModel(BuildDrafterModelBuffer(
      {{"mtp_drafter_cache_640", 640}, {"mtp_drafter_cache_1024", 1024}}));
  ::litert::Model aux_model = LoadModel(BuildMtpAuxModelBuffer(
      {{"mask_cache_640", 640}, {"mask_cache_1024", 1024}}));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(640));
  groups.push_back(MakeContextGroup(1024));
  ASSERT_OK_AND_ASSIGN(DrafterContext drafter_context,
                       DrafterContext::Create(*env_, drafter_model, groups));
  ASSERT_OK_AND_ASSIGN(
      DrafterAuxContext drafter_aux_context,
      DrafterAuxContext::Create(*env_, aux_model, drafter_context, groups,
                                MaskUpdateMethod::kModel));

  // The mask signatures write the time step into the drafter's mask input of
  // their context group.
  SetFirstFloat(
      drafter_context.context_bindings[0].input_buffers.at("mask_local"), -1);
  SetFirstFloat(
      drafter_context.context_bindings[1].input_buffers.at("mask_local"), -1);
  ASSERT_OK(drafter_aux_context.drafter_mask.SetDecodeInput(7, 0));

  ASSERT_OK(WarmupDrafterInference(drafter_context, drafter_aux_context,
                                   groups));

  // Only the 640 context group's mask ran, and the drafter stays bound to it.
  EXPECT_EQ(GetFirstFloat(drafter_context.context_bindings[0].input_buffers.at(
                "mask_local")),
            7.0f);
  EXPECT_EQ(GetFirstFloat(drafter_context.context_bindings[1].input_buffers.at(
                "mask_local")),
            -1.0f);
  EXPECT_EQ(drafter_context.signature, "mtp_drafter_cache_640");
  EXPECT_EQ(drafter_aux_context.mask_signature, "mask_cache_640");
}

TEST(NeedsVisionAlignedPrefillChunksTest, OnlyForVisionBidirectionalMasks) {
  NpuGraphLayout layout;
  EXPECT_FALSE(NeedsVisionAlignedPrefillChunks(layout));

  layout.local_mask_type = proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL;
  EXPECT_TRUE(NeedsVisionAlignedPrefillChunks(layout));

  layout.local_mask_type = proto::ATTENTION_MASK_TYPE_CAUSAL;
  layout.global_mask_type = proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL;
  EXPECT_TRUE(NeedsVisionAlignedPrefillChunks(layout));

  layout.global_mask_type = proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL;
  EXPECT_FALSE(NeedsVisionAlignedPrefillChunks(layout));
}

constexpr int kTextToken = 7;
constexpr int kVisionToken = ExecutorVisionData::kSpecialToken;
// A pending input token from the previous prefill or decode step.
constexpr std::optional<int> kPendingText = kTextToken;
constexpr std::optional<int> kNoPending = std::nullopt;

// Builds token ids from (token, count) segments.
std::vector<int> MakeIds(const std::vector<std::pair<int, int>>& segments) {
  std::vector<int> ids;
  for (const auto& [token, count] : segments) {
    ids.insert(ids.end(), count, token);
  }
  return ids;
}

std::vector<int> GroupSizes(
    const std::vector<std::pair<std::string, int>>& work_groups) {
  std::vector<int> sizes;
  for (const auto& [signature, size] : work_groups) {
    sizes.push_back(size);
  }
  return sizes;
}

// Returns, for each work group, the indices into the ids of the tokens its
// prefill chunk processes, as `PrefillInternal` does: the pending input token
// (index -1 before the first work group) followed by all but the last id of
// the work group, which becomes the next pending input token.
std::vector<std::vector<int>> ProcessedIdIndices(
    const std::vector<std::pair<std::string, int>>& work_groups,
    std::optional<int> pending_token_id) {
  std::vector<std::vector<int>> chunks;
  int next_id = 0;
  std::optional<int> pending_index =
      pending_token_id.has_value() ? std::optional<int>(-1) : std::nullopt;
  for (const auto& [signature, size] : work_groups) {
    std::vector<int> chunk;
    if (pending_index.has_value()) {
      chunk.push_back(*pending_index);
    }
    for (int i = next_id; i < next_id + size - 1; ++i) {
      chunk.push_back(i);
    }
    pending_index = next_id + size - 1;
    next_id += size;
    chunks.push_back(std::move(chunk));
  }
  return chunks;
}

// Returns the index of the chunk that processes each vision token of `ids`
// (or -1 if no chunk processes it).
std::vector<int> ChunkOfEachVisionToken(
    const std::vector<int>& ids,
    const std::vector<std::vector<int>>& processed_id_indices) {
  std::vector<int> chunk_of_id(ids.size(), -1);
  for (int c = 0; c < processed_id_indices.size(); ++c) {
    for (const int index : processed_id_indices[c]) {
      if (index >= 0) {
        chunk_of_id[index] = c;
      }
    }
  }
  std::vector<int> result;
  for (int i = 0; i < ids.size(); ++i) {
    if (ids[i] == kVisionToken) {
      result.push_back(chunk_of_id[i]);
    }
  }
  return result;
}

const SortedPrefillSignatureMap& Prefill128() {
  static const auto* const kMap =
      new SortedPrefillSignatureMap({{128, "prefill_128"}});
  return *kMap;
}

TEST(PlanVisionAlignedPrefillWorkGroupsTest, TextOnlyUsesFullChunks) {
  const std::vector<int> ids = MakeIds({{kTextToken, 300}});
  for (const std::optional<int> pending_token_id : {kPendingText, kNoPending}) {
    ASSERT_OK_AND_ASSIGN(auto work_groups,
                         PlanVisionAlignedPrefillWorkGroups(Prefill128(), ids,
                                                            pending_token_id));
    EXPECT_THAT(GroupSizes(work_groups), ElementsAre(128, 128, 44));
    for (const auto& [signature, size] : work_groups) {
      EXPECT_EQ(signature, "prefill_128");
    }
  }
}

TEST(PlanVisionAlignedPrefillWorkGroupsTest,
     ImageAcrossChunkBoundaryStartsNewChunk) {
  // 100 text tokens, a 70-token image and 50 text tokens: with full 128-token
  // chunks, the image would be split after 27 or 28 of its tokens.
  const std::vector<int> ids =
      MakeIds({{kTextToken, 100}, {kVisionToken, 70}, {kTextToken, 50}});

  // With a pending token, the first chunk processes it and ids 0 to 99.
  ASSERT_OK_AND_ASSIGN(auto with_pending, PlanVisionAlignedPrefillWorkGroups(
                                              Prefill128(), ids, kPendingText));
  EXPECT_THAT(GroupSizes(with_pending), ElementsAre(101, 119));
  EXPECT_THAT(ChunkOfEachVisionToken(
                  ids, ProcessedIdIndices(with_pending, kPendingText)),
              Each(1));

  // Without a pending token, the first chunk processes ids 0 to 99 and leaves
  // id 100 (the first image token) pending for the second chunk.
  ASSERT_OK_AND_ASSIGN(
      auto without_pending,
      PlanVisionAlignedPrefillWorkGroups(Prefill128(), ids, kNoPending));
  EXPECT_THAT(GroupSizes(without_pending), ElementsAre(101, 119));
  EXPECT_THAT(ChunkOfEachVisionToken(
                  ids, ProcessedIdIndices(without_pending, kNoPending)),
              Each(1));
}

TEST(PlanVisionAlignedPrefillWorkGroupsTest, ImageEndingAtChunkEndIsUnchanged) {
  // With a pending token, the first chunk processes it and ids 0 to 126: the
  // image (ids 57 to 126) ends exactly with the chunk.
  const std::vector<int> ids =
      MakeIds({{kTextToken, 57}, {kVisionToken, 70}, {kTextToken, 50}});
  ASSERT_OK_AND_ASSIGN(auto work_groups, PlanVisionAlignedPrefillWorkGroups(
                                             Prefill128(), ids, kPendingText));
  EXPECT_THAT(GroupSizes(work_groups), ElementsAre(128, 49));
  EXPECT_THAT(ChunkOfEachVisionToken(
                  ids, ProcessedIdIndices(work_groups, kPendingText)),
              Each(0));
}

TEST(PlanVisionAlignedPrefillWorkGroupsTest, ImageLongerThanChunkIsSplit) {
  const std::vector<int> ids =
      MakeIds({{kTextToken, 20}, {kVisionToken, 280}, {kTextToken, 20}});
  ASSERT_OK_AND_ASSIGN(auto work_groups, PlanVisionAlignedPrefillWorkGroups(
                                             Prefill128(), ids, kPendingText));
  // The same chunks as without the image.
  EXPECT_THAT(GroupSizes(work_groups), ElementsAre(128, 128, 64));
}

TEST(PlanVisionAlignedPrefillWorkGroupsTest, AlignsEachImage) {
  const std::vector<int> ids = MakeIds({{kTextToken, 100},
                                        {kVisionToken, 70},
                                        {kTextToken, 20},
                                        {kVisionToken, 70},
                                        {kTextToken, 10}});
  ASSERT_OK_AND_ASSIGN(auto work_groups, PlanVisionAlignedPrefillWorkGroups(
                                             Prefill128(), ids, kPendingText));
  // Chunk 0: pending + ids [0, 100). Chunk 1: ids [100, 190) (the first image
  // and the text after it); the second image (ids [190, 260)) would not fit,
  // so it starts chunk 2.
  EXPECT_THAT(GroupSizes(work_groups), ElementsAre(101, 90, 79));
  EXPECT_THAT(ChunkOfEachVisionToken(
                  ids, ProcessedIdIndices(work_groups, kPendingText)),
              ElementsAreArray(MakeIds({{1, 70}, {2, 70}})));
}

TEST(PlanVisionAlignedPrefillWorkGroupsTest,
     PendingVisionTokenBelongsToFollowingImage) {
  // The previous step left the first token of an image pending, e.g. because
  // the image was longer than the remaining space of a split input. It is
  // processed first, so the image is 1 + 69 tokens long and starts the first
  // chunk: it cannot move and fits.
  const std::vector<int> ids = MakeIds({{kVisionToken, 69}, {kTextToken, 100}});
  ASSERT_OK_AND_ASSIGN(auto work_groups, PlanVisionAlignedPrefillWorkGroups(
                                             Prefill128(), ids, kVisionToken));
  EXPECT_THAT(GroupSizes(work_groups), ElementsAre(128, 41));
  EXPECT_THAT(ChunkOfEachVisionToken(
                  ids, ProcessedIdIndices(work_groups, kVisionToken)),
              Each(0));
}

TEST(PlanVisionAlignedPrefillWorkGroupsTest, UsesSmallestFittingSignature) {
  const SortedPrefillSignatureMap prefill_signature_map = {
      {1024, "prefill_1024"}, {128, "prefill_128"}};
  const std::vector<int> ids =
      MakeIds({{kTextToken, 1000}, {kVisionToken, 280}, {kTextToken, 20}});
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       PlanVisionAlignedPrefillWorkGroups(prefill_signature_map,
                                                          ids, kPendingText));
  EXPECT_THAT(work_groups,
              ElementsAre(std::pair<std::string, int>("prefill_1024", 1001),
                          std::pair<std::string, int>("prefill_1024", 299)));
  EXPECT_THAT(ChunkOfEachVisionToken(
                  ids, ProcessedIdIndices(work_groups, kPendingText)),
              Each(1));

  const std::vector<int> short_ids =
      MakeIds({{kTextToken, 20}, {kVisionToken, 70}, {kTextToken, 20}});
  ASSERT_OK_AND_ASSIGN(auto short_work_groups,
                       PlanVisionAlignedPrefillWorkGroups(
                           prefill_signature_map, short_ids, kPendingText));
  EXPECT_THAT(short_work_groups,
              ElementsAre(std::pair<std::string, int>("prefill_128", 110)));
}

TEST(PlanVisionAlignedPrefillWorkGroupsTest, SingleId) {
  ASSERT_OK_AND_ASSIGN(auto with_pending,
                       PlanVisionAlignedPrefillWorkGroups(
                           Prefill128(), {kTextToken}, kPendingText));
  EXPECT_THAT(GroupSizes(with_pending), ElementsAre(1));
  ASSERT_OK_AND_ASSIGN(auto without_pending,
                       PlanVisionAlignedPrefillWorkGroups(
                           Prefill128(), {kTextToken}, kNoPending));
  EXPECT_THAT(GroupSizes(without_pending), ElementsAre(1));
}

TEST(PlanVisionAlignedPrefillWorkGroupsTest, RejectsInvalidInputs) {
  EXPECT_THAT(
      PlanVisionAlignedPrefillWorkGroups(Prefill128(), {}, kPendingText),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PlanVisionAlignedPrefillWorkGroups(SortedPrefillSignatureMap(),
                                                 {kTextToken}, kPendingText),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

// Random prompts with images that fit in a chunk: every image is processed by
// a single chunk, every chunk fits its signature, and the work groups cover
// all ids.
TEST(PlanVisionAlignedPrefillWorkGroupsTest,
     RandomPromptsKeepImagesInOneChunk) {
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> text_length(1, 300);
  std::uniform_int_distribution<int> image_length(1, 128);
  std::uniform_int_distribution<int> num_images(0, 4);
  for (int trial = 0; trial < 500; ++trial) {
    std::vector<std::pair<int, int>> segments = {
        {kTextToken, text_length(rng)}};
    std::vector<int> image_lengths;
    for (int i = num_images(rng); i > 0; --i) {
      image_lengths.push_back(image_length(rng));
      segments.push_back({kVisionToken, image_lengths.back()});
      segments.push_back({kTextToken, text_length(rng)});
    }
    const std::vector<int> ids = MakeIds(segments);
    const std::optional<int> pending_token_id =
        trial % 2 == 0 ? kPendingText : kNoPending;
    ASSERT_OK_AND_ASSIGN(auto work_groups,
                         PlanVisionAlignedPrefillWorkGroups(Prefill128(), ids,
                                                            pending_token_id));

    int total = 0;
    for (const auto& [signature, size] : work_groups) {
      EXPECT_GT(size, 0);
      EXPECT_LE(size, 128);
      total += size;
    }
    EXPECT_EQ(total, ids.size());
    const auto processed = ProcessedIdIndices(work_groups, pending_token_id);
    for (const auto& chunk : processed) {
      EXPECT_LE(chunk.size(), 128);
    }
    const std::vector<int> chunks = ChunkOfEachVisionToken(ids, processed);
    int offset = 0;
    for (const int length : image_lengths) {
      for (int i = 1; i < length; ++i) {
        EXPECT_EQ(chunks[offset + i], chunks[offset])
            << "trial " << trial << ": image split across chunks";
      }
      offset += length;
    }
  }
}

TEST(GetNpuPrefillWorkGroupsTest, AlignsOnlyForVisionMasksAndImages) {
  const std::vector<int> image_ids =
      MakeIds({{kTextToken, 100}, {kVisionToken, 70}, {kTextToken, 50}});
  const std::vector<int> text_ids = MakeIds({{kTextToken, 220}});
  NpuGraphLayout causal_layout;
  NpuGraphLayout vision_layout;
  vision_layout.local_mask_type =
      proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL;

  // Causal masks: the image may be split, as the chunking does not matter.
  ASSERT_OK_AND_ASSIGN(auto causal,
                       GetNpuPrefillWorkGroups(Prefill128(), causal_layout,
                                               image_ids, kPendingText));
  EXPECT_THAT(GroupSizes(causal), ElementsAre(128, 92));

  // Vision-bidirectional masks: the image starts a new chunk.
  ASSERT_OK_AND_ASSIGN(auto vision,
                       GetNpuPrefillWorkGroups(Prefill128(), vision_layout,
                                               image_ids, kPendingText));
  EXPECT_THAT(GroupSizes(vision), ElementsAre(101, 119));

  // Vision-bidirectional masks without images: the regular chunking.
  ASSERT_OK_AND_ASSIGN(
      auto text, GetNpuPrefillWorkGroups(Prefill128(), vision_layout, text_ids,
                                         kPendingText));
  EXPECT_THAT(GroupSizes(text), ElementsAre(128, 92));
}

}  // namespace

// Exercises LlmLiteRtNpuCompiledModelExecutor::CloneContext and RestoreContext
// directly on context groups with decode-only KV cache buffers (e.g. Gemma 4
// E2B KV-shared layers) and Float32 prefill dummy KV buffers (b/416702118).
class LlmLiteRtNpuCloneContextTest : public DrafterContextTest {
 protected:
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> MakeExecutor(
      std::vector<NpuContextGroup> groups,
      std::vector<int> supported_context_sizes, int current_step) {
    absl::StatusOr<ModelAssets> model_assets =
        ModelAssets::Create("dummy_model");
    ABSL_CHECK_OK(model_assets);
    absl::StatusOr<LlmExecutorSettings> settings =
        LlmExecutorSettings::CreateDefault(*std::move(model_assets),
                                           Backend::NPU);
    ABSL_CHECK_OK(settings);

    const std::vector<uint8_t> model_buffer = BuildMtpAuxModelBuffer({});
    ::litert::Expected<::litert::CompiledModel> decoder =
        ::litert::CompiledModel::Create(
            *env_,
            ::litert::BufferRef<uint8_t>(model_buffer.data(),
                                         model_buffer.size()),
            ::litert::HwAccelerators::kCpu);
    ABSL_CHECK(decoder.HasValue());
    ::litert::Expected<::litert::CompiledModel> aux =
        ::litert::CompiledModel::Create(
            *env_,
            ::litert::BufferRef<uint8_t>(model_buffer.data(),
                                         model_buffer.size()),
            ::litert::HwAccelerators::kCpu);
    ABSL_CHECK(aux.HasValue());

    NpuGraphLayout initial_layout = groups[0].layout;
    std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor =
        absl::WrapUnique(new LlmLiteRtNpuCompiledModelExecutor(
        std::move(*settings), *env_, NpuAuxiliaryContext(std::move(*aux)),
        std::move(*decoder), std::move(groups),
        std::move(supported_context_sizes), /*prefill_signature_map=*/{},
        /*prefill_signatures=*/{},
        LlmLiteRtNpuCompiledModelExecutor::LogitsQuantizationParams{
            .scale = 1.0f, .zero_point = 0},
        /*kv_cache_init_value=*/0,
        LlmLiteRtNpuCompiledModelExecutor::SpeculativeDecodingType::kNone,
        /*drafter_context=*/std::nullopt,
        /*drafter_aux_context=*/std::nullopt, NpuEmbedder(), NpuRope(),
        NpuMask(), NpuKVCache(), /*text_decoder_model=*/nullptr,
        /*llm_metadata=*/nullptr, /*executor_metadata=*/nullptr,
        /*is_dynamic_model=*/false, /*dynamic_kv_cache_capacity=*/0,
        std::move(initial_layout)));
    executor->current_step_ = current_step;
    return executor;
  }

  static NpuContextGroup& MutableContextGroup(
      LlmLiteRtNpuCompiledModelExecutor& executor, int index = 0) {
    return executor.context_groups_[index];
  }

  static bool UseNonGreedySampling(
      const LlmLiteRtNpuCompiledModelExecutor& executor) {
    return executor.UseNonGreedySampling();
  }

  static void SetEnableNonGreedySampling(
      LlmLiteRtNpuCompiledModelExecutor& executor,
      std::optional<bool> enabled) {
    executor.npu_config_.enable_npu_non_greedy_sampling = enabled;
  }

  static absl::StatusOr<int> SampleFromFloatLogits(
      LlmLiteRtNpuCompiledModelExecutor& executor,
      const ::litert::TensorBuffer& float_logits, RandomState* random_state) {
    return executor.SampleFromFloatLogits(float_logits, random_state);
  }

  static ProcessedTokens& MutableProcessedTokens(
      LlmLiteRtNpuCompiledModelExecutor& executor) {
    return executor.processed_tokens_;
  }

  static int& MutableActiveContextGroupIndex(
      LlmLiteRtNpuCompiledModelExecutor& executor) {
    return executor.active_context_group_index_;
  }

  // A context group with a `kv_cache_k_0` / `kv_cache_v_0` KV cache of
  // `seq_len` entries, filled with `value`.
  NpuContextGroup MakeKVCacheGroup(int seq_len, int16_t value) {
    constexpr int kHeadDim = 2;
    NpuContextGroup group;
    group.context_size = seq_len;
    group.input_kv_cache_buffers.emplace(
        "kv_cache_k_0", CreateTensorBufferWithDims(
                            std::vector<int16_t>(seq_len * kHeadDim, value),
                            ElementType::Int16, {1, 1, seq_len, kHeadDim}));
    group.input_kv_cache_buffers.emplace(
        "kv_cache_v_0", CreateTensorBufferWithDims(
                            std::vector<int16_t>(seq_len * kHeadDim, value),
                            ElementType::Int16, {1, 1, kHeadDim, seq_len}));
    group.layout =
        NpuGraphLayout::Resolve(/*prefill_chunk_size=*/2, seq_len,
                                group.input_kv_cache_buffers, nullptr);
    InferenceContext& ctx = group.text_decoder_inference_context;
    for (absl::string_view name : {"kv_cache_k_0", "kv_cache_v_0"}) {
      auto prefill_dup = group.input_kv_cache_buffers.at(name).Duplicate();
      ABSL_CHECK(prefill_dup.HasValue());
      ctx.prefill_input_buffers.insert_or_assign(name, std::move(*prefill_dup));
      auto decode_dup = group.input_kv_cache_buffers.at(name).Duplicate();
      ABSL_CHECK(decode_dup.HasValue());
      ctx.decode_input_buffers.insert_or_assign(name, std::move(*decode_dup));
    }
    return group;
  }

  // Returns whether all the entries of the KV cache buffer `name` of context
  // group `index` are `value`.
  static bool KVCacheIs(LlmLiteRtNpuCompiledModelExecutor& executor, int index,
                        absl::string_view name, int16_t value) {
    auto& buffer =
        MutableContextGroup(executor, index).input_kv_cache_buffers.at(name);
    auto size = buffer.PackedSize();
    ABSL_CHECK(size.HasValue());
    auto lock = TensorBufferScopedLock::Create<int16_t>(
        buffer, TensorBuffer::LockMode::kRead);
    ABSL_CHECK(lock.HasValue());
    for (size_t i = 0; i < *size / sizeof(int16_t); ++i) {
      if (lock->second[i] != value) {
        return false;
      }
    }
    return true;
  }

  static void FillKVCache(LlmLiteRtNpuCompiledModelExecutor& executor,
                          int index, int16_t value) {
    for (auto& [name, buffer] :
         MutableContextGroup(executor, index).input_kv_cache_buffers) {
      auto size = buffer.PackedSize();
      ABSL_CHECK(size.HasValue());
      auto lock = TensorBufferScopedLock::Create<int16_t>(
          buffer, TensorBuffer::LockMode::kWrite);
      ABSL_CHECK(lock.HasValue());
      std::fill_n(lock->second, *size / sizeof(int16_t), value);
    }
  }
};

namespace {

TEST_F(LlmLiteRtNpuCloneContextTest,
       CloneAndRestoreSavesDecodeOnlyKVCacheBuffers) {
  constexpr int kSeqLen = 4;
  constexpr int kHeadDim = 2;
  constexpr int kNumElems = kSeqLen * kHeadDim;

  NpuContextGroup group;
  group.context_size = kSeqLen;
  // Layer 0 is in both prefill and decode; layer 14 is decode-only (omitted
  // from prefill_input_buffers, matching Gemma 4 E2B KV-shared layers).
  group.input_kv_cache_buffers.emplace(
      "kv_cache_k_0",
      CreateTensorBufferWithDims(std::vector<int16_t>(kNumElems, 10),
                                 ElementType::Int16,
                                 {1, 1, kSeqLen, kHeadDim}));
  group.input_kv_cache_buffers.emplace(
      "kv_cache_v_0",
      CreateTensorBufferWithDims(std::vector<int16_t>(kNumElems, 11),
                                 ElementType::Int16,
                                 {1, 1, kHeadDim, kSeqLen}));
  group.input_kv_cache_buffers.emplace(
      "kv_cache_k_14",
      CreateTensorBufferWithDims(std::vector<int16_t>(kNumElems, 14),
                                 ElementType::Int16,
                                 {1, 1, kSeqLen, kHeadDim}));
  group.input_kv_cache_buffers.emplace(
      "kv_cache_v_14",
      CreateTensorBufferWithDims(std::vector<int16_t>(kNumElems, 15),
                                 ElementType::Int16,
                                 {1, 1, kHeadDim, kSeqLen}));
  group.layout = NpuGraphLayout::Resolve(/*prefill_chunk_size=*/2, kSeqLen,
                                         group.input_kv_cache_buffers, nullptr);

  InferenceContext& ctx = group.text_decoder_inference_context;
  for (absl::string_view name : {"kv_cache_k_0", "kv_cache_v_0"}) {
    LITERT_ASSERT_OK_AND_ASSIGN(
        TensorBuffer dup, group.input_kv_cache_buffers.at(name).Duplicate());
    ctx.prefill_input_buffers.insert_or_assign(name, std::move(dup));
  }
  for (absl::string_view name :
       {"kv_cache_k_0", "kv_cache_v_0", "kv_cache_k_14", "kv_cache_v_14"}) {
    LITERT_ASSERT_OK_AND_ASSIGN(
        TensorBuffer dup, group.input_kv_cache_buffers.at(name).Duplicate());
    ctx.decode_input_buffers.insert_or_assign(name, std::move(dup));
  }

  std::vector<NpuContextGroup> groups;
  groups.push_back(std::move(group));
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor =
      MakeExecutor(std::move(groups), {kSeqLen}, /*current_step=*/3);

  // Clone session A's context.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> session_a_context,
                       executor->CloneContext());

  // Simulate session B overwriting every KV cache buffer, including the
  // decode-only layer 14 buffers.
  for (auto& [name, buf] :
       MutableContextGroup(*executor).input_kv_cache_buffers) {
    auto lock = TensorBufferScopedLock::Create<int16_t>(
        buf, TensorBuffer::LockMode::kWrite);
    ASSERT_TRUE(lock.HasValue());
    std::fill_n(lock->second, kNumElems, static_cast<int16_t>(99));
  }

  // Restore session A's context and verify all layers (including decode-only
  // kv_cache_{k,v}_14) hold session A's values rather than session B's 99s.
  ASSERT_OK(executor->RestoreContext(std::move(session_a_context)));

  auto expect_all_equal = [&](absl::string_view name, int16_t expected) {
    auto& buf = MutableContextGroup(*executor).input_kv_cache_buffers.at(name);
    auto lock = TensorBufferScopedLock::Create<int16_t>(
        buf, TensorBuffer::LockMode::kRead);
    ABSL_CHECK(lock.HasValue());
    for (int i = 0; i < kNumElems; ++i) {
      EXPECT_EQ(lock->second[i], expected) << name << "[" << i << "]";
    }
  };
  expect_all_equal("kv_cache_k_0", 10);
  expect_all_equal("kv_cache_v_0", 11);
  expect_all_equal("kv_cache_k_14", 14);
  expect_all_equal("kv_cache_v_14", 15);
}

TEST_F(LlmLiteRtNpuCloneContextTest,
       CloneAndRestoreUsesDecodeQuantizedCacheInsteadOfPrefillDummy) {
  constexpr int kSeqLen = 4;
  constexpr int kHeadDim = 2;
  constexpr int kNumElems = kSeqLen * kHeadDim;
  constexpr int16_t kGuardCanary = 0x2345;

  // Back the Int16 decode KV cache with a double-length master buffer so that
  // even if a buggy implementation attempts to copy a Float32 buffer into it,
  // the overflow lands inside `decode_master`'s guard half rather than
  // corrupting the heap.
  std::vector<int16_t> initial_values(kNumElems * 2, kGuardCanary);
  for (int i = 0; i < kNumElems; ++i) {
    initial_values[i] = static_cast<int16_t>(100 + i);
  }
  TensorBuffer decode_master = CreateTensorBufferWithDims(
      initial_values, ElementType::Int16, {1, 1, kSeqLen * 2, kHeadDim});
  RankedTensorType int16_type(
      ElementType::Int16,
      Layout(::litert::Dimensions{1, 1, kSeqLen, kHeadDim}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer decode_kv_buf,
      CreateAliasBuffer(*env_, decode_master, int16_type));

  NpuContextGroup group;
  group.context_size = kSeqLen;
  group.input_kv_cache_buffers.emplace("kv_cache_k_31",
                                       std::move(decode_kv_buf));
  group.layout = NpuGraphLayout::Resolve(/*prefill_chunk_size=*/2, kSeqLen,
                                         group.input_kv_cache_buffers, nullptr);

  // Mirror CreateTextDecoderInferenceContext's b/416702118 workaround:
  // prefill_input_buffers holds an unconnected zeroed Float32 dummy while
  // input_kv_cache_buffers / decode_input_buffers hold the real Int16 KV cache.
  InferenceContext& ctx = group.text_decoder_inference_context;
  ctx.prefill_input_buffers.emplace(
      "kv_cache_k_31",
      CreateTensorBufferWithDims(std::vector<float>(kNumElems, 0.0f),
                                 ElementType::Float32,
                                 {1, 1, kSeqLen, kHeadDim}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer decode_dup,
      group.input_kv_cache_buffers.at("kv_cache_k_31").Duplicate());
  ctx.decode_input_buffers.insert_or_assign("kv_cache_k_31",
                                            std::move(decode_dup));

  std::vector<NpuContextGroup> groups;
  groups.push_back(std::move(group));
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor =
      MakeExecutor(std::move(groups), {kSeqLen}, /*current_step=*/4);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> session_a_context,
                       executor->CloneContext());

  // Overwrite the active Int16 buffer with session B values.
  {
    auto write_lock = TensorBufferScopedLock::Create<int16_t>(
        decode_master, TensorBuffer::LockMode::kWrite);
    ASSERT_TRUE(write_lock.HasValue());
    for (int i = 0; i < kNumElems; ++i) {
      write_lock->second[i] = static_cast<int16_t>(200 + i);
    }
  }

  ASSERT_OK(executor->RestoreContext(std::move(session_a_context)));

  auto read_lock = TensorBufferScopedLock::Create<int16_t>(
      decode_master, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(read_lock.HasValue());
  for (int i = 0; i < kNumElems; ++i) {
    EXPECT_EQ(read_lock->second[i], static_cast<int16_t>(100 + i)) << i;
  }
  for (int i = kNumElems; i < kNumElems * 2; ++i) {
    EXPECT_EQ(read_lock->second[i], kGuardCanary) << "Guard clobbered at " << i;
  }
}

TEST_F(LlmLiteRtNpuCloneContextTest, NonGreedySamplingRespectsOptInGate) {
  std::vector<NpuContextGroup> groups;
  groups.push_back(NpuContextGroup{});
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor =
      MakeExecutor(std::move(groups), {16}, /*current_step=*/0);

  proto::SamplerParameters top_p;
  top_p.set_type(proto::SamplerParameters::TOP_P);
  top_p.set_k(64);
  top_p.set_p(0.95f);
  top_p.set_temperature(1.0f);
  ASSERT_OK(executor->UpdateRuntimeConfig({.sampler_params = top_p}));

  // Default (unset) and explicit false both keep greedy behavior.
  EXPECT_FALSE(UseNonGreedySampling(*executor));
  SetEnableNonGreedySampling(*executor, false);
  EXPECT_FALSE(UseNonGreedySampling(*executor));

  // Explicit opt-in enables non-greedy sampling for TOP_P (k > 1, T > 0).
  SetEnableNonGreedySampling(*executor, true);
  EXPECT_TRUE(UseNonGreedySampling(*executor));

  // Greedy sampler params still take the greedy fast path even when opted in.
  proto::SamplerParameters greedy_top_k1 = top_p;
  greedy_top_k1.set_k(1);
  ASSERT_OK(executor->UpdateRuntimeConfig({.sampler_params = greedy_top_k1}));
  EXPECT_FALSE(UseNonGreedySampling(*executor));

  proto::SamplerParameters greedy_temp0 = top_p;
  greedy_temp0.set_temperature(0.0f);
  ASSERT_OK(executor->UpdateRuntimeConfig({.sampler_params = greedy_temp0}));
  EXPECT_FALSE(UseNonGreedySampling(*executor));
}

TEST_F(LlmLiteRtNpuCloneContextTest,
       SampleFromFloatLogitsRespectsTopPAndRandomState) {
  std::vector<NpuContextGroup> groups;
  groups.push_back(NpuContextGroup{});
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor =
      MakeExecutor(std::move(groups), {16}, /*current_step=*/0);
  SetEnableNonGreedySampling(*executor, true);

  proto::SamplerParameters top_p;
  top_p.set_type(proto::SamplerParameters::TOP_P);
  top_p.set_k(4);
  top_p.set_p(0.95f);
  top_p.set_temperature(1.0f);
  ASSERT_OK(executor->UpdateRuntimeConfig({.sampler_params = top_p}));

  std::vector<float> values = {-100.0f, -100.0f, 10.0f,   -100.0f,
                               -100.0f, 10.0f,   -100.0f, -100.0f};
  TensorBuffer logits = CreateTensorBuffer<float>(values, ElementType::Float32);

  // Non-greedy sampling requires the session's lent RandomState.
  EXPECT_THAT(
      SampleFromFloatLogits(*executor, logits, /*random_state=*/nullptr),
      StatusIs(absl::StatusCode::kFailedPrecondition));

  // Same seed produces identical non-greedy draws covering both tied tokens.
  RandomState rng_a = RandomState::FromSeed(42);
  RandomState rng_b = RandomState::FromSeed(42);
  bool saw_2 = false;
  bool saw_5 = false;
  for (int i = 0; i < 32; ++i) {
    ASSERT_OK_AND_ASSIGN(int token_a,
                         SampleFromFloatLogits(*executor, logits, &rng_a));
    ASSERT_OK_AND_ASSIGN(int token_b,
                         SampleFromFloatLogits(*executor, logits, &rng_b));
    EXPECT_EQ(token_a, token_b);
    EXPECT_TRUE(token_a == 2 || token_a == 5);
    saw_2 |= (token_a == 2);
    saw_5 |= (token_a == 5);
  }
  EXPECT_TRUE(saw_2);
  EXPECT_TRUE(saw_5);

  // Updating sampler params rebuilds the sampler cleanly (e.g., tighter top-k).
  proto::SamplerParameters top_k1 = top_p;
  top_k1.set_k(1);
  ASSERT_OK(executor->UpdateRuntimeConfig({.sampler_params = top_k1}));
  values[5] = 20.0f;
  ASSERT_TRUE(logits.Write<float>(absl::MakeConstSpan(values)).HasValue());
  ASSERT_OK_AND_ASSIGN(
      int greedy_token,
      SampleFromFloatLogits(*executor, logits, /*random_state=*/nullptr));
  EXPECT_EQ(greedy_token, 5);
}

// A context restored at a step before its processed tokens (those of a clone
// that shares it and went ahead) keeps the KV cache entries of all the
// processed tokens, which the clone switches to later (`UpdateRuntimeState`):
// here at step 0, which must not clear the KV cache.
TEST_F(LlmLiteRtNpuCloneContextTest,
       RestoreBeforeProcessedTokensAtStepZeroKeepsKVCache) {
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeKVCacheGroup(/*seq_len=*/4, /*value=*/10));
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor =
      MakeExecutor(std::move(groups), {4}, /*current_step=*/3);
  MutableProcessedTokens(*executor).AddProcessedTokens({1, 2, 3});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> context,
                       executor->CloneContext());
  // The source of the clone was at step 0.
  context->runtime_state().current_step = 0;
  FillKVCache(*executor, /*index=*/0, /*value=*/99);

  ASSERT_OK(executor->RestoreContext(std::move(context)));
  EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(0));
  EXPECT_TRUE(KVCacheIs(*executor, 0, "kv_cache_k_0", 10));
  EXPECT_TRUE(KVCacheIs(*executor, 0, "kv_cache_v_0", 10));
  ASSERT_OK_AND_ASSIGN(const ProcessedTokens* processed_tokens,
                       executor->GetProcessedTokens());
  EXPECT_EQ(processed_tokens->TokenCount(), 3);
}

// Same, with context sizes: the context group is chosen for the processed
// tokens, not for the step, so that the entries after the smaller context size
// are not dropped.
TEST_F(LlmLiteRtNpuCloneContextTest,
       RestoreBeforeProcessedTokensSelectsContextGroupForProcessedTokens) {
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeKVCacheGroup(/*seq_len=*/2, /*value=*/20));
  groups.push_back(MakeKVCacheGroup(/*seq_len=*/4, /*value=*/10));
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor =
      MakeExecutor(std::move(groups), {2, 4}, /*current_step=*/3);
  MutableActiveContextGroupIndex(*executor) = 1;
  MutableProcessedTokens(*executor).AddProcessedTokens({1, 2, 3});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> context,
                       executor->CloneContext());
  // The source of the clone was at a step that fits the smaller context size.
  context->runtime_state().current_step = 1;
  FillKVCache(*executor, /*index=*/1, /*value=*/99);

  ASSERT_OK(executor->RestoreContext(std::move(context)));
  EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(1));
  EXPECT_EQ(MutableActiveContextGroupIndex(*executor), 1);
  EXPECT_TRUE(KVCacheIs(*executor, 1, "kv_cache_k_0", 10));
  EXPECT_TRUE(KVCacheIs(*executor, 1, "kv_cache_v_0", 10));
}

// Builds a synthetic MTP drafter model with a separate `rope_cos` [1, 1, 8]
// input (so `RunDrafterLoop` writing `[embedding, activations]` into
// `activations` [1, 1, 8] does not overwrite the RoPE output) and a
// `projected_activations` [1, 1, 4] output for multi-step drafting.
// `logits` [1, 1, 8] is computed as ABS(activations) and
// `projected_activations` [1, 1, 4] outputs constant [0, 0, 0, 100].
std::vector<uint8_t> BuildRunDrafterLoopModelBuffer(
    int32_t context_size, int32_t mask_size = -1) {
  if (mask_size < 0) {
    mask_size = context_size;
  }
  flatbuffers::FlatBufferBuilder builder;
  auto abs_opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ABS);
  auto opcodes_vec = builder.CreateVector({abs_opcode});

  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(builder));  // Buffer 0: dynamic.
  static constexpr float kProjVals[] = {0.0f, 0.0f, 0.0f, -100.0f};
  buffers.push_back(tflite::CreateBuffer(
      builder,
      builder.CreateVector(reinterpret_cast<const uint8_t*>(kProjVals),
                           sizeof(kProjVals))));

  auto create_tensor = [&](absl::Span<const int32_t> dims,
                           tflite::TensorType type, uint32_t buffer_idx,
                           absl::string_view name) {
    return tflite::CreateTensor(
        builder, builder.CreateVector(dims.data(), dims.size()), type,
        buffer_idx, builder.CreateString(name.data(), name.size()));
  };
  auto tensors_vec = builder.CreateVector(
      {create_tensor({1, 1, 8}, tflite::TensorType_FLOAT32, 0, "activations"),
       create_tensor({1}, tflite::TensorType_INT32, 0, "input_pos"),
       create_tensor({1, 1, 8}, tflite::TensorType_FLOAT32, 0, "rope_cos"),
       create_tensor({1, 1, 1, mask_size}, tflite::TensorType_FLOAT32, 0,
                     "mask_local"),
       create_tensor({1, 1, context_size, 4}, tflite::TensorType_FLOAT32, 0,
                     "kv_cache_k_0"),
       create_tensor({1, 1, 4, context_size}, tflite::TensorType_FLOAT32, 0,
                     "kv_cache_v_0"),
       create_tensor({1, 1, 4}, tflite::TensorType_FLOAT32, 1, "proj_const"),
       create_tensor({1, 1, 8}, tflite::TensorType_FLOAT32, 0, "logits"),
       create_tensor({1, 1, 4}, tflite::TensorType_FLOAT32, 0,
                     "projected_activations")});

  auto logits_op = tflite::CreateOperator(builder, /*opcode_index=*/0,
                                          builder.CreateVector<int32_t>({0}),
                                          builder.CreateVector<int32_t>({7}));
  auto proj_op = tflite::CreateOperator(builder, /*opcode_index=*/0,
                                        builder.CreateVector<int32_t>({6}),
                                        builder.CreateVector<int32_t>({8}));
  auto subgraph = tflite::CreateSubGraph(
      builder, tensors_vec,
      builder.CreateVector<int32_t>({0, 1, 2, 3, 4, 5}),
      builder.CreateVector<int32_t>({7, 8}),
      builder.CreateVector({logits_op, proj_op}),
      builder.CreateString("mtp_drafter"));

  auto create_map = [&](absl::string_view name, uint32_t tensor_index) {
    return tflite::CreateTensorMap(
        builder, builder.CreateString(name.data(), name.size()), tensor_index);
  };
  auto sig_def = tflite::CreateSignatureDef(
      builder,
      builder.CreateVector({create_map("activations", 0),
                            create_map("input_pos", 1),
                            create_map("rope_cos", 2),
                            create_map("mask_local", 3),
                            create_map("kv_cache_k_0", 4),
                            create_map("kv_cache_v_0", 5)}),
      builder.CreateVector({create_map("logits", 7),
                            create_map("projected_activations", 8)}),
      builder.CreateString("mtp_drafter"), /*subgraph_index=*/0);

  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, builder.CreateVector({subgraph}),
      builder.CreateString("mtp_drafter_model"), builder.CreateVector(buffers),
      /*metadata_buffer=*/0, /*metadata=*/0, builder.CreateVector({sig_def}));
  tflite::FinishModelBuffer(builder, model);
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

// Builds a synthetic embedder model with `prefill_embedder_4` and
// `decode_embedder` signatures where `decode_embedder` maps scalar int32
// `token_ids` [1, 1, 1] to `embeddings` [1, 1, 4] filled with float(token_id).
std::vector<uint8_t> BuildLookupEmbedderModelBuffer() {
  flatbuffers::FlatBufferBuilder builder;
  auto cast_opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_CAST);
  auto add_opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD);
  auto abs_opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ABS);
  auto opcodes_vec =
      builder.CreateVector({cast_opcode, add_opcode, abs_opcode});

  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(builder));  // Buffer 0: dynamic.
  auto add_zeros_buffer = [&](size_t num_floats) -> uint32_t {
    const std::vector<uint8_t> zero_bytes(num_floats * sizeof(float), 0);
    buffers.push_back(
        tflite::CreateBuffer(builder, builder.CreateVector(zero_bytes)));
    return buffers.size() - 1;
  };
  auto create_tensor = [&](absl::Span<const int32_t> dims,
                           tflite::TensorType type, uint32_t buffer_idx,
                           absl::string_view name) {
    return tflite::CreateTensor(
        builder, builder.CreateVector(dims.data(), dims.size()), type,
        buffer_idx, builder.CreateString(name.data(), name.size()));
  };
  auto create_map = [&](absl::string_view name, uint32_t tensor_index) {
    return tflite::CreateTensorMap(
        builder, builder.CreateString(name.data(), name.size()), tensor_index);
  };

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;

  // Subgraph 0: "prefill_embedder_4".
  {
    const uint32_t zeros_buf = add_zeros_buffer(16);
    auto tensors_vec = builder.CreateVector(
        {create_tensor({1, 4}, tflite::TensorType_INT32, 0, "token_ids"),
         create_tensor({1, 4, 4}, tflite::TensorType_FLOAT32, zeros_buf,
                       "prefill_zeros"),
         create_tensor({1, 4, 4}, tflite::TensorType_FLOAT32, 0,
                       "embeddings")});
    auto abs_op = tflite::CreateOperator(builder, /*opcode_index=*/2,
                                         builder.CreateVector<int32_t>({1}),
                                         builder.CreateVector<int32_t>({2}));
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, tensors_vec, builder.CreateVector<int32_t>({0}),
        builder.CreateVector<int32_t>({2}), builder.CreateVector({abs_op}),
        builder.CreateString("prefill_embedder_4")));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector({create_map("token_ids", 0)}),
        builder.CreateVector({create_map("embeddings", 2)}),
        builder.CreateString("prefill_embedder_4"), /*subgraph_index=*/0));
  }

  // Subgraph 1: "decode_embedder".
  {
    const uint32_t zeros_buf = add_zeros_buffer(4);
    auto tensors_vec = builder.CreateVector(
        {create_tensor({1, 1, 1}, tflite::TensorType_INT32, 0, "token_ids"),
         create_tensor({1, 1, 1}, tflite::TensorType_FLOAT32, 0, "tok_f32"),
         create_tensor({1, 1, 4}, tflite::TensorType_FLOAT32, zeros_buf,
                       "decode_zeros"),
         create_tensor({1, 1, 4}, tflite::TensorType_FLOAT32, 0,
                       "embeddings")});
    auto cast_op = tflite::CreateOperator(builder, /*opcode_index=*/0,
                                          builder.CreateVector<int32_t>({0}),
                                          builder.CreateVector<int32_t>({1}));
    auto add_op = tflite::CreateOperator(builder, /*opcode_index=*/1,
                                         builder.CreateVector<int32_t>({1, 2}),
                                         builder.CreateVector<int32_t>({3}));
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, tensors_vec, builder.CreateVector<int32_t>({0}),
        builder.CreateVector<int32_t>({3}),
        builder.CreateVector({cast_op, add_op}),
        builder.CreateString("decode_embedder")));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector({create_map("token_ids", 0)}),
        builder.CreateVector({create_map("embeddings", 3)}),
        builder.CreateString("decode_embedder"), /*subgraph_index=*/1));
  }

  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, builder.CreateVector(subgraphs),
      builder.CreateString("embedder_model"), builder.CreateVector(buffers),
      /*metadata_buffer=*/0, /*metadata=*/0, builder.CreateVector(sig_defs));
  tflite::FinishModelBuffer(builder, model);
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

// Minimal local fake for `ModelResources` (no shared `ModelResources` test fake
// exists in `runtime/components/` or `runtime/util/`) supplying the embedder
// model and `TF_LITE_VISION_ENCODER` presence required by `NpuEmbedder::Create`
// to initialize `EmbeddingLookupManager` without a per-layer embedder model.
class EmbedderOnlyModelResources : public ModelResources {
 public:
  explicit EmbedderOnlyModelResources(const ::litert::Model& embedder_model)
      : embedder_model_(embedder_model) {}

  using ModelResources::GetTFLiteModel;

  absl::StatusOr<const ::litert::Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType type) override {
    // Expose TF_LITE_VISION_ENCODER as present so NpuEmbedder::Create
    // initializes EmbeddingLookupManager for LookupDecode without requiring a
    // per-layer embedder model.
    if (type == proto::LlmMetadata::TF_LITE_EMBEDDER ||
        type == proto::LlmMetadata::TF_LITE_VISION_ENCODER) {
      return &embedder_model_;
    }
    return absl::NotFoundError("Missing model.");
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("Unimplemented");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return &metadata_;
  }

 private:
  const ::litert::Model& embedder_model_;
  proto::LlmMetadata metadata_;
};

}  // namespace

// Exercises LlmLiteRtNpuCompiledModelExecutor::RunDrafterLoop directly to
// verify MTP step indexing across both model-based (`mtp_aux`) and hardware
// (`HWMaskUpdate`) drafter masks.
class LlmLiteRtNpuRunDrafterLoopTest : public DrafterContextTest {
 protected:
  static constexpr int kContextSize = 8;

  const ::litert::Model& KeepModel(std::vector<uint8_t> buffer) {
    loaded_models_.push_back(
        std::make_unique<::litert::Model>(LoadModel(std::move(buffer))));
    return *loaded_models_.back();
  }

  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> MakeMtpExecutor(
      MaskUpdateMethod mask_method, bool with_drafter_contexts = true,
      bool uses_ringbuffer = false, int local_cache_length = kContextSize,
      std::optional<int> sliding_window_size = std::nullopt,
      absl::string_view drafter_scan_input_name = "") {
    absl::StatusOr<ModelAssets> model_assets =
        ModelAssets::Create("dummy_model");
    ABSL_CHECK_OK(model_assets);
    absl::StatusOr<LlmExecutorSettings> settings =
        LlmExecutorSettings::CreateDefault(*std::move(model_assets),
                                           Backend::NPU);
    ABSL_CHECK_OK(settings);

    NpuContextGroup group = MakeContextGroup(kContextSize);
    group.layout.uses_ringbuffer = uses_ringbuffer;
    group.layout.local_cache_length = local_cache_length;
    if (sliding_window_size.has_value()) {
      group.layout.sliding_window_size = *sliding_window_size;
    }
    InferenceContext& decoder_ctx = group.text_decoder_inference_context;
    decoder_ctx.prefill_input_buffers.emplace(
        TextDecoderSignatures::kInputEmbeddings,
        CreateTensorBufferWithDims(std::vector<float>(16, 0.0f),
                                   ElementType::Float32, {1, 4, 4}));
    decoder_ctx.decode_input_buffers.emplace(
        TextDecoderSignatures::kInputEmbeddings,
        CreateTensorBufferWithDims(std::vector<float>(4, 0.0f),
                                   ElementType::Float32, {1, 1, 4}));
    // Cold-start activations have peak magnitude at index 1 -> argmax index 5
    // in `activations` [embedding(4), current_activations(4)].
    decoder_ctx.decode_output_buffers.emplace(
        TextDecoderSignatures::kLastLayerActivationsOutput,
        CreateTensorBufferWithDims(std::vector<float>{0.0f, 50.0f, 0.0f, 0.0f},
                                   ElementType::Float32, {1, 1, 4}));
    // Verify activations shape [1, 3, 4] sets drafter_sequence_length = 2.
    decoder_ctx.verify_output_buffers.emplace(
        MtpSignatures::kInputActivations,
        CreateTensorBufferWithDims(std::vector<float>(12, 0.0f),
                                   ElementType::Float32, {1, 3, 4}));

    const ::litert::Model& embedder_model =
        KeepModel(BuildLookupEmbedderModelBuffer());
    EmbedderOnlyModelResources resources(embedder_model);
    ResolvedPrefillSignatures prefill_sigs{.size = 4,
                                           .embedder = "prefill_embedder_4"};
    absl::StatusOr<NpuEmbedder> embedder = NpuEmbedder::Create(
        *env_, resources, *settings, prefill_sigs,
        decoder_ctx.prefill_input_buffers, decoder_ctx.decode_input_buffers,
        decoder_ctx.verify_input_buffers, /*has_per_layer_embeddings=*/false);
    ABSL_CHECK_OK(embedder);

    std::vector<NpuContextGroup> groups;
    groups.push_back(std::move(group));

    std::optional<DrafterContext> drafter_ctx;
    std::optional<DrafterAuxContext> drafter_aux_ctx;
    if (with_drafter_contexts) {
      const ::litert::Model& drafter_model = KeepModel(
          BuildRunDrafterLoopModelBuffer(kContextSize, local_cache_length));
      const ::litert::Model& aux_model = KeepModel(BuildMtpAuxModelBuffer(
          {{"mask", local_cache_length}}, /*with_input_tokens=*/true,
          /*rope_output_name=*/"rope_cos", /*mask_output_name=*/"mask_local",
          drafter_scan_input_name));
      absl::StatusOr<DrafterContext> created_drafter =
          DrafterContext::Create(*env_, drafter_model, groups);
      ABSL_CHECK_OK(created_drafter);
      absl::StatusOr<DrafterAuxContext> created_aux = DrafterAuxContext::Create(
          *env_, aux_model, *created_drafter, groups, mask_method);
      ABSL_CHECK_OK(created_aux);
      drafter_ctx.emplace(*std::move(created_drafter));
      drafter_aux_ctx.emplace(*std::move(created_aux));
    }

    model_buffers_.push_back(BuildMtpAuxModelBuffer({}));
    const std::vector<uint8_t>& dummy_buf = model_buffers_.back();
    ::litert::Expected<::litert::CompiledModel> decoder =
        ::litert::CompiledModel::Create(
            *env_, ::litert::BufferRef<uint8_t>(dummy_buf.data(),
                                                dummy_buf.size()),
            ::litert::HwAccelerators::kCpu);
    ABSL_CHECK(decoder.HasValue());
    ::litert::Expected<::litert::CompiledModel> main_aux =
        ::litert::CompiledModel::Create(
            *env_, ::litert::BufferRef<uint8_t>(dummy_buf.data(),
                                                dummy_buf.size()),
            ::litert::HwAccelerators::kCpu);
    ABSL_CHECK(main_aux.HasValue());

    NpuGraphLayout initial_layout = groups[0].layout;
    return absl::WrapUnique(new LlmLiteRtNpuCompiledModelExecutor(
        std::move(*settings), *env_, NpuAuxiliaryContext(std::move(*main_aux)),
        std::move(*decoder), std::move(groups), {kContextSize},
        /*prefill_signature_map=*/{}, prefill_sigs,
        LlmLiteRtNpuCompiledModelExecutor::LogitsQuantizationParams{
            .scale = 1.0f, .zero_point = 0},
        /*kv_cache_init_value=*/0,
        LlmLiteRtNpuCompiledModelExecutor::SpeculativeDecodingType::kMTP,
        std::move(drafter_ctx), std::move(drafter_aux_ctx),
        std::move(*embedder), NpuRope(), NpuMask(), NpuKVCache(),
        /*text_decoder_model=*/nullptr, /*llm_metadata=*/nullptr,
        /*executor_metadata=*/nullptr, /*is_dynamic_model=*/false,
        /*dynamic_kv_cache_capacity=*/0, std::move(initial_layout)));
  }

  static absl::StatusOr<std::vector<int>> CallRunDrafterLoop(
      LlmLiteRtNpuCompiledModelExecutor& executor, int start_step,
      int current_token_id) {
    return executor.RunDrafterLoop(start_step, current_token_id);
  }

  static absl::Status CallWarmupDrafterInference(
      LlmLiteRtNpuCompiledModelExecutor& executor) {
    return LlmLiteRtNpuCompiledModelExecutor::WarmupDrafterInference(
        *executor.drafter_context_, *executor.drafter_aux_context_,
        executor.context_groups_);
  }

  static void SetWarmVerifyActivations(
      LlmLiteRtNpuCompiledModelExecutor& executor,
      const std::vector<float>& activations) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(activations.data());
    executor.last_verify_activations_.assign(
        bytes, bytes + activations.size() * sizeof(float));
    executor.has_valid_verify_activations_ = true;
  }

  static const DrafterContext& GetDrafterContext(
      const LlmLiteRtNpuCompiledModelExecutor& executor) {
    return *executor.drafter_context_;
  }

  std::vector<std::unique_ptr<::litert::Model>> loaded_models_;
};

namespace {

TEST_F(LlmLiteRtNpuRunDrafterLoopTest,
       ModelMaskAndRopeQueryAtStartStepMinusOne) {
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor =
      MakeMtpExecutor(MaskUpdateMethod::kModel);

  // At `start_step = 5`, the KV cache holds [0..4] and `current_token_id` is at
  // position 5 (not yet written to the KV cache), so RoPE, mask, and
  // `input_pos` must receive `start_step - 1 = 4`.
  ASSERT_THAT(
      CallRunDrafterLoop(*executor, /*start_step=*/5, /*current_token_id=*/2),
      IsOkAndHolds(ElementsAre(5, 7)));

  const DrafterContext& ctx = GetDrafterContext(*executor);
  EXPECT_EQ(*static_cast<const int32_t*>(
                HostAddressOf(ctx.mtp_input_buffers.at("input_pos"))),
            4);
  EXPECT_EQ(GetFirstFloat(ctx.mtp_input_buffers.at("rope_cos")), 4.0f);
  EXPECT_EQ(GetFirstFloat(ctx.mtp_input_buffers.at("mask_local")), 4.0f);
}

TEST_F(LlmLiteRtNpuRunDrafterLoopTest,
       HwMaskUnmasksUpToStartStepMinusOneAndMasksStartStep) {
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor =
      MakeMtpExecutor(MaskUpdateMethod::kWH);
  // Warm-start activations have peak magnitude at index 2 -> argmax index 6.
  SetWarmVerifyActivations(*executor, {0.0f, 0.0f, 60.0f, 0.0f});

  ASSERT_THAT(
      CallRunDrafterLoop(*executor, /*start_step=*/5, /*current_token_id=*/2),
      IsOkAndHolds(ElementsAre(6, 7)));

  const DrafterContext& ctx = GetDrafterContext(*executor);
  EXPECT_EQ(*static_cast<const int32_t*>(
                HostAddressOf(ctx.mtp_input_buffers.at("input_pos"))),
            4);
  EXPECT_EQ(GetFirstFloat(ctx.mtp_input_buffers.at("rope_cos")), 4.0f);

  const float* mask_vals = static_cast<const float*>(
      HostAddressOf(ctx.mtp_input_buffers.at("mask_local")));
  // Cached positions [0..4] are unmasked (0.0f); unwritten position 5
  // (`start_step`) and [6..7] are masked (< 0.0f).
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(mask_vals[i], 0.0f) << "mask_local[" << i << "]";
  }
  for (int i = 5; i < kContextSize; ++i) {
    EXPECT_LT(mask_vals[i], 0.0f) << "mask_local[" << i << "]";
  }

  // Boundary case: `start_step = 1` queries at `drafter_step = 0` (only slot 0
  // unmasked).
  ASSERT_THAT(
      CallRunDrafterLoop(*executor, /*start_step=*/1, /*current_token_id=*/3),
      IsOkAndHolds(ElementsAre(6, 7)));
  EXPECT_EQ(*static_cast<const int32_t*>(
                HostAddressOf(ctx.mtp_input_buffers.at("input_pos"))),
            0);
  EXPECT_EQ(mask_vals[0], 0.0f);
  for (int i = 1; i < kContextSize; ++i) {
    EXPECT_LT(mask_vals[i], 0.0f) << "mask_local[" << i << "]";
  }
}

TEST_F(LlmLiteRtNpuRunDrafterLoopTest,
       RejectsNonPositiveStartStepOrUninitializedContexts) {
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor =
      MakeMtpExecutor(MaskUpdateMethod::kModel);
  EXPECT_THAT(CallRunDrafterLoop(*executor, /*start_step=*/0,
                                 /*current_token_id=*/2),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("at least one cached token")));
  EXPECT_THAT(CallRunDrafterLoop(*executor, /*start_step=*/-1,
                                 /*current_token_id=*/2),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("at least one cached token")));

  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> no_drafter =
      MakeMtpExecutor(MaskUpdateMethod::kModel,
                      /*with_drafter_contexts=*/false);
  EXPECT_THAT(CallRunDrafterLoop(*no_drafter, /*start_step=*/2,
                                 /*current_token_id=*/1),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Drafter contexts not initialized")));
}

TEST_F(LlmLiteRtNpuRunDrafterLoopTest,
       HwMaskRingBufferWarmupAndDraftLoopUnmaskWrappedWindowSlots) {
  constexpr int kLocalRing = 4;
  constexpr int kWindow = 3;
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor =
      MakeMtpExecutor(MaskUpdateMethod::kWH, /*with_drafter_contexts=*/true,
                      /*uses_ringbuffer=*/true,
                      /*local_cache_length=*/kLocalRing,
                      /*sliding_window_size=*/kWindow);

  // Warmup runs before any token is decoded, with `mask_local` shaped
  // `[1, 1, 1, kLocalRing]` (no batch suffix).
  ASSERT_OK(CallWarmupDrafterInference(*executor));

  const DrafterContext& ctx = GetDrafterContext(*executor);
  const float* mask_vals = static_cast<const float*>(
      HostAddressOf(ctx.mtp_input_buffers.at("mask_local")));

  // `start_step = 1` (`drafter_step = 0`): only physical slot 0 is cached.
  ASSERT_THAT(
      CallRunDrafterLoop(*executor, /*start_step=*/1, /*current_token_id=*/2),
      IsOkAndHolds(ElementsAre(5, 7)));
  EXPECT_EQ(mask_vals[0], 0.0f);
  for (int k = 1; k < kLocalRing; ++k) {
    EXPECT_LT(mask_vals[k], 0.0f) << "mask_local[" << k << "]";
  }

  // `start_step = 6` (`drafter_step = 5`): cached positions [0..5] wrap in the
  // 4-slot ring (`0->t4`, `1->t5`, `2->t2`, `3->t3`). Window 3 over `drafter`
  // query position 5 attends {3, 4, 5} -> slots {3, 0, 1}, masking slot 2.
  ASSERT_THAT(
      CallRunDrafterLoop(*executor, /*start_step=*/6, /*current_token_id=*/2),
      IsOkAndHolds(ElementsAre(5, 7)));
  EXPECT_EQ(mask_vals[0], 0.0f);
  EXPECT_EQ(mask_vals[1], 0.0f);
  EXPECT_LT(mask_vals[2], 0.0f);
  EXPECT_EQ(mask_vals[3], 0.0f);
}

TEST_F(LlmLiteRtNpuRunDrafterLoopTest,
       DrafterScanSignatureSelectsDraftTokensInsteadOfGreedySampling) {
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor = MakeMtpExecutor(
      MaskUpdateMethod::kModel, /*with_drafter_contexts=*/true,
      /*uses_ringbuffer=*/false, /*local_cache_length=*/kContextSize,
      /*sliding_window_size=*/std::nullopt,
      /*drafter_scan_input_name=*/"logits");

  // The drafter's `logits` are |activations| = |[embedding(4), act(4)]|:
  // step 1 gives [2, 2, 2, 2, 0, 50, 0, 0] (greedy: 5), step 2 gives
  // [4, 4, 4, 4, 0, 0, 0, 100] (greedy: 7). The scan's argmin picks the first
  // zero, index 4, in both steps.
  ASSERT_THAT(
      CallRunDrafterLoop(*executor, /*start_step=*/5, /*current_token_id=*/2),
      IsOkAndHolds(ElementsAre(4, 4)));
}

TEST_F(DrafterContextTest, DrafterAuxContextAliasesDrafterScanInputs) {
  ::litert::Model drafter_model =
      LoadModel(BuildRunDrafterLoopModelBuffer(/*context_size=*/8));
  ::litert::Model aux_model = LoadModel(BuildMtpAuxModelBuffer(
      {{"mask", 8}}, /*with_input_tokens=*/true,
      /*rope_output_name=*/"rope_cos", /*mask_output_name=*/"mask_local",
      /*drafter_scan_input_name=*/"logits"));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(8));

  ASSERT_OK_AND_ASSIGN(DrafterContext drafter_context,
                       DrafterContext::Create(*env_, drafter_model, groups));
  ASSERT_OK_AND_ASSIGN(
      DrafterAuxContext drafter_aux_context,
      DrafterAuxContext::Create(*env_, aux_model, drafter_context, groups,
                                MaskUpdateMethod::kModel));

  EXPECT_TRUE(drafter_aux_context.has_drafter_scan);
  EXPECT_TRUE(SharesMemory(drafter_aux_context.scan_input_buffers.at("logits"),
                           drafter_context.mtp_output_buffers.at("logits")));
  EXPECT_TRUE(
      drafter_aux_context.scan_output_buffers.contains("draft_token_id"));

  // The aliasing survives a move of the auxiliary context.
  DrafterAuxContext moved = std::move(drafter_aux_context);
  EXPECT_TRUE(moved.has_drafter_scan);
  EXPECT_TRUE(SharesMemory(moved.scan_input_buffers.at("logits"),
                           drafter_context.mtp_output_buffers.at("logits")));
}

TEST_F(DrafterContextTest, DrafterAuxContextWithoutDrafterScanSignature) {
  ::litert::Model drafter_model =
      LoadModel(BuildRunDrafterLoopModelBuffer(/*context_size=*/8));
  ::litert::Model aux_model = LoadModel(BuildMtpAuxModelBuffer(
      {{"mask", 8}}, /*with_input_tokens=*/true,
      /*rope_output_name=*/"rope_cos", /*mask_output_name=*/"mask_local"));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(8));

  ASSERT_OK_AND_ASSIGN(DrafterContext drafter_context,
                       DrafterContext::Create(*env_, drafter_model, groups));
  ASSERT_OK_AND_ASSIGN(
      DrafterAuxContext drafter_aux_context,
      DrafterAuxContext::Create(*env_, aux_model, drafter_context, groups,
                                MaskUpdateMethod::kModel));
  EXPECT_FALSE(drafter_aux_context.has_drafter_scan);
  EXPECT_TRUE(drafter_aux_context.scan_input_buffers.empty());
}

TEST_F(DrafterContextTest,
       DrafterAuxContextRejectsDrafterScanInputMissingFromDrafterOutputs) {
  ::litert::Model drafter_model =
      LoadModel(BuildRunDrafterLoopModelBuffer(/*context_size=*/8));
  ::litert::Model aux_model = LoadModel(BuildMtpAuxModelBuffer(
      {{"mask", 8}}, /*with_input_tokens=*/true,
      /*rope_output_name=*/"rope_cos", /*mask_output_name=*/"mask_local",
      /*drafter_scan_input_name=*/"centroid_logits"));
  std::vector<NpuContextGroup> groups;
  groups.push_back(MakeContextGroup(8));

  ASSERT_OK_AND_ASSIGN(DrafterContext drafter_context,
                       DrafterContext::Create(*env_, drafter_model, groups));
  EXPECT_THAT(DrafterAuxContext::Create(*env_, aux_model, drafter_context,
                                        groups, MaskUpdateMethod::kModel),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("centroid_logits")));
}

// Builds a synthetic text-decoder model with `prefill_128` and `decode`
// signatures whose KV cache inputs carry dynamic (`-1`) context dimensions.
std::vector<uint8_t> BuildDynamicKvTextDecoderModelBuffer(
    tflite::TensorType prefill_kv_type, tflite::TensorType decode_kv_type,
    bool include_decode_only_kv = false) {
  flatbuffers::FlatBufferBuilder builder;
  auto opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ABS);
  auto opcodes_vec = builder.CreateVector({opcode});

  auto create_tensor = [&](std::vector<int32_t> dims,
                           std::vector<int32_t> shape_signature,
                           tflite::TensorType type, absl::string_view name) {
    auto sig_vec = shape_signature.empty()
                       ? 0
                       : builder.CreateVector(shape_signature);
    return tflite::CreateTensor(
        builder, builder.CreateVector(dims), type, /*buffer=*/0,
        builder.CreateString(name.data(), name.size()), /*quantization=*/0,
        /*is_variable=*/false, /*sparsity=*/0, sig_vec, /*has_rank=*/true);
  };
  auto create_map = [&](absl::string_view name, uint32_t tensor_index) {
    return tflite::CreateTensorMap(
        builder, builder.CreateString(name.data(), name.size()), tensor_index);
  };

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;

  auto add_signature = [&](absl::string_view sig_name,
                           tflite::TensorType kv_type, bool add_extra_kv) {
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
        create_tensor({1, 1, 8}, {}, tflite::TensorType_FLOAT32, "activations"),
        create_tensor({1, 1, 1, 4}, {1, 1, -1, 4}, kv_type, "kv_cache_k_0"),
        create_tensor({1, 1, 4, 1}, {1, 1, 4, -1}, kv_type, "kv_cache_v_0"),
        create_tensor({1, 1, 8}, {}, tflite::TensorType_FLOAT32, "logits"),
    };
    std::vector<int32_t> sg_inputs = {0, 1, 2};
    std::vector<flatbuffers::Offset<tflite::TensorMap>> inputs_map = {
        create_map("activations", 0),
        create_map("kv_cache_k_0", 1),
        create_map("kv_cache_v_0", 2),
    };
    if (add_extra_kv) {
      tensors.push_back(
          create_tensor({1, 1, 1, 4}, {1, 1, -1, 4}, kv_type, "kv_cache_k_1"));
      sg_inputs.push_back(4);
      inputs_map.push_back(create_map("kv_cache_k_1", 4));
    }
    auto op = tflite::CreateOperator(builder, /*opcode_index=*/0,
                                     builder.CreateVector<int32_t>({0}),
                                     builder.CreateVector<int32_t>({3}));
    const uint32_t subgraph_index = subgraphs.size();
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors), builder.CreateVector(sg_inputs),
        builder.CreateVector<int32_t>({3}), builder.CreateVector({op}),
        builder.CreateString(sig_name.data(), sig_name.size())));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector(inputs_map),
        builder.CreateVector({create_map("logits", 3)}),
        builder.CreateString(sig_name.data(), sig_name.size()),
        subgraph_index));
  };

  add_signature("prefill_128", prefill_kv_type, /*add_extra_kv=*/false);
  add_signature("decode", decode_kv_type, include_decode_only_kv);

  auto buffers_vec = builder.CreateVector({tflite::CreateBuffer(builder)});
  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, builder.CreateVector(subgraphs),
      builder.CreateString("dynamic_kv_text_decoder"), buffers_vec,
      /*metadata_buffer=*/0, /*metadata=*/0, builder.CreateVector(sig_defs));
  tflite::FinishModelBuffer(builder, model);
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

}  // namespace

// Exercises CreateTextDecoderInferenceContext on dynamic-shape KV cache
// signatures.
class LlmLiteRtNpuInferenceContextTest : public DrafterContextTest {
 protected:
  static absl::StatusOr<InferenceContext> CallCreateTextDecoderInferenceContext(
      ::litert::Environment& env,
      ::litert::CompiledModel& text_decoder_compiled_model,
      const ResolvedPrefillSignatures& prefill_signatures,
      absl::string_view decode_signature,
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
          input_kv_cache_buffers) {
    absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> empty;
    return LlmLiteRtNpuCompiledModelExecutor::CreateTextDecoderInferenceContext(
        env, text_decoder_compiled_model, prefill_signatures, decode_signature,
        TextDecoderSignatures::kVerify, input_kv_cache_buffers, empty, empty,
        empty, empty, empty, empty);
  }

  static void ResizeKvSignature(::litert::CompiledModel& compiled_model,
                                absl::string_view signature_name,
                                int context_len, bool include_extra_k = false) {
    const std::vector<int> k_dims = {1, 1, context_len, 4};
    const std::vector<int> v_dims = {1, 1, 4, context_len};
    LITERT_ASSERT_OK(compiled_model.ResizeInputTensor(
        signature_name, "kv_cache_k_0", absl::MakeConstSpan(k_dims)));
    LITERT_ASSERT_OK(compiled_model.ResizeInputTensor(
        signature_name, "kv_cache_v_0", absl::MakeConstSpan(v_dims)));
    if (include_extra_k) {
      LITERT_ASSERT_OK(compiled_model.ResizeInputTensor(
          signature_name, "kv_cache_k_1", absl::MakeConstSpan(k_dims)));
    }
    LITERT_ASSERT_OK_AND_ASSIGN(
        size_t sig_idx, compiled_model.GetSignatureIndex(signature_name));
    LITERT_ASSERT_OK(compiled_model.GetOutputTensorLayouts(
        sig_idx, /*update_allocation=*/true));
  }
};

namespace {

TEST_F(LlmLiteRtNpuInferenceContextTest,
       ResizedDynamicKvCacheInputsMatchDecodeBuffers) {
  const std::vector<uint8_t> model_buffer =
      BuildDynamicKvTextDecoderModelBuffer(tflite::TensorType_INT8,
                                           tflite::TensorType_INT8,
                                           /*include_decode_only_kv=*/true);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      ::litert::CompiledModel::Create(
          *env_,
          ::litert::BufferRef<uint8_t>(model_buffer.data(),
                                       model_buffer.size()),
          ::litert::HwAccelerators::kCpu));

  // Verify the static signature still carries the dynamic dim before resizing.
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto static_prefill_type,
      compiled_model.GetInputTensorType("prefill_128", "kv_cache_k_0"));
  EXPECT_THAT(static_prefill_type.Layout().Dimensions(),
              ElementsAre(1, 1, -1, 4));

  ResizeKvSignature(compiled_model, "prefill_128", /*context_len=*/8);
  ResizeKvSignature(compiled_model, "decode", /*context_len=*/8,
                    /*include_extra_k=*/true);

  absl::flat_hash_map<absl::string_view, TensorBuffer> input_kv_cache_buffers;
  for (absl::string_view key :
       {"kv_cache_k_0", "kv_cache_v_0", "kv_cache_k_1"}) {
    LITERT_ASSERT_OK_AND_ASSIGN(
        TensorBuffer buf, compiled_model.CreateInputBuffer("decode", key));
    input_kv_cache_buffers.insert_or_assign(key, std::move(buf));
  }

  ResolvedPrefillSignatures prefill_sigs;
  prefill_sigs.prefill = "prefill_128";
  ASSERT_OK_AND_ASSIGN(
      InferenceContext ctx,
      CallCreateTextDecoderInferenceContext(*env_, compiled_model, prefill_sigs,
                                            "decode", input_kv_cache_buffers));

  EXPECT_TRUE(ctx.verify_input_buffers.empty());
  ASSERT_TRUE(ctx.prefill_input_buffers.contains("kv_cache_k_0"));
  ASSERT_TRUE(ctx.prefill_input_buffers.contains("kv_cache_v_0"));
  EXPECT_FALSE(ctx.prefill_input_buffers.contains("kv_cache_k_1"));
  EXPECT_EQ(HostAddressOf(ctx.prefill_input_buffers.at("kv_cache_k_0")),
            HostAddressOf(input_kv_cache_buffers.at("kv_cache_k_0")));
  EXPECT_EQ(HostAddressOf(ctx.prefill_input_buffers.at("kv_cache_v_0")),
            HostAddressOf(input_kv_cache_buffers.at("kv_cache_v_0")));
}

TEST_F(LlmLiteRtNpuInferenceContextTest,
       MismatchedDynamicKvCacheDimsReturnErrorWithShapes) {
  const std::vector<uint8_t> model_buffer =
      BuildDynamicKvTextDecoderModelBuffer(tflite::TensorType_INT8,
                                           tflite::TensorType_INT8);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      ::litert::CompiledModel::Create(
          *env_,
          ::litert::BufferRef<uint8_t>(model_buffer.data(),
                                       model_buffer.size()),
          ::litert::HwAccelerators::kCpu));

  ResizeKvSignature(compiled_model, "prefill_128", /*context_len=*/4);
  ResizeKvSignature(compiled_model, "decode", /*context_len=*/8);

  absl::flat_hash_map<absl::string_view, TensorBuffer> input_kv_cache_buffers;
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer k_buf,
      compiled_model.CreateInputBuffer("decode", "kv_cache_k_0"));
  input_kv_cache_buffers.insert_or_assign("kv_cache_k_0", std::move(k_buf));

  ResolvedPrefillSignatures prefill_sigs;
  prefill_sigs.prefill = "prefill_128";
  EXPECT_THAT(
      CallCreateTextDecoderInferenceContext(*env_, compiled_model, prefill_sigs,
                                            "decode", input_kv_cache_buffers),
      StatusIs(absl::StatusCode::kInvalidArgument,
               ::testing::AllOf(HasSubstr("dims=[1, 1, 4, 4]"),
                                HasSubstr("dims=[1, 1, 8, 4]"))));
}

TEST_F(LlmLiteRtNpuInferenceContextTest,
       ResizedDynamicFloat32PrefillKvAllocatesSeparateBuffer) {
  const std::vector<uint8_t> model_buffer =
      BuildDynamicKvTextDecoderModelBuffer(tflite::TensorType_FLOAT32,
                                           tflite::TensorType_INT8);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      ::litert::CompiledModel::Create(
          *env_,
          ::litert::BufferRef<uint8_t>(model_buffer.data(),
                                       model_buffer.size()),
          ::litert::HwAccelerators::kCpu));

  ResizeKvSignature(compiled_model, "prefill_128", /*context_len=*/8);
  ResizeKvSignature(compiled_model, "decode", /*context_len=*/8);

  absl::flat_hash_map<absl::string_view, TensorBuffer> input_kv_cache_buffers;
  for (absl::string_view key : {"kv_cache_k_0", "kv_cache_v_0"}) {
    LITERT_ASSERT_OK_AND_ASSIGN(
        TensorBuffer buf, compiled_model.CreateInputBuffer("decode", key));
    input_kv_cache_buffers.insert_or_assign(key, std::move(buf));
  }

  ResolvedPrefillSignatures prefill_sigs;
  prefill_sigs.prefill = "prefill_128";
  ASSERT_OK_AND_ASSIGN(
      InferenceContext ctx,
      CallCreateTextDecoderInferenceContext(*env_, compiled_model, prefill_sigs,
                                            "decode", input_kv_cache_buffers));

  EXPECT_TRUE(ctx.verify_input_buffers.empty());
  ASSERT_TRUE(ctx.prefill_input_buffers.contains("kv_cache_k_0"));
  EXPECT_NE(HostAddressOf(ctx.prefill_input_buffers.at("kv_cache_k_0")),
            HostAddressOf(input_kv_cache_buffers.at("kv_cache_k_0")));
  LITERT_ASSERT_OK_AND_ASSIGN(
      RankedTensorType prefill_k_type,
      ctx.prefill_input_buffers.at("kv_cache_k_0").TensorType());
  EXPECT_EQ(prefill_k_type.ElementType(), ElementType::Float32);
  EXPECT_THAT(prefill_k_type.Layout().Dimensions(), ElementsAre(1, 1, 8, 4));

  ASSERT_TRUE(ctx.prefill_input_buffers.contains("kv_cache_v_0"));
  EXPECT_NE(HostAddressOf(ctx.prefill_input_buffers.at("kv_cache_v_0")),
            HostAddressOf(input_kv_cache_buffers.at("kv_cache_v_0")));
  LITERT_ASSERT_OK_AND_ASSIGN(
      RankedTensorType prefill_v_type,
      ctx.prefill_input_buffers.at("kv_cache_v_0").TensorType());
  EXPECT_EQ(prefill_v_type.ElementType(), ElementType::Float32);
  EXPECT_THAT(prefill_v_type.Layout().Dimensions(), ElementsAre(1, 1, 4, 8));
}

// Builds a synthetic text decoder model with a `decode` signature that maps
// `embeddings` [1, 1, 4] to `logits` [1, 1, 8] by concatenating the embeddings
// with themselves. With `BuildLookupEmbedderModelBuffer`, every logit equals
// the id of the decoded token.
std::vector<uint8_t> BuildDecodeTextDecoderModelBuffer() {
  flatbuffers::FlatBufferBuilder builder;
  auto concat_opcode = tflite::CreateOperatorCode(
      builder, tflite::BuiltinOperator_CONCATENATION);
  auto opcodes_vec = builder.CreateVector({concat_opcode});
  auto buffers_vec = builder.CreateVector({tflite::CreateBuffer(builder)});

  auto create_tensor = [&](absl::Span<const int32_t> dims,
                           absl::string_view name) {
    return tflite::CreateTensor(builder,
                                builder.CreateVector(dims.data(), dims.size()),
                                tflite::TensorType_FLOAT32, /*buffer=*/0,
                                builder.CreateString(name.data(), name.size()));
  };
  auto tensors_vec =
      builder.CreateVector({create_tensor({1, 1, 4}, "embeddings"),
                            create_tensor({1, 1, 8}, "logits")});
  auto concat_op = tflite::CreateOperator(
      builder, /*opcode_index=*/0, builder.CreateVector<int32_t>({0, 0}),
      builder.CreateVector<int32_t>({1}),
      tflite::BuiltinOptions_ConcatenationOptions,
      tflite::CreateConcatenationOptions(builder, /*axis=*/2).Union());
  auto subgraph = tflite::CreateSubGraph(
      builder, tensors_vec, builder.CreateVector<int32_t>({0}),
      builder.CreateVector<int32_t>({1}), builder.CreateVector({concat_op}),
      builder.CreateString("decode"));

  auto create_map = [&](absl::string_view name, uint32_t tensor_index) {
    return tflite::CreateTensorMap(
        builder, builder.CreateString(name.data(), name.size()), tensor_index);
  };
  auto sig_def = tflite::CreateSignatureDef(
      builder, builder.CreateVector({create_map("embeddings", 0)}),
      builder.CreateVector({create_map("logits", 1)}),
      builder.CreateString("decode"), /*subgraph_index=*/0);

  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, builder.CreateVector({subgraph}),
      builder.CreateString("text_decoder_model"), buffers_vec,
      /*metadata_buffer=*/0, /*metadata=*/0, builder.CreateVector({sig_def}));
  tflite::FinishModelBuffer(builder, model);
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

int32_t GetFirstInt32(const TensorBuffer& buffer) {
  return *static_cast<const int32_t*>(HostAddressOf(buffer));
}

}  // namespace

// Exercises LlmLiteRtNpuCompiledModelExecutor::DecodeLogits and the constrained
// branch of Decode on a decode-capable executor to verify that, between calls,
// `current_step_` stays equal to the processed token count (pending input
// token included), and that each token is decoded at its own position.
class LlmLiteRtNpuDecodeStepTest : public DrafterContextTest {
 protected:
  static constexpr int kContextSize = 8;

  // The positions and the token id the auxiliary models were last run with.
  struct DecodeInputs {
    int rope_position;
    int mask_time_step;
    int mask_token;
    int cache_position;
  };

  const ::litert::Model& KeepModel(std::vector<uint8_t> buffer) {
    loaded_models_.push_back(
        std::make_unique<::litert::Model>(LoadModel(std::move(buffer))));
    return *loaded_models_.back();
  }

  ::litert::CompiledModel CompileModel(std::vector<uint8_t> buffer) {
    model_buffers_.push_back(std::move(buffer));
    const std::vector<uint8_t>& stored = model_buffers_.back();
    ::litert::Expected<::litert::CompiledModel> compiled_model =
        ::litert::CompiledModel::Create(
            *env_, ::litert::BufferRef<uint8_t>(stored.data(), stored.size()),
            ::litert::HwAccelerators::kCpu);
    ABSL_CHECK(compiled_model.HasValue());
    return std::move(*compiled_model);
  }

  // Creates an executor that decodes with the text decoder of
  // `BuildDecodeTextDecoderModelBuffer`, the `rope` and `mask` signatures of
  // `BuildMtpAuxModelBuffer` and a hardware KV cache update.
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> MakeDecodeExecutor() {
    absl::StatusOr<ModelAssets> model_assets =
        ModelAssets::Create("dummy_model");
    ABSL_CHECK_OK(model_assets);
    absl::StatusOr<LlmExecutorSettings> settings =
        LlmExecutorSettings::CreateDefault(*std::move(model_assets),
                                           Backend::NPU);
    ABSL_CHECK_OK(settings);
    settings->SetMaxNumTokens(kContextSize);

    NpuContextGroup group = MakeContextGroup(kContextSize);
    group.decode_signature = "decode";
    group.decode_aux_signatures.rope = "rope";
    group.decode_aux_signatures.mask = "mask";
    InferenceContext& decoder_ctx = group.text_decoder_inference_context;
    decoder_ctx.prefill_input_buffers.emplace(
        TextDecoderSignatures::kInputEmbeddings,
        CreateTensorBufferWithDims(std::vector<float>(16, 0.0f),
                                   ElementType::Float32, {1, 4, 4}));
    decoder_ctx.decode_input_buffers.emplace(
        TextDecoderSignatures::kInputEmbeddings,
        CreateTensorBufferWithDims(std::vector<float>(4, 0.0f),
                                   ElementType::Float32, {1, 1, 4}));
    decoder_ctx.decode_output_buffers.emplace(
        TextDecoderSignatures::kDecodeLogitsOutput,
        CreateTensorBufferWithDims(std::vector<float>(8, 0.0f),
                                   ElementType::Float32, {1, 1, 8}));

    const ::litert::Model& embedder_model =
        KeepModel(BuildLookupEmbedderModelBuffer());
    EmbedderOnlyModelResources resources(embedder_model);
    ResolvedPrefillSignatures prefill_sigs{.size = 4,
                                           .embedder = "prefill_embedder_4"};
    absl::StatusOr<NpuEmbedder> embedder = NpuEmbedder::Create(
        *env_, resources, *settings, prefill_sigs,
        decoder_ctx.prefill_input_buffers, decoder_ctx.decode_input_buffers,
        decoder_ctx.verify_input_buffers, /*has_per_layer_embeddings=*/false);
    ABSL_CHECK_OK(embedder);

    ::litert::CompiledModel decoder =
        CompileModel(BuildDecodeTextDecoderModelBuffer());
    ::litert::CompiledModel aux = CompileModel(BuildMtpAuxModelBuffer(
        {{"mask", kContextSize}}, /*with_input_tokens=*/true,
        /*rope_output_name=*/"rope_cos", /*mask_output_name=*/"mask_local"));

    // The executor rebinds the RoPE, mask and KV cache components to its own
    // auxiliary model and to the layout of its active context group.
    InferenceContext rope_ctx;
    rope_ctx.decode_input_buffers.emplace(
        RopeSignatures::kInputPos,
        CreateTensorBufferWithDims(std::vector<int32_t>{-1}, ElementType::Int32,
                                   {1}));
    rope_ctx.decode_output_buffers.emplace(
        "rope_cos",
        CreateTensorBufferWithDims(std::vector<float>(8, 0.0f),
                                   ElementType::Float32, {1, 1, 8}));
    absl::StatusOr<NpuRope> rope =
        NpuRope::CreateForTest(&aux, std::move(rope_ctx));
    ABSL_CHECK_OK(rope);

    InferenceContext mask_ctx;
    mask_ctx.decode_input_buffers.emplace(
        MaskSignatures::kMaskInputTimeStep,
        CreateTensorBufferWithDims(std::vector<int32_t>{-1}, ElementType::Int32,
                                   {1}));
    mask_ctx.decode_input_buffers.emplace(
        MaskSignatures::kMaskInputTokens,
        CreateTensorBufferWithDims(std::vector<int32_t>{-1}, ElementType::Int32,
                                   {1}));
    mask_ctx.decode_output_buffers.emplace(
        MaskSignatures::kMaskLocal,
        CreateTensorBufferWithDims(std::vector<float>(kContextSize, 0.0f),
                                   ElementType::Float32,
                                   {1, 1, 1, kContextSize}));
    absl::StatusOr<NpuMask> mask = NpuMask::CreateForTest(
        MaskUpdateMethod::kModel, &aux, std::move(mask_ctx), &group.layout);
    ABSL_CHECK_OK(mask);

    // Without KV cache buffers in its context, the hardware KV cache update
    // only reads `input_pos`.
    InferenceContext cache_ctx;
    cache_ctx.decode_input_buffers.emplace(
        CacheUpdateSignatures::kInputPos,
        CreateTensorBufferWithDims(std::vector<int32_t>{-1}, ElementType::Int32,
                                   {1}));
    absl::StatusOr<NpuKVCache> cache = NpuKVCache::CreateForTest(
        KVCacheUpdateMethod::kWH, /*compiled_model=*/nullptr,
        std::move(cache_ctx), /*kv_quant_params=*/{}, &group.layout);
    ABSL_CHECK_OK(cache);

    NpuGraphLayout initial_layout = group.layout;
    std::vector<NpuContextGroup> groups;
    groups.push_back(std::move(group));
    return absl::WrapUnique(new LlmLiteRtNpuCompiledModelExecutor(
        std::move(*settings), *env_, NpuAuxiliaryContext(std::move(aux)),
        std::move(decoder), std::move(groups), {kContextSize},
        /*prefill_signature_map=*/{}, prefill_sigs,
        LlmLiteRtNpuCompiledModelExecutor::LogitsQuantizationParams{
            .scale = 1.0f, .zero_point = 0},
        /*kv_cache_init_value=*/0,
        LlmLiteRtNpuCompiledModelExecutor::SpeculativeDecodingType::kNone,
        /*drafter_context=*/std::nullopt,
        /*drafter_aux_context=*/std::nullopt, std::move(*embedder),
        std::move(*rope), std::move(*mask), std::move(*cache),
        /*text_decoder_model=*/nullptr, /*llm_metadata=*/nullptr,
        /*executor_metadata=*/nullptr, /*is_dynamic_model=*/false,
        /*dynamic_kv_cache_capacity=*/0, std::move(initial_layout)));
  }

  // Puts the executor in the state after a prefill of `prefill_ids`: all but
  // the last id are processed and the last one is the pending input token.
  static void SetStateAfterPrefill(LlmLiteRtNpuCompiledModelExecutor& executor,
                                   const std::vector<int>& prefill_ids) {
    ABSL_CHECK(!prefill_ids.empty());
    executor.processed_tokens_.AddProcessedTokens(
        std::vector<int>(prefill_ids.begin(), prefill_ids.end() - 1));
    auto pending = std::make_shared<TokenData>(prefill_ids.back());
    ABSL_CHECK_OK(executor.main_embedder_.LookupDecode(pending.get()));
    ABSL_CHECK_OK(executor.processed_tokens_.AddPendingInputToken({pending}));
    executor.current_step_ = prefill_ids.size();
  }

  static DecodeInputs GetLastDecodeInputs(
      const LlmLiteRtNpuCompiledModelExecutor& executor) {
    const auto& rope_inputs =
        executor.main_rope_.Context().decode_input_buffers;
    const auto& mask_inputs =
        executor.main_mask_.Context().decode_input_buffers;
    const auto& cache_inputs =
        executor.main_cache_.Context().decode_input_buffers;
    return DecodeInputs{
        .rope_position =
            GetFirstInt32(rope_inputs.at(RopeSignatures::kInputPos)),
        .mask_time_step =
            GetFirstInt32(mask_inputs.at(MaskSignatures::kMaskInputTimeStep)),
        .mask_token =
            GetFirstInt32(mask_inputs.at(MaskSignatures::kMaskInputTokens)),
        .cache_position =
            GetFirstInt32(cache_inputs.at(CacheUpdateSignatures::kInputPos)),
    };
  }

  static const ProcessedTokens& GetProcessedTokens(
      const LlmLiteRtNpuCompiledModelExecutor& executor) {
    return executor.processed_tokens_;
  }

  // Returns the `ExecutorInputs` that `Tasks::Score` passes to `DecodeLogits`
  // to decode `token_id`.
  ExecutorInputs MakeTokenInputs(int token_id) {
    return ExecutorInputs(
        ExecutorTextData(CreateTensorBufferWithDims(
            std::vector<int32_t>{token_id}, ElementType::Int32, {1, 1})),
        /*vision_data=*/std::nullopt,
        /*audio_data=*/std::nullopt);
  }

  std::vector<std::unique_ptr<::litert::Model>> loaded_models_;
};

namespace {

MATCHER_P4(DecodeInputsAre, rope_position, mask_time_step, mask_token,
           cache_position, "") {
  *result_listener << "rope_position=" << arg.rope_position
                   << ", mask_time_step=" << arg.mask_time_step
                   << ", mask_token=" << arg.mask_token
                   << ", cache_position=" << arg.cache_position;
  return arg.rope_position == rope_position &&
         arg.mask_time_step == mask_time_step && arg.mask_token == mask_token &&
         arg.cache_position == cache_position;
}

// Returns the token ids of the only output candidate.
std::vector<int> TokenIdsOf(const ProcessedTokens& processed_tokens) {
  std::vector<std::vector<int>> tokens = processed_tokens.GetCopyOfTokens();
  ABSL_CHECK_EQ(tokens.size(), 1);
  return tokens[0];
}

std::vector<float> LogitsOf(const TensorBuffer& logits) {
  const float* data = static_cast<const float*>(HostAddressOf(logits));
  return std::vector<float>(data, data + 8);
}

// `Tasks::Score` calls `DecodeLogits` with the last prefill token, which
// replaces the pending input token, then with each target token.
TEST_F(LlmLiteRtNpuDecodeStepTest,
       ScoringDecodeLogitsKeepsStepEqualToTokenCount) {
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor =
      MakeDecodeExecutor();
  SetStateAfterPrefill(*executor, {1, 2, 3});
  ASSERT_THAT(executor->GetCurrentStep(), IsOkAndHolds(3));

  const std::vector<int> score_ids = {3, 5, 6};
  for (int i = 0; i < score_ids.size(); ++i) {
    SCOPED_TRACE(absl::StrCat("DecodeLogits call ", i));
    const int expected_position = 2 + i;
    ASSERT_OK_AND_ASSIGN(TensorBuffer logits,
                         executor->DecodeLogits(MakeTokenInputs(score_ids[i])));
    // The logits are those of `score_ids[i]`, decoded at its own position.
    EXPECT_THAT(LogitsOf(logits), Each(static_cast<float>(score_ids[i])));
    EXPECT_THAT(GetLastDecodeInputs(*executor),
                DecodeInputsAre(expected_position, expected_position,
                                score_ids[i], expected_position));
    EXPECT_THAT(executor->GetCurrentStep(),
                IsOkAndHolds(expected_position + 1));
    EXPECT_EQ(GetProcessedTokens(*executor).TokenCount(),
              expected_position + 1);
  }

  EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(5));
  EXPECT_EQ(GetProcessedTokens(*executor).TokenCount(), 5);
  // No pending input token is left: the next unprocessed step is empty.
  EXPECT_THAT(GetProcessedTokens(*executor).GetNextUnprocessedToken().token,
              IsEmpty());
  EXPECT_THAT(TokenIdsOf(GetProcessedTokens(*executor)),
              ElementsAre(1, 2, 3, 5, 6));
}

// The constrained branch of `Decode` runs `DecodeLogits` on the pending input
// token and adds the sampled token as the next pending input token.
TEST_F(LlmLiteRtNpuDecodeStepTest,
       ConstrainedDecodeKeepsStepEqualToTokenCount) {
  std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor =
      MakeDecodeExecutor();
  SetStateAfterPrefill(*executor, {1, 2, 3});

  // All logits are equal, so greedy sampling picks the only token that the
  // constraint allows.
  FakeConstraint constraint({6, 7}, /*vocabulary_size=*/8);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConstrainedDecoder> constrained_decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));
  ExecutorDecodeParams decode_params;
  decode_params.SetConstrainedDecoder(constrained_decoder.get());

  EXPECT_THAT(executor->Decode(decode_params),
              IsOkAndHolds(ElementsAre(ElementsAre(6))));
  EXPECT_THAT(GetLastDecodeInputs(*executor), DecodeInputsAre(2, 2, 3, 2));
  EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(4));
  EXPECT_EQ(GetProcessedTokens(*executor).TokenCount(), 4);

  EXPECT_THAT(executor->Decode(decode_params),
              IsOkAndHolds(ElementsAre(ElementsAre(7))));
  EXPECT_THAT(GetLastDecodeInputs(*executor), DecodeInputsAre(3, 3, 6, 3));
  EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(5));
  EXPECT_EQ(GetProcessedTokens(*executor).TokenCount(), 5);
  EXPECT_THAT(TokenIdsOf(GetProcessedTokens(*executor)),
              ElementsAre(1, 2, 3, 6, 7));
}

TEST(SelectActiveAuxiliarySignaturesTest, SkipsUnusedMaskAndCacheSignatures) {
  const std::vector<absl::string_view> all_sigs = {
      "prefill_rope_128",
      "decode_rope",
      "verify_rope",
      "prefill_mask_128_cache_1024",
      "decode_mask_cache_1024",
      "verify_mask_cache_1024",
      "prefill_cache_update_128_cache_1024",
      "decode_cache_update_cache_1024",
      "verify_cache_update_cache_1024",
  };
  NpuContextGroup group;
  group.context_size = 1024;
  group.prefill_signatures = BuildResolvedPrefillSignatures(
      /*prefill_size=*/128, /*context_size=*/1024);
  group.decode_aux_signatures = {
      .mask = "decode_mask_cache_1024",
      .rope = "decode_rope",
      .cache_update = "decode_cache_update_cache_1024",
  };
  group.verify_aux_signatures = {
      .mask = "verify_mask_cache_1024",
      .rope = "verify_rope",
      .cache_update = "verify_cache_update_cache_1024",
  };
  std::vector<NpuContextGroup> groups;
  groups.push_back(std::move(group));

  // Neither skipped -> empty (compile all).
  EXPECT_THAT(
      SelectActiveAuxiliarySignatures(all_sigs, groups,
                                      /*skip_mask_signatures=*/false,
                                      /*skip_cache_update_signatures=*/false),
      testing::IsEmpty());

  // Skip mask only.
  EXPECT_THAT(
      SelectActiveAuxiliarySignatures(all_sigs, groups,
                                      /*skip_mask_signatures=*/true,
                                      /*skip_cache_update_signatures=*/false),
      testing::ElementsAre("prefill_rope_128", "decode_rope", "verify_rope",
                           "prefill_cache_update_128_cache_1024",
                           "decode_cache_update_cache_1024",
                           "verify_cache_update_cache_1024"));

  // Skip cache_update only.
  EXPECT_THAT(
      SelectActiveAuxiliarySignatures(all_sigs, groups,
                                      /*skip_mask_signatures=*/false,
                                      /*skip_cache_update_signatures=*/true),
      testing::ElementsAre("prefill_rope_128", "decode_rope", "verify_rope",
                           "prefill_mask_128_cache_1024",
                           "decode_mask_cache_1024", "verify_mask_cache_1024"));

  // Skip both -> only RoPE signatures compiled.
  EXPECT_THAT(
      SelectActiveAuxiliarySignatures(all_sigs, groups,
                                      /*skip_mask_signatures=*/true,
                                      /*skip_cache_update_signatures=*/true),
      testing::ElementsAre("prefill_rope_128", "decode_rope", "verify_rope"));
}

TEST(SelectActiveAuxiliarySignaturesTest,
     UsesExactResolvedNamesNotSubstringMatching) {
  // Even if a resolved RoPE signature contains the substring "mask", exact
  // selection keeps it while skipping the resolved mask/cache signatures.
  const std::vector<absl::string_view> all_sigs = {
      "prefill_rope_128", "rope_mask_tag", "prefill_mask_128",
      "decode_mask",      "cache_update",  "unused_extra_sig",
  };
  NpuContextGroup group;
  group.prefill_signatures.rope = "prefill_rope_128";
  group.prefill_signatures.mask = "prefill_mask_128";
  group.decode_aux_signatures = {
      .mask = "decode_mask",
      .rope = "rope_mask_tag",
      .cache_update = "cache_update",
  };
  std::vector<NpuContextGroup> groups;
  groups.push_back(std::move(group));

  EXPECT_THAT(
      SelectActiveAuxiliarySignatures(all_sigs, groups,
                                      /*skip_mask_signatures=*/true,
                                      /*skip_cache_update_signatures=*/true),
      testing::ElementsAre("prefill_rope_128", "rope_mask_tag"));
  EXPECT_THAT(
      SelectActiveAuxiliarySignatures(all_sigs, groups,
                                      /*skip_mask_signatures=*/true,
                                      /*skip_cache_update_signatures=*/false),
      testing::ElementsAre("prefill_rope_128", "rope_mask_tag",
                           "cache_update"));
}

TEST(SelectActiveAuxiliarySignaturesTest, ReturnsEmptyWhenAllOrNoneFiltered) {
  NpuContextGroup group;
  group.prefill_signatures =
      BuildResolvedPrefillSignatures(/*prefill_size=*/128, /*context_size=*/0);
  group.decode_aux_signatures = {
      .mask = "decode_mask",
      .rope = "decode_rope",
      .cache_update = "decode_cache_update",
  };
  std::vector<NpuContextGroup> groups;
  groups.push_back(std::move(group));

  const std::vector<absl::string_view> mask_only = {"prefill_mask_128",
                                                    "decode_mask"};
  // Would filter out all signatures -> return empty to avoid invalid empty
  // SetSelectedSignatures call.
  EXPECT_THAT(
      SelectActiveAuxiliarySignatures(mask_only, groups,
                                      /*skip_mask_signatures=*/true,
                                      /*skip_cache_update_signatures=*/true),
      testing::IsEmpty());

  const std::vector<absl::string_view> rope_only = {"prefill_rope_128",
                                                    "decode_rope"};
  // Nothing filtered out -> return empty (default compile all).
  EXPECT_THAT(
      SelectActiveAuxiliarySignatures(rope_only, groups,
                                      /*skip_mask_signatures=*/true,
                                      /*skip_cache_update_signatures=*/true),
      testing::IsEmpty());
}

struct AuxTestTensorSpec {
  std::string name;
  std::vector<int32_t> dims;
  tflite::TensorType type = tflite::TensorType_FLOAT32;
};

struct AuxTestSigSpec {
  std::string key;
  std::vector<AuxTestTensorSpec> inputs;
  std::vector<AuxTestTensorSpec> outputs;
};

// Builds a valid FlatBuffer TFLite model containing one subgraph per entry of
// `sigs`, each computing a trivial ADD of zero constants for its outputs.
std::vector<uint8_t> BuildAuxTestModelBuffer(
    const std::vector<AuxTestSigSpec>& sigs) {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector(
      {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD)});
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(builder)};
  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;

  auto elem_bytes = [](tflite::TensorType type) -> size_t {
    switch (type) {
      case tflite::TensorType_BOOL:
        return sizeof(bool);
      case tflite::TensorType_INT32:
        return sizeof(int32_t);
      default:
        return sizeof(float);
    }
  };

  for (size_t s = 0; s < sigs.size(); ++s) {
    const auto& spec = sigs[s];
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
    std::vector<int32_t> sg_inputs;
    std::vector<int32_t> sg_outputs;
    std::vector<flatbuffers::Offset<tflite::Operator>> ops;
    std::vector<flatbuffers::Offset<tflite::TensorMap>> in_maps;
    std::vector<flatbuffers::Offset<tflite::TensorMap>> out_maps;

    for (const auto& in : spec.inputs) {
      const int32_t tid = static_cast<int32_t>(tensors.size());
      tensors.push_back(tflite::CreateTensor(
          builder, builder.CreateVector(in.dims), in.type, 0,
          builder.CreateString(in.name)));
      sg_inputs.push_back(tid);
      in_maps.push_back(
          tflite::CreateTensorMap(builder, builder.CreateString(in.name), tid));
    }
    for (const auto& out : spec.outputs) {
      size_t count = 1;
      for (int32_t d : out.dims) count *= static_cast<size_t>(d);
      std::vector<uint8_t> zeros(count * elem_bytes(out.type), 0);
      const uint32_t buf_idx = static_cast<uint32_t>(buffers.size());
      buffers.push_back(
          tflite::CreateBuffer(builder, builder.CreateVector(zeros)));
      const int32_t const_tid = static_cast<int32_t>(tensors.size());
      tensors.push_back(tflite::CreateTensor(
          builder, builder.CreateVector(out.dims), out.type, buf_idx,
          builder.CreateString(absl::StrCat("zero_", out.name))));
      const int32_t out_tid = static_cast<int32_t>(tensors.size());
      tensors.push_back(tflite::CreateTensor(
          builder, builder.CreateVector(out.dims), out.type, 0,
          builder.CreateString(out.name)));
      ops.push_back(tflite::CreateOperator(
          builder, /*opcode_index=*/0,
          builder.CreateVector<int32_t>({const_tid, const_tid}),
          builder.CreateVector<int32_t>({out_tid})));
      sg_outputs.push_back(out_tid);
      out_maps.push_back(tflite::CreateTensorMap(
          builder, builder.CreateString(out.name), out_tid));
    }
    auto key_str = builder.CreateString(spec.key);
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors), builder.CreateVector(sg_inputs),
        builder.CreateVector(sg_outputs), builder.CreateVector(ops), key_str));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector(in_maps), builder.CreateVector(out_maps),
        key_str, static_cast<uint32_t>(s)));
  }

  tflite::FinishModelBuffer(
      builder, tflite::CreateModel(builder, /*version=*/3, opcodes,
                                   builder.CreateVector(subgraphs),
                                   builder.CreateString("aux_test"),
                                   builder.CreateVector(buffers), 0, 0,
                                   builder.CreateVector(sig_defs)));
  return {builder.GetBufferPointer(),
          builder.GetBufferPointer() + builder.GetSize()};
}

TEST_F(DrafterContextTest,
       AuxSnapshotSupportsPrunedModelAndCreatesRealMaskAndKVCache) {
  constexpr int kPrefillLen = 4;
  constexpr int kVerifyLen = 2;
  constexpr int kLocalCap = 8;
  constexpr int kGlobalCap = 16;
  constexpr int kDim = 4;

  auto make_rope_sig = [&](std::string key, int seq_len) {
    return AuxTestSigSpec{
        std::move(key),
        {{"input_pos", {seq_len}, tflite::TensorType_INT32}},
        {{"pos_emb_cos", {1, seq_len, 1, kDim}},
         {"pos_emb_sin", {1, seq_len, 1, kDim}}},
    };
  };
  auto make_mask_sig = [&](std::string key, int seq_len) {
    return AuxTestSigSpec{
        std::move(key),
        {{"time_step", {1}, tflite::TensorType_INT32},
         {"input_tokens", {1, seq_len}, tflite::TensorType_INT32},
         {"valid_mask", {seq_len}, tflite::TensorType_BOOL}},
        {{"mask_local", {1, 1, seq_len, kLocalCap + seq_len}},
         {"mask_global", {1, 1, seq_len, kGlobalCap + seq_len}}},
    };
  };
  auto make_cache_sig = [&](std::string key, int seq_len) {
    return AuxTestSigSpec{
        std::move(key),
        {{"input_pos", {seq_len}, tflite::TensorType_INT32},
         {"valid_mask", {seq_len}, tflite::TensorType_BOOL},
         {"kv_cache_k_0", {1, 1, kLocalCap, kDim}},
         {"kv_cache_v_0", {1, 1, kDim, kLocalCap}},
         {"kv_slice_k_0", {1, 1, seq_len, kDim}},
         {"kv_slice_v_0", {1, 1, kDim, seq_len}}},
        {{"kv_cache_k_0", {1, 1, kLocalCap, kDim}},
         {"kv_cache_v_0", {1, 1, kDim, kLocalCap}}},
    };
  };

  const std::vector<AuxTestSigSpec> rope_sigs = {
      make_rope_sig("prefill_rope_4", kPrefillLen),
      make_rope_sig("decode_rope", 1),
      make_rope_sig("verify_rope", kVerifyLen),
  };
  std::vector<AuxTestSigSpec> all_sigs = rope_sigs;
  all_sigs.push_back(make_mask_sig("prefill_mask_4_cache_16", kPrefillLen));
  all_sigs.push_back(make_mask_sig("decode_mask_cache_16", 1));
  all_sigs.push_back(make_mask_sig("verify_mask_cache_16", kVerifyLen));
  all_sigs.push_back(
      make_cache_sig("prefill_cache_update_4_cache_16", kPrefillLen));
  all_sigs.push_back(make_cache_sig("decode_cache_update_cache_16", 1));
  all_sigs.push_back(
      make_cache_sig("verify_cache_update_cache_16", kVerifyLen));

  const std::vector<uint8_t> full_buffer = BuildAuxTestModelBuffer(all_sigs);
  ResolvedAuxiliarySignatures decode_aux;
  ResolvedAuxiliarySignatures verify_aux;
  std::optional<AuxSignatureMetadataMap> aux_metadata;

  // Scope the full Model so it is destroyed before NpuMask::Create and
  // NpuKVCache::Create run, proving neither holds references to the Model or
  // queries unselected/pruned signatures after compilation.
  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto full_model,
        ::litert::Model::CreateFromBuffer(
            *env_, ::litert::BufferRef<uint8_t>(full_buffer.data(),
                                                full_buffer.size())));
    decode_aux =
        BuildResolvedDecodeAuxiliarySignatures(full_model, kGlobalCap);
    verify_aux =
        BuildResolvedVerifyAuxiliarySignatures(full_model, kGlobalCap);
    EXPECT_EQ(decode_aux.mask, "decode_mask_cache_16");
    EXPECT_EQ(decode_aux.rope, "decode_rope");
    EXPECT_EQ(decode_aux.cache_update, "decode_cache_update_cache_16");
    EXPECT_EQ(verify_aux.mask, "verify_mask_cache_16");
    EXPECT_EQ(verify_aux.rope, "verify_rope");
    EXPECT_EQ(verify_aux.cache_update, "verify_cache_update_cache_16");

    ASSERT_OK_AND_ASSIGN(aux_metadata,
                         SnapshotAuxSignatureMetadata(full_model));

    // Compile the SAME shared Model via CreateNpuAuxiliaryContext with
    // selected_signatures selecting only RoPE, and verify LiteRT actually
    // rejects unselected signatures.
    ASSERT_OK_AND_ASSIGN(ModelAssets assets, ModelAssets::Create("dummy"));
    ASSERT_OK_AND_ASSIGN(
        LlmExecutorSettings settings,
        LlmExecutorSettings::CreateDefault(std::move(assets), Backend::NPU));
    const std::vector<std::string> selected = {"prefill_rope_4", "decode_rope",
                                               "verify_rope"};
    ASSERT_OK_AND_ASSIGN(
        auto aux_context,
        CreateNpuAuxiliaryContext(*env_, full_model, settings,
                                  /*is_dynamic_model=*/false, selected));
    const auto& selected_compiled = aux_context.npu_auxiliary_compiled_model;
    EXPECT_TRUE(
        selected_compiled.CreateInputBuffer("prefill_rope_4", "input_pos")
            .HasValue());
    EXPECT_FALSE(selected_compiled
                     .CreateInputBuffer("prefill_mask_4_cache_16", "time_step")
                     .HasValue());
    EXPECT_FALSE(
        selected_compiled.CreateInputBuffer("decode_mask_cache_16", "time_step")
            .HasValue());
    EXPECT_FALSE(
        selected_compiled.CreateInputBuffer("verify_mask_cache_16", "time_step")
            .HasValue());
    EXPECT_FALSE(
        selected_compiled
            .CreateInputBuffer("prefill_cache_update_4_cache_16", "input_pos")
            .HasValue());
    EXPECT_FALSE(selected_compiled
                     .CreateInputBuffer("decode_cache_update_cache_16",
                                        "input_pos")
                     .HasValue());
    EXPECT_FALSE(selected_compiled
                     .CreateInputBuffer("verify_cache_update_cache_16",
                                        "input_pos")
                     .HasValue());
  }

  // Simulate JIT signature pruning (`PruneModelToSignatures`), where the
  // compiled model only contains the 3 selected RoPE signatures and no longer
  // has mask or cache_update signatures in its signature table at all.
  const std::vector<uint8_t> pruned_buffer = BuildAuxTestModelBuffer(rope_sigs);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto pruned_compiled,
      ::litert::CompiledModel::Create(
          *env_, ::litert::BufferRef<uint8_t>(pruned_buffer.data(),
                                              pruned_buffer.size()),
          ::litert::HwAccelerators::kCpu));
  ASSERT_FALSE(pruned_compiled.FindSignature("prefill_mask_4_cache_16"));
  ASSERT_FALSE(pruned_compiled.FindSignature("decode_mask_cache_16"));
  ASSERT_FALSE(
      pruned_compiled.FindSignature("prefill_cache_update_4_cache_16"));

  auto make_f32_buf = [&](std::vector<int32_t> dims) {
    size_t count = 1;
    for (int32_t d : dims) count *= static_cast<size_t>(d);
    auto type = ::litert::RankedTensorType(
        ::litert::ElementType::Float32,
        ::litert::Layout(::litert::Dimensions(dims.begin(), dims.end())));
    auto buf = ::litert::TensorBuffer::CreateManaged(
        *env_, ::litert::TensorBufferType::kHostMemory, type,
        count * sizeof(float));
    ABSL_CHECK(buf.HasValue()) << buf.Error().Message();
    ABSL_CHECK(buf->Clear().HasValue());
    return std::move(*buf);
  };

  // Dual-mask SWA decoder buffers (both mask_local and mask_global bound).
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      prefill_dec_in, decode_dec_in, verify_dec_in;
  prefill_dec_in.emplace(
      MaskSignatures::kMaskLocal,
      make_f32_buf({1, 1, kPrefillLen, kLocalCap + kPrefillLen}));
  prefill_dec_in.emplace(
      MaskSignatures::kMaskGlobal,
      make_f32_buf({1, 1, kPrefillLen, kGlobalCap + kPrefillLen}));
  decode_dec_in.emplace(MaskSignatures::kMaskLocal,
                        make_f32_buf({1, 1, 1, kLocalCap + 1}));
  decode_dec_in.emplace(MaskSignatures::kMaskGlobal,
                        make_f32_buf({1, 1, 1, kGlobalCap + 1}));
  verify_dec_in.emplace(
      MaskSignatures::kMaskLocal,
      make_f32_buf({1, 1, kVerifyLen, kLocalCap + kVerifyLen}));
  verify_dec_in.emplace(
      MaskSignatures::kMaskGlobal,
      make_f32_buf({1, 1, kVerifyLen, kGlobalCap + kVerifyLen}));

  // KV cache + slice buffers for NpuKVCache::Create.
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_cache_in,
      prefill_kv_slices, decode_kv_slices, verify_kv_slices;
  kv_cache_in.emplace("kv_cache_k_0", make_f32_buf({1, 1, kLocalCap, kDim}));
  kv_cache_in.emplace("kv_cache_v_0", make_f32_buf({1, 1, kDim, kLocalCap}));
  kv_cache_in.emplace("kv_cache_k_1", make_f32_buf({1, 1, kGlobalCap, kDim}));
  kv_cache_in.emplace("kv_cache_v_1", make_f32_buf({1, 1, kDim, kGlobalCap}));
  prefill_kv_slices.emplace("kv_slice_k_0",
                            make_f32_buf({1, 1, kPrefillLen, kDim}));
  prefill_kv_slices.emplace("kv_slice_v_0",
                            make_f32_buf({1, 1, kDim, kPrefillLen}));
  prefill_kv_slices.emplace("kv_slice_k_1",
                            make_f32_buf({1, 1, kPrefillLen, kDim}));
  prefill_kv_slices.emplace("kv_slice_v_1",
                            make_f32_buf({1, 1, kDim, kPrefillLen}));
  decode_kv_slices.emplace("kv_slice_k_0", make_f32_buf({1, 1, 1, kDim}));
  decode_kv_slices.emplace("kv_slice_v_0", make_f32_buf({1, 1, kDim, 1}));
  decode_kv_slices.emplace("kv_slice_k_1", make_f32_buf({1, 1, 1, kDim}));
  decode_kv_slices.emplace("kv_slice_v_1", make_f32_buf({1, 1, kDim, 1}));
  verify_kv_slices.emplace("kv_slice_k_0",
                           make_f32_buf({1, 1, kVerifyLen, kDim}));
  verify_kv_slices.emplace("kv_slice_v_0",
                           make_f32_buf({1, 1, kDim, kVerifyLen}));
  verify_kv_slices.emplace("kv_slice_k_1",
                           make_f32_buf({1, 1, kVerifyLen, kDim}));
  verify_kv_slices.emplace("kv_slice_v_1",
                           make_f32_buf({1, 1, kDim, kVerifyLen}));

  NpuGraphLayout layout = NpuGraphLayout::Resolve(
      kPrefillLen, kGlobalCap, kv_cache_in, /*executor_metadata=*/nullptr);
  ASSERT_TRUE(layout.uses_ringbuffer);

  const ResolvedPrefillSignatures prefill_sigs =
      BuildResolvedPrefillSignatures(kPrefillLen, kGlobalCap);

  ASSERT_OK_AND_ASSIGN(
      auto dual_mask,
      NpuMask::Create(MaskUpdateMethod::kWH, *env_, &pruned_compiled,
                      *aux_metadata, prefill_sigs.mask, decode_aux.mask,
                      verify_aux.mask, prefill_dec_in, decode_dec_in,
                      verify_dec_in, &layout));

  // Single-mask decoder (binds only mask_global while aux signature outputs
  // both mask_local and mask_global): unconsumed mask_local is not allocated,
  // and HWMaskUpdate still runs cleanly via layout.uses_ringbuffer.
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      single_prefill_in, single_decode_in, single_verify_in;
  single_prefill_in.emplace(
      MaskSignatures::kMaskGlobal,
      make_f32_buf({1, 1, kPrefillLen, kGlobalCap + kPrefillLen}));
  single_decode_in.emplace(MaskSignatures::kMaskGlobal,
                           make_f32_buf({1, 1, 1, kGlobalCap + 1}));
  single_verify_in.emplace(
      MaskSignatures::kMaskGlobal,
      make_f32_buf({1, 1, kVerifyLen, kGlobalCap + kVerifyLen}));

  ASSERT_OK_AND_ASSIGN(
      auto single_mask,
      NpuMask::Create(MaskUpdateMethod::kWH, *env_, &pruned_compiled,
                      *aux_metadata, prefill_sigs.mask, decode_aux.mask,
                      verify_aux.mask, single_prefill_in, single_decode_in,
                      single_verify_in, &layout));

  ASSERT_OK_AND_ASSIGN(
      auto kv_cache,
      NpuKVCache::Create(KVCacheUpdateMethod::kWH, *env_, &pruned_compiled,
                         *aux_metadata, prefill_sigs.cache_update,
                         decode_aux.cache_update, verify_aux.cache_update,
                         kv_cache_in, prefill_kv_slices, decode_kv_slices,
                         verify_kv_slices, /*kv_quant_params=*/{}, &layout));

  // Destroy the metadata snapshot before running to verify no dangling
  // string_view keys remain inside NpuMask or NpuKVCache.
  aux_metadata.reset();

  // Verify dual-mask prefill, decode, and verify buffers and execution.
  EXPECT_TRUE(dual_mask.Context().prefill_input_buffers.contains(
      MaskSignatures::kMaskInputValidMask));
  EXPECT_TRUE(dual_mask.Context().verify_input_buffers.contains(
      MaskSignatures::kMaskInputTimeStep));
  EXPECT_EQ(dual_mask.Context().prefill_output_buffers.size(), 2u);
  EXPECT_EQ(dual_mask.Context().verify_output_buffers.size(), 2u);
  ASSERT_OK(dual_mask.SetPrefillInput(/*start_step=*/0, {1, 2, 3}));
  ASSERT_OK(dual_mask.RunPrefill(prefill_sigs.mask));
  ASSERT_OK(dual_mask.SetDecodeInput(/*step=*/3, /*token_id=*/4));
  ASSERT_OK(dual_mask.RunDecode(decode_aux.mask));
  ASSERT_OK(dual_mask.SetVerifyInput(/*start_step=*/4, {5, 6}));
  ASSERT_OK(dual_mask.RunVerify(verify_aux.mask));

  // Verify single-mask decoder did not allocate unused mask_local and still
  // writes mask_global cleanly.
  EXPECT_EQ(single_mask.Context().decode_output_buffers.size(), 1u);
  EXPECT_TRUE(single_mask.Context().decode_output_buffers.contains(
      MaskSignatures::kMaskGlobal));
  EXPECT_FALSE(single_mask.Context().decode_output_buffers.contains(
      MaskSignatures::kMaskLocal));
  ASSERT_OK(single_mask.SetDecodeInput(/*step=*/3, /*token_id=*/4));
  ASSERT_OK(single_mask.RunDecode(decode_aux.mask));

  // Verify NpuKVCache allocated input_pos + valid_mask for prefill, decode,
  // and verify even on a pruned compiled model, and runs all 3 stages without
  // failing "Missing input_pos buffer".
  EXPECT_TRUE(kv_cache.Context().prefill_input_buffers.contains(
      CacheUpdateSignatures::kInputPos));
  EXPECT_TRUE(kv_cache.Context().prefill_input_buffers.contains(
      CacheUpdateSignatures::kInputValidMask));
  EXPECT_TRUE(kv_cache.Context().decode_input_buffers.contains(
      CacheUpdateSignatures::kInputPos));
  EXPECT_TRUE(kv_cache.Context().verify_input_buffers.contains(
      CacheUpdateSignatures::kInputPos));
  ASSERT_OK(kv_cache.SetPrefillPositions({0, 1, 2}));
  ASSERT_OK(kv_cache.RunPrefill(prefill_sigs.cache_update));
  ASSERT_OK(kv_cache.SetDecodePosition(3));
  ASSERT_OK(kv_cache.RunDecode(decode_aux.cache_update));
  ASSERT_OK(kv_cache.CommitVerifiedKVCache(/*start_step=*/4,
                                           /*num_valid_tokens=*/2,
                                           verify_aux.cache_update));
}

}  // namespace
}  // namespace litert::lm
