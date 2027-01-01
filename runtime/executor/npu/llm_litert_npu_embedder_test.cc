// Copyright 2026 Google LLC.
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

#include "runtime/executor/npu/llm_litert_npu_embedder.h"

#include <cstdint>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdlib>
#endif

#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/executor/npu/llm_litert_npu_compiled_model_executor_utils.h"

namespace litert::lm {
namespace {

using ::litert::ElementType;
using ::litert::Layout;
using ::litert::RankedTensorType;
using ::litert::TensorBuffer;
using ::litert::TensorBufferScopedLock;

std::vector<uint8_t> PackInt4(const std::vector<int8_t>& unpacked) {
  std::vector<uint8_t> packed((unpacked.size() + 1) / 2, 0);
  for (size_t i = 0; i < unpacked.size(); ++i) {
    uint8_t nibble = static_cast<uint8_t>(unpacked[i]) & 0x0F;
    if (i % 2 == 0) {
      packed[i / 2] |= nibble;
    } else {
      packed[i / 2] |= (nibble << 4);
    }
  }
  return packed;
}

class NpuEmbedderTest : public ::testing::Test {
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
    for (int32_t dim : dims) {
      dimensions.push_back(dim);
    }
    RankedTensorType tensor_type(type, Layout(dimensions));
    auto buffer = TensorBuffer::CreateManaged(
        *env_, ::litert::TensorBufferType::kHostMemory, tensor_type,
        data.size() * sizeof(T));
    ABSL_CHECK(buffer.HasValue());

    auto lock =
        TensorBufferScopedLock::Create(*buffer, TensorBuffer::LockMode::kWrite);
    ABSL_CHECK(lock.HasValue());
    std::memcpy(lock->second, data.data(), data.size() * sizeof(T));

    return std::move(*buffer);
  }

  std::optional<::litert::Environment> env_;
};

TEST_F(NpuEmbedderTest, HWPerLayerEmbeddingLookupFloat32) {
  constexpr int kNumTables = 2;
  constexpr int kColSize = 4;

  std::vector<int8_t> table0_unpacked = {0, 1, 2, 3, -1, -2, -3, -4,
                                         4, 5, 6, 7, -5, -6, -7, -8};
  std::vector<int8_t> table1_unpacked = {0,  -1, -2, -3, 4, 5, 6, 7,
                                         -4, -5, -6, -7, 1, 2, 3, -8};

  std::vector<uint8_t> table0_packed = PackInt4(table0_unpacked);
  std::vector<uint8_t> table1_packed = PackInt4(table1_unpacked);

  std::vector<const uint8_t*> table_ptrs = {table0_packed.data(),
                                            table1_packed.data()};

  std::vector<float> scales0 = {1.0f, 2.0f, 0.5f, 1.0f};
  std::vector<float> scales1 = {0.5f};

  HWQuantizationParams qp[kNumTables];
  qp[0].scales = scales0.data();
  qp[0].is_per_channel = true;
  qp[1].scales = scales1.data();
  qp[1].is_per_channel = false;

  std::vector<int32_t> token_ids = {1, 2};
  int num_tokens = token_ids.size();

  std::vector<float> output(num_tokens * kNumTables * kColSize, 0.0f);

  auto status = HWPerLayerEmbeddingLookup(
      token_ids.data(), num_tokens, table_ptrs.data(), qp, kNumTables, kColSize,
      output.data(), litert::ElementType::Float32, litert::ElementType::Int4);

  ASSERT_TRUE(status.ok());

  std::vector<float> expected_output = {-2.0f, -4.0f, -6.0f, -8.0f, 2.0f, 2.5f,
                                        3.0f,  3.5f,  2.0f,  2.5f,  3.0f, 3.5f,
                                        -2.0f, -2.5f, -3.0f, -3.5f};

  for (size_t i = 0; i < output.size(); ++i) {
    EXPECT_NEAR(output[i], expected_output[i], 1e-5) << "Index " << i;
  }
}

TEST_F(NpuEmbedderTest, HWPerLayerEmbeddingLookupInt16) {
  constexpr int kNumTables = 1;
  constexpr int kColSize = 4;

  std::vector<int8_t> table0_unpacked = {0, 1, 2, 3, -1, -2, -3, -4,
                                         4, 5, 6, 7, -5, -6, -7, -8};

  std::vector<uint8_t> table0_packed = PackInt4(table0_unpacked);
  std::vector<const uint8_t*> table_ptrs = {table0_packed.data()};

  std::vector<float> scales0 = {1.0f};

  HWQuantizationParams qp[kNumTables];
  qp[0].scales = scales0.data();
  qp[0].is_per_channel = false;

  std::vector<int32_t> token_ids = {1};
  int num_tokens = token_ids.size();

  std::vector<int16_t> output(num_tokens * kNumTables * kColSize, 0);

  float final_scale = 0.5f;
  int32_t final_zero_point = 10;

  auto status = HWPerLayerEmbeddingLookup(
      token_ids.data(), num_tokens, table_ptrs.data(), qp, kNumTables, kColSize,
      output.data(), litert::ElementType::Int16, litert::ElementType::Int4,
      1.0f, final_scale, final_zero_point);

  ASSERT_TRUE(status.ok());

  std::vector<int16_t> expected_output = {8, 6, 4, 2};

  for (size_t i = 0; i < output.size(); ++i) {
    EXPECT_EQ(output[i], expected_output[i]) << "Index " << i;
  }
}

TEST_F(NpuEmbedderTest, HWPerLayerEmbeddingLookupNeon) {
  constexpr int kNumTables = 1;
  constexpr int kColSize = 32;

  std::vector<int8_t> table0_unpacked(kColSize);
  for (int i = 0; i < kColSize; ++i) {
    table0_unpacked[i] = (i % 16) - 8;
  }

  std::vector<uint8_t> table0_packed = PackInt4(table0_unpacked);
  std::vector<const uint8_t*> table_ptrs = {table0_packed.data()};

  std::vector<float> scales0 = {1.0f};

  HWQuantizationParams qp[kNumTables];
  qp[0].scales = scales0.data();
  qp[0].is_per_channel = false;

  std::vector<int32_t> token_ids = {0};
  int num_tokens = token_ids.size();

  std::vector<float> output(num_tokens * kNumTables * kColSize, 0.0f);

  auto status = HWPerLayerEmbeddingLookup(
      token_ids.data(), num_tokens, table_ptrs.data(), qp, kNumTables, kColSize,
      output.data(), litert::ElementType::Float32, litert::ElementType::Int4);

  ASSERT_TRUE(status.ok());

  for (size_t i = 0; i < output.size(); ++i) {
    EXPECT_NEAR(output[i], static_cast<float>(table0_unpacked[i]), 1e-5)
        << "Index " << i;
  }
}

TEST_F(NpuEmbedderTest, HWPerLayerEmbeddingLookupInt8Float32WithScale) {
  constexpr int kNumTables = 2;
  constexpr int kColSize = 4;

  // Raw Int8 table data (no packing needed).
  std::vector<int8_t> table0 = {0, 1, 2, 3, -1, -2, -3, -4,
                                4, 5, 6, 7, -5, -6, -7, -8};
  std::vector<int8_t> table1 = {0,  -1, -2, -3, 4, 5, 6, 7,
                                -4, -5, -6, -7, 1, 2, 3, -8};

  std::vector<const uint8_t*> table_ptrs = {
      reinterpret_cast<const uint8_t*>(table0.data()),
      reinterpret_cast<const uint8_t*>(table1.data())};

  std::vector<float> scales0 = {1.0f, 2.0f, 0.5f, 1.0f};
  std::vector<float> scales1 = {0.5f};

  HWQuantizationParams qp[kNumTables];
  qp[0].scales = scales0.data();
  qp[0].is_per_channel = true;
  qp[1].scales = scales1.data();
  qp[1].is_per_channel = false;

  std::vector<int32_t> token_ids = {1, 2};
  int num_tokens = token_ids.size();

  std::vector<float> output(num_tokens * kNumTables * kColSize, 0.0f);

  // Apply a final scaling factor of 16.0f (mimicking Gemma's sqrt(d_model)).
  float final_scale = 16.0f;

  auto status = HWPerLayerEmbeddingLookup(
      token_ids.data(), num_tokens, table_ptrs.data(), qp, kNumTables, kColSize,
      output.data(), litert::ElementType::Float32, litert::ElementType::Int8,
      final_scale);

  ASSERT_TRUE(status.ok());

  // Expected output:
  // For Token 1 (t=0):
  //   Table 0: row=[-1, -2, -3, -4], scale=scales0[1]=2.0, final_scale=16.0 ->
  //   val * 32.0
  //            expected = [-32.0, -64.0, -96.0, -128.0]
  //   Table 1: row=[4, 5, 6, 7], scale=scales1[0]=0.5, final_scale=16.0 -> val
  //   * 8.0
  //            expected = [32.0, 40.0, 48.0, 56.0]
  // For Token 2 (t=1):
  //   Table 0: row=[4, 5, 6, 7], scale=scales0[2]=0.5, final_scale=16.0 -> val
  //   * 8.0
  //            expected = [32.0, 40.0, 48.0, 56.0]
  //   Table 1: row=[-4, -5, -6, -7], scale=scales1[0]=0.5, final_scale=16.0 ->
  //   val * 8.0
  //            expected = [-32.0, -40.0, -48.0, -56.0]
  std::vector<float> expected_output = {
      -32.0f, -64.0f, -96.0f, -128.0f, 32.0f,  40.0f,  48.0f,  56.0f,
      32.0f,  40.0f,  48.0f,  56.0f,   -32.0f, -40.0f, -48.0f, -56.0f};

  for (size_t i = 0; i < output.size(); ++i) {
    EXPECT_NEAR(output[i], expected_output[i], 1e-5) << "Index " << i;
  }
}

TEST_F(NpuEmbedderTest,
       HWPerLayerEmbeddingLookupOutOfBoundsTokenIdsDefaultToZero) {
  constexpr int kNumTables = 2;
  constexpr int kColSize = 4;

  std::vector<int8_t> table0_unpacked = {0, 1, 2, 3, -1, -2, -3, -4,
                                         4, 5, 6, 7, -5, -6, -7, -8};
  std::vector<int8_t> table1_unpacked = {0,  -1, -2, -3, 4, 5, 6, 7,
                                         -4, -5, -6, -7, 1, 2, 3, -8};

  std::vector<uint8_t> table0_packed = PackInt4(table0_unpacked);
  std::vector<uint8_t> table1_packed = PackInt4(table1_unpacked);

  std::vector<const uint8_t*> table_ptrs = {table0_packed.data(),
                                            table1_packed.data()};

  std::vector<float> scales0 = {1.0f, 2.0f, 0.5f, 1.0f};
  std::vector<float> scales1 = {0.5f};

  HWQuantizationParams qp[kNumTables];
  qp[0].scales = scales0.data();
  qp[0].is_per_channel = true;
  qp[1].scales = scales1.data();
  qp[1].is_per_channel = false;

  // Token 0 is valid. Out-of-bounds tokens (-1, 262144, 300000) should default
  // to id = 0.
  std::vector<int32_t> token_ids = {0, -1, 262144, 300000};
  int num_tokens = token_ids.size();

  std::vector<float> output(num_tokens * kNumTables * kColSize, 0.0f);

  auto status = HWPerLayerEmbeddingLookup(
      token_ids.data(), num_tokens, table_ptrs.data(), qp, kNumTables, kColSize,
      output.data(), litert::ElementType::Float32, litert::ElementType::Int4);

  ASSERT_TRUE(status.ok());

  std::vector<float> expected_single_token = {0.0f, 1.0f,  2.0f,  3.0f,
                                              0.0f, -0.5f, -1.0f, -1.5f};
  for (int t = 0; t < num_tokens; ++t) {
    for (int i = 0; i < kNumTables * kColSize; ++i) {
      EXPECT_NEAR(output[t * kNumTables * kColSize + i],
                  expected_single_token[i], 1e-5)
          << "Token " << t << " Index " << i;
    }
  }
}

TEST_F(NpuEmbedderTest, HWPerLayerEmbeddingLookupLargeRowOffsetNoOverflow) {
  constexpr int kNumTables = 1;
  constexpr int kColSize = 16384;
  constexpr int32_t kLargeTokenId = 200000;

  // token_id * row_size_bytes = 200000 * 16384 = 3,276,800,000 > INT32_MAX.
  // Verify that the row_offset calculation does not suffer 32-bit signed
  // integer overflow.
  std::vector<int8_t> row_data(kColSize, 7);
  uintptr_t row_addr = reinterpret_cast<uintptr_t>(row_data.data());
  size_t expected_offset = static_cast<size_t>(kLargeTokenId) * kColSize;
  const uint8_t* fake_table_base =
      reinterpret_cast<const uint8_t*>(row_addr - expected_offset);
  std::vector<const uint8_t*> table_ptrs = {fake_table_base};

  HWQuantizationParams qp[kNumTables];
  qp[0].scales = nullptr;
  qp[0].is_per_channel = false;

  std::vector<int32_t> token_ids = {kLargeTokenId};
  int num_tokens = token_ids.size();

  std::vector<float> output(num_tokens * kNumTables * kColSize, 0.0f);

  auto status = HWPerLayerEmbeddingLookup(
      token_ids.data(), num_tokens, table_ptrs.data(), qp, kNumTables, kColSize,
      output.data(), litert::ElementType::Float32, litert::ElementType::Int8);

  ASSERT_TRUE(status.ok());

  for (size_t i = 0; i < output.size(); ++i) {
    EXPECT_NEAR(output[i], 7.0f, 1e-5) << "Index " << i;
  }
}

TEST_F(NpuEmbedderTest, HWPerLayerEmbeddingLookupZeroTokensIsNoOp) {
  constexpr int kNumTables = 2;
  constexpr int kColSize = 4;
  std::vector<uint8_t> table(8, 0);
  std::vector<const uint8_t*> table_ptrs = {table.data(), table.data()};
  HWQuantizationParams qp[kNumTables] = {};
  float dummy_out = 42.0f;

  auto status = HWPerLayerEmbeddingLookup(
      nullptr, 0, table_ptrs.data(), qp, kNumTables, kColSize, &dummy_out,
      litert::ElementType::Float32, litert::ElementType::Int4);
  ASSERT_TRUE(status.ok());
  EXPECT_EQ(dummy_out, 42.0f);
}

#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__)
TEST_F(NpuEmbedderTest, HWPerLayerEmbeddingLookupMultiPageMmapCoalesced) {
  // Exercise multi-page mmap'd tables with unsorted, duplicate, contiguous,
  // scattered, and out-of-bounds token IDs plus per-channel scales.
  constexpr int kNumTables = 3;
  constexpr int kColSize = 256;
  constexpr size_t kRowBytes = kColSize / 2;  // 128 B/row (Int4)
  constexpr int kNumRows = 256;  // 32 KB per table (multiple pages)
  constexpr size_t kTableBytes = kNumRows * kRowBytes;
  constexpr size_t kUnalignedOffset = 128;
  constexpr size_t kTotalBytes = kNumTables * kTableBytes + kUnalignedOffset;

  void* mapping = mmap(nullptr, kTotalBytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mapping, MAP_FAILED);

  auto* raw = static_cast<uint8_t*>(mapping);
  std::vector<const uint8_t*> table_ptrs(kNumTables);
  std::vector<std::vector<float>> scales(kNumTables,
                                         std::vector<float>(kNumRows));
  HWQuantizationParams qp[kNumTables];
  for (int tbl = 0; tbl < kNumTables; ++tbl) {
    // Offset table 1+ by 128 bytes so table bases are not page-aligned.
    uint8_t* tbl_base =
        raw + tbl * kTableBytes + (tbl > 0 ? kUnalignedOffset : 0);
    table_ptrs[tbl] = tbl_base;
    for (int r = 0; r < kNumRows; ++r) {
      scales[tbl][r] = 0.25f * static_cast<float>((tbl + r) % 7 + 1);
      int8_t lo = static_cast<int8_t>(((r + tbl) % 7) - 3);
      int8_t hi = static_cast<int8_t>(((r * 3 + tbl) % 7) - 3);
      uint8_t packed = static_cast<uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
      std::memset(tbl_base + r * kRowBytes, packed, kRowBytes);
    }
    qp[tbl].scales = scales[tbl].data();
    qp[tbl].is_per_channel = true;
  }

  // Unsorted, duplicate, contiguous (63, 64, 65 crossing a 4 KB boundary),
  // scattered (200, 12), and out-of-bounds (-5, 300000 -> clamped to 0).
  std::vector<int32_t> token_ids = {200, 64, 63, 65, 64, -5, 12, 300000, 0};
  const int num_tokens = static_cast<int>(token_ids.size());
  std::vector<float> output(num_tokens * kNumTables * kColSize, 0.0f);

  auto status = HWPerLayerEmbeddingLookup(
      token_ids.data(), num_tokens, table_ptrs.data(), qp, kNumTables, kColSize,
      output.data(), litert::ElementType::Float32, litert::ElementType::Int4);
  ASSERT_TRUE(status.ok());

  for (int t = 0; t < num_tokens; ++t) {
    int id = (token_ids[t] >= 0 && token_ids[t] < 262144) ? token_ids[t] : 0;
    for (int tbl = 0; tbl < kNumTables; ++tbl) {
      int8_t lo = static_cast<int8_t>(((id + tbl) % 7) - 3);
      int8_t hi = static_cast<int8_t>(((id * 3 + tbl) % 7) - 3);
      float scale = scales[tbl][id];
      const float* got =
          output.data() + t * kNumTables * kColSize + tbl * kColSize;
      EXPECT_NEAR(got[0], static_cast<float>(lo) * scale, 1e-5)
          << "t=" << t << " tbl=" << tbl;
      EXPECT_NEAR(got[1], static_cast<float>(hi) * scale, 1e-5)
          << "t=" << t << " tbl=" << tbl;
      EXPECT_NEAR(got[kColSize - 2], static_cast<float>(lo) * scale, 1e-5);
      EXPECT_NEAR(got[kColSize - 1], static_cast<float>(hi) * scale, 1e-5);
    }
  }

  // Also exercise single-token lookup (decode path) on the same mmap'd tables.
  int32_t single_token = 64;
  std::vector<float> single_output(kNumTables * kColSize, 0.0f);
  ASSERT_TRUE(HWPerLayerEmbeddingLookup(
                  &single_token, 1, table_ptrs.data(), qp, kNumTables, kColSize,
                  single_output.data(), litert::ElementType::Float32,
                  litert::ElementType::Int4)
                  .ok());
  for (int tbl = 0; tbl < kNumTables; ++tbl) {
    int8_t lo = static_cast<int8_t>(((single_token + tbl) % 7) - 3);
    int8_t hi = static_cast<int8_t>(((single_token * 3 + tbl) % 7) - 3);
    float scale = scales[tbl][single_token];
    const float* got = single_output.data() + tbl * kColSize;
    EXPECT_NEAR(got[0], static_cast<float>(lo) * scale, 1e-5);
    EXPECT_NEAR(got[1], static_cast<float>(hi) * scale, 1e-5);
  }

  munmap(mapping, kTotalBytes);
}

TEST_F(NpuEmbedderTest, HWPerLayerEmbeddingLookupColdFileBackedMmap) {
  // Exercise the cold mincore()==0 -> MADV_WILLNEED path on a file-backed
  // mapping for both multi-token prefill and single-token decode.
  constexpr int kNumTables = 3;
  constexpr int kColSize = 256;
  constexpr size_t kRowBytes = kColSize / 2;  // 128 B/row (Int4)
  constexpr int kNumRows = 256;               // 32 KB per table
  constexpr size_t kTableBytes = kNumRows * kRowBytes;
  constexpr size_t kTotalBytes = kNumTables * kTableBytes;

  std::vector<uint8_t> file_bytes(kTotalBytes, 0);
  std::vector<std::vector<float>> scales(kNumTables,
                                         std::vector<float>(kNumRows));
  for (int tbl = 0; tbl < kNumTables; ++tbl) {
    uint8_t* tbl_base = file_bytes.data() + tbl * kTableBytes;
    for (int r = 0; r < kNumRows; ++r) {
      scales[tbl][r] = 0.5f * static_cast<float>((tbl + r) % 5 + 1);
      int8_t lo = static_cast<int8_t>(((r + tbl) % 7) - 3);
      int8_t hi = static_cast<int8_t>(((r * 2 + tbl) % 7) - 3);
      uint8_t packed = static_cast<uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
      std::memset(tbl_base + r * kRowBytes, packed, kRowBytes);
    }
  }

  std::string tmpl = ::testing::TempDir() + "/ple_cold_test_XXXXXX";
  std::vector<char> path_buf(tmpl.begin(), tmpl.end());
  path_buf.push_back('\0');
  int fd = mkstemp(path_buf.data());
  ASSERT_GE(fd, 0);
  unlink(path_buf.data());

  size_t written = 0;
  while (written < kTotalBytes) {
    ssize_t n = write(fd, file_bytes.data() + written, kTotalBytes - written);
    ASSERT_GT(n, 0);
    written += static_cast<size_t>(n);
  }
  ASSERT_EQ(fsync(fd), 0);

  void* mapping = mmap(nullptr, kTotalBytes, PROT_READ, MAP_PRIVATE, fd, 0);
  ASSERT_NE(mapping, MAP_FAILED);

  auto* raw = static_cast<const uint8_t*>(mapping);
  std::vector<const uint8_t*> table_ptrs(kNumTables);
  HWQuantizationParams qp[kNumTables];
  for (int tbl = 0; tbl < kNumTables; ++tbl) {
    table_ptrs[tbl] = raw + tbl * kTableBytes;
    qp[tbl].scales = scales[tbl].data();
    qp[tbl].is_per_channel = true;
  }

  auto evict = [&]() {
    (void)madvise(mapping, kTotalBytes, MADV_DONTNEED);
#if defined(POSIX_FADV_DONTNEED)
    (void)posix_fadvise(fd, 0, kTotalBytes, POSIX_FADV_DONTNEED);
#endif
  };

  // Cold then warm multi-token lookup.
  std::vector<int32_t> token_ids = {220, 64, 15, 65, 220};
  std::vector<float> output(token_ids.size() * kNumTables * kColSize, 0.0f);
  for (bool cold : {true, false}) {
    if (cold) evict();
    ASSERT_TRUE(HWPerLayerEmbeddingLookup(
                    token_ids.data(), static_cast<int>(token_ids.size()),
                    table_ptrs.data(), qp, kNumTables, kColSize, output.data(),
                    litert::ElementType::Float32, litert::ElementType::Int4)
                    .ok());
    for (size_t t = 0; t < token_ids.size(); ++t) {
      int id = token_ids[t];
      for (int tbl = 0; tbl < kNumTables; ++tbl) {
        int8_t lo = static_cast<int8_t>(((id + tbl) % 7) - 3);
        int8_t hi = static_cast<int8_t>(((id * 2 + tbl) % 7) - 3);
        const float* got =
            output.data() + t * kNumTables * kColSize + tbl * kColSize;
        EXPECT_NEAR(got[0], static_cast<float>(lo) * scales[tbl][id], 1e-5);
        EXPECT_NEAR(got[1], static_cast<float>(hi) * scales[tbl][id], 1e-5);
      }
    }
  }

  // Cold then warm single-token decode lookup.
  int32_t decode_tok = 190;
  std::vector<float> decode_out(kNumTables * kColSize, 0.0f);
  for (bool cold : {true, false}) {
    if (cold) evict();
    ASSERT_TRUE(HWPerLayerEmbeddingLookup(
                    &decode_tok, 1, table_ptrs.data(), qp, kNumTables, kColSize,
                    decode_out.data(), litert::ElementType::Float32,
                    litert::ElementType::Int4)
                    .ok());
    for (int tbl = 0; tbl < kNumTables; ++tbl) {
      int8_t lo = static_cast<int8_t>(((decode_tok + tbl) % 7) - 3);
      int8_t hi = static_cast<int8_t>(((decode_tok * 2 + tbl) % 7) - 3);
      const float* got = decode_out.data() + tbl * kColSize;
      EXPECT_NEAR(got[0], static_cast<float>(lo) * scales[tbl][decode_tok],
                  1e-5);
      EXPECT_NEAR(got[1], static_cast<float>(hi) * scales[tbl][decode_tok],
                  1e-5);
    }
  }

  munmap(mapping, kTotalBytes);
  close(fd);
}
#endif

TEST_F(NpuEmbedderTest, WritePleEmbeddingsFloat32) {
  std::vector<float> ple_embeddings = {1.0f, 2.0f, 3.0f, 4.0f};
  TensorBuffer buffer =
      CreateTensorBuffer(std::vector<float>(4, 0.0f), ElementType::Float32);

  ASSERT_TRUE(
      WritePleEmbeddings(buffer, ple_embeddings, ElementType::Float32, 1.0f, 0)
          .ok());

  auto lock_expected = TensorBufferScopedLock::Create<float>(
      buffer, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock_expected.HasValue());
  auto& lock = *lock_expected;

  for (size_t i = 0; i < ple_embeddings.size(); ++i) {
    EXPECT_EQ(lock.second[i], ple_embeddings[i]);
  }
}

TEST_F(NpuEmbedderTest, WritePleEmbeddingsInt16) {
  std::vector<float> ple_embeddings = {1.0f, -2.0f, 3.5f, -4.5f};
  float scale = 0.5f;
  int32_t zero_point = 10;
  TensorBuffer buffer =
      CreateTensorBuffer(std::vector<int16_t>(4, 0), ElementType::Int16);

  ASSERT_TRUE(WritePleEmbeddings(buffer, ple_embeddings, ElementType::Int16,
                                 scale, zero_point)
                  .ok());

  auto lock_expected = TensorBufferScopedLock::Create<int16_t>(
      buffer, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock_expected.HasValue());
  auto& lock = *lock_expected;

  for (size_t i = 0; i < ple_embeddings.size(); ++i) {
    int16_t expected = Quantize<int16_t>(ple_embeddings[i], scale, zero_point);
    EXPECT_EQ(lock.second[i], expected);
  }
}

TEST_F(NpuEmbedderTest, WritePleEmbeddingsInt16InsufficientCapacity) {
  std::vector<float> ple_embeddings = {1.0f, -2.0f, 3.5f, -4.5f};
  float scale = 0.5f;
  int32_t zero_point = 10;
  // Buffer size 3 instead of 4
  TensorBuffer buffer =
      CreateTensorBuffer(std::vector<int16_t>(3, 0), ElementType::Int16);

  EXPECT_FALSE(WritePleEmbeddings(buffer, ple_embeddings, ElementType::Int16,
                                  scale, zero_point)
                   .ok());
}

TEST_F(NpuEmbedderTest, WriteAndPadPleEmbeddingsFloat32) {
  std::vector<float> ple_embeddings = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  size_t ple_dim = 3;
  size_t seq_pos_size = 2;
  std::vector<float> default_ple_emb = {0.1f, 0.2f, 0.3f};

  TensorBuffer buffer = CreateTensorBufferWithDims(
      std::vector<float>(4 * ple_dim, 0.0f), ElementType::Float32,
      {1, 4, (int32_t)ple_dim});

  ASSERT_TRUE(WriteAndPadPleEmbeddings(buffer, ple_embeddings, ple_dim,
                                       seq_pos_size, default_ple_emb,
                                       ElementType::Float32, 1.0f, 0)
                  .ok());

  auto lock_expected = TensorBufferScopedLock::Create<float>(
      buffer, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock_expected.HasValue());
  auto& lock = *lock_expected;

  for (size_t i = 0; i < ple_embeddings.size(); ++i) {
    EXPECT_EQ(lock.second[i], ple_embeddings[i]);
  }

  for (size_t t = seq_pos_size; t < 4; ++t) {
    for (size_t d = 0; d < ple_dim; ++d) {
      EXPECT_EQ(lock.second[t * ple_dim + d], default_ple_emb[d]);
    }
  }
}

TEST_F(NpuEmbedderTest, WriteAndPadPleEmbeddingsInt16) {
  std::vector<float> ple_embeddings = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f};
  size_t ple_dim = 3;
  size_t seq_pos_size = 2;
  std::vector<float> default_ple_emb = {0.5f, -0.5f, 1.5f};
  float scale = 0.5f;
  int32_t zero_point = 10;

  TensorBuffer buffer =
      CreateTensorBufferWithDims(std::vector<int16_t>(4 * ple_dim, 0),
                                 ElementType::Int16, {1, 4, (int32_t)ple_dim});

  ASSERT_TRUE(WriteAndPadPleEmbeddings(buffer, ple_embeddings, ple_dim,
                                       seq_pos_size, default_ple_emb,
                                       ElementType::Int16, scale, zero_point)
                  .ok());

  auto lock_expected = TensorBufferScopedLock::Create<int16_t>(
      buffer, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock_expected.HasValue());
  auto& lock = *lock_expected;

  for (size_t i = 0; i < ple_embeddings.size(); ++i) {
    int16_t expected = Quantize<int16_t>(ple_embeddings[i], scale, zero_point);
    EXPECT_EQ(lock.second[i], expected);
  }

  for (size_t t = seq_pos_size; t < 4; ++t) {
    for (size_t d = 0; d < ple_dim; ++d) {
      int16_t expected =
          Quantize<int16_t>(default_ple_emb[d], scale, zero_point);
      EXPECT_EQ(lock.second[t * ple_dim + d], expected);
    }
  }
}

TEST_F(NpuEmbedderTest, WriteAndPadPleEmbeddingsFloat32NoDefault) {
  std::vector<float> ple_embeddings = {1.0f, 2.0f, 3.0f, -4.0f, 5.0f, 6.0f};
  size_t ple_dim = 3;
  size_t seq_pos_size = 2;
  std::vector<float> default_ple_emb = {};

  TensorBuffer buffer = CreateTensorBufferWithDims(
      std::vector<float>(4 * ple_dim, -1.0f), ElementType::Float32,
      {1, 4, (int32_t)ple_dim});

  ASSERT_TRUE(WriteAndPadPleEmbeddings(buffer, ple_embeddings, ple_dim,
                                       seq_pos_size, default_ple_emb,
                                       ElementType::Float32, 1.0f, 0)
                  .ok());

  auto lock_expected = TensorBufferScopedLock::Create<float>(
      buffer, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock_expected.HasValue());
  auto& lock = *lock_expected;

  for (size_t i = 0; i < ple_embeddings.size(); ++i) {
    EXPECT_EQ(lock.second[i], ple_embeddings[i]);
  }

  for (size_t t = seq_pos_size; t < 4; ++t) {
    for (size_t d = 0; d < ple_dim; ++d) {
      EXPECT_EQ(lock.second[t * ple_dim + d], 0.0f);
    }
  }
}

TEST_F(NpuEmbedderTest, WriteAndPadPleEmbeddingsInt16NoDefault) {
  std::vector<float> ple_embeddings = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f};
  size_t ple_dim = 3;
  size_t seq_pos_size = 2;
  std::vector<float> default_ple_emb = {};
  float scale = 0.5f;
  int32_t zero_point = 10;

  TensorBuffer buffer =
      CreateTensorBufferWithDims(std::vector<int16_t>(4 * ple_dim, -1),
                                 ElementType::Int16, {1, 4, (int32_t)ple_dim});

  ASSERT_TRUE(WriteAndPadPleEmbeddings(buffer, ple_embeddings, ple_dim,
                                       seq_pos_size, default_ple_emb,
                                       ElementType::Int16, scale, zero_point)
                  .ok());

  auto lock_expected = TensorBufferScopedLock::Create<int16_t>(
      buffer, TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock_expected.HasValue());
  auto& lock = *lock_expected;

  for (size_t i = 0; i < ple_embeddings.size(); ++i) {
    int16_t expected = Quantize<int16_t>(ple_embeddings[i], scale, zero_point);
    EXPECT_EQ(lock.second[i], expected);
  }

  int16_t expected_padding = Quantize<int16_t>(0.0f, scale, zero_point);
  for (size_t t = seq_pos_size; t < 4; ++t) {
    for (size_t d = 0; d < ple_dim; ++d) {
      EXPECT_EQ(lock.second[t * ple_dim + d], expected_padding);
    }
  }
}

}  // namespace
}  // namespace litert::lm
