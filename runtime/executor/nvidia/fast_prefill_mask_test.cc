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

#include "runtime/executor/nvidia/fast_prefill_mask.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <functional>
#include <memory>
#include <optional>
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
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/llm_litert_compiled_model_executor_factory.h"
#include "runtime/executor/nvidia/executor_internals.h"
#include "runtime/executor/nvidia/host_test_util.h"
#include "runtime/executor/nvidia/prefill_host.h"
#include "runtime/executor/nvidia/prefill_host_executor.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_backend_testing.h"
#include "runtime/executor/nvidia/speculative_drafter_executor.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;
using ::testing::status::StatusIs;

constexpr char kMaskVariable[] = "LITERT_NVIDIA_FAST_PREFILL_MASK";
constexpr char kDigestVariable[] = "LITERT_NVIDIA_PREFILL_DIGEST";
constexpr char kMaskPrefix[] = "NVIDIA fast prefill mask";
constexpr char kDigestPrefix[] = "NVIDIA prefill digest";

using BufferMap = FastPrefillMask::BufferMap;

// All bytes of `buffer`.
std::string BytesOf(TensorBuffer& buffer) {
  auto size = buffer.PackedSize();
  auto lock_and_address =
      TensorBufferScopedLock::Create(buffer, TensorBuffer::LockMode::kRead);
  ABSL_CHECK(size.HasValue() && lock_and_address.HasValue());
  return std::string(static_cast<const char*>(lock_and_address->second), *size);
}

// Writes `bytes` over the first bytes of `buffer`.
void Write(TensorBuffer& buffer, absl::string_view bytes) {
  auto lock_and_address =
      TensorBufferScopedLock::Create(buffer, TensorBuffer::LockMode::kWrite);
  ABSL_CHECK(lock_and_address.HasValue());
  std::memcpy(lock_and_address->second, bytes.data(), bytes.size());
}

// A buffer of host memory of `type`, whose bytes are all 0xAA: neither what a
// mask has for false nor what it has for true.
TensorBuffer MakeBuffer(Environment& env, const RankedTensorType& type,
                        size_t size) {
  auto buffer = TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory,
                                            type, size);
  ABSL_CHECK(buffer.HasValue());
  Write(*buffer, std::string(size, '\xAA'));
  return std::move(*buffer);
}

// A BOOL mask [1, 1, rows, columns].
TensorBuffer MakeMask(Environment& env, int rows, int columns) {
  return MakeBuffer(env,
                    RankedTensorType(ElementType::Bool,
                                     Layout(Dimensions({1, 1, rows, columns}))),
                    static_cast<size_t>(rows) * columns);
}

// The positions of a prefill call of `rows` rows of which `num_rows` are
// used, from the step `start`, as the stock executor writes them.
TensorBuffer MakePositions(Environment& env, int rows, int start,
                           int num_rows) {
  TensorBuffer positions = MakeBuffer(
      env, RankedTensorType(ElementType::Int32, Layout(Dimensions({1, rows}))),
      rows * sizeof(int32_t));
  std::vector<int32_t> steps(rows, 0);
  for (int row = 0; row < num_rows; ++row) {
    steps[row] = start + row;
  }
  Write(positions,
        absl::string_view(reinterpret_cast<const char*>(steps.data()),
                          rows * sizeof(int32_t)));
  return positions;
}

// What the stock fill leaves in a mask of `rows` x `columns` for a call of
// `num_rows` rows from the step `start`.
std::string StockMask(Environment& env, int rows, int columns, int start,
                      int num_rows) {
  TensorBuffer mask = MakeMask(env, rows, columns);
  ABSL_CHECK_OK(
      InitializeAndFillAttentionMask(mask, /*is_f16=*/false, start, num_rows,
                                     proto::ATTENTION_MASK_TYPE_CAUSAL));
  return BytesOf(mask);
}

// The fill of one mask on its own.

class CausalMaskFillTest : public ::testing::Test {
 protected:
  void SetUp() override {
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    env_ = std::make_unique<Environment>(std::move(env));
  }

  // Fills `mask` for the call and expects the bytes of the stock fill.
  void FillAndExpectTheStockMask(TensorBuffer& mask, int rows, int columns,
                                 int start, int num_rows) {
    SCOPED_TRACE(absl::StrCat(num_rows, " rows from the step ", start));
    ASSERT_OK(fill_.Fill(mask, start, num_rows));
    ASSERT_EQ(BytesOf(mask), StockMask(*env_, rows, columns, start, num_rows));
  }

  std::unique_ptr<Environment> env_;
  CausalMaskFill fill_;
};

TEST_F(CausalMaskFillTest, TheFirstCallWritesTheWholeMask) {
  TensorBuffer mask = MakeMask(*env_, 8, 64);
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 0, 8));
  EXPECT_EQ(fill_.num_whole_fills(), 1);
  // The mask of the stock fill: row r is r + 1 ones and then zeros.
  const std::string bytes = BytesOf(mask);
  for (int row = 0; row < 8; ++row) {
    EXPECT_EQ(bytes.substr(row * 64, 64),
              std::string(row + 1, '\1') + std::string(63 - row, '\0'));
  }
}

TEST_F(CausalMaskFillTest, TheCallsOfATurnGiveTheStockMasks) {
  TensorBuffer mask = MakeMask(*env_, 8, 64);
  // To the last column of the mask.
  for (int start = 0; start < 64; start += 8) {
    ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, start, 8));
  }
  EXPECT_EQ(fill_.num_whole_fills(), 1);
}

TEST_F(CausalMaskFillTest, ACallWithUnusedRowsGivesTheStockMask) {
  TensorBuffer mask = MakeMask(*env_, 8, 64);
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 0, 8));
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 8, 8));
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 16, 3));
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 19, 1));
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 20, 8));
  EXPECT_EQ(fill_.num_whole_fills(), 1);
}

TEST_F(CausalMaskFillTest, ANewContextAfterALongOneGivesTheStockMask) {
  TensorBuffer mask = MakeMask(*env_, 8, 64);
  for (int start = 0; start < 56; start += 8) {
    ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, start, 8));
  }
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 0, 5));
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 5, 8));
  EXPECT_EQ(fill_.num_whole_fills(), 1);
}

TEST_F(CausalMaskFillTest, ARewindGivesTheStockMask) {
  TensorBuffer mask = MakeMask(*env_, 8, 64);
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 40, 8));
  // Back by less than a call, by a call, and by more.
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 37, 8));
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 29, 2));
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 3, 8));
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 3, 8));
  EXPECT_EQ(fill_.num_whole_fills(), 1);
}

TEST_F(CausalMaskFillTest, CallsInAnyOrderGiveTheStockMasks) {
  constexpr int kRows = 5;
  constexpr int kColumns = 23;
  TensorBuffer mask = MakeMask(*env_, kRows, kColumns);
  uint32_t state = 2463534242u;
  const auto next = [&state](int bound) {
    state = state * 1664525u + 1013904223u;
    return static_cast<int>((state >> 8) % static_cast<uint32_t>(bound));
  };
  for (int i = 0; i < 400; ++i) {
    const int num_rows = next(kRows + 1);
    const int start = next(kColumns - num_rows + 1);
    ASSERT_NO_FATAL_FAILURE(
        FillAndExpectTheStockMask(mask, kRows, kColumns, start, num_rows));
  }
  EXPECT_EQ(fill_.num_whole_fills(), 1);
}

TEST_F(CausalMaskFillTest, WritesOnlyWhatChanges) {
  TensorBuffer mask = MakeMask(*env_, 8, 64);
  ASSERT_OK(fill_.Fill(mask, 0, 8));
  // A byte that no row needs to change for the next call, and that is not
  // where the ones of a row end: it stays as it is.
  std::string bytes = BytesOf(mask);
  bytes[3 * 64 + 1] = '\x55';
  Write(mask, bytes);
  ASSERT_OK(fill_.Fill(mask, 8, 8));
  std::string expected = StockMask(*env_, 8, 64, 8, 8);
  EXPECT_NE(BytesOf(mask), expected);
  expected[3 * 64 + 1] = '\x55';
  EXPECT_EQ(BytesOf(mask), expected);
  EXPECT_EQ(fill_.num_whole_fills(), 1);
}

TEST_F(CausalMaskFillTest, WritesTheWholeMaskIfAnEndOfTheOnesIsNotAsItLeftIt) {
  // The last one of a row, or the zero after it, in the first row, in a row
  // in the middle and in the last row; and in a row without ones.
  struct Case {
    int row;
    int column;
  };
  // After the call of 6 rows from the step 10, row r holds 11 + r ones.
  for (const Case& c : {Case{0, 10}, Case{0, 11}, Case{3, 13}, Case{3, 14},
                        Case{5, 15}, Case{5, 16}, Case{7, 0}}) {
    SCOPED_TRACE(absl::StrCat("Row ", c.row, ", column ", c.column));
    fill_ = CausalMaskFill();
    TensorBuffer mask = MakeMask(*env_, 8, 64);
    ASSERT_OK(fill_.Fill(mask, 10, 6));
    ASSERT_EQ(fill_.num_whole_fills(), 1);
    std::string bytes = BytesOf(mask);
    bytes[c.row * 64 + c.column] ^= 1;
    // More bytes that are not as they were left.
    bytes[2 * 64 + 40] = '\x55';
    bytes[6 * 64 + 3] = '\x55';
    Write(mask, bytes);
    ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 16, 8));
    EXPECT_EQ(fill_.num_whole_fills(), 2);
    // And from there on only what changes again.
    ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 24, 8));
    EXPECT_EQ(fill_.num_whole_fills(), 2);
  }
}

TEST_F(CausalMaskFillTest, WritesTheWholeMaskOfAnotherBuffer) {
  TensorBuffer mask = MakeMask(*env_, 8, 64);
  TensorBuffer other = MakeMask(*env_, 8, 64);
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 0, 8));
  // The other buffer has what the mask has where the ones of the rows end,
  // and something else in another place: only its address tells them apart.
  std::string bytes = BytesOf(mask);
  bytes[5 * 64 + 2] = '\0';
  Write(other, bytes);
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(other, 8, 64, 8, 8));
  EXPECT_EQ(fill_.num_whole_fills(), 2);
  // A buffer of another shape.
  TensorBuffer small = MakeMask(*env_, 4, 32);
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(small, 4, 32, 16, 4));
  EXPECT_EQ(fill_.num_whole_fills(), 3);
}

TEST_F(CausalMaskFillTest, WritesTheWholeMaskAfterItForgot) {
  TensorBuffer mask = MakeMask(*env_, 8, 64);
  ASSERT_OK(fill_.Fill(mask, 0, 8));
  // What something else left in the mask: as before where the ones of the
  // rows end, and not in another place.
  std::string bytes = BytesOf(mask);
  bytes[5 * 64 + 2] = '\0';
  Write(mask, bytes);
  fill_.Forget();
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 8, 8));
  EXPECT_EQ(fill_.num_whole_fills(), 2);
}

TEST_F(CausalMaskFillTest, FailsForACallThatTheMaskHasNoRoomFor) {
  TensorBuffer mask = MakeMask(*env_, 8, 64);
  ASSERT_OK(fill_.Fill(mask, 8, 8));
  const std::string before = BytesOf(mask);
  EXPECT_THAT(fill_.Fill(mask, 57, 8),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(fill_.Fill(mask, 0, 9),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(fill_.Fill(mask, -1, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(fill_.Fill(mask, 64, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(BytesOf(mask), before);
  // The last call that it has room for, and a call without rows.
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 56, 8));
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 64, 0));
  ASSERT_NO_FATAL_FAILURE(FillAndExpectTheStockMask(mask, 8, 64, 63, 1));
  EXPECT_EQ(fill_.num_whole_fills(), 1);
}

TEST_F(CausalMaskFillTest, FillsOnlyStaticBoolMasksOfOneBatch) {
  const auto type = [](ElementType element_type, std::vector<int32_t> shape) {
    return RankedTensorType(element_type,
                            Layout(Dimensions(shape.begin(), shape.end())));
  };
  EXPECT_OK(CausalMaskFill::Supports(type(ElementType::Bool, {1, 1, 8, 64})));
  EXPECT_OK(CausalMaskFill::Supports(type(ElementType::Bool, {1, 1, 1, 1})));
  EXPECT_THAT(
      CausalMaskFill::Supports(type(ElementType::Float32, {1, 1, 8, 64})),
      StatusIs(absl::StatusCode::kFailedPrecondition, "is FLOAT32, not BOOL"));
  EXPECT_THAT(
      CausalMaskFill::Supports(type(ElementType::Float16, {1, 1, 8, 64})),
      StatusIs(absl::StatusCode::kFailedPrecondition, "is FLOAT16, not BOOL"));
  EXPECT_THAT(CausalMaskFill::Supports(type(ElementType::Int32, {1, 1, 8, 64})),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       "is of another type, not BOOL"));
  for (const std::vector<int32_t>& shape :
       {std::vector<int32_t>{1, 8, 64}, std::vector<int32_t>{2, 1, 8, 64},
        std::vector<int32_t>{1, 2, 8, 64},
        std::vector<int32_t>{1, 1, 1, 8, 64}}) {
    EXPECT_THAT(CausalMaskFill::Supports(type(ElementType::Bool, shape)),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         "is not of the shape [1, 1, rows, columns]"));
  }
  for (const std::vector<int32_t>& shape :
       {std::vector<int32_t>{1, 1, -1, 64},
        std::vector<int32_t>{1, 1, 8, -1}}) {
    EXPECT_THAT(
        CausalMaskFill::Supports(type(ElementType::Bool, shape)),
        StatusIs(absl::StatusCode::kFailedPrecondition, "has a dynamic shape"));
  }

  // A mask that it does not fill is not written.
  TensorBuffer floats = MakeBuffer(
      *env_, type(ElementType::Float32, {1, 1, 2, 4}), 8 * sizeof(float));
  const std::string before = BytesOf(floats);
  EXPECT_THAT(fill_.Fill(floats, 0, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(BytesOf(floats), before);
}

// The masks of prefill signatures, with this test in the place of the stock
// executor: it has the mask role, makes the buffers of a signature when the
// signature first runs, names them by views of the role as the stock executor
// does, and fills the masks while it has the role.
class StockExecutorOfTheTest {
 public:
  explicit StockExecutorOfTheTest(Environment& env) : env_(env) {}

  std::optional<std::string>& role() { return role_; }

  // The rows of the mask of a signature: the number after "prefill_".
  static int RowsOf(absl::string_view signature) {
    int rows = 0;
    ABSL_CHECK(absl::SimpleAtoi(signature.substr(8), &rows));
    return rows;
  }

  // The inputs of a run of `signature` for `num_rows` rows from the step
  // `start`, as the stock executor gives them to its pre-run callback.
  BufferMap InputsOfARun(const std::string& signature, int start,
                         int num_rows) {
    const int rows = RowsOf(signature);
    if (!buffers_.contains(signature)) {
      ABSL_CHECK(role_.has_value());
      BufferMap& buffers = buffers_[signature];
      buffers.insert_or_assign(absl::string_view(*role_),
                               MakeMask(env_, rows, kColumns));
      buffers.insert_or_assign(
          kLocal,
          MakeBuffer(env_,
                     RankedTensorType(
                         ElementType::Bool,
                         Layout(Dimensions({1, 1, rows, kWindow + rows}))),
                     static_cast<size_t>(rows) * (kWindow + rows)));
    }
    BufferMap& buffers = buffers_[signature];
    buffers.insert_or_assign(kPositions,
                             MakePositions(env_, rows, start, num_rows));
    if (role_.has_value()) {
      ABSL_CHECK_OK(InitializeAndFillAttentionMask(
          buffers[absl::string_view(*role_)], /*is_f16=*/false, start, num_rows,
          proto::ATTENTION_MASK_TYPE_CAUSAL));
      ABSL_CHECK_OK(FillTheLocalMask(buffers[kLocal], start, num_rows));
    }
    BufferMap inputs;
    for (auto& [name, buffer] : buffers) {
      auto duplicate = buffer.Duplicate();
      ABSL_CHECK(duplicate.HasValue());
      inputs.insert_or_assign(name, std::move(*duplicate));
    }
    return inputs;
  }

  // The mask of `signature`, which is named "mask" whoever has the role.
  TensorBuffer& mask(const std::string& signature) {
    return buffers_.at(signature).at("mask");
  }
  TensorBuffer& local_mask(const std::string& signature) {
    return buffers_.at(signature).at(kLocal);
  }

  static absl::Status FillTheLocalMask(TensorBuffer& mask, int start,
                                       int num_rows) {
    return InitializeAndFillAttentionMask(
        mask, /*is_f16=*/false, start, num_rows,
        proto::ATTENTION_MASK_TYPE_CAUSAL, /*token_ids=*/std::nullopt, kWindow,
        RingBufferAttentionMaskMode::kPrefill);
  }

  // What the stock fill leaves in the local mask of a signature of `rows`
  // rows.
  std::string StockLocalMask(int rows, int start, int num_rows) {
    TensorBuffer mask = MakeBuffer(
        env_,
        RankedTensorType(ElementType::Bool,
                         Layout(Dimensions({1, 1, rows, kWindow + rows}))),
        static_cast<size_t>(rows) * (kWindow + rows));
    ABSL_CHECK_OK(FillTheLocalMask(mask, start, num_rows));
    return BytesOf(mask);
  }

  static constexpr int kColumns = 48;
  static constexpr int kWindow = 6;
  static constexpr char kPositions[] = "input_pos";
  static constexpr char kLocal[] = "local_mask";

 private:
  Environment& env_;
  std::optional<std::string> role_ = "mask";
  absl::flat_hash_map<std::string, BufferMap> buffers_;
};

class FastPrefillMaskOfConfigTest : public ::testing::Test {
 protected:
  void SetUp() override {
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    env_ = std::make_unique<Environment>(std::move(env));
    stock_ = std::make_unique<StockExecutorOfTheTest>(*env_);
  }

  FastPrefillMask::Config Config(std::vector<std::string> signatures,
                                 bool with_local_mask = false) {
    FastPrefillMask::Config config;
    config.role = &stock_->role();
    config.signatures = std::move(signatures);
    config.positions_name = StockExecutorOfTheTest::kPositions;
    if (with_local_mask) {
      config.local_name = StockExecutorOfTheTest::kLocal;
      config.sliding_window_size = StockExecutorOfTheTest::kWindow;
    }
    return config;
  }

  // A run of `signature`, after which its mask must be the stock fill's.
  void RunAndExpectTheStockMask(FastPrefillMask& mask,
                                const std::string& signature, int start,
                                int num_rows) {
    SCOPED_TRACE(
        absl::StrCat(signature, ": ", num_rows, " rows from the step ", start));
    BufferMap inputs = stock_->InputsOfARun(signature, start, num_rows);
    ASSERT_OK(mask.OnPrefillRun(signature, inputs));
    ASSERT_EQ(BytesOf(stock_->mask(signature)),
              StockMask(*env_, StockExecutorOfTheTest::RowsOf(signature),
                        StockExecutorOfTheTest::kColumns, start, num_rows));
  }

  std::unique_ptr<Environment> env_;
  std::unique_ptr<StockExecutorOfTheTest> stock_;
};

TEST_F(FastPrefillMaskOfConfigTest, NeedsTheMaskRole) {
  FastPrefillMask::Config config = Config({"prefill_8"});
  config.role = nullptr;
  EXPECT_EQ(FastPrefillMask::Create(config), nullptr);
  stock_->role().reset();
  EXPECT_EQ(FastPrefillMask::Create(Config({"prefill_8"})), nullptr);
}

TEST_F(FastPrefillMaskOfConfigTest, TakesTheRoleOnceEveryPrefillSignatureRan) {
  const std::unique_ptr<FastPrefillMask> mask =
      FastPrefillMask::Create(Config({"prefill_8", "prefill_4"}));
  ASSERT_NE(mask, nullptr);
  EXPECT_FALSE(mask->active());
  EXPECT_EQ(stock_->role(), "mask");

  // While a signature has not run, the stock executor fills the masks.
  LoggedLines log(kMaskPrefix);
  for (int start = 0; start < 24; start += 8) {
    ASSERT_NO_FATAL_FAILURE(
        RunAndExpectTheStockMask(*mask, "prefill_8", start, 8));
    EXPECT_FALSE(mask->active());
    EXPECT_EQ(stock_->role(), "mask");
  }
  EXPECT_THAT(log.lines(), IsEmpty());
  // The run of the last signature: the stock executor has made all its
  // buffers, and loses the role.
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_4", 24, 3));
  EXPECT_TRUE(mask->active());
  EXPECT_EQ(stock_->role(), std::nullopt);
  EXPECT_THAT(log.lines(),
              ElementsAre("NVIDIA fast prefill mask: the incremental fill of "
                          "the mask input \"mask\" (BOOL, causal) is active: a "
                          "prefill call writes only the columns that "
                          "changed."));

  // From here on the masks of both signatures are filled without it, in any
  // order of the signatures.
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 27, 8));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_4", 35, 4));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 39, 8));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_4", 47, 1));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_4", 0, 4));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 4, 2));
  EXPECT_EQ(stock_->role(), std::nullopt);
  EXPECT_THAT(log.lines(), SizeIs(1));
}

TEST_F(FastPrefillMaskOfConfigTest, WritesOnlyWhatChangesOnceItHasTheRole) {
  const std::unique_ptr<FastPrefillMask> mask =
      FastPrefillMask::Create(Config({"prefill_8"}));
  ASSERT_NE(mask, nullptr);
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 0, 8));
  ASSERT_TRUE(mask->active());
  // Its first call writes the whole mask, whatever the mask holds.
  Write(stock_->mask("prefill_8"), std::string(8 * 48, '\x55'));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 8, 8));
  // The next one leaves a byte that no row needs to change.
  std::string bytes = BytesOf(stock_->mask("prefill_8"));
  bytes[5 * 48 + 2] = '\x55';
  Write(stock_->mask("prefill_8"), bytes);
  BufferMap inputs = stock_->InputsOfARun("prefill_8", 16, 8);
  ASSERT_OK(mask->OnPrefillRun("prefill_8", inputs));
  std::string expected = StockMask(*env_, 8, 48, 16, 8);
  expected[5 * 48 + 2] = '\x55';
  EXPECT_EQ(BytesOf(stock_->mask("prefill_8")), expected);
}

TEST_F(FastPrefillMaskOfConfigTest, KeepsTheNamesOfTheStockExecutorsBuffers) {
  const std::unique_ptr<FastPrefillMask> mask =
      FastPrefillMask::Create(Config({"prefill_8"}));
  ASSERT_NE(mask, nullptr);
  // The characters that the stock executor names its mask buffers by.
  ASSERT_TRUE(stock_->role().has_value());
  const absl::string_view name = *stock_->role();
  ASSERT_EQ(name, "mask");
  // They stay where they are and what they are when the role is taken away
  // and given back: a view of them names the buffer in the maps of the stock
  // executor all the time.
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 0, 8));
  ASSERT_TRUE(mask->active());
  EXPECT_EQ(name, "mask");
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 8, 8));
  EXPECT_OK(mask->RunWithStockMasks([&] {
    EXPECT_EQ(stock_->role(), "mask");
    EXPECT_EQ(stock_->role()->data(), name.data());
    return absl::OkStatus();
  }));
  EXPECT_EQ(stock_->role(), std::nullopt);
  EXPECT_EQ(name, "mask");
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 16, 8));
}

TEST_F(FastPrefillMaskOfConfigTest, LeavesTheMasksToACallThatBringsItsOwn) {
  const std::unique_ptr<FastPrefillMask> mask =
      FastPrefillMask::Create(Config({"prefill_8"}));
  ASSERT_NE(mask, nullptr);
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 0, 8));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 8, 8));
  ASSERT_TRUE(mask->active());

  // A call of the stock executor that writes its own mask and runs the
  // signature: it has the role, and its mask is what the model gets. Its mask
  // is the one of the last prefill call but for one byte, which is not where
  // the ones of a row end.
  std::string own_mask = BytesOf(stock_->mask("prefill_8"));
  own_mask[2 * 48] = '\0';
  const absl::Status status = mask->RunWithStockMasks([&] {
    EXPECT_EQ(stock_->role(), "mask");
    EXPECT_FALSE(mask->active());
    BufferMap inputs = stock_->InputsOfARun("prefill_8", 16, 8);
    Write(stock_->mask("prefill_8"), own_mask);
    EXPECT_OK(mask->OnPrefillRun("prefill_8", inputs));
    EXPECT_EQ(BytesOf(inputs.at("mask")), own_mask);
    return absl::DataLossError("The status of the call.");
  });
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kDataLoss));
  // After it the role is away again, and the next prefill call writes the
  // whole mask over what the call left there.
  EXPECT_TRUE(mask->active());
  EXPECT_EQ(stock_->role(), std::nullopt);
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 24, 8));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 32, 8));
}

TEST_F(FastPrefillMaskOfConfigTest, ACallWithItsOwnMasksMayBeTheFirstRun) {
  const std::unique_ptr<FastPrefillMask> mask =
      FastPrefillMask::Create(Config({"prefill_8", "prefill_4"}));
  ASSERT_NE(mask, nullptr);
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 0, 8));
  ASSERT_FALSE(mask->active());
  // The stock executor makes the buffers of the other signature in a call
  // that brings its own masks: it keeps the role during the call, and loses
  // it after the call.
  EXPECT_OK(mask->RunWithStockMasks([&] {
    BufferMap inputs = stock_->InputsOfARun("prefill_4", 8, 4);
    EXPECT_OK(mask->OnPrefillRun("prefill_4", inputs));
    EXPECT_EQ(stock_->role(), "mask");
    return absl::OkStatus();
  }));
  EXPECT_TRUE(mask->active());
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_4", 12, 4));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 16, 8));
}

TEST_F(FastPrefillMaskOfConfigTest, GivesTheRoleBackWhenItIsDestroyed) {
  std::unique_ptr<FastPrefillMask> mask =
      FastPrefillMask::Create(Config({"prefill_8"}));
  ASSERT_NE(mask, nullptr);
  ASSERT_TRUE(stock_->role().has_value());
  const absl::string_view name = *stock_->role();
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 0, 8));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 8, 8));
  ASSERT_EQ(stock_->role(), std::nullopt);
  mask.reset();
  // The stock executor has the role again, with the characters that name its
  // buffers where they were, and fills its masks itself.
  ASSERT_EQ(stock_->role(), "mask");
  EXPECT_EQ(stock_->role()->data(), name.data());
  for (const int start : {16, 24, 3}) {
    BufferMap inputs = stock_->InputsOfARun("prefill_8", start, 8);
    EXPECT_EQ(BytesOf(inputs.at("mask")), StockMask(*env_, 8, 48, start, 8));
  }

  // An object that never took the role leaves it where it is.
  mask = FastPrefillMask::Create(Config({"prefill_8", "prefill_4"}));
  ASSERT_NE(mask, nullptr);
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 11, 8));
  mask.reset();
  EXPECT_EQ(stock_->role(), "mask");
}

TEST_F(FastPrefillMaskOfConfigTest, FillsALocalMaskAsTheStockExecutorDoes) {
  const std::unique_ptr<FastPrefillMask> mask =
      FastPrefillMask::Create(Config({"prefill_8"}, /*with_local_mask=*/true));
  ASSERT_NE(mask, nullptr);
  struct Call {
    int start;
    int num_rows;
  };
  for (const Call& call : {Call{0, 8}, Call{8, 8}, Call{16, 3}, Call{19, 8},
                           Call{2, 5}, Call{40, 8}}) {
    ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(
        *mask, "prefill_8", call.start, call.num_rows));
    EXPECT_EQ(BytesOf(stock_->local_mask("prefill_8")),
              stock_->StockLocalMask(8, call.start, call.num_rows));
  }
  EXPECT_TRUE(mask->active());
}

TEST_F(FastPrefillMaskOfConfigTest, FailsARunWithoutAMaskOrPositions) {
  const std::unique_ptr<FastPrefillMask> mask =
      FastPrefillMask::Create(Config({"prefill_8"}, /*with_local_mask=*/true));
  ASSERT_NE(mask, nullptr);
  ASSERT_NO_FATAL_FAILURE(RunAndExpectTheStockMask(*mask, "prefill_8", 0, 8));
  ASSERT_TRUE(mask->active());
  for (const absl::string_view missing : {"mask", "input_pos", "local_mask"}) {
    BufferMap inputs = stock_->InputsOfARun("prefill_8", 8, 8);
    inputs.erase(missing);
    EXPECT_THAT(mask->OnPrefillRun("prefill_8", inputs),
                StatusIs(absl::StatusCode::kInternal));
  }
  // A run of rows that the mask has no room for.
  BufferMap inputs = stock_->InputsOfARun("prefill_8", 44, 8);
  EXPECT_THAT(mask->OnPrefillRun("prefill_8", inputs),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// The masks of stock executors.

// A stock executor of a model, with or without a prefill host that fills its
// masks. Its pre-run callback is the test's: it lets the host see a run
// first, as the executors of this package do, and then keeps what the model
// is given.
class Harness {
 public:
  // What the model is given in a run of a prefill signature.
  struct Call {
    std::string signature;
    std::string positions;
    std::string mask;
    std::string local_mask;

    bool operator==(const Call& other) const {
      return signature == other.signature && positions == other.positions &&
             mask == other.mask && local_mask == other.local_mask;
    }
  };

  static absl::StatusOr<std::unique_ptr<Harness>> Create(
      ModelResources& resources, const LlmExecutorSettings& settings,
      bool with_fast_mask) {
    auto harness = absl::WrapUnique(new Harness());
    LITERT_ASSIGN_OR_RETURN(auto env, Environment::Create({}));
    harness->env_ = std::make_unique<Environment>(std::move(env));
    LITERT_ASSIGN_OR_RETURN(harness->executor_,
                            CreateLlmLiteRtCompiledModelExecutor(
                                settings, *harness->env_, resources));
    harness->stock_ = dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(
        harness->executor_.get());
    if (harness->stock_ == nullptr) {
      return absl::InternalError("Not a stock executor.");
    }
    const ModelSignatures& signatures =
        ExecutorInternals::prefill_signatures(*harness->stock_);
    harness->positions_name_ = signatures.input_positions;
    harness->mask_name_ = signatures.input_attn_mask.value_or("");
    harness->local_mask_name_ = signatures.input_attn_mask_local.value_or("");
    if (with_fast_mask) {
      LITERT_ASSIGN_OR_RETURN(
          harness->host_,
          PrefillHost::Create(PrefillHostOptions{.fast_prefill_mask = true},
                              *harness->stock_, resources));
    }
    Harness* self = harness.get();
    harness->stock_->UpdatePreGraphRunCallback(
        [self](absl::string_view signature, int /*step*/, BufferMap& buffers) {
          if (self->host_ != nullptr) {
            self->host_->OnGraphRunStart(signature, buffers);
          }
          if (!absl::StartsWith(signature, "prefill")) {
            return;
          }
          const auto bytes_of = [&buffers](const std::string& name) {
            const auto buffer = buffers.find(name);
            return buffer == buffers.end() ? std::string("none")
                                           : BytesOf(buffer->second);
          };
          self->calls_.push_back(
              Call{.signature = std::string(signature),
                   .positions = bytes_of(self->positions_name_),
                   .mask = bytes_of(self->mask_name_),
                   .local_mask = bytes_of(self->local_mask_name_)});
        });
    RuntimeConfig runtime_config;
    runtime_config.sampler_params = GreedySamplerParams();
    LITERT_ASSIGN_OR_RETURN(auto context, harness->executor_->CreateNewContext(
                                              std::nullopt, runtime_config));
    LITERT_RETURN_IF_ERROR(
        harness->executor_->RestoreContext(std::move(context)));
    return harness;
  }

  ~Harness() { stock_->UpdatePreGraphRunCallback(nullptr); }

  LlmExecutor& executor() { return *executor_; }
  LlmLiteRtCompiledModelExecutorBase& stock() { return *stock_; }
  PrefillHost* host() { return host_.get(); }

  // Whether the stock executor has the mask role of its prefill signatures.
  bool StockHasTheMaskRole() const {
    return ExecutorInternals::prefill_signatures(*stock_)
        .input_attn_mask.has_value();
  }

  // One prefill turn, through the host if there is one.
  absl::Status Prefill(const std::vector<int>& tokens) {
    LITERT_ASSIGN_OR_RETURN(
        auto tokens_buffer,
        CopyToTensorBuffer<int>(tokens, {1, static_cast<int>(tokens.size())}));
    ExecutorInputs inputs;
    inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
    const ExecutorPrefillParams params;
    if (host_ == nullptr) {
      return executor_->Prefill(inputs, params);
    }
    return host_->RunTurn(inputs,
                          [&] { return executor_->Prefill(inputs, params); });
  }

  // The calls since the last time this was asked.
  std::vector<Call> TakeCalls() { return std::exchange(calls_, {}); }

  // Destroys the host: the stock executor runs on without it.
  void DestroyTheHost() { host_.reset(); }

 private:
  Harness() = default;

  std::unique_ptr<Environment> env_;
  std::unique_ptr<LlmExecutor> executor_;
  LlmLiteRtCompiledModelExecutorBase* stock_ = nullptr;
  std::unique_ptr<PrefillHost> host_;
  std::string positions_name_;
  std::string mask_name_;
  std::string local_mask_name_;
  std::vector<Call> calls_;
};

// One step of a test: something done to an executor.
struct Step {
  std::string name;
  std::function<absl::Status(Harness&)> run;
};

Step PrefillStep(std::string name, int num_tokens, int seed = 0) {
  return Step{std::move(name), [=](Harness& harness) {
                std::vector<int> tokens = FakePrompt(num_tokens + seed);
                tokens.erase(tokens.begin(), tokens.begin() + seed);
                return harness.Prefill(tokens);
              }};
}

Step DecodeStep(std::string name, int num_tokens) {
  return Step{std::move(name), [=](Harness& harness) {
                return DecodeTokens(harness.executor(), num_tokens).status();
              }};
}

// Does `steps` to a stock executor without a host and to one with a host that
// fills its masks, and expects after every step that the model was given the
// same bytes in every prefill call of the step, the whole mask among them.
// `num_calls` gets the prefill calls of each step.
void ExpectTheMasksOfTheStockExecutor(ModelResources& resources,
                                      const LlmExecutorSettings& settings,
                                      const std::vector<Step>& steps,
                                      std::vector<int>* num_calls = nullptr) {
  ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Harness> stock,
      Harness::Create(resources, settings, /*with_fast_mask=*/false));
  ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Harness> fast,
      Harness::Create(resources, settings, /*with_fast_mask=*/true));
  ASSERT_TRUE(fast->StockHasTheMaskRole());
  for (size_t i = 0; i < steps.size(); ++i) {
    SCOPED_TRACE(steps[i].name);
    const absl::Status stock_status = steps[i].run(*stock);
    const absl::Status fast_status = steps[i].run(*fast);
    ASSERT_OK(stock_status);
    ASSERT_OK(fast_status);
    const std::vector<Harness::Call> stock_calls = stock->TakeCalls();
    const std::vector<Harness::Call> fast_calls = fast->TakeCalls();
    ASSERT_EQ(fast_calls.size(), stock_calls.size());
    for (size_t call = 0; call < stock_calls.size(); ++call) {
      SCOPED_TRACE(absl::StrCat("Prefill call ", call, " of the step"));
      EXPECT_EQ(fast_calls[call].signature, stock_calls[call].signature);
      EXPECT_EQ(fast_calls[call].positions, stock_calls[call].positions);
      EXPECT_THAT(stock_calls[call].mask, Not(IsEmpty()));
      EXPECT_NE(stock_calls[call].mask, "none");
      EXPECT_TRUE(fast_calls[call].mask == stock_calls[call].mask)
          << "The masks differ.";
      EXPECT_TRUE(fast_calls[call].local_mask == stock_calls[call].local_mask)
          << "The local masks differ.";
    }
    if (num_calls != nullptr) {
      num_calls->push_back(static_cast<int>(stock_calls.size()));
    }
    // From the first prefill call on, the stock executor of the host has made
    // the buffers of its one prefill signature and fills no mask.
    if (i > 0) {
      EXPECT_FALSE(fast->StockHasTheMaskRole());
    }
    EXPECT_TRUE(stock->StockHasTheMaskRole());
    ASSERT_OK_AND_ASSIGN(const int stock_step,
                         stock->executor().GetCurrentStep());
    ASSERT_OK_AND_ASSIGN(const int fast_step,
                         fast->executor().GetCurrentStep());
    EXPECT_EQ(fast_step, stock_step);
  }
  // Both decode the same tokens from where the steps left them.
  ASSERT_OK_AND_ASSIGN(const std::vector<int> stock_tokens,
                       DecodeTokens(stock->executor(), 3));
  ASSERT_OK_AND_ASSIGN(const std::vector<int> fast_tokens,
                       DecodeTokens(fast->executor(), 3));
  EXPECT_EQ(fast_tokens, stock_tokens);
}

class FastPrefillMaskTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(resources_, FakeStatefulModelResources::Create());
  }

  void TearDown() override {
    // Removes the registration that a test left.
    UpdateSpeculativeBackendRegistration(SpeculativeBackendRequest(),
                                         /*resources=*/nullptr, /*kinds=*/{});
  }

  std::unique_ptr<FakeStatefulModelResources> resources_;
};

// The model of these tests prefills 8 tokens in a call, into a context of 64.
// A turn keeps its last token for the next call, so a turn of n tokens after
// another turn has calls for n tokens.

TEST_F(FastPrefillMaskTest, TheFirstCallOfATurn) {
  std::vector<int> num_calls;
  ASSERT_NO_FATAL_FAILURE(ExpectTheMasksOfTheStockExecutor(
      *resources_, FakeBaseSettings(),
      {PrefillStep("The turn in which the stock executor makes its buffers", 4),
       PrefillStep("A turn of one call", 8, /*seed=*/4),
       PrefillStep("A turn of three calls", 24, /*seed=*/12)},
      &num_calls));
  EXPECT_THAT(num_calls, ElementsAre(1, 1, 3));
}

TEST_F(FastPrefillMaskTest, ATurnThatStartsInTheMiddleOfAChunk) {
  std::vector<int> num_calls;
  ASSERT_NO_FATAL_FAILURE(ExpectTheMasksOfTheStockExecutor(
      *resources_, FakeBaseSettings(),
      {PrefillStep("A turn that ends in the middle of a chunk", 6),
       PrefillStep("A turn that starts there", 21, /*seed=*/6),
       PrefillStep("Another one", 5, /*seed=*/27),
       PrefillStep("A turn of one token", 1, /*seed=*/32)},
      &num_calls));
  EXPECT_THAT(num_calls, ElementsAre(1, 3, 1, 1));
}

TEST_F(FastPrefillMaskTest, TheLastCallOfATurnWithUnusedRows) {
  std::vector<int> num_calls;
  ASSERT_NO_FATAL_FAILURE(ExpectTheMasksOfTheStockExecutor(
      *resources_, FakeBaseSettings(),
      {PrefillStep("A turn whose last call has 3 rows", 20),
       PrefillStep("A turn whose last call has 1 row", 9, /*seed=*/20),
       PrefillStep("A turn of one call with 2 rows", 2, /*seed=*/29),
       PrefillStep("A turn whose last call has 7 rows", 15, /*seed=*/31)},
      &num_calls));
  EXPECT_THAT(num_calls, ElementsAre(3, 2, 1, 2));
}

TEST_F(FastPrefillMaskTest, ASecondTurnAfterDecodeSteps) {
  ASSERT_NO_FATAL_FAILURE(ExpectTheMasksOfTheStockExecutor(
      *resources_, FakeBaseSettings(),
      {PrefillStep("The first turn", 13), DecodeStep("Five decode steps", 5),
       PrefillStep("The second turn", 11, /*seed=*/13),
       DecodeStep("One decode step", 1),
       PrefillStep("The third turn", 3, /*seed=*/24),
       DecodeStep("Nine decode steps", 9),
       PrefillStep("The fourth turn", 12, /*seed=*/27)}));
}

TEST_F(FastPrefillMaskTest, ATurnAfterAResetOfTheSession) {
  const Step reset = {
      "A reset", [](Harness& harness) { return harness.executor().Reset(); }};
  ASSERT_NO_FATAL_FAILURE(ExpectTheMasksOfTheStockExecutor(
      *resources_, FakeBaseSettings(),
      {PrefillStep("A long turn", 45), DecodeStep("Decode steps", 4), reset,
       PrefillStep("The first turn after the reset", 5),
       PrefillStep("The second turn after the reset", 14, /*seed=*/5), reset,
       reset, PrefillStep("A turn after two resets", 30)}));
}

TEST_F(FastPrefillMaskTest, ANewContextAfterALongOne) {
  const Step new_context = {"A new context", [](Harness& harness) {
                              return StartGreedyContext(harness.executor());
                            }};
  ASSERT_NO_FATAL_FAILURE(ExpectTheMasksOfTheStockExecutor(
      *resources_, FakeBaseSettings(),
      {PrefillStep("A turn that fills most of the context", 58), new_context,
       PrefillStep("A short turn in the new context", 3),
       PrefillStep("A longer one", 19, /*seed=*/3)}));
}

TEST_F(FastPrefillMaskTest, ATurnAfterARewind) {
  const auto rewind_to = [](int step) {
    return Step{absl::StrCat("A rewind to the step ", step),
                [step](Harness& harness) {
                  return harness.executor().SetCurrentStep(step);
                }};
  };
  ASSERT_NO_FATAL_FAILURE(ExpectTheMasksOfTheStockExecutor(
      *resources_, FakeBaseSettings(),
      {PrefillStep("A turn", 30), rewind_to(22),
       PrefillStep("A turn from the step 22", 12, /*seed=*/1), rewind_to(5),
       PrefillStep("A turn from the step 5", 6, /*seed=*/2), rewind_to(5),
       PrefillStep("The same turn again", 6, /*seed=*/2)}));
}

TEST_F(FastPrefillMaskTest, AContextThatIsClonedAndRestored) {
  auto clones = std::make_shared<
      absl::flat_hash_map<Harness*, std::unique_ptr<LlmContext>>>();
  const Step clone = {"A clone of the context", [clones](Harness& harness) {
                        auto context = harness.executor().CloneContext();
                        if (!context.ok()) {
                          return context.status();
                        }
                        (*clones)[&harness] = *std::move(context);
                        return absl::OkStatus();
                      }};
  const Step restore = {"The clone is restored", [clones](Harness& harness) {
                          return harness.executor().RestoreContext(
                              std::move((*clones)[&harness]));
                        }};
  ASSERT_NO_FATAL_FAILURE(ExpectTheMasksOfTheStockExecutor(
      *resources_, FakeBaseSettings(),
      {PrefillStep("A turn", 11), clone,
       PrefillStep("A turn after the clone", 26, /*seed=*/11),
       DecodeStep("Decode steps", 3), restore,
       PrefillStep("A turn in the restored context", 9, /*seed=*/40)}));
}

TEST_F(FastPrefillMaskTest, TheStockExecutorFillsItsMasksAgainWithoutTheHost) {
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Harness> stock,
                       Harness::Create(*resources_, FakeBaseSettings(),
                                       /*with_fast_mask=*/false));
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Harness> fast,
                       Harness::Create(*resources_, FakeBaseSettings(),
                                       /*with_fast_mask=*/true));
  const auto prefill = [&](int num_tokens) {
    ASSERT_OK(stock->Prefill(FakePrompt(num_tokens)));
    ASSERT_OK(fast->Prefill(FakePrompt(num_tokens)));
    const std::vector<Harness::Call> stock_calls = stock->TakeCalls();
    EXPECT_THAT(stock_calls, Not(IsEmpty()));
    EXPECT_TRUE(fast->TakeCalls() == stock_calls);
  };
  ASSERT_NO_FATAL_FAILURE(prefill(20));
  ASSERT_NO_FATAL_FAILURE(prefill(7));
  ASSERT_FALSE(fast->StockHasTheMaskRole());
  // The host goes, in the middle of a context.
  fast->DestroyTheHost();
  EXPECT_TRUE(fast->StockHasTheMaskRole());
  ASSERT_NO_FATAL_FAILURE(prefill(13));
  ASSERT_OK(DecodeTokens(stock->executor(), 3).status());
  ASSERT_OK(DecodeTokens(fast->executor(), 3).status());
  ASSERT_NO_FATAL_FAILURE(prefill(9));
  ASSERT_OK(stock->executor().Reset());
  ASSERT_OK(fast->executor().Reset());
  ASSERT_NO_FATAL_FAILURE(prefill(30));
  EXPECT_TRUE(fast->StockHasTheMaskRole());
}

// A model with a local mask: the ring variant of the checksum fake LM, whose
// prefill signature has the inputs `mask` and `local_mask`.
constexpr char kRingModelPath[] =
    "litert_lm/runtime/testdata/checksum_fake_lm_ring.tflite";

class RingModelResources : public ModelResources {
 public:
  static absl::StatusOr<std::unique_ptr<RingModelResources>> Create(
      proto::AttentionMaskType local_type =
          proto::ATTENTION_MASK_TYPE_UNSPECIFIED) {
    LITERT_ASSIGN_OR_RETURN(auto model, Model::CreateFromFile(Path()));
    auto resources = absl::WrapUnique(new RingModelResources(std::move(model)));
    proto::LlmExecutorMetadata* metadata =
        resources->metadata_.mutable_llm_executor_metadata();
    const auto add_state_buffer = [metadata](const std::string& name,
                                             proto::StateBuffer::Type type) {
      proto::StateBuffer* state_buffer = metadata->add_state_buffers();
      state_buffer->set_prefill_input_name(name);
      state_buffer->set_prefill_output_name(name);
      state_buffer->set_decode_input_name(name);
      state_buffer->set_decode_output_name(name);
      state_buffer->set_type(type);
      state_buffer->set_sequence_axis(2);
    };
    add_state_buffer("kv_cache_k_0", proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE);
    add_state_buffer("kv_cache_v_0",
                     proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE);
    add_state_buffer("kv_cache_local_k_0",
                     proto::StateBuffer::TYPE_LOCAL_KEY_CACHE);
    add_state_buffer("kv_cache_local_v_0",
                     proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE);
    // The window of the local attention of the model.
    metadata->mutable_attention_mask_settings()->set_sliding_window_size(8);
    if (local_type != proto::ATTENTION_MASK_TYPE_UNSPECIFIED) {
      metadata->mutable_attention_mask_settings()
          ->set_local_attention_mask_type(local_type);
    }
    return resources;
  }

  static std::string Path() {
    return (std::filesystem::path(::testing::SrcDir()) / kRingModelPath)
        .string();
  }

  // The settings of an executor of the model on the CPU.
  static LlmExecutorSettings Settings() {
    auto model_assets = ModelAssets::Create(Path());
    ABSL_CHECK_OK(model_assets);
    auto settings =
        LlmExecutorSettings::CreateDefault(*model_assets, Backend::CPU);
    ABSL_CHECK_OK(settings);
    settings->SetCacheDir(":nocache");
    settings->SetMaxNumTokens(64);
    CpuConfig cpu_config;
    cpu_config.number_of_threads = 1;
    settings->SetBackendConfig(cpu_config);
    return *settings;
  }

  using ModelResources::HasTFLiteModel;
  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType type) override {
    return type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE;
  }
  using ModelResources::GetTFLiteModel;
  absl::StatusOr<const Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType type) override {
    if (type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE) {
      return &model_;
    }
    return absl::NotFoundError("The test has no such model.");
  }
  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("The test has no tokenizer.");
  }
  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("The test has no LLM metadata.");
  }
  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    return &metadata_;
  }

 private:
  explicit RingModelResources(Model model) : model_(std::move(model)) {}

  Model model_;
  proto::ExecutorMetadata metadata_;
};

TEST_F(FastPrefillMaskTest, AModelWithALocalMask) {
  ASSERT_OK_AND_ASSIGN(const auto resources, RingModelResources::Create());
  // The model has the two masks, and its executor fills both.
  {
    ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Harness> stock,
        Harness::Create(*resources, RingModelResources::Settings(),
                        /*with_fast_mask=*/false));
    ASSERT_OK(stock->Prefill(FakePrompt(5)));
    const std::vector<Harness::Call> calls = stock->TakeCalls();
    ASSERT_THAT(calls, SizeIs(1));
    EXPECT_THAT(calls[0].mask, HasSubstr(std::string(1, '\1')));
    EXPECT_NE(calls[0].local_mask, "none");
    EXPECT_THAT(calls[0].local_mask, HasSubstr(std::string(1, '\1')));
  }
  LoggedLines log(kMaskPrefix);
  ASSERT_NO_FATAL_FAILURE(ExpectTheMasksOfTheStockExecutor(
      *resources, RingModelResources::Settings(),
      {PrefillStep("The first turn", 7),
       PrefillStep("A turn that starts in the middle of a chunk", 22,
                   /*seed=*/7),
       DecodeStep("Decode steps", 3),
       PrefillStep("A turn after decode steps", 10, /*seed=*/29),
       Step{"A reset",
            [](Harness& harness) { return harness.executor().Reset(); }},
       PrefillStep("A turn after a reset", 13)}));
  EXPECT_THAT(log.lines(), SizeIs(2));
}

// When the stock executor keeps its masks, and what is logged.

TEST_F(FastPrefillMaskTest, SaysWhoFillsTheMask) {
  LoggedLines log(kMaskPrefix);
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Harness> fast,
                       Harness::Create(*resources_, FakeBaseSettings(),
                                       /*with_fast_mask=*/true));
  EXPECT_THAT(
      log.lines(),
      ElementsAre("NVIDIA fast prefill mask: the mask input \"mask\" (BOOL, "
                  "causal) is filled by the stock executor until it has made "
                  "the buffers of its 1 prefill signature(s), and from then "
                  "on by the incremental fill."));
  EXPECT_TRUE(fast->StockHasTheMaskRole());
  ASSERT_OK(fast->Prefill(FakePrompt(20)));
  EXPECT_FALSE(fast->StockHasTheMaskRole());
  ASSERT_OK(fast->Prefill(FakePrompt(9)));
  EXPECT_THAT(log.lines(),
              ElementsAre(HasSubstr("is filled by the stock executor until"),
                          "NVIDIA fast prefill mask: the incremental fill of "
                          "the mask input \"mask\" (BOOL, causal) is active: a "
                          "prefill call writes only the columns that "
                          "changed."));
}

TEST_F(FastPrefillMaskTest, WritesTheWholeMaskOfTheStockExecutorOnce) {
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Harness> fast,
                       Harness::Create(*resources_, FakeBaseSettings(),
                                       /*with_fast_mask=*/true));
  const FastPrefillMask* mask = fast->host()->fast_prefill_mask_for_testing();
  ASSERT_NE(mask, nullptr);
  // The stock executor fills the mask of the first call.
  ASSERT_OK(fast->Prefill(FakePrompt(5)));
  EXPECT_TRUE(mask->active());
  EXPECT_EQ(mask->num_whole_fills(), 0);
  // The first call that the host fills writes the whole mask, and none of
  // the calls after it does: the buffer of the stock executor is where it
  // was, and holds what the host left in it.
  ASSERT_OK(fast->Prefill(FakePrompt(20)));
  EXPECT_THAT(fast->TakeCalls(), SizeIs(4));
  EXPECT_EQ(mask->num_whole_fills(), 1);
  ASSERT_OK(DecodeTokens(fast->executor(), 3).status());
  ASSERT_OK(fast->Prefill(FakePrompt(9)));
  ASSERT_OK(fast->executor().Reset());
  ASSERT_OK(fast->Prefill(FakePrompt(30)));
  EXPECT_THAT(fast->TakeCalls(), SizeIs(6));
  EXPECT_EQ(mask->num_whole_fills(), 1);
}

TEST_F(FastPrefillMaskTest, LeavesAMaskThatIsNotCausalToTheStockExecutor) {
  for (const proto::AttentionMaskType type :
       {proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL,
        proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL}) {
    SCOPED_TRACE(proto::AttentionMaskType_Name(type));
    FakeStatefulModelBundle bundle;
    bundle.executor_metadata->mutable_llm_executor_metadata()
        ->mutable_attention_mask_settings()
        ->set_attention_mask_type(type);
    ASSERT_OK_AND_ASSIGN(const auto resources,
                         FakeStatefulModelResources::Create(bundle));
    LoggedLines log(kMaskPrefix);
    ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Harness> fast,
                         Harness::Create(*resources, FakeBaseSettings(),
                                         /*with_fast_mask=*/true));
    EXPECT_THAT(
        log.lines(),
        ElementsAre("NVIDIA fast prefill mask: the masks of the prefill "
                    "signatures are filled by the stock executor: the mask "
                    "input \"mask\" is not causal.",
                    "NVIDIA fast prefill mask: the stock executor keeps "
                    "filling its masks: the mask input \"mask\" is not "
                    "causal"));
    EXPECT_TRUE(fast->StockHasTheMaskRole());
    if (type == proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL) {
      // The stock executor fills the masks, as without the host.
      ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Harness> stock,
                           Harness::Create(*resources, FakeBaseSettings(),
                                           /*with_fast_mask=*/false));
      for (const int num_tokens : {13, 9}) {
        ASSERT_OK(stock->Prefill(FakePrompt(num_tokens)));
        ASSERT_OK(fast->Prefill(FakePrompt(num_tokens)));
        EXPECT_TRUE(fast->TakeCalls() == stock->TakeCalls());
        EXPECT_TRUE(fast->StockHasTheMaskRole());
      }
    }
    EXPECT_THAT(log.lines(), SizeIs(2));
  }
}

TEST_F(FastPrefillMaskTest, LeavesALocalMaskThatDependsOnTheTokensToTheStock) {
  ASSERT_OK_AND_ASSIGN(const auto resources,
                       RingModelResources::Create(
                           proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL));
  LoggedLines log(kMaskPrefix);
  ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Harness> fast,
      Harness::Create(*resources, RingModelResources::Settings(),
                      /*with_fast_mask=*/true));
  EXPECT_THAT(log.lines(),
              ElementsAre(HasSubstr("are filled by the stock executor: the "
                                    "local mask input \"local_mask\" depends "
                                    "on the tokens."),
                          HasSubstr("the stock executor keeps filling its "
                                    "masks: the local mask input "
                                    "\"local_mask\" depends on the tokens")));
  EXPECT_TRUE(fast->StockHasTheMaskRole());
}

TEST_F(FastPrefillMaskTest, AFillThatFailsFailsTheTurn) {
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Harness> fast,
                       Harness::Create(*resources_, FakeBaseSettings(),
                                       /*with_fast_mask=*/true));
  ASSERT_OK(fast->Prefill(FakePrompt(5)));
  ASSERT_FALSE(fast->StockHasTheMaskRole());
  LITERT_ASSERT_OK_AND_ASSIGN(auto tokens_buffer,
                              CopyToTensorBuffer<int>(FakePrompt(3), {1, 3}));
  ExecutorInputs inputs;
  inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
  // A run of the prefill signature without a mask among its inputs, within a
  // turn that is fine otherwise.
  LoggedLines log(kMaskPrefix);
  EXPECT_THAT(fast->host()->RunTurn(inputs,
                                    [&] {
                                      BufferMap no_inputs;
                                      fast->host()->OnGraphRunStart("prefill_8",
                                                                    no_inputs);
                                      return absl::OkStatus();
                                    }),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("no positions or no mask")));
  EXPECT_THAT(log.lines(), IsEmpty());
  // The status of the turn itself comes first.
  EXPECT_THAT(fast->host()->RunTurn(inputs,
                                    [&] {
                                      BufferMap no_inputs;
                                      fast->host()->OnGraphRunStart("prefill_8",
                                                                    no_inputs);
                                      return absl::DataLossError("The turn.");
                                    }),
              StatusIs(absl::StatusCode::kDataLoss));
  // Outside of a turn there is nobody to tell but the log.
  BufferMap no_inputs;
  fast->host()->OnGraphRunStart("prefill_8", no_inputs);
  EXPECT_THAT(log.lines(), ElementsAre(HasSubstr("no positions or no mask")));
  // A run of another signature is none of its business.
  fast->host()->OnGraphRunStart("decode", no_inputs);
  EXPECT_THAT(log.lines(), SizeIs(1));
  // The next turns are fine.
  ASSERT_OK(fast->Prefill(FakePrompt(9)));
}

// The route of the command line tool.

// The run of the command line tool on the CPU test route: the executor that
// the registration creates, for the variables of the environment.
struct ToolRun {
  std::vector<std::string> digest_lines;
  std::vector<std::string> mask_lines;
  std::vector<int> tokens;
};

std::unique_ptr<LlmExecutor> CreateAsTheTool(ModelResources& resources,
                                             bool with_drafter) {
  SpeculativeBackendRequest request{.backend = Backend::CPU,
                                    .mode = with_drafter
                                                ? SpeculativeDecodingMode::kOn
                                                : SpeculativeDecodingMode::kOff,
                                    .test_on_cpu = true};
  LlmExecutorSettings settings = FakeBaseSettings();
  if (with_drafter) {
    EXPECT_TRUE(UpdateSpeculativeBackendRegistration(
        request, &resources, BuiltinSpeculativeDrafterKinds()));
    settings = FakeBaseSettings(
        SpeculativeDecodingMode::kOn,
        {"prefill_8", "decode", "verify", "verify_2", "verify_3"});
  } else {
    EXPECT_TRUE(UpdatePrefillHostBackendRegistration(request));
  }
  auto executor = ExecutorBackendRegistry::Instance().Create(
      Backend::CPU, settings, resources);
  EXPECT_OK(executor);
  if (!executor.ok()) {
    return nullptr;
  }
  if (with_drafter) {
    EXPECT_NE(dynamic_cast<SpeculativeDrafterExecutor*>(executor->get()),
              nullptr);
  } else {
    EXPECT_NE(dynamic_cast<PrefillHostExecutor*>(executor->get()), nullptr);
  }
  return *std::move(executor);
}

void RunAsTheTool(ModelResources& resources, bool with_drafter, ToolRun& run) {
  LoggedLines digest(kDigestPrefix);
  LoggedLines mask(kMaskPrefix);
  const std::unique_ptr<LlmExecutor> executor =
      CreateAsTheTool(resources, with_drafter);
  ASSERT_NE(executor, nullptr);
  ASSERT_OK(StartGreedyContext(*executor));
  const std::vector<int> prompt = FakePrompt(40);
  const auto part = [&](int begin, int end) {
    return std::vector<int>(prompt.begin() + begin, prompt.begin() + end);
  };
  ASSERT_OK(PrefillTokens(*executor, part(0, 19)));
  ASSERT_OK(PrefillTokens(*executor, part(19, 24)));
  ASSERT_OK_AND_ASSIGN(run.tokens, DecodeTokens(*executor, 6));
  ASSERT_OK(PrefillTokens(*executor, part(24, 40)));
  ASSERT_OK_AND_ASSIGN(const std::vector<int> more, DecodeTokens(*executor, 6));
  run.tokens.insert(run.tokens.end(), more.begin(), more.end());
  run.digest_lines = digest.lines();
  run.mask_lines = mask.lines();
}

TEST_F(FastPrefillMaskTest, TheDigestsOfARunAreThoseOfARunWithoutIt) {
  for (const bool with_drafter : {false, true}) {
    SCOPED_TRACE(with_drafter ? "With a drafter" : "Without a drafter");
    FakeStatefulModelBundle bundle;
    if (with_drafter) {
      bundle.drafter_file = "fake_drafter_exact.tflite";
    }
    ASSERT_OK_AND_ASSIGN(const auto resources,
                         FakeStatefulModelResources::Create(bundle));
    const ScopedEnvironmentVariable digest(kDigestVariable, "1");
    ToolRun stock;
    RunAsTheTool(*resources, with_drafter, stock);
    ASSERT_FALSE(HasFatalFailure());
    ToolRun fast;
    {
      const ScopedEnvironmentVariable variable(kMaskVariable, "1");
      RunAsTheTool(*resources, with_drafter, fast);
    }
    ASSERT_FALSE(HasFatalFailure());

    EXPECT_THAT(stock.mask_lines, IsEmpty());
    EXPECT_THAT(fast.mask_lines,
                ElementsAre(HasSubstr("is filled by the stock executor until"),
                            HasSubstr("the incremental fill of the mask input "
                                      "\"mask\" (BOOL, causal) is active")));
    // One digest for each of the three turns, over the whole mask of every
    // call among other inputs.
    ASSERT_THAT(stock.digest_lines, SizeIs(3));
    for (const std::string& line : stock.digest_lines) {
      EXPECT_THAT(line, HasSubstr(" mask="));
      EXPECT_THAT(line, Not(HasSubstr(" mask=-")));
    }
    EXPECT_EQ(fast.digest_lines, stock.digest_lines);
    EXPECT_EQ(fast.tokens, stock.tokens);
  }
}

TEST_F(FastPrefillMaskTest, TheVariableAloneRegistersTheExecutor) {
  // Without the fast embeddings, which are on unless their variable is 0.
  const ScopedEnvironmentVariable fast_embeddings_off(
      "LITERT_NVIDIA_FAST_EMBEDDINGS", "0");
  const SpeculativeBackendRequest request{.backend = Backend::CPU,
                                          .test_on_cpu = true};
  EXPECT_FALSE(UpdatePrefillHostBackendRegistration(request));
  EXPECT_FALSE(PrefillHostOptions::FromEnvironment().fast_prefill_mask);
  for (const char* value : {"", "0"}) {
    const ScopedEnvironmentVariable variable(kMaskVariable, value);
    EXPECT_FALSE(UpdatePrefillHostBackendRegistration(request));
    EXPECT_FALSE(PrefillHostOptions::FromEnvironment().fast_prefill_mask);
    EXPECT_FALSE(PrefillHostOptions::FromEnvironment().Any());
  }
  const ScopedEnvironmentVariable variable(kMaskVariable, "1");
  EXPECT_TRUE(PrefillHostOptions::FromEnvironment().fast_prefill_mask);
  EXPECT_TRUE(PrefillHostOptions::FromEnvironment().Any());
  ToolRun fast;
  RunAsTheTool(*resources_, /*with_drafter=*/false, fast);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_THAT(fast.mask_lines, SizeIs(2));
  EXPECT_THAT(fast.digest_lines, IsEmpty());
  EXPECT_EQ(fast.tokens.size(), 12);
}

}  // namespace
}  // namespace litert::lm::nvidia
