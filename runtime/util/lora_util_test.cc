// Copyright 2025 The ODML Authors.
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

#include "runtime/util/lora_util.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

void WriteFile(absl::string_view path, absl::string_view contents) {
  std::ofstream ofstr(std::string(path), std::ios::out);
  ofstr << contents;
}

void CheckContents(MemoryMappedFileWithAutoAlignment& file,
                   absl::string_view expected) {
  EXPECT_EQ(file.length(), expected.size());

  absl::string_view contents(static_cast<const char*>(file.data()),
                             file.length());
  EXPECT_EQ(contents, expected);
}

TEST(MemoryMappedFileWithAutoAlignment, SucceedsMapping) {
  auto path = std::filesystem::path(::testing::TempDir()) / "file.txt";
  WriteFile(path.string(), "foo bar");

  auto handle = ScopedFile::Open(path.string());
  ASSERT_OK(handle);

  auto file = MemoryMappedFileWithAutoAlignment::Create(handle->file());
  ASSERT_OK(file);
  CheckContents(**file, "foo bar");
}

TEST(MemoryMappedFileWithAutoAlignment, SucceedsMappingLengthAndOffset) {
  size_t alignment = MemoryMappedFile::GetOffsetAlignment();
  ASSERT_GT(alignment, 10);  // Ensure alignment is large enough for test

  auto path = std::filesystem::path(::testing::TempDir()) / "file.txt";
  std::string file_contents = "BEGIN_";
  file_contents += std::string(alignment - 10, 'A');
  file_contents += "ALIGN1_";  // "A" is at offset alignment - 4
  file_contents += std::string(alignment - 10, 'B');
  file_contents += "ALIGN2_";  // "A" is at offset 2 * alignment - 7
  file_contents += "END";
  WriteFile(path.string(), file_contents);

  ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(path.string()));

  // Case 1: offset = 0, size = 0 (whole file)
  {
    auto file = MemoryMappedFileWithAutoAlignment::Create(scoped_file.file());
    ASSERT_OK(file);
    CheckContents(**file, file_contents);
  }

  // Case 2: offset = alignment, size = 0 (from offset to end)
  {
    auto file = MemoryMappedFileWithAutoAlignment::Create(scoped_file.file(),
                                                          alignment);
    ASSERT_OK(file);
    CheckContents(**file, file_contents.substr(alignment));
  }

  // Case 3: offset = 0, size = 3
  {
    auto file =
        MemoryMappedFileWithAutoAlignment::Create(scoped_file.file(), 0, 3);
    ASSERT_OK(file);
    CheckContents(**file, "BEG");
  }

  // Case 4: offset = alignment - 2, size = 5
  {
    auto file = MemoryMappedFileWithAutoAlignment::Create(scoped_file.file(),
                                                          alignment - 2, 5);
    ASSERT_OK(file);
    CheckContents(**file, "IGN1_");  // file_contents.substr(alignment - 2, 5))
  }

  // Case 5: offset = alignment + 1, size = 3 (unaligned offset)
  {
    auto file = MemoryMappedFileWithAutoAlignment::Create(scoped_file.file(),
                                                          alignment + 1, 3);
    ASSERT_OK(file);
    CheckContents(**file, "1_B");
  }

  // Case 6: offset = alignment - 1, size = 0 (unaligned offset to end)
  {
    auto file = MemoryMappedFileWithAutoAlignment::Create(scoped_file.file(),
                                                          alignment - 1);
    ASSERT_OK(file);
    CheckContents(**file, file_contents.substr(alignment - 1));
  }

  // Case 7: offset = 1, size = 5 (unaligned offset)
  {
    auto file =
        MemoryMappedFileWithAutoAlignment::Create(scoped_file.file(), 1, 5);
    ASSERT_OK(file);
    CheckContents(**file, "EGIN_");
  }

  // Case 8: offset = 2 * alignment - 10, size = 6
  {
    auto file = MemoryMappedFileWithAutoAlignment::Create(
        scoped_file.file(), 2 * alignment - 10, 6);
    ASSERT_OK(file);
    CheckContents(**file, "BBBALI");
  }
}

TEST(MemoryMappedFileWithAutoAlignment,
     FailsMappingFromTheEndOfTheFileOrPastIt) {
  const size_t alignment = MemoryMappedFile::GetOffsetAlignment();
  auto path = std::filesystem::path(::testing::TempDir()) / "past_end.txt";
  // The file ends 100 bytes after an aligned offset.
  const size_t file_size = alignment + 100;
  WriteFile(path.string(), std::string(file_size, 'A'));

  ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(path.string()));

  // The end of the file, and an offset past it that is before the next aligned
  // offset.
  for (const uint64_t offset : {file_size, file_size + 50}) {
    SCOPED_TRACE(offset);
    auto file =
        MemoryMappedFileWithAutoAlignment::Create(scoped_file.file(), offset);
    EXPECT_FALSE(file.ok());
    EXPECT_THAT(file.status().message(),
                ::testing::HasSubstr("is not before the end"));
  }

  // The end of a file that ends at an aligned offset.
  auto aligned_path =
      std::filesystem::path(::testing::TempDir()) / "aligned_end.txt";
  WriteFile(aligned_path.string(), std::string(alignment, 'A'));
  ASSERT_OK_AND_ASSIGN(auto aligned_file,
                       ScopedFile::Open(aligned_path.string()));
  EXPECT_FALSE(
      MemoryMappedFileWithAutoAlignment::Create(aligned_file.file(), alignment)
          .ok());
}

TEST(MemoryMappedFileWithAutoAlignment, FailsMappingASizeThatWrapsAround) {
  const size_t alignment = MemoryMappedFile::GetOffsetAlignment();
  auto path = std::filesystem::path(::testing::TempDir()) / "wrap_around.txt";
  // The file ends 100 bytes after an aligned offset.
  const size_t file_size = alignment + 100;
  WriteFile(path.string(), std::string(file_size, 'A'));

  ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(path.string()));
  const uint64_t max_size = std::numeric_limits<uint64_t>::max();

  // Rounded up to the alignment, the size wraps around to 0, which maps the
  // whole file.
  {
    auto file = MemoryMappedFileWithAutoAlignment::Create(scoped_file.file(), 0,
                                                          max_size);
    EXPECT_FALSE(file.ok());
    EXPECT_THAT(file.status().message(),
                ::testing::HasSubstr("goes past the end"));
  }

  // The end of the range wraps around to 40, which maps the first aligned
  // block of the file.
  {
    auto file = MemoryMappedFileWithAutoAlignment::Create(scoped_file.file(),
                                                          50, max_size - 9);
    EXPECT_FALSE(file.ok());
    EXPECT_THAT(file.status().message(),
                ::testing::HasSubstr("goes past the end"));
  }

  // The offset is past the end of the file, and the end of the range wraps
  // around to the aligned offset below it, which maps the last 100 bytes.
  {
    auto file = MemoryMappedFileWithAutoAlignment::Create(
        scoped_file.file(), file_size + 50, max_size - 149);
    EXPECT_FALSE(file.ok());
    EXPECT_THAT(file.status().message(),
                ::testing::HasSubstr("is not before the end"));
  }
}

TEST(MemoryMappedFileWithAutoAlignment, FailsMappingNonExistentFile) {
  auto path = std::filesystem::path(::testing::TempDir()) / "bad.txt";
  auto handle = ScopedFile::Open(path.string());
  EXPECT_FALSE(handle.ok());
}

// Test fixture for IsLoRAInputName tests.
class IsLoRAInputNameTest : public ::testing::Test {};

TEST_F(IsLoRAInputNameTest, MatchesValidPattern1) {
  // Test various valid combinations for the first pattern.
  EXPECT_TRUE(IsLoRAInputName("query_w_prime_left_0"));
  EXPECT_TRUE(IsLoRAInputName("key_w_prime_right_34"));
  EXPECT_TRUE(IsLoRAInputName("value_w_prime_left_9"));
  EXPECT_TRUE(IsLoRAInputName("post_w_prime_right_123"));
}

TEST_F(IsLoRAInputNameTest, MatchesValidPattern2) {
  // Test various valid combinations for the second pattern.
  EXPECT_TRUE(IsLoRAInputName("lora_atten_q_a_prime_weight_0"));
  EXPECT_TRUE(IsLoRAInputName("lora_atten_k_b_prime_weight_34"));
  EXPECT_TRUE(IsLoRAInputName("lora_atten_v_a_prime_weight_9"));
  EXPECT_TRUE(IsLoRAInputName("lora_atten_o_b_prime_weight_123"));
}

TEST_F(IsLoRAInputNameTest, MatchesGpuPattern) {
  EXPECT_TRUE(IsLoRAInputName("transformer.layer_0.attn.q.w_prime_left"));
  EXPECT_TRUE(IsLoRAInputName("transformer.layer_10.attn.k.w_prime_right"));
  EXPECT_TRUE(IsLoRAInputName(
      "transformer.layer_34.attn.attn_vec_einsum.w_prime_left"));
}

TEST_F(IsLoRAInputNameTest, RejectsIncorrectComponentCount) {
  // Too few parts.
  EXPECT_FALSE(IsLoRAInputName("query_w_prime_left"));
  EXPECT_FALSE(IsLoRAInputName("lora_atten_q_a_prime_weight"));
  // Too many parts.
  EXPECT_FALSE(IsLoRAInputName("query_w_prime_left_0_extra"));
  EXPECT_FALSE(IsLoRAInputName("lora_atten_q_a_prime_weight_0_extra"));
}

TEST_F(IsLoRAInputNameTest, RejectsInvalidPrefixOrKeywords) {
  // Pattern 1 with incorrect keywords.
  EXPECT_FALSE(IsLoRAInputName("badprefix_w_prime_left_0"));
  EXPECT_FALSE(IsLoRAInputName("query_x_prime_left_0"));
  EXPECT_FALSE(IsLoRAInputName("query_w_bad_left_0"));
  EXPECT_FALSE(IsLoRAInputName("query_w_prime_badside_0"));

  // Pattern 2 with incorrect keywords.
  EXPECT_FALSE(IsLoRAInputName("bad_atten_q_a_prime_weight_0"));
  EXPECT_FALSE(IsLoRAInputName("lora_bad_q_a_prime_weight_0"));
  EXPECT_FALSE(IsLoRAInputName("lora_atten_x_a_prime_weight_0"));
  EXPECT_FALSE(IsLoRAInputName("lora_atten_q_x_prime_weight_0"));
  EXPECT_FALSE(IsLoRAInputName("lora_atten_q_a_bad_weight_0"));
  EXPECT_FALSE(IsLoRAInputName("lora_atten_q_a_prime_bad_0"));
}

TEST_F(IsLoRAInputNameTest, RejectsNonNumericLayerNumber) {
  EXPECT_FALSE(IsLoRAInputName("query_w_prime_left_ten"));
  EXPECT_FALSE(IsLoRAInputName("lora_atten_q_a_prime_weight_one"));
  EXPECT_FALSE(IsLoRAInputName("key_w_prime_right_"));
  EXPECT_FALSE(IsLoRAInputName("key_w_prime_right_1a"));
}

TEST_F(IsLoRAInputNameTest, RejectsPartialOrIncompleteMatches) {
  // Looks like the start of a pattern but isn't a full match.
  EXPECT_FALSE(IsLoRAInputName("query_w_prime_left_0_but_theres_more"));
  EXPECT_FALSE(IsLoRAInputName("not_the_start_query_w_prime_left_0"));
}

TEST_F(IsLoRAInputNameTest, MatchesAudioEncoderPattern) {
  // The audio encoder names its LoRA inputs without "_" before the layer.
  EXPECT_TRUE(IsLoRAInputName("query_w_prime_left0"));
  EXPECT_TRUE(IsLoRAInputName("key_w_prime_right11"));
  EXPECT_TRUE(IsLoRAInputName("value_w_prime_left5"));
  EXPECT_TRUE(IsLoRAInputName("post_w_prime_right23"));
  EXPECT_FALSE(IsLoRAInputName("query_w_prime_left__0"));
  EXPECT_FALSE(IsLoRAInputName("lora_atten_q_a_prime_weight0"));
}

TEST_F(IsLoRAInputNameTest, RejectsEmptyAndMalformedStrings) {
  EXPECT_FALSE(IsLoRAInputName(""));
  EXPECT_FALSE(IsLoRAInputName("____"));
  EXPECT_FALSE(IsLoRAInputName("just_a_string"));
}

TEST(IsLoRABufferInputNameTest, MatchesLoRAWeightInputs) {
  EXPECT_TRUE(IsLoRABufferInputName("query_w_prime_left_0"));
  EXPECT_TRUE(IsLoRABufferInputName("lora_atten_o_b_prime_weight_12"));
  EXPECT_TRUE(IsLoRABufferInputName("value_w_prime_right3"));
  EXPECT_TRUE(IsLoRABufferInputName("transformer.layer_0.attn.q.w_prime_left"));
}

TEST(IsLoRABufferInputNameTest, MatchesLoRAParamTensor) {
  EXPECT_TRUE(IsLoRABufferInputName("lora_param_tensor"));
}

TEST(IsLoRABufferInputNameTest, RejectsOtherModelInputs) {
  EXPECT_FALSE(IsLoRABufferInputName("src_inputs"));
  EXPECT_FALSE(IsLoRABufferInputName("mask"));
  EXPECT_FALSE(IsLoRABufferInputName("prev_mask"));
  EXPECT_FALSE(IsLoRABufferInputName("lora_param_tensor_0"));
  EXPECT_FALSE(IsLoRABufferInputName(""));
}

TEST(LoRAParamTensorTest, ComputesLargestNonRankExtentAcross2DAnd3DShapes) {
  // Rank 32 is the only shared dimension across {32, 4, 16} and {48, 32};
  // largest non-rank extent is max(4 * 16, 48) = 64.
  const std::vector<std::vector<int32_t>> lora_dims = {
      {32, 4, 16},
      {48, 32},
  };
  ASSERT_OK_AND_ASSIGN(int32_t end, ComputeLoRAParamTensorEnd(lora_dims));
  EXPECT_EQ(end, 64);

  std::vector<int32_t> params(7, -1);
  ASSERT_OK(FillLoRAParamTensorValues(lora_dims, absl::MakeSpan(params)));
  EXPECT_THAT(params, ::testing::ElementsAre(0, 64, 64, 64, 64, 64, 64));
}

TEST(LoRAParamTensorTest, IgnoresSingletonBatchDimensionsWhenFindingRank) {
  // Both inputs have singleton 1 dimensions and rank 32; rank must resolve to
  // 32 rather than 1, giving max(1536, 8 * 256) = 2048.
  const std::vector<std::vector<int32_t>> lora_dims = {
      {1, 32, 1, 1536},
      {1, 8, 256, 32},
  };
  ASSERT_OK_AND_ASSIGN(int32_t end, ComputeLoRAParamTensorEnd(lora_dims));
  EXPECT_EQ(end, 2048);
}

TEST(LoRAParamTensorTest, FailsOnInvalidInputs) {
  EXPECT_FALSE(ComputeLoRAParamTensorEnd({}).ok());
  const std::vector<std::vector<int32_t>> unshared_rank = {{32, 64}, {16, 48}};
  EXPECT_FALSE(ComputeLoRAParamTensorEnd(unshared_rank).ok());

  const std::vector<std::vector<int32_t>> valid_dims = {{32, 64}};
  std::vector<int32_t> too_short_params(1, 0);
  EXPECT_FALSE(
      FillLoRAParamTensorValues(valid_dims, absl::MakeSpan(too_short_params))
          .ok());
}

std::string GetChecksumFakeLmLoraPath() {
  auto path = std::filesystem::path(::testing::SrcDir()) /
              "litert_lm/runtime/testdata/checksum_fake_lm_lora.tflite";
  return path.string();
}

TEST(LoRAParamTensorTest, PopulatesBufferFromCompiledModelSignature) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
  options.SetHardwareAccelerators(litert::HwAccelerators::kCpu);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      litert::CompiledModel::Create(env, GetChecksumFakeLmLoraPath(), options));

  for (absl::string_view signature : {"prefill_8", "decode"}) {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto param_buffer,
        compiled_model.CreateInputBuffer(signature, kLoRAParamTensorName));
    ASSERT_OK(PopulateLoRAParamTensor(compiled_model, signature, param_buffer));

    LITERT_ASSERT_OK_AND_ASSIGN(
        auto lock_and_ptr,
        litert::TensorBufferScopedLock::Create<const int32_t>(
            param_buffer, litert::TensorBuffer::LockMode::kRead));
    EXPECT_THAT(
        absl::MakeConstSpan(lock_and_ptr.second, 7),
        ::testing::ElementsAre(0, 64, 64, 64, 64, 64, 64))
        << "signature: " << signature;
  }
}

TEST(LoRAParamTensorTest, InitLoRAParamTensorIfPresentHandlesPresentAndAbsent) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
  options.SetHardwareAccelerators(litert::HwAccelerators::kCpu);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      litert::CompiledModel::Create(env, GetChecksumFakeLmLoraPath(), options));

  absl::flat_hash_map<absl::string_view, litert::TensorBuffer> buffers_map;
  // No-op when `lora_param_tensor` is absent from the map.
  ASSERT_OK(
      InitLoRAParamTensorIfPresent(compiled_model, "decode", buffers_map));
  EXPECT_TRUE(buffers_map.empty());

  // Populates `lora_param_tensor` in-place when present in the map.
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto param_buffer,
      compiled_model.CreateInputBuffer("decode", kLoRAParamTensorName));
  LITERT_ASSERT_OK(param_buffer.Clear());
  buffers_map.insert_or_assign(kLoRAParamTensorName, std::move(param_buffer));

  ASSERT_OK(
      InitLoRAParamTensorIfPresent(compiled_model, "decode", buffers_map));
  auto it = buffers_map.find(kLoRAParamTensorName);
  ASSERT_NE(it, buffers_map.end());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto lock_and_ptr,
      litert::TensorBufferScopedLock::Create<const int32_t>(
          it->second, litert::TensorBuffer::LockMode::kRead));
  EXPECT_THAT(absl::MakeConstSpan(lock_and_ptr.second, 7),
              ::testing::ElementsAre(0, 64, 64, 64, 64, 64, 64));
}

}  // namespace
}  // namespace litert::lm
