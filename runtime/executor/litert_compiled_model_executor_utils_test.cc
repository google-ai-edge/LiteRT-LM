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

#include "runtime/executor/litert_compiled_model_executor_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <functional>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#if defined(LITERT_LM_APPLE_COREAI_ENABLED)
#include <system_error>  // NOLINT
#endif                   // defined(LITERT_LM_APPLE_COREAI_ENABLED)
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#if defined(LITERT_LM_APPLE_COREAI_ENABLED)
#include "absl/flags/flag.h"  // from @com_google_absl
#endif  // defined(LITERT_LM_APPLE_COREAI_ENABLED)
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/vector.h"  // from @flatbuffers
#include "litert/c/litert_common.h"  // from @litert
#include "litert/c/options/litert_gpu_options.h"  // from @litert
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#if defined(LITERT_LM_APPLE_COREAI_ENABLED)
#include "litert/cc/options/litert_apple_coreai_options.h"  // from @litert
#include "litert/tools/flags/vendors/apple_coreai_flags.h"  // from @litert
#endif  // defined(LITERT_LM_APPLE_COREAI_ENABLED)
#include "litert/cc/options/litert_cpu_options.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#if !defined(LITERT_DISABLE_NPU)
#include "litert/cc/options/litert_google_tensor_options.h"  // from @litert
#include "litert/cc/options/litert_mediatek_options.h"  // from @litert
#include "litert/cc/options/litert_qualcomm_options.h"  // from @litert
#endif  // !defined(LITERT_DISABLE_NPU)
#include "litert/core/model/model.h"  // from @litert
#include "litert/core/util/flatbuffer_tools.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/file_util.h"
#include "runtime/util/litert_lm_loader.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/status_macros.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "tensorflow/compiler/mlir/lite/allocation.h"  // from @org_tensorflow
#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"  // from @org_tensorflow
#include "tflite/types/half.h"  // from @litert

#if defined(_WIN32)
#include <windows.h>
#endif

namespace litert::lm {
namespace {

using ::testing::_;  // NOLINT: Required by ASSERT_OK_AND_ASSIGN().
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Pair;
using ::testing::TestParamInfo;
using ::testing::TestWithParam;
using ::testing::Values;
using ::testing::status::StatusIs;

constexpr uint64_t kLiteRtLmPrefixSize = 32;
constexpr uint64_t kLiteRtLmSectionAlignment = 16 * 1024;

uint64_t AlignLiteRtLmSection(uint64_t offset) {
  return ((offset + kLiteRtLmSectionAlignment - 1) /
          kLiteRtLmSectionAlignment) *
         kLiteRtLmSectionAlignment;
}

void BuildAotTestHeader(flatbuffers::FlatBufferBuilder& builder,
                        uint64_t prefill_begin, uint64_t prefill_end,
                        uint64_t aux_begin, uint64_t aux_end) {
  builder.Clear();
  auto prefill_model_type = schema::CreateKeyValuePair(
      builder, "model_type",
      proto::LlmMetadata::TfLiteModelType_Name(
          proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  auto prefill_items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{
          prefill_model_type});
  auto prefill_section = schema::CreateSectionObject(
      builder, prefill_items, prefill_begin, prefill_end,
      schema::AnySectionDataType_TFLiteModel);

  auto aux_model_type =
      schema::CreateKeyValuePair(builder, "model_type",
                                 proto::LlmMetadata::TfLiteModelType_Name(
                                     proto::LlmMetadata::TF_LITE_AUX));
  auto aux_items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{aux_model_type});
  auto aux_section =
      schema::CreateSectionObject(builder, aux_items, aux_begin, aux_end,
                                  schema::AnySectionDataType_TFLiteModel);

  auto sections = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::SectionObject>>{prefill_section,
                                                              aux_section});
  auto section_metadata = schema::CreateSectionMetadata(builder, sections);
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);
  builder.Finish(metadata);
}

void WriteAotTestModel(const std::filesystem::path& path,
                       litert::BufferRef<uint8_t> model_buffer) {
  flatbuffers::FlatBufferBuilder builder;
  BuildAotTestHeader(builder, 0, 0, 0, 0);
  const uint64_t prefill_begin =
      AlignLiteRtLmSection(kLiteRtLmPrefixSize + builder.GetSize());
  const uint64_t prefill_end = prefill_begin + model_buffer.Size();
  const uint64_t aux_begin = AlignLiteRtLmSection(prefill_end);
  const uint64_t aux_end = aux_begin + model_buffer.Size();
  BuildAotTestHeader(builder, prefill_begin, prefill_end, aux_begin, aux_end);

  std::ofstream file(path, std::ios::binary);
  ASSERT_TRUE(file.good());
  file.write("LITERTLM", 8);
  const uint32_t major_version = 1;
  const uint32_t minor_version = 0;
  const uint32_t patch_version = 0;
  const uint32_t padding = 0;
  file.write(reinterpret_cast<const char*>(&major_version), 4);
  file.write(reinterpret_cast<const char*>(&minor_version), 4);
  file.write(reinterpret_cast<const char*>(&patch_version), 4);
  file.write(reinterpret_cast<const char*>(&padding), 4);
  const uint64_t header_end = kLiteRtLmPrefixSize + builder.GetSize();
  file.write(reinterpret_cast<const char*>(&header_end), 8);
  file.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),
             builder.GetSize());
  file.write(std::string(prefill_begin - header_end, '\0').data(),
             prefill_begin - header_end);
  file.write(reinterpret_cast<const char*>(model_buffer.Data()),
             model_buffer.Size());
  file.write(std::string(aux_begin - prefill_end, '\0').data(),
             aux_begin - prefill_end);
  file.write(reinterpret_cast<const char*>(model_buffer.Data()),
             model_buffer.Size());
  ASSERT_TRUE(file.good());
}

bool IsFileBacked(const ::litert::Model& model) {
  const auto& flatbuffer =
      ::litert::internal::GetTflFlatbuffer(*model.Get()).FlatbufferModel();
  const auto* allocation = flatbuffer.allocation();
  return allocation != nullptr &&
         allocation->type() == tflite::Allocation::Type::kMMap;
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetModelSignaturesFromInputOutputNames_Gemma2JAX) {
  std::vector<absl::string_view> input_names = {"token_ids", "positions",
                                                "attn_mask"};
  std::vector<absl::string_view> output_names = {"logits"};
  ASSERT_OK_AND_ASSIGN(auto signatures, GetModelSignaturesFromInputOutputNames(
                                            input_names, output_names));
  EXPECT_EQ(signatures.input_tokens, "token_ids");
  EXPECT_EQ(signatures.input_positions, "positions");
  EXPECT_EQ(signatures.input_attn_mask, "attn_mask");
  EXPECT_EQ(signatures.output_logits, "logits");
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetModelSignaturesFromInputOutputNames_PyTorch) {
  std::vector<absl::string_view> input_names = {"tokens", "input_pos", "mask"};
  std::vector<absl::string_view> output_names = {"logits"};
  ASSERT_OK_AND_ASSIGN(auto signatures, GetModelSignaturesFromInputOutputNames(
                                            input_names, output_names));
  EXPECT_EQ(signatures.input_tokens, "tokens");
  EXPECT_EQ(signatures.input_positions, "input_pos");
  EXPECT_EQ(signatures.input_attn_mask, "mask");
  EXPECT_EQ(signatures.output_logits, "logits");
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetModelSignaturesFromInputOutputNames_PyTorchCpuOnly) {
  std::vector<absl::string_view> input_names = {"tokens", "input_pos"};
  std::vector<absl::string_view> output_names = {"logits"};
  ASSERT_OK_AND_ASSIGN(auto signatures, GetModelSignaturesFromInputOutputNames(
                                            input_names, output_names));
  EXPECT_EQ(signatures.input_tokens, "tokens");
  EXPECT_EQ(signatures.input_positions, "input_pos");
  EXPECT_FALSE(signatures.input_attn_mask.has_value());
  EXPECT_EQ(signatures.output_logits, "logits");
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetModelSignaturesFromInputOutputNames_Gemini) {
  std::vector<absl::string_view> input_names = {"token_ids", "positions",
                                                "attn_mask"};
  std::vector<absl::string_view> output_names = {"logits"};
  ASSERT_OK_AND_ASSIGN(auto signatures, GetModelSignaturesFromInputOutputNames(
                                            input_names, output_names));
  EXPECT_EQ(signatures.input_tokens, "token_ids");
  EXPECT_EQ(signatures.input_positions, "positions");
  EXPECT_EQ(signatures.input_attn_mask, "attn_mask");
  EXPECT_EQ(signatures.output_logits, "logits");
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetModelSignaturesFromInputOutputNames_ExternalEmbeddingModel) {
  std::vector<absl::string_view> input_names = {
      "input_pos", "mask", "embeddings", "per_layer_embeddings"};
  std::vector<absl::string_view> output_names = {"logits"};
  ASSERT_OK_AND_ASSIGN(auto signatures, GetModelSignaturesFromInputOutputNames(
                                            input_names, output_names));
  EXPECT_TRUE(signatures.input_tokens.empty());
  EXPECT_EQ(signatures.input_positions, "input_pos");
  EXPECT_EQ(signatures.input_attn_mask, "mask");
  EXPECT_EQ(signatures.input_embeddings, "embeddings");
  EXPECT_EQ(signatures.input_per_layer_embeddings, "per_layer_embeddings");
  EXPECT_EQ(signatures.output_logits, "logits");
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetModelSignaturesFromInputOutputNames_ExternalEmbeddingModelWithoutPle) {
  std::vector<absl::string_view> input_names = {"input_pos", "mask",
                                                "embeddings"};
  std::vector<absl::string_view> output_names = {"logits"};
  ASSERT_OK_AND_ASSIGN(auto signatures, GetModelSignaturesFromInputOutputNames(
                                            input_names, output_names));
  EXPECT_TRUE(signatures.input_tokens.empty());
  EXPECT_EQ(signatures.input_positions, "input_pos");
  EXPECT_EQ(signatures.input_attn_mask, "mask");
  EXPECT_EQ(signatures.input_embeddings, "embeddings");
  EXPECT_FALSE(signatures.input_per_layer_embeddings.has_value());
  EXPECT_FALSE(signatures.input_mrope_positions.has_value());
  EXPECT_EQ(signatures.output_logits, "logits");
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetModelSignaturesFromInputOutputNames_MropePos) {
  std::vector<absl::string_view> input_names = {
      "input_pos", "mrope_pos", "mask", "embeddings", "per_layer_embeddings"};
  std::vector<absl::string_view> output_names = {"logits"};
  ASSERT_OK_AND_ASSIGN(auto signatures, GetModelSignaturesFromInputOutputNames(
                                            input_names, output_names));
  EXPECT_EQ(signatures.input_positions, "input_pos");
  EXPECT_EQ(signatures.input_mrope_positions, "mrope_pos");
  EXPECT_EQ(signatures.input_embeddings, "embeddings");
  EXPECT_EQ(signatures.input_per_layer_embeddings, "per_layer_embeddings");
  EXPECT_EQ(signatures.output_logits, "logits");
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, ComputeMropePositions_TextOnly) {
  const std::vector<int> tokens = {10, 20, 30, 40};
  const MropePositionResult res = ComputeMropePositions(
      tokens, /*vision_grid_sizes=*/{}, /*start_physical_step=*/0,
      /*start_rope_pos=*/0);
  EXPECT_THAT(res.positions,
              ElementsAre(MropePosition{0, 0, 0}, MropePosition{1, 1, 1},
                          MropePosition{2, 2, 2}, MropePosition{3, 3, 3}));
  EXPECT_THAT(res.deltas_after_step, ElementsAre(0, 0, 0, 0));
  EXPECT_EQ(res.next_rope_pos, 4);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     ComputeMropePositions_SingleImageMatchesHF) {
  constexpr int kVis = ExecutorVisionData::kSpecialToken;
  // 3 text + 1 image (merged 2x3 = 6 tokens) + 4 text = 13 tokens.
  const std::vector<int> tokens = {1,    2,    3,    kVis, kVis, kVis, kVis,
                                   kVis, kVis, 4,    5,    6,    7};
  const std::vector<VisionGridSize> grids = {{.height = 2, .width = 3}};
  const MropePositionResult res =
      ComputeMropePositions(tokens, grids, /*start_physical_step=*/0,
                            /*start_rope_pos=*/0);
  EXPECT_THAT(
      res.positions,
      ElementsAre(MropePosition{0, 0, 0}, MropePosition{1, 1, 1},
                  MropePosition{2, 2, 2}, MropePosition{3, 3, 3},
                  MropePosition{3, 3, 4}, MropePosition{3, 3, 5},
                  MropePosition{3, 4, 3}, MropePosition{3, 4, 4},
                  MropePosition{3, 4, 5}, MropePosition{6, 6, 6},
                  MropePosition{7, 7, 7}, MropePosition{8, 8, 8},
                  MropePosition{9, 9, 9}));
  // HF get_rope_index: llm_positions.max() + 1 - 13 = 10 - 13 = -3.
  EXPECT_EQ(res.next_rope_pos, 10);
  EXPECT_EQ(res.deltas_after_step.back(), -3);
  // Before the image (step 2), delta is 0; at end of image (step 8), delta=-3.
  EXPECT_EQ(res.deltas_after_step[2], 0);
  EXPECT_EQ(res.deltas_after_step[8], -3);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     ComputeMropePositions_MultiImageAndVideoFramePairs) {
  constexpr int kVis = ExecutorVisionData::kSpecialToken;
  // 2 text + Img1(2x3=6) + 2 text + VideoFrame0(2x2=4) + 1 text
  // + VideoFrame1(2x2=4) + 3 text = 22 tokens.
  const std::vector<int> tokens = {
      1,    2,                                   // text (0..1)
      kVis, kVis, kVis, kVis, kVis, kVis,        // img1 2x3 (2..7)
      3,    4,                                   // text (8..9)
      kVis, kVis, kVis, kVis,                    // video frame 0 2x2 (10..13)
      5,                                         // text (14)
      kVis, kVis, kVis, kVis,                    // video frame 1 2x2 (15..18)
      6,    7,    8,                             // text (19..21)
  };
  const std::vector<VisionGridSize> grids = {
      {.height = 2, .width = 3},
      {.height = 2, .width = 2},
      {.height = 2, .width = 2},
  };
  const MropePositionResult res =
      ComputeMropePositions(tokens, grids, /*start_physical_step=*/0,
                            /*start_rope_pos=*/0);
  // Img1: -3, Frame0: -2, Frame1: -2 => total delta = -7; next_rope_pos = 15.
  EXPECT_EQ(res.next_rope_pos, 15);
  EXPECT_EQ(res.deltas_after_step.back(), -7);
  // Check frame 0 starts at rope pos 2 + 3 + 2 = 7.
  EXPECT_EQ(res.positions[10], (MropePosition{7, 7, 7}));
  EXPECT_EQ(res.positions[13], (MropePosition{7, 8, 8}));
  // Separator text at 14 gets rope pos 9; frame 1 starts at 10.
  EXPECT_EQ(res.positions[14], (MropePosition{9, 9, 9}));
  EXPECT_EQ(res.positions[15], (MropePosition{10, 10, 10}));
  EXPECT_EQ(res.positions[18], (MropePosition{10, 11, 11}));
  // Trailing text starts at 12.
  EXPECT_EQ(res.positions[19], (MropePosition{12, 12, 12}));
  EXPECT_EQ(res.positions[21], (MropePosition{14, 14, 14}));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     ComputeMropePositions_MultiTurnContinuation) {
  constexpr int kVis = ExecutorVisionData::kSpecialToken;
  // Turn 1: 1 text + 2x2 image + 1 text = 6 tokens -> delta = -2.
  const MropePositionResult turn1 = ComputeMropePositions(
      {1, kVis, kVis, kVis, kVis, 2}, {{.height = 2, .width = 2}},
      /*start_physical_step=*/0, /*start_rope_pos=*/0);
  EXPECT_EQ(turn1.next_rope_pos, 4);
  EXPECT_EQ(turn1.deltas_after_step.back(), -2);

  // Suppose 2 decode tokens ran at physical steps 6 and 7 (rope pos 4 and 5).
  // Turn 2 starts at physical step 8, rope pos 8 + (-2) = 6.
  const MropePositionResult turn2 = ComputeMropePositions(
      {10, kVis, kVis, kVis, kVis, 11}, {{.height = 2, .width = 2}},
      /*start_physical_step=*/8, /*start_rope_pos=*/6);
  EXPECT_THAT(turn2.positions,
              ElementsAre(MropePosition{6, 6, 6}, MropePosition{7, 7, 7},
                          MropePosition{7, 7, 8}, MropePosition{7, 8, 7},
                          MropePosition{7, 8, 8}, MropePosition{9, 9, 9}));
  EXPECT_EQ(turn2.next_rope_pos, 10);
  // Total physical steps = 14, next_rope_pos = 10 => cumulative delta = -4.
  EXPECT_EQ(turn2.deltas_after_step.back(), -4);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     ComputeMropePositions_SentinelOrMismatchedGridDoesNotShiftLaterRuns) {
  constexpr int kVis = ExecutorVisionData::kSpecialToken;
  // Run 1: 2 vision tokens with sentinel {0, 0}; separator text; Run 2: 2x2
  // image (4 vision tokens).
  const std::vector<int> tokens = {kVis, kVis, 10, kVis, kVis, kVis, kVis};
  const std::vector<VisionGridSize> grids = {
      {.height = 0, .width = 0},
      {.height = 2, .width = 2},
  };
  const MropePositionResult res =
      ComputeMropePositions(tokens, grids, /*start_physical_step=*/0,
                            /*start_rope_pos=*/0);
  EXPECT_THAT(res.positions,
              ElementsAre(MropePosition{0, 0, 0}, MropePosition{1, 1, 1},
                          MropePosition{2, 2, 2}, MropePosition{3, 3, 3},
                          MropePosition{3, 3, 4}, MropePosition{3, 4, 3},
                          MropePosition{3, 4, 4}));
  EXPECT_EQ(res.next_rope_pos, 5);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetModelSignaturesFromInputOutputNames_Unsupported) {
  std::vector<absl::string_view> input_names = {"unknown_input"};
  std::vector<absl::string_view> output_names = {"logits"};
  EXPECT_THAT(GetModelSignaturesFromInputOutputNames(input_names, output_names),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, GetKVCacheRootNames_KvCache) {
  std::vector<absl::string_view> input_names = {"kv_cache_k_0", "kv_cache_v_0"};
  std::vector<absl::string_view> output_names = {};
  std::string k_root_name;
  std::string v_root_name;
  ASSERT_OK(
      GetKVCacheRootNames(input_names, output_names, k_root_name, v_root_name));
  EXPECT_EQ(k_root_name, "kv_cache_k_");
  EXPECT_EQ(v_root_name, "kv_cache_v_");
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, GetKVCacheRootNames_KCache) {
  std::vector<absl::string_view> input_names = {"k_cache_0", "v_cache_0"};
  std::vector<absl::string_view> output_names = {};
  std::string k_root_name;
  std::string v_root_name;
  ASSERT_OK(
      GetKVCacheRootNames(input_names, output_names, k_root_name, v_root_name));
  EXPECT_EQ(k_root_name, "k_cache_");
  EXPECT_EQ(v_root_name, "v_cache_");
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetKVCacheRootNames_KCacheOutput) {
  std::vector<absl::string_view> input_names = {};
  std::vector<absl::string_view> output_names = {"k_cache_0", "v_cache_0"};
  std::string k_root_name;
  std::string v_root_name;
  ASSERT_OK(
      GetKVCacheRootNames(input_names, output_names, k_root_name, v_root_name));
  EXPECT_EQ(k_root_name, "k_cache_");
  EXPECT_EQ(v_root_name, "v_cache_");
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, GetKVCacheRootNames_NotFound) {
  std::vector<absl::string_view> input_names = {"other_input"};
  std::vector<absl::string_view> output_names = {};
  std::string k_root_name;
  std::string v_root_name;
  EXPECT_THAT(
      GetKVCacheRootNames(input_names, output_names, k_root_name, v_root_name),
      StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, GetKVCacheRootNames_KvCacheC) {
  std::vector<absl::string_view> input_names = {"kv_cache_c_0"};
  std::vector<absl::string_view> output_names = {};
  std::string k_root_name;
  std::string v_root_name;
  ASSERT_OK(
      GetKVCacheRootNames(input_names, output_names, k_root_name, v_root_name));
  EXPECT_EQ(k_root_name, "kv_cache_c_");
  EXPECT_EQ(v_root_name, "kv_cache_c_");
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, IsLinearAttentionStateName) {
  EXPECT_TRUE(IsLinearAttentionStateName("kv_cache_c_0"));
  EXPECT_TRUE(IsLinearAttentionStateName("kv_cache_r_12"));
  EXPECT_FALSE(IsLinearAttentionStateName("kv_cache_k_0"));
  EXPECT_FALSE(IsLinearAttentionStateName("kv_cache_v_0"));
  EXPECT_FALSE(IsLinearAttentionStateName("k_cache_0"));
  EXPECT_FALSE(IsLinearAttentionStateName("input_pos"));
  EXPECT_FALSE(IsLinearAttentionStateName(""));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetKVCacheRootNames_HybridConvAndKVCache) {
  // Hybrid models like LFM start with conv cache (kv_cache_c_0) followed by
  // attention layers (kv_cache_k_2, kv_cache_v_2). Standard KV cache names
  // should take precedence.
  std::vector<absl::string_view> input_names = {"kv_cache_c_0", "kv_cache_c_1",
                                                "kv_cache_k_2", "kv_cache_v_2"};
  std::vector<absl::string_view> output_names = {};
  std::string k_root_name;
  std::string v_root_name;
  ASSERT_OK(
      GetKVCacheRootNames(input_names, output_names, k_root_name, v_root_name));
  EXPECT_EQ(k_root_name, "kv_cache_k_");
  EXPECT_EQ(v_root_name, "kv_cache_v_");
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillSingleBufferCacheParamTensor) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  auto layout = ::litert::Layout(::litert::Dimensions({12}));
  RankedTensorType ranked_tensor_type(ElementType::Int32, std::move(layout));
  auto param_tensor =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(int) * 12);
  ASSERT_TRUE(param_tensor);

  ASSERT_OK(FillSingleBufferCacheParamTensor(*param_tensor, /*start_index=*/5,
                                             /*update_length=*/10));
  auto lock = litert::TensorBufferScopedLock::Create(
      *param_tensor, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  int* param_ptr = static_cast<int*>(lock->second);
  EXPECT_EQ(param_ptr[0], 5);
  EXPECT_EQ(param_ptr[1], 15);
  EXPECT_EQ(param_ptr[2], 15);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_ExactMultiples) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {1024, "prefill_1024"}, {512, "prefill_512"}, {128, "prefill_128"}};
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(prefill_runner_set, 2048));
  EXPECT_THAT(work_groups, ElementsAre(Pair("prefill_1024", 1024),
                                       Pair("prefill_1024", 1024)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_MixedRunners) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {1024, "prefill_1024"}, {512, "prefill_512"}, {128, "prefill_128"}};
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(prefill_runner_set, 1536));
  EXPECT_THAT(work_groups, ElementsAre(Pair("prefill_1024", 1024),
                                       Pair("prefill_512", 512)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_RemainderWithSmallerRunner) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {1024, "prefill_1024"}, {512, "prefill_512"}, {128, "prefill_128"}};
  // 1100 = 1024 + 76. The smallest runner >= 76 is prefill_128.
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(prefill_runner_set, 1100));
  EXPECT_THAT(work_groups,
              ElementsAre(Pair("prefill_1024", 1024), Pair("prefill_128", 76)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_SingleRunner) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {1024, "prefill_1024"}, {512, "prefill_512"}, {128, "prefill_128"}};
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(prefill_runner_set, 1024));
  EXPECT_THAT(work_groups, ElementsAre(Pair("prefill_1024", 1024)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_LargerThanLargest) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {512, "prefill_512"}, {128, "prefill_128"}, {32, "prefill_32"}};
  // 600 = 512 + 88. The smallest runner >= 88 is prefill_128.
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(prefill_runner_set, 600));
  EXPECT_THAT(work_groups,
              ElementsAre(Pair("prefill_512", 512), Pair("prefill_128", 88)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_SmallestRunnerOnly) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {1024, "prefill_1024"}, {512, "prefill_512"}, {128, "prefill_128"}};
  // 100 < 128. Uses the smallest runner.
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(prefill_runner_set, 100));
  EXPECT_THAT(work_groups, ElementsAre(Pair("prefill_128", 100)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_CautiousUpgradeTopLevel) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {512, "prefill_512"}, {128, "prefill_128"}, {32, "prefill_32"}};
  // Remainder 256 >= 512/2 -> Upgrade to 512
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(prefill_runner_set, 768));
  EXPECT_THAT(work_groups,
              ElementsAre(Pair("prefill_512", 512), Pair("prefill_512", 256)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_CpuGreedyChunking) {
  SortedPrefillSignatureMap prefill_runner_set = {{1024, "prefill_1024"},
                                                  {128, "prefill_128"}};
  // For 512 tokens with greedy chunking enabled (CPU), cascades to 4x 128
  // instead of 1x 1024.
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(
                           prefill_runner_set, 512,
                           /*max_prefill_sequence_length=*/std::nullopt,
                           /*use_greedy_chunking=*/true));
  EXPECT_THAT(work_groups,
              ElementsAre(Pair("prefill_128", 128), Pair("prefill_128", 128),
                          Pair("prefill_128", 128), Pair("prefill_128", 128)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_CpuGreedyCascadesRemainder) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {512, "prefill_512"}, {128, "prefill_128"}, {32, "prefill_32"}};
  // For 768 tokens (512 + 256): 1 full chunk of 512, remainder 256 cascades to
  // 2x 128 instead of upgrading to a second 512 chunk.
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(
                           prefill_runner_set, 768,
                           /*max_prefill_sequence_length=*/std::nullopt,
                           /*use_greedy_chunking=*/true));
  EXPECT_THAT(work_groups,
              ElementsAre(Pair("prefill_512", 512), Pair("prefill_128", 128),
                          Pair("prefill_128", 128)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_DeepCascadeUpgrade) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {512, "prefill_512"}, {128, "prefill_128"}, {32, "prefill_32"}};
  // Remainder 80 < 512/2, but 80 >= 128/2 -> Cascade and upgrade to 128
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(prefill_runner_set, 592));
  EXPECT_THAT(work_groups,
              ElementsAre(Pair("prefill_512", 512), Pair("prefill_128", 80)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_FallbackOverride) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {512, "prefill_512"}, {384, "prefill_384"}, {128, "prefill_128"}};
  // Remainder 256 >= 512/2, BUT next chunk 384 > 512/2. So fallback to 384!
  // At 384, Remainder 256 >= 384/2. Upgrades to 384.
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(prefill_runner_set, 768));
  EXPECT_THAT(work_groups,
              ElementsAre(Pair("prefill_512", 512), Pair("prefill_384", 256)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_NoUpgradeAfterFallback) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {512, "prefill_512"}, {384, "prefill_384"}, {128, "prefill_128"}};
  // Remainder 128. Fallback triggered at 512 because 384 > 256.
  // At 384, 128 < 384/2, so no upgrade.
  // Ends up using perfectly fitting 128.
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(prefill_runner_set, 640));
  EXPECT_THAT(work_groups,
              ElementsAre(Pair("prefill_512", 512), Pair("prefill_128", 128)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_MultipleFullChunksThenUpgrade) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {100, "prefill_100"}, {30, "prefill_30"}, {10, "prefill_10"}};
  // 2 full 100 chunks. Remainder 80 >= 100/2. Upgrade to a third 100 chunk!
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(prefill_runner_set, 280));
  EXPECT_THAT(work_groups,
              ElementsAre(Pair("prefill_100", 100), Pair("prefill_100", 100),
                          Pair("prefill_100", 80)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_DenseTierCascadeTrap) {
  SortedPrefillSignatureMap prefill_runner_set = {{600, "prefill_600"},
                                                  {500, "prefill_500"}};
  // Input 599. Remainder 599. Next size 500.
  // 500 * 2 >= 600, but 599 > 500!
  // Fallback is skipped! Upgrades to 600 instead of outputting {{500, 500},
  // {500, 99}}.
  ASSERT_OK_AND_ASSIGN(auto work_groups,
                       GetOptimizedPrefillWorkGroups(prefill_runner_set, 599));
  EXPECT_THAT(work_groups, ElementsAre(Pair("prefill_600", 599)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_MaxPrefillSequenceLengthAdapts) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {512, "prefill_512"}, {256, "prefill_256"}, {128, "prefill_128"}};
  // input_length = 200, but max_prefill_sequence_length = 256.
  // 512 runner is filtered out, adapting to 256 runner.
  ASSERT_OK_AND_ASSIGN(
      auto work_groups,
      GetOptimizedPrefillWorkGroups(prefill_runner_set, 200,
                                    /*max_prefill_sequence_length=*/256));
  EXPECT_THAT(work_groups, ElementsAre(Pair("prefill_256", 200)));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetOptimizedPrefillWorkGroups_MaxPrefillSequenceLengthExceededError) {
  SortedPrefillSignatureMap prefill_runner_set = {
      {512, "prefill_512"}, {256, "prefill_256"}, {128, "prefill_128"}};
  // input_length = 300, max_prefill_sequence_length = 256.
  // 512 runner filtered out. 256 runner covers 256 tokens, remaining 44 tokens
  // cannot fit in 0 capacity.
  auto remainder_status = GetOptimizedPrefillWorkGroups(
      prefill_runner_set, 300, /*max_prefill_sequence_length=*/256);
  EXPECT_THAT(remainder_status, StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(IsContextLimitReachedError(remainder_status.status()));

  // Remaining capacity smaller than the smallest runner (64 < 128).
  auto no_runner_status = GetOptimizedPrefillWorkGroups(
      prefill_runner_set, 32, /*max_prefill_sequence_length=*/64);
  EXPECT_THAT(no_runner_status, StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(IsContextLimitReachedError(no_runner_status.status()));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, GetPrefillRunnerSetFromModel) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.task";
  auto model_assets = ModelAssets::Create(model_path.string());
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       BuildLiteRtCompiledModelResources(*model_assets));
  ASSERT_NE(model_resources, nullptr);
  ASSERT_OK_AND_ASSIGN(auto litert_model,
                       model_resources->GetTFLiteModel(
                           proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  ASSERT_NE(litert_model, nullptr);

  ASSERT_OK_AND_ASSIGN(
      auto prefill_runner_set,
      GetPrefillRunnerSetFromModel(*litert_model, "prefill",
                                   /*input_positions_name=*/"input_pos"));
  EXPECT_THAT(prefill_runner_set, ElementsAre(Pair(160, "prefill")));
}

class GetPrefillRunnerSetFromCompiledModelTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto model_path =
        std::filesystem::path(::testing::SrcDir()) /
        "litert_lm/runtime/testdata/test_lm.task";
    ASSERT_OK_AND_ASSIGN(auto model_assets,
                         ModelAssets::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(model_resources_,
                         BuildLiteRtCompiledModelResources(model_assets));
    ASSERT_NE(model_resources_, nullptr);
    ASSERT_OK_AND_ASSIGN(auto model_buffer_view,
                         model_resources_->GetTFLiteModelBuffer(
                             proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
    ::litert::BufferRef<uint8_t> model_buffer(
        reinterpret_cast<const uint8_t*>(model_buffer_view.data()),
        model_buffer_view.size());

    LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
    env_.emplace(std::move(env));
    LITERT_ASSERT_OK_AND_ASSIGN(::litert::Options compilation_options,
                                ::litert::Options::Create());
    compilation_options.SetHardwareAccelerators(::litert::HwAccelerators::kCpu);
    LITERT_ASSERT_OK_AND_ASSIGN(auto compiled_model,
                                ::litert::CompiledModel::Create(
                                    *env_, model_buffer, compilation_options));
    compiled_model_.emplace(std::move(compiled_model));
  }

  std::unique_ptr<ModelResources> model_resources_;
  std::optional<::litert::Environment> env_;
  std::optional<::litert::CompiledModel> compiled_model_;
};

TEST_F(GetPrefillRunnerSetFromCompiledModelTest, ReturnsPrefillSignatures) {
  ASSERT_OK_AND_ASSIGN(
      auto prefill_runner_set,
      GetPrefillRunnerSetFromModel(*compiled_model_, "prefill",
                                   /*input_positions_name=*/"input_pos"));
  EXPECT_THAT(prefill_runner_set, ElementsAre(Pair(160, "prefill")));
}

TEST_F(GetPrefillRunnerSetFromCompiledModelTest,
       MatchesFlatbufferModelOverload) {
  ASSERT_OK_AND_ASSIGN(auto litert_model,
                       model_resources_->GetTFLiteModel(
                           proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  ASSERT_NE(litert_model, nullptr);
  ASSERT_OK_AND_ASSIGN(
      auto expected,
      GetPrefillRunnerSetFromModel(*litert_model, "prefill",
                                   /*input_positions_name=*/"input_pos"));
  ASSERT_OK_AND_ASSIGN(auto actual, GetPrefillRunnerSetFromModel(
                                        *compiled_model_, "prefill",
                                        /*input_positions_name=*/"input_pos"));
  EXPECT_EQ(actual, expected);
}

TEST_F(GetPrefillRunnerSetFromCompiledModelTest,
       MatchingSelectedSignatureIsKept) {
  const std::vector<std::string> selected_signatures = {"prefill"};
  ASSERT_OK_AND_ASSIGN(
      auto prefill_runner_set,
      GetPrefillRunnerSetFromModel(*compiled_model_, "prefill",
                                   /*input_positions_name=*/"input_pos",
                                   selected_signatures));
  EXPECT_THAT(prefill_runner_set, ElementsAre(Pair(160, "prefill")));
}

TEST_F(GetPrefillRunnerSetFromCompiledModelTest,
       NonMatchingSelectedSignatureFiltersAll) {
  // A non-matching selected signature filters out all prefill runners.
  const std::vector<std::string> selected_signatures = {"decode"};
  ASSERT_OK_AND_ASSIGN(
      auto prefill_runner_set,
      GetPrefillRunnerSetFromModel(*compiled_model_, "prefill",
                                   /*input_positions_name=*/"input_pos",
                                   selected_signatures));
  EXPECT_TRUE(prefill_runner_set.empty());
}

TEST_F(GetPrefillRunnerSetFromCompiledModelTest,
       NonMatchingSignatureNameBaseReturnsEmpty) {
  ASSERT_OK_AND_ASSIGN(
      auto prefill_runner_set,
      GetPrefillRunnerSetFromModel(*compiled_model_, "nonexistent_prefix",
                                   /*input_positions_name=*/"input_pos"));
  EXPECT_TRUE(prefill_runner_set.empty());
}

TEST_F(GetPrefillRunnerSetFromCompiledModelTest,
       MissingInputPositionsTensorReturnsError) {
  EXPECT_FALSE(
      GetPrefillRunnerSetFromModel(*compiled_model_, "prefill",
                                   /*input_positions_name=*/"nonexistent_input")
          .ok());
}

// The checksum fake LM: `logits [1, W, 32]`, with W = 1 for `decode` and W = 4
// for `verify`.
constexpr char kChecksumFakeLmPath[] =
    "litert_lm/runtime/testdata/checksum_fake_lm.tflite";
constexpr int kChecksumFakeLmVocabSize = 32;

class CreateFP16OutputBufferTest : public ::testing::Test {
 protected:
  void SetUp() override {
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
    env_.emplace(std::move(env));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto compiled_model,
        ::litert::CompiledModel::Create(
            *env_,
            (std::filesystem::path(::testing::SrcDir()) / kChecksumFakeLmPath)
                .string(),
            ::litert::HwAccelerators::kCpu));
    compiled_model_.emplace(std::move(compiled_model));
  }

  // Checks that `CreateFP16OutputBuffer()` creates a float16 `logits` buffer
  // of shape [1, `width`, 32] for `signature_key`, with the buffer type and
  // size that the compiled model requires.
  void ExpectFP16LogitsBuffer(absl::string_view signature_key, int width) {
    LITERT_ASSERT_OK_AND_ASSIGN(auto signature,
                                compiled_model_->FindSignature(signature_key));
    LITERT_ASSERT_OK_AND_ASSIGN(
        size_t signature_index,
        compiled_model_->GetSignatureIndex(signature_key));
    const auto& output_names = signature.OutputNames();
    size_t output_index = 0;
    while (output_index < output_names.size() &&
           output_names[output_index] != "logits") {
      ++output_index;
    }
    ASSERT_LT(output_index, output_names.size());

    ASSERT_OK_AND_ASSIGN(
        TensorBuffer buffer,
        CreateFP16OutputBuffer(*env_, *compiled_model_, signature_index,
                               "logits", output_index));

    LITERT_ASSERT_OK_AND_ASSIGN(RankedTensorType tensor_type,
                                buffer.TensorType());
    EXPECT_EQ(tensor_type.ElementType(), ElementType::Float16);
    EXPECT_THAT(tensor_type.Layout().Dimensions(),
                ElementsAre(1, width, kChecksumFakeLmVocabSize));
    LITERT_ASSERT_OK_AND_ASSIGN(auto requirements,
                                compiled_model_->GetOutputBufferRequirements(
                                    signature_index, "logits"));
    LITERT_ASSERT_OK_AND_ASSIGN(auto supported_types,
                                requirements.SupportedTypes());
    ASSERT_FALSE(supported_types.empty());
    LITERT_ASSERT_OK_AND_ASSIGN(auto buffer_type, buffer.BufferType());
    EXPECT_EQ(buffer_type, supported_types[0]);
    LITERT_ASSERT_OK_AND_ASSIGN(size_t required_size,
                                requirements.BufferSize());
    LITERT_ASSERT_OK_AND_ASSIGN(size_t size, buffer.Size());
    EXPECT_EQ(size, required_size);
  }

  std::optional<::litert::Environment> env_;
  std::optional<::litert::CompiledModel> compiled_model_;
};

TEST_F(CreateFP16OutputBufferTest, CreatesDecodeLogitsBuffer) {
  ExpectFP16LogitsBuffer("decode", /*width=*/1);
}

TEST_F(CreateFP16OutputBufferTest, CreatesVerifyLogitsBuffer) {
  ExpectFP16LogitsBuffer("verify", /*width=*/4);
}

TEST_F(CreateFP16OutputBufferTest, FailsForAnUnknownOutput) {
  LITERT_ASSERT_OK_AND_ASSIGN(size_t signature_index,
                              compiled_model_->GetSignatureIndex("decode"));
  EXPECT_FALSE(CreateFP16OutputBuffer(*env_, *compiled_model_, signature_index,
                                      "unknown_output", /*output_index=*/0)
                   .ok());
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, InitializeAttentionMask_Float32) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  auto layout = ::litert::Layout(::litert::Dimensions({1, 1, 1, 128}));
  RankedTensorType ranked_tensor_type(ElementType::Float32, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(float) * 128);
  ASSERT_TRUE(mask_buffer);

  // Test with is_f16 = false
  {
    ASSERT_OK(InitializeAttentionMask(*mask_buffer, /*is_f16=*/false));
    auto lock = litert::TensorBufferScopedLock::Create(
        *mask_buffer, litert::TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(lock);
    float* mask_ptr = static_cast<float*>(lock->second);
    float expected_val = -0.7f * std::numeric_limits<float>::max();
    int count_float = 128;
    for (int i = 0; i < count_float; ++i) {
      EXPECT_EQ(mask_ptr[i], expected_val);
    }
  }

  // Test with is_f16 = true
  {
    ASSERT_OK(InitializeAttentionMask(*mask_buffer, /*is_f16=*/true));
    auto lock = litert::TensorBufferScopedLock::Create(
        *mask_buffer, litert::TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(lock);
    float* mask_ptr = static_cast<float*>(lock->second);
    float expected_val = -45824.0f;
    int count_float = 128;
    for (int i = 0; i < count_float; ++i) {
      EXPECT_EQ(mask_ptr[i], expected_val);
    }
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, InitializeAttentionMask_Float16) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  auto layout = ::litert::Layout(::litert::Dimensions({1, 1, 1, 128}));
  RankedTensorType ranked_tensor_type(ElementType::Float16, std::move(layout));
  auto mask_buffer = TensorBuffer::CreateManaged(
      env, ::litert::TensorBufferType::kHostMemory, ranked_tensor_type,
      sizeof(tflite::half) * 128);
  ASSERT_TRUE(mask_buffer);

  ASSERT_OK(InitializeAttentionMask(*mask_buffer, /*is_f16=*/true));
  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  tflite::half* mask_ptr = static_cast<tflite::half*>(lock->second);
  float expected_val = -45824.0f;
  int count_float = 128;
  for (int i = 0; i < count_float; ++i) {
    EXPECT_FLOAT_EQ(static_cast<float>(mask_ptr[i]), expected_val);
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, InitializeAttentionMask_Bool) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  auto layout = ::litert::Layout(::litert::Dimensions({1, 1, 1, 128}));
  RankedTensorType ranked_tensor_type(ElementType::Bool, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(bool) * 128);
  ASSERT_TRUE(mask_buffer);

  ASSERT_OK(InitializeAttentionMask(*mask_buffer, /*is_f16=*/false));
  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  bool* mask_ptr = static_cast<bool*>(lock->second);
  int count_bool = 128;
  for (int i = 0; i < count_bool; ++i) {
    EXPECT_FALSE(mask_ptr[i]);
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, FillAttentionMask_Float32) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  // Mask shape: [batch=1, seq_len=4, 1, max_kv_len=10]
  auto layout = ::litert::Layout(::litert::Dimensions({1, 4, 1, 10}));
  RankedTensorType ranked_tensor_type(ElementType::Float32, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(float) * 40);
  ASSERT_TRUE(mask_buffer);

  // Initialize the mask with the default float value.
  ASSERT_OK(InitializeAttentionMask(*mask_buffer, /*is_f16=*/false));

  // Fill attention mask starting from timestep 5 for 2 steps.
  // channel_size = 10
  // i = 0: current_step = 5. Fills indices [0, 5] with 0.0f.
  // i = 1: current_step = 6. Fills indices [10, 16] with 0.0f.
  ASSERT_OK(FillAttentionMask(*mask_buffer, /*start_timestep=*/5, /*steps=*/2,
                              proto::ATTENTION_MASK_TYPE_CAUSAL));

  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  float* mask_ptr = static_cast<float*>(lock->second);
  float init_val = -0.7f * std::numeric_limits<float>::max();

  for (int i = 0; i < 40; ++i) {
    if ((i >= 0 && i <= 5) || (i >= 10 && i <= 16)) {
      EXPECT_EQ(mask_ptr[i], 0.0f) << " at index " << i;
    } else {
      EXPECT_EQ(mask_ptr[i], init_val) << " at index " << i;
    }
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillAttentionMask_Float32_MultipleBatches) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  // Mask shape: [batch=1, seq_len=4, 1, max_kv_len=10]
  auto layout = ::litert::Layout(::litert::Dimensions({3, 4, 1, 10}));
  RankedTensorType ranked_tensor_type(ElementType::Float32, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(float) * 120);
  ASSERT_TRUE(mask_buffer);

  // Initialize the mask with the default float value.
  ASSERT_OK(InitializeAttentionMask(*mask_buffer, /*is_f16=*/false));

  // Fill attention mask starting from timestep 5 for 2 steps.
  // channel_size = 10
  // i = 0: current_step = 5. Fills indices [0, 5] with 0.0f.
  // i = 1: current_step = 6. Fills indices [10, 16] with 0.0f.
  ASSERT_OK(FillAttentionMask(*mask_buffer, /*start_timestep=*/5, /*steps=*/2,
                              proto::ATTENTION_MASK_TYPE_CAUSAL));

  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  float* mask_ptr = static_cast<float*>(lock->second);
  float init_val = -0.7f * std::numeric_limits<float>::max();

  for (int b = 0; b < 3; ++b) {
    for (int i = 0; i < 40; ++i) {
      if ((i >= 0 && i <= 5) || (i >= 10 && i <= 16)) {
        EXPECT_EQ(mask_ptr[b * 40 + i], 0.0f) << " at index " << i;
      } else {
        EXPECT_EQ(mask_ptr[b * 40 + i], init_val) << " at index " << i;
      }
    }
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, FillAttentionMask_Bool) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  // Mask shape: [batch=1, seq_len=3, 1, max_kv_len=8]
  auto layout = ::litert::Layout(::litert::Dimensions({1, 3, 1, 8}));
  RankedTensorType ranked_tensor_type(ElementType::Bool, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(bool) * 24);
  ASSERT_TRUE(mask_buffer);

  // Initialize the mask with the default bool value (false).
  ASSERT_OK(InitializeAttentionMask(*mask_buffer, /*is_f16=*/false));

  // Fill attention mask starting from timestep 2 for 3 steps.
  // channel_size = 8
  // i = 0: current_step = 2. Fills indices [0, 2] with true.
  // i = 1: current_step = 3. Fills indices [8, 11] with true.
  // i = 2: current_step = 4. Fills indices [16, 20] with true.
  ASSERT_OK(FillAttentionMask(*mask_buffer, /*start_timestep=*/2, /*steps=*/3,
                              proto::ATTENTION_MASK_TYPE_CAUSAL));

  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  bool* mask_ptr = static_cast<bool*>(lock->second);

  for (int i = 0; i < 24; ++i) {
    if ((i >= 0 && i <= 2) || (i >= 8 && i <= 11) || (i >= 16 && i <= 20)) {
      EXPECT_TRUE(mask_ptr[i]) << " at index " << i;
    } else {
      EXPECT_FALSE(mask_ptr[i]) << " at index " << i;
    }
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     InitializeAndFillAttentionMask_Float32) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  auto layout = ::litert::Layout(::litert::Dimensions({1, 4, 1, 10}));
  RankedTensorType ranked_tensor_type(ElementType::Float32, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(float) * 40);
  ASSERT_TRUE(mask_buffer);

  // Pre-fill with unmasked values (0.0f) to verify masked entries are reset.
  {
    auto write_lock = litert::TensorBufferScopedLock::Create(
        *mask_buffer, litert::TensorBuffer::LockMode::kWrite);
    ASSERT_TRUE(write_lock);
    float* mask_ptr = static_cast<float*>(write_lock->second);
    for (int i = 0; i < 40; ++i) {
      mask_ptr[i] = 0.0f;
    }
  }

  ASSERT_OK(InitializeAndFillAttentionMask(*mask_buffer, /*is_f16=*/false,
                                           /*start_timestep=*/5, /*steps=*/2,
                                           proto::ATTENTION_MASK_TYPE_CAUSAL));

  {
    auto lock = litert::TensorBufferScopedLock::Create(
        *mask_buffer, litert::TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(lock);
    float* mask_ptr = static_cast<float*>(lock->second);
    float init_val = -0.7f * std::numeric_limits<float>::max();

    for (int i = 0; i < 40; ++i) {
      if ((i >= 0 && i <= 5) || (i >= 10 && i <= 16)) {
        EXPECT_EQ(mask_ptr[i], 0.0f) << " at index " << i;
      } else {
        EXPECT_EQ(mask_ptr[i], init_val) << " at index " << i;
      }
    }
  }

  // Reuse the same buffer with a narrower range and is_f16 = true to verify
  // stale unmasked entries from the prior step are reset to -45824.0f.
  ASSERT_OK(InitializeAndFillAttentionMask(*mask_buffer, /*is_f16=*/true,
                                           /*start_timestep=*/2, /*steps=*/1,
                                           proto::ATTENTION_MASK_TYPE_CAUSAL));

  {
    auto lock = litert::TensorBufferScopedLock::Create(
        *mask_buffer, litert::TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(lock);
    float* mask_ptr = static_cast<float*>(lock->second);

    for (int i = 0; i < 40; ++i) {
      if (i >= 0 && i <= 2) {
        EXPECT_EQ(mask_ptr[i], 0.0f) << " at index " << i;
      } else {
        EXPECT_EQ(mask_ptr[i], -45824.0f) << " at index " << i;
      }
    }
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     InitializeAndFillAttentionMask_Float16) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  auto layout = ::litert::Layout(::litert::Dimensions({1, 4, 1, 10}));
  RankedTensorType ranked_tensor_type(ElementType::Float16, std::move(layout));
  auto mask_buffer = TensorBuffer::CreateManaged(
      env, ::litert::TensorBufferType::kHostMemory, ranked_tensor_type,
      sizeof(tflite::half) * 40);
  ASSERT_TRUE(mask_buffer);

  ASSERT_OK(InitializeAndFillAttentionMask(*mask_buffer, /*is_f16=*/true,
                                           /*start_timestep=*/5, /*steps=*/2,
                                           proto::ATTENTION_MASK_TYPE_CAUSAL));

  {
    auto lock = litert::TensorBufferScopedLock::Create(
        *mask_buffer, litert::TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(lock);
    tflite::half* mask_ptr = static_cast<tflite::half*>(lock->second);

    for (int i = 0; i < 40; ++i) {
      if ((i >= 0 && i <= 5) || (i >= 10 && i <= 16)) {
        EXPECT_FLOAT_EQ(static_cast<float>(mask_ptr[i]), 0.0f)
            << " at index " << i;
      } else {
        EXPECT_FLOAT_EQ(static_cast<float>(mask_ptr[i]), -45824.0f)
            << " at index " << i;
      }
    }
  }

  // Reuse the same buffer with a narrower range to verify stale 0.0f entries
  // from the prior step are reset to -45824.0f.
  ASSERT_OK(InitializeAndFillAttentionMask(*mask_buffer, /*is_f16=*/true,
                                           /*start_timestep=*/2, /*steps=*/1,
                                           proto::ATTENTION_MASK_TYPE_CAUSAL));

  {
    auto lock = litert::TensorBufferScopedLock::Create(
        *mask_buffer, litert::TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(lock);
    tflite::half* mask_ptr = static_cast<tflite::half*>(lock->second);

    for (int i = 0; i < 40; ++i) {
      if (i >= 0 && i <= 2) {
        EXPECT_FLOAT_EQ(static_cast<float>(mask_ptr[i]), 0.0f)
            << " at index " << i;
      } else {
        EXPECT_FLOAT_EQ(static_cast<float>(mask_ptr[i]), -45824.0f)
            << " at index " << i;
      }
    }
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     InitializeAndFillAttentionMask_Bool) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  auto layout = ::litert::Layout(::litert::Dimensions({1, 3, 1, 8}));
  RankedTensorType ranked_tensor_type(ElementType::Bool, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(bool) * 24);
  ASSERT_TRUE(mask_buffer);

  // Pre-fill with true since CreateManaged starts zeroed.
  {
    auto write_lock = litert::TensorBufferScopedLock::Create(
        *mask_buffer, litert::TensorBuffer::LockMode::kWrite);
    ASSERT_TRUE(write_lock);
    bool* mask_ptr = static_cast<bool*>(write_lock->second);
    for (int i = 0; i < 24; ++i) {
      mask_ptr[i] = true;
    }
  }

  ASSERT_OK(InitializeAndFillAttentionMask(*mask_buffer, /*is_f16=*/false,
                                           /*start_timestep=*/2, /*steps=*/3,
                                           proto::ATTENTION_MASK_TYPE_CAUSAL));

  {
    auto lock = litert::TensorBufferScopedLock::Create(
        *mask_buffer, litert::TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(lock);
    bool* mask_ptr = static_cast<bool*>(lock->second);

    for (int i = 0; i < 24; ++i) {
      if ((i >= 0 && i <= 2) || (i >= 8 && i <= 11) || (i >= 16 && i <= 20)) {
        EXPECT_TRUE(mask_ptr[i]) << " at index " << i;
      } else {
        EXPECT_FALSE(mask_ptr[i]) << " at index " << i;
      }
    }
  }

  // Reuse the same buffer with a narrower range to verify stale true entries
  // from the prior step are reset to false.
  ASSERT_OK(InitializeAndFillAttentionMask(*mask_buffer, /*is_f16=*/false,
                                           /*start_timestep=*/1, /*steps=*/1,
                                           proto::ATTENTION_MASK_TYPE_CAUSAL));

  {
    auto lock = litert::TensorBufferScopedLock::Create(
        *mask_buffer, litert::TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(lock);
    bool* mask_ptr = static_cast<bool*>(lock->second);

    for (int i = 0; i < 24; ++i) {
      if (i >= 0 && i <= 1) {
        EXPECT_TRUE(mask_ptr[i]) << " at index " << i;
      } else {
        EXPECT_FALSE(mask_ptr[i]) << " at index " << i;
      }
    }
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillAttentionMask_Bool_MultipleBatches) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  // Mask shape: [batch=1, seq_len=3, 1, max_kv_len=8]
  auto layout = ::litert::Layout(::litert::Dimensions({4, 3, 1, 8}));
  RankedTensorType ranked_tensor_type(ElementType::Bool, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(bool) * 96);
  ASSERT_TRUE(mask_buffer);

  // Initialize the mask with the default bool value (false).
  ASSERT_OK(InitializeAttentionMask(*mask_buffer, /*is_f16=*/false));

  // Fill attention mask starting from timestep 2 for 3 steps.
  // channel_size = 8
  // i = 0: current_step = 2. Fills indices [0, 2] with true.
  // i = 1: current_step = 3. Fills indices [8, 11] with true.
  // i = 2: current_step = 4. Fills indices [16, 20] with true.
  ASSERT_OK(FillAttentionMask(*mask_buffer, /*start_timestep=*/2, /*steps=*/3,
                              proto::ATTENTION_MASK_TYPE_CAUSAL));

  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  bool* mask_ptr = static_cast<bool*>(lock->second);

  for (int b = 0; b < 4; ++b) {
    for (int i = 0; i < 24; ++i) {
      if ((i >= 0 && i <= 2) || (i >= 8 && i <= 11) || (i >= 16 && i <= 20)) {
        EXPECT_TRUE(mask_ptr[b * 24 + i]) << " at index " << i;
      } else {
        EXPECT_FALSE(mask_ptr[b * 24 + i]) << " at index " << i;
      }
    }
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, FillAttentionMask_Bidirectional) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));

  auto layout = ::litert::Layout(::litert::Dimensions({1, 7, 1, 10}));
  RankedTensorType ranked_tensor_type(ElementType::Float32, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(float) * 70);
  ASSERT_TRUE(mask_buffer);

  ASSERT_OK(InitializeAttentionMask(*mask_buffer, /*is_f16=*/false));

  std::vector<int> token_ids = {1, 2, 3, 4, 5, 6, 7};
  ASSERT_OK(FillAttentionMask(*mask_buffer, /*start_timestep=*/0, /*steps=*/7,
                              proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL,
                              token_ids));

  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  float* mask_ptr = static_cast<float*>(lock->second);

  // All queries (q=0 to 6) should attend to [0, 6]
  for (int q = 0; q < 7; ++q) {
    int offset = q * 10;
    for (int i = 0; i < 10; ++i) {
      if (i <= 6) {
        EXPECT_EQ(mask_ptr[offset + i], 0.0f) << "q=" << q << ", k=" << i;
      } else {
        EXPECT_LT(mask_ptr[offset + i], -1000.0f) << "q=" << q << ", k=" << i;
      }
    }
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillAttentionMask_Bidirectional_SlidingWindow) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));

  auto layout = ::litert::Layout(::litert::Dimensions({1, 7, 1, 10}));
  RankedTensorType ranked_tensor_type(ElementType::Float32, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(float) * 70);
  ASSERT_TRUE(mask_buffer);

  ASSERT_OK(InitializeAttentionMask(*mask_buffer, /*is_f16=*/false));

  std::vector<int> token_ids = {1, 2, 3, 4, 5, 6, 7};
  ASSERT_OK(FillAttentionMask(*mask_buffer, /*start_timestep=*/0, /*steps=*/7,
                              proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL,
                              token_ids,
                              /*sliding_window_size=*/2));

  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  float* mask_ptr = static_cast<float*>(lock->second);

  // For q=0 to 6, expected unmasked keys satisfy std::abs(q - k) < 2 and k <= 6
  for (int q = 0; q < 7; ++q) {
    int offset = q * 10;
    for (int k = 0; k < 10; ++k) {
      bool expected_unmasked = (std::abs(q - k) < 2) && (k <= 6);
      if (expected_unmasked) {
        EXPECT_EQ(mask_ptr[offset + k], 0.0f) << "q=" << q << ", k=" << k;
      } else {
        EXPECT_LT(mask_ptr[offset + k], -1000.0f) << "q=" << q << ", k=" << k;
      }
    }
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillAttentionMask_VisionBidirectional) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));

  auto layout = ::litert::Layout(::litert::Dimensions({1, 8, 1, 10}));
  RankedTensorType ranked_tensor_type(ElementType::Float32, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(float) * 80);
  ASSERT_TRUE(mask_buffer);

  ASSERT_OK(InitializeAttentionMask(*mask_buffer, /*is_f16=*/false));

  std::vector<int> token_ids = {10, -1, -1, -3, -1, -1, 12, 13};
  ASSERT_OK(FillAttentionMask(*mask_buffer, /*start_timestep=*/0, /*steps=*/8,
                              proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL,
                              token_ids));

  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  float* mask_ptr = static_cast<float*>(lock->second);

  // q = 0: Expected unmasked: 0
  int offset = 0;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k == 0);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=0, k=" << k;
  }

  // q = 1: Expected unmasked: 0, 1, 2
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k <= 2);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=1, k=" << k;
  }

  // q = 2: Expected unmasked: 0, 1, 2
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k <= 2);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=2, k=" << k;
  }

  // q = 3: Expected unmasked: 0, 1, 2, 3
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k <= 3);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=3, k=" << k;
  }

  // q = 4: Expected unmasked: 0, 1, 2, 3, 4, 5
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k <= 5);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=4, k=" << k;
  }

  // q = 5: Expected unmasked: 0, 1, 2, 3, 4, 5
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k <= 5);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=5, k=" << k;
  }

  // q = 6: Expected unmasked: 0 to 6
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k <= 6);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=6, k=" << k;
  }

  // q = 7: Expected unmasked: 0 to 7
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k <= 7);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=7, k=" << k;
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillAttentionMask_Causal_SlidingWindow) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));

  auto layout = ::litert::Layout(::litert::Dimensions({1, 3, 1, 10}));
  RankedTensorType ranked_tensor_type(ElementType::Float32, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(float) * 30);
  ASSERT_TRUE(mask_buffer);

  ASSERT_OK(InitializeAttentionMask(*mask_buffer, /*is_f16=*/false));

  // start_timestep = 2, steps = 3. (q = 2, 3, 4).
  // sliding_window_size = 2.
  ASSERT_OK(FillAttentionMask(*mask_buffer, /*start_timestep=*/2, /*steps=*/3,
                              proto::ATTENTION_MASK_TYPE_CAUSAL,
                              /*token_ids=*/std::nullopt,
                              /*sliding_window_size=*/2));

  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  float* mask_ptr = static_cast<float*>(lock->second);

  // q = 2: Expected unmasked: [1, 2].
  int offset = 0;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k >= 1 && k <= 2);
    if (expected_unmasked) {
      EXPECT_EQ(mask_ptr[offset + k], 0.0f) << "q=2, k=" << k;
    } else {
      EXPECT_LT(mask_ptr[offset + k], -1000.0f) << "q=2, k=" << k;
    }
  }

  // q = 3: Expected unmasked: [2, 3].
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k >= 2 && k <= 3);
    if (expected_unmasked) {
      EXPECT_EQ(mask_ptr[offset + k], 0.0f) << "q=3, k=" << k;
    } else {
      EXPECT_LT(mask_ptr[offset + k], -1000.0f) << "q=3, k=" << k;
    }
  }

  // q = 4: Expected unmasked: [3, 4].
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k >= 3 && k <= 4);
    if (expected_unmasked) {
      EXPECT_EQ(mask_ptr[offset + k], 0.0f) << "q=4, k=" << k;
    } else {
      EXPECT_LT(mask_ptr[offset + k], -1000.0f) << "q=4, k=" << k;
    }
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillAttentionMask_VisionBidirectional_SlidingWindow) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));

  auto layout = ::litert::Layout(::litert::Dimensions({1, 8, 1, 10}));
  RankedTensorType ranked_tensor_type(ElementType::Float32, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(float) * 80);
  ASSERT_TRUE(mask_buffer);

  ASSERT_OK(InitializeAttentionMask(*mask_buffer, /*is_f16=*/false));

  std::vector<int> token_ids = {10, -1, -1, -3, -1, -1, 12, 13};
  ASSERT_OK(FillAttentionMask(*mask_buffer, /*start_timestep=*/0, /*steps=*/8,
                              proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL,
                              token_ids,
                              /*sliding_window_size=*/2));

  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  float* mask_ptr = static_cast<float*>(lock->second);

  // q = 0: Expected unmasked: 0
  int offset = 0;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k == 0);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=0, k=" << k;
  }

  // q = 1: Expected unmasked: 0, 1, 2
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k <= 2);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=1, k=" << k;
  }

  // q = 2: Expected unmasked: 1, 2
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k >= 1 && k <= 2);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=2, k=" << k;
  }

  // q = 3: Expected unmasked: 2, 3
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k >= 2 && k <= 3);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=3, k=" << k;
  }

  // q = 4: Expected unmasked: 3, 4, 5
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k == 3 || k == 4 || k == 5);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=4, k=" << k;
  }

  // q = 5: Expected unmasked: 4, 5
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k == 4 || k == 5);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=5, k=" << k;
  }

  // q = 6: Expected unmasked: 5, 6
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k >= 5 && k <= 6);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=6, k=" << k;
  }

  // q = 7: Expected unmasked: 6, 7
  offset += 10;
  for (int k = 0; k < 10; ++k) {
    bool expected_unmasked = (k >= 6 && k <= 7);
    EXPECT_EQ(mask_ptr[offset + k] == 0.0f, expected_unmasked)
        << "q=7, k=" << k;
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillAttentionMask_VisionBidirectional_EmptyTokensFails) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));

  auto layout = ::litert::Layout(::litert::Dimensions({1, 2, 1, 10}));
  RankedTensorType ranked_tensor_type(ElementType::Float32, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(float) * 20);
  ASSERT_TRUE(mask_buffer);

  EXPECT_THAT(FillAttentionMask(*mask_buffer, /*start_timestep=*/5, /*steps=*/2,
                                proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL,
                                /*token_ids=*/std::nullopt),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillAttentionMask_RingBuffer_Prefill_Causal) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));

  // Shape: [1, 1, chunk_len=4, S + chunk_len=12] where S = 8.
  auto layout = ::litert::Layout(::litert::Dimensions({1, 1, 4, 12}));
  RankedTensorType ranked_tensor_type(ElementType::Bool, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(bool) * 48);
  ASSERT_TRUE(mask_buffer);

  ASSERT_OK(FillAttentionMask(*mask_buffer, /*start_timestep=*/0, /*steps=*/4,
                              proto::ATTENTION_MASK_TYPE_CAUSAL,
                              /*token_ids=*/std::nullopt,
                              /*sliding_window_size=*/8,
                              RingBufferAttentionMaskMode::kPrefill));

  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  bool* mask_ptr = static_cast<bool*>(lock->second);

  // For start_timestep = 0:
  // Cache columns [0..7]: all false.
  // Chunk columns [8..11]: causal mask for i in [0..3].
  for (int i = 0; i < 4; ++i) {
    int row_offset = i * 12;
    for (int col = 0; col < 8; ++col) {
      EXPECT_FALSE(mask_ptr[row_offset + col])
          << "i=" << i << ", cache col=" << col;
    }
    for (int j = 0; j < 4; ++j) {
      bool expected = (j <= i);
      EXPECT_EQ(mask_ptr[row_offset + 8 + j], expected)
          << "i=" << i << ", chunk col=" << j;
    }
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillAttentionMask_RingBuffer_Prefill_VisionBidirectional) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));

  // Shape: [1, 1, chunk_len=6, S + chunk_len=14] where S = 8.
  auto layout = ::litert::Layout(::litert::Dimensions({1, 1, 6, 14}));
  RankedTensorType ranked_tensor_type(ElementType::Bool, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(bool) * 84);
  ASSERT_TRUE(mask_buffer);

  // token_ids: token 0 is text, tokens 1..3 are vision (-1), tokens 4..5 are
  // text.
  std::vector<int> token_ids = {10, -1, -1, -1, 11, 12};
  ASSERT_OK(FillAttentionMask(
      *mask_buffer, /*start_timestep=*/0, /*steps=*/6,
      proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL, token_ids,
      /*sliding_window_size=*/8, RingBufferAttentionMaskMode::kPrefill));

  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  bool* mask_ptr = static_cast<bool*>(lock->second);

  // Row 0 (i=0, text token): attends to chunk col 8 (j=0) only.
  EXPECT_TRUE(mask_ptr[0 * 14 + 8 + 0]);
  EXPECT_FALSE(mask_ptr[0 * 14 + 8 + 1]);

  // Row 1 (i=1, vision token): attends to chunk cols 8, 9, 10, 11 (j=0..3).
  EXPECT_TRUE(mask_ptr[1 * 14 + 8 + 0]);
  EXPECT_TRUE(mask_ptr[1 * 14 + 8 + 1]);
  EXPECT_TRUE(mask_ptr[1 * 14 + 8 + 2]);
  EXPECT_TRUE(mask_ptr[1 * 14 + 8 + 3]);
  EXPECT_FALSE(mask_ptr[1 * 14 + 8 + 4]);

  // Row 2 (i=2, vision token): attends to chunk cols 8, 9, 10, 11 (j=0..3).
  EXPECT_TRUE(mask_ptr[2 * 14 + 8 + 0]);
  EXPECT_TRUE(mask_ptr[2 * 14 + 8 + 1]);
  EXPECT_TRUE(mask_ptr[2 * 14 + 8 + 2]);
  EXPECT_TRUE(mask_ptr[2 * 14 + 8 + 3]);
  EXPECT_FALSE(mask_ptr[2 * 14 + 8 + 4]);

  // Row 3 (i=3, vision token): attends to chunk cols 8, 9, 10, 11 (j=0..3).
  EXPECT_TRUE(mask_ptr[3 * 14 + 8 + 0]);
  EXPECT_TRUE(mask_ptr[3 * 14 + 8 + 1]);
  EXPECT_TRUE(mask_ptr[3 * 14 + 8 + 2]);
  EXPECT_TRUE(mask_ptr[3 * 14 + 8 + 3]);
  EXPECT_FALSE(mask_ptr[3 * 14 + 8 + 4]);

  // Row 4 (i=4, text token): causal up to j=4.
  EXPECT_TRUE(mask_ptr[4 * 14 + 8 + 4]);
  EXPECT_FALSE(mask_ptr[4 * 14 + 8 + 5]);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillAttentionMask_RingBuffer_Decode) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));

  // Decode mask shape: [1, 1, 1, S=8].
  auto layout = ::litert::Layout(::litert::Dimensions({1, 1, 1, 8}));
  RankedTensorType ranked_tensor_type(ElementType::Bool, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(bool) * 8);
  ASSERT_TRUE(mask_buffer);

  // Decode step at start_timestep = 3, window size = 8.
  ASSERT_OK(FillAttentionMask(*mask_buffer, /*start_timestep=*/3, /*steps=*/1,
                              proto::ATTENTION_MASK_TYPE_CAUSAL,
                              /*token_ids=*/std::nullopt,
                              /*sliding_window_size=*/8,
                              RingBufferAttentionMaskMode::kDecode));

  auto lock = litert::TensorBufferScopedLock::Create(
      *mask_buffer, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  bool* mask_ptr = static_cast<bool*>(lock->second);

  // Slots 0..3 are attended, slots 4..7 are not yet written in cache.
  for (int k = 0; k < 8; ++k) {
    bool expected = (k <= 3);
    EXPECT_EQ(mask_ptr[k], expected) << "k=" << k;
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillAttentionMask_RingBuffer_Verifier) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));

  // Verifier mask shape: [1, 1, steps=4, S=1028] where sliding_window_size =
  // 1024.
  auto layout = ::litert::Layout(::litert::Dimensions({1, 1, 4, 1028}));
  RankedTensorType ranked_tensor_type(ElementType::Bool, std::move(layout));
  auto mask_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  ranked_tensor_type, sizeof(bool) * 4 * 1028);
  ASSERT_TRUE(mask_buffer);

  // 1. Initial verification at start_timestep = 0:
  ASSERT_OK(FillAttentionMask(*mask_buffer, /*start_timestep=*/0, /*steps=*/4,
                              proto::ATTENTION_MASK_TYPE_CAUSAL,
                              /*token_ids=*/std::nullopt,
                              /*sliding_window_size=*/1024,
                              RingBufferAttentionMaskMode::kVerify));

  {
    auto lock = litert::TensorBufferScopedLock::Create(
        *mask_buffer, litert::TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(lock);
    bool* mask_ptr = static_cast<bool*>(lock->second);

    for (int step = 0; step < 4; ++step) {
      int row_offset = step * 1028;
      for (int col = 0; col < 1028; ++col) {
        bool expected = (col <= step);
        EXPECT_EQ(mask_ptr[row_offset + col], expected)
            << "step=" << step << ", col=" << col;
      }
    }
  }

  // 2. Verification after wrap-around at start_timestep = 1500:
  ASSERT_OK(FillAttentionMask(
      *mask_buffer, /*start_timestep=*/1500, /*steps=*/4,
      proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL,
      /*token_ids=*/std::nullopt,
      /*sliding_window_size=*/1024, RingBufferAttentionMaskMode::kVerify));

  {
    auto lock = litert::TensorBufferScopedLock::Create(
        *mask_buffer, litert::TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(lock);
    bool* mask_ptr = static_cast<bool*>(lock->second);

    for (int step = 0; step < 4; ++step) {
      int query_step = 1500 + step;
      int row_offset = step * 1028;
      for (int col = 0; col < 1028; ++col) {
        int diff = query_step - col;
        int distance = ((diff % 1028) + 1028) % 1028;
        bool expected = (distance <= 1023) && (distance <= query_step) &&
                        (distance <= (1028 - 4));
        EXPECT_EQ(mask_ptr[row_offset + col], expected)
            << "step=" << step << ", col=" << col;
      }
    }
  }
}

// Creates a host memory mask of the shape `dims`, whose elements are of
// `element_type` and take `element_size` bytes each.
auto CreateParallelDrafterMask(const ::litert::Environment& env,
                               ElementType element_type, size_t element_size,
                               const ::litert::Dimensions& dims) {
  size_t num_elements = 1;
  for (int dim : dims) num_elements *= dim;
  return TensorBuffer::CreateManaged(
      env, ::litert::TensorBufferType::kHostMemory,
      RankedTensorType(element_type, ::litert::Layout(dims)),
      element_size * num_elements);
}

// Returns the mask of a parallel drafter pass with `num_slots` draft slots over
// a KV cache of `context_size` entries, as rows of '1' (visible) and '0'. The
// whole mask is visible before the fill, so every '0' is one that the fill
// wrote. Returns no rows after a failure.
std::vector<std::string> ParallelDrafterMaskRows(
    int context_size, int num_slots, int anchor, int num_drafts,
    std::optional<int> sliding_window_size) {
  auto env = ::litert::Environment::Create({});
  if (!env) {
    ADD_FAILURE() << "Failed to create the environment.";
    return {};
  }
  const int row_size = context_size + num_slots;
  auto mask = CreateParallelDrafterMask(*env, ElementType::Bool, sizeof(bool),
                                        {1, 1, num_slots, row_size});
  if (!mask) {
    ADD_FAILURE() << "Failed to create the mask.";
    return {};
  }
  {
    auto lock = litert::TensorBufferScopedLock::Create(
        *mask, litert::TensorBuffer::LockMode::kWrite);
    if (!lock) {
      ADD_FAILURE() << "Failed to lock the mask.";
      return {};
    }
    std::fill_n(static_cast<bool*>(lock->second), num_slots * row_size, true);
  }
  const absl::Status status = FillParallelDrafterAttentionMask(
      *mask, /*is_f16=*/false, anchor, num_drafts, sliding_window_size);
  if (!status.ok()) {
    ADD_FAILURE() << status;
    return {};
  }
  auto lock = litert::TensorBufferScopedLock::Create(
      *mask, litert::TensorBuffer::LockMode::kRead);
  if (!lock) {
    ADD_FAILURE() << "Failed to lock the mask.";
    return {};
  }
  const bool* values = static_cast<const bool*>(lock->second);
  std::vector<std::string> rows(num_slots);
  for (int row = 0; row < num_slots; ++row) {
    for (int col = 0; col < row_size; ++col) {
      rows[row].push_back(values[row * row_size + col] ? '1' : '0');
    }
  }
  return rows;
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillParallelDrafterAttentionMask_CacheWithAnEntryPerPosition) {
  // The cache holds the positions 0..2. All the slots draft.
  EXPECT_THAT(ParallelDrafterMaskRows(/*context_size=*/8, /*num_slots=*/3,
                                      /*anchor=*/2, /*num_drafts=*/3,
                                      /*sliding_window_size=*/std::nullopt),
              ElementsAre("11100000111", "11100000111", "11100000111"));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillParallelDrafterAttentionMask_MasksTheUnusedSlots) {
  // Only two of the four slots draft: the rows and the draft columns of the
  // other two stay masked.
  EXPECT_THAT(ParallelDrafterMaskRows(/*context_size=*/4, /*num_slots=*/4,
                                      /*anchor=*/1, /*num_drafts=*/2,
                                      /*sliding_window_size=*/std::nullopt),
              ElementsAre("11001100", "11001100", "00000000", "00000000"));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillParallelDrafterAttentionMask_SlidingWindow) {
  // The window of the first draft position, 6, holds the positions 3..6, of
  // which 3..5 are in the cache.
  EXPECT_THAT(ParallelDrafterMaskRows(/*context_size=*/8, /*num_slots=*/2,
                                      /*anchor=*/5, /*num_drafts=*/2,
                                      /*sliding_window_size=*/4),
              ElementsAre("0001110011", "0001110011"));
  // A window that starts before position 0 holds the positions 0..2.
  EXPECT_THAT(ParallelDrafterMaskRows(/*context_size=*/8, /*num_slots=*/2,
                                      /*anchor=*/2, /*num_drafts=*/2,
                                      /*sliding_window_size=*/6),
              ElementsAre("1110000011", "1110000011"));
  // A window of one position holds the first draft position only.
  EXPECT_THAT(ParallelDrafterMaskRows(/*context_size=*/8, /*num_slots=*/2,
                                      /*anchor=*/5, /*num_drafts=*/2,
                                      /*sliding_window_size=*/1),
              ElementsAre("0000000011", "0000000011"));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillParallelDrafterAttentionMask_RingAfterWrapAround) {
  // A ring of 8 entries after position 10: the columns 0..2 hold the
  // positions 8..10 and the columns 3..7 the positions 3..7. The window of the
  // first draft position, 11, holds the positions 6..11.
  EXPECT_THAT(ParallelDrafterMaskRows(/*context_size=*/8, /*num_slots=*/2,
                                      /*anchor=*/10, /*num_drafts=*/1,
                                      /*sliding_window_size=*/6),
              ElementsAre("1110001110", "0000000000"));
  // A window wider than the ring sees the whole ring.
  EXPECT_THAT(ParallelDrafterMaskRows(/*context_size=*/8, /*num_slots=*/2,
                                      /*anchor=*/10, /*num_drafts=*/1,
                                      /*sliding_window_size=*/100),
              ElementsAre("1111111110", "0000000000"));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillParallelDrafterAttentionMask_SeesThePositionsInTheCacheAndTheWindow) {
  // Position p is in column p % context. The slot sees it if the cache still
  // holds it (the last `context` positions up to the anchor) and it is in the
  // window of the first draft position, anchor + 1.
  constexpr int kContextSize = 5;
  for (int anchor = 0; anchor < 2 * kContextSize + 2; ++anchor) {
    // A window of 0 stands for no window.
    for (int window = 0; window <= kContextSize + 2; ++window) {
      SCOPED_TRACE(::testing::Message()
                   << "Anchor: " << anchor << ", window: " << window);
      std::string expected(kContextSize, '0');
      for (int position = std::max(0, anchor - kContextSize + 1);
           position <= anchor; ++position) {
        if (window == 0 || position > anchor + 1 - window) {
          expected[position % kContextSize] = '1';
        }
      }
      expected.push_back('1');  // The drafting slot.
      EXPECT_THAT(ParallelDrafterMaskRows(
                      kContextSize, /*num_slots=*/1, anchor, /*num_drafts=*/1,
                      window == 0 ? std::nullopt : std::optional<int>(window)),
                  ElementsAre(expected));
    }
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillParallelDrafterAttentionMask_Float32) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  // Two slots over a cache of two entries.
  auto mask = CreateParallelDrafterMask(env, ElementType::Float32,
                                        sizeof(float), {1, 1, 2, 4});
  ASSERT_TRUE(mask);
  for (bool is_f16 : {false, true}) {
    ASSERT_OK(FillParallelDrafterAttentionMask(*mask, is_f16, /*anchor=*/0,
                                               /*num_drafts=*/1));
    auto lock = litert::TensorBufferScopedLock::Create(
        *mask, litert::TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(lock);
    const float* values = static_cast<const float*>(lock->second);
    const float masked =
        is_f16 ? -45824.0f : -0.7f * std::numeric_limits<float>::max();
    EXPECT_THAT(std::vector<float>(values, values + 8),
                ElementsAre(0.0f, masked, 0.0f, masked,  // The drafting slot.
                            masked, masked, masked, masked));
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillParallelDrafterAttentionMask_Float16) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  // Two slots over a cache of two entries.
  auto mask = CreateParallelDrafterMask(env, ElementType::Float16,
                                        sizeof(tflite::half), {1, 1, 2, 4});
  ASSERT_TRUE(mask);
  ASSERT_OK(FillParallelDrafterAttentionMask(*mask, /*is_f16=*/true,
                                             /*anchor=*/0, /*num_drafts=*/1));
  auto lock = litert::TensorBufferScopedLock::Create(
      *mask, litert::TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock);
  const tflite::half* values = static_cast<const tflite::half*>(lock->second);
  const float masked = -45824.0f;
  EXPECT_THAT(std::vector<float>(values, values + 8),
              ElementsAre(0.0f, masked, 0.0f, masked,  // The drafting slot.
                          masked, masked, masked, masked));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillParallelDrafterAttentionMask_InvalidArguments) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  auto mask = CreateParallelDrafterMask(env, ElementType::Bool, sizeof(bool),
                                        {1, 1, 2, 6});
  ASSERT_TRUE(mask);
  // More drafts than slots, no drafts, an empty cache, and an empty window.
  EXPECT_THAT(FillParallelDrafterAttentionMask(*mask, /*is_f16=*/false,
                                               /*anchor=*/0, /*num_drafts=*/3),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("number of drafts")));
  EXPECT_THAT(FillParallelDrafterAttentionMask(*mask, /*is_f16=*/false,
                                               /*anchor=*/0, /*num_drafts=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("number of drafts")));
  EXPECT_THAT(
      FillParallelDrafterAttentionMask(*mask, /*is_f16=*/false,
                                       /*anchor=*/-1, /*num_drafts=*/1),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("anchor")));
  EXPECT_THAT(
      FillParallelDrafterAttentionMask(*mask, /*is_f16=*/false, /*anchor=*/0,
                                       /*num_drafts=*/1,
                                       /*sliding_window_size=*/0),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("sliding window")));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     FillParallelDrafterAttentionMask_InvalidMasks) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  // Not four dimensions, more than one batch or head, no slots, and no room
  // for the cache next to the slots.
  const std::vector<::litert::Dimensions> invalid_shapes = {
      {1, 2, 6}, {2, 1, 2, 6}, {1, 2, 2, 6}, {1, 1, 0, 4}, {1, 1, 2, 2}};
  for (const ::litert::Dimensions& dims : invalid_shapes) {
    auto mask =
        CreateParallelDrafterMask(env, ElementType::Bool, sizeof(bool), dims);
    ASSERT_TRUE(mask);
    EXPECT_THAT(
        FillParallelDrafterAttentionMask(*mask, /*is_f16=*/false, /*anchor=*/0,
                                         /*num_drafts=*/1),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("shape")));
  }

  auto int_mask = CreateParallelDrafterMask(env, ElementType::Int32,
                                            sizeof(int32_t), {1, 1, 2, 6});
  ASSERT_TRUE(int_mask);
  EXPECT_THAT(
      FillParallelDrafterAttentionMask(*int_mask, /*is_f16=*/false,
                                       /*anchor=*/0, /*num_drafts=*/1),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("data type")));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     BuildModelResourcesTaskBundleFromPath) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.task";

  auto model_assets = ModelAssets::Create(model_path.string());
  ASSERT_OK(model_assets);

  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       BuildLiteRtCompiledModelResources(*model_assets));
  ASSERT_NE(model_resources, nullptr);
  ASSERT_OK(model_resources->GetTFLiteModel(
      proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
}

// Writes a .litertlm file whose header declares a per-layer embedder section
// that extends far past the end of the file: the section is present but can
// never be mapped. This mirrors a truncated download or an mmap failure on
// device, where engine creation used to succeed and every inference then
// failed with "No per-layer embeddings found in inputs".
absl::Status WriteTruncatedPerLayerEmbedderModel(
    const std::filesystem::path& path) {
  flatbuffers::FlatBufferBuilder builder;
  auto model_type = schema::CreateKeyValuePair(
      builder, "model_type",
      TfLiteModelTypeToWireString(
          proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER));
  auto items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{model_type});
  auto section = schema::CreateSectionObject(
      builder, items, /*begin_offset=*/kLiteRtLmPrefixSize,
      /*end_offset=*/1 << 20, schema::AnySectionDataType_TFLiteModel);
  auto section_metadata = schema::CreateSectionMetadata(
      builder,
      builder.CreateVector(
          std::vector<flatbuffers::Offset<schema::SectionObject>>{section}));
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);
  builder.Finish(metadata);

  std::ofstream file(path, std::ios::binary);
  if (!file.good()) {
    return absl::InternalError("Failed to open test model file for writing.");
  }
  file.write("LITERTLM", 8);
  const uint32_t major_version = 1;
  const uint32_t minor_version = 0;
  const uint32_t patch_version = 0;
  const uint32_t padding = 0;
  file.write(reinterpret_cast<const char*>(&major_version), 4);
  file.write(reinterpret_cast<const char*>(&minor_version), 4);
  file.write(reinterpret_cast<const char*>(&patch_version), 4);
  file.write(reinterpret_cast<const char*>(&padding), 4);
  const uint64_t header_end = kLiteRtLmPrefixSize + builder.GetSize();
  file.write(reinterpret_cast<const char*>(&header_end), 8);
  file.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),
             builder.GetSize());
  if (!file.good()) {
    return absl::InternalError("Failed to write test model file.");
  }
  return absl::OkStatus();
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     InitializeEmbeddingLookupsFailsWhenPerLayerEmbedderCannotBeMapped) {
  const auto model_path = std::filesystem::path(::testing::TempDir()) /
                          "truncated_per_layer_embedder.litertlm";
  ASSERT_OK(WriteTruncatedPerLayerEmbedderModel(model_path));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       BuildLiteRtCompiledModelResources(model_assets));

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  std::unique_ptr<EmbeddingLookupManager> embedding_lookup;
  std::unique_ptr<EmbeddingLookupManager> per_layer_embedding_lookup;
  // The per-layer embedder section exists but cannot be mapped, so executor
  // creation must fail instead of silently running without it.
  EXPECT_THAT(
      InitializeEmbeddingLookups(env, *model_resources, embedding_lookup,
                                 per_layer_embedding_lookup),
      StatusIs(absl::StatusCode::kInternal));
  EXPECT_EQ(per_layer_embedding_lookup, nullptr);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     InitializeEmbeddingLookupsSkipsAbsentEmbedders) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       BuildLiteRtCompiledModelResources(model_assets));

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  std::unique_ptr<EmbeddingLookupManager> embedding_lookup;
  std::unique_ptr<EmbeddingLookupManager> per_layer_embedding_lookup;
  // Embedder sections that are genuinely absent are optional.
  EXPECT_OK(InitializeEmbeddingLookups(env, *model_resources, embedding_lookup,
                                       per_layer_embedding_lookup));
  EXPECT_EQ(embedding_lookup, nullptr);
  EXPECT_EQ(per_layer_embedding_lookup, nullptr);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     AotNpuOverrideEnablesFileBackedLoading) {
  const auto source_model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(auto source_file,
                       ScopedFile::Open(source_model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto source_loader,
                       LitertLmLoader::Create(std::move(source_file)));
  auto model_buffer =
      source_loader->GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE);
  ASSERT_GT(model_buffer.Size(), 0);

  const auto aot_model_path = std::filesystem::path(::testing::TempDir()) /
                              "aot_file_backed_override.litertlm";
  WriteAotTestModel(aot_model_path, model_buffer);
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(aot_model_path.string()));

  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      BuildLiteRtCompiledModelResources(
          model_assets, /*enable_file_backed_model_loading=*/false,
          /*enable_file_backed_for_aot_npu=*/true));
  ASSERT_OK_AND_ASSIGN(const auto* model,
                       model_resources->GetTFLiteModel(
                           proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  EXPECT_TRUE(IsFileBacked(*model));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GenericNpuOverrideKeepsBufferBackedLoading) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));

  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      BuildLiteRtCompiledModelResources(
          model_assets, /*enable_file_backed_model_loading=*/false,
          /*enable_file_backed_for_aot_npu=*/true));
  ASSERT_OK_AND_ASSIGN(const auto* model,
                       model_resources->GetTFLiteModel(
                           proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  EXPECT_FALSE(IsFileBacked(*model));
}

#if defined(_WIN32)
// The protection that the file view holding the prefill and decode model of
// `model_resources` was mapped with: PAGE_READONLY or PAGE_WRITECOPY.
DWORD ModelFileViewProtection(ModelResources& model_resources) {
  const auto model_buffer = model_resources.GetTFLiteModelBuffer(
      proto::LlmMetadata::TF_LITE_PREFILL_DECODE);
  MEMORY_BASIC_INFORMATION region{};
  if (!model_buffer.ok() ||
      VirtualQuery(model_buffer->data(), &region, sizeof(region)) !=
          sizeof(region) ||
      region.Type != MEM_MAPPED) {
    ADD_FAILURE() << "The model is not in a view of the model file.";
    return 0;
  }
  return region.AllocationProtect;
}

// On Windows an NPU run maps the whole file as one view. Windows charges a
// copy-on-write view its whole size against the commit limit when it is
// mapped, so the view is read-only.
TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     NpuMapsTheModelFileReadOnlyOnWindows) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));

  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      BuildLiteRtCompiledModelResources(
          model_assets, /*enable_file_backed_model_loading=*/false,
          /*enable_file_backed_for_aot_npu=*/true));
  EXPECT_EQ(ModelFileViewProtection(*model_resources), PAGE_READONLY);
}
#endif  // defined(_WIN32)

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     BuildModelResourcesTaskBundleFromScopedFile) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.task";
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));

  auto model_assets =
      ModelAssets::Create(std::make_shared<ScopedFile>(std::move(model_file)));
  ASSERT_OK(model_assets);

  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       BuildLiteRtCompiledModelResources(*model_assets));
  ASSERT_NE(model_resources, nullptr);
  ASSERT_OK(model_resources->GetTFLiteModel(
      proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     BuildModelResourcesTaskBundleFromMmapFile) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.task";
  ASSERT_OK_AND_ASSIGN(auto mmap_file,
                       MemoryMappedFile::Create(model_path.string()));
  auto model_assets = ModelAssets::Create(std::move(mmap_file));
  ASSERT_OK(model_assets);

  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       BuildLiteRtCompiledModelResources(*model_assets));
  ASSERT_NE(model_resources, nullptr);
  ASSERT_OK(model_resources->GetTFLiteModel(
      proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     BuildModelResourcesLitertLmFromMmapFile) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  ASSERT_OK_AND_ASSIGN(auto mmap_file,
                       MemoryMappedFile::Create(model_path.string()));
  auto model_assets = ModelAssets::Create(std::move(mmap_file));
  ASSERT_OK(model_assets);

  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       BuildLiteRtCompiledModelResources(*model_assets));
  ASSERT_NE(model_resources, nullptr);
  ASSERT_OK(model_resources->GetTFLiteModel(
      proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetCpuCacheOptions_WithScopedFile) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto cpu_options, ::litert::CpuOptions::Create());

  std::string test_file_path =
      (std::filesystem::path(::testing::TempDir()) / "cpu_cache_test.bin")
          .string();
  {
    std::ofstream touch_file(test_file_path);
  }
  ASSERT_OK_AND_ASSIGN(auto scoped_file,
                       ScopedFile::OpenWritable(test_file_path));
  auto scoped_file_ptr = std::make_shared<ScopedFile>(std::move(scoped_file));

  std::variant<std::string, std::shared_ptr<litert::lm::ScopedFile>>
      weight_cache = scoped_file_ptr;
  ASSERT_OK(SetCpuCacheOptions(weight_cache, "test_prefix", cpu_options));

  auto fd_expected = cpu_options.GetXNNPackWeightCacheFileDescriptor();
  ASSERT_TRUE(fd_expected.HasValue());
  EXPECT_GT(fd_expected.Value(), 0);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetCpuCacheOptions_WithWeightCacheFile) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto cpu_options, ::litert::CpuOptions::Create());

  std::variant<std::string, std::shared_ptr<litert::lm::ScopedFile>>
      weight_cache = "weight_cache.bin";
  ASSERT_OK(SetCpuCacheOptions(weight_cache, "test_prefix", cpu_options));

  auto path_expected = cpu_options.GetXNNPackWeightCachePath();
  ASSERT_TRUE(path_expected.HasValue());
  EXPECT_EQ(path_expected.Value(), "weight_cache.bin");
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, SetCpuCacheOptions_WithoutCache) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto cpu_options, ::litert::CpuOptions::Create());

  ASSERT_OK(SetCpuCacheOptions(absl::NotFoundError("No cache file"),
                               "test_prefix", cpu_options));

  auto path_expected = cpu_options.GetXNNPackWeightCachePath();
  ASSERT_TRUE(path_expected.HasValue());
  EXPECT_TRUE(path_expected.Value().empty());

  auto fd_expected = cpu_options.GetXNNPackWeightCacheFileDescriptor();
  ASSERT_TRUE(fd_expected.HasValue());
  EXPECT_EQ(fd_expected.Value(), -1);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, SetGpuCacheOptions_Nocache) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_options, ::litert::GpuOptions::Create());

  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.task";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));

  class StubExecutorSettings : public ExecutorSettingsBase {
   public:
    explicit StubExecutorSettings(const ModelAssets& model_assets)
        : ExecutorSettingsBase(model_assets) {}
  };
  StubExecutorSettings executor_settings(model_assets);
  executor_settings.SetCacheDir(":nocache");

  ASSERT_OK(SetGpuCacheOptions(
      executor_settings.GetWeightCacheFile(),
      executor_settings.GetProgramCacheFile(), "test_key", "test_prefix",
      /*cache_compiled_shaders_only=*/false, gpu_options));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, GetGpuModelCacheData_Nocache) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.task";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));

  class StubExecutorSettings : public ExecutorSettingsBase {
   public:
    explicit StubExecutorSettings(const ModelAssets& model_assets)
        : ExecutorSettingsBase(model_assets) {}
  };
  StubExecutorSettings executor_settings(model_assets);
  executor_settings.SetCacheDir(":nocache");

  ASSERT_OK_AND_ASSIGN(auto cache_data,
                       GetGpuModelCacheData(executor_settings, "test_cache"));
  EXPECT_FALSE(cache_data.program_cache_file.ok());
  EXPECT_FALSE(cache_data.weight_cache_file.ok());
  EXPECT_TRUE(cache_data.cache_key.empty());
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, GetGpuModelCacheData_WithCache) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.task";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));

  class StubExecutorSettings : public ExecutorSettingsBase {
   public:
    explicit StubExecutorSettings(const ModelAssets& model_assets)
        : ExecutorSettingsBase(model_assets) {}
  };
  StubExecutorSettings executor_settings(model_assets);
  executor_settings.SetCacheDir("/dummy/cache/dir");

  // Create dummy scoped files to use as cache.
  std::string temp_prog_cache =
      (std::filesystem::path(::testing::TempDir()) / "prog_cache.bin").string();
  std::string temp_weight_cache =
      (std::filesystem::path(::testing::TempDir()) / "weight_cache.bin")
          .string();
  {
    std::ofstream touch1(temp_prog_cache);
    std::ofstream touch2(temp_weight_cache);
  }

  ASSERT_OK_AND_ASSIGN(auto prog_file,
                       ScopedFile::OpenWritable(temp_prog_cache));
  ASSERT_OK_AND_ASSIGN(auto weight_file,
                       ScopedFile::OpenWritable(temp_weight_cache));

  auto prog_file_ptr = std::make_shared<ScopedFile>(std::move(prog_file));
  auto weight_file_ptr = std::make_shared<ScopedFile>(std::move(weight_file));

  executor_settings.SetScopedProgramCacheFile(prog_file_ptr);
  executor_settings.SetScopedCacheFile(weight_file_ptr);

  ASSERT_OK_AND_ASSIGN(
      auto cache_data,
      GetGpuModelCacheData(executor_settings, /*cache_name=*/""));

  ASSERT_OK(cache_data.program_cache_file);
  ASSERT_OK(cache_data.weight_cache_file);

  EXPECT_EQ(
      std::get<std::shared_ptr<ScopedFile>>(*cache_data.program_cache_file),
      prog_file_ptr);
  EXPECT_EQ(
      std::get<std::shared_ptr<ScopedFile>>(*cache_data.weight_cache_file),
      weight_file_ptr);

  ASSERT_OK_AND_ASSIGN(std::string expected_metadata_id,
                       GetFileCacheIdentifier(model_path.string()));
  std::string expected_cache_key =
      absl::StrCat("test_lm.task", "_", expected_metadata_id);
  EXPECT_EQ(cache_data.cache_key, expected_cache_key);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest, GetGpuModelCacheData_WithFd) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.task";
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));

  ASSERT_OK_AND_ASSIGN(std::string expected_metadata_id,
                       GetFileCacheIdentifier(model_file));

  ASSERT_OK_AND_ASSIGN(
      auto model_assets,
      ModelAssets::Create(std::make_shared<ScopedFile>(std::move(model_file))));

  class StubExecutorSettings : public ExecutorSettingsBase {
   public:
    explicit StubExecutorSettings(const ModelAssets& model_assets)
        : ExecutorSettingsBase(model_assets) {}
  };
  StubExecutorSettings executor_settings(model_assets);
  executor_settings.SetCacheDir("/dummy/cache/dir");

  // Create dummy scoped files to use as cache.
  std::string temp_program_cache =
      (std::filesystem::path(::testing::TempDir()) / "program_cache.bin")
          .string();
  std::string temp_weight_cache =
      (std::filesystem::path(::testing::TempDir()) / "weight_cache.bin")
          .string();
  {
    std::ofstream touch1(temp_program_cache);
    std::ofstream touch2(temp_weight_cache);
  }

  ASSERT_OK_AND_ASSIGN(auto program_cache_file,
                       ScopedFile::OpenWritable(temp_program_cache));
  ASSERT_OK_AND_ASSIGN(auto weight_cache_file,
                       ScopedFile::OpenWritable(temp_weight_cache));

  auto program_cache_file_ptr =
      std::make_shared<ScopedFile>(std::move(program_cache_file));
  auto weight_cache_file_ptr =
      std::make_shared<ScopedFile>(std::move(weight_cache_file));

  executor_settings.SetScopedProgramCacheFile(program_cache_file_ptr);
  executor_settings.SetScopedCacheFile(weight_cache_file_ptr);

  ASSERT_OK_AND_ASSIGN(
      auto cache_data,
      GetGpuModelCacheData(executor_settings, /*cache_name=*/""));

  ASSERT_OK(cache_data.program_cache_file);
  ASSERT_OK(cache_data.weight_cache_file);

  EXPECT_EQ(
      std::get<std::shared_ptr<ScopedFile>>(*cache_data.program_cache_file),
      program_cache_file_ptr);
  EXPECT_EQ(
      std::get<std::shared_ptr<ScopedFile>>(*cache_data.weight_cache_file),
      weight_cache_file_ptr);

  std::string expected_cache_key = absl::StrCat("fd_", expected_metadata_id);
  EXPECT_EQ(cache_data.cache_key, expected_cache_key);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetGpuModelCacheData_UnresolvablePathFallsBackToFd) {
  // Back the model with a real file (for a valid fd), but reference it by a
  // path that cannot be resolved via stat() -- this mimics the sandboxed
  // AiCoreIsolatedService, where the model is a virtual/relative MDD path.
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.task";
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(std::string expected_metadata_id,
                       GetFileCacheIdentifier(model_file));

  constexpr absl::string_view kUnresolvablePath =
      "/nonexistent/dir/virtual_model.task";
  ASSERT_OK_AND_ASSIGN(
      auto model_assets,
      ModelAssets::Create(std::make_shared<ScopedFile>(std::move(model_file)),
                          kUnresolvablePath));

  class StubExecutorSettings : public ExecutorSettingsBase {
   public:
    explicit StubExecutorSettings(const ModelAssets& model_assets)
        : ExecutorSettingsBase(model_assets) {}
  };
  StubExecutorSettings executor_settings(model_assets);
  executor_settings.SetCacheDir("/dummy/cache/dir");

  // Provide valid cache fds so a cache key is generated.
  std::string temp_program_cache =
      (std::filesystem::path(::testing::TempDir()) / "fb_program_cache.bin")
          .string();
  std::string temp_weight_cache =
      (std::filesystem::path(::testing::TempDir()) / "fb_weight_cache.bin")
          .string();
  {
    std::ofstream touch1(temp_program_cache);
    std::ofstream touch2(temp_weight_cache);
  }
  ASSERT_OK_AND_ASSIGN(auto program_cache_file,
                       ScopedFile::OpenWritable(temp_program_cache));
  ASSERT_OK_AND_ASSIGN(auto weight_cache_file,
                       ScopedFile::OpenWritable(temp_weight_cache));
  executor_settings.SetScopedProgramCacheFile(
      std::make_shared<ScopedFile>(std::move(program_cache_file)));
  executor_settings.SetScopedCacheFile(
      std::make_shared<ScopedFile>(std::move(weight_cache_file)));

  ASSERT_OK_AND_ASSIGN(
      auto cache_data,
      GetGpuModelCacheData(executor_settings, /*cache_name=*/""));

  // The key falls back to the fd-based identifier while keeping the
  // (unresolvable) path's basename.
  std::string expected_cache_key =
      absl::StrCat("virtual_model.task", "_", expected_metadata_id);
  EXPECT_EQ(cache_data.cache_key, expected_cache_key);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetGpuModelCacheData_UnresolvablePathNoFdReturnsError) {
  constexpr absl::string_view kUnresolvablePath =
      "/nonexistent/dir/virtual_model.task";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(kUnresolvablePath));

  class StubExecutorSettings : public ExecutorSettingsBase {
   public:
    explicit StubExecutorSettings(const ModelAssets& model_assets)
        : ExecutorSettingsBase(model_assets) {}
  };
  StubExecutorSettings executor_settings(model_assets);
  executor_settings.SetCacheDir("/dummy/cache/dir");

  // No model fd is available, so the original unresolvable-path error is
  // propagated instead of being masked.
  auto cache_data = GetGpuModelCacheData(executor_settings, "test_cache");
  EXPECT_FALSE(cache_data.ok());
  EXPECT_EQ(cache_data.status().code(), absl::StatusCode::kInternal);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetGpuModelCacheData_ResolvablePathPrefersPathOverFd) {
  // Provide BOTH a resolvable path and a valid fd. The cache key must be
  // derived from the path identifier -- a regression guard ensuring the path
  // remains preferred (no fd-first reordering that would change existing keys).
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.task";
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto model_assets,
      ModelAssets::Create(std::make_shared<ScopedFile>(std::move(model_file)),
                          model_path.string()));

  class StubExecutorSettings : public ExecutorSettingsBase {
   public:
    explicit StubExecutorSettings(const ModelAssets& model_assets)
        : ExecutorSettingsBase(model_assets) {}
  };
  StubExecutorSettings executor_settings(model_assets);
  executor_settings.SetCacheDir("/dummy/cache/dir");

  std::string temp_program_cache =
      (std::filesystem::path(::testing::TempDir()) / "rp_program_cache.bin")
          .string();
  std::string temp_weight_cache =
      (std::filesystem::path(::testing::TempDir()) / "rp_weight_cache.bin")
          .string();
  {
    std::ofstream touch1(temp_program_cache);
    std::ofstream touch2(temp_weight_cache);
  }
  ASSERT_OK_AND_ASSIGN(auto program_cache_file,
                       ScopedFile::OpenWritable(temp_program_cache));
  ASSERT_OK_AND_ASSIGN(auto weight_cache_file,
                       ScopedFile::OpenWritable(temp_weight_cache));
  executor_settings.SetScopedProgramCacheFile(
      std::make_shared<ScopedFile>(std::move(program_cache_file)));
  executor_settings.SetScopedCacheFile(
      std::make_shared<ScopedFile>(std::move(weight_cache_file)));

  ASSERT_OK_AND_ASSIGN(
      auto cache_data,
      GetGpuModelCacheData(executor_settings, /*cache_name=*/""));

  ASSERT_OK_AND_ASSIGN(std::string expected_metadata_id,
                       GetFileCacheIdentifier(model_path.string()));
  std::string expected_cache_key =
      absl::StrCat("test_lm.task", "_", expected_metadata_id);
  EXPECT_EQ(cache_data.cache_key, expected_cache_key);
}

ModelAssets CreateDummyModelAssets() {
  absl::StatusOr<ModelAssets> assets = ModelAssets::Create("dummy_path");
  if (!assets.ok()) {
    std::abort();
  }
  return *std::move(assets);
}

class DummyExecutorSettings : public ExecutorSettingsBase {
 public:
  DummyExecutorSettings() : ExecutorSettingsBase(CreateDummyModelAssets()) {}
};

LiteRtDelegatePrecision GetGpuPrecision(const litert::GpuOptions& gpu_options) {
  LiteRtDelegatePrecision precision;
  EXPECT_EQ(LrtGetGpuAcceleratorCompilationOptionsPrecision(&precision,
                                                            gpu_options.Get()),
            kLiteRtStatusOk);
  return precision;
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetCpuOptions_ConfigureSuccessfully) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto cpu_options, litert::CpuOptions::Create());
  EXPECT_OK(SetCpuOptions(cpu_options, 8));
}

#if !defined(LITERT_DISABLE_NPU)
TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetNpuOptions_MapsPerformanceModeToVendorOptions) {
  using QualcommPerfMode = qualcomm::QualcommOptions::HtpPerformanceMode;
  using GoogleTensorPerfMode =
      google_tensor::GoogleTensorOptions::PerformanceMode;
  struct TestCase {
    NpuPerformanceMode mode;
    QualcommPerfMode expected_qualcomm_mode;
    GoogleTensorPerfMode expected_google_tensor_mode;
  };
  const TestCase kTestCases[] = {
      {NpuPerformanceMode::kExtremePowerSaver,
       QualcommPerfMode::kExtremePowerSaver,
       GoogleTensorPerfMode::kExtremePowerSaver},
      {NpuPerformanceMode::kPowerSaver, QualcommPerfMode::kPowerSaver,
       GoogleTensorPerfMode::kPowerSaver},
      {NpuPerformanceMode::kBalanced, QualcommPerfMode::kBalanced,
       GoogleTensorPerfMode::kBalanced},
      {NpuPerformanceMode::kHighPerformance, QualcommPerfMode::kHighPerformance,
       GoogleTensorPerfMode::kHighPerformance},
      {NpuPerformanceMode::kSustainedHighPerformance,
       QualcommPerfMode::kSustainedHighPerformance,
       GoogleTensorPerfMode::kSustainedPerformance},
      {NpuPerformanceMode::kBurst, QualcommPerfMode::kBurst,
       GoogleTensorPerfMode::kBurst},
  };
  for (const TestCase& test_case : kTestCases) {
    SCOPED_TRACE(::testing::Message() << "mode: " << test_case.mode);
    LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
    EXPECT_OK(SetNpuOptions({.performance_mode = test_case.mode}, options));

    auto qualcomm_options = options.GetOptions<qualcomm::QualcommOptions>();
    ASSERT_TRUE(qualcomm_options.HasValue());
    EXPECT_EQ(qualcomm_options.Value().GetHtpPerformanceMode(),
              test_case.expected_qualcomm_mode);

    auto google_tensor_options =
        options.GetOptions<google_tensor::GoogleTensorOptions>();
    ASSERT_TRUE(google_tensor_options.HasValue());
    EXPECT_EQ(google_tensor_options.Value().GetPerformanceMode(),
              test_case.expected_google_tensor_mode);
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetNpuOptions_VendorDefaultPerformanceModeLeavesOptionsUnset) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
  EXPECT_OK(SetNpuOptions(
      {.performance_mode = NpuPerformanceMode::kVendorDefault}, options));

  auto qualcomm_options = options.GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qualcomm_options.HasValue());
  EXPECT_EQ(qualcomm_options.Value().GetHtpPerformanceMode(),
            qualcomm::QualcommOptions::HtpPerformanceMode::kDefault);
}
TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetNpuOptions_MapsPerformanceControlToQualcommPerfCtrlMode) {
  using PerfCtrlMode = qualcomm::QualcommOptions::HtpPerfCtrlMode;
  {
    LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
    EXPECT_OK(SetNpuOptions(NpuOptions{}, options));
    auto qualcomm_options = options.GetOptions<qualcomm::QualcommOptions>();
    ASSERT_TRUE(qualcomm_options.HasValue());
    EXPECT_EQ(qualcomm_options.Value().GetHtpPerfCtrlMode(),
              PerfCtrlMode::kManual);
  }
  {
    LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
    EXPECT_OK(SetNpuOptions(
        {.performance_control = NpuPerformanceControl::kPerInference},
        options));
    auto qualcomm_options = options.GetOptions<qualcomm::QualcommOptions>();
    ASSERT_TRUE(qualcomm_options.HasValue());
    EXPECT_EQ(qualcomm_options.Value().GetHtpPerfCtrlMode(),
              PerfCtrlMode::kAuto);
    // The performance mode is applied independently.
    EXPECT_EQ(qualcomm_options.Value().GetHtpPerformanceMode(),
              qualcomm::QualcommOptions::HtpPerformanceMode::kBurst);
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetNpuOptions_MapsQualcommHtpContextInitAcceleration) {
  {
    LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
    EXPECT_OK(SetNpuOptions(NpuOptions{}, options));
    auto qualcomm_options = options.GetOptions<qualcomm::QualcommOptions>();
    ASSERT_TRUE(qualcomm_options.HasValue());
    EXPECT_FALSE(qualcomm_options.Value().GetHtpContextInitAcceleration());
  }
  {
    LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
    EXPECT_OK(SetNpuOptions(
        {.qualcomm_options = {.htp_context_init_acceleration = true}},
        options));
    auto qualcomm_options = options.GetOptions<qualcomm::QualcommOptions>();
    ASSERT_TRUE(qualcomm_options.HasValue());
    EXPECT_TRUE(qualcomm_options.Value().GetHtpContextInitAcceleration());
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetQualcommNpuOptions_DoesNotTouchGoogleTensorOptions) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
  EXPECT_OK(SetQualcommNpuOptions(
      {.performance_mode = NpuPerformanceMode::kBurst,
       .qualcomm_options = {.htp_context_init_acceleration = true}},
      options));
  auto qualcomm_options = options.GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qualcomm_options.HasValue());
  EXPECT_EQ(qualcomm_options.Value().GetHtpPerformanceMode(),
            qualcomm::QualcommOptions::HtpPerformanceMode::kBurst);
  EXPECT_TRUE(qualcomm_options.Value().GetHtpContextInitAcceleration());
  auto google_tensor_options =
      options.GetOptions<google_tensor::GoogleTensorOptions>();
  ASSERT_TRUE(google_tensor_options.HasValue());
  EXPECT_EQ(google_tensor_options.Value().GetPerformanceMode(),
            google_tensor::GoogleTensorOptions::PerformanceMode::kBalanced);
}

struct MediatekSdkVersionTestCase {
  std::string test_name;
  MediatekSdkVersion input_version;
  mediatek::MediatekOptions::NeronSDKVersion expected_version;
};

class LlmLiteRTCompiledModelExecutorMediatekSdkVersionTest
    : public TestWithParam<MediatekSdkVersionTestCase> {};

TEST_P(LlmLiteRTCompiledModelExecutorMediatekSdkVersionTest,
       SetNpuOptionsMapsMediatekSdkVersion) {
  const MediatekSdkVersionTestCase& test_case = GetParam();
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
  EXPECT_OK(SetNpuOptions(
      {.mediatek_options = {.sdk_version = test_case.input_version}}, options));
  auto mediatek_options = options.GetOptions<mediatek::MediatekOptions>();
  ASSERT_TRUE(mediatek_options.HasValue());
  EXPECT_EQ(mediatek_options.Value().GetNeronSDKVersionType(),
            test_case.expected_version);
}

INSTANTIATE_TEST_SUITE_P(
    MediatekSdkVersions, LlmLiteRTCompiledModelExecutorMediatekSdkVersionTest,
    Values(
        MediatekSdkVersionTestCase{
            "Default", MediatekSdkVersion::kDefault,
            mediatek::MediatekOptions::NeronSDKVersion::kVersion8},
        MediatekSdkVersionTestCase{
            "V7", MediatekSdkVersion::kVersion7,
            mediatek::MediatekOptions::NeronSDKVersion::kVersion7},
        MediatekSdkVersionTestCase{
            "V8", MediatekSdkVersion::kVersion8,
            mediatek::MediatekOptions::NeronSDKVersion::kVersion8},
        MediatekSdkVersionTestCase{
            "V9", MediatekSdkVersion::kVersion9,
            mediatek::MediatekOptions::NeronSDKVersion::kVersion9}),
    [](const TestParamInfo<MediatekSdkVersionTestCase>& info) {
      return info.param.test_name;
    });
#endif  // !defined(LITERT_DISABLE_NPU)

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetCommonGpuOptions_SetsAllCommonOptions) {
  DummyExecutorSettings executor_settings;
  LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_options, litert::GpuOptions::Create());

  EXPECT_OK(SetCommonGpuOptions(executor_settings, gpu_options));

  bool constant_sharing = false;
  EXPECT_EQ(LrtGetGpuOptionsConstantTensorsSharing(&constant_sharing,
                                                   gpu_options.Get()),
            kLiteRtStatusOk);
  EXPECT_TRUE(constant_sharing);

  bool madvise = false;
  EXPECT_EQ(LrtGetGpuAcceleratorCompilationOptionsMadviseOriginalSharedTensors(
                &madvise, gpu_options.Get()),
            kLiteRtStatusOk);
  EXPECT_TRUE(madvise);

  bool convert_weights = false;
  EXPECT_EQ(LrtGetGpuAcceleratorRuntimeOptionsConvertWeightsOnGpu(
                &convert_weights, gpu_options.Get()),
            kLiteRtStatusOk);
  EXPECT_TRUE(convert_weights);

  bool use_ir_model = true;
  EXPECT_EQ(LrtGetGpuOptionsUseIrModel(&use_ir_model, gpu_options.Get()),
            kLiteRtStatusOk);
  EXPECT_FALSE(use_ir_model);

  executor_settings.SetUseIrModel(true);
  EXPECT_OK(SetCommonGpuOptions(executor_settings, gpu_options));
  EXPECT_EQ(LrtGetGpuOptionsUseIrModel(&use_ir_model, gpu_options.Get()),
            kLiteRtStatusOk);
  EXPECT_TRUE(use_ir_model);

  bool prefer_texture = false;
  EXPECT_EQ(LrtGetGpuAcceleratorCompilationOptionsPreferTextureWeights(
                &prefer_texture, gpu_options.Get()),
            kLiteRtStatusOk);
#if defined(__APPLE__)
  EXPECT_FALSE(prefer_texture);
  bool use_metal_argument_buffers = true;
  EXPECT_EQ(LrtGetGpuOptionsUseMetalArgumentBuffers(&use_metal_argument_buffers,
                                                    gpu_options.Get()),
            kLiteRtStatusOk);
  EXPECT_FALSE(use_metal_argument_buffers);
#else
  EXPECT_TRUE(prefer_texture);
  bool use_metal_argument_buffers = true;
  EXPECT_EQ(LrtGetGpuOptionsUseMetalArgumentBuffers(&use_metal_argument_buffers,
                                                    gpu_options.Get()),
            kLiteRtStatusErrorNotFound);
#endif
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetCommonGpuOptions_DefaultAndFallbackPrecisions) {
  DummyExecutorSettings executor_settings;

  // Without fallback_activation_data_type specified, defaults to FLOAT32.
  {
    LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_options, litert::GpuOptions::Create());
    EXPECT_OK(SetCommonGpuOptions(executor_settings, gpu_options));
    EXPECT_EQ(GetGpuPrecision(gpu_options), kLiteRtDelegatePrecisionFp32);
  }

  // With FLOAT32 fallback specified, configures kFp32.
  {
    LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_options, litert::GpuOptions::Create());
    EXPECT_OK(SetCommonGpuOptions(executor_settings, gpu_options,
                                  ActivationDataType::FLOAT32));
    EXPECT_EQ(GetGpuPrecision(gpu_options), kLiteRtDelegatePrecisionFp32);
  }

  // With FLOAT16, INT16, and INT8 fallback specified, configures kFp16.
  {
    LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_options, litert::GpuOptions::Create());
    EXPECT_OK(SetCommonGpuOptions(executor_settings, gpu_options,
                                  ActivationDataType::FLOAT16));
    EXPECT_EQ(GetGpuPrecision(gpu_options), kLiteRtDelegatePrecisionFp16);
  }
  {
    LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_options, litert::GpuOptions::Create());
    EXPECT_OK(SetCommonGpuOptions(executor_settings, gpu_options,
                                  ActivationDataType::INT16));
    EXPECT_EQ(GetGpuPrecision(gpu_options), kLiteRtDelegatePrecisionFp16);
  }
  {
    LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_options, litert::GpuOptions::Create());
    EXPECT_OK(SetCommonGpuOptions(executor_settings, gpu_options,
                                  ActivationDataType::INT8));
    EXPECT_EQ(GetGpuPrecision(gpu_options), kLiteRtDelegatePrecisionFp16);
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetCommonGpuOptions_ExplicitActivationPrecisionOverride) {
  DummyExecutorSettings executor_settings;

  // Explicit FLOAT32 overrides fallback of FLOAT16/INT8.
  {
    LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_options, litert::GpuOptions::Create());
    executor_settings.SetActivationDataType(ActivationDataType::FLOAT32);
    EXPECT_OK(SetCommonGpuOptions(executor_settings, gpu_options,
                                  ActivationDataType::FLOAT16));
    EXPECT_EQ(GetGpuPrecision(gpu_options), kLiteRtDelegatePrecisionFp32);
  }

  // Explicit INT8 or FLOAT16 overrides fallback of FLOAT32.
  {
    LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_options, litert::GpuOptions::Create());
    executor_settings.SetActivationDataType(ActivationDataType::INT8);
    EXPECT_OK(SetCommonGpuOptions(executor_settings, gpu_options,
                                  ActivationDataType::FLOAT32));
    EXPECT_EQ(GetGpuPrecision(gpu_options), kLiteRtDelegatePrecisionFp16);
  }
  {
    LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_options, litert::GpuOptions::Create());
    executor_settings.SetActivationDataType(ActivationDataType::FLOAT16);
    EXPECT_OK(SetCommonGpuOptions(executor_settings, gpu_options,
                                  ActivationDataType::FLOAT32));
    EXPECT_EQ(GetGpuPrecision(gpu_options), kLiteRtDelegatePrecisionFp16);
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetCommonGpuOptions_MixedPrecisionOverride) {
  DummyExecutorSettings executor_settings;
  executor_settings.SetEnableMixedPrecision(true);

  for (auto type : {std::optional<ActivationDataType>(),
                    std::optional{ActivationDataType::FLOAT16},
                    std::optional{ActivationDataType::FLOAT32}}) {
    if (type) executor_settings.SetActivationDataType(*type);
    LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_options, litert::GpuOptions::Create());
    ASSERT_OK(SetCommonGpuOptions(executor_settings, gpu_options,
                                  ActivationDataType::FLOAT16));
    EXPECT_EQ(GetGpuPrecision(gpu_options), kLiteRtDelegatePrecisionFp32);
  }
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetCommonGpuOptions_ExplicitFp16Fp32Accum) {
  DummyExecutorSettings settings;
  ASSERT_OK(settings.SetBackend(Backend::GPU));
  ASSERT_OK(settings.ApplyActivationPreference("fp16_fp32_accum"));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::GpuOptions::Create());
  ASSERT_OK(SetCommonGpuOptions(settings, options));
  EXPECT_EQ(GetGpuPrecision(options),
            kLiteRtDelegatePrecisionFp16WithFp32Accum);

  settings.SetEnableMixedPrecision(true);
  ASSERT_OK(SetCommonGpuOptions(settings, options));
  EXPECT_EQ(GetGpuPrecision(options), kLiteRtDelegatePrecisionFp32);
  settings.SetEnableMixedPrecision(false);
  settings.SetActivationDataType(ActivationDataType::FLOAT32);
  ASSERT_OK(SetCommonGpuOptions(settings, options));
  EXPECT_EQ(GetGpuPrecision(options), kLiteRtDelegatePrecisionFp32);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     ApplyActivationPreferenceIgnoresCase) {
  DummyExecutorSettings accum;
  ASSERT_OK(accum.SetBackend(Backend::GPU));
  ASSERT_OK(accum.ApplyActivationPreference("FP16_FP32_ACCUM"));
  EXPECT_TRUE(accum.UsesGpuFp16WithFp32Accum());

  DummyExecutorSettings mixed;
  ASSERT_OK(mixed.ApplyActivationPreference("FP32_FP16"));
  EXPECT_EQ(mixed.GetActivationDataType(), ActivationDataType::FLOAT32);
  EXPECT_TRUE(mixed.IsMixedPrecisionEnabled());
}

// A fake ModelResources whose weight-section lookup and backing file can be
// configured per test. Only the members exercised by GetExternalWeightResources
// are meaningful; all other lookups return errors.
class FakeExternalWeightModelResources : public ModelResources {
 public:
  FakeExternalWeightModelResources(
      absl::StatusOr<std::pair<size_t, size_t>> section_offset,
      std::optional<ScopedFile> scoped_file)
      : section_offset_(std::move(section_offset)),
        scoped_file_(std::move(scoped_file)) {}
  ~FakeExternalWeightModelResources() override = default;

  // Serves `model_buffer` from GetTFLiteModelBuffer so that the external
  // buffer groups declared by the model drive the section lookup.
  void SetModelBuffer(std::string model_buffer) {
    model_buffer_ = std::move(model_buffer);
  }

  // Registers a TFLite model and its raw buffer for a given model type.
  void SetModel(proto::LlmMetadata::TfLiteModelType model_type,
                const litert::Model* model, std::string model_buffer) {
    models_[model_type] = model;
    model_buffers_[model_type] = std::move(model_buffer);
  }

  // Registers the TFLiteWeights section of another model type. Model types
  // without a registered section use the constructor's `section_offset`.
  void SetWeightsSection(proto::LlmMetadata::TfLiteModelType model_type,
                         std::pair<size_t, size_t> offsets) {
    weights_sections_[model_type] = offsets;
  }

  using ModelResources::HasTFLiteModel;
  bool HasTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return models_.contains(model_type);
  }

  absl::StatusOr<std::pair<size_t, size_t>> GetWeightsSectionOffset(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    if (const auto it = weights_sections_.find(model_type);
        it != weights_sections_.end()) {
      return it->second;
    }
    return section_offset_;
  }

  absl::StatusOr<std::reference_wrapper<ScopedFile>> GetScopedFile() override {
    if (!scoped_file_.has_value()) {
      return absl::UnimplementedError("No scoped file.");
    }
    return std::ref(*scoped_file_);
  }

  absl::StatusOr<const litert::Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    if (const auto it = models_.find(model_type); it != models_.end()) {
      return it->second;
    }
    return absl::UnimplementedError("Unimplemented");
  }

  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    if (const auto it = model_buffers_.find(model_type);
        it != model_buffers_.end()) {
      return absl::string_view(it->second);
    }
    if (!model_buffer_.has_value()) {
      return absl::UnimplementedError("Unimplemented");
    }
    return absl::string_view(*model_buffer_);
  }

  absl::StatusOr<FileRegion> GetTFLiteModelSectionFileRegion(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return absl::UnimplementedError("Unimplemented");
  }

  std::optional<std::string> GetTFLiteModelBackendConstraint(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return std::nullopt;
  }

  std::optional<std::string> GetTFLiteModelPreferActivationType(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return std::nullopt;
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("Unimplemented");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("Unimplemented");
  }

  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    return absl::UnimplementedError("Unimplemented");
  }

 private:
  absl::StatusOr<std::pair<size_t, size_t>> section_offset_;
  std::optional<ScopedFile> scoped_file_;
  std::optional<std::string> model_buffer_;
  absl::flat_hash_map<proto::LlmMetadata::TfLiteModelType, const litert::Model*>
      models_;
  absl::flat_hash_map<proto::LlmMetadata::TfLiteModelType, std::string>
      model_buffers_;
  absl::flat_hash_map<proto::LlmMetadata::TfLiteModelType,
                      std::pair<size_t, size_t>>
      weights_sections_;
};

// Serializes a minimal TFLite model that declares the given external buffer
// groups (and nothing else).
std::string BuildModelWithExternalBufferGroups(
    const std::vector<std::string>& group_names) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<tflite::ExternalBufferGroup>> groups;
  groups.reserve(group_names.size());
  for (const std::string& name : group_names) {
    groups.push_back(
        tflite::CreateExternalBufferGroup(builder, builder.CreateString(name)));
  }
  flatbuffers::Offset<
      flatbuffers::Vector<flatbuffers::Offset<tflite::ExternalBufferGroup>>>
      groups_vector;
  if (!groups.empty()) {
    groups_vector = builder.CreateVector(groups);
  }
  tflite::ModelBuilder model_builder(builder);
  model_builder.add_version(3);
  if (!groups.empty()) {
    model_builder.add_external_buffer_groups(groups_vector);
  }
  tflite::FinishModelBuffer(builder, model_builder.Finish());
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

// Returns the path to the shared test .task model.
std::string TestModelPath() {
  return (std::filesystem::path(::testing::SrcDir()) /
          "litert_lm/runtime/testdata/test_lm.task")
      .string();
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetExternalWeightResources_SectionNotFound) {
  // A missing section means the model simply has no external weights, so an
  // empty result (not an error) is expected.
  FakeExternalWeightModelResources resources(
      absl::NotFoundError("No weights section."), /*scoped_file=*/std::nullopt);

  ASSERT_OK_AND_ASSIGN(
      auto external_weights,
      GetExternalWeightResources(resources,
                                 proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  EXPECT_FALSE(external_weights.scoped_file.has_value());
  EXPECT_TRUE(external_weights.sections.empty());
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetExternalWeightResources_SectionUnimplemented) {
  // Resource formats that do not support external weight sections report
  // kUnimplemented, which is also treated as "no external weights".
  FakeExternalWeightModelResources resources(
      absl::UnimplementedError("Not supported."), /*scoped_file=*/std::nullopt);

  ASSERT_OK_AND_ASSIGN(
      auto external_weights,
      GetExternalWeightResources(resources,
                                 proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  EXPECT_FALSE(external_weights.scoped_file.has_value());
  EXPECT_TRUE(external_weights.sections.empty());
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetExternalWeightResources_SectionErrorPropagated) {
  // Any other lookup error is a real failure and must be surfaced.
  FakeExternalWeightModelResources resources(
      absl::InvalidArgumentError("Bad section."), /*scoped_file=*/std::nullopt);

  EXPECT_THAT(GetExternalWeightResources(
                  resources, proto::LlmMetadata::TF_LITE_PREFILL_DECODE),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetExternalWeightResources_SectionPresent) {
  ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(TestModelPath()));

  // The section spans the byte range [100, 250), i.e. offset 100, length 150.
  FakeExternalWeightModelResources resources(
      std::pair<size_t, size_t>(100, 250), std::move(scoped_file));

  ASSERT_OK_AND_ASSIGN(
      auto external_weights,
      GetExternalWeightResources(resources,
                                 proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  ASSERT_TRUE(external_weights.scoped_file.has_value());
  EXPECT_TRUE(external_weights.scoped_file->IsValid());
  ASSERT_TRUE(external_weights.sections.contains("tflite_weights"));
  const auto& section = external_weights.sections.at("tflite_weights");
  EXPECT_EQ(section.offset, 100);
  EXPECT_EQ(section.length, 150);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetExternalWeightResources_EmptySectionIsRejected) {
  ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(TestModelPath()));
  // A zero-length section cannot back any external weights, so it is rejected
  // instead of being bound (or silently dropped) at compilation time.
  FakeExternalWeightModelResources resources(
      std::pair<size_t, size_t>(100, 100), std::move(scoped_file));

  EXPECT_THAT(GetExternalWeightResources(
                  resources, proto::LlmMetadata::TF_LITE_PREFILL_DECODE),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("empty or invalid TFLiteWeights section")));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetExternalWeightResources_InvertedSectionIsRejected) {
  ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(TestModelPath()));
  FakeExternalWeightModelResources resources(
      std::pair<size_t, size_t>(250, 100), std::move(scoped_file));

  EXPECT_THAT(GetExternalWeightResources(
                  resources, proto::LlmMetadata::TF_LITE_PREFILL_DECODE),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("empty or invalid TFLiteWeights section")));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetExternalWeightResources_ModelWithoutExternalBuffersIgnoresSections) {
  ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(TestModelPath()));
  FakeExternalWeightModelResources resources(
      std::pair<size_t, size_t>(100, 250), std::move(scoped_file));
  // A model with embedded weights declares no external buffer groups, so no
  // section is attached even if the container happens to have one.
  resources.SetModelBuffer(BuildModelWithExternalBufferGroups({}));

  ASSERT_OK_AND_ASSIGN(
      auto external_weights,
      GetExternalWeightResources(resources,
                                 proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  EXPECT_FALSE(external_weights.scoped_file.has_value());
  EXPECT_TRUE(external_weights.sections.empty());
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetExternalWeightResources_MapsOtherModelWeightGroup) {
  ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(TestModelPath()));
  FakeExternalWeightModelResources resources(
      std::pair<size_t, size_t>(100, 250), std::move(scoped_file));
  // "tflite_weights" resolves to the model's own TFLiteWeights section and
  // "tflite_weights:<model_type>" to the TFLiteWeights section of that model.
  resources.SetModelBuffer(BuildModelWithExternalBufferGroups(
      {"tflite_weights", "tflite_weights:tf_lite_embedder"}));
  resources.SetWeightsSection(proto::LlmMetadata::TF_LITE_EMBEDDER,
                              {1000, 1600});

  ASSERT_OK_AND_ASSIGN(
      auto external_weights,
      GetExternalWeightResources(resources,
                                 proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  ASSERT_TRUE(external_weights.scoped_file.has_value());
  EXPECT_TRUE(external_weights.scoped_file->IsValid());
  ASSERT_EQ(external_weights.sections.size(), 2);
  EXPECT_EQ(external_weights.sections.at("tflite_weights").offset, 100);
  EXPECT_EQ(external_weights.sections.at("tflite_weights").length, 150);
  const auto& other =
      external_weights.sections.at("tflite_weights:tf_lite_embedder");
  EXPECT_EQ(other.offset, 1000);
  EXPECT_EQ(other.length, 600);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetExternalWeightResources_OtherModelWeightGroupOnly) {
  ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(TestModelPath()));
  // E.g. an embedder whose only large weight (the embedding table) is stored in
  // the prefill/decode model's TFLiteWeights section: it has no TFLiteWeights
  // section of its own.
  FakeExternalWeightModelResources resources(
      absl::NotFoundError("No weights section."), std::move(scoped_file));
  resources.SetModelBuffer(BuildModelWithExternalBufferGroups(
      {"tflite_weights:tf_lite_prefill_decode"}));
  resources.SetWeightsSection(proto::LlmMetadata::TF_LITE_PREFILL_DECODE,
                              {1000, 1600});

  ASSERT_OK_AND_ASSIGN(auto external_weights,
                       GetExternalWeightResources(
                           resources, proto::LlmMetadata::TF_LITE_EMBEDDER));
  ASSERT_TRUE(external_weights.scoped_file.has_value());
  ASSERT_EQ(external_weights.sections.size(), 1);
  const auto& other =
      external_weights.sections.at("tflite_weights:tf_lite_prefill_decode");
  EXPECT_EQ(other.offset, 1000);
  EXPECT_EQ(other.length, 600);
}

struct EndOfMultiModalExternalWeightsTestParam {
  std::string test_name;
  proto::LlmMetadata::TfLiteModelType model_type;
  int end_token;
};

class InitializeEmbeddingLookupsEndOfMultiModalTest
    : public ::testing::TestWithParam<
          EndOfMultiModalExternalWeightsTestParam> {};

TEST_P(InitializeEmbeddingLookupsEndOfMultiModalTest,
       ResolvesExternalWeights) {
  const EndOfMultiModalExternalWeightsTestParam& param = GetParam();
  constexpr char kComponentsTestdataDir[] =
      "litert_lm/runtime/components/testdata/";
  const auto embedder_path = std::filesystem::path(::testing::SrcDir()) /
                             kComponentsTestdataDir /
                             "dummy_embedding_cpu_model.tflite";
  std::ifstream embedder_in(embedder_path, std::ios::binary);
  std::string embedder_bytes((std::istreambuf_iterator<char>(embedder_in)),
                             std::istreambuf_iterator<char>());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto embedder_model,
      ::litert::Model::CreateFromFile(embedder_path.string()));

  // Externalize the end-of-multi-modal model's constant weights into the
  // embedder's external weight group ("tflite_weights:tf_lite_embedder").
  const auto eoa_path = std::filesystem::path(::testing::SrcDir()) /
                        kComponentsTestdataDir /
                        "dummy_end_of_multi_modal_model.tflite";
  std::ifstream eoa_in(eoa_path, std::ios::binary);
  std::vector<uint8_t> eoa_raw((std::istreambuf_iterator<char>(eoa_in)),
                               std::istreambuf_iterator<char>());
  std::unique_ptr<tflite::ModelT> eoa_tfl = tflite::UnPackModel(eoa_raw.data());
  std::vector<uint8_t> external_weights;
  uint32_t next_ext_id = 1;
  for (auto& tensor : eoa_tfl->subgraphs[0]->tensors) {
    if (tensor->buffer == 0 || eoa_tfl->buffers[tensor->buffer]->data.empty()) {
      continue;
    }
    const auto& data = eoa_tfl->buffers[tensor->buffer]->data;
    constexpr size_t kAlignment = 64;
    const size_t aligned_offset =
        (external_weights.size() + kAlignment - 1) & ~(kAlignment - 1);
    external_weights.resize(aligned_offset, 0);
    external_weights.insert(external_weights.end(), data.begin(), data.end());

    auto ext_buf = std::make_unique<tflite::ExternalBufferT>();
    ext_buf->id = next_ext_id++;
    ext_buf->group = 1;
    ext_buf->offset = aligned_offset;
    ext_buf->length = data.size();
    eoa_tfl->external_buffers.push_back(std::move(ext_buf));

    eoa_tfl->buffers[tensor->buffer]->data.clear();
    tensor->buffer = 0;
    tensor->external_buffer = next_ext_id - 1;
  }
  ASSERT_FALSE(external_weights.empty());
  auto group0 = std::make_unique<tflite::ExternalBufferGroupT>();
  group0->name = "";
  auto group1 = std::make_unique<tflite::ExternalBufferGroupT>();
  group1->name = "tflite_weights:tf_lite_embedder";
  eoa_tfl->external_buffer_groups.push_back(std::move(group0));
  eoa_tfl->external_buffer_groups.push_back(std::move(group1));

  flatbuffers::FlatBufferBuilder builder;
  tflite::FinishModelBuffer(builder,
                            tflite::Model::Pack(builder, eoa_tfl.get()));
  std::string eoa_bytes(
      reinterpret_cast<const char*>(builder.GetBufferPointer()),
      builder.GetSize());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto eoa_model,
      ::litert::Model::CreateFromBuffer(::litert::BufferRef<uint8_t>(
          reinterpret_cast<const uint8_t*>(eoa_bytes.data()),
          eoa_bytes.size())));

  const auto weights_path =
      std::filesystem::path(::testing::TempDir()) / "eoa_shared_weights.bin";
  {
    std::ofstream out(weights_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open());
    out.write(reinterpret_cast<const char*>(external_weights.data()),
              external_weights.size());
  }
  ASSERT_OK_AND_ASSIGN(auto scoped_file,
                       ScopedFile::Open(weights_path.string()));

  // The end-of-multi-modal model has no own weights section; its weights live
  // in TF_LITE_EMBEDDER's weights section while TF_LITE_EMBEDDER itself has no
  // external buffers.
  FakeExternalWeightModelResources resources(
      absl::NotFoundError("No weights section."), std::move(scoped_file));
  resources.SetModel(proto::LlmMetadata::TF_LITE_EMBEDDER, &embedder_model,
                     std::move(embedder_bytes));
  resources.SetModel(param.model_type, &eoa_model, std::move(eoa_bytes));
  resources.SetWeightsSection(proto::LlmMetadata::TF_LITE_EMBEDDER,
                              {0, external_weights.size()});

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  std::unique_ptr<EmbeddingLookupManager> embedding_lookup;
  std::unique_ptr<EmbeddingLookupManager> per_layer_embedding_lookup;
  ASSERT_OK(InitializeEmbeddingLookups(env, resources, embedding_lookup,
                                       per_layer_embedding_lookup));
  ASSERT_NE(embedding_lookup, nullptr);

  std::vector<float> output_vector(4 * 32);
  ASSERT_OK(embedding_lookup->LookupPrefill(param.end_token, output_vector));
  size_t offset = 0;
  for (int idx2 = 0; idx2 < 4; ++idx2) {
    for (int idx3 = 0; idx3 < 32; ++idx3) {
      EXPECT_NEAR(output_vector[offset++], (100.0f * idx2 + idx3) * 2, 1e-5)
          << "at idx2=" << idx2 << ", idx3=" << idx3;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    LlmLiteRTCompiledModelExecutorUtilsTest,
    InitializeEmbeddingLookupsEndOfMultiModalTest,
    ::testing::ValuesIn<EndOfMultiModalExternalWeightsTestParam>({
        {"EndOfAudio", proto::LlmMetadata::TF_LITE_END_OF_AUDIO,
         ExecutorAudioData::kEndToken},
        {"EndOfVision", proto::LlmMetadata::TF_LITE_END_OF_VISION,
         ExecutorVisionData::kEndToken},
    }),
    [](const ::testing::TestParamInfo<
        InitializeEmbeddingLookupsEndOfMultiModalTest::ParamType>& info) {
      return info.param.test_name;
    });

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetExternalWeightResources_UnsupportedGroupIsSkipped) {
  ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(TestModelPath()));
  FakeExternalWeightModelResources resources(
      std::pair<size_t, size_t>(100, 250), std::move(scoped_file));
  // A group name the runtime cannot resolve is skipped (the weight loader
  // reports the missing data when the model is compiled), while the model's
  // own section is still attached. "tflite_weightsfoo" lacks the ':' separator
  // and must not be treated as a reference to model type "foo".
  resources.SetModelBuffer(BuildModelWithExternalBufferGroups(
      {"tflite_weights", "unsupported", "tflite_weightsfoo"}));

  ASSERT_OK_AND_ASSIGN(
      auto external_weights,
      GetExternalWeightResources(resources,
                                 proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  ASSERT_EQ(external_weights.sections.size(), 1);
  EXPECT_TRUE(external_weights.sections.contains("tflite_weights"));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetExternalWeightOptions_NoExternalWeights) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto compilation_options,
                              litert::Options::Create());
  FakeExternalWeightModelResources resources(
      absl::NotFoundError("No weights section."), /*scoped_file=*/std::nullopt);

  // With no external weights, the call is a no-op that still succeeds.
  EXPECT_OK(SetExternalWeightOptions(resources,
                                     proto::LlmMetadata::TF_LITE_PREFILL_DECODE,
                                     compilation_options));
}

// NOTE: The "external weights present" branch of SetExternalWeightOptions is
// not unit-tested here. It forwards to
// litert::Options::SetExternalWeightScopedFile, which takes ownership of the
// weight source but only reclaims it when the Options object is built into a
// compiled model, something a unit test does not do. Exercising it therefore
// leaks the source and trips the heap checker. The substantive logic of that
// branch (locating the section and duplicating the backing file) is covered by
// GetExternalWeightResources_SectionPresent.

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetAttentionMaskParams_NullMetadata) {
  auto params = GetAttentionMaskParams(/*executor_metadata=*/nullptr);
  EXPECT_EQ(params.global_type, proto::ATTENTION_MASK_TYPE_CAUSAL);
  EXPECT_EQ(params.local_type, proto::ATTENTION_MASK_TYPE_CAUSAL);
  EXPECT_FALSE(params.sliding_window_size.has_value());
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetAttentionMaskParams_EmptyMetadata) {
  proto::ExecutorMetadata metadata;
  auto params = GetAttentionMaskParams(&metadata);
  EXPECT_EQ(params.global_type, proto::ATTENTION_MASK_TYPE_CAUSAL);
  EXPECT_EQ(params.local_type, proto::ATTENTION_MASK_TYPE_CAUSAL);
  EXPECT_FALSE(params.sliding_window_size.has_value());
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetAttentionMaskParams_WithSettings) {
  proto::ExecutorMetadata metadata;
  auto* mask_settings = metadata.mutable_llm_executor_metadata()
                            ->mutable_attention_mask_settings();
  mask_settings->set_attention_mask_type(
      proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL);
  mask_settings->set_local_attention_mask_type(
      proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL);
  mask_settings->set_sliding_window_size(512);

  auto params = GetAttentionMaskParams(&metadata);
  EXPECT_EQ(params.global_type,
            proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL);
  EXPECT_EQ(params.local_type, proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL);
  ASSERT_TRUE(params.sliding_window_size.has_value());
  EXPECT_EQ(*params.sliding_window_size, 512);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     GetAttentionMaskParams_LocalPolicyFallback) {
  proto::ExecutorMetadata metadata;
  auto* mask_settings = metadata.mutable_llm_executor_metadata()
                            ->mutable_attention_mask_settings();
  mask_settings->set_attention_mask_type(
      proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL);

  auto params = GetAttentionMaskParams(&metadata);
  EXPECT_EQ(params.global_type, proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL);
  EXPECT_EQ(params.local_type, proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL);
  EXPECT_FALSE(params.sliding_window_size.has_value());
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     ShouldSkipGlobalCausalAttentionMask) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  auto bool_layout = ::litert::Layout(::litert::Dimensions({1, 1, 1, 128}));
  RankedTensorType bool_tensor_type(ElementType::Bool, std::move(bool_layout));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto bool_host_mask,
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  bool_tensor_type, sizeof(bool) * 128));

  auto float_layout = ::litert::Layout(::litert::Dimensions({1, 1, 1, 128}));
  RankedTensorType float_tensor_type(ElementType::Float32,
                                     std::move(float_layout));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto float_host_mask,
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  float_tensor_type, sizeof(float) * 128));

  ModelSignatures signatures;
  signatures.input_tokens = "tokens";
  signatures.input_positions = "input_pos";
  signatures.input_attn_mask = "mask";
  signatures.input_int32_param = "param_tensor";
  signatures.output_logits = "logits";

  AttentionMaskParams causal_params;
  causal_params.global_type = proto::ATTENTION_MASK_TYPE_CAUSAL;

  // Pruned boolean mask on GPU with single-buffer cache params should be
  // skipped.
  EXPECT_TRUE(ShouldSkipGlobalCausalAttentionMask(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
      causal_params, &bool_host_mask));

  // CPU backend must never skip initializing/filling the host attention mask.
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMask(
      Backend::CPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
      causal_params, &bool_host_mask));

  // Float attention masks are not pruned by Flash SDPA and must not be skipped.
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMask(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
      causal_params, &float_host_mask));

  // Null mask buffer or disabled single-buffer cache must not skip.
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMask(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
      causal_params, /*attn_mask_buffer=*/nullptr));
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMask(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/false, signatures,
      causal_params, &bool_host_mask));

  // Bidirectional and vision-bidirectional masks must not be skipped.
  AttentionMaskParams bidirectional_params;
  bidirectional_params.global_type = proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL;
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMask(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
      bidirectional_params, &bool_host_mask));

  AttentionMaskParams vision_bidirectional_params;
  vision_bidirectional_params.global_type =
      proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL;
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMask(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
      vision_bidirectional_params, &bool_host_mask));

  // Models with a separate local attention mask only skip when the local mask
  // buffer is also a pruned boolean causal mask on host memory.
  ModelSignatures local_mask_signatures = signatures;
  local_mask_signatures.input_attn_mask_local = "local_mask";
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMask(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true,
      local_mask_signatures, causal_params, &bool_host_mask,
      /*attn_mask_local_buffer=*/nullptr));
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMask(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true,
      local_mask_signatures, causal_params, &bool_host_mask, &float_host_mask));
  EXPECT_TRUE(ShouldSkipGlobalCausalAttentionMask(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true,
      local_mask_signatures, causal_params, &bool_host_mask, &bool_host_mask));

  // Non-causal local_type must prevent skipping even when global_type is causal
  // and both masks are boolean host buffers.
  AttentionMaskParams local_bidirectional_params = causal_params;
  local_bidirectional_params.local_type =
      proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL;
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMask(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true,
      local_mask_signatures, local_bidirectional_params, &bool_host_mask,
      &bool_host_mask));

  AttentionMaskParams local_vision_bidirectional_params = causal_params;
  local_vision_bidirectional_params.local_type =
      proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL;
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMask(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true,
      local_mask_signatures, local_vision_bidirectional_params, &bool_host_mask,
      &bool_host_mask));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     ShouldSkipGlobalCausalAttentionMaskFill) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, ::litert::Environment::Create({}));
  auto bool_layout = ::litert::Layout(::litert::Dimensions({1, 1, 1, 128}));
  RankedTensorType bool_tensor_type(ElementType::Bool, std::move(bool_layout));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto bool_host_mask,
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  bool_tensor_type, sizeof(bool) * 128));

  auto float_layout = ::litert::Layout(::litert::Dimensions({1, 1, 1, 128}));
  RankedTensorType float_tensor_type(ElementType::Float32,
                                     std::move(float_layout));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto float_host_mask,
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  float_tensor_type, sizeof(float) * 128));

  ModelSignatures signatures;
  signatures.input_tokens = "tokens";
  signatures.input_positions = "input_pos";
  signatures.input_attn_mask = "mask";
  signatures.input_attn_mask_local = "local_mask";
  signatures.input_int32_param = "param_tensor";
  signatures.output_logits = "logits";

  // Causal global mask with a vision-bidirectional sliding-window local mask
  // that the GPU graph still consumes.
  AttentionMaskParams params;
  params.global_type = proto::ATTENTION_MASK_TYPE_CAUSAL;
  params.local_type = proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL;
  params.sliding_window_size = 512;

  // The whole mask preparation cannot be skipped because the local mask is
  // still filled, but the fill of the pruned global mask can.
  ASSERT_FALSE(ShouldSkipGlobalCausalAttentionMask(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
      params, &bool_host_mask, &float_host_mask));
  EXPECT_TRUE(ShouldSkipGlobalCausalAttentionMaskFill(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
      params, &bool_host_mask));

  // The global mask fill also skips without a local mask.
  ModelSignatures global_only_signatures = signatures;
  global_only_signatures.input_attn_mask_local.reset();
  EXPECT_TRUE(ShouldSkipGlobalCausalAttentionMaskFill(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true,
      global_only_signatures, params, &bool_host_mask));

  // A causal ring-buffer sliding-window local mask that the GPU graph consumes
  // (not pruned, so not a boolean host buffer) must still be filled, but the
  // pruned global mask fill is skipped.
  AttentionMaskParams causal_local_params = params;
  causal_local_params.local_type = proto::ATTENTION_MASK_TYPE_CAUSAL;
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMask(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
      causal_local_params, &bool_host_mask, &float_host_mask));
  EXPECT_TRUE(ShouldSkipGlobalCausalAttentionMaskFill(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
      causal_local_params, &bool_host_mask));

  // A float global mask is consumed by the GPU graph and must be filled.
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMaskFill(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
      params, &float_host_mask));
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMaskFill(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
      params, /*attn_mask_buffer=*/nullptr));

  // CPU, a disabled single-buffer cache and a missing `param_tensor` input
  // keep filling the global mask.
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMaskFill(
      Backend::CPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
      params, &bool_host_mask));
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMaskFill(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/false, signatures,
      params, &bool_host_mask));
  ModelSignatures no_param_signatures = signatures;
  no_param_signatures.input_int32_param.reset();
  EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMaskFill(
      Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true,
      no_param_signatures, params, &bool_host_mask));

  // Bidirectional global masks are never skipped.
  for (const proto::AttentionMaskType global_type :
       {proto::ATTENTION_MASK_TYPE_BIDIRECTIONAL,
        proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL}) {
    AttentionMaskParams bidirectional_params = params;
    bidirectional_params.global_type = global_type;
    EXPECT_FALSE(ShouldSkipGlobalCausalAttentionMaskFill(
        Backend::GPU, /*gpu_optimized_single_buffer_cache=*/true, signatures,
        bidirectional_params, &bool_host_mask))
        << "global_type=" << global_type;
  }
}

#if defined(LITERT_LM_APPLE_COREAI_ENABLED)
TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetAppleCoreAiOptions_DefaultsToNeuralEngineWhenUnset) {
  absl::SetFlag(&FLAGS_apple_coreai_compute_unit, std::nullopt);
  absl::SetFlag(&FLAGS_apple_coreai_model_cache_directory, "");
  absl::SetFlag(&FLAGS_apple_coreai_keep_model_cache, std::nullopt);

  DummyExecutorSettings executor_settings;
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());

  EXPECT_OK(SetAppleCoreAiOptions(executor_settings, options));

  using ComputeUnit = litert::apple_coreai::AppleCoreAiOptions::ComputeUnit;
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto& apple_options,
      options.GetOptions<litert::apple_coreai::AppleCoreAiOptions>());
  EXPECT_THAT(apple_options.GetComputeUnit(),
              ::testing::litert::IsOkAndHolds(ComputeUnit::kNeuralEngine));
  EXPECT_THAT(apple_options.GetModelCacheDirectory(),
              ::testing::litert::IsOkAndHolds(""));
  EXPECT_THAT(apple_options.GetKeepModelCache(),
              ::testing::litert::IsOkAndHolds(false));
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetAppleCoreAiOptions_PlumbsCacheDirAndLitertVendorFlags) {
  using ComputeUnit = litert::apple_coreai::AppleCoreAiOptions::ComputeUnit;
  const std::filesystem::path base_cache_dir =
      std::filesystem::path(::testing::TempDir()) /
      "set_apple_coreai_options_cache_test";
  std::error_code ec;
  std::filesystem::remove_all(base_cache_dir, ec);

  // 1. Generic ExecutorSettingsBase::SetCacheDir is plumbed and created when
  // LiteRT vendor flag is unset, and defaults keep_model_cache to true.
  absl::SetFlag(&FLAGS_apple_coreai_compute_unit, std::nullopt);
  absl::SetFlag(&FLAGS_apple_coreai_model_cache_directory, "");
  absl::SetFlag(&FLAGS_apple_coreai_keep_model_cache, std::nullopt);
  const std::filesystem::path executor_cache_dir =
      base_cache_dir / "executor_cache" / "nested";
  {
    DummyExecutorSettings executor_settings;
    executor_settings.SetCacheDir(executor_cache_dir.string());
    LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
    EXPECT_OK(SetAppleCoreAiOptions(executor_settings, options));
    EXPECT_TRUE(std::filesystem::is_directory(executor_cache_dir));

    LITERT_ASSERT_OK_AND_ASSIGN(
        auto& apple_options,
        options.GetOptions<litert::apple_coreai::AppleCoreAiOptions>());
    EXPECT_THAT(apple_options.GetComputeUnit(),
                ::testing::litert::IsOkAndHolds(ComputeUnit::kNeuralEngine));
    EXPECT_THAT(apple_options.GetModelCacheDirectory(),
                ::testing::litert::IsOkAndHolds(executor_cache_dir.string()));
    EXPECT_THAT(apple_options.GetKeepModelCache(),
                ::testing::litert::IsOkAndHolds(true));
  }

  // 2. LiteRT vendor flags (--apple_coreai_compute_unit,
  // --apple_coreai_model_cache_directory, and --apple_coreai_keep_model_cache)
  // override the defaults.
  const std::pair<absl::string_view, ComputeUnit> cases[] = {
      {"auto", ComputeUnit::kAuto},
      {"cpu", ComputeUnit::kCpu},
      {"gpu", ComputeUnit::kGpu},
      {"neural_engine", ComputeUnit::kNeuralEngine},
  };
  for (const auto& [unit_str, expected_unit] : cases) {
    const std::filesystem::path unit_cache_dir =
        base_cache_dir / std::string(unit_str) / "nested";
    ASSERT_FALSE(std::filesystem::exists(unit_cache_dir));

    absl::SetFlag(&FLAGS_apple_coreai_compute_unit, expected_unit);
    absl::SetFlag(&FLAGS_apple_coreai_model_cache_directory,
                  unit_cache_dir.string());
    absl::SetFlag(&FLAGS_apple_coreai_keep_model_cache, std::nullopt);

    DummyExecutorSettings executor_settings;
    LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
    EXPECT_OK(SetAppleCoreAiOptions(executor_settings, options));
    EXPECT_TRUE(std::filesystem::is_directory(unit_cache_dir));

    LITERT_ASSERT_OK_AND_ASSIGN(
        auto& apple_options,
        options.GetOptions<litert::apple_coreai::AppleCoreAiOptions>());
    EXPECT_THAT(apple_options.GetComputeUnit(),
                ::testing::litert::IsOkAndHolds(expected_unit));
    EXPECT_THAT(apple_options.GetModelCacheDirectory(),
                ::testing::litert::IsOkAndHolds(unit_cache_dir.string()));
    EXPECT_THAT(apple_options.GetKeepModelCache(),
                ::testing::litert::IsOkAndHolds(true));
  }

  // Explicit --apple_coreai_keep_model_cache=false overrides cache_dir default.
  {
    absl::SetFlag(&FLAGS_apple_coreai_compute_unit, std::nullopt);
    absl::SetFlag(&FLAGS_apple_coreai_model_cache_directory, "");
    absl::SetFlag(&FLAGS_apple_coreai_keep_model_cache, false);
    DummyExecutorSettings executor_settings;
    executor_settings.SetCacheDir(executor_cache_dir.string());
    LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
    EXPECT_OK(SetAppleCoreAiOptions(executor_settings, options));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto& apple_options,
        options.GetOptions<litert::apple_coreai::AppleCoreAiOptions>());
    EXPECT_THAT(apple_options.GetKeepModelCache(),
                ::testing::litert::IsOkAndHolds(false));
  }

  // 3. The ":nocache" sentinel on ExecutorSettingsBase is ignored and not
  // created as a directory, and keep_model_cache defaults to false.
  {
    absl::SetFlag(&FLAGS_apple_coreai_compute_unit, std::nullopt);
    absl::SetFlag(&FLAGS_apple_coreai_model_cache_directory, "");
    absl::SetFlag(&FLAGS_apple_coreai_keep_model_cache, std::nullopt);
    DummyExecutorSettings executor_settings;
    executor_settings.SetCacheDir(":nocache");
    LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
    EXPECT_OK(SetAppleCoreAiOptions(executor_settings, options));

    LITERT_ASSERT_OK_AND_ASSIGN(
        auto& apple_options,
        options.GetOptions<litert::apple_coreai::AppleCoreAiOptions>());
    EXPECT_THAT(apple_options.GetModelCacheDirectory(),
                ::testing::litert::IsOkAndHolds(""));
    EXPECT_THAT(apple_options.GetKeepModelCache(),
                ::testing::litert::IsOkAndHolds(false));
  }

  absl::SetFlag(&FLAGS_apple_coreai_compute_unit, std::nullopt);
  absl::SetFlag(&FLAGS_apple_coreai_model_cache_directory, "");
  absl::SetFlag(&FLAGS_apple_coreai_keep_model_cache, std::nullopt);
  std::filesystem::remove_all(base_cache_dir, ec);
}

TEST(LlmLiteRTCompiledModelExecutorUtilsTest,
     SetAppleCoreAiOptions_UsesExecutorSettingsComputeUnit) {
  using ComputeUnit = litert::apple_coreai::AppleCoreAiOptions::ComputeUnit;
  absl::SetFlag(&FLAGS_apple_coreai_compute_unit, std::nullopt);
  absl::SetFlag(&FLAGS_apple_coreai_model_cache_directory, "");
  absl::SetFlag(&FLAGS_apple_coreai_keep_model_cache, std::nullopt);

  const std::pair<AppleCoreAiComputeUnit, ComputeUnit> cases[] = {
      {AppleCoreAiComputeUnit::AUTO, ComputeUnit::kAuto},
      {AppleCoreAiComputeUnit::CPU, ComputeUnit::kCpu},
      {AppleCoreAiComputeUnit::GPU, ComputeUnit::kGpu},
      {AppleCoreAiComputeUnit::NEURAL_ENGINE, ComputeUnit::kNeuralEngine},
  };
  for (const auto& [setting, expected_unit] : cases) {
    DummyExecutorSettings executor_settings;
    executor_settings.SetAppleCoreAiComputeUnit(setting);
    LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
    EXPECT_OK(SetAppleCoreAiOptions(executor_settings, options));

    LITERT_ASSERT_OK_AND_ASSIGN(
        auto& apple_options,
        options.GetOptions<litert::apple_coreai::AppleCoreAiOptions>());
    EXPECT_THAT(apple_options.GetComputeUnit(),
                ::testing::litert::IsOkAndHolds(expected_unit));
  }

  // An explicit --apple_coreai_compute_unit still overrides the setting.
  absl::SetFlag(&FLAGS_apple_coreai_compute_unit, ComputeUnit::kCpu);
  {
    DummyExecutorSettings executor_settings;
    executor_settings.SetAppleCoreAiComputeUnit(AppleCoreAiComputeUnit::GPU);
    LITERT_ASSERT_OK_AND_ASSIGN(auto options, litert::Options::Create());
    EXPECT_OK(SetAppleCoreAiOptions(executor_settings, options));

    LITERT_ASSERT_OK_AND_ASSIGN(
        auto& apple_options,
        options.GetOptions<litert::apple_coreai::AppleCoreAiOptions>());
    EXPECT_THAT(apple_options.GetComputeUnit(),
                ::testing::litert::IsOkAndHolds(ComputeUnit::kCpu));
  }
  absl::SetFlag(&FLAGS_apple_coreai_compute_unit, std::nullopt);
}
#endif  // defined(LITERT_LM_APPLE_COREAI_ENABLED)

TEST(GetModelSdpaOpsTest, DetectsCustomSdpa) {
  tflite::ModelT model;
  auto opcode = std::make_unique<tflite::OperatorCodeT>();
  opcode->builtin_code = tflite::BuiltinOperator_CUSTOM;
  opcode->custom_code = "odml.scaled_dot_product_attention";
  model.operator_codes.push_back(std::move(opcode));

  auto subgraph = std::make_unique<tflite::SubGraphT>();
  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 0;
  subgraph->operators.push_back(std::move(op));
  model.subgraphs.push_back(std::move(subgraph));

  flatbuffers::FlatBufferBuilder builder;
  auto packed = tflite::Model::Pack(builder, &model);
  tflite::FinishModelBuffer(builder, packed);

  const tflite::Model* packed_model =
      tflite::GetModel(builder.GetBufferPointer());
  const ModelSdpaOps ops = GetModelSdpaOps(packed_model);
  EXPECT_TRUE(ops.has_sdpa);
  EXPECT_FALSE(ops.has_fused_sdpa_cache_update);
}

TEST(GetModelSdpaOpsTest, DetectsSdpaTransposed) {
  tflite::ModelT model;
  auto opcode = std::make_unique<tflite::OperatorCodeT>();
  opcode->builtin_code = tflite::BuiltinOperator_CUSTOM;
  opcode->custom_code = "odml.sdpa_transposed";
  model.operator_codes.push_back(std::move(opcode));

  auto subgraph = std::make_unique<tflite::SubGraphT>();
  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 0;
  subgraph->operators.push_back(std::move(op));
  model.subgraphs.push_back(std::move(subgraph));

  flatbuffers::FlatBufferBuilder builder;
  auto packed = tflite::Model::Pack(builder, &model);
  tflite::FinishModelBuffer(builder, packed);

  const tflite::Model* packed_model =
      tflite::GetModel(builder.GetBufferPointer());
  const ModelSdpaOps ops = GetModelSdpaOps(packed_model);
  EXPECT_TRUE(ops.has_sdpa);
  EXPECT_FALSE(ops.has_fused_sdpa_cache_update);
}

TEST(GetModelSdpaOpsTest, DetectsStableHloCompositeSdpa) {
  tflite::ModelT model;
  auto opcode = std::make_unique<tflite::OperatorCodeT>();
  opcode->builtin_code = tflite::BuiltinOperator_STABLEHLO_COMPOSITE;
  model.operator_codes.push_back(std::move(opcode));

  auto subgraph = std::make_unique<tflite::SubGraphT>();
  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 0;
  tflite::StableHLOCompositeOptionsT composite_options;
  composite_options.name = "odml.scaled_dot_product_attention";
  op->builtin_options_2.Set(std::move(composite_options));
  subgraph->operators.push_back(std::move(op));
  model.subgraphs.push_back(std::move(subgraph));

  flatbuffers::FlatBufferBuilder builder;
  auto packed = tflite::Model::Pack(builder, &model);
  tflite::FinishModelBuffer(builder, packed);

  const tflite::Model* packed_model =
      tflite::GetModel(builder.GetBufferPointer());
  const ModelSdpaOps ops = GetModelSdpaOps(packed_model);
  EXPECT_TRUE(ops.has_sdpa);
  EXPECT_FALSE(ops.has_fused_sdpa_cache_update);
}

TEST(GetModelSdpaOpsTest, DetectsCustomFusedSdpaCacheUpdate) {
  tflite::ModelT model;
  auto opcode = std::make_unique<tflite::OperatorCodeT>();
  opcode->builtin_code = tflite::BuiltinOperator_CUSTOM;
  opcode->custom_code = "odml.fused_sdpa_cache_update";
  model.operator_codes.push_back(std::move(opcode));

  auto subgraph = std::make_unique<tflite::SubGraphT>();
  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 0;
  subgraph->operators.push_back(std::move(op));
  model.subgraphs.push_back(std::move(subgraph));

  flatbuffers::FlatBufferBuilder builder;
  auto packed = tflite::Model::Pack(builder, &model);
  tflite::FinishModelBuffer(builder, packed);

  const tflite::Model* packed_model =
      tflite::GetModel(builder.GetBufferPointer());
  const ModelSdpaOps ops = GetModelSdpaOps(packed_model);
  EXPECT_FALSE(ops.has_sdpa);
  EXPECT_TRUE(ops.has_fused_sdpa_cache_update);
}

TEST(GetModelSdpaOpsTest, DetectsBothSdpaAndFusedSdpaCacheUpdate) {
  tflite::ModelT model;
  auto sdpa_opcode = std::make_unique<tflite::OperatorCodeT>();
  sdpa_opcode->builtin_code = tflite::BuiltinOperator_CUSTOM;
  sdpa_opcode->custom_code = "odml.sdpa_transposed";
  model.operator_codes.push_back(std::move(sdpa_opcode));

  auto composite_opcode = std::make_unique<tflite::OperatorCodeT>();
  composite_opcode->builtin_code = tflite::BuiltinOperator_STABLEHLO_COMPOSITE;
  model.operator_codes.push_back(std::move(composite_opcode));

  auto subgraph = std::make_unique<tflite::SubGraphT>();
  auto sdpa_op = std::make_unique<tflite::OperatorT>();
  sdpa_op->opcode_index = 0;
  subgraph->operators.push_back(std::move(sdpa_op));

  auto fused_op = std::make_unique<tflite::OperatorT>();
  fused_op->opcode_index = 1;
  tflite::StableHLOCompositeOptionsT composite_options;
  composite_options.name = "odml.fused_sdpa_cache_update";
  fused_op->builtin_options_2.Set(std::move(composite_options));
  subgraph->operators.push_back(std::move(fused_op));
  model.subgraphs.push_back(std::move(subgraph));

  flatbuffers::FlatBufferBuilder builder;
  auto packed = tflite::Model::Pack(builder, &model);
  tflite::FinishModelBuffer(builder, packed);

  const tflite::Model* packed_model =
      tflite::GetModel(builder.GetBufferPointer());
  const ModelSdpaOps ops = GetModelSdpaOps(packed_model);
  EXPECT_TRUE(ops.has_sdpa);
  EXPECT_TRUE(ops.has_fused_sdpa_cache_update);
}

TEST(GetModelSdpaOpsTest, ReturnsFalseForNonSdpaModel) {
  tflite::ModelT model;
  auto opcode = std::make_unique<tflite::OperatorCodeT>();
  opcode->builtin_code = tflite::BuiltinOperator_ADD;
  model.operator_codes.push_back(std::move(opcode));

  auto subgraph = std::make_unique<tflite::SubGraphT>();
  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 0;
  subgraph->operators.push_back(std::move(op));
  model.subgraphs.push_back(std::move(subgraph));

  flatbuffers::FlatBufferBuilder builder;
  auto packed = tflite::Model::Pack(builder, &model);
  tflite::FinishModelBuffer(builder, packed);

  const tflite::Model* packed_model =
      tflite::GetModel(builder.GetBufferPointer());
  const ModelSdpaOps ops = GetModelSdpaOps(packed_model);
  EXPECT_FALSE(ops.has_sdpa);
  EXPECT_FALSE(ops.has_fused_sdpa_cache_update);
}

TEST(GetModelSdpaOpsTest, ReturnsFalseForNullModel) {
  const ModelSdpaOps ops = GetModelSdpaOps(nullptr);
  EXPECT_FALSE(ops.has_sdpa);
  EXPECT_FALSE(ops.has_fused_sdpa_cache_update);
}

TEST(GetModelResourcesSdpaOpsTest, InspectsPrefillDecodeModel) {
  tflite::ModelT model;
  auto sdpa_opcode = std::make_unique<tflite::OperatorCodeT>();
  sdpa_opcode->builtin_code = tflite::BuiltinOperator_CUSTOM;
  sdpa_opcode->custom_code = "odml.scaled_dot_product_attention";
  model.operator_codes.push_back(std::move(sdpa_opcode));

  auto composite_opcode = std::make_unique<tflite::OperatorCodeT>();
  composite_opcode->builtin_code = tflite::BuiltinOperator_STABLEHLO_COMPOSITE;
  model.operator_codes.push_back(std::move(composite_opcode));

  auto subgraph = std::make_unique<tflite::SubGraphT>();
  auto sdpa_op = std::make_unique<tflite::OperatorT>();
  sdpa_op->opcode_index = 0;
  subgraph->operators.push_back(std::move(sdpa_op));

  auto fused_op = std::make_unique<tflite::OperatorT>();
  fused_op->opcode_index = 1;
  tflite::StableHLOCompositeOptionsT composite_options;
  composite_options.name = "odml.fused_sdpa_cache_update";
  fused_op->builtin_options_2.Set(std::move(composite_options));
  subgraph->operators.push_back(std::move(fused_op));
  model.subgraphs.push_back(std::move(subgraph));

  flatbuffers::FlatBufferBuilder builder;
  auto packed = tflite::Model::Pack(builder, &model);
  tflite::FinishModelBuffer(builder, packed);

  std::string model_buffer(
      reinterpret_cast<const char*>(builder.GetBufferPointer()),
      builder.GetSize());

  class FakeSdpaModelResources : public ModelResources {
   public:
    explicit FakeSdpaModelResources(std::string buffer)
        : buffer_(std::move(buffer)) {}

    bool HasTFLiteModel(
        proto::LlmMetadata::TfLiteModelType model_type) override {
      return model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE;
    }

    absl::StatusOr<const Model*> GetTFLiteModel(
        proto::LlmMetadata::TfLiteModelType model_type) override {
      return absl::UnimplementedError("Not implemented");
    }

    absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
        proto::LlmMetadata::TfLiteModelType model_type) override {
      if (model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE) {
        return buffer_;
      }
      return absl::NotFoundError("Model not found");
    }

    absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
      return absl::UnimplementedError("Not implemented");
    }

    absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
      return absl::UnimplementedError("Not implemented");
    }

   private:
    std::string buffer_;
  };

  FakeSdpaModelResources resources(std::move(model_buffer));
  const ModelSdpaOps ops = GetModelResourcesSdpaOps(resources);
  EXPECT_TRUE(ops.has_sdpa);
  EXPECT_TRUE(ops.has_fused_sdpa_cache_update);
}

}  // namespace
}  // namespace litert::lm
