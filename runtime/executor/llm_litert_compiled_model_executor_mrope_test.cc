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

// Runs LlmLiteRtCompiledModelExecutorStatic on CPU with a tiny hand-built LM
// exposing an optional `mrope_pos` [3, T] int32 input alongside `input_pos`
// [T], and verifies the exact 3D multimodal RoPE positions fed to prefill and
// decode across chunked prefill, multi-turn vision/text inputs, rollback, and
// reset.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/embedding_lookup/windowed_cast_embedder_test_util.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_base.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

using ::testing::ElementsAre;
using ::testing::SizeIs;

constexpr int kPrefillLength = 4;
constexpr int kContextSize = 32;
constexpr int kVocabSize = 4;

// `third_party/tensorflow/lite/schema/schema_generated.h` is used directly for
// OSS/Copybara compatibility.
// NOLINTBEGIN(misc-include-cleaner)

// Builds a fake LM with `prefill_{kPrefillLength}` and `decode` signatures.
// Each signature takes `embeddings` [1, T, 1], `input_pos` [T], `mrope_pos`
// [3, T], and KV cache `kv_cache_{k,v}_0` [1, 1, kContextSize, 1].
std::vector<uint8_t> BuildFakeMropeLmBuffer() {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes_vec = builder.CreateVector(
      {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD)});
  auto buffers_vec = builder.CreateVector({tflite::CreateBuffer(builder)});

  constexpr int32_t kEmbeddings = 0, kInputPos = 1, kMropePos = 2, kKCache = 3,
                    kVCache = 4, kKCacheOut = 5, kVCacheOut = 6, kLogits = 7;

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;
  const std::vector<std::pair<std::string, int32_t>> signatures = {
      {"prefill_" + std::to_string(kPrefillLength), kPrefillLength},
      {"decode", 1},
  };
  for (int32_t i = 0; i < signatures.size(); ++i) {
    const auto& [signature_name, seq_len] = signatures[i];
    const bool is_decode = signature_name == "decode";
    auto tensor = [&](const std::vector<int32_t>& dims, tflite::TensorType type,
                      absl::string_view name) {
      return tflite::CreateTensor(builder, builder.CreateVector(dims), type,
                                  /*buffer=*/0,
                                  builder.CreateString(std::string(name)));
    };
    const std::vector<int32_t> kv_dims = {1, 1, kContextSize, 1};
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
        tensor({1, seq_len, 1}, tflite::TensorType_FLOAT32, "embeddings"),
        tensor({seq_len}, tflite::TensorType_INT32, "input_pos"),
        tensor({3, seq_len}, tflite::TensorType_INT32, "mrope_pos"),
        tensor(kv_dims, tflite::TensorType_FLOAT32, "kv_cache_k_0"),
        tensor(kv_dims, tflite::TensorType_FLOAT32, "kv_cache_v_0"),
        tensor(kv_dims, tflite::TensorType_FLOAT32, "kv_cache_k_0_out"),
        tensor(kv_dims, tflite::TensorType_FLOAT32, "kv_cache_v_0_out"),
    };
    auto add = [&](int32_t lhs, int32_t rhs, int32_t output) {
      return tflite::CreateOperator(
          builder, /*opcode_index=*/0, builder.CreateVector({lhs, rhs}),
          builder.CreateVector({output}), tflite::BuiltinOptions_AddOptions,
          tflite::CreateAddOptions(builder).Union());
    };
    std::vector<flatbuffers::Offset<tflite::Operator>> ops = {
        add(kKCache, kKCache, kKCacheOut),
        add(kVCache, kVCache, kVCacheOut),
    };
    std::vector<int32_t> sg_outputs = {kKCacheOut, kVCacheOut};
    std::vector<flatbuffers::Offset<tflite::TensorMap>> output_maps = {
        tflite::CreateTensorMap(builder, builder.CreateString("kv_cache_k_0"),
                                kKCacheOut),
        tflite::CreateTensorMap(builder, builder.CreateString("kv_cache_v_0"),
                                kVCacheOut),
    };
    if (is_decode) {
      tensors.push_back(
          tensor({1, 1, kVocabSize}, tflite::TensorType_FLOAT32, "logits"));
      ops.push_back(add(kEmbeddings, kEmbeddings, kLogits));
      sg_outputs.push_back(kLogits);
      output_maps.push_back(tflite::CreateTensorMap(
          builder, builder.CreateString("logits"), kLogits));
    }
    const std::vector<int32_t> sg_inputs = {kEmbeddings, kInputPos, kMropePos,
                                            kKCache, kVCache};
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors), builder.CreateVector(sg_inputs),
        builder.CreateVector(sg_outputs), builder.CreateVector(ops),
        builder.CreateString(signature_name)));

    std::vector<flatbuffers::Offset<tflite::TensorMap>> input_maps;
    static constexpr absl::string_view kInputNames[] = {
        "embeddings", "input_pos", "mrope_pos", "kv_cache_k_0", "kv_cache_v_0"};
    for (int32_t input : sg_inputs) {
      input_maps.push_back(tflite::CreateTensorMap(
          builder, builder.CreateString(std::string(kInputNames[input])),
          input));
    }
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector(input_maps),
        builder.CreateVector(output_maps), builder.CreateString(signature_name),
        /*subgraph_index=*/i));
  }

  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, builder.CreateVector(subgraphs),
      builder.CreateString("fake_mrope_lm"), buffers_vec,
      /*metadata_buffer=*/0, /*metadata=*/0, builder.CreateVector(sig_defs));
  builder.Finish(model, "TFL3");
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}
// NOLINTEND(misc-include-cleaner)

struct CapturedRun {
  std::string signature_name;
  std::vector<int32_t> input_pos;
  std::vector<int32_t> mrope_pos;
};

class LlmLiteRtCompiledModelExecutorMropeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    env_ = std::make_unique<Environment>(std::move(env));

    embedder_buffer_ = BuildWindowedCastEmbedderModelBuffer(/*window_size=*/1);
    lm_buffer_ = BuildFakeMropeLmBuffer();
    LITERT_ASSERT_OK_AND_ASSIGN(
        embedder_, Model::CreateFromBuffer(BufferRef<uint8_t>(
                       embedder_buffer_.data(), embedder_buffer_.size())));
    ASSERT_OK_AND_ASSIGN(
        auto embedding_lookup,
        EmbeddingLookupManager::Create(*env_, &*embedder_,
                                       /*fully_supports_multi_modal=*/true));

    ASSERT_OK_AND_ASSIGN(auto model_assets,
                         ModelAssets::Create("fake_mrope_lm"));
    ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                            model_assets, Backend::CPU));
    settings.SetCacheDir(":nocache");
    settings.SetMaxNumTokens(kContextSize);
    CpuConfig cpu_config;
    cpu_config.number_of_threads = 1;
    settings.SetBackendConfig(cpu_config);
    ASSERT_OK_AND_ASSIGN(
        auto compilation_options,
        CreateCompilationOptions(settings, ActivationDataType::FLOAT32,
                                 /*signatures=*/std::nullopt));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto compiled_model,
        CompiledModel::Create(
            *env_, BufferRef<uint8_t>(lm_buffer_.data(), lm_buffer_.size()),
            compilation_options));
    ASSERT_OK_AND_ASSIGN(
        executor_,
        LlmLiteRtCompiledModelExecutorStatic::Create(
            settings, *env_,
            std::make_unique<CompiledModel>(std::move(compiled_model)),
            /*resources=*/nullptr, std::move(embedding_lookup)));

    RuntimeConfig runtime_config;
    runtime_config.sampler_params = GreedySamplerParams();
    ASSERT_OK_AND_ASSIGN(auto context, executor_->CreateNewContext(
                                           std::nullopt, runtime_config));
    ASSERT_OK(executor_->RestoreContext(std::move(context)));

    executor_->UpdatePreGraphRunCallback(
        [this](absl::string_view signature_name, int /*current_step*/,
               absl::flat_hash_map<absl::string_view, TensorBuffer>&
                   tensor_buffers) {
          auto pos_it = tensor_buffers.find("input_pos");
          ASSERT_NE(pos_it, tensor_buffers.end()) << signature_name;
          auto mrope_it = tensor_buffers.find("mrope_pos");
          ASSERT_NE(mrope_it, tensor_buffers.end()) << signature_name;
          auto pos_span = ReferTensorBufferAsSpan<int32_t>(pos_it->second);
          ASSERT_TRUE(pos_span);
          auto mrope_span = ReferTensorBufferAsSpan<int32_t>(mrope_it->second);
          ASSERT_TRUE(mrope_span);
          runs_.push_back(CapturedRun{
              .signature_name = std::string(signature_name),
              .input_pos = std::vector<int32_t>(pos_span->begin(),
                                                pos_span->end()),
              .mrope_pos = std::vector<int32_t>(mrope_span->begin(),
                                                mrope_span->end()),
          });
        });
  }

  ExecutorInputs MakeVisionInputs(
      absl::Span<const int32_t> tokens,
      const std::vector<VisionGridSize>& grid_sizes) {
    auto token_buf = CopyToTensorBuffer<int32_t>(
        tokens, {1, static_cast<int>(tokens.size())});
    ExecutorInputs inputs;
    inputs.SetTextData(ExecutorTextData(std::move(*token_buf)));

    int num_vision_tokens = 0;
    for (const auto& grid : grid_sizes) {
      num_vision_tokens += grid.height * grid.width;
    }
    if (num_vision_tokens > 0) {
      std::vector<float> emb_values(num_vision_tokens, 1.0f);
      auto emb_buf = CopyToTensorBuffer<float>(
          absl::MakeConstSpan(emb_values), {1, num_vision_tokens, 1});
      ExecutorVisionData vision_data(std::move(*emb_buf), std::nullopt);
      vision_data.SetVisionGridSizes(grid_sizes);
      inputs.SetVisionData(std::move(vision_data));
    }
    return inputs;
  }

  std::unique_ptr<Environment> env_;
  std::vector<uint8_t> embedder_buffer_;
  std::vector<uint8_t> lm_buffer_;
  std::optional<Model> embedder_;
  std::unique_ptr<LlmLiteRtCompiledModelExecutorStatic> executor_;
  std::vector<CapturedRun> runs_;
};

TEST_F(LlmLiteRtCompiledModelExecutorMropeTest,
       ChunkedVisionPrefillDecodeRollbackAndReset) {
  constexpr int kVis = ExecutorVisionData::kSpecialToken;
  // 1 text token + 2x3 image (6 vision tokens) + 1 trailing text token = 8
  // tokens. With kPrefillLength=4, chunk 0 processes steps [0..3], chunk 1
  // processes steps [4..6], and step 7 (token 2) is held as pending_mrope_pos
  // {4, 4, 4} with mrope_position_delta = 4 - 7 = -3.
  ExecutorInputs turn1 = MakeVisionInputs({1, kVis, kVis, kVis, kVis, kVis,
                                           kVis, 2},
                                          {VisionGridSize{2, 3}});
  ASSERT_OK(executor_->Prefill(turn1));

  // Verify two prefill chunks (7 prefill tokens split as 3 + 4).
  ASSERT_THAT(runs_, SizeIs(2));
  EXPECT_EQ(runs_[0].signature_name, "prefill_4");
  EXPECT_THAT(runs_[0].input_pos, ElementsAre(0, 1, 2, 0));
  // [3, 4] layout: T row, H row, W row.
  EXPECT_THAT(runs_[0].mrope_pos,
              ElementsAre(0, 1, 1, 0,    // T
                          0, 1, 1, 0,    // H
                          0, 1, 2, 0));  // W

  EXPECT_EQ(runs_[1].signature_name, "prefill_4");
  EXPECT_THAT(runs_[1].input_pos, ElementsAre(3, 4, 5, 6));
  EXPECT_THAT(runs_[1].mrope_pos,
              ElementsAre(1, 1, 1, 1,    // T
                          1, 2, 2, 2,    // H
                          3, 1, 2, 3));  // W

  // Decode 2 tokens: step 7 uses pending_mrope_pos {4, 4, 4}; step 8 uses
  // step + delta = 8 + (-3) = 5.
  ASSERT_OK(executor_->Decode());
  ASSERT_OK(executor_->Decode());

  ASSERT_THAT(runs_, SizeIs(4));
  EXPECT_EQ(runs_[2].signature_name, "decode");
  EXPECT_THAT(runs_[2].input_pos, ElementsAre(7));
  EXPECT_THAT(runs_[2].mrope_pos, ElementsAre(4, 4, 4));
  EXPECT_EQ(runs_[3].signature_name, "decode");
  EXPECT_THAT(runs_[3].input_pos, ElementsAre(8));
  EXPECT_THAT(runs_[3].mrope_pos, ElementsAre(5, 5, 5));

  // Multi-turn: prefill a second image (2x2 = 4 vision tokens) + 1 trailing
  // text token. The pending decoded token at step 9 is processed first at
  // rope_pos 6, followed by 2x2 image starting at rope_pos 7 (next_rope_pos =
  // 7 + 2 = 9), then trailing text token at step 14 with rope_pos 9
  // (delta = 9 - 14 = -5).
  runs_.clear();
  ExecutorInputs turn2 =
      MakeVisionInputs({kVis, kVis, kVis, kVis, 3}, {VisionGridSize{2, 2}});
  ASSERT_OK(executor_->Prefill(turn2));
  ASSERT_OK(executor_->Decode());

  ASSERT_THAT(runs_, SizeIs(3));
  // Chunk 0: pending token at step 9 (rope 6) + first 3 vision tokens of 2x2.
  EXPECT_EQ(runs_[0].signature_name, "prefill_4");
  EXPECT_THAT(runs_[0].input_pos, ElementsAre(9, 10, 11, 12));
  EXPECT_THAT(runs_[0].mrope_pos,
              ElementsAre(6, 7, 7, 7,    // T
                          6, 7, 7, 8,    // H
                          6, 7, 8, 7));  // W
  // Chunk 1: 4th vision token at step 13 (rope (7, 8, 8)).
  EXPECT_EQ(runs_[1].signature_name, "prefill_4");
  EXPECT_THAT(runs_[1].input_pos, ElementsAre(13, 0, 0, 0));
  EXPECT_THAT(runs_[1].mrope_pos,
              ElementsAre(7, 0, 0, 0,    // T
                          8, 0, 0, 0,    // H
                          8, 0, 0, 0));  // W
  // Decode at step 14 uses pending_mrope_pos {9, 9, 9} (delta = -5).
  EXPECT_EQ(runs_[2].signature_name, "decode");
  EXPECT_THAT(runs_[2].input_pos, ElementsAre(14));
  EXPECT_THAT(runs_[2].mrope_pos, ElementsAre(9, 9, 9));

  // Lazy rollback: stepping back to 6 then back up to 8 must keep deltas
  // intact until RollBackProcessedTokens() executes.
  ASSERT_OK(executor_->SetCurrentStep(6));
  ASSERT_OK(executor_->SetCurrentStep(8));
  runs_.clear();
  ExecutorInputs after_rollback = MakeVisionInputs({1, 2}, {});
  ASSERT_OK(executor_->Prefill(after_rollback));
  ASSERT_OK(executor_->Decode());

  ASSERT_THAT(runs_, SizeIs(2));
  EXPECT_EQ(runs_[0].signature_name, "prefill_4");
  EXPECT_THAT(runs_[0].input_pos, ElementsAre(7, 8, 0, 0));
  EXPECT_THAT(runs_[0].mrope_pos,
              ElementsAre(4, 5, 0, 0,    // T: 7 + (-3) = 4, 8 + (-3) = 5
                          4, 5, 0, 0,    // H
                          4, 5, 0, 0));  // W
  EXPECT_EQ(runs_[1].signature_name, "decode");
  EXPECT_THAT(runs_[1].input_pos, ElementsAre(9));
  EXPECT_THAT(runs_[1].mrope_pos, ElementsAre(6, 6, 6));

  // SaveContext / RestoreContext preserves mRoPE delta and history.
  ASSERT_OK_AND_ASSIGN(auto saved_context, executor_->SaveContext());
  ASSERT_OK(executor_->Reset());
  ASSERT_OK(executor_->RestoreContext(std::move(saved_context)));
  runs_.clear();
  ASSERT_OK(executor_->Decode());
  ASSERT_THAT(runs_, SizeIs(1));
  EXPECT_EQ(runs_[0].signature_name, "decode");
  EXPECT_THAT(runs_[0].input_pos, ElementsAre(10));
  EXPECT_THAT(runs_[0].mrope_pos, ElementsAre(7, 7, 7));

  // Speculative draft verification is explicitly guarded for mRoPE models.
  ASSERT_OK_AND_ASSIGN(LlmExecutorProperties properties,
                       executor_->GetLlmExecutorProperties());
  EXPECT_FALSE(properties.supports_draft_verification);
  EXPECT_EQ(executor_->VerifyDraft({1}, ExecutorDecodeParams()).status().code(),
            absl::StatusCode::kUnimplemented);

  // Reset clears mrope_position_delta back to 0.
  runs_.clear();
  ASSERT_OK(executor_->Reset());
  ExecutorInputs after_reset = MakeVisionInputs({1, 2}, {});
  ASSERT_OK(executor_->Prefill(after_reset));
  ASSERT_OK(executor_->Decode());

  ASSERT_THAT(runs_, SizeIs(2));
  EXPECT_EQ(runs_[0].signature_name, "prefill_4");
  EXPECT_THAT(runs_[0].input_pos, ElementsAre(0, 0, 0, 0));
  EXPECT_THAT(runs_[0].mrope_pos,
              ElementsAre(0, 0, 0, 0,
                          0, 0, 0, 0,
                          0, 0, 0, 0));
  EXPECT_EQ(runs_[1].signature_name, "decode");
  EXPECT_THAT(runs_[1].input_pos, ElementsAre(1));
  EXPECT_THAT(runs_[1].mrope_pos, ElementsAre(1, 1, 1));
}

// NOLINTBEGIN(misc-include-cleaner)
std::vector<uint8_t> BuildFakeDynamicMropeLmBuffer() {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes_vec = builder.CreateVector(
      {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD)});
  std::vector<uint8_t> zero_logits(kVocabSize * sizeof(float), 0);
  auto buffers_vec = builder.CreateVector({
      tflite::CreateBuffer(builder),
      tflite::CreateBuffer(builder, builder.CreateVector(zero_logits)),
  });

  constexpr int32_t kTokens = 0, kInputPos = 1, kMropePos = 2, kMask = 3,
                    kKCache = 4, kVCache = 5, kKCacheOut = 6, kVCacheOut = 7,
                    kTokensTmp = 8, kInputPosTmp = 9, kMropePosTmp = 10,
                    kMaskTmp = 11, kLogitsConst = 12, kLogits = 13;

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;
  const std::vector<std::string> signatures = {"prefill", "decode"};
  for (int32_t i = 0; i < signatures.size(); ++i) {
    const std::string& signature_name = signatures[i];
    const bool is_decode = signature_name == "decode";
    auto dyn_tensor = [&](const std::vector<int32_t>& dims,
                          const std::vector<int32_t>& sig_dims,
                          tflite::TensorType type, absl::string_view name,
                          uint32_t buffer_idx = 0) {
      return tflite::CreateTensor(
          builder, builder.CreateVector(dims), type, buffer_idx,
          builder.CreateString(std::string(name)), /*quantization=*/0,
          /*is_variable=*/false, /*sparsity=*/0,
          builder.CreateVector(sig_dims));
    };
    const int32_t seq_sig = is_decode ? 1 : -1;
    const int32_t init_seq = is_decode ? 1 : kContextSize;
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
        dyn_tensor({1, init_seq}, {1, seq_sig}, tflite::TensorType_INT32,
                   "tokens"),
        dyn_tensor({init_seq}, {seq_sig}, tflite::TensorType_INT32,
                   "input_pos"),
        dyn_tensor({3, init_seq}, {3, seq_sig}, tflite::TensorType_INT32,
                   "mrope_pos"),
        dyn_tensor({1, 1, init_seq, kContextSize}, {1, 1, seq_sig, -1},
                   tflite::TensorType_FLOAT32, "mask"),
        dyn_tensor({1, 1, kContextSize, 1}, {1, 1, -1, 1},
                   tflite::TensorType_FLOAT32, "kv_cache_k_0"),
        dyn_tensor({1, 1, kContextSize, 1}, {1, 1, -1, 1},
                   tflite::TensorType_FLOAT32, "kv_cache_v_0"),
        dyn_tensor({1, 1, kContextSize, 1}, {1, 1, -1, 1},
                   tflite::TensorType_FLOAT32, "kv_cache_k_0_out"),
        dyn_tensor({1, 1, kContextSize, 1}, {1, 1, -1, 1},
                   tflite::TensorType_FLOAT32, "kv_cache_v_0_out"),
        // Consume every dynamic input in an op so TFLite's AllocateTensors()
        // updates their byte sizes after ResizeInputTensor().
        dyn_tensor({1, init_seq}, {1, seq_sig}, tflite::TensorType_INT32,
                   "tokens_tmp"),
        dyn_tensor({init_seq}, {seq_sig}, tflite::TensorType_INT32,
                   "input_pos_tmp"),
        dyn_tensor({3, init_seq}, {3, seq_sig}, tflite::TensorType_INT32,
                   "mrope_pos_tmp"),
        dyn_tensor({1, 1, init_seq, kContextSize}, {1, 1, seq_sig, -1},
                   tflite::TensorType_FLOAT32, "mask_tmp"),
    };
    auto add = [&](int32_t lhs, int32_t rhs, int32_t output) {
      return tflite::CreateOperator(
          builder, /*opcode_index=*/0, builder.CreateVector({lhs, rhs}),
          builder.CreateVector({output}), tflite::BuiltinOptions_AddOptions,
          tflite::CreateAddOptions(builder).Union());
    };
    std::vector<flatbuffers::Offset<tflite::Operator>> ops = {
        add(kTokens, kTokens, kTokensTmp),
        add(kInputPos, kInputPos, kInputPosTmp),
        add(kMropePos, kMropePos, kMropePosTmp),
        add(kMask, kMask, kMaskTmp),
        add(kKCache, kKCache, kKCacheOut),
        add(kVCache, kVCache, kVCacheOut),
    };
    std::vector<int32_t> sg_outputs = {kKCacheOut, kVCacheOut};
    std::vector<flatbuffers::Offset<tflite::TensorMap>> output_maps = {
        tflite::CreateTensorMap(builder, builder.CreateString("kv_cache_k_0"),
                                kKCacheOut),
        tflite::CreateTensorMap(builder, builder.CreateString("kv_cache_v_0"),
                                kVCacheOut),
    };
    if (is_decode) {
      tensors.push_back(dyn_tensor({1, 1, kVocabSize}, {1, 1, kVocabSize},
                                   tflite::TensorType_FLOAT32, "logits_const",
                                   /*buffer_idx=*/1));
      tensors.push_back(dyn_tensor({1, 1, kVocabSize}, {1, 1, kVocabSize},
                                   tflite::TensorType_FLOAT32, "logits"));
      ops.push_back(add(kLogitsConst, kLogitsConst, kLogits));
      sg_outputs.push_back(kLogits);
      output_maps.push_back(tflite::CreateTensorMap(
          builder, builder.CreateString("logits"), kLogits));
    }
    const std::vector<int32_t> sg_inputs = {kTokens, kInputPos, kMropePos,
                                            kMask,   kKCache,   kVCache};
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors), builder.CreateVector(sg_inputs),
        builder.CreateVector(sg_outputs), builder.CreateVector(ops),
        builder.CreateString(signature_name)));

    std::vector<flatbuffers::Offset<tflite::TensorMap>> input_maps;
    static constexpr absl::string_view kInputNames[] = {
        "tokens", "input_pos",    "mrope_pos",
        "mask",   "kv_cache_k_0", "kv_cache_v_0"};
    for (int32_t input : sg_inputs) {
      input_maps.push_back(tflite::CreateTensorMap(
          builder, builder.CreateString(std::string(kInputNames[input])),
          input));
    }
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector(input_maps),
        builder.CreateVector(output_maps), builder.CreateString(signature_name),
        /*subgraph_index=*/i));
  }

  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, builder.CreateVector(subgraphs),
      builder.CreateString("fake_dynamic_mrope_lm"), buffers_vec,
      /*metadata_buffer=*/0, /*metadata=*/0, builder.CreateVector(sig_defs));
  builder.Finish(model, "TFL3");
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}
// NOLINTEND(misc-include-cleaner)

TEST(LlmLiteRtCompiledModelExecutorDynamicMropeTest,
     SingleTokenPendingUnchunkedAndChunkedPrefill) {
  constexpr int kVis = ExecutorVisionData::kSpecialToken;
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  auto lm_buffer = BuildFakeDynamicMropeLmBuffer();

  auto make_inputs = [](absl::Span<const int32_t> tokens,
                        const std::vector<VisionGridSize>& grid_sizes) {
    auto token_buf = CopyToTensorBuffer<int32_t>(
        tokens, {1, static_cast<int>(tokens.size())});
    ExecutorInputs inputs;
    inputs.SetTextData(ExecutorTextData(std::move(*token_buf)));
    int num_vision = 0;
    for (const auto& g : grid_sizes) num_vision += g.height * g.width;
    if (num_vision > 0) {
      std::vector<float> emb(num_vision, 1.0f);
      auto emb_buf = CopyToTensorBuffer<float>(absl::MakeConstSpan(emb),
                                               {1, num_vision, 1});
      ExecutorVisionData vd(std::move(*emb_buf), std::nullopt);
      vd.SetVisionGridSizes(grid_sizes);
      inputs.SetVisionData(std::move(vd));
    }
    return inputs;
  };

  for (int prefill_chunk_size : {0, 4}) {
    SCOPED_TRACE(prefill_chunk_size);
    ASSERT_OK_AND_ASSIGN(auto model_assets,
                         ModelAssets::Create("fake_dynamic_mrope_lm"));
    ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                            model_assets, Backend::CPU));
    settings.SetCacheDir(":nocache");
    settings.SetMaxNumTokens(kContextSize);
    CpuConfig cpu_config;
    cpu_config.number_of_threads = 1;
    cpu_config.prefill_chunk_size = prefill_chunk_size;
    settings.SetBackendConfig(cpu_config);
    ASSERT_OK_AND_ASSIGN(
        auto compilation_options,
        CreateCompilationOptions(settings, ActivationDataType::FLOAT32,
                                 /*signatures=*/std::nullopt));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto compiled_model,
        CompiledModel::Create(
            env, BufferRef<uint8_t>(lm_buffer.data(), lm_buffer.size()),
            compilation_options));
    ASSERT_OK_AND_ASSIGN(
        auto executor,
        LlmLiteRtCompiledModelExecutorDynamic::Create(
            settings, env,
            std::make_unique<CompiledModel>(std::move(compiled_model))));

    RuntimeConfig runtime_config;
    runtime_config.sampler_params = GreedySamplerParams();
    ASSERT_OK_AND_ASSIGN(auto context, executor->CreateNewContext(
                                           std::nullopt, runtime_config));
    ASSERT_OK(executor->RestoreContext(std::move(context)));

    std::vector<CapturedRun> runs;
    executor->UpdatePreGraphRunCallback(
        [&runs](absl::string_view signature_name, int /*current_step*/,
                absl::flat_hash_map<absl::string_view, TensorBuffer>&
                    tensor_buffers) {
          auto pos_it = tensor_buffers.find("input_pos");
          ASSERT_NE(pos_it, tensor_buffers.end());
          auto mrope_it = tensor_buffers.find("mrope_pos");
          ASSERT_NE(mrope_it, tensor_buffers.end());
          auto pos_span = ReferTensorBufferAsSpan<int32_t>(pos_it->second);
          ASSERT_TRUE(pos_span);
          auto mrope_span = ReferTensorBufferAsSpan<int32_t>(mrope_it->second);
          ASSERT_TRUE(mrope_span);
          runs.push_back(CapturedRun{
              .signature_name = std::string(signature_name),
              .input_pos = std::vector<int32_t>(pos_span->begin(),
                                                pos_span->end()),
              .mrope_pos = std::vector<int32_t>(mrope_span->begin(),
                                                mrope_span->end()),
          });
        });

    // 1. Single-token prefill into empty context sets pending_mrope_pos {0,0,0}
    // without running prefill, then Decode() consumes it.
    ASSERT_OK(executor->Prefill(make_inputs({1}, {})));
    EXPECT_TRUE(runs.empty());
    ASSERT_OK(executor->Decode());
    ASSERT_THAT(runs, SizeIs(1));
    EXPECT_EQ(runs[0].signature_name, "decode");
    EXPECT_THAT(runs[0].input_pos, ElementsAre(0));
    EXPECT_THAT(runs[0].mrope_pos, ElementsAre(0, 0, 0));

    // 2. Reset, then prefill 1 text + 2x3 image + 1 text (8 tokens) and decode.
    ASSERT_OK(executor->Reset());
    runs.clear();
    ASSERT_OK(executor->Prefill(
        make_inputs({1, kVis, kVis, kVis, kVis, kVis, kVis, 2},
                    {VisionGridSize{2, 3}})));
    ASSERT_OK(executor->Decode());
    ASSERT_OK(executor->Decode());
    // Last 2 runs are decode at physical steps 7 (rope 4) and 8 (rope 5).
    ASSERT_GE(runs.size(), 3);
    const auto& dec1 = runs[runs.size() - 2];
    const auto& dec2 = runs[runs.size() - 1];
    EXPECT_EQ(dec1.signature_name, "decode");
    EXPECT_THAT(dec1.input_pos, ElementsAre(7));
    EXPECT_THAT(dec1.mrope_pos, ElementsAre(4, 4, 4));
    EXPECT_EQ(dec2.signature_name, "decode");
    EXPECT_THAT(dec2.input_pos, ElementsAre(8));
    EXPECT_THAT(dec2.mrope_pos, ElementsAre(5, 5, 5));

    // 3. Rewind then return to max_step preserves mrope_position_delta (-3).
    ASSERT_OK_AND_ASSIGN(int max_step, executor->GetCurrentStep());
    ASSERT_OK(executor->SetCurrentStep(6));
    ASSERT_OK(executor->SetCurrentStep(max_step));
    runs.clear();
    ASSERT_OK(executor->Decode());
    ASSERT_THAT(runs, SizeIs(1));
    EXPECT_THAT(runs[0].input_pos, ElementsAre(9));
    EXPECT_THAT(runs[0].mrope_pos, ElementsAre(6, 6, 6));
  }
}

}  // namespace
}  // namespace litert::lm
