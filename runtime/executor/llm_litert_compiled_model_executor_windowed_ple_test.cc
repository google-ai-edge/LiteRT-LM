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

// Runs LlmLiteRtCompiledModelExecutorStatic on CPU with a tiny hand-built
// embeddings-input LM and a windowed (multi-token) CAST per-layer embedder, and
// checks the per-layer embedding windows that the executor feeds to each
// prefill and decode run. The windows depend on which tokens precede each
// looked-up token, so these tests pin down the number of trailing tokens that
// each lookup site in the executor skips.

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
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/embedding_lookup/windowed_cast_embedder_test_util.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

using ::testing::ElementsAreArray;
using ::testing::SizeIs;

// Window size of the per-layer embedder: each token's per-layer embedding is
// the window [t - 2, t - 1, t] cast to float, left-padded with -1.
constexpr int kWindowSize = 3;
// Sequence length of the prefill signature of the fake LM.
constexpr int kPrefillLength = 4;
// Sequence length of the verify signature of the fake LM.
constexpr int kVerifyWidth = 4;
// KV cache size of the fake LM.
constexpr int kContextSize = 16;

// `third_party/tensorflow/lite/schema/schema_generated.h` is used directly for
// OSS/Copybara compatibility.
// NOLINTBEGIN(misc-include-cleaner)

// Builds a fake LM with a `prefill_{kPrefillLength}` and a `decode` signature.
// Each signature takes `embeddings` [1, T, 1], `per_layer_embeddings`
// [1, T, kWindowSize], `input_pos` [T] and a KV cache `kv_cache_{k,v}_0`
// [1, 1, kContextSize, 1], and outputs the (unchanged, all-zero) KV cache.
// `decode` also outputs `logits` [1, 1, kWindowSize] =
// per_layer_embeddings + embeddings, so the vocabulary has kWindowSize tokens.
std::vector<uint8_t> BuildFakePerLayerEmbeddingLmBuffer() {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes_vec = builder.CreateVector(
      {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD)});
  auto buffers_vec = builder.CreateVector({tflite::CreateBuffer(builder)});

  // Tensor indices.
  constexpr int32_t kEmbeddings = 0, kPerLayerEmbeddings = 1, kInputPos = 2,
                    kKCache = 3, kVCache = 4, kKCacheOut = 5, kVCacheOut = 6,
                    kLogits = 7;

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;
  const std::vector<std::pair<std::string, int32_t>> signatures = {
      {"prefill_" + std::to_string(kPrefillLength), kPrefillLength},
      {"decode", 1},
      {"verify_" + std::to_string(kVerifyWidth), kVerifyWidth},
  };
  for (int32_t i = 0; i < signatures.size(); ++i) {
    const auto& [signature_name, seq_len] = signatures[i];
    const bool has_logits =
        signature_name == "decode" || absl::StartsWith(signature_name, "verify");
    auto tensor = [&](const std::vector<int32_t>& dims, tflite::TensorType type,
                      absl::string_view name) {
      return tflite::CreateTensor(builder, builder.CreateVector(dims), type,
                                  /*buffer=*/0,
                                  builder.CreateString(std::string(name)));
    };
    const std::vector<int32_t> kv_dims = {1, 1, kContextSize, 1};
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
        tensor({1, seq_len, 1}, tflite::TensorType_FLOAT32, "embeddings"),
        tensor({1, seq_len, kWindowSize}, tflite::TensorType_FLOAT32,
               "per_layer_embeddings"),
        tensor({seq_len}, tflite::TensorType_INT32, "input_pos"),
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
    if (has_logits) {
      tensors.push_back(tensor({1, seq_len, kWindowSize},
                               tflite::TensorType_FLOAT32, "logits"));
      ops.push_back(add(kPerLayerEmbeddings, kEmbeddings, kLogits));
      sg_outputs.push_back(kLogits);
      output_maps.push_back(tflite::CreateTensorMap(
          builder, builder.CreateString("logits"), kLogits));
    }
    const std::vector<int32_t> sg_inputs = {kEmbeddings, kPerLayerEmbeddings,
                                            kInputPos, kKCache, kVCache};
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors), builder.CreateVector(sg_inputs),
        builder.CreateVector(sg_outputs), builder.CreateVector(ops),
        builder.CreateString(signature_name)));

    std::vector<flatbuffers::Offset<tflite::TensorMap>> input_maps;
    for (int32_t input : sg_inputs) {
      static constexpr absl::string_view kInputNames[] = {
          "embeddings", "per_layer_embeddings", "input_pos", "kv_cache_k_0",
          "kv_cache_v_0"};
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
      builder.CreateString("fake_per_layer_embedding_lm"), buffers_vec,
      /*metadata_buffer=*/0, /*metadata=*/0, builder.CreateVector(sig_defs));
  builder.Finish(model, "TFL3");
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}
// NOLINTEND(misc-include-cleaner)

// Returns the per-layer embedding window of a token: the token and the
// kWindowSize - 1 tokens before it, left-padded with -1.
std::vector<float> Window(std::vector<int> tokens) {
  while (tokens.size() < kWindowSize) tokens.insert(tokens.begin(), -1);
  return std::vector<float>(tokens.begin(), tokens.end());
}

// Concatenates the windows of consecutive rows.
std::vector<float> Rows(const std::vector<std::vector<float>>& rows) {
  std::vector<float> result;
  for (const auto& row : rows)
    result.insert(result.end(), row.begin(), row.end());
  return result;
}

// One graph run seen by the pre-graph-run callback.
struct PerLayerEmbeddingRun {
  std::string signature_name;
  // The `per_layer_embeddings` input of the run.
  std::vector<float> per_layer_embeddings;
};

class WindowedPerLayerEmbeddingExecutorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    env_ = std::make_unique<Environment>(std::move(env));

    embedder_buffer_ = BuildWindowedCastEmbedderModelBuffer(/*window_size=*/1);
    per_layer_embedder_buffer_ =
        BuildWindowedCastEmbedderModelBuffer(kWindowSize);
    lm_buffer_ = BuildFakePerLayerEmbeddingLmBuffer();
    LITERT_ASSERT_OK_AND_ASSIGN(
        embedder_, Model::CreateFromBuffer(BufferRef<uint8_t>(
                       embedder_buffer_.data(), embedder_buffer_.size())));
    LITERT_ASSERT_OK_AND_ASSIGN(per_layer_embedder_,
                                Model::CreateFromBuffer(BufferRef<uint8_t>(
                                    per_layer_embedder_buffer_.data(),
                                    per_layer_embedder_buffer_.size())));
    ASSERT_OK_AND_ASSIGN(
        auto embedding_lookup,
        EmbeddingLookupManager::Create(*env_, &*embedder_,
                                       /*fully_supports_multi_modal=*/false));
    ASSERT_OK_AND_ASSIGN(
        auto per_layer_embedding_lookup,
        EmbeddingLookupManager::Create(*env_, &*per_layer_embedder_,
                                       /*fully_supports_multi_modal=*/false));

    ASSERT_OK_AND_ASSIGN(auto model_assets,
                         ModelAssets::Create("fake_per_layer_embedding_lm"));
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
            /*resources=*/nullptr, std::move(embedding_lookup),
            std::move(per_layer_embedding_lookup)));

    RuntimeConfig runtime_config;
    runtime_config.sampler_params = GreedySamplerParams();
    ASSERT_OK_AND_ASSIGN(auto context, executor_->CreateNewContext(
                                           std::nullopt, runtime_config));
    ASSERT_OK(executor_->RestoreContext(std::move(context)));

    executor_->UpdatePreGraphRunCallback(
        [this](absl::string_view signature_name, int /*current_step*/,
               absl::flat_hash_map<absl::string_view, TensorBuffer>&
                   tensor_buffers) {
          auto it = tensor_buffers.find("per_layer_embeddings");
          ASSERT_NE(it, tensor_buffers.end()) << signature_name;
          auto values = CopyFromTensorBuffer<float>(it->second);
          ASSERT_TRUE(values.HasValue()) << values.Error().Message();
          runs_.push_back({std::string(signature_name), std::move(*values)});
        });
  }

  void TearDown() override {
    if (executor_ != nullptr) executor_->UpdatePreGraphRunCallback(nullptr);
  }

  absl::Status Prefill(absl::Span<const int> tokens) {
    LITERT_ASSIGN_OR_RETURN(
        auto tokens_buffer,
        CopyToTensorBuffer<int>(tokens, {1, static_cast<int>(tokens.size())}));
    ExecutorInputs inputs;
    inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
    return executor_->Prefill(inputs);
  }

  absl::StatusOr<int> Decode() {
    ABSL_ASSIGN_OR_RETURN(auto output_tokens, executor_->Decode());
    if (output_tokens.size() != 1 || output_tokens[0].size() != 1) {
      return absl::InternalError("Expected a single decoded token.");
    }
    return output_tokens[0][0];
  }

  // Returns the first `num_rows` per-layer embedding rows of the last run,
  // after checking that it ran `signature_name`.
  std::vector<float> LastRunRows(absl::string_view signature_name,
                                 int num_rows) {
    EXPECT_FALSE(runs_.empty());
    if (runs_.empty()) return {};
    const PerLayerEmbeddingRun& run = runs_.back();
    EXPECT_TRUE(absl::StartsWith(run.signature_name, signature_name))
        << run.signature_name;
    EXPECT_GE(run.per_layer_embeddings.size(), num_rows * kWindowSize);
    if (run.per_layer_embeddings.size() < num_rows * kWindowSize) return {};
    return std::vector<float>(
        run.per_layer_embeddings.begin(),
        run.per_layer_embeddings.begin() + num_rows * kWindowSize);
  }

  std::unique_ptr<Environment> env_;
  std::vector<uint8_t> embedder_buffer_;
  std::vector<uint8_t> per_layer_embedder_buffer_;
  std::vector<uint8_t> lm_buffer_;
  std::optional<Model> embedder_;
  std::optional<Model> per_layer_embedder_;
  std::unique_ptr<LlmLiteRtCompiledModelExecutorStatic> executor_;
  std::vector<PerLayerEmbeddingRun> runs_;
};

TEST_F(WindowedPerLayerEmbeddingExecutorTest,
       ConsecutivePrefillsContinueTheWindowFromThePendingToken) {
  // The last token (12) is held back as the pending token.
  ASSERT_OK(Prefill({10, 11, 12}));
  ASSERT_THAT(runs_, SizeIs(1));
  EXPECT_THAT(LastRunRows("prefill", 2),
              ElementsAreArray(Rows({Window({10}), Window({10, 11})})));

  // Row 0 is the pending token 12, whose window ends with the tokens before
  // it; the chunk (13) continues after it.
  ASSERT_OK(Prefill({13, 14}));
  ASSERT_THAT(runs_, SizeIs(2));
  EXPECT_THAT(
      LastRunRows("prefill", 2),
      ElementsAreArray(Rows({Window({10, 11, 12}), Window({11, 12, 13})})));
  ASSERT_OK_AND_ASSIGN(int step, executor_->GetCurrentStep());
  EXPECT_EQ(step, 5);
}

TEST_F(WindowedPerLayerEmbeddingExecutorTest,
       DecodeUsesTheWindowOfThePendingAndThenTheSampledToken) {
  ASSERT_OK(Prefill({10, 11, 12, 13}));

  // The first decode step runs the pending token 13 of the prefill.
  ASSERT_OK_AND_ASSIGN(int token_1, Decode());
  EXPECT_THAT(LastRunRows("decode", 1), ElementsAreArray(Window({11, 12, 13})));

  // The second decode step runs the sampled token, after 12 and 13.
  ASSERT_OK_AND_ASSIGN(int token_2, Decode());
  EXPECT_THAT(LastRunRows("decode", 1),
              ElementsAreArray(Window({12, 13, token_1})));

  // The third decode step runs the next sampled token.
  ASSERT_OK(Decode().status());
  EXPECT_THAT(LastRunRows("decode", 1),
              ElementsAreArray(Window({13, token_1, token_2})));
}

TEST_F(WindowedPerLayerEmbeddingExecutorTest,
       PrefillAfterRewindLooksUpTheNewPendingTokenFromTheKeptTokens) {
  ASSERT_OK(Prefill({10, 11, 12, 13}));
  ASSERT_OK(Decode().status());
  ASSERT_OK(Decode().status());

  // Rewinding to 3 tokens keeps 10 and 11 as processed tokens and makes 12 the
  // pending token again; its window must end with 10 and 11.
  ASSERT_OK(executor_->SetCurrentStep(3));
  ASSERT_OK(Prefill({20, 21}));
  EXPECT_THAT(
      LastRunRows("prefill", 2),
      ElementsAreArray(Rows({Window({10, 11, 12}), Window({11, 12, 20})})));

  // Decoding continues from the pending token 21.
  ASSERT_OK(Decode().status());
  EXPECT_THAT(LastRunRows("decode", 1), ElementsAreArray(Window({12, 20, 21})));
}

TEST_F(WindowedPerLayerEmbeddingExecutorTest,
       VerifyDraftContinuesTheWindowAcrossPassesAndSubsequentDecode) {
  // Prefills {0, 1}, holding back 2 as the pending token (vocabulary is {0..2}).
  ASSERT_OK(Prefill({0, 1, 2}));
  ASSERT_THAT(runs_, SizeIs(1));

  // Pass 1 (verify_4 over [2, 2, 1, 0]) accepts all 4 drafts {2, 1, 0, 0}
  // (the 4th draft 0 becomes the new pending token), and Pass 2 (verify_4 over
  // [0, 1]) rejects draft 1 in favor of greedy argmax 0 (from window {1, 0, 0},
  // which would wrongly sample 2 if preceding_tokens were omitted and padded
  // with -1 to {-1, -1, 0}).
  ASSERT_OK_AND_ASSIGN(
      DraftVerificationResult res,
      executor_->VerifyDraft({2, 1, 0, 0, 1}, ExecutorDecodeParams()));
  EXPECT_EQ(res.num_accepted, 4);
  EXPECT_THAT(res.tokens, ElementsAreArray({2, 1, 0, 0, 0}));
  ASSERT_THAT(runs_, SizeIs(3));

  EXPECT_TRUE(absl::StartsWith(runs_[1].signature_name, "verify"));
  EXPECT_THAT(absl::MakeConstSpan(runs_[1].per_layer_embeddings)
                  .subspan(0, 4 * kWindowSize),
              ElementsAreArray(Rows({Window({0, 1, 2}), Window({1, 2, 2}),
                                     Window({2, 2, 1}), Window({2, 1, 0})})));

  EXPECT_THAT(
      LastRunRows("verify", 4),
      ElementsAreArray(Rows({Window({1, 0, 0}), Window({0, 0, 1}),
                             {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}})));

  // Subsequent single-token decode continues seamlessly from pending token 0
  // after committed tail {..., 0, 0}.
  ASSERT_OK(Decode().status());
  EXPECT_THAT(LastRunRows("decode", 1), ElementsAreArray(Window({0, 0, 0})));
}

TEST_F(WindowedPerLayerEmbeddingExecutorTest,
       VerifyDraftAfterRewindUsesTheKeptPrecedingWindow) {
  ASSERT_OK(Prefill({0, 1, 2, 1}));
  ASSERT_OK(Decode().status());

  // Rewind to 3 tokens: {0, 1} remain committed and 2 becomes pending again.
  ASSERT_OK(executor_->SetCurrentStep(3));
  ASSERT_OK_AND_ASSIGN(
      DraftVerificationResult res,
      executor_->VerifyDraft({2, 0}, ExecutorDecodeParams()));
  EXPECT_EQ(res.num_accepted, 1);
  EXPECT_THAT(res.tokens, ElementsAreArray({2, 1}));
  EXPECT_THAT(
      LastRunRows("verify", 3),
      ElementsAreArray(
          Rows({Window({0, 1, 2}), Window({1, 2, 2}), Window({2, 2, 0})})));
}

}  // namespace
}  // namespace litert::lm
