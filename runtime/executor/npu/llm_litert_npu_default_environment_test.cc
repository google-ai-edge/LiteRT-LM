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

// Checks that the NPU executor never creates LiteRT's default environment.
// `TensorBuffer::GetDefaultEnvironment()` caches that environment in a
// function-local static and logs its creation only once per process, so these
// tests live in their own binary and each one checks the logs: no other test
// may create it first.
//
// The `SaveContext` / `RestoreContext` tests also check the executor's rollback
// logic with a synthetic model whose second layer has a ring buffer KV cache
// and whose third layer has a conv state.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/c/internal/litert_logging.h"  // from @litert
#include "litert/cc/internal/litert_logging.h"  // from @litert
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/legacy_map_state.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_npu_compiled_model_executor.h"
#include "runtime/executor/llm_processed_context.h"
#include "runtime/executor/run_options_test_util.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

using ::litert::ElementType;
using ::litert::Layout;
using ::litert::RankedTensorType;
using ::litert::TensorBuffer;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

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

struct TensorSpec {
  absl::string_view name;
  std::vector<int32_t> dims;
  tflite::TensorType type = tflite::TensorType_FLOAT32;
};

struct SyntheticSigSpec {
  absl::string_view key;
  std::vector<TensorSpec> inputs;
  std::vector<TensorSpec> outputs;
  float output_value = 0.0f;
};

// Builds a minimal CPU-executable TFLite flatbuffer where each signature output
// is computed as ABS(constant) of its declared shape, with every element of the
// constant set to the signature's `output_value`.
std::vector<uint8_t> BuildSyntheticModelBuffer(
    absl::Span<const SyntheticSigSpec> specs) {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector(
      {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ABS)});
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(builder)};  // Buffer 0: dynamic tensors.
  auto make_tensor = [&](const TensorSpec& t, uint32_t buf_idx,
                         absl::string_view suffix = "") {
    std::string name = absl::StrCat(t.name, suffix);
    return tflite::CreateTensor(builder, builder.CreateVector(t.dims), t.type,
                                buf_idx, builder.CreateString(name));
  };
  auto make_map = [&](absl::string_view name, uint32_t idx) {
    return tflite::CreateTensorMap(
        builder, builder.CreateString(name.data(), name.size()), idx);
  };

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;
  for (size_t s = 0; s < specs.size(); ++s) {
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
    std::vector<int32_t> sg_in, sg_out;
    std::vector<flatbuffers::Offset<tflite::TensorMap>> in_maps, out_maps;
    std::vector<flatbuffers::Offset<tflite::Operator>> ops;
    for (const TensorSpec& in : specs[s].inputs) {
      sg_in.push_back(tensors.size());
      in_maps.push_back(make_map(in.name, tensors.size()));
      tensors.push_back(make_tensor(in, /*buf_idx=*/0));
    }
    for (const TensorSpec& out : specs[s].outputs) {
      size_t num_elements = 1;
      for (int32_t d : out.dims) num_elements *= d;
      const std::vector<float> values(num_elements, specs[s].output_value);
      buffers.push_back(tflite::CreateBuffer(
          builder,
          builder.CreateVector(reinterpret_cast<const uint8_t*>(values.data()),
                               values.size() * sizeof(float))));
      const int32_t constant_idx = tensors.size();
      tensors.push_back(make_tensor(out, buffers.size() - 1, "_constant"));
      const int32_t out_idx = tensors.size();
      tensors.push_back(make_tensor(out, /*buf_idx=*/0));
      ops.push_back(tflite::CreateOperator(builder, /*opcode_index=*/0,
                                           builder.CreateVector({constant_idx}),
                                           builder.CreateVector({out_idx})));
      sg_out.push_back(out_idx);
      out_maps.push_back(make_map(out.name, out_idx));
    }
    auto key_str =
        builder.CreateString(specs[s].key.data(), specs[s].key.size());
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors), builder.CreateVector(sg_in),
        builder.CreateVector(sg_out), builder.CreateVector(ops), key_str));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector(in_maps), builder.CreateVector(out_maps),
        key_str, /*subgraph_index=*/s));
  }
  tflite::FinishModelBuffer(
      builder, tflite::CreateModel(builder, /*version=*/3, opcodes,
                                   builder.CreateVector(subgraphs),
                                   builder.CreateString("synthetic"),
                                   builder.CreateVector(buffers), 0, 0,
                                   builder.CreateVector(sig_defs)));
  return {builder.GetBufferPointer(),
          builder.GetBufferPointer() + builder.GetSize()};
}

class SyntheticNpuModelResources : public ModelResources {
 public:
  explicit SyntheticNpuModelResources(int max_num_tokens) {
    metadata_.set_max_num_tokens(max_num_tokens);
  }

  using ModelResources::GetTFLiteModel;

  void AddModel(::litert::Environment& env,
                proto::LlmMetadata::TfLiteModelType type,
                absl::Span<const SyntheticSigSpec> specs) {
    buffers_.push_back(BuildSyntheticModelBuffer(specs));
    const auto& bytes = buffers_.back();
    auto model = ::litert::Model::CreateFromBuffer(
        env, ::litert::BufferRef<uint8_t>(bytes.data(), bytes.size()));
    ABSL_CHECK(model.HasValue()) << model.Error().Message();
    models_.insert_or_assign(type, std::move(*model));
  }

  absl::StatusOr<const ::litert::Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType type) override {
    auto it = models_.find(type);
    if (it == models_.end()) return absl::NotFoundError("Missing model.");
    return &it->second;
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("Unimplemented");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return &metadata_;
  }

 private:
  std::vector<std::vector<uint8_t>> buffers_;
  absl::flat_hash_map<proto::LlmMetadata::TfLiteModelType, ::litert::Model>
      models_;
  proto::LlmMetadata metadata_;
};

constexpr int kPrefillLen = 4;
constexpr int kContextLen = 8;
constexpr int kDim = 4;
constexpr int kVocabSize = 8;

TensorSpec Int32Spec(absl::string_view name, std::vector<int32_t> dims) {
  return TensorSpec{name, std::move(dims), tflite::TensorType_INT32};
}

SyntheticSigSpec CacheUpdateSpec(absl::string_view key, int seq_len) {
  return SyntheticSigSpec{key,
                          {Int32Spec("input_pos", {seq_len}),
                           {"kv_cache_k_0", {1, 1, kContextLen, kDim}},
                           {"kv_cache_v_0", {1, 1, kDim, kContextLen}},
                           {"kv_slice_k_0", {1, 1, seq_len, kDim}},
                           {"kv_slice_v_0", {1, 1, kDim, seq_len}}},
                          {{"kv_cache_k_0", {1, 1, kContextLen, kDim}},
                           {"kv_cache_v_0", {1, 1, kDim, kContextLen}}}};
}

// Builds a single-layer NPU model with a text decoder, an auxiliary model and
// an embedder. Without `decoder_takes_embeddings`, the text decoder has no
// "embeddings" input for the embedder to write to.
std::unique_ptr<SyntheticNpuModelResources> MakeSyntheticNpuModel(
    ::litert::Environment& env, bool decoder_takes_embeddings = true) {
  auto decoder_inputs = [&](int seq_len) {
    std::vector<TensorSpec> inputs = {
        {"mask_global", {1, 1, seq_len, kContextLen}},
        {"pos_emb_cos", {1, seq_len, 1, kDim}},
        {"pos_emb_sin", {1, seq_len, 1, kDim}},
        {"kv_cache_k_0", {1, 1, kContextLen, kDim}},
        {"kv_cache_v_0", {1, 1, kDim, kContextLen}}};
    if (decoder_takes_embeddings) {
      inputs.push_back({"embeddings", {1, seq_len, kDim}});
    }
    return inputs;
  };

  auto resources = std::make_unique<SyntheticNpuModelResources>(kContextLen);
  resources->AddModel(env, proto::LlmMetadata::TF_LITE_PREFILL_DECODE,
                      {{"prefill_4",
                        decoder_inputs(kPrefillLen),
                        {{"kv_slice_k_0", {1, 1, kPrefillLen, kDim}},
                         {"kv_slice_v_0", {1, 1, kDim, kPrefillLen}}}},
                       {"decode",
                        decoder_inputs(1),
                        {{"logits", {1, 1, kVocabSize}},
                         {"kv_slice_k_0", {1, 1, 1, kDim}},
                         {"kv_slice_v_0", {1, 1, kDim, 1}}}}});
  resources->AddModel(
      env, proto::LlmMetadata::TF_LITE_AUX,
      {{"prefill_mask_4",
        {Int32Spec("time_step", {1}),
         Int32Spec("input_tokens", {1, kPrefillLen})},
        {{"mask_global", {1, 1, kPrefillLen, kContextLen}}}},
       {"decode_mask",
        {Int32Spec("time_step", {1}), Int32Spec("input_tokens", {1, 1})},
        {{"mask_global", {1, 1, 1, kContextLen}}}},
       {"prefill_rope_4",
        {Int32Spec("input_pos", {kPrefillLen})},
        {{"pos_emb_cos", {1, kPrefillLen, 1, kDim}},
         {"pos_emb_sin", {1, kPrefillLen, 1, kDim}}}},
       {"decode_rope",
        {Int32Spec("input_pos", {1})},
        {{"pos_emb_cos", {1, 1, 1, kDim}}, {"pos_emb_sin", {1, 1, 1, kDim}}}},
       CacheUpdateSpec("prefill_cache_update_4", kPrefillLen),
       CacheUpdateSpec("decode_cache_update", 1)});
  resources->AddModel(env, proto::LlmMetadata::TF_LITE_EMBEDDER,
                      {{"prefill_embedder_4",
                        {Int32Spec("token_ids", {1, kPrefillLen})},
                        {{"embeddings", {1, kPrefillLen, kDim}}}},
                       {"decode_embedder",
                        {Int32Spec("token_ids", {1, 1})},
                        {{"embeddings", {1, 1, kDim}}}}});
  return resources;
}

class LlmLiteRtNpuDefaultEnvironmentTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const std::vector<::litert::EnvironmentOptions::Option> env_options = {
        {::litert::EnvironmentOptions::Tag::kAutoRegisterAccelerators,
         static_cast<int64_t>(::litert::HwAccelerators::kCpu)},
    };
    auto env = ::litert::Environment::Create(
        ::litert::EnvironmentOptions(env_options));
    ASSERT_TRUE(env.HasValue()) << env.Error().Message();
    env_.emplace(std::move(*env));

    ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                         ModelAssets::Create("dummy_model"));
    ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings,
                         LlmExecutorSettings::CreateDefault(
                             std::move(model_assets), Backend::NPU));
    settings.SetMaxNumTokens(kContextLen);
    settings_.emplace(std::move(settings));

    // Intercept LiteRT logs from here on. Any default-constructed
    // TensorBuffer() or environment-less helper triggers
    // TensorBuffer::GetDefaultEnvironment() -> Environment::Create({}),
    // logging the messages checked in TearDown().
    intercepted_logs_.emplace();
    LiteRtSetMinLoggerSeverity(LiteRtGetDefaultLogger(),
                               kLiteRtLogSeverityInfo);
  }

  void TearDown() override {
    if (!intercepted_logs_.has_value()) return;
    std::ostringstream log_stream;
    log_stream << *intercepted_logs_;
    const std::string logs = log_stream.str();
    EXPECT_THAT(logs,
                Not(HasSubstr("Creating LiteRT environment with options")));
    EXPECT_THAT(
        logs,
        Not(HasSubstr("NPU accelerator could not be loaded and registered")));
    intercepted_logs_.reset();
  }

  std::optional<::litert::Environment> env_;
  std::optional<LlmExecutorSettings> settings_;
  std::optional<::litert::InterceptLogs> intercepted_logs_;
};

TEST_F(LlmLiteRtNpuDefaultEnvironmentTest,
       ExecutorCreateAndLifecycleDoNotCreateDefaultEnvironment) {
  ::litert::Environment& env = *env_;
  std::unique_ptr<SyntheticNpuModelResources> resources =
      MakeSyntheticNpuModel(env);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor,
      LlmLiteRtNpuCompiledModelExecutor::Create(*settings_, *resources, env));

  const std::vector<int32_t> prompt_ids = {1, 2, 3};
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer prefill_tokens,
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  MakeType(ElementType::Int32, {1, 3}),
                                  prompt_ids.size() * sizeof(int32_t)));
  LITERT_ASSERT_OK(
      prefill_tokens.Write<int32_t>(absl::MakeConstSpan(prompt_ids)));
  ASSERT_OK(executor->Prefill(
      ExecutorInputs(ExecutorTextData(std::move(prefill_tokens)), std::nullopt,
                     std::nullopt)));

  ASSERT_OK_AND_ASSIGN(TensorBuffer logits,
                       executor->DecodeLogits(ExecutorInputs()));
  EXPECT_THAT(DimensionsOf(logits), ElementsAre(1, 1, kVocabSize));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> cloned_ctx,
                       executor->CloneContext());
  ASSERT_OK(executor->RestoreContext(std::move(cloned_ctx)));
}

TEST_F(LlmLiteRtNpuDefaultEnvironmentTest,
       RunOptionsAreCreatedForTextDecoderRuns) {
  ::litert::Environment& env = *env_;
  std::unique_ptr<SyntheticNpuModelResources> resources =
      MakeSyntheticNpuModel(env);
  auto prefill = [&](LlmLiteRtNpuCompiledModelExecutor& executor,
                     const std::vector<int32_t>& token_ids) -> absl::Status {
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer tokens,
        TensorBuffer::CreateManaged(
            env, ::litert::TensorBufferType::kHostMemory,
            MakeType(ElementType::Int32,
                     {1, static_cast<int>(token_ids.size())}),
            token_ids.size() * sizeof(int32_t)));
    LITERT_RETURN_IF_ERROR(
        tokens.Write<int32_t>(absl::MakeConstSpan(token_ids)));
    return executor.Prefill(ExecutorInputs(ExecutorTextData(std::move(tokens)),
                                           std::nullopt, std::nullopt));
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor,
      LlmLiteRtNpuCompiledModelExecutor::Create(*settings_, *resources, env));

  // The synthetic models run on the CPU, which ignores the run options. Every
  // text decoder run gets new options.
  int num_calls = 0;
  ASSERT_OK(executor->SetRunOptions(CountingRunOptionsFactory(&num_calls)));
  ASSERT_OK(prefill(*executor, {1, 2, 3}));
  const int num_prefill_calls = num_calls;
  EXPECT_GT(num_prefill_calls, 0);

  ASSERT_OK_AND_ASSIGN(TensorBuffer logits,
                       executor->DecodeLogits(ExecutorInputs()));
  EXPECT_THAT(DimensionsOf(logits), ElementsAre(1, 1, kVocabSize));
  EXPECT_GT(num_calls, num_prefill_calls);

  // An empty factory reverts to the compile-time options.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> reset_executor,
      LlmLiteRtNpuCompiledModelExecutor::Create(*settings_, *resources, env));
  ASSERT_OK(
      reset_executor->SetRunOptions(CountingRunOptionsFactory(&num_calls)));
  ASSERT_OK(reset_executor->SetRunOptions(nullptr));
  const int num_calls_before_reset = num_calls;
  EXPECT_OK(prefill(*reset_executor, {1, 2, 3}));
  EXPECT_OK(reset_executor->DecodeLogits(ExecutorInputs()));
  EXPECT_EQ(num_calls, num_calls_before_reset);

  // A failure to create the options fails the call.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> failing_executor,
      LlmLiteRtNpuCompiledModelExecutor::Create(*settings_, *resources, env));
  ASSERT_OK(failing_executor->SetRunOptions(
      FailingRunOptionsFactory(absl::InvalidArgumentError("bad options"))));
  const absl::Status failed_prefill = prefill(*failing_executor, {1, 2, 3});
  EXPECT_FALSE(failed_prefill.ok());
  EXPECT_THAT(failed_prefill.message(), HasSubstr("bad options"));
}

TEST_F(LlmLiteRtNpuDefaultEnvironmentTest,
       CreateFailsWhenTextDecoderHasNoEmbeddingsInput) {
  std::unique_ptr<SyntheticNpuModelResources> resources =
      MakeSyntheticNpuModel(*env_, /*decoder_takes_embeddings=*/false);
  EXPECT_THAT(
      LlmLiteRtNpuCompiledModelExecutor::Create(*settings_, *resources, *env_),
      StatusIs(absl::StatusCode::kNotFound,
               HasSubstr("has no input \"embeddings\"")));
}

// Ring buffer model: layer 0 has a global KV cache of `kRingModelContextLen`
// entries, layer 1 a ring buffer of `kRingLen` entries, which the NPU executor
// detects from the shorter KV cache. `kRingLen` differs from `kDim`, so that
// the sequence axis of the KV cache buffers is unambiguous. Layer 2 is a
// convolution layer with a recurrent state. Prefill outputs ones and decode
// twos, so that the buffers show whether a prefill or a decode wrote them. With
// a `ring_len` of `kRingModelContextLen`, layer 1 is global and the model has
// no ring buffer, only the conv state.
constexpr int kRingModelContextLen = 16;
constexpr int kRingLen = 8;

// The conv state is as long as the global KV cache, so that the layout does not
// take it for a ring buffer.
TensorSpec ConvStateSpec(absl::string_view name) {
  return TensorSpec{name, {1, 2, kRingModelContextLen}};
}

SyntheticSigSpec RingCacheUpdateSpec(absl::string_view key, int seq_len,
                                     int ring_len) {
  return SyntheticSigSpec{key,
                          {Int32Spec("input_pos", {seq_len}),
                           {"kv_cache_k_0", {1, 1, kRingModelContextLen, kDim}},
                           {"kv_cache_v_0", {1, 1, kDim, kRingModelContextLen}},
                           {"kv_cache_k_1", {1, 1, ring_len, kDim}},
                           {"kv_cache_v_1", {1, 1, kDim, ring_len}},
                           ConvStateSpec("kv_cache_c_2"),
                           {"kv_slice_k_0", {1, 1, seq_len, kDim}},
                           {"kv_slice_v_0", {1, 1, kDim, seq_len}},
                           {"kv_slice_k_1", {1, 1, seq_len, kDim}},
                           {"kv_slice_v_1", {1, 1, kDim, seq_len}},
                           ConvStateSpec("kv_slice_c_2")},
                          {{"kv_cache_k_0", {1, 1, kRingModelContextLen, kDim}},
                           {"kv_cache_v_0", {1, 1, kDim, kRingModelContextLen}},
                           {"kv_cache_k_1", {1, 1, ring_len, kDim}},
                           {"kv_cache_v_1", {1, 1, kDim, ring_len}},
                           ConvStateSpec("kv_cache_c_2")}};
}

std::unique_ptr<SyntheticNpuModelResources> MakeSyntheticRingBufferNpuModel(
    ::litert::Environment& env, int ring_len) {
  auto decoder_inputs = [&](int seq_len) {
    return std::vector<TensorSpec>{
        {"mask_global", {1, 1, seq_len, kRingModelContextLen}},
        {"pos_emb_cos", {1, seq_len, 1, kDim}},
        {"pos_emb_sin", {1, seq_len, 1, kDim}},
        {"kv_cache_k_0", {1, 1, kRingModelContextLen, kDim}},
        {"kv_cache_v_0", {1, 1, kDim, kRingModelContextLen}},
        {"kv_cache_k_1", {1, 1, ring_len, kDim}},
        {"kv_cache_v_1", {1, 1, kDim, ring_len}},
        ConvStateSpec("kv_cache_c_2"),
        {"embeddings", {1, seq_len, kDim}}};
  };
  auto decoder_outputs = [&](int seq_len) {
    return std::vector<TensorSpec>{{"kv_slice_k_0", {1, 1, seq_len, kDim}},
                                   {"kv_slice_v_0", {1, 1, kDim, seq_len}},
                                   {"kv_slice_k_1", {1, 1, seq_len, kDim}},
                                   {"kv_slice_v_1", {1, 1, kDim, seq_len}},
                                   ConvStateSpec("kv_slice_c_2")};
  };
  std::vector<TensorSpec> decode_outputs = decoder_outputs(1);
  decode_outputs.push_back({"logits", {1, 1, kVocabSize}});

  auto resources =
      std::make_unique<SyntheticNpuModelResources>(kRingModelContextLen);
  resources->AddModel(env, proto::LlmMetadata::TF_LITE_PREFILL_DECODE,
                      {{"prefill_4", decoder_inputs(kPrefillLen),
                        decoder_outputs(kPrefillLen), /*output_value=*/1.0f},
                       {"decode", decoder_inputs(1), decode_outputs,
                        /*output_value=*/2.0f}});
  resources->AddModel(
      env, proto::LlmMetadata::TF_LITE_AUX,
      {{"prefill_mask_4",
        {Int32Spec("time_step", {1}),
         Int32Spec("input_tokens", {1, kPrefillLen})},
        {{"mask_global", {1, 1, kPrefillLen, kRingModelContextLen}}}},
       {"decode_mask",
        {Int32Spec("time_step", {1}), Int32Spec("input_tokens", {1, 1})},
        {{"mask_global", {1, 1, 1, kRingModelContextLen}}}},
       {"prefill_rope_4",
        {Int32Spec("input_pos", {kPrefillLen})},
        {{"pos_emb_cos", {1, kPrefillLen, 1, kDim}},
         {"pos_emb_sin", {1, kPrefillLen, 1, kDim}}}},
       {"decode_rope",
        {Int32Spec("input_pos", {1})},
        {{"pos_emb_cos", {1, 1, 1, kDim}}, {"pos_emb_sin", {1, 1, 1, kDim}}}},
       RingCacheUpdateSpec("prefill_cache_update_4", kPrefillLen, ring_len),
       RingCacheUpdateSpec("decode_cache_update", 1, ring_len)});
  resources->AddModel(env, proto::LlmMetadata::TF_LITE_EMBEDDER,
                      {{"prefill_embedder_4",
                        {Int32Spec("token_ids", {1, kPrefillLen})},
                        {{"embeddings", {1, kPrefillLen, kDim}}}},
                       {"decode_embedder",
                        {Int32Spec("token_ids", {1, 1})},
                        {{"embeddings", {1, 1, kDim}}}}});
  return resources;
}

// Prefills `ids` (as one prefill call).
absl::Status PrefillIds(LlmLiteRtNpuCompiledModelExecutor& executor,
                        ::litert::Environment& env,
                        const std::vector<int32_t>& ids) {
  auto tokens = TensorBuffer::CreateManaged(
      env, ::litert::TensorBufferType::kHostMemory,
      MakeType(ElementType::Int32, {1, static_cast<int32_t>(ids.size())}),
      ids.size() * sizeof(int32_t));
  if (!tokens.HasValue()) {
    return absl::InternalError(tokens.Error().Message());
  }
  if (auto written = tokens->Write<int32_t>(absl::MakeConstSpan(ids));
      !written.HasValue()) {
    return absl::InternalError(written.Error().Message());
  }
  return executor.Prefill(ExecutorInputs(ExecutorTextData(std::move(*tokens)),
                                         std::nullopt, std::nullopt));
}

// Reads the ring buffer and the conv state of the ring buffer model from a
// clone of the executor's context.
absl::StatusOr<absl::flat_hash_map<std::string, std::vector<float>>>
ReadRingBufferAndConvState(const LlmLiteRtNpuCompiledModelExecutor& executor) {
  LITERT_ASSIGN_OR_RETURN(std::unique_ptr<LlmContext> context,
                          executor.CloneContext());
  auto* state = dynamic_cast<LegacyMapState*>(
      static_cast<LlmProcessedContext&>(context->processed_context())
          .state()
          .get());
  if (state == nullptr) {
    return absl::InternalError("Expected a LegacyMapState.");
  }
  absl::flat_hash_map<std::string, std::vector<float>> contents;
  for (const char* name : {"kv_cache_k_1", "kv_cache_v_1", "kv_cache_c_2"}) {
    TensorBuffer& buffer = state->buffers().at(name);
    LITERT_ASSIGN_OR_RETURN(size_t size, buffer.PackedSize());
    std::vector<float> values(size / sizeof(float));
    LITERT_RETURN_IF_ERROR(buffer.Read<float>(absl::MakeSpan(values)));
    contents.insert_or_assign(name, std::move(values));
  }
  return contents;
}

class LlmLiteRtNpuSaveContextTest : public LlmLiteRtNpuDefaultEnvironmentTest {
 protected:
  // Creates an executor for the ring buffer model, which needs the HW KV cache
  // update.
  absl::StatusOr<std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor>>
  CreateRingBufferExecutor(int ring_len = kRingLen) {
    if (ring_resources_ != nullptr) {
      return absl::FailedPreconditionError("One ring buffer model per test.");
    }
    ring_resources_ = MakeSyntheticRingBufferNpuModel(*env_, ring_len);
    LlmExecutorSettings settings = *settings_;
    settings.SetMaxNumTokens(kRingModelContextLen);
    absl::StatusOr<NpuConfig> npu_config =
        settings.MutableBackendConfig<NpuConfig>();
    if (!npu_config.ok()) {
      return npu_config.status();
    }
    npu_config->use_hw_cache_update_for_npu = true;
    settings.SetBackendConfig(*npu_config);
    return LlmLiteRtNpuCompiledModelExecutor::Create(settings, *ring_resources_,
                                                     *env_);
  }

  std::unique_ptr<SyntheticNpuModelResources> ring_resources_;
};

// Rolling back more than one token after the ring buffer wrapped around
// requires restoring a saved context: until then, prefill, `CloneContext`,
// `SaveContext` and moving to another step fail, since the ring buffer holds
// the entries of the rolled back steps.
TEST_F(LlmLiteRtNpuSaveContextTest, RollbackAfterWrapAroundRequiresRestore) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateRingBufferExecutor());
  ASSERT_OK(PrefillIds(*executor, *env_, {1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(const int saved_step, executor->GetCurrentStep());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ProcessedContext> saved,
                       executor->SaveContext());
  // The ring buffer (layer 1) and the conv state (layer 2) are saved, the
  // global KV cache (layer 0) is not.
  auto* saved_context = dynamic_cast<LlmProcessedContext*>(saved.get());
  ASSERT_NE(saved_context, nullptr);
  auto* saved_state =
      dynamic_cast<LegacyMapState*>(saved_context->state().get());
  ASSERT_NE(saved_state, nullptr);
  EXPECT_EQ(saved_state->buffers().size(), 3);
  EXPECT_TRUE(saved_state->Contains("kv_cache_k_1"));
  EXPECT_TRUE(saved_state->Contains("kv_cache_v_1"));
  EXPECT_TRUE(saved_state->Contains("kv_cache_c_2"));
  EXPECT_EQ(saved_context->processed_tokens().TokenCount(), saved_step);

  // Wraps the ring buffer around.
  ASSERT_OK(PrefillIds(*executor, *env_, {4, 5, 6, 7, 8, 9, 10, 11}));
  ASSERT_OK_AND_ASSIGN(const int wrapped_step, executor->GetCurrentStep());
  ASSERT_GT(wrapped_step, kRingLen);

  ASSERT_OK(executor->SetCurrentStep(saved_step));
  EXPECT_THAT(PrefillIds(*executor, *env_, {4}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(executor->CloneContext(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(executor->SaveContext(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(executor->SetCurrentStep(saved_step + 1),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  ASSERT_OK(executor->RestoreContext(std::move(saved)));
  ASSERT_OK_AND_ASSIGN(const int restored_step, executor->GetCurrentStep());
  EXPECT_EQ(restored_step, saved_step);
  ASSERT_OK(PrefillIds(*executor, *env_, {4, 5}));
  ASSERT_OK(executor->CloneContext().status());
}

// The decodes after `SaveContext` overwrite the ring buffer past a wrap-around
// and the conv state; `RestoreContext` brings back the saved contents of both.
TEST_F(LlmLiteRtNpuSaveContextTest,
       RestoreContextRestoresRingBufferAndConvState) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateRingBufferExecutor());
  ASSERT_OK(PrefillIds(*executor, *env_, {1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(const int saved_step, executor->GetCurrentStep());
  ASSERT_OK_AND_ASSIGN(auto saved_contents,
                       ReadRingBufferAndConvState(*executor));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ProcessedContext> saved,
                       executor->SaveContext());

  // Decodes positions 2 to 8; position 8 takes the ring buffer slot of 0.
  for (int i = 0; i < 7; ++i) {
    ASSERT_OK(executor->Decode());
  }
  ASSERT_OK_AND_ASSIGN(auto decoded_contents,
                       ReadRingBufferAndConvState(*executor));
  for (const auto& [name, values] : saved_contents) {
    ASSERT_NE(decoded_contents.at(name), values) << name;
  }

  ASSERT_OK(executor->SetCurrentStep(saved_step));
  ASSERT_OK(executor->RestoreContext(std::move(saved)));
  ASSERT_OK_AND_ASSIGN(auto restored_contents,
                       ReadRingBufferAndConvState(*executor));
  for (const auto& [name, values] : saved_contents) {
    EXPECT_EQ(restored_contents.at(name), values) << name;
  }
}

// A one-token rollback (e.g. dropping a stop token) and rolling back before the
// ring buffer wrapped around need no restore.
TEST_F(LlmLiteRtNpuSaveContextTest, RollbackWithoutWrapAroundNeedsNoRestore) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateRingBufferExecutor());
  ASSERT_OK(PrefillIds(*executor, *env_, {1, 2, 3}));
  ASSERT_OK(executor->SetCurrentStep(1));
  ASSERT_OK(PrefillIds(*executor, *env_, {2, 3, 4, 5, 6, 7, 8, 9, 10, 11}));
  ASSERT_OK_AND_ASSIGN(const int step, executor->GetCurrentStep());
  ASSERT_OK(executor->SetCurrentStep(step - 1));
  ASSERT_OK(PrefillIds(*executor, *env_, {12}));
}

// A context saved before the executor switches to a context size with other
// ring buffers can't restore them, and restoring it changes no state.
TEST_F(LlmLiteRtNpuSaveContextTest, RestoreFailsForOtherRingBuffers) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateRingBufferExecutor());
  ASSERT_OK(PrefillIds(*executor, *env_, {1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(const int step, executor->GetCurrentStep());
  auto other = std::make_unique<LlmProcessedContext>(
      /*lora_id=*/std::nullopt,
      std::make_unique<LegacyMapState>(
          absl::flat_hash_map<std::string, ::litert::TensorBuffer>()));
  EXPECT_THAT(executor->RestoreContext(std::move(other)),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  ASSERT_OK_AND_ASSIGN(const int step_after, executor->GetCurrentStep());
  EXPECT_EQ(step_after, step);
  ASSERT_OK(PrefillIds(*executor, *env_, {4}));
}

// Without a ring buffer or a conv state, `SaveContext` copies no buffers, and
// rolling back more than one token needs no restore. A context saved after a
// rollback holds the processed tokens up to the current step (they are rolled
// back lazily).
TEST_F(LlmLiteRtNpuSaveContextTest, WithoutRingBufferSavesNoBuffers) {
  std::unique_ptr<SyntheticNpuModelResources> resources =
      MakeSyntheticNpuModel(*env_);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor,
      LlmLiteRtNpuCompiledModelExecutor::Create(*settings_, *resources, *env_));
  ASSERT_OK(PrefillIds(*executor, *env_, {1, 2, 3, 4, 5}));
  EXPECT_THAT(executor->SetCurrentStep(6),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ASSERT_OK(executor->SetCurrentStep(2));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ProcessedContext> saved,
                       executor->SaveContext());
  auto* saved_context = dynamic_cast<LlmProcessedContext*>(saved.get());
  ASSERT_NE(saved_context, nullptr);
  auto* saved_state =
      dynamic_cast<LegacyMapState*>(saved_context->state().get());
  ASSERT_NE(saved_state, nullptr);
  EXPECT_TRUE(saved_state->buffers().empty());
  EXPECT_EQ(saved_context->processed_tokens().TokenCount(), 2);
  ASSERT_OK(PrefillIds(*executor, *env_, {6, 7}));
  ASSERT_OK(executor->SetCurrentStep(2));
  ASSERT_OK(executor->RestoreContext(std::move(saved)));
  ASSERT_OK_AND_ASSIGN(const int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 2);
  ASSERT_OK(PrefillIds(*executor, *env_, {6, 7}));
}

// Returns the bytes of the buffers of a `RuntimeState::local_state`, by name.
absl::StatusOr<std::vector<std::pair<std::string, std::vector<char>>>>
LocalStateBytes(const RuntimeState& runtime_state) {
  const auto* state =
      dynamic_cast<const LegacyMapState*>(runtime_state.local_state.get());
  if (state == nullptr) {
    return absl::InvalidArgumentError("No LegacyMapState local_state.");
  }
  std::vector<std::pair<std::string, std::vector<char>>> bytes;
  for (const auto& [name, buffer] : state->buffers()) {
    auto size = buffer.PackedSize();
    if (!size.HasValue()) {
      return absl::InternalError(size.Error().Message());
    }
    auto lock = ::litert::TensorBufferScopedLock::Create(
        const_cast<TensorBuffer&>(buffer), TensorBuffer::LockMode::kRead);
    if (!lock.HasValue()) {
      return absl::InternalError(lock.Error().Message());
    }
    const char* data = static_cast<const char*>(lock->second);
    bytes.push_back({name, std::vector<char>(data, data + *size)});
  }
  std::sort(bytes.begin(), bytes.end());
  return bytes;
}

// Returns `runtime_state` with a copy of its `local_state` whose bytes are all
// `byte`, to tell which copy the executor restored (the synthetic models write
// zeros, ones or twos to the KV cache).
absl::StatusOr<RuntimeState> WithMarkedLocalState(RuntimeState runtime_state,
                                                  char byte) {
  if (runtime_state.local_state == nullptr) {
    return absl::InvalidArgumentError("No local_state.");
  }
  auto copy = runtime_state.local_state->DeepCopy();
  if (!copy.ok()) {
    return copy.status();
  }
  auto* state = dynamic_cast<LegacyMapState*>(copy->get());
  if (state == nullptr) {
    return absl::InvalidArgumentError("No LegacyMapState local_state.");
  }
  for (auto& [name, buffer] : state->buffers()) {
    auto size = buffer.PackedSize();
    if (!size.HasValue()) {
      return absl::InternalError(size.Error().Message());
    }
    auto lock = ::litert::TensorBufferScopedLock::Create(
        buffer, TensorBuffer::LockMode::kWrite);
    if (!lock.HasValue()) {
      return absl::InternalError(lock.Error().Message());
    }
    std::memset(lock->second, byte, *size);
  }
  runtime_state.local_state = *std::move(copy);
  return runtime_state;
}

// Returns whether all the bytes of the `local_state` of `runtime_state` are
// `byte`.
bool LocalStateIsMarked(const RuntimeState& runtime_state, char byte) {
  auto bytes = LocalStateBytes(runtime_state);
  if (!bytes.ok() || bytes->empty()) {
    return false;
  }
  for (const auto& [name, data] : *bytes) {
    for (char c : data) {
      if (c != byte) {
        return false;
      }
    }
  }
  return true;
}

// The resource manager clones a context handler (e.g. `Conversation::Clone()`)
// with the executor's runtime config and state, and switches between a clone
// and its source, which share the processed context, with
// `UpdateRuntimeState`: backward and forward, up to the processed tokens, which
// are rolled back lazily (the resource manager tells from them which handler
// is the longest).
TEST_F(LlmLiteRtNpuSaveContextTest, RuntimeStateSwitchesBackwardAndForward) {
  std::unique_ptr<SyntheticNpuModelResources> resources =
      MakeSyntheticNpuModel(*env_);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor,
      LlmLiteRtNpuCompiledModelExecutor::Create(*settings_, *resources, *env_));
  ASSERT_OK(PrefillIds(*executor, *env_, {1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(RuntimeConfig runtime_config,
                       executor->GetRuntimeConfig());
  EXPECT_TRUE(runtime_config.sampler_params.has_value());
  ASSERT_OK_AND_ASSIGN(RuntimeState source_state, executor->GetRuntimeState());
  EXPECT_EQ(source_state.current_step, 3);
  // No ring buffer: nothing to copy.
  EXPECT_EQ(source_state.local_state, nullptr);

  // The clone continues past the source's step.
  ASSERT_OK(PrefillIds(*executor, *env_, {4, 5}));
  ASSERT_OK_AND_ASSIGN(RuntimeState clone_state, executor->GetRuntimeState());
  EXPECT_EQ(clone_state.current_step, 5);

  // Switches back to the source: the processed tokens are not rolled back yet.
  ASSERT_OK(executor->UpdateRuntimeState(source_state));
  EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(3));
  ASSERT_OK_AND_ASSIGN(const ProcessedTokens* processed_tokens,
                       executor->GetProcessedTokens());
  EXPECT_EQ(processed_tokens->TokenCount(), 5);
  // And forward to the clone again.
  ASSERT_OK(executor->UpdateRuntimeState(clone_state));
  EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(5));
  // Not past the processed tokens.
  RuntimeState past_state = clone_state;
  past_state.current_step = 6;
  EXPECT_THAT(executor->UpdateRuntimeState(past_state),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // The source prefills and decodes from its step.
  ASSERT_OK(executor->UpdateRuntimeState(source_state));
  ASSERT_OK(PrefillIds(*executor, *env_, {6, 7}));
  EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(5));
  ASSERT_OK(executor->DecodeLogits(ExecutorInputs()).status());
}

// A decode right after switching back to the source (without a prefill)
// processes the token before the source's step again: it was the source's
// pending input token, which the clone's later steps processed.
TEST_F(LlmLiteRtNpuSaveContextTest, RuntimeStateSwitchThenDecode) {
  std::unique_ptr<SyntheticNpuModelResources> resources =
      MakeSyntheticNpuModel(*env_);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor> executor,
      LlmLiteRtNpuCompiledModelExecutor::Create(*settings_, *resources, *env_));
  ASSERT_OK(PrefillIds(*executor, *env_, {1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(RuntimeState source_state, executor->GetRuntimeState());
  // The clone's turn.
  ASSERT_OK(PrefillIds(*executor, *env_, {4, 5}));
  ASSERT_OK(executor->UpdateRuntimeState(source_state));
  ASSERT_OK(executor->DecodeLogits(ExecutorInputs()).status());
  // DecodeLogits decodes the pending input token without adding a new one, so
  // the step stays at the processed token count (3), as after a prefill.
  EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(3));
}

// With a ring buffer, the runtime state holds a copy of the ring buffers, so
// that switching back to the source after the clone wrapped the ring buffer
// around restores the source's ring buffers, and switching to the clone again
// restores the clone's.
TEST_F(LlmLiteRtNpuSaveContextTest, RuntimeStateRestoresRingBuffers) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateRingBufferExecutor());
  ASSERT_OK(PrefillIds(*executor, *env_, {1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(RuntimeState source_state, executor->GetRuntimeState());
  ASSERT_NE(source_state.local_state, nullptr);
  ASSERT_OK_AND_ASSIGN(auto source_ring, LocalStateBytes(source_state));
  // The ring buffers (layer 1) and the conv state (layer 2), not the global KV
  // cache (layer 0).
  ASSERT_EQ(source_ring.size(), 3);
  EXPECT_EQ(source_ring[0].first, "kv_cache_c_2");
  EXPECT_EQ(source_ring[1].first, "kv_cache_k_1");
  EXPECT_EQ(source_ring[2].first, "kv_cache_v_1");
  ASSERT_OK_AND_ASSIGN(RuntimeState marked_source_state,
                       WithMarkedLocalState(source_state, 0x11));

  // The clone wraps the ring buffer around.
  ASSERT_OK(PrefillIds(*executor, *env_, {4, 5, 6, 7, 8, 9, 10, 11}));
  ASSERT_OK_AND_ASSIGN(RuntimeState clone_state, executor->GetRuntimeState());
  ASSERT_GT(clone_state.current_step, kRingLen);
  ASSERT_OK_AND_ASSIGN(RuntimeState marked_clone_state,
                       WithMarkedLocalState(clone_state, 0x22));

  // Back to the source: its ring buffers.
  ASSERT_OK(executor->UpdateRuntimeState(marked_source_state));
  ASSERT_OK_AND_ASSIGN(RuntimeState restored, executor->GetRuntimeState());
  EXPECT_EQ(restored.current_step, source_state.current_step);
  EXPECT_TRUE(LocalStateIsMarked(restored, 0x11));
  // The ring buffers don't hold the clone's entries after the source's step,
  // so the step can't move forward over them.
  EXPECT_THAT(executor->SetCurrentStep(source_state.current_step + 1),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  // To the clone again: its ring buffers.
  ASSERT_OK(executor->UpdateRuntimeState(marked_clone_state));
  ASSERT_OK_AND_ASSIGN(restored, executor->GetRuntimeState());
  EXPECT_EQ(restored.current_step, clone_state.current_step);
  EXPECT_TRUE(LocalStateIsMarked(restored, 0x22));

  // The source continues, processing its last token again (the copy of its
  // ring buffers was taken while it was pending).
  ASSERT_OK(executor->UpdateRuntimeState(source_state));
  ASSERT_OK(PrefillIds(*executor, *env_, {4}));
  EXPECT_THAT(executor->GetCurrentStep(),
              IsOkAndHolds(source_state.current_step + 1));
  ASSERT_OK(executor->DecodeLogits(ExecutorInputs()).status());
}

// Without a ring buffer, the runtime state holds a copy of the conv state,
// which every step of the clone overwrites, so that switching back to the
// source restores the source's conv state.
TEST_F(LlmLiteRtNpuSaveContextTest,
       RuntimeStateRestoresConvStateWithoutRingBuffer) {
  ASSERT_OK_AND_ASSIGN(auto executor,
                       CreateRingBufferExecutor(kRingModelContextLen));
  ASSERT_OK(PrefillIds(*executor, *env_, {1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(RuntimeState source_state, executor->GetRuntimeState());
  ASSERT_OK_AND_ASSIGN(auto source_copy, LocalStateBytes(source_state));
  ASSERT_EQ(source_copy.size(), 1);
  EXPECT_EQ(source_copy[0].first, "kv_cache_c_2");
  ASSERT_OK_AND_ASSIGN(RuntimeState marked_source_state,
                       WithMarkedLocalState(source_state, 0x44));

  // The clone's turn.
  ASSERT_OK(executor->Decode());
  ASSERT_OK_AND_ASSIGN(RuntimeState clone_state, executor->GetRuntimeState());
  EXPECT_FALSE(LocalStateIsMarked(clone_state, 0x44));

  ASSERT_OK(executor->UpdateRuntimeState(marked_source_state));
  ASSERT_OK_AND_ASSIGN(RuntimeState restored, executor->GetRuntimeState());
  EXPECT_EQ(restored.current_step, source_state.current_step);
  EXPECT_TRUE(LocalStateIsMarked(restored, 0x44));
  ASSERT_OK(PrefillIds(*executor, *env_, {4}));
}

// A runtime state without the copy of the ring buffers (e.g. from another
// executor) can't restore them: after the ring buffer wrapped around, the next
// prefill fails instead of using the clone's entries.
TEST_F(LlmLiteRtNpuSaveContextTest,
       RuntimeStateWithoutRingBufferCopyRequiresRestore) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateRingBufferExecutor());
  ASSERT_OK(PrefillIds(*executor, *env_, {1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(RuntimeState source_state, executor->GetRuntimeState());
  source_state.local_state = nullptr;
  ASSERT_OK(PrefillIds(*executor, *env_, {4, 5, 6, 7, 8, 9, 10, 11}));
  ASSERT_OK(executor->UpdateRuntimeState(source_state));
  EXPECT_THAT(PrefillIds(*executor, *env_, {4}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

// `CloneContext` (with which the resource manager parks a context handler that
// does not share the processed context of the next one) includes the copy of
// the ring buffers in its runtime state, and `RestoreContext` applies it after
// restoring the whole KV cache, which may hold another handler's ring buffers.
TEST_F(LlmLiteRtNpuSaveContextTest, RestoreContextAppliesRingBufferCopy) {
  ASSERT_OK_AND_ASSIGN(auto executor, CreateRingBufferExecutor());
  ASSERT_OK(PrefillIds(*executor, *env_, {1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(RuntimeState source_state, executor->GetRuntimeState());
  ASSERT_OK_AND_ASSIGN(RuntimeState marked_source_state,
                       WithMarkedLocalState(source_state, 0x33));
  ASSERT_OK(PrefillIds(*executor, *env_, {4, 5, 6, 7, 8, 9, 10, 11}));
  // A full copy at the clone's step, with the source's runtime state.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> context,
                       executor->CloneContext());
  EXPECT_NE(context->runtime_state().local_state, nullptr);
  context->runtime_state() = marked_source_state;
  ASSERT_OK(executor->RestoreContext(std::move(context)));
  ASSERT_OK_AND_ASSIGN(RuntimeState restored, executor->GetRuntimeState());
  EXPECT_EQ(restored.current_step, source_state.current_step);
  EXPECT_TRUE(LocalStateIsMarked(restored, 0x33));
  ASSERT_OK(PrefillIds(*executor, *env_, {4}));
}

// Without a ring buffer, `RestoreContext` applies the copy of the conv state.
TEST_F(LlmLiteRtNpuSaveContextTest,
       RestoreContextAppliesConvStateCopyWithoutRingBuffer) {
  ASSERT_OK_AND_ASSIGN(auto executor,
                       CreateRingBufferExecutor(kRingModelContextLen));
  ASSERT_OK(PrefillIds(*executor, *env_, {1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(RuntimeState source_state, executor->GetRuntimeState());
  ASSERT_OK_AND_ASSIGN(RuntimeState marked_source_state,
                       WithMarkedLocalState(source_state, 0x55));
  ASSERT_OK(executor->Decode());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> context,
                       executor->CloneContext());
  context->runtime_state() = marked_source_state;
  ASSERT_OK(executor->RestoreContext(std::move(context)));
  ASSERT_OK_AND_ASSIGN(RuntimeState restored, executor->GetRuntimeState());
  EXPECT_EQ(restored.current_step, source_state.current_step);
  EXPECT_TRUE(LocalStateIsMarked(restored, 0x55));
  ASSERT_OK(PrefillIds(*executor, *env_, {4}));
}

}  // namespace
}  // namespace litert::lm
