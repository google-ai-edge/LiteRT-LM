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

#include "runtime/executor/llm_litert_npu_compiled_model_executor.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

using ::litert::ElementType;
using ::litert::Layout;
using ::litert::RankedTensorType;
using ::litert::TensorBuffer;
using ::litert::TensorBufferScopedLock;
using ::testing::ElementsAre;
using ::testing::Not;
using ::testing::status::StatusIs;

constexpr int kPrefillLen = 4;
constexpr int kContextLen = 8;
constexpr int kLocalRingbufferLen = 4;
constexpr int kDim = 4;
constexpr int kVocabSize = 8;

RankedTensorType MakeType(ElementType type, const std::vector<int32_t>& dims) {
  ::litert::Dimensions dimensions;
  for (int32_t d : dims) {
    dimensions.push_back(d);
  }
  return RankedTensorType(type, Layout(std::move(dimensions)));
}

struct TensorSpec {
  absl::string_view name;
  std::vector<int32_t> dims;
  tflite::TensorType type = tflite::TensorType_FLOAT32;
};

struct ZeroSigSpec {
  absl::string_view key;
  std::vector<TensorSpec> inputs;
  std::vector<TensorSpec> outputs;
};

uint32_t AddFloatBuffer(
    flatbuffers::FlatBufferBuilder& builder,
    std::vector<flatbuffers::Offset<tflite::Buffer>>& buffers,
    const std::vector<float>& values) {
  buffers.push_back(tflite::CreateBuffer(
      builder,
      builder.CreateVector(reinterpret_cast<const uint8_t*>(values.data()),
                           values.size() * sizeof(float))));
  return static_cast<uint32_t>(buffers.size() - 1);
}

size_t ElementCount(const std::vector<int32_t>& dims) {
  size_t count = 1;
  for (int32_t d : dims) {
    count *= d;
  }
  return count;
}

// Builds a TFLite flatbuffer whose outputs are all ABS(zero_constant).
std::vector<uint8_t> BuildZeroModelBuffer(absl::Span<const ZeroSigSpec> specs) {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector(
      {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ABS)});
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(builder)};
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
      const uint32_t zero_buf = AddFloatBuffer(
          builder, buffers, std::vector<float>(ElementCount(out.dims), 0.0f));
      const int32_t zero_idx = tensors.size();
      tensors.push_back(make_tensor(out, zero_buf, "_zero"));
      const int32_t out_idx = tensors.size();
      tensors.push_back(make_tensor(out, /*buf_idx=*/0));
      ops.push_back(tflite::CreateOperator(builder, /*opcode_index=*/0,
                                           builder.CreateVector({zero_idx}),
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

// Builds `TF_LITE_EMBEDDER` mapping each non-negative token ID `t` to the
// constant vector `[t + 1.0f, ..., t + 1.0f]` across `kDim` channels.
std::vector<uint8_t> BuildEmbedderModelBuffer() {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector(
      {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_CAST),
       tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_RESHAPE),
       tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD)});
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(builder)};
  auto make_tensor = [&](const std::vector<int32_t>& dims,
                         tflite::TensorType type, uint32_t buf_idx,
                         absl::string_view name) {
    return tflite::CreateTensor(builder, builder.CreateVector(dims), type,
                                buf_idx,
                                builder.CreateString(name.data(), name.size()));
  };
  auto make_map = [&](absl::string_view name, uint32_t idx) {
    return tflite::CreateTensorMap(
        builder, builder.CreateString(name.data(), name.size()), idx);
  };

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;

  auto add_sig = [&](absl::string_view sig_name, int32_t seq_len) {
    const uint32_t ones_buf = AddFloatBuffer(
        builder, buffers, std::vector<float>(seq_len * kDim, 1.0f));
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
        make_tensor({1, seq_len}, tflite::TensorType_INT32, 0, "token_ids"),
        make_tensor({1, seq_len}, tflite::TensorType_FLOAT32, 0, "tok_f32"),
        make_tensor({1, seq_len, 1}, tflite::TensorType_FLOAT32, 0,
                    "tok_reshaped"),
        make_tensor({1, seq_len, kDim}, tflite::TensorType_FLOAT32, ones_buf,
                    "ones"),
        make_tensor({1, seq_len, kDim}, tflite::TensorType_FLOAT32, 0,
                    "embeddings"),
    };
    auto cast_op = tflite::CreateOperator(builder, /*opcode_index=*/0,
                                          builder.CreateVector<int32_t>({0}),
                                          builder.CreateVector<int32_t>({1}));
    auto reshape_op = tflite::CreateOperator(
        builder, /*opcode_index=*/1, builder.CreateVector<int32_t>({1}),
        builder.CreateVector<int32_t>({2}),
        tflite::BuiltinOptions_ReshapeOptions,
        tflite::CreateReshapeOptions(
            builder, builder.CreateVector<int32_t>({1, seq_len, 1}))
            .Union());
    auto add_op = tflite::CreateOperator(builder, /*opcode_index=*/2,
                                         builder.CreateVector<int32_t>({2, 3}),
                                         builder.CreateVector<int32_t>({4}));
    const uint32_t sg_idx = subgraphs.size();
    auto key_str = builder.CreateString(sig_name.data(), sig_name.size());
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors),
        builder.CreateVector<int32_t>({0}), builder.CreateVector<int32_t>({4}),
        builder.CreateVector({cast_op, reshape_op, add_op}), key_str));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector({make_map("token_ids", 0)}),
        builder.CreateVector({make_map("embeddings", 4)}), key_str, sg_idx));
  };

  add_sig("prefill_embedder_4", kPrefillLen);
  add_sig("decode_embedder", 1);

  tflite::FinishModelBuffer(
      builder, tflite::CreateModel(builder, /*version=*/3, opcodes,
                                   builder.CreateVector(subgraphs),
                                   builder.CreateString("embedder"),
                                   builder.CreateVector(buffers), 0, 0,
                                   builder.CreateVector(sig_defs)));
  return {builder.GetBufferPointer(),
          builder.GetBufferPointer() + builder.GetSize()};
}

// Builds `TF_LITE_PER_LAYER_EMBEDDER` using `GATHER` over `[kVocabSize, kDim]`
// so negative sentinel token IDs fail unless clamped to `[0, kVocabSize)`.
std::vector<uint8_t> BuildPerLayerEmbedderModelBuffer() {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector(
      {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_GATHER)});
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(builder)};
  const uint32_t table_buf = AddFloatBuffer(
      builder, buffers, std::vector<float>(kVocabSize * kDim, 0.5f));
  auto make_tensor = [&](const std::vector<int32_t>& dims,
                         tflite::TensorType type, uint32_t buf_idx,
                         absl::string_view name) {
    return tflite::CreateTensor(builder, builder.CreateVector(dims), type,
                                buf_idx,
                                builder.CreateString(name.data(), name.size()));
  };
  auto make_map = [&](absl::string_view name, uint32_t idx) {
    return tflite::CreateTensorMap(
        builder, builder.CreateString(name.data(), name.size()), idx);
  };

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;
  auto add_sig = [&](absl::string_view sig_name, int32_t seq_len) {
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
        make_tensor({kVocabSize, kDim}, tflite::TensorType_FLOAT32, table_buf,
                    "ple_table"),
        make_tensor({1, seq_len}, tflite::TensorType_INT32, 0, "token_ids"),
        make_tensor({1, seq_len, kDim}, tflite::TensorType_FLOAT32, 0,
                    "embeddings"),
    };
    auto gather_op = tflite::CreateOperator(
        builder, /*opcode_index=*/0, builder.CreateVector<int32_t>({0, 1}),
        builder.CreateVector<int32_t>({2}),
        tflite::BuiltinOptions_GatherOptions,
        tflite::CreateGatherOptions(builder, /*axis=*/0).Union());
    const uint32_t sg_idx = subgraphs.size();
    auto key_str = builder.CreateString(sig_name.data(), sig_name.size());
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors),
        builder.CreateVector<int32_t>({1}), builder.CreateVector<int32_t>({2}),
        builder.CreateVector({gather_op}), key_str));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector({make_map("token_ids", 1)}),
        builder.CreateVector({make_map("embeddings", 2)}), key_str, sg_idx));
  };

  add_sig("prefill_per_layer_embedder_4", kPrefillLen);
  add_sig("decode_per_layer_embedder", 1);

  tflite::FinishModelBuffer(
      builder, tflite::CreateModel(builder, /*version=*/3, opcodes,
                                   builder.CreateVector(subgraphs),
                                   builder.CreateString("per_layer_embedder"),
                                   builder.CreateVector(buffers), 0, 0,
                                   builder.CreateVector(sig_defs)));
  return {builder.GetBufferPointer(),
          builder.GetBufferPointer() + builder.GetSize()};
}

// Builds `TF_LITE_PREFILL_DECODE` whose `kv_slice_k_0` directly echoes the
// `embeddings` input (reshaped to `[1, 1, seq_len, kDim]`) and whose `decode`
// logits always favor token ID `2`.
std::vector<uint8_t> BuildTextDecoderModelBuffer(
    int context_len, bool uses_ringbuffer = false,
    bool with_per_layer_embedder = false) {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector(
      {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ABS),
       tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_RESHAPE)});
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(builder)};
  auto make_tensor = [&](const std::vector<int32_t>& dims,
                         tflite::TensorType type, uint32_t buf_idx,
                         absl::string_view name) {
    return tflite::CreateTensor(builder, builder.CreateVector(dims), type,
                                buf_idx,
                                builder.CreateString(name.data(), name.size()));
  };
  auto make_map = [&](absl::string_view name, uint32_t idx) {
    return tflite::CreateTensorMap(
        builder, builder.CreateString(name.data(), name.size()), idx);
  };

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;

  auto add_sig = [&](absl::string_view sig_name, int32_t seq_len,
                     bool with_logits) {
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
    std::vector<int32_t> sg_in, sg_out;
    std::vector<flatbuffers::Offset<tflite::TensorMap>> in_maps, out_maps;
    std::vector<flatbuffers::Offset<tflite::Operator>> ops;

    auto push_in = [&](absl::string_view name, std::vector<int32_t> dims) {
      int32_t idx = tensors.size();
      tensors.push_back(make_tensor(dims, tflite::TensorType_FLOAT32, 0, name));
      sg_in.push_back(idx);
      in_maps.push_back(make_map(name, idx));
      return idx;
    };

    const int32_t mask_k_dim =
        uses_ringbuffer ? (context_len + seq_len) : context_len;
    const int32_t k0_seq_len =
        uses_ringbuffer ? kLocalRingbufferLen : context_len;
    const int32_t emb_idx = push_in("embeddings", {1, seq_len, kDim});
    push_in("mask_global", {1, 1, seq_len, mask_k_dim});
    push_in("pos_emb_cos", {1, seq_len, 1, kDim});
    push_in("pos_emb_sin", {1, seq_len, 1, kDim});
    push_in("kv_cache_k_0", {1, 1, k0_seq_len, kDim});
    push_in("kv_cache_v_0", {1, 1, kDim, k0_seq_len});
    if (uses_ringbuffer) {
      push_in("kv_cache_k_1", {1, 1, context_len, kDim});
      push_in("kv_cache_v_1", {1, 1, kDim, context_len});
    }
    if (with_per_layer_embedder) {
      push_in("per_layer_embeddings", {1, seq_len, kDim});
    }

    const int32_t k_slice_idx = tensors.size();
    tensors.push_back(make_tensor(
        {1, 1, seq_len, kDim}, tflite::TensorType_FLOAT32, 0, "kv_slice_k_0"));
    ops.push_back(tflite::CreateOperator(
        builder, /*opcode_index=*/1, builder.CreateVector<int32_t>({emb_idx}),
        builder.CreateVector<int32_t>({k_slice_idx}),
        tflite::BuiltinOptions_ReshapeOptions,
        tflite::CreateReshapeOptions(
            builder, builder.CreateVector<int32_t>({1, 1, seq_len, kDim}))
            .Union()));
    sg_out.push_back(k_slice_idx);
    out_maps.push_back(make_map("kv_slice_k_0", k_slice_idx));

    const uint32_t v_zeros_buf = AddFloatBuffer(
        builder, buffers, std::vector<float>(kDim * seq_len, 0.0f));
    const int32_t v_zero_idx = tensors.size();
    tensors.push_back(make_tensor({1, 1, kDim, seq_len},
                                  tflite::TensorType_FLOAT32, v_zeros_buf,
                                  "v_zero"));
    const int32_t v_slice_idx = tensors.size();
    tensors.push_back(make_tensor(
        {1, 1, kDim, seq_len}, tflite::TensorType_FLOAT32, 0, "kv_slice_v_0"));
    ops.push_back(
        tflite::CreateOperator(builder, /*opcode_index=*/0,
                               builder.CreateVector<int32_t>({v_zero_idx}),
                               builder.CreateVector<int32_t>({v_slice_idx})));
    sg_out.push_back(v_slice_idx);
    out_maps.push_back(make_map("kv_slice_v_0", v_slice_idx));

    if (uses_ringbuffer) {
      const uint32_t k1_zeros_buf = AddFloatBuffer(
          builder, buffers, std::vector<float>(seq_len * kDim, 0.0f));
      const int32_t k1_zero_idx = tensors.size();
      tensors.push_back(make_tensor({1, 1, seq_len, kDim},
                                    tflite::TensorType_FLOAT32, k1_zeros_buf,
                                    "k1_zero"));
      const int32_t k1_slice_idx = tensors.size();
      tensors.push_back(make_tensor({1, 1, seq_len, kDim},
                                    tflite::TensorType_FLOAT32, 0,
                                    "kv_slice_k_1"));
      ops.push_back(tflite::CreateOperator(
          builder, /*opcode_index=*/0,
          builder.CreateVector<int32_t>({k1_zero_idx}),
          builder.CreateVector<int32_t>({k1_slice_idx})));
      sg_out.push_back(k1_slice_idx);
      out_maps.push_back(make_map("kv_slice_k_1", k1_slice_idx));

      const uint32_t v1_zeros_buf = AddFloatBuffer(
          builder, buffers, std::vector<float>(kDim * seq_len, 0.0f));
      const int32_t v1_zero_idx = tensors.size();
      tensors.push_back(make_tensor({1, 1, kDim, seq_len},
                                    tflite::TensorType_FLOAT32, v1_zeros_buf,
                                    "v1_zero"));
      const int32_t v1_slice_idx = tensors.size();
      tensors.push_back(make_tensor({1, 1, kDim, seq_len},
                                    tflite::TensorType_FLOAT32, 0,
                                    "kv_slice_v_1"));
      ops.push_back(tflite::CreateOperator(
          builder, /*opcode_index=*/0,
          builder.CreateVector<int32_t>({v1_zero_idx}),
          builder.CreateVector<int32_t>({v1_slice_idx})));
      sg_out.push_back(v1_slice_idx);
      out_maps.push_back(make_map("kv_slice_v_1", v1_slice_idx));
    }

    if (with_logits) {
      std::vector<float> logits_vals(kVocabSize, 1.0f);
      logits_vals[2] = 10.0f;
      const uint32_t logits_const_buf =
          AddFloatBuffer(builder, buffers, logits_vals);
      const int32_t logits_const_idx = tensors.size();
      tensors.push_back(make_tensor({1, 1, kVocabSize},
                                    tflite::TensorType_FLOAT32,
                                    logits_const_buf, "logits_const"));
      const int32_t logits_idx = tensors.size();
      tensors.push_back(make_tensor({1, 1, kVocabSize},
                                    tflite::TensorType_FLOAT32, 0, "logits"));
      ops.push_back(tflite::CreateOperator(
          builder, /*opcode_index=*/0,
          builder.CreateVector<int32_t>({logits_const_idx}),
          builder.CreateVector<int32_t>({logits_idx})));
      sg_out.push_back(logits_idx);
      out_maps.push_back(make_map("logits", logits_idx));
    }

    const uint32_t sg_idx = subgraphs.size();
    auto key_str = builder.CreateString(sig_name.data(), sig_name.size());
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors), builder.CreateVector(sg_in),
        builder.CreateVector(sg_out), builder.CreateVector(ops), key_str));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector(in_maps), builder.CreateVector(out_maps),
        key_str, sg_idx));
  };

  add_sig("prefill_4", kPrefillLen, /*with_logits=*/false);
  add_sig("decode", 1, /*with_logits=*/true);

  tflite::FinishModelBuffer(
      builder, tflite::CreateModel(builder, /*version=*/3, opcodes,
                                   builder.CreateVector(subgraphs),
                                   builder.CreateString("text_decoder"),
                                   builder.CreateVector(buffers), 0, 0,
                                   builder.CreateVector(sig_defs)));
  return {builder.GetBufferPointer(),
          builder.GetBufferPointer() + builder.GetSize()};
}

// Builds `TF_LITE_END_OF_AUDIO` returning constant `-4.0f` across `kDim`.
std::vector<uint8_t> BuildEndOfAudioModelBuffer() {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector(
      {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD)});
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(builder)};
  const uint32_t neg_buf =
      AddFloatBuffer(builder, buffers, std::vector<float>(kDim, -2.0f));
  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
      tflite::CreateTensor(builder, builder.CreateVector<int32_t>({1, 1, kDim}),
                           tflite::TensorType_FLOAT32, neg_buf,
                           builder.CreateString("neg2")),
      tflite::CreateTensor(builder, builder.CreateVector<int32_t>({1, 1, kDim}),
                           tflite::TensorType_FLOAT32, 0,
                           builder.CreateString("embeddings")),
  };
  auto add_op = tflite::CreateOperator(builder, /*opcode_index=*/0,
                                       builder.CreateVector<int32_t>({0, 0}),
                                       builder.CreateVector<int32_t>({1}));
  auto key_str = builder.CreateString("serving_default");
  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs = {
      tflite::CreateSubGraph(builder, builder.CreateVector(tensors),
                             builder.CreateVector<int32_t>({}),
                             builder.CreateVector<int32_t>({1}),
                             builder.CreateVector({add_op}), key_str)};
  std::vector<flatbuffers::Offset<tflite::TensorMap>> out_maps = {
      tflite::CreateTensorMap(builder, builder.CreateString("embeddings"), 1)};
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs = {
      tflite::CreateSignatureDef(
          builder,
          builder.CreateVector<flatbuffers::Offset<tflite::TensorMap>>({}),
          builder.CreateVector(out_maps), key_str, 0)};
  tflite::FinishModelBuffer(
      builder, tflite::CreateModel(builder, /*version=*/3, opcodes,
                                   builder.CreateVector(subgraphs),
                                   builder.CreateString("end_of_audio"),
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
                std::vector<uint8_t> bytes) {
    buffers_.push_back(std::move(bytes));
    const auto& stored = buffers_.back();
    auto model = ::litert::Model::CreateFromBuffer(
        env, ::litert::BufferRef<uint8_t>(stored.data(), stored.size()));
    ABSL_CHECK(model.HasValue()) << model.Error().Message();
    models_.insert_or_assign(type, std::move(*model));
  }

  void SetExecutorMetadata(proto::ExecutorMetadata metadata) {
    executor_metadata_ = std::move(metadata);
  }

  absl::StatusOr<const ::litert::Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType type) override {
    auto it = models_.find(type);
    if (it == models_.end()) return absl::NotFoundError("Missing model.");
    return &it->second;
  }

  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      proto::LlmMetadata::TfLiteModelType type) override {
    // Only used by NpuEmbedder to check non-empty EndOfMultiModal buffers.
    auto it = models_.find(type);
    if (it == models_.end()) return absl::NotFoundError("Missing model.");
    return absl::string_view("present");
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("Unimplemented");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return &metadata_;
  }

  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    if (!executor_metadata_.has_value()) {
      return absl::NotFoundError("No executor metadata.");
    }
    return &*executor_metadata_;
  }

 private:
  std::vector<std::vector<uint8_t>> buffers_;
  absl::flat_hash_map<proto::LlmMetadata::TfLiteModelType, ::litert::Model>
      models_;
  proto::LlmMetadata metadata_;
  std::optional<proto::ExecutorMetadata> executor_metadata_;
};

TensorSpec Int32Spec(absl::string_view name, std::vector<int32_t> dims) {
  return TensorSpec{name, std::move(dims), tflite::TensorType_INT32};
}

ZeroSigSpec CacheUpdateSpec(absl::string_view key, int seq_len, int context_len,
                            bool uses_ringbuffer) {
  const int k0_seq_len = uses_ringbuffer ? kLocalRingbufferLen : context_len;
  ZeroSigSpec spec{key,
                   {Int32Spec("input_pos", {seq_len}),
                    {"kv_cache_k_0", {1, 1, k0_seq_len, kDim}},
                    {"kv_cache_v_0", {1, 1, kDim, k0_seq_len}},
                    {"kv_slice_k_0", {1, 1, seq_len, kDim}},
                    {"kv_slice_v_0", {1, 1, kDim, seq_len}}},
                   {{"kv_cache_k_0", {1, 1, k0_seq_len, kDim}},
                    {"kv_cache_v_0", {1, 1, kDim, k0_seq_len}}}};
  if (uses_ringbuffer) {
    spec.inputs.push_back({"kv_cache_k_1", {1, 1, context_len, kDim}});
    spec.inputs.push_back({"kv_cache_v_1", {1, 1, kDim, context_len}});
    spec.inputs.push_back({"kv_slice_k_1", {1, 1, seq_len, kDim}});
    spec.inputs.push_back({"kv_slice_v_1", {1, 1, kDim, seq_len}});
    spec.outputs.push_back({"kv_cache_k_1", {1, 1, context_len, kDim}});
    spec.outputs.push_back({"kv_cache_v_1", {1, 1, kDim, context_len}});
  }
  return spec;
}

std::unique_ptr<SyntheticNpuModelResources> MakeSyntheticNpuModel(
    ::litert::Environment& env, int context_len = kContextLen,
    bool with_audio = false, bool uses_ringbuffer = false,
    bool with_per_layer_embedder = false) {
  auto resources = std::make_unique<SyntheticNpuModelResources>(context_len);
  const int prefill_mask_k_len =
      uses_ringbuffer ? (context_len + kPrefillLen) : context_len;
  const int decode_mask_k_len =
      uses_ringbuffer ? (context_len + 1) : context_len;
  resources->AddModel(env, proto::LlmMetadata::TF_LITE_PREFILL_DECODE,
                      BuildTextDecoderModelBuffer(context_len, uses_ringbuffer,
                                                  with_per_layer_embedder));
  resources->AddModel(
      env, proto::LlmMetadata::TF_LITE_AUX,
      BuildZeroModelBuffer(
          {{"prefill_mask_4",
            {Int32Spec("time_step", {1}),
             Int32Spec("input_tokens", {1, kPrefillLen})},
            {{"mask_global", {1, 1, kPrefillLen, prefill_mask_k_len}}}},
           {"decode_mask",
            {Int32Spec("time_step", {1}), Int32Spec("input_tokens", {1, 1})},
            {{"mask_global", {1, 1, 1, decode_mask_k_len}}}},
           {"prefill_rope_4",
            {Int32Spec("input_pos", {kPrefillLen})},
            {{"pos_emb_cos", {1, kPrefillLen, 1, kDim}},
             {"pos_emb_sin", {1, kPrefillLen, 1, kDim}}}},
           {"decode_rope",
            {Int32Spec("input_pos", {1})},
            {{"pos_emb_cos", {1, 1, 1, kDim}},
             {"pos_emb_sin", {1, 1, 1, kDim}}}},
           CacheUpdateSpec("prefill_cache_update_4", kPrefillLen, context_len,
                           uses_ringbuffer),
           CacheUpdateSpec("decode_cache_update", 1, context_len,
                           uses_ringbuffer)}));
  resources->AddModel(env, proto::LlmMetadata::TF_LITE_EMBEDDER,
                      BuildEmbedderModelBuffer());
  if (with_per_layer_embedder) {
    resources->AddModel(env, proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER,
                        BuildPerLayerEmbedderModelBuffer());
  }
  if (with_audio) {
    resources->AddModel(env, proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW,
                        BuildZeroModelBuffer({{"serving_default", {}, {}}}));
    resources->AddModel(env, proto::LlmMetadata::TF_LITE_END_OF_AUDIO,
                        BuildEndOfAudioModelBuffer());
  }
  if (uses_ringbuffer) {
    proto::ExecutorMetadata exec_meta;
    auto* sb = exec_meta.mutable_llm_executor_metadata()->add_state_buffers();
    sb->set_type(proto::StateBuffer::TYPE_LOCAL_KEY_CACHE);
    sb->set_prefill_input_name("kv_cache_k_0");
    sb->set_decode_input_name("kv_cache_k_0");
    sb->set_sequence_axis(2);
    sb->set_minimum_sequence_length(kLocalRingbufferLen);
    exec_meta.mutable_llm_executor_metadata()
        ->mutable_attention_mask_settings()
        ->set_sliding_window_size(kLocalRingbufferLen);
    resources->SetExecutorMetadata(std::move(exec_meta));
  }
  return resources;
}

ExecutorInputs MakeTextInputs(::litert::Environment& env,
                              const std::vector<int32_t>& token_ids) {
  auto tb = TensorBuffer::CreateManaged(
      env, ::litert::TensorBufferType::kHostMemory,
      MakeType(ElementType::Int32, {1, static_cast<int32_t>(token_ids.size())}),
      token_ids.size() * sizeof(int32_t));
  ABSL_CHECK(tb.HasValue()) << tb.Error().Message();
  ABSL_CHECK(tb->Write<int32_t>(absl::MakeConstSpan(token_ids)));
  return ExecutorInputs(ExecutorTextData(std::move(*tb)), std::nullopt,
                        std::nullopt);
}

ExecutorInputs MakeAudioInputs(::litert::Environment& env,
                               const std::vector<int32_t>& token_ids,
                               const std::vector<float>& audio_embeddings) {
  int num_audio_tokens = static_cast<int>(audio_embeddings.size()) / kDim;
  auto text_tb = TensorBuffer::CreateManaged(
      env, ::litert::TensorBufferType::kHostMemory,
      MakeType(ElementType::Int32, {1, static_cast<int32_t>(token_ids.size())}),
      token_ids.size() * sizeof(int32_t));
  ABSL_CHECK(text_tb.HasValue());
  ABSL_CHECK(text_tb->Write<int32_t>(absl::MakeConstSpan(token_ids)));

  auto audio_tb = TensorBuffer::CreateManaged(
      env, ::litert::TensorBufferType::kHostMemory,
      MakeType(ElementType::Float32, {num_audio_tokens, kDim}),
      audio_embeddings.size() * sizeof(float));
  ABSL_CHECK(audio_tb.HasValue());
  ABSL_CHECK(audio_tb->Write<float>(absl::MakeConstSpan(audio_embeddings)));

  ExecutorAudioData audio_data(std::move(*audio_tb), std::nullopt,
                               num_audio_tokens);
  return ExecutorInputs(ExecutorTextData(std::move(*text_tb)), std::nullopt,
                        std::move(audio_data));
}

}  // namespace

class LlmLiteRtNpuCompiledModelExecutorTest : public ::testing::Test {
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
  }

  absl::StatusOr<std::unique_ptr<LlmLiteRtNpuCompiledModelExecutor>>
  CreateExecutor(ModelResources& resources, int max_num_tokens = kContextLen,
                 bool use_hw_masking = true, bool use_hw_cache_update = true) {
    ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
                          ModelAssets::Create("dummy_model"));
    ABSL_ASSIGN_OR_RETURN(LlmExecutorSettings settings,
                          LlmExecutorSettings::CreateDefault(
                              std::move(model_assets), Backend::NPU));
    settings.SetMaxNumTokens(max_num_tokens);
    NpuConfig npu_config;
    npu_config.use_hw_masking_for_npu = use_hw_masking;
    npu_config.use_hw_cache_update_for_npu = use_hw_cache_update;
    settings.SetBackendConfig(npu_config);
    return LlmLiteRtNpuCompiledModelExecutor::Create(settings, resources,
                                                     *env_);
  }

  const ::litert::CompiledModel& AuxCompiledModel(
      const LlmLiteRtNpuCompiledModelExecutor& executor) {
    return executor.npu_auxiliary_context_.npu_auxiliary_compiled_model;
  }

  std::vector<float> ReadKvCacheSlot(
      const LlmLiteRtNpuCompiledModelExecutor& executor, int slot) {
    const auto& buf =
        executor.ActiveContextGroup().input_kv_cache_buffers.at("kv_cache_k_0");
    auto lock = TensorBufferScopedLock::Create<float>(
        const_cast<TensorBuffer&>(buf), TensorBuffer::LockMode::kRead);
    ABSL_CHECK(lock.HasValue());
    const float* base = lock->second + slot * kDim;
    return std::vector<float>(base, base + kDim);
  }

  std::optional<::litert::Environment> env_;
};

TEST_F(LlmLiteRtNpuCompiledModelExecutorTest,
       SetCurrentStepMultiStepRewindRestoresPendingTextToken) {
  auto resources = MakeSyntheticNpuModel(*env_);
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor(*resources));

  // Prefill {1, 0, 3, 4}: slots 0, 1, 2 hold tokens {1, 0, 3}, token 4 pending.
  ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {1, 0, 3, 4})));
  ASSERT_OK_AND_ASSIGN(int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 4);

  // Rewind two steps to step 2 where token_at_step(1) == 0 (a valid vocab ID).
  ASSERT_OK(executor->SetCurrentStep(2));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 2);

  // Subsequent prefill {5, 6} keeps token 0 processed in KV slot 1 and writes
  // {5} into KV slot 2, leaving token 6 pending at step 3.
  ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {5, 6})));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 4);

  ASSERT_OK_AND_ASSIGN(const ProcessedTokens* pt,
                       executor->GetProcessedTokens());
  EXPECT_THAT(pt->GetCopyOfTokens(), ElementsAre(ElementsAre(1, 0, 5, 6)));
  EXPECT_EQ(pt->GetNextUnprocessedToken().step, 3);
  ASSERT_EQ(pt->GetNextUnprocessedToken().token.size(), 1);
  EXPECT_EQ(pt->GetNextUnprocessedToken().token[0]->id(), 6);

  // Embedder maps token t -> (t + 1.0f). Verify KV slots 0..2 reflect {1,0,5}.
  EXPECT_THAT(ReadKvCacheSlot(*executor, 0), ElementsAre(2.f, 2.f, 2.f, 2.f));
  EXPECT_THAT(ReadKvCacheSlot(*executor, 1), ElementsAre(1.f, 1.f, 1.f, 1.f));
  EXPECT_THAT(ReadKvCacheSlot(*executor, 2), ElementsAre(6.f, 6.f, 6.f, 6.f));
}

TEST_F(LlmLiteRtNpuCompiledModelExecutorTest,
       SetCurrentStepRewindAfterDecodeWorksAcrossMultipleTokens) {
  auto resources = MakeSyntheticNpuModel(*env_);
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor(*resources));

  ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {1, 3})));
  // Three decode steps emit {2, 2, 2} (steps 2->3->4->5).
  for (int i = 0; i < 3; ++i) {
    ASSERT_OK_AND_ASSIGN(auto decoded, executor->Decode());
    EXPECT_THAT(decoded, ElementsAre(ElementsAre(2)));
  }
  ASSERT_OK_AND_ASSIGN(int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 5);

  // Rewind 3 steps back to prefill checkpoint (step 2) and decode again.
  ASSERT_OK(executor->SetCurrentStep(2));
  ASSERT_OK_AND_ASSIGN(auto decoded, executor->Decode());
  EXPECT_THAT(decoded, ElementsAre(ElementsAre(2)));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 3);
  // Decode consumed pending token 3 at KV slot 1 before sampling 2.
  EXPECT_THAT(ReadKvCacheSlot(*executor, 1), ElementsAre(4.f, 4.f, 4.f, 4.f));
}

TEST_F(LlmLiteRtNpuCompiledModelExecutorTest,
       SetCurrentStepZeroNoOpAndOutOfRange) {
  auto resources = MakeSyntheticNpuModel(*env_);
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor(*resources));

  ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {1, 3, 4})));
  EXPECT_THAT(executor->SetCurrentStep(-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(executor->SetCurrentStep(4),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // No-op rewind to current step succeeds.
  ASSERT_OK(executor->SetCurrentStep(3));
  ASSERT_OK_AND_ASSIGN(int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 3);

  // Rewind to step 0 and prefill fresh tokens starting at slot 0.
  ASSERT_OK(executor->SetCurrentStep(0));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 0);
  ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {5, 6})));
  ASSERT_OK_AND_ASSIGN(const ProcessedTokens* pt,
                       executor->GetProcessedTokens());
  EXPECT_THAT(pt->GetCopyOfTokens(), ElementsAre(ElementsAre(5, 6)));
  EXPECT_THAT(ReadKvCacheSlot(*executor, 0), ElementsAre(6.f, 6.f, 6.f, 6.f));
}

TEST_F(LlmLiteRtNpuCompiledModelExecutorTest,
       SetCurrentStepRewindAcrossInterimAudioStreamAndSingleTokenSkipPrefill) {
  auto resources =
      MakeSyntheticNpuModel(*env_, kContextLen, /*with_audio=*/true);
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor(*resources));

  // Initial single-token prefill exercises skip_prefill with
  // EmbeddingLookupManager enabled, then prefill audio chunk (steps 1..3).
  ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {1})));
  ASSERT_OK_AND_ASSIGN(int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 1);

  const std::vector<float> audio_chunk_1 = {
      11.f, 11.f, 11.f, 11.f, 22.f, 22.f, 22.f, 22.f,
  };
  ASSERT_OK(executor->Prefill(MakeAudioInputs(
      *env_,
      {ExecutorAudioData::kSpecialToken, ExecutorAudioData::kSpecialToken},
      audio_chunk_1)));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 3);  // Checkpoint "interim": [1, -2, -2 (pending)].

  // Interim hypothesis: prefill InputAudioEnd (-4) + end_of_prompt (5) and
  // decode two interim tokens (step 3->7). This flushes audio slot 2 into KV.
  ASSERT_OK(executor->Prefill(
      MakeTextInputs(*env_, {ExecutorAudioData::kEndToken, 5})));
  ASSERT_OK(executor->Decode());
  ASSERT_OK(executor->Decode());
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 7);

  // Rewind to audio checkpoint (step 3) where token_at_step(2) == -2.
  ASSERT_OK(executor->SetCurrentStep(3));

  // Subsequent single-token prefill ({-4}) hits skip_prefill because -2 stayed
  // processed in KV slot 2; it must NOT overwrite KV slots 0..2.
  ASSERT_OK(
      executor->Prefill(MakeTextInputs(*env_, {ExecutorAudioData::kEndToken})));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 4);
  EXPECT_THAT(ReadKvCacheSlot(*executor, 0), ElementsAre(2.f, 2.f, 2.f, 2.f));
  EXPECT_THAT(ReadKvCacheSlot(*executor, 1),
              ElementsAre(11.f, 11.f, 11.f, 11.f));
  EXPECT_THAT(ReadKvCacheSlot(*executor, 2),
              ElementsAre(22.f, 22.f, 22.f, 22.f));

  // Final text prefill {6, 7} flushes EndOfAudio (-4.f) at slot 3 and 6 at 4.
  ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {6, 7})));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 6);
  EXPECT_THAT(ReadKvCacheSlot(*executor, 3),
              ElementsAre(-4.f, -4.f, -4.f, -4.f));
  EXPECT_THAT(ReadKvCacheSlot(*executor, 4), ElementsAre(7.f, 7.f, 7.f, 7.f));
}

TEST_F(LlmLiteRtNpuCompiledModelExecutorTest,
       SetCurrentStepResetsRanDecodeForConstrainedDecoding) {
  auto resources = MakeSyntheticNpuModel(*env_);
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor(*resources));

  ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {1, 3})));
  ASSERT_OK(executor->Decode());  // Sets ran_decode_ = true.

  ASSERT_OK(executor->SetCurrentStep(2));

  // Fresh constrained decoder expecting {2, 4}. If ran_decode_ stayed true
  // across SetCurrentStep, the first DecodeLogits would consume token 3 into
  // UpdateState and advance past state 0 before masking.
  FakeConstraint constraint(/*token_ids=*/{2, 4}, kVocabSize);
  ASSERT_OK_AND_ASSIGN(auto decoder, ConstrainedDecoder::CreateForHost(
                                         &constraint, /*batch_size=*/1));
  ExecutorDecodeParams decode_params;
  decode_params.SetConstrainedDecoder(decoder.get());

  ASSERT_OK_AND_ASSIGN(auto first_tok, executor->Decode(decode_params));
  EXPECT_THAT(first_tok, ElementsAre(ElementsAre(2)));
  ASSERT_OK_AND_ASSIGN(auto second_tok, executor->Decode(decode_params));
  EXPECT_THAT(second_tok, ElementsAre(ElementsAre(4)));
}

TEST_F(LlmLiteRtNpuCompiledModelExecutorTest,
       SetCurrentStepZeroAfterRingbufferWrapAroundPreservesStats) {
  auto resources =
      MakeSyntheticNpuModel(*env_, kContextLen, /*with_audio=*/false,
                            /*uses_ringbuffer=*/true);
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor(*resources));

  // Advance past local_cache_length (4) so the ring buffer wraps around.
  ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {1, 2, 3, 4})));
  ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {5, 6})));
  ASSERT_OK_AND_ASSIGN(int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 6);
  const int prefill_tokens_before =
      executor->GetLatencyStats().prefill_num_tokens;
  EXPECT_EQ(prefill_tokens_before, 6);
  const std::vector<float> slot_1_before = ReadKvCacheSlot(*executor, 1);
  ASSERT_THAT(slot_1_before, Not(ElementsAre(0.f, 0.f, 0.f, 0.f)));

  // Rewinding to step 0 after wraparound must not require RestoreContext() and
  // must not call Reset() (latency_stats_, KV buffers, and lazy rollback of
  // processed_tokens_ stay intact).
  ASSERT_OK(executor->SetCurrentStep(0));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 0);
  EXPECT_EQ(executor->GetLatencyStats().prefill_num_tokens,
            prefill_tokens_before);
  EXPECT_EQ(ReadKvCacheSlot(*executor, 1), slot_1_before);
  ASSERT_OK_AND_ASSIGN(const ProcessedTokens* pt,
                       executor->GetProcessedTokens());
  EXPECT_EQ(pt->TokenCount(), 6);

  ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {2, 3})));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 2);
  EXPECT_THAT(pt->GetCopyOfTokens(), ElementsAre(ElementsAre(2, 3)));
  EXPECT_THAT(ReadKvCacheSlot(*executor, 0), ElementsAre(3.f, 3.f, 3.f, 3.f));
}

TEST_F(LlmLiteRtNpuCompiledModelExecutorTest,
       DecodeLogitsWithExplicitTokenAfterSetCurrentStepPreservesPreviousToken) {
  auto resources = MakeSyntheticNpuModel(*env_);
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor(*resources));

  // Prefill {1, 3, 4, 5}: slots 0..2 hold {1, 3, 4}, token 5 pending at step 3.
  ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {1, 3, 4, 5})));
  ASSERT_OK(executor->SetCurrentStep(2));

  // Decoding an explicit input token {7} at step 2 must not drop token 3 at
  // step 1 or overwrite KV slot 1, and must keep current_step_ aligned with
  // processed_tokens_.TokenCount().
  ASSERT_OK_AND_ASSIGN(TensorBuffer logits,
                       executor->DecodeLogits(MakeTextInputs(*env_, {7})));
  auto logits_type = logits.TensorType();
  ASSERT_TRUE(logits_type.HasValue()) << logits_type.Error().Message();
  EXPECT_THAT(logits_type->Layout().Dimensions(),
              ElementsAre(1, 1, kVocabSize));

  ASSERT_OK_AND_ASSIGN(int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 3);
  ASSERT_OK_AND_ASSIGN(const ProcessedTokens* pt,
                       executor->GetProcessedTokens());
  EXPECT_EQ(pt->TokenCount(), 3);
  EXPECT_THAT(pt->GetCopyOfTokens(), ElementsAre(ElementsAre(1, 3, 7)));
  EXPECT_THAT(ReadKvCacheSlot(*executor, 0), ElementsAre(2.f, 2.f, 2.f, 2.f));
  EXPECT_THAT(ReadKvCacheSlot(*executor, 1), ElementsAre(4.f, 4.f, 4.f, 4.f));
  EXPECT_THAT(ReadKvCacheSlot(*executor, 2), ElementsAre(8.f, 8.f, 8.f, 8.f));
}

TEST_F(LlmLiteRtNpuCompiledModelExecutorTest,
       DecodeLogitsWithoutInputTokenAfterSetCurrentStepRependsPreviousToken) {
  auto resources = MakeSyntheticNpuModel(*env_);
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor(*resources));

  ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {1, 3, 4, 5})));
  ASSERT_OK(executor->SetCurrentStep(2));

  // Decoding without an explicit input token must re-pend and decode token 3
  // at slot 1.
  ASSERT_OK_AND_ASSIGN(TensorBuffer logits,
                       executor->DecodeLogits(ExecutorInputs()));
  auto logits_type = logits.TensorType();
  ASSERT_TRUE(logits_type.HasValue()) << logits_type.Error().Message();
  EXPECT_THAT(logits_type->Layout().Dimensions(),
              ElementsAre(1, 1, kVocabSize));

  // DecodeLogits doesn't add a pending token, so the step equals the processed
  // token count ({1, 3}).
  ASSERT_OK_AND_ASSIGN(int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 2);
  ASSERT_OK_AND_ASSIGN(const ProcessedTokens* pt,
                       executor->GetProcessedTokens());
  EXPECT_THAT(pt->GetCopyOfTokens(), ElementsAre(ElementsAre(1, 3)));
  EXPECT_THAT(ReadKvCacheSlot(*executor, 0), ElementsAre(2.f, 2.f, 2.f, 2.f));
  EXPECT_THAT(ReadKvCacheSlot(*executor, 1), ElementsAre(4.f, 4.f, 4.f, 4.f));
}

TEST_F(LlmLiteRtNpuCompiledModelExecutorTest,
       SingleTokenHoldbackAfterAudioRewindSucceedsNearContextBoundary) {
  auto resources =
      MakeSyntheticNpuModel(*env_, kContextLen, /*with_audio=*/true,
                            /*uses_ringbuffer=*/false,
                            /*with_per_layer_embedder=*/true);
  ASSERT_OK_AND_ASSIGN(auto executor, CreateExecutor(*resources));

  // Prefill 4 tokens (slots 0..2 written, pending at step 3), then 3 more
  // tokens ending on text token 5 after audio sentinel -2 at step 5:
  // internal_start_step = 3, prefill_4 covers [3..6] <= kContextLen(8).
  const std::vector<float> audio_chunk_1(3 * kDim, 7.0f);
  ASSERT_OK(executor->Prefill(MakeAudioInputs(
      *env_,
      {1, ExecutorAudioData::kSpecialToken, ExecutorAudioData::kSpecialToken,
       ExecutorAudioData::kSpecialToken},
      audio_chunk_1)));
  const std::vector<float> audio_chunk_2(2 * kDim, 9.0f);
  ASSERT_OK(executor->Prefill(MakeAudioInputs(
      *env_,
      {ExecutorAudioData::kSpecialToken, ExecutorAudioData::kSpecialToken, 5},
      audio_chunk_2)));

  // Rewind to step 6 where token_at_step(5) == -2 (empty pending token).
  // `kPrefillLen == 4` padded length would fail `6 + 4 > kContextLen(8)` if
  // checked before the single-token holdback fast path.
  ASSERT_OK(executor->SetCurrentStep(6));
  ASSERT_OK(
      executor->Prefill(MakeTextInputs(*env_, {ExecutorAudioData::kEndToken})));
  ASSERT_OK_AND_ASSIGN(int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 7);
  ASSERT_OK_AND_ASSIGN(auto decoded, executor->Decode());
  EXPECT_THAT(decoded, ElementsAre(ElementsAre(2)));
  EXPECT_THAT(ReadKvCacheSlot(*executor, 6),
              ElementsAre(-4.f, -4.f, -4.f, -4.f));
}

TEST_F(LlmLiteRtNpuCompiledModelExecutorTest,
       AuxSignatureSelectionRejectsBypassedSubgraphsAndRunsPrefillDecode) {
  struct ModeCase {
    std::string name;
    bool uses_ringbuffer;
    bool use_hw_masking;
    bool use_hw_cache_update;
    bool expect_mask_selected;
    bool expect_cache_selected;
  };
  const std::vector<ModeCase> cases = {
      {"BothKModel", /*uses_ringbuffer=*/false, /*use_hw_masking=*/false,
       /*use_hw_cache_update=*/false, /*expect_mask_selected=*/true,
       /*expect_cache_selected=*/true},
      {"MaskOnlyKWH", /*uses_ringbuffer=*/false, /*use_hw_masking=*/true,
       /*use_hw_cache_update=*/false, /*expect_mask_selected=*/false,
       /*expect_cache_selected=*/true},
      {"CacheOnlyKWH", /*uses_ringbuffer=*/false, /*use_hw_masking=*/false,
       /*use_hw_cache_update=*/true, /*expect_mask_selected=*/true,
       /*expect_cache_selected=*/false},
      {"BothKWH", /*uses_ringbuffer=*/false, /*use_hw_masking=*/true,
       /*use_hw_cache_update=*/true, /*expect_mask_selected=*/false,
       /*expect_cache_selected=*/false},
      {"RingbufferForcesCacheKWH", /*uses_ringbuffer=*/true,
       /*use_hw_masking=*/false, /*use_hw_cache_update=*/false,
       /*expect_mask_selected=*/true, /*expect_cache_selected=*/false},
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    auto resources = MakeSyntheticNpuModel(*env_, kContextLen,
                                           /*with_audio=*/false,
                                           c.uses_ringbuffer);
    ASSERT_OK_AND_ASSIGN(
        auto executor,
        CreateExecutor(*resources, kContextLen, c.use_hw_masking,
                       c.use_hw_cache_update));

    const auto& aux = AuxCompiledModel(*executor);
    // RoPE signatures are always selected.
    EXPECT_TRUE(aux.CreateInputBuffer("prefill_rope_4", "input_pos").HasValue());
    EXPECT_TRUE(aux.CreateInputBuffer("decode_rope", "input_pos").HasValue());
    // Mask signatures are selected iff mask update is kModel.
    EXPECT_EQ(aux.CreateInputBuffer("prefill_mask_4", "time_step").HasValue(),
              c.expect_mask_selected);
    EXPECT_EQ(aux.CreateInputBuffer("decode_mask", "time_step").HasValue(),
              c.expect_mask_selected);
    // Cache update signatures are selected iff cache update is kModel.
    EXPECT_EQ(
        aux.CreateInputBuffer("prefill_cache_update_4", "input_pos").HasValue(),
        c.expect_cache_selected);
    EXPECT_EQ(
        aux.CreateInputBuffer("decode_cache_update", "input_pos").HasValue(),
        c.expect_cache_selected);

    ASSERT_OK(executor->Prefill(MakeTextInputs(*env_, {1, 2, 3, 4})));
    ASSERT_OK_AND_ASSIGN(auto decoded, executor->Decode());
    EXPECT_EQ(decoded.size(), 1u);
  }
}

}  // namespace litert::lm
