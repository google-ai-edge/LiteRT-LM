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

#include "runtime/executor/llm_litert_stateful_mtp_drafter.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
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
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/speculative_drafter.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

using ::testing::ElementsAre;
using ::testing::status::StatusIs;

constexpr float kM = -1.0f;

TEST(FillMtpRingMaskTest, CausalOverWrittenSlots) {
  // Ring of 4 slots holding positions 4, 5, 6 and an empty slot.
  const std::vector<int> slot_pos = {4, 5, 6, -1};
  const std::vector<int> query_pos = {5, 6};
  std::vector<float> mask(2 * 4);
  ASSERT_OK(FillMtpRingMask(slot_pos, query_pos, /*num_valid_rows=*/2,
                            /*fallback_slot=*/0, kM, absl::MakeSpan(mask)));
  EXPECT_THAT(mask, ElementsAre(0, 0, kM, kM,  //
                                0, 0, 0, kM));
}

TEST(FillMtpRingMaskTest, StaleFutureDraftSlotsAreMasked) {
  // Slots 2, 3 hold draft positions 6, 7 written by an earlier round; a query
  // at position 5 must not see them.
  const std::vector<int> slot_pos = {4, 5, 6, 7};
  const std::vector<int> query_pos = {5};
  std::vector<float> mask(4);
  ASSERT_OK(
      FillMtpRingMask(slot_pos, query_pos, 1, 1, kM, absl::MakeSpan(mask)));
  EXPECT_THAT(mask, ElementsAre(0, 0, kM, kM));
}

TEST(FillMtpRingMaskTest, SlidingWindowAndPaddingRows) {
  // Ring of 4 wrapped around: positions 8, 5, 6, 7. Query 8 sees (4, 8].
  const std::vector<int> slot_pos = {8, 5, 6, 7};
  const std::vector<int> query_pos = {8, 8};
  std::vector<float> mask(2 * 4);
  ASSERT_OK(FillMtpRingMask(slot_pos, query_pos, /*num_valid_rows=*/1,
                            /*fallback_slot=*/0, kM, absl::MakeSpan(mask)));
  EXPECT_THAT(mask, ElementsAre(0, 0, 0, 0,  //
                                0, kM, kM, kM));
}

TEST(FillMtpRingMaskTest, AllEmptySlotsStayMasked) {
  const std::vector<int> slot_pos = {-1, -1, -1, -1};
  const std::vector<int> query_pos = {0, 0};
  std::vector<float> mask(2 * 4);
  ASSERT_OK(FillMtpRingMask(slot_pos, query_pos, /*num_valid_rows=*/1,
                            /*fallback_slot=*/-1, kM, absl::MakeSpan(mask)));
  EXPECT_THAT(mask, ElementsAre(kM, kM, kM, kM,  //
                                kM, kM, kM, kM));
}

TEST(FillMtpRingMaskTest, RejectsUndersizedOutputMask) {
  const std::vector<int> slot_pos = {0, 1, 2, 3};
  const std::vector<int> query_pos = {0, 1};
  std::vector<float> too_small(7);
  EXPECT_THAT(
      FillMtpRingMask(slot_pos, query_pos, /*num_valid_rows=*/2,
                      /*fallback_slot=*/0, kM, absl::MakeSpan(too_small)),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

// `third_party/tensorflow/lite/schema/schema_generated.h` is used directly for
// OSS/Copybara compatibility.
// NOLINTBEGIN(misc-include-cleaner)

std::vector<uint8_t> BuildFloatBytes(const std::vector<float>& vals) {
  std::vector<uint8_t> bytes(vals.size() * sizeof(float));
  std::copy_n(reinterpret_cast<const uint8_t*>(vals.data()), bytes.size(),
              bytes.data());
  return bytes;
}

std::vector<uint8_t> BuildInt32Bytes(const std::vector<int32_t>& vals) {
  std::vector<uint8_t> bytes(vals.size() * sizeof(int32_t));
  std::copy_n(reinterpret_cast<const uint8_t*>(vals.data()), bytes.size(),
              bytes.data());
  return bytes;
}

// Minimal embedder: `tokens` [1, 1] (int32) -> `embeddings` [1, 1, 4] (f32).
std::vector<uint8_t> BuildMinimalEmbedderModel() {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector({
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_CAST),
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD),
  });
  auto zero_bytes = BuildFloatBytes({0.0f, 0.0f, 0.0f, 0.0f});
  auto buffers = builder.CreateVector({
      tflite::CreateBuffer(builder),
      tflite::CreateBuffer(builder, builder.CreateVector(zero_bytes)),
  });
  auto tensor = [&](const std::vector<int32_t>& dims, tflite::TensorType type,
                    uint32_t buf_idx, absl::string_view name) {
    return tflite::CreateTensor(builder, builder.CreateVector(dims), type,
                                buf_idx,
                                builder.CreateString(std::string(name)));
  };
  auto tensors = builder.CreateVector({
      tensor({1, 1}, tflite::TensorType_INT32, 0, "tokens"),
      tensor({1, 1, 1}, tflite::TensorType_FLOAT32, 0, "cast_out"),
      tensor({1, 1, 4}, tflite::TensorType_FLOAT32, 1, "zeros"),
      tensor({1, 1, 4}, tflite::TensorType_FLOAT32, 0, "embeddings"),
  });
  auto ops = builder.CreateVector({
      tflite::CreateOperator(
          builder, /*opcode_index=*/0, builder.CreateVector({0}),
          builder.CreateVector({1}), tflite::BuiltinOptions_CastOptions,
          tflite::CreateCastOptions(builder, tflite::TensorType_INT32,
                                    tflite::TensorType_FLOAT32)
              .Union()),
      tflite::CreateOperator(
          builder, /*opcode_index=*/1, builder.CreateVector({1, 2}),
          builder.CreateVector({3}), tflite::BuiltinOptions_AddOptions,
          tflite::CreateAddOptions(builder).Union()),
  });
  auto subgraphs = builder.CreateVector({tflite::CreateSubGraph(
      builder, tensors, builder.CreateVector({0}), builder.CreateVector({3}),
      ops, builder.CreateString("serving_default"))});
  auto sig_defs = builder.CreateVector({tflite::CreateSignatureDef(
      builder,
      builder.CreateVector({tflite::CreateTensorMap(
          builder, builder.CreateString("tokens"), 0)}),
      builder.CreateVector({tflite::CreateTensorMap(
          builder, builder.CreateString("embeddings"), 3)}),
      builder.CreateString("serving_default"), 0)});
  auto model = tflite::CreateModel(builder, /*version=*/3, opcodes, subgraphs,
                                   builder.CreateString("minimal_embedder"),
                                   buffers, /*metadata_buffer=*/0,
                                   /*metadata=*/0, sig_defs);
  builder.Finish(model, "TFL3");
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

// Minimal base model with `decode` (width=1), `verify` (width=4), and
// `verify_3` (width=3). Hidden output name is configurable (`mtp_hidden` or
// `activations`). Constant logits pick token 2 at every row.
std::vector<uint8_t> BuildMinimalBaseModel(
    absl::string_view hidden_output_name = "mtp_hidden") {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector({
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD),
  });
  auto make_logits = [](int width) {
    std::vector<float> vals;
    for (int i = 0; i < width; ++i) {
      vals.insert(vals.end(), {0.0f, 0.0f, 10.0f, 0.0f});
    }
    return BuildFloatBytes(vals);
  };
  auto logits1 = make_logits(1);
  auto zeros1 = BuildFloatBytes(std::vector<float>(4, 0.0f));
  auto logits4 = make_logits(4);
  auto zeros4 = BuildFloatBytes(std::vector<float>(16, 0.0f));
  auto logits3 = make_logits(3);
  auto zeros3 = BuildFloatBytes(std::vector<float>(12, 0.0f));
  auto buffers = builder.CreateVector({
      tflite::CreateBuffer(builder),
      tflite::CreateBuffer(builder, builder.CreateVector(logits1)),
      tflite::CreateBuffer(builder, builder.CreateVector(zeros1)),
      tflite::CreateBuffer(builder, builder.CreateVector(logits4)),
      tflite::CreateBuffer(builder, builder.CreateVector(zeros4)),
      tflite::CreateBuffer(builder, builder.CreateVector(logits3)),
      tflite::CreateBuffer(builder, builder.CreateVector(zeros3)),
  });

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;
  const std::vector<std::tuple<std::string, int32_t, uint32_t, uint32_t>>
      specs = {
          {"decode", 1, 1, 2},
          {"verify", 4, 3, 4},
          {"verify_3", 3, 5, 6},
  };
  for (int32_t sg = 0; sg < static_cast<int32_t>(specs.size()); ++sg) {
    const auto& [name, width, logits_buf, zeros_buf] = specs[sg];
    auto tensor = [&](const std::vector<int32_t>& dims, tflite::TensorType type,
                      uint32_t buf_idx, absl::string_view tname) {
      return tflite::CreateTensor(builder, builder.CreateVector(dims), type,
                                  buf_idx,
                                  builder.CreateString(std::string(tname)));
    };
    const std::vector<int32_t> kv_dims = {1, 1, 16, 1};
    auto tensors = builder.CreateVector({
        tensor({1, width}, tflite::TensorType_INT32, 0, "tokens"),
        tensor({width}, tflite::TensorType_INT32, 0, "input_pos"),
        tensor(kv_dims, tflite::TensorType_FLOAT32, 0, "kv_cache_k_0"),
        tensor(kv_dims, tflite::TensorType_FLOAT32, 0, "kv_cache_v_0"),
        tensor(kv_dims, tflite::TensorType_FLOAT32, 0, "kv_cache_k_0_out"),
        tensor(kv_dims, tflite::TensorType_FLOAT32, 0, "kv_cache_v_0_out"),
        tensor({1, width, 4}, tflite::TensorType_FLOAT32, logits_buf, "c_log"),
        tensor({1, width, 4}, tflite::TensorType_FLOAT32, zeros_buf, "c_zero"),
        tensor({1, width, 4}, tflite::TensorType_FLOAT32, 0, "logits"),
        tensor({1, width, 4}, tflite::TensorType_FLOAT32, 0,
               hidden_output_name),
    });
    auto add = [&](int32_t a, int32_t b, int32_t out) {
      return tflite::CreateOperator(builder, 0, builder.CreateVector({a, b}),
                                    builder.CreateVector({out}),
                                    tflite::BuiltinOptions_AddOptions,
                                    tflite::CreateAddOptions(builder).Union());
    };
    auto ops = builder.CreateVector({
        add(2, 2, 4),
        add(3, 3, 5),
        add(6, 7, 8),
        add(7, 7, 9),
    });
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, tensors, builder.CreateVector({0, 1, 2, 3}),
        builder.CreateVector({4, 5, 8, 9}), ops, builder.CreateString(name)));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder,
        builder.CreateVector({
            tflite::CreateTensorMap(builder, builder.CreateString("tokens"), 0),
            tflite::CreateTensorMap(builder, builder.CreateString("input_pos"),
                                    1),
            tflite::CreateTensorMap(builder,
                                    builder.CreateString("kv_cache_k_0"), 2),
            tflite::CreateTensorMap(builder,
                                    builder.CreateString("kv_cache_v_0"), 3),
        }),
        builder.CreateVector({
            tflite::CreateTensorMap(builder,
                                    builder.CreateString("kv_cache_k_0"), 4),
            tflite::CreateTensorMap(builder,
                                    builder.CreateString("kv_cache_v_0"), 5),
            tflite::CreateTensorMap(builder, builder.CreateString("logits"), 8),
            tflite::CreateTensorMap(
                builder, builder.CreateString(std::string(hidden_output_name)),
                9),
        }),
        builder.CreateString(name), sg));
  }
  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes, builder.CreateVector(subgraphs),
      builder.CreateString("minimal_base"), buffers, /*metadata_buffer=*/0,
      /*metadata=*/0, builder.CreateVector(sig_defs));
  builder.Finish(model, "TFL3");
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

// Minimal stateful MTP drafter with `mtp_step` (rows=1) and optional
// `mtp_prime` (rows=4), ring_size=8, embed_dim=4, hidden_dim=4. Outputs
// constant `draft_ids` = `draft_token_id` and `projected` = hidden +
// embeddings.
std::vector<uint8_t> BuildMinimalStatefulMtpModel(bool include_prime = true,
                                                  int32_t draft_token_id = 2,
                                                  int32_t prime_ring_size = 8) {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector({
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD),
  });
  auto draft1 = BuildInt32Bytes({draft_token_id});
  auto zeros1_i32 = BuildInt32Bytes({0});
  auto draft4 = BuildInt32Bytes(
      {draft_token_id, draft_token_id, draft_token_id, draft_token_id});
  auto zeros4_i32 = BuildInt32Bytes({0, 0, 0, 0});
  auto buffers = builder.CreateVector({
      tflite::CreateBuffer(builder),
      tflite::CreateBuffer(builder, builder.CreateVector(draft1)),
      tflite::CreateBuffer(builder, builder.CreateVector(zeros1_i32)),
      tflite::CreateBuffer(builder, builder.CreateVector(draft4)),
      tflite::CreateBuffer(builder, builder.CreateVector(zeros4_i32)),
  });

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;
  std::vector<std::tuple<std::string, int32_t, int32_t, uint32_t, uint32_t>>
      specs = {
          {"mtp_step", 1, 8, 1, 2},
  };
  if (include_prime) {
    specs.push_back({"mtp_prime", 4, prime_ring_size, 3, 4});
  }
  for (int32_t sg = 0; sg < static_cast<int32_t>(specs.size()); ++sg) {
    const auto& [name, rows, ring_size, draft_buf, zero_buf] = specs[sg];
    auto tensor = [&](const std::vector<int32_t>& dims, tflite::TensorType type,
                      uint32_t buf_idx, absl::string_view tname) {
      return tflite::CreateTensor(builder, builder.CreateVector(dims), type,
                                  buf_idx,
                                  builder.CreateString(std::string(tname)));
    };
    const std::vector<int32_t> kv_dims = {1, 1, ring_size, 4};
    // 0: embeddings, 1: hidden, 2: input_pos, 3: cache_slot, 4: mask,
    // 5: mtp_kv_k, 6: mtp_kv_k_out, 7: c_draft, 8: c_zero,
    // 9: draft_ids, 10: projected
    auto tensors = builder.CreateVector({
        tensor({1, rows, 4}, tflite::TensorType_FLOAT32, 0, "embeddings"),
        tensor({1, rows, 4}, tflite::TensorType_FLOAT32, 0, "hidden"),
        tensor({rows}, tflite::TensorType_INT32, 0, "input_pos"),
        tensor({rows}, tflite::TensorType_INT32, 0, "cache_slot"),
        tensor({1, 1, rows, ring_size}, tflite::TensorType_FLOAT32, 0, "mask"),
        tensor(kv_dims, tflite::TensorType_FLOAT32, 0, "mtp_kv_k"),
        tensor(kv_dims, tflite::TensorType_FLOAT32, 0, "mtp_kv_k_out"),
        tensor({1, rows}, tflite::TensorType_INT32, draft_buf, "c_draft"),
        tensor({1, rows}, tflite::TensorType_INT32, zero_buf, "c_zero"),
        tensor({1, rows}, tflite::TensorType_INT32, 0, "draft_ids"),
        tensor({1, rows, 4}, tflite::TensorType_FLOAT32, 0, "projected"),
    });
    auto add = [&](int32_t a, int32_t b, int32_t out) {
      return tflite::CreateOperator(builder, 0, builder.CreateVector({a, b}),
                                    builder.CreateVector({out}),
                                    tflite::BuiltinOptions_AddOptions,
                                    tflite::CreateAddOptions(builder).Union());
    };
    auto ops = builder.CreateVector({
        add(5, 5, 6),
        add(7, 8, 9),
        add(0, 1, 10),
    });
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, tensors, builder.CreateVector({0, 1, 2, 3, 4, 5}),
        builder.CreateVector({6, 9, 10}), ops, builder.CreateString(name)));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder,
        builder.CreateVector({
            tflite::CreateTensorMap(builder, builder.CreateString("embeddings"),
                                    0),
            tflite::CreateTensorMap(builder, builder.CreateString("hidden"), 1),
            tflite::CreateTensorMap(builder, builder.CreateString("input_pos"),
                                    2),
            tflite::CreateTensorMap(builder, builder.CreateString("cache_slot"),
                                    3),
            tflite::CreateTensorMap(builder, builder.CreateString("mask"), 4),
            tflite::CreateTensorMap(builder, builder.CreateString("mtp_kv_k"),
                                    5),
        }),
        builder.CreateVector({
            tflite::CreateTensorMap(builder, builder.CreateString("mtp_kv_k"),
                                    6),
            tflite::CreateTensorMap(builder, builder.CreateString("draft_ids"),
                                    9),
            tflite::CreateTensorMap(builder, builder.CreateString("projected"),
                                    10),
        }),
        builder.CreateString(name), sg));
  }
  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes, builder.CreateVector(subgraphs),
      builder.CreateString("minimal_stateful_mtp"), buffers,
      /*metadata_buffer=*/0, /*metadata=*/0, builder.CreateVector(sig_defs));
  builder.Finish(model, "TFL3");
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

// NOLINTEND(misc-include-cleaner)

TEST(LlmLiteRtStatefulMtpDrafterTest, IsStatefulMtpModelDetectsSignatures) {
  std::vector<uint8_t> valid_bytes =
      BuildMinimalStatefulMtpModel(/*include_prime=*/true);
  LITERT_ASSERT_OK_AND_ASSIGN(auto valid_model,
                              Model::CreateFromBuffer(BufferRef<uint8_t>(
                                  valid_bytes.data(), valid_bytes.size())));
  EXPECT_TRUE(LlmLiteRtStatefulMtpDrafter::IsStatefulMtpModel(valid_model));

  std::vector<uint8_t> missing_prime_bytes =
      BuildMinimalStatefulMtpModel(/*include_prime=*/false);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto missing_prime_model,
      Model::CreateFromBuffer(BufferRef<uint8_t>(missing_prime_bytes.data(),
                                                 missing_prime_bytes.size())));
  EXPECT_FALSE(
      LlmLiteRtStatefulMtpDrafter::IsStatefulMtpModel(missing_prime_model));
}

TEST(LlmLiteRtStatefulMtpDrafterTest,
     SpeculativeDrafterLifecyclePrefillPrimeAndMultiRoundDraft) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  std::vector<uint8_t> embedder_bytes = BuildMinimalEmbedderModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto embedder_model, Model::CreateFromBuffer(BufferRef<uint8_t>(
                               embedder_bytes.data(), embedder_bytes.size())));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  std::vector<uint8_t> base_bytes = BuildMinimalBaseModel("mtp_hidden");
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(base_bytes.data(), base_bytes.size()),
          litert::HwAccelerators::kCpu));

  std::vector<uint8_t> mtp_bytes = BuildMinimalStatefulMtpModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_mtp,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(mtp_bytes.data(), mtp_bytes.size()),
          litert::HwAccelerators::kCpu));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  // Configure max_draft_tokens=2 so narrow `verify_3` is chosen over `verify`.
  StatefulMtpDrafterConfig config;
  config.max_draft_tokens = 2;
  config.prompt_tail_rows = 3;

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmLiteRtStatefulMtpDrafter> concrete_drafter,
      LlmLiteRtStatefulMtpDrafter::Create(
          env, std::move(compiled_mtp), config, settings, base_model,
          *embedding_lookup, /*ple_manager=*/nullptr));
  SpeculativeDrafter* drafter = concrete_drafter.get();
  EXPECT_EQ(drafter->num_draft_steps(), 2);
  EXPECT_EQ(concrete_drafter->ring_size(), 8);
  EXPECT_EQ(concrete_drafter->prime_width(), 4);
  EXPECT_EQ(concrete_drafter->hidden_dim(), 4);

  // Lenience bounds validation.
  EXPECT_THAT(drafter->SetLenience(-0.1f),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(drafter->SetLenience(1.1f),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(drafter->SetLenience(std::numeric_limits<float>::quiet_NaN()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_OK(drafter->SetLenience(0.0f));

  ASSERT_OK_AND_ASSIGN(
      auto state, LitertState::Create(env, base_model, "decode",
                                      /*executor_metadata=*/nullptr,
                                      LitertState::AllocationPolicy::kPingPong,
                                      /*batch_size=*/1));

  // Calling Draft before Prime fails cleanly.
  EXPECT_THAT(drafter->Draft(/*position=*/4, /*token_id=*/2, *state,
                             /*random_state=*/nullptr,
                             /*constrained_decoder=*/nullptr,
                             /*preceding_tokens=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Prime with missing output buffer fails cleanly.
  absl::flat_hash_map<absl::string_view, TensorBuffer> empty_buffers;
  EXPECT_THAT(drafter->Prime(/*position=*/4, /*token_id=*/2, empty_buffers),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Cache 3 prefill rows at positions 0, 1, 2 (next token at pos 3 is 1).
  LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer prefill_hidden,
                              CreateTensorBuffer<float>({1, 3, 4}));
  absl::flat_hash_map<absl::string_view, TensorBuffer> prefill_outputs;
  prefill_outputs.insert_or_assign("mtp_hidden", std::move(prefill_hidden));
  EXPECT_OK(drafter->OnPrefill(prefill_outputs, /*start_step=*/0,
                               /*row_tokens=*/{1, 1, 1}, /*next_token=*/1));

  // Prime with decode output at position - 1 = 3 (sampled token_id = 2).
  LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer decode_hidden,
                              CreateTensorBuffer<float>({1, 1, 4}));
  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_outputs;
  decode_outputs.insert_or_assign("mtp_hidden", std::move(decode_hidden));
  EXPECT_OK(drafter->Prime(/*position=*/4, /*token_id=*/2, decode_outputs));
  // 3 prefill tail rows + 1 priming decode row = 4 queued rows.
  EXPECT_EQ(concrete_drafter->num_queued_rows(), 4);

  // Round 1: primes all 4 rows in one `mtp_prime` call, drafts 2 tokens (2, 2),
  // verifies both accepted + bonus token 2, and queues 3 rows for round 2.
  ASSERT_OK_AND_ASSIGN(auto round1,
                       drafter->Draft(/*position=*/4, /*token_id=*/2, *state,
                                      /*random_state=*/nullptr,
                                      /*constrained_decoder=*/nullptr,
                                      /*preceding_tokens=*/{}));
  ASSERT_EQ(round1.size(), 1);
  EXPECT_THAT(round1[0], ElementsAre(2, 2, 2));
  EXPECT_EQ(drafter->last_round_stats().drafted_tokens, 2);
  EXPECT_EQ(drafter->last_round_stats().accepted_tokens, 2);
  EXPECT_EQ(drafter->last_round_stats().emitted_tokens, 3);
  EXPECT_EQ(concrete_drafter->last_stateful_round_stats().primed_rows, 4);
  EXPECT_EQ(concrete_drafter->num_queued_rows(), 3);

  // Round 2 continues directly at position 4 + 3 = 7 without calling Prime().
  ASSERT_OK_AND_ASSIGN(auto round2,
                       drafter->Draft(/*position=*/7, /*token_id=*/2, *state,
                                      /*random_state=*/nullptr,
                                      /*constrained_decoder=*/nullptr,
                                      /*preceding_tokens=*/{}));
  ASSERT_EQ(round2.size(), 1);
  EXPECT_THAT(round2[0], ElementsAre(2, 2, 2));
  EXPECT_EQ(concrete_drafter->last_stateful_round_stats().primed_rows, 3);

  // Reset clears the queue so subsequent Draft requires re-priming.
  drafter->Reset();
  EXPECT_EQ(concrete_drafter->num_queued_rows(), 0);
  EXPECT_THAT(drafter->Draft(/*position=*/10, /*token_id=*/2, *state,
                             /*random_state=*/nullptr,
                             /*constrained_decoder=*/nullptr,
                             /*preceding_tokens=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(LlmLiteRtStatefulMtpDrafterTest, FallsBackToActivationsOutputWhenMissing) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  std::vector<uint8_t> embedder_bytes = BuildMinimalEmbedderModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto embedder_model, Model::CreateFromBuffer(BufferRef<uint8_t>(
                               embedder_bytes.data(), embedder_bytes.size())));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  // Base model exports "activations" instead of "mtp_hidden".
  std::vector<uint8_t> base_bytes = BuildMinimalBaseModel("activations");
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(base_bytes.data(), base_bytes.size()),
          litert::HwAccelerators::kCpu));

  std::vector<uint8_t> mtp_bytes = BuildMinimalStatefulMtpModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_mtp,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(mtp_bytes.data(), mtp_bytes.size()),
          litert::HwAccelerators::kCpu));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SpeculativeDrafter> drafter,
      LlmLiteRtStatefulMtpDrafter::Create(
          env, std::move(compiled_mtp), StatefulMtpDrafterConfig{}, settings,
          base_model, *embedding_lookup, /*ple_manager=*/nullptr));
  // Default max_draft_tokens=0 uses full `verify` width 4 -> 3 drafts.
  EXPECT_EQ(drafter->num_draft_steps(), 3);

  LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer decode_activations,
                              CreateTensorBuffer<float>({1, 1, 4}));
  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_outputs;
  decode_outputs.insert_or_assign("activations", std::move(decode_activations));
  EXPECT_OK(drafter->Prime(/*position=*/1, /*token_id=*/2, decode_outputs));
}

TEST(LlmLiteRtStatefulMtpDrafterTest, RejectsRecurrentTargetWithoutStepStates) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  std::vector<uint8_t> embedder_bytes = BuildMinimalEmbedderModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto embedder_model, Model::CreateFromBuffer(BufferRef<uint8_t>(
                               embedder_bytes.data(), embedder_bytes.size())));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  std::vector<uint8_t> base_bytes = BuildMinimalBaseModel("mtp_hidden");
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(base_bytes.data(), base_bytes.size()),
          litert::HwAccelerators::kCpu));

  std::vector<uint8_t> mtp_bytes = BuildMinimalStatefulMtpModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_mtp,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(mtp_bytes.data(), mtp_bytes.size()),
          litert::HwAccelerators::kCpu));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  // Metadata declares a linear-attention recurrent state, but the verify
  // signature has no kv_cache_vstep* outputs -> Create must fail fast.
  proto::ExecutorMetadata metadata;
  auto* lin = metadata.mutable_llm_executor_metadata()->add_state_buffers();
  lin->set_decode_input_name("kv_cache_k_0");
  lin->set_type(proto::StateBuffer::TYPE_LINEAR_ATTENTION);

  EXPECT_THAT(LlmLiteRtStatefulMtpDrafter::Create(
                  env, std::move(compiled_mtp), StatefulMtpDrafterConfig{},
                  settings, base_model, *embedding_lookup,
                  /*ple_manager=*/nullptr, &metadata),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(LlmLiteRtStatefulMtpDrafterTest,
     MultimodalNegativeTokensAndSingleRowPrefillDegradeSafely) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  std::vector<uint8_t> embedder_bytes = BuildMinimalEmbedderModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto embedder_model, Model::CreateFromBuffer(BufferRef<uint8_t>(
                               embedder_bytes.data(), embedder_bytes.size())));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  std::vector<uint8_t> base_bytes = BuildMinimalBaseModel("mtp_hidden");
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(base_bytes.data(), base_bytes.size()),
          litert::HwAccelerators::kCpu));

  std::vector<uint8_t> mtp_bytes = BuildMinimalStatefulMtpModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_mtp,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(mtp_bytes.data(), mtp_bytes.size()),
          litert::HwAccelerators::kCpu));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmLiteRtStatefulMtpDrafter> concrete_drafter,
      LlmLiteRtStatefulMtpDrafter::Create(
          env, std::move(compiled_mtp), StatefulMtpDrafterConfig{}, settings,
          base_model, *embedding_lookup, /*ple_manager=*/nullptr));
  SpeculativeDrafter* drafter = concrete_drafter.get();

  LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer prefill_hidden,
                              CreateTensorBuffer<float>({1, 4, 4}));
  absl::flat_hash_map<absl::string_view, TensorBuffer> prefill_outputs;
  prefill_outputs.insert_or_assign("mtp_hidden", std::move(prefill_hidden));

  LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer decode_hidden,
                              CreateTensorBuffer<float>({1, 1, 4}));
  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_outputs;
  decode_outputs.insert_or_assign("mtp_hidden", std::move(decode_hidden));

  // Prompt has multimodal sentinel token -1 at index 1 followed by 2 text
  // tokens (indices 2, 3) -> only indices 2, 3 + 1 decode row = 3 rows queued.
  ASSERT_OK(drafter->OnPrefill(prefill_outputs, /*start_step=*/0,
                               /*row_tokens=*/{1, -1, 1, 1}, /*next_token=*/1));
  ASSERT_OK(drafter->Prime(/*position=*/5, /*token_id=*/2, decode_outputs));
  EXPECT_EQ(concrete_drafter->num_queued_rows(), 3);

  ASSERT_OK_AND_ASSIGN(
      auto state, LitertState::Create(env, base_model, "decode",
                                      /*executor_metadata=*/nullptr,
                                      LitertState::AllocationPolicy::kPingPong,
                                      /*batch_size=*/1));
  ASSERT_OK_AND_ASSIGN(auto round,
                       drafter->Draft(/*position=*/5, /*token_id=*/2, *state,
                                      /*random_state=*/nullptr,
                                      /*constrained_decoder=*/nullptr,
                                      /*preceding_tokens=*/{}));
  EXPECT_THAT(round[0], ElementsAre(2, 2, 2, 2));

  // If prefill ends with a negative next_token, drop prefill priming safely.
  ASSERT_OK(drafter->OnPrefill(prefill_outputs, /*start_step=*/0,
                               /*row_tokens=*/{1, 1, 1, 1}, /*next_token=*/-2));
  ASSERT_OK(drafter->Prime(/*position=*/5, /*token_id=*/2, decode_outputs));
  EXPECT_EQ(concrete_drafter->num_queued_rows(), 1);

  // If prefill only exported a single row [1, 1, 4] for 4 tokens, skip cached
  // prefill gracefully instead of failing Decode.
  LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer small_prefill,
                              CreateTensorBuffer<float>({1, 1, 4}));
  absl::flat_hash_map<absl::string_view, TensorBuffer> small_prefill_outputs;
  small_prefill_outputs.insert_or_assign("mtp_hidden",
                                         std::move(small_prefill));
  ASSERT_OK(drafter->OnPrefill(small_prefill_outputs, /*start_step=*/0,
                               /*row_tokens=*/{1, 1, 1, 1}, /*next_token=*/1));
  ASSERT_OK(drafter->Prime(/*position=*/5, /*token_id=*/2, decode_outputs));
  EXPECT_EQ(concrete_drafter->num_queued_rows(), 1);
}

TEST(LlmLiteRtStatefulMtpDrafterTest,
     PartialAcceptanceAndKLessThanVerifyWidthMinusOne) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  std::vector<uint8_t> embedder_bytes = BuildMinimalEmbedderModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto embedder_model, Model::CreateFromBuffer(BufferRef<uint8_t>(
                               embedder_bytes.data(), embedder_bytes.size())));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  std::vector<uint8_t> base_bytes = BuildMinimalBaseModel("mtp_hidden");
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(base_bytes.data(), base_bytes.size()),
          litert::HwAccelerators::kCpu));

  std::vector<uint8_t> mtp_bytes = BuildMinimalStatefulMtpModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_mtp,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(mtp_bytes.data(), mtp_bytes.size()),
          litert::HwAccelerators::kCpu));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  // Request K=1: `verify_2` doesn't exist in base_model, so it falls back to
  // `verify` (width=4). `max_round_tokens()` must report 4 (not K+1=2), and
  // partial rejection (row 0 predicts 1 != draft 2) emits just [1].
  StatefulMtpDrafterConfig config;
  config.max_draft_tokens = 1;
  LlmLiteRtVerifier::PassRunner partial_runner =
      [](absl::string_view /*sig*/,
         absl::flat_hash_map<absl::string_view, TensorBuffer>& /*inputs*/,
         absl::flat_hash_map<absl::string_view, TensorBuffer>& outputs)
      -> absl::Status {
    // Row 0 picks token 1 (rejects draft 2); remaining rows pick 2.
    const std::vector<float> logits = {
        0, 10, 0,  0,  //
        0, 0,  10, 0,  //
        0, 0,  10, 0,  //
        0, 0,  10, 0,  //
    };
    LITERT_RETURN_IF_ERROR(
        outputs.at("logits").Write<float>(absl::MakeConstSpan(logits)));
    return absl::OkStatus();
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmLiteRtStatefulMtpDrafter> concrete_drafter,
      LlmLiteRtStatefulMtpDrafter::Create(
          env, std::move(compiled_mtp), config, settings, base_model,
          *embedding_lookup, /*ple_manager=*/nullptr,
          /*executor_metadata=*/nullptr, std::move(partial_runner)));
  SpeculativeDrafter* drafter = concrete_drafter.get();
  EXPECT_EQ(drafter->num_draft_steps(), 1);
  EXPECT_EQ(drafter->max_round_tokens(), 4);

  LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer decode_hidden,
                              CreateTensorBuffer<float>({1, 1, 4}));
  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_outputs;
  decode_outputs.insert_or_assign("mtp_hidden", std::move(decode_hidden));
  ASSERT_OK(drafter->Prime(/*position=*/1, /*token_id=*/2, decode_outputs));

  ASSERT_OK_AND_ASSIGN(
      auto state, LitertState::Create(env, base_model, "decode",
                                      /*executor_metadata=*/nullptr,
                                      LitertState::AllocationPolicy::kPingPong,
                                      /*batch_size=*/1));
  ASSERT_OK_AND_ASSIGN(auto emitted,
                       drafter->Draft(/*position=*/1, /*token_id=*/2, *state,
                                      /*random_state=*/nullptr,
                                      /*constrained_decoder=*/nullptr,
                                      /*preceding_tokens=*/{}));
  EXPECT_THAT(emitted[0], ElementsAre(1));
  EXPECT_EQ(drafter->last_round_stats().drafted_tokens, 1);
  EXPECT_EQ(drafter->last_round_stats().accepted_tokens, 0);
  EXPECT_EQ(drafter->last_round_stats().emitted_tokens, 1);
  EXPECT_EQ(concrete_drafter->num_queued_rows(), 1);
}

TEST(LlmLiteRtStatefulMtpDrafterTest,
     RejectsMismatchedPrimeAndStepSignatureShapes) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  std::vector<uint8_t> embedder_bytes = BuildMinimalEmbedderModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto embedder_model, Model::CreateFromBuffer(BufferRef<uint8_t>(
                               embedder_bytes.data(), embedder_bytes.size())));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  std::vector<uint8_t> base_bytes = BuildMinimalBaseModel("mtp_hidden");
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(base_bytes.data(), base_bytes.size()),
          litert::HwAccelerators::kCpu));

  // `mtp_prime` ring_size=6 disagrees with `mtp_step` ring_size=8.
  std::vector<uint8_t> mtp_bytes = BuildMinimalStatefulMtpModel(
      /*include_prime=*/true, /*draft_token_id=*/2, /*prime_ring_size=*/6);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_mtp,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(mtp_bytes.data(), mtp_bytes.size()),
          litert::HwAccelerators::kCpu));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  EXPECT_THAT(LlmLiteRtStatefulMtpDrafter::Create(
                  env, std::move(compiled_mtp), StatefulMtpDrafterConfig{},
                  settings, base_model, *embedding_lookup,
                  /*ple_manager=*/nullptr),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(LlmLiteRtStatefulMtpDrafterTest,
     AppendTargetRowsRejectsNegativeOffsetsAndUndersizedPackedBuffers) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  std::vector<uint8_t> embedder_bytes = BuildMinimalEmbedderModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto embedder_model, Model::CreateFromBuffer(BufferRef<uint8_t>(
                               embedder_bytes.data(), embedder_bytes.size())));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  std::vector<uint8_t> base_bytes = BuildMinimalBaseModel("mtp_hidden");
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(base_bytes.data(), base_bytes.size()),
          litert::HwAccelerators::kCpu));

  std::vector<uint8_t> mtp_bytes = BuildMinimalStatefulMtpModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_mtp,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(mtp_bytes.data(), mtp_bytes.size()),
          litert::HwAccelerators::kCpu));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto drafter,
      LlmLiteRtStatefulMtpDrafter::Create(
          env, std::move(compiled_mtp), StatefulMtpDrafterConfig{}, settings,
          base_model, *embedding_lookup, /*ple_manager=*/nullptr));

  LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer hidden,
                              CreateTensorBuffer<float>({1, 2, 4}));
  const int token = 1;
  EXPECT_THAT(drafter->AppendTargetRows(hidden, /*row_offset=*/-1,
                                        /*start_pos=*/0, /*num_rows=*/1,
                                        absl::MakeConstSpan(&token, 1)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(drafter->AppendTargetRows(hidden, /*row_offset=*/0,
                                        /*start_pos=*/-1, /*num_rows=*/1,
                                        absl::MakeConstSpan(&token, 1)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // A padded TensorBuffer whose `Size()` (64 bytes) is large enough for 2 rows
  // (32 bytes) but whose `PackedSize()` only holds 1 row (16 bytes) must be
  // rejected when reading 2 rows.
  const RankedTensorType one_row_type(ElementType::Float32,
                                      Layout(Dimensions({1, 1, 4})));
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer padded_one_row,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory,
                                  one_row_type, /*buffer_size=*/64));
  const std::vector<int> two_tokens = {1, 1};
  EXPECT_THAT(
      drafter->AppendTargetRows(padded_one_row, /*row_offset=*/0,
                                /*start_pos=*/0, /*num_rows=*/2, two_tokens),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // A buffer with enough total elements (8 == 2 * 4) but mismatched trailing
  // hidden dimension ([1, 1, 8] vs expected hidden_dim=4) must be rejected.
  LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer wrong_trailing_dim,
                              CreateTensorBuffer<float>({1, 1, 8}));
  EXPECT_THAT(
      drafter->AppendTargetRows(wrong_trailing_dim, /*row_offset=*/0,
                                /*start_pos=*/0, /*num_rows=*/2, two_tokens),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LlmLiteRtStatefulMtpDrafterTest,
     RespectsSelectedSignaturesAndHandlesIntMaxDraftTokens) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  std::vector<uint8_t> embedder_bytes = BuildMinimalEmbedderModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto embedder_model, Model::CreateFromBuffer(BufferRef<uint8_t>(
                               embedder_bytes.data(), embedder_bytes.size())));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  std::vector<uint8_t> base_bytes = BuildMinimalBaseModel("mtp_hidden");
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(base_bytes.data(), base_bytes.size()),
          litert::HwAccelerators::kCpu));

  // (a) When selected_signatures excludes `verify_3`, Create must keep `verify`
  //     (width=4) even though `max_draft_tokens = 2` matches `verify_3`.
  {
    std::vector<uint8_t> mtp_bytes = BuildMinimalStatefulMtpModel();
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto compiled_mtp,
        CompiledModel::Create(
            env, BufferRef<uint8_t>(mtp_bytes.data(), mtp_bytes.size()),
            litert::HwAccelerators::kCpu));
    ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
    ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                            model_assets, Backend::CPU));
    settings.SetSelectedSignatures({"decode", "verify"});

    StatefulMtpDrafterConfig config;
    config.max_draft_tokens = 2;
    ASSERT_OK_AND_ASSIGN(
        auto drafter,
        LlmLiteRtStatefulMtpDrafter::Create(
            env, std::move(compiled_mtp), config, settings, base_model,
            *embedding_lookup, /*ple_manager=*/nullptr));
    EXPECT_EQ(drafter->num_draft_steps(), 2);
    EXPECT_EQ(drafter->max_round_tokens(), 4);
  }

  // (b) `max_draft_tokens = INT_MAX` must not overflow when formatting narrow
  //     signature names and clamps cleanly to `verifier->width() - 1`.
  {
    std::vector<uint8_t> mtp_bytes = BuildMinimalStatefulMtpModel();
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto compiled_mtp,
        CompiledModel::Create(
            env, BufferRef<uint8_t>(mtp_bytes.data(), mtp_bytes.size()),
            litert::HwAccelerators::kCpu));
    ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
    ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                            model_assets, Backend::CPU));

    StatefulMtpDrafterConfig config;
    config.max_draft_tokens = std::numeric_limits<int>::max();
    ASSERT_OK_AND_ASSIGN(
        auto drafter,
        LlmLiteRtStatefulMtpDrafter::Create(
            env, std::move(compiled_mtp), config, settings, base_model,
            *embedding_lookup, /*ple_manager=*/nullptr));
    EXPECT_EQ(drafter->num_draft_steps(), 3);
    EXPECT_EQ(drafter->max_round_tokens(), 4);
  }
}

TEST(LlmLiteRtStatefulMtpDrafterTest, RejectsOutOfVocabDraftTokenId) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  std::vector<uint8_t> embedder_bytes = BuildMinimalEmbedderModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto embedder_model, Model::CreateFromBuffer(BufferRef<uint8_t>(
                               embedder_bytes.data(), embedder_bytes.size())));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  // Base model vocab_size = 4; drafter emits out-of-range token id 99.
  std::vector<uint8_t> base_bytes = BuildMinimalBaseModel("mtp_hidden");
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(base_bytes.data(), base_bytes.size()),
          litert::HwAccelerators::kCpu));

  std::vector<uint8_t> mtp_bytes = BuildMinimalStatefulMtpModel(
      /*include_prime=*/true, /*draft_token_id=*/99);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_mtp,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(mtp_bytes.data(), mtp_bytes.size()),
          litert::HwAccelerators::kCpu));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto drafter,
      LlmLiteRtStatefulMtpDrafter::Create(
          env, std::move(compiled_mtp), StatefulMtpDrafterConfig{}, settings,
          base_model, *embedding_lookup, /*ple_manager=*/nullptr));

  LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer decode_hidden,
                              CreateTensorBuffer<float>({1, 1, 4}));
  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_outputs;
  decode_outputs.insert_or_assign("mtp_hidden", std::move(decode_hidden));
  ASSERT_OK(drafter->Prime(/*position=*/1, /*token_id=*/2, decode_outputs));

  ASSERT_OK_AND_ASSIGN(
      auto state, LitertState::Create(env, base_model, "decode",
                                      /*executor_metadata=*/nullptr,
                                      LitertState::AllocationPolicy::kPingPong,
                                      /*batch_size=*/1));
  EXPECT_THAT(drafter->Draft(/*position=*/1, /*token_id=*/2, *state,
                             /*random_state=*/nullptr,
                             /*constrained_decoder=*/nullptr,
                             /*preceding_tokens=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

class FakeMtpModelOnlyResources : public ModelResources {
 public:
  explicit FakeMtpModelOnlyResources(Model mtp_model)
      : mtp_model_(std::move(mtp_model)) {}

  using ModelResources::GetTFLiteModel;
  using ModelResources::GetTFLiteModelBuffer;
  using ModelResources::HasTFLiteModel;

  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType model_type) override {
    return model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER;
  }

  absl::StatusOr<const litert::Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    if (model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER) {
      return &mtp_model_;
    }
    return absl::NotFoundError("Model not found");
  }

  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return absl::UnimplementedError("GetTFLiteModelBuffer unimplemented");
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("Not implemented");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::NotFoundError("Metadata not found");
  }

 private:
  Model mtp_model_;
};

TEST(LlmLiteRtStatefulMtpDrafterTest,
     CreateFromModelResourcesUsesGetTFLiteModelWithoutModelBuffer) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  std::vector<uint8_t> embedder_bytes = BuildMinimalEmbedderModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto embedder_model, Model::CreateFromBuffer(BufferRef<uint8_t>(
                               embedder_bytes.data(), embedder_bytes.size())));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  std::vector<uint8_t> base_bytes = BuildMinimalBaseModel("mtp_hidden");
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(base_bytes.data(), base_bytes.size()),
          litert::HwAccelerators::kCpu));

  std::vector<uint8_t> mtp_bytes = BuildMinimalStatefulMtpModel();
  LITERT_ASSERT_OK_AND_ASSIGN(auto mtp_model,
                              Model::CreateFromBuffer(BufferRef<uint8_t>(
                                  mtp_bytes.data(), mtp_bytes.size())));
  FakeMtpModelOnlyResources resources(std::move(mtp_model));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      auto drafter,
      LlmLiteRtStatefulMtpDrafter::Create(
          env, resources, StatefulMtpDrafterConfig{}, settings, base_model,
          *embedding_lookup, /*ple_manager=*/nullptr));
  EXPECT_EQ(drafter->num_draft_steps(), 3);
}

}  // namespace
}  // namespace litert::lm
