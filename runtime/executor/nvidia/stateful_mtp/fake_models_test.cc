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
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::Contains;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FloatEq;
using ::testing::FloatNear;
using ::testing::Ne;
using ::testing::Not;
using ::testing::Pointwise;

struct BaseRunOutputs {
  std::vector<int> argmax_tokens;
  std::vector<float> mtp_hidden;
  absl::flat_hash_map<std::string, std::vector<float>> vstep_states;
};

absl::StatusOr<std::vector<float>> ReadFloats(TensorBuffer& buffer) {
  LITERT_ASSIGN_OR_RETURN(std::vector<float> values,
                          CopyFromTensorBuffer<float>(buffer));
  return values;
}

absl::Status WriteFloats(TensorBuffer& buffer, absl::Span<const float> values) {
  LITERT_RETURN_IF_ERROR(buffer.Write<float>(values));
  return absl::OkStatus();
}

struct FakeBaseEnv {
  std::optional<Environment> env;
  std::optional<Model> embedder_model;
  std::optional<Model> ple_model;
  std::unique_ptr<EmbeddingLookupManager> embedder;
  std::unique_ptr<EmbeddingLookupManager> ple_embedder;
  proto::ExecutorMetadata metadata;

  static absl::StatusOr<std::unique_ptr<FakeBaseEnv>> Create() {
    auto h = std::make_unique<FakeBaseEnv>();
    LITERT_ASSIGN_OR_RETURN(Environment env, Environment::Create({}));
    h->env.emplace(std::move(env));
    LITERT_ASSIGN_OR_RETURN(
        Model emb_m,
        Model::CreateFromFile(FakeModelPath("fake_embedder.tflite")));
    h->embedder_model.emplace(std::move(emb_m));
    auto emb =
        EmbeddingLookupManager::Create(*h->env, &*h->embedder_model,
                                       /*fully_supports_multi_modal=*/false);
    if (!emb.ok()) return emb.status();
    h->embedder = *std::move(emb);
    LITERT_ASSIGN_OR_RETURN(
        Model ple_m,
        Model::CreateFromFile(FakeModelPath("fake_ple_embedder.tflite")));
    h->ple_model.emplace(std::move(ple_m));
    auto ple =
        EmbeddingLookupManager::Create(*h->env, &*h->ple_model,
                                       /*fully_supports_multi_modal=*/false);
    if (!ple.ok()) return ple.status();
    h->ple_embedder = *std::move(ple);
    h->metadata = FakeBaseExecutorMetadata();
    return h;
  }
};

// Runs `signature_key` on `base_model` with `tokens` at `[start_pos, ...)`.
absl::StatusOr<BaseRunOutputs> RunBasePass(
    CompiledModel& base_model, LitertState& state,
    EmbeddingLookupManager& embedder, EmbeddingLookupManager& ple_embedder,
    absl::string_view signature_key, int width, int start_pos,
    absl::Span<const int> tokens, absl::Span<const int> preceding_tokens) {
  LITERT_ASSIGN_OR_RETURN(SimpleSignature sig,
                          base_model.FindSignature(signature_key));
  auto sb_or = state.GetStateBuffers(base_model, signature_key);
  if (!sb_or.ok()) return sb_or.status();
  LitertState::StateBuffers sb = *std::move(sb_or);

  absl::flat_hash_map<absl::string_view, TensorBuffer> inputs;
  absl::flat_hash_map<absl::string_view, TensorBuffer> outputs;
  for (auto& [name, buf] : sb.input_buffers) {
    LITERT_ASSIGN_OR_RETURN(auto dup, buf.Duplicate());
    inputs.insert_or_assign(name, std::move(dup));
  }
  for (auto& [name, buf] : sb.output_buffers) {
    LITERT_ASSIGN_OR_RETURN(auto dup, buf.Duplicate());
    outputs.insert_or_assign(name, std::move(dup));
  }

  for (absl::string_view name : sig.InputNames()) {
    if (inputs.contains(name)) continue;
    LITERT_ASSIGN_OR_RETURN(TensorBuffer buf,
                            base_model.CreateInputBuffer(signature_key, name));
    if (name == "embeddings") {
      auto st = embedder.LookupPrefill(tokens, &buf, /*token_offset=*/0);
      if (!st.ok()) return st;
    } else if (name == "per_layer_embeddings") {
      auto st = ple_embedder.LookupPrefill(tokens, &buf, /*token_offset=*/0,
                                           preceding_tokens);
      if (!st.ok()) return st;
    } else if (name == "input_pos") {
      std::vector<int32_t> pos(static_cast<size_t>(width), 0);
      for (size_t i = 0; i < tokens.size(); ++i) {
        pos[i] = static_cast<int32_t>(start_pos + static_cast<int>(i));
      }
      LITERT_RETURN_IF_ERROR(buf.Write<int32_t>(absl::MakeConstSpan(pos)));
    } else if (name == "mask") {
      std::vector<uint8_t> mask(static_cast<size_t>(width) * kFakeContextSize,
                                0);
      for (size_t i = 0; i < tokens.size(); ++i) {
        const int pos = start_pos + static_cast<int>(i);
        for (int col = 0; col <= pos && col < kFakeContextSize; ++col) {
          mask[i * kFakeContextSize + col] = 1;
        }
      }
      LITERT_RETURN_IF_ERROR(buf.Write<uint8_t>(absl::MakeConstSpan(mask)));
    }
    inputs.insert_or_assign(name, std::move(buf));
  }
  for (absl::string_view name : sig.OutputNames()) {
    if (outputs.contains(name)) continue;
    LITERT_ASSIGN_OR_RETURN(TensorBuffer buf,
                            base_model.CreateOutputBuffer(signature_key, name));
    outputs.insert_or_assign(name, std::move(buf));
  }

  LITERT_RETURN_IF_ERROR(base_model.Run(signature_key, inputs, outputs));
  state.CommitRun();

  BaseRunOutputs result;
  if (auto it = outputs.find("logits"); it != outputs.end()) {
    auto logits_or = ReadFloats(it->second);
    if (!logits_or.ok()) return logits_or.status();
    const std::vector<float>& logits = *logits_or;
    for (size_t i = 0; i < tokens.size(); ++i) {
      const float* row = logits.data() + i * kFakeVocabSize;
      int best = 0;
      for (int v = 1; v < kFakeVocabSize; ++v) {
        if (row[v] > row[best]) best = v;
      }
      result.argmax_tokens.push_back(best);
    }
  }
  if (auto it = outputs.find("mtp_hidden"); it != outputs.end()) {
    auto hidden_or = ReadFloats(it->second);
    if (!hidden_or.ok()) return hidden_or.status();
    result.mtp_hidden = *std::move(hidden_or);
  }
  for (auto& [name, buf] : outputs) {
    if (name.find("kv_cache_vstep") == 0) {
      auto data_or = ReadFloats(buf);
      if (!data_or.ok()) return data_or.status();
      result.vstep_states.emplace(std::string(name), *std::move(data_or));
    }
  }
  return result;
}

TEST(FakeModelsContractTest, BaseAndDrafterSignaturesMatchContract) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel base,
      CompiledModel::Create(env, FakeModelPath("fake_base.tflite"),
                            HwAccelerators::kCpu));
  LITERT_ASSERT_OK_AND_ASSIGN(auto base_keys, base.GetSignatureKeys());
  EXPECT_THAT(base_keys, Contains("prefill_8"));
  EXPECT_THAT(base_keys, Contains("decode"));
  EXPECT_THAT(base_keys, Contains("verify_2"));
  EXPECT_THAT(base_keys, Contains("verify_3"));
  EXPECT_THAT(base_keys, Contains("verify"));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature verify_sig,
                              base.FindSignature("verify"));
  EXPECT_THAT(verify_sig.OutputNames(), Contains("logits"));
  EXPECT_THAT(verify_sig.OutputNames(), Contains("mtp_hidden"));
  EXPECT_THAT(verify_sig.OutputNames(), Contains("kv_cache_vstep0_r_0"));
  EXPECT_THAT(verify_sig.OutputNames(), Contains("kv_cache_vstep2_ple_c_0_0"));
  EXPECT_THAT(verify_sig.OutputNames(), Contains("kv_cache_idx_block_k_1"));
  EXPECT_THAT(verify_sig.OutputNames(),
              Not(Contains("kv_cache_vstep0_idx_ring_k_1")));

  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel base_rv,
      CompiledModel::Create(env, FakeModelPath("fake_base_ring_vstep.tflite"),
                            HwAccelerators::kCpu));
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature rv_sig,
                              base_rv.FindSignature("verify_2"));
  EXPECT_THAT(rv_sig.OutputNames(), Contains("kv_cache_vstep0_idx_ring_k_1"));

  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel base_inc,
      CompiledModel::Create(env,
                            FakeModelPath("fake_base_incomplete_vstep.tflite"),
                            HwAccelerators::kCpu));
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature inc_v2,
                              base_inc.FindSignature("verify_2"));
  EXPECT_THAT(inc_v2.OutputNames(), Not(Contains("mtp_hidden")));
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature inc_v4,
                              base_inc.FindSignature("verify"));
  EXPECT_THAT(inc_v4.OutputNames(), Contains("kv_cache_vstep0_r_0"));
  EXPECT_THAT(inc_v4.OutputNames(), Not(Contains("kv_cache_vstep1_r_0")));
  EXPECT_THAT(inc_v4.OutputNames(), Contains("kv_cache_vstep2_r_0"));

  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel drafter,
      CompiledModel::Create(env, FakeModelPath("fake_drafter_exact.tflite"),
                            HwAccelerators::kCpu));
  LITERT_ASSERT_OK_AND_ASSIGN(auto drafter_keys, drafter.GetSignatureKeys());
  EXPECT_THAT(drafter_keys, Contains("mtp_step"));
  EXPECT_THAT(drafter_keys, Contains("mtp_prime"));

  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel no_prime,
      CompiledModel::Create(env, FakeModelPath("fake_drafter_no_prime.tflite"),
                            HwAccelerators::kCpu));
  LITERT_ASSERT_OK_AND_ASSIGN(auto no_prime_keys, no_prime.GetSignatureKeys());
  EXPECT_THAT(no_prime_keys, ElementsAre("mtp_step"));

  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel seq_stub,
      CompiledModel::Create(
          env, FakeModelPath("fake_drafter_sequential_stub.tflite"),
          HwAccelerators::kCpu));
  LITERT_ASSERT_OK_AND_ASSIGN(auto stub_keys, seq_stub.GetSignatureKeys());
  EXPECT_THAT(stub_keys, ElementsAre("mtp"));
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature stub_sig,
                              seq_stub.FindSignature("mtp"));
  EXPECT_THAT(stub_sig.OutputNames(), Contains("logits"));
  EXPECT_THAT(stub_sig.OutputNames(), Contains("projected_activations"));
}

TEST(FakeModelsContractTest, PrefillDecodeAndVerifyAgreeOnLogitsAndHidden) {
  ASSERT_OK_AND_ASSIGN(auto f_ptr, FakeBaseEnv::Create());
  FakeBaseEnv& f = *f_ptr;
  EXPECT_EQ(f.ple_embedder->GetTextEmbeddingLookup()->GetTokenWindowSize(), 3);
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel base,
      CompiledModel::Create(*f.env, FakeModelPath("fake_base.tflite"),
                            HwAccelerators::kCpu));
  const std::vector<int> seq = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8};

  ASSERT_OK_AND_ASSIGN(
      auto decode_state,
      LitertState::Create(*f.env, base, "prefill_8", &f.metadata,
                          LitertState::AllocationPolicy::kInplace,
                          /*batch_size=*/1));
  std::vector<std::vector<float>> decode_hiddens;
  for (int p = 0; p < static_cast<int>(seq.size()); ++p) {
    ASSERT_OK_AND_ASSIGN(
        BaseRunOutputs out,
        RunBasePass(base, *decode_state, *f.embedder, *f.ple_embedder, "decode",
                    /*width=*/1, p, absl::MakeConstSpan(&seq[p], 1),
                    absl::MakeConstSpan(seq.data(), p)));
    EXPECT_THAT(
        out.argmax_tokens,
        ElementsAre(FakeBaseNextToken(absl::MakeConstSpan(seq.data(), p + 1))));
    decode_hiddens.push_back(out.mtp_hidden);
  }

  ASSERT_OK_AND_ASSIGN(
      auto spec_state,
      LitertState::Create(*f.env, base, "prefill_8", &f.metadata,
                          LitertState::AllocationPolicy::kInplace,
                          /*batch_size=*/1));
  ASSERT_OK_AND_ASSIGN(
      BaseRunOutputs prefill_out,
      RunBasePass(base, *spec_state, *f.embedder, *f.ple_embedder, "prefill_8",
                  kFakePrefillLength, /*start_pos=*/0,
                  absl::MakeConstSpan(seq.data(), 3), /*preceding_tokens=*/{}));
  for (int p = 0; p < 3; ++p) {
    absl::Span<const float> row(
        prefill_out.mtp_hidden.data() + p * kFakeHiddenDim, kFakeHiddenDim);
    EXPECT_THAT(row, Pointwise(FloatNear(1e-5f), decode_hiddens[p]));
  }

  struct PassSpec {
    absl::string_view key;
    int width;
    int start;
  };
  for (const PassSpec& pass :
       {PassSpec{"verify_2", 2, 3}, PassSpec{"verify_3", 3, 5},
        PassSpec{"verify", 4, 8}}) {
    ASSERT_OK_AND_ASSIGN(
        BaseRunOutputs out,
        RunBasePass(base, *spec_state, *f.embedder, *f.ple_embedder, pass.key,
                    pass.width, pass.start,
                    absl::MakeConstSpan(seq.data() + pass.start, pass.width),
                    absl::MakeConstSpan(seq.data(), pass.start)));
    std::vector<int> expected;
    for (int i = 0; i < pass.width; ++i) {
      expected.push_back(FakeBaseNextToken(
          absl::MakeConstSpan(seq.data(), pass.start + i + 1)));
      absl::Span<const float> row(out.mtp_hidden.data() + i * kFakeHiddenDim,
                                  kFakeHiddenDim);
      EXPECT_THAT(row,
                  Pointwise(FloatNear(1e-5f), decode_hiddens[pass.start + i]));
    }
    EXPECT_THAT(out.argmax_tokens, ElementsAreArray(expected));
  }
}

TEST(FakeModelsContractTest,
     MicroBlockRebuildWipesRingOnRejectedCompletionUnlessGuarded) {
  ASSERT_OK_AND_ASSIGN(auto f_ptr, FakeBaseEnv::Create());
  FakeBaseEnv& f = *f_ptr;
  const std::vector<int> seq = {3, 1, 4, 1, 5};
  const int expected_pos3 =
      FakeBaseNextToken(absl::MakeConstSpan(seq.data(), 4));

  auto run_pos2_verify2 = [&](absl::string_view base_file,
                              absl::Span<const int> pass_tokens,
                              bool restore_ring_vstep,
                              bool expect_wiped_ring) -> absl::StatusOr<int> {
    LITERT_ASSIGN_OR_RETURN(
        CompiledModel base,
        CompiledModel::Create(*f.env, FakeModelPath(base_file),
                              HwAccelerators::kCpu));
    auto state_or = LitertState::Create(*f.env, base, "prefill_8", &f.metadata,
                                        LitertState::AllocationPolicy::kInplace,
                                        /*batch_size=*/1);
    if (!state_or.ok()) return state_or.status();
    std::unique_ptr<LitertState> state = *std::move(state_or);

    auto pre = RunBasePass(base, *state, *f.embedder, *f.ple_embedder,
                           "prefill_8", kFakePrefillLength, 0,
                           absl::MakeConstSpan(seq.data(), 2), {});
    if (!pre.ok()) return pre.status();

    auto ver = RunBasePass(base, *state, *f.embedder, *f.ple_embedder,
                           "verify_2", /*width=*/2, /*start_pos=*/2,
                           pass_tokens, absl::MakeConstSpan(seq.data(), 2));
    if (!ver.ok()) return ver.status();

    auto bufs_or = state->GetStateBuffers(base, "decode");
    if (!bufs_or.ok()) return bufs_or.status();
    if (expect_wiped_ring) {
      auto ring_or =
          ReadFloats(bufs_or->output_buffers.at("kv_cache_idx_ring_k_1"));
      if (!ring_or.ok()) return ring_or.status();
      EXPECT_THAT(*ring_or, Each(FloatEq(0.0f)));
    }
    for (absl::string_view suffix : {"r_0", "c_0", "ple_c_0_0"}) {
      auto st = WriteFloats(
          bufs_or->output_buffers.at(absl::StrCat("kv_cache_", suffix)),
          ver->vstep_states.at(absl::StrCat("kv_cache_vstep0_", suffix)));
      if (!st.ok()) return st;
    }
    if (restore_ring_vstep) {
      auto st =
          WriteFloats(bufs_or->output_buffers.at("kv_cache_idx_ring_k_1"),
                      ver->vstep_states.at("kv_cache_vstep0_idx_ring_k_1"));
      if (!st.ok()) return st;
    }
    auto dec = RunBasePass(base, *state, *f.embedder, *f.ple_embedder, "decode",
                           /*width=*/1, /*start_pos=*/3,
                           absl::MakeConstSpan(&seq[3], 1),
                           absl::MakeConstSpan(seq.data(), 3));
    if (!dec.ok()) return dec.status();
    return dec->argmax_tokens[0];
  };

  // Unguarded rejected draft at s == R - 2 (pos 2), W = 2 completes block 0,
  // wipes the ring to zeros, and corrupts pos 3 logits.
  ASSERT_OK_AND_ASSIGN(int unguarded,
                       run_pos2_verify2("fake_base.tflite", {seq[2], 15},
                                        /*restore_ring_vstep=*/false,
                                        /*expect_wiped_ring=*/true));
  EXPECT_THAT(unguarded, Ne(expected_pos3));

  // Micro-block guard pads verify_2 to 1 valid row at s == R - 2 -> exact.
  ASSERT_OK_AND_ASSIGN(int guarded,
                       run_pos2_verify2("fake_base.tflite", {seq[2]},
                                        /*restore_ring_vstep=*/false,
                                        /*expect_wiped_ring=*/false));
  EXPECT_EQ(guarded, expected_pos3);

  // Ring-vstep variant restores ring via vstep0 even with rejected draft.
  ASSERT_OK_AND_ASSIGN(
      int with_ring_vstep,
      run_pos2_verify2("fake_base_ring_vstep.tflite", {seq[2], 15},
                       /*restore_ring_vstep=*/true,
                       /*expect_wiped_ring=*/true));
  EXPECT_EQ(with_ring_vstep, expected_pos3);
}

TEST(FakeModelsContractTest,
     DrafterPredictsExactlyAcrossRingWrapAndDetectsBadMask) {
  ASSERT_OK_AND_ASSIGN(auto f_ptr, FakeBaseEnv::Create());
  FakeBaseEnv& f = *f_ptr;
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel base,
      CompiledModel::Create(*f.env, FakeModelPath("fake_base.tflite"),
                            HwAccelerators::kCpu));
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel drafter,
      CompiledModel::Create(*f.env, FakeModelPath("fake_drafter_exact.tflite"),
                            HwAccelerators::kCpu));
  ASSERT_OK_AND_ASSIGN(
      auto state, LitertState::Create(*f.env, base, "prefill_8", &f.metadata,
                                      LitertState::AllocationPolicy::kInplace,
                                      /*batch_size=*/1));
  const std::vector<int> seq = FakeBaseContinuation({3}, /*num_tokens=*/10);

  ASSERT_OK_AND_ASSIGN(
      BaseRunOutputs decode0,
      RunBasePass(base, *state, *f.embedder, *f.ple_embedder, "decode",
                  /*width=*/1, /*start_pos=*/0, absl::MakeConstSpan(&seq[0], 1),
                  {}));
  std::vector<float> current_hidden = decode0.mtp_hidden;

  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer kv_k, drafter.CreateInputBuffer("mtp_step", "mtp_kv_k"));
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer kv_v, drafter.CreateInputBuffer("mtp_step", "mtp_kv_v"));
  LITERT_ASSERT_OK(kv_k.Clear());
  LITERT_ASSERT_OK(kv_v.Clear());

  std::vector<int> slot_pos(kFakeDrafterRingSize, -1);
  auto run_step = [&](int pos, int next_tok, absl::Span<const float> hidden,
                      bool corrupt_mask) -> absl::StatusOr<int> {
    const int slot = pos % kFakeDrafterRingSize;
    slot_pos[slot] = pos;
    std::vector<float> mask(kFakeDrafterRingSize, kFakeDrafterMaskedValue);
    for (int s = 0; s < kFakeDrafterRingSize; ++s) {
      if (slot_pos[s] >= 0 && slot_pos[s] <= pos &&
          slot_pos[s] > pos - kFakeDrafterRingSize) {
        mask[s] = 0.0f;
      }
    }
    if (corrupt_mask) mask[slot] = kFakeDrafterMaskedValue;

    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer emb_buf,
        drafter.CreateInputBuffer("mtp_step", "embeddings"));
    auto emb_st = f.embedder->LookupPrefill(absl::MakeConstSpan(&next_tok, 1),
                                            &emb_buf, 0);
    if (!emb_st.ok()) return emb_st;
    LITERT_ASSIGN_OR_RETURN(TensorBuffer hidden_buf,
                            drafter.CreateInputBuffer("mtp_step", "hidden"));
    LITERT_RETURN_IF_ERROR(hidden_buf.Write<float>(hidden));
    LITERT_ASSIGN_OR_RETURN(TensorBuffer pos_buf,
                            drafter.CreateInputBuffer("mtp_step", "input_pos"));
    const int32_t pos_i32 = pos;
    LITERT_RETURN_IF_ERROR(
        pos_buf.Write<int32_t>(absl::MakeConstSpan(&pos_i32, 1)));
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer slot_buf,
        drafter.CreateInputBuffer("mtp_step", "cache_slot"));
    const int32_t slot_i32 = slot;
    LITERT_RETURN_IF_ERROR(
        slot_buf.Write<int32_t>(absl::MakeConstSpan(&slot_i32, 1)));
    LITERT_ASSIGN_OR_RETURN(TensorBuffer mask_buf,
                            drafter.CreateInputBuffer("mtp_step", "mask"));
    LITERT_RETURN_IF_ERROR(mask_buf.Write<float>(absl::MakeConstSpan(mask)));
    LITERT_ASSIGN_OR_RETURN(TensorBuffer ids_out, drafter.CreateOutputBuffer(
                                                      "mtp_step", "draft_ids"));
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer proj_out,
        drafter.CreateOutputBuffer("mtp_step", "projected"));

    LITERT_ASSIGN_OR_RETURN(TensorBuffer kv_k_in, kv_k.Duplicate());
    LITERT_ASSIGN_OR_RETURN(TensorBuffer kv_v_in, kv_v.Duplicate());
    LITERT_ASSIGN_OR_RETURN(TensorBuffer kv_k_out, kv_k.Duplicate());
    LITERT_ASSIGN_OR_RETURN(TensorBuffer kv_v_out, kv_v.Duplicate());

    absl::flat_hash_map<absl::string_view, TensorBuffer> inputs;
    inputs.emplace("embeddings", std::move(emb_buf));
    inputs.emplace("hidden", std::move(hidden_buf));
    inputs.emplace("input_pos", std::move(pos_buf));
    inputs.emplace("cache_slot", std::move(slot_buf));
    inputs.emplace("mask", std::move(mask_buf));
    inputs.emplace("mtp_kv_k", std::move(kv_k_in));
    inputs.emplace("mtp_kv_v", std::move(kv_v_in));

    absl::flat_hash_map<absl::string_view, TensorBuffer> outputs;
    outputs.emplace("draft_ids", std::move(ids_out));
    outputs.emplace("projected", std::move(proj_out));
    outputs.emplace("mtp_kv_k", std::move(kv_k_out));
    outputs.emplace("mtp_kv_v", std::move(kv_v_out));

    LITERT_RETURN_IF_ERROR(drafter.Run("mtp_step", inputs, outputs));
    auto proj_or = ReadFloats(outputs.at("projected"));
    if (!proj_or.ok()) return proj_or.status();
    current_hidden = *std::move(proj_or);
    LITERT_ASSIGN_OR_RETURN(
        std::vector<int32_t> ids,
        CopyFromTensorBuffer<int32_t>(outputs.at("draft_ids")));
    return static_cast<int>(ids[0]);
  };

  for (int p = 0; p < 9; ++p) {
    ASSERT_OK_AND_ASSIGN(int drafted, run_step(p, seq[p + 1], current_hidden,
                                               /*corrupt_mask=*/false));
    EXPECT_EQ(drafted, seq[p + 2]) << "at step " << p;
  }

  ASSERT_OK_AND_ASSIGN(
      int corrupted,
      run_step(/*pos=*/9, seq[10], current_hidden, /*corrupt_mask=*/true));
  EXPECT_NE(corrupted, FakeBaseNextToken(seq));
}

}  // namespace
}  // namespace litert::lm::nvidia
