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
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/nvidia/parallel_mtp/parallel_mtp_masks.h"
#include "runtime/executor/nvidia/parallel_mtp/testing/fake_model_test_utils.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FloatNear;
using ::testing::Ne;
using ::testing::Not;
using ::testing::Pointwise;
using ::testing::UnorderedElementsAre;

std::vector<int> DimsOf(const RankedTensorType& type) {
  const auto& dims = type.Layout().Dimensions();
  return std::vector<int>(dims.begin(), dims.end());
}

int ArgmaxRow(absl::Span<const float> row) {
  ABSL_CHECK(!row.empty());
  int best = 0;
  for (int i = 1; i < static_cast<int>(row.size()); ++i) {
    if (row[i] > row[best]) {
      best = i;
    }
  }
  return best;
}

struct TopKResult {
  std::vector<int32_t> ids;
  std::vector<float> values;
};

TopKResult TopKRow(absl::Span<const float> row, int top_k) {
  std::vector<int> indices(row.size());
  std::iota(indices.begin(), indices.end(), 0);
  absl::c_partial_sort(indices, indices.begin() + top_k, [&](int a, int b) {
    if (row[a] != row[b]) {
      return row[a] > row[b];
    }
    return a < b;
  });
  TopKResult result;
  result.ids.reserve(top_k);
  result.values.reserve(top_k);
  for (int k = 0; k < top_k; ++k) {
    result.ids.push_back(static_cast<int32_t>(indices[k]));
    result.values.push_back(row[indices[k]]);
  }
  return result;
}

struct BaseMasks {
  std::vector<uint8_t> global;
  std::vector<uint8_t> local;
};

BaseMasks BuildBaseMasks(const FakeParallelFamily& family, int width,
                         int start_pos, int num_tokens, bool is_prefill) {
  BaseMasks masks;
  masks.global.assign(
      static_cast<size_t>(width) * static_cast<size_t>(family.global_context),
      0);
  for (int t = 0; t < num_tokens; ++t) {
    const int q = start_pos + t;
    for (int c = 0; c <= q && c < family.global_context; ++c) {
      masks.global[static_cast<size_t>(t) *
                       static_cast<size_t>(family.global_context) +
                   static_cast<size_t>(c)] = 1;
    }
  }
  if (!family.has_local_ring()) {
    return masks;
  }

  const int ring = family.local_ring;
  const int win = family.sliding_window;
  if (is_prefill) {
    const int cols = ring + width;
    masks.local.assign(static_cast<size_t>(width) * static_cast<size_t>(cols),
                       0);
    for (int t = 0; t < num_tokens; ++t) {
      const int q = start_pos + t;
      if (start_pos > 0) {
        const int last = start_pos - 1;
        for (int c = 0; c < ring; ++c) {
          const int diff = ((last - c) % ring + ring) % ring;
          const int y = last - diff;
          if (y >= 0 && y < start_pos && y >= q - win + 1) {
            masks.local[static_cast<size_t>(t) * static_cast<size_t>(cols) +
                        static_cast<size_t>(c)] = 1;
          }
        }
      }
      for (int j = 0; j < num_tokens; ++j) {
        if (j <= t && t - j <= win - 1) {
          masks.local[static_cast<size_t>(t) * static_cast<size_t>(cols) +
                      static_cast<size_t>(ring + j)] = 1;
        }
      }
    }
  } else {
    masks.local.assign(static_cast<size_t>(width) * static_cast<size_t>(ring),
                       0);
    for (int t = 0; t < num_tokens; ++t) {
      const int q = start_pos + t;
      for (int c = 0; c < ring; ++c) {
        const int dist = ((q - c) % ring + ring) % ring;
        if (dist <= win - 1 && dist <= q && dist <= ring - num_tokens) {
          masks.local[static_cast<size_t>(t) * static_cast<size_t>(ring) +
                      static_cast<size_t>(c)] = 1;
        }
      }
    }
  }
  return masks;
}

struct FakeParallelEnv {
  std::optional<Environment> env;
  std::optional<Model> embedder_model;
  std::unique_ptr<EmbeddingLookupManager> embedder;

  static absl::StatusOr<std::unique_ptr<FakeParallelEnv>> Create() {
    auto harness = std::make_unique<FakeParallelEnv>();
    LITERT_ASSIGN_OR_RETURN(Environment env, Environment::Create({}));
    harness->env.emplace(std::move(env));
    LITERT_ASSIGN_OR_RETURN(
        Model emb_model,
        Model::CreateFromFile(
            *harness->env,
            FakeParallelModelPath("fake_parallel_embedder.tflite")));
    harness->embedder_model.emplace(std::move(emb_model));
    absl::StatusOr<std::unique_ptr<EmbeddingLookupManager>> emb =
        EmbeddingLookupManager::Create(*harness->env, &*harness->embedder_model,
                                       /*fully_supports_multi_modal=*/false);
    if (!emb.ok()) {
      return emb.status();
    }
    harness->embedder = *std::move(emb);
    return harness;
  }
};

struct BaseRunOutputs {
  std::vector<int> argmax_tokens;
  std::vector<float> activations;
};

absl::StatusOr<BaseRunOutputs> RunBasePass(CompiledModel& base_model,
                                           const FakeParallelFamily& family,
                                           LitertState& state,
                                           EmbeddingLookupManager& embedder,
                                           absl::string_view signature_key,
                                           int width, int start_pos,
                                           absl::Span<const int> tokens) {
  LITERT_ASSIGN_OR_RETURN(SimpleSignature sig,
                          base_model.FindSignature(signature_key));
  absl::StatusOr<LitertState::StateBuffers> sb =
      state.GetStateBuffers(base_model, signature_key);
  if (!sb.ok()) {
    return sb.status();
  }

  absl::flat_hash_map<absl::string_view, TensorBuffer> inputs;
  absl::flat_hash_map<absl::string_view, TensorBuffer> outputs;
  for (auto& [name, buf] : sb->input_buffers) {
    LITERT_ASSIGN_OR_RETURN(TensorBuffer dup, buf.Duplicate());
    inputs.insert_or_assign(name, std::move(dup));
  }
  for (auto& [name, buf] : sb->output_buffers) {
    LITERT_ASSIGN_OR_RETURN(TensorBuffer dup, buf.Duplicate());
    outputs.insert_or_assign(name, std::move(dup));
  }

  const bool is_prefill = absl::StartsWith(signature_key, "prefill");
  const BaseMasks masks = BuildBaseMasks(
      family, width, start_pos, static_cast<int>(tokens.size()), is_prefill);

  for (absl::string_view name : sig.InputNames()) {
    if (inputs.contains(name)) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(TensorBuffer buf,
                            base_model.CreateInputBuffer(signature_key, name));
    if (name == "embeddings") {
      absl::Status status =
          embedder.LookupPrefill(tokens, &buf, /*token_offset=*/0);
      if (!status.ok()) {
        return status;
      }
    } else if (name == "input_pos") {
      std::vector<int32_t> pos(static_cast<size_t>(width), 0);
      for (size_t i = 0; i < tokens.size(); ++i) {
        pos[i] = static_cast<int32_t>(start_pos + static_cast<int>(i));
      }
      LITERT_RETURN_IF_ERROR(buf.Write<int32_t>(absl::MakeConstSpan(pos)));
    } else if (name == "mask") {
      LITERT_RETURN_IF_ERROR(
          buf.Write<uint8_t>(absl::MakeConstSpan(masks.global)));
    } else if (name == "local_mask") {
      LITERT_RETURN_IF_ERROR(
          buf.Write<uint8_t>(absl::MakeConstSpan(masks.local)));
    }
    inputs.insert_or_assign(name, std::move(buf));
  }
  for (absl::string_view name : sig.OutputNames()) {
    if (outputs.contains(name)) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(TensorBuffer buf,
                            base_model.CreateOutputBuffer(signature_key, name));
    outputs.insert_or_assign(name, std::move(buf));
  }

  LITERT_RETURN_IF_ERROR(base_model.Run(signature_key, inputs, outputs));

  BaseRunOutputs result;
  if (auto it = outputs.find("logits"); it != outputs.end()) {
    LITERT_ASSIGN_OR_RETURN(std::vector<float> logits,
                            CopyFromTensorBuffer<float>(it->second));
    for (size_t i = 0; i < tokens.size(); ++i) {
      result.argmax_tokens.push_back(ArgmaxRow(absl::MakeConstSpan(
          logits.data() + i * family.vocab_size, family.vocab_size)));
    }
  }
  if (auto it = outputs.find("activations"); it != outputs.end()) {
    LITERT_ASSIGN_OR_RETURN(result.activations,
                            CopyFromTensorBuffer<float>(it->second));
  }
  return result;
}

struct DrafterInputs {
  std::vector<float> activations;
  int pending_token = 0;
  ReferenceParallelMtpMaskData masks;
};

struct DrafterOutputs {
  std::vector<int> drafted_tokens;
  std::vector<int> raw_base_argmax;
};

absl::StatusOr<DrafterOutputs> RunDrafterRound(
    CompiledModel& drafter_model, CompiledModel& base_model,
    const FakeParallelFamily& family, LitertState& state,
    EmbeddingLookupManager& embedder, const DrafterInputs& drafter_inputs,
    int num_drafts,
    std::optional<int> head_prev_token_override = std::nullopt) {
  LITERT_ASSIGN_OR_RETURN(SimpleSignature sig,
                          drafter_model.FindSignature("mtp_drafter"));
  absl::StatusOr<LitertState::StateBuffers> sb =
      state.GetStateBuffers(base_model, "decode");
  if (!sb.ok()) {
    return sb.status();
  }

  absl::flat_hash_map<absl::string_view, TensorBuffer> inputs;
  absl::flat_hash_map<absl::string_view, TensorBuffer> outputs;
  for (absl::string_view name : sig.InputNames()) {
    if (absl::StartsWith(name, "kv_cache_")) {
      LITERT_ASSIGN_OR_RETURN(TensorBuffer dup,
                              sb->input_buffers.at(name).Duplicate());
      inputs.insert_or_assign(name, std::move(dup));
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer buf, drafter_model.CreateInputBuffer("mtp_drafter", name));
    if (name == "activations") {
      LITERT_RETURN_IF_ERROR(
          buf.Write<float>(absl::MakeConstSpan(drafter_inputs.activations)));
    } else if (name == "embeddings") {
      absl::Status status = embedder.LookupPrefill(
          absl::MakeConstSpan(&drafter_inputs.pending_token, 1), &buf,
          /*token_offset=*/0);
      if (!status.ok()) {
        return status;
      }
    } else if (name == "input_pos") {
      LITERT_RETURN_IF_ERROR(buf.Write<int32_t>(
          absl::MakeConstSpan(drafter_inputs.masks.input_pos)));
    } else if (name == "mask") {
      LITERT_RETURN_IF_ERROR(
          buf.Write<uint8_t>(absl::MakeConstSpan(drafter_inputs.masks.mask)));
    } else if (name == "local_mask") {
      LITERT_RETURN_IF_ERROR(buf.Write<uint8_t>(
          absl::MakeConstSpan(drafter_inputs.masks.local_mask)));
    }
    inputs.insert_or_assign(name, std::move(buf));
  }
  for (absl::string_view name : sig.OutputNames()) {
    LITERT_ASSIGN_OR_RETURN(TensorBuffer buf, drafter_model.CreateOutputBuffer(
                                                  "mtp_drafter", name));
    outputs.insert_or_assign(name, std::move(buf));
  }

  LITERT_RETURN_IF_ERROR(drafter_model.Run("mtp_drafter", inputs, outputs));
  LITERT_ASSIGN_OR_RETURN(std::vector<float> logits,
                          CopyFromTensorBuffer<float>(outputs.at("logits")));

  DrafterOutputs result;
  if (!family.has_markov_head()) {
    for (int s = 0; s < num_drafts; ++s) {
      result.drafted_tokens.push_back(ArgmaxRow(absl::MakeConstSpan(
          logits.data() + static_cast<size_t>(s) * family.vocab_size,
          family.vocab_size)));
    }
    return result;
  }

  LITERT_ASSIGN_OR_RETURN(
      std::vector<float> base_logits,
      CopyFromTensorBuffer<float>(outputs.at("base_logits")));
  int prev = ArgmaxRow(absl::MakeConstSpan(logits.data(), family.vocab_size));
  result.drafted_tokens.push_back(prev);

  for (int s = 1; s < num_drafts; ++s) {
    absl::Span<const float> row(
        base_logits.data() + static_cast<size_t>(s - 1) * family.vocab_size,
        family.vocab_size);
    result.raw_base_argmax.push_back(ArgmaxRow(row));
    const TopKResult top_k = TopKRow(row, family.markov_top_k);
    const int32_t prev_for_head =
        static_cast<int32_t>(head_prev_token_override.value_or(prev));

    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer head_logits,
        drafter_model.CreateInputBuffer("markov_ar_head", "logits"));
    LITERT_RETURN_IF_ERROR(
        head_logits.Write<float>(absl::MakeConstSpan(top_k.values)));
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer head_prev,
        drafter_model.CreateInputBuffer("markov_ar_head", "prev_token"));
    LITERT_RETURN_IF_ERROR(
        head_prev.Write<int32_t>(absl::MakeConstSpan(&prev_for_head, 1)));
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer head_ids,
        drafter_model.CreateInputBuffer("markov_ar_head", "topk_indices"));
    LITERT_RETURN_IF_ERROR(
        head_ids.Write<int32_t>(absl::MakeConstSpan(top_k.ids)));
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer refined_buf,
        drafter_model.CreateOutputBuffer("markov_ar_head", "refined_logits"));

    absl::flat_hash_map<absl::string_view, TensorBuffer> head_in;
    head_in.emplace("logits", std::move(head_logits));
    head_in.emplace("prev_token", std::move(head_prev));
    head_in.emplace("topk_indices", std::move(head_ids));
    absl::flat_hash_map<absl::string_view, TensorBuffer> head_out;
    head_out.emplace("refined_logits", std::move(refined_buf));

    LITERT_RETURN_IF_ERROR(
        drafter_model.Run("markov_ar_head", head_in, head_out));
    LITERT_ASSIGN_OR_RETURN(
        std::vector<float> refined,
        CopyFromTensorBuffer<float>(head_out.at("refined_logits")));
    prev = top_k.ids[ArgmaxRow(refined)];
    result.drafted_tokens.push_back(prev);
  }
  return result;
}

TEST(FakeParallelModelsTest, BaseAndEmbedderFixturesMatchContract) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));

  LITERT_ASSERT_OK_AND_ASSIGN(
      Model emb,
      Model::CreateFromFile(
          env, FakeParallelModelPath("fake_parallel_embedder.tflite")));
  LITERT_ASSERT_OK_AND_ASSIGN(auto emb_keys, emb.GetSignatureKeys());
  EXPECT_THAT(emb_keys, ElementsAre("embedder"));
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature emb_sig,
                              emb.FindSignature("embedder"));
  LITERT_ASSERT_OK_AND_ASSIGN(auto emb_out,
                              emb_sig.OutputTensorType("embeddings"));
  EXPECT_THAT(DimsOf(emb_out), ElementsAre(1, 1, 4));

  for (absl::string_view file : {"fake_parallel_base.tflite",
                                 "fake_parallel_base_clamped_ring.tflite"}) {
    SCOPED_TRACE(std::string(file));
    LITERT_ASSERT_OK_AND_ASSIGN(
        Model base, Model::CreateFromFile(env, FakeParallelModelPath(file)));
    LITERT_ASSERT_OK_AND_ASSIGN(auto keys, base.GetSignatureKeys());
    EXPECT_THAT(keys, UnorderedElementsAre("prefill_8", "decode", "verify"));
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature prefill,
                                base.FindSignature("prefill_8"));
    EXPECT_THAT(prefill.OutputNames(),
                UnorderedElementsAre("kv_cache_k_0", "kv_cache_v_0",
                                     "kv_cache_k_1", "kv_cache_v_1"));
    LITERT_ASSERT_OK_AND_ASSIGN(auto pre_lm,
                                prefill.InputTensorType("local_mask"));
    EXPECT_THAT(DimsOf(pre_lm), ElementsAre(1, 1, 8, 24));
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature verify,
                                base.FindSignature("verify"));
    EXPECT_THAT(verify.OutputNames(), Contains("logits"));
    EXPECT_THAT(verify.OutputNames(), Contains("activations"));
    LITERT_ASSERT_OK_AND_ASSIGN(auto ver_lm,
                                verify.InputTensorType("local_mask"));
    EXPECT_THAT(DimsOf(ver_lm), ElementsAre(1, 1, 5, 16));
  }

  LITERT_ASSERT_OK_AND_ASSIGN(
      Model base_g,
      Model::CreateFromFile(
          env, FakeParallelModelPath("fake_parallel_base_global.tflite")));
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature dec_g,
                              base_g.FindSignature("decode"));
  EXPECT_THAT(dec_g.InputNames(), Not(Contains("local_mask")));
  EXPECT_THAT(dec_g.OutputNames(),
              UnorderedElementsAre("logits", "activations", "kv_cache_k_0",
                                   "kv_cache_v_0"));
}

TEST(FakeParallelModelsTest, DrafterFixturesMatchSignatureAndOrderContract) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));

  for (absl::string_view file :
       {"fake_parallel_drafter_markov.tflite",
        "fake_parallel_drafter_markov_partial.tflite"}) {
    SCOPED_TRACE(std::string(file));
    LITERT_ASSERT_OK_AND_ASSIGN(
        Model model, Model::CreateFromFile(env, FakeParallelModelPath(file)));
    LITERT_ASSERT_OK_AND_ASSIGN(std::vector<SimpleSignature> sigs,
                                model.GetSignatures());
    ASSERT_EQ(sigs.size(), 2);
    // Signature index 0 MUST be markov_ar_head, index 1 MUST be mtp_drafter.
    EXPECT_EQ(sigs[0].Key(), "markov_ar_head");
    EXPECT_EQ(sigs[1].Key(), "mtp_drafter");
    EXPECT_THAT(sigs[0].InputNames(),
                UnorderedElementsAre("logits", "prev_token", "topk_indices"));
    EXPECT_THAT(sigs[0].OutputNames(), ElementsAre("refined_logits"));
    LITERT_ASSERT_OK_AND_ASSIGN(auto head_logits,
                                sigs[0].InputTensorType("logits"));
    EXPECT_THAT(DimsOf(head_logits), ElementsAre(1, 4));
    EXPECT_EQ(head_logits.ElementType(), ElementType::Float32);

    LITERT_ASSERT_OK_AND_ASSIGN(auto pos_type,
                                sigs[1].InputTensorType("input_pos"));
    EXPECT_THAT(DimsOf(pos_type), ElementsAre(6));
    EXPECT_EQ(pos_type.ElementType(), ElementType::Int32);
    LITERT_ASSERT_OK_AND_ASSIGN(auto mask_type,
                                sigs[1].InputTensorType("mask"));
    EXPECT_THAT(DimsOf(mask_type), ElementsAre(1, 1, 6, 70));
    EXPECT_EQ(mask_type.ElementType(), ElementType::Bool);
    LITERT_ASSERT_OK_AND_ASSIGN(auto local_type,
                                sigs[1].InputTensorType("local_mask"));
    EXPECT_THAT(DimsOf(local_type), ElementsAre(1, 1, 6, 22));
    EXPECT_THAT(sigs[1].OutputNames(),
                UnorderedElementsAre("logits", "base_logits"));
  }

  LITERT_ASSERT_OK_AND_ASSIGN(
      Model plain,
      Model::CreateFromFile(
          env, FakeParallelModelPath("fake_parallel_drafter_plain.tflite")));
  LITERT_ASSERT_OK_AND_ASSIGN(auto plain_keys, plain.GetSignatureKeys());
  EXPECT_THAT(plain_keys, ElementsAre("mtp_drafter"));
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature plain_sig,
                              plain.FindSignature("mtp_drafter"));
  EXPECT_THAT(plain_sig.InputNames(), Not(Contains("local_mask")));
  EXPECT_THAT(plain_sig.OutputNames(), ElementsAre("logits"));

  LITERT_ASSERT_OK_AND_ASSIGN(
      Model headless,
      Model::CreateFromFile(
          env, FakeParallelModelPath("fake_parallel_drafter_headless.tflite")));
  LITERT_ASSERT_OK_AND_ASSIGN(auto headless_keys, headless.GetSignatureKeys());
  EXPECT_THAT(headless_keys, ElementsAre("mtp_drafter"));
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature hl_sig,
                              headless.FindSignature("mtp_drafter"));
  EXPECT_THAT(hl_sig.OutputNames(),
              UnorderedElementsAre("logits", "base_logits"));

  LITERT_ASSERT_OK_AND_ASSIGN(
      Model seq_named,
      Model::CreateFromFile(
          env,
          FakeParallelModelPath("fake_sequential_named_mtp_drafter.tflite")));
  LITERT_ASSERT_OK_AND_ASSIGN(auto seq_keys, seq_named.GetSignatureKeys());
  EXPECT_THAT(seq_keys, ElementsAre("mtp_drafter"));
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleSignature seq_sig,
                              seq_named.FindSignature("mtp_drafter"));
  EXPECT_THAT(seq_sig.InputNames(), Not(Contains("embeddings")));
  EXPECT_THAT(seq_sig.OutputNames(), Contains("projected_activations"));
  LITERT_ASSERT_OK_AND_ASSIGN(auto seq_pos,
                              seq_sig.InputTensorType("input_pos"));
  EXPECT_THAT(DimsOf(seq_pos), ElementsAre(1));
}

TEST(FakeParallelModelsTest, FamilyLDecodePrefillAndVerifyAgreeAcrossWraps) {
  ASSERT_OK_AND_ASSIGN(auto h_ptr, FakeParallelEnv::Create());
  FakeParallelEnv& h = *h_ptr;
  const proto::ExecutorMetadata metadata =
      FakeParallelExecutorMetadata(kFakeParallelFamilyL);
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel base,
      CompiledModel::Create(*h.env,
                            FakeParallelModelPath("fake_parallel_base.tflite"),
                            HwAccelerators::kCpu));

  const std::vector<int> prompt = {3, 1, 4, 1, 5};
  const std::vector<int> seq =
      FakeParallelContinuation(kFakeParallelFamilyL, prompt, 32);

  ASSERT_OK_AND_ASSIGN(
      auto decode_state,
      LitertState::Create(*h.env, base, "prefill_8", &metadata,
                          LitertState::AllocationPolicy::kInplace,
                          /*batch_size=*/1));
  std::vector<std::vector<float>> decode_acts;
  for (int p = 0; p < 34; ++p) {
    ASSERT_OK_AND_ASSIGN(
        BaseRunOutputs out,
        RunBasePass(base, kFakeParallelFamilyL, *decode_state, *h.embedder,
                    "decode", /*width=*/1, p, absl::MakeConstSpan(&seq[p], 1)));
    const int expected = FakeParallelNextToken(
        kFakeParallelFamilyL, absl::MakeConstSpan(seq.data(), p + 1));
    EXPECT_THAT(out.argmax_tokens, ElementsAre(expected)) << "at pos " << p;
    decode_acts.push_back(std::move(out.activations));
  }

  ASSERT_OK_AND_ASSIGN(
      auto spec_state,
      LitertState::Create(*h.env, base, "prefill_8", &metadata,
                          LitertState::AllocationPolicy::kInplace,
                          /*batch_size=*/1));
  ASSERT_OK(RunBasePass(base, kFakeParallelFamilyL, *spec_state, *h.embedder,
                        "prefill_8", /*width=*/8, /*start_pos=*/0,
                        absl::MakeConstSpan(seq.data(), 5))
                .status());
  // Padded verify (3 valid rows out of 5) writes garbage to rows 3..4.
  ASSERT_OK_AND_ASSIGN(
      BaseRunOutputs pad_ver,
      RunBasePass(base, kFakeParallelFamilyL, *spec_state, *h.embedder,
                  "verify", /*width=*/5, /*start_pos=*/5,
                  absl::MakeConstSpan(seq.data() + 5, 3)));
  for (int t = 0; t < 3; ++t) {
    EXPECT_EQ(pad_ver.argmax_tokens[t], seq[5 + t + 1]);
    absl::Span<const float> row(pad_ver.activations.data() + t * 4, 4);
    EXPECT_THAT(row, Pointwise(FloatNear(1e-5f), decode_acts[5 + t]));
  }
  // Subsequent prefill overwrites positions 8..13; verify at 14 wraps the ring.
  ASSERT_OK(RunBasePass(base, kFakeParallelFamilyL, *spec_state, *h.embedder,
                        "prefill_8", /*width=*/8, /*start_pos=*/8,
                        absl::MakeConstSpan(seq.data() + 8, 6))
                .status());
  ASSERT_OK_AND_ASSIGN(
      BaseRunOutputs wrap_ver,
      RunBasePass(base, kFakeParallelFamilyL, *spec_state, *h.embedder,
                  "verify", /*width=*/5, /*start_pos=*/14,
                  absl::MakeConstSpan(seq.data() + 14, 5)));
  for (int t = 0; t < 5; ++t) {
    EXPECT_EQ(wrap_ver.argmax_tokens[t], seq[14 + t + 1]);
    absl::Span<const float> row(wrap_ver.activations.data() + t * 4, 4);
    EXPECT_THAT(row, Pointwise(FloatNear(1e-5f), decode_acts[14 + t]));
  }
}

TEST(FakeParallelModelsTest, ClampedRingBaseDivergesOnlyWhenVerifyWraps) {
  ASSERT_OK_AND_ASSIGN(auto h_ptr, FakeParallelEnv::Create());
  FakeParallelEnv& h = *h_ptr;
  const proto::ExecutorMetadata metadata =
      FakeParallelExecutorMetadata(kFakeParallelFamilyL);
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel clamped,
      CompiledModel::Create(
          *h.env,
          FakeParallelModelPath("fake_parallel_base_clamped_ring.tflite"),
          HwAccelerators::kCpu));

  const std::vector<int> seq =
      FakeParallelContinuation(kFakeParallelFamilyL, {3, 1, 4, 1, 5}, 20);
  ASSERT_OK_AND_ASSIGN(
      auto state, LitertState::Create(*h.env, clamped, "prefill_8", &metadata,
                                      LitertState::AllocationPolicy::kInplace,
                                      /*batch_size=*/1));
  ASSERT_OK(RunBasePass(clamped, kFakeParallelFamilyL, *state, *h.embedder,
                        "prefill_8", /*width=*/8, /*start_pos=*/0,
                        absl::MakeConstSpan(seq.data(), 8))
                .status());
  ASSERT_OK(RunBasePass(clamped, kFakeParallelFamilyL, *state, *h.embedder,
                        "prefill_8", /*width=*/8, /*start_pos=*/8,
                        absl::MakeConstSpan(seq.data() + 8, 6))
                .status());

  ASSERT_OK_AND_ASSIGN(
      BaseRunOutputs wrap_ver,
      RunBasePass(clamped, kFakeParallelFamilyL, *state, *h.embedder, "verify",
                  /*width=*/5, /*start_pos=*/14,
                  absl::MakeConstSpan(seq.data() + 14, 5)));
  std::vector<int> expected(seq.begin() + 15, seq.begin() + 20);
  EXPECT_THAT(wrap_ver.argmax_tokens, Ne(expected));

  // Single-row decode across the same wrap stays exact.
  ASSERT_OK_AND_ASSIGN(
      auto dec_state,
      LitertState::Create(*h.env, clamped, "prefill_8", &metadata,
                          LitertState::AllocationPolicy::kInplace,
                          /*batch_size=*/1));
  for (int p = 0; p < 19; ++p) {
    ASSERT_OK_AND_ASSIGN(
        BaseRunOutputs dec,
        RunBasePass(clamped, kFakeParallelFamilyL, *dec_state, *h.embedder,
                    "decode", /*width=*/1, p, absl::MakeConstSpan(&seq[p], 1)));
    const int exp = FakeParallelNextToken(
        kFakeParallelFamilyL, absl::MakeConstSpan(seq.data(), p + 1));
    EXPECT_THAT(dec.argmax_tokens, ElementsAre(exp)) << "at pos " << p;
  }
}

TEST(FakeParallelModelsTest, FamilyGDecodePrefillAndPaddedVerifyAgree) {
  ASSERT_OK_AND_ASSIGN(auto h_ptr, FakeParallelEnv::Create());
  FakeParallelEnv& h = *h_ptr;
  const proto::ExecutorMetadata metadata =
      FakeParallelExecutorMetadata(kFakeParallelFamilyG);
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel base,
      CompiledModel::Create(
          *h.env, FakeParallelModelPath("fake_parallel_base_global.tflite"),
          HwAccelerators::kCpu));
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel drafter,
      CompiledModel::Create(
          *h.env, FakeParallelModelPath("fake_parallel_drafter_plain.tflite"),
          HwAccelerators::kCpu));

  const std::vector<int> seq =
      FakeParallelContinuation(kFakeParallelFamilyG, {2, 5, 1, 7, 3}, 16);
  // Sequential decode matches reference continuation.
  ASSERT_OK_AND_ASSIGN(
      auto decode_state,
      LitertState::Create(*h.env, base, "prefill_8", &metadata,
                          LitertState::AllocationPolicy::kInplace,
                          /*batch_size=*/1));
  for (int p = 0; p < 10; ++p) {
    ASSERT_OK_AND_ASSIGN(
        BaseRunOutputs dec,
        RunBasePass(base, kFakeParallelFamilyG, *decode_state, *h.embedder,
                    "decode", /*width=*/1, p, absl::MakeConstSpan(&seq[p], 1)));
    const int expected = FakeParallelNextToken(
        kFakeParallelFamilyG, absl::MakeConstSpan(seq.data(), p + 1));
    EXPECT_THAT(dec.argmax_tokens, ElementsAre(expected)) << "at pos " << p;
  }

  ASSERT_OK_AND_ASSIGN(
      auto state, LitertState::Create(*h.env, base, "prefill_8", &metadata,
                                      LitertState::AllocationPolicy::kInplace,
                                      /*batch_size=*/1));
  ASSERT_OK(RunBasePass(base, kFakeParallelFamilyG, *state, *h.embedder,
                        "prefill_8", /*width=*/8, /*start_pos=*/0,
                        absl::MakeConstSpan(seq.data(), 5))
                .status());
  // 4 valid rows out of 5 -> row 4 writes garbage into global slot 9.
  ASSERT_OK_AND_ASSIGN(
      BaseRunOutputs ver,
      RunBasePass(base, kFakeParallelFamilyG, *state, *h.embedder, "verify",
                  /*width=*/5, /*start_pos=*/5,
                  absl::MakeConstSpan(seq.data() + 5, 4)));
  EXPECT_THAT(ver.argmax_tokens, ElementsAre(seq[6], seq[7], seq[8], seq[9]));

  // Plain drafter at p=9 masks out slot 9 garbage and matches continuation.
  DrafterInputs inputs;
  inputs.activations.assign(ver.activations.begin() + 3 * 4,
                            ver.activations.begin() + 4 * 4);
  inputs.pending_token = seq[9];
  inputs.masks = ReferenceParallelMtpMasks(kFakeParallelFamilyG.geometry(),
                                           ParallelMtpMaskConvention{},
                                           /*position=*/9, /*num_drafts=*/3);
  ASSERT_OK_AND_ASSIGN(
      DrafterOutputs drafted,
      RunDrafterRound(drafter, base, kFakeParallelFamilyG, *state, *h.embedder,
                      inputs, /*num_drafts=*/3));
  EXPECT_THAT(drafted.drafted_tokens, ElementsAre(seq[10], seq[11], seq[12]));
}

TEST(FakeParallelModelsTest,
     ExactAndPartialMarkovDraftersMatchContractAcrossRingWraps) {
  ASSERT_OK_AND_ASSIGN(auto h_ptr, FakeParallelEnv::Create());
  FakeParallelEnv& h = *h_ptr;
  const proto::ExecutorMetadata metadata =
      FakeParallelExecutorMetadata(kFakeParallelFamilyL);
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel base,
      CompiledModel::Create(*h.env,
                            FakeParallelModelPath("fake_parallel_base.tflite"),
                            HwAccelerators::kCpu));
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel exact,
      CompiledModel::Create(
          *h.env, FakeParallelModelPath("fake_parallel_drafter_markov.tflite"),
          HwAccelerators::kCpu));
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel partial,
      CompiledModel::Create(
          *h.env,
          FakeParallelModelPath("fake_parallel_drafter_markov_partial.tflite"),
          HwAccelerators::kCpu));

  const std::vector<int> prompt = {3, 1, 4, 1, 5};
  const std::vector<int> seq =
      FakeParallelContinuation(kFakeParallelFamilyL, prompt, 36);
  ASSERT_OK_AND_ASSIGN(
      auto state, LitertState::Create(*h.env, base, "prefill_8", &metadata,
                                      LitertState::AllocationPolicy::kInplace,
                                      /*batch_size=*/1));
  for (int p = 0; p < 4; ++p) {
    ASSERT_OK(RunBasePass(base, kFakeParallelFamilyL, *state, *h.embedder,
                          "decode", /*width=*/1, p,
                          absl::MakeConstSpan(&seq[p], 1))
                  .status());
  }

  bool saw_raw_base_decoy = false;
  bool saw_partial_miss = false;
  constexpr int kGamma = 4;
  for (int p = 5; p < 34; ++p) {
    ASSERT_OK_AND_ASSIGN(
        BaseRunOutputs dec,
        RunBasePass(base, kFakeParallelFamilyL, *state, *h.embedder, "decode",
                    /*width=*/1, p - 1, absl::MakeConstSpan(&seq[p - 1], 1)));
    DrafterInputs inputs;
    inputs.activations = dec.activations;
    inputs.pending_token = seq[p];
    inputs.masks =
        ReferenceParallelMtpMasks(kFakeParallelFamilyL.geometry(),
                                  ParallelMtpMaskConvention{}, p, kGamma);

    ASSERT_OK_AND_ASSIGN(DrafterOutputs out,
                         RunDrafterRound(exact, base, kFakeParallelFamilyL,
                                         *state, *h.embedder, inputs, kGamma));
    std::vector<int> expected(seq.begin() + p + 1,
                              seq.begin() + p + 1 + kGamma);
    EXPECT_THAT(out.drafted_tokens, ElementsAreArray(expected))
        << "at pos " << p;
    for (int s = 1; s < kGamma; ++s) {
      if (out.raw_base_argmax[s - 1] != seq[p + s + 1]) {
        saw_raw_base_decoy = true;
      }
    }

    ASSERT_OK_AND_ASSIGN(DrafterOutputs part_out,
                         RunDrafterRound(partial, base, kFakeParallelFamilyL,
                                         *state, *h.embedder, inputs, kGamma));
    const int exp_p0 =
        (seq[p + 1] + (p % 5 == 3 ? 1 : 0)) % kFakeParallelFamilyL.vocab_size;
    EXPECT_EQ(part_out.drafted_tokens[0], exp_p0) << "at pos " << p;
    if (p % 5 == 3) {
      saw_partial_miss = true;
    }
  }
  EXPECT_TRUE(saw_raw_base_decoy);
  EXPECT_TRUE(saw_partial_miss);
}

struct PostWrapBaseline {
  std::unique_ptr<FakeParallelEnv> env;
  CompiledModel base;
  CompiledModel exact;
  std::unique_ptr<LitertState> state;
  std::vector<float> last_activations;
  int pending_token = 0;
  std::vector<int> expected_drafts;

  DrafterInputs MakeInputs(const ParallelMtpMaskConvention& convention) const {
    return DrafterInputs{
        .activations = last_activations,
        .pending_token = pending_token,
        .masks = ReferenceParallelMtpMasks(kFakeParallelFamilyL.geometry(),
                                           convention, /*position=*/18,
                                           /*num_drafts=*/4),
    };
  }
};

absl::StatusOr<PostWrapBaseline> BuildPostWrapBaseline() {
  constexpr int kPos = 18;
  constexpr int kGamma = 4;
  absl::StatusOr<std::unique_ptr<FakeParallelEnv>> harness =
      FakeParallelEnv::Create();
  if (!harness.ok()) {
    return harness.status();
  }
  const proto::ExecutorMetadata metadata =
      FakeParallelExecutorMetadata(kFakeParallelFamilyL);
  LITERT_ASSIGN_OR_RETURN(
      CompiledModel base,
      CompiledModel::Create(*(*harness)->env,
                            FakeParallelModelPath("fake_parallel_base.tflite"),
                            HwAccelerators::kCpu));
  LITERT_ASSIGN_OR_RETURN(
      CompiledModel exact,
      CompiledModel::Create(
          *(*harness)->env,
          FakeParallelModelPath("fake_parallel_drafter_markov.tflite"),
          HwAccelerators::kCpu));
  absl::StatusOr<std::unique_ptr<LitertState>> state =
      LitertState::Create(*(*harness)->env, base, "prefill_8", &metadata,
                          LitertState::AllocationPolicy::kInplace,
                          /*batch_size=*/1);
  if (!state.ok()) {
    return state.status();
  }

  // All non-zero tokens so every single mask/input perturbation changes output.
  const std::vector<int> prefix = {3, 1, 4, 1, 5, 9, 2, 6, 5,
                                   3, 5, 8, 9, 7, 9, 3, 2, 3};
  const std::vector<int> seq =
      FakeParallelContinuation(kFakeParallelFamilyL, prefix, kGamma + 1);
  for (int p = 0; p < kPos; ++p) {
    absl::StatusOr<BaseRunOutputs> dec =
        RunBasePass(base, kFakeParallelFamilyL, **state, *(*harness)->embedder,
                    "decode", /*width=*/1, p, absl::MakeConstSpan(&seq[p], 1));
    if (!dec.ok()) {
      return dec.status();
    }
  }
  // Padded 1-row verify at kPos - 1 seeds non-zero garbage into future slots.
  absl::StatusOr<BaseRunOutputs> ver = RunBasePass(
      base, kFakeParallelFamilyL, **state, *(*harness)->embedder, "verify",
      /*width=*/5, /*start_pos=*/kPos - 1,
      absl::MakeConstSpan(&seq[kPos - 1], 1));
  if (!ver.ok()) {
    return ver.status();
  }

  return PostWrapBaseline{
      .env = *std::move(harness),
      .base = std::move(base),
      .exact = std::move(exact),
      .state = *std::move(state),
      .last_activations = std::vector<float>(ver->activations.begin(),
                                             ver->activations.begin() + 4),
      .pending_token = seq[kPos],
      .expected_drafts = std::vector<int>(seq.begin() + kPos + 1,
                                          seq.begin() + kPos + 1 + kGamma),
  };
}

TEST(FakeParallelModelsTest, ConventionDeviationsBreakExactDrafter) {
  ASSERT_OK_AND_ASSIGN(PostWrapBaseline b, BuildPostWrapBaseline());
  constexpr int kGamma = 4;

  ASSERT_OK_AND_ASSIGN(
      DrafterOutputs baseline,
      RunDrafterRound(b.exact, b.base, kFakeParallelFamilyL, *b.state,
                      *b.env->embedder,
                      b.MakeInputs(ParallelMtpMaskConvention{}), kGamma));
  ASSERT_THAT(baseline.drafted_tokens, ElementsAreArray(b.expected_drafts));

  struct Case {
    absl::string_view label;
    ParallelMtpMaskConvention convention;
  };
  const std::vector<Case> deviations = {
      {"position_offset=-1", {.position_offset = -1}},
      {"position_offset=+1", {.position_offset = 1}},
      {"draft=causal",
       {.draft_visibility =
            ParallelMtpMaskConvention::DraftVisibility::kCausal}},
      {"draft=self",
       {.draft_visibility =
            ParallelMtpMaskConvention::DraftVisibility::kSelfOnly}},
      {"window=query",
       {.local_window =
            ParallelMtpMaskConvention::LocalWindow::kQueryRelative}},
  };
  for (const Case& c : deviations) {
    SCOPED_TRACE(std::string(c.label));
    ASSERT_OK_AND_ASSIGN(
        DrafterOutputs out,
        RunDrafterRound(b.exact, b.base, kFakeParallelFamilyL, *b.state,
                        *b.env->embedder, b.MakeInputs(c.convention), kGamma));
    EXPECT_THAT(out.drafted_tokens, Ne(b.expected_drafts));
  }
}

TEST(FakeParallelModelsTest, MaskAndInputDeviationsBreakExactDrafter) {
  ASSERT_OK_AND_ASSIGN(PostWrapBaseline b, BuildPostWrapBaseline());
  constexpr int kPos = 18;
  constexpr int kGamma = 4;

  auto run = [&](const DrafterInputs& in,
                 std::optional<int> head_prev = std::nullopt) {
    return RunDrafterRound(b.exact, b.base, kFakeParallelFamilyL, *b.state,
                           *b.env->embedder, in, kGamma, head_prev);
  };

  // Missing valid global context column (row 0 and row 1).
  for (int row : {0, 1}) {
    DrafterInputs drop_global = b.MakeInputs(ParallelMtpMaskConvention{});
    const size_t stride = static_cast<size_t>(
        kFakeParallelFamilyL.global_context + kFakeParallelFamilyL.slot_size);
    drop_global.masks.mask[static_cast<size_t>(row) * stride] = 0;
    ASSERT_OK_AND_ASSIGN(DrafterOutputs drop_global_out, run(drop_global));
    EXPECT_THAT(drop_global_out.drafted_tokens, Ne(b.expected_drafts))
        << "global row " << row;
  }

  // Unmasked future garbage slot kPos in global mask.
  DrafterInputs leak_garbage = b.MakeInputs(ParallelMtpMaskConvention{});
  leak_garbage.masks.mask[kPos] = 1;
  ASSERT_OK_AND_ASSIGN(DrafterOutputs leak_garbage_out, run(leak_garbage));
  EXPECT_THAT(leak_garbage_out.drafted_tokens, Ne(b.expected_drafts));

  // Missing valid local context slot (row 0 and row 1).
  for (int row : {0, 1}) {
    DrafterInputs drop_local = b.MakeInputs(ParallelMtpMaskConvention{});
    const size_t stride = static_cast<size_t>(kFakeParallelFamilyL.local_ring +
                                              kFakeParallelFamilyL.slot_size);
    const size_t slot =
        static_cast<size_t>((kPos - 1) % kFakeParallelFamilyL.local_ring);
    drop_local.masks.local_mask[static_cast<size_t>(row) * stride + slot] = 0;
    ASSERT_OK_AND_ASSIGN(DrafterOutputs drop_local_out, run(drop_local));
    EXPECT_THAT(drop_local_out.drafted_tokens, Ne(b.expected_drafts))
        << "local row " << row;
  }

  // Missing active draft bit in local mask (breaks bidirectional contract).
  DrafterInputs drop_local_draft = b.MakeInputs(ParallelMtpMaskConvention{});
  drop_local_draft.masks.local_mask[kFakeParallelFamilyL.local_ring + 1] = 0;
  ASSERT_OK_AND_ASSIGN(DrafterOutputs drop_ld_out, run(drop_local_draft));
  EXPECT_THAT(drop_ld_out.drafted_tokens, Ne(b.expected_drafts));

  // Perturbed activation hG (index 0) and hpos (index 2).
  for (int idx : {0, 2}) {
    DrafterInputs bad_act = b.MakeInputs(ParallelMtpMaskConvention{});
    bad_act.activations[idx] += 1.0f;
    ASSERT_OK_AND_ASSIGN(DrafterOutputs bad_act_out, run(bad_act));
    EXPECT_THAT(bad_act_out.drafted_tokens, Ne(b.expected_drafts))
        << "activation index " << idx;
  }

  // Wrong pending token embedding.
  DrafterInputs bad_tok = b.MakeInputs(ParallelMtpMaskConvention{});
  bad_tok.pending_token =
      (bad_tok.pending_token + 1) % kFakeParallelFamilyL.vocab_size;
  ASSERT_OK_AND_ASSIGN(DrafterOutputs bad_tok_out, run(bad_tok));
  EXPECT_THAT(bad_tok_out.drafted_tokens, Ne(b.expected_drafts));

  // Wrong prev_token passed to markov_ar_head (decoy not suppressed).
  const int wrong_prev =
      (b.expected_drafts[0] + 1) % kFakeParallelFamilyL.vocab_size;
  ASSERT_OK_AND_ASSIGN(
      DrafterOutputs bad_head_out,
      run(b.MakeInputs(ParallelMtpMaskConvention{}), wrong_prev));
  EXPECT_THAT(bad_head_out.drafted_tokens, Ne(b.expected_drafts));
}

TEST(FakeParallelModelsTest, ModelResourcesLoadsBundlesAndMetadata) {
  ASSERT_OK_AND_ASSIGN(
      auto family_l,
      FakeParallelModelResources::Create(FakeParallelModelBundleForFamily(
          kFakeParallelFamilyL, "fake_parallel_drafter_markov.tflite")));
  EXPECT_TRUE(
      family_l->HasTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  EXPECT_TRUE(family_l->HasTFLiteModel(proto::LlmMetadata::TF_LITE_EMBEDDER));
  EXPECT_TRUE(
      family_l->HasTFLiteModel(proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
  ASSERT_OK_AND_ASSIGN(
      absl::string_view drafter_buf,
      family_l->GetTFLiteModelBuffer(proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
  EXPECT_FALSE(drafter_buf.empty());
  ASSERT_OK_AND_ASSIGN(const proto::ExecutorMetadata* meta_l,
                       family_l->GetExecutorMetadata());
  EXPECT_EQ(meta_l->llm_executor_metadata().state_buffers_size(), 4);
  EXPECT_EQ(meta_l->llm_executor_metadata()
                .attention_mask_settings()
                .sliding_window_size(),
            kFakeParallelFamilyL.sliding_window);

  ASSERT_OK_AND_ASSIGN(
      auto family_g,
      FakeParallelModelResources::Create(FakeParallelModelBundleForFamily(
          kFakeParallelFamilyG, "fake_parallel_drafter_plain.tflite")));
  ASSERT_OK_AND_ASSIGN(const proto::ExecutorMetadata* meta_g,
                       family_g->GetExecutorMetadata());
  EXPECT_EQ(meta_g->llm_executor_metadata().state_buffers_size(), 2);
  EXPECT_FALSE(meta_g->llm_executor_metadata()
                   .attention_mask_settings()
                   .has_sliding_window_size());
}

TEST(FakeParallelModelsTest, ReferenceMasksMatchDefaultGoldenAndFillInputs) {
  const ParallelMtpGeometry geom{
      .slot_size = 4,
      .global_context = 12,
      .local_ring = 8,
      .sliding_window = 3,
  };
  using Vis = ParallelMtpMaskConvention::DraftVisibility;
  using Win = ParallelMtpMaskConvention::LocalWindow;
  using Unused = ParallelMtpMaskConvention::UnusedSlots;

  // Verify default-constructed convention is bidirectional + anchor + masked.
  const ParallelMtpMaskConvention default_conv{};
  EXPECT_EQ(default_conv.draft_visibility, Vis::kBidirectional);
  EXPECT_EQ(default_conv.local_window, Win::kAnchorRelative);
  EXPECT_EQ(default_conv.position_offset, 0);
  EXPECT_EQ(default_conv.unused_slots, Unused::kMasked);

  const ReferenceParallelMtpMaskData golden =
      ReferenceParallelMtpMasks(geom, default_conv, /*position=*/10,
                                /*num_drafts=*/3);
  EXPECT_THAT(golden.input_pos, ElementsAre(10, 11, 12, 0));
  EXPECT_THAT(golden.local_mask,
              ElementsAre(1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0,
                          0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0,
                          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));

  for (Vis vis : {Vis::kCausal, Vis::kBidirectional, Vis::kSelfOnly}) {
    for (Win win : {Win::kQueryRelative, Win::kAnchorRelative}) {
      for (int offset : {-1, 0, 1}) {
        for (Unused unused : {Unused::kMasked, Unused::kFilled}) {
          const ParallelMtpMaskConvention conv{
              .draft_visibility = vis,
              .local_window = win,
              .position_offset = offset,
              .unused_slots = unused,
          };
          for (int p : {1, 7, 8, 10, 12}) {
            for (int gamma : {1, 3, 4}) {
              const ReferenceParallelMtpMaskData ref =
                  ReferenceParallelMtpMasks(geom, conv, p, gamma);
              std::vector<int32_t> pos(geom.slot_size, -99);
              auto mask = std::make_unique<bool[]>(ref.mask.size());
              auto local = std::make_unique<bool[]>(ref.local_mask.size());
              ASSERT_OK(FillParallelMtpInputs(
                  geom, conv, p, gamma, absl::MakeSpan(pos),
                  absl::MakeSpan(mask.get(), ref.mask.size()),
                  absl::MakeSpan(local.get(), ref.local_mask.size())));
              EXPECT_EQ(pos, ref.input_pos) << "p=" << p << " gamma=" << gamma;
              for (size_t i = 0; i < ref.mask.size(); ++i) {
                EXPECT_EQ(mask[i], ref.mask[i] != 0)
                    << "mask idx " << i << " p=" << p << " gamma=" << gamma;
              }
              for (size_t i = 0; i < ref.local_mask.size(); ++i) {
                EXPECT_EQ(local[i], ref.local_mask[i] != 0)
                    << "local idx " << i << " p=" << p << " gamma=" << gamma;
              }
            }
          }
        }
      }
    }
  }
}

}  // namespace
}  // namespace litert::lm::nvidia
