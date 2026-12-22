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

#include "runtime/executor/nvidia/stateful_mtp/rolling_state_verifier.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/random_state.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::FieldsAre;
using ::testing::HasSubstr;
using ::testing::Ne;

class CountingCopier : public TensorBufferCopier {
 public:
  CountingCopier() : inner_(CreateHostTensorBufferCopier()) {}

  absl::Status Copy(absl::Span<const TensorBufferRegionCopy> copies) override {
    ++copy_calls_;
    total_entries_ += copies.size();
    return inner_->Copy(copies);
  }
  bool stays_on_device() const override { return inner_->stays_on_device(); }
  int copy_calls() const { return copy_calls_; }
  size_t total_entries() const { return total_entries_; }
  void ResetCounts() {
    copy_calls_ = 0;
    total_entries_ = 0;
  }

 private:
  std::unique_ptr<TensorBufferCopier> inner_;
  int copy_calls_ = 0;
  size_t total_entries_ = 0;
};

struct VerifierHarness {
  std::optional<Environment> env;
  std::unique_ptr<FakeStatefulModelResources> resources;
  std::optional<LlmExecutorSettings> settings;
  std::optional<CompiledModel> base_model;
  std::unique_ptr<EmbeddingLookupManager> embedder;
  std::unique_ptr<EmbeddingLookupManager> ple_embedder;
  proto::ExecutorMetadata metadata;
  std::unique_ptr<LitertState> state;
  CountingCopier copier;

  SpeculativeDrafterHost MakeHost() {
    return SpeculativeDrafterHost{
        .env = *env,
        .resources = *resources,
        .executor_settings = *settings,
        .base_model = *base_model,
        .embedding_lookup = embedder.get(),
        .per_layer_embedding_lookup = ple_embedder.get(),
        .executor_metadata = &metadata,
        .state = state.get(),
        .make_verify_pass_runner = {},
        .copier = &copier,
    };
  }

  absl::StatusOr<int> PlainDecodeStep(int position, int token_id,
                                      absl::Span<const int> preceding) {
    auto sb_or = state->GetStateBuffers(*base_model, "decode");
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

    LITERT_ASSIGN_OR_RETURN(TensorBuffer emb, base_model->CreateInputBuffer(
                                                  "decode", "embeddings"));
    if (auto s =
            embedder->LookupPrefill(absl::MakeConstSpan(&token_id, 1), &emb, 0);
        !s.ok()) {
      return s;
    }
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer ple,
        base_model->CreateInputBuffer("decode", "per_layer_embeddings"));
    if (auto s = ple_embedder->LookupPrefill(absl::MakeConstSpan(&token_id, 1),
                                             &ple, 0, preceding);
        !s.ok()) {
      return s;
    }
    LITERT_ASSIGN_OR_RETURN(TensorBuffer pos_buf, base_model->CreateInputBuffer(
                                                      "decode", "input_pos"));
    const int32_t pos_i32 = position;
    LITERT_RETURN_IF_ERROR(
        pos_buf.Write<int32_t>(absl::MakeConstSpan(&pos_i32, 1)));
    LITERT_ASSIGN_OR_RETURN(TensorBuffer mask_buf,
                            base_model->CreateInputBuffer("decode", "mask"));
    std::vector<uint8_t> mask(kFakeContextSize, 0);
    for (int col = 0; col <= position && col < kFakeContextSize; ++col) {
      mask[col] = 1;
    }
    LITERT_RETURN_IF_ERROR(mask_buf.Write<uint8_t>(absl::MakeConstSpan(mask)));
    LITERT_ASSIGN_OR_RETURN(TensorBuffer logits_buf,
                            base_model->CreateOutputBuffer("decode", "logits"));
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer hidden_buf,
        base_model->CreateOutputBuffer("decode", "mtp_hidden"));

    inputs.emplace("embeddings", std::move(emb));
    inputs.emplace("per_layer_embeddings", std::move(ple));
    inputs.emplace("input_pos", std::move(pos_buf));
    inputs.emplace("mask", std::move(mask_buf));
    outputs.emplace("logits", std::move(logits_buf));
    outputs.emplace("mtp_hidden", std::move(hidden_buf));

    LITERT_RETURN_IF_ERROR(base_model->Run("decode", inputs, outputs));
    state->CommitRun();
    LITERT_ASSIGN_OR_RETURN(std::vector<float> logits,
                            CopyFromTensorBuffer<float>(outputs.at("logits")));
    int best = 0;
    for (int v = 1; v < kFakeVocabSize; ++v) {
      if (logits[v] > logits[best]) best = v;
    }
    return best;
  }
};

absl::StatusOr<std::unique_ptr<VerifierHarness>> CreateHarness(
    std::string base_model_file = "fake_base.tflite",
    LitertState::AllocationPolicy policy =
        LitertState::AllocationPolicy::kInplace,
    std::vector<std::string> selected_signatures = {}) {
  auto h = std::make_unique<VerifierHarness>();
  LITERT_ASSIGN_OR_RETURN(Environment env, Environment::Create({}));
  h->env.emplace(std::move(env));
  FakeStatefulModelBundle bundle;
  bundle.base_model_file = base_model_file;
  auto res_or = FakeStatefulModelResources::Create(bundle);
  if (!res_or.ok()) return res_or.status();
  h->resources = *std::move(res_or);
  auto assets_or = ModelAssets::Create(FakeModelPath(base_model_file));
  if (!assets_or.ok()) return assets_or.status();
  auto settings_or =
      LlmExecutorSettings::CreateDefault(*assets_or, Backend::CPU);
  if (!settings_or.ok()) return settings_or.status();
  settings_or->SetSelectedSignatures(std::move(selected_signatures));
  h->settings.emplace(*std::move(settings_or));

  LITERT_ASSIGN_OR_RETURN(
      CompiledModel base_model,
      CompiledModel::Create(*h->env, FakeModelPath(base_model_file),
                            HwAccelerators::kCpu));
  h->base_model.emplace(std::move(base_model));
  auto emb_m =
      h->resources->GetTFLiteModel(proto::LlmMetadata::TF_LITE_EMBEDDER);
  if (!emb_m.ok()) return emb_m.status();
  auto embedder = EmbeddingLookupManager::Create(*h->env, *emb_m, false);
  if (!embedder.ok()) return embedder.status();
  h->embedder = *std::move(embedder);

  auto ple_m = h->resources->GetTFLiteModel(
      proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER);
  if (!ple_m.ok()) return ple_m.status();
  auto ple_embedder = EmbeddingLookupManager::Create(*h->env, *ple_m, false);
  if (!ple_embedder.ok()) return ple_embedder.status();
  h->ple_embedder = *std::move(ple_embedder);

  h->metadata = FakeBaseExecutorMetadata();
  auto state = LitertState::Create(*h->env, *h->base_model, "prefill_8",
                                   &h->metadata, policy, /*batch_size=*/1);
  if (!state.ok()) return state.status();
  h->state = *std::move(state);
  return h;
}

proto::SamplerParameters TopPSamplerParams(int seed) {
  proto::SamplerParameters params;
  params.set_type(proto::SamplerParameters::TOP_P);
  params.set_k(kFakeVocabSize);
  params.set_p(1.0f);
  params.set_temperature(1.0f);
  params.set_seed(seed);
  return params;
}

TEST(RollingStateVerifierTest, SelectsNarrowestOrMatchingVerifySignature) {
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness());
  EXPECT_THAT(SelectRollingVerifySignature(*h->base_model, std::nullopt),
              IsOkAndHolds(FieldsAre("verify_2", 2)));
  EXPECT_THAT(SelectRollingVerifySignature(*h->base_model, 1),
              IsOkAndHolds(FieldsAre("verify_2", 2)));
  EXPECT_THAT(SelectRollingVerifySignature(*h->base_model, 2),
              IsOkAndHolds(FieldsAre("verify_3", 3)));
  EXPECT_THAT(SelectRollingVerifySignature(*h->base_model, 3),
              IsOkAndHolds(FieldsAre("verify", 4)));
  EXPECT_THAT(SelectRollingVerifySignature(*h->base_model, 4),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(SelectRollingVerifySignature(*h->base_model, 0),
              StatusIs(absl::StatusCode::kInvalidArgument));

  const std::vector<std::string> restricted = {"prefill_8", "decode",
                                               "verify_3"};
  EXPECT_THAT(
      SelectRollingVerifySignature(*h->base_model, std::nullopt, restricted),
      IsOkAndHolds(FieldsAre("verify_3", 3)));
}

TEST(RollingStateVerifierTest, ClassifiesStatePlanAndComputesMicroBlockBudget) {
  {
    ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_base.tflite"));
    ASSERT_OK_AND_ASSIGN(auto v2,
                         RollingStateVerifier::Create(h->MakeHost(), 1));
    EXPECT_EQ(v2->signature_key(), "verify_2");
    EXPECT_THAT(v2->state_plan_summary(), FieldsAre(3, 1, 3));
    EXPECT_THAT(
        (std::vector<int>{v2->max_draft_tokens(0), v2->max_draft_tokens(1),
                          v2->max_draft_tokens(2), v2->max_draft_tokens(3)}),
        ElementsAre(1, 1, 0, 1));
    EXPECT_EQ(v2->max_draft_tokens(6), 0);

    ASSERT_OK_AND_ASSIGN(auto v3,
                         RollingStateVerifier::Create(h->MakeHost(), 2));
    EXPECT_THAT(
        (std::vector<int>{v3->max_draft_tokens(0), v3->max_draft_tokens(1),
                          v3->max_draft_tokens(2), v3->max_draft_tokens(3)}),
        ElementsAre(2, 1, 0, 2));

    ASSERT_OK_AND_ASSIGN(auto v4,
                         RollingStateVerifier::Create(h->MakeHost(), 3));
    EXPECT_THAT(
        (std::vector<int>{v4->max_draft_tokens(0), v4->max_draft_tokens(1),
                          v4->max_draft_tokens(2), v4->max_draft_tokens(3)}),
        ElementsAre(2, 1, 0, 3));

    ASSERT_OK_AND_ASSIGN(auto v4_off,
                         RollingStateVerifier::Create(
                             h->MakeHost(), RollingStateVerifier::Options{
                                                .requested_draft_tokens = 3,
                                                .enable_ring_guard = false,
                                            }));
    EXPECT_THAT((std::vector<int>{
                    v4_off->max_draft_tokens(0), v4_off->max_draft_tokens(1),
                    v4_off->max_draft_tokens(2), v4_off->max_draft_tokens(3)}),
                ElementsAre(3, 3, 3, 3));
  }
  {
    ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_base_ring_vstep.tflite"));
    ASSERT_OK_AND_ASSIGN(auto v4,
                         RollingStateVerifier::Create(h->MakeHost(), 3));
    EXPECT_THAT(v4->state_plan_summary(), FieldsAre(4, 0, 3));
    // Ring step outputs present -> no micro-block guard needed.
    EXPECT_THAT(
        (std::vector<int>{v4->max_draft_tokens(0), v4->max_draft_tokens(1),
                          v4->max_draft_tokens(2), v4->max_draft_tokens(3)}),
        ElementsAre(3, 3, 3, 3));
  }
  {
    ASSERT_OK_AND_ASSIGN(auto h,
                         CreateHarness("fake_base_incomplete_vstep.tflite"));
    EXPECT_THAT(RollingStateVerifier::Create(h->MakeHost(), 3),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }
}

TEST(RollingStateVerifierTest,
     MicroBlockGuardIsExactForAllStartSlotsAndAcceptancePatterns) {
  const std::vector<int> expected = FakeBaseContinuation({3}, 16);
  for (int requested_k : {1, 3}) {
    for (int start_slot = 0; start_slot < kFakeBlockRingSize; ++start_slot) {
      ASSERT_OK_AND_ASSIGN(auto probe_h, CreateHarness("fake_base.tflite"));
      ASSERT_OK_AND_ASSIGN(auto probe_v, RollingStateVerifier::Create(
                                             probe_h->MakeHost(), requested_k));
      const int k = probe_v->max_draft_tokens(start_slot);
      for (int accept = 0; accept <= k; ++accept) {
        SCOPED_TRACE(::testing::Message()
                     << "W=" << (requested_k + 1) << " s=" << start_slot
                     << " k=" << k << " accept=" << accept);
        ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_base.tflite"));
        ASSERT_OK_AND_ASSIGN(auto verifier, RollingStateVerifier::Create(
                                                h->MakeHost(), requested_k));
        for (int p = 0; p < start_slot; ++p) {
          ASSERT_THAT(
              h->PlainDecodeStep(p, expected[p],
                                 absl::MakeConstSpan(expected.data(), p)),
              IsOkAndHolds(expected[p + 1]));
        }

        std::vector<int> drafts;
        drafts.reserve(static_cast<size_t>(k));
        for (int i = 0; i < k; ++i) {
          const int truth = expected[start_slot + 1 + i];
          drafts.push_back(i < accept ? truth : (truth + 1) % kFakeVocabSize);
        }

        h->copier.ResetCounts();
        ASSERT_OK_AND_ASSIGN(
            auto res,
            verifier->Verify(start_slot, expected[start_slot], drafts,
                             *h->state, nullptr, nullptr, 0.0f,
                             absl::MakeConstSpan(expected.data(), start_slot)));
        EXPECT_EQ(res.num_accepted, accept);
        EXPECT_EQ(res.next_token, expected[start_slot + accept + 1]);
        const int kept = 1 + accept;
        if (kept < verifier->width()) {
          EXPECT_EQ(h->copier.copy_calls(), 1);
          EXPECT_EQ(h->copier.total_entries(), 3);
          EXPECT_EQ(verifier->rollbacks(), 1);
          EXPECT_GE(verifier->rollback_time(), absl::ZeroDuration());
        } else {
          EXPECT_EQ(h->copier.copy_calls(), 0);
          EXPECT_EQ(verifier->rollbacks(), 0);
          EXPECT_EQ(verifier->rollback_time(), absl::ZeroDuration());
        }

        // Continue with plain decode across the next micro-block boundary.
        int pos = start_slot + accept + 1;
        for (int step = 0; step < 5; ++step) {
          ASSERT_THAT(
              h->PlainDecodeStep(pos, expected[pos],
                                 absl::MakeConstSpan(expected.data(), pos)),
              IsOkAndHolds(expected[pos + 1]));
          ++pos;
        }
      }
    }
  }
}

TEST(RollingStateVerifierTest,
     PingPongAndCopyRollingInputsMatchPlainDecodeLosslessly) {
  const std::vector<int> expected = FakeBaseContinuation({3}, 12);
  for (LitertState::AllocationPolicy policy :
       {LitertState::AllocationPolicy::kInplace,
        LitertState::AllocationPolicy::kPingPong}) {
    for (bool copy_inputs : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "policy=" << static_cast<int>(policy)
                                        << " copy_inputs=" << copy_inputs);
      ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_base.tflite", policy));
      ASSERT_OK_AND_ASSIGN(
          auto verifier,
          RollingStateVerifier::Create(h->MakeHost(),
                                       RollingStateVerifier::Options{
                                           .requested_draft_tokens = 3,
                                           .enable_ring_guard = true,
                                           .copy_rolling_inputs = copy_inputs,
                                       }));
      int pos = 0;
      for (int round = 0; round < 5; ++round) {
        const int k = verifier->max_draft_tokens(pos);
        std::vector<int> drafts;
        for (int i = 0; i < k; ++i) {
          // Force mismatch on the last draft on even rounds to hit rollback.
          const bool miss = (round % 2 == 0) && (i == k - 1);
          const int truth = expected[pos + 1 + i];
          drafts.push_back(miss ? (truth + 1) % kFakeVocabSize : truth);
        }
        ASSERT_OK_AND_ASSIGN(
            auto r, verifier->Verify(
                        pos, expected[pos], drafts, *h->state, nullptr, nullptr,
                        0.0f, absl::MakeConstSpan(expected.data(), pos)));
        const int want_acc = (round % 2 == 0 && k > 0) ? k - 1 : k;
        EXPECT_EQ(r.num_accepted, want_acc);
        EXPECT_EQ(r.next_token, expected[pos + want_acc + 1]);
        pos += want_acc + 1;
      }
      ASSERT_THAT(h->PlainDecodeStep(pos, expected[pos],
                                     absl::MakeConstSpan(expected.data(), pos)),
                  IsOkAndHolds(expected[pos + 1]));
    }
  }
}

TEST(RollingStateVerifierTest,
     GuardOffCorruptsAtBlockCompletionAndRingVstepNeedsNoGuard) {
  const std::vector<int> seq = FakeBaseContinuation({3, 1}, 6);
  auto run_pos2 = [&](std::string model_file, int requested_k,
                      bool enable_guard) -> absl::StatusOr<int> {
    auto h_or = CreateHarness(std::move(model_file));
    if (!h_or.ok()) return h_or.status();
    auto h = *std::move(h_or);
    auto v_or = RollingStateVerifier::Create(
        h->MakeHost(), RollingStateVerifier::Options{
                           .requested_draft_tokens = requested_k,
                           .enable_ring_guard = enable_guard,
                       });
    if (!v_or.ok()) return v_or.status();
    auto verifier = *std::move(v_or);
    for (int p = 0; p < 2; ++p) {
      if (auto s =
              h->PlainDecodeStep(p, seq[p], absl::MakeConstSpan(seq.data(), p));
          !s.ok()) {
        return s.status();
      }
    }
    const int k = verifier->max_draft_tokens(2);
    std::vector<int> wrong;
    for (int i = 0; i < k; ++i) {
      wrong.push_back((seq[3 + i] + 1) % kFakeVocabSize);
    }
    auto r_or = verifier->Verify(2, seq[2], wrong, *h->state, nullptr, nullptr,
                                 0.0f, absl::MakeConstSpan(seq.data(), 2));
    if (!r_or.ok()) return r_or.status();
    EXPECT_EQ(r_or->num_accepted, 0);
    return h->PlainDecodeStep(3, seq[3], absl::MakeConstSpan(seq.data(), 3));
  };

  // Guard off at s == R - 2 (pos 2), W = 2: rejected draft completes block 0
  // and wipes the ring -> pos 3 token differs from plain decoding.
  ASSERT_OK_AND_ASSIGN(int unguarded_w2,
                       run_pos2("fake_base.tflite", /*requested_k=*/1,
                                /*enable_guard=*/false));
  EXPECT_THAT(unguarded_w2, Ne(seq[4]));

  // Guard on at s == R - 2, W = 2: k = 0 -> exact.
  EXPECT_THAT(run_pos2("fake_base.tflite", /*requested_k=*/1,
                       /*enable_guard=*/true),
              IsOkAndHolds(seq[4]));

  // Ring-vstep variant needs no guard and stays exact with full drafts at
  // W = 2 and W = 4.
  EXPECT_THAT(run_pos2("fake_base_ring_vstep.tflite", /*requested_k=*/1,
                       /*enable_guard=*/true),
              IsOkAndHolds(seq[4]));
  EXPECT_THAT(run_pos2("fake_base_ring_vstep.tflite", /*requested_k=*/3,
                       /*enable_guard=*/true),
              IsOkAndHolds(seq[4]));
}

TEST(RollingStateVerifierTest, WindowedPleRequiresPrecedingTokens) {
  const std::vector<int> seq = FakeBaseContinuation({3, 1, 4}, 4);
  auto run_with_preceding =
      [&](absl::Span<const int> preceding) -> absl::StatusOr<int> {
    auto h_or = CreateHarness();
    if (!h_or.ok()) return h_or.status();
    auto h = *std::move(h_or);
    auto v_or = RollingStateVerifier::Create(h->MakeHost(), /*requested=*/1);
    if (!v_or.ok()) return v_or.status();
    for (int p = 0; p < 3; ++p) {
      auto s =
          h->PlainDecodeStep(p, seq[p], absl::MakeConstSpan(seq.data(), p));
      if (!s.ok()) return s.status();
    }
    auto r_or = (*v_or)->Verify(3, seq[3], {seq[4]}, *h->state, nullptr,
                                nullptr, 0.0f, preceding);
    if (!r_or.ok()) return r_or.status();
    return r_or->num_accepted == 1 ? seq[4] : r_or->next_token;
  };

  EXPECT_THAT(run_with_preceding(absl::MakeConstSpan(seq.data(), 3)),
              IsOkAndHolds(seq[4]));
  ASSERT_OK_AND_ASSIGN(int without_preceding, run_with_preceding({}));
  EXPECT_NE(without_preceding, seq[4]);
}

TEST(RollingStateVerifierTest, SeededTopPSamplingMatchesAndRequiresRng) {
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness());
  ASSERT_OK_AND_ASSIGN(auto verifier, RollingStateVerifier::Create(
                                          h->MakeHost(), /*requested=*/2));
  ASSERT_OK(verifier->UpdateSamplerConfig(TopPSamplerParams(/*seed=*/7)));

  EXPECT_THAT(
      verifier->Verify(0, 3, {1, 4}, *h->state, nullptr, nullptr, 0.0f, {}),
      StatusIs(absl::StatusCode::kFailedPrecondition));

  RandomState rng_a = RandomState::FromSeed(7);
  ASSERT_OK_AND_ASSIGN(auto res_a, verifier->Verify(0, 3, {0, 0}, *h->state,
                                                    nullptr, &rng_a, 0.0f, {}));
  ASSERT_OK_AND_ASSIGN(auto h2, CreateHarness());
  ASSERT_OK_AND_ASSIGN(auto verifier2, RollingStateVerifier::Create(
                                           h2->MakeHost(), /*requested=*/1));
  ASSERT_OK(verifier2->UpdateSamplerConfig(TopPSamplerParams(/*seed=*/7)));
  RandomState rng_b = RandomState::FromSeed(7);
  ASSERT_OK_AND_ASSIGN(
      auto res_b,
      verifier2->Verify(0, 3, {0}, *h2->state, nullptr, &rng_b, 0.0f, {}));
  const int tok_a = res_a.num_accepted > 0 ? 0 : res_a.next_token;
  const int tok_b = res_b.num_accepted > 0 ? 0 : res_b.next_token;
  EXPECT_EQ(tok_a, tok_b);
  if (res_a.num_accepted == 0 && res_b.num_accepted == 0) {
    const std::vector<int> prefix = {3, tok_a};
    EXPECT_THAT(h->PlainDecodeStep(1, tok_a, {3}),
                IsOkAndHolds(FakeBaseNextToken(prefix)));
    EXPECT_THAT(h2->PlainDecodeStep(1, tok_b, {3}),
                IsOkAndHolds(FakeBaseNextToken(prefix)));
  }
}

TEST(RollingStateVerifierTest, ConstrainedVerifyAndInputValidation) {
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness());
  ASSERT_OK_AND_ASSIGN(auto verifier, RollingStateVerifier::Create(
                                          h->MakeHost(), /*requested=*/2));

  EXPECT_THAT(
      verifier->Verify(-1, 3, {1, 2}, *h->state, nullptr, nullptr, 0.0f, {}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  // Exceeding `max_draft_tokens(2) == 0` is rejected cleanly.
  EXPECT_THAT(
      verifier->Verify(2, 3, {1}, *h->state, nullptr, nullptr, 0.0f, {}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(verifier->Verify(0, 3, {1, 2}, *h->state, nullptr, nullptr,
                               std::numeric_limits<float>::quiet_NaN(), {}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      verifier->Verify(0, 3, {1, 2}, *h->state, nullptr, nullptr, 0.5f, {}),
      StatusIs(absl::StatusCode::kFailedPrecondition));

  FakeConstraint constraint({15, 16, 17}, kFakeVocabSize);
  auto start = constraint.Start();
  DraftConstraintStates states(constraint, *start);
  ASSERT_OK_AND_ASSIGN(auto res, verifier->Verify(0, 3, {15, 16}, *h->state,
                                                  &states, nullptr, 0.0f, {}));
  EXPECT_EQ(res.num_accepted, 2);
  EXPECT_EQ(res.next_token, 17);
  ASSERT_NE(res.constraint_state, nullptr);
  EXPECT_EQ(static_cast<const FakeConstraint::FakeState&>(*res.constraint_state)
                .index(),
            2);
}

TEST(RollingStateVerifierTest, SurvivesSwappedHostStateAfterDeepCopy) {
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_base.tflite"));
  ASSERT_OK_AND_ASSIGN(auto verifier, RollingStateVerifier::Create(
                                          h->MakeHost(), /*requested=*/1));
  const std::vector<int> expected = FakeBaseContinuation({3}, 8);

  // First pass caches state buffer keys inside the wrapped verifier.
  ASSERT_OK_AND_ASSIGN(
      auto r0, verifier->Verify(0, expected[0], {expected[1]}, *h->state,
                                nullptr, nullptr, 0.0f, {}));
  EXPECT_EQ(r0.num_accepted, 1);
  EXPECT_EQ(r0.next_token, expected[2]);

  // Deep-copy the host state and destroy the original `LitertState` (as a
  // host-memory context restore does). The next pass must not dereference
  // freed keys from the destroyed state.
  ASSERT_OK_AND_ASSIGN(auto cloned, h->state->DeepCopy());
  h->state.reset();

  ASSERT_OK_AND_ASSIGN(
      auto r1, verifier->Verify(2, expected[2], {}, *cloned, nullptr, nullptr,
                                0.0f, absl::MakeConstSpan(expected.data(), 2)));
  EXPECT_EQ(r1.num_accepted, 0);
  EXPECT_EQ(r1.next_token, expected[3]);

  ASSERT_OK_AND_ASSIGN(
      auto r2,
      verifier->Verify(3, expected[3], {expected[4]}, *cloned, nullptr, nullptr,
                       0.0f, absl::MakeConstSpan(expected.data(), 3)));
  EXPECT_EQ(r2.num_accepted, 1);
  EXPECT_EQ(r2.next_token, expected[5]);
}

TEST(RollingStateVerifierTest,
     ResolvePreferredStateBufferTypePrefersDecodeThenPrefill) {
  constexpr TensorBufferType kHost = TensorBufferType::kHostMemory;
  constexpr TensorBufferType kDevice = static_cast<TensorBufferType>(101);
  constexpr TensorBufferType kAltDevice = TensorBufferType::kOpenClBuffer;

  const std::vector<TensorBufferType> host_only = {kHost};
  const std::vector<TensorBufferType> device_and_host = {kDevice, kHost};
  const std::vector<TensorBufferType> alt_and_host = {kAltDevice, kHost};
  const std::vector<TensorBufferType> empty;

  EXPECT_EQ(ResolvePreferredStateBufferType({}), kHost);
  EXPECT_EQ(ResolvePreferredStateBufferType({host_only, host_only}), kHost);
  EXPECT_EQ(ResolvePreferredStateBufferType({empty, host_only}), kHost);
  EXPECT_EQ(ResolvePreferredStateBufferType({device_and_host, alt_and_host}),
            kDevice);
  EXPECT_EQ(ResolvePreferredStateBufferType({host_only, device_and_host}),
            kDevice);
  EXPECT_EQ(ResolvePreferredStateBufferType({empty, host_only, alt_and_host}),
            kAltDevice);
}

TEST(RollingStateVerifierTest, CheckStateBufferCompatibilityCases) {
  constexpr TensorBufferType kHost = TensorBufferType::kHostMemory;
  constexpr TensorBufferType kDevice = static_cast<TensorBufferType>(101);

  const std::vector<TensorBufferType> host_only = {kHost};
  const std::vector<TensorBufferType> device_and_host = {kDevice, kHost};
  const std::vector<TensorBufferType> host_then_device = {kHost, kDevice};
  const std::vector<TensorBufferType> empty;

  // Empty list and host-memory states pass trivially.
  EXPECT_THAT(CheckStateBufferCompatibility("verify_2", {}), IsOk());
  EXPECT_THAT(
      CheckStateBufferCompatibility("verify_2",
                                    {
                                        StateBufferCompatibilityCheck{
                                            .tensor_name = "kv_cache_c_0",
                                            .state_type = kHost,
                                            .input_supported_types = host_only,
                                            .output_supported_types = host_only,
                                        },
                                        StateBufferCompatibilityCheck{
                                            .tensor_name = "kv_cache_r_0",
                                            .state_type = kHost,
                                            .input_supported_types = empty,
                                            .output_supported_types = empty,
                                        },
                                    }),
      IsOk());

  // Non-host device type present in both input and output lists passes.
  EXPECT_THAT(CheckStateBufferCompatibility(
                  "verify_2",
                  {
                      StateBufferCompatibilityCheck{
                          .tensor_name = "kv_cache_c_0",
                          .state_type = kDevice,
                          .input_supported_types = device_and_host,
                          .output_supported_types = host_then_device,
                      },
                      StateBufferCompatibilityCheck{
                          .tensor_name = "kv_cache_k_3",
                          .state_type = kDevice,
                          .input_supported_types = device_and_host,
                          .output_supported_types = device_and_host,
                      },
                  }),
              IsOk());

  // Missing from verify input fails cleanly.
  EXPECT_THAT(
      CheckStateBufferCompatibility(
          "verify_2",
          {
              StateBufferCompatibilityCheck{
                  .tensor_name = "kv_cache_c_0",
                  .state_type = kDevice,
                  .input_supported_types = host_only,
                  .output_supported_types = device_and_host,
              },
          }),
      StatusIs(
          absl::StatusCode::kFailedPrecondition,
          AllOf(HasSubstr("verify_2"), HasSubstr("1 incompatible state tensor"),
                HasSubstr("kv_cache_c_0"),
                HasSubstr("the installed NVIDIA compiler plugin runs these "
                          "states on the CPU in verify_2"),
                HasSubstr("--speculative_decoding=off"))));

  // Missing from verify output fails cleanly.
  EXPECT_THAT(
      CheckStateBufferCompatibility(
          "verify_3",
          {
              StateBufferCompatibilityCheck{
                  .tensor_name = "kv_cache_r_0",
                  .state_type = kDevice,
                  .input_supported_types = device_and_host,
                  .output_supported_types = host_only,
              },
          }),
      StatusIs(
          absl::StatusCode::kFailedPrecondition,
          AllOf(HasSubstr("verify_3"), HasSubstr("1 incompatible state tensor"),
                HasSubstr("kv_cache_r_0"),
                HasSubstr("the installed NVIDIA compiler plugin runs these "
                          "states on the CPU in verify_3"),
                HasSubstr("--speculative_decoding=off"))));

  // Multiple mismatches report exact count and first mismatching tensor.
  EXPECT_THAT(CheckStateBufferCompatibility(
                  "verify_2",
                  {
                      StateBufferCompatibilityCheck{
                          .tensor_name = "kv_cache_k_3",
                          .state_type = kDevice,
                          .input_supported_types = device_and_host,
                          .output_supported_types = device_and_host,
                      },
                      StateBufferCompatibilityCheck{
                          .tensor_name = "kv_cache_c_0",
                          .state_type = kDevice,
                          .input_supported_types = host_only,
                          .output_supported_types = device_and_host,
                      },
                      StateBufferCompatibilityCheck{
                          .tensor_name = "kv_cache_ple_c_1",
                          .state_type = kDevice,
                          .input_supported_types = host_only,
                          .output_supported_types = host_only,
                      },
                      StateBufferCompatibilityCheck{
                          .tensor_name = "kv_cache_r_0",
                          .state_type = kDevice,
                          .input_supported_types = device_and_host,
                          .output_supported_types = host_only,
                      },
                  }),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("verify_2"),
                             HasSubstr("3 incompatible state tensor"),
                             HasSubstr("first: kv_cache_c_0"),
                             HasSubstr("--speculative_decoding=off"))));
}

// A host copier that remembers the batches it was given.
class RecordingCopier : public TensorBufferCopier {
 public:
  // One copy of a batch, with the sizes of its buffers.
  struct Entry {
    LiteRtTensorBuffer src = nullptr;
    size_t src_offset = 0;
    size_t src_packed_size = 0;
    LiteRtTensorBuffer dst = nullptr;
    size_t dst_offset = 0;
    size_t dst_packed_size = 0;
    size_t size = 0;
  };

  absl::Status Copy(absl::Span<const TensorBufferRegionCopy> copies) override {
    if (fail_copies_) {
      return absl::InternalError("the copy failed");
    }
    std::vector<Entry> batch;
    batch.reserve(copies.size());
    for (const TensorBufferRegionCopy& copy : copies) {
      LITERT_ASSIGN_OR_RETURN(const size_t src_size, copy.src->PackedSize());
      LITERT_ASSIGN_OR_RETURN(const size_t dst_size, copy.dst->PackedSize());
      batch.push_back(Entry{.src = copy.src->Get(),
                            .src_offset = copy.src_offset,
                            .src_packed_size = src_size,
                            .dst = copy.dst->Get(),
                            .dst_offset = copy.dst_offset,
                            .dst_packed_size = dst_size,
                            .size = copy.size});
    }
    batches_.push_back(std::move(batch));
    return inner_->Copy(copies);
  }
  bool stays_on_device() const override { return inner_->stays_on_device(); }

  // The deferred runs and the token feed of a copier: counted, and refused as
  // a copier without them refuses them.
  bool SupportsDeferredRuns() const override {
    ++deferred_calls_;
    return TensorBufferCopier::SupportsDeferredRuns();
  }
  absl::Status BeginDeferred() override {
    ++deferred_calls_;
    return TensorBufferCopier::BeginDeferred();
  }
  absl::Status EndDeferred() override {
    ++deferred_calls_;
    return TensorBufferCopier::EndDeferred();
  }
  bool CanFeedTokenEmbeddings(const TensorBuffer& embeddings) const override {
    ++deferred_calls_;
    return TensorBufferCopier::CanFeedTokenEmbeddings(embeddings);
  }
  absl::Status FeedTokenEmbedding(const TokenSource& token,
                                  TensorBuffer& embeddings,
                                  size_t dst_offset) override {
    ++deferred_calls_;
    return TensorBufferCopier::FeedTokenEmbedding(token, embeddings,
                                                  dst_offset);
  }

  const std::vector<std::vector<Entry>>& batches() const { return batches_; }
  // Makes `Copy()` fail, copying nothing, from now on.
  void set_fail_copies(bool fail_copies) { fail_copies_ = fail_copies; }
  // The calls of the members for deferred runs and the token feed.
  int deferred_calls() const { return deferred_calls_; }

 private:
  std::unique_ptr<TensorBufferCopier> inner_ = CreateHostTensorBufferCopier();
  std::vector<std::vector<Entry>> batches_;
  bool fail_copies_ = false;
  mutable int deferred_calls_ = 0;
};

// What a pass of `RunFiveRounds()` did.
struct RoundRecord {
  int kept = 0;
  int next_token = -1;
  // The batches the copier got during the pass.
  size_t copy_batches = 0;
};

// Verifies five rounds of drafts after the first token of `expected` with
// `verifier`, whose copier is `copier`: as many drafts as a round may have,
// the last one wrong in rounds 0 and 3. On the fake base model with passes of
// four rows, the passes then keep 2, 1, 4, 3 and 1 rows: full ones, partial
// ones, and ones that the micro-block guard leaves no draft. Then decodes one
// plain step.
void RunFiveRounds(VerifierHarness& h, RollingStateVerifier& verifier,
                   const RecordingCopier& copier,
                   const std::vector<int>& expected,
                   std::vector<RoundRecord>& rounds) {
  int pos = 0;
  for (int round = 0; round < 5; ++round) {
    SCOPED_TRACE(::testing::Message() << "round=" << round);
    const int k = verifier.max_draft_tokens(pos);
    const bool miss_last = (round == 0 || round == 3) && k > 0;
    std::vector<int> drafts;
    for (int i = 0; i < k; ++i) {
      const int truth = expected[pos + 1 + i];
      drafts.push_back(miss_last && i == k - 1 ? (truth + 1) % kFakeVocabSize
                                               : truth);
    }
    const size_t batches_before = copier.batches().size();
    ASSERT_OK_AND_ASSIGN(
        auto result,
        verifier.Verify(pos, expected[pos], drafts, *h.state, nullptr, nullptr,
                        0.0f, absl::MakeConstSpan(expected.data(), pos)));
    const int want_accepted = miss_last ? k - 1 : k;
    ASSERT_EQ(result.num_accepted, want_accepted);
    ASSERT_EQ(result.next_token, expected[pos + want_accepted + 1]);
    rounds.push_back(
        RoundRecord{.kept = 1 + result.num_accepted,
                    .next_token = result.next_token,
                    .copy_batches = copier.batches().size() - batches_before});
    pos += want_accepted + 1;
  }
  ASSERT_THAT(h.PlainDecodeStep(pos, expected[pos],
                                absl::MakeConstSpan(expected.data(), pos)),
              IsOkAndHolds(expected[pos + 1]));
}

TEST(RollingStateVerifierTest,
     DefaultOffCopiesEveryRollingStateWholeOncePerPassThatIsNotFull) {
  const std::vector<int> expected = FakeBaseContinuation({3}, 20);
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_base.tflite"));
  RecordingCopier copier;
  SpeculativeDrafterHost host = h->MakeHost();
  host.copier = &copier;
  // Default options but for the width.
  ASSERT_OK_AND_ASSIGN(auto verifier,
                       RollingStateVerifier::Create(host, /*requested=*/3));
  const size_t rolling_states =
      static_cast<size_t>(verifier->state_plan_summary().rolling_states);
  ASSERT_GT(rolling_states, 0u);

  std::vector<RoundRecord> rounds;
  ASSERT_NO_FATAL_FAILURE(
      RunFiveRounds(*h, *verifier, copier, expected, rounds));

  // The copier gets nothing but the rollbacks: one batch per pass that kept
  // fewer rows than the pass has, none for a full pass.
  ASSERT_THAT(rounds, ::testing::SizeIs(5));
  EXPECT_THAT((std::vector<int>{rounds[0].kept, rounds[1].kept, rounds[2].kept,
                                rounds[3].kept, rounds[4].kept}),
              ElementsAre(2, 1, 4, 3, 1));
  size_t non_full_passes = 0;
  for (const RoundRecord& round : rounds) {
    if (round.kept < verifier->width()) {
      ++non_full_passes;
      EXPECT_EQ(round.copy_batches, 1u);
    } else {
      EXPECT_EQ(round.copy_batches, 0u);
    }
  }
  ASSERT_THAT(copier.batches(), ::testing::SizeIs(non_full_passes));
  EXPECT_EQ(verifier->rollbacks(), static_cast<int64_t>(non_full_passes));
  // Each batch copies every rolling state once, whole, into a buffer of its
  // own.
  for (const std::vector<RecordingCopier::Entry>& batch : copier.batches()) {
    ASSERT_THAT(batch, ::testing::SizeIs(rolling_states));
    absl::flat_hash_set<LiteRtTensorBuffer> destinations;
    for (const RecordingCopier::Entry& entry : batch) {
      EXPECT_EQ(entry.src_offset, 0u);
      EXPECT_EQ(entry.dst_offset, 0u);
      EXPECT_GT(entry.size, 0u);
      EXPECT_EQ(entry.size, entry.src_packed_size);
      EXPECT_EQ(entry.size, entry.dst_packed_size);
      EXPECT_NE(entry.src, entry.dst);
      destinations.insert(entry.dst);
    }
    EXPECT_THAT(destinations, ::testing::SizeIs(rolling_states));
  }
  // The verifier asks the copier for nothing but copies.
  EXPECT_EQ(copier.deferred_calls(), 0);
}

TEST(RollingStateVerifierTest, TimingStatsAreOffUnlessAskedFor) {
  const std::vector<int> expected = FakeBaseContinuation({3}, 20);
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_base.tflite"));
  RecordingCopier copier;
  SpeculativeDrafterHost host = h->MakeHost();
  host.copier = &copier;
  ASSERT_OK_AND_ASSIGN(auto verifier, RollingStateVerifier::Create(
                                          host, RollingStateVerifier::Options{
                                                    .requested_draft_tokens = 3,
                                                    .timing_stats = false,
                                                }));
  EXPECT_FALSE(verifier->timing_stats().has_value());

  std::vector<RoundRecord> rounds;
  ASSERT_NO_FATAL_FAILURE(
      RunFiveRounds(*h, *verifier, copier, expected, rounds));
  EXPECT_FALSE(verifier->timing_stats().has_value());

  // Without the option, the environment decides.
  ASSERT_OK_AND_ASSIGN(auto by_default,
                       RollingStateVerifier::Create(host, /*requested=*/3));
  EXPECT_EQ(by_default->timing_stats().has_value(),
            MtpStatsOptedIn(/*warn=*/nullptr));
}

TEST(RollingStateVerifierTest, TimingStatsCountPassesKeptRowsAndRollbacks) {
  const std::vector<int> expected = FakeBaseContinuation({3}, 20);
  // The same rounds without and with the statistics.
  std::vector<RoundRecord> untimed_rounds;
  {
    ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_base.tflite"));
    RecordingCopier copier;
    SpeculativeDrafterHost host = h->MakeHost();
    host.copier = &copier;
    ASSERT_OK_AND_ASSIGN(
        auto verifier,
        RollingStateVerifier::Create(host, RollingStateVerifier::Options{
                                               .requested_draft_tokens = 3,
                                               .timing_stats = false,
                                           }));
    ASSERT_NO_FATAL_FAILURE(
        RunFiveRounds(*h, *verifier, copier, expected, untimed_rounds));
  }
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_base.tflite"));
  RecordingCopier copier;
  SpeculativeDrafterHost host = h->MakeHost();
  host.copier = &copier;
  ASSERT_OK_AND_ASSIGN(auto verifier, RollingStateVerifier::Create(
                                          host, RollingStateVerifier::Options{
                                                    .requested_draft_tokens = 3,
                                                    .timing_stats = true,
                                                }));
  ASSERT_TRUE(verifier->timing_stats().has_value());
  EXPECT_EQ(verifier->timing_stats()->passes, 0);
  EXPECT_THAT(verifier->timing_stats()->kept, ElementsAre(0, 0, 0, 0));

  std::vector<RoundRecord> rounds;
  ASSERT_NO_FATAL_FAILURE(
      RunFiveRounds(*h, *verifier, copier, expected, rounds));

  // The statistics change nothing of what the passes do.
  ASSERT_THAT(rounds, ::testing::SizeIs(untimed_rounds.size()));
  std::vector<int64_t> want_kept(static_cast<size_t>(verifier->width()), 0);
  int64_t want_full = 0;
  for (size_t i = 0; i < rounds.size(); ++i) {
    EXPECT_EQ(rounds[i].kept, untimed_rounds[i].kept);
    EXPECT_EQ(rounds[i].next_token, untimed_rounds[i].next_token);
    EXPECT_EQ(rounds[i].copy_batches, untimed_rounds[i].copy_batches);
    ++want_kept[static_cast<size_t>(rounds[i].kept - 1)];
    if (rounds[i].kept == verifier->width()) ++want_full;
  }
  int64_t want_rollback_bytes = 0;
  for (const std::vector<RecordingCopier::Entry>& batch : copier.batches()) {
    for (const RecordingCopier::Entry& entry : batch) {
      want_rollback_bytes += static_cast<int64_t>(entry.size);
    }
  }

  ASSERT_TRUE(verifier->timing_stats().has_value());
  const RollingStateVerifier::TimingStats stats = *verifier->timing_stats();
  EXPECT_EQ(stats.passes, 5);
  EXPECT_THAT(stats.kept, ElementsAre(2, 1, 1, 1));
  EXPECT_EQ(stats.kept, want_kept);
  EXPECT_EQ(stats.full, 1);
  EXPECT_EQ(stats.full, want_full);
  EXPECT_EQ(stats.rollbacks, 4);
  EXPECT_EQ(stats.rollbacks, verifier->rollbacks());
  EXPECT_EQ(stats.rollbacks, static_cast<int64_t>(copier.batches().size()));
  EXPECT_EQ(stats.passes, stats.full + stats.rollbacks);
  EXPECT_GT(stats.rollback_bytes, 0);
  EXPECT_EQ(stats.rollback_bytes, want_rollback_bytes);
  EXPECT_EQ(stats.rollback_time, verifier->rollback_time());
  EXPECT_GT(stats.prep_time, absl::ZeroDuration());
  EXPECT_GT(stats.run_time, absl::ZeroDuration());
  EXPECT_GE(stats.bind_time, absl::ZeroDuration());
  EXPECT_GE(stats.commit_time, absl::ZeroDuration());
  // The pass holds the binding and the run.
  EXPECT_GE(stats.pass_time, stats.bind_time + stats.run_time);
}

// Expects that `stats` are exactly `want`: no pass was counted in between,
// in no field.
void ExpectSameTimingStats(const RollingStateVerifier::TimingStats& stats,
                           const RollingStateVerifier::TimingStats& want) {
  EXPECT_EQ(stats.passes, want.passes);
  EXPECT_EQ(stats.rollbacks, want.rollbacks);
  EXPECT_EQ(stats.full, want.full);
  EXPECT_EQ(stats.kept, want.kept);
  EXPECT_EQ(stats.prep_time, want.prep_time);
  EXPECT_EQ(stats.pass_time, want.pass_time);
  EXPECT_EQ(stats.bind_time, want.bind_time);
  EXPECT_EQ(stats.run_time, want.run_time);
  EXPECT_EQ(stats.rollback_time, want.rollback_time);
  EXPECT_EQ(stats.commit_time, want.commit_time);
  EXPECT_EQ(stats.rollback_bytes, want.rollback_bytes);
  EXPECT_EQ(stats.fill_time, want.fill_time);
  EXPECT_EQ(stats.vstep_bind_time, want.vstep_bind_time);
  EXPECT_EQ(stats.input_copy_time, want.input_copy_time);
  EXPECT_EQ(stats.ple_refill_time, want.ple_refill_time);
  EXPECT_EQ(stats.sample_time, want.sample_time);
}

TEST(RollingStateVerifierTest, TimingStatsLeaveOutAPassWhoseRunFails) {
  const std::vector<int> expected = FakeBaseContinuation({3}, 20);
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_base.tflite"));
  RecordingCopier copier;
  SpeculativeDrafterHost host = h->MakeHost();
  host.copier = &copier;
  // Runs the verify signature like the verifier's own runner, or fails.
  bool fail_runs = false;
  host.make_verify_pass_runner = [&]() -> LlmLiteRtVerifier::PassRunner {
    return [&](absl::string_view signature_key,
               absl::flat_hash_map<absl::string_view, TensorBuffer>& inputs,
               absl::flat_hash_map<absl::string_view, TensorBuffer>& outputs)
               -> absl::Status {
      if (fail_runs) {
        return absl::InternalError("the run failed");
      }
      bool async = true;
      LITERT_RETURN_IF_ERROR(
          h->base_model->RunAsync(signature_key, inputs, outputs, async));
      return absl::OkStatus();
    };
  };
  ASSERT_OK_AND_ASSIGN(auto verifier, RollingStateVerifier::Create(
                                          host, RollingStateVerifier::Options{
                                                    .requested_draft_tokens = 3,
                                                    .timing_stats = true,
                                                }));

  // A pass that succeeds: two drafts at position 0, the second one wrong.
  ASSERT_EQ(verifier->max_draft_tokens(0), 2);
  const std::vector<int> drafts = {expected[1],
                                   (expected[2] + 1) % kFakeVocabSize};
  ASSERT_OK_AND_ASSIGN(
      auto first, verifier->Verify(0, expected[0], drafts, *h->state, nullptr,
                                   nullptr, 0.0f, {}));
  ASSERT_EQ(first.num_accepted, 1);
  ASSERT_TRUE(verifier->timing_stats().has_value());
  const RollingStateVerifier::TimingStats after_first =
      *verifier->timing_stats();
  EXPECT_EQ(after_first.passes, 1);

  // A pass whose run fails, after the verifier bound its buffers.
  fail_runs = true;
  EXPECT_THAT(verifier->Verify(2, expected[2], {}, *h->state, nullptr, nullptr,
                               0.0f, absl::MakeConstSpan(expected.data(), 2)),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("run failed")));
  ASSERT_TRUE(verifier->timing_stats().has_value());
  ExpectSameTimingStats(*verifier->timing_stats(), after_first);

  // The pass after it counts as any other, and nothing of the failed one.
  fail_runs = false;
  ASSERT_OK_AND_ASSIGN(
      auto second,
      verifier->Verify(2, expected[2], {}, *h->state, nullptr, nullptr, 0.0f,
                       absl::MakeConstSpan(expected.data(), 2)));
  EXPECT_EQ(second.next_token, expected[3]);
  const RollingStateVerifier::TimingStats stats = *verifier->timing_stats();
  EXPECT_EQ(stats.passes, 2);
  EXPECT_THAT(stats.kept, ElementsAre(1, 1, 0, 0));
  EXPECT_GT(stats.run_time, after_first.run_time);
  EXPECT_GE(stats.pass_time, stats.bind_time + stats.run_time);
  EXPECT_GE(stats.pass_time - after_first.pass_time,
            (stats.bind_time - after_first.bind_time) +
                (stats.run_time - after_first.run_time));
}

TEST(RollingStateVerifierTest, TimingStatsLeaveOutAPassWhoseRollbackFails) {
  const std::vector<int> expected = FakeBaseContinuation({3}, 20);
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_base.tflite"));
  RecordingCopier copier;
  SpeculativeDrafterHost host = h->MakeHost();
  host.copier = &copier;
  ASSERT_OK_AND_ASSIGN(auto verifier, RollingStateVerifier::Create(
                                          host, RollingStateVerifier::Options{
                                                    .requested_draft_tokens = 3,
                                                    .timing_stats = true,
                                                }));
  ASSERT_TRUE(verifier->timing_stats().has_value());
  const RollingStateVerifier::TimingStats before = *verifier->timing_stats();

  // The pass runs, and keeps fewer rows than it has; the rollback fails.
  ASSERT_EQ(verifier->max_draft_tokens(0), 2);
  const std::vector<int> drafts = {expected[1],
                                   (expected[2] + 1) % kFakeVocabSize};
  copier.set_fail_copies(true);
  EXPECT_THAT(verifier->Verify(0, expected[0], drafts, *h->state, nullptr,
                               nullptr, 0.0f, {}),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("copy failed")));

  ASSERT_TRUE(verifier->timing_stats().has_value());
  ExpectSameTimingStats(*verifier->timing_stats(), before);
  EXPECT_EQ(verifier->timing_stats()->passes, 0);
  EXPECT_EQ(verifier->timing_stats()->run_time, absl::ZeroDuration());
  EXPECT_EQ(verifier->rollbacks(), 0);
}

TEST(RollingStateVerifierTest, FormatsTimingStatsInOneLine) {
  const RollingStateVerifier::TimingStats stats{
      .passes = 7,
      .rollbacks = 3,
      .full = 4,
      .kept = {1, 2, 0, 4},
      .prep_time = absl::Microseconds(1500),
      .pass_time = absl::Milliseconds(40),
      .bind_time = absl::Microseconds(250),
      .run_time = absl::Milliseconds(35),
      .rollback_time = absl::Milliseconds(2),
      .commit_time = absl::ZeroDuration(),
      .rollback_bytes = 4096,
  };

  EXPECT_EQ(RollingStateVerifier::FormatTimingStats(stats),
            "RollingStateVerifier timing: passes=7 rollbacks=3 full=4 "
            "kept=[1,2,0,4] prep_ms=1.5 pass_ms=40 bind_ms=0.25 run_ms=35 "
            "rollback_ms=2 commit_ms=0 fill_ms=0 vstep_bind_ms=0 "
            "input_copy_ms=0 ple_refill_ms=0 sample_ms=0 rollback_bytes=4096");
}

TEST(RollingStateVerifierTest, FormatsTheStepsOfAPassInTheTimingStats) {
  const RollingStateVerifier::TimingStats stats{
      .passes = 2,
      .rollbacks = 1,
      .full = 1,
      .kept = {0, 1, 1},
      .prep_time = absl::Microseconds(100),
      .pass_time = absl::Microseconds(12600),
      .bind_time = absl::Microseconds(600),
      .run_time = absl::Milliseconds(10),
      .rollback_time = absl::Microseconds(300),
      .commit_time = absl::Microseconds(1),
      .rollback_bytes = 512,
      .fill_time = absl::Microseconds(1250),
      .vstep_bind_time = absl::Microseconds(350),
      .input_copy_time = absl::Microseconds(50),
      .ple_refill_time = absl::Microseconds(200),
      .sample_time = absl::Microseconds(750),
  };

  EXPECT_EQ(RollingStateVerifier::FormatTimingStats(stats),
            "RollingStateVerifier timing: passes=2 rollbacks=1 full=1 "
            "kept=[0,1,1] prep_ms=0.1 pass_ms=12.6 bind_ms=0.6 run_ms=10 "
            "rollback_ms=0.3 commit_ms=0.001 fill_ms=1.25 vstep_bind_ms=0.35 "
            "input_copy_ms=0.05 ple_refill_ms=0.2 sample_ms=0.75 "
            "rollback_bytes=512");
}

TEST(RollingStateVerifierTest, TimingStatsSplitAPassIntoItsStepsWithoutAGap) {
  const std::vector<int> expected = FakeBaseContinuation({3}, 20);
  for (const bool copy_rolling_inputs : {false, true}) {
    SCOPED_TRACE(::testing::Message()
                 << "copy_rolling_inputs=" << copy_rolling_inputs);
    ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_base.tflite"));
    RecordingCopier copier;
    SpeculativeDrafterHost host = h->MakeHost();
    host.copier = &copier;
    ASSERT_OK_AND_ASSIGN(
        auto verifier, RollingStateVerifier::Create(
                           host, RollingStateVerifier::Options{
                                     .requested_draft_tokens = 3,
                                     .copy_rolling_inputs = copy_rolling_inputs,
                                     .timing_stats = true,
                                 }));

    // Passes that keep 2, 1, 4, 3 and 1 rows; the copier also gets the copies
    // of the rolling inputs, so only the results are checked here.
    int pos = 0;
    for (int round = 0; round < 5; ++round) {
      const int k = verifier->max_draft_tokens(pos);
      const bool miss_last = (round == 0 || round == 3) && k > 0;
      std::vector<int> drafts;
      for (int i = 0; i < k; ++i) {
        const int truth = expected[pos + 1 + i];
        drafts.push_back(miss_last && i == k - 1 ? (truth + 1) % kFakeVocabSize
                                                 : truth);
      }
      ASSERT_OK_AND_ASSIGN(
          auto result,
          verifier->Verify(pos, expected[pos], drafts, *h->state, nullptr,
                           nullptr, 0.0f,
                           absl::MakeConstSpan(expected.data(), pos)));
      const int want_accepted = miss_last ? k - 1 : k;
      ASSERT_EQ(result.num_accepted, want_accepted);
      pos += want_accepted + 1;
    }

    ASSERT_TRUE(verifier->timing_stats().has_value());
    const RollingStateVerifier::TimingStats stats = *verifier->timing_stats();
    EXPECT_EQ(stats.passes, 5);
    // The steps are measured between the same instants, so they add up
    // exactly.
    EXPECT_EQ(stats.bind_time, stats.vstep_bind_time + stats.input_copy_time +
                                   stats.ple_refill_time);
    EXPECT_EQ(stats.pass_time, stats.fill_time + stats.bind_time +
                                   stats.run_time + stats.sample_time);
    // The base model's verifier fills four inputs before the binding and
    // samples after the run; the fake per-layer embedder is windowed, so its
    // embeddings are refilled.
    EXPECT_GT(stats.fill_time, absl::ZeroDuration());
    EXPECT_GT(stats.sample_time, absl::ZeroDuration());
    EXPECT_GT(stats.vstep_bind_time, absl::ZeroDuration());
    EXPECT_GT(stats.ple_refill_time, absl::ZeroDuration());
    EXPECT_GT(stats.run_time, absl::ZeroDuration());
    if (copy_rolling_inputs) {
      EXPECT_GT(stats.input_copy_time, absl::ZeroDuration());
    } else {
      EXPECT_GE(stats.input_copy_time, absl::ZeroDuration());
    }
  }
}

}  // namespace
}  // namespace litert::lm::nvidia
