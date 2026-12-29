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

#include "runtime/executor/nvidia/stateful_mtp/stateful_mtp_drafter.h"

#include <algorithm>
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
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/nvidia/positional_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert  // NOLINT(misc-include-cleaner)

namespace litert::lm::nvidia {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::Ne;

class RecordingCopier : public TensorBufferCopier {
 public:
  RecordingCopier() : inner_(CreateHostTensorBufferCopier()) {}

  absl::Status Copy(absl::Span<const TensorBufferRegionCopy> copies) override {
    ++copy_calls_;
    total_entries_ += static_cast<int>(copies.size());
    return inner_->Copy(copies);
  }
  bool stays_on_device() const override { return inner_->stays_on_device(); }
  int copy_calls() const { return copy_calls_; }
  int total_entries() const { return total_entries_; }
  void ResetCounts() {
    copy_calls_ = 0;
    total_entries_ = 0;
  }

 private:
  std::unique_ptr<TensorBufferCopier> inner_;
  int copy_calls_ = 0;
  int total_entries_ = 0;
};

struct PassOutputs {
  int argmax_token = -1;
  absl::flat_hash_map<std::string, TensorBuffer> owned_buffers;

  absl::flat_hash_map<absl::string_view, TensorBuffer> DuplicateView() const {
    absl::flat_hash_map<absl::string_view, TensorBuffer> view;
    for (const auto& [name, buf] : owned_buffers) {
      auto dup = buf.Duplicate();
      if (dup.HasValue()) view.emplace(name, std::move(*dup));
    }
    return view;
  }
};

struct DrafterHarness {
  std::optional<Environment> env;
  std::unique_ptr<FakeStatefulModelResources> resources;
  std::optional<LlmExecutorSettings> settings;
  std::optional<CompiledModel> base_model;
  std::unique_ptr<EmbeddingLookupManager> embedder;
  std::unique_ptr<EmbeddingLookupManager> ple_embedder;
  proto::ExecutorMetadata metadata;
  std::unique_ptr<LitertState> state;
  RecordingCopier copier;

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

  absl::StatusOr<PassOutputs> RunBase(absl::string_view sig_key, int width,
                                      int start_pos,
                                      absl::Span<const int> tokens,
                                      absl::Span<const int> preceding) {
    auto sb_or = state->GetStateBuffers(*base_model, sig_key);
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

    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer emb, base_model->CreateInputBuffer(sig_key, "embeddings"));
    if (auto s = embedder->LookupPrefill(tokens, &emb, 0); !s.ok()) return s;
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer ple,
        base_model->CreateInputBuffer(sig_key, "per_layer_embeddings"));
    if (auto s = ple_embedder->LookupPrefill(tokens, &ple, 0, preceding);
        !s.ok()) {
      return s;
    }
    LITERT_ASSIGN_OR_RETURN(TensorBuffer pos_buf, base_model->CreateInputBuffer(
                                                      sig_key, "input_pos"));
    std::vector<int32_t> pos(static_cast<size_t>(width), 0);
    for (size_t i = 0; i < tokens.size(); ++i) {
      pos[i] = static_cast<int32_t>(start_pos + static_cast<int>(i));
    }
    LITERT_RETURN_IF_ERROR(pos_buf.Write<int32_t>(absl::MakeConstSpan(pos)));
    LITERT_ASSIGN_OR_RETURN(TensorBuffer mask_buf,
                            base_model->CreateInputBuffer(sig_key, "mask"));
    std::vector<uint8_t> mask(static_cast<size_t>(width) * kFakeContextSize, 0);
    for (size_t i = 0; i < tokens.size(); ++i) {
      const int p = start_pos + static_cast<int>(i);
      for (int c = 0; c <= p && c < kFakeContextSize; ++c) {
        mask[i * kFakeContextSize + c] = 1;
      }
    }
    LITERT_RETURN_IF_ERROR(mask_buf.Write<uint8_t>(absl::MakeConstSpan(mask)));
    inputs.emplace("embeddings", std::move(emb));
    inputs.emplace("per_layer_embeddings", std::move(ple));
    inputs.emplace("input_pos", std::move(pos_buf));
    inputs.emplace("mask", std::move(mask_buf));

    LITERT_ASSIGN_OR_RETURN(SimpleSignature sig,
                            base_model->FindSignature(sig_key));
    for (absl::string_view out_name : sig.OutputNames()) {
      if (outputs.contains(out_name)) continue;
      LITERT_ASSIGN_OR_RETURN(
          TensorBuffer out_buf,
          base_model->CreateOutputBuffer(sig_key, out_name));
      outputs.emplace(out_name, std::move(out_buf));
    }

    LITERT_RETURN_IF_ERROR(base_model->Run(sig_key, inputs, outputs));
    state->CommitRun();

    PassOutputs result;
    if (auto it = outputs.find("logits"); it != outputs.end()) {
      LITERT_ASSIGN_OR_RETURN(std::vector<float> logits,
                              CopyFromTensorBuffer<float>(it->second));
      int best = 0;
      for (int v = 1; v < kFakeVocabSize; ++v) {
        if (logits[v] > logits[best]) best = v;
      }
      result.argmax_token = best;
    }
    if (auto it = outputs.find("mtp_hidden"); it != outputs.end()) {
      LITERT_ASSIGN_OR_RETURN(auto dup, it->second.Duplicate());
      result.owned_buffers.emplace("mtp_hidden", std::move(dup));
    }
    return result;
  }
};

absl::StatusOr<std::unique_ptr<DrafterHarness>> CreateHarness(
    std::string drafter_file = "fake_drafter_exact.tflite",
    std::string base_file = "fake_base.tflite") {
  auto h = std::make_unique<DrafterHarness>();
  LITERT_ASSIGN_OR_RETURN(Environment env, Environment::Create({}));
  h->env.emplace(std::move(env));
  FakeStatefulModelBundle bundle;
  bundle.base_model_file = base_file;
  bundle.drafter_file = drafter_file;
  auto res_or = FakeStatefulModelResources::Create(bundle);
  if (!res_or.ok()) return res_or.status();
  h->resources = *std::move(res_or);
  auto assets_or = ModelAssets::Create(FakeModelPath(base_file));
  if (!assets_or.ok()) return assets_or.status();
  auto settings_or =
      LlmExecutorSettings::CreateDefault(*assets_or, Backend::CPU);
  if (!settings_or.ok()) return settings_or.status();
  h->settings.emplace(*std::move(settings_or));
  LITERT_ASSIGN_OR_RETURN(
      CompiledModel base_model,
      CompiledModel::Create(*h->env, FakeModelPath(base_file),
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
  auto state =
      LitertState::Create(*h->env, *h->base_model, "prefill_8", &h->metadata,
                          LitertState::AllocationPolicy::kInplace,
                          /*batch_size=*/1);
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

int ExpectedGuardedDrafts(int position, int width) {
  const int s = position % kFakeBlockRingSize;
  const int n = (s == kFakeBlockRingSize - 1)
                    ? std::min(width, kFakeBlockRingSize)
                    : std::min(width, kFakeBlockRingSize - 1 - s);
  return std::max(0, n - 1);
}

TEST(StatefulMtpDrafterTest,
     DrafterKindMatchesOnlyStatefulDrafterAndPrunesBaseVerifySignatures) {
  const SpeculativeDrafterKind kind = StatefulMtpDrafterKind();
  EXPECT_EQ(kind.name, "stateful_mtp");

  for (absl::string_view file :
       {"fake_drafter_exact.tflite", "fake_drafter_partial.tflite",
        "fake_drafter_no_prime.tflite"}) {
    FakeStatefulModelBundle b;
    b.drafter_file = std::string(file);
    ASSERT_OK_AND_ASSIGN(auto res, FakeStatefulModelResources::Create(b));
    EXPECT_TRUE(kind.matches(*res)) << file;
  }

  // Negative cases: sequential drafter stub and missing drafter section.
  {
    FakeStatefulModelBundle b;
    b.drafter_file = "fake_drafter_sequential_stub.tflite";
    ASSERT_OK_AND_ASSIGN(auto res, FakeStatefulModelResources::Create(b));
    EXPECT_FALSE(kind.matches(*res));
  }
  {
    FakeStatefulModelBundle b;
    b.drafter_file = std::nullopt;
    ASSERT_OK_AND_ASSIGN(auto res, FakeStatefulModelResources::Create(b));
    EXPECT_FALSE(kind.matches(*res));
  }

  FakeStatefulModelBundle b;
  b.drafter_file = "fake_drafter_exact.tflite";
  ASSERT_OK_AND_ASSIGN(auto res, FakeStatefulModelResources::Create(b));
  ASSERT_OK_AND_ASSIGN(auto assets,
                       ModelAssets::Create(FakeModelPath("fake_base.tflite")));
  ASSERT_OK_AND_ASSIGN(
      auto settings, LlmExecutorSettings::CreateDefault(assets, Backend::CPU));

  EXPECT_THAT(PrepareStatefulMtpBaseSettings(*res, settings, std::nullopt),
              IsOk());
  EXPECT_TRUE(settings.GetSelectedSignatures().empty());

  const std::vector<std::string> all_sigs = {"prefill_8", "decode", "verify_2",
                                             "verify_3", "verify"};
  settings.SetSelectedSignatures(all_sigs);
  ASSERT_OK(PrepareStatefulMtpBaseSettings(*res, settings, std::nullopt));
  EXPECT_THAT(settings.GetSelectedSignatures(),
              ElementsAre("prefill_8", "decode", "verify_2"));

  settings.SetSelectedSignatures(all_sigs);
  ASSERT_OK(PrepareStatefulMtpBaseSettings(*res, settings, 2));
  EXPECT_THAT(settings.GetSelectedSignatures(),
              ElementsAre("prefill_8", "decode", "verify_3"));

  settings.SetSelectedSignatures(all_sigs);
  ASSERT_OK(PrepareStatefulMtpBaseSettings(*res, settings, 3));
  EXPECT_THAT(settings.GetSelectedSignatures(),
              ElementsAre("prefill_8", "decode", "verify"));

  settings.SetSelectedSignatures(all_sigs);
  EXPECT_THAT(PrepareStatefulMtpBaseSettings(*res, settings, 4),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // `kind.create` builds a working drafter at default narrowest verify width.
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_exact.tflite"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<SpeculativeDrafter> drafter,
                       kind.create(h->MakeHost()));
  EXPECT_EQ(drafter->num_draft_steps(), 1);
  EXPECT_EQ(drafter->max_round_tokens(), 2);
  ASSERT_OK_AND_ASSIGN(PassOutputs d0, h->RunBase("decode", 1, 0, {3}, {}));
  ASSERT_OK(drafter->Prime(1, d0.argmax_token, d0.DuplicateView()));
  ASSERT_OK_AND_ASSIGN(auto out, drafter->Draft(1, d0.argmax_token, *h->state,
                                                nullptr, nullptr, {3}));
  EXPECT_THAT(
      out, ElementsAre(ElementsAreArray(
               absl::MakeConstSpan(FakeBaseContinuation({3}, 3)).subspan(2))));
}

TEST(StatefulMtpDrafterTest, CreateRejectsMissingHiddenAndIncompleteVstep) {
  ASSERT_OK_AND_ASSIGN(auto h,
                       CreateHarness("fake_drafter_exact.tflite",
                                     "fake_base_incomplete_vstep.tflite"));
  StatefulMtpDrafterOptions opts1;
  opts1.requested_draft_tokens = 1;
  EXPECT_THAT(StatefulMtpDrafter::Create(h->MakeHost(), opts1),
              StatusIs(absl::StatusCode::kNotFound));
  StatefulMtpDrafterOptions opts3;
  opts3.requested_draft_tokens = 3;
  EXPECT_THAT(StatefulMtpDrafter::Create(h->MakeHost(), opts3),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(StatefulMtpDrafterTest,
     ExactDrafterMatchesPlainDecodeAcrossRingWrapAndBothKvPolicies) {
  for (bool kv_in_place : {false, true}) {
    for (int k : {1, 2, 3}) {
      SCOPED_TRACE(::testing::Message()
                   << "kv_in_place=" << kv_in_place << " K=" << k);
      bool saw_zero_draft_round = false;
      for (int warmup_decodes : {1, 2}) {
        SCOPED_TRACE(::testing::Message()
                     << "warmup_decodes=" << warmup_decodes);
        ASSERT_OK_AND_ASSIGN(auto h,
                             CreateHarness("fake_drafter_exact.tflite"));
        StatefulMtpDrafterOptions opts;
        opts.requested_draft_tokens = k;
        opts.kv_in_place = kv_in_place;
        ASSERT_OK_AND_ASSIGN(auto drafter,
                             StatefulMtpDrafter::Create(h->MakeHost(), opts));
        EXPECT_EQ(drafter->num_draft_steps(), k);
        EXPECT_EQ(drafter->max_round_tokens(), k + 1);
        EXPECT_EQ(drafter->kv_in_place(), kv_in_place);
        EXPECT_EQ(drafter->ring_size(), kFakeDrafterRingSize);

        std::vector<int> generated = {3};
        std::optional<PassOutputs> last_dec;
        for (int w = 0; w < warmup_decodes; ++w) {
          ASSERT_OK_AND_ASSIGN(
              last_dec, h->RunBase("decode", 1, w, {generated[w]},
                                   absl::MakeConstSpan(generated.data(), w)));
          generated.push_back(last_dec->argmax_token);
        }
        ASSERT_OK(drafter->Prime(warmup_decodes, generated.back(),
                                 last_dec->DuplicateView()));

        // Run enough consecutive rounds to wrap the 6-slot drafter ring, cross
        // multiple 4-slot micro-blocks, and hit `k == 0` guard rounds cleanly.
        for (int r = 0; r < 6; ++r) {
          const int pos = static_cast<int>(generated.size()) - 1;
          const int pending = generated.back();
          const int want_k = ExpectedGuardedDrafts(pos, k + 1);
          ASSERT_OK_AND_ASSIGN(
              auto out,
              drafter->Draft(pos, pending, *h->state, nullptr, nullptr,
                             absl::MakeConstSpan(generated.data(), pos)));
          ASSERT_EQ(out.size(), 1);
          EXPECT_EQ(drafter->last_round_stats().drafted_tokens, want_k);
          EXPECT_EQ(drafter->last_round_stats().accepted_tokens, want_k);
          EXPECT_EQ(drafter->last_round_stats().emitted_tokens, want_k + 1);
          if (want_k == 0) saw_zero_draft_round = true;
          generated.insert(generated.end(), out[0].begin(), out[0].end());
        }

        const std::vector<int> expected =
            FakeBaseContinuation({3}, static_cast<int>(generated.size()) - 1);
        EXPECT_THAT(generated, ElementsAreArray(expected));
        EXPECT_THAT(h->copier.copy_calls(), Gt(0));
      }
      EXPECT_TRUE(saw_zero_draft_round);
    }
  }
}

TEST(StatefulMtpDrafterTest,
     PartialMissDrafterExercisesZeroGuardZeroAcceptAndPartialLosslessly) {
  for (bool kv_in_place : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "kv_in_place=" << kv_in_place);
    bool saw_zero_draft_guard = false;
    bool saw_zero_accept_with_drafts = false;
    bool saw_partial_accept = false;
    for (int warmup_decodes : {1, 2, 3}) {
      SCOPED_TRACE(::testing::Message() << "warmup_decodes=" << warmup_decodes);
      ASSERT_OK_AND_ASSIGN(auto h,
                           CreateHarness("fake_drafter_partial.tflite"));
      StatefulMtpDrafterOptions opts;
      opts.requested_draft_tokens = 3;
      opts.kv_in_place = kv_in_place;
      ASSERT_OK_AND_ASSIGN(auto drafter,
                           StatefulMtpDrafter::Create(h->MakeHost(), opts));

      std::vector<int> generated = {3};
      std::optional<PassOutputs> last_decode;
      for (int w = 0; w < warmup_decodes; ++w) {
        ASSERT_OK_AND_ASSIGN(
            last_decode, h->RunBase("decode", 1, w, {generated[w]},
                                    absl::MakeConstSpan(generated.data(), w)));
        generated.push_back(last_decode->argmax_token);
      }
      ASSERT_OK(drafter->Prime(warmup_decodes, generated.back(),
                               last_decode->DuplicateView()));

      for (int r = 0; r < 8; ++r) {
        const int pos = static_cast<int>(generated.size()) - 1;
        const int pending = generated.back();
        const int want_k = ExpectedGuardedDrafts(pos, 4);
        ASSERT_OK_AND_ASSIGN(
            auto out,
            drafter->Draft(pos, pending, *h->state, nullptr, nullptr,
                           absl::MakeConstSpan(generated.data(), pos)));
        const SpeculativeRoundStats& stats = drafter->last_round_stats();
        EXPECT_EQ(stats.drafted_tokens, want_k);
        EXPECT_EQ(stats.emitted_tokens, stats.accepted_tokens + 1);
        EXPECT_EQ(stats.lenient_accepted_tokens, 0);
        if (want_k == 0) saw_zero_draft_guard = true;
        if (want_k > 0 && stats.accepted_tokens == 0) {
          saw_zero_accept_with_drafts = true;
        }
        if (stats.accepted_tokens > 0 && stats.accepted_tokens < want_k) {
          saw_partial_accept = true;
        }
        generated.insert(generated.end(), out[0].begin(), out[0].end());
      }

      const std::vector<int> expected =
          FakeBaseContinuation({3}, static_cast<int>(generated.size()) - 1);
      EXPECT_THAT(generated, ElementsAreArray(expected));
    }
    EXPECT_TRUE(saw_zero_draft_guard);
    EXPECT_TRUE(saw_zero_accept_with_drafts);
    EXPECT_TRUE(saw_partial_accept);
  }
}

TEST(StatefulMtpDrafterTest,
     MicroBlockGuardRequiredAtW2AndRingVstepNeedsNoGuard) {
  auto run_pos2 = [&](std::string base_file, int requested_k, bool enable_guard,
                      int want_drafted_at_pos2) -> absl::StatusOr<int> {
    auto h_or = CreateHarness("fake_drafter_partial.tflite", base_file);
    if (!h_or.ok()) return h_or.status();
    auto h = *std::move(h_or);
    StatefulMtpDrafterOptions opts;
    opts.requested_draft_tokens = requested_k;
    opts.verifier_options.enable_ring_guard = enable_guard;
    auto d_or = StatefulMtpDrafter::Create(h->MakeHost(), opts);
    if (!d_or.ok()) return d_or.status();
    auto drafter = *std::move(d_or);

    std::vector<int> ctx = {3, 1};
    auto p0 = h->RunBase("prefill_8", kFakePrefillLength, 0, {ctx[0]}, {});
    if (!p0.ok()) return p0.status();
    auto d1 = h->RunBase("decode", 1, 1, {ctx[1]}, {ctx[0]});
    if (!d1.ok()) return d1.status();
    ctx.push_back(d1->argmax_token);
    if (auto s = drafter->Prime(2, ctx.back(), d1->DuplicateView()); !s.ok()) {
      return s;
    }

    // Round at s == R - 2 (pos 2): `input_pos = 1` triggers partial miss.
    auto r0 = drafter->Draft(2, ctx.back(), *h->state, nullptr, nullptr,
                             absl::MakeConstSpan(ctx.data(), 2));
    if (!r0.ok()) return r0.status();
    EXPECT_EQ(drafter->last_round_stats().drafted_tokens, want_drafted_at_pos2);
    EXPECT_EQ(drafter->last_round_stats().accepted_tokens, 0);
    ctx.push_back((*r0)[0][0]);

    // Next consecutive round at pos 3 completes block 0; returns pos 4 token.
    auto r1 = drafter->Draft(3, ctx.back(), *h->state, nullptr, nullptr,
                             absl::MakeConstSpan(ctx.data(), 3));
    if (!r1.ok()) return r1.status();
    return (*r1)[0][0];
  };

  const std::vector<int> expected = FakeBaseContinuation({3, 1}, 3);
  // Guard on at s == R - 2, W = 2: 0 drafts, stays primed, exact pos 4 token.
  EXPECT_THAT(run_pos2("fake_base.tflite", /*requested_k=*/1,
                       /*enable_guard=*/true, /*want_drafted_at_pos2=*/0),
              IsOkAndHolds(expected[4]));
  // Guard off at s == R - 2, W = 2: rejected draft wipes ring -> wrong token!
  ASSERT_OK_AND_ASSIGN(
      int unguarded_w2,
      run_pos2("fake_base.tflite", /*requested_k=*/1,
               /*enable_guard=*/false, /*want_drafted_at_pos2=*/1));
  EXPECT_THAT(unguarded_w2, Ne(expected[4]));

  // Ring-vstep variant needs no guard: full drafts at s == R - 2 stay exact.
  EXPECT_THAT(run_pos2("fake_base_ring_vstep.tflite", /*requested_k=*/1,
                       /*enable_guard=*/true, /*want_drafted_at_pos2=*/1),
              IsOkAndHolds(expected[4]));
  EXPECT_THAT(run_pos2("fake_base_ring_vstep.tflite", /*requested_k=*/3,
                       /*enable_guard=*/true, /*want_drafted_at_pos2=*/3),
              IsOkAndHolds(expected[4]));
}

TEST(StatefulMtpDrafterTest,
     PromptTailHandlesAdjacentNonAdjacentNegativeSentinelsAndReset) {
  const std::vector<int> prompt = {3, 1, 4, 1, 5, 9};
  // Adjacent prefill [0..4] + decode at 5 -> primes 5-row prompt tail + row 5.
  {
    ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_exact.tflite"));
    StatefulMtpDrafterOptions opts;
    opts.requested_draft_tokens = 2;
    ASSERT_OK_AND_ASSIGN(auto drafter,
                         StatefulMtpDrafter::Create(h->MakeHost(), opts));
    ASSERT_OK_AND_ASSIGN(PassOutputs pre,
                         h->RunBase("prefill_8", kFakePrefillLength, 0,
                                    absl::MakeConstSpan(prompt.data(), 5), {}));
    ASSERT_OK(drafter->OnPrefill(pre.DuplicateView(), /*start_step=*/0,
                                 absl::MakeConstSpan(prompt.data(), 5),
                                 prompt[5]));
    ASSERT_OK_AND_ASSIGN(PassOutputs dec,
                         h->RunBase("decode", 1, 5, {prompt[5]},
                                    absl::MakeConstSpan(prompt.data(), 5)));
    std::vector<int> generated = prompt;
    generated.push_back(dec.argmax_token);
    ASSERT_OK(drafter->Prime(6, generated.back(), dec.DuplicateView()));
    // Round at pos 6 (s=2, guarded k=0 -> emits 1), then pos 7 (s=3, k=2 -> 3).
    for (int r = 0; r < 2; ++r) {
      const int pos = static_cast<int>(generated.size()) - 1;
      ASSERT_OK_AND_ASSIGN(
          auto out,
          drafter->Draft(pos, generated.back(), *h->state, nullptr, nullptr,
                         absl::MakeConstSpan(generated.data(), pos)));
      generated.insert(generated.end(), out[0].begin(), out[0].end());
    }
    EXPECT_THAT(
        generated,
        ElementsAreArray(FakeBaseContinuation(
            prompt, static_cast<int>(generated.size() - prompt.size()))));

    const StatefulMtpDrafter::TimingStats stats = drafter->timing_stats();
    EXPECT_EQ(stats.prime_runs, 1);
    EXPECT_EQ(stats.step_runs, 4);
    EXPECT_EQ(stats.prompt_rows_primed, 5);
    EXPECT_EQ(stats.rollbacks, 1);
    EXPECT_GE(stats.rollback_time, absl::ZeroDuration());
    EXPECT_GE(stats.hidden_copy_time, absl::ZeroDuration());
    EXPECT_GE(stats.host_fill_time, absl::ZeroDuration());

    drafter->Reset();
    EXPECT_EQ(drafter->timing_stats().prime_runs, stats.prime_runs);
    EXPECT_EQ(drafter->timing_stats().step_runs, stats.step_runs);
    EXPECT_EQ(drafter->timing_stats().prompt_rows_primed,
              stats.prompt_rows_primed);
    EXPECT_EQ(drafter->timing_stats().rollbacks, stats.rollbacks);
    EXPECT_THAT(drafter->Draft(10, generated.back(), *h->state, nullptr,
                               nullptr, generated),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }

  // Negative multimodal sentinel in row_tokens degrades cleanly.
  {
    ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_exact.tflite"));
    StatefulMtpDrafterOptions opts;
    opts.requested_draft_tokens = 1;
    ASSERT_OK_AND_ASSIGN(auto drafter,
                         StatefulMtpDrafter::Create(h->MakeHost(), opts));
    ASSERT_OK_AND_ASSIGN(PassOutputs pre,
                         h->RunBase("prefill_8", kFakePrefillLength, 0,
                                    absl::MakeConstSpan(prompt.data(), 4), {}));
    const std::vector<int> with_sentinel = {3, -2, 4, 1};
    ASSERT_OK(drafter->OnPrefill(pre.DuplicateView(), /*start_step=*/0,
                                 with_sentinel, prompt[4]));
    ASSERT_OK_AND_ASSIGN(PassOutputs dec,
                         h->RunBase("decode", 1, 4, {prompt[4]},
                                    absl::MakeConstSpan(prompt.data(), 4)));
    ASSERT_OK(drafter->Prime(5, dec.argmax_token, dec.DuplicateView()));
    std::vector<int> prefix(prompt.begin(), prompt.begin() + 5);
    prefix.push_back(dec.argmax_token);
    ASSERT_OK_AND_ASSIGN(
        auto out,
        drafter->Draft(5, dec.argmax_token, *h->state, nullptr, nullptr,
                       absl::MakeConstSpan(prefix.data(), 5)));
    EXPECT_EQ(out[0].size(), 2);
    EXPECT_EQ(out[0][0], FakeBaseNextToken(prefix));
  }

  // Non-adjacent prefill (start_step + rows != position - 1) is skipped safely.
  {
    ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_exact.tflite"));
    StatefulMtpDrafterOptions opts;
    opts.requested_draft_tokens = 1;
    ASSERT_OK_AND_ASSIGN(auto drafter,
                         StatefulMtpDrafter::Create(h->MakeHost(), opts));
    ASSERT_OK_AND_ASSIGN(PassOutputs pre,
                         h->RunBase("prefill_8", kFakePrefillLength, 0,
                                    absl::MakeConstSpan(prompt.data(), 2), {}));
    ASSERT_OK(drafter->OnPrefill(pre.DuplicateView(), /*start_step=*/0,
                                 absl::MakeConstSpan(prompt.data(), 2),
                                 prompt[2]));
    ASSERT_OK_AND_ASSIGN(PassOutputs d2,
                         h->RunBase("decode", 1, 2, {prompt[2]},
                                    absl::MakeConstSpan(prompt.data(), 2)));
    ASSERT_OK_AND_ASSIGN(PassOutputs d3,
                         h->RunBase("decode", 1, 3, {prompt[3]},
                                    absl::MakeConstSpan(prompt.data(), 3)));
    std::vector<int> prefix(prompt.begin(), prompt.begin() + 4);
    prefix.push_back(d3.argmax_token);
    ASSERT_OK(drafter->Prime(4, d3.argmax_token, d3.DuplicateView()));
    ASSERT_OK_AND_ASSIGN(
        auto out,
        drafter->Draft(4, d3.argmax_token, *h->state, nullptr, nullptr,
                       absl::MakeConstSpan(prefix.data(), 4)));
    EXPECT_EQ(out[0].size(), 2);
    EXPECT_EQ(out[0][0], FakeBaseNextToken(prefix));
  }
}

TEST(StatefulMtpDrafterTest, OptionalMtpPrimeFallsBackToMtpStep) {
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_no_prime.tflite"));
  StatefulMtpDrafterOptions opts;
  opts.requested_draft_tokens = 3;
  ASSERT_OK_AND_ASSIGN(auto drafter,
                       StatefulMtpDrafter::Create(h->MakeHost(), opts));
  EXPECT_EQ(drafter->prime_rows(), 0);

  const std::vector<int> prompt = {3, 1, 4, 1};
  ASSERT_OK_AND_ASSIGN(PassOutputs pre,
                       h->RunBase("prefill_8", kFakePrefillLength, 0,
                                  absl::MakeConstSpan(prompt.data(), 3), {}));
  ASSERT_OK(drafter->OnPrefill(pre.DuplicateView(), /*start_step=*/0,
                               absl::MakeConstSpan(prompt.data(), 3),
                               prompt[3]));
  ASSERT_OK_AND_ASSIGN(PassOutputs dec,
                       h->RunBase("decode", 1, 3, {prompt[3]},
                                  absl::MakeConstSpan(prompt.data(), 3)));
  std::vector<int> generated = prompt;
  generated.push_back(dec.argmax_token);
  ASSERT_OK(drafter->Prime(4, generated.back(), dec.DuplicateView()));

  for (int r = 0; r < 5; ++r) {
    const int pos = static_cast<int>(generated.size()) - 1;
    const int want_k = ExpectedGuardedDrafts(pos, 4);
    ASSERT_OK_AND_ASSIGN(
        auto out,
        drafter->Draft(pos, generated.back(), *h->state, nullptr, nullptr,
                       absl::MakeConstSpan(generated.data(), pos)));
    EXPECT_EQ(drafter->last_round_stats().drafted_tokens, want_k);
    EXPECT_EQ(drafter->last_round_stats().accepted_tokens, want_k);
    generated.insert(generated.end(), out[0].begin(), out[0].end());
  }
  EXPECT_THAT(generated,
              ElementsAreArray(FakeBaseContinuation(
                  prompt, static_cast<int>(generated.size() - prompt.size()))));
  const StatefulMtpDrafter::TimingStats stats = drafter->timing_stats();
  EXPECT_EQ(stats.prime_runs, 0);
  EXPECT_GT(stats.step_runs, 0);
  EXPECT_EQ(stats.prompt_rows_primed, 3);
  EXPECT_GE(stats.hidden_copy_time, absl::ZeroDuration());
  EXPECT_GE(stats.host_fill_time, absl::ZeroDuration());
}

TEST(StatefulMtpDrafterTest, ConstrainedDecodingSeededTopPAndLenience) {
  // 1. Constrained decoding across consecutive rounds (including k == 0 guard).
  {
    ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_exact.tflite"));
    StatefulMtpDrafterOptions opts;
    opts.requested_draft_tokens = 2;
    ASSERT_OK_AND_ASSIGN(auto drafter,
                         StatefulMtpDrafter::Create(h->MakeHost(), opts));

    const std::vector<int> forced = {15, 16, 17, 18, 19, 20, 21};
    FakeConstraint constraint(forced, kFakeVocabSize);
    ASSERT_OK_AND_ASSIGN(auto decoder,
                         ConstrainedDecoder::CreateForHost(&constraint));

    ASSERT_OK_AND_ASSIGN(PassOutputs d0, h->RunBase("decode", 1, 0, {3}, {}));
    std::vector<int> generated = {3, forced[0]};
    ASSERT_OK(drafter->Prime(1, forced[0], d0.DuplicateView()));
    for (int r = 0; r < 3; ++r) {
      const int pos = static_cast<int>(generated.size()) - 1;
      ASSERT_OK_AND_ASSIGN(
          auto out, drafter->Draft(pos, generated.back(), *h->state, nullptr,
                                   decoder.get(),
                                   absl::MakeConstSpan(generated.data(), pos)));
      generated.insert(generated.end(), out[0].begin(), out[0].end());
    }
    for (size_t i = 1; i < generated.size(); ++i) {
      EXPECT_EQ(generated[i], forced[i - 1]) << "at index " << i;
    }
  }

  // 2. Seeded top-p requires RNG and rolls back cleanly; lenience accepts
  // mismatched drafts when enabled.
  {
    ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_partial.tflite"));
    StatefulMtpDrafterOptions opts;
    opts.requested_draft_tokens = 2;
    ASSERT_OK_AND_ASSIGN(auto drafter,
                         StatefulMtpDrafter::Create(h->MakeHost(), opts));

    EXPECT_THAT(drafter->SetLenience(-0.1f),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(drafter->SetLenience(1.5f),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(drafter->SetLenience(std::numeric_limits<float>::quiet_NaN()),
                StatusIs(absl::StatusCode::kInvalidArgument));

    ASSERT_OK_AND_ASSIGN(PassOutputs d0, h->RunBase("decode", 1, 0, {3}, {}));
    ASSERT_OK(drafter->Prime(1, d0.argmax_token, d0.DuplicateView()));

    ASSERT_OK(drafter->UpdateVerifierSamplerConfig(TopPSamplerParams(11)));
    EXPECT_THAT(
        drafter->Draft(1, d0.argmax_token, *h->state, nullptr, nullptr, {3}),
        StatusIs(absl::StatusCode::kFailedPrecondition));

    RandomState rng = RandomState::FromSeed(11);
    ASSERT_OK_AND_ASSIGN(
        auto sampled_out,
        drafter->Draft(1, d0.argmax_token, *h->state, &rng, nullptr, {3}));
    std::vector<int> prefix = {3, d0.argmax_token};
    prefix.insert(prefix.end(), sampled_out[0].begin(), sampled_out[0].end());
    const int next_pos = static_cast<int>(prefix.size()) - 1;
    ASSERT_OK_AND_ASSIGN(
        PassOutputs follow,
        h->RunBase("decode", 1, next_pos, {prefix.back()},
                   absl::MakeConstSpan(prefix.data(), next_pos)));
    EXPECT_EQ(follow.argmax_token, FakeBaseNextToken(prefix));

    // Lenience = 1.0 accepts mismatched draft at pos 4 (s=0, k=2, input_pos
    // 3=hit, 4=miss).
    ASSERT_OK_AND_ASSIGN(auto hl, CreateHarness("fake_drafter_partial.tflite"));
    ASSERT_OK_AND_ASSIGN(auto dl,
                         StatefulMtpDrafter::Create(hl->MakeHost(), opts));
    ASSERT_OK(dl->SetLenience(1.0f));
    EXPECT_FLOAT_EQ(dl->lenience(), 1.0f);
    std::vector<int> lctx = {3};
    std::optional<PassOutputs> last_dec;
    for (int p = 0; p < 4; ++p) {
      ASSERT_OK_AND_ASSIGN(last_dec,
                           hl->RunBase("decode", 1, p, {lctx[p]},
                                       absl::MakeConstSpan(lctx.data(), p)));
      lctx.push_back(last_dec->argmax_token);
    }
    ASSERT_OK(dl->Prime(4, lctx.back(), last_dec->DuplicateView()));
    EXPECT_THAT(dl->Draft(4, lctx.back(), *hl->state, nullptr, nullptr,
                          absl::MakeConstSpan(lctx.data(), 4)),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    RandomState lrng = RandomState::FromSeed(5);
    ASSERT_OK_AND_ASSIGN(auto lout,
                         dl->Draft(4, lctx.back(), *hl->state, &lrng, nullptr,
                                   absl::MakeConstSpan(lctx.data(), 4)));
    EXPECT_EQ(dl->last_round_stats().drafted_tokens, 2);
    EXPECT_EQ(dl->last_round_stats().accepted_tokens, 2);
    EXPECT_EQ(dl->last_round_stats().lenient_accepted_tokens, 1);
    EXPECT_EQ(lout[0].size(), 3);
  }
}

TEST(StatefulMtpDrafterTest, SurvivesSwappedHostStateAfterReset) {
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_exact.tflite"));
  StatefulMtpDrafterOptions opts;
  opts.requested_draft_tokens = 1;
  ASSERT_OK_AND_ASSIGN(auto drafter,
                       StatefulMtpDrafter::Create(h->MakeHost(), opts));

  std::vector<int> generated = {3};
  ASSERT_OK_AND_ASSIGN(PassOutputs d0,
                       h->RunBase("decode", 1, 0, {generated[0]}, {}));
  generated.push_back(d0.argmax_token);
  ASSERT_OK(drafter->Prime(1, generated.back(), d0.DuplicateView()));
  ASSERT_OK_AND_ASSIGN(auto r0, drafter->Draft(1, generated.back(), *h->state,
                                               nullptr, nullptr, {3}));
  generated.insert(generated.end(), r0[0].begin(), r0[0].end());

  // Clone the host-memory state, destroy the original `LitertState`, reset the
  // drafter, re-prime via a plain decode on the cloned state, and run a round.
  ASSERT_OK_AND_ASSIGN(auto cloned_iface, h->state->DeepCopy());
  h->state.reset(static_cast<LitertState*>(cloned_iface.release()));
  drafter->Reset();

  const int p3 = static_cast<int>(generated.size()) - 1;
  ASSERT_OK_AND_ASSIGN(PassOutputs d3,
                       h->RunBase("decode", 1, p3, {generated.back()},
                                  absl::MakeConstSpan(generated.data(), p3)));
  generated.push_back(d3.argmax_token);
  const int p4 = static_cast<int>(generated.size()) - 1;
  ASSERT_OK(drafter->Prime(p4, generated.back(), d3.DuplicateView()));
  ASSERT_OK_AND_ASSIGN(
      auto r1, drafter->Draft(p4, generated.back(), *h->state, nullptr, nullptr,
                              absl::MakeConstSpan(generated.data(), p4)));
  generated.insert(generated.end(), r1[0].begin(), r1[0].end());
  EXPECT_THAT(generated, ElementsAreArray(FakeBaseContinuation(
                             {3}, static_cast<int>(generated.size()) - 1)));
}

TEST(StatefulMtpDrafterTest,
     CheckDrafterKvBufferCompatibilityCoversStepAndOptionalPrime) {
  constexpr TensorBufferType kHost = TensorBufferType::kHostMemory;
  constexpr TensorBufferType kDevice = static_cast<TensorBufferType>(101);

  const std::vector<TensorBufferType> host_only = {kHost};
  const std::vector<TensorBufferType> device_and_host = {kDevice, kHost};
  const std::vector<TensorBufferType> empty;

  // Host-memory drafter KV buffers pass trivially with or without `mtp_prime`.
  const std::vector<DrafterKvBufferCheck> host_checks = {
      DrafterKvBufferCheck{
          .tensor_name = "mtp_kv_k",
          .kv_type = kHost,
          .step_input_supported_types = host_only,
          .step_output_supported_types = host_only,
          .prime_input_supported_types = host_only,
          .prime_output_supported_types = host_only,
      },
      DrafterKvBufferCheck{
          .tensor_name = "mtp_kv_v",
          .kv_type = kHost,
          .step_input_supported_types = host_only,
          .step_output_supported_types = host_only,
          .prime_input_supported_types = empty,
          .prime_output_supported_types = empty,
      },
  };
  EXPECT_THAT(
      CheckDrafterKvBufferCompatibility(host_checks, /*has_prime=*/true),
      IsOk());
  EXPECT_THAT(
      CheckDrafterKvBufferCompatibility(host_checks, /*has_prime=*/false),
      IsOk());

  // Device KV buffers listed in all `mtp_step` and `mtp_prime` slots pass.
  const std::vector<DrafterKvBufferCheck> all_device = {
      DrafterKvBufferCheck{
          .tensor_name = "mtp_kv_k",
          .kv_type = kDevice,
          .step_input_supported_types = device_and_host,
          .step_output_supported_types = device_and_host,
          .prime_input_supported_types = device_and_host,
          .prime_output_supported_types = device_and_host,
      },
      DrafterKvBufferCheck{
          .tensor_name = "mtp_kv_v",
          .kv_type = kDevice,
          .step_input_supported_types = device_and_host,
          .step_output_supported_types = device_and_host,
          .prime_input_supported_types = device_and_host,
          .prime_output_supported_types = device_and_host,
      },
  };
  EXPECT_THAT(CheckDrafterKvBufferCompatibility(all_device, /*has_prime=*/true),
              IsOk());

  // Absent `mtp_prime` ignores prime spans and passes when `mtp_step` matches.
  const std::vector<DrafterKvBufferCheck> no_prime_device = {
      DrafterKvBufferCheck{
          .tensor_name = "mtp_kv_k",
          .kv_type = kDevice,
          .step_input_supported_types = device_and_host,
          .step_output_supported_types = device_and_host,
          .prime_input_supported_types = empty,
          .prime_output_supported_types = empty,
      },
  };
  EXPECT_THAT(
      CheckDrafterKvBufferCompatibility(no_prime_device, /*has_prime=*/false),
      IsOk());

  // `mtp_step` output mismatch fails with exact count and first tensor, both
  // with and without `mtp_prime`.
  const std::vector<DrafterKvBufferCheck> step_out_mismatch = {
      DrafterKvBufferCheck{
          .tensor_name = "mtp_kv_k",
          .kv_type = kDevice,
          .step_input_supported_types = device_and_host,
          .step_output_supported_types = device_and_host,
          .prime_input_supported_types = device_and_host,
          .prime_output_supported_types = device_and_host,
      },
      DrafterKvBufferCheck{
          .tensor_name = "mtp_kv_v",
          .kv_type = kDevice,
          .step_input_supported_types = device_and_host,
          .step_output_supported_types = host_only,
          .prime_input_supported_types = host_only,
          .prime_output_supported_types = host_only,
      },
  };
  for (bool has_prime : {false, true}) {
    EXPECT_THAT(CheckDrafterKvBufferCompatibility(step_out_mismatch, has_prime),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         AllOf(HasSubstr("mtp_step"),
                               HasSubstr("1 incompatible state tensor"),
                               HasSubstr("first: mtp_kv_v"),
                               HasSubstr("the installed NVIDIA compiler plugin "
                                         "runs these states on the CPU in "
                                         "mtp_step"),
                               HasSubstr("--speculative_decoding=off"))));
  }

  // `mtp_prime` input mismatch fails naming `mtp_prime` and exact count.
  const std::vector<DrafterKvBufferCheck> prime_in_mismatch = {
      DrafterKvBufferCheck{
          .tensor_name = "mtp_kv_k",
          .kv_type = kDevice,
          .step_input_supported_types = device_and_host,
          .step_output_supported_types = device_and_host,
          .prime_input_supported_types = host_only,
          .prime_output_supported_types = device_and_host,
      },
      DrafterKvBufferCheck{
          .tensor_name = "mtp_kv_v",
          .kv_type = kDevice,
          .step_input_supported_types = device_and_host,
          .step_output_supported_types = device_and_host,
          .prime_input_supported_types = host_only,
          .prime_output_supported_types = device_and_host,
      },
  };
  EXPECT_THAT(
      CheckDrafterKvBufferCompatibility(prime_in_mismatch, /*has_prime=*/true),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr("mtp_prime"),
                     HasSubstr("2 incompatible state tensor"),
                     HasSubstr("first: mtp_kv_k"),
                     HasSubstr("the installed NVIDIA compiler plugin runs "
                               "these states on the CPU in mtp_prime"),
                     HasSubstr("--speculative_decoding=off"))));

  // `mtp_prime` output mismatch fails naming `mtp_prime` and first tensor.
  const std::vector<DrafterKvBufferCheck> prime_out_mismatch = {
      DrafterKvBufferCheck{
          .tensor_name = "mtp_kv_k",
          .kv_type = kDevice,
          .step_input_supported_types = device_and_host,
          .step_output_supported_types = device_and_host,
          .prime_input_supported_types = device_and_host,
          .prime_output_supported_types = device_and_host,
      },
      DrafterKvBufferCheck{
          .tensor_name = "mtp_kv_v",
          .kv_type = kDevice,
          .step_input_supported_types = device_and_host,
          .step_output_supported_types = device_and_host,
          .prime_input_supported_types = device_and_host,
          .prime_output_supported_types = host_only,
      },
  };
  EXPECT_THAT(
      CheckDrafterKvBufferCompatibility(prime_out_mismatch, /*has_prime=*/true),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr("mtp_prime"),
                     HasSubstr("1 incompatible state tensor"),
                     HasSubstr("first: mtp_kv_v"),
                     HasSubstr("--speculative_decoding=off"))));
}

TEST(StatefulMtpDrafterTest, PositionalDrafterCapabilityMatchesRingGuard) {
  for (int requested_k : {1, 2, 3}) {
    for (bool enable_guard : {true, false}) {
      SCOPED_TRACE(::testing::Message()
                   << "K=" << requested_k << " guard=" << enable_guard);
      ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_exact.tflite"));
      StatefulMtpDrafterOptions opts;
      opts.requested_draft_tokens = requested_k;
      opts.verifier_options.enable_ring_guard = enable_guard;
      ASSERT_OK_AND_ASSIGN(auto drafter,
                           StatefulMtpDrafter::Create(h->MakeHost(), opts));
      SpeculativeDrafter* base_ptr = drafter.get();
      auto* pos_drafter = dynamic_cast<PositionalDrafter*>(base_ptr);
      ASSERT_NE(pos_drafter, nullptr);

      EXPECT_EQ(pos_drafter->MaxDraftTokensAt(-1), 0);
      for (int pos = 0; pos < 12; ++pos) {
        const int expected = enable_guard
                                 ? ExpectedGuardedDrafts(pos, requested_k + 1)
                                 : requested_k;
        EXPECT_EQ(pos_drafter->MaxDraftTokensAt(pos), expected)
            << "pos=" << pos;
      }
    }
  }
}

TEST(StatefulMtpDrafterTest, ContiguousPrimeFitsInSinglePrimeAfterRound) {
  // After a verify round whose rows + decode row fit in one `mtp_prime`:
  // single 2-entry copy, one `mtp_prime`, zero `mtp_step`, ring kept, and
  // subsequent K=2 round reads `prime_->outputs["projected"][last]`.
  const std::vector<int> prompt = {3, 1, 4, 1, 5, 9, 2};
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_exact.tflite"));
  StatefulMtpDrafterOptions opts;
  opts.requested_draft_tokens = 2;
  ASSERT_OK_AND_ASSIGN(auto drafter,
                       StatefulMtpDrafter::Create(h->MakeHost(), opts));
  ASSERT_OK_AND_ASSIGN(PassOutputs pre,
                       h->RunBase("prefill_8", kFakePrefillLength, 0,
                                  absl::MakeConstSpan(prompt.data(), 6), {}));
  ASSERT_OK(drafter->OnPrefill(pre.DuplicateView(), /*start_step=*/0,
                               absl::MakeConstSpan(prompt.data(), 6),
                               prompt[6]));
  ASSERT_OK_AND_ASSIGN(PassOutputs dec6,
                       h->RunBase("decode", 1, 6, {prompt[6]},
                                  absl::MakeConstSpan(prompt.data(), 6)));
  std::vector<int> generated = prompt;
  generated.push_back(dec6.argmax_token);
  ASSERT_OK(drafter->Prime(7, generated.back(), dec6.DuplicateView()));

  // Round at pos 7 (s=3, K=2) emits 3 tokens -> pending verify rows [7, 8, 9]
  // ending at 9; next pending position is 10 (s=2, MaxDraftTokensAt == 0).
  ASSERT_OK_AND_ASSIGN(
      auto r0, drafter->Draft(7, generated.back(), *h->state, nullptr, nullptr,
                              absl::MakeConstSpan(generated.data(), 7)));
  ASSERT_EQ(r0[0].size(), 3);
  generated.insert(generated.end(), r0[0].begin(), r0[0].end());
  ASSERT_EQ(drafter->MaxDraftTokensAt(10), 0);

  ASSERT_OK_AND_ASSIGN(PassOutputs dec10,
                       h->RunBase("decode", 1, 10, {generated.back()},
                                  absl::MakeConstSpan(generated.data(), 10)));
  generated.push_back(dec10.argmax_token);

  h->copier.ResetCounts();
  const StatefulMtpDrafter::TimingStats before = drafter->timing_stats();
  ASSERT_OK(drafter->Prime(11, generated.back(), dec10.DuplicateView()));
  const StatefulMtpDrafter::TimingStats after = drafter->timing_stats();

  EXPECT_EQ(h->copier.copy_calls(), 1);
  EXPECT_EQ(h->copier.total_entries(), 2);
  EXPECT_EQ(after.prime_runs, before.prime_runs + 1);
  EXPECT_EQ(after.step_runs, before.step_runs);
  // Slots for 5 and 6 (from before the round) remain intact alongside 7..10.
  EXPECT_THAT(drafter->slot_positions(), ElementsAre(6, 7, 8, 9, 10, 5));

  // Subsequent K=2 round at pos 11 consumes
  // `prime_->outputs["projected"][3]`.
  ASSERT_OK_AND_ASSIGN(
      auto r1, drafter->Draft(11, generated.back(), *h->state, nullptr, nullptr,
                              absl::MakeConstSpan(generated.data(), 11)));
  EXPECT_EQ(drafter->last_round_stats().drafted_tokens, 2);
  EXPECT_EQ(drafter->last_round_stats().accepted_tokens, 2);
  generated.insert(generated.end(), r1[0].begin(), r1[0].end());
  EXPECT_THAT(generated,
              ElementsAreArray(FakeBaseContinuation(
                  prompt, static_cast<int>(generated.size() - prompt.size()))));
}

TEST(StatefulMtpDrafterTest, ContiguousPrimeChunksWhenRowsExceedPrimeWidth) {
  // After a verify round whose rows + decode row exceed `prime_rows()`
  // (K=3 full accept: 4 verify rows + 1 decode row = 5 > 4): chunks into
  // one `mtp_prime` (4 rows) + one `mtp_step` (1 row), keeping ring slots.
  const std::vector<int> prompt = {3, 1, 4, 1, 5, 9, 2};
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_exact.tflite"));
  StatefulMtpDrafterOptions opts;
  opts.requested_draft_tokens = 3;
  ASSERT_OK_AND_ASSIGN(auto drafter,
                       StatefulMtpDrafter::Create(h->MakeHost(), opts));
  ASSERT_OK_AND_ASSIGN(PassOutputs pre,
                       h->RunBase("prefill_8", kFakePrefillLength, 0,
                                  absl::MakeConstSpan(prompt.data(), 6), {}));
  ASSERT_OK(drafter->OnPrefill(pre.DuplicateView(), /*start_step=*/0,
                               absl::MakeConstSpan(prompt.data(), 6),
                               prompt[6]));
  ASSERT_OK_AND_ASSIGN(PassOutputs dec6,
                       h->RunBase("decode", 1, 6, {prompt[6]},
                                  absl::MakeConstSpan(prompt.data(), 6)));
  std::vector<int> generated = prompt;
  generated.push_back(dec6.argmax_token);
  ASSERT_OK(drafter->Prime(7, generated.back(), dec6.DuplicateView()));

  // Round at pos 7 (s=3, K=3) accepts all 3 -> pending verify rows [7..10].
  ASSERT_OK_AND_ASSIGN(
      auto r0, drafter->Draft(7, generated.back(), *h->state, nullptr, nullptr,
                              absl::MakeConstSpan(generated.data(), 7)));
  ASSERT_EQ(r0[0].size(), 4);
  generated.insert(generated.end(), r0[0].begin(), r0[0].end());

  ASSERT_OK_AND_ASSIGN(PassOutputs dec11,
                       h->RunBase("decode", 1, 11, {generated.back()},
                                  absl::MakeConstSpan(generated.data(), 11)));
  generated.push_back(dec11.argmax_token);

  h->copier.ResetCounts();
  const StatefulMtpDrafter::TimingStats before = drafter->timing_stats();
  ASSERT_OK(drafter->Prime(12, generated.back(), dec11.DuplicateView()));
  const StatefulMtpDrafter::TimingStats after = drafter->timing_stats();

  EXPECT_EQ(h->copier.copy_calls(), 2);
  EXPECT_EQ(h->copier.total_entries(), 2);
  EXPECT_EQ(after.prime_runs, before.prime_runs + 1);
  EXPECT_EQ(after.step_runs, before.step_runs + 1);
  // Slot 0 still holds pos 6 from before the round alongside 7..11.
  EXPECT_THAT(drafter->slot_positions(), ElementsAre(6, 7, 8, 9, 10, 11));

  ASSERT_OK_AND_ASSIGN(
      auto r1, drafter->Draft(12, generated.back(), *h->state, nullptr, nullptr,
                              absl::MakeConstSpan(generated.data(), 12)));
  EXPECT_EQ(drafter->last_round_stats().drafted_tokens, 2);
  EXPECT_EQ(drafter->last_round_stats().accepted_tokens, 2);
  generated.insert(generated.end(), r1[0].begin(), r1[0].end());
  EXPECT_THAT(generated,
              ElementsAreArray(FakeBaseContinuation(
                  prompt, static_cast<int>(generated.size() - prompt.size()))));
}

TEST(StatefulMtpDrafterTest, ContiguousPrimeWithoutPrimeSignatureUsesSteps) {
  // After a verify round without `mtp_prime`: runs `num_rows + 1` `mtp_step`
  // calls while keeping ring slots intact.
  const std::vector<int> prompt = {3, 1, 4, 1};
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_no_prime.tflite"));
  StatefulMtpDrafterOptions opts;
  opts.requested_draft_tokens = 1;
  ASSERT_OK_AND_ASSIGN(auto drafter,
                       StatefulMtpDrafter::Create(h->MakeHost(), opts));
  ASSERT_OK_AND_ASSIGN(PassOutputs pre,
                       h->RunBase("prefill_8", kFakePrefillLength, 0,
                                  absl::MakeConstSpan(prompt.data(), 3), {}));
  ASSERT_OK(drafter->OnPrefill(pre.DuplicateView(), /*start_step=*/0,
                               absl::MakeConstSpan(prompt.data(), 3),
                               prompt[3]));
  ASSERT_OK_AND_ASSIGN(PassOutputs dec3,
                       h->RunBase("decode", 1, 3, {prompt[3]},
                                  absl::MakeConstSpan(prompt.data(), 3)));
  std::vector<int> generated = prompt;
  generated.push_back(dec3.argmax_token);
  ASSERT_OK(drafter->Prime(4, generated.back(), dec3.DuplicateView()));

  // Round at pos 4 (K=1) emits 2 rows [4, 5]; next pos 6 is zero-draft.
  ASSERT_OK_AND_ASSIGN(
      auto r0, drafter->Draft(4, generated.back(), *h->state, nullptr, nullptr,
                              absl::MakeConstSpan(generated.data(), 4)));
  ASSERT_EQ(r0[0].size(), 2);
  generated.insert(generated.end(), r0[0].begin(), r0[0].end());
  ASSERT_EQ(drafter->MaxDraftTokensAt(6), 0);

  ASSERT_OK_AND_ASSIGN(PassOutputs dec6,
                       h->RunBase("decode", 1, 6, {generated.back()},
                                  absl::MakeConstSpan(generated.data(), 6)));
  generated.push_back(dec6.argmax_token);

  const StatefulMtpDrafter::TimingStats before = drafter->timing_stats();
  ASSERT_OK(drafter->Prime(7, generated.back(), dec6.DuplicateView()));
  const StatefulMtpDrafter::TimingStats after = drafter->timing_stats();

  EXPECT_EQ(after.prime_runs, 0);
  EXPECT_EQ(after.step_runs, before.step_runs + 3);
  EXPECT_THAT(drafter->slot_positions(), ElementsAre(6, 1, 2, 3, 4, 5));

  ASSERT_OK_AND_ASSIGN(
      auto r1, drafter->Draft(7, generated.back(), *h->state, nullptr, nullptr,
                              absl::MakeConstSpan(generated.data(), 7)));
  EXPECT_EQ(drafter->last_round_stats().drafted_tokens, 1);
  EXPECT_EQ(drafter->last_round_stats().accepted_tokens, 1);
  generated.insert(generated.end(), r1[0].begin(), r1[0].end());
  EXPECT_THAT(generated,
              ElementsAreArray(FakeBaseContinuation(
                  prompt, static_cast<int>(generated.size() - prompt.size()))));
}

TEST(StatefulMtpDrafterTest, ContiguousPrimeAfterPrimePreservesRingSlots) {
  // Contiguous after an earlier `Prime()` (including back-to-back): runs
  // one `mtp_step` per plain decode without clearing existing ring slots.
  const std::vector<int> prompt = {3, 1, 4, 1, 5, 9};
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_exact.tflite"));
  StatefulMtpDrafterOptions opts;
  opts.requested_draft_tokens = 2;
  ASSERT_OK_AND_ASSIGN(auto drafter,
                       StatefulMtpDrafter::Create(h->MakeHost(), opts));
  ASSERT_OK_AND_ASSIGN(PassOutputs pre,
                       h->RunBase("prefill_8", kFakePrefillLength, 0,
                                  absl::MakeConstSpan(prompt.data(), 5), {}));
  ASSERT_OK(drafter->OnPrefill(pre.DuplicateView(), /*start_step=*/0,
                               absl::MakeConstSpan(prompt.data(), 5),
                               prompt[5]));
  ASSERT_OK_AND_ASSIGN(PassOutputs dec5,
                       h->RunBase("decode", 1, 5, {prompt[5]},
                                  absl::MakeConstSpan(prompt.data(), 5)));
  std::vector<int> generated = prompt;
  generated.push_back(dec5.argmax_token);
  ASSERT_OK(drafter->Prime(6, generated.back(), dec5.DuplicateView()));
  ASSERT_THAT(drafter->slot_positions(), ElementsAre(0, 1, 2, 3, 4, 5));
  ASSERT_EQ(drafter->MaxDraftTokensAt(6), 0);

  ASSERT_OK_AND_ASSIGN(PassOutputs dec6,
                       h->RunBase("decode", 1, 6, {generated.back()},
                                  absl::MakeConstSpan(generated.data(), 6)));
  generated.push_back(dec6.argmax_token);
  h->copier.ResetCounts();
  const StatefulMtpDrafter::TimingStats before6 = drafter->timing_stats();
  ASSERT_OK(drafter->Prime(7, generated.back(), dec6.DuplicateView()));
  const StatefulMtpDrafter::TimingStats after6 = drafter->timing_stats();
  EXPECT_EQ(h->copier.copy_calls(), 1);
  EXPECT_EQ(h->copier.total_entries(), 1);
  EXPECT_EQ(after6.prime_runs, before6.prime_runs);
  EXPECT_EQ(after6.step_runs, before6.step_runs + 1);
  EXPECT_THAT(drafter->slot_positions(), ElementsAre(6, 1, 2, 3, 4, 5));

  // A second consecutive contiguous `Prime()` also preserves ring slots.
  ASSERT_OK_AND_ASSIGN(PassOutputs dec7,
                       h->RunBase("decode", 1, 7, {generated.back()},
                                  absl::MakeConstSpan(generated.data(), 7)));
  generated.push_back(dec7.argmax_token);
  ASSERT_OK(drafter->Prime(8, generated.back(), dec7.DuplicateView()));
  EXPECT_THAT(drafter->slot_positions(), ElementsAre(6, 7, 2, 3, 4, 5));

  ASSERT_OK_AND_ASSIGN(
      auto r0, drafter->Draft(8, generated.back(), *h->state, nullptr, nullptr,
                              absl::MakeConstSpan(generated.data(), 8)));
  EXPECT_EQ(drafter->last_round_stats().drafted_tokens, 2);
  EXPECT_EQ(drafter->last_round_stats().accepted_tokens, 2);
  generated.insert(generated.end(), r0[0].begin(), r0[0].end());
  EXPECT_THAT(generated,
              ElementsAreArray(FakeBaseContinuation(
                  prompt, static_cast<int>(generated.size() - prompt.size()))));
}

TEST(StatefulMtpDrafterTest, NonContiguousPrimeClearsRingAndRestartsCleanly) {
  // Non-contiguous `Prime()` (after an earlier `Prime()` AND after a verify
  // round) falls back to starting over and clears old ring slots.
  const std::vector<int> prompt = {3, 1, 4, 1, 5, 9};
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness("fake_drafter_exact.tflite"));
  StatefulMtpDrafterOptions opts;
  opts.requested_draft_tokens = 2;
  ASSERT_OK_AND_ASSIGN(auto drafter,
                       StatefulMtpDrafter::Create(h->MakeHost(), opts));
  ASSERT_OK_AND_ASSIGN(PassOutputs pre,
                       h->RunBase("prefill_8", kFakePrefillLength, 0,
                                  absl::MakeConstSpan(prompt.data(), 5), {}));
  ASSERT_OK(drafter->OnPrefill(pre.DuplicateView(), /*start_step=*/0,
                               absl::MakeConstSpan(prompt.data(), 5),
                               prompt[5]));
  ASSERT_OK_AND_ASSIGN(PassOutputs dec5,
                       h->RunBase("decode", 1, 5, {prompt[5]},
                                  absl::MakeConstSpan(prompt.data(), 5)));
  std::vector<int> generated = prompt;
  generated.push_back(dec5.argmax_token);
  ASSERT_OK(drafter->Prime(6, generated.back(), dec5.DuplicateView()));

  // Skip pos 6 and prime directly at pos 8 (decode row 7) -> clears ring.
  ASSERT_OK_AND_ASSIGN(PassOutputs dec6,
                       h->RunBase("decode", 1, 6, {generated.back()},
                                  absl::MakeConstSpan(generated.data(), 6)));
  generated.push_back(dec6.argmax_token);
  ASSERT_OK_AND_ASSIGN(PassOutputs dec7,
                       h->RunBase("decode", 1, 7, {generated.back()},
                                  absl::MakeConstSpan(generated.data(), 7)));
  generated.push_back(dec7.argmax_token);
  ASSERT_OK(drafter->Prime(8, generated.back(), dec7.DuplicateView()));
  EXPECT_THAT(drafter->slot_positions(), ElementsAre(-1, 7, -1, -1, -1, -1));

  // Verify round at pos 8 emits 3 rows [8, 9, 10] -> pending ends at 10.
  ASSERT_OK_AND_ASSIGN(
      auto r0, drafter->Draft(8, generated.back(), *h->state, nullptr, nullptr,
                              absl::MakeConstSpan(generated.data(), 8)));
  ASSERT_EQ(r0[0].size(), 3);
  generated.insert(generated.end(), r0[0].begin(), r0[0].end());

  // Skip pos 11 and prime at pos 13 (decode row 12) -> non-contiguous with
  // pending verify rows [8, 9, 10], so clears ring and restarts cleanly.
  ASSERT_OK_AND_ASSIGN(PassOutputs dec11,
                       h->RunBase("decode", 1, 11, {generated.back()},
                                  absl::MakeConstSpan(generated.data(), 11)));
  generated.push_back(dec11.argmax_token);
  ASSERT_OK_AND_ASSIGN(PassOutputs dec12,
                       h->RunBase("decode", 1, 12, {generated.back()},
                                  absl::MakeConstSpan(generated.data(), 12)));
  generated.push_back(dec12.argmax_token);
  ASSERT_OK(drafter->Prime(13, generated.back(), dec12.DuplicateView()));
  EXPECT_THAT(drafter->slot_positions(), ElementsAre(12, -1, -1, -1, -1, -1));

  ASSERT_OK_AND_ASSIGN(
      auto r1, drafter->Draft(13, generated.back(), *h->state, nullptr, nullptr,
                              absl::MakeConstSpan(generated.data(), 13)));
  generated.insert(generated.end(), r1[0].begin(), r1[0].end());
  EXPECT_THAT(generated,
              ElementsAreArray(FakeBaseContinuation(
                  prompt, static_cast<int>(generated.size() - prompt.size()))));
}

TEST(StatefulMtpDrafterTest,
     PlainStepAtZeroDraftMatchesUnoptimizedDraftsAcrossK123) {
  struct RoundRecord {
    int pos;
    int drafted;
    int accepted;
    std::vector<int> emitted;
    bool operator==(const RoundRecord& other) const = default;
  };

  auto run_sequence = [&](absl::string_view drafter_file, int requested_k,
                          const std::vector<int>& prompt, int target_tokens,
                          bool use_plain_at_zero_draft,
                          std::vector<int>& generated,
                          std::vector<RoundRecord>& non_zero_rounds,
                          int& plain_guard_steps, int64_t& rollbacks) {
    ASSERT_OK_AND_ASSIGN(auto h, CreateHarness(std::string(drafter_file)));
    StatefulMtpDrafterOptions opts;
    opts.requested_draft_tokens = requested_k;
    ASSERT_OK_AND_ASSIGN(auto drafter,
                         StatefulMtpDrafter::Create(h->MakeHost(), opts));
    const int prefill_len = static_cast<int>(prompt.size()) - 1;
    ASSERT_OK_AND_ASSIGN(
        PassOutputs pre,
        h->RunBase("prefill_8", kFakePrefillLength, 0,
                   absl::MakeConstSpan(prompt.data(), prefill_len), {}));
    ASSERT_OK(drafter->OnPrefill(
        pre.DuplicateView(), /*start_step=*/0,
        absl::MakeConstSpan(prompt.data(), prefill_len), prompt.back()));
    ASSERT_OK_AND_ASSIGN(
        PassOutputs dec,
        h->RunBase("decode", 1, prefill_len, {prompt.back()},
                   absl::MakeConstSpan(prompt.data(), prefill_len)));
    generated = prompt;
    generated.push_back(dec.argmax_token);
    ASSERT_OK(drafter->Prime(static_cast<int>(prompt.size()), generated.back(),
                             dec.DuplicateView()));

    auto* pos_drafter = dynamic_cast<PositionalDrafter*>(drafter.get());
    ASSERT_NE(pos_drafter, nullptr);
    while (static_cast<int>(generated.size() - prompt.size()) < target_tokens) {
      const int pos = static_cast<int>(generated.size()) - 1;
      if (use_plain_at_zero_draft && pos_drafter->MaxDraftTokensAt(pos) == 0) {
        ASSERT_OK_AND_ASSIGN(
            PassOutputs step_dec,
            h->RunBase("decode", 1, pos, {generated.back()},
                       absl::MakeConstSpan(generated.data(), pos)));
        generated.push_back(step_dec.argmax_token);
        ASSERT_OK(drafter->Prime(pos + 1, generated.back(),
                                 step_dec.DuplicateView()));
        ++plain_guard_steps;
        continue;
      }
      ASSERT_OK_AND_ASSIGN(
          auto out,
          drafter->Draft(pos, generated.back(), *h->state, nullptr, nullptr,
                         absl::MakeConstSpan(generated.data(), pos)));
      const SpeculativeRoundStats& stats = drafter->last_round_stats();
      if (stats.drafted_tokens > 0) {
        non_zero_rounds.push_back(RoundRecord{
            .pos = pos,
            .drafted = stats.drafted_tokens,
            .accepted = stats.accepted_tokens,
            .emitted = out[0],
        });
      }
      generated.insert(generated.end(), out[0].begin(), out[0].end());
    }
    rollbacks = drafter->timing_stats().rollbacks;
  };

  // Test both prompt lengths: len 4 starts at s=0 (hits Case A after rounds),
  // len 6 starts at s=2 zero-draft slot (hits Case B after initial Prime AND
  // Case A after later rounds).
  const std::vector<std::vector<int>> prompts = {
      {3, 1, 4, 1},
      {3, 1, 4, 1, 5, 9},
  };
  for (int requested_k : {1, 2, 3}) {
    for (const auto& prompt : prompts) {
      SCOPED_TRACE(::testing::Message() << "exact K=" << requested_k
                                        << " prompt_len=" << prompt.size());
      std::vector<int> ref_gen;
      std::vector<int> opt_gen;
      std::vector<RoundRecord> ref_rounds;
      std::vector<RoundRecord> opt_rounds;
      int ref_plain = 0;
      int opt_plain = 0;
      int64_t ref_rollbacks = 0;
      int64_t opt_rollbacks = 0;
      ASSERT_NO_FATAL_FAILURE(
          run_sequence("fake_drafter_exact.tflite", requested_k, prompt, 24,
                       /*use_plain_at_zero_draft=*/false, ref_gen, ref_rounds,
                       ref_plain, ref_rollbacks));
      ASSERT_NO_FATAL_FAILURE(
          run_sequence("fake_drafter_exact.tflite", requested_k, prompt, 24,
                       /*use_plain_at_zero_draft=*/true, opt_gen, opt_rounds,
                       opt_plain, opt_rollbacks));

      EXPECT_EQ(ref_plain, 0);
      EXPECT_EQ(opt_gen, ref_gen);
      EXPECT_THAT(
          opt_gen,
          ElementsAreArray(FakeBaseContinuation(
              prompt, static_cast<int>(opt_gen.size() - prompt.size()))));
      EXPECT_EQ(opt_rounds, ref_rounds);
      if (prompt.size() == 6 || requested_k <= 2) {
        EXPECT_GT(opt_plain, 0);
        EXPECT_LT(opt_rollbacks, ref_rollbacks);
      } else {
        // K=3 from s=0 with 100% acceptance steps 0->3->3->... without
        // visiting s=2.
        EXPECT_EQ(opt_plain, 0);
        EXPECT_EQ(opt_rollbacks, ref_rollbacks);
      }
      if (requested_k == 1) {
        EXPECT_EQ(opt_rollbacks, 0);
      }
    }
  }

  // Partial-acceptance drafter (`fake_drafter_partial.tflite`) across K=1,2,3
  // exercises mixed accept counts before zero-draft slots too.
  for (int requested_k : {1, 2, 3}) {
    SCOPED_TRACE(::testing::Message() << "partial K=" << requested_k);
    std::vector<int> ref_gen;
    std::vector<int> opt_gen;
    std::vector<RoundRecord> ref_rounds;
    std::vector<RoundRecord> opt_rounds;
    int ref_plain = 0;
    int opt_plain = 0;
    int64_t ref_rollbacks = 0;
    int64_t opt_rollbacks = 0;
    ASSERT_NO_FATAL_FAILURE(
        run_sequence("fake_drafter_partial.tflite", requested_k, prompts[0], 24,
                     /*use_plain_at_zero_draft=*/false, ref_gen, ref_rounds,
                     ref_plain, ref_rollbacks));
    ASSERT_NO_FATAL_FAILURE(
        run_sequence("fake_drafter_partial.tflite", requested_k, prompts[0], 24,
                     /*use_plain_at_zero_draft=*/true, opt_gen, opt_rounds,
                     opt_plain, opt_rollbacks));
    EXPECT_GT(opt_plain, 0);
    EXPECT_EQ(opt_gen, ref_gen);
    EXPECT_EQ(opt_rounds, ref_rounds);
    EXPECT_LT(opt_rollbacks, ref_rollbacks);
  }
}

// The bytes of the model `model_buffer` with external buffer groups of the
// names `groups`: a model that says that weights of it are in sections of the
// model file.
std::string WithExternalBufferGroups(absl::string_view model_buffer,
                                     const std::vector<std::string>& groups) {
  const std::unique_ptr<tflite::ModelT> model =
      tflite::UnPackModel(model_buffer.data());
  for (const std::string& group : groups) {
    auto external_group = std::make_unique<tflite::ExternalBufferGroupT>();
    external_group->name = group;
    model->external_buffer_groups.push_back(std::move(external_group));
  }
  flatbuffers::FlatBufferBuilder builder;
  tflite::FinishModelBuffer(builder, tflite::Model::Pack(builder, model.get()));
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

// The resources of a model file whose drafter model is `drafter_bytes` and
// which is the file of `inner` otherwise, without weight sections. Records the
// model types whose weights are asked for, in the order of the calls.
class WeightRecordingResources : public ModelResources {
 public:
  WeightRecordingResources(ModelResources& inner, std::string drafter_bytes)
      : inner_(inner), drafter_bytes_(std::move(drafter_bytes)) {}

  using ModelResources::HasTFLiteModel;
  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType model_type) override {
    return inner_.HasTFLiteModel(model_type);
  }

  using ModelResources::GetTFLiteModel;
  absl::StatusOr<const Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return inner_.GetTFLiteModel(model_type);
  }

  using ModelResources::GetTFLiteModelBuffer;
  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    if (model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER) {
      return absl::string_view(drafter_bytes_);
    }
    return inner_.GetTFLiteModelBuffer(model_type);
  }

  using ModelResources::GetWeightsSectionOffset;
  absl::StatusOr<std::pair<size_t, size_t>> GetWeightsSectionOffset(
      absl::string_view model_type_str) override {
    section_queries_.emplace_back(model_type_str);
    return absl::NotFoundError("The model file has no weight sections.");
  }

  using ModelResources::GetWeightInMemoryMap;
  const absl::flat_hash_map<std::string, absl::Span<const std::byte>>*
  GetWeightInMemoryMap(absl::string_view model_type_str) const override {
    in_memory_queries_.emplace_back(model_type_str);
    return nullptr;
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return inner_.GetTokenizer();
  }
  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return inner_.GetLlmMetadata();
  }
  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    return inner_.GetExecutorMetadata();
  }

  // The model types whose weight sections were asked for.
  const std::vector<std::string>& section_queries() const {
    return section_queries_;
  }
  // The model types whose in-memory weights were asked for.
  const std::vector<std::string>& in_memory_queries() const {
    return in_memory_queries_;
  }

 private:
  ModelResources& inner_;
  const std::string drafter_bytes_;
  std::vector<std::string> section_queries_;
  mutable std::vector<std::string> in_memory_queries_;
};

// `host` with `resources` in place of its own.
SpeculativeDrafterHost HostWithResources(const SpeculativeDrafterHost& host,
                                         ModelResources& resources) {
  return SpeculativeDrafterHost{
      .env = host.env,
      .resources = resources,
      .executor_settings = host.executor_settings,
      .base_model = host.base_model,
      .embedding_lookup = host.embedding_lookup,
      .per_layer_embedding_lookup = host.per_layer_embedding_lookup,
      .executor_metadata = host.executor_metadata,
      .state = host.state,
      .make_verify_pass_runner = host.make_verify_pass_runner,
      .copier = host.copier,
  };
}

// The drafter gets its weights the way every model of the file does: it asks
// the resources for the weights of its own model type, once for each external
// buffer group that its model names, and for no other model's. So a drafter
// whose weights are kept outside of its model, in a section of the model file,
// needs nothing more to find them.
TEST(StatefulMtpDrafterTest, CreateAsksForTheWeightsOfTheDrafterModelOnly) {
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness());
  ASSERT_OK_AND_ASSIGN(const absl::string_view drafter_bytes,
                       h->resources->GetTFLiteModelBuffer(
                           proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
  const std::string own_weights(kModelWeightGroupName);
  // The form of a group that names the weights of another model of the file.
  const std::string base_weights =
      absl::StrCat(kModelWeightGroupName, kWeightGroupModelTypeSeparator,
                   "tf_lite_prefill_decode");
  struct Case {
    std::vector<std::string> groups;
    std::vector<std::string> section_queries;
  };
  const std::vector<Case> cases = {
      // A model that keeps its weights names no group and asks for no section.
      {.groups = {}, .section_queries = {}},
      {.groups = {own_weights}, .section_queries = {"tf_lite_mtp_drafter"}},
      // Only a group that names another model asks for that model's section.
      {.groups = {own_weights, base_weights},
       .section_queries = {"tf_lite_mtp_drafter", "tf_lite_prefill_decode"}},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(::testing::Message()
                 << test_case.groups.size() << " external buffer groups");
    WeightRecordingResources resources(
        *h->resources,
        WithExternalBufferGroups(drafter_bytes, test_case.groups));
    ASSERT_OK_AND_ASSIGN(
        auto drafter,
        StatefulMtpDrafter::Create(HostWithResources(h->MakeHost(), resources),
                                   StatefulMtpDrafterOptions()));
    EXPECT_THAT(resources.section_queries(),
                ElementsAreArray(test_case.section_queries));
    EXPECT_THAT(resources.in_memory_queries(),
                ElementsAre("tf_lite_mtp_drafter"));
  }
}

// Creating the drafter runs no model: not the drafter's own, and no pass of
// the base model. What a device needs for a first run of either is taken at
// that run, after everything that runs on the device has been created.
TEST(StatefulMtpDrafterTest, CreateRunsNeitherTheDrafterNorTheBaseModel) {
  ASSERT_OK_AND_ASSIGN(auto h, CreateHarness());
  int base_passes = 0;
  SpeculativeDrafterHost host = h->MakeHost();
  host.make_verify_pass_runner = [&base_passes, &h] {
    return LlmLiteRtVerifier::PassRunner(
        [&base_passes, base_model = &*h->base_model](
            absl::string_view signature_key,
            absl::flat_hash_map<absl::string_view, TensorBuffer>& inputs,
            absl::flat_hash_map<absl::string_view, TensorBuffer>& outputs)
            -> absl::Status {
          ++base_passes;
          bool async = true;
          LITERT_RETURN_IF_ERROR(
              base_model->RunAsync(signature_key, inputs, outputs, async));
          return absl::OkStatus();
        });
  };
  ASSERT_OK_AND_ASSIGN(auto drafter, StatefulMtpDrafter::Create(
                                         host, StatefulMtpDrafterOptions()));

  EXPECT_EQ(base_passes, 0);
  EXPECT_EQ(drafter->timing_stats().prime_runs, 0);
  EXPECT_EQ(drafter->timing_stats().step_runs, 0);
  EXPECT_EQ(drafter->timing_stats().prompt_rows_primed, 0);
  EXPECT_EQ(drafter->policy_stats().drafter_runs, 0);
  EXPECT_EQ(drafter->policy_stats().verify_passes, 0);
  EXPECT_THAT(drafter->slot_positions(), ::testing::Each(-1));
  EXPECT_EQ(h->copier.copy_calls(), 0);

  // The same counters count the runs of a round.
  ASSERT_OK_AND_ASSIGN(const PassOutputs decoded,
                       h->RunBase("decode", 1, 0, {3}, {}));
  ASSERT_OK(drafter->Prime(1, decoded.argmax_token, decoded.DuplicateView()));
  const std::vector<int> context = {3};
  ASSERT_OK(drafter->Draft(1, decoded.argmax_token, *h->state, nullptr, nullptr,
                           context));
  EXPECT_EQ(base_passes, 1);
  EXPECT_THAT(
      drafter->timing_stats().prime_runs + drafter->timing_stats().step_runs,
      Gt(0));
}

}  // namespace
}  // namespace litert::lm::nvidia
