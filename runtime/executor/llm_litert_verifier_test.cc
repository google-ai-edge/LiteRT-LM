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

#include "runtime/executor/llm_litert_verifier.h"

#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/constrained_decoding/composite_constraint.h"
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/constrained_decoding/logit_mask.h"
#include "runtime/components/constrained_decoding/suppress_tokens_constraint.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/embedding_lookup/windowed_cast_embedder_test_util.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/tensor_buffer_util.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert
#include "tflite/types/half.h"  // from @litert

namespace litert::lm {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::Field;
using ::testing::FieldsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::IsNull;
using ::testing::Ne;
using ::testing::Optional;
using ::testing::UnorderedElementsAre;
using ::testing::status::StatusIs;

constexpr char kTestdataDir[] =
    "litert_lm/runtime/testdata";

// A fake LM test model. Both have a `verify` signature of width 4.
struct FakeLm {
  const char* name;
  const char* model_file;
  // Null for the model that takes token ids.
  const char* embedder_file;
};
constexpr FakeLm kTokenInputLm = {"TokenInput", "checksum_fake_lm.tflite",
                                  nullptr};
constexpr FakeLm kEmbeddingInputLm = {"EmbeddingInput",
                                      "checksum_fake_lm_embedding_input.tflite",
                                      "checksum_fake_lm_embedder.tflite"};
// Without verify signatures.
constexpr FakeLm kNoVerifyLm = {"NoVerify", "checksum_fake_lm_no_verify.tflite",
                                nullptr};
// With a `verify` signature and a recurrent state, which is not rewindable: a
// verify pass would change it for the draft tokens that it rejects.
constexpr FakeLm kRecurrentStateLm = {
    "RecurrentState", "checksum_fake_lm_recurrent.tflite", nullptr};
// With a valid `verify` signature and verify signatures that each break one
// rule of the contract.
constexpr FakeLm kInvalidVerifyLm = {
    "InvalidVerify", "checksum_fake_lm_invalid_verify.tflite", nullptr};
// The same for embedding inputs.
constexpr FakeLm kEmbeddingInputInvalidVerifyLm = {
    "EmbeddingInputInvalidVerify",
    "checksum_fake_lm_embedding_input_invalid_verify.tflite",
    "checksum_fake_lm_embedder.tflite"};

constexpr int kFakeLmVocabSize = 32;
constexpr int kFakeLmContextSize = 64;
constexpr int kVerifyWidth = 4;

std::string FakeLmModelPath(absl::string_view file_name) {
  return (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
          std::string(file_name))
      .string();
}

// Returns the token that the fake LM predicts after `context`.
int FakeLmNextToken(absl::Span<const int> context) {
  const int sum = std::accumulate(context.begin(), context.end(), 0);
  return (sum + static_cast<int>(context.size()) - 1) % kFakeLmVocabSize;
}

// Returns what a pass over `context[position, position + num_tokens)` returns:
// the fake LM's next token after each of these context prefixes.
std::vector<int> FakeLmPassTokens(absl::Span<const int> context, int position,
                                  int num_tokens = kVerifyWidth) {
  std::vector<int> tokens;
  for (int i = 0; i < num_tokens; ++i) {
    tokens.push_back(FakeLmNextToken(context.subspan(0, position + i + 1)));
  }
  return tokens;
}

proto::SamplerParameters SampledParams(int seed) {
  proto::SamplerParameters params;
  params.set_type(proto::SamplerParameters::TOP_P);
  params.set_k(kFakeLmVocabSize);
  params.set_p(1.0f);
  params.set_temperature(1.0f);
  params.set_seed(seed);
  return params;
}

// Returns `start` followed by the `num_tokens` tokens that the fake LM
// predicts after it.
std::vector<int> FakeLmContinuation(std::vector<int> start, int num_tokens) {
  for (int i = 0; i < num_tokens; ++i) {
    start.push_back(FakeLmNextToken(start));
  }
  return start;
}

// Like FakeConstraint, which forces a sequence of tokens, but fails the
// transitions by the tokens that it disallows, as LLGuidance does. Counts its
// mask computations.
class StrictFakeConstraint : public FakeConstraint {
 public:
  explicit StrictFakeConstraint(std::vector<int> token_ids)
      : FakeConstraint(token_ids, kFakeLmVocabSize),
        token_ids_(std::move(token_ids)) {}

  absl::StatusOr<std::unique_ptr<State>> ComputeNext(const State& state,
                                                     int token) const override {
    const int index = static_cast<const FakeState&>(state).index();
    if (index < token_ids_.size() && token != token_ids_[index]) {
      return absl::InvalidArgumentError(
          absl::StrCat("The constraint disallows token ", token, "."));
    }
    return FakeConstraint::ComputeNext(state, token);
  }

  absl::StatusOr<std::unique_ptr<LogitMask>> ComputeMask(
      const State& state) const override {
    ++num_masks_;
    return FakeConstraint::ComputeMask(state);
  }

  int num_masks() const { return num_masks_; }

 private:
  std::vector<int> token_ids_;
  mutable int num_masks_ = 0;
};

// A custom mask that disallows one token.
class DisallowTokenMask : public LogitMask {
 public:
  explicit DisallowTokenMask(int token) : token_(token) {}

  absl::Status Apply(absl::Span<float> logits) const override {
    logits[token_] = -std::numeric_limits<float>::infinity();
    return absl::OkStatus();
  }

  absl::Status Apply(absl::Span<tflite::half> logits) const override {
    logits[token_] = tflite::half::min();
    return absl::OkStatus();
  }

 private:
  const int token_;
};

// Disallows token 0 only through its masks, which are sparse masks with a -inf
// bias or custom masks.
class MaskOnlyConstraint : public Constraint {
 public:
  explicit MaskOnlyConstraint(MaskType mask_type) : mask_type_(mask_type) {}

  std::unique_ptr<State> Start() const override {
    return std::make_unique<State>();
  }

  bool IsEnded(const State& state) const override { return false; }

  int GetVocabularySize() const override { return kFakeLmVocabSize; }

  absl::StatusOr<std::unique_ptr<State>> ComputeNext(const State& state,
                                                     int token) const override {
    return std::make_unique<State>();
  }

  absl::StatusOr<std::unique_ptr<LogitMask>> ComputeMask(
      const State& state) const override {
    if (mask_type_ == MaskType::kSparse) {
      return SparseLogitMask::CreateBiases(
          {{0, -std::numeric_limits<float>::infinity()}});
    }
    return std::make_unique<DisallowTokenMask>(0);
  }

 private:
  const MaskType mask_type_;
};

// Returns the number of forced tokens that `state` of a FakeConstraint
// follows.
int NumForcedTokens(const Constraint::State& state) {
  return static_cast<const FakeConstraint::FakeState&>(state).index();
}

// Returns whether `mask` allows `token` and no other token.
bool AllowsOnly(const LogitMask* mask, int token) {
  const auto* bitmap = dynamic_cast<const BitmapLogitMask*>(mask);
  if (bitmap == nullptr) {
    return false;
  }
  for (int t = 0; t < kFakeLmVocabSize; ++t) {
    if (bitmap->IsAllowed(t) != (t == token)) {
      return false;
    }
  }
  return true;
}

class LlmLiteRtVerifierTest : public ::testing::Test {
 protected:
  // Loads `lm` with a fresh KV cache.
  void LoadFakeLm(const FakeLm& lm) {
    lm_ = lm;
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    env_ = std::make_unique<Environment>(std::move(env));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto model, CompiledModel::Create(*env_, FakeLmModelPath(lm.model_file),
                                          HwAccelerators::kCpu));
    model_ = std::make_unique<CompiledModel>(std::move(model));
    if (lm.embedder_file != nullptr) {
      LITERT_ASSERT_OK_AND_ASSIGN(
          auto embedder,
          Model::CreateFromFile(FakeLmModelPath(lm.embedder_file)));
      embedder_ = std::make_unique<Model>(std::move(embedder));
      ASSERT_OK_AND_ASSIGN(
          embedding_lookup_,
          EmbeddingLookupManager::Create(*env_, embedder_.get(),
                                         /*fully_supports_multi_modal=*/false));
    }
    ASSERT_OK_AND_ASSIGN(
        state_, LitertState::Create(*env_, *model_, "prefill_8",
                                    /*executor_metadata=*/nullptr,
                                    LitertState::AllocationPolicy::kInplace,
                                    /*batch_size=*/1));
  }

  absl::StatusOr<std::unique_ptr<LlmLiteRtVerifier>> CreateVerifier(
      absl::string_view signature_key, int pad_token_id = -1,
      LlmLiteRtVerifier::PassRunner pass_runner = nullptr) {
    ABSL_ASSIGN_OR_RETURN(auto model_assets,
                          ModelAssets::Create(FakeLmModelPath(lm_.model_file)));
    ABSL_ASSIGN_OR_RETURN(auto settings, LlmExecutorSettings::CreateDefault(
                                             model_assets, Backend::CPU));
    settings.SetPadTokenId(pad_token_id);
    return LlmLiteRtVerifier::Create(
        *env_, *model_, signature_key, settings, embedding_lookup_.get(),
        /*per_layer_embedding_lookup=*/nullptr,
        /*executor_metadata=*/nullptr, std::move(pass_runner));
  }

  // Runs a pass of `context[position, position + num_tokens)`.
  absl::Status RunPass(LlmLiteRtVerifier& verifier,
                       absl::Span<const int> context, int position,
                       int num_tokens) {
    ABSL_ASSIGN_OR_RETURN(
        auto state_buffers,
        state_->GetStateBuffers(*model_, verifier.signature_key()));
    return verifier.Run(position, context.subspan(position, num_tokens),
                        state_buffers);
  }

  FakeLm lm_;
  std::unique_ptr<Environment> env_;
  std::unique_ptr<CompiledModel> model_;
  std::unique_ptr<Model> embedder_;
  std::unique_ptr<EmbeddingLookupManager> embedding_lookup_;
  std::unique_ptr<LitertState> state_;
};

class LlmLiteRtVerifierFakeLmTest
    : public LlmLiteRtVerifierTest,
      public ::testing::WithParamInterface<FakeLm> {
 protected:
  void SetUp() override { ASSERT_NO_FATAL_FAILURE(LoadFakeLm(GetParam())); }
};

TEST_P(LlmLiteRtVerifierFakeLmTest, CreateReadsWidthAndVocabSize) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  EXPECT_EQ(verifier->signature_key(), "verify");
  EXPECT_EQ(verifier->width(), kVerifyWidth);
  EXPECT_EQ(verifier->vocab_size(), kFakeLmVocabSize);
}

TEST_P(LlmLiteRtVerifierFakeLmTest, CreateFailsForMissingSignature) {
  EXPECT_THAT(CreateVerifier("verify_16"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, CreateFailsForSignatureWithoutLogits) {
  EXPECT_THAT(CreateVerifier("prefill_8"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, FullPassesReturnTheNextTokenOfEveryRow) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  const std::vector<int> context = {3, 1, 4, 1, 5, 9, 2, 6};
  // Each pass writes the KV cache entries of its positions, which the rows of
  // the next pass attend to.
  for (int position : {0, 4}) {
    SCOPED_TRACE(::testing::Message() << "Position: " << position);
    ASSERT_OK(RunPass(*verifier, context, position, kVerifyWidth));
    EXPECT_THAT(
        verifier->MaskAndSample({}, /*rng=*/nullptr),
        IsOkAndHolds(ElementsAreArray(FakeLmPassTokens(context, position))));
  }
}

TEST_P(LlmLiteRtVerifierFakeLmTest, PaddedPassesReturnTheNextTokenOfTheirRows) {
  // A pad token id other than 0 makes stale padding entries change the sums
  // of the token input model if a mask exposed them.
  ASSERT_OK_AND_ASSIGN(auto verifier,
                       CreateVerifier("verify", /*pad_token_id=*/7));
  const std::vector<int> context = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5};
  // Each pass starts at the first position that the previous pass padded.
  struct Pass {
    int position;
    int num_tokens;
  };
  for (const Pass& pass :
       {Pass{0, 2}, Pass{2, 1}, Pass{3, 4}, Pass{7, 3}, Pass{10, 1}}) {
    SCOPED_TRACE(::testing::Message() << "Position: " << pass.position
                                      << ", tokens: " << pass.num_tokens);
    ASSERT_OK(RunPass(*verifier, context, pass.position, pass.num_tokens));
    EXPECT_THAT(verifier->MaskAndSample({}, /*rng=*/nullptr),
                IsOkAndHolds(ElementsAreArray(FakeLmPassTokens(
                    context, pass.position, pass.num_tokens))));
  }
}

TEST_P(LlmLiteRtVerifierFakeLmTest, MaskAndSampleAppliesTheMaskOfEachRow) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  const std::vector<int> context = {3, 1, 4, 1};
  std::vector<int> expected = FakeLmPassTokens(context, /*position=*/0);
  const int forced_token = (expected[1] + 1) % kFakeLmVocabSize;
  std::vector<std::unique_ptr<LogitMask>> masks(kVerifyWidth);
  masks[1] =
      BitmapLogitMask::CreateSingleAllowedToken(kFakeLmVocabSize, forced_token);
  expected[1] = forced_token;

  ASSERT_OK(RunPass(*verifier, context, /*position=*/0, kVerifyWidth));
  EXPECT_THAT(verifier->MaskAndSample(masks, /*rng=*/nullptr),
              IsOkAndHolds(ElementsAreArray(expected)));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, MaskAndSampleRejectsAPartialMaskSequence) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  const std::vector<int> context = {3, 1, 4};
  // Masks cover the padding rows too.
  ASSERT_OK(RunPass(*verifier, context, /*position=*/0, /*num_tokens=*/3));
  std::vector<std::unique_ptr<LogitMask>> masks(3);
  EXPECT_THAT(verifier->MaskAndSample(masks, /*rng=*/nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, MaskAndSampleFailsBeforeAnyPass) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  EXPECT_THAT(verifier->MaskAndSample({}, /*rng=*/nullptr),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, RunRejectsEmptyAndOversizedPasses) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  ASSERT_OK_AND_ASSIGN(auto state_buffers,
                       state_->GetStateBuffers(*model_, "verify"));
  EXPECT_THAT(verifier->Run(/*position=*/0, {}, state_buffers),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(verifier->Run(/*position=*/0, {3, 1, 4, 1, 5}, state_buffers),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, PassRunnerStartsThePasses) {
  std::vector<std::string> run_signatures;
  ASSERT_OK_AND_ASSIGN(
      auto verifier,
      CreateVerifier("verify", /*pad_token_id=*/-1,
                     [&](absl::string_view signature_key,
                         absl::flat_hash_map<absl::string_view, TensorBuffer>&
                             input_buffers,
                         absl::flat_hash_map<absl::string_view, TensorBuffer>&
                             output_buffers) -> absl::Status {
                       run_signatures.push_back(std::string(signature_key));
                       // The runner gets all the buffers of the pass, including
                       // the KV cache.
                       EXPECT_TRUE(input_buffers.contains("kv_cache_k_0"));
                       EXPECT_TRUE(output_buffers.contains("kv_cache_k_0"));
                       EXPECT_TRUE(output_buffers.contains("logits"));
                       bool async = true;
                       LITERT_RETURN_IF_ERROR(
                           model_->RunAsync(signature_key, input_buffers,
                                            output_buffers, async));
                       return absl::OkStatus();
                     }));
  const std::vector<int> context = {3, 1, 4, 1, 5, 9, 2, 6};
  for (int position : {0, 4}) {
    SCOPED_TRACE(::testing::Message() << "Position: " << position);
    ASSERT_OK(RunPass(*verifier, context, position, kVerifyWidth));
    EXPECT_THAT(
        verifier->MaskAndSample({}, /*rng=*/nullptr),
        IsOkAndHolds(ElementsAreArray(FakeLmPassTokens(context, position))));
  }
  EXPECT_THAT(run_signatures, ElementsAre("verify", "verify"));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, RunFailsIfThePassRunnerFails) {
  ASSERT_OK_AND_ASSIGN(
      auto verifier,
      CreateVerifier(
          "verify", /*pad_token_id=*/-1,
          [](absl::string_view /*signature_key*/,
             absl::flat_hash_map<absl::string_view, TensorBuffer>& /*inputs*/,
             absl::flat_hash_map<absl::string_view, TensorBuffer>&
             /*outputs*/) {
            return absl::UnavailableError("The pass can't start.");
          }));
  EXPECT_THAT(RunPass(*verifier, {3, 1, 4, 1}, /*position=*/0, kVerifyWidth),
              StatusIs(absl::StatusCode::kUnavailable));
  // No pass has started.
  EXPECT_THAT(verifier->MaskAndSample({}, /*rng=*/nullptr),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, GetOutputBufferReturnsNonKvCacheOutputs) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  EXPECT_OK(verifier->GetOutputBuffer("logits"));
  EXPECT_THAT(verifier->GetOutputBuffer("kv_cache_k_0"),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(verifier->GetOutputBuffer("activations"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, SamplerSamplesWithTheGivenGenerator) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  ASSERT_OK(verifier->UpdateSamplerConfig(SampledParams(/*seed=*/0)));

  ASSERT_OK(RunPass(*verifier, {3, 1, 4, 1}, /*position=*/0, kVerifyWidth));
  std::default_random_engine rng(7);
  ASSERT_OK(verifier->MaskAndSample({}, &rng));
  EXPECT_THAT(rng, Ne(std::default_random_engine(7)));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, SampledPassesNeedAGenerator) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  ASSERT_OK(verifier->UpdateSamplerConfig(SampledParams(/*seed=*/0)));

  ASSERT_OK(RunPass(*verifier, {3, 1, 4, 1}, /*position=*/0, kVerifyWidth));
  EXPECT_THAT(verifier->MaskAndSample({}, /*rng=*/nullptr),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, SampledVerifyNeedsAGenerator) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  ASSERT_OK(verifier->UpdateSamplerConfig(SampledParams(/*seed=*/0)));
  ASSERT_OK_AND_ASSIGN(auto state_buffers,
                       state_->GetStateBuffers(*model_, "verify"));
  EXPECT_THAT(verifier->Verify(/*position=*/0, /*pending_token=*/3, {1, 4},
                               state_buffers, /*constraint_states=*/nullptr,
                               /*rng=*/nullptr),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  // It failed before the pass.
  EXPECT_THAT(verifier->MaskAndSample({}, /*rng=*/nullptr),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("No pass has been run")));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, FailedSamplerConfigUpdateKeepsTheSampler) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  ASSERT_OK(verifier->UpdateSamplerConfig(SampledParams(/*seed=*/0)));
  // A larger k recreates the sampler, which rejects p > 1.
  proto::SamplerParameters invalid_params = SampledParams(/*seed=*/0);
  invalid_params.set_k(kFakeLmVocabSize + 1);
  invalid_params.set_p(2.0f);
  EXPECT_THAT(verifier->UpdateSamplerConfig(invalid_params),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // The passes still sample with the parameters of the last successful update.
  ASSERT_OK(RunPass(*verifier, {3, 1, 4, 1}, /*position=*/0, kVerifyWidth));
  std::default_random_engine rng(7);
  ASSERT_OK(verifier->MaskAndSample({}, &rng));
  EXPECT_THAT(rng, Ne(std::default_random_engine(7)));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, GreedySamplerConfigKeepsExactPredictions) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  ASSERT_OK(verifier->UpdateSamplerConfig(SampledParams(/*seed=*/0)));
  ASSERT_OK(verifier->UpdateSamplerConfig(GreedySamplerParams()));
  const std::vector<int> context = {3, 1, 4, 1};
  ASSERT_OK(RunPass(*verifier, context, /*position=*/0, kVerifyWidth));
  EXPECT_THAT(verifier->MaskAndSample({}, /*rng=*/nullptr),
              IsOkAndHolds(
                  ElementsAreArray(FakeLmPassTokens(context, /*position=*/0))));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, VerifyAcceptsTheDraftTokensThatItPredicts) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  const std::vector<int> context = FakeLmContinuation({3}, /*num_tokens=*/5);
  const std::vector<int> drafts(context.begin() + 1, context.end());
  ASSERT_OK_AND_ASSIGN(auto state_buffers,
                       state_->GetStateBuffers(*model_, "verify"));
  ASSERT_OK_AND_ASSIGN(
      VerifyPassResult result,
      verifier->Verify(/*position=*/0, context[0], drafts, state_buffers,
                       /*constraint_states=*/nullptr, /*rng=*/nullptr));
  // The pass takes 3 draft tokens, and its last row accepts the fourth, which
  // becomes the pending token of the next pass.
  EXPECT_THAT(result.outcome, FieldsAre(4, Eq(std::nullopt), 0));
  EXPECT_EQ(result.constraint_state, nullptr);
}

TEST_P(LlmLiteRtVerifierFakeLmTest, VerifyReturnsTheCorrectionOfAMismatch) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  const std::vector<int> context = FakeLmContinuation({3}, /*num_tokens=*/5);
  std::vector<int> drafts(context.begin() + 1, context.end());
  drafts[1] = (drafts[1] + 1) % kFakeLmVocabSize;
  ASSERT_OK_AND_ASSIGN(auto state_buffers,
                       state_->GetStateBuffers(*model_, "verify"));
  EXPECT_THAT(
      verifier->Verify(/*position=*/0, context[0], drafts, state_buffers,
                       /*constraint_states=*/nullptr, /*rng=*/nullptr),
      IsOkAndHolds(Field(&VerifyPassResult::outcome,
                         FieldsAre(1, Optional(context[2]), 0))));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, VerifyPadsAPassOfAShortDraft) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  const std::vector<int> context = FakeLmContinuation({3}, /*num_tokens=*/3);
  const std::vector<int> drafts = {context[1], context[2]};
  ASSERT_OK_AND_ASSIGN(auto state_buffers,
                       state_->GetStateBuffers(*model_, "verify"));
  EXPECT_THAT(
      verifier->Verify(/*position=*/0, context[0], drafts, state_buffers,
                       /*constraint_states=*/nullptr, /*rng=*/nullptr),
      IsOkAndHolds(Field(&VerifyPassResult::outcome,
                         FieldsAre(2, Optional(context[3]), 0))));
}

TEST_P(LlmLiteRtVerifierFakeLmTest, VerifyAcceptsMismatchesWithLenience) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  // None of the draft tokens is predicted, but full lenience accepts them.
  const std::vector<int> context = FakeLmContinuation({3}, /*num_tokens=*/1);
  const std::vector<int> drafts = {(context[1] + 1) % kFakeLmVocabSize};
  ASSERT_OK_AND_ASSIGN(auto state_buffers,
                       state_->GetStateBuffers(*model_, "verify"));
  std::mt19937_64 lenience_rng(1);
  EXPECT_THAT(verifier->Verify(/*position=*/0, context[0], drafts,
                               state_buffers, /*constraint_states=*/nullptr,
                               /*rng=*/nullptr,
                               LlmLiteRtVerifier::Lenience{1.0f, lenience_rng}),
              IsOkAndHolds(Field(&VerifyPassResult::outcome,
                                 FieldsAre(1, Ne(std::nullopt), 1))));
  // One uniform drawn, for the mismatching draft token.
  std::mt19937_64 expected_rng(1);
  expected_rng.discard(1);
  EXPECT_EQ(lenience_rng, expected_rng);
}

TEST_P(LlmLiteRtVerifierFakeLmTest, VerifyMasksTheRowsWithTheConstraint) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  // The fake LM predicts none of the forced tokens after the pending token 3.
  StrictFakeConstraint constraint({10, 11, 12, 13, 14});
  const std::unique_ptr<Constraint::State> start = constraint.Start();
  DraftConstraintStates constraint_states(constraint, *start);
  ASSERT_OK_AND_ASSIGN(auto state_buffers,
                       state_->GetStateBuffers(*model_, "verify"));
  ASSERT_OK_AND_ASSIGN(
      VerifyPassResult result,
      verifier->Verify(/*position=*/0, /*pending_token=*/3, {10, 11, 12, 13},
                       state_buffers, &constraint_states, /*rng=*/nullptr));
  EXPECT_THAT(result.outcome, FieldsAre(4, Eq(std::nullopt), 0));
  // The state follows the draft tokens that the pass took, but not the one
  // that becomes the pending token.
  ASSERT_NE(result.constraint_state, nullptr);
  EXPECT_EQ(NumForcedTokens(*result.constraint_state), 3);
}

TEST_P(LlmLiteRtVerifierFakeLmTest,
       VerifyEndsTheDraftAtATokenThatTheConstraintDisallows) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  StrictFakeConstraint constraint({10, 11, 12, 13});
  const std::unique_ptr<Constraint::State> start = constraint.Start();
  DraftConstraintStates constraint_states(constraint, *start);
  ASSERT_OK_AND_ASSIGN(auto state_buffers,
                       state_->GetStateBuffers(*model_, "verify"));
  ASSERT_OK_AND_ASSIGN(
      VerifyPassResult result,
      verifier->Verify(/*position=*/0, /*pending_token=*/3, {10, 0, 12},
                       state_buffers, &constraint_states, /*rng=*/nullptr));
  // The masked row of the disallowed draft token decodes the forced token.
  EXPECT_THAT(result.outcome, FieldsAre(1, Optional(11), 0));
  ASSERT_NE(result.constraint_state, nullptr);
  EXPECT_EQ(NumForcedTokens(*result.constraint_state), 1);
}

TEST_P(LlmLiteRtVerifierFakeLmTest, VerifyUsesTheMasksOfAppendedDraftTokens) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  StrictFakeConstraint constraint({10, 11, 12, 13});
  const std::unique_ptr<Constraint::State> start = constraint.Start();
  DraftConstraintStates constraint_states(constraint, *start);
  // Like a drafter, which drafts each token under its mask.
  const std::vector<int> drafts = {10, 11, 12};
  for (int token : drafts) {
    ASSERT_OK(constraint_states.Append(token));
  }
  ASSERT_EQ(constraint.num_masks(), 3);
  ASSERT_OK_AND_ASSIGN(auto state_buffers,
                       state_->GetStateBuffers(*model_, "verify"));
  ASSERT_OK_AND_ASSIGN(
      VerifyPassResult result,
      verifier->Verify(/*position=*/0, /*pending_token=*/3, drafts,
                       state_buffers, &constraint_states, /*rng=*/nullptr));
  EXPECT_THAT(result.outcome, FieldsAre(3, Optional(13), 0));
  // Only the mask of the last row is new.
  EXPECT_EQ(constraint.num_masks(), 4);
  ASSERT_NE(result.constraint_state, nullptr);
  EXPECT_EQ(NumForcedTokens(*result.constraint_state), 3);
}

TEST_P(LlmLiteRtVerifierFakeLmTest,
       LenienceAcceptsNoDraftTokenThatTheConstraintDisallows) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  // A permissive constraint disallows tokens only through its masks, a strict
  // one also through failed transitions.
  FakeConstraint permissive_constraint({10, 11, 12, 13}, kFakeLmVocabSize);
  StrictFakeConstraint strict_constraint({10, 11, 12, 13});
  for (const Constraint* constraint :
       {static_cast<const Constraint*>(&permissive_constraint),
        static_cast<const Constraint*>(&strict_constraint)}) {
    SCOPED_TRACE(::testing::Message()
                 << "Strict: " << (constraint == &strict_constraint));
    const std::unique_ptr<Constraint::State> start = constraint->Start();
    DraftConstraintStates constraint_states(*constraint, *start);
    ASSERT_OK_AND_ASSIGN(auto state_buffers,
                         state_->GetStateBuffers(*model_, "verify"));
    // Full lenience would accept the disallowed draft token 0.
    std::mt19937_64 lenience_rng(1);
    ASSERT_OK_AND_ASSIGN(
        VerifyPassResult result,
        verifier->Verify(/*position=*/0, /*pending_token=*/3, {10, 0, 12},
                         state_buffers, &constraint_states, /*rng=*/nullptr,
                         LlmLiteRtVerifier::Lenience{1.0f, lenience_rng}));
    EXPECT_THAT(result.outcome, FieldsAre(1, Optional(11), 0));
    ASSERT_NE(result.constraint_state, nullptr);
    EXPECT_EQ(NumForcedTokens(*result.constraint_state), 1);
  }
}

TEST_P(LlmLiteRtVerifierFakeLmTest,
       LenienceChecksTheDraftTokenAfterTheInputsWithTheConstraint) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  StrictFakeConstraint constraint({10, 11, 12, 13, 14});
  const std::unique_ptr<Constraint::State> start = constraint.Start();
  DraftConstraintStates constraint_states(constraint, *start);
  ASSERT_OK_AND_ASSIGN(auto state_buffers,
                       state_->GetStateBuffers(*model_, "verify"));
  // The pass takes 3 draft tokens. Lenience would accept the disallowed fourth
  // as the pending token of the next pass.
  std::mt19937_64 lenience_rng(1);
  ASSERT_OK_AND_ASSIGN(
      VerifyPassResult result,
      verifier->Verify(/*position=*/0, /*pending_token=*/3, {10, 11, 12, 0, 14},
                       state_buffers, &constraint_states, /*rng=*/nullptr,
                       LlmLiteRtVerifier::Lenience{1.0f, lenience_rng}));
  EXPECT_THAT(result.outcome, FieldsAre(3, Optional(13), 0));
  ASSERT_NE(result.constraint_state, nullptr);
  EXPECT_EQ(NumForcedTokens(*result.constraint_state), 3);
}

TEST_P(LlmLiteRtVerifierFakeLmTest,
       LenienceAcceptsTheDraftTokensThatTheConstraintAllows) {
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  // Constraints that disallow token 0 only through their masks: like the
  // constraint of a session that suppresses it (a composite mask of bitmaps),
  // and with sparse and custom masks.
  std::vector<std::unique_ptr<Constraint>> constraints;
  constraints.push_back(std::make_unique<SuppressTokensConstraint>(
      kFakeLmVocabSize, absl::flat_hash_set<int>{0}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CompositeConstraint> suppress_tokens,
                       CompositeConstraint::Create(std::move(constraints)));
  const MaskOnlyConstraint sparse(MaskType::kSparse);
  const MaskOnlyConstraint custom(MaskType::kCustom);
  struct Case {
    absl::string_view name;
    const Constraint* constraint;
  };
  for (const Case& test_case :
       {Case{"suppressed tokens", suppress_tokens.get()},
        Case{"sparse", &sparse}, Case{"custom", &custom}}) {
    SCOPED_TRACE(test_case.name);
    const std::unique_ptr<Constraint::State> start =
        test_case.constraint->Start();
    DraftConstraintStates constraint_states(*test_case.constraint, *start);
    ASSERT_OK_AND_ASSIGN(auto state_buffers,
                         state_->GetStateBuffers(*model_, "verify"));
    // The fake LM predicts 3 after the pending token 3, and 9 after 3, 5.
    std::mt19937_64 lenience_rng(1);
    EXPECT_THAT(
        verifier->Verify(/*position=*/0, /*pending_token=*/3, {5, 0, 7},
                         state_buffers, &constraint_states,
                         /*rng=*/nullptr,
                         LlmLiteRtVerifier::Lenience{1.0f, lenience_rng}),
        IsOkAndHolds(
            Field(&VerifyPassResult::outcome, FieldsAre(1, Optional(9), 1))));
    // One uniform drawn, for the leniently accepted draft token 5.
    std::mt19937_64 expected_rng(1);
    expected_rng.discard(1);
    EXPECT_EQ(lenience_rng, expected_rng);
  }
}

INSTANTIATE_TEST_SUITE_P(FakeLms, LlmLiteRtVerifierFakeLmTest,
                         ::testing::Values(kTokenInputLm, kEmbeddingInputLm),
                         [](const ::testing::TestParamInfo<FakeLm>& info) {
                           return std::string(info.param.name);
                         });

TEST_F(LlmLiteRtVerifierTest, SignaturesOfDifferentWidthsShareTheKvCache) {
  ASSERT_NO_FATAL_FAILURE(LoadFakeLm(kTokenInputLm));
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify"));
  ASSERT_OK_AND_ASSIGN(auto wide_verifier, CreateVerifier("verify_8"));
  EXPECT_EQ(wide_verifier->width(), 8);
  const std::vector<int> context = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9};

  ASSERT_OK(RunPass(*wide_verifier, context, /*position=*/0,
                    /*num_tokens=*/8));
  EXPECT_THAT(wide_verifier->MaskAndSample({}, /*rng=*/nullptr),
              IsOkAndHolds(ElementsAreArray(FakeLmPassTokens(
                  context, /*position=*/0, /*num_tokens=*/8))));
  ASSERT_OK(RunPass(*verifier, context, /*position=*/8, kVerifyWidth));
  EXPECT_THAT(verifier->MaskAndSample({}, /*rng=*/nullptr),
              IsOkAndHolds(
                  ElementsAreArray(FakeLmPassTokens(context, /*position=*/8))));
  ASSERT_OK(RunPass(*wide_verifier, context, /*position=*/12,
                    /*num_tokens=*/1));
  EXPECT_THAT(wide_verifier->MaskAndSample({}, /*rng=*/nullptr),
              IsOkAndHolds(ElementsAreArray(FakeLmPassTokens(
                  context, /*position=*/12, /*num_tokens=*/1))));
}

TEST_F(LlmLiteRtVerifierTest, CreateFailsWithoutTheEmbeddingLookup) {
  ASSERT_NO_FATAL_FAILURE(LoadFakeLm(kEmbeddingInputLm));
  embedding_lookup_.reset();
  EXPECT_THAT(CreateVerifier("verify"),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_F(LlmLiteRtVerifierTest, PositionsInputMayBeNamedPositions) {
  ASSERT_NO_FATAL_FAILURE(LoadFakeLm(kInvalidVerifyLm));
  ASSERT_OK_AND_ASSIGN(auto verifier, CreateVerifier("verify_positions"));
  EXPECT_EQ(verifier->width(), kVerifyWidth);
  const std::vector<int> context = {3, 1, 4};
  ASSERT_OK(RunPass(*verifier, context, /*position=*/0, /*num_tokens=*/3));
  EXPECT_THAT(verifier->MaskAndSample({}, /*rng=*/nullptr),
              IsOkAndHolds(ElementsAreArray(FakeLmPassTokens(
                  context, /*position=*/0, /*num_tokens=*/3))));
}

class FindVerifySignaturesTest : public LlmLiteRtVerifierTest {
 protected:
  absl::StatusOr<std::vector<VerifySignatureInfo>> Find(
      std::vector<std::string> selected_signatures = {},
      bool has_embedding_lookup = false) {
    return FindVerifySignatures(*model_, "decode", *state_, selected_signatures,
                                has_embedding_lookup,
                                /*has_per_layer_embedding_lookup=*/false);
  }
};

::testing::Matcher<VerifySignatureInfo> Usable(absl::string_view key,
                                               int width) {
  return AllOf(Field(&VerifySignatureInfo::key, std::string(key)),
               Field(&VerifySignatureInfo::width, width),
               Field(&VerifySignatureInfo::status, IsOk()));
}

::testing::Matcher<VerifySignatureInfo> Unusable(absl::string_view key,
                                                 absl::string_view reason) {
  return AllOf(Field(&VerifySignatureInfo::key, std::string(key)),
               Field(&VerifySignatureInfo::width, 0),
               Field(&VerifySignatureInfo::status,
                     StatusIs(absl::StatusCode::kFailedPrecondition,
                              HasSubstr(std::string(reason)))));
}

TEST_F(FindVerifySignaturesTest, FindsEveryVerifySignature) {
  ASSERT_NO_FATAL_FAILURE(LoadFakeLm(kTokenInputLm));
  EXPECT_THAT(Find(), IsOkAndHolds(UnorderedElementsAre(
                          Usable("verify", 4), Usable("verify_8", 8))));
}

TEST_F(FindVerifySignaturesTest, FindsNoneInAModelWithoutVerifySignatures) {
  ASSERT_NO_FATAL_FAILURE(LoadFakeLm(kNoVerifyLm));
  EXPECT_THAT(Find(), IsOkAndHolds(IsEmpty()));
}

TEST_F(FindVerifySignaturesTest, OnlySelectedSignaturesAreUsable) {
  ASSERT_NO_FATAL_FAILURE(LoadFakeLm(kTokenInputLm));
  EXPECT_THAT(Find({"prefill_8", "decode", "verify_8"}),
              IsOkAndHolds(UnorderedElementsAre(Unusable("verify", "selected"),
                                                Usable("verify_8", 8))));
}

TEST_F(FindVerifySignaturesTest, EmbeddingInputsNeedTheEmbeddingLookup) {
  ASSERT_NO_FATAL_FAILURE(LoadFakeLm(kEmbeddingInputLm));
  EXPECT_THAT(Find({}, /*has_embedding_lookup=*/true),
              IsOkAndHolds(ElementsAre(Usable("verify", 4))));
  EXPECT_THAT(
      Find({}, /*has_embedding_lookup=*/false),
      IsOkAndHolds(ElementsAre(Unusable("verify", "embedding lookup"))));
}

TEST_F(FindVerifySignaturesTest, ReportsWhySignaturesBreakTheContract) {
  ASSERT_NO_FATAL_FAILURE(LoadFakeLm(kInvalidVerifyLm));
  EXPECT_THAT(Find(),
              IsOkAndHolds(UnorderedElementsAre(
                  Usable("verify", 4), Usable("verify_positions", 4),
                  Unusable("verify_vocab_16", "vocabulary size of decode"),
                  Unusable("verify_rank2", "shape [W]"),
                  Unusable("verify_int64_positions", "positions must be int32"),
                  Unusable("verify_int64_tokens", "tokens must be int32"),
                  Unusable("verify_short_kv", "same KV cache tensors"),
                  Unusable("verify_no_logits", "no logits output"),
                  Unusable("verify_local_mask", "local attention mask"),
                  Unusable("verify_lora", "same LoRA inputs"),
                  Unusable("verify_tokens_and_embeddings",
                           "both tokens and embeddings"),
                  Unusable("verify_param_tensor", "param tensor"),
                  Unusable("verify_unknown_input", "unknown input: unknown"))));
}

TEST_F(FindVerifySignaturesTest, NoSignatureIsUsableWithARecurrentState) {
  ASSERT_NO_FATAL_FAILURE(LoadFakeLm(kRecurrentStateLm));
  EXPECT_THAT(
      Find(),
      IsOkAndHolds(ElementsAre(Unusable("verify", "cannot be rewound"))));
}

TEST_F(FindVerifySignaturesTest, NoSignatureIsUsableWithALocalKvCache) {
  ASSERT_NO_FATAL_FAILURE(LoadFakeLm(kTokenInputLm));
  // The same model, with executor metadata that declares its value cache as a
  // local KV cache. The model has no local attention mask.
  proto::ExecutorMetadata metadata;
  const auto add_state_buffer = [&metadata](const std::string& name,
                                            proto::StateBuffer::Type type) {
    proto::StateBuffer* state_buffer =
        metadata.mutable_llm_executor_metadata()->add_state_buffers();
    state_buffer->set_decode_input_name(name);
    state_buffer->set_type(type);
    state_buffer->set_sequence_axis(2);
  };
  add_state_buffer("kv_cache_k_0", proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE);
  add_state_buffer("kv_cache_v_0", proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LitertState> state,
      LitertState::Create(*env_, *model_, "prefill_8", &metadata,
                          LitertState::AllocationPolicy::kInplace,
                          /*batch_size=*/1));

  EXPECT_THAT(FindVerifySignatures(*model_, "decode", *state,
                                   /*selected_signatures=*/{},
                                   /*has_embedding_lookup=*/false,
                                   /*has_per_layer_embedding_lookup=*/false),
              IsOkAndHolds(UnorderedElementsAre(
                  Unusable("verify", "cannot be rewound"),
                  Unusable("verify_8", "cannot be rewound"))));
}

TEST_F(FindVerifySignaturesTest, EmbeddingsMustHaveTheShapeOfDecodes) {
  ASSERT_NO_FATAL_FAILURE(LoadFakeLm(kEmbeddingInputInvalidVerifyLm));
  EXPECT_THAT(Find({}, /*has_embedding_lookup=*/true),
              IsOkAndHolds(UnorderedElementsAre(
                  Usable("verify", 4),
                  Unusable("verify_embedding_rows",
                           "embeddings must have the shape [1, 4, 4]"),
                  Unusable("verify_embedding_dim",
                           "embeddings must have the shape [1, 4, 4]"))));
}

// Holds the tensors of another KV cache, but reports fewer entries.
class FewerEntriesState : public StateInterface {
 public:
  FewerEntriesState(const StateInterface& state, int num_entries)
      : state_(state), num_entries_(num_entries) {}

  int GetNumEntries() const override { return num_entries_; }
  int GetBatchSize() const override { return state_.GetBatchSize(); }
  bool Contains(absl::string_view tensor_name) const override {
    return state_.Contains(tensor_name);
  }
  bool IsRewindable() const override { return state_.IsRewindable(); }
  absl::StatusOr<std::string> Serialize() const override {
    return absl::UnimplementedError("Serialize");
  }
  absl::Status Load(absl::string_view) override {
    return absl::UnimplementedError("Load");
  }
  absl::Status SelectAndCopyFrom(StateInterface&, int) override {
    return absl::UnimplementedError("SelectAndCopyFrom");
  }
  absl::Status BroadcastAndCopyFrom(StateInterface&) override {
    return absl::UnimplementedError("BroadcastAndCopyFrom");
  }
  absl::StatusOr<std::unique_ptr<StateInterface>> DeepCopy() const override {
    return absl::UnimplementedError("DeepCopy");
  }
  absl::Status Clear() override { return absl::UnimplementedError("Clear"); }

 private:
  const StateInterface& state_;
  const int num_entries_;
};

TEST_F(FindVerifySignaturesTest, WidthMustNotExceedTheKvCacheSize) {
  ASSERT_NO_FATAL_FAILURE(LoadFakeLm(kTokenInputLm));
  const FewerEntriesState state(*state_, /*num_entries=*/6);
  EXPECT_THAT(FindVerifySignatures(*model_, "decode", state,
                                   /*selected_signatures=*/{},
                                   /*has_embedding_lookup=*/false,
                                   /*has_per_layer_embedding_lookup=*/false),
              IsOkAndHolds(UnorderedElementsAre(
                  Usable("verify", 4),
                  Unusable("verify_8", "exceeds the KV cache size 6"))));
}

class LlmLiteRtDraftVerifierTest : public LlmLiteRtVerifierTest {
 protected:
  // Loads `lm` and creates `draft_verifier_` for it, restricted to
  // `selected_signatures` if not empty. The draft verifier records the
  // signature of every pass in `passes_`.
  void CreateDraftVerifier(const FakeLm& lm,
                           std::vector<std::string> selected_signatures = {}) {
    ASSERT_NO_FATAL_FAILURE(LoadFakeLm(lm));
    ASSERT_OK_AND_ASSIGN(auto model_assets,
                         ModelAssets::Create(FakeLmModelPath(lm.model_file)));
    ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                            model_assets, Backend::CPU));
    settings.SetSelectedSignatures(std::move(selected_signatures));
    settings_ = std::make_unique<LlmExecutorSettings>(std::move(settings));
    ASSERT_OK_AND_ASSIGN(
        draft_verifier_,
        LlmLiteRtDraftVerifier::Create(
            *env_, *model_, "decode", *state_, *settings_,
            embedding_lookup_.get(),
            /*per_layer_embedding_lookup=*/nullptr,
            /*executor_metadata=*/nullptr,
            [this](absl::string_view signature_key,
                   absl::flat_hash_map<absl::string_view, TensorBuffer>&
                       input_buffers,
                   absl::flat_hash_map<absl::string_view, TensorBuffer>&
                       output_buffers) -> absl::Status {
              passes_.push_back(std::string(signature_key));
              bool async = true;
              LITERT_RETURN_IF_ERROR(model_->RunAsync(
                  signature_key, input_buffers, output_buffers, async));
              return absl::OkStatus();
            }));
  }

  std::unique_ptr<LlmExecutorSettings> settings_;
  std::unique_ptr<LlmLiteRtDraftVerifier> draft_verifier_;
  // The signatures of the passes, in order.
  std::vector<std::string> passes_;
};

TEST_F(LlmLiteRtDraftVerifierTest, SupportsModelsWithAUsableVerifySignature) {
  ASSERT_NO_FATAL_FAILURE(CreateDraftVerifier(kTokenInputLm));
  EXPECT_OK(draft_verifier_->CheckSupport());
}

TEST_F(LlmLiteRtDraftVerifierTest, DoesntSupportModelsWithoutVerifySignatures) {
  ASSERT_NO_FATAL_FAILURE(CreateDraftVerifier(kNoVerifyLm));
  EXPECT_THAT(
      draft_verifier_->CheckSupport(),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("has none")));
}

TEST_F(LlmLiteRtDraftVerifierTest, ReportsWhyNoVerifySignatureIsUsable) {
  ASSERT_NO_FATAL_FAILURE(
      CreateDraftVerifier(kTokenInputLm, {"prefill_8", "decode"}));
  EXPECT_THAT(draft_verifier_->CheckSupport(),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("verify: "), HasSubstr("verify_8: "))));
}

TEST_F(LlmLiteRtDraftVerifierTest, ChecksWhetherAPassFitsIntoTheKvCache) {
  ASSERT_NO_FATAL_FAILURE(CreateDraftVerifier(kTokenInputLm));
  EXPECT_TRUE(draft_verifier_->PassFits(/*position=*/3, kFakeLmContextSize));
  EXPECT_TRUE(draft_verifier_->PassFits(/*position=*/60, kFakeLmContextSize));
  // A pass of width 4 at position 61 would end past the 64 KV cache entries.
  EXPECT_FALSE(draft_verifier_->PassFits(/*position=*/61, kFakeLmContextSize));
}

TEST_F(LlmLiteRtDraftVerifierTest,
       PassesUseTheNarrowestWidthThatTakesTheDraft) {
  ASSERT_NO_FATAL_FAILURE(CreateDraftVerifier(kTokenInputLm));
  const std::vector<int> context = FakeLmContinuation({3}, /*num_tokens=*/11);
  const absl::Span<const int> drafts =
      absl::MakeConstSpan(context).subspan(1, 10);
  // The widest pass takes 7 draft tokens, and its last row accepts the eighth,
  // which becomes the pending token of the next pass.
  EXPECT_THAT(draft_verifier_->VerifyPass(
                  /*position=*/0, context[0], drafts, *state_,
                  /*constrained_decoder=*/nullptr,
                  /*feed_pending_token=*/false, /*random_state=*/nullptr),
              IsOkAndHolds(FieldsAre(8, Eq(std::nullopt), 0)));
  // The narrowest pass takes the last 2 draft tokens.
  EXPECT_THAT(draft_verifier_->VerifyPass(
                  /*position=*/8, context[8], drafts.subspan(8), *state_,
                  /*constrained_decoder=*/nullptr,
                  /*feed_pending_token=*/false, /*random_state=*/nullptr),
              IsOkAndHolds(FieldsAre(2, Optional(context[11]), 0)));
  EXPECT_THAT(passes_, ElementsAre("verify_8", "verify"));
}

TEST_F(LlmLiteRtDraftVerifierTest, PassesFailIfNoneFitsIntoTheKvCache) {
  ASSERT_NO_FATAL_FAILURE(CreateDraftVerifier(kTokenInputLm));
  EXPECT_THAT(draft_verifier_->VerifyPass(
                  /*position=*/61, /*pending_token=*/3, {1}, *state_,
                  /*constrained_decoder=*/nullptr,
                  /*feed_pending_token=*/false, /*random_state=*/nullptr),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_THAT(passes_, IsEmpty());
}

TEST_F(LlmLiteRtDraftVerifierTest, PassesSampleWithTheSamplerConfig) {
  ASSERT_NO_FATAL_FAILURE(CreateDraftVerifier(kTokenInputLm));
  draft_verifier_->SetSamplerConfig(SampledParams(/*seed=*/0));
  RandomState random_state = RandomState::FromSeed(7);
  ASSERT_OK(draft_verifier_->VerifyPass(
      /*position=*/0, /*pending_token=*/3, {1, 4}, *state_,
      /*constrained_decoder=*/nullptr, /*feed_pending_token=*/false,
      &random_state));
  EXPECT_NE(random_state.sampling, RandomState::FromSeed(7).sampling);
}

TEST_F(LlmLiteRtDraftVerifierTest, SampledPassesNeedARandomState) {
  ASSERT_NO_FATAL_FAILURE(CreateDraftVerifier(kTokenInputLm));
  draft_verifier_->SetSamplerConfig(SampledParams(/*seed=*/0));
  EXPECT_THAT(draft_verifier_->VerifyPass(
                  /*position=*/0, /*pending_token=*/3, {1, 4}, *state_,
                  /*constrained_decoder=*/nullptr,
                  /*feed_pending_token=*/false, /*random_state=*/nullptr),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  // It failed before the pass.
  EXPECT_THAT(passes_, IsEmpty());
}

TEST_F(LlmLiteRtDraftVerifierTest, PassesMaskTheRowsWithTheConstrainedDecoder) {
  ASSERT_NO_FATAL_FAILURE(CreateDraftVerifier(kTokenInputLm));
  // The fake LM predicts none of the forced tokens.
  FakeConstraint constraint({10, 11, 12, 13, 14, 15}, kFakeLmVocabSize);
  ASSERT_OK_AND_ASSIGN(auto decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));
  // A pending token from a prefill is not fed to the decoder.
  EXPECT_THAT(
      draft_verifier_->VerifyPass(
          /*position=*/0, /*pending_token=*/3, {10, 11}, *state_, decoder.get(),
          /*feed_pending_token=*/false, /*random_state=*/nullptr),
      IsOkAndHolds(FieldsAre(2, Optional(12), 0)));
  // The decoder's state follows the accepted draft tokens, but not the new
  // pending token.
  ASSERT_OK_AND_ASSIGN(const Constraint::State* state, decoder->GetState(0));
  EXPECT_EQ(NumForcedTokens(*state), 2);

  // A decoded pending token is fed to the decoder first.
  EXPECT_THAT(
      draft_verifier_->VerifyPass(
          /*position=*/3, /*pending_token=*/12, {13, 0}, *state_, decoder.get(),
          /*feed_pending_token=*/true, /*random_state=*/nullptr),
      IsOkAndHolds(FieldsAre(1, Optional(14), 0)));
  ASSERT_OK_AND_ASSIGN(state, decoder->GetState(0));
  EXPECT_EQ(NumForcedTokens(*state), 4);
}

TEST_F(LlmLiteRtDraftVerifierTest,
       PassesKeepTheDecodersStateIfNoDraftTokenIsAccepted) {
  ASSERT_NO_FATAL_FAILURE(CreateDraftVerifier(kTokenInputLm));
  FakeConstraint constraint({10, 11, 12}, kFakeLmVocabSize);
  ASSERT_OK_AND_ASSIGN(auto decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));
  ASSERT_OK_AND_ASSIGN(const Constraint::State* state, decoder->GetState(0));
  EXPECT_THAT(
      draft_verifier_->VerifyPass(
          /*position=*/0, /*pending_token=*/3, {0}, *state_, decoder.get(),
          /*feed_pending_token=*/false, /*random_state=*/nullptr),
      IsOkAndHolds(FieldsAre(0, Optional(10), 0)));
  ASSERT_OK_AND_ASSIGN(const Constraint::State* new_state,
                       decoder->GetState(0));
  EXPECT_EQ(new_state, state);
  EXPECT_EQ(NumForcedTokens(*new_state), 0);
}

TEST_F(LlmLiteRtDraftVerifierTest, PassesAcceptDraftTokensWithTheLenience) {
  ASSERT_NO_FATAL_FAILURE(CreateDraftVerifier(kTokenInputLm));
  ASSERT_OK(draft_verifier_->SetLenience(1.0f));
  RandomState random_state;
  // The fake LM predicts 3 after the pending token 3, and 9 after 3, 5.
  EXPECT_THAT(
      draft_verifier_->VerifyPass(
          /*position=*/0, /*pending_token=*/3, {5, 0}, *state_,
          /*constrained_decoder=*/nullptr,
          /*feed_pending_token=*/false, &random_state),
      IsOkAndHolds(FieldsAre(2, Optional(FakeLmNextToken({3, 5, 0})), 2)));
  // Exact again.
  ASSERT_OK(draft_verifier_->SetLenience(0.0f));
  EXPECT_THAT(
      draft_verifier_->VerifyPass(
          /*position=*/3, /*pending_token=*/10, {5, 0}, *state_,
          /*constrained_decoder=*/nullptr,
          /*feed_pending_token=*/false, /*random_state=*/nullptr),
      IsOkAndHolds(FieldsAre(0, Optional(FakeLmNextToken({3, 5, 0, 10})), 0)));
}

TEST_F(LlmLiteRtDraftVerifierTest,
       LenientPassesDrawFromTheDraftVerifierLenienceStream) {
  ASSERT_NO_FATAL_FAILURE(CreateDraftVerifier(kTokenInputLm));
  ASSERT_OK(draft_verifier_->SetLenience(0.5f));
  // Returns whether each of 32 passes leniently accepts the draft token 0,
  // which the fake LM doesn't predict after the pending token 3.
  auto lenient_accepts =
      [&](RandomState& random_state) -> absl::StatusOr<std::vector<int>> {
    std::vector<int> accepts;
    for (int i = 0; i < 32; ++i) {
      ABSL_ASSIGN_OR_RETURN(VerifyPassOutcome outcome,
                            draft_verifier_->VerifyPass(
                                /*position=*/0, /*pending_token=*/3, {0},
                                *state_, /*constrained_decoder=*/nullptr,
                                /*feed_pending_token=*/false, &random_state));
      accepts.push_back(outcome.num_lenient_accepted);
    }
    return accepts;
  };
  RandomState random_state = RandomState::FromSeed(0);
  const RandomState copy = random_state;
  ASSERT_OK_AND_ASSIGN(const std::vector<int> first,
                       lenient_accepts(random_state));
  EXPECT_THAT(first, AllOf(Contains(0), Contains(1)));
  // Only the draft verifier's lenience stream advanced.
  EXPECT_EQ(random_state.sampling, copy.sampling);
  EXPECT_EQ(random_state.drafter_lenience, copy.drafter_lenience);
  EXPECT_NE(random_state.draft_verifier_lenience, copy.draft_verifier_lenience);
  // The same state continues the stream, and a copy of the earlier state
  // repeats it.
  EXPECT_THAT(lenient_accepts(random_state), IsOkAndHolds(Ne(first)));
  RandomState repeat = copy;
  EXPECT_THAT(lenient_accepts(repeat), IsOkAndHolds(first));
}

TEST_F(LlmLiteRtDraftVerifierTest, LenientPassesNeedARandomState) {
  ASSERT_NO_FATAL_FAILURE(CreateDraftVerifier(kTokenInputLm));
  ASSERT_OK(draft_verifier_->SetLenience(0.5f));
  EXPECT_THAT(draft_verifier_->VerifyPass(
                  /*position=*/0, /*pending_token=*/3, {0}, *state_,
                  /*constrained_decoder=*/nullptr,
                  /*feed_pending_token=*/false, /*random_state=*/nullptr),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(passes_, IsEmpty());
}

TEST_F(LlmLiteRtDraftVerifierTest, LenienceMustBeBetweenZeroAndOne) {
  ASSERT_NO_FATAL_FAILURE(CreateDraftVerifier(kTokenInputLm));
  EXPECT_OK(draft_verifier_->SetLenience(0.0f));
  EXPECT_OK(draft_verifier_->SetLenience(1.0f));
  for (float lenience :
       {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_THAT(draft_verifier_->SetLenience(lenience),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(DraftConstraintStatesTest, MasksFollowTheDraftTokens) {
  StrictFakeConstraint constraint({5, 6, 7, 8});
  const std::unique_ptr<Constraint::State> start = constraint.Start();
  DraftConstraintStates states(constraint, *start);
  EXPECT_EQ(states.num_tokens(), 0);
  ASSERT_OK_AND_ASSIGN(const LogitMask* mask, states.NextMask());
  EXPECT_TRUE(AllowsOnly(mask, 5));
  ASSERT_OK(states.Append(5));
  // Computes the mask of the token first.
  ASSERT_OK(states.Append(6));
  EXPECT_EQ(states.num_tokens(), 2);

  ASSERT_OK_AND_ASSIGN(auto masks, states.PassMasks(/*width=*/4));
  ASSERT_EQ(masks.size(), 4);
  EXPECT_TRUE(AllowsOnly(masks[0].get(), 5));
  EXPECT_TRUE(AllowsOnly(masks[1].get(), 6));
  EXPECT_TRUE(AllowsOnly(masks[2].get(), 7));
  // The padding row.
  EXPECT_EQ(masks[3], nullptr);
  // Every mask is computed once.
  EXPECT_EQ(constraint.num_masks(), 3);
}

TEST(DraftConstraintStatesTest, AppendFailsForADisallowedToken) {
  StrictFakeConstraint constraint({5, 6, 7});
  const std::unique_ptr<Constraint::State> start = constraint.Start();
  DraftConstraintStates states(constraint, *start);
  ASSERT_OK(states.Append(5));
  EXPECT_THAT(states.Append(9), StatusIs(absl::StatusCode::kInvalidArgument));
  // The draft is unchanged.
  EXPECT_EQ(states.num_tokens(), 1);
  ASSERT_OK(states.Append(6));
  EXPECT_EQ(states.num_tokens(), 2);
}

TEST(DraftConstraintStatesTest, PassMasksNeedARowForEveryAppendedToken) {
  StrictFakeConstraint constraint({5, 6, 7});
  const std::unique_ptr<Constraint::State> start = constraint.Start();
  DraftConstraintStates states(constraint, *start);
  ASSERT_OK(states.Append(5));
  ASSERT_OK(states.Append(6));
  // A pass with a row for each appended token doesn't need the next mask.
  ASSERT_OK_AND_ASSIGN(auto masks, states.PassMasks(/*width=*/2));
  ASSERT_EQ(masks.size(), 2);
  EXPECT_TRUE(AllowsOnly(masks[0].get(), 5));
  EXPECT_TRUE(AllowsOnly(masks[1].get(), 6));
  EXPECT_EQ(constraint.num_masks(), 2);
  EXPECT_THAT(states.PassMasks(/*width=*/1),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(DraftConstraintStatesTest, TakeStateReturnsTheStateAfterTheDraftTokens) {
  StrictFakeConstraint constraint({5, 6, 7});
  const std::unique_ptr<Constraint::State> start = constraint.Start();
  DraftConstraintStates states(constraint, *start);
  ASSERT_OK(states.Append(5));
  ASSERT_OK(states.Append(6));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint::State> state,
                       states.TakeState(1));
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(NumForcedTokens(*state), 1);
  EXPECT_THAT(states.TakeState(3), StatusIs(absl::StatusCode::kInternal));
}

TEST(DraftConstraintStatesTest, TakeStateReturnsNullForTheCallersStartState) {
  StrictFakeConstraint constraint({5, 6, 7});
  const std::unique_ptr<Constraint::State> start = constraint.Start();
  DraftConstraintStates states(constraint, *start);
  ASSERT_OK(states.Append(5));
  EXPECT_THAT(states.TakeState(0), IsOkAndHolds(IsNull()));
}

TEST(DraftConstraintStatesTest, TakeStateMovesOutAnOwnedStartState) {
  StrictFakeConstraint constraint({5, 6, 7});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint::State> start,
                       constraint.ComputeNext(*constraint.Start(), 5));
  DraftConstraintStates states(constraint, std::move(start));
  ASSERT_OK_AND_ASSIGN(const LogitMask* mask, states.NextMask());
  EXPECT_TRUE(AllowsOnly(mask, 6));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint::State> state,
                       states.TakeState(0));
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(NumForcedTokens(*state), 1);
}

constexpr int kLargeKvCache = 1000;

TEST(SelectVerifyWidthTest, PicksTheSmallestWidthThatTakesAllDrafts) {
  // A pass takes the pending token and the drafts.
  EXPECT_THAT(SelectVerifyWidth({4, 8, 16}, /*num_drafts=*/3, /*position=*/0,
                                kLargeKvCache),
              Optional(4));
  EXPECT_THAT(SelectVerifyWidth({4, 8, 16}, /*num_drafts=*/4, /*position=*/0,
                                kLargeKvCache),
              Optional(8));
  EXPECT_THAT(SelectVerifyWidth({16, 8, 4}, /*num_drafts=*/15, /*position=*/0,
                                kLargeKvCache),
              Optional(16));
}

TEST(SelectVerifyWidthTest, PicksTheLargestWidthIfNoneTakesAllDrafts) {
  EXPECT_THAT(SelectVerifyWidth({4, 16, 8}, /*num_drafts=*/16, /*position=*/0,
                                kLargeKvCache),
              Optional(16));
}

TEST(SelectVerifyWidthTest, OnlyCountsWidthsThatFitIntoTheKvCache) {
  // At position 50 of 64 entries, a pass of width 16 would write past the end.
  EXPECT_THAT(SelectVerifyWidth({4, 8, 16}, /*num_drafts=*/10, /*position=*/50,
                                /*kv_cache_size=*/64),
              Optional(8));
  EXPECT_THAT(SelectVerifyWidth({4, 8, 16}, /*num_drafts=*/10, /*position=*/60,
                                /*kv_cache_size=*/64),
              Optional(4));
  EXPECT_EQ(SelectVerifyWidth({4, 8, 16}, /*num_drafts=*/1, /*position=*/61,
                              /*kv_cache_size=*/64),
            std::nullopt);
  EXPECT_EQ(
      SelectVerifyWidth({}, /*num_drafts=*/1, /*position=*/0, kLargeKvCache),
      std::nullopt);
}

TEST(EvaluateVerifyPassTest, MismatchYieldsTheCorrection) {
  // Inputs: pending, 10, 20, 30.
  EXPECT_THAT(EvaluateVerifyPass({10, 25, 30, 40}, {10, 20, 30, 40},
                                 /*num_draft_inputs=*/3),
              FieldsAre(1, Optional(25), 0));
  EXPECT_THAT(EvaluateVerifyPass({11, 20, 30, 40}, {10, 20, 30},
                                 /*num_draft_inputs=*/3),
              FieldsAre(0, Optional(11), 0));
}

TEST(EvaluateVerifyPassTest, WholeDraftInsideThePassYieldsTheNextToken) {
  EXPECT_THAT(EvaluateVerifyPass({10, 20, 99}, {10, 20},
                                 /*num_draft_inputs=*/2),
              FieldsAre(2, Optional(99), 0));
}

TEST(EvaluateVerifyPassTest, TheLastTokenChecksTheDraftTokenAfterTheInputs) {
  // Accepted: the next draft token becomes the pending token.
  EXPECT_THAT(EvaluateVerifyPass({10, 20, 30, 40}, {10, 20, 30, 40, 50},
                                 /*num_draft_inputs=*/3),
              FieldsAre(4, Eq(std::nullopt), 0));
  // Rejected: the token is the correction.
  EXPECT_THAT(EvaluateVerifyPass({10, 20, 30, 41}, {10, 20, 30, 40, 50},
                                 /*num_draft_inputs=*/3),
              FieldsAre(3, Optional(41), 0));
}

TEST(EvaluateVerifyPassTest, PassOfOnlyThePendingToken) {
  EXPECT_THAT(EvaluateVerifyPass({7}, {7}, /*num_draft_inputs=*/0),
              FieldsAre(1, Eq(std::nullopt), 0));
  EXPECT_THAT(EvaluateVerifyPass({7}, {}, /*num_draft_inputs=*/0),
              FieldsAre(0, Optional(7), 0));
}

// Lenient acceptance: r = (1 - c) * p + c * delta(draft).

TEST(EvaluateVerifyPassTest, LenienceZeroIsExact) {
  std::mt19937_64 rng(42);
  std::uniform_int_distribution<int> token(0, 3);
  for (int trial = 0; trial < 1000; ++trial) {
    std::vector<int> drafts(4);
    std::vector<int> pass_tokens(5);
    for (int& t : drafts) t = token(rng);
    for (int& t : pass_tokens) t = token(rng);
    int uniform_calls = 0;
    const VerifyPassOutcome outcome =
        EvaluateVerifyPass(pass_tokens, drafts, /*num_draft_inputs=*/4,
                           /*lenience=*/0.0f, [&](int) {
                             ++uniform_calls;
                             return 0.0;
                           });
    const VerifyPassOutcome exact =
        EvaluateVerifyPass(pass_tokens, drafts, /*num_draft_inputs=*/4);
    EXPECT_EQ(outcome.num_accepted, exact.num_accepted);
    EXPECT_EQ(outcome.next_token, exact.next_token);
    EXPECT_EQ(outcome.num_lenient_accepted, 0);
    EXPECT_EQ(uniform_calls, 0);
  }
}

TEST(EvaluateVerifyPassTest, LenienceOneAcceptsEverything) {
  EXPECT_THAT(EvaluateVerifyPass({11, 21, 30, 99}, {10, 20, 30},
                                 /*num_draft_inputs=*/3, /*lenience=*/1.0f,
                                 [](int) { return 0.999999; }),
              FieldsAre(3, Optional(99), 2));
}

TEST(EvaluateVerifyPassTest, LenienceDrawsAUniformOnlyOnMismatch) {
  std::vector<int> positions;
  EXPECT_THAT(EvaluateVerifyPass({10, 25, 31, 99}, {10, 20, 30},
                                 /*num_draft_inputs=*/3, /*lenience=*/0.5f,
                                 [&](int i) {
                                   positions.push_back(i);
                                   // Accepts draft token 1, rejects 2.
                                   return i == 1 ? 0.1 : 0.9;
                                 }),
              FieldsAre(2, Optional(31), 1));
  EXPECT_THAT(positions, ElementsAre(1, 2));
}

TEST(EvaluateVerifyPassTest, LenienceAppliesToTheDraftTokenAfterTheInputs) {
  EXPECT_THAT(EvaluateVerifyPass({10, 20, 31}, {10, 20, 30, 40},
                                 /*num_draft_inputs=*/2, /*lenience=*/0.5f,
                                 [](int) { return 0.1; }),
              FieldsAre(3, Eq(std::nullopt), 1));
}

// A mismatching draft token at position i is accepted iff uniform(i) < c.
// Each trial evaluates one random pass at increasing lenience values c, all
// reading the same uniforms. With the same uniforms, raising c only turns
// rejections into acceptances, so the accepted prefix can't shrink.
TEST(EvaluateVerifyPassTest, AcceptanceIsMonotoneInLenience) {
  std::mt19937_64 rng(7);
  // A 3-token vocabulary makes a draft token match about 1/3 of the time, so
  // passes mix exact matches, lenient acceptances and rejections.
  std::uniform_int_distribution<int> token(0, 2);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const std::vector<float> lenience = {0.0f, 0.1f, 0.25f, 0.5f, 0.75f, 1.0f};
  for (int trial = 0; trial < 2000; ++trial) {
    std::vector<int> drafts(5);
    // The pass samples one token per draft token plus one after the last.
    std::vector<int> pass_tokens(6);
    // Drawn once per trial and shared by all c, instead of drawing fresh
    // uniforms per call, which would make the property hold only on average.
    std::vector<double> uniforms(5);
    for (int& t : drafts) t = token(rng);
    for (int& t : pass_tokens) t = token(rng);
    for (double& u : uniforms) u = unit(rng);
    int previous = -1;
    for (const float c : lenience) {
      const int accepted =
          EvaluateVerifyPass(pass_tokens, drafts, /*num_draft_inputs=*/5, c,
                             [&](int i) { return uniforms[i]; })
              .num_accepted;
      EXPECT_GE(accepted, previous);
      previous = accepted;
    }
  }
}

TEST(ValidateDraftTokenIdsTest, AcceptsTokenIdsOfTheVocabulary) {
  EXPECT_OK(ValidateDraftTokenIds({0, 5, 31}, /*vocab_size=*/32));
}

TEST(ValidateDraftTokenIdsTest, RejectsEmptyDrafts) {
  EXPECT_THAT(ValidateDraftTokenIds({}, /*vocab_size=*/32),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ValidateDraftTokenIdsTest, RejectsTokenIdsOutsideTheVocabulary) {
  EXPECT_THAT(ValidateDraftTokenIds({1, 32}, /*vocab_size=*/32),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateDraftTokenIds({-1}, /*vocab_size=*/32),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// `third_party/tensorflow/lite/schema/schema_generated.h` is used directly for
// OSS/Copybara compatibility.
// NOLINTBEGIN(misc-include-cleaner)

std::vector<uint8_t> BuildStepStateVerifyModel(
    bool omit_ple_ng_vstep1 = false) {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector(
      {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD)});
  auto buffers = builder.CreateVector({tflite::CreateBuffer(builder)});
  auto tensor = [&](const std::vector<int32_t>& dims, tflite::TensorType type,
                    absl::string_view name) {
    return tflite::CreateTensor(builder, builder.CreateVector(dims), type, 0,
                                builder.CreateString(std::string(name)));
  };
  auto add = [&](int32_t a, int32_t b, int32_t out) {
    return tflite::CreateOperator(builder, 0, builder.CreateVector({a, b}),
                                  builder.CreateVector({out}),
                                  tflite::BuiltinOptions_AddOptions,
                                  tflite::CreateAddOptions(builder).Union());
  };
  // Width = 3, vocab = 4, state shape = [1, 4].
  // Inputs: 0=tokens, 1=input_pos, 2=kv_cache_r_0, 3=kv_cache_ple_ng_0
  // Outputs: 4=logits, 5=kv_cache_r_0, 6=kv_cache_ple_ng_0,
  //          7=kv_cache_vstep0_r_0, 8=kv_cache_vstep1_r_0,
  //          9=kv_cache_vstep0_ple_ng_0, 10=kv_cache_vstep1_ple_ng_0,
  //          11=kv_cache_vstep5_r_0 (out-of-range, must be ignored),
  //          12=kv_cache_vstepbad_r_0 (malformed, must be ignored).
  auto tensors = builder.CreateVector({
      tensor({1, 3}, tflite::TensorType_INT32, "tokens"),
      tensor({3}, tflite::TensorType_INT32, "input_pos"),
      tensor({1, 4}, tflite::TensorType_FLOAT32, "kv_cache_r_0"),
      tensor({1, 4}, tflite::TensorType_FLOAT32, "kv_cache_ple_ng_0"),
      tensor({1, 3, 4}, tflite::TensorType_FLOAT32, "logits"),
      tensor({1, 4}, tflite::TensorType_FLOAT32, "kv_cache_r_0_out"),
      tensor({1, 4}, tflite::TensorType_FLOAT32, "kv_cache_ple_ng_0_out"),
      tensor({1, 4}, tflite::TensorType_FLOAT32, "kv_cache_vstep0_r_0"),
      tensor({1, 4}, tflite::TensorType_FLOAT32, "kv_cache_vstep1_r_0"),
      tensor({1, 4}, tflite::TensorType_FLOAT32, "kv_cache_vstep0_ple_ng_0"),
      tensor({1, 4}, tflite::TensorType_FLOAT32, "kv_cache_vstep1_ple_ng_0"),
      tensor({1, 4}, tflite::TensorType_FLOAT32, "kv_cache_vstep5_r_0"),
      tensor({1, 4}, tflite::TensorType_FLOAT32, "kv_cache_vstepbad_r_0"),
  });
  auto ops = builder.CreateVector({
      add(2, 2, 5),
      add(3, 3, 6),
      add(2, 2, 7),
      add(2, 2, 8),
      add(3, 3, 9),
      add(3, 3, 10),
      add(2, 2, 11),
      add(2, 2, 12),
  });
  std::vector<int32_t> sg_outputs = {4, 5, 6, 7, 8, 9};
  if (!omit_ple_ng_vstep1) {
    sg_outputs.push_back(10);
  }
  sg_outputs.push_back(11);
  sg_outputs.push_back(12);
  auto subgraphs = builder.CreateVector({tflite::CreateSubGraph(
      builder, tensors, builder.CreateVector({0, 1, 2, 3}),
      builder.CreateVector(sg_outputs), ops, builder.CreateString("verify"))});
  auto sig_defs = builder.CreateVector({tflite::CreateSignatureDef(
      builder,
      builder.CreateVector({
          tflite::CreateTensorMap(builder, builder.CreateString("tokens"), 0),
          tflite::CreateTensorMap(builder, builder.CreateString("input_pos"),
                                  1),
          tflite::CreateTensorMap(builder, builder.CreateString("kv_cache_r_0"),
                                  2),
          tflite::CreateTensorMap(builder,
                                  builder.CreateString("kv_cache_ple_ng_0"), 3),
      }),
      builder.CreateVector([&]() {
        std::vector<flatbuffers::Offset<tflite::TensorMap>> outs = {
            tflite::CreateTensorMap(builder, builder.CreateString("logits"), 4),
            tflite::CreateTensorMap(builder,
                                    builder.CreateString("kv_cache_r_0"), 5),
            tflite::CreateTensorMap(
                builder, builder.CreateString("kv_cache_ple_ng_0"), 6),
            tflite::CreateTensorMap(
                builder, builder.CreateString("kv_cache_vstep0_r_0"), 7),
            tflite::CreateTensorMap(
                builder, builder.CreateString("kv_cache_vstep1_r_0"), 8),
            tflite::CreateTensorMap(
                builder, builder.CreateString("kv_cache_vstep0_ple_ng_0"), 9),
        };
        if (!omit_ple_ng_vstep1) {
          outs.push_back(tflite::CreateTensorMap(
              builder, builder.CreateString("kv_cache_vstep1_ple_ng_0"), 10));
        }
        outs.push_back(tflite::CreateTensorMap(
            builder, builder.CreateString("kv_cache_vstep5_r_0"), 11));
        outs.push_back(tflite::CreateTensorMap(
            builder, builder.CreateString("kv_cache_vstepbad_r_0"), 12));
        return outs;
      }()),
      builder.CreateString("verify"), 0)});
  auto model = tflite::CreateModel(builder, /*version=*/3, opcodes, subgraphs,
                                   builder.CreateString("step_state_verify"),
                                   buffers, /*metadata_buffer=*/0,
                                   /*metadata=*/0, sig_defs);
  builder.Finish(model, "TFL3");
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

std::vector<uint8_t> BuildWindowedPleVerifyModel() {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector(
      {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD)});
  auto buffers = builder.CreateVector({tflite::CreateBuffer(builder)});
  auto tensor = [&](const std::vector<int32_t>& dims, tflite::TensorType type,
                    absl::string_view name) {
    return tflite::CreateTensor(builder, builder.CreateVector(dims), type, 0,
                                builder.CreateString(std::string(name)));
  };
  auto add = [&](int32_t a, int32_t b, int32_t out) {
    return tflite::CreateOperator(builder, 0, builder.CreateVector({a, b}),
                                  builder.CreateVector({out}),
                                  tflite::BuiltinOptions_AddOptions,
                                  tflite::CreateAddOptions(builder).Union());
  };
  // Width = 3, window = 3 (vocab = 3), embed_dim = 1.
  auto tensors = builder.CreateVector({
      tensor({1, 3, 1}, tflite::TensorType_FLOAT32, "embeddings"),
      tensor({1, 3, 3}, tflite::TensorType_FLOAT32, "per_layer_embeddings"),
      tensor({3}, tflite::TensorType_INT32, "input_pos"),
      tensor({1, 3, 3}, tflite::TensorType_FLOAT32, "logits"),
  });
  auto ops = builder.CreateVector({add(1, 0, 3)});
  auto subgraphs = builder.CreateVector({tflite::CreateSubGraph(
      builder, tensors, builder.CreateVector({0, 1, 2}),
      builder.CreateVector({3}), ops, builder.CreateString("verify"))});
  auto sig_defs = builder.CreateVector({tflite::CreateSignatureDef(
      builder,
      builder.CreateVector({
          tflite::CreateTensorMap(builder, builder.CreateString("embeddings"),
                                  0),
          tflite::CreateTensorMap(
              builder, builder.CreateString("per_layer_embeddings"), 1),
          tflite::CreateTensorMap(builder, builder.CreateString("input_pos"),
                                  2),
      }),
      builder.CreateVector({
          tflite::CreateTensorMap(builder, builder.CreateString("logits"), 3),
      }),
      builder.CreateString("verify"), 0)});
  auto model =
      tflite::CreateModel(builder, /*version=*/3, opcodes, subgraphs,
                          builder.CreateString("windowed_ple_verify"), buffers,
                          /*metadata_buffer=*/0, /*metadata=*/0, sig_defs);
  builder.Finish(model, "TFL3");
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

// NOLINTEND(misc-include-cleaner)

TEST(LlmLiteRtVerifierStepStateTest,
     PrefillsStepStatesAndRollsBackAcceptedRowAndInputsNeedingCopy) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  std::vector<uint8_t> model_bytes = BuildStepStateVerifyModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(model_bytes.data(), model_bytes.size()),
          litert::HwAccelerators::kCpu));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  std::vector<float> observed_prefilled_vstep0_r;
  std::vector<float> observed_copied_ple_ng_input;
  LlmLiteRtVerifier::PassRunner fake_runner =
      [&](absl::string_view /*sig*/,
          absl::flat_hash_map<absl::string_view, TensorBuffer>& inputs,
          absl::flat_hash_map<absl::string_view, TensorBuffer>& outputs)
      -> absl::Status {
    // Check that PrefillRecurrentStepStates copied pre-pass kv_cache_r_0 into
    // kv_cache_vstep0_r_0 and bound the scratch copy for inputs_needing_copy.
    LITERT_ASSIGN_OR_RETURN(
        observed_prefilled_vstep0_r,
        CopyFromTensorBuffer<float>(outputs.at("kv_cache_vstep0_r_0")));
    LITERT_ASSIGN_OR_RETURN(
        observed_copied_ple_ng_input,
        CopyFromTensorBuffer<float>(inputs.at("kv_cache_ple_ng_0")));

    // Write logits picking token 2 on all 3 rows.
    std::vector<float> logits = {
        0, 0, 10, 0,  //
        0, 0, 10, 0,  //
        0, 0, 10, 0,  //
    };
    LITERT_RETURN_IF_ERROR(
        outputs.at("logits").Write<float>(absl::MakeConstSpan(logits)));
    // Write distinct values per step row so rollback selection is observable.
    const std::vector<float> v0 = {10, 10, 10, 10};
    const std::vector<float> v1 = {20, 20, 20, 20};
    const std::vector<float> v2 = {30, 30, 30, 30};
    LITERT_RETURN_IF_ERROR(outputs.at("kv_cache_vstep0_r_0")
                               .Write<float>(absl::MakeConstSpan(v0)));
    LITERT_RETURN_IF_ERROR(outputs.at("kv_cache_vstep1_r_0")
                               .Write<float>(absl::MakeConstSpan(v1)));
    LITERT_RETURN_IF_ERROR(
        outputs.at("kv_cache_r_0").Write<float>(absl::MakeConstSpan(v2)));
    LITERT_RETURN_IF_ERROR(outputs.at("kv_cache_vstep0_ple_ng_0")
                               .Write<float>(absl::MakeConstSpan(v0)));
    LITERT_RETURN_IF_ERROR(outputs.at("kv_cache_vstep1_ple_ng_0")
                               .Write<float>(absl::MakeConstSpan(v1)));
    LITERT_RETURN_IF_ERROR(
        outputs.at("kv_cache_ple_ng_0").Write<float>(absl::MakeConstSpan(v2)));
    return absl::OkStatus();
  };

  ASSERT_OK_AND_ASSIGN(
      auto verifier,
      LlmLiteRtVerifier::Create(env, model, "verify", settings,
                                /*embedding_lookup=*/nullptr,
                                /*per_layer_embedding_lookup=*/nullptr,
                                /*executor_metadata=*/nullptr,
                                std::move(fake_runner)));
  EXPECT_TRUE(verifier->has_step_states());

  auto make_state_buffers = [&]() {
    LitertState::StateBuffers sb;
    auto r_in = CreateTensorBuffer<float>({1, 4});
    EXPECT_TRUE(r_in.HasValue());
    const std::vector<float> init_r = {7, 7, 7, 7};
    EXPECT_TRUE(r_in->Write<float>(absl::MakeConstSpan(init_r)).HasValue());
    auto r_out = CreateTensorBuffer<float>({1, 4});
    EXPECT_TRUE(r_out.HasValue());
    auto ple_out = CreateTensorBuffer<float>({1, 4});
    EXPECT_TRUE(ple_out.HasValue());
    const std::vector<float> init_ple = {9, 9, 9, 9};
    EXPECT_TRUE(
        ple_out->Write<float>(absl::MakeConstSpan(init_ple)).HasValue());
    sb.input_buffers.insert_or_assign("kv_cache_r_0", std::move(*r_in));
    sb.output_buffers.insert_or_assign("kv_cache_r_0", std::move(*r_out));
    // Simulate kGpuOptimizedInplace: kv_cache_ple_ng_0 is omitted from
    // input_buffers and listed in inputs_needing_copy.
    sb.output_buffers.insert_or_assign("kv_cache_ple_ng_0",
                                       std::move(*ple_out));
    sb.inputs_needing_copy.push_back("kv_cache_ple_ng_0");
    return sb;
  };

  // Case 1: 0 drafts accepted (kept_rows = 1 -> restore vstep0 = 10).
  EXPECT_TRUE(verifier->has_step_states());
  EXPECT_OK(verifier->CheckRollingStateCopySupport());
  {
    LitertState::StateBuffers sb = make_state_buffers();
    ASSERT_OK_AND_ASSIGN(
        VerifyPassResult res,
        verifier->Verify(/*position=*/0, /*pending_token=*/0,
                         /*drafts=*/{1, 1}, sb, /*constraint_states=*/nullptr,
                         /*rng=*/nullptr));
    EXPECT_EQ(res.outcome.num_accepted, 0);
    EXPECT_EQ(verifier->last_kept_rows(), 1);
    EXPECT_THAT(observed_prefilled_vstep0_r, ElementsAre(7, 7, 7, 7));
    EXPECT_THAT(observed_copied_ple_ng_input, ElementsAre(9, 9, 9, 9));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto r_after,
        CopyFromTensorBuffer<float>(sb.output_buffers.at("kv_cache_r_0")));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto ple_after,
        CopyFromTensorBuffer<float>(sb.output_buffers.at("kv_cache_ple_ng_0")));
    EXPECT_THAT(r_after, ElementsAre(10, 10, 10, 10));
    EXPECT_THAT(ple_after, ElementsAre(10, 10, 10, 10));
  }

  // Case 2: 1 draft accepted (kept_rows = 2 -> restore vstep1 = 20).
  {
    LitertState::StateBuffers sb = make_state_buffers();
    ASSERT_OK_AND_ASSIGN(
        VerifyPassResult res,
        verifier->Verify(/*position=*/0, /*pending_token=*/0,
                         /*drafts=*/{2, 1}, sb, /*constraint_states=*/nullptr,
                         /*rng=*/nullptr));
    EXPECT_EQ(res.outcome.num_accepted, 1);
    EXPECT_EQ(verifier->last_kept_rows(), 2);
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto r_after,
        CopyFromTensorBuffer<float>(sb.output_buffers.at("kv_cache_r_0")));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto ple_after,
        CopyFromTensorBuffer<float>(sb.output_buffers.at("kv_cache_ple_ng_0")));
    EXPECT_THAT(r_after, ElementsAre(20, 20, 20, 20));
    EXPECT_THAT(ple_after, ElementsAre(20, 20, 20, 20));
  }

  // Case 3: all 2 drafts accepted (kept_rows = 3 == width -> keep final 30).
  {
    LitertState::StateBuffers sb = make_state_buffers();
    ASSERT_OK_AND_ASSIGN(
        VerifyPassResult res,
        verifier->Verify(/*position=*/0, /*pending_token=*/0,
                         /*drafts=*/{2, 2}, sb, /*constraint_states=*/nullptr,
                         /*rng=*/nullptr));
    EXPECT_EQ(res.outcome.num_accepted, 2);
    EXPECT_EQ(verifier->last_kept_rows(), 3);
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto r_after,
        CopyFromTensorBuffer<float>(sb.output_buffers.at("kv_cache_r_0")));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto ple_after,
        CopyFromTensorBuffer<float>(sb.output_buffers.at("kv_cache_ple_ng_0")));
    EXPECT_THAT(r_after, ElementsAre(30, 30, 30, 30));
    EXPECT_THAT(ple_after, ElementsAre(30, 30, 30, 30));
  }
}

TEST(LlmLiteRtVerifierStepStateTest,
     IncompleteStepStateCoverageDisablesStepStates) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  std::vector<uint8_t> model_bytes =
      BuildStepStateVerifyModel(/*omit_ple_ng_vstep1=*/true);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(model_bytes.data(), model_bytes.size()),
          litert::HwAccelerators::kCpu));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  ASSERT_OK_AND_ASSIGN(
      auto verifier,
      LlmLiteRtVerifier::Create(env, model, "verify", settings,
                                /*embedding_lookup=*/nullptr,
                                /*per_layer_embedding_lookup=*/nullptr));
  // Missing kv_cache_vstep1_ple_ng_0 clears step_states_ so callers reject
  // incomplete rollback coverage cleanly.
  EXPECT_FALSE(verifier->has_step_states());
}

TEST(LlmLiteRtVerifierStepStateTest,
     VerifyThreadsPrecedingTokensToWindowedPerLayerEmbedder) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  std::vector<uint8_t> emb_bytes =
      BuildWindowedCastEmbedderModelBuffer(/*window=*/1);
  LITERT_ASSERT_OK_AND_ASSIGN(auto emb_model,
                              Model::CreateFromBuffer(BufferRef<uint8_t>(
                                  emb_bytes.data(), emb_bytes.size())));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &emb_model,
                                     /*fully_supports_multi_modal=*/false));

  std::vector<uint8_t> ple_bytes =
      BuildWindowedCastEmbedderModelBuffer(/*window=*/3);
  LITERT_ASSERT_OK_AND_ASSIGN(auto ple_model,
                              Model::CreateFromBuffer(BufferRef<uint8_t>(
                                  ple_bytes.data(), ple_bytes.size())));
  ASSERT_OK_AND_ASSIGN(
      auto ple_lookup,
      EmbeddingLookupManager::Create(env, &ple_model,
                                     /*fully_supports_multi_modal=*/false));

  std::vector<uint8_t> verify_bytes = BuildWindowedPleVerifyModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(verify_bytes.data(), verify_bytes.size()),
          litert::HwAccelerators::kCpu));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  std::vector<float> captured_ple;
  LlmLiteRtVerifier::PassRunner spy_runner =
      [&](absl::string_view /*sig*/,
          absl::flat_hash_map<absl::string_view, TensorBuffer>& inputs,
          absl::flat_hash_map<absl::string_view, TensorBuffer>& outputs)
      -> absl::Status {
    LITERT_ASSIGN_OR_RETURN(
        captured_ple,
        CopyFromTensorBuffer<float>(inputs.at("per_layer_embeddings")));
    std::vector<float> logits(9, 0.0f);
    LITERT_RETURN_IF_ERROR(
        outputs.at("logits").Write<float>(absl::MakeConstSpan(logits)));
    return absl::OkStatus();
  };

  ASSERT_OK_AND_ASSIGN(
      auto verifier, LlmLiteRtVerifier::Create(
                         env, base_model, "verify", settings,
                         embedding_lookup.get(), ple_lookup.get(),
                         /*executor_metadata=*/nullptr, std::move(spy_runner)));

  LitertState::StateBuffers empty_state;
  // Pass tokens [10, 11] with preceding_tokens [8, 9] -> row 0 window is
  // [8, 9, 10], row 1 window is [9, 10, 11], row 2 (padding) is [0, 0, 0].
  ASSERT_OK(verifier->Run(/*position=*/2, /*ids=*/{10, 11}, empty_state,
                          /*preceding_tokens=*/{8, 9}));
  EXPECT_THAT(captured_ple, ElementsAre(8, 9, 10,   //
                                        9, 10, 11,  //
                                        0, 0, 0));
}

TEST(LlmLiteRtVerifierRollingStateGuardTest,
     AllowsHostAndRejectsNonHostNonMetalBufferTypes) {
  EXPECT_OK(LlmLiteRtVerifier::ValidateRollingStateBufferTypes({}));
  EXPECT_OK(LlmLiteRtVerifier::ValidateRollingStateBufferTypes(
      {{"kv_cache_vstep0_r_0", TensorBufferType::kHostMemory},
       {"kv_cache_r_0", TensorBufferType::kHostMemory}}));

  EXPECT_THAT(LlmLiteRtVerifier::ValidateRollingStateBufferTypes(
                  {{"kv_cache_vstep0_r_0", TensorBufferType::kHostMemory},
                   {"kv_cache_r_0", TensorBufferType::kWebGpuBuffer}}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(LlmLiteRtVerifier::ValidateRollingStateBufferTypes(
                  {{"kv_cache_ple_c_0", TensorBufferType::kWebGpuBufferFp16}}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(LlmLiteRtVerifier::ValidateRollingStateBufferTypes(
                  {{"kv_cache_c_0", TensorBufferType::kOpenClBuffer}}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(LlmLiteRtVerifier::ValidateRollingStateBufferTypes(
                  {{"kv_cache_c_0", TensorBufferType::kVulkanBuffer}}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(LlmLiteRtVerifier::ValidateRollingStateBufferTypes(
                  {{"kv_cache_c_0", TensorBufferType::kMetalTexture}}),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Metal rolling-state buffers are accepted iff a Metal region-copy handler is
  // registered, independent of host platform.
  struct ScopedMetalRegionCopy {
    explicit ScopedMetalRegionCopy(DeviceTensorBufferRegionCopyFn fn)
        : prev(RegisterDeviceTensorBufferRegionCopyFn(
              DeviceTensorBufferCopyBackend::kMetal, fn)) {}
    ~ScopedMetalRegionCopy() {
      RegisterDeviceTensorBufferRegionCopyFn(
          DeviceTensorBufferCopyBackend::kMetal, prev);
    }
    DeviceTensorBufferRegionCopyFn prev;
  };

  {
    ScopedMetalRegionCopy clear_handler(nullptr);
    EXPECT_THAT(LlmLiteRtVerifier::ValidateRollingStateBufferTypes(
                    {{"kv_cache_r_0", TensorBufferType::kMetalBuffer}}),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }
  {
    auto dummy_metal_copy =
        +[](const Environment&,
            absl::Span<const TensorBufferRegionCopy>) -> absl::StatusOr<bool> {
      return true;
    };
    ScopedMetalRegionCopy install_handler(dummy_metal_copy);
    EXPECT_OK(LlmLiteRtVerifier::ValidateRollingStateBufferTypes(
        {{"kv_cache_vstep0_r_0", TensorBufferType::kMetalBuffer},
         {"kv_cache_r_0", TensorBufferType::kMetalBufferFp16},
         {"kv_cache_ple_c_0", TensorBufferType::kMetalBufferPacked}}));
    EXPECT_THAT(LlmLiteRtVerifier::ValidateRollingStateBufferTypes(
                    {{"kv_cache_c_0", TensorBufferType::kMetalTexture}}),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }
}

}  // namespace
}  // namespace litert::lm
