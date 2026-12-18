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

#include "runtime/executor/llm_litert_mtp_drafter.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::ElementsAreArray;
using ::testing::status::StatusIs;

class TfLiteModelResources : public ModelResources {
 public:
  using ModelResources::HasTFLiteModel;

  static absl::StatusOr<std::unique_ptr<TfLiteModelResources>> Create(
      const ModelAssets& model_assets, bool with_mtp_drafter = false) {
    LITERT_ASSIGN_OR_RETURN(auto path, model_assets.GetPath());
    LITERT_ASSIGN_OR_RETURN(auto model,
                            Model::CreateFromFile(std::string(path)));
    return absl::WrapUnique(
        new TfLiteModelResources(std::move(model), with_mtp_drafter));
  }

  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType model_type) override {
    return model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE ||
           (model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER &&
            with_mtp_drafter_);
  }

  absl::StatusOr<const Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    if (model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE) {
      return &model_;
    }
    if (model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER) {
      if (with_mtp_drafter_) {
        return &model_;
      } else {
        return absl::NotFoundError("MTP Drafter model not found");
      }
    }
    return absl::UnimplementedError("Unsupported model type");
  }

  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return absl::UnimplementedError("GetTFLiteModelBuffer not implemented.");
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("GetTokenizer not implemented.");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("GetLlmMetadata not implemented.");
  }

  absl::StatusOr<std::pair<size_t, size_t>> GetWeightsSectionOffset(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return absl::UnimplementedError(
        "GetTFLiteModelSectionFileRegion not implemented.");
  }

  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    return absl::UnimplementedError("GetExecutorMetadata not implemented.");
  }

  std::optional<std::string> GetTFLiteModelBackendConstraint(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return std::nullopt;
  }

  std::optional<std::string> GetTFLiteModelPreferActivationType(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return std::nullopt;
  }

  absl::StatusOr<std::reference_wrapper<ScopedFile>> GetScopedFile() override {
    return absl::UnimplementedError("GetScopedFile not implemented.");
  }

  absl::StatusOr<FileRegion> GetTFLiteModelSectionFileRegion(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return absl::UnimplementedError(
        "GetTFLiteModelSectionFileRegion not implemented.");
  }

 private:
  explicit TfLiteModelResources(Model model, bool with_mtp_drafter = false)
      : model_(std::move(model)), with_mtp_drafter_(with_mtp_drafter) {}

  Model model_;
  bool with_mtp_drafter_;
};

TEST(LlmLiteRtMtpDrafterTest, CreateFromModelResources_MissingVerifySignature) {
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/magic_test_decode_batch.tflite";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       LlmExecutorSettings::CreateDefault(model_assets));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model, CompiledModel::Create(env, model_path.string(),
                                             litert::HwAccelerators::kCpu));
  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       TfLiteModelResources::Create(model_assets,
                                                    /*with_mtp_drafter=*/true));

  const std::filesystem::path embedder_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/dummy_embedder.tflite";
  LITERT_ASSERT_OK_AND_ASSIGN(auto embedder_model,
                              Model::CreateFromFile(embedder_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  auto drafter_or = LlmLiteRtMtpDrafter::Create(
      env, *model_resources, executor_settings, base_model, *embedding_lookup,
      /*ple_manager=*/std::nullopt);
  EXPECT_THAT(drafter_or, StatusIs(absl::StatusCode::kNotFound));
}

TEST(LlmLiteRtMtpDrafterTest,
     CreateFromModelResources_SelectedSignaturesOfTheBaseModel) {
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/magic_test_decode_batch.tflite";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       LlmExecutorSettings::CreateDefault(model_assets));
  // The selection names signatures of the base model. The drafter model here
  // has no "verify" signature, so it only compiles if the selection is not
  // applied to it.
  executor_settings.SetSelectedSignatures({"prefill", "decode", "verify"});
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model, CompiledModel::Create(env, model_path.string(),
                                             litert::HwAccelerators::kCpu));
  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       TfLiteModelResources::Create(model_assets,
                                                    /*with_mtp_drafter=*/true));

  const std::filesystem::path embedder_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/dummy_embedder.tflite";
  LITERT_ASSERT_OK_AND_ASSIGN(auto embedder_model,
                              Model::CreateFromFile(embedder_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  auto drafter_or = LlmLiteRtMtpDrafter::Create(
      env, *model_resources, executor_settings, base_model, *embedding_lookup,
      /*ple_manager=*/std::nullopt);

  // The drafter model compiled: creation got as far as looking for the verify
  // signature, which this base model lacks.
  EXPECT_THAT(drafter_or, StatusIs(absl::StatusCode::kNotFound));
}

TEST(LlmLiteRtMtpDrafterTest,
     CreateFromPreCompiledModel_MissingVerifySignature) {
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/magic_test_decode_batch.tflite";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       LlmExecutorSettings::CreateDefault(model_assets));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  LITERT_ASSERT_OK_AND_ASSIGN(auto mtp_model,
                              Model::CreateFromFile(model_path.string()));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_mtp_model,
      CompiledModel::Create(env, model_path.string(),
                            litert::HwAccelerators::kCpu));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model, CompiledModel::Create(env, model_path.string(),
                                             litert::HwAccelerators::kCpu));

  const std::filesystem::path embedder_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/dummy_embedder.tflite";
  LITERT_ASSERT_OK_AND_ASSIGN(auto embedder_model,
                              Model::CreateFromFile(embedder_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  auto drafter_or = LlmLiteRtMtpDrafter::Create(
      env, std::move(compiled_mtp_model), executor_settings, base_model,
      mtp_model, *embedding_lookup,
      /*ple_manager=*/std::nullopt);
  EXPECT_THAT(drafter_or, StatusIs(absl::StatusCode::kNotFound));
}

TEST(LlmLiteRtMtpDrafterTest, UpdateCompilationOptions) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto settings_gpu, LlmExecutorSettings::CreateDefault(
                                              model_assets, Backend::GPU));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  EXPECT_OK(UpdateCompilationOptions(settings_gpu, options));

  ASSERT_OK_AND_ASSIGN(auto settings_cpu, LlmExecutorSettings::CreateDefault(
                                              model_assets, Backend::CPU));
  EXPECT_OK(UpdateCompilationOptions(settings_cpu, options));
}

// A toy first-order "language model" over a small vocabulary, used to check
// that exact-match verification with a *sampling* verifier and a *greedy*
// drafter emits tokens from the verifier's distribution (speculative sampling).
constexpr int kVocab = 5;
using Distribution = std::array<double, kVocab>;

// Target (verifier) next-token distributions, indexed by the previous token.
constexpr std::array<Distribution, kVocab> kTarget = {{
    {0.10, 0.40, 0.20, 0.20, 0.10},
    {0.30, 0.05, 0.25, 0.10, 0.30},
    {0.15, 0.15, 0.15, 0.40, 0.15},
    {0.50, 0.10, 0.10, 0.10, 0.20},
    {0.05, 0.20, 0.45, 0.10, 0.20},
}};

// Greedy drafter proposals, indexed by the previous token. They differ from
// the argmax of `kTarget` for most rows, so rejections are frequent.
constexpr std::array<int, kVocab> kDraft = {2, 0, 3, 4, 1};

enum class Verifier { kSampled, kGreedy };

// The target distributions of `kTarget` as samplers, built once.
std::array<std::discrete_distribution<int>, kVocab> TargetSamplers() {
  std::array<std::discrete_distribution<int>, kVocab> samplers;
  for (int i = 0; i < kVocab; ++i) {
    samplers[i] =
        std::discrete_distribution<int>(kTarget[i].begin(), kTarget[i].end());
  }
  return samplers;
}

int Argmax(const Distribution& p) {
  return static_cast<int>(
      std::distance(p.begin(), std::max_element(p.begin(), p.end())));
}

// Generates the first `num_tokens` tokens after `start` with option-B MTP
// rounds of `num_draft_steps` drafted tokens each. A `kSampled` verifier
// samples every position independently from the target distribution
// conditioned on the drafted prefix; a `kGreedy` verifier picks its argmax.
std::vector<int> GenerateWithMtpRounds(
    int start, int num_tokens, int num_draft_steps, Verifier verifier,
    std::array<std::discrete_distribution<int>, kVocab>& target_samplers,
    std::mt19937_64& rng) {
  std::vector<int> emitted;
  int last = start;
  while (static_cast<int>(emitted.size()) < num_tokens) {
    std::vector<int> drafted(num_draft_steps);
    for (int i = 0; i < num_draft_steps; ++i) {
      drafted[i] = kDraft[i == 0 ? last : drafted[i - 1]];
    }
    std::vector<int> verifier_ids(num_draft_steps + 1);
    for (int i = 0; i <= num_draft_steps; ++i) {
      const int previous = i == 0 ? last : drafted[i - 1];
      verifier_ids[i] = verifier == Verifier::kSampled
                            ? target_samplers[previous](rng)
                            : Argmax(kTarget[previous]);
    }
    const VerifyPassOutcome outcome =
        EvaluateVerifyPass(verifier_ids, drafted, num_draft_steps);
    emitted.insert(emitted.end(), drafted.begin(),
                   drafted.begin() + outcome.num_accepted);
    emitted.push_back(*outcome.next_token);
    last = emitted.back();
  }
  emitted.resize(num_tokens);
  return emitted;
}

// Returns the counts of the first token emitted after `start` over `trials`
// generations.
std::vector<int64_t> CountFirstTokens(int start, Verifier verifier,
                                      int64_t trials, std::mt19937_64& rng) {
  auto target_samplers = TargetSamplers();
  std::vector<int64_t> counts(kVocab, 0);
  for (int64_t t = 0; t < trials; ++t) {
    ++counts[GenerateWithMtpRounds(start, /*num_tokens=*/1,
                                   /*num_draft_steps=*/3, verifier,
                                   target_samplers, rng)[0]];
  }
  return counts;
}

double ChiSquared(const std::vector<int64_t>& observed,
                  const std::vector<double>& expected_probs, int64_t trials) {
  double chi2 = 0.0;
  for (int i = 0; i < static_cast<int>(observed.size()); ++i) {
    const double expected = expected_probs[i] * trials;
    const double diff = observed[i] - expected;
    chi2 += diff * diff / expected;
  }
  return chi2;
}

TEST(LlmLiteRtMtpDrafterTest, SampledVerificationFirstTokenFollowsTarget) {
  constexpr int64_t kTrials = 200000;
  constexpr int kStart = 0;
  std::mt19937_64 rng(1234);
  const std::vector<int64_t> counts =
      CountFirstTokens(kStart, Verifier::kSampled, kTrials, rng);
  const std::vector<double> expected(kTarget[kStart].begin(),
                                     kTarget[kStart].end());
  // Critical value of the chi-squared distribution with 4 degrees of freedom
  // at p = 0.001.
  EXPECT_LT(ChiSquared(counts, expected, kTrials), 18.47);
}

TEST(LlmLiteRtMtpDrafterTest,
     SampledVerificationJointOfTwoTokensFollowsTarget) {
  // The second token is emitted either in the same round (after an accepted
  // draft) or in the next round (after a rejection); both paths must combine
  // into the target joint distribution p(x1 | start) * p(x2 | x1).
  constexpr int64_t kTrials = 200000;
  constexpr int kStart = 3;
  std::mt19937_64 rng(5678);
  auto target_samplers = TargetSamplers();
  std::vector<int64_t> counts(kVocab * kVocab, 0);
  for (int64_t t = 0; t < kTrials; ++t) {
    const std::vector<int> tokens =
        GenerateWithMtpRounds(kStart, /*num_tokens=*/2, /*num_draft_steps=*/3,
                              Verifier::kSampled, target_samplers, rng);
    ++counts[tokens[0] * kVocab + tokens[1]];
  }
  std::vector<double> expected(kVocab * kVocab);
  for (int a = 0; a < kVocab; ++a) {
    for (int b = 0; b < kVocab; ++b) {
      expected[a * kVocab + b] = kTarget[kStart][a] * kTarget[a][b];
    }
  }
  // Critical value of the chi-squared distribution with 24 degrees of freedom
  // at p = 0.001.
  EXPECT_LT(ChiSquared(counts, expected, kTrials), 51.18);
}

TEST(LlmLiteRtMtpDrafterTest, GreedyVerificationDoesNotFollowTarget) {
  // Control: with an argmax verifier the emitted token is deterministic, so the
  // chi-squared check of `SampledVerificationFirstTokenFollowsTarget` must
  // reject it.
  constexpr int64_t kTrials = 200000;
  constexpr int kStart = 0;
  std::mt19937_64 rng(1234);
  const std::vector<int64_t> counts =
      CountFirstTokens(kStart, Verifier::kGreedy, kTrials, rng);
  EXPECT_EQ(counts[Argmax(kTarget[kStart])], kTrials);
  const std::vector<double> expected(kTarget[kStart].begin(),
                                     kTarget[kStart].end());
  EXPECT_GT(ChiSquared(counts, expected, kTrials), 18.47);
}

TEST(LlmLiteRtMtpDrafterTest, LenientAcceptanceSamplesFromMixture) {
  // The first emitted token must follow r = (1 - c) * p + c * delta(draft).
  constexpr int64_t kTrials = 200000;
  constexpr int kStart = 0;
  constexpr float kLenience = 0.3f;
  std::mt19937_64 rng(2468);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const Distribution& p = kTarget[kStart];
  std::discrete_distribution<int> verifier(p.begin(), p.end());
  const std::vector<int> drafted = {kDraft[kStart]};
  std::vector<int64_t> counts(kVocab, 0);
  for (int64_t t = 0; t < kTrials; ++t) {
    // The bonus position is irrelevant for the first token.
    const std::vector<int> verifier_ids = {verifier(rng), 0};
    const VerifyPassOutcome outcome =
        EvaluateVerifyPass(verifier_ids, drafted, /*num_draft_inputs=*/1,
                           kLenience, [&](int) { return unit(rng); });
    ++counts[outcome.num_accepted == 1 ? drafted[0] : verifier_ids[0]];
  }
  std::vector<double> expected(kVocab);
  for (int v = 0; v < kVocab; ++v) {
    expected[v] = (1.0 - kLenience) * p[v] + (v == drafted[0] ? kLenience : 0);
  }
  // Critical value of the chi-squared distribution with 4 degrees of freedom
  // at p = 0.001.
  EXPECT_LT(ChiSquared(counts, expected, kTrials), 18.47);
  // And it is distinguishable from the unmodified target.
  const std::vector<double> target(p.begin(), p.end());
  EXPECT_GT(ChiSquared(counts, target, kTrials), 18.47);
}

// The fake MTP models of runtime/testdata: the base model, whose verify
// signature returns activations, and a drafter that drafts the tokens that the
// base model decodes next if it is given the right activation, position,
// attention mask and KV cache; see generate_checksum_fake_lm.py.
std::string FakeLmModelPath(absl::string_view file_name) {
  return (std::filesystem::path(::testing::SrcDir()) /
          "litert_lm/runtime/testdata" /
          std::string(file_name))
      .string();
}

// Returns the token that the fake LM predicts after `context`.
int FakeLmNextToken(absl::Span<const int> context) {
  int sum = 0;
  for (int token : context) {
    sum += token;
  }
  return (sum + static_cast<int>(context.size()) - 1) % 32;
}

// Runs rounds of a fake MTP drafter on the fake MTP base model, whose KV cache
// has the allocation policy of the test.
class FakeLmMtpDrafterTest
    : public ::testing::TestWithParam<LitertState::AllocationPolicy> {
 protected:
  // The number of tokens that the fake drafter drafts per round.
  static constexpr int kNumDrafts = 3;

  void SetUp() override {
    const std::string base_model_path =
        FakeLmModelPath("checksum_fake_lm_mtp.tflite");
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    env_ = std::make_unique<Environment>(std::move(env));
    LITERT_ASSERT_OK_AND_ASSIGN(auto base_model_desc,
                                Model::CreateFromFile(base_model_path));
    base_model_desc_ = std::make_unique<Model>(std::move(base_model_desc));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto base_model,
        CompiledModel::Create(*env_, base_model_path, HwAccelerators::kCpu));
    base_model_ = std::make_unique<CompiledModel>(std::move(base_model));
    LITERT_ASSERT_OK_AND_ASSIGN(auto embedder,
                                Model::CreateFromFile(FakeLmModelPath(
                                    "checksum_fake_lm_embedder.tflite")));
    embedder_ = std::make_unique<Model>(std::move(embedder));
    ASSERT_OK_AND_ASSIGN(
        embedding_lookup_,
        EmbeddingLookupManager::Create(*env_, embedder_.get(),
                                       /*fully_supports_multi_modal=*/false));
    ASSERT_OK_AND_ASSIGN(
        state_, LitertState::Create(*env_, *base_model_, "prefill_8",
                                    /*executor_metadata=*/nullptr, GetParam(),
                                    /*batch_size=*/1));

    ASSERT_OK_AND_ASSIGN(auto model_assets,
                         ModelAssets::Create(base_model_path));
    ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                            model_assets, Backend::CPU));
    settings_ = std::make_unique<LlmExecutorSettings>(std::move(settings));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto drafter_model,
        CompiledModel::Create(
            *env_, FakeLmModelPath("checksum_fake_lm_mtp_drafter.tflite"),
            HwAccelerators::kCpu));
    ASSERT_OK_AND_ASSIGN(
        drafter_, LlmLiteRtMtpDrafter::Create(
                      *env_, std::move(drafter_model), *settings_, *base_model_,
                      *base_model_desc_, *embedding_lookup_));
  }

  // Processes the tokens of `context`, at most as many as a verify pass takes,
  // like decode steps would. Appends the token that the base model samples
  // after them, and returns the activation that goes with that token.
  absl::StatusOr<TensorBuffer> ProcessContext(std::vector<int>& context) {
    ABSL_ASSIGN_OR_RETURN(
        auto verifier,
        LlmLiteRtVerifier::Create(*env_, *base_model_, "verify", *settings_,
                                  embedding_lookup_.get(),
                                  /*per_layer_embedding_lookup=*/nullptr));
    ABSL_ASSIGN_OR_RETURN(
        auto state_buffers,
        state_->GetStateBuffers(*base_model_, verifier->signature_key()));
    ABSL_RETURN_IF_ERROR(verifier->Run(/*position=*/0, context, state_buffers));
    state_->CommitRun();
    ABSL_ASSIGN_OR_RETURN(
        std::vector<int> row_tokens,
        verifier->MaskAndSample(/*masks=*/{}, /*rng=*/nullptr));
    ABSL_ASSIGN_OR_RETURN(TensorBuffer * row_activations,
                          verifier->GetOutputBuffer("activations"));
    LITERT_ASSIGN_OR_RETURN(auto activations,
                            CopyFromTensorBuffer<float>(*row_activations));
    const int activation_size = activations.size() / verifier->width();
    const int last_row = context.size() - 1;
    context.push_back(row_tokens[last_row]);
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer activation,
        CopyToTensorBuffer<float>(
            absl::MakeConstSpan(activations)
                .subspan(last_row * activation_size, activation_size),
            {1, 1, activation_size}));
    return activation;
  }

  std::unique_ptr<Environment> env_;
  std::unique_ptr<Model> base_model_desc_;
  std::unique_ptr<CompiledModel> base_model_;
  std::unique_ptr<Model> embedder_;
  std::unique_ptr<EmbeddingLookupManager> embedding_lookup_;
  std::unique_ptr<LitertState> state_;
  std::unique_ptr<LlmExecutorSettings> settings_;
  std::unique_ptr<LlmLiteRtMtpDrafter> drafter_;
};

// The drafter reads the KV cache of the base model. With every allocation
// policy it has to read the cache as the last run left it.
TEST_P(FakeLmMtpDrafterTest, RoundsAcceptAllTheDrafts) {
  std::vector<int> context = {3, 1, 4, 1};
  ASSERT_OK_AND_ASSIGN(TensorBuffer activation, ProcessContext(context));
  ASSERT_EQ(
      context.back(),
      FakeLmNextToken(absl::MakeConstSpan(context).first(context.size() - 1)));

  // The first round takes the activation that came with the pending token.
  // The later ones continue from the verify pass of the round before.
  std::optional<TensorBuffer> round_activation = std::move(activation);
  for (int round = 0; round < 6; ++round) {
    SCOPED_TRACE(::testing::Message() << "Round " << round);
    const int position = context.size() - 1;
    ASSERT_OK_AND_ASSIGN(
        auto output_tokens,
        drafter_->Draft(position, context.back(), std::move(round_activation),
                        *state_, /*random_state=*/nullptr));
    round_activation.reset();
    std::vector<int> expected_tokens;
    for (int i = 0; i < kNumDrafts + 1; ++i) {
      context.push_back(FakeLmNextToken(context));
      expected_tokens.push_back(context.back());
    }
    ASSERT_EQ(output_tokens.size(), 1);
    ASSERT_THAT(output_tokens[0], ElementsAreArray(expected_tokens));
    EXPECT_EQ(drafter_->last_round_stats().accepted_tokens, kNumDrafts);
  }
}

// Without an activation, a round continues from the verify pass of the round
// before, which the first round doesn't have.
TEST_P(FakeLmMtpDrafterTest, FirstRoundNeedsAnActivation) {
  std::vector<int> context = {3, 1, 4, 1};
  ASSERT_OK(ProcessContext(context));

  EXPECT_THAT(drafter_->Draft(context.size() - 1, context.back(),
                              /*activations=*/std::nullopt, *state_,
                              /*random_state=*/nullptr),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

// The drafter reads a value per embedding dimension from the activation. A
// buffer of another size, like that of a base model that the drafter does not
// match, fails the round instead of being read past its end.
TEST_P(FakeLmMtpDrafterTest, RejectsAnActivationOfTheWrongSize) {
  std::vector<int> context = {3, 1, 4, 1};
  ASSERT_OK(ProcessContext(context));

  const std::vector<float> short_activation = {0.0f};
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer activation,
      CopyToTensorBuffer<float>(short_activation, {1, 1, 1}));
  EXPECT_THAT(drafter_->Draft(context.size() - 1, context.back(),
                              std::move(activation), *state_,
                              /*random_state=*/nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

INSTANTIATE_TEST_SUITE_P(
    AllocationPolicies, FakeLmMtpDrafterTest,
    ::testing::Values(LitertState::AllocationPolicy::kInplace,
                      LitertState::AllocationPolicy::kPingPong),
    [](const ::testing::TestParamInfo<LitertState::AllocationPolicy>& info) {
      return info.param == LitertState::AllocationPolicy::kInplace ? "Inplace"
                                                                   : "PingPong";
    });

}  // namespace
}  // namespace litert::lm
