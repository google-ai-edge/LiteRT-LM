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
#include <cstring>
#include <filesystem>  // NOLINT(build/c++17)
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_buffer_ref.h"  // from @litert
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
#include "runtime/executor/speculative_drafter.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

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

// `third_party/tensorflow/lite/schema/schema_generated.h` is used directly for
// OSS/Copybara compatibility.
// NOLINTBEGIN(misc-include-cleaner)

std::vector<uint8_t> BuildFloatBytes(const std::vector<float>& vals) {
  std::vector<uint8_t> bytes(vals.size() * sizeof(float));
  std::copy_n(reinterpret_cast<const uint8_t*>(vals.data()), bytes.size(),
              bytes.data());
  return bytes;
}

// Builds a minimal embedder model: `tokens` [1, 1] (int32) -> `embeddings`
// [1, 1, 4] (float32).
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

// Builds a minimal base model with `decode` (width=1) and `verify` (width=3)
// signatures, vocab=4, hidden=4, context=16. Constant logits select token 2 at
// every row so a drafter predicting token 2 gets 100% acceptance.
std::vector<uint8_t> BuildMinimalBaseModel() {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector({
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD),
  });
  std::vector<float> logits_row = {0.0f, 0.0f, 10.0f, 0.0f};
  std::vector<float> logits_w3;
  for (int i = 0; i < 3; ++i) {
    logits_w3.insert(logits_w3.end(), logits_row.begin(), logits_row.end());
  }
  auto logits1_bytes = BuildFloatBytes(logits_row);
  auto logits3_bytes = BuildFloatBytes(logits_w3);
  auto zeros1_bytes = BuildFloatBytes(std::vector<float>(4, 0.0f));
  auto zeros3_bytes = BuildFloatBytes(std::vector<float>(12, 0.0f));
  auto buffers = builder.CreateVector({
      tflite::CreateBuffer(builder),
      tflite::CreateBuffer(builder, builder.CreateVector(logits1_bytes)),
      tflite::CreateBuffer(builder, builder.CreateVector(zeros1_bytes)),
      tflite::CreateBuffer(builder, builder.CreateVector(logits3_bytes)),
      tflite::CreateBuffer(builder, builder.CreateVector(zeros3_bytes)),
  });

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;
  const std::vector<std::tuple<std::string, int32_t, uint32_t, uint32_t>>
      specs = {
          {"decode", 1, 1, 2},
          {"verify", 3, 3, 4},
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
    // 0: tokens, 1: input_pos, 2: kv_k_in, 3: kv_v_in,
    // 4: kv_k_out, 5: kv_v_out, 6: c_logits, 7: c_zeros,
    // 8: logits, 9: activations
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
        tensor({1, width, 4}, tflite::TensorType_FLOAT32, 0, "activations"),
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
            tflite::CreateTensorMap(builder,
                                    builder.CreateString("activations"), 9),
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

// Builds a minimal MTP drafter model taking `activations` [1, 1, 8],
// `input_pos` [1], `kv_cache_k_0` [1, 1, 16, 1] and outputting `logits`
// [1, 1, 4] (argmax = 2) and `projected_activations` [1, 1, 4].
std::vector<uint8_t> BuildMinimalMtpDrafterModel() {
  flatbuffers::FlatBufferBuilder builder;
  auto opcodes = builder.CreateVector({
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD),
  });
  auto logits_bytes = BuildFloatBytes({0.0f, 0.0f, 10.0f, 0.0f});
  auto zeros_bytes = BuildFloatBytes({0.0f, 0.0f, 0.0f, 0.0f});
  auto buffers = builder.CreateVector({
      tflite::CreateBuffer(builder),
      tflite::CreateBuffer(builder, builder.CreateVector(logits_bytes)),
      tflite::CreateBuffer(builder, builder.CreateVector(zeros_bytes)),
  });
  auto tensor = [&](const std::vector<int32_t>& dims, tflite::TensorType type,
                    uint32_t buf_idx, absl::string_view tname) {
    return tflite::CreateTensor(builder, builder.CreateVector(dims), type,
                                buf_idx,
                                builder.CreateString(std::string(tname)));
  };
  auto tensors = builder.CreateVector({
      tensor({1, 1, 8}, tflite::TensorType_FLOAT32, 0, "activations"),
      tensor({1}, tflite::TensorType_INT32, 0, "input_pos"),
      tensor({1, 1, 16, 1}, tflite::TensorType_FLOAT32, 0, "kv_cache_k_0"),
      tensor({1, 1, 4}, tflite::TensorType_FLOAT32, 1, "c_logits"),
      tensor({1, 1, 4}, tflite::TensorType_FLOAT32, 2, "c_zeros"),
      tensor({1, 1, 4}, tflite::TensorType_FLOAT32, 0, "logits"),
      tensor({1, 1, 4}, tflite::TensorType_FLOAT32, 0, "projected_activations"),
  });
  auto add = [&](int32_t a, int32_t b, int32_t out) {
    return tflite::CreateOperator(builder, 0, builder.CreateVector({a, b}),
                                  builder.CreateVector({out}),
                                  tflite::BuiltinOptions_AddOptions,
                                  tflite::CreateAddOptions(builder).Union());
  };
  auto ops = builder.CreateVector({add(3, 4, 5), add(4, 4, 6)});
  auto subgraphs = builder.CreateVector({tflite::CreateSubGraph(
      builder, tensors, builder.CreateVector({0, 1, 2}),
      builder.CreateVector({5, 6}), ops, builder.CreateString("mtp"))});
  auto sig_defs = builder.CreateVector({tflite::CreateSignatureDef(
      builder,
      builder.CreateVector({
          tflite::CreateTensorMap(builder, builder.CreateString("activations"),
                                  0),
          tflite::CreateTensorMap(builder, builder.CreateString("input_pos"),
                                  1),
          tflite::CreateTensorMap(builder, builder.CreateString("kv_cache_k_0"),
                                  2),
      }),
      builder.CreateVector({
          tflite::CreateTensorMap(builder, builder.CreateString("logits"), 5),
          tflite::CreateTensorMap(
              builder, builder.CreateString("projected_activations"), 6),
      }),
      builder.CreateString("mtp"), 0)});
  auto model =
      tflite::CreateModel(builder, /*version=*/3, opcodes, subgraphs,
                          builder.CreateString("minimal_mtp_drafter"), buffers,
                          /*metadata_buffer=*/0, /*metadata=*/0, sig_defs);
  builder.Finish(model, "TFL3");
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

// NOLINTEND(misc-include-cleaner)

TEST(LlmLiteRtMtpDrafterTest, SpeculativeDrafterInterfacePrimeAndDraft) {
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

  std::vector<uint8_t> base_bytes = BuildMinimalBaseModel();
  LITERT_ASSERT_OK_AND_ASSIGN(auto base_model_desc,
                              Model::CreateFromBuffer(BufferRef<uint8_t>(
                                  base_bytes.data(), base_bytes.size())));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base_model,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(base_bytes.data(), base_bytes.size()),
          litert::HwAccelerators::kCpu));

  std::vector<uint8_t> drafter_bytes = BuildMinimalMtpDrafterModel();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_drafter,
      CompiledModel::Create(
          env, BufferRef<uint8_t>(drafter_bytes.data(), drafter_bytes.size()),
          litert::HwAccelerators::kCpu));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(""));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<SpeculativeDrafter> drafter,
                       LlmLiteRtMtpDrafter::Create(
                           env, std::move(compiled_drafter), settings,
                           base_model, base_model_desc, *embedding_lookup));
  EXPECT_EQ(drafter->num_draft_steps(), 2);

  // OnPrefill is a no-op for the stateless MTP drafter.
  absl::flat_hash_map<absl::string_view, TensorBuffer> empty_buffers;
  EXPECT_OK(drafter->OnPrefill(empty_buffers, /*start_step=*/0,
                               /*row_tokens=*/{1}, /*next_token=*/2));

  // Prime requires "activations" in decode_output_buffers.
  EXPECT_THAT(drafter->Prime(/*position=*/1, /*token_id=*/2, empty_buffers),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Prime with valid activations buffer and then Reset clears it cleanly.
  LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer activations_buf,
                              CreateTensorBuffer<float>({1, 1, 4}));
  absl::flat_hash_map<absl::string_view, TensorBuffer> decode_outputs;
  decode_outputs.insert_or_assign("activations", std::move(activations_buf));
  EXPECT_OK(drafter->Prime(/*position=*/1, /*token_id=*/2, decode_outputs));
  drafter->Reset();

  // Prime again and run a full Draft round through the SpeculativeDrafter API.
  EXPECT_OK(drafter->Prime(/*position=*/1, /*token_id=*/2, decode_outputs));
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
  EXPECT_EQ(drafter->max_round_tokens(), 3);
  ASSERT_EQ(emitted.size(), 1);
  // 2 accepted draft tokens (both 2) + 1 bonus token (2).
  EXPECT_THAT(emitted[0], ::testing::ElementsAre(2, 2, 2));
  EXPECT_EQ(drafter->last_round_stats().drafted_tokens, 2);
  EXPECT_EQ(drafter->last_round_stats().accepted_tokens, 2);
  EXPECT_EQ(drafter->last_round_stats().emitted_tokens, 3);
}

}  // namespace
}  // namespace litert::lm
