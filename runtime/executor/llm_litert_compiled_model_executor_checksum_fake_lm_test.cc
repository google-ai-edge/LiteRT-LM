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

// Runs LlmLiteRtCompiledModelExecutorStatic on CPU with the checksum fake LM
// test models (testdata/checksum_fake_lm*.tflite).
// The fake LM predicts the checksum (c[0] + ... + c[p] + p) % 32 as the token
// after the context c[0], ..., c[p], so every decoded token checks the
// positions, attention mask and KV cache contents that the executor used to
// produce it.
// Two variants of the fake LM also keep state that they overwrite in place, in
// a recurrent state or in a ring-buffer local KV cache. Their checksums cover
// that state too.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor_base.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::AnyOf;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::FieldsAre;
using ::testing::HasSubstr;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

constexpr char kTestdataDir[] =
    "litert_lm/runtime/testdata";

// Vocabulary and KV cache sizes of the fake LM.
constexpr int kFakeLmVocabSize = 32;
constexpr int kFakeLmContextSize = 64;

std::string FakeLmModelPath(absl::string_view file_name) {
  return (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
          std::string(file_name))
      .string();
}

// The number of tokens that the local attention of the ring variant sees.
constexpr int kFakeLmWindowSize = 8;

// Where a fake LM keeps what it has processed.
enum class FakeLmVariant {
  // In a KV cache with an entry for every position.
  kKvCache,
  // Also in a recurrent state, which every token changes in place.
  kRecurrent,
  // Also in a local KV cache that is a ring buffer, which a token overwrites
  // once the ring has wrapped.
  kRing,
};

// Returns the token that the fake LM `variant` predicts after `context`.
int FakeLmNextToken(absl::Span<const int> context,
                    FakeLmVariant variant = FakeLmVariant::kKvCache) {
  const int size = static_cast<int>(context.size());
  const int sum = std::accumulate(context.begin(), context.end(), 0);
  int checksum = sum + size - 1;
  switch (variant) {
    case FakeLmVariant::kKvCache:
      break;
    case FakeLmVariant::kRecurrent:
      // The state holds the sum of the tokens, and that sum with one more for
      // every token.
      checksum += sum + (sum + size);
      break;
    case FakeLmVariant::kRing: {
      const absl::Span<const int> window =
          context.last(std::min(size, kFakeLmWindowSize));
      checksum += 3 * std::accumulate(window.begin(), window.end(), 0);
      break;
    }
  }
  return checksum % kFakeLmVocabSize;
}

// Returns the executor metadata of the ring variant. The executor only fills
// a local attention mask for a ring buffer if the metadata of the model has
// the size of the window.
proto::ExecutorMetadata FakeLmRingExecutorMetadata() {
  proto::ExecutorMetadata metadata;
  proto::LlmExecutorMetadata* llm_metadata =
      metadata.mutable_llm_executor_metadata();
  const auto add_state_buffer = [llm_metadata](const std::string& name,
                                               proto::StateBuffer::Type type) {
    proto::StateBuffer* state_buffer = llm_metadata->add_state_buffers();
    state_buffer->set_prefill_input_name(name);
    state_buffer->set_prefill_output_name(name);
    state_buffer->set_decode_input_name(name);
    state_buffer->set_decode_output_name(name);
    state_buffer->set_type(type);
    state_buffer->set_sequence_axis(2);
  };
  add_state_buffer("kv_cache_k_0", proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE);
  add_state_buffer("kv_cache_v_0", proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE);
  add_state_buffer("kv_cache_local_k_0",
                   proto::StateBuffer::TYPE_LOCAL_KEY_CACHE);
  add_state_buffer("kv_cache_local_v_0",
                   proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE);
  llm_metadata->mutable_attention_mask_settings()->set_sliding_window_size(
      kFakeLmWindowSize);
  return metadata;
}

// Tokens that the constraints of the tests force. After the prompt {3, 1, 4}
// and the forced tokens before it, the fake LM predicts none of them.
constexpr std::array<int, 20> kForcedTokens = {
    5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};

std::vector<int> ForcedTokens() {
  return std::vector<int>(kForcedTokens.begin(), kForcedTokens.end());
}

// Like FakeConstraint, which forces a sequence of tokens, but fails the
// transitions by the tokens that it disallows, as LLGuidance does.
class StrictFakeConstraint : public FakeConstraint {
 public:
  StrictFakeConstraint(std::vector<int> token_ids, int vocabulary_size)
      : FakeConstraint(token_ids, vocabulary_size),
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

 private:
  std::vector<int> token_ids_;
};

// Serves a fake LM as the prefill/decode model of a bundle, and optionally the
// fake embedder as its text embedder, executor metadata, and a fake MTP
// drafter.
class FakeLmModelResources : public ModelResources {
 public:
  static absl::StatusOr<std::unique_ptr<FakeLmModelResources>> Create(
      absl::string_view model_file,
      std::optional<absl::string_view> embedder_file,
      std::optional<proto::ExecutorMetadata> executor_metadata = std::nullopt,
      std::optional<absl::string_view> mtp_drafter_file = std::nullopt) {
    LITERT_ASSIGN_OR_RETURN(auto model,
                            Model::CreateFromFile(FakeLmModelPath(model_file)));
    std::optional<Model> embedder;
    if (embedder_file.has_value()) {
      LITERT_ASSIGN_OR_RETURN(
          embedder, Model::CreateFromFile(FakeLmModelPath(*embedder_file)));
    }
    std::optional<Model> mtp_drafter;
    if (mtp_drafter_file.has_value()) {
      LITERT_ASSIGN_OR_RETURN(
          mtp_drafter,
          Model::CreateFromFile(FakeLmModelPath(*mtp_drafter_file)));
    }
    return absl::WrapUnique(new FakeLmModelResources(
        std::move(model), std::move(embedder), std::move(executor_metadata),
        std::move(mtp_drafter)));
  }

  using ModelResources::HasTFLiteModel;
  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType model_type) override {
    return model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE ||
           (model_type == proto::LlmMetadata::TF_LITE_EMBEDDER &&
            embedder_.has_value()) ||
           (model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER &&
            mtp_drafter_.has_value());
  }

  using ModelResources::GetTFLiteModel;
  absl::StatusOr<const Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    if (model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE) {
      return &model_;
    }
    if (model_type == proto::LlmMetadata::TF_LITE_EMBEDDER &&
        embedder_.has_value()) {
      return &*embedder_;
    }
    if (model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER &&
        mtp_drafter_.has_value()) {
      return &*mtp_drafter_;
    }
    return absl::NotFoundError("The fake LM bundle has no such model.");
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("The fake LM has no tokenizer.");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("The fake LM has no LLM metadata.");
  }

  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    if (!executor_metadata_.has_value()) {
      return absl::UnimplementedError("The fake LM has no executor metadata.");
    }
    return &*executor_metadata_;
  }

 private:
  FakeLmModelResources(Model model, std::optional<Model> embedder,
                       std::optional<proto::ExecutorMetadata> executor_metadata,
                       std::optional<Model> mtp_drafter)
      : model_(std::move(model)),
        embedder_(std::move(embedder)),
        executor_metadata_(std::move(executor_metadata)),
        mtp_drafter_(std::move(mtp_drafter)) {}

  Model model_;
  std::optional<Model> embedder_;
  std::optional<proto::ExecutorMetadata> executor_metadata_;
  std::optional<Model> mtp_drafter_;
};

struct FakeLmTestCase {
  std::string name;
  std::string model_file;
  std::optional<std::string> embedder_file;
  FakeLmVariant variant = FakeLmVariant::kKvCache;
  // Whether the model has a verify signature that draft verification can use.
  bool supports_draft_verification = true;
  // Without one, what the executor says about it.
  std::string why_no_draft_verification = "has none";
  // The width of the widest verify signature that verifies drafts.
  int widest_verify_width = 4;
};

class FakeLmExecutorTest : public ::testing::TestWithParam<FakeLmTestCase> {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(CreateExecutor(/*selected_signatures=*/{}));
  }

  // (Re)creates `executor_` for the model of the test case, restricted to
  // `selected_signatures` if not empty, and clears `context_`.
  void CreateExecutor(std::vector<std::string> selected_signatures) {
    const FakeLmTestCase& test_case = GetParam();
    executor_.reset();
    context_.clear();
    std::optional<proto::ExecutorMetadata> executor_metadata;
    if (test_case.variant == FakeLmVariant::kRing) {
      executor_metadata = FakeLmRingExecutorMetadata();
    }
    ASSERT_OK_AND_ASSIGN(
        resources_, FakeLmModelResources::Create(test_case.model_file,
                                                 test_case.embedder_file,
                                                 std::move(executor_metadata)));
    ASSERT_OK_AND_ASSIGN(
        auto model_assets,
        ModelAssets::Create(FakeLmModelPath(test_case.model_file)));
    ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                            model_assets, Backend::CPU));
    settings.SetCacheDir(":nocache");
    settings.SetMaxNumTokens(kFakeLmContextSize);
    settings.SetSelectedSignatures(std::move(selected_signatures));
    CpuConfig cpu_config;
    cpu_config.number_of_threads = 1;
    settings.SetBackendConfig(cpu_config);
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    env_ = std::make_unique<Environment>(std::move(env));
    ASSERT_OK_AND_ASSIGN(
        executor_, LlmLiteRtCompiledModelExecutorStatic::Create(settings, *env_,
                                                                *resources_));

    RuntimeConfig runtime_config;
    runtime_config.sampler_params = GreedySamplerParams();
    ASSERT_OK_AND_ASSIGN(auto context, executor_->CreateNewContext(
                                           std::nullopt, runtime_config));
    ASSERT_OK(executor_->RestoreContext(std::move(context)));
  }

  // Prefills `tokens` and appends them to `context_`.
  absl::Status Prefill(absl::Span<const int> tokens) {
    LITERT_ASSIGN_OR_RETURN(
        auto tokens_buffer,
        CopyToTensorBuffer<int>(tokens, {1, static_cast<int>(tokens.size())}));
    ExecutorInputs inputs;
    inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
    ABSL_RETURN_IF_ERROR(executor_->Prefill(inputs));
    context_.insert(context_.end(), tokens.begin(), tokens.end());
    return absl::OkStatus();
  }

  // Decodes `num_steps` tokens, expecting each to be the fake LM's prediction
  // and the executor step to count the context.
  void DecodeAndExpectFakeLmTokens(int num_steps) {
    for (int step = 0; step < num_steps; ++step) {
      SCOPED_TRACE(::testing::Message() << "Context size: " << context_.size());
      ASSERT_OK_AND_ASSIGN(auto current_step, executor_->GetCurrentStep());
      ASSERT_EQ(current_step, context_.size());
      ASSERT_OK_AND_ASSIGN(auto output_tokens, executor_->Decode());
      ASSERT_EQ(output_tokens.size(), 1);
      ASSERT_EQ(output_tokens[0].size(), 1);
      EXPECT_EQ(output_tokens[0][0],
                FakeLmNextToken(context_, GetParam().variant));
      context_.push_back(output_tokens[0][0]);
    }
    ASSERT_OK_AND_ASSIGN(auto current_step, executor_->GetCurrentStep());
    EXPECT_EQ(current_step, context_.size());
  }

  // Rewinds the executor to `step` tokens and drops the rewound tokens from
  // `context_`.
  absl::Status Rewind(int step) {
    ABSL_RETURN_IF_ERROR(executor_->SetCurrentStep(step));
    context_.resize(step);
    return absl::OkStatus();
  }

  // Whether SetCurrentStep() alone brings the model back to an earlier step.
  // It moves the step and leaves the state as it is. That is enough for a KV
  // cache, whose entries after the step the attention mask hides, but not for
  // a recurrent state, which the tokens after the step have changed in place.
  bool RewindsByMovingTheStep() const {
    return GetParam().variant != FakeLmVariant::kRecurrent;
  }

  // Returns the `num_tokens` tokens that decode steps would produce next.
  std::vector<int> FakeLmContinuation(int num_tokens) const {
    std::vector<int> context = context_;
    for (int i = 0; i < num_tokens; ++i) {
      context.push_back(FakeLmNextToken(context, GetParam().variant));
    }
    return std::vector<int>(context.end() - num_tokens, context.end());
  }

  // Verifies `draft` and appends the new tokens to `context_`.
  absl::StatusOr<DraftVerificationResult> VerifyDraft(
      absl::Span<const int> draft,
      const ExecutorDecodeParams& params = ExecutorDecodeParams()) {
    ABSL_ASSIGN_OR_RETURN(DraftVerificationResult result,
                          executor_->VerifyDraft(draft, params));
    context_.insert(context_.end(), result.tokens.begin(), result.tokens.end());
    ABSL_ASSIGN_OR_RETURN(int current_step, executor_->GetCurrentStep());
    if (current_step != context_.size()) {
      return absl::InternalError(absl::StrCat("Step ", current_step,
                                              " after verification, expected ",
                                              context_.size(), "."));
    }
    return result;
  }

  std::unique_ptr<Environment> env_;
  std::unique_ptr<FakeLmModelResources> resources_;
  std::unique_ptr<LlmLiteRtCompiledModelExecutorStatic> executor_;
  // The tokens that the executor has processed or holds pending.
  std::vector<int> context_;
};

TEST_P(FakeLmExecutorTest, DecodeAfterPrefill) {
  ASSERT_OK(Prefill({3, 1, 4}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/6));
}

TEST_P(FakeLmExecutorTest, DecodeAfterPrefillOfSeveralChunks) {
  std::vector<int> tokens(21);
  for (int i = 0; i < tokens.size(); ++i) {
    tokens[i] = (7 * i + 2) % kFakeLmVocabSize;
  }
  ASSERT_OK(Prefill(tokens));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/4));
}

TEST_P(FakeLmExecutorTest, DecodeAfterPrefillThatFollowsPrefill) {
  ASSERT_OK(Prefill({3, 1, 4}));
  ASSERT_OK(Prefill({1, 5, 9, 2, 6}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/3));
}

TEST_P(FakeLmExecutorTest, DecodeAfterPrefillThatFollowsDecode) {
  ASSERT_OK(Prefill({3, 1, 4}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/2));
  ASSERT_OK(Prefill({1, 5, 9, 2, 6}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/3));
}

// By then the ring of the ring variant has wrapped, so the rows that pad the
// prefill overwrite tokens in it.
TEST_P(FakeLmExecutorTest, DecodeAfterPrefillThatFollowsALongDecode) {
  ASSERT_OK(Prefill({3, 1, 4}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/20));
  ASSERT_OK(Prefill({1, 5, 9}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/3));
}

TEST_P(FakeLmExecutorTest, DecodeAfterRewind) {
  if (!RewindsByMovingTheStep()) {
    GTEST_SKIP() << "Moving the step doesn't bring back a recurrent state.";
  }
  ASSERT_OK(Prefill({3, 1, 4, 1, 5, 9}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/4));
  // Rewinding into the decoded tokens leaves stale KV cache entries behind the
  // new step, which the attention mask must hide.
  ASSERT_OK(Rewind(8));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/3));
  // Rewinding into the prefilled tokens.
  ASSERT_OK(Rewind(3));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/2));
}

TEST_P(FakeLmExecutorTest, DecodeAfterPrefillThatFollowsRewind) {
  if (!RewindsByMovingTheStep()) {
    GTEST_SKIP() << "Moving the step doesn't bring back a recurrent state.";
  }
  ASSERT_OK(Prefill({3, 1, 4, 1, 5, 9}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/2));
  // The rewind makes the first decoded token pending again.
  ASSERT_OK(Rewind(7));
  ASSERT_OK(Prefill({2, 6}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/2));
  // The rewind makes a prefilled token pending again, and the prefill of a
  // single token only processes that pending token.
  ASSERT_OK(Rewind(3));
  ASSERT_OK(Prefill({5}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/2));
}

// Unlike moving the step, restoring a saved context brings every variant back:
// the saved context holds the state that later tokens overwrite in place. The
// tokens after the save change the recurrent state and wrap the ring.
TEST_P(FakeLmExecutorTest, DecodeAfterRestoreContext) {
  ASSERT_OK(Prefill({3, 1, 4, 1, 5, 9}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/2));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ProcessedContext> saved_context,
                       executor_->SaveContext());
  const std::vector<int> saved_tokens = context_;
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/20));

  ASSERT_OK(executor_->RestoreContext(std::move(saved_context)));
  context_ = saved_tokens;

  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/4));
}

TEST_P(FakeLmExecutorTest, DecodeUntilTheContextFillsTheKvCache) {
  ASSERT_OK(Prefill({3, 1, 4, 1, 5, 9, 2, 6, 5, 3}));
  // Ends with kFakeLmContextSize tokens in the context, the last one pending:
  // decoding it would leave a pending token without a KV cache slot.
  ASSERT_NO_FATAL_FAILURE(
      DecodeAndExpectFakeLmTokens(/*num_steps=*/kFakeLmContextSize - 10));
}

TEST_P(FakeLmExecutorTest, ReportsDraftVerificationInExecutorProperties) {
  EXPECT_THAT(executor_->GetLlmExecutorProperties(),
              IsOkAndHolds(LlmExecutorProperties{
                  .supports_draft_verification =
                      GetParam().supports_draft_verification}));
}

// A verify pass would change a recurrent state for the draft tokens that it
// rejects. The executor must not run one, and must go on as if it had not been
// asked to.
TEST_P(FakeLmExecutorTest, DoesNotVerifyDraftsWithoutSupport) {
  if (GetParam().supports_draft_verification) {
    GTEST_SKIP() << "The model can verify drafts.";
  }
  ASSERT_OK(Prefill({3, 1, 4}));
  // A draft whose second token decoding would not produce.
  std::vector<int> draft = FakeLmContinuation(3);
  draft[1] = (draft[1] + 1) % kFakeLmVocabSize;

  EXPECT_THAT(executor_->VerifyDraft(draft, ExecutorDecodeParams()),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr(GetParam().why_no_draft_verification)));

  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/3));
}

TEST_P(FakeLmExecutorTest, DraftVerificationNeedsASelectedVerifySignature) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor({"decode", "prefill_8"}));
  // The executor works, but can't verify drafts.
  ASSERT_OK(Prefill({3, 1, 4}));
  DecodeAndExpectFakeLmTokens(/*num_steps=*/1);
  EXPECT_THAT(executor_->GetLlmExecutorProperties(),
              IsOkAndHolds(
                  LlmExecutorProperties{.supports_draft_verification = false}));
  EXPECT_THAT(
      executor_->VerifyDraft(FakeLmContinuation(2), ExecutorDecodeParams()),
      StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_P(FakeLmExecutorTest, ResetExecutorStatsKeepsTheCumulativeStats) {
  ASSERT_OK(Prefill({3, 1, 4}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/2));
  executor_->ResetExecutorStats();
  EXPECT_FALSE(executor_->GetExecutorStats().has_value());
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/1));

  const std::optional<ExecutorStats> stats = executor_->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->plain_steps(), 1);
  const std::optional<ExecutorStats> cumulative_stats =
      executor_->GetCumulativeExecutorStats();
  ASSERT_TRUE(cumulative_stats.has_value());
  EXPECT_EQ(cumulative_stats->plain_steps(), 3);
}

TEST_P(FakeLmExecutorTest,
       ResetClearsOnlyRecurrentStateAndStartsNewSequenceCleanly) {
  // Populate more than RING_SIZE (16) non-zero positions so every slot in both
  // the local ring buffer and the initial global KV cache holds stale non-zero
  // values before Reset().
  ASSERT_OK(Prefill({9, 2, 4, 1, 5, 6, 3, 8, 7, 3, 5, 2, 6, 4, 9, 1, 7}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/4));

  ASSERT_OK(executor_->Reset());
  context_.clear();

  bool inspected_prefill = false;
  std::vector<float> key_cache_before_prefill;
  std::vector<float> value_cache_before_prefill;
  std::vector<float> local_key_cache_before_prefill;
  std::vector<float> local_value_cache_before_prefill;
  std::vector<float> recurrent_state_before_prefill;
  auto read_floats =
      [](const absl::flat_hash_map<absl::string_view, TensorBuffer>& buffers,
         absl::string_view name, std::vector<float>& out) {
        auto it = buffers.find(name);
        if (it == buffers.end()) return;
        LITERT_ASSERT_OK_AND_ASSIGN(auto span,
                                    ReferTensorBufferAsSpan<float>(it->second));
        out.assign(span.begin(), span.end());
      };
  executor_->UpdatePreGraphRunCallback(
      [&](absl::string_view signature_name, int /*current_step*/,
          absl::flat_hash_map<absl::string_view, TensorBuffer>&
              tensor_buffers) {
        if (!inspected_prefill && absl::StartsWith(signature_name, "prefill")) {
          inspected_prefill = true;
          read_floats(tensor_buffers, "kv_cache_k_0", key_cache_before_prefill);
          read_floats(tensor_buffers, "kv_cache_v_0",
                      value_cache_before_prefill);
          read_floats(tensor_buffers, "kv_cache_local_k_0",
                      local_key_cache_before_prefill);
          read_floats(tensor_buffers, "kv_cache_local_v_0",
                      local_value_cache_before_prefill);
          read_floats(tensor_buffers, "kv_cache_r_0",
                      recurrent_state_before_prefill);
        }
      });

  ASSERT_OK(Prefill({2, 7, 1}));
  executor_->UpdatePreGraphRunCallback(nullptr);
  ASSERT_TRUE(inspected_prefill);

  // Global KV cache entries are masked by position and must not be zeroed on
  // Reset().
  EXPECT_THAT(key_cache_before_prefill,
              ::testing::Contains(::testing::Ne(0.0f)));
  EXPECT_THAT(value_cache_before_prefill,
              ::testing::Contains(::testing::Ne(0.0f)));

  if (GetParam().variant == FakeLmVariant::kRing) {
    // Local sliding-window KV cache entries are also masked by position from
    // step 0 and must not be zeroed on Reset().
    EXPECT_THAT(local_key_cache_before_prefill,
                ::testing::Contains(::testing::Ne(0.0f)));
    EXPECT_THAT(local_value_cache_before_prefill,
                ::testing::Contains(::testing::Ne(0.0f)));
  } else if (GetParam().variant == FakeLmVariant::kRecurrent) {
    // Linear-attention / recurrent state accumulates without position masking
    // and must be zeroed on Reset().
    ASSERT_FALSE(recurrent_state_before_prefill.empty());
    EXPECT_THAT(recurrent_state_before_prefill, ::testing::Each(0.0f));
  }

  // Decode past RING_SIZE (16) so both pre-wrap (with stale non-zero entries
  // remaining in slots 8..15) and post-wrap ring positions are exercised.
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/16));

  // Also test a 1-token prefill after Reset(), which skips prefill_8 padding
  // writes and leaves slots 1..15 stale during early decode steps.
  ASSERT_OK(executor_->Reset());
  context_.clear();
  ASSERT_OK(Prefill({5}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/10));
}

// Draft verification on a model whose verify signatures can verify drafts.
class FakeLmDraftVerificationTest : public FakeLmExecutorTest {
 protected:
  void SetUp() override {
    if (!GetParam().supports_draft_verification) {
      GTEST_SKIP() << "The model can't verify drafts.";
    }
    FakeLmExecutorTest::SetUp();
  }
};

TEST_P(FakeLmDraftVerificationTest, AcceptsTheTokensThatDecodingProduces) {
  ASSERT_OK(Prefill({3, 1, 4}));
  for (int draft_size : {1, 2, 3, 4, 5, 7, 8, 9, 12, 20}) {
    SCOPED_TRACE(::testing::Message() << "Draft size: " << draft_size);
    const std::vector<int> continuation = FakeLmContinuation(draft_size + 1);
    const std::vector<int> draft(continuation.begin(), continuation.end() - 1);
    ASSERT_OK_AND_ASSIGN(DraftVerificationResult result, VerifyDraft(draft));
    EXPECT_EQ(result.num_accepted, draft_size);
    // The token after the draft, unless the draft ends at a pass boundary.
    ASSERT_THAT(result.tokens.size(),
                AnyOf(Eq(draft_size), Eq(draft_size + 1)));
    EXPECT_THAT(result.tokens,
                ElementsAreArray(continuation.begin(),
                                 continuation.begin() + result.tokens.size()));
    // Decoding continues as if every token had been decoded.
    DecodeAndExpectFakeLmTokens(/*num_steps=*/2);
    ASSERT_OK(Rewind(3));
  }
}

TEST_P(FakeLmDraftVerificationTest, AcceptsTheLastDraftTokenAtAPassBoundary) {
  // The widest pass takes the pending token and W - 1 draft tokens, and its
  // last token accepts draft token W; the draft token stays pending.
  const int width = GetParam().widest_verify_width;
  ASSERT_OK(Prefill({3, 1, 4}));
  const std::vector<int> draft = FakeLmContinuation(width);
  EXPECT_THAT(VerifyDraft(draft),
              IsOkAndHolds(FieldsAre(ElementsAreArray(draft), width)));
  DecodeAndExpectFakeLmTokens(/*num_steps=*/2);
}

TEST_P(FakeLmDraftVerificationTest, ReturnsTheCorrectionOfTheFirstMismatch) {
  ASSERT_OK(Prefill({3, 1, 4}));
  for (int mismatch : {0, 1, 3, 4, 7, 8, 11}) {
    SCOPED_TRACE(::testing::Message() << "Mismatch: " << mismatch);
    const std::vector<int> continuation = FakeLmContinuation(12);
    std::vector<int> draft = continuation;
    draft[mismatch] = (draft[mismatch] + 1) % kFakeLmVocabSize;
    EXPECT_THAT(VerifyDraft(draft),
                IsOkAndHolds(FieldsAre(
                    ElementsAreArray(continuation.begin(),
                                     continuation.begin() + mismatch + 1),
                    mismatch)));
    // The KV cache entries of the rejected draft tokens don't matter.
    DecodeAndExpectFakeLmTokens(/*num_steps=*/3);
    ASSERT_OK(Rewind(3));
  }
}

TEST_P(FakeLmDraftVerificationTest, VerifiesAfterDecode) {
  ASSERT_OK(Prefill({3, 1, 4}));
  DecodeAndExpectFakeLmTokens(/*num_steps=*/2);
  const std::vector<int> draft = FakeLmContinuation(5);
  ASSERT_OK_AND_ASSIGN(DraftVerificationResult result, VerifyDraft(draft));
  EXPECT_EQ(result.num_accepted, 5);
  DecodeAndExpectFakeLmTokens(/*num_steps=*/2);
}

TEST_P(FakeLmDraftVerificationTest,
       VerifiesAfterMultimodalEndTokenOnEmbeddingInputModels) {
  // Raw multimodal soft-token placeholders (`kSpecialToken`) cannot be looked
  // up by the verifier and must be rejected on all models.
  for (int special_token :
       {ExecutorAudioData::kSpecialToken, ExecutorVisionData::kSpecialToken}) {
    ASSERT_NO_FATAL_FAILURE(CreateExecutor(/*selected_signatures=*/{}));
    ASSERT_OK(Prefill({3, 1, special_token}));
    EXPECT_THAT(executor_->VerifyDraft({1, 2}, ExecutorDecodeParams()),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("multimodal")));
  }

  // End-of-audio (`ExecutorAudioData::kEndToken`) and end-of-vision
  // (`ExecutorVisionData::kEndToken`) sentinel tokens are resolved by
  // `EmbeddingLookupManager::LookupPrefill` on embedding-input models (falling
  // back to the default token-0 embedding in the fake embedder), whereas
  // token-input models reject negative token IDs.
  for (int end_token :
       {ExecutorAudioData::kEndToken, ExecutorVisionData::kEndToken}) {
    SCOPED_TRACE(::testing::Message() << "End token: " << end_token);
    ASSERT_NO_FATAL_FAILURE(CreateExecutor(/*selected_signatures=*/{}));
    ASSERT_OK(Prefill({3, 1, end_token}));
    if (!GetParam().embedder_file.has_value()) {
      EXPECT_THAT(executor_->VerifyDraft({1, 2}, ExecutorDecodeParams()),
                  StatusIs(absl::StatusCode::kFailedPrecondition,
                           HasSubstr("multimodal")));
      continue;
    }
    // In `EmbeddingLookupText`, negative token IDs map to the default
    // embedding (token 0), so the fake LM predicts as if context_ ended in 0.
    context_.back() = 0;
    const std::vector<int> continuation = FakeLmContinuation(4);
    const std::vector<int> draft(continuation.begin(), continuation.end() - 1);
    ASSERT_OK_AND_ASSIGN(DraftVerificationResult result, VerifyDraft(draft));
    EXPECT_EQ(result.num_accepted, 3);
    EXPECT_THAT(result.tokens,
                ElementsAreArray(continuation.begin(),
                                 continuation.begin() + result.tokens.size()));
    DecodeAndExpectFakeLmTokens(/*num_steps=*/2);
  }
}

TEST_P(FakeLmDraftVerificationTest, FailsIfNoPassFits) {
  std::vector<int> tokens(62);
  for (int i = 0; i < tokens.size(); ++i) {
    tokens[i] = (5 * i + 1) % kFakeLmVocabSize;
  }
  ASSERT_OK(Prefill(tokens));
  // The draft and the token after it fit into the context, but a pass of
  // width 4 at position 61 would end past the 64 KV cache entries.
  EXPECT_THAT(
      executor_->VerifyDraft(FakeLmContinuation(1), ExecutorDecodeParams()),
      StatusIs(absl::StatusCode::kResourceExhausted,
               HasSubstr("No verify pass fits")));
  DecodeAndExpectFakeLmTokens(/*num_steps=*/2);
}

TEST_P(FakeLmDraftVerificationTest, StopsAtThePassThatDoesntFit) {
  std::vector<int> tokens(58);
  for (int i = 0; i < tokens.size(); ++i) {
    tokens[i] = (5 * i + 1) % kFakeLmVocabSize;
  }
  ASSERT_OK(Prefill(tokens));
  // A pass of width 4 at position 57 accepts 4 draft tokens. The next one, at
  // position 61, would end past the 64 KV cache entries.
  const std::vector<int> draft = FakeLmContinuation(5);
  EXPECT_THAT(VerifyDraft(draft),
              IsOkAndHolds(FieldsAre(
                  ElementsAreArray(draft.begin(), draft.begin() + 4), 4)));
  std::optional<ExecutorStats> stats = executor_->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->draft_verify_passes(), 1);
  EXPECT_EQ(stats->draft_verify_draft_tokens(), 4);
  // Decoding fills the context.
  DecodeAndExpectFakeLmTokens(/*num_steps=*/2);
  EXPECT_EQ(context_.size(), kFakeLmContextSize);
}

TEST_P(FakeLmDraftVerificationTest,
       FailsEarlyIfTheDraftDoesntFitIntoTheContext) {
  // The context ends at the end of the KV cache, or before it.
  for (int max_num_tokens : {kFakeLmContextSize, kFakeLmContextSize / 2}) {
    SCOPED_TRACE(::testing::Message() << "Max num tokens: " << max_num_tokens);
    ASSERT_NO_FATAL_FAILURE(CreateExecutor(/*selected_signatures=*/{}));
    ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings,
                         executor_->GetExecutorSettings());
    settings.SetMaxNumTokens(max_num_tokens);
    ASSERT_OK(executor_->UpdateExecutorSettings(settings));
    std::vector<int> tokens(max_num_tokens - 3);
    for (int i = 0; i < tokens.size(); ++i) {
      tokens[i] = (5 * i + 1) % kFakeLmVocabSize;
    }
    ASSERT_OK(Prefill(tokens));
    // A pass of width 4 fits, but the token after the draft would be pending
    // past the context.
    EXPECT_THAT(
        executor_->VerifyDraft(FakeLmContinuation(3), ExecutorDecodeParams()),
        StatusIs(absl::StatusCode::kResourceExhausted,
                 HasSubstr("no room for the token after it")));
    // A shorter draft fills the context.
    ASSERT_OK(VerifyDraft(FakeLmContinuation(2)));
    EXPECT_EQ(context_.size(), max_num_tokens);
  }
}

TEST_P(FakeLmDraftVerificationTest, RejectsInvalidDrafts) {
  ASSERT_OK(Prefill({3, 1, 4}));
  EXPECT_THAT(executor_->VerifyDraft({}, ExecutorDecodeParams()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      executor_->VerifyDraft({1, kFakeLmVocabSize}, ExecutorDecodeParams()),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(executor_->VerifyDraft({-1}, ExecutorDecodeParams()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  DecodeAndExpectFakeLmTokens(/*num_steps=*/2);
}

TEST_P(FakeLmDraftVerificationTest, AcceptsMismatchesWithTheLenience) {
  ASSERT_OK(Prefill({3, 1, 4}));
  std::vector<int> draft = FakeLmContinuation(12);
  draft[1] = (draft[1] + 1) % kFakeLmVocabSize;
  draft[6] = (draft[6] + 1) % kFakeLmVocabSize;
  // The draft tokens that decoding wouldn't produce after the ones before.
  int num_mismatches = 0;
  std::vector<int> context = context_;
  for (int token : draft) {
    num_mismatches += token != FakeLmNextToken(context, GetParam().variant);
    context.push_back(token);
  }
  // Lenience draws from the session's random state.
  RandomState random_state;
  ExecutorDecodeParams params;
  params.SetSpeculativeDecodingConfig({.lenience = 1.0f});
  params.SetRandomState(&random_state);

  // Full lenience accepts every draft token.
  ASSERT_OK_AND_ASSIGN(DraftVerificationResult result,
                       VerifyDraft(draft, params));
  EXPECT_EQ(result.num_accepted, static_cast<int>(draft.size()));
  // The token after the draft, unless the draft ends at a pass boundary.
  ASSERT_THAT(result.tokens.size(),
              AnyOf(Eq(draft.size()), Eq(draft.size() + 1)));
  EXPECT_THAT(absl::MakeConstSpan(result.tokens).first(draft.size()),
              ElementsAreArray(draft));
  std::optional<ExecutorStats> stats = executor_->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->draft_verify_accepted_tokens(),
            static_cast<int64_t>(draft.size()));
  EXPECT_EQ(stats->draft_verify_lenient_accepted_tokens(), num_mismatches);
  // Decoding continues after the accepted draft tokens.
  DecodeAndExpectFakeLmTokens(/*num_steps=*/2);
}

TEST_P(FakeLmDraftVerificationTest, LenienceNeedsTheSessionRandomState) {
  ASSERT_OK(Prefill({3, 1, 4}));
  ExecutorDecodeParams params;
  params.SetSpeculativeDecodingConfig({.lenience = 0.5f});
  EXPECT_THAT(executor_->VerifyDraft(FakeLmContinuation(3), params),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  // The failed verification leaves the context as it was.
  DecodeAndExpectFakeLmTokens(/*num_steps=*/2);
}

TEST_P(FakeLmDraftVerificationTest,
       SampledVerificationNeedsTheSessionRandomState) {
  ASSERT_OK(Prefill({3, 1, 4}));
  ASSERT_OK_AND_ASSIGN(RuntimeConfig greedy_config,
                       executor_->GetRuntimeConfig());
  RuntimeConfig sampled_config = greedy_config;
  proto::SamplerParameters sampler_params;
  sampler_params.set_type(proto::SamplerParameters::TOP_P);
  sampler_params.set_k(4);
  sampler_params.set_p(1.0f);
  sampler_params.set_temperature(1.0f);
  sampled_config.sampler_params = sampler_params;

  ASSERT_OK(executor_->UpdateRuntimeConfig(sampled_config));
  EXPECT_THAT(
      executor_->VerifyDraft(FakeLmContinuation(3), ExecutorDecodeParams()),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  // The failed verification leaves the context as it was.
  ASSERT_OK(executor_->UpdateRuntimeConfig(greedy_config));
  DecodeAndExpectFakeLmTokens(/*num_steps=*/2);

  // With the state, the passes sample with its `sampling` stream only.
  ASSERT_OK(executor_->UpdateRuntimeConfig(sampled_config));
  RandomState random_state = RandomState::FromSeed(7);
  ExecutorDecodeParams params;
  params.SetRandomState(&random_state);
  ASSERT_OK(VerifyDraft(FakeLmContinuation(3), params));
  const RandomState initial = RandomState::FromSeed(7);
  EXPECT_NE(random_state.sampling, initial.sampling);
  EXPECT_EQ(random_state.draft_verifier_lenience,
            initial.draft_verifier_lenience);
}

TEST_P(FakeLmDraftVerificationTest, RejectsALenienceOutsideZeroToOne) {
  ASSERT_OK(Prefill({3, 1, 4}));
  for (float lenience :
       {-0.5f, 1.5f, std::numeric_limits<float>::quiet_NaN()}) {
    SCOPED_TRACE(::testing::Message() << "Lenience: " << lenience);
    ExecutorDecodeParams params;
    params.SetSpeculativeDecodingConfig({.lenience = lenience});
    EXPECT_THAT(executor_->VerifyDraft(FakeLmContinuation(3), params),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  DecodeAndExpectFakeLmTokens(/*num_steps=*/2);
}

TEST_P(FakeLmDraftVerificationTest, StopsWhenCancelled) {
  ASSERT_OK(Prefill({3, 1, 4}));
  std::atomic<bool> cancelled = true;
  ExecutorDecodeParams params;
  params.SetCancelled(&cancelled);
  EXPECT_THAT(executor_->VerifyDraft(FakeLmContinuation(5), params),
              StatusIs(absl::StatusCode::kCancelled));
  DecodeAndExpectFakeLmTokens(/*num_steps=*/2);
}

TEST_P(FakeLmDraftVerificationTest,
       CancelledVerificationKeepsThePendingTokenFromThePrefill) {
  // The strict constraint would fail on the prompt's last token if a
  // constrained decode fed it.
  StrictFakeConstraint constraint(ForcedTokens(), kFakeLmVocabSize);
  ASSERT_OK(Prefill({3, 1, 4}));
  ASSERT_OK_AND_ASSIGN(auto decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));
  std::atomic<bool> cancelled = true;
  ExecutorDecodeParams params;
  params.SetConstrainedDecoder(decoder.get());
  params.SetCancelled(&cancelled);
  EXPECT_THAT(executor_->VerifyDraft(ForcedTokens(), params),
              StatusIs(absl::StatusCode::kCancelled));
  cancelled = false;
  ASSERT_OK_AND_ASSIGN(auto output_tokens, executor_->Decode(params));
  EXPECT_THAT(output_tokens, ElementsAre(ElementsAre(kForcedTokens[0])));
}

TEST_P(FakeLmDraftVerificationTest, ReturnsTheCommittedPassesWhenCancelled) {
  ASSERT_OK(Prefill({3, 1, 4}));
  std::atomic<bool> cancelled = false;
  executor_->UpdatePostGraphRunCallback(
      [&cancelled](absl::string_view signature_name, int /*current_step*/,
                   auto& /*tensor_buffers*/) {
        if (absl::StartsWith(signature_name, "verify")) {
          cancelled = true;
        }
      });
  ExecutorDecodeParams params;
  params.SetCancelled(&cancelled);
  // The first pass accepts as many draft tokens as it has rows, the last one
  // pending, and the cancellation skips the other passes.
  const int width = GetParam().widest_verify_width;
  const std::vector<int> draft = FakeLmContinuation(20);
  EXPECT_THAT(
      VerifyDraft(draft, params),
      IsOkAndHolds(FieldsAre(
          ElementsAreArray(draft.begin(), draft.begin() + width), width)));
  executor_->UpdatePostGraphRunCallback(nullptr);
  DecodeAndExpectFakeLmTokens(/*num_steps=*/2);

  // Only completed verifications count.
  std::optional<ExecutorStats> stats = executor_->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->draft_verifications(), 0);
  EXPECT_EQ(stats->plain_steps(), 2);
}

TEST_P(FakeLmDraftVerificationTest, GraphRunCallbacksSeeTheVerifyPasses) {
  // Verify passes run like prefill and decode runs: the graph run callbacks
  // get each run with all of its buffers, including the KV cache.
  std::vector<std::string> pre_runs;
  std::vector<std::string> post_runs;
  executor_->UpdatePreGraphRunCallback(
      [&pre_runs](absl::string_view signature_name, int /*current_step*/,
                  auto& tensor_buffers) {
        pre_runs.push_back(std::string(signature_name));
        EXPECT_TRUE(tensor_buffers.contains("kv_cache_k_0")) << signature_name;
      });
  executor_->UpdatePostGraphRunCallback(
      [&post_runs](absl::string_view signature_name, int /*current_step*/,
                   auto& tensor_buffers) {
        post_runs.push_back(std::string(signature_name));
        EXPECT_TRUE(tensor_buffers.contains("kv_cache_k_0")) << signature_name;
        if (absl::StartsWith(signature_name, "verify")) {
          EXPECT_TRUE(tensor_buffers.contains("logits"));
        }
      });
  ASSERT_OK(Prefill({3, 1, 4}));
  // One pass of the narrowest verify signature.
  ASSERT_OK(VerifyDraft(FakeLmContinuation(2)));
  DecodeAndExpectFakeLmTokens(/*num_steps=*/1);
  executor_->UpdatePreGraphRunCallback(nullptr);
  executor_->UpdatePostGraphRunCallback(nullptr);

  EXPECT_THAT(pre_runs, ElementsAre("prefill_8", "verify", "decode"));
  EXPECT_THAT(post_runs, ElementsAre("prefill_8", "verify", "decode"));
}

TEST_P(FakeLmDraftVerificationTest, InvalidatesTheMtpDrafterState) {
  ASSERT_OK(Prefill({3, 1, 4}));
  executor_->set_mtp_primed_for_testing(true);
  ASSERT_OK(VerifyDraft(FakeLmContinuation(3)));
  EXPECT_FALSE(executor_->mtp_primed_for_testing());
}

TEST_P(FakeLmDraftVerificationTest, AccumulatesTheCompletedVerifications) {
  ASSERT_OK(Prefill({3, 1, 4}));
  // The widest pass, then a pass that rejects the last draft token.
  const int width = GetParam().widest_verify_width;
  std::vector<int> draft = FakeLmContinuation(width + 2);
  draft.back() = (draft.back() + 1) % kFakeLmVocabSize;
  ASSERT_OK(VerifyDraft(draft));
  // Failed verifications don't count.
  EXPECT_THAT(
      executor_->VerifyDraft({kFakeLmVocabSize}, ExecutorDecodeParams()),
      StatusIs(absl::StatusCode::kInvalidArgument));

  std::optional<ExecutorStats> stats = executor_->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->draft_verifications(), 1);
  EXPECT_EQ(stats->draft_verify_passes(), 2);
  EXPECT_EQ(stats->draft_verify_draft_tokens(), width + 2);
  EXPECT_EQ(stats->draft_verify_accepted_tokens(), width + 1);
  EXPECT_EQ(stats->draft_verify_emitted_tokens(), width + 2);
  EXPECT_GT(stats->draft_verify_time(), absl::ZeroDuration());
  EXPECT_EQ(stats->plain_steps(), 0);
}

TEST_P(FakeLmDraftVerificationTest,
       ConstraintCutsTheDraftAtTheFirstDisallowedToken) {
  // A permissive constraint rejects a disallowed draft token through the mask
  // of its row, a strict one also through the failed transition. Lenience
  // doesn't accept it either.
  FakeConstraint permissive_constraint(ForcedTokens(), kFakeLmVocabSize);
  StrictFakeConstraint strict_constraint(ForcedTokens(), kFakeLmVocabSize);
  for (Constraint* constraint :
       {static_cast<Constraint*>(&permissive_constraint),
        static_cast<Constraint*>(&strict_constraint)}) {
    for (float lenience : {0.0f, 1.0f}) {
      // Cuts in the first pass, in a later pass of the narrowest signature,
      // and at the token after the last draft input of a pass.
      for (int cut : {0, 2, 3, 5}) {
        SCOPED_TRACE(::testing::Message()
                     << "Strict: " << (constraint == &strict_constraint)
                     << ", lenience: " << lenience << ", cut: " << cut);
        // A new executor, since a rewind wouldn't reset whether the pending
        // token comes from a decode.
        ASSERT_NO_FATAL_FAILURE(CreateExecutor(/*selected_signatures=*/{}));
        ASSERT_OK(Prefill({3, 1, 4}));
        ASSERT_OK_AND_ASSIGN(auto decoder,
                             ConstrainedDecoder::CreateForHost(constraint));
        RandomState random_state;
        ExecutorDecodeParams params;
        params.SetConstrainedDecoder(decoder.get());
        params.SetSpeculativeDecodingConfig({.lenience = lenience});
        params.SetRandomState(&random_state);
        std::vector<int> draft(kForcedTokens.begin(),
                               kForcedTokens.begin() + 8);
        draft[cut] = 0;
        EXPECT_THAT(VerifyDraft(draft, params),
                    IsOkAndHolds(FieldsAre(
                        ElementsAreArray(kForcedTokens.begin(),
                                         kForcedTokens.begin() + cut + 1),
                        cut)));
        // Decoding with the same decoder continues the forced tokens.
        ASSERT_OK_AND_ASSIGN(auto output_tokens, executor_->Decode(params));
        EXPECT_THAT(output_tokens,
                    ElementsAre(ElementsAre(kForcedTokens[cut + 1])));
      }
    }
  }
}

TEST_P(FakeLmDraftVerificationTest, ConstraintAcceptsTheDraftsThatFollowIt) {
  StrictFakeConstraint constraint(ForcedTokens(), kFakeLmVocabSize);
  ASSERT_OK(Prefill({3, 1, 4}));
  ASSERT_OK_AND_ASSIGN(auto decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));
  ExecutorDecodeParams params;
  params.SetConstrainedDecoder(decoder.get());
  ASSERT_OK_AND_ASSIGN(auto output_tokens, executor_->Decode(params));
  ASSERT_THAT(output_tokens, ElementsAre(ElementsAre(kForcedTokens[0])));
  context_.push_back(kForcedTokens[0]);
  int num_forced = 1;

  // After a decode, over several passes, and right after a verification.
  for (int draft_size : {10, 2}) {
    SCOPED_TRACE(::testing::Message() << "Draft size: " << draft_size);
    const std::vector<int> draft(
        kForcedTokens.begin() + num_forced,
        kForcedTokens.begin() + num_forced + draft_size);
    ASSERT_OK_AND_ASSIGN(DraftVerificationResult result,
                         VerifyDraft(draft, params));
    EXPECT_EQ(result.num_accepted, draft_size);
    EXPECT_THAT(result.tokens,
                ElementsAreArray(
                    kForcedTokens.begin() + num_forced,
                    kForcedTokens.begin() + num_forced + result.tokens.size()));
    num_forced += result.tokens.size();
  }

  // Decoding with the same decoder continues the forced tokens.
  ASSERT_OK_AND_ASSIGN(output_tokens, executor_->Decode(params));
  EXPECT_THAT(output_tokens,
              ElementsAre(ElementsAre(kForcedTokens[num_forced])));
}

TEST_P(FakeLmExecutorTest, UpdateRuntimeConfigUpdatesSessionSampler) {
  ASSERT_OK(Prefill({3, 1, 4}));
  // Lazily initialize the session sampler under the initial greedy config.
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/1));

  // Switch to high-temperature top-p sampling via UpdateRuntimeConfig, as
  // ResourceManager does when switching between cloned sessions.
  proto::SamplerParameters sampled_params;
  sampled_params.set_type(proto::SamplerParameters::TOP_P);
  sampled_params.set_k(kFakeLmVocabSize);
  sampled_params.set_p(1.0f);
  sampled_params.set_temperature(10.0f);
  ASSERT_OK_AND_ASSIGN(RuntimeConfig greedy_config,
                       executor_->GetRuntimeConfig());
  RuntimeConfig sampled_config = greedy_config;
  sampled_config.sampler_params = sampled_params;
  ASSERT_OK(executor_->UpdateRuntimeConfig(sampled_config));

  RandomState random_state = RandomState::FromSeed(42);
  ExecutorDecodeParams sampled_decode;
  sampled_decode.SetRandomState(&random_state);
  bool saw_non_greedy_token = false;
  for (int step = 0; step < 8; ++step) {
    ASSERT_OK_AND_ASSIGN(auto output_tokens, executor_->Decode(sampled_decode));
    ASSERT_EQ(output_tokens.size(), 1);
    ASSERT_EQ(output_tokens[0].size(), 1);
    const int token = output_tokens[0][0];
    if (token != FakeLmNextToken(context_, GetParam().variant)) {
      saw_non_greedy_token = true;
    }
    context_.push_back(token);
  }
  EXPECT_TRUE(saw_non_greedy_token);

  // Switching back to greedy must reconfigure the sampler so greedy decode
  // works without a RandomState and matches the deterministic argmax again.
  ASSERT_OK(executor_->UpdateRuntimeConfig(greedy_config));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/2));

  // Switching to an unset sampler_params must also default to greedy.
  RuntimeConfig unset_config = greedy_config;
  unset_config.sampler_params = std::nullopt;
  ASSERT_OK(executor_->UpdateRuntimeConfig(unset_config));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/2));
}

TEST_P(FakeLmExecutorTest, UpdateRuntimeConfigRejectsInvalidSamplerParams) {
  ASSERT_OK(Prefill({3, 1, 4}));
  // Initialize the session sampler so UpdateRuntimeConfig validates through it.
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(/*num_steps=*/1));
  ASSERT_OK_AND_ASSIGN(RuntimeConfig greedy_config,
                       executor_->GetRuntimeConfig());

  RuntimeConfig invalid_config = greedy_config;
  proto::SamplerParameters invalid_params;
  invalid_params.set_type(proto::SamplerParameters::TOP_P);
  invalid_params.set_k(0);
  invalid_params.set_p(1.0f);
  invalid_params.set_temperature(1.0f);
  invalid_config.sampler_params = invalid_params;

  EXPECT_THAT(executor_->UpdateRuntimeConfig(invalid_config),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// Speculative decoding with the fake MTP models: the MTP base model, whose
// decode and verify signatures return activations, the fake embedder, and a
// fake MTP drafter. A fake drafter drafts the tokens that the base model
// decodes next, as long as the executor gives it the right activation,
// position, attention mask and KV cache; see generate_checksum_fake_lm.py.
class FakeLmMtpTest : public ::testing::Test {
 protected:
  // The number of tokens that the fake drafters draft per round.
  static constexpr int kNumDrafts = 3;
  // A prompt that starts with this token misleads the fake drafters: only the
  // first draft of each of their rounds is right.
  static constexpr int kMisleadingToken = 31;

  // Creates `executor_` for the MTP base model with the drafter of
  // `drafter_file`.
  void CreateExecutor(absl::string_view drafter_file) {
    constexpr absl::string_view kBaseModelFile = "checksum_fake_lm_mtp.tflite";
    ASSERT_OK_AND_ASSIGN(resources_,
                         FakeLmModelResources::Create(
                             kBaseModelFile, "checksum_fake_lm_embedder.tflite",
                             /*executor_metadata=*/std::nullopt, drafter_file));
    ASSERT_OK_AND_ASSIGN(auto model_assets,
                         ModelAssets::Create(FakeLmModelPath(kBaseModelFile)));
    ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                            model_assets, Backend::CPU));
    settings.SetCacheDir(":nocache");
    settings.SetMaxNumTokens(kFakeLmContextSize);
    CpuConfig cpu_config;
    cpu_config.number_of_threads = 1;
    settings.SetBackendConfig(cpu_config);
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    env_ = std::make_unique<Environment>(std::move(env));
    ASSERT_OK_AND_ASSIGN(
        executor_, LlmLiteRtCompiledModelExecutorStatic::Create(settings, *env_,
                                                                *resources_));

    RuntimeConfig runtime_config;
    runtime_config.sampler_params = GreedySamplerParams();
    ASSERT_OK_AND_ASSIGN(auto context, executor_->CreateNewContext(
                                           std::nullopt, runtime_config));
    ASSERT_OK(executor_->RestoreContext(std::move(context)));
  }

  // Prefills `tokens` and appends them to `context_`.
  absl::Status Prefill(absl::Span<const int> tokens) {
    LITERT_ASSIGN_OR_RETURN(
        auto tokens_buffer,
        CopyToTensorBuffer<int>(tokens, {1, static_cast<int>(tokens.size())}));
    ExecutorInputs inputs;
    inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
    ABSL_RETURN_IF_ERROR(executor_->Prefill(inputs));
    context_.insert(context_.end(), tokens.begin(), tokens.end());
    return absl::OkStatus();
  }

  // Runs a decode step in the speculative decoding `mode`, and expects it to
  // return the `num_tokens` tokens that the fake LM decodes next.
  void DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode mode,
                                   int num_tokens) {
    SCOPED_TRACE(::testing::Message() << "Context size: " << context_.size());
    ExecutorDecodeParams params;
    params.SetSpeculativeDecodingConfig({.mode = mode});
    ASSERT_OK_AND_ASSIGN(auto output_tokens, executor_->Decode(params));
    ASSERT_EQ(output_tokens.size(), 1);
    std::vector<int> expected_tokens;
    for (int i = 0; i < num_tokens; ++i) {
      context_.push_back(FakeLmNextToken(context_));
      expected_tokens.push_back(context_.back());
    }
    EXPECT_THAT(output_tokens[0], ElementsAreArray(expected_tokens));
    ASSERT_OK_AND_ASSIGN(auto current_step, executor_->GetCurrentStep());
    EXPECT_EQ(current_step, context_.size());
  }

  std::unique_ptr<Environment> env_;
  std::unique_ptr<FakeLmModelResources> resources_;
  std::unique_ptr<LlmLiteRtCompiledModelExecutorStatic> executor_;
  // The tokens that the executor has processed or holds pending.
  std::vector<int> context_;
};

TEST_F(FakeLmMtpTest, AcceptsTheRightDrafts) {
  ASSERT_NO_FATAL_FAILURE(
      CreateExecutor("checksum_fake_lm_mtp_drafter.tflite"));
  ASSERT_OK(Prefill({3, 1, 4}));
  // The first round follows a plain decode step, which gives the drafter its
  // first activation. A round emits the drafts and one more token.
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(
      SpeculativeDecodingMode::kOn, 1 + kNumDrafts + 1));
  // The later rounds start from the activation of the round before.
  constexpr int kNumLaterRounds = 5;
  for (int round = 0; round < kNumLaterRounds; ++round) {
    ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(
        SpeculativeDecodingMode::kOn, kNumDrafts + 1));
  }

  const std::optional<ExecutorStats> stats = executor_->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->plain_steps(), 1);
  EXPECT_EQ(stats->mtp_rounds(), 1 + kNumLaterRounds);
  EXPECT_EQ(stats->mtp_num_draft_tokens(), (1 + kNumLaterRounds) * kNumDrafts);
  EXPECT_EQ(stats->mtp_num_accepted_tokens(),
            (1 + kNumLaterRounds) * kNumDrafts);
  EXPECT_EQ(stats->mtp_emitted_tokens(),
            (1 + kNumLaterRounds) * (kNumDrafts + 1));
}

// The prompt misleads the drafter: its drafts are wrong from the second one on,
// so every round accepts one draft. The next round then starts from the
// activation of the verify row of that draft, not of the last row.
TEST_F(FakeLmMtpTest, AcceptsTheDraftsBeforeTheFirstWrongOne) {
  ASSERT_NO_FATAL_FAILURE(
      CreateExecutor("checksum_fake_lm_mtp_drafter.tflite"));
  ASSERT_OK(Prefill({kMisleadingToken, 1, 4}));
  ASSERT_NO_FATAL_FAILURE(
      DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode::kOn, 1 + 1 + 1));
  constexpr int kNumLaterRounds = 5;
  for (int round = 0; round < kNumLaterRounds; ++round) {
    ASSERT_NO_FATAL_FAILURE(
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode::kOn, 1 + 1));
  }

  const std::optional<ExecutorStats> stats = executor_->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->mtp_rounds(), 1 + kNumLaterRounds);
  EXPECT_EQ(stats->mtp_num_draft_tokens(), (1 + kNumLaterRounds) * kNumDrafts);
  EXPECT_EQ(stats->mtp_num_accepted_tokens(), 1 + kNumLaterRounds);
}

// A constraint that forces the tokens masks the logits of every draft, so the
// drafter drafts the forced tokens whatever it prefers, and the verify pass,
// which is masked the same, accepts them all.
TEST_F(FakeLmMtpTest, DraftsTheTokensThatAConstraintForces) {
  ASSERT_NO_FATAL_FAILURE(
      CreateExecutor("checksum_fake_lm_mtp_drafter.tflite"));
  ASSERT_OK(Prefill({3, 1, 4}));
  StrictFakeConstraint constraint(ForcedTokens(), kFakeLmVocabSize);
  ASSERT_OK_AND_ASSIGN(auto decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));
  ExecutorDecodeParams params;
  params.SetConstrainedDecoder(decoder.get());
  params.SetSpeculativeDecodingConfig({.mode = SpeculativeDecodingMode::kOn});

  // The first round follows a plain step. Every round emits its drafts and one
  // more token.
  constexpr int kRoundSize = kNumDrafts + 1;
  int num_forced = 0;
  int num_rounds = 0;
  for (int step_size = 1 + kRoundSize;
       num_forced + step_size <= kForcedTokens.size(); step_size = kRoundSize) {
    EXPECT_THAT(executor_->Decode(params),
                IsOkAndHolds(ElementsAre(ElementsAreArray(
                    kForcedTokens.begin() + num_forced,
                    kForcedTokens.begin() + num_forced + step_size))));
    num_forced += step_size;
    ++num_rounds;
  }

  const std::optional<ExecutorStats> stats = executor_->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->mtp_rounds(), num_rounds);
  EXPECT_EQ(stats->mtp_num_accepted_tokens(), num_rounds * kNumDrafts);
}

TEST_F(FakeLmMtpTest, StartsOverFromAPlainStepAfterAPlainStep) {
  ASSERT_NO_FATAL_FAILURE(
      CreateExecutor("checksum_fake_lm_mtp_drafter.tflite"));
  ASSERT_OK(Prefill({3, 1, 4}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(
      SpeculativeDecodingMode::kOn, 1 + kNumDrafts + 1));
  ASSERT_NO_FATAL_FAILURE(
      DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode::kOff, 1));
  // The plain step did not leave an activation for the drafter behind, so the
  // next round takes one from a plain decode step again.
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(
      SpeculativeDecodingMode::kOn, 1 + kNumDrafts + 1));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(
      SpeculativeDecodingMode::kOn, kNumDrafts + 1));
}

TEST_F(FakeLmMtpTest, StartsOverFromAPlainStepAfterAPrefill) {
  ASSERT_NO_FATAL_FAILURE(
      CreateExecutor("checksum_fake_lm_mtp_drafter.tflite"));
  ASSERT_OK(Prefill({3, 1, 4}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(
      SpeculativeDecodingMode::kOn, 1 + kNumDrafts + 1));
  // A prefill does not leave an activation for the drafter behind, so the next
  // round takes one from a plain decode step again.
  ASSERT_OK(Prefill({1, 5, 9}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(
      SpeculativeDecodingMode::kOn, 1 + kNumDrafts + 1));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(
      SpeculativeDecodingMode::kOn, kNumDrafts + 1));
}

TEST_F(FakeLmMtpTest, DecodesPlainlyWhenARoundDoesNotFitIntoTheContext) {
  ASSERT_NO_FATAL_FAILURE(
      CreateExecutor("checksum_fake_lm_mtp_drafter.tflite"));
  ASSERT_OK(Prefill({3, 1, 4, 1}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(
      SpeculativeDecodingMode::kOn, 1 + kNumDrafts + 1));
  // Rounds of kNumDrafts + 1 tokens as long as they fit.
  while (context_.size() + kNumDrafts + 1 <= kFakeLmContextSize) {
    ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(
        SpeculativeDecodingMode::kOn, kNumDrafts + 1));
  }
  ASSERT_EQ(context_.size(), kFakeLmContextSize - kNumDrafts);
  // The rest of the context is too short for a round.
  ASSERT_NO_FATAL_FAILURE(
      DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode::kOn, 1));
  ASSERT_NO_FATAL_FAILURE(
      DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode::kOn, 1));
}

INSTANTIATE_TEST_SUITE_P(
    FakeLms, FakeLmExecutorTest,
    ::testing::Values(
        FakeLmTestCase{.name = "TokenInput",
                       .model_file = "checksum_fake_lm.tflite"},
        FakeLmTestCase{.name = "TokenInputWithoutVerify",
                       .model_file = "checksum_fake_lm_no_verify.tflite",
                       .supports_draft_verification = false},
        FakeLmTestCase{.name = "TokenInputWithLoraParamTensor",
                       .model_file = "checksum_fake_lm_lora.tflite",
                       .supports_draft_verification = false},
        // Invalid verify signatures disturb neither decoding nor the valid
        // verify signature.
        FakeLmTestCase{.name = "TokenInputWithInvalidVerify",
                       .model_file = "checksum_fake_lm_invalid_verify.tflite"},
        FakeLmTestCase{.name = "EmbeddingInput",
                       .model_file = "checksum_fake_lm_embedding_input.tflite",
                       .embedder_file = "checksum_fake_lm_embedder.tflite"},
        FakeLmTestCase{.name = "RecurrentState",
                       .model_file = "checksum_fake_lm_recurrent.tflite",
                       .variant = FakeLmVariant::kRecurrent,
                       .supports_draft_verification = false,
                       .why_no_draft_verification = "cannot be rewound"},
        // The rewinds of these tests go back to tokens that the ring still
        // holds. Like a recurrent state, the ring doesn't get back the tokens
        // that were overwritten after the step.
        FakeLmTestCase{.name = "RingBufferLocalKvCache",
                       .model_file = "checksum_fake_lm_ring.tflite",
                       .variant = FakeLmVariant::kRing,
                       .supports_draft_verification = false}),
    [](const ::testing::TestParamInfo<FakeLmTestCase>& info) {
      return info.param.name;
    });

// Verifies that running a LoRA-capable model without an active LoRA adapter
// binds zeroed LoRA weight buffers and populates `lora_param_tensor` with the
// expected channel range on every prefill and decode pass.
TEST(FakeLmLoraParamTensorTest, ZeroLoraBuffersFillLoraParamTensorRange) {
  ASSERT_OK_AND_ASSIGN(auto resources, FakeLmModelResources::Create(
                                           "checksum_fake_lm_lora.tflite",
                                           /*embedder_file=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(
      auto model_assets,
      ModelAssets::Create(FakeLmModelPath("checksum_fake_lm_lora.tflite")));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  settings.SetCacheDir(":nocache");
  settings.SetMaxNumTokens(kFakeLmContextSize);
  CpuConfig cpu_config;
  cpu_config.number_of_threads = 1;
  settings.SetBackendConfig(cpu_config);
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(
      auto executor,
      LlmLiteRtCompiledModelExecutorStatic::Create(settings, env, *resources));

  int prefill_checks = 0;
  int decode_checks = 0;
  executor->UpdatePreGraphRunCallback(
      [&](absl::string_view signature_name, int current_step,
          absl::flat_hash_map<absl::string_view, TensorBuffer>&
              tensor_buffers) {
        auto param_it = tensor_buffers.find("lora_param_tensor");
        ASSERT_NE(param_it, tensor_buffers.end());
        auto param_span = ReferTensorBufferAsSpan<int32_t>(param_it->second);
        ASSERT_TRUE(param_span);
        // Element 0 is the start index (0); the rest are the largest non-rank
        // extent across LoRA inputs: max(4 * 16, 48) = 64.
        EXPECT_THAT(*param_span, ElementsAre(0, 64, 64, 64, 64, 64, 64))
            << "signature: " << signature_name;

        for (absl::string_view weight_name :
             {"key_w_prime_left_0", "query_w_prime_right_0"}) {
          auto weight_it = tensor_buffers.find(weight_name);
          ASSERT_NE(weight_it, tensor_buffers.end()) << weight_name;
          LITERT_ASSERT_OK_AND_ASSIGN(size_t packed_size,
                                      weight_it->second.PackedSize());
          LITERT_ASSERT_OK_AND_ASSIGN(
              auto lock_and_ptr,
              litert::TensorBufferScopedLock::Create<const uint16_t>(
                  weight_it->second, litert::TensorBuffer::LockMode::kRead));
          absl::Span<const uint16_t> weight_span(
              lock_and_ptr.second, packed_size / sizeof(uint16_t));
          EXPECT_THAT(weight_span, ::testing::Each(0)) << weight_name;
        }
        if (signature_name == "decode") {
          ++decode_checks;
        } else {
          ++prefill_checks;
        }
      });

  const std::vector<int> prompt = {3, 1, 4};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto tokens_buffer,
      CopyToTensorBuffer<int>(prompt, {1, static_cast<int>(prompt.size())}));
  ExecutorInputs inputs;
  inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
  ASSERT_OK(executor->Prefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto output_tokens, executor->Decode());
  // Confirm the pre-graph callback ran and checked LoRA bindings on prefill.
  EXPECT_GT(prefill_checks, 0);
  // Confirm the pre-graph callback ran and checked LoRA bindings on decode.
  EXPECT_GT(decode_checks, 0);
  // Confirm zeroed LoRA weights leave the base model's checksum output intact.
  EXPECT_THAT(output_tokens, ElementsAre(ElementsAre(FakeLmNextToken(prompt))));

  // Clearing the pre-graph callback exercises the cached positional decode
  // binding fast path (including zero LoRA buffer bindings, custom
  // caller-supplied output_logits buffers, and post-Reset rebinding).
  executor->UpdatePreGraphRunCallback(nullptr);
  std::vector<int> context = prompt;
  context.push_back(output_tokens[0][0]);

  ASSERT_OK_AND_ASSIGN(auto cached_step_1, executor->Decode());
  EXPECT_THAT(cached_step_1,
              ElementsAre(ElementsAre(FakeLmNextToken(context))));
  context.push_back(cached_step_1[0][0]);

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto custom_logits,
      CreateTensorBuffer<float>({1, 1, kFakeLmVocabSize}));
  ASSERT_OK(executor->Decode(ExecutorInputs(), custom_logits));
  LITERT_ASSERT_OK_AND_ASSIGN(auto logits_vals,
                              CopyFromTensorBuffer<float>(custom_logits));
  const int custom_argmax = static_cast<int>(
      std::max_element(logits_vals.begin(), logits_vals.end()) -
      logits_vals.begin());
  EXPECT_EQ(custom_argmax, FakeLmNextToken(context));
  context.push_back(custom_argmax);

  // Subsequent DecodeLogits(inputs) must restore the internal default logits
  // output buffer slot in the cached binding table.
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto next_in_buf, CopyToTensorBuffer<int>({custom_argmax}, {1, 1}));
  ExecutorInputs next_inputs;
  next_inputs.SetTextData(ExecutorTextData(std::move(next_in_buf)));
  ASSERT_OK_AND_ASSIGN(auto default_logits_3,
                       executor->DecodeLogits(next_inputs));
  LITERT_ASSERT_OK_AND_ASSIGN(auto logits_vals_3,
                              CopyFromTensorBuffer<float>(default_logits_3));
  const int default_argmax_3 = static_cast<int>(
      std::max_element(logits_vals_3.begin(), logits_vals_3.end()) -
      logits_vals_3.begin());
  EXPECT_EQ(default_argmax_3, FakeLmNextToken(context));

  // Reset must invalidate cached bindings cleanly for a fresh prompt.
  ASSERT_OK(executor->Reset());
  const std::vector<int> prompt2 = {7, 2};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto tokens_buffer2,
      CopyToTensorBuffer<int>(prompt2, {1, static_cast<int>(prompt2.size())}));
  ExecutorInputs inputs2;
  inputs2.SetTextData(ExecutorTextData(std::move(tokens_buffer2)));
  ASSERT_OK(executor->Prefill(inputs2));
  ASSERT_OK_AND_ASSIGN(auto after_reset, executor->Decode());
  EXPECT_THAT(after_reset, ElementsAre(ElementsAre(FakeLmNextToken(prompt2))));
}

INSTANTIATE_TEST_SUITE_P(
    FakeLms, FakeLmDraftVerificationTest,
    ::testing::Values(
        FakeLmTestCase{.name = "TokenInput",
                       .model_file = "checksum_fake_lm.tflite",
                       .widest_verify_width = 8},
        FakeLmTestCase{.name = "TokenInputWithInvalidVerify",
                       .model_file = "checksum_fake_lm_invalid_verify.tflite"},
        FakeLmTestCase{.name = "EmbeddingInput",
                       .model_file = "checksum_fake_lm_embedding_input.tflite",
                       .embedder_file = "checksum_fake_lm_embedder.tflite"}),
    [](const ::testing::TestParamInfo<FakeLmTestCase>& info) {
      return info.param.name;
    });

}  // namespace
}  // namespace litert::lm
