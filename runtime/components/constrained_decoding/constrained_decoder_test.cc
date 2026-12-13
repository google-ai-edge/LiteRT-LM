// Copyright 2025 The ODML Authors.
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

#include "runtime/components/constrained_decoding/constrained_decoder.h"

#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_model_types.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_expected.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/constrained_decoding/logit_mask.h"
#include "runtime/util/convert_tensor_buffer.h"

namespace litert::lm {
namespace {

using ::testing::status::StatusIs;

// The masking graphs express "disallowed" as a large negative bias rather than
// -inf, so disallowed tokens are checked for being effectively impossible
// instead of for equality.
constexpr float kDisallowedLogitThreshold = -1e8f;

// Token ids of a toy vocabulary: <pad>, <eos>, "a", "b", "c", <unk>.
constexpr int kEosId = 1;
constexpr int kTokenA = 2;
constexpr int kTokenB = 3;
constexpr int kTokenC = 4;
constexpr int kVocabSize = 6;

// Test-only constraint accepting either ("a", "b", <eos>) or ("c", <eos>) so
// batched tests can verify independent constraint state per batch row.
class BranchingConstraint : public Constraint {
 public:
  enum class Step { kStart, kAfterA, kExpectEos, kEnded };

  class BranchingState : public Constraint::State {
   public:
    explicit BranchingState(Step step) : step_(step) {}
    Step step() const { return step_; }

   private:
    Step step_;
  };

  explicit BranchingConstraint(int vocabulary_size)
      : vocabulary_size_(vocabulary_size) {}

  std::unique_ptr<State> Start() const override {
    return std::make_unique<BranchingState>(Step::kStart);
  }

  bool IsEnded(const State& state) const override {
    return static_cast<const BranchingState&>(state).step() == Step::kEnded;
  }

  int GetVocabularySize() const override { return vocabulary_size_; }

  absl::StatusOr<std::unique_ptr<State>> ComputeNext(const State& state,
                                                     int token) const override {
    switch (static_cast<const BranchingState&>(state).step()) {
      case Step::kStart:
        if (token == kTokenA) {
          return std::make_unique<BranchingState>(Step::kAfterA);
        }
        if (token == kTokenC) {
          return std::make_unique<BranchingState>(Step::kExpectEos);
        }
        return absl::InvalidArgumentError("Unexpected first token");
      case Step::kAfterA:
        if (token == kTokenB) {
          return std::make_unique<BranchingState>(Step::kExpectEos);
        }
        return absl::InvalidArgumentError("Expected token b");
      case Step::kExpectEos:
        if (token == kEosId) {
          return std::make_unique<BranchingState>(Step::kEnded);
        }
        return absl::InvalidArgumentError("Expected <eos>");
      case Step::kEnded:
        return absl::InvalidArgumentError("Constraint already ended");
    }
    return absl::InternalError("Invalid state");
  }

  absl::StatusOr<std::unique_ptr<LogitMask>> ComputeMask(
      const State& state) const override {
    switch (static_cast<const BranchingState&>(state).step()) {
      case Step::kStart:
        return BitmapLogitMask::CreateFromAllowedTokens(vocabulary_size_,
                                                        {kTokenA, kTokenC});
      case Step::kAfterA:
        return BitmapLogitMask::CreateSingleAllowedToken(vocabulary_size_,
                                                         kTokenB);
      case Step::kExpectEos:
        return BitmapLogitMask::CreateSingleAllowedToken(vocabulary_size_,
                                                         kEosId);
      case Step::kEnded:
        return BitmapLogitMask::CreateAllDisallowed(vocabulary_size_);
    }
    return absl::InternalError("Invalid state");
  }

 private:
  const int vocabulary_size_;
};

template <typename T>
Expected<TensorBuffer> CreateTokenIdsTensorBuffer(const Environment& env,
                                                  T data[],
                                                  std::vector<int32_t> dims) {
  LiteRtElementType element_type = LiteRtElementType::kLiteRtElementTypeNone;
  if constexpr (std::is_same_v<T, int32_t>) {
    element_type = kLiteRtElementTypeInt32;
  } else if constexpr (std::is_same_v<T, float>) {
    element_type = kLiteRtElementTypeFloat32;
  }
  RankedTensorType tokens_id_tensor_type(
      {/*.element_type=*/element_type, BuildLayout(dims)});
  size_t buffer_size =
      std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int>()) *
      sizeof(data[0]);
  auto tokens_id_tensor_buffer =
      TensorBuffer::CreateManaged(env, ::litert::TensorBufferType::kHostMemory,
                                  tokens_id_tensor_type, buffer_size);
  if (!tokens_id_tensor_buffer.HasValue()) {
    return tokens_id_tensor_buffer;
  }
  {
    auto lock_and_addr = TensorBufferScopedLock::Create(
        tokens_id_tensor_buffer.Value(), TensorBuffer::LockMode::kWrite);
    if (lock_and_addr.HasValue()) {
      std::memcpy(lock_and_addr->second, data, buffer_size);
    }
  }
  return tokens_id_tensor_buffer;
}

class ConstrainedDecoderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto env = litert::Environment::Create({});
    ASSERT_TRUE(env.HasValue());
    env_ = std::make_unique<litert::Environment>(std::move(*env));
  }

  // Returns a constraint that only accepts the token sequence "a", "b", <eos>.
  std::unique_ptr<Constraint> CreateAbConstraint() const {
    return std::make_unique<FakeConstraint>(
        std::vector<int>{kTokenA, kTokenB, kEosId}, vocab_size_);
  }

  std::unique_ptr<litert::Environment> env_;
  const int vocab_size_ = kVocabSize;
};

TEST_F(ConstrainedDecoderTest, UpdateStateAndProcessLogitsBatchSize1) {
  std::unique_ptr<Constraint> constraint = CreateAbConstraint();
  ASSERT_OK_AND_ASSIGN(
      auto constrained_decoder,
      ConstrainedDecoder::Create(constraint.get(), /*batch_size=*/1, *env_,
                                 HwAccelerators::kCpu,
                                 /*force_graph_on_host=*/true));

  // Create a tensor buffer for the token ids for "a".
  const litert::Environment& env = *env_;
  int32_t token_ids[] = {kTokenA};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto tokens_id_tensor_buffer,
      CreateTokenIdsTensorBuffer<int32_t>(env, token_ids, {1, 1}));

  // Update state with "a".
  ASSERT_OK(constrained_decoder->UpdateState(tokens_id_tensor_buffer));

  // Create a tensor buffer for the logits with all values set to 2.0f.
  std::vector<float> logits_data(vocab_size_, 2.0f);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto logits_tensor_buffer,
      CreateTokenIdsTensorBuffer<float>(env, logits_data.data(),
                                        {1, 1, vocab_size_}));

  ASSERT_OK(constrained_decoder->ProcessLogits(logits_tensor_buffer));

  // Verify that only the "b" token is allowed.
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto masked_logits_span,
      ReferTensorBufferAsSpan<float>(logits_tensor_buffer));
  for (int i = 0; i < vocab_size_; ++i) {
    if (i == kTokenB) {
      EXPECT_EQ(masked_logits_span[i], 2.0f);
    } else {
      EXPECT_LT(masked_logits_span[i], kDisallowedLogitThreshold);
    }
  }

  int32_t new_token_ids[] = {kTokenB};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto new_token_ids_tensor_buffer,
      CreateTokenIdsTensorBuffer<int32_t>(env, new_token_ids, {1, 1}));

  // Update state with "b".
  ASSERT_OK(constrained_decoder->UpdateState(new_token_ids_tensor_buffer));

  // Create a tensor buffer for the logits with all values set to 3.0f.
  std::vector<float> new_logits_data(vocab_size_, 3.0f);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto new_logits_tensor_buffer,
      CreateTokenIdsTensorBuffer<float>(env, new_logits_data.data(),
                                        {1, 1, vocab_size_}));

  // Update state with "b".
  ASSERT_OK(constrained_decoder->ProcessLogits(new_logits_tensor_buffer));

  // Verify that only the "<eos>" token is allowed.
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto new_masked_logits_span,
      ReferTensorBufferAsSpan<float>(new_logits_tensor_buffer));
  for (int i = 0; i < vocab_size_; ++i) {
    if (i == kEosId) {
      EXPECT_EQ(new_masked_logits_span[i], 3.0f);
    } else {
      EXPECT_LT(new_masked_logits_span[i], kDisallowedLogitThreshold);
    }
  }
}

TEST_F(ConstrainedDecoderTest, UpdateStateAndProcessLogitsBatchSize2) {
  // Accepts either ("a", "b", <eos>) or ("c", <eos>) so row 0 and row 1
  // diverge into different expected next tokens after step 1.
  auto constraint = std::make_unique<BranchingConstraint>(vocab_size_);
  ASSERT_OK_AND_ASSIGN(
      auto constrained_decoder,
      ConstrainedDecoder::Create(constraint.get(), /*batch_size=*/2, *env_,
                                 HwAccelerators::kCpu,
                                 /*force_graph_on_host=*/true));

  // Feed different tokens ("a" and "c") to batch rows 0 and 1.
  const litert::Environment& env = *env_;
  int32_t token_ids[] = {kTokenA, kTokenC};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto tokens_id_tensor_buffer,
      CreateTokenIdsTensorBuffer<int32_t>(env, token_ids, {2, 1}));

  ASSERT_OK(constrained_decoder->UpdateState(tokens_id_tensor_buffer));

  std::vector<float> logits_data(vocab_size_ * 2, 1.0f);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto logits_tensor_buffer,
      CreateTokenIdsTensorBuffer<float>(env, logits_data.data(),
                                        {2, 1, vocab_size_}));

  ASSERT_OK(constrained_decoder->ProcessLogits(logits_tensor_buffer));

  // Verify row 0 allows only "b" and row 1 allows only "<eos>".
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto masked_logits_span,
      ReferTensorBufferAsSpan<float>(logits_tensor_buffer));
  const int expected_allowed_tokens[] = {kTokenB, kEosId};
  for (int row = 0; row < 2; ++row) {
    for (int token_id = 0; token_id < vocab_size_; ++token_id) {
      const float logit = masked_logits_span[row * vocab_size_ + token_id];
      if (token_id == expected_allowed_tokens[row]) {
        EXPECT_EQ(logit, 1.0f);
      } else {
        EXPECT_LT(logit, kDisallowedLogitThreshold);
      }
    }
  }
}

TEST_F(ConstrainedDecoderTest, UpdateStateFailsWithWrongBatchSize) {
  std::unique_ptr<Constraint> constraint = CreateAbConstraint();
  ASSERT_OK_AND_ASSIGN(
      auto constrained_decoder,
      ConstrainedDecoder::Create(constraint.get(), /*batch_size=*/2, *env_,
                                 HwAccelerators::kCpu,
                                 /*force_graph_on_host=*/true));

  // Create a tensor buffer for the token ids for "a".
  const litert::Environment& env = *env_;
  int32_t token_ids[] = {kTokenA};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto tokens_id_tensor_buffer,
      CreateTokenIdsTensorBuffer<int32_t>(env, token_ids, {1, 1}));

  // UpdateState should fail because the batch size does not match the expected
  // batch size.
  EXPECT_THAT(constrained_decoder->UpdateState(tokens_id_tensor_buffer),
              StatusIs(absl::StatusCode::kInternal));
}

TEST_F(ConstrainedDecoderTest, ProcessLogitsFailsWithWrongBatchSize) {
  std::unique_ptr<Constraint> constraint = CreateAbConstraint();
  ASSERT_OK_AND_ASSIGN(
      auto constrained_decoder,
      ConstrainedDecoder::Create(constraint.get(), /*batch_size=*/1, *env_,
                                 HwAccelerators::kCpu,
                                 /*force_graph_on_host=*/true));

  // Create a tensor buffer for the token ids for "a".
  const litert::Environment& env = *env_;
  int32_t token_ids[] = {kTokenA};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto tokens_id_tensor_buffer,
      CreateTokenIdsTensorBuffer<int32_t>(env, token_ids, {1, 1}));

  // Update state with "a".
  ASSERT_OK(constrained_decoder->UpdateState(tokens_id_tensor_buffer));

  std::vector<float> logits_data(vocab_size_ * 2, 1.0f);
  RankedTensorType logits_tensor_type(
      {/*.element_type=*/kLiteRtElementTypeFloat32,
       BuildLayout({2, 1, vocab_size_})});
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto logits_tensor_buffer,
      CreateTokenIdsTensorBuffer<float>(env, logits_data.data(),
                                        {2, 1, vocab_size_}));
  // ProcessLogits should fail because the batch size does not match the
  // expected batch size.
  EXPECT_THAT(constrained_decoder->ProcessLogits(logits_tensor_buffer),
              StatusIs(absl::StatusCode::kInternal));
}

TEST_F(ConstrainedDecoderTest, ProcessLogitsWithPaddedVocabSize) {
  std::unique_ptr<Constraint> constraint = CreateAbConstraint();
  ASSERT_OK_AND_ASSIGN(
      auto constrained_decoder,
      ConstrainedDecoder::Create(constraint.get(), /*batch_size=*/1, *env_,
                                 HwAccelerators::kCpu,
                                 /*force_graph_on_host=*/true));

  // Create a tensor buffer for the token ids for "a".
  const litert::Environment& env = *env_;
  int32_t token_ids[] = {kTokenA};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto tokens_id_tensor_buffer,
      CreateTokenIdsTensorBuffer<int32_t>(env, token_ids, {1, 1}));

  // Update state with "a".
  ASSERT_OK(constrained_decoder->UpdateState(tokens_id_tensor_buffer));

  // Padded model vocabulary dimension (larger than constraint vocabulary size).
  int padded_vocab_size = vocab_size_ + 16;
  std::vector<float> logits_data(padded_vocab_size, 2.0f);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto logits_tensor_buffer,
      CreateTokenIdsTensorBuffer<float>(env, logits_data.data(),
                                        {1, 1, padded_vocab_size}));

  // ProcessLogits should succeed with padded vocabulary size.
  ASSERT_OK(constrained_decoder->ProcessLogits(logits_tensor_buffer));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto masked_logits_span,
      ReferTensorBufferAsSpan<float>(logits_tensor_buffer));
  for (int i = 0; i < padded_vocab_size; ++i) {
    if (i == kTokenB) {
      EXPECT_EQ(masked_logits_span[i], 2.0f);
    } else {
      EXPECT_LT(masked_logits_span[i], kDisallowedLogitThreshold);
    }
  }
}

TEST_F(ConstrainedDecoderTest, ProcessLogitsOnHostMemorySucceedsWithoutAccel) {
  std::unique_ptr<Constraint> constraint = CreateAbConstraint();
  ASSERT_OK_AND_ASSIGN(
      auto constrained_decoder,
      ConstrainedDecoder::CreateForHost(constraint.get(), /*batch_size=*/1));

  std::vector<float> logits_data(vocab_size_, 2.0f);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto logits_tensor_buffer,
      CreateTokenIdsTensorBuffer<float>(*env_, logits_data.data(),
                                        {1, 1, vocab_size_}));

  ASSERT_OK(constrained_decoder->ProcessLogits(logits_tensor_buffer));

  // The constraint only permits "a" at the start, so every other token must be
  // masked out.
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto masked_logits_span,
      ReferTensorBufferAsSpan<float>(logits_tensor_buffer));
  for (int i = 0; i < vocab_size_; ++i) {
    if (i == kTokenA) {
      EXPECT_EQ(masked_logits_span[i], 2.0f);
    } else {
      EXPECT_LT(masked_logits_span[i], kDisallowedLogitThreshold);
    }
  }
}

constexpr int kFakeVocabSize = 32;

// Returns the position of `state` in the token sequence of a `FakeConstraint`.
int FakeStateIndex(const Constraint::State& state) {
  return static_cast<const FakeConstraint::FakeState&>(state).index();
}

TEST(ConstrainedDecoderStateTest, GetStateStartsAtStartState) {
  FakeConstraint constraint({10, 20}, kFakeVocabSize);
  ASSERT_OK_AND_ASSIGN(auto decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));

  ASSERT_OK_AND_ASSIGN(const Constraint::State* state, decoder->GetState(0));
  EXPECT_EQ(FakeStateIndex(*state), 0);
}

TEST(ConstrainedDecoderStateTest, GetStateReflectsUpdateState) {
  FakeConstraint constraint({10, 20}, kFakeVocabSize);
  ASSERT_OK_AND_ASSIGN(auto decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));

  std::vector<int> token = {10};
  ASSERT_OK(decoder->UpdateState(absl::MakeSpan(token)));
  ASSERT_OK_AND_ASSIGN(const Constraint::State* state, decoder->GetState(0));
  EXPECT_EQ(FakeStateIndex(*state), 1);

  // The second token ends the constraint, which restarts it.
  token = {20};
  ASSERT_OK(decoder->UpdateState(absl::MakeSpan(token)));
  ASSERT_OK_AND_ASSIGN(state, decoder->GetState(0));
  EXPECT_EQ(FakeStateIndex(*state), 0);
}

TEST(ConstrainedDecoderStateTest, GetStateRejectsOutOfRangeIndex) {
  FakeConstraint constraint({10, 20}, kFakeVocabSize);
  ASSERT_OK_AND_ASSIGN(auto decoder, ConstrainedDecoder::CreateForHost(
                                         &constraint, /*batch_size=*/2));

  EXPECT_OK(decoder->GetState(1));
  EXPECT_THAT(decoder->GetState(-1), StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_THAT(decoder->GetState(2), StatusIs(absl::StatusCode::kOutOfRange));
}

TEST(ConstrainedDecoderStateTest, SetStateReplacesStateOfOneSequence) {
  FakeConstraint constraint({10, 20}, kFakeVocabSize);
  ASSERT_OK_AND_ASSIGN(auto decoder, ConstrainedDecoder::CreateForHost(
                                         &constraint, /*batch_size=*/2));

  ASSERT_OK(
      decoder->SetState(1, std::make_unique<FakeConstraint::FakeState>(1)));
  ASSERT_OK_AND_ASSIGN(const Constraint::State* state, decoder->GetState(0));
  EXPECT_EQ(FakeStateIndex(*state), 0);
  ASSERT_OK_AND_ASSIGN(state, decoder->GetState(1));
  EXPECT_EQ(FakeStateIndex(*state), 1);

  // `UpdateState()` continues from the state that was set.
  std::vector<int> tokens = {10, 20};
  ASSERT_OK(decoder->UpdateState(absl::MakeSpan(tokens)));
  ASSERT_OK_AND_ASSIGN(state, decoder->GetState(0));
  EXPECT_EQ(FakeStateIndex(*state), 1);
  ASSERT_OK_AND_ASSIGN(state, decoder->GetState(1));
  EXPECT_EQ(FakeStateIndex(*state), 0);
}

TEST(ConstrainedDecoderStateTest, SetStateRejectsInvalidArguments) {
  FakeConstraint constraint({10, 20}, kFakeVocabSize);
  ASSERT_OK_AND_ASSIGN(auto decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));

  EXPECT_THAT(
      decoder->SetState(1, std::make_unique<FakeConstraint::FakeState>(1)),
      StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_THAT(decoder->SetState(0, nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // The state is unchanged after the failed calls.
  ASSERT_OK_AND_ASSIGN(const Constraint::State* state, decoder->GetState(0));
  EXPECT_EQ(FakeStateIndex(*state), 0);
}

TEST(AdvanceConstraintStateTest, ReturnsNextStateWithoutModifyingInput) {
  FakeConstraint constraint({10, 20}, kFakeVocabSize);
  std::unique_ptr<Constraint::State> start = constraint.Start();

  ASSERT_OK_AND_ASSIGN(auto next,
                       AdvanceConstraintState(constraint, *start, 10));

  EXPECT_EQ(FakeStateIndex(*next), 1);
  EXPECT_EQ(FakeStateIndex(*start), 0);
}

TEST(AdvanceConstraintStateTest, RestartsWhenConstraintEnds) {
  FakeConstraint constraint({10, 20}, kFakeVocabSize);
  const FakeConstraint::FakeState last_token_state(1);

  ASSERT_OK_AND_ASSIGN(
      auto next, AdvanceConstraintState(constraint, last_token_state, 20));

  EXPECT_EQ(FakeStateIndex(*next), 0);
}

TEST(AdvanceConstraintStateTest, PropagatesComputeNextErrors) {
  FakeConstraint constraint({10, 20}, kFakeVocabSize);
  // `FakeConstraint::ComputeNext()` rejects states past the end of its
  // sequence.
  const FakeConstraint::FakeState ended_state(2);

  EXPECT_THAT(AdvanceConstraintState(constraint, ended_state, 10),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(AdvanceConstraintStateTest, MatchesUpdateState) {
  FakeConstraint constraint({10, 20, 30}, kFakeVocabSize);
  ASSERT_OK_AND_ASSIGN(auto decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));
  std::unique_ptr<Constraint::State> state = constraint.Start();

  for (int token : {10, 20, 30, 10, 20}) {
    std::vector<int> step_token = {token};
    ASSERT_OK(decoder->UpdateState(absl::MakeSpan(step_token)));
    ASSERT_OK_AND_ASSIGN(state,
                         AdvanceConstraintState(constraint, *state, token));
    ASSERT_OK_AND_ASSIGN(const Constraint::State* decoder_state,
                         decoder->GetState(0));
    EXPECT_EQ(FakeStateIndex(*decoder_state), FakeStateIndex(*state));
  }
}

}  // namespace
}  // namespace litert::lm
