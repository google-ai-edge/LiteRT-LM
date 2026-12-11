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

#include "runtime/executor/tensor_api/tensor_api_llm_executor.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/vector.h"  // from @flatbuffers
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "tensor/models/common/tensor_api_decoder.h"  // from @litert
#include "tensor/models/common/text_decoder_runtime.h"  // from @litert
#include "tensor/models/common/tflite_weight_source.h"  // from @litert
#include "tensor/models/common/weight_hooks.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/model_resources_hf_dir.h"
#include "runtime/components/model_resources_litert_lm.h"
#include "runtime/components/model_resources_task.h"
#include "runtime/components/random_state.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/tensor_api/tensor_api_model_resources.h"
#include "runtime/executor/tensor_api/test_util.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/file_util.h"
#include "runtime/util/litert_lm_loader.h"
#include "runtime/util/model_asset_bundle_resources.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // NOLINT
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_header_schema_generated.h"

namespace litert::lm {
namespace {

namespace tensor_api = ::litert::tensor::models::common;

using ::testing::AllOf;
using ::testing::Contains;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::EndsWith;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;
using ::testing::StartsWith;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

constexpr int kVocabSize = 16;

// Logits that identify `sequence`: different sequences get different logits.
std::vector<float> LogitsOf(absl::Span<const int> sequence) {
  uint64_t hash = 1469598103934665603ULL;
  for (const int token : sequence) {
    hash = (hash ^ static_cast<uint64_t>(token + 1)) * 1099511628211ULL;
  }
  std::vector<float> logits(kVocabSize);
  for (int i = 0; i < kVocabSize; ++i) {
    logits[i] = static_cast<float>((hash >> (3 * i)) & 0xff);
  }
  return logits;
}

// The greedy token after `sequence`.
int GreedyTokenOf(absl::Span<const int> sequence) {
  const std::vector<float> logits = LogitsOf(sequence);
  return static_cast<int>(absl::c_max_element(logits) - logits.begin());
}

// The `k` tokens with the largest logits after `sequence`.
std::vector<int> TopTokensOf(absl::Span<const int> sequence, int k) {
  const std::vector<float> logits = LogitsOf(sequence);
  std::vector<int> tokens(kVocabSize);
  for (int i = 0; i < kVocabSize; ++i) tokens[i] = i;
  absl::c_stable_sort(tokens,
                      [&](int a, int b) { return logits[a] > logits[b]; });
  tokens.resize(k);
  return tokens;
}

// A decoder that records its calls and returns `LogitsOf` its sequence.
class FakeDecoder : public tensor_api::TensorApiDecoder {
 public:
  FakeDecoder(int max_seq_len, bool supports_truncate) {
    info_.model_type = "fake";
    info_.model_name = "Fake";
    info_.backend_name = "fake";
    info_.vocab_size = kVocabSize;
    info_.hidden_size = 8;
    info_.max_seq_len = max_seq_len;
    info_.supports_truncate = supports_truncate;
  }

  const tensor_api::DecoderInfo& info() const override { return info_; }
  int position() const override { return static_cast<int>(tokens_.size()); }

  absl::StatusOr<std::vector<float>> Append(
      absl::Span<const int> tokens) override {
    calls_.push_back(absl::StrCat("Append(", absl::StrJoin(tokens, ","), ")"));
    if (fail_next_append_) {
      // Fail after the first token, as a failing pass might.
      fail_next_append_ = false;
      tokens_.push_back(tokens[0]);
      return absl::InternalError("Injected failure.");
    }
    if (tokens.empty() || tokens_.size() + tokens.size() > info_.max_seq_len) {
      return absl::OutOfRangeError("Bad append.");
    }
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    return LogitsOf(tokens_);
  }

  absl::StatusOr<int> AppendNextToken(absl::Span<const int> tokens) override {
    calls_.push_back(
        absl::StrCat("AppendNextToken(", absl::StrJoin(tokens, ","), ")"));
    if (fail_next_append_) {
      fail_next_append_ = false;
      tokens_.push_back(tokens[0]);
      return absl::InternalError("Injected failure.");
    }
    if (tokens.empty() || tokens_.size() + tokens.size() > info_.max_seq_len) {
      return absl::OutOfRangeError("Bad append.");
    }
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    return GreedyTokenOf(tokens_);
  }

  int MaxDeviceTopK() const override { return max_device_top_k_; }

  absl::StatusOr<tensor_api::TopKLogits> AppendTopK(
      absl::Span<const int> tokens, int k) override {
    calls_.push_back(
        absl::StrCat("AppendTopK(", absl::StrJoin(tokens, ","), ";k=", k, ")"));
    if (fail_next_append_) {
      fail_next_append_ = false;
      tokens_.push_back(tokens[0]);
      return absl::InternalError("Injected failure.");
    }
    if (tokens.empty() || tokens_.size() + tokens.size() > info_.max_seq_len) {
      return absl::OutOfRangeError("Bad append.");
    }
    if (k <= 0 || k > max_device_top_k_) {
      return absl::InvalidArgumentError("Bad k.");
    }
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    const std::vector<float> logits = LogitsOf(tokens_);
    const int capped_k = std::min(k, kVocabSize);
    const std::vector<int> top_tokens = TopTokensOf(tokens_, capped_k);
    tensor_api::TopKLogits result;
    result.tokens = top_tokens;
    result.logits.reserve(capped_k);
    for (int t : top_tokens) {
      result.logits.push_back(logits[t]);
    }
    return result;
  }

  absl::Status Truncate(int position) override {
    calls_.push_back(absl::StrCat("Truncate(", position, ")"));
    if (fail_next_truncate_) {
      fail_next_truncate_ = false;
      return absl::InternalError("Injected truncate failure.");
    }
    if (position < 0 || position > tokens_.size()) {
      return absl::InvalidArgumentError("Bad position.");
    }
    if (position != 0 && !info_.supports_truncate) {
      return absl::FailedPreconditionError("Cannot truncate.");
    }
    tokens_.resize(position);
    return absl::OkStatus();
  }

  absl::Status Warmup() override {
    calls_.push_back("Warmup()");
    return absl::OkStatus();
  }

  bool IsEndOfTurn(int token) const override { return false; }

  const std::vector<int>& tokens() const { return tokens_; }
  // The calls since the previous `TakeCalls`.
  std::vector<std::string> TakeCalls() { return std::exchange(calls_, {}); }
  void FailNextAppend() { fail_next_append_ = true; }
  void FailNextTruncate() { fail_next_truncate_ = true; }
  void SetMaxDeviceTopK(int k) { max_device_top_k_ = k; }

 private:
  tensor_api::DecoderInfo info_;
  std::vector<int> tokens_;
  std::vector<std::string> calls_;
  bool fail_next_append_ = false;
  bool fail_next_truncate_ = false;
  int max_device_top_k_ = 0;
};

absl::StatusOr<LlmExecutorSettings> TestSettings(int max_num_tokens) {
  ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
                        ModelAssets::Create("unused_model_dir"));
  ABSL_ASSIGN_OR_RETURN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  settings.SetMaxNumTokens(max_num_tokens);
  return settings;
}

struct TestExecutor {
  std::unique_ptr<TensorApiLlmExecutor> executor;
  FakeDecoder* decoder;
};

absl::StatusOr<TestExecutor> CreateTestExecutor(bool supports_truncate,
                                                int max_seq_len = 32) {
  auto decoder = std::make_unique<FakeDecoder>(max_seq_len, supports_truncate);
  FakeDecoder* decoder_ptr = decoder.get();
  ABSL_ASSIGN_OR_RETURN(LlmExecutorSettings settings,
                        TestSettings(max_seq_len));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<TensorApiLlmExecutor> executor,
      TensorApiLlmExecutor::Create(std::move(settings), std::move(decoder)));
  return TestExecutor{std::move(executor), decoder_ptr};
}

ExecutorInputs TextInputs(const std::vector<int>& token_ids) {
  auto buffer = CopyToTensorBuffer<int>(
      token_ids, {1, static_cast<int>(token_ids.size())});
  return ExecutorInputs(ExecutorTextData(std::move(*buffer)), std::nullopt,
                        std::nullopt);
}

absl::Status Prefill(LlmExecutor& executor, const std::vector<int>& tokens) {
  return executor.Prefill(TextInputs(tokens));
}

// The logits of a decode step with `token` as the input, if any.
absl::StatusOr<std::vector<float>> DecodeLogits(LlmExecutor& executor,
                                                std::optional<int> token) {
  ABSL_ASSIGN_OR_RETURN(
      ::litert::TensorBuffer logits,
      executor.DecodeLogits(token.has_value() ? TextInputs({*token})
                                              : ExecutorInputs()));
  LITERT_ASSIGN_OR_RETURN(std::vector<float> values,
                          CopyFromTensorBuffer<float>(logits));
  return values;
}

std::vector<int> ProcessedTokensOf(const LlmExecutor& executor) {
  absl::StatusOr<const ProcessedTokens*> tokens = executor.GetProcessedTokens();
  ABSL_CHECK_OK(tokens);
  return (*tokens)->GetCopyOfTokens()[0];
}

int StepOf(const LlmExecutor& executor) {
  absl::StatusOr<int> step = executor.GetCurrentStep();
  ABSL_CHECK_OK(step);
  return *step;
}

TEST(TensorApiLlmExecutorTest, FirstDecodeReturnsTheLogitsCachedByPrefill) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;

  ASSERT_OK(Prefill(executor, {1, 2, 3}));
  EXPECT_EQ(StepOf(executor), 3);
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3));
  EXPECT_THAT(test.decoder->TakeCalls(), ElementsAre("Append(1,2,3)"));

  // The input is the last prompt token, as LiteRT-LM passes it.
  EXPECT_THAT(DecodeLogits(executor, 3), IsOkAndHolds(LogitsOf({1, 2, 3})));
  EXPECT_THAT(test.decoder->TakeCalls(), IsEmpty());
  // The step also counts the token sampled from these logits.
  EXPECT_EQ(StepOf(executor), 4);
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3));

  EXPECT_THAT(DecodeLogits(executor, 7), IsOkAndHolds(LogitsOf({1, 2, 3, 7})));
  EXPECT_THAT(test.decoder->TakeCalls(), ElementsAre("Append(7)"));
  EXPECT_EQ(StepOf(executor), 5);
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3, 7));
}

TEST(TensorApiLlmExecutorTest, FollowsTheExternalSamplingProtocolAcrossTurns) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3}));
  ASSERT_OK(DecodeLogits(executor, 3).status());
  ASSERT_OK(DecodeLogits(executor, 7).status());

  // At the end of a turn, LiteRT-LM prefills the last sampled token at the
  // step that the decode counted for it.
  ASSERT_OK(executor.SetCurrentStep(StepOf(executor) - 1));
  ASSERT_OK(Prefill(executor, {9}));
  EXPECT_EQ(StepOf(executor), 5);
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3, 7, 9));

  // The next turn appends without rewinding.
  ASSERT_OK(Prefill(executor, {4, 5}));
  EXPECT_THAT(DecodeLogits(executor, 5),
              IsOkAndHolds(LogitsOf({1, 2, 3, 7, 9, 4, 5})));
  EXPECT_THAT(
      test.decoder->TakeCalls(),
      ElementsAre("Append(1,2,3)", "Append(7)", "Append(9)", "Append(4,5)"));
}

TEST(TensorApiLlmExecutorTest, RewindReprefillsWhenTheDecoderCannotTruncate) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3, 4}));
  test.decoder->TakeCalls();

  ASSERT_OK(executor.SetCurrentStep(2));
  EXPECT_EQ(StepOf(executor), 2);
  // The tokens past the step are dropped when the context runs.
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3, 4));
  EXPECT_THAT(test.decoder->TakeCalls(), IsEmpty());

  ASSERT_OK(Prefill(executor, {8}));
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 8));
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre("Truncate(0)", "Append(1,2,8)"));
  EXPECT_THAT(DecodeLogits(executor, 8), IsOkAndHolds(LogitsOf({1, 2, 8})));
}

TEST(TensorApiLlmExecutorTest, RewindTruncatesWhenTheDecoderCan) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3, 4}));
  test.decoder->TakeCalls();

  ASSERT_OK(executor.SetCurrentStep(2));
  ASSERT_OK(Prefill(executor, {8}));
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre("Truncate(2)", "Append(8)"));
  EXPECT_THAT(test.decoder->tokens(), ElementsAre(1, 2, 8));
}

TEST(TensorApiLlmExecutorTest, ChecksTheNewStep) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3}));

  EXPECT_THAT(executor.SetCurrentStep(-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(executor.SetCurrentStep(4),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // A step can move back and forth over the processed tokens until the
  // context runs, which keeps the cached logits.
  ASSERT_OK(executor.SetCurrentStep(1));
  ASSERT_OK(executor.SetCurrentStep(3));
  test.decoder->TakeCalls();
  EXPECT_THAT(DecodeLogits(executor, 3), IsOkAndHolds(LogitsOf({1, 2, 3})));
  EXPECT_THAT(test.decoder->TakeCalls(), IsEmpty());
  // The current step is always valid, even when it counts a sampled token.
  EXPECT_OK(executor.SetCurrentStep(4));
}

TEST(TensorApiLlmExecutorTest, DecodeInputReplacesTheLastPrefillToken) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3}));
  test.decoder->TakeCalls();

  EXPECT_THAT(DecodeLogits(executor, 5), IsOkAndHolds(LogitsOf({1, 2, 5})));
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 5));
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre("Truncate(0)", "Append(1,2,5)"));
  EXPECT_EQ(StepOf(executor), 4);
}

TEST(TensorApiLlmExecutorTest, RecomputesTheLastLogitsAfterARewind) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3, 4}));
  ASSERT_OK(executor.SetCurrentStep(3));
  test.decoder->TakeCalls();

  // The cached logits are of [1, 2, 3, 4]; those of [1, 2, 3] are recomputed.
  EXPECT_THAT(DecodeLogits(executor, std::nullopt),
              IsOkAndHolds(LogitsOf({1, 2, 3})));
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre("Truncate(2)", "Append(3)"));
  EXPECT_EQ(StepOf(executor), 4);
}

TEST(TensorApiLlmExecutorTest, DecodeNeedsAnInputOrCachedLogits) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  EXPECT_THAT(DecodeLogits(executor, std::nullopt),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  ASSERT_OK(Prefill(executor, {1, 2}));
  ASSERT_OK(DecodeLogits(executor, std::nullopt).status());
  // Now the input must carry the sampled token.
  EXPECT_THAT(DecodeLogits(executor, std::nullopt),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(TensorApiLlmExecutorTest, RunsEachContextFromItsTokens) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> first_context,
                       executor.CloneContext());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmContext> second_context,
      executor.CreateNewContext(std::nullopt, RuntimeConfig()));
  ASSERT_OK(executor.RestoreContext(std::move(second_context)));
  EXPECT_EQ(StepOf(executor), 0);
  ASSERT_OK(Prefill(executor, {1, 5}));
  EXPECT_THAT(DecodeLogits(executor, 5), IsOkAndHolds(LogitsOf({1, 5})));
  test.decoder->TakeCalls();

  ASSERT_OK(executor.RestoreContext(std::move(first_context)));
  EXPECT_EQ(StepOf(executor), 3);
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3));
  // The first decode step uses the logits cached in the context.
  EXPECT_THAT(DecodeLogits(executor, 3), IsOkAndHolds(LogitsOf({1, 2, 3})));
  EXPECT_THAT(test.decoder->TakeCalls(), IsEmpty());
  // The next one rebuilds the decoder state from the shared prefix.
  EXPECT_THAT(DecodeLogits(executor, 4), IsOkAndHolds(LogitsOf({1, 2, 3, 4})));
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre("Truncate(1)", "Append(2,3,4)"));
}

TEST(TensorApiLlmExecutorTest, RestoresSavedProcessedContexts) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ProcessedContext> saved,
                       executor.SaveContext());
  ASSERT_OK(Prefill(executor, {3}));

  // As SessionAdvanced::RestoreContext does.
  ASSERT_OK(executor.SetCurrentStep(2));
  ASSERT_OK(executor.RestoreContext(std::move(saved)));
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2));
  EXPECT_THAT(DecodeLogits(executor, 2), IsOkAndHolds(LogitsOf({1, 2})));
  EXPECT_THAT(DecodeLogits(executor, 6), IsOkAndHolds(LogitsOf({1, 2, 6})));
}

TEST(TensorApiLlmExecutorTest, ResetStartsAnEmptyContext) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2}));
  test.decoder->TakeCalls();

  ASSERT_OK(executor.Reset());
  EXPECT_EQ(StepOf(executor), 0);
  EXPECT_THAT(ProcessedTokensOf(executor), IsEmpty());
  // `Reset()` eagerly clears the decoder's KV/conv/recurrent state before any
  // subsequent step runs.
  EXPECT_THAT(test.decoder->TakeCalls(), ElementsAre("Truncate(0)"));
  EXPECT_THAT(test.decoder->tokens(), IsEmpty());

  ASSERT_OK(Prefill(executor, {4}));
  EXPECT_THAT(test.decoder->TakeCalls(), ElementsAre("Append(4)"));

  // If `Truncate(0)` fails during `Reset()`, the error propagates and the next
  // `Prefill` retries `Truncate(0)` before appending.
  test.decoder->FailNextTruncate();
  EXPECT_THAT(executor.Reset(), StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(test.decoder->TakeCalls(), ElementsAre("Truncate(0)"));
  ASSERT_OK(Prefill(executor, {5}));
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre("Truncate(0)", "Append(5)"));
}

TEST(TensorApiLlmExecutorTest, PrefillAppliesStartStepFromPrefillParams) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3, 4}));
  // Rewind `current_step` below `processed_tokens` as `ResourceManager` sees
  // before prefix deduplication, then pass the deduplicated start step via
  // `ExecutorPrefillParams` without calling `SetCurrentStep(3)` separately.
  ASSERT_OK(executor.SetCurrentStep(1));
  test.decoder->TakeCalls();

  ExecutorPrefillParams params;
  params.SetCurrentStep(3);
  ASSERT_OK(executor.Prefill(TextInputs({8}), params));
  EXPECT_EQ(StepOf(executor), 4);
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3, 8));
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre("Truncate(3)", "Append(8)"));

  ExecutorPrefillParams out_of_range_params;
  out_of_range_params.SetCurrentStep(99);
  EXPECT_THAT(executor.Prefill(TextInputs({9}), out_of_range_params),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TensorApiLlmExecutorTest,
     DecodeWritesCallerLogitsBufferAndValidatesLayout) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3}));

  // Wrong element type (`Int32`) and undersized `Float32` output buffers fail
  // before committing the decode step.
  auto int_logits = CreateTensorBuffer<int>({1, 1, kVocabSize});
  ASSERT_TRUE(int_logits.HasValue());
  EXPECT_THAT(executor.Decode(TextInputs({3}), *int_logits),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(StepOf(executor), 3);

  auto small_logits = CreateTensorBuffer<float>({1, 1, kVocabSize - 1});
  ASSERT_TRUE(small_logits.HasValue());
  EXPECT_THAT(executor.Decode(TextInputs({3}), *small_logits),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(StepOf(executor), 3);

  // Negative sentinel token ID is treated as omitted (`std::nullopt`) and
  // consumes the cached post-`Prefill` logits into a caller-supplied buffer.
  auto caller_logits = CreateTensorBuffer<float>({1, 1, kVocabSize});
  ASSERT_TRUE(caller_logits.HasValue());
  ASSERT_OK(executor.Decode(TextInputs({-1}), *caller_logits));
  auto read_back = CopyFromTensorBuffer<float>(*caller_logits);
  ASSERT_TRUE(read_back.HasValue());
  EXPECT_EQ(*read_back, LogitsOf({1, 2, 3}));
  EXPECT_EQ(StepOf(executor), 4);
}

TEST(TensorApiLlmExecutorTest, RejectsTokensBeyondTheCapacity) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test,
                       CreateTestExecutor(false, /*max_seq_len=*/8));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3, 4, 5, 6}));
  test.decoder->TakeCalls();

  EXPECT_THAT(Prefill(executor, {7, 8, 9}),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_THAT(test.decoder->TakeCalls(), IsEmpty());
  EXPECT_EQ(StepOf(executor), 6);
  EXPECT_THAT(DecodeLogits(executor, 6),
              IsOkAndHolds(LogitsOf({1, 2, 3, 4, 5, 6})));
}

TEST(TensorApiLlmExecutorTest, RebuildsTheDecoderStateAfterAFailure) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2}));
  test.decoder->FailNextAppend();
  EXPECT_THAT(Prefill(executor, {3, 4}), StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2));
  test.decoder->TakeCalls();

  ASSERT_OK(Prefill(executor, {5}));
  EXPECT_THAT(test.decoder->TakeCalls(), ElementsAre("Append(1,2,5)"));
  EXPECT_THAT(test.decoder->tokens(), ElementsAre(1, 2, 5));
}

TEST(TensorApiLlmExecutorTest, FailedDecodeStepsLeaveTheContextUnchanged) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3}));

  // Replacing the last prompt token fails.
  test.decoder->FailNextAppend();
  EXPECT_THAT(DecodeLogits(executor, 5), StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3));
  EXPECT_EQ(StepOf(executor), 3);
  EXPECT_THAT(DecodeLogits(executor, 3), IsOkAndHolds(LogitsOf({1, 2, 3})));

  // Running the sampled token fails, and the retry rebuilds the state.
  test.decoder->FailNextAppend();
  EXPECT_THAT(DecodeLogits(executor, 7), StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3));
  EXPECT_EQ(StepOf(executor), 4);
  EXPECT_THAT(DecodeLogits(executor, 7), IsOkAndHolds(LogitsOf({1, 2, 3, 7})));
  EXPECT_THAT(test.decoder->tokens(), ElementsAre(1, 2, 3, 7));

  // Internal `Decode` failing while running the previous sampled token also
  // leaves `processed_tokens` and `current_step` intact for retry.
  ASSERT_OK(Prefill(executor, {8}));
  ASSERT_OK_AND_ASSIGN(const std::vector<std::vector<int>> first_decode,
                       executor.Decode());
  const int sampled = first_decode[0][0];
  EXPECT_EQ(sampled, GreedyTokenOf({1, 2, 3, 7, 8}));
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3, 7, 8, sampled));
  test.decoder->FailNextAppend();
  EXPECT_THAT(executor.Decode(), StatusIs(absl::StatusCode::kInternal));
  EXPECT_EQ(StepOf(executor), 6);
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3, 7, 8, sampled));
  ASSERT_OK_AND_ASSIGN(const std::vector<std::vector<int>> retry_tokens,
                       executor.Decode());
  EXPECT_EQ(retry_tokens[0][0], GreedyTokenOf({1, 2, 3, 7, 8, sampled}));
}

TEST(TensorApiLlmExecutorTest, RejectsUnsupportedInputs) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  EXPECT_THAT(Prefill(executor, {1, kVocabSize}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  auto batch = CopyToTensorBuffer<int>({1, 2, 3, 4}, {2, 2});
  EXPECT_THAT(
      executor.Prefill(ExecutorInputs(ExecutorTextData(std::move(*batch)),
                                      std::nullopt, std::nullopt)),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(executor.Prefill(ExecutorInputs()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ASSERT_OK(Prefill(executor, {1, 2}));
  auto two_tokens = CopyToTensorBuffer<int>({2, 3}, {1, 2});
  EXPECT_THAT(executor.DecodeLogits(
                  ExecutorInputs(ExecutorTextData(std::move(*two_tokens)),
                                 std::nullopt, std::nullopt)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(executor.CreateNewContext(/*lora_id=*/1, RuntimeConfig()),
              StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(
      executor.CreateNewContext(std::nullopt, RuntimeConfig{.output_heads = 2}),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TensorApiLlmExecutorTest,
     DecodeLogitsWithoutPrefillAcceptsInputTokenAndRejectsMissingToken) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  EXPECT_THAT(DecodeLogits(executor, std::nullopt),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(DecodeLogits(executor, 5), IsOkAndHolds(LogitsOf({5})));
  EXPECT_EQ(StepOf(executor), 2);
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(5));
  EXPECT_THAT(test.decoder->TakeCalls(), ElementsAre("Append(5)"));
}

// The token of an internally sampled decode step.
absl::StatusOr<int> DecodeToken(LlmExecutor& executor,
                                const ExecutorDecodeParams& params = {}) {
  ABSL_ASSIGN_OR_RETURN(const std::vector<std::vector<int>> tokens,
                        executor.Decode(params));
  if (tokens.size() != 1 || tokens[0].size() != 1) {
    return absl::InternalError("Expected one token.");
  }
  return tokens[0][0];
}

// Restores a new context with `sampler_params`, as a session does.
absl::Status UseSamplerParams(LlmExecutor& executor,
                              const proto::SamplerParameters& sampler_params) {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<LlmContext> context,
      executor.CreateNewContext(
          std::nullopt, RuntimeConfig{.sampler_params = sampler_params}));
  return executor.RestoreContext(std::move(context));
}

TEST(TensorApiLlmExecutorTest, DecodePicksTheGreedyTokensOnTheDecoder) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3}));
  test.decoder->TakeCalls();

  // The first token comes from the logits that `Prefill` cached and is
  // appended directly to `processed_tokens` without a pending input token.
  const int first = GreedyTokenOf({1, 2, 3});
  EXPECT_THAT(DecodeToken(executor), IsOkAndHolds(first));
  EXPECT_THAT(test.decoder->TakeCalls(), IsEmpty());
  EXPECT_EQ(StepOf(executor), 4);
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3, first));
  ASSERT_OK_AND_ASSIGN(const ProcessedTokens* processed_tokens,
                       executor.GetProcessedTokens());
  EXPECT_THAT(processed_tokens->GetNextUnprocessedToken().token, IsEmpty());
  EXPECT_THAT(processed_tokens->GetTokensUnsafe(), ElementsAre(1, 2, 3, first));

  // The next step runs it and picks the next token on the decoder.
  const int second = GreedyTokenOf({1, 2, 3, first});
  EXPECT_THAT(DecodeToken(executor), IsOkAndHolds(second));
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre(absl::StrCat("AppendNextToken(", first, ")")));
  EXPECT_EQ(StepOf(executor), 5);
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3, first, second));
  EXPECT_THAT(processed_tokens->GetNextUnprocessedToken().token, IsEmpty());
  EXPECT_THAT(processed_tokens->GetTokensUnsafe(),
              ElementsAre(1, 2, 3, first, second));

  // `DecodeLogits` with empty `ExecutorInputs` also runs the last decoded
  // token when interleaved after `Decode()`.
  EXPECT_THAT(DecodeLogits(executor, std::nullopt),
              IsOkAndHolds(LogitsOf({1, 2, 3, first, second})));
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre(absl::StrCat("Append(", second, ")")));
  EXPECT_EQ(StepOf(executor), 6);
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3, first, second));
}

TEST(TensorApiLlmExecutorTest,
     PrefillPicksGreedyTokenOnDecoderAndLazilyRecomputesLogits) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
  LlmExecutor& executor = *test.executor;
  proto::SamplerParameters greedy_params;
  greedy_params.set_type(proto::SamplerParameters::GREEDY);
  ASSERT_OK(UseSamplerParams(executor, greedy_params));

  // When a context has greedy sampler parameters (as `Engine` /
  // `ResourceManager` configures), `Prefill` computes the greedy argmax token
  // directly on the decoder via `AppendNextToken` without downloading full
  // vocabulary logits.
  ASSERT_OK(Prefill(executor, {1, 2, 3}));
  EXPECT_THAT(test.decoder->TakeCalls(), ElementsAre("AppendNextToken(1,2,3)"));

  const int first = GreedyTokenOf({1, 2, 3});
  EXPECT_THAT(DecodeToken(executor), IsOkAndHolds(first));
  EXPECT_THAT(test.decoder->TakeCalls(), IsEmpty());

  const int second = GreedyTokenOf({1, 2, 3, first});
  EXPECT_THAT(DecodeToken(executor), IsOkAndHolds(second));
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre(absl::StrCat("AppendNextToken(", first, ")")));

  // If a caller subsequently requests full logits (or constrained decoding)
  // immediately after a greedy `Prefill`, `RunDecodeStep` lazily recomputes
  // the last prompt token's logits via `Append`.
  ASSERT_OK(Prefill(executor, {9}));
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre(absl::StrCat("AppendNextToken(", second, ",9)")));
  EXPECT_THAT(DecodeLogits(executor, 9),
              IsOkAndHolds(LogitsOf({1, 2, 3, first, second, 9})));
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre("Truncate(5)", "Append(9)"));
}

TEST(TensorApiLlmExecutorTest, PrefillRunsTheLastSampledTokenFirst) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(const int first, DecodeToken(executor));
  ASSERT_OK_AND_ASSIGN(const int second, DecodeToken(executor));
  test.decoder->TakeCalls();

  // The next turn follows the reply, including its last token.
  ASSERT_OK(Prefill(executor, {9}));
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre(absl::StrCat("Append(", second, ",9)")));
  EXPECT_THAT(ProcessedTokensOf(executor),
              ElementsAre(1, 2, 3, first, second, 9));
  EXPECT_EQ(StepOf(executor), 6);
  EXPECT_THAT(DecodeToken(executor),
              IsOkAndHolds(GreedyTokenOf({1, 2, 3, first, second, 9})));
}

TEST(TensorApiLlmExecutorTest, RewindsDropTheLastSampledToken) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3}));
  ASSERT_OK(DecodeToken(executor).status());

  ASSERT_OK(executor.SetCurrentStep(3));
  ASSERT_OK(Prefill(executor, {8}));
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3, 8));
}

TEST(TensorApiLlmExecutorTest, ContextsKeepTheirLastSampledTokens) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2, 3}));
  ASSERT_OK_AND_ASSIGN(const int first, DecodeToken(executor));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> first_context,
                       executor.CloneContext());

  ASSERT_OK(UseSamplerParams(executor, proto::SamplerParameters()));
  ASSERT_OK(Prefill(executor, {1, 5}));
  ASSERT_OK(DecodeToken(executor).status());
  ASSERT_OK(DecodeToken(executor).status());

  ASSERT_OK(executor.RestoreContext(std::move(first_context)));
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3, first));
  const int second = GreedyTokenOf({1, 2, 3, first});
  EXPECT_THAT(DecodeToken(executor), IsOkAndHolds(second));
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3, first, second));
}

TEST(TensorApiLlmExecutorTest, DecodeSamplesOtherParametersFromTheLogits) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  proto::SamplerParameters sampler_params;
  sampler_params.set_type(proto::SamplerParameters::TOP_K);
  sampler_params.set_k(3);
  sampler_params.set_temperature(1.0f);
  sampler_params.set_seed(7);
  ASSERT_OK(UseSamplerParams(executor, sampler_params));
  ASSERT_OK(Prefill(executor, {1, 2, 3}));
  test.decoder->TakeCalls();

  RandomState random_state = RandomState::FromSeed(7);
  ExecutorDecodeParams params;
  params.SetRandomState(&random_state);
  ASSERT_OK_AND_ASSIGN(const int first, DecodeToken(executor, params));
  EXPECT_THAT(TopTokensOf({1, 2, 3}, 3), Contains(first));
  ASSERT_OK_AND_ASSIGN(const int second, DecodeToken(executor, params));
  EXPECT_THAT(TopTokensOf({1, 2, 3, first}, 3), Contains(second));
  // The logits come to the host for the CPU sampler.
  EXPECT_THAT(test.decoder->TakeCalls(),
              ElementsAre(absl::StrCat("Append(", first, ")")));
  // The uniforms come from the session's random state.
  EXPECT_NE(random_state.sampling, RandomState::FromSeed(7).sampling);
}

TEST(TensorApiLlmExecutorTest, SampledDecodeNeedsTheSessionRandomState) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  proto::SamplerParameters sampler_params;
  sampler_params.set_type(proto::SamplerParameters::TOP_K);
  sampler_params.set_k(3);
  sampler_params.set_temperature(1.0f);
  ASSERT_OK(UseSamplerParams(executor, sampler_params));
  ASSERT_OK(Prefill(executor, {1, 2, 3}));
  ASSERT_OK(executor.SetCurrentStep(2));
  test.decoder->TakeCalls();

  EXPECT_THAT(DecodeToken(executor),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  // Fails before `PlanDecodeStep` / `RunDecodeStep` roll back tokens or run
  // the decoder.
  EXPECT_EQ(StepOf(executor), 2);
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, 3));
  EXPECT_THAT(test.decoder->TakeCalls(), IsEmpty());
}

TEST(TensorApiLlmExecutorTest, ContextSwitchKeepsEachSessionsRandomStream) {
  auto make_top_k_params = [](int seed) {
    proto::SamplerParameters params;
    params.set_type(proto::SamplerParameters::TOP_K);
    params.set_k(kVocabSize);
    params.set_temperature(10.0f);
    params.set_seed(seed);
    return params;
  };

  // Decode params that lend `random_state`, as a session's tasks do.
  auto params_with = [](RandomState& random_state) {
    ExecutorDecodeParams params;
    params.SetRandomState(&random_state);
    return params;
  };

  // Run an uninterrupted reference sequence with seed = 7.
  std::vector<int> expected_tokens;
  {
    ASSERT_OK_AND_ASSIGN(TestExecutor ref, CreateTestExecutor(true));
    LlmExecutor& ref_executor = *ref.executor;
    ASSERT_OK(UseSamplerParams(ref_executor, make_top_k_params(7)));
    ASSERT_OK(Prefill(ref_executor, {1, 2}));
    RandomState random_state = RandomState::FromSeed(7);
    for (int i = 0; i < 6; ++i) {
      ASSERT_OK_AND_ASSIGN(
          const int token,
          DecodeToken(ref_executor, params_with(random_state)));
      expected_tokens.push_back(token);
    }
  }

  // Interleave session A (seed = 7) with session B (seed = 42) and verify
  // session A produces the exact same token sequence as the uninterrupted run.
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(UseSamplerParams(executor, make_top_k_params(7)));
  ASSERT_OK(Prefill(executor, {1, 2}));
  RandomState random_state_a = RandomState::FromSeed(7);
  std::vector<int> actual_tokens;
  for (int i = 0; i < 3; ++i) {
    ASSERT_OK_AND_ASSIGN(const int token,
                         DecodeToken(executor, params_with(random_state_a)));
    actual_tokens.push_back(token);
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> context_a,
                       executor.CloneContext());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> cloned_context,
                       executor.CloneContext());
  RandomState cloned_random_state = random_state_a;
  std::vector<int> cloned_tokens = actual_tokens;

  // Switch to session B with a different seed (42).
  RuntimeConfig config_b;
  config_b.sampler_params = make_top_k_params(42);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmContext> context_b,
      executor.CreateNewContext(/*lora_id=*/std::nullopt, config_b));
  ASSERT_OK(executor.RestoreContext(std::move(context_b)));
  ASSERT_OK(Prefill(executor, {3, 4}));
  RandomState random_state_b = RandomState::FromSeed(42);
  ASSERT_OK(DecodeToken(executor, params_with(random_state_b)).status());
  ASSERT_OK(DecodeToken(executor, params_with(random_state_b)).status());

  // Switch back to session A and continue decoding: the executor keeps no
  // random state, so session B's draws don't affect session A's stream.
  ASSERT_OK(executor.RestoreContext(std::move(context_a)));
  for (int i = 0; i < 3; ++i) {
    ASSERT_OK_AND_ASSIGN(const int token,
                         DecodeToken(executor, params_with(random_state_a)));
    actual_tokens.push_back(token);
  }
  EXPECT_EQ(actual_tokens, expected_tokens);

  // Continuing from the clone taken at step 3 with its copy of the random state
  // also reproduces the reference sequence independently of session A.
  ASSERT_OK(executor.RestoreContext(std::move(cloned_context)));
  for (int i = 0; i < 3; ++i) {
    ASSERT_OK_AND_ASSIGN(
        const int token,
        DecodeToken(executor, params_with(cloned_random_state)));
    cloned_tokens.push_back(token);
  }
  EXPECT_EQ(cloned_tokens, expected_tokens);
}

// Device Top-K sampling validates the sampler parameters like the CPU
// samplers: a NaN temperature is rejected instead of sampling NaN scores.
TEST(TensorApiLlmExecutorTest, DeviceTopKRejectsNonFiniteTemperature) {
  proto::SamplerParameters sampler_params;
  sampler_params.set_type(proto::SamplerParameters::TOP_P);
  sampler_params.set_k(4);
  sampler_params.set_p(0.9f);
  sampler_params.set_temperature(std::numeric_limits<float>::quiet_NaN());
  sampler_params.set_seed(17);
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  test.decoder->SetMaxDeviceTopK(8);
  ASSERT_OK(UseSamplerParams(*test.executor, sampler_params));
  ASSERT_OK(Prefill(*test.executor, {1, 2, 3}));
  RandomState rng = RandomState::FromSeed(17);
  ExecutorDecodeParams params;
  params.SetRandomState(&rng);
  EXPECT_THAT(DecodeToken(*test.executor, params),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TensorApiLlmExecutorTest, DeviceTopKMatchesFullLogitsSampling) {
  proto::SamplerParameters sampler_params;
  sampler_params.set_type(proto::SamplerParameters::TOP_P);
  sampler_params.set_k(4);
  sampler_params.set_p(0.9f);
  sampler_params.set_temperature(0.8f);
  sampler_params.set_seed(17);

  // Reference run using full logits (`MaxDeviceTopK() == 0`).
  ASSERT_OK_AND_ASSIGN(TestExecutor ref_test, CreateTestExecutor(false));
  ASSERT_OK(UseSamplerParams(*ref_test.executor, sampler_params));
  ASSERT_OK(Prefill(*ref_test.executor, {1, 2, 3}));
  RandomState ref_rng = RandomState::FromSeed(17);
  std::vector<int> ref_tokens;
  for (int i = 0; i < 6; ++i) {
    ExecutorDecodeParams params;
    params.SetRandomState(&ref_rng);
    ASSERT_OK_AND_ASSIGN(const int tok,
                         DecodeToken(*ref_test.executor, params));
    ref_tokens.push_back(tok);
  }

  // Device Top-K run (`MaxDeviceTopK() == 8 >= k`).
  ASSERT_OK_AND_ASSIGN(TestExecutor topk_test, CreateTestExecutor(false));
  topk_test.decoder->SetMaxDeviceTopK(8);
  ASSERT_OK(UseSamplerParams(*topk_test.executor, sampler_params));
  ASSERT_OK(Prefill(*topk_test.executor, {1, 2, 3}));
  EXPECT_THAT(topk_test.decoder->TakeCalls(),
              ElementsAre("AppendTopK(1,2,3;k=4)"));

  RandomState topk_rng = RandomState::FromSeed(17);
  std::vector<int> topk_tokens;
  for (int i = 0; i < 6; ++i) {
    ExecutorDecodeParams params;
    params.SetRandomState(&topk_rng);
    ASSERT_OK_AND_ASSIGN(const int tok,
                         DecodeToken(*topk_test.executor, params));
    topk_tokens.push_back(tok);
  }
  EXPECT_EQ(topk_tokens, ref_tokens);
  EXPECT_THAT(topk_test.decoder->TakeCalls(),
              AllOf(SizeIs(5), Each(StartsWith("AppendTopK("))));

  // When k > MaxDeviceTopK(), fall back cleanly to full-logits `Append`.
  proto::SamplerParameters large_k = sampler_params;
  large_k.set_k(12);
  ASSERT_OK(UseSamplerParams(*topk_test.executor, large_k));
  ASSERT_OK(Prefill(*topk_test.executor, {4, 5}));
  EXPECT_THAT(topk_test.decoder->TakeCalls(),
              ElementsAre("Truncate(0)", "Append(4,5)"));

  // Constrained decoding forces full-logits fallback even when k <=
  // MaxDeviceTopK.
  ASSERT_OK(UseSamplerParams(*topk_test.executor, sampler_params));
  const int forced = TopTokensOf({6, 7}, kVocabSize).back();
  FakeConstraint constraint({forced}, kVocabSize);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConstrainedDecoder> constrained_decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));
  ASSERT_OK(Prefill(*topk_test.executor, {6, 7}));
  topk_test.decoder->TakeCalls();
  ExecutorDecodeParams constrained_params;
  constrained_params.SetRandomState(&topk_rng);
  constrained_params.SetConstrainedDecoder(constrained_decoder.get());
  EXPECT_THAT(DecodeToken(*topk_test.executor, constrained_params),
              IsOkAndHolds(forced));
  EXPECT_THAT(topk_test.decoder->TakeCalls(), Contains("Append(6,7)"));
}

TEST(TensorApiLlmExecutorTest,
     DeviceTopKCacheTransitionsAndFailureRecoveryWork) {
  auto make_top_k_params = [](int k) {
    proto::SamplerParameters params;
    params.set_type(proto::SamplerParameters::TOP_P);
    params.set_k(k);
    params.set_p(0.9f);
    params.set_temperature(0.8f);
    params.set_seed(17);
    return params;
  };

  auto switch_sampler_keeping_context =
      [](LlmExecutor& executor,
         const proto::SamplerParameters& new_params) -> absl::Status {
    const int step = StepOf(executor);
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ProcessedContext> saved,
                          executor.SaveContext());
    ABSL_RETURN_IF_ERROR(UseSamplerParams(executor, new_params));
    ABSL_RETURN_IF_ERROR(executor.RestoreContext(std::move(saved)));
    return executor.SetCurrentStep(step);
  };

  // 1. Greedy `Decode()` consumes `cached_top_k` without re-running the
  //    decoder when a context prefilled with device Top-K switches to greedy.
  {
    ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
    LlmExecutor& executor = *test.executor;
    test.decoder->SetMaxDeviceTopK(8);
    ASSERT_OK(UseSamplerParams(executor, make_top_k_params(4)));
    ASSERT_OK(Prefill(executor, {1, 2, 3}));
    EXPECT_THAT(test.decoder->TakeCalls(),
                ElementsAre("AppendTopK(1,2,3;k=4)"));

    ASSERT_OK(
        switch_sampler_keeping_context(executor, proto::SamplerParameters()));
    EXPECT_THAT(DecodeToken(executor), IsOkAndHolds(GreedyTokenOf({1, 2, 3})));
    EXPECT_THAT(test.decoder->TakeCalls(), IsEmpty());
  }

  // 2. Device Top-K `Decode()` extracts from `cached_logits` without re-running
  //    the decoder when full logits were cached by `Prefill`.
  {
    ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
    LlmExecutor& executor = *test.executor;
    test.decoder->SetMaxDeviceTopK(8);
    // Default runtime config has no sampler_params, so `Prefill` caches full
    // logits via `Append`.
    ASSERT_OK(Prefill(executor, {1, 2, 3}));
    EXPECT_THAT(test.decoder->TakeCalls(), ElementsAre("Append(1,2,3)"));

    ASSERT_OK(switch_sampler_keeping_context(executor, make_top_k_params(4)));
    RandomState rng = RandomState::FromSeed(17);
    ExecutorDecodeParams params;
    params.SetRandomState(&rng);
    ASSERT_OK_AND_ASSIGN(const int tok, DecodeToken(executor, params));
    EXPECT_THAT(TopTokensOf({1, 2, 3}, 4), Contains(tok));
    EXPECT_THAT(test.decoder->TakeCalls(), IsEmpty());
  }

  // 3. Device Top-K `Decode()` recomputes via `AppendTopKToDecoder` when
  //    `cached_top_k` has fewer than `k` elements or was invalidated by rewind.
  {
    ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
    LlmExecutor& executor = *test.executor;
    test.decoder->SetMaxDeviceTopK(8);
    ASSERT_OK(UseSamplerParams(executor, make_top_k_params(2)));
    ASSERT_OK(Prefill(executor, {1, 2, 3}));
    EXPECT_THAT(test.decoder->TakeCalls(),
                ElementsAre("AppendTopK(1,2,3;k=2)"));

    // Increase `k` from 2 to 4 on the saved context: `cached_top_k` has only 2
    // entries (< 4), so `Decode()` must recompute via `AppendTopK(3;k=4)`.
    ASSERT_OK(switch_sampler_keeping_context(executor, make_top_k_params(4)));
    RandomState rng = RandomState::FromSeed(17);
    ExecutorDecodeParams params;
    params.SetRandomState(&rng);
    ASSERT_OK_AND_ASSIGN(const int tok1, DecodeToken(executor, params));
    EXPECT_THAT(TopTokensOf({1, 2, 3}, 4), Contains(tok1));
    EXPECT_THAT(test.decoder->TakeCalls(),
                ElementsAre("Truncate(2)", "AppendTopK(3;k=4)"));

    // Rewind clears `cached_top_k`: `Decode()` recomputes at the rewound step.
    ASSERT_OK(executor.SetCurrentStep(2));
    ASSERT_OK_AND_ASSIGN(const int tok2, DecodeToken(executor, params));
    EXPECT_THAT(TopTokensOf({1, 2}, 4), Contains(tok2));
    EXPECT_THAT(test.decoder->TakeCalls(),
                ElementsAre("Truncate(1)", "AppendTopK(2;k=4)"));
  }

  // 4. `AppendTopKToDecoder()` calls `DiscardDecoderState()` on failure so a
  //    subsequent `Decode()` rebuilds cleanly instead of reusing corrupt state.
  {
    ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(true));
    LlmExecutor& executor = *test.executor;
    test.decoder->SetMaxDeviceTopK(8);
    ASSERT_OK(UseSamplerParams(executor, make_top_k_params(4)));
    ASSERT_OK(Prefill(executor, {1, 2}));
    RandomState rng = RandomState::FromSeed(17);
    ExecutorDecodeParams params;
    params.SetRandomState(&rng);
    ASSERT_OK_AND_ASSIGN(const int first, DecodeToken(executor, params));
    EXPECT_THAT(TopTokensOf({1, 2}, 4), Contains(first));
    test.decoder->TakeCalls();

    test.decoder->FailNextAppend();
    EXPECT_THAT(DecodeToken(executor, params),
                StatusIs(absl::StatusCode::kInternal));
    EXPECT_THAT(test.decoder->TakeCalls(),
                ElementsAre(absl::StrCat("AppendTopK(", first, ";k=4)"),
                            "Truncate(0)"));

    // Next decode rebuilds from scratch (`1, 2, first`) after state discard.
    ASSERT_OK_AND_ASSIGN(const int second, DecodeToken(executor, params));
    EXPECT_THAT(TopTokensOf({1, 2, first}, 4), Contains(second));
    EXPECT_THAT(test.decoder->TakeCalls(),
                ElementsAre(absl::StrCat("AppendTopK(1,2,", first, ";k=4)")));
  }
}

TEST(TensorApiLlmExecutorTest, DecodeFollowsTheConstraint) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  // Tokens that greedy sampling would not pick.
  const int first = TopTokensOf({1, 2}, kVocabSize).back();
  const int second = TopTokensOf({1, 2, first}, kVocabSize).back();
  FakeConstraint constraint({first, second}, kVocabSize);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConstrainedDecoder> constrained_decoder,
                       ConstrainedDecoder::CreateForHost(&constraint));
  ExecutorDecodeParams params;
  params.SetConstrainedDecoder(constrained_decoder.get());

  ASSERT_OK(Prefill(executor, {1, 2}));
  EXPECT_THAT(DecodeToken(executor, params), IsOkAndHolds(first));
  EXPECT_THAT(DecodeToken(executor, params), IsOkAndHolds(second));
  EXPECT_THAT(ProcessedTokensOf(executor), ElementsAre(1, 2, first, second));
}

TEST(TensorApiLlmExecutorTest, DecodeStopsWhenCancelled) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test, CreateTestExecutor(false));
  LlmExecutor& executor = *test.executor;
  ASSERT_OK(Prefill(executor, {1, 2}));
  const std::atomic<bool> cancelled{true};
  ExecutorDecodeParams params;
  params.SetCancelled(&cancelled);
  EXPECT_THAT(executor.Decode(params), StatusIs(absl::StatusCode::kCancelled));
  EXPECT_EQ(StepOf(executor), 2);
}

TEST(TensorApiLlmExecutorTest, ChecksTheSequenceCapacity) {
  ASSERT_OK_AND_ASSIGN(TestExecutor test,
                       CreateTestExecutor(false, /*max_seq_len=*/16));
  ASSERT_OK_AND_ASSIGN(const LlmExecutorSettings initial_settings,
                       test.executor->GetExecutorSettings());
  EXPECT_EQ(initial_settings.GetMaxNumTokens(), 16);
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings, TestSettings(32));
  EXPECT_THAT(test.executor->UpdateExecutorSettings(settings),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TensorApiLlmExecutor::Create(
                  settings, std::make_unique<FakeDecoder>(16, false)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(test.executor->GetVocabSize(), IsOkAndHolds(kVocabSize));
}

// A registered model type whose factory records what it gets and creates.
constexpr absl::string_view kTestModelType = "tensor_api_executor_test_model";

struct LastDecoder {
  std::optional<tensor_api::DecoderOptions> options;
  FakeDecoder* decoder = nullptr;
};

LastDecoder& GetLastDecoder() {
  static absl::NoDestructor<LastDecoder> last_decoder;
  return *last_decoder;
}

absl::StatusOr<std::unique_ptr<tensor_api::TensorApiDecoder>> CreateTestDecoder(
    const tensor_api::DecoderOptions& options) {
  auto decoder = std::make_unique<FakeDecoder>(options.max_seq_len,
                                               /*supports_truncate=*/false);
  GetLastDecoder() = {.options = options, .decoder = decoder.get()};
  return decoder;
}

LITERT_TENSOR_REGISTER_DECODER(kTestModelType, CreateTestDecoder);

// Returns default executor settings for `model_assets` on `backend_name`.
absl::StatusOr<LlmExecutorSettings> GgufSettings(
    const ModelAssets& model_assets, absl::string_view backend_name) {
  ABSL_ASSIGN_OR_RETURN(const Backend backend,
                        GetBackendFromString(backend_name));
  ABSL_ASSIGN_OR_RETURN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(model_assets, backend));
  settings.SetMaxNumTokens(128);
  return settings;
}

// Creates an executor through the backend registry and returns the options
// that its decoder got.
absl::StatusOr<tensor_api::DecoderOptions> CreateAndGetDecoderOptions(
    const LlmExecutorSettings& settings, ModelResources& resources) {
  GetLastDecoder() = {};
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<LlmExecutor> executor,
                        ExecutorBackendRegistry::Instance().Create(
                            settings.GetBackend(), settings, resources));
  if (!GetLastDecoder().options.has_value()) {
    return absl::InternalError("The executor created no decoder.");
  }
  return *GetLastDecoder().options;
}

std::string WriteTestModelGguf(absl::string_view name) {
  const std::string dir = tensor_api_testing::MakeTempDir(name);
  const std::string gguf_bytes = tensor_api_testing::MakeMinimalGgufHeader(
      {{"general.architecture", std::string(kTestModelType)}}, {});
  tensor_api_testing::WriteFile(dir, "model.gguf", gguf_bytes);
  return absl::StrCat(dir, "/model.gguf");
}

std::string WriteTestModelDir(absl::string_view name) {
  const std::string dir = tensor_api_testing::MakeTempDir(name);
  tensor_api_testing::WriteFile(
      dir, "config.json",
      absl::StrCat(R"({"model_type": ")", kTestModelType, R"("})"));
  return dir;
}

TEST(TensorApiLlmExecutorTest, WiresPerQuantizationCachesAndGpuOptions) {
  const std::string gguf_path = WriteTestModelGguf("weight_caches");
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(gguf_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       ModelResourcesRegistry::Instance().Create(model_assets));

  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings cpu_settings,
                       GgufSettings(model_assets, "tensor_api_cpu"));
  ASSERT_OK(
      cpu_settings.SetCustomBackendOption("tensor_api_cpu.weights", "int8"));
  ASSERT_OK_AND_ASSIGN(tensor_api::DecoderOptions options,
                       CreateAndGetDecoderOptions(cpu_settings, *resources));
  EXPECT_THAT(options.weight_cache_path,
              AllOf(StartsWith(gguf_path), EndsWith(".int8.xnwc")));
  EXPECT_THAT(options.weight_cache_model_token,
              AllOf(StartsWith(gguf_path), HasSubstr("|weights=.int8")));
  EXPECT_THAT(options.program_cache_path, IsEmpty());

  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings gpu_settings,
                       GgufSettings(model_assets, "tensor_api_gpu"));
  ASSERT_OK_AND_ASSIGN(options,
                       CreateAndGetDecoderOptions(gpu_settings, *resources));
  EXPECT_THAT(options.weight_cache_path,
              AllOf(StartsWith(gguf_path), EndsWith(".mdwc")));
  EXPECT_THAT(options.program_cache_path, EndsWith(".clcache"));
  EXPECT_TRUE(options.convert_weights_on_gpu);

  AdvancedSettings advanced_settings;
  advanced_settings.convert_weights_on_gpu = false;
  gpu_settings.SetAdvancedSettings(advanced_settings);
  ASSERT_OK_AND_ASSIGN(options,
                       CreateAndGetDecoderOptions(gpu_settings, *resources));
  EXPECT_FALSE(options.convert_weights_on_gpu);
}

TEST(TensorApiLlmExecutorTest, ColdCacheLookupsKeepOtherSchemesCaches) {
  const std::string gguf_path = WriteTestModelGguf("cold_cache_cleanup");
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(gguf_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       ModelResourcesRegistry::Instance().Create(model_assets));
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings,
                       GgufSettings(model_assets, "tensor_api_cpu"));
  ASSERT_OK(settings.SetCustomBackendOption("tensor_api_cpu.weights", "int8"));
  ASSERT_OK_AND_ASSIGN(tensor_api::DecoderOptions options,
                       CreateAndGetDecoderOptions(settings, *resources));
  const std::string int8_cache = options.weight_cache_path;
  ASSERT_THAT(int8_cache, EndsWith(".int8.xnwc"));
  tensor_api_testing::WriteFile(Dirname(int8_cache), Basename(int8_cache),
                                "cache");
  // A stale unquantized cache of an older version of the checkpoint.
  const std::string stale_none_cache =
      absl::StrCat(gguf_path, "_stale.none.xnwc");
  tensor_api_testing::WriteFile(Dirname(stale_none_cache),
                                Basename(stale_none_cache), "stale");

  // The first unquantized run misses its cache and only deletes stale caches
  // of the same scheme.
  ASSERT_OK(settings.SetCustomBackendOption("tensor_api_cpu.weights", "none"));
  ASSERT_OK_AND_ASSIGN(options,
                       CreateAndGetDecoderOptions(settings, *resources));
  EXPECT_THAT(options.weight_cache_path,
              AllOf(StartsWith(gguf_path), EndsWith(".none.xnwc")));
  EXPECT_FALSE(FileExists(stale_none_cache));
  EXPECT_TRUE(FileExists(int8_cache));
}

TEST(TensorApiLlmExecutorTest,
     RegistersTheBackendsAndUsesUniversalHfDirResources) {
  for (const absl::string_view backend_name :
       {"tensor_api_cpu", "tensor_api_gpu"}) {
    ASSERT_OK_AND_ASSIGN(const Backend backend,
                         GetBackendFromString(backend_name));
    EXPECT_TRUE(ExecutorBackendRegistry::Instance().IsRegistered(backend));
    const std::optional<BackendTraits> traits =
        ExecutorBackendRegistry::Instance().GetTraits(backend);
    ASSERT_TRUE(traits.has_value());
    EXPECT_FALSE(traits->use_external_sampler);
    EXPECT_EQ(traits->default_sampler_backend, Backend::CPU);
    // Only the CPU backend accepts the forwarded common CPU options.
    const bool is_cpu = backend_name == "tensor_api_cpu";
    EXPECT_EQ(traits->AcceptsCommonOption(kCommonBackendOptionNumThreads),
              is_cpu)
        << backend_name;
    EXPECT_EQ(traits->AcceptsCommonOption(kCommonBackendOptionEnableYnnpack),
              is_cpu)
        << backend_name;
  }
  EXPECT_FALSE(ModelResourcesRegistry::Instance().IsRegistered("tensor_api"));
  EXPECT_TRUE(ModelResourcesRegistry::Instance().IsRegistered(".gguf"));
  EXPECT_TRUE(ModelResourcesRegistry::Instance().IsRegistered(
      ModelResourcesHfDir::kFormatName));

  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(WriteTestModelDir("registry")));
  EXPECT_TRUE(ModelResourcesRegistry::Instance().CanLoad(model_assets));
  EXPECT_TRUE(model_assets.IsDirectory());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       ModelResourcesRegistry::Instance().Create(model_assets));
  auto* hf_resources = dynamic_cast<ModelResourcesHfDir*>(resources.get());
  ASSERT_NE(hf_resources, nullptr);
  EXPECT_EQ(hf_resources->model_type(), kTestModelType);
}

TEST(TensorApiLlmExecutorTest, ParsesCustomBackendOptions) {
  const std::string gguf_path = WriteTestModelGguf("custom_options");
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(gguf_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       ModelResourcesRegistry::Instance().Create(model_assets));
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings,
                       GgufSettings(model_assets, "tensor_api_cpu"));
  ASSERT_OK(settings.SetCustomBackendOption("tensor_api_cpu.num_threads", "3"));
  ASSERT_OK(
      settings.SetCustomBackendOption("tensor_api_cpu.decode_threads", "2"));
  ASSERT_OK_AND_ASSIGN(tensor_api::DecoderOptions options,
                       CreateAndGetDecoderOptions(settings, *resources));
  EXPECT_EQ(options.num_threads, 3);
  EXPECT_EQ(options.decode_num_threads, 2);
  EXPECT_EQ(options.weight_quantization, tensor_api::WeightQuantization::kNone);

  using WeightQuantization = tensor_api::WeightQuantization;
  const std::vector<std::pair<std::string, WeightQuantization>> weights = {
      {"int8", WeightQuantization::kInt8Channel},
      {"int8_channel", WeightQuantization::kInt8Channel},
      {"q4_0", WeightQuantization::kQ4_0},
      {"int4", WeightQuantization::kInt4Channel},
      {"int4_channel", WeightQuantization::kInt4Channel},
      {"qc4", WeightQuantization::kInt4Channel},
      {"mixed_q2_q4", WeightQuantization::kMixedQ2Q4Channel},
      {"q2_q4", WeightQuantization::kMixedQ2Q4Channel},
      {"q2c_q4", WeightQuantization::kMixedQ2ChannelQ4},
      {"none", WeightQuantization::kNone},
      {"fp32", WeightQuantization::kNone},
  };
  for (const auto& [value, expected] : weights) {
    ASSERT_OK(settings.SetCustomBackendOption("tensor_api_cpu.weights", value));
    ASSERT_OK_AND_ASSIGN(options,
                         CreateAndGetDecoderOptions(settings, *resources));
    EXPECT_EQ(options.weight_quantization, expected) << value;
  }

  // A config set directly may keep the `<backend>.` prefix on its keys.
  CustomBackendConfig prefixed_config;
  prefixed_config.SetOption("tensor_api_gpu.num_threads", "5");
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings gpu_settings,
                       GgufSettings(model_assets, "tensor_api_gpu"));
  gpu_settings.SetBackendConfig(prefixed_config);
  ASSERT_OK_AND_ASSIGN(options,
                       CreateAndGetDecoderOptions(gpu_settings, *resources));
  EXPECT_EQ(options.num_threads, 5);

  const std::vector<std::pair<std::string, std::string>> invalid_options = {
      {"tensor_api_cpu.num_threads", "0"},
      {"tensor_api_cpu.num_threads", "many"},
      {"tensor_api_cpu.decode_threads", "-1"},
      {"tensor_api_cpu.weights", "int3"},
      {"tensor_api_cpu.head_weights", "bad"},
      {"tensor_api_cpu.ple_weights", "bad"},
      {"tensor_api_cpu.q4_block_size", "0"},
      {"tensor_api_cpu.q4_block_size", "48"},
      {"tensor_api_cpu.q4_block_size", "abc"},
      {"tensor_api_cpu.moe_q4_block_size", "48"},
      {"tensor_api_cpu.moe_q4_block_size", "abc"},
  };
  for (const auto& [key, value] : invalid_options) {
    LlmExecutorSettings invalid_settings = settings;
    ASSERT_OK(invalid_settings.SetCustomBackendOption(key, value));
    EXPECT_THAT(
        ExecutorBackendRegistry::Instance().Create(
            invalid_settings.GetBackend(), invalid_settings, *resources),
        StatusIs(absl::StatusCode::kInvalidArgument))
        << key << "=" << value;
  }

  // Mixed-precision and Q4 block-size options propagate to DecoderOptions and
  // isolate the weight cache suffix and model token.
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings mixed_settings,
                       GgufSettings(model_assets, "tensor_api_gpu"));
  ASSERT_OK(
      mixed_settings.SetCustomBackendOption("tensor_api_gpu.weights", "q4_0"));
  ASSERT_OK(mixed_settings.SetCustomBackendOption("tensor_api_gpu.head_weights",
                                                  "int8"));
  ASSERT_OK(mixed_settings.SetCustomBackendOption("tensor_api_gpu.ple_weights",
                                                  "int8"));
  ASSERT_OK(mixed_settings.SetCustomBackendOption(
      "tensor_api_gpu.q4_block_size", "64"));
  ASSERT_OK(mixed_settings.SetCustomBackendOption(
      "tensor_api_gpu.moe_q4_block_size", "128"));
  ASSERT_OK_AND_ASSIGN(options,
                       CreateAndGetDecoderOptions(mixed_settings, *resources));
  EXPECT_EQ(options.weight_quantization, WeightQuantization::kQ4_0);
  EXPECT_EQ(options.head_weight_quantization, WeightQuantization::kInt8Channel);
  EXPECT_EQ(options.ple_weight_quantization, WeightQuantization::kInt8Channel);
  EXPECT_EQ(options.q4_block_size, 64);
  EXPECT_EQ(options.moe_q4_block_size, 128);
  EXPECT_THAT(options.weight_cache_model_token,
              HasSubstr("|weights=.q4_0_hint8_pint8_b64_mb128"));

  // moe_q4_block_size=0 is accepted as "inherit q4_block_size" and omitted from
  // the cache suffix.
  ASSERT_OK(mixed_settings.SetCustomBackendOption(
      "tensor_api_gpu.moe_q4_block_size", "0"));
  ASSERT_OK_AND_ASSIGN(options,
                       CreateAndGetDecoderOptions(mixed_settings, *resources));
  EXPECT_EQ(options.moe_q4_block_size, 0);
  EXPECT_THAT(options.weight_cache_model_token,
              HasSubstr("|weights=.q4_0_hint8_pint8_b64|"));
}

TEST(TensorApiLlmExecutorTest, CreatesTheDecoderFromTheExecutorSettings) {
  const std::string model_dir = WriteTestModelDir("settings");
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(model_dir));
  model_assets.SetFakeWeightsMode(
      FakeWeightsMode::FAKE_WEIGHTS_8BITS_ALL_LAYERS);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResourcesHfDir> resources,
                       ModelResourcesHfDir::Create(model_assets));
  ASSERT_OK_AND_ASSIGN(const Backend backend,
                       GetBackendFromString("tensor_api_gpu"));
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(model_assets, backend));
  settings.SetMaxNumTokens(128);
  CpuConfig cpu_config;
  cpu_config.number_of_threads = 2;
  settings.SetBackendConfig(cpu_config);
  settings.SetActivationDataType(ActivationDataType::FLOAT32);
  // Stale caches in cache_dir, which a real (non-synthetic) run would delete.
  const std::string cache_dir = tensor_api_testing::MakeTempDir("settings_c");
  settings.SetCacheDir(cache_dir);
  const std::string stale_mdwc =
      absl::StrCat(Basename(model_dir), "_dir_0_stale.none.mdwc");
  const std::string stale_clcache =
      absl::StrCat(Basename(model_dir), "_dir_0_stale.clcache");
  tensor_api_testing::WriteFile(cache_dir, stale_mdwc, "stale");
  tensor_api_testing::WriteFile(cache_dir, stale_clcache, "stale");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                       ExecutorBackendRegistry::Instance().Create(
                           backend, settings, *resources));
  EXPECT_EQ(executor->ExecutorBackendName(), "TensorApiExecutor");
  const LastDecoder& last_decoder = GetLastDecoder();
  ASSERT_TRUE(last_decoder.options.has_value());
  EXPECT_EQ(last_decoder.options->model_dir, model_dir);
  EXPECT_THAT(last_decoder.options->weight_cache_model_token,
              ::testing::StartsWith(absl::StrCat(model_dir, "|file=dir_")));
  EXPECT_EQ(last_decoder.options->hardware, tensor_api::DecoderHardware::kGpu);
  EXPECT_EQ(last_decoder.options->max_seq_len, 128);
  // The model picks its buckets.
  EXPECT_THAT(last_decoder.options->prefill_buckets, IsEmpty());
  EXPECT_EQ(last_decoder.options->num_threads, 2);
  EXPECT_FALSE(last_decoder.options->use_fp16);
  EXPECT_FALSE(last_decoder.options->load_tokenizer);
  EXPECT_TRUE(last_decoder.options->synthetic_weights);
  EXPECT_TRUE(last_decoder.options->convert_weights_on_gpu);
  // Synthetic weights never use or clean up the checkpoint's caches.
  EXPECT_THAT(last_decoder.options->weight_cache_path, IsEmpty());
  EXPECT_THAT(last_decoder.options->program_cache_path, IsEmpty());
  EXPECT_TRUE(FileExists(absl::StrCat(cache_dir, "/", stale_mdwc)));
  EXPECT_TRUE(FileExists(absl::StrCat(cache_dir, "/", stale_clcache)));
  EXPECT_THAT(last_decoder.decoder->TakeCalls(), ElementsAre("Warmup()"));
  ASSERT_OK_AND_ASSIGN(const LlmExecutorSettings actual_settings,
                       executor->GetExecutorSettings());
  EXPECT_EQ(actual_settings.GetMaxNumTokens(), 128);
}

TEST(TensorApiLlmExecutorTest, WiresCachesAndModelTokenForHfDirectory) {
  const std::string model_dir = WriteTestModelDir("hf_dir_caches");
  tensor_api_testing::WriteFile(model_dir, "model.safetensors", "v1_weights");
  const std::string cache_dir =
      tensor_api_testing::MakeTempDir("hf_dir_caches_out");

  auto create_and_capture = [&](absl::string_view backend_name)
      -> absl::StatusOr<tensor_api::DecoderOptions> {
    ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
                          ModelAssets::Create(model_dir));
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<ModelResources> resources,
        ModelResourcesRegistry::Instance().Create(model_assets));
    ABSL_ASSIGN_OR_RETURN(const Backend backend,
                          GetBackendFromString(backend_name));
    ABSL_ASSIGN_OR_RETURN(
        LlmExecutorSettings settings,
        LlmExecutorSettings::CreateDefault(model_assets, backend));
    settings.SetCacheDir(cache_dir);
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<LlmExecutor> executor,
                          ExecutorBackendRegistry::Instance().Create(
                              backend, settings, *resources));
    const LastDecoder& last = GetLastDecoder();
    if (!last.options.has_value()) {
      return absl::InternalError("Decoder options not captured.");
    }
    return *last.options;
  };

  ASSERT_OK_AND_ASSIGN(tensor_api::DecoderOptions cpu_opts_v1,
                       create_and_capture("tensor_api_cpu"));
  EXPECT_FALSE(cpu_opts_v1.synthetic_weights);
  EXPECT_EQ(cpu_opts_v1.model_dir, model_dir);
  EXPECT_THAT(cpu_opts_v1.weight_cache_path, ::testing::EndsWith(".xnwc"));
  EXPECT_THAT(cpu_opts_v1.weight_cache_path, ::testing::StartsWith(cache_dir));
  EXPECT_THAT(cpu_opts_v1.weight_cache_model_token,
              ::testing::StartsWith(absl::StrCat(model_dir, "|file=dir_2_")));

  ASSERT_OK_AND_ASSIGN(tensor_api::DecoderOptions gpu_opts_v1,
                       create_and_capture("tensor_api_gpu"));
  EXPECT_THAT(gpu_opts_v1.weight_cache_path, ::testing::EndsWith(".mdwc"));
  EXPECT_THAT(gpu_opts_v1.program_cache_path, ::testing::EndsWith(".clcache"));
  EXPECT_EQ(gpu_opts_v1.weight_cache_model_token,
            cpu_opts_v1.weight_cache_model_token);

  // Modifying a weight shard changes the directory cache identifier and token.
  tensor_api_testing::WriteFile(model_dir, "model.safetensors",
                                "v2_updated_weights_bytes");
  ASSERT_OK_AND_ASSIGN(tensor_api::DecoderOptions cpu_opts_v2,
                       create_and_capture("tensor_api_cpu"));
  EXPECT_NE(cpu_opts_v2.weight_cache_model_token,
            cpu_opts_v1.weight_cache_model_token);
  EXPECT_NE(cpu_opts_v2.weight_cache_path, cpu_opts_v1.weight_cache_path);
}

TEST(TensorApiLlmExecutorTest, WiresTheXnnpackWeightCachePathOnCpu) {
  const std::string gguf_path = WriteTestModelGguf("cpu_weight_cache");
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(gguf_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       ModelResourcesRegistry::Instance().Create(model_assets));
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings,
                       GgufSettings(model_assets, "tensor_api_cpu"));
  ASSERT_OK_AND_ASSIGN(tensor_api::DecoderOptions options,
                       CreateAndGetDecoderOptions(settings, *resources));
  EXPECT_THAT(options.weight_cache_path,
              AllOf(StartsWith(gguf_path), EndsWith(".xnwc")));

  // A disabled cache leaves the path unset.
  settings.SetCacheDir(":nocache");
  ASSERT_OK_AND_ASSIGN(options,
                       CreateAndGetDecoderOptions(settings, *resources));
  EXPECT_THAT(options.weight_cache_path, IsEmpty());

  // Synthetic weights never use the checkpoint's cache.
  ASSERT_OK_AND_ASSIGN(ModelAssets synthetic_assets,
                       ModelAssets::Create(gguf_path));
  synthetic_assets.SetFakeWeightsMode(
      FakeWeightsMode::FAKE_WEIGHTS_8BITS_ALL_LAYERS);
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings synthetic_settings,
                       GgufSettings(synthetic_assets, "tensor_api_cpu"));
  ASSERT_OK_AND_ASSIGN(
      options, CreateAndGetDecoderOptions(synthetic_settings, *resources));
  EXPECT_TRUE(options.synthetic_weights);
  EXPECT_THAT(options.weight_cache_path, IsEmpty());
}

TEST(TensorApiLlmExecutorTest, ParsesMixedQ2ChannelQ4WeightOption) {
  const std::string gguf_path = WriteTestModelGguf("q2_channel_gguf");
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(gguf_path));
  model_assets.SetFakeWeightsMode(
      FakeWeightsMode::FAKE_WEIGHTS_8BITS_ALL_LAYERS);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       ModelResourcesRegistry::Instance().Create(model_assets));
  ASSERT_OK_AND_ASSIGN(const Backend backend,
                       GetBackendFromString("tensor_api_gpu"));
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(model_assets, backend));
  CustomBackendConfig custom_cfg;
  custom_cfg.SetOption("weights", "mixed_q2_channel_q4");
  settings.SetBackendConfig(custom_cfg);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                       ExecutorBackendRegistry::Instance().Create(
                           backend, settings, *resources));
  const LastDecoder& last_decoder = GetLastDecoder();
  ASSERT_TRUE(last_decoder.options.has_value());
  EXPECT_EQ(last_decoder.options->weight_quantization,
            tensor_api::WeightQuantization::kMixedQ2ChannelQ4);
}

TEST(TensorApiLlmExecutorTest, CreatesTheDecoderFromStandaloneGgufResources) {
  const std::string gguf_path = WriteTestModelGguf("standalone_gguf");
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(gguf_path));
  model_assets.SetFakeWeightsMode(
      FakeWeightsMode::FAKE_WEIGHTS_8BITS_ALL_LAYERS);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       ModelResourcesRegistry::Instance().Create(model_assets));
  ASSERT_OK_AND_ASSIGN(const Backend backend,
                       GetBackendFromString("tensor_api_cpu"));
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(model_assets, backend));
  settings.SetMaxNumTokens(64);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                       ExecutorBackendRegistry::Instance().Create(
                           backend, settings, *resources));
  EXPECT_EQ(executor->ExecutorBackendName(), "TensorApiExecutor");
  const LastDecoder& last_decoder = GetLastDecoder();
  ASSERT_TRUE(last_decoder.options.has_value());
  EXPECT_TRUE(last_decoder.options->model_dir.empty());
  EXPECT_EQ(last_decoder.options->gguf_path, gguf_path);
  EXPECT_EQ(last_decoder.options->hardware, tensor_api::DecoderHardware::kCpu);
  EXPECT_EQ(last_decoder.options->max_seq_len, 64);
}

TEST(TensorApiLlmExecutorTest, RejectsUnregisteredModelTypeInExecutorCreate) {
  const std::string unregistered_dir =
      tensor_api_testing::MakeTempDir("unregistered_model_type");
  tensor_api_testing::WriteFile(unregistered_dir, "config.json",
                                R"({"model_type": "no_such_model"})");
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(unregistered_dir));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResourcesHfDir> resources,
                       ModelResourcesHfDir::Create(model_assets));
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings, TestSettings(32));
  EXPECT_THAT(TensorApiLlmExecutor::CreateFromModelResources(
                  settings, *resources, tensor_api::DecoderHardware::kCpu),
              StatusIs(absl::StatusCode::kNotFound,
                       ::testing::HasSubstr(std::string(kTestModelType))));

  const std::string gguf_bytes = tensor_api_testing::MakeMinimalGgufHeader(
      {{"general.architecture", "no_such_model"}}, {});
  tensor_api_testing::WriteFile(unregistered_dir, "unsupported.gguf",
                                gguf_bytes);
  ASSERT_OK_AND_ASSIGN(
      ModelAssets gguf_assets,
      ModelAssets::Create(absl::StrCat(unregistered_dir, "/unsupported.gguf")));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiModelResources> gguf_resources,
                       TensorApiModelResources::Create(gguf_assets));
  EXPECT_THAT(TensorApiLlmExecutor::CreateFromModelResources(
                  settings, *gguf_resources, tensor_api::DecoderHardware::kCpu),
              StatusIs(absl::StatusCode::kNotFound,
                       HasSubstr(std::string(kTestModelType))));
}

TEST(TensorApiLlmExecutorTest, ForwardsYnnpackOnlyToTheCpuBackend) {
  const std::string gguf_path = WriteTestModelGguf("ynnpack");
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(gguf_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       ModelResourcesRegistry::Instance().Create(model_assets));
  CustomBackendConfig custom_config;
  custom_config.SetOption("enable_ynnpack", "true");
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings cpu_settings,
                       GgufSettings(model_assets, "tensor_api_cpu"));
  cpu_settings.SetBackendConfig(custom_config);
  ASSERT_OK_AND_ASSIGN(tensor_api::DecoderOptions options,
                       CreateAndGetDecoderOptions(cpu_settings, *resources));
  EXPECT_TRUE(options.use_ynnpack);
  // YNNPACK does not read the XNNPACK `.xnwc` weight cache.
  EXPECT_THAT(options.weight_cache_path, IsEmpty());

  // Only `true` / `on` / `1` opts in.
  custom_config.SetOption("enable_ynnpack", "auto");
  cpu_settings.SetBackendConfig(custom_config);
  ASSERT_OK_AND_ASSIGN(options,
                       CreateAndGetDecoderOptions(cpu_settings, *resources));
  EXPECT_FALSE(options.use_ynnpack);
  EXPECT_THAT(options.weight_cache_path, EndsWith(".xnwc"));

  custom_config.SetOption("enable_ynnpack", "true");
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings gpu_settings,
                       GgufSettings(model_assets, "tensor_api_gpu"));
  gpu_settings.SetBackendConfig(custom_config);
  ASSERT_OK_AND_ASSIGN(options,
                       CreateAndGetDecoderOptions(gpu_settings, *resources));
  EXPECT_FALSE(options.use_ynnpack);

  custom_config.SetOption("enable_ynnpack", "bogus");
  cpu_settings.SetBackendConfig(custom_config);
  EXPECT_THAT(ExecutorBackendRegistry::Instance().Create(
                  cpu_settings.GetBackend(), cpu_settings, *resources),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // `CpuConfig::enable_ynnpack` is also honored when no custom backend options
  // are configured (for example `--backend=tensor_api_cpu
  // --enable_ynnpack=on`).
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings cpu_cfg_settings,
                       GgufSettings(model_assets, "tensor_api_cpu"));
  CpuConfig cpu_config;
  cpu_config.enable_ynnpack = YnnpackMode::kOn;
  cpu_cfg_settings.SetBackendConfig(cpu_config);
  ASSERT_OK_AND_ASSIGN(
      options, CreateAndGetDecoderOptions(cpu_cfg_settings, *resources));
  EXPECT_TRUE(options.use_ynnpack);
  EXPECT_THAT(options.weight_cache_path, IsEmpty());
}

TEST(TensorApiLlmExecutorTest, RejectsOtherModelResources) {
  class OtherModelResources : public ModelResources {
   public:
    absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
      return absl::UnimplementedError("");
    }
    absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
      return absl::UnimplementedError("");
    }
  } resources;
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings, TestSettings(32));
  EXPECT_THAT(TensorApiLlmExecutor::CreateFromModelResources(
                  settings, resources, tensor_api::DecoderHardware::kCpu),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TensorApiLlmExecutorTest, CapsPrefillBucketsAndDefaultsCpuThreads) {
  const std::string gguf_path = WriteTestModelGguf("prefill_buckets");
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(gguf_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       ModelResourcesRegistry::Instance().Create(model_assets));
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings,
                       GgufSettings(model_assets, "tensor_api_cpu"));
  settings.SetMaxNumTokens(4096);
  AdvancedSettings advanced_settings;
  advanced_settings.prefill_batch_sizes = {-1, 0, 128, 2048, 3072, 8192};
  settings.SetAdvancedSettings(advanced_settings);
  ASSERT_OK_AND_ASSIGN(tensor_api::DecoderOptions options,
                       CreateAndGetDecoderOptions(settings, *resources));
  // Sizes outside (0, max_num_tokens] are dropped; the rest are capped.
  EXPECT_THAT(options.prefill_buckets, ElementsAre(128, 1024));
  // Without an explicit thread count, the CPU backend picks one.
  EXPECT_EQ(options.num_threads, tensor_api::DefaultCpuPrefillThreads(
                                     tensor_api::WeightQuantization::kNone));

  CpuConfig cpu_config;
  cpu_config.number_of_threads = 3;
  settings.SetBackendConfig(cpu_config);
  ASSERT_OK_AND_ASSIGN(options,
                       CreateAndGetDecoderOptions(settings, *resources));
  EXPECT_EQ(options.num_threads, 3);
}

TEST(TensorApiLlmExecutorTest, DefaultCpuThreadsAndDecodeThreadsApply) {
  const std::string gguf_path = WriteTestModelGguf("default_cpu_threads");
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(gguf_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       ModelResourcesRegistry::Instance().Create(model_assets));
  ASSERT_OK_AND_ASSIGN(const Backend backend,
                       GetBackendFromString("tensor_api_cpu"));
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(model_assets, backend));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                       ExecutorBackendRegistry::Instance().Create(
                           backend, settings, *resources));
  ASSERT_TRUE(GetLastDecoder().options.has_value());
  const int expected_threads = tensor_api::DefaultCpuPrefillThreads(
      tensor_api::WeightQuantization::kNone);
  EXPECT_EQ(GetLastDecoder().options->num_threads, expected_threads);
  EXPECT_EQ(GetLastDecoder().options->decode_num_threads,
            tensor_api::DefaultCpuDecodeThreads(
                expected_threads, tensor_api::WeightQuantization::kNone));

  ASSERT_OK(
      settings.SetCustomBackendOption("tensor_api_cpu.decode_threads", "0"));
  ASSERT_OK(ExecutorBackendRegistry::Instance()
                .Create(backend, settings, *resources)
                .status());
  ASSERT_TRUE(GetLastDecoder().options.has_value());
  EXPECT_EQ(GetLastDecoder().options->decode_num_threads, 0);

  // Explicit per-channel weights pass `kInt4Channel` to prefill/decode thread
  // selection.
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings int4_settings,
      LlmExecutorSettings::CreateDefault(model_assets, backend));
  ASSERT_OK(int4_settings.SetCustomBackendOption("tensor_api_cpu.weights",
                                                 "int4_channel"));
  ASSERT_OK(ExecutorBackendRegistry::Instance()
                .Create(backend, int4_settings, *resources)
                .status());
  ASSERT_TRUE(GetLastDecoder().options.has_value());
  const int expected_int4_threads = tensor_api::DefaultCpuPrefillThreads(
      tensor_api::WeightQuantization::kInt4Channel);
  EXPECT_EQ(GetLastDecoder().options->num_threads, expected_int4_threads);
  EXPECT_EQ(
      GetLastDecoder().options->decode_num_threads,
      tensor_api::DefaultCpuDecodeThreads(
          expected_int4_threads, tensor_api::WeightQuantization::kInt4Channel));

  // YNNPACK keeps `DefaultCpuThreads()` and leaves `decode_num_threads` unset.
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings ynn_settings,
      LlmExecutorSettings::CreateDefault(model_assets, backend));
  ASSERT_OK(ynn_settings.SetCustomBackendOption("tensor_api_cpu.enable_ynnpack",
                                                "true"));
  ASSERT_OK(ExecutorBackendRegistry::Instance()
                .Create(backend, ynn_settings, *resources)
                .status());
  ASSERT_TRUE(GetLastDecoder().options.has_value());
  EXPECT_TRUE(GetLastDecoder().options->use_ynnpack);
  EXPECT_EQ(GetLastDecoder().options->num_threads,
            tensor_api::DefaultCpuThreads());
  EXPECT_EQ(GetLastDecoder().options->decode_num_threads, 0);

  // Explicit single-threaded config must never be bumped upward for decode.
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings single_thread_settings,
      LlmExecutorSettings::CreateDefault(model_assets, backend));
  ASSERT_OK(single_thread_settings.SetCustomBackendOption(
      "tensor_api_cpu.num_threads", "1"));
  ASSERT_OK(ExecutorBackendRegistry::Instance()
                .Create(backend, single_thread_settings, *resources)
                .status());
  ASSERT_TRUE(GetLastDecoder().options.has_value());
  EXPECT_EQ(GetLastDecoder().options->num_threads, 1);
  EXPECT_EQ(GetLastDecoder().options->decode_num_threads, 0);
}

TEST(TensorApiLlmExecutorTest, CustomBackendOptionsParseEnableYnnpack) {
  const std::string gguf_path = WriteTestModelGguf("custom_opt_ynnpack");
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(gguf_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       ModelResourcesRegistry::Instance().Create(model_assets));
  ASSERT_OK_AND_ASSIGN(const Backend backend,
                       GetBackendFromString("tensor_api_cpu"));
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(model_assets, backend));
  ASSERT_OK(settings.SetCustomBackendOption("tensor_api_cpu.num_threads", "8"));
  ASSERT_OK(
      settings.SetCustomBackendOption("tensor_api_cpu.decode_threads", "4"));
  ASSERT_OK(
      settings.SetCustomBackendOption("tensor_api_cpu.enable_ynnpack", "true"));

  ASSERT_OK_AND_ASSIGN(tensor_api::DecoderOptions options,
                       CreateAndGetDecoderOptions(settings, *resources));
  EXPECT_EQ(options.num_threads, 8);
  EXPECT_EQ(options.decode_num_threads, 4);
  EXPECT_TRUE(options.use_ynnpack);

  ASSERT_OK(
      settings.SetCustomBackendOption("tensor_api_cpu.enable_ynnpack", "auto"));
  ASSERT_OK_AND_ASSIGN(options,
                       CreateAndGetDecoderOptions(settings, *resources));
  EXPECT_FALSE(options.use_ynnpack);

  ASSERT_OK(settings.SetCustomBackendOption("tensor_api_cpu.enable_ynnpack",
                                            "false"));
  ASSERT_OK_AND_ASSIGN(options,
                       CreateAndGetDecoderOptions(settings, *resources));
  EXPECT_FALSE(options.use_ynnpack);

  ASSERT_OK(settings.SetCustomBackendOption("tensor_api_cpu.enable_ynnpack",
                                            "invalid_mode"));
  EXPECT_THAT(CreateAndGetDecoderOptions(settings, *resources),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

struct CapturedDecoderOptions {
  std::optional<tensor_api::DecoderOptions> options;
};

class ScopedTestDecoderRegistration {
 public:
  ScopedTestDecoderRegistration(absl::string_view model_type,
                                CapturedDecoderOptions* captured)
      : model_type_(model_type) {
    ABSL_CHECK_OK(tensor_api::DecoderRegistry::Instance().TryRegister(
        model_type_,
        [captured](const tensor_api::DecoderOptions& options)
            -> absl::StatusOr<std::unique_ptr<tensor_api::TensorApiDecoder>> {
          captured->options = options;
          return std::make_unique<FakeDecoder>(options.max_seq_len,
                                               /*supports_truncate=*/true);
        }));
  }
  ~ScopedTestDecoderRegistration() {
    tensor_api::DecoderRegistry::Instance()
        .Unregister(model_type_)
        .IgnoreError();
  }

 private:
  std::string model_type_;
};

void AppendU16Le(std::string& out, uint16_t v) {
  out.push_back(static_cast<char>(v & 0xff));
  out.push_back(static_cast<char>((v >> 8) & 0xff));
}

void AppendU32Le(std::string& out, uint32_t v) {
  AppendU16Le(out, static_cast<uint16_t>(v & 0xffff));
  AppendU16Le(out, static_cast<uint16_t>(v >> 16));
}

void AppendU64Le(std::string& out, uint64_t v) {
  AppendU32Le(out, static_cast<uint32_t>(v & 0xffffffffu));
  AppendU32Le(out, static_cast<uint32_t>(v >> 32));
}

struct TestLitertLmSectionSpec {
  schema::AnySectionDataType type;
  std::string model_type_wire;
  std::string payload;
};

absl::Status WriteTestLitertLmFile(
    const std::string& path,
    const std::vector<TestLitertLmSectionSpec>& specs) {
  auto build_header =
      [&](const std::vector<std::pair<uint64_t, uint64_t>>& offs,
          flatbuffers::FlatBufferBuilder& builder) {
        std::vector<flatbuffers::Offset<schema::SectionObject>> section_offsets;
        section_offsets.reserve(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
          flatbuffers::Offset<
              flatbuffers::Vector<flatbuffers::Offset<schema::KeyValuePair>>>
              items_offset = 0;
          if (!specs[i].model_type_wire.empty()) {
            auto kv = schema::CreateKeyValuePair(builder, "model_type",
                                                 specs[i].model_type_wire);
            items_offset = builder.CreateVector(
                std::vector<flatbuffers::Offset<schema::KeyValuePair>>{kv});
          }
          section_offsets.push_back(
              schema::CreateSectionObject(builder, items_offset, offs[i].first,
                                          offs[i].second, specs[i].type));
        }
        auto section_metadata = schema::CreateSectionMetadata(
            builder, builder.CreateVector(section_offsets));
        auto metadata = schema::CreateLiteRTLMMetaData(
            builder, /*system_metadata=*/0, section_metadata);
        builder.Finish(metadata);
      };

  std::vector<std::pair<uint64_t, uint64_t>> dummy_offs(specs.size(), {1, 2});
  flatbuffers::FlatBufferBuilder size_probe(512);
  build_header(dummy_offs, size_probe);
  uint64_t cursor = 32 + size_probe.GetSize();
  std::vector<std::pair<uint64_t, uint64_t>> real_offs;
  real_offs.reserve(specs.size());
  for (const auto& spec : specs) {
    real_offs.push_back({cursor, cursor + spec.payload.size()});
    cursor += spec.payload.size();
  }

  flatbuffers::FlatBufferBuilder builder(512);
  build_header(real_offs, builder);
  const uint64_t header_end_offset = 32 + builder.GetSize();
  if (header_end_offset != real_offs.front().first) {
    return absl::InternalError("Header size changed after offset fill.");
  }

  std::ofstream file(path, std::ios::binary);
  if (!file.good()) {
    return absl::InternalError("Failed to open test .litertlm file.");
  }
  std::string header = "LITERTLM";
  AppendU32Le(header, 1);  // Major version.
  AppendU32Le(header, 0);  // Minor version.
  AppendU32Le(header, 0);  // Patch version.
  AppendU32Le(header, 0);  // Padding.
  AppendU64Le(header, header_end_offset);
  file.write(header.data(), header.size());
  file.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),
             builder.GetSize());
  for (const auto& spec : specs) {
    file.write(spec.payload.data(), spec.payload.size());
  }
  if (!file.good()) {
    return absl::InternalError("Failed to write test .litertlm file.");
  }
  return absl::OkStatus();
}

uint32_t Crc32(absl::string_view data) {
  uint32_t crc = 0xffffffffu;
  for (const unsigned char b : data) {
    crc ^= b;
    for (int i = 0; i < 8; ++i) {
      crc = (crc & 1) ? ((crc >> 1) ^ 0xedb88320u) : (crc >> 1);
    }
  }
  return crc ^ 0xffffffffu;
}

std::string MakeSingleEntryStoredZip(absl::string_view entry_name,
                                     absl::string_view content) {
  const uint32_t crc = Crc32(content);
  const uint32_t size = static_cast<uint32_t>(content.size());
  const uint16_t name_len = static_cast<uint16_t>(entry_name.size());

  std::string zip;
  // Local file header.
  AppendU32Le(zip, 0x04034b50u);
  AppendU16Le(zip, 20);
  AppendU16Le(zip, 0);
  AppendU16Le(zip, 0);
  AppendU16Le(zip, 0);
  AppendU16Le(zip, 0);
  AppendU32Le(zip, crc);
  AppendU32Le(zip, size);
  AppendU32Le(zip, size);
  AppendU16Le(zip, name_len);
  AppendU16Le(zip, 0);
  zip.append(entry_name.data(), entry_name.size());
  zip.append(content.data(), content.size());

  // Central directory header.
  const uint32_t cd_offset = static_cast<uint32_t>(zip.size());
  AppendU32Le(zip, 0x02014b50u);
  AppendU16Le(zip, 20);
  AppendU16Le(zip, 20);
  AppendU16Le(zip, 0);
  AppendU16Le(zip, 0);
  AppendU16Le(zip, 0);
  AppendU16Le(zip, 0);
  AppendU32Le(zip, crc);
  AppendU32Le(zip, size);
  AppendU32Le(zip, size);
  AppendU16Le(zip, name_len);
  AppendU16Le(zip, 0);
  AppendU16Le(zip, 0);
  AppendU16Le(zip, 0);
  AppendU16Le(zip, 0);
  AppendU32Le(zip, 0);
  AppendU32Le(zip, 0);
  zip.append(entry_name.data(), entry_name.size());
  const uint32_t cd_size = static_cast<uint32_t>(zip.size()) - cd_offset;

  // End of central directory.
  AppendU32Le(zip, 0x06054b50u);
  AppendU16Le(zip, 0);
  AppendU16Le(zip, 0);
  AppendU16Le(zip, 1);
  AppendU16Le(zip, 1);
  AppendU32Le(zip, cd_size);
  AppendU32Le(zip, cd_offset);
  AppendU16Le(zip, 0);
  return zip;
}

TEST(TensorApiLlmExecutorTest, LoadsLitertLmFileBackedMmapSectionsAndWeights) {
  CapturedDecoderOptions captured;
  ScopedTestDecoderRegistration reg("gemma4", &captured);

  const std::string dir = tensor_api_testing::MakeTempDir("litertlm_mmap");
  const std::string model_path = absl::StrCat(dir, "/gemma4.litertlm");
  const std::string cache_dir =
      tensor_api_testing::MakeTempDir("litertlm_mmap/cache");

  proto::LlmMetadata llm_metadata;
  llm_metadata.mutable_llm_model_type()->mutable_gemma4();

  ASSERT_OK(WriteTestLitertLmFile(
      model_path,
      {
          {schema::AnySectionDataType_LlmMetadataProto, "",
           llm_metadata.SerializeAsString()},
          {schema::AnySectionDataType_TFLiteModel,
           TfLiteModelTypeToWireString(
               proto::LlmMetadata::TF_LITE_PREFILL_DECODE),
           "PREFILL_DECODE_FLATBUFFER_BYTES"},
          {schema::AnySectionDataType_TFLiteModel,
           TfLiteModelTypeToWireString(proto::LlmMetadata::TF_LITE_EMBEDDER),
           "EMBEDDER_FLATBUFFER_BYTES"},
          {schema::AnySectionDataType_TFLiteModel,
           TfLiteModelTypeToWireString(
               proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER),
           "PLE_FLATBUFFER_BYTES"},
          {schema::AnySectionDataType_TFLiteWeights,
           TfLiteModelTypeToWireString(
               proto::LlmMetadata::TF_LITE_PREFILL_DECODE),
           "EXTERNAL_WEIGHTS_BYTES"},
      }));

  ASSERT_OK_AND_ASSIGN(ScopedFile model_file, ScopedFile::Open(model_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LitertLmLoader> loader,
                       LitertLmLoader::Create(std::move(model_file)));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       ModelResourcesLitertLm::Create(std::move(loader)));

  ASSERT_OK_AND_ASSIGN(ModelAssets assets, ModelAssets::Create(model_path));
  assets.SetFakeWeightsMode(FakeWeightsMode::FAKE_WEIGHTS_8BITS_ALL_LAYERS);
  ASSERT_OK_AND_ASSIGN(Backend cpu_backend,
                       GetBackendFromString("tensor_api_cpu"));
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings,
                       LlmExecutorSettings::CreateDefault(assets, cpu_backend));
  settings.SetMaxNumTokens(128);
  settings.SetCacheDir(cache_dir);
  ASSERT_OK(settings.SetCustomBackendOptionsFromStrings(
      {"tensor_api_cpu.weights=int4"}));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> cpu_executor,
      TensorApiLlmExecutor::CreateFromModelResources(
          settings, *resources, tensor_api::DecoderHardware::kCpu));
  ASSERT_TRUE(captured.options.has_value());
  EXPECT_TRUE(captured.options->tflite_models.is_file_backed_mmap);
  EXPECT_NE(captured.options->tflite_models.keepalive, nullptr);
  EXPECT_EQ(captured.options->tflite_models.prefill_decode,
            "PREFILL_DECODE_FLATBUFFER_BYTES");
  EXPECT_EQ(captured.options->tflite_models.embedder,
            "EMBEDDER_FLATBUFFER_BYTES");
  EXPECT_EQ(captured.options->tflite_models.per_layer_embedder,
            "PLE_FLATBUFFER_BYTES");
  EXPECT_EQ(captured.options->tflite_models.prefill_decode_weights,
            "EXTERNAL_WEIGHTS_BYTES");
  EXPECT_THAT(captured.options->gguf_path, IsEmpty());
  EXPECT_THAT(captured.options->model_dir, IsEmpty());
  EXPECT_EQ(captured.options->weight_quantization,
            tensor_api::WeightQuantization::kNone);
  EXPECT_FALSE(captured.options->synthetic_weights);
  EXPECT_TRUE(absl::EndsWith(captured.options->weight_cache_path, ".qat.xnwc"));
  EXPECT_THAT(captured.options->weight_cache_model_token,
              AllOf(HasSubstr(model_path), HasSubstr("|file="),
                    HasSubstr("|weights=.qat")));

  // Keepalive in TfliteModelBuffers keeps mapped spans valid after `resources`
  // is destroyed.
  resources.reset();
  EXPECT_EQ(captured.options->tflite_models.prefill_decode,
            "PREFILL_DECODE_FLATBUFFER_BYTES");
  EXPECT_EQ(captured.options->tflite_models.prefill_decode_weights,
            "EXTERNAL_WEIGHTS_BYTES");

  // Also verify GPU `.qat.mdwc` and `.clcache` wiring.
  captured.options.reset();
  ASSERT_OK_AND_ASSIGN(Backend gpu_backend,
                       GetBackendFromString("tensor_api_gpu"));
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings gpu_settings,
                       LlmExecutorSettings::CreateDefault(assets, gpu_backend));
  gpu_settings.SetMaxNumTokens(128);
  gpu_settings.SetCacheDir(cache_dir);
  ASSERT_OK(gpu_settings.SetCustomBackendOptionsFromStrings(
      {"tensor_api_gpu.weights=int4"}));
  ASSERT_OK_AND_ASSIGN(ScopedFile gpu_file, ScopedFile::Open(model_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LitertLmLoader> gpu_loader,
                       LitertLmLoader::Create(std::move(gpu_file)));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> gpu_resources,
                       ModelResourcesLitertLm::Create(std::move(gpu_loader)));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> gpu_executor,
      TensorApiLlmExecutor::CreateFromModelResources(
          gpu_settings, *gpu_resources, tensor_api::DecoderHardware::kGpu));
  ASSERT_TRUE(captured.options.has_value());
  EXPECT_EQ(captured.options->weight_quantization,
            tensor_api::WeightQuantization::kNone);
  EXPECT_TRUE(absl::EndsWith(captured.options->weight_cache_path, ".qat.mdwc"));
  EXPECT_TRUE(absl::EndsWith(captured.options->program_cache_path, ".clcache"));
}

TEST(TensorApiLlmExecutorTest,
     FallsBackToTfliteModelBuffersAndSizeFallbackToken) {
  CapturedDecoderOptions captured;
  ScopedTestDecoderRegistration reg("gemma4", &captured);

  class BufferOnlyLitertLmResources : public ModelResources {
   public:
    BufferOnlyLitertLmResources() {
      metadata_.mutable_llm_model_type()->mutable_gemma4();
    }
    bool HasTFLiteModel(
        proto::LlmMetadata::TfLiteModelType model_type) override {
      return model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE;
    }
    absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
        proto::LlmMetadata::TfLiteModelType model_type) override {
      if (model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE) {
        return absl::string_view(payload_);
      }
      return absl::NotFoundError("not found");
    }
    absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
      return absl::UnimplementedError("");
    }
    absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
      return &metadata_;
    }
    void ClearPayload() { payload_.clear(); }

   private:
    proto::LlmMetadata metadata_;
    std::string payload_ = "FALLBACK_PD_BYTES";
  };

  auto resources = std::make_unique<BufferOnlyLitertLmResources>();
  ASSERT_OK_AND_ASSIGN(
      ModelAssets assets,
      ModelAssets::Create("nonexistent_in_memory_gemma4.litertlm"));
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      TensorApiLlmExecutor::CreateFromModelResources(
          settings, *resources, tensor_api::DecoderHardware::kCpu));
  resources->ClearPayload();
  resources.reset();

  ASSERT_TRUE(captured.options.has_value());
  EXPECT_FALSE(captured.options->tflite_models.is_file_backed_mmap);
  EXPECT_NE(captured.options->tflite_models.keepalive, nullptr);
  EXPECT_EQ(captured.options->tflite_models.prefill_decode,
            "FALLBACK_PD_BYTES");
  EXPECT_THAT(captured.options->tflite_models.embedder, IsEmpty());
  EXPECT_THAT(captured.options->tflite_models.per_layer_embedder, IsEmpty());
  EXPECT_THAT(captured.options->tflite_models.prefill_decode_weights,
              IsEmpty());
  EXPECT_EQ(captured.options->weight_cache_model_token,
            "litertlm|pd=17|emb=0|ple=0|weights=0|scheme=.qat");
}

// Writes a Qwen4 `.litertlm` with all three TFLite models and their per-role
// `TFLiteWeights` sections.
absl::Status WriteQwen4PerRoleLitertLmFile(absl::string_view model_path) {
  proto::LlmMetadata llm_metadata;
  llm_metadata.mutable_llm_model_type()->mutable_qwen4();
  return WriteTestLitertLmFile(
      std::string(model_path),
      {
          {schema::AnySectionDataType_LlmMetadataProto, "",
           llm_metadata.SerializeAsString()},
          {schema::AnySectionDataType_TFLiteModel,
           TfLiteModelTypeToWireString(
               proto::LlmMetadata::TF_LITE_PREFILL_DECODE),
           "QWEN4_PD_FB"},
          {schema::AnySectionDataType_TFLiteModel,
           TfLiteModelTypeToWireString(proto::LlmMetadata::TF_LITE_EMBEDDER),
           "QWEN4_EMB_FB"},
          {schema::AnySectionDataType_TFLiteModel,
           TfLiteModelTypeToWireString(
               proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER),
           "QWEN4_PLE_FB"},
          {schema::AnySectionDataType_TFLiteWeights,
           TfLiteModelTypeToWireString(
               proto::LlmMetadata::TF_LITE_PREFILL_DECODE),
           "QWEN4_PD_WEIGHTS"},
          {schema::AnySectionDataType_TFLiteWeights,
           TfLiteModelTypeToWireString(proto::LlmMetadata::TF_LITE_EMBEDDER),
           "QWEN4_EMB_WEIGHTS"},
          {schema::AnySectionDataType_TFLiteWeights,
           TfLiteModelTypeToWireString(
               proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER),
           "QWEN4_PLE_WEIGHTS"},
      });
}

absl::StatusOr<std::unique_ptr<ModelResources>> OpenLitertLmResources(
    absl::string_view model_path) {
  ABSL_ASSIGN_OR_RETURN(ScopedFile model_file, ScopedFile::Open(model_path));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<LitertLmLoader> loader,
                        LitertLmLoader::Create(std::move(model_file)));
  return ModelResourcesLitertLm::Create(std::move(loader));
}

TEST(TensorApiLlmExecutorTest,
     RoutesQwen4LitertLmAndMapsPerRoleExternalWeights) {
  CapturedDecoderOptions captured;
  ScopedTestDecoderRegistration reg("qwen4", &captured);

  const std::string dir = tensor_api_testing::MakeTempDir("litertlm_qwen4");
  const std::string model_path = absl::StrCat(dir, "/qwen4_35b.litertlm");
  ASSERT_OK(WriteQwen4PerRoleLitertLmFile(model_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       OpenLitertLmResources(model_path));

  ASSERT_OK_AND_ASSIGN(ModelAssets assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(Backend cpu_backend,
                       GetBackendFromString("tensor_api_cpu"));
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings,
                       LlmExecutorSettings::CreateDefault(assets, cpu_backend));
  settings.SetMaxNumTokens(128);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      TensorApiLlmExecutor::CreateFromModelResources(
          settings, *resources, tensor_api::DecoderHardware::kCpu));
  ASSERT_TRUE(captured.options.has_value());
  EXPECT_TRUE(captured.options->tflite_models.is_file_backed_mmap);
  EXPECT_EQ(captured.options->tflite_models.prefill_decode, "QWEN4_PD_FB");
  EXPECT_EQ(captured.options->tflite_models.embedder, "QWEN4_EMB_FB");
  EXPECT_EQ(captured.options->tflite_models.per_layer_embedder, "QWEN4_PLE_FB");
  EXPECT_EQ(captured.options->tflite_models.prefill_decode_weights,
            "QWEN4_PD_WEIGHTS");
  EXPECT_EQ(captured.options->tflite_models.embedder_weights,
            "QWEN4_EMB_WEIGHTS");
  EXPECT_EQ(captured.options->tflite_models.per_layer_embedder_weights,
            "QWEN4_PLE_WEIGHTS");
  EXPECT_THAT(captured.options->weight_cache_model_token,
              AllOf(HasSubstr(model_path), HasSubstr("|file=")));

  // Spans stay valid via `keepalive` after `resources` is destroyed.
  resources.reset();
  EXPECT_EQ(captured.options->tflite_models.embedder, "QWEN4_EMB_FB");
  EXPECT_EQ(captured.options->tflite_models.per_layer_embedder, "QWEN4_PLE_FB");
  EXPECT_EQ(captured.options->tflite_models.embedder_weights,
            "QWEN4_EMB_WEIGHTS");
  EXPECT_EQ(captured.options->tflite_models.per_layer_embedder_weights,
            "QWEN4_PLE_WEIGHTS");
}

TEST(TensorApiLlmExecutorTest,
     Qwen4LitertLmSizeFallbackTokenIncludesPerRoleWeights) {
  CapturedDecoderOptions captured;
  ScopedTestDecoderRegistration reg("qwen4", &captured);

  const std::string dir =
      tensor_api_testing::MakeTempDir("litertlm_qwen4_fallback");
  const std::string model_path = absl::StrCat(dir, "/qwen4_35b.litertlm");
  ASSERT_OK(WriteQwen4PerRoleLitertLmFile(model_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       OpenLitertLmResources(model_path));

  // A nonexistent asset path (as for FD-backed assets) cannot be stat'ed, so
  // the cache token falls back to section sizes.
  ASSERT_OK_AND_ASSIGN(
      ModelAssets assets,
      ModelAssets::Create(absl::StrCat(dir, "/missing_qwen4.litertlm")));
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(assets, Backend::CPU));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      TensorApiLlmExecutor::CreateFromModelResources(
          settings, *resources, tensor_api::DecoderHardware::kCpu));
  ASSERT_TRUE(captured.options.has_value());
  EXPECT_EQ(captured.options->weight_cache_model_token,
            "litertlm|pd=11|emb=12|ple=12|weights=16|emb_weights=17|"
            "ple_weights=17|scheme=.qat");
}

// Forwards to `inner` except for `GetWeightsSectionOffset(role)`, which
// returns `offsets`.
class WeightsOffsetOverrideResources : public ModelResources {
 public:
  WeightsOffsetOverrideResources(
      std::unique_ptr<ModelResources> inner,
      proto::LlmMetadata::TfLiteModelType role,
      absl::StatusOr<std::pair<size_t, size_t>> offsets)
      : inner_(std::move(inner)), role_(role), offsets_(std::move(offsets)) {}

  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType type) override {
    return inner_->HasTFLiteModel(type);
  }
  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      proto::LlmMetadata::TfLiteModelType type) override {
    return inner_->GetTFLiteModelBuffer(type);
  }
  absl::StatusOr<FileRegion> GetTFLiteModelSectionFileRegion(
      proto::LlmMetadata::TfLiteModelType type) override {
    return inner_->GetTFLiteModelSectionFileRegion(type);
  }
  absl::StatusOr<std::reference_wrapper<ScopedFile>> GetScopedFile() override {
    return inner_->GetScopedFile();
  }
  absl::StatusOr<std::pair<size_t, size_t>> GetWeightsSectionOffset(
      proto::LlmMetadata::TfLiteModelType type) override {
    if (type == role_) return offsets_;
    return inner_->GetWeightsSectionOffset(type);
  }
  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return inner_->GetTokenizer();
  }
  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return inner_->GetLlmMetadata();
  }

 private:
  std::unique_ptr<ModelResources> inner_;
  proto::LlmMetadata::TfLiteModelType role_;
  absl::StatusOr<std::pair<size_t, size_t>> offsets_;
};

TEST(TensorApiLlmExecutorTest, RejectsInvertedOrFailingPerRoleWeightsSection) {
  CapturedDecoderOptions captured;
  ScopedTestDecoderRegistration reg("qwen4", &captured);

  const std::string dir =
      tensor_api_testing::MakeTempDir("litertlm_qwen4_bad_weights");
  const std::string model_path = absl::StrCat(dir, "/qwen4_35b.litertlm");
  ASSERT_OK(WriteQwen4PerRoleLitertLmFile(model_path));
  ASSERT_OK_AND_ASSIGN(ModelAssets assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(assets, Backend::CPU));

  const auto create_with =
      [&](proto::LlmMetadata::TfLiteModelType role,
          absl::StatusOr<std::pair<size_t, size_t>> offsets) -> absl::Status {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ModelResources> inner,
                          OpenLitertLmResources(model_path));
    WeightsOffsetOverrideResources resources(std::move(inner), role,
                                             std::move(offsets));
    return TensorApiLlmExecutor::CreateFromModelResources(
               settings, resources, tensor_api::DecoderHardware::kCpu)
        .status();
  };

  EXPECT_THAT(create_with(proto::LlmMetadata::TF_LITE_EMBEDDER,
                          std::pair<size_t, size_t>(64, 32)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(create_with(proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER,
                          absl::DataLossError("corrupt section table")),
              StatusIs(absl::StatusCode::kDataLoss));
  // A missing per-role weights section is optional.
  EXPECT_OK(create_with(proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER,
                        absl::NotFoundError("no weights section")));
  ASSERT_TRUE(captured.options.has_value());
  EXPECT_THAT(captured.options->tflite_models.per_layer_embedder_weights,
              IsEmpty());
  EXPECT_EQ(captured.options->tflite_models.embedder_weights,
            "QWEN4_EMB_WEIGHTS");
}

TEST(TensorApiLlmExecutorTest, RejectsModelSectionWhoseEndOverflows) {
  // Forwards to `inner` except for the file region of the prefill-decode
  // model, which is `region`.
  class RegionOverrideResources : public ModelResources {
   public:
    RegionOverrideResources(std::unique_ptr<ModelResources> inner,
                            FileRegion region)
        : inner_(std::move(inner)), region_(region) {}

    bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType type) override {
      return inner_->HasTFLiteModel(type);
    }
    absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
        proto::LlmMetadata::TfLiteModelType type) override {
      return inner_->GetTFLiteModelBuffer(type);
    }
    absl::StatusOr<FileRegion> GetTFLiteModelSectionFileRegion(
        proto::LlmMetadata::TfLiteModelType type) override {
      if (type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE) return region_;
      return inner_->GetTFLiteModelSectionFileRegion(type);
    }
    absl::StatusOr<std::reference_wrapper<ScopedFile>> GetScopedFile()
        override {
      return inner_->GetScopedFile();
    }
    absl::StatusOr<std::pair<size_t, size_t>> GetWeightsSectionOffset(
        proto::LlmMetadata::TfLiteModelType type) override {
      return inner_->GetWeightsSectionOffset(type);
    }
    absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
      return inner_->GetTokenizer();
    }
    absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
      return inner_->GetLlmMetadata();
    }

   private:
    std::unique_ptr<ModelResources> inner_;
    FileRegion region_;
  };

  CapturedDecoderOptions captured;
  ScopedTestDecoderRegistration reg("qwen4", &captured);

  const std::string dir =
      tensor_api_testing::MakeTempDir("litertlm_qwen4_region_overflow");
  const std::string model_path = absl::StrCat(dir, "/qwen4_35b.litertlm");
  ASSERT_OK(WriteQwen4PerRoleLitertLmFile(model_path));
  ASSERT_OK_AND_ASSIGN(ModelAssets assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(assets, Backend::CPU));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> inner,
                       OpenLitertLmResources(model_path));

  // The region begins inside the file and is too large for its end to be an
  // offset.
  RegionOverrideResources resources(
      std::move(inner),
      FileRegion{.offset = 64,
                 .size = std::numeric_limits<size_t>::max() - 32});
  EXPECT_THAT(TensorApiLlmExecutor::CreateFromModelResources(
                  settings, resources, tensor_api::DecoderHardware::kCpu),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("File region size overflow")));
}

TEST(TensorApiLlmExecutorTest,
     RejectsTaskBundleAndUnsupportedLitertLmModelTypes) {
  const std::string dir = tensor_api_testing::MakeTempDir("litertlm_rejects");
  const std::string task_path = absl::StrCat(dir, "/dummy.task");
  const std::string zip_bytes =
      MakeSingleEntryStoredZip("TF_LITE_PREFILL_DECODE", "DUMMY");
  tensor_api_testing::WriteFile(dir, "dummy.task", zip_bytes);

  ASSERT_OK_AND_ASSIGN(ScopedFile task_file, ScopedFile::Open(task_path));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ModelAssetBundleResources> bundle_resources,
      ModelAssetBundleResources::Create("test_task", std::move(task_file)));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> task_resources,
                       ModelResourcesTask::Create(std::move(bundle_resources)));
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings, TestSettings(32));
  EXPECT_THAT(TensorApiLlmExecutor::CreateFromModelResources(
                  settings, *task_resources, tensor_api::DecoderHardware::kCpu),
              StatusIs(absl::StatusCode::kInvalidArgument));

  class MetadataTestResources : public ModelResources {
   public:
    explicit MetadataTestResources(proto::LlmMetadata metadata)
        : metadata_(std::move(metadata)) {}
    bool HasTFLiteModel(
        proto::LlmMetadata::TfLiteModelType model_type) override {
      return model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE;
    }
    absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
      return absl::UnimplementedError("");
    }
    absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
      return &metadata_;
    }

   private:
    proto::LlmMetadata metadata_;
  };

  proto::LlmMetadata gemma3_metadata;
  gemma3_metadata.mutable_llm_model_type()->mutable_gemma3();
  MetadataTestResources gemma3_resources(gemma3_metadata);
  EXPECT_THAT(
      TensorApiLlmExecutor::CreateFromModelResources(
          settings, gemma3_resources, tensor_api::DecoderHardware::kCpu),
      StatusIs(absl::StatusCode::kUnimplemented));

  proto::LlmMetadata empty_metadata;
  MetadataTestResources missing_type_resources(empty_metadata);
  EXPECT_THAT(
      TensorApiLlmExecutor::CreateFromModelResources(
          settings, missing_type_resources, tensor_api::DecoderHardware::kCpu),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

class ScopedEnvVar {
 public:
  ScopedEnvVar(std::string name, std::optional<std::string> value)
      : name_(std::move(name)) {
    if (const char* prev = std::getenv(name_.c_str()); prev != nullptr) {
      prev_ = std::string(prev);
    }
    Apply(value);
  }
  ~ScopedEnvVar() { Apply(prev_); }

 private:
  void Apply(const std::optional<std::string>& value) {
#if defined(_WIN32)
    _putenv_s(name_.c_str(), value.has_value() ? value->c_str() : "");
#else
    if (value.has_value()) {
      setenv(name_.c_str(), value->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
#endif
  }

  std::string name_;
  std::optional<std::string> prev_;
};

TEST(TensorApiLlmExecutorTest, ParsesGpuApiOptionAndSelectsProgramCacheSuffix) {
  const std::string gguf_path = WriteTestModelGguf("gpu_api_options");
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets,
                       ModelAssets::Create(gguf_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       ModelResourcesRegistry::Instance().Create(model_assets));

  {
    ScopedEnvVar clear_env("LRT_GPU_API", std::nullopt);

    ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings,
                         GgufSettings(model_assets, "tensor_api_gpu"));
    ASSERT_OK(
        settings.SetCustomBackendOption("tensor_api_gpu.gpu_api", "webgpu"));
    ASSERT_OK_AND_ASSIGN(tensor_api::DecoderOptions options,
                         CreateAndGetDecoderOptions(settings, *resources));
    EXPECT_EQ(options.gpu_api, tensor_api::DecoderGpuApi::kWebGpu);
    EXPECT_THAT(options.program_cache_path, EndsWith(".wgpucache"));
    EXPECT_THAT(options.weight_cache_path, EndsWith(".wgpumdwc"));

#if defined(__APPLE__)
    constexpr absl::string_view kNativeName = "metal";
    constexpr absl::string_view kOtherNativeName = "opencl";
#else
    constexpr absl::string_view kNativeName = "opencl";
    constexpr absl::string_view kOtherNativeName = "metal";
#endif
    for (const absl::string_view native_val :
         {absl::string_view("native"), kNativeName}) {
      ASSERT_OK(settings.SetCustomBackendOption("tensor_api_gpu.gpu_api",
                                                native_val));
      ASSERT_OK_AND_ASSIGN(options,
                           CreateAndGetDecoderOptions(settings, *resources));
      EXPECT_EQ(options.gpu_api, tensor_api::DecoderGpuApi::kNative);
      EXPECT_THAT(options.program_cache_path, EndsWith(".clcache"));
      EXPECT_THAT(options.weight_cache_path, EndsWith(".mdwc"));
      EXPECT_THAT(options.weight_cache_path, Not(EndsWith(".wgpumdwc")));
    }
    // The other platforms' native API is rejected rather than silently
    // running this platform's.
    ASSERT_OK(settings.SetCustomBackendOption("tensor_api_gpu.gpu_api",
                                              kOtherNativeName));
    EXPECT_THAT(CreateAndGetDecoderOptions(settings, *resources),
                StatusIs(absl::StatusCode::kInvalidArgument));

    ASSERT_OK(
        settings.SetCustomBackendOption("tensor_api_gpu.gpu_api", "auto"));
    ASSERT_OK_AND_ASSIGN(options,
                         CreateAndGetDecoderOptions(settings, *resources));
    EXPECT_EQ(options.gpu_api, tensor_api::DecoderGpuApi::kAuto);
    EXPECT_THAT(options.program_cache_path, EndsWith(".clcache"));

    ASSERT_OK(
        settings.SetCustomBackendOption("tensor_api_gpu.gpu_api", "bogus"));
    EXPECT_THAT(CreateAndGetDecoderOptions(settings, *resources),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // `LRT_GPU_API=webgpu` selects `.wgpucache` when `gpu_api=auto`, while
  // explicit `gpu_api=native` overrides the env var and selects `.clcache`.
  {
    ScopedEnvVar webgpu_env("LRT_GPU_API", "webgpu");

    ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings,
                         GgufSettings(model_assets, "tensor_api_gpu"));
    ASSERT_OK(
        settings.SetCustomBackendOption("tensor_api_gpu.gpu_api", "auto"));
    ASSERT_OK_AND_ASSIGN(tensor_api::DecoderOptions options,
                         CreateAndGetDecoderOptions(settings, *resources));
    EXPECT_EQ(options.gpu_api, tensor_api::DecoderGpuApi::kAuto);
    EXPECT_THAT(options.program_cache_path, EndsWith(".wgpucache"));

    ASSERT_OK(
        settings.SetCustomBackendOption("tensor_api_gpu.gpu_api", "native"));
    ASSERT_OK_AND_ASSIGN(options,
                         CreateAndGetDecoderOptions(settings, *resources));
    EXPECT_EQ(options.gpu_api, tensor_api::DecoderGpuApi::kNative);
    EXPECT_THAT(options.program_cache_path, EndsWith(".clcache"));
  }
}

}  // namespace
}  // namespace litert::lm
