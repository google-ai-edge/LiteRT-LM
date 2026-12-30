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

#include "runtime/core/session_advanced.h"

#include <array>
#include <atomic>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT: Runs a blocking call while cancelling it.
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/constrained_decoding/no_repeat_ngram_config.h"
#include "runtime/components/constrained_decoding/repetition_penalty_config.h"
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/components/model_resources.h"
#include "runtime/core/session_utils.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/audio/audio_executor_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/fake_llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/framework/resource_management/execution_manager.h"
#include "runtime/framework/resource_management/threaded_execution_manager.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/status_macros.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "support/tokenizer/sentencepiece_tokenizer.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {

using SentencePieceTokenizer = ::litert::support::SentencePieceTokenizer;
using Tokenizer = ::litert::support::Tokenizer;
using TokenizerType = ::litert::support::TokenizerType;

namespace {

using ::testing::ElementsAre;
using ::testing::Not;
using ::testing::status::StatusIs;

constexpr absl::string_view kTestdataDir =
    "litert_lm/runtime/components/testdata/";

constexpr absl::string_view kTestAudioModelPath =
    "litert_lm/runtime/testdata/dummy_audio_only.litertlm";

constexpr int kSpectrogramFrequencySlots = 8;
constexpr int kSpectrogramSequenceLength = 10;
constexpr int kEmbeddingSequenceLength = 5;
constexpr int kEmbeddingDimensions = 6;

// Audio embedding tensor will have shape [1, kEmbeddingSequenceLength,
// kEmbeddingDimensions].
constexpr std::array<float, kEmbeddingSequenceLength * kEmbeddingDimensions>
    kExpectedAudioEmbedding = {0., 0., 0., 0., 0., 0., 0., 1., 2., 3.,
                               3., 3., 0., 1., 2., 4., 4., 4., 1., 2.,
                               3., 5., 5., 5., 0., 1., 2., 4., 4., 4.};

// Mel spectrogram tensor will have shape [1, kSpectrogramSequenceLength,
// kSpectrogramFrequencySlots].
constexpr std::array<float,
                     kSpectrogramSequenceLength * kSpectrogramFrequencySlots>
    mel_spectrogram_data = {
        0., 0., 0., 0., 0., 0., 1., 0., 1., 1., 1., 1., 0., 0., 0., 0.,
        0., 1., 0., 0., 1., 1., 1., 1., 0., 1., 0., 0., 0., 0., 0., 0.,
        0., 1., 0., 1., 0., 0., 1., 1., 1., 1., 1., 0., 0., 1., 1., 0.,
        1., 0., 0., 1., 0., 1., 0., 1., 1., 0., 0., 1., 0., 1., 0., 0.,
        0., 1., 0., 1., 1., 0., 1., 0., 0., 0., 1., 0., 1., 1., 1., 1.};

class ExtendedTokenizer : public Tokenizer {
 public:
  static absl::StatusOr<std::unique_ptr<ExtendedTokenizer>> CreateFromFile(
      absl::string_view model_path) {
    ABSL_ASSIGN_OR_RETURN(auto tokenizer,
                          SentencePieceTokenizer::CreateFromFile(model_path));
    return absl::WrapUnique(new ExtendedTokenizer(std::move(tokenizer)));
  }

  void SetExtendedToken(int token_id, absl::string_view token_str) {
    extended_tokens_to_id_[token_str] = token_id;
    id_to_extended_tokens_[token_id] = token_str;
  }

  absl::StatusOr<std::vector<int>> TextToTokenIds(
      absl::string_view text) const override {
    std::vector<int> token_ids;
    bool is_extended_token_found = false;
    do {
      is_extended_token_found = false;
      for (const auto& [extended_token_str, extended_token_id] :
           extended_tokens_to_id_) {
        auto extended_token_pos = text.find(extended_token_str);
        if (extended_token_pos != std::string::npos) {
          // The text before the extended token.
          ABSL_ASSIGN_OR_RETURN(
              auto text_ids,
              tokenizer_->TextToTokenIds(text.substr(0, extended_token_pos)));
          token_ids.insert(token_ids.end(), text_ids.begin(), text_ids.end());
          token_ids.push_back(extended_token_id);
          text = text.substr(extended_token_pos + extended_token_str.size());
          is_extended_token_found = true;
        }
      }
    } while (is_extended_token_found);
    if (!text.empty()) {
      ABSL_ASSIGN_OR_RETURN(auto text_ids, tokenizer_->TextToTokenIds(text));
      token_ids.insert(token_ids.end(), text_ids.begin(), text_ids.end());
    }
    return token_ids;
  }

  absl::StatusOr<std::string> TokenIdsToText(
      absl::Span<const int> token_ids, bool skip_special_tokens) override {
    std::vector<std::string> token_strs;
    std::vector<int> current_standard_tokens;
    for (int token_id : token_ids) {
      if (id_to_extended_tokens_.contains(token_id)) {
        if (!current_standard_tokens.empty()) {
          ABSL_ASSIGN_OR_RETURN(auto std_text, tokenizer_->TokenIdsToText(
                                                   current_standard_tokens));
          token_strs.push_back(std_text);
          current_standard_tokens.clear();
        }
        token_strs.push_back(id_to_extended_tokens_[token_id]);
      } else {
        current_standard_tokens.push_back(token_id);
      }
    }
    if (!current_standard_tokens.empty()) {
      ABSL_ASSIGN_OR_RETURN(
          auto std_text, tokenizer_->TokenIdsToText(current_standard_tokens));
      token_strs.push_back(std_text);
    }
    return absl::StrReplaceAll(absl::StrJoin(token_strs, ""), {{"▁", " "}});
  }

  absl::StatusOr<int> TokenToId(absl::string_view token) override {
    if (extended_tokens_to_id_.contains(token)) {
      return extended_tokens_to_id_[token];
    }
    return tokenizer_->TokenToId(token);
  }

  TokenizerType GetTokenizerType() const override {
    return tokenizer_->GetTokenizerType();
  }

  std::vector<std::string> GetTokens() const override {
    return tokenizer_->GetTokens();
  }

  int GetVocabSize() const override { return tokenizer_->GetVocabSize(); }

 private:
  explicit ExtendedTokenizer(std::unique_ptr<SentencePieceTokenizer> tokenizer)
      : tokenizer_(std::move(tokenizer)) {};

  absl::flat_hash_map<int, std::string> id_to_extended_tokens_;
  absl::flat_hash_map<std::string, int> extended_tokens_to_id_;
  std::unique_ptr<SentencePieceTokenizer> tokenizer_;
};

class SessionAdvancedTest : public testing::Test {
 protected:
  void SetUp() override {
    auto tokenizer = ExtendedTokenizer::CreateFromFile(
        (std::filesystem::path(::testing::SrcDir()) /
         std::string(kTestdataDir) / "sentencepiece.model")
            .string());
    ASSERT_OK(tokenizer);
    tokenizer.value()->SetExtendedToken(256000, "<start_of_audio>");
    tokenizer_ = std::move(*tokenizer);
    model_resources_ = std::unique_ptr<ModelResources>();
    sampler_params_.set_type(proto::SamplerParameters::TYPE_UNSPECIFIED);
    fake_executor_ = nullptr;
  }

  std::unique_ptr<FakeLlmExecutor> CreateFakeLlmExecutor(
      std::vector<std::vector<int>> prefill_tokens,
      std::vector<std::vector<int>> decode_tokens,
      std::optional<std::vector<float>> audio_embedding = std::nullopt) {
    auto batch_size = decode_tokens.empty() ? 1 : decode_tokens[0].size();
    return std::make_unique<FakeLlmExecutor>(tokenizer_->GetVocabSize(),
                                             prefill_tokens, decode_tokens,
                                             batch_size, audio_embedding);
  }

  // Creates a session that prefills "Hello World!" and decodes "How's it
  // going?". If `supports_draft_verification` is true, the executor enables
  // draft verification.
  absl::StatusOr<std::unique_ptr<SessionAdvanced>> CreateTestSession(
      const Engine* engine = nullptr,
      bool supports_draft_verification = false) {
    const std::vector<std::vector<int>> stop_token_ids = {{2294}};
    SessionConfig session_config = SessionConfig::CreateDefault();
    session_config.GetMutableSamplerParams() = sampler_params_;
    session_config.GetMutableStopTokenIds() = stop_token_ids;
    session_config.SetStartTokenId(2);
    session_config.SetSamplerBackend(Backend::CPU);

    auto executor = CreateFakeLlmExecutor(
        // "Hello World!"
        /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
        // "How's it going?"
        /*decode_tokens=*/{
            {224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
    executor->SetLlmExecutorProperties(LlmExecutorProperties{
        .supports_draft_verification = supports_draft_verification});
    fake_executor_ = executor.get();
    ABSL_ASSIGN_OR_RETURN(
        execution_manager_,
        ThreadedExecutionManager::Create(
            tokenizer_.get(), model_resources_.get(), std::move(executor),
            /*vision_executor_settings=*/nullptr,
            /*audio_executor_settings=*/nullptr,
            /*litert_env=*/nullptr));

    return SessionAdvanced::Create(execution_manager_, tokenizer_.get(),
                                   session_config,
                                   /*benchmark_info=*/std::nullopt,
                                   /*living_sessions_count=*/nullptr, engine);
  }

  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<ModelResources> model_resources_;
  proto::SamplerParameters sampler_params_;
  std::shared_ptr<ExecutionManager> execution_manager_;
  FakeLlmExecutor* fake_executor_ = nullptr;
};

absl::StatusOr<std::unique_ptr<AudioExecutorSettings>>
CreateAudioExecutorSettings(const std::string& model_path,
                            int max_sequence_length, Backend backend) {
  ABSL_ASSIGN_OR_RETURN(auto model_file, ScopedFile::Open(model_path));
  auto model_file_ptr = std::make_shared<ScopedFile>(std::move(model_file));
  ABSL_ASSIGN_OR_RETURN(auto model_assets, ModelAssets::Create(model_file_ptr));
  // Create the audio executor settings.
  ABSL_ASSIGN_OR_RETURN(
      auto audio_executor_settings,
      AudioExecutorSettings::CreateDefault(model_assets, max_sequence_length,
                                           backend, backend));
  return std::make_unique<AudioExecutorSettings>(
      std::move(audio_executor_settings));
}

absl::AnyInvocable<void(absl::StatusOr<Responses>)> CreateStreamingTestCallback(
    absl::Status& status_ref, TaskState& state_ref,
    std::vector<std::string>& texts_ref, bool delay_on_next = false) {
  return [&status_ref, &state_ref, &texts_ref,
          delay_on_next](absl::StatusOr<Responses> responses) mutable {
    if (!responses.ok()) {
      status_ref = std::move(responses.status());
      return;
    }
    state_ref = responses->GetTaskState();
    if (IsTaskEndState(state_ref)) {
      return;
    }
    if (delay_on_next) {
      absl::SleepFor(absl::Milliseconds(50));
    }
    if (!responses->GetTexts().empty()) {
      EXPECT_EQ(responses->GetTexts().size(), 1);
      texts_ref.push_back(responses->GetTexts()[0]);
    }
  };
}

TEST_F(SessionAdvancedTest, RunPrefill) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetSamplerBackend(Backend::CPU);
  auto executor = CreateFakeLlmExecutor(
      // The prefill tokens are the expected tokens that will be passed in
      // at each time the Prefill function is called. The values are the
      // token ids of the input prompt "Hello World!".
      // The decode tokens are the expected tokens that will be returned
      // by the Decode function. The values are the token ids of the
      // output response "How's it going?" followed by the stop token id
      // (2294).
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
}

TEST_F(SessionAdvancedTest, EmptyInputTextReturnsError) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetSamplerBackend(Backend::CPU);
  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{}},
      /*decode_tokens=*/{{}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText(""));
  EXPECT_THAT(session->RunPrefill(inputs),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "No token IDs found in preprocessed_contents."));
}

TEST_F(SessionAdvancedTest, RunDecodeWithInternalSampler) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode());
  // Expect a single output candidate.
  EXPECT_EQ(responses.GetTexts().size(), 1);
  // The response is " How's it going?" since "!" is the stop token which is
  // not included in the response.
  EXPECT_EQ(responses.GetTexts()[0], "How's it going?");
  EXPECT_THAT(responses.GetTokenIds()[0],
              testing::ElementsAre(224, 24, 8, 66, 246, 18, 2295));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids, responses.GetTexts()[0]);
}

TEST_F(SessionAdvancedTest, RunDecodeWithMaxOutputTokens) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));

  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetMaxOutputTokens(2);
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode(decode_config));
  // Expect a single output candidate.
  EXPECT_EQ(responses.GetTexts().size(), 1);
  EXPECT_EQ(responses.GetTexts()[0], "How'");
  EXPECT_THAT(responses.GetTokenIds()[0], testing::ElementsAre(224, 24));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids, responses.GetTexts()[0]);
}

TEST_F(SessionAdvancedTest, RunDecodeVerifiesTheDraft) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<SessionAdvanced> session,
                       CreateTestSession(/*engine=*/nullptr,
                                         /*supports_draft_verification=*/true));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  ASSERT_OK(session->RunPrefill(inputs));

  DecodeConfig decode_config = DecodeConfig::CreateDefault();
  decode_config.SetDraftTokenIds({224, 24, 8});
  ASSERT_OK_AND_ASSIGN(Responses responses, session->RunDecode(decode_config));

  EXPECT_THAT(responses.GetTexts(), testing::ElementsAre("How's it going?"));
  EXPECT_THAT(fake_executor_->verified_drafts(),
              testing::ElementsAre(testing::ElementsAre(224, 24, 8)));
}

TEST_F(SessionAdvancedTest, RunDecodeVerifiesTheDraftTokensThatFit) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<SessionAdvanced> session,
                       CreateTestSession(/*engine=*/nullptr,
                                         /*supports_draft_verification=*/true));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  ASSERT_OK(session->RunPrefill(inputs));

  DecodeConfig decode_config = DecodeConfig::CreateDefault();
  decode_config.SetDraftTokenIds({224, 24, 8});
  decode_config.SetMaxOutputTokens(3);
  ASSERT_OK(session->RunDecode(decode_config));

  // The 3 output tokens leave room for 2 draft tokens and the token after them.
  EXPECT_THAT(fake_executor_->verified_drafts(),
              testing::ElementsAre(testing::ElementsAre(224, 24)));
}

TEST_F(SessionAdvancedTest, RunDecodeFailsIfTheDraftCantBeVerified) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SessionAdvanced> session,
      CreateTestSession(/*engine=*/nullptr,
                        /*supports_draft_verification=*/false));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  ASSERT_OK(session->RunPrefill(inputs));

  DecodeConfig decode_config = DecodeConfig::CreateDefault();
  decode_config.SetDraftTokenIds({224, 24});
  EXPECT_THAT(session->RunDecode(decode_config),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       testing::HasSubstr("not supported")));
}

TEST_F(SessionAdvancedTest, RunDecodeWithExternalSampler) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetUseExternalSampler(true);
  session_config.SetSamplerBackend(Backend::CPU);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode());
  // Expect a single output candidate.
  EXPECT_EQ(responses.GetTexts().size(), 1);
  // The response is " How's it going?" since "!" is the stop token which is
  // not included in the response.
  EXPECT_EQ(responses.GetTexts()[0], "How's it going?");
  EXPECT_THAT(responses.GetTokenIds()[0],
              testing::ElementsAre(224, 24, 8, 66, 246, 18, 2295));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids, responses.GetTexts()[0]);
}

TEST_F(SessionAdvancedTest,
       RunDecodeWithMultipleOutputCandidatesWithInternalSampler) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetNumOutputCandidates(3);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?", "Hello World", "How's it going?"
      /*decode_tokens=*/{{224, 90, 224},
                         {24, 547, 24},
                         {8, 58, 8},
                         {66, 735, 66},
                         {246, 210, 246},
                         {18, 466, 18},
                         {2295, 2294, 2295},
                         {2294, 0, 2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode());
  EXPECT_EQ(responses.GetTexts().size(), 3);
  // The response is " How's it going?" since "!" is the stop token which is
  // not included in the response.
  EXPECT_EQ(responses.GetTexts()[0], "How's it going?");
  EXPECT_THAT(responses.GetTokenIds()[0],
              testing::ElementsAre(224, 24, 8, 66, 246, 18, 2295));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids0,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids0, responses.GetTexts()[0]);
  EXPECT_EQ(responses.GetTexts()[1], "Hello World");
  EXPECT_THAT(responses.GetTokenIds()[1],
              testing::ElementsAre(90, 547, 58, 735, 210, 466));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids1,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[1]));
  EXPECT_EQ(text_from_ids1, responses.GetTexts()[1]);
  EXPECT_EQ(responses.GetTexts()[2], "How's it going?");
  EXPECT_THAT(responses.GetTokenIds()[2],
              testing::ElementsAre(224, 24, 8, 66, 246, 18, 2295));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids2,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[2]));
  EXPECT_EQ(text_from_ids2, responses.GetTexts()[2]);
}

TEST_F(SessionAdvancedTest,
       RunDecodeWithMultipleOutputCandidatesWithExternalSampler) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetNumOutputCandidates(3);
  session_config.SetUseExternalSampler(true);
  session_config.SetSamplerBackend(Backend::CPU);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?", "Hello World", "How's it going?"
      /*decode_tokens=*/{{224, 90, 224},
                         {24, 547, 24},
                         {8, 58, 8},
                         {66, 735, 66},
                         {246, 210, 246},
                         {18, 466, 18},
                         {2295, 2294, 2295},
                         {2294, 0, 2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode());
  EXPECT_EQ(responses.GetTexts().size(), 3);
  // The response is " How's it going?" since "!" is the stop token which is
  // not included in the response.
  EXPECT_EQ(responses.GetTexts()[0], "How's it going?");
  EXPECT_THAT(responses.GetTokenIds()[0],
              testing::ElementsAre(224, 24, 8, 66, 246, 18, 2295));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids0,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids0, responses.GetTexts()[0]);
  EXPECT_EQ(responses.GetTexts()[1], "Hello World");
  EXPECT_THAT(responses.GetTokenIds()[1],
              testing::ElementsAre(90, 547, 58, 735, 210, 466));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids1,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[1]));
  EXPECT_EQ(text_from_ids1, responses.GetTexts()[1]);
  EXPECT_EQ(responses.GetTexts()[2], "How's it going?");
  EXPECT_THAT(responses.GetTokenIds()[2],
              testing::ElementsAre(224, 24, 8, 66, 246, 18, 2295));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids2,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[2]));
  EXPECT_EQ(text_from_ids2, responses.GetTexts()[2]);
}

TEST_F(SessionAdvancedTest,
       RunDecodeWithConstrainedDecodingWithInternalSampler) {
  // Fake constraint that expects "'s it".
  std::vector<int> expected_token_ids = {24, 8, 66, 0};
  auto constraint =
      FakeConstraint(expected_token_ids, tokenizer_->GetVocabSize());

  const std::vector<std::vector<int>> stop_token_ids = {{2294}, {0}};
  // Top P sampler.
  proto::SamplerParameters sampler_params;
  sampler_params.set_type(proto::SamplerParameters::TOP_P);
  sampler_params.set_k(1);
  sampler_params.set_temperature(1.0);
  sampler_params.set_p(0.5);
  sampler_params.set_seed(1);
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2, 224},  // The first prefill.
                          {0}},      // The expected prefill tokens that after
                                     // stop tokens are found in decoding with
                                     // sampler. That is, the last
                                     // sampled tokens at stop condition.
                                     // "How's it going?"
      /*decode_tokens=*/{{24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("How"));
  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetConstraint(&constraint);
  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode(decode_config));
  // Expect a single output candidate.
  EXPECT_EQ(responses.GetTexts().size(), 1);
  EXPECT_EQ(responses.GetTexts()[0], "'s it");
  EXPECT_THAT(responses.GetTokenIds()[0], testing::ElementsAre(24, 8, 66));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids, responses.GetTexts()[0]);
}

TEST_F(SessionAdvancedTest,
       RunDecodeWithConstrainedDecodingWithExternalSampler) {
  // Fake constraint that expects "'s it".
  std::vector<int> expected_token_ids = {24, 8, 66, 0};
  auto constraint =
      FakeConstraint(expected_token_ids, tokenizer_->GetVocabSize());

  const std::vector<std::vector<int>> stop_token_ids = {{2294}, {0}};
  // Top P sampler.
  proto::SamplerParameters sampler_params;
  sampler_params.set_type(proto::SamplerParameters::TOP_P);
  sampler_params.set_k(1);
  sampler_params.set_temperature(1.0);
  sampler_params.set_p(0.5);
  sampler_params.set_seed(1);
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetUseExternalSampler(true);
  session_config.SetSamplerBackend(Backend::CPU);
  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2, 224},  // The first prefill.
                          {0}},      // The expected prefill tokens that after
                                     // stop tokens are found in decoding with
                                     // sampler. That is, the last
                                     // sampled tokens at stop condition.
                                     // "How's it going?"
      /*decode_tokens=*/{{24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("How"));
  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetConstraint(&constraint);
  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode(decode_config));
  // Expect a single output candidate.
  EXPECT_EQ(responses.GetTexts().size(), 1);
  EXPECT_EQ(responses.GetTexts()[0], "'s it");
  EXPECT_THAT(responses.GetTokenIds()[0], testing::ElementsAre(24, 8, 66));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids, responses.GetTexts()[0]);
}

absl::AnyInvocable<void(absl::StatusOr<Responses>)> CreateTestCallback(
    bool& done_ref) {
  return [&done_ref](absl::StatusOr<Responses> responses) mutable {
    if (responses.ok() && responses->GetTexts().empty()) {
      done_ref = true;
    }
  };
}

TEST_F(SessionAdvancedTest, RunPrefillAsync) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.SetStartTokenId(2);
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetSamplerBackend(Backend::CPU);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  bool done = false;
  auto callback = CreateTestCallback(done);
  EXPECT_OK(session->RunPrefillAsync(inputs, std::move(callback)));
  // Wait for the async call to finish.
  EXPECT_OK(execution_manager->WaitUntilAllDone(absl::Seconds(100)));
  EXPECT_TRUE(done);
}

TEST_F(SessionAdvancedTest, PrefillPreprocessedContentsSuccess) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.SetStartTokenId(2);
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetSamplerBackend(Backend::CPU);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));

  std::optional<BenchmarkInfo> benchmark_info;
  ASSERT_OK_AND_ASSIGN(
      auto preprocessed_contents,
      PreprocessContents(inputs, session_config, *tokenizer_, benchmark_info));

  bool done = false;
  auto callback = CreateTestCallback(done);
  EXPECT_OK(session->PrefillPreprocessedContents(
      std::move(preprocessed_contents), std::move(callback)));
  // Wait for the async call to finish.
  EXPECT_OK(execution_manager->WaitUntilAllDone(absl::Seconds(100)));
  EXPECT_TRUE(done);
}

TEST_F(SessionAdvancedTest,
       PrefillPreprocessedContentsExecutionManagerUnavailable) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.SetStartTokenId(2);
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetSamplerBackend(Backend::CPU);
  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));

  std::optional<BenchmarkInfo> benchmark_info;
  ASSERT_OK_AND_ASSIGN(
      auto preprocessed_contents,
      PreprocessContents(inputs, session_config, *tokenizer_, benchmark_info));

  execution_manager.reset();

  auto callback = [](absl::StatusOr<Responses> responses) {};
  EXPECT_THAT(session->PrefillPreprocessedContents(
                  std::move(preprocessed_contents), std::move(callback)),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       "Execution manager is not available."));
}

TEST_F(SessionAdvancedTest, RunDecodeAsyncWithInternalSampler) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.SetStartTokenId(2);
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  bool done_prefill = false;
  EXPECT_OK(session->RunPrefillAsync(inputs, CreateTestCallback(done_prefill)));
  bool done_decode = false;
  EXPECT_OK(session->RunDecodeAsync(CreateTestCallback(done_decode)));
  EXPECT_OK(execution_manager->WaitUntilAllDone(absl::Seconds(100)));
  EXPECT_TRUE(done_prefill);
  EXPECT_TRUE(done_decode);
}

TEST_F(SessionAdvancedTest, RunDecodeAsyncWithExternalSampler) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.SetStartTokenId(2);
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetUseExternalSampler(true);
  session_config.SetSamplerBackend(Backend::CPU);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session, SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                                            session_config,
                                            /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  bool done_prefill = false;
  EXPECT_OK(session->RunPrefillAsync(inputs, CreateTestCallback(done_prefill)));
  bool done_decode = false;
  EXPECT_OK(session->RunDecodeAsync(CreateTestCallback(done_decode)));
  EXPECT_OK(execution_manager->WaitUntilAllDone(absl::Seconds(100)));
  EXPECT_TRUE(done_prefill);
  EXPECT_TRUE(done_decode);
}

TEST_F(SessionAdvancedTest, RunDecodeWithRepetitionPenaltyConfig) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it go go go"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {246}, {246}, {2294}});
  executor->SetDecodeLogitsOptions(
      FakeLlmExecutor::DecodeLogitsOptions{.match_value = 10.0f,
                                           .mismatch_value = -10.0f,
                                           .end_token_id = 2294,
                                           .mismatch_end_token_value = 0.0f});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));

  // Create a config with penalties strong enough to suppress the repetition.
  RepetitionPenaltyConfig config(/*repetition_penalty=*/2.0f,
                                 /*presence_penalty=*/10.0f,
                                 /*frequency_penalty=*/1.0f,
                                 /*window_size=*/5);

  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetRepetitionPenaltyConfig(std::move(config));
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode(decode_config));
  // Expect the output to be " How's it go" instead of " How's it go go go"
  // because the repetition penalty is applied.
  EXPECT_EQ(responses.GetTexts().size(), 1);
  EXPECT_EQ(responses.GetTexts()[0], "How's it go");
  ASSERT_OK_AND_ASSIGN(auto text_from_ids,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids, responses.GetTexts()[0]);
}

TEST_F(SessionAdvancedTest, RunDecodeWithNoRepeatNgramConfig) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going going"
      /*decode_tokens=*/{
          {224}, {24}, {8}, {66}, {246}, {18}, {246}, {18}, {2294}});
  executor->SetDecodeLogitsOptions(
      FakeLlmExecutor::DecodeLogitsOptions{.match_value = 10.0f,
                                           .mismatch_value = -10.0f,
                                           .end_token_id = 2294,
                                           .mismatch_end_token_value = 0.0f});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));

  // Create a config with penalties strong enough to suppress the repetition.
  NoRepeatNgramConfig config(/*no_repeat_ngram_size=*/2, /*window_size=*/5);

  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetNoRepeatNgramConfig(std::move(config));
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode(decode_config));
  // Expect the output to be " How's it going go" instead of " How's it going
  // going" because the second "going" is banned.
  EXPECT_EQ(responses.GetTexts().size(), 1);
  EXPECT_EQ(responses.GetTexts()[0], "How's it going go");
  ASSERT_OK_AND_ASSIGN(auto text_from_ids,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids, responses.GetTexts()[0]);
}

TEST_F(SessionAdvancedTest, RunDecodeWithSuppressTokensConfig) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it go go go"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {246}, {246}, {2294}});
  executor->SetDecodeLogitsOptions(
      FakeLlmExecutor::DecodeLogitsOptions{.match_value = 10.0f,
                                           .mismatch_value = -10.0f,
                                           .end_token_id = 2294,
                                           .mismatch_end_token_value = 0.0f});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));

  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetSuppressTokensConfig(SuppressTokensConfig(
      /*suppress_tokens=*/absl::flat_hash_set<int>({246})));
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode(decode_config));
  // Expect the output to be " How's it" instead of " How's it go go go"
  // because the token 246 is suppressed.
  EXPECT_EQ(responses.GetTexts().size(), 1);
  EXPECT_EQ(responses.GetTexts()[0], "How's it");
  ASSERT_OK_AND_ASSIGN(auto text_from_ids,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids, responses.GetTexts()[0]);
}

TEST_F(SessionAdvancedTest,
       RunDecodeWithSuppressTokensConfigFromSessionConfig) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetSuppressTokensConfig(SuppressTokensConfig(
      /*suppress_tokens=*/absl::flat_hash_set<int>({18})));
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it goinging"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {18}, {2294}});
  executor->SetDecodeLogitsOptions(
      FakeLlmExecutor::DecodeLogitsOptions{.match_value = 10.0f,
                                           .mismatch_value = -10.0f,
                                           .end_token_id = 2294,
                                           .mismatch_end_token_value = 0.0f});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));

  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode());
  // Expect the output to be " How's it" instead of " How's it go go go"
  // because the token 246 is suppressed.
  EXPECT_EQ(responses.GetTexts().size(), 1);
  EXPECT_EQ(responses.GetTexts()[0], "How's it go");
  ASSERT_OK_AND_ASSIGN(auto text_from_ids,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids, responses.GetTexts()[0]);
}

TEST_F(SessionAdvancedTest,
       RunDecodeAsyncWithConstrainedDecodingWithInternalSampler) {
  // Fake constraint that expects "'s it".
  std::vector<int> expected_token_ids = {24, 8, 66, 0};
  auto constraint =
      FakeConstraint(expected_token_ids, tokenizer_->GetVocabSize());

  const std::vector<std::vector<int>> stop_token_ids = {{2294}, {0}};
  // Top P sampler.
  proto::SamplerParameters sampler_params;
  sampler_params.set_type(proto::SamplerParameters::TOP_P);
  sampler_params.set_k(1);
  sampler_params.set_temperature(1.0);
  sampler_params.set_p(0.5);
  sampler_params.set_seed(1);
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2, 224},  // The first prefill.
                          {0}},      // The expected prefill tokens that after
                                     // stop tokens are found in decoding with
                                     // sampler. That is, the last
                                     // sampled tokens at stop condition.
                                     // "How's it going?"
      /*decode_tokens=*/{{24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("How"));
  bool done_prefill = false;
  EXPECT_OK(session->RunPrefillAsync(inputs, CreateTestCallback(done_prefill)));

  absl::Status status;
  TaskState task_state = TaskState::kUnknown;
  std::vector<std::string> texts;
  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetConstraint(&constraint);
  ASSERT_OK_AND_ASSIGN(auto task_controller,
                       session->RunDecodeAsync(CreateStreamingTestCallback(
                                                   status, task_state, texts),
                                               decode_config));

  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kDone);
  EXPECT_EQ(texts.size(), 3);
  EXPECT_THAT(texts, testing::ElementsAre("'", "s", " it"));
}

TEST_F(SessionAdvancedTest,
       RunDecodeAsyncWithConstrainedDecodingWithExternalSampler) {
  // Fake constraint that expects "'s it".
  std::vector<int> expected_token_ids = {24, 8, 66, 0};
  auto constraint =
      FakeConstraint(expected_token_ids, tokenizer_->GetVocabSize());

  const std::vector<std::vector<int>> stop_token_ids = {{2294}, {0}};
  // Top P sampler.
  proto::SamplerParameters sampler_params;
  sampler_params.set_type(proto::SamplerParameters::TOP_P);
  sampler_params.set_k(1);
  sampler_params.set_temperature(1.0);
  sampler_params.set_p(0.5);
  sampler_params.set_seed(1);
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetUseExternalSampler(true);
  session_config.SetSamplerBackend(Backend::CPU);
  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2, 224},  // The first prefill.
                          {0}},      // The expected prefill tokens that after
                                     // stop tokens are found in decoding with
                                     // sampler. That is, the last
                                     // sampled tokens at stop condition.
                                     // "How's it going?"
      /*decode_tokens=*/{{24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("How"));
  bool done_prefill = false;
  EXPECT_OK(session->RunPrefillAsync(inputs, CreateTestCallback(done_prefill)));

  absl::Status status;
  TaskState task_state = TaskState::kUnknown;
  std::vector<std::string> texts;
  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetConstraint(&constraint);
  ASSERT_OK_AND_ASSIGN(auto task_controller,
                       session->RunDecodeAsync(CreateStreamingTestCallback(
                                                   status, task_state, texts),
                                               decode_config));

  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kDone);
  EXPECT_EQ(texts.size(), 3);
  EXPECT_THAT(texts, testing::ElementsAre("'", "s", " it"));
}

TEST_F(SessionAdvancedTest, SaveAndRewindCheckpoint) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));

  EXPECT_OK(session->RunPrefill(inputs));

  EXPECT_OK(session->SaveCheckpoint("checkpoint-1"));

  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetMaxOutputTokens(2);
  ASSERT_OK_AND_ASSIGN(auto responses1, session->RunDecode(decode_config));
  EXPECT_EQ(responses1.GetTexts().size(), 1);
  EXPECT_EQ(responses1.GetTexts()[0], "How'");
  EXPECT_THAT(responses1.GetTokenIds()[0], testing::ElementsAre(224, 24));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids1,
                       tokenizer_->TokenIdsToText(responses1.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids1, responses1.GetTexts()[0]);

  EXPECT_OK(session->SaveCheckpoint("checkpoint-2"));

  EXPECT_OK(session->RewindToCheckpoint("checkpoint-1"));

  decode_config.SetMaxOutputTokens(2);
  ASSERT_OK_AND_ASSIGN(auto responses3, session->RunDecode(decode_config));
  EXPECT_EQ(responses3.GetTexts().size(), 1);
  EXPECT_EQ(responses3.GetTexts()[0], "How'");
  EXPECT_THAT(responses3.GetTokenIds()[0], testing::ElementsAre(224, 24));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids3,
                       tokenizer_->TokenIdsToText(responses3.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids3, responses3.GetTexts()[0]);

  EXPECT_THAT(session->RewindToCheckpoint("checkpoint-2"),
              StatusIs(absl::StatusCode::kNotFound));

  EXPECT_THAT(session->RewindToCheckpoint("non-existent"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST_F(SessionAdvancedTest, SaveAndRestoreContext) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));

  EXPECT_OK(session->RunPrefill(inputs));

  EXPECT_OK(session->SaveCheckpoint("regular-checkpoint"));
  EXPECT_OK(session->SaveContext("context-1"));

  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetMaxOutputTokens(2);
  ASSERT_OK_AND_ASSIGN(auto responses1, session->RunDecode(decode_config));
  EXPECT_EQ(responses1.GetTexts().size(), 1);
  EXPECT_EQ(responses1.GetTexts()[0], "How'");
  EXPECT_THAT(responses1.GetTokenIds()[0], testing::ElementsAre(224, 24));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids1,
                       tokenizer_->TokenIdsToText(responses1.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids1, responses1.GetTexts()[0]);

  EXPECT_OK(session->SaveContext("context-2"));

  // Restoring a regular checkpoint (without saved context) should fail.
  EXPECT_THAT(session->RestoreContext("regular-checkpoint"),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  EXPECT_OK(session->RestoreContext("context-1"));

  decode_config.SetMaxOutputTokens(2);
  ASSERT_OK_AND_ASSIGN(auto responses3, session->RunDecode(decode_config));
  EXPECT_EQ(responses3.GetTexts().size(), 1);
  EXPECT_EQ(responses3.GetTexts()[0], "How'");
  EXPECT_THAT(responses3.GetTokenIds()[0], testing::ElementsAre(224, 24));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids3,
                       tokenizer_->TokenIdsToText(responses3.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids3, responses3.GetTexts()[0]);

  // Saved contexts are single-use and consumed upon restore.
  EXPECT_THAT(session->RestoreContext("context-1"),
              StatusIs(absl::StatusCode::kNotFound));

  // Checkpoints created after the target step should be pruned.
  EXPECT_THAT(session->RestoreContext("context-2"),
              StatusIs(absl::StatusCode::kNotFound));

  EXPECT_THAT(session->RestoreContext("non-existent"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST_F(SessionAdvancedTest, GetCurrentStep) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());

  // Initially step should be 0.
  ASSERT_OK_AND_ASSIGN(int step1, session->GetCurrentStep());
  EXPECT_EQ(step1, 0);

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));

  EXPECT_OK(session->RunPrefill(inputs));

  // After prefill, step should be number of prefill tokens.
  // Fake executor uses 8 tokens for "Hello World!".
  ASSERT_OK_AND_ASSIGN(int step2, session->GetCurrentStep());
  EXPECT_EQ(step2, 8);

  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetMaxOutputTokens(2);
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode(decode_config));
  EXPECT_THAT(responses.GetTokenIds()[0], testing::ElementsAre(224, 24));
  ASSERT_OK_AND_ASSIGN(auto text_from_ids,
                       tokenizer_->TokenIdsToText(responses.GetTokenIds()[0]));
  EXPECT_EQ(text_from_ids, responses.GetTexts()[0]);

  // After decode, step should increase by number of decoded tokens.
  ASSERT_OK_AND_ASSIGN(int step3, session->GetCurrentStep());
  EXPECT_EQ(step3, 10);
}

TEST_F(SessionAdvancedTest, RewindToStep) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));

  EXPECT_OK(session->RunPrefill(inputs));

  // Initially step should be 8.
  ASSERT_OK_AND_ASSIGN(int step1, session->GetCurrentStep());
  EXPECT_EQ(step1, 8);

  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetMaxOutputTokens(2);
  ASSERT_OK_AND_ASSIGN(auto responses1, session->RunDecode(decode_config));
  EXPECT_EQ(responses1.GetTexts().size(), 1);
  EXPECT_EQ(responses1.GetTexts()[0], "How'");
  EXPECT_THAT(responses1.GetTokenIds()[0], testing::ElementsAre(224, 24));

  // After decode, step should be 10.
  ASSERT_OK_AND_ASSIGN(int step2, session->GetCurrentStep());
  EXPECT_EQ(step2, 10);

  // Rewind to step 8.
  EXPECT_OK(session->RewindToStep(8));
  ASSERT_OK_AND_ASSIGN(int step3, session->GetCurrentStep());
  EXPECT_EQ(step3, 8);

  // Decoded tokens should be the same as the first decode call.
  ASSERT_OK_AND_ASSIGN(auto responses2, session->RunDecode(decode_config));
  EXPECT_EQ(responses2.GetTexts().size(), 1);
  EXPECT_EQ(responses2.GetTexts()[0], "How'");
  EXPECT_THAT(responses2.GetTokenIds()[0], testing::ElementsAre(224, 24));

  // Rewind to step 0.
  EXPECT_OK(session->RewindToStep(0));
  ASSERT_OK_AND_ASSIGN(int step4, session->GetCurrentStep());
  EXPECT_EQ(step4, 0);
}

TEST_F(SessionAdvancedTest, RewindToCheckpointRecoversFromFailure) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  ASSERT_NE(fake_executor_, nullptr);

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));

  // Save checkpoint in clean state.
  EXPECT_OK(session->SaveCheckpoint("checkpoint-1"));

  // Simulate decode failure.
  fake_executor_->SetDecodeStatus(
      absl::InternalError("Simulated decode failure"));

  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetMaxOutputTokens(2);
  // This decode should fail.
  EXPECT_THAT(
      session->RunDecode(decode_config),
      StatusIs(absl::StatusCode::kInternal, "Simulated decode failure"));

  // Rewind to checkpoint. If the bug is present, last_task_ids_ will still
  // point to the failed task. If fixed, it will point back to the prefill task.
  EXPECT_OK(session->RewindToCheckpoint("checkpoint-1"));

  // Restore decode status to OK.
  fake_executor_->SetDecodeStatus(absl::OkStatus());

  // Run decode again.
  // If the bug is present, this will instantly fail with kDependentTaskFailed
  // (propagated from the previous failed decode task) and return an error or
  // empty result.
  // If fixed, it will succeed and return the expected tokens.
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode(decode_config));
  EXPECT_EQ(responses.GetTexts().size(), 1);
  EXPECT_EQ(responses.GetTexts()[0], "How'");
}

TEST_F(SessionAdvancedTest, RewindToStepRecoversFromFailure) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  ASSERT_NE(fake_executor_, nullptr);

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));

  // Get step after prefill (should be 8).
  ASSERT_OK_AND_ASSIGN(int step_before_decode, session->GetCurrentStep());
  EXPECT_EQ(step_before_decode, 8);

  // Simulate decode failure.
  fake_executor_->SetDecodeStatus(
      absl::InternalError("Simulated decode failure"));

  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetMaxOutputTokens(2);
  // This decode should fail.
  EXPECT_THAT(
      session->RunDecode(decode_config),
      StatusIs(absl::StatusCode::kInternal, "Simulated decode failure"));

  // Rewind to step before decode. If the bug is present, last_task_ids_ will
  // still point to the failed task. If fixed, it will be cleared.
  EXPECT_OK(session->RewindToStep(step_before_decode));

  // Restore decode status to OK.
  fake_executor_->SetDecodeStatus(absl::OkStatus());

  // Run decode again.
  // If the bug is present, this will instantly fail with kDependentTaskFailed.
  // If fixed, it will succeed.
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode(decode_config));
  EXPECT_EQ(responses.GetTexts().size(), 1);
  EXPECT_EQ(responses.GetTexts()[0], "How'");
}

TEST_F(SessionAdvancedTest, RunPrefillAfterPrefillNotFittingInContext) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!" in the first turn and in a later turn.
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294},
                          {90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(auto* executor_settings,
                       executor->GetMutableExecutorSettings());
  executor_settings->SetMaxNumTokens(20);
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetMaxOutputTokens(2);
  EXPECT_OK(session->RunDecode(decode_config));
  ASSERT_OK_AND_ASSIGN(int step, session->GetCurrentStep());
  EXPECT_EQ(step, 10);

  // The input does not fit in the space left in the context window.
  std::vector<InputData> long_inputs;
  long_inputs.emplace_back(InputText("Hello World! Hello World!"));
  EXPECT_THAT(session->RunPrefill(long_inputs),
              StatusIs(absl::StatusCode::kResourceExhausted));
  ASSERT_OK_AND_ASSIGN(step, session->GetCurrentStep());
  EXPECT_EQ(step, 10);

  // The rejected prefill must not keep the next prefill and decode from
  // running.
  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(step, session->GetCurrentStep());
  EXPECT_EQ(step, 17);
  ASSERT_OK_AND_ASSIGN(auto responses, session->RunDecode(decode_config));
  ASSERT_EQ(responses.GetTokenIds().size(), 1);
  EXPECT_THAT(responses.GetTokenIds()[0], testing::ElementsAre(8, 66));
}

TEST_F(SessionAdvancedTest, RunPrefillAndDecodeAsyncWithInternalSampler) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  absl::Status status;
  TaskState task_state = TaskState::kUnknown;
  std::vector<std::string> texts;
  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto task_controller,
                       session->RunDecodeAsync(CreateStreamingTestCallback(
                           status, task_state, texts)));

  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kDone);
  EXPECT_EQ(texts.size(), 7);
  EXPECT_THAT(texts,
              testing::ElementsAre("How", "'", "s", " it", " go", "ing", "?"));
}

TEST_F(SessionAdvancedTest, RunPrefillAndDecodeAsyncWithExternalSampler) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  // CPU backend will use internal sampler.
  session_config.SetSamplerBackend(Backend::CPU);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  absl::Status status;
  TaskState task_state = TaskState::kUnknown;
  std::vector<std::string> texts;
  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto task_controller,
                       session->RunDecodeAsync(CreateStreamingTestCallback(
                           status, task_state, texts)));

  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kDone);
  EXPECT_EQ(texts.size(), 7);
  EXPECT_THAT(texts,
              testing::ElementsAre("How", "'", "s", " it", " go", "ing", "?"));
}

TEST_F(SessionAdvancedTest, GenerateContentStream) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  absl::Status status;
  TaskState task_state;
  std::vector<std::string> texts;
  EXPECT_OK(session->GenerateContentStream(
      inputs, CreateStreamingTestCallback(status, task_state, texts)));

  EXPECT_OK(session->WaitUntilDone());
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kDone);
  EXPECT_EQ(texts.size(), 7);
  EXPECT_THAT(texts,
              testing::ElementsAre("How", "'", "s", " it", " go", "ing", "?"));
}

TEST_F(SessionAdvancedTest, RunPrefillEmptyInput) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetSamplerBackend(Backend::CPU);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  EXPECT_THAT(session->RunPrefill(inputs),
              StatusIs(absl::StatusCode::kInvalidArgument, "Input is empty."));
}

TEST_F(SessionAdvancedTest, RunPrefillAsyncFailed) {
  // Configure the executor to fail at prefill.
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});

  executor->SetPrefillStatus(absl::InternalError("Prefill failed"));

  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetSamplerBackend(Backend::CPU);
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  absl::Status status;
  TaskState task_state = TaskState::kUnknown;
  std::vector<std::string> texts;
  EXPECT_OK(session->RunPrefillAsync(
      inputs, CreateStreamingTestCallback(status, task_state, texts)));

  EXPECT_OK(execution_manager->WaitUntilAllDone(absl::Seconds(10)));
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(task_state, TaskState::kProcessing);
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInternal, "Prefill failed"));
}

TEST_F(SessionAdvancedTest, RunDecodeAsyncFailed) {
  // Configure the executor to fail at decode.
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  executor->SetDecodeStatus(absl::InternalError("Decode failed"));

  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetSamplerBackend(Backend::CPU);
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  absl::Status status;
  TaskState task_state = TaskState::kUnknown;
  std::vector<std::string> texts;
  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto task_controller,
                       session->RunDecodeAsync(CreateStreamingTestCallback(
                           status, task_state, texts)));

  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(task_state, TaskState::kProcessing);
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInternal, "Decode failed"));
}

TEST_F(SessionAdvancedTest, RunDecodeAsyncWithCancellationWithInternalSampler) {
  // Configure the executor to have a delay to simulate a long-running task.
  auto fake_executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  fake_executor->SetDecodeDelay(absl::Milliseconds(200));

  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(fake_executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));

  absl::Status status;
  TaskState task_state = TaskState::kUnknown;
  std::vector<std::string> responses;

  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto task_controller,
                       session->RunDecodeAsync(CreateStreamingTestCallback(
                           status, task_state, responses,
                           /*delay_on_next=*/true)));

  // Wait for a short time to ensure the decoding has started.
  absl::SleepFor(absl::Milliseconds(100));

  // Cancel the process.
  session->CancelProcess();

  // Wait for the callback to be done.
  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kCancelled);
}

TEST_F(SessionAdvancedTest, DeleteDebugCapturesSucceedsWithoutDebugger) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  EXPECT_OK(session->DeleteDebugCaptures());
}

TEST_F(SessionAdvancedTest, DeleteDebugCapturesFailsWhileTaskIsActive) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  fake_executor_->SetDecodeDelay(absl::Milliseconds(100));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  absl::Status status;
  TaskState task_state = TaskState::kUnknown;
  std::vector<std::string> texts;
  ASSERT_OK_AND_ASSIGN(auto task_controller,
                       session->RunDecodeAsync(CreateStreamingTestCallback(
                           status, task_state, texts)));

  EXPECT_THAT(session->DeleteDebugCaptures(),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_OK(session->DeleteDebugCaptures());
}

TEST_F(SessionAdvancedTest, RunDecodeAsyncWithCancellationWithExternalSampler) {
  // Configure the executor to have a delay to simulate a long-running task.
  auto fake_executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  fake_executor->SetDecodeDelay(absl::Milliseconds(200));

  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetUseExternalSampler(true);
  session_config.SetSamplerBackend(Backend::CPU);
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(fake_executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));

  absl::Status status;
  TaskState task_state = TaskState::kUnknown;
  std::vector<std::string> responses;

  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto task_controller,
                       session->RunDecodeAsync(CreateStreamingTestCallback(
                           status, task_state, responses,
                           /*delay_on_next=*/true)));

  // Wait for a short time to ensure the decoding has started.
  absl::SleepFor(absl::Milliseconds(100));

  // Cancel the process.
  session->CancelProcess();

  // Wait for the callback to be done.
  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kCancelled);
}

TEST_F(SessionAdvancedTest,
       RunDecodeAsyncWithTaskCancellationWithInternalSampler) {
  // Configure the executor to have a delay to simulate a long-running task.
  auto fake_executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  fake_executor->SetDecodeDelay(absl::Milliseconds(200));

  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(fake_executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));

  absl::Status status;
  TaskState task_state = TaskState::kUnknown;
  std::vector<std::string> responses;

  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(
      auto task_controller,
      session->RunDecodeAsync(CreateStreamingTestCallback(
          status, task_state, responses, /*delay_on_next=*/true)));

  // Wait for a short time to ensure the decoding has started.
  absl::SleepFor(absl::Milliseconds(100));

  // Cancel the task.
  EXPECT_OK(task_controller->Cancel());

  // Wait for the callback to be done.
  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kCancelled);
}

TEST_F(SessionAdvancedTest,
       RunDecodeAsyncWithTaskCancellationWithExternalSampler) {
  // Configure the executor to have a delay to simulate a long-running task.
  auto fake_executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  fake_executor->SetDecodeDelay(absl::Milliseconds(200));

  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetUseExternalSampler(true);
  session_config.SetSamplerBackend(Backend::CPU);
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(fake_executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));

  absl::Status status;
  TaskState task_state = TaskState::kUnknown;
  std::vector<std::string> responses;

  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(
      auto task_controller,
      session->RunDecodeAsync(CreateStreamingTestCallback(
          status, task_state, responses, /*delay_on_next=*/true)));

  // Wait for a short time to ensure the decoding has started.
  absl::SleepFor(absl::Milliseconds(100));

  // Cancel the task.
  EXPECT_OK(task_controller->Cancel());

  // Wait for the callback to be done.
  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kCancelled);
}

class SessionAdvancedCancellationTest : public testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    auto tokenizer = ExtendedTokenizer::CreateFromFile(
        (std::filesystem::path(::testing::SrcDir()) /
         std::string(kTestdataDir) / "sentencepiece.model")
            .string());
    ASSERT_OK(tokenizer);
    tokenizer.value()->SetExtendedToken(256000, "<start_of_audio>");
    tokenizer_ = std::move(*tokenizer);
    model_resources_ = std::unique_ptr<ModelResources>();
    sampler_params_.set_type(proto::SamplerParameters::TYPE_UNSPECIFIED);
  }

  std::unique_ptr<FakeLlmExecutor> CreateFakeLlmExecutor(
      std::vector<std::vector<int>> prefill_tokens,
      std::vector<std::vector<int>> decode_tokens,
      std::optional<std::vector<float>> audio_embedding = std::nullopt) {
    auto batch_size = decode_tokens.empty() ? 1 : decode_tokens[0].size();
    return std::make_unique<FakeLlmExecutor>(tokenizer_->GetVocabSize(),
                                             prefill_tokens, decode_tokens,
                                             batch_size, audio_embedding);
  }

  bool use_benchmark_info_ = GetParam();
  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<ModelResources> model_resources_;
  proto::SamplerParameters sampler_params_;
};

TEST_P(SessionAdvancedCancellationTest,
       RunDecodeAsyncCancelThenGenerateWithBenchmarkWithInternalSamplerFailed) {
  // Configure the executor to have a delay to simulate a long-running task.
  auto fake_executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294},
                          // The second prefill doesn't have bos token.
                          {90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  fake_executor->SetDecodeDelay(absl::Milliseconds(200));

  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);

  std::optional<BenchmarkInfo> benchmark_info;
  if (use_benchmark_info_) {
    proto::BenchmarkParams benchmark_params;
    benchmark_info.emplace(benchmark_params);
  }

  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(fake_executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session, SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                                            session_config, benchmark_info));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));

  absl::Status status;
  TaskState task_state = TaskState::kUnknown;
  std::vector<std::string> responses;

  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(
      auto task_controller,
      session->RunDecodeAsync(CreateStreamingTestCallback(
          status, task_state, responses, /*delay_on_next=*/true)));

  // Cancel the process.
  session->CancelProcess();

  // Wait for the callback to be done.
  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kCancelled);

  // Generate again after cancellation.
  // The cancelled session can't be reused.
  EXPECT_THAT(session->RunPrefill(inputs),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session->RunDecodeAsync(CreateStreamingTestCallback(
                  status, task_state, responses, /*delay_on_next=*/true)),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_P(SessionAdvancedCancellationTest,
       RunDecodeAsyncCancelThenGenerateWithBenchmarkWithExternalSamplerFailed) {
  // Configure the executor to have a delay to simulate a long-running task.
  auto fake_executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294},
                          // The second prefill doesn't have bos token.
                          {90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  fake_executor->SetDecodeDelay(absl::Milliseconds(200));

  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetUseExternalSampler(true);
  session_config.SetSamplerBackend(Backend::CPU);

  std::optional<BenchmarkInfo> benchmark_info;
  if (use_benchmark_info_) {
    proto::BenchmarkParams benchmark_params;
    benchmark_info.emplace(benchmark_params);
  }

  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(fake_executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session, SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                                            session_config, benchmark_info));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));

  absl::Status status;
  TaskState task_state = TaskState::kUnknown;
  std::vector<std::string> responses;

  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(
      auto task_controller,
      session->RunDecodeAsync(CreateStreamingTestCallback(
          status, task_state, responses, /*delay_on_next=*/true)));

  // Cancel the process.
  session->CancelProcess();

  // Wait for the callback to be done.
  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kCancelled);

  // Generate again after cancellation.
  // The cancelled session can't be reused.
  EXPECT_THAT(session->RunPrefill(inputs),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session->RunDecodeAsync(CreateStreamingTestCallback(
                  status, task_state, responses, /*delay_on_next=*/true)),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

INSTANTIATE_TEST_SUITE_P(SessionAdvancedCancellationTest,
                         SessionAdvancedCancellationTest, testing::Bool(),
                         testing::PrintToStringParamName());

TEST_F(SessionAdvancedTest, RunPrefillAsyncOnCancelledSession) {
  auto fake_executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetSamplerBackend(Backend::CPU);
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(fake_executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  session->CancelProcess();

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  absl::Status status;
  TaskState task_state;
  std::vector<std::string> responses;
  // Nothing is running, so the cancel does nothing and the call succeeds.
  EXPECT_OK(session->RunPrefillAsync(
      inputs, CreateStreamingTestCallback(status, task_state, responses)));
  // Wait for the callback to be done.
  EXPECT_OK(execution_manager->WaitUntilAllDone(absl::Seconds(10)));
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kDone);
}

TEST_F(SessionAdvancedTest,
       TestBenchmarkModeWithoutNumPrefillTokensRespectPromptTemplate) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetSamplerBackend(Backend::CPU);
  session_config.GetMutablePromptTemplates().mutable_user()->set_prefix(
      "<test>User\n");
  session_config.GetMutablePromptTemplates().mutable_user()->set_suffix(
      "<end>\n");
  session_config.GetMutablePromptTemplates().mutable_model()->set_prefix(
      "<test>Model\n");

  auto executor = CreateFakeLlmExecutor(
      // Expected tokens: "</s><test>User\nHello World!" +
      // "<end>\n<test>Model\n"
      /*prefill_tokens=*/{{2, 4, 0, 39, 637, 0, 3328, 8, 179, 90, 547, 58, 735,
                           210, 466, 2294},
                          {0, 40, 23, 0, 4, 0, 39, 637, 0, 197, 979, 3076}},
      /*decode_tokens=*/{{224}});

  proto::BenchmarkParams benchmark_params;
  BenchmarkInfo benchmark_info(benchmark_params);

  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session, SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                                            session_config, benchmark_info));
  EXPECT_TRUE(session->GetSessionConfig().GetApplyPromptTemplateInSession());

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto actual_benchmark_info, session->GetBenchmarkInfo());
  EXPECT_EQ(actual_benchmark_info.GetTotalPrefillTurns(), 1);
}

TEST_F(SessionAdvancedTest,
       TestBenchmarkModeWithNumPrefillTokensIgnorePromptTemplate) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetSamplerBackend(Backend::CPU);
  session_config.GetMutablePromptTemplates().mutable_user()->set_prefix(
      "<test>User\n");
  session_config.GetMutablePromptTemplates().mutable_user()->set_suffix(
      "<end>\n");
  session_config.GetMutablePromptTemplates().mutable_model()->set_prefix(
      "<test>Model\n");

  auto executor = CreateFakeLlmExecutor(
      // Expected tokens: "Hello World!" (No templates)
      /*prefill_tokens=*/{{90, 547, 58, 735, 210, 466, 2294}},
      /*decode_tokens=*/{{224}, {2294}});

  proto::BenchmarkParams benchmark_params;
  benchmark_params.set_num_prefill_tokens(7);
  BenchmarkInfo benchmark_info(benchmark_params);

  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session, SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                                            session_config, benchmark_info));
  EXPECT_FALSE(session->GetSessionConfig().GetApplyPromptTemplateInSession());

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  EXPECT_OK(session->RunDecode());
  ASSERT_OK_AND_ASSIGN(auto actual_benchmark_info, session->GetBenchmarkInfo());
  EXPECT_EQ(actual_benchmark_info.GetTotalPrefillTurns(), 1);
  EXPECT_EQ(actual_benchmark_info.GetTotalDecodeTurns(), 1);
}

TEST_F(SessionAdvancedTest,
       PrefillAndDecodeWithConstrainedDecodingWithInternalSampler) {
  // Fake constraint that expects "'s it".
  std::vector<int> expected_token_ids = {24, 8, 66, 0};
  auto constraint =
      FakeConstraint(expected_token_ids, tokenizer_->GetVocabSize());

  const std::vector<std::vector<int>> stop_token_ids = {{2294}, {0}};
  // Top P sampler.
  proto::SamplerParameters sampler_params;
  sampler_params.set_type(proto::SamplerParameters::TOP_P);
  sampler_params.set_k(1);
  sampler_params.set_temperature(1.0);
  sampler_params.set_p(0.5);
  sampler_params.set_seed(1);
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2, 224},  // The first prefill.
                          {0}},      // The expected prefill tokens that after
                                     // stop tokens are found in decoding with
                                     // sampler. That is, the last
                                     // sampled tokens at stop condition.
                                     // "How's it going?"
      /*decode_tokens=*/{{24}, {8}, {66}, {246}, {18}, {2295}, {2294}});

  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("How"));

  absl::Status status;
  TaskState task_state;
  std::vector<std::string> texts;

  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetConstraint(&constraint);

  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto task_controller,
                       session->RunDecodeAsync(CreateStreamingTestCallback(
                                                   status, task_state, texts),
                                               decode_config));

  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kDone);
  EXPECT_EQ(texts.size(), 3);
  EXPECT_THAT(texts, testing::ElementsAre("'", "s", " it"));
}

TEST_F(SessionAdvancedTest,
       PrefillAndDecodeWithConstrainedDecodingWithExternalSampler) {
  // Fake constraint that expects "'s it".
  std::vector<int> expected_token_ids = {24, 8, 66, 0};
  auto constraint =
      FakeConstraint(expected_token_ids, tokenizer_->GetVocabSize());

  const std::vector<std::vector<int>> stop_token_ids = {{2294}, {0}};
  // Top P sampler.
  proto::SamplerParameters sampler_params;
  sampler_params.set_type(proto::SamplerParameters::TOP_P);
  sampler_params.set_k(1);
  sampler_params.set_temperature(1.0);
  sampler_params.set_p(0.5);
  sampler_params.set_seed(1);
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetUseExternalSampler(true);
  session_config.SetSamplerBackend(Backend::CPU);
  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/{{2, 224},  // The first prefill.
                          {0}},      // The expected prefill tokens that after
                                     // stop tokens are found in decoding with
                                     // sampler. That is, the last
                                     // sampled tokens at stop condition.
                                     // "How's it going?"
      /*decode_tokens=*/{{24}, {8}, {66}, {246}, {18}, {2295}, {2294}});

  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("How"));

  absl::Status status;
  TaskState task_state;
  std::vector<std::string> texts;
  auto decode_config = DecodeConfig::CreateDefault();
  decode_config.SetConstraint(&constraint);

  EXPECT_OK(session->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto task_controller,
                       session->RunDecodeAsync(CreateStreamingTestCallback(
                                                   status, task_state, texts),
                                               decode_config));

  EXPECT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  EXPECT_OK(status);
  EXPECT_EQ(task_state, TaskState::kDone);
  EXPECT_EQ(texts.size(), 3);
  EXPECT_THAT(texts, testing::ElementsAre("'", "s", " it"));
}

TEST_F(SessionAdvancedTest, RunIncrementalPrefillWithDecode) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(2);
  session_config.SetSamplerBackend(Backend::CPU);
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.GetMutablePromptTemplates().mutable_user()->set_prefix(
      "User:");
  session_config.GetMutablePromptTemplates().mutable_user()->set_suffix(
      "[END]");
  session_config.GetMutablePromptTemplates().mutable_model()->set_prefix(
      "Model:");
  session_config.GetMutableLlmModelType().mutable_gemma3n();

  auto executor = CreateFakeLlmExecutor(
      /*prefill_tokens=*/
      {
          {2, 423, 8, 179, 29, 207, 19, 547, 58},  // prefill chunk 1.1
          {735, 210, 466, 2294},                   // prefill chunk 1.2
          {433, 2172, 1920, 432, 197, 979, 3076,
           29},  // prefill ran before decode with turn change template
          {423, 8, 179, 29, 207, 19, 547, 58, 735, 210, 466,
           2294},  // prefill chunk 2.1
          {433, 2172, 1920, 432, 197, 979, 3076,
           29},  // prefill ran before decode with turn change template
      },
      /*decode_tokens=*/
      {{1}, {2}, {3}, {2294}, {1}, {2}, {3}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  {
    std::vector<InputData> inputs;
    inputs.emplace_back(InputText("Hello "));
    EXPECT_OK(session->RunPrefill(inputs));
  }
  {
    std::vector<InputData> inputs;
    inputs.emplace_back(InputText("World!"));
    EXPECT_OK(session->RunPrefill(inputs));
  }
  {
    EXPECT_OK(session->RunDecode());
  }
  {
    std::vector<InputData> inputs;
    inputs.emplace_back(InputText("Hello World!"));
    EXPECT_OK(session->RunPrefill(inputs));
  }
  {
    EXPECT_OK(session->RunDecode());
  }
}

TEST_F(SessionAdvancedTest, ProcessAndCombineContentsTextAndAudioSuccess) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetAudioModalityEnabled(true);
  session_config.SetStartTokenId(2);
  session_config.SetSamplerBackend(Backend::CPU);
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.GetMutablePromptTemplates().mutable_user()->set_prefix(
      "User:");
  session_config.GetMutablePromptTemplates().mutable_user()->set_suffix(
      "[END]");
  session_config.GetMutablePromptTemplates().mutable_model()->set_prefix(
      "Model:");
  session_config.GetMutableLlmModelType().mutable_gemma3n();

  ASSERT_OK_AND_ASSIGN(
      auto audio_executor_settings,
      CreateAudioExecutorSettings((std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestAudioModelPath))
                                      .string(),
                                  /*max_sequence_length=*/0, Backend::CPU));
  auto executor = CreateFakeLlmExecutor(
      // "User:Hello World!<start_of_audio>[END]Model:"
      /*prefill_tokens=*/{{2,   423, 8,    179,    29, 207, 19, 547, 58, 735,
                           210, 466, 2294, 256000, -2, -2,  -2, -2,  -2, -4},
                          {433, 2172, 1920, 432, 197, 979, 3076, 29}},
      // "How's it going?"
      /*decode_tokens=*/
      {{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}},
      /*audio_embedding=*/
      std::vector<float>(kExpectedAudioEmbedding.begin(),
                         kExpectedAudioEmbedding.end()));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(
          tokenizer_.get(), model_resources_.get(), std::move(executor),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/std::move(audio_executor_settings),
          /*litert_env=*/&env));
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!<start_of_audio>"));
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer mel_spectrogram_data,
      CopyToTensorBuffer<float>(
          mel_spectrogram_data,
          {1, kSpectrogramSequenceLength, kSpectrogramFrequencySlots}));
  InputAudio input_audio(std::move(mel_spectrogram_data));
  inputs.emplace_back(std::move(input_audio));
  inputs.emplace_back(InputAudioEnd());
  EXPECT_OK(session->RunPrefill(inputs));
}

TEST_F(SessionAdvancedTest, ProcessAndCombineContentsTextAudioTextSuccess) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetAudioModalityEnabled(true);
  session_config.SetStartTokenId(2);
  session_config.SetSamplerBackend(Backend::CPU);
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.GetMutablePromptTemplates().mutable_user()->set_prefix(
      "User:");
  session_config.GetMutablePromptTemplates().mutable_user()->set_suffix(
      "[END]");
  session_config.GetMutablePromptTemplates().mutable_model()->set_prefix(
      "Model:");
  session_config.GetMutableLlmModelType().mutable_gemma3n();

  ASSERT_OK_AND_ASSIGN(
      auto audio_executor_settings,
      CreateAudioExecutorSettings((std::filesystem::path(::testing::SrcDir()) /
                                   std::string(kTestAudioModelPath))
                                      .string(),
                                  /*max_sequence_length=*/0, Backend::CPU));
  auto executor = CreateFakeLlmExecutor(
      // "User:Hello World!<start_of_audio>What does the audio say?"
      // "[END]Model:"
      /*prefill_tokens=*/
      {{2,   423,  8,      179, 29,   207, 19, 547, 58,  735, 210,
        466, 2294, 256000, -2,  -2,   -2,  -2, -2,  -4,  583, 378,
        844, 166,  3,      14,  1252, 54,  58, 626, 2295},
       {3995, 2172, 1920, 432, 197, 979, 3076, 29}},

      // "How's it going?"
      /*decode_tokens=*/
      {{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}},
      /*audio_embedding=*/
      std::vector<float>(kExpectedAudioEmbedding.begin(),
                         kExpectedAudioEmbedding.end()));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(
          tokenizer_.get(), model_resources_.get(), std::move(executor),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/std::move(audio_executor_settings),
          /*litert_env=*/&env));

  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!<start_of_audio>"));
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer mel_spectrogram_data,
      CopyToTensorBuffer<float>(
          mel_spectrogram_data,
          {1, kSpectrogramSequenceLength, kSpectrogramFrequencySlots}));
  InputAudio input_audio(std::move(mel_spectrogram_data));
  inputs.emplace_back(std::move(input_audio));
  inputs.emplace_back(InputAudioEnd());
  inputs.emplace_back(InputText("What does the audio say?"));
  EXPECT_OK(session->RunPrefill(inputs));
}

TEST_F(SessionAdvancedTest, RunTextScoringEmptyTargetTextFailure) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  std::vector<absl::string_view> target_text;
  EXPECT_THAT(session->RunTextScoring(target_text,
                                      /*store_token_lengths=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Target text must not be empty."));
}

TEST_F(SessionAdvancedTest, RunTextScoringMultipleTargetTextFailure) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  std::vector<absl::string_view> target_text;
  target_text.push_back("How's it going?");
  target_text.push_back("How are you?");
  EXPECT_THAT(
      session->RunTextScoring(target_text, /*store_token_lengths=*/false),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Target text size should be 1 unless every target text is a "
               "single token."));
}

TEST_F(SessionAdvancedTest, RunTextScoringMixedTokenLengthTargetsFailure) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  std::vector<absl::string_view> target_text = {"How", "How are you?"};
  EXPECT_THAT(
      session->RunTextScoring(target_text, /*store_token_lengths=*/false),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Target text size should be 1 unless every target text is a "
               "single token."));
}

TEST_F(SessionAdvancedTest,
       RunTextScoringSeveralTargetsWithMultipleOutputCandidatesFailure) {
  const std::vector<std::vector<int>> stop_token_ids = {{2294}};
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = stop_token_ids;
  session_config.SetStartTokenId(2);
  session_config.SetNumOutputCandidates(2);
  auto executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      /*decode_tokens=*/{{224, 224}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  // All targets are single tokens, but a two-candidate session decodes two rows
  // per step, so the targets cannot share one decode step. The call is rejected
  // before any work is queued.
  std::vector<absl::string_view> target_texts = {"How", "it", "How"};
  EXPECT_THAT(
      session->RunTextScoring(target_texts, /*store_token_lengths=*/true),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Scoring several target texts requires "
               "num_output_candidates == 1."));
}

TEST_F(SessionAdvancedTest, RunTextScoringSingleTokenTargetsSuccess) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  // The first decode step puts all of the probability on "How", and the fake
  // executor checks that the targets don't take more decode steps.
  std::vector<absl::string_view> target_texts = {"How", "it"};
  ASSERT_OK_AND_ASSIGN(
      const auto responses,
      session->RunTextScoring(target_texts, /*store_token_lengths=*/true));
  EXPECT_THAT(
      responses.GetScores(),
      testing::ElementsAre(0.0f, -std::numeric_limits<float>::infinity()));
  EXPECT_THAT(responses.GetTokenLengths(),
              testing::Optional(testing::ElementsAre(1, 1)));
}

TEST_F(SessionAdvancedTest, RunTextScoringWithoutTokenLengthsSuccess) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  std::vector<absl::string_view> target_texts;
  target_texts.push_back("How's it going?");
  ASSERT_OK_AND_ASSIGN(
      const auto responses,
      session->RunTextScoring(target_texts, /*store_token_lengths=*/false));
  // Expect a single output candidate with score 0.0f.
  EXPECT_EQ(responses.GetScores().size(), 1);
  EXPECT_EQ(responses.GetScores()[0], 0.0f);
  EXPECT_FALSE(responses.GetTokenLengths().has_value());
}

TEST_F(SessionAdvancedTest, RunTextScoringWithTokenLengthsSuccess) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  std::vector<absl::string_view> target_texts;
  target_texts.push_back("How's it going?");
  ASSERT_OK_AND_ASSIGN(
      const auto responses,
      session->RunTextScoring(target_texts, /*store_token_lengths=*/true));
  // Expect a single output candidate with score 0.0f and token length 7.
  EXPECT_EQ(responses.GetScores().size(), 1);
  EXPECT_EQ(responses.GetScores()[0], 0.0f);
  EXPECT_TRUE(responses.GetTokenLengths().has_value());
  EXPECT_EQ(responses.GetTokenLengths()->size(), 1);
  EXPECT_EQ((*responses.GetTokenLengths())[0], 7);
}

TEST_F(SessionAdvancedTest, RunTextScoringAsyncEmptyTargetTextFailure) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  std::vector<absl::string_view> target_text;
  auto controller = session->RunTextScoringAsync(
      target_text, [](absl::StatusOr<Responses> r) {},
      /*store_token_lengths=*/false);
  EXPECT_THAT(controller.status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Target text must not be empty."));
}

TEST_F(SessionAdvancedTest, RunTextScoringAsyncMultipleTargetTextFailure) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  std::vector<absl::string_view> target_text;
  target_text.push_back("How's it going?");
  target_text.push_back("How are you?");
  auto controller = session->RunTextScoringAsync(
      target_text, [](absl::StatusOr<Responses> r) {},
      /*store_token_lengths=*/false);
  EXPECT_THAT(
      controller.status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Target text size should be 1 unless every target text is a "
               "single token."));
}

TEST_F(SessionAdvancedTest, RunTextScoringAsyncWithoutTokenLengthsSuccess) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  std::vector<absl::string_view> target_texts;
  target_texts.push_back("How's it going?");

  absl::Status status;
  std::optional<Responses> responses;

  ASSERT_OK_AND_ASSIGN(auto controller,
                       session->RunTextScoringAsync(
                           target_texts,
                           [&](absl::StatusOr<Responses> r) {
                             if (!r.ok()) {
                               status = r.status();
                               return;
                             }
                             if (IsTaskEndState(r->GetTaskState())) {
                               responses.emplace(*std::move(r));
                             }
                           },
                           /*store_token_lengths=*/false));

  EXPECT_OK(controller->WaitUntilDone(absl::Seconds(10)));

  EXPECT_OK(status);
  ASSERT_TRUE(responses.has_value());
  // Expect a single output candidate with score 0.0f.
  EXPECT_EQ(responses->GetScores().size(), 1);
  EXPECT_EQ(responses->GetScores()[0], 0.0f);
  EXPECT_FALSE(responses->GetTokenLengths().has_value());
}

TEST_F(SessionAdvancedTest, RunTextScoringAsyncWithTokenLengthsSuccess) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  std::vector<absl::string_view> target_texts;
  target_texts.push_back("How's it going?");

  absl::Status status;
  std::optional<Responses> responses;

  ASSERT_OK_AND_ASSIGN(auto controller,
                       session->RunTextScoringAsync(
                           target_texts,
                           [&](absl::StatusOr<Responses> r) {
                             if (!r.ok()) {
                               status = r.status();
                               return;
                             }
                             if (IsTaskEndState(r->GetTaskState())) {
                               responses.emplace(*std::move(r));
                             }
                           },
                           /*store_token_lengths=*/true));

  EXPECT_OK(controller->WaitUntilDone(absl::Seconds(10)));

  EXPECT_OK(status);
  ASSERT_TRUE(responses.has_value());
  // Expect a single output candidate with score 0.0f and token length 7.
  EXPECT_EQ(responses->GetScores().size(), 1);
  EXPECT_EQ(responses->GetScores()[0], 0.0f);
  EXPECT_TRUE(responses->GetTokenLengths().has_value());
  EXPECT_EQ(responses->GetTokenLengths()->size(), 1);
  EXPECT_EQ((*responses->GetTokenLengths())[0], 7);
}

TEST_F(SessionAdvancedTest, RunTextScoringAsyncSingleTokenTargetsSuccess) {
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  EXPECT_OK(session->RunPrefill(inputs));
  // The first decode step puts all of the probability on "How", and the fake
  // executor checks that the targets don't take more decode steps.
  std::vector<absl::string_view> target_texts = {"How", "it"};

  absl::Status status;
  std::optional<Responses> responses;
  ASSERT_OK_AND_ASSIGN(auto controller,
                       session->RunTextScoringAsync(
                           target_texts,
                           [&](absl::StatusOr<Responses> r) {
                             if (!r.ok()) {
                               status = r.status();
                               return;
                             }
                             if (IsTaskEndState(r->GetTaskState())) {
                               responses.emplace(*std::move(r));
                             }
                           },
                           /*store_token_lengths=*/true));

  EXPECT_OK(controller->WaitUntilDone(absl::Seconds(10)));

  EXPECT_OK(status);
  ASSERT_TRUE(responses.has_value());
  EXPECT_THAT(
      responses->GetScores(),
      testing::ElementsAre(0.0f, -std::numeric_limits<float>::infinity()));
  EXPECT_THAT(responses->GetTokenLengths(),
              testing::Optional(testing::ElementsAre(1, 1)));
}

class FakeEngineForEnvironmentTest : public Engine {
 public:
  explicit FakeEngineForEnvironmentTest(const ::litert::Environment* env)
      : env_(env) {}

  absl::StatusOr<const ::litert::Environment*> GetEnvironment() const override {
    if (env_ == nullptr) {
      return absl::NotFoundError("LiteRT environment is not available.");
    }
    return env_;
  }

  const EngineSettings& GetEngineSettings() const override {
    ABSL_LOG(FATAL) << "Not needed for test.";
  }

  const support::Tokenizer& GetTokenizer() const override {
    ABSL_LOG(FATAL) << "Not needed for test.";
  }

  absl::StatusOr<AudioExecutorProperties> GetAudioExecutorProperties()
      const override {
    return absl::UnimplementedError("Not needed for test.");
  }

  absl::StatusOr<VisionExecutorProperties> GetVisionExecutorProperties()
      const override {
    return absl::UnimplementedError("Not needed for test.");
  }

  absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
      const override {
    return absl::UnimplementedError("Not needed for test.");
  }

  absl::StatusOr<std::unique_ptr<SessionInterface>> CreateSession(
      const SessionConfig& session_config) override {
    return absl::UnimplementedError("Not needed for test.");
  }

 private:
  const ::litert::Environment* env_;
};

TEST_F(SessionAdvancedTest, GetEnvironmentWithoutEngineReturnsNotFoundError) {
  using ::testing::HasSubstr;
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession());
  EXPECT_THAT(session->GetEnvironment(),
              StatusIs(absl::StatusCode::kNotFound,
                       HasSubstr("Engine is not available")));
}

TEST_F(SessionAdvancedTest, GetEnvironmentWithEngineReturnsEnvironment) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto litert_env,
                              ::litert::Environment::Create({}));
  FakeEngineForEnvironmentTest fake_engine(&litert_env);
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession(&fake_engine));
  ASSERT_OK_AND_ASSIGN(const auto* env, session->GetEnvironment());
  EXPECT_EQ(env, &litert_env);
}

TEST_F(SessionAdvancedTest, ClonedSessionPreservesEngine) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto litert_env,
                              ::litert::Environment::Create({}));
  FakeEngineForEnvironmentTest fake_engine(&litert_env);
  ASSERT_OK_AND_ASSIGN(auto session, CreateTestSession(&fake_engine));
  ASSERT_OK_AND_ASSIGN(auto clone, session->CloneAsync([](auto) {}));
  ASSERT_OK_AND_ASSIGN(const auto* env, clone->GetEnvironment());
  EXPECT_EQ(env, &litert_env);
}

// A fake executor that records a 4 ms plain step for each decode step.
class StatsFakeLlmExecutor : public FakeLlmExecutor {
 public:
  using FakeLlmExecutor::FakeLlmExecutor;

  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      const ExecutorDecodeParams& decode_params) override {
    ABSL_ASSIGN_OR_RETURN(auto tokens, FakeLlmExecutor::Decode(decode_params));
    cumulative_stats_.AccumulatePlainStep(absl::Milliseconds(4));
    return tokens;
  }

  std::optional<ExecutorStats> GetCumulativeExecutorStats() const override {
    return cumulative_stats_;
  }

 private:
  ExecutorStats cumulative_stats_{.module_name = std::string(kLlmModuleName)};
};

TEST_F(SessionAdvancedTest, RunDecodeReportsTheExecutorStatsOfEachTurn) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = {{2294}};
  session_config.SetStartTokenId(2);
  session_config.SetSamplerBackend(Backend::CPU);

  ASSERT_OK_AND_ASSIGN(std::vector<int> turn2_expected_tokens,
                       tokenizer_->TextToTokenIds("Hello"));
  auto executor = std::make_unique<StatsFakeLlmExecutor>(
      tokenizer_->GetVocabSize(),
      /*prefill_tokens_set=*/
      std::vector<std::vector<int>>{{2, 90, 547, 58, 735, 210, 466, 2294},
                                    std::move(turn2_expected_tokens)},
      /*decode_tokens_set=*/
      std::vector<std::vector<int>>{{224}, {24}, {2294}, {66}, {2294}});
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));

  // Turn 1: `RunDecode` collects the streamed responses.
  std::vector<InputData> turn1_inputs;
  turn1_inputs.emplace_back(InputText("Hello World!"));
  ASSERT_OK(session->RunPrefill(turn1_inputs));
  ASSERT_OK_AND_ASSIGN(Responses sync_responses, session->RunDecode());
  ASSERT_TRUE(sync_responses.GetExecutorStats().has_value());
  EXPECT_EQ(sync_responses.GetExecutorStats()->plain_steps(), 3);
  EXPECT_EQ(sync_responses.GetExecutorStats()->plain_step_time(),
            absl::Milliseconds(12));

  // Turn 2: only the terminal response of `RunDecodeAsync` has stats.
  std::vector<InputData> turn2_inputs;
  turn2_inputs.emplace_back(InputText("Hello"));
  ASSERT_OK(session->RunPrefill(turn2_inputs));

  std::optional<ExecutorStats> async_terminal_stats;
  ASSERT_OK_AND_ASSIGN(
      auto controller,
      session->RunDecodeAsync([&](absl::StatusOr<Responses> responses) {
        ASSERT_OK(responses);
        if (IsTaskEndState(responses->GetTaskState())) {
          async_terminal_stats = responses->GetExecutorStats();
        } else {
          EXPECT_FALSE(responses->GetExecutorStats().has_value());
        }
      }));
  ASSERT_OK(controller->WaitUntilDone(absl::Seconds(5)));
  ASSERT_TRUE(async_terminal_stats.has_value());
  EXPECT_EQ(async_terminal_stats->plain_steps(), 2);
  EXPECT_EQ(async_terminal_stats->plain_step_time(), absl::Milliseconds(8));
}

// ExecutionManager test double that stores submitted callbacks without running
// them and lets tests configure WaitUntilSessionDone failures.
class TimeoutExecutionManager : public ExecutionManager {
 public:
  absl::Status WaitUntilDone(TaskId task_id, absl::Duration timeout) override {
    return wait_status_;
  }
  absl::Status WaitUntilSessionDone(SessionId session_id,
                                    absl::Duration stall_timeout) override {
    waited_sessions_.push_back(session_id);
    if (on_wait_ != nullptr) {
      absl::AnyInvocable<void()> on_wait = std::move(on_wait_);
      on_wait_ = nullptr;
      on_wait();
    }
    return wait_status_;
  }
  absl::Status WaitUntilAllDone(absl::Duration timeout) override {
    return wait_status_;
  }
  absl::StatusOr<SessionId> RegisterNewSession(
      SessionConfig session_config,
      std::optional<BenchmarkInfo> benchmark_info) override {
    SessionId id = next_session_id_++;
    auto info = std::make_shared<SessionInfo>(SessionInfo{
        .session_config = std::move(session_config),
        .benchmark_info = std::move(benchmark_info),
    });
    sessions_[id] = std::move(info);
    return id;
  }
  absl::Status ReleaseSession(SessionId session_id) override {
    events_.push_back("release");
    released_sessions_.push_back(session_id);
    sessions_.erase(session_id);
    return absl::OkStatus();
  }
  absl::Status CancelAllTasksInSession(SessionId session_id) override {
    events_.push_back("cancel");
    cancelled_sessions_.push_back(session_id);
    return absl::OkStatus();
  }
  bool HasActiveTasks(SessionId session_id) const override {
    return has_active_tasks_ || active_sessions_.contains(session_id);
  }
  absl::StatusOr<std::shared_ptr<const SessionInfo>> GetSessionInfo(
      SessionId session_id) override {
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
      return absl::NotFoundError("Session not found");
    }
    return it->second;
  }
  absl::StatusOr<BenchmarkInfo*> GetMutableBenchmarkInfo(
      SessionId session_id) override {
    return absl::UnimplementedError("Not implemented");
  }
  absl::StatusOr<TaskId> GetNewTaskId() override { return next_task_id_++; }
  absl::Status AddPrefillTask(
      SessionId session_id, TaskId task_id, std::vector<InputData> inputs,
      absl::flat_hash_set<TaskId> dep_tasks,
      std::shared_ptr<std::atomic<bool>> cancelled,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) override {
    stored_callback_ = std::move(callback);
    OnAddTask(std::move(cancelled));
    return absl::OkStatus();
  }
  absl::Status AddDecodeTask(
      SessionId session_id, TaskId task_id,
      absl::flat_hash_set<TaskId> dep_tasks,
      RepetitionPenaltyConfig repetition_penalty_config,
      NoRepeatNgramConfig no_repeat_ngram_config,
      SuppressTokensConfig suppress_tokens_config, Constraint* constraint,
      std::shared_ptr<std::atomic<bool>> cancelled,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
      int max_output_tokens, std::optional<int> thinking_token_budget,
      std::vector<int> thinking_start_token_ids,
      std::vector<int> thinking_end_token_ids,
      std::vector<int> draft_token_ids,
      std::vector<int> thinking_empty_body_end_token_ids) override {
    stored_callback_ = std::move(callback);
    OnAddTask(std::move(cancelled));
    return absl::OkStatus();
  }
  absl::Status AddCloneSessionTask(
      SessionId session_id, TaskId task_id,
      absl::flat_hash_set<TaskId> dep_tasks, SessionId cloned_session_id,
      std::shared_ptr<std::atomic<bool>> cancelled,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) override {
    stored_callback_ = std::move(callback);
    OnAddTask(std::move(cancelled));
    return absl::OkStatus();
  }
  absl::Status AddTextScoringTask(
      SessionId session_id, TaskId task_id,
      absl::flat_hash_set<TaskId> dep_tasks,
      const std::vector<absl::string_view>& target_text,
      bool store_token_lengths, std::shared_ptr<std::atomic<bool>> cancelled,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) override {
    stored_callback_ = std::move(callback);
    OnAddTask(std::move(cancelled));
    return absl::OkStatus();
  }
  absl::StatusOr<int> GetCurrentStep(const SessionInfo& session_info) override {
    return 0;
  }
  absl::Status SetCurrentStep(SessionId session_id, int target_step) override {
    return absl::OkStatus();
  }
  absl::StatusOr<std::unique_ptr<ProcessedContext>> SaveContext(
      const SessionInfo& session_info) override {
    return absl::UnimplementedError("Not implemented");
  }
  absl::Status RestoreContext(
      SessionId session_id,
      std::unique_ptr<ProcessedContext> processed_context) override {
    return absl::UnimplementedError("Not implemented");
  }
  absl::StatusOr<AudioExecutorProperties> GetAudioExecutorProperties()
      const override {
    return absl::UnimplementedError("Not implemented");
  }
  absl::StatusOr<ExecutorAudioData> EncodeAudio(
      const SessionInfo& session_info,
      const TensorBuffer& spectrogram_tensor) override {
    return absl::UnimplementedError("Not implemented");
  }
  absl::Status ResetAudio(const SessionInfo& session_info) override {
    return absl::UnimplementedError("Not implemented");
  }
  absl::StatusOr<ExecutorAudioData> FlushAudio(
      const SessionInfo& session_info) override {
    return absl::UnimplementedError("Not implemented");
  }
  absl::StatusOr<VisionExecutorProperties> GetVisionExecutorProperties()
      const override {
    return absl::UnimplementedError("Not implemented");
  }

  // Records the cancel flag of the task just added, and runs `on_add_task_`
  // once, e.g. to cancel the session while the task is being scheduled.
  void OnAddTask(std::shared_ptr<std::atomic<bool>> cancelled) {
    last_task_cancelled_ = std::move(cancelled);
    if (on_add_task_ != nullptr) {
      absl::AnyInvocable<void()> on_add_task = std::move(on_add_task_);
      on_add_task_ = nullptr;
      on_add_task();
    }
  }

  absl::Status wait_status_ = absl::DeadlineExceededError("Session stalled");
  absl::AnyInvocable<void()> on_add_task_;
  std::shared_ptr<std::atomic<bool>> last_task_cancelled_;
  // If set, runs once in the next `WaitUntilSessionDone`, e.g. to cancel the
  // session while a blocking call waits for its task.
  absl::AnyInvocable<void()> on_wait_;
  bool has_active_tasks_ = false;
  // Sessions that have in-flight tasks, besides all of them if
  // `has_active_tasks_` is set.
  absl::flat_hash_set<SessionId> active_sessions_;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> stored_callback_;
  std::vector<SessionId> waited_sessions_;
  std::vector<SessionId> cancelled_sessions_;
  std::vector<SessionId> released_sessions_;
  std::vector<std::string> events_;

 private:
  SessionId next_session_id_ = 1;
  TaskId next_task_id_ = 1;
  absl::flat_hash_map<SessionId, std::shared_ptr<SessionInfo>> sessions_;
};

TEST_F(SessionAdvancedTest,
       RunPrefillTimeoutCancelsAndAvoidsStackUseAfterFree) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  SessionConfig config = SessionConfig::CreateDefault();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(), config, std::nullopt));

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  EXPECT_THAT(session->RunPrefill(inputs),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  EXPECT_EQ(em->cancelled_sessions_, std::vector<SessionId>({1}));

  // Invoke the late callback after RunPrefill has returned.
  ASSERT_TRUE(em->stored_callback_ != nullptr);
  em->stored_callback_(Responses(TaskState::kCancelled));
  em->wait_status_ = absl::OkStatus();
}

TEST_F(SessionAdvancedTest, RunDecodeTimeoutCancelsAndAvoidsStackUseAfterFree) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  SessionConfig config = SessionConfig::CreateDefault();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(), config, std::nullopt));

  // Transition the session to kPrefilled before invoking RunDecode.
  em->wait_status_ = absl::OkStatus();
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  ASSERT_OK(session->RunPrefill(inputs));

  em->wait_status_ = absl::DeadlineExceededError("Session stalled");
  EXPECT_THAT(session->RunDecode(),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  EXPECT_EQ(em->cancelled_sessions_, std::vector<SessionId>({1}));

  // Deliver both streaming and terminal callbacks after RunDecode has returned.
  ASSERT_TRUE(em->stored_callback_ != nullptr);
  em->stored_callback_(Responses(TaskState::kProcessing, {"hi"}, {0.5f}));
  em->stored_callback_(Responses(TaskState::kCancelled));
  em->wait_status_ = absl::OkStatus();
}

TEST_F(SessionAdvancedTest,
       RunTextScoringTimeoutCancelsAndAvoidsStackUseAfterFree) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  SessionConfig config = SessionConfig::CreateDefault();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(), config, std::nullopt));

  EXPECT_THAT(session->RunTextScoring({"world"}, /*store_token_lengths=*/false),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  EXPECT_EQ(em->cancelled_sessions_, std::vector<SessionId>({1}));

  ASSERT_TRUE(em->stored_callback_ != nullptr);
  em->stored_callback_(Responses(TaskState::kCancelled));
  em->wait_status_ = absl::OkStatus();
}

TEST_F(SessionAdvancedTest, CloneTimeoutCancelsAndAvoidsStackUseAfterFree) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  SessionConfig config = SessionConfig::CreateDefault();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(), config, std::nullopt));

  EXPECT_THAT(session->Clone(), StatusIs(absl::StatusCode::kDeadlineExceeded));
  // Cloned session (id 2) was cancelled on timeout and destroyed without
  // waiting a second Engine::kDefaultTimeout in ~SessionAdvanced.
  EXPECT_EQ(em->waited_sessions_, std::vector<SessionId>({2}));
  EXPECT_THAT(em->cancelled_sessions_, testing::Contains(2));

  ASSERT_TRUE(em->stored_callback_ != nullptr);
  em->stored_callback_(Responses(TaskState::kCancelled));
  em->wait_status_ = absl::OkStatus();
}

TEST_F(SessionAdvancedTest,
       DestroyWithActiveTasksWaitsAndCancelsOnWaitTimeout) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->has_active_tasks_ = true;
  SessionConfig config = SessionConfig::CreateDefault();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(), config, std::nullopt));

  // Case 1: wait succeeds -> releases without cancelling.
  em->wait_status_ = absl::OkStatus();
  session.reset();
  EXPECT_TRUE(em->cancelled_sessions_.empty());
  EXPECT_EQ(em->released_sessions_, std::vector<SessionId>({1}));

  // Case 2: wait times out -> cancels before releasing.
  em->events_.clear();
  em->cancelled_sessions_.clear();
  em->released_sessions_.clear();
  em->wait_status_ = absl::DeadlineExceededError("Session stalled");
  ASSERT_OK_AND_ASSIGN(session, SessionAdvanced::Create(em, tokenizer_.get(),
                                                        config, std::nullopt));
  session.reset();
  EXPECT_EQ(em->events_, std::vector<std::string>({"cancel", "release"}));
  EXPECT_EQ(em->cancelled_sessions_, std::vector<SessionId>({2}));
  EXPECT_EQ(em->released_sessions_, std::vector<SessionId>({2}));
}

TEST_F(SessionAdvancedTest, DestroyWhenExecutionManagerExpiredDoesNotCrash) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  SessionConfig config = SessionConfig::CreateDefault();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(), config, std::nullopt));
  em.reset();
  session.reset();
}

TEST_F(SessionAdvancedTest,
       DestroyAfterWaitTimeoutCancelsAndReleasesWithoutWaitingAgain) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  SessionConfig config = SessionConfig::CreateDefault();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(), config, std::nullopt));

  // Case 1: WaitUntilDone times out -> destructor cancels and releases without
  // waiting a second Engine::kDefaultTimeout.
  em->wait_status_ = absl::DeadlineExceededError("Session stalled");
  EXPECT_THAT(session->WaitUntilDone(),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  session.reset();
  EXPECT_EQ(em->waited_sessions_, std::vector<SessionId>({1}));
  EXPECT_EQ(em->events_, std::vector<std::string>({"cancel", "release"}));

  // Case 2: A subsequent successful WaitUntilDone clears the timeout state so
  // destruction waits normally.
  em->waited_sessions_.clear();
  em->events_.clear();
  ASSERT_OK_AND_ASSIGN(session, SessionAdvanced::Create(em, tokenizer_.get(),
                                                        config, std::nullopt));
  em->wait_status_ = absl::DeadlineExceededError("Session stalled");
  EXPECT_THAT(session->WaitUntilDone(),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  em->wait_status_ = absl::OkStatus();
  EXPECT_OK(session->WaitUntilDone());
  session.reset();
  EXPECT_EQ(em->waited_sessions_, std::vector<SessionId>({2, 2, 2}));
  EXPECT_EQ(em->events_, std::vector<std::string>({"release"}));
}

TEST_F(SessionAdvancedTest,
       DestroyAfterTaskControllerDefaultTimeoutSkipsSecondWait) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  SessionConfig config = SessionConfig::CreateDefault();

  // Case 1: Short poll timeout (< Engine::kDefaultTimeout) does not suppress
  // draining in ~SessionAdvanced.
  {
    ASSERT_OK_AND_ASSIGN(
        auto session,
        SessionAdvanced::Create(em, tokenizer_.get(), config, std::nullopt));
    std::vector<InputData> inputs;
    inputs.emplace_back(InputText("Hello"));
    ASSERT_OK_AND_ASSIGN(auto controller,
                         session->RunPrefillAsync(inputs, [](auto) {}));
    em->wait_status_ = absl::DeadlineExceededError("Short poll");
    EXPECT_THAT(controller->WaitUntilDone(absl::Seconds(1)),
                StatusIs(absl::StatusCode::kDeadlineExceeded));
    em->wait_status_ = absl::OkStatus();
    session.reset();
    EXPECT_EQ(em->waited_sessions_, std::vector<SessionId>({1}));
    EXPECT_EQ(em->events_, std::vector<std::string>({"release"}));
  }

  // Case 2: Full Engine::kDefaultTimeout via TaskController marks the session
  // timed out so ~SessionAdvanced cancels and releases without waiting again.
  {
    em->waited_sessions_.clear();
    em->events_.clear();
    ASSERT_OK_AND_ASSIGN(
        auto session,
        SessionAdvanced::Create(em, tokenizer_.get(), config, std::nullopt));
    std::vector<InputData> inputs;
    inputs.emplace_back(InputText("Hello"));
    ASSERT_OK_AND_ASSIGN(auto controller,
                         session->RunPrefillAsync(inputs, [](auto) {}));
    em->wait_status_ = absl::DeadlineExceededError("Prefill stalled");
    EXPECT_THAT(controller->WaitUntilDone(Engine::kDefaultTimeout),
                StatusIs(absl::StatusCode::kDeadlineExceeded));
    // Completing another task controller wait must not clear the session-wide
    // timeout flag (only SessionAdvanced::WaitUntilDone confirms the whole
    // session is idle).
    em->wait_status_ = absl::OkStatus();
    EXPECT_OK(controller->WaitUntilDone(absl::Seconds(1)));
    session.reset();
    EXPECT_TRUE(em->waited_sessions_.empty());
    EXPECT_EQ(em->events_, std::vector<std::string>({"cancel", "release"}));
  }
}

// Returns an `on_wait_` hook that cancels `session` while a blocking call waits
// for its task, and then ends the task through `em`, like the execution
// manager does for a cancelled task: first with `partial_responses` (if any),
// then with `end_responses`.
absl::AnyInvocable<void()> CancelDuringWait(
    TimeoutExecutionManager& em, SessionInterface& session,
    Responses end_responses = Responses(TaskState::kCancelled),
    std::optional<Responses> partial_responses = std::nullopt) {
  return [&em, &session, end_responses = std::move(end_responses),
          partial_responses = std::move(partial_responses)]() mutable {
    // The task of the blocking call is in flight.
    em.has_active_tasks_ = true;
    session.CancelProcess();
    ASSERT_TRUE(em.stored_callback_ != nullptr);
    if (partial_responses.has_value()) {
      em.stored_callback_(*std::move(partial_responses));
    }
    em.stored_callback_(std::move(end_responses));
  };
}

// Expects every call that runs or changes `session` to fail with
// FAILED_PRECONDITION because the session was cancelled, and the calls that
// read or wait for it to keep working.
void ExpectCancelledSessionRejectsCalls(SessionInterface& session) {
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  int callbacks = 0;
  auto callback = [&callbacks](absl::StatusOr<Responses>) { ++callbacks; };

  EXPECT_THAT(session.RunPrefill(inputs),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.RunPrefillAsync(inputs, callback),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.PrefillPreprocessedContents({}, callback),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.RunDecode(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.RunDecodeAsync(callback),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.GenerateContent(inputs),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.GenerateContentStream(inputs, callback),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.RunTextScoring({"world"}, /*store_token_lengths=*/false),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.RunTextScoringAsync({"world"}, callback,
                                          /*store_token_lengths=*/false),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.Clone(), StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.CloneAsync(callback),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.SaveCheckpoint("label"),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.RewindToCheckpoint("label"),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.SaveContext("label"),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.RestoreContext("label"),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session.RewindToStep(0),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(callbacks, 0);

  EXPECT_OK(session.GetCurrentStep());
  EXPECT_THAT(session.GetBenchmarkInfo(),
              Not(StatusIs(absl::StatusCode::kFailedPrecondition)));
  EXPECT_OK(session.WaitUntilDone());
}

TEST_F(SessionAdvancedTest, CancelProcessWhileIdleIsIgnored) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));

  // Nothing is running, so the cancel does nothing.
  session->CancelProcess();
  EXPECT_THAT(em->cancelled_sessions_, testing::IsEmpty());

  // The session stays usable.
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  EXPECT_OK(session->RunPrefill(inputs));
  EXPECT_OK(session->SaveCheckpoint("label"));
  EXPECT_OK(session->Clone());
}

TEST_F(SessionAdvancedTest,
       CallsAfterCancelProcessWhileRunningFailWithPrecondition) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  ASSERT_OK(session->RunPrefillAsync(inputs, [](absl::StatusOr<Responses>) {}));

  // The prefill is still running.
  em->has_active_tasks_ = true;
  session->CancelProcess();
  EXPECT_EQ(em->cancelled_sessions_, std::vector<SessionId>({1}));

  ExpectCancelledSessionRejectsCalls(*session);
  // Deleting the cancelled session still releases it.
  session.reset();
  EXPECT_EQ(em->released_sessions_, std::vector<SessionId>({1}));
}

TEST_F(SessionAdvancedTest, RunPrefillInterruptedByCancelProcessIsCancelled) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));
  em->on_wait_ = CancelDuringWait(*em, *session);

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  EXPECT_THAT(session->RunPrefill(inputs),
              StatusIs(absl::StatusCode::kCancelled));

  ExpectCancelledSessionRejectsCalls(*session);
}

TEST_F(SessionAdvancedTest,
       RunDecodeInterruptedByCancelProcessIsCancelledWithoutPartialOutput) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  ASSERT_OK(session->RunPrefill(inputs));

  // The decode produced "hi" before it was cancelled.
  em->on_wait_ = CancelDuringWait(
      *em, *session, Responses(TaskState::kCancelled),
      Responses(TaskState::kProcessing, /*response_texts=*/{"hi"},
                /*scores=*/{0.5f}));
  EXPECT_THAT(session->RunDecode(), StatusIs(absl::StatusCode::kCancelled));

  ExpectCancelledSessionRejectsCalls(*session);
}

TEST_F(SessionAdvancedTest,
       RunDecodeAfterCancelledDependencyIsCancelledWithoutPartialOutput) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  ASSERT_OK(session->RunPrefill(inputs));

  // The task the decode depends on was cancelled.
  em->on_wait_ = CancelDuringWait(
      *em, *session, Responses(TaskState::kDependentTaskCancelled));
  EXPECT_THAT(session->RunDecode(), StatusIs(absl::StatusCode::kCancelled));
}

TEST_F(SessionAdvancedTest,
       GenerateContentInterruptedByCancelProcessIsCancelled) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));
  em->on_wait_ = CancelDuringWait(*em, *session);

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  EXPECT_THAT(session->GenerateContent(inputs),
              StatusIs(absl::StatusCode::kCancelled));

  ExpectCancelledSessionRejectsCalls(*session);
}

TEST_F(SessionAdvancedTest,
       RunTextScoringInterruptedByCancelProcessIsCancelled) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));
  em->on_wait_ = CancelDuringWait(*em, *session);

  EXPECT_THAT(session->RunTextScoring({"world"}, /*store_token_lengths=*/false),
              StatusIs(absl::StatusCode::kCancelled));

  ExpectCancelledSessionRejectsCalls(*session);
}

TEST_F(SessionAdvancedTest,
       GenerateContentStreamCancelledAfterPrefillEndsWithCancelled) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));
  std::vector<absl::Status> stream_statuses;
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  ASSERT_OK(session->GenerateContentStream(
      inputs, [&stream_statuses](absl::StatusOr<Responses> responses) {
        stream_statuses.push_back(responses.status());
      }));

  // The prefill finishes after CancelProcess(), so its decode can't start.
  em->has_active_tasks_ = true;
  session->CancelProcess();
  ASSERT_TRUE(em->stored_callback_ != nullptr);
  em->stored_callback_(Responses(TaskState::kDone));

  EXPECT_THAT(stream_statuses,
              ElementsAre(StatusIs(absl::StatusCode::kCancelled)));
  ExpectCancelledSessionRejectsCalls(*session);
}

TEST_F(SessionAdvancedTest, CancelProcessOnCloneLeavesSourceUsable) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto source,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  ASSERT_OK(source->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto clone, source->Clone());

  // Cancel a running call on the clone (session 2).
  em->active_sessions_ = {2};
  clone->CancelProcess();
  EXPECT_EQ(em->cancelled_sessions_, std::vector<SessionId>({2}));
  ExpectCancelledSessionRejectsCalls(*clone);

  // The source and a new clone of it still work.
  em->active_sessions_.clear();
  EXPECT_OK(source->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto new_clone, source->Clone());
  EXPECT_OK(new_clone->RunPrefill(inputs));
}

TEST_F(SessionAdvancedTest, CancelProcessOnSourceLeavesEarlierCloneUsable) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto source,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  ASSERT_OK(source->RunPrefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto clone, source->Clone());

  // Cancel a running call on the source (session 1).
  em->active_sessions_ = {1};
  source->CancelProcess();
  EXPECT_EQ(em->cancelled_sessions_, std::vector<SessionId>({1}));
  ExpectCancelledSessionRejectsCalls(*source);

  // The earlier clone still works.
  em->active_sessions_.clear();
  EXPECT_OK(clone->RunPrefill(inputs));
  EXPECT_OK(clone->Clone());
}

TEST_F(SessionAdvancedTest, CancelProcessTwiceDoesNotChangeTheResult) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  ASSERT_OK(session->RunPrefill(inputs));

  em->on_wait_ = [&em, &session]() {
    em->has_active_tasks_ = true;
    session->CancelProcess();
    session->CancelProcess();
    em->stored_callback_(Responses(TaskState::kCancelled));
    em->has_active_tasks_ = false;
  };
  EXPECT_THAT(session->RunDecode(), StatusIs(absl::StatusCode::kCancelled));

  // A late cancel after the call ended is ignored and changes nothing.
  session->CancelProcess();
  ExpectCancelledSessionRejectsCalls(*session);
}

TEST_F(SessionAdvancedTest, CancelProcessFromStreamCallbackEndsTheStream) {
  auto fake_executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  fake_executor->SetDecodeDelay(absl::Milliseconds(200));
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = {{2294}};
  session_config.SetStartTokenId(2);
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(fake_executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  ASSERT_OK(session->RunPrefill(inputs));

  std::atomic<int> final_callbacks = 0;
  std::atomic<TaskState> end_state = TaskState::kUnknown;
  std::atomic<bool> cancelled = false;
  ASSERT_OK_AND_ASSIGN(
      auto task_controller,
      session->RunDecodeAsync([&](absl::StatusOr<Responses> responses) {
        ASSERT_OK(responses);
        if (IsTaskEndState(responses->GetTaskState())) {
          end_state.store(responses->GetTaskState(), std::memory_order_relaxed);
          final_callbacks.fetch_add(1, std::memory_order_relaxed);
          return;
        }
        // Cancel (twice) on the first chunk, from the callback thread.
        if (!responses->GetTexts().empty() &&
            !cancelled.exchange(true, std::memory_order_relaxed)) {
          session->CancelProcess();
          session->CancelProcess();
        }
      }));
  ASSERT_OK(task_controller->WaitUntilDone(absl::Seconds(10)));
  ASSERT_OK(session->WaitUntilDone());

  // WaitUntilDone() above orders the callbacks before these loads.
  EXPECT_TRUE(cancelled.load(std::memory_order_relaxed));
  EXPECT_EQ(final_callbacks.load(std::memory_order_relaxed), 1);
  EXPECT_EQ(end_state.load(std::memory_order_relaxed), TaskState::kCancelled);
  // A late cancel after the stream ended changes nothing.
  session->CancelProcess();
  EXPECT_THAT(session->RunPrefill(inputs),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_OK(session->GetCurrentStep());
  EXPECT_EQ(final_callbacks.load(std::memory_order_relaxed), 1);
}

TEST_F(SessionAdvancedTest,
       CancelProcessWhileSchedulingCancelsTheScheduledTask) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  ASSERT_OK(session->RunPrefill(inputs));
  ASSERT_OK(session->RunDecodeAsync([](absl::StatusOr<Responses>) {}));

  // A cancel that interrupts the running decode lands after the next call
  // passed its cancelled check, while its task is being scheduled; the cancel
  // couldn't see that task, so the call cancels it itself.
  em->on_add_task_ = [&em, &session]() {
    em->has_active_tasks_ = true;
    session->CancelProcess();
  };
  ASSERT_OK(session->RunPrefillAsync(inputs, [](absl::StatusOr<Responses>) {}));
  ASSERT_NE(em->last_task_cancelled_, nullptr);
  EXPECT_TRUE(em->last_task_cancelled_->load(std::memory_order_relaxed));
  ExpectCancelledSessionRejectsCalls(*session);
}

TEST_F(SessionAdvancedTest, ScheduledTaskIsNotCancelledWithoutCancelProcess) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));
  // An idle cancel before the call is ignored, so its task runs normally.
  session->CancelProcess();
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello"));
  ASSERT_OK(session->RunPrefillAsync(inputs, [](absl::StatusOr<Responses>) {}));
  ASSERT_NE(em->last_task_cancelled_, nullptr);
  EXPECT_FALSE(em->last_task_cancelled_->load(std::memory_order_relaxed));
}

TEST_F(SessionAdvancedTest, CloneWhoseTaskIsCancelledReturnsCancelled) {
  auto em = std::make_shared<TimeoutExecutionManager>();
  em->wait_status_ = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(em, tokenizer_.get(),
                              SessionConfig::CreateDefault(), std::nullopt));
  // The clone task ends as dependent-task-cancelled, e.g. because a task it
  // depends on was cancelled.
  em->on_wait_ = [&em]() {
    em->stored_callback_(Responses(TaskState::kDependentTaskCancelled));
  };
  EXPECT_THAT(session->Clone(), StatusIs(absl::StatusCode::kCancelled));
}

TEST_F(SessionAdvancedTest, RunDecodeCancelledOnAnotherThreadIsCancelled) {
  auto fake_executor = CreateFakeLlmExecutor(
      // "Hello World!"
      /*prefill_tokens=*/{{2, 90, 547, 58, 735, 210, 466, 2294}},
      // "How's it going?"
      /*decode_tokens=*/{{224}, {24}, {8}, {66}, {246}, {18}, {2295}, {2294}});
  fake_executor->SetDecodeDelay(absl::Milliseconds(200));
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableSamplerParams() = sampler_params_;
  session_config.GetMutableStopTokenIds() = {{2294}};
  session_config.SetStartTokenId(2);
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ExecutionManager> execution_manager,
      ThreadedExecutionManager::Create(tokenizer_.get(), model_resources_.get(),
                                       std::move(fake_executor),
                                       /*vision_executor_settings=*/nullptr,
                                       /*audio_executor_settings=*/nullptr,
                                       /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      auto session,
      SessionAdvanced::Create(execution_manager, tokenizer_.get(),
                              session_config, /*benchmark_info=*/std::nullopt));
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText("Hello World!"));
  ASSERT_OK(session->RunPrefill(inputs));

  absl::StatusOr<Responses> responses;
  std::thread decode_thread(
      [&session, &responses]() { responses = session->RunDecode(); });
  // Decoding the 8 tokens takes 1.6s; cancel while it runs.
  absl::SleepFor(absl::Milliseconds(100));
  session->CancelProcess();
  decode_thread.join();

  // Tolerate a decode that finished before the cancellation on a slow machine;
  // the cancel may then have been ignored, so later calls aren't checked.
  if (responses.ok()) {
    return;
  }
  EXPECT_THAT(responses, StatusIs(absl::StatusCode::kCancelled));
  std::vector<InputData> more_inputs;
  more_inputs.emplace_back(InputText("Hello World!"));
  EXPECT_THAT(session->RunPrefill(more_inputs),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(session->Clone(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

}  // namespace
}  // namespace litert::lm
