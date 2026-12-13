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

#include "omni/speech2text/asr_session.h"

#include <filesystem>  // NOLINT: Required for temp test file.
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/log/scoped_mock_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/c/options/litert_gpu_options.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "omni/multi_staged_session.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "omni/speech2text/audio_preprocessor.h"
#include "omni/speech2text/audio_source.h"
#include "omni/speech2text/detokenizer.h"
#include "omni/speech2text/levenshtein_text_merger.h"
#include "omni/speech2text/moonshine.h"
#include "omni/speech2text/parakeet_ctc.h"
#include "omni/speech2text/parakeet_tdt.h"
#include "omni/speech2text/speech_recognizer.h"
#include "omni/speech2text/tinygemma_asr.h"
#include "omni/speech2text/whisper.h"
#include "runtime/components/model_resources.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/framework/threadpool.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "runtime/proto/speech2text_session_config.pb.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::asr {

class AsrSessionTest : public ::testing::Test {
 public:
  static std::unique_ptr<AudioSource> CreateAudioInputSource(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
      int sample_rate_hz, int num_channels, int samples_per_interval,
      int overlap_samples) {
    return AsrSessionFactory::CreateAudioInputSource(
        std::move(input_source), sample_rate_hz, num_channels,
        samples_per_interval, overlap_samples);
  }
};

namespace {

using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsSupersetOf;

TEST_F(AsrSessionTest, AllDefaultModelsAreRegistered) {
  EXPECT_THAT(OmniRegistry::Get().GetRegisteredModels(),
              IsSupersetOf({"parakeet-tdt-0.6b-v3",
                            "parakeet-tdt-0.6b-v3-int8",
                            "parakeet-tdt",
                            "parakeet-tdt-int8",
                            "parakeet-ctc-0.6b",
                            "parakeet-ctc-0.6b-int8",
                            "parakeet-ctc",
                            "parakeet-ctc-int8",
                            "moonshine-tiny",
                            "moonshine-tiny-int8",
                            "moonshine",
                            "moonshine-int8",
                            "whisper-tiny",
                            "whisper-tiny-int8",
                            "whisper-base",
                            "whisper-base-int8",
                            "whisper-small",
                            "whisper-small-int8",
                            "whisper-medium",
                            "whisper-medium-int8",
                            "whisper",
                            "whisper-int8",
                            "qwen3-asr-0.6b",
                            "qwen3-asr-0.6b-int8",
                            "qwen3-asr",
                            "qwen3-asr-int8",
                            "tinygemma-asr",
                            "tinygemma-asr-int8"}));

  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("parakeet-tdt-0.6b-v3"));
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("parakeet-ctc-0.6b"));
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("moonshine-tiny"));
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("whisper-tiny"));
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("whisper-base"));
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("whisper-small"));
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("whisper-medium"));
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("qwen3-asr-0.6b"));
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("tinygemma-asr"));
  EXPECT_FALSE(OmniRegistry::Get().IsModelRegistered("unknown-model"));

  ASSERT_OK_AND_ASSIGN(auto tiny_reg,
                       OmniRegistry::Get().GetRegisteredModel("whisper-tiny"));
  EXPECT_EQ(tiny_reg.canonical_model_name, "whisper-tiny");
  EXPECT_EQ(tiny_reg.model_remote_url,
            "https://huggingface.co/litert-community/whisper-tiny/resolve/main/"
            "whisper_tiny_30s_i8_stateful.litertlm");

  ASSERT_OK_AND_ASSIGN(auto base_reg,
                       OmniRegistry::Get().GetRegisteredModel("whisper-base"));
  EXPECT_EQ(base_reg.canonical_model_name, "whisper-base");
  EXPECT_EQ(base_reg.model_remote_url,
            "https://huggingface.co/litert-community/whisper-base/resolve/main/"
            "whisper_base_30s_i8_stateful.litertlm");

  ASSERT_OK_AND_ASSIGN(auto small_reg,
                       OmniRegistry::Get().GetRegisteredModel("whisper-small"));
  EXPECT_EQ(small_reg.canonical_model_name, "whisper-small");
  EXPECT_EQ(
      small_reg.model_remote_url,
      "https://huggingface.co/litert-community/whisper-small/resolve/main/"
      "whisper_small_30s_i8_stateful.litertlm");

  ASSERT_OK_AND_ASSIGN(auto medium_reg, OmniRegistry::Get().GetRegisteredModel(
                                            "whisper-medium"));
  EXPECT_EQ(medium_reg.canonical_model_name, "whisper-medium");
  EXPECT_EQ(
      medium_reg.model_remote_url,
      "https://huggingface.co/litert-community/whisper-medium/resolve/main/"
      "whisper_medium_30s_i8_stateful.litertlm");
}

TEST_F(AsrSessionTest, WhisperResolvesLanguageTokenFromSessionConfig) {
  // Default metadata without language hint uses <|en|> (50259).
  ASSERT_OK_AND_ASSIGN(lm::proto::Speech2TextMetadata default_resolved,
                       ResolveWhisperMetadata(/*metadata=*/nullptr));
  EXPECT_THAT(default_resolved.decode_start_token_ids(),
              ElementsAre(50258, 50259, 50359, 50363));

  // BCP-47 locale tags and language codes map to Whisper language token IDs.
  lm::proto::Speech2TextSessionConfig zh_config;
  zh_config.set_language("zh-CN");
  ASSERT_OK_AND_ASSIGN(
      lm::proto::Speech2TextMetadata zh_resolved,
      ResolveWhisperMetadata(/*metadata=*/nullptr, &zh_config));
  EXPECT_THAT(zh_resolved.decode_start_token_ids(),
              ElementsAre(50258, 50260, 50359, 50363));

  for (absl::string_view zh_alias : {"cmn_hans_cn", "cmn", "cn"}) {
    lm::proto::Speech2TextSessionConfig alias_config;
    alias_config.set_language(zh_alias);
    ASSERT_OK_AND_ASSIGN(
        lm::proto::Speech2TextMetadata alias_resolved,
        ResolveWhisperMetadata(/*metadata=*/nullptr, &alias_config));
    EXPECT_THAT(alias_resolved.decode_start_token_ids(),
                ElementsAre(50258, 50260, 50359, 50363));
  }

  lm::proto::Speech2TextSessionConfig ja_config;
  ja_config.set_language("ja");
  ASSERT_OK_AND_ASSIGN(
      lm::proto::Speech2TextMetadata ja_resolved,
      ResolveWhisperMetadata(/*metadata=*/nullptr, &ja_config));
  EXPECT_THAT(ja_resolved.decode_start_token_ids(),
              ElementsAre(50258, 50266, 50359, 50363));

  lm::proto::Speech2TextSessionConfig jp_config;
  jp_config.set_language("jp");
  ASSERT_OK_AND_ASSIGN(
      lm::proto::Speech2TextMetadata jp_resolved,
      ResolveWhisperMetadata(/*metadata=*/nullptr, &jp_config));
  EXPECT_THAT(jp_resolved.decode_start_token_ids(),
              ElementsAre(50258, 50266, 50359, 50363));

  lm::proto::Speech2TextSessionConfig ko_config;
  ko_config.set_language("ko-KR");
  ASSERT_OK_AND_ASSIGN(
      lm::proto::Speech2TextMetadata ko_resolved,
      ResolveWhisperMetadata(/*metadata=*/nullptr, &ko_config));
  EXPECT_THAT(ko_resolved.decode_start_token_ids(),
              ElementsAre(50258, 50264, 50359, 50363));

  lm::proto::Speech2TextSessionConfig kr_config;
  kr_config.set_language("kr");
  ASSERT_OK_AND_ASSIGN(
      lm::proto::Speech2TextMetadata kr_resolved,
      ResolveWhisperMetadata(/*metadata=*/nullptr, &kr_config));
  EXPECT_THAT(kr_resolved.decode_start_token_ids(),
              ElementsAre(50258, 50264, 50359, 50363));

  lm::proto::Speech2TextSessionConfig hi_config;
  hi_config.set_language("hi-IN");
  ASSERT_OK_AND_ASSIGN(
      lm::proto::Speech2TextMetadata hi_resolved,
      ResolveWhisperMetadata(/*metadata=*/nullptr, &hi_config));
  EXPECT_THAT(hi_resolved.decode_start_token_ids(),
              ElementsAre(50258, 50276, 50359, 50363));

  // Also overrides the language slot when metadata already carries the default
  // 4-token prefix.
  lm::proto::Speech2TextSessionConfig es_config;
  es_config.set_language("<|es|>");
  ASSERT_OK_AND_ASSIGN(lm::proto::Speech2TextMetadata es_resolved,
                       ResolveWhisperMetadata(&default_resolved, &es_config));
  EXPECT_THAT(es_resolved.decode_start_token_ids(),
              ElementsAre(50258, 50262, 50359, 50363));

  // Legacy ISO 639-1 and BCP-47 locale aliases map to Whisper's canonical
  // language tokens (`nb-NO` -> `<|no|>`, `iw` -> `<|he|>`, `in` -> `<|id|>`,
  // `ji` -> `<|yi|>`, `jv` -> `<|jw|>`, `fil` -> `<|tl|>`).
  struct AliasCase {
    absl::string_view alias;
    int expected_lang_token_id;
  };
  for (const AliasCase& tc : {
           AliasCase{"nb-NO", 50288},
           AliasCase{"iw", 50279},
           AliasCase{"in", 50275},
           AliasCase{"ji", 50335},
           AliasCase{"jv", 50356},
           AliasCase{"fil", 50348},
       }) {
    lm::proto::Speech2TextSessionConfig alias_config;
    alias_config.set_language(tc.alias);
    ASSERT_OK_AND_ASSIGN(
        lm::proto::Speech2TextMetadata alias_resolved,
        ResolveWhisperMetadata(/*metadata=*/nullptr, &alias_config));
    EXPECT_THAT(alias_resolved.decode_start_token_ids(),
                ElementsAre(50258, tc.expected_lang_token_id, 50359, 50363))
        << "alias=" << tc.alias;
  }

  // Unrecognized languages (including "yue" on 99-language Whisper without a
  // v3 tokenizer, or unknown codes like "zz-ZZ") return InvalidArgumentError
  // rather than silently falling back to English or mapping to <|translate|>.
  lm::proto::Speech2TextSessionConfig yue_config;
  yue_config.set_language("yue");
  EXPECT_THAT(ResolveWhisperMetadata(/*metadata=*/nullptr, &yue_config),
              StatusIs(absl::StatusCode::kInvalidArgument));

  lm::proto::Speech2TextSessionConfig unknown_config;
  unknown_config.set_language("zz-ZZ");
  EXPECT_THAT(ResolveWhisperMetadata(/*metadata=*/nullptr, &unknown_config),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

class FakeWhisperTokenizer : public ::litert::support::Tokenizer {
 public:
  explicit FakeWhisperTokenizer(bool include_yue) : include_yue_(include_yue) {}

  ::litert::support::TokenizerType GetTokenizerType() const override {
    return ::litert::support::TokenizerType::kHuggingFace;
  }
  absl::StatusOr<std::vector<int>> TextToTokenIds(
      absl::string_view /*text*/) const override {
    return std::vector<int>{1};
  }
  absl::StatusOr<int> TokenToId(absl::string_view token) override {
    const int shift = include_yue_ ? 1 : 0;
    if (token == "<|endoftext|>") return 50257;
    if (token == "<|startoftranscript|>") return 50258;
    if (token == "<|en|>") return 50259;
    if (token == "<|zh|>") return 50260;
    if (token == "<|hi|>") return 50276;
    if (include_yue_ && token == "<|yue|>") return 50358;
    if (token == "<|translate|>") return 50358 + shift;
    if (token == "<|transcribe|>") return 50359 + shift;
    if (token == "<|notimestamps|>") return 50363 + shift;
    return absl::NotFoundError("Unknown token");
  }
  absl::StatusOr<std::string> TokenIdsToText(
      absl::Span<const int> /*token_ids*/,
      bool /*skip_special_tokens*/) override {
    return "tok";
  }
  std::vector<std::string> GetTokens() const override { return {}; }
  int GetVocabSize() const override { return 51865; }

 private:
  bool include_yue_;
};

TEST_F(AsrSessionTest, WhisperResolvesStartTokensFromTokenizerVocab) {
  // 99-language Whisper tokenizer (tiny/base/small/medium): <|yue|> is absent
  // and rejected; <|hi|> resolves to [50258, 50276, 50359, 50363].
  FakeWhisperTokenizer v2_tok(/*include_yue=*/false);
  lm::proto::Speech2TextSessionConfig hi_config;
  hi_config.set_language("hi");
  ASSERT_OK_AND_ASSIGN(
      lm::proto::Speech2TextMetadata v2_hi,
      ResolveWhisperMetadata(/*metadata=*/nullptr, &hi_config, &v2_tok));
  EXPECT_THAT(v2_hi.decode_start_token_ids(),
              ElementsAre(50258, 50276, 50359, 50363));

  lm::proto::Speech2TextSessionConfig yue_config;
  yue_config.set_language("yue");
  EXPECT_THAT(
      ResolveWhisperMetadata(/*metadata=*/nullptr, &yue_config, &v2_tok),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // 100-language Whisper v3 tokenizer: <|yue|> is 50358, and task tokens shift
  // by +1 (<|transcribe|>=50360, <|notimestamps|>=50364).
  FakeWhisperTokenizer v3_tok(/*include_yue=*/true);
  ASSERT_OK_AND_ASSIGN(
      lm::proto::Speech2TextMetadata v3_yue,
      ResolveWhisperMetadata(/*metadata=*/nullptr, &yue_config, &v3_tok));
  EXPECT_THAT(v3_yue.decode_start_token_ids(),
              ElementsAre(50258, 50358, 50360, 50364));
  ASSERT_OK_AND_ASSIGN(
      lm::proto::Speech2TextMetadata v3_hi,
      ResolveWhisperMetadata(/*metadata=*/nullptr, &hi_config, &v3_tok));
  EXPECT_THAT(v3_hi.decode_start_token_ids(),
              ElementsAre(50258, 50276, 50360, 50364));
}

TEST_F(AsrSessionTest, RejectsUnknownModelOnCreate) {
  EXPECT_THAT(OmniEngine::Create("unknown-model"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST_F(AsrSessionTest, DynamicRegisterAndUnregisterModel) {
  ASSERT_OK(
      OmniRegistry::Get().RegisterSessionFactory(OmniRegistry::RegistrySpec{
          .model_names = {"custom-test-asr-ctc"},
          .get_session_factory =
              [](absl::string_view /*model_name*/,
                 const OmniEngine::Settings& /*settings*/,
                 const MessageLite* absl_nullable /*session_config*/,
                 const MessageLite* absl_nullable /*metadata*/,
                 ::litert::Environment& /*env*/, ::litert::Options& /*options*/,
                 std::shared_ptr<::litert::lm::ModelResources> absl_nullable
                 /*lm_resources*/)
              -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
            return absl::UnimplementedError("Custom session factory invoked");
          },
          .session_config_type_id = "Speech2Text",
      }));
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("custom-test-asr-ctc"));

  EXPECT_TRUE(OmniRegistry::Get().UnregisterModel("custom-test-asr-ctc"));
  EXPECT_FALSE(OmniRegistry::Get().IsModelRegistered("custom-test-asr-ctc"));
}

class FakeAudioPreprocessor : public AudioPreprocessor {
 public:
  explicit FakeAudioPreprocessor(AudioSource* source)
      : AudioPreprocessor(source) {}

 protected:
  absl::Status ScheduleInternal() override {
    SetState(State::kRunning);
    auto pcm_samples = audio_source_.GetOutput();
    if (absl::IsNotFound(pcm_samples.status())) {
      SetState(State::kIdle);
      return absl::OkStatus();
    }
    if (!pcm_samples.ok()) {
      SetState(State::kIdle);
      return pcm_samples.status();
    }
    PushOutput({.features = std::move(*pcm_samples),
                .is_warm_start = IsLastInputWarmStart()});
    SetState(State::kIdle);
    return absl::OkStatus();
  }
};

class FakeSpeechRecognizer : public SpeechRecognizer {
 public:
  explicit FakeSpeechRecognizer(AudioPreprocessor* preprocessor)
      : SpeechRecognizer(preprocessor) {}

 protected:
  absl::Status ScheduleInternal() override {
    SetState(State::kRunning);
    auto mel_features = audio_preprocessor_.GetOutput();
    if (absl::IsNotFound(mel_features.status())) {
      SetState(State::kIdle);
      return absl::OkStatus();
    }
    if (!mel_features.ok()) {
      SetState(State::kIdle);
      return mel_features.status();
    }
    std::vector<SpeechRecognizer::DecodedToken> tokens;
    for (float val : mel_features->features) {
      tokens.push_back({static_cast<int>(val), 100});
    }
    if (mel_features->is_warm_start) {
      tokens.push_back(
          {.token_id = SpeechRecognizer::DecodedToken::kEndOfChunkTokenId,
           .is_warm_start = true});
    }
    PushOutput(std::move(tokens));
    SetState(State::kIdle);
    return absl::OkStatus();
  }
};

class FakeDetokenizer : public Detokenizer {
 public:
  explicit FakeDetokenizer(SpeechRecognizer* recognizer)
      : Detokenizer(recognizer) {}

 protected:
  absl::Status ScheduleInternal() override {
    SetState(State::kRunning);
    auto tokens = speech_recognizer_.GetOutput();
    if (absl::IsNotFound(tokens.status())) {
      SetState(State::kIdle);
      return absl::OkStatus();
    }
    if (!tokens.ok()) {
      SetState(State::kIdle);
      return tokens.status();
    }
    std::vector<Detokenizer::Word> words;
    for (const auto& tok : *tokens) {
      if (tok.IsEndOfChunk()) {
        words.push_back({"", tok.timestamp_ms, tok.is_warm_start});
      } else {
        words.push_back(
            {"w_" + std::to_string(tok.token_id), tok.timestamp_ms});
      }
    }
    PushOutput(std::move(words));
    SetState(State::kIdle);
    return absl::OkStatus();
  }
};

absl::StatusOr<std::unique_ptr<MultiStagedSession>> BuildFakeAsrSession(
    std::unique_ptr<AudioSource> audio_source,
    ::litert::lm::ThreadPool* pool = nullptr) {
  auto preprocessor =
      std::make_unique<FakeAudioPreprocessor>(audio_source.get());
  auto recognizer = std::make_unique<FakeSpeechRecognizer>(preprocessor.get());
  auto detokenizer = std::make_unique<FakeDetokenizer>(recognizer.get());
  auto text_merger = std::make_unique<LevenshteinTextMerger>(detokenizer.get());
  Stage<Output>* raw_merger = text_merger.get();

  std::vector<std::unique_ptr<internal::StageBase>> stages;
  stages.push_back(std::move(audio_source));
  stages.push_back(std::move(preprocessor));
  stages.push_back(std::move(recognizer));
  stages.push_back(std::move(detokenizer));
  stages.push_back(std::move(text_merger));
  return MultiStagedSession::Create(std::move(stages), raw_merger, pool);
}

TEST_F(AsrSessionTest, AudioInputSourceValidatesMetadataAndInputTypes) {
  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_input = input_source.get();
  auto audio_source = CreateAudioInputSource(
      std::move(input_source), /*sample_rate_hz=*/16000, /*num_channels=*/1,
      /*samples_per_interval=*/2, /*overlap_samples=*/0);
  ASSERT_OK_AND_ASSIGN(auto session,
                       BuildFakeAsrSession(std::move(audio_source)));

  // Non-positive sample_rate_hz fails.
  ASSERT_OK(raw_input->PushInput(
      OmniSession::AudioInputMetadata{.sample_rate_hz = 0, .num_channels = 1}));
  EXPECT_THAT(session->ProcessNext(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Non-positive num_channels fails.
  ASSERT_OK(raw_input->PushInput(OmniSession::AudioInputMetadata{
      .sample_rate_hz = 16000, .num_channels = 0}));
  EXPECT_THAT(session->ProcessNext(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Mismatched num_channels fails.
  ASSERT_OK(raw_input->PushInput(OmniSession::AudioInputMetadata{
      .sample_rate_hz = 16000, .num_channels = 2}));
  EXPECT_THAT(session->ProcessNext(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // TextInput fails on an ASR session.
  ASSERT_OK(raw_input->PushInput(OmniSession::TextInput{.text = "invalid"}));
  EXPECT_THAT(session->ProcessNext(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(AsrSessionTest, AudioInputSourceResamplesFromAudioInputMetadata) {
  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_input = input_source.get();
  // Target config: 16 kHz, 4 samples per interval, 2 overlap samples.
  auto audio_source = CreateAudioInputSource(
      std::move(input_source), /*sample_rate_hz=*/16000, /*num_channels=*/1,
      /*samples_per_interval=*/4, /*overlap_samples=*/2);
  AudioSource* raw_audio_source = audio_source.get();
  ASSERT_OK_AND_ASSIGN(auto session,
                       BuildFakeAsrSession(std::move(audio_source)));
  EXPECT_EQ(raw_audio_source->GetSampleRateHz(), 16000);

  // Configure 24 kHz input via AudioInputMetadata: AudioInputSource resamples
  // incoming 24 kHz chunks to 16 kHz before buffering into 4-sample intervals.
  ASSERT_OK(raw_input->PushInput(OmniSession::AudioInputMetadata{
      .sample_rate_hz = 24000, .num_channels = 1}));

  // 3 samples at 24 kHz resample to 2 samples at 16 kHz (< 4 interval).
  ASSERT_OK(raw_input->PushInput(OmniSession::AudioInput{{1.0f, 1.0f, 1.0f}}));
  EXPECT_THAT(session->ProcessNext(), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_EQ(raw_audio_source->GetSampleRateHz(), 16000);

  // Pushing 3 more samples at 24 kHz yields 2 more resampled samples (total 4),
  // completing the 4-sample interval.
  ASSERT_OK(raw_input->PushInput(OmniSession::AudioInput{{1.0f, 1.0f, 1.0f}}));
  ASSERT_OK(session->ProcessNext());

  // Reset restores the default 16 kHz input sample rate.
  session->Reset();
  ASSERT_OK(
      raw_input->PushInput(OmniSession::AudioInput{{1.0f, 2.0f, 3.0f, 4.0f}}));
  ASSERT_OK(session->ProcessNext());

  // Configure 8 kHz input after reset: 2 samples at 8 kHz upsample to 4 samples
  // at 16 kHz, completing the 4-sample interval.
  session->Reset();
  ASSERT_OK(raw_input->PushInput(OmniSession::AudioInputMetadata{
      .sample_rate_hz = 8000, .num_channels = 1}));
  ASSERT_OK(raw_input->PushInput(OmniSession::AudioInput{{1.0f, 1.0f}}));
  ASSERT_OK(session->ProcessNext());
}

TEST_F(AsrSessionTest, OverlapAndUnpaddedRemainderOnFlushAndReset) {
  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_input = input_source.get();
  // Interval = 3 samples, overlap = 1 sample (step = 2 samples).
  auto audio_source = CreateAudioInputSource(
      std::move(input_source), /*sample_rate_hz=*/16000, /*num_channels=*/1,
      /*samples_per_interval=*/3, /*overlap_samples=*/1);
  ASSERT_OK_AND_ASSIGN(auto session,
                       BuildFakeAsrSession(std::move(audio_source)));

  ASSERT_OK(raw_input->PushInput(
      OmniSession::AudioInput{.pcm_samples = {1.0f, 2.0f, 3.0f, 4.0f}}));

  // First interval consumes [1, 2, 3], retaining overlap [3] + remaining [4].
  ASSERT_OK_AND_ASSIGN(OmniSession::Output out1, session->ProcessNext());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(out1));
  EXPECT_EQ(std::get<TextOutput>(out1).unconfirmed_text, "w_1 w_2 w_3");

  // Flush() emits the remaining [3, 4] unpadded (the preprocessor is
  // responsible for padding to the model window) and flushes the merger,
  // without marking the stream finished if EndOfInput was not sent.
  ASSERT_OK_AND_ASSIGN(OmniSession::Output flushed, session->Flush());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(flushed));
  EXPECT_EQ(std::get<TextOutput>(flushed).confirmed_text, "w_1 w_2 w_3 w_4");

  // Pushing more audio after Flush() continues to work without Reset().
  ASSERT_OK(raw_input->PushInput(
      OmniSession::AudioInput{.pcm_samples = {5.0f, 6.0f, 7.0f}}));
  ASSERT_OK_AND_ASSIGN(OmniSession::Output out2, session->ProcessNext());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(out2));
  EXPECT_EQ(std::get<TextOutput>(out2).unconfirmed_text, "w_5 w_6 w_7");

  // Reset() allows a new stream on the same session even after Finish().
  raw_input->Finish();
  ASSERT_OK_AND_ASSIGN(OmniSession::Output flushed_after_finish,
                       session->Flush());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(flushed_after_finish));
  session->Reset();
  ASSERT_OK(raw_input->PushInput(
      OmniSession::AudioInput{.pcm_samples = {7.0f, 8.0f, 9.0f}}));
  ASSERT_OK_AND_ASSIGN(OmniSession::Output flushed2, session->Flush());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(flushed2));
  EXPECT_EQ(std::get<TextOutput>(flushed2).confirmed_text, "w_7 w_8 w_9");
}

TEST_F(AsrSessionTest,
       PartialFragmentsAndCoalescedInputsWaitUntilIntervalOrEndOfInput) {
  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_input = input_source.get();
  auto audio_source = CreateAudioInputSource(
      std::move(input_source), /*sample_rate_hz=*/16000, /*num_channels=*/1,
      /*samples_per_interval=*/3, /*overlap_samples=*/0);
  ASSERT_OK_AND_ASSIGN(auto session,
                       BuildFakeAsrSession(std::move(audio_source)));

  // Partial chunk (< 3 samples) before EndOfInput returns NotFoundError rather
  // than prematurely padding or returning OutOfRangeError.
  ASSERT_OK(
      raw_input->PushInput(OmniSession::AudioInput{.pcm_samples = {1.0f}}));
  EXPECT_THAT(session->ProcessNext(), StatusIs(absl::StatusCode::kNotFound));

  // Multiple consecutive chunks pushed before ProcessNext() are coalesced up to
  // samples_per_interval_ without eagerly draining subsequent queued chunks.
  ASSERT_OK(
      raw_input->PushInput(OmniSession::AudioInput{.pcm_samples = {2.0f}}));
  ASSERT_OK(raw_input->PushInput(
      OmniSession::AudioInput{.pcm_samples = {3.0f, 4.0f}}));
  ASSERT_OK(
      raw_input->PushInput(OmniSession::AudioInput{.pcm_samples = {5.0f}}));
  ASSERT_OK_AND_ASSIGN(OmniSession::Output out1, session->ProcessNext());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(out1));
  EXPECT_EQ(std::get<TextOutput>(out1).unconfirmed_text, "w_1 w_2 w_3");
  EXPECT_TRUE(raw_input->HasOutput());

  // Remaining [4.0f] + [5.0f] (< 3 samples) still waits for more input until
  // Finish().
  EXPECT_THAT(session->ProcessNext(), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_FALSE(raw_input->HasOutput());

  raw_input->Finish();
  ASSERT_OK_AND_ASSIGN(OmniSession::Output out2, session->ProcessNext());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(out2));
  EXPECT_EQ(std::get<TextOutput>(out2).unconfirmed_text, "w_4 w_5");

  EXPECT_THAT(session->ProcessNext(), StatusIs(absl::StatusCode::kOutOfRange));
}

TEST_F(AsrSessionTest, ProcessAsyncWithEndOfInputAndRemainderPadding) {
  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_input = input_source.get();
  auto audio_source = CreateAudioInputSource(
      std::move(input_source), /*sample_rate_hz=*/16000, /*num_channels=*/1,
      /*samples_per_interval=*/3, /*overlap_samples=*/0);

  ::litert::lm::ThreadPool pool("asr_omni_test_pool", 2);
  ASSERT_OK_AND_ASSIGN(auto session,
                       BuildFakeAsrSession(std::move(audio_source), &pool));

  // Push 2 samples (< interval=3) followed by EndOfInput. ScheduleInternal()
  // emits the unpadded remainder [5, 6], and EOS flushes the text merger.
  ASSERT_OK(raw_input->PushInput(
      OmniSession::AudioInput{.pcm_samples = {5.0f, 6.0f}}));
  raw_input->Finish();

  std::vector<TextOutput> outputs;
  absl::Status terminal_status;
  absl::Notification done;

  ASSERT_OK(session->ProcessAsync(
      [&](absl::StatusOr<OmniSession::Output> res) -> absl::Status {
        if (!res.ok()) {
          terminal_status = res.status();
          done.Notify();
          return res.status();
        }
        if (const auto* text = std::get_if<TextOutput>(&*res)) {
          outputs.push_back(*text);
        }
        return absl::OkStatus();
      }));

  done.WaitForNotification();
  EXPECT_THAT(terminal_status, StatusIs(absl::StatusCode::kOutOfRange));
  ASSERT_FALSE(outputs.empty());
  EXPECT_EQ(outputs.back().confirmed_text, "w_5 w_6");
}

TEST_F(AsrSessionTest,
       FinishWithoutNewSamplesAfterFullIntervalDoesNotEmitOverlapRemainder) {
  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_input = input_source.get();
  // Interval = 3 samples, overlap = 1 sample.
  auto audio_source = CreateAudioInputSource(
      std::move(input_source), /*sample_rate_hz=*/16000, /*num_channels=*/1,
      /*samples_per_interval=*/3, /*overlap_samples=*/1);
  ASSERT_OK_AND_ASSIGN(auto session,
                       BuildFakeAsrSession(std::move(audio_source)));

  // Push exactly one full interval (3 samples), then Finish() with no new
  // samples. The retained overlap sample [3] must not be emitted as a phantom
  // remainder chunk at EOS.
  ASSERT_OK(raw_input->PushInput(
      OmniSession::AudioInput{.pcm_samples = {1.0f, 2.0f, 3.0f}}));
  ASSERT_OK_AND_ASSIGN(OmniSession::Output out1, session->ProcessNext());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(out1));
  EXPECT_EQ(std::get<TextOutput>(out1).unconfirmed_text, "w_1 w_2 w_3");

  raw_input->Finish();
  EXPECT_THAT(session->ProcessNext(), StatusIs(absl::StatusCode::kOutOfRange));
  ASSERT_OK_AND_ASSIGN(OmniSession::Output eos_flush, session->Flush());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(eos_flush));
  EXPECT_EQ(std::get<TextOutput>(eos_flush).confirmed_text, "w_1 w_2 w_3");
  EXPECT_EQ(std::get<TextOutput>(eos_flush).unconfirmed_text, "");
}

class FakeTokenizer : public ::litert::support::Tokenizer {  // NOLINT
 public:
  ::litert::support::TokenizerType GetTokenizerType()
      const override {                                        // NOLINT
    return ::litert::support::TokenizerType::kSentencePiece;  // NOLINT
  }
  absl::StatusOr<std::vector<int>> TextToTokenIds(
      absl::string_view /*text*/) const override {
    return std::vector<int>{1};
  }
  absl::StatusOr<int> TokenToId(absl::string_view /*token*/) override {
    return 1;
  }
  absl::StatusOr<std::string> TokenIdsToText(
      absl::Span<const int> /*token_ids*/,  // NOLINT
      bool /*skip_special_tokens*/) override {
    return "tok";
  }
  std::vector<std::string> GetTokens() const override { return {"<unk>", "a"}; }
  int GetVocabSize() const override { return 2; }
};

class FakeAsrSessionFactory : public AsrSessionFactory {
 public:
  FakeAsrSessionFactory(
      const OmniEngine::Settings& settings,
      const MessageLite* absl_nullable session_config,
      const MessageLite* absl_nullable metadata, ::litert::Environment env,
      std::shared_ptr<lm::ModelResources> absl_nullable model_resources,
      std::unique_ptr<::litert::support::Tokenizer> absl_nonnull tokenizer,
      bool enable_warm_start = false)
      : AsrSessionFactory(settings, session_config, metadata, std::move(env),
                          std::move(model_resources), std::move(tokenizer)),
        enable_warm_start_(enable_warm_start) {}

 protected:
  bool ShouldEnableWarmStart() const override { return enable_warm_start_; }

  absl::StatusOr<std::unique_ptr<MultiStagedSession>> CreateWithAudioSource(
      std::unique_ptr<AudioSource> absl_nonnull audio_source) override {
    return BuildFakeAsrSession(std::move(audio_source));
  }

 private:
  bool enable_warm_start_ = false;
};

TEST_F(AsrSessionTest, WarmStartEmitsProgressivePrefixesBeforeFullInterval) {
  auto env = ::litert::Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  OmniEngine::Settings settings{.num_threads = 2};
  lm::proto::Speech2TextMetadata metadata;
  metadata.set_sample_rate_hz(8000);
  metadata.set_input_milliseconds(1);  // 8 samples per interval
  lm::proto::Speech2TextSessionConfig session_config;
  session_config.set_overlap_ratio(0.75f);  // overlap = 6, step = 2 samples
  session_config.set_text_merger_type(
      lm::proto::Speech2TextSessionConfig::TEXT_MERGER_TYPE_TIMESTAMP);

  FakeAsrSessionFactory factory(
      settings, &session_config, &metadata, std::move(*env),
      /*model_resources=*/nullptr, std::make_unique<FakeTokenizer>(),
      /*enable_warm_start=*/true);
  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_input = input_source.get();
  ASSERT_OK_AND_ASSIGN(auto session, factory.Create(std::move(input_source)));

  // 1 sample (< step of 2) -> not enough for first warm-start prefix yet.
  ASSERT_OK(
      raw_input->PushInput(OmniSession::AudioInput{.pcm_samples = {1.0f}}));
  EXPECT_THAT(session->ProcessNext(), StatusIs(absl::StatusCode::kNotFound));

  // 2 samples -> first warm-start prefix [1, 2]
  ASSERT_OK(
      raw_input->PushInput(OmniSession::AudioInput{.pcm_samples = {2.0f}}));
  ASSERT_OK_AND_ASSIGN(OmniSession::Output ws1, session->ProcessNext());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(ws1));
  EXPECT_EQ(std::get<TextOutput>(ws1).unconfirmed_text, "w_1 w_2");

  // 2 more samples (total 4) -> second warm-start prefix [1, 2, 3, 4]
  ASSERT_OK(raw_input->PushInput(
      OmniSession::AudioInput{.pcm_samples = {3.0f, 4.0f}}));
  ASSERT_OK_AND_ASSIGN(OmniSession::Output ws2, session->ProcessNext());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(ws2));

  // If Finish() is called right after a warm-start emission with no new
  // samples, no redundant remainder chunk is emitted.
  raw_input->Finish();
  EXPECT_THAT(session->ProcessNext(), StatusIs(absl::StatusCode::kOutOfRange));

  // Resetting restores the initial warm-start step threshold (2 samples).
  session->Reset();
  ASSERT_OK(
      raw_input->PushInput(OmniSession::AudioInput{.pcm_samples = {5.0f}}));
  EXPECT_THAT(session->ProcessNext(), StatusIs(absl::StatusCode::kNotFound));
  ASSERT_OK(
      raw_input->PushInput(OmniSession::AudioInput{.pcm_samples = {6.0f}}));
  ASSERT_OK_AND_ASSIGN(OmniSession::Output ws_reset, session->ProcessNext());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(ws_reset));
  EXPECT_EQ(std::get<TextOutput>(ws_reset).unconfirmed_text, "w_5 w_6");
}

TEST_F(AsrSessionTest, WarmStartIsDisabledForLevenshteinTextMerger) {
  auto env = ::litert::Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  OmniEngine::Settings settings{.num_threads = 2};
  lm::proto::Speech2TextMetadata metadata;
  metadata.set_sample_rate_hz(8000);
  metadata.set_input_milliseconds(1);  // 8 samples per interval
  lm::proto::Speech2TextSessionConfig session_config;
  session_config.set_overlap_ratio(0.75f);
  session_config.set_text_merger_type(
      lm::proto::Speech2TextSessionConfig::TEXT_MERGER_TYPE_LEVENSHTEIN);

  FakeAsrSessionFactory factory(
      settings, &session_config, &metadata, std::move(*env),
      /*model_resources=*/nullptr, std::make_unique<FakeTokenizer>(),
      /*enable_warm_start=*/true);
  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_input = input_source.get();
  ASSERT_OK_AND_ASSIGN(auto session, factory.Create(std::move(input_source)));

  // With Levenshtein merger, warm-start is gated off even when the factory
  // opts in via ShouldEnableWarmStart().
  ASSERT_OK(raw_input->PushInput(
      OmniSession::AudioInput{.pcm_samples = {1.0f, 2.0f}}));
  EXPECT_THAT(session->ProcessNext(), StatusIs(absl::StatusCode::kNotFound));

  raw_input->Finish();
  ASSERT_OK_AND_ASSIGN(OmniSession::Output out, session->ProcessNext());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(out));
  EXPECT_EQ(std::get<TextOutput>(out).unconfirmed_text, "w_1 w_2");
}

TEST_F(AsrSessionTest,
       ParakeetCtcDefaultsToFp16AndMoonshineDefaultsToFp16Fp32Accum) {
  auto make_gpu_fp16_options = []() -> ::litert::Options {
    auto opts = ::litert::Options::Create();
    EXPECT_TRUE(opts.HasValue());
    auto gpu_opts = opts->GetOptions<::litert::GpuOptions>();
    EXPECT_TRUE(gpu_opts.HasValue());
    EXPECT_TRUE(gpu_opts->SetPrecision(::litert::GpuOptions::Precision::kFp16)
                    .HasValue());
    return std::move(*opts);
  };
  auto read_precision = [](::litert::Options& opts) {
    auto gpu_opts = opts.GetGpuOptions();
    EXPECT_TRUE(gpu_opts.HasValue());
    LiteRtDelegatePrecision precision = kLiteRtDelegatePrecisionDefault;
    EXPECT_EQ(LrtGetGpuAcceleratorCompilationOptionsPrecision(&precision,
                                                              gpu_opts->Get()),
              kLiteRtStatusOk);
    return precision;
  };

  OmniEngine::Settings gpu_settings;
  gpu_settings.backend = OmniEngine::Settings::Backend::kGpu;

  OmniEngine::Settings cpu_settings;
  cpu_settings.backend = OmniEngine::Settings::Backend::kCpu;

  ::litert::Options parakeet_gpu_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureParakeetCtcGpuOptionsForTesting(gpu_settings,
                                                     parakeet_gpu_opts));
  EXPECT_EQ(read_precision(parakeet_gpu_opts), kLiteRtDelegatePrecisionFp16);

  OmniEngine::Settings gpu_fp32_settings = gpu_settings;
  gpu_fp32_settings.gpu_precision = ::litert::GpuOptions::Precision::kFp32;
  ::litert::Options parakeet_fp32_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureParakeetCtcGpuOptionsForTesting(gpu_fp32_settings,
                                                     parakeet_fp32_opts));
  EXPECT_EQ(read_precision(parakeet_fp32_opts), kLiteRtDelegatePrecisionFp32);

  ::litert::Options parakeet_cpu_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureParakeetCtcGpuOptionsForTesting(cpu_settings,
                                                     parakeet_cpu_opts));
  EXPECT_EQ(read_precision(parakeet_cpu_opts), kLiteRtDelegatePrecisionFp16);

  ::litert::Options moonshine_gpu_opts = make_gpu_fp16_options();
  EXPECT_OK(
      ConfigureMoonshineGpuOptionsForTesting(gpu_settings, moonshine_gpu_opts));
  EXPECT_EQ(read_precision(moonshine_gpu_opts),
            kLiteRtDelegatePrecisionFp16WithFp32Accum);

  ::litert::Options moonshine_cpu_opts = make_gpu_fp16_options();
  EXPECT_OK(
      ConfigureMoonshineGpuOptionsForTesting(cpu_settings, moonshine_cpu_opts));
  EXPECT_EQ(read_precision(moonshine_cpu_opts), kLiteRtDelegatePrecisionFp16);

  // Explicit `gpu_precision` overrides the default on GPU.
  OmniEngine::Settings gpu_fp16_accum_settings = gpu_settings;
  gpu_fp16_accum_settings.gpu_precision =
      ::litert::GpuOptions::Precision::kFp16WithFp32Accum;
  ::litert::Options parakeet_override_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureParakeetCtcGpuOptionsForTesting(gpu_fp16_accum_settings,
                                                     parakeet_override_opts));
  EXPECT_EQ(read_precision(parakeet_override_opts),
            kLiteRtDelegatePrecisionFp16WithFp32Accum);

  OmniEngine::Settings gpu_fp16_settings = gpu_settings;
  gpu_fp16_settings.gpu_precision = ::litert::GpuOptions::Precision::kFp16;
  ::litert::Options moonshine_override_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureMoonshineGpuOptionsForTesting(gpu_fp16_settings,
                                                   moonshine_override_opts));
  EXPECT_EQ(read_precision(moonshine_override_opts),
            kLiteRtDelegatePrecisionFp16);

  // Precedence: flag > `EffectiveGpuPrecision(settings)` > metadata > default.
  lm::proto::Speech2TextMetadata parakeet_meta;
  parakeet_meta.mutable_asr_model_type()->mutable_parakeet()->set_gpu_precision(
      "fp32");
  // Metadata overrides the model default when `settings` has no override.
  ::litert::Options parakeet_meta_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureParakeetCtcGpuOptionsForTesting(
      gpu_settings, parakeet_meta_opts, &parakeet_meta));
  EXPECT_EQ(read_precision(parakeet_meta_opts), kLiteRtDelegatePrecisionFp32);

  // Runtime `EffectiveGpuPrecision(settings)` overrides embedded metadata.
  ::litert::Options parakeet_settings_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureParakeetCtcGpuOptionsForTesting(
      gpu_fp16_accum_settings, parakeet_settings_opts, &parakeet_meta));
  EXPECT_EQ(read_precision(parakeet_settings_opts),
            kLiteRtDelegatePrecisionFp16WithFp32Accum);

  // CLI flag overrides both `EffectiveGpuPrecision(settings)` and metadata.
  ::litert::Options parakeet_flag_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureParakeetCtcGpuOptionsForTesting(
      gpu_fp16_accum_settings, parakeet_flag_opts, &parakeet_meta,
      /*flag_gpu_precision=*/"fp16"));
  EXPECT_EQ(read_precision(parakeet_flag_opts), kLiteRtDelegatePrecisionFp16);

  EXPECT_THAT(
      ConfigureParakeetCtcGpuOptionsForTesting(gpu_settings, parakeet_flag_opts,
                                               nullptr, "bad_precision"),
      StatusIs(absl::StatusCode::kInvalidArgument));
  lm::proto::Speech2TextMetadata bad_parakeet_meta;
  bad_parakeet_meta.mutable_asr_model_type()
      ->mutable_parakeet()
      ->set_gpu_precision("bad_precision");
  EXPECT_THAT(ConfigureParakeetCtcGpuOptionsForTesting(
                  gpu_settings, parakeet_flag_opts, &bad_parakeet_meta),
              StatusIs(absl::StatusCode::kInvalidArgument));

  lm::proto::Speech2TextMetadata moonshine_meta;
  moonshine_meta.mutable_asr_model_type()
      ->mutable_moonshine()
      ->set_gpu_precision("fp32");
  // Metadata overrides the model default when `settings` has no override.
  ::litert::Options moonshine_meta_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureMoonshineGpuOptionsForTesting(
      gpu_settings, moonshine_meta_opts, &moonshine_meta));
  EXPECT_EQ(read_precision(moonshine_meta_opts), kLiteRtDelegatePrecisionFp32);

  // Runtime `EffectiveGpuPrecision(settings)` overrides embedded metadata.
  ::litert::Options moonshine_settings_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureMoonshineGpuOptionsForTesting(
      gpu_fp16_settings, moonshine_settings_opts, &moonshine_meta));
  EXPECT_EQ(read_precision(moonshine_settings_opts),
            kLiteRtDelegatePrecisionFp16);

  // Legacy deprecated `settings.force_fp32_on_gpu` also overrides metadata.
  {
    OmniEngine::Settings legacy_fp32_settings = gpu_settings;
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    legacy_fp32_settings.force_fp32_on_gpu = true;
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
    lm::proto::Speech2TextMetadata moonshine_fp16_meta;
    moonshine_fp16_meta.mutable_asr_model_type()
        ->mutable_moonshine()
        ->set_gpu_precision("fp16");
    ::litert::Options legacy_opts = make_gpu_fp16_options();
    EXPECT_OK(ConfigureMoonshineGpuOptionsForTesting(
        legacy_fp32_settings, legacy_opts, &moonshine_fp16_meta));
    EXPECT_EQ(read_precision(legacy_opts), kLiteRtDelegatePrecisionFp32);
  }

  // CLI flag overrides both `EffectiveGpuPrecision(settings)` and metadata.
  ::litert::Options moonshine_flag_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureMoonshineGpuOptionsForTesting(
      gpu_fp16_settings, moonshine_flag_opts, &moonshine_meta,
      /*flag_gpu_precision=*/"fp32"));
  EXPECT_EQ(read_precision(moonshine_flag_opts), kLiteRtDelegatePrecisionFp32);

  EXPECT_THAT(
      ConfigureMoonshineGpuOptionsForTesting(gpu_settings, moonshine_flag_opts,
                                             nullptr, "bad_precision"),
      StatusIs(absl::StatusCode::kInvalidArgument));
  lm::proto::Speech2TextMetadata bad_moonshine_meta;
  bad_moonshine_meta.mutable_asr_model_type()
      ->mutable_moonshine()
      ->set_gpu_precision("bad_precision");
  EXPECT_THAT(ConfigureMoonshineGpuOptionsForTesting(
                  gpu_settings, moonshine_flag_opts, &bad_moonshine_meta),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(AsrSessionTest, ParakeetTdtGpuPrecisionPrecedence) {
  auto make_gpu_fp16_options = []() -> ::litert::Options {
    auto opts = ::litert::Options::Create();
    EXPECT_TRUE(opts.HasValue());
    auto gpu_opts = opts->GetOptions<::litert::GpuOptions>();
    EXPECT_TRUE(gpu_opts.HasValue());
    EXPECT_TRUE(gpu_opts->SetPrecision(::litert::GpuOptions::Precision::kFp16)
                    .HasValue());
    return std::move(*opts);
  };
  auto read_precision = [](::litert::Options& opts) {
    auto gpu_opts = opts.GetGpuOptions();
    EXPECT_TRUE(gpu_opts.HasValue());
    LiteRtDelegatePrecision precision = kLiteRtDelegatePrecisionDefault;
    EXPECT_EQ(LrtGetGpuAcceleratorCompilationOptionsPrecision(&precision,
                                                              gpu_opts->Get()),
              kLiteRtStatusOk);
    return precision;
  };

  OmniEngine::Settings gpu_settings;
  gpu_settings.backend = OmniEngine::Settings::Backend::kGpu;

  OmniEngine::Settings cpu_settings;
  cpu_settings.backend = OmniEngine::Settings::Backend::kCpu;

  // Defaults to pure FP16 on GPU.
  ::litert::Options default_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureParakeetTdtGpuOptionsForTesting(gpu_settings,
                                                     default_opts));
  EXPECT_EQ(read_precision(default_opts), kLiteRtDelegatePrecisionFp16);

  // CPU backend leaves GPU options untouched.
  ::litert::Options cpu_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureParakeetTdtGpuOptionsForTesting(cpu_settings, cpu_opts,
                                                     nullptr, "fp32"));
  EXPECT_EQ(read_precision(cpu_opts), kLiteRtDelegatePrecisionFp16);

  // Metadata overrides the default when settings and flag are unset.
  lm::proto::Speech2TextMetadata parakeet_meta;
  parakeet_meta.mutable_asr_model_type()->mutable_parakeet()->set_gpu_precision(
      "fp32");
  ::litert::Options meta_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureParakeetTdtGpuOptionsForTesting(gpu_settings, meta_opts,
                                                     &parakeet_meta));
  EXPECT_EQ(read_precision(meta_opts), kLiteRtDelegatePrecisionFp32);

  // Runtime `EffectiveGpuPrecision(settings)` overrides metadata.
  OmniEngine::Settings gpu_fp16_accum_settings = gpu_settings;
  gpu_fp16_accum_settings.gpu_precision =
      ::litert::GpuOptions::Precision::kFp16WithFp32Accum;
  ::litert::Options settings_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureParakeetTdtGpuOptionsForTesting(
      gpu_fp16_accum_settings, settings_opts, &parakeet_meta));
  EXPECT_EQ(read_precision(settings_opts),
            kLiteRtDelegatePrecisionFp16WithFp32Accum);

  // Legacy deprecated `settings.force_fp32_on_gpu` also overrides metadata.
  {
    OmniEngine::Settings legacy_fp32_settings = gpu_settings;
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    legacy_fp32_settings.force_fp32_on_gpu = true;
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
    lm::proto::Speech2TextMetadata parakeet_fp16_meta;
    parakeet_fp16_meta.mutable_asr_model_type()
        ->mutable_parakeet()
        ->set_gpu_precision("fp16");
    ::litert::Options legacy_opts = make_gpu_fp16_options();
    EXPECT_OK(ConfigureParakeetTdtGpuOptionsForTesting(
        legacy_fp32_settings, legacy_opts, &parakeet_fp16_meta));
    EXPECT_EQ(read_precision(legacy_opts), kLiteRtDelegatePrecisionFp32);
  }

  // CLI flag overrides both `EffectiveGpuPrecision(settings)` and metadata.
  ::litert::Options flag_opts = make_gpu_fp16_options();
  EXPECT_OK(ConfigureParakeetTdtGpuOptionsForTesting(
      gpu_fp16_accum_settings, flag_opts, &parakeet_meta,
      /*flag_gpu_precision=*/"fp16"));
  EXPECT_EQ(read_precision(flag_opts), kLiteRtDelegatePrecisionFp16);

  // Invalid flag or metadata precision returns InvalidArgumentError.
  EXPECT_THAT(
      ConfigureParakeetTdtGpuOptionsForTesting(gpu_settings, flag_opts, nullptr,
                                               "bad_precision"),
      StatusIs(absl::StatusCode::kInvalidArgument));
  lm::proto::Speech2TextMetadata bad_meta;
  bad_meta.mutable_asr_model_type()->mutable_parakeet()->set_gpu_precision(
      "bad_precision");
  EXPECT_THAT(ConfigureParakeetTdtGpuOptionsForTesting(gpu_settings, flag_opts,
                                                       &bad_meta),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(AsrSessionTest, TinyGemmaAsrDefaultsAudioBackendToCpuOnGpu) {
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::TempDir()) / "dummy_tinygemma.litertlm";
  {
    std::ofstream out(model_path);
    out << "dummy";
  }

  OmniEngine::Settings gpu_settings;
  gpu_settings.backend = OmniEngine::Settings::Backend::kGpu;
  gpu_settings.num_threads = 6;
  gpu_settings.cache_dir = ":nocache";
  gpu_settings.litert_dispatch_lib_dir = "/tmp/dispatch";
  {
    ASSERT_OK_AND_ASSIGN(auto assets,
                         lm::ModelAssets::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(
        const lm::EngineSettings engine_settings,
        BuildTinyGemmaAsrLmEngineSettingsForTesting(std::move(assets),
                                                    gpu_settings));
    EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetBackend(),
              lm::Backend::GPU);
    EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetActivationDataType(),
              lm::ActivationDataType::FLOAT32);
    EXPECT_EQ(
        engine_settings.GetMainExecutorSettings().GetLitertDispatchLibDir(),
        "/tmp/dispatch");
    ASSERT_TRUE(engine_settings.GetAudioExecutorSettings().has_value());
    EXPECT_EQ(engine_settings.GetAudioExecutorSettings()->GetBackend(),
              lm::Backend::CPU);
    EXPECT_EQ(engine_settings.GetAudioExecutorSettings()->GetNumThreads(), 6);
    EXPECT_EQ(
        engine_settings.GetAudioExecutorSettings()->GetLitertDispatchLibDir(),
        "/tmp/dispatch");
  }

  // Precedence: CLI flag > `EffectiveGpuPrecision(settings)` > metadata >
  // model defaults.

  gpu_settings.gpu_precision = ::litert::GpuOptions::Precision::kFp16;
  {
    ASSERT_OK_AND_ASSIGN(auto assets,
                         lm::ModelAssets::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(
        const lm::EngineSettings engine_settings,
        BuildTinyGemmaAsrLmEngineSettingsForTesting(std::move(assets),
                                                    gpu_settings));
    EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetActivationDataType(),
              lm::ActivationDataType::FLOAT16);
    ASSERT_TRUE(engine_settings.GetAudioExecutorSettings().has_value());
    EXPECT_EQ(engine_settings.GetAudioExecutorSettings()->GetBackend(),
              lm::Backend::CPU);
  }

  // Inherited `--gpu_precision=fp16_32` (without metadata) warns and falls
  // back to `fp16` on TinyGemma-ASR's LlmExecutor.
  gpu_settings.gpu_precision =
      ::litert::GpuOptions::Precision::kFp16WithFp32Accum;
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _, HasSubstr("fp16_32")))
        .Times(1);
    log.StartCapturingLogs();
    ASSERT_OK_AND_ASSIGN(auto assets,
                         lm::ModelAssets::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(
        const lm::EngineSettings engine_settings,
        BuildTinyGemmaAsrLmEngineSettingsForTesting(std::move(assets),
                                                    gpu_settings));
    EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetActivationDataType(),
              lm::ActivationDataType::FLOAT16);
    ASSERT_TRUE(engine_settings.GetAudioExecutorSettings().has_value());
    EXPECT_EQ(engine_settings.GetAudioExecutorSettings()->GetBackend(),
              lm::Backend::CPU);
  }

  // Explicit CLI override suppresses the `fp16_32` fallback warning.
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _, HasSubstr("fp16_32")))
        .Times(0);
    log.StartCapturingLogs();
    ASSERT_OK_AND_ASSIGN(auto assets,
                         lm::ModelAssets::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(
        const lm::EngineSettings engine_settings,
        BuildTinyGemmaAsrLmEngineSettingsForTesting(
            std::move(assets), gpu_settings, nullptr,
            /*flag_gpu_precision=*/"fp32"));
    EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetActivationDataType(),
              lm::ActivationDataType::FLOAT32);
  }

  gpu_settings.gpu_precision = ::litert::GpuOptions::Precision::kFp16;

  {
    ASSERT_OK_AND_ASSIGN(auto assets,
                         lm::ModelAssets::Create(model_path.string()));
    EXPECT_THAT(BuildTinyGemmaAsrLmEngineSettingsForTesting(
                    std::move(assets), gpu_settings, nullptr, "fp16_32"),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ASSERT_OK_AND_ASSIGN(auto assets,
                         lm::ModelAssets::Create(model_path.string()));
    EXPECT_THAT(BuildTinyGemmaAsrLmEngineSettingsForTesting(
                    std::move(assets), gpu_settings, nullptr, "bad_precision"),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ASSERT_OK_AND_ASSIGN(auto assets,
                         lm::ModelAssets::Create(model_path.string()));
    EXPECT_THAT(
        BuildTinyGemmaAsrLmEngineSettingsForTesting(
            std::move(assets), gpu_settings, nullptr, "", "bad_backend"),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  OmniEngine::Settings cpu_settings;
  cpu_settings.backend = OmniEngine::Settings::Backend::kCpu;
  cpu_settings.num_threads = 6;
  cpu_settings.cache_dir = ":nocache";
  {
    ASSERT_OK_AND_ASSIGN(auto assets,
                         lm::ModelAssets::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(
        const lm::EngineSettings engine_settings,
        BuildTinyGemmaAsrLmEngineSettingsForTesting(std::move(assets),
                                                    cpu_settings));
    EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetBackend(),
              lm::Backend::CPU);
    ASSERT_TRUE(engine_settings.GetAudioExecutorSettings().has_value());
    EXPECT_EQ(engine_settings.GetAudioExecutorSettings()->GetBackend(),
              lm::Backend::CPU);
    EXPECT_EQ(engine_settings.GetAudioExecutorSettings()->GetNumThreads(), 6);
  }

  // CPU main + CPU audio emits no `fp16_32` warning even if `gpu_precision` is
  // `fp16_32`.
  {
    OmniEngine::Settings cpu_fp16_32_settings = cpu_settings;
    cpu_fp16_32_settings.gpu_precision =
        ::litert::GpuOptions::Precision::kFp16WithFp32Accum;
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _, HasSubstr("fp16_32")))
        .Times(0);
    log.StartCapturingLogs();
    ASSERT_OK_AND_ASSIGN(auto assets,
                         lm::ModelAssets::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(
        const lm::EngineSettings engine_settings,
        BuildTinyGemmaAsrLmEngineSettingsForTesting(std::move(assets),
                                                    cpu_fp16_32_settings));
    EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetBackend(),
              lm::Backend::CPU);
    ASSERT_TRUE(engine_settings.GetAudioExecutorSettings().has_value());
    EXPECT_EQ(engine_settings.GetAudioExecutorSettings()->GetBackend(),
              lm::Backend::CPU);
  }

  // CPU main + GPU audio defaults audio executor to FLOAT32 when precision is
  // unset.
  {
    ASSERT_OK_AND_ASSIGN(auto assets,
                         lm::ModelAssets::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(
        const lm::EngineSettings engine_settings,
        BuildTinyGemmaAsrLmEngineSettingsForTesting(
            std::move(assets), cpu_settings, nullptr,
            /*flag_gpu_precision=*/"", /*flag_audio_backend=*/"gpu"));
    EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetBackend(),
              lm::Backend::CPU);
    ASSERT_TRUE(engine_settings.GetAudioExecutorSettings().has_value());
    EXPECT_EQ(engine_settings.GetAudioExecutorSettings()->GetBackend(),
              lm::Backend::GPU);
    EXPECT_EQ(
        engine_settings.GetAudioExecutorSettings()->GetActivationDataType(),
        lm::ActivationDataType::FLOAT32);
  }

  // CPU main + GPU audio warns and falls back to FLOAT16 on `fp16_32`.
  {
    OmniEngine::Settings cpu_fp16_32_settings = cpu_settings;
    cpu_fp16_32_settings.gpu_precision =
        ::litert::GpuOptions::Precision::kFp16WithFp32Accum;
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _, HasSubstr("fp16_32")))
        .Times(1);
    log.StartCapturingLogs();
    ASSERT_OK_AND_ASSIGN(auto assets,
                         lm::ModelAssets::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(
        const lm::EngineSettings engine_settings,
        BuildTinyGemmaAsrLmEngineSettingsForTesting(
            std::move(assets), cpu_fp16_32_settings, nullptr,
            /*flag_gpu_precision=*/"", /*flag_audio_backend=*/"gpu"));
    ASSERT_TRUE(engine_settings.GetAudioExecutorSettings().has_value());
    EXPECT_EQ(engine_settings.GetAudioExecutorSettings()->GetBackend(),
              lm::Backend::GPU);
    EXPECT_EQ(
        engine_settings.GetAudioExecutorSettings()->GetActivationDataType(),
        lm::ActivationDataType::FLOAT16);
  }

  std::filesystem::remove(model_path);
}

}  // namespace
}  // namespace litert::omni::asr
