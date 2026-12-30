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

// Test-only fake Omni model factories (ASR, TTS, T2I, Any2Any, Error) linked
// into host unit tests and `:litert-omni-test` for fast hermetic testing
// without model downloads.
//
// Each factory owns its `ThreadPool` (mirroring real factories such as
// `AsrSessionFactory`) and returns `MultiStagedSession` directly without extra
// pooling wrappers so tests exercise real `MultiStagedSession` and
// `AsyncStageScheduler` lifetimes under TSAN.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "google/protobuf/any.pb.h"
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "omni/multi_staged_session.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/framework/threadpool.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "runtime/proto/any2any_session_config.pb.h"
#include "runtime/proto/image_gen_model_type.pb.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "runtime/proto/speech2text_session_config.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "runtime/proto/text2image_session_config.pb.h"
#include "runtime/proto/text2speech_metadata.pb.h"
#include "runtime/proto/text2speech_model_type.pb.h"
#include "runtime/proto/text2speech_session_config.pb.h"

namespace litert::omni::c {
namespace {

std::string FormatSettings(const OmniEngine::Settings& settings) {
  const int gpu_prec = settings.gpu_precision.has_value()
                           ? static_cast<int>(*settings.gpu_precision)
                           : -1;
  return absl::StrFormat(
      "backend=%d|cache=%s|threads=%d|gpu_prec=%d|path=%s|url=%s|npu_url=%s|"
      "tok=%s|tok_url=%s|dispatch=%s|npu_fallback=%d",
      static_cast<int>(settings.backend), settings.cache_dir,
      settings.num_threads, gpu_prec, settings.model_path,
      settings.model_remote_url, settings.npu_model_remote_url_pattern,
      settings.tokenizer_path, settings.tokenizer_remote_url,
      settings.litert_dispatch_lib_dir,
      settings.npu_allow_cpu_fallback ? 1 : 0);
}

std::string FormatAsrConfig(const lm::proto::Speech2TextSessionConfig& config) {
  return absl::StrFormat(
      "lang=%s|overlap=%.2f|merger=%d",
      config.has_language() ? config.language() : "",
      config.has_overlap_ratio() ? config.overlap_ratio() : -1.0f,
      static_cast<int>(config.text_merger_type()));
}

std::string FormatAsrMetadata(const lm::proto::Speech2TextMetadata& meta) {
  std::string custom;
  if (meta.has_asr_model_type() && meta.asr_model_type().has_custom_model()) {
    custom = absl::StrCat(meta.asr_model_type().custom_model().type_url(), ":",
                          meta.asr_model_type().custom_model().value());
  }
  return absl::StrFormat(
      "sr=%d|ms=%d|vocab=%d|custom=%s",
      meta.has_sample_rate_hz() ? meta.sample_rate_hz() : -1,
      meta.has_input_milliseconds() ? meta.input_milliseconds() : -1,
      meta.has_vocab_size() ? meta.vocab_size() : -1, custom);
}

std::string FormatTtsConfig(const lm::proto::Text2SpeechSessionConfig& config) {
  std::string delims;
  if (config.has_text_chunk_config()) {
    for (int i = 0; i < config.text_chunk_config().delimiters_size(); ++i) {
      if (i > 0) delims += ',';
      delims += config.text_chunk_config().delimiters(i);
    }
  }
  const int include_delim =
      config.has_text_chunk_config() &&
              config.text_chunk_config().has_include_delimiter()
          ? (config.text_chunk_config().include_delimiter() ? 1 : 0)
          : -1;
  const int max_buf = config.has_text_chunk_config() &&
                              config.text_chunk_config().has_max_buffer_size()
                          ? config.text_chunk_config().max_buffer_size()
                          : -1;
  return absl::StrFormat("lang=%s|voice=%s|delims=%s|inc=%d|maxbuf=%d",
                         config.has_language() ? config.language() : "",
                         config.has_voice() ? config.voice() : "", delims,
                         include_delim, max_buf);
}

std::string FormatTtsMetadata(const lm::proto::Text2SpeechMetadata& meta) {
  std::string langs;
  for (int i = 0; i < meta.supported_languages_size(); ++i) {
    if (i > 0) langs += ',';
    langs += meta.supported_languages(i);
  }
  std::string custom;
  if (meta.has_tts_model_type() && meta.tts_model_type().has_custom_model()) {
    custom = absl::StrCat(meta.tts_model_type().custom_model().type_url(), ":",
                          meta.tts_model_type().custom_model().value());
  }
  return absl::StrFormat("out_sr=%d|langs=%s|custom=%s",
                         meta.output_sample_rate(), langs, custom);
}

std::string FormatT2iMetadata(const lm::proto::Text2ImageMetadata& meta) {
  std::string custom;
  if (meta.has_image_gen_model_type() &&
      meta.image_gen_model_type().has_custom_model()) {
    custom =
        absl::StrCat(meta.image_gen_model_type().custom_model().type_url(), ":",
                     meta.image_gen_model_type().custom_model().value());
  }
  return absl::StrFormat(
      "model_case=%d|custom=%s",
      static_cast<int>(meta.image_gen_model_type().model_type_case()), custom);
}

std::string FormatAny2AnyConfig(const lm::proto::Any2AnySessionConfig& config) {
  return absl::StrFormat(
      "gen_audio=%d|voice=%s|lang=%s|max_new=%d|max_tts=%d|temp=%.2f|"
      "top_p=%.2f|top_k=%d|tts_temp=%.2f|tts_top_p=%.2f|tts_top_k=%d|"
      "sys=%s|gen_img=%d|cfg=%.2f|img_temp=%.2f|seed=%d",
      config.has_generate_audio() ? (config.generate_audio() ? 1 : 0) : -1,
      config.has_voice() ? config.voice() : "",
      config.has_language() ? config.language() : "",
      config.has_max_new_tokens() ? config.max_new_tokens() : -1,
      config.has_max_tts_tokens() ? config.max_tts_tokens() : -1,
      config.has_temperature() ? config.temperature() : -1.0f,
      config.has_top_p() ? config.top_p() : -1.0f,
      config.has_top_k() ? config.top_k() : -1,
      config.has_tts_temperature() ? config.tts_temperature() : -1.0f,
      config.has_tts_top_p() ? config.tts_top_p() : -1.0f,
      config.has_tts_top_k() ? config.tts_top_k() : -1,
      config.has_system_prompt() ? config.system_prompt() : "",
      config.has_generate_image() ? (config.generate_image() ? 1 : 0) : -1,
      config.has_cfg_weight() ? config.cfg_weight() : -1.0f,
      config.has_image_temperature() ? config.image_temperature() : -1.0f,
      config.has_seed() ? config.seed() : int64_t{-1});
}

std::string FormatAny2AnyMetadata(const lm::proto::Any2AnyMetadata& meta) {
  std::string custom;
  if (meta.has_any2any_model_type() &&
      meta.any2any_model_type().has_custom_model()) {
    custom =
        absl::StrCat(meta.any2any_model_type().custom_model().type_url(), ":",
                     meta.any2any_model_type().custom_model().value());
  }
  return absl::StrFormat(
      "in_sr=%d|out_sr=%d|sys=%s|custom=%s",
      meta.has_input_sample_rate_hz() ? meta.input_sample_rate_hz() : -1,
      meta.has_output_sample_rate_hz() ? meta.output_sample_rate_hz() : -1,
      meta.has_system_prompt() ? meta.system_prompt() : "", custom);
}

// Wrapped-topology ASR fake stage: owns `InputSource` directly (mirroring
// `AudioInputSource` in `asr_session.cc`) so both wrapped and direct streaming
// topologies are covered.
class FakeAsrStage : public SingleThreadedStageWithDeque<Output> {
 public:
  FakeAsrStage(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
      OmniEngine::Settings settings, lm::proto::Speech2TextSessionConfig config,
      lm::proto::Speech2TextMetadata metadata)
      : input_source_(std::move(input_source)),
        settings_(std::move(settings)),
        config_(std::move(config)),
        metadata_(std::move(metadata)) {}

 protected:
  void ResetInternal() override {
    input_source_->Reset();
    sample_rate_hz_ = kDefaultInputSampleRateHz;
    num_channels_ = 1;
    finished_ = false;
  }

  bool NeedScheduleInternal() const override {
    return !finished_ &&
           (input_source_->NeedSchedule() || input_source_->HasOutput());
  }

  absl::Status ScheduleInternal() override {
    SetState(State::kRunning);
    absl::Cleanup set_idle = [this] { SetState(State::kIdle); };

    while (!finished_) {
      if (!input_source_->HasOutput()) {
        if (!input_source_->NeedSchedule()) {
          break;
        }
        absl::Status status = input_source_->Schedule();
        if (absl::IsOutOfRange(status)) {
          finished_ = true;
          break;
        }
        if (absl::IsNotFound(status)) {
          return status;
        }
        ABSL_RETURN_IF_ERROR(status);
        if (!input_source_->HasOutput()) {
          break;
        }
      }
      ABSL_ASSIGN_OR_RETURN(OmniSession::Input input,
                            input_source_->GetOutput());
      if (std::holds_alternative<EndOfInput>(input)) {
        finished_ = true;
        break;
      }
      if (const auto* meta = std::get_if<AudioInputMetadata>(&input)) {
        sample_rate_hz_ = meta->sample_rate_hz;
        num_channels_ = meta->num_channels;
        continue;
      }
      if (const auto* text = std::get_if<TextInput>(&input)) {
        if (text->text == "__meta__") {
          PushOutput(TextOutput{
              .confirmed_text = FormatAsrMetadata(metadata_),
              .unconfirmed_text = FormatSettings(settings_),
          });
          return absl::OkStatus();
        }
      }
      const auto* audio = std::get_if<AudioInput>(&input);
      if (audio == nullptr) {
        return absl::InvalidArgumentError(
            "fake-asr requires AudioInput or AudioInputMetadata.");
      }
      PushOutput(TextOutput{
          .confirmed_text =
              absl::StrFormat("asr:%zu@%dHz/%dch", audio->pcm_samples.size(),
                              sample_rate_hz_, num_channels_),
          .unconfirmed_text = FormatAsrConfig(config_),
      });
      return absl::OkStatus();
    }
    if (finished_) {
      return absl::OutOfRangeError("End of fake ASR stream.");
    }
    return absl::NotFoundError("Waiting for more audio input.");
  }

  absl::Status FlushInternal() override {
    ABSL_RETURN_IF_ERROR(input_source_->Flush());
    while (input_source_->HasOutput()) {
      ABSL_ASSIGN_OR_RETURN(OmniSession::Input input,
                            input_source_->GetOutput());
      if (std::holds_alternative<EndOfInput>(input)) {
        finished_ = true;
        break;
      }
      if (const auto* meta = std::get_if<AudioInputMetadata>(&input)) {
        sample_rate_hz_ = meta->sample_rate_hz;
        num_channels_ = meta->num_channels;
      } else if (const auto* audio = std::get_if<AudioInput>(&input)) {
        PushOutput(TextOutput{
            .confirmed_text =
                absl::StrFormat("asr:%zu@%dHz/%dch", audio->pcm_samples.size(),
                                sample_rate_hz_, num_channels_),
            .unconfirmed_text = FormatAsrConfig(config_),
        });
      }
    }
    return absl::OkStatus();
  }

 private:
  std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source_;
  OmniEngine::Settings settings_;
  lm::proto::Speech2TextSessionConfig config_;
  lm::proto::Speech2TextMetadata metadata_;
  int sample_rate_hz_ = kDefaultInputSampleRateHz;
  int num_channels_ = 1;
  bool finished_ = false;
};

class FakeAsrSessionFactory : public OmniSessionFactory {
 public:
  FakeAsrSessionFactory(OmniEngine::Settings settings,
                        lm::proto::Speech2TextSessionConfig config,
                        lm::proto::Speech2TextMetadata metadata)
      : settings_(std::move(settings)),
        config_(std::move(config)),
        metadata_(std::move(metadata)),
        pool_(std::make_unique<::litert::lm::ThreadPool>("fake_asr_pool", 2)) {}

  absl::StatusOr<std::unique_ptr<OmniSession>> Create(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source)
      override {
    auto stage = std::make_unique<FakeAsrStage>(std::move(input_source),
                                                settings_, config_, metadata_);
    Stage<Output>* raw_out = stage.get();
    std::vector<std::unique_ptr<internal::StageBase>> stages;
    stages.push_back(std::move(stage));
    return MultiStagedSession::Create(std::move(stages), raw_out, pool_.get());
  }

 private:
  OmniEngine::Settings settings_;
  lm::proto::Speech2TextSessionConfig config_;
  lm::proto::Speech2TextMetadata metadata_;
  std::unique_ptr<::litert::lm::ThreadPool> pool_;
};

// Direct-topology TTS fake stage.
class FakeTtsStage : public SingleThreadedStageWithDeque<Output> {
 public:
  FakeTtsStage(Stage<OmniSession::Input>* absl_nonnull upstream,
               OmniEngine::Settings settings,
               lm::proto::Text2SpeechSessionConfig config,
               lm::proto::Text2SpeechMetadata metadata)
      : upstream_(*upstream),
        settings_(std::move(settings)),
        config_(std::move(config)),
        metadata_(std::move(metadata)) {}

 protected:
  void ResetInternal() override { finished_ = false; }

  bool NeedScheduleInternal() const override {
    return !finished_ && upstream_.HasOutput();
  }

  absl::Status ScheduleInternal() override {
    SetState(State::kRunning);
    absl::Cleanup set_idle = [this] { SetState(State::kIdle); };

    auto item = upstream_.GetOutput();
    if (absl::IsNotFound(item.status())) {
      return absl::OkStatus();
    }
    if (!item.ok()) {
      return item.status();
    }
    if (std::holds_alternative<EndOfInput>(*item)) {
      finished_ = true;
      return HasOutput() ? absl::OkStatus()
                         : absl::OutOfRangeError("End of fake stream.");
    }
    const auto* text = std::get_if<TextInput>(&*item);
    if (text == nullptr) {
      return absl::InvalidArgumentError("fake-tts requires TextInput.");
    }
    if (text->text == "__config__") {
      PushOutput(TextOutput{
          .confirmed_text = FormatTtsConfig(config_),
          .unconfirmed_text = FormatTtsMetadata(metadata_),
      });
      return absl::OkStatus();
    }
    if (text->text == "__settings__") {
      PushOutput(TextOutput{
          .confirmed_text = FormatSettings(settings_),
          .unconfirmed_text = "",
      });
      return absl::OkStatus();
    }
    const size_t n = std::max<size_t>(1, text->text.size());
    std::vector<float> samples(n);
    for (size_t i = 0; i < n; ++i) {
      samples[i] = static_cast<float>(i + 1) * 0.1f;
    }
    PushOutput(AudioOutput{
        .pcm_samples = std::move(samples),
        .sample_rate_hz = 24000,
    });
    return absl::OkStatus();
  }

 private:
  Stage<OmniSession::Input>& upstream_;
  OmniEngine::Settings settings_;
  lm::proto::Text2SpeechSessionConfig config_;
  lm::proto::Text2SpeechMetadata metadata_;
  bool finished_ = false;
};

class FakeTtsSessionFactory : public OmniSessionFactory {
 public:
  FakeTtsSessionFactory(OmniEngine::Settings settings,
                        lm::proto::Text2SpeechSessionConfig config,
                        lm::proto::Text2SpeechMetadata metadata)
      : settings_(std::move(settings)),
        config_(std::move(config)),
        metadata_(std::move(metadata)),
        pool_(std::make_unique<::litert::lm::ThreadPool>("fake_tts_pool", 2)) {}

  absl::StatusOr<std::unique_ptr<OmniSession>> Create(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source)
      override {
    auto stage = std::make_unique<FakeTtsStage>(input_source.get(), settings_,
                                                config_, metadata_);
    Stage<Output>* raw_out = stage.get();
    std::vector<std::unique_ptr<internal::StageBase>> stages;
    stages.push_back(std::move(input_source));
    stages.push_back(std::move(stage));
    return MultiStagedSession::Create(std::move(stages), raw_out, pool_.get());
  }

 private:
  OmniEngine::Settings settings_;
  lm::proto::Text2SpeechSessionConfig config_;
  lm::proto::Text2SpeechMetadata metadata_;
  std::unique_ptr<::litert::lm::ThreadPool> pool_;
};

// Direct-topology Text2Image fake stage.
class FakeT2iStage : public SingleThreadedStageWithDeque<Output> {
 public:
  FakeT2iStage(Stage<OmniSession::Input>* absl_nonnull upstream,
               OmniEngine::Settings settings,
               lm::proto::Text2ImageSessionConfig config,
               lm::proto::Text2ImageMetadata metadata)
      : upstream_(*upstream),
        settings_(std::move(settings)),
        metadata_(std::move(metadata)),
        default_width_(config.has_width() ? config.width() : 4),
        default_height_(config.has_height() ? config.height() : 4),
        default_steps_(config.has_num_inference_steps()
                           ? config.num_inference_steps()
                           : 2),
        default_seed_(config.has_seed() ? static_cast<uint64_t>(config.seed())
                                        : 42),
        width_(default_width_),
        height_(default_height_),
        steps_(default_steps_),
        seed_(default_seed_) {}

 protected:
  void ResetInternal() override {
    width_ = default_width_;
    height_ = default_height_;
    steps_ = default_steps_;
    seed_ = default_seed_;
    finished_ = false;
  }

  bool NeedScheduleInternal() const override {
    return !finished_ && upstream_.HasOutput();
  }

  absl::Status ScheduleInternal() override {
    SetState(State::kRunning);
    absl::Cleanup set_idle = [this] { SetState(State::kIdle); };

    while (upstream_.HasOutput()) {
      ABSL_ASSIGN_OR_RETURN(OmniSession::Input item, upstream_.GetOutput());
      if (std::holds_alternative<EndOfInput>(item)) {
        finished_ = true;
        return HasOutput() ? absl::OkStatus()
                           : absl::OutOfRangeError("End of fake T2I stream.");
      }
      if (const auto* meta = std::get_if<ImageGenInputMetadata>(&item)) {
        width_ = meta->width;
        height_ = meta->height;
        steps_ = meta->num_inference_steps;
        seed_ = meta->seed;
        continue;
      }
      const auto* text = std::get_if<TextInput>(&item);
      if (text == nullptr) {
        return absl::InvalidArgumentError(
            "fake-t2i requires TextInput or ImageGenInputMetadata.");
      }
      if (text->text == "__meta__") {
        PushOutput(TextOutput{
            .confirmed_text = FormatT2iMetadata(metadata_),
            .unconfirmed_text = FormatSettings(settings_),
        });
        return absl::OkStatus();
      }
      const size_t num_bytes =
          static_cast<size_t>(width_) * static_cast<size_t>(height_) * 3;
      std::vector<uint8_t> rgb(num_bytes);
      for (size_t i = 0; i < num_bytes; ++i) {
        if (i == 0) {
          rgb[i] = static_cast<uint8_t>(steps_ & 0xFF);
        } else if (i == 1) {
          rgb[i] = static_cast<uint8_t>(seed_ & 0xFF);
        } else if (i == 2) {
          rgb[i] = static_cast<uint8_t>((seed_ >> 8) & 0xFF);
        } else {
          rgb[i] = static_cast<uint8_t>((seed_ + steps_ + i) & 0xFF);
        }
      }
      PushOutput(ImageOutput{
          .rgb_data = std::move(rgb),
          .width = width_,
          .height = height_,
          .channels = 3,
      });
      return absl::OkStatus();
    }
    return absl::OkStatus();
  }

 private:
  Stage<OmniSession::Input>& upstream_;
  OmniEngine::Settings settings_;
  lm::proto::Text2ImageMetadata metadata_;
  int default_width_;
  int default_height_;
  int default_steps_;
  uint64_t default_seed_;
  int width_;
  int height_;
  int steps_;
  uint64_t seed_;
  bool finished_ = false;
};

class FakeT2iSessionFactory : public OmniSessionFactory {
 public:
  FakeT2iSessionFactory(OmniEngine::Settings settings,
                        lm::proto::Text2ImageSessionConfig config,
                        lm::proto::Text2ImageMetadata metadata)
      : settings_(std::move(settings)),
        config_(std::move(config)),
        metadata_(std::move(metadata)),
        pool_(std::make_unique<::litert::lm::ThreadPool>("fake_t2i_pool", 2)) {}

  absl::StatusOr<std::unique_ptr<OmniSession>> Create(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source)
      override {
    auto stage = std::make_unique<FakeT2iStage>(input_source.get(), settings_,
                                                config_, metadata_);
    Stage<Output>* raw_out = stage.get();
    std::vector<std::unique_ptr<internal::StageBase>> stages;
    stages.push_back(std::move(input_source));
    stages.push_back(std::move(stage));
    return MultiStagedSession::Create(std::move(stages), raw_out, pool_.get());
  }

 private:
  OmniEngine::Settings settings_;
  lm::proto::Text2ImageSessionConfig config_;
  lm::proto::Text2ImageMetadata metadata_;
  std::unique_ptr<::litert::lm::ThreadPool> pool_;
};

// Direct-topology Any2Any fake stage handling all 7 inputs and all 5 outputs.
class FakeAny2AnyStage : public SingleThreadedStageWithDeque<Output> {
 public:
  FakeAny2AnyStage(Stage<OmniSession::Input>* absl_nonnull upstream,
                   OmniEngine::Settings settings,
                   lm::proto::Any2AnySessionConfig config,
                   lm::proto::Any2AnyMetadata metadata)
      : upstream_(*upstream),
        settings_(std::move(settings)),
        config_(std::move(config)),
        metadata_(std::move(metadata)) {}

 protected:
  void ResetInternal() override {
    sample_rate_hz_ = kDefaultInputSampleRateHz;
    num_channels_ = 1;
    finished_ = false;
  }

  bool NeedScheduleInternal() const override {
    return !finished_ && upstream_.HasOutput();
  }

  absl::Status ScheduleInternal() override {
    SetState(State::kRunning);
    absl::Cleanup set_idle = [this] { SetState(State::kIdle); };

    auto item = upstream_.GetOutput();
    if (absl::IsNotFound(item.status())) {
      return absl::OkStatus();
    }
    if (!item.ok()) {
      return item.status();
    }
    if (std::holds_alternative<EndOfInput>(*item)) {
      finished_ = true;
      return HasOutput() ? absl::OkStatus()
                         : absl::OutOfRangeError("End of fake stream.");
    }
    if (std::holds_alternative<EndOfInputTurn>(*item)) {
      PushOutput(EndOfOutputTurn{});
      return absl::OkStatus();
    }
    if (const auto* meta = std::get_if<AudioInputMetadata>(&*item)) {
      sample_rate_hz_ = meta->sample_rate_hz;
      num_channels_ = meta->num_channels;
      return absl::OkStatus();
    }
    if (const auto* audio = std::get_if<AudioInput>(&*item)) {
      PushOutput(TextOutput{
          .confirmed_text =
              absl::StrFormat("audio:%zu@%dHz/%dch", audio->pcm_samples.size(),
                              sample_rate_hz_, num_channels_),
          .unconfirmed_text = "",
      });
      return absl::OkStatus();
    }
    if (const auto* img = std::get_if<ImageInput>(&*item)) {
      PushOutput(TextOutput{
          .confirmed_text =
              absl::StrFormat("image:%dx%dx%d:%zu", img->width, img->height,
                              img->channels, img->image_bytes.size()),
          .unconfirmed_text = "",
      });
      return absl::OkStatus();
    }
    if (const auto* gen = std::get_if<ImageGenInputMetadata>(&*item)) {
      PushOutput(TextOutput{
          .confirmed_text =
              absl::StrFormat("imggen:%dx%d:%d:%u:%d", gen->width, gen->height,
                              gen->num_inference_steps, gen->seed,
                              gen->has_explicit_seed ? 1 : 0),
          .unconfirmed_text = "",
      });
      return absl::OkStatus();
    }
    if (const auto* text = std::get_if<TextInput>(&*item)) {
      if (text->text == "__config__") {
        PushOutput(TextOutput{
            .confirmed_text = FormatAny2AnyConfig(config_),
            .unconfirmed_text = FormatAny2AnyMetadata(metadata_),
        });
        return absl::OkStatus();
      }
      if (text->text == "__settings__") {
        PushOutput(TextOutput{
            .confirmed_text = FormatSettings(settings_),
            .unconfirmed_text = "",
        });
        return absl::OkStatus();
      }
      PushOutput(TextOutput{
          .confirmed_text = absl::StrCat("echo:", text->text),
          .unconfirmed_text =
              config_.has_system_prompt() ? config_.system_prompt() : "",
      });
      if (config_.generate_audio()) {
        PushOutput(AudioOutput{
            .pcm_samples = {0.25f, 0.5f, 0.75f},
            .sample_rate_hz = 24000,
        });
      }
      if (config_.generate_image()) {
        PushOutput(ImageOutput{
            .rgb_data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
            .width = 2,
            .height = 2,
            .channels = 3,
        });
      }
      return absl::OkStatus();
    }
    return absl::OkStatus();
  }

 private:
  Stage<OmniSession::Input>& upstream_;
  OmniEngine::Settings settings_;
  lm::proto::Any2AnySessionConfig config_;
  lm::proto::Any2AnyMetadata metadata_;
  int sample_rate_hz_ = kDefaultInputSampleRateHz;
  int num_channels_ = 1;
  bool finished_ = false;
};

class FakeAny2AnySessionFactory : public OmniSessionFactory {
 public:
  FakeAny2AnySessionFactory(OmniEngine::Settings settings,
                            lm::proto::Any2AnySessionConfig config,
                            lm::proto::Any2AnyMetadata metadata)
      : settings_(std::move(settings)),
        config_(std::move(config)),
        metadata_(std::move(metadata)),
        pool_(std::make_unique<::litert::lm::ThreadPool>("fake_any2any_pool",
                                                         2)) {}

  absl::StatusOr<std::unique_ptr<OmniSession>> Create(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source)
      override {
    auto stage = std::make_unique<FakeAny2AnyStage>(
        input_source.get(), settings_, config_, metadata_);
    Stage<Output>* raw_out = stage.get();
    std::vector<std::unique_ptr<internal::StageBase>> stages;
    stages.push_back(std::move(input_source));
    stages.push_back(std::move(stage));
    return MultiStagedSession::Create(std::move(stages), raw_out, pool_.get());
  }

 private:
  OmniEngine::Settings settings_;
  lm::proto::Any2AnySessionConfig config_;
  lm::proto::Any2AnyMetadata metadata_;
  std::unique_ptr<::litert::lm::ThreadPool> pool_;
};

// Error-injection and multi-chunk fake stage for deterministic testing of
// runtime errors, async stop/reuse, and edge-case outputs.
class FakeErrorStage : public SingleThreadedStageWithDeque<Output> {
 public:
  explicit FakeErrorStage(Stage<OmniSession::Input>* absl_nonnull upstream)
      : upstream_(*upstream) {}

 protected:
  void ResetInternal() override {
    finished_ = false;
    pending_error_ = absl::OkStatus();
    slow_remaining_ = 0;
    slow_index_ = 0;
    flush_error_ = absl::OkStatus();
  }

  bool NeedScheduleInternal() const override {
    return !finished_ && (!pending_error_.ok() || slow_remaining_ > 0 ||
                          upstream_.HasOutput());
  }

  absl::Status ScheduleInternal() override {
    SetState(State::kRunning);
    absl::Cleanup set_idle = [this] { SetState(State::kIdle); };

    if (!pending_error_.ok()) {
      absl::Status err = pending_error_;
      pending_error_ = absl::OkStatus();
      return err;
    }
    if (slow_remaining_ > 0) {
      PushOutput(TextOutput{
          .confirmed_text = absl::StrCat("chunk_", slow_index_++),
          .unconfirmed_text = "",
      });
      --slow_remaining_;
      return absl::OkStatus();
    }

    auto item = upstream_.GetOutput();
    if (absl::IsNotFound(item.status())) {
      return absl::OkStatus();
    }
    if (!item.ok()) {
      return item.status();
    }
    if (std::holds_alternative<EndOfInput>(*item)) {
      finished_ = true;
      return HasOutput() ? absl::OkStatus()
                         : absl::OutOfRangeError("End of fake stream.");
    }
    const auto* text = std::get_if<TextInput>(&*item);
    if (text == nullptr) {
      return absl::InvalidArgumentError("fake-error expects TextInput.");
    }
    if (text->text == "fail_internal") {
      return absl::InternalError("Injected runtime failure.");
    }
    if (text->text == "fail_unavailable") {
      return absl::UnavailableError("Injected unavailable failure.");
    }
    if (text->text == "fail_on_flush") {
      flush_error_ = absl::InternalError("Injected flush failure.");
      return absl::OkStatus();
    }
    if (text->text == "emit_then_fail") {
      PushOutput(
          TextOutput{.confirmed_text = "before_error", .unconfirmed_text = ""});
      pending_error_ = absl::DataLossError("Injected mid-stream failure.");
      return absl::OkStatus();
    }
    if (text->text == "slow_stream") {
      slow_remaining_ = 20;
      slow_index_ = 0;
      PushOutput(TextOutput{
          .confirmed_text = absl::StrCat("chunk_", slow_index_++),
          .unconfirmed_text = "",
      });
      --slow_remaining_;
      return absl::OkStatus();
    }
    if (text->text == "end_of_output") {
      PushOutput(EndOfOutput{});
      return absl::OkStatus();
    }
    if (text->text == "empty_audio") {
      PushOutput(AudioOutput{.pcm_samples = {}, .sample_rate_hz = 16000});
      return absl::OkStatus();
    }
    if (text->text == "empty_image") {
      PushOutput(
          ImageOutput{.rgb_data = {}, .width = 0, .height = 0, .channels = 3});
      return absl::OkStatus();
    }
    PushOutput(
        TextOutput{.confirmed_text = text->text, .unconfirmed_text = ""});
    return absl::OkStatus();
  }

  absl::Status FlushInternal() override {
    if (!flush_error_.ok()) {
      absl::Status err = flush_error_;
      flush_error_ = absl::OkStatus();
      return err;
    }
    return absl::OkStatus();
  }

 private:
  Stage<OmniSession::Input>& upstream_;
  bool finished_ = false;
  absl::Status pending_error_ = absl::OkStatus();
  absl::Status flush_error_ = absl::OkStatus();
  int slow_remaining_ = 0;
  int slow_index_ = 0;
};

class FakeErrorSessionFactory : public OmniSessionFactory {
 public:
  FakeErrorSessionFactory(bool fail_session_create, bool null_thread_pool)
      : fail_session_create_(fail_session_create),
        pool_(null_thread_pool ? nullptr
                               : std::make_unique<::litert::lm::ThreadPool>(
                                     "fake_error_pool", 2)) {}

  absl::StatusOr<std::unique_ptr<OmniSession>> Create(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source)
      override {
    if (fail_session_create_) {
      return absl::ResourceExhaustedError("Injected session create failure.");
    }
    auto stage = std::make_unique<FakeErrorStage>(input_source.get());
    Stage<Output>* raw_out = stage.get();
    std::vector<std::unique_ptr<internal::StageBase>> stages;
    stages.push_back(std::move(input_source));
    stages.push_back(std::move(stage));
    return MultiStagedSession::Create(std::move(stages), raw_out, pool_.get());
  }

 private:
  bool fail_session_create_;
  std::unique_ptr<::litert::lm::ThreadPool> pool_;
};

template <typename ProtoT>
ProtoT CopyProto(const MessageLite* absl_nullable msg) {
  ProtoT proto;
  if (msg != nullptr) {
    proto.CheckTypeAndMergeFrom(*msg);
  }
  return proto;
}

[[maybe_unused]] const bool kFakeModelsRegistered = [] {
  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {"fake-asr", "fake-speech2text"},
      .get_session_factory =
          [](absl::string_view /*model_name*/,
             const OmniEngine::Settings& settings,
             const MessageLite* absl_nullable session_config,
             const MessageLite* absl_nullable metadata,
             ::litert::Environment& /*env*/, ::litert::Options& /*options*/,
             std::shared_ptr<lm::ModelResources> absl_nullable
             /*lm_resources*/)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        return std::make_unique<FakeAsrSessionFactory>(
            settings,
            CopyProto<lm::proto::Speech2TextSessionConfig>(session_config),
            CopyProto<lm::proto::Speech2TextMetadata>(metadata));
      },
      .session_config_type_id = "Speech2Text",
  }));

  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {"fake-tts", "fake-text2speech"},
      .get_session_factory =
          [](absl::string_view /*model_name*/,
             const OmniEngine::Settings& settings,
             const MessageLite* absl_nullable session_config,
             const MessageLite* absl_nullable metadata,
             ::litert::Environment& /*env*/, ::litert::Options& /*options*/,
             std::shared_ptr<lm::ModelResources> absl_nullable
             /*lm_resources*/)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        return std::make_unique<FakeTtsSessionFactory>(
            settings,
            CopyProto<lm::proto::Text2SpeechSessionConfig>(session_config),
            CopyProto<lm::proto::Text2SpeechMetadata>(metadata));
      },
      .session_config_type_id = "Text2Speech",
  }));

  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {"fake-t2i", "fake-text2image"},
      .get_session_factory =
          [](absl::string_view /*model_name*/,
             const OmniEngine::Settings& settings,
             const MessageLite* absl_nullable session_config,
             const MessageLite* absl_nullable metadata,
             ::litert::Environment& /*env*/, ::litert::Options& /*options*/,
             std::shared_ptr<lm::ModelResources> absl_nullable
             /*lm_resources*/)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        return std::make_unique<FakeT2iSessionFactory>(
            settings,
            CopyProto<lm::proto::Text2ImageSessionConfig>(session_config),
            CopyProto<lm::proto::Text2ImageMetadata>(metadata));
      },
      .session_config_type_id = "Text2Image",
  }));

  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {"fake-any2any", "fake-omni"},
      .get_session_factory =
          [](absl::string_view /*model_name*/,
             const OmniEngine::Settings& settings,
             const MessageLite* absl_nullable session_config,
             const MessageLite* absl_nullable metadata,
             ::litert::Environment& /*env*/, ::litert::Options& /*options*/,
             std::shared_ptr<lm::ModelResources> absl_nullable
             /*lm_resources*/)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        return std::make_unique<FakeAny2AnySessionFactory>(
            settings,
            CopyProto<lm::proto::Any2AnySessionConfig>(session_config),
            CopyProto<lm::proto::Any2AnyMetadata>(metadata));
      },
      .session_config_type_id = "Any2Any",
  }));

  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {"fake-error"},
      .get_session_factory =
          [](absl::string_view /*model_name*/,
             const OmniEngine::Settings& settings,
             const MessageLite* absl_nullable /*session_config*/,
             const MessageLite* absl_nullable /*metadata*/,
             ::litert::Environment& /*env*/, ::litert::Options& /*options*/,
             std::shared_ptr<lm::ModelResources> absl_nullable
             /*lm_resources*/)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        if (absl::StrContains(settings.model_path, "fail_engine_create")) {
          return absl::PermissionDeniedError("Injected engine create failure.");
        }
        return std::make_unique<FakeErrorSessionFactory>(
            absl::StrContains(settings.model_path, "fail_session_create"),
            absl::StrContains(settings.model_path, "null_thread_pool"));
      },
      .session_config_type_id = "Any2Any",
  }));

  return true;
}();

}  // namespace
}  // namespace litert::omni::c
