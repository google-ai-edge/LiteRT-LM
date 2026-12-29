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

#include "omni/omni_runner_lib.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <ios>
#include <memory>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <system_error>  // NOLINT: Required for std::error_code.
#include <utility>
#include <variant>
#include <vector>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#if !defined(_WIN32) && (!defined(__APPLE__) || !TARGET_OS_IPHONE)
#include <sys/stat.h>
#endif

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/model_utils.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_runner_flags.h"
#include "omni/omni_session.h"
#include "omni/utils/npy_reader.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/any2any_session_config.pb.h"
#include "runtime/proto/speech2text_session_config.pb.h"
#include "runtime/proto/text2image_session_config.pb.h"
#include "runtime/proto/text2speech_session_config.pb.h"
#include "runtime/util/nvidia_cache_env.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK, ASSERT_OK_AND_ASSIGN

namespace litert::omni {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::Optional;
using ::testing::StartsWith;

// Writes a minimal mono 16-bit PCM WAV file with `num_samples` samples.
absl::Status WriteTestWavFile(absl::string_view path, int sample_rate_hz,
                              int num_samples) {
  const uint16_t num_channels = 1;
  const uint16_t bits_per_sample = 16;
  const uint32_t byte_rate = static_cast<uint32_t>(sample_rate_hz) *
                             num_channels * bits_per_sample / 8;
  const uint16_t block_align = num_channels * bits_per_sample / 8;
  const uint32_t data_size = static_cast<uint32_t>(num_samples) * block_align;
  const uint32_t riff_size = 36 + data_size;

  std::ofstream out(std::string(path), std::ios::binary);
  if (!out.is_open()) {
    return absl::InternalError(
        absl::StrCat("Failed to open test WAV file for writing: ", path));
  }
  out.write("RIFF", 4);
  out.write(reinterpret_cast<const char*>(&riff_size), 4);
  out.write("WAVE", 4);
  out.write("fmt ", 4);
  const uint32_t fmt_size = 16;
  const uint16_t audio_format = 1;  // PCM.
  out.write(reinterpret_cast<const char*>(&fmt_size), 4);
  out.write(reinterpret_cast<const char*>(&audio_format), 2);
  out.write(reinterpret_cast<const char*>(&num_channels), 2);
  const uint32_t sr = static_cast<uint32_t>(sample_rate_hz);
  out.write(reinterpret_cast<const char*>(&sr), 4);
  out.write(reinterpret_cast<const char*>(&byte_rate), 4);
  out.write(reinterpret_cast<const char*>(&block_align), 2);
  out.write(reinterpret_cast<const char*>(&bits_per_sample), 2);
  out.write("data", 4);
  out.write(reinterpret_cast<const char*>(&data_size), 4);
  std::vector<int16_t> samples(num_samples, 1000);
  out.write(reinterpret_cast<const char*>(samples.data()), data_size);
  out.flush();
  if (!out.good()) {
    return absl::InternalError(
        absl::StrCat("Failed to write test WAV file: ", path));
  }
  return absl::OkStatus();
}

struct CapturedRun {
  std::string model_name;
  OmniEngine::Settings settings;
  std::vector<OmniSession::Input> inputs;
  lm::proto::Any2AnySessionConfig any2any_config;
  lm::proto::Speech2TextSessionConfig asr_config;
  lm::proto::Text2SpeechSessionConfig tts_config;
  lm::proto::Text2ImageSessionConfig t2i_config;
};

struct FakeSessionBehavior {
  std::vector<absl::StatusOr<OmniSession::Output>> process_results;
  absl::StatusOr<OmniSession::Output> flush_result = TextOutput{};
};

class FakeOmniSession : public OmniSession {
 public:
  FakeOmniSession(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
      FakeSessionBehavior behavior, CapturedRun* captured)
      : input_source_(std::move(input_source)),
        behavior_(std::move(behavior)),
        captured_(captured) {}

  void Reset() override { next_index_ = 0; }

  absl::StatusOr<Output> ProcessNext() override {
    DrainInputs();
    if (next_index_ < behavior_.process_results.size()) {
      return behavior_.process_results[next_index_++];
    }
    return absl::OutOfRangeError("End of fake stream.");
  }

  absl::StatusOr<Output> Flush() override {
    DrainInputs();
    return behavior_.flush_result;
  }

  absl::Status ProcessAsync(OutputCallback /*callback*/) override {
    return absl::UnimplementedError("ProcessAsync not used by runner.");
  }

 private:
  void DrainInputs() {
    if (captured_ == nullptr) {
      return;
    }
    while (true) {
      auto in = input_source_->GetOutput();
      if (!in.ok()) {
        break;
      }
      captured_->inputs.push_back(*std::move(in));
    }
  }

  std::unique_ptr<OmniSession::InputSource> input_source_;
  FakeSessionBehavior behavior_;
  CapturedRun* captured_;
  size_t next_index_ = 0;
};

class FakeOmniSessionFactory : public OmniSessionFactory {
 public:
  FakeOmniSessionFactory(FakeSessionBehavior behavior, CapturedRun* captured)
      : behavior_(std::move(behavior)), captured_(captured) {}

  absl::StatusOr<std::unique_ptr<OmniSession>> Create(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source)
      override {
    return std::make_unique<FakeOmniSession>(std::move(input_source), behavior_,
                                             captured_);
  }

 private:
  FakeSessionBehavior behavior_;
  CapturedRun* captured_;
};

absl::Status RegisterFakeModel(
    const std::string& model_name, absl::string_view session_config_type_id,
    FakeSessionBehavior behavior, CapturedRun* captured,
    std::optional<std::string> model_remote_url = std::nullopt,
    std::optional<std::string> metadata_type_id = std::nullopt) {
  return OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {model_name},
      .get_session_factory =
          [behavior = std::move(behavior), captured](
              absl::string_view resolved_name,
              const OmniEngine::Settings& settings,
              const MessageLite* absl_nullable session_cfg,
              const MessageLite* absl_nullable /*metadata*/,
              ::litert::Environment& /*env*/, ::litert::Options& /*options*/,
              std::shared_ptr<lm::ModelResources> absl_nullable
              /*lm_resources*/)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        if (captured != nullptr) {
          captured->model_name = std::string(resolved_name);
          captured->settings = settings;
          captured->inputs.clear();
          if (session_cfg != nullptr) {
            const std::string type_name(session_cfg->GetTypeName());
            if (type_name == "litert.lm.proto.Any2AnySessionConfig") {
              captured->any2any_config.CheckTypeAndMergeFrom(*session_cfg);
            } else if (type_name ==
                       "litert.lm.proto.Speech2TextSessionConfig") {
              captured->asr_config.CheckTypeAndMergeFrom(*session_cfg);
            } else if (type_name ==
                       "litert.lm.proto.Text2SpeechSessionConfig") {
              captured->tts_config.CheckTypeAndMergeFrom(*session_cfg);
            } else if (type_name == "litert.lm.proto.Text2ImageSessionConfig") {
              captured->t2i_config.CheckTypeAndMergeFrom(*session_cfg);
            }
          }
        }
        return std::make_unique<FakeOmniSessionFactory>(behavior, captured);
      },
      .session_config_type_id = std::string(session_config_type_id),
      .metadata_type_id = std::move(metadata_type_id),
      .model_remote_url = std::move(model_remote_url),
  });
}

std::filesystem::path MakeTestDir(absl::string_view subdir) {
  std::filesystem::path dir =
      std::filesystem::path(::testing::TempDir()) / std::string(subdir);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

TEST(OmniRunnerLibTest, RejectsMissingInputsAndBasicOptionErrors) {
  std::ostringstream out;

  // Missing audio_path, image_path, and text (also exercises default `out`).
  OmniRunnerOptions empty_options;
  EXPECT_THAT(
      RunOmniRunner(empty_options),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("--audio_path")));

  // Invalid cache_dir (parent path is a regular file).
  const std::filesystem::path dir = MakeTestDir("omni_runner_basic_errors");
  const std::filesystem::path blocking_file = dir / "regular_file";
  std::ofstream(blocking_file) << "x";
  OmniRunnerOptions bad_cache_options;
  bad_cache_options.text = "hello";
  bad_cache_options.model_name = "unused";
  bad_cache_options.cache_dir = (blocking_file / "child").string();
  EXPECT_THAT(
      RunOmniRunner(bad_cache_options, out),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("--cache_dir")));

  // Invalid backend.
  OmniRunnerOptions bad_backend_options;
  bad_backend_options.text = "hello";
  bad_backend_options.model_name = "unused";
  bad_backend_options.cache_dir = ":nocache";
  bad_backend_options.backend = "tpu";
  EXPECT_THAT(RunOmniRunner(bad_backend_options, out),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Missing both model_name and model_path.
  OmniRunnerOptions missing_model_options;
  missing_model_options.text = "hello";
  missing_model_options.cache_dir = ":nocache";
  EXPECT_THAT(
      RunOmniRunner(missing_model_options, out),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("--model_path")));

  // Unregistered model name.
  OmniRunnerOptions unknown_model_options;
  unknown_model_options.text = "hello";
  unknown_model_options.model_name = "nonexistent-omni-runner-test-model";
  unknown_model_options.cache_dir = ":nocache";
  EXPECT_THAT(RunOmniRunner(unknown_model_options, out),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(OmniRunnerLibTest, RejectsUnsupportedMetadataProtoType) {
  CapturedRun captured;
  ASSERT_OK(RegisterFakeModel(
      "runner-unsupported-meta-model", "custom.pkg.CustomSessionConfig",
      FakeSessionBehavior{}, &captured, /*model_remote_url=*/std::nullopt,
      /*metadata_type_id=*/"custom.pkg.CustomMetadata"));
  absl::Cleanup cleanup = [] {
    OmniRegistry::Get().UnregisterModel("runner-unsupported-meta-model");
  };

  OmniRunnerOptions options;
  options.model_name = "runner-unsupported-meta-model";
  options.text = "hello";
  options.cache_dir = ":nocache";
  std::ostringstream out;
  EXPECT_THAT(RunOmniRunner(options, out),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported metadata proto type")));
}

TEST(OmniRunnerLibTest, InfersModelNameFromPathAndUsesCachedRemoteModel) {
  const std::filesystem::path dir = MakeTestDir("omni_runner_infer");
  CapturedRun captured;
  FakeSessionBehavior behavior;
  behavior.process_results = {TextOutput{.confirmed_text = "ok"}};

  ASSERT_OK(RegisterFakeModel(
      "runner-infer-model", "Any2Any", behavior, &captured,
      "https://example.com/models/runner-infer-model.tflite"));
  absl::Cleanup cleanup = [] {
    OmniRegistry::Get().UnregisterModel("runner-infer-model");
  };

  // 1. Exact stem inference from file path.
  {
    OmniRunnerOptions options;
    options.model_path = (dir / "runner-infer-model.litertlm").string();
    options.text = "hi";
    options.cache_dir = ":nocache";
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_EQ(captured.model_name, "runner-infer-model");
    EXPECT_EQ(out.str(), "ok\n");
  }

  // 2. Trailing-slash directory path falls back to parent_path().filename().
  {
    OmniRunnerOptions options;
    options.model_path = (dir / "runner-infer-model").string() + "/";
    options.text = "hi";
    options.cache_dir = ":nocache";
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_EQ(captured.model_name, "runner-infer-model");
  }

  // 3. Variant suffix fallback via FindModelNameForPath.
  {
    OmniRunnerOptions options;
    options.model_path =
        (dir / "runner_infer_model_int8_gpu.litertlm").string();
    options.text = "hi";
    options.cache_dir = ":nocache";
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_EQ(captured.model_name, "runner-infer-model");
  }

  // 3b. Generic filename (`model.litertlm`) falls back to parent directory.
  {
    OmniRunnerOptions options;
    options.model_path =
        (dir / "runner_infer_model_fixed" / "model.litertlm").string();
    options.text = "hi";
    options.cache_dir = ":nocache";
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_EQ(captured.model_name, "runner-infer-model");
  }

  // 3c. Mixed-case explicit model_name resolves case-insensitively.
  {
    OmniRunnerOptions options;
    options.model_name = "Runner-Infer-Model";
    options.model_path = (dir / "custom.litertlm").string();
    options.text = "hi";
    options.cache_dir = ":nocache";
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_EQ(captured.model_name, "runner-infer-model");
  }

  // 3d. Version-dotted directory path without trailing slash preserves the
  // full versioned model name over a shorter prefix alias.
  {
    ASSERT_OK(RegisterFakeModel("runner2", "Any2Any", behavior, &captured));
    ASSERT_OK(
        RegisterFakeModel("runner2.5-omni-3b", "Any2Any", behavior, &captured));
    absl::Cleanup c = [] {
      OmniRegistry::Get().UnregisterModel("runner2");
      OmniRegistry::Get().UnregisterModel("runner2.5-omni-3b");
    };
    OmniRunnerOptions options;
    options.model_path = (dir / "runner2.5-omni-3b").string();
    options.text = "hi";
    options.cache_dir = ":nocache";
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_EQ(captured.model_name, "runner2.5-omni-3b");
  }

  // 4. Remote URL resolves into cache_dir and skips download when cached.
  {
    const std::filesystem::path cache_dir = dir / "cache";
    std::filesystem::create_directories(cache_dir);
    const std::filesystem::path cached_file =
        cache_dir / "runner-infer-model.tflite";
    std::ofstream(cached_file) << "placeholder";

    OmniRunnerOptions options;
    options.model_name = "runner-infer-model";
    options.text = "hi";
    options.cache_dir = cache_dir.string();
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_EQ(captured.settings.model_path, cached_file.string());
  }

  // 5. Extensionless remote URL defaults to `.litertlm` under cache_dir.
  {
    ASSERT_OK(RegisterFakeModel("runner-infer-noext", "Any2Any", behavior,
                                &captured, "https://example.com/models/noext"));
    absl::Cleanup c = [] {
      OmniRegistry::Get().UnregisterModel("runner-infer-noext");
    };
    const std::filesystem::path cache_dir = dir / "cache_noext";
    std::filesystem::create_directories(cache_dir);
    std::ofstream(cache_dir / "runner-infer-noext.litertlm") << "not-a-bundle";

    OmniRunnerOptions options;
    options.model_name = "runner-infer-noext";
    options.text = "hi";
    options.cache_dir = cache_dir.string();
    std::ostringstream out;
    // Reaches LitertLmLoader directly without attempting network download.
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(OmniRunnerLibTest, RejectsUninspectableCachedRemoteModelPath) {
  const std::filesystem::path dir = MakeTestDir("omni_runner_symlink_loop");
  const std::filesystem::path looping_link =
      dir / "runner-symlink-loop-model.tflite";
  std::error_code ec;
  std::filesystem::create_symlink(looping_link, looping_link, ec);
  if (ec) {
    GTEST_SKIP() << "Symlink creation unsupported in this environment: "
                 << ec.message();
  }

  CapturedRun captured;
  ASSERT_OK(RegisterFakeModel(
      "runner-symlink-loop-model", "Any2Any", FakeSessionBehavior{}, &captured,
      "https://example.com/models/runner-symlink-loop-model.tflite"));
  absl::Cleanup cleanup = [] {
    OmniRegistry::Get().UnregisterModel("runner-symlink-loop-model");
  };

  OmniRunnerOptions options;
  options.model_name = "runner-symlink-loop-model";
  options.text = "hi";
  options.cache_dir = dir.string();
  std::ostringstream out;
  EXPECT_THAT(RunOmniRunner(options, out),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Failed to check cached model path")));
}

TEST(OmniRunnerLibTest, Speech2TextValidatesInputsReadsWavAndWritesTranscript) {
  const std::filesystem::path dir = MakeTestDir("omni_runner_asr");
  const std::string wav_path = (dir / "input.wav").string();
  // > 16000 samples exercises multi-chunk ReadWavFile and kPushChunkSamples.
  ASSERT_OK(WriteTestWavFile(wav_path, /*sample_rate_hz=*/16000,
                             /*num_samples=*/20000));

  CapturedRun captured;
  FakeSessionBehavior behavior;
  behavior.process_results = {
      TextOutput{.confirmed_text = ""},  // Ignored empty chunk.
      TextOutput{.confirmed_text = "hello"},
      TextOutput{.confirmed_text = "world"},
      absl::NotFoundError("need flush"),
  };
  behavior.flush_result = TextOutput{.confirmed_text = "done"};

  ASSERT_OK(RegisterFakeModel("runner-asr-model", "Speech2Text", behavior,
                              &captured));
  absl::Cleanup cleanup = [] {
    OmniRegistry::Get().UnregisterModel("runner-asr-model");
  };

  std::ostringstream out;

  // Missing audio_path.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-asr-model";
    options.text = "unexpected";
    options.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("requires --audio_path")));
  }

  // Extra text input rejected.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-asr-model";
    options.audio_path = wav_path;
    options.text = "extra";
    options.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("only accepts --audio_path")));
  }

  // Nonexistent WAV file rejected.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-asr-model";
    options.audio_path = (dir / "missing.wav").string();
    options.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kNotFound,
                         HasSubstr("Failed to open or read WAV file")));
  }

  // Happy path with levenshtein merger + transcript file output.
  {
    const std::string transcript_path = (dir / "transcript.txt").string();
    OmniRunnerOptions options;
    options.model_name = "runner-asr-model";
    options.audio_path = wav_path;
    options.output_path = transcript_path;
    options.overlap_ratio = 0.25f;
    options.text_merger_type = "levenshtein";
    options.cache_dir = ":nocache";
    out.str("");
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_EQ(out.str(), "hello world done\n");
    EXPECT_THAT(LoadFile(transcript_path), IsOkAndHolds("hello world done\n"));
    EXPECT_FLOAT_EQ(captured.asr_config.overlap_ratio(), 0.25f);
    EXPECT_EQ(
        captured.asr_config.text_merger_type(),
        lm::proto::Speech2TextSessionConfig::TEXT_MERGER_TYPE_LEVENSHTEIN);
    // 1 AudioInputMetadata + 2 AudioInput chunks (16000 + 4000) + 1 EndOfInput.
    ASSERT_EQ(captured.inputs.size(), 4);
    EXPECT_TRUE(std::holds_alternative<AudioInputMetadata>(captured.inputs[0]));
    ASSERT_TRUE(std::holds_alternative<AudioInput>(captured.inputs[1]));
    EXPECT_EQ(std::get<AudioInput>(captured.inputs[1]).pcm_samples.size(),
              16000);
    ASSERT_TRUE(std::holds_alternative<AudioInput>(captured.inputs[2]));
    EXPECT_EQ(std::get<AudioInput>(captured.inputs[2]).pcm_samples.size(),
              4000);
    EXPECT_TRUE(std::holds_alternative<EndOfInput>(captured.inputs[3]));
  }

  // Default timestamp merger + unwritable transcript file error.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-asr-model";
    options.audio_path = wav_path;
    options.output_path = (dir / "no_such_dir" / "transcript.txt").string();
    options.text_merger_type = "timestamp";
    options.cache_dir = ":nocache";
    out.str("");
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInternal,
                         HasSubstr("Failed to open transcript file")));
    EXPECT_EQ(captured.asr_config.text_merger_type(),
              lm::proto::Speech2TextSessionConfig::TEXT_MERGER_TYPE_TIMESTAMP);
  }
}

TEST(OmniRunnerLibTest, PropagatesNonEofProcessNextError) {
  CapturedRun captured;
  FakeSessionBehavior behavior;
  behavior.process_results = {absl::DataLossError("corrupted frame")};
  ASSERT_OK(
      RegisterFakeModel("runner-err-model", "Any2Any", behavior, &captured));
  absl::Cleanup cleanup = [] {
    OmniRegistry::Get().UnregisterModel("runner-err-model");
  };

  OmniRunnerOptions options;
  options.model_name = "runner-err-model";
  options.text = "hi";
  options.cache_dir = ":nocache";
  std::ostringstream out;
  EXPECT_THAT(
      RunOmniRunner(options, out),
      StatusIs(absl::StatusCode::kDataLoss, HasSubstr("corrupted frame")));
}

TEST(OmniRunnerLibTest, Text2SpeechValidatesInputsForwardsConfigAndWritesWav) {
  const std::filesystem::path dir = MakeTestDir("omni_runner_tts");
  CapturedRun captured;
  FakeSessionBehavior behavior;
  behavior.process_results = {
      AudioOutput{.pcm_samples = {0.1f, -0.1f, 0.2f}, .sample_rate_hz = 22050},
  };
  behavior.flush_result =
      AudioOutput{.pcm_samples = {0.3f, -0.3f}, .sample_rate_hz = 22050};

  ASSERT_OK(RegisterFakeModel("runner-tts-model", "Text2Speech", behavior,
                              &captured));
  absl::Cleanup cleanup = [] {
    OmniRegistry::Get().UnregisterModel("runner-tts-model");
  };

  std::ostringstream out;

  // Missing text.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-tts-model";
    options.audio_path = "dummy.wav";
    options.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("requires --text")));
  }

  // Extra audio_path rejected.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-tts-model";
    options.text = "hello";
    options.audio_path = "dummy.wav";
    options.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("only accepts --text")));
  }

  // Default empty language falls back to "en-US" for TTS.
  {
    const std::string wav_out = (dir / "default_lang.wav").string();
    OmniRunnerOptions options;
    options.model_name = "runner-tts-model";
    options.text = "speak default";
    options.output_path = wav_out;
    options.cache_dir = ":nocache";
    captured.tts_config.Clear();
    out.str("");
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_TRUE(captured.tts_config.has_language());
    EXPECT_EQ(captured.tts_config.language(), "en-US");
  }

  // Happy path writes valid RIFF/WAVE file.
  {
    const std::string wav_out = (dir / "out.wav").string();
    OmniRunnerOptions options;
    options.model_name = "runner-tts-model";
    options.text = "speak this";
    options.language = "fr-FR";
    options.voice = "af_heart";
    options.output_path = wav_out;
    options.cache_dir = ":nocache";
    captured.tts_config.Clear();
    out.str("");
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_EQ(captured.tts_config.language(), "fr-FR");
    EXPECT_EQ(captured.tts_config.voice(), "af_heart");
    EXPECT_THAT(out.str(), HasSubstr("5 samples @ 22050 Hz"));
    ASSERT_OK_AND_ASSIGN(const std::string wav_bytes, LoadFile(wav_out));
    ASSERT_GT(wav_bytes.size(), 44);
    EXPECT_THAT(wav_bytes, StartsWith("RIFF"));
    EXPECT_EQ(wav_bytes.substr(8, 4), "WAVE");
  }

  // Unwritable WAV output path.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-tts-model";
    options.text = "speak this";
    options.output_path = (dir / "no_such_dir" / "out.wav").string();
    options.cache_dir = ":nocache";
    out.str("");
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInternal,
                         HasSubstr("Failed to open WAV file for writing")));
  }
}

TEST(OmniRunnerLibTest, Text2ImageValidatesInputsWritesPngAndChecksBounds) {
  const std::filesystem::path dir = MakeTestDir("omni_runner_t2i");
  CapturedRun captured;
  ImageOutput valid_image{
      .rgb_data = std::vector<uint8_t>(2 * 2 * 3, 128),
      .width = 2,
      .height = 2,
      .channels = 3,
  };
  FakeSessionBehavior ok_behavior;
  ok_behavior.process_results = {valid_image};

  ASSERT_OK(RegisterFakeModel("runner-t2i-model", "Text2Image", ok_behavior,
                              &captured));
  absl::Cleanup cleanup = [] {
    OmniRegistry::Get().UnregisterModel("runner-t2i-model");
  };

  std::ostringstream out;

  // Missing text.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-model";
    options.image_path = "dummy.png";
    options.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("requires --text")));
  }

  // Extra image_path rejected.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-model";
    options.text = "a cat";
    options.image_path = "dummy.png";
    options.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("only accepts --text")));
  }

  // Happy path with img_size > 0 writes valid PNG file.
  {
    const std::string png_out = (dir / "out.png").string();
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-model";
    options.text = "a mountain";
    options.img_size = 256;
    options.steps = 8;
    options.seed = 12345;
    options.output_path = png_out;
    options.cache_dir = ":nocache";
    out.str("");
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_EQ(captured.t2i_config.width(), 256);
    EXPECT_EQ(captured.t2i_config.height(), 256);
    EXPECT_EQ(captured.t2i_config.num_inference_steps(), 8);
    EXPECT_EQ(captured.t2i_config.seed(), 12345);
    EXPECT_THAT(out.str(), HasSubstr("Saved 2x2 image to"));
    ASSERT_OK_AND_ASSIGN(const std::string png_bytes, LoadFile(png_out));
    ASSERT_GT(png_bytes.size(), 8);
    EXPECT_EQ(png_bytes.substr(0, 8), "\x89PNG\r\n\x1a\n");
  }

  // Unwritable PNG path.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-model";
    options.text = "a mountain";
    options.output_path = (dir / "no_such_dir" / "out.png").string();
    options.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInternal,
                         HasSubstr("Failed to write PNG file")));
  }

  // Invalid image dimensions rejected.
  {
    FakeSessionBehavior bad_dims;
    bad_dims.process_results = {
        ImageOutput{.rgb_data = {}, .width = 0, .height = 2, .channels = 3}};
    ASSERT_OK(RegisterFakeModel("runner-t2i-bad-dims", "Text2Image", bad_dims,
                                &captured));
    absl::Cleanup c = [] {
      OmniRegistry::Get().UnregisterModel("runner-t2i-bad-dims");
    };
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-bad-dims";
    options.text = "x";
    options.output_path = (dir / "bad_dims.png").string();
    options.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Invalid image dimensions")));
  }

  // Truncated RGB buffer rejected before calling stbi_write_png.
  {
    FakeSessionBehavior short_buf;
    short_buf.process_results = {ImageOutput{
        .rgb_data = {1, 2, 3}, .width = 2, .height = 2, .channels = 3}};
    ASSERT_OK(RegisterFakeModel("runner-t2i-short-buf", "Text2Image", short_buf,
                                &captured));
    absl::Cleanup c = [] {
      OmniRegistry::Get().UnregisterModel("runner-t2i-short-buf");
    };
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-short-buf";
    options.text = "x";
    options.output_path = (dir / "short_buf.png").string();
    options.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Image buffer too small")));
  }
}

TEST(OmniRunnerLibTest, Any2AnyForwardsMultimodalInputsConfigAndProtectsMedia) {
  const std::filesystem::path dir = MakeTestDir("omni_runner_any2any");
  const std::string img_in = (dir / "in.bin").string();
  std::ofstream(img_in, std::ios::binary) << "PNG_BYTES";
  const std::string wav_in = (dir / "in.wav").string();
  // > 16000 samples verifies Any-to-Any pushes the full audio clip in one
  // AudioInput chunk rather than splitting into 1-second ASR chunks.
  ASSERT_OK(WriteTestWavFile(wav_in, /*sample_rate_hz=*/16000,
                             /*num_samples=*/20000));

  CapturedRun captured;

  // 1. Text + image + audio inputs -> text output + transcript file + optional
  // Any2AnySessionConfig fields forwarded.
  {
    FakeSessionBehavior text_behavior;
    text_behavior.process_results = {
        TextOutput{.confirmed_text = "Hel"},
        TextOutput{.confirmed_text = "lo!"},
    };
    ASSERT_OK(RegisterFakeModel("runner-a2a-text", "Any2Any", text_behavior,
                                &captured));
    absl::Cleanup c = [] {
      OmniRegistry::Get().UnregisterModel("runner-a2a-text");
    };

    const std::string transcript_path = (dir / "a2a_text.txt").string();
    OmniRunnerOptions options;
    options.model_name = "runner-a2a-text";
    options.image_path = img_in;
    options.audio_path = wav_in;
    options.text = "Describe";
    options.output_path = transcript_path;
    options.max_new_tokens = 64;
    options.temperature = 0.7f;
    options.cache_dir = ":nocache";
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_EQ(out.str(), "Hello!\n");
    EXPECT_THAT(LoadFile(transcript_path), IsOkAndHolds("Hello!\n"));
    EXPECT_FALSE(captured.any2any_config.generate_audio());
    EXPECT_FALSE(captured.any2any_config.has_generate_image());
    EXPECT_FALSE(captured.any2any_config.generate_image());
    EXPECT_FALSE(captured.any2any_config.has_system_prompt());
    EXPECT_EQ(captured.any2any_config.max_new_tokens(), 64);
    EXPECT_FALSE(captured.any2any_config.has_max_tts_tokens());
    EXPECT_FLOAT_EQ(captured.any2any_config.temperature(), 0.7f);
    EXPECT_FALSE(captured.any2any_config.has_tts_temperature());
    EXPECT_FALSE(captured.any2any_config.has_tts_top_k());
    EXPECT_FALSE(captured.any2any_config.has_voice());
    EXPECT_FALSE(captured.any2any_config.has_language());
    EXPECT_FALSE(captured.any2any_config.has_seed());
    // ImageInput + AudioInputMetadata + 1 full-clip AudioInput + TextInput +
    // EndOfInput.
    ASSERT_EQ(captured.inputs.size(), 5);
    EXPECT_TRUE(std::holds_alternative<ImageInput>(captured.inputs[0]));
    EXPECT_TRUE(std::holds_alternative<AudioInputMetadata>(captured.inputs[1]));
    ASSERT_TRUE(std::holds_alternative<AudioInput>(captured.inputs[2]));
    EXPECT_EQ(std::get<AudioInput>(captured.inputs[2]).pcm_samples.size(),
              20000);
    EXPECT_TRUE(std::holds_alternative<TextInput>(captured.inputs[3]));
    EXPECT_TRUE(std::holds_alternative<EndOfInput>(captured.inputs[4]));
  }

  // 2. generate_image=true forwards cfg_weight, image_temperature, seed and
  // does not overwrite PNG output with text transcript.
  {
    FakeSessionBehavior img_behavior;
    img_behavior.process_results = {
        TextOutput{.confirmed_text = "caption"},
        ImageOutput{.rgb_data = std::vector<uint8_t>(2 * 2 * 3, 200),
                    .width = 2,
                    .height = 2,
                    .channels = 3},
    };
    ASSERT_OK(RegisterFakeModel("runner-a2a-img", "Any2Any", img_behavior,
                                &captured));
    absl::Cleanup c = [] {
      OmniRegistry::Get().UnregisterModel("runner-a2a-img");
    };

    const std::string png_out = (dir / "a2a_out.png").string();
    OmniRunnerOptions options;
    options.model_name = "runner-a2a-img";
    options.text = "Draw a sunset";
    options.output_path = png_out;
    options.generate_image = true;
    options.cfg_weight = 5.0f;
    options.image_temperature = 1.1f;
    options.seed = 777;
    options.cache_dir = ":nocache";
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_TRUE(captured.any2any_config.has_generate_image());
    EXPECT_TRUE(captured.any2any_config.generate_image());
    EXPECT_FLOAT_EQ(captured.any2any_config.cfg_weight(), 5.0f);
    EXPECT_FLOAT_EQ(captured.any2any_config.image_temperature(), 1.1f);
    EXPECT_EQ(captured.any2any_config.seed(), 777);
    ASSERT_OK_AND_ASSIGN(const std::string png_bytes, LoadFile(png_out));
    ASSERT_GT(png_bytes.size(), 8);
    EXPECT_EQ(png_bytes.substr(0, 8), "\x89PNG\r\n\x1a\n");
  }

  // 3. Even when generate_image=false, emitting ImageOutput + TextOutput
  // preserves the PNG file and does not overwrite it with text.
  {
    FakeSessionBehavior implicit_img_behavior;
    implicit_img_behavior.process_results = {
        ImageOutput{.rgb_data = std::vector<uint8_t>(2 * 2 * 3, 50),
                    .width = 2,
                    .height = 2,
                    .channels = 3},
        TextOutput{.confirmed_text = "should not overwrite png"},
    };
    ASSERT_OK(RegisterFakeModel("runner-a2a-implicit-img", "Any2Any",
                                implicit_img_behavior, &captured));
    absl::Cleanup c = [] {
      OmniRegistry::Get().UnregisterModel("runner-a2a-implicit-img");
    };

    const std::string png_out = (dir / "a2a_implicit.png").string();
    OmniRunnerOptions options;
    options.model_name = "runner-a2a-implicit-img";
    options.text = "Draw";
    options.output_path = png_out;
    options.cache_dir = ":nocache";
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    ASSERT_OK_AND_ASSIGN(const std::string png_bytes, LoadFile(png_out));
    ASSERT_GT(png_bytes.size(), 8);
    EXPECT_EQ(png_bytes.substr(0, 8), "\x89PNG\r\n\x1a\n");
  }

  // 4. generate_audio=true writes WAV and does not overwrite with text.
  {
    FakeSessionBehavior audio_behavior;
    audio_behavior.process_results = {
        TextOutput{.confirmed_text = "spoken"},
        AudioOutput{.pcm_samples = {0.25f, -0.25f}, .sample_rate_hz = 24000},
    };
    ASSERT_OK(RegisterFakeModel("runner-a2a-audio", "Any2Any", audio_behavior,
                                &captured));
    absl::Cleanup c = [] {
      OmniRegistry::Get().UnregisterModel("runner-a2a-audio");
    };

    const std::string wav_out = (dir / "a2a_out.wav").string();
    OmniRunnerOptions options;
    options.model_name = "runner-a2a-audio";
    options.text = "Say hi";
    options.output_path = wav_out;
    options.generate_audio = true;
    options.system_prompt = "Be concise.";
    options.max_tts_tokens = 128;
    options.tts_temperature = 0.6f;
    options.tts_top_k = 20;
    options.voice = "Chelsie";
    options.language = "zh-CN";
    options.cache_dir = ":nocache";
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_TRUE(captured.any2any_config.generate_audio());
    EXPECT_EQ(captured.any2any_config.system_prompt(), "Be concise.");
    EXPECT_EQ(captured.any2any_config.max_tts_tokens(), 128);
    EXPECT_FLOAT_EQ(captured.any2any_config.tts_temperature(), 0.6f);
    EXPECT_EQ(captured.any2any_config.tts_top_k(), 20);
    EXPECT_EQ(captured.any2any_config.voice(), "Chelsie");
    EXPECT_EQ(captured.any2any_config.language(), "zh-CN");
    ASSERT_OK_AND_ASSIGN(const std::string wav_bytes, LoadFile(wav_out));
    ASSERT_GT(wav_bytes.size(), 44);
    EXPECT_THAT(wav_bytes, StartsWith("RIFF"));
  }
}

TEST(OmniRunnerFlagsTest, BuildsOptionsAndRunsFromFlags) {
  EXPECT_TRUE(BuildOmniRunnerOptionsFromFlags().language.empty());

  absl::SetFlag(&FLAGS_model_name, "flag-model");
  absl::SetFlag(&FLAGS_model_path, "/tmp/flag.litertlm");
  absl::SetFlag(&FLAGS_backend, "gpu");
  absl::SetFlag(&FLAGS_gpu_precision, "fp32");
  absl::SetFlag(&FLAGS_num_threads, 6);
  absl::SetFlag(&FLAGS_cache_dir, ":nocache");
  absl::SetFlag(&FLAGS_litert_dispatch_lib_dir, "/tmp/dispatch");
  absl::SetFlag(&FLAGS_npu_allow_cpu_fallback, true);
  absl::SetFlag(&FLAGS_audio_path, "/tmp/in.wav");
  absl::SetFlag(&FLAGS_image_path, "/tmp/in.png");
  absl::SetFlag(&FLAGS_text, "prompt");
  absl::SetFlag(&FLAGS_output_path, "/tmp/out.txt");
  absl::SetFlag(&FLAGS_generate_audio, true);
  absl::SetFlag(&FLAGS_generate_image, true);
  absl::SetFlag(&FLAGS_system_prompt, "You are helpful.");
  absl::SetFlag(&FLAGS_max_new_tokens, 256);
  absl::SetFlag(&FLAGS_max_tts_tokens, 512);
  absl::SetFlag(&FLAGS_temperature, 0.8f);
  absl::SetFlag(&FLAGS_tts_temperature, 0.7f);
  absl::SetFlag(&FLAGS_tts_top_k, 32);
  absl::SetFlag(&FLAGS_cfg_weight, 4.5f);
  absl::SetFlag(&FLAGS_image_temperature, 0.9f);
  absl::SetFlag(&FLAGS_overlap_ratio, 0.3f);
  absl::SetFlag(&FLAGS_text_merger_type, "levenshtein");
  absl::SetFlag(&FLAGS_language, "es");
  absl::SetFlag(&FLAGS_voice, "bf_emma");
  absl::SetFlag(&FLAGS_img_size, 512);
  absl::SetFlag(&FLAGS_steps, 12);
  absl::SetFlag(&FLAGS_seed, 99);
  absl::SetFlag(&FLAGS_init_latent_path, "/tmp/latents.npy");
  absl::SetFlag(&FLAGS_final_latent_path, "/tmp/final.npy");
  absl::SetFlag(&FLAGS_stage_dump_dir, "/tmp/stage_dumps");
  absl::SetFlag(&FLAGS_num_images, 12);
  absl::SetFlag(&FLAGS_prompts_file, "/tmp/prompts.txt");

  const OmniRunnerOptions opts = BuildOmniRunnerOptionsFromFlags();
  EXPECT_EQ(opts.model_name, "flag-model");
  EXPECT_EQ(opts.model_path, "/tmp/flag.litertlm");
  EXPECT_EQ(opts.backend, "gpu");
  EXPECT_EQ(opts.gpu_precision, "fp32");
  EXPECT_EQ(opts.num_threads, 6);
  EXPECT_EQ(opts.cache_dir, ":nocache");
  EXPECT_EQ(opts.litert_dispatch_lib_dir, "/tmp/dispatch");
  EXPECT_TRUE(opts.npu_allow_cpu_fallback);
  EXPECT_EQ(opts.audio_path, "/tmp/in.wav");
  EXPECT_EQ(opts.image_path, "/tmp/in.png");
  EXPECT_EQ(opts.text, "prompt");
  EXPECT_EQ(opts.output_path, "/tmp/out.txt");
  EXPECT_TRUE(opts.generate_audio);
  EXPECT_TRUE(opts.generate_image);
  EXPECT_THAT(opts.system_prompt, Optional(Eq("You are helpful.")));
  EXPECT_THAT(opts.max_new_tokens, Optional(Eq(256)));
  EXPECT_THAT(opts.max_tts_tokens, Optional(Eq(512)));
  EXPECT_THAT(opts.temperature, Optional(Eq(0.8f)));
  EXPECT_THAT(opts.tts_temperature, Optional(Eq(0.7f)));
  EXPECT_THAT(opts.tts_top_k, Optional(Eq(32)));
  EXPECT_THAT(opts.cfg_weight, Optional(Eq(4.5f)));
  EXPECT_THAT(opts.image_temperature, Optional(Eq(0.9f)));
  EXPECT_FLOAT_EQ(opts.overlap_ratio, 0.3f);
  EXPECT_EQ(opts.text_merger_type, "levenshtein");
  EXPECT_EQ(opts.language, "es");
  EXPECT_EQ(opts.voice, "bf_emma");
  EXPECT_EQ(opts.img_size, 512);
  EXPECT_EQ(opts.steps, 12);
  EXPECT_EQ(opts.seed, 99);
  EXPECT_EQ(opts.init_latent_path, "/tmp/latents.npy");
  EXPECT_EQ(opts.final_latent_path, "/tmp/final.npy");
  EXPECT_EQ(opts.stage_dump_dir, "/tmp/stage_dumps");
  EXPECT_EQ(opts.num_images, 12);
  EXPECT_EQ(opts.prompts_file, "/tmp/prompts.txt");

  // Failure path returns exit code 1 and prints ERROR to err stream.
  absl::SetFlag(&FLAGS_text, "");
  absl::SetFlag(&FLAGS_audio_path, "");
  absl::SetFlag(&FLAGS_image_path, "");
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(RunOmniRunnerFromFlags(out, err), 1);
  EXPECT_THAT(err.str(), HasSubstr("ERROR:"));

  // Success path returns exit code 0 (both explicit streams and default
  // `std::cout`/`std::cerr` arguments with empty output so stdout stays clean).
  CapturedRun captured;
  FakeSessionBehavior quiet_behavior;
  ASSERT_OK(RegisterFakeModel("runner-flags-ok-model", "Any2Any",
                              quiet_behavior, &captured));
  absl::Cleanup c = [] {
    OmniRegistry::Get().UnregisterModel("runner-flags-ok-model");
  };
  absl::SetFlag(&FLAGS_model_name, "runner-flags-ok-model");
  absl::SetFlag(&FLAGS_model_path, "");
  absl::SetFlag(&FLAGS_backend, "cpu");
  absl::SetFlag(&FLAGS_gpu_precision, "fp32");
  absl::SetFlag(&FLAGS_text, "hello");
  absl::SetFlag(&FLAGS_output_path, "");
  absl::SetFlag(&FLAGS_generate_audio, false);
  absl::SetFlag(&FLAGS_generate_image, false);
  absl::SetFlag(&FLAGS_init_latent_path, "");
  absl::SetFlag(&FLAGS_final_latent_path, "");
  absl::SetFlag(&FLAGS_stage_dump_dir, "");
  absl::SetFlag(&FLAGS_num_images, 1);
  absl::SetFlag(&FLAGS_prompts_file, "");
  out.str("");
  err.str("");
  EXPECT_EQ(RunOmniRunnerFromFlags(out, err), 0);
  EXPECT_TRUE(err.str().empty());
  EXPECT_EQ(captured.settings.gpu_precision,
            ::litert::GpuOptions::Precision::kFp32);

  // Invalid --gpu_precision fails fast with exit code 1.
  absl::SetFlag(&FLAGS_gpu_precision, "fp8");
  out.str("");
  err.str("");
  EXPECT_EQ(RunOmniRunnerFromFlags(out, err), 1);
  EXPECT_THAT(err.str(), HasSubstr("ERROR:"));

  absl::SetFlag(&FLAGS_gpu_precision, "");
  absl::SetFlag(&FLAGS_npu_allow_cpu_fallback, false);
  EXPECT_EQ(RunOmniRunnerFromFlags(), 0);
  EXPECT_EQ(captured.settings.gpu_precision, std::nullopt);
}

TEST(OmniRunnerLibTest, Text2ImageEmitsFormattedTimingLineWhenPresent) {
  const std::filesystem::path dir = MakeTestDir("omni_runner_t2i_timing");
  const std::string png_out = (dir / "timed.png").string();

  ImageGenTiming timing;
  timing.img_size = 256;
  timing.steps = 4;
  timing.seed = 42;
  timing.text_encode_ms = 12.5;
  timing.denoise_step_ms = {30.125, 29.875, 30.0, 30.25};
  timing.vae_decode_ms = 18.75;
  timing.total_ms = 152.0;

  // Verify exact R4 regex on FormatOmniT2iTimingLine.
  const std::regex kTimingRegex(
      R"(^OMNI_T2I_TIMING \{"img_size":\d+,"steps":\d+,"seed":\d+,)"
      R"("init_ms":[0-9.]+,"text_encode_ms":[0-9.]+,)"
      R"("denoise_step_ms":\[[0-9.,]+\],"vae_decode_ms":[0-9.]+,)"
      R"("total_ms":[0-9.]+\}$)");
  const std::string formatted =
      FormatOmniT2iTimingLine(timing, /*init_ms=*/456.789);
  EXPECT_TRUE(std::regex_match(formatted, kTimingRegex)) << formatted;
  EXPECT_EQ(formatted,
            "OMNI_T2I_TIMING "
            "{\"img_size\":256,\"steps\":4,\"seed\":42,\"init_ms\":456.789,"
            "\"text_encode_ms\":12.500,"
            "\"denoise_step_ms\":[30.125,29.875,30.000,30.250],"
            "\"vae_decode_ms\":18.750,\"total_ms\":152.000}");

  CapturedRun captured;
  ImageOutput timed_image{
      .rgb_data = std::vector<uint8_t>(2 * 2 * 3, 128),
      .width = 2,
      .height = 2,
      .channels = 3,
      .timing = timing,
  };
  FakeSessionBehavior behavior;
  behavior.process_results = {timed_image};
  ASSERT_OK(RegisterFakeModel("runner-t2i-timed-model", "Text2Image", behavior,
                              &captured));
  absl::Cleanup cleanup = [] {
    OmniRegistry::Get().UnregisterModel("runner-t2i-timed-model");
  };

  OmniRunnerOptions options;
  options.model_name = "runner-t2i-timed-model";
  options.text = "a timed cat";
  options.output_path = png_out;
  options.cache_dir = ":nocache";
  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));

  std::istringstream lines(out.str());
  std::string line;
  std::vector<std::string> timing_lines;
  while (std::getline(lines, line)) {
    if (line.rfind("OMNI_T2I_TIMING ", 0) == 0) {
      timing_lines.push_back(line);
    }
  }
  ASSERT_EQ(timing_lines.size(), 1);
  EXPECT_TRUE(std::regex_match(timing_lines[0], kTimingRegex))
      << timing_lines[0];
  EXPECT_THAT(timing_lines[0], HasSubstr("\"img_size\":256"));
  EXPECT_THAT(timing_lines[0], HasSubstr("\"steps\":4"));
  EXPECT_THAT(timing_lines[0], HasSubstr("\"seed\":42"));
  EXPECT_THAT(timing_lines[0], HasSubstr("\"total_ms\":152.000"));
}

std::string MakeRunnerTestNpyV1Float32(absl::Span<const int64_t> shape,
                                       absl::Span<const float> data,
                                       absl::string_view descr = "<f4") {
  std::string shape_str = "(";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) shape_str.append(", ");
    shape_str.append(std::to_string(shape[i]));
  }
  if (shape.size() == 1) shape_str.push_back(',');
  shape_str.push_back(')');
  std::string dict = absl::StrCat("{'descr': '", descr,
                                  "', 'fortran_order': False, 'shape': ",
                                  shape_str, ", }");
  const size_t pad = (64 - ((10 + dict.size() + 1) % 64)) % 64;
  dict.append(pad, ' ');
  dict.push_back('\n');
  std::string out("\x93NUMPY\x01\x00", 8);
  const uint16_t hlen = static_cast<uint16_t>(dict.size());
  out.push_back(static_cast<char>(hlen & 0xFF));
  out.push_back(static_cast<char>((hlen >> 8) & 0xFF));
  out.append(dict);
  if (!data.empty()) {
    out.append(reinterpret_cast<const char*>(data.data()),
               data.size() * sizeof(float));
  }
  return out;
}

TEST(OmniRunnerLibTest, Text2ImageInitLatentPathValidatesAndForwardsSlice) {
  const std::filesystem::path dir = MakeTestDir("omni_runner_init_latent");
  const std::string png_out = (dir / "out.png").string();
  const std::string valid_npy = (dir / "valid_k2_g16.npy").string();
  const std::string bad_dtype_npy = (dir / "bad_dtype.npy").string();

  constexpr int kK = 2;
  constexpr int kC = 128;
  constexpr int kG = 16;
  constexpr size_t kSliceElems = static_cast<size_t>(kC) * kG * kG;
  std::vector<float> values(kK * kSliceElems, 0.0f);
  for (size_t i = 0; i < kSliceElems; ++i) {
    values[i] = static_cast<float>(i) * 0.5f;
    values[kSliceElems + i] = -static_cast<float>(i) * 0.5f;
  }
  {
    const std::string bytes =
        MakeRunnerTestNpyV1Float32({kK, kC, kG, kG}, values);
    std::ofstream f(valid_npy, std::ios::binary);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(f.good());
  }
  {
    const std::string bytes = MakeRunnerTestNpyV1Float32(
        {1, kC, kG, kG}, absl::MakeConstSpan(values).subspan(0, kSliceElems),
        /*descr=*/">f4");
    std::ofstream f(bad_dtype_npy, std::ios::binary);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(f.good());
  }

  int engine_creations = 0;
  CapturedRun captured;
  ImageOutput valid_image{
      .rgb_data = std::vector<uint8_t>(2 * 2 * 3, 64),
      .width = 2,
      .height = 2,
      .channels = 3,
  };
  FakeSessionBehavior behavior;
  behavior.process_results = {valid_image};

  ASSERT_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {"runner-t2i-latent-model"},
      .get_session_factory =
          [&](absl::string_view resolved_name,
              const OmniEngine::Settings& settings,
              const MessageLite* absl_nullable,
              const MessageLite* absl_nullable, ::litert::Environment&,
              ::litert::Options&,
              std::shared_ptr<lm::ModelResources> absl_nullable)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        ++engine_creations;
        captured.model_name = std::string(resolved_name);
        captured.settings = settings;
        captured.inputs.clear();
        return std::make_unique<FakeOmniSessionFactory>(behavior, &captured);
      },
      .session_config_type_id = "Text2Image",
  }));
  ASSERT_OK(RegisterFakeModel("runner-a2a-latent-reject", "Any2Any",
                              FakeSessionBehavior{}, &captured));
  absl::Cleanup cleanup = [] {
    OmniRegistry::Get().UnregisterModel("runner-t2i-latent-model");
    OmniRegistry::Get().UnregisterModel("runner-a2a-latent-reject");
  };

  std::ostringstream out;
  // 1. Rejected on non-T2I model before engine creation.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-a2a-latent-reject";
    options.text = "hello";
    options.init_latent_path = valid_npy;
    options.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("only supported for Text-to-Image")));
  }

  // 2. Bad dtype fails fast with InvalidArgument before engine creation.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-latent-model";
    options.text = "a cat";
    options.img_size = 256;
    options.init_latent_path = bad_dtype_npy;
    options.output_path = png_out;
    options.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("<f4")));
    EXPECT_EQ(engine_creations, 0);
  }

  // 3. Shape mismatch vs --img_size fails fast before engine creation.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-latent-model";
    options.text = "a cat";
    options.img_size = 512;
    options.init_latent_path = valid_npy;
    options.output_path = png_out;
    options.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         testing::AllOf(HasSubstr("(K>=1, 128, 32, 32)"),
                                        HasSubstr("(2, 128, 16, 16)"))));
    EXPECT_EQ(engine_creations, 0);
  }

  // 4. Valid file forwards ImageGenInputMetadata with slice 0 before TextInput.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-latent-model";
    options.text = "a cat";
    options.img_size = 256;
    options.steps = 4;
    options.seed = 0;
    options.init_latent_path = valid_npy;
    options.output_path = png_out;
    options.cache_dir = ":nocache";
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_EQ(engine_creations, 1);
    ASSERT_EQ(captured.inputs.size(), 3);
    ASSERT_TRUE(
        std::holds_alternative<ImageGenInputMetadata>(captured.inputs[0]));
    const auto& meta = std::get<ImageGenInputMetadata>(captured.inputs[0]);
    EXPECT_EQ(meta.seed, 0);
    EXPECT_TRUE(meta.has_explicit_seed);
    ASSERT_TRUE(meta.init_latent.has_value());
    EXPECT_EQ(meta.init_latent->source_shape,
              (std::vector<int64_t>{kK, kC, kG, kG}));
    EXPECT_EQ(meta.init_latent->channels, kC);
    EXPECT_EQ(meta.init_latent->grid_h, kG);
    EXPECT_EQ(meta.init_latent->grid_w, kG);
    ASSERT_NE(meta.init_latent->nchw_data, nullptr);
    ASSERT_EQ(meta.init_latent->nchw_data->size(), kSliceElems);
    EXPECT_FLOAT_EQ((*meta.init_latent->nchw_data)[0], 0.0f);
    EXPECT_FLOAT_EQ((*meta.init_latent->nchw_data)[17], 8.5f);
    EXPECT_TRUE(std::holds_alternative<TextInput>(captured.inputs[1]));
    EXPECT_TRUE(std::holds_alternative<EndOfInput>(captured.inputs[2]));
  }
}

class EchoingT2iFakeSession : public OmniSession {
 public:
  EchoingT2iFakeSession(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
      std::vector<ImageGenInputMetadata>* seen_metas,
      std::vector<std::string>* seen_prompts)
      : input_source_(std::move(input_source)),
        seen_metas_(seen_metas),
        seen_prompts_(seen_prompts) {}

  void Reset() override {}

  absl::StatusOr<Output> ProcessNext() override {
    while (true) {
      auto in = input_source_->GetOutput();
      if (!in.ok()) {
        return absl::OutOfRangeError("End of fake t2i stream.");
      }
      if (std::holds_alternative<EndOfInput>(*in)) {
        return absl::OutOfRangeError("End of fake t2i stream.");
      }
      if (const auto* meta = std::get_if<ImageGenInputMetadata>(&*in)) {
        current_meta_ = *meta;
        continue;
      }
      if (const auto* text = std::get_if<TextInput>(&*in)) {
        seen_metas_->push_back(current_meta_);
        seen_prompts_->push_back(text->text);
        ImageGenTiming timing;
        timing.img_size = current_meta_.width > 0 ? current_meta_.width : 256;
        timing.steps = current_meta_.num_inference_steps > 0
                           ? current_meta_.num_inference_steps
                           : 4;
        timing.seed = current_meta_.seed;
        timing.text_encode_ms = 5.0;
        timing.denoise_step_ms.assign(timing.steps, 10.0);
        timing.vae_decode_ms = 7.0;
        timing.total_ms = 5.0 + 10.0 * timing.steps + 7.0;
        ImageOutput out_img{
            .rgb_data = std::vector<uint8_t>(2 * 2 * 3, 128),
            .width = 2,
            .height = 2,
            .channels = 3,
            .timing = std::move(timing),
        };
        if (current_meta_.capture_final_latent &&
            current_meta_.init_latent.has_value() &&
            current_meta_.init_latent->nchw_data != nullptr) {
          const auto& init = *current_meta_.init_latent;
          auto packed = TransposeNchwLatentToPacked(
              *init.nchw_data, init.channels, init.grid_h, init.grid_w);
          if (!packed.ok()) return packed.status();
          out_img.final_latent = FinalLatentTensor{
              .channels = init.channels,
              .grid_h = init.grid_h,
              .grid_w = init.grid_w,
              .packed_data = *std::move(packed),
          };
        }
        return out_img;
      }
    }
  }

  absl::StatusOr<Output> Flush() override { return EndOfOutput{}; }

  absl::Status ProcessAsync(OutputCallback) override {
    return absl::UnimplementedError("unused");
  }

 private:
  std::unique_ptr<OmniSession::InputSource> input_source_;
  ImageGenInputMetadata current_meta_;
  std::vector<ImageGenInputMetadata>* seen_metas_;
  std::vector<std::string>* seen_prompts_;
};

class CountingT2iSessionFactory : public OmniSessionFactory {
 public:
  CountingT2iSessionFactory(int* session_creations,
                            std::vector<ImageGenInputMetadata>* seen_metas,
                            std::vector<std::string>* seen_prompts)
      : session_creations_(session_creations),
        seen_metas_(seen_metas),
        seen_prompts_(seen_prompts) {}

  absl::StatusOr<std::unique_ptr<OmniSession>> Create(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source)
      override {
    ++(*session_creations_);
    return std::make_unique<EchoingT2iFakeSession>(
        std::move(input_source), seen_metas_, seen_prompts_);
  }

 private:
  int* session_creations_;
  std::vector<ImageGenInputMetadata>* seen_metas_;
  std::vector<std::string>* seen_prompts_;
};

TEST(OmniRunnerLibTest, Text2ImageMultiImagePromptsFileAndSingleSessionReuse) {
  const std::filesystem::path base_dir =
      std::filesystem::path("/tmp") / "dir";
  EXPECT_EQ(FormatIndexedOutputPath("/tmp/out.png", 1, 0), "/tmp/out.png");
  EXPECT_EQ(FormatIndexedOutputPath("", 1, 0), "/tmp/omni_output.png");
  EXPECT_EQ(FormatIndexedOutputPath((base_dir / "out.png").string(), 12, 0),
            (base_dir / "out_000.png").string());
  EXPECT_EQ(FormatIndexedOutputPath((base_dir / "out.png").string(), 12, 11),
            (base_dir / "out_011.png").string());
  EXPECT_EQ(FormatIndexedOutputPath((base_dir / "out").string(), 4, 2),
            (base_dir / "out_002.png").string());

  const std::filesystem::path dir = MakeTestDir("omni_runner_multi_image");
  // Exact 8-line canonical prompts file (982 bytes, sha256 7f710af8...).
  const std::vector<std::string> canonical_prompts = {
      "A red fox sitting in fresh snow at sunrise, soft golden light, shallow "
      "depth of field, detailed fur",
      "A portrait photo of an elderly fisherman with a gray beard and a yellow "
      "raincoat, overcast harbor in the background, natural light",
      "A hand-painted wooden sign that reads OPEN DAILY in bold white capital "
      "letters, hanging above a bakery door, morning light",
      "A wide aerial view of a river winding through an autumn forest, low fog "
      "in the valley, mountains on the horizon",
      "A modern glass and concrete library interior with tall bookshelves, a "
      "spiral staircase and warm reading lamps, wide angle",
      "A still life of a ceramic bowl of ripe peaches next to a glass of water "
      "on a linen tablecloth, soft window light, oil painting style",
      "A vintage blue bicycle leaning against a brick wall covered in ivy, "
      "rainy street, reflections on wet cobblestones, evening",
      "An isometric illustration of a tiny floating island with a lighthouse, "
      "a windmill and a waterfall, flat pastel colors, clean vector style",
  };
  const std::string prompts_path = (dir / "prompts.txt").string();
  {
    std::string content;
    for (const std::string& p : canonical_prompts) {
      content.append(p);
      content.push_back('\n');
    }
    ASSERT_EQ(content.size(), 982);
    std::ofstream f(prompts_path, std::ios::binary);
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    ASSERT_TRUE(f.good());
  }

  // K=2 init latents for G=16 (256x256) so image i uses slice i % 2.
  const std::string latents_path = (dir / "latents_k2.npy").string();
  constexpr size_t kSliceElems = 128 * 16 * 16;
  {
    std::vector<float> vals(2 * kSliceElems);
    for (size_t i = 0; i < kSliceElems; ++i) {
      vals[i] = 1.0f;
      vals[kSliceElems + i] = 2.0f;
    }
    const std::string bytes =
        MakeRunnerTestNpyV1Float32({2, 128, 16, 16}, vals);
    std::ofstream f(latents_path, std::ios::binary);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(f.good());
  }

  int engine_creations = 0;
  int session_creations = 0;
  std::vector<ImageGenInputMetadata> seen_metas;
  std::vector<std::string> seen_prompts;
  ASSERT_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {"runner-t2i-multi-model"},
      .get_session_factory =
          [&](absl::string_view, const OmniEngine::Settings&,
              const MessageLite* absl_nullable,
              const MessageLite* absl_nullable, ::litert::Environment&,
              ::litert::Options&,
              std::shared_ptr<lm::ModelResources> absl_nullable)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        ++engine_creations;
        return std::make_unique<CountingT2iSessionFactory>(
            &session_creations, &seen_metas, &seen_prompts);
      },
      .session_config_type_id = "Text2Image",
  }));
  CapturedRun dummy_captured;
  ASSERT_OK(RegisterFakeModel("runner-a2a-multi-reject", "Any2Any",
                              FakeSessionBehavior{}, &dummy_captured));
  absl::Cleanup cleanup = [] {
    OmniRegistry::Get().UnregisterModel("runner-t2i-multi-model");
    OmniRegistry::Get().UnregisterModel("runner-a2a-multi-reject");
  };

  std::ostringstream out;
  // 1. Validation failures fail fast before engine creation.
  {
    OmniRunnerOptions bad_num;
    bad_num.model_name = "runner-t2i-multi-model";
    bad_num.text = "x";
    bad_num.num_images = 0;
    bad_num.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(bad_num, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("--num_images")));

    OmniRunnerOptions non_t2i;
    non_t2i.model_name = "runner-a2a-multi-reject";
    non_t2i.text = "x";
    non_t2i.num_images = 2;
    non_t2i.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(non_t2i, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("only supported for Text-to-Image")));

    const std::string empty_prompts = (dir / "empty.txt").string();
    std::ofstream(empty_prompts) << "";
    OmniRunnerOptions empty_opt;
    empty_opt.model_name = "runner-t2i-multi-model";
    empty_opt.prompts_file = empty_prompts;
    empty_opt.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(empty_opt, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("no prompts")));

    const std::string blank_line_prompts = (dir / "blank_line.txt").string();
    std::ofstream(blank_line_prompts) << "first prompt\n\nsecond prompt\n";
    OmniRunnerOptions blank_opt;
    blank_opt.model_name = "runner-t2i-multi-model";
    blank_opt.prompts_file = blank_line_prompts;
    blank_opt.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(blank_opt, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("empty line")));

    OmniRunnerOptions missing_opt;
    missing_opt.model_name = "runner-t2i-multi-model";
    missing_opt.prompts_file = (dir / "no_such_prompts.txt").string();
    missing_opt.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(missing_opt, out),
                StatusIs(absl::StatusCode::kNotFound));

    OmniRunnerOptions dir_opt;
    dir_opt.model_name = "runner-t2i-multi-model";
    dir_opt.prompts_file = dir.string();
    dir_opt.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(dir_opt, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("not a regular file")));

#if !defined(_WIN32) && (!defined(__APPLE__) || !TARGET_OS_IPHONE)
    const std::filesystem::path fifo_path = dir / "prompts.fifo";
    ASSERT_EQ(mkfifo(fifo_path.c_str(), 0600), 0);
    OmniRunnerOptions fifo_opt;
    fifo_opt.model_name = "runner-t2i-multi-model";
    fifo_opt.prompts_file = fifo_path.string();
    fifo_opt.cache_dir = ":nocache";
    EXPECT_THAT(RunOmniRunner(fifo_opt, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("not a regular file")));
#endif
    EXPECT_EQ(engine_creations, 0);
  }

  // 2. N=12 with --prompts_file (8 lines), --seed=0, --init_latent_path (K=2):
  // single engine + single session, i mod 8 prompts, seed 0..11, i mod 2
  // latents, out_000.png..out_011.png, 12 timing lines with identical init_ms.
  {
    const std::string base_png = (dir / "bench.png").string();
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-multi-model";
    options.prompts_file = prompts_path;
    options.init_latent_path = latents_path;
    options.img_size = 256;
    options.steps = 4;
    options.seed = 0;
    options.num_images = 12;
    options.output_path = base_png;
    options.cache_dir = ":nocache";
    out.str("");
    ASSERT_OK(RunOmniRunner(options, out));

    EXPECT_EQ(engine_creations, 1);
    EXPECT_EQ(session_creations, 1);
    ASSERT_EQ(seen_prompts.size(), 12);
    ASSERT_EQ(seen_metas.size(), 12);
    EXPECT_FALSE(std::filesystem::exists(base_png));
    for (size_t i = 0; i < 12; ++i) {
      EXPECT_EQ(seen_prompts[i], canonical_prompts[i % 8]);
      EXPECT_EQ(seen_metas[i].seed, i);
      EXPECT_TRUE(seen_metas[i].has_explicit_seed);
      ASSERT_TRUE(seen_metas[i].init_latent.has_value());
      ASSERT_NE(seen_metas[i].init_latent->nchw_data, nullptr);
      EXPECT_FLOAT_EQ((*seen_metas[i].init_latent->nchw_data)[0],
                      (i % 2 == 0) ? 1.0f : 2.0f);
      // Repeated images share the immutable slice buffer without deep copies.
      EXPECT_EQ(seen_metas[i].init_latent->nchw_data.get(),
                seen_metas[i % 2].init_latent->nchw_data.get());
      const std::string expected_png =
          FormatIndexedOutputPath(base_png, 12, i);
      ASSERT_OK_AND_ASSIGN(const std::string png_bytes, LoadFile(expected_png));
      ASSERT_GT(png_bytes.size(), 8);
      EXPECT_EQ(png_bytes.substr(0, 8), "\x89PNG\r\n\x1a\n");
    }

    const std::regex kTimingRegex(
        R"(^OMNI_T2I_TIMING \{"img_size":\d+,"steps":\d+,"seed":\d+,)"
        R"("init_ms":([0-9.]+),"text_encode_ms":[0-9.]+,)"
        R"("denoise_step_ms":\[[0-9.,]+\],"vae_decode_ms":[0-9.]+,)"
        R"("total_ms":[0-9.]+\}$)");
    std::istringstream lines(out.str());
    std::string line;
    std::vector<std::string> timing_lines;
    std::string first_init_ms;
    while (std::getline(lines, line)) {
      if (line.rfind("OMNI_T2I_TIMING ", 0) == 0) {
        std::smatch m;
        ASSERT_TRUE(std::regex_match(line, m, kTimingRegex)) << line;
        if (first_init_ms.empty()) {
          first_init_ms = m[1].str();
        } else {
          EXPECT_EQ(m[1].str(), first_init_ms);
        }
        timing_lines.push_back(line);
      }
    }
    ASSERT_EQ(timing_lines.size(), 12);
    for (size_t i = 0; i < 12; ++i) {
      EXPECT_THAT(timing_lines[i],
                  HasSubstr(absl::StrCat("\"seed\":", i, ",")));
    }
  }

  // 3. N=1 with CRLF / no trailing newline prompts file writes exact
  // --output_path (not _000).
  {
    const std::string crlf_prompts = (dir / "crlf_prompts.txt").string();
    std::ofstream(crlf_prompts, std::ios::binary) << "prompt one\r\nprompt two";
    const std::string single_png = (dir / "single.png").string();
    seen_metas.clear();
    seen_prompts.clear();
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-multi-model";
    options.prompts_file = crlf_prompts;
    options.num_images = 1;
    options.seed = 7;
    options.output_path = single_png;
    options.cache_dir = ":nocache";
    out.str("");
    ASSERT_OK(RunOmniRunner(options, out));
    ASSERT_EQ(seen_prompts.size(), 1);
    EXPECT_EQ(seen_prompts[0], "prompt one");
    EXPECT_EQ(seen_metas[0].seed, 7);
    EXPECT_TRUE(std::filesystem::exists(single_png));
    EXPECT_FALSE(std::filesystem::exists(dir / "single_000.png"));
  }
}

TEST(OmniRunnerLibTest, Text2ImageEmitsParsedConfigLineBeforeEngineCreation) {
  const std::filesystem::path dir = MakeTestDir("omni_runner_t2i_config");
  const std::string png_out = (dir / "cfg.png").string();
  const std::string env_z = "LITERT_NVIDIA_TEST_Z_CONFIG";
  const std::string env_a = "LITERT_NVIDIA_TEST_A_CONFIG";
  const std::string env_bad_utf8 = "LITERT_NVIDIA_TEST_NON_UTF8";
  const std::string env_other = "OMNI_NON_NVIDIA_TEST_VAR";
  lm::SetNvidiaEnvValue(env_z, "quote\"back\\line\ntab\t");
  lm::SetNvidiaEnvValue(env_a, "alpha_val");
  lm::SetNvidiaEnvValue(env_bad_utf8, "bad\xFF\xFEutf8");
  lm::SetNvidiaEnvValue(env_other, "must_not_appear");
  absl::Cleanup unset_envs = [&] {
    lm::UnsetNvidiaEnvValue(env_z);
    lm::UnsetNvidiaEnvValue(env_a);
    lm::UnsetNvidiaEnvValue(env_bad_utf8);
    lm::UnsetNvidiaEnvValue(env_other);
  };

  std::ostringstream out;
  bool config_printed_before_engine_create = false;
  CapturedRun captured;
  ImageOutput valid_image{
      .rgb_data = std::vector<uint8_t>(2 * 2 * 3, 100),
      .width = 2,
      .height = 2,
      .channels = 3,
  };
  FakeSessionBehavior t2i_behavior;
  t2i_behavior.process_results = {valid_image};

  ASSERT_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {"runner-t2i-cfg-model"},
      .get_session_factory =
          [&](absl::string_view, const OmniEngine::Settings&,
              const MessageLite* absl_nullable,
              const MessageLite* absl_nullable, ::litert::Environment&,
              ::litert::Options&,
              std::shared_ptr<lm::ModelResources> absl_nullable)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        config_printed_before_engine_create =
            absl::StrContains(out.str(), "OMNI_T2I_CONFIG {");
        return std::make_unique<FakeOmniSessionFactory>(t2i_behavior,
                                                        &captured);
      },
      .session_config_type_id = "Text2Image",
  }));
  FakeSessionBehavior a2a_behavior;
  a2a_behavior.process_results = {TextOutput{.confirmed_text = "ok"}};
  ASSERT_OK(RegisterFakeModel("runner-a2a-no-cfg-line", "Any2Any", a2a_behavior,
                              &captured));
  absl::Cleanup cleanup = [] {
    OmniRegistry::Get().UnregisterModel("runner-t2i-cfg-model");
    OmniRegistry::Get().UnregisterModel("runner-a2a-no-cfg-line");
  };

  // 1. T2I emits exactly one flushed OMNI_T2I_CONFIG line before engine
  // creation with valid RFC 8259 JSON (even with non-UTF-8 env values) and
  // sorted LITERT_NVIDIA_* env vars.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-cfg-model";
    options.backend = "cpu";
    options.cache_dir = ":nocache";
    options.litert_dispatch_lib_dir = "/opt/dir\"with\\quotes";
    options.img_size = 0;
    options.steps = 4;
    options.seed = 42;
    options.num_images = 1;
    options.text = "a fox";
    options.npu_allow_cpu_fallback = true;
    options.output_path = png_out;
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_TRUE(config_printed_before_engine_create);

    std::istringstream lines(out.str());
    std::string line;
    std::vector<std::string> cfg_lines;
    while (std::getline(lines, line)) {
      if (line.rfind("OMNI_T2I_CONFIG ", 0) == 0) {
        cfg_lines.push_back(line);
      }
    }
    ASSERT_EQ(cfg_lines.size(), 1);
    const absl::string_view json_str =
        absl::string_view(cfg_lines[0]).substr(std::strlen("OMNI_T2I_CONFIG "));
    const nlohmann::ordered_json parsed = nlohmann::ordered_json::parse(
        json_str.begin(), json_str.end(), /*cb=*/nullptr,
        /*allow_exceptions=*/false);
    ASSERT_FALSE(parsed.is_discarded()) << json_str;
    ASSERT_TRUE(parsed.is_object());
    EXPECT_EQ(parsed.at("model_name").get<std::string>(),
              "runner-t2i-cfg-model");
    EXPECT_EQ(parsed.at("model_path").get<std::string>(), "");
    EXPECT_EQ(parsed.at("backend").get<std::string>(), "cpu");
    EXPECT_EQ(parsed.at("cache_dir").get<std::string>(), ":nocache");
    EXPECT_EQ(parsed.at("litert_dispatch_lib_dir").get<std::string>(),
              "/opt/dir\"with\\quotes");
    EXPECT_EQ(parsed.at("img_size").get<int64_t>(), 0);
    EXPECT_EQ(parsed.at("steps").get<int64_t>(), 4);
    EXPECT_EQ(parsed.at("seed").get<uint64_t>(), 42u);
    EXPECT_EQ(parsed.at("num_images").get<int64_t>(), 1);
    EXPECT_EQ(parsed.at("prompts_file").get<std::string>(), "");
    EXPECT_EQ(parsed.at("init_latent_path").get<std::string>(), "");
    EXPECT_TRUE(parsed.at("npu_allow_cpu_fallback").get<bool>());

    const auto& env_obj = parsed.at("nvidia_env");
    ASSERT_TRUE(env_obj.is_object());
    ASSERT_TRUE(env_obj.contains(env_a));
    ASSERT_TRUE(env_obj.contains(env_z));
    ASSERT_TRUE(env_obj.contains(env_bad_utf8));
    EXPECT_FALSE(env_obj.contains(env_other));
    EXPECT_EQ(env_obj.at(env_a).get<std::string>(), "alpha_val");
    EXPECT_EQ(env_obj.at(env_z).get<std::string>(), "quote\"back\\line\ntab\t");
    EXPECT_EQ(env_obj.at(env_bad_utf8).get<std::string>(),
              "bad\xEF\xBF\xBD\xEF\xBF\xBDutf8");
    // Keys in nvidia_env must be emitted in sorted order.
    std::vector<std::string> key_order;
    for (const auto& [k, unused] : env_obj.items()) {
      key_order.push_back(k);
    }
    EXPECT_TRUE(std::is_sorted(key_order.begin(), key_order.end()));
  }

  // 2. Non-T2I models must NOT emit OMNI_T2I_CONFIG.
  {
    std::ostringstream a2a_out;
    OmniRunnerOptions options;
    options.model_name = "runner-a2a-no-cfg-line";
    options.text = "hello";
    options.cache_dir = ":nocache";
    ASSERT_OK(RunOmniRunner(options, a2a_out));
    EXPECT_EQ(a2a_out.str(), "ok\n");
  }
}

TEST(OmniRunnerLibTest, Text2ImageFinalLatentPathWritesSingleAndIndexedNpy) {
  const std::filesystem::path dir = MakeTestDir("omni_runner_final_latent");
  constexpr int kK = 2;
  constexpr int kC = 128;
  constexpr int kG = 2;
  constexpr size_t kSliceElems = static_cast<size_t>(kC) * kG * kG;
  std::vector<float> init_vals(kK * kSliceElems);
  for (int k = 0; k < kK; ++k) {
    for (int p = 0; p < kC; ++p) {
      for (int i = 0; i < kG; ++i) {
        for (int j = 0; j < kG; ++j) {
          const size_t idx =
              (((static_cast<size_t>(k) * kC + p) * kG + i) * kG) + j;
          init_vals[idx] =
              static_cast<float>(k * 524288 + p * 4096 + i * 64 + j);
        }
      }
    }
  }
  const std::string init_npy = (dir / "init_k2_g2.npy").string();
  ASSERT_OK(WriteNpyV1Float32File(init_npy, {kK, kC, kG, kG}, init_vals));

  int session_creations = 0;
  std::vector<ImageGenInputMetadata> seen_metas;
  std::vector<std::string> seen_prompts;
  ASSERT_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {"runner-t2i-final-lat-model"},
      .get_session_factory =
          [&](absl::string_view, const OmniEngine::Settings&,
              const MessageLite* absl_nullable,
              const MessageLite* absl_nullable, ::litert::Environment&,
              ::litert::Options&,
              std::shared_ptr<lm::ModelResources> absl_nullable)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        return std::make_unique<CountingT2iSessionFactory>(
            &session_creations, &seen_metas, &seen_prompts);
      },
      .session_config_type_id = "Text2Image",
  }));
  CapturedRun dummy_captured;
  ASSERT_OK(RegisterFakeModel("runner-a2a-final-lat-reject", "Any2Any",
                              FakeSessionBehavior{}, &dummy_captured));
  absl::Cleanup cleanup = [] {
    OmniRegistry::Get().UnregisterModel("runner-t2i-final-lat-model");
    OmniRegistry::Get().UnregisterModel("runner-a2a-final-lat-reject");
  };

  // 1. Rejected on non-T2I model.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-a2a-final-lat-reject";
    options.text = "hi";
    options.final_latent_path = (dir / "bad.npy").string();
    options.cache_dir = ":nocache";
    std::ostringstream out;
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("--final_latent_path")));
  }

  // 2. N=1 writes exact --final_latent_path matching slice 0.
  {
    const std::string fin_single = (dir / "single_final.npy").string();
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-final-lat-model";
    options.text = "a fox";
    options.img_size = 32;
    options.init_latent_path = init_npy;
    options.final_latent_path = fin_single;
    options.output_path = (dir / "single.png").string();
    options.cache_dir = ":nocache";
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    ASSERT_OK_AND_ASSIGN(const NpyFloat32Array loaded,
                         ReadNpyFloat32File(fin_single));
    EXPECT_EQ(loaded.shape, (std::vector<int64_t>{1, kC, kG, kG}));
    EXPECT_EQ(loaded.data, std::vector<float>(init_vals.begin(),
                                              init_vals.begin() + kSliceElems));
    EXPECT_FALSE(std::filesystem::exists(dir / "single_final_000.npy"));
  }

  // 3. N=3 writes <stem>_000.npy.._002.npy matching slices 0, 1, 0.
  {
    const std::string fin_multi = (dir / "multi_final.npy").string();
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-final-lat-model";
    options.text = "a fox";
    options.img_size = 32;
    options.num_images = 3;
    options.init_latent_path = init_npy;
    options.final_latent_path = fin_multi;
    options.output_path = (dir / "multi.png").string();
    options.cache_dir = ":nocache";
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    EXPECT_FALSE(std::filesystem::exists(fin_multi));
    for (size_t i = 0; i < 3; ++i) {
      const std::string indexed_path =
          FormatIndexedOutputPath(fin_multi, 3, i, "", ".npy");
      ASSERT_OK_AND_ASSIGN(const NpyFloat32Array loaded,
                           ReadNpyFloat32File(indexed_path));
      EXPECT_EQ(loaded.shape, (std::vector<int64_t>{1, kC, kG, kG}));
      const size_t k = i % kK;
      EXPECT_EQ(loaded.data,
                std::vector<float>(init_vals.begin() + k * kSliceElems,
                                   init_vals.begin() + (k + 1) * kSliceElems));
    }
  }
}

TEST(OmniRunnerLibTest, StageDumpDirRejectedOnNonT2iAndForwardedForT2i) {
  const std::filesystem::path dir = MakeTestDir("omni_runner_stage_dump");
  int session_creations = 0;
  std::vector<ImageGenInputMetadata> seen_metas;
  std::vector<std::string> seen_prompts;
  ASSERT_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {"runner-t2i-stage-dump-model"},
      .get_session_factory =
          [&](absl::string_view, const OmniEngine::Settings&,
              const MessageLite* absl_nullable,
              const MessageLite* absl_nullable, ::litert::Environment&,
              ::litert::Options&,
              std::shared_ptr<lm::ModelResources> absl_nullable)
          -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
        return std::make_unique<CountingT2iSessionFactory>(
            &session_creations, &seen_metas, &seen_prompts);
      },
      .session_config_type_id = "Text2Image",
  }));
  CapturedRun dummy_captured;
  ASSERT_OK(RegisterFakeModel("runner-a2a-stage-dump-reject", "Any2Any",
                              FakeSessionBehavior{}, &dummy_captured));
  absl::Cleanup cleanup = [] {
    OmniRegistry::Get().UnregisterModel("runner-t2i-stage-dump-model");
    OmniRegistry::Get().UnregisterModel("runner-a2a-stage-dump-reject");
  };

  // 1. Rejected on non-T2I model.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-a2a-stage-dump-reject";
    options.text = "hi";
    options.stage_dump_dir = (dir / "bad_dump").string();
    options.cache_dir = ":nocache";
    std::ostringstream out;
    EXPECT_THAT(RunOmniRunner(options, out),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("--stage_dump_dir")));
  }

  // 2. Forwarded per-image with 0-based stage_dump_image_index on T2I.
  {
    OmniRunnerOptions options;
    options.model_name = "runner-t2i-stage-dump-model";
    options.text = "a fox";
    options.num_images = 2;
    options.stage_dump_dir = (dir / "dumps").string();
    options.output_path = (dir / "out.png").string();
    options.cache_dir = ":nocache";
    std::ostringstream out;
    ASSERT_OK(RunOmniRunner(options, out));
    ASSERT_EQ(seen_metas.size(), 2);
    EXPECT_EQ(seen_metas[0].stage_dump_dir, (dir / "dumps").string());
    EXPECT_EQ(seen_metas[0].stage_dump_image_index, 0);
    EXPECT_EQ(seen_metas[1].stage_dump_dir, (dir / "dumps").string());
    EXPECT_EQ(seen_metas[1].stage_dump_image_index, 1);
  }
}

}  // namespace
}  // namespace litert::omni
