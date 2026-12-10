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

#include "omni/speech2text/tinygemma_asr.h"

#include <cstddef>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "omni/base/litert_lm_engine_runner.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_utils.h"
#include "omni/multi_staged_session.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "omni/speech2text/asr_session.h"
#include "omni/speech2text/audio_source.h"
#include "omni/speech2text/lm_engine_decoder.h"
#include "runtime/components/model_resources.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "runtime/proto/speech2text_session_config.pb.h"
#include "support/tokenizer/tokenizer.h"

ABSL_FLAG(std::string, tinygemma_asr_gpu_precision, "",
          "Optional GPU precision override for TinyGemma-ASR LLM "
          "('', 'fp16', 'fp32').");
ABSL_FLAG(std::string, tinygemma_asr_audio_backend, "",
          "Optional backend override for TinyGemma-ASR audio encoder "
          "('', 'cpu', 'gpu', 'npu').");

namespace litert::omni::asr {
namespace {

constexpr absl::string_view kModelNames[] = {
    "tinygemma-asr",
    "tinygemma-asr-int8",
};

constexpr absl::string_view kDefaultPrompt =
    "Transcribe the following speech segment: ";
constexpr int kDefaultMaxOutputTokens = 128;

// Resolves configs and instantiates encoder, decoder, and sessions on demand.
class TinyGemmaAsrSessionFactory : public AsrSessionFactory {
 public:
  static lm::proto::Speech2TextSessionConfig ResolveSessionConfig(
      const MessageLite* absl_nullable session_config) {
    lm::proto::Speech2TextSessionConfig resolved;
    if (session_config != nullptr) {
      resolved.CheckTypeAndMergeFrom(*session_config);
    }
    if (!resolved.has_text_merger_type() ||
        resolved.text_merger_type() ==
            lm::proto::Speech2TextSessionConfig::TEXT_MERGER_TYPE_UNSPECIFIED) {
      resolved.set_text_merger_type(
          lm::proto::Speech2TextSessionConfig::TEXT_MERGER_TYPE_LEVENSHTEIN);
    }
    return resolved;
  }

  static lm::proto::Speech2TextMetadata ResolveMetadata(
      const MessageLite* absl_nullable metadata) {
    lm::proto::Speech2TextMetadata resolved;
    if (metadata != nullptr) {
      resolved.CheckTypeAndMergeFrom(*metadata);
    }
    if (!resolved.has_decode_stop_token_id()) {
      resolved.set_decode_stop_token_id(1);
    }
    auto* mel = resolved.mutable_log_mel_spectrogram_config();
    if (!mel->has_n_fft()) mel->set_n_fft(512);
    if (!mel->has_n_mels()) mel->set_n_mels(128);
    if (!mel->has_n_frames()) mel->set_n_frames(500);
    if (!mel->has_fft_length()) mel->set_fft_length(1024);
    if (!mel->has_input_scale()) mel->set_input_scale(32768.0f);
    if (!mel->has_preemphasis()) mel->set_preemphasis(0.97f);
    if (!mel->has_mel_low_hz()) mel->set_mel_low_hz(125.0f);
    if (!mel->has_mel_high_hz()) mel->set_mel_high_hz(7500.0f);
    if (!mel->has_mel_floor()) mel->set_mel_floor(1e-6f);
    if (!mel->has_normalize_mel()) mel->set_normalize_mel(true);
    if (!mel->has_add_floor_to_mel_before_log()) {
      mel->set_add_floor_to_mel_before_log(false);
    }
    if (!mel->has_transpose()) mel->set_transpose(true);
    return resolved;
  }

  TinyGemmaAsrSessionFactory(
      const OmniEngine::Settings& settings,
      const MessageLite* absl_nullable session_config,
      const MessageLite* absl_nullable metadata, ::litert::Environment env,
      std::shared_ptr<lm::ModelResources> absl_nullable lm_resources,
      std::unique_ptr<::litert::support::Tokenizer> absl_nonnull tokenizer,
      std::unique_ptr<LiteRtLmEngineRunner> absl_nonnull lm_engine_runner)
      : AsrSessionFactory(settings, session_config, metadata, std::move(env),
                          std::move(lm_resources), std::move(tokenizer)),
        lm_engine_runner_(std::move(lm_engine_runner)) {}

 protected:
  absl::StatusOr<std::unique_ptr<MultiStagedSession>> CreateWithAudioSource(
      std::unique_ptr<AudioSource> absl_nonnull audio_source) override {
    const auto& mel = metadata().log_mel_spectrogram_config();
    const size_t n_frames = mel.n_frames() > 0 ? mel.n_frames() : 500;
    const size_t n_mels = mel.n_mels() > 0 ? mel.n_mels() : 128;
    const size_t buffer_size_bytes = n_frames * n_mels * sizeof(float);
    auto encoder = std::make_unique<PassthroughRunner>(
        std::vector<size_t>{buffer_size_bytes});
    std::vector<int> start_token_ids(
        metadata().decode_start_token_ids().begin(),
        metadata().decode_start_token_ids().end());
    ABSL_ASSIGN_OR_RETURN(
        auto decoder, LmEngineDecoder::Create(
                          lm_engine_runner_.get(), std::string(kDefaultPrompt),
                          kDefaultMaxOutputTokens, std::move(start_token_ids),
                          metadata().decode_stop_token_id(),
                          metadata().decode_skip_until_token_id()));
    return CreateMultiStagedSession(std::move(audio_source), std::move(encoder),
                                    std::move(decoder));
  }

 private:
  std::unique_ptr<LiteRtLmEngineRunner> absl_nonnull lm_engine_runner_;
};

absl::StatusOr<lm::EngineSettings> BuildTinyGemmaAsrLmEngineSettings(
    lm::ModelAssets model_assets, const OmniEngine::Settings& settings,
    [[maybe_unused]] const lm::proto::Speech2TextMetadata* absl_nullable
        metadata,
    absl::string_view flag_gpu_precision,
    absl::string_view flag_audio_backend) {
  ModelOptions lm_options = ToLmModelOptions(settings);
  lm::Backend audio_backend = lm_options.backend;
  // tinygemma-asr's JAX USM Conformer audio encoder contains rank 5-6 ops
  // unsupported by WebGPU, so keep the audio encoder on CPU while running the
  // Gemma-3 LLM on GPU in FP32 by default (post-FFW RMSNorm activations reach
  // ~4,179 so `x^2` overflows FP16 `65504`). GPU precision overrides follow
  // precedence: CLI flag > `EffectiveGpuPrecision(settings)` > metadata proto >
  // model default.
  if (lm_options.backend == lm::Backend::GPU) {
    audio_backend = lm::Backend::CPU;
  }

  std::optional<::litert::GpuOptions::Precision> metadata_gpu_precision;

  ABSL_ASSIGN_OR_RETURN(
      std::optional<::litert::GpuOptions::Precision> parsed_flag,
      ParseGpuPrecision(flag_gpu_precision));
  if (parsed_flag == ::litert::GpuOptions::Precision::kFp16WithFp32Accum) {
    return absl::InvalidArgumentError(
        "--tinygemma_asr_gpu_precision=fp16_32 is not supported by "
        "LlmExecutor; use fp16 or fp32.");
  }
  if (!flag_audio_backend.empty()) {
    ABSL_ASSIGN_OR_RETURN(audio_backend,
                          lm::GetBackendFromString(flag_audio_backend));
  }

  const std::optional<::litert::GpuOptions::Precision> settings_gpu_precision =
      EffectiveGpuPrecision(settings);
  if (parsed_flag.has_value()) {
    lm_options.gpu_precision = *parsed_flag;
  } else if (settings_gpu_precision.has_value()) {
    if (*settings_gpu_precision ==
        ::litert::GpuOptions::Precision::kFp16WithFp32Accum) {
      if (lm_options.backend == lm::Backend::GPU ||
          audio_backend == lm::Backend::GPU) {
        ABSL_LOG(WARNING)
            << "TinyGemma-ASR LLM does not support fp16_32 (LlmExecutor only "
               "supports fp16 or fp32); falling back to fp16.";
      }
      lm_options.gpu_precision = ::litert::GpuOptions::Precision::kFp16;
    } else {
      lm_options.gpu_precision = *settings_gpu_precision;
    }
  } else if (metadata_gpu_precision.has_value()) {
    lm_options.gpu_precision = *metadata_gpu_precision;
  } else if (lm_options.backend == lm::Backend::GPU ||
             audio_backend == lm::Backend::GPU) {
    lm_options.gpu_precision = ::litert::GpuOptions::Precision::kFp32;
  }

  ABSL_ASSIGN_OR_RETURN(auto engine_settings,
                        lm::EngineSettings::CreateDefault(
                            std::move(model_assets), lm_options.backend,
                            /*vision_backend=*/std::nullopt,
                            /*audio_backend=*/audio_backend));
  if (lm_options.backend == lm::Backend::CPU && lm_options.num_threads > 0) {
    lm::CpuConfig cpu_config;
    cpu_config.number_of_threads = lm_options.num_threads;
    engine_settings.GetMutableMainExecutorSettings().SetBackendConfig(
        cpu_config);
  }
  if (audio_backend == lm::Backend::CPU && lm_options.num_threads > 0 &&
      engine_settings.GetMutableAudioExecutorSettings().has_value()) {
    engine_settings.GetMutableAudioExecutorSettings()->SetNumThreads(
        lm_options.num_threads);
  }
  if (lm_options.backend == lm::Backend::GPU) {
    engine_settings.GetMutableMainExecutorSettings().SetActivationDataType(
        ResolveGpuActivationDataType(lm_options));
  }
  if (audio_backend == lm::Backend::GPU &&
      engine_settings.GetMutableAudioExecutorSettings().has_value()) {
    engine_settings.GetMutableAudioExecutorSettings()->SetActivationDataType(
        ResolveGpuActivationDataType(lm_options));
  }
  if (!lm_options.cache_dir.empty()) {
    engine_settings.GetMutableMainExecutorSettings().SetCacheDir(
        lm_options.cache_dir);
    if (engine_settings.GetMutableAudioExecutorSettings().has_value()) {
      engine_settings.GetMutableAudioExecutorSettings()->SetCacheDir(
          lm_options.cache_dir);
    }
  }
  if (!lm_options.litert_dispatch_lib_dir.empty()) {
    engine_settings.GetMutableMainExecutorSettings().SetLitertDispatchLibDir(
        lm_options.litert_dispatch_lib_dir);
    if (engine_settings.GetMutableAudioExecutorSettings().has_value()) {
      engine_settings.GetMutableAudioExecutorSettings()
          ->SetLitertDispatchLibDir(lm_options.litert_dispatch_lib_dir);
    }
  }
  return engine_settings;
}

// Instantiates common objects shared among sessions, then returns the session
// factory.
absl::StatusOr<std::unique_ptr<OmniSessionFactory>>
GetTinyGemmaAsrSessionFactory(
    absl::string_view model_name, const OmniEngine::Settings& settings,
    const MessageLite* absl_nullable session_config,
    const MessageLite* absl_nullable metadata, ::litert::Environment& env,
    ::litert::Options& /*options*/,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  if (!absl::c_linear_search(kModelNames, model_name)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unexpected model_name: ", model_name));
  }
  if (lm_resources == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "lm_resources must not be null (model_path: ", settings.model_path,
        ")."));
  }
  lm::proto::Speech2TextSessionConfig resolved_session_config =
      TinyGemmaAsrSessionFactory::ResolveSessionConfig(session_config);
  lm::proto::Speech2TextMetadata resolved_metadata =
      TinyGemmaAsrSessionFactory::ResolveMetadata(metadata);
  ABSL_RETURN_IF_ERROR(CheckFileReadable(settings.model_path));
  ABSL_ASSIGN_OR_RETURN(auto model_assets,
                        lm::ModelAssets::Create(settings.model_path));
  ABSL_ASSIGN_OR_RETURN(
      auto engine_settings,
      BuildTinyGemmaAsrLmEngineSettings(
          std::move(model_assets), settings, &resolved_metadata,
          absl::GetFlag(FLAGS_tinygemma_asr_gpu_precision),
          absl::GetFlag(FLAGS_tinygemma_asr_audio_backend)));
  ABSL_ASSIGN_OR_RETURN(auto lm_engine_runner,
                        CreateLmEngineRunner(std::move(engine_settings)));
  ABSL_ASSIGN_OR_RETURN(
      auto tokenizer,
      CreateTokenizer(lm_resources.get(), settings.tokenizer_path));
  return std::make_unique<TinyGemmaAsrSessionFactory>(
      settings, &resolved_session_config, &resolved_metadata, std::move(env),
      std::move(lm_resources), std::move(tokenizer),
      std::move(lm_engine_runner));
}

[[maybe_unused]] const bool kTinyGemmaAsrRegistered = [] {
  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {std::begin(kModelNames), std::end(kModelNames)},
      .get_session_factory = &GetTinyGemmaAsrSessionFactory,
      .session_config_type_id = "Speech2Text",
      .model_remote_url =
          "https://huggingface.co/litert-community/TinyGemma-ASR/resolve/main/"
          "tiny_gemma_asr_5s_i8.litertlm",
  }));
  return true;
}();

}  // namespace

absl::StatusOr<lm::EngineSettings> BuildTinyGemmaAsrLmEngineSettingsForTesting(
    lm::ModelAssets model_assets, const OmniEngine::Settings& settings,
    const lm::proto::Speech2TextMetadata* absl_nullable metadata,
    absl::string_view flag_gpu_precision,
    absl::string_view flag_audio_backend) {
  return BuildTinyGemmaAsrLmEngineSettings(std::move(model_assets), settings,
                                           metadata, flag_gpu_precision,
                                           flag_audio_backend);
}

}  // namespace litert::omni::asr
