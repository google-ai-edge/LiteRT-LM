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

#include "omni/speech2text/parakeet_ctc.h"

#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "omni/base/litert_runner.h"
#include "omni/base/model_cache.h"
#include "omni/base/model_utils.h"
#include "omni/multi_staged_session.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "omni/speech2text/asr_session.h"
#include "omni/speech2text/audio_source.h"
#include "omni/speech2text/ctc_decoder.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "support/tokenizer/tokenizer.h"

ABSL_FLAG(std::string, parakeet_ctc_gpu_precision, "",
          "Optional GPU precision override for Parakeet CTC "
          "('', 'fp16', 'fp16_32', 'fp32').");

namespace litert::omni::asr {
namespace {

constexpr absl::string_view kModelNames[] = {
    "parakeet-ctc-0.6b",
    "parakeet-ctc-0.6b-int8",
    "parakeet-ctc",
    "parakeet-ctc-int8",
};

// Resolves configs and instantiates encoder, decoder, and sessions on demand.
class ParakeetCtcSessionFactory : public AsrSessionFactory {
 public:
  static lm::proto::Speech2TextMetadata ResolveMetadata(
      const MessageLite* absl_nullable metadata) {
    lm::proto::Speech2TextMetadata resolved;
    if (metadata != nullptr) {
      resolved.CheckTypeAndMergeFrom(*metadata);
    }
    if (!resolved.has_asr_model_type()) {
      resolved.mutable_asr_model_type()->mutable_parakeet();
    }
    auto* mel = resolved.mutable_log_mel_spectrogram_config();
    if (!mel->has_n_fft()) mel->set_n_fft(512);
    if (!mel->has_n_frames()) mel->set_n_frames(500);
    if (!mel->has_transpose()) mel->set_transpose(true);
    if (!mel->has_preemphasis()) mel->set_preemphasis(0.97f);
    if (!mel->has_slaney_mel()) mel->set_slaney_mel(true);
    if (!mel->has_power_spectrum()) mel->set_power_spectrum(true);
    if (!mel->has_mel_floor()) mel->set_mel_floor(5.960464477539063e-08f);
    return resolved;
  }

  ParakeetCtcSessionFactory(
      const OmniEngine::Settings& settings,
      const MessageLite* absl_nullable session_config,
      const MessageLite* absl_nullable metadata, ::litert::Environment env,
      std::shared_ptr<lm::ModelResources> absl_nullable lm_resources,
      std::unique_ptr<::litert::support::Tokenizer> absl_nonnull tokenizer,
      std::unique_ptr<::litert::CompiledModel> absl_nonnull compiled_model)
      : AsrSessionFactory(settings, session_config, metadata, std::move(env),
                          std::move(lm_resources), std::move(tokenizer)),
        compiled_model_(std::move(compiled_model)) {}

 protected:
  bool ShouldEnableWarmStart() const override { return true; }

  absl::StatusOr<std::unique_ptr<MultiStagedSession>> CreateWithAudioSource(
      std::unique_ptr<AudioSource> absl_nonnull audio_source) override {
    auto encoder = std::make_unique<LiteRtRunnerImpl>(compiled_model_.get());
    ABSL_ASSIGN_OR_RETURN(auto decoder,
                          CtcDecoder::Create(metadata().vocab_size()));
    return CreateMultiStagedSession(std::move(audio_source), std::move(encoder),
                                    std::move(decoder));
  }

 private:
  std::unique_ptr<::litert::CompiledModel> absl_nonnull compiled_model_;
};

absl::Status ConfigureParakeetCtcGpuOptions(
    const OmniEngine::Settings& settings, ::litert::Options& options,
    const lm::proto::Speech2TextMetadata* absl_nullable metadata,
    absl::string_view flag_gpu_precision) {
  ::litert::GpuOptions::Precision default_precision =
      ::litert::GpuOptions::Precision::kFp16;
  if (metadata != nullptr && metadata->asr_model_type().has_parakeet() &&
      metadata->asr_model_type().parakeet().has_gpu_precision()) {
    ABSL_ASSIGN_OR_RETURN(
        std::optional<::litert::GpuOptions::Precision> parsed_meta,
        ParseGpuPrecision(
            metadata->asr_model_type().parakeet().gpu_precision()));
    if (parsed_meta.has_value()) {
      default_precision = *parsed_meta;
    }
  }
  ABSL_ASSIGN_OR_RETURN(
      std::optional<::litert::GpuOptions::Precision> parsed_flag,
      ParseGpuPrecision(flag_gpu_precision));

  // Default to pure FP16 on GPU (Layer-0 rescaling keeps activations within
  // FP16 range), with precedence: flag > `EffectiveGpuPrecision(settings)` >
  // metadata > default.
  if (settings.backend == OmniEngine::Settings::Backend::kGpu) {
    auto gpu_options = options.GetGpuOptions();
    if (gpu_options.HasValue()) {
      ABSL_RETURN_IF_ERROR(SetGpuPrecisionAndUpdateCacheKey(
          *gpu_options,
          ResolveGpuPrecision(parsed_flag, EffectiveGpuPrecision(settings),
                              /*force_fp32_on_gpu=*/false, default_precision)));
    }
  }
  return absl::OkStatus();
}

// Instantiates common objects shared among sessions, then returns the session
// factory.
absl::StatusOr<std::unique_ptr<OmniSessionFactory>>
GetParakeetCtcSessionFactory(
    absl::string_view model_name, const OmniEngine::Settings& settings,
    const MessageLite* absl_nullable session_config,
    const MessageLite* absl_nullable metadata, ::litert::Environment& env,
    ::litert::Options& options,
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
  lm::proto::Speech2TextMetadata resolved_metadata =
      ParakeetCtcSessionFactory::ResolveMetadata(metadata);
  ABSL_RETURN_IF_ERROR(ConfigureParakeetCtcGpuOptions(
      settings, options, &resolved_metadata,
      absl::GetFlag(FLAGS_parakeet_ctc_gpu_precision)));
  ABSL_ASSIGN_OR_RETURN(
      auto compiled_model,
      CreateCompiledModel(
          settings, env, options, lm_resources.get(),
          lm::proto::Speech2TextMetadata::TF_LITE_AUDIO_ENCODER));
  ABSL_ASSIGN_OR_RETURN(
      auto tokenizer,
      CreateTokenizer(lm_resources.get(), settings.tokenizer_path));
  return std::make_unique<ParakeetCtcSessionFactory>(
      settings, session_config, &resolved_metadata, std::move(env),
      std::move(lm_resources), std::move(tokenizer), std::move(compiled_model));
}

[[maybe_unused]] const bool kParakeetCtcRegistered = [] {
  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {std::begin(kModelNames), std::end(kModelNames)},
      .get_session_factory = &GetParakeetCtcSessionFactory,
      .session_config_type_id = "Speech2Text",
      .model_remote_url =
          "https://huggingface.co/litert-community/parakeet-ctc-0.6b/resolve/"
          "main/parakeet_ctc_0.6b_5s_i8.litertlm",
  }));
  return true;
}();

}  // namespace

absl::Status ConfigureParakeetCtcGpuOptionsForTesting(
    const OmniEngine::Settings& settings, ::litert::Options& options,
    const lm::proto::Speech2TextMetadata* absl_nullable metadata,
    absl::string_view flag_gpu_precision) {
  return ConfigureParakeetCtcGpuOptions(settings, options, metadata,
                                        flag_gpu_precision);
}

}  // namespace litert::omni::asr
