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

#include "omni/any2any/minicpm_o.h"

#include <cstdint>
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
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "omni/any2any/any2any_session.h"
#include "omni/any2any/minicpm_o/minicpm_o_factory.h"
#include "omni/any2any/minicpm_o/minicpm_o_model_config.h"
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "runtime/proto/any2any_session_config.pb.h"

ABSL_FLAG(std::string, minicpm_o_llm_gpu_precision, "",
          "Optional GPU precision override for MiniCPM-o llm_backbone "
          "('', 'fp16', 'fp32').");
ABSL_FLAG(std::string, minicpm_o_vision_gpu_precision, "",
          "Optional GPU precision override for MiniCPM-o vision_encoder "
          "('', 'fp16', 'fp16_32', 'fp32').");
ABSL_FLAG(std::string, minicpm_o_audio_gpu_precision, "",
          "Optional GPU precision override for MiniCPM-o audio_encoder "
          "('', 'fp16', 'fp16_32', 'fp32').");
ABSL_FLAG(std::string, minicpm_o_tts_gpu_precision, "",
          "Optional GPU precision override for MiniCPM-o tts_projector and "
          "tts_decoder ('', 'fp16', 'fp16_32', 'fp32').");
ABSL_FLAG(std::string, minicpm_o_vocoder_gpu_precision, "",
          "Optional GPU precision override for MiniCPM-o audio_vocoder "
          "('', 'fp16', 'fp16_32', 'fp32').");

namespace litert::omni::any2any {
namespace {

constexpr absl::string_view kModelNames[] = {
    "minicpm-o-4.5",
    "minicpm-o-4_5",
    "minicpm-o",
    "minicpm_o",
    "openbmb/minicpm-o-4.5",
    "openbmb/MiniCPM-o-4_5",
    "openbmb/MiniCPM-o-4.5",
};

absl::Status ApplyPrecisionFlag(absl::string_view flag_value,
                                std::optional<GpuOptions::Precision>& target) {
  ABSL_ASSIGN_OR_RETURN(std::optional<GpuOptions::Precision> parsed,
                        ParseGpuPrecision(flag_value));
  if (parsed.has_value()) {
    target = *parsed;
  }
  return absl::OkStatus();
}

absl::StatusOr<MiniCpmOModelConfig> ResolveMiniCpmOConfig(
    const lm::proto::Any2AnyMetadata& resolved_metadata,
    const OmniEngine::Settings& settings) {
  MiniCpmOModelConfig config;
  // Precedence: CLI flag > `EffectiveGpuPrecision(settings)` > embedded
  // metadata > model default.
  ABSL_RETURN_IF_ERROR(
      PopulateMiniCpmOConfigFromProto(resolved_metadata, config));
  ABSL_ASSIGN_OR_RETURN(
      std::optional<GpuOptions::Precision> llm_flag_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_minicpm_o_llm_gpu_precision)));
  if (llm_flag_precision == GpuOptions::Precision::kFp16WithFp32Accum) {
    return absl::InvalidArgumentError(
        "--minicpm_o_llm_gpu_precision=fp16_32 is not supported by "
        "llm_backbone; use fp16 or fp32.");
  }
  if (const std::optional<GpuOptions::Precision> settings_gpu_precision =
          EffectiveGpuPrecision(settings);
      settings_gpu_precision.has_value()) {
    if (!llm_flag_precision.has_value() &&
        *settings_gpu_precision == GpuOptions::Precision::kFp16WithFp32Accum) {
      ABSL_LOG(WARNING)
          << "MiniCPM-o llm_backbone does not support fp16_32 (LlmExecutor "
             "only supports fp16 or fp32); falling back to fp16.";
      config.llm_gpu_precision = GpuOptions::Precision::kFp16;
    } else if (!llm_flag_precision.has_value()) {
      config.llm_gpu_precision = *settings_gpu_precision;
    }
    config.vision_gpu_precision = *settings_gpu_precision;
    config.audio_gpu_precision = *settings_gpu_precision;
    config.tts_gpu_precision = *settings_gpu_precision;
    config.vocoder_gpu_precision = *settings_gpu_precision;
  }
  if (llm_flag_precision.has_value()) {
    config.llm_gpu_precision = *llm_flag_precision;
  }
  ABSL_RETURN_IF_ERROR(
      ApplyPrecisionFlag(absl::GetFlag(FLAGS_minicpm_o_vision_gpu_precision),
                         config.vision_gpu_precision));
  ABSL_RETURN_IF_ERROR(
      ApplyPrecisionFlag(absl::GetFlag(FLAGS_minicpm_o_audio_gpu_precision),
                         config.audio_gpu_precision));
  ABSL_RETURN_IF_ERROR(
      ApplyPrecisionFlag(absl::GetFlag(FLAGS_minicpm_o_tts_gpu_precision),
                         config.tts_gpu_precision));
  ABSL_RETURN_IF_ERROR(
      ApplyPrecisionFlag(absl::GetFlag(FLAGS_minicpm_o_vocoder_gpu_precision),
                         config.vocoder_gpu_precision));
  return config;
}

void ApplySessionConfigToModelConfig(
    const lm::proto::Any2AnySessionConfig& session_config,
    MiniCpmOModelConfig& config) {
  if (session_config.has_generate_audio()) {
    config.generate_audio = session_config.generate_audio();
  }
  if (session_config.has_max_new_tokens() &&
      session_config.max_new_tokens() > 0) {
    config.max_new_tokens = session_config.max_new_tokens();
  }
  if (session_config.has_max_tts_tokens() &&
      session_config.max_tts_tokens() > 0) {
    config.max_tts_tokens = session_config.max_tts_tokens();
  }
  if (session_config.has_temperature()) {
    config.temperature = session_config.temperature();
    config.do_sample = session_config.temperature() > 0.0f;
  }
  if (session_config.has_top_p() && session_config.top_p() > 0.0f) {
    config.top_p = session_config.top_p();
  }
  if (session_config.has_top_k() && session_config.top_k() > 0) {
    config.top_k = session_config.top_k();
  }
  if (session_config.has_tts_temperature()) {
    config.tts_temperature = session_config.tts_temperature();
  }
  if (session_config.has_tts_top_p() && session_config.tts_top_p() > 0.0f) {
    config.tts_top_p = session_config.tts_top_p();
  }
  if (session_config.has_tts_top_k() && session_config.tts_top_k() > 0) {
    config.tts_top_k = session_config.tts_top_k();
  }
  if (session_config.has_system_prompt()) {
    config.system_prompt = session_config.system_prompt();
  }
  if (session_config.has_voice() && !session_config.voice().empty() &&
      !absl::EqualsIgnoreCase(session_config.voice(), "default")) {
    config.voice_name = session_config.voice();
  }
  if (session_config.has_language() && !session_config.language().empty()) {
    config.language = session_config.language();
  }
  if (session_config.has_seed()) {
    config.seed = static_cast<uint64_t>(session_config.seed());
  }
}

absl::StatusOr<std::unique_ptr<OmniSessionFactory>> GetMiniCpmOSessionFactory(
    absl::string_view model_name, const OmniEngine::Settings& settings,
    const MessageLite* absl_nullable session_config,
    const MessageLite* absl_nullable metadata, ::litert::Environment& env,
    ::litert::Options& /*options*/,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  if (!absl::c_linear_search(kModelNames, model_name)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unexpected model_name: ", model_name));
  }
  if (lm_resources == nullptr &&
      absl::EndsWithIgnoreCase(settings.model_path, ".litertlm")) {
    ABSL_ASSIGN_OR_RETURN(lm_resources,
                          CreateLmModelResources(settings.model_path));
  }

  lm::proto::Any2AnyMetadata resolved_metadata =
      ResolveAny2AnyMetadata(metadata);
  resolved_metadata.mutable_any2any_model_type()->mutable_minicpm_o();
  ABSL_ASSIGN_OR_RETURN(MiniCpmOModelConfig config,
                        ResolveMiniCpmOConfig(resolved_metadata, settings));
  if (session_config != nullptr) {
    lm::proto::Any2AnySessionConfig init_session_cfg;
    init_session_cfg.CheckTypeAndMergeFrom(*session_config);
    ApplySessionConfigToModelConfig(init_session_cfg, config);
  }

  auto shared_env = std::make_shared<Environment>(std::move(env));
  auto resources = std::make_shared<ModelResources>();
  if (lm_resources != nullptr) {
    resources->SetLmModelResources(std::move(lm_resources));
  }

  const int num_threads = settings.num_threads > 0 ? settings.num_threads : 4;
  ABSL_RETURN_IF_ERROR(
      InitMiniCpmOResources(config, settings.model_path, settings.cache_dir,
                            ToLmBackend(settings.backend), num_threads,
                            std::move(shared_env), *resources));

  std::vector<std::string> available_voices;
  if (!config.voice_name.empty()) {
    available_voices.push_back(config.voice_name);
  }
  LeasedAny2AnySessionOptions lease_options{
      .model_display_name = "MiniCPM-o",
      .fallback_default_voice = config.voice_name,
  };
  LeasedAny2AnySessionFactory::ComponentBuilder component_builder =
      [base_config = std::move(config)](
          const lm::proto::Any2AnySessionConfig& effective_config,
          std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
          std::shared_ptr<ModelResources> absl_nonnull model_resources,
          std::vector<std::unique_ptr<internal::StageBase>>& stages)
      -> absl::StatusOr<Stage<Output>* absl_nonnull> {
    MiniCpmOModelConfig session_model_config = base_config;
    ApplySessionConfigToModelConfig(effective_config, session_model_config);
    return CreateMiniCpmOComponents(session_model_config,
                                    std::move(input_source),
                                    std::move(model_resources), stages);
  };

  return std::make_unique<LeasedAny2AnySessionFactory>(
      settings, session_config, resolved_metadata, std::move(available_voices),
      std::move(resources), std::move(component_builder),
      std::move(lease_options));
}

[[maybe_unused]] const bool kMiniCpmORegistered = [] {
  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {std::begin(kModelNames), std::end(kModelNames)},
      .get_session_factory = &GetMiniCpmOSessionFactory,
      .session_config_type_id = "Any2Any",
      .model_remote_url =
          "https://huggingface.co/litert-community/MiniCPM-o-4_5/resolve/main/"
          "minicpm_o_4_5_int8.litertlm",
  }));
  return true;
}();

}  // namespace

absl::StatusOr<MiniCpmOModelConfig> ResolveMiniCpmOConfigForTesting(
    const lm::proto::Any2AnyMetadata& metadata,
    const OmniEngine::Settings& settings) {
  return ResolveMiniCpmOConfig(metadata, settings);
}

}  // namespace litert::omni::any2any
