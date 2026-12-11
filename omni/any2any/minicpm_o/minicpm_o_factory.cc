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

#include "omni/any2any/minicpm_o/minicpm_o_factory.h"

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "omni/any2any/any2any_input_fan_out_stage.h"
#include "omni/any2any/any2any_resources.h"
#include "omni/any2any/minicpm_o/minicpm_o_audio_stage.h"
#include "omni/any2any/minicpm_o/minicpm_o_frontend_stage.h"
#include "omni/any2any/minicpm_o/minicpm_o_image_stage.h"
#include "omni/any2any/minicpm_o/minicpm_o_llm_stage.h"
#include "omni/any2any/minicpm_o/minicpm_o_model_config.h"
#include "omni/any2any/minicpm_o/minicpm_o_text_stage.h"
#include "omni/any2any/minicpm_o/minicpm_o_tts_stage.h"
#include "omni/any2any/minicpm_o/minicpm_o_vocoder_stage.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_lm_runner.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {
namespace {

absl::Status ApplyPrecisionOverride(
    absl::string_view precision_str,
    std::optional<GpuOptions::Precision>& target) {
  ABSL_ASSIGN_OR_RETURN(std::optional<GpuOptions::Precision> parsed,
                        ParseGpuPrecision(precision_str));
  if (parsed.has_value()) {
    target = *parsed;
  }
  return absl::OkStatus();
}

absl::Status ApplyLlmPrecisionOverride(
    absl::string_view precision_str,
    std::optional<GpuOptions::Precision>& target) {
  ABSL_ASSIGN_OR_RETURN(std::optional<GpuOptions::Precision> parsed,
                        ParseGpuPrecision(precision_str));
  if (parsed == GpuOptions::Precision::kFp16WithFp32Accum) {
    return absl::InvalidArgumentError(
        "llm_gpu_precision=fp16_32 is not supported by llm_backbone; use fp16 "
        "or fp32.");
  }
  if (parsed.has_value()) {
    target = *parsed;
  }
  return absl::OkStatus();
}

absl::StatusOr<Any2AnyResourceOptions> BuildMiniCpmOResourceOptions(
    const MiniCpmOModelConfig& config, lm::Backend backend) {
  if (config.llm_gpu_precision == GpuOptions::Precision::kFp16WithFp32Accum) {
    return absl::InvalidArgumentError(
        "llm_gpu_precision=fp16_32 is not supported by llm_backbone; use fp16 "
        "or fp32.");
  }
  return Any2AnyResourceOptions{
      .model_display_name = "MiniCPM-o",
      .generate_audio = config.generate_audio,
      .vision_backend = config.vision_backend,
      .audio_encoder_backend = config.audio_encoder_backend,
      .llm_backend = config.llm_backend,
      .tts_backend = config.tts_backend.value_or(backend),
      .vocoder_backend = config.vocoder_backend,
      .force_fp32_on_gpu = config.force_fp32_on_gpu,
      .llm_gpu_precision = config.llm_gpu_precision,
      // Default `vision_encoder` to FP32 on GPU while letting the 8B
      // `llm_backbone` run in FP16 (existing bundles hit `0.0 * (-inf) = NaN`
      // in vision attention mask under FP16); explicit precision overrides
      // still take precedence.
      .vision_gpu_precision = ResolveGpuPrecision(
          config.vision_gpu_precision, /*default_override=*/std::nullopt,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp32),
      .audio_gpu_precision = config.audio_gpu_precision,
      .tts_gpu_precision = config.tts_gpu_precision,
      // Default `audio_vocoder` (CosyVoice2 Flow + HiFT) to FP32 on GPU; FP16
      // and FP16-with-FP32-accum severely degrade synthesized speech amplitude
      // and intelligibility, while FP32 runs cleanly with explicit overrides
      // still taking precedence.
      .vocoder_gpu_precision = ResolveGpuPrecision(
          config.vocoder_gpu_precision, /*default_override=*/std::nullopt,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp32),
  };
}

}  // namespace

absl::Status PopulateMiniCpmOConfigFromProto(
    const lm::proto::Any2AnyMetadata& metadata, MiniCpmOModelConfig& config) {
  if (metadata.has_input_sample_rate_hz() &&
      metadata.input_sample_rate_hz() > 0) {
    config.audio_input_sample_rate_hz = metadata.input_sample_rate_hz();
  }
  if (metadata.has_output_sample_rate_hz() &&
      metadata.output_sample_rate_hz() > 0) {
    config.audio_output_sample_rate_hz = metadata.output_sample_rate_hz();
  }
  if (metadata.has_system_prompt() && !metadata.system_prompt().empty()) {
    config.system_prompt = metadata.system_prompt();
  }
  if (!metadata.any2any_model_type().has_minicpm_o()) {
    return absl::OkStatus();
  }
  const lm::proto::MiniCpmO& proto = metadata.any2any_model_type().minicpm_o();
  if (proto.has_llm_hidden_size() && proto.llm_hidden_size() > 0) {
    config.llm_hidden_size = proto.llm_hidden_size();
  }
  if (proto.has_llm_vocab_size() && proto.llm_vocab_size() > 0) {
    config.llm_vocab_size = proto.llm_vocab_size();
  }
  if (proto.has_tts_hidden_size() && proto.tts_hidden_size() > 0) {
    config.tts_hidden_size = proto.tts_hidden_size();
  }
  if (proto.has_tts_vocab_size() && proto.tts_vocab_size() > 0) {
    config.tts_vocab_size = proto.tts_vocab_size();
  }
  if (proto.has_tts_num_mel_bins() && proto.tts_num_mel_bins() > 0) {
    config.tts_num_mel_bins = proto.tts_num_mel_bins();
  }
  if (proto.has_vision_scale_resolution() &&
      proto.vision_scale_resolution() > 0) {
    config.vision_scale_resolution = proto.vision_scale_resolution();
  }
  if (proto.has_vision_patch_size() && proto.vision_patch_size() > 0) {
    config.vision_patch_size = proto.vision_patch_size();
  }
  if (proto.has_vision_max_slice_nums() && proto.vision_max_slice_nums() > 0) {
    config.vision_max_slice_nums = proto.vision_max_slice_nums();
  }
  if (proto.has_num_image_queries() && proto.num_image_queries() > 0) {
    config.num_image_queries = proto.num_image_queries();
  }
  if (proto.has_audio_pool_step() && proto.audio_pool_step() > 0) {
    config.audio_pool_step = proto.audio_pool_step();
  }
  if (proto.has_generate_audio()) {
    config.generate_audio = proto.generate_audio();
  }
  if (proto.has_max_new_tokens() && proto.max_new_tokens() > 0) {
    config.max_new_tokens = proto.max_new_tokens();
  }
  if (proto.has_max_tts_tokens() && proto.max_tts_tokens() > 0) {
    config.max_tts_tokens = proto.max_tts_tokens();
  }
  if (proto.has_voice() && !proto.voice().empty() &&
      !absl::EqualsIgnoreCase(proto.voice(), "default")) {
    config.voice_name = proto.voice();
  }
  if (proto.has_language() && !proto.language().empty()) {
    config.language = proto.language();
  }
  if (proto.has_llm_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyLlmPrecisionOverride(proto.llm_gpu_precision(),
                                                   config.llm_gpu_precision));
  }
  if (proto.has_vision_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyPrecisionOverride(proto.vision_gpu_precision(),
                                                config.vision_gpu_precision));
  }
  if (proto.has_audio_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyPrecisionOverride(proto.audio_gpu_precision(),
                                                config.audio_gpu_precision));
  }
  if (proto.has_tts_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyPrecisionOverride(proto.tts_gpu_precision(),
                                                config.tts_gpu_precision));
  }
  if (proto.has_vocoder_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyPrecisionOverride(proto.vocoder_gpu_precision(),
                                                config.vocoder_gpu_precision));
  }
  return absl::OkStatus();
}

absl::StatusOr<Any2AnyResourceOptions> BuildMiniCpmOResourceOptionsForTesting(
    const MiniCpmOModelConfig& config, lm::Backend backend) {
  return BuildMiniCpmOResourceOptions(config, backend);
}

absl::Status InitMiniCpmOResources(
    const MiniCpmOModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    std::shared_ptr<Environment> absl_nonnull env, ModelResources& resources) {
  ABSL_ASSIGN_OR_RETURN(const Any2AnyResourceOptions resource_options,
                        BuildMiniCpmOResourceOptions(config, backend));
  ABSL_ASSIGN_OR_RETURN(
      ModelResources created,
      CreateAny2AnyResources(resource_options, model_path, cache_dir, backend,
                             num_threads, std::move(env),
                             resources.GetLmModelResources()));
  resources = std::move(created);
  return absl::OkStatus();
}

absl::StatusOr<Stage<Output>* absl_nonnull> CreateMiniCpmOComponents(
    const MiniCpmOModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages) {
  if (resources == nullptr) {
    return absl::InvalidArgumentError("ModelResources must not be null.");
  }

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> text_embedder_model,
                        resources->GetCompiledModel("text_embedder"));

  if (!resources->HasLmModelResources()) {
    return absl::FailedPreconditionError(
        "LmModelResources must be initialized for MiniCPM-o.");
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<lm::Tokenizer> lm_tokenizer,
                        resources->GetLmModelResources()->GetTokenizer());
  std::shared_ptr<support::Tokenizer> tokenizer = std::move(lm_tokenizer);

  auto fan_out = std::make_unique<Any2AnyInputFanOutStage>(
      input_source.get(), resources->HasCompiledModel("audio_encoder"),
      resources->HasCompiledModel("vision_encoder"));
  ABSL_ASSIGN_OR_RETURN(
      auto text_stage,
      MiniCpmOTextStage::Create(
          &fan_out->TextQueue(), &fan_out->EndOfTurnQueue(),
          &fan_out->EndOfInputQueue(), tokenizer,
          std::make_unique<LiteRtRunnerImpl>(text_embedder_model.get()),
          config));

  std::unique_ptr<MiniCpmOAudioStage> audio_stage;
  if (resources->HasCompiledModel("audio_encoder")) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> audio_encoder_model,
                          resources->GetCompiledModel("audio_encoder"));
    ABSL_ASSIGN_OR_RETURN(
        audio_stage,
        MiniCpmOAudioStage::Create(
            &fan_out->AudioQueue(), &fan_out->AudioInputMetadataQueue(),
            std::make_unique<LiteRtRunnerImpl>(audio_encoder_model.get()),
            config));
  }

  std::unique_ptr<MiniCpmOImageStage> image_stage;
  if (resources->HasCompiledModel("vision_encoder")) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> vision_encoder_model,
                          resources->GetCompiledModel("vision_encoder"));
    MiniCpmOImageStage::InputIndices input_indices{
        .images = ResolveInputIndex(*vision_encoder_model, "images")
                      .value_or(ResolveInputIndex(*vision_encoder_model,
                                                  "pixel_values")
                                    .value_or(0)),
        .positions_xy = ResolveInputIndex(*vision_encoder_model, "positions_xy")
                            .value_or(ResolveInputIndex(*vision_encoder_model,
                                                        "position_ids")
                                          .value_or(1)),
        .vit_positions =
            ResolveInputIndex(*vision_encoder_model, "vit_positions")
                .value_or(2),
    };
    ABSL_ASSIGN_OR_RETURN(
        image_stage,
        MiniCpmOImageStage::Create(
            &fan_out->ImageQueue(),
            std::make_unique<LiteRtRunnerImpl>(vision_encoder_model.get()),
            config, input_indices));
  }

  auto frontend = std::make_unique<MiniCpmOFrontendStage>(
      text_stage.get(), audio_stage.get(), image_stage.get(), config);

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<LiteRtLmRunner> llm_runner,
                        resources->GetLmRunner("llm_backbone"));
  ABSL_RETURN_IF_ERROR(llm_runner->Reset());
  ABSL_ASSIGN_OR_RETURN(
      auto llm, MiniCpmOLlmStage::Create(frontend.get(), tokenizer,
                                         std::move(llm_runner), config));

  std::unique_ptr<LiteRtRunner> tts_projector_runner;
  if (resources->HasCompiledModel("tts_projector")) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> tts_projector_model,
                          resources->GetCompiledModel("tts_projector"));
    tts_projector_runner =
        std::make_unique<LiteRtRunnerImpl>(tts_projector_model.get());
  }
  std::unique_ptr<LiteRtRunner> tts_decoder_runner;
  if (resources->HasCompiledModel("tts_decoder")) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> tts_decoder_model,
                          resources->GetCompiledModel("tts_decoder"));
    tts_decoder_runner =
        std::make_unique<LiteRtRunnerImpl>(tts_decoder_model.get());
  }
  ABSL_ASSIGN_OR_RETURN(
      auto tts, MiniCpmOTtsStage::Create(llm.get(), config,
                                         std::move(tts_projector_runner),
                                         std::move(tts_decoder_runner)));

  std::unique_ptr<LiteRtRunner> vocoder_runner;
  if (resources->HasCompiledModel("audio_vocoder")) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> vocoder_model,
                          resources->GetCompiledModel("audio_vocoder"));
    vocoder_runner = std::make_unique<LiteRtRunnerImpl>(vocoder_model.get());
  }
  ABSL_ASSIGN_OR_RETURN(
      auto vocoder, MiniCpmOVocoderStage::Create(tts.get(), config,
                                                 std::move(vocoder_runner)));

  Stage<Output>* output_stage = vocoder.get();
  // The first stage must be `InputSource`.
  stages.push_back(std::move(input_source));
  stages.push_back(std::move(fan_out));
  stages.push_back(std::move(text_stage));
  if (audio_stage != nullptr) {
    stages.push_back(std::move(audio_stage));
  }
  if (image_stage != nullptr) {
    stages.push_back(std::move(image_stage));
  }
  stages.push_back(std::move(frontend));
  stages.push_back(std::move(llm));
  stages.push_back(std::move(tts));
  stages.push_back(std::move(vocoder));
  return output_stage;
}

}  // namespace litert::omni::any2any
