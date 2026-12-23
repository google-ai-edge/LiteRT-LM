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

#include "omni/text2image/flux2/flux2_factory.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_cache.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/nvidia_npu.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "omni/text2image/flux2/flux2_denoiser_stage.h"
#include "omni/text2image/flux2/flux2_model_config.h"
#include "omni/text2image/flux2/flux2_vae_decoder_stage.h"
#include "omni/text2image/flux2/klein_denoiser_stage.h"
#include "omni/text2image/flux2/klein_text_encoder_stage.h"
#include "omni/text2image/prompt_source.h"
#include "omni/text2image/text2image_session.h"
#include "omni/text2image/text_encoder_stage.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/embedding_metadata.pb.h"
#include "runtime/proto/image_gen_model_type.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "runtime/proto/text2image_session_config.pb.h"
#include "runtime/util/nvidia_cache_env.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::text2image {
namespace {

absl::StatusOr<size_t> ResolveSignatureArgInputIndex(
    const CompiledModel& model, size_t arg_index,
    absl::string_view fallback_name = "") {
  const std::string exact_arg = absl::StrCat("args_", arg_index);
  const std::string suffixed_arg = absl::StrCat("_", exact_arg);
  const std::string prefixed_arg = absl::StrCat("args_", arg_index, ":");
  auto names_res = model.GetSignatureInputNames();
  if (names_res.HasValue()) {
    const auto& names = *names_res;
    for (size_t i = 0; i < names.size(); ++i) {
      if (names[i] == exact_arg || absl::EndsWith(names[i], suffixed_arg) ||
          absl::StrContains(names[i], prefixed_arg)) {
        return i;
      }
    }
    if (!fallback_name.empty()) {
      for (size_t i = 0; i < names.size(); ++i) {
        if (names[i] == fallback_name) {
          return i;
        }
      }
    }
    if (arg_index < names.size()) {
      return arg_index;
    }
    return absl::NotFoundError(absl::StrCat(
        "Input argument ", exact_arg, " exceeds model signature input count (",
        names.size(), ")."));
  }
  return arg_index;
}

constexpr std::array<lm::proto::Text2ImageMetadata::TfLiteModelType, 3>
    kTextEncTypes = {
        lm::proto::Text2ImageMetadata::TF_LITE_TEXT_ENCODER_0,
        lm::proto::Text2ImageMetadata::TF_LITE_TEXT_ENCODER_1,
        lm::proto::Text2ImageMetadata::TF_LITE_TEXT_ENCODER_2,
    };

constexpr std::array<lm::proto::Text2ImageMetadata::TfLiteModelType, 2>
    kDoubleBlockTypes = {
        lm::proto::Text2ImageMetadata::
            TF_LITE_DIFFUSION_TRANSFORMER_DOUBLE_BLOCK_0,
        lm::proto::Text2ImageMetadata::
            TF_LITE_DIFFUSION_TRANSFORMER_DOUBLE_BLOCK_1,
    };

constexpr std::array<lm::proto::Text2ImageMetadata::TfLiteModelType, 4>
    kSingleBlockTypes = {
        lm::proto::Text2ImageMetadata::
            TF_LITE_DIFFUSION_TRANSFORMER_SINGLE_BLOCK_0,
        lm::proto::Text2ImageMetadata::
            TF_LITE_DIFFUSION_TRANSFORMER_SINGLE_BLOCK_1,
        lm::proto::Text2ImageMetadata::
            TF_LITE_DIFFUSION_TRANSFORMER_SINGLE_BLOCK_2,
        lm::proto::Text2ImageMetadata::
            TF_LITE_DIFFUSION_TRANSFORMER_SINGLE_BLOCK_3,
    };

absl::Status RegisterCompiledModel(
    ::litert::Environment& env, lm::ModelResources& lm_resources,
    const ModelOptions& options,
    lm::proto::Text2ImageMetadata::TfLiteModelType model_type,
    absl::string_view resource_name, ModelResources& resources,
    Flux2GraphCompilerFn* absl_nullable graph_compiler) {
  LITERT_ASSIGN_OR_RETURN(absl::string_view buffer,
                          lm_resources.GetTFLiteModelBuffer(model_type));
  const bool is_nvidia =
      IsNvidiaNpu(options.backend, options.litert_dispatch_lib_dir);
  auto wrap_nvidia_compile_error = [&](const absl::Status& status) {
    if (!is_nvidia) {
      return status;
    }
    ABSL_LOG(INFO) << absl::StrFormat(
        "OMNI_NPU_GRAPH {\"name\":\"%s\",\"fully_accelerated\":false}",
        resource_name);
    return absl::Status(
        status.code(),
        absl::StrCat("NVIDIA NPU graph '", resource_name,
                     "' failed to compile: ", status.message(),
                     options.npu_require_full_acceleration
                         ? "; pass --npu_allow_cpu_fallback to permit CPU "
                           "fallback."
                         : ""));
  };
  bool fully_accelerated = false;
  std::optional<CompiledModel> compiled_model;
  auto compile_graph = [&]() -> absl::Status {
    if (graph_compiler != nullptr) {
      absl::StatusOr<bool> compiled_or =
          (*graph_compiler)(env, options, buffer, resource_name, resources);
      if (!compiled_or.ok()) {
        return wrap_nvidia_compile_error(compiled_or.status());
      }
      fully_accelerated = *compiled_or;
      return absl::OkStatus();
    }
    absl::StatusOr<CompiledModel> compiled_or =
        CreateCompiledModelFromBuffer(env, options, buffer, resource_name);
    if (!compiled_or.ok()) {
      return wrap_nvidia_compile_error(compiled_or.status());
    }
    compiled_model.emplace(std::move(*compiled_or));
    return absl::OkStatus();
  };
  if (is_nvidia) {
    // Serialize NVIDIA graph compilation with other LiteRT-LM / Omni NVIDIA
    // env helpers via `lm::NvidiaEnvMutex()`. Construct
    // `partition_policy_guard` AFTER `env_lock` so the guard restores the env
    // var before unlocking.
    absl::MutexLock env_lock(lm::NvidiaEnvMutex());
    ScopedEnvVar partition_policy_guard = ScopedEnvVar::CreateWhileHoldingLock(
        kNvidiaPartitionPolicyEnvVar, kNvidiaPartitionPolicyDiffusion);
    ABSL_RETURN_IF_ERROR(compile_graph());
  } else {
    ABSL_RETURN_IF_ERROR(compile_graph());
  }
  if (is_nvidia && compiled_model.has_value()) {
    auto accel = compiled_model->IsNonCpuFullyAccelerated();
    if (!accel.HasValue()) {
      if (options.npu_require_full_acceleration) {
        return wrap_nvidia_compile_error(absl::InternalError(absl::StrCat(
            "Failed to query acceleration status: ", accel.Error().Message())));
      }
      ABSL_LOG(WARNING) << "Failed to query NVIDIA NPU acceleration status "
                           "for graph '"
                        << resource_name << "': " << accel.Error().Message();
      fully_accelerated = false;
    } else {
      fully_accelerated = *accel;
    }
  }
  if (is_nvidia) {
    ABSL_LOG(INFO) << absl::StrFormat(
        "OMNI_NPU_GRAPH {\"name\":\"%s\",\"fully_accelerated\":%s}",
        resource_name, fully_accelerated ? "true" : "false");
    if (options.npu_require_full_acceleration && !fully_accelerated) {
      return absl::FailedPreconditionError(absl::StrCat(
          "NVIDIA NPU graph '", resource_name,
          "' is not fully accelerated; pass --npu_allow_cpu_fallback to permit "
          "CPU fallback."));
    }
  }
  if (compiled_model.has_value()) {
    ABSL_RETURN_IF_ERROR(resources.AddCompiledModel(
        resource_name,
        std::make_shared<CompiledModel>(std::move(*compiled_model))));
  }
  return absl::OkStatus();
}

std::vector<std::string> GetSignatureOutputNameList(
    const CompiledModel& model) {
  std::vector<std::string> out;
  auto names = model.GetSignatureOutputNames();
  if (!names.HasValue()) {
    return out;
  }
  out.reserve(names->size());
  for (const auto& name : *names) {
    out.emplace_back(name.data(), name.size());
  }
  return out;
}

absl::Status CreateKleinComponents(
    const Flux2ModelConfig& config, lm::ModelResources& lm_resources,
    std::unique_ptr<PromptSource> absl_nonnull prompt_source,
    std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer,
    ModelResources& resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages,
    Stage<Output>* absl_nullable* absl_nonnull output_stage) {
  ABSL_ASSIGN_OR_RETURN(
      absl::string_view embed_table_fp16,
      lm_resources.GetGenericBinaryDataBuffer(config.text_embed_table_key));

  KleinTextEncoderStage::Config textenc_config;
  textenc_config.framing.seq_len = config.seq_len;
  textenc_config.prompt_dim = config.prompt_dim;
  std::array<std::unique_ptr<LiteRtRunner>, 3> textenc_runners;
  for (size_t i = 0; i < 3; ++i) {
    ABSL_ASSIGN_OR_RETURN(
        std::shared_ptr<CompiledModel> shard_model,
        resources.GetCompiledModel(absl::StrCat("flux2_textenc_", i)));
    ABSL_ASSIGN_OR_RETURN(
        textenc_config.shard_input_indices[i].hidden,
        ResolveSignatureArgInputIndex(*shard_model, 0, "hidden"));
    ABSL_ASSIGN_OR_RETURN(
        textenc_config.shard_input_indices[i].attention_mask,
        ResolveSignatureArgInputIndex(*shard_model, 1, "attention_mask"));
    ABSL_ASSIGN_OR_RETURN(
        textenc_config.shard_input_indices[i].cos,
        ResolveSignatureArgInputIndex(*shard_model, 2, "cos"));
    ABSL_ASSIGN_OR_RETURN(
        textenc_config.shard_input_indices[i].sin,
        ResolveSignatureArgInputIndex(*shard_model, 3, "sin"));
    textenc_config.shard_output_names[i] =
        GetSignatureOutputNameList(*shard_model);
    textenc_runners[i] = std::make_unique<LiteRtRunnerImpl>(shard_model.get());
  }
  ABSL_ASSIGN_OR_RETURN(
      auto text_encoder,
      KleinTextEncoderStage::Create(
          prompt_source.get(), std::move(tokenizer), std::move(textenc_runners),
          embed_table_fp16, textenc_config));

  KleinDenoiserStage::Runners dit_runners;
  KleinDenoiserStage::InputIndices dit_indices;
  KleinDenoiserStage::OutputNames dit_output_names;

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> initial_model,
                        resources.GetCompiledModel("flux2_dit_initial"));
  ABSL_ASSIGN_OR_RETURN(
      dit_indices.initial.hidden,
      ResolveSignatureArgInputIndex(*initial_model, 0, "hidden"));
  ABSL_ASSIGN_OR_RETURN(
      dit_indices.initial.enc,
      ResolveSignatureArgInputIndex(*initial_model, 1, "enc"));
  ABSL_ASSIGN_OR_RETURN(dit_indices.initial.t,
                        ResolveSignatureArgInputIndex(*initial_model, 2, "t"));
  dit_output_names.initial = GetSignatureOutputNameList(*initial_model);
  dit_runners.initial =
      std::make_unique<LiteRtRunnerImpl>(initial_model.get());

  for (size_t i = 0; i < 2; ++i) {
    ABSL_ASSIGN_OR_RETURN(
        std::shared_ptr<CompiledModel> dbl_model,
        resources.GetCompiledModel(absl::StrCat("flux2_dit_double_", i)));
    ABSL_ASSIGN_OR_RETURN(
        dit_indices.double_blocks[i].image,
        ResolveSignatureArgInputIndex(*dbl_model, 0, "image"));
    ABSL_ASSIGN_OR_RETURN(dit_indices.double_blocks[i].text,
                          ResolveSignatureArgInputIndex(*dbl_model, 1, "text"));
    ABSL_ASSIGN_OR_RETURN(dit_indices.double_blocks[i].cos,
                          ResolveSignatureArgInputIndex(*dbl_model, 2, "cos"));
    ABSL_ASSIGN_OR_RETURN(dit_indices.double_blocks[i].sin,
                          ResolveSignatureArgInputIndex(*dbl_model, 3, "sin"));
    ABSL_ASSIGN_OR_RETURN(
        dit_indices.double_blocks[i].mod_img,
        ResolveSignatureArgInputIndex(*dbl_model, 4, "mod_img"));
    ABSL_ASSIGN_OR_RETURN(
        dit_indices.double_blocks[i].mod_txt,
        ResolveSignatureArgInputIndex(*dbl_model, 5, "mod_txt"));
    dit_output_names.double_blocks[i] = GetSignatureOutputNameList(*dbl_model);
    dit_runners.double_blocks[i] =
        std::make_unique<LiteRtRunnerImpl>(dbl_model.get());
  }

  for (size_t i = 0; i < 4; ++i) {
    ABSL_ASSIGN_OR_RETURN(
        std::shared_ptr<CompiledModel> sgl_model,
        resources.GetCompiledModel(absl::StrCat("flux2_dit_single_", i)));
    ABSL_ASSIGN_OR_RETURN(
        dit_indices.single_blocks[i].joint,
        ResolveSignatureArgInputIndex(*sgl_model, 0, "joint"));
    ABSL_ASSIGN_OR_RETURN(dit_indices.single_blocks[i].cos,
                          ResolveSignatureArgInputIndex(*sgl_model, 1, "cos"));
    ABSL_ASSIGN_OR_RETURN(dit_indices.single_blocks[i].sin,
                          ResolveSignatureArgInputIndex(*sgl_model, 2, "sin"));
    ABSL_ASSIGN_OR_RETURN(
        dit_indices.single_blocks[i].mod_single,
        ResolveSignatureArgInputIndex(*sgl_model, 3, "mod_single"));
    dit_output_names.single_blocks[i] = GetSignatureOutputNameList(*sgl_model);
    dit_runners.single_blocks[i] =
        std::make_unique<LiteRtRunnerImpl>(sgl_model.get());
  }

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> final_model,
                        resources.GetCompiledModel("flux2_dit_final"));
  ABSL_ASSIGN_OR_RETURN(
      dit_indices.final_stage.joint,
      ResolveSignatureArgInputIndex(*final_model, 0, "joint"));
  ABSL_ASSIGN_OR_RETURN(dit_indices.final_stage.temb,
                        ResolveSignatureArgInputIndex(*final_model, 1, "temb"));
  dit_output_names.final_stage = GetSignatureOutputNameList(*final_model);
  dit_runners.final_stage =
      std::make_unique<LiteRtRunnerImpl>(final_model.get());

  constexpr absl::string_view kSharedJointABufferKey =
      "flux2_dit_single_0_joint_a";
  auto shared_joint_a = resources.GetSharedBuffer(kSharedJointABufferKey);
  if (!shared_joint_a.ok() && !absl::IsNotFound(shared_joint_a.status())) {
    return shared_joint_a.status();
  }
  ABSL_ASSIGN_OR_RETURN(
      auto denoiser,
      KleinDenoiserStage::Create(
          text_encoder.get(), config, std::move(dit_runners), dit_indices,
          resources.environment().get(), std::move(dit_output_names),
          shared_joint_a.ok() ? &*shared_joint_a : nullptr));
  if (absl::IsNotFound(shared_joint_a.status())) {
    if (std::optional<TensorBuffer> anchor = denoiser->DuplicateJointAAnchor();
        anchor.has_value()) {
      ABSL_RETURN_IF_ERROR(
          resources.SetSharedBuffer(kSharedJointABufferKey, std::move(*anchor)));
    }
  }

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> vae_model,
                        resources.GetCompiledModel("flux2_vae"));
  ABSL_ASSIGN_OR_RETURN(
      auto vae_decoder,
      Flux2VaeDecoderStage::Create(
          denoiser.get(), config,
          std::make_unique<LiteRtRunnerImpl>(vae_model.get()),
          GetSignatureOutputNameList(*vae_model)));

  *output_stage = vae_decoder.get();
  stages.push_back(std::move(prompt_source));
  stages.push_back(std::move(text_encoder));
  stages.push_back(std::move(denoiser));
  stages.push_back(std::move(vae_decoder));
  return absl::OkStatus();
}

absl::Status CreateBonsaiComponents(
    const Flux2ModelConfig& config,
    std::unique_ptr<PromptSource> absl_nonnull prompt_source,
    std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer,
    ModelResources& resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages,
    Stage<Output>* absl_nullable* absl_nonnull output_stage) {
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> textenc_model,
                        resources.GetCompiledModel("flux2_textenc"));
  TextEncoderStage::Config textenc_config;
  textenc_config.seq_len = config.seq_len;
  textenc_config.stage_dump_resource_name = "flux2_textenc";
  textenc_config.stage_dump_output_names =
      GetSignatureOutputNameList(*textenc_model);
  ABSL_ASSIGN_OR_RETURN(
      textenc_config.input_indices.input_ids,
      ResolveSignatureArgInputIndex(*textenc_model, 0, "input_ids"));
  ABSL_ASSIGN_OR_RETURN(
      textenc_config.input_indices.attention_mask,
      ResolveSignatureArgInputIndex(*textenc_model, 1, "attention_mask"));

  ABSL_ASSIGN_OR_RETURN(
      auto text_encoder,
      TextEncoderStage::Create(
          prompt_source.get(), std::move(tokenizer),
          std::make_unique<LiteRtRunnerImpl>(textenc_model.get()),
          textenc_config));

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> dit_model,
                        resources.GetCompiledModel("flux2_dit"));
  Flux2DenoiserStage::InputIndices dit_indices;
  ABSL_ASSIGN_OR_RETURN(dit_indices.hidden,
                        ResolveSignatureArgInputIndex(*dit_model, 0, "hidden"));
  ABSL_ASSIGN_OR_RETURN(dit_indices.enc,
                        ResolveSignatureArgInputIndex(*dit_model, 1, "enc"));
  ABSL_ASSIGN_OR_RETURN(dit_indices.t,
                        ResolveSignatureArgInputIndex(*dit_model, 2, "t"));
  ABSL_ASSIGN_OR_RETURN(dit_indices.img_ids, ResolveSignatureArgInputIndex(
                                                 *dit_model, 3, "img_ids"));
  ABSL_ASSIGN_OR_RETURN(dit_indices.txt_ids, ResolveSignatureArgInputIndex(
                                                 *dit_model, 4, "txt_ids"));
  ABSL_ASSIGN_OR_RETURN(
      auto denoiser,
      Flux2DenoiserStage::Create(
          text_encoder.get(), config,
          std::make_unique<LiteRtRunnerImpl>(dit_model.get()), dit_indices,
          GetSignatureOutputNameList(*dit_model)));

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> vae_model,
                        resources.GetCompiledModel("flux2_vae"));
  ABSL_ASSIGN_OR_RETURN(
      auto vae_decoder,
      Flux2VaeDecoderStage::Create(
          denoiser.get(), config,
          std::make_unique<LiteRtRunnerImpl>(vae_model.get()),
          GetSignatureOutputNameList(*vae_model)));

  *output_stage = vae_decoder.get();
  // The first stage must be `PromptSource`.
  stages.push_back(std::move(prompt_source));
  stages.push_back(std::move(text_encoder));
  stages.push_back(std::move(denoiser));
  stages.push_back(std::move(vae_decoder));
  return absl::OkStatus();
}

absl::StatusOr<Flux2ResolvedGpuPrecisions> ExtractEmbeddedPrecisionDefaults(
    const lm::proto::Text2ImageMetadata& embedded_metadata) {
  Flux2ResolvedGpuPrecisions defaults;
  const auto& model_type = embedded_metadata.image_gen_model_type();
  const lm::proto::Flux2Params* params = nullptr;
  if (model_type.has_bonsai_flux2()) {
    params = &model_type.bonsai_flux2().flux2_params();
  } else if (model_type.has_flux2_klein()) {
    params = &model_type.flux2_klein().flux2_params();
  }
  if (params != nullptr) {
    ABSL_ASSIGN_OR_RETURN(const Flux2GpuPrecisionOverrides overrides,
                          ParseFlux2GpuPrecisionsFromProto(*params));
    if (overrides.textenc.has_value()) defaults.textenc = *overrides.textenc;
    if (overrides.dit.has_value()) defaults.dit = *overrides.dit;
    if (overrides.vae.has_value()) defaults.vae = *overrides.vae;
  }
  return defaults;
}

absl::StatusOr<Flux2ResolvedGpuPrecisions> ResolveFlux2GpuPrecisions(
    const Flux2ModelConfig& config,
    const lm::proto::Text2ImageMetadata* absl_nullable embedded_metadata =
        nullptr) {
  Flux2ResolvedGpuPrecisions defaults;
  if (embedded_metadata != nullptr) {
    ABSL_ASSIGN_OR_RETURN(defaults,
                          ExtractEmbeddedPrecisionDefaults(*embedded_metadata));
  }
  return Flux2ResolvedGpuPrecisions{
      .textenc = ResolveGpuPrecision(config.textenc_gpu_precision,
                                     config.gpu_precision,
                                     /*force_fp32_on_gpu=*/false,
                                     defaults.textenc),
      .dit = ResolveGpuPrecision(config.dit_gpu_precision, config.gpu_precision,
                                 /*force_fp32_on_gpu=*/false, defaults.dit),
      .vae = ResolveGpuPrecision(config.vae_gpu_precision, config.gpu_precision,
                                 /*force_fp32_on_gpu=*/false, defaults.vae),
  };
}

absl::Status InitFlux2ResourcesImpl(
    Flux2ModelConfig& config, absl::string_view model_folder,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    ::litert::Environment& env, ModelResources& resources,
    bool use_embedded_precision_defaults,
    absl::string_view litert_dispatch_lib_dir, bool npu_allow_cpu_fallback,
    Flux2GraphCompilerFn* absl_nullable graph_compiler,
    const MessageLite* absl_nullable session_config) {
  if (!resources.HasLmModelResources()) {
    return absl::NotFoundError(
        absl::StrCat("No .litertlm model container found in: ", model_folder));
  }

  auto lm_resources = resources.GetLmModelResources();
  // TODO(b/568027544): Consolidate how model configs and proto metadata
  // overrides are defined.
  auto text2image_metadata = lm_resources->GetText2ImageMetadata();
  const lm::proto::Text2ImageMetadata* embedded_metadata =
      text2image_metadata.ok() ? *text2image_metadata : nullptr;
  if (embedded_metadata != nullptr) {
    // Populate architectural parameters only; embedded precision defaults are
    // resolved below only when `use_embedded_precision_defaults` is true.
    const auto& model_type = embedded_metadata->image_gen_model_type();
    if (model_type.has_bonsai_flux2()) {
      PopulateFlux2ArchConfigFromProto(model_type.bonsai_flux2(), config);
    } else if (model_type.has_flux2_klein()) {
      PopulateFlux2ArchConfigFromProto(model_type.flux2_klein(), config);
    }
  }
  ABSL_RETURN_IF_ERROR(ValidateFlux2SessionImageSize(config, session_config));
  if (!config.is_klein &&
      lm_resources
          ->GetTFLiteModelBuffer(lm::proto::Text2ImageMetadata::
                                     TF_LITE_DIFFUSION_TRANSFORMER_INITIAL)
          .ok()) {
    config.is_klein = true;
  }

  const lm::Backend textenc_backend = config.textenc_backend.value_or(backend);
  const lm::Backend dit_backend = config.dit_backend.value_or(backend);
  const lm::Backend vae_backend = config.vae_backend.value_or(backend);
  const bool uses_nvidia_npu =
      IsNvidiaNpu(textenc_backend, litert_dispatch_lib_dir) ||
      IsNvidiaNpu(dit_backend, litert_dispatch_lib_dir) ||
      IsNvidiaNpu(vae_backend, litert_dispatch_lib_dir);
  if (uses_nvidia_npu) {
    const std::string resolved_litertlm = ResolveLitertLmPath(model_folder);
    const absl::string_view cache_model_path =
        resolved_litertlm.empty() ? model_folder
                                  : absl::string_view(resolved_litertlm);
    ABSL_ASSIGN_OR_RETURN(
        const ModelCacheConfig resolved_cache,
        ResolveModelCache("flux2", cache_model_path, cache_dir));
    if (resolved_cache.dir.empty()) {
      return absl::InvalidArgumentError(
          "FLUX.2 on NVIDIA NPU requires a writable cache directory so "
          "TensorRT-RTX engines are cached on disk instead of being recompiled "
          "and embedded in memory on every run; pass a writable --cache_dir "
          "(not --cache_dir=:nocache).");
    }
  }

  ABSL_ASSIGN_OR_RETURN(
      const Flux2ResolvedGpuPrecisions precisions,
      ResolveFlux2GpuPrecisions(
          config,
          use_embedded_precision_defaults ? embedded_metadata : nullptr));

  ModelOptions textenc_options = MakeModelOptions(
      model_folder, cache_dir, textenc_backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.textenc, litert_dispatch_lib_dir);
  textenc_options.npu_require_full_acceleration = !npu_allow_cpu_fallback;
  ModelOptions dit_options = MakeModelOptions(
      model_folder, cache_dir, dit_backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.dit, litert_dispatch_lib_dir);
  dit_options.npu_require_full_acceleration = !npu_allow_cpu_fallback;
  ModelOptions vae_options = MakeModelOptions(
      model_folder, cache_dir, vae_backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.vae, litert_dispatch_lib_dir);
  vae_options.npu_require_full_acceleration = !npu_allow_cpu_fallback;

  if (config.is_klein) {
    ABSL_RETURN_IF_ERROR(
        lm_resources->GetGenericBinaryDataBuffer(config.text_embed_table_key)
            .status());
    for (size_t i = 0; i < kTextEncTypes.size(); ++i) {
      ABSL_RETURN_IF_ERROR(RegisterCompiledModel(
          env, *lm_resources, textenc_options, kTextEncTypes[i],
          absl::StrCat("flux2_textenc_", i), resources, graph_compiler));
    }

    ABSL_RETURN_IF_ERROR(RegisterCompiledModel(
        env, *lm_resources, dit_options,
        lm::proto::Text2ImageMetadata::TF_LITE_DIFFUSION_TRANSFORMER_INITIAL,
        "flux2_dit_initial", resources, graph_compiler));

    for (size_t i = 0; i < kDoubleBlockTypes.size(); ++i) {
      ABSL_RETURN_IF_ERROR(RegisterCompiledModel(
          env, *lm_resources, dit_options, kDoubleBlockTypes[i],
          absl::StrCat("flux2_dit_double_", i), resources, graph_compiler));
    }

    for (size_t i = 0; i < kSingleBlockTypes.size(); ++i) {
      ABSL_RETURN_IF_ERROR(RegisterCompiledModel(
          env, *lm_resources, dit_options, kSingleBlockTypes[i],
          absl::StrCat("flux2_dit_single_", i), resources, graph_compiler));
    }

    ABSL_RETURN_IF_ERROR(RegisterCompiledModel(
        env, *lm_resources, dit_options,
        lm::proto::Text2ImageMetadata::TF_LITE_DIFFUSION_TRANSFORMER_FINAL,
        "flux2_dit_final", resources, graph_compiler));
  } else {
    ABSL_RETURN_IF_ERROR(RegisterCompiledModel(
        env, *lm_resources, textenc_options,
        lm::proto::Text2ImageMetadata::TF_LITE_TEXT_ENCODER, "flux2_textenc",
        resources, graph_compiler));
    ABSL_RETURN_IF_ERROR(RegisterCompiledModel(
        env, *lm_resources, dit_options,
        lm::proto::Text2ImageMetadata::TF_LITE_IMAGE_DENOISER, "flux2_dit",
        resources, graph_compiler));
  }

  ABSL_RETURN_IF_ERROR(RegisterCompiledModel(
      env, *lm_resources, vae_options,
      lm::proto::Text2ImageMetadata::TF_LITE_IMAGE_DECODER, "flux2_vae",
      resources, graph_compiler));
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<Flux2ResolvedGpuPrecisions> ResolveFlux2GpuPrecisionsForTesting(
    const Flux2ModelConfig& config,
    const lm::proto::Text2ImageMetadata* absl_nullable embedded_metadata) {
  return ResolveFlux2GpuPrecisions(config, embedded_metadata);
}

absl::Status ValidateFlux2SessionImageSize(
    const Flux2ModelConfig& config,
    const MessageLite* absl_nullable session_config) {
  if (session_config == nullptr) {
    return absl::OkStatus();
  }
  lm::proto::Text2ImageSessionConfig parsed;
  if (session_config->GetTypeName() != parsed.GetTypeName()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Expected Text2ImageSessionConfig for FLUX.2 session_config, got '",
        session_config->GetTypeName(), "'."));
  }
  parsed.CheckTypeAndMergeFrom(*session_config);
  const int width = parsed.width();
  const int height = parsed.height();
  if (width == 0 && height == 0) {
    return absl::OkStatus();
  }
  if (width <= 0 || height <= 0 || width != height) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "FLUX.2 requires square image dimensions matching bundle static "
        "img_size %dx%d, got %dx%d.",
        config.img_size, config.img_size, width, height));
  }
  if (width != config.img_size) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Requested --img_size %dx%d does not match FLUX.2 bundle static "
        "img_size %dx%d (pass --img_size=0 or --img_size=%d).",
        width, height, config.img_size, config.img_size, config.img_size));
  }
  return absl::OkStatus();
}

absl::Status InitFlux2Resources(
    Flux2ModelConfig& config, absl::string_view model_folder,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    ::litert::Environment& env, ModelResources& resources,
    bool use_embedded_precision_defaults,
    absl::string_view litert_dispatch_lib_dir, bool npu_allow_cpu_fallback,
    const MessageLite* absl_nullable session_config) {
  return InitFlux2ResourcesImpl(config, model_folder, cache_dir, backend,
                                num_threads, env, resources,
                                use_embedded_precision_defaults,
                                litert_dispatch_lib_dir, npu_allow_cpu_fallback,
                                /*graph_compiler=*/nullptr, session_config);
}

absl::Status InitFlux2ResourcesForTesting(
    Flux2ModelConfig& config, absl::string_view model_folder,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    ::litert::Environment& env, ModelResources& resources,
    bool use_embedded_precision_defaults,
    absl::string_view litert_dispatch_lib_dir, bool npu_allow_cpu_fallback,
    Flux2GraphCompilerFn graph_compiler,
    const MessageLite* absl_nullable session_config) {
  return InitFlux2ResourcesImpl(
      config, model_folder, cache_dir, backend, num_threads, env, resources,
      use_embedded_precision_defaults, litert_dispatch_lib_dir,
      npu_allow_cpu_fallback, &graph_compiler, session_config);
}

absl::Status CreateFlux2Components(
    const Flux2ModelConfig& config, absl::string_view model_folder,
    std::unique_ptr<PromptSource> absl_nonnull prompt_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages,
    Stage<Output>* absl_nullable* absl_nonnull output_stage) {
  if (!resources->HasLmModelResources()) {
    return absl::InvalidArgumentError(
        "FLUX.2 requires a .litertlm model container in ModelResources.");
  }
  auto lm_resources = resources->GetLmModelResources();
  auto tok = lm_resources->GetTokenizer();
  if (!tok.ok()) {
    tok = lm_resources->GetTokenizer(
        lm::proto::EmbeddingMetadata::TF_LITE_TEXT_ENCODER);
  }
  if (!tok.ok()) {
    return tok.status();
  }
  std::unique_ptr<support::Tokenizer> tokenizer = *std::move(tok);

  const bool is_klein =
      config.is_klein || resources->GetCompiledModel("flux2_dit_initial").ok();
  if (is_klein) {
    return CreateKleinComponents(config, *lm_resources,
                                 std::move(prompt_source), std::move(tokenizer),
                                 *resources, stages, output_stage);
  }
  return CreateBonsaiComponents(config, std::move(prompt_source),
                                std::move(tokenizer), *resources, stages,
                                output_stage);
}

LeasedText2ImageSessionFactory::ComponentBuilder MakeFlux2ComponentBuilder(
    Flux2ModelConfig base_config, std::string model_folder) {
  return [base_config = std::move(base_config),
          model_folder = std::move(model_folder)](
             const lm::proto::Text2ImageSessionConfig& effective_config,
             std::unique_ptr<PromptSource> absl_nonnull prompt_source,
             std::shared_ptr<ModelResources> absl_nonnull model_resources,
             std::vector<std::unique_ptr<internal::StageBase>>& stages)
             -> absl::StatusOr<Stage<Output>* absl_nonnull> {
    Flux2ModelConfig session_model_config = base_config;
    if (effective_config.width() > 0 || effective_config.height() > 0) {
      if (effective_config.width() != effective_config.height()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "FLUX.2 requires square image dimensions (width == height), got ",
            effective_config.width(), "x", effective_config.height()));
      }
      session_model_config.img_size = effective_config.width();
    }
    if (effective_config.num_inference_steps() > 0) {
      session_model_config.steps = effective_config.num_inference_steps();
    }
    if (effective_config.has_seed()) {
      session_model_config.default_seed =
          static_cast<uint64_t>(effective_config.seed());
    }
    Stage<Output>* output_stage = nullptr;
    ABSL_RETURN_IF_ERROR(CreateFlux2Components(
        session_model_config, model_folder, std::move(prompt_source),
        std::move(model_resources), stages, &output_stage));
    if (output_stage == nullptr) {
      return absl::InternalError("Output stage must not be null.");
    }
    return output_stage;
  };
}

}  // namespace litert::omni::text2image
