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

#include "omni/text2image/flux3/flux3_factory.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/nvidia_npu.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "omni/text2image/flux2/flux2_math.h"
#include "omni/text2image/flux3/flux3_denoiser_stage.h"
#include "omni/text2image/flux3/flux3_model_config.h"
#include "omni/text2image/flux3/flux3_text_encoder_stage.h"
#include "omni/text2image/io_types.h"
#include "omni/text2image/prompt_source.h"
#include "omni/text2image/t2i_compile_utils.h"
#include "omni/text2image/text2image_session.h"
#include "omni/text2image/vae_decoder_stage.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/embedding_metadata.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "runtime/proto/text2image_session_config.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::text2image {
namespace {

absl::Status RegisterShardByKey(
    ::litert::Environment& env, lm::ModelResources& lm_resources,
    const ModelOptions& options, absl::string_view section_key,
    absl::string_view resource_name, ModelResources& resources,
    T2iGraphCompilerFn* absl_nullable graph_compiler) {
  ABSL_ASSIGN_OR_RETURN(const absl::string_view buffer,
                        LoadT2iShardBuffer(lm_resources, section_key));
  return CompileAndRegisterT2iGraph(env, options, buffer, resource_name,
                                    resources, graph_compiler);
}

absl::Status InitFlux3ResourcesImpl(
    Flux3ModelConfig& config, absl::string_view model_folder,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    ::litert::Environment& env, ModelResources& resources,
    absl::string_view litert_dispatch_lib_dir, bool npu_allow_cpu_fallback,
    T2iGraphCompilerFn* absl_nullable graph_compiler,
    const MessageLite* absl_nullable session_config,
    bool use_embedded_metadata) {
  if (!resources.HasLmModelResources()) {
    return absl::NotFoundError(
        absl::StrCat("No .litertlm model container found in: ", model_folder));
  }
  auto lm_resources = resources.GetLmModelResources();
  if (use_embedded_metadata) {
    if (auto embedded = lm_resources->GetText2ImageMetadata();
        embedded.ok() && *embedded != nullptr) {
      ABSL_RETURN_IF_ERROR(PopulateFlux3ConfigFromMetadata(**embedded, config));
    } else {
      ABSL_RETURN_IF_ERROR(ValidateFlux3ModelConfig(config));
    }
  } else {
    ABSL_RETURN_IF_ERROR(ValidateFlux3ModelConfig(config));
  }

  ABSL_RETURN_IF_ERROR(ValidateSquareSessionImageSize(config.img_size, "FLUX.3",
                                                      session_config));

  const lm::Backend textenc_backend = config.textenc_backend.value_or(backend);
  const lm::Backend dit_backend = config.dit_backend.value_or(backend);
  const lm::Backend vae_backend = config.vae_backend.value_or(backend);
  const bool uses_nvidia_npu =
      IsNvidiaNpu(textenc_backend, litert_dispatch_lib_dir) ||
      IsNvidiaNpu(dit_backend, litert_dispatch_lib_dir) ||
      IsNvidiaNpu(vae_backend, litert_dispatch_lib_dir);
  if (uses_nvidia_npu) {
    ABSL_RETURN_IF_ERROR(ValidateNvidiaNpuT2iCacheDir(
        "flux3", "FLUX.3", model_folder, cache_dir));
  }

  const GpuOptions::Precision textenc_prec = ResolveGpuPrecision(
      config.textenc_gpu_precision, config.gpu_precision,
      /*force_fp32_on_gpu=*/false, GpuOptions::Precision::kFp16);
  const GpuOptions::Precision dit_prec = ResolveGpuPrecision(
      config.dit_gpu_precision, config.gpu_precision,
      /*force_fp32_on_gpu=*/false, GpuOptions::Precision::kFp32);
  const GpuOptions::Precision vae_prec = ResolveGpuPrecision(
      config.vae_gpu_precision, config.gpu_precision,
      /*force_fp32_on_gpu=*/false, GpuOptions::Precision::kFp16);

  ModelOptions textenc_options = MakeModelOptions(
      model_folder, cache_dir, textenc_backend, num_threads,
      /*force_fp32_on_gpu=*/false, textenc_prec, litert_dispatch_lib_dir);
  textenc_options.npu_require_full_acceleration = !npu_allow_cpu_fallback;
  ModelOptions dit_options = MakeModelOptions(
      model_folder, cache_dir, dit_backend, num_threads,
      /*force_fp32_on_gpu=*/false, dit_prec, litert_dispatch_lib_dir);
  dit_options.npu_require_full_acceleration = !npu_allow_cpu_fallback;
  ModelOptions vae_options = MakeModelOptions(
      model_folder, cache_dir, vae_backend, num_threads,
      /*force_fp32_on_gpu=*/false, vae_prec, litert_dispatch_lib_dir);
  vae_options.npu_require_full_acceleration = !npu_allow_cpu_fallback;

  ABSL_RETURN_IF_ERROR(
      lm_resources->GetGenericBinaryDataBuffer(config.text_embed_table_key)
          .status());

  for (size_t i = 0; i < config.text_encoder_section_names.size(); ++i) {
    ABSL_RETURN_IF_ERROR(RegisterShardByKey(
        env, *lm_resources, textenc_options,
        config.text_encoder_section_names[i], absl::StrCat("text_encoder_", i),
        resources, graph_compiler));
  }
  ABSL_RETURN_IF_ERROR(RegisterShardByKey(
      env, *lm_resources, dit_options, config.dit_initial_section_name,
      "dit_initial", resources, graph_compiler));
  for (size_t i = 0; i < config.txt_mode_section_names.size(); ++i) {
    ABSL_RETURN_IF_ERROR(RegisterShardByKey(
        env, *lm_resources, dit_options, config.txt_mode_section_names[i],
        absl::StrCat("dit_txt_mode_", i), resources, graph_compiler));
  }
  for (size_t i = 0; i < config.img_mode_section_names.size(); ++i) {
    ABSL_RETURN_IF_ERROR(RegisterShardByKey(
        env, *lm_resources, dit_options, config.img_mode_section_names[i],
        absl::StrCat("dit_img_mode_", i), resources, graph_compiler));
  }
  for (size_t i = 0; i < config.single_block_section_names.size(); ++i) {
    ABSL_RETURN_IF_ERROR(RegisterShardByKey(
        env, *lm_resources, dit_options, config.single_block_section_names[i],
        absl::StrCat("dit_single_block_", i), resources, graph_compiler));
  }
  ABSL_RETURN_IF_ERROR(RegisterShardByKey(
      env, *lm_resources, dit_options, config.dit_final_section_name,
      "dit_final", resources, graph_compiler));
  ABSL_RETURN_IF_ERROR(RegisterShardByKey(
      env, *lm_resources, vae_options, config.vae_decoder_section_name,
      "vae_decoder", resources, graph_compiler));
  return absl::OkStatus();
}

}  // namespace

absl::Status InitFlux3Resources(
    Flux3ModelConfig& config, absl::string_view model_folder,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    ::litert::Environment& env, ModelResources& resources,
    absl::string_view litert_dispatch_lib_dir, bool npu_allow_cpu_fallback,
    const MessageLite* absl_nullable session_config,
    bool use_embedded_metadata) {
  return InitFlux3ResourcesImpl(config, model_folder, cache_dir, backend,
                                num_threads, env, resources,
                                litert_dispatch_lib_dir, npu_allow_cpu_fallback,
                                /*graph_compiler=*/nullptr, session_config,
                                use_embedded_metadata);
}

absl::Status InitFlux3ResourcesForTesting(
    Flux3ModelConfig& config, absl::string_view model_folder,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    ::litert::Environment& env, ModelResources& resources,
    absl::string_view litert_dispatch_lib_dir, bool npu_allow_cpu_fallback,
    T2iGraphCompilerFn graph_compiler,
    const MessageLite* absl_nullable session_config,
    bool use_embedded_metadata) {
  return InitFlux3ResourcesImpl(
      config, model_folder, cache_dir, backend, num_threads, env, resources,
      litert_dispatch_lib_dir, npu_allow_cpu_fallback, &graph_compiler,
      session_config, use_embedded_metadata);
}

absl::Status CreateFlux3Components(
    const Flux3ModelConfig& config,
    std::unique_ptr<PromptSource> absl_nonnull prompt_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages,
    Stage<Output>* absl_nullable* absl_nonnull output_stage) {
  ABSL_RETURN_IF_ERROR(ValidateFlux3ModelConfig(config));
  if (!resources->HasLmModelResources()) {
    return absl::InvalidArgumentError(
        "FLUX.3 requires a .litertlm model container in ModelResources.");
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

  ABSL_ASSIGN_OR_RETURN(
      const absl::string_view embed_table_fp16,
      lm_resources->GetGenericBinaryDataBuffer(config.text_embed_table_key));

  // 1. Build `Flux3TextEncoderStage`.
  Flux3TextEncoderStage::Config te_cfg;
  te_cfg.framing.seq_len = config.text_window;
  te_cfg.framing.pad_token_id = config.pad_token_id;
  te_cfg.framing.prompt_prefix = config.prompt_prefix;
  te_cfg.framing.prefix_token_ids = config.prefix_token_ids;
  te_cfg.framing.suffix_token_ids = config.suffix_token_ids;
  te_cfg.prompt_dim = config.prompt_dim;
  te_cfg.rope_theta = config.text_rope_theta;
  te_cfg.pad_position_id = config.pad_position_id;

  const size_t num_te = config.text_encoder_section_names.size();
  te_cfg.shard_input_indices.resize(num_te);
  te_cfg.shard_resource_names.resize(num_te);
  te_cfg.shard_output_names.resize(num_te);
  std::vector<std::unique_ptr<LiteRtRunner>> te_runners;
  te_runners.reserve(num_te);
  for (size_t i = 0; i < num_te; ++i) {
    const std::string res_name = absl::StrCat("text_encoder_", i);
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> shard_model,
                          resources->GetCompiledModel(res_name));
    ABSL_ASSIGN_OR_RETURN(
        te_cfg.shard_input_indices[i].hidden,
        ResolveSignatureArgInputIndex(*shard_model, 0, "hidden"));
    ABSL_ASSIGN_OR_RETURN(
        te_cfg.shard_input_indices[i].attention_mask,
        ResolveSignatureArgInputIndex(*shard_model, 1, "attention_mask"));
    ABSL_ASSIGN_OR_RETURN(
        te_cfg.shard_input_indices[i].cos,
        ResolveSignatureArgInputIndex(*shard_model, 2, "cos"));
    ABSL_ASSIGN_OR_RETURN(
        te_cfg.shard_input_indices[i].sin,
        ResolveSignatureArgInputIndex(*shard_model, 3, "sin"));
    te_cfg.shard_resource_names[i] = res_name;
    te_cfg.shard_output_names[i] = GetSignatureOutputNameList(*shard_model);
    te_runners.push_back(std::make_unique<LiteRtRunnerImpl>(shard_model.get()));
  }
  ABSL_ASSIGN_OR_RETURN(
      auto text_encoder,
      Flux3TextEncoderStage::Create(prompt_source.get(), std::move(tokenizer),
                                    std::move(te_runners), embed_table_fp16,
                                    std::move(te_cfg)));

  // 2. Build `Flux3DenoiserStage`.
  Flux3DenoiserStage::Config dit_cfg;
  dit_cfg.img_size = config.img_size;
  dit_cfg.packed_ch = config.packed_ch;
  dit_cfg.dit_hidden_dim = config.dit_dim;
  dit_cfg.prompt_dim = config.prompt_dim;
  dit_cfg.text_window = config.text_window;
  dit_cfg.pad_multiple = config.pad_multiple;
  dit_cfg.steps = config.steps;
  dit_cfg.default_seed = config.default_seed;
  dit_cfg.flow_shift = config.flow_shift;
  dit_cfg.dit_rope_axes_dim = config.rope_axes_dims;
  dit_cfg.dit_rope_theta = config.rope_theta;
  dit_cfg.image_rope_scale = config.image_rope_scale;

  Flux3DenoiserStage::Runners dit_runners;
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> initial_model,
                        resources->GetCompiledModel("dit_initial"));
  ABSL_ASSIGN_OR_RETURN(
      dit_cfg.input_indices.initial.hidden,
      ResolveSignatureArgInputIndex(*initial_model, 0, "hidden"));
  ABSL_ASSIGN_OR_RETURN(
      dit_cfg.input_indices.initial.enc,
      ResolveSignatureArgInputIndex(*initial_model, 1, "enc"));
  ABSL_ASSIGN_OR_RETURN(
      dit_cfg.input_indices.initial.sigma_cur,
      ResolveSignatureArgInputIndex(*initial_model, 2, "sigma_cur"));
  ABSL_ASSIGN_OR_RETURN(
      dit_cfg.input_indices.initial.sigma_next,
      ResolveSignatureArgInputIndex(*initial_model, 3, "sigma_next"));
  dit_cfg.resource_names.initial = "dit_initial";
  dit_cfg.output_names.initial = GetSignatureOutputNameList(*initial_model);
  dit_runners.initial =
      std::make_unique<LiteRtRunnerImpl>(initial_model.get());

  const size_t num_txt = config.txt_mode_section_names.size();
  dit_cfg.input_indices.txt_mode.resize(num_txt);
  dit_cfg.resource_names.txt_mode.resize(num_txt);
  dit_cfg.output_names.txt_mode.resize(num_txt);
  for (size_t i = 0; i < num_txt; ++i) {
    const std::string res_name = absl::StrCat("dit_txt_mode_", i);
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> m,
                          resources->GetCompiledModel(res_name));
    ABSL_ASSIGN_OR_RETURN(dit_cfg.input_indices.txt_mode[i].text,
                          ResolveSignatureArgInputIndex(*m, 0, "text"));
    ABSL_ASSIGN_OR_RETURN(
        dit_cfg.input_indices.txt_mode[i].txt_early_mod,
        ResolveSignatureArgInputIndex(*m, 1, "txt_early_mod"));
    ABSL_ASSIGN_OR_RETURN(dit_cfg.input_indices.txt_mode[i].cos,
                          ResolveSignatureArgInputIndex(*m, 2, "cos"));
    ABSL_ASSIGN_OR_RETURN(dit_cfg.input_indices.txt_mode[i].sin,
                          ResolveSignatureArgInputIndex(*m, 3, "sin"));
    ABSL_ASSIGN_OR_RETURN(dit_cfg.input_indices.txt_mode[i].txt_mask,
                          ResolveSignatureArgInputIndex(*m, 4, "txt_mask"));
    dit_cfg.resource_names.txt_mode[i] = res_name;
    dit_cfg.output_names.txt_mode[i] = GetSignatureOutputNameList(*m);
    dit_runners.txt_mode.push_back(std::make_unique<LiteRtRunnerImpl>(m.get()));
  }

  const size_t num_img = config.img_mode_section_names.size();
  dit_cfg.input_indices.img_mode.resize(num_img);
  dit_cfg.resource_names.img_mode.resize(num_img);
  dit_cfg.output_names.img_mode.resize(num_img);
  for (size_t i = 0; i < num_img; ++i) {
    const std::string res_name = absl::StrCat("dit_img_mode_", i);
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> m,
                          resources->GetCompiledModel(res_name));
    ABSL_ASSIGN_OR_RETURN(dit_cfg.input_indices.img_mode[i].image,
                          ResolveSignatureArgInputIndex(*m, 0, "image"));
    ABSL_ASSIGN_OR_RETURN(
        dit_cfg.input_indices.img_mode[i].img_early_mod,
        ResolveSignatureArgInputIndex(*m, 1, "img_early_mod"));
    ABSL_ASSIGN_OR_RETURN(dit_cfg.input_indices.img_mode[i].cos,
                          ResolveSignatureArgInputIndex(*m, 2, "cos"));
    ABSL_ASSIGN_OR_RETURN(dit_cfg.input_indices.img_mode[i].sin,
                          ResolveSignatureArgInputIndex(*m, 3, "sin"));
    dit_cfg.resource_names.img_mode[i] = res_name;
    dit_cfg.output_names.img_mode[i] = GetSignatureOutputNameList(*m);
    dit_runners.img_mode.push_back(std::make_unique<LiteRtRunnerImpl>(m.get()));
  }

  const size_t num_sgl = config.single_block_section_names.size();
  dit_cfg.input_indices.single_blocks.resize(num_sgl);
  dit_cfg.resource_names.single_blocks.resize(num_sgl);
  dit_cfg.output_names.single_blocks.resize(num_sgl);
  for (size_t i = 0; i < num_sgl; ++i) {
    const std::string res_name = absl::StrCat("dit_single_block_", i);
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> m,
                          resources->GetCompiledModel(res_name));
    ABSL_ASSIGN_OR_RETURN(dit_cfg.input_indices.single_blocks[i].image,
                          ResolveSignatureArgInputIndex(*m, 0, "image"));
    ABSL_ASSIGN_OR_RETURN(dit_cfg.input_indices.single_blocks[i].text,
                          ResolveSignatureArgInputIndex(*m, 1, "text"));
    ABSL_ASSIGN_OR_RETURN(
        dit_cfg.input_indices.single_blocks[i].img_single_mod,
        ResolveSignatureArgInputIndex(*m, 2, "img_single_mod"));
    ABSL_ASSIGN_OR_RETURN(
        dit_cfg.input_indices.single_blocks[i].txt_single_mod,
        ResolveSignatureArgInputIndex(*m, 3, "txt_single_mod"));
    ABSL_ASSIGN_OR_RETURN(dit_cfg.input_indices.single_blocks[i].cos,
                          ResolveSignatureArgInputIndex(*m, 4, "cos"));
    ABSL_ASSIGN_OR_RETURN(dit_cfg.input_indices.single_blocks[i].sin,
                          ResolveSignatureArgInputIndex(*m, 5, "sin"));
    ABSL_ASSIGN_OR_RETURN(dit_cfg.input_indices.single_blocks[i].joint_mask,
                          ResolveSignatureArgInputIndex(*m, 6, "joint_mask"));
    dit_cfg.resource_names.single_blocks[i] = res_name;
    dit_cfg.output_names.single_blocks[i] = GetSignatureOutputNameList(*m);
    dit_runners.single_blocks.push_back(
        std::make_unique<LiteRtRunnerImpl>(m.get()));
  }

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> final_model,
                        resources->GetCompiledModel("dit_final"));
  ABSL_ASSIGN_OR_RETURN(
      dit_cfg.input_indices.final_stage.image,
      ResolveSignatureArgInputIndex(*final_model, 0, "image"));
  ABSL_ASSIGN_OR_RETURN(
      dit_cfg.input_indices.final_stage.image_temb,
      ResolveSignatureArgInputIndex(*final_model, 1, "image_temb"));
  dit_cfg.resource_names.final_stage = "dit_final";
  dit_cfg.output_names.final_stage = GetSignatureOutputNameList(*final_model);
  dit_runners.final_stage =
      std::make_unique<LiteRtRunnerImpl>(final_model.get());

  ABSL_ASSIGN_OR_RETURN(
      auto denoiser,
      Flux3DenoiserStage::Create(text_encoder.get(), std::move(dit_cfg),
                                 std::move(dit_runners)));
  text_encoder->TryLinkPromptEmbedsTarget(denoiser->GetPromptEmbedsHandover());

  // 3. Reuse shared `VaeDecoderStage` + `UnpatchifyLatents`.
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> vae_model,
                        resources->GetCompiledModel("vae_decoder"));
  const int grid_dim = config.img_size / 16;
  const size_t expected_vae_in =
      static_cast<size_t>(32) * (2 * grid_dim) * (2 * grid_dim);
  VaeDecoderStage::Config vae_cfg{
      .image_width = config.img_size,
      .image_height = config.img_size,
      .expected_latent_elements = expected_vae_in,
      .stage_name = "Flux3VaeDecoderStage",
      .stage_dump_resource_name = "vae_decoder",
      .stage_dump_output_names = GetSignatureOutputNameList(*vae_model),
  };
  VaeDecoderStage::UnpackLatentsIntoFn unpack_latents_into =
      [grid_dim, bn_scale = config.latent_bn_scale,
       bn_shift = config.latent_bn_shift](
          const DenoisedLatents& denoised,
          absl::Span<float> out) -> absl::Status {
    return UnpatchifyLatentsInto(denoised.packed_latents, grid_dim, grid_dim,
                                 bn_scale, bn_shift, out);
  };
  ABSL_ASSIGN_OR_RETURN(auto vae_decoder,
                        VaeDecoderStage::CreateInto(
                            denoiser.get(), std::move(vae_cfg),
                            std::make_unique<LiteRtRunnerImpl>(vae_model.get()),
                            std::move(unpack_latents_into)));

  *output_stage = vae_decoder.get();
  stages.push_back(std::move(prompt_source));
  stages.push_back(std::move(text_encoder));
  stages.push_back(std::move(denoiser));
  stages.push_back(std::move(vae_decoder));
  return absl::OkStatus();
}

LeasedText2ImageSessionFactory::ComponentBuilder MakeFlux3ComponentBuilder(
    Flux3ModelConfig base_config) {
  return [base_config = std::move(base_config)](
             const lm::proto::Text2ImageSessionConfig& effective_config,
             std::unique_ptr<PromptSource> absl_nonnull prompt_source,
             std::shared_ptr<ModelResources> absl_nonnull model_resources,
             std::vector<std::unique_ptr<internal::StageBase>>& stages)
             -> absl::StatusOr<Stage<Output>* absl_nonnull> {
    Flux3ModelConfig session_cfg = base_config;
    if (effective_config.width() > 0 || effective_config.height() > 0) {
      if (effective_config.width() != effective_config.height()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "FLUX.3 requires square image dimensions (width == height), got ",
            effective_config.width(), "x", effective_config.height()));
      }
      session_cfg.img_size = effective_config.width();
    }
    if (effective_config.num_inference_steps() > 0) {
      session_cfg.steps = effective_config.num_inference_steps();
    }
    if (effective_config.has_seed()) {
      session_cfg.default_seed =
          static_cast<uint64_t>(effective_config.seed());
    }
    Stage<Output>* output_stage = nullptr;
    ABSL_RETURN_IF_ERROR(CreateFlux3Components(
        session_cfg, std::move(prompt_source), std::move(model_resources),
        stages, &output_stage));
    if (output_stage == nullptr) {
      return absl::InternalError("Output stage must not be null.");
    }
    return output_stage;
  };
}

}  // namespace litert::omni::text2image
