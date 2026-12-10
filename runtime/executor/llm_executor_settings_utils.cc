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

#include "runtime/executor/llm_executor_settings_utils.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_cpu_options.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "litert/experimental/custom_ops/gated_delta_net/gated_delta_update_litert_custom_op.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/ynnpack_mode.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/file_util.h"
#include "runtime/util/model_type_utils.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {

namespace {

// Default number of threads for WebGPU weight upload and kernel compilation.
constexpr int kDefaultNumThreadsToUpload = 2;
constexpr int kDefaultNumThreadsToCompile = 1;
constexpr int kDefaultNumStepsOfCommandBufferPreparations = 2;

constexpr std::array<absl::string_view, 1> kVerifyStateTriggerPrefixes = {
    "kv_cache_vstep",
};
constexpr std::array<absl::string_view, 3> kRollingStateBufferStoragePatterns =
    {
        "kv_cache_ple_c_",
        "kv_cache_ple_ng_",
        "kv_cache_vstep",
};

// Collects the subset of `kRollingStateBufferStoragePatterns` present in
// `TF_LITE_PREFILL_DECODE` signatures, gated on the presence of a
// `kVerifyStateTriggerPrefixes` output (`kv_cache_vstep*`). Existing models
// (including non-speculative models that have `kv_cache_ple_c_*` /
// `kv_cache_ple_ng_*` tensors without `kv_cache_vstep*`) therefore keep their
// exact GPU program-cache fingerprint and storage layout.
std::vector<absl::string_view> CollectRollingStateBufferStoragePatterns(
    ModelResources* resources) {
  if (resources == nullptr) {
    return {};
  }
  auto model =
      resources->GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE);
  if (!model.ok() || *model == nullptr) {
    return {};
  }
  auto signatures = (*model)->GetSignatures();
  if (!signatures.HasValue()) {
    return {};
  }
  bool has_verify_trigger = false;
  std::array<bool, kRollingStateBufferStoragePatterns.size()> matched{};
  auto record_tensor = [&](absl::string_view name, bool is_output) {
    if (is_output) {
      for (absl::string_view trigger : kVerifyStateTriggerPrefixes) {
        if (absl::StartsWith(name, trigger)) {
          has_verify_trigger = true;
          break;
        }
      }
    }
    for (size_t i = 0; i < kRollingStateBufferStoragePatterns.size(); ++i) {
      if (!matched[i] &&
          absl::StartsWith(name, kRollingStateBufferStoragePatterns[i])) {
        matched[i] = true;
      }
    }
  };
  for (const SimpleSignature& sig : *signatures) {
    for (absl::string_view name : sig.InputNames()) {
      record_tensor(name, /*is_output=*/false);
    }
    for (absl::string_view name : sig.OutputNames()) {
      record_tensor(name, /*is_output=*/true);
    }
  }
  if (!has_verify_trigger) {
    return {};
  }
  std::vector<absl::string_view> result;
  result.reserve(kRollingStateBufferStoragePatterns.size());
  for (size_t i = 0; i < kRollingStateBufferStoragePatterns.size(); ++i) {
    if (matched[i]) {
      result.push_back(kRollingStateBufferStoragePatterns[i]);
    }
  }
  return result;
}

// Only YnnpackMode::kAuto uses it, in builds that have YNNPACK.
#if defined(LITERT_HAS_YNNPACK)
// Best-effort executor-level guard for direct executor callers: only returns
// true when LlmMetadata explicitly marks the model as Gemma. Missing metadata
// or unset llm_model_type intentionally fails open here; the engine-level
// override in EngineSettings::MaybeUpdateAndValidate is the primary guard and
// also handles legacy bundles whose model type is inferred from the tokenizer.
bool IsGemmaModelResources(ModelResources& resources) {
  auto metadata = resources.GetLlmMetadata();
  return metadata.ok() && *metadata != nullptr &&
         (*metadata)->has_llm_model_type() &&
         IsGemmaModel((*metadata)->llm_model_type());
}
#endif  // defined(LITERT_HAS_YNNPACK)

}  // namespace

absl::StatusOr<Backend> GetSamplerBackend(
    const LlmExecutorSettings& executor_settings) {
  Backend backend = executor_settings.GetBackend();
  Backend sampler_backend = executor_settings.GetSamplerBackend();

  if (sampler_backend == Backend::UNSPECIFIED) {
    sampler_backend = backend == Backend::NPU ? Backend::CPU : backend;
  }

  if (sampler_backend != Backend::CPU && sampler_backend != Backend::GPU) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unsupported sampler backend: ", sampler_backend,
                     " for backend: ", backend));
  }

  return sampler_backend;
}

absl::StatusOr<litert::Options> CreateCompilationOptions(
    const LlmExecutorSettings& executor_settings,
    const ActivationDataType& activation_data_type,
    std::optional<ModelSignatures*> signatures,
    std::optional<std::string> cache_suffix, ModelResources* resources) {
  LITERT_ASSIGN_OR_RETURN(auto compilation_options, Options::Create());
  LITERT_RETURN_IF_ERROR(
      litert::gated_delta_net::RegisterGatedDeltaNetCustomOps(
          compilation_options));
  [[maybe_unused]] std::string cache_path = executor_settings.GetCacheDir();

  switch (executor_settings.GetBackend()) {
    case Backend::GPU: {
      AdvancedSettings advanced_settings;
      if (executor_settings.GetAdvancedSettings()) {
        advanced_settings = *executor_settings.GetAdvancedSettings();
      }
      // TODO: b/403132820 - Add accelerator compilation options for ML_DRIFT.
      LITERT_ASSIGN_OR_RETURN(
          auto& gpu_compilation_options,
          compilation_options.GetOptions<::litert::GpuOptions>());
      gpu_compilation_options.EnableInfiniteFloatCapping(true);
      if (activation_data_type == ActivationDataType::FLOAT32) {
        gpu_compilation_options.SetPrecision(GpuOptions::Precision::kFp32);
      } else {
        gpu_compilation_options.SetPrecision(GpuOptions::Precision::kFp16);
      }
#if defined(__APPLE__)
      gpu_compilation_options.SetPreferTextureWeights(false);
      gpu_compilation_options.EnableMetalResidencySet(
          advanced_settings.gpu_enable_metal_residency_set);
#else   // !__APPLE__
      gpu_compilation_options.SetPreferTextureWeights(true);
#endif  // !__APPLE__

      auto model_scoped_file =
          executor_settings.GetModelAssets().GetScopedFile();
      bool has_valid_model_fd = model_scoped_file.ok() &&
                                *model_scoped_file != nullptr &&
                                (*model_scoped_file)->IsValid();

      auto program_cache_file = executor_settings.GetProgramCacheFile(
          absl::StrCat(cache_suffix.value_or(""),
                       ExecutorSettingsBase::kMlDriftCacheSuffix),
          /*check_and_clean=*/true);
      bool has_valid_program_cache_fd =
          program_cache_file.ok() &&
          !std::holds_alternative<std::string>(*program_cache_file);
      auto weight_cache_file = executor_settings.GetWeightCacheFile(
          absl::StrCat(cache_suffix.value_or(""),
                       ExecutorSettingsBase::kMlDriftWeightCacheSuffix),
          /*check_and_clean=*/true);
      bool has_valid_weight_cache_fd =
          weight_cache_file.ok() &&
          !std::holds_alternative<std::string>(*weight_cache_file);

      auto model_path_or_status = executor_settings.GetModelAssets().GetPath();
      std::string cache_key;
      if (model_path_or_status.ok()) {
        // If the model path is available, use the model name as the cache key.
        absl::string_view model_path = *model_path_or_status;
        absl::string_view model_name = Basename(model_path);
        auto metadata_id_or = GetFileCacheIdentifier(model_path);
        if (metadata_id_or.ok()) {
          cache_key = absl::StrCat(model_name, "_", *metadata_id_or);
        } else if (has_valid_model_fd) {
          // The path cannot be resolved via stat() (e.g. a virtual/relative
          // MDD path in a sandboxed process). Fall back to the file
          // descriptor, which yields an equivalent (mtime, size) identifier
          // via fstat().
          LITERT_ASSIGN_OR_RETURN(std::string metadata_id,
                                  GetFileCacheIdentifier(**model_scoped_file));
          cache_key = absl::StrCat(model_name, "_", metadata_id);
        } else {
          return metadata_id_or.status();
        }
      } else if (has_valid_model_fd &&
                 (has_valid_program_cache_fd || has_valid_weight_cache_fd)) {
        // If the model is loaded from an fd, there is no way to automatically
        // generate a unique cache key from the file descriptor.
        LITERT_ASSIGN_OR_RETURN(std::string metadata_id,
                                GetFileCacheIdentifier(**model_scoped_file));
        cache_key = absl::StrCat("fd_", metadata_id);
      }
      if (cache_suffix.has_value() && !cache_suffix->empty() &&
          !cache_key.empty()) {
        absl::StrAppend(&cache_key, *cache_suffix);
      }

      LITERT_RETURN_IF_ERROR(SetGpuCacheOptions(
          weight_cache_file, program_cache_file, cache_key,
          /*logging_prefix=*/"", advanced_settings.cache_compiled_shaders_only,
          gpu_compilation_options));
      ABSL_RETURN_IF_ERROR(SetCommonGpuOptions(
          executor_settings, gpu_compilation_options, activation_data_type));

      // Use NoExternalTensorsMode to get better performance.
      ABSL_ASSIGN_OR_RETURN(const GpuConfig gpu_config,
                            executor_settings.GetBackendConfig<GpuConfig>());
      bool external_tensor_mode = gpu_config.external_tensor_mode;
      gpu_compilation_options.EnableExternalTensorsMode(external_tensor_mode);
      bool single_kv_cache_buffer =
          signatures.has_value() &&
          signatures.value()->input_int32_param.has_value();
      if (!external_tensor_mode) {
        // This option prevents KVCache handling from being affected by
        // BHWC conversion in NoExternalTensorsMode.
        gpu_compilation_options.AddExternalTensorPattern("kv_cache_");
        // Runtime param tensors (including lora_param_tensor) are written by
        // the host (external) and read as a linear buffer (buffer storage).
        gpu_compilation_options.AddExternalTensorPattern("param_tensor");
        ABSL_ASSIGN_OR_RETURN(auto sampler_backend,
                              GetSamplerBackend(executor_settings));
        if (sampler_backend == Backend::GPU) {
          // GPU Sampler requires logits to be external tensors (PHWC4 format).
          gpu_compilation_options.AddExternalTensorPattern("logits");
        }
        gpu_compilation_options.AddExternalTensorPattern("w_prime");
        gpu_compilation_options.AddExternalTensorPattern("lora_");
      }
      gpu_compilation_options.AddBufferStorageTensorPattern("kv_cache_c_");
      gpu_compilation_options.AddBufferStorageTensorPattern("kv_cache_r_");
      if (single_kv_cache_buffer) {
        // `"kv_cache_"` already covers all `kv_cache_*` sub-patterns.
        gpu_compilation_options.AddBufferStorageTensorPattern("kv_cache_");
      } else {
        // Rolling PLE states and per-row verify states (`kv_cache_vstep*`) are
        // copied as whole buffers on draft rejection, so they need linear
        // buffer storage when the model exports speculative verify step
        // states. Gate on `kv_cache_vstep*` outputs and register only the
        // patterns that actually appear in the model's signatures so existing
        // models keep identical GPU program-cache fingerprints and layouts.
        for (absl::string_view pattern :
             CollectRollingStateBufferStoragePatterns(resources)) {
          gpu_compilation_options.AddBufferStorageTensorPattern(
              std::string(pattern).c_str());
        }
      }
      gpu_compilation_options.AddBufferStorageTensorPattern("w_prime");
      gpu_compilation_options.AddBufferStorageTensorPattern("lora_");
      gpu_compilation_options.AddBufferStorageTensorPattern("param_tensor");
      // Prefill and decode are always fully delegated to single delegate.
      gpu_compilation_options.SetHintFullyDelegatedToSingleDelegate(true);

      gpu_compilation_options.SetMadviseOriginalSharedTensors(
          advanced_settings.gpu_madvise_original_shared_tensors);
      gpu_compilation_options.SetConvertWeightsOnGpu(
          advanced_settings.convert_weights_on_gpu);
      gpu_compilation_options.EnableConstantTensorSharing(
          advanced_settings.share_constant_tensors);
      gpu_compilation_options.EnableAllowSrcQuantizedFcConvOps(
          !advanced_settings.allow_src_quantized_fc_conv_ops.has_value() ||
          advanced_settings.allow_src_quantized_fc_conv_ops.value());
      gpu_compilation_options.HintWaitingForCompletion(
          advanced_settings.hint_waiting_for_completion.has_value() &&
          advanced_settings.hint_waiting_for_completion.value());
      if (advanced_settings.hint_kernel_batch_size.has_value()) {
        gpu_compilation_options.SetKernelBatchSize(
            advanced_settings.hint_kernel_batch_size.value());
      }
      if (advanced_settings.is_benchmark) {
        gpu_compilation_options.SetSyncExecutionModeWaitType(
            GpuOptions::SyncExecutionModeWaitType::kActive);
        gpu_compilation_options.WaitForWeightsConversionComplete(
            advanced_settings
                .wait_for_weights_conversion_complete_in_benchmark);
      }
      if (advanced_settings.gpu_context_low_priority.has_value() &&
          advanced_settings.gpu_context_low_priority.value()) {
        gpu_compilation_options.SetPriority(GpuOptions::Priority::kLow);
      }
      if (!advanced_settings.preferred_device_substr.empty()) {
        gpu_compilation_options.SetPreferredDeviceSubstr(
            advanced_settings.preferred_device_substr.c_str());
      }
      gpu_compilation_options.DisableShaderOptimization(
          !advanced_settings.optimize_shader_compilation);
      // TODO b/441627719 - Select backend by runtime options.
#if defined(LITERT_USE_WEBGPU_ACCELERATOR)
      gpu_compilation_options.SetBackend(GpuOptions::Backend::kWebGpu);
#endif  // defined(LITERT_USE_WEBGPU_ACCELERATOR)
      // Prepare WebGPU or Vulkan command buffers ahead to reduce the overhead
      // of command buffer preparation. 2 steps ahead are needed because
      //   1) KV caches when single_kv_cache_buffer is false
      //   2) other input tensors when they are prepared on GPU
      // are swapped and the GPU resource bindings are the same as the previous
      // step.
      gpu_compilation_options.SetNumStepsOfCommandBufferPreparations(
          advanced_settings.num_steps_of_command_buffer_preparations >= 0
              ? advanced_settings.num_steps_of_command_buffer_preparations
              : kDefaultNumStepsOfCommandBufferPreparations);
      gpu_compilation_options.SetNumThreadsToUpload(
          advanced_settings.num_threads_to_upload >= 0
              ? advanced_settings.num_threads_to_upload
              : kDefaultNumThreadsToUpload);
      gpu_compilation_options.SetNumThreadsToCompile(
          advanced_settings.num_threads_to_compile >= 0
              ? advanced_settings.num_threads_to_compile
              : kDefaultNumThreadsToCompile);
      compilation_options.SetHardwareAccelerators(HwAccelerators::kGpu);
      break;
    }
    case Backend::NPU: {
      // Let LiteRT's NPU compiler plugin partition supported subgraphs and keep
      // the remaining ops on CPU. This is the generic LiteRT-LM fallback path
      // for NPU backends that are not packaged for the specialized NPU
      // executor.
      AdvancedSettings advanced_settings;
      if (executor_settings.GetAdvancedSettings()) {
        advanced_settings = *executor_settings.GetAdvancedSettings();
      }
      LITERT_ASSIGN_OR_RETURN(auto& runtime_options,
                              compilation_options.GetRuntimeOptions());
      runtime_options.SetDisableDelegateClustering(
          advanced_settings.disable_delegate_clustering);
      ABSL_RETURN_IF_ERROR(
          SetAppleCoreAiOptions(executor_settings, compilation_options));
      compilation_options.SetHardwareAccelerators(HwAccelerators::kNpu |
                                                  HwAccelerators::kCpu);
      break;
    }
    case Backend::CPU: {
      LITERT_ASSIGN_OR_RETURN(
          auto& cpu_compilation_options,
          compilation_options.GetOptions<::litert::CpuOptions>());
      ABSL_ASSIGN_OR_RETURN(const CpuConfig cpu_config,
                            executor_settings.GetBackendConfig<CpuConfig>());
      const uint32_t num_threads = cpu_config.number_of_threads;
      ABSL_RETURN_IF_ERROR(
          SetCpuOptions(cpu_compilation_options, num_threads));
      bool enable_ynnpack = false;
      if (cpu_config.enable_ynnpack == YnnpackMode::kOn) {
        enable_ynnpack = true;
      } else if (cpu_config.enable_ynnpack == YnnpackMode::kOff) {
        enable_ynnpack = false;
      } else if (cpu_config.enable_ynnpack == YnnpackMode::kAuto) {
        // LiteRT fails to compile the model when YNNPACK is requested and not
        // linked, so auto mode enables YNNPACK only in builds that have it.
#if defined(LITERT_HAS_YNNPACK)
        // Without the model resources, the model can't be inspected, so leave
        // YNNPACK disabled. Also keep YNNPACK disabled for Gemma models and
        // models containing odml.fused_sdpa_cache_update.
        if (resources != nullptr && !IsGemmaModelResources(*resources)) {
          const ModelSdpaOps sdpa_ops = GetModelResourcesSdpaOps(*resources);
          enable_ynnpack =
              sdpa_ops.has_sdpa && !sdpa_ops.has_fused_sdpa_cache_update;
        }
#endif  // defined(LITERT_HAS_YNNPACK)
      }
      cpu_compilation_options.SetEnableYNNPack(enable_ynnpack);
      auto weight_cache_file = executor_settings.GetWeightCacheFile(
          absl::StrCat(cache_suffix.value_or(""),
                       ExecutorSettingsBase::kXnnpackCacheSuffix),
          /*check_and_clean=*/true);
      ABSL_RETURN_IF_ERROR(SetCpuCacheOptions(
          weight_cache_file, "LLM", cpu_compilation_options));
      LITERT_ASSIGN_OR_RETURN(auto& runtime_options,
                              compilation_options.GetRuntimeOptions());
      runtime_options.SetCompressQuantizationZeroPoints(true);
      AdvancedSettings advanced_settings;
      if (executor_settings.GetAdvancedSettings()) {
        advanced_settings = *executor_settings.GetAdvancedSettings();
      }
      runtime_options.SetDisableDelegateClustering(
          advanced_settings.disable_delegate_clustering);
      compilation_options.SetHardwareAccelerators(HwAccelerators::kCpu);
      break;
    }
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported backend: ", executor_settings.GetBackend()));
  }

  AdvancedSettings advanced_settings;
  if (executor_settings.GetAdvancedSettings()) {
    advanced_settings = *executor_settings.GetAdvancedSettings();
  }
  if (advanced_settings.enable_profiling) {
    LITERT_ASSIGN_OR_RETURN(auto& runtime_options,
                            compilation_options.GetRuntimeOptions());
    runtime_options.SetEnableProfiling(/*enabled=*/true);
  }

  if (!executor_settings.GetSelectedSignatures().empty()) {
    std::vector<absl::string_view> selected_signatures;
    selected_signatures.reserve(
        executor_settings.GetSelectedSignatures().size());
    for (const auto& sig : executor_settings.GetSelectedSignatures()) {
      selected_signatures.push_back(sig);
    }
    LITERT_ASSIGN_OR_RETURN(auto& runtime_options,
                            compilation_options.GetRuntimeOptions());
    LITERT_RETURN_IF_ERROR(
        runtime_options.SetSelectedSignatures(selected_signatures));
  }

  return compilation_options;
}

}  // namespace litert::lm
