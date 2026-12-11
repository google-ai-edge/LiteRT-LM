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

#include "runtime/util/litert_util.h"

#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl  // IWYU pragma: keep
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/engine/embedding_engine_settings.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/audio/audio_executor_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/magic_number_configs_helper.h"
#include "runtime/executor/vision/vision_executor_settings.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/file_util.h"
#include "runtime/util/litert_lm_loader.h"
#include "runtime/util/logging.h"
#include "runtime/util/nvidia_dispatch_library.h"
#include "runtime/util/scoped_file.h"
#include "schema/core/litertlm_header_schema_generated.h"

namespace litert::lm {

namespace {

bool UsesNpu(Backend backend,
             const std::optional<VisionExecutorSettings>& vision_settings,
             const std::optional<AudioExecutorSettings>& audio_settings) {
  return (backend == Backend::NPU ||
          (vision_settings.has_value() &&
           vision_settings->GetBackend() == Backend::NPU) ||
          (audio_settings.has_value() &&
           audio_settings->GetBackend() == Backend::NPU));
}

// GPU_ARTISAN (and the internal TENSOR_LLM) run their decoders outside LiteRT
// but count as GPU, so their engines keep the LiteRT GPU accelerator that the
// default auto-registration gave them.
bool UsesGpu(Backend backend, Backend sampler_backend,
             const std::optional<VisionExecutorSettings>& vision_settings,
             const std::optional<AudioExecutorSettings>& audio_settings) {
  return (backend == Backend::GPU || backend == Backend::GPU_ARTISAN ||
          sampler_backend == Backend::GPU ||
          (vision_settings.has_value() &&
           (vision_settings->GetBackend() == Backend::GPU ||
            vision_settings->GetBackend() == Backend::GPU_ARTISAN)) ||
          (audio_settings.has_value() &&
           (audio_settings->GetBackend() == Backend::GPU ||
            audio_settings->GetBackend() == Backend::GPU_ARTISAN)));
}

// Restricts LiteRT automatic accelerator registration to the accelerators
// configured by the engine so NPU-only and CPU-only runs do not load unused
// accelerator libraries (such as libLiteRtGpuAccelerator.so on low-RAM SoCs).
void PopulateAutoRegisterAccelerators(
    Backend backend, Backend sampler_backend,
    const std::optional<VisionExecutorSettings>& vision_settings,
    const std::optional<AudioExecutorSettings>& audio_settings,
    std::vector<EnvironmentOptions::Option>& env_options) {
  ::litert::HwAcceleratorSet accelerators(::litert::HwAccelerators::kCpu);
#if defined(__EMSCRIPTEN__)
  accelerators |= ::litert::HwAccelerators::kWebNn;
#endif
  // Custom backends may run on the GPU, so they keep the GPU accelerator.
  if (UsesGpu(backend, sampler_backend, vision_settings, audio_settings) ||
      IsCustomBackend(backend)) {
    accelerators |= ::litert::HwAccelerators::kGpu;
  }
#if !defined(LITERT_DISABLE_NPU)
  if (UsesNpu(backend, vision_settings, audio_settings)) {
    accelerators |= ::litert::HwAccelerators::kNpu;
  }
#endif
  env_options.push_back(::litert::EnvironmentOptions::Option{
      ::litert::EnvironmentOptions::Tag::kAutoRegisterAccelerators,
      static_cast<int64_t>(accelerators.value)});
}

struct LibDirResult {
  std::string library_dir;
  bool should_set_path = false;
  bool from_settings = false;
};

LibDirResult ResolveLibraryDir(
    const ExecutorSettingsBase& main_executor_settings) {
  std::string library_dir;
  bool from_settings = false;
  if (!main_executor_settings.GetLitertDispatchLibDir().empty()) {
    library_dir = main_executor_settings.GetLitertDispatchLibDir();
    from_settings = true;
  } else {
    std::string model_path(
        main_executor_settings.GetModelAssets().GetPath().value_or(""));
    std::filesystem::path path(model_path);
    library_dir = path.parent_path().string();
  }

  bool should_set_path = false;
  if (from_settings) {
    should_set_path = true;
  } else {
#ifdef __EMSCRIPTEN__
    should_set_path = !library_dir.empty() && library_dir != "/";
#else
    should_set_path = !library_dir.empty();
#endif
  }
  return {library_dir, should_set_path, from_settings};
}

// Returns the directory for LiteRT's NPU compiler cache, or an empty string if
// the compiled model should not be cached. It follows the executor's cache
// directory: ":nocache" and ":memory" turn it off, and an empty cache directory
// means the model's directory, as for the CPU and GPU caches.
std::string ResolveCompilerCacheDir(
    const ExecutorSettingsBase& main_executor_settings) {
  const std::string& cache_dir = main_executor_settings.GetCacheDir();
  if (cache_dir == ":nocache" || cache_dir == ":memory") {
    return "";
  }
  std::string dir = cache_dir;
  if (dir.empty()) {
    std::string model_path(
        main_executor_settings.GetModelAssets().GetPath().value_or(""));
    dir = std::filesystem::path(model_path).parent_path().string();
  }
  // LiteRT fails the model load if it cannot write a new cache entry, so only a
  // writable directory is used.
  if (!IsDirectoryWritable(dir)) {
    return "";
  }
  return dir;
}

void PopulateNpuOptions(
    Backend backend,
    const std::optional<VisionExecutorSettings>& vision_settings,
    const std::optional<AudioExecutorSettings>& audio_settings,
    const ExecutorSettingsBase& main_executor_settings,
    std::vector<EnvironmentOptions::Option>& env_options) {
#if !defined(LITERT_DISABLE_NPU)
  if (UsesNpu(backend, vision_settings, audio_settings)) {
    auto [library_dir, should_set_path, from_settings] =
        ResolveLibraryDir(main_executor_settings);

    if (should_set_path) {
      // TODO(b/540445921): move the 'library_dir' to its own space.
      env_options.push_back(::litert::EnvironmentOptions::Option{
          ::litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
          library_dir.c_str()});
      if (from_settings) {
        ABSL_VLOG(1) << "Setting dispatch library path from "
                        "main_executor_settings: "
                     << library_dir;
      } else {
        ABSL_VLOG(1) << "Setting dispatch library path: " << library_dir;
      }
    } else {
      ABSL_VLOG(1) << "No valid library path provided.";
    }

    // LiteRT JIT-compiles any model without NPU bytecode once a compiler
    // plugin directory is set, so only set it when it is requested explicitly.
    const std::string& compiler_library_dir =
        main_executor_settings.GetLitertCompilerLibDir();
    if (!compiler_library_dir.empty()) {
      env_options.push_back(::litert::EnvironmentOptions::Option{
          ::litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          compiler_library_dir.c_str()});
      ABSL_VLOG(1) << "Setting compiler plugin library path: "
                   << compiler_library_dir;
    } else if (should_set_path && HasNvidiaDispatchLibrary(library_dir)) {
      // NVIDIA's TensorRT-RTX backend has no models compiled ahead of time: it
      // JIT-compiles every model, with the compiler plugin that ships beside
      // its dispatch library. So its dispatch library in the dispatch library
      // directory counts as the request.
      env_options.push_back(::litert::EnvironmentOptions::Option{
          ::litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          library_dir.c_str()});
      ABSL_VLOG(1) << "Setting compiler plugin library path to the directory "
                      "of NVIDIA's dispatch library: "
                   << library_dir;
    } else {
      ABSL_VLOG(1) << "No compiler library dir set. Models that are not "
                      "compiled ahead of time are not JIT-compiled for the "
                      "NPU and run on the CPU.";
    }

    // With a compiler cache, LiteRT saves the model compiled on the device and
    // loads it on the next run instead of compiling the model again.
    std::string cache_dir = ResolveCompilerCacheDir(main_executor_settings);
    if (!cache_dir.empty()) {
      env_options.push_back(::litert::EnvironmentOptions::Option{
          ::litert::EnvironmentOptions::Tag::kCompilerCacheDir,
          cache_dir.c_str()});
      ABSL_VLOG(1) << "Setting compiler cache dir: " << cache_dir;
    }
  }
#endif
}

}  // namespace

absl::StatusOr<OwnedEnvironment> CreateEnvironment(
    EngineSettings& engine_settings, ModelResources* model_resources) {
  const auto& main_executor_settings =
      engine_settings.GetMainExecutorSettings();
  Backend backend = main_executor_settings.GetBackend();

  std::vector<EnvironmentOptions::Option> env_options;
  auto helper = std::make_unique<MagicNumberConfigsHelper>();

  bool uses_generic_npu_compiler_plugin = false;
  if (model_resources != nullptr && backend == Backend::NPU) {
    auto aux_model_buffer =
        model_resources->GetTFLiteModelBuffer(proto::LlmMetadata::TF_LITE_AUX);
    uses_generic_npu_compiler_plugin =
        !aux_model_buffer.ok() || aux_model_buffer->empty();
  }

  if (model_resources != nullptr &&
      (backend == Backend::CPU || backend == Backend::GPU ||
       uses_generic_npu_compiler_plugin)) {
    if (!main_executor_settings.GetAdvancedSettings() ||
        main_executor_settings.GetAdvancedSettings()->configure_magic_numbers) {
      env_options =
          helper->GetLiteRtEnvOptions(*model_resources, main_executor_settings);
    }
  }

  PopulateNpuOptions(backend, engine_settings.GetVisionExecutorSettings(),
                     engine_settings.GetAudioExecutorSettings(),
                     main_executor_settings, env_options);
  PopulateAutoRegisterAccelerators(
      backend, main_executor_settings.GetSamplerBackend(),
      engine_settings.GetVisionExecutorSettings(),
      engine_settings.GetAudioExecutorSettings(), env_options);

  if (auto severity = GetMinLogSeverity()) {
    env_options.push_back(::litert::EnvironmentOptions::Option{
        ::litert::EnvironmentOptions::Tag::kMinLoggerSeverity,
        static_cast<int64_t>(ToLiteRtLogSeverityInt8(*severity))});
  }

  LITERT_ASSIGN_OR_RETURN(auto env,
                          Environment::Create(EnvironmentOptions(env_options)));
  return OwnedEnvironment{std::move(helper), std::move(env)};
}

absl::StatusOr<OwnedEnvironment> CreateEnvironment(
    EmbeddingEngineSettings& engine_settings, ModelResources* model_resources) {
  const auto& main_executor_settings =
      engine_settings.GetMainExecutorSettings();
  Backend backend = main_executor_settings.GetBackend();

  std::vector<EnvironmentOptions::Option> env_options;
  auto helper = std::make_unique<MagicNumberConfigsHelper>();

  PopulateNpuOptions(backend, engine_settings.GetVisionExecutorSettings(),
                     engine_settings.GetAudioExecutorSettings(),
                     main_executor_settings, env_options);
  PopulateAutoRegisterAccelerators(
      backend, /*sampler_backend=*/Backend::UNSPECIFIED,
      engine_settings.GetVisionExecutorSettings(),
      engine_settings.GetAudioExecutorSettings(), env_options);

  if (auto severity = GetMinLogSeverity()) {
    env_options.push_back(::litert::EnvironmentOptions::Option{
        ::litert::EnvironmentOptions::Tag::kMinLoggerSeverity,
        static_cast<int64_t>(ToLiteRtLogSeverityInt8(*severity))});
  }

  LITERT_ASSIGN_OR_RETURN(auto env,
                          Environment::Create(EnvironmentOptions(env_options)));
  return OwnedEnvironment{std::move(helper), std::move(env)};
}

absl::StatusOr<bool> ModelHasExternalWeights(const ModelAssets& model_assets) {
  if (model_assets.HasDataStream()) {
    return false;
  }

  std::unique_ptr<LitertLmLoader> loader;
  if (model_assets.HasMemoryMappedFile()) {
    ABSL_ASSIGN_OR_RETURN(auto memory_mapped_file,
                          model_assets.GetMemoryMappedFile());
    ABSL_ASSIGN_OR_RETURN(loader, LitertLmLoader::Create(memory_mapped_file));
  } else if (auto path = model_assets.GetPath(); path.ok()) {
    ABSL_ASSIGN_OR_RETURN(auto file, ScopedFile::Open(*path));
    ABSL_ASSIGN_OR_RETURN(loader, LitertLmLoader::Create(std::move(file)));
  } else {
    ABSL_ASSIGN_OR_RETURN(auto scoped_file,
                          model_assets.GetOrCreateScopedFile());
    ABSL_ASSIGN_OR_RETURN(auto duplicate_file, scoped_file->Duplicate());
    ABSL_ASSIGN_OR_RETURN(loader,
                          LitertLmLoader::Create(std::move(duplicate_file)));
  }

  return loader
             ->GetSectionLocation(
                 BufferKey(schema::AnySectionDataType_TFLiteModel,
                           proto::LlmMetadata::TF_LITE_PREFILL_DECODE))
             .ok() &&
         loader
             ->GetSectionLocation(
                 BufferKey(schema::AnySectionDataType_TFLiteWeights,
                           proto::LlmMetadata::TF_LITE_PREFILL_DECODE))
             .ok();
}

}  // namespace litert::lm
