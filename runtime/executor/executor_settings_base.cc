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

#include "runtime/executor/executor_settings_base.h"

#include <filesystem>  // NOLINT: Required for directory check.
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <system_error>  // NOLINT: Required for std::filesystem::is_directory.
#include <unordered_map>
#include <utility>
#include <variant>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_common.h"  // from @litert
#include "runtime/util/data_stream.h"
#include "runtime/util/file_util.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/status_macros.h"  // NOLINT

namespace litert::lm {
namespace {

// Table mapping dynamically registered custom executor names to synthetic
// `Backend` enum values.
// TODO(b/417814685): Decouple the custom executor implementation selector from
// the hardware `Backend` enum (`CPU`, `GPU`, `NPU`) in `ExecutorSettingsBase`
// so that a custom executor (e.g. `gemma_cpp`) can be paired with an explicit
// hardware backend (e.g. `CPU` or `GPU`).
struct CustomBackendNameTable {
  absl::Mutex mu;
  int next_id ABSL_GUARDED_BY(mu) = 1000;
  std::unordered_map<std::string, Backend> name_to_backend ABSL_GUARDED_BY(mu);
  std::unordered_map<Backend, std::string> backend_to_name ABSL_GUARDED_BY(mu);
};

CustomBackendNameTable& GetCustomBackendNameTable() {
  static absl::NoDestructor<CustomBackendNameTable> table;
  return *table;
}

using CacheFileKind = ExecutorSettingsBase::CacheFileKind;
using CacheModel = ExecutorSettingsBase::CacheModel;

constexpr CacheModel kAllCacheModels[] = {
    CacheModel::kMain,
    CacheModel::kMtpDrafter,
    CacheModel::kVisionEncoder,
    CacheModel::kVisionAdapter,
    CacheModel::kAudioEncoder,
    CacheModel::kStaticAudioEncoder,
    CacheModel::kStreamingAudioEncoder,
    CacheModel::kAudioAdapter,
    CacheModel::kTextEncoder,
};

constexpr absl::string_view kWeightBackendSuffixes[] = {
    ExecutorSettingsBase::kXnnpackCacheSuffix,
    ExecutorSettingsBase::kMlDriftWeightCacheSuffix,
    ExecutorSettingsBase::kDefaultWeightCacheSuffix,
};

constexpr absl::string_view kProgramBackendSuffixes[] = {
    ExecutorSettingsBase::kMlDriftCacheSuffix,
    ExecutorSettingsBase::kDefaultProgramCacheSuffix,
};

// Returns the model a cache `suffix` belongs to, from the name in front of the
// backend suffix, e.g. kMtpDrafter for ".mtp_drafter_mldrift_weight_cache.bin".
// Returns std::nullopt if the name isn't a known model.
std::optional<CacheModel> GetCacheModel(absl::string_view suffix,
                                        CacheFileKind kind) {
  const absl::Span<const absl::string_view> backend_suffixes =
      kind == CacheFileKind::kWeight
          ? absl::MakeConstSpan(kWeightBackendSuffixes)
          : absl::MakeConstSpan(kProgramBackendSuffixes);
  for (absl::string_view backend_suffix : backend_suffixes) {
    if (absl::ConsumeSuffix(&suffix, backend_suffix)) {
      break;
    }
  }
  for (CacheModel model : kAllCacheModels) {
    if (suffix == ExecutorSettingsBase::GetCacheModelName(model)) {
      return model;
    }
  }
  return std::nullopt;
}

absl::string_view GetCacheFileKindName(CacheFileKind kind) {
  return kind == CacheFileKind::kWeight ? "weight" : "program";
}

// Returns the scoped file set for `model`. The audio executor asks for the
// static or streaming audio encoder, which use the audio encoder's file unless
// they have their own.
std::shared_ptr<ScopedFile> FindScopedCacheFile(
    const ExecutorSettingsBase& settings, CacheModel model,
    CacheFileKind kind) {
  std::shared_ptr<ScopedFile> file = settings.GetScopedCacheFile(model, kind);
  if (file == nullptr && (model == CacheModel::kStaticAudioEncoder ||
                          model == CacheModel::kStreamingAudioEncoder)) {
    return settings.GetScopedCacheFile(CacheModel::kAudioEncoder, kind);
  }
  return file;
}

// Returns the cache file the host supplies for `suffix`. If the model has no
// file of its own but the main model has a scoped file or a provider is set,
// returns an error, so the model neither shares the main model's file nor
// bypasses the provider. Otherwise returns std::nullopt, so the caller uses
// cache paths, which are unique per suffix.
std::optional<absl::StatusOr<std::shared_ptr<ScopedFile>>> GetHostCacheFile(
    const ExecutorSettingsBase& settings, CacheFileKind kind,
    absl::string_view suffix, bool cache_disabled,
    const ExecutorSettingsBase::CacheFileProvider& provider) {
  const std::optional<CacheModel> model = GetCacheModel(suffix, kind);
  std::shared_ptr<ScopedFile> scoped_file =
      model ? FindScopedCacheFile(settings, *model, kind) : nullptr;
  // Sub-model scoped files have always been used even when the cache is
  // disabled. Keep that so existing hosts behave the same.
  if (scoped_file != nullptr && *model != CacheModel::kMain) {
    return scoped_file;
  }
  if (cache_disabled) {
    return absl::InvalidArgumentError("Cache is explicitly disabled.");
  }
  if (scoped_file != nullptr) {
    return scoped_file;
  }

  const absl::string_view kind_name = GetCacheFileKindName(kind);
  const bool has_main_scoped_file =
      settings.GetScopedCacheFile(CacheModel::kMain, kind) != nullptr;
  if (!provider && !has_main_scoped_file) {
    return std::nullopt;
  }
  if (!model.has_value()) {
    ABSL_LOG(WARNING) << "Unknown " << kind_name << " cache suffix '" << suffix
                      << "' has no cache file, so it is built without a cache.";
    return absl::NotFoundError(
        absl::StrCat("No cache file for unknown suffix: ", suffix));
  }
  if (provider) {
    absl::StatusOr<std::shared_ptr<ScopedFile>> file =
        provider({kind, *model, suffix});
    if (file.ok() && *file == nullptr) {
      file = absl::InternalError("CacheFileProvider returned a null file.");
    }
    if (!file.ok()) {
      ABSL_LOG(WARNING) << "No " << kind_name << " cache file for model '"
                        << ExecutorSettingsBase::GetCacheModelName(*model)
                        << "' (" << file.status()
                        << "), so it is built without a cache.";
    }
    return file;
  }
  // Only the main model has a scoped file. A file can't be namespaced by the
  // suffix like a path can, so the sub-model must not share it.
  ABSL_LOG(WARNING) << "No scoped " << kind_name << " cache file for model '"
                    << ExecutorSettingsBase::GetCacheModelName(*model)
                    << "', so it is built without a cache. Set one with "
                       "SetScopedCacheFile() or SetCacheFileProvider().";
  return absl::NotFoundError(
      absl::StrCat("No scoped ", kind_name, " cache file for model: ",
                   ExecutorSettingsBase::GetCacheModelName(*model)));
}

}  // namespace

Backend RegisterCustomBackend(absl::string_view backend_name) {
  auto existing = GetBackendFromString(backend_name);
  if (existing.ok()) {
    ABSL_LOG(INFO) << "Backend '" << backend_name << "' is already registered.";
    return *existing;
  }
  auto& table = GetCustomBackendNameTable();
  absl::MutexLock lock(table.mu);
  const std::string lower_name = absl::AsciiStrToLower(backend_name);
  auto it = table.name_to_backend.find(lower_name);
  if (it != table.name_to_backend.end()) {
    ABSL_LOG(INFO) << "Custom backend '" << backend_name
                   << "' is already registered.";
    return it->second;
  }
  const Backend backend = static_cast<Backend>(table.next_id++);
  table.name_to_backend[lower_name] = backend;
  table.backend_to_name[backend] = absl::AsciiStrToUpper(backend_name);
  return backend;
}

bool IsCustomBackend(Backend backend) {
  auto& table = GetCustomBackendNameTable();
  absl::MutexLock lock(table.mu);
  return table.backend_to_name.contains(backend);
}

std::string GetBackendString(Backend backend) {
  switch (backend) {
    case Backend::GPU_ARTISAN:
      return "GPU_ARTISAN";
    case Backend::GPU:
      return "GPU";
    case Backend::CPU:
      return "CPU";
    case Backend::GOOGLE_TENSOR_ARTISAN:
      return "GOOGLE_TENSOR_ARTISAN";
    case Backend::NPU:
      return "NPU";
    default: {
      auto& table = GetCustomBackendNameTable();
      absl::MutexLock lock(table.mu);
      auto it = table.backend_to_name.find(backend);
      if (it != table.backend_to_name.end()) {
        return it->second;
      }
      return "UNSPECIFIED";
    }
  }
}

std::ostream& operator<<(std::ostream& os, const Backend& backend) {
  return os << GetBackendString(backend);
}

bool IsCpuBackend(Backend backend) { return backend == Backend::CPU; }

Backend GetDefaultBackend() {
#if defined(__EMSCRIPTEN__)
  // WebGPU is the expected path on Web; the Wasm CPU path is much slower.
  return Backend::GPU;
#else
  // CPU runs every model on every native device.
  return Backend::CPU;
#endif  // defined(__EMSCRIPTEN__)
}

bool LoadsSingleVisionSignatureByDefault(Backend vision_encoder_backend) {
#if defined(__EMSCRIPTEN__)
  // Each extra signature takes hundreds of MB to GBs of heap on GPU, and
  // loading all of them can overflow the 4GB wasm32 address space.
  return true;
#else
  return vision_encoder_backend == Backend::NPU;
#endif  // defined(__EMSCRIPTEN__)
}

::litert::HwAccelerators GetHwAcceleratorForBackend(Backend backend) {
  switch (backend) {
    case Backend::GPU:
      return ::litert::HwAccelerators::kGpu;
    case Backend::CPU:
      return ::litert::HwAccelerators::kCpu;

    default:
      return ::litert::HwAccelerators::kNone;
  }
}

absl::StatusOr<Backend> GetBackendFromString(absl::string_view backend_str) {
  if (absl::EqualsIgnoreCase(backend_str, "cpu")) {
    return Backend::CPU;
  } else if (absl::EqualsIgnoreCase(backend_str, "gpu")) {
    return Backend::GPU;
  } else if (absl::EqualsIgnoreCase(backend_str, "npu")) {
    return Backend::NPU;
  } else if (absl::EqualsIgnoreCase(backend_str, "gpu_artisan")) {
    return Backend::GPU_ARTISAN;
  } else if (absl::EqualsIgnoreCase(backend_str, "google_tensor_artisan")) {
    return Backend::GOOGLE_TENSOR_ARTISAN;
  } else {
    {
      auto& table = GetCustomBackendNameTable();
      absl::MutexLock lock(table.mu);
      auto it = table.name_to_backend.find(absl::AsciiStrToLower(backend_str));
      if (it != table.name_to_backend.end()) {
        return it->second;
      }
    }
    return absl::InvalidArgumentError(
      absl::StrCat("Unsupported backend: ", backend_str,
                   ". Supported backends are: [CPU, GPU, NPU, GPU_ARTISAN, "
                   "GOOGLE_TENSOR_ARTISAN]"));
  }
}

std::ostream& operator<<(std::ostream& os,
                         const ActivationDataType& activation) {
  switch (activation) {
    case ActivationDataType::FLOAT32:
      return os << "FLOAT32";
    case ActivationDataType::FLOAT16:
      return os << "FLOAT16";
    case ActivationDataType::INT16:
      return os << "INT16";
    case ActivationDataType::INT8:
      return os << "INT8";
    default:
      return os << "UNKNOWN";
  }
}

absl::StatusOr<ActivationDataType> GetActivationDataTypeFromString(
    const std::string& activation_data_type) {
  if (absl::EqualsIgnoreCase(activation_data_type, "float32") ||
      absl::EqualsIgnoreCase(activation_data_type, "fp32") ||
      absl::EqualsIgnoreCase(activation_data_type, "fp32_fp16")) {
    return ActivationDataType::FLOAT32;
  } else if (absl::EqualsIgnoreCase(activation_data_type, "float16") ||
             absl::EqualsIgnoreCase(activation_data_type, "fp16")) {
    return ActivationDataType::FLOAT16;
  } else if (absl::EqualsIgnoreCase(activation_data_type, "int16")) {
    return ActivationDataType::INT16;
  } else if (absl::EqualsIgnoreCase(activation_data_type, "int8")) {
    return ActivationDataType::INT8;
  } else {
    return absl::InvalidArgumentError(
        absl::StrCat("Unsupported activation data type: ", activation_data_type,
                     ". Supported activation data types are: [FLOAT32, "
                     "FLOAT16, INT16, INT8]"));
  }
}

absl::Status ExecutorSettingsBase::ApplyActivationPreference(
    const std::string& preference) {
  if (GetActivationDataType().has_value()) return absl::OkStatus();
  if (absl::EqualsIgnoreCase(preference, "fp16_fp32_accum")) {
    SetActivationDataType(ActivationDataType::FLOAT32);
    fp16_fp32_accum_ = !IsMixedPrecisionEnabled();
  } else {
    ABSL_ASSIGN_OR_RETURN(auto type,
                          GetActivationDataTypeFromString(preference));
    SetActivationDataType(type);
    if (absl::EqualsIgnoreCase(preference, "fp32_fp16")) {
      SetEnableMixedPrecision(true);
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::optional<bool>> GetUseIrModelFromString(
    absl::string_view use_ir_model) {
  if (absl::EqualsIgnoreCase(use_ir_model, "enabled")) {
    return true;
  } else if (absl::EqualsIgnoreCase(use_ir_model, "disabled")) {
    return false;
  } else if (absl::EqualsIgnoreCase(use_ir_model, "default")) {
    return std::nullopt;
  } else {
    return absl::InvalidArgumentError(
        absl::StrCat("Unsupported gpu_use_ir_model value: ", use_ir_model,
                     ". Supported values are: [enabled, disabled, default]"));
  }
}

#if defined(LITERT_LM_APPLE_COREAI_ENABLED)
std::ostream& operator<<(std::ostream& os,
                         const AppleCoreAiComputeUnit& compute_unit) {
  switch (compute_unit) {
    case AppleCoreAiComputeUnit::AUTO:
      return os << "AUTO";
    case AppleCoreAiComputeUnit::CPU:
      return os << "CPU";
    case AppleCoreAiComputeUnit::GPU:
      return os << "GPU";
    case AppleCoreAiComputeUnit::NEURAL_ENGINE:
      return os << "NEURAL_ENGINE";
    default:
      return os << "UNKNOWN";
  }
}

absl::StatusOr<AppleCoreAiComputeUnit> GetAppleCoreAiComputeUnitFromString(
    absl::string_view compute_unit) {
  if (absl::EqualsIgnoreCase(compute_unit, "auto")) {
    return AppleCoreAiComputeUnit::AUTO;
  } else if (absl::EqualsIgnoreCase(compute_unit, "cpu")) {
    return AppleCoreAiComputeUnit::CPU;
  } else if (absl::EqualsIgnoreCase(compute_unit, "gpu")) {
    return AppleCoreAiComputeUnit::GPU;
  } else if (absl::EqualsIgnoreCase(compute_unit, "neural_engine")) {
    return AppleCoreAiComputeUnit::NEURAL_ENGINE;
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unsupported Apple CoreAI compute unit: ", compute_unit,
                   ". Supported compute units are: [auto, cpu, gpu, "
                   "neural_engine]"));
}
#endif  // defined(LITERT_LM_APPLE_COREAI_ENABLED)

std::ostream& operator<<(std::ostream& os,
                         const FakeWeightsMode& fake_weights_mode) {
  switch (fake_weights_mode) {
    case FakeWeightsMode::FAKE_WEIGHTS_NONE:
      return os << "FAKE_WEIGHTS_NONE";
    case FakeWeightsMode::FAKE_WEIGHTS_8BITS_ALL_LAYERS:
      return os << "FAKE_WEIGHTS_8BITS_ALL_LAYERS";
    case FakeWeightsMode::FAKE_WEIGHTS_ATTN_8_FFN_4_EMB_4:
      return os << "FAKE_WEIGHTS_ATTN_8_FFN_4_EMB_4";
    default:
      return os << "FAKE_WEIGHTS_NONE";
  }
}

std::ostream& operator<<(std::ostream& os, const FileFormat& file_format) {
  switch (file_format) {
    case FileFormat::TFLITE:
      return os << "TFLITE";
    case FileFormat::TASK:
      return os << "TASK";
    case FileFormat::LITERT_LM:
      return os << "LITERT_LM";
  }
}

std::ostream& operator<<(std::ostream& os, const NpuPerformanceMode& mode) {
  switch (mode) {
    case NpuPerformanceMode::kVendorDefault:
      return os << "VENDOR_DEFAULT";
    case NpuPerformanceMode::kExtremePowerSaver:
      return os << "EXTREME_POWER_SAVER";
    case NpuPerformanceMode::kPowerSaver:
      return os << "POWER_SAVER";
    case NpuPerformanceMode::kBalanced:
      return os << "BALANCED";
    case NpuPerformanceMode::kHighPerformance:
      return os << "HIGH_PERFORMANCE";
    case NpuPerformanceMode::kSustainedHighPerformance:
      return os << "SUSTAINED_HIGH_PERFORMANCE";
    case NpuPerformanceMode::kBurst:
      return os << "BURST";
  }
  return os << "UNKNOWN";
}

std::ostream& operator<<(std::ostream& os,
                         const NpuPerformanceControl& control) {
  switch (control) {
    case NpuPerformanceControl::kWhileLoaded:
      return os << "WHILE_LOADED";
    case NpuPerformanceControl::kPerInference:
      return os << "PER_INFERENCE";
  }
  return os << "UNKNOWN";
}

std::ostream& operator<<(std::ostream& os, const MediatekSdkVersion& version) {
  switch (version) {
    case MediatekSdkVersion::kDefault:
      return os << "DEFAULT";
    case MediatekSdkVersion::kVersion7:
      return os << "VERSION_7";
    case MediatekSdkVersion::kVersion8:
      return os << "VERSION_8";
    case MediatekSdkVersion::kVersion9:
      return os << "VERSION_9";
  }
  return os << "UNKNOWN";
}

std::ostream& operator<<(std::ostream& os,
                         const MediatekNpuOptions& mediatek_options) {
  return os << "MediatekNpuOptions{sdk_version: "
            << mediatek_options.sdk_version << "}";
}

std::ostream& operator<<(std::ostream& os,
                         const QualcommNpuOptions& qualcomm_options) {
  return os << "QualcommNpuOptions{htp_context_init_acceleration: "
            << (qualcomm_options.htp_context_init_acceleration ? "true"
                                                               : "false")
            << "}";
}

std::ostream& operator<<(std::ostream& os, const NpuOptions& npu_options) {
  return os << "NpuOptions{performance_mode: " << npu_options.performance_mode
            << ", performance_control: " << npu_options.performance_control
            << ", mediatek_options: " << npu_options.mediatek_options
            << ", qualcomm_options: " << npu_options.qualcomm_options
            << "}";
}

// static
absl::StatusOr<ModelAssets> ModelAssets::Create(absl::string_view model_path) {
  return ModelAssets(model_path);
}

// static
absl::StatusOr<ModelAssets> ModelAssets::Create(
    std::shared_ptr<litert::lm::ScopedFile> model_file) {
  return ModelAssets(std::move(model_file), /*model_path=*/"");
}

// static
absl::StatusOr<ModelAssets> ModelAssets::Create(
    std::shared_ptr<litert::lm::MemoryMappedFile> model_file) {
  return ModelAssets(std::move(model_file));
}

// static
absl::StatusOr<ModelAssets> ModelAssets::Create(
    std::shared_ptr<litert::lm::DataStream> data_stream) {
  return ModelAssets(std::move(data_stream));
}

// static
absl::StatusOr<ModelAssets> ModelAssets::Create(
    std::shared_ptr<litert::lm::ScopedFile> model_file,
    absl::string_view model_path) {
  return ModelAssets(std::move(model_file), model_path);
}

// static
absl::StatusOr<ModelAssets> ModelAssets::Create(
    std::shared_ptr<litert::lm::MemoryMappedFile> model_file,
    absl::string_view model_path) {
  return ModelAssets(std::move(model_file), model_path);
}

ModelAssets::ModelAssets(std::shared_ptr<litert::lm::ScopedFile> model_file,
                         absl::string_view model_path)
    : path_(model_path), scoped_file_(std::move(model_file)) {}

ModelAssets::ModelAssets(absl::string_view model_path)
    : path_(std::string(model_path)) {}

ModelAssets::ModelAssets(
    std::shared_ptr<litert::lm::MemoryMappedFile> model_file)
    : memory_mapped_file_(std::move(model_file)) {}

ModelAssets::ModelAssets(
    std::shared_ptr<litert::lm::MemoryMappedFile> model_file,
    absl::string_view model_path)
    : path_(model_path), memory_mapped_file_(std::move(model_file)) {}

ModelAssets::ModelAssets(std::shared_ptr<litert::lm::DataStream> data_stream)
    : data_stream_(std::move(data_stream)) {}

bool ModelAssets::IsDirectory() const {
  if (HasMemoryMappedFile() || HasScopedFile() || HasDataStream() ||
      path_.empty()) {
    return false;
  }
  std::error_code ec;
  return std::filesystem::is_directory(std::filesystem::path(path_), ec);
}

absl::StatusOr<absl::string_view> ModelAssets::GetPath() const {
  if (!path_.empty()) {
    return path_;
  }
  return absl::InvalidArgumentError("Assets were not created with a path.");
}

absl::StatusOr<std::shared_ptr<ScopedFile>> ModelAssets::GetScopedFile() const {
  if (!HasScopedFile()) {
    return absl::InvalidArgumentError(
        "Assets were not created with a scoped file.");
  }
  return scoped_file_;
}

absl::StatusOr<std::shared_ptr<MemoryMappedFile>>
ModelAssets::GetMemoryMappedFile() const {
  if (!HasMemoryMappedFile()) {
    return absl::InvalidArgumentError(
        "Assets were not created with a memory mapped file.");
  }
  return memory_mapped_file_;
}

absl::StatusOr<std::shared_ptr<DataStream>> ModelAssets::GetDataStream() const {
  if (!HasDataStream()) {
    return absl::InvalidArgumentError(
        "Assets were not created with a data stream.");
  }
  return data_stream_;
}

absl::StatusOr<std::shared_ptr<ScopedFile>> ModelAssets::GetOrCreateScopedFile()
    const {
  if (HasScopedFile()) {
    return scoped_file_;
  }
  if (!path_.empty()) {
    ABSL_ASSIGN_OR_RETURN(auto scoped_file, ScopedFile::Open(path_));
    return std::make_shared<ScopedFile>(std::move(scoped_file));
  }
  if (HasMemoryMappedFile()) {
    return absl::InvalidArgumentError(
        "Cannot create ScopedFile from MemoryMappedFile.");
  }

  return absl::InvalidArgumentError("Assets do not have a valid file source.");
}

std::ostream& operator<<(std::ostream& os, const ModelAssets& model_assets) {
  if (model_assets.HasScopedFile()) {
    os << "model_file file descriptor ID: "
       << model_assets.GetScopedFile().value()->file() << "\n";
  } else if (model_assets.HasMemoryMappedFile()) {
    os << "model_file memory mapped file: "
       << model_assets.GetMemoryMappedFile().value()->data() << "\n";
  } else if (model_assets.HasDataStream()) {
    os << "model_file is loading from a data stream\n";
  } else {
    const auto& model_path = model_assets.GetPath();
    if (model_path.ok()) {
      os << "model_path: " << model_path.value() << "\n";
    } else {
      os << "model_path is empty \n";
    }
  }
  os << "fake_weights_mode: " << model_assets.fake_weights_mode() << "\n";
  return os;
}

absl::StatusOr<ExecutorSettingsBase::CacheSuffix>
ExecutorSettingsBase::GetCacheSuffix(Backend backend,
                                     absl::string_view model_path,
                                     absl::string_view module_name) {
  if (backend != Backend::CPU && backend != Backend::GPU) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Unsupported backend for cache naming: ", GetBackendString(backend)));
  }

  static const auto* kValidModuleNames =
      new absl::flat_hash_set<absl::string_view>{"",
                                                 "vision_encoder",
                                                 "vision_adapter",
                                                 "streaming_audio_encoder",
                                                 "audio_adapter",
                                                 "static_audio_encoder"};
  if (!kValidModuleNames->contains(module_name)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid module name for cache naming: ", module_name));
  }

  CacheSuffix naming;
  std::string module_part =
      module_name.empty() ? "" : absl::StrCat(".", module_name);

  if (backend == Backend::CPU) {
    naming.weight_suffix = absl::StrCat(module_part, kXnnpackCacheSuffix);
  } else if (backend == Backend::GPU) {
    naming.program_suffix =
        module_name.empty()
            ? kMlDriftCacheSuffix
            : absl::StrCat(".mldrift_program_cache.", module_name, ".bin");
    const absl::string_view clean_basename =
        Basename(StripTrailingPathSeparators(model_path));
    naming.gpu_weight_cache_suffix =
        module_name.empty() ? std::string(clean_basename)
                            : absl::StrCat(clean_basename, module_part);
  }
  return naming;
}

std::shared_ptr<ScopedFile> ExecutorSettingsBase::GetScopedCacheFile(
    CacheModel model, CacheFileKind kind) const {
  const auto& files = kind == CacheFileKind::kWeight
                          ? scoped_weight_cache_files_
                          : scoped_program_cache_files_;
  auto it = files.find(model);
  return it == files.end() ? nullptr : it->second;
}

void ExecutorSettingsBase::SetScopedCacheFile(
    CacheModel model, CacheFileKind kind,
    std::shared_ptr<ScopedFile> cache_file) {
  auto& files = kind == CacheFileKind::kWeight ? scoped_weight_cache_files_
                                               : scoped_program_cache_files_;
  if (cache_file == nullptr) {
    files.erase(model);
  } else {
    files[model] = std::move(cache_file);
  }
}

absl::StatusOr<
    std::variant<std::string, std::shared_ptr<litert::lm::ScopedFile>>>
ExecutorSettingsBase::GetWeightCacheFile(absl::string_view suffix,
                                         bool check_and_clean) const {
  // Prefer a cache file supplied by the host.
  if (auto host_file =
          GetHostCacheFile(*this, CacheFileKind::kWeight, suffix,
                           GetCacheDir() == ":nocache" || disable_weight_cache_,
                           cache_file_provider_)) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<ScopedFile> file,
                          *std::move(host_file));
    return file;
  }

  const absl::string_view model_path =
      StripTrailingPathSeparators(GetModelAssets().GetPath().value_or(""));
  if (model_path.empty()) {
    // No model path to suffix and rest of the processing can be skipped.
    return absl::InvalidArgumentError(
        "Weight cache path cannot be computed with an empty model path.");
  }

  const bool is_directory = GetModelAssets().IsDirectory();
  // Get unique identifier based on the model file or directory metadata.
  std::string metadata_id = "";
  if (auto id_or = is_directory ? GetDirectoryCacheIdentifier(model_path)
                                : GetFileCacheIdentifier(model_path);
      id_or.ok()) {
    metadata_id = absl::StrCat("_", *id_or);
  } else {
    ABSL_LOG(WARNING) << (is_directory ? "GetDirectoryCacheIdentifier"
                                       : "GetFileCacheIdentifier")
                      << " failed for " << model_path << ": " << id_or.status();
  }

  const absl::string_view model_basename = Basename(model_path);
  if (model_basename.empty() || model_basename == "." ||
      model_basename == "..") {
    return absl::InvalidArgumentError(absl::StrCat(
        "Weight cache path cannot be computed for model path: ", model_path));
  }

  std::string cache_path;
  if (GetCacheDir().empty()) {
    cache_path = absl::StrCat(model_path, metadata_id, suffix);
  } else {
    if (is_directory) {
      std::error_code eq_ec;
      if (std::filesystem::equivalent(
              std::filesystem::path(std::string(model_path)),
              std::filesystem::path(GetCacheDir()), eq_ec) &&
          !eq_ec) {
        return absl::InvalidArgumentError(
            "cache_dir must not point to the model directory itself.");
      }
    }
    ABSL_ASSIGN_OR_RETURN(
        cache_path, JoinPath(GetCacheDir(), absl::StrCat(model_basename,
                                                         metadata_id, suffix)));
  }

  // Try to delete stale caches if the current cache file doesn't exist.
  if (check_and_clean) {
    if (!FileExists(cache_path)) {
      std::string dir_to_clean = GetCacheDir().empty()
                                     ? std::string(Dirname(model_path))
                                     : GetCacheDir();
      // Require the `_dir_` delimiter for directory caches so extensionless
      // directory names (e.g. `qwen3`) never delete sibling models sharing a
      // prefix (e.g. `qwen3-4b_dir_...` or `qwen3_32b_dir_...`).
      const std::string stale_prefix =
          is_directory ? absl::StrCat(model_basename, "_dir_")
                       : std::string(model_basename);
      auto num_deleted_or =
          DeleteStaleCaches(dir_to_clean, stale_prefix, suffix);
      if (!num_deleted_or.ok()) {
        ABSL_LOG(WARNING) << "Failed to clean stale caches: "
                          << num_deleted_or.status();
      } else {
        ABSL_VLOG(1) << "Deleted " << *num_deleted_or << " stale cache files.";
      }
    }
  }

  return cache_path;
}

absl::StatusOr<
    std::variant<std::string, std::shared_ptr<litert::lm::ScopedFile>>>
ExecutorSettingsBase::GetProgramCacheFile(absl::string_view suffix,
                                          bool check_and_clean) const {
  // Prefer a cache file supplied by the host.
  if (auto host_file = GetHostCacheFile(
          *this, CacheFileKind::kProgram, suffix,
          GetCacheDir() == ":nocache" || disable_program_cache_,
          cache_file_provider_)) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<ScopedFile> file,
                          *std::move(host_file));
    return file;
  }

  const absl::string_view model_path =
      StripTrailingPathSeparators(GetModelAssets().GetPath().value_or(""));
  if (model_path.empty()) {
    // No model path to suffix and rest of the processing can be skipped.
    return absl::InvalidArgumentError(
        "Program cache path cannot be computed with an empty model path.");
  }

  const bool is_directory = GetModelAssets().IsDirectory();
  // Get unique identifier based on the model file or directory metadata.
  std::string metadata_id = "";
  if (auto id_or = is_directory ? GetDirectoryCacheIdentifier(model_path)
                                : GetFileCacheIdentifier(model_path);
      id_or.ok()) {
    metadata_id = absl::StrCat("_", *id_or);
  } else {
    ABSL_LOG(WARNING) << (is_directory ? "GetDirectoryCacheIdentifier"
                                       : "GetFileCacheIdentifier")
                      << " failed for " << model_path << ": " << id_or.status();
  }

  const absl::string_view model_basename = Basename(model_path);
  if (model_basename.empty() || model_basename == "." ||
      model_basename == "..") {
    return absl::InvalidArgumentError(absl::StrCat(
        "Program cache path cannot be computed for model path: ", model_path));
  }

  std::string cache_path;
  if (GetCacheDir().empty()) {
    cache_path = absl::StrCat(model_path, metadata_id, suffix);
  } else {
    if (is_directory) {
      std::error_code eq_ec;
      if (std::filesystem::equivalent(
              std::filesystem::path(std::string(model_path)),
              std::filesystem::path(GetCacheDir()), eq_ec) &&
          !eq_ec) {
        return absl::InvalidArgumentError(
            "cache_dir must not point to the model directory itself.");
      }
    }
    ABSL_ASSIGN_OR_RETURN(
        cache_path, JoinPath(GetCacheDir(), absl::StrCat(model_basename,
                                                         metadata_id, suffix)));
  }

  // Try to delete stale caches if the current cache file doesn't exist.
  if (check_and_clean) {
    if (!FileExists(cache_path)) {
      ABSL_VLOG(1) << "File does not exist: " << cache_path
                   << " Cleaning stale caches.";
      std::string dir_to_clean = GetCacheDir().empty()
                                     ? std::string(Dirname(model_path))
                                     : GetCacheDir();
      const std::string stale_prefix =
          is_directory ? absl::StrCat(model_basename, "_dir_")
                       : std::string(model_basename);
      auto num_deleted_or =
          DeleteStaleCaches(dir_to_clean, stale_prefix, suffix);
      if (!num_deleted_or.ok()) {
        ABSL_LOG(WARNING) << "Failed to clean stale caches: "
                          << num_deleted_or.status();
      } else {
        ABSL_VLOG(1) << "Deleted " << *num_deleted_or << " stale cache files.";
      }
    }
  }

  return cache_path;
}

}  // namespace litert::lm
