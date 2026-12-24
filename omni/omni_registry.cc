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

#include "omni/omni_registry.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT
#include <fstream>
#include <memory>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/options/litert_gpu_options.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_cpu_options.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "omni/base/model_cache.h"
#include "omni/base/model_utils.h"
#include "omni/base/nvidia_npu.h"
#include "omni/omni_engine.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/model_resources_litert_lm.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "runtime/proto/text2speech_metadata.pb.h"
#include "runtime/util/file_util.h"
#include "runtime/util/litert_lm_loader.h"
#include "runtime/util/nvidia_cache_env.h"
#include "runtime/util/scoped_file.h"
#include "tflite/delegates/xnnpack/xnnpack_delegate.h"  // from @litert

namespace litert::omni {
namespace {

constexpr int kDefaultCpuThreads = 4;

bool FileExists(absl::string_view path) {
  if (path.empty()) {
    return false;
  }
  std::ifstream f(std::string(path).c_str());
  return f.good();
}

bool IsKnownModelFileExtension(absl::string_view ext) {
  return absl::EqualsIgnoreCase(ext, ".litertlm") ||
         absl::EqualsIgnoreCase(ext, ".tflite") ||
         absl::EqualsIgnoreCase(ext, ".task") ||
         absl::EqualsIgnoreCase(ext, ".bin");
}

std::string NormalizeForMatching(absl::string_view str) {
  std::string result;
  result.reserve(str.size());
  for (char c : str) {
    if (c != '-' && c != '_') {
      result.push_back(absl::ascii_tolower(c));
    }
  }
  return result;
}

absl::StatusOr<std::shared_ptr<lm::ModelResources>> OpenLitertLmResources(
    absl::string_view model_path) {
  if (model_path.empty()) {
    return absl::InvalidArgumentError("model_path must not be empty.");
  }
  const std::string resolved_path = ResolveLitertLmPath(model_path);
  if (resolved_path.empty() || !FileExists(resolved_path)) {
    return absl::NotFoundError(
        absl::StrCat("No .litertlm file found at: ", model_path));
  }
  ABSL_ASSIGN_OR_RETURN(auto scoped_file, lm::ScopedFile::Open(resolved_path));
  ABSL_ASSIGN_OR_RETURN(auto loader,
                        lm::LitertLmLoader::Create(std::move(scoped_file)));
  ABSL_ASSIGN_OR_RETURN(auto resources,
                        lm::ModelResourcesLitertLm::Create(std::move(loader)));
  return std::shared_ptr<lm::ModelResources>(std::move(resources));
}

// Resolves a user-scoped, private cache directory for NVIDIA compiler and
// runtime caches when neither `model_path` nor `cache_dir` was explicitly
// specified (avoiding the shared `/tmp/omni_models` default on multi-user
// POSIX systems).
std::string ResolveDefaultUserNvidiaCacheDir() {
#if !defined(_WIN32)
  std::filesystem::path base;
  {
    // Hold `NvidiaEnvMutex()` across both `GetNvidiaEnvValueLocked` and
    // `std::filesystem::temp_directory_path` (which reads `TMPDIR` via
    // `std::getenv` on POSIX) so concurrent `setenv`/`unsetenv` cannot race.
    absl::MutexLock lock(lm::NvidiaEnvMutex());
    if (const auto xdg = lm::GetNvidiaEnvValueLocked("XDG_CACHE_HOME");
        xdg.has_value() && !xdg->empty()) {
      base = std::filesystem::path(*xdg) / "litert_omni";
    } else if (const auto home = lm::GetNvidiaEnvValueLocked("HOME");
               home.has_value() && !home->empty()) {
      base = std::filesystem::path(*home) / ".cache" / "litert_omni";
    } else {
      std::error_code ec;
      std::filesystem::path tmp = std::filesystem::temp_directory_path(ec);
      if (ec || tmp.empty()) {
        tmp = "/tmp";
      }
      base =
          tmp / absl::StrCat("litert_omni_", static_cast<uint64_t>(geteuid()));
    }
  }
  const absl::StatusOr<std::filesystem::path> safe_base =
      lm::EnsureSafeNvidiaCacheDir(base);
  if (safe_base.ok() && lm::IsDirectoryWritable(safe_base->string())) {
    return safe_base->string();
  }
#endif
  return "";
}

// Returns true if `dir` is a safe, private directory for placing implicit
// NVIDIA caches alongside a model without risking cache poisoning on shared
// POSIX directories (such as `/tmp` or foreign/group-writable directories).
bool IsPrivateImplicitNvidiaCacheDir(absl::string_view dir) {
  if (dir.empty()) {
    return false;
  }
#if defined(_WIN32)
  return true;
#else
  std::string normalized(dir);
  while (normalized.size() > 1 && normalized.back() == '/') {
    normalized.pop_back();
  }
  struct stat st {};
  if (lstat(normalized.c_str(), &st) != 0) {
    return false;
  }
  return !S_ISLNK(st.st_mode) && S_ISDIR(st.st_mode) &&
         st.st_uid == geteuid() && (st.st_mode & (S_IWGRP | S_IWOTH)) == 0;
#endif
}

// Prepares validated NVIDIA cache subdirectories under `base_cache_dir`:
// `<base_cache_dir>/nvidia/litert` for LiteRT's `CompilationCache` and
// `<base_cache_dir>/nvidia/{aot,runtime,cuda}` for NVIDIA's compiler, dispatch,
// and CUDA JIT caches. Returns the validated `kCompilerCacheDir` path, or an
// empty string when caching is disabled or unsupported on this platform.
absl::StatusOr<std::string> PrepareNvidiaCacheDirs(
    absl::string_view base_cache_dir) {
  if (base_cache_dir.empty() ||
      !lm::IsNvidiaCachePathSupported(base_cache_dir)) {
    if (!base_cache_dir.empty()) {
      ABSL_LOG(INFO) << "NVIDIA's backend keeps no engine cache: on Windows it "
                        "requires an ASCII-only cache directory, which '"
                     << base_cache_dir << "' is not.";
    }
    ABSL_RETURN_IF_ERROR(SetNvidiaCacheEnvIfUnset(""));
    return std::string();
  }
  const std::filesystem::path litert_cache_dir =
      std::filesystem::path(std::string(base_cache_dir)) / "nvidia" / "litert";
  // Validate the LiteRT compilation cache subdirectory first so validation
  // failures leave managed NVIDIA env vars untouched, and export the
  // validated absolute path.
  ABSL_ASSIGN_OR_RETURN(const std::filesystem::path safe_litert_cache_dir,
                        lm::EnsureSafeNvidiaCacheDir(litert_cache_dir));
  if (!lm::IsNvidiaCachePathSupported(safe_litert_cache_dir.string())) {
    ABSL_LOG(INFO) << "NVIDIA's backend keeps no engine cache: on Windows it "
                      "requires an ASCII-only cache directory, which '"
                   << safe_litert_cache_dir.string() << "' is not.";
    ABSL_RETURN_IF_ERROR(SetNvidiaCacheEnvIfUnset(""));
    return std::string();
  }
  ABSL_RETURN_IF_ERROR(SetNvidiaCacheEnvIfUnset(base_cache_dir));
  return safe_litert_cache_dir.string();
}

// Resolves the writable compiler cache directory for NVIDIA NPU engines.
// Unlike `ResolveModelCache`, handles directory-based standalone `.tflite`
// models without requiring `GetFileCacheIdentifier` and avoids defaulting into
// shared `/tmp/omni_models`.
absl::StatusOr<std::string> ResolveNvidiaCompilerCacheDir(
    absl::string_view model_name, const OmniEngine::Settings& raw_settings,
    const OmniEngine::Settings& resolved_settings) {
  if (resolved_settings.cache_dir == kNoCacheDir) {
    return std::string();
  }
  const std::string resolved_litertlm =
      ResolveLitertLmPath(resolved_settings.model_path);
  const absl::string_view cache_model_path =
      resolved_litertlm.empty()
          ? absl::string_view(resolved_settings.model_path)
          : absl::string_view(resolved_litertlm);

  std::error_code ec;
  const bool model_path_is_dir =
      !cache_model_path.empty() &&
      std::filesystem::is_directory(std::string(cache_model_path), ec);

  if (!resolved_settings.cache_dir.empty()) {
    std::string dir = resolved_settings.cache_dir;
    if (!lm::IsNvidiaCachePathSupported(dir)) {
      ABSL_LOG(INFO) << "NVIDIA's backend keeps no engine cache: on Windows it "
                        "requires an ASCII-only cache directory, which '"
                     << dir << "' is not.";
      return std::string();
    }
    if (!std::filesystem::exists(dir, ec)) {
      // Create missing explicit cache directories with mode 0700 on POSIX so
      // subsequent ancestor permission validation succeeds under any umask.
      (void)lm::EnsureSafeNvidiaCacheDir(dir);
    }
    if (!lm::IsDirectoryWritable(dir)) {
      std::filesystem::path model_dir;
      if (model_path_is_dir) {
        model_dir = std::filesystem::path(std::string(cache_model_path));
      } else if (!cache_model_path.empty()) {
        model_dir =
            std::filesystem::path(std::string(cache_model_path)).parent_path();
        if (model_dir.empty()) {
          model_dir = ".";
        }
      }
      std::error_code eq_ec;
      if (!model_dir.empty() &&
          std::filesystem::equivalent(model_dir, dir, eq_ec)) {
        ABSL_LOG(WARNING)
            << "cache_dir " << dir
            << " is not writable; compiled-model caches disabled.";
        return std::string();
      }
      return absl::PermissionDeniedError(absl::StrCat(
          "cache_dir is not a writable directory: ", dir,
          ". Set cache_dir to \":nocache\" to disable compiled-model caches."));
    }
    return dir;
  }

  // Empty `cache_dir`: when caller also omitted `model_path`,
  // `ResolveEngineSettings` defaulted it under shared `/tmp/omni_models`;
  // place NVIDIA compiler caches in a user-scoped 0700 directory instead.
  if (raw_settings.model_path.empty()) {
    return ResolveDefaultUserNvidiaCacheDir();
  }
  std::string implicit_dir;
  if (model_path_is_dir) {
    if (lm::IsDirectoryWritable(cache_model_path)) {
      implicit_dir = std::string(cache_model_path);
    }
  } else {
    ABSL_ASSIGN_OR_RETURN(
        const ModelCacheConfig resolved_cache,
        ResolveModelCache(model_name, cache_model_path, /*cache_dir=*/""));
    implicit_dir = resolved_cache.dir;
  }
  if (implicit_dir.empty()) {
    return std::string();
  }
  if (!lm::IsNvidiaCachePathSupported(implicit_dir)) {
    return std::string();
  }
  if (!IsPrivateImplicitNvidiaCacheDir(implicit_dir)) {
    return ResolveDefaultUserNvidiaCacheDir();
  }
  return implicit_dir;
}

OmniEngine::Settings ResolveEngineSettings(
    absl::string_view model_name, const OmniEngine::Settings& settings) {
  OmniEngine::Settings resolved = settings;
  // `kNoCacheDir` only disables compiled-model caches; model files are still
  // resolved and downloaded under the default directory.
  const std::string effective_cache_dir =
      (resolved.cache_dir.empty() || resolved.cache_dir == kNoCacheDir)
          ? "/tmp/omni_models"
          : resolved.cache_dir;
  if (resolved.model_path.empty()) {
    if (!resolved.model_remote_url.empty()) {
      std::string ext =
          std::filesystem::path(resolved.model_remote_url).extension().string();
      if (ext.empty()) {
        ext = ".tflite";
      }
      resolved.model_path = (std::filesystem::path(effective_cache_dir) /
                             absl::StrCat(model_name, ext))
                                .string();
    } else {
      resolved.model_path = (std::filesystem::path(effective_cache_dir) /
                             absl::StrCat(model_name, ".litertlm"))
                                .string();
    }
  }
  if (resolved.tokenizer_path.empty() &&
      !resolved.tokenizer_remote_url.empty()) {
    resolved.tokenizer_path = (std::filesystem::path(effective_cache_dir) /
                               absl::StrCat(model_name, "_tokenizer.json"))
                                  .string();
  }
  return resolved;
}

template <typename MetadataT>
void Merge(MetadataT& dst, const MetadataT& src) {
  dst.MergeFrom(src);
}

template <>
void Merge<lm::proto::Speech2TextMetadata>(
    lm::proto::Speech2TextMetadata& dst,
    const lm::proto::Speech2TextMetadata& src) {
  if (src.decode_start_token_ids_size() > 0) {
    dst.clear_decode_start_token_ids();
  }
  dst.MergeFrom(src);
}

template <typename MetadataT>
const MessageLite* absl_nullable MergeMetadataProto(
    absl::StatusOr<const MetadataT*> embedded,
    const MessageLite* absl_nullable caller_metadata,
    std::unique_ptr<MessageLite>& merged_metadata) {
  if (!embedded.ok() || *embedded == nullptr) {
    return caller_metadata;
  }
  auto merged = std::make_unique<MetadataT>(**embedded);
  if (caller_metadata != nullptr) {
    Merge(*merged, *static_cast<const MetadataT*>(caller_metadata));
  }
  merged_metadata = std::move(merged);
  return merged_metadata.get();
}

const MessageLite* absl_nullable MergeMetadata(
    lm::ModelResources* absl_nullable lm_resources,
    absl::string_view metadata_proto_type_id,
    const MessageLite* absl_nullable caller_metadata,
    std::unique_ptr<MessageLite>& merged_metadata) {
  if (lm_resources == nullptr) {
    return caller_metadata;
  }
  if (metadata_proto_type_id == "litert.lm.proto.Speech2TextMetadata") {
    return MergeMetadataProto(lm_resources->GetSpeech2TextMetadata(),
                              caller_metadata, merged_metadata);
  }
  if (metadata_proto_type_id == "litert.lm.proto.Text2SpeechMetadata") {
    return MergeMetadataProto(lm_resources->GetText2SpeechMetadata(),
                              caller_metadata, merged_metadata);
  }
  if (metadata_proto_type_id == "litert.lm.proto.Text2ImageMetadata") {
    return MergeMetadataProto(lm_resources->GetText2ImageMetadata(),
                              caller_metadata, merged_metadata);
  }
  if (metadata_proto_type_id == "litert.lm.proto.Any2AnyMetadata") {
    return MergeMetadataProto(lm_resources->GetAny2AnyMetadata(),
                              caller_metadata, merged_metadata);
  }
  return caller_metadata;
}

// Note: every registered session factory compiles at most one `CompiledModel`
// from `options`, so a single per-model cache key is sufficient. A factory that
// compiles several models from the same `options` must use distinct keys.
absl::Status ConfigureLiteRtOptions(absl::string_view model_name,
                                    const OmniEngine::Settings& settings,
                                    ::litert::Options& options) {
  uint32_t accelerators = static_cast<uint32_t>(::litert::HwAccelerators::kCpu);
  ABSL_ASSIGN_OR_RETURN(
      const ModelCacheConfig cache,
      ResolveModelCache(model_name, settings.model_path, settings.cache_dir));
  LITERT_ASSIGN_OR_RETURN(auto& cpu_options,
                          options.GetOptions<::litert::CpuOptions>());
  const int num_threads =
      settings.num_threads > 0 ? settings.num_threads : kDefaultCpuThreads;
  LITERT_RETURN_IF_ERROR(cpu_options.SetNumThreads(num_threads));
  auto set_flags = cpu_options.GetXNNPackFlags();
  // Fall back to the delegate defaults (QS8|QU8, ...) when flags were never
  // set.
  uint32_t xnn_flags = (set_flags.HasValue() && *set_flags != 0)
                           ? *set_flags
                           : TfLiteXNNPackDelegateOptionsDefault().flags;
  xnn_flags |= TFLITE_XNNPACK_DELEGATE_FLAG_DYNAMIC_FULLY_CONNECTED |
               TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_LATEST_OPERATORS;
  LITERT_RETURN_IF_ERROR(cpu_options.SetXNNPackFlags(xnn_flags));
  ABSL_RETURN_IF_ERROR(ConfigureCpuModelCache(model_name, cache, cpu_options));
  if (settings.backend == OmniEngine::Settings::Backend::kGpu) {
    accelerators |= static_cast<uint32_t>(::litert::HwAccelerators::kGpu);
    LITERT_ASSIGN_OR_RETURN(auto& gpu_options,
                            options.GetOptions<::litert::GpuOptions>());
    LITERT_RETURN_IF_ERROR(gpu_options.SetPrecision(
        EffectiveGpuPrecision(settings).value_or(
            ::litert::GpuOptions::Precision::kFp16)));
    gpu_options.EnableInfiniteFloatCapping(true);
    gpu_options.EnableConstantTensorSharing(true);
    gpu_options.EnableAllowSrcQuantizedFcConvOps(true);
#if defined(__ANDROID__)
    gpu_options.SetPreferTextureWeights(true);
#endif  // defined(__ANDROID__)
    gpu_options.SetHintFullyDelegatedToSingleDelegate(true);
    LrtSetGpuOptionsUseIrModel(gpu_options.Get(), false);
    ABSL_RETURN_IF_ERROR(
        ConfigureGpuModelCache(model_name, cache, gpu_options));
  } else if (settings.backend == OmniEngine::Settings::Backend::kNpu) {
    accelerators |= static_cast<uint32_t>(HwAccelerators::kNpu);
#if !defined(LITERT_DISABLE_NPU)
    ABSL_RETURN_IF_ERROR(lm::SetNpuOptions(lm::NpuOptions{}, options));
#endif  // !defined(LITERT_DISABLE_NPU)
  }
  LITERT_RETURN_IF_ERROR(options.SetHardwareAccelerators(
      static_cast<HwAccelerators>(accelerators)));
  return absl::OkStatus();
}

}  // namespace

OmniRegistry& OmniRegistry::Get() {
  static absl::NoDestructor<OmniRegistry> kInstance;
  return *kInstance;
}

absl::StatusOr<std::string> OmniRegistry::ResolveSessionConfigProtoTypeId(
    absl::string_view session_config_type) const {
  if (session_config_type.empty()) {
    return absl::InvalidArgumentError("session_config_type must not be empty.");
  }
  if (absl::StrContains(session_config_type, '.')) {
    return std::string(session_config_type);
  }
  return absl::StrCat("litert.lm.proto.", session_config_type, "SessionConfig");
}

absl::StatusOr<std::string> OmniRegistry::ResolveMetadataProtoTypeId(
    absl::string_view session_config_type,
    absl::string_view metadata_type) const {
  if (session_config_type.empty()) {
    return absl::InvalidArgumentError("session_config_type must not be empty.");
  }
  if (metadata_type.empty()) {
    if (absl::StrContains(session_config_type, '.')) {
      return absl::InvalidArgumentError(
          absl::StrCat("metadata_type must be explicitly provided when "
                       "session_config_type is a full proto type name: ",
                       session_config_type));
    }
    return absl::StrCat("litert.lm.proto.", session_config_type, "Metadata");
  }
  if (absl::StrContains(metadata_type, '.')) {
    return std::string(metadata_type);
  }
  return absl::StrCat("litert.lm.proto.", metadata_type, "Metadata");
}

absl::Status OmniRegistry::RegisterSessionFactory(RegistrySpec spec) {
  ABSL_ASSIGN_OR_RETURN(
      std::string resolved_session_id,
      ResolveSessionConfigProtoTypeId(spec.session_config_type_id));
  ABSL_ASSIGN_OR_RETURN(
      std::string resolved_metadata_id,
      ResolveMetadataProtoTypeId(spec.session_config_type_id,
                                 spec.metadata_type_id.value_or("")));

  if (spec.model_names.empty()) {
    return absl::InvalidArgumentError(
        "RegistrySpec.model_names must not be empty");
  }
  for (const auto& model_name : spec.model_names) {
    if (model_name.empty()) {
      return absl::InvalidArgumentError(
          "RegistrySpec.model_names must not contain empty model_name");
    }
  }
  if (!spec.get_session_factory) {
    return absl::InvalidArgumentError(
        absl::StrCat("RegistrySpec '", spec.model_names.front(),
                     "' get_session_factory must not be null"));
  }

  FactoryKey key{
      .session_config_proto_type_id = std::move(resolved_session_id),
      .metadata_proto_type_id = std::move(resolved_metadata_id),
  };
  absl::MutexLock lock(mutex_);
  auto shared_factory = std::make_shared<SessionFactoryCreator>(
      std::move(spec.get_session_factory));
  factories_[key] = shared_factory;
  const std::string canonical_model_name = spec.model_names.front();
  const std::string model_remote_url = spec.model_remote_url.value_or("");
  for (auto& model_name : spec.model_names) {
    ModelEntry entry;
    entry.factory_key = key;
    entry.canonical_model_name = canonical_model_name;
    entry.model_remote_url = model_remote_url;
    entry.factory_creator = shared_factory;
    models_[std::move(model_name)] = std::move(entry);
  }
  return absl::OkStatus();
}

bool OmniRegistry::UnregisterSessionFactory(
    absl::string_view session_config_type, absl::string_view metadata_type) {
  auto resolved_session_id =
      ResolveSessionConfigProtoTypeId(session_config_type);
  auto resolved_metadata_id =
      ResolveMetadataProtoTypeId(session_config_type, metadata_type);
  if (!resolved_session_id.ok() || !resolved_metadata_id.ok()) {
    return false;
  }
  FactoryKey key{
      .session_config_proto_type_id = *std::move(resolved_session_id),
      .metadata_proto_type_id = *std::move(resolved_metadata_id),
  };
  absl::MutexLock lock(mutex_);
  bool removed = factories_.erase(key) > 0;
  for (auto it = models_.begin(); it != models_.end();) {
    if (it->second.factory_key == key) {
      models_.erase(it++);
      removed = true;
    } else {
      ++it;
    }
  }
  return removed;
}

bool OmniRegistry::UnregisterModel(absl::string_view model_name) {
  absl::MutexLock lock(mutex_);
  return models_.erase(model_name) > 0;
}

bool OmniRegistry::IsModelRegistered(absl::string_view model_name) const {
  absl::MutexLock lock(mutex_);
  return FindModelEntry(model_name) != models_.end();
}

std::vector<std::string> OmniRegistry::GetRegisteredModels() const {
  absl::MutexLock lock(mutex_);
  std::vector<std::string> names;
  names.reserve(models_.size());
  for (const auto& [name, _] : models_) {
    names.push_back(name);
  }
  return names;
}

OmniRegistry::ModelMap::const_iterator OmniRegistry::FindModelEntry(
    absl::string_view model_name) const {
  if (auto it = models_.find(model_name); it != models_.end()) {
    return it;
  }
  for (auto it = models_.begin(); it != models_.end(); ++it) {
    if (absl::EqualsIgnoreCase(it->first, model_name)) {
      return it;
    }
  }
  return models_.end();
}

std::string OmniRegistry::FindLongestContainedModelName(
    absl::string_view normalized_target) const {
  std::string best;
  size_t best_len = 0;
  for (const auto& [name, _] : models_) {
    const std::string normalized_name = NormalizeForMatching(name);
    if (normalized_name.size() > best_len &&
        absl::StrContains(normalized_target, normalized_name)) {
      best = name;
      best_len = normalized_name.size();
    }
  }
  return best;
}

std::string OmniRegistry::FindModelNameForLeaf(
    absl::string_view filename, absl::string_view stem,
    absl::string_view extension) const {
  if (filename.empty()) {
    return "";
  }
  if (auto it = FindModelEntry(filename); it != models_.end()) {
    return it->first;
  }
  const std::string normalized_stem = NormalizeForMatching(stem);
  std::string best = FindLongestContainedModelName(normalized_stem);
  size_t best_len = NormalizeForMatching(best).size();
  // When `filename` contains a dot that is not a known model file extension,
  // `std::filesystem::path::stem()` may truncate a version suffix (e.g.
  // `qwen2.5-omni-3b` -> `qwen2`, `minicpm-o-4.5` -> `minicpm-o-4`). Inspect
  // the full `filename` as well, ignoring candidates that lie strictly inside a
  // non-version extension (e.g. `.foo` in `model.foo`).
  if (!extension.empty() && !IsKnownModelFileExtension(extension)) {
    const std::string normalized_filename = NormalizeForMatching(filename);
    const bool is_version_suffix =
        extension.size() >= 2 &&
        absl::ascii_isdigit(static_cast<unsigned char>(extension[1]));
    for (const auto& [name, _] : models_) {
      const std::string normalized_name = NormalizeForMatching(name);
      if (normalized_name.size() <= best_len) {
        continue;
      }
      const size_t pos = normalized_filename.find(normalized_name);
      if (pos == std::string::npos) {
        continue;
      }
      if (is_version_suffix || pos < normalized_stem.size()) {
        best = name;
        best_len = normalized_name.size();
      }
    }
  }
  if (auto it = FindModelEntry(stem);
      it != models_.end() &&
      NormalizeForMatching(it->first).size() >= best_len) {
    return it->first;
  }
  return best;
}

absl::StatusOr<std::string> OmniRegistry::FindModelNameForPath(
    absl::string_view model_path) const {
  absl::string_view trimmed = model_path;
  while (trimmed.size() > 1 &&
         (trimmed.back() == '/' || trimmed.back() == '\\')) {
    trimmed.remove_suffix(1);
  }
  const std::filesystem::path path{std::string(trimmed)};
  const std::string filename = path.filename().string();
  const std::string stem = path.stem().string();
  const std::string extension = path.extension().string();
  absl::MutexLock lock(mutex_);
  std::string best = FindModelNameForLeaf(filename, stem, extension);
  if (!best.empty()) {
    return best;
  }
  const std::string parent = path.parent_path().filename().string();
  if (!parent.empty()) {
    if (auto it = FindModelEntry(parent); it != models_.end()) {
      return it->first;
    }
    best = FindLongestContainedModelName(NormalizeForMatching(parent));
    if (!best.empty()) {
      return best;
    }
  }
  return absl::NotFoundError(
      absl::StrCat("No registered Omni model matches path: ", model_path));
}

absl::StatusOr<OmniRegistry::RegisteredModel> OmniRegistry::GetRegisteredModel(
    absl::string_view model_name) const {
  absl::MutexLock lock(mutex_);
  auto it = FindModelEntry(model_name);
  if (it == models_.end()) {
    return absl::NotFoundError(
        absl::StrCat("Unsupported or unknown Omni model: ", model_name));
  }
  RegisteredModel result;
  result.model_name = it->first;
  result.canonical_model_name = it->second.canonical_model_name;
  result.model_remote_url = it->second.model_remote_url;
  result.session_config_proto_type_id =
      it->second.factory_key.session_config_proto_type_id;
  result.metadata_proto_type_id = it->second.factory_key.metadata_proto_type_id;
  return result;
}

absl::StatusOr<std::unique_ptr<OmniSessionFactory>>
OmniRegistry::CreateSessionFactory(
    absl::string_view model_name, const OmniEngine::Settings& settings,
    const MessageLite* absl_nullable session_config,
    const MessageLite* absl_nullable metadata) const {
  std::string resolved_model_name(model_name);
  std::string default_model_remote_url;
  std::shared_ptr<SessionFactoryCreator> creator;
  FactoryKey factory_key;
  bool was_registered_name = false;

  {
    absl::MutexLock lock(mutex_);
    auto model_it = FindModelEntry(resolved_model_name);
    if (model_it != models_.end()) {
      resolved_model_name = model_it->first;
    }
    was_registered_name = (model_it != models_.end());

    if (model_it == models_.end() &&
        (!settings.model_path.empty() || absl::StrContains(model_name, '/'))) {
      const std::string matched_name =
          FindLongestContainedModelName(NormalizeForMatching(
              resolved_model_name.empty() ? settings.model_path
                                          : resolved_model_name));
      if (!matched_name.empty()) {
        model_it = models_.find(matched_name);
        resolved_model_name = matched_name;
      }
    }

    if (model_it == models_.end()) {
      return absl::NotFoundError(
          absl::StrCat("Unsupported or unknown Omni model: ", model_name));
    }
    factory_key = model_it->second.factory_key;
    default_model_remote_url = model_it->second.model_remote_url;
    creator = model_it->second.factory_creator;
    if (creator == nullptr) {
      auto factory_it = factories_.find(factory_key);
      if (factory_it == factories_.end()) {
        return absl::NotFoundError(
            absl::StrCat("No registered SessionFactoryCreator for model: ",
                         resolved_model_name));
      }
      creator = factory_it->second;
    }
  }

  if (session_config != nullptr &&
      session_config->GetTypeName() !=
          factory_key.session_config_proto_type_id) {
    return absl::InvalidArgumentError(
        absl::StrCat("session_config type '", session_config->GetTypeName(),
                     "' does not match registered session_config_type '",
                     factory_key.session_config_proto_type_id, "' for model '",
                     resolved_model_name, "'."));
  }
  if (metadata != nullptr &&
      metadata->GetTypeName() != factory_key.metadata_proto_type_id) {
    return absl::InvalidArgumentError(
        absl::StrCat("metadata type '", metadata->GetTypeName(),
                     "' does not match registered metadata_type '",
                     factory_key.metadata_proto_type_id, "' for model '",
                     resolved_model_name, "'."));
  }

  OmniEngine::Settings settings_with_defaults = settings;
  if (!was_registered_name && settings_with_defaults.model_path.empty() &&
      !model_name.empty()) {
    settings_with_defaults.model_path = std::string(model_name);
  }
  if (settings_with_defaults.model_remote_url.empty()) {
    settings_with_defaults.model_remote_url =
        std::move(default_model_remote_url);
  }
  OmniEngine::Settings resolved_settings =
      ResolveEngineSettings(resolved_model_name, settings_with_defaults);

  std::shared_ptr<lm::ModelResources> lm_resources;
  auto lm_resources_or = OpenLitertLmResources(resolved_settings.model_path);
  if (lm_resources_or.ok()) {
    lm_resources = *std::move(lm_resources_or);
  } else if (!absl::IsNotFound(lm_resources_or.status())) {
    return lm_resources_or.status();
  }

  std::unique_ptr<MessageLite> merged_metadata;
  const MessageLite* effective_metadata =
      MergeMetadata(lm_resources.get(), factory_key.metadata_proto_type_id,
                    metadata, merged_metadata);

  // Must outlive `env_options` because `EnvironmentOptions::Option` stores an
  // unowned `const char*` pointing into `library_dir` / `compiler_cache_dir`.
  std::string library_dir;
  std::string compiler_cache_dir;
  std::vector<EnvironmentOptions::Option> env_options;
  if (resolved_settings.backend == OmniEngine::Settings::Backend::kNpu) {
    library_dir =
        ResolveNpuDispatchLibraryDir(resolved_settings.litert_dispatch_lib_dir,
                                     resolved_settings.model_path);
    if (!library_dir.empty()) {
      if (resolved_settings.litert_dispatch_lib_dir.empty()) {
        resolved_settings.litert_dispatch_lib_dir = library_dir;
      }
      env_options.push_back(
          {EnvironmentOptions::Tag::kDispatchLibraryDir, library_dir.c_str()});
      env_options.push_back({EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
                             library_dir.c_str()});
    }
    if (IsNvidiaNpu(lm::Backend::NPU, library_dir)) {
      ABSL_ASSIGN_OR_RETURN(
          std::string base_cache_dir,
          ResolveNvidiaCompilerCacheDir(resolved_model_name,
                                        settings_with_defaults,
                                        resolved_settings));
      absl::StatusOr<std::string> prepared_cache =
          PrepareNvidiaCacheDirs(base_cache_dir);
      if (!prepared_cache.ok()) {
        if (!resolved_settings.cache_dir.empty()) {
          return prepared_cache.status();
        }
        // Implicit cache_dir (derived from model_path) failed safety validation
        // (e.g., `<model_dir>/nvidia` is a symlink or owned by another user).
        // Fall back to a private user-scoped directory, or disable caches if
        // that is also unavailable, rather than aborting model loading.
        ABSL_LOG(WARNING)
            << "Implicit NVIDIA cache directory '" << base_cache_dir
            << "' failed safety validation (" << prepared_cache.status()
            << "); falling back to user-scoped cache directory.";
        const std::string fallback_dir = ResolveDefaultUserNvidiaCacheDir();
        if (!fallback_dir.empty()) {
          prepared_cache = PrepareNvidiaCacheDirs(fallback_dir);
        }
        if (!prepared_cache.ok()) {
          ABSL_LOG(WARNING)
              << "Fallback NVIDIA cache directory unavailable ("
              << prepared_cache.status()
              << "); disabling NVIDIA compiled-model caches.";
          ABSL_RETURN_IF_ERROR(SetNvidiaCacheEnvIfUnset(""));
          prepared_cache = std::string();
        }
      }
      compiler_cache_dir = std::move(*prepared_cache);
      if (!compiler_cache_dir.empty()) {
        env_options.push_back({EnvironmentOptions::Tag::kCompilerCacheDir,
                               compiler_cache_dir.c_str()});
      }
    }
  }
  LITERT_ASSIGN_OR_RETURN(Environment env,
                          Environment::Create(EnvironmentOptions(
                              absl::MakeConstSpan(env_options))));
  LITERT_ASSIGN_OR_RETURN(Options options, Options::Create());
  ABSL_RETURN_IF_ERROR(
      ConfigureLiteRtOptions(resolved_model_name, resolved_settings, options));

  return (*creator)(resolved_model_name, resolved_settings, session_config,
                    effective_metadata, env, options, std::move(lm_resources));
}

}  // namespace litert::omni
