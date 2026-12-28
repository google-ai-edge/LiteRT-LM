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

#include "omni/text2image/t2i_compile_utils.h"

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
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
#include "omni/base/model_cache.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/nvidia_npu.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/text2image_session_config.pb.h"
#include "runtime/util/nvidia_cache_env.h"

namespace litert::omni::text2image {

absl::StatusOr<size_t> ResolveSignatureArgInputIndex(
    const CompiledModel& model, size_t arg_index,
    absl::string_view fallback_name) {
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

absl::Status ValidateSquareSessionImageSize(
    int bundle_img_size, absl::string_view model_display_name,
    const MessageLite* absl_nullable session_config) {
  if (session_config == nullptr) {
    return absl::OkStatus();
  }
  lm::proto::Text2ImageSessionConfig parsed;
  if (session_config->GetTypeName() != parsed.GetTypeName()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Expected Text2ImageSessionConfig for ", model_display_name,
        " session_config, got '", session_config->GetTypeName(), "'."));
  }
  parsed.CheckTypeAndMergeFrom(*session_config);
  const int width = parsed.width();
  const int height = parsed.height();
  if (width == 0 && height == 0) {
    return absl::OkStatus();
  }
  if (width <= 0 || height <= 0 || width != height) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s requires square image dimensions matching bundle static img_size "
        "%dx%d, got %dx%d.",
        model_display_name, bundle_img_size, bundle_img_size, width, height));
  }
  if (width != bundle_img_size) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Requested --img_size %dx%d does not match %s bundle static img_size "
        "%dx%d (pass --img_size=0 or --img_size=%d).",
        width, height, model_display_name, bundle_img_size, bundle_img_size,
        bundle_img_size));
  }
  return absl::OkStatus();
}

absl::Status ValidateNvidiaNpuT2iCacheDir(absl::string_view cache_namespace,
                                          absl::string_view model_display_name,
                                          absl::string_view model_folder,
                                          absl::string_view cache_dir) {
  const std::string resolved_litertlm = ResolveLitertLmPath(model_folder);
  const absl::string_view cache_model_path =
      resolved_litertlm.empty() ? model_folder
                                : absl::string_view(resolved_litertlm);
  ABSL_ASSIGN_OR_RETURN(
      const ModelCacheConfig resolved_cache,
      ResolveModelCache(cache_namespace, cache_model_path, cache_dir));
  if (resolved_cache.dir.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        model_display_name,
        " on NVIDIA NPU requires a writable cache directory so TensorRT-RTX "
        "engines are cached on disk instead of being recompiled and embedded "
        "in memory on every run; pass a writable --cache_dir (not "
        "--cache_dir=:nocache)."));
  }
  return absl::OkStatus();
}

absl::StatusOr<absl::string_view> LoadT2iShardBuffer(
    lm::ModelResources& lm_resources, absl::string_view section_key) {
  absl::StatusOr<absl::string_view> tflite_buf =
      lm_resources.GetTFLiteModelBuffer(section_key);
  if (tflite_buf.ok()) {
    return tflite_buf;
  }
  if (!absl::IsNotFound(tflite_buf.status())) {
    return tflite_buf.status();
  }
  absl::StatusOr<absl::string_view> generic_buf =
      lm_resources.GetGenericBinaryDataBuffer(section_key);
  if (generic_buf.ok()) {
    return generic_buf;
  }
  if (!absl::IsNotFound(generic_buf.status())) {
    return generic_buf.status();
  }
  return absl::NotFoundError(absl::StrCat(
      "T2I shard section '", section_key,
      "' not found in TFLiteModel or GenericBinaryData sections."));
}

absl::Status CompileAndRegisterT2iGraph(
    ::litert::Environment& env, const ModelOptions& options,
    absl::string_view buffer, absl::string_view resource_name,
    ModelResources& resources,
    T2iGraphCompilerFn* absl_nullable graph_compiler) {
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
      absl::StatusOr<bool> compiled =
          (*graph_compiler)(env, options, buffer, resource_name, resources);
      if (!compiled.ok()) {
        return wrap_nvidia_compile_error(compiled.status());
      }
      fully_accelerated = *compiled;
      return absl::OkStatus();
    }
    absl::StatusOr<CompiledModel> compiled =
        CreateCompiledModelFromBuffer(env, options, buffer, resource_name);
    if (!compiled.ok()) {
      return wrap_nvidia_compile_error(compiled.status());
    }
    compiled_model.emplace(std::move(*compiled));
    return absl::OkStatus();
  };
  if (is_nvidia) {
    // Serialize NVIDIA graph compilation with other LiteRT-LM / Omni NVIDIA
    // env helpers via `lm::NvidiaEnvMutex()`. Construct
    // `partition_policy_guard` and `stage_env_guards` AFTER `env_lock` so stage
    // overrides restore first, then the partition policy restores, and finally
    // the mutex unlocks.
    absl::MutexLock env_lock(lm::NvidiaEnvMutex());
    std::map<std::string, std::map<std::string, std::string>> stage_env;
    if (const std::optional<std::string> raw_stage_env =
            lm::GetNvidiaEnvValueLocked(kNvidiaOmniStageEnvVar);
        raw_stage_env.has_value() && !raw_stage_env->empty()) {
      ABSL_ASSIGN_OR_RETURN(stage_env, ParseNvidiaOmniStageEnv(*raw_stage_env));
    }
    ScopedEnvVar partition_policy_guard = ScopedEnvVar::CreateWhileHoldingLock(
        kNvidiaPartitionPolicyEnvVar, kNvidiaPartitionPolicyDiffusion);
    std::vector<ScopedEnvVar> stage_env_guards;
    // Pop in reverse order so restoration is strictly LIFO even on standard
    // libraries (such as MSVC) that destroy `std::vector` front-to-back.
    absl::Cleanup restore_stage_env_lifo = [&stage_env_guards] {
      while (!stage_env_guards.empty()) {
        stage_env_guards.pop_back();
      }
    };
    if (!stage_env.empty()) {
      if (const std::optional<absl::string_view> stage =
              MatchT2iNpuStageForResource(resource_name);
          stage.has_value()) {
        if (auto it = stage_env.find(std::string(*stage));
            it != stage_env.end()) {
          stage_env_guards.reserve(it->second.size());
          for (const auto& [env_name, env_value] : it->second) {
            stage_env_guards.push_back(ScopedEnvVar::CreateWhileHoldingLock(
                env_name, env_value, /*overwrite=*/true));
          }
        }
      }
    }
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

}  // namespace litert::omni::text2image
