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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_NVIDIA_NPU_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_NVIDIA_NPU_H_

#include <cstdint>
#include <map>
#include <optional>
#include <string>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/executor/executor_settings_base.h"
#include "runtime/util/nvidia_cache_env.h"

namespace litert::omni {

inline constexpr absl::string_view kNvidiaTensorRtEnvPrefix =
    "LITERT_NVIDIA_TENSORRT_";
inline constexpr absl::string_view kNvidiaAotCacheDirEnvVar =
    lm::kNvidiaAotCacheDirEnvVar;
inline constexpr absl::string_view kNvidiaRuntimeCacheDirEnvVar =
    lm::kNvidiaRuntimeCacheDirEnvVar;
inline constexpr absl::string_view kNvidiaCudaCachePathEnvVar =
    lm::kNvidiaCudaCachePathEnvVar;
inline constexpr absl::string_view kNvidiaPartitionPolicyEnvVar =
    "LITERT_NVIDIA_TENSORRT_PARTITION_POLICY";
inline constexpr absl::string_view kNvidiaPartitionPolicyDiffusion =
    "diffusion";
inline constexpr absl::string_view kNvidiaOmniDeviceResidentEnvVar =
    "LITERT_NVIDIA_OMNI_DEVICE_RESIDENT";
inline constexpr absl::string_view kNvidiaOmniStageEnvVar =
    "LITERT_NVIDIA_OMNI_STAGE_ENV";
inline constexpr absl::string_view kNvidiaDiffusionNarrowProductsEnvVar =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS";

// Returns true when `backend` is NPU and `dispatch_lib_dir` contains NVIDIA's
// TensorRT-RTX dispatch library (`libLiteRtDispatch_Nvidia.{so,dll}`).
bool IsNvidiaNpu(lm::Backend backend, absl::string_view dispatch_lib_dir);

// Returns true unless `LITERT_NVIDIA_OMNI_DEVICE_RESIDENT` is explicitly set
// to `"0"` or `"false"` (case-insensitive). Default ON.
bool IsNvidiaOmniDeviceResidentEnabled();

// RAII helper that sets environment variable `name` to `value` and restores the
// prior state on destruction. When `overwrite` is false (default), modifies
// `name` only if it is currently unset or empty; when `overwrite` is true,
// always sets `name` and restores any caller-set value (or unsets if absent).
//
// Synchronizes with other LiteRT-LM / Omni NVIDIA env helpers via
// `lm::NvidiaEnvMutex()` and tracks overlapping guards so out-of-order
// destruction does not prematurely unset a value still relied on by another
// active guard. Because environment variables are process-global and POSIX
// `setenv`/`unsetenv` cannot synchronize with unrelated `std::getenv` callers
// outside `lm::NvidiaEnvMutex()`, callers should keep model loading
// single-threaded and non-overlapping when mutating NVIDIA compile-time env
// variables.
class ScopedEnvVar {
 public:
  ScopedEnvVar(absl::string_view name, absl::string_view value,
               bool overwrite = false);

  // Creates a `ScopedEnvVar` when the caller already holds
  // `lm::NvidiaEnvMutex()`. The caller MUST keep `lm::NvidiaEnvMutex()` locked
  // until the returned guard is destroyed.
  static ScopedEnvVar CreateWhileHoldingLock(absl::string_view name,
                                             absl::string_view value,
                                             bool overwrite = false)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(lm::NvidiaEnvMutex());
  ~ScopedEnvVar();

  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

  ScopedEnvVar(ScopedEnvVar&& other) noexcept;
  ScopedEnvVar& operator=(ScopedEnvVar&&) = delete;

  // Returns true if this guard modified the environment variable.
  bool was_applied() const { return did_set_; }

 private:
  struct AlreadyLockedTag {};
  ScopedEnvVar(AlreadyLockedTag, absl::string_view name,
               absl::string_view value, bool overwrite)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(lm::NvidiaEnvMutex());

  void InitLocked(absl::string_view value, bool overwrite)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(lm::NvidiaEnvMutex());
  void Restore();
  void RestoreLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(lm::NvidiaEnvMutex());

  std::string name_;
  uint64_t guard_id_ = 0;
  bool did_set_ = false;
  bool caller_holds_lock_ = false;
};

// Populates NVIDIA TensorRT-RTX AOT, runtime dispatch, and CUDA JIT cache
// environment variables under `cache_dir` (`<cache_dir>/nvidia/aot`,
// `<cache_dir>/nvidia/runtime`, and `<cache_dir>/nvidia/cuda`), creating and
// validating directories before mutating any variable.
//
// Shares locking and ownership state with `lm::SetDefaultNvidiaCacheLocations`
// via `lm::NvidiaEnvMutex()`: variables left unset or empty (or previously set
// by LiteRT-LM / Omni itself) are updated atomically to the new `cache_dir`,
// while caller-set overrides (including legacy
// `LITERT_NVIDIA_TENSORRT_RUNTIME_CACHE_DIR`) are preserved. Passing an empty
// `cache_dir` or `kNoCacheDir` (`":nocache"`) clears all runtime-managed NVIDIA
// cache variables while preserving caller overrides.
//
// Like `lm::SetDefaultNvidiaCacheLocations`, these variables belong to the
// process, so they follow the model loaded last and assume non-overlapping
// loads across distinct cache directories.
absl::Status SetNvidiaCacheEnvIfUnset(absl::string_view cache_dir);

// Returns true when `stage` is one of the valid Text-to-Image NPU stage names:
// `"textenc"`, `"dit"`, or `"vae"`.
bool IsValidNpuStageName(absl::string_view stage);

// Validates that `name` is a compile-time `LITERT_NVIDIA_TENSORRT_*` variable.
// Rejects `LITERT_NVIDIA_DISPATCH_*` and any other prefix with an actionable
// `InvalidArgumentError` naming `LITERT_NVIDIA_OMNI_STAGE_ENV`.
absl::Status ValidateNpuStageEnvVarName(absl::string_view name);

// Parses a semicolon-delimited `LITERT_NVIDIA_OMNI_STAGE_ENV` specification
// (`"<stage>:<NAME>=<VALUE>;..."`) into a deterministic
// `stage -> (name -> value)` map. Empty input returns an empty map; later
// entries for the same `(stage, name)` win. Malformed entries, unknown stages,
// non-`LITERT_NVIDIA_TENSORRT_*` names, and disallowed stage/variable
// combinations (such as `LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS` on
// `textenc`) fail with `InvalidArgumentError` naming
// `LITERT_NVIDIA_OMNI_STAGE_ENV` (and the offending variable).
absl::StatusOr<std::map<std::string, std::map<std::string, std::string>>>
ParseNvidiaOmniStageEnv(absl::string_view raw);

// Classifies a Text-to-Image compiled graph resource name (`flux2_textenc*`,
// `flux2_dit*`, `flux2_vae*`, `text_encoder*`, `dit_*`, `vae_decoder`, `vae_*`)
// into `"textenc"`, `"dit"`, or `"vae"`, or `std::nullopt` if unrecognized.
std::optional<absl::string_view> MatchT2iNpuStageForResource(
    absl::string_view resource_name);

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_NVIDIA_NPU_H_
