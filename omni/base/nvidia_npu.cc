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

#include "omni/base/nvidia_npu.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for cache directory paths.
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "omni/base/model_cache.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/util/nvidia_cache_env.h"
#include "runtime/util/nvidia_dispatch_library.h"

namespace litert::omni {
namespace {

struct ActiveScopedEnvEntry {
  uint64_t id = 0;
  bool had_previous = false;
  std::string previous_value;
  std::string active_value;
  bool modified_env = false;
};

struct ActiveScopedEnvState {
  uint64_t next_id = 1;
  std::map<std::string, std::vector<ActiveScopedEnvEntry>> by_var;
};

ActiveScopedEnvState& GetActiveScopedEnvState()
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(lm::NvidiaEnvMutex()) {
  static absl::NoDestructor<ActiveScopedEnvState> state;
  return *state;
}

bool HasCallerOverrideLocked(absl::string_view env_name)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(lm::NvidiaEnvMutex()) {
  const std::optional<std::string> current =
      lm::GetNvidiaEnvValueLocked(env_name);
  if (!current.has_value() || current->empty()) {
    return false;
  }
  return !lm::IsManagedNvidiaCacheEnvValueLocked(env_name, *current);
}

}  // namespace

bool IsNvidiaNpu(lm::Backend backend, absl::string_view dispatch_lib_dir) {
  return backend == lm::Backend::NPU && !dispatch_lib_dir.empty() &&
         lm::HasNvidiaDispatchLibrary(dispatch_lib_dir);
}

bool IsNvidiaOmniDeviceResidentEnabled() {
  const std::optional<std::string> value =
      lm::GetNvidiaEnvValue(kNvidiaOmniDeviceResidentEnvVar);
  if (!value.has_value()) {
    return true;
  }
  const absl::string_view sv = absl::StripAsciiWhitespace(*value);
  if (sv.empty()) {
    return true;
  }
  return !absl::EqualsIgnoreCase(sv, "0") &&
         !absl::EqualsIgnoreCase(sv, "false");
}

ScopedEnvVar::ScopedEnvVar(absl::string_view name, absl::string_view value,
                           bool overwrite)
    : name_(name) {
  if (name_.empty()) {
    return;
  }
  absl::MutexLock lock(lm::NvidiaEnvMutex());
  InitLocked(value, overwrite);
}

ScopedEnvVar ScopedEnvVar::CreateWhileHoldingLock(absl::string_view name,
                                                  absl::string_view value,
                                                  bool overwrite) {
  return ScopedEnvVar(AlreadyLockedTag{}, name, value, overwrite);
}

ScopedEnvVar::ScopedEnvVar(AlreadyLockedTag, absl::string_view name,
                           absl::string_view value, bool overwrite)
    : name_(name), caller_holds_lock_(true) {
  if (name_.empty()) {
    return;
  }
  InitLocked(value, overwrite);
}

void ScopedEnvVar::InitLocked(absl::string_view value, bool overwrite) {
  const std::optional<std::string> existing =
      lm::GetNvidiaEnvValueLocked(name_);
  auto& state = GetActiveScopedEnvState();
  auto stack_it = state.by_var.find(name_);
  const bool has_active_guard =
      stack_it != state.by_var.end() && !stack_it->second.empty();

  if (!overwrite && existing.has_value() && !existing->empty()) {
    if (has_active_guard && stack_it->second.back().active_value == *existing) {
      // Another active ScopedEnvVar currently owns this value. Register a
      // non-mutating guard entry so out-of-order destruction of the earlier
      // guard transfers baseline restoration to us instead of unsetting early.
      guard_id_ = state.next_id++;
      stack_it->second.push_back(ActiveScopedEnvEntry{
          .id = guard_id_,
          .had_previous = true,
          .previous_value = *existing,
          .active_value = *existing,
          .modified_env = false,
      });
    }
    return;
  }

  if (!lm::SetNvidiaEnvValueLocked(name_, value)) {
    return;
  }
  guard_id_ = state.next_id++;
  state.by_var[name_].push_back(ActiveScopedEnvEntry{
      .id = guard_id_,
      .had_previous = existing.has_value(),
      .previous_value = existing.value_or(""),
      .active_value = std::string(value),
      .modified_env = true,
  });
  did_set_ = true;
}

ScopedEnvVar::~ScopedEnvVar() { Restore(); }

ScopedEnvVar::ScopedEnvVar(ScopedEnvVar&& other) noexcept
    : name_(std::move(other.name_)),
      guard_id_(other.guard_id_),
      did_set_(other.did_set_),
      caller_holds_lock_(other.caller_holds_lock_) {
  other.guard_id_ = 0;
  other.did_set_ = false;
}

void ScopedEnvVar::Restore() {
  if (guard_id_ == 0) {
    return;
  }
  if (caller_holds_lock_) {
    lm::NvidiaEnvMutex().AssertHeld();
    RestoreLocked();
  } else {
    absl::MutexLock lock(lm::NvidiaEnvMutex());
    RestoreLocked();
  }
}

void ScopedEnvVar::RestoreLocked() {
  const uint64_t id = guard_id_;
  guard_id_ = 0;
  did_set_ = false;

  auto& state = GetActiveScopedEnvState();
  auto map_it = state.by_var.find(name_);
  if (map_it == state.by_var.end()) {
    return;
  }
  auto& stack = map_it->second;
  size_t idx = stack.size();
  for (size_t i = 0; i < stack.size(); ++i) {
    if (stack[i].id == id) {
      idx = i;
      break;
    }
  }
  if (idx == stack.size()) {
    return;
  }
  if (idx + 1 < stack.size()) {
    // Destroyed out of order while a newer guard is still active: transfer the
    // saved baseline to the next guard so the live value stays intact until
    // the newer guard exits.
    stack[idx + 1].had_previous = stack[idx].had_previous;
    stack[idx + 1].previous_value = std::move(stack[idx].previous_value);
    stack[idx + 1].modified_env =
        stack[idx + 1].modified_env || stack[idx].modified_env;
    stack.erase(stack.begin() + static_cast<std::ptrdiff_t>(idx));
    return;
  }

  const ActiveScopedEnvEntry entry = std::move(stack.back());
  stack.pop_back();
  if (stack.empty()) {
    state.by_var.erase(map_it);
  }
  if (!entry.modified_env) {
    return;
  }
  if (entry.had_previous) {
    lm::SetNvidiaEnvValueLocked(name_, entry.previous_value);
  } else {
    lm::UnsetNvidiaEnvValueLocked(name_);
  }
}

absl::Status SetNvidiaCacheEnvIfUnset(absl::string_view cache_dir) {
  absl::MutexLock lock(lm::NvidiaEnvMutex());
  if (cache_dir.empty() || cache_dir == kNoCacheDir) {
    lm::ClearManagedNvidiaCacheEnvLocked();
    return absl::OkStatus();
  }
  if (!lm::IsNvidiaCachePathSupported(cache_dir)) {
    lm::ClearManagedNvidiaCacheEnvLocked();
    ABSL_LOG(INFO) << "NVIDIA's backend keeps no engine cache: on Windows it "
                      "requires an ASCII-only cache directory, which '"
                   << cache_dir << "' is not.";
    return absl::OkStatus();
  }

  const std::filesystem::path nvidia_root =
      std::filesystem::path(std::string(cache_dir)) / "nvidia";
  struct CacheTarget {
    absl::string_view env_name;
    std::filesystem::path dir_path;
    bool skip_if_legacy_runtime_override = false;
  };
  const std::array<CacheTarget, 3> candidates = {{
      {kNvidiaAotCacheDirEnvVar, nvidia_root / "aot", false},
      {kNvidiaRuntimeCacheDirEnvVar, nvidia_root / "runtime", true},
      {kNvidiaCudaCachePathEnvVar, nvidia_root / "cuda", false},
  }};

  const bool legacy_runtime_override =
      HasCallerOverrideLocked(lm::kNvidiaLegacyRuntimeCacheDirEnvVar);

  std::vector<std::pair<absl::string_view, std::filesystem::path>> to_apply;
  std::vector<absl::string_view> caller_overridden;
  to_apply.reserve(candidates.size());
  for (const auto& candidate : candidates) {
    if (HasCallerOverrideLocked(candidate.env_name) ||
        (candidate.skip_if_legacy_runtime_override &&
         legacy_runtime_override)) {
      caller_overridden.push_back(candidate.env_name);
      continue;
    }
    to_apply.emplace_back(candidate.env_name, candidate.dir_path);
  }

  // Create and validate every target directory before mutating any environment
  // variable or managed ownership state so failures leave no partial updates,
  // and replace each target with its validated normalized absolute path so
  // later working-directory changes cannot redirect relative env values.
  if (!to_apply.empty()) {
    const absl::StatusOr<std::filesystem::path> safe_root =
        lm::EnsureSafeNvidiaCacheDir(nvidia_root);
    if (!safe_root.ok()) {
      return safe_root.status();
    }
    if (!lm::IsNvidiaCachePathSupported(safe_root->string())) {
      lm::ClearManagedNvidiaCacheEnvLocked();
      ABSL_LOG(INFO) << "NVIDIA's backend keeps no engine cache: on Windows it "
                        "requires an ASCII-only cache directory, which '"
                     << safe_root->string() << "' is not.";
      return absl::OkStatus();
    }
    for (auto& [env_name, dir_path] : to_apply) {
      absl::StatusOr<std::filesystem::path> safe_dir =
          lm::EnsureSafeNvidiaCacheDir(dir_path);
      if (!safe_dir.ok()) {
        return safe_dir.status();
      }
      dir_path = std::move(*safe_dir);
    }
  }

  // Drop caller-overridden vars from managed tracking (preserving their values)
  // and clear any previously managed vars not in this update (such as
  // `LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH` from an earlier LLM load, or a
  // previously managed runtime cache var superseded by the legacy env var).
  std::vector<absl::string_view> keep_names;
  keep_names.reserve(to_apply.size());
  for (const auto& [env_name, dir_path] : to_apply) {
    keep_names.push_back(env_name);
  }
  for (absl::string_view overridden : caller_overridden) {
    if (overridden == kNvidiaRuntimeCacheDirEnvVar && legacy_runtime_override &&
        !HasCallerOverrideLocked(kNvidiaRuntimeCacheDirEnvVar)) {
      // Previously managed by us; let `ClearOtherManagedNvidiaCacheEnvLocked`
      // unset it so the caller's legacy runtime cache var takes effect.
      continue;
    }
    lm::ForgetManagedNvidiaCacheEnvLocked(overridden);
  }
  lm::ClearOtherManagedNvidiaCacheEnvLocked(keep_names);

  struct PriorValue {
    absl::string_view env_name;
    std::optional<std::string> prev_value;
    bool was_managed = false;
  };
  std::vector<PriorValue> applied;
  applied.reserve(to_apply.size());
  for (const auto& [env_name, dir_path] : to_apply) {
    const std::optional<std::string> prev =
        lm::GetNvidiaEnvValueLocked(env_name);
    const bool prev_managed =
        prev.has_value() &&
        lm::IsManagedNvidiaCacheEnvValueLocked(env_name, *prev);
    const std::string value = dir_path.string();
    if (!lm::SetManagedNvidiaCacheEnvLocked(env_name, value)) {
      for (auto it = applied.rbegin(); it != applied.rend(); ++it) {
        if (it->prev_value.has_value()) {
          if (it->was_managed) {
            lm::SetManagedNvidiaCacheEnvLocked(it->env_name, *it->prev_value);
          } else {
            lm::SetNvidiaEnvValueLocked(it->env_name, *it->prev_value);
            lm::ForgetManagedNvidiaCacheEnvLocked(it->env_name);
          }
        } else {
          lm::UnsetNvidiaEnvValueLocked(it->env_name);
          lm::ForgetManagedNvidiaCacheEnvLocked(it->env_name);
        }
      }
      return absl::InternalError(
          absl::StrCat("Failed to set environment variable '", env_name,
                       "' to '", value, "'."));
    }
    applied.push_back(PriorValue{
        .env_name = env_name,
        .prev_value = prev,
        .was_managed = prev_managed,
    });
  }
  return absl::OkStatus();
}

bool IsValidNpuStageName(absl::string_view stage) {
  return stage == "textenc" || stage == "dit" || stage == "vae";
}

absl::Status ValidateNpuStageEnvVarName(absl::string_view name) {
  if (absl::StartsWith(name, "LITERT_NVIDIA_DISPATCH_")) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid variable '", name, "' in ", kNvidiaOmniStageEnvVar,
        ": LITERT_NVIDIA_DISPATCH_* variables are read at execution time and "
        "have no effect when scoped around compilation; only ",
        kNvidiaTensorRtEnvPrefix, "* compile-time variables are accepted."));
  }
  if (!absl::StartsWith(name, kNvidiaTensorRtEnvPrefix) ||
      name.size() <= kNvidiaTensorRtEnvPrefix.size()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid variable '", name, "' in ",
                     kNvidiaOmniStageEnvVar,
                     ": only variables beginning with '",
                     kNvidiaTensorRtEnvPrefix, "' are accepted."));
  }
  for (unsigned char ch : name) {
    if (!absl::ascii_isupper(ch) && !absl::ascii_isdigit(ch) && ch != '_') {
      return absl::InvalidArgumentError(absl::StrCat(
          "Invalid variable '", name, "' in ", kNvidiaOmniStageEnvVar,
          ": environment variable name must contain only uppercase ASCII "
          "letters, digits, and '_'."));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::map<std::string, std::map<std::string, std::string>>>
ParseNvidiaOmniStageEnv(absl::string_view raw) {
  std::map<std::string, std::map<std::string, std::string>> result;
  if (raw.empty()) {
    return result;
  }
  for (const absl::string_view entry :
       absl::StrSplit(raw, ';', absl::AllowEmpty())) {
    if (entry.empty()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Malformed ", kNvidiaOmniStageEnvVar, " value '", raw,
          "': empty ';'-delimited entry; expected '<stage>:<NAME>=<VALUE>'."));
    }
    const size_t colon = entry.find(':');
    if (colon == absl::string_view::npos) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Malformed entry '", entry, "' in ", kNvidiaOmniStageEnvVar,
          ": expected '<stage>:<NAME>=<VALUE>' (stage in {textenc, dit, "
          "vae})."));
    }
    const absl::string_view stage = entry.substr(0, colon);
    if (!IsValidNpuStageName(stage)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Unknown stage '", stage, "' in ", kNvidiaOmniStageEnvVar, " entry '",
          entry, "': expected one of 'textenc', 'dit', or 'vae'."));
    }
    const absl::string_view pair = entry.substr(colon + 1);
    const size_t eq = pair.find('=');
    if (eq == absl::string_view::npos) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Malformed entry '", entry, "' in ", kNvidiaOmniStageEnvVar,
          ": expected '<stage>:<NAME>=<VALUE>' with '='."));
    }
    const absl::string_view name = pair.substr(0, eq);
    const absl::string_view value = pair.substr(eq + 1);
    if (absl::Status status = ValidateNpuStageEnvVarName(name); !status.ok()) {
      return status;
    }
    if (stage == "textenc" && name == kNvidiaDiffusionNarrowProductsEnvVar) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Variable '", kNvidiaDiffusionNarrowProductsEnvVar, "' in ",
          kNvidiaOmniStageEnvVar,
          " is not allowed on stage 'textenc' because narrow product "
          "quantization severely degrades text-encoder quality; scope it to "
          "the 'dit' stage instead."));
    }
    result[std::string(stage)][std::string(name)] = std::string(value);
  }
  return result;
}

std::optional<absl::string_view> MatchT2iNpuStageForResource(
    absl::string_view resource_name) {
  if (resource_name == "flux2_textenc" ||
      absl::StartsWith(resource_name, "flux2_textenc_") ||
      resource_name == "text_encoder" ||
      absl::StartsWith(resource_name, "text_encoder_")) {
    return "textenc";
  }
  if (resource_name == "flux2_dit" ||
      absl::StartsWith(resource_name, "flux2_dit_") || resource_name == "dit" ||
      absl::StartsWith(resource_name, "dit_")) {
    return "dit";
  }
  if (resource_name == "flux2_vae" ||
      absl::StartsWith(resource_name, "flux2_vae_") ||
      resource_name == "vae_decoder" ||
      absl::StartsWith(resource_name, "vae_")) {
    return "vae";
  }
  return std::nullopt;
}

}  // namespace litert::omni
