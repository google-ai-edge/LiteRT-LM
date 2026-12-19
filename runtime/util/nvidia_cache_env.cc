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

#include "runtime/util/nvidia_cache_env.h"

#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT: Required for cache directory creation.
#include <map>
#include <optional>
#include <string>
#include <system_error>  // NOLINT: Required for std::error_code.
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#include "absl/strings/ascii.h"  // from @com_google_absl
#else
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/base/const_init.h"  // from @com_google_absl
#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::lm {
namespace {

ABSL_CONST_INIT absl::Mutex kNvidiaEnvMutex(absl::kConstInit);

std::map<std::string, std::string>& ManagedCacheValues()
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(NvidiaEnvMutex()) {
  static absl::NoDestructor<std::map<std::string, std::string>> values;
  return *values;
}

}  // namespace

absl::Mutex& NvidiaEnvMutex() { return kNvidiaEnvMutex; }

std::optional<std::string> GetNvidiaEnvValueLocked(absl::string_view name) {
  if (name.empty()) {
    return std::nullopt;
  }
  const std::string key(name);
#if defined(_WIN32)
  // A Windows process can hold several copies of the C runtime, each with its
  // own copy of the environment: this library's, and the one that DLLs share
  // (ucrtbase.dll), which Python writes to. The process environment has what
  // any of them set.
  std::string value;
  DWORD size = GetEnvironmentVariableA(key.c_str(), nullptr, 0);
  while (size > value.size()) {
    value.resize(size);
    size = GetEnvironmentVariableA(key.c_str(), value.data(), size);
  }
  value.resize(size);
  if (value.empty()) {
    return std::nullopt;
  }
  return value;
#else
  const char* value = std::getenv(key.c_str());
  if (value == nullptr) {
    return std::nullopt;
  }
  return std::string(value);
#endif
}

std::optional<std::string> GetNvidiaEnvValue(absl::string_view name) {
  absl::MutexLock lock(NvidiaEnvMutex());
  return GetNvidiaEnvValueLocked(name);
}

bool SetNvidiaEnvValueLocked(absl::string_view name, absl::string_view value) {
  if (name.empty()) {
    return false;
  }
  const std::string key(name);
  const std::string val(value);
#if defined(_WIN32)
  bool ok = (_putenv_s(key.c_str(), val.c_str()) == 0);
  // NVIDIA's libraries read the environment of the C runtime that DLLs share.
  // That is another copy than the one above when this library holds its own C
  // runtime.
  if (const HMODULE shared_runtime = GetModuleHandleA("ucrtbase.dll")) {
    using PutEnv = int(__cdecl*)(const char*, const char*);
    if (const auto put_env = reinterpret_cast<PutEnv>(
            GetProcAddress(shared_runtime, "_putenv_s"))) {
      ok = (put_env(key.c_str(), val.c_str()) == 0) && ok;
    }
  }
  return ok;
#else
  return setenv(key.c_str(), val.c_str(), /*overwrite=*/1) == 0;
#endif
}

bool SetNvidiaEnvValue(absl::string_view name, absl::string_view value) {
  absl::MutexLock lock(NvidiaEnvMutex());
  return SetNvidiaEnvValueLocked(name, value);
}

bool UnsetNvidiaEnvValueLocked(absl::string_view name) {
  if (name.empty()) {
    return false;
  }
  const std::string key(name);
#if defined(_WIN32)
  return SetNvidiaEnvValueLocked(key, "");
#else
  return unsetenv(key.c_str()) == 0;
#endif
}

bool UnsetNvidiaEnvValue(absl::string_view name) {
  absl::MutexLock lock(NvidiaEnvMutex());
  return UnsetNvidiaEnvValueLocked(name);
}

bool IsNvidiaCachePathSupported(absl::string_view path) {
#if defined(_WIN32)
  return !path.empty() && absl::c_all_of(path, absl::ascii_isascii);
#else
  return !path.empty();
#endif
}

absl::StatusOr<std::filesystem::path> EnsureSafeNvidiaCacheDir(
    const std::filesystem::path& dir_path) {
  if (dir_path.empty()) {
    return absl::InvalidArgumentError(
        "NVIDIA cache directory path must not be empty.");
  }
#if defined(_WIN32)
  std::error_code ec;
  std::filesystem::path target = dir_path;
  if (target.is_relative()) {
    target = std::filesystem::absolute(target, ec);
    if (ec || target.empty() || !target.is_absolute()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Failed to resolve absolute NVIDIA cache directory '",
          dir_path.string(), "': ", ec.message()));
    }
  }
  target = target.lexically_normal();
  std::filesystem::create_directories(target, ec);
  if (ec || !std::filesystem::is_directory(target, ec)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to create NVIDIA cache directory '",
                     target.string(), "': ", ec.message()));
  }
  return target;
#else
  std::string normalized = dir_path.string();
  while (normalized.size() > 1 && normalized.back() == '/') {
    normalized.pop_back();
  }
  if (normalized.empty()) {
    return absl::InvalidArgumentError(
        "NVIDIA cache directory path must not be empty.");
  }
  std::filesystem::path target(normalized);
  for (const auto& part : target) {
    if (part == "..") {
      return absl::InvalidArgumentError(absl::StrCat(
          "NVIDIA cache directory path must not contain '..': ", normalized));
    }
  }
  if (target.is_relative()) {
    std::error_code ec;
    const std::filesystem::path cwd = std::filesystem::current_path(ec);
    if (ec || cwd.empty() || !cwd.is_absolute()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Failed to resolve current working directory for relative NVIDIA "
          "cache path '",
          normalized, "': ", ec.message()));
    }
    target = cwd / target;
  }

  // Collect every path prefix so existing ancestors are validated against
  // untrusted symlinks, foreign ownership, and non-sticky group/other
  // writability, and missing intermediate and leaf directories are created with
  // mode 0700.
  std::vector<std::filesystem::path> prefixes;
  std::filesystem::path cur;
  for (const auto& part : target) {
    if (part.empty() || part == ".") {
      continue;
    }
    if (part == "..") {
      return absl::InvalidArgumentError(absl::StrCat(
          "NVIDIA cache directory path must not contain '..': ", normalized));
    }
    cur /= part;
    prefixes.push_back(cur);
  }
  if (prefixes.empty()) {
    prefixes.push_back(target);
  }

  const uid_t my_uid = geteuid();
  for (size_t i = 0; i < prefixes.size(); ++i) {
    const std::string prefix_str = prefixes[i].string();
    const bool is_leaf = (i + 1 == prefixes.size());
    struct stat st {};
    bool created_here = false;
    if (lstat(prefix_str.c_str(), &st) != 0) {
      if (errno != ENOENT) {
        const int err = errno;
        return absl::InvalidArgumentError(
            absl::StrCat("Failed to stat NVIDIA cache directory '", prefix_str,
                         "': ", std::strerror(err)));
      }
      if (mkdir(prefix_str.c_str(), 0700) != 0 && errno != EEXIST) {
        const int err = errno;
        return absl::InvalidArgumentError(
            absl::StrCat("Failed to create NVIDIA cache directory '",
                         prefix_str, "': ", std::strerror(err)));
      }
      created_here = true;
      if (lstat(prefix_str.c_str(), &st) != 0) {
        const int err = errno;
        return absl::InvalidArgumentError(
            absl::StrCat("Failed to stat NVIDIA cache directory '", prefix_str,
                         "': ", std::strerror(err)));
      }
    }

    if (S_ISLNK(st.st_mode)) {
      // Allow root-owned OS directory symlinks on ancestor components (such as
      // macOS `/var -> private/var` and `/tmp -> private/tmp`) when running
      // unprivileged and the symlink target is a safe root-owned directory.
      if (!is_leaf && !created_here && st.st_uid == 0 && my_uid != 0) {
        struct stat resolved_st {};
        if (stat(prefix_str.c_str(), &resolved_st) == 0 &&
            S_ISDIR(resolved_st.st_mode) && resolved_st.st_uid == 0 &&
            ((resolved_st.st_mode & (S_IWGRP | S_IWOTH)) == 0 ||
             (resolved_st.st_mode & S_ISVTX) != 0)) {
          continue;
        }
      }
      return absl::PermissionDeniedError(absl::StrCat(
          "Refusing symlink in NVIDIA cache directory path: ", prefix_str));
    }
    if (!S_ISDIR(st.st_mode)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "NVIDIA cache path exists and is not a directory: ", prefix_str));
    }
    if (is_leaf || created_here) {
      if (st.st_uid != my_uid) {
        return absl::PermissionDeniedError(absl::StrCat(
            "NVIDIA cache directory is not owned by the current user: ",
            prefix_str));
      }
      if ((st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
        return absl::PermissionDeniedError(absl::StrCat(
            "NVIDIA cache directory must not be group- or world-writable: ",
            prefix_str));
      }
    } else {
      // Existing ancestor directory: require ownership by the current user or
      // root, and refuse non-sticky group- or world-writable directories
      // (root-owned sticky directories such as `/tmp` with mode 01777 prevent
      // other users from replacing our subdirectories).
      if (st.st_uid != my_uid && st.st_uid != 0) {
        return absl::PermissionDeniedError(absl::StrCat(
            "NVIDIA cache parent directory is not owned by the current user or "
            "root: ",
            prefix_str));
      }
      if ((st.st_mode & (S_IWGRP | S_IWOTH)) != 0 &&
          (st.st_mode & S_ISVTX) == 0) {
        return absl::PermissionDeniedError(absl::StrCat(
            "NVIDIA cache parent directory must not be non-sticky group- or "
            "world-writable: ",
            prefix_str));
      }
    }
  }
  return prefixes.back();
#endif
}

bool IsManagedNvidiaCacheEnvValueLocked(absl::string_view name,
                                        absl::string_view current_value) {
  auto& values = ManagedCacheValues();
  auto it = values.find(std::string(name));
  return it != values.end() && it->second == current_value;
}

bool SetManagedNvidiaCacheEnvLocked(absl::string_view name,
                                    absl::string_view value) {
  if (!SetNvidiaEnvValueLocked(name, value)) {
    return false;
  }
  ManagedCacheValues()[std::string(name)] = std::string(value);
  return true;
}

void ForgetManagedNvidiaCacheEnvLocked(absl::string_view name) {
  ManagedCacheValues().erase(std::string(name));
}

void ClearManagedNvidiaCacheEnvLocked() {
  auto& values = ManagedCacheValues();
  for (const auto& [name, value] : values) {
    if (GetNvidiaEnvValueLocked(name) == value) {
      UnsetNvidiaEnvValueLocked(name);
    }
  }
  values.clear();
}

void ClearManagedNvidiaCacheEnv() {
  absl::MutexLock lock(NvidiaEnvMutex());
  ClearManagedNvidiaCacheEnvLocked();
}

void ClearOtherManagedNvidiaCacheEnvLocked(
    absl::Span<const absl::string_view> keep_names) {
  auto& values = ManagedCacheValues();
  std::vector<std::string> to_erase;
  for (const auto& [name, value] : values) {
    const bool keep = absl::c_any_of(
        keep_names, [&](absl::string_view kept) { return kept == name; });
    if (keep) {
      continue;
    }
    if (GetNvidiaEnvValueLocked(name) == value) {
      UnsetNvidiaEnvValueLocked(name);
    }
    to_erase.push_back(name);
  }
  for (const std::string& name : to_erase) {
    values.erase(name);
  }
}

}  // namespace litert::lm
