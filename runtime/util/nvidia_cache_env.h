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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_NVIDIA_CACHE_ENV_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_NVIDIA_CACHE_ENV_H_

#include <filesystem>  // NOLINT: Required for cache directory validation.
#include <optional>
#include <string>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::lm {

// Environment variables read by NVIDIA's TensorRT-RTX compiler plugin,
// dispatch library, and CUDA driver for engine/JIT cache locations.
inline constexpr absl::string_view kNvidiaAotModelPathEnvVar =
    "LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH";
inline constexpr absl::string_view kNvidiaAotCacheDirEnvVar =
    "LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR";
inline constexpr absl::string_view kNvidiaRuntimeCacheDirEnvVar =
    "LITERT_NVIDIA_DISPATCH_RUNTIME_CACHE_DIR";
inline constexpr absl::string_view kNvidiaLegacyRuntimeCacheDirEnvVar =
    "LITERT_NVIDIA_TENSORRT_RUNTIME_CACHE_DIR";
inline constexpr absl::string_view kNvidiaLegacyAotModelPathEnvVar = "G4MODEL";
inline constexpr absl::string_view kNvidiaCudaCachePathEnvVar =
    "CUDA_CACHE_PATH";

// Process-wide mutex shared by all LiteRT-LM / Omni helpers that read or mutate
// NVIDIA cache and compilation environment variables.
//
// Note: POSIX `setenv`/`unsetenv` cannot synchronize with arbitrary third-party
// threads calling `std::getenv` outside this mutex. Callers should avoid
// concurrent unrelated environment mutation while loading NVIDIA models.
absl::Mutex& NvidiaEnvMutex();

// Reads environment variable `name`, or returns `std::nullopt` if unset (or
// empty on Windows where `GetEnvironmentVariableA` cannot distinguish empty
// from unset). On Windows, reads via `GetEnvironmentVariableA` so values set
// through `ucrtbase.dll` (e.g., Python) or Win32 APIs are observed.
// Acquires `NvidiaEnvMutex()`.
std::optional<std::string> GetNvidiaEnvValue(absl::string_view name)
    ABSL_LOCKS_EXCLUDED(NvidiaEnvMutex());

// Like `GetNvidiaEnvValue`, for callers already holding `NvidiaEnvMutex()`.
std::optional<std::string> GetNvidiaEnvValueLocked(absl::string_view name)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(NvidiaEnvMutex());

// Sets environment variable `name` to `value`. On Windows, writes to both the
// local CRT (`_putenv_s`) and `ucrtbase.dll`'s `_putenv_s` when loaded so
// NVIDIA's DLLs observe the update. Returns true on success.
// Note: on Windows, passing an empty `value` unsets `name`.
// Acquires `NvidiaEnvMutex()`.
bool SetNvidiaEnvValue(absl::string_view name, absl::string_view value)
    ABSL_LOCKS_EXCLUDED(NvidiaEnvMutex());

// Like `SetNvidiaEnvValue`, for callers already holding `NvidiaEnvMutex()`.
bool SetNvidiaEnvValueLocked(absl::string_view name, absl::string_view value)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(NvidiaEnvMutex());

// Removes environment variable `name`. On Windows, clears it in both the local
// CRT and `ucrtbase.dll` when loaded. Returns true on success.
// Acquires `NvidiaEnvMutex()`.
bool UnsetNvidiaEnvValue(absl::string_view name)
    ABSL_LOCKS_EXCLUDED(NvidiaEnvMutex());

// Like `UnsetNvidiaEnvValue`, for callers already holding `NvidiaEnvMutex()`.
bool UnsetNvidiaEnvValueLocked(absl::string_view name)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(NvidiaEnvMutex());

// Returns whether `path` can be passed to NVIDIA's TensorRT-RTX libraries via
// environment variables on the current platform. On Windows, NVIDIA's libraries
// interpret paths in the process ANSI code page while LiteRT-LM paths are
// UTF-8, so only ASCII paths are supported.
bool IsNvidiaCachePathSupported(absl::string_view path);

// Ensures `dir_path` exists as a safe directory for NVIDIA caches and returns
// the validated, normalized absolute path. On POSIX, strips trailing
// separators, rejects `..`, resolves relative paths against the current
// working directory, validates existing ancestor directories against untrusted
// symlinks, foreign ownership, and non-sticky group/other write permissions,
// creates missing intermediate and leaf directories with mode `0700`, and
// verifies via `lstat` that `dir_path` is a real directory owned by the current
// effective user with no group or other write bits.
absl::StatusOr<std::filesystem::path> EnsureSafeNvidiaCacheDir(
    const std::filesystem::path& dir_path);

// Returns true if `name` is currently managed by LiteRT-LM / Omni with exact
// value `current_value`.
bool IsManagedNvidiaCacheEnvValueLocked(absl::string_view name,
                                        absl::string_view current_value)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(NvidiaEnvMutex());

// Sets `name` to `value` and records it in the shared process-wide managed
// cache-env table only if `SetNvidiaEnvValueLocked` succeeds.
bool SetManagedNvidiaCacheEnvLocked(absl::string_view name,
                                    absl::string_view value)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(NvidiaEnvMutex());

// Removes `name` from the shared managed table without modifying the process
// environment (e.g., when a caller override has taken over `name`).
void ForgetManagedNvidiaCacheEnvLocked(absl::string_view name)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(NvidiaEnvMutex());

// Unsets every variable in the shared managed table whose current environment
// value still matches what LiteRT-LM / Omni wrote, and clears the table.
// Variables modified externally by the caller are preserved.
void ClearManagedNvidiaCacheEnvLocked()
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(NvidiaEnvMutex());

// Acquires `NvidiaEnvMutex()` and calls `ClearManagedNvidiaCacheEnvLocked()`.
void ClearManagedNvidiaCacheEnv() ABSL_LOCKS_EXCLUDED(NvidiaEnvMutex());

// Like `ClearManagedNvidiaCacheEnvLocked()`, except variables listed in
// `keep_names` remain untouched in the environment and table.
void ClearOtherManagedNvidiaCacheEnvLocked(
    absl::Span<const absl::string_view> keep_names)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(NvidiaEnvMutex());

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_NVIDIA_CACHE_ENV_H_
