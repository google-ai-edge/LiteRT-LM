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

#include <filesystem>  // NOLINT
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <system_error>  // NOLINT
#include <type_traits>
#include <utility>

#if !defined(_WIN32)
#include <sys/stat.h>
#if defined(__APPLE__)
#include <unistd.h>
#endif
#endif

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "omni/base/model_cache.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/util/nvidia_cache_env.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni {
namespace {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

class ScopedTempDirRoot {
 public:
  explicit ScopedTempDirRoot(absl::string_view prefix) {
#if defined(__APPLE__)
    // On macOS/iOS Forge, ::testing::TempDir() lives under
    // /private/var/netboot, which is non-sticky group-writable and rejected by
    // ancestor checks. /private/tmp is root-owned with mode 01777 and avoids
    // the /tmp -> /private/tmp symlink mismatch with
    // std::filesystem::current_path().
    std::string tmpl = "/private/tmp/" + std::string(prefix) + "_XXXXXX";
    if (char* created = mkdtemp(tmpl.data()); created != nullptr) {
      chmod(created, 0700);
      root_ = std::filesystem::path(created);
      return;
    }
#endif
    root_ = (std::filesystem::path(::testing::TempDir()) / std::string(prefix))
                .lexically_normal();
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_);
#if !defined(_WIN32)
    chmod(root_.c_str(), 0700);
#endif
  }

  ~ScopedTempDirRoot() {
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
  }

  ScopedTempDirRoot(const ScopedTempDirRoot&) = delete;
  ScopedTempDirRoot& operator=(const ScopedTempDirRoot&) = delete;

  std::filesystem::path MakeSubdir(absl::string_view name) const {
    std::filesystem::path dir = root_ / std::string(name);
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
#if !defined(_WIN32)
    chmod(dir.c_str(), 0700);
#endif
    return dir;
  }

 private:
  std::filesystem::path root_;
};

std::optional<std::string> GetEnv(absl::string_view name) {
  return lm::GetNvidiaEnvValue(name);
}

void SetEnv(absl::string_view name, absl::string_view val) {
  lm::SetNvidiaEnvValue(name, val);
}

void UnsetEnv(absl::string_view name) { lm::UnsetNvidiaEnvValue(name); }

void RestoreEnv(absl::string_view name, const std::optional<std::string>& val) {
  if (val.has_value()) {
    SetEnv(name, *val);
  } else {
    UnsetEnv(name);
  }
}

TEST(NvidiaNpuTest, IsNvidiaNpuChecksBackendAndDispatchLibrary) {
  ScopedTempDirRoot temp_root("nvidia_npu_dispatch");
  const std::filesystem::path empty_dir = temp_root.MakeSubdir("empty");
  const std::filesystem::path nvidia_dir = temp_root.MakeSubdir("fake_lib");
  {
    std::ofstream out(nvidia_dir / "libLiteRtDispatch_Nvidia.so");
    ASSERT_TRUE(out.good());
  }

  EXPECT_FALSE(IsNvidiaNpu(lm::Backend::CPU, nvidia_dir.string()));
  EXPECT_FALSE(IsNvidiaNpu(lm::Backend::GPU, nvidia_dir.string()));
  EXPECT_FALSE(IsNvidiaNpu(lm::Backend::NPU, ""));
  EXPECT_FALSE(IsNvidiaNpu(lm::Backend::NPU, empty_dir.string()));
  EXPECT_TRUE(IsNvidiaNpu(lm::Backend::NPU, nvidia_dir.string()));
}

TEST(NvidiaNpuTest, ScopedEnvVarSetsOnlyWhenUnsetAndRestores) {
  constexpr absl::string_view kVar = "LITERT_OMNI_TEST_SCOPED_ENV_VAR";
  const auto orig = GetEnv(kVar);
  absl::Cleanup restore_orig = [&] { RestoreEnv(kVar, orig); };

  UnsetEnv(kVar);
  {
    ScopedEnvVar guard(kVar, "diffusion");
    EXPECT_TRUE(guard.was_applied());
    EXPECT_EQ(GetEnv(kVar), "diffusion");
  }
  EXPECT_EQ(GetEnv(kVar), std::nullopt);

#if !defined(_WIN32)
  // On POSIX, an empty value is treated as unset and restored to empty.
  // Windows `_putenv_s(k, "")` removes the variable instead of storing empty.
  SetEnv(kVar, "");
  {
    ScopedEnvVar guard(kVar, "diffusion");
    EXPECT_TRUE(guard.was_applied());
    EXPECT_EQ(GetEnv(kVar), "diffusion");
  }
  EXPECT_EQ(GetEnv(kVar), "");
#endif

  // Existing non-empty value is never overwritten.
  SetEnv(kVar, "all");
  {
    ScopedEnvVar guard(kVar, "diffusion");
    EXPECT_FALSE(guard.was_applied());
    EXPECT_EQ(GetEnv(kVar), "all");
  }
  EXPECT_EQ(GetEnv(kVar), "all");

  static_assert(!std::is_copy_assignable_v<ScopedEnvVar>);
  static_assert(!std::is_move_assignable_v<ScopedEnvVar>);

  // Move semantics transfer ownership without double-restoring when the
  // moved-from object is destroyed ahead of the moved-to guard.
  UnsetEnv(kVar);
  {
    std::optional<ScopedEnvVar> moved;
    {
      ScopedEnvVar outer(kVar, "moved_val");
      moved.emplace(std::move(outer));
    }
    EXPECT_TRUE(moved->was_applied());
    EXPECT_EQ(GetEnv(kVar), "moved_val");
  }
  EXPECT_EQ(GetEnv(kVar), std::nullopt);

  // Out-of-order destruction of overlapping guards preserves the active value
  // until the last overlapping guard exits, then restores the original state.
  UnsetEnv(kVar);
  {
    auto first = std::make_unique<ScopedEnvVar>(kVar, "diffusion");
    EXPECT_TRUE(first->was_applied());
    auto second = std::make_unique<ScopedEnvVar>(kVar, "diffusion");
    EXPECT_FALSE(second->was_applied());
    EXPECT_EQ(GetEnv(kVar), "diffusion");
    first.reset();
    EXPECT_EQ(GetEnv(kVar), "diffusion");
    second.reset();
    EXPECT_EQ(GetEnv(kVar), std::nullopt);
  }

  // CreateWhileHoldingLock works while caller holds lm::NvidiaEnvMutex().
  UnsetEnv(kVar);
  {
    absl::MutexLock lock(lm::NvidiaEnvMutex());
    auto locked_guard = ScopedEnvVar::CreateWhileHoldingLock(kVar, "diffusion");
    EXPECT_TRUE(locked_guard.was_applied());
    EXPECT_EQ(lm::GetNvidiaEnvValueLocked(kVar), "diffusion");
  }
  EXPECT_EQ(GetEnv(kVar), std::nullopt);
}

TEST(NvidiaNpuTest, SetNvidiaCacheEnvIfUnsetCreatesDirsAndRespectsOverrides) {
  const auto orig_aot_model = GetEnv(lm::kNvidiaAotModelPathEnvVar);
  const auto orig_aot = GetEnv(kNvidiaAotCacheDirEnvVar);
  const auto orig_rt = GetEnv(kNvidiaRuntimeCacheDirEnvVar);
  const auto orig_legacy_rt = GetEnv(lm::kNvidiaLegacyRuntimeCacheDirEnvVar);
  const auto orig_cuda = GetEnv(kNvidiaCudaCachePathEnvVar);
  absl::Cleanup restore = [&] {
    lm::ClearManagedNvidiaCacheEnv();
    RestoreEnv(lm::kNvidiaAotModelPathEnvVar, orig_aot_model);
    RestoreEnv(kNvidiaAotCacheDirEnvVar, orig_aot);
    RestoreEnv(kNvidiaRuntimeCacheDirEnvVar, orig_rt);
    RestoreEnv(lm::kNvidiaLegacyRuntimeCacheDirEnvVar, orig_legacy_rt);
    RestoreEnv(kNvidiaCudaCachePathEnvVar, orig_cuda);
  };

  lm::ClearManagedNvidiaCacheEnv();
  UnsetEnv(lm::kNvidiaAotModelPathEnvVar);
  UnsetEnv(kNvidiaAotCacheDirEnvVar);
  UnsetEnv(kNvidiaRuntimeCacheDirEnvVar);
  UnsetEnv(lm::kNvidiaLegacyRuntimeCacheDirEnvVar);
  UnsetEnv(kNvidiaCudaCachePathEnvVar);

  // Empty and :nocache are no-ops when nothing is managed.
  ASSERT_OK(SetNvidiaCacheEnvIfUnset(""));
  ASSERT_OK(SetNvidiaCacheEnvIfUnset(kNoCacheDir));
  EXPECT_EQ(GetEnv(kNvidiaAotCacheDirEnvVar), std::nullopt);
  EXPECT_EQ(GetEnv(kNvidiaRuntimeCacheDirEnvVar), std::nullopt);
  EXPECT_EQ(GetEnv(kNvidiaCudaCachePathEnvVar), std::nullopt);

  ScopedTempDirRoot temp_root("nvidia_npu_cache_test");
  const std::filesystem::path cache_dir =
      temp_root.MakeSubdir("nvidia_npu_cache");
  ASSERT_OK(SetNvidiaCacheEnvIfUnset(cache_dir.string()));
  const std::filesystem::path expected_aot = cache_dir / "nvidia" / "aot";
  const std::filesystem::path expected_rt = cache_dir / "nvidia" / "runtime";
  const std::filesystem::path expected_cuda = cache_dir / "nvidia" / "cuda";
  EXPECT_EQ(GetEnv(kNvidiaAotCacheDirEnvVar), expected_aot.string());
  EXPECT_EQ(GetEnv(kNvidiaRuntimeCacheDirEnvVar), expected_rt.string());
  EXPECT_EQ(GetEnv(kNvidiaCudaCachePathEnvVar), expected_cuda.string());
  EXPECT_TRUE(std::filesystem::is_directory(expected_aot));
  EXPECT_TRUE(std::filesystem::is_directory(expected_rt));
  EXPECT_TRUE(std::filesystem::is_directory(expected_cuda));

  // A-then-B: a subsequent call with a new cache_dir replaces managed values.
  const std::filesystem::path cache_dir_b =
      temp_root.MakeSubdir("nvidia_npu_cache_b");
  ASSERT_OK(SetNvidiaCacheEnvIfUnset(cache_dir_b.string()));
  const std::filesystem::path expected_aot_b = cache_dir_b / "nvidia" / "aot";
  const std::filesystem::path expected_rt_b =
      cache_dir_b / "nvidia" / "runtime";
  const std::filesystem::path expected_cuda_b = cache_dir_b / "nvidia" / "cuda";
  EXPECT_EQ(GetEnv(kNvidiaAotCacheDirEnvVar), expected_aot_b.string());
  EXPECT_EQ(GetEnv(kNvidiaRuntimeCacheDirEnvVar), expected_rt_b.string());
  EXPECT_EQ(GetEnv(kNvidiaCudaCachePathEnvVar), expected_cuda_b.string());
  EXPECT_TRUE(std::filesystem::is_directory(expected_aot_b));
  EXPECT_TRUE(std::filesystem::is_directory(expected_rt_b));
  EXPECT_TRUE(std::filesystem::is_directory(expected_cuda_b));

  // :nocache clears managed vars while preserving caller-provided overrides.
  SetEnv(kNvidiaCudaCachePathEnvVar, "/custom/cuda_keep");
  ASSERT_OK(SetNvidiaCacheEnvIfUnset(kNoCacheDir));
  EXPECT_EQ(GetEnv(kNvidiaAotCacheDirEnvVar), std::nullopt);
  EXPECT_EQ(GetEnv(kNvidiaRuntimeCacheDirEnvVar), std::nullopt);
  EXPECT_EQ(GetEnv(kNvidiaCudaCachePathEnvVar), "/custom/cuda_keep");

  // Re-establish managed values and verify shared ownership with LLM-managed
  // LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH: Omni replaces shared managed dirs
  // and clears stale LLM-only managed vars.
  UnsetEnv(kNvidiaCudaCachePathEnvVar);
  {
    absl::MutexLock lock(lm::NvidiaEnvMutex());
    ASSERT_TRUE(lm::SetManagedNvidiaCacheEnvLocked(
        lm::kNvidiaAotModelPathEnvVar, "/llm/model.litertlm"));
    ASSERT_TRUE(lm::SetManagedNvidiaCacheEnvLocked(kNvidiaAotCacheDirEnvVar,
                                                   "/llm/aot"));
    ASSERT_TRUE(lm::SetManagedNvidiaCacheEnvLocked(kNvidiaRuntimeCacheDirEnvVar,
                                                   "/llm/rt"));
  }
  ASSERT_OK(SetNvidiaCacheEnvIfUnset(cache_dir.string()));
  EXPECT_EQ(GetEnv(lm::kNvidiaAotModelPathEnvVar), std::nullopt);
  EXPECT_EQ(GetEnv(kNvidiaAotCacheDirEnvVar), expected_aot.string());
  EXPECT_EQ(GetEnv(kNvidiaRuntimeCacheDirEnvVar), expected_rt.string());
  EXPECT_EQ(GetEnv(kNvidiaCudaCachePathEnvVar), expected_cuda.string());

  // Caller-set legacy LITERT_NVIDIA_TENSORRT_RUNTIME_CACHE_DIR is respected
  // and clears any previously managed LITERT_NVIDIA_DISPATCH_RUNTIME_CACHE_DIR.
  SetEnv(lm::kNvidiaLegacyRuntimeCacheDirEnvVar, "/legacy/rt");
  ASSERT_OK(SetNvidiaCacheEnvIfUnset(cache_dir_b.string()));
  EXPECT_EQ(GetEnv(lm::kNvidiaLegacyRuntimeCacheDirEnvVar), "/legacy/rt");
  EXPECT_EQ(GetEnv(kNvidiaRuntimeCacheDirEnvVar), std::nullopt);
  EXPECT_EQ(GetEnv(kNvidiaAotCacheDirEnvVar), expected_aot_b.string());
  UnsetEnv(lm::kNvidiaLegacyRuntimeCacheDirEnvVar);

  // Existing user-provided env vars are preserved while managed vars update.
  const std::filesystem::path other_cache =
      temp_root.MakeSubdir("nvidia_npu_cache_2");
  SetEnv(kNvidiaAotCacheDirEnvVar, "/custom/aot");
  SetEnv(kNvidiaCudaCachePathEnvVar, "/custom/cuda");
  ASSERT_OK(SetNvidiaCacheEnvIfUnset(other_cache.string()));
  EXPECT_EQ(GetEnv(kNvidiaAotCacheDirEnvVar), "/custom/aot");
  EXPECT_EQ(GetEnv(kNvidiaRuntimeCacheDirEnvVar),
            (other_cache / "nvidia" / "runtime").string());
  EXPECT_EQ(GetEnv(kNvidiaCudaCachePathEnvVar), "/custom/cuda");
  EXPECT_FALSE(std::filesystem::exists(other_cache / "nvidia" / "aot"));
  EXPECT_FALSE(std::filesystem::exists(other_cache / "nvidia" / "cuda"));

  // Regular file blocking directory creation returns InvalidArgument.
  const std::filesystem::path blocking_file =
      temp_root.MakeSubdir("nvidia_npu_block") / "not_a_dir";
  {
    std::ofstream out(blocking_file);
    ASSERT_TRUE(out.good());
  }
  UnsetEnv(kNvidiaAotCacheDirEnvVar);
  EXPECT_THAT(SetNvidiaCacheEnvIfUnset(blocking_file.string()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Atomicity: if `cuda` fails directory creation while `aot` and `runtime`
  // succeed, none of the three env vars change from their prior values.
  UnsetEnv(kNvidiaCudaCachePathEnvVar);
  ASSERT_OK(SetNvidiaCacheEnvIfUnset(cache_dir.string()));
  const std::filesystem::path partial_bad =
      temp_root.MakeSubdir("nvidia_npu_partial");
  ASSERT_OK(lm::EnsureSafeNvidiaCacheDir(partial_bad / "nvidia"));
  {
    std::ofstream out(partial_bad / "nvidia" / "cuda");
    ASSERT_TRUE(out.good());
  }
  EXPECT_THAT(SetNvidiaCacheEnvIfUnset(partial_bad.string()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(GetEnv(kNvidiaAotCacheDirEnvVar), expected_aot.string());
  EXPECT_EQ(GetEnv(kNvidiaRuntimeCacheDirEnvVar), expected_rt.string());
  EXPECT_EQ(GetEnv(kNvidiaCudaCachePathEnvVar), expected_cuda.string());

#if !defined(_WIN32)
  // Symlink or group/world-writable cache directory is rejected on POSIX.
  const std::filesystem::path symlink_root =
      temp_root.MakeSubdir("nvidia_npu_symlink");
  const std::filesystem::path real_target =
      temp_root.MakeSubdir("nvidia_npu_target");
  std::filesystem::create_directory_symlink(real_target,
                                            symlink_root / "nvidia");
  EXPECT_THAT(SetNvidiaCacheEnvIfUnset(symlink_root.string()),
              StatusIs(absl::StatusCode::kPermissionDenied));
  EXPECT_EQ(GetEnv(kNvidiaAotCacheDirEnvVar), expected_aot.string());

  const std::filesystem::path bad_mode_root =
      temp_root.MakeSubdir("nvidia_npu_world_write");
  std::filesystem::create_directories(bad_mode_root / "nvidia");
  ASSERT_EQ(chmod((bad_mode_root / "nvidia").c_str(), 0777), 0);
  EXPECT_THAT(SetNvidiaCacheEnvIfUnset(bad_mode_root.string()),
              StatusIs(absl::StatusCode::kPermissionDenied));
  EXPECT_EQ(GetEnv(kNvidiaAotCacheDirEnvVar), expected_aot.string());
#endif

  // Relative cache_dir exports validated absolute paths to process-global env
  // vars so later cwd changes cannot redirect caches.
  const std::filesystem::path rel_cwd =
      temp_root.MakeSubdir("nvidia_npu_rel_cwd");
  const std::filesystem::path orig_cwd = std::filesystem::current_path();
  absl::Cleanup restore_cwd = [&] {
    std::error_code ec;
    std::filesystem::current_path(orig_cwd, ec);
  };
  std::filesystem::current_path(rel_cwd);
  ASSERT_OK(SetNvidiaCacheEnvIfUnset("rel_cache"));
  const std::filesystem::path expected_rel_root =
      rel_cwd / "rel_cache" / "nvidia";
  EXPECT_EQ(GetEnv(kNvidiaAotCacheDirEnvVar),
            (expected_rel_root / "aot").string());
  EXPECT_EQ(GetEnv(kNvidiaRuntimeCacheDirEnvVar),
            (expected_rel_root / "runtime").string());
  EXPECT_EQ(GetEnv(kNvidiaCudaCachePathEnvVar),
            (expected_rel_root / "cuda").string());
}

TEST(NvidiaNpuTest, DeviceResidentSwitchDefaultsOnAndHonoursZero) {
  const auto orig = GetEnv(kNvidiaOmniDeviceResidentEnvVar);
  absl::Cleanup restore = [&] {
    RestoreEnv(kNvidiaOmniDeviceResidentEnvVar, orig);
  };

  UnsetEnv(kNvidiaOmniDeviceResidentEnvVar);
  EXPECT_TRUE(IsNvidiaOmniDeviceResidentEnabled());

  SetEnv(kNvidiaOmniDeviceResidentEnvVar, "");
  EXPECT_TRUE(IsNvidiaOmniDeviceResidentEnabled());

  SetEnv(kNvidiaOmniDeviceResidentEnvVar, "   ");
  EXPECT_TRUE(IsNvidiaOmniDeviceResidentEnabled());

  SetEnv(kNvidiaOmniDeviceResidentEnvVar, "1");
  EXPECT_TRUE(IsNvidiaOmniDeviceResidentEnabled());

  SetEnv(kNvidiaOmniDeviceResidentEnvVar, "0");
  EXPECT_FALSE(IsNvidiaOmniDeviceResidentEnabled());

  SetEnv(kNvidiaOmniDeviceResidentEnvVar, " 0 ");
  EXPECT_FALSE(IsNvidiaOmniDeviceResidentEnabled());

  SetEnv(kNvidiaOmniDeviceResidentEnvVar, "false");
  EXPECT_FALSE(IsNvidiaOmniDeviceResidentEnabled());

  SetEnv(kNvidiaOmniDeviceResidentEnvVar, "FALSE");
  EXPECT_FALSE(IsNvidiaOmniDeviceResidentEnabled());

  SetEnv(kNvidiaOmniDeviceResidentEnvVar, "  FaLsE \t");
  EXPECT_FALSE(IsNvidiaOmniDeviceResidentEnabled());
}

TEST(NvidiaNpuTest, ScopedEnvVarOverwriteRestoresCallerValueAndUnset) {
  constexpr absl::string_view kVar = "LITERT_OMNI_TEST_SCOPED_OVERWRITE";
  const auto orig = GetEnv(kVar);
  absl::Cleanup restore_orig = [&] { RestoreEnv(kVar, orig); };

  // Unset -> overwrite=true sets value and restores to unset.
  UnsetEnv(kVar);
  {
    ScopedEnvVar guard(kVar, "bf16", /*overwrite=*/true);
    EXPECT_TRUE(guard.was_applied());
    EXPECT_EQ(GetEnv(kVar), "bf16");
  }
  EXPECT_EQ(GetEnv(kVar), std::nullopt);

  // Caller-set non-empty value -> overwrite=true replaces and restores to
  // itself.
  SetEnv(kVar, "caller_value");
  {
    ScopedEnvVar guard(kVar, "bf16", /*overwrite=*/true);
    EXPECT_TRUE(guard.was_applied());
    EXPECT_EQ(GetEnv(kVar), "bf16");
  }
  EXPECT_EQ(GetEnv(kVar), "caller_value");

  // Overwriting with empty value restores the prior caller value.
  {
    ScopedEnvVar guard(kVar, "", /*overwrite=*/true);
    EXPECT_TRUE(guard.was_applied());
#if defined(_WIN32)
    EXPECT_EQ(GetEnv(kVar), std::nullopt);
#else
    EXPECT_EQ(GetEnv(kVar), "");
#endif
  }
  EXPECT_EQ(GetEnv(kVar), "caller_value");

  // Move transfers ownership and restores caller value once.
  {
    std::optional<ScopedEnvVar> moved;
    {
      ScopedEnvVar outer(kVar, "moved_stage_val", /*overwrite=*/true);
      moved.emplace(std::move(outer));
    }
    EXPECT_TRUE(moved->was_applied());
    EXPECT_EQ(GetEnv(kVar), "moved_stage_val");
  }
  EXPECT_EQ(GetEnv(kVar), "caller_value");

  // Out-of-order destruction of overlapping overwrite=true guards preserves
  // the newer guard's value until exit, then restores the caller baseline.
  {
    auto first = std::make_unique<ScopedEnvVar>(kVar, "first",
                                                /*overwrite=*/true);
    auto second = std::make_unique<ScopedEnvVar>(kVar, "second",
                                                 /*overwrite=*/true);
    EXPECT_EQ(GetEnv(kVar), "second");
    first.reset();
    EXPECT_EQ(GetEnv(kVar), "second");
    second.reset();
    EXPECT_EQ(GetEnv(kVar), "caller_value");
  }
}

TEST(NvidiaNpuTest, ParseNvidiaOmniStageEnvValidCasesAndLastWins) {
  ASSERT_OK_AND_ASSIGN(auto empty, ParseNvidiaOmniStageEnv(""));
  EXPECT_TRUE(empty.empty());

  ASSERT_OK_AND_ASSIGN(
      auto parsed,
      ParseNvidiaOmniStageEnv(
          "dit:LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS=bf16;"
          "vae:LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS=1;"
          "textenc:LITERT_NVIDIA_TENSORRT_DISABLE_OPS=CONV_2D,PAD;"
          "dit:LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS=fp16;"
          "dit:LITERT_NVIDIA_TENSORRT_CUSTOM_KV=k=v;"
          "vae:LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV="));
  EXPECT_THAT(
      parsed,
      UnorderedElementsAre(
          Pair("textenc",
               UnorderedElementsAre(
                   Pair("LITERT_NVIDIA_TENSORRT_DISABLE_OPS", "CONV_2D,PAD"))),
          Pair("dit",
               UnorderedElementsAre(
                   Pair("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "fp16"),
                   Pair("LITERT_NVIDIA_TENSORRT_CUSTOM_KV", "k=v"))),
          Pair("vae",
               UnorderedElementsAre(
                   Pair("LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS", "1"),
                   Pair("LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV", "")))));
}

TEST(NvidiaNpuTest, ParseNvidiaOmniStageEnvRejectsMalformedAndNonTensorRtVars) {
  // Unknown or mis-cased stages.
  EXPECT_THAT(
      ParseNvidiaOmniStageEnv("encoder:LITERT_NVIDIA_TENSORRT_FOO=1"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV"),
                     HasSubstr("encoder"))));
  EXPECT_THAT(
      ParseNvidiaOmniStageEnv("DIT:LITERT_NVIDIA_TENSORRT_FOO=1"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV"),
                     HasSubstr("DIT"))));
  EXPECT_THAT(
      ParseNvidiaOmniStageEnv(":LITERT_NVIDIA_TENSORRT_FOO=1"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV")));

  // Missing separators or empty segments.
  EXPECT_THAT(ParseNvidiaOmniStageEnv("dit_LITERT_NVIDIA_TENSORRT_FOO=1"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV")));
  EXPECT_THAT(ParseNvidiaOmniStageEnv("dit:LITERT_NVIDIA_TENSORRT_FOO"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV")));
  EXPECT_THAT(ParseNvidiaOmniStageEnv(";"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV")));
  EXPECT_THAT(
      ParseNvidiaOmniStageEnv("dit:LITERT_NVIDIA_TENSORRT_FOO=1;"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV")));
  EXPECT_THAT(
      ParseNvidiaOmniStageEnv(
          "dit:LITERT_NVIDIA_TENSORRT_FOO=1;;vae:LITERT_NVIDIA_TENSORRT_BAR=1"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV")));

  // Dispatch variables are rejected with an explicit explanation.
  EXPECT_THAT(
      ParseNvidiaOmniStageEnv("dit:LITERT_NVIDIA_DISPATCH_CUDA_GRAPH=0"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV"),
                     HasSubstr("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH"),
                     HasSubstr("LITERT_NVIDIA_TENSORRT_"))));

  // Other non-TensorRT prefixes, empty suffix, and invalid characters.
  EXPECT_THAT(
      ParseNvidiaOmniStageEnv("dit:PATH=/tmp"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV"),
                     HasSubstr("LITERT_NVIDIA_TENSORRT_"))));
  EXPECT_THAT(
      ParseNvidiaOmniStageEnv("vae:LITERT_NVIDIA_OMNI_DEVICE_RESIDENT=0"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV")));
  EXPECT_THAT(
      ParseNvidiaOmniStageEnv("dit:LITERT_NVIDIA_TENSORRT_=1"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV")));
  EXPECT_THAT(
      ParseNvidiaOmniStageEnv("dit:LITERT_NVIDIA_TENSORRT_BAD-VAR=1"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV")));
  // Lowercase suffixes are rejected so Windows case-insensitive env vars
  // cannot alias or bypass per-stage restrictions.
  EXPECT_THAT(
      ParseNvidiaOmniStageEnv("dit:LITERT_NVIDIA_TENSORRT_foo=1"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV")));
  EXPECT_THAT(
      ParseNvidiaOmniStageEnv(
          "textenc:LITERT_NVIDIA_TENSORRT_diffusion_narrow_products=int8"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV")));
}

TEST(NvidiaNpuTest, ParseNvidiaOmniStageEnvRejectsNarrowProductsOnTextenc) {
  for (const absl::string_view spec :
       {"textenc:LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS=int8",
        "textenc:LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS=fp8",
        "textenc:LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS=",
        "dit:LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS=int8;"
        "textenc:LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS=int8"}) {
    EXPECT_THAT(
        ParseNvidiaOmniStageEnv(spec),
        StatusIs(
            absl::StatusCode::kInvalidArgument,
            AllOf(HasSubstr("LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS"),
                  HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV"),
                  HasSubstr("textenc"))));
  }

  // Allowed on `dit`.
  ASSERT_OK_AND_ASSIGN(
      auto dit_int8,
      ParseNvidiaOmniStageEnv(
          "dit:LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS=int8"));
  EXPECT_THAT(dit_int8,
              UnorderedElementsAre(Pair(
                  "dit", UnorderedElementsAre(Pair(
                             "LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS",
                             "int8")))));

  ASSERT_OK_AND_ASSIGN(
      auto dit_fp8,
      ParseNvidiaOmniStageEnv(
          "dit:LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS=fp8"));
  EXPECT_THAT(dit_fp8,
              UnorderedElementsAre(Pair(
                  "dit", UnorderedElementsAre(Pair(
                             "LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS",
                             "fp8")))));
}

TEST(NvidiaNpuTest, MatchT2iNpuStageForResourceCoversFlux2BonsaiAndFlux3) {
  EXPECT_EQ(MatchT2iNpuStageForResource("flux2_textenc"), "textenc");
  EXPECT_EQ(MatchT2iNpuStageForResource("flux2_textenc_0"), "textenc");
  EXPECT_EQ(MatchT2iNpuStageForResource("flux2_textenc_2"), "textenc");
  EXPECT_EQ(MatchT2iNpuStageForResource("text_encoder_0"), "textenc");
  EXPECT_EQ(MatchT2iNpuStageForResource("text_encoder_7"), "textenc");

  EXPECT_EQ(MatchT2iNpuStageForResource("flux2_dit"), "dit");
  EXPECT_EQ(MatchT2iNpuStageForResource("flux2_dit_initial"), "dit");
  EXPECT_EQ(MatchT2iNpuStageForResource("flux2_dit_double_0"), "dit");
  EXPECT_EQ(MatchT2iNpuStageForResource("flux2_dit_single_3"), "dit");
  EXPECT_EQ(MatchT2iNpuStageForResource("flux2_dit_final"), "dit");
  EXPECT_EQ(MatchT2iNpuStageForResource("dit_initial"), "dit");
  EXPECT_EQ(MatchT2iNpuStageForResource("dit_txt_mode_0"), "dit");
  EXPECT_EQ(MatchT2iNpuStageForResource("dit_img_mode_1"), "dit");
  EXPECT_EQ(MatchT2iNpuStageForResource("dit_single_block_9"), "dit");
  EXPECT_EQ(MatchT2iNpuStageForResource("dit_final"), "dit");

  EXPECT_EQ(MatchT2iNpuStageForResource("flux2_vae"), "vae");
  EXPECT_EQ(MatchT2iNpuStageForResource("vae_decoder"), "vae");

  EXPECT_EQ(MatchT2iNpuStageForResource(""), std::nullopt);
  EXPECT_EQ(MatchT2iNpuStageForResource("audio_encoder"), std::nullopt);
  EXPECT_EQ(MatchT2iNpuStageForResource("flux2_other"), std::nullopt);
  EXPECT_EQ(MatchT2iNpuStageForResource("dit2"), std::nullopt);
}

}  // namespace
}  // namespace litert::omni
