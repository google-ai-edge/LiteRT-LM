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

#include <filesystem>  // NOLINT
#include <fstream>
#include <optional>
#include <string>
#include <system_error>  // NOLINT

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
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::absl_testing::StatusIs;

std::filesystem::path MakeTempDir(absl::string_view name) {
#if defined(__APPLE__)
  // On macOS/iOS Forge, ::testing::TempDir() lives under /private/var/netboot,
  // which is non-sticky group-writable and rejected by ancestor checks.
  // /private/tmp is root-owned with mode 01777 and avoids the /tmp ->
  // /private/tmp symlink mismatch with std::filesystem::current_path().
  std::string tmpl = "/private/tmp/" + std::string(name) + "_XXXXXX";
  if (char* created = mkdtemp(tmpl.data()); created != nullptr) {
    chmod(created, 0700);
    return std::filesystem::path(created);
  }
#endif
  std::filesystem::path dir =
      (std::filesystem::path(::testing::TempDir()) / std::string(name))
          .lexically_normal();
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
#if !defined(_WIN32)
  chmod(dir.c_str(), 0700);
#endif
  return dir;
}

TEST(NvidiaCacheEnvTest, ManagedValuesClearAndPreserveCallerOverrides) {
  constexpr absl::string_view kVarA = "LITERT_TEST_MANAGED_NVIDIA_VAR_A";
  constexpr absl::string_view kVarB = "LITERT_TEST_MANAGED_NVIDIA_VAR_B";
  const auto orig_a = GetNvidiaEnvValue(kVarA);
  const auto orig_b = GetNvidiaEnvValue(kVarB);
  absl::Cleanup restore = [&] {
    ClearManagedNvidiaCacheEnv();
    if (orig_a.has_value()) {
      SetNvidiaEnvValue(kVarA, *orig_a);
    } else {
      UnsetNvidiaEnvValue(kVarA);
    }
    if (orig_b.has_value()) {
      SetNvidiaEnvValue(kVarB, *orig_b);
    } else {
      UnsetNvidiaEnvValue(kVarB);
    }
  };

  UnsetNvidiaEnvValue(kVarA);
  UnsetNvidiaEnvValue(kVarB);

  {
    absl::MutexLock lock(NvidiaEnvMutex());
    ASSERT_TRUE(SetManagedNvidiaCacheEnvLocked(kVarA, "val_a"));
    ASSERT_TRUE(SetManagedNvidiaCacheEnvLocked(kVarB, "val_b"));
    EXPECT_TRUE(IsManagedNvidiaCacheEnvValueLocked(kVarA, "val_a"));
    EXPECT_FALSE(IsManagedNvidiaCacheEnvValueLocked(kVarA, "other"));
  }
  EXPECT_EQ(GetNvidiaEnvValue(kVarA), "val_a");
  EXPECT_EQ(GetNvidiaEnvValue(kVarB), "val_b");

  // External caller override on kVarB is preserved on clear.
  ASSERT_TRUE(SetNvidiaEnvValue(kVarB, "caller_b"));
  {
    absl::MutexLock lock(NvidiaEnvMutex());
    ClearOtherManagedNvidiaCacheEnvLocked({kVarA});
  }
  EXPECT_EQ(GetNvidiaEnvValue(kVarA), "val_a");
  EXPECT_EQ(GetNvidiaEnvValue(kVarB), "caller_b");

  ClearManagedNvidiaCacheEnv();
  EXPECT_EQ(GetNvidiaEnvValue(kVarA), std::nullopt);
  EXPECT_EQ(GetNvidiaEnvValue(kVarB), "caller_b");
}

TEST(NvidiaCacheEnvTest, EnsureSafeNvidiaCacheDirValidatesPath) {
  const std::filesystem::path root = MakeTempDir("nvidia_cache_env_safe");
  absl::Cleanup rm = [&] {
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
  };

  const std::filesystem::path valid_dir = root / "nested" / "aot";
  ASSERT_OK_AND_ASSIGN(const std::filesystem::path safe_valid_dir,
                       EnsureSafeNvidiaCacheDir(valid_dir));
  EXPECT_EQ(safe_valid_dir, valid_dir);
  EXPECT_TRUE(std::filesystem::is_directory(valid_dir));

  const std::filesystem::path regular_file = root / "not_a_dir";
  {
    std::ofstream out(regular_file);
    ASSERT_TRUE(out.good());
  }
  EXPECT_THAT(EnsureSafeNvidiaCacheDir(regular_file),
              StatusIs(absl::StatusCode::kInvalidArgument));

#if !defined(_WIN32)
  struct stat st {};
  ASSERT_EQ(lstat(valid_dir.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777, 0700);
  // Newly created intermediate directories must also receive mode 0700.
  struct stat parent_st {};
  ASSERT_EQ(lstat((root / "nested").c_str(), &parent_st), 0);
  EXPECT_EQ(parent_st.st_mode & 0777, 0700);

  // Trailing slash on a new directory still creates it with mode 0700.
  const std::filesystem::path trailing_dir = root / "trailing_new" / "";
  ASSERT_OK(EnsureSafeNvidiaCacheDir(trailing_dir));
  struct stat trailing_st {};
  ASSERT_EQ(lstat((root / "trailing_new").c_str(), &trailing_st), 0);
  EXPECT_EQ(trailing_st.st_mode & 0777, 0700);

  const std::filesystem::path link_path = root / "symlink_dir";
  std::filesystem::create_directory_symlink(valid_dir, link_path);
  EXPECT_THAT(EnsureSafeNvidiaCacheDir(link_path),
              StatusIs(absl::StatusCode::kPermissionDenied));
  // Trailing separator must not dereference the symlink in lstat.
  EXPECT_THAT(EnsureSafeNvidiaCacheDir(link_path / ""),
              StatusIs(absl::StatusCode::kPermissionDenied));
  // Symlink ancestor component must also be rejected without creating children.
  EXPECT_THAT(EnsureSafeNvidiaCacheDir(link_path / "nvidia" / "aot"),
              StatusIs(absl::StatusCode::kPermissionDenied));
  EXPECT_FALSE(std::filesystem::exists(valid_dir / "nvidia"));

  const std::filesystem::path writable_dir = root / "world_writable";
  std::filesystem::create_directory(writable_dir);
  ASSERT_EQ(chmod(writable_dir.c_str(), 0777), 0);
  EXPECT_THAT(EnsureSafeNvidiaCacheDir(writable_dir),
              StatusIs(absl::StatusCode::kPermissionDenied));
  // Non-sticky world-writable parent must also be rejected.
  EXPECT_THAT(EnsureSafeNvidiaCacheDir(writable_dir / "nvidia" / "aot"),
              StatusIs(absl::StatusCode::kPermissionDenied));
  EXPECT_FALSE(std::filesystem::exists(writable_dir / "nvidia"));

  // Relative paths must resolve against cwd and validate cwd and its ancestors.
  const std::filesystem::path orig_cwd = std::filesystem::current_path();
  absl::Cleanup restore_cwd = [&] {
    std::error_code ec;
    std::filesystem::current_path(orig_cwd, ec);
  };

  const std::filesystem::path rel_ok = MakeTempDir("nvidia_cache_rel_ok");
  absl::Cleanup rm_rel_ok = [&] {
    std::error_code ec;
    std::filesystem::remove_all(rel_ok, ec);
  };
  std::filesystem::current_path(rel_ok);
  ASSERT_OK_AND_ASSIGN(
      const std::filesystem::path safe_rel_dir,
      EnsureSafeNvidiaCacheDir(std::filesystem::path("rel_sub") / "aot"));
  EXPECT_TRUE(safe_rel_dir.is_absolute());
  EXPECT_EQ(safe_rel_dir, rel_ok / "rel_sub" / "aot");
  struct stat rel_st {};
  ASSERT_EQ(lstat((rel_ok / "rel_sub" / "aot").c_str(), &rel_st), 0);
  EXPECT_EQ(rel_st.st_mode & 0777, 0700);
  EXPECT_THAT(EnsureSafeNvidiaCacheDir(std::filesystem::path("..") / "escape"),
              StatusIs(absl::StatusCode::kInvalidArgument));

  const std::filesystem::path rel_bad_parent =
      MakeTempDir("nvidia_cache_rel_bad_parent");
  absl::Cleanup rm_rel_bad = [&] {
    std::error_code ec;
    std::filesystem::remove_all(rel_bad_parent, ec);
  };
  const std::filesystem::path rel_inner = rel_bad_parent / "inner";
  std::filesystem::create_directory(rel_inner);
  ASSERT_EQ(chmod(rel_inner.c_str(), 0700), 0);
  ASSERT_EQ(chmod(rel_bad_parent.c_str(), 0777), 0);
  std::filesystem::current_path(rel_bad_parent);
  EXPECT_THAT(EnsureSafeNvidiaCacheDir("."),
              StatusIs(absl::StatusCode::kPermissionDenied));
  std::filesystem::current_path(rel_inner);
  EXPECT_THAT(
      EnsureSafeNvidiaCacheDir(std::filesystem::path("rel_sub") / "aot"),
      StatusIs(absl::StatusCode::kPermissionDenied));
  EXPECT_FALSE(std::filesystem::exists(rel_inner / "rel_sub"));
#endif
}

}  // namespace
}  // namespace litert::lm
