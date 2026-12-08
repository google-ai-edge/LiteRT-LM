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

#include "omni/testing/subprocess_test_utils.h"

#include <cstdlib>
#include <filesystem>  // NOLINT: Required for runfiles path resolution.
#include <fstream>
#include <ios>
#include <iterator>
#include <string>
#include <system_error>  // NOLINT: Required for error_code checks.
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#ifdef __APPLE__
#include <crt_externs.h>
#else
extern char** environ;
#endif
#endif

#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::omni {
namespace {

std::string ReadOptionalFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    return "";
  }
  return std::string(std::istreambuf_iterator<char>(in),
                     std::istreambuf_iterator<char>());
}

}  // namespace

absl::StatusOr<std::filesystem::path> ResolveRunfilesBinaryPath(
    absl::string_view repo_relative_path) {
  if (repo_relative_path.empty()) {
    return absl::InvalidArgumentError("repo_relative_path must not be empty.");
  }
  constexpr absl::string_view kDefaultTestWorkspace = "litert_lm";
  const char* const workspace_env = std::getenv("TEST_WORKSPACE");
  const char* const workspace =
      (workspace_env != nullptr && workspace_env[0] != '\0')
          ? workspace_env
          : kDefaultTestWorkspace.data();
  std::filesystem::path candidate = std::filesystem::path(::testing::SrcDir()) /
                                    workspace / std::string(repo_relative_path);
  std::error_code ec;
  if (std::filesystem::exists(candidate, ec)) {
    return candidate;
  }
#ifdef _WIN32
  std::filesystem::path exe_candidate = candidate;
  exe_candidate += ".exe";
  if (std::filesystem::exists(exe_candidate, ec)) {
    return exe_candidate;
  }
#endif
  return absl::NotFoundError(
      absl::StrCat("Missing runfiles binary at: ", candidate.string()));
}

absl::StatusOr<SubprocessResult> RunSubprocess(
    const std::filesystem::path& binary_path,
    absl::Span<const std::string> args, const std::filesystem::path& log_path) {
#ifdef _WIN32
  (void)binary_path;
  (void)args;
  (void)log_path;
  return absl::UnimplementedError("RunSubprocess is not supported on Windows.");
#else
  std::vector<std::string> argv_storage;
  argv_storage.reserve(args.size() + 1);
  argv_storage.push_back(binary_path.string());
  argv_storage.insert(argv_storage.end(), args.begin(), args.end());

  std::vector<char*> argv;
  argv.reserve(argv_storage.size() + 1);
  for (std::string& arg : argv_storage) {
    argv.push_back(arg.data());
  }
  argv.push_back(nullptr);

  posix_spawn_file_actions_t file_actions;
  if (posix_spawn_file_actions_init(&file_actions) != 0) {
    return absl::InternalError("posix_spawn_file_actions_init failed.");
  }
  absl::Cleanup destroy_actions = [&file_actions] {
    posix_spawn_file_actions_destroy(&file_actions);
  };

  const std::string log_path_str = log_path.string();
  if (posix_spawn_file_actions_addopen(
          &file_actions, STDOUT_FILENO, log_path_str.c_str(),
          O_WRONLY | O_CREAT | O_TRUNC, 0600) != 0 ||
      posix_spawn_file_actions_adddup2(&file_actions, STDOUT_FILENO,
                                       STDERR_FILENO) != 0) {
    return absl::InternalError("posix_spawn_file_actions setup failed.");
  }

#ifdef __APPLE__
  char** child_environ = *_NSGetEnviron();
#else
  char** child_environ = environ;
#endif

  pid_t pid = 0;
  const int spawn_err =
      posix_spawn(&pid, binary_path.c_str(), &file_actions, /*attrp=*/nullptr,
                  argv.data(), child_environ);
  if (spawn_err != 0) {
    return absl::InternalError(
        absl::StrCat("posix_spawn failed with errno ", spawn_err));
  }

  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      return absl::InternalError(
          absl::StrCat("waitpid failed with errno ", errno));
    }
  }

  SubprocessResult result;
  if (WIFEXITED(status)) {
    result.exit_code = WEXITSTATUS(status);
  } else if (WIFSIGNALED(status)) {
    result.exit_code = 128 + WTERMSIG(status);
  }
  result.combined_output = ReadOptionalFile(log_path);
  return result;
#endif
}

}  // namespace litert::omni
