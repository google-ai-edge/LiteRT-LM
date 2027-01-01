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

// The DLL of the C API registers the executors of this package when it is
// loaded: an engine that a program creates through the C API alone, on the
// CPU test route of the environment (LITERT_NVIDIA_MTP_TEST_BACKEND=cpu), gets
// its executor from the creator of the package.
//
// The program is the probe of this package, which loads the DLL by its path
// and links nothing of LiteRT-LM. It runs as a process of its own, so that
// what the DLL logs can be read.

#include <cstdlib>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"  // from @com_google_absl

namespace litert::lm::nvidia {
namespace {

using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

constexpr char kPackage[] =
    "litert_lm";

std::string Runfile(const std::string& path_in_package) {
  return (std::filesystem::path(::testing::SrcDir()) / kPackage /
          path_in_package)
      .make_preferred()
      .string();
}

std::string TempFile(const std::string& name) {
  return (std::filesystem::path(::testing::TempDir()) / name)
      .make_preferred()
      .string();
}

// The names of the files in the directory of `path`, one on a line.
std::string FilesNextTo(const std::string& path) {
  std::string names;
  std::error_code error;
  for (const auto& entry : std::filesystem::directory_iterator(
           std::filesystem::path(path).parent_path(), error)) {
    names += absl::StrCat("  ", entry.path().filename().string(), "\n");
  }
  return names;
}

std::string ContentOf(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(stream),
                     std::istreambuf_iterator<char>());
}

TEST(LitertLmSharedLibraryWindowsTest,
     TheDllRegistersTheCreatorWhenItIsLoaded) {
  ASSERT_STREQ(std::getenv("LITERT_NVIDIA_MTP_TEST_BACKEND"), "cpu");
  std::string built_probe =
      Runfile("runtime/executor/nvidia/litert_lm_shared_library_probe");
  std::error_code probe_error;
  if (!std::filesystem::exists(built_probe, probe_error)) {
    const std::string exe_probe = absl::StrCat(built_probe, ".exe");
    if (std::filesystem::exists(exe_probe, probe_error)) {
      built_probe = exe_probe;
    }
  }
  const std::string library = Runfile("c/litert-lm.dll");
  const std::string model = Runfile("runtime/testdata/test_lm.litertlm");
  for (const std::string& file : {built_probe, library, model}) {
    ASSERT_TRUE(std::filesystem::exists(file)) << file << " is not among:\n"
                                               << FilesNextTo(file);
  }
  // The build names the program without an extension, and the command
  // processor only runs a file that has one.
  const std::string probe = TempFile("litert_lm_shared_library_probe.exe");
  std::error_code copy_error;
  std::filesystem::copy_file(built_probe, probe,
                             std::filesystem::copy_options::overwrite_existing,
                             copy_error);
  ASSERT_FALSE(copy_error) << copy_error.message();
  const std::string stdout_file = TempFile("probe.stdout");
  const std::string stderr_file = TempFile("probe.stderr");

  // The command processor takes the outer quotes off a command that starts
  // with one.
  const std::string command =
      absl::StrCat("\"\"", probe, "\" \"", library, "\" \"", model,
                   "\" cpu > \"", stdout_file, "\" 2> \"", stderr_file, "\"\"");
  const int status = std::system(command.c_str());

  const std::string logged = ContentOf(stderr_file);
  EXPECT_EQ(status, 0) << command << "\n" << logged;
  // The engine generated a text.
  EXPECT_THAT(ContentOf(stdout_file), Not(IsEmpty()));
  // And its executor is the one of this package.
  EXPECT_THAT(logged,
              HasSubstr("NVIDIA prefill host: running the stock executor with "
                        "the prefill options of the environment."));
}

}  // namespace
}  // namespace litert::lm::nvidia
