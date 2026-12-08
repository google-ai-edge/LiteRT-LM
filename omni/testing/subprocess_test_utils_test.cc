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

#include <filesystem>  // NOLINT: Required for TempDir path joining.
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(SubprocessTestUtilsTest,
     ResolveRunfilesBinaryPathFindsHelperAndRejectsBad) {
  EXPECT_THAT(ResolveRunfilesBinaryPath(""),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      ResolveRunfilesBinaryPath("omni/testing/none"),
      StatusIs(absl::StatusCode::kNotFound));
  ASSERT_OK_AND_ASSIGN(
      std::filesystem::path binary_path,
      ResolveRunfilesBinaryPath(
          "omni/testing/subprocess_test_helper"));
  EXPECT_TRUE(std::filesystem::exists(binary_path));
}

TEST(SubprocessTestUtilsTest, RunSubprocessCapturesStdoutStderrAndExitCode) {
  ASSERT_OK_AND_ASSIGN(
      std::filesystem::path binary_path,
      ResolveRunfilesBinaryPath(
          "omni/testing/subprocess_test_helper"));
  const std::filesystem::path log_ok =
      std::filesystem::path(::testing::TempDir()) / "sub_ok.log";
  ASSERT_OK_AND_ASSIGN(
      SubprocessResult ok_res,
      RunSubprocess(binary_path, {"hello_arg", "--emit_stderr"}, log_ok));
  EXPECT_EQ(ok_res.exit_code, 0);
  EXPECT_THAT(ok_res.combined_output, HasSubstr("hello_arg"));
  EXPECT_THAT(ok_res.combined_output, HasSubstr("stderr_marker"));

  const std::filesystem::path log_fail =
      std::filesystem::path(::testing::TempDir()) / "sub_fail.log";
  ASSERT_OK_AND_ASSIGN(
      SubprocessResult fail_res,
      RunSubprocess(binary_path, {"--exit_code=7", "err_arg"}, log_fail));
  EXPECT_EQ(fail_res.exit_code, 7);
  EXPECT_THAT(fail_res.combined_output, HasSubstr("err_arg"));
}

}  // namespace
}  // namespace litert::omni
