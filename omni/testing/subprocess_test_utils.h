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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TESTING_SUBPROCESS_TEST_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TESTING_SUBPROCESS_TEST_UTILS_H_

#include <filesystem>  // NOLINT: Required for path parameters in test helpers.
#include <string>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::omni {

// Outcome of running an external binary subprocess and capturing stdout+stderr.
struct SubprocessResult {
  int exit_code = -1;
  std::string combined_output;
};

// Resolves a test binary in bazel runfiles relative to the repository root
// (e.g., "omni/testing/subprocess_test_helper").
absl::StatusOr<std::filesystem::path> ResolveRunfilesBinaryPath(
    absl::string_view repo_relative_path);

// Launches `binary_path` with `args`, redirecting stdout and stderr to
// `log_path`, waits for completion, and returns exit status + combined output.
// Returns `UnimplementedError` on Windows.
absl::StatusOr<SubprocessResult> RunSubprocess(
    const std::filesystem::path& binary_path,
    absl::Span<const std::string> args, const std::filesystem::path& log_path);

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TESTING_SUBPROCESS_TEST_UTILS_H_
