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

// Test-only helper binary spawned by `subprocess_test_utils_test` to exercise
// `RunSubprocess` stdout/stderr capture, argument forwarding, and exit-code
// propagation.
//
// Usage:
//   subprocess_test_helper [--exit_code=<int>] [--emit_stderr] [args...]
//
// Examples:
//   # Print positional args to stdout, emit a marker to stderr, and exit 0:
//   subprocess_test_helper --emit_stderr hello_arg
//
//   # Print positional args to stdout and exit with status 7:
//   subprocess_test_helper --exit_code=7 err_arg

#include <cstddef>
#include <iostream>
#include <vector>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl

ABSL_FLAG(int, exit_code, 0, "Exit code to return from the helper process.");
ABSL_FLAG(bool, emit_stderr, false,
          "If true, writes \"stderr_marker\" to stderr.");

int main(int argc, char** argv) {
  const std::vector<char*> positional_args = absl::ParseCommandLine(argc, argv);
  if (absl::GetFlag(FLAGS_emit_stderr)) {
    std::cerr << "stderr_marker\n";
  }
  for (size_t i = 1; i < positional_args.size(); ++i) {
    std::cout << positional_args[i] << "\n";
  }
  return absl::GetFlag(FLAGS_exit_code);
}
