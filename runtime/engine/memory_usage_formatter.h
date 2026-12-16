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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_MEMORY_USAGE_FORMATTER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_MEMORY_USAGE_FORMATTER_H_

#include <string>
#include <vector>

#include "litert/core/util/memory_profiling/memory_monitor.h"  // from @litert

namespace litert::lm {

// Controls the unit suffix used on the three legacy "Peak ..." lines emitted by
// `FormatPeakMemoryUsageLines()`.
enum class PeakMemoryLineFormat {
  // Formats all metric lines uniformly with `"%.2f MB"` (used by log-sink
  // output and embedding reports).
  kStandard,
  // Formats the three legacy `"Peak ..."` headline lines with `"%.2fMB."` for
  // compatibility with non-log-sink `litert_lm_lib` stdout parsers, while
  // formatting the permanent Resident RAM and OS-attributed lines with
  // `"%.2f MB"`.
  kLegacyStdout,
};

// Formats peak memory usage from `peaks` into human-readable report lines.
//
// Emits the temporary legacy `"Peak system ram usage"` and `"Peak private
// footprint"` lines first, followed by the permanent Resident RAM and
// OS-attributed CPU/accelerator split lines, and finally accelerator headline,
// breakdown, and top-allocation lines when present. Returns an empty vector
// when `peaks` contains no measurements.
std::vector<std::string> FormatPeakMemoryUsageLines(
    const litert::profiling::MemoryPeaks& peaks,
    PeakMemoryLineFormat format = PeakMemoryLineFormat::kStandard);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_MEMORY_USAGE_FORMATTER_H_
