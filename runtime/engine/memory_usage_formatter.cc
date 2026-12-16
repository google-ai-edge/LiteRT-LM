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

#include "runtime/engine/memory_usage_formatter.h"

#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/core/util/memory_profiling/accelerator_memory_monitor.h"  // from @litert
#include "litert/core/util/memory_profiling/memory_monitor.h"  // from @litert

namespace litert::lm {

using ::litert::profiling::AcceleratorMemoryBytesToMb;
using ::litert::profiling::FormatAcceleratorMemoryAllocations;
using ::litert::profiling::FormatAcceleratorMemoryBreakdown;
using ::litert::profiling::MemoryPeaks;

std::vector<std::string> FormatPeakMemoryUsageLines(
    const MemoryPeaks& peaks, PeakMemoryLineFormat format) {
  const absl::string_view legacy_unit =
      format == PeakMemoryLineFormat::kLegacyStdout ? "MB." : " MB";
  std::vector<std::string> lines;

  // Temporary legacy lines emitted first for downstream parsers that delimit
  // on "Peak system ram" or take the first match across Peak lines.
  if (peaks.resident_in_ram.has_value()) {
    lines.push_back(absl::StrFormat(
        "Peak system ram usage: %.2f%s",
        AcceleratorMemoryBytesToMb(peaks.resident_in_ram->total_bytes),
        legacy_unit));
  }
  if (peaks.attributed_by_os.has_value()) {
    lines.push_back(absl::StrFormat(
        "Peak private footprint: %.2f%s",
        AcceleratorMemoryBytesToMb(peaks.attributed_by_os->total_bytes),
        legacy_unit));
  }

  // Permanent flat scalar lines with uniform "%.2f MB" formatting in all modes.
  if (peaks.resident_in_ram.has_value()) {
    lines.push_back(absl::StrFormat(
        "Resident RAM peak: %.2f MB",
        AcceleratorMemoryBytesToMb(peaks.resident_in_ram->total_bytes)));
    lines.push_back(absl::StrFormat(
        "Resident RAM at peak (CPU): %.2f MB",
        AcceleratorMemoryBytesToMb(peaks.resident_in_ram->cpu_bytes)));
    lines.push_back(absl::StrFormat(
        "Resident RAM at peak (accelerator): %.2f MB",
        AcceleratorMemoryBytesToMb(peaks.resident_in_ram->accelerator_bytes)));
  }
  if (peaks.attributed_by_os.has_value()) {
    lines.push_back(absl::StrFormat(
        "OS-attributed memory peak: %.2f MB",
        AcceleratorMemoryBytesToMb(peaks.attributed_by_os->total_bytes)));
    lines.push_back(absl::StrFormat(
        "OS-attributed memory at peak (CPU): %.2f MB",
        AcceleratorMemoryBytesToMb(peaks.attributed_by_os->cpu_bytes)));
    lines.push_back(absl::StrFormat(
        "OS-attributed memory at peak (accelerator): %.2f MB",
        AcceleratorMemoryBytesToMb(peaks.attributed_by_os->accelerator_bytes)));
  }

  if (peaks.accelerator.has_value()) {
    lines.push_back(absl::StrFormat(
        "Peak accelerator memory usage: %.2f%s",
        AcceleratorMemoryBytesToMb(peaks.accelerator->total_bytes),
        legacy_unit));
  }

  // Diagnostic-only accelerator details. They deliberately avoid the
  // "<name>: <value> <unit>" shape so that log parsers do not treat them as
  // scalar metrics.
  if (peaks.accelerator.has_value()) {
    if (!peaks.accelerator->breakdown.empty()) {
      lines.push_back(
          absl::StrCat("Peak accelerator memory usage breakdown: ",
                       FormatAcceleratorMemoryBreakdown(*peaks.accelerator)));
    }
    for (std::string& line :
         FormatAcceleratorMemoryAllocations(*peaks.accelerator)) {
      lines.push_back(std::move(line));
    }
  }

  return lines;
}

}  // namespace litert::lm
