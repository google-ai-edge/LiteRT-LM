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

#include <cstdint>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/core/util/memory_profiling/accelerator_memory_monitor.h"  // from @litert
#include "litert/core/util/memory_profiling/memory_monitor.h"  // from @litert
#include "litert/core/util/memory_profiling/memory_snapshot.h"  // from @litert

namespace litert::lm {
namespace {

using ::litert::profiling::AcceleratorMemoryUsage;
using ::litert::profiling::MemoryPeaks;
using ::litert::profiling::MemorySplit;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

constexpr uint64_t kBytesPerMb = 1024 * 1024;

MemoryPeaks MakeFullMemoryPeaks() {
  MemoryPeaks peaks;
  peaks.resident_in_ram = MemorySplit{
      .total_bytes = 300 * kBytesPerMb + 512 * 1024,
      .cpu_bytes = 100 * kBytesPerMb,
      .accelerator_bytes = 200 * kBytesPerMb + 512 * 1024,
  };
  peaks.attributed_by_os = MemorySplit{
      .total_bytes = 250 * kBytesPerMb,
      .cpu_bytes = 150 * kBytesPerMb,
      .accelerator_bytes = 100 * kBytesPerMb,
  };
  peaks.accelerator = AcceleratorMemoryUsage{
      .total_bytes = 200 * kBytesPerMb + 512 * 1024,
      .breakdown = {{"local", 150 * kBytesPerMb},
                    {"non-local", 50 * kBytesPerMb + 512 * 1024}},
      .allocations = {{"weights", 128 * kBytesPerMb},
                      {"kv_cache", 64 * kBytesPerMb},
                      {"small", 512 * 1024}},
  };
  return peaks;
}

TEST(MemoryUsageFormatterTest, EmptyPeaksReturnsEmptyLines) {
  EXPECT_THAT(FormatPeakMemoryUsageLines(MemoryPeaks{},
                                         PeakMemoryLineFormat::kStandard),
              IsEmpty());
  EXPECT_THAT(FormatPeakMemoryUsageLines(MemoryPeaks{},
                                         PeakMemoryLineFormat::kLegacyStdout),
              IsEmpty());
}

TEST(MemoryUsageFormatterTest, StandardFormatWithHostAndAccelerator) {
  EXPECT_THAT(
      FormatPeakMemoryUsageLines(MakeFullMemoryPeaks(),
                                 PeakMemoryLineFormat::kStandard),
      ElementsAre("Peak system ram usage: 300.50 MB",
                  "Peak private footprint: 250.00 MB",
                  "Resident RAM peak: 300.50 MB",
                  "Resident RAM at peak (CPU): 100.00 MB",
                  "Resident RAM at peak (accelerator): 200.50 MB",
                  "OS-attributed memory peak: 250.00 MB",
                  "OS-attributed memory at peak (CPU): 150.00 MB",
                  "OS-attributed memory at peak (accelerator): 100.00 MB",
                  "Peak accelerator memory usage: 200.50 MB",
                  "Peak accelerator memory usage breakdown: "
                  "local=150.00 MB, non-local=50.50 MB",
                  "  -   128.00 MB  weights", "  -    64.00 MB  kv_cache"));
}

TEST(MemoryUsageFormatterTest, LegacyStdoutFormatWithHostAndAccelerator) {
  EXPECT_THAT(
      FormatPeakMemoryUsageLines(MakeFullMemoryPeaks(),
                                 PeakMemoryLineFormat::kLegacyStdout),
      ElementsAre("Peak system ram usage: 300.50MB.",
                  "Peak private footprint: 250.00MB.",
                  "Resident RAM peak: 300.50 MB",
                  "Resident RAM at peak (CPU): 100.00 MB",
                  "Resident RAM at peak (accelerator): 200.50 MB",
                  "OS-attributed memory peak: 250.00 MB",
                  "OS-attributed memory at peak (CPU): 150.00 MB",
                  "OS-attributed memory at peak (accelerator): 100.00 MB",
                  "Peak accelerator memory usage: 200.50MB.",
                  "Peak accelerator memory usage breakdown: "
                  "local=150.00 MB, non-local=50.50 MB",
                  "  -   128.00 MB  weights", "  -    64.00 MB  kv_cache"));
}

TEST(MemoryUsageFormatterTest, AcceleratorWithoutBreakdown) {
  MemoryPeaks peaks;
  peaks.accelerator = AcceleratorMemoryUsage{.total_bytes = 64 * kBytesPerMb};

  EXPECT_THAT(FormatPeakMemoryUsageLines(peaks),
              ElementsAre("Peak accelerator memory usage: 64.00 MB"));
  EXPECT_THAT(
      FormatPeakMemoryUsageLines(peaks, PeakMemoryLineFormat::kStandard),
      ElementsAre("Peak accelerator memory usage: 64.00 MB"));
  EXPECT_THAT(
      FormatPeakMemoryUsageLines(peaks, PeakMemoryLineFormat::kLegacyStdout),
      ElementsAre("Peak accelerator memory usage: 64.00MB."));
}

TEST(MemoryUsageFormatterTest, AcceleratorAllocationsWithoutBreakdown) {
  MemoryPeaks peaks;
  peaks.accelerator = AcceleratorMemoryUsage{
      .total_bytes = 64 * kBytesPerMb,
      .allocations = {{"weights", 64 * kBytesPerMb}},
  };

  EXPECT_THAT(FormatPeakMemoryUsageLines(peaks),
              ElementsAre("Peak accelerator memory usage: 64.00 MB",
                          "  -    64.00 MB  weights"));
}

TEST(MemoryUsageFormatterTest, ExplicitZeroPeaksEmitZeroLines) {
  MemoryPeaks peaks;
  peaks.resident_in_ram = MemorySplit{0, 0, 0};
  peaks.attributed_by_os = MemorySplit{0, 0, 0};
  peaks.accelerator = AcceleratorMemoryUsage{.total_bytes = 0};

  EXPECT_THAT(
      FormatPeakMemoryUsageLines(peaks, PeakMemoryLineFormat::kStandard),
      ElementsAre(
          "Peak system ram usage: 0.00 MB", "Peak private footprint: 0.00 MB",
          "Resident RAM peak: 0.00 MB", "Resident RAM at peak (CPU): 0.00 MB",
          "Resident RAM at peak (accelerator): 0.00 MB",
          "OS-attributed memory peak: 0.00 MB",
          "OS-attributed memory at peak (CPU): 0.00 MB",
          "OS-attributed memory at peak (accelerator): 0.00 MB",
          "Peak accelerator memory usage: 0.00 MB"));
}

TEST(MemoryUsageFormatterTest, PartialHostPeaksEmitOnlyPresentFields) {
  MemoryPeaks resident_only;
  resident_only.resident_in_ram = MemorySplit{
      .total_bytes = 120 * kBytesPerMb,
      .cpu_bytes = 120 * kBytesPerMb,
      .accelerator_bytes = 0,
  };
  EXPECT_THAT(FormatPeakMemoryUsageLines(resident_only,
                                         PeakMemoryLineFormat::kStandard),
              ElementsAre("Peak system ram usage: 120.00 MB",
                          "Resident RAM peak: 120.00 MB",
                          "Resident RAM at peak (CPU): 120.00 MB",
                          "Resident RAM at peak (accelerator): 0.00 MB"));

  MemoryPeaks os_only;
  os_only.attributed_by_os = MemorySplit{
      .total_bytes = 80 * kBytesPerMb,
      .cpu_bytes = 80 * kBytesPerMb,
      .accelerator_bytes = 0,
  };
  EXPECT_THAT(
      FormatPeakMemoryUsageLines(os_only, PeakMemoryLineFormat::kLegacyStdout),
      ElementsAre("Peak private footprint: 80.00MB.",
                  "OS-attributed memory peak: 80.00 MB",
                  "OS-attributed memory at peak (CPU): 80.00 MB",
                  "OS-attributed memory at peak (accelerator): 0.00 MB"));
}

}  // namespace
}  // namespace litert::lm
