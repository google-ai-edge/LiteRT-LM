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

#include "runtime/engine/embedding_litert_lm_lib.h"

#include <cstddef>
#include <filesystem>  // NOLINT
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"  // from @com_google_absl
#include "absl/log/globals.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/executor/executor_settings_base.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "re2/re2.h"  // from @com_googlesource_code_re2

namespace litert::lm {
namespace {

using ::testing::Eq;
using ::testing::Optional;

// Restores global Abseil log level settings mutated by RunEmbedding().
class ScopedLogLevelRestorer {
 public:
  ScopedLogLevelRestorer()
      : min_log_level_(absl::MinLogLevel()),
        stderr_threshold_(absl::StderrThreshold()) {}
  ~ScopedLogLevelRestorer() {
    absl::SetMinLogLevel(min_log_level_);
    absl::SetStderrThreshold(stderr_threshold_);
  }

  ScopedLogLevelRestorer(const ScopedLogLevelRestorer&) = delete;
  ScopedLogLevelRestorer& operator=(const ScopedLogLevelRestorer&) = delete;

 private:
  absl::LogSeverityAtLeast min_log_level_;
  absl::LogSeverityAtLeast stderr_threshold_;
};

// Asserts that `text` contains full lines matching each regex in
// `line_patterns` in strictly increasing line order.
void ExpectOrderedLineMatches(absl::string_view text,
                              const std::vector<std::string>& line_patterns) {
  size_t search_offset = 0;
  for (const std::string& pattern : line_patterns) {
    absl::string_view remaining = text.substr(search_offset);
    absl::string_view matched_line;
    const RE2 re(absl::StrCat("(?m)^(", pattern, ")$"));
    ASSERT_TRUE(RE2::PartialMatch(remaining, re, &matched_line))
        << "Expected full line matching /" << pattern << "/ after offset "
        << search_offset << " in:\n"
        << text;
    search_offset = static_cast<size_t>(matched_line.data() - text.data()) +
                    matched_line.size();
  }
}

TEST(EmbeddingLiteRtLmLibTest, SetEmbeddingFlagSuccess) {
  EmbeddingLiteRtLmSettings settings;

  EXPECT_TRUE(SetEmbeddingFlag(&settings, "backend", "cpu").ok());
  EXPECT_EQ(settings.backend, "cpu");

  EXPECT_TRUE(SetEmbeddingFlag(&settings, "model_path", "/path/to/model").ok());
  EXPECT_EQ(settings.model_path, "/path/to/model");

  EXPECT_TRUE(SetEmbeddingFlag(&settings, "input_prompt", "Hello world").ok());
  EXPECT_EQ(settings.input_prompt, "Hello world");

  EXPECT_TRUE(SetEmbeddingFlag(&settings, "vision_backend", "npu").ok());
  EXPECT_THAT(settings.vision_backend, Optional(Eq("npu")));

  EXPECT_TRUE(SetEmbeddingFlag(&settings, "audio_backend", "cpu").ok());
  EXPECT_THAT(settings.audio_backend, Optional(Eq("cpu")));

  EXPECT_TRUE(SetEmbeddingFlag(&settings, "visual_token_budget", "70").ok());
  EXPECT_EQ(settings.visual_token_budget, 70);

  EXPECT_EQ(settings.min_vision_tokens_per_image, -1);
  EXPECT_TRUE(
      SetEmbeddingFlag(&settings, "min_vision_tokens_per_image", "0").ok());
  EXPECT_EQ(settings.min_vision_tokens_per_image, 0);
  EXPECT_TRUE(
      SetEmbeddingFlag(&settings, "min_vision_tokens_per_image", "70").ok());
  EXPECT_EQ(settings.min_vision_tokens_per_image, 70);

  EXPECT_TRUE(SetEmbeddingFlag(&settings, "output_size", "256").ok());
  EXPECT_EQ(settings.output_size, 256);

  EXPECT_TRUE(
      SetEmbeddingFlag(&settings, "report_peak_memory_footprint", "true").ok());
  EXPECT_TRUE(settings.report_peak_memory_footprint);

  EXPECT_TRUE(SetEmbeddingFlag(&settings, "compare_embedding_path",
                               "/path/to/golden.json")
                  .ok());
  EXPECT_EQ(settings.compare_embedding_path, "/path/to/golden.json");

  EXPECT_TRUE(SetEmbeddingFlag(&settings, "output_embedding_path",
                               "/path/to/output.json")
                  .ok());
  EXPECT_EQ(settings.output_embedding_path, "/path/to/output.json");

  EXPECT_TRUE(SetEmbeddingFlag(&settings, "benchmark", "1").ok());
  EXPECT_TRUE(settings.benchmark);

  EXPECT_TRUE(SetEmbeddingFlag(&settings, "num_warmup", "3").ok());
  EXPECT_EQ(settings.num_warmup, 3);

  EXPECT_TRUE(SetEmbeddingFlag(&settings, "num_iterations", "5").ok());
  EXPECT_EQ(settings.num_iterations, 5);

  EXPECT_TRUE(
      SetEmbeddingFlag(&settings, "dispatch_library_dir", "/path/to/dispatch")
          .ok());
  EXPECT_EQ(settings.dispatch_library_dir, "/path/to/dispatch");

  EXPECT_TRUE(
      SetEmbeddingFlag(&settings, "compiler_library_dir", "/path/to/compiler")
          .ok());
  EXPECT_EQ(settings.compiler_library_dir, "/path/to/compiler");

  EXPECT_EQ(settings.gpu_use_ir_model, std::nullopt);
  EXPECT_TRUE(SetEmbeddingFlag(&settings, "gpu_use_ir_model", "enabled").ok());
  EXPECT_THAT(settings.gpu_use_ir_model, Optional(true));
  EXPECT_TRUE(SetEmbeddingFlag(&settings, "gpu_use_ir_model", "disabled").ok());
  EXPECT_THAT(settings.gpu_use_ir_model, Optional(false));
  EXPECT_TRUE(SetEmbeddingFlag(&settings, "gpu_use_ir_model", "default").ok());
  EXPECT_EQ(settings.gpu_use_ir_model, std::nullopt);
}

TEST(EmbeddingLiteRtLmLibTest, SetEmbeddingFlagInvalidGpuUseIrModel) {
  EmbeddingLiteRtLmSettings settings;
  EXPECT_FALSE(SetEmbeddingFlag(&settings, "gpu_use_ir_model", "true").ok());
  EXPECT_FALSE(SetEmbeddingFlag(&settings, "gpu_use_ir_model", "on").ok());
}

TEST(EmbeddingLiteRtLmLibTest, SetEmbeddingFlagInvalidInteger) {
  EmbeddingLiteRtLmSettings settings;
  EXPECT_FALSE(
      SetEmbeddingFlag(&settings, "visual_token_budget", "invalid").ok());
  EXPECT_FALSE(
      SetEmbeddingFlag(&settings, "min_vision_tokens_per_image", "all").ok());
  EXPECT_FALSE(SetEmbeddingFlag(&settings, "num_iterations", "abc").ok());
  EXPECT_FALSE(SetEmbeddingFlag(&settings, "output_size", "big").ok());
}

#if defined(LITERT_LM_APPLE_COREAI_ENABLED)
TEST(EmbeddingLiteRtLmLibTest, SetEmbeddingFlagAppleCoreAiComputeUnit) {
  EmbeddingLiteRtLmSettings settings;
  EXPECT_TRUE(settings.apple_coreai_compute_unit.empty());
  EXPECT_TRUE(
      SetEmbeddingFlag(&settings, "apple_coreai_compute_unit", "gpu").ok());
  EXPECT_EQ(settings.apple_coreai_compute_unit, "gpu");
}
#endif  // defined(LITERT_LM_APPLE_COREAI_ENABLED)

TEST(EmbeddingLiteRtLmLibTest, SetEmbeddingFlagUnknownFlag) {
  EmbeddingLiteRtLmSettings settings;
  absl::Status status = SetEmbeddingFlag(&settings, "non_existent_flag", "foo");
  EXPECT_TRUE(absl::IsNotFound(status));
}

TEST(EmbeddingLiteRtLmLibTest, SetEmbeddingFlagNullptr) {
  absl::Status status = SetEmbeddingFlag(nullptr, "backend", "cpu");
  EXPECT_TRUE(absl::IsInvalidArgument(status));
}

TEST(EmbeddingLiteRtLmLibTest, GlobalSetEmbeddingFlag) {
  EXPECT_TRUE(SetEmbeddingFlag("backend", "cpu").ok());
  EXPECT_TRUE(SetEmbeddingFlag("report_peak_memory_footprint", "false").ok());
  EXPECT_TRUE(SetEmbeddingFlag("visual_token_budget", "50").ok());
  EXPECT_TRUE(
      absl::IsNotFound(SetEmbeddingFlag("completely_unknown_flag", "val")));
}

TEST(EmbeddingLiteRtLmLibTest, RunEmbeddingEmptyModelPathFails) {
  ScopedLogLevelRestorer log_level_restorer;
  EmbeddingLiteRtLmSettings settings;
  EXPECT_TRUE(absl::IsInvalidArgument(RunEmbedding(settings)));
}

TEST(EmbeddingLiteRtLmLibTest, RunEmbeddingInvalidOrEmptyBackendFails) {
  ScopedLogLevelRestorer log_level_restorer;
  EmbeddingLiteRtLmSettings settings;
  settings.model_path = "/nonexistent/model.litertlm";
  settings.backend = "";
  EXPECT_TRUE(absl::IsInvalidArgument(RunEmbedding(settings)));

  settings.backend = "unspecified";
  EXPECT_TRUE(absl::IsInvalidArgument(RunEmbedding(settings)));

  settings.backend = "not_a_backend";
  EXPECT_TRUE(absl::IsInvalidArgument(RunEmbedding(settings)));
}

TEST(EmbeddingLiteRtLmLibTest, RunEmbeddingInvalidVisionBackendFails) {
  ScopedLogLevelRestorer log_level_restorer;
  EmbeddingLiteRtLmSettings settings;
  settings.model_path = "/nonexistent/model.litertlm";
  settings.backend = "cpu";
  settings.vision_backend = "not_a_backend";
  EXPECT_TRUE(absl::IsInvalidArgument(RunEmbedding(settings)));
}

TEST(EmbeddingLiteRtLmLibTest, RunEmbeddingInvalidAudioBackendFails) {
  ScopedLogLevelRestorer log_level_restorer;
  EmbeddingLiteRtLmSettings settings;
  settings.model_path = "/nonexistent/model.litertlm";
  settings.backend = "cpu";
  settings.audio_backend = "not_a_backend";
  EXPECT_TRUE(absl::IsInvalidArgument(RunEmbedding(settings)));
}

TEST(EmbeddingLiteRtLmLibTest, RunEmbeddingReportsPeakMemoryUsage) {
  ScopedLogLevelRestorer log_level_restorer;
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_embedding.litertlm";

  for (const bool benchmark : {false, true}) {
    SCOPED_TRACE(benchmark ? "benchmark=true" : "benchmark=false");
    EmbeddingLiteRtLmSettings settings;
    settings.model_path = model_path.string();
    settings.backend = "cpu";
    settings.input_prompt = "'s";
    settings.benchmark = benchmark;
    settings.num_warmup = 0;
    settings.num_iterations = 1;
    settings.report_peak_memory_footprint = true;

    std::string report;
    ASSERT_OK(RunEmbedding(settings, &report));

    // Legacy lines must precede the 6 new flat scalar lines in exact order.
    ExpectOrderedLineMatches(
        report,
        {
            R"(Peak system ram usage: [0-9]+\.[0-9]{2} MB)",
            R"(Peak private footprint: [0-9]+\.[0-9]{2} MB)",
            R"(Resident RAM peak: [0-9]+\.[0-9]{2} MB)",
            R"(Resident RAM at peak \(CPU\): [0-9]+\.[0-9]{2} MB)",
            R"(Resident RAM at peak \(accelerator\): 0\.00 MB)",
            R"(OS-attributed memory peak: [0-9]+\.[0-9]{2} MB)",
            R"(OS-attributed memory at peak \(CPU\): [0-9]+\.[0-9]{2} MB)",
            R"(OS-attributed memory at peak \(accelerator\): 0\.00 MB)",
        });

    double legacy_ram_mb = 0.0;
    double legacy_private_mb = 0.0;
    double resident_ram_mb = 0.0;
    double resident_cpu_mb = 0.0;
    double os_attributed_mb = 0.0;
    double os_cpu_mb = 0.0;
    ASSERT_TRUE(RE2::PartialMatch(
        report, R"((?m)^Peak system ram usage: ([0-9]+\.[0-9]{2}) MB$)",
        &legacy_ram_mb))
        << report;
    ASSERT_TRUE(RE2::PartialMatch(
        report, R"((?m)^Peak private footprint: ([0-9]+\.[0-9]{2}) MB$)",
        &legacy_private_mb))
        << report;
    ASSERT_TRUE(RE2::PartialMatch(
        report, R"((?m)^Resident RAM peak: ([0-9]+\.[0-9]{2}) MB$)",
        &resident_ram_mb))
        << report;
    ASSERT_TRUE(RE2::PartialMatch(
        report, R"((?m)^Resident RAM at peak \(CPU\): ([0-9]+\.[0-9]{2}) MB$)",
        &resident_cpu_mb))
        << report;
    ASSERT_TRUE(RE2::PartialMatch(
        report, R"((?m)^OS-attributed memory peak: ([0-9]+\.[0-9]{2}) MB$)",
        &os_attributed_mb))
        << report;
    ASSERT_TRUE(RE2::PartialMatch(
        report,
        R"((?m)^OS-attributed memory at peak \(CPU\): ([0-9]+\.[0-9]{2}) MB$)",
        &os_cpu_mb))
        << report;

    // Verify real non-zero host measurements were captured and legacy labels
    // map to the right metrics (fixing the earlier ram/private swap) and match
    // CPU share on a CPU-only run.
    EXPECT_GT(resident_ram_mb, 0.0);
    EXPECT_GT(os_attributed_mb, 0.0);
    EXPECT_DOUBLE_EQ(legacy_ram_mb, resident_ram_mb);
    EXPECT_DOUBLE_EQ(resident_cpu_mb, resident_ram_mb);
    EXPECT_DOUBLE_EQ(legacy_private_mb, os_attributed_mb);
    EXPECT_DOUBLE_EQ(os_cpu_mb, os_attributed_mb);

    // CPU-only run uses Scope::kHostOnly so accelerator detail is omitted.
    EXPECT_THAT(
        report,
        testing::Not(testing::HasSubstr("Peak accelerator memory usage:")));
  }
}

TEST(EmbeddingLiteRtLmLibTest,
     RunEmbeddingWithoutPeakMemoryFlagOmitsMemoryLines) {
  ScopedLogLevelRestorer log_level_restorer;
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_embedding.litertlm";

  EmbeddingLiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  settings.input_prompt = "'s";
  settings.report_peak_memory_footprint = false;

  std::string report;
  ASSERT_OK(RunEmbedding(settings, &report));

  EXPECT_THAT(report,
              testing::Not(testing::HasSubstr("Peak system ram usage:")));
  EXPECT_THAT(report, testing::Not(testing::HasSubstr("Resident RAM peak:")));
  EXPECT_THAT(report,
              testing::Not(testing::HasSubstr("OS-attributed memory peak:")));
}

TEST(EmbeddingLiteRtLmLibTest, UsesAccelerator) {
  EXPECT_FALSE(
      internal::UsesAccelerator(Backend::CPU, std::nullopt, std::nullopt));
  EXPECT_FALSE(
      internal::UsesAccelerator(Backend::CPU, Backend::CPU, Backend::CPU));
  EXPECT_TRUE(
      internal::UsesAccelerator(Backend::GPU, std::nullopt, std::nullopt));
  EXPECT_TRUE(
      internal::UsesAccelerator(Backend::NPU, std::nullopt, std::nullopt));
  EXPECT_TRUE(
      internal::UsesAccelerator(Backend::CPU, Backend::GPU, std::nullopt));
  EXPECT_TRUE(
      internal::UsesAccelerator(Backend::CPU, std::nullopt, Backend::NPU));
  EXPECT_TRUE(
      internal::UsesAccelerator(Backend::CPU, Backend::CPU, Backend::GPU));
}

}  // namespace
}  // namespace litert::lm
