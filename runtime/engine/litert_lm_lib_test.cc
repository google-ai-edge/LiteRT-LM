// Copyright 2025 The ODML Authors.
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

#include "runtime/engine/litert_lm_lib.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <streambuf>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/log/log_entry.h"  // from @com_google_absl
#include "absl/log/log_sink.h"  // from @com_google_absl
#include "absl/log/log_sink_registry.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/escaping.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "litert/core/util/memory_profiling/accelerator_memory_monitor.h"  // from @litert
#include "litert/core/util/memory_profiling/memory_monitor.h"  // from @litert
#include "litert/core/util/memory_profiling/memory_snapshot.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/components/prompt_template.h"
#include "runtime/conversation/conversation.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/gemma4_data_processor_config.h"
#include "runtime/conversation/model_data_processor/generic_data_processor_config.h"
#include "runtime/conversation/model_data_processor/qwen4_data_processor_config.h"
#include "runtime/conversation/thinking_config.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/mtp_gating_policy.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/ynnpack_mode.h"
#include "runtime/proto/engine.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/status_macros.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "support/tokenizer/tokenizer.h"
#include "re2/re2.h"  // from @com_googlesource_code_re2

namespace litert {
namespace lm {
namespace {

using ::litert::profiling::AcceleratorMemoryUsage;
using ::litert::profiling::MemoryPeaks;
using ::litert::profiling::MemorySplit;
using ::nlohmann::json;
using ::testing::ElementsAre;
using ::testing::FloatEq;
using ::testing::IsEmpty;
using ::testing::Optional;
using ::testing::Pair;
using ::testing::status::StatusIs;

constexpr uint64_t kBytesPerMb = 1024 * 1024;

class CooptStdout {
 public:
  CooptStdout() : old_buf_(std::cout.rdbuf(buffer_.rdbuf())) {}
  ~CooptStdout() { std::cout.rdbuf(old_buf_); }
  std::string GetOutput() const { return buffer_.str(); }

 private:
  std::stringstream buffer_;
  std::streambuf* old_buf_;
};

std::string ColorBlue(const std::string& s) {
  if (UseColor()) {
    return std::string("\033[34m") + s + "\033[0m";
  }
  return s;
}

std::string ColorYellow(const std::string& s) {
  if (UseColor()) {
    return std::string("\033[33m") + s + "\033[0m";
  }
  return s;
}

TEST(BuildContentListTest, TextOnly) {
  LiteRtLmSettings settings;
  std::vector<InputData> input_data;
  input_data.push_back(InputText("Hello world"));
  ASSERT_OK_AND_ASSIGN(json content_list,
                       BuildContentList(input_data, settings));
  ASSERT_EQ(content_list.size(), 1);
  EXPECT_EQ(content_list[0]["type"], "text");
  EXPECT_EQ(content_list[0]["text"], "Hello world");
}

TEST(BuildContentListTest, MediaTagsSuccess) {
  // Create a temporary file to mock a media file.
  const std::string temp_dir = testing::TempDir();
  const std::string image_path = temp_dir + "/test_image.jpg";
  std::ofstream(image_path) << "dummy image data";

  LiteRtLmSettings settings;
  settings.vision_backend = "cpu";
  const std::string prompt =
      absl::StrCat("Describe this [image:", image_path, "].");
  std::vector<InputData> input_data;
  input_data.push_back(InputText(prompt));
  ASSERT_OK_AND_ASSIGN(json content_list,
                       BuildContentList(input_data, settings));

  ASSERT_EQ(content_list.size(), 3);
  EXPECT_EQ(content_list[0]["type"], "text");
  EXPECT_EQ(content_list[0]["text"], "Describe this ");
  EXPECT_EQ(content_list[1]["type"], "image");
  EXPECT_EQ(content_list[1]["path"], image_path);
  EXPECT_EQ(content_list[2]["type"], "text");
  EXPECT_EQ(content_list[2]["text"], ".");
}

TEST(BuildContentListTest, MediaTagsMissingBackend) {
  const std::string temp_dir = testing::TempDir();
  const std::string image_path = temp_dir + "/test_image.jpg";
  std::ofstream(image_path) << "dummy image data";

  LiteRtLmSettings settings;
  settings.vision_backend = std::nullopt;  // Explicitly missing
  std::string prompt = absl::StrCat("Describe this [image:", image_path, "].");
  std::vector<InputData> input_data;
  input_data.push_back(InputText(prompt));
  EXPECT_THAT(BuildContentList(input_data, settings).status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BuildContentListTest, ImageDataSuccess) {
  LiteRtLmSettings settings;
  const std::vector<std::string> images = {"image_blob_1", "image_blob_2"};

  std::vector<InputData> input_data;
  input_data.push_back(InputText("Image 1: "));
  input_data.push_back(InputImage(images[0]));
  input_data.push_back(InputText(", Image 2: "));
  input_data.push_back(InputImage(images[1]));
  input_data.push_back(InputText("."));

  ASSERT_OK_AND_ASSIGN(json content_list,
                       BuildContentList(input_data, settings));

  ASSERT_EQ(content_list.size(), 5);
  EXPECT_EQ(content_list[0]["text"], "Image 1: ");
  EXPECT_EQ(content_list[1]["type"], "image");
  EXPECT_EQ(content_list[1]["blob"], absl::Base64Escape("image_blob_1"));
  EXPECT_EQ(content_list[2]["text"], ", Image 2: ");
  EXPECT_EQ(content_list[3]["type"], "image");
  EXPECT_EQ(content_list[3]["blob"], absl::Base64Escape("image_blob_2"));
  EXPECT_EQ(content_list[4]["text"], ".");
}

TEST(BuildContentListTest, AudioDataSuccess) {
  LiteRtLmSettings settings;
  std::vector<std::string> audios = {"audio_blob_1", "audio_blob_2"};

  std::vector<InputData> input_data;
  input_data.push_back(InputText("Audio 1: "));
  input_data.push_back(InputAudio(audios[0]));
  input_data.push_back(InputText(", Audio 2: "));
  input_data.push_back(InputAudio(audios[1]));
  input_data.push_back(InputText("."));

  ASSERT_OK_AND_ASSIGN(json content_list,
                       BuildContentList(input_data, settings));

  ASSERT_EQ(content_list.size(), 5);
  EXPECT_EQ(content_list[0]["text"], "Audio 1: ");
  EXPECT_EQ(content_list[1]["type"], "audio");
  EXPECT_EQ(content_list[1]["blob"], absl::Base64Escape("audio_blob_1"));
  EXPECT_EQ(content_list[2]["text"], ", Audio 2: ");
  EXPECT_EQ(content_list[3]["type"], "audio");
  EXPECT_EQ(content_list[3]["blob"], absl::Base64Escape("audio_blob_2"));
  EXPECT_EQ(content_list[4]["text"], ".");
}

TEST(BuildContentListTest, MixedModality) {
  const std::string temp_dir = testing::TempDir();
  const std::string audio_path = temp_dir + "/test_audio.wav";
  std::ofstream(audio_path) << "dummy audio data";

  LiteRtLmSettings settings;
  settings.audio_backend = "cpu";
  std::vector<std::string> images = {"image_blob_1"};
  std::vector<std::string> audios = {"audio_blob_1"};

  std::string prompt =
      absl::StrCat("Listen to [audio:", audio_path, "] and look at ");
  std::vector<InputData> input_data;
  input_data.push_back(InputText(prompt));
  input_data.push_back(InputImage(images[0]));
  input_data.push_back(InputText(" and listen to "));
  input_data.push_back(InputAudio(audios[0]));
  input_data.push_back(InputText("."));
  ASSERT_OK_AND_ASSIGN(json content_list,
                       BuildContentList(input_data, settings));

  ASSERT_EQ(content_list.size(), 7);
  EXPECT_EQ(content_list[0]["text"], "Listen to ");
  EXPECT_EQ(content_list[1]["type"], "audio");
  EXPECT_EQ(content_list[1]["path"], audio_path);
  EXPECT_EQ(content_list[2]["text"], " and look at ");
  EXPECT_EQ(content_list[3]["type"], "image");
  EXPECT_EQ(content_list[3]["blob"], absl::Base64Escape("image_blob_1"));
  EXPECT_EQ(content_list[4]["text"], " and listen to ");
  EXPECT_EQ(content_list[5]["type"], "audio");
  EXPECT_EQ(content_list[5]["blob"], absl::Base64Escape("audio_blob_1"));
  EXPECT_EQ(content_list[6]["text"], ".");
}

TEST(LiteRtLmLibTest, RunLiteRtLmWithEmptyModelPathReturnsError) {
  LiteRtLmSettings settings;
  settings.model_path = "";
  EXPECT_THAT(RunLiteRtLm(settings),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRtLmLibTest,
     RunLiteRtLmWithNegativeSleepBetweenIterationsReturnsError) {
  LiteRtLmSettings settings;
  settings.sleep_between_iterations = absl::Seconds(-1);
  EXPECT_THAT(RunLiteRtLm(settings),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRtLmLibTest, RunLiteRtLmSleepsBetweenIterations) {
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  settings.disable_cache = true;
  settings.max_num_tokens = 32;
  settings.max_output_tokens = 2;
  settings.num_iterations = 2;
  settings.sleep_between_iterations = absl::Milliseconds(50);

  std::vector<LitertLmMetrics> metrics;
  const absl::Time start = absl::Now();
  ASSERT_OK(RunLiteRtLm(settings, &metrics));
  const absl::Duration elapsed = absl::Now() - start;

  EXPECT_EQ(metrics.size(), 2);
  EXPECT_GE(elapsed, absl::Milliseconds(50));
}

TEST(LiteRtLmLibTest, RunLiteRtLmDoesNotSleepWhenSingleIteration) {
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  settings.disable_cache = true;
  settings.max_num_tokens = 32;
  settings.max_output_tokens = 2;
  settings.num_iterations = 1;
  settings.sleep_between_iterations = absl::Seconds(10);

  std::vector<LitertLmMetrics> metrics;
  const absl::Time start = absl::Now();
  ASSERT_OK(RunLiteRtLm(settings, &metrics));
  const absl::Duration elapsed = absl::Now() - start;

  EXPECT_EQ(metrics.size(), 1);
  EXPECT_LT(elapsed, absl::Seconds(5));
}

// Returns a LitertLmMetrics with one prefill and one decode turn, an "Init
// Executor" phase of `init_phase` and the given peak memory usage.
LitertLmMetrics CreateMetrics(
    absl::Duration init_phase, float peak_mem_mb, float peak_private_mb,
    std::optional<float> peak_accelerator_mb = std::nullopt) {
  BenchmarkInfo benchmark_info((proto::BenchmarkParams()));
  ABSL_CHECK_OK(
      benchmark_info.TimeInitPhaseStart(BenchmarkInfo::InitPhase::kTotal));
  ABSL_CHECK_OK(benchmark_info.InitPhaseRecord(
      BenchmarkInfo::InitPhase::kExecutor, init_phase));
  ABSL_CHECK_OK(benchmark_info.TimePrefillTurnStart());
  ABSL_CHECK_OK(benchmark_info.TimePrefillTurnEnd(/*num_prefill_tokens=*/128));
  ABSL_CHECK_OK(benchmark_info.TimeDecodeTurnStart());
  benchmark_info.TimeInitToFirstTokenEnd();
  ABSL_CHECK_OK(benchmark_info.TimeDecodeTurnEnd(/*num_decode_tokens=*/32));

  LitertLmMetrics metrics;
  metrics.benchmark_info = benchmark_info;
  metrics.peak_mem_mb = peak_mem_mb;
  metrics.peak_private_mb = peak_private_mb;
  metrics.peak_accelerator_mb = peak_accelerator_mb;
  return metrics;
}

// Returns the median of the given values, computed independently from the
// implementation under test.
double MedianOf(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values.size() % 2 == 1
             ? values[values.size() / 2]
             : (values[values.size() / 2 - 1] + values[values.size() / 2]) / 2;
}

TEST(ComputeMedianMetricsTest, NoMetrics) {
  const AggregatedLitertLmMetrics aggregated = ComputeMedianMetrics({});

  EXPECT_EQ(aggregated.num_iterations, 0);
  EXPECT_THAT(aggregated.init_phases, testing::IsEmpty());
  EXPECT_THAT(aggregated.prefill_tokens_per_sec, testing::IsEmpty());
  EXPECT_THAT(aggregated.decode_tokens_per_sec, testing::IsEmpty());
  EXPECT_FALSE(aggregated.time_to_first_token_sec.has_value());
  EXPECT_FALSE(aggregated.init_to_first_token_sec.has_value());
  EXPECT_FALSE(aggregated.peak_mem_mb.has_value());
  EXPECT_FALSE(aggregated.peak_private_mb.has_value());
  EXPECT_FALSE(aggregated.peak_resident_ram_mb.has_value());
  EXPECT_FALSE(aggregated.peak_os_attributed_mb.has_value());
  EXPECT_FALSE(aggregated.peak_accelerator_mb.has_value());
  EXPECT_THAT(aggregated.peak_accelerator_breakdown_mb, testing::IsEmpty());
}

TEST(ComputeMedianMetricsTest, OddNumberOfIterations) {
  const std::vector<LitertLmMetrics> metrics = {
      CreateMetrics(absl::Milliseconds(300), /*peak_mem_mb=*/300.0f,
                    /*peak_private_mb=*/30.0f, /*peak_accelerator_mb=*/30.0f),
      CreateMetrics(absl::Milliseconds(100), /*peak_mem_mb=*/100.0f,
                    /*peak_private_mb=*/10.0f, /*peak_accelerator_mb=*/10.0f),
      CreateMetrics(absl::Milliseconds(200), /*peak_mem_mb=*/200.0f,
                    /*peak_private_mb=*/20.0f, /*peak_accelerator_mb=*/20.0f),
  };

  const AggregatedLitertLmMetrics aggregated = ComputeMedianMetrics(metrics);

  EXPECT_EQ(aggregated.num_iterations, 3);
  EXPECT_THAT(
      aggregated.init_phases,
      testing::ElementsAre(testing::Pair(
          BenchmarkInfo::InitPhaseToString(BenchmarkInfo::InitPhase::kExecutor),
          absl::Milliseconds(200))));
  EXPECT_EQ(aggregated.peak_mem_mb, 300.0f);
  EXPECT_EQ(aggregated.peak_private_mb, 30.0f);
  EXPECT_EQ(aggregated.peak_accelerator_mb, 30.0f);

  std::vector<double> prefill_speeds;
  std::vector<double> decode_speeds;
  std::vector<double> times_to_first_token;
  std::vector<double> init_to_first_tokens;
  for (const LitertLmMetrics& metric : metrics) {
    prefill_speeds.push_back(metric.benchmark_info->GetPrefillTokensPerSec(0));
    decode_speeds.push_back(metric.benchmark_info->GetDecodeTokensPerSec(0));
    times_to_first_token.push_back(
        metric.benchmark_info->GetTimeToFirstToken());
    init_to_first_tokens.push_back(absl::ToDoubleSeconds(
        metric.benchmark_info->GetInitToFirstTokenTime()));
  }
  EXPECT_THAT(aggregated.prefill_tokens_per_sec,
              testing::ElementsAre(MedianOf(prefill_speeds)));
  EXPECT_THAT(aggregated.decode_tokens_per_sec,
              testing::ElementsAre(MedianOf(decode_speeds)));
  ASSERT_TRUE(aggregated.time_to_first_token_sec.has_value());
  EXPECT_EQ(*aggregated.time_to_first_token_sec,
            MedianOf(times_to_first_token));
  ASSERT_TRUE(aggregated.init_to_first_token_sec.has_value());
  EXPECT_EQ(*aggregated.init_to_first_token_sec,
            MedianOf(init_to_first_tokens));
}

TEST(ComputeMedianMetricsTest, EvenNumberOfIterationsAveragesMiddleValues) {
  const std::vector<LitertLmMetrics> metrics = {
      CreateMetrics(absl::Milliseconds(100), /*peak_mem_mb=*/100.0f,
                    /*peak_private_mb=*/10.0f, /*peak_accelerator_mb=*/10.0f),
      CreateMetrics(absl::Milliseconds(400), /*peak_mem_mb=*/400.0f,
                    /*peak_private_mb=*/40.0f, /*peak_accelerator_mb=*/40.0f),
      CreateMetrics(absl::Milliseconds(200), /*peak_mem_mb=*/200.0f,
                    /*peak_private_mb=*/20.0f, /*peak_accelerator_mb=*/20.0f),
      CreateMetrics(absl::Milliseconds(300), /*peak_mem_mb=*/300.0f,
                    /*peak_private_mb=*/30.0f, /*peak_accelerator_mb=*/30.0f),
  };

  const AggregatedLitertLmMetrics aggregated = ComputeMedianMetrics(metrics);

  EXPECT_EQ(aggregated.num_iterations, 4);
  EXPECT_THAT(
      aggregated.init_phases,
      testing::ElementsAre(testing::Pair(
          BenchmarkInfo::InitPhaseToString(BenchmarkInfo::InitPhase::kExecutor),
          absl::Milliseconds(250))));
  EXPECT_EQ(aggregated.peak_mem_mb, 400.0f);
  EXPECT_EQ(aggregated.peak_private_mb, 40.0f);
  EXPECT_EQ(aggregated.peak_accelerator_mb, 40.0f);

  std::vector<double> init_to_first_tokens;
  for (const LitertLmMetrics& metric : metrics) {
    init_to_first_tokens.push_back(absl::ToDoubleSeconds(
        metric.benchmark_info->GetInitToFirstTokenTime()));
  }
  ASSERT_TRUE(aggregated.init_to_first_token_sec.has_value());
  EXPECT_EQ(*aggregated.init_to_first_token_sec,
            MedianOf(init_to_first_tokens));
}

TEST(ComputeMedianMetricsTest, MetricsWithoutBenchmarkInfoAreSkipped) {
  std::vector<LitertLmMetrics> metrics = {
      CreateMetrics(absl::Milliseconds(100), /*peak_mem_mb=*/0.0f,
                    /*peak_private_mb=*/0.0f),
      CreateMetrics(absl::Milliseconds(200), /*peak_mem_mb=*/0.0f,
                    /*peak_private_mb=*/0.0f),
  };
  metrics.push_back(LitertLmMetrics());

  const AggregatedLitertLmMetrics aggregated = ComputeMedianMetrics(metrics);

  EXPECT_EQ(aggregated.num_iterations, 3);
  EXPECT_THAT(
      aggregated.init_phases,
      testing::ElementsAre(testing::Pair(
          BenchmarkInfo::InitPhaseToString(BenchmarkInfo::InitPhase::kExecutor),
          absl::Milliseconds(150))));
  // Peak memory is not reported unless --report_peak_memory_footprint is set.
  EXPECT_FALSE(aggregated.peak_mem_mb.has_value());
  EXPECT_FALSE(aggregated.peak_private_mb.has_value());
  EXPECT_FALSE(aggregated.peak_resident_ram_mb.has_value());
  EXPECT_FALSE(aggregated.peak_os_attributed_mb.has_value());
  EXPECT_FALSE(aggregated.peak_accelerator_mb.has_value());
  EXPECT_THAT(aggregated.peak_accelerator_breakdown_mb, testing::IsEmpty());
}

// Returns a LitertLmMetrics with only the accelerator memory fields populated.
LitertLmMetrics CreateAcceleratorMetrics(float peak_accelerator_mb,
                                         float local_mb, float non_local_mb) {
  LitertLmMetrics metrics;
  metrics.peak_accelerator_mb = peak_accelerator_mb;
  metrics.peak_accelerator_breakdown_mb = {{"local", local_mb},
                                           {"non-local", non_local_mb}};
  return metrics;
}

TEST(ComputeMedianMetricsTest,
     AcceleratorMemoryMaxSelectsBreakdownFromPeakIteration) {
  LitertLmMetrics iter0 = CreateAcceleratorMetrics(
      /*peak_accelerator_mb=*/200.0f, /*local_mb=*/120.0f,
      /*non_local_mb=*/80.0f);
  iter0.peak_accelerator_breakdown_mb.emplace_back("stale", 10.0f);
  // Iter 1 has the highest total accelerator memory even though its non-local
  // share is smaller than iter 0's and it omits "stale".
  const LitertLmMetrics iter1 = CreateAcceleratorMetrics(
      /*peak_accelerator_mb=*/300.0f, /*local_mb=*/280.0f,
      /*non_local_mb=*/20.0f);
  // Tie on peak_accelerator_mb: keeps the first peak iteration's breakdown.
  const LitertLmMetrics iter2 = CreateAcceleratorMetrics(
      /*peak_accelerator_mb=*/300.0f, /*local_mb=*/200.0f,
      /*non_local_mb=*/100.0f);

  const AggregatedLitertLmMetrics aggregated =
      ComputeMedianMetrics({iter0, iter1, iter2});

  EXPECT_EQ(aggregated.num_iterations, 3);
  EXPECT_THAT(aggregated.peak_accelerator_mb, Optional(FloatEq(300.0f)));
  EXPECT_THAT(aggregated.peak_accelerator_breakdown_mb,
              ElementsAre(Pair("local", FloatEq(280.0f)),
                          Pair("non-local", FloatEq(20.0f))));
}

TEST(ComputeMedianMetricsTest,
     AcceleratorMemoryMaxClearsBreakdownWhenPeakIterationHasNone) {
  const LitertLmMetrics iter0 = CreateAcceleratorMetrics(
      /*peak_accelerator_mb=*/100.0f, /*local_mb=*/80.0f,
      /*non_local_mb=*/20.0f);
  LitertLmMetrics iter1;
  iter1.peak_accelerator_mb = 200.0f;

  const AggregatedLitertLmMetrics aggregated =
      ComputeMedianMetrics({iter0, iter1});

  EXPECT_THAT(aggregated.peak_accelerator_mb, Optional(FloatEq(200.0f)));
  EXPECT_THAT(aggregated.peak_accelerator_breakdown_mb, IsEmpty());
}

TEST(ComputeMedianMetricsTest, AcceleratorMemoryIgnoresUnsupportedIterations) {
  std::vector<LitertLmMetrics> metrics = {
      LitertLmMetrics(),
      CreateAcceleratorMetrics(/*peak_accelerator_mb=*/200.0f,
                               /*local_mb=*/150.0f, /*non_local_mb=*/50.0f),
      CreateAcceleratorMetrics(/*peak_accelerator_mb=*/400.0f,
                               /*local_mb=*/350.0f, /*non_local_mb=*/50.0f),
      LitertLmMetrics(),
  };

  const AggregatedLitertLmMetrics aggregated = ComputeMedianMetrics(metrics);

  EXPECT_EQ(aggregated.num_iterations, 4);
  EXPECT_THAT(aggregated.peak_accelerator_mb, Optional(FloatEq(400.0f)));
  EXPECT_THAT(aggregated.peak_accelerator_breakdown_mb,
              ElementsAre(Pair("local", FloatEq(350.0f)),
                          Pair("non-local", FloatEq(50.0f))));
}

TEST(ComputeMedianMetricsTest, AcceleratorMemoryAggregatesSupportedZero) {
  // Zero is a real measurement on a supported platform (e.g. a CPU-only run)
  // and must remain set rather than being dropped as unsupported.
  const std::vector<LitertLmMetrics> all_zero_metrics = {
      LitertLmMetrics(),
      CreateAcceleratorMetrics(/*peak_accelerator_mb=*/0.0f,
                               /*local_mb=*/0.0f, /*non_local_mb=*/0.0f),
      CreateAcceleratorMetrics(/*peak_accelerator_mb=*/0.0f,
                               /*local_mb=*/0.0f, /*non_local_mb=*/0.0f),
  };

  const AggregatedLitertLmMetrics all_zero_aggregated =
      ComputeMedianMetrics(all_zero_metrics);

  EXPECT_THAT(all_zero_aggregated.peak_accelerator_mb, Optional(FloatEq(0.0f)));
  EXPECT_THAT(all_zero_aggregated.peak_accelerator_breakdown_mb,
              ElementsAre(Pair("local", FloatEq(0.0f)),
                          Pair("non-local", FloatEq(0.0f))));

  // When a later iteration allocates accelerator memory, max picks the peak.
  const std::vector<LitertLmMetrics> rising_metrics = {
      CreateAcceleratorMetrics(/*peak_accelerator_mb=*/0.0f,
                               /*local_mb=*/0.0f, /*non_local_mb=*/0.0f),
      CreateAcceleratorMetrics(/*peak_accelerator_mb=*/90.0f,
                               /*local_mb=*/90.0f, /*non_local_mb=*/0.0f),
  };

  const AggregatedLitertLmMetrics rising_aggregated =
      ComputeMedianMetrics(rising_metrics);

  EXPECT_THAT(rising_aggregated.peak_accelerator_mb, Optional(FloatEq(90.0f)));
  EXPECT_THAT(rising_aggregated.peak_accelerator_breakdown_mb,
              ElementsAre(Pair("local", FloatEq(90.0f)),
                          Pair("non-local", FloatEq(0.0f))));
}

LitertLmMetrics CreateMemorySplitMetrics(MemorySplitMb resident,
                                         MemorySplitMb os_attributed) {
  LitertLmMetrics metrics;
  metrics.peak_resident_ram_mb = resident;
  metrics.peak_os_attributed_mb = os_attributed;
  metrics.peak_mem_mb = resident.total_mb;
  metrics.peak_private_mb = os_attributed.total_mb;
  return metrics;
}

TEST(ComputeMedianMetricsTest, MemorySplitMaxCumulativeSequenceEqualsLast) {
  const std::vector<LitertLmMetrics> metrics = {
      CreateMemorySplitMetrics({100.0f, 40.0f, 60.0f}, {90.0f, 40.0f, 50.0f}),
      CreateMemorySplitMetrics({200.0f, 70.0f, 130.0f}, {120.0f, 60.0f, 60.0f}),
      CreateMemorySplitMetrics({300.0f, 100.0f, 200.0f},
                               {180.0f, 80.0f, 100.0f}),
  };

  const AggregatedLitertLmMetrics aggregated = ComputeMedianMetrics(metrics);

  ASSERT_TRUE(aggregated.peak_resident_ram_mb.has_value());
  EXPECT_FLOAT_EQ(aggregated.peak_resident_ram_mb->total_mb, 300.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_resident_ram_mb->cpu_mb, 100.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_resident_ram_mb->accelerator_mb, 200.0f);
  ASSERT_TRUE(aggregated.peak_os_attributed_mb.has_value());
  EXPECT_FLOAT_EQ(aggregated.peak_os_attributed_mb->total_mb, 180.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_os_attributed_mb->cpu_mb, 80.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_os_attributed_mb->accelerator_mb, 100.0f);
  EXPECT_THAT(aggregated.peak_mem_mb, Optional(FloatEq(300.0f)));
  EXPECT_THAT(aggregated.peak_private_mb, Optional(FloatEq(180.0f)));
}

TEST(ComputeMedianMetricsTest, MemorySplitMaxPreservesSplitConsistencyAndTies) {
  // Resident RAM peaks in iteration 1 (while CPU share was larger in iter 0
  // and accelerator share was larger in iter 2). OS-attributed memory peaks in
  // iteration 0. Iteration 3 ties on resident total_mb with a different split.
  const std::vector<LitertLmMetrics> metrics = {
      CreateMemorySplitMetrics({200.0f, 180.0f, 20.0f},
                               {150.0f, 140.0f, 10.0f}),
      CreateMemorySplitMetrics({300.0f, 100.0f, 200.0f},
                               {120.0f, 40.0f, 80.0f}),
      CreateMemorySplitMetrics({250.0f, 30.0f, 220.0f}, {110.0f, 20.0f, 90.0f}),
      CreateMemorySplitMetrics({300.0f, 120.0f, 180.0f},
                               {150.0f, 100.0f, 50.0f}),
  };

  const AggregatedLitertLmMetrics aggregated = ComputeMedianMetrics(metrics);

  ASSERT_TRUE(aggregated.peak_resident_ram_mb.has_value());
  EXPECT_FLOAT_EQ(aggregated.peak_resident_ram_mb->total_mb, 300.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_resident_ram_mb->cpu_mb, 100.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_resident_ram_mb->accelerator_mb, 200.0f);
  ASSERT_TRUE(aggregated.peak_os_attributed_mb.has_value());
  EXPECT_FLOAT_EQ(aggregated.peak_os_attributed_mb->total_mb, 150.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_os_attributed_mb->cpu_mb, 140.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_os_attributed_mb->accelerator_mb, 10.0f);
  EXPECT_THAT(aggregated.peak_mem_mb, Optional(FloatEq(300.0f)));
  EXPECT_THAT(aggregated.peak_private_mb, Optional(FloatEq(150.0f)));
}

TEST(ComputeMedianMetricsTest, MemorySplitIgnoresUnsetIterations) {
  std::vector<LitertLmMetrics> metrics = {
      LitertLmMetrics(),
      CreateMemorySplitMetrics({200.0f, 60.0f, 140.0f}, {100.0f, 40.0f, 60.0f}),
      CreateMemorySplitMetrics({400.0f, 100.0f, 300.0f},
                               {200.0f, 80.0f, 120.0f}),
      LitertLmMetrics(),
  };

  const AggregatedLitertLmMetrics aggregated = ComputeMedianMetrics(metrics);

  ASSERT_TRUE(aggregated.peak_resident_ram_mb.has_value());
  EXPECT_FLOAT_EQ(aggregated.peak_resident_ram_mb->total_mb, 400.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_resident_ram_mb->cpu_mb, 100.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_resident_ram_mb->accelerator_mb, 300.0f);
  ASSERT_TRUE(aggregated.peak_os_attributed_mb.has_value());
  EXPECT_FLOAT_EQ(aggregated.peak_os_attributed_mb->total_mb, 200.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_os_attributed_mb->cpu_mb, 80.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_os_attributed_mb->accelerator_mb, 120.0f);
  EXPECT_THAT(aggregated.peak_mem_mb, Optional(FloatEq(400.0f)));
  EXPECT_THAT(aggregated.peak_private_mb, Optional(FloatEq(200.0f)));
}

TEST(ComputeMedianMetricsTest, MemorySplitAggregatesExplicitZero) {
  const std::vector<LitertLmMetrics> all_zero_metrics = {
      LitertLmMetrics(),
      CreateMemorySplitMetrics({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}),
      CreateMemorySplitMetrics({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}),
  };

  const AggregatedLitertLmMetrics all_zero_aggregated =
      ComputeMedianMetrics(all_zero_metrics);

  ASSERT_TRUE(all_zero_aggregated.peak_resident_ram_mb.has_value());
  EXPECT_FLOAT_EQ(all_zero_aggregated.peak_resident_ram_mb->total_mb, 0.0f);
  EXPECT_FLOAT_EQ(all_zero_aggregated.peak_resident_ram_mb->cpu_mb, 0.0f);
  EXPECT_FLOAT_EQ(all_zero_aggregated.peak_resident_ram_mb->accelerator_mb,
                  0.0f);
  ASSERT_TRUE(all_zero_aggregated.peak_os_attributed_mb.has_value());
  EXPECT_FLOAT_EQ(all_zero_aggregated.peak_os_attributed_mb->total_mb, 0.0f);
  EXPECT_FLOAT_EQ(all_zero_aggregated.peak_os_attributed_mb->cpu_mb, 0.0f);
  EXPECT_FLOAT_EQ(all_zero_aggregated.peak_os_attributed_mb->accelerator_mb,
                  0.0f);
  // Legacy peak fields must aggregate explicit-zero measurements rather than
  // leaving them unset.
  EXPECT_THAT(all_zero_aggregated.peak_mem_mb, Optional(FloatEq(0.0f)));
  EXPECT_THAT(all_zero_aggregated.peak_private_mb, Optional(FloatEq(0.0f)));

  // When a later iteration reports non-zero memory, max selects it.
  const std::vector<LitertLmMetrics> rising_metrics = {
      CreateMemorySplitMetrics({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}),
      CreateMemorySplitMetrics({90.0f, 90.0f, 0.0f}, {60.0f, 60.0f, 0.0f}),
  };

  const AggregatedLitertLmMetrics rising_aggregated =
      ComputeMedianMetrics(rising_metrics);

  ASSERT_TRUE(rising_aggregated.peak_resident_ram_mb.has_value());
  EXPECT_FLOAT_EQ(rising_aggregated.peak_resident_ram_mb->total_mb, 90.0f);
  EXPECT_FLOAT_EQ(rising_aggregated.peak_resident_ram_mb->cpu_mb, 90.0f);
  EXPECT_FLOAT_EQ(rising_aggregated.peak_resident_ram_mb->accelerator_mb, 0.0f);
  ASSERT_TRUE(rising_aggregated.peak_os_attributed_mb.has_value());
  EXPECT_FLOAT_EQ(rising_aggregated.peak_os_attributed_mb->total_mb, 60.0f);
  EXPECT_FLOAT_EQ(rising_aggregated.peak_os_attributed_mb->cpu_mb, 60.0f);
  EXPECT_FLOAT_EQ(rising_aggregated.peak_os_attributed_mb->accelerator_mb,
                  0.0f);
  EXPECT_THAT(rising_aggregated.peak_mem_mb, Optional(FloatEq(90.0f)));
  EXPECT_THAT(rising_aggregated.peak_private_mb, Optional(FloatEq(60.0f)));
}

TEST(ComputeMedianMetricsTest,
     MemorySplitWithoutLegacyFieldsPopulatesLegacyPeakMax) {
  LitertLmMetrics iter0;
  iter0.peak_resident_ram_mb = MemorySplitMb{100.0f, 40.0f, 60.0f};
  iter0.peak_os_attributed_mb = MemorySplitMb{80.0f, 30.0f, 50.0f};
  LitertLmMetrics iter1;
  iter1.peak_resident_ram_mb = MemorySplitMb{250.0f, 90.0f, 160.0f};
  iter1.peak_os_attributed_mb = MemorySplitMb{175.0f, 75.0f, 100.0f};

  const AggregatedLitertLmMetrics aggregated =
      ComputeMedianMetrics({iter0, iter1});

  ASSERT_TRUE(aggregated.peak_resident_ram_mb.has_value());
  EXPECT_FLOAT_EQ(aggregated.peak_resident_ram_mb->total_mb, 250.0f);
  ASSERT_TRUE(aggregated.peak_os_attributed_mb.has_value());
  EXPECT_FLOAT_EQ(aggregated.peak_os_attributed_mb->total_mb, 175.0f);
  EXPECT_THAT(aggregated.peak_mem_mb, Optional(FloatEq(250.0f)));
  EXPECT_THAT(aggregated.peak_private_mb, Optional(FloatEq(175.0f)));
}

TEST(ComputeMedianMetricsTest, MemoryMaxIgnoresNaNValues) {
  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  LitertLmMetrics nan_iter;
  nan_iter.peak_mem_mb = kNaN;
  nan_iter.peak_private_mb = kNaN;
  nan_iter.peak_resident_ram_mb = MemorySplitMb{kNaN, kNaN, kNaN};
  nan_iter.peak_os_attributed_mb = MemorySplitMb{kNaN, kNaN, kNaN};
  nan_iter.peak_accelerator_mb = kNaN;
  nan_iter.peak_accelerator_breakdown_mb = {{"bad", kNaN}};

  LitertLmMetrics valid_iter =
      CreateMemorySplitMetrics({200.0f, 80.0f, 120.0f}, {150.0f, 70.0f, 80.0f});
  valid_iter.peak_accelerator_mb = 120.0f;
  valid_iter.peak_accelerator_breakdown_mb = {{"local", 120.0f}};

  const AggregatedLitertLmMetrics aggregated =
      ComputeMedianMetrics({nan_iter, valid_iter, nan_iter});

  ASSERT_TRUE(aggregated.peak_resident_ram_mb.has_value());
  EXPECT_FLOAT_EQ(aggregated.peak_resident_ram_mb->total_mb, 200.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_resident_ram_mb->cpu_mb, 80.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_resident_ram_mb->accelerator_mb, 120.0f);
  ASSERT_TRUE(aggregated.peak_os_attributed_mb.has_value());
  EXPECT_FLOAT_EQ(aggregated.peak_os_attributed_mb->total_mb, 150.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_os_attributed_mb->cpu_mb, 70.0f);
  EXPECT_FLOAT_EQ(aggregated.peak_os_attributed_mb->accelerator_mb, 80.0f);
  EXPECT_THAT(aggregated.peak_mem_mb, Optional(FloatEq(200.0f)));
  EXPECT_THAT(aggregated.peak_private_mb, Optional(FloatEq(150.0f)));
  EXPECT_THAT(aggregated.peak_accelerator_mb, Optional(FloatEq(120.0f)));
  EXPECT_THAT(aggregated.peak_accelerator_breakdown_mb,
              ElementsAre(Pair("local", FloatEq(120.0f))));
}

class ScopedCapturingLogSink : public absl::LogSink {
 public:
  ScopedCapturingLogSink() { absl::AddLogSink(this); }
  ~ScopedCapturingLogSink() override { absl::RemoveLogSink(this); }

  ScopedCapturingLogSink(const ScopedCapturingLogSink&) = delete;
  ScopedCapturingLogSink& operator=(const ScopedCapturingLogSink&) = delete;

  void Send(const absl::LogEntry& entry) override {
    absl::MutexLock lock(mu_);
    absl::StrAppend(&output_, entry.text_message_with_prefix_and_newline());
  }

  std::string Output() const {
    absl::MutexLock lock(mu_);
    return output_;
  }

 private:
  mutable absl::Mutex mu_;
  std::string output_;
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

TEST(LiteRtLmLibTest, RunLiteRtLmPeakMemoryReportingLogSinkFile) {
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  const std::filesystem::path log_sink_path =
      std::filesystem::path(testing::TempDir()) / "peak_memory_sink.log";
  std::filesystem::remove(log_sink_path);

  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  settings.disable_cache = true;
  settings.benchmark = true;
  settings.benchmark_prefill_tokens = 8;
  settings.benchmark_decode_tokens = 2;
  settings.max_num_tokens = 32;
  settings.num_iterations = 2;
  settings.sleep_between_iterations = absl::Milliseconds(10);
  settings.report_peak_memory_footprint = true;
  settings.log_sink_file = log_sink_path.string();

  std::vector<LitertLmMetrics> metrics;
  ASSERT_OK(RunLiteRtLm(settings, &metrics));
  ASSERT_EQ(metrics.size(), 2);

  for (const LitertLmMetrics& metric : metrics) {
    ASSERT_TRUE(metric.peak_resident_ram_mb.has_value());
    EXPECT_GT(metric.peak_resident_ram_mb->total_mb, 0.0f);
    EXPECT_GT(metric.peak_resident_ram_mb->cpu_mb, 0.0f);
    EXPECT_FLOAT_EQ(metric.peak_resident_ram_mb->accelerator_mb, 0.0f);
    EXPECT_FLOAT_EQ(metric.peak_mem_mb, metric.peak_resident_ram_mb->total_mb);

    ASSERT_TRUE(metric.peak_os_attributed_mb.has_value());
    EXPECT_GT(metric.peak_os_attributed_mb->total_mb, 0.0f);
    EXPECT_GT(metric.peak_os_attributed_mb->cpu_mb, 0.0f);
    EXPECT_FLOAT_EQ(metric.peak_os_attributed_mb->accelerator_mb, 0.0f);
    EXPECT_FLOAT_EQ(metric.peak_private_mb,
                    metric.peak_os_attributed_mb->total_mb);

    // CPU-only run uses Scope::kHostOnly so accelerator detail is unset.
    EXPECT_FALSE(metric.peak_accelerator_mb.has_value());
  }
  // Peaks accumulate monotonically across iterations of the same run.
  EXPECT_GE(metrics[1].peak_resident_ram_mb->total_mb,
            metrics[0].peak_resident_ram_mb->total_mb);
  EXPECT_GE(metrics[1].peak_os_attributed_mb->total_mb,
            metrics[0].peak_os_attributed_mb->total_mb);

  std::ifstream log_file(log_sink_path);
  ASSERT_TRUE(log_file.is_open());
  const std::string log_contents((std::istreambuf_iterator<char>(log_file)),
                                 std::istreambuf_iterator<char>());

  const size_t agg_pos = log_contents.find("] Aggregated metrics (median of 2");
  ASSERT_NE(agg_pos, std::string::npos) << log_contents;
  const absl::string_view per_iter_section =
      absl::string_view(log_contents).substr(0, agg_pos);
  const absl::string_view agg_section =
      absl::string_view(log_contents).substr(agg_pos);

  // Both per-iteration and aggregated sections must independently match the
  // log-sink scalar metric format (`^.*:[\d]+\] (.*): ([\.\d]+) (.*)$`) in
  // exact dual-print order, preceded by `Benchmark flags:`.
  const std::vector<std::string> log_sink_memory_lines = {
      R"(.*:[0-9]+\] Peak system ram usage: [0-9]+\.[0-9]{2} MB)",
      R"(.*:[0-9]+\] Peak private footprint: [0-9]+\.[0-9]{2} MB)",
      R"(.*:[0-9]+\] Resident RAM peak: [0-9]+\.[0-9]{2} MB)",
      R"(.*:[0-9]+\] Resident RAM at peak \(CPU\): [0-9]+\.[0-9]{2} MB)",
      R"(.*:[0-9]+\] Resident RAM at peak \(accelerator\): 0\.00 MB)",
      R"(.*:[0-9]+\] OS-attributed memory peak: [0-9]+\.[0-9]{2} MB)",
      R"(.*:[0-9]+\] OS-attributed memory at peak \(CPU\): [0-9]+\.[0-9]{2} MB)",
      R"(.*:[0-9]+\] OS-attributed memory at peak \(accelerator\): 0\.00 MB)",
  };
  std::vector<std::string> per_iter_expected = {
      R"(.*:[0-9]+\] Benchmark flags: benchmark_prefill_tokens=8,benchmark_decode_tokens=2,backend=cpu)",
  };
  per_iter_expected.insert(per_iter_expected.end(),
                           log_sink_memory_lines.begin(),
                           log_sink_memory_lines.end());
  ExpectOrderedLineMatches(per_iter_section, per_iter_expected);
  ExpectOrderedLineMatches(agg_section, log_sink_memory_lines);
  // Aggregated memory values must match the overall run peak (final cumulative
  // iteration) rather than an intermediate median.
  EXPECT_THAT(agg_section, testing::HasSubstr(absl::StrFormat(
                               "Resident RAM peak: %.2f MB",
                               metrics[1].peak_resident_ram_mb->total_mb)));
  EXPECT_THAT(agg_section, testing::HasSubstr(absl::StrFormat(
                               "OS-attributed memory peak: %.2f MB",
                               metrics[1].peak_os_attributed_mb->total_mb)));

  // Dropped legacy post-session lines must not be emitted.
  EXPECT_THAT(log_contents,
              testing::Not(testing::HasSubstr("] Physical footprint:")));
  EXPECT_THAT(
      log_contents,
      testing::Not(testing::HasSubstr("] Total non-mmapped heap size:")));
  EXPECT_THAT(log_contents,
              testing::Not(testing::HasSubstr("] In-use heap size:")));
  EXPECT_THAT(log_contents,
              testing::Not(testing::HasSubstr("] Private footprint:")));
  EXPECT_THAT(log_contents, testing::Not(testing::HasSubstr("Memory usage:")));
  EXPECT_THAT(
      log_contents,
      testing::Not(testing::HasSubstr("Peak accelerator memory usage:")));
}

TEST(LiteRtLmLibTest, RunLiteRtLmPeakMemoryReportingStdoutFormat) {
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  settings.disable_cache = true;
  settings.max_num_tokens = 32;
  settings.max_output_tokens = 2;
  settings.num_iterations = 2;
  settings.report_peak_memory_footprint = true;

  std::string output;
  {
    ScopedCapturingLogSink sink;
    ASSERT_OK(RunLiteRtLm(settings));
    output = sink.Output();
  }

  const size_t agg_pos = output.find("Aggregated BenchmarkInfo (median of 2");
  ASSERT_NE(agg_pos, std::string::npos) << output;
  const absl::string_view per_iter_section =
      absl::string_view(output).substr(0, agg_pos);
  const absl::string_view agg_section =
      absl::string_view(output).substr(agg_pos);

  // Per-iteration stdout lines have standard absl log prefixes; legacy lines
  // use "%.2fMB." and new flat scalar lines use "%.2f MB".
  ExpectOrderedLineMatches(
      per_iter_section,
      {
          R"(.*:[0-9]+\] Peak system ram usage: [0-9]+\.[0-9]{2}MB\.)",
          R"(.*:[0-9]+\] Peak private footprint: [0-9]+\.[0-9]{2}MB\.)",
          R"(.*:[0-9]+\] Resident RAM peak: [0-9]+\.[0-9]{2} MB)",
          R"(.*:[0-9]+\] Resident RAM at peak \(CPU\): [0-9]+\.[0-9]{2} MB)",
          R"(.*:[0-9]+\] Resident RAM at peak \(accelerator\): 0\.00 MB)",
          R"(.*:[0-9]+\] OS-attributed memory peak: [0-9]+\.[0-9]{2} MB)",
          R"(.*:[0-9]+\] OS-attributed memory at peak \(CPU\): [0-9]+\.[0-9]{2} MB)",
          R"(.*:[0-9]+\] OS-attributed memory at peak \(accelerator\): 0\.00 MB)",
      });

  // Aggregated stdout lines are emitted with NoPrefix() and two-space indent.
  ExpectOrderedLineMatches(
      agg_section,
      {
          R"(  Peak system ram usage: [0-9]+\.[0-9]{2}MB\.)",
          R"(  Peak private footprint: [0-9]+\.[0-9]{2}MB\.)",
          R"(  Resident RAM peak: [0-9]+\.[0-9]{2} MB)",
          R"(  Resident RAM at peak \(CPU\): [0-9]+\.[0-9]{2} MB)",
          R"(  Resident RAM at peak \(accelerator\): 0\.00 MB)",
          R"(  OS-attributed memory peak: [0-9]+\.[0-9]{2} MB)",
          R"(  OS-attributed memory at peak \(CPU\): [0-9]+\.[0-9]{2} MB)",
          R"(  OS-attributed memory at peak \(accelerator\): 0\.00 MB)",
      });

  // Dropped line must not appear.
  EXPECT_THAT(output, testing::Not(testing::HasSubstr("Memory usage:")));
}

TEST(LiteRtLmLibTest, RunLiteRtLmWithoutPeakMemoryFlagOmitsMemoryMetrics) {
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  settings.disable_cache = true;
  settings.max_num_tokens = 32;
  settings.max_output_tokens = 2;
  settings.report_peak_memory_footprint = false;

  std::vector<LitertLmMetrics> metrics;
  std::string output;
  {
    ScopedCapturingLogSink sink;
    ASSERT_OK(RunLiteRtLm(settings, &metrics));
    output = sink.Output();
  }

  ASSERT_EQ(metrics.size(), 1);
  EXPECT_FLOAT_EQ(metrics[0].peak_mem_mb, 0.0f);
  EXPECT_FLOAT_EQ(metrics[0].peak_private_mb, 0.0f);
  EXPECT_FALSE(metrics[0].peak_resident_ram_mb.has_value());
  EXPECT_FALSE(metrics[0].peak_os_attributed_mb.has_value());
  EXPECT_FALSE(metrics[0].peak_accelerator_mb.has_value());
  EXPECT_THAT(output,
              testing::Not(testing::HasSubstr("Peak system ram usage:")));
  EXPECT_THAT(output, testing::Not(testing::HasSubstr("Resident RAM peak:")));
  EXPECT_THAT(output,
              testing::Not(testing::HasSubstr("OS-attributed memory peak:")));
}

TEST(LogAggregatedMetricsTest, WithAcceleratorSplitsLogSinkFile) {
  AggregatedLitertLmMetrics aggregated;
  aggregated.num_iterations = 3;
  aggregated.peak_mem_mb = 400.25f;
  aggregated.peak_private_mb = 250.50f;
  aggregated.peak_resident_ram_mb =
      MemorySplitMb{/*total_mb=*/400.25f, /*cpu_mb=*/150.25f,
                    /*accelerator_mb=*/250.00f};
  aggregated.peak_os_attributed_mb =
      MemorySplitMb{/*total_mb=*/250.50f, /*cpu_mb=*/100.50f,
                    /*accelerator_mb=*/150.00f};
  aggregated.peak_accelerator_mb = 250.00f;
  aggregated.peak_accelerator_breakdown_mb = {{"local", 200.25f},
                                              {"non-local", 49.75f}};

  LiteRtLmSettings settings;
  settings.log_sink_file = "unused_in_direct_call.log";

  std::string output;
  {
    ScopedCapturingLogSink sink;
    LogAggregatedMetrics(aggregated, settings);
    output = sink.Output();
  }

  ExpectOrderedLineMatches(
      output,
      {
          R"(.*:[0-9]+\] Aggregated metrics \(median of 3 runs\))",
          R"(.*:[0-9]+\] Peak system ram usage: 400\.25 MB)",
          R"(.*:[0-9]+\] Peak private footprint: 250\.50 MB)",
          R"(.*:[0-9]+\] Resident RAM peak: 400\.25 MB)",
          R"(.*:[0-9]+\] Resident RAM at peak \(CPU\): 150\.25 MB)",
          R"(.*:[0-9]+\] Resident RAM at peak \(accelerator\): 250\.00 MB)",
          R"(.*:[0-9]+\] OS-attributed memory peak: 250\.50 MB)",
          R"(.*:[0-9]+\] OS-attributed memory at peak \(CPU\): 100\.50 MB)",
          R"(.*:[0-9]+\] OS-attributed memory at peak \(accelerator\): 150\.00 MB)",
          R"(.*:[0-9]+\] Peak accelerator memory usage: 250\.00 MB)",
          R"(.*:[0-9]+\] Peak accelerator memory usage breakdown: local=200\.25 MB, non-local=49\.75 MB)",
      });

  // Verify the breakdown line does NOT match the log-sink scalar metric regex
  // (`^.*:[\d]+\] (.*): ([\.\d]+) (.*)$`), which would otherwise fail float
  // parsing or emit a malformed metric name.
  const size_t breakdown_pos =
      output.find("Peak accelerator memory usage breakdown:");
  ASSERT_NE(breakdown_pos, std::string::npos);
  const size_t line_start = output.rfind('\n', breakdown_pos);
  const size_t line_end = output.find('\n', breakdown_pos);
  ASSERT_NE(line_end, std::string::npos);
  const size_t start = line_start == std::string::npos ? 0 : line_start + 1;
  const absl::string_view breakdown_line =
      absl::string_view(output).substr(start, line_end - start);
  EXPECT_FALSE(
      RE2::FullMatch(breakdown_line, R"(^.*:[0-9]+\] (.*): ([0-9.]+) (.*)$)"))
      << breakdown_line;
}

TEST(LogAggregatedMetricsTest, WithAcceleratorSplitsStdout) {
  AggregatedLitertLmMetrics aggregated;
  aggregated.num_iterations = 3;
  aggregated.peak_mem_mb = 400.25f;
  aggregated.peak_private_mb = 250.50f;
  aggregated.peak_resident_ram_mb =
      MemorySplitMb{/*total_mb=*/400.25f, /*cpu_mb=*/150.25f,
                    /*accelerator_mb=*/250.00f};
  aggregated.peak_os_attributed_mb =
      MemorySplitMb{/*total_mb=*/250.50f, /*cpu_mb=*/100.50f,
                    /*accelerator_mb=*/150.00f};
  aggregated.peak_accelerator_mb = 250.00f;
  aggregated.peak_accelerator_breakdown_mb = {{"local", 200.25f},
                                              {"non-local", 49.75f}};

  LiteRtLmSettings settings;

  std::string output;
  {
    ScopedCapturingLogSink sink;
    LogAggregatedMetrics(aggregated, settings);
    output = sink.Output();
  }

  ExpectOrderedLineMatches(
      output,
      {
          R"(.*:[0-9]+\] Aggregated BenchmarkInfo \(median of 3 iterations\):)",
          R"(  Peak system ram usage: 400\.25MB\.)",
          R"(  Peak private footprint: 250\.50MB\.)",
          R"(  Resident RAM peak: 400\.25 MB)",
          R"(  Resident RAM at peak \(CPU\): 150\.25 MB)",
          R"(  Resident RAM at peak \(accelerator\): 250\.00 MB)",
          R"(  OS-attributed memory peak: 250\.50 MB)",
          R"(  OS-attributed memory at peak \(CPU\): 100\.50 MB)",
          R"(  OS-attributed memory at peak \(accelerator\): 150\.00 MB)",
          R"(  Peak accelerator memory usage: 250\.00 MB\.)",
          R"(  Peak accelerator memory usage breakdown: local=200\.25 MB, non-local=49\.75 MB)",
      });
}

TEST(LogAggregatedMetricsTest, OmitsUnsetMemoryFields) {
  AggregatedLitertLmMetrics aggregated;
  aggregated.num_iterations = 2;

  for (const bool use_log_sink : {false, true}) {
    SCOPED_TRACE(use_log_sink ? "log_sink_file" : "stdout");
    LiteRtLmSettings settings;
    if (use_log_sink) {
      settings.log_sink_file = "unused_in_direct_call.log";
    }
    std::string output;
    {
      ScopedCapturingLogSink sink;
      LogAggregatedMetrics(aggregated, settings);
      output = sink.Output();
    }
    EXPECT_THAT(output,
                testing::Not(testing::HasSubstr("Peak system ram usage:")));
    EXPECT_THAT(output,
                testing::Not(testing::HasSubstr("Peak private footprint:")));
    EXPECT_THAT(output, testing::Not(testing::HasSubstr("Resident RAM peak:")));
    EXPECT_THAT(output,
                testing::Not(testing::HasSubstr("OS-attributed memory peak:")));
    EXPECT_THAT(
        output,
        testing::Not(testing::HasSubstr("Peak accelerator memory usage:")));
  }
}

TEST(PopulateMemoryMetricsTest, PopulatesHostAndAcceleratorWithBreakdown) {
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
  };

  LitertLmMetrics metric;
  internal::PopulateMemoryMetrics(peaks, metric);

  EXPECT_FLOAT_EQ(metric.peak_mem_mb, 300.5f);
  EXPECT_FLOAT_EQ(metric.peak_private_mb, 250.0f);
  ASSERT_TRUE(metric.peak_resident_ram_mb.has_value());
  EXPECT_FLOAT_EQ(metric.peak_resident_ram_mb->total_mb, 300.5f);
  EXPECT_FLOAT_EQ(metric.peak_resident_ram_mb->cpu_mb, 100.0f);
  EXPECT_FLOAT_EQ(metric.peak_resident_ram_mb->accelerator_mb, 200.5f);
  ASSERT_TRUE(metric.peak_os_attributed_mb.has_value());
  EXPECT_FLOAT_EQ(metric.peak_os_attributed_mb->total_mb, 250.0f);
  EXPECT_FLOAT_EQ(metric.peak_os_attributed_mb->cpu_mb, 150.0f);
  EXPECT_FLOAT_EQ(metric.peak_os_attributed_mb->accelerator_mb, 100.0f);
  EXPECT_THAT(metric.peak_accelerator_mb, Optional(FloatEq(200.5f)));
  EXPECT_THAT(metric.peak_accelerator_breakdown_mb,
              ElementsAre(Pair("local", FloatEq(150.0f)),
                          Pair("non-local", FloatEq(50.5f))));
}

TEST(PopulateMemoryMetricsTest, OverwritesExistingBreakdown) {
  LitertLmMetrics metric;
  metric.peak_accelerator_mb = 999.0f;
  metric.peak_accelerator_breakdown_mb = {{"stale", 999.0f}};

  MemoryPeaks peaks;
  peaks.accelerator = AcceleratorMemoryUsage{
      .total_bytes = 64 * kBytesPerMb,
      .breakdown = {{"local", 64 * kBytesPerMb}},
  };
  internal::PopulateMemoryMetrics(peaks, metric);

  EXPECT_THAT(metric.peak_accelerator_mb, Optional(FloatEq(64.0f)));
  EXPECT_THAT(metric.peak_accelerator_breakdown_mb,
              ElementsAre(Pair("local", FloatEq(64.0f))));

  peaks.accelerator = AcceleratorMemoryUsage{.total_bytes = 32 * kBytesPerMb};
  internal::PopulateMemoryMetrics(peaks, metric);

  EXPECT_THAT(metric.peak_accelerator_mb, Optional(FloatEq(32.0f)));
  EXPECT_THAT(metric.peak_accelerator_breakdown_mb, IsEmpty());
}

TEST(PopulateMemoryMetricsTest, PopulatesAcceleratorZeroWithoutBreakdown) {
  MemoryPeaks peaks;
  peaks.accelerator = AcceleratorMemoryUsage{.total_bytes = 0};

  LitertLmMetrics metric;
  internal::PopulateMemoryMetrics(peaks, metric);

  EXPECT_FLOAT_EQ(metric.peak_mem_mb, 0.0f);
  EXPECT_FLOAT_EQ(metric.peak_private_mb, 0.0f);
  EXPECT_FALSE(metric.peak_resident_ram_mb.has_value());
  EXPECT_FALSE(metric.peak_os_attributed_mb.has_value());
  EXPECT_THAT(metric.peak_accelerator_mb, Optional(FloatEq(0.0f)));
  EXPECT_THAT(metric.peak_accelerator_breakdown_mb, IsEmpty());
}

TEST(PopulateMemoryMetricsTest, LeavesFieldsUnsetWhenPeaksEmpty) {
  LitertLmMetrics metric;
  internal::PopulateMemoryMetrics(MemoryPeaks{}, metric);

  EXPECT_FLOAT_EQ(metric.peak_mem_mb, 0.0f);
  EXPECT_FLOAT_EQ(metric.peak_private_mb, 0.0f);
  EXPECT_FALSE(metric.peak_resident_ram_mb.has_value());
  EXPECT_FALSE(metric.peak_os_attributed_mb.has_value());
  EXPECT_FALSE(metric.peak_accelerator_mb.has_value());
  EXPECT_THAT(metric.peak_accelerator_breakdown_mb, IsEmpty());
}

TEST(ShouldDeferMemoryMonitorStartTest, CpuMainBackendDefersOnlyOnWindows) {
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  LiteRtLmSettings cpu_only;
  cpu_only.model_path = model_path.string();
  cpu_only.backend = "cpu";
  ASSERT_OK_AND_ASSIGN(EngineSettings cpu_only_settings,
                       CreateEngineSettings(cpu_only));

  LiteRtLmSettings cpu_with_gpu_vision = cpu_only;
  cpu_with_gpu_vision.vision_backend = "gpu";
  ASSERT_OK_AND_ASSIGN(EngineSettings cpu_with_gpu_vision_settings,
                       CreateEngineSettings(cpu_with_gpu_vision));

  LiteRtLmSettings cpu_with_gpu_audio = cpu_only;
  cpu_with_gpu_audio.audio_backend = "gpu";
  ASSERT_OK_AND_ASSIGN(EngineSettings cpu_with_gpu_audio_settings,
                       CreateEngineSettings(cpu_with_gpu_audio));

  LiteRtLmSettings cpu_with_gpu_sampler = cpu_only;
  cpu_with_gpu_sampler.sampler_backend = "gpu";
  ASSERT_OK_AND_ASSIGN(EngineSettings cpu_with_gpu_sampler_settings,
                       CreateEngineSettings(cpu_with_gpu_sampler));

#if defined(_WIN32)
  EXPECT_TRUE(internal::ShouldDeferMemoryMonitorStart(cpu_only_settings));
  EXPECT_TRUE(
      internal::ShouldDeferMemoryMonitorStart(cpu_with_gpu_vision_settings));
  EXPECT_TRUE(
      internal::ShouldDeferMemoryMonitorStart(cpu_with_gpu_audio_settings));
  EXPECT_TRUE(
      internal::ShouldDeferMemoryMonitorStart(cpu_with_gpu_sampler_settings));
#else
  EXPECT_FALSE(internal::ShouldDeferMemoryMonitorStart(cpu_only_settings));
  EXPECT_FALSE(
      internal::ShouldDeferMemoryMonitorStart(cpu_with_gpu_vision_settings));
  EXPECT_FALSE(
      internal::ShouldDeferMemoryMonitorStart(cpu_with_gpu_audio_settings));
  EXPECT_FALSE(
      internal::ShouldDeferMemoryMonitorStart(cpu_with_gpu_sampler_settings));
#endif
}

TEST(ShouldDeferMemoryMonitorStartTest, NonCpuMainBackendNeverDefers) {
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  LiteRtLmSettings gpu_only;
  gpu_only.model_path = model_path.string();
  gpu_only.backend = "gpu";
  ASSERT_OK_AND_ASSIGN(EngineSettings gpu_only_settings,
                       CreateEngineSettings(gpu_only));
  EXPECT_FALSE(internal::ShouldDeferMemoryMonitorStart(gpu_only_settings));

  LiteRtLmSettings gpu_with_cpu_vision = gpu_only;
  gpu_with_cpu_vision.vision_backend = "cpu";
  ASSERT_OK_AND_ASSIGN(EngineSettings gpu_with_cpu_vision_settings,
                       CreateEngineSettings(gpu_with_cpu_vision));
  EXPECT_FALSE(
      internal::ShouldDeferMemoryMonitorStart(gpu_with_cpu_vision_settings));

  LiteRtLmSettings gpu_with_cpu_sampler = gpu_only;
  gpu_with_cpu_sampler.sampler_backend = "cpu";
  ASSERT_OK_AND_ASSIGN(EngineSettings gpu_with_cpu_sampler_settings,
                       CreateEngineSettings(gpu_with_cpu_sampler));
  EXPECT_FALSE(
      internal::ShouldDeferMemoryMonitorStart(gpu_with_cpu_sampler_settings));

  LiteRtLmSettings gpu_artisan;
  gpu_artisan.model_path = model_path.string();
  gpu_artisan.backend = "gpu_artisan";
  ASSERT_OK_AND_ASSIGN(EngineSettings gpu_artisan_settings,
                       CreateEngineSettings(gpu_artisan));
  EXPECT_FALSE(internal::ShouldDeferMemoryMonitorStart(gpu_artisan_settings));

  LiteRtLmSettings npu_only;
  npu_only.model_path = model_path.string();
  npu_only.backend = "npu";
  ASSERT_OK_AND_ASSIGN(EngineSettings npu_only_settings,
                       CreateEngineSettings(npu_only));
  EXPECT_FALSE(internal::ShouldDeferMemoryMonitorStart(npu_only_settings));
}

// Following tests are for various model file metadata and tokenizer types.
// They are not exhaustive, but designed to test a variety of scenarios.
// If metadata or tokenizer types are not handled properly, these tests could
// fail.
TEST(LiteRtLmLibTest, RunLiteRtLmWithValidModelPath) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  // To save time on testing, and make sure we can end gracefully with this
  // test litertlm file, we only run 32 tokens.
  settings.max_num_tokens = 32;
  EXPECT_OK(RunLiteRtLm(settings));
}

TEST(LiteRtLmLibTest,
     RunLiteRtLmAsyncPrefillOverflowReturnsErrorAndUnregistersLogSink) {
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  const std::filesystem::path log_sink_path =
      std::filesystem::path(testing::TempDir()) / "async_overflow_sink.log";
  std::filesystem::remove(log_sink_path);

  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  settings.disable_cache = true;
  settings.async = true;
  settings.max_num_tokens = 10;
  settings.input_prompt =
      "Hello world Hello world Hello world Hello world Hello world";
  settings.log_sink_file = log_sink_path.string();

  const absl::Status overflow_status = RunLiteRtLm(settings);
  EXPECT_THAT(
      overflow_status,
      StatusIs(absl::StatusCode::kResourceExhausted,
               testing::HasSubstr("Exceeding the maximum number of tokens")));
  EXPECT_TRUE(IsContextLimitReachedError(overflow_status));

  // Verify the log sink was unregistered on the error return path.
  ABSL_LOG(INFO) << "PostErrorLogSinkSentinel";
  std::ifstream log_file(log_sink_path);
  ASSERT_TRUE(log_file.is_open());
  const std::string log_contents((std::istreambuf_iterator<char>(log_file)),
                                 std::istreambuf_iterator<char>());
  EXPECT_THAT(log_contents,
              testing::Not(testing::HasSubstr("PostErrorLogSinkSentinel")));
}

TEST(LiteRtLmLibTest, RunLiteRtLmAsyncBenchmarkPrefillOverflowReturnsError) {
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  settings.disable_cache = true;
  settings.async = true;
  settings.benchmark = true;
  settings.max_num_tokens = 10;
  settings.benchmark_prefill_tokens = 20;
  settings.benchmark_decode_tokens = 4;

  const absl::Status benchmark_status = RunLiteRtLm(settings);
  EXPECT_THAT(
      benchmark_status,
      StatusIs(absl::StatusCode::kResourceExhausted,
               testing::HasSubstr("Exceeding the maximum number of tokens")));
  EXPECT_TRUE(IsContextLimitReachedError(benchmark_status));
}

// An Engine whose engine-wide `WaitUntilDone(timeout)` always reports that its
// total deadline expired, as it does after a CPU prefill longer than the
// deadline (b/587577768). It only stands in for the `engine` argument of
// `RunSingleTurnConversation`; the conversation runs on a real engine.
class DeadlineExpiredEngine : public Engine {
 public:
  explicit DeadlineExpiredEngine(const Engine& real_engine)
      : real_engine_(real_engine) {}

  absl::StatusOr<std::unique_ptr<Engine::Session>> CreateSession(
      const SessionConfig& session_config) override {
    return absl::UnimplementedError("Not used by the test.");
  }

  absl::Status WaitUntilDone(absl::Duration timeout) override {
    return absl::DeadlineExceededError("Engine-wide deadline expired.");
  }

  const EngineSettings& GetEngineSettings() const override {
    return real_engine_.GetEngineSettings();
  }

  const support::Tokenizer& GetTokenizer() const override {
    return real_engine_.GetTokenizer();
  }

  absl::StatusOr<AudioExecutorProperties> GetAudioExecutorProperties()
      const override {
    return absl::UnimplementedError("Not used by the test.");
  }

  absl::StatusOr<VisionExecutorProperties> GetVisionExecutorProperties()
      const override {
    return absl::UnimplementedError("Not used by the test.");
  }

  absl::StatusOr<LlmExecutorProperties> GetLlmExecutorProperties()
      const override {
    return absl::UnimplementedError("Not used by the test.");
  }

 private:
  const Engine& real_engine_;
};

TEST(LiteRtLmLibTest,
     RunSingleTurnConversationAsyncDoesNotWaitOnEngineWideDeadline) {
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  settings.disable_cache = true;
  settings.async = true;
  settings.max_num_tokens = 32;
  settings.max_output_tokens = 4;
  ASSERT_OK_AND_ASSIGN(const EngineSettings engine_settings,
                       CreateEngineSettings(settings));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> engine,
                       CreateEngine(settings, engine_settings));
  ASSERT_OK_AND_ASSIGN(const ConversationConfig conversation_config,
                       ConversationConfig::Builder()
                           .SetSessionConfig(CreateSessionConfig(settings))
                           .Build(*engine));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Conversation> conversation,
                       Conversation::Create(*engine, conversation_config));
  std::vector<InputData> input_data;
  input_data.push_back(InputText("Hello"));
  ASSERT_OK_AND_ASSIGN(const json content_list,
                       BuildContentList(input_data, settings));
  DeadlineExpiredEngine deadline_expired_engine(*engine);

  // The async turn waits on the conversation's session (a stall timeout), so
  // an expired engine-wide deadline doesn't fail it.
  EXPECT_OK(RunSingleTurnConversation(content_list, settings,
                                      &deadline_expired_engine,
                                      conversation.get())
                .status());
}

TEST(LiteRtLmLibTest, CreateEngineSuccess) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());

  auto engine_or = CreateEngine(settings, *engine_settings_or);
  ASSERT_OK(engine_or.status());
  EXPECT_NE(*engine_or, nullptr);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_Backends) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "gpu";
  settings.vision_backend = "cpu";
  settings.audio_backend = "gpu";

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  const auto& engine_settings = *engine_settings_or;

  EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetBackend(),
            Backend::GPU);
  ASSERT_TRUE(engine_settings.GetVisionExecutorSettings().has_value());
  EXPECT_EQ(engine_settings.GetVisionExecutorSettings()->GetBackend(),
            Backend::CPU);
  ASSERT_TRUE(engine_settings.GetAudioExecutorSettings().has_value());
  EXPECT_EQ(engine_settings.GetAudioExecutorSettings()->GetBackend(),
            Backend::GPU);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_ActivationDataType) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.force_f32 = true;
  settings.vision_backend = "cpu";
  settings.audio_backend = "cpu";

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  const auto& engine_settings = *engine_settings_or;

  EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetActivationDataType(),
            ActivationDataType::FLOAT32);
  EXPECT_EQ(
      engine_settings.GetVisionExecutorSettings()->GetActivationDataType(),
      ActivationDataType::FLOAT32);
  EXPECT_EQ(engine_settings.GetAudioExecutorSettings()->GetActivationDataType(),
            ActivationDataType::FLOAT32);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_MaxNumTokens) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.max_num_tokens = 1024;

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  EXPECT_EQ(engine_settings_or->GetMainExecutorSettings().GetMaxNumTokens(),
            1024);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_VisualTokenBudget) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.visual_token_budget = 200;

  auto engine_settings = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings.status());
  EXPECT_EQ(engine_settings->GetMaxVisionTokensPerImage(), 200);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_CacheConfig) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.cache_dir = "/tmp/cache";

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  EXPECT_EQ(engine_settings_or->GetMainExecutorSettings().GetCacheDir(),
            "/tmp/cache");

  settings.disable_cache = true;
  engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  EXPECT_EQ(engine_settings_or->GetMainExecutorSettings().GetCacheDir(),
            ":nocache");
}

TEST(LiteRtLmLibTest, CreateEngineSettings_DisableProgramCache) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "gpu";
  settings.vision_backend = "cpu";
  settings.audio_backend = "gpu";
  settings.disable_gpu_program_cache = true;

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  const auto& engine_settings = *engine_settings_or;

  EXPECT_TRUE(
      engine_settings.GetMainExecutorSettings().IsProgramCacheDisabled());
  EXPECT_FALSE(
      engine_settings.GetMainExecutorSettings().IsWeightCacheDisabled());

  ASSERT_TRUE(engine_settings.GetVisionExecutorSettings().has_value());
  EXPECT_TRUE(
      engine_settings.GetVisionExecutorSettings()->IsProgramCacheDisabled());
  EXPECT_FALSE(
      engine_settings.GetVisionExecutorSettings()->IsWeightCacheDisabled());

  ASSERT_TRUE(engine_settings.GetAudioExecutorSettings().has_value());
  EXPECT_TRUE(
      engine_settings.GetAudioExecutorSettings()->IsProgramCacheDisabled());
  EXPECT_FALSE(
      engine_settings.GetAudioExecutorSettings()->IsWeightCacheDisabled());
}

TEST(LiteRtLmLibTest, CreateEngineSettings_DisableWeightCache) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "gpu";
  settings.vision_backend = "cpu";
  settings.audio_backend = "gpu";
  settings.disable_weight_cache = true;

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  const auto& engine_settings = *engine_settings_or;

  EXPECT_TRUE(
      engine_settings.GetMainExecutorSettings().IsWeightCacheDisabled());
  EXPECT_FALSE(
      engine_settings.GetMainExecutorSettings().IsProgramCacheDisabled());

  ASSERT_TRUE(engine_settings.GetVisionExecutorSettings().has_value());
  EXPECT_TRUE(
      engine_settings.GetVisionExecutorSettings()->IsWeightCacheDisabled());
  EXPECT_FALSE(
      engine_settings.GetVisionExecutorSettings()->IsProgramCacheDisabled());

  ASSERT_TRUE(engine_settings.GetAudioExecutorSettings().has_value());
  EXPECT_TRUE(
      engine_settings.GetAudioExecutorSettings()->IsWeightCacheDisabled());
  EXPECT_FALSE(
      engine_settings.GetAudioExecutorSettings()->IsProgramCacheDisabled());
}

TEST(LiteRtLmLibTest, CreateEngineSettings_GpuUseIrModel) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "gpu";
  settings.vision_backend = "gpu";
  settings.audio_backend = "gpu";
  settings.gpu_use_ir_model = true;

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  const auto& engine_settings = *engine_settings_or;

  EXPECT_THAT(engine_settings.GetMainExecutorSettings().UseIrModel(),
              Optional(true));
  ASSERT_TRUE(engine_settings.GetVisionExecutorSettings().has_value());
  EXPECT_THAT(engine_settings.GetVisionExecutorSettings()->UseIrModel(),
              Optional(true));
  ASSERT_TRUE(engine_settings.GetAudioExecutorSettings().has_value());
  EXPECT_THAT(engine_settings.GetAudioExecutorSettings()->UseIrModel(),
              Optional(true));
}

TEST(LiteRtLmLibTest, CreateEngineSettings_GpuUseIrModelDefault) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "gpu";

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  EXPECT_EQ(engine_settings_or->GetMainExecutorSettings().UseIrModel(),
            std::nullopt);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_CpuConfig) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  settings.num_cpu_threads = 8;
  settings.enable_ynnpack = true;
  settings.prefill_chunk_size = 512;

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  auto cpu_config_or = engine_settings_or->GetMainExecutorSettings()
                           .GetBackendConfig<CpuConfig>();
  ASSERT_OK(cpu_config_or.status());
  EXPECT_EQ(cpu_config_or->number_of_threads, 8);
  EXPECT_TRUE(cpu_config_or->enable_ynnpack);
  EXPECT_EQ(cpu_config_or->prefill_chunk_size, 512);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_LitertLibDirs) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";

  ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                       CreateEngineSettings(settings));
  EXPECT_TRUE(engine_settings.GetMainExecutorSettings()
                  .GetLitertDispatchLibDir()
                  .empty());
  EXPECT_TRUE(engine_settings.GetMainExecutorSettings()
                  .GetLitertCompilerLibDir()
                  .empty());

  settings.litert_dispatch_lib_dir = "/path/to/dispatch";
  settings.litert_compiler_lib_dir = "/path/to/compiler";
  ASSERT_OK_AND_ASSIGN(engine_settings, CreateEngineSettings(settings));
  EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetLitertDispatchLibDir(),
            "/path/to/dispatch");
  EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetLitertCompilerLibDir(),
            "/path/to/compiler");
}

TEST(LiteRtLmLibTest, CreateEngineSettings_CustomBackendConfig) {
  RegisterCustomBackend("custom_test_backend");
  RegisterCustomBackend("other_custom_backend");
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "custom_test_backend";
  settings.custom_backend_options = {{"custom_test_backend.num_threads", "64"},
                                     {"custom_test_backend.max_clusters", "2"}};

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  const auto& main_settings = engine_settings_or->GetMainExecutorSettings();
  EXPECT_EQ(main_settings.GetCustomBackendOption("num_threads"), "64");
  EXPECT_EQ(main_settings.GetCustomBackendOption("max_clusters"), "2");
  EXPECT_EQ(main_settings.GetCustomBackendOption("unset_key"), std::nullopt);

  settings.custom_backend_options = {
      {"other_custom_backend.num_threads", "64"}};
  EXPECT_THAT(CreateEngineSettings(settings),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// Registers a stub executor backend with `traits` for the lifetime of the
// object, then unregisters it so it does not leak into the process-global
// `ExecutorBackendRegistry` used by other tests.
class ScopedStubExecutorBackend {
 public:
  ScopedStubExecutorBackend(absl::string_view name, BackendTraits traits)
      : name_(name) {
    ExecutorBackendRegistry::Instance().Register(
        name_,
        [](const LlmExecutorSettings&,
           ModelResources&) -> absl::StatusOr<std::unique_ptr<LlmExecutor>> {
          return absl::UnimplementedError("stub");
        },
        std::move(traits));
  }
  ScopedStubExecutorBackend(const ScopedStubExecutorBackend&) = delete;
  ScopedStubExecutorBackend& operator=(const ScopedStubExecutorBackend&) =
      delete;
  ~ScopedStubExecutorBackend() {
    ABSL_CHECK_OK(ExecutorBackendRegistry::Instance().Unregister(name_));
  }

 private:
  std::string name_;
};

TEST(LiteRtLmLibTest, CreateEngineSettings_CustomBackendNumCpuThreads) {
  const ScopedStubExecutorBackend backend(
      "custom_threads_backend",
      BackendTraits{.accepted_common_options = {
                        std::string(kCommonBackendOptionNumThreads)}});
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "custom_threads_backend";
  settings.num_cpu_threads = 6;

  // Without custom backend options, the count still becomes the `num_threads`
  // option of the `CustomBackendConfig`.
  ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                       CreateEngineSettings(settings));
  ASSERT_OK(engine_settings.GetMainExecutorSettings()
                .GetBackendConfig<CustomBackendConfig>()
                .status());
  EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetCustomBackendOption(
                "num_threads"),
            "6");

  // With other custom backend options, both are kept.
  settings.custom_backend_options = {
      {"custom_threads_backend.max_clusters", "2"}};
  ASSERT_OK_AND_ASSIGN(engine_settings, CreateEngineSettings(settings));
  EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetCustomBackendOption(
                "num_threads"),
            "6");
  EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetCustomBackendOption(
                "max_clusters"),
            "2");

  // An explicit `num_threads` option wins.
  settings.custom_backend_options = {
      {"custom_threads_backend.num_threads", "64"}};
  ASSERT_OK_AND_ASSIGN(engine_settings, CreateEngineSettings(settings));
  EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetCustomBackendOption(
                "num_threads"),
            "64");
}

TEST(LiteRtLmLibTest,
     CreateEngineSettings_CustomBackendPreservesThreadsAndYnnpack) {
  const ScopedStubExecutorBackend threads_only_backend(
      "custom_threads_only_backend",
      BackendTraits{.accepted_common_options = {
                        std::string(kCommonBackendOptionNumThreads)}});
  const ScopedStubExecutorBackend no_options_backend(
      "custom_no_options_backend", BackendTraits{});
  const ScopedStubExecutorBackend ynnpack_backend(
      "custom_ynnpack_backend",
      BackendTraits{.accepted_common_options = {
                        std::string(kCommonBackendOptionNumThreads),
                        std::string(kCommonBackendOptionEnableYnnpack)}});
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  // Backends that only accept `num_threads` (e.g. `gemma_cpp`) get it
  // forwarded without receiving an unsupported `enable_ynnpack`.
  LiteRtLmSettings threads_only_settings;
  threads_only_settings.model_path = model_path.string();
  threads_only_settings.backend = "custom_threads_only_backend";
  threads_only_settings.num_cpu_threads = 12;
  threads_only_settings.enable_ynnpack = YnnpackMode::kOn;
  threads_only_settings.custom_backend_options = {
      {"custom_threads_only_backend.weights", "q4_0"}};
  ASSERT_OK_AND_ASSIGN(EngineSettings threads_only_engine_settings,
                       CreateEngineSettings(threads_only_settings));
  EXPECT_EQ(threads_only_engine_settings.GetMainExecutorSettings()
                .GetCustomBackendOption("num_threads"),
            "12");
  EXPECT_EQ(threads_only_engine_settings.GetMainExecutorSettings()
                .GetCustomBackendOption("enable_ynnpack"),
            std::nullopt);

  // Backends that accept no common options (e.g. `tensor_api_gpu`) receive
  // neither.
  LiteRtLmSettings no_options_settings = threads_only_settings;
  no_options_settings.backend = "custom_no_options_backend";
  no_options_settings.custom_backend_options = {};
  ASSERT_OK_AND_ASSIGN(EngineSettings no_options_engine_settings,
                       CreateEngineSettings(no_options_settings));
  EXPECT_EQ(no_options_engine_settings.GetMainExecutorSettings()
                .GetCustomBackendOption("num_threads"),
            std::nullopt);
  EXPECT_EQ(no_options_engine_settings.GetMainExecutorSettings()
                .GetCustomBackendOption("enable_ynnpack"),
            std::nullopt);

  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "custom_ynnpack_backend";
  settings.num_cpu_threads = 12;
  settings.enable_ynnpack = YnnpackMode::kOn;
  settings.custom_backend_options = {
      {"custom_ynnpack_backend.weights", "q4_0"}};

  ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                       CreateEngineSettings(settings));
  const auto& main_settings = engine_settings.GetMainExecutorSettings();
  EXPECT_EQ(main_settings.GetCustomBackendOption("weights"), "q4_0");
  EXPECT_EQ(main_settings.GetCustomBackendOption("num_threads"), "12");
  EXPECT_EQ(main_settings.GetCustomBackendOption("enable_ynnpack"), "true");

  // Without other custom backend options, both are still forwarded.
  settings.custom_backend_options = {};
  ASSERT_OK_AND_ASSIGN(EngineSettings no_custom_options_settings,
                       CreateEngineSettings(settings));
  EXPECT_EQ(no_custom_options_settings.GetMainExecutorSettings()
                .GetCustomBackendOption("num_threads"),
            "12");
  EXPECT_EQ(no_custom_options_settings.GetMainExecutorSettings()
                .GetCustomBackendOption("enable_ynnpack"),
            "true");

  // Explicit custom option takes precedence over `num_cpu_threads`.
  settings.custom_backend_options = {
      {"custom_ynnpack_backend.weights", "q4_0"},
      {"custom_ynnpack_backend.num_threads", "6"}};
  ASSERT_OK_AND_ASSIGN(EngineSettings override_settings,
                       CreateEngineSettings(settings));
  EXPECT_EQ(override_settings.GetMainExecutorSettings().GetCustomBackendOption(
                "num_threads"),
            "6");

  // `kAuto` is forwarded as "auto".
  settings.custom_backend_options = {
      {"custom_ynnpack_backend.weights", "q4_0"}};
  settings.enable_ynnpack = YnnpackMode::kAuto;
  ASSERT_OK_AND_ASSIGN(EngineSettings auto_settings,
                       CreateEngineSettings(settings));
  EXPECT_EQ(auto_settings.GetMainExecutorSettings().GetCustomBackendOption(
                "enable_ynnpack"),
            "auto");

  // Explicit custom option takes precedence over `enable_ynnpack`.
  settings.enable_ynnpack = YnnpackMode::kOn;
  settings.custom_backend_options = {
      {"custom_ynnpack_backend.weights", "q4_0"},
      {"custom_ynnpack_backend.enable_ynnpack", "false"}};
  ASSERT_OK_AND_ASSIGN(EngineSettings ynnpack_override_settings,
                       CreateEngineSettings(settings));
  EXPECT_EQ(ynnpack_override_settings.GetMainExecutorSettings()
                .GetCustomBackendOption("enable_ynnpack"),
            "false");
}

TEST(LiteRtLmLibTest, CreateEngineSettings_GpuConfig) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "gpu";
  settings.gpu_external_tensor_mode = true;

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  auto gpu_config_or = engine_settings_or->GetMainExecutorSettings()
                           .GetBackendConfig<GpuConfig>();
  ASSERT_OK(gpu_config_or.status());
  EXPECT_TRUE(gpu_config_or->external_tensor_mode);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_AdvancedSettings) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.num_output_candidates = 4;
  settings.conv_type = ConvType::kInt8;
  settings.prefill_batch_sizes = {1, 4, 16};
  settings.enable_profiling = true;

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  const auto& advanced =
      engine_settings_or->GetMainExecutorSettings().GetAdvancedSettings();
  ASSERT_TRUE(advanced.has_value());
  EXPECT_EQ(advanced->num_output_candidates, 4);
  EXPECT_THAT(advanced->prefill_batch_sizes, ::testing::ElementsAre(1, 4, 16));
  EXPECT_TRUE(advanced->allow_src_quantized_fc_conv_ops.value_or(false));
  EXPECT_TRUE(advanced->enable_profiling);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_GpuKernelBatchSize) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "gpu";
  // Fields that CreateEngineSettings writes through SetAdvancedSettings first.
  settings.num_output_candidates = 4;
  settings.prefill_batch_sizes = {1, 4, 16};
  settings.experimental_gpu_kernel_batch_size = 0;

  ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                       CreateEngineSettings(settings));
  const auto& advanced =
      engine_settings.GetMainExecutorSettings().GetAdvancedSettings();
  ASSERT_TRUE(advanced.has_value());
  EXPECT_THAT(advanced->hint_kernel_batch_size, Optional(0));
  EXPECT_EQ(advanced->num_output_candidates, 4);
  EXPECT_THAT(advanced->prefill_batch_sizes, ::testing::ElementsAre(1, 4, 16));

  settings.experimental_gpu_kernel_batch_size = 16;
  ASSERT_OK_AND_ASSIGN(engine_settings, CreateEngineSettings(settings));
  const auto& advanced16 =
      engine_settings.GetMainExecutorSettings().GetAdvancedSettings();
  ASSERT_TRUE(advanced16.has_value());
  EXPECT_THAT(advanced16->hint_kernel_batch_size, Optional(16));
  EXPECT_EQ(advanced16->num_output_candidates, 4);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_GpuKernelBatchSizeUnset) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "gpu";

  ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                       CreateEngineSettings(settings));
  EXPECT_EQ(engine_settings.GetMainExecutorSettings()
                .GetAdvancedSettings()
                .value_or(AdvancedSettings())
                .hint_kernel_batch_size,
            AdvancedSettings().hint_kernel_batch_size);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_GpuKernelBatchSizeInvalid) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "gpu";
  settings.experimental_gpu_kernel_batch_size = -1;
  EXPECT_THAT(CreateEngineSettings(settings),
              StatusIs(absl::StatusCode::kInvalidArgument));

  settings.backend = "cpu";
  settings.experimental_gpu_kernel_batch_size = 0;
  EXPECT_THAT(CreateEngineSettings(settings),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRtLmLibTest, CreateEngineSettings_SpeculativeDecoding) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();

  // By default, the engine's mode is unset (off) and the policy keeps its
  // defaults.
  ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                       CreateEngineSettings(settings));
  EXPECT_EQ(engine_settings.GetSpeculativeDecodingConfig().mode, std::nullopt);
  EXPECT_EQ(engine_settings.GetMainExecutorSettings()
                .GetEffectiveSpeculativeDecodingMode(),
            SpeculativeDecodingMode::kOff);
  EXPECT_EQ(engine_settings.GetMainExecutorSettings()
                .GetAdvancedSettings()
                .value_or(AdvancedSettings())
                .mtp_gating_config,
            std::nullopt);

  // The mode is the engine's default.
  settings.speculative_decoding_mode = SpeculativeDecodingMode::kAdaptive;
  ASSERT_OK_AND_ASSIGN(engine_settings, CreateEngineSettings(settings));
  EXPECT_EQ(engine_settings.GetSpeculativeDecodingConfig().mode,
            SpeculativeDecodingMode::kAdaptive);

  // The deprecated boolean means kOn, unless a mode is set.
  settings.enable_speculative_decoding = true;
  ASSERT_OK_AND_ASSIGN(engine_settings, CreateEngineSettings(settings));
  EXPECT_EQ(engine_settings.GetSpeculativeDecodingConfig().mode,
            SpeculativeDecodingMode::kAdaptive);
  settings.speculative_decoding_mode = std::nullopt;
  ASSERT_OK_AND_ASSIGN(engine_settings, CreateEngineSettings(settings));
  EXPECT_EQ(engine_settings.GetSpeculativeDecodingConfig().mode,
            SpeculativeDecodingMode::kOn);

  settings.mtp_gating_half_life = 8;
  settings.mtp_gating_forced_switch_period = 16;
  ASSERT_OK_AND_ASSIGN(engine_settings, CreateEngineSettings(settings));
  const auto& advanced =
      engine_settings.GetMainExecutorSettings().GetAdvancedSettings();
  ASSERT_TRUE(advanced.has_value());
  // Unset flags keep the policy defaults.
  MtpGatingConfig expected_config;
  expected_config.ema_half_life_steps = 8;
  expected_config.forced_switch_period = 16;
  EXPECT_EQ(advanced->mtp_gating_config, expected_config);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_InvalidMtpGatingOverride) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.mtp_gating_probe_length = 0;
  EXPECT_THAT(CreateEngineSettings(settings),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRtLmLibTest, CreateEngineSettings_SamplerSeedRequiresSamplerOverride) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  // On its own, the seed would be replaced by the model's default sampler
  // parameters, so it is rejected rather than silently ignored.
  settings.sampler_seed = 7;
  EXPECT_THAT(CreateEngineSettings(settings),
              StatusIs(absl::StatusCode::kInvalidArgument));
  settings.sampler_top_k = 40;
  EXPECT_OK(CreateEngineSettings(settings));
}

TEST(LiteRtLmLibTest, CreateEngineSettings_RejectsInvalidSamplerOverrides) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings base;
  base.model_path = model_path.string();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  for (int top_k : {0, -1}) {
    LiteRtLmSettings settings = base;
    settings.sampler_top_k = top_k;
    EXPECT_THAT(CreateEngineSettings(settings),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << top_k;
  }
  for (double top_p : {-0.1, 1.1, nan}) {
    LiteRtLmSettings settings = base;
    settings.sampler_top_p = top_p;
    EXPECT_THAT(CreateEngineSettings(settings),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << top_p;
  }
  for (double temperature : {-0.1, nan, inf}) {
    LiteRtLmSettings settings = base;
    settings.sampler_temperature = temperature;
    EXPECT_THAT(CreateEngineSettings(settings),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << temperature;
  }

  // Boundary values are accepted.
  LiteRtLmSettings settings = base;
  settings.sampler_top_k = 1;
  settings.sampler_top_p = 0.0;
  settings.sampler_temperature = 0.0;
  EXPECT_OK(CreateEngineSettings(settings));
  settings.sampler_top_p = 1.0;
  EXPECT_OK(CreateEngineSettings(settings));
}

TEST(LiteRtLmLibTest, CreateEngineSettings_SamplerTopKRaisesGpuMaxTopK) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "gpu";

  ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                       CreateEngineSettings(settings));
  ASSERT_OK_AND_ASSIGN(
      GpuConfig gpu_config,
      engine_settings.GetMainExecutorSettings().GetBackendConfig<GpuConfig>());
  const uint32_t default_max_top_k = gpu_config.max_top_k;

  // A smaller k keeps the default capacity.
  settings.sampler_top_k = 1;
  ASSERT_OK_AND_ASSIGN(engine_settings, CreateEngineSettings(settings));
  ASSERT_OK_AND_ASSIGN(
      gpu_config,
      engine_settings.GetMainExecutorSettings().GetBackendConfig<GpuConfig>());
  EXPECT_EQ(gpu_config.max_top_k, default_max_top_k);

  settings.sampler_top_k = default_max_top_k + 36;
  ASSERT_OK_AND_ASSIGN(engine_settings, CreateEngineSettings(settings));
  ASSERT_OK_AND_ASSIGN(
      gpu_config,
      engine_settings.GetMainExecutorSettings().GetBackendConfig<GpuConfig>());
  EXPECT_EQ(gpu_config.max_top_k, default_max_top_k + 36);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_InvalidSpeculativeLenience) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  for (const float lenience :
       {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
    settings.speculative_lenience = lenience;
    EXPECT_THAT(CreateEngineSettings(settings),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << lenience;
  }
  for (const float lenience : {0.0f, 0.5f, 1.0f}) {
    settings.speculative_lenience = lenience;
    EXPECT_OK(CreateEngineSettings(settings)) << lenience;
  }
}

TEST(LiteRtLmLibTest, CreateEngineSettings_MtpNumDraftTokens) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "gpu_artisan";

  // Unset leaves GpuArtisanConfig::num_draft_tokens at 0 (model/runtime
  // default).
  ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                       CreateEngineSettings(settings));
  ASSERT_OK_AND_ASSIGN(GpuArtisanConfig gpu_artisan_config,
                       engine_settings.GetMainExecutorSettings()
                           .GetBackendConfig<GpuArtisanConfig>());
  EXPECT_EQ(gpu_artisan_config.num_draft_tokens, 0);

  constexpr int kMaxDraftTokens =
      static_cast<int>(GpuArtisanConfig::kMaxNumDraftTokens);
  for (const int num_draft_tokens : {1, 4, kMaxDraftTokens}) {
    settings.mtp_num_draft_tokens = num_draft_tokens;
    ASSERT_OK_AND_ASSIGN(engine_settings, CreateEngineSettings(settings));
    ASSERT_OK_AND_ASSIGN(gpu_artisan_config,
                         engine_settings.GetMainExecutorSettings()
                             .GetBackendConfig<GpuArtisanConfig>());
    EXPECT_EQ(gpu_artisan_config.num_draft_tokens, num_draft_tokens);
  }

  for (const int num_draft_tokens : {-1, 0, kMaxDraftTokens + 1}) {
    settings.mtp_num_draft_tokens = num_draft_tokens;
    EXPECT_THAT(CreateEngineSettings(settings),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << num_draft_tokens;
  }

  // Non-GPU_ARTISAN backends ignore valid overrides rather than failing.
  settings.backend = "cpu";
  settings.mtp_num_draft_tokens = 4;
  EXPECT_OK(CreateEngineSettings(settings));
}

TEST(LiteRtLmLibTest, CreateEngineSettings_BenchmarkParams) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.benchmark = true;
  settings.benchmark_prefill_tokens = 128;
  settings.benchmark_decode_tokens = 64;

  auto engine_settings_or = CreateEngineSettings(settings);
  ASSERT_OK(engine_settings_or.status());
  ASSERT_TRUE(engine_settings_or->IsBenchmarkEnabled());
  ASSERT_TRUE(engine_settings_or->GetBenchmarkParams().has_value());
  EXPECT_EQ(engine_settings_or->GetBenchmarkParams()->num_prefill_tokens(),
            128);
  EXPECT_EQ(engine_settings_or->GetBenchmarkParams()->num_decode_tokens(), 64);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_EnableDebugger) {
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();

  ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                       CreateEngineSettings(settings));
  EXPECT_FALSE(engine_settings.GetEnableDebugger());

  settings.cache_dir = "/tmp/cache";
  settings.enable_debugger = true;
  ASSERT_OK_AND_ASSIGN(engine_settings, CreateEngineSettings(settings));
  EXPECT_TRUE(engine_settings.GetEnableDebugger());
  EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetCacheDir(),
            "/tmp/cache");
}

TEST(LiteRtLmLibTest, CreateSessionConfig_Default) {
  LiteRtLmSettings settings;
  SessionConfig config = CreateSessionConfig(settings);

  EXPECT_EQ(config.GetNumOutputCandidates(), 1);
  EXPECT_EQ(config.GetSamplerBackend(), Backend::UNSPECIFIED);
  EXPECT_FALSE(config.VisionModalityEnabled());
  EXPECT_FALSE(config.AudioModalityEnabled());
}

TEST(LiteRtLmLibTest, CreateSessionConfig_InheritsSpeculativeDecodingMode) {
  // The mode is the engine's default; the session inherits it.
  LiteRtLmSettings settings;
  settings.speculative_decoding_mode = SpeculativeDecodingMode::kAdaptive;
  EXPECT_EQ(CreateSessionConfig(settings).GetSpeculativeDecodingConfig().mode,
            std::nullopt);
}

TEST(LiteRtLmLibTest, CreateEngineSettings_SpeculativeLenience) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                       CreateEngineSettings(settings));
  EXPECT_EQ(engine_settings.GetSpeculativeDecodingConfig().lenience,
            std::nullopt);

  // The lenience is the engine's default; the session inherits it.
  settings.speculative_lenience = 0.25f;
  ASSERT_OK_AND_ASSIGN(engine_settings, CreateEngineSettings(settings));
  EXPECT_EQ(engine_settings.GetSpeculativeDecodingConfig().lenience, 0.25f);
  EXPECT_EQ(
      CreateSessionConfig(settings).GetSpeculativeDecodingConfig().lenience,
      std::nullopt);
}

TEST(LiteRtLmLibTest, CreateSessionConfig_SamplerOverrides) {
  LiteRtLmSettings settings;
  EXPECT_EQ(CreateSessionConfig(settings).GetSamplerParams().type(),
            proto::SamplerParameters::TYPE_UNSPECIFIED);

  settings.sampler_top_k = 40;
  settings.sampler_temperature = 0.8;
  settings.sampler_seed = 7;
  const proto::SamplerParameters params =
      CreateSessionConfig(settings).GetSamplerParams();
  EXPECT_EQ(params.type(), proto::SamplerParameters::TOP_P);
  EXPECT_EQ(params.k(), 40);
  EXPECT_FLOAT_EQ(params.p(), 1.0f);
  EXPECT_FLOAT_EQ(params.temperature(), 0.8f);
  EXPECT_EQ(params.seed(), 7);

  // `--sampler_top_p` / `--sampler_temperature` without `--sampler_top_k`
  // request stochastic sampling, so top-k must not default to 1 (greedy).
  LiteRtLmSettings temperature_only;
  temperature_only.sampler_temperature = 0.8;
  const proto::SamplerParameters temperature_params =
      CreateSessionConfig(temperature_only).GetSamplerParams();
  EXPECT_EQ(temperature_params.type(), proto::SamplerParameters::TOP_P);
  EXPECT_EQ(temperature_params.k(), 40);
  EXPECT_FLOAT_EQ(temperature_params.p(), 1.0f);
  EXPECT_FLOAT_EQ(temperature_params.temperature(), 0.8f);
}

TEST(LiteRtLmLibTest, RunLiteRtLmWithInferredGemma3ModelType) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_no_model_type.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  // To save time on testing, and make sure we can end gracefully with this
  // test litertlm file, we only run 32 tokens.
  settings.max_num_tokens = 32;
  EXPECT_OK(RunLiteRtLm(settings));
}

TEST(LiteRtLmLibTest, RunLiteRtLmWithDeepseekMetadataTokenizer) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_deepseek_metadata_tokenizer.litertlm";
  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  // To save time on testing, and make sure we can end gracefully with this
  // test litertlm file, we only run 32 tokens.
  settings.max_num_tokens = 32;
  EXPECT_OK(RunLiteRtLm(settings));
}
TEST(PrintMessageTest, ContentArray) {
  json message = {
      {"role", "assistant"},
      {"content", json::array({{{"type", "text"}, {"text", "Hello "}},
                               {{"type", "text"}, {"text", "world!"}}})}};
  std::stringstream captured_output;
  CooptStdout coopt;
  EXPECT_OK(PrintMessage(message, captured_output));
  EXPECT_EQ(captured_output.str(), "Hello world!\n");
  EXPECT_EQ(coopt.GetOutput(),
            ColorYellow("Hello ") + ColorYellow("world!") + "\n");
}

TEST(PrintMessageTest, ContentObject) {
  json message = {{"role", "assistant"},
                  {"content", {{"type", "text"}, {"text", "Hello object!"}}}};
  std::stringstream captured_output;
  CooptStdout coopt;
  EXPECT_OK(PrintMessage(message, captured_output));
  EXPECT_EQ(captured_output.str(), "Hello object!\n");
  EXPECT_EQ(coopt.GetOutput(), ColorYellow("Hello object!") + "\n");
}

TEST(PrintMessageTest, ContentString) {
  json message = {{"role", "assistant"}, {"content", "Hello string!"}};
  std::stringstream captured_output;
  CooptStdout coopt;
  EXPECT_OK(PrintMessage(message, captured_output));
  EXPECT_EQ(captured_output.str(), "Hello string!\n");
  EXPECT_EQ(coopt.GetOutput(), ColorYellow("Hello string!") + "\n");
}

TEST(PrintMessageTest, ChannelsStreaming) {
  json message = {{"role", "assistant"},
                  {"channels", {{"thought", "Thinking... "}}}};
  std::stringstream captured_output;
  std::string active_channel;
  CooptStdout coopt;
  EXPECT_OK(PrintMessage(message, captured_output, &active_channel,
                         /*streaming=*/true));
  EXPECT_EQ(captured_output.str(), "Thinking... ");
  EXPECT_EQ(coopt.GetOutput(),
            ColorBlue("[thought] ") + ColorBlue("Thinking... "));
  EXPECT_EQ(active_channel, "thought");

  // Next chunk in same channel
  json message2 = {{"role", "assistant"},
                   {"channels", {{"thought", "more thinking."}}}};
  EXPECT_OK(PrintMessage(message2, captured_output, &active_channel,
                         /*streaming=*/true));
  EXPECT_EQ(captured_output.str(), "Thinking... more thinking.");
  EXPECT_EQ(coopt.GetOutput(), ColorBlue("[thought] ") +
                                   ColorBlue("Thinking... ") +
                                   ColorBlue("more thinking."));
  EXPECT_EQ(active_channel, "thought");

  // Switch channel
  json message3 = {{"role", "assistant"},
                   {"channels", {{"answer", "Final answer."}}}};
  EXPECT_OK(PrintMessage(message3, captured_output, &active_channel,
                         /*streaming=*/true));
  EXPECT_EQ(captured_output.str(), "Thinking... more thinking.Final answer.");
  EXPECT_EQ(coopt.GetOutput(),
            ColorBlue("[thought] ") + ColorBlue("Thinking... ") +
                ColorBlue("more thinking.") + ColorBlue("[/thought]") + "\n" +
                ColorBlue("[answer] ") + ColorBlue("Final answer."));
  EXPECT_EQ(active_channel, "answer");
}

TEST(PrintMessageTest, ChannelsNonStreaming) {
  json message = {{"role", "assistant"},
                  {"channels", {{"thought", "Thinking process."}}}};
  std::stringstream captured_output;
  CooptStdout coopt;
  EXPECT_OK(
      PrintMessage(message, captured_output, nullptr, /*streaming=*/false));
  EXPECT_EQ(captured_output.str(), "Thinking process.\n");
  EXPECT_EQ(coopt.GetOutput(),
            ColorBlue("[thought] Thinking process.[/thought]") + "\n");
}

TEST(PrintMessageTest, BothContentAndChannels) {
  json message = {{"role", "assistant"},
                  {"content", "Final answer."},
                  {"channels", {{"thought", "Thinking process."}}}};
  std::stringstream captured_output;
  CooptStdout coopt;
  EXPECT_OK(
      PrintMessage(message, captured_output, nullptr, /*streaming=*/false));
  EXPECT_EQ(captured_output.str(), "Thinking process.Final answer.\n");
  EXPECT_EQ(coopt.GetOutput(),
            ColorBlue("[thought] Thinking process.[/thought]") + "\n" +
                ColorYellow("Final answer.") + "\n");
}

TEST(PrintMessageTest, ToolCall) {
  json message = {{"role", "assistant"}, {"tool_calls", json::array()}};
  std::stringstream captured_output;
  CooptStdout coopt;
  EXPECT_OK(PrintMessage(message, captured_output));
  EXPECT_EQ(captured_output.str(), "");
  EXPECT_EQ(coopt.GetOutput(), "");
}

TEST(PrintMessageTest, InvalidMessage) {
  json message = {{"role", "assistant"}};
  std::stringstream captured_output;
  EXPECT_THAT(PrintMessage(message, captured_output),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(PrintMessageTest, StreamingTransitionChannelToContent) {
  std::stringstream captured_output;
  std::string active_channel = "thought";
  CooptStdout coopt;

  json message = {{"role", "assistant"}, {"content", "Final answer."}};
  EXPECT_OK(PrintMessage(message, captured_output, &active_channel,
                         /*streaming=*/true));
  EXPECT_EQ(captured_output.str(), "Final answer.");
  EXPECT_EQ(coopt.GetOutput(),
            ColorBlue("[/thought]") + "\n" + ColorYellow("Final answer."));
  EXPECT_EQ(active_channel, "");
}

TEST(LiteRtLmLibTest, CreateEngineSettingsAppendChunksValidation) {
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  LiteRtLmSettings valid;
  valid.model_path = model_path.string();
  valid.backend = "cpu";
  valid.disable_cache = true;
  valid.benchmark = true;
  valid.benchmark_prefill_tokens = 256;
  valid.benchmark_decode_tokens = 256;
  valid.benchmark_append_chunks = 4;
  ASSERT_OK_AND_ASSIGN(const EngineSettings engine_settings,
                       CreateEngineSettings(valid));
  ASSERT_TRUE(engine_settings.GetBenchmarkParams().has_value());

  LiteRtLmSettings invalid = valid;
  invalid.benchmark_append_chunks = -1;
  EXPECT_THAT(CreateEngineSettings(invalid),
              StatusIs(absl::StatusCode::kInvalidArgument));

  invalid = valid;
  invalid.benchmark = false;
  EXPECT_THAT(CreateEngineSettings(invalid),
              StatusIs(absl::StatusCode::kInvalidArgument));

  invalid = valid;
  invalid.use_session = true;
  EXPECT_THAT(CreateEngineSettings(invalid),
              StatusIs(absl::StatusCode::kInvalidArgument));

  invalid = valid;
  invalid.multi_turns = true;
  EXPECT_THAT(CreateEngineSettings(invalid),
              StatusIs(absl::StatusCode::kInvalidArgument));

  invalid = valid;
  invalid.input_prompt = "";
  EXPECT_THAT(CreateEngineSettings(invalid),
              StatusIs(absl::StatusCode::kInvalidArgument));

  invalid = valid;
  invalid.score_target_text = "target";
  EXPECT_THAT(CreateEngineSettings(invalid),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // test_lm.litertlm's default template does not support incremental prefill.
  EXPECT_THAT(RunLiteRtLm(valid), StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRtLmLibTest, LogMultiPrefillBenchmarkMetricsToLogSink) {
  const std::filesystem::path log_sink_path =
      std::filesystem::path(testing::TempDir()) / "multi_prefill_benchmark.log";
  std::filesystem::remove(log_sink_path);

  proto::BenchmarkParams params;
  params.set_num_prefill_tokens(256);
  params.set_num_decode_tokens(256);
  BenchmarkInfo info(params);
  for (int chunk = 0; chunk < 4; ++chunk) {
    ABSL_CHECK_OK(info.TimePrefillTurnStart());
    ABSL_CHECK_OK(info.TimePrefillTurnEnd(256));
  }
  ABSL_CHECK_OK(info.TimePrefillTurnStart());
  ABSL_CHECK_OK(info.TimePrefillTurnEnd(5));
  ABSL_CHECK_OK(info.TimeDecodeTurnStart());
  ABSL_CHECK_OK(info.TimeDecodeTurnEnd(256));

  LiteRtLmSettings settings;
  settings.backend = "gpu";
  settings.benchmark = true;
  settings.benchmark_prefill_tokens = 256;
  settings.benchmark_decode_tokens = 256;
  settings.benchmark_append_chunks = 4;
  settings.log_sink_file = log_sink_path.string();

  {
    FileLogSink sink(log_sink_path.string());
    absl::AddLogSink(&sink);
    LogBenchmarkInfo(info, settings);
    absl::RemoveLogSink(&sink);
  }

  std::ifstream log_file(log_sink_path);
  ASSERT_TRUE(log_file.is_open());
  const std::string log_contents((std::istreambuf_iterator<char>(log_file)),
                                 std::istreambuf_iterator<char>());
  EXPECT_THAT(log_contents,
              testing::HasSubstr(
                  "] Benchmark flags: "
                  "benchmark_prefill_tokens=256,benchmark_decode_tokens=256,"
                  "backend=gpu,append_chunks=4\n"));
  for (int i = 0; i < 5; ++i) {
    EXPECT_THAT(log_contents, testing::HasSubstr(absl::StrCat(
                                  "] Prefill speed turn ", i, ": ")));
  }
  EXPECT_THAT(log_contents, testing::HasSubstr("] Decode speed turn 0: "));
  EXPECT_THAT(log_contents,
              testing::Not(testing::HasSubstr("] Decode speed turn 1:")));
}

constexpr absl::string_view kMultiPrefillTestTemplate = R"jinja(
{%- if is_appending_to_prefill -%}
  {%- if is_first_part -%}<start_of_turn>{{ message.role + '\n' }}{%- endif -%}
  {%- if message.content is string -%}{{ message.content }}
  {%- else -%}{%- for item in message.content -%}{{ item.text }}{%- endfor -%}
  {%- endif -%}
  {%- if is_last_part -%}{{- '<end_of_turn>\n' -}}{%- endif -%}
{%- endif -%}
{%- if add_generation_prompt -%}{{- '<start_of_turn>model\n' -}}{%- endif -%}
)jinja";

TEST(LiteRtLmLibTest, RunSingleTurnConversationWithAppendChunks) {
  const std::filesystem::path model_path =
      std::filesystem::path(testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  LiteRtLmSettings base_settings;
  base_settings.model_path = model_path.string();
  base_settings.backend = "cpu";
  base_settings.disable_cache = true;
  base_settings.benchmark = true;
  base_settings.max_num_tokens = 128;
  base_settings.benchmark_prefill_tokens = 8;
  base_settings.benchmark_decode_tokens = 4;
  base_settings.benchmark_append_chunks = 4;

  ASSERT_OK_AND_ASSIGN(const EngineSettings engine_settings,
                       CreateEngineSettings(base_settings));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> engine,
                       CreateEngine(base_settings, engine_settings));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<int> closing_token_ids,
      engine->GetTokenizer().TextToTokenIds(
          "<end_of_turn>\n<start_of_turn>model\n"));
  std::vector<InputData> inputs;
  inputs.push_back(InputText(base_settings.input_prompt));
  ASSERT_OK_AND_ASSIGN(const json content_list,
                       BuildContentList(inputs, base_settings));

  SessionConfig session_config = CreateSessionConfig(base_settings);
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};

  for (const bool async_mode : {true, false}) {
    SCOPED_TRACE(absl::StrCat("async=", async_mode));
    LiteRtLmSettings settings = base_settings;
    settings.async = async_mode;
    ASSERT_OK_AND_ASSIGN(const ConversationConfig config,
                         ConversationConfig::Builder()
                             .SetSessionConfig(session_config)
                             .SetOverwritePromptTemplate(
                                 PromptTemplate(kMultiPrefillTestTemplate))
                             .Build(*engine));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Conversation> conversation,
                         Conversation::Create(*engine, config));

    ASSERT_OK_AND_ASSIGN(
        const Message reply,
        RunSingleTurnConversation(content_list, settings, engine.get(),
                                  conversation.get()));
    EXPECT_EQ(reply.value("role", ""), "assistant");

    ASSERT_OK_AND_ASSIGN(const BenchmarkInfo benchmark_info,
                         conversation->GetBenchmarkInfo());
    ASSERT_EQ(benchmark_info.GetTotalPrefillTurns(), 5);
    for (int turn = 0; turn < 4; ++turn) {
      ASSERT_OK_AND_ASSIGN(const BenchmarkTurnData prefill_turn,
                           benchmark_info.GetPrefillTurn(turn));
      EXPECT_EQ(prefill_turn.num_tokens, 8);
    }
    ASSERT_OK_AND_ASSIGN(const BenchmarkTurnData closing_prefill_turn,
                         benchmark_info.GetPrefillTurn(4));
    EXPECT_EQ(closing_prefill_turn.num_tokens, closing_token_ids.size());
    ASSERT_EQ(benchmark_info.GetTotalDecodeTurns(), 1);
    ASSERT_OK_AND_ASSIGN(const BenchmarkTurnData decode_turn,
                         benchmark_info.GetDecodeTurn(0));
    EXPECT_EQ(decode_turn.num_tokens, 4);
  }
}

struct ResolveThinkingConfigTestCase {
  std::string name;
  std::optional<bool> enable_thinking;
  std::optional<int> thinking_token_budget;
  absl::StatusCode expected_status = absl::StatusCode::kOk;
  std::optional<ThinkingConfig> expected_config = std::nullopt;
};

class ResolveThinkingConfigTest
    : public ::testing::TestWithParam<ResolveThinkingConfigTestCase> {};

TEST_P(ResolveThinkingConfigTest, ResolvesExpectedConfigOrError) {
  const ResolveThinkingConfigTestCase& test_case = GetParam();
  LiteRtLmSettings settings;
  settings.enable_thinking = test_case.enable_thinking;
  settings.thinking_token_budget = test_case.thinking_token_budget;

  if (test_case.expected_status != absl::StatusCode::kOk) {
    EXPECT_THAT(ResolveThinkingConfig(settings),
                StatusIs(test_case.expected_status));
    return;
  }
  ASSERT_OK_AND_ASSIGN(const std::optional<ThinkingConfig> config,
                       ResolveThinkingConfig(settings));
  if (!test_case.expected_config.has_value()) {
    EXPECT_EQ(config, std::nullopt);
    return;
  }
  ASSERT_TRUE(config.has_value());
  EXPECT_EQ(config->enable_thinking(),
            test_case.expected_config->enable_thinking());
  EXPECT_EQ(config->thinking_token_budget(),
            test_case.expected_config->thinking_token_budget());
}

INSTANTIATE_TEST_SUITE_P(
    LiteRtLmLibTest, ResolveThinkingConfigTest,
    ::testing::Values(
        ResolveThinkingConfigTestCase{
            .name = "BothUnsetUsesModelDefault",
            .enable_thinking = std::nullopt,
            .thinking_token_budget = std::nullopt,
            .expected_config = std::nullopt,
        },
        ResolveThinkingConfigTestCase{
            .name = "EnableTrueOnlyUsesUnlimitedBudget",
            .enable_thinking = true,
            .thinking_token_budget = std::nullopt,
            .expected_config = ThinkingConfig(true, -1),
        },
        ResolveThinkingConfigTestCase{
            .name = "EnableFalseOnlyUsesZeroBudget",
            .enable_thinking = false,
            .thinking_token_budget = std::nullopt,
            .expected_config = ThinkingConfig(false, 0),
        },
        ResolveThinkingConfigTestCase{
            .name = "PositiveBudgetOnlyEnablesThinking",
            .enable_thinking = std::nullopt,
            .thinking_token_budget = 256,
            .expected_config = ThinkingConfig(true, 256),
        },
        ResolveThinkingConfigTestCase{
            .name = "UnlimitedBudgetOnlyEnablesThinking",
            .enable_thinking = std::nullopt,
            .thinking_token_budget = -1,
            .expected_config = ThinkingConfig(true, -1),
        },
        ResolveThinkingConfigTestCase{
            .name = "ZeroBudgetOnlyDisablesThinking",
            .enable_thinking = std::nullopt,
            .thinking_token_budget = 0,
            .expected_config = ThinkingConfig(false, 0),
        },
        ResolveThinkingConfigTestCase{
            .name = "EnableTrueWithPositiveBudget",
            .enable_thinking = true,
            .thinking_token_budget = 128,
            .expected_config = ThinkingConfig(true, 128),
        },
        ResolveThinkingConfigTestCase{
            .name = "EnableTrueWithUnlimitedBudget",
            .enable_thinking = true,
            .thinking_token_budget = -1,
            .expected_config = ThinkingConfig(true, -1),
        },
        ResolveThinkingConfigTestCase{
            .name = "EnableFalseWithZeroBudget",
            .enable_thinking = false,
            .thinking_token_budget = 0,
            .expected_config = ThinkingConfig(false, 0),
        },
        ResolveThinkingConfigTestCase{
            .name = "RejectsEnableTrueWithZeroBudget",
            .enable_thinking = true,
            .thinking_token_budget = 0,
            .expected_status = absl::StatusCode::kInvalidArgument,
        },
        ResolveThinkingConfigTestCase{
            .name = "RejectsEnableFalseWithPositiveBudget",
            .enable_thinking = false,
            .thinking_token_budget = 128,
            .expected_status = absl::StatusCode::kInvalidArgument,
        },
        ResolveThinkingConfigTestCase{
            .name = "RejectsEnableFalseWithUnlimitedBudget",
            .enable_thinking = false,
            .thinking_token_budget = -1,
            .expected_status = absl::StatusCode::kInvalidArgument,
        },
        ResolveThinkingConfigTestCase{
            .name = "RejectsBudgetBelowMinusOne",
            .enable_thinking = std::nullopt,
            .thinking_token_budget = -2,
            .expected_status = absl::StatusCode::kInvalidArgument,
        }),
    [](const ::testing::TestParamInfo<ResolveThinkingConfigTestCase>& info) {
      return info.param.name;
    });

TEST(LiteRtLmLibTest, CreateEngineSettingsRejectsInvalidThinkingTokenBudget) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  settings.disable_cache = true;
  settings.thinking_token_budget = -2;
  EXPECT_THAT(CreateEngineSettings(settings),
              StatusIs(absl::StatusCode::kInvalidArgument));

  settings.enable_thinking = true;
  settings.thinking_token_budget = 0;
  EXPECT_THAT(CreateEngineSettings(settings),
              StatusIs(absl::StatusCode::kInvalidArgument));

  settings.enable_thinking = false;
  settings.thinking_token_budget = 64;
  EXPECT_THAT(CreateEngineSettings(settings),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRtLmLibTest, RunLiteRtLm_EnableThinking) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";

  LiteRtLmSettings settings;
  settings.model_path = model_path.string();
  settings.backend = "cpu";
  settings.disable_cache = true;
  settings.max_num_tokens = 32;

  // Default (std::nullopt) leaves thinking_config unset to use model default.
  EXPECT_EQ(settings.enable_thinking, std::nullopt);
  EXPECT_EQ(settings.thinking_token_budget, std::nullopt);
  EXPECT_OK(RunLiteRtLm(settings));

  // Explicitly enabled.
  settings.enable_thinking = true;
  EXPECT_OK(RunLiteRtLm(settings));

  // Explicitly enabled with a bounded token budget.
  settings.thinking_token_budget = 16;
  EXPECT_OK(RunLiteRtLm(settings));

  // Explicitly disabled.
  settings.enable_thinking = false;
  settings.thinking_token_budget = std::nullopt;
  EXPECT_OK(RunLiteRtLm(settings));

  // Budget-only configuration.
  settings.enable_thinking = std::nullopt;
  settings.thinking_token_budget = 0;
  EXPECT_OK(RunLiteRtLm(settings));

  // Invalid budget is rejected.
  settings.thinking_token_budget = -2;
  EXPECT_THAT(RunLiteRtLm(settings),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BuildOptionalArgsTest, PopulatesVisualTokenBudgetForModelTypes) {
  LiteRtLmSettings settings;
  settings.visual_token_budget = 256;
  settings.max_output_tokens = 128;

  {
    proto::LlmModelType model_type;
    model_type.mutable_generic_model();
    OptionalArgs args = BuildOptionalArgs(settings, model_type);
    EXPECT_THAT(args.max_output_tokens, Optional(128));
    ASSERT_TRUE(args.args.has_value());
    ASSERT_TRUE(
        std::holds_alternative<GenericDataProcessorArguments>(*args.args));
    EXPECT_THAT(
        std::get<GenericDataProcessorArguments>(*args.args).visual_token_budget,
        Optional(256));
  }
  {
    proto::LlmModelType model_type;
    model_type.mutable_gemma4();
    OptionalArgs args = BuildOptionalArgs(settings, model_type);
    ASSERT_TRUE(args.args.has_value());
    ASSERT_TRUE(
        std::holds_alternative<Gemma4DataProcessorArguments>(*args.args));
    EXPECT_THAT(
        std::get<Gemma4DataProcessorArguments>(*args.args).visual_token_budget,
        Optional(256));
  }
  {
    proto::LlmModelType model_type;
    model_type.mutable_qwen4();
    OptionalArgs args = BuildOptionalArgs(settings, model_type);
    ASSERT_TRUE(args.args.has_value());
    ASSERT_TRUE(
        std::holds_alternative<Qwen4DataProcessorArguments>(*args.args));
    EXPECT_THAT(
        std::get<Qwen4DataProcessorArguments>(*args.args).visual_token_budget,
        Optional(256));
  }
  {
    LiteRtLmSettings default_settings;
    proto::LlmModelType model_type;
    model_type.mutable_generic_model();
    OptionalArgs args = BuildOptionalArgs(default_settings, model_type);
    EXPECT_EQ(args.max_output_tokens, std::nullopt);
    EXPECT_FALSE(args.args.has_value());
  }
}

}  // namespace
}  // namespace lm
}  // namespace litert
