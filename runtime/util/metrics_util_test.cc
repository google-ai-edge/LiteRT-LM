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

#include "runtime/util/metrics_util.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "runtime/engine/io_types.h"
#include "runtime/engine/litert_lm_lib.h"
#include "runtime/proto/engine.pb.h"
#include "runtime/proto/litert_lm_metrics.pb.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::Contains;
using ::testing::FloatEq;
using ::testing::Pair;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;

TEST(MetricsUtilTest, EmptyMetrics) {
  LitertLmMetrics metrics;
  metrics.peak_mem_mb = 12.5f;
  metrics.peak_private_mb = 10.0f;
  metrics.peak_accelerator_mb = 512.25f;
  metrics.peak_accelerator_breakdown_mb = {{"local", 500.0f},
                                           {"non-local", 12.25f}};

  ASSERT_OK_AND_ASSIGN(auto proto, ToProto(metrics));

  EXPECT_THAT(proto.peak_mem_mb(), FloatEq(12.5f));
  EXPECT_THAT(proto.peak_private_mb(), FloatEq(10.0f));
  EXPECT_THAT(proto.peak_accelerator_mb(), FloatEq(512.25f));
  EXPECT_THAT(proto.peak_accelerator_breakdown_mb(),
              UnorderedElementsAre(Pair("local", FloatEq(500.0f)),
                                   Pair("non-local", FloatEq(12.25f))));
  EXPECT_FALSE(proto.has_benchmark_params());
  EXPECT_THAT(proto.init_phase_durations_us(), SizeIs(0));
  EXPECT_THAT(proto.mark_durations_us(), SizeIs(0));
}

TEST(MetricsUtilTest, UnsupportedAcceleratorMemoryLeavesFieldsEmpty) {
  LitertLmMetrics metrics;

  ASSERT_OK_AND_ASSIGN(auto proto, ToProto(metrics));

  EXPECT_FALSE(proto.has_peak_accelerator_mb());
  EXPECT_THAT(proto.peak_accelerator_breakdown_mb(), SizeIs(0));
}

TEST(MetricsUtilTest, ZeroAcceleratorMemoryIsDistinctFromUnsupported) {
  LitertLmMetrics metrics;
  metrics.peak_accelerator_mb = 0.0f;

  ASSERT_OK_AND_ASSIGN(auto proto, ToProto(metrics));

  EXPECT_TRUE(proto.has_peak_accelerator_mb());
  EXPECT_THAT(proto.peak_accelerator_mb(), FloatEq(0.0f));
}

TEST(MetricsUtilTest, PopulatedMemorySplitsAreSerialized) {
  LitertLmMetrics metrics;
  metrics.peak_mem_mb = 1548.0f;
  metrics.peak_private_mb = 783.5f;
  metrics.peak_resident_ram_mb = MemorySplitMb{
      .total_mb = 1548.0f,
      .cpu_mb = 352.5f,
      .accelerator_mb = 1195.5f,
  };
  metrics.peak_os_attributed_mb = MemorySplitMb{
      .total_mb = 783.5f,
      .cpu_mb = 353.0f,
      .accelerator_mb = 430.5f,
  };

  ASSERT_OK_AND_ASSIGN(proto::LitertLmMetrics proto, ToProto(metrics));

  ASSERT_TRUE(proto.has_peak_resident_ram_mb());
  EXPECT_THAT(proto.peak_resident_ram_mb().total_mb(), FloatEq(1548.0f));
  EXPECT_THAT(proto.peak_resident_ram_mb().cpu_mb(), FloatEq(352.5f));
  EXPECT_THAT(proto.peak_resident_ram_mb().accelerator_mb(), FloatEq(1195.5f));
  ASSERT_TRUE(proto.has_peak_os_attributed_mb());
  EXPECT_THAT(proto.peak_os_attributed_mb().total_mb(), FloatEq(783.5f));
  EXPECT_THAT(proto.peak_os_attributed_mb().cpu_mb(), FloatEq(353.0f));
  EXPECT_THAT(proto.peak_os_attributed_mb().accelerator_mb(), FloatEq(430.5f));
  EXPECT_THAT(proto.peak_mem_mb(), FloatEq(1548.0f));
  EXPECT_THAT(proto.peak_private_mb(), FloatEq(783.5f));
}

TEST(MetricsUtilTest, UnsetMemorySplitsRemainUnsetInProto) {
  LitertLmMetrics metrics;

  ASSERT_OK_AND_ASSIGN(proto::LitertLmMetrics proto, ToProto(metrics));

  EXPECT_FALSE(proto.has_peak_resident_ram_mb());
  EXPECT_FALSE(proto.has_peak_os_attributed_mb());
}

TEST(MetricsUtilTest, ZeroMemorySplitsAreDistinctFromUnset) {
  LitertLmMetrics metrics;
  metrics.peak_resident_ram_mb = MemorySplitMb{0.0f, 0.0f, 0.0f};
  metrics.peak_os_attributed_mb = MemorySplitMb{0.0f, 0.0f, 0.0f};

  ASSERT_OK_AND_ASSIGN(proto::LitertLmMetrics proto, ToProto(metrics));

  ASSERT_TRUE(proto.has_peak_resident_ram_mb());
  EXPECT_THAT(proto.peak_resident_ram_mb().total_mb(), FloatEq(0.0f));
  EXPECT_THAT(proto.peak_resident_ram_mb().cpu_mb(), FloatEq(0.0f));
  EXPECT_THAT(proto.peak_resident_ram_mb().accelerator_mb(), FloatEq(0.0f));
  ASSERT_TRUE(proto.has_peak_os_attributed_mb());
  EXPECT_THAT(proto.peak_os_attributed_mb().total_mb(), FloatEq(0.0f));
  EXPECT_THAT(proto.peak_os_attributed_mb().cpu_mb(), FloatEq(0.0f));
  EXPECT_THAT(proto.peak_os_attributed_mb().accelerator_mb(), FloatEq(0.0f));
}

TEST(MetricsUtilTest, WithBenchmarkInfo) {
  proto::BenchmarkParams params;
  params.set_num_prefill_tokens(128);
  params.set_num_decode_tokens(256);

  BenchmarkInfo info(params);

  // Simulate some init phases & turns
  ASSERT_OK(info.TimeInitPhaseStart(BenchmarkInfo::InitPhase::kTotal));
  ASSERT_OK(info.InitPhaseRecord(BenchmarkInfo::InitPhase::kModelAssets,
                                 absl::Microseconds(100)));

  ASSERT_OK(info.TimePrefillTurnStart());
  absl::SleepFor(absl::Milliseconds(2));
  ASSERT_OK(info.TimePrefillTurnEnd(100));

  ASSERT_OK(info.TimeDecodeTurnStart());
  absl::SleepFor(absl::Milliseconds(2));
  info.TimeInitToFirstTokenEnd();
  ASSERT_OK(info.TimeDecodeTurnEnd(1));

  ASSERT_OK(info.TimeMarkDelta("test_mark"));
  absl::SleepFor(absl::Milliseconds(2));
  ASSERT_OK(info.TimeMarkDelta("test_mark"));

  LitertLmMetrics metrics;
  metrics.peak_mem_mb = 100.0f;
  metrics.peak_private_mb = 80.0f;
  metrics.benchmark_info = info;

  ASSERT_OK_AND_ASSIGN(auto proto, ToProto(metrics));

  EXPECT_THAT(proto.peak_mem_mb(), FloatEq(100.0f));
  EXPECT_THAT(proto.peak_private_mb(), FloatEq(80.0f));
  EXPECT_TRUE(proto.has_benchmark_params());
  EXPECT_EQ(proto.benchmark_params().num_prefill_tokens(), 128);
  EXPECT_EQ(proto.benchmark_params().num_decode_tokens(), 256);

  EXPECT_THAT(proto.init_phase_durations_us(), SizeIs(1));
  EXPECT_THAT(proto.init_phase_durations_us(),
              Contains(Pair("Init Model assets", 100)));
  EXPECT_THAT(proto.mark_durations_us().size(), 1);
  EXPECT_THAT(proto.mark_durations_us(), Contains(testing::Key("test_mark")));
  EXPECT_GT(proto.mark_durations_us().at("test_mark"), 0);

  EXPECT_EQ(proto.prefill_turns().size(), 1);
  EXPECT_EQ(proto.prefill_turns(0).num_tokens(), 100);
  EXPECT_EQ(proto.prefill_turns(0).tokens_per_second(),
            info.GetPrefillTokensPerSec(0));

  EXPECT_EQ(proto.decode_turns().size(), 1);
  EXPECT_EQ(proto.decode_turns(0).num_tokens(), 1);
  EXPECT_EQ(proto.decode_turns(0).tokens_per_second(),
            info.GetDecodeTokensPerSec(0));
  EXPECT_EQ(proto.text_to_token_ids_turns().size(), 0);

  EXPECT_EQ(proto.time_to_first_token_seconds(), info.GetTimeToFirstToken());
  EXPECT_GT(proto.init_to_first_token_seconds(), 0.0);
  EXPECT_EQ(proto.init_to_first_token_seconds(),
            absl::ToDoubleSeconds(info.GetInitToFirstTokenTime()));
}

TEST(MetricsUtilTest, VectorToProtoList) {
  LitertLmMetrics m1;
  m1.peak_mem_mb = 1.0f;
  LitertLmMetrics m2;
  m2.peak_mem_mb = 2.0f;

  ASSERT_OK_AND_ASSIGN(auto proto, ToProtoList({m1, m2}));

  EXPECT_EQ(proto.metrics_size(), 2);
  EXPECT_THAT(proto.metrics(0).peak_mem_mb(), FloatEq(1.0f));
  EXPECT_THAT(proto.metrics(1).peak_mem_mb(), FloatEq(2.0f));
}

}  // namespace
}  // namespace litert::lm
