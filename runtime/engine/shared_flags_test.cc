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

#include "runtime/engine/shared_flags.h"

#include <optional>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/mtp_gating_policy.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

TEST(ParseSpeculativeDecodingFlagTest, UnsetUsesRuntimeDefault) {
  ASSERT_OK_AND_ASSIGN(const std::optional<SpeculativeDecodingMode> mode,
                       ParseSpeculativeDecodingFlag(""));
  EXPECT_EQ(mode, std::nullopt);
}

TEST(ParseSpeculativeDecodingFlagTest, ParsesModes) {
  EXPECT_THAT(ParseSpeculativeDecodingFlag("off"),
              IsOkAndHolds(SpeculativeDecodingMode::kOff));
  EXPECT_THAT(ParseSpeculativeDecodingFlag("on"),
              IsOkAndHolds(SpeculativeDecodingMode::kOn));
  EXPECT_THAT(ParseSpeculativeDecodingFlag("adaptive"),
              IsOkAndHolds(SpeculativeDecodingMode::kAdaptive));
}

TEST(ParseSpeculativeDecodingFlagTest, IsCaseInsensitive) {
  EXPECT_THAT(ParseSpeculativeDecodingFlag("OFF"),
              IsOkAndHolds(SpeculativeDecodingMode::kOff));
  EXPECT_THAT(ParseSpeculativeDecodingFlag("On"),
              IsOkAndHolds(SpeculativeDecodingMode::kOn));
  EXPECT_THAT(ParseSpeculativeDecodingFlag("ADAPTIVE"),
              IsOkAndHolds(SpeculativeDecodingMode::kAdaptive));
}

TEST(ParseSpeculativeDecodingFlagTest, RejectsOtherValues) {
  for (const char* value :
       {"true", "false", "always", "enabled", "disabled", "1", "0", "on "}) {
    EXPECT_THAT(ParseSpeculativeDecodingFlag(value),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << value;
  }
}

TEST(VisionBackendFlagTest, DoesNotEnableVisionByDefault) {
  EXPECT_EQ(absl::GetFlag(FLAGS_vision_backend), std::nullopt);
}

TEST(BenchmarkAppendChunksFlagTest, DefaultsToZeroAndSupportsOverride) {
  EXPECT_EQ(absl::GetFlag(FLAGS_benchmark_append_chunks), 0);
  absl::SetFlag(&FLAGS_benchmark_append_chunks, 4);
  EXPECT_EQ(absl::GetFlag(FLAGS_benchmark_append_chunks), 4);
  absl::SetFlag(&FLAGS_benchmark_append_chunks, 0);
}

TEST(SleepBetweenIterationsFlagTest, DefaultsToZeroAndSupportsOverride) {
  EXPECT_EQ(absl::GetFlag(FLAGS_sleep_between_iterations),
            absl::ZeroDuration());
  absl::SetFlag(&FLAGS_sleep_between_iterations, absl::Minutes(1));
  EXPECT_EQ(absl::GetFlag(FLAGS_sleep_between_iterations), absl::Seconds(60));
  absl::SetFlag(&FLAGS_sleep_between_iterations, absl::ZeroDuration());
}

TEST(EnableThinkingFlagTest, DefaultsToNulloptAndSupportsOverride) {
  EXPECT_EQ(absl::GetFlag(FLAGS_enable_thinking), std::nullopt);
  absl::SetFlag(&FLAGS_enable_thinking, true);
  EXPECT_THAT(absl::GetFlag(FLAGS_enable_thinking), testing::Optional(true));
  absl::SetFlag(&FLAGS_enable_thinking, false);
  EXPECT_THAT(absl::GetFlag(FLAGS_enable_thinking), testing::Optional(false));
  absl::SetFlag(&FLAGS_enable_thinking, std::nullopt);
  EXPECT_EQ(absl::GetFlag(FLAGS_enable_thinking), std::nullopt);
}

TEST(ThinkingTokenBudgetFlagTest, DefaultsToNulloptAndSupportsOverride) {
  EXPECT_EQ(absl::GetFlag(FLAGS_thinking_token_budget), std::nullopt);
  absl::SetFlag(&FLAGS_thinking_token_budget, -1);
  EXPECT_THAT(absl::GetFlag(FLAGS_thinking_token_budget),
              testing::Optional(-1));
  absl::SetFlag(&FLAGS_thinking_token_budget, 0);
  EXPECT_THAT(absl::GetFlag(FLAGS_thinking_token_budget), testing::Optional(0));
  absl::SetFlag(&FLAGS_thinking_token_budget, 256);
  EXPECT_THAT(absl::GetFlag(FLAGS_thinking_token_budget),
              testing::Optional(256));
  absl::SetFlag(&FLAGS_thinking_token_budget, std::nullopt);
  EXPECT_EQ(absl::GetFlag(FLAGS_thinking_token_budget), std::nullopt);
}

TEST(MtpNumDraftTokensFlagTest, DefaultsToNulloptAndSupportsOverride) {
  EXPECT_EQ(absl::GetFlag(FLAGS_mtp_num_draft_tokens), std::nullopt);
  absl::SetFlag(&FLAGS_mtp_num_draft_tokens, 4);
  EXPECT_THAT(absl::GetFlag(FLAGS_mtp_num_draft_tokens), testing::Optional(4));
  absl::SetFlag(&FLAGS_mtp_num_draft_tokens, std::nullopt);
  EXPECT_EQ(absl::GetFlag(FLAGS_mtp_num_draft_tokens), std::nullopt);
}
TEST(ApplyLiteRtLibDirFlagsTest, PreservesExistingDirsWhenFlagsEmpty) {
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets, ModelAssets::Create("/model"));
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings,
                       LlmExecutorSettings::CreateDefault(
                           std::move(model_assets), Backend::NPU));
  settings.SetLitertDispatchLibDir("/preset/dispatch");
  settings.SetLitertCompilerLibDir("/preset/compiler");

  absl::SetFlag(&FLAGS_litert_dispatch_lib_dir, "");
  absl::SetFlag(&FLAGS_litert_compiler_lib_dir, "");
  ApplyLiteRtLibDirFlags(settings);

  EXPECT_EQ(settings.GetLitertDispatchLibDir(), "/preset/dispatch");
  EXPECT_EQ(settings.GetLitertCompilerLibDir(), "/preset/compiler");
}

TEST(ApplyLiteRtLibDirFlagsTest, AppliesNonEmptyDispatchAndCompilerDirs) {
  ASSERT_OK_AND_ASSIGN(ModelAssets model_assets, ModelAssets::Create("/model"));
  ASSERT_OK_AND_ASSIGN(LlmExecutorSettings settings,
                       LlmExecutorSettings::CreateDefault(
                           std::move(model_assets), Backend::NPU));

  absl::SetFlag(&FLAGS_litert_dispatch_lib_dir, "/custom/dispatch");
  absl::SetFlag(&FLAGS_litert_compiler_lib_dir, "/custom/compiler");
  ApplyLiteRtLibDirFlags(settings);

  EXPECT_EQ(settings.GetLitertDispatchLibDir(), "/custom/dispatch");
  EXPECT_EQ(settings.GetLitertCompilerLibDir(), "/custom/compiler");

  absl::SetFlag(&FLAGS_litert_dispatch_lib_dir, "");
  absl::SetFlag(&FLAGS_litert_compiler_lib_dir, "");
}

TEST(ParseSpeculativeAndGatingFlagsTest, ResolvesAndValidatesSpeculativeFlags) {
  absl::SetFlag(&FLAGS_speculative_decoding, "");
  absl::SetFlag(&FLAGS_enable_speculative_decoding, false);
  absl::SetFlag(&FLAGS_speculative_lenience, std::nullopt);
  ASSERT_OK_AND_ASSIGN(SpeculativeDecodingConfig defaults,
                       ParseSpeculativeDecodingFlags());
  EXPECT_EQ(defaults.mode, std::nullopt);
  EXPECT_EQ(defaults.lenience, std::nullopt);

  // Deprecated boolean maps to kOn when mode is unset; explicit mode wins.
  absl::SetFlag(&FLAGS_enable_speculative_decoding, true);
  absl::SetFlag(&FLAGS_speculative_lenience, 0.25);
  ASSERT_OK_AND_ASSIGN(SpeculativeDecodingConfig legacy_on,
                       ParseSpeculativeDecodingFlags());
  EXPECT_EQ(legacy_on.mode, SpeculativeDecodingMode::kOn);
  EXPECT_THAT(legacy_on.lenience, testing::Optional(testing::FloatEq(0.25f)));

  absl::SetFlag(&FLAGS_speculative_decoding, "adaptive");
  ASSERT_OK_AND_ASSIGN(SpeculativeDecodingConfig explicit_mode,
                       ParseSpeculativeDecodingFlags());
  EXPECT_EQ(explicit_mode.mode, SpeculativeDecodingMode::kAdaptive);

  // Out-of-range lenience fails closed.
  for (double bad_lenience : {-0.01, 1.01}) {
    absl::SetFlag(&FLAGS_speculative_lenience, bad_lenience);
    EXPECT_THAT(ParseSpeculativeDecodingFlags(),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Restore clean flag defaults before leaving test.
  absl::SetFlag(&FLAGS_speculative_decoding, "");
  absl::SetFlag(&FLAGS_enable_speculative_decoding, false);
  absl::SetFlag(&FLAGS_speculative_lenience, std::nullopt);
}

TEST(ParseSpeculativeAndGatingFlagsTest, ResolvesAndValidatesMtpGatingFlags) {
  absl::SetFlag(&FLAGS_mtp_gating_half_life, std::nullopt);
  absl::SetFlag(&FLAGS_mtp_gating_deadband, std::nullopt);
  absl::SetFlag(&FLAGS_mtp_gating_margin, std::nullopt);
  absl::SetFlag(&FLAGS_mtp_gating_probe_interval, std::nullopt);
  absl::SetFlag(&FLAGS_mtp_gating_probe_length, std::nullopt);
  absl::SetFlag(&FLAGS_mtp_gating_forced_switch_period, std::nullopt);
  EXPECT_THAT(ParseMtpGatingFlags(), IsOkAndHolds(std::nullopt));

  absl::SetFlag(&FLAGS_mtp_gating_half_life, 8.0);
  absl::SetFlag(&FLAGS_mtp_gating_forced_switch_period, 16);
  ASSERT_OK_AND_ASSIGN(std::optional<MtpGatingConfig> gating,
                       ParseMtpGatingFlags());
  ASSERT_TRUE(gating.has_value());
  EXPECT_EQ(gating->ema_half_life_steps, 8.0);
  EXPECT_EQ(gating->forced_switch_period, 16);

  absl::SetFlag(&FLAGS_mtp_gating_probe_length, 0);
  EXPECT_THAT(ParseMtpGatingFlags(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  absl::SetFlag(&FLAGS_mtp_gating_half_life, std::nullopt);
  absl::SetFlag(&FLAGS_mtp_gating_forced_switch_period, std::nullopt);
  absl::SetFlag(&FLAGS_mtp_gating_probe_length, std::nullopt);
}

}  // namespace
}  // namespace litert::lm
