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

#include <optional>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/litert_lm_main_flags.h"
#include "runtime/engine/shared_flags.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/mtp_gating_policy.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::FloatEq;
using ::testing::status::StatusIs;

// Restores modified Abseil flags explicitly so subcases and `--gtest_repeat`
// stay isolated even on platforms where Abseil flag reflection is stripped.
class ScopedSpeculativeAndMtpGatingFlagReset {
 public:
  ScopedSpeculativeAndMtpGatingFlagReset()
      : speculative_decoding_(absl::GetFlag(FLAGS_speculative_decoding)),
        enable_speculative_decoding_(
            absl::GetFlag(FLAGS_enable_speculative_decoding)),
        speculative_lenience_(absl::GetFlag(FLAGS_speculative_lenience)),
        mtp_gating_half_life_(absl::GetFlag(FLAGS_mtp_gating_half_life)),
        mtp_gating_deadband_(absl::GetFlag(FLAGS_mtp_gating_deadband)),
        mtp_gating_margin_(absl::GetFlag(FLAGS_mtp_gating_margin)),
        mtp_gating_probe_interval_(
            absl::GetFlag(FLAGS_mtp_gating_probe_interval)),
        mtp_gating_probe_length_(absl::GetFlag(FLAGS_mtp_gating_probe_length)),
        mtp_gating_forced_switch_period_(
            absl::GetFlag(FLAGS_mtp_gating_forced_switch_period)) {}

  ~ScopedSpeculativeAndMtpGatingFlagReset() {
    absl::SetFlag(&FLAGS_speculative_decoding, speculative_decoding_);
    absl::SetFlag(&FLAGS_enable_speculative_decoding,
                  enable_speculative_decoding_);
    absl::SetFlag(&FLAGS_speculative_lenience, speculative_lenience_);
    absl::SetFlag(&FLAGS_mtp_gating_half_life, mtp_gating_half_life_);
    absl::SetFlag(&FLAGS_mtp_gating_deadband, mtp_gating_deadband_);
    absl::SetFlag(&FLAGS_mtp_gating_margin, mtp_gating_margin_);
    absl::SetFlag(&FLAGS_mtp_gating_probe_interval, mtp_gating_probe_interval_);
    absl::SetFlag(&FLAGS_mtp_gating_probe_length, mtp_gating_probe_length_);
    absl::SetFlag(&FLAGS_mtp_gating_forced_switch_period,
                  mtp_gating_forced_switch_period_);
  }

  ScopedSpeculativeAndMtpGatingFlagReset(
      const ScopedSpeculativeAndMtpGatingFlagReset&) = delete;
  ScopedSpeculativeAndMtpGatingFlagReset& operator=(
      const ScopedSpeculativeAndMtpGatingFlagReset&) = delete;

 private:
  std::string speculative_decoding_;
  bool enable_speculative_decoding_;
  std::optional<double> speculative_lenience_;
  std::optional<double> mtp_gating_half_life_;
  std::optional<double> mtp_gating_deadband_;
  std::optional<double> mtp_gating_margin_;
  std::optional<int> mtp_gating_probe_interval_;
  std::optional<int> mtp_gating_probe_length_;
  std::optional<int> mtp_gating_forced_switch_period_;
};

absl::StatusOr<EngineSettings> CreateDefaultCpuEngineSettings() {
  ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
                        ModelAssets::Create("test_model_path"));
  return EngineSettings::CreateDefault(std::move(model_assets), Backend::CPU);
}

TEST(LitertLmMainFlagsTest, DefaultsLeaveSpeculativeAndAdvancedSettingsUnset) {
  ScopedSpeculativeAndMtpGatingFlagReset flag_reset;
  ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                       CreateDefaultCpuEngineSettings());

  ASSERT_OK(ApplySpeculativeDecodingAndMtpGatingFlags(engine_settings));

  EXPECT_EQ(engine_settings.GetSpeculativeDecodingConfig(),
            SpeculativeDecodingConfig{});
  EXPECT_FALSE(engine_settings.GetMainExecutorSettings()
                   .GetAdvancedSettings()
                   .has_value());
}

TEST(LitertLmMainFlagsTest, ForwardsSpeculativeDecodingModeAndLenience) {
  {
    ScopedSpeculativeAndMtpGatingFlagReset flag_reset;
    ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                         CreateDefaultCpuEngineSettings());
    absl::SetFlag(&FLAGS_speculative_decoding, "adaptive");
    absl::SetFlag(&FLAGS_speculative_lenience, 0.25);

    ASSERT_OK(ApplySpeculativeDecodingAndMtpGatingFlags(engine_settings));

    const SpeculativeDecodingConfig& config =
        engine_settings.GetSpeculativeDecodingConfig();
    EXPECT_EQ(config.mode, SpeculativeDecodingMode::kAdaptive);
    ASSERT_TRUE(config.lenience.has_value());
    EXPECT_THAT(*config.lenience, FloatEq(0.25f));
  }

  {
    ScopedSpeculativeAndMtpGatingFlagReset flag_reset;
    ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                         CreateDefaultCpuEngineSettings());
    absl::SetFlag(&FLAGS_enable_speculative_decoding, true);

    ASSERT_OK(ApplySpeculativeDecodingAndMtpGatingFlags(engine_settings));

    EXPECT_EQ(engine_settings.GetSpeculativeDecodingConfig().mode,
              SpeculativeDecodingMode::kOn);
    EXPECT_FALSE(
        engine_settings.GetSpeculativeDecodingConfig().lenience.has_value());
  }

  {
    ScopedSpeculativeAndMtpGatingFlagReset flag_reset;
    ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                         CreateDefaultCpuEngineSettings());
    absl::SetFlag(&FLAGS_speculative_decoding, "off");
    absl::SetFlag(&FLAGS_enable_speculative_decoding, true);

    ASSERT_OK(ApplySpeculativeDecodingAndMtpGatingFlags(engine_settings));

    EXPECT_EQ(engine_settings.GetSpeculativeDecodingConfig().mode,
              SpeculativeDecodingMode::kOff);
  }
}

TEST(LitertLmMainFlagsTest,
     ForwardsMtpGatingConfigWhenAdvancedSettingsInitiallyUnset) {
  ScopedSpeculativeAndMtpGatingFlagReset flag_reset;
  ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                       CreateDefaultCpuEngineSettings());
  ASSERT_FALSE(engine_settings.GetMainExecutorSettings()
                   .GetAdvancedSettings()
                   .has_value());
  absl::SetFlag(&FLAGS_mtp_gating_half_life, 24.0);

  ASSERT_OK(ApplySpeculativeDecodingAndMtpGatingFlags(engine_settings));

  const std::optional<AdvancedSettings>& advanced =
      engine_settings.GetMainExecutorSettings().GetAdvancedSettings();
  ASSERT_TRUE(advanced.has_value());
  MtpGatingConfig expected_gating;
  expected_gating.ema_half_life_steps = 24.0;
  EXPECT_EQ(advanced->mtp_gating_config, expected_gating);
}

TEST(LitertLmMainFlagsTest,
     ForwardsMtpGatingConfigAndPreservesExistingAdvancedSettings) {
  ScopedSpeculativeAndMtpGatingFlagReset flag_reset;
  ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                       CreateDefaultCpuEngineSettings());
  AdvancedSettings initial_advanced;
  initial_advanced.allow_src_quantized_fc_conv_ops = true;
  initial_advanced.disable_delegate_clustering = true;
  initial_advanced.hint_kernel_batch_size = 8;
  initial_advanced.error_on_invalid_sampled_token_id = true;
  engine_settings.GetMutableMainExecutorSettings().SetAdvancedSettings(
      initial_advanced);

  absl::SetFlag(&FLAGS_speculative_decoding, "on");
  absl::SetFlag(&FLAGS_mtp_gating_half_life, 16.0);
  absl::SetFlag(&FLAGS_mtp_gating_deadband, 0.1);
  absl::SetFlag(&FLAGS_mtp_gating_margin, 0.2);
  absl::SetFlag(&FLAGS_mtp_gating_probe_interval, 32);
  absl::SetFlag(&FLAGS_mtp_gating_probe_length, 6);
  absl::SetFlag(&FLAGS_mtp_gating_forced_switch_period, 10);

  ASSERT_OK(ApplySpeculativeDecodingAndMtpGatingFlags(engine_settings));

  EXPECT_EQ(engine_settings.GetSpeculativeDecodingConfig().mode,
            SpeculativeDecodingMode::kOn);
  const std::optional<AdvancedSettings>& advanced =
      engine_settings.GetMainExecutorSettings().GetAdvancedSettings();
  ASSERT_TRUE(advanced.has_value());
  EXPECT_EQ(advanced->allow_src_quantized_fc_conv_ops, true);
  EXPECT_TRUE(advanced->disable_delegate_clustering);
  EXPECT_EQ(advanced->hint_kernel_batch_size, 8);
  EXPECT_TRUE(advanced->error_on_invalid_sampled_token_id);

  const MtpGatingConfig expected_gating{
      .ema_half_life_steps = 16.0,
      .deadband = 0.1,
      .profit_margin = 0.2,
      .probe_interval = 32,
      .probe_length = 6,
      .forced_switch_period = 10,
  };
  EXPECT_EQ(advanced->mtp_gating_config, expected_gating);
}

TEST(LitertLmMainFlagsTest, RejectsInvalidFlagsWithoutMutatingEngineSettings) {
  const SpeculativeDecodingConfig initial_speculative{
      .mode = SpeculativeDecodingMode::kOn,
      .lenience = 0.5f,
  };
  const AdvancedSettings initial_advanced{
      .disable_delegate_clustering = true,
      .mtp_gating_config = MtpGatingConfig{.probe_interval = 12},
  };

  {
    ScopedSpeculativeAndMtpGatingFlagReset flag_reset;
    ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                         CreateDefaultCpuEngineSettings());
    engine_settings.SetSpeculativeDecodingConfig(initial_speculative);
    engine_settings.GetMutableMainExecutorSettings().SetAdvancedSettings(
        initial_advanced);
    absl::SetFlag(&FLAGS_speculative_decoding, "invalid_mode");

    EXPECT_THAT(ApplySpeculativeDecodingAndMtpGatingFlags(engine_settings),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_EQ(engine_settings.GetSpeculativeDecodingConfig(),
              initial_speculative);
    EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetAdvancedSettings(),
              initial_advanced);
  }

  {
    ScopedSpeculativeAndMtpGatingFlagReset flag_reset;
    ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                         CreateDefaultCpuEngineSettings());
    engine_settings.SetSpeculativeDecodingConfig(initial_speculative);
    engine_settings.GetMutableMainExecutorSettings().SetAdvancedSettings(
        initial_advanced);
    absl::SetFlag(&FLAGS_speculative_lenience, 1.5);

    EXPECT_THAT(ApplySpeculativeDecodingAndMtpGatingFlags(engine_settings),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_EQ(engine_settings.GetSpeculativeDecodingConfig(),
              initial_speculative);
    EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetAdvancedSettings(),
              initial_advanced);
  }

  {
    ScopedSpeculativeAndMtpGatingFlagReset flag_reset;
    ASSERT_OK_AND_ASSIGN(EngineSettings engine_settings,
                         CreateDefaultCpuEngineSettings());
    engine_settings.SetSpeculativeDecodingConfig(initial_speculative);
    engine_settings.GetMutableMainExecutorSettings().SetAdvancedSettings(
        initial_advanced);
    absl::SetFlag(&FLAGS_speculative_decoding, "off");
    absl::SetFlag(&FLAGS_mtp_gating_deadband, -0.1);

    EXPECT_THAT(ApplySpeculativeDecodingAndMtpGatingFlags(engine_settings),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_EQ(engine_settings.GetSpeculativeDecodingConfig(),
              initial_speculative);
    EXPECT_EQ(engine_settings.GetMainExecutorSettings().GetAdvancedSettings(),
              initial_advanced);
  }
}

}  // namespace
}  // namespace litert::lm
