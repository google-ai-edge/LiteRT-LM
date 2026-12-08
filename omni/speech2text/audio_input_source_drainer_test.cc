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

#include "omni/speech2text/audio_input_source_drainer.h"

#include <cstddef>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "omni/omni_session.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::asr {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Not;

class FakeInputSource : public OmniSession::InputSource {
 public:
  void Push(OmniSession::Input item) { PushOutput(std::move(item)); }

  void EnqueueScheduleAction(
      std::function<absl::Status(FakeInputSource&)> action) {
    schedule_actions_.push_back(std::move(action));
  }

  void set_need_schedule(bool need_schedule) { need_schedule_ = need_schedule; }

  int schedule_calls() const { return schedule_calls_; }
  int reset_calls() const { return reset_calls_; }

 protected:
  bool NeedScheduleInternal() const override {
    return need_schedule_ || !schedule_actions_.empty();
  }

  absl::Status ScheduleInternal() override {
    ++schedule_calls_;
    if (schedule_actions_.empty()) {
      SetState(State::kIdle);
      return absl::NotFoundError("empty");
    }
    auto action = std::move(schedule_actions_.front());
    schedule_actions_.pop_front();
    absl::Status status = action(*this);
    SetState(State::kIdle);
    return status;
  }

  void ResetInternal() override {
    ++reset_calls_;
    schedule_actions_.clear();
    need_schedule_ = false;
  }

 private:
  std::deque<std::function<absl::Status(FakeInputSource&)>> schedule_actions_;
  bool need_schedule_ = false;
  int schedule_calls_ = 0;
  int reset_calls_ = 0;
};

TEST(AudioInputSourceDrainerTest, CreateRejectsInvalidArguments) {
  EXPECT_THAT(AudioInputSourceDrainer::Create(/*input_source=*/nullptr,
                                              /*target_sample_rate_hz=*/16000),
              StatusIs(absl::StatusCode::kInvalidArgument));

  FakeInputSource src;
  EXPECT_THAT(
      AudioInputSourceDrainer::Create(&src, /*target_sample_rate_hz=*/0),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      AudioInputSourceDrainer::Create(&src, /*target_sample_rate_hz=*/-16000),
      StatusIs(absl::StatusCode::kInvalidArgument));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AudioInputSourceDrainer> drainer,
      AudioInputSourceDrainer::Create(&src, /*target_sample_rate_hz=*/16000));
  EXPECT_EQ(drainer->target_sample_rate_hz(), 16000);
  EXPECT_EQ(drainer->input_sample_rate_hz(), 16000);
  EXPECT_FALSE(drainer->end_of_input());
}

TEST(AudioInputSourceDrainerTest, SameRatePassThroughAndEmptyPcmChunk) {
  FakeInputSource src;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AudioInputSourceDrainer> drainer,
      AudioInputSourceDrainer::Create(&src, /*target_sample_rate_hz=*/16000));

  src.Push(OmniSession::AudioInputMetadata{.sample_rate_hz = 16000,
                                           .num_channels = 1});
  src.Push(OmniSession::AudioInput{.pcm_samples = {}});
  src.Push(OmniSession::AudioInput{.pcm_samples = {0.1f, -0.2f, 0.3f}});
  src.Push(OmniSession::EndOfInputTurn{});

  int callback_count = 0;
  std::vector<float> received;
  EXPECT_OK(drainer->Drain(
      /*stop_when_ready=*/false, []() { return false; },
      [&](absl::Span<const float> pcm) {
        ++callback_count;
        received.insert(received.end(), pcm.begin(), pcm.end());
        return absl::OkStatus();
      }));

  EXPECT_EQ(callback_count, 1);
  EXPECT_THAT(received, ElementsAre(0.1f, -0.2f, 0.3f));
  EXPECT_TRUE(drainer->end_of_input());
}

TEST(AudioInputSourceDrainerTest, ResamplesAndStopsWhenReady) {
  FakeInputSource src;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AudioInputSourceDrainer> drainer,
      AudioInputSourceDrainer::Create(&src, /*target_sample_rate_hz=*/16000));

  src.Push(OmniSession::AudioInputMetadata{.sample_rate_hz = 8000,
                                           .num_channels = 1});
  src.Push(
      OmniSession::AudioInput{.pcm_samples = std::vector<float>(80, 0.25f)});
  src.Push(
      OmniSession::AudioInput{.pcm_samples = std::vector<float>(80, 0.5f)});

  std::vector<float> accumulated;
  // stop_when_ready stops right after the first chunk makes accumulated
  // non-empty.
  EXPECT_OK(drainer->Drain(
      /*stop_when_ready=*/true, [&]() { return !accumulated.empty(); },
      [&](absl::Span<const float> pcm) {
        accumulated.insert(accumulated.end(), pcm.begin(), pcm.end());
        return absl::OkStatus();
      }));
  EXPECT_EQ(drainer->input_sample_rate_hz(), 8000);
  EXPECT_FALSE(accumulated.empty());
  EXPECT_TRUE(
      src.HasOutput());  // Second chunk left queued due to stop_when_ready.

  // Calling Drain again while already ready with stop_when_ready=true exits
  // immediately without consuming the queued second chunk.
  const size_t before_noop = accumulated.size();
  EXPECT_OK(drainer->Drain(
      /*stop_when_ready=*/true, [&]() { return !accumulated.empty(); },
      [&](absl::Span<const float> pcm) {
        accumulated.insert(accumulated.end(), pcm.begin(), pcm.end());
        return absl::OkStatus();
      }));
  EXPECT_EQ(accumulated.size(), before_noop);
  EXPECT_TRUE(src.HasOutput());

  // Flush remaining chunk + EndOfInput.
  src.Push(OmniSession::EndOfInput{});
  EXPECT_OK(drainer->Drain(
      /*stop_when_ready=*/false, []() { return false; },
      [&](absl::Span<const float> pcm) {
        accumulated.insert(accumulated.end(), pcm.begin(), pcm.end());
        return absl::OkStatus();
      }));
  EXPECT_GT(accumulated.size(), before_noop);
  EXPECT_TRUE(drainer->end_of_input());

  drainer->Reset();
  EXPECT_EQ(src.reset_calls(), 1);
  EXPECT_FALSE(drainer->end_of_input());
  EXPECT_EQ(drainer->input_sample_rate_hz(), 16000);
}

TEST(AudioInputSourceDrainerTest, MetadataUpdateResetsResamplerState) {
  // Warm up `drainer` with a non-zero 8 kHz segment, then send a fresh
  // AudioInputMetadata (same 8 kHz rate) followed by a second segment.
  // The output for the second segment must match a brand-new drainer because
  // HandleInputItem resets `resampler_`.
  const std::vector<float> warmup_pcm(80, 1.0f);
  const std::vector<float> probe_pcm(80, 0.0f);

  FakeInputSource reused_src;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AudioInputSourceDrainer> reused_drainer,
      AudioInputSourceDrainer::Create(&reused_src,
                                      /*target_sample_rate_hz=*/16000));
  reused_src.Push(OmniSession::AudioInputMetadata{.sample_rate_hz = 8000,
                                                  .num_channels = 1});
  reused_src.Push(OmniSession::AudioInput{.pcm_samples = warmup_pcm});
  EXPECT_OK(reused_drainer->Drain(
      /*stop_when_ready=*/false, []() { return false; },
      [](absl::Span<const float>) { return absl::OkStatus(); }));

  // Same-rate metadata update starts a new segment and resets filter state.
  reused_src.Push(OmniSession::AudioInputMetadata{.sample_rate_hz = 8000,
                                                  .num_channels = 1});
  reused_src.Push(OmniSession::AudioInput{.pcm_samples = probe_pcm});
  std::vector<float> reused_out;
  EXPECT_OK(reused_drainer->Drain(
      /*stop_when_ready=*/false, []() { return false; },
      [&](absl::Span<const float> pcm) {
        reused_out.insert(reused_out.end(), pcm.begin(), pcm.end());
        return absl::OkStatus();
      }));

  FakeInputSource fresh_src;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AudioInputSourceDrainer> fresh_drainer,
      AudioInputSourceDrainer::Create(&fresh_src,
                                      /*target_sample_rate_hz=*/16000));
  fresh_src.Push(OmniSession::AudioInputMetadata{.sample_rate_hz = 8000,
                                                 .num_channels = 1});
  fresh_src.Push(OmniSession::AudioInput{.pcm_samples = probe_pcm});
  std::vector<float> fresh_out;
  EXPECT_OK(fresh_drainer->Drain(
      /*stop_when_ready=*/false, []() { return false; },
      [&](absl::Span<const float> pcm) {
        fresh_out.insert(fresh_out.end(), pcm.begin(), pcm.end());
        return absl::OkStatus();
      }));

  FakeInputSource continuous_src;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AudioInputSourceDrainer> continuous_drainer,
      AudioInputSourceDrainer::Create(&continuous_src,
                                      /*target_sample_rate_hz=*/16000));
  continuous_src.Push(OmniSession::AudioInputMetadata{.sample_rate_hz = 8000,
                                                      .num_channels = 1});
  continuous_src.Push(OmniSession::AudioInput{.pcm_samples = warmup_pcm});
  EXPECT_OK(continuous_drainer->Drain(
      /*stop_when_ready=*/false, []() { return false; },
      [](absl::Span<const float>) { return absl::OkStatus(); }));
  continuous_src.Push(OmniSession::AudioInput{.pcm_samples = probe_pcm});
  std::vector<float> continuous_out;
  EXPECT_OK(continuous_drainer->Drain(
      /*stop_when_ready=*/false, []() { return false; },
      [&](absl::Span<const float> pcm) {
        continuous_out.insert(continuous_out.end(), pcm.begin(), pcm.end());
        return absl::OkStatus();
      }));

  EXPECT_FALSE(reused_out.empty());
  EXPECT_THAT(reused_out, ElementsAreArray(fresh_out));
  EXPECT_THAT(reused_out, Not(ElementsAreArray(continuous_out)));
}

TEST(AudioInputSourceDrainerTest, ScheduleLoopHandlesAllOutcomes) {
  FakeInputSource src;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AudioInputSourceDrainer> drainer,
      AudioInputSourceDrainer::Create(&src, /*target_sample_rate_hz=*/16000));

  EXPECT_FALSE(drainer->NeedSchedule());

  // 1. Schedule produces an AudioInput, then returns NotFoundError to pause.
  src.EnqueueScheduleAction([](FakeInputSource& s) {
    s.Push(OmniSession::AudioInput{.pcm_samples = {0.25f, 0.5f}});
    return absl::OkStatus();
  });
  src.EnqueueScheduleAction(
      [](FakeInputSource&) { return absl::NotFoundError("no more data yet"); });
  EXPECT_TRUE(drainer->NeedSchedule());

  std::vector<float> received;
  EXPECT_OK(drainer->Drain(
      /*stop_when_ready=*/false, []() { return false; },
      [&](absl::Span<const float> pcm) {
        received.insert(received.end(), pcm.begin(), pcm.end());
        return absl::OkStatus();
      }));
  EXPECT_THAT(received, ElementsAre(0.25f, 0.5f));
  EXPECT_FALSE(drainer->end_of_input());
  EXPECT_EQ(src.schedule_calls(), 2);

  // 2. Schedule returns OkStatus without pushing output -> Drain breaks.
  src.EnqueueScheduleAction([](FakeInputSource&) { return absl::OkStatus(); });
  EXPECT_OK(drainer->Drain(
      /*stop_when_ready=*/false, []() { return false; },
      [](absl::Span<const float>) { return absl::OkStatus(); }));
  EXPECT_FALSE(drainer->end_of_input());
  EXPECT_EQ(src.schedule_calls(), 3);

  // 3. Schedule returns an unexpected error -> propagated.
  src.EnqueueScheduleAction([](FakeInputSource&) {
    return absl::InternalError("device read failed");
  });
  EXPECT_THAT(drainer->Drain(
                  /*stop_when_ready=*/false, []() { return false; },
                  [](absl::Span<const float>) { return absl::OkStatus(); }),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_FALSE(drainer->end_of_input());

  // 4. Schedule returns OutOfRangeError -> marks end_of_input_ and returns OK.
  src.EnqueueScheduleAction([](FakeInputSource&) {
    return absl::OutOfRangeError("stream exhausted");
  });
  src.set_need_schedule(true);
  EXPECT_OK(drainer->Drain(
      /*stop_when_ready=*/false, []() { return false; },
      [](absl::Span<const float>) { return absl::OkStatus(); }));
  EXPECT_TRUE(drainer->end_of_input());
  // Once end_of_input_ is true, NeedSchedule() is false even if source wants
  // scheduling.
  EXPECT_FALSE(drainer->NeedSchedule());
}

TEST(AudioInputSourceDrainerTest,
     RejectsInvalidInputsAndPropagatesCallbackError) {
  FakeInputSource src;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AudioInputSourceDrainer> drainer,
      AudioInputSourceDrainer::Create(&src, /*target_sample_rate_hz=*/16000));

  src.Push(
      OmniSession::AudioInputMetadata{.sample_rate_hz = 0, .num_channels = 1});
  EXPECT_THAT(drainer->Drain(
                  /*stop_when_ready=*/false, []() { return false; },
                  [](absl::Span<const float>) { return absl::OkStatus(); }),
              StatusIs(absl::StatusCode::kInvalidArgument));

  src.Push(OmniSession::AudioInputMetadata{.sample_rate_hz = -8000,
                                           .num_channels = 1});
  EXPECT_THAT(drainer->Drain(
                  /*stop_when_ready=*/false, []() { return false; },
                  [](absl::Span<const float>) { return absl::OkStatus(); }),
              StatusIs(absl::StatusCode::kInvalidArgument));

  src.Push(OmniSession::AudioInputMetadata{.sample_rate_hz = 16000,
                                           .num_channels = 2});
  EXPECT_THAT(drainer->Drain(
                  /*stop_when_ready=*/false, []() { return false; },
                  [](absl::Span<const float>) { return absl::OkStatus(); }),
              StatusIs(absl::StatusCode::kInvalidArgument));

  src.Push(OmniSession::AudioInputMetadata{.sample_rate_hz = 16000,
                                           .num_channels = 0});
  EXPECT_THAT(drainer->Drain(
                  /*stop_when_ready=*/false, []() { return false; },
                  [](absl::Span<const float>) { return absl::OkStatus(); }),
              StatusIs(absl::StatusCode::kInvalidArgument));

  src.Push(OmniSession::AudioInput{
      .pcm_samples = {std::numeric_limits<float>::quiet_NaN()}});
  EXPECT_THAT(drainer->Drain(
                  /*stop_when_ready=*/false, []() { return false; },
                  [](absl::Span<const float>) { return absl::OkStatus(); }),
              StatusIs(absl::StatusCode::kInvalidArgument));

  src.Push(OmniSession::AudioInput{
      .pcm_samples = {0.1f, std::numeric_limits<float>::infinity()}});
  EXPECT_THAT(drainer->Drain(
                  /*stop_when_ready=*/false, []() { return false; },
                  [](absl::Span<const float>) { return absl::OkStatus(); }),
              StatusIs(absl::StatusCode::kInvalidArgument));

  src.Push(OmniSession::TextInput{.text = "not audio"});
  EXPECT_THAT(drainer->Drain(
                  /*stop_when_ready=*/false, []() { return false; },
                  [](absl::Span<const float>) { return absl::OkStatus(); }),
              StatusIs(absl::StatusCode::kInvalidArgument));

  src.Push(OmniSession::AudioInput{.pcm_samples = {0.25f}});
  EXPECT_THAT(drainer->Drain(
                  /*stop_when_ready=*/false, []() { return false; },
                  [](absl::Span<const float>) {
                    return absl::ResourceExhaustedError("consumer buffer full");
                  }),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

}  // namespace
}  // namespace litert::omni::asr
