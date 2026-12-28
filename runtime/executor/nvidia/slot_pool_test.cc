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

#include "runtime/executor/nvidia/slot_pool.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <functional>
#include <memory>
#include <string>
#include <thread>  // NOLINT: Required for concurrency tests.
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/barrier.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/nvidia/nvidia_slot_step_runner.h"
#include "runtime/executor/nvidia/slot_step_runner.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

constexpr char kTestdataDir[] =
    "litert_lm/runtime/testdata";
constexpr int kContextSize = 64;

std::string TestdataPath(absl::string_view file_name) {
  return (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
          std::string(file_name))
      .string();
}

// Minimal ModelResources wrapping a standalone `.tflite` prefill/decode model.
class StandaloneModelResources : public ModelResources {
 public:
  static absl::StatusOr<std::unique_ptr<StandaloneModelResources>> Create(
      const std::string& model_path) {
    LITERT_ASSIGN_OR_RETURN(auto model, Model::CreateFromFile(model_path));
    return absl::WrapUnique(new StandaloneModelResources(std::move(model)));
  }

  using ModelResources::HasTFLiteModel;
  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType model_type) override {
    return model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE;
  }

  using ModelResources::GetTFLiteModel;
  absl::StatusOr<const Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    if (model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE) {
      return &model_;
    }
    return absl::NotFoundError("No such model in standalone test resources.");
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("No tokenizer.");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("No LLM metadata.");
  }

  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    return absl::UnimplementedError("No executor metadata.");
  }

 private:
  explicit StandaloneModelResources(Model model) : model_(std::move(model)) {}

  Model model_;
};

LlmExecutorSettings MakeCpuSettings(const std::string& model_path) {
  auto model_assets = ModelAssets::Create(model_path);
  ABSL_CHECK_OK(model_assets);
  auto settings =
      LlmExecutorSettings::CreateDefault(*model_assets, Backend::CPU);
  ABSL_CHECK_OK(settings);
  settings->SetCacheDir(":nocache");
  settings->SetMaxNumTokens(kContextSize);
  CpuConfig cpu_config;
  cpu_config.number_of_threads = 1;
  settings->SetBackendConfig(cpu_config);
  return *settings;
}

ExecutorInputs MakeTokenInputs(absl::Span<const int> tokens) {
  auto buffer = CopyToTensorBuffer<int>(
      tokens, {1, static_cast<int>(tokens.size())});
  ABSL_CHECK(buffer.HasValue());
  return ExecutorInputs(ExecutorTextData(std::move(*buffer)), std::nullopt,
                        std::nullopt);
}

// Configurable fake `SlotStepRunner` for deterministic scheduler tests.
class FakeSlotStepRunner : public SlotStepRunner {
 public:
  absl::Status BindSlot(int slot,
                        absl::AnyInvocable<absl::Status()> run_decode) override {
    absl::MutexLock lock(&mu_);
    bound_slots_.push_back(slot);
    if (bind_status_fn_ != nullptr) {
      return bind_status_fn_(slot);
    }
    return absl::OkStatus();
  }

  absl::Status Prepare(int max_active) override {
    absl::MutexLock lock(&mu_);
    prepared_max_active_ = max_active;
    return prepare_status_;
  }

  absl::Status Step(absl::Span<const int> slots) override {
    std::function<absl::Status(absl::Span<const int>)> hook;
    {
      absl::MutexLock lock(&mu_);
      launches_.emplace_back(slots.begin(), slots.end());
      hook = step_hook_;
    }
    if (hook != nullptr) {
      return hook(slots);
    }
    return absl::OkStatus();
  }

  void set_prepare_status(absl::Status status) {
    absl::MutexLock lock(&mu_);
    prepare_status_ = std::move(status);
  }

  void set_step_hook(
      std::function<absl::Status(absl::Span<const int>)> step_hook) {
    absl::MutexLock lock(&mu_);
    step_hook_ = std::move(step_hook);
  }

  std::vector<std::vector<int>> launches() const {
    absl::MutexLock lock(&mu_);
    return launches_;
  }

  std::vector<int> bound_slots() const {
    absl::MutexLock lock(&mu_);
    return bound_slots_;
  }

  int prepared_max_active() const {
    absl::MutexLock lock(&mu_);
    return prepared_max_active_;
  }

 private:
  mutable absl::Mutex mu_;
  absl::Status prepare_status_ ABSL_GUARDED_BY(mu_);
  std::function<absl::Status(int)> bind_status_fn_ ABSL_GUARDED_BY(mu_);
  std::function<absl::Status(absl::Span<const int>)> step_hook_
      ABSL_GUARDED_BY(mu_);
  std::vector<std::vector<int>> launches_ ABSL_GUARDED_BY(mu_);
  std::vector<int> bound_slots_ ABSL_GUARDED_BY(mu_);
  int prepared_max_active_ ABSL_GUARDED_BY(mu_) = 0;
};

// =============================================================================
// SlotScheduler tests
// =============================================================================

TEST(SlotSchedulerTest, AcquireExhaustionAndLowestFreeSlotReuse) {
  FakeSlotStepRunner runner;
  SlotScheduler scheduler(/*max_slots=*/3, runner, absl::Milliseconds(10));

  EXPECT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(0));
  EXPECT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(1));
  EXPECT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(2));
  EXPECT_EQ(scheduler.active_handle_count(), 3);

  EXPECT_THAT(scheduler.AcquireSlot(),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));

  scheduler.ReleaseSlot(1);
  scheduler.ReleaseSlot(0);
  EXPECT_EQ(scheduler.active_handle_count(), 1);
  EXPECT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(0));
  EXPECT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(1));
}

TEST(SlotSchedulerTest, LaunchesBatchedSlotsInAscendingOrder) {
  FakeSlotStepRunner runner;
  absl::Notification first_launch_entered;
  absl::Notification release_first_launch;
  std::atomic<int> call_count{0};
  runner.set_step_hook([&](absl::Span<const int> slots) {
    if (call_count.fetch_add(1) == 0) {
      first_launch_entered.Notify();
      release_first_launch.WaitForNotification();
    }
    return absl::OkStatus();
  });

  SlotScheduler scheduler(/*max_slots=*/4, runner, absl::Milliseconds(500));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(0));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(1));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(2));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(3));

  // Slot 3 starts a launch alone; while launch 1 is in flight, slots 2 and 0
  // stage out of order. Every resulting launch must list slot ids in strictly
  // ascending order.
  std::thread t3([&] {
    EXPECT_OK(scheduler.Step(/*slot=*/3, /*budget_exhausted_after_step=*/false));
    EXPECT_OK(scheduler.Step(/*slot=*/3, /*budget_exhausted_after_step=*/true));
  });

  first_launch_entered.WaitForNotification();

  std::thread t2([&] {
    EXPECT_OK(scheduler.Step(/*slot=*/2, /*budget_exhausted_after_step=*/true));
  });
  std::thread t0([&] {
    EXPECT_OK(scheduler.Step(/*slot=*/0, /*budget_exhausted_after_step=*/true));
  });

  release_first_launch.Notify();
  t3.join();
  t2.join();
  t0.join();

  const std::vector<std::vector<int>> launches = runner.launches();
  ASSERT_GE(launches.size(), 2);
  // Every launch must be strictly ascending.
  for (const std::vector<int>& batch : launches) {
    ASSERT_FALSE(batch.empty());
    for (size_t i = 1; i < batch.size(); ++i) {
      EXPECT_LT(batch[i - 1], batch[i]);
    }
  }
}

TEST(SlotSchedulerTest, ScriptedJoinMidRunBatchesAllActiveSlotsInOrder) {
  FakeSlotStepRunner runner;
  SlotScheduler scheduler(/*max_slots=*/4, runner, absl::Milliseconds(500));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(0));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(1));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(2));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(3));

  // Step 1: slot 3 runs alone and enters kThinking (expected for 500ms).
  ASSERT_OK(scheduler.Step(/*slot=*/3, /*budget_exhausted_after_step=*/false));

  // Step 2: slots 2 and 0 enter Step while slot 3 is kThinking; both wait for
  // slot 3. Once slot 3 re-stages, all three launch together as {0, 2, 3}.
  std::thread t2([&] {
    EXPECT_OK(scheduler.Step(/*slot=*/2, /*budget_exhausted_after_step=*/true));
  });
  std::thread t0([&] {
    EXPECT_OK(scheduler.Step(/*slot=*/0, /*budget_exhausted_after_step=*/true));
  });

  // Wait until both t0 and t2 are staged and waiting for slot 3.
  while (scheduler.staged_count() < 2) {
    std::this_thread::yield();
  }

  ASSERT_OK(scheduler.Step(/*slot=*/3, /*budget_exhausted_after_step=*/true));
  t2.join();
  t0.join();

  EXPECT_THAT(runner.launches(),
              ElementsAre(ElementsAre(3), ElementsAre(0, 2, 3)));
}

TEST(SlotSchedulerTest, SingleWaitPerDeparture) {
  FakeSlotStepRunner runner;
  SlotScheduler scheduler(/*max_slots=*/2, runner, absl::Milliseconds(20));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(0));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(1));

  // Slot 1 runs one step and enters kThinking (expected for 20ms), then
  // departs (never calls Step again). Slot 0 runs 5 steps: it must wait for
  // and expire slot 1 ONCE on step 1, and NEVER wait again on steps 2..5.
  ASSERT_OK(scheduler.Step(/*slot=*/1, /*budget_exhausted_after_step=*/false));
  const int64_t waits_before = scheduler.deadline_waits();
  const int64_t expirations_before = scheduler.expired_departures();

  ASSERT_OK(scheduler.Step(/*slot=*/0, /*budget_exhausted_after_step=*/false));
  const int64_t waits_after_first = scheduler.deadline_waits();
  EXPECT_EQ(scheduler.expired_departures() - expirations_before, 1);
  EXPECT_EQ(waits_after_first - waits_before, 1);

  for (int i = 0; i < 4; ++i) {
    ASSERT_OK(
        scheduler.Step(/*slot=*/0, /*budget_exhausted_after_step=*/false));
  }
  EXPECT_EQ(scheduler.expired_departures() - expirations_before, 1);
  EXPECT_EQ(scheduler.deadline_waits(), waits_after_first);
}

TEST(SlotSchedulerTest, BudgetExhaustedSkipsDepartureWait) {
  FakeSlotStepRunner runner;
  // Use a very long timeout to prove we never waited on it.
  SlotScheduler scheduler(/*max_slots=*/2, runner, absl::Seconds(10));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(0));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(1));

  // Slot 1 finishes its last budgeted token, so it is not expected back.
  ASSERT_OK(scheduler.Step(/*slot=*/1, /*budget_exhausted_after_step=*/true));

  const int64_t waits_before = scheduler.deadline_waits();
  const int64_t expirations_before = scheduler.expired_departures();

  // Slot 0 immediately launches without waiting for slot 1.
  for (int i = 0; i < 3; ++i) {
    ASSERT_OK(
        scheduler.Step(/*slot=*/0, /*budget_exhausted_after_step=*/false));
  }
  EXPECT_EQ(scheduler.deadline_waits(), waits_before);
  EXPECT_EQ(scheduler.expired_departures(), expirations_before);
}

TEST(SlotSchedulerTest, ErrorFansOutToEverySlotInLaunchAndRecovers) {
  FakeSlotStepRunner runner;
  std::atomic<int> step_num{0};
  runner.set_step_hook([&](absl::Span<const int> slots) -> absl::Status {
    if (step_num.fetch_add(1) == 1) {
      return absl::InternalError("injected step failure");
    }
    return absl::OkStatus();
  });

  SlotScheduler scheduler(/*max_slots=*/2, runner, absl::Seconds(10));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(0));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(1));

  // Step 0: slot 0 alone succeeds and enters kThinking.
  ASSERT_OK(scheduler.Step(/*slot=*/0, /*budget_exhausted_after_step=*/false));

  // Step 1: slot 0 and slot 1 launch together and BOTH receive the error.
  absl::Status slot1_status;
  std::thread t1([&] {
    slot1_status =
        scheduler.Step(/*slot=*/1, /*budget_exhausted_after_step=*/false);
  });
  while (scheduler.staged_count() < 1) {
    std::this_thread::yield();
  }
  const absl::Status slot0_status =
      scheduler.Step(/*slot=*/0, /*budget_exhausted_after_step=*/false);
  t1.join();

  EXPECT_THAT(slot0_status, StatusIs(absl::StatusCode::kInternal,
                                     HasSubstr("injected step failure")));
  EXPECT_THAT(slot1_status, StatusIs(absl::StatusCode::kInternal,
                                     HasSubstr("injected step failure")));

  // After the failure, both slots transitioned to kIdle, so slot 0 can recover
  // immediately without waiting for slot 1.
  const int64_t waits_before = scheduler.deadline_waits();
  ASSERT_OK(scheduler.Step(/*slot=*/0, /*budget_exhausted_after_step=*/true));
  EXPECT_EQ(scheduler.deadline_waits(), waits_before);
}

TEST(SlotSchedulerTest, EnterPrefillMarkIdleAndReleaseWakeWaitersImmediately) {
  FakeSlotStepRunner runner;
  // Long timeout: if state transitions failed to wake waiters, this test would
  // stall for 10 seconds per transition.
  SlotScheduler scheduler(/*max_slots=*/2, runner, absl::Seconds(10));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(0));
  ASSERT_THAT(scheduler.AcquireSlot(), IsOkAndHolds(1));

  // Case 1: slot 1 enters prefill while slot 0 waits.
  ASSERT_OK(scheduler.Step(1, /*budget_exhausted_after_step=*/false));
  const int64_t wait_for_prefill = scheduler.deadline_waits() + 1;
  std::thread t0_prefill([&] { EXPECT_OK(scheduler.Step(0, false)); });
  while (scheduler.deadline_waits() < wait_for_prefill) {
    std::this_thread::yield();
  }
  scheduler.EnterPrefill(1);
  t0_prefill.join();
  EXPECT_EQ(scheduler.expired_departures(), 0);

  // Case 2: slot 1 marks idle while slot 0 waits.
  scheduler.MarkIdle(0);
  scheduler.MarkIdle(1);
  ASSERT_OK(scheduler.Step(1, /*budget_exhausted_after_step=*/false));
  const int64_t wait_for_idle = scheduler.deadline_waits() + 1;
  std::thread t0_idle([&] { EXPECT_OK(scheduler.Step(0, false)); });
  while (scheduler.deadline_waits() < wait_for_idle) {
    std::this_thread::yield();
  }
  scheduler.MarkIdle(1);
  t0_idle.join();
  EXPECT_EQ(scheduler.expired_departures(), 0);

  // Case 3: slot 1 is released while slot 0 waits.
  scheduler.MarkIdle(0);
  ASSERT_OK(scheduler.Step(1, /*budget_exhausted_after_step=*/false));
  const int64_t wait_for_release = scheduler.deadline_waits() + 1;
  std::thread t0_release([&] { EXPECT_OK(scheduler.Step(0, false)); });
  while (scheduler.deadline_waits() < wait_for_release) {
    std::this_thread::yield();
  }
  scheduler.ReleaseSlot(1);
  t0_release.join();
  EXPECT_EQ(scheduler.expired_departures(), 0);
}

// =============================================================================
// NvidiaSlotStepRunner C API tests
// =============================================================================

struct FakeNvidiaCState {
  int create_calls = 0;
  int destroy_calls = 0;
  std::vector<std::string> events;
  std::vector<std::vector<int32_t>> step_calls;
  int32_t last_prepare_max_active = 0;
  LiteRtStatus create_status = kLiteRtStatusOk;
  LiteRtStatus bind_next_status = kLiteRtStatusOk;
  LiteRtStatus bound_status = kLiteRtStatusOk;
  LiteRtStatus prepare_status = kLiteRtStatusOk;
  LiteRtStatus step_status = kLiteRtStatusOk;
};

FakeNvidiaCState* g_fake_nvidia_state = nullptr;

LiteRtStatus FakeCreate(LiteRtDispatchNvidiaDecodeSlots* slots) {
  ++g_fake_nvidia_state->create_calls;
  g_fake_nvidia_state->events.push_back("create");
  if (g_fake_nvidia_state->create_status != kLiteRtStatusOk) {
    return g_fake_nvidia_state->create_status;
  }
  *slots = reinterpret_cast<LiteRtDispatchNvidiaDecodeSlots>(0x1234);
  return kLiteRtStatusOk;
}

void FakeDestroy(LiteRtDispatchNvidiaDecodeSlots slots) {
  EXPECT_EQ(slots, reinterpret_cast<LiteRtDispatchNvidiaDecodeSlots>(0x1234));
  ++g_fake_nvidia_state->destroy_calls;
  g_fake_nvidia_state->events.push_back("destroy");
}

LiteRtStatus FakeBindNext(LiteRtDispatchNvidiaDecodeSlots slots, int32_t slot) {
  EXPECT_EQ(slots, reinterpret_cast<LiteRtDispatchNvidiaDecodeSlots>(0x1234));
  g_fake_nvidia_state->events.push_back("bind_next:" + std::to_string(slot));
  return g_fake_nvidia_state->bind_next_status;
}

LiteRtStatus FakeBound(LiteRtDispatchNvidiaDecodeSlots slots, int32_t slot) {
  EXPECT_EQ(slots, reinterpret_cast<LiteRtDispatchNvidiaDecodeSlots>(0x1234));
  g_fake_nvidia_state->events.push_back("bound:" + std::to_string(slot));
  return g_fake_nvidia_state->bound_status;
}

LiteRtStatus FakePrepare(LiteRtDispatchNvidiaDecodeSlots slots,
                         int32_t max_active) {
  EXPECT_EQ(slots, reinterpret_cast<LiteRtDispatchNvidiaDecodeSlots>(0x1234));
  g_fake_nvidia_state->last_prepare_max_active = max_active;
  g_fake_nvidia_state->events.push_back("prepare:" +
                                        std::to_string(max_active));
  return g_fake_nvidia_state->prepare_status;
}

LiteRtStatus FakeStep(LiteRtDispatchNvidiaDecodeSlots slots,
                      const int32_t* slot_ids, int32_t count) {
  EXPECT_EQ(slots, reinterpret_cast<LiteRtDispatchNvidiaDecodeSlots>(0x1234));
  g_fake_nvidia_state->step_calls.emplace_back(slot_ids, slot_ids + count);
  g_fake_nvidia_state->events.push_back("step:" + std::to_string(count));
  return g_fake_nvidia_state->step_status;
}

NvidiaDecodeSlotsApi MakeFakeNvidiaApi() {
  return NvidiaDecodeSlotsApi{
      .create = &FakeCreate,
      .destroy = &FakeDestroy,
      .bind_next = &FakeBindNext,
      .bound = &FakeBound,
      .prepare = &FakePrepare,
      .step = &FakeStep,
  };
}

TEST(NvidiaSlotStepRunnerTest, BindPrepareStepAndDestroyFollowCContract) {
  FakeNvidiaCState state;
  g_fake_nvidia_state = &state;
  {
    ASSERT_OK_AND_ASSIGN(auto runner,
                         CreateNvidiaSlotStepRunnerWithApi(MakeFakeNvidiaApi()));
    ASSERT_OK(runner->BindSlot(0, [&]() {
      state.events.push_back("run_decode:0");
      return absl::OkStatus();
    }));
    ASSERT_OK(runner->Prepare(4));
    ASSERT_OK(runner->Step({0, 2, 3}));
  }
  g_fake_nvidia_state = nullptr;

  EXPECT_EQ(state.create_calls, 1);
  EXPECT_EQ(state.destroy_calls, 1);
  EXPECT_EQ(state.last_prepare_max_active, 4);
  EXPECT_THAT(state.step_calls, ElementsAre(ElementsAre(0, 2, 3)));
  EXPECT_THAT(state.events,
              ElementsAre("create", "bind_next:0", "run_decode:0", "bound:0",
                          "prepare:4", "step:3", "destroy"));
}

TEST(NvidiaSlotStepRunnerTest, BindSlotDisarmsWhenRunDecodeFails) {
  FakeNvidiaCState state;
  g_fake_nvidia_state = &state;
  ASSERT_OK_AND_ASSIGN(auto runner,
                       CreateNvidiaSlotStepRunnerWithApi(MakeFakeNvidiaApi()));

  EXPECT_THAT(runner->BindSlot(1,
                               [&]() {
                                 state.events.push_back("run_decode_fail");
                                 return absl::InternalError("decode failed");
                               }),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("decode failed")));
  EXPECT_THAT(state.events,
              ElementsAre("create", "bind_next:1", "run_decode_fail",
                          "bound:1"));

  // When Bound reports Unsupported (e.g. recurrent/in-place state), surface
  // Unimplemented naming LITERT_NVIDIA_EXECUTOR_SLOTS even when run_decode
  // also failed (per L1 contract, refused bind makes the run fail with the
  // same status Bound returns).
  state.bound_status = kLiteRtStatusErrorUnsupported;
  EXPECT_THAT(
      runner->BindSlot(2, []() { return absl::InternalError("refused"); }),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
  runner.reset();
  g_fake_nvidia_state = nullptr;
}

TEST(NvidiaSlotStepRunnerTest, PrepareAndStepErrorMappingAndValidation) {
  FakeNvidiaCState state;
  g_fake_nvidia_state = &state;
  ASSERT_OK_AND_ASSIGN(auto runner,
                       CreateNvidiaSlotStepRunnerWithApi(MakeFakeNvidiaApi()));

  state.prepare_status = kLiteRtStatusErrorNotFound;
  EXPECT_THAT(runner->Prepare(4),
              StatusIs(absl::StatusCode::kNotFound,
                       AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                             HasSubstr("LITERT_NVIDIA_DISPATCH_SLOTS"))));

  // Step rejects empty and non-ascending slot lists before calling C API.
  EXPECT_THAT(runner->Step({}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
  EXPECT_THAT(runner->Step({2, 1}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
  EXPECT_THAT(runner->Step({1, 1}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
  EXPECT_THAT(state.step_calls, IsEmpty());

  state.step_status = kLiteRtStatusErrorFailedPrecondition;
  EXPECT_THAT(runner->Step({0, 1}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
  runner.reset();
  g_fake_nvidia_state = nullptr;
}

TEST(NvidiaSlotStepRunnerTest, CreateWithoutLoadedDispatchLibraryFails) {
  EXPECT_THAT(CreateNvidiaSlotStepRunner(/*dispatch_library_dir=*/""),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
}

// =============================================================================
// SlotPool lifecycle, prefill non-blocking, and validation tests
// =============================================================================

TEST(SlotPoolTest, PrefillUnderStockMuDoesNotBlockOtherSlotsDecodeLaunches) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(auto resources,
                       StandaloneModelResources::Create(model_path));

  absl::Notification prefill_entered;
  absl::Notification release_prefill;
  auto fake_runner = std::make_unique<FakeSlotStepRunner>();
  FakeSlotStepRunner* fake_runner_ptr = fake_runner.get();

  SlotPool::Options options;
  options.runner = std::move(fake_runner);
  options.wait_timeout = absl::Milliseconds(10);
  options.on_prefill_start_for_testing = [&](int slot) {
    if (slot == 1) {
      prefill_entered.Notify();
      release_prefill.WaitForNotification();
    }
  };

  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path),
                                            *resources, /*max_slots=*/2,
                                            std::move(options)));
  ASSERT_THAT(pool->AcquireSlot(), IsOkAndHolds(0));
  ASSERT_THAT(pool->AcquireSlot(), IsOkAndHolds(1));

  // Prefill slot 0 first so slot 0 has a pending token to decode.
  ASSERT_OK(pool->Prefill(0, MakeTokenInputs({1, 2, 3}),
                          ExecutorPrefillParams()));

  // Start prefill on slot 1, which pauses inside `stock_mu_`.
  std::thread prefill_thread([&] {
    EXPECT_OK(pool->Prefill(1, MakeTokenInputs({4, 5, 6}),
                            ExecutorPrefillParams()));
  });
  prefill_entered.WaitForNotification();

  // While slot 1 holds `stock_mu_`, slot 0 runs 3 decode launches freely.
  ExecutorDecodeParams decode_params;
  for (int i = 0; i < 3; ++i) {
    ASSERT_OK(pool->Decode(0, decode_params));
  }
  EXPECT_THAT(fake_runner_ptr->launches(),
              ElementsAre(ElementsAre(0), ElementsAre(0), ElementsAre(0)));

  release_prefill.Notify();
  prefill_thread.join();
}

TEST(SlotPoolTest, RegistrySharesOnePoolAndDestroysOnLastRelease) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  const LlmExecutorSettings settings = MakeCpuSettings(model_path);

  auto make_options = []() {
    SlotPool::Options opts;
    opts.wait_timeout = absl::Milliseconds(5);
    opts.open_resources_for_testing =
        [](const std::string& path) -> absl::StatusOr<std::unique_ptr<ModelResources>> {
      return StandaloneModelResources::Create(path);
    };
    return opts;
  };

  const int64_t pools_before = SlotPool::TotalPoolsCreatedForTesting();
  {
    ASSERT_OK_AND_ASSIGN(
        auto first, SlotPool::AcquireOrCreate(settings, /*max_slots=*/2,
                                              make_options()));
    ASSERT_OK_AND_ASSIGN(
        auto second, SlotPool::AcquireOrCreate(settings, /*max_slots=*/2,
                                               make_options()));
    EXPECT_EQ(first.first.get(), second.first.get());
    EXPECT_EQ(first.second, 0);
    EXPECT_EQ(second.second, 1);
    EXPECT_EQ(SlotPool::TotalPoolsCreatedForTesting(), pools_before + 1);

    // Third handle exceeds max_slots.
    EXPECT_THAT(
        SlotPool::AcquireOrCreate(settings, /*max_slots=*/2, make_options()),
        StatusIs(absl::StatusCode::kResourceExhausted,
                 HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));

    // Differing settings rejected.
    LlmExecutorSettings diff_settings = settings;
    diff_settings.SetMaxNumTokens(kContextSize - 8);
    EXPECT_THAT(
        SlotPool::AcquireOrCreate(diff_settings, /*max_slots=*/2,
                                  make_options()),
        StatusIs(absl::StatusCode::kFailedPrecondition,
                 HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));

    first.first->ReleaseSlot(first.second);
    second.first->ReleaseSlot(second.second);
  }

  // After all handles drop, a new AcquireOrCreate builds a fresh pool.
  ASSERT_OK_AND_ASSIGN(
      auto third,
      SlotPool::AcquireOrCreate(settings, /*max_slots=*/2, make_options()));
  EXPECT_EQ(SlotPool::TotalPoolsCreatedForTesting(), pools_before + 2);
  third.first->ReleaseSlot(third.second);
}

TEST(SlotPoolTest, RejectsMissingPathMissingBatchedEngineAndRecurrentModel) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");

  // Missing file path (opened by ScopedFile only).
  ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(model_path));
  ASSERT_OK_AND_ASSIGN(
      auto scoped_assets,
      ModelAssets::Create(std::make_shared<ScopedFile>(std::move(scoped_file))));
  ASSERT_OK_AND_ASSIGN(
      auto no_path_settings,
      LlmExecutorSettings::CreateDefault(scoped_assets, Backend::CPU));
  EXPECT_THAT(SlotPool::AcquireOrCreate(no_path_settings, /*max_slots=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));

  // Missing .slots<n> engine artifact surfaces FailedPrecondition naming both
  // LITERT_NVIDIA_EXECUTOR_SLOTS and LITERT_NVIDIA_DISPATCH_SLOTS.
  ASSERT_OK_AND_ASSIGN(auto resources,
                       StandaloneModelResources::Create(model_path));
  auto failing_runner = std::make_unique<FakeSlotStepRunner>();
  failing_runner->set_prepare_status(absl::NotFoundError("no .slots4 file"));
  SlotPool::Options opts;
  opts.runner = std::move(failing_runner);
  EXPECT_THAT(
      SlotPool::CreateStandalone(MakeCpuSettings(model_path), *resources,
                                 /*max_slots=*/4, std::move(opts)),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                     HasSubstr("LITERT_NVIDIA_DISPATCH_SLOTS"))));

  // Recurrent (TYPE_LINEAR_ATTENTION) model rejected.
  const std::string recurrent_path =
      TestdataPath("checksum_fake_lm_recurrent.tflite");
  ASSERT_OK_AND_ASSIGN(auto recurrent_resources,
                       StandaloneModelResources::Create(recurrent_path));
  EXPECT_THAT(
      SlotPool::CreateStandalone(MakeCpuSettings(recurrent_path),
                                 *recurrent_resources, /*max_slots=*/2),
      StatusIs(absl::StatusCode::kUnimplemented,
               AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                     HasSubstr("TYPE_LINEAR_ATTENTION"))));
}

TEST(SlotPoolTest, ConcurrentDestroyAndRecreateSerializesTeardown) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  const LlmExecutorSettings settings = MakeCpuSettings(model_path);

  std::atomic<int> live_resources{0};
  std::atomic<int> max_concurrent_resources{0};
  absl::Notification first_destroy_entered;
  absl::Notification release_first_destroy;

  // Wraps `StandaloneModelResources` and pauses inside its destructor — the
  // very last member destroyed by `delete p` (after `~SlotPool()` body,
  // `runner_`, `slots_`, `stock_owner_`, and `owned_env_` have run). This
  // verifies that a concurrent `AcquireOrCreate` cannot overlap with ANY stage
  // of the previous pool's teardown.
  class TrackingModelResources : public ModelResources {
   public:
    TrackingModelResources(std::unique_ptr<ModelResources> inner,
                           std::atomic<int>& live, std::atomic<int>& max_live,
                           absl::Notification* on_destroy_entered,
                           absl::Notification* wait_on_destroy)
        : inner_(std::move(inner)),
          live_(live),
          on_destroy_entered_(on_destroy_entered),
          wait_on_destroy_(wait_on_destroy) {
      const int now = live_.fetch_add(1) + 1;
      int prev = max_live.load();
      while (now > prev && !max_live.compare_exchange_weak(prev, now)) {
      }
    }

    ~TrackingModelResources() override {
      if (on_destroy_entered_ != nullptr) {
        on_destroy_entered_->Notify();
      }
      if (wait_on_destroy_ != nullptr) {
        wait_on_destroy_->WaitForNotification();
      }
      live_.fetch_sub(1);
    }

    using ModelResources::HasTFLiteModel;
    bool HasTFLiteModel(
        proto::LlmMetadata::TfLiteModelType model_type) override {
      return inner_->HasTFLiteModel(model_type);
    }
    using ModelResources::GetTFLiteModel;
    absl::StatusOr<const Model*> GetTFLiteModel(
        proto::LlmMetadata::TfLiteModelType model_type) override {
      return inner_->GetTFLiteModel(model_type);
    }
    absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
      return inner_->GetTokenizer();
    }
    absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
      return inner_->GetLlmMetadata();
    }
    absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
        override {
      return inner_->GetExecutorMetadata();
    }

   private:
    std::unique_ptr<ModelResources> inner_;
    std::atomic<int>& live_;
    absl::Notification* on_destroy_entered_;
    absl::Notification* wait_on_destroy_;
  };

  auto make_options = [&](absl::Notification* on_destroy,
                          absl::Notification* wait_destroy) {
    SlotPool::Options opts;
    opts.wait_timeout = absl::Milliseconds(5);
    opts.open_resources_for_testing =
        [&, on_destroy, wait_destroy](
            const std::string& path) -> absl::StatusOr<std::unique_ptr<ModelResources>> {
      auto inner = StandaloneModelResources::Create(path);
      if (!inner.ok()) return inner.status();
      return std::make_unique<TrackingModelResources>(
          std::move(*inner), live_resources, max_concurrent_resources,
          on_destroy, wait_destroy);
    };
    return opts;
  };

  ASSERT_OK_AND_ASSIGN(
      auto first,
      SlotPool::AcquireOrCreate(
          settings, /*max_slots=*/2,
          make_options(&first_destroy_entered, &release_first_destroy)));
  first.first->ReleaseSlot(first.second);

  // Drop the last reference to the first pool on a background thread; its
  // destructor pauses inside `~TrackingModelResources` (after `~SlotPool()`).
  std::thread destroyer([pool = std::move(first.first)]() mutable {
    pool.reset();
  });
  first_destroy_entered.WaitForNotification();

  // Concurrently request a new pool for the same model path. It must block
  // until the first pool finishes full teardown (never overlapping live pools).
  absl::Notification second_created;
  absl::StatusOr<std::pair<std::shared_ptr<SlotPool>, int>> second;
  std::thread recreator([&] {
    second = SlotPool::AcquireOrCreate(settings, /*max_slots=*/2,
                                       make_options(nullptr, nullptr));
    second_created.Notify();
  });

  // Recreator must NOT construct the second pool while the first is destroying.
  EXPECT_FALSE(second_created.WaitForNotificationWithTimeout(
      absl::Milliseconds(50)));
  EXPECT_EQ(live_resources.load(), 1);
  EXPECT_EQ(max_concurrent_resources.load(), 1);

  // Release first pool teardown; second pool now constructs cleanly.
  release_first_destroy.Notify();
  destroyer.join();
  recreator.join();

  ASSERT_OK(second);
  EXPECT_EQ(max_concurrent_resources.load(), 1);
  EXPECT_EQ(live_resources.load(), 1);
  second->first->ReleaseSlot(second->second);
  second->first.reset();
  EXPECT_EQ(live_resources.load(), 0);
}

TEST(SlotPoolTest, ExecutorSettingsMatchIsSymmetricForBackendConfigs) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(auto assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(
      auto without_config,
      LlmExecutorSettings::CreateDefault(assets, Backend::CPU));
  LlmExecutorSettings with_cpu = without_config;
  CpuConfig cpu_cfg;
  cpu_cfg.number_of_threads = 2;
  with_cpu.SetBackendConfig(cpu_cfg);

  // Compare settings with default/unset vs explicit backend config symmetrically.
  EXPECT_EQ(ExecutorSettingsMatchForSlotPool(without_config, with_cpu),
            ExecutorSettingsMatchForSlotPool(with_cpu, without_config));

  // Verify explicitly mismatched backend config presence (NPU without NpuConfig
  // vs NPU with NpuConfig) is symmetric and returns false.
  ASSERT_OK_AND_ASSIGN(
      auto npu_plain,
      LlmExecutorSettings::CreateDefault(assets, Backend::NPU));
  LlmExecutorSettings npu_with_cfg = npu_plain;
  NpuConfig npu_cfg;
  npu_cfg.use_generic_litert_compiler_plugin = true;
  npu_with_cfg.SetBackendConfig(npu_cfg);
  EXPECT_FALSE(ExecutorSettingsMatchForSlotPool(npu_plain, npu_with_cfg));
  EXPECT_FALSE(ExecutorSettingsMatchForSlotPool(npu_with_cfg, npu_plain));
}

}  // namespace
}  // namespace litert::lm::nvidia
