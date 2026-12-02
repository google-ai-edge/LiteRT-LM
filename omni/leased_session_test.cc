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

#include "omni/leased_session.h"

#include <atomic>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

static_assert(!std::is_default_constructible_v<internal::SessionLeaseGuard>);
static_assert(!std::is_constructible_v<internal::SessionLeaseGuard,
                                       std::shared_ptr<std::atomic<bool>>>);
static_assert(!std::is_default_constructible_v<LeasedMultiStagedSession>);
static_assert(!std::is_constructible_v<
              LeasedMultiStagedSession,
              std::vector<std::unique_ptr<internal::StageBase>>, Stage<Output>*,
              std::shared_ptr<std::atomic<bool>>>);

class EchoStage : public SingleThreadedStageWithDeque<Output> {
 public:
  explicit EchoStage(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input,
      std::vector<std::string>* destruction_log = nullptr)
      : input_(std::move(input)), destruction_log_(destruction_log) {}

  ~EchoStage() override {
    if (destruction_log_ != nullptr) {
      destruction_log_->push_back("stage_destroyed");
    }
  }

 protected:
  bool NeedScheduleInternal() const override {
    return input_->HasOutput() || input_->NeedSchedule();
  }

  absl::Status ScheduleInternal() override {
    if (!input_->HasOutput()) {
      return input_->Schedule();
    }
    ABSL_ASSIGN_OR_RETURN(OmniSession::Input in, input_->GetOutput());
    if (auto* txt = std::get_if<OmniSession::TextInput>(&in)) {
      PushOutput(OmniSession::TextOutput{.confirmed_text = txt->text});
    } else if (std::holds_alternative<OmniSession::EndOfInput>(in)) {
      SetState(State::kIdle);
      return absl::OutOfRangeError("eof");
    }
    SetState(State::kIdle);
    return absl::OkStatus();
  }

  void ResetInternal() override { input_->Reset(); }

 private:
  std::unique_ptr<OmniSession::InputSource> input_;
  std::vector<std::string>* destruction_log_;
};

TEST(LeasedSessionTest, EnforcesSingleActiveLeaseAndDestructionOrder) {
  std::vector<std::string> events;
  std::shared_ptr<ModelResources> resources(
      new ModelResources(), [&](ModelResources* ptr) {
        events.push_back("resources_destroyed");
        delete ptr;
      });

  LeasedOmniSessionFactory factory(
      resources, /*num_threads=*/1, "TestModel",
      [&](std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
          std::shared_ptr<ModelResources> absl_nonnull,
          std::vector<std::unique_ptr<internal::StageBase>>& stages)
          -> absl::StatusOr<Stage<Output>* absl_nonnull> {
        auto stage =
            std::make_unique<EchoStage>(std::move(input_source), &events);
        Stage<Output>* raw = stage.get();
        stages.push_back(std::move(stage));
        return raw;
      });
  resources
      .reset();  // Factory + active session now exclusively hold shared_ptr.

  auto push1 = std::make_unique<PushInputSource>();
  auto* raw_push1 = push1.get();
  ASSERT_OK_AND_ASSIGN(auto session1, factory.Create(std::move(push1)));

  // Concurrent second session fails while `session1` holds the lease.
  EXPECT_THAT(
      factory.Create(std::make_unique<PushInputSource>()),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("TestModel")));

  ASSERT_OK(raw_push1->PushInput(OmniSession::TextInput{.text = "ping"}));
  ASSERT_OK_AND_ASSIGN(Output out, session1->ProcessNext());
  ASSERT_TRUE(std::holds_alternative<OmniSession::TextOutput>(out));
  EXPECT_EQ(std::get<OmniSession::TextOutput>(out).confirmed_text, "ping");

  // Releasing `session1` frees the lease so a new session can be created.
  session1.reset();
  ASSERT_OK_AND_ASSIGN(auto session2,
                       factory.Create(std::make_unique<PushInputSource>()));
  session2.reset();

  EXPECT_EQ(events.size(), 2u);
  EXPECT_EQ(events[0], "stage_destroyed");
  EXPECT_EQ(events[1], "stage_destroyed");

  // Null model_resources returns FailedPreconditionError instead of aborting.
  LeasedOmniSessionFactory null_res_factory(
      /*model_resources=*/nullptr, /*num_threads=*/1, "NullModel",
      [](std::unique_ptr<OmniSession::InputSource> absl_nonnull,
         std::shared_ptr<ModelResources> absl_nonnull,
         std::vector<std::unique_ptr<internal::StageBase>>&)
          -> absl::StatusOr<Stage<Output>* absl_nonnull> {
        return absl::InternalError("unreachable");
      });
  EXPECT_THAT(null_res_factory.Create(std::make_unique<PushInputSource>()),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("ModelResources")));
}

TEST(LeasedSessionTest,
     StageBuilderFailureReleasesLeaseAndResourcesAfterStages) {
  auto active = std::make_shared<std::atomic<bool>>(false);
  std::vector<std::string> events;
  std::shared_ptr<ModelResources> resources(
      new ModelResources(), [&](ModelResources* ptr) {
        events.push_back("resources_destroyed");
        delete ptr;
      });

  // Failing builder releases lease immediately.
  EXPECT_THAT(CreateLeasedMultiStagedSession(
                  active, "Test", resources, nullptr, nullptr,
                  [](std::vector<std::unique_ptr<internal::StageBase>>&)
                      -> absl::StatusOr<Stage<Output>* absl_nonnull> {
                    return absl::InternalError("boom");
                  }),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_FALSE(active->load(std::memory_order_acquire));

  // Successful session drops stages strictly before ModelResources.
  ASSERT_OK_AND_ASSIGN(
      auto session,
      CreateLeasedMultiStagedSession(
          active, "Test", std::move(resources), nullptr, nullptr,
          [&](std::vector<std::unique_ptr<internal::StageBase>>& stages)
              -> absl::StatusOr<Stage<Output>* absl_nonnull> {
            auto stage = std::make_unique<EchoStage>(
                std::make_unique<PushInputSource>(), &events);
            Stage<Output>* raw = stage.get();
            stages.push_back(std::move(stage));
            return raw;
          }));
  EXPECT_TRUE(active->load(std::memory_order_acquire));
  session.reset();
  EXPECT_FALSE(active->load(std::memory_order_acquire));
  EXPECT_THAT(events,
              testing::ElementsAre("stage_destroyed", "resources_destroyed"));
}

TEST(LeasedSessionTest, ValidatesArgumentsAndStageBuilderContracts) {
  auto active = std::make_shared<std::atomic<bool>>(false);

  // Null active_session returns InvalidArgumentError.
  EXPECT_THAT(CreateLeasedMultiStagedSession(
                  /*active_session=*/nullptr, "Test", nullptr, nullptr, nullptr,
                  [](std::vector<std::unique_ptr<internal::StageBase>>&)
                      -> absl::StatusOr<Stage<Output>* absl_nullable> {
                    return absl::InternalError("unreachable");
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Empty model_display_name defaults to "Omni" in contention error messages.
  active->store(true, std::memory_order_release);
  EXPECT_THAT(
      CreateLeasedMultiStagedSession(
          active, /*model_display_name=*/"", nullptr, nullptr, nullptr,
          [](std::vector<std::unique_ptr<internal::StageBase>>&)
              -> absl::StatusOr<Stage<Output>* absl_nullable> {
            return absl::InternalError("unreachable");
          }),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("Omni")));
  active->store(false, std::memory_order_release);

  // Null output stage fails and releases the lease.
  EXPECT_THAT(CreateLeasedMultiStagedSession(
                  active, "Test", nullptr, nullptr, nullptr,
                  [](std::vector<std::unique_ptr<internal::StageBase>>&)
                      -> absl::StatusOr<Stage<Output>* absl_nullable> {
                    return nullptr;
                  }),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("Output stage")));
  EXPECT_FALSE(active->load(std::memory_order_acquire));

  // Output stage not appended as the final stage fails and releases the lease.
  auto dangling_stage =
      std::make_unique<EchoStage>(std::make_unique<PushInputSource>());
  EXPECT_THAT(CreateLeasedMultiStagedSession(
                  active, "Test", nullptr, nullptr, nullptr,
                  [&](std::vector<std::unique_ptr<internal::StageBase>>&)
                      -> absl::StatusOr<Stage<Output>* absl_nullable> {
                    return dangling_stage.get();
                  }),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("final stage")));
  EXPECT_FALSE(active->load(std::memory_order_acquire));

  // Null stage element fails and releases the lease.
  EXPECT_THAT(CreateLeasedMultiStagedSession(
                  active, "Test", nullptr, nullptr, nullptr,
                  [](std::vector<std::unique_ptr<internal::StageBase>>& stages)
                      -> absl::StatusOr<Stage<Output>* absl_nullable> {
                    stages.push_back(nullptr);
                    auto stage = std::make_unique<EchoStage>(
                        std::make_unique<PushInputSource>());
                    Stage<Output>* raw = stage.get();
                    stages.push_back(std::move(stage));
                    return raw;
                  }),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("must not contain null")));
  EXPECT_FALSE(active->load(std::memory_order_acquire));

  // Null stage_builder in LeasedOmniSessionFactory returns FailedPrecondition.
  auto resources = std::make_shared<ModelResources>();
  LeasedOmniSessionFactory null_builder_factory(
      resources, /*num_threads=*/0, /*model_display_name=*/"",
      /*stage_builder=*/nullptr, /*tokenizer=*/nullptr,
      /*thread_pool_name=*/"");
  EXPECT_THAT(null_builder_factory.Create(std::make_unique<PushInputSource>()),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("StageGraphBuilder")));

  // Null input_source in LeasedOmniSessionFactory returns InvalidArgumentError.
  LeasedOmniSessionFactory valid_factory(
      resources, /*num_threads=*/1, "Test",
      [](std::unique_ptr<OmniSession::InputSource> absl_nonnull,
         std::shared_ptr<ModelResources> absl_nonnull,
         std::vector<std::unique_ptr<internal::StageBase>>&)
          -> absl::StatusOr<Stage<Output>* absl_nonnull> {
        return absl::InternalError("unreachable");
      });
  std::unique_ptr<OmniSession::InputSource> null_input;
  EXPECT_THAT(
      valid_factory.Create(std::move(null_input)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("input_source")));
}

}  // namespace
}  // namespace litert::omni
