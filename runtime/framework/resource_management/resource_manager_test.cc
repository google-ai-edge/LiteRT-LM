// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "runtime/framework/resource_management/resource_manager.h"

#include <filesystem>  // NOLINT: Required for path manipulation.
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_options.h"  // from @litert
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/fake_llm_executor.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/state_interface.h"
#include "runtime/executor/vision/vision_executor_settings.h"
#include "runtime/framework/resource_management/context_handler/context_handler.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::ElementsAre;
using ::testing::FieldsAre;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

// A fake executor that reports executor stats and counts stat resets.
class StatsFakeLlmExecutor : public FakeLlmExecutor {
 public:
  explicit StatsFakeLlmExecutor(int* num_resets)
      : FakeLlmExecutor(/*vocab_size=*/16, /*prefill_tokens_set=*/{},
                        /*decode_tokens_set=*/{}),
        num_resets_(num_resets) {
    stats_.AccumulatePlainStep(absl::Milliseconds(10));
  }

  std::optional<ExecutorStats> GetExecutorStats() const override {
    return stats_;
  }
  void ResetExecutorStats() override { ++*num_resets_; }
  std::optional<ExecutorStats> GetCumulativeExecutorStats() const override {
    ExecutorStats cumulative_stats = stats_;
    cumulative_stats.AccumulatePlainStep(absl::Milliseconds(10));
    return cumulative_stats;
  }

 private:
  ExecutorStats stats_{.module_name = std::string(kLlmModuleName)};
  int* num_resets_;
};

// Tasks::Decode receives the `LockedLlmExecutor` wrapper rather than the
// underlying executor, so the stats APIs must be forwarded through it.
TEST(ResourceManagerTest, AcquiredExecutorForwardsExecutorStats) {
  int num_resets = 0;
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr,
          std::make_unique<StatsFakeLlmExecutor>(&num_resets),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                       resource_manager->AcquireExecutor());

  std::optional<ExecutorStats> stats = executor->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->module_name, kLlmModuleName);
  EXPECT_EQ(stats->plain_steps(), 1);

  std::optional<ExecutorStats> cumulative_stats =
      executor->GetCumulativeExecutorStats();
  ASSERT_TRUE(cumulative_stats.has_value());
  EXPECT_EQ(cumulative_stats->plain_steps(), 2);

  executor->ResetExecutorStats();
  EXPECT_EQ(num_resets, 1);
}

// A fake executor that reports given executor properties and accepts every
// draft that it verifies.
class DraftVerificationFakeLlmExecutor : public FakeLlmExecutor {
 public:
  explicit DraftVerificationFakeLlmExecutor(
      absl::StatusOr<LlmExecutorProperties> properties)
      : FakeLlmExecutor(/*vocab_size=*/16, /*prefill_tokens_set=*/{},
                        /*decode_tokens_set=*/{}) {
    SetLlmExecutorProperties(std::move(properties));
  }

  absl::StatusOr<DraftVerificationResult> VerifyDraft(
      absl::Span<const int> draft_token_ids,
      const ExecutorDecodeParams& decode_params) override {
    return DraftVerificationResult{
        .tokens =
            std::vector<int>(draft_token_ids.begin(), draft_token_ids.end()),
        .num_accepted = static_cast<int>(draft_token_ids.size())};
  }
};

TEST(ResourceManagerTest, AcquiredExecutorForwardsGetLlmExecutorProperties) {
  for (const bool supports_draft_verification : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "supports_draft_verification="
                                      << supports_draft_verification);
    ASSERT_OK_AND_ASSIGN(
        auto resource_manager,
        ResourceManager::Create(
            /*model_resources=*/nullptr,
            std::make_unique<DraftVerificationFakeLlmExecutor>(
                LlmExecutorProperties{.supports_draft_verification =
                                          supports_draft_verification}),
            /*vision_executor_settings=*/nullptr,
            /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                         resource_manager->AcquireExecutor());
    EXPECT_THAT(
        executor->GetLlmExecutorProperties(),
        IsOkAndHolds(LlmExecutorProperties{.supports_draft_verification =
                                               supports_draft_verification}));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto resource_manager,
        ResourceManager::Create(
            /*model_resources=*/nullptr,
            std::make_unique<DraftVerificationFakeLlmExecutor>(
                absl::UnimplementedError("no properties")),
            /*vision_executor_settings=*/nullptr,
            /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                         resource_manager->AcquireExecutor());
    EXPECT_THAT(executor->GetLlmExecutorProperties(),
                StatusIs(absl::StatusCode::kUnimplemented, "no properties"));
  }
}

TEST(ResourceManagerTest, AcquiredExecutorForwardsDraftVerification) {
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr,
          std::make_unique<DraftVerificationFakeLlmExecutor>(
              LlmExecutorProperties{.supports_draft_verification = true}),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                       resource_manager->AcquireExecutor());
  EXPECT_THAT(executor->VerifyDraft({3, 1, 4}, ExecutorDecodeParams()),
              IsOkAndHolds(FieldsAre(ElementsAre(3, 1, 4), 3)));
}

// A fake executor that stores the factory set with SetRunOptions() in
// `*run_options_factory`.
class RunOptionsFakeLlmExecutor : public FakeLlmExecutor {
 public:
  explicit RunOptionsFakeLlmExecutor(RunOptionsFactory* run_options_factory)
      : FakeLlmExecutor(/*vocab_size=*/16, /*prefill_tokens_set=*/{},
                        /*decode_tokens_set=*/{}),
        run_options_factory_(run_options_factory) {}

  absl::Status SetRunOptions(RunOptionsFactory run_options_factory) override {
    *run_options_factory_ = std::move(run_options_factory);
    return absl::OkStatus();
  }

 private:
  RunOptionsFactory* run_options_factory_;
};

TEST(ResourceManagerTest, AcquiredExecutorForwardsRunOptions) {
  RunOptionsFactory forwarded_factory;
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr,
          std::make_unique<RunOptionsFakeLlmExecutor>(&forwarded_factory),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                       resource_manager->AcquireExecutor());

  int num_calls = 0;
  ASSERT_OK(executor->SetRunOptions(
      [&num_calls]() -> absl::StatusOr<::litert::Options> {
        ++num_calls;
        return ::litert::Options();
      }));
  ASSERT_TRUE(forwarded_factory != nullptr);
  EXPECT_OK(forwarded_factory());
  EXPECT_EQ(num_calls, 1);

  ASSERT_OK(executor->SetRunOptions(nullptr));
  EXPECT_TRUE(forwarded_factory == nullptr);
}

TEST(ResourceManagerTest, ExecutorsDontSupportDraftVerificationByDefault) {
  FakeLlmExecutor executor(/*vocab_size=*/16, /*prefill_tokens_set=*/{},
                           /*decode_tokens_set=*/{});
  EXPECT_THAT(executor.GetLlmExecutorProperties(),
              IsOkAndHolds(
                  LlmExecutorProperties{.supports_draft_verification = false}));
  // The default `VerifyDraft()` of `LlmExecutor`.
  EXPECT_THAT(
      executor.LlmExecutor::VerifyDraft({3, 1, 4}, ExecutorDecodeParams()),
      StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(ResourceManagerTest, ExecutorsDontVerifyDraftsByDefault) {
  FakeLlmExecutor executor(/*vocab_size=*/16, /*prefill_tokens_set=*/{},
                           /*decode_tokens_set=*/{});
  executor.SetLlmExecutorProperties(
      LlmExecutorProperties{.supports_draft_verification = true});
  // The default of `LlmExecutor` for an executor that claims support.
  EXPECT_THAT(
      executor.LlmExecutor::VerifyDraft({3, 1, 4}, ExecutorDecodeParams()),
      StatusIs(absl::StatusCode::kUnimplemented));
}

// How the resource manager has installed contexts into an executor.
struct ContextSwitchCounts {
  int cloned_contexts = 0;
  int restored_contexts = 0;
  int updated_runtime_states = 0;
  std::vector<int> prefill_start_steps;
};

// A fake executor that counts context installs.
class ContextSwitchFakeLlmExecutor : public FakeLlmExecutor {
 public:
  explicit ContextSwitchFakeLlmExecutor(
      ContextSwitchCounts* counts,
      std::vector<std::vector<int>> prefill_tokens_set = {{1, 2, 3}})
      : FakeLlmExecutor(/*vocab_size=*/16, prefill_tokens_set,
                        /*decode_tokens_set=*/{{4}}),
        counts_(counts) {}

  using FakeLlmExecutor::Prefill;
  absl::Status Prefill(const ExecutorInputs& inputs,
                       const ExecutorPrefillParams& prefill_params) override {
    counts_->prefill_start_steps.push_back(GetCurrentStep().value_or(-1));
    return FakeLlmExecutor::Prefill(inputs, prefill_params);
  }

  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext() const override {
    ++counts_->cloned_contexts;
    return MakeContext();
  }

  using FakeLlmExecutor::RestoreContext;
  absl::Status RestoreContext(
      std::unique_ptr<LlmContext> llm_context) override {
    ++counts_->restored_contexts;
    return SetCurrentStep(llm_context->runtime_state().current_step);
  }
  absl::StatusOr<RuntimeConfig> GetRuntimeConfig() const override {
    return RuntimeConfig();
  }
  absl::Status UpdateRuntimeConfig(
      const RuntimeConfig& runtime_config) override {
    return absl::OkStatus();
  }
  absl::StatusOr<RuntimeState> GetRuntimeState() const override {
    return RuntimeState{.current_step = GetCurrentStep().value_or(0)};
  }
  absl::Status UpdateRuntimeState(const RuntimeState& runtime_state) override {
    ++counts_->updated_runtime_states;
    return SetCurrentStep(runtime_state.current_step);
  }

 private:
  std::unique_ptr<LlmContext> MakeContext() const {
    return std::make_unique<LlmContext>(
        std::make_unique<FakeProcessedContext>(),
        std::make_unique<RuntimeConfig>(),
        std::make_unique<RuntimeState>(
            RuntimeState{.current_step = GetCurrentStep().value_or(0)}));
  }

  ContextSwitchCounts* counts_;
};

// Clones share the processed context of the session they were cloned from, so
// the resource manager switches between them with `UpdateRuntimeState()`
// rather than `RestoreContext()`. Executors that keep per-context state must
// treat both as a context switch (b/578989824).
TEST(ResourceManagerTest, SwitchesToClonesByUpdatingRuntimeState) {
  ContextSwitchCounts counts;
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr,
          std::make_unique<ContextSwitchFakeLlmExecutor>(&counts),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> root,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));
  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(root));
  EXPECT_EQ(counts.restored_contexts, 1);

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ContextHandler> clone_1,
                       resource_manager->CloneContextHandler(root));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ContextHandler> clone_2,
                       resource_manager->CloneContextHandler(root));
  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(clone_1));
  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(clone_2));
  EXPECT_EQ(counts.restored_contexts, 1);
  EXPECT_EQ(counts.updated_runtime_states, 2);
}

// A `RuntimeState::local_state` that only identifies the
// `GetRuntimeState()` call that created it.
class MarkerState : public StateInterface {
 public:
  explicit MarkerState(int id) : id_(id) {}
  int id() const { return id_; }

  int GetNumEntries() const override { return 0; }
  int GetBatchSize() const override { return 1; }
  absl::StatusOr<std::string> Serialize() const override {
    return absl::UnimplementedError("");
  }
  absl::Status Load(absl::string_view serialized_state) override {
    return absl::UnimplementedError("");
  }
  absl::Status SelectAndCopyFrom(StateInterface& other,
                                 int batch_index) override {
    return absl::UnimplementedError("");
  }
  absl::Status BroadcastAndCopyFrom(StateInterface& other) override {
    return absl::UnimplementedError("");
  }
  absl::StatusOr<std::unique_ptr<StateInterface>> DeepCopy() const override {
    return std::make_unique<MarkerState>(id_);
  }
  // The marker holds no state to rewind.
  bool IsRewindable() const override { return false; }
  bool Contains(absl::string_view tensor_name) const override { return false; }
  absl::Status Clear() override { return absl::OkStatus(); }

 private:
  int id_;
};

// An executor whose runtime state has a `local_state` (like the NPU executor's
// copy of its ring buffer KV cache), numbered by `GetRuntimeState()` call.
class LocalStateFakeLlmExecutor : public ContextSwitchFakeLlmExecutor {
 public:
  explicit LocalStateFakeLlmExecutor(ContextSwitchCounts* counts)
      : ContextSwitchFakeLlmExecutor(counts) {}

  absl::StatusOr<RuntimeState> GetRuntimeState() const override {
    RuntimeState runtime_state;
    runtime_state.current_step = GetCurrentStep().value_or(0);
    runtime_state.local_state = std::make_shared<MarkerState>(++num_markers_);
    return runtime_state;
  }
  absl::Status UpdateRuntimeState(const RuntimeState& runtime_state) override {
    const auto* marker =
        dynamic_cast<const MarkerState*>(runtime_state.local_state.get());
    restored_markers_.push_back(marker == nullptr ? 0 : marker->id());
    return ContextSwitchFakeLlmExecutor::UpdateRuntimeState(runtime_state);
  }

  const std::vector<int>& restored_markers() const { return restored_markers_; }

 private:
  mutable int num_markers_ = 0;
  std::vector<int> restored_markers_;
};

// The resource manager keeps the runtime state of each context handler that
// shares the processed context of the loaded one, including its
// `local_state`, and gives it back to the executor when it switches back.
TEST(ResourceManagerTest, SwitchesBackToClonesWithTheirOwnLocalState) {
  ContextSwitchCounts counts;
  auto executor = std::make_unique<LocalStateFakeLlmExecutor>(&counts);
  LocalStateFakeLlmExecutor* executor_ptr = executor.get();
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr, std::move(executor),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> source,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));
  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(source));
  // Marker 1: the clone's copy of the loaded source's runtime state.
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ContextHandler> clone,
                       resource_manager->CloneContextHandler(source));
  // Marker 2: the source's, when the resource manager switches to the clone.
  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(clone));
  // Marker 3: the clone's, when it switches back to the source.
  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(source));
  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(clone));
  EXPECT_THAT(executor_ptr->restored_markers(), ElementsAre(1, 2, 3));
  EXPECT_EQ(counts.restored_contexts, 1);
  EXPECT_EQ(counts.cloned_contexts, 0);
}

TEST(ResourceManagerTest, SkipsContextSaveWhenSwitchingFromReleasedHandler) {
  ContextSwitchCounts counts;
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr,
          std::make_unique<ContextSwitchFakeLlmExecutor>(&counts),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> outgoing,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> incoming,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));
  {
    ASSERT_OK_AND_ASSIGN(
        auto executor,
        resource_manager->AcquireExecutorWithContextHandler(outgoing));
    ASSERT_OK(executor->SetCurrentStep(3));
  }
  outgoing.reset();

  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(incoming));

  EXPECT_EQ(counts.cloned_contexts, 0);
  EXPECT_EQ(counts.restored_contexts, 2);
}

TEST(ResourceManagerTest, SavesContextWhenSwitchingFromLiveHandler) {
  ContextSwitchCounts counts;
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr,
          std::make_unique<ContextSwitchFakeLlmExecutor>(&counts),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> outgoing,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> incoming,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));
  {
    ASSERT_OK_AND_ASSIGN(
        auto executor,
        resource_manager->AcquireExecutorWithContextHandler(outgoing));
    ASSERT_OK(executor->SetCurrentStep(3));
  }

  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(incoming));
  EXPECT_EQ(counts.cloned_contexts, 1);
  ASSERT_OK_AND_ASSIGN(
      auto executor,
      resource_manager->AcquireExecutorWithContextHandler(outgoing));
  EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(3));
  // The incoming handler was still live at step 0 when we switched back.
  EXPECT_EQ(counts.cloned_contexts, 2);
}

TEST(ResourceManagerTest, SavesContextOfReleasedHandlerWithLiveClone) {
  ContextSwitchCounts counts;
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr,
          std::make_unique<ContextSwitchFakeLlmExecutor>(&counts),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> outgoing,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> incoming,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));
  {
    ASSERT_OK_AND_ASSIGN(
        auto executor,
        resource_manager->AcquireExecutorWithContextHandler(outgoing));
    ASSERT_OK(executor->SetCurrentStep(3));
  }
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ContextHandler> clone,
                       resource_manager->CloneContextHandler(outgoing));
  outgoing.reset();

  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(incoming));

  EXPECT_EQ(counts.cloned_contexts, 1);
  EXPECT_TRUE(clone->shared_processed_context()->HasProcessedContext());
  ASSERT_OK_AND_ASSIGN(
      auto executor,
      resource_manager->AcquireExecutorWithContextHandler(clone));
  EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(3));
}

absl::StatusOr<ExecutorInputs> MakeTextInputs(absl::Span<const int> tokens) {
  auto buffer = CopyToTensorBuffer<int>(
      tokens, {1, static_cast<int>(tokens.size())});
  if (!buffer.HasValue()) {
    return absl::InternalError(buffer.Error().Message());
  }
  return ExecutorInputs(ExecutorTextData(std::move(*buffer)), std::nullopt,
                        std::nullopt);
}

TEST(ResourceManagerTest,
     SyncsExecutorStepBeforePrefillingSuffixAfterFullPrefixMatch) {
  ContextSwitchCounts counts;
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr,
          std::make_unique<ContextSwitchFakeLlmExecutor>(
              &counts, std::vector<std::vector<int>>{{1, 2}, {3, 4}, {5, 6}}),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> root,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(root));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({1, 2}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(2));
  }

  // Clone `root` at step 2, then advance `root` to step 4 so the shared
  // `ProcessedTokens` holds {1, 2, 3, 4} while `clone` remains at step 2.
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ContextHandler> clone,
                       resource_manager->CloneContextHandler(root));
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(root));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({3, 4}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(4));
  }

  // Acquire `clone` (restoring runtime current_step to 2) and prefill
  // {3, 4, 5, 6}: `RemoveMatchingTokens` strips {3, 4} up to step 4 ==
  // `processed_tokens->TokenCount()`, and the executor must be synced to step 4
  // before prefilling the remaining suffix {5, 6}.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(clone));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(2));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({3, 4, 5, 6}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(6));
    ASSERT_OK_AND_ASSIGN(const ProcessedTokens* processed_tokens,
                         executor->GetProcessedTokens());
    EXPECT_THAT(processed_tokens->GetCopyOfTokens(),
                ElementsAre(ElementsAre(1, 2, 3, 4, 5, 6)));
  }

  EXPECT_THAT(counts.prefill_start_steps, ElementsAre(0, 2, 4));
  EXPECT_EQ(counts.cloned_contexts, 0);
}

constexpr absl::string_view kTestLmModelPath =
    "litert_lm/runtime/testdata/test_lm.litertlm";
constexpr absl::string_view kTestVisionModelWithAdapterPath =
    "litert_lm/runtime/testdata/dummy_vision_with_adapter.litertlm";

absl::StatusOr<std::unique_ptr<ResourceManager>> CreateWithVisionSettings(
    absl::string_view model_rel_path, bool warmup_on_create) {
  const std::string model_path = (std::filesystem::path(::testing::SrcDir()) /
                                  std::string(model_rel_path))
                                     .string();
  ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
                        ModelAssets::Create(model_path));
  ABSL_ASSIGN_OR_RETURN(
      VisionExecutorSettings settings,
      VisionExecutorSettings::CreateDefault(model_assets,
                                            /*encoder_backend=*/Backend::CPU,
                                            /*adapter_backend=*/Backend::CPU));
  settings.SetWarmupOnCreate(warmup_on_create);
  return ResourceManager::Create(
      /*model_resources=*/nullptr,
      std::make_unique<FakeLlmExecutor>(
          /*vocab_size=*/16,
          /*prefill_tokens_set=*/std::vector<std::vector<int>>{},
          /*decode_tokens_set=*/std::vector<std::vector<int>>{}),
      std::make_unique<VisionExecutorSettings>(std::move(settings)),
      /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr);
}

TEST(ResourceManagerTest, WarmupOnCreateLoadsVisionExecutorAtCreate) {
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      CreateWithVisionSettings(kTestVisionModelWithAdapterPath,
                               /*warmup_on_create=*/true));
  // No TryLoadingVisionExecutor() call: it must already be loaded.
  EXPECT_OK(resource_manager->AcquireVisionExecutor());
}

TEST(ResourceManagerTest, NoWarmupOnCreateDoesNotLoadVisionExecutor) {
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      CreateWithVisionSettings(kTestVisionModelWithAdapterPath,
                               /*warmup_on_create=*/false));
  EXPECT_THAT(resource_manager->AcquireVisionExecutor(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Lazy loading still works.
  EXPECT_OK(resource_manager->TryLoadingVisionExecutor());
  EXPECT_OK(resource_manager->AcquireVisionExecutor());
}

TEST(ResourceManagerTest, WarmupOnCreateVisionLoadFailureDoesNotFailCreate) {
  // test_lm.litertlm has no vision encoder, so loading the vision executor
  // fails with NotFound; Create must still succeed.
  ASSERT_OK_AND_ASSIGN(auto resource_manager,
                       CreateWithVisionSettings(kTestLmModelPath,
                                                /*warmup_on_create=*/true));
  EXPECT_THAT(resource_manager->AcquireVisionExecutor(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::lm
