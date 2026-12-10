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

#include <cstdint>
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
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/audio/audio_executor.h"
#include "runtime/executor/audio/audio_executor_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/fake_llm_executor.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/state_interface.h"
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

// A fake executor that reports a given draft verification support and accepts
// every draft that it verifies.
class DraftVerificationFakeLlmExecutor : public FakeLlmExecutor {
 public:
  explicit DraftVerificationFakeLlmExecutor(absl::Status support)
      : FakeLlmExecutor(/*vocab_size=*/16, /*prefill_tokens_set=*/{},
                        /*decode_tokens_set=*/{}),
        support_(std::move(support)) {}

  absl::Status CheckDraftVerificationSupport() const override {
    return support_;
  }

  absl::StatusOr<DraftVerificationResult> VerifyDraft(
      absl::Span<const int> draft_token_ids,
      const ExecutorDecodeParams& decode_params) override {
    return DraftVerificationResult{
        .tokens =
            std::vector<int>(draft_token_ids.begin(), draft_token_ids.end()),
        .num_accepted = static_cast<int>(draft_token_ids.size())};
  }

 private:
  absl::Status support_;
};

TEST(ResourceManagerTest, AcquiredExecutorForwardsDraftVerificationSupport) {
  for (const absl::Status& support :
       {absl::OkStatus(), absl::FailedPreconditionError("No verify.")}) {
    SCOPED_TRACE(support.ToString());
    ASSERT_OK_AND_ASSIGN(
        auto resource_manager,
        ResourceManager::Create(
            /*model_resources=*/nullptr,
            std::make_unique<DraftVerificationFakeLlmExecutor>(support),
            /*vision_executor_settings=*/nullptr,
            /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                         resource_manager->AcquireExecutor());
    EXPECT_EQ(executor->CheckDraftVerificationSupport(), support);
  }
}

TEST(ResourceManagerTest, AcquiredExecutorForwardsDraftVerification) {
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr,
          std::make_unique<DraftVerificationFakeLlmExecutor>(absl::OkStatus()),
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
  // The defaults of `LlmExecutor`.
  EXPECT_THAT(executor.LlmExecutor::CheckDraftVerificationSupport(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(
      executor.LlmExecutor::VerifyDraft({3, 1, 4}, ExecutorDecodeParams()),
      StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(ResourceManagerTest, ExecutorsDontVerifyDraftsByDefault) {
  FakeLlmExecutor executor(/*vocab_size=*/16, /*prefill_tokens_set=*/{},
                           /*decode_tokens_set=*/{});
  executor.SetDraftVerificationSupport(absl::OkStatus());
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
  std::vector<int> clone_steps;
  absl::Status clone_status = absl::OkStatus();
};

// A fake executor that counts context installs and tracks processed tokens,
// runtime state, and LoRA ID per context, matching the LiteRT compiled model
// executor semantics (including `Reset()` clearing processed tokens on step 0).
class ContextSwitchFakeLlmExecutor : public FakeLlmExecutor {
 public:
  static constexpr int kDecodedToken = 9;

  explicit ContextSwitchFakeLlmExecutor(ContextSwitchCounts* counts)
      : FakeLlmExecutor(/*vocab_size=*/16, /*prefill_tokens_set=*/{},
                        /*decode_tokens_set=*/{}),
        counts_(counts),
        llm_context_(NewContext(/*lora_id=*/std::nullopt, RuntimeConfig())) {}

  using FakeLlmExecutor::Decode;
  using FakeLlmExecutor::Prefill;
  using FakeLlmExecutor::RestoreContext;

  absl::Status Prefill(const ExecutorInputs& inputs) override {
    return Prefill(inputs, ExecutorPrefillParams());
  }

  absl::Status Prefill(const ExecutorInputs& inputs,
                       const ExecutorPrefillParams& prefill_params) override {
    counts_->prefill_start_steps.push_back(current_step());
    ABSL_ASSIGN_OR_RETURN(const TensorBuffer* token_ids,
                          inputs.GetTextTokenIdsPtr());
    LITERT_ASSIGN_OR_RETURN(std::vector<int> ids,
                            CopyFromTensorBuffer<int>(*token_ids));
    ABSL_RETURN_IF_ERROR(processed_tokens().RollBackToStep(current_step()));
    processed_tokens().AddProcessedTokens(ids);
    current_step() += static_cast<int>(ids.size());
    return absl::OkStatus();
  }

  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      const ExecutorDecodeParams& decode_params) override {
    ABSL_RETURN_IF_ERROR(processed_tokens().RollBackToStep(current_step()));
    processed_tokens().AddProcessedTokens({kDecodedToken});
    ++current_step();
    return std::vector<std::vector<int>>{{kDecodedToken}};
  }

  absl::StatusOr<int> GetCurrentStep() const override {
    return llm_context_->runtime_state().current_step;
  }

  absl::Status SetCurrentStep(int new_step) override {
    if (new_step < 0) {
      return absl::InvalidArgumentError("The step is out of range.");
    }
    if (new_step == 0) {
      return Reset();
    }
    current_step() = new_step;
    return absl::OkStatus();
  }

  absl::Status Reset() override {
    current_step() = 0;
    return processed_tokens().RollBackToStep(0);
  }

  absl::StatusOr<const ProcessedTokens*> GetProcessedTokens() const override {
    return &processed_tokens();
  }

  absl::StatusOr<std::unique_ptr<LlmContext>> CreateNewContext(
      std::optional<uint32_t> lora_id,
      RuntimeConfig runtime_config) const override {
    return NewContext(lora_id, std::move(runtime_config));
  }

  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext() const override {
    if (!counts_->clone_status.ok()) {
      return counts_->clone_status;
    }
    ++counts_->cloned_contexts;
    counts_->clone_steps.push_back(llm_context_->runtime_state().current_step);
    auto processed_context = std::make_unique<FakeProcessedContext>();
    processed_context->set_lora_id(llm_context_->processed_context().lora_id());
    processed_context->processed_tokens() = processed_tokens();
    return std::make_unique<LlmContext>(
        std::move(processed_context),
        std::make_unique<RuntimeConfig>(llm_context_->runtime_config()),
        std::make_unique<RuntimeState>(llm_context_->runtime_state()));
  }

  absl::Status RestoreContext(
      std::unique_ptr<LlmContext> llm_context) override {
    ++counts_->restored_contexts;
    llm_context_ = std::move(llm_context);
    if (llm_context_->runtime_state().current_step == 0) {
      return Reset();
    }
    return absl::OkStatus();
  }

  absl::StatusOr<RuntimeConfig> GetRuntimeConfig() const override {
    return llm_context_->runtime_config();
  }

  absl::Status UpdateRuntimeConfig(
      const RuntimeConfig& runtime_config) override {
    llm_context_->runtime_config() = runtime_config;
    return absl::OkStatus();
  }

  absl::StatusOr<RuntimeState> GetRuntimeState() const override {
    return llm_context_->runtime_state();
  }

  absl::Status UpdateRuntimeState(const RuntimeState& runtime_state) override {
    ++counts_->updated_runtime_states;
    llm_context_->runtime_state() = runtime_state;
    return absl::OkStatus();
  }

  std::optional<uint32_t> loaded_lora_id() const {
    return llm_context_->processed_context().lora_id();
  }

 private:
  static std::unique_ptr<LlmContext> NewContext(std::optional<uint32_t> lora_id,
                                                RuntimeConfig runtime_config) {
    auto processed_context = std::make_unique<FakeProcessedContext>();
    processed_context->set_lora_id(lora_id);
    return std::make_unique<LlmContext>(
        std::move(processed_context),
        std::make_unique<RuntimeConfig>(std::move(runtime_config)),
        std::make_unique<RuntimeState>());
  }

  int& current_step() { return llm_context_->runtime_state().current_step; }
  ProcessedTokens& processed_tokens() {
    return llm_context_->processed_context().processed_tokens();
  }
  const ProcessedTokens& processed_tokens() const {
    return llm_context_->processed_context().processed_tokens();
  }

  ContextSwitchCounts* counts_;
  std::unique_ptr<LlmContext> llm_context_;
};

// Clones eagerly own independent contexts, so switching between a session and
// its clones always goes through `RestoreContext()` rather than
// `UpdateRuntimeState()`.
TEST(ResourceManagerTest,
     CloneContextHandlerEagerlyClonesAndSwitchesViaRestoreContext) {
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
  EXPECT_EQ(counts.cloned_contexts, 2);

  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(clone_1));
  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(clone_2));
  EXPECT_EQ(counts.restored_contexts, 3);
  EXPECT_EQ(counts.updated_runtime_states, 0);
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
// copy of its ring buffer KV cache), numbered by `CloneContext()` call.
class LocalStateFakeLlmExecutor : public ContextSwitchFakeLlmExecutor {
 public:
  explicit LocalStateFakeLlmExecutor(ContextSwitchCounts* counts)
      : ContextSwitchFakeLlmExecutor(counts) {}

  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext() const override {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<LlmContext> context,
                          ContextSwitchFakeLlmExecutor::CloneContext());
    context->runtime_state().local_state =
        std::make_shared<MarkerState>(++num_markers_);
    return context;
  }

  absl::Status RestoreContext(
      std::unique_ptr<LlmContext> llm_context) override {
    const auto* marker = dynamic_cast<const MarkerState*>(
        llm_context->runtime_state().local_state.get());
    if (marker != nullptr) {
      restored_markers_.push_back(marker->id());
    }
    return ContextSwitchFakeLlmExecutor::RestoreContext(std::move(llm_context));
  }

  const std::vector<int>& restored_markers() const { return restored_markers_; }

 private:
  mutable int num_markers_ = 0;
  std::vector<int> restored_markers_;
};

// The resource manager preserves each handler's `RuntimeState::local_state`
// across eager `CloneContext()` and `RestoreContext()` switches.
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
  // Marker 1: the clone's snapshot of the loaded source's runtime state.
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ContextHandler> clone,
                       resource_manager->CloneContextHandler(source));
  // Marker 2: the source's snapshot saved when switching to the clone.
  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(clone));
  // Marker 3: the clone's snapshot saved when switching back to the source.
  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(source));
  // Marker 4: the source's snapshot saved when switching back to the clone.
  ASSERT_OK(resource_manager->AcquireExecutorWithContextHandler(clone));
  EXPECT_THAT(executor_ptr->restored_markers(), ElementsAre(1, 2, 3));
  EXPECT_EQ(counts.restored_contexts, 4);
  EXPECT_EQ(counts.cloned_contexts, 4);
  EXPECT_EQ(counts.updated_runtime_states, 0);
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

  // `CloneContextHandler(outgoing)` eagerly cloned `outgoing`'s context into
  // `clone`; switching away from the released `outgoing` skips saving it.
  EXPECT_EQ(counts.cloned_contexts, 1);
  EXPECT_TRUE(clone->HasProcessedContext());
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
          std::make_unique<ContextSwitchFakeLlmExecutor>(&counts),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> root,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(root));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs_1, MakeTextInputs({1, 2}));
    ASSERT_OK(executor->Prefill(inputs_1, ExecutorPrefillParams()));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs_2, MakeTextInputs({3, 4}));
    ASSERT_OK(executor->Prefill(inputs_2, ExecutorPrefillParams()));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(4));

    // Rewind `root` to step 2 and prefill {3, 4, 5, 6}: `RemoveMatchingTokens`
    // strips {3, 4} up to step 4 == `processed_tokens->TokenCount()`, and the
    // executor must be synced to step 4 before prefilling the suffix {5, 6}.
    ASSERT_OK(executor->SetCurrentStep(2));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(2));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs_3, MakeTextInputs({3, 4, 5, 6}));
    ASSERT_OK(executor->Prefill(inputs_3, ExecutorPrefillParams()));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(6));
    ASSERT_OK_AND_ASSIGN(const ProcessedTokens* processed_tokens,
                         executor->GetProcessedTokens());
    EXPECT_THAT(processed_tokens->GetCopyOfTokens(),
                ElementsAre(ElementsAre(1, 2, 3, 4, 5, 6)));
  }

  EXPECT_THAT(counts.prefill_start_steps, ElementsAre(0, 2, 4));
  EXPECT_EQ(counts.cloned_contexts, 0);
}

TEST(ResourceManagerTest, EagerCloneIsolatesFromSubsequentMutations) {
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
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(root));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({1, 2}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
  }

  // Cloning eagerly snapshots `root` at step 2.
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ContextHandler> clone,
                       resource_manager->CloneContextHandler(root));
  EXPECT_THAT(counts.clone_steps, ElementsAre(2));

  // Mutating `root` via Prefill, Decode, SetCurrentStep(0), and Reset does not
  // trigger extra clones or disturb `clone`.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(root));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({3, 4}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
    ASSERT_OK(executor->Decode());
    ASSERT_OK(executor->SetCurrentStep(0));
    ASSERT_OK(executor->Reset());
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(0));
  }
  EXPECT_THAT(counts.clone_steps, ElementsAre(2));

  // Switching to `clone` saves `root` (at step 0) and restores `clone` at
  // step 2 with its processed tokens intact for follow-up prefill and decode.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(clone));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(2));
    ASSERT_OK_AND_ASSIGN(const ProcessedTokens* processed_tokens,
                         executor->GetProcessedTokens());
    EXPECT_THAT(processed_tokens->GetCopyOfTokens(),
                ElementsAre(ElementsAre(1, 2)));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs followup, MakeTextInputs({7, 8}));
    ASSERT_OK(executor->Prefill(followup, ExecutorPrefillParams()));
    ASSERT_OK(executor->Decode());
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(5));
    EXPECT_THAT(processed_tokens->GetCopyOfTokens(),
                ElementsAre(ElementsAre(
                    1, 2, 7, 8, ContextSwitchFakeLlmExecutor::kDecodedToken)));
  }
  EXPECT_THAT(counts.clone_steps, ElementsAre(2, 0));
}

TEST(ResourceManagerTest,
     MidConversationCloneSurvivesOriginalRewindToStepZero) {
  ContextSwitchCounts counts;
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr,
          std::make_unique<ContextSwitchFakeLlmExecutor>(&counts),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> original,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(original));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({1, 2, 3}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
    ASSERT_OK(executor->Decode());
  }

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ContextHandler> clone,
                       resource_manager->CloneContextHandler(original));

  // Rewind `original` to step 0 (which clears its processed tokens) and resend
  // the same prompt.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(original));
    ASSERT_OK(executor->SetCurrentStep(0));
    ASSERT_OK_AND_ASSIGN(const ProcessedTokens* processed_tokens,
                         executor->GetProcessedTokens());
    EXPECT_EQ(processed_tokens->TokenCount(), 0);
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({1, 2, 3}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(3));
  }

  // `clone` still has its full mid-conversation context and can prefill and
  // decode follow-up tokens.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(clone));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(4));
    ASSERT_OK_AND_ASSIGN(const ProcessedTokens* processed_tokens,
                         executor->GetProcessedTokens());
    EXPECT_THAT(processed_tokens->GetCopyOfTokens(),
                ElementsAre(ElementsAre(
                    1, 2, 3, ContextSwitchFakeLlmExecutor::kDecodedToken)));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs followup, MakeTextInputs({5, 6}));
    ASSERT_OK(executor->Prefill(followup, ExecutorPrefillParams()));
    ASSERT_OK(executor->Decode());
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(7));
    EXPECT_THAT(processed_tokens->GetCopyOfTokens(),
                ElementsAre(ElementsAre(
                    1, 2, 3, ContextSwitchFakeLlmExecutor::kDecodedToken, 5, 6,
                    ContextSwitchFakeLlmExecutor::kDecodedToken)));
  }
}

TEST(ResourceManagerTest,
     CloneAtStepZeroIsolatesProcessedTokensAndKeepsLoraId) {
  ContextSwitchCounts counts;
  auto llm_executor = std::make_unique<ContextSwitchFakeLlmExecutor>(&counts);
  ContextSwitchFakeLlmExecutor* fake_executor = llm_executor.get();
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr, std::move(llm_executor),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmContext> llm_context,
      fake_executor->CreateNewContext(/*lora_id=*/1, RuntimeConfig()));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ContextHandler> original,
                       ContextHandler::Create(std::move(llm_context)));

  // Clone at step 0, and clone of that clone, keep `lora_id` and isolate
  // processed tokens from `original`.
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ContextHandler> clone,
                       resource_manager->CloneContextHandler(original));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ContextHandler> clone_of_clone,
                       resource_manager->CloneContextHandler(clone));
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(clone));
    EXPECT_EQ(fake_executor->loaded_lora_id(), std::optional<uint32_t>(1));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({1, 2, 3}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(clone_of_clone));
    EXPECT_EQ(fake_executor->loaded_lora_id(), std::optional<uint32_t>(1));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(0));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(original));
    EXPECT_EQ(fake_executor->loaded_lora_id(), std::optional<uint32_t>(1));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(0));
    ASSERT_OK_AND_ASSIGN(const ProcessedTokens* processed_tokens,
                         executor->GetProcessedTokens());
    EXPECT_EQ(processed_tokens->TokenCount(), 0);

    // Advance and rewind `original` to step 0, then clone again: LoRA ID is
    // still preserved.
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({4, 5}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
    ASSERT_OK(executor->SetCurrentStep(0));
  }
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ContextHandler> clone_after_rewind,
                       resource_manager->CloneContextHandler(original));
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                         resource_manager->AcquireExecutorWithContextHandler(
                             clone_after_rewind));
    EXPECT_EQ(fake_executor->loaded_lora_id(), std::optional<uint32_t>(1));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(0));
  }
}

TEST(ResourceManagerTest, CloneContextHandlerLoadsAndClonesUnloadedHandler) {
  ContextSwitchCounts counts;
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr,
          std::make_unique<ContextSwitchFakeLlmExecutor>(&counts),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> session_a,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> session_b,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));

  // Advance `session_a` to step 2, then switch to `session_b` (step 3) so
  // `session_a` is no longer loaded in the executor.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(session_a));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({1, 2}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(session_b));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({5, 6, 7}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(3));
  }

  // Cloning the unloaded `session_a` swaps out `session_b` (step 3), loads
  // `session_a` (step 2), and eagerly clones `session_a` at step 2.
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ContextHandler> clone_a,
                       resource_manager->CloneContextHandler(session_a));
  EXPECT_THAT(counts.clone_steps, ElementsAre(2, 3, 2));

  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(clone_a));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(2));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(session_b));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(3));
  }
}

TEST(ResourceManagerTest, CloneContextHandlerPropagatesCloneError) {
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
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(root));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({1, 2}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
  }

  counts.clone_status = absl::InternalError("clone failed");
  EXPECT_THAT(resource_manager->CloneContextHandler(root),
              StatusIs(absl::StatusCode::kInternal));

  // `root` remains intact and usable after the failed clone.
  counts.clone_status = absl::OkStatus();
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(root));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(2));
    ASSERT_OK_AND_ASSIGN(const ProcessedTokens* processed_tokens,
                         executor->GetProcessedTokens());
    EXPECT_THAT(processed_tokens->GetCopyOfTokens(),
                ElementsAre(ElementsAre(1, 2)));
  }
}

TEST(ResourceManagerTest,
     CloneContextHandlerUnloadedPreservesHandlersOnSaveCloneError) {
  ContextSwitchCounts counts;
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr,
          std::make_unique<ContextSwitchFakeLlmExecutor>(&counts),
          /*vision_executor_settings=*/nullptr,
          /*audio_executor_settings=*/nullptr, /*litert_env=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> session_a,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> session_b,
      resource_manager->CreateContextHandler(SessionConfig::CreateDefault()));

  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(session_a));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({1, 2}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(session_b));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({5, 6, 7}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
  }

  // Cloning unloaded `session_a` fails during the save-phase CloneContext of
  // `session_b`; neither handler loses its context.
  counts.clone_status = absl::InternalError("save clone failed");
  EXPECT_THAT(resource_manager->CloneContextHandler(session_a),
              StatusIs(absl::StatusCode::kInternal));

  counts.clone_status = absl::OkStatus();
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(session_b));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(3));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(session_a));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(2));
  }
}

class FailingRestoreAudioContext : public AudioContext {
 public:
  absl::StatusOr<std::unique_ptr<AudioContext>> Clone() const override {
    return std::make_unique<FailingRestoreAudioContext>();
  }
};

class FailingRestoreAudioExecutor : public AudioExecutor {
 public:
  explicit FailingRestoreAudioExecutor(absl::Status* restore_status)
      : restore_status_(restore_status) {}

  absl::StatusOr<ExecutorAudioData> Encode(
      const TensorBuffer& spectrogram_tensor) override {
    return ExecutorAudioData();
  }
  absl::Status Reset() override { return absl::OkStatus(); }
  absl::StatusOr<ExecutorAudioData> Flush() override {
    return ExecutorAudioData();
  }
  absl::StatusOr<AudioExecutorProperties> GetAudioExecutorProperties()
      const override {
    return AudioExecutorProperties{.is_streaming_model = true};
  }
  absl::StatusOr<std::unique_ptr<AudioContext>> CreateNewContext() override {
    return std::make_unique<FailingRestoreAudioContext>();
  }
  absl::StatusOr<std::unique_ptr<AudioContext>> CloneContext() override {
    return std::make_unique<FailingRestoreAudioContext>();
  }
  absl::StatusOr<std::unique_ptr<AudioContext>> CloneContext(
      const AudioContext& audio_context) override {
    return audio_context.Clone();
  }
  absl::Status RestoreContext(
      std::unique_ptr<AudioContext> audio_context) override {
    return *restore_status_;
  }

 private:
  absl::Status* restore_status_;
};

TEST(ResourceManagerTest,
     CloneContextHandlerUnloadedPreservesHandlersOnAudioRestoreError) {
  ContextSwitchCounts counts;
  absl::Status audio_restore_status = absl::OkStatus();
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create("fake_model"));
  ASSERT_OK_AND_ASSIGN(auto audio_settings,
                       AudioExecutorSettings::CreateDefault(
                           model_assets, /*max_sequence_length=*/
                           16, Backend::CPU, Backend::CPU));
  ASSERT_OK_AND_ASSIGN(
      auto resource_manager,
      ResourceManager::Create(
          /*model_resources=*/nullptr,
          std::make_unique<ContextSwitchFakeLlmExecutor>(&counts),
          /*vision_executor_settings=*/nullptr,
          std::make_unique<AudioExecutorSettings>(std::move(audio_settings)),
          /*litert_env=*/nullptr,
          std::make_unique<FailingRestoreAudioExecutor>(
              &audio_restore_status)));

  SessionConfig audio_session_config = SessionConfig::CreateDefault();
  audio_session_config.SetAudioModalityEnabled(true);
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> session_a,
      resource_manager->CreateContextHandler(audio_session_config));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<ContextHandler> session_b,
      resource_manager->CreateContextHandler(audio_session_config));

  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(session_a));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({1, 2}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(session_b));
    ASSERT_OK_AND_ASSIGN(ExecutorInputs inputs, MakeTextInputs({5, 6, 7}));
    ASSERT_OK(executor->Prefill(inputs, ExecutorPrefillParams()));
  }

  // Audio RestoreContext fails when cloning unloaded `session_a`; both
  // `session_a` and `session_b` keep their saved contexts and recover cleanly.
  audio_restore_status = absl::InternalError("audio restore failed");
  EXPECT_THAT(resource_manager->CloneContextHandler(session_a),
              StatusIs(absl::StatusCode::kInternal));

  audio_restore_status = absl::OkStatus();
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(session_a));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(2));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager->AcquireExecutorWithContextHandler(session_b));
    EXPECT_THAT(executor->GetCurrentStep(), IsOkAndHolds(3));
  }
}

}  // namespace
}  // namespace litert::lm
