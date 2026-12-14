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

// Runs sessions that share a processed context, as a cloned session and its
// origin do, on LlmLiteRtCompiledModelExecutorStatic with the checksum fake LM
// test models (testdata/checksum_fake_lm*.tflite).
// The fake LM predicts, as the next token, a checksum of its context and of
// the state that it keeps, so every decoded token checks the state that the
// resource manager gave the session to run on.

#include <algorithm>
#include <filesystem>  // NOLINT(build/c++17)
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/framework/resource_management/context_handler/context_handler.h"
#include "runtime/framework/resource_management/resource_manager.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

// The fake LM helpers below are copies of those in
// executor/llm_litert_compiled_model_executor_checksum_fake_lm_test.cc.

constexpr char kTestdataDir[] =
    "litert_lm/runtime/testdata";

// Vocabulary and KV cache sizes of the fake LM.
constexpr int kFakeLmVocabSize = 32;
constexpr int kFakeLmContextSize = 64;

std::string FakeLmModelPath(absl::string_view file_name) {
  return (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
          std::string(file_name))
      .string();
}

// The number of tokens that the local attention of the ring variant sees.
constexpr int kFakeLmWindowSize = 8;

// Where a fake LM keeps what it has processed.
enum class FakeLmVariant {
  // In a KV cache with an entry for every position.
  kKvCache,
  // Also in a recurrent state, which every token changes in place.
  kRecurrent,
  // Also in a local KV cache that is a ring buffer, which a token overwrites
  // once the ring has wrapped.
  kRing,
};

// Returns the token that the fake LM `variant` predicts after `context`: the
// checksum (c[0] + ... + c[p] + p) % 32 of the context c[0], ..., c[p], plus
// what the variant adds for the state that it overwrites in place.
int FakeLmNextToken(absl::Span<const int> context, FakeLmVariant variant) {
  const int size = static_cast<int>(context.size());
  const int sum = std::accumulate(context.begin(), context.end(), 0);
  int checksum = sum + size - 1;
  switch (variant) {
    case FakeLmVariant::kKvCache:
      break;
    case FakeLmVariant::kRecurrent:
      // The state holds the sum of the tokens, and that sum with one more for
      // every token.
      checksum += sum + (sum + size);
      break;
    case FakeLmVariant::kRing: {
      const absl::Span<const int> window =
          context.last(std::min(size, kFakeLmWindowSize));
      checksum += 3 * std::accumulate(window.begin(), window.end(), 0);
      break;
    }
  }
  return checksum % kFakeLmVocabSize;
}

// Returns the executor metadata of the ring variant. The executor only fills
// a local attention mask for a ring buffer if the metadata of the model has
// the size of the window.
proto::ExecutorMetadata FakeLmRingExecutorMetadata() {
  proto::ExecutorMetadata metadata;
  proto::LlmExecutorMetadata* llm_metadata =
      metadata.mutable_llm_executor_metadata();
  const auto add_state_buffer = [llm_metadata](const std::string& name,
                                               proto::StateBuffer::Type type) {
    proto::StateBuffer* state_buffer = llm_metadata->add_state_buffers();
    state_buffer->set_prefill_input_name(name);
    state_buffer->set_prefill_output_name(name);
    state_buffer->set_decode_input_name(name);
    state_buffer->set_decode_output_name(name);
    state_buffer->set_type(type);
    state_buffer->set_sequence_axis(2);
  };
  add_state_buffer("kv_cache_k_0", proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE);
  add_state_buffer("kv_cache_v_0", proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE);
  add_state_buffer("kv_cache_local_k_0",
                   proto::StateBuffer::TYPE_LOCAL_KEY_CACHE);
  add_state_buffer("kv_cache_local_v_0",
                   proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE);
  llm_metadata->mutable_attention_mask_settings()->set_sliding_window_size(
      kFakeLmWindowSize);
  return metadata;
}

// Serves a fake LM as the prefill/decode model of a bundle, optionally with
// executor metadata.
class FakeLmModelResources : public ModelResources {
 public:
  static absl::StatusOr<std::unique_ptr<FakeLmModelResources>> Create(
      absl::string_view model_file,
      std::optional<proto::ExecutorMetadata> executor_metadata) {
    LITERT_ASSIGN_OR_RETURN(auto model,
                            Model::CreateFromFile(FakeLmModelPath(model_file)));
    return absl::WrapUnique(new FakeLmModelResources(
        std::move(model), std::move(executor_metadata)));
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
    return absl::NotFoundError("The fake LM bundle has no such model.");
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("The fake LM has no tokenizer.");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("The fake LM has no LLM metadata.");
  }

  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    if (!executor_metadata_.has_value()) {
      return absl::UnimplementedError("The fake LM has no executor metadata.");
    }
    return &*executor_metadata_;
  }

 private:
  FakeLmModelResources(Model model,
                       std::optional<proto::ExecutorMetadata> executor_metadata)
      : model_(std::move(model)),
        executor_metadata_(std::move(executor_metadata)) {}

  Model model_;
  std::optional<proto::ExecutorMetadata> executor_metadata_;
};

struct FakeLmTestCase {
  std::string name;
  std::string model_file;
  FakeLmVariant variant;
};

// A session as the resource manager sees it, with the tokens that it has
// processed or holds pending.
struct TestSession {
  std::shared_ptr<ContextHandler> handler;
  std::vector<int> context;
};

class SharedContextFakeLmTest
    : public ::testing::TestWithParam<FakeLmTestCase> {
 protected:
  void SetUp() override {
    const FakeLmTestCase& test_case = GetParam();
    std::optional<proto::ExecutorMetadata> executor_metadata;
    if (test_case.variant == FakeLmVariant::kRing) {
      executor_metadata = FakeLmRingExecutorMetadata();
    }
    ASSERT_OK_AND_ASSIGN(model_resources_, FakeLmModelResources::Create(
                                               test_case.model_file,
                                               std::move(executor_metadata)));
    ASSERT_OK_AND_ASSIGN(
        auto model_assets,
        ModelAssets::Create(FakeLmModelPath(test_case.model_file)));
    ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                            model_assets, Backend::CPU));
    settings.SetCacheDir(":nocache");
    settings.SetMaxNumTokens(kFakeLmContextSize);
    CpuConfig cpu_config;
    cpu_config.number_of_threads = 1;
    settings.SetBackendConfig(cpu_config);
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    env_ = std::make_unique<Environment>(std::move(env));
    ASSERT_OK_AND_ASSIGN(auto executor,
                         LlmLiteRtCompiledModelExecutorStatic::Create(
                             settings, *env_, *model_resources_));
    ASSERT_OK_AND_ASSIGN(resource_manager_,
                         ResourceManager::Create(
                             /*model_resources=*/nullptr, std::move(executor),
                             /*vision_executor_settings=*/nullptr,
                             /*audio_executor_settings=*/nullptr, env_.get()));
  }

  // Creates a session with an empty context.
  void CreateSession(TestSession* session) {
    SessionConfig session_config = SessionConfig::CreateDefault();
    session_config.GetMutableSamplerParams() = GreedySamplerParams();
    ASSERT_OK_AND_ASSIGN(
        session->handler,
        resource_manager_->CreateContextHandler(session_config));
    session->context.clear();
  }

  // Makes `clone` a clone of `origin`, which shares its processed context.
  void Clone(const TestSession& origin, TestSession* clone) {
    ASSERT_OK_AND_ASSIGN(
        clone->handler, resource_manager_->CloneContextHandler(origin.handler));
    clone->context = origin.context;
  }

  // Prefills `tokens` in `session`.
  absl::Status Prefill(TestSession& session, std::vector<int> tokens) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager_->AcquireExecutorWithContextHandler(session.handler));
    LITERT_ASSIGN_OR_RETURN(
        auto tokens_buffer,
        CopyToTensorBuffer<int>(tokens, {1, static_cast<int>(tokens.size())}));
    ExecutorInputs inputs;
    inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
    ABSL_RETURN_IF_ERROR(executor->Prefill(inputs));
    session.context.insert(session.context.end(), tokens.begin(), tokens.end());
    return absl::OkStatus();
  }

  // Decodes `num_steps` tokens in `session`, expecting each to be the fake
  // LM's prediction for the context of the session.
  void DecodeAndExpectFakeLmTokens(TestSession& session, int num_steps) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager_->AcquireExecutorWithContextHandler(session.handler));
    for (int step = 0; step < num_steps; ++step) {
      SCOPED_TRACE(::testing::Message()
                   << "Context size: " << session.context.size());
      ASSERT_OK_AND_ASSIGN(auto output_tokens, executor->Decode());
      ASSERT_EQ(output_tokens.size(), 1);
      ASSERT_EQ(output_tokens[0].size(), 1);
      EXPECT_EQ(output_tokens[0][0],
                FakeLmNextToken(session.context, GetParam().variant));
      session.context.push_back(output_tokens[0][0]);
    }
    ASSERT_OK_AND_ASSIGN(const int current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, session.context.size());
  }

  // Brings `session` back to the start by moving its step.
  absl::Status GoBackToTheStart(TestSession& session) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager_->AcquireExecutorWithContextHandler(session.handler));
    ABSL_RETURN_IF_ERROR(executor->SetCurrentStep(0));
    session.context.clear();
    return absl::OkStatus();
  }

  // Clears the context of `session`.
  absl::Status Reset(TestSession& session) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager_->AcquireExecutorWithContextHandler(session.handler));
    ABSL_RETURN_IF_ERROR(executor->Reset());
    session.context.clear();
    return absl::OkStatus();
  }

  // Saves the context of `session`, as `SessionInterface::SaveContext()` does.
  absl::StatusOr<std::unique_ptr<ProcessedContext>> SaveContext(
      TestSession& session) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager_->AcquireExecutorWithContextHandler(session.handler));
    return executor->SaveContext();
  }

  // Brings `session` back to `saved_context`, which holds `saved_tokens`.
  absl::Status RestoreContext(TestSession& session,
                              std::unique_ptr<ProcessedContext> saved_context,
                              const std::vector<int>& saved_tokens) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager_->AcquireExecutorWithContextHandler(session.handler));
    ABSL_RETURN_IF_ERROR(executor->RestoreContext(std::move(saved_context)));
    session.context = saved_tokens;
    return absl::OkStatus();
  }

  // Copies the whole context of `session`: its tokens, state and step.
  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext(
      TestSession& session) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager_->AcquireExecutorWithContextHandler(session.handler));
    return executor->CloneContext();
  }

  // Brings `session` back to `llm_context`, which holds `saved_tokens`.
  absl::Status RestoreContext(TestSession& session,
                              std::unique_ptr<LlmContext> llm_context,
                              const std::vector<int>& saved_tokens) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<LlmExecutor> executor,
        resource_manager_->AcquireExecutorWithContextHandler(session.handler));
    ABSL_RETURN_IF_ERROR(executor->RestoreContext(std::move(llm_context)));
    session.context = saved_tokens;
    return absl::OkStatus();
  }

  std::unique_ptr<Environment> env_;
  std::unique_ptr<FakeLmModelResources> model_resources_;
  std::unique_ptr<ResourceManager> resource_manager_;
};

// Going back to the start clears the state of the executor, which must not be
// the state that a clone still runs on.
TEST_P(SharedContextFakeLmTest, ASessionStartsOverNextToAClone) {
  TestSession origin;
  ASSERT_NO_FATAL_FAILURE(CreateSession(&origin));
  ASSERT_OK(Prefill(origin, {9, 2, 4, 1, 5}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(origin, 4));
  TestSession clone;
  ASSERT_NO_FATAL_FAILURE(Clone(origin, &clone));

  ASSERT_OK(GoBackToTheStart(origin));
  ASSERT_OK(Prefill(origin, {2, 7, 1}));

  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(clone, 3));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(origin, 3));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(clone, 2));
}

// A session that is at the start already has nothing to clear, so going back
// to the start makes no copy: the session stays on the context that it shares
// with a clone.
TEST_P(SharedContextFakeLmTest,
       ASessionAtTheStartGoesBackToTheStartNextToAClone) {
  TestSession origin;
  ASSERT_NO_FATAL_FAILURE(CreateSession(&origin));
  TestSession clone;
  ASSERT_NO_FATAL_FAILURE(Clone(origin, &clone));
  ASSERT_EQ(origin.handler->shared_processed_context(),
            clone.handler->shared_processed_context());

  ASSERT_OK(GoBackToTheStart(origin));

  EXPECT_EQ(origin.handler->shared_processed_context(),
            clone.handler->shared_processed_context());
  ASSERT_OK(Prefill(origin, {2, 7, 1}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(origin, 3));
}

// So does a reset.
TEST_P(SharedContextFakeLmTest, ASessionIsResetNextToAClone) {
  TestSession origin;
  ASSERT_NO_FATAL_FAILURE(CreateSession(&origin));
  ASSERT_OK(Prefill(origin, {9, 2, 4, 1, 5}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(origin, 4));
  TestSession clone;
  ASSERT_NO_FATAL_FAILURE(Clone(origin, &clone));

  ASSERT_OK(Reset(origin));
  ASSERT_OK(Prefill(origin, {2, 7, 1}));

  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(clone, 3));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(origin, 3));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(clone, 2));
}

// Restoring a saved context replaces the tokens and the state of the executor,
// which must not be the ones that a clone still runs on.
TEST_P(SharedContextFakeLmTest, ASessionRestoresASavedContextNextToAClone) {
  TestSession origin;
  ASSERT_NO_FATAL_FAILURE(CreateSession(&origin));
  ASSERT_OK(Prefill(origin, {9, 2, 4, 1, 5}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ProcessedContext> saved_context,
                       SaveContext(origin));
  const std::vector<int> saved_tokens = origin.context;
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(origin, 4));
  TestSession clone;
  ASSERT_NO_FATAL_FAILURE(Clone(origin, &clone));

  ASSERT_OK(RestoreContext(origin, std::move(saved_context), saved_tokens));
  ASSERT_OK(Prefill(origin, {2, 7, 1}));

  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(clone, 3));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(origin, 3));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(clone, 2));
}

// So does restoring a whole context, with its step and runtime config.
TEST_P(SharedContextFakeLmTest, ASessionRestoresAWholeContextNextToAClone) {
  TestSession origin;
  ASSERT_NO_FATAL_FAILURE(CreateSession(&origin));
  ASSERT_OK(Prefill(origin, {9, 2, 4, 1, 5}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> llm_context,
                       CloneContext(origin));
  const std::vector<int> saved_tokens = origin.context;
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(origin, 4));
  TestSession clone;
  ASSERT_NO_FATAL_FAILURE(Clone(origin, &clone));

  ASSERT_OK(RestoreContext(origin, std::move(llm_context), saved_tokens));
  ASSERT_OK(Prefill(origin, {2, 7, 1}));

  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(clone, 3));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(origin, 3));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(clone, 2));
}

// Closing the sole session calls ResetCurrentHandler() and starting the next
// session calls RestoreContext() at step 0. Both global/local KV cache and
// recurrent-state models must start the new sequence cleanly.
TEST_P(SharedContextFakeLmTest, SequentialSessionsAfterResetCurrentHandler) {
  TestSession first;
  ASSERT_NO_FATAL_FAILURE(CreateSession(&first));
  // Fill beyond RING_SIZE (16) so stale non-zero entries remain in the ring
  // buffer and global KV cache when the second session runs.
  ASSERT_OK(
      Prefill(first, {9, 2, 4, 1, 5, 6, 3, 8, 7, 3, 5, 2, 6, 4, 9, 1, 7}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(first, 4));
  first.handler.reset();
  resource_manager_->ResetCurrentHandler();

  TestSession second;
  ASSERT_NO_FATAL_FAILURE(CreateSession(&second));
  ASSERT_OK(Prefill(second, {2, 7, 1}));
  ASSERT_NO_FATAL_FAILURE(DecodeAndExpectFakeLmTokens(second, 16));
}

INSTANTIATE_TEST_SUITE_P(
    FakeLms, SharedContextFakeLmTest,
    ::testing::Values(
        FakeLmTestCase{.name = "KvCache",
                       .model_file = "checksum_fake_lm.tflite",
                       .variant = FakeLmVariant::kKvCache},
        FakeLmTestCase{.name = "RecurrentState",
                       .model_file = "checksum_fake_lm_recurrent.tflite",
                       .variant = FakeLmVariant::kRecurrent},
        FakeLmTestCase{.name = "RingBufferLocalKvCache",
                       .model_file = "checksum_fake_lm_ring.tflite",
                       .variant = FakeLmVariant::kRing}),
    [](const ::testing::TestParamInfo<FakeLmTestCase>& info) {
      return info.param.name;
    });

}  // namespace
}  // namespace litert::lm
