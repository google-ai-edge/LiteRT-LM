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

#include "runtime/executor/nvidia/continuous_batching_backend.h"

#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT: Required for concurrent engine test.
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_factory.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/nvidia/slot_pool.h"
#include "runtime/executor/nvidia/slot_step_runner.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::AllOf;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Optional;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

constexpr char kTestdataDir[] =
    "litert_lm/runtime/testdata";

std::string TestdataPath(absl::string_view file_name) {
  return (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
          std::string(file_name))
      .string();
}

class FakeResources : public ModelResources {
 public:
  static absl::StatusOr<std::unique_ptr<FakeResources>> Create(
      const std::string& model_path,
      std::optional<proto::ExecutorMetadata> metadata = std::nullopt) {
    LITERT_ASSIGN_OR_RETURN(auto model, Model::CreateFromFile(model_path));
    return absl::WrapUnique(
        new FakeResources(std::move(model), std::move(metadata)));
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
    return absl::NotFoundError("Model not present.");
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("No tokenizer.");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("No LLM metadata.");
  }

  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    if (metadata_.has_value()) {
      return &*metadata_;
    }
    return absl::UnimplementedError("No executor metadata.");
  }

 private:
  FakeResources(Model model, std::optional<proto::ExecutorMetadata> metadata)
      : model_(std::move(model)), metadata_(std::move(metadata)) {}

  Model model_;
  std::optional<proto::ExecutorMetadata> metadata_;
};

class FailingRunner : public SlotStepRunner {
 public:
  FailingRunner(absl::Status bind_status, absl::Status prepare_status)
      : bind_status_(std::move(bind_status)),
        prepare_status_(std::move(prepare_status)) {}

  absl::Status BindSlot(int /*slot*/,
                        absl::AnyInvocable<absl::Status()> /*run_decode*/)
      override {
    return bind_status_;
  }
  absl::Status Prepare(int /*max_active*/) override { return prepare_status_; }
  absl::Status Step(absl::Span<const int> /*slots*/) override {
    return absl::OkStatus();
  }

 private:
  absl::Status bind_status_;
  absl::Status prepare_status_;
};

LlmExecutorSettings MakeCpuSettings(const std::string& model_path) {
  auto assets = ModelAssets::Create(model_path);
  ABSL_CHECK_OK(assets);
  auto settings = LlmExecutorSettings::CreateDefault(*assets, Backend::CPU);
  ABSL_CHECK_OK(settings);
  settings->SetCacheDir(":nocache");
  settings->SetMaxNumTokens(64);
  CpuConfig cpu_config;
  cpu_config.number_of_threads = 1;
  settings->SetBackendConfig(cpu_config);
  return *settings;
}

SlotPool::Options FakeLmPoolOptions() {
  SlotPool::Options opts;
  opts.wait_timeout = absl::Milliseconds(10);
  opts.open_resources_for_testing =
      [](const std::string& path) -> absl::StatusOr<std::unique_ptr<ModelResources>> {
    return FakeResources::Create(path);
  };
  return opts;
}

class ContinuousBatchingBackendTest : public ::testing::Test {
 protected:
  void TearDown() override { UnregisterContinuousBatchingBackendForTesting(); }
};

// =============================================================================
// Switch parsing & registration tests
// =============================================================================

TEST_F(ContinuousBatchingBackendTest, NotRegisteredWithoutSwitch) {
  // With LITERT_NVIDIA_EXECUTOR_SLOTS unset in the test environment, the
  // linked registration initializer must have registered nothing.
  EXPECT_FALSE(ExecutorBackendRegistry::Instance().IsRegistered(Backend::NPU));

  EXPECT_FALSE(MaybeRegisterContinuousBatchingBackendForTesting(
      /*slots_env_value=*/std::nullopt, Backend::NPU));
  EXPECT_FALSE(ExecutorBackendRegistry::Instance().IsRegistered(Backend::NPU));

  EXPECT_FALSE(MaybeRegisterContinuousBatchingBackendForTesting(
      /*slots_env_value=*/"", Backend::NPU));
  EXPECT_FALSE(ExecutorBackendRegistry::Instance().IsRegistered(Backend::NPU));

  EXPECT_FALSE(MaybeRegisterContinuousBatchingBackendForTesting(
      /*slots_env_value=*/"0", Backend::NPU));
  EXPECT_FALSE(ExecutorBackendRegistry::Instance().IsRegistered(Backend::NPU));

  const BackendTraits traits = ContinuousBatchingRouteTraits();
  EXPECT_FALSE(traits.use_external_sampler);
  EXPECT_EQ(traits.default_sampler_backend, Backend::CPU);
  EXPECT_THAT(traits.accepted_common_options, IsEmpty());
}

TEST_F(ContinuousBatchingBackendTest, ParsesValidAndInvalidSlotCounts) {
  EXPECT_THAT(ParseExecutorSlotsEnvValue(std::nullopt),
              IsOkAndHolds(Eq(std::nullopt)));
  EXPECT_THAT(ParseExecutorSlotsEnvValue(""), IsOkAndHolds(Eq(std::nullopt)));
  EXPECT_THAT(ParseExecutorSlotsEnvValue("0"), IsOkAndHolds(Eq(std::nullopt)));
  EXPECT_THAT(ParseExecutorSlotsEnvValue("1"), IsOkAndHolds(Optional(1)));
  EXPECT_THAT(ParseExecutorSlotsEnvValue("4"), IsOkAndHolds(Optional(4)));
  EXPECT_THAT(ParseExecutorSlotsEnvValue("8"), IsOkAndHolds(Optional(8)));

  for (absl::string_view bad : {"-1", "9", "abc", "1.5", " 2"}) {
    EXPECT_THAT(ParseExecutorSlotsEnvValue(bad),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")))
        << "value='" << bad << "'";
  }

  // An invalid env value registers a creator that fails creation with
  // InvalidArgument naming LITERT_NVIDIA_EXECUTOR_SLOTS.
  ASSERT_TRUE(MaybeRegisterContinuousBatchingBackendForTesting(
      "9", Backend::CPU, /*require_nvidia_dispatch_library=*/false));
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(auto resources, FakeResources::Create(model_path));
  EXPECT_THAT(ExecutorBackendRegistry::Instance().Create(
                  Backend::CPU, MakeCpuSettings(model_path), *resources),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
}

// =============================================================================
// Error rows from design §2.8 (one case per row)
// =============================================================================

TEST_F(ContinuousBatchingBackendTest, RejectsMtpAtCreationAndDecode) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(auto resources, FakeResources::Create(model_path));

  LlmExecutorSettings mtp_settings = MakeCpuSettings(model_path);
  mtp_settings.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOn});
  EXPECT_THAT(
      CreateContinuousBatchingExecutor(
          mtp_settings, *resources, /*max_slots=*/2,
          /*require_nvidia_dispatch_library=*/false, FakeLmPoolOptions()),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                     HasSubstr("MTP"))));

  // Adaptive MTP is also rejected at creation.
  mtp_settings.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kAdaptive});
  EXPECT_THAT(
      CreateContinuousBatchingExecutor(
          mtp_settings, *resources, /*max_slots=*/2,
          /*require_nvidia_dispatch_library=*/false, FakeLmPoolOptions()),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));

  // VerifyDraft / per-step MTP rejected on an active SlotExecutor.
  ASSERT_OK_AND_ASSIGN(
      auto exec,
      CreateContinuousBatchingExecutor(
          MakeCpuSettings(model_path), *resources, /*max_slots=*/2,
          /*require_nvidia_dispatch_library=*/false, FakeLmPoolOptions()));
  EXPECT_THAT(exec->VerifyDraft({1, 2}, ExecutorDecodeParams()),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
}

TEST_F(ContinuousBatchingBackendTest, RejectsVisionAndAudioInputs) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(auto resources, FakeResources::Create(model_path));
  ASSERT_OK_AND_ASSIGN(
      auto exec,
      CreateContinuousBatchingExecutor(
          MakeCpuSettings(model_path), *resources, /*max_slots=*/2,
          /*require_nvidia_dispatch_library=*/false, FakeLmPoolOptions()));

  ExecutorInputs vision_inputs(std::nullopt, ExecutorVisionData(),
                               std::nullopt);
  EXPECT_THAT(exec->Prefill(vision_inputs),
              StatusIs(absl::StatusCode::kUnimplemented,
                       AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                             HasSubstr("vision"))));

  ExecutorInputs audio_inputs(std::nullopt, std::nullopt, ExecutorAudioData());
  EXPECT_THAT(exec->Prefill(audio_inputs),
              StatusIs(absl::StatusCode::kUnimplemented,
                       AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                             HasSubstr("audio"))));

  EXPECT_THAT(exec->FillVisionEmbeddings(ExecutorVisionData(), 0),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
}

TEST_F(ContinuousBatchingBackendTest, RejectsLoraAtCreationAndRuntime) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(auto resources, FakeResources::Create(model_path));

  LlmExecutorSettings lora_settings = MakeCpuSettings(model_path);
  lora_settings.SetLoraRank(8);
  EXPECT_THAT(
      CreateContinuousBatchingExecutor(
          lora_settings, *resources, /*max_slots=*/2,
          /*require_nvidia_dispatch_library=*/false, FakeLmPoolOptions()),
      StatusIs(absl::StatusCode::kUnimplemented,
               AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                     HasSubstr("LoRA"))));
}

TEST_F(ContinuousBatchingBackendTest, RejectsInPlaceRecurrentState) {
  // 1. Rejected via ExecutorMetadata containing TYPE_LINEAR_ATTENTION.
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(
      auto metadata_resources,
      FakeResources::Create(model_path, FakeBaseExecutorMetadata()));
  EXPECT_THAT(
      CreateContinuousBatchingExecutor(
          MakeCpuSettings(model_path), *metadata_resources, /*max_slots=*/2,
          /*require_nvidia_dispatch_library=*/false, FakeLmPoolOptions()),
      StatusIs(absl::StatusCode::kUnimplemented,
               AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                     HasSubstr("TYPE_LINEAR_ATTENTION"))));

  // 2. Rejected via decode signature containing linear-attention state tensor
  //    even without ExecutorMetadata.
  const std::string recurrent_path =
      TestdataPath("checksum_fake_lm_recurrent.tflite");
  ASSERT_OK_AND_ASSIGN(auto recurrent_resources,
                       FakeResources::Create(recurrent_path));
  SlotPool::Options recurrent_opts = FakeLmPoolOptions();
  EXPECT_THAT(
      CreateContinuousBatchingExecutor(
          MakeCpuSettings(recurrent_path), *recurrent_resources,
          /*max_slots=*/2, /*require_nvidia_dispatch_library=*/false,
          std::move(recurrent_opts)),
      StatusIs(absl::StatusCode::kUnimplemented,
               AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                     HasSubstr("TYPE_LINEAR_ATTENTION"))));

  // 3. Rejected when dispatch BindSlot refuses the model as Unsupported.
  ASSERT_OK_AND_ASSIGN(auto plain_resources, FakeResources::Create(model_path));
  SlotPool::Options bind_refused_opts = FakeLmPoolOptions();
  bind_refused_opts.runner = std::make_unique<FailingRunner>(
      absl::UnimplementedError(
          "LITERT_NVIDIA_EXECUTOR_SLOTS: dispatch refused in-place state."),
      absl::OkStatus());
  EXPECT_THAT(
      CreateContinuousBatchingExecutor(
          MakeCpuSettings(model_path), *plain_resources, /*max_slots=*/2,
          /*require_nvidia_dispatch_library=*/false,
          std::move(bind_refused_opts)),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
}

TEST_F(ContinuousBatchingBackendTest, RejectsWindows) {
  EXPECT_THAT(
      ValidateContinuousBatchingRequest(ContinuousBatchingRequest{
          .slots_env_value = "4",
          .backend = Backend::NPU,
          .is_windows = true,
          .has_nvidia_dispatch_library = true,
      }),
      StatusIs(absl::StatusCode::kUnimplemented,
               AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                     HasSubstr("Windows"))));
}

TEST_F(ContinuousBatchingBackendTest,
       RejectsMultipleOutputCandidatesAndDecodeLogits) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(auto resources, FakeResources::Create(model_path));

  LlmExecutorSettings multi_cand_settings = MakeCpuSettings(model_path);
  AdvancedSettings adv;
  adv.num_output_candidates = 2;
  multi_cand_settings.SetAdvancedSettings(adv);
  EXPECT_THAT(
      CreateContinuousBatchingExecutor(
          multi_cand_settings, *resources, /*max_slots=*/2,
          /*require_nvidia_dispatch_library=*/false, FakeLmPoolOptions()),
      StatusIs(absl::StatusCode::kUnimplemented,
               AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                     HasSubstr("output candidate"))));

  ASSERT_OK_AND_ASSIGN(
      auto exec,
      CreateContinuousBatchingExecutor(
          MakeCpuSettings(model_path), *resources, /*max_slots=*/2,
          /*require_nvidia_dispatch_library=*/false, FakeLmPoolOptions()));
  auto buf = CopyToTensorBuffer<int>({1, 2}, {1, 2});
  ASSERT_TRUE(buf.HasValue());
  ExecutorInputs inputs(ExecutorTextData(std::move(*buf)), std::nullopt,
                        std::nullopt);
  EXPECT_THAT(exec->DecodeLogits(inputs),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
}

TEST_F(ContinuousBatchingBackendTest, RejectsMoreHandlesThanSlots) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(auto resources, FakeResources::Create(model_path));
  const LlmExecutorSettings settings = MakeCpuSettings(model_path);

  ASSERT_OK_AND_ASSIGN(
      auto h0, CreateContinuousBatchingExecutor(
                   settings, *resources, /*max_slots=*/2,
                   /*require_nvidia_dispatch_library=*/false,
                   FakeLmPoolOptions()));
  ASSERT_OK_AND_ASSIGN(
      auto h1, CreateContinuousBatchingExecutor(
                   settings, *resources, /*max_slots=*/2,
                   /*require_nvidia_dispatch_library=*/false,
                   FakeLmPoolOptions()));
  EXPECT_THAT(CreateContinuousBatchingExecutor(
                  settings, *resources, /*max_slots=*/2,
                  /*require_nvidia_dispatch_library=*/false,
                  FakeLmPoolOptions()),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
}

TEST_F(ContinuousBatchingBackendTest, RejectsDifferingSettings) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(auto resources, FakeResources::Create(model_path));
  const LlmExecutorSettings settings = MakeCpuSettings(model_path);

  ASSERT_OK_AND_ASSIGN(
      auto h0, CreateContinuousBatchingExecutor(
                   settings, *resources, /*max_slots=*/2,
                   /*require_nvidia_dispatch_library=*/false,
                   FakeLmPoolOptions()));

  LlmExecutorSettings different = settings;
  different.SetMaxNumTokens(32);
  EXPECT_THAT(CreateContinuousBatchingExecutor(
                  different, *resources, /*max_slots=*/2,
                  /*require_nvidia_dispatch_library=*/false,
                  FakeLmPoolOptions()),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
}

TEST_F(ContinuousBatchingBackendTest, RejectsModelNotGivenByPath) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(auto resources, FakeResources::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(model_path));
  ASSERT_OK_AND_ASSIGN(
      auto scoped_assets,
      ModelAssets::Create(std::make_shared<ScopedFile>(std::move(scoped_file))));
  ASSERT_OK_AND_ASSIGN(
      auto no_path_settings,
      LlmExecutorSettings::CreateDefault(scoped_assets, Backend::CPU));
  EXPECT_THAT(CreateContinuousBatchingExecutor(
                  no_path_settings, *resources, /*max_slots=*/2,
                  /*require_nvidia_dispatch_library=*/false,
                  FakeLmPoolOptions()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
}

TEST_F(ContinuousBatchingBackendTest, RejectsMissingNvidiaDispatchLibrary) {
  EXPECT_THAT(
      ValidateContinuousBatchingRequest(ContinuousBatchingRequest{
          .slots_env_value = "4",
          .backend = Backend::NPU,
          .is_windows = false,
          .has_nvidia_dispatch_library = false,
      }),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                     HasSubstr("dispatch"))));

  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(auto resources, FakeResources::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto assets, ModelAssets::Create(model_path));
  ASSERT_OK_AND_ASSIGN(
      auto npu_settings,
      LlmExecutorSettings::CreateDefault(assets, Backend::NPU));
  npu_settings.SetLitertDispatchLibDir("/nonexistent_nvidia_dispatch_dir");
  EXPECT_THAT(CreateContinuousBatchingExecutor(
                  npu_settings, *resources, /*max_slots=*/4,
                  /*require_nvidia_dispatch_library=*/true),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                             HasSubstr("dispatch"))));
}

TEST_F(ContinuousBatchingBackendTest, RejectsMissingBatchedEngineArtifact) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(auto resources, FakeResources::Create(model_path));
  SlotPool::Options opts = FakeLmPoolOptions();
  opts.runner = std::make_unique<FailingRunner>(
      absl::OkStatus(), absl::NotFoundError("missing .slots4 engine"));
  EXPECT_THAT(
      CreateContinuousBatchingExecutor(
          MakeCpuSettings(model_path), *resources, /*max_slots=*/4,
          /*require_nvidia_dispatch_library=*/false, std::move(opts)),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS"),
                     HasSubstr("LITERT_NVIDIA_DISPATCH_SLOTS"))));
}

// =============================================================================
// Full EngineFactory end-to-end pool sharing test
// =============================================================================

TEST_F(ContinuousBatchingBackendTest, EnginesShareOnePool) {
  const std::string task_path = TestdataPath("test_lm_new_metadata.task");
  auto make_engine_settings = [&]() -> EngineSettings {
    auto assets = ModelAssets::Create(task_path);
    ABSL_CHECK_OK(assets);
    auto settings = EngineSettings::CreateDefault(*assets, Backend::CPU);
    ABSL_CHECK_OK(settings);
    settings->GetMutableMainExecutorSettings().SetMaxNumTokens(16);
    settings->GetMutableMainExecutorSettings().SetCacheDir(":nocache");
    CpuConfig cpu_config;
    cpu_config.number_of_threads = 1;
    settings->GetMutableMainExecutorSettings().SetBackendConfig(cpu_config);
    return *settings;
  };

  auto run_prompt = [](Engine& engine,
                       absl::string_view prompt) -> absl::StatusOr<std::string> {
    auto session = engine.CreateSession(SessionConfig::CreateDefault());
    if (!session.ok()) return session.status();
    std::vector<InputData> inputs;
    inputs.emplace_back(InputText(std::string(prompt)));
    absl::Status prefill_status = (*session)->RunPrefill(inputs);
    if (!prefill_status.ok()) return prefill_status;
    auto responses = (*session)->RunDecode();
    if (!responses.ok()) return responses.status();
    if (responses->GetTexts().empty()) {
      return absl::InternalError("Empty decode response.");
    }
    return responses->GetTexts()[0];
  };

  // 1. Reference outputs from stock Engine running each prompt alone.
  const std::string prompt_a = "Hello world!";
  const std::string prompt_b = "Good morning!";
  std::string expected_a;
  std::string expected_b;
  {
    ASSERT_OK_AND_ASSIGN(auto stock_a,
                         EngineFactory::CreateDefault(make_engine_settings()));
    ASSERT_OK_AND_ASSIGN(expected_a, run_prompt(*stock_a, prompt_a));
    EXPECT_FALSE(expected_a.empty());

    ASSERT_OK_AND_ASSIGN(auto stock_b,
                         EngineFactory::CreateDefault(make_engine_settings()));
    ASSERT_OK_AND_ASSIGN(expected_b, run_prompt(*stock_b, prompt_b));
    EXPECT_FALSE(expected_b.empty());
  }

  // 2. Register continuous batching on Backend::CPU (2 slots) and create two
  //    independent Engines via EngineFactory::CreateDefault.
  ASSERT_TRUE(MaybeRegisterContinuousBatchingBackendForTesting(
      "2", Backend::CPU, /*require_nvidia_dispatch_library=*/false,
      []() {
        SlotPool::Options opts;
        opts.wait_timeout = absl::Milliseconds(20);
        return opts;
      }));
  absl::Cleanup unregister = [] {
    UnregisterContinuousBatchingBackendForTesting();
  };

  const int64_t pools_before = SlotPool::TotalPoolsCreatedForTesting();
  {
    ASSERT_OK_AND_ASSIGN(auto engine_a,
                         EngineFactory::CreateDefault(make_engine_settings()));
    ASSERT_OK_AND_ASSIGN(auto engine_b,
                         EngineFactory::CreateDefault(make_engine_settings()));
    // Both engines must share one loaded SlotPool.
    EXPECT_EQ(SlotPool::TotalPoolsCreatedForTesting(), pools_before + 1);

    // Creating a third engine exceeds the 2-slot pool capacity.
    EXPECT_THAT(EngineFactory::CreateDefault(make_engine_settings()),
                StatusIs(absl::StatusCode::kResourceExhausted,
                         HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));

    // Run both engines in parallel and verify outputs match single-engine runs.
    absl::StatusOr<std::string> actual_a;
    absl::StatusOr<std::string> actual_b;
    std::thread ta([&] { actual_a = run_prompt(*engine_a, prompt_a); });
    std::thread tb([&] { actual_b = run_prompt(*engine_b, prompt_b); });
    ta.join();
    tb.join();

    ASSERT_OK(actual_a);
    ASSERT_OK(actual_b);
    EXPECT_EQ(*actual_a, expected_a);
    EXPECT_EQ(*actual_b, expected_b);
  }
}

}  // namespace
}  // namespace litert::lm::nvidia
