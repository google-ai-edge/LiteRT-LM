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

#include "runtime/executor/nvidia/speculative_backend.h"

#include <cstddef>
#include <cstdlib>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor_factory.h"
#include "runtime/executor/nvidia/parallel_mtp/testing/fake_model_test_utils.h"
#include "runtime/executor/nvidia/scripted_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter_executor.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/proto/token.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "support/tokenizer/tokenizer.h"

namespace litert::lm::nvidia {
namespace {

using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Return;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;
using ::testing::status::StatusIs;

constexpr char kTestdataDir[] =
    "litert_lm/runtime/testdata";

constexpr int kVocabSize = 32;
constexpr int kContextSize = 64;

std::string TestdataPath(absl::string_view file_name) {
  return (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
          std::string(file_name))
      .string();
}

// Returns the token that the checksum fake LM predicts after `context`.
int FakeLmNextToken(absl::Span<const int> context) {
  const int sum = std::accumulate(context.begin(), context.end(), 0);
  return (sum + static_cast<int>(context.size()) - 1) % kVocabSize;
}

// Serves the checksum fake LM as the prefill/decode model of a bundle, which
// says it has a drafter model if `has_drafter`. Nothing here loads the
// drafter model: the kinds of the tests do not look at it.
class FakeLmModelResources : public ModelResources {
 public:
  static std::unique_ptr<FakeLmModelResources> Create(bool has_drafter) {
    auto model = Model::CreateFromFile(TestdataPath("checksum_fake_lm.tflite"));
    EXPECT_TRUE(model.HasValue());
    return absl::WrapUnique(
        new FakeLmModelResources(std::move(*model), has_drafter));
  }

  using ModelResources::HasTFLiteModel;
  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType model_type) override {
    return model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE ||
           (model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER &&
            has_drafter_);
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
    return absl::UnimplementedError("The fake LM has no executor metadata.");
  }

 private:
  FakeLmModelResources(Model model, bool has_drafter)
      : model_(std::move(model)), has_drafter_(has_drafter) {}

  Model model_;
  const bool has_drafter_;
};

class MockTokenizer : public Tokenizer {
 public:
  MOCK_METHOD(absl::StatusOr<std::string>, TokenIdsToText,
              (absl::Span<const int> token_ids, bool skip_special_tokens),
              (override));
  MOCK_METHOD(absl::StatusOr<std::vector<int>>, TextToTokenIds,
              (absl::string_view text), (const, override));
  MOCK_METHOD(absl::StatusOr<int>, TokenToId, (absl::string_view token),
              (override));
  MOCK_METHOD(support::TokenizerType, GetTokenizerType, (), (const, override));
  MOCK_METHOD(std::vector<std::string>, GetTokens, (), (const, override));
  MOCK_METHOD(int, GetVocabSize, (), (const, override));
};

// A drafter kind that matches every model, or none, and creates no drafter.
SpeculativeDrafterKind KindThatMatches(bool matches,
                                       std::string name = "test") {
  return SpeculativeDrafterKind{
      .name = std::move(name),
      .matches = [matches](ModelResources&) { return matches; },
      .prepare_base_settings = nullptr,
      .create = nullptr,
  };
}

// A request that the backend is used for, given a matching model.
SpeculativeBackendRequest NvidiaRequest() {
  return SpeculativeBackendRequest{.backend = Backend::NPU,
                                   .mode = SpeculativeDecodingMode::kOn,
                                   .has_nvidia_dispatch_library = true};
}

// Sets the variable of the fast embeddings, or removes it for null.
void SetFastEmbeddingsVariable(const char* value) {
  constexpr char kName[] = "LITERT_NVIDIA_FAST_EMBEDDINGS";
#if defined(_WIN32)
  ABSL_CHECK_EQ(_putenv_s(kName, value == nullptr ? "" : value), 0);
#else
  if (value == nullptr) {
    ABSL_CHECK_EQ(unsetenv(kName), 0);
  } else {
    ABSL_CHECK_EQ(setenv(kName, value, /*overwrite=*/1), 0);
  }
#endif
}

class SpeculativeBackendTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // The fast embeddings are on unless their variable is 0, and a run on the
    // route without a drafter then gets the prefill host executor. With them
    // off, these tests see which runs the drafters take.
    SetFastEmbeddingsVariable("0");
    ASSERT_FALSE(Registry().IsRegistered(Backend::NPU));
    ASSERT_FALSE(Registry().IsRegistered(Backend::CPU));
  }

  void TearDown() override {
    // Removes the registration that a test left.
    UpdateSpeculativeBackendRegistration(SpeculativeBackendRequest(),
                                         /*resources=*/nullptr, /*kinds=*/{});
    EXPECT_FALSE(Registry().IsRegistered(Backend::NPU));
    EXPECT_FALSE(Registry().IsRegistered(Backend::CPU));
    SetFastEmbeddingsVariable(nullptr);
  }

  static ExecutorBackendRegistry& Registry() {
    return ExecutorBackendRegistry::Instance();
  }

  std::unique_ptr<FakeLmModelResources> with_drafter_ =
      FakeLmModelResources::Create(/*has_drafter=*/true);
  std::unique_ptr<FakeLmModelResources> without_drafter_ =
      FakeLmModelResources::Create(/*has_drafter=*/false);
};

// Which runs the backend is for.

TEST_F(SpeculativeBackendTest, IsForAMatchingDrafterOnTheNvidiaRoute) {
  const std::vector<SpeculativeDrafterKind> kinds = {
      KindThatMatches(false, "first"), KindThatMatches(true, "second"),
      KindThatMatches(true, "third")};

  // The first kind that matches.
  EXPECT_EQ(ShouldUseSpeculativeBackend(NvidiaRequest(), *with_drafter_, kinds),
            &kinds[1]);

  SpeculativeBackendRequest adaptive = NvidiaRequest();
  adaptive.mode = SpeculativeDecodingMode::kAdaptive;
  EXPECT_EQ(ShouldUseSpeculativeBackend(adaptive, *with_drafter_, kinds),
            &kinds[1]);
  // The deprecated switch counts when no mode is set.
  SpeculativeBackendRequest deprecated = NvidiaRequest();
  deprecated.mode.reset();
  deprecated.deprecated_enable = true;
  EXPECT_EQ(ShouldUseSpeculativeBackend(deprecated, *with_drafter_, kinds),
            &kinds[1]);
}

TEST_F(SpeculativeBackendTest, IsNotForOtherRuns) {
  const std::vector<SpeculativeDrafterKind> kinds = {KindThatMatches(true)};
  const auto use = [&](const SpeculativeBackendRequest& request) {
    return ShouldUseSpeculativeBackend(request, *with_drafter_, kinds);
  };
  ASSERT_NE(use(NvidiaRequest()), nullptr);

  // Speculative decoding is off, or not asked for.
  SpeculativeBackendRequest request = NvidiaRequest();
  request.mode = SpeculativeDecodingMode::kOff;
  EXPECT_EQ(use(request), nullptr);
  request.deprecated_enable = true;
  EXPECT_EQ(use(request), nullptr) << "A mode overrides the deprecated switch.";
  request = NvidiaRequest();
  request.mode.reset();
  EXPECT_EQ(use(request), nullptr);

  // Another backend, or the NPU route of another vendor.
  for (const Backend backend : {Backend::CPU, Backend::GPU}) {
    request = NvidiaRequest();
    request.backend = backend;
    EXPECT_EQ(use(request), nullptr);
  }
  request = NvidiaRequest();
  request.has_nvidia_dispatch_library = false;
  EXPECT_EQ(use(request), nullptr);

  // A model without a drafter, or with a drafter of no known kind.
  EXPECT_EQ(
      ShouldUseSpeculativeBackend(NvidiaRequest(), *without_drafter_, kinds),
      nullptr);
  EXPECT_EQ(ShouldUseSpeculativeBackend(NvidiaRequest(), *with_drafter_,
                                        {KindThatMatches(false)}),
            nullptr);
  EXPECT_EQ(ShouldUseSpeculativeBackend(NvidiaRequest(), *with_drafter_, {}),
            nullptr);
}

TEST_F(SpeculativeBackendTest, TakesTheCpuForTheNvidiaRouteInTests) {
  const std::vector<SpeculativeDrafterKind> kinds = {KindThatMatches(true)};
  SpeculativeBackendRequest request{.backend = Backend::CPU,
                                    .mode = SpeculativeDecodingMode::kOn,
                                    .test_on_cpu = true};
  EXPECT_EQ(ShouldUseSpeculativeBackend(request, *with_drafter_, kinds),
            &kinds[0]);

  // Only the CPU, and still only for a matching drafter.
  request.backend = Backend::GPU;
  EXPECT_EQ(ShouldUseSpeculativeBackend(request, *with_drafter_, kinds),
            nullptr);
  request.backend = Backend::CPU;
  EXPECT_EQ(ShouldUseSpeculativeBackend(request, *without_drafter_, kinds),
            nullptr);
  request.mode = SpeculativeDecodingMode::kOff;
  EXPECT_EQ(ShouldUseSpeculativeBackend(request, *with_drafter_, kinds),
            nullptr);
}

// What gets registered, and what does not.

TEST_F(SpeculativeBackendTest, RegistersTheExecutorWithTheTraitsOfTheRoute) {
  EXPECT_TRUE(UpdateSpeculativeBackendRegistration(
      NvidiaRequest(), with_drafter_.get(), {KindThatMatches(true)}));

  ASSERT_TRUE(Registry().IsRegistered(Backend::NPU));
  EXPECT_FALSE(Registry().IsRegistered(Backend::CPU));
  const std::optional<BackendTraits> traits =
      Registry().GetTraits(Backend::NPU);
  ASSERT_TRUE(traits.has_value());
  EXPECT_FALSE(traits->use_external_sampler);
  EXPECT_EQ(traits->default_sampler_backend, Backend::CPU);
  EXPECT_THAT(traits->accepted_common_options, IsEmpty());
}

TEST_F(SpeculativeBackendTest, ALaterRunOfAnotherModelRemovesTheRegistration) {
  ASSERT_TRUE(UpdateSpeculativeBackendRegistration(
      NvidiaRequest(), with_drafter_.get(), {KindThatMatches(true)}));

  EXPECT_FALSE(UpdateSpeculativeBackendRegistration(
      NvidiaRequest(), without_drafter_.get(), {KindThatMatches(true)}));

  EXPECT_FALSE(Registry().IsRegistered(Backend::NPU));
}

TEST_F(SpeculativeBackendTest, LeavesTheRegistryAloneForOtherRuns) {
  SpeculativeBackendRequest off = NvidiaRequest();
  off.mode = SpeculativeDecodingMode::kOff;
  SpeculativeBackendRequest on_gpu = NvidiaRequest();
  on_gpu.backend = Backend::GPU;
  SpeculativeBackendRequest other_vendor = NvidiaRequest();
  other_vendor.has_nvidia_dispatch_library = false;

  EXPECT_FALSE(UpdateSpeculativeBackendRegistration(off, with_drafter_.get(),
                                                    {KindThatMatches(true)}));
  EXPECT_FALSE(UpdateSpeculativeBackendRegistration(on_gpu, with_drafter_.get(),
                                                    {KindThatMatches(true)}));
  EXPECT_FALSE(UpdateSpeculativeBackendRegistration(
      other_vendor, with_drafter_.get(), {KindThatMatches(true)}));
  EXPECT_FALSE(UpdateSpeculativeBackendRegistration(
      NvidiaRequest(), without_drafter_.get(), {KindThatMatches(true)}));
  EXPECT_FALSE(UpdateSpeculativeBackendRegistration(
      NvidiaRequest(), with_drafter_.get(), {KindThatMatches(false)}));
  EXPECT_FALSE(UpdateSpeculativeBackendRegistration(
      NvidiaRequest(), /*resources=*/nullptr, {KindThatMatches(true)}));

  EXPECT_FALSE(Registry().IsRegistered(Backend::NPU));
  EXPECT_FALSE(Registry().IsRegistered(Backend::GPU));
  EXPECT_FALSE(Registry().IsRegistered(Backend::CPU));
}

TEST_F(SpeculativeBackendTest, LeavesTheExecutorOfSomeoneElseRegistered) {
  ASSERT_OK(Registry().TryRegister(
      Backend::NPU,
      [](const LlmExecutorSettings&,
         ModelResources&) -> absl::StatusOr<std::unique_ptr<LlmExecutor>> {
        return absl::AbortedError("The executor of someone else.");
      }));

  EXPECT_FALSE(UpdateSpeculativeBackendRegistration(
      NvidiaRequest(), with_drafter_.get(), {KindThatMatches(true)}));
  // Nor does a later call take it for its own and remove it.
  EXPECT_FALSE(UpdateSpeculativeBackendRegistration(SpeculativeBackendRequest(),
                                                    with_drafter_.get(), {}));

  ASSERT_OK_AND_ASSIGN(const ModelAssets model_assets,
                       ModelAssets::Create("model_path"));
  ASSERT_OK_AND_ASSIGN(
      const LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::NPU));
  EXPECT_THAT(Registry().Create(Backend::NPU, settings, *with_drafter_),
              StatusIs(absl::StatusCode::kAborted));
  ASSERT_OK(Registry().Unregister(Backend::NPU));
}

// The command line's entry point, which opens the model file itself.

TEST_F(SpeculativeBackendTest, IncludesTheBuiltinMtpDrafterKinds) {
  const std::vector<SpeculativeDrafterKind> kinds =
      BuiltinSpeculativeDrafterKinds();
  ASSERT_THAT(kinds, SizeIs(2));
  EXPECT_EQ(kinds[0].name, "stateful_mtp");
  EXPECT_EQ(kinds[1].name, "parallel_mtp");
  for (const SpeculativeDrafterKind& kind : kinds) {
    EXPECT_NE(kind.matches, nullptr);
    EXPECT_NE(kind.prepare_base_settings, nullptr);
    EXPECT_NE(kind.create, nullptr);
  }

  MaybeRegisterSpeculativeBackend("npu", TestdataPath("test_lm.litertlm"),
                                  ::testing::TempDir(),
                                  SpeculativeDecodingMode::kOn,
                                  /*deprecated_enable=*/false);

  EXPECT_FALSE(Registry().IsRegistered(Backend::NPU));
}

TEST_F(SpeculativeBackendTest,
       LeavesSequentialAndPlainModelsToTheStockExecutorWithBuiltinKinds) {
  ASSERT_OK_AND_ASSIGN(
      auto sequential_resources,
      FakeStatefulModelResources::Create(FakeStatefulModelBundle{
          .drafter_file = "fake_drafter_sequential_stub.tflite"}));
  ASSERT_OK_AND_ASSIGN(
      auto plain_resources,
      FakeStatefulModelResources::Create(
          FakeStatefulModelBundle{.drafter_file = std::nullopt}));
  ASSERT_OK_AND_ASSIGN(
      auto stateful_resources,
      FakeStatefulModelResources::Create(FakeStatefulModelBundle{
          .drafter_file = "fake_drafter_exact.tflite"}));

  const SpeculativeBackendRequest cpu_request{
      .backend = Backend::CPU,
      .mode = SpeculativeDecodingMode::kOn,
      .test_on_cpu = true,
  };
  const std::vector<SpeculativeDrafterKind> builtin =
      BuiltinSpeculativeDrafterKinds();

  ASSERT_FALSE(Registry().IsRegistered(Backend::NPU));
  ASSERT_FALSE(Registry().IsRegistered(Backend::CPU));

  // A sequential drafter (which the stock path accepts) and a model without a
  // drafter are left alone; the registry stays untouched.
  for (ModelResources* resources :
       {static_cast<ModelResources*>(sequential_resources.get()),
        static_cast<ModelResources*>(plain_resources.get())}) {
    EXPECT_EQ(ShouldUseSpeculativeBackend(NvidiaRequest(), *resources, builtin),
              nullptr);
    EXPECT_EQ(ShouldUseSpeculativeBackend(cpu_request, *resources, builtin),
              nullptr);
    EXPECT_FALSE(UpdateSpeculativeBackendRegistration(
        NvidiaRequest(), resources, BuiltinSpeculativeDrafterKinds()));
    EXPECT_FALSE(Registry().IsRegistered(Backend::NPU));
    EXPECT_FALSE(UpdateSpeculativeBackendRegistration(
        cpu_request, resources, BuiltinSpeculativeDrafterKinds()));
    EXPECT_FALSE(Registry().IsRegistered(Backend::CPU));
  }

  MaybeRegisterSpeculativeBackendWithKinds(
      "cpu", TestdataPath("test_lm.litertlm"), /*dispatch_lib_dir=*/"",
      SpeculativeDecodingMode::kOn, /*deprecated_enable=*/false,
      BuiltinSpeculativeDrafterKinds(), /*test_on_cpu=*/true);
  EXPECT_FALSE(Registry().IsRegistered(Backend::CPU));

  // Contrast: a stateful MTP drafter registers, and a later sequential drafter
  // clears that registration.
  const SpeculativeDrafterKind* matched = ShouldUseSpeculativeBackend(
      NvidiaRequest(), *stateful_resources, builtin);
  ASSERT_NE(matched, nullptr);
  EXPECT_EQ(matched->name, "stateful_mtp");
  EXPECT_TRUE(UpdateSpeculativeBackendRegistration(
      NvidiaRequest(), stateful_resources.get(),
      BuiltinSpeculativeDrafterKinds()));
  EXPECT_TRUE(Registry().IsRegistered(Backend::NPU));

  EXPECT_FALSE(UpdateSpeculativeBackendRegistration(
      NvidiaRequest(), sequential_resources.get(),
      BuiltinSpeculativeDrafterKinds()));
  EXPECT_FALSE(Registry().IsRegistered(Backend::NPU));
}

TEST_F(SpeculativeBackendTest,
       RegistersForParallelMtpDraftersWithBuiltinKinds) {
  const SpeculativeBackendRequest cpu_request{
      .backend = Backend::CPU,
      .mode = SpeculativeDecodingMode::kOn,
      .test_on_cpu = true,
  };
  const std::vector<SpeculativeDrafterKind> builtin =
      BuiltinSpeculativeDrafterKinds();
  struct Case {
    FakeParallelFamily family;
    std::optional<std::string> drafter_file;
    // The name of the kind that runs the model; empty for the stock executor.
    std::string kind;
  };
  const std::vector<Case> cases = {
      {kFakeParallelFamilyL, "fake_parallel_drafter_markov.tflite",
       "parallel_mtp"},
      {kFakeParallelFamilyL, "fake_parallel_drafter_markov_partial.tflite",
       "parallel_mtp"},
      {kFakeParallelFamilyG, "fake_parallel_drafter_plain.tflite",
       "parallel_mtp"},
      // A sequential drafter under the parallel drafter's signature key, a
      // sequential drafter, and no drafter: the stock executor's.
      {kFakeParallelFamilyL, "fake_sequential_named_mtp_drafter.tflite", ""},
      {kFakeParallelFamilyL,
       FakeModelPath("fake_drafter_sequential_stub.tflite"), ""},
      {kFakeParallelFamilyL, std::nullopt, ""},
      // A stateful drafter stays with its own kind.
      {kFakeParallelFamilyL, FakeModelPath("fake_drafter_exact.tflite"),
       "stateful_mtp"},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.drafter_file.value_or("no drafter"));
    ASSERT_OK_AND_ASSIGN(
        auto resources,
        FakeParallelModelResources::Create(FakeParallelModelBundleForFamily(
            test_case.family, test_case.drafter_file)));
    for (const SpeculativeBackendRequest& request :
         {NvidiaRequest(), cpu_request}) {
      const SpeculativeDrafterKind* kind =
          ShouldUseSpeculativeBackend(request, *resources, builtin);
      EXPECT_EQ(kind != nullptr ? kind->name : "", test_case.kind);
      EXPECT_EQ(UpdateSpeculativeBackendRegistration(
                    request, resources.get(), BuiltinSpeculativeDrafterKinds()),
                !test_case.kind.empty());
      EXPECT_EQ(Registry().IsRegistered(request.backend),
                !test_case.kind.empty());
    }
  }
}

TEST_F(SpeculativeBackendTest, LeavesAModelWithoutDrafterToTheStockExecutor) {
  // A bundle that opens, and has no drafter model.
  MaybeRegisterSpeculativeBackendWithKinds(
      "cpu", TestdataPath("test_lm.litertlm"), /*dispatch_lib_dir=*/"",
      SpeculativeDecodingMode::kOn, /*deprecated_enable=*/false,
      {KindThatMatches(true)}, /*test_on_cpu=*/true);

  EXPECT_FALSE(Registry().IsRegistered(Backend::CPU));
}

TEST_F(SpeculativeBackendTest, LeavesWhatItCannotInspectToTheStockExecutor) {
  const std::vector<SpeculativeDrafterKind> kinds = {KindThatMatches(true)};
  // A model file that does not exist, a file that is no bundle, a backend
  // name that nobody knows, the CPU outside tests, and an NPU route without
  // NVIDIA's dispatch library.
  MaybeRegisterSpeculativeBackendWithKinds(
      "cpu", TestdataPath("no_such_model.litertlm"), "",
      SpeculativeDecodingMode::kOn, false, kinds, /*test_on_cpu=*/true);
  MaybeRegisterSpeculativeBackendWithKinds(
      "cpu", TestdataPath("checksum_fake_lm.tflite"), "",
      SpeculativeDecodingMode::kOn, false, kinds, /*test_on_cpu=*/true);
  MaybeRegisterSpeculativeBackendWithKinds(
      "no_such_backend", TestdataPath("test_lm.litertlm"), "",
      SpeculativeDecodingMode::kOn, false, kinds, /*test_on_cpu=*/true);
  MaybeRegisterSpeculativeBackendWithKinds(
      "cpu", TestdataPath("test_lm.litertlm"), "", SpeculativeDecodingMode::kOn,
      false, kinds, /*test_on_cpu=*/false);
  MaybeRegisterSpeculativeBackendWithKinds(
      "npu", TestdataPath("test_lm.litertlm"), ::testing::TempDir(),
      SpeculativeDecodingMode::kOn, false, kinds, /*test_on_cpu=*/false);

  EXPECT_FALSE(Registry().IsRegistered(Backend::CPU));
  EXPECT_FALSE(Registry().IsRegistered(Backend::NPU));
}

// The engine and its sessions are configured the same with the registration
// as without it.

// The engine settings and the session configuration of a default engine on
// `backend`, as text.
std::string DefaultEngineAndSessionSettings(Backend backend) {
  auto model_assets = ModelAssets::Create("model_path");
  ABSL_CHECK_OK(model_assets);
  auto engine_settings = EngineSettings::CreateDefault(*model_assets, backend);
  ABSL_CHECK_OK(engine_settings);
  MockTokenizer tokenizer;
  EXPECT_CALL(tokenizer, TokenIdsToText).WillRepeatedly(Return("fake_text"));
  EXPECT_CALL(tokenizer, TokenToId).WillRepeatedly(Return(1));
  EXPECT_CALL(tokenizer, TextToTokenIds)
      .WillRepeatedly(Return(std::vector<int>{1}));
  // Metadata with what a session needs and without sampler parameters, so
  // that the engine picks the defaults of the backend.
  proto::LlmMetadata metadata;
  metadata.mutable_start_token()->mutable_token_ids()->add_ids(2);
  metadata.mutable_stop_tokens()->Add()->set_token_str("<eos>");
  EXPECT_OK(engine_settings->MaybeUpdateAndValidate(&tokenizer, &metadata));
  SessionConfig session_config = SessionConfig::CreateDefault();
  EXPECT_OK(session_config.MaybeUpdateAndValidate(*engine_settings));
  std::ostringstream text;
  text << *engine_settings << "\n--- session ---\n"
       << session_config << "\nsampler backend: "
       << static_cast<int>(session_config.GetSamplerBackend())
       << "\nexternal sampler: " << session_config.UseExternalSampler();
  return text.str();
}

TEST_F(SpeculativeBackendTest, TheRegistrationChangesNoSettings) {
  for (const Backend backend : {Backend::NPU, Backend::CPU}) {
    SCOPED_TRACE(::testing::Message()
                 << "Backend: " << static_cast<int>(backend));
    UpdateSpeculativeBackendRegistration(SpeculativeBackendRequest(),
                                         /*resources=*/nullptr, /*kinds=*/{});
    ASSERT_FALSE(Registry().IsRegistered(backend));
    const std::string without_registration =
        DefaultEngineAndSessionSettings(backend);
    ASSERT_THAT(without_registration, Not(IsEmpty()));

    SpeculativeBackendRequest request = NvidiaRequest();
    request.backend = backend;
    request.test_on_cpu = backend == Backend::CPU;
    ASSERT_TRUE(UpdateSpeculativeBackendRegistration(
        request, with_drafter_.get(), {KindThatMatches(true)}));
    ASSERT_TRUE(Registry().IsRegistered(backend));

    EXPECT_EQ(DefaultEngineAndSessionSettings(backend), without_registration);
  }
}

// The executor that the registration creates.

class SpeculativeBackendExecutorTest : public SpeculativeBackendTest {
 protected:
  LlmExecutorSettings Settings() {
    auto model_assets =
        ModelAssets::Create(TestdataPath("checksum_fake_lm.tflite"));
    ABSL_CHECK_OK(model_assets);
    auto settings =
        LlmExecutorSettings::CreateDefault(*model_assets, Backend::CPU);
    ABSL_CHECK_OK(settings);
    settings->SetCacheDir(":nocache");
    settings->SetMaxNumTokens(kContextSize);
    CpuConfig cpu_config;
    cpu_config.number_of_threads = 1;
    settings->SetBackendConfig(cpu_config);
    settings->SetSpeculativeDecodingConfig(
        SpeculativeDecodingConfig{.mode = SpeculativeDecodingMode::kOn});
    return *settings;
  }

  // A kind of scripted drafters that draft the fake LM's tokens.
  SpeculativeDrafterKind FakeLmDrafterKind() {
    return ScriptedDrafterKind(
        [this](int position, int token_id, int num_drafts) {
          std::vector<int> context(context_.begin(),
                                   context_.begin() + position);
          context.push_back(token_id);
          std::vector<int> drafts;
          for (int i = 0; i < num_drafts; ++i) {
            drafts.push_back(FakeLmNextToken(context));
            context.push_back(drafts.back());
          }
          return drafts;
        },
        &log_);
  }

  // Prefills {3, 1, 4} and decodes once, expecting a priming decode and a
  // round whose drafts are all accepted.
  void PrefillAndDecodeARound(LlmExecutor& executor) {
    RuntimeConfig runtime_config;
    runtime_config.sampler_params = GreedySamplerParams();
    ASSERT_OK_AND_ASSIGN(
        auto context, executor.CreateNewContext(std::nullopt, runtime_config));
    ASSERT_OK(executor.RestoreContext(std::move(context)));
    context_ = {3, 1, 4};
    LITERT_ASSERT_OK_AND_ASSIGN(auto tokens_buffer,
                                CopyToTensorBuffer<int>(context_, {1, 3}));
    ExecutorInputs inputs;
    inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
    ASSERT_OK(executor.Prefill(inputs));

    ASSERT_OK_AND_ASSIGN(auto tokens, executor.Decode());

    ASSERT_THAT(tokens, SizeIs(1));
    ASSERT_THAT(log_.drafts, SizeIs(1));
    EXPECT_GT(tokens[0].size(), 2);
    for (int token : tokens[0]) {
      EXPECT_EQ(token, FakeLmNextToken(context_));
      context_.push_back(token);
    }
  }

  // Outlives the executors, whose drafters log into it.
  ScriptedDrafter::Log log_;
  std::vector<int> context_;
};

TEST_F(SpeculativeBackendExecutorTest, CreatesAnExecutorThatSpeculates) {
  const std::vector<SpeculativeDrafterKind> kinds = {KindThatMatches(false),
                                                     FakeLmDrafterKind()};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      CreateSpeculativeDrafterExecutor(Settings(), *with_drafter_, kinds));

  ASSERT_NE(dynamic_cast<SpeculativeDrafterExecutor*>(executor.get()), nullptr);
  // In a LiteRT environment of its own.
  EXPECT_NE(executor->GetEnvironment(), nullptr);
  ASSERT_OK_AND_ASSIGN(const LlmExecutorSettings settings,
                       executor->GetExecutorSettings());
  EXPECT_EQ(settings.GetEffectiveSpeculativeDecodingMode(),
            SpeculativeDecodingMode::kOn);
  ASSERT_NO_FATAL_FAILURE(PrefillAndDecodeARound(*executor));
}

TEST_F(SpeculativeBackendExecutorTest, TheRegisteredExecutorSpeculates) {
  ASSERT_TRUE(UpdateSpeculativeBackendRegistration(
      SpeculativeBackendRequest{.backend = Backend::CPU,
                                .mode = SpeculativeDecodingMode::kOn,
                                .test_on_cpu = true},
      with_drafter_.get(), {FakeLmDrafterKind()}));

  // As the engine creates the executor of a registered backend.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      Registry().Create(Backend::CPU, Settings(), *with_drafter_));

  ASSERT_NE(dynamic_cast<SpeculativeDrafterExecutor*>(executor.get()), nullptr);
  ASSERT_NO_FATAL_FAILURE(PrefillAndDecodeARound(*executor));
}

TEST_F(SpeculativeBackendExecutorTest, LetsTheKindPrepareTheBaseSettings) {
  SpeculativeDrafterKind kind = FakeLmDrafterKind();
  std::optional<SpeculativeDecodingMode> mode_of_base_settings;
  kind.prepare_base_settings = [&](ModelResources&,
                                   LlmExecutorSettings& base_settings) {
    mode_of_base_settings = base_settings.GetEffectiveSpeculativeDecodingMode();
    base_settings.SetMaxNumTokens(kContextSize / 2);
    return absl::OkStatus();
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      CreateSpeculativeDrafterExecutor(Settings(), *with_drafter_, {kind}));

  // The kind gets the settings of the stock executor, and its changes hold.
  EXPECT_EQ(mode_of_base_settings, SpeculativeDecodingMode::kOff);
  ASSERT_OK_AND_ASSIGN(const LlmExecutorSettings settings,
                       executor->GetExecutorSettings());
  EXPECT_EQ(settings.GetMaxNumTokens(), kContextSize / 2);
}

TEST_F(SpeculativeBackendExecutorTest, FailsWhereTheKindFails) {
  SpeculativeDrafterKind kind = FakeLmDrafterKind();
  kind.prepare_base_settings = [](ModelResources&, LlmExecutorSettings&) {
    return absl::DataLossError("The kind cannot prepare the settings.");
  };
  EXPECT_THAT(
      CreateSpeculativeDrafterExecutor(Settings(), *with_drafter_, {kind}),
      StatusIs(absl::StatusCode::kDataLoss));

  // No kind matches the model.
  EXPECT_THAT(CreateSpeculativeDrafterExecutor(Settings(), *with_drafter_,
                                               {KindThatMatches(false)}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(CreateSpeculativeDrafterExecutor(Settings(), *with_drafter_, {}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

// End-to-end CPU runs of the built-in stateful MTP drafter through the
// registry and `SpeculativeDrafterExecutor`.

class StatefulMtpBackendTest : public SpeculativeBackendTest {
 protected:
  LlmExecutorSettings StatefulSettings(
      SpeculativeDecodingMode mode,
      std::vector<std::string> selected_signatures = {}) {
    auto model_assets = ModelAssets::Create(FakeModelPath("fake_base.tflite"));
    ABSL_CHECK_OK(model_assets);
    auto settings =
        LlmExecutorSettings::CreateDefault(*model_assets, Backend::CPU);
    ABSL_CHECK_OK(settings);
    settings->SetCacheDir(":nocache");
    settings->SetMaxNumTokens(kFakeContextSize);
    CpuConfig cpu_config;
    cpu_config.number_of_threads = 1;
    settings->SetBackendConfig(cpu_config);
    settings->SetSpeculativeDecodingConfig(
        SpeculativeDecodingConfig{.mode = mode});
    if (!selected_signatures.empty()) {
      settings->SetSelectedSignatures(std::move(selected_signatures));
    }
    return *settings;
  }

  absl::StatusOr<std::unique_ptr<LlmExecutor>> RegisterAndCreate(
      ModelResources& resources, const LlmExecutorSettings& settings) {
    const SpeculativeBackendRequest request{
        .backend = Backend::CPU,
        .mode = SpeculativeDecodingMode::kOn,
        .test_on_cpu = true,
    };
    if (!UpdateSpeculativeBackendRegistration(
            request, &resources, BuiltinSpeculativeDrafterKinds())) {
      return absl::FailedPreconditionError("Expected backend registration.");
    }
    return Registry().Create(Backend::CPU, settings, resources);
  }

  absl::StatusOr<std::vector<int>> PrefillAndGenerate(
      LlmExecutor& executor, absl::Span<const int> prompt, int num_tokens,
      const proto::SamplerParameters& sampler_params,
      RandomState* random_state = nullptr) {
    RuntimeConfig runtime_config;
    runtime_config.sampler_params = sampler_params;
    auto context = executor.CreateNewContext(std::nullopt, runtime_config);
    if (!context.ok()) return context.status();
    if (absl::Status s = executor.RestoreContext(*std::move(context));
        !s.ok()) {
      return s;
    }
    std::vector<int> prompt_vec(prompt.begin(), prompt.end());
    LITERT_ASSIGN_OR_RETURN(
        auto tokens_buffer,
        CopyToTensorBuffer<int>(prompt_vec,
                                {1, static_cast<int>(prompt_vec.size())}));
    ExecutorInputs inputs;
    inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
    if (absl::Status s = executor.Prefill(inputs); !s.ok()) return s;

    ExecutorDecodeParams params;
    if (random_state != nullptr) params.SetRandomState(random_state);
    std::vector<int> generated;
    while (static_cast<int>(generated.size()) < num_tokens) {
      auto step_tokens = executor.Decode(params);
      if (!step_tokens.ok()) return step_tokens.status();
      if (step_tokens->size() != 1 || (*step_tokens)[0].empty()) {
        return absl::InternalError("Expected one non-empty candidate.");
      }
      generated.insert(generated.end(), (*step_tokens)[0].begin(),
                       (*step_tokens)[0].end());
    }
    generated.resize(static_cast<size_t>(num_tokens));
    return generated;
  }
};

TEST_F(StatefulMtpBackendTest, EndToEndExactDrafterMatchesPlainDecoding) {
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      FakeStatefulModelResources::Create(FakeStatefulModelBundle{
          .drafter_file = "fake_drafter_exact.tflite"}));
  const LlmExecutorSettings settings = StatefulSettings(
      SpeculativeDecodingMode::kOn,
      {"prefill_8", "decode", "verify", "verify_2", "verify_3"});

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                       RegisterAndCreate(*resources, settings));
  ASSERT_NE(dynamic_cast<SpeculativeDrafterExecutor*>(executor.get()), nullptr);
  ASSERT_OK_AND_ASSIGN(const LlmExecutorSettings applied,
                       executor->GetExecutorSettings());
  EXPECT_THAT(applied.GetSelectedSignatures(),
              UnorderedElementsAre("prefill_8", "decode", "verify_2"));

  const std::vector<int> prompt = {2, 5, 1, 7, 3};
  constexpr int kNumTokens = 20;
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> speculative_tokens,
      PrefillAndGenerate(*executor, prompt, kNumTokens, GreedySamplerParams()));

  // Compare against both the reference continuation and the stock plain path.
  const std::vector<int> expected_full =
      FakeBaseContinuation(prompt, kNumTokens);
  const std::vector<int> expected(expected_full.begin() + prompt.size(),
                                  expected_full.end());
  EXPECT_EQ(speculative_tokens, expected);

  LITERT_ASSERT_OK_AND_ASSIGN(auto plain_env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> plain_executor,
                       CreateLlmLiteRtCompiledModelExecutor(
                           StatefulSettings(SpeculativeDecodingMode::kOff),
                           plain_env, *resources));
  ASSERT_OK_AND_ASSIGN(std::vector<int> plain_tokens,
                       PrefillAndGenerate(*plain_executor, prompt, kNumTokens,
                                          GreedySamplerParams()));
  EXPECT_EQ(speculative_tokens, plain_tokens);

  const std::optional<ExecutorStats> stats = executor->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_GT(stats->mtp_rounds(), 0);
  EXPECT_GT(stats->mtp_num_accepted_tokens(), 0);
  EXPECT_GT(stats->mtp_emitted_tokens(), stats->mtp_rounds());
}

TEST_F(StatefulMtpBackendTest,
       EndToEndPartialAndNoPrimeDraftersMatchPlainDecoding) {
  struct Case {
    std::string base_file;
    std::string drafter_file;
    bool expect_rejections;
  };
  const std::vector<Case> cases = {
      {"fake_base.tflite", "fake_drafter_partial.tflite", true},
      {"fake_base_ring_vstep.tflite", "fake_drafter_partial.tflite", true},
      {"fake_base.tflite", "fake_drafter_no_prime.tflite", false},
  };
  const std::vector<int> prompt = {1, 4, 2, 6, 3, 5};
  constexpr int kNumTokens = 20;
  const std::vector<int> expected_full =
      FakeBaseContinuation(prompt, kNumTokens);
  const std::vector<int> expected(expected_full.begin() + prompt.size(),
                                  expected_full.end());

  for (const Case& c : cases) {
    SCOPED_TRACE(c.base_file + " + " + c.drafter_file);
    ASSERT_OK_AND_ASSIGN(
        auto resources,
        FakeStatefulModelResources::Create(FakeStatefulModelBundle{
            .base_model_file = c.base_file, .drafter_file = c.drafter_file}));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        RegisterAndCreate(*resources,
                          StatefulSettings(SpeculativeDecodingMode::kOn)));

    ASSERT_OK_AND_ASSIGN(std::vector<int> tokens,
                         PrefillAndGenerate(*executor, prompt, kNumTokens,
                                            GreedySamplerParams()));
    EXPECT_EQ(tokens, expected);

    const std::optional<ExecutorStats> stats = executor->GetExecutorStats();
    ASSERT_TRUE(stats.has_value());
    EXPECT_GT(stats->mtp_rounds(), 0);
    EXPECT_GT(stats->mtp_emitted_tokens(), 0);
    EXPECT_GE(stats->plain_steps() + stats->mtp_emitted_tokens(), kNumTokens);
    if (c.expect_rejections) {
      EXPECT_LT(stats->mtp_num_accepted_tokens(),
                stats->mtp_num_draft_tokens());
    }
  }
}

TEST_F(StatefulMtpBackendTest, EndToEndOneTokenNucleusMatchesPlainDecoding) {
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      FakeStatefulModelResources::Create(FakeStatefulModelBundle{
          .drafter_file = "fake_drafter_partial.tflite"}));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      RegisterAndCreate(*resources,
                        StatefulSettings(SpeculativeDecodingMode::kOn)));

  proto::SamplerParameters top_p;
  top_p.set_type(proto::SamplerParameters::TOP_P);
  top_p.set_k(kFakeVocabSize);
  top_p.set_p(0.01f);
  top_p.set_temperature(1.0f);

  const std::vector<int> prompt = {3, 1, 4, 1, 5};
  constexpr int kNumTokens = 16;
  // Without a random state, a drawing sampler is refused.
  EXPECT_THAT(PrefillAndGenerate(*executor, prompt, kNumTokens, top_p),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  RandomState random_state = RandomState::FromSeed(17);
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> tokens,
      PrefillAndGenerate(*executor, prompt, kNumTokens, top_p, &random_state));

  const std::vector<int> expected_full =
      FakeBaseContinuation(prompt, kNumTokens);
  const std::vector<int> expected(expected_full.begin() + prompt.size(),
                                  expected_full.end());
  EXPECT_EQ(tokens, expected);
  const std::optional<ExecutorStats> stats = executor->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_GT(stats->mtp_rounds(), 0);
}

TEST_F(StatefulMtpBackendTest, EndToEndSurvivesClonedContextRestore) {
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      FakeStatefulModelResources::Create(FakeStatefulModelBundle{
          .drafter_file = "fake_drafter_partial.tflite"}));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      RegisterAndCreate(*resources,
                        StatefulSettings(SpeculativeDecodingMode::kOn)));

  RuntimeConfig runtime_config;
  runtime_config.sampler_params = GreedySamplerParams();
  ASSERT_OK_AND_ASSIGN(
      auto context, executor->CreateNewContext(std::nullopt, runtime_config));
  ASSERT_OK(executor->RestoreContext(std::move(context)));

  std::vector<int> prefix = {3, 1, 4, 1, 5};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto tokens_buffer,
      CopyToTensorBuffer<int>(prefix, {1, static_cast<int>(prefix.size())}));
  ExecutorInputs inputs;
  inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
  ASSERT_OK(executor->Prefill(inputs));

  for (int i = 0; i < 2; ++i) {
    ASSERT_OK_AND_ASSIGN(auto step_tokens, executor->Decode());
    ASSERT_THAT(step_tokens, SizeIs(1));
    prefix.insert(prefix.end(), step_tokens[0].begin(), step_tokens[0].end());
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> cloned_context,
                       executor->CloneContext());

  // Advance past the clone point, then restore the clone (swapping the host
  // state object) and continue decoding.
  for (int i = 0; i < 3; ++i) {
    ASSERT_OK(executor->Decode());
  }
  ASSERT_OK(executor->RestoreContext(std::move(cloned_context)));

  std::vector<int> after_restore;
  while (after_restore.size() < 12) {
    ASSERT_OK_AND_ASSIGN(auto step_tokens, executor->Decode());
    ASSERT_THAT(step_tokens, SizeIs(1));
    ASSERT_FALSE(step_tokens[0].empty());
    after_restore.insert(after_restore.end(), step_tokens[0].begin(),
                         step_tokens[0].end());
  }
  after_restore.resize(12);

  const std::vector<int> expected_full = FakeBaseContinuation(prefix, 12);
  const std::vector<int> expected(expected_full.begin() + prefix.size(),
                                  expected_full.end());
  EXPECT_EQ(after_restore, expected);
  const std::optional<ExecutorStats> stats = executor->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_GT(stats->mtp_rounds(), 0);
}

TEST_F(StatefulMtpBackendTest, EndToEndGuardPlainStepReplacesZeroDraftRounds) {
  struct Case {
    std::string base_file;
    std::string drafter_file;
    std::vector<int> prompt;
    bool expect_guard_plain_steps;
    bool expect_full_acceptance;
  };
  const std::vector<Case> cases = {
      // Prompt len 4 -> primes onto pos 4, round 1 lands on pos 6 (6 % 4 == 2),
      // exercising the primed guard plain step + contiguous Prime().
      {"fake_base.tflite",
       "fake_drafter_exact.tflite",
       {2, 5, 1, 7},
       true,
       true},
      // Prompt len 6 -> priming decode lands on pos 6 (6 % 4 == 2), exercising
      // the unprimed no-draft path as well as partial acceptance rollbacks.
      {"fake_base.tflite",
       "fake_drafter_partial.tflite",
       {1, 4, 2, 6, 3, 5},
       true,
       false},
      // Same prompt as case 1 on a base model with ring step outputs, which
      // disables the micro-block guard.
      {"fake_base_ring_vstep.tflite",
       "fake_drafter_exact.tflite",
       {2, 5, 1, 7},
       false,
       true},
  };
  constexpr int kNumTokens = 20;

  for (const Case& c : cases) {
    SCOPED_TRACE(c.base_file + " + " + c.drafter_file);
    ASSERT_OK_AND_ASSIGN(
        auto resources,
        FakeStatefulModelResources::Create(FakeStatefulModelBundle{
            .base_model_file = c.base_file, .drafter_file = c.drafter_file}));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        RegisterAndCreate(*resources,
                          StatefulSettings(SpeculativeDecodingMode::kOn)));
    auto* spec_executor =
        dynamic_cast<SpeculativeDrafterExecutor*>(executor.get());
    ASSERT_NE(spec_executor, nullptr);

    ASSERT_OK_AND_ASSIGN(std::vector<int> speculative_tokens,
                         PrefillAndGenerate(*executor, c.prompt, kNumTokens,
                                            GreedySamplerParams()));

    const std::vector<int> expected_full =
        FakeBaseContinuation(c.prompt, kNumTokens);
    const std::vector<int> expected(expected_full.begin() + c.prompt.size(),
                                    expected_full.end());
    EXPECT_EQ(speculative_tokens, expected);

    LITERT_ASSERT_OK_AND_ASSIGN(auto plain_env, Environment::Create({}));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> plain_executor,
                         CreateLlmLiteRtCompiledModelExecutor(
                             StatefulSettings(SpeculativeDecodingMode::kOff),
                             plain_env, *resources));
    ASSERT_OK_AND_ASSIGN(std::vector<int> plain_tokens,
                         PrefillAndGenerate(*plain_executor, c.prompt,
                                            kNumTokens, GreedySamplerParams()));
    EXPECT_EQ(speculative_tokens, plain_tokens);

    EXPECT_EQ(spec_executor->zero_draft_rounds_for_testing(), 0);
    if (c.expect_guard_plain_steps) {
      EXPECT_GT(spec_executor->guard_plain_steps_for_testing(), 0);
    } else {
      EXPECT_EQ(spec_executor->guard_plain_steps_for_testing(), 0);
    }
    const std::optional<ExecutorStats> stats = executor->GetExecutorStats();
    ASSERT_TRUE(stats.has_value());
    EXPECT_GT(stats->mtp_rounds(), 0);
    if (c.expect_full_acceptance) {
      EXPECT_GT(stats->mtp_num_draft_tokens(), 0);
      EXPECT_EQ(stats->mtp_num_accepted_tokens(),
                stats->mtp_num_draft_tokens());
    } else {
      EXPECT_LT(stats->mtp_num_accepted_tokens(),
                stats->mtp_num_draft_tokens());
    }
  }
}

// End-to-end CPU runs of the built-in parallel MTP drafter through the
// registry and `SpeculativeDrafterExecutor`, on the fake models of
// parallel_mtp/testdata. With the registry and the generation helpers of the
// stateful MTP runs above.

// Sets an environment variable for the lifetime of the object.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
#if defined(_WIN32)
    ABSL_CHECK_EQ(_putenv_s(name, value), 0);
#else
    ABSL_CHECK_EQ(setenv(name, value, /*overwrite=*/1), 0);
#endif
  }
  ~ScopedEnv() {
#if defined(_WIN32)
    _putenv_s(name_, "");
#else
    unsetenv(name_);
#endif
  }

  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  const char* name_;
};

constexpr char kEnvParallelMtpRingGuard[] =
    "LITERT_NVIDIA_PARALLEL_MTP_RING_GUARD";

class ParallelMtpBackendTest : public StatefulMtpBackendTest {
 protected:
  // A model file: a family's base model and a drafter for it.
  struct FakeModel {
    FakeParallelFamily family = kFakeParallelFamilyL;
    std::string base_file = "fake_parallel_base.tflite";
    std::string drafter_file = "fake_parallel_drafter_markov.tflite";
  };

  static constexpr char kGlobalBase[] = "fake_parallel_base_global.tflite";
  static constexpr char kClampedRingBase[] =
      "fake_parallel_base_clamped_ring.tflite";
  static constexpr char kPartialDrafter[] =
      "fake_parallel_drafter_markov_partial.tflite";
  static constexpr char kPlainDrafter[] = "fake_parallel_drafter_plain.tflite";

  // The tokens of a run: as many as fit the family's context after `prompt`,
  // which takes the rounds around the local ring several times.
  static int NumTokens(const FakeModel& model, const std::vector<int>& prompt) {
    return model.family.global_context - static_cast<int>(prompt.size()) - 2;
  }

  static std::unique_ptr<FakeParallelModelResources> Resources(
      const FakeModel& model) {
    FakeParallelModelBundle bundle =
        FakeParallelModelBundleForFamily(model.family, model.drafter_file);
    bundle.base_model_file = model.base_file;
    auto resources = FakeParallelModelResources::Create(bundle);
    ABSL_CHECK_OK(resources);
    return std::move(*resources);
  }

  static LlmExecutorSettings ParallelSettings(
      const FakeModel& model, SpeculativeDecodingMode mode,
      std::vector<std::string> selected_signatures = {}) {
    auto model_assets =
        ModelAssets::Create(FakeParallelModelPath(model.base_file));
    ABSL_CHECK_OK(model_assets);
    auto settings =
        LlmExecutorSettings::CreateDefault(*model_assets, Backend::CPU);
    ABSL_CHECK_OK(settings);
    settings->SetCacheDir(":nocache");
    settings->SetMaxNumTokens(model.family.global_context);
    CpuConfig cpu_config;
    cpu_config.number_of_threads = 1;
    settings->SetBackendConfig(cpu_config);
    settings->SetSpeculativeDecodingConfig(
        SpeculativeDecodingConfig{.mode = mode});
    if (!selected_signatures.empty()) {
      settings->SetSelectedSignatures(std::move(selected_signatures));
    }
    return *settings;
  }

  // The tokens that plain greedy decoding generates after `prompt`.
  static std::vector<int> Expected(const FakeModel& model,
                                   const std::vector<int>& prompt,
                                   int num_tokens) {
    const std::vector<int> full =
        FakeParallelContinuation(model.family, prompt, num_tokens);
    return std::vector<int>(full.begin() + prompt.size(), full.end());
  }

  // The tokens that the stock executor generates without speculation.
  absl::StatusOr<std::vector<int>> GenerateWithStockExecutor(
      const FakeModel& model, ModelResources& resources,
      const std::vector<int>& prompt, int num_tokens) {
    LITERT_ASSIGN_OR_RETURN(auto env, Environment::Create({}));
    auto executor = CreateLlmLiteRtCompiledModelExecutor(
        ParallelSettings(model, SpeculativeDecodingMode::kOff), env, resources);
    if (!executor.ok()) return executor.status();
    return PrefillAndGenerate(**executor, prompt, num_tokens,
                              GreedySamplerParams());
  }
};

TEST_F(ParallelMtpBackendTest, EndToEndExactDraftersMatchPlainDecoding) {
  struct Case {
    FakeModel model;
    std::vector<std::string> selected_signatures;
  };
  const std::vector<Case> cases = {
      // With a refinement head, a local ring and unused drafter slots.
      {.model = {}},
      // Without a head or a ring, and with a padded verify pass.
      {.model = {.family = kFakeParallelFamilyG,
                 .base_file = kGlobalBase,
                 .drafter_file = kPlainDrafter}},
      // The kind adds the verify signature to those that are compiled.
      {.model = {}, .selected_signatures = {"prefill_8", "decode"}},
  };
  const std::vector<int> prompt = {2, 5, 1, 7, 3};
  for (const Case& test_case : cases) {
    const FakeModel& model = test_case.model;
    SCOPED_TRACE(model.base_file + " + " + model.drafter_file);
    const int num_tokens = NumTokens(model, prompt);
    const std::unique_ptr<FakeParallelModelResources> resources =
        Resources(model);

    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        RegisterAndCreate(*resources,
                          ParallelSettings(model, SpeculativeDecodingMode::kOn,
                                           test_case.selected_signatures)));
    auto* spec_executor =
        dynamic_cast<SpeculativeDrafterExecutor*>(executor.get());
    ASSERT_NE(spec_executor, nullptr);
    if (!test_case.selected_signatures.empty()) {
      ASSERT_OK_AND_ASSIGN(const LlmExecutorSettings applied,
                           executor->GetExecutorSettings());
      EXPECT_THAT(applied.GetSelectedSignatures(),
                  UnorderedElementsAre("prefill_8", "decode", "verify"));
    }
    ASSERT_OK_AND_ASSIGN(std::vector<int> speculative_tokens,
                         PrefillAndGenerate(*executor, prompt, num_tokens,
                                            GreedySamplerParams()));

    // The fake model's own tokens, and those of the stock executor.
    EXPECT_EQ(speculative_tokens, Expected(model, prompt, num_tokens));
    ASSERT_OK_AND_ASSIGN(
        std::vector<int> plain_tokens,
        GenerateWithStockExecutor(model, *resources, prompt, num_tokens));
    EXPECT_EQ(speculative_tokens, plain_tokens);

    // Every draft of the exact drafter is accepted, also in the rounds whose
    // verify pass runs over the end of the local ring: no round is left to a
    // plain step.
    const std::optional<ExecutorStats> stats = executor->GetExecutorStats();
    ASSERT_TRUE(stats.has_value());
    EXPECT_GT(stats->mtp_rounds(), 5);
    EXPECT_GT(stats->mtp_num_draft_tokens(), 0);
    EXPECT_EQ(stats->mtp_num_accepted_tokens(), stats->mtp_num_draft_tokens());
    EXPECT_EQ(spec_executor->guard_plain_steps_for_testing(), 0);
    EXPECT_EQ(spec_executor->zero_draft_rounds_for_testing(), 0);
  }
}

TEST_F(ParallelMtpBackendTest, EndToEndPartialDrafterMatchesPlainDecoding) {
  const FakeModel model = {.drafter_file = kPartialDrafter};
  const std::unique_ptr<FakeParallelModelResources> resources =
      Resources(model);
  // Prompts of several lengths, for rejections in every slot.
  for (const std::vector<int>& prompt : std::vector<std::vector<int>>{
           {1, 4, 2, 6, 3, 5}, {7, 7, 1}, {9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 11}}) {
    SCOPED_TRACE(prompt.size());
    const int num_tokens = NumTokens(model, prompt);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        RegisterAndCreate(
            *resources, ParallelSettings(model, SpeculativeDecodingMode::kOn)));

    ASSERT_OK_AND_ASSIGN(std::vector<int> speculative_tokens,
                         PrefillAndGenerate(*executor, prompt, num_tokens,
                                            GreedySamplerParams()));

    EXPECT_EQ(speculative_tokens, Expected(model, prompt, num_tokens));
    ASSERT_OK_AND_ASSIGN(
        std::vector<int> plain_tokens,
        GenerateWithStockExecutor(model, *resources, prompt, num_tokens));
    EXPECT_EQ(speculative_tokens, plain_tokens);
    const std::optional<ExecutorStats> stats = executor->GetExecutorStats();
    ASSERT_TRUE(stats.has_value());
    EXPECT_GT(stats->mtp_rounds(), 5);
    EXPECT_GT(stats->mtp_num_accepted_tokens(), 0);
    EXPECT_LT(stats->mtp_num_accepted_tokens(), stats->mtp_num_draft_tokens());
  }
}

TEST_F(ParallelMtpBackendTest, EndToEndOneTokenNucleusMatchesPlainDecoding) {
  const FakeModel model = {.drafter_file = kPartialDrafter};
  const std::unique_ptr<FakeParallelModelResources> resources =
      Resources(model);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      RegisterAndCreate(*resources,
                        ParallelSettings(model, SpeculativeDecodingMode::kOn)));
  proto::SamplerParameters top_p;
  top_p.set_type(proto::SamplerParameters::TOP_P);
  top_p.set_k(model.family.vocab_size);
  top_p.set_p(0.01f);
  top_p.set_temperature(1.0f);
  const std::vector<int> prompt = {3, 1, 4, 1, 5};
  const int num_tokens = NumTokens(model, prompt);

  // Without a random state, a drawing sampler is refused.
  EXPECT_THAT(PrefillAndGenerate(*executor, prompt, num_tokens, top_p),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  RandomState random_state = RandomState::FromSeed(17);
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> tokens,
      PrefillAndGenerate(*executor, prompt, num_tokens, top_p, &random_state));

  EXPECT_EQ(tokens, Expected(model, prompt, num_tokens));
  const std::optional<ExecutorStats> stats = executor->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_GT(stats->mtp_rounds(), 0);
}

TEST_F(ParallelMtpBackendTest, EndToEndSurvivesClonedContextRestore) {
  const FakeModel model = {.drafter_file = kPartialDrafter};
  const std::unique_ptr<FakeParallelModelResources> resources =
      Resources(model);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      RegisterAndCreate(*resources,
                        ParallelSettings(model, SpeculativeDecodingMode::kOn)));
  RuntimeConfig runtime_config;
  runtime_config.sampler_params = GreedySamplerParams();
  ASSERT_OK_AND_ASSIGN(
      auto context, executor->CreateNewContext(std::nullopt, runtime_config));
  ASSERT_OK(executor->RestoreContext(std::move(context)));
  std::vector<int> prefix = {3, 1, 4, 1, 5};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto tokens_buffer,
      CopyToTensorBuffer<int>(prefix, {1, static_cast<int>(prefix.size())}));
  ExecutorInputs inputs;
  inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
  ASSERT_OK(executor->Prefill(inputs));
  for (int i = 0; i < 2; ++i) {
    ASSERT_OK_AND_ASSIGN(auto step_tokens, executor->Decode());
    ASSERT_THAT(step_tokens, SizeIs(1));
    prefix.insert(prefix.end(), step_tokens[0].begin(), step_tokens[0].end());
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmContext> cloned_context,
                       executor->CloneContext());

  // Rounds past the clone, then the clone again: another state object, whose
  // caches hold what the rounds since wrote only up to the clone.
  for (int i = 0; i < 3; ++i) {
    ASSERT_OK(executor->Decode());
  }
  ASSERT_OK(executor->RestoreContext(std::move(cloned_context)));

  constexpr int kNumTokens = 30;
  std::vector<int> after_restore;
  while (after_restore.size() < kNumTokens) {
    ASSERT_OK_AND_ASSIGN(auto step_tokens, executor->Decode());
    ASSERT_THAT(step_tokens, SizeIs(1));
    ASSERT_FALSE(step_tokens[0].empty());
    after_restore.insert(after_restore.end(), step_tokens[0].begin(),
                         step_tokens[0].end());
  }
  after_restore.resize(kNumTokens);

  EXPECT_EQ(after_restore, Expected(model, prefix, kNumTokens));
  const std::optional<ExecutorStats> stats = executor->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_GT(stats->mtp_rounds(), 0);
}

TEST_F(ParallelMtpBackendTest, AVerifyPassThatCannotWrapNeedsTheRingGuard) {
  // A base model whose verify signature writes the rows of a pass that runs
  // over the end of the local ring to other slots than its decode steps.
  const FakeModel model = {.base_file = kClampedRingBase};
  const std::unique_ptr<FakeParallelModelResources> resources =
      Resources(model);
  const std::vector<int> prompt = {2, 5, 1, 7, 3};
  const int num_tokens = NumTokens(model, prompt);
  const std::vector<int> expected = Expected(model, prompt, num_tokens);
  // Plain decoding does not verify: the stock executor is exact.
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> plain_tokens,
      GenerateWithStockExecutor(model, *resources, prompt, num_tokens));
  ASSERT_EQ(plain_tokens, expected);

  // Without the guard, which is off by default, such passes corrupt the ring.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        RegisterAndCreate(
            *resources, ParallelSettings(model, SpeculativeDecodingMode::kOn)));
    ASSERT_OK_AND_ASSIGN(std::vector<int> speculative_tokens,
                         PrefillAndGenerate(*executor, prompt, num_tokens,
                                            GreedySamplerParams()));
    EXPECT_NE(speculative_tokens, expected);
  }

  // With the guard, the rounds of such passes are plain steps.
  {
    const ScopedEnv ring_guard(kEnvParallelMtpRingGuard, "1");
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        RegisterAndCreate(
            *resources, ParallelSettings(model, SpeculativeDecodingMode::kOn)));
    auto* spec_executor =
        dynamic_cast<SpeculativeDrafterExecutor*>(executor.get());
    ASSERT_NE(spec_executor, nullptr);
    ASSERT_OK_AND_ASSIGN(std::vector<int> speculative_tokens,
                         PrefillAndGenerate(*executor, prompt, num_tokens,
                                            GreedySamplerParams()));

    EXPECT_EQ(speculative_tokens, expected);
    EXPECT_GT(spec_executor->guard_plain_steps_for_testing(), 0);
    const std::optional<ExecutorStats> stats = executor->GetExecutorStats();
    ASSERT_TRUE(stats.has_value());
    EXPECT_GT(stats->mtp_rounds(), 5);
    EXPECT_EQ(stats->mtp_num_accepted_tokens(), stats->mtp_num_draft_tokens());
  }
}

TEST_F(ParallelMtpBackendTest, TheRingGuardIsExactOnABaseThatWraps) {
  const FakeModel model;
  const std::unique_ptr<FakeParallelModelResources> resources =
      Resources(model);
  const std::vector<int> prompt = {2, 5, 1, 7, 3};
  const int num_tokens = NumTokens(model, prompt);
  const ScopedEnv ring_guard(kEnvParallelMtpRingGuard, "1");

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LlmExecutor> executor,
      RegisterAndCreate(*resources,
                        ParallelSettings(model, SpeculativeDecodingMode::kOn)));
  auto* spec_executor =
      dynamic_cast<SpeculativeDrafterExecutor*>(executor.get());
  ASSERT_NE(spec_executor, nullptr);
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> speculative_tokens,
      PrefillAndGenerate(*executor, prompt, num_tokens, GreedySamplerParams()));

  EXPECT_EQ(speculative_tokens, Expected(model, prompt, num_tokens));
  EXPECT_GT(spec_executor->guard_plain_steps_for_testing(), 0);
}

TEST_F(ParallelMtpBackendTest, AnInvalidEnvironmentFailsTheCreation) {
  const FakeModel model;
  const std::unique_ptr<FakeParallelModelResources> resources =
      Resources(model);
  const ScopedEnv ring_guard(kEnvParallelMtpRingGuard, "maybe");

  EXPECT_THAT(
      RegisterAndCreate(*resources,
                        ParallelSettings(model, SpeculativeDecodingMode::kOn)),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::lm::nvidia
