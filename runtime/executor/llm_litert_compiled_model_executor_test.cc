// Copyright 2025 The ODML Authors.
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

#include "runtime/executor/llm_litert_compiled_model_executor.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <functional>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <system_error>  // NOLINT: Required for std::error_code used with std::filesystem.
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/model_resources_litert_lm.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/executor/llm_litert_mtp_drafter.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/run_options_test_util.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/litert_lm_loader.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/status_macros.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

using ::testing::Contains;
using ::testing::Each;
using ::testing::FloatNear;
using ::testing::HasSubstr;
using ::testing::Ne;
using ::testing::Pointwise;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

constexpr char kTestStaticModelPath[] =
    "litert_lm/runtime/testdata/test_lm.litertlm";

// Test model with dynamic sequence and context length dimensions.
constexpr char kTestDynamicModelPath[] =
    "litert_lm/runtime/testdata/test_lm_dynamic.litertlm";

constexpr char kDummyEmbedderModelPath[] =
    "litert_lm/runtime/testdata/dummy_embedder.tflite";

const int kMaxNumTokens = 32;
const int kNumThreads = 4;

absl::StatusOr<std::unique_ptr<ModelResources>>
CreateExecutorModelResourcesLitertLm(absl::string_view model_path) {
  ABSL_ASSIGN_OR_RETURN(auto scoped_file, ScopedFile::Open(model_path));
  ABSL_ASSIGN_OR_RETURN(auto loader,
                        LitertLmLoader::Create(std::move(scoped_file)));
  return ModelResourcesLitertLm::Create(std::move(loader));
}

ExecutorInputs MakeTextInputs(absl::Span<const int> tokens) {
  auto buffer =
      CopyToTensorBuffer<int>(tokens, {1, static_cast<int>(tokens.size())});
  ExecutorInputs inputs;
  inputs.SetTextData(ExecutorTextData(std::move(*buffer)));
  return inputs;
}

// Creates a CPU static executor for `model_path` (relative to SrcDir). The
// returned ModelResources must outlive the executor.
absl::StatusOr<std::pair<std::unique_ptr<ModelResources>,
                         std::unique_ptr<LlmLiteRtCompiledModelExecutorStatic>>>
CreateStaticCpuExecutor(Environment& env, absl::string_view model_path) {
  auto path = std::filesystem::path(::testing::SrcDir()) / model_path;
  ABSL_ASSIGN_OR_RETURN(auto model_resources,
                        CreateExecutorModelResourcesLitertLm(path.string()));
  ABSL_ASSIGN_OR_RETURN(auto model_assets, ModelAssets::Create(path.string()));
  ABSL_ASSIGN_OR_RETURN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  ABSL_ASSIGN_OR_RETURN(auto executor,
                        LlmLiteRtCompiledModelExecutorStatic::Create(
                            executor_settings, env, *model_resources));
  return std::make_pair(std::move(model_resources), std::move(executor));
}

// Installs a pre-graph-run callback that copies the first `num_floats` values
// of the prefill "embeddings" input, i.e. the first token slot, into
// `*captured`.
void CaptureFirstPrefillEmbedding(LlmLiteRtCompiledModelExecutorBase& executor,
                                  size_t num_floats,
                                  std::vector<float>* captured) {
  captured->clear();
  executor.UpdatePreGraphRunCallback(
      [num_floats, captured](
          absl::string_view signature_name, int current_step,
          absl::flat_hash_map<absl::string_view, TensorBuffer>&
              tensor_buffers) {
        if (signature_name == "decode") return;
        auto emb_it = tensor_buffers.find("embeddings");
        ASSERT_NE(emb_it, tensor_buffers.end());
        auto emb_span = ReferTensorBufferAsSpan<float>(emb_it->second);
        ASSERT_TRUE(emb_span);
        ASSERT_GE(emb_span->size(), num_floats);
        captured->assign(emb_span->begin(), emb_span->begin() + num_floats);
      });
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     CreateExecutorTest_WithoutCache) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  auto executor = LlmLiteRtCompiledModelExecutorStatic::Create(
      executor_settings, env, *model_resources);
  ASSERT_OK(executor);
  ASSERT_NE(*executor, nullptr);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     CreateExecutorTest_SelectedSignatures) {
  struct SelectionCase {
    std::vector<std::string> keys;
    bool valid;
  };
  const SelectionCase cases[] = {
      {{}, true},
      {{"decode", "prefill_16"}, true},
      {{"prefill_64", "decode"}, true},
      // At least one prefill and decode should be selected.
      {{"decode"}, false},
      {{"prefill_16"}, false},
      {{"decode", "missing"}, false},
      {{"decode", "prefill_16", "decode"}, false},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(::testing::PrintToString(test_case.keys));
    auto model_path =
        std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
    ASSERT_OK_AND_ASSIGN(
        auto model_resources,
        CreateExecutorModelResourcesLitertLm(model_path.string()));
    ASSERT_OK_AND_ASSIGN(auto model_assets,
                         ModelAssets::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                            model_assets, Backend::CPU));
    settings.SetCacheDir(":nocache");
    settings.SetMaxNumTokens(kMaxNumTokens);
    settings.SetSelectedSignatures(test_case.keys);
    CpuConfig config;
    config.number_of_threads = kNumThreads;
    settings.SetBackendConfig(config);
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    auto executor = LlmLiteRtCompiledModelExecutorStatic::Create(
        settings, env, *model_resources);
    if (test_case.valid) {
      ASSERT_OK(executor);
      ASSERT_NE(*executor, nullptr);
    } else {
      EXPECT_THAT(executor, StatusIs(absl::StatusCode::kInvalidArgument));
    }
  }
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     CreateExecutorTest_FromPreCompiledModel) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  ASSERT_OK_AND_ASSIGN(const litert::Model* litert_model,
                       model_resources->GetTFLiteModel(
                           proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  ASSERT_NE(litert_model, nullptr);

  LITERT_ASSERT_OK_AND_ASSIGN(auto decode_signature,
                              litert_model->FindSignature("decode"));
  ASSERT_OK_AND_ASSIGN(
      ModelSignatures signatures,
      GetModelSignaturesFromInputOutputNames(decode_signature.InputNames(),
                                             decode_signature.OutputNames()));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compilation_options,
      CreateCompilationOptions(executor_settings, ActivationDataType::FLOAT32,
                               &signatures));

  ASSERT_OK_AND_ASSIGN(auto model_buffer_view,
                       model_resources->GetTFLiteModelBuffer(
                           proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  litert::BufferRef<uint8_t> model_buffer(
      reinterpret_cast<const uint8_t*>(model_buffer_view.data()),
      model_buffer_view.size());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      CompiledModel::Create(env, model_buffer, compilation_options));

  ASSERT_OK_AND_ASSIGN(
      auto executor,
      LlmLiteRtCompiledModelExecutorStatic::Create(
          executor_settings, env,
          std::make_unique<CompiledModel>(std::move(compiled_model)),
          model_resources.get()));
  ASSERT_NE(executor, nullptr);

  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));
  EXPECT_OK(executor->Prefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
  EXPECT_EQ(current_step, 3);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     CreateExecutorTest_WithProfiling) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  executor_settings.SetAdvancedSettings(AdvancedSettings{
      .enable_profiling = true,
  });
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);

  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  EXPECT_OK(executor->Prefill(inputs));

  ASSERT_OK_AND_ASSIGN(auto summary, executor->GetProfileSummary());
  EXPECT_FALSE(summary.empty());
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     CreateExecutorTest_WithoutProfiling) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  executor_settings.SetAdvancedSettings(AdvancedSettings{
      .enable_profiling = false,
  });
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);

  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  EXPECT_OK(executor->Prefill(inputs));

  auto summary = executor->GetProfileSummary();
  EXPECT_EQ(summary.status().code(), absl::StatusCode::kFailedPrecondition);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest, PrefillTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);

  ExecutorInputs inputs;
  // Create a tensor buffer with 3 elements but only the first two elements
  // are actually processed.
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  ExecutorPrefillParams params;
  std::atomic<uint64_t> progress_counter{0};
  params.SetProgressCounter(&progress_counter);
  EXPECT_OK(executor->Prefill(inputs, params));
  EXPECT_GT(progress_counter.load(std::memory_order_relaxed), 0);

  ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());

  EXPECT_EQ(current_step, 3);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest, ResetTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);

  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  EXPECT_OK(executor->Prefill(inputs));

  {
    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 3);
  }

  EXPECT_OK(executor->Reset());

  {
    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 0);
  }

  const std::vector<int> second_input_tokens = {3, 4, 5};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto second_input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(second_input_tokens), {1, 3}));
  ExecutorInputs second_inputs;
  second_inputs.SetTextData(
      ExecutorTextData(std::move(second_input_tokens_buffer)));

  EXPECT_OK(executor->Prefill(second_inputs));

  {
    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 3);
  }
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     PrefillExceedsStateEntriesErrorTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);

  // Create a tensor buffer with 165 tokens, which requires work groups total >
  // max state entries (160).
  const std::vector<int> input_tokens(165, 1);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 165}));
  ExecutorInputs inputs;
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  const absl::Status status = executor->Prefill(inputs);
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(IsContextLimitReachedError(status));
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     PrefillExceedsRemainingStateEntriesErrorTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);

  // First prefill of 100 tokens (within 128 capacity).
  const std::vector<int> first_input_tokens(100, 1);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto first_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(first_input_tokens), {1, 100}));
  ExecutorInputs first_inputs;
  first_inputs.SetTextData(ExecutorTextData(std::move(first_buffer)));
  EXPECT_OK(executor->Prefill(first_inputs));

  // Second prefill of 30 tokens. Current step is 100, remaining capacity is 28.
  const std::vector<int> second_input_tokens(30, 1);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto second_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(second_input_tokens), {1, 30}));
  ExecutorInputs second_inputs;
  second_inputs.SetTextData(ExecutorTextData(std::move(second_buffer)));
  const absl::Status status = executor->Prefill(second_inputs);
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(IsContextLimitReachedError(status));
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest, DecodeWithRunOptionsTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);
  RuntimeConfig runtime_config;
  runtime_config.sampler_params = proto::SamplerParameters();
  ASSERT_OK_AND_ASSIGN(
      auto context, executor->CreateNewContext(std::nullopt, runtime_config));
  ASSERT_OK(executor->RestoreContext(std::move(context)));

  // The CPU model ignores the run options, so the results are the same as in
  // DecodeTest. Every model run gets new options.
  int num_calls = 0;
  ASSERT_OK(executor->SetRunOptions(CountingRunOptionsFactory(&num_calls)));

  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));
  ASSERT_OK(executor->Prefill(inputs));
  const int num_prefill_calls = num_calls;
  EXPECT_GT(num_prefill_calls, 0);

  ASSERT_OK_AND_ASSIGN(auto output_tokens, executor->Decode());
  EXPECT_GT(num_calls, num_prefill_calls);
  ASSERT_EQ(output_tokens.size(), 1);
  ASSERT_EQ(output_tokens[0].size(), 1);
  EXPECT_EQ(output_tokens[0][0], 126670);

  // A failure to create the options fails the call.
  ASSERT_OK(executor->SetRunOptions(
      FailingRunOptionsFactory(absl::InvalidArgumentError("bad options"))));
  EXPECT_THAT(executor->Decode(),
              StatusIs(absl::StatusCode::kInvalidArgument, "bad options"));

  // An empty factory reverts to the default run options.
  ASSERT_OK(executor->SetRunOptions(nullptr));
  const int num_calls_before_reset = num_calls;
  EXPECT_OK(executor->Decode());
  EXPECT_EQ(num_calls, num_calls_before_reset);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest, DecodeTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);

  // An explicitly present but unspecified sampler config should use the
  // default CPU sampler rather than disabling sampling.
  RuntimeConfig runtime_config;
  runtime_config.sampler_params = proto::SamplerParameters();
  ASSERT_OK_AND_ASSIGN(
      auto context, executor->CreateNewContext(std::nullopt, runtime_config));
  ASSERT_OK(executor->RestoreContext(std::move(context)));

  ExecutorInputs inputs;
  // Create a tensor buffer with 3 elements.
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  EXPECT_OK(executor->Prefill(inputs));

  {
    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 3);
  }

  {
    ASSERT_OK_AND_ASSIGN(auto output_tokens, executor->Decode());

    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 4);

    ASSERT_EQ(output_tokens.size(), 1);
    ASSERT_EQ(output_tokens[0].size(), 1);
    EXPECT_EQ(output_tokens[0][0], 126670);
  }

  {
    ASSERT_OK_AND_ASSIGN(auto output_tokens, executor->Decode());

    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 5);

    ASSERT_EQ(output_tokens.size(), 1);
    ASSERT_EQ(output_tokens[0].size(), 1);
    EXPECT_EQ(output_tokens[0][0], 126670);
  }
}

class FakeInvalidTokenSampler : public Sampler {
 public:
  absl::Status SampleToIdAndScoreBuffer(
      const TensorBuffer& logits_tensor, TensorBuffer& ids_tensor,
      TensorBuffer* scores_tensor, absl::Span<const float> uniforms) override {
    LITERT_ASSIGN_OR_RETURN(auto lock_and_addr,
                            TensorBufferScopedLock::Create(
                                ids_tensor, TensorBuffer::LockMode::kWrite));
    int* ptr = static_cast<int*>(const_cast<void*>(lock_and_addr.second));
    ptr[0] = -1;
    return absl::OkStatus();
  }

  absl::Status UpdateConfig(const proto::SamplerParameters& sampler_params,
                            int batch_size) override {
    return absl::OkStatus();
  }
};

// Keep the checksum model's operators and KV state. Give its signatures float
// masks that can be inspected independently of the CPU kernels' boolean input.
std::vector<uint8_t> PrecisionTestModel(bool drafter, bool local_mask) {
  auto path = std::filesystem::path(::testing::SrcDir()) /
              "litert_lm/runtime/testdata/checksum_fake_lm.tflite";
  std::ifstream file(path, std::ios::binary);
  std::vector<uint8_t> bytes(std::istreambuf_iterator<char>(file), {});
  if (bytes.empty()) return {};
  std::unique_ptr<tflite::ModelT> model(
      tflite::GetModel(bytes.data())->UnPack());
  if (drafter) {
    auto& signatures = model->signature_defs;
    signatures.erase(std::remove_if(signatures.begin(), signatures.end(),
                                    [](const auto& signature) {
                                      return signature->signature_key !=
                                             "decode";
                                    }),
                     signatures.end());
  }
  for (auto& sig : model->signature_defs) {
    auto& graph = *model->subgraphs.at(sig->subgraph_index);
    auto mask =
        std::find_if(sig->inputs.begin(), sig->inputs.end(),
                     [](const auto& input) { return input->name == "mask"; });
    auto old_index = (*mask)->tensor_index;
    auto& old_mask = *graph.tensors.at(old_index);
    auto constant = std::make_unique<tflite::BufferT>();
    const auto dims = old_mask.shape;
    constant->data.assign(dims.at(0) * dims.at(1) * dims.at(2) * dims.at(3), 1);
    old_mask.buffer = model->buffers.size();
    model->buffers.push_back(std::move(constant));
    auto add_tensor = [&](std::string name, std::vector<int32_t> shape) {
      auto tensor = std::make_unique<tflite::TensorT>();
      tensor->name = name;
      tensor->type = tflite::TensorType_FLOAT32;
      tensor->shape = std::move(shape);
      graph.tensors.push_back(std::move(tensor));
      auto mapping = std::make_unique<tflite::TensorMapT>();
      mapping->name = name;
      mapping->tensor_index = graph.tensors.size() - 1;
      return mapping;
    };
    auto float_mask = add_tensor("mask", dims);
    std::replace(graph.inputs.begin(), graph.inputs.end(),
                 static_cast<int32_t>(old_index),
                 static_cast<int32_t>(float_mask->tensor_index));
    *mask = std::move(float_mask);
    if (local_mask) {
      auto local = add_tensor("local_mask", dims);
      graph.inputs.push_back(local->tensor_index);
      sig->inputs.push_back(std::move(local));
    }
    if (drafter || sig->signature_key == "verify") {
      auto output =
          add_tensor(drafter ? "projected_activations" : "activations",
                     {1, dims.at(1), 1});
      auto zeros = std::make_unique<tflite::BufferT>();
      zeros->data.resize(dims.at(1) * sizeof(float));
      graph.tensors.back()->buffer = model->buffers.size();
      model->buffers.push_back(std::move(zeros));
      graph.outputs.push_back(output->tensor_index);
      sig->outputs.push_back(std::move(output));
    }
  }
  flatbuffers::FlatBufferBuilder builder;
  tflite::FinishModelBuffer(builder, tflite::Model::Pack(builder, model.get()));
  return {builder.GetBufferPointer(),
          builder.GetBufferPointer() + builder.GetSize()};
}

struct RecordedSampler {
  ActivationDataType sampler_type;
  ElementType logits_type;
  TensorBuffer mask;
  std::optional<TensorBuffer> local_mask;
};

class GpuPrecisionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    env_.emplace(std::move(env));
  }

  absl::StatusOr<LlmExecutorSettings> Settings(const std::string& preference,
                                               Backend sampler_backend) {
    ABSL_ASSIGN_OR_RETURN(auto assets, ModelAssets::Create("precision_test"));
    ABSL_ASSIGN_OR_RETURN(
        auto settings, LlmExecutorSettings::CreateDefault(assets, Backend::GPU,
                                                          sampler_backend));
    settings.SetCacheDir(":nocache");
    settings.SetMaxNumTokens(32);
    ABSL_RETURN_IF_ERROR(settings.ApplyActivationPreference(preference));
    settings.SetSamplerFactoryForTesting(
        [this](ActivationDataType type, const TensorBuffer& logits,
               const auto& inputs) -> std::unique_ptr<Sampler> {
      auto tensor_type = logits.TensorType();
      auto mask = inputs.at("mask").Duplicate();
      EXPECT_TRUE(tensor_type);
      EXPECT_TRUE(mask);
      if (tensor_type && mask) {
        RecordedSampler sample{type, tensor_type->ElementType(),
                               std::move(*mask), std::nullopt};
        if (auto local = inputs.find("local_mask"); local != inputs.end()) {
          auto copy = local->second.Duplicate();
          EXPECT_TRUE(copy);
          if (copy) sample.local_mask.emplace(std::move(*copy));
        }
        samples_.push_back(std::move(sample));
      }
      return std::make_unique<FakeInvalidTokenSampler>();
    });
    return settings;
  }

  void CreateStatic(const std::string& preference, Backend sampler_backend) {
    executor_.reset();
    samples_.clear();
    bytes_ = PrecisionTestModel(false, false);
    ASSERT_FALSE(bytes_.empty());
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto model, CompiledModel::Create(
                        *env_, BufferRef<uint8_t>(bytes_.data(), bytes_.size()),
                        HwAccelerators::kCpu));
    ASSERT_OK_AND_ASSIGN(auto settings, Settings(preference, sampler_backend));
    ASSERT_OK_AND_ASSIGN(
        executor_,
        LlmLiteRtCompiledModelExecutorStatic::Create(
            settings, *env_, std::make_unique<CompiledModel>(std::move(model)),
            nullptr));
    ASSERT_OK(executor_->Prefill(MakeTextInputs({1, 2})));
    // The CPU fixture supplies real buffer requirements. Stop after input
    // preparation, before CPU inference writes a native result to half logits.
    ASSERT_OK(executor_->SetRunOptions(
        FailingRunOptionsFactory(absl::CancelledError("inputs prepared"))));
  }

  void CheckMask(const TensorBuffer& buffer, float value) {
    LITERT_ASSERT_OK_AND_ASSIGN(auto mask, CopyFromTensorBuffer<float>(buffer));
    ASSERT_GT(mask.size(), 63);
    EXPECT_EQ(mask[63], value);
  }

  void CheckDecode(const std::string& preference, Backend sampler_backend,
                   ActivationDataType type, float value) {
    ASSERT_NO_FATAL_FAILURE(CreateStatic(preference, sampler_backend));
    ASSERT_TRUE(samples_.empty());
    ASSERT_OK(executor_->InitializeSampler());
    ASSERT_EQ(samples_.size(), 1);
    EXPECT_EQ(samples_[0].sampler_type, type);
    const auto expected_logits = type == ActivationDataType::FLOAT16
                                     ? ElementType::Float16
                                     : ElementType::Float32;
    EXPECT_EQ(samples_[0].logits_type, expected_logits);
    EXPECT_THAT(executor_->DecodeLogits(MakeTextInputs({3})),
                StatusIs(absl::StatusCode::kCancelled));
    CheckMask(samples_[0].mask, value);
  }

  static constexpr float kLegacyMask =
      -0.7f * std::numeric_limits<float>::max();
  std::optional<Environment> env_;
  std::vector<uint8_t> bytes_;
  std::vector<RecordedSampler> samples_;
  std::unique_ptr<LlmLiteRtCompiledModelExecutorStatic> executor_;
};

TEST_F(GpuPrecisionTest, LegacyMixedGpuKeepsNativeLogitsAndMask) {
  CheckDecode("fp32_fp16", Backend::GPU, ActivationDataType::FLOAT32,
              kLegacyMask);
}

TEST_F(GpuPrecisionTest, Fp32AccumGpuSamplerUsesAllocatedLogitsType) {
  ASSERT_NO_FATAL_FAILURE(CheckDecode("fp16_fp32_accum", Backend::GPU,
                                      ActivationDataType::FLOAT16, -45824.0f));
  ASSERT_OK_AND_ASSIGN(auto config, executor_->GetRuntimeConfig());
  auto& params = config.sampler_params.emplace();
  params.set_type(proto::SamplerParameters::TOP_P);
  params.set_k(4);
  params.set_p(1.0f);
  params.set_temperature(1.0f);
  ASSERT_OK(executor_->UpdateRuntimeConfig(config));
  ASSERT_EQ(samples_.size(), 2);
  EXPECT_EQ(samples_[1].sampler_type, ActivationDataType::FLOAT16);
  EXPECT_EQ(samples_[1].logits_type, ElementType::Float16);

  ASSERT_NO_FATAL_FAILURE(CreateStatic("fp16_fp32_accum", Backend::GPU));
  ASSERT_TRUE(samples_.empty());
  EXPECT_THAT(executor_->VerifyDraft({3}, ExecutorDecodeParams()),
              StatusIs(absl::StatusCode::kCancelled));
  ASSERT_GE(samples_.size(), 2);
  EXPECT_EQ(samples_.front().sampler_type, ActivationDataType::FLOAT16);
  EXPECT_EQ(samples_.front().logits_type, ElementType::Float16);
}

TEST_F(GpuPrecisionTest, Fp32AccumCpuSamplerKeepsNativeLogits) {
  ASSERT_NO_FATAL_FAILURE(CheckDecode("fp16_fp32_accum", Backend::CPU,
                                      ActivationDataType::FLOAT32, -45824.0f));
  CheckDecode("fp16", Backend::GPU, ActivationDataType::FLOAT16, -45824.0f);
}

TEST_F(GpuPrecisionTest, Fp32AccumSpeculativeLogitsMatchTheirSamplers) {
  const auto base_bytes = PrecisionTestModel(false, true);
  const auto draft_bytes = PrecisionTestModel(true, true);
  ASSERT_FALSE(base_bytes.empty());
  ASSERT_FALSE(draft_bytes.empty());
  BufferRef<uint8_t> base_buffer(base_bytes.data(), base_bytes.size());
  LITERT_ASSERT_OK_AND_ASSIGN(auto desc, Model::CreateFromBuffer(base_buffer));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto base,
      CompiledModel::Create(*env_, base_buffer, HwAccelerators::kCpu));
  ASSERT_OK_AND_ASSIGN(
      auto state,
      LitertState::Create(*env_, base, "prefill_8", nullptr,
                          LitertState::AllocationPolicy::kInplace, 1));
  auto path =
      std::filesystem::path(::testing::SrcDir()) / kDummyEmbedderModelPath;
  LITERT_ASSERT_OK_AND_ASSIGN(auto embedder,
                              Model::CreateFromFile(path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto lookup, EmbeddingLookupManager::Create(
                       *env_, &embedder, /*fully_supports_multi_modal=*/false));

  for (std::string preference : {"fp32_fp16", "fp16", "fp16_fp32_accum"}) {
    SCOPED_TRACE(preference);
    samples_.clear();
    ASSERT_OK_AND_ASSIGN(auto settings, Settings(preference, Backend::GPU));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto draft,
        CompiledModel::Create(
            *env_, BufferRef<uint8_t>(draft_bytes.data(), draft_bytes.size()),
            HwAccelerators::kCpu));
    ASSERT_OK_AND_ASSIGN(auto drafter, LlmLiteRtMtpDrafter::Create(
                                           *env_, std::move(draft), settings,
                                           base, desc, *lookup));
    ASSERT_EQ(samples_.size(), 2);  // The nested verifier, then the drafter.
    // A negative token stops the embedding lookup after drafter mask filling.
    EXPECT_THAT(drafter->Draft(1, -1, std::nullopt, *state, nullptr),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         ::testing::HasSubstr("Multimodal embeddings")));
    ASSERT_OK_AND_ASSIGN(
        auto verifier,
        LlmLiteRtVerifier::Create(
            *env_, base, "verify", settings, nullptr, nullptr, nullptr,
            [](absl::string_view, auto&, auto&) { return absl::OkStatus(); }));
    ASSERT_OK_AND_ASSIGN(auto buffers, state->GetStateBuffers(base, "verify"));
    ASSERT_OK(verifier->Run(0, {1}, buffers));
    ASSERT_EQ(samples_.size(), 3);
    for (const auto& sample : samples_) {
      bool half = preference != "fp32_fp16";
      EXPECT_EQ(sample.sampler_type, half ? ActivationDataType::FLOAT16
                                          : ActivationDataType::FLOAT32);
      EXPECT_EQ(sample.logits_type,
                half ? ElementType::Float16 : ElementType::Float32);
    }
    float value = preference == "fp16_fp32_accum" ? -45824.0f : kLegacyMask;
    for (size_t i : {1, 2}) {
      CheckMask(samples_[i].mask, value);
      ASSERT_TRUE(samples_[i].local_mask.has_value());
      CheckMask(*samples_[i].local_mask, value);
    }
  }
}

class FakeSamplerWithInputHandling : public Sampler {
 public:
  bool CanHandleInput() const override { return true; }
  bool HandlesInput() const override { return inference_func_ != nullptr; }

  absl::Status SetInferenceFuncAndInputTensors(
      int (*run_inference_func)(void* arg), void* arg,
      const TensorBuffer* ids_tensor,
      const TensorBuffer* prev_input_positions_tensor,
      const TensorBuffer* input_positions_tensor,
      const TensorBuffer* prev_mask_tensor, const TensorBuffer* mask_tensor,
      const TensorBuffer* prev_param_tensor,
      const TensorBuffer* param_tensor) override {
    inference_func_ = run_inference_func;
    arg_ = arg;
    prev_input_positions_tensor_ = prev_input_positions_tensor;
    input_positions_tensor_ = input_positions_tensor;
    if (run_inference_func != nullptr) {
      set_count_++;
    } else {
      reset_count_++;
    }
    return absl::OkStatus();
  }

  absl::Status SampleToIdAndScoreBuffer(
      const TensorBuffer& logits_tensor, TensorBuffer& ids_tensor,
      TensorBuffer* scores_tensor, absl::Span<const float> uniforms) override {
    sample_count_++;
    LITERT_ASSIGN_OR_RETURN(auto lock_and_addr,
                            TensorBufferScopedLock::Create(
                                ids_tensor, TensorBuffer::LockMode::kWrite));
    int* ptr = static_cast<int*>(const_cast<void*>(lock_and_addr.second));
    ptr[0] = sample_count_;

    if (inference_func_ != nullptr) {
      inference_called_count_++;
    }
    return absl::OkStatus();
  }

  absl::Status UpdateConfig(const proto::SamplerParameters& sampler_params,
                            int batch_size) override {
    return absl::OkStatus();
  }

  int set_count() const { return set_count_; }
  int reset_count() const { return reset_count_; }
  int sample_count() const { return sample_count_; }
  int inference_called_count() const { return inference_called_count_; }

 private:
  int (*inference_func_)(void* arg) = nullptr;
  void* arg_ = nullptr;
  const TensorBuffer* prev_input_positions_tensor_ = nullptr;
  const TensorBuffer* input_positions_tensor_ = nullptr;
  int set_count_ = 0;
  int reset_count_ = 0;
  int sample_count_ = 0;
  int inference_called_count_ = 0;
};

class TestableLlmLiteRtCompiledModelExecutorStatic
    : public LlmLiteRtCompiledModelExecutorStatic {
 public:
  static void SetSamplerForTest(LlmLiteRtCompiledModelExecutorStatic* executor,
                                std::unique_ptr<Sampler> sampler) {
    auto* testable =
        static_cast<TestableLlmLiteRtCompiledModelExecutorStatic*>(executor);
    testable->sampler_ = std::move(sampler);
    testable->sampler_handles_input_ = false;
  }

  static void SetSamplerWithInputHandlingForTest(
      LlmLiteRtCompiledModelExecutorStatic* executor,
      std::unique_ptr<Sampler> sampler) {
    auto* testable =
        static_cast<TestableLlmLiteRtCompiledModelExecutorStatic*>(executor);
    testable->sampler_ = std::move(sampler);
    testable->sampler_handles_input_ = true;
  }
};

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     SamplerInputHandlingMultiTurnTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  executor_settings.SetAdvancedSettings(AdvancedSettings{
      .sampler_handles_input = true,
  });
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);

  auto fake_sampler = std::make_unique<FakeSamplerWithInputHandling>();
  auto* fake_sampler_ptr = fake_sampler.get();
  TestableLlmLiteRtCompiledModelExecutorStatic::
      SetSamplerWithInputHandlingForTest(executor.get(),
                                         std::move(fake_sampler));

  // Turn 1 Prefill
  ExecutorInputs inputs1;
  const std::vector<int> turn1_tokens = {1, 2, 3};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer1,
      CopyToTensorBuffer<int>(absl::MakeSpan(turn1_tokens), {1, 3}));
  inputs1.SetTextData(ExecutorTextData(std::move(input_tokens_buffer1)));
  EXPECT_OK(executor->Prefill(inputs1));

  // Turn 1 Decode - Step 1
  ASSERT_OK_AND_ASSIGN(auto out_tokens1_step1, executor->Decode());
  EXPECT_EQ(fake_sampler_ptr->set_count(), 1);
  EXPECT_EQ(fake_sampler_ptr->inference_called_count(), 1);

  // Turn 1 Decode - Step 2
  ASSERT_OK_AND_ASSIGN(auto out_tokens1_step2, executor->Decode());
  EXPECT_EQ(fake_sampler_ptr->inference_called_count(), 2);

  // Turn 2 Prefill (should reset sampler input handling)
  ExecutorInputs inputs2;
  const std::vector<int> turn2_tokens = {4, 5};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer2,
      CopyToTensorBuffer<int>(absl::MakeSpan(turn2_tokens), {1, 2}));
  inputs2.SetTextData(ExecutorTextData(std::move(input_tokens_buffer2)));
  EXPECT_OK(executor->Prefill(inputs2));

  // Sampler input handling should be reset during prefill
  EXPECT_GT(fake_sampler_ptr->reset_count(), 0);
  EXPECT_FALSE(fake_sampler_ptr->HandlesInput());

  // Turn 2 Decode - Step 1
  ASSERT_OK_AND_ASSIGN(auto out_tokens2_step1, executor->Decode());
  // Input handling should be re-enabled on first decode step of Turn 2
  EXPECT_GT(fake_sampler_ptr->set_count(), 1);
  EXPECT_EQ(fake_sampler_ptr->inference_called_count(), 3);

  // Turn 2 Decode - Step 2
  ASSERT_OK_AND_ASSIGN(auto out_tokens2_step2, executor->Decode());
  EXPECT_EQ(fake_sampler_ptr->inference_called_count(), 4);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     SamplerInputHandlingResetOnRestoreContextTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  executor_settings.SetAdvancedSettings(AdvancedSettings{
      .sampler_handles_input = true,
  });
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);

  auto fake_sampler = std::make_unique<FakeSamplerWithInputHandling>();
  auto* fake_sampler_ptr = fake_sampler.get();
  TestableLlmLiteRtCompiledModelExecutorStatic::
      SetSamplerWithInputHandlingForTest(executor.get(),
                                         std::move(fake_sampler));

  ExecutorInputs inputs;
  const std::vector<int> prompt_tokens = {1, 2, 3};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(prompt_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));
  ASSERT_OK(executor->Prefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto cloned_context, executor->CloneContext());

  ASSERT_OK_AND_ASSIGN(auto out_tokens_step1, executor->Decode());
  ASSERT_OK_AND_ASSIGN(auto out_tokens_step2, executor->Decode());
  EXPECT_EQ(fake_sampler_ptr->set_count(), 2);
  EXPECT_EQ(fake_sampler_ptr->inference_called_count(), 2);
  EXPECT_TRUE(fake_sampler_ptr->HandlesInput());

  // Restoring a context must reset sampler input handling so a subsequent
  // Decode() runs DecodeInternal against the restored state instead of reading
  // stale pre-fetched logits.
  ASSERT_OK(executor->RestoreContext(std::move(cloned_context)));
  EXPECT_GT(fake_sampler_ptr->reset_count(), 0);
  EXPECT_FALSE(fake_sampler_ptr->HandlesInput());

  ASSERT_OK_AND_ASSIGN(auto restored_step1, executor->Decode());
  EXPECT_EQ(fake_sampler_ptr->set_count(), 3);
  EXPECT_EQ(fake_sampler_ptr->inference_called_count(), 3);
  ASSERT_OK_AND_ASSIGN(auto restored_step2, executor->Decode());
  EXPECT_EQ(fake_sampler_ptr->inference_called_count(), 4);
}

class SamplerInputHandlingResetTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto model_path =
        std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
    ASSERT_OK_AND_ASSIGN(model_resources_, CreateExecutorModelResourcesLitertLm(
                                               model_path.string()));
    ASSERT_OK_AND_ASSIGN(auto model_assets,
                         ModelAssets::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(
        auto executor_settings,
        LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
    executor_settings.SetCacheDir(":nocache");
    executor_settings.SetMaxNumTokens(kMaxNumTokens);
    executor_settings.SetAdvancedSettings(AdvancedSettings{
        .sampler_handles_input = true,
    });
    ::litert::lm::CpuConfig config;
    config.number_of_threads = kNumThreads;
    executor_settings.SetBackendConfig(config);
    LITERT_ASSERT_OK_AND_ASSIGN(
        env_, Environment::Create(std::vector<Environment::Option>()));
    ASSERT_OK_AND_ASSIGN(executor_,
                         LlmLiteRtCompiledModelExecutorStatic::Create(
                             executor_settings, *env_, *model_resources_));
    ASSERT_NE(executor_, nullptr);

    auto fake_sampler = std::make_unique<FakeSamplerWithInputHandling>();
    fake_sampler_ptr_ = fake_sampler.get();
    TestableLlmLiteRtCompiledModelExecutorStatic::
        SetSamplerWithInputHandlingForTest(executor_.get(),
                                           std::move(fake_sampler));

    ExecutorInputs inputs;
    const std::vector<int> prompt_tokens = {1, 2, 3};
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto input_tokens_buffer,
        CopyToTensorBuffer<int>(absl::MakeSpan(prompt_tokens), {1, 3}));
    inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));
    ASSERT_OK(executor_->Prefill(inputs));
  }

  std::unique_ptr<ModelResources> model_resources_;
  std::optional<Environment> env_;
  std::unique_ptr<LlmLiteRtCompiledModelExecutorStatic> executor_;
  FakeSamplerWithInputHandling* fake_sampler_ptr_ = nullptr;
};

TEST_F(SamplerInputHandlingResetTest, ResetOnUpdateRuntimeState) {
  ASSERT_OK(executor_->Decode());
  ASSERT_OK_AND_ASSIGN(RuntimeState cloned_state, executor_->GetRuntimeState());
  ASSERT_OK(executor_->Decode());
  EXPECT_TRUE(fake_sampler_ptr_->HandlesInput());

  // Switching to a cloned session via UpdateRuntimeState must also reset
  // sampler input handling so pre-fetched decode logits from the previous
  // session cannot be reused.
  const int reset_count_before = fake_sampler_ptr_->reset_count();
  ASSERT_OK(executor_->UpdateRuntimeState(cloned_state));
  EXPECT_GT(fake_sampler_ptr_->reset_count(), reset_count_before);
  EXPECT_FALSE(fake_sampler_ptr_->HandlesInput());
}

TEST_F(SamplerInputHandlingResetTest,
       ResetOnUpdateRuntimeConfigWhenOutputHeadsChanges) {
  ASSERT_OK(executor_->Decode());
  EXPECT_TRUE(fake_sampler_ptr_->HandlesInput());

  ASSERT_OK_AND_ASSIGN(RuntimeConfig config, executor_->GetRuntimeConfig());
  const int reset_count_before = fake_sampler_ptr_->reset_count();

  // Updating sampler_params without changing output_heads keeps input handling.
  proto::SamplerParameters sampled_params;
  sampled_params.set_type(proto::SamplerParameters::TOP_P);
  sampled_params.set_k(4);
  sampled_params.set_p(1.0f);
  sampled_params.set_temperature(1.0f);
  config.sampler_params = sampled_params;
  ASSERT_OK(executor_->UpdateRuntimeConfig(config));
  EXPECT_EQ(fake_sampler_ptr_->reset_count(), reset_count_before);
  EXPECT_TRUE(fake_sampler_ptr_->HandlesInput());

  // Changing output_heads resets sampler input handling.
  config.output_heads = 2;
  ASSERT_OK(executor_->UpdateRuntimeConfig(config));
  EXPECT_GT(fake_sampler_ptr_->reset_count(), reset_count_before);
  EXPECT_FALSE(fake_sampler_ptr_->HandlesInput());
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     ErrorOnInvalidSampledTokenId_True) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  executor_settings.SetAdvancedSettings(AdvancedSettings{
      .error_on_invalid_sampled_token_id = true,
  });
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);

  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  EXPECT_OK(executor->Prefill(inputs));

  TestableLlmLiteRtCompiledModelExecutorStatic::SetSamplerForTest(
      executor.get(), std::make_unique<FakeInvalidTokenSampler>());

  auto decode_status = executor->Decode();
  EXPECT_EQ(decode_status.status().code(), absl::StatusCode::kInternal);
  EXPECT_THAT(
      decode_status.status().message(),
      ::testing::HasSubstr(
          "Invalid decode and sample result. The sampled token is negative."));
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     ErrorOnInvalidSampledTokenId_False) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  executor_settings.SetAdvancedSettings(AdvancedSettings{
      .error_on_invalid_sampled_token_id = false,
  });
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);

  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  EXPECT_OK(executor->Prefill(inputs));

  TestableLlmLiteRtCompiledModelExecutorStatic::SetSamplerForTest(
      executor.get(), std::make_unique<FakeInvalidTokenSampler>());

  ASSERT_OK_AND_ASSIGN(auto output_tokens, executor->Decode());
  ASSERT_EQ(output_tokens.size(), 1);
  ASSERT_EQ(output_tokens[0].size(), 1);
  EXPECT_EQ(output_tokens[0][0], 0);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest, ConstrainedDecodeTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);

  ExecutorInputs inputs;
  // Create a tensor buffer with 3 elements.
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  EXPECT_OK(executor->Prefill(inputs));

  {
    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 3);
  }

  ExecutorDecodeParams params;

  auto constraint = FakeConstraint({2, 3}, /*vocabulary_size=*/262144);
  ASSERT_OK_AND_ASSIGN(auto constrained_decoder,
                       ConstrainedDecoder::Create(&constraint, /*batch_size=*/1,
                                                  env, HwAccelerators::kCpu));
  params.SetConstrainedDecoder(constrained_decoder.get());

  {
    ASSERT_OK_AND_ASSIGN(auto output_tokens, executor->Decode(params));

    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 4);

    ASSERT_EQ(output_tokens.size(), 1);
    ASSERT_EQ(output_tokens[0].size(), 1);
    EXPECT_EQ(output_tokens[0][0], 2);
  }

  {
    ASSERT_OK_AND_ASSIGN(auto output_tokens, executor->Decode(params));

    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 5);

    ASSERT_EQ(output_tokens.size(), 1);
    ASSERT_EQ(output_tokens[0].size(), 1);
    EXPECT_EQ(output_tokens[0][0], 3);
  }
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest, DecodeLogitsTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);

  ExecutorInputs inputs;
  // Create a tensor buffer with 1 element.
  const std::vector<int> input_tokens = {1};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 1}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  EXPECT_OK(executor->Prefill(inputs));

  {
    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 1);
  }

  LITERT_ASSERT_OK_AND_ASSIGN(auto output_tokens,
                              CreateTensorBuffer<int>({1, 1}));

  {
    ASSERT_OK_AND_ASSIGN(auto output_logits, executor->DecodeLogits(inputs));

    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 2);

    auto output_logits_span = ReferTensorBufferAsSpan<float>(output_logits);
    EXPECT_TRUE(output_logits_span.HasValue());
  }
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest, UpdateExecutorSettingsTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetMaxNumTokens(kMaxNumTokens);

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           executor_settings, env, *model_resources));

  ASSERT_OK_AND_ASSIGN(
      auto new_executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::GPU));
  new_executor_settings.SetMaxNumTokens(kMaxNumTokens + 1);

  EXPECT_OK(executor->UpdateExecutorSettings(new_executor_settings));

  ASSERT_OK_AND_ASSIGN(auto updated_settings, executor->GetExecutorSettings());
  EXPECT_EQ(updated_settings.GetBackend(), Backend::GPU);
  EXPECT_EQ(updated_settings.GetMaxNumTokens(), kMaxNumTokens + 1);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     CreateExecutorClampsMaxNumTokensToModelLimit) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  auto executor_settings =
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU);
  ASSERT_OK(executor_settings);
  // Request more tokens than the static model supports (1024 > 128).
  executor_settings->SetMaxNumTokens(1024);

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorStatic::Create(
                           *executor_settings, env, *model_resources));

  ASSERT_OK_AND_ASSIGN(auto actual_settings, executor->GetExecutorSettings());
  EXPECT_EQ(actual_settings.GetMaxNumTokens(), 128);

  // Updating executor settings with an excessive token count should also clamp.
  auto new_executor_settings =
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU);
  ASSERT_OK(new_executor_settings);
  new_executor_settings->SetMaxNumTokens(2048);
  EXPECT_OK(executor->UpdateExecutorSettings(*new_executor_settings));

  ASSERT_OK_AND_ASSIGN(auto updated_settings, executor->GetExecutorSettings());
  EXPECT_EQ(updated_settings.GetMaxNumTokens(), 128);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest, CreateExecutorTest_WithCache) {
  auto cache_path = std::filesystem::path(::testing::TempDir()) /
                    absl::StrCat("cache-", std::rand());
  std::filesystem::remove_all(cache_path);
  absl::Cleanup remove_cache = [cache_path] {
    std::filesystem::remove_all(cache_path);
  };

  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(cache_path.string());
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  auto executor = LlmLiteRtCompiledModelExecutorStatic::Create(
      executor_settings, env, *model_resources);
  ASSERT_OK(executor);
  ASSERT_NE(*executor, nullptr);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     CreateExecutorTest_WithFileDescriptorCache) {
  auto cache_path =
      std::filesystem::path(::testing::TempDir()) /
      absl::StrCat(
          ::testing::UnitTest::GetInstance()->current_test_info()->name(),
          ".cache");
  std::error_code ec;
  std::filesystem::remove_all(cache_path, ec);
  ASSERT_FALSE(ec);
  {
    // Create an empty file - ScopedFile expects the file to exist.
    std::ofstream cache_file(cache_path.string());
  }
  absl::Cleanup remove_cache = [cache_path] {
    std::error_code ec;
    std::filesystem::remove_all(cache_path, ec);
  };
  ASSERT_OK_AND_ASSIGN(auto scoped_cache_file,
                       ScopedFile::OpenWritable(cache_path.string()));
  auto shared_scoped_cache_file =
      std::make_shared<ScopedFile>(std::move(scoped_cache_file));

  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestStaticModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetScopedCacheFile(shared_scoped_cache_file);
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  ::litert::lm::CpuConfig config;
  config.number_of_threads = kNumThreads;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  auto executor = LlmLiteRtCompiledModelExecutorStatic::Create(
      executor_settings, env, *model_resources);
  ASSERT_OK(executor);
  ASSERT_NE(*executor, nullptr);
}

// Decode batch size and vocab size of magic_test_decode_batch.tflite.
constexpr int kMaxDecodeBatchSize = 11;
constexpr int kVocabSize = 16000;

class TfLiteModelResources : public ModelResources {
 public:
  static absl::StatusOr<std::unique_ptr<TfLiteModelResources>> Create(
      const ModelAssets& model_assets, bool with_mtp_drafter = false) {
    LITERT_ASSIGN_OR_RETURN(auto path, model_assets.GetPath());
    LITERT_ASSIGN_OR_RETURN(auto model,
                            Model::CreateFromFile(std::string(path)));
    return absl::WrapUnique(
        new TfLiteModelResources(std::move(model), with_mtp_drafter));
  }

 private:
  explicit TfLiteModelResources(Model model, bool with_mtp_drafter = false)
      : model_(std::move(model)), with_mtp_drafter_(with_mtp_drafter) {}

 public:
  void set_with_mtp_drafter(bool with_mtp_drafter) {
    with_mtp_drafter_ = with_mtp_drafter;
  }

  void set_executor_metadata(proto::ExecutorMetadata executor_metadata) {
    executor_metadata_ = std::move(executor_metadata);
  }

  // ModelResources implementation:
  using ModelResources::HasTFLiteModel;

  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType model_type) override {
    return model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE ||
           (model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER &&
            with_mtp_drafter_);
  }

  absl::StatusOr<const Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    if (model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE) {
      return &model_;
    }
    if (model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER) {
      if (with_mtp_drafter_) {
        // Reuse the same model for testing MTP drafter creation
        return &model_;
      } else {
        return absl::NotFoundError("MTP Drafter model not found");
      }
    }
    return absl::UnimplementedError("Unsupported model type");
  }

  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return absl::UnimplementedError("GetTFLiteModelBuffer not implemented.");
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("GetTokenizer not implemented.");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("GetLlmMetadata not implemented.");
  }

  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    if (executor_metadata_.has_value()) {
      return &*executor_metadata_;
    }
    return absl::UnimplementedError("GetExecutorMetadata not implemented.");
  }

  std::optional<std::string> GetTFLiteModelBackendConstraint(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return std::nullopt;
  }

  std::optional<std::string> GetTFLiteModelPreferActivationType(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return std::nullopt;
  }

  absl::StatusOr<std::reference_wrapper<ScopedFile>> GetScopedFile() override {
    return absl::UnimplementedError("GetScopedFile not implemented.");
  }

  absl::StatusOr<std::pair<size_t, size_t>> GetWeightsSectionOffset(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return absl::UnimplementedError("GetWeightsSectionOffset not implemented.");
  }

  absl::StatusOr<FileRegion> GetTFLiteModelSectionFileRegion(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return absl::UnimplementedError(
        "GetTFLiteModelSectionFileRegion not implemented.");
  }

 private:
  Model model_;
  bool with_mtp_drafter_;
  std::optional<proto::ExecutorMetadata> executor_metadata_;
};

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     CreateExecutorTest_WithMtpDrafter) {
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/magic_test_decode_batch.tflite";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       LlmExecutorSettings::CreateDefault(model_assets));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       TfLiteModelResources::Create(model_assets,
                                                    /*with_mtp_drafter=*/true));
  ASSERT_OK_AND_ASSIGN(
      auto executor, LlmLiteRtCompiledModelExecutorStatic::Create(
                         std::move(executor_settings), env, *model_resources));
  EXPECT_TRUE(executor);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     Decode_ExplicitSpeculativeDecoding) {
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/magic_test_none.tflite";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       LlmExecutorSettings::CreateDefault(model_assets));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto model_resources, TfLiteModelResources::Create(
                                                 model_assets,
                                                 /*with_mtp_drafter=*/false));
  ASSERT_OK_AND_ASSIGN(
      auto executor, LlmLiteRtCompiledModelExecutorStatic::Create(
                         std::move(executor_settings), env, *model_resources));
  ASSERT_TRUE(executor);

  // Prefill 5 tokens.
  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 3, 4, 5};
  auto input_tokens_buffer =
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 5});
  ASSERT_TRUE(input_tokens_buffer);
  inputs.SetTextData(ExecutorTextData(std::move(*input_tokens_buffer)));
  ASSERT_OK(executor->Prefill(inputs));

  // Decode with the default (unset) speculative decoding mode succeeds.
  ASSERT_OK(executor->Decode());

  // Decode with SpeculativeDecodingMode::kOff succeeds.
  ExecutorDecodeParams decode_params_disabled;
  decode_params_disabled.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOff});
  ASSERT_OK(executor->Decode(decode_params_disabled));

  // Decode with SpeculativeDecodingMode::kOn attempts lazy load and fails
  // when model does not meet MTP requirements (e.g. embedding lookup).
  ExecutorDecodeParams decode_params_enabled;
  decode_params_enabled.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOn});
  EXPECT_THAT(executor->Decode(decode_params_enabled),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     Decode_MtpPrimedIsInvalidatedByNonMtpSteps) {
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/magic_test_none.tflite";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       LlmExecutorSettings::CreateDefault(model_assets));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto model_resources, TfLiteModelResources::Create(
                                                 model_assets,
                                                 /*with_mtp_drafter=*/false));
  ASSERT_OK_AND_ASSIGN(
      auto executor, LlmLiteRtCompiledModelExecutorStatic::Create(
                         std::move(executor_settings), env, *model_resources));
  ASSERT_TRUE(executor);
  EXPECT_FALSE(executor->mtp_primed_for_testing());

  // This model has no MTP drafter, so the flag never becomes true on its own.
  // Set it before each operation to check that the operation clears it.
  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 3, 4, 5};
  auto input_tokens_buffer =
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 5});
  ASSERT_TRUE(input_tokens_buffer);
  inputs.SetTextData(ExecutorTextData(std::move(*input_tokens_buffer)));
  executor->set_mtp_primed_for_testing(true);
  ASSERT_OK(executor->Prefill(inputs));
  EXPECT_FALSE(executor->mtp_primed_for_testing());

  // Plain decode.
  ExecutorDecodeParams decode_params_disabled;
  decode_params_disabled.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOff});
  executor->set_mtp_primed_for_testing(true);
  ASSERT_OK(executor->Decode(decode_params_disabled));
  EXPECT_FALSE(executor->mtp_primed_for_testing());

  // Failed MTP attempt.
  ExecutorDecodeParams decode_params_enabled;
  decode_params_enabled.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOn});
  executor->set_mtp_primed_for_testing(true);
  EXPECT_THAT(executor->Decode(decode_params_enabled),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_FALSE(executor->mtp_primed_for_testing());

  // Setting the unchanged step keeps the flag; a step change clears it.
  ASSERT_OK_AND_ASSIGN(int current_step, executor->GetCurrentStep());
  executor->set_mtp_primed_for_testing(true);
  ASSERT_OK(executor->SetCurrentStep(current_step));
  EXPECT_TRUE(executor->mtp_primed_for_testing());
  ASSERT_OK(executor->SetCurrentStep(3));
  EXPECT_FALSE(executor->mtp_primed_for_testing());

  // Reset.
  executor->set_mtp_primed_for_testing(true);
  ASSERT_OK(executor->Reset());
  EXPECT_FALSE(executor->mtp_primed_for_testing());

  // Switching to a session that shares the processed context (e.g. a clone of
  // the current one) installs its runtime state, even at the same step.
  ASSERT_OK_AND_ASSIGN(RuntimeState runtime_state, executor->GetRuntimeState());
  executor->set_mtp_primed_for_testing(true);
  ASSERT_OK(executor->UpdateRuntimeState(runtime_state));
  EXPECT_FALSE(executor->mtp_primed_for_testing());
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     Decode_AccumulatesExecutorStats) {
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/magic_test_none.tflite";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       LlmExecutorSettings::CreateDefault(model_assets));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto model_resources, TfLiteModelResources::Create(
                                                 model_assets,
                                                 /*with_mtp_drafter=*/false));
  ASSERT_OK_AND_ASSIGN(
      auto executor, LlmLiteRtCompiledModelExecutorStatic::Create(
                         std::move(executor_settings), env, *model_resources));
  ASSERT_TRUE(executor);
  EXPECT_FALSE(executor->GetExecutorStats().has_value());

  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 3, 4, 5};
  auto input_tokens_buffer =
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 5});
  ASSERT_TRUE(input_tokens_buffer);
  inputs.SetTextData(ExecutorTextData(std::move(*input_tokens_buffer)));
  ASSERT_OK(executor->Prefill(inputs));
  // Prefill records no decode stats.
  EXPECT_FALSE(executor->GetExecutorStats().has_value());

  ExecutorDecodeParams decode_params_disabled;
  decode_params_disabled.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOff});
  ASSERT_OK(executor->Decode(decode_params_disabled));
  ASSERT_OK(executor->Decode(decode_params_disabled));

  std::optional<ExecutorStats> stats = executor->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->module_name, kLlmModuleName);
  EXPECT_EQ(stats->plain_steps(), 2);
  EXPECT_EQ(stats->mtp_rounds(), 0);
  EXPECT_GE(stats->plain_step_time(), absl::ZeroDuration());

  // A failed MTP attempt (no drafter in this model) records nothing.
  ExecutorDecodeParams decode_params_enabled;
  decode_params_enabled.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOn});
  EXPECT_THAT(executor->Decode(decode_params_enabled),
              StatusIs(absl::StatusCode::kInternal));
  stats = executor->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->plain_steps(), 2);
  EXPECT_EQ(stats->mtp_rounds(), 0);

  executor->ResetExecutorStats();
  EXPECT_FALSE(executor->GetExecutorStats().has_value());

  // The stats are executor-wide, so Reset() (called when a session is
  // released) keeps them.
  ASSERT_OK(executor->Decode(decode_params_disabled));
  ASSERT_OK(executor->Reset());
  stats = executor->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->plain_steps(), 1);
  // `Decode(params)` decodes its logits internally; that is not also counted
  // as a logits step.
  EXPECT_EQ(stats->logits_steps(), 0);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     DecodeLogits_AccumulatesLogitsSteps) {
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/magic_test_none.tflite";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       LlmExecutorSettings::CreateDefault(model_assets));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto model_resources, TfLiteModelResources::Create(
                                                 model_assets,
                                                 /*with_mtp_drafter=*/false));
  ASSERT_OK_AND_ASSIGN(
      auto executor, LlmLiteRtCompiledModelExecutorStatic::Create(
                         std::move(executor_settings), env, *model_resources));
  ASSERT_TRUE(executor);

  const auto make_inputs = [](const std::vector<int>& tokens,
                              int sequence_length) -> ExecutorInputs {
    auto buffer = CopyToTensorBuffer<int>(absl::MakeConstSpan(tokens),
                                          {1, sequence_length});
    ExecutorInputs inputs;
    inputs.SetTextData(ExecutorTextData(std::move(*buffer)));
    return inputs;
  };
  ASSERT_OK(executor->Prefill(make_inputs({1, 2, 3, 4, 5}, 5)));

  ASSERT_OK_AND_ASSIGN(auto logits,
                       executor->DecodeLogits(make_inputs({6}, 1)));
  ASSERT_OK(
      executor->DecodeLogits(make_inputs({7}, 1), ExecutorDecodeParams()));
  ASSERT_OK(executor->Decode(make_inputs({8}, 1), logits));

  std::optional<ExecutorStats> stats = executor->GetExecutorStats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->logits_steps(), 3);
  EXPECT_GE(stats->logits_step_time(), absl::ZeroDuration());
  // Logits-only decodes exclude sampling and are kept out of the plain steps.
  EXPECT_EQ(stats->plain_steps(), 0);
  EXPECT_EQ(stats->mtp_rounds(), 0);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest, Decode_SpeculativeDecodingMode) {
  // No hermetic test model can run a full MTP round: lazily loading the
  // drafter fails with kInternal.
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/magic_test_none.tflite";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       LlmExecutorSettings::CreateDefault(model_assets));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto model_resources, TfLiteModelResources::Create(
                                                 model_assets,
                                                 /*with_mtp_drafter=*/false));
  ASSERT_OK_AND_ASSIGN(
      auto executor, LlmLiteRtCompiledModelExecutorStatic::Create(
                         std::move(executor_settings), env, *model_resources));
  ASSERT_TRUE(executor);

  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 3, 4, 5};
  auto input_tokens_buffer =
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 5});
  ASSERT_TRUE(input_tokens_buffer);
  inputs.SetTextData(ExecutorTextData(std::move(*input_tokens_buffer)));
  ASSERT_OK(executor->Prefill(inputs));

  // kOff never loads the drafter.
  ExecutorDecodeParams disabled;
  disabled.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOff});
  ASSERT_OK(executor->Decode(disabled));

  // Without a loadable drafter, kAdaptive is best effort: it decodes plainly
  // instead of failing, and never creates the gating policy.
  ExecutorDecodeParams adaptive;
  adaptive.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kAdaptive});
  ASSERT_OK(executor->Decode(adaptive));
  EXPECT_EQ(executor->mtp_gating_policy_for_testing(), nullptr);
  // Later adaptive steps keep decoding plainly.
  ASSERT_OK(executor->Decode(adaptive));
  EXPECT_EQ(executor->mtp_gating_policy_for_testing(), nullptr);
  EXPECT_FALSE(executor->mtp_primed_for_testing());

  // kOn requires the drafter and surfaces the load failure.
  ExecutorDecodeParams always;
  always.SetSpeculativeDecodingConfig({.mode = SpeculativeDecodingMode::kOn});
  EXPECT_THAT(executor->Decode(always), StatusIs(absl::StatusCode::kInternal));
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     Decode_WithoutDrafterSkipsVerifierSamplerConfig) {
  // Without an MTP drafter, keeping the verifier sampler in sync with the
  // session sampler must not affect plain decoding (the verifier is only
  // configured once a drafter exists).
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/magic_test_none.tflite";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       LlmExecutorSettings::CreateDefault(model_assets));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto model_resources, TfLiteModelResources::Create(
                                                 model_assets,
                                                 /*with_mtp_drafter=*/false));
  ASSERT_OK_AND_ASSIGN(
      auto executor, LlmLiteRtCompiledModelExecutorStatic::Create(
                         std::move(executor_settings), env, *model_resources));
  ASSERT_TRUE(executor);

  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 3, 4, 5};
  auto input_tokens_buffer =
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 5});
  ASSERT_TRUE(input_tokens_buffer);
  inputs.SetTextData(ExecutorTextData(std::move(*input_tokens_buffer)));
  ASSERT_OK(executor->Prefill(inputs));
  ASSERT_OK(executor->Decode());
  ExecutorDecodeParams disabled;
  disabled.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOff});
  ASSERT_OK(executor->Decode(disabled));
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest, MultipleOutput_Decode) {
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/magic_test_decode_batch.tflite";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       LlmExecutorSettings::CreateDefault(model_assets));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       TfLiteModelResources::Create(model_assets));

  ASSERT_OK_AND_ASSIGN(
      auto executor, LlmLiteRtCompiledModelExecutorStatic::Create(
                         std::move(executor_settings), env, *model_resources));
  ASSERT_OK_AND_ASSIGN(int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 0);

  // Prefill 5 tokens.
  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 3, 4, 5};
  auto input_tokens_buffer =
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 5});
  EXPECT_TRUE(input_tokens_buffer);
  inputs.SetTextData(ExecutorTextData(std::move(*input_tokens_buffer)));
  EXPECT_OK(executor->Prefill(inputs));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 5);
  auto step_and_token =
      executor->processed_tokens_for_testing().GetNextUnprocessedToken();
  EXPECT_EQ(step_and_token.step, 4);
  EXPECT_EQ(step_and_token.token.size(), 1);
  EXPECT_EQ(step_and_token.token[0]->id(), 5);

  // Decode 20 tokens.
  constexpr int kDecodeSteps = 20;
  for (int i = 0; i < kDecodeSteps; ++i) {
    ASSERT_OK_AND_ASSIGN(auto output_tokens, executor->Decode());
    EXPECT_EQ(output_tokens.size(), kMaxDecodeBatchSize);
    // All tokens should be the same since sampling is strict.
    for (int j = 1; j < kMaxDecodeBatchSize; ++j) {
      EXPECT_EQ(output_tokens[0][0], output_tokens[j][0]);
    }
  }
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 5 + kDecodeSteps);
  step_and_token =
      executor->processed_tokens_for_testing().GetNextUnprocessedToken();
  EXPECT_EQ(step_and_token.step, 4 + kDecodeSteps);
  EXPECT_EQ(step_and_token.token.size(), kMaxDecodeBatchSize);
  // All tokens should be the same since sampling is strict.
  for (int i = 1; i < kMaxDecodeBatchSize; ++i) {
    EXPECT_EQ(step_and_token.token[0]->id(), step_and_token.token[i]->id());
  }

  // Prefill once again, and see the token candidate is reduced one.
  ExecutorInputs inputs_next;
  input_tokens_buffer =
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens).first(1), {1, 1});
  EXPECT_TRUE(input_tokens_buffer);
  inputs_next.SetTextData(ExecutorTextData(std::move(*input_tokens_buffer)));
  EXPECT_OK(executor->Prefill(inputs_next));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 5 + kDecodeSteps + 1);
  step_and_token =
      executor->processed_tokens_for_testing().GetNextUnprocessedToken();
  EXPECT_EQ(step_and_token.step, 4 + kDecodeSteps + 1);
  EXPECT_EQ(step_and_token.token.size(), 1);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     MultipleOutput_DecodeLogits_EmptyInputs) {
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/magic_test_decode_batch.tflite";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       LlmExecutorSettings::CreateDefault(model_assets));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       TfLiteModelResources::Create(model_assets));
  ASSERT_OK_AND_ASSIGN(
      auto executor, LlmLiteRtCompiledModelExecutorStatic::Create(
                         std::move(executor_settings), env, *model_resources));
  ASSERT_NE(executor, nullptr);
  ASSERT_OK_AND_ASSIGN(int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 0);

  // Prefill 5 tokens.
  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 3, 4, 5};
  auto input_tokens_buffer =
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 5});
  inputs.SetTextData(ExecutorTextData(std::move(*input_tokens_buffer)));
  EXPECT_OK(executor->Prefill(inputs));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 5);
  auto step_and_token =
      executor->processed_tokens_for_testing().GetNextUnprocessedToken();
  EXPECT_EQ(step_and_token.step, 4);
  EXPECT_EQ(step_and_token.token.size(), 1);
  EXPECT_EQ(step_and_token.token[0]->id(), 5);

  // Decode 20 tokens.
  constexpr int kDecodeSteps = 20;
  ExecutorInputs decode_inputs;
  for (int i = 0; i < kDecodeSteps; ++i) {
    ASSERT_OK_AND_ASSIGN(auto logits, executor->DecodeLogits(decode_inputs));
    auto logits_type = logits.TensorType();
    EXPECT_TRUE(logits_type);
    EXPECT_EQ(logits_type->ElementType(), ElementType::Float32);
    EXPECT_EQ(logits_type->Layout().Dimensions(),
              Dimensions({kMaxDecodeBatchSize, 1, kVocabSize}));
    auto logits_span = ReferTensorBufferAsSpan<float>(logits);
    EXPECT_TRUE(logits_span);
    EXPECT_EQ(logits_span->size(), kMaxDecodeBatchSize * kVocabSize);
    // Check the first logit of the first candidate vs the first logit of the
    // last candidate. They are the same only for first decode step.
    if (i == 0) {
      EXPECT_EQ(logits_span->at(0),
                logits_span->at((kMaxDecodeBatchSize - 1) * kVocabSize));
    } else if (logits_span->at(0) != -std::numeric_limits<float>::infinity() &&
               logits_span->at(0) != std::numeric_limits<float>::infinity()) {
      EXPECT_NE(logits_span->at(0),
                logits_span->at((kMaxDecodeBatchSize - 1) * kVocabSize));
    }

    // Prepare for next decode.
    std::vector<int> decode_input_tokens{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    input_tokens_buffer = CopyToTensorBuffer<int>(
        absl::MakeSpan(decode_input_tokens), {kMaxDecodeBatchSize, 1});
    EXPECT_TRUE(input_tokens_buffer);
    decode_inputs.SetTextData(
        ExecutorTextData(std::move(*input_tokens_buffer)));
  }
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  // First pending tokens were processed.
  EXPECT_EQ(step, 5 + kDecodeSteps);
  step_and_token =
      executor->processed_tokens_for_testing().GetNextUnprocessedToken();
  EXPECT_EQ(step_and_token.step, 4 + kDecodeSteps);
  // No pending input token left with DecodeLogits.
  EXPECT_TRUE(step_and_token.token.empty());

  // Prefill once again, and see the token candidate is reduced one.
  ExecutorInputs inputs_next;
  input_tokens_buffer =
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens).first(1), {1, 1});
  inputs_next.SetTextData(ExecutorTextData(std::move(*input_tokens_buffer)));
  EXPECT_OK(executor->Prefill(inputs_next));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 5 + kDecodeSteps + 1);
  step_and_token =
      executor->processed_tokens_for_testing().GetNextUnprocessedToken();
  EXPECT_EQ(step_and_token.step, 4 + kDecodeSteps);
  // The prefilled token is added as pending input token.
  EXPECT_EQ(step_and_token.token.size(), 1);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     MultipleOutput_DecodeLogits_ValidInputs) {
  const std::filesystem::path model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/magic_test_decode_batch.tflite";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       LlmExecutorSettings::CreateDefault(model_assets));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN(auto model_resources,
                       TfLiteModelResources::Create(model_assets));
  ASSERT_OK_AND_ASSIGN(
      auto executor, LlmLiteRtCompiledModelExecutorStatic::Create(
                         std::move(executor_settings), env, *model_resources));
  ASSERT_NE(executor, nullptr);
  ASSERT_OK_AND_ASSIGN(int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 0);

  // Prefill 5 tokens.
  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 3, 4, 5};
  auto input_tokens_buffer =
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 5});
  inputs.SetTextData(ExecutorTextData(std::move(*input_tokens_buffer)));
  EXPECT_OK(executor->Prefill(inputs));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 5);
  auto step_and_token =
      executor->processed_tokens_for_testing().GetNextUnprocessedToken();
  EXPECT_EQ(step_and_token.step, 4);
  EXPECT_EQ(step_and_token.token.size(), 1);
  EXPECT_EQ(step_and_token.token[0]->id(), 5);

  // Decode 20 tokens.
  constexpr int kDecodeSteps = 20;
  ExecutorInputs decode_inputs;
  const std::vector<int> decode_input_tokens{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  input_tokens_buffer = CopyToTensorBuffer<int>(
      absl::MakeSpan(decode_input_tokens), {kMaxDecodeBatchSize, 1});
  EXPECT_TRUE(input_tokens_buffer);
  decode_inputs.SetTextData(ExecutorTextData(std::move(*input_tokens_buffer)));
  for (int i = 0; i < kDecodeSteps; ++i) {
    ASSERT_OK_AND_ASSIGN(auto logits, executor->DecodeLogits(decode_inputs));
    auto logits_type = logits.TensorType();
    EXPECT_TRUE(logits_type);
    EXPECT_EQ(logits_type->ElementType(), ElementType::Float32);
    EXPECT_EQ(logits_type->Layout().Dimensions(),
              Dimensions({kMaxDecodeBatchSize, 1, kVocabSize}));
    auto logits_span = ReferTensorBufferAsSpan<float>(logits);
    EXPECT_TRUE(logits_span);
    EXPECT_EQ(logits_span->size(), kMaxDecodeBatchSize * kVocabSize);
    // Check the first logit of the first candidate vs the first logit of the
    // last candidate. They are different for all decode steps.
    if (logits_span->at(0) != -std::numeric_limits<float>::infinity() &&
        logits_span->at(0) != std::numeric_limits<float>::infinity()) {
      EXPECT_NE(logits_span->at(0),
                logits_span->at((kMaxDecodeBatchSize - 1) * kVocabSize));
    }
  }
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  // First pending tokens were ignored.
  EXPECT_EQ(step, 5 + kDecodeSteps);
  step_and_token =
      executor->processed_tokens_for_testing().GetNextUnprocessedToken();
  EXPECT_EQ(step_and_token.step, 4 + kDecodeSteps);
  // No pending input token left with DecodeLogits.
  EXPECT_TRUE(step_and_token.token.empty());

  // Prefill once again, and see the token candidate is reduced one.
  ExecutorInputs inputs_next;
  input_tokens_buffer =
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens).first(1), {1, 1});
  inputs_next.SetTextData(ExecutorTextData(std::move(*input_tokens_buffer)));
  EXPECT_OK(executor->Prefill(inputs_next));
  ASSERT_OK_AND_ASSIGN(step, executor->GetCurrentStep());
  EXPECT_EQ(step, 5 + kDecodeSteps + 1);
  step_and_token =
      executor->processed_tokens_for_testing().GetNextUnprocessedToken();
  EXPECT_EQ(step_and_token.step, 4 + kDecodeSteps);
  // The prefilled token is added as pending input token.
  EXPECT_EQ(step_and_token.token.size(), 1);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     RollBackProcessedTokensWithZeroTokenIdTest) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  ASSERT_OK_AND_ASSIGN((auto [model_resources, executor]),
                       CreateStaticCpuExecutor(env, kTestStaticModelPath));

  // Prefill {1, 0, 3, 4}, then rewind to step 2 where token at
  // `current_step - 1` is valid vocabulary token ID 0 (not a negative
  // multimodal sentinel token).
  ASSERT_OK(executor->Prefill(MakeTextInputs({1, 0, 3, 4})));
  ASSERT_OK(executor->SetCurrentStep(2));

  std::vector<int> captured_first_two_tokens;
  executor->UpdatePreGraphRunCallback(
      [&](absl::string_view signature_name, int current_step,
          absl::flat_hash_map<absl::string_view, TensorBuffer>&
              tensor_buffers) {
        if (signature_name == "decode") return;
        auto tok_it = tensor_buffers.find("tokens");
        if (tok_it == tensor_buffers.end()) {
          tok_it = tensor_buffers.find("token_ids");
        }
        ASSERT_NE(tok_it, tensor_buffers.end());
        auto tok_span = ReferTensorBufferAsSpan<int32_t>(tok_it->second);
        ASSERT_TRUE(tok_span);
        ASSERT_GE(tok_span->size(), 2);
        captured_first_two_tokens = {(*tok_span)[0], (*tok_span)[1]};
      });

  // Subsequent prefill of {5, 6} must roll back processed tokens so token 0
  // becomes the pending input token at step 1, prefilling {0, 5} into the
  // compiled model and leaving token 6 pending at step 3.
  ASSERT_OK(executor->Prefill(MakeTextInputs({5, 6})));
  ASSERT_OK_AND_ASSIGN(int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 4);
  EXPECT_THAT(captured_first_two_tokens, ::testing::ElementsAre(0, 5));
  auto step_and_token =
      executor->processed_tokens_for_testing().GetNextUnprocessedToken();
  EXPECT_EQ(step_and_token.step, 3);
  ASSERT_EQ(step_and_token.token.size(), 1);
  EXPECT_EQ(step_and_token.token[0]->id(), 6);
}

// Fills the tensor buffer `name` in `tensor_buffers` with `value`.
void FillTensorBuffer(
    absl::flat_hash_map<absl::string_view, TensorBuffer>& tensor_buffers,
    absl::string_view name, uint8_t value) {
  ASSERT_TRUE(tensor_buffers.contains(name)) << name;
  TensorBuffer& buffer = tensor_buffers[name];
  LITERT_ASSERT_OK_AND_ASSIGN(size_t size, buffer.PackedSize());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto lock_and_addr,
      TensorBufferScopedLock::Create(buffer, TensorBuffer::LockMode::kWrite));
  std::memset(lock_and_addr.second, value, size);
}

// Copies the contents of the tensor buffer `name` in `tensor_buffers` into
// `contents`.
void CopyTensorBufferContents(
    absl::flat_hash_map<absl::string_view, TensorBuffer>& tensor_buffers,
    absl::string_view name, std::vector<uint8_t>& contents) {
  ASSERT_TRUE(tensor_buffers.contains(name)) << name;
  TensorBuffer& buffer = tensor_buffers[name];
  LITERT_ASSERT_OK_AND_ASSIGN(size_t size, buffer.PackedSize());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto lock_and_addr,
      TensorBufferScopedLock::Create(buffer, TensorBuffer::LockMode::kRead));
  const auto* data = static_cast<const uint8_t*>(lock_and_addr.second);
  contents.assign(data, data + size);
}

// Tests that a new sequence (Reset(), a new context, or a rewind to step 0)
// starts from zeroed linear attention state buffers while keeping KV cache
// buffers untouched. The magic test models have one layer of KV cache:
// kv_cache_k_0 is [1, batch, context_length, 64] and kv_cache_v_0 is
// [1, batch, 64, context_length]. Most tests declare kv_cache_k_0 as a linear
// attention state in the executor metadata. They check the contents of the
// state buffers when the prefill graph runs.
class LlmLiteRtCompiledModelExecutorLinearAttentionTest
    : public ::testing::Test {
 protected:
  static constexpr absl::string_view kKeyCacheName = "kv_cache_k_0";
  static constexpr absl::string_view kValueCacheName = "kv_cache_v_0";

  void CreateExecutor(absl::string_view model_file,
                      bool with_linear_attention_state) {
    const std::filesystem::path model_path =
        std::filesystem::path(::testing::SrcDir()) /
        absl::StrCat("litert_lm/runtime/testdata/", model_file);
    ASSERT_OK_AND_ASSIGN(auto model_assets,
                         ModelAssets::Create(model_path.string()));
    ASSERT_OK_AND_ASSIGN(auto executor_settings,
                         LlmExecutorSettings::CreateDefault(model_assets));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto env, Environment::Create(std::vector<Environment::Option>()));
    env_ = std::move(env);
    ASSERT_OK_AND_ASSIGN(resources_,
                         TfLiteModelResources::Create(model_assets));
    if (with_linear_attention_state) {
      proto::ExecutorMetadata executor_metadata;
      AddStateBuffer(kKeyCacheName, proto::StateBuffer::TYPE_LINEAR_ATTENTION,
                     executor_metadata);
      AddStateBuffer(kValueCacheName,
                     proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE,
                     executor_metadata)
          ->set_sequence_axis(3);
      resources_->set_executor_metadata(std::move(executor_metadata));
    }
    ASSERT_OK_AND_ASSIGN(executor_,
                         LlmLiteRtCompiledModelExecutorStatic::Create(
                             std::move(executor_settings), *env_, *resources_));
  }

  // Prefills five tokens.
  absl::Status Prefill() {
    const std::vector<int> input_tokens = {1, 2, 3, 4, 5};
    LITERT_ASSIGN_OR_RETURN(
        auto input_tokens_buffer,
        CopyToTensorBuffer<int>(absl::MakeConstSpan(input_tokens), {1, 5}));
    ExecutorInputs inputs;
    inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));
    return executor_->Prefill(inputs);
  }

  // Fills the state buffers with a non-zero value before each graph run, to
  // stand in for the state left by the tokens processed before.
  void FillStateBuffersBeforeEachGraphRun() {
    executor_->UpdatePreGraphRunCallback(
        [](absl::string_view /*signature_name*/, int /*current_step*/,
           absl::flat_hash_map<absl::string_view, TensorBuffer>&
               tensor_buffers) {
          FillTensorBuffer(tensor_buffers, kKeyCacheName, 7);
          FillTensorBuffer(tensor_buffers, kValueCacheName, 7);
        });
  }

  // Copies the contents of the state buffers into `key_cache_` and
  // `value_cache_` before each graph run.
  void RecordStateBuffersBeforeEachGraphRun() {
    executor_->UpdatePreGraphRunCallback(
        [this](absl::string_view /*signature_name*/, int /*current_step*/,
               absl::flat_hash_map<absl::string_view, TensorBuffer>&
                   tensor_buffers) {
          CopyTensorBufferContents(tensor_buffers, kKeyCacheName, key_cache_);
          CopyTensorBufferContents(tensor_buffers, kValueCacheName,
                                   value_cache_);
        });
  }

  std::optional<Environment> env_;
  std::unique_ptr<TfLiteModelResources> resources_;
  std::unique_ptr<LlmLiteRtCompiledModelExecutorStatic> executor_;
  std::vector<uint8_t> key_cache_;
  std::vector<uint8_t> value_cache_;

 private:
  // Adds the tensor `name` of the prefill and decode signatures as a state
  // buffer of `type`.
  static proto::StateBuffer* AddStateBuffer(
      absl::string_view name, proto::StateBuffer::Type type,
      proto::ExecutorMetadata& executor_metadata) {
    proto::StateBuffer* state_buffer =
        executor_metadata.mutable_llm_executor_metadata()->add_state_buffers();
    const std::string tensor_name(name);
    state_buffer->set_prefill_input_name(tensor_name);
    state_buffer->set_prefill_output_name(tensor_name);
    state_buffer->set_decode_input_name(tensor_name);
    state_buffer->set_decode_output_name(tensor_name);
    state_buffer->set_type(type);
    return state_buffer;
  }
};

TEST_F(LlmLiteRtCompiledModelExecutorLinearAttentionTest,
       PrefillAfterResetStartsFromZeroState) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor("magic_test_none.tflite",
                                         /*with_linear_attention_state=*/true));
  FillStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());
  ASSERT_OK(executor_->Decode());

  ASSERT_OK(executor_->Reset());
  RecordStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());

  EXPECT_THAT(key_cache_, Each(0));
  EXPECT_THAT(value_cache_, Contains(Ne(0)));
}

TEST_F(LlmLiteRtCompiledModelExecutorLinearAttentionTest,
       PrefillInNewContextStartsFromZeroState) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor("magic_test_none.tflite",
                                         /*with_linear_attention_state=*/true));
  FillStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());
  ASSERT_OK(executor_->Decode());

  // A new conversation on a shared engine restores a new context at step 0.
  ASSERT_OK_AND_ASSIGN(
      auto context,
      executor_->CreateNewContext(/*lora_id=*/std::nullopt, RuntimeConfig()));
  ASSERT_OK(executor_->RestoreContext(std::move(context)));
  RecordStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());

  EXPECT_THAT(key_cache_, Each(0));
  EXPECT_THAT(value_cache_, Contains(Ne(0)));
}

TEST_F(LlmLiteRtCompiledModelExecutorLinearAttentionTest,
       RestoreContextAtStepZeroStartsFromZeroState) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor("magic_test_none.tflite",
                                         /*with_linear_attention_state=*/true));
  // A context saved before its first prefill is at step 0.
  ASSERT_OK_AND_ASSIGN(auto context, executor_->CloneContext());
  ASSERT_EQ(context->runtime_state().current_step, 0);
  FillStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());
  ASSERT_OK(executor_->Decode());

  // The state buffers belong to the executor and still hold the sequence that
  // just ran; restoring the context at step 0 must not continue from it.
  ASSERT_OK(executor_->RestoreContext(std::move(context)));
  RecordStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());

  EXPECT_THAT(key_cache_, Each(0));
  EXPECT_THAT(value_cache_, Contains(Ne(0)));
}

TEST_F(LlmLiteRtCompiledModelExecutorLinearAttentionTest,
       PrefillAfterRewindToStepZeroStartsFromZeroState) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor("magic_test_none.tflite",
                                         /*with_linear_attention_state=*/true));
  FillStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());
  ASSERT_OK(executor_->Decode());

  ASSERT_OK(executor_->SetCurrentStep(0));
  RecordStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());

  EXPECT_THAT(key_cache_, Each(0));
  EXPECT_THAT(value_cache_, Contains(Ne(0)));
}

TEST_F(LlmLiteRtCompiledModelExecutorLinearAttentionTest,
       PrefillAtNonZeroStepKeepsLinearAttentionState) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor("magic_test_none.tflite",
                                         /*with_linear_attention_state=*/true));
  FillStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());
  ASSERT_OK_AND_ASSIGN(int current_step, executor_->GetCurrentStep());
  ASSERT_EQ(current_step, 5);

  RecordStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());

  EXPECT_THAT(key_cache_, Contains(Ne(0)));
}

TEST_F(LlmLiteRtCompiledModelExecutorLinearAttentionTest,
       PrefillAfterResetKeepsKvCacheWithoutLinearAttentionState) {
  ASSERT_NO_FATAL_FAILURE(
      CreateExecutor("magic_test_none.tflite",
                     /*with_linear_attention_state=*/false));
  FillStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());
  ASSERT_OK(executor_->Decode());

  ASSERT_OK(executor_->Reset());
  RecordStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());

  EXPECT_THAT(key_cache_, Contains(Ne(0)));
  EXPECT_THAT(value_cache_, Contains(Ne(0)));
}

TEST_F(LlmLiteRtCompiledModelExecutorLinearAttentionTest,
       PrefillAfterResetStartsFromZeroStateWithDecodeBatch) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor("magic_test_decode_batch.tflite",
                                         /*with_linear_attention_state=*/true));
  FillStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());
  // Decode runs on the decode state, with one batch entry per output head.
  ASSERT_OK_AND_ASSIGN(auto output_tokens, executor_->Decode());
  ASSERT_EQ(output_tokens.size(), kMaxDecodeBatchSize);

  ASSERT_OK(executor_->Reset());
  RecordStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());

  EXPECT_THAT(key_cache_, Each(0));
  EXPECT_THAT(value_cache_, Contains(Ne(0)));
}

TEST_F(LlmLiteRtCompiledModelExecutorLinearAttentionTest,
       PrefillAfterRestoreContextAtStepZeroWithDecodeBatch) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor("magic_test_decode_batch.tflite",
                                         /*with_linear_attention_state=*/true));
  FillStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());
  // Decode runs on the decode state, with one batch entry per output head.
  ASSERT_OK_AND_ASSIGN(auto output_tokens, executor_->Decode());
  ASSERT_EQ(output_tokens.size(), kMaxDecodeBatchSize);

  // Restoring a step-0 context with output_heads > 1 resets both state_ and
  // decode_state_ and triggers SelectAndCopyFrom(*decode_state_, 0) on the next
  // Prefill(), verifying decode_state_ itself had its linear-attention buffer
  // zeroed while keeping KV caches intact.
  RuntimeConfig runtime_config;
  runtime_config.output_heads = kMaxDecodeBatchSize;
  ASSERT_OK_AND_ASSIGN(
      auto context,
      executor_->CreateNewContext(/*lora_id=*/std::nullopt, runtime_config));
  ASSERT_OK(executor_->RestoreContext(std::move(context)));
  RecordStateBuffersBeforeEachGraphRun();
  ASSERT_OK(Prefill());

  EXPECT_THAT(key_cache_, Each(0));
  EXPECT_THAT(value_cache_, Contains(Ne(0)));
}

absl::StatusOr<
    std::pair<std::unique_ptr<ModelResources>,
              std::unique_ptr<LlmLiteRtCompiledModelExecutorDynamic>>>
CreateDynamicExecutor(Environment& env, absl::string_view model_path,
                      uint32_t kv_increment_size = 8,
                      int prefill_chunk_size = -1) {
  auto path = std::filesystem::path(::testing::SrcDir()) / model_path;
  ABSL_ASSIGN_OR_RETURN(auto model_resources,
                        CreateExecutorModelResourcesLitertLm(path.string()));
  ABSL_ASSIGN_OR_RETURN(auto model_assets, ModelAssets::Create(path.string()));
  ABSL_ASSIGN_OR_RETURN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  CpuConfig config;
  config.number_of_threads = kNumThreads;
  config.kv_increment_size = kv_increment_size;
  config.prefill_chunk_size = prefill_chunk_size;
  executor_settings.SetBackendConfig(config);
  ABSL_ASSIGN_OR_RETURN(auto executor,
                        LlmLiteRtCompiledModelExecutorDynamic::Create(
                            executor_settings, env, *model_resources));
  return std::make_pair(std::move(model_resources), std::move(executor));
}

TEST(LlmLiteRtCompiledModelExecutorDynamicTest, RejectsFp32AccumOnGpu) {
  auto path =
      std::filesystem::path(::testing::SrcDir()) / kTestDynamicModelPath;
  ASSERT_OK_AND_ASSIGN(auto resources,
                       CreateExecutorModelResourcesLitertLm(path.string()));
  ASSERT_OK_AND_ASSIGN(auto assets, ModelAssets::Create(path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto settings, LlmExecutorSettings::CreateDefault(assets, Backend::GPU));
  ASSERT_OK(settings.ApplyActivationPreference("fp16_fp32_accum"));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  auto unsupported = StatusIs(absl::StatusCode::kUnimplemented,
                              ::testing::HasSubstr("fp16_fp32_accum"));
  EXPECT_THAT(
      LlmLiteRtCompiledModelExecutorDynamic::Create(settings, env, *resources),
      unsupported);
  ASSERT_OK_AND_ASSIGN(auto bytes,
                       resources->GetTFLiteModelBuffer(
                           proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled,
      CompiledModel::Create(
          env,
          BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(bytes.data()),
                             bytes.size()),
          HwAccelerators::kCpu));
  EXPECT_THAT(
      LlmLiteRtCompiledModelExecutorDynamic::Create(
          settings, env, std::make_unique<CompiledModel>(std::move(compiled)),
          resources.get()),
      unsupported);
}

// ModelResourcesLitertLm that reports a TFLiteWeights section for the model,
// with configurable GetWeightsSectionOffset() and GetScopedFile() results, so
// that SetExternalWeightOptions() takes its external weights path. The
// by-name GetTFLiteModelBuffer() returns UNIMPLEMENTED so that external weight
// resolution falls back to the model's own "tflite_weights" group.
class ExternalWeightsModelResources : public ModelResourcesLitertLm {
 public:
  static absl::StatusOr<std::unique_ptr<ExternalWeightsModelResources>> Create(
      absl::string_view model_path) {
    ABSL_ASSIGN_OR_RETURN(auto scoped_file, ScopedFile::Open(model_path));
    ABSL_ASSIGN_OR_RETURN(auto loader,
                          LitertLmLoader::Create(std::move(scoped_file)));
    return absl::WrapUnique(
        new ExternalWeightsModelResources(std::move(loader)));
  }

  void set_weights_section_offset(
      absl::StatusOr<std::pair<size_t, size_t>> weights_section_offset) {
    weights_section_offset_ = std::move(weights_section_offset);
  }

  void set_scoped_file_status(absl::Status scoped_file_status) {
    scoped_file_status_ = std::move(scoped_file_status);
  }

  int get_scoped_file_call_count() const { return get_scoped_file_call_count_; }

  using ModelResourcesLitertLm::GetTFLiteModelBuffer;
  using ModelResourcesLitertLm::GetWeightsSectionOffset;

  // ModelResourcesLitertLm forwards the enum overload to the by-name one, so
  // call the base implementation directly to keep serving the real model
  // buffer, e.g. for the SDPA op detection in CreateCompilationOptions().
  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    return ModelResourcesLitertLm::GetTFLiteModelBuffer(
        TfLiteModelTypeToWireString(model_type));
  }

  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      absl::string_view model_type_str) override {
    return absl::UnimplementedError("GetTFLiteModelBuffer not implemented.");
  }

  absl::StatusOr<std::reference_wrapper<ScopedFile>> GetScopedFile() override {
    ++get_scoped_file_call_count_;
    if (!scoped_file_status_.ok()) {
      return scoped_file_status_;
    }
    return ModelResourcesLitertLm::GetScopedFile();
  }

  absl::StatusOr<std::pair<size_t, size_t>> GetWeightsSectionOffset(
      absl::string_view model_type_str) override {
    return weights_section_offset_;
  }

 private:
  explicit ExternalWeightsModelResources(
      std::unique_ptr<LitertLmLoader> litert_lm_loader)
      : ModelResourcesLitertLm(std::move(litert_lm_loader),
                               /*enable_file_backed_model_loading=*/false) {}

  absl::StatusOr<std::pair<size_t, size_t>> weights_section_offset_ =
      absl::NotFoundError("No TFLiteWeights section.");
  absl::Status scoped_file_status_;
  int get_scoped_file_call_count_ = 0;
};

// Creates CPU executor settings for the dynamic test model at `model_path`.
absl::StatusOr<LlmExecutorSettings> CreateDynamicExecutorSettings(
    const std::filesystem::path& model_path) {
  ABSL_ASSIGN_OR_RETURN(auto model_assets,
                        ModelAssets::Create(model_path.string()));
  ABSL_ASSIGN_OR_RETURN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  CpuConfig config;
  config.number_of_threads = kNumThreads;
  config.kv_increment_size = 8;
  config.prefill_chunk_size = -1;
  executor_settings.SetBackendConfig(config);
  return executor_settings;
}

TEST(LlmLiteRtCompiledModelExecutorDynamicTest,
     CreateExecutorTest_BindsExternalWeights) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestDynamicModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      ExternalWeightsModelResources::Create(model_path.string()));
  // The test model references no external buffers, so any section in the file
  // is accepted.
  model_resources->set_weights_section_offset(std::make_pair(0, 16));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       CreateDynamicExecutorSettings(model_path));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  ASSERT_OK_AND_ASSIGN(auto executor,
                       LlmLiteRtCompiledModelExecutorDynamic::Create(
                           executor_settings, env, *model_resources));
  ASSERT_NE(executor, nullptr);
  // The external weights file is fetched only to bind the TFLiteWeights
  // section to the compilation options.
  EXPECT_EQ(model_resources->get_scoped_file_call_count(), 1);
  EXPECT_OK(executor->Prefill(MakeTextInputs({1, 2, 0})));
}

TEST(LlmLiteRtCompiledModelExecutorDynamicTest,
     CreateExecutorTest_ExternalWeightsSectionErrorIsPropagated) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestDynamicModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      ExternalWeightsModelResources::Create(model_path.string()));
  model_resources->set_weights_section_offset(
      absl::DataLossError("Invalid TFLiteWeights section."));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       CreateDynamicExecutorSettings(model_path));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  EXPECT_THAT(LlmLiteRtCompiledModelExecutorDynamic::Create(
                  executor_settings, env, *model_resources),
              StatusIs(absl::StatusCode::kDataLoss,
                       HasSubstr("Invalid TFLiteWeights section.")));
  EXPECT_EQ(model_resources->get_scoped_file_call_count(), 0);
}

TEST(LlmLiteRtCompiledModelExecutorDynamicTest,
     CreateExecutorTest_ExternalWeightsScopedFileErrorIsPropagated) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestDynamicModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      ExternalWeightsModelResources::Create(model_path.string()));
  model_resources->set_weights_section_offset(std::make_pair(0, 16));
  model_resources->set_scoped_file_status(
      absl::NotFoundError("Failed to open tflite_weights."));
  ASSERT_OK_AND_ASSIGN(auto executor_settings,
                       CreateDynamicExecutorSettings(model_path));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  // NOT_FOUND round-trips through the LiteRT status in LITERT_ASSIGN_OR_RETURN.
  EXPECT_THAT(LlmLiteRtCompiledModelExecutorDynamic::Create(
                  executor_settings, env, *model_resources),
              StatusIs(absl::StatusCode::kNotFound,
                       HasSubstr("Failed to open tflite_weights.")));
  EXPECT_EQ(model_resources->get_scoped_file_call_count(), 1);
}

TEST(LlmLiteRtCompiledModelExecutorDynamicTest,
     CreateExecutorTest_FromPreCompiledModel) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestDynamicModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  CpuConfig config;
  config.number_of_threads = kNumThreads;
  config.kv_increment_size = 8;
  config.prefill_chunk_size = -1;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compilation_options,
      CreateCompilationOptions(executor_settings, ActivationDataType::FLOAT32,
                               /*signatures=*/std::nullopt));

  ASSERT_OK_AND_ASSIGN(auto model_buffer_view,
                       model_resources->GetTFLiteModelBuffer(
                           proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  litert::BufferRef<uint8_t> model_buffer(
      reinterpret_cast<const uint8_t*>(model_buffer_view.data()),
      model_buffer_view.size());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      CompiledModel::Create(env, model_buffer, compilation_options));

  ASSERT_OK_AND_ASSIGN(
      auto executor,
      LlmLiteRtCompiledModelExecutorDynamic::Create(
          executor_settings, env,
          std::make_unique<CompiledModel>(std::move(compiled_model)),
          model_resources.get()));
  ASSERT_NE(executor, nullptr);

  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));
  EXPECT_OK(executor->Prefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
  EXPECT_EQ(current_step, 3);
}

TEST(LlmLiteRtCompiledModelExecutorDynamicTest, PrefillTest) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  std::unique_ptr<ModelResources> model_resources;
  std::unique_ptr<LlmLiteRtCompiledModelExecutorDynamic> executor;
  {
    ASSERT_OK_AND_ASSIGN(auto p,
                         CreateDynamicExecutor(env, kTestDynamicModelPath));
    std::tie(model_resources, executor) = std::move(p);
  }

  ExecutorInputs inputs;
  // Create a tensor buffer with 3 elements but only the first two elements
  // match the expected prefill tokens.
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  for (int i = 0; i < 10; ++i) {
    EXPECT_OK(executor->Prefill(inputs));
    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 3 * (i + 1));
  }
}

TEST(LlmLiteRtCompiledModelExecutorDynamicTest,
     PrefillRecordsProgressPerChunk) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  std::unique_ptr<ModelResources> model_resources;
  std::unique_ptr<LlmLiteRtCompiledModelExecutorDynamic> executor;
  {
    ASSERT_OK_AND_ASSIGN(auto p,
                         CreateDynamicExecutor(env, kTestDynamicModelPath,
                                               /*kv_increment_size=*/8,
                                               /*prefill_chunk_size=*/2));
    std::tie(model_resources, executor) = std::move(p);
  }

  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 3, 4, 5};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 5}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  ExecutorPrefillParams params;
  std::atomic<uint64_t> progress_counter{0};
  params.SetProgressCounter(&progress_counter);
  EXPECT_OK(executor->Prefill(inputs, params));
  // 5 tokens with prefill_chunk_size=2 runs 3 chunks (2 + 2 + 1).
  EXPECT_EQ(progress_counter.load(std::memory_order_relaxed), 3);
}

TEST(LlmLiteRtCompiledModelExecutorDynamicTest, ResetTest) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  std::unique_ptr<ModelResources> model_resources;
  std::unique_ptr<LlmLiteRtCompiledModelExecutorDynamic> executor;
  {
    ASSERT_OK_AND_ASSIGN(auto p,
                         CreateDynamicExecutor(env, kTestDynamicModelPath));
    std::tie(model_resources, executor) = std::move(p);
  }

  std::vector<size_t> prefill_kv_packed_sizes;
  size_t decode_kv_packed_size = 0;
  executor->UpdatePreGraphRunCallback(
      [&](absl::string_view signature_name, int current_step,
          absl::flat_hash_map<absl::string_view, TensorBuffer>& inputs) {
        auto it = inputs.find("kv_cache_k_0");
        if (it == inputs.end()) return;
        auto packed_size = it->second.PackedSize();
        if (!packed_size) return;
        if (signature_name == "prefill") {
          prefill_kv_packed_sizes.push_back(*packed_size);
        } else if (signature_name == "decode") {
          decode_kv_packed_size = *packed_size;
        }
      });

  ExecutorInputs inputs;
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  EXPECT_OK(executor->Prefill(inputs));
  ASSERT_OK_AND_ASSIGN(auto decoded_tokens, executor->Decode());

  {
    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 4);
  }
  ASSERT_EQ(prefill_kv_packed_sizes.size(), 1);
  EXPECT_GT(decode_kv_packed_size, prefill_kv_packed_sizes[0]);

  EXPECT_OK(executor->Reset());

  {
    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 0);
  }

  const std::vector<int> second_input_tokens = {3, 4, 5};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto second_input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(second_input_tokens), {1, 3}));
  ExecutorInputs second_inputs;
  second_inputs.SetTextData(
      ExecutorTextData(std::move(second_input_tokens_buffer)));

  EXPECT_OK(executor->Prefill(second_inputs));

  {
    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, 3);
  }
  ASSERT_EQ(prefill_kv_packed_sizes.size(), 2);
  EXPECT_EQ(prefill_kv_packed_sizes[1], prefill_kv_packed_sizes[0]);
}

TEST(LlmLiteRtCompiledModelExecutorDynamicTest, DecodeTest) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  std::unique_ptr<ModelResources> model_resources;
  std::unique_ptr<LlmLiteRtCompiledModelExecutorDynamic> executor;
  {
    ASSERT_OK_AND_ASSIGN(auto p,
                         CreateDynamicExecutor(env, kTestDynamicModelPath));
    std::tie(model_resources, executor) = std::move(p);
  }

  ExecutorInputs inputs;
  // Create a tensor buffer with 3 elements but only the first two elements
  // match the expected prefill tokens.
  const std::vector<int> input_tokens = {1, 2, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_tokens_buffer,
      CopyToTensorBuffer<int>(absl::MakeSpan(input_tokens), {1, 3}));
  inputs.SetTextData(ExecutorTextData(std::move(input_tokens_buffer)));

  EXPECT_OK(executor->Prefill(inputs));
  {
    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, input_tokens.size());
  }

  for (int i = 0; i < 16; ++i) {
    ASSERT_OK_AND_ASSIGN(auto output_tokens, executor->Decode());
    ASSERT_OK_AND_ASSIGN(auto current_step, executor->GetCurrentStep());
    EXPECT_EQ(current_step, input_tokens.size() + (i + 1));
  }
}

TEST(LlmLiteRtCompiledModelExecutorDynamicTest,
     SingleTokenInitialPrefillWithTokenModelAndEmbeddingLookupTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestDynamicModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  CpuConfig config;
  config.number_of_threads = kNumThreads;
  config.kv_increment_size = 8;
  config.prefill_chunk_size = -1;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compilation_options,
      CreateCompilationOptions(executor_settings, ActivationDataType::FLOAT32,
                               /*signatures=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(auto model_buffer_view,
                       model_resources->GetTFLiteModelBuffer(
                           proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  litert::BufferRef<uint8_t> model_buffer(
      reinterpret_cast<const uint8_t*>(model_buffer_view.data()),
      model_buffer_view.size());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      CompiledModel::Create(env, model_buffer, compilation_options));

  auto embedder_path =
      std::filesystem::path(::testing::SrcDir()) / kDummyEmbedderModelPath;
  LITERT_ASSERT_OK_AND_ASSIGN(auto embedder_model,
                              Model::CreateFromFile(embedder_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto embedding_lookup,
      EmbeddingLookupManager::Create(env, &embedder_model,
                                     /*fully_supports_multi_modal=*/false));

  ASSERT_OK_AND_ASSIGN(
      auto executor,
      LlmLiteRtCompiledModelExecutorDynamic::Create(
          executor_settings, env,
          std::make_unique<CompiledModel>(std::move(compiled_model)),
          model_resources.get(), std::move(embedding_lookup)));

  // A 1-token initial prefill on a token-input model that also has an
  // EmbeddingLookupManager (e.g., for MTP) must not attach float embeddings to
  // the pending token; otherwise the next Prefill fails when filling the int32
  // input_tokens buffer.
  ASSERT_OK(executor->Prefill(MakeTextInputs({1})));
  ASSERT_OK(executor->Prefill(MakeTextInputs({2, 3})));
  ASSERT_OK_AND_ASSIGN(int step, executor->GetCurrentStep());
  EXPECT_EQ(step, 3);
}

struct PrefillSignaturesTestPeer : public LlmLiteRtCompiledModelExecutorBase {
  using LlmLiteRtCompiledModelExecutorBase::GetPrefillModelSignatures;
};

TEST(LlmLiteRtCompiledModelExecutorDynamicTest,
     GetPrefillModelSignaturesDerivesFromPrefillAndPreservesDecodeLogitsTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestDynamicModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compilation_options,
      CreateCompilationOptions(executor_settings, ActivationDataType::FLOAT32,
                               /*signatures=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(auto model_buffer_view,
                       model_resources->GetTFLiteModelBuffer(
                           proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  litert::BufferRef<uint8_t> model_buffer(
      reinterpret_cast<const uint8_t*>(model_buffer_view.data()),
      model_buffer_view.size());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      CompiledModel::Create(env, model_buffer, compilation_options));

  ModelSignatures decode_signatures;
  decode_signatures.input_embeddings = "embeddings";
  decode_signatures.input_positions = "decode_positions";
  decode_signatures.output_logits = "custom_decode_logits";

  const ModelSignatures fallback_signatures =
      PrefillSignaturesTestPeer::GetPrefillModelSignatures(
          /*compiled_model=*/nullptr, decode_signatures);
  EXPECT_EQ(fallback_signatures.input_embeddings, "embeddings");
  EXPECT_TRUE(fallback_signatures.input_tokens.empty());
  EXPECT_EQ(fallback_signatures.output_logits, "custom_decode_logits");

  const ModelSignatures prefill_signatures =
      PrefillSignaturesTestPeer::GetPrefillModelSignatures(&compiled_model,
                                                           decode_signatures);
  EXPECT_FALSE(prefill_signatures.input_tokens.empty());
  EXPECT_FALSE(prefill_signatures.input_embeddings.has_value());
  EXPECT_EQ(prefill_signatures.output_logits, "custom_decode_logits");
}

TEST(LlmLiteRtCompiledModelExecutorDynamicTest,
     DecodeAndPrefillWriteTokenIdWhenPendingTokenHasEmbeddingTest) {
  auto model_path =
      std::filesystem::path(::testing::SrcDir()) / kTestDynamicModelPath;
  ASSERT_OK_AND_ASSIGN(
      auto model_resources,
      CreateExecutorModelResourcesLitertLm(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(
      auto executor_settings,
      LlmExecutorSettings::CreateDefault(model_assets, Backend::CPU));
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  CpuConfig config;
  config.number_of_threads = kNumThreads;
  config.kv_increment_size = 8;
  config.prefill_chunk_size = -1;
  executor_settings.SetBackendConfig(config);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compilation_options,
      CreateCompilationOptions(executor_settings, ActivationDataType::FLOAT32,
                               /*signatures=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(auto model_buffer_view,
                       model_resources->GetTFLiteModelBuffer(
                           proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  litert::BufferRef<uint8_t> model_buffer(
      reinterpret_cast<const uint8_t*>(model_buffer_view.data()),
      model_buffer_view.size());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      CompiledModel::Create(env, model_buffer, compilation_options));

  ASSERT_OK_AND_ASSIGN(
      auto executor,
      LlmLiteRtCompiledModelExecutorDynamic::Create(
          executor_settings, env,
          std::make_unique<CompiledModel>(std::move(compiled_model)),
          model_resources.get()));

  ASSERT_OK(executor->Prefill(MakeTextInputs({1, 7})));
  auto pending =
      executor->processed_tokens_for_testing().GetNextUnprocessedToken();
  ASSERT_EQ(pending.token.size(), 1);
  ASSERT_EQ(pending.token[0]->id(), 7);
  // Simulate a pending token whose float embedding was populated for an
  // embeddings-input prefill before running a tokens-input decode/prefill.
  pending.token[0]->mutable_embedding() = {1.0f, 2.0f, 3.0f, 4.0f};

  int captured_decode_token = -1;
  int captured_prefill_first_token = -1;
  executor->UpdatePreGraphRunCallback(
      [&](absl::string_view signature_name, int current_step,
          absl::flat_hash_map<absl::string_view, TensorBuffer>&
              tensor_buffers) {
        auto tokens_it = tensor_buffers.find("tokens");
        ASSERT_NE(tokens_it, tensor_buffers.end());
        auto tokens_span = ReferTensorBufferAsSpan<int32_t>(tokens_it->second);
        ASSERT_TRUE(tokens_span);
        ASSERT_FALSE(tokens_span->empty());
        if (signature_name == "decode") {
          captured_decode_token = (*tokens_span)[0];
        } else {
          captured_prefill_first_token = (*tokens_span)[0];
        }
      });

  ASSERT_OK_AND_ASSIGN(auto logits, executor->DecodeLogits(ExecutorInputs()));
  EXPECT_EQ(captured_decode_token, 7);

  ASSERT_OK(executor->Prefill(MakeTextInputs({9})));
  pending = executor->processed_tokens_for_testing().GetNextUnprocessedToken();
  ASSERT_EQ(pending.token.size(), 1);
  ASSERT_EQ(pending.token[0]->id(), 9);
  pending.token[0]->mutable_embedding() = {5.0f, 6.0f, 7.0f, 8.0f};

  ASSERT_OK(executor->Prefill(MakeTextInputs({10, 11})));
  EXPECT_EQ(captured_prefill_first_token, 9);
}

TEST(LlmLiteRtCompiledModelExecutorStaticTest,
     VerifyDraftPropagatesWindowedPerLayerEmbeddingPrecedingTokensTest) {
  constexpr int kPleWindowSize = 3;
  constexpr int kFakePrefillLen = 4;
  constexpr int kFakeVerifyWidth = 4;
  constexpr int kFakeContextSize = 16;

  auto build_cast_embedder = [](int32_t window_size) {
    flatbuffers::FlatBufferBuilder builder;
    auto opcodes = builder.CreateVector(
        {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_CAST)});
    auto buffers = builder.CreateVector({tflite::CreateBuffer(builder)});
    const std::vector<int32_t> dims = {1, 1, window_size};
    auto in_t = tflite::CreateTensor(
        builder, builder.CreateVector(dims), tflite::TensorType_INT32,
        /*buffer=*/0, builder.CreateString("tokens"));
    auto out_t = tflite::CreateTensor(
        builder, builder.CreateVector(dims), tflite::TensorType_FLOAT32,
        /*buffer=*/0, builder.CreateString("embeddings"));
    auto cast_opts = tflite::CreateCastOptions(builder, tflite::TensorType_INT32,
                                               tflite::TensorType_FLOAT32);
    auto op = tflite::CreateOperator(
        builder, /*opcode_index=*/0, builder.CreateVector<int32_t>({0}),
        builder.CreateVector<int32_t>({1}), tflite::BuiltinOptions_CastOptions,
        cast_opts.Union());
    auto sg = tflite::CreateSubGraph(
        builder, builder.CreateVector({in_t, out_t}),
        builder.CreateVector<int32_t>({0}), builder.CreateVector<int32_t>({1}),
        builder.CreateVector({op}), builder.CreateString("main"));
    auto sig = tflite::CreateSignatureDef(
        builder,
        builder.CreateVector(
            {tflite::CreateTensorMap(builder, builder.CreateString("tokens"), 0)}),
        builder.CreateVector({tflite::CreateTensorMap(
            builder, builder.CreateString("embeddings"), 1)}),
        builder.CreateString("serving_default"), /*subgraph_index=*/0);
    builder.Finish(
        tflite::CreateModel(builder, /*version=*/3, opcodes,
                            builder.CreateVector({sg}),
                            builder.CreateString("cast_embedder"), buffers,
                            /*metadata_buffer=*/0, /*metadata=*/0,
                            builder.CreateVector({sig})),
        "TFL3");
    return std::vector<uint8_t>(
        builder.GetBufferPointer(),
        builder.GetBufferPointer() + builder.GetSize());
  };

  auto build_fake_ple_lm = [&]() {
    flatbuffers::FlatBufferBuilder builder;
    auto opcodes = builder.CreateVector(
        {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD)});
    auto buffers = builder.CreateVector({tflite::CreateBuffer(builder)});
    constexpr int32_t kEmb = 0, kPle = 1, kPos = 2, kKC = 3, kVC = 4,
                      kKCOut = 5, kVCOut = 6, kLogits = 7;
    std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
    std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;
    const std::vector<std::pair<std::string, int32_t>> sigs = {
        {"prefill_" + std::to_string(kFakePrefillLen), kFakePrefillLen},
        {"decode", 1},
        {"verify_" + std::to_string(kFakeVerifyWidth), kFakeVerifyWidth},
    };
    for (int32_t i = 0; i < static_cast<int32_t>(sigs.size()); ++i) {
      const auto& [sig_name, seq_len] = sigs[i];
      const bool has_logits = sig_name != "prefill_4";
      auto tensor = [&](const std::vector<int32_t>& dims,
                        tflite::TensorType type, absl::string_view name) {
        return tflite::CreateTensor(builder, builder.CreateVector(dims), type,
                                    /*buffer=*/0,
                                    builder.CreateString(std::string(name)));
      };
      const std::vector<int32_t> kv_dims = {1, 1, kFakeContextSize, 1};
      std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
          tensor({1, seq_len, 1}, tflite::TensorType_FLOAT32, "embeddings"),
          tensor({1, seq_len, kPleWindowSize}, tflite::TensorType_FLOAT32,
                 "per_layer_embeddings"),
          tensor({seq_len}, tflite::TensorType_INT32, "input_pos"),
          tensor(kv_dims, tflite::TensorType_FLOAT32, "kv_cache_k_0"),
          tensor(kv_dims, tflite::TensorType_FLOAT32, "kv_cache_v_0"),
          tensor(kv_dims, tflite::TensorType_FLOAT32, "kv_cache_k_0_out"),
          tensor(kv_dims, tflite::TensorType_FLOAT32, "kv_cache_v_0_out"),
      };
      auto add = [&](int32_t lhs, int32_t rhs, int32_t out) {
        return tflite::CreateOperator(
            builder, /*opcode_index=*/0, builder.CreateVector({lhs, rhs}),
            builder.CreateVector({out}), tflite::BuiltinOptions_AddOptions,
            tflite::CreateAddOptions(builder).Union());
      };
      std::vector<flatbuffers::Offset<tflite::Operator>> ops = {
          add(kKC, kKC, kKCOut),
          add(kVC, kVC, kVCOut),
      };
      std::vector<int32_t> sg_outputs = {kKCOut, kVCOut};
      std::vector<flatbuffers::Offset<tflite::TensorMap>> out_maps = {
          tflite::CreateTensorMap(builder, builder.CreateString("kv_cache_k_0"),
                                  kKCOut),
          tflite::CreateTensorMap(builder, builder.CreateString("kv_cache_v_0"),
                                  kVCOut),
      };
      if (has_logits) {
        tensors.push_back(tensor({1, seq_len, kPleWindowSize},
                                 tflite::TensorType_FLOAT32, "logits"));
        ops.push_back(add(kPle, kEmb, kLogits));
        sg_outputs.push_back(kLogits);
        out_maps.push_back(tflite::CreateTensorMap(
            builder, builder.CreateString("logits"), kLogits));
      }
      const std::vector<int32_t> sg_inputs = {kEmb, kPle, kPos, kKC, kVC};
      subgraphs.push_back(tflite::CreateSubGraph(
          builder, builder.CreateVector(tensors),
          builder.CreateVector(sg_inputs), builder.CreateVector(sg_outputs),
          builder.CreateVector(ops), builder.CreateString(sig_name)));
      static constexpr absl::string_view kInNames[] = {
          "embeddings", "per_layer_embeddings", "input_pos", "kv_cache_k_0",
          "kv_cache_v_0"};
      std::vector<flatbuffers::Offset<tflite::TensorMap>> in_maps;
      for (int32_t in_idx : sg_inputs) {
        in_maps.push_back(tflite::CreateTensorMap(
            builder, builder.CreateString(std::string(kInNames[in_idx])),
            in_idx));
      }
      sig_defs.push_back(tflite::CreateSignatureDef(
          builder, builder.CreateVector(in_maps),
          builder.CreateVector(out_maps), builder.CreateString(sig_name),
          /*subgraph_index=*/i));
    }
    builder.Finish(
        tflite::CreateModel(builder, /*version=*/3, opcodes,
                            builder.CreateVector(subgraphs),
                            builder.CreateString("fake_ple_lm"), buffers,
                            /*metadata_buffer=*/0, /*metadata=*/0,
                            builder.CreateVector(sig_defs)),
        "TFL3");
    return std::vector<uint8_t>(
        builder.GetBufferPointer(),
        builder.GetBufferPointer() + builder.GetSize());
  };

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, Environment::Create(std::vector<Environment::Option>()));
  auto emb_buf = build_cast_embedder(/*window_size=*/1);
  auto ple_buf = build_cast_embedder(kPleWindowSize);
  auto lm_buf = build_fake_ple_lm();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto emb_model, Model::CreateFromBuffer(litert::BufferRef<uint8_t>(
                          emb_buf.data(), emb_buf.size())));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto ple_model, Model::CreateFromBuffer(litert::BufferRef<uint8_t>(
                          ple_buf.data(), ple_buf.size())));
  ASSERT_OK_AND_ASSIGN(auto emb_lookup,
                       EmbeddingLookupManager::Create(
                           env, &emb_model, /*fully_supports_multi_modal=*/false));
  ASSERT_OK_AND_ASSIGN(auto ple_lookup,
                       EmbeddingLookupManager::Create(
                           env, &ple_model, /*fully_supports_multi_modal=*/false));

  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create("fake_ple_lm"));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          model_assets, Backend::CPU));
  settings.SetCacheDir(":nocache");
  settings.SetMaxNumTokens(kFakeContextSize);
  CpuConfig cpu_cfg;
  cpu_cfg.number_of_threads = 1;
  settings.SetBackendConfig(cpu_cfg);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto comp_opts, CreateCompilationOptions(
                          settings, ActivationDataType::FLOAT32, std::nullopt));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      CompiledModel::Create(
          env, litert::BufferRef<uint8_t>(lm_buf.data(), lm_buf.size()),
          comp_opts));
  ASSERT_OK_AND_ASSIGN(
      auto executor,
      LlmLiteRtCompiledModelExecutorStatic::Create(
          settings, env,
          std::make_unique<CompiledModel>(std::move(compiled_model)),
          /*resources=*/nullptr, std::move(emb_lookup), std::move(ple_lookup)));

  std::vector<std::pair<std::string, std::vector<float>>> ple_runs;
  executor->UpdatePreGraphRunCallback(
      [&](absl::string_view sig_name, int /*step*/,
          absl::flat_hash_map<absl::string_view, TensorBuffer>& bufs) {
        auto it = bufs.find("per_layer_embeddings");
        ASSERT_NE(it, bufs.end()) << sig_name;
        auto vals = CopyFromTensorBuffer<float>(it->second);
        ASSERT_TRUE(vals.HasValue());
        ple_runs.emplace_back(std::string(sig_name), std::move(*vals));
      });
  absl::Cleanup clear_cb = [&] { executor->UpdatePreGraphRunCallback(nullptr); };

  // Prefills {0, 1} and holds back 2 as pending token.
  ASSERT_OK(executor->Prefill(MakeTextInputs({0, 1, 2})));
  ASSERT_EQ(ple_runs.size(), 1);

  // Two verify_4 passes: Pass 1 accepts all 4 drafts {2, 1, 0, 0} (4th draft 0
  // becomes pending token), and Pass 2 over [0, 1] uses preceding window {1, 0}
  // so row 0 window {1, 0, 0} argmaxes to 0 (rejecting draft 1). Without
  // preceding_tokens propagation, Pass 2 row 0 would zero-pad to {-1, -1, 0}
  // and wrongly sample token 2.
  ASSERT_OK_AND_ASSIGN(
      DraftVerificationResult res,
      executor->VerifyDraft({2, 1, 0, 0, 1}, ExecutorDecodeParams()));
  EXPECT_EQ(res.num_accepted, 4);
  EXPECT_THAT(res.tokens, ::testing::ElementsAre(2, 1, 0, 0, 0));
  ASSERT_EQ(ple_runs.size(), 3);
  EXPECT_THAT(
      ple_runs[1].second,
      ::testing::ElementsAre(0.0f, 1.0f, 2.0f, 1.0f, 2.0f, 2.0f, 2.0f, 2.0f,
                             1.0f, 2.0f, 1.0f, 0.0f));
  EXPECT_THAT(
      ple_runs[2].second,
      ::testing::ElementsAre(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
                             0.0f, 0.0f, 0.0f, 0.0f));
}

}  // namespace
}  // namespace litert::lm
