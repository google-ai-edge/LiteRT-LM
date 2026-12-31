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

// End-to-end CPU tests for `SlotExecutor` + `SlotPool` + `HostSlotStepRunner`
// against the exact checksum fake LM (`testdata/checksum_fake_lm.tflite`).
// Every multi-slot scenario compares each sequence's emitted token IDs bit for
// bit against a single stock `LlmLiteRtCompiledModelExecutor` running the same
// prompt, sampler parameters, and per-sequence `RandomState` seed alone.

#include "runtime/executor/nvidia/slot_executor.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT: Required for concurrency tests.
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor_factory.h"
#include "runtime/executor/nvidia/slot_pool.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;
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

enum class SamplingMode { kGreedy, kSeededTopP };

std::string SamplingModeName(const ::testing::TestParamInfo<SamplingMode>& info) {
  return info.param == SamplingMode::kGreedy ? "Greedy" : "SeededTopP";
}

proto::SamplerParameters MakeSamplerParams(SamplingMode mode, int seed) {
  if (mode == SamplingMode::kGreedy) {
    return GreedySamplerParams();
  }
  proto::SamplerParameters params;
  params.set_type(proto::SamplerParameters::TOP_P);
  // checksum_fake_lm emits one-hot 1.0/0.0 logits over 32 tokens, so k=8,
  // p=0.95, temperature=1.0 genuinely draws non-argmax tokens deterministically
  // from each sequence's RandomState.
  params.set_k(8);
  params.set_p(0.95f);
  params.set_temperature(1.0f);
  params.set_seed(seed);
  return params;
}

class FakeLmResources : public ModelResources {
 public:
  static absl::StatusOr<std::unique_ptr<FakeLmResources>> Create(
      const std::string& model_path,
      std::optional<std::string> embedder_path = std::nullopt,
      std::optional<proto::ExecutorMetadata> executor_metadata = std::nullopt) {
    LITERT_ASSIGN_OR_RETURN(auto model, Model::CreateFromFile(model_path));
    std::optional<Model> embedder;
    if (embedder_path.has_value()) {
      LITERT_ASSIGN_OR_RETURN(auto emb, Model::CreateFromFile(*embedder_path));
      embedder.emplace(std::move(emb));
    }
    return absl::WrapUnique(new FakeLmResources(
        std::move(model), std::move(embedder), std::move(executor_metadata)));
  }

  using ModelResources::HasTFLiteModel;
  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType model_type) override {
    if (model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE) {
      return true;
    }
    if (model_type == proto::LlmMetadata::TF_LITE_EMBEDDER) {
      return embedder_.has_value();
    }
    return false;
  }

  using ModelResources::GetTFLiteModel;
  absl::StatusOr<const Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override {
    if (model_type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE) {
      return &model_;
    }
    if (model_type == proto::LlmMetadata::TF_LITE_EMBEDDER &&
        embedder_.has_value()) {
      return &*embedder_;
    }
    return absl::NotFoundError("Model type not present in FakeLmResources.");
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("No tokenizer.");
  }

  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("No LLM metadata.");
  }

  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    if (executor_metadata_.has_value()) {
      return &*executor_metadata_;
    }
    return absl::UnimplementedError("No executor metadata.");
  }

 private:
  FakeLmResources(Model model, std::optional<Model> embedder,
                  std::optional<proto::ExecutorMetadata> executor_metadata)
      : model_(std::move(model)),
        embedder_(std::move(embedder)),
        executor_metadata_(std::move(executor_metadata)) {}

  Model model_;
  std::optional<Model> embedder_;
  std::optional<proto::ExecutorMetadata> executor_metadata_;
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

// Runs a single sequence on a fresh stock `LlmLiteRtCompiledModelExecutor`
// alone and returns the exact emitted token IDs.
absl::StatusOr<std::vector<int>> RunStockSingleSequence(
    const std::string& model_path, std::optional<std::string> embedder_path,
    absl::Span<const int> prompt, int num_decode_steps, SamplingMode mode,
    int seed, ConstrainedDecoder* constrained_decoder = nullptr) {
  ABSL_ASSIGN_OR_RETURN(auto resources,
                        FakeLmResources::Create(model_path, embedder_path));
  LITERT_ASSIGN_OR_RETURN(auto env, Environment::Create({}));
  const LlmExecutorSettings settings = MakeCpuSettings(model_path);
  ABSL_ASSIGN_OR_RETURN(
      auto executor,
      CreateLlmLiteRtCompiledModelExecutor(settings, env, *resources));

  RuntimeConfig config;
  config.sampler_params = MakeSamplerParams(mode, seed);
  ABSL_RETURN_IF_ERROR(executor->UpdateRuntimeConfig(config));

  ExecutorPrefillParams prefill_params;
  prefill_params.SetWaitForCompletion(true);
  ABSL_RETURN_IF_ERROR(
      executor->Prefill(MakeTokenInputs(prompt), prefill_params));

  RandomState rng = RandomState::FromSeed(seed);
  std::vector<int> tokens;
  tokens.reserve(num_decode_steps);
  for (int step = 0; step < num_decode_steps; ++step) {
    ExecutorDecodeParams decode_params;
    decode_params.SetRandomState(&rng);
    decode_params.SetConstrainedDecoder(constrained_decoder);
    decode_params.SetMaxNumTokensToEmit(num_decode_steps - step);
    ABSL_ASSIGN_OR_RETURN(auto out, executor->Decode(decode_params));
    ABSL_CHECK_EQ(out.size(), 1);
    ABSL_CHECK_EQ(out[0].size(), 1);
    tokens.push_back(out[0][0]);
  }
  return tokens;
}

// Runs one sequence on a `SlotExecutor` handle.
absl::StatusOr<std::vector<int>> RunOnSlotExecutor(
    SlotExecutor& executor, absl::Span<const int> prompt, int num_decode_steps,
    SamplingMode mode, int seed,
    ConstrainedDecoder* constrained_decoder = nullptr) {
  RuntimeConfig config;
  config.sampler_params = MakeSamplerParams(mode, seed);
  ABSL_RETURN_IF_ERROR(executor.UpdateRuntimeConfig(config));

  ExecutorPrefillParams prefill_params;
  prefill_params.SetWaitForCompletion(true);
  ABSL_RETURN_IF_ERROR(
      executor.Prefill(MakeTokenInputs(prompt), prefill_params));

  RandomState rng = RandomState::FromSeed(seed);
  std::vector<int> tokens;
  tokens.reserve(num_decode_steps);
  for (int step = 0; step < num_decode_steps; ++step) {
    ExecutorDecodeParams decode_params;
    decode_params.SetRandomState(&rng);
    decode_params.SetConstrainedDecoder(constrained_decoder);
    decode_params.SetMaxNumTokensToEmit(num_decode_steps - step);
    ABSL_ASSIGN_OR_RETURN(auto out, executor.Decode(decode_params));
    ABSL_CHECK_EQ(out.size(), 1);
    ABSL_CHECK_EQ(out[0].size(), 1);
    tokens.push_back(out[0][0]);
  }
  return tokens;
}

class LaunchRecorder {
 public:
  void Record(absl::Span<const int> batch) {
    absl::MutexLock lock(&mu_);
    launches_.emplace_back(batch.begin(), batch.end());
    max_batch_size_ =
        std::max<int>(max_batch_size_, static_cast<int>(batch.size()));
  }

  bool SawBatchOfSize(int n) const {
    absl::MutexLock lock(&mu_);
    for (const auto& batch : launches_) {
      if (static_cast<int>(batch.size()) == n) {
        return true;
      }
    }
    return false;
  }

  int max_batch_size() const {
    absl::MutexLock lock(&mu_);
    return max_batch_size_;
  }

  int CountBatchesOfSize(int n) const {
    absl::MutexLock lock(&mu_);
    int count = 0;
    for (const auto& batch : launches_) {
      if (static_cast<int>(batch.size()) == n) {
        ++count;
      }
    }
    return count;
  }

 private:
  mutable absl::Mutex mu_;
  std::vector<std::vector<int>> launches_;
  int max_batch_size_ = 0;
};

class SlotExecutorSamplingTest
    : public ::testing::TestWithParam<SamplingMode> {
 protected:
  const std::string model_path_ = TestdataPath("checksum_fake_lm.tflite");
};

// 1. Sequences of different prompt lengths on 4 slots match single-sequence
//    stock executor bit for bit, share 1 pool, and actually run a batch of 4.
TEST_P(SlotExecutorSamplingTest,
       SequencesOfDifferentPromptLengthsMatchSingleSequence) {
  const SamplingMode mode = GetParam();
  const std::vector<std::vector<int>> prompts = {
      {1, 2},
      {3, 4, 5, 6, 7},
      {8, 9, 10, 11, 12, 13, 14, 15},
      {2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24},
  };
  const std::vector<int> seeds = {101, 202, 303, 404};
  constexpr int kDecodeSteps = 12;

  std::vector<std::vector<int>> expected(prompts.size());
  for (size_t i = 0; i < prompts.size(); ++i) {
    ASSERT_OK_AND_ASSIGN(
        expected[i],
        RunStockSingleSequence(model_path_, std::nullopt, prompts[i],
                               kDecodeSteps, mode, seeds[i]));
  }

  // Sanity check that seeded top-p actually exercises stochastic sampling
  // (differs from greedy on at least one sequence).
  if (mode == SamplingMode::kSeededTopP) {
    bool differs_from_greedy = false;
    for (size_t i = 0; i < prompts.size(); ++i) {
      ASSERT_OK_AND_ASSIGN(
          auto greedy,
          RunStockSingleSequence(model_path_, std::nullopt, prompts[i],
                                 kDecodeSteps, SamplingMode::kGreedy,
                                 seeds[i]));
      if (greedy != expected[i]) {
        differs_from_greedy = true;
        break;
      }
    }
    EXPECT_TRUE(differs_from_greedy);
  }

  LaunchRecorder recorder;
  ASSERT_OK_AND_ASSIGN(auto resources, FakeLmResources::Create(model_path_));
  const int64_t pools_before = SlotPool::TotalPoolsCreatedForTesting();
  SlotPool::Options options;
  options.wait_timeout = absl::Seconds(10);
  options.on_launch_for_testing = [&](absl::Span<const int> batch) {
    recorder.Record(batch);
  };
  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path_),
                                            *resources, /*max_slots=*/4,
                                            std::move(options)));
  EXPECT_EQ(SlotPool::TotalPoolsCreatedForTesting(), pools_before + 1);

  std::vector<std::unique_ptr<SlotExecutor>> executors;
  for (int i = 0; i < 4; ++i) {
    ASSERT_OK_AND_ASSIGN(int slot_id, pool->AcquireSlot());
    executors.push_back(std::make_unique<SlotExecutor>(pool, slot_id));
  }

  // Slot 0 runs step 0 first so it enters kThinking; slots 1..3 then stage
  // their step 0 and wait for slot 0 so all 4 deterministically join a batch
  // of 4 regardless of host CPU scheduling jitter.
  absl::Notification slot0_thinking;
  std::atomic<int> other_failures{0};
  std::vector<std::vector<int>> actual(prompts.size());
  std::vector<absl::Status> statuses(prompts.size());
  std::vector<std::thread> threads;
  threads.reserve(prompts.size());

  threads.emplace_back([&] {
    RuntimeConfig cfg;
    cfg.sampler_params = MakeSamplerParams(mode, seeds[0]);
    statuses[0] = executors[0]->UpdateRuntimeConfig(cfg);
    if (!statuses[0].ok()) {
      slot0_thinking.Notify();
      return;
    }
    ExecutorPrefillParams pp;
    pp.SetWaitForCompletion(true);
    statuses[0] = executors[0]->Prefill(MakeTokenInputs(prompts[0]), pp);
    if (!statuses[0].ok()) {
      slot0_thinking.Notify();
      return;
    }
    RandomState rng = RandomState::FromSeed(seeds[0]);
    for (int step = 0; step < kDecodeSteps; ++step) {
      if (step == 1) {
        slot0_thinking.Notify();
        while (pool->scheduler().staged_count() < 3 &&
               other_failures.load() == 0) {
          std::this_thread::yield();
        }
      }
      ExecutorDecodeParams dp;
      dp.SetRandomState(&rng);
      dp.SetMaxNumTokensToEmit(kDecodeSteps - step);
      auto out = executors[0]->Decode(dp);
      if (!out.ok()) {
        statuses[0] = out.status();
        if (step == 0) slot0_thinking.Notify();
        return;
      }
      actual[0].push_back((*out)[0][0]);
    }
  });

  for (size_t i = 1; i < prompts.size(); ++i) {
    threads.emplace_back([&, i] {
      RuntimeConfig cfg;
      cfg.sampler_params = MakeSamplerParams(mode, seeds[i]);
      statuses[i] = executors[i]->UpdateRuntimeConfig(cfg);
      if (!statuses[i].ok()) {
        other_failures.fetch_add(1);
        return;
      }
      ExecutorPrefillParams pp;
      pp.SetWaitForCompletion(true);
      statuses[i] = executors[i]->Prefill(MakeTokenInputs(prompts[i]), pp);
      if (!statuses[i].ok()) {
        other_failures.fetch_add(1);
        return;
      }
      slot0_thinking.WaitForNotification();
      RandomState rng = RandomState::FromSeed(seeds[i]);
      for (int step = 0; step < kDecodeSteps; ++step) {
        ExecutorDecodeParams dp;
        dp.SetRandomState(&rng);
        dp.SetMaxNumTokensToEmit(kDecodeSteps - step);
        auto out = executors[i]->Decode(dp);
        if (!out.ok()) {
          statuses[i] = out.status();
          other_failures.fetch_add(1);
          return;
        }
        actual[i].push_back((*out)[0][0]);
      }
    });
  }
  for (std::thread& t : threads) {
    t.join();
  }

  for (size_t i = 0; i < prompts.size(); ++i) {
    ASSERT_OK(statuses[i]) << "sequence " << i;
    EXPECT_THAT(actual[i], ElementsAreArray(expected[i])) << "sequence " << i;
  }
  EXPECT_TRUE(recorder.SawBatchOfSize(4));
}

// 2. Early finish reuses a slot for a third sequence while a long sequence
//    continues decoding.
TEST_P(SlotExecutorSamplingTest, EarlyFinishReusesSlotWhileOthersDecode) {
  const SamplingMode mode = GetParam();
  const std::vector<int> prompt_long = {1, 3, 5, 7};
  const std::vector<int> prompt_short = {2, 4, 6};
  const std::vector<int> prompt_third = {9, 11, 13, 15, 17};
  constexpr int kLongSteps = 24;
  constexpr int kShortSteps = 6;
  constexpr int kThirdSteps = 10;

  ASSERT_OK_AND_ASSIGN(
      auto expected_long,
      RunStockSingleSequence(model_path_, std::nullopt, prompt_long, kLongSteps,
                             mode, /*seed=*/11));
  ASSERT_OK_AND_ASSIGN(
      auto expected_short,
      RunStockSingleSequence(model_path_, std::nullopt, prompt_short,
                             kShortSteps, mode, /*seed=*/22));
  ASSERT_OK_AND_ASSIGN(
      auto expected_third,
      RunStockSingleSequence(model_path_, std::nullopt, prompt_third,
                             kThirdSteps, mode, /*seed=*/33));

  LaunchRecorder recorder;
  ASSERT_OK_AND_ASSIGN(auto resources, FakeLmResources::Create(model_path_));
  SlotPool::Options options;
  options.wait_timeout = absl::Seconds(10);
  options.on_launch_for_testing = [&](absl::Span<const int> batch) {
    recorder.Record(batch);
  };
  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path_),
                                            *resources, /*max_slots=*/2,
                                            std::move(options)));

  ASSERT_OK_AND_ASSIGN(int slot0, pool->AcquireSlot());
  ASSERT_OK_AND_ASSIGN(int slot1, pool->AcquireSlot());
  SlotExecutor exec0(pool, slot0);
  auto exec1 = std::make_unique<SlotExecutor>(pool, slot1);

  std::vector<int> actual_long;
  std::vector<int> actual_short;
  std::vector<int> actual_third;
  absl::Status status_long;
  absl::Status status_short;
  absl::Status status_third;
  int batches_of_2_before_reuse = 0;
  absl::Notification slot0_thinking;
  absl::Notification third_prefilled;
  std::atomic<bool> peer_failed{false};

  std::thread t_long([&] {
    RuntimeConfig cfg;
    cfg.sampler_params = MakeSamplerParams(mode, /*seed=*/11);
    status_long = exec0.UpdateRuntimeConfig(cfg);
    if (!status_long.ok()) {
      slot0_thinking.Notify();
      return;
    }
    ExecutorPrefillParams pp;
    pp.SetWaitForCompletion(true);
    status_long = exec0.Prefill(MakeTokenInputs(prompt_long), pp);
    if (!status_long.ok()) {
      slot0_thinking.Notify();
      return;
    }

    RandomState rng = RandomState::FromSeed(11);
    for (int step = 0; step < kLongSteps; ++step) {
      if (step == 1) {
        slot0_thinking.Notify();
        while (pool->scheduler().staged_count() < 1 && !peer_failed.load()) {
          std::this_thread::yield();
        }
      }
      if (step == kShortSteps + 4) {
        // Wait until exec_third has finished prefill and staged its first
        // decode step so the two deterministically batch together on reuse.
        third_prefilled.WaitForNotification();
        while (pool->scheduler().staged_count() < 1 && !peer_failed.load()) {
          std::this_thread::yield();
        }
      }
      ExecutorDecodeParams dp;
      dp.SetRandomState(&rng);
      dp.SetMaxNumTokensToEmit(kLongSteps - step);
      auto out = exec0.Decode(dp);
      if (!out.ok()) {
        status_long = out.status();
        if (step == 0) slot0_thinking.Notify();
        return;
      }
      actual_long.push_back((*out)[0][0]);
    }
  });

  std::thread t_reuse([&] {
    RuntimeConfig cfg_short;
    cfg_short.sampler_params = MakeSamplerParams(mode, /*seed=*/22);
    status_short = exec1->UpdateRuntimeConfig(cfg_short);
    if (!status_short.ok()) {
      peer_failed.store(true);
      third_prefilled.Notify();
      return;
    }
    ExecutorPrefillParams pp;
    pp.SetWaitForCompletion(true);
    status_short = exec1->Prefill(MakeTokenInputs(prompt_short), pp);
    if (!status_short.ok()) {
      peer_failed.store(true);
      third_prefilled.Notify();
      return;
    }
    slot0_thinking.WaitForNotification();
    RandomState rng_short = RandomState::FromSeed(22);
    for (int step = 0; step < kShortSteps; ++step) {
      ExecutorDecodeParams dp;
      dp.SetRandomState(&rng_short);
      dp.SetMaxNumTokensToEmit(kShortSteps - step);
      auto out = exec1->Decode(dp);
      if (!out.ok()) {
        status_short = out.status();
        peer_failed.store(true);
        third_prefilled.Notify();
        return;
      }
      actual_short.push_back((*out)[0][0]);
    }
    batches_of_2_before_reuse = recorder.CountBatchesOfSize(2);

    // Drop exec1 and acquire its released slot for the third sequence while
    // exec0 is still decoding.
    exec1.reset();
    auto reused_slot = pool->AcquireSlot();
    if (!reused_slot.ok()) {
      status_third = reused_slot.status();
      peer_failed.store(true);
      third_prefilled.Notify();
      return;
    }
    EXPECT_EQ(*reused_slot, slot1);
    SlotExecutor exec_third(pool, *reused_slot);
    RuntimeConfig cfg_third;
    cfg_third.sampler_params = MakeSamplerParams(mode, /*seed=*/33);
    status_third = exec_third.UpdateRuntimeConfig(cfg_third);
    if (!status_third.ok()) {
      peer_failed.store(true);
      third_prefilled.Notify();
      return;
    }
    status_third = exec_third.Prefill(MakeTokenInputs(prompt_third), pp);
    if (!status_third.ok()) {
      peer_failed.store(true);
      third_prefilled.Notify();
      return;
    }
    third_prefilled.Notify();

    RandomState rng_third = RandomState::FromSeed(33);
    for (int step = 0; step < kThirdSteps; ++step) {
      ExecutorDecodeParams dp;
      dp.SetRandomState(&rng_third);
      dp.SetMaxNumTokensToEmit(kThirdSteps - step);
      auto out = exec_third.Decode(dp);
      if (!out.ok()) {
        status_third = out.status();
        peer_failed.store(true);
        return;
      }
      actual_third.push_back((*out)[0][0]);
    }
  });

  t_long.join();
  t_reuse.join();

  ASSERT_OK(status_long);
  ASSERT_OK(status_short);
  ASSERT_OK(status_third);
  EXPECT_THAT(actual_long, ElementsAreArray(expected_long));
  EXPECT_THAT(actual_short, ElementsAreArray(expected_short));
  EXPECT_THAT(actual_third, ElementsAreArray(expected_third));
  EXPECT_GT(batches_of_2_before_reuse, 0);
  EXPECT_GT(recorder.CountBatchesOfSize(2), batches_of_2_before_reuse);
}

// 3. Joining mid-decode via a deterministic latch inside Prefill's stock_mu_
//    section leaves other slots' decode steps unblocked and unchanged.
TEST_P(SlotExecutorSamplingTest, JoinDuringDecodeLeavesOtherSlotsTokensUnchanged) {
  const SamplingMode mode = GetParam();
  const std::vector<int> prompt_a = {3, 1, 4, 1};
  const std::vector<int> prompt_b = {2, 7, 1, 8, 2, 8};
  constexpr int kStepsA = 14;
  constexpr int kStepsB = 8;

  ASSERT_OK_AND_ASSIGN(
      auto expected_a,
      RunStockSingleSequence(model_path_, std::nullopt, prompt_a, kStepsA, mode,
                             /*seed=*/55));
  ASSERT_OK_AND_ASSIGN(
      auto expected_b,
      RunStockSingleSequence(model_path_, std::nullopt, prompt_b, kStepsB, mode,
                             /*seed=*/66));

  absl::Notification b_in_prefill_under_stock_mu;
  absl::Notification release_b_prefill;
  absl::Notification b_prefill_done;
  LaunchRecorder recorder;

  ASSERT_OK_AND_ASSIGN(auto resources, FakeLmResources::Create(model_path_));
  SlotPool::Options options;
  options.wait_timeout = absl::Seconds(10);
  options.on_launch_for_testing = [&](absl::Span<const int> batch) {
    recorder.Record(batch);
  };
  options.on_prefill_start_for_testing = [&](int slot) {
    if (slot == 1) {
      b_in_prefill_under_stock_mu.Notify();
      release_b_prefill.WaitForNotification();
    }
  };
  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path_),
                                            *resources, /*max_slots=*/2,
                                            std::move(options)));

  ASSERT_OK_AND_ASSIGN(int slot_a, pool->AcquireSlot());
  ASSERT_OK_AND_ASSIGN(int slot_b, pool->AcquireSlot());
  ASSERT_EQ(slot_a, 0);
  ASSERT_EQ(slot_b, 1);
  SlotExecutor exec_a(pool, slot_a);
  SlotExecutor exec_b(pool, slot_b);

  RuntimeConfig cfg_a;
  cfg_a.sampler_params = MakeSamplerParams(mode, /*seed=*/55);
  ASSERT_OK(exec_a.UpdateRuntimeConfig(cfg_a));
  RuntimeConfig cfg_b;
  cfg_b.sampler_params = MakeSamplerParams(mode, /*seed=*/66);
  ASSERT_OK(exec_b.UpdateRuntimeConfig(cfg_b));

  // Prefill A first and run 1 initial decode step.
  ExecutorPrefillParams prefill_params;
  prefill_params.SetWaitForCompletion(true);
  ASSERT_OK(exec_a.Prefill(MakeTokenInputs(prompt_a), prefill_params));

  RandomState rng_a = RandomState::FromSeed(55);
  std::vector<int> actual_a;
  auto step_a = [&](int remaining) -> absl::Status {
    ExecutorDecodeParams dp;
    dp.SetRandomState(&rng_a);
    dp.SetMaxNumTokensToEmit(remaining);
    ABSL_ASSIGN_OR_RETURN(auto out, exec_a.Decode(dp));
    actual_a.push_back(out[0][0]);
    return absl::OkStatus();
  };
  ASSERT_OK(step_a(kStepsA));

  // Start B on another thread; B enters Prefill, grabs stock_mu_, and pauses.
  std::vector<int> actual_b;
  absl::Status status_b;
  std::atomic<bool> b_failed{false};
  std::thread thread_b([&] {
    status_b = exec_b.Prefill(MakeTokenInputs(prompt_b), prefill_params);
    if (!status_b.ok()) {
      b_failed.store(true);
      b_prefill_done.Notify();
      return;
    }
    b_prefill_done.Notify();
    RandomState rng_b = RandomState::FromSeed(66);
    for (int s = 0; s < kStepsB; ++s) {
      ExecutorDecodeParams dp;
      dp.SetRandomState(&rng_b);
      dp.SetMaxNumTokensToEmit(kStepsB - s);
      auto out = exec_b.Decode(dp);
      if (!out.ok()) {
        status_b = out.status();
        b_failed.store(true);
        return;
      }
      actual_b.push_back((*out)[0][0]);
    }
  });

  // Wait until B is guaranteed to hold stock_mu_, then advance A by 3 decode
  // steps (zero timing assertions — proves Decode never waits on stock_mu_).
  b_in_prefill_under_stock_mu.WaitForNotification();
  for (int i = 0; i < 3; ++i) {
    ASSERT_OK(step_a(kStepsA - static_cast<int>(actual_a.size())));
  }

  // Release B's prefill, wait for B to finish prefill and stage its first
  // decode step, then finish A's remaining steps concurrently with B so they
  // deterministically batch together.
  release_b_prefill.Notify();
  b_prefill_done.WaitForNotification();
  while (pool->scheduler().staged_count() < 1 && !b_failed.load()) {
    std::this_thread::yield();
  }
  while (static_cast<int>(actual_a.size()) < kStepsA) {
    ASSERT_OK(step_a(kStepsA - static_cast<int>(actual_a.size())));
  }
  thread_b.join();

  ASSERT_OK(status_b);
  EXPECT_THAT(actual_a, ElementsAreArray(expected_a));
  EXPECT_THAT(actual_b, ElementsAreArray(expected_b));
  EXPECT_TRUE(recorder.SawBatchOfSize(2));
}

// 4. More prompts than slots (5 prompts over a 2-slot pool).
TEST_P(SlotExecutorSamplingTest, MorePromptsThanSlots) {
  const SamplingMode mode = GetParam();
  const std::vector<std::vector<int>> prompts = {
      {1, 2, 3},
      {4, 5, 6, 7},
      {8, 9},
      {10, 11, 12, 13, 14},
      {15, 16, 17, 18},
  };
  const std::vector<int> seeds = {1, 2, 3, 4, 5};
  constexpr int kDecodeSteps = 8;

  std::vector<std::vector<int>> expected(prompts.size());
  for (size_t i = 0; i < prompts.size(); ++i) {
    ASSERT_OK_AND_ASSIGN(
        expected[i],
        RunStockSingleSequence(model_path_, std::nullopt, prompts[i],
                               kDecodeSteps, mode, seeds[i]));
  }

  LaunchRecorder recorder;
  ASSERT_OK_AND_ASSIGN(auto resources, FakeLmResources::Create(model_path_));
  SlotPool::Options options;
  options.wait_timeout = absl::Milliseconds(100);
  options.on_launch_for_testing = [&](absl::Span<const int> batch) {
    recorder.Record(batch);
  };
  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path_),
                                            *resources, /*max_slots=*/2,
                                            std::move(options)));

  std::atomic<size_t> next_prompt{0};
  std::vector<std::vector<int>> actual(prompts.size());
  std::vector<absl::Status> statuses(prompts.size());

  auto worker = [&] {
    auto slot = pool->AcquireSlot();
    ASSERT_OK(slot);
    SlotExecutor executor(pool, *slot);
    while (true) {
      const size_t idx = next_prompt.fetch_add(1);
      if (idx >= prompts.size()) {
        break;
      }
      const absl::Status reset_status = executor.Reset();
      if (!reset_status.ok()) {
        statuses[idx] = reset_status;
        break;
      }
      auto res = RunOnSlotExecutor(executor, prompts[idx], kDecodeSteps, mode,
                                   seeds[idx]);
      if (res.ok()) {
        actual[idx] = std::move(*res);
      } else {
        statuses[idx] = res.status();
      }
    }
  };

  std::thread w0(worker);
  std::thread w1(worker);
  w0.join();
  w1.join();

  for (size_t i = 0; i < prompts.size(); ++i) {
    ASSERT_OK(statuses[i]) << "prompt " << i;
    EXPECT_THAT(actual[i], ElementsAreArray(expected[i])) << "prompt " << i;
  }
  EXPECT_LE(recorder.max_batch_size(), 2);
}

// 5. Pool with 1 slot matches single-sequence stock executor.
TEST_P(SlotExecutorSamplingTest, OneSlot) {
  const SamplingMode mode = GetParam();
  const std::vector<int> prompt = {5, 10, 15, 20};
  constexpr int kDecodeSteps = 10;

  ASSERT_OK_AND_ASSIGN(
      auto expected,
      RunStockSingleSequence(model_path_, std::nullopt, prompt, kDecodeSteps,
                             mode, /*seed=*/77));

  ASSERT_OK_AND_ASSIGN(auto resources, FakeLmResources::Create(model_path_));
  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path_),
                                            *resources, /*max_slots=*/1));
  ASSERT_OK_AND_ASSIGN(int slot, pool->AcquireSlot());
  SlotExecutor executor(pool, slot);
  ASSERT_OK_AND_ASSIGN(
      auto actual,
      RunOnSlotExecutor(executor, prompt, kDecodeSteps, mode, /*seed=*/77));
  EXPECT_THAT(actual, ElementsAreArray(expected));
}

// 6. One handle attached to a 4-slot pool matches single-sequence stock
//    executor cleanly (never waits on unacquired slots).
TEST_P(SlotExecutorSamplingTest, OneHandleOfFourSlots) {
  const SamplingMode mode = GetParam();
  const std::vector<int> prompt = {7, 8, 9, 10, 11};
  constexpr int kDecodeSteps = 10;

  ASSERT_OK_AND_ASSIGN(
      auto expected,
      RunStockSingleSequence(model_path_, std::nullopt, prompt, kDecodeSteps,
                             mode, /*seed=*/88));

  ASSERT_OK_AND_ASSIGN(auto resources, FakeLmResources::Create(model_path_));
  SlotPool::Options options;
  options.wait_timeout = absl::Seconds(10);  // Must never be waited on.
  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path_),
                                            *resources, /*max_slots=*/4,
                                            std::move(options)));
  ASSERT_OK_AND_ASSIGN(int slot, pool->AcquireSlot());
  SlotExecutor executor(pool, slot);
  ASSERT_OK_AND_ASSIGN(
      auto actual,
      RunOnSlotExecutor(executor, prompt, kDecodeSteps, mode, /*seed=*/88));
  EXPECT_THAT(actual, ElementsAreArray(expected));
  EXPECT_EQ(pool->scheduler().deadline_waits(), 0);
}

// 7. Cancelling (stopping) one sequence mid-turn lets the other finish, and
//    the cancelled slot can then run a new prompt cleanly.
TEST_P(SlotExecutorSamplingTest, CancellingOneSequenceLetsOthersFinish) {
  const SamplingMode mode = GetParam();
  const std::vector<int> prompt_a = {1, 2, 3, 4};
  const std::vector<int> prompt_b = {6, 7, 8};
  const std::vector<int> prompt_c = {12, 13, 14, 15, 16};
  constexpr int kStepsA = 12;
  constexpr int kStepsBBeforeCancel = 3;
  constexpr int kStepsC = 8;

  ASSERT_OK_AND_ASSIGN(
      auto expected_a,
      RunStockSingleSequence(model_path_, std::nullopt, prompt_a, kStepsA, mode,
                             /*seed=*/91));
  ASSERT_OK_AND_ASSIGN(
      auto expected_c,
      RunStockSingleSequence(model_path_, std::nullopt, prompt_c, kStepsC, mode,
                             /*seed=*/93));

  LaunchRecorder recorder;
  ASSERT_OK_AND_ASSIGN(auto resources, FakeLmResources::Create(model_path_));
  SlotPool::Options options;
  options.wait_timeout = absl::Milliseconds(10);
  options.on_launch_for_testing = [&](absl::Span<const int> batch) {
    recorder.Record(batch);
  };
  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path_),
                                            *resources, /*max_slots=*/2,
                                            std::move(options)));

  ASSERT_OK_AND_ASSIGN(int slot_a, pool->AcquireSlot());
  ASSERT_OK_AND_ASSIGN(int slot_b, pool->AcquireSlot());
  SlotExecutor exec_a(pool, slot_a);
  SlotExecutor exec_b(pool, slot_b);

  std::vector<int> actual_a;
  absl::Status status_a;
  absl::Status status_b;

  std::thread t_a([&] {
    auto res = RunOnSlotExecutor(exec_a, prompt_a, kStepsA, mode, /*seed=*/91);
    if (res.ok()) {
      actual_a = std::move(*res);
    } else {
      status_a = res.status();
    }
  });

  // B starts decoding with A, then abandons mid-turn without calling Reset or
  // passing budget_exhausted (simulating mid-turn cancellation).
  std::thread t_b([&] {
    RuntimeConfig cfg;
    cfg.sampler_params = MakeSamplerParams(mode, /*seed=*/92);
    status_b = exec_b.UpdateRuntimeConfig(cfg);
    if (!status_b.ok()) return;
    ExecutorPrefillParams pp;
    pp.SetWaitForCompletion(true);
    status_b = exec_b.Prefill(MakeTokenInputs(prompt_b), pp);
    if (!status_b.ok()) return;
    RandomState rng = RandomState::FromSeed(92);
    for (int s = 0; s < kStepsBBeforeCancel; ++s) {
      ExecutorDecodeParams dp;
      dp.SetRandomState(&rng);
      // Still claims >1 tokens left so B leaves in kThinking (true mid-turn
      // cancellation).
      dp.SetMaxNumTokensToEmit(10);
      auto out = exec_b.Decode(dp);
      if (!out.ok()) {
        status_b = out.status();
        return;
      }
    }
  });

  t_a.join();
  t_b.join();

  ASSERT_OK(status_a);
  ASSERT_OK(status_b);
  EXPECT_THAT(actual_a, ElementsAreArray(expected_a));

  // Now B's slot resets and runs prompt_c cleanly.
  ASSERT_OK(exec_b.Reset());
  ASSERT_OK_AND_ASSIGN(
      auto actual_c,
      RunOnSlotExecutor(exec_b, prompt_c, kStepsC, mode, /*seed=*/93));
  EXPECT_THAT(actual_c, ElementsAreArray(expected_c));
}

// 8. Per-slot ConstrainedDecoder hook (e.g. session suppress_tokens / grammar /
//    thinking budget wrapped in CompositeConstraint) matches single-sequence
//    stock executor bit for bit while another unconstrained slot decodes
//    concurrently.
TEST_P(SlotExecutorSamplingTest, ConstrainedDecoderMatchesSingleSequence) {
  const SamplingMode mode = GetParam();
  const std::vector<int> prompt_constrained = {1, 2, 3, 4};
  const std::vector<int> prompt_free = {5, 6, 7, 8, 9};
  const std::vector<int> forced_tokens = {10, 11, 12, 13, 14, 15, 16, 17};
  constexpr int kDecodeSteps = 8;

  FakeConstraint ref_constraint(forced_tokens, kVocabSize);
  ASSERT_OK_AND_ASSIGN(auto ref_decoder,
                       ConstrainedDecoder::CreateForHost(&ref_constraint));
  ASSERT_OK_AND_ASSIGN(
      auto expected_constrained,
      RunStockSingleSequence(model_path_, std::nullopt, prompt_constrained,
                             kDecodeSteps, mode, /*seed=*/123,
                             ref_decoder.get()));
  EXPECT_THAT(expected_constrained, ElementsAreArray(forced_tokens));

  ASSERT_OK_AND_ASSIGN(
      auto expected_free,
      RunStockSingleSequence(model_path_, std::nullopt, prompt_free,
                             kDecodeSteps, mode, /*seed=*/456));

  ASSERT_OK_AND_ASSIGN(auto resources, FakeLmResources::Create(model_path_));
  SlotPool::Options options;
  options.wait_timeout = absl::Milliseconds(200);
  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path_),
                                            *resources, /*max_slots=*/2,
                                            std::move(options)));

  ASSERT_OK_AND_ASSIGN(int slot0, pool->AcquireSlot());
  ASSERT_OK_AND_ASSIGN(int slot1, pool->AcquireSlot());
  SlotExecutor exec0(pool, slot0);
  SlotExecutor exec1(pool, slot1);

  FakeConstraint slot_constraint(forced_tokens, kVocabSize);
  ASSERT_OK_AND_ASSIGN(auto slot_decoder,
                       ConstrainedDecoder::CreateForHost(&slot_constraint));

  std::vector<int> actual_constrained;
  std::vector<int> actual_free;
  absl::Status status0;
  absl::Status status1;

  std::thread t0([&] {
    auto res =
        RunOnSlotExecutor(exec0, prompt_constrained, kDecodeSteps, mode,
                          /*seed=*/123, slot_decoder.get());
    if (res.ok()) {
      actual_constrained = std::move(*res);
    } else {
      status0 = res.status();
    }
  });
  std::thread t1([&] {
    auto res =
        RunOnSlotExecutor(exec1, prompt_free, kDecodeSteps, mode, /*seed=*/456);
    if (res.ok()) {
      actual_free = std::move(*res);
    } else {
      status1 = res.status();
    }
  });

  t0.join();
  t1.join();

  ASSERT_OK(status0);
  ASSERT_OK(status1);
  EXPECT_THAT(actual_constrained, ElementsAreArray(expected_constrained));
  EXPECT_THAT(actual_free, ElementsAreArray(expected_free));
}

INSTANTIATE_TEST_SUITE_P(SamplingModes, SlotExecutorSamplingTest,
                         ::testing::Values(SamplingMode::kGreedy,
                                           SamplingMode::kSeededTopP),
                         SamplingModeName);

// =============================================================================
// Additional executor path tests (embedding lookup, rewind, context clone/
// restore, out-of-scope errors)
// =============================================================================

TEST(SlotExecutorTest, EmbeddingInputModelMatchesSingleSequence) {
  const std::string model_path =
      TestdataPath("checksum_fake_lm_embedding_input.tflite");
  const std::string embedder_path =
      TestdataPath("checksum_fake_lm_embedder.tflite");
  const std::vector<int> prompt0 = {1, 2, 3};
  const std::vector<int> prompt1 = {4, 5, 6, 7, 8};
  constexpr int kDecodeSteps = 8;

  ASSERT_OK_AND_ASSIGN(
      auto expected0,
      RunStockSingleSequence(model_path, embedder_path, prompt0, kDecodeSteps,
                             SamplingMode::kSeededTopP, /*seed=*/10));
  ASSERT_OK_AND_ASSIGN(
      auto expected1,
      RunStockSingleSequence(model_path, embedder_path, prompt1, kDecodeSteps,
                             SamplingMode::kSeededTopP, /*seed=*/20));

  ASSERT_OK_AND_ASSIGN(auto resources,
                       FakeLmResources::Create(model_path, embedder_path));
  SlotPool::Options options;
  options.wait_timeout = absl::Milliseconds(100);
  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path),
                                            *resources, /*max_slots=*/2,
                                            std::move(options)));

  ASSERT_OK_AND_ASSIGN(int slot0, pool->AcquireSlot());
  ASSERT_OK_AND_ASSIGN(int slot1, pool->AcquireSlot());
  SlotExecutor exec0(pool, slot0);
  SlotExecutor exec1(pool, slot1);

  std::vector<int> actual0;
  std::vector<int> actual1;
  absl::Status status0;
  absl::Status status1;
  std::thread t0([&] {
    auto res = RunOnSlotExecutor(exec0, prompt0, kDecodeSteps,
                                 SamplingMode::kSeededTopP, /*seed=*/10);
    if (res.ok()) {
      actual0 = std::move(*res);
    } else {
      status0 = res.status();
    }
  });
  std::thread t1([&] {
    auto res = RunOnSlotExecutor(exec1, prompt1, kDecodeSteps,
                                 SamplingMode::kSeededTopP, /*seed=*/20);
    if (res.ok()) {
      actual1 = std::move(*res);
    } else {
      status1 = res.status();
    }
  });
  t0.join();
  t1.join();

  ASSERT_OK(status0);
  ASSERT_OK(status1);
  EXPECT_THAT(actual0, ElementsAreArray(expected0));
  EXPECT_THAT(actual1, ElementsAreArray(expected1));
}

TEST(SlotExecutorTest, RewindFallbackMatchesStockExecutor) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  const std::vector<int> prompt = {1, 2, 3, 4, 5};

  // Stock reference: prefill, decode 5 steps, rewind to step 6, decode 4 steps.
  ASSERT_OK_AND_ASSIGN(auto ref_resources, FakeLmResources::Create(model_path));
  LITERT_ASSERT_OK_AND_ASSIGN(auto ref_env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(
      auto stock, CreateLlmLiteRtCompiledModelExecutor(
                      MakeCpuSettings(model_path), ref_env, *ref_resources));
  ExecutorPrefillParams pp;
  pp.SetWaitForCompletion(true);
  ASSERT_OK(stock->Prefill(MakeTokenInputs(prompt), pp));
  for (int i = 0; i < 5; ++i) {
    ASSERT_OK(stock->Decode());
  }
  ASSERT_OK(stock->SetCurrentStep(6));
  std::vector<int> expected_after_rewind;
  for (int i = 0; i < 4; ++i) {
    ASSERT_OK_AND_ASSIGN(auto out, stock->Decode());
    expected_after_rewind.push_back(out[0][0]);
  }

  // SlotExecutor: identical sequence.
  ASSERT_OK_AND_ASSIGN(auto resources, FakeLmResources::Create(model_path));
  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path),
                                            *resources, /*max_slots=*/2));
  ASSERT_OK_AND_ASSIGN(int slot, pool->AcquireSlot());
  SlotExecutor exec(pool, slot);
  ASSERT_OK(exec.Prefill(MakeTokenInputs(prompt), pp));
  for (int i = 0; i < 5; ++i) {
    ASSERT_OK(exec.Decode());
  }
  ASSERT_OK(exec.SetCurrentStep(6));
  std::vector<int> actual_after_rewind;
  for (int i = 0; i < 4; ++i) {
    ASSERT_OK_AND_ASSIGN(auto out, exec.Decode());
    actual_after_rewind.push_back(out[0][0]);
  }
  EXPECT_THAT(actual_after_rewind, ElementsAreArray(expected_after_rewind));
}

TEST(SlotExecutorTest, CloneAndRestoreContextRebindsAndMatches) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  const std::vector<int> prompt = {2, 3, 5, 7};

  ASSERT_OK_AND_ASSIGN(auto resources, FakeLmResources::Create(model_path));
  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path),
                                            *resources, /*max_slots=*/2));
  ASSERT_OK_AND_ASSIGN(int slot, pool->AcquireSlot());
  SlotExecutor exec(pool, slot);

  ExecutorPrefillParams pp;
  pp.SetWaitForCompletion(true);
  ASSERT_OK(exec.Prefill(MakeTokenInputs(prompt), pp));
  ASSERT_OK_AND_ASSIGN(auto saved_ctx, exec.CloneContext());

  std::vector<int> first_branch;
  for (int i = 0; i < 5; ++i) {
    ASSERT_OK_AND_ASSIGN(auto out, exec.Decode());
    first_branch.push_back(out[0][0]);
  }

  ASSERT_OK(exec.RestoreContext(std::move(saved_ctx)));
  std::vector<int> restored_branch;
  for (int i = 0; i < 5; ++i) {
    ASSERT_OK_AND_ASSIGN(auto out, exec.Decode());
    restored_branch.push_back(out[0][0]);
  }
  EXPECT_THAT(restored_branch, ElementsAreArray(first_branch));
}

TEST(SlotExecutorTest,
     VisionBidirectionalMaskMetadataDecodesTextOnlyPromptsLikeStock) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  const std::vector<int> prompt = {1, 4, 7, 10};
  constexpr int kDecodeSteps = 8;

  proto::ExecutorMetadata metadata;
  auto* llm_meta = metadata.mutable_llm_executor_metadata();
  llm_meta->mutable_attention_mask_settings()->set_attention_mask_type(
      proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL);
  auto* k_buf = llm_meta->add_state_buffers();
  k_buf->set_prefill_input_name("kv_cache_k_0");
  k_buf->set_prefill_output_name("kv_cache_k_0");
  k_buf->set_decode_input_name("kv_cache_k_0");
  k_buf->set_decode_output_name("kv_cache_k_0");
  k_buf->set_type(proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE);
  k_buf->set_sequence_axis(2);
  auto* v_buf = llm_meta->add_state_buffers();
  v_buf->set_prefill_input_name("kv_cache_v_0");
  v_buf->set_prefill_output_name("kv_cache_v_0");
  v_buf->set_decode_input_name("kv_cache_v_0");
  v_buf->set_decode_output_name("kv_cache_v_0");
  v_buf->set_type(proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE);
  v_buf->set_sequence_axis(2);

  // Stock reference with VISION_BIDIRECTIONAL metadata (matches Gemma 4 text
  // prompts on multimodal-capable models).
  ASSERT_OK_AND_ASSIGN(auto ref_resources,
                       FakeLmResources::Create(model_path, std::nullopt,
                                               metadata));
  LITERT_ASSERT_OK_AND_ASSIGN(auto ref_env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(
      auto stock, CreateLlmLiteRtCompiledModelExecutor(
                      MakeCpuSettings(model_path), ref_env, *ref_resources));
  ExecutorPrefillParams pp;
  pp.SetWaitForCompletion(true);
  ASSERT_OK(stock->Prefill(MakeTokenInputs(prompt), pp));
  std::vector<int> expected;
  for (int i = 0; i < kDecodeSteps; ++i) {
    ASSERT_OK_AND_ASSIGN(auto out, stock->Decode());
    expected.push_back(out[0][0]);
  }

  ASSERT_OK_AND_ASSIGN(auto resources,
                       FakeLmResources::Create(model_path, std::nullopt,
                                               metadata));
  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path),
                                            *resources, /*max_slots=*/2));
  ASSERT_OK_AND_ASSIGN(int slot, pool->AcquireSlot());
  SlotExecutor exec(pool, slot);
  ASSERT_OK_AND_ASSIGN(
      auto actual, RunOnSlotExecutor(exec, prompt, kDecodeSteps,
                                     SamplingMode::kGreedy, /*seed=*/0));
  EXPECT_THAT(actual, ElementsAreArray(expected));
}

TEST(SlotExecutorTest, OutOfScopeOperationsFailNamingEnvVar) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  ASSERT_OK_AND_ASSIGN(auto resources, FakeLmResources::Create(model_path));
  ASSERT_OK_AND_ASSIGN(
      auto pool, SlotPool::CreateStandalone(MakeCpuSettings(model_path),
                                            *resources, /*max_slots=*/2));
  ASSERT_OK_AND_ASSIGN(int slot, pool->AcquireSlot());
  SlotExecutor exec(pool, slot);

  // MTP requested in Decode params.
  ExecutorDecodeParams mtp_params;
  mtp_params.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOn});
  EXPECT_THAT(exec.Decode(mtp_params),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));

  // VerifyDraft (speculative decoding).
  EXPECT_THAT(exec.VerifyDraft({1, 2}, ExecutorDecodeParams()),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));

  // DecodeLogits and Decode(inputs, output_logits).
  ExecutorInputs token_inputs = MakeTokenInputs({1, 2});
  EXPECT_THAT(exec.DecodeLogits(token_inputs),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
  TensorBuffer dummy_logits;
  EXPECT_THAT(exec.Decode(token_inputs, dummy_logits),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));

  // Vision / audio Prefill and FillVisionEmbeddings.
  ExecutorVisionData empty_vision;
  ExecutorInputs vision_inputs(std::nullopt, std::move(empty_vision),
                               std::nullopt);
  EXPECT_THAT(exec.Prefill(vision_inputs),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
  ExecutorAudioData empty_audio;
  ExecutorInputs audio_inputs(std::nullopt, std::nullopt,
                              std::move(empty_audio));
  EXPECT_THAT(exec.Prefill(audio_inputs),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
  ExecutorVisionData vision_data;
  EXPECT_THAT(exec.FillVisionEmbeddings(vision_data, /*image_index=*/0),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));

  // LoRA.
  EXPECT_THAT(exec.CreateNewContext(/*lora_id=*/1, RuntimeConfig{}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));

  // >1 output candidate via RuntimeConfig.
  RuntimeConfig multi_head_cfg;
  multi_head_cfg.output_heads = 2;
  EXPECT_THAT(exec.UpdateRuntimeConfig(multi_head_cfg),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("LITERT_NVIDIA_EXECUTOR_SLOTS")));
}

TEST(SlotExecutorTest, HostProfilingSerializesWithConcurrentDecode) {
  const std::string model_path = TestdataPath("checksum_fake_lm.tflite");
  LlmExecutorSettings settings = MakeCpuSettings(model_path);
  AdvancedSettings advanced =
      settings.GetAdvancedSettings().value_or(AdvancedSettings());
  advanced.enable_profiling = true;
  settings.SetAdvancedSettings(advanced);

  ASSERT_OK_AND_ASSIGN(auto resources, FakeLmResources::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto pool, SlotPool::CreateStandalone(
                                      settings, *resources, /*max_slots=*/2));
  ASSERT_OK_AND_ASSIGN(int slot0, pool->AcquireSlot());
  ASSERT_OK_AND_ASSIGN(int slot1, pool->AcquireSlot());
  SlotExecutor exec0(pool, slot0);
  SlotExecutor exec1(pool, slot1);

  absl::Notification profiler_ready;
  std::atomic<bool> decode_done{false};
  absl::StatusOr<std::vector<int>> decode_result;
  std::thread decoder([&] {
    profiler_ready.WaitForNotification();
    decode_result = RunOnSlotExecutor(exec0, {1, 2, 3}, /*num_decode_steps=*/16,
                                      SamplingMode::kGreedy, /*seed=*/0);
    decode_done.store(true, std::memory_order_release);
  });

  int concurrent_iterations = 0;
  absl::Status profiling_status;
  profiler_ready.Notify();
  do {
    profiling_status = exec1.StartProfiling();
    if (!profiling_status.ok()) {
      break;
    }
    profiling_status = exec1.StopProfiling();
    if (!profiling_status.ok()) {
      break;
    }
    auto summary = exec1.GetProfileSummary();
    if (!summary.ok()) {
      profiling_status = summary.status();
      break;
    }
    ++concurrent_iterations;
    std::this_thread::yield();
  } while (!decode_done.load(std::memory_order_acquire));
  decoder.join();

  ASSERT_OK(profiling_status);
  EXPECT_GT(concurrent_iterations, 0);
  ASSERT_OK(decode_result);
  EXPECT_THAT(*decode_result, SizeIs(16));
  EXPECT_OK(exec1.StartProfiling());
  EXPECT_OK(exec1.StopProfiling());
  ASSERT_OK_AND_ASSIGN(std::string summary, exec1.GetProfileSummary());
  EXPECT_THAT(summary, Not(IsEmpty()));
}

// Compile-time check that `SlotExecutor` overrides all key `LlmExecutor`
// virtual methods instead of silently inheriting base defaults.
template <typename T>
struct ClassOf;
template <typename R, typename C, typename... Args>
struct ClassOf<R (C::*)(Args...)> {
  using Type = C;
};
template <typename R, typename C, typename... Args>
struct ClassOf<R (C::*)(Args...) const> {
  using Type = C;
};

#define EXPECT_SLOT_OVERRIDDEN(name)                                           \
  static_assert(                                                               \
      std::is_same_v<ClassOf<decltype(&SlotExecutor::name)>::Type,             \
                     SlotExecutor>,                                            \
      "SlotExecutor must override " #name ".")

EXPECT_SLOT_OVERRIDDEN(DecodeLogits);
EXPECT_SLOT_OVERRIDDEN(GetLlmExecutorProperties);
EXPECT_SLOT_OVERRIDDEN(VerifyDraft);
EXPECT_SLOT_OVERRIDDEN(ExecutorBackendName);
EXPECT_SLOT_OVERRIDDEN(GetVocabSize);
EXPECT_SLOT_OVERRIDDEN(GetCurrentStep);
EXPECT_SLOT_OVERRIDDEN(SetCurrentStep);
EXPECT_SLOT_OVERRIDDEN(GetExecutorSettings);
EXPECT_SLOT_OVERRIDDEN(ValidateConfig);
EXPECT_SLOT_OVERRIDDEN(UpdateExecutorSettings);
EXPECT_SLOT_OVERRIDDEN(GetRuntimeConfig);
EXPECT_SLOT_OVERRIDDEN(UpdateRuntimeConfig);
EXPECT_SLOT_OVERRIDDEN(GetRuntimeState);
EXPECT_SLOT_OVERRIDDEN(UpdateRuntimeState);
EXPECT_SLOT_OVERRIDDEN(GetProcessedTokens);
EXPECT_SLOT_OVERRIDDEN(GetEnvironment);
EXPECT_SLOT_OVERRIDDEN(SetRunOptions);
EXPECT_SLOT_OVERRIDDEN(FillVisionEmbeddings);
EXPECT_SLOT_OVERRIDDEN(Reset);
EXPECT_SLOT_OVERRIDDEN(CreateNewContext);
EXPECT_SLOT_OVERRIDDEN(CloneContext);
EXPECT_SLOT_OVERRIDDEN(SaveContext);
EXPECT_SLOT_OVERRIDDEN(StartProfiling);
EXPECT_SLOT_OVERRIDDEN(StopProfiling);
EXPECT_SLOT_OVERRIDDEN(GetProfileSummary);
EXPECT_SLOT_OVERRIDDEN(GetExecutorStats);
EXPECT_SLOT_OVERRIDDEN(ResetExecutorStats);
EXPECT_SLOT_OVERRIDDEN(GetCumulativeExecutorStats);

}  // namespace
}  // namespace litert::lm::nvidia
