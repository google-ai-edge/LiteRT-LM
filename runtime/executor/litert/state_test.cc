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

#include "runtime/executor/litert/state.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/components/model_resources_litert_lm.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/litert_lm_loader.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::status::StatusIs;

constexpr char kTestStaticModelPath[] =
    "litert_lm/runtime/testdata/test_lm.litertlm";

// Test model with dynamic sequence and context length dimensions.
constexpr char kTestDynamicModelPath[] =
    "litert_lm/runtime/testdata/test_lm_dynamic.litertlm";

constexpr absl::string_view kDecodeSignatureRunner = "decode";
constexpr absl::string_view kPrefillSignatureRunner = "prefill";

class CompiledModelTest : public CompiledModel {
 public:
  using CompiledModel::CompiledModel;
  using CompiledModel::Create;
};

class LitertStateTest : public ::testing::Test {
 protected:
  void SetUpKV(const std::string& model_path,
               LitertState::AllocationPolicy allocation_policy, int batch_size,
               const proto::ExecutorMetadata* executor_metadata = nullptr,
               bool clear_kv_cache_before_prefill = true) {
    auto path = std::filesystem::path(::testing::SrcDir()) /
                std::filesystem::path(model_path);
    ASSERT_OK_AND_ASSIGN(auto scoped_file, ScopedFile::Open(path.string()));
    ASSERT_OK_AND_ASSIGN(auto loader,
                         LitertLmLoader::Create(std::move(scoped_file)));
    ASSERT_OK_AND_ASSIGN(resources_,
                         ModelResourcesLitertLm::Create(std::move(loader)));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto env, Environment::Create(std::vector<Environment::Option>()));
    env_ = std::move(env);
    ASSERT_OK_AND_ASSIGN(
        litert_model_,
        resources_->GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
    LITERT_ASSERT_OK_AND_ASSIGN(auto compilation_options, Options::Create());
    compilation_options.SetHardwareAccelerators(HwAccelerators::kCpu);
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto compiled_model,
        CompiledModelTest::Create(*env_, litert_model_->Get(),
                                  compilation_options));
    compiled_model_ = std::move(compiled_model);
    ASSERT_OK_AND_ASSIGN(
        kv_cache_,
        LitertState::Create(*env_, *compiled_model_, kDecodeSignatureRunner,
                            executor_metadata, allocation_policy, batch_size,
                            clear_kv_cache_before_prefill));
  }

  std::unique_ptr<ModelResources> resources_;
  const litert::Model* litert_model_;
  std::optional<Environment> env_;
  std::optional<CompiledModel> compiled_model_;
  std::unique_ptr<LitertState> kv_cache_;
};

#ifndef _WIN32
TEST_F(LitertStateTest, CanCreateKVWithDynamicModel) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestDynamicModelPath,
                                  LitertState::AllocationPolicy::kPingPong,
                                  /*batch_size=*/1));
  EXPECT_EQ(kv_cache_->GetNumEntries(), 1);
}
#endif  // !_WIN32

TEST_F(LitertStateTest, CanCreateKVWithStaticModelOutOfPlace) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kPingPong,
                                  /*batch_size=*/1));
  EXPECT_EQ(kv_cache_->GetNumEntries(), 128);
}

TEST_F(LitertStateTest, CanCreateKVWithStaticModelInPlace) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1));
  EXPECT_EQ(kv_cache_->GetNumEntries(), 128);
  EXPECT_TRUE(kv_cache_->IsRewindable());
}

TEST_F(LitertStateTest, CanCreateKVWithClearFlagFalse) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1,
                                  /*executor_metadata=*/nullptr,
                                  /*clear_kv_cache_before_prefill=*/false));
  EXPECT_EQ(kv_cache_->GetNumEntries(), 128);
}

TEST_F(LitertStateTest, SerializeNotSupported) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1));
  EXPECT_THAT(kv_cache_->Serialize(),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(LitertStateTest, LoadNotSupported) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1));
  EXPECT_THAT(kv_cache_->Load(""), StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(LitertStateTest, StaticKVNotResizeable) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1));
  EXPECT_THAT(kv_cache_->Resize(*compiled_model_, kDecodeSignatureRunner, 100),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(LitertStateTest, InplaceDynamicKVResizeable) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestDynamicModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1));
  EXPECT_EQ(kv_cache_->GetNumEntries(), 1);
  EXPECT_OK(kv_cache_->Resize(*compiled_model_, kDecodeSignatureRunner, 100));
  EXPECT_EQ(kv_cache_->GetNumEntries(), 100);
}

TEST_F(LitertStateTest, OutOfPlaceDynamicKVNotResizeable) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestDynamicModelPath,
                                  LitertState::AllocationPolicy::kPingPong,
                                  /*batch_size=*/1));
  EXPECT_THAT(kv_cache_->Resize(*compiled_model_, kDecodeSignatureRunner, 100),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

void FillBuffer(TensorBuffer& buffer, uint8_t value) {
  LITERT_ASSERT_OK_AND_ASSIGN(size_t size, buffer.PackedSize());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto lock_and_addr,
      TensorBufferScopedLock::Create(buffer, TensorBuffer::LockMode::kWrite));
  std::memset(lock_and_addr.second, value, size);
}

void ExpectBufferFilledWith(TensorBuffer& buffer, uint8_t value) {
  LITERT_ASSERT_OK_AND_ASSIGN(size_t size, buffer.PackedSize());
  ASSERT_GT(size, 0u);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto lock_and_addr,
      TensorBufferScopedLock::Create(buffer, TensorBuffer::LockMode::kRead));
  const auto* data = static_cast<const uint8_t*>(lock_and_addr.second);
  for (size_t i = 0; i < size; ++i) {
    ASSERT_EQ(data[i], value) << "Mismatch at byte " << i;
  }
}

TEST_F(LitertStateTest, IsHostMemoryForCpuState) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kPingPong,
                                  /*batch_size=*/1));
  EXPECT_TRUE(kv_cache_->IsHostMemory());
}

TEST_F(LitertStateTest, GetStateBuffersDoesNotCommitTheRun) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kPingPong,
                                  /*batch_size=*/1));
  ASSERT_OK_AND_ASSIGN(auto run, kv_cache_->GetStateBuffers(
                                     *compiled_model_, kDecodeSignatureRunner));
  ASSERT_FALSE(run.input_buffers.empty());

  // A run that failed is not committed: the next one gets the same buffers.
  ASSERT_OK_AND_ASSIGN(
      auto same_run,
      kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  for (auto& [name, buffer] : run.input_buffers) {
    EXPECT_EQ(same_run.input_buffers.at(name).Get(), buffer.Get()) << name;
    EXPECT_EQ(same_run.output_buffers.at(name).Get(),
              run.output_buffers.at(name).Get())
        << name;
  }

  // After the commit, the next run reads what the run wrote, and writes the
  // buffers that the run read.
  kv_cache_->CommitRun();
  ASSERT_OK_AND_ASSIGN(
      auto next_run,
      kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  for (auto& [name, buffer] : run.input_buffers) {
    EXPECT_EQ(next_run.input_buffers.at(name).Get(),
              run.output_buffers.at(name).Get())
        << name;
    EXPECT_EQ(next_run.output_buffers.at(name).Get(), buffer.Get()) << name;
  }
}

TEST_F(LitertStateTest, CommitRunKeepsTheBuffersOfAnInplaceState) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1));
  ASSERT_OK_AND_ASSIGN(auto run, kv_cache_->GetStateBuffers(
                                     *compiled_model_, kDecodeSignatureRunner));
  ASSERT_FALSE(run.input_buffers.empty());
  kv_cache_->CommitRun();
  ASSERT_OK_AND_ASSIGN(
      auto next_run,
      kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  for (auto& [name, buffer] : run.input_buffers) {
    EXPECT_EQ(buffer.Get(), run.output_buffers.at(name).Get()) << name;
    EXPECT_EQ(next_run.input_buffers.at(name).Get(), buffer.Get()) << name;
    EXPECT_EQ(next_run.output_buffers.at(name).Get(), buffer.Get()) << name;
  }
}

TEST_F(LitertStateTest, GetCurrentBufferFollowsTheCommittedRunsWithPingPong) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kPingPong,
                                  /*batch_size=*/1));
  for (uint8_t run_value : {uint8_t{9}, uint8_t{5}}) {
    SCOPED_TRACE(::testing::Message() << "Run that writes " << int{run_value});
    // A run writes `run_value` into its output buffers.
    ASSERT_OK_AND_ASSIGN(
        auto run,
        kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
    ASSERT_FALSE(run.output_buffers.empty());
    for (auto& [_, buffer] : run.output_buffers) {
      ASSERT_NO_FATAL_FAILURE(FillBuffer(buffer, run_value));
    }
    // Until the run is committed, the current buffers are the ones it reads.
    for (auto& [name, read_buffer] : run.input_buffers) {
      ASSERT_OK_AND_ASSIGN(TensorBuffer current,
                           kv_cache_->GetCurrentBuffer(name));
      EXPECT_EQ(current.Get(), read_buffer.Get()) << name;
    }
    kv_cache_->CommitRun();
    // Then they are the ones that it wrote, however often they are asked for.
    for (int i = 0; i < 2; ++i) {
      for (auto& [name, written_buffer] : run.output_buffers) {
        ASSERT_OK_AND_ASSIGN(TensorBuffer current,
                             kv_cache_->GetCurrentBuffer(name));
        EXPECT_EQ(current.Get(), written_buffer.Get()) << name;
        ASSERT_NO_FATAL_FAILURE(ExpectBufferFilledWith(current, run_value))
            << name;
      }
    }
  }
}

TEST_F(LitertStateTest, GetCurrentBufferDoesNotChangeTheBuffersOfTheNextRun) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kPingPong,
                                  /*batch_size=*/1));
  ASSERT_OK_AND_ASSIGN(auto run, kv_cache_->GetStateBuffers(
                                     *compiled_model_, kDecodeSignatureRunner));
  kv_cache_->CommitRun();
  absl::flat_hash_map<std::string, LiteRtTensorBuffer> current_buffers;
  for (auto& [name, _] : run.output_buffers) {
    ASSERT_OK_AND_ASSIGN(TensorBuffer current,
                         kv_cache_->GetCurrentBuffer(name));
    current_buffers[name] = current.Get();
  }

  // The next run reads the current buffers and writes the other ones.
  ASSERT_OK_AND_ASSIGN(
      auto next_run,
      kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  ASSERT_EQ(next_run.input_buffers.size(), current_buffers.size());
  for (auto& [name, buffer] : next_run.input_buffers) {
    EXPECT_EQ(buffer.Get(), current_buffers.at(name)) << name;
    EXPECT_NE(next_run.output_buffers.at(name).Get(), current_buffers.at(name))
        << name;
  }
}

TEST_F(LitertStateTest, GetCurrentBufferReturnsTheOnlyBufferInPlace) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1));
  ASSERT_OK_AND_ASSIGN(auto run, kv_cache_->GetStateBuffers(
                                     *compiled_model_, kDecodeSignatureRunner));
  ASSERT_FALSE(run.output_buffers.empty());
  for (auto& [name, buffer] : run.output_buffers) {
    ASSERT_OK_AND_ASSIGN(TensorBuffer current,
                         kv_cache_->GetCurrentBuffer(name));
    EXPECT_EQ(current.Get(), buffer.Get()) << name;
    EXPECT_EQ(current.Get(), run.input_buffers.at(name).Get()) << name;
  }
}

TEST_F(LitertStateTest, GetCurrentBufferReturnsTheOnlyBufferGpuInPlace) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(
      kTestStaticModelPath, LitertState::AllocationPolicy::kGpuOptimizedInplace,
      /*batch_size=*/1));
  ASSERT_OK_AND_ASSIGN(auto run, kv_cache_->GetStateBuffers(
                                     *compiled_model_, kDecodeSignatureRunner));
  ASSERT_FALSE(run.output_buffers.empty());
  // A decode run binds the state as its outputs only, so its inputs can't tell
  // where the state is.
  for (auto& [name, buffer] : run.output_buffers) {
    EXPECT_FALSE(run.input_buffers.contains(name)) << name;
    ASSERT_OK_AND_ASSIGN(TensorBuffer current,
                         kv_cache_->GetCurrentBuffer(name));
    EXPECT_EQ(current.Get(), buffer.Get()) << name;
  }
}

TEST_F(LitertStateTest, GetCurrentBufferFailsForAnUnknownTensor) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1));
  EXPECT_THAT(kv_cache_->GetCurrentBuffer("not_a_state_tensor"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST_F(LitertStateTest, CopyContentsFromKeepsExistingBuffers) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LitertState> source,
      LitertState::Create(*env_, *compiled_model_, kDecodeSignatureRunner,
                          /*executor_metadata=*/nullptr,
                          LitertState::AllocationPolicy::kInplace,
                          /*batch_size=*/1));
  {
    ASSERT_OK_AND_ASSIGN(
        auto source_buffers,
        source->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
    ASSERT_FALSE(source_buffers.input_buffers.empty());
    for (auto& [_, buffer] : source_buffers.input_buffers) {
      ASSERT_NO_FATAL_FAILURE(FillBuffer(buffer, 7));
    }
  }
  ASSERT_OK_AND_ASSIGN(
      auto before,
      kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));

  ASSERT_OK(kv_cache_->CopyContentsFrom(*source));

  ASSERT_OK_AND_ASSIGN(
      auto after,
      kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  ASSERT_EQ(after.input_buffers.size(), before.input_buffers.size());
  for (auto& [name, buffer] : after.input_buffers) {
    // The underlying buffers must not be replaced, only their contents.
    EXPECT_EQ(buffer.Get(), before.input_buffers.at(name).Get()) << name;
    ASSERT_NO_FATAL_FAILURE(ExpectBufferFilledWith(buffer, 7)) << name;
  }
}

TEST_F(LitertStateTest, CopyContentsFromPreservesPingPongInputBank) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kPingPong,
                                  /*batch_size=*/1));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LitertState> source,
      LitertState::Create(*env_, *compiled_model_, kDecodeSignatureRunner,
                          /*executor_metadata=*/nullptr,
                          LitertState::AllocationPolicy::kPingPong,
                          /*batch_size=*/1));
  // Run one "step" on the source so that its latest state lives in bank 2,
  // which will be the input bank of the next step.
  {
    ASSERT_OK_AND_ASSIGN(
        auto step,
        source->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
    ASSERT_FALSE(step.output_buffers.empty());
    for (auto& [_, buffer] : step.output_buffers) {
      ASSERT_NO_FATAL_FAILURE(FillBuffer(buffer, 9));
    }
    source->CommitRun();
  }

  ASSERT_OK(kv_cache_->CopyContentsFrom(*source));

  ASSERT_OK_AND_ASSIGN(
      auto next,
      kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  ASSERT_FALSE(next.input_buffers.empty());
  for (auto& [name, buffer] : next.input_buffers) {
    ASSERT_NO_FATAL_FAILURE(ExpectBufferFilledWith(buffer, 9)) << name;
  }
}

// GPU command buffers prepared in advance rely on the next runs binding the
// same buffers as before, so restoring contents must not flip which bank the
// destination reads next, even if the source's bank parity differs.
TEST_F(LitertStateTest, CopyContentsFromKeepsDestinationPingPongBankParity) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kPingPong,
                                  /*batch_size=*/1));
  // Advance the destination by one step, so that it reads bank 2 next. The
  // buffers written in this step are the ones it must read in the next step,
  // while bank 1 becomes the inactive output bank.
  absl::flat_hash_map<std::string, LiteRtTensorBuffer> expected_next_inputs;
  absl::flat_hash_map<std::string, LiteRtTensorBuffer> expected_next_outputs;
  {
    ASSERT_OK_AND_ASSIGN(
        auto step,
        kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
    ASSERT_FALSE(step.input_buffers.empty());
    ASSERT_FALSE(step.output_buffers.empty());
    for (auto& [name, buffer] : step.input_buffers) {
      expected_next_outputs[name] = buffer.Get();
      ASSERT_NO_FATAL_FAILURE(FillBuffer(buffer, 7));
    }
    for (auto& [name, buffer] : step.output_buffers) {
      expected_next_inputs[name] = buffer.Get();
    }
    kv_cache_->CommitRun();
  }

  // The source runs two steps, so it reads bank 1 next, i.e. its parity
  // differs from the destination's. Its next input bank (bank 1) holds 3 and
  // its inactive bank (bank 2) holds 5.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LitertState> source,
      LitertState::Create(*env_, *compiled_model_, kDecodeSignatureRunner,
                          /*executor_metadata=*/nullptr,
                          LitertState::AllocationPolicy::kPingPong,
                          /*batch_size=*/1));
  ASSERT_TRUE(kv_cache_->CanCopyContentsFrom(*source));
  {
    ASSERT_OK_AND_ASSIGN(
        auto first_step,
        source->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
    for (auto& [_, buffer] : first_step.input_buffers) {
      ASSERT_NO_FATAL_FAILURE(FillBuffer(buffer, 3));
    }
    for (auto& [_, buffer] : first_step.output_buffers) {
      ASSERT_NO_FATAL_FAILURE(FillBuffer(buffer, 5));
    }
    source->CommitRun();
    // The second step.
    ASSERT_OK(
        source->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
    source->CommitRun();
  }

  ASSERT_OK(kv_cache_->CopyContentsFrom(*source));

  ASSERT_OK_AND_ASSIGN(
      auto next,
      kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  ASSERT_EQ(next.input_buffers.size(), expected_next_inputs.size());
  for (auto& [name, buffer] : next.input_buffers) {
    EXPECT_EQ(buffer.Get(), expected_next_inputs.at(name)) << name;
    ASSERT_NO_FATAL_FAILURE(ExpectBufferFilledWith(buffer, 3)) << name;
  }
  // The inactive bank is not copied and keeps its existing buffers untouched.
  ASSERT_EQ(next.output_buffers.size(), expected_next_outputs.size());
  for (auto& [name, buffer] : next.output_buffers) {
    EXPECT_EQ(buffer.Get(), expected_next_outputs.at(name)) << name;
    ASSERT_NO_FATAL_FAILURE(ExpectBufferFilledWith(buffer, 7)) << name;
  }
}

TEST_F(LitertStateTest, CopyContentsFromRejectsMismatchedAllocationPolicy) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LitertState> source,
      LitertState::Create(*env_, *compiled_model_, kDecodeSignatureRunner,
                          /*executor_metadata=*/nullptr,
                          LitertState::AllocationPolicy::kPingPong,
                          /*batch_size=*/1));
  EXPECT_FALSE(kv_cache_->CanCopyContentsFrom(*source));
  EXPECT_THAT(kv_cache_->CopyContentsFrom(*source),
              StatusIs(absl::StatusCode::kInternal));
}

#ifndef _WIN32
TEST_F(LitertStateTest, CopyContentsFromRejectsMismatchedNumEntries) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestDynamicModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1));
  ASSERT_OK_AND_ASSIGN(auto source_interface, kv_cache_->DeepCopy());
  auto* source = dynamic_cast<LitertState*>(source_interface.get());
  ASSERT_NE(source, nullptr);
  ASSERT_OK(source->Resize(*compiled_model_, kDecodeSignatureRunner, 16));
  EXPECT_FALSE(kv_cache_->CanCopyContentsFrom(*source));
  EXPECT_THAT(kv_cache_->CopyContentsFrom(*source),
              StatusIs(absl::StatusCode::kInternal));
}
#endif  // !_WIN32

// `SetUpKV` compiles on CPU (`kHostMemory`), so this test verifies that
// `CloneInternal` preserves `kPingPong` bank ordering and buffer isolation;
// device-to-host snapshot conversion and in-place hardware restoration are
// covered on GPU in
// `RestoreHostStateSnapshotIntoGpuExecutorPreservesGpuBuffers`.
TEST_F(LitertStateTest, DeepCopyToHostMemoryPreservesPingPongBanksAndContents) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kPingPong,
                                  /*batch_size=*/1));
  {
    ASSERT_OK_AND_ASSIGN(
        auto step,
        kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
    ASSERT_FALSE(step.input_buffers.empty());
    ASSERT_FALSE(step.output_buffers.empty());
    for (auto& [_, buffer] : step.input_buffers) {
      ASSERT_NO_FATAL_FAILURE(FillBuffer(buffer, 3));
    }
    for (auto& [_, buffer] : step.output_buffers) {
      ASSERT_NO_FATAL_FAILURE(FillBuffer(buffer, 11));
    }
    kv_cache_->CommitRun();
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LitertState> host_copy,
                       kv_cache_->DeepCopyToHostMemoryForTesting());
  ASSERT_NE(host_copy, nullptr);
  EXPECT_TRUE(host_copy->IsHostMemory());
  EXPECT_EQ(host_copy->GetBatchSize(), kv_cache_->GetBatchSize());
  EXPECT_EQ(host_copy->GetNumEntries(), kv_cache_->GetNumEntries());

  // Mutate original buffers after snapshot to verify deep-copy isolation.
  {
    ASSERT_OK_AND_ASSIGN(
        auto mutated,
        kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
    for (auto& [_, buffer] : mutated.input_buffers) {
      ASSERT_NO_FATAL_FAILURE(FillBuffer(buffer, 99));
    }
    for (auto& [_, buffer] : mutated.output_buffers) {
      ASSERT_NO_FATAL_FAILURE(FillBuffer(buffer, 99));
    }
  }

  ASSERT_OK_AND_ASSIGN(
      auto copy_step,
      host_copy->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  for (auto& [name, buffer] : copy_step.input_buffers) {
    ASSERT_NO_FATAL_FAILURE(ExpectBufferFilledWith(buffer, 11)) << name;
  }
  for (auto& [name, buffer] : copy_step.output_buffers) {
    ASSERT_NO_FATAL_FAILURE(ExpectBufferFilledWith(buffer, 3)) << name;
  }
}

TEST_F(LitertStateTest, ResetClearsOnlyLinearAttentionInplace) {
  proto::ExecutorMetadata metadata;
  auto* llm_metadata = metadata.mutable_llm_executor_metadata();

  auto* linear_attention = llm_metadata->add_state_buffers();
  linear_attention->set_decode_input_name("kv_cache_k_0");
  linear_attention->set_type(proto::StateBuffer::TYPE_LINEAR_ATTENTION);

  auto* global_value_cache = llm_metadata->add_state_buffers();
  global_value_cache->set_decode_input_name("kv_cache_v_0");
  global_value_cache->set_type(proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE);
  global_value_cache->set_sequence_axis(3);

  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1, &metadata));

  {
    ASSERT_OK_AND_ASSIGN(
        auto buffers,
        kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
    ASSERT_NO_FATAL_FAILURE(
        FillBuffer(buffers.input_buffers.at("kv_cache_k_0"), 11));
    ASSERT_NO_FATAL_FAILURE(
        FillBuffer(buffers.input_buffers.at("kv_cache_v_0"), 22));
  }

  ASSERT_OK(kv_cache_->Reset());

  ASSERT_OK_AND_ASSIGN(
      auto after,
      kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  ASSERT_NO_FATAL_FAILURE(
      ExpectBufferFilledWith(after.input_buffers.at("kv_cache_k_0"), 0));
  ASSERT_NO_FATAL_FAILURE(
      ExpectBufferFilledWith(after.input_buffers.at("kv_cache_v_0"), 22));
}

TEST_F(LitertStateTest, ResetLeavesLocalKvCacheUntouched) {
  proto::ExecutorMetadata metadata;
  auto* llm_metadata = metadata.mutable_llm_executor_metadata();

  auto* local_key_cache = llm_metadata->add_state_buffers();
  local_key_cache->set_decode_input_name("kv_cache_k_0");
  local_key_cache->set_type(proto::StateBuffer::TYPE_LOCAL_KEY_CACHE);
  local_key_cache->set_sequence_axis(2);

  auto* local_value_cache = llm_metadata->add_state_buffers();
  local_value_cache->set_decode_input_name("kv_cache_v_0");
  local_value_cache->set_type(proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE);
  local_value_cache->set_sequence_axis(3);

  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1, &metadata));

  {
    ASSERT_OK_AND_ASSIGN(
        auto buffers,
        kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
    ASSERT_NO_FATAL_FAILURE(
        FillBuffer(buffers.input_buffers.at("kv_cache_k_0"), 31));
    ASSERT_NO_FATAL_FAILURE(
        FillBuffer(buffers.input_buffers.at("kv_cache_v_0"), 41));
  }

  ASSERT_OK(kv_cache_->Reset());

  ASSERT_OK_AND_ASSIGN(
      auto after,
      kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  ASSERT_NO_FATAL_FAILURE(
      ExpectBufferFilledWith(after.input_buffers.at("kv_cache_k_0"), 31));
  ASSERT_NO_FATAL_FAILURE(
      ExpectBufferFilledWith(after.input_buffers.at("kv_cache_v_0"), 41));
}

TEST_F(LitertStateTest, ResetHeuristicKvOnlyLeavesBuffersUntouched) {
  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kInplace,
                                  /*batch_size=*/1));

  {
    ASSERT_OK_AND_ASSIGN(
        auto buffers,
        kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
    ASSERT_NO_FATAL_FAILURE(
        FillBuffer(buffers.input_buffers.at("kv_cache_k_0"), 17));
    ASSERT_NO_FATAL_FAILURE(
        FillBuffer(buffers.input_buffers.at("kv_cache_v_0"), 27));
  }

  ASSERT_OK(kv_cache_->Reset());

  ASSERT_OK_AND_ASSIGN(
      auto after,
      kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  ASSERT_NO_FATAL_FAILURE(
      ExpectBufferFilledWith(after.input_buffers.at("kv_cache_k_0"), 17));
  ASSERT_NO_FATAL_FAILURE(
      ExpectBufferFilledWith(after.input_buffers.at("kv_cache_v_0"), 27));
}

TEST_F(LitertStateTest, ResetPingPongClearsOnlyActiveInputBank) {
  proto::ExecutorMetadata metadata;
  auto* llm_metadata = metadata.mutable_llm_executor_metadata();

  auto* linear_attention = llm_metadata->add_state_buffers();
  linear_attention->set_decode_input_name("kv_cache_k_0");
  linear_attention->set_type(proto::StateBuffer::TYPE_LINEAR_ATTENTION);

  auto* global_value_cache = llm_metadata->add_state_buffers();
  global_value_cache->set_decode_input_name("kv_cache_v_0");
  global_value_cache->set_type(proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE);
  global_value_cache->set_sequence_axis(3);

  ASSERT_NO_FATAL_FAILURE(SetUpKV(kTestStaticModelPath,
                                  LitertState::AllocationPolicy::kPingPong,
                                  /*batch_size=*/1, &metadata));

  // Step 1 makes bank 2 the active input bank and bank 1 the inactive output
  // bank.
  {
    ASSERT_OK_AND_ASSIGN(
        auto step1,
        kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
    ASSERT_NO_FATAL_FAILURE(
        FillBuffer(step1.input_buffers.at("kv_cache_k_0"), 33));
    ASSERT_NO_FATAL_FAILURE(
        FillBuffer(step1.input_buffers.at("kv_cache_v_0"), 44));
    ASSERT_NO_FATAL_FAILURE(
        FillBuffer(step1.output_buffers.at("kv_cache_k_0"), 11));
    ASSERT_NO_FATAL_FAILURE(
        FillBuffer(step1.output_buffers.at("kv_cache_v_0"), 22));
    kv_cache_->CommitRun();
  }

  ASSERT_OK(kv_cache_->Reset());

  ASSERT_OK_AND_ASSIGN(
      auto step2,
      kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  // Active input bank (bank 2): only the linear-attention buffer was cleared.
  ASSERT_NO_FATAL_FAILURE(
      ExpectBufferFilledWith(step2.input_buffers.at("kv_cache_k_0"), 0));
  ASSERT_NO_FATAL_FAILURE(
      ExpectBufferFilledWith(step2.input_buffers.at("kv_cache_v_0"), 22));
  // Inactive output bank (bank 1): untouched.
  ASSERT_NO_FATAL_FAILURE(
      ExpectBufferFilledWith(step2.output_buffers.at("kv_cache_k_0"), 33));
  ASSERT_NO_FATAL_FAILURE(
      ExpectBufferFilledWith(step2.output_buffers.at("kv_cache_v_0"), 44));
}

TEST_F(LitertStateTest, ResetGpuOptimizedInplaceClearsOnlyLinearAttention) {
  proto::ExecutorMetadata metadata;
  auto* llm_metadata = metadata.mutable_llm_executor_metadata();

  auto* linear_attention = llm_metadata->add_state_buffers();
  linear_attention->set_decode_input_name("kv_cache_k_0");
  linear_attention->set_type(proto::StateBuffer::TYPE_LINEAR_ATTENTION);

  auto* local_value_cache = llm_metadata->add_state_buffers();
  local_value_cache->set_decode_input_name("kv_cache_v_0");
  local_value_cache->set_type(proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE);
  local_value_cache->set_sequence_axis(3);

  ASSERT_NO_FATAL_FAILURE(SetUpKV(
      kTestStaticModelPath, LitertState::AllocationPolicy::kGpuOptimizedInplace,
      /*batch_size=*/1, &metadata));

  {
    ASSERT_OK_AND_ASSIGN(
        auto buffers,
        kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
    ASSERT_NO_FATAL_FAILURE(
        FillBuffer(buffers.output_buffers.at("kv_cache_k_0"), 15));
    ASSERT_NO_FATAL_FAILURE(
        FillBuffer(buffers.output_buffers.at("kv_cache_v_0"), 25));
  }

  ASSERT_OK(kv_cache_->Reset());

  ASSERT_OK_AND_ASSIGN(
      auto after,
      kv_cache_->GetStateBuffers(*compiled_model_, kDecodeSignatureRunner));
  ASSERT_NO_FATAL_FAILURE(
      ExpectBufferFilledWith(after.output_buffers.at("kv_cache_k_0"), 0));
  ASSERT_NO_FATAL_FAILURE(
      ExpectBufferFilledWith(after.output_buffers.at("kv_cache_v_0"), 25));
}

}  // namespace
}  // namespace litert::lm
