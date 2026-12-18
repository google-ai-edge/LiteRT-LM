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

#include "runtime/executor/sequential_mtp_draft_proposer.h"

#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <functional>
#include <ios>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/mtp_draft_proposer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

using ::testing::HasSubstr;
using ::testing::status::StatusIs;

// The fake sequential MTP drafter of runtime/testdata; see
// generate_checksum_fake_lm.py. Its base model has a vocabulary of 32 tokens
// and a verify signature of width 4.
constexpr int kVocabSize = 32;
constexpr int kVerifyWidth = 4;
constexpr absl::string_view kDrafter = "checksum_fake_lm_mtp_drafter.tflite";

std::string FakeLmModelPath(absl::string_view file_name) {
  return (std::filesystem::path(::testing::SrcDir()) /
          "litert_lm/runtime/testdata" /
          std::string(file_name))
      .string();
}

// Returns an edit of a drafter model that renames the input or output `name`
// of its signature, so that the proposer does not find it.
std::function<void(tflite::ModelT&)> RenameTensor(absl::string_view name) {
  return [name](tflite::ModelT& model) {
    for (auto& signature : model.signature_defs) {
      for (auto* tensors : {&signature->inputs, &signature->outputs}) {
        for (auto& tensor : *tensors) {
          if (tensor->name == name) {
            tensor->name = absl::StrCat("other_", name);
          }
        }
      }
    }
  };
}

// Returns an edit of a drafter model that makes the input `name` of its
// signature a tensor of `type`.
std::function<void(tflite::ModelT&)> SetInputType(absl::string_view name,
                                                  tflite::TensorType type) {
  return [name, type](tflite::ModelT& model) {
    for (auto& signature : model.signature_defs) {
      for (auto& input : signature->inputs) {
        if (input->name == name) {
          model.subgraphs[signature->subgraph_index]
              ->tensors[input->tensor_index]
              ->type = type;
        }
      }
    }
  };
}

class SequentialMtpDraftProposerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    env_ = std::make_unique<Environment>(std::move(env));
    LITERT_ASSERT_OK_AND_ASSIGN(auto embedder,
                                Model::CreateFromFile(FakeLmModelPath(
                                    "checksum_fake_lm_embedder.tflite")));
    embedder_ = std::make_unique<Model>(std::move(embedder));
    ASSERT_OK_AND_ASSIGN(
        embedding_lookup_,
        EmbeddingLookupManager::Create(*env_, embedder_.get(),
                                       /*fully_supports_multi_modal=*/false));
    ASSERT_OK_AND_ASSIGN(auto model_assets,
                         ModelAssets::Create(FakeLmModelPath(kDrafter)));
    ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                            model_assets, Backend::CPU));
    settings_ = std::make_unique<LlmExecutorSettings>(std::move(settings));
  }

  // Compiles the drafter model into `drafter_model_`, after `edit` changed it.
  void CompileDrafter(const std::function<void(tflite::ModelT&)>& edit =
                          [](tflite::ModelT&) {}) {
    std::ifstream file(FakeLmModelPath(kDrafter), std::ios::binary);
    const std::vector<uint8_t> bytes(std::istreambuf_iterator<char>(file), {});
    ASSERT_FALSE(bytes.empty());
    std::unique_ptr<tflite::ModelT> model(
        tflite::GetModel(bytes.data())->UnPack());
    edit(*model);
    flatbuffers::FlatBufferBuilder builder;
    tflite::FinishModelBuffer(builder,
                              tflite::Model::Pack(builder, model.get()));
    // The model of an earlier call reads the buffer until it is destroyed.
    drafter_model_.reset();
    drafter_model_bytes_.assign(builder.GetBufferPointer(),
                                builder.GetBufferPointer() + builder.GetSize());
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto compiled_model,
        CompiledModel::Create(*env_,
                              BufferRef<uint8_t>(drafter_model_bytes_.data(),
                                                 drafter_model_bytes_.size()),
                              HwAccelerators::kCpu));
    drafter_model_ = std::make_unique<CompiledModel>(std::move(compiled_model));
  }

  // Returns the parameters of a proposer for `drafter_model_` and the fake
  // base model.
  MtpDraftProposerParams Params() {
    return MtpDraftProposerParams{
        .env = *env_,
        .drafter_model = *drafter_model_,
        .executor_settings = *settings_,
        .embedding_manager = *embedding_lookup_,
        .verify_width = kVerifyWidth,
        .vocab_size = kVocabSize,
    };
  }

  std::unique_ptr<Environment> env_;
  std::unique_ptr<Model> embedder_;
  std::unique_ptr<EmbeddingLookupManager> embedding_lookup_;
  std::unique_ptr<LlmExecutorSettings> settings_;
  // The drafter model, and the flatbuffer that it reads.
  std::vector<uint8_t> drafter_model_bytes_;
  std::unique_ptr<CompiledModel> drafter_model_;
};

TEST_F(SequentialMtpDraftProposerTest, DraftsAsManyTokensAsTheVerifyPassTakes) {
  ASSERT_NO_FATAL_FAILURE(CompileDrafter());
  // The verify pass also takes the pending token.
  for (int verify_width : {2, 4, 6}) {
    MtpDraftProposerParams params = Params();
    params.verify_width = verify_width;
    ASSERT_OK_AND_ASSIGN(auto proposer,
                         SequentialMtpDraftProposer::Create(params));
    EXPECT_EQ(proposer->num_drafts(), verify_width - 1);
  }
}

TEST_F(SequentialMtpDraftProposerTest, NeedsAVerifyPassWithRoomForADraft) {
  ASSERT_NO_FATAL_FAILURE(CompileDrafter());
  MtpDraftProposerParams params = Params();
  params.verify_width = 1;
  EXPECT_THAT(SequentialMtpDraftProposer::Create(params),
              StatusIs(absl::StatusCode::kInternal));
}

TEST_F(SequentialMtpDraftProposerTest, RejectsAnotherVocabulary) {
  ASSERT_NO_FATAL_FAILURE(CompileDrafter());
  MtpDraftProposerParams params = Params();
  params.vocab_size = 16;
  EXPECT_THAT(SequentialMtpDraftProposer::Create(params),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("vocabulary size")));
}

TEST_F(SequentialMtpDraftProposerTest, NeedsTheLogits) {
  ASSERT_NO_FATAL_FAILURE(CompileDrafter(RenameTensor("logits")));
  EXPECT_THAT(
      SequentialMtpDraftProposer::Create(Params()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("logits")));
}

TEST_F(SequentialMtpDraftProposerTest, NeedsTheActivationsAndThePosition) {
  for (absl::string_view input_name : {"activations", "input_pos"}) {
    SCOPED_TRACE(input_name);
    ASSERT_NO_FATAL_FAILURE(CompileDrafter(RenameTensor(input_name)));
    EXPECT_THAT(SequentialMtpDraftProposer::Create(Params()),
                StatusIs(absl::StatusCode::kNotFound,
                         HasSubstr(absl::StrCat("\"", input_name, "\""))));
  }
}

// The proposer writes float32 embeddings and activations into the input.
TEST_F(SequentialMtpDraftProposerTest, NeedsFloat32Activations) {
  ASSERT_NO_FATAL_FAILURE(
      CompileDrafter(SetInputType("activations", tflite::TensorType_INT32)));
  EXPECT_THAT(SequentialMtpDraftProposer::Create(Params()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("drafter activations type")));
}

}  // namespace
}  // namespace litert::lm
