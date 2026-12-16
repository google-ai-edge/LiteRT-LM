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

#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"

#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/status_macros.h"

namespace litert::lm::nvidia {
namespace {

constexpr char kTestdataDir[] =
    "litert_lm/runtime/executor/nvidia/stateful_mtp/testdata";

int TokenAt(absl::Span<const int> context, int index) {
  return index >= 0 ? context[index] : 0;
}

int PleScalarAt(absl::Span<const int> context, int index) {
  if (index < 0) return 0;
  return TokenAt(context, index - 2) + 2 * TokenAt(context, index - 1) +
         3 * TokenAt(context, index);
}

void AddStateBuffer(proto::LlmExecutorMetadata& llm_metadata,
                    absl::string_view name, proto::StateBuffer::Type type,
                    int sequence_axis) {
  proto::StateBuffer* state_buffer = llm_metadata.add_state_buffers();
  state_buffer->set_prefill_input_name(name);
  state_buffer->set_prefill_output_name(name);
  state_buffer->set_decode_input_name(name);
  state_buffer->set_decode_output_name(name);
  state_buffer->set_type(type);
  if (sequence_axis >= 0) state_buffer->set_sequence_axis(sequence_axis);
}

}  // namespace

std::string FakeModelPath(absl::string_view file_name) {
  return (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
          std::string(file_name))
      .string();
}

int FakeBaseNextToken(absl::Span<const int> context) {
  const int n = static_cast<int>(context.size());
  const int pos = n - 1;
  const int kv_sum = std::accumulate(context.begin(), context.end(), 0);
  const int r_sum = 2 * kv_sum + n;
  const int c_sum = PleScalarAt(context, pos);
  const int ple_c_sum =
      PleScalarAt(context, pos - 1) + 2 * PleScalarAt(context, pos);
  const int completed_tokens =
      ((pos + 1) / kFakeBlockRingSize) * kFakeBlockRingSize;
  int block_sum = 0;
  for (int i = 0; i < completed_tokens; ++i) {
    block_sum += 5 * context[i] + 7 * (i + 1);
  }
  const int checksum = kv_sum + pos + r_sum + c_sum + ple_c_sum + block_sum;
  return ((checksum % kFakeVocabSize) + kFakeVocabSize) % kFakeVocabSize;
}

std::vector<int> FakeBaseContinuation(std::vector<int> start, int num_tokens) {
  for (int i = 0; i < num_tokens; ++i) {
    start.push_back(FakeBaseNextToken(start));
  }
  return start;
}

proto::ExecutorMetadata FakeBaseExecutorMetadata() {
  proto::ExecutorMetadata metadata;
  proto::LlmExecutorMetadata& llm_metadata =
      *metadata.mutable_llm_executor_metadata();
  AddStateBuffer(llm_metadata, "kv_cache_k_0",
                 proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE,
                 /*sequence_axis=*/2);
  AddStateBuffer(llm_metadata, "kv_cache_v_0",
                 proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE,
                 /*sequence_axis=*/2);
  AddStateBuffer(llm_metadata, "kv_cache_r_0",
                 proto::StateBuffer::TYPE_LINEAR_ATTENTION,
                 /*sequence_axis=*/-1);
  AddStateBuffer(llm_metadata, "kv_cache_c_0",
                 proto::StateBuffer::TYPE_LINEAR_ATTENTION,
                 /*sequence_axis=*/-1);
  AddStateBuffer(llm_metadata, "kv_cache_ple_c_0_0",
                 proto::StateBuffer::TYPE_LINEAR_ATTENTION,
                 /*sequence_axis=*/-1);
  AddStateBuffer(llm_metadata, "kv_cache_idx_ring_k_1",
                 proto::StateBuffer::TYPE_LINEAR_ATTENTION,
                 /*sequence_axis=*/-1);
  AddStateBuffer(llm_metadata, "kv_cache_idx_block_k_1",
                 proto::StateBuffer::TYPE_LINEAR_ATTENTION,
                 /*sequence_axis=*/-1);
  return metadata;
}

FakeStatefulModelResources::FakeStatefulModelResources(
    Model base_model, std::optional<Model> embedder,
    std::optional<Model> ple_embedder, std::optional<Model> drafter,
    std::optional<std::string> drafter_bytes,
    std::optional<proto::ExecutorMetadata> executor_metadata)
    : base_model_(std::move(base_model)),
      embedder_(std::move(embedder)),
      ple_embedder_(std::move(ple_embedder)),
      drafter_(std::move(drafter)),
      drafter_bytes_(std::move(drafter_bytes)),
      executor_metadata_(std::move(executor_metadata)) {}

absl::StatusOr<std::unique_ptr<FakeStatefulModelResources>>
FakeStatefulModelResources::Create(const FakeStatefulModelBundle& bundle) {
  LITERT_ASSIGN_OR_RETURN(
      Model base_model,
      Model::CreateFromFile(FakeModelPath(bundle.base_model_file)));
  std::optional<Model> embedder;
  if (bundle.embedder_file.has_value()) {
    LITERT_ASSIGN_OR_RETURN(
        embedder, Model::CreateFromFile(FakeModelPath(*bundle.embedder_file)));
  }
  std::optional<Model> ple_embedder;
  if (bundle.ple_embedder_file.has_value()) {
    LITERT_ASSIGN_OR_RETURN(
        ple_embedder,
        Model::CreateFromFile(FakeModelPath(*bundle.ple_embedder_file)));
  }
  std::optional<Model> drafter;
  std::optional<std::string> drafter_bytes;
  if (bundle.drafter_file.has_value()) {
    const std::string drafter_path = FakeModelPath(*bundle.drafter_file);
    LITERT_ASSIGN_OR_RETURN(drafter, Model::CreateFromFile(drafter_path));
    std::ifstream in(drafter_path, std::ios::binary);
    if (!in.is_open()) {
      return absl::NotFoundError("Failed to read fake drafter file.");
    }
    drafter_bytes.emplace(std::istreambuf_iterator<char>(in),
                          std::istreambuf_iterator<char>());
  }
  return absl::WrapUnique(new FakeStatefulModelResources(
      std::move(base_model), std::move(embedder), std::move(ple_embedder),
      std::move(drafter), std::move(drafter_bytes), bundle.executor_metadata));
}

bool FakeStatefulModelResources::HasTFLiteModel(
    proto::LlmMetadata::TfLiteModelType model_type) {
  switch (model_type) {
    case proto::LlmMetadata::TF_LITE_PREFILL_DECODE:
      return true;
    case proto::LlmMetadata::TF_LITE_EMBEDDER:
      return embedder_.has_value();
    case proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER:
      return ple_embedder_.has_value();
    case proto::LlmMetadata::TF_LITE_MTP_DRAFTER:
      return drafter_.has_value();
    default:
      return false;
  }
}

absl::StatusOr<const Model*> FakeStatefulModelResources::GetTFLiteModel(
    proto::LlmMetadata::TfLiteModelType model_type) {
  switch (model_type) {
    case proto::LlmMetadata::TF_LITE_PREFILL_DECODE:
      return &base_model_;
    case proto::LlmMetadata::TF_LITE_EMBEDDER:
      if (embedder_.has_value()) return &*embedder_;
      break;
    case proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER:
      if (ple_embedder_.has_value()) return &*ple_embedder_;
      break;
    case proto::LlmMetadata::TF_LITE_MTP_DRAFTER:
      if (drafter_.has_value()) return &*drafter_;
      break;
    default:
      break;
  }
  return absl::NotFoundError("Fake model bundle has no such section.");
}

absl::StatusOr<absl::string_view>
FakeStatefulModelResources::GetTFLiteModelBuffer(
    proto::LlmMetadata::TfLiteModelType model_type) {
  if (model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER &&
      drafter_bytes_.has_value()) {
    return absl::string_view(*drafter_bytes_);
  }
  return absl::NotFoundError("Fake model bundle has no buffer for section.");
}

absl::StatusOr<std::unique_ptr<Tokenizer>>
FakeStatefulModelResources::GetTokenizer() {
  return absl::UnimplementedError("Fake model bundle has no tokenizer.");
}

absl::StatusOr<const proto::LlmMetadata*>
FakeStatefulModelResources::GetLlmMetadata() {
  return absl::UnimplementedError("Fake model bundle has no LLM metadata.");
}

absl::StatusOr<const proto::ExecutorMetadata*>
FakeStatefulModelResources::GetExecutorMetadata() {
  if (!executor_metadata_.has_value()) {
    return absl::UnimplementedError(
        "Fake model bundle has no executor metadata.");
  }
  return &*executor_metadata_;
}

}  // namespace litert::lm::nvidia
