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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_FAKE_MODEL_TEST_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_FAKE_MODEL_TEST_UTILS_H_

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_model.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"

namespace litert::lm::nvidia {

// Shared dimensions and reference helpers for the fake models under
// `stateful_mtp/testdata/`.
inline constexpr int kFakeVocabSize = 32;
inline constexpr int kFakeContextSize = 64;
inline constexpr int kFakePrefillLength = 8;
inline constexpr int kFakeEmbedDim = 4;
inline constexpr int kFakeHiddenDim = 7;
inline constexpr int kFakeBlockRingSize = 4;
inline constexpr int kFakeNumBlocks = kFakeContextSize / kFakeBlockRingSize;
inline constexpr int kFakeDrafterRingSize = 6;
inline constexpr int kFakeDrafterPrimeRows = 4;
inline constexpr float kFakeDrafterMaskedValue = -45824.0f;

// Returns the runfiles path to `file_name` under `stateful_mtp/testdata/`.
std::string FakeModelPath(absl::string_view file_name);

// Returns the exact next token predicted by `fake_base.tflite` after `context`.
int FakeBaseNextToken(absl::Span<const int> context);

// Returns `start` followed by `num_tokens` greedy predictions of
// `fake_base.tflite`.
std::vector<int> FakeBaseContinuation(std::vector<int> start, int num_tokens);

// Returns the `ExecutorMetadata` describing the seven state buffers of
// `fake_base.tflite`.
proto::ExecutorMetadata FakeBaseExecutorMetadata();

// Files loaded into a `FakeStatefulModelResources` bundle.
struct FakeStatefulModelBundle {
  std::string base_model_file = "fake_base.tflite";
  std::optional<std::string> embedder_file = "fake_embedder.tflite";
  std::optional<std::string> ple_embedder_file = "fake_ple_embedder.tflite";
  std::optional<std::string> drafter_file;
  std::optional<proto::ExecutorMetadata> executor_metadata =
      FakeBaseExecutorMetadata();
};

// In-memory `ModelResources` backed by fake `.tflite` test files.
class FakeStatefulModelResources : public ModelResources {
 public:
  static absl::StatusOr<std::unique_ptr<FakeStatefulModelResources>> Create(
      const FakeStatefulModelBundle& bundle = {});

  using ModelResources::HasTFLiteModel;
  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType model_type) override;

  using ModelResources::GetTFLiteModel;
  absl::StatusOr<const Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType model_type) override;

  using ModelResources::GetTFLiteModelBuffer;
  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      proto::LlmMetadata::TfLiteModelType model_type) override;

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override;
  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override;
  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata() override;

 private:
  FakeStatefulModelResources(
      Model base_model, std::optional<Model> embedder,
      std::optional<Model> ple_embedder, std::optional<Model> drafter,
      std::optional<std::string> drafter_bytes,
      std::optional<proto::ExecutorMetadata> executor_metadata);

  Model base_model_;
  std::optional<Model> embedder_;
  std::optional<Model> ple_embedder_;
  std::optional<Model> drafter_;
  std::optional<std::string> drafter_bytes_;
  std::optional<proto::ExecutorMetadata> executor_metadata_;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_FAKE_MODEL_TEST_UTILS_H_
