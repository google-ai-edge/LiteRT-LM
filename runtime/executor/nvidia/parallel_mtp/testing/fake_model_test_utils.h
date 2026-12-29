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

// Shared fake-model dimensions, reference math, ModelResources bundles, and
// an independent mask oracle for parallel MTP drafter tests.

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PARALLEL_MTP_TESTING_FAKE_MODEL_TEST_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PARALLEL_MTP_TESTING_FAKE_MODEL_TEST_UTILS_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/nvidia/parallel_mtp/parallel_mtp_masks.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::lm::nvidia {

// Synthetic dimensions for one parallel MTP test fixture family under
// `parallel_mtp/testdata/`.
struct FakeParallelFamily {
  int vocab_size = 0;
  int global_context = 0;
  int local_ring = 0;
  int sliding_window = 0;
  int prefill_length = 0;
  int verify_width = 0;
  int slot_size = 0;
  int embed_dim = 0;
  int markov_top_k = 0;

  bool has_local_ring() const { return local_ring > 0; }
  bool has_markov_head() const { return markov_top_k > 0; }
  int default_draft_steps() const {
    return verify_width - 1 < slot_size ? verify_width - 1 : slot_size;
  }
  ParallelMtpGeometry geometry() const {
    return ParallelMtpGeometry{
        .slot_size = slot_size,
        .global_context = global_context,
        .local_ring = local_ring,
        .sliding_window = sliding_window,
    };
  }
};

// Family L: local ring + global KV caches, Markov AR head (gamma = 4 < n = 6).
inline constexpr FakeParallelFamily kFakeParallelFamilyL{
    .vocab_size = 32,
    .global_context = 64,
    .local_ring = 16,
    .sliding_window = 6,
    .prefill_length = 8,
    .verify_width = 5,
    .slot_size = 6,
    .embed_dim = 4,
    .markov_top_k = 4,
};

// Family G: global KV caches only, no Markov head (gamma = 3 == n = 3).
inline constexpr FakeParallelFamily kFakeParallelFamilyG{
    .vocab_size = 24,
    .global_context = 48,
    .local_ring = 0,
    .sliding_window = 0,
    .prefill_length = 8,
    .verify_width = 5,
    .slot_size = 3,
    .embed_dim = 4,
    .markov_top_k = 0,
};

// Returns the runfiles path to `file_name` under `parallel_mtp/testdata/`.
std::string FakeParallelModelPath(absl::string_view file_name);

// Returns the exact next token predicted by `family`'s fake base model after
// `context` (which must be non-empty).
int FakeParallelNextToken(const FakeParallelFamily& family,
                          absl::Span<const int> context);

// Returns `start` followed by `num_tokens` greedy predictions of `family`'s
// fake base model.
std::vector<int> FakeParallelContinuation(const FakeParallelFamily& family,
                                          std::vector<int> start,
                                          int num_tokens);

// Returns the `ExecutorMetadata` describing the KV state buffers and attention
// mask settings of `family`'s fake base model.
proto::ExecutorMetadata FakeParallelExecutorMetadata(
    const FakeParallelFamily& family);

// Files loaded into a `FakeParallelModelResources` bundle.
struct FakeParallelModelBundle {
  std::string base_model_file = "fake_parallel_base.tflite";
  std::optional<std::string> embedder_file = "fake_parallel_embedder.tflite";
  std::optional<std::string> drafter_file;
  std::optional<proto::ExecutorMetadata> executor_metadata =
      FakeParallelExecutorMetadata(kFakeParallelFamilyL);
};

// Returns a `FakeParallelModelBundle` configured for `family` and an optional
// drafter model filename.
FakeParallelModelBundle FakeParallelModelBundleForFamily(
    const FakeParallelFamily& family,
    std::optional<std::string> drafter_file = std::nullopt);

// In-memory `ModelResources` backed by fake `.tflite` files for parallel MTP
// tests.
class FakeParallelModelResources : public ModelResources {
 public:
  static absl::StatusOr<std::unique_ptr<FakeParallelModelResources>> Create(
      const FakeParallelModelBundle& bundle = {});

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
  FakeParallelModelResources(
      Environment env, Model base_model, std::optional<Model> embedder,
      std::optional<Model> drafter, std::optional<std::string> drafter_bytes,
      std::optional<proto::ExecutorMetadata> executor_metadata);

  Environment env_;
  Model base_model_;
  std::optional<Model> embedder_;
  std::optional<Model> drafter_;
  std::optional<std::string> drafter_bytes_;
  std::optional<proto::ExecutorMetadata> executor_metadata_;
};

// Output buffers produced by `ReferenceParallelMtpMasks`. `mask` and
// `local_mask` store row-major 0/1 boolean values (`local_mask` is empty when
// `geometry.local_ring == 0`).
struct ReferenceParallelMtpMaskData {
  std::vector<int32_t> input_pos;
  std::vector<uint8_t> mask;
  std::vector<uint8_t> local_mask;
};

// Naive loop-over-positions reference implementation of the parallel MTP
// drafter `input_pos`, `mask`, and `local_mask` contract across every
// `ParallelMtpMaskConvention` setting. Written independently of
// `FillParallelMtpInputs` by explicitly simulating cache slot occupancy for
// positions `[0, position)`.
ReferenceParallelMtpMaskData ReferenceParallelMtpMasks(
    const ParallelMtpGeometry& geometry,
    const ParallelMtpMaskConvention& convention, int position, int num_drafts);

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PARALLEL_MTP_TESTING_FAKE_MODEL_TEST_UTILS_H_
