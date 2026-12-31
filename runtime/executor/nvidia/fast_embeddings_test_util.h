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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_FAST_EMBEDDINGS_TEST_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_FAST_EMBEDDINGS_TEST_UTIL_H_

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/nvidia/embedder_test_util.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/scoped_file.h"
#include "support/tokenizer/tokenizer.h"
#include "tflite/schema/schema_generated.h"  // from @litert  // NOLINT(misc-include-cleaner)

// For the tests of the fast embeddings: embedders of the structure that the
// embedder program computes, for the fake base model of the stateful MTP
// drafter, and the resources of a model with them.
namespace litert::lm::nvidia {

// The bits of the FLOAT16 of a small integer, 0 to 2047.
inline uint16_t HalfBits(int value) {
  if (value == 0) {
    return 0;
  }
  int exponent = 0;
  while ((value >> (exponent + 1)) != 0) {
    ++exponent;
  }
  const int mantissa = (value << (10 - exponent)) & 0x3ff;
  return static_cast<uint16_t>(((exponent + 15) << 10) | mantissa);
}

// A text embedder of the program's structure that gives what
// fake_embedder.tflite gives: for the token t the four floats t,
// (3 t + 1) mod 32, (5 t + 2) mod 32 and 1, as the scales of a table whose
// values are all 1. With `external` the table is not in the model's bytes;
// `external_bytes` gets it. `num_instructions` sets how many integer
// instructions precede the lookup (at least 1; defaults to 16 so tests
// exercise the program path unless testing the threshold).
inline std::vector<uint8_t> BuildFakeTextEmbedder(
    bool external = false, std::vector<uint8_t>* external_bytes = nullptr,
    bool older_notation = false, int num_instructions = 16,
    std::optional<float> factor = std::nullopt) {
  constexpr int32_t kColumns = kFakeEmbedDim;
  std::vector<uint16_t> scales;
  for (int token = 0; token < kFakeVocabSize; ++token) {
    scales.push_back(HalfBits(token));
    scales.push_back(HalfBits((3 * token + 1) % kFakeVocabSize));
    scales.push_back(HalfBits((5 * token + 2) % kFakeVocabSize));
    scales.push_back(HalfBits(1));
  }
  EmbedderGraph graph;
  const int tokens = graph.Input({1, 1});
  const int zero = graph.Int32s({1, 1}, {0});
  int clamped =
      graph.Plain(tflite::BuiltinOperator_MAXIMUM, {tokens, zero}, {1, 1});
  for (int i = 1; i < num_instructions; ++i) {
    clamped =
        graph.Plain(tflite::BuiltinOperator_MAXIMUM, {clamped, zero}, {1, 1});
  }
  const int row_id = graph.Reshape(clamped, {1});
  const int table = graph.Table(
      kFakeVocabSize, kColumns, /*bits=*/4, /*block=*/1,
      std::vector<uint8_t>(kFakeVocabSize * kColumns / 2, 0x11), scales,
      /*block_size_only=*/older_notation, /*with_zero_points=*/false, external);
  int rows = graph.Lookup(row_id, table, {1, kColumns});
  if (factor.has_value()) {
    // The rows times `factor`, as the text embedder of Gemma 4 has it.
    rows = graph.Arithmetic(tflite::BuiltinOperator_MUL, rows,
                            graph.Floats({}, {*factor}), {1, kColumns},
                            tflite::ActivationFunctionType_NONE,
                            tflite::TensorType_FLOAT32);
  }
  std::vector<uint8_t> bytes = graph.Finish(
      graph.Reshape(rows, {1, 1, kColumns}, tflite::TensorType_FLOAT32));
  if (external_bytes != nullptr) {
    *external_bytes = graph.ExternalBytes();
  }
  return bytes;
}

// A per-layer embedder of the program's structure for the fake base model:
// two rows of two small integers for a window of three tokens.
inline TinyWindowedEmbedder PerLayerEmbedder() {
  return {
      .table = {.rows = 64, .columns = 2, .block = 1, .small_integers = true},
      .layers = 2};
}

// The models of a test: the fake base model, embedders built in the test,
// and a drafter of the stateful MTP kind if asked for.
struct TestModels {
  // The bytes of the embedders' models.
  std::vector<uint8_t> text;
  std::vector<uint8_t> per_layer;
  // The section of the model's file for the text embedder's weights, if its
  // model keeps its table there.
  std::vector<uint8_t> text_external_bytes;
  std::optional<std::string> drafter_file;
  // The resources do not give the bytes of the embedders' models.
  bool without_bytes = false;
};

class TestModelResources : public ModelResources {
 public:
  static absl::StatusOr<std::unique_ptr<TestModelResources>> Create(
      TestModels models) {
    auto resources = absl::WrapUnique(new TestModelResources());
    resources->models_ = std::move(models);
    const TestModels& kept = resources->models_;
    LITERT_ASSIGN_OR_RETURN(
        resources->base_,
        Model::CreateFromFile(FakeModelPath("fake_base.tflite")));
    LITERT_ASSIGN_OR_RETURN(resources->text_,
                            Model::CreateFromBuffer(BufferRef<uint8_t>(
                                kept.text.data(), kept.text.size())));
    LITERT_ASSIGN_OR_RETURN(resources->per_layer_,
                            Model::CreateFromBuffer(BufferRef<uint8_t>(
                                kept.per_layer.data(), kept.per_layer.size())));
    if (kept.drafter_file.has_value()) {
      const std::string path = FakeModelPath(*kept.drafter_file);
      LITERT_ASSIGN_OR_RETURN(resources->drafter_, Model::CreateFromFile(path));
      std::ifstream in(path, std::ios::binary);
      resources->drafter_bytes_.assign(std::istreambuf_iterator<char>(in),
                                       std::istreambuf_iterator<char>());
    }
    if (!kept.text_external_bytes.empty()) {
      // The file of the model: the weights of the text embedder after a page
      // of other bytes.
      const std::string path =
          (std::filesystem::path(::testing::TempDir()) /
           absl::StrCat("fast_embeddings_test_",
                        reinterpret_cast<uintptr_t>(resources.get())))
              .string();
      std::ofstream out(path, std::ios::binary);
      out << std::string(kSectionOffset, 'x');
      out.write(reinterpret_cast<const char*>(kept.text_external_bytes.data()),
                kept.text_external_bytes.size());
      out.close();
      LITERT_ASSIGN_OR_RETURN(resources->file_, ScopedFile::Open(path));
      resources->file_path_ = path;
    }
    return resources;
  }

  using ModelResources::HasTFLiteModel;
  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType type) override {
    return type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE ||
           type == proto::LlmMetadata::TF_LITE_EMBEDDER ||
           type == proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER ||
           (type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER &&
            drafter_.has_value());
  }

  void SetTextModelError(absl::Status error) {
    text_model_error_ = std::move(error);
  }

  // The path of the file of the model, which holds the weights of the text
  // embedder if its model keeps its table there; else empty.
  const std::string& file_path() const { return file_path_; }

  using ModelResources::GetTFLiteModel;
  absl::StatusOr<const Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType type) override {
    switch (type) {
      case proto::LlmMetadata::TF_LITE_PREFILL_DECODE:
        return &*base_;
      case proto::LlmMetadata::TF_LITE_EMBEDDER:
        if (!text_model_error_.ok()) {
          return text_model_error_;
        }
        return &*text_;
      case proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER:
        return &*per_layer_;
      case proto::LlmMetadata::TF_LITE_MTP_DRAFTER:
        if (drafter_.has_value()) {
          return &*drafter_;
        }
        break;
      default:
        break;
    }
    return absl::NotFoundError("The test has no such model.");
  }

  using ModelResources::GetTFLiteModelBuffer;
  absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
      proto::LlmMetadata::TfLiteModelType type) override {
    if (models_.without_bytes) {
      return absl::NotFoundError("The test has no bytes of a model.");
    }
    switch (type) {
      case proto::LlmMetadata::TF_LITE_EMBEDDER:
        return absl::string_view(
            reinterpret_cast<const char*>(models_.text.data()),
            models_.text.size());
      case proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER:
        return absl::string_view(
            reinterpret_cast<const char*>(models_.per_layer.data()),
            models_.per_layer.size());
      case proto::LlmMetadata::TF_LITE_MTP_DRAFTER:
        if (drafter_.has_value()) {
          return absl::string_view(drafter_bytes_);
        }
        break;
      default:
        break;
    }
    return absl::NotFoundError("The test has no bytes of such a model.");
  }

  using ModelResources::GetWeightsSectionOffset;
  absl::StatusOr<std::pair<size_t, size_t>> GetWeightsSectionOffset(
      proto::LlmMetadata::TfLiteModelType type) override {
    if (type == proto::LlmMetadata::TF_LITE_EMBEDDER && file_.has_value()) {
      return std::pair<size_t, size_t>(
          kSectionOffset, kSectionOffset + models_.text_external_bytes.size());
    }
    return absl::NotFoundError("The test has no weights of such a model.");
  }

  absl::StatusOr<std::reference_wrapper<ScopedFile>> GetScopedFile() override {
    if (!file_.has_value()) {
      return absl::NotFoundError("The test has no file.");
    }
    return std::ref(*file_);
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("The test has no tokenizer.");
  }
  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("The test has no LLM metadata.");
  }
  absl::StatusOr<const proto::ExecutorMetadata*> GetExecutorMetadata()
      override {
    return &executor_metadata_;
  }

 private:
  static constexpr size_t kSectionOffset = 4096;

  TestModelResources() = default;

  TestModels models_;
  std::optional<Model> base_;
  std::optional<Model> text_;
  absl::Status text_model_error_;
  std::optional<Model> per_layer_;
  std::optional<Model> drafter_;
  std::string drafter_bytes_;
  std::optional<ScopedFile> file_;
  std::string file_path_;
  const proto::ExecutorMetadata executor_metadata_ = FakeBaseExecutorMetadata();
};

// The two embedders of the program's structure.
inline TestModels FastModels() {
  return {.text = BuildFakeTextEmbedder(),
          .per_layer = BuildTinyWindowedEmbedder(PerLayerEmbedder())};
}

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_FAST_EMBEDDINGS_TEST_UTIL_H_
