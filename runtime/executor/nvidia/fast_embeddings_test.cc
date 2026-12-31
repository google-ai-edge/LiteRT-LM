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

#include "runtime/executor/nvidia/fast_embeddings.h"

#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <functional>
#include <ios>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/log_entry.h"  // from @com_google_absl
#include "absl/log/log_sink.h"  // from @com_google_absl
#include "absl/log/log_sink_registry.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/options/litert_magic_number_options.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/embedding_lookup/embedding_lookup_text.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/llm_litert_compiled_model_executor_factory.h"
#include "runtime/executor/nvidia/embedder_test_util.h"
#include "runtime/executor/nvidia/executor_internals.h"
#include "runtime/executor/nvidia/host_test_util.h"
#include "runtime/executor/nvidia/prefill_host_executor.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_backend_testing.h"
#include "runtime/executor/nvidia/speculative_drafter_executor.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert  // NOLINT(misc-include-cleaner)

namespace litert::lm::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;

constexpr char kFastVariable[] = "LITERT_NVIDIA_FAST_EMBEDDINGS";
constexpr char kDigestVariable[] = "LITERT_NVIDIA_PREFILL_DIGEST";
constexpr char kFastPrefix[] = "NVIDIA fast embeddings";
constexpr char kDigestPrefix[] = "NVIDIA prefill digest";

// Log entries starting with `prefix`, with their severities.
class LoggedEntries : public absl::LogSink {
 public:
  explicit LoggedEntries(absl::string_view prefix) : prefix_(prefix) {
    absl::AddLogSink(this);
  }
  ~LoggedEntries() override { absl::RemoveLogSink(this); }

  void Send(const absl::LogEntry& entry) override {
    if (absl::StartsWith(entry.text_message(), prefix_)) {
      entries_.push_back(
          {entry.log_severity(), std::string(entry.text_message())});
    }
  }

  std::vector<std::string> lines(absl::LogSeverity severity) const {
    std::vector<std::string> out;
    for (const auto& [s, text] : entries_) {
      if (s == severity) {
        out.push_back(text);
      }
    }
    return out;
  }

  std::vector<std::string> all_lines() const {
    std::vector<std::string> out;
    out.reserve(entries_.size());
    for (const auto& [s, text] : entries_) {
      out.push_back(text);
    }
    return out;
  }

 private:
  const std::string prefix_;
  std::vector<std::pair<absl::LogSeverity, std::string>> entries_;
};

// A per-layer embedder whose input window has `window_size` tokens and sums
// the non-negative token ids modulo 32 to look up a [1, 1, 2, 2] embedding,
// padded to 16 integer instructions so the program threshold activates.
std::vector<uint8_t> BuildMagicWindowPerLayerEmbedder(int32_t window_size) {
  const TinyTable table = {
      .rows = 32, .columns = 4, .block = 1, .small_integers = true};
  EmbedderGraph graph;
  const int tokens = graph.Input({1, window_size});
  const int zero = graph.Int32s({}, {0});
  const int clamped = graph.Plain(tflite::BuiltinOperator_MAXIMUM,
                                  {tokens, zero}, {1, window_size});
  const int sum =
      graph.Sum(clamped, graph.Int32s({1}, {1}), /*keep_dims=*/true, {1, 1});
  int row = graph.Plain(tflite::BuiltinOperator_FLOOR_MOD,
                        {sum, graph.Int32s({}, {table.rows})}, {1, 1});
  for (int i = 3; i < 16; ++i) {
    row = graph.Plain(tflite::BuiltinOperator_MAXIMUM, {row, zero}, {1, 1});
  }
  const int row_id = graph.Reshape(row, {1});
  return graph.Finish(graph.Reshape(
      graph.Lookup(row_id, table.AddTo(graph), {1, table.columns}),
      {1, 1, 2, 2}, tflite::TensorType_FLOAT32));
}

// The bits of the FLOAT16 of a small integer, 0 to 2047.
uint16_t HalfBits(int value) {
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
std::vector<uint8_t> BuildFakeTextEmbedder(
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

// The text embedder above over a table of INT8 values with one FLOAT32 scale
// for each row. The floats of the token t are the same: its row holds them
// as they are with the scale 1, and twice them with the scale 0.5 if t is
// odd. With `external` the table is not in the model's bytes;
// `external_bytes` gets it.
std::vector<uint8_t> BuildFakeRowScaledTextEmbedder(
    bool external = false, std::vector<uint8_t>* external_bytes = nullptr) {
  constexpr int32_t kColumns = kFakeEmbedDim;
  std::vector<int8_t> values;
  std::vector<float> scales;
  for (int token = 0; token < kFakeVocabSize; ++token) {
    const int doubled = token % 2 == 1 ? 2 : 1;
    for (const int value : {token, (3 * token + 1) % kFakeVocabSize,
                            (5 * token + 2) % kFakeVocabSize, 1}) {
      values.push_back(static_cast<int8_t>(value * doubled));
    }
    scales.push_back(1.0f / doubled);
  }
  EmbedderGraph graph;
  const int tokens = graph.Input({1, 1});
  const int row_id =
      graph.Reshape(graph.Plain(tflite::BuiltinOperator_MAXIMUM,
                                {tokens, graph.Int32s({1, 1}, {0})}, {1, 1}),
                    {1});
  const int table = graph.RowScaledTable(kFakeVocabSize, kColumns, values,
                                         scales, /*zero_points=*/{}, external);
  std::vector<uint8_t> bytes =
      graph.Finish(graph.Reshape(graph.Lookup(row_id, table, {1, kColumns}),
                                 {1, 1, kColumns}, tflite::TensorType_FLOAT32));
  if (external_bytes != nullptr) {
    *external_bytes = graph.ExternalBytes();
  }
  return bytes;
}

// A per-layer embedder of the program's structure for the fake base model:
// two rows of two small integers for a window of three tokens.
TinyWindowedEmbedder PerLayerEmbedder() {
  return {
      .table = {.rows = 64, .columns = 2, .block = 1, .small_integers = true},
      .layers = 2};
}

// A text embedder whose row id is 96 / (token - 3) mod 32: the interpreter
// fails for the token 3, which divides by zero. Padded to 16 integer
// instructions so the program threshold activates.
std::vector<uint8_t> BuildDividingTextEmbedder() {
  const TinyTable table = {
      .rows = 32, .columns = kFakeEmbedDim, .block = 1, .small_integers = true};
  EmbedderGraph graph;
  const int tokens = graph.Input({1, 1});
  const int quotient =
      graph.Arithmetic(tflite::BuiltinOperator_DIV, graph.Int32s({}, {96}),
                       graph.Arithmetic(tflite::BuiltinOperator_SUB, tokens,
                                        graph.Int32s({}, {3}), {1, 1}),
                       {1, 1});
  int row = graph.Plain(tflite::BuiltinOperator_FLOOR_MOD,
                        {quotient, graph.Int32s({}, {table.rows})}, {1, 1});
  const int zero = graph.Int32s({}, {0});
  for (int i = 3; i < 16; ++i) {
    row = graph.Plain(tflite::BuiltinOperator_MAXIMUM, {row, zero}, {1, 1});
  }
  const int row_id = graph.Reshape(row, {1});
  return graph.Finish(graph.Reshape(
      graph.Lookup(row_id, table.AddTo(graph), {1, table.columns}),
      {1, 1, table.columns}, tflite::TensorType_FLOAT32));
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
  const proto::ExecutorMetadata executor_metadata_ = FakeBaseExecutorMetadata();
};

// The two embedders of the program's structure.
TestModels FastModels() {
  return {.text = BuildFakeTextEmbedder(),
          .per_layer = BuildTinyWindowedEmbedder(PerLayerEmbedder())};
}

// What a stock executor gave its model in the prefills of a run, and what it
// decoded after them.
struct StockRun {
  FastEmbeddings fast;
  absl::Status status;
  // The bytes of the two inputs of every prefill call.
  std::vector<std::string> embeddings;
  std::vector<std::string> per_layer_embeddings;
  std::vector<int> tokens;
};

// Runs the prefill turns `turns` and eight decode steps on a stock executor
// of `resources` in `env`, with the embedder program in its lookups if `fast`.
StockRun RunStockExecutorInEnv(Environment& env, ModelResources& resources,
                               bool fast,
                               const std::vector<std::vector<int>>& turns,
                               size_t* per_layer_window_size = nullptr) {
  StockRun run;
  auto executor =
      CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(), env, resources);
  if (!executor.ok()) {
    run.status = executor.status();
    return run;
  }
  auto* stock =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(executor->get());
  if (stock == nullptr) {
    run.status = absl::InternalError("Not a stock executor.");
    return run;
  }
  if (fast) {
    run.fast = ApplyFastEmbeddings(*stock, resources);
  }
  if (per_layer_window_size != nullptr) {
    if (auto* manager = ExecutorInternals::per_layer_embedding_lookup(*stock);
        manager != nullptr && manager->GetTextEmbeddingLookup() != nullptr) {
      *per_layer_window_size =
          manager->GetTextEmbeddingLookup()->GetTokenWindowSize();
    }
  }
  stock->UpdatePreGraphRunCallback(
      [&run](absl::string_view signature, int /*step*/,
             absl::flat_hash_map<absl::string_view, TensorBuffer>& buffers) {
        if (!absl::StartsWith(signature, "prefill")) {
          return;
        }
        const auto bytes_of = [&](absl::string_view name) {
          TensorBuffer& buffer = buffers.at(name);
          auto size = buffer.PackedSize();
          auto lock_and_address = TensorBufferScopedLock::Create(
              buffer, TensorBuffer::LockMode::kRead);
          EXPECT_TRUE(size.HasValue() && lock_and_address.HasValue());
          return std::string(static_cast<const char*>(lock_and_address->second),
                             *size);
        };
        run.embeddings.push_back(bytes_of("embeddings"));
        run.per_layer_embeddings.push_back(bytes_of("per_layer_embeddings"));
      });
  run.status = StartGreedyContext(**executor);
  for (const std::vector<int>& turn : turns) {
    if (run.status.ok()) {
      run.status = PrefillTokens(**executor, turn);
    }
  }
  if (run.status.ok()) {
    auto tokens = DecodeTokens(**executor, 8);
    run.status = tokens.status();
    if (tokens.ok()) {
      run.tokens = *std::move(tokens);
    }
  }
  return run;
}

// Runs the prefill turns `turns` and eight decode steps on a stock executor
// of `resources`, with the embedder program in its lookups if `fast`.
StockRun RunStockExecutor(ModelResources& resources, bool fast,
                          const std::vector<std::vector<int>>& turns) {
  auto env = Environment::Create({});
  if (!env.HasValue()) {
    StockRun run;
    run.status = absl::InternalError("No environment.");
    return run;
  }
  return RunStockExecutorInEnv(*env, resources, fast, turns);
}

// Expects the run with the embedder program to have given the model what the
// run without it gave.
void ExpectTheSameRun(const StockRun& fast, const StockRun& stock) {
  EXPECT_EQ(fast.status.code(), stock.status.code());
  EXPECT_EQ(fast.embeddings, stock.embeddings);
  EXPECT_EQ(fast.per_layer_embeddings, stock.per_layer_embeddings);
  EXPECT_EQ(fast.tokens, stock.tokens);
}

// Prefill turns of many sizes: less than a call, a call, more, and turns
// that follow a turn.
std::vector<std::vector<std::vector<int>>> Prompts() {
  const std::vector<int> prompt = FakePrompt(40);
  const auto part = [&](int begin, int end) {
    return std::vector<int>(prompt.begin() + begin, prompt.begin() + end);
  };
  return {{part(0, 5)},
          {part(0, 16)},
          {part(0, 17)},
          {prompt},
          {part(0, 1), part(1, 12), part(12, 13), part(13, 40)}};
}

class FastEmbeddingsTest : public ::testing::Test {
 protected:
  void TearDown() override {
    SetFastEmbeddingsFaultForTesting(std::nullopt);
    // Removes the registration that a test left.
    UpdateSpeculativeBackendRegistration(SpeculativeBackendRequest(),
                                         /*resources=*/nullptr, /*kinds=*/{});
  }
};

TEST_F(FastEmbeddingsTest, GivesTheModelTheEmbeddingsOfTheStockLookups) {
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(FastModels()));
  for (const auto& turns : Prompts()) {
    SCOPED_TRACE(absl::StrCat(turns.size(), " turns, the first of ",
                              turns[0].size(), " tokens"));
    const StockRun stock = RunStockExecutor(*resources, /*fast=*/false, turns);
    const StockRun fast = RunStockExecutor(*resources, /*fast=*/true, turns);
    ASSERT_OK(stock.status);
    ASSERT_OK(fast.status);
    EXPECT_TRUE(fast.fast.text);
    EXPECT_TRUE(fast.fast.per_layer);
    EXPECT_THAT(stock.embeddings, Not(IsEmpty()));
    ExpectTheSameRun(fast, stock);
  }
}

TEST_F(FastEmbeddingsTest, ComputesTheWindowsOfARunWithoutTheEmbeddersGraphs) {
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(FastModels()));
  const int before = FastEmbeddingsStockWindowsForTesting();
  const StockRun fast =
      RunStockExecutor(*resources, /*fast=*/true, {FakePrompt(40)});
  ASSERT_OK(fast.status);
  EXPECT_TRUE(fast.fast.text);
  EXPECT_TRUE(fast.fast.per_layer);
  EXPECT_EQ(FastEmbeddingsStockWindowsForTesting(), before);
}

TEST_F(FastEmbeddingsTest, TheTextEmbedderGivesWhatTheFakeEmbedderGives) {
  // The text embedder of this test has a table, and gives the embeddings of
  // fake_embedder.tflite, which has none.
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(FastModels()));
  ASSERT_OK_AND_ASSIGN(auto fake, FakeStatefulModelResources::Create());
  const std::vector<std::vector<int>> turns = {FakePrompt(12)};
  const StockRun with_test_embedder =
      RunStockExecutor(*resources, /*fast=*/true, turns);
  const StockRun with_fake_embedder =
      RunStockExecutor(*fake, /*fast=*/false, turns);
  ASSERT_OK(with_test_embedder.status);
  ASSERT_OK(with_fake_embedder.status);
  EXPECT_EQ(with_test_embedder.embeddings, with_fake_embedder.embeddings);
}

TEST_F(FastEmbeddingsTest, SaysWhichLookupComputesAnEmbedderAndWhatItProbed) {
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(FastModels()));
  LoggedLines log(kFastPrefix);
  const StockRun fast =
      RunStockExecutor(*resources, /*fast=*/true, {FakePrompt(5)});
  ASSERT_OK(fast.status);
  // One line for each embedder. The text embedder has one constant, 0: the
  // ids 0 and 1 are at and next to it. Its sequence is those of 4 + 2 + 2 + 48
  // ids, which are all rows of its table.
  ASSERT_THAT(log.lines(), SizeIs(2));
  EXPECT_EQ(log.lines()[0],
            "NVIDIA fast embeddings: the text embedder is computed by the "
            "embedder program. Its probe compared 56 windows with the stock "
            "lookup bit for bit (0 more fail in both): a sequence from its "
            "start of the ids 0 to 3, 2 ids at and next to the constants of "
            "the embedder's integer operators, the middle and the last row of "
            "its table and 48 pseudo-random ids below its rows. It compared a "
            "prefill call of 56 tokens of that sequence in the same way. The "
            "errors of one cancelled run before this line are from its check "
            "that the program can fail a run.");
  EXPECT_THAT(
      log.lines()[1],
      testing::AllOf(
          testing::StartsWith("NVIDIA fast embeddings: the per-layer embedder "
                              "is computed by the embedder program. Its probe "
                              "compared "),
          HasSubstr(" windows with the stock lookup bit for bit (0 more fail "
                    "in both): "),
          HasSubstr(" ids at and next to the constants of the embedder's "
                    "integer operators, "),
          HasSubstr("pseudo-random ids below its rows, and two windows with a "
                    "negative id that is not padding. ")));
}

TEST_F(FastEmbeddingsTest, PutsAnotherLookupInThePlaceOfTheStockOne) {
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(FastModels()));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  auto* stock =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(executor.get());
  ASSERT_NE(stock, nullptr);
  EmbeddingLookupManager* text = ExecutorInternals::embedding_lookup(*stock);
  EmbeddingLookupManager* per_layer =
      ExecutorInternals::per_layer_embedding_lookup(*stock);
  ASSERT_NE(text, nullptr);
  ASSERT_NE(per_layer, nullptr);
  const auto* stock_text = text->GetTextEmbeddingLookup();
  const auto* stock_per_layer = per_layer->GetTextEmbeddingLookup();

  const FastEmbeddings fast = ApplyFastEmbeddings(*stock, *resources);
  EXPECT_TRUE(fast.text);
  EXPECT_TRUE(fast.per_layer);
  // The managers are the executor's as before; their lookups are new, with
  // the window and the embedding size of the stock ones.
  EXPECT_EQ(ExecutorInternals::embedding_lookup(*stock), text);
  EXPECT_NE(text->GetTextEmbeddingLookup(), stock_text);
  EXPECT_NE(per_layer->GetTextEmbeddingLookup(), stock_per_layer);
  EXPECT_EQ(text->GetTextEmbeddingLookup()->GetTokenWindowSize(), 1);
  EXPECT_EQ(per_layer->GetTextEmbeddingLookup()->GetTokenWindowSize(), 3);
  EXPECT_EQ(text->GetTextEmbeddingLookup()->GetFloatsPerToken(), kFakeEmbedDim);
  EXPECT_EQ(per_layer->GetTextEmbeddingLookup()->GetFloatsPerToken(), 4);
}

TEST_F(FastEmbeddingsTest, KeepsTheStockLookupOfAnEmbedderOfAnotherStructure) {
  // A per-layer embedder with an operator that the program does not know.
  TinyWindowedEmbedder per_layer = PerLayerEmbedder();
  per_layer.with_unknown_operator = true;
  ASSERT_OK_AND_ASSIGN(
      auto resources, TestModelResources::Create(
                          {.text = BuildFakeTextEmbedder(),
                           .per_layer = BuildTinyWindowedEmbedder(per_layer)}));
  const std::vector<std::vector<int>> turns = {FakePrompt(20)};
  const StockRun stock = RunStockExecutor(*resources, /*fast=*/false, turns);
  LoggedEntries log(kFastPrefix);
  const StockRun fast = RunStockExecutor(*resources, /*fast=*/true, turns);
  ASSERT_OK(fast.status);
  EXPECT_TRUE(fast.fast.text);
  EXPECT_FALSE(fast.fast.per_layer);
  ExpectTheSameRun(fast, stock);
  // One INFO line for the text embedder, and one WARNING line (no INFO line)
  // for the per-layer embedder.
  EXPECT_THAT(log.all_lines(), SizeIs(2));
  EXPECT_THAT(
      log.lines(absl::LogSeverity::kInfo),
      ElementsAre(HasSubstr("the text embedder is computed by the embedder "
                            "program.")));
  EXPECT_THAT(
      log.lines(absl::LogSeverity::kWarning),
      ElementsAre(testing::AllOf(
          testing::StartsWith("NVIDIA fast embeddings: the per-layer embedder "
                              "keeps the stock lookup: "),
          HasSubstr("the operator of code"),
          testing::EndsWith(". Its probe did not run."), Not(HasSubstr("\n")),
          Not(HasSubstr("\r")))));
}

TEST_F(FastEmbeddingsTest, KeepsTheStockLookupOfATableThatItCannotTellApart) {
  // The interpreter reads a table whose blocks split a byte in one of two
  // ways, by the notation of the blocks. The tables of these tests have one
  // INT4 value in a block.
  const std::vector<std::vector<int>> turns = {FakePrompt(20)};
  const auto expect_the_stock_text_lookup = [&](TestModels models) {
    ASSERT_OK_AND_ASSIGN(auto resources,
                         TestModelResources::Create(std::move(models)));
    const StockRun stock = RunStockExecutor(*resources, /*fast=*/false, turns);
    LoggedEntries log(kFastPrefix);
    const StockRun fast = RunStockExecutor(*resources, /*fast=*/true, turns);
    ASSERT_OK(fast.status);
    EXPECT_FALSE(fast.fast.text);
    ExpectTheSameRun(fast, stock);
    constexpr char kWhy[] =
        "its table has blocks that split a byte, and is not known to be in "
        "the notation of blocks in which the interpreter reads them as the "
        "program does";
    EXPECT_THAT(
        log.lines(absl::LogSeverity::kWarning),
        testing::Contains(absl::StrCat("NVIDIA fast embeddings: the text "
                                       "embedder keeps the stock lookup: ",
                                       kWhy, ". Its probe did not run.")));
    EXPECT_THAT(log.lines(absl::LogSeverity::kInfo),
                Not(testing::Contains(HasSubstr("the text embedder"))));
  };
  // In the older notation.
  {
    SCOPED_TRACE("The older notation");
    TestModels models = FastModels();
    models.text = BuildFakeTextEmbedder(/*external=*/false,
                                        /*external_bytes=*/nullptr,
                                        /*older_notation=*/true);
    expect_the_stock_text_lookup(std::move(models));
  }
  // In the newer notation, without the bytes of the model that say so.
  {
    SCOPED_TRACE("Without the bytes of the models");
    TestModels models = FastModels();
    models.without_bytes = true;
    expect_the_stock_text_lookup(std::move(models));
  }
}

TEST_F(FastEmbeddingsTest, ComputesATableOfTheOlderNotationOfWholeBytes) {
  // Two INT4 values in a block are a byte: the interpreter reads them one
  // way, whatever the notation, and the bytes of the model are not needed.
  TinyWindowedEmbedder per_layer = PerLayerEmbedder();
  per_layer.table.block = 2;
  per_layer.table.older_notation = true;
  TestModels models = {.text = BuildFakeTextEmbedder(),
                       .per_layer = BuildTinyWindowedEmbedder(per_layer),
                       .without_bytes = true};
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(std::move(models)));
  const std::vector<std::vector<int>> turns = {FakePrompt(40)};
  const StockRun stock = RunStockExecutor(*resources, /*fast=*/false, turns);
  const StockRun fast = RunStockExecutor(*resources, /*fast=*/true, turns);
  ASSERT_OK(fast.status);
  EXPECT_FALSE(fast.fast.text);
  EXPECT_TRUE(fast.fast.per_layer);
  ExpectTheSameRun(fast, stock);
}

TEST_F(FastEmbeddingsTest, KeepsTheStockLookupsOfTheFakeEmbedders) {
  // fake_embedder.tflite and fake_ple_embedder.tflite compute their
  // embeddings with float operators, without a table.
  ASSERT_OK_AND_ASSIGN(auto resources, FakeStatefulModelResources::Create());
  const std::vector<std::vector<int>> turns = {FakePrompt(20)};
  const StockRun stock = RunStockExecutor(*resources, /*fast=*/false, turns);
  LoggedEntries log(kFastPrefix);
  const StockRun fast = RunStockExecutor(*resources, /*fast=*/true, turns);
  ASSERT_OK(fast.status);
  EXPECT_FALSE(fast.fast.text);
  EXPECT_FALSE(fast.fast.per_layer);
  ExpectTheSameRun(fast, stock);
  EXPECT_EQ(fast.tokens, FakeBaseTokensAfter(turns[0], 8));
  EXPECT_THAT(log.lines(absl::LogSeverity::kInfo), IsEmpty());
  EXPECT_THAT(
      log.lines(absl::LogSeverity::kWarning),
      ElementsAre(HasSubstr("the text embedder keeps the stock lookup"),
                  HasSubstr("the per-layer embedder keeps the stock lookup")));
  EXPECT_THAT(log.all_lines(), SizeIs(2));
}

TEST_F(FastEmbeddingsTest, KeepsTheStockLookupsIfTheProbeFindsADifference) {
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(FastModels()));
  const std::vector<std::vector<int>> turns = {FakePrompt(20)};
  const StockRun stock = RunStockExecutor(*resources, /*fast=*/false, turns);
  LoggedEntries log(kFastPrefix);
  // The kernels change one bit of what they compute for the windows that end
  // in the token 1, the second window of both probes.
  SetFastEmbeddingsFaultForTesting(1);
  const StockRun fast = RunStockExecutor(*resources, /*fast=*/true, turns);
  SetFastEmbeddingsFaultForTesting(std::nullopt);
  ASSERT_OK(fast.status);
  EXPECT_FALSE(fast.fast.text);
  EXPECT_FALSE(fast.fast.per_layer);
  ExpectTheSameRun(fast, stock);
  EXPECT_THAT(log.lines(absl::LogSeverity::kInfo), IsEmpty());
  EXPECT_THAT(log.all_lines(), SizeIs(2));
  for (const absl::string_view embedder : {"text", "per-layer"}) {
    const std::string start =
        absl::StrCat("NVIDIA fast embeddings: the ", embedder, " embedder ");
    EXPECT_THAT(
        log.lines(absl::LogSeverity::kWarning),
        testing::Contains(testing::AllOf(
            testing::StartsWith(absl::StrCat(
                start,
                "keeps the stock lookup: the probe found another embedding for "
                "window 1. Its probe compared 1 windows ")),
            Not(HasSubstr("\n")), Not(HasSubstr("\r")))));
  }
}

TEST_F(FastEmbeddingsTest, FallbackLogsOneSingleLineWarningAndNoInfoLine) {
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(FastModels()));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  auto* stock =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(executor.get());
  ASSERT_NE(stock, nullptr);
  resources->SetTextModelError(
      absl::InternalError("\nfirst line \n  second line\r\nthird line\n"));
  LoggedEntries log(kFastPrefix);
  const FastEmbeddings replaced = ApplyFastEmbeddings(*stock, *resources);
  EXPECT_FALSE(replaced.text);
  EXPECT_TRUE(replaced.per_layer);
  EXPECT_THAT(log.all_lines(), SizeIs(2));
  EXPECT_THAT(
      log.lines(absl::LogSeverity::kWarning),
      ElementsAre(
          "NVIDIA fast embeddings: the text embedder keeps the stock lookup: "
          "first line second line third line. Its probe did not run."));
  EXPECT_THAT(log.lines(absl::LogSeverity::kInfo),
              ElementsAre(HasSubstr("the per-layer embedder is computed by the "
                                    "embedder program.")));
}

TEST_F(FastEmbeddingsTest, ComputesAnEmbedderOfFewInstructionsToo) {
  // Such an embedder kept its stock lookup while every token of a prefill
  // call ran the model of the custom operator, which costs more than a graph
  // of few operators. A prefill call runs that model once now.
  const std::vector<std::vector<int>> turns = {FakePrompt(20)};
  for (const int count : {1, 15, 16}) {
    SCOPED_TRACE(absl::StrCat("num_instructions=", count));
    ASSERT_OK_AND_ASSIGN(
        auto resources,
        TestModelResources::Create(
            {.text = BuildFakeTextEmbedder(/*external=*/false,
                                           /*external_bytes=*/nullptr,
                                           /*older_notation=*/false, count),
             .per_layer = BuildTinyWindowedEmbedder(PerLayerEmbedder())}));
    const StockRun stock = RunStockExecutor(*resources, /*fast=*/false, turns);
    LoggedEntries log(kFastPrefix);
    const StockRun fast = RunStockExecutor(*resources, /*fast=*/true, turns);
    ASSERT_OK(fast.status);
    EXPECT_TRUE(fast.fast.text);
    EXPECT_TRUE(fast.fast.per_layer);
    ExpectTheSameRun(fast, stock);
    EXPECT_THAT(log.lines(absl::LogSeverity::kWarning), IsEmpty());
    EXPECT_THAT(
        log.lines(absl::LogSeverity::kInfo),
        ElementsAre(HasSubstr("the text embedder is computed by the embedder "
                              "program."),
                    HasSubstr("the per-layer embedder is computed by the "
                              "embedder program.")));
  }
}

TEST_F(FastEmbeddingsTest, WorksInAnEnvironmentWithMagicNumberConfigs) {
  const auto make_magic_env =
      [](const std::vector<LiteRtMagicNumberConfig>& items)
      -> std::pair<litert::options::MagicNumberConfigsPtr, Environment> {
    auto configs = litert::options::CreateMagicNumberConfigs(items.size());
    EXPECT_TRUE(configs.HasValue());
    for (size_t i = 0; i < items.size(); ++i) {
      (*configs)->configs[i] = items[i];
    }
    const std::vector<EnvironmentOptions::Option> options = {
        {EnvironmentOptions::Tag::kMagicNumberConfigs,
         static_cast<const void*>(configs->get())},
    };
    auto env = Environment::Create(EnvironmentOptions(options));
    EXPECT_TRUE(env.HasValue());
    return {std::move(*configs), std::move(*env)};
  };

  // Standard embedders in an environment with a signature_prefix=nullptr
  // magic-number config (the real-device route).
  {
    SCOPED_TRACE("Unmatched magic number with signature_prefix=nullptr");
    auto [configs, env] = make_magic_env({{8209, 1280, nullptr}});
    ASSERT_OK_AND_ASSIGN(auto stock_resources,
                         TestModelResources::Create(FastModels()));
    ASSERT_OK_AND_ASSIGN(auto fast_resources,
                         TestModelResources::Create(FastModels()));
    const std::vector<std::vector<int>> turns = {FakePrompt(20)};
    const StockRun stock =
        RunStockExecutorInEnv(env, *stock_resources, /*fast=*/false, turns);
    LoggedEntries log(kFastPrefix);
    const StockRun fast =
        RunStockExecutorInEnv(env, *fast_resources, /*fast=*/true, turns);
    ASSERT_OK(stock.status);
    ASSERT_OK(fast.status);
    EXPECT_TRUE(fast.fast.text);
    EXPECT_TRUE(fast.fast.per_layer);
    ExpectTheSameRun(fast, stock);
    EXPECT_THAT(log.lines(absl::LogSeverity::kWarning), IsEmpty());
    EXPECT_THAT(log.lines(absl::LogSeverity::kInfo), SizeIs(2));
  }

  // A magic number (11 -> 22) that matches the per-layer embedder's input dim
  // and still divides the rewritten dim (22 % 11 == 0): the synthetic model
  // must not have magic numbers re-applied to its dims.
  {
    SCOPED_TRACE("Magic number equals/divides an embedder dim");
    auto [configs, env] =
        make_magic_env({{11, 22, nullptr}, {8209, 1280, nullptr}});
    const auto make_models = [] {
      return TestModels{.text = BuildFakeTextEmbedder(),
                        .per_layer = BuildMagicWindowPerLayerEmbedder(11)};
    };
    ASSERT_OK_AND_ASSIGN(auto stock_resources,
                         TestModelResources::Create(make_models()));
    ASSERT_OK_AND_ASSIGN(auto fast_resources,
                         TestModelResources::Create(make_models()));
    const std::vector<std::vector<int>> turns = {FakePrompt(30)};
    size_t stock_window = 0;
    size_t fast_window = 0;
    const StockRun stock = RunStockExecutorInEnv(
        env, *stock_resources, /*fast=*/false, turns, &stock_window);
    LoggedEntries log(kFastPrefix);
    const StockRun fast = RunStockExecutorInEnv(
        env, *fast_resources, /*fast=*/true, turns, &fast_window);
    ASSERT_OK(stock.status);
    ASSERT_OK(fast.status);
    EXPECT_EQ(stock_window, 22);
    EXPECT_EQ(fast_window, 22);
    EXPECT_TRUE(fast.fast.text);
    EXPECT_TRUE(fast.fast.per_layer);
    ExpectTheSameRun(fast, stock);
    EXPECT_THAT(log.lines(absl::LogSeverity::kWarning), IsEmpty());
    EXPECT_THAT(log.lines(absl::LogSeverity::kInfo), SizeIs(2));
  }
}

// A per-layer embedder that treats ids apart that are neither among the
// first ids nor rows of its table: it remaps the ids from 900, and the id
// 1000 is special.
TinyWindowedEmbedder PerLayerEmbedderWithFarEdges() {
  TinyWindowedEmbedder embedder = PerLayerEmbedder();
  embedder.remap_bound = 900;
  embedder.special_id = 1000;
  return embedder;
}

TEST_F(FastEmbeddingsTest, TheProbeLooksUpTheIdsNextToTheEmbeddersConstants) {
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      TestModelResources::Create({.text = BuildFakeTextEmbedder(),
                                  .per_layer = BuildTinyWindowedEmbedder(
                                      PerLayerEmbedderWithFarEdges())}));
  const std::vector<std::vector<int>> turns = {FakePrompt(20)};
  // Without a fault the embedder is computed by the program.
  EXPECT_TRUE(
      RunStockExecutor(*resources, /*fast=*/true, turns).fast.per_layer);
  // A fault for one of those ids alone, which the probe has only because it
  // is at or next to a constant of the embedder.
  for (const int id : {899, 900, 901, 999, 1000, 1001}) {
    SCOPED_TRACE(absl::StrCat("A fault for the windows that end in ", id));
    LoggedLines log(kFastPrefix);
    SetFastEmbeddingsFaultForTesting(id);
    const StockRun fast = RunStockExecutor(*resources, /*fast=*/true, turns);
    SetFastEmbeddingsFaultForTesting(std::nullopt);
    EXPECT_TRUE(fast.fast.text);
    EXPECT_FALSE(fast.fast.per_layer);
    EXPECT_THAT(log.lines(),
                testing::Contains(HasSubstr(
                    "the per-layer embedder keeps the stock lookup: the probe "
                    "found another embedding for window ")));
  }
}

TEST_F(FastEmbeddingsTest, GivesTheStockEmbeddingsOfWindowsOfEdgeIds) {
  // A per-layer embedder that remaps the ids from 40 and treats the id 50
  // apart, for ids up to 63; and the text embedder, with a table of 32 rows.
  constexpr int kBound = 40;
  constexpr int kSpecial = 50;
  constexpr int kLargest = 63;
  TinyWindowedEmbedder per_layer = PerLayerEmbedder();
  per_layer.remap_bound = kBound;
  per_layer.special_id = kSpecial;
  ASSERT_OK_AND_ASSIGN(
      auto resources, TestModelResources::Create(
                          {.text = BuildFakeTextEmbedder(),
                           .per_layer = BuildTinyWindowedEmbedder(per_layer)}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> stock_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> fast_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  auto* stock =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(stock_executor.get());
  auto* fast =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(fast_executor.get());
  ASSERT_NE(stock, nullptr);
  ASSERT_NE(fast, nullptr);
  const FastEmbeddings replaced = ApplyFastEmbeddings(*fast, *resources);
  ASSERT_TRUE(replaced.text);
  ASSERT_TRUE(replaced.per_layer);
  const int stock_windows_before = FastEmbeddingsStockWindowsForTesting();

  // Every window of the ids at the edges: padding and another negative id,
  // the first ids, the bound, the special id and the largest id, each with
  // its neighbours.
  const std::vector<int> ids = {
      -2,         -1,           0,          1,
      kBound - 1, kBound,       kBound + 1, kSpecial - 1,
      kSpecial,   kSpecial + 1, kLargest};
  EmbeddingLookupText* stock_per_layer =
      ExecutorInternals::per_layer_embedding_lookup(*stock)
          ->GetTextEmbeddingLookup();
  EmbeddingLookupText* fast_per_layer =
      ExecutorInternals::per_layer_embedding_lookup(*fast)
          ->GetTextEmbeddingLookup();
  ASSERT_NE(fast_per_layer, stock_per_layer);
  std::vector<float> expected(stock_per_layer->GetFloatsPerToken());
  std::vector<float> actual(fast_per_layer->GetFloatsPerToken());
  int num_windows = 0;
  int num_differences = 0;
  for (const int first : ids) {
    for (const int second : ids) {
      for (const int third : ids) {
        const std::vector<int> window = {first, second, third};
        ASSERT_OK(stock_per_layer->LookupPrefill(window, expected));
        ASSERT_OK(fast_per_layer->LookupPrefill(window, actual));
        ++num_windows;
        if (std::memcmp(expected.data(), actual.data(),
                        expected.size() * sizeof(float)) != 0) {
          ++num_differences;
          ADD_FAILURE() << "Another embedding for the window " << first << ", "
                        << second << ", " << third;
        }
      }
    }
  }
  EXPECT_EQ(num_windows, 11 * 11 * 11);
  EXPECT_EQ(num_differences, 0);
  // The embedder does treat those ids apart: the id at the bound is the id 0
  // again, and the special id is not the id next to it.
  const auto embedding_of = [&](std::vector<int> window) {
    std::vector<float> embedding(fast_per_layer->GetFloatsPerToken());
    EXPECT_OK(fast_per_layer->LookupPrefill(window, embedding));
    return embedding;
  };
  EXPECT_EQ(embedding_of({1, 2, kBound}), embedding_of({1, 2, 0}));
  EXPECT_NE(embedding_of({1, 2, kBound - 1}), embedding_of({1, 2, kBound}));
  EXPECT_NE(embedding_of({1, 2, kSpecial}),
            embedding_of({1, 2, kSpecial - kBound}));

  // The text embedder: the ids at the ends of its table, and the ids after
  // it, which the stock lookup fails for.
  EmbeddingLookupManager* stock_text =
      ExecutorInternals::embedding_lookup(*stock);
  EmbeddingLookupManager* fast_text =
      ExecutorInternals::embedding_lookup(*fast);
  for (const int id : {-2, -1, 0, 1, kFakeVocabSize - 2, kFakeVocabSize - 1,
                       kFakeVocabSize, kFakeVocabSize + 1}) {
    SCOPED_TRACE(absl::StrCat("The id ", id));
    std::vector<float> expected_text(kFakeEmbedDim, -1.0f);
    std::vector<float> actual_text(kFakeEmbedDim, -1.0f);
    const absl::Status expected_status =
        stock_text->LookupPrefill(id, expected_text);
    const absl::Status actual_status =
        fast_text->LookupPrefill(id, actual_text);
    EXPECT_EQ(actual_status.code(), expected_status.code());
    EXPECT_EQ(expected_status.ok(), id < kFakeVocabSize);
    if (expected_status.ok()) {
      EXPECT_EQ(actual_text, expected_text);
    }
  }
  // Only the two ids after the table were left to an embedder's graph.
  EXPECT_EQ(FastEmbeddingsStockWindowsForTesting(), stock_windows_before + 2);
}

// The bytes of the output of a prefill call of `lookup` for `tokens` after
// `preceding`: an output of `capacity` tokens, written from its token
// `offset` and `extra_offset_bytes` further, whose bytes are all 0x5A before
// the call. Nothing for a call that fails, with its status in `status`.
std::optional<std::string> PrefillCall(EmbeddingLookupText& lookup,
                                       const std::vector<int>& tokens,
                                       const std::vector<int>& preceding,
                                       size_t capacity, size_t offset,
                                       absl::Status& status,
                                       size_t extra_offset_bytes = 0) {
  const auto type = lookup.GetOutputBufferType();
  ABSL_CHECK(type.has_value());
  const auto dimensions = type->Layout().Dimensions();
  std::vector<int32_t> call_dimensions(dimensions.begin(), dimensions.end());
  call_dimensions[1] = static_cast<int32_t>(capacity);
  const size_t row_bytes = lookup.GetFloatsPerToken() * sizeof(float);
  auto buffer = TensorBuffer::CreateManagedHostMemory(
      RankedTensorType(
          ElementType::Float32,
          Layout(Dimensions(call_dimensions.begin(), call_dimensions.end()))),
      capacity * row_bytes);
  ABSL_CHECK(buffer.HasValue());
  {
    auto bytes =
        TensorBufferScopedLock::Create(*buffer, TensorBuffer::LockMode::kWrite);
    ABSL_CHECK(bytes.HasValue());
    std::memset(bytes->second, 0x5A, capacity * row_bytes);
  }
  status = lookup.LookupPrefill(
      tokens, &*buffer, offset * row_bytes + extra_offset_bytes, preceding);
  if (!status.ok()) {
    return std::nullopt;
  }
  auto bytes =
      TensorBufferScopedLock::Create(*buffer, TensorBuffer::LockMode::kRead);
  ABSL_CHECK(bytes.HasValue());
  return std::string(static_cast<const char*>(bytes->second),
                     capacity * row_bytes);
}

TEST_F(FastEmbeddingsTest, AWholePrefillCallIsThatOfTheStockLookup) {
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(FastModels()));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> stock_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> fast_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  auto* stock =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(stock_executor.get());
  auto* fast =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(fast_executor.get());
  ASSERT_NE(stock, nullptr);
  ASSERT_NE(fast, nullptr);
  const FastEmbeddings replaced = ApplyFastEmbeddings(*fast, *resources);
  ASSERT_TRUE(replaced.text);
  ASSERT_TRUE(replaced.per_layer);

  // Ids of the vocabulary, with the padding id and another negative id among
  // them: a token for which the lookup of single tokens runs no model, and a
  // part of the windows of the other one.
  std::vector<int> ids;
  for (int i = 0; i < 300; ++i) {
    ids.push_back((3 + 7 * i) % kFakeVocabSize);
  }
  ids[1] = -1;
  ids[40] = -2;
  ids[298] = -1;
  for (const bool per_layer : {false, true}) {
    SCOPED_TRACE(per_layer ? "The per-layer embedder" : "The text embedder");
    EmbeddingLookupText* stock_lookup =
        (per_layer ? ExecutorInternals::per_layer_embedding_lookup(*stock)
                   : ExecutorInternals::embedding_lookup(*stock))
            ->GetTextEmbeddingLookup();
    EmbeddingLookupText* fast_lookup =
        (per_layer ? ExecutorInternals::per_layer_embedding_lookup(*fast)
                   : ExecutorInternals::embedding_lookup(*fast))
            ->GetTextEmbeddingLookup();
    ASSERT_NE(fast_lookup, stock_lookup);
    // From a call of one token, which is the stock lookup's as before, to
    // calls that several threads compute.
    for (const size_t num_tokens : {1, 2, 3, 31, 64, 65, 299, 300}) {
      for (const size_t offset : {0, 2}) {
        for (const size_t unused : {0, 3}) {
          for (const std::vector<int>& preceding :
               {std::vector<int>{}, std::vector<int>{4},
                std::vector<int>{9, -1, 4, 2}}) {
            SCOPED_TRACE(absl::StrCat(num_tokens, " tokens from the token ",
                                      offset, " of an output with ", unused,
                                      " more, after ", preceding.size()));
            const std::vector<int> tokens(ids.begin(),
                                          ids.begin() + num_tokens);
            const size_t capacity = offset + num_tokens + unused;
            absl::Status stock_status;
            absl::Status fast_status;
            const std::optional<std::string> expected =
                PrefillCall(*stock_lookup, tokens, preceding, capacity, offset,
                            stock_status);
            const int runs_before = FastEmbeddingsModelRunsForTesting();
            const std::optional<std::string> actual = PrefillCall(
                *fast_lookup, tokens, preceding, capacity, offset, fast_status);
            ASSERT_OK(stock_status);
            ASSERT_OK(fast_status);
            EXPECT_TRUE(*actual == *expected);
            // The model of the custom operator ran for the last token alone,
            // and not at all for a padding id of the lookup of single tokens.
            EXPECT_EQ(FastEmbeddingsModelRunsForTesting() - runs_before,
                      !per_layer && tokens.back() < 0 ? 0 : 1);
          }
        }
      }
    }
  }
}

TEST_F(FastEmbeddingsTest, ManyPrefillCallsInARowAreThoseOfTheStockLookup) {
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(FastModels()));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> stock_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> fast_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  auto* stock =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(stock_executor.get());
  auto* fast =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(fast_executor.get());
  ASSERT_NE(stock, nullptr);
  ASSERT_NE(fast, nullptr);
  const FastEmbeddings replaced = ApplyFastEmbeddings(*fast, *resources);
  ASSERT_TRUE(replaced.text);
  ASSERT_TRUE(replaced.per_layer);

  // Calls that several threads compute, one right after the other. A call
  // does not wait for a thread of the pool that starts late, and such a
  // thread must leave the calls after its own alone.
  std::vector<int> tokens;
  for (int i = 0; i < 300; ++i) {
    tokens.push_back((5 + 11 * i) % kFakeVocabSize);
  }
  for (const bool per_layer : {false, true}) {
    SCOPED_TRACE(per_layer ? "The per-layer embedder" : "The text embedder");
    EmbeddingLookupText* stock_lookup =
        (per_layer ? ExecutorInternals::per_layer_embedding_lookup(*stock)
                   : ExecutorInternals::embedding_lookup(*stock))
            ->GetTextEmbeddingLookup();
    EmbeddingLookupText* fast_lookup =
        (per_layer ? ExecutorInternals::per_layer_embedding_lookup(*fast)
                   : ExecutorInternals::embedding_lookup(*fast))
            ->GetTextEmbeddingLookup();
    const size_t row_bytes = stock_lookup->GetFloatsPerToken() * sizeof(float);
    absl::Status stock_status;
    const std::optional<std::string> expected =
        PrefillCall(*stock_lookup, tokens, {}, tokens.size(), 0, stock_status);
    ASSERT_OK(stock_status);
    for (int call = 0; call < 400; ++call) {
      // Of two lengths in turns, so that a call has other chunks than the
      // call before it. The rows of the tokens of the shorter call are those
      // of the longer one.
      const size_t num_tokens = call % 2 == 0 ? tokens.size() : 150;
      absl::Status fast_status;
      const std::optional<std::string> actual = PrefillCall(
          *fast_lookup,
          std::vector<int>(tokens.begin(), tokens.begin() + num_tokens), {},
          tokens.size(), 0, fast_status);
      ASSERT_OK(fast_status);
      ASSERT_EQ(actual->compare(0, num_tokens * row_bytes, *expected, 0,
                                num_tokens * row_bytes),
                0)
          << "The call " << call;
    }
  }
}

TEST_F(FastEmbeddingsTest,
       ALookupOfOneEmbeddingIsTheStockLookupsWithoutAModelRun) {
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(FastModels()));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> stock_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> fast_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  auto* stock =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(stock_executor.get());
  auto* fast =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(fast_executor.get());
  ASSERT_NE(stock, nullptr);
  ASSERT_NE(fast, nullptr);
  const FastEmbeddings replaced = ApplyFastEmbeddings(*fast, *resources);
  ASSERT_TRUE(replaced.text);
  ASSERT_TRUE(replaced.per_layer);

  // What a decode step gives the lookup: the token alone, and the token after
  // those before it, which are fewer than the window of the per-layer
  // embedder, as many, or more. The padding id and another negative id are
  // among them.
  const std::vector<std::vector<int>> windows = {{5},
                                                 {0},
                                                 {kFakeVocabSize - 1},
                                                 {3, 9},
                                                 {-1, 4},
                                                 {4, -1},
                                                 {9, -1, 4},
                                                 {-2, 4, 7},
                                                 {4, 2, 9, 11},
                                                 {1, 2, 3, 4, 5, 6}};
  for (const bool per_layer : {false, true}) {
    SCOPED_TRACE(per_layer ? "The per-layer embedder" : "The text embedder");
    EmbeddingLookupText* stock_lookup =
        (per_layer ? ExecutorInternals::per_layer_embedding_lookup(*stock)
                   : ExecutorInternals::embedding_lookup(*stock))
            ->GetTextEmbeddingLookup();
    EmbeddingLookupText* fast_lookup =
        (per_layer ? ExecutorInternals::per_layer_embedding_lookup(*fast)
                   : ExecutorInternals::embedding_lookup(*fast))
            ->GetTextEmbeddingLookup();
    ASSERT_NE(fast_lookup, stock_lookup);
    const size_t num_floats = stock_lookup->GetFloatsPerToken();
    ASSERT_EQ(fast_lookup->GetFloatsPerToken(), num_floats);
    for (const std::vector<int>& window : windows) {
      SCOPED_TRACE(absl::StrCat("A window of ", window.size(),
                                " tokens that ends in ", window.back()));
      std::vector<float> expected(num_floats, 1.0f);
      std::vector<float> actual(num_floats, 2.0f);
      ASSERT_OK(stock_lookup->LookupDecode(window, expected));
      const int runs_before = FastEmbeddingsModelRunsForTesting();
      ASSERT_OK(fast_lookup->LookupDecode(window, actual));
      EXPECT_EQ(FastEmbeddingsModelRunsForTesting(), runs_before);
      EXPECT_EQ(std::memcmp(actual.data(), expected.data(),
                            num_floats * sizeof(float)),
                0);
    }
    // A call that is not valid is the stock lookup's, with its error: one
    // without a token, and one whose output is not of the size of an
    // embedding.
    std::vector<float> expected(num_floats);
    std::vector<float> actual(num_floats);
    const absl::Status no_token =
        stock_lookup->LookupDecode(std::vector<int>(), expected);
    EXPECT_FALSE(no_token.ok());
    EXPECT_EQ(fast_lookup->LookupDecode(std::vector<int>(), actual), no_token);
    expected.resize(num_floats + 1);
    actual.resize(num_floats + 1);
    const absl::Status another_size =
        stock_lookup->LookupDecode(windows[0], expected);
    EXPECT_FALSE(another_size.ok());
    EXPECT_EQ(fast_lookup->LookupDecode(windows[0], actual), another_size);
  }
}

TEST_F(FastEmbeddingsTest, AWholePrefillCallThatFailsIsThatOfTheStockLookup) {
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(FastModels()));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> stock_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> fast_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  auto* stock =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(stock_executor.get());
  auto* fast =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(fast_executor.get());
  ASSERT_NE(stock, nullptr);
  ASSERT_NE(fast, nullptr);
  ASSERT_TRUE(ApplyFastEmbeddings(*fast, *resources).text);
  EmbeddingLookupText* stock_lookup =
      ExecutorInternals::embedding_lookup(*stock)->GetTextEmbeddingLookup();
  EmbeddingLookupText* fast_lookup =
      ExecutorInternals::embedding_lookup(*fast)->GetTextEmbeddingLookup();

  // An id after the table, which the program leaves to the embedder's graph
  // and the graph fails for: as the first token, in the middle and as the
  // last token of a call that several threads compute.
  for (const size_t at : {0, 70, 199}) {
    SCOPED_TRACE(absl::StrCat("The id after the table is the token ", at));
    std::vector<int> tokens;
    for (int i = 0; i < 200; ++i) {
      tokens.push_back((3 + 7 * i) % kFakeVocabSize);
    }
    tokens[at] = kFakeVocabSize;
    absl::Status stock_status;
    absl::Status fast_status;
    const int stock_windows_before = FastEmbeddingsStockWindowsForTesting();
    EXPECT_FALSE(
        PrefillCall(*stock_lookup, tokens, {}, tokens.size(), 0, stock_status)
            .has_value());
    EXPECT_FALSE(
        PrefillCall(*fast_lookup, tokens, {}, tokens.size(), 0, fast_status)
            .has_value());
    EXPECT_EQ(fast_status.code(), stock_status.code());
    // The embedder's own graph was asked for that id: once by the stock loop
    // of the whole call, and before that once more if it is the last token,
    // which the stock lookup gets first.
    EXPECT_EQ(FastEmbeddingsStockWindowsForTesting(),
              stock_windows_before + (at == 199 ? 2 : 1));
  }
  // An output that the tokens do not fit into, from its start and from its
  // second token, an offset that is not a whole number of tokens, and no
  // output: what the stock lookup says.
  const std::vector<int> tokens = {3, 4, 5, 6};
  absl::Status stock_status;
  absl::Status fast_status;
  EXPECT_FALSE(
      PrefillCall(*stock_lookup, tokens, {}, 3, 0, stock_status).has_value());
  EXPECT_FALSE(
      PrefillCall(*fast_lookup, tokens, {}, 3, 0, fast_status).has_value());
  EXPECT_EQ(fast_status, stock_status);
  EXPECT_FALSE(
      PrefillCall(*stock_lookup, tokens, {}, 4, 1, stock_status).has_value());
  EXPECT_FALSE(
      PrefillCall(*fast_lookup, tokens, {}, 4, 1, fast_status).has_value());
  EXPECT_EQ(fast_status, stock_status);
  EXPECT_FALSE(PrefillCall(*stock_lookup, tokens, {}, 4, 0, stock_status,
                           /*extra_offset_bytes=*/1)
                   .has_value());
  EXPECT_FALSE(PrefillCall(*fast_lookup, tokens, {}, 4, 0, fast_status,
                           /*extra_offset_bytes=*/1)
                   .has_value());
  EXPECT_EQ(fast_status, stock_status);
  EXPECT_EQ(fast_lookup->LookupPrefill(tokens, /*prefill_output=*/nullptr,
                                       /*byte_offset=*/0,
                                       /*preceding_tokens=*/{}),
            stock_lookup->LookupPrefill(tokens, /*prefill_output=*/nullptr,
                                        /*byte_offset=*/0,
                                        /*preceding_tokens=*/{}));
}

TEST_F(FastEmbeddingsTest,
       AWholePrefillCallWithARowLeftToTheGraphIsThatOfTheStockLookup) {
  // A text embedder that multiplies its rows by 2e37. Its table holds the
  // integers 0 to 31, and a float from 18 on gives an infinity, a product
  // that the kernels of the interpreter do not agree on: the program leaves
  // such a row to the embedder's own graph, which computes it.
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      TestModelResources::Create(
          {.text = BuildFakeTextEmbedder(/*external=*/false,
                                         /*external_bytes=*/nullptr,
                                         /*older_notation=*/false,
                                         /*num_instructions=*/16,
                                         /*factor=*/2e37f),
           .per_layer = BuildTinyWindowedEmbedder(PerLayerEmbedder())}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> stock_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> fast_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  auto* stock =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(stock_executor.get());
  auto* fast =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(fast_executor.get());
  ASSERT_NE(stock, nullptr);
  ASSERT_NE(fast, nullptr);
  ASSERT_TRUE(ApplyFastEmbeddings(*fast, *resources).text);
  EmbeddingLookupText* stock_lookup =
      ExecutorInternals::embedding_lookup(*stock)->GetTextEmbeddingLookup();
  EmbeddingLookupText* fast_lookup =
      ExecutorInternals::embedding_lookup(*fast)->GetTextEmbeddingLookup();

  // Tokens whose rows hold no float above 17, which the program computes.
  constexpr int kComputed[] = {0, 1, 2, 3, 13, 14, 15};
  std::vector<int> tokens;
  for (int i = 0; i < 200; ++i) {
    tokens.push_back(kComputed[i % 7]);
  }
  absl::Status stock_status;
  absl::Status fast_status;
  {
    const std::optional<std::string> expected =
        PrefillCall(*stock_lookup, tokens, {}, tokens.size(), 0, stock_status);
    const int runs_before = FastEmbeddingsModelRunsForTesting();
    const int stock_windows_before = FastEmbeddingsStockWindowsForTesting();
    const std::optional<std::string> actual =
        PrefillCall(*fast_lookup, tokens, {}, tokens.size(), 0, fast_status);
    ASSERT_OK(stock_status);
    ASSERT_OK(fast_status);
    EXPECT_TRUE(*actual == *expected);
    EXPECT_EQ(FastEmbeddingsModelRunsForTesting() - runs_before, 1);
    EXPECT_EQ(FastEmbeddingsStockWindowsForTesting(), stock_windows_before);
  }
  // The token 4 has the float 22 in its row. In the middle of the call, it
  // leaves the whole call to the stock loop: one run of the model for the
  // last token, which the stock lookup gets first, and one for every token.
  // The embedder's own graph computes the row of the token 4, once.
  tokens[70] = 4;
  const std::optional<std::string> expected =
      PrefillCall(*stock_lookup, tokens, {}, tokens.size(), 0, stock_status);
  const int runs_before = FastEmbeddingsModelRunsForTesting();
  const int stock_windows_before = FastEmbeddingsStockWindowsForTesting();
  const std::optional<std::string> actual =
      PrefillCall(*fast_lookup, tokens, {}, tokens.size(), 0, fast_status);
  ASSERT_OK(stock_status);
  ASSERT_OK(fast_status);
  EXPECT_TRUE(*actual == *expected);
  EXPECT_EQ(FastEmbeddingsModelRunsForTesting() - runs_before, 201);
  EXPECT_EQ(FastEmbeddingsStockWindowsForTesting(), stock_windows_before + 1);
}

TEST_F(FastEmbeddingsTest,
       ALookupOfOneEmbeddingWithARowLeftToTheGraphIsTheStockLookups) {
  // The text embedder that multiplies its rows by 2e37, as above: the program
  // leaves a row with a float from 18 on to the embedder's own graph.
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      TestModelResources::Create(
          {.text = BuildFakeTextEmbedder(/*external=*/false,
                                         /*external_bytes=*/nullptr,
                                         /*older_notation=*/false,
                                         /*num_instructions=*/16,
                                         /*factor=*/2e37f),
           .per_layer = BuildTinyWindowedEmbedder(PerLayerEmbedder())}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> stock_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> fast_executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  auto* stock =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(stock_executor.get());
  auto* fast =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(fast_executor.get());
  ASSERT_NE(stock, nullptr);
  ASSERT_NE(fast, nullptr);
  ASSERT_TRUE(ApplyFastEmbeddings(*fast, *resources).text);
  EmbeddingLookupText* stock_lookup =
      ExecutorInternals::embedding_lookup(*stock)->GetTextEmbeddingLookup();
  EmbeddingLookupText* fast_lookup =
      ExecutorInternals::embedding_lookup(*fast)->GetTextEmbeddingLookup();

  // The program computes the row of the token 1 without a run of the model.
  // The token 4 has the float 22 in its row: the model runs, and the
  // embedder's own graph computes the row.
  for (const int token : {1, 4}) {
    SCOPED_TRACE(absl::StrCat("The token ", token));
    std::vector<float> expected(kFakeEmbedDim);
    std::vector<float> actual(kFakeEmbedDim);
    ASSERT_OK(stock_lookup->LookupDecode(token, expected));
    const int runs_before = FastEmbeddingsModelRunsForTesting();
    const int stock_windows_before = FastEmbeddingsStockWindowsForTesting();
    ASSERT_OK(fast_lookup->LookupDecode(token, actual));
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(),
                          kFakeEmbedDim * sizeof(float)),
              0);
    EXPECT_EQ(FastEmbeddingsModelRunsForTesting() - runs_before,
              token == 4 ? 1 : 0);
    EXPECT_EQ(FastEmbeddingsStockWindowsForTesting() - stock_windows_before,
              token == 4 ? 1 : 0);
  }
}

TEST_F(FastEmbeddingsTest, LeavesAWindowThatFailsToTheEmbeddersGraph) {
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      TestModelResources::Create(
          {.text = BuildDividingTextEmbedder(),
           .per_layer = BuildTinyWindowedEmbedder(PerLayerEmbedder())}));
  // The token 3 divides by zero in the text embedder: the prefill fails with
  // the stock lookup, and so it does with the program.
  for (const std::vector<int>& prompt :
       {std::vector<int>{5, 6, 3, 7, 8}, std::vector<int>{3, 1},
        std::vector<int>{5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 3, 15}}) {
    SCOPED_TRACE(absl::StrCat("A prompt of ", prompt.size(), " tokens"));
    const StockRun stock =
        RunStockExecutor(*resources, /*fast=*/false, {prompt});
    const StockRun fast = RunStockExecutor(*resources, /*fast=*/true, {prompt});
    EXPECT_TRUE(fast.fast.text);
    EXPECT_FALSE(stock.status.ok());
    EXPECT_EQ(fast.status.code(), stock.status.code());
    // The message of the stock lookup, and then what the kernel said.
    EXPECT_THAT(fast.status.message(),
                testing::StartsWith(stock.status.message()));
    EXPECT_EQ(fast.embeddings, stock.embeddings);
  }
  // Without that token the prefill is the stock lookup's.
  const std::vector<int> prompt = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  const StockRun stock = RunStockExecutor(*resources, /*fast=*/false, {prompt});
  const StockRun fast = RunStockExecutor(*resources, /*fast=*/true, {prompt});
  EXPECT_THAT(stock.embeddings, SizeIs(2));
  ExpectTheSameRun(fast, stock);
}

TEST_F(FastEmbeddingsTest, ALookupAfterOneThatFailedGivesTheStockEmbedding) {
  ASSERT_OK_AND_ASSIGN(
      auto resources,
      TestModelResources::Create(
          {.text = BuildDividingTextEmbedder(),
           .per_layer = BuildTinyWindowedEmbedder(PerLayerEmbedder())}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  // The embeddings of the tokens 0 to 31 from the text lookup of an executor,
  // or nothing for a token that it fails for; and how many of the tokens were
  // left to the embedder's graph.
  int num_stock_windows = 0;
  const auto embeddings_of = [&](bool fast) {
    std::vector<std::vector<float>> embeddings;
    auto executor = CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                         env, *resources);
    EXPECT_OK(executor);
    if (!executor.ok()) {
      return embeddings;
    }
    auto* stock =
        dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(executor->get());
    if (fast) {
      EXPECT_TRUE(ApplyFastEmbeddings(*stock, *resources).text);
    }
    EmbeddingLookupManager* text = ExecutorInternals::embedding_lookup(*stock);
    const int before = FastEmbeddingsStockWindowsForTesting();
    for (int token = 0; token < kFakeVocabSize; ++token) {
      std::vector<float> embedding(kFakeEmbedDim);
      if (!text->LookupPrefill(token, embedding).ok()) {
        embedding.clear();
      }
      embeddings.push_back(std::move(embedding));
    }
    num_stock_windows = FastEmbeddingsStockWindowsForTesting() - before;
    return embeddings;
  };
  const std::vector<std::vector<float>> stock = embeddings_of(/*fast=*/false);
  ASSERT_THAT(stock, SizeIs(kFakeVocabSize));
  EXPECT_THAT(stock[3], IsEmpty());
  EXPECT_THAT(stock[4], SizeIs(kFakeEmbedDim));
  EXPECT_EQ(embeddings_of(/*fast=*/true), stock);
  // Only the token 3 was left to the embedder's graph.
  EXPECT_EQ(num_stock_windows, 1);
}

TEST_F(FastEmbeddingsTest, ReadsATableInASectionOfTheModelsFile) {
  TestModels models = FastModels();
  models.text =
      BuildFakeTextEmbedder(/*external=*/true, &models.text_external_bytes);
  ASSERT_THAT(models.text_external_bytes, Not(IsEmpty()));
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(std::move(models)));
  ASSERT_OK_AND_ASSIGN(auto in_memory,
                       TestModelResources::Create(FastModels()));
  const std::vector<std::vector<int>> turns = {FakePrompt(20)};
  const StockRun stock = RunStockExecutor(*resources, /*fast=*/false, turns);
  ASSERT_OK(stock.status);
  LoggedLines log(kFastPrefix);
  const StockRun fast = RunStockExecutor(*resources, /*fast=*/true, turns);
  ASSERT_OK(fast.status);
  EXPECT_TRUE(fast.fast.text) << testing::PrintToString(log.lines());
  EXPECT_TRUE(fast.fast.per_layer);
  ExpectTheSameRun(fast, stock);
  // The same table as when the model holds it.
  const StockRun fast_in_memory =
      RunStockExecutor(*in_memory, /*fast=*/true, turns);
  EXPECT_EQ(fast.embeddings, fast_in_memory.embeddings);
}

TEST_F(FastEmbeddingsTest, ComputesATextTableOfInt8ValuesWithAScalePerRow) {
  for (const bool external : {false, true}) {
    SCOPED_TRACE(external ? "The table in a section of the model's file"
                          : "The table in the model");
    TestModels models = FastModels();
    models.text = BuildFakeRowScaledTextEmbedder(
        external, external ? &models.text_external_bytes : nullptr);
    ASSERT_EQ(models.text_external_bytes.empty(), !external);
    ASSERT_OK_AND_ASSIGN(auto resources,
                         TestModelResources::Create(std::move(models)));
    // The floats are those of the text embedder with the INT4 table.
    ASSERT_OK_AND_ASSIGN(auto with_int4,
                         TestModelResources::Create(FastModels()));
    for (const auto& turns : Prompts()) {
      SCOPED_TRACE(absl::StrCat(turns.size(), " turns, the first of ",
                                turns[0].size(), " tokens"));
      const StockRun stock =
          RunStockExecutor(*resources, /*fast=*/false, turns);
      ASSERT_OK(stock.status);
      LoggedLines log(kFastPrefix);
      const int stock_windows_before = FastEmbeddingsStockWindowsForTesting();
      const StockRun fast = RunStockExecutor(*resources, /*fast=*/true, turns);
      ASSERT_OK(fast.status);
      EXPECT_TRUE(fast.fast.text) << testing::PrintToString(log.lines());
      EXPECT_TRUE(fast.fast.per_layer);
      // The program computed every window: none was left to a graph.
      EXPECT_EQ(FastEmbeddingsStockWindowsForTesting(), stock_windows_before);
      EXPECT_THAT(stock.embeddings, Not(IsEmpty()));
      ExpectTheSameRun(fast, stock);
      const StockRun fast_with_int4 =
          RunStockExecutor(*with_int4, /*fast=*/true, turns);
      EXPECT_EQ(fast.embeddings, fast_with_int4.embeddings);
    }
  }
}

// The creator that a binary registers when it is loaded, for a model whose
// embedders the probe refuses: the run is the stock run, and says so once for
// each embedder.
TEST_F(FastEmbeddingsTest, TheCreatorKeepsTheStockLookupsThatTheProbeRefuses) {
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(FastModels()));
  const std::vector<int> prompt = FakePrompt(20);
  const std::vector<SpeculativeDrafterKind> kinds =
      BuiltinSpeculativeDrafterKinds();
  const auto generate = [&](LlmExecutor& executor, std::vector<int>& tokens) {
    ASSERT_OK(StartGreedyContext(executor));
    ASSERT_OK(PrefillTokens(executor, prompt));
    ASSERT_OK_AND_ASSIGN(tokens, DecodeTokens(executor, 12));
  };
  // The tokens of the executor that the creator creates for a run on the CPU
  // test route with the fast embeddings on.
  const auto generate_with_the_creator = [&](std::vector<int>& tokens) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LlmExecutor> executor,
        CreateSpeculativeBackendExecutor(
            FakeBaseSettings(), *resources, kinds, /*test_on_cpu=*/true,
            PrefillHostOptions{.fast_embeddings = true}));
    ASSERT_NE(dynamic_cast<PrefillHostExecutor*>(executor.get()), nullptr);
    generate(*executor, tokens);
  };

  // The tokens of the stock executor.
  std::vector<int> stock;
  {
    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                         CreateLlmLiteRtCompiledModelExecutor(
                             FakeBaseSettings(), env, *resources));
    ASSERT_NO_FATAL_FAILURE(generate(*executor, stock));
  }

  // The kernels change one bit of what they compute for the windows that end
  // in the token 1, the second window of both probes.
  std::vector<int> refused;
  {
    LoggedEntries log(kFastPrefix);
    SetFastEmbeddingsFaultForTesting(1);
    generate_with_the_creator(refused);
    SetFastEmbeddingsFaultForTesting(std::nullopt);
    ASSERT_FALSE(HasFatalFailure());
    // One warning for each embedder, of one line, and no line that says that
    // the program computes it.
    EXPECT_THAT(log.lines(absl::LogSeverity::kInfo), IsEmpty());
    EXPECT_THAT(log.lines(absl::LogSeverity::kWarning), SizeIs(2));
    EXPECT_THAT(log.all_lines(), SizeIs(2));
    for (const absl::string_view embedder : {"text", "per-layer"}) {
      EXPECT_THAT(
          log.lines(absl::LogSeverity::kWarning),
          testing::Contains(testing::AllOf(
              testing::StartsWith(absl::StrCat(
                  "NVIDIA fast embeddings: the ", embedder,
                  " embedder keeps the stock lookup: the probe found another "
                  "embedding for window ")),
              Not(HasSubstr("\n")), Not(HasSubstr("\r")))));
    }
    EXPECT_THAT(
        log.all_lines(),
        testing::Each(Not(HasSubstr("is computed by the embedder program"))));
  }
  EXPECT_EQ(refused, stock);

  // Without the fault the same creation computes both embedders with the
  // program, and gives the same tokens.
  std::vector<int> fast;
  {
    LoggedEntries log(kFastPrefix);
    ASSERT_NO_FATAL_FAILURE(generate_with_the_creator(fast));
    EXPECT_THAT(log.lines(absl::LogSeverity::kWarning), IsEmpty());
    EXPECT_THAT(
        log.lines(absl::LogSeverity::kInfo),
        ElementsAre(HasSubstr("the text embedder is computed by the embedder "
                              "program"),
                    HasSubstr("the per-layer embedder is computed by the "
                              "embedder program")));
  }
  EXPECT_EQ(fast, stock);
}
// The run of the command line tool on the CPU test route: the executor that
// the registration creates, for the variables of the environment.
struct ToolRun {
  std::vector<std::string> digest_lines;
  std::vector<std::string> fast_lines;
  std::vector<int> tokens;
};

void RunAsTheTool(TestModelResources& resources, bool with_drafter,
                  const std::vector<int>& prompt, ToolRun& run) {
  LoggedLines digest(kDigestPrefix);
  LoggedLines fast(kFastPrefix);
  SpeculativeBackendRequest request{.backend = Backend::CPU,
                                    .mode = with_drafter
                                                ? SpeculativeDecodingMode::kOn
                                                : SpeculativeDecodingMode::kOff,
                                    .test_on_cpu = true};
  LlmExecutorSettings settings = FakeBaseSettings();
  if (with_drafter) {
    ASSERT_TRUE(UpdateSpeculativeBackendRegistration(
        request, &resources, BuiltinSpeculativeDrafterKinds()));
    settings = FakeBaseSettings(
        SpeculativeDecodingMode::kOn,
        {"prefill_8", "decode", "verify", "verify_2", "verify_3"});
  } else {
    ASSERT_TRUE(UpdatePrefillHostBackendRegistration(request));
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                       ExecutorBackendRegistry::Instance().Create(
                           Backend::CPU, settings, resources));
  if (with_drafter) {
    ASSERT_NE(dynamic_cast<SpeculativeDrafterExecutor*>(executor.get()),
              nullptr);
  } else {
    ASSERT_NE(dynamic_cast<PrefillHostExecutor*>(executor.get()), nullptr);
  }
  ASSERT_OK(StartGreedyContext(*executor));
  ASSERT_OK(PrefillTokens(*executor, prompt));
  ASSERT_OK_AND_ASSIGN(run.tokens, DecodeTokens(*executor, 12));
  run.digest_lines = digest.lines();
  run.fast_lines = fast.lines();
}

TEST_F(FastEmbeddingsTest, TheDigestOfARunIsThatOfARunWithoutIt) {
  const std::vector<int> prompt = FakePrompt(30);
  for (const bool with_drafter : {false, true}) {
    SCOPED_TRACE(with_drafter ? "With a drafter" : "Without a drafter");
    TestModels models = FastModels();
    if (with_drafter) {
      models.drafter_file = "fake_drafter_exact.tflite";
    }
    ASSERT_OK_AND_ASSIGN(auto resources,
                         TestModelResources::Create(std::move(models)));
    const ScopedEnvironmentVariable digest(kDigestVariable, "1");
    ToolRun stock;
    {
      const ScopedEnvironmentVariable variable(kFastVariable, "0");
      RunAsTheTool(*resources, with_drafter, prompt, stock);
    }
    ASSERT_FALSE(HasFatalFailure());
    ToolRun fast;
    RunAsTheTool(*resources, with_drafter, prompt, fast);
    ASSERT_FALSE(HasFatalFailure());

    EXPECT_THAT(stock.fast_lines, IsEmpty());
    EXPECT_THAT(
        fast.fast_lines,
        ElementsAre(HasSubstr("the text embedder is computed by the embedder "
                              "program"),
                    HasSubstr("the per-layer embedder is computed by the "
                              "embedder program")));
    ASSERT_THAT(stock.digest_lines, SizeIs(1));
    EXPECT_EQ(fast.digest_lines, stock.digest_lines);
    EXPECT_EQ(fast.tokens, stock.tokens);

    // And with the masks of the prefill calls filled by the host as well.
    ToolRun both;
    {
      const ScopedEnvironmentVariable variable(kFastVariable, "1");
      const ScopedEnvironmentVariable mask_variable(
          "LITERT_NVIDIA_FAST_PREFILL_MASK", "1");
      LoggedLines mask_lines("NVIDIA fast prefill mask");
      RunAsTheTool(*resources, with_drafter, prompt, both);
      EXPECT_THAT(mask_lines.lines(),
                  ElementsAre(HasSubstr("is filled by the stock executor "
                                        "until"),
                              HasSubstr("the incremental fill of the mask "
                                        "input \"mask\" (BOOL, causal) is "
                                        "active")));
    }
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_THAT(both.fast_lines, SizeIs(2));
    EXPECT_EQ(both.digest_lines, stock.digest_lines);
    EXPECT_EQ(both.tokens, stock.tokens);
  }
}

TEST_F(FastEmbeddingsTest, AreOnAndRegisterTheExecutorUnlessTheVariableIsZero) {
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(FastModels()));
  const SpeculativeBackendRequest request{.backend = Backend::CPU,
                                          .test_on_cpu = true};
  {
    const ScopedEnvironmentVariable variable(kFastVariable, "0");
    EXPECT_FALSE(PrefillHostOptions::FromEnvironment().fast_embeddings);
    EXPECT_FALSE(PrefillHostOptions::FromEnvironment().Any());
    EXPECT_FALSE(UpdatePrefillHostBackendRegistration(request));
  }
  for (const char* value : {static_cast<const char*>(nullptr), "", "1"}) {
    SCOPED_TRACE(value == nullptr ? std::string("unset")
                                  : absl::StrCat("'", value, "'"));
    const ScopedEnvironmentVariable variable(kFastVariable, value);
    EXPECT_TRUE(PrefillHostOptions::FromEnvironment().fast_embeddings);
    ToolRun fast;
    RunAsTheTool(*resources, /*with_drafter=*/false, FakePrompt(9), fast);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_THAT(fast.fast_lines, SizeIs(2));
    EXPECT_THAT(fast.digest_lines, IsEmpty());
  }
}

}  // namespace
}  // namespace litert::lm::nvidia
