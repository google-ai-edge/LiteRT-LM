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

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/blocking_counter.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/c/litert_common.h"  // from @litert
#include "litert/c/litert_model.h"  // from @litert
#include "litert/c/litert_model_types.h"  // from @litert
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_custom_op_kernel.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_expected.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/embedding_lookup/embedding_lookup_text.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/nvidia/embedder_program.h"
#include "runtime/executor/nvidia/executor_internals.h"
#include "runtime/framework/threadpool.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/status_macros.h"
// `third_party/tensorflow/lite/schema/schema_generated.h` is used directly for
// OSS/Copybara compatibility.
#include "tflite/schema/schema_generated.h"  // from @litert  // NOLINT(misc-include-cleaner)

namespace litert::lm::nvidia {
namespace {

// NOLINTBEGIN(misc-include-cleaner)

// The custom operator of the models that the lookups run.
constexpr char kOperatorName[] = "LiteRtLmNvidiaEmbedder";

// The token of `SetFastEmbeddingsFaultForTesting()`, or this for none.
constexpr int64_t kNoFault = -1;
std::atomic<int64_t> fault_for_testing{kNoFault};
std::atomic<int> num_stock_windows_for_testing{0};
std::atomic<int> num_model_runs_for_testing{0};

// The text lookup of an `EmbeddingLookupManager`, which it keeps protected.
// As `ExecutorInternals` does for the stock executor: the class is never
// instantiated, and derives from the manager only to be allowed to name the
// member.
class ManagerInternals : public EmbeddingLookupManager {
 public:
  ManagerInternals() = delete;

  static std::unique_ptr<EmbeddingLookupText>& text_lookup(
      EmbeddingLookupManager& manager) {
    return manager.*&ManagerInternals::text_embedding_lookup_;
  }
};

// The constants of an embedder that its model keeps out of memory, in a
// section of the model's file or in memory that the resources name: the
// tensors whose `external_buffer` the model's flatbuffer describes.
class ExternalEmbedderWeights {
 public:
  // Null if the embedder of `type` has no such constants, or if they cannot
  // be found: the program then has the constants that the model holds.
  static std::unique_ptr<ExternalEmbedderWeights> Create(
      ModelResources& resources, proto::LlmMetadata::TfLiteModelType type) {
    const auto buffer = resources.GetTFLiteModelBuffer(type);
    if (!buffer.ok() || buffer->empty()) {
      return nullptr;
    }
    const tflite::Model* model = tflite::GetModel(buffer->data());
    if (model == nullptr || model->subgraphs() == nullptr ||
        model->external_buffers() == nullptr ||
        model->external_buffer_groups() == nullptr) {
      return nullptr;
    }
    // The subgraph of the first signature, which the lookup runs.
    const uint32_t subgraph_index =
        model->signature_defs() != nullptr &&
                !model->signature_defs()->empty()
            ? model->signature_defs()->Get(0)->subgraph_index()
            : 0;
    if (subgraph_index >= model->subgraphs()->size() ||
        model->subgraphs()->Get(subgraph_index)->tensors() == nullptr) {
      return nullptr;
    }
    auto files = GetExternalWeightResources(resources, type);
    if (!files.ok()) {
      return nullptr;
    }
    auto weights = absl::WrapUnique(new ExternalEmbedderWeights());
    weights->model_ = model;
    weights->subgraph_ = model->subgraphs()->Get(subgraph_index);
    weights->files_ = std::move(*files);
    weights->in_memory_ = resources.GetWeightInMemoryMap(type);
    return weights;
  }

  // The bytes of the constant `tensor`, or none.
  absl::Span<const uint8_t> BytesOf(LiteRtTensor tensor) {
    uint32_t index = 0;
    if (LiteRtGetTensorIndex(tensor, &index) != kLiteRtStatusOk ||
        index >= subgraph_->tensors()->size()) {
      return {};
    }
    const uint32_t id = subgraph_->tensors()->Get(index)->external_buffer();
    if (id == 0) {
      return {};
    }
    const tflite::ExternalBuffer* external = nullptr;
    for (const tflite::ExternalBuffer* candidate :
         *model_->external_buffers()) {
      if (candidate != nullptr && candidate->id() == id) {
        external = candidate;
      }
    }
    if (external == nullptr || external->length() == 0 ||
        external->group() >= model_->external_buffer_groups()->size()) {
      return {};
    }
    const tflite::ExternalBufferGroup* group =
        model_->external_buffer_groups()->Get(external->group());
    if (group == nullptr || group->name() == nullptr) {
      return {};
    }
    const std::string name = group->name()->str();
    const uint64_t offset = external->offset();
    const uint64_t length = external->length();
    if (in_memory_ != nullptr) {
      if (const auto it = in_memory_->find(name);
          it != in_memory_->end() && offset <= it->second.size() &&
          length <= it->second.size() - offset) {
        return absl::MakeConstSpan(
            reinterpret_cast<const uint8_t*>(it->second.data()) + offset,
            length);
      }
    }
    if (!files_.scoped_file.has_value()) {
      return {};
    }
    const auto section = files_.sections.find(name);
    if (section == files_.sections.end() || offset > section->second.length ||
        length > section->second.length - offset) {
      return {};
    }
    // The table is only read. A view of the default access is copy-on-write,
    // and Windows charges such a view its whole size against the commit limit
    // when it is mapped.
    auto mapping = MemoryMappedFile::Create(
        files_.scoped_file->file(), section->second.offset + offset, length,
        /*key=*/"", MemoryMappedFile::Access::kRead);
    if (!mapping.ok() || (*mapping)->length() < length) {
      return {};
    }
    mappings_.push_back(std::move(*mapping));
    return absl::MakeConstSpan(
        static_cast<const uint8_t*>(mappings_.back()->data()), length);
  }

 private:
  ExternalEmbedderWeights() = default;

  const tflite::Model* model_ = nullptr;
  const tflite::SubGraph* subgraph_ = nullptr;
  ExternalWeightResources files_;
  const absl::flat_hash_map<std::string, absl::Span<const std::byte>>*
      in_memory_ = nullptr;
  // What `BytesOf()` gave out of the file: mapped as long as this lives.
  std::vector<std::unique_ptr<MemoryMappedFile>> mappings_;
};

// The first signature of an embedder, which the stock lookup runs: its key,
// and the name and the shape of its input and of its output.
struct EmbedderSignature {
  std::string key;
  std::string input_name;
  std::vector<int32_t> input_dims;
  std::string output_name;
  std::vector<int32_t> output_dims;
};

absl::StatusOr<std::vector<int32_t>> DimsOf(LiteRtTensor tensor) {
  LiteRtRankedTensorType type;
  if (LiteRtGetRankedTensorType(tensor, &type) != kLiteRtStatusOk) {
    return absl::InternalError("The embedder's signature cannot be read.");
  }
  return std::vector<int32_t>(type.layout.dimensions,
                              type.layout.dimensions + type.layout.rank);
}

absl::StatusOr<EmbedderSignature> SignatureOf(const litert::Model& embedder) {
  LiteRtSignature signature = nullptr;
  LiteRtParamIndex num_inputs = 0;
  LiteRtParamIndex num_outputs = 0;
  const char* key = nullptr;
  const char* input_name = nullptr;
  const char* output_name = nullptr;
  LiteRtTensor input = nullptr;
  LiteRtTensor output = nullptr;
  if (LiteRtGetModelSignature(embedder.Get(), 0, &signature) !=
          kLiteRtStatusOk ||
      LiteRtGetSignatureKey(signature, &key) != kLiteRtStatusOk ||
      LiteRtGetNumSignatureInputs(signature, &num_inputs) != kLiteRtStatusOk ||
      LiteRtGetNumSignatureOutputs(signature, &num_outputs) !=
          kLiteRtStatusOk ||
      num_inputs != 1 || num_outputs != 1 ||
      LiteRtGetSignatureInputName(signature, 0, &input_name) !=
          kLiteRtStatusOk ||
      LiteRtGetSignatureOutputName(signature, 0, &output_name) !=
          kLiteRtStatusOk ||
      LiteRtGetSignatureInputTensorByIndex(signature, 0, &input) !=
          kLiteRtStatusOk ||
      LiteRtGetSignatureOutputTensorByIndex(signature, 0, &output) !=
          kLiteRtStatusOk) {
    return absl::InternalError("The embedder's signature cannot be read.");
  }
  EmbedderSignature result{
      .key = key, .input_name = input_name, .output_name = output_name};
  ABSL_ASSIGN_OR_RETURN(result.input_dims, DimsOf(input));
  ABSL_ASSIGN_OR_RETURN(result.output_dims, DimsOf(output));
  return result;
}

// Whether the table of the lookup of the embedder of `type` is in the newer
// notation of blocks, with a block shape, by the bytes of the embedder's
// model: false if they are not at hand, or do not say so.
bool TableHasABlockShape(ModelResources& resources,
                         proto::LlmMetadata::TfLiteModelType type) {
  const auto buffer = resources.GetTFLiteModelBuffer(type);
  if (!buffer.ok() || buffer->empty()) {
    return false;
  }
  const tflite::Model* model = tflite::GetModel(buffer->data());
  if (model == nullptr || model->subgraphs() == nullptr ||
      model->operator_codes() == nullptr) {
    return false;
  }
  // The subgraph of the first signature, which the lookup runs.
  const uint32_t subgraph_index =
      model->signature_defs() != nullptr && !model->signature_defs()->empty()
          ? model->signature_defs()->Get(0)->subgraph_index()
          : 0;
  if (subgraph_index >= model->subgraphs()->size()) {
    return false;
  }
  const tflite::SubGraph* subgraph = model->subgraphs()->Get(subgraph_index);
  if (subgraph->tensors() == nullptr || subgraph->operators() == nullptr) {
    return false;
  }
  for (const tflite::Operator* op : *subgraph->operators()) {
    if (op->opcode_index() >= model->operator_codes()->size()) {
      return false;
    }
    const tflite::OperatorCode* code =
        model->operator_codes()->Get(op->opcode_index());
    if (code->builtin_code() != tflite::BuiltinOperator_EMBEDDING_LOOKUP &&
        code->deprecated_builtin_code() !=
            tflite::BuiltinOperator_EMBEDDING_LOOKUP) {
      continue;
    }
    // The one lookup of an embedder that the program computes.
    if (op->inputs() == nullptr || op->inputs()->size() != 2) {
      return false;
    }
    const int32_t table = op->inputs()->Get(1);
    if (table < 0 ||
        static_cast<uint32_t>(table) >= subgraph->tensors()->size()) {
      return false;
    }
    const tflite::QuantizationParameters* quantization =
        subgraph->tensors()->Get(table)->quantization();
    const tflite::BlockwiseQuantization* blockwise =
        quantization == nullptr
            ? nullptr
            : quantization->details_as_BlockwiseQuantization();
    return blockwise != nullptr && blockwise->block_shape() != nullptr &&
           !blockwise->block_shape()->empty();
  }
  return false;
}

// A model with the signature `signature` and two operators. The first is the
// custom operator of the kernel below, from the INT32 input to the FLOAT32
// output (1 bound input and 1 bound output, so custom-op dispatch allocates no
// arena tensor buffer per run). The second reshapes the token input into an
// unused tensor: it is there because the interpreter asks before every operator
// whether its client cancels the run, so that it asks once after the kernel has
// run. That is how the kernel fails a run, as LiteRT drops the status that a
// kernel returns.
std::vector<uint8_t> BuildModel(const EmbedderSignature& signature) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<uint8_t> shape_bytes(signature.input_dims.size() *
                                   sizeof(int32_t));
  if (!shape_bytes.empty()) {
    std::memcpy(shape_bytes.data(), signature.input_dims.data(),
                shape_bytes.size());
  }
  const auto buffers = builder.CreateVector(
      {tflite::CreateBuffer(builder),
       tflite::CreateBuffer(builder, builder.CreateVector(shape_bytes))});
  const std::vector<int32_t> shape_dims = {
      static_cast<int32_t>(signature.input_dims.size())};
  const auto tensors = builder.CreateVector(
      {tflite::CreateTensor(builder, builder.CreateVector(signature.input_dims),
                            tflite::TensorType_INT32, /*buffer=*/0,
                            builder.CreateString(signature.input_name)),
       tflite::CreateTensor(builder,
                            builder.CreateVector(signature.output_dims),
                            tflite::TensorType_FLOAT32, /*buffer=*/0,
                            builder.CreateString(signature.output_name)),
       tflite::CreateTensor(builder, builder.CreateVector(signature.input_dims),
                            tflite::TensorType_INT32, /*buffer=*/0,
                            builder.CreateString("unused")),
       tflite::CreateTensor(builder, builder.CreateVector(shape_dims),
                            tflite::TensorType_INT32, /*buffer=*/1,
                            builder.CreateString("unused_shape"))});
  const auto operator_codes = builder.CreateVector(
      {tflite::CreateOperatorCode(
           builder, static_cast<int8_t>(tflite::BuiltinOperator_CUSTOM),
           builder.CreateString(kOperatorName), /*version=*/1,
           tflite::BuiltinOperator_CUSTOM),
       tflite::CreateOperatorCode(
           builder, static_cast<int8_t>(tflite::BuiltinOperator_RESHAPE),
           /*custom_code=*/0, /*version=*/1, tflite::BuiltinOperator_RESHAPE)});
  const auto operators = builder.CreateVector(
      {tflite::CreateOperator(builder, /*opcode_index=*/0,
                              builder.CreateVector(std::vector<int32_t>{0}),
                              builder.CreateVector(std::vector<int32_t>{1})),
       tflite::CreateOperator(
           builder, /*opcode_index=*/1,
           builder.CreateVector(std::vector<int32_t>{0, 3}),
           builder.CreateVector(std::vector<int32_t>{2}),
           tflite::BuiltinOptions_ReshapeOptions,
           tflite::CreateReshapeOptions(
               builder, builder.CreateVector(signature.input_dims))
               .Union())});
  const auto subgraphs = builder.CreateVector({tflite::CreateSubGraph(
      builder, tensors, builder.CreateVector(std::vector<int32_t>{0}),
      builder.CreateVector(std::vector<int32_t>{1}), operators,
      builder.CreateString("main"))});
  const auto signatures = builder.CreateVector({tflite::CreateSignatureDef(
      builder,
      builder.CreateVector({tflite::CreateTensorMap(
          builder, builder.CreateString(signature.input_name), 0)}),
      builder.CreateVector({tflite::CreateTensorMap(
          builder, builder.CreateString(signature.output_name), 1)}),
      builder.CreateString(signature.key), /*subgraph_index=*/0)});
  tflite::FinishModelBuffer(
      builder,
      tflite::CreateModel(builder, /*version=*/3, operator_codes, subgraphs,
                          builder.CreateString("embedder program"), buffers,
                          /*metadata_buffer=*/0, /*metadata=*/0, signatures));
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

// The kernel of the custom operator: the embedder program, and the stock
// lookup for the windows that the program leaves to it. If that fails as
// well, the run of the model is to fail: `TakeFailure()` is the function that
// tells the interpreter to cancel it.
class EmbedderKernel : public CustomOpKernel {
 public:
  EmbedderKernel(std::unique_ptr<EmbedderProgram> program,
                 EmbeddingLookupText* stock, std::vector<int32_t> output_dims,
                 int64_t fault)
      : program_(std::move(program)),
        stock_(stock),
        output_dims_(std::move(output_dims)),
        fault_(fault),
        stock_embedding_(program_->num_floats()) {}

  const EmbedderProgram& program() const { return *program_; }

  // Changes one bit of `embedding`, the embedding of a window that ends in
  // `last_token`, if that is the token of
  // `SetFastEmbeddingsFaultForTesting()`.
  void ApplyFaultForTesting(int32_t last_token,
                            absl::Span<float> embedding) const {
    if (fault_ != kNoFault && last_token == fault_) {
      uint32_t bits;
      std::memcpy(&bits, embedding.data(), sizeof(bits));
      bits ^= 1;
      std::memcpy(embedding.data(), &bits, sizeof(bits));
    }
  }

  // Whether the last run failed, once: for the interpreter, which asks before
  // each of the two operators of a run.
  static bool TakeFailure(void* kernel) {
    return std::exchange(static_cast<EmbedderKernel*>(kernel)->failed_, false);
  }

  // Makes the next run fail whatever its window, for the check that a run of
  // the model can be failed.
  void FailTheNextRun() { fail_the_next_run_ = true; }

  const std::string& OpName() const override { return name_; }
  int OpVersion() const override { return 1; }

  Expected<void> Init(const void* /*init_data*/,
                      size_t /*init_data_size*/) override {
    return {};
  }

  Expected<void> GetOutputLayouts(
      const std::vector<Layout>& input_layouts,
      std::vector<Layout>& output_layouts) override {
    if (input_layouts.size() != 1 || output_layouts.size() != 1) {
      return Unexpected(Status::kErrorInvalidArgument,
                        "The embedder operator has one input and one output.");
    }
    output_layouts[0] =
        Layout(Dimensions(output_dims_.begin(), output_dims_.end()));
    return {};
  }

  Expected<void> Run(const std::vector<TensorBuffer>& inputs,
                     std::vector<TensorBuffer>& outputs) override {
    // Until the end of a run that computes its embedding, the run has failed.
    failed_ = true;
    num_model_runs_for_testing.fetch_add(1, std::memory_order_relaxed);
    if (inputs.size() != 1 || outputs.size() != 1) {
      return Unexpected(Status::kErrorInvalidArgument,
                        "The embedder operator has one input and one output.");
    }
    if (std::exchange(fail_the_next_run_, false)) {
      return {};
    }
    LITERT_ASSIGN_OR_RETURN(auto input,
                            TensorBufferScopedLock::Create<int32_t>(
                                inputs[0], TensorBuffer::LockMode::kRead));
    LITERT_ASSIGN_OR_RETURN(auto output,
                            TensorBufferScopedLock::Create<float>(
                                outputs[0], TensorBuffer::LockMode::kWrite));
    const absl::Span<const int32_t> tokens(input.second,
                                           program_->num_tokens());
    const absl::Span<float> embedding(output.second, program_->num_floats());
    if (!program_->Run(tokens, embedding)) {
      // The interpreter fails for this window, or the program does not say
      // what it gives: the embedder's own graph decides.
      num_stock_windows_for_testing.fetch_add(1, std::memory_order_relaxed);
      const std::vector<int> window(tokens.begin(), tokens.end());
      if (const absl::Status status =
              stock_->LookupPrefill(window, stock_embedding_);
          !status.ok()) {
        return Unexpected(Status::kErrorRuntimeFailure,
                          std::string(status.message()));
      }
      std::copy(stock_embedding_.begin(), stock_embedding_.end(),
                embedding.begin());
    }
    ApplyFaultForTesting(tokens.back(), embedding);
    failed_ = false;
    return {};
  }

  Expected<void> Destroy() override { return {}; }

 private:
  const std::string name_ = kOperatorName;
  const std::unique_ptr<EmbedderProgram> program_;
  EmbeddingLookupText* const stock_;
  const std::vector<int32_t> output_dims_;
  const int64_t fault_;
  std::vector<float> stock_embedding_;
  bool failed_ = false;
  bool fail_the_next_run_ = false;
};

// What the lookup below needs alive for as long as its compiled model: a base
// class, so that it is destroyed after the model.
struct FastLookupParts {
  // A CPU-only environment for the synthetic model, free of the executor's
  // magic-number configs and accelerator plugins. Kept on the heap so
  // `EmbeddingLookupText::env_` stays valid across moves of `FastLookupParts`,
  // and declared first so it outlives the compiled model and buffers.
  std::unique_ptr<Environment> env;
  // The file sections that the program reads the table from, if any.
  std::unique_ptr<ExternalEmbedderWeights> weights;
  // The stock lookup of the embedder: the kernel refers to it.
  std::unique_ptr<EmbeddingLookupText> stock;
  // The model with the custom operator, which LiteRT reads in place.
  std::vector<uint8_t> model_bytes;
  std::unique_ptr<EmbedderKernel> kernel;
};

// A stock text lookup over the model of the custom operator. A prefill call
// of several tokens does not run that model for each of them, and a lookup of
// one embedding does not run it either: see the two `LookupPrefill()`.
class FastEmbeddingLookup : private FastLookupParts,
                            public EmbeddingLookupText {
 public:
  using EmbeddingLookupText::LookupPrefill;

  // `parts` without `env` or `stock`: this creates its own CPU-only
  // environment, and `AdoptStock()` hands the stock lookup over once this
  // lookup takes its place.
  static absl::StatusOr<std::unique_ptr<FastEmbeddingLookup>> Create(
      FastLookupParts parts, const std::string& key) {
    const std::vector<EnvironmentOptions::Option> env_options = {
        {EnvironmentOptions::Tag::kAutoRegisterAccelerators,
         static_cast<int64_t>(HwAccelerators::kCpu)},
    };
    LITERT_ASSIGN_OR_RETURN(
        Environment cpu_env,
        Environment::Create(EnvironmentOptions(env_options)));
    parts.env = std::make_unique<Environment>(std::move(cpu_env));
    Environment& env = *parts.env;
    LITERT_ASSIGN_OR_RETURN(Options options, Options::Create());
    // As the stock lookup compiles the embedder.
    options.SetHardwareAccelerators(HwAccelerators::kCpu);
    LITERT_RETURN_IF_ERROR(options.AddCustomOpKernel(*parts.kernel));
    LITERT_ASSIGN_OR_RETURN(
        CompiledModel compiled_model,
        CompiledModel::Create(env,
                              BufferRef<uint8_t>(parts.model_bytes.data(),
                                                 parts.model_bytes.size()),
                              options));
    // The kernel outlives the model: see `FastLookupParts`.
    compiled_model.SetCancellationFunction(parts.kernel.get(),
                                           &EmbedderKernel::TakeFailure);
    auto lookup = absl::WrapUnique(new FastEmbeddingLookup(
        std::move(parts), env, std::move(compiled_model), key));
    ABSL_RETURN_IF_ERROR(lookup->Initialize());
    return lookup;
  }

  void AdoptStock(std::unique_ptr<EmbeddingLookupText> stock_lookup) {
    stock = std::move(stock_lookup);
  }

  // The CPU-only environment of the lookup's model.
  Environment& environment() { return *env; }

  // The embeddings of the tokens of a prefill call, one row of
  // `prefill_output` each.
  //
  // The stock lookup runs its model once for each token. Here the stock
  // lookup gets the call for the last token alone: it checks the call as
  // before, computes that row with the model of the custom operator, and pads
  // the rows behind it. The program then computes the rows of the other
  // tokens directly, on several threads when the call is long. The rows are
  // those of the stock loop bit for bit, because the same program computes
  // them from the same windows.
  //
  // In every other case the stock loop computes the whole call, so that the
  // call gives what it gave before, an error included: when the rows do not
  // lie in the output as rows of floats, when the stock lookup fails the last
  // token, and when the program leaves a window to the embedder's own graph
  // (see `EmbedderKernel`).
  //
  // Not thread-safe, like the stock lookup.
  absl::Status LookupPrefill(absl::Span<const int> tokens,
                             TensorBuffer* prefill_output, size_t byte_offset,
                             absl::Span<const int> preceding_tokens) override {
    const size_t window = GetTokenWindowSize();
    const size_t row_bytes = GetFloatsPerToken() * sizeof(float);
    if (tokens.size() >= 2 && window > 0 &&
        HasRowsFor(tokens.size(), prefill_output, byte_offset)) {
      // The ids that the windows are cut from: what precedes the first
      // token, padded on the left as the stock lookup pads it, and then the
      // tokens.
      std::vector<int32_t> ids(window - 1 + tokens.size(), kWindowPadTokenId);
      const size_t num_preceding =
          std::min(preceding_tokens.size(), window - 1);
      std::copy(preceding_tokens.end() - num_preceding, preceding_tokens.end(),
                ids.begin() + (window - 1 - num_preceding));
      std::copy(tokens.begin(), tokens.end(), ids.begin() + (window - 1));
      const size_t num_rows = tokens.size() - 1;
      const std::vector<int> before_the_last(
          ids.begin() + num_rows, ids.begin() + num_rows + window - 1);
      if (EmbeddingLookupText::LookupPrefill(tokens.last(1), prefill_output,
                                             byte_offset + num_rows * row_bytes,
                                             before_the_last)
              .ok() &&
          ComputeRows(ids, num_rows, prefill_output, byte_offset)) {
        return absl::OkStatus();
      }
    }
    return EmbeddingLookupText::LookupPrefill(tokens, prefill_output,
                                              byte_offset, preceding_tokens);
  }

  // The embedding of the last of `tokens`, after the tokens before it: what a
  // decode step looks up.
  //
  // The stock lookup runs its model for it. Here the program computes the
  // window directly. The embedding is that of the model bit for bit, because
  // the one operator of the model computes it with the same program from the
  // same window.
  //
  // The model computes every other call, so that the call gives what it gave
  // before, an error included: a call that is not valid, a token below zero
  // of an embedder of single tokens, and a window that the program leaves to
  // the embedder's own graph.
  //
  // Not thread-safe, like the stock lookup.
  absl::Status LookupPrefill(
      absl::Span<const int> tokens,
      std::vector<float>& prefill_output_vector) override {
    const size_t window = GetTokenWindowSize();
    if (!tokens.empty() && window > 0 && (window > 1 || tokens.back() >= 0) &&
        prefill_output_vector.size() == GetFloatsPerToken()) {
      // The window as the stock lookup fills it: the last tokens, padded on
      // the left.
      const size_t num_tokens = std::min(tokens.size(), window);
      window_.assign(window, kWindowPadTokenId);
      std::copy(tokens.end() - num_tokens, tokens.end(),
                window_.end() - num_tokens);
      if (programs_.empty()) {
        programs_.push_back(kernel->program().Clone());
      }
      if (programs_[0]->Run(window_, absl::MakeSpan(prefill_output_vector))) {
        kernel->ApplyFaultForTesting(window_.back(),
                                     absl::MakeSpan(prefill_output_vector));
        return absl::OkStatus();
      }
    }
    return EmbeddingLookupText::LookupPrefill(tokens, prefill_output_vector);
  }

  // Creates the threads of the prefill calls and their programs. Without
  // this, the first long prefill call creates them, and the time to the first
  // token includes that.
  void StartThreads() {
    const size_t num_threads = MaxThreads();
    while (programs_.size() < num_threads) {
      programs_.push_back(kernel->program().Clone());
    }
    if (num_threads == 1) {
      return;
    }
    if (threads_ == nullptr) {
      threads_ = std::make_unique<ThreadPool>("nvidia_fast_embeddings",
                                              kMaxThreads - 1);
    }
    // The pool creates a thread for a task while none of its threads is
    // free. Each of these tasks waits until the last of them is scheduled, so
    // each gets a thread of its own.
    absl::Notification all_scheduled;
    absl::BlockingCounter done(static_cast<int>(num_threads) - 1);
    for (size_t thread = 1; thread < num_threads; ++thread) {
      // What this refers to outlives the call: it waits for every task.
      if (!threads_
               ->Schedule([&all_scheduled, &done] {
                 all_scheduled.WaitForNotification();
                 done.DecrementCount();
               })
               .ok()) {
        done.DecrementCount();
      }
    }
    all_scheduled.Notify();
    done.Wait();
  }

 private:
  // The id that the stock lookup pads a window with on the left.
  static constexpr int32_t kWindowPadTokenId = -1;
  // The rows that a thread computes at least, and the threads at most.
  static constexpr size_t kMinRowsPerThread = 32;
  static constexpr size_t kMaxThreads = 16;
  // The rows of a chunk: what a thread takes at a time.
  static constexpr size_t kRowsPerChunk = 8;

  // What the threads of one call of `ComputeRows()` share. It is on the heap,
  // because a thread of the pool may start after the call has returned.
  struct Call {
    explicit Call(size_t num_chunks)
        : num_chunks(num_chunks), chunks_left(static_cast<int>(num_chunks)) {}
    const size_t num_chunks;
    // The next chunk that no thread has taken.
    std::atomic<size_t> next{0};
    // Whether the program has computed every row so far.
    std::atomic<bool> computed{true};
    // Counts the chunks that are not done.
    absl::BlockingCounter chunks_left;
  };

  // The threads that a prefill call uses at most on this machine: the calling
  // one and those of `threads_`.
  static size_t MaxThreads() {
    return std::clamp<size_t>(std::thread::hardware_concurrency(), 1,
                              kMaxThreads);
  }

  FastEmbeddingLookup(FastLookupParts parts, Environment& cpu_env,
                      CompiledModel compiled_model, const std::string& key)
      : FastLookupParts(std::move(parts)),
        EmbeddingLookupText(cpu_env, std::move(compiled_model), key) {}

  // Whether the rows of `num_tokens` tokens from `byte_offset` lie in
  // `output` as rows of floats.
  bool HasRowsFor(size_t num_tokens, TensorBuffer* output, size_t byte_offset) {
    const size_t row_bytes = GetFloatsPerToken() * sizeof(float);
    if (output == nullptr || row_bytes == 0 || byte_offset % row_bytes != 0) {
      return false;
    }
    const auto type = output->TensorType();
    const auto size = output->PackedSize();
    return type.HasValue() && type->ElementType() == ElementType::Float32 &&
           size.HasValue() && byte_offset <= *size &&
           num_tokens <= (*size - byte_offset) / row_bytes;
  }

  // Computes the embeddings of the first `num_rows` windows of `ids`, each of
  // the lookup's window size and one id after the one before, into the rows
  // of `output` from `byte_offset`, which lie in it (`HasRowsFor()`). Returns
  // false, with those rows unspecified, if the program leaves one of the
  // windows to the embedder's own graph.
  bool ComputeRows(const std::vector<int32_t>& ids, size_t num_rows,
                   TensorBuffer* output, size_t byte_offset) {
    const size_t window = GetTokenWindowSize();
    const size_t num_floats = GetFloatsPerToken();
    auto lock_and_address =
        TensorBufferScopedLock::Create(*output, TensorBuffer::LockMode::kWrite);
    if (!lock_and_address.HasValue()) {
      return false;
    }
    float* const rows = reinterpret_cast<float*>(
        static_cast<uint8_t*>(lock_and_address->second) + byte_offset);

    const size_t num_threads =
        std::clamp<size_t>(num_rows / kMinRowsPerThread, 1, MaxThreads());
    // The program computes in its own memory: one for each thread.
    while (programs_.size() < num_threads) {
      programs_.push_back(kernel->program().Clone());
    }
    // The threads take the rows in chunks: each thread takes the next chunk
    // that no thread has taken, until none is left. So the call does not wait
    // for a thread of the pool that starts late, because the other threads
    // compute its rows.
    const auto call =
        std::make_shared<Call>((num_rows + kRowsPerChunk - 1) / kRowsPerChunk);
    // Reads `first_id`, `rows` and this lookup only for a chunk that it took,
    // and the call waits for every chunk. A thread that starts after the call
    // has returned finds no chunk, and reads `call` alone.
    const auto compute = [this, call, first_id = ids.data(), rows, window,
                          num_floats, num_rows](size_t thread) {
      for (size_t chunk = call->next.fetch_add(1, std::memory_order_relaxed);
           chunk < call->num_chunks;
           chunk = call->next.fetch_add(1, std::memory_order_relaxed)) {
        const size_t end = std::min(num_rows, (chunk + 1) * kRowsPerChunk);
        for (size_t row = chunk * kRowsPerChunk;
             row < end && call->computed.load(std::memory_order_relaxed);
             ++row) {
          const absl::Span<const int32_t> tokens(first_id + row, window);
          const absl::Span<float> embedding(rows + row * num_floats,
                                            num_floats);
          if (window == 1 && tokens[0] < 0) {
            // As the stock lookup: without a run of the model.
            std::copy(default_embedding_vector_.begin(),
                      default_embedding_vector_.end(), embedding.begin());
          } else if (programs_[thread]->Run(tokens, embedding)) {
            kernel->ApplyFaultForTesting(tokens.back(), embedding);
          } else {
            call->computed.store(false, std::memory_order_relaxed);
          }
        }
        call->chunks_left.DecrementCount();
      }
    };
    if (num_threads > 1 && threads_ == nullptr) {
      threads_ = std::make_unique<ThreadPool>("nvidia_fast_embeddings",
                                              kMaxThreads - 1);
    }
    for (size_t thread = 1; thread < num_threads; ++thread) {
      // Without the thread, the others take its chunks.
      threads_->Schedule([compute, thread] { compute(thread); }).IgnoreError();
    }
    compute(0);
    call->chunks_left.Wait();
    return call->computed.load(std::memory_order_relaxed);
  }

  // The programs of the threads of `ComputeRows()`, and those threads but
  // the calling one: created by `StartThreads()`, or when a call first needs
  // them. The first program also computes the lookups of one embedding.
  std::vector<std::unique_ptr<EmbedderProgram>> programs_;
  std::unique_ptr<ThreadPool> threads_;
  // The window of a lookup of one embedding. A member, so that a decode step
  // allocates nothing for it.
  std::vector<int32_t> window_;
};

// What the probe of an embedder did.
struct ProbeReport {
  bool ran = false;
  // The token ids of its sequence that are at and next to the constants of
  // the embedder's integer operators, and those that are pseudo-random.
  int num_edge_ids = 0;
  int num_random_ids = 0;
  // Whether it had windows with a negative id that is not padding.
  bool with_negative_ids = false;
  // The windows that it compared with the stock lookup's, and those that
  // both lookups failed for.
  int num_compared = 0;
  int num_failed_in_both = 0;
  // The tokens of the prefill calls that it compared with the stock
  // lookup's.
  int num_call_tokens = 0;
};

// What `report` says, for the line of an embedder.
std::string Describe(const ProbeReport& report) {
  if (!report.ran) {
    return "Its probe did not run.";
  }
  return absl::StrCat(
      "Its probe compared ", report.num_compared,
      " windows with the stock lookup bit for bit (", report.num_failed_in_both,
      " more fail in both): a sequence from its start of the ids 0 to 3, ",
      report.num_edge_ids,
      " ids at and next to the constants of the embedder's integer "
      "operators, the middle and the last row of its table and ",
      report.num_random_ids, " pseudo-random ids below its rows",
      report.with_negative_ids
          ? ", and two windows with a negative id that is not padding."
          : ".",
      " It compared a prefill call of ", report.num_call_tokens,
      " tokens of that sequence in the same way.");
}

// The token ids of the sequence that the probe looks up: where the integer
// operators are most likely to change what they give (at and next to their
// constants, such as the bounds and the ids that an embedder treats apart),
// the first ids, and ids over the rows of the table.
std::vector<int> ProbeTokens(const EmbedderProgram& program,
                             ProbeReport& report) {
  constexpr size_t kMaxEdgeIds = 192;
  constexpr int kNumRandomIds = 48;
  constexpr int64_t kMaxEdgeId = int64_t{1} << 30;
  std::vector<int> edges;
  for (const int32_t constant : program.integer_constants()) {
    for (int64_t id = int64_t{constant} - 1; id <= int64_t{constant} + 1;
         ++id) {
      if (id >= 0 && id <= kMaxEdgeId) {
        edges.push_back(static_cast<int>(id));
      }
    }
  }
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
  if (edges.size() > kMaxEdgeIds) {
    // Evenly over them, with the smallest and the largest.
    std::vector<int> some;
    some.reserve(kMaxEdgeIds);
    for (size_t i = 0; i < kMaxEdgeIds; ++i) {
      some.push_back(edges[i * (edges.size() - 1) / (kMaxEdgeIds - 1)]);
    }
    edges = std::move(some);
  }
  report.num_edge_ids = static_cast<int>(edges.size());
  report.num_random_ids = kNumRandomIds;

  const int32_t table_rows = program.table_rows();
  std::vector<int> tokens = {0, 1, 2, 3};
  tokens.insert(tokens.end(), edges.begin(), edges.end());
  tokens.push_back(table_rows / 2);
  tokens.push_back(table_rows - 1);
  uint32_t state = 2463534242u;
  for (int i = 0; i < kNumRandomIds; ++i) {
    state = state * 1664525u + 1013904223u;
    tokens.push_back(
        static_cast<int>((state >> 8) % static_cast<uint32_t>(table_rows)));
  }
  return tokens;
}

// Windows to compare two lookups with: those of the sequence `tokens` from
// its start, where the window is padded, and for a window of several tokens
// two with a negative id that is not padding.
std::vector<std::vector<int>> ProbeWindows(size_t window_size,
                                           const std::vector<int>& tokens,
                                           ProbeReport& report) {
  std::vector<std::vector<int>> windows;
  for (int i = 0; i < static_cast<int>(tokens.size()); ++i) {
    std::vector<int> window(window_size, -1);
    for (size_t j = 0; j < window_size; ++j) {
      const int position = i - static_cast<int>(window_size - 1 - j);
      if (position >= 0) {
        window[j] = tokens[position];
      }
    }
    windows.push_back(std::move(window));
  }
  if (window_size > 1) {
    std::vector<int> window(window_size, 3);
    window[0] = -2;
    windows.push_back(window);
    window.back() = -2;
    windows.push_back(std::move(window));
    report.with_negative_ids = true;
  }
  return windows;
}

// A buffer of host memory of `env` for the embeddings of a prefill call of
// `num_tokens` tokens of `lookup`: the type of the lookup's output, with the
// tokens as its second dimension. None if the output is not one that a
// prefill call fills.
std::optional<TensorBuffer> CallBuffer(Environment& env,
                                       EmbeddingLookupText& lookup,
                                       size_t num_tokens) {
  const std::optional<RankedTensorType> type = lookup.GetOutputBufferType();
  if (!type.has_value()) {
    return std::nullopt;
  }
  const auto dimensions = type->Layout().Dimensions();
  if (dimensions.size() < 3 || dimensions[0] != 1 || dimensions[1] != 1) {
    return std::nullopt;
  }
  std::vector<int32_t> call_dimensions(dimensions.begin(), dimensions.end());
  call_dimensions[1] = static_cast<int32_t>(num_tokens);
  auto buffer = TensorBuffer::CreateManaged(
      env, TensorBufferType::kHostMemory,
      RankedTensorType(
          ElementType::Float32,
          Layout(Dimensions(call_dimensions.begin(), call_dimensions.end()))),
      num_tokens * lookup.GetFloatsPerToken() * sizeof(float));
  if (!buffer.HasValue()) {
    return std::nullopt;
  }
  return std::move(*buffer);
}

// Compares the embeddings of a prefill call of `fast` for `tokens`, which it
// computes without its model (see `FastEmbeddingLookup::LookupPrefill()`),
// with those of `stock`, bit for bit. Sets `compared` if `stock` takes the
// call; a call that it fails must fail in `fast` too. The buffers of the two
// calls are host memory of `env`.
absl::Status ProbeCall(Environment& env, EmbeddingLookupText& fast,
                       EmbeddingLookupText& stock,
                       const std::vector<int>& tokens, bool& compared) {
  compared = false;
  if (tokens.empty()) {
    return absl::OkStatus();
  }
  std::optional<TensorBuffer> expected = CallBuffer(env, stock, tokens.size());
  std::optional<TensorBuffer> actual = CallBuffer(env, fast, tokens.size());
  if (!expected.has_value() || !actual.has_value()) {
    return absl::OkStatus();
  }
  const absl::Status stock_status = stock.LookupPrefill(
      tokens, &*expected, /*byte_offset=*/0, /*preceding_tokens=*/{});
  const absl::Status fast_status = fast.LookupPrefill(
      tokens, &*actual, /*byte_offset=*/0, /*preceding_tokens=*/{});
  if (!stock_status.ok()) {
    return fast_status.ok()
               ? absl::FailedPreconditionError(
                     "the probe found embeddings for a prefill call that the "
                     "embedder fails")
               : absl::OkStatus();
  }
  ABSL_RETURN_IF_ERROR(fast_status);
  const size_t num_bytes =
      tokens.size() * stock.GetFloatsPerToken() * sizeof(float);
  auto expected_bytes =
      TensorBufferScopedLock::Create(*expected, TensorBuffer::LockMode::kRead);
  auto actual_bytes =
      TensorBufferScopedLock::Create(*actual, TensorBuffer::LockMode::kRead);
  if (!expected_bytes.HasValue() || !actual_bytes.HasValue()) {
    return absl::InternalError("the probe cannot read a prefill call");
  }
  if (std::memcmp(expected_bytes->second, actual_bytes->second, num_bytes) !=
      0) {
    return absl::FailedPreconditionError(
        "the probe found other embeddings for a prefill call");
  }
  compared = true;
  return absl::OkStatus();
}

// Compares the embeddings of `fast`, the lookup of `kernel`, with those of
// `stock`, bit for bit, and checks that `fast` fails where `stock` does.
// `env` is the environment of `fast`, for the buffers of the probe.
absl::Status Probe(Environment& env, EmbeddingLookupText& fast,
                   EmbedderKernel& kernel, EmbeddingLookupText& stock,
                   ProbeReport& report) {
  report.ran = true;
  if (fast.GetTokenWindowSize() != stock.GetTokenWindowSize() ||
      fast.GetFloatsPerToken() != stock.GetFloatsPerToken()) {
    return absl::FailedPreconditionError(
        "the lookups differ in their window or in the size of an embedding");
  }
  const size_t num_bytes = stock.GetFloatsPerToken() * sizeof(float);
  if (std::memcmp(fast.GetDefaultEmbeddingVector().data(),
                  stock.GetDefaultEmbeddingVector().data(), num_bytes) != 0) {
    return absl::FailedPreconditionError(
        "the probe found another embedding for the token 0");
  }
  std::vector<float> expected(stock.GetFloatsPerToken());
  std::vector<float> actual(fast.GetFloatsPerToken());
  const std::vector<int> tokens = ProbeTokens(kernel.program(), report);
  const std::vector<std::vector<int>> windows =
      ProbeWindows(stock.GetTokenWindowSize(), tokens, report);
  // The tokens of the sequence whose windows the embedder takes.
  std::vector<int> taken;
  for (size_t i = 0; i < windows.size(); ++i) {
    const std::vector<int>& window = windows[i];
    if (!stock.LookupPrefill(window, expected).ok()) {
      // Not a window that the embedder takes.
      if (fast.LookupPrefill(window, actual).ok()) {
        return absl::FailedPreconditionError(
            absl::StrCat("the probe found an embedding for window ", i,
                         ", which the embedder fails for"));
      }
      ++report.num_failed_in_both;
      continue;
    }
    // Both ways of `fast` to the embedding of a window: through its model,
    // which the stock loop of a prefill call takes, and as a decode step looks
    // it up, which is without the model where the program computes the
    // window.
    for (const bool through_model : {true, false}) {
      ABSL_RETURN_IF_ERROR(
          through_model
              ? fast.EmbeddingLookupText::LookupPrefill(window, actual)
              : fast.LookupPrefill(window, actual));
      if (std::memcmp(expected.data(), actual.data(), num_bytes) != 0) {
        return absl::FailedPreconditionError(
            absl::StrCat("the probe found another embedding for window ", i,
                         through_model ? "" : " without the model"));
      }
    }
    ++report.num_compared;
    if (i < tokens.size()) {
      taken.push_back(tokens[i]);
    }
  }
  if (report.num_compared == 0) {
    return absl::FailedPreconditionError(
        "the probe has no window that the embedder takes");
  }
  // The kernel must be able to fail a run of its model, and the model must
  // run again after that.
  const std::vector<int> window(stock.GetTokenWindowSize(), 0);
  ABSL_RETURN_IF_ERROR(stock.LookupPrefill(window, expected));
  kernel.FailTheNextRun();
  if (fast.EmbeddingLookupText::LookupPrefill(window, actual).ok()) {
    return absl::FailedPreconditionError(
        "the probe found that a run of its model cannot be failed");
  }
  ABSL_RETURN_IF_ERROR(fast.EmbeddingLookupText::LookupPrefill(window, actual));
  if (std::memcmp(expected.data(), actual.data(), num_bytes) != 0) {
    return absl::FailedPreconditionError(
        "the probe found another embedding after a run that failed");
  }
  // A prefill call of the whole sequence. If the embedder fails it, a call of
  // the tokens whose windows it takes, which is a call that an embedder of
  // single tokens takes.
  for (const std::vector<int>& call : {std::cref(tokens), std::cref(taken)}) {
    bool compared = false;
    ABSL_RETURN_IF_ERROR(ProbeCall(env, fast, stock, call, compared));
    if (compared) {
      report.num_call_tokens = static_cast<int>(call.size());
      break;
    }
  }
  return absl::OkStatus();
}

// Collapses line breaks in `text` to single spaces so a fallback reason stays
// on one log line.
std::string OneLine(absl::string_view text) {
  std::string line;
  line.reserve(text.size());
  bool pending_space = false;
  for (const char c : text) {
    if (c == '\n' || c == '\r') {
      if (!line.empty()) {
        pending_space = true;
      }
      continue;
    }
    if (pending_space) {
      if (c == ' ' || c == '\t') {
        continue;
      }
      if (line.back() != ' ') {
        line.push_back(' ');
      }
      pending_space = false;
    }
    line.push_back(c);
  }
  return line;
}

// Puts a lookup of the embedder program in the place of the text lookup of
// `manager`, the lookup of the embedder of `type`.
absl::Status Replace(ModelResources& resources,
                     proto::LlmMetadata::TfLiteModelType type,
                     EmbeddingLookupManager& manager, ProbeReport& report) {
  std::unique_ptr<EmbeddingLookupText>& stock =
      ManagerInternals::text_lookup(manager);
  if (stock == nullptr) {
    return absl::FailedPreconditionError("it has no lookup of tokens");
  }
  ABSL_ASSIGN_OR_RETURN(const litert::Model* embedder,
                        resources.GetTFLiteModel(type));
  FastLookupParts parts;
  parts.weights = ExternalEmbedderWeights::Create(resources, type);
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<EmbedderProgram> program,
      EmbedderProgram::Create(
          *embedder, [weights = parts.weights.get()](LiteRtTensor tensor) {
            return weights == nullptr ? absl::Span<const uint8_t>()
                                      : weights->BytesOf(tensor);
          }));
  if (program->num_tokens() != stock->GetTokenWindowSize() ||
      program->num_floats() != stock->GetFloatsPerToken()) {
    return absl::FailedPreconditionError(
        "its program differs from its lookup in the window or in the size of "
        "an embedding");
  }
  // The program computes a table whose blocks split a byte as the interpreter
  // does in the newer notation of blocks alone (see embedder_program.h).
  if (program->blocks_split_bytes() && !TableHasABlockShape(resources, type)) {
    return absl::FailedPreconditionError(
        "its table has blocks that split a byte, and is not known to be in "
        "the notation of blocks in which the interpreter reads them as the "
        "program does");
  }
  ABSL_ASSIGN_OR_RETURN(const EmbedderSignature signature,
                        SignatureOf(*embedder));
  parts.model_bytes = BuildModel(signature);
  parts.kernel = std::make_unique<EmbedderKernel>(
      std::move(program), stock.get(), signature.output_dims,
      fault_for_testing.load(std::memory_order_relaxed));
  EmbedderKernel& kernel = *parts.kernel;
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<FastEmbeddingLookup> fast,
      FastEmbeddingLookup::Create(std::move(parts), signature.key));
  ABSL_RETURN_IF_ERROR(
      Probe(fast->environment(), *fast, kernel, *stock, report));
  fast->StartThreads();
  fast->AdoptStock(std::move(stock));
  stock = std::move(fast);
  return absl::OkStatus();
}

// Replaces the lookup of one embedder, if the model has it, and logs one
// line that says which lookup computes it from now on: INFO when the program is
// active, a single-line WARNING on fallback.
bool ReplaceIfPresent(ModelResources& resources,
                      proto::LlmMetadata::TfLiteModelType type,
                      EmbeddingLookupManager* manager,
                      absl::string_view embedder_name) {
  if (manager == nullptr || !resources.HasTFLiteModel(type)) {
    return false;
  }
  ProbeReport report;
  const absl::Status status = Replace(resources, type, *manager, report);
  if (!status.ok()) {
    ABSL_LOG(WARNING) << "NVIDIA fast embeddings: the " << embedder_name
                      << " embedder keeps the stock lookup: "
                      << OneLine(status.message()) << ". " << Describe(report);
    return false;
  }
  ABSL_LOG(INFO) << "NVIDIA fast embeddings: the " << embedder_name
                 << " embedder is computed by the embedder program. "
                 << Describe(report)
                 << " The errors of one cancelled run before this line are "
                    "from its check that the program can fail a run.";
  return true;
}

// NOLINTEND(misc-include-cleaner)

}  // namespace

FastEmbeddings ApplyFastEmbeddings(LlmLiteRtCompiledModelExecutorBase& executor,
                                   ModelResources& resources) {
  FastEmbeddings result;
  result.text =
      ReplaceIfPresent(resources, proto::LlmMetadata::TF_LITE_EMBEDDER,
                       ExecutorInternals::embedding_lookup(executor), "text");
  result.per_layer = ReplaceIfPresent(
      resources, proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER,
      ExecutorInternals::per_layer_embedding_lookup(executor), "per-layer");
  return result;
}

void SetFastEmbeddingsFaultForTesting(std::optional<int32_t> last_token) {
  fault_for_testing.store(
      last_token.has_value() ? int64_t{*last_token} : kNoFault,
      std::memory_order_relaxed);
}

int FastEmbeddingsStockWindowsForTesting() {
  return num_stock_windows_for_testing.load(std::memory_order_relaxed);
}

int FastEmbeddingsModelRunsForTesting() {
  return num_model_runs_for_testing.load(std::memory_order_relaxed);
}

}  // namespace litert::lm::nvidia
