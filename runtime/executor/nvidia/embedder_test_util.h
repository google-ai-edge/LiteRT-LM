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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_EMBEDDER_TEST_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_EMBEDDER_TEST_UTIL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
// `third_party/tensorflow/lite/schema/schema_generated.h` is used directly for
// OSS/Copybara compatibility.
#include "tflite/schema/schema_generated.h"  // from @litert  // NOLINT(misc-include-cleaner)

// For the tests of the embedder program and of what uses it: models built as
// the converter writes the embedders, operator by operator, with the static
// shapes that it records.
namespace litert::lm::nvidia {

// NOLINTBEGIN(misc-include-cleaner)

// A model of one subgraph and one signature. Its methods add a tensor or an
// operator and return the index of the tensor, or of the operator's output.
class EmbedderGraph {
 public:
  using Shape = std::vector<int32_t>;

  EmbedderGraph() {
    buffers_.push_back(tflite::CreateBuffer(builder_));  // 0: no data
  }

  // An input of the model.
  int Input(Shape shape, tflite::TensorType type = tflite::TensorType_INT32) {
    const int input = Tensor(std::move(shape), type, {});
    inputs_.push_back(input);
    return input;
  }

  // Constants.
  int Int32s(Shape shape, const std::vector<int32_t>& values) {
    return Tensor(std::move(shape), tflite::TensorType_INT32, BytesOf(values));
  }
  int Int64s(Shape shape, const std::vector<int64_t>& values) {
    return Tensor(std::move(shape), tflite::TensorType_INT64, BytesOf(values));
  }
  int Bools(Shape shape, const std::vector<uint8_t>& values) {
    return Tensor(std::move(shape), tflite::TensorType_BOOL, values);
  }
  int Floats(Shape shape, const std::vector<float>& values) {
    return Tensor(std::move(shape), tflite::TensorType_FLOAT32,
                  BytesOf(values));
  }
  // INT4 values, packed, without scales.
  int Int4s(Shape shape, const std::vector<uint8_t>& values) {
    return Tensor(std::move(shape), tflite::TensorType_INT4, values);
  }

  // ADD, SUB, MUL or DIV, with the output of `shape`.
  int Arithmetic(tflite::BuiltinOperator code, int a, int b, Shape shape,
                 tflite::ActivationFunctionType activation =
                     tflite::ActivationFunctionType_NONE,
                 tflite::TensorType type = tflite::TensorType_INT32) {
    tflite::BuiltinOptions options_type = tflite::BuiltinOptions_NONE;
    flatbuffers::Offset<void> options;
    switch (code) {
      case tflite::BuiltinOperator_ADD:
        options_type = tflite::BuiltinOptions_AddOptions;
        options = tflite::CreateAddOptions(builder_, activation).Union();
        break;
      case tflite::BuiltinOperator_SUB:
        options_type = tflite::BuiltinOptions_SubOptions;
        options = tflite::CreateSubOptions(builder_, activation).Union();
        break;
      case tflite::BuiltinOperator_MUL:
        options_type = tflite::BuiltinOptions_MulOptions;
        options = tflite::CreateMulOptions(builder_, activation).Union();
        break;
      default:
        options_type = tflite::BuiltinOptions_DivOptions;
        options = tflite::CreateDivOptions(builder_, activation).Union();
        break;
    }
    return Op(code, {a, b}, std::move(shape), type, options_type, options);
  }

  // An operator without options: FLOOR_MOD, MAXIMUM, SIGN, EQUAL, NOT_EQUAL,
  // LESS, LOGICAL_AND, or one that the program does not know.
  int Plain(tflite::BuiltinOperator code, std::vector<int> inputs, Shape shape,
            tflite::TensorType type = tflite::TensorType_INT32) {
    return Op(code, std::move(inputs), std::move(shape), type);
  }

  // SELECT or, with `broadcasts`, SELECT_V2.
  int Select(bool broadcasts, int condition, int x, int y, Shape shape,
             tflite::TensorType type = tflite::TensorType_INT32) {
    if (broadcasts) {
      return Op(tflite::BuiltinOperator_SELECT_V2, {condition, x, y},
                std::move(shape), type, tflite::BuiltinOptions_SelectV2Options,
                tflite::CreateSelectV2Options(builder_).Union());
    }
    return Op(tflite::BuiltinOperator_SELECT, {condition, x, y},
              std::move(shape), type, tflite::BuiltinOptions_SelectOptions,
              tflite::CreateSelectOptions(builder_).Union());
  }

  int Reshape(int input, Shape shape,
              tflite::TensorType type = tflite::TensorType_INT32) {
    const int new_shape = Int32s({static_cast<int32_t>(shape.size())}, shape);
    const auto options =
        tflite::CreateReshapeOptions(builder_, builder_.CreateVector(shape));
    return Op(tflite::BuiltinOperator_RESHAPE, {input, new_shape},
              std::move(shape), type, tflite::BuiltinOptions_ReshapeOptions,
              options.Union());
  }

  // `begin` and `size` are constants of the model.
  int Slice(int input, int begin, int size, Shape shape,
            tflite::TensorType type = tflite::TensorType_INT32) {
    return Op(tflite::BuiltinOperator_SLICE, {input, begin, size},
              std::move(shape), type, tflite::BuiltinOptions_SliceOptions,
              tflite::CreateSliceOptions(builder_).Union());
  }

  int Concatenation(std::vector<int> inputs, int32_t axis, Shape shape,
                    tflite::TensorType type = tflite::TensorType_INT32,
                    tflite::ActivationFunctionType activation =
                        tflite::ActivationFunctionType_NONE) {
    return Op(
        tflite::BuiltinOperator_CONCATENATION, std::move(inputs),
        std::move(shape), type, tflite::BuiltinOptions_ConcatenationOptions,
        tflite::CreateConcatenationOptions(builder_, axis, activation).Union());
  }

  // `axes` is a constant of the model.
  int Sum(int input, int axes, bool keep_dims, Shape shape) {
    return Op(tflite::BuiltinOperator_SUM, {input, axes}, std::move(shape),
              tflite::TensorType_INT32, tflite::BuiltinOptions_ReducerOptions,
              tflite::CreateReducerOptions(builder_, keep_dims).Union());
  }

  // A table of `rows` rows of `columns` values of 4 or 2 `bits`, with one
  // FLOAT16 scale for each row and each `block` columns: `values` holds the
  // packed values, low bits first, and `scales` the bits of the scales. The
  // blocks are written as the shape [1, block] or, with `block_size_only`, as
  // the block size alone, which is the older form.
  // With `with_zero_points` the table also has zero points, all of them 0.
  // With `external` the model does not hold the values and the scales: they
  // are in `ExternalBytes()`, as in a section of the model's file.
  int Table(int32_t rows, int32_t columns, int bits, int32_t block,
            const std::vector<uint8_t>& values,
            const std::vector<uint16_t>& scales, bool block_size_only = false,
            bool with_zero_points = false, bool external = false) {
    const int scales_tensor =
        external ? ExternalTensor({rows, columns / block},
                                  tflite::TensorType_FLOAT16, BytesOf(scales))
                 : Tensor({rows, columns / block}, tflite::TensorType_FLOAT16,
                          BytesOf(scales));
    const int zero_points =
        with_zero_points
            ? Tensor({rows, columns / block}, tflite::TensorType_INT8,
                     std::vector<uint8_t>(
                         static_cast<size_t>(rows) * (columns / block), 0))
            : -1;
    const auto blockwise =
        block_size_only
            ? tflite::CreateBlockwiseQuantization(builder_, scales_tensor,
                                                  zero_points, block)
            : tflite::CreateBlockwiseQuantization(
                  builder_, scales_tensor, zero_points,
                  /*block_size=*/0, builder_.CreateVector(Shape{1, block}));
    const auto quantization = tflite::CreateQuantizationParameters(
        builder_, 0, 0, 0, 0, tflite::QuantizationDetails_BlockwiseQuantization,
        blockwise.Union(), 0);
    const tflite::TensorType type =
        bits == 4 ? tflite::TensorType_INT4 : tflite::TensorType_INT2;
    return external
               ? ExternalTensor({rows, columns}, type, values, quantization)
               : Tensor({rows, columns}, type, values, quantization);
  }

  // A table of `rows` rows and `columns` columns of INT8 values, `values`,
  // with the quantization of `quantized_dimension`: one FLOAT32 scale for each
  // row, `scales`, if that is 0. Its zero points are `zero_points`, or all 0
  // without them. With `external` the model does not hold the values: they
  // are in `ExternalBytes()`, as in a section of the model's file.
  int RowScaledTable(int32_t rows, int32_t columns,
                     const std::vector<int8_t>& values,
                     const std::vector<float>& scales,
                     std::vector<int64_t> zero_points = {},
                     bool external = false, int32_t quantized_dimension = 0) {
    if (zero_points.empty()) {
      zero_points.assign(scales.size(), 0);
    }
    const auto quantization = tflite::CreateQuantizationParameters(
        builder_, /*min=*/0, /*max=*/0, builder_.CreateVector(scales),
        builder_.CreateVector(zero_points), tflite::QuantizationDetails_NONE,
        /*details=*/0, quantized_dimension);
    return external ? ExternalTensor({rows, columns}, tflite::TensorType_INT8,
                                     BytesOf(values), quantization)
                    : Tensor({rows, columns}, tflite::TensorType_INT8,
                             BytesOf(values), quantization);
  }

  // The bytes of the constants that the model keeps out of its own bytes, one
  // after the other: the section of the model's file for its weights.
  const std::vector<uint8_t>& ExternalBytes() const { return external_bytes_; }

  // The name of the group of those constants: that of a model's own weights.
  static constexpr char kExternalGroup[] = "tflite_weights";

  // The lookup of the rows `ids` of `table`: FLOAT32 of `shape`.
  int Lookup(int ids, int table, Shape shape) {
    return Op(tflite::BuiltinOperator_EMBEDDING_LOOKUP, {ids, table},
              std::move(shape), tflite::TensorType_FLOAT32);
  }

  // The bytes of the model with the output `output`.
  std::vector<uint8_t> Finish(int output) {
    const auto subgraph = tflite::CreateSubGraph(
        builder_, builder_.CreateVector(tensors_),
        builder_.CreateVector(inputs_),
        builder_.CreateVector(std::vector<int32_t>{output}),
        builder_.CreateVector(ops_), builder_.CreateString("main"));
    std::vector<flatbuffers::Offset<tflite::TensorMap>> input_maps;
    for (const int input : inputs_) {
      input_maps.push_back(tflite::CreateTensorMap(
          builder_, builder_.CreateString(NameOf(input)), input));
    }
    const auto output_map = tflite::CreateTensorMap(
        builder_, builder_.CreateString(NameOf(output)), output);
    const auto signature = tflite::CreateSignatureDef(
        builder_, builder_.CreateVector(input_maps),
        builder_.CreateVector({output_map}), builder_.CreateString("embedder"),
        /*subgraph_index=*/0);
    const auto model = tflite::CreateModel(
        builder_, /*version=*/3, builder_.CreateVector(opcodes_),
        builder_.CreateVector({subgraph}), builder_.CreateString("test"),
        builder_.CreateVector(buffers_), /*metadata_buffer=*/0, /*metadata=*/0,
        builder_.CreateVector({signature}),
        external_buffers_.empty()
            ? 0
            : builder_.CreateVector({tflite::CreateExternalBufferGroup(
                  builder_, builder_.CreateString(kExternalGroup))}),
        external_buffers_.empty() ? 0
                                  : builder_.CreateVector(external_buffers_));
    tflite::FinishModelBuffer(builder_, model);
    return std::vector<uint8_t>(
        builder_.GetBufferPointer(),
        builder_.GetBufferPointer() + builder_.GetSize());
  }

  static std::string NameOf(int tensor) { return "t" + std::to_string(tensor); }

 private:
  template <typename T>
  static std::vector<uint8_t> BytesOf(const std::vector<T>& values) {
    std::vector<uint8_t> bytes(values.size() * sizeof(T));
    if (!bytes.empty()) {
      std::memcpy(bytes.data(), values.data(), bytes.size());
    }
    return bytes;
  }

  int Tensor(
      Shape shape, tflite::TensorType type, const std::vector<uint8_t>& bytes,
      flatbuffers::Offset<tflite::QuantizationParameters> quantization = 0) {
    uint32_t buffer = 0;
    if (!bytes.empty()) {
      buffer = static_cast<uint32_t>(buffers_.size());
      buffers_.push_back(
          tflite::CreateBuffer(builder_, builder_.CreateVector(bytes)));
    }
    const int index = static_cast<int>(tensors_.size());
    tensors_.push_back(tflite::CreateTensor(
        builder_, builder_.CreateVector(shape), type, buffer,
        builder_.CreateString(NameOf(index)), quantization));
    return index;
  }

  // A constant whose bytes are appended to `external_bytes_`, at a multiple
  // of 64 bytes, which is how LiteRT wants the memory of a tensor aligned.
  int ExternalTensor(
      Shape shape, tflite::TensorType type, const std::vector<uint8_t>& bytes,
      flatbuffers::Offset<tflite::QuantizationParameters> quantization = 0) {
    external_bytes_.resize((external_bytes_.size() + 63) / 64 * 64);
    const uint32_t id = static_cast<uint32_t>(external_buffers_.size()) + 1;
    external_buffers_.push_back(tflite::CreateExternalBuffer(
        builder_, id, /*group=*/0, /*offset=*/external_bytes_.size(),
        /*length=*/bytes.size()));
    external_bytes_.insert(external_bytes_.end(), bytes.begin(), bytes.end());
    const int index = static_cast<int>(tensors_.size());
    tensors_.push_back(tflite::CreateTensor(
        builder_, builder_.CreateVector(shape), type, /*buffer=*/0,
        builder_.CreateString(NameOf(index)), quantization,
        /*is_variable=*/false, /*sparsity=*/0, /*shape_signature=*/0,
        /*has_rank=*/false, /*variant_tensors=*/0, id));
    return index;
  }

  int Op(tflite::BuiltinOperator code, std::vector<int> inputs, Shape shape,
         tflite::TensorType type,
         tflite::BuiltinOptions options_type = tflite::BuiltinOptions_NONE,
         flatbuffers::Offset<void> options = 0) {
    const int output = Tensor(std::move(shape), type, {});
    const uint32_t opcode = static_cast<uint32_t>(opcodes_.size());
    // Operators beyond the first 127 have a placeholder for their old code.
    opcodes_.push_back(tflite::CreateOperatorCode(
        builder_,
        static_cast<int8_t>(std::min<int>(
            code, tflite::BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES)),
        /*custom_code=*/0, /*version=*/1, code));
    ops_.push_back(tflite::CreateOperator(
        builder_, opcode, builder_.CreateVector(inputs),
        builder_.CreateVector(std::vector<int32_t>{output}), options_type,
        options));
    return output;
  }

  flatbuffers::FlatBufferBuilder builder_;
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers_;
  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors_;
  std::vector<flatbuffers::Offset<tflite::Operator>> ops_;
  std::vector<flatbuffers::Offset<tflite::OperatorCode>> opcodes_;
  std::vector<int32_t> inputs_;
  std::vector<flatbuffers::Offset<tflite::ExternalBuffer>> external_buffers_;
  std::vector<uint8_t> external_bytes_;
};

// A table for the tiny embedders below: values and scales that differ from
// row to row and from block to block, with every value of the element type
// and scales of either sign.
struct TinyTable {
  int32_t rows = 64;
  int32_t columns = 8;
  int32_t block = 4;
  int bits = 4;
  // Scales of 1 to 4 only, for embeddings that are small integers.
  bool small_integers = false;
  // The blocks as a block size alone, the older notation.
  bool older_notation = false;

  std::vector<uint8_t> Values() const {
    std::vector<uint8_t> values(static_cast<size_t>(rows) * columns * bits / 8);
    uint32_t state = 12345;
    for (uint8_t& value : values) {
      state = state * 1664525u + 1013904223u;
      value = static_cast<uint8_t>(state >> 24);
    }
    return values;
  }

  // The bits of the scales: finite FLOAT16 values of many magnitudes.
  std::vector<uint16_t> Scales() const {
    std::vector<uint16_t> scales(static_cast<size_t>(rows) * (columns / block));
    uint32_t state = 54321;
    for (uint16_t& scale : scales) {
      state = state * 1664525u + 1013904223u;
      scale = static_cast<uint16_t>(state >> 16);
      if (small_integers) {
        // 1, 2, 3 and 4 as FLOAT16.
        constexpr uint16_t kIntegers[] = {0x3c00, 0x4000, 0x4200, 0x4400};
        scale = kIntegers[scale & 3];
      } else if ((scale & 0x7c00) == 0x7c00) {
        scale &= 0xbfff;  // Not an infinity or a NaN.
      }
    }
    return scales;
  }

  int AddTo(EmbedderGraph& graph, bool block_size_only = false) const {
    return graph.Table(rows, columns, bits, block, Values(), Scales(),
                       block_size_only || older_notation);
  }
};

// What the tiny windowed embedder below is built with.
struct TinyWindowedEmbedder {
  TinyTable table;
  // The rows that it looks up for a window.
  int32_t layers = 2;
  // Gives the row ids, INT32 [layers], in place of the rows.
  bool output_row_ids = false;
  // Adds an operator that the embedder program does not know.
  bool with_unknown_operator = false;
  // If positive, the ids from this bound count as the ids from 0 again.
  int32_t remap_bound = 0;
  // If not negative, an id that moves the rows of every window that has it.
  int32_t special_id = -1;
};

// A tiny embedder of the structure of the per-layer embedders: from a window
// of three token ids, [1, 3], with integer operators of every kind that
// those have, `layers` row ids; their rows of a table; and a reshape, to
// FLOAT32 [1, 1, layers, columns]. Negative ids (padding is -1) count as 0,
// and padding changes the rows. Two options make it treat some ids apart, as
// embedders do: a bound from which ids are remapped, and a special id.
inline std::vector<uint8_t> BuildTinyWindowedEmbedder(
    const TinyWindowedEmbedder& embedder = {}) {
  constexpr auto kBool = tflite::TensorType_BOOL;
  EmbedderGraph graph;
  const int32_t rows = embedder.table.rows;
  const int tokens = graph.Input({1, 3});
  const int zero = graph.Int32s({}, {0});
  const int one = graph.Int32s({}, {1});
  const int negative =
      graph.Plain(tflite::BuiltinOperator_LESS, {tokens, zero}, {1, 3}, kBool);
  const int padding =
      graph.Plain(tflite::BuiltinOperator_EQUAL,
                  {tokens, graph.Int32s({}, {-1})}, {1, 3}, kBool);
  // The tokens without the negative ids, and how many of them are padding.
  int clean = graph.Reshape(
      graph.Select(/*broadcasts=*/true, negative, zero, tokens, {1, 3}), {3});
  if (embedder.remap_bound > 0) {
    const int bound = graph.Int32s({}, {embedder.remap_bound});
    clean = graph.Select(
        /*broadcasts=*/false,
        graph.Plain(tflite::BuiltinOperator_LESS, {clean, bound}, {3}, kBool),
        clean, graph.Arithmetic(tflite::BuiltinOperator_SUB, clean, bound, {3}),
        {3});
  }
  // How many tokens of the window are the special id.
  int num_special = -1;
  if (embedder.special_id >= 0) {
    num_special = graph.Sum(
        graph.Select(
            /*broadcasts=*/true,
            graph.Plain(tflite::BuiltinOperator_EQUAL,
                        {tokens, graph.Int32s({}, {embedder.special_id})},
                        {1, 3}, kBool),
            one, zero, {1, 3}),
        graph.Int32s({2}, {0, 1}), /*keep_dims=*/false, {});
  }
  const int num_padding =
      graph.Sum(graph.Select(/*broadcasts=*/true, padding, one, zero, {1, 3}),
                graph.Int32s({2}, {0, 1}), /*keep_dims=*/false, {});
  // The first and the last token of the window on their own.
  const int first =
      graph.Reshape(graph.Slice(tokens, graph.Int32s({2}, {0, 0}),
                                graph.Int32s({2}, {1, 1}), {1, 1}),
                    {1});
  const int last =
      graph.Reshape(graph.Slice(tokens, graph.Int64s({2}, {0, 2}),
                                graph.Int64s({2}, {1, -1}), {1, 1}),
                    {1});
  const int ends_differ =
      graph.Plain(tflite::BuiltinOperator_NOT_EQUAL, {first, last}, {1}, kBool);

  std::vector<int> ids;
  for (int32_t layer = 0; layer < embedder.layers; ++layer) {
    // A rolling hash of the window: h = (c * m + a) mod rows for each token,
    // and from it a value that depends on its quotient, sign and remainder.
    const int hash = graph.Plain(
        tflite::BuiltinOperator_FLOOR_MOD,
        {graph.Arithmetic(
             tflite::BuiltinOperator_ADD,
             graph.Arithmetic(tflite::BuiltinOperator_MUL, clean,
                              graph.Int32s({3}, {31 + 2 * layer, 17 - layer,
                                                 -7 - 3 * layer}),
                              {3}),
             graph.Int32s({3}, {5 + layer, -3, 11 * layer}), {3}),
         graph.Int32s({}, {rows})},
        {3});
    const int quotient = graph.Arithmetic(tflite::BuiltinOperator_DIV, hash,
                                          graph.Int32s({}, {7}), {3});
    const int sign =
        graph.Plain(tflite::BuiltinOperator_SIGN,
                    {graph.Arithmetic(tflite::BuiltinOperator_SUB, hash,
                                      graph.Int32s({}, {rows / 2}), {3})},
                    {3});
    const int both = graph.Plain(tflite::BuiltinOperator_LOGICAL_AND,
                                 {graph.Plain(tflite::BuiltinOperator_NOT_EQUAL,
                                              {hash, zero}, {3}, kBool),
                                  graph.Plain(tflite::BuiltinOperator_NOT_EQUAL,
                                              {quotient, one}, {3}, kBool)},
                                 {3}, kBool);
    const int value = graph.Select(
        /*broadcasts=*/false, both,
        graph.Arithmetic(tflite::BuiltinOperator_SUB, hash, sign, {3}),
        quotient, {3});
    // One row id of the window: the sum of its values, moved by the padding
    // and by whether its ends differ.
    int sum =
        graph.Sum(value, graph.Int32s({1}, {-1}), /*keep_dims=*/true, {1});
    sum = graph.Arithmetic(
        tflite::BuiltinOperator_ADD, sum,
        graph.Arithmetic(tflite::BuiltinOperator_MUL, num_padding,
                         graph.Int32s({}, {13 + layer}), {}),
        {1});
    if (num_special >= 0) {
      sum = graph.Arithmetic(
          tflite::BuiltinOperator_ADD, sum,
          graph.Arithmetic(tflite::BuiltinOperator_MUL, num_special,
                           graph.Int32s({}, {29 + layer}), {}),
          {1});
    }
    sum = graph.Select(
        /*broadcasts=*/false, ends_differ, sum,
        graph.Arithmetic(tflite::BuiltinOperator_ADD, sum, one, {1}), {1});
    if (embedder.with_unknown_operator) {
      sum = graph.Plain(tflite::BuiltinOperator_ABS, {sum}, {1});
    }
    ids.push_back(graph.Plain(tflite::BuiltinOperator_FLOOR_MOD,
                              {sum, graph.Int32s({}, {rows})}, {1}));
  }
  const int row_ids =
      graph.Reshape(graph.Concatenation(ids, /*axis=*/0, {embedder.layers}),
                    {embedder.layers});
  if (embedder.output_row_ids) {
    return graph.Finish(row_ids);
  }
  const int32_t columns = embedder.table.columns;
  return graph.Finish(graph.Reshape(
      graph.Lookup(row_ids, embedder.table.AddTo(graph),
                   {embedder.layers, columns}),
      {1, 1, embedder.layers, columns}, tflite::TensorType_FLOAT32));
}

// A tiny embedder of the structure of the text embedders: one token id,
// [1, 1], negative ids as 0, its row of `table`, and a reshape to FLOAT32
// [1, 1, columns].
inline std::vector<uint8_t> BuildTinyTextEmbedder(const TinyTable& table = {}) {
  EmbedderGraph graph;
  const int tokens = graph.Input({1, 1});
  const int row_id =
      graph.Reshape(graph.Plain(tflite::BuiltinOperator_MAXIMUM,
                                {tokens, graph.Int32s({1, 1}, {0})}, {1, 1}),
                    {1});
  return graph.Finish(graph.Reshape(
      graph.Lookup(row_id, table.AddTo(graph), {1, table.columns}),
      {1, 1, table.columns}, tflite::TensorType_FLOAT32));
}

// A tiny embedder of the structure of the text embedders, as above, over a
// table of INT8 values with one FLOAT32 scale for each row: values of the
// whole range of INT8, and scales of either sign from 1 / 65536 to 1.
inline std::vector<uint8_t> BuildTinyRowScaledTextEmbedder(
    int32_t rows = 64, int32_t columns = 8) {
  std::vector<int8_t> values(static_cast<size_t>(rows) * columns);
  std::vector<float> scales(rows);
  uint32_t state = 2468;
  for (int8_t& value : values) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<int8_t>(static_cast<uint8_t>(state >> 24));
  }
  for (int32_t row = 0; row < rows; ++row) {
    state = state * 1664525u + 1013904223u;
    scales[row] = static_cast<float>((state >> 16) + 1) / 65536.0f *
                  (row % 2 == 1 ? -1.0f : 1.0f);
  }
  EmbedderGraph graph;
  const int tokens = graph.Input({1, 1});
  const int row_id =
      graph.Reshape(graph.Plain(tflite::BuiltinOperator_MAXIMUM,
                                {tokens, graph.Int32s({1, 1}, {0})}, {1, 1}),
                    {1});
  const int table = graph.RowScaledTable(rows, columns, values, scales);
  return graph.Finish(graph.Reshape(graph.Lookup(row_id, table, {1, columns}),
                                    {1, 1, columns},
                                    tflite::TensorType_FLOAT32));
}

// NOLINTEND(misc-include-cleaner)

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_EMBEDDER_TEST_UTIL_H_
