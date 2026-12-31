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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_EMBEDDER_PROGRAM_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_EMBEDDER_PROGRAM_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert

// What an embedder model computes, without the interpreter.
//
// The embedders of the models on NVIDIA's backend are graphs of small integer
// operators that turn a window of token ids into row ids, one lookup of those
// rows in a quantized table, and a reshape. The interpreter spends its time
// on the bookkeeping of the integer operators, not on their arithmetic. The
// classes here read such a graph once and then compute what it computes, the
// same integers and the same floats bit for bit, in a flat loop.
//
// They accept one structure and refuse anything else, so that a caller keeps
// the interpreter for what they do not know.
namespace litert::lm::nvidia {

// The integer operators of a subgraph, up to one of its tensors.
//
// Operators: ADD, SUB, MUL, DIV, FLOOR_MOD, MAXIMUM, SIGN, EQUAL, NOT_EQUAL,
// LESS, LOGICAL_AND, SELECT, SELECT_V2, RESHAPE, SLICE, CONCATENATION and SUM,
// over INT32 and BOOL tensors of static shapes, without fused activations.
// The arithmetic is the interpreter's: sums, differences and products wrap,
// DIV truncates, FLOOR_MOD takes the sign of the divisor.
class EmbedderIntegerProgram {
 public:
  // Reads the operators of `subgraph` that `output` depends on, in their
  // order. `output` is an INT32 or BOOL tensor of the subgraph; the inputs of
  // the subgraph are INT32 or BOOL.
  //
  // Fails with Unimplemented for an operator, an element type or a form that
  // the program does not compute, and with InvalidArgument for a graph that
  // contradicts itself (e.g. shapes that an operator cannot have). A graph
  // may say anything about itself: nothing of it is used before it is
  // checked, and a graph of more than 2^24 values, or that needs more than
  // 2^24 indices of values to compute, is one that the program does not
  // compute.
  static absl::StatusOr<EmbedderIntegerProgram> Create(LiteRtSubgraph subgraph,
                                                       LiteRtTensor output);

  // The elements of the inputs of the subgraph, one after the other.
  size_t num_inputs() const { return num_inputs_; }

  // The number of instructions in the flat integer program.
  size_t num_instructions() const { return instructions_.size(); }

  // The elements of the output.
  size_t num_outputs() const { return num_outputs_; }

  // The integers that the operators compare and compute with: the elements
  // of their INT32 constants of at most 64 elements, each once, in increasing
  // order. Inputs next to them are where the output is most likely to change.
  const std::vector<int32_t>& constants() const { return constants_; }

  // Computes the output for `inputs`, the elements of the subgraph's inputs
  // one input after the other (a BOOL as 0 or 1). `output` gets the elements
  // of the output (a BOOL as 0 or 1).
  //
  // Returns false, with `output` unspecified, where the interpreter fails or
  // is undefined: a division by zero, or the smallest integer divided by -1.
  // Not thread-safe: the program computes in its own memory.
  bool Run(absl::Span<const int32_t> inputs, absl::Span<int32_t> output);

 private:
  enum class Kind : uint8_t {
    kAdd,
    kSub,
    kMul,
    kDiv,
    kFloorMod,
    kMaximum,
    kSign,
    kEqual,
    kNotEqual,
    kLess,
    kLogicalAnd,
    kSelect,
    kGather,
    kSum,
  };

  // Where an operand of an instruction is in `values_` for each element of
  // the instruction's output: at `base + i * step`, or at `indices_[table +
  // i]` if `table` is not negative.
  struct Operand {
    uint32_t base = 0;
    uint32_t step = 0;
    int32_t table = -1;
  };

  struct Instruction {
    Kind kind;
    // The output: `count` elements of `values_` from `out`.
    uint32_t out = 0;
    uint32_t count = 0;
    Operand a;
    Operand b;
    Operand c;
    // For kSum: the elements of its input, each added to the element of
    // `values_` that `indices_[b.table + i]` names.
    uint32_t num_summed = 0;
  };

  friend class EmbedderIntegerProgramBuilder;

  EmbedderIntegerProgram() = default;

  template <typename Body>
  static auto WithOperand(const int32_t* values, const uint32_t* indices,
                          const Operand& operand, Body body);
  template <typename Fn>
  static void RunBinary(const int32_t* values, const uint32_t* indices,
                        int32_t* out, uint32_t count, const Operand& a,
                        const Operand& b, Fn fn);
  template <typename Fn>
  static bool RunCheckedBinary(const int32_t* values, const uint32_t* indices,
                               int32_t* out, uint32_t count, const Operand& a,
                               const Operand& b, Fn fn);

  size_t num_inputs_ = 0;
  size_t num_outputs_ = 0;
  // Where the output is in `values_`.
  uint32_t output_ = 0;
  // The values of all tensors: the inputs first, then constants and the
  // outputs of the instructions.
  std::vector<int32_t> values_;
  std::vector<uint32_t> indices_;
  std::vector<Instruction> instructions_;
  std::vector<int32_t> constants_;
};

// An embedder: integer operators from the token ids to row ids, the lookup
// of those rows in a table, and after it reshapes of the result and at most
// one multiplication of it by a FLOAT32 constant, without a fused activation.
// The table has INT4 or INT2 values with a FLOAT16 scale per block of
// columns, or INT8 values with one FLOAT32 scale for each row.
//
// The kernels of the interpreter do not agree on every product of two
// floats. One of them flushes a subnormal product to zero, and another one
// does not. One returns an infinity where another one returns the largest
// float. So the program computes a product only where it is a normal float,
// or zero because the float of the table is zero. That holds for a factor
// that is a normal float, and for every float of the row. A row with another
// product is one that `Run()` does not compute.
//
// A float of an INT8 table is such a product too: a value times the FLOAT32
// scale of its row, which a thread that flushes subnormal numbers to zero
// computes otherwise than a thread that does not. So the program reads a row
// of an INT8 table only if every float of it is zero or a normal float: if
// its scale is zero, or above FLT_MIN and at most FLT_MAX / 128 in size.
// `Run()` does not compute another row.
//
// The interpreter reads a table whose blocks split a byte (an odd number of
// INT4 values, or a number of INT2 values that is not a multiple of four) in
// two ways: one for a table in the newer notation of blocks, with a block
// shape, and another, which takes the values of a block from the start of a
// byte, for a table in the older notation, with a block size alone. LiteRT
// does not say which notation a table has. The program computes such a table
// as the interpreter computes it in the newer notation; `blocks_split_bytes()`
// tells a caller that it must know the notation, or compare.
class EmbedderProgram {
 public:
  // Gives the bytes of a constant tensor that the model keeps out of memory
  // (in a section of its file), or an empty span if they cannot be had.
  using ExternalWeights =
      std::function<absl::Span<const uint8_t>(LiteRtTensor tensor)>;

  // Reads the first signature of `embedder`, which must outlive the program:
  // the program reads the table from the model's memory, or from what
  // `external_weights` gives, which must then stay valid as long.
  //
  // Fails with Unimplemented if the embedder is not of the structure above,
  // and says what it met instead.
  static absl::StatusOr<std::unique_ptr<EmbedderProgram>> Create(
      const litert::Model& embedder,
      const ExternalWeights& external_weights = nullptr);

  // A program that computes the same from the same table, in memory of its
  // own: for another thread.
  std::unique_ptr<EmbedderProgram> Clone() const {
    return std::make_unique<EmbedderProgram>(*this);
  }

  // The token ids that the embedder takes.
  size_t num_tokens() const { return ids_.num_inputs(); }

  // The floats that it gives.
  size_t num_floats() const { return ids_.num_outputs() * columns_; }

  // The rows that it looks up for one input, and the rows of the table.
  size_t num_rows() const { return ids_.num_outputs(); }
  int32_t table_rows() const { return table_rows_; }

  // The integers that the operators before the lookup compare and compute
  // with: see `EmbedderIntegerProgram::constants()`.
  const std::vector<int32_t>& integer_constants() const {
    return ids_.constants();
  }

  // Computes the output of the embedder for `tokens` into `output`.
  //
  // Returns false, with `output` unspecified, where the interpreter fails or
  // is undefined: see `EmbedderIntegerProgram::Run()`, a row id outside of
  // the table, and a product that the kernels of the interpreter do not agree
  // on (see above). Not thread-safe.
  bool Run(absl::Span<const int32_t> tokens, absl::Span<float> output);

  // The row ids alone, for tests.
  bool RunRowIds(absl::Span<const int32_t> tokens, absl::Span<int32_t> row_ids);

  // Whether a block of the table is not a whole number of bytes: see above.
  bool blocks_split_bytes() const { return (block_ * bits_) % 8 != 0; }

  // The number of integer instructions before the table lookup.
  size_t num_integer_instructions() const { return ids_.num_instructions(); }

 private:
  explicit EmbedderProgram(EmbedderIntegerProgram ids) : ids_(std::move(ids)) {}

  // Row `row` of the table as floats, into `output`.
  void ReadRow(int32_t row, float* output) const;

  EmbedderIntegerProgram ids_;
  std::vector<int32_t> row_ids_;

  // The table: `table_rows_` rows of `columns_` values of `bits_` bits, packed
  // low bits first. A table of 4 or 2 bits has for each row one FLOAT16 scale
  // per `block_` columns, in `scales_`. A table of 8 bits has one FLOAT32
  // scale for each row, in `row_scales_`, and its `block_` is a whole row.
  int32_t table_rows_ = 0;
  size_t columns_ = 0;
  size_t block_ = 0;
  int bits_ = 0;
  const uint8_t* table_ = nullptr;
  const uint8_t* scales_ = nullptr;
  const float* row_scales_ = nullptr;

  // What the embedder multiplies the floats of its rows by, if it does: a
  // normal float.
  std::optional<float> factor_;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_EMBEDDER_PROGRAM_H_
