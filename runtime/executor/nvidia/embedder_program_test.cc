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

#include "runtime/executor/nvidia/embedder_program.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/c/litert_model.h"  // from @litert
#include "litert/c/litert_model_types.h"  // from @litert
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_text.h"
#include "runtime/executor/nvidia/embedder_test_util.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert  // NOLINT(misc-include-cleaner)
#include "tflite/types/half.h"  // from @litert

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace litert::lm::nvidia {
namespace {

using ::testing::status::StatusIs;
using Shape = EmbedderGraph::Shape;
using Inputs = std::vector<std::vector<int32_t>>;

constexpr int32_t kLowest = std::numeric_limits<int32_t>::min();
constexpr int32_t kHighest = std::numeric_limits<int32_t>::max();
constexpr auto kBool = tflite::TensorType_BOOL;

// A model as LiteRT loads it and runs it on the CPU, the way the stock
// lookup compiles an embedder: the interpreter that a program is to agree
// with.
class Interpreter {
 public:
  explicit Interpreter(std::vector<uint8_t> bytes) : bytes_(std::move(bytes)) {
    auto env = Environment::Create({});
    auto model = Model::CreateFromBuffer(
        BufferRef<uint8_t>(bytes_.data(), bytes_.size()));
    if (!env.HasValue() || !model.HasValue()) {
      ADD_FAILURE() << "The model cannot be loaded.";
      return;
    }
    env_.emplace(std::move(*env));
    model_.emplace(std::move(*model));
    LiteRtParamIndex num_outputs = 0;
    if (LiteRtGetModelSubgraph(model_->Get(), 0, &subgraph_) !=
            kLiteRtStatusOk ||
        LiteRtGetNumSubgraphOutputs(subgraph_, &num_outputs) !=
            kLiteRtStatusOk ||
        num_outputs != 1 ||
        LiteRtGetSubgraphOutput(subgraph_, 0, &output_) != kLiteRtStatusOk) {
      ADD_FAILURE() << "The model has no subgraph with one output.";
    }
  }

  const Model& model() const { return *model_; }
  LiteRtSubgraph subgraph() const { return subgraph_; }
  LiteRtTensor output() const { return output_; }

  // The bytes of the output of a run with `inputs`, INT32 or BOOL as 0 or 1
  // for each input of the model, or nullopt if the run fails.
  std::optional<std::vector<uint8_t>> Run(const Inputs& inputs) {
    if (!Compile() || inputs.size() != input_buffers_.size()) {
      ADD_FAILURE() << "The model cannot be run.";
      return std::nullopt;
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
      auto type = input_buffers_[i].TensorType();
      auto lock_and_address = TensorBufferScopedLock::Create(
          input_buffers_[i], TensorBuffer::LockMode::kWrite);
      if (!type.HasValue() || !lock_and_address.HasValue()) {
        ADD_FAILURE() << "An input cannot be written.";
        return std::nullopt;
      }
      if (type->ElementType() == ElementType::Bool) {
        auto* bools = static_cast<uint8_t*>(lock_and_address->second);
        for (size_t j = 0; j < inputs[i].size(); ++j) {
          bools[j] = inputs[i][j] != 0 ? 1 : 0;
        }
      } else {
        std::memcpy(lock_and_address->second, inputs[i].data(),
                    inputs[i].size() * sizeof(int32_t));
      }
    }
    if (!compiled_->Run("embedder", input_buffers_, output_buffers_)
             .HasValue()) {
      return std::nullopt;
    }
    auto size = output_buffers_[0].PackedSize();
    auto lock_and_address = TensorBufferScopedLock::Create(
        output_buffers_[0], TensorBuffer::LockMode::kRead);
    if (!size.HasValue() || !lock_and_address.HasValue()) {
      ADD_FAILURE() << "The output cannot be read.";
      return std::nullopt;
    }
    const auto* bytes = static_cast<const uint8_t*>(lock_and_address->second);
    return std::vector<uint8_t>(bytes, bytes + *size);
  }

  // The output of a run as integers, a BOOL as 0 or 1.
  std::optional<std::vector<int32_t>> RunIntegers(const Inputs& inputs) {
    const std::optional<std::vector<uint8_t>> bytes = Run(inputs);
    if (!bytes.has_value()) {
      return std::nullopt;
    }
    auto type = output_buffers_[0].TensorType();
    if (type.HasValue() && type->ElementType() == ElementType::Bool) {
      return std::vector<int32_t>(bytes->begin(), bytes->end());
    }
    std::vector<int32_t> integers(bytes->size() / sizeof(int32_t));
    std::memcpy(integers.data(), bytes->data(),
                integers.size() * sizeof(int32_t));
    return integers;
  }

 private:
  bool Compile() {
    if (compiled_.has_value()) {
      return true;
    }
    auto options = Options::Create();
    if (!model_.has_value() || !options.HasValue()) {
      return false;
    }
    options->SetHardwareAccelerators(HwAccelerators::kCpu);
    auto compiled = CompiledModel::Create(
        *env_, BufferRef<uint8_t>(bytes_.data(), bytes_.size()), *options);
    if (!compiled.HasValue()) {
      return false;
    }
    compiled_.emplace(std::move(*compiled));
    auto inputs = compiled_->CreateInputBuffers("embedder");
    auto outputs = compiled_->CreateOutputBuffers("embedder");
    if (!inputs.HasValue() || !outputs.HasValue() || outputs->size() != 1) {
      compiled_.reset();
      return false;
    }
    input_buffers_ = std::move(*inputs);
    output_buffers_ = std::move(*outputs);
    return true;
  }

  const std::vector<uint8_t> bytes_;
  std::optional<Environment> env_;
  std::optional<Model> model_;
  LiteRtSubgraph subgraph_ = nullptr;
  LiteRtTensor output_ = nullptr;
  std::optional<CompiledModel> compiled_;
  std::vector<TensorBuffer> input_buffers_;
  std::vector<TensorBuffer> output_buffers_;
};

// The inputs of a run as the program takes them: one after the other.
std::vector<int32_t> Flat(const Inputs& inputs) {
  std::vector<int32_t> flat;
  for (const std::vector<int32_t>& input : inputs) {
    flat.insert(flat.end(), input.begin(), input.end());
  }
  return flat;
}

// Expects the integer program of the model `bytes` to give what the
// interpreter gives for each of `cases`.
void ExpectTheInterpretersOutput(std::vector<uint8_t> bytes,
                                 const std::vector<Inputs>& cases) {
  Interpreter interpreter(std::move(bytes));
  ASSERT_NE(interpreter.output(), nullptr);
  absl::StatusOr<EmbedderIntegerProgram> program =
      EmbedderIntegerProgram::Create(interpreter.subgraph(),
                                     interpreter.output());
  ASSERT_OK(program);
  for (size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(absl::StrCat("Case ", i));
    const std::vector<int32_t> inputs = Flat(cases[i]);
    ASSERT_EQ(inputs.size(), program->num_inputs());
    std::vector<int32_t> output(program->num_outputs(), 12345);
    ASSERT_TRUE(program->Run(inputs, absl::MakeSpan(output)));
    const std::optional<std::vector<int32_t>> expected =
        interpreter.RunIntegers(cases[i]);
    ASSERT_TRUE(expected.has_value());
    EXPECT_EQ(output, *expected);
  }
}

// The status of the integer program of the model `bytes`.
absl::Status ProgramStatus(std::vector<uint8_t> bytes) {
  Interpreter interpreter(std::move(bytes));
  if (interpreter.output() == nullptr) {
    return absl::InternalError("No model.");
  }
  return EmbedderIntegerProgram::Create(interpreter.subgraph(),
                                        interpreter.output())
      .status();
}

// Integers at and around what makes the operators' arithmetic differ: zero,
// the signs, the powers of two, the square root of the range and its ends.
std::vector<int32_t> EdgeValues() {
  return {0,
          1,
          -1,
          2,
          -2,
          3,
          -3,
          5,
          -5,
          7,
          -7,
          8,
          -8,
          31,
          -32,
          127,
          -128,
          255,
          256,
          32767,
          -32768,
          46340,
          46341,
          -46341,
          65535,
          65536,
          -65536,
          0x40000000,
          -0x40000000,
          0x55555555,
          static_cast<int32_t>(0xaaaaaaaa),
          kHighest,
          kHighest - 1,
          kLowest,
          kLowest + 1};
}

std::vector<int32_t> RandomValues(size_t count, uint32_t seed,
                                  int32_t lowest = kLowest,
                                  int32_t highest = kHighest) {
  std::mt19937 generator(seed);
  std::uniform_int_distribution<int32_t> distribution(lowest, highest);
  std::vector<int32_t> values(count);
  for (int32_t& value : values) {
    value = distribution(generator);
  }
  return values;
}

// Every pair of the edge values, and random pairs, without those that
// `skip` names: {a values, b values}.
Inputs Pairs(bool (*skip)(int32_t, int32_t) = nullptr) {
  const std::vector<int32_t> edges = EdgeValues();
  const std::vector<int32_t> random_a = RandomValues(400, 1);
  const std::vector<int32_t> random_b = RandomValues(400, 2);
  Inputs pairs(2);
  const auto add = [&](int32_t a, int32_t b) {
    if (skip == nullptr || !skip(a, b)) {
      pairs[0].push_back(a);
      pairs[1].push_back(b);
    }
  };
  for (const int32_t a : edges) {
    for (const int32_t b : edges) {
      add(a, b);
    }
  }
  for (size_t i = 0; i < random_a.size(); ++i) {
    add(random_a[i], random_b[i]);
    // Small divisors and factors too.
    add(random_a[i], random_b[i] % 100);
  }
  return pairs;
}

// Where the interpreter's division fails or is undefined.
bool IsUndefinedDivision(int32_t a, int32_t b) {
  return b == 0 || (a == kLowest && b == -1);
}

int32_t NumElements(const Shape& shape) {
  int32_t size = 1;
  for (const int32_t dim : shape) {
    size *= dim;
  }
  return size;
}

// The shape that `a` and `b` broadcast to.
Shape Broadcast(const Shape& a, const Shape& b) {
  Shape shape(std::max(a.size(), b.size()), 1);
  for (size_t i = 0; i < shape.size(); ++i) {
    const int32_t dim_a = i < a.size() ? a[a.size() - 1 - i] : 1;
    const int32_t dim_b = i < b.size() ? b[b.size() - 1 - i] : 1;
    shape[shape.size() - 1 - i] = std::max(dim_a, dim_b);
  }
  return shape;
}

// A binary operator of the program.
struct BinaryOperator {
  std::string name;
  tflite::BuiltinOperator code;
  bool is_arithmetic = false;  // ADD, SUB, MUL, DIV: they have options.
  bool divides = false;
  bool bool_operands = false;
  bool bool_output = false;
};

std::vector<BinaryOperator> BinaryOperators() {
  return {
      {"ADD", tflite::BuiltinOperator_ADD, /*is_arithmetic=*/true},
      {"SUB", tflite::BuiltinOperator_SUB, /*is_arithmetic=*/true},
      {"MUL", tflite::BuiltinOperator_MUL, /*is_arithmetic=*/true},
      {"DIV", tflite::BuiltinOperator_DIV, /*is_arithmetic=*/true,
       /*divides=*/true},
      {"FLOOR_MOD", tflite::BuiltinOperator_FLOOR_MOD, false, /*divides=*/true},
      {"MAXIMUM", tflite::BuiltinOperator_MAXIMUM},
      {"EQUAL", tflite::BuiltinOperator_EQUAL, false, false, false,
       /*bool_output=*/true},
      {"NOT_EQUAL", tflite::BuiltinOperator_NOT_EQUAL, false, false, false,
       /*bool_output=*/true},
      {"LESS", tflite::BuiltinOperator_LESS, false, false, false,
       /*bool_output=*/true},
      {"EQUAL of BOOL", tflite::BuiltinOperator_EQUAL, false, false,
       /*bool_operands=*/true, /*bool_output=*/true},
      {"NOT_EQUAL of BOOL", tflite::BuiltinOperator_NOT_EQUAL, false, false,
       /*bool_operands=*/true, /*bool_output=*/true},
      {"LOGICAL_AND", tflite::BuiltinOperator_LOGICAL_AND, false, false,
       /*bool_operands=*/true, /*bool_output=*/true},
  };
}

// Adds `op` over the tensors `a` and `b` to `graph`, with the output `shape`.
int AddBinary(EmbedderGraph& graph, const BinaryOperator& op, int a, int b,
              const Shape& shape) {
  const tflite::TensorType type =
      op.bool_output ? kBool : tflite::TensorType_INT32;
  if (op.is_arithmetic) {
    return graph.Arithmetic(op.code, a, b, shape,
                            tflite::ActivationFunctionType_NONE, type);
  }
  return graph.Plain(op.code, {a, b}, shape, type);
}

// Values for the operands of `op`: BOOLs, or integers without a zero for a
// divisor.
std::vector<int32_t> OperandValues(const BinaryOperator& op, size_t count,
                                   uint32_t seed, bool is_divisor = false) {
  if (op.bool_operands) {
    return RandomValues(count, seed, 0, 1);
  }
  std::vector<int32_t> values = RandomValues(count, seed, -50, 50);
  if (op.divides && is_divisor) {
    for (int32_t& value : values) {
      value = value == 0 ? 7 : value;
    }
  }
  return values;
}

class BinaryOperatorTest : public ::testing::TestWithParam<size_t> {
 protected:
  BinaryOperator op() const { return BinaryOperators()[GetParam()]; }
};

TEST_P(BinaryOperatorTest, ComputesWhatTheInterpreterDoes) {
  const BinaryOperator op = this->op();
  Inputs values;
  if (op.bool_operands) {
    values = {{0, 0, 1, 1}, {0, 1, 0, 1}};
  } else {
    values = Pairs(op.divides ? &IsUndefinedDivision : nullptr);
  }
  const Shape shape = {static_cast<int32_t>(values[0].size())};
  const tflite::TensorType type =
      op.bool_operands ? kBool : tflite::TensorType_INT32;
  EmbedderGraph graph;
  const int a = graph.Input(shape, type);
  const int b = graph.Input(shape, type);
  ExpectTheInterpretersOutput(graph.Finish(AddBinary(graph, op, a, b, shape)),
                              {values});
}

TEST_P(BinaryOperatorTest, BroadcastsAsTheInterpreterDoes) {
  const BinaryOperator op = this->op();
  // An operand as it is, one element for all, an operand repeated along some
  // dimensions, both repeated, and one of a lower rank.
  const std::vector<std::pair<Shape, Shape>> shapes = {
      {{2, 3}, {2, 3}}, {{2, 3}, {3}},       {{3}, {2, 3}},
      {{2, 1}, {1, 3}}, {{1}, {2, 3}},       {{2, 3}, {}},
      {{}, {2, 3}},     {{4, 1, 3}, {2, 1}}, {{2, 1, 1}, {1, 3, 4}},
      {{}, {}},         {{1, 1}, {1}},       {{2, 2, 2, 2}, {2, 1, 2}},
  };
  const tflite::TensorType type =
      op.bool_operands ? kBool : tflite::TensorType_INT32;
  uint32_t seed = 10;
  for (const auto& [shape_a, shape_b] : shapes) {
    SCOPED_TRACE(absl::StrCat("Ranks ", shape_a.size(), " and ", shape_b.size(),
                              ", ", NumElements(shape_a), " and ",
                              NumElements(shape_b), " elements"));
    const Shape shape = Broadcast(shape_a, shape_b);
    EmbedderGraph graph;
    const int a = graph.Input(shape_a, type);
    const int b = graph.Input(shape_b, type);
    std::vector<Inputs> cases;
    for (int i = 0; i < 3; ++i) {
      cases.push_back({OperandValues(op, NumElements(shape_a), ++seed),
                       OperandValues(op, NumElements(shape_b), ++seed,
                                     /*is_divisor=*/true)});
    }
    ExpectTheInterpretersOutput(graph.Finish(AddBinary(graph, op, a, b, shape)),
                                cases);
  }
}

TEST_P(BinaryOperatorTest, TakesConstants) {
  const BinaryOperator op = this->op();
  const tflite::TensorType type =
      op.bool_operands ? kBool : tflite::TensorType_INT32;
  const Shape shape = {2, 3};
  const std::vector<int32_t> constant_values =
      OperandValues(op, 3, 77, /*is_divisor=*/true);
  for (const bool constant_first : {false, true}) {
    SCOPED_TRACE(constant_first ? "The first operand" : "The second operand");
    EmbedderGraph graph;
    const int input = graph.Input(shape, type);
    const int constant =
        op.bool_operands
            ? graph.Bools({3}, std::vector<uint8_t>(constant_values.begin(),
                                                    constant_values.end()))
            : graph.Int32s({3}, constant_values);
    const int output = constant_first
                           ? AddBinary(graph, op, constant, input, shape)
                           : AddBinary(graph, op, input, constant, shape);
    ExpectTheInterpretersOutput(
        graph.Finish(output),
        {{OperandValues(op, 6, 78, /*is_divisor=*/constant_first)},
         {OperandValues(op, 6, 79, /*is_divisor=*/constant_first)}});
  }
}

INSTANTIATE_TEST_SUITE_P(All, BinaryOperatorTest,
                         ::testing::Range(size_t{0}, BinaryOperators().size()),
                         [](const ::testing::TestParamInfo<size_t>& info) {
                           std::string name =
                               BinaryOperators()[info.param].name;
                           std::replace(name.begin(), name.end(), ' ', '_');
                           return name;
                         });

TEST(EmbedderIntegerProgramTest, LeavesADivisionByZeroToTheInterpreter) {
  for (const tflite::BuiltinOperator code :
       {tflite::BuiltinOperator_DIV, tflite::BuiltinOperator_FLOOR_MOD}) {
    SCOPED_TRACE(tflite::EnumNameBuiltinOperator(code));
    EmbedderGraph graph;
    const int a = graph.Input({3});
    const int b = graph.Input({3});
    const int output = code == tflite::BuiltinOperator_DIV
                           ? graph.Arithmetic(code, a, b, {3})
                           : graph.Plain(code, {a, b}, {3});
    Interpreter interpreter(graph.Finish(output));
    ASSERT_NE(interpreter.output(), nullptr);
    absl::StatusOr<EmbedderIntegerProgram> program =
        EmbedderIntegerProgram::Create(interpreter.subgraph(),
                                       interpreter.output());
    ASSERT_OK(program);
    std::vector<int32_t> output_values(3);

    // The interpreter fails for one zero among the divisors.
    const Inputs with_zero = {{6, 7, 8}, {2, 0, 3}};
    EXPECT_FALSE(interpreter.Run(with_zero).has_value());
    EXPECT_FALSE(program->Run(Flat(with_zero), absl::MakeSpan(output_values)));
    // The lowest integer has no quotient by -1: the interpreter is not asked.
    EXPECT_FALSE(program->Run(Flat({{6, kLowest, 8}, {2, -1, 3}}),
                              absl::MakeSpan(output_values)));
    // The program computes the next input as if nothing had happened.
    const Inputs without_zero = {{6, kLowest, -8}, {2, 1, 3}};
    ASSERT_TRUE(
        program->Run(Flat(without_zero), absl::MakeSpan(output_values)));
    Interpreter another(graph.Finish(output));
    EXPECT_EQ(output_values, another.RunIntegers(without_zero));
  }
}

TEST(EmbedderIntegerProgramTest, RefusesInputsOfAnotherSize) {
  EmbedderGraph graph;
  const int a = graph.Input({3});
  const int b = graph.Input({3});
  Interpreter interpreter(
      graph.Finish(graph.Arithmetic(tflite::BuiltinOperator_ADD, a, b, {3})));
  absl::StatusOr<EmbedderIntegerProgram> program =
      EmbedderIntegerProgram::Create(interpreter.subgraph(),
                                     interpreter.output());
  ASSERT_OK(program);
  EXPECT_EQ(program->num_inputs(), 6);
  EXPECT_EQ(program->num_outputs(), 3);
  std::vector<int32_t> output(3);
  std::vector<int32_t> short_output(2);
  EXPECT_TRUE(program->Run({1, 2, 3, 4, 5, 6}, absl::MakeSpan(output)));
  EXPECT_FALSE(program->Run({1, 2, 3, 4, 5}, absl::MakeSpan(output)));
  EXPECT_FALSE(program->Run({1, 2, 3, 4, 5, 6}, absl::MakeSpan(short_output)));
}

TEST(EmbedderIntegerProgramTest, ComputesTheSign) {
  EmbedderGraph graph;
  const std::vector<int32_t> values = EdgeValues();
  const Shape shape = {static_cast<int32_t>(values.size())};
  const int input = graph.Input(shape);
  ExpectTheInterpretersOutput(
      graph.Finish(graph.Plain(tflite::BuiltinOperator_SIGN, {input}, shape)),
      {{values}});
}

TEST(EmbedderIntegerProgramTest, SelectsBetweenValuesOfOneShape) {
  for (const tflite::TensorType type : {tflite::TensorType_INT32, kBool}) {
    SCOPED_TRACE(tflite::EnumNameTensorType(type));
    const int32_t highest = type == kBool ? 1 : 1000;
    EmbedderGraph graph;
    const int condition = graph.Input({2, 3}, kBool);
    const int x = graph.Input({2, 3}, type);
    const int y = graph.Input({2, 3}, type);
    ExpectTheInterpretersOutput(
        graph.Finish(
            graph.Select(/*broadcasts=*/false, condition, x, y, {2, 3}, type)),
        {{{0, 1, 1, 0, 1, 0},
          RandomValues(6, 1, 0, highest),
          RandomValues(6, 2, 0, highest)},
         {{1, 1, 1, 1, 1, 1},
          RandomValues(6, 3, 0, highest),
          RandomValues(6, 4, 0, highest)},
         {{0, 0, 0, 0, 0, 0},
          RandomValues(6, 5, 0, highest),
          RandomValues(6, 6, 0, highest)}});
  }
}

TEST(EmbedderIntegerProgramTest, SelectsWithAConditionOfALowerRank) {
  // SELECT takes a scalar condition for all elements, and a condition of one
  // dimension for the elements of the first dimension of its values.
  for (const Shape& condition_shape : {Shape{}, Shape{2}}) {
    SCOPED_TRACE(absl::StrCat("A condition of rank ", condition_shape.size()));
    EmbedderGraph graph;
    const int condition = graph.Input(condition_shape, kBool);
    const int x = graph.Input({2, 3, 2});
    const int y = graph.Input({2, 3, 2});
    std::vector<Inputs> cases;
    for (int bits = 0; bits < (condition_shape.empty() ? 2 : 4); ++bits) {
      Inputs inputs = {{bits & 1}, RandomValues(12, 1), RandomValues(12, 2)};
      if (!condition_shape.empty()) {
        inputs[0].push_back(bits >> 1);
      }
      cases.push_back(std::move(inputs));
    }
    ExpectTheInterpretersOutput(
        graph.Finish(
            graph.Select(/*broadcasts=*/false, condition, x, y, {2, 3, 2})),
        cases);
  }
}

TEST(EmbedderIntegerProgramTest, SelectsBetweenSingleElementsOfAnyShape) {
  EmbedderGraph graph;
  const int condition = graph.Input({1}, kBool);
  const int x = graph.Input({1, 1});
  const int y = graph.Input({});
  ExpectTheInterpretersOutput(
      graph.Finish(graph.Select(/*broadcasts=*/false, condition, x, y, {1, 1})),
      {{{1}, {5}, {-9}}, {{0}, {5}, {-9}}});
}

TEST(EmbedderIntegerProgramTest, SelectsWithBroadcasting) {
  struct Shapes {
    Shape condition;
    Shape x;
    Shape y;
  };
  const std::vector<Shapes> shapes = {
      {{2, 3}, {2, 3}, {2, 3}}, {{2, 3}, {}, {2, 3}}, {{2, 3}, {2, 3}, {}},
      {{}, {2, 3}, {3}},        {{3}, {2, 1}, {}},    {{2, 1, 1}, {3, 1}, {4}},
      {{1}, {1}, {2, 2}},
  };
  uint32_t seed = 100;
  for (const Shapes& s : shapes) {
    const Shape shape = Broadcast(Broadcast(s.condition, s.x), s.y);
    SCOPED_TRACE(
        absl::StrCat("An output of ", NumElements(shape), " elements"));
    for (const tflite::TensorType type : {tflite::TensorType_INT32, kBool}) {
      const int32_t highest = type == kBool ? 1 : 1000;
      EmbedderGraph graph;
      const int condition = graph.Input(s.condition, kBool);
      const int x = graph.Input(s.x, type);
      const int y = graph.Input(s.y, type);
      std::vector<Inputs> cases;
      for (int i = 0; i < 3; ++i) {
        cases.push_back({RandomValues(NumElements(s.condition), ++seed, 0, 1),
                         RandomValues(NumElements(s.x), ++seed, 0, highest),
                         RandomValues(NumElements(s.y), ++seed, 0, highest)});
      }
      ExpectTheInterpretersOutput(
          graph.Finish(
              graph.Select(/*broadcasts=*/true, condition, x, y, shape, type)),
          cases);
    }
  }
}

TEST(EmbedderIntegerProgramTest, ReshapesWithoutComputing) {
  EmbedderGraph graph;
  const int input = graph.Input({2, 3});
  // The elements under three shapes, and an operator over two of them.
  const int rows = graph.Reshape(input, {3, 2});
  const int flat = graph.Reshape(rows, {6});
  const int columns = graph.Reshape(flat, {1, 6, 1});
  const int sum = graph.Arithmetic(tflite::BuiltinOperator_ADD, rows,
                                   graph.Int32s({2}, {100, 200}), {3, 2});
  ExpectTheInterpretersOutput(
      graph.Finish(graph.Arithmetic(tflite::BuiltinOperator_MUL, columns,
                                    graph.Reshape(sum, {1, 6}), {1, 6, 6})),
      {{RandomValues(6, 1, -100, 100)}, {RandomValues(6, 2)}});
}

TEST(EmbedderIntegerProgramTest, ReshapesBools) {
  EmbedderGraph graph;
  const int input = graph.Input({2, 2}, kBool);
  ExpectTheInterpretersOutput(
      graph.Finish(graph.Plain(
          tflite::BuiltinOperator_LOGICAL_AND,
          {graph.Reshape(input, {4}, kBool), graph.Bools({4}, {1, 1, 0, 1})},
          {4}, kBool)),
      {{{1, 0, 1, 1}}, {{1, 1, 1, 1}}});
}

TEST(EmbedderIntegerProgramTest, Slices) {
  struct Slice {
    Shape input;
    std::vector<int32_t> begin;
    std::vector<int32_t> size;
    Shape output;
  };
  // Parts of one, two and three dimensions; -1 is all that follows.
  const std::vector<Slice> slices = {
      {{7}, {2}, {3}, {3}},
      {{7}, {0}, {-1}, {7}},
      {{7}, {6}, {-1}, {1}},
      {{3, 4}, {1, 1}, {2, 2}, {2, 2}},
      {{3, 4}, {0, 3}, {-1, 1}, {3, 1}},
      {{2, 3, 4}, {1, 0, 2}, {1, -1, -1}, {1, 3, 2}},
      {{2, 3, 4}, {0, 2, 0}, {2, 1, 4}, {2, 1, 4}},
      {{1, 3}, {0, 1}, {1, 1}, {1, 1}},
  };
  for (const Slice& slice : slices) {
    SCOPED_TRACE(absl::StrCat("An input of rank ", slice.input.size(), " and ",
                              NumElements(slice.output), " elements out"));
    for (const bool int64_parameters : {false, true}) {
      EmbedderGraph graph;
      const int input = graph.Input(slice.input);
      const int32_t rank = static_cast<int32_t>(slice.input.size());
      const int begin =
          int64_parameters
              ? graph.Int64s({rank}, std::vector<int64_t>(slice.begin.begin(),
                                                          slice.begin.end()))
              : graph.Int32s({rank}, slice.begin);
      const int size =
          int64_parameters
              ? graph.Int64s({rank}, std::vector<int64_t>(slice.size.begin(),
                                                          slice.size.end()))
              : graph.Int32s({rank}, slice.size);
      ExpectTheInterpretersOutput(
          graph.Finish(graph.Slice(input, begin, size, slice.output)),
          {{RandomValues(NumElements(slice.input), 1)}});
    }
  }
}

TEST(EmbedderIntegerProgramTest, Concatenates) {
  struct Concatenation {
    std::vector<Shape> inputs;
    int32_t axis;
    Shape output;
  };
  const std::vector<Concatenation> concatenations = {
      {{{3}, {2}}, 0, {5}},
      {{{1}, {1}, {1}}, -1, {3}},
      {{{2, 3}, {1, 3}}, 0, {3, 3}},
      {{{2, 3}, {2, 1}, {2, 2}}, 1, {2, 6}},
      {{{2, 3}, {2, 1}}, -1, {2, 4}},
      {{{2, 1, 2}, {2, 3, 2}}, 1, {2, 4, 2}},
      {{{2, 2, 1}, {2, 2, 3}}, -1, {2, 2, 4}},
      {{{1, 2, 3}, {2, 2, 3}}, -3, {3, 2, 3}},
      {{{4}}, 0, {4}},
  };
  uint32_t seed = 1;
  for (const Concatenation& concatenation : concatenations) {
    SCOPED_TRACE(absl::StrCat(concatenation.inputs.size(), " inputs along ",
                              concatenation.axis));
    for (const tflite::TensorType type : {tflite::TensorType_INT32, kBool}) {
      EmbedderGraph graph;
      std::vector<int> inputs;
      Inputs values;
      for (const Shape& shape : concatenation.inputs) {
        inputs.push_back(graph.Input(shape, type));
        values.push_back(RandomValues(NumElements(shape), ++seed,
                                      type == kBool ? 0 : kLowest,
                                      type == kBool ? 1 : kHighest));
      }
      ExpectTheInterpretersOutput(
          graph.Finish(graph.Concatenation(inputs, concatenation.axis,
                                           concatenation.output, type)),
          {values});
    }
  }
}

TEST(EmbedderIntegerProgramTest, Sums) {
  struct Sum {
    Shape input;
    std::vector<int32_t> axes;
    bool keep_dims;
    Shape output;
  };
  const std::vector<Sum> sums = {
      {{5}, {0}, false, {}},
      {{5}, {-1}, true, {1}},
      {{2, 3}, {0}, false, {3}},
      {{2, 3}, {1}, false, {2}},
      {{2, 3}, {1}, true, {2, 1}},
      {{2, 3}, {0, 1}, false, {}},
      {{2, 3}, {-1, -2}, true, {1, 1}},
      {{2, 3, 4}, {1}, false, {2, 4}},
      {{2, 3, 4}, {0, 2}, false, {3}},
      {{2, 3, 4}, {2, 0}, true, {1, 3, 1}},
      {{2, 3, 4}, {-2}, true, {2, 1, 4}},
      {{2, 3, 4}, {1, 1, -2}, false, {2, 4}},
      {{1, 3}, {0, 1}, false, {}},
  };
  uint32_t seed = 1;
  for (const Sum& sum : sums) {
    SCOPED_TRACE(absl::StrCat("An input of rank ", sum.input.size(), ", ",
                              sum.axes.size(), " axes, the first ", sum.axes[0],
                              sum.keep_dims ? ", kept" : ""));
    EmbedderGraph graph;
    const int input = graph.Input(sum.input);
    const int axes =
        graph.Int32s({static_cast<int32_t>(sum.axes.size())}, sum.axes);
    // Small values, and values whose sums leave the range and wrap.
    ExpectTheInterpretersOutput(
        graph.Finish(graph.Sum(input, axes, sum.keep_dims, sum.output)),
        {{RandomValues(NumElements(sum.input), ++seed, -100, 100)},
         {RandomValues(NumElements(sum.input), ++seed)},
         {std::vector<int32_t>(NumElements(sum.input), kHighest)},
         {std::vector<int32_t>(NumElements(sum.input), kLowest)}});
  }
}

TEST(EmbedderIntegerProgramTest, ComputesAGraphOfAllItsOperators) {
  // The row ids of the tiny windowed embedder, which has every operator.
  const std::vector<int32_t> tokens = {
      -5, -2, -1, 0, 1, 2, 3, 9, 40, 1000, 123456789, kHighest, kLowest};
  std::vector<Inputs> windows;
  for (const int32_t a : tokens) {
    for (const int32_t b : tokens) {
      for (const int32_t c : tokens) {
        windows.push_back({{a, b, c}});
      }
    }
  }
  ExpectTheInterpretersOutput(
      BuildTinyWindowedEmbedder({.output_row_ids = true}), windows);
}

// What the program refuses.

TEST(EmbedderIntegerProgramTest, RefusesOperatorsThatItDoesNotKnow) {
  for (const tflite::BuiltinOperator code :
       {tflite::BuiltinOperator_ABS, tflite::BuiltinOperator_NEG}) {
    EmbedderGraph graph;
    const int input = graph.Input({3});
    EXPECT_THAT(ProgramStatus(graph.Finish(graph.Plain(code, {input}, {3}))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("the operator of code")));
  }
  {
    EmbedderGraph graph;
    const int a = graph.Input({3});
    const int b = graph.Input({3});
    EXPECT_THAT(ProgramStatus(graph.Finish(
                    graph.Plain(tflite::BuiltinOperator_MINIMUM, {a, b}, {3}))),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
}

TEST(EmbedderIntegerProgramTest, RefusesFusedActivations) {
  for (const tflite::BuiltinOperator code :
       {tflite::BuiltinOperator_ADD, tflite::BuiltinOperator_SUB,
        tflite::BuiltinOperator_MUL, tflite::BuiltinOperator_DIV}) {
    SCOPED_TRACE(tflite::EnumNameBuiltinOperator(code));
    EmbedderGraph graph;
    const int a = graph.Input({3});
    const int b = graph.Input({3});
    EXPECT_THAT(ProgramStatus(graph.Finish(graph.Arithmetic(
                    code, a, b, {3}, tflite::ActivationFunctionType_RELU))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("fused activation")));
  }
  EmbedderGraph graph;
  const int a = graph.Input({3});
  const int b = graph.Input({3});
  EXPECT_THAT(ProgramStatus(graph.Finish(
                  graph.Concatenation({a, b}, 0, {6}, tflite::TensorType_INT32,
                                      tflite::ActivationFunctionType_RELU6))),
              StatusIs(absl::StatusCode::kUnimplemented,
                       testing::HasSubstr("fused activation")));
}

TEST(EmbedderIntegerProgramTest, RefusesOtherElementTypes) {
  {
    // A float input.
    EmbedderGraph graph;
    const int a = graph.Input({3}, tflite::TensorType_FLOAT32);
    const int b = graph.Input({3}, tflite::TensorType_FLOAT32);
    EXPECT_THAT(
        ProgramStatus(graph.Finish(graph.Arithmetic(
            tflite::BuiltinOperator_ADD, a, b, {3},
            tflite::ActivationFunctionType_NONE, tflite::TensorType_FLOAT32))),
        StatusIs(absl::StatusCode::kUnimplemented));
  }
  {
    // A float constant.
    EmbedderGraph graph;
    const int a = graph.Input({3});
    EXPECT_THAT(ProgramStatus(graph.Finish(
                    graph.Arithmetic(tflite::BuiltinOperator_ADD, a,
                                     graph.Floats({3}, {1, 2, 3}), {3}))),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
  {
    // A sum of BOOLs, an order of BOOLs, a conjunction of integers.
    for (const tflite::BuiltinOperator code :
         {tflite::BuiltinOperator_FLOOR_MOD, tflite::BuiltinOperator_LESS}) {
      EmbedderGraph graph;
      const int a = graph.Input({3}, kBool);
      const int b = graph.Input({3}, kBool);
      EXPECT_THAT(
          ProgramStatus(graph.Finish(graph.Plain(code, {a, b}, {3}, kBool))),
          StatusIs(absl::StatusCode::kUnimplemented));
    }
    EmbedderGraph graph;
    const int a = graph.Input({3});
    const int b = graph.Input({3});
    EXPECT_THAT(ProgramStatus(graph.Finish(graph.Plain(
                    tflite::BuiltinOperator_LOGICAL_AND, {a, b}, {3}, kBool))),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
}

TEST(EmbedderIntegerProgramTest, RefusesAnOperandThatNothingComputes) {
  EmbedderGraph graph;
  const int a = graph.Input({3});
  // A tensor without data that no operator gives.
  const int nothing = graph.Int32s({3}, {});
  EXPECT_THAT(ProgramStatus(graph.Finish(graph.Arithmetic(
                  tflite::BuiltinOperator_ADD, a, nothing, {3}))),
              StatusIs(absl::StatusCode::kUnimplemented,
                       testing::HasSubstr("no earlier operator")));
}

TEST(EmbedderIntegerProgramTest, RefusesShapesThatContradictTheOperator) {
  {
    // Operands that do not broadcast.
    EmbedderGraph graph;
    const int a = graph.Input({2, 3});
    const int b = graph.Input({2});
    EXPECT_THAT(ProgramStatus(graph.Finish(graph.Arithmetic(
                    tflite::BuiltinOperator_ADD, a, b, {2, 3}))),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    // An output of another shape than the operands broadcast to.
    EmbedderGraph graph;
    const int a = graph.Input({2, 3});
    const int b = graph.Input({3});
    EXPECT_THAT(ProgramStatus(graph.Finish(
                    graph.Arithmetic(tflite::BuiltinOperator_ADD, a, b, {3}))),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    // A slice beyond its input.
    EmbedderGraph graph;
    const int a = graph.Input({4});
    EXPECT_THAT(ProgramStatus(graph.Finish(graph.Slice(
                    a, graph.Int32s({1}, {3}), graph.Int32s({1}, {2}), {2}))),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    // A reshape to another number of elements.
    EmbedderGraph graph;
    const int a = graph.Input({4});
    EXPECT_THAT(ProgramStatus(graph.Finish(graph.Reshape(a, {5}))),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    // A sum over a dimension that the input lacks.
    EmbedderGraph graph;
    const int a = graph.Input({4});
    EXPECT_THAT(ProgramStatus(graph.Finish(graph.Sum(a, graph.Int32s({1}, {1}),
                                                     /*keep_dims=*/false, {}))),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    // A concatenation of parts that differ off the axis.
    EmbedderGraph graph;
    const int a = graph.Input({2, 3});
    const int b = graph.Input({2, 2});
    EXPECT_THAT(
        ProgramStatus(graph.Finish(graph.Concatenation({a, b}, 0, {4, 3}))),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    // A SELECT, which does not broadcast, of values of two shapes.
    EmbedderGraph graph;
    const int condition = graph.Input({2, 3}, kBool);
    const int x = graph.Input({2, 3});
    const int y = graph.Input({3});
    EXPECT_THAT(ProgramStatus(graph.Finish(graph.Select(
                    /*broadcasts=*/false, condition, x, y, {2, 3}))),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(EmbedderIntegerProgramTest, RefusesASelectOfScalarsByAVector) {
  // A SELECT, which does not broadcast, whose condition has an element for
  // each element of a first dimension that its values do not have.
  EmbedderGraph graph;
  const int condition = graph.Input({2}, kBool);
  const int x = graph.Input({});
  const int y = graph.Input({});
  EXPECT_THAT(ProgramStatus(graph.Finish(
                  graph.Select(/*broadcasts=*/false, condition, x, y, {}))),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EmbedderIntegerProgramTest, RefusesSlicesWithParametersOfAnySize) {
  constexpr int64_t kLowest64 = std::numeric_limits<int64_t>::min();
  constexpr int64_t kHighest64 = std::numeric_limits<int64_t>::max();
  struct Case {
    int64_t begin;
    int64_t size;
    int32_t output;
  };
  // Beginnings and sizes whose sums and differences do not fit 64 bits, and
  // others that leave the four elements of the input.
  for (const Case& c :
       {Case{kHighest64, 2, 2}, Case{kHighest64, -1, 1}, Case{kLowest64, -1, 4},
        Case{kLowest64, 2, 2}, Case{kHighest64 - 1, 2, 2},
        Case{1, kHighest64, 3}, Case{2, kLowest64, 2}, Case{-1, 2, 2},
        Case{4, -1, 1}, Case{4, 1, 1}, Case{3, 2, 2}, Case{0, 5, 5},
        Case{0, 0, 1}, Case{1, -2, 3}, Case{1, 2, 3},
        Case{int64_t{1} << 32, 2, 2}, Case{(int64_t{1} << 32) + 1, 2, 2}}) {
    SCOPED_TRACE(absl::StrCat("A slice of ", c.size, " from ", c.begin));
    EmbedderGraph graph;
    const int a = graph.Input({4});
    EXPECT_THAT(ProgramStatus(graph.Finish(
                    graph.Slice(a, graph.Int64s({1}, {c.begin}),
                                graph.Int64s({1}, {c.size}), {c.output}))),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // In a dimension after one that is fine.
  EmbedderGraph graph;
  const int a = graph.Input({2, 4});
  EXPECT_THAT(ProgramStatus(graph.Finish(
                  graph.Slice(a, graph.Int64s({2}, {0, kHighest64}),
                              graph.Int64s({2}, {2, 2}), {2, 2}))),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(EmbedderIntegerProgramTest, TakesTheSlicesAtTheEndsOfTheirInput) {
  // The parameters that the checks of a slice must still take: the last
  // element with a size of -1 and with its size, and the whole input.
  struct Case {
    int64_t begin;
    int64_t size;
    int32_t output;
  };
  for (const Case& c : {Case{3, -1, 1}, Case{3, 1, 1}, Case{0, 4, 4},
                        Case{0, -1, 4}, Case{1, 3, 3}}) {
    SCOPED_TRACE(absl::StrCat("A slice of ", c.size, " from ", c.begin));
    EmbedderGraph graph;
    const int a = graph.Input({4});
    ExpectTheInterpretersOutput(
        graph.Finish(graph.Slice(a, graph.Int64s({1}, {c.begin}),
                                 graph.Int64s({1}, {c.size}), {c.output})),
        {{{5, 6, 7, 8}}});
  }
}

TEST(EmbedderIntegerProgramTest, RefusesAGraphOfMoreValuesThanItHolds) {
  {
    // Two operands that broadcast to 2^40 elements: refused before anything
    // is worked out for the elements of the output.
    EmbedderGraph graph;
    const int a = graph.Input({1 << 20, 1});
    const int b = graph.Input({1, 1 << 20});
    EXPECT_THAT(ProgramStatus(graph.Finish(graph.Arithmetic(
                    tflite::BuiltinOperator_ADD, a, b, {1 << 20, 1 << 20}))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("a graph of that size")));
  }
  {
    // The same as a SELECT_V2.
    EmbedderGraph graph;
    const int condition = graph.Input({1 << 20, 1}, kBool);
    const int x = graph.Input({1, 1 << 20});
    EXPECT_THAT(ProgramStatus(graph.Finish(graph.Select(
                    /*broadcasts=*/true, condition, x, x, {1 << 20, 1 << 20}))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("a graph of that size")));
  }
  {
    // A concatenation of one input many times.
    EmbedderGraph graph;
    const int a = graph.Input({1 << 20});
    EXPECT_THAT(ProgramStatus(graph.Finish(graph.Concatenation(
                    std::vector<int>(32, a), 0, {32 << 20}))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("a graph of that size")));
  }
  {
    // An input of more elements.
    EmbedderGraph graph;
    const int a = graph.Input({1 << 25});
    EXPECT_THAT(ProgramStatus(graph.Finish(graph.Reshape(a, {1, 1 << 25}))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("a graph of that size")));
  }
}

TEST(EmbedderIntegerProgramTest, RefusesAGraphOfMoreIndicesThanItHolds) {
  // Each sum of the 2^22 elements of the input needs as many indices, and
  // gives one value: five of them need more indices than the program holds,
  // three do not.
  for (const int num_sums : {3, 5}) {
    SCOPED_TRACE(absl::StrCat(num_sums, " sums"));
    EmbedderGraph graph;
    const int a = graph.Input({1 << 22});
    std::vector<int> sums;
    for (int i = 0; i < num_sums; ++i) {
      sums.push_back(
          graph.Sum(a, graph.Int32s({1}, {0}), /*keep_dims=*/true, {1}));
    }
    const absl::Status status =
        ProgramStatus(graph.Finish(graph.Concatenation(sums, 0, {num_sums})));
    if (num_sums == 3) {
      EXPECT_OK(status);
    } else {
      EXPECT_THAT(status, StatusIs(absl::StatusCode::kUnimplemented,
                                   testing::HasSubstr("a graph of that size")));
    }
  }
}

TEST(EmbedderIntegerProgramTest, RefusesParametersThatAreNotConstants) {
  EmbedderGraph graph;
  const int a = graph.Input({4});
  const int begin = graph.Input({1});
  EXPECT_THAT(ProgramStatus(graph.Finish(
                  graph.Slice(a, begin, graph.Int32s({1}, {2}), {2}))),
              StatusIs(absl::StatusCode::kUnimplemented,
                       testing::HasSubstr("not constants")));
}

// The table.

// A model that looks `rows` ids up in `table` of `graph`: the ids are its
// input, [rows], and its output is FLOAT32 [1, rows, columns].
std::vector<uint8_t> FinishLookup(EmbedderGraph& graph, int table, int32_t rows,
                                  int32_t columns) {
  const int ids = graph.Input({rows});
  return graph.Finish(graph.Reshape(graph.Lookup(ids, table, {rows, columns}),
                                    {1, rows, columns},
                                    tflite::TensorType_FLOAT32));
}

// The rows 0, 1, ... of a table.
std::vector<int32_t> AllRows(int32_t rows) {
  std::vector<int32_t> ids(rows);
  for (int32_t row = 0; row < rows; ++row) {
    ids[row] = row;
  }
  return ids;
}

// Expects the program of the model `bytes` to give the bytes that the
// interpreter gives for `tokens`.
void ExpectTheInterpretersFloats(std::vector<uint8_t> bytes,
                                 const std::vector<int32_t>& tokens) {
  Interpreter interpreter(std::move(bytes));
  absl::StatusOr<std::unique_ptr<EmbedderProgram>> program =
      EmbedderProgram::Create(interpreter.model());
  ASSERT_OK(program);
  ASSERT_EQ((*program)->num_tokens(), tokens.size());
  std::vector<float> output((*program)->num_floats(), -1.0f);
  ASSERT_TRUE((*program)->Run(tokens, absl::MakeSpan(output)));
  const std::optional<std::vector<uint8_t>> expected =
      interpreter.Run({tokens});
  ASSERT_TRUE(expected.has_value());
  ASSERT_EQ(expected->size(), output.size() * sizeof(float));
  // Bit for bit: a sum or an equality of floats would let a difference in a
  // zero's sign or a NaN's bits pass.
  EXPECT_EQ(std::memcmp(expected->data(), output.data(), expected->size()), 0);
}

// A table of `rows` rows whose blocks of `block` columns each hold every
// value of `bits` bits, the first block from 0 and each next block from one
// value further, so that every value comes at every place of a byte.
std::vector<uint8_t> EveryValueInEveryBlock(int32_t rows, int32_t columns,
                                            int32_t block, int bits) {
  const int per_byte = 8 / bits;
  std::vector<uint8_t> values(static_cast<size_t>(rows) * columns / per_byte);
  for (size_t index = 0; index < static_cast<size_t>(rows) * columns; ++index) {
    const size_t column = index % columns;
    const uint8_t value =
        static_cast<uint8_t>((column + column / block) & ((1 << bits) - 1));
    values[index / per_byte] |= value << (bits * (index % per_byte));
  }
  return values;
}

// The bits of `count` FLOAT16 scales from `first`, `step` apart, without the
// NaNs, which a scale is not.
std::vector<uint16_t> ScalesFrom(size_t count, uint32_t first, uint32_t step) {
  std::vector<uint16_t> scales(count);
  for (size_t i = 0; i < count; ++i) {
    const uint16_t bits = static_cast<uint16_t>(first + i * step);
    const bool is_nan = (bits & 0x7c00) == 0x7c00 && (bits & 0x03ff) != 0;
    scales[i] = is_nan ? 0x3c00 : bits;
  }
  return scales;
}

TEST(EmbedderProgramTest, ReadsEveryInt4ValueWithEveryScale) {
  // 65,536 blocks of 16 columns: every FLOAT16 there is, the smallest and
  // the largest, of either sign, the subnormal ones, the infinities and the
  // zeros, each with the 16 values of INT4.
  constexpr int32_t kRows = 1024;
  constexpr int32_t kColumns = 1024;
  constexpr int32_t kBlock = 16;
  for (const bool block_size_only : {false, true}) {
    SCOPED_TRACE(block_size_only ? "Blocks as a size" : "Blocks as a shape");
    EmbedderGraph graph;
    const int table = graph.Table(
        kRows, kColumns, /*bits=*/4, kBlock,
        EveryValueInEveryBlock(kRows, kColumns, kBlock, /*bits=*/4),
        ScalesFrom(65536, /*first=*/0, /*step=*/1), block_size_only);
    ExpectTheInterpretersFloats(FinishLookup(graph, table, kRows, kColumns),
                                AllRows(kRows));
  }
}

TEST(EmbedderProgramTest, ReadsEveryInt2ValueWithManyScales) {
  constexpr int32_t kRows = 1024;
  constexpr int32_t kColumns = 64;
  constexpr int32_t kBlock = 4;
  for (const bool block_size_only : {false, true}) {
    SCOPED_TRACE(block_size_only ? "Blocks as a size" : "Blocks as a shape");
    EmbedderGraph graph;
    // One scale in four, the odd mantissas among them.
    const int table = graph.Table(
        kRows, kColumns, /*bits=*/2, kBlock,
        EveryValueInEveryBlock(kRows, kColumns, kBlock, /*bits=*/2),
        ScalesFrom(16384, /*first=*/1, /*step=*/4), block_size_only);
    ExpectTheInterpretersFloats(FinishLookup(graph, table, kRows, kColumns),
                                AllRows(kRows));
  }
}

TEST(EmbedderProgramTest, ReadsBlocksOfOneColumnAndOfAllColumns) {
  for (const int32_t block : {1, 2, 8}) {
    SCOPED_TRACE(absl::StrCat("Blocks of ", block));
    for (const int bits : {4, 2}) {
      EmbedderGraph graph;
      const TinyTable tiny{
          .rows = 32, .columns = 8, .block = block, .bits = bits};
      ExpectTheInterpretersFloats(
          FinishLookup(graph, tiny.AddTo(graph), tiny.rows, tiny.columns),
          AllRows(tiny.rows));
    }
  }
}

// The 256 values of INT8 in each of `rows` rows, the first row from -128 and
// each next row from one value further.
std::vector<int8_t> EveryInt8ValueInEveryRow(int32_t rows) {
  std::vector<int8_t> values(static_cast<size_t>(rows) * 256);
  for (size_t index = 0; index < values.size(); ++index) {
    values[index] = static_cast<int8_t>(
        static_cast<uint8_t>(128 + index % 256 + index / 256));
  }
  return values;
}

// The FLOAT32 of the bits `bits`.
float FloatOfBits(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

TEST(EmbedderProgramTest, ReadsEveryInt8ValueWithScalesOfEveryExponent) {
  // 1,024 rows with the 256 values of INT8 each. The sizes of their scales go
  // from the float after FLT_MIN to FLT_MAX / 128 in equal steps of their
  // bits, which gives every exponent between them and many mantissas, and
  // every other scale is negative. The last two rows have the two zeros.
  constexpr int32_t kRows = 1024;
  constexpr int32_t kColumns = 256;
  constexpr uint32_t kSmallest = 0x00800001;
  constexpr uint32_t kLargest = 0x7BFFFFFF;
  std::vector<float> scales(kRows);
  for (int32_t row = 0; row < kRows - 2; ++row) {
    const uint32_t size =
        kSmallest +
        static_cast<uint32_t>(static_cast<uint64_t>(kLargest - kSmallest) *
                              row / (kRows - 3));
    scales[row] = FloatOfBits(size | (row % 2 == 1 ? 0x80000000u : 0u));
  }
  scales[kRows - 2] = 0.0f;
  scales[kRows - 1] = -0.0f;
  ASSERT_GT(scales[0], FLT_MIN);
  ASSERT_EQ(std::fabs(scales[kRows - 3]), FLT_MAX / 128);
  EmbedderGraph graph;
  const int table = graph.RowScaledTable(
      kRows, kColumns, EveryInt8ValueInEveryRow(kRows), scales);
  ExpectTheInterpretersFloats(FinishLookup(graph, table, kRows, kColumns),
                              AllRows(kRows));
}

// A row of a table of INT8 values: the scale of the row, and whether the
// program reads the row.
struct ScaledRow {
  float scale;
  bool read;
};

// Rows with scales of every kind. A float of a row can be subnormal with a
// scale of FLT_MIN or below, and it can overflow with a scale above
// FLT_MAX / 128. The program reads the rows between those.
std::vector<ScaledRow> RowsWithScalesOfEveryKind() {
  constexpr float kInfinity = std::numeric_limits<float>::infinity();
  return {
      {1.5f, true},
      {FLT_MIN, false},
      {FloatOfBits(0x00800001), true},
      {FloatOfBits(0x007FFFFF), false},
      {FloatOfBits(0x00000001), false},
      {-FLT_MIN, false},
      {FloatOfBits(0x80800001), true},
      {FloatOfBits(0x807FFFFF), false},
      {FloatOfBits(0x80000001), false},
      {FLT_MAX / 128, true},
      {FloatOfBits(0x7C000000), false},
      {-FLT_MAX / 128, true},
      {FLT_MAX, false},
      {-FLT_MAX, false},
      {kInfinity, false},
      {-kInfinity, false},
      {std::numeric_limits<float>::quiet_NaN(), false},
      {0.0f, true},
      {-0.0f, true},
      {-2.5f, true},
  };
}

// A model that looks one row up in a table of INT8 values whose rows have
// the scales of `rows`, with the 256 values of INT8 in each row.
std::vector<uint8_t> BuildLookupOfScaledRows(
    const std::vector<ScaledRow>& rows) {
  std::vector<float> scales;
  for (const ScaledRow& row : rows) {
    scales.push_back(row.scale);
  }
  const int32_t num_rows = static_cast<int32_t>(rows.size());
  EmbedderGraph graph;
  const int table = graph.RowScaledTable(
      num_rows, 256, EveryInt8ValueInEveryRow(num_rows), scales);
  return FinishLookup(graph, table, 1, 256);
}

TEST(EmbedderProgramTest, LeavesAnInt8RowWithAnotherScaleToTheInterpreter) {
  const std::vector<ScaledRow> rows = RowsWithScalesOfEveryKind();
  Interpreter interpreter(BuildLookupOfScaledRows(rows));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbedderProgram> program,
                       EmbedderProgram::Create(interpreter.model()));
  std::vector<float> output(program->num_floats());
  for (int32_t row = 0; row < static_cast<int32_t>(rows.size()); ++row) {
    SCOPED_TRACE(absl::StrCat("The row ", row));
    EXPECT_EQ(program->Run({row}, absl::MakeSpan(output)), rows[row].read);
    if (rows[row].read) {
      const std::optional<std::vector<uint8_t>> expected =
          interpreter.Run({{row}});
      ASSERT_TRUE(expected.has_value());
      ASSERT_EQ(expected->size(), output.size() * sizeof(float));
      EXPECT_EQ(std::memcmp(expected->data(), output.data(), expected->size()),
                0);
    }
  }
}

TEST(EmbedderProgramTest, ReadsTheRowsInTheOrderOfTheirIds) {
  EmbedderGraph graph;
  const TinyTable tiny;
  const int ids = graph.Input({5});
  ExpectTheInterpretersFloats(
      graph.Finish(
          graph.Reshape(graph.Lookup(ids, tiny.AddTo(graph), {5, tiny.columns}),
                        {1, 1, 5, tiny.columns}, tflite::TensorType_FLOAT32)),
      {63, 0, 17, 17, 1});
}

TEST(EmbedderProgramTest, LeavesARowOutsideOfTheTableToTheInterpreter) {
  EmbedderGraph graph;
  const TinyTable tiny;
  const std::vector<uint8_t> bytes =
      FinishLookup(graph, tiny.AddTo(graph), 2, tiny.columns);
  Interpreter interpreter(bytes);
  absl::StatusOr<std::unique_ptr<EmbedderProgram>> program =
      EmbedderProgram::Create(interpreter.model());
  ASSERT_OK(program);
  EXPECT_EQ((*program)->table_rows(), tiny.rows);
  EXPECT_EQ((*program)->num_rows(), 2);
  std::vector<float> output((*program)->num_floats());
  for (const std::vector<int32_t>& ids :
       {std::vector<int32_t>{0, tiny.rows}, std::vector<int32_t>{-1, 0},
        std::vector<int32_t>{kLowest, 1}, std::vector<int32_t>{1, kHighest}}) {
    SCOPED_TRACE(absl::StrCat("Rows ", ids[0], " and ", ids[1]));
    EXPECT_FALSE((*program)->Run(ids, absl::MakeSpan(output)));
    Interpreter fresh(bytes);
    EXPECT_FALSE(fresh.Run({ids}).has_value());
  }
  EXPECT_TRUE((*program)->Run({tiny.rows - 1, 0}, absl::MakeSpan(output)));
  std::vector<float> short_output(output.size() - 1);
  EXPECT_FALSE(
      (*program)->Run({tiny.rows - 1, 0}, absl::MakeSpan(short_output)));
}

// The embedders.

// The floats of the stock lookup of the embedder `bytes` for each of
// `windows`, and of its program: equal bit for bit.
void ExpectTheStockLookupsEmbeddings(
    const std::vector<uint8_t>& bytes,
    const std::vector<std::vector<int>>& windows) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      Model model,
      Model::CreateFromBuffer(BufferRef<uint8_t>(bytes.data(), bytes.size())));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbeddingLookupText> stock,
                       EmbeddingLookupText::Create(env, &model));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbedderProgram> program,
                       EmbedderProgram::Create(model));
  ASSERT_EQ(program->num_tokens(), stock->GetTokenWindowSize());
  ASSERT_EQ(program->num_floats(), stock->GetFloatsPerToken());
  std::vector<float> expected(stock->GetFloatsPerToken());
  std::vector<float> output(program->num_floats());
  for (const std::vector<int>& window : windows) {
    SCOPED_TRACE(absl::StrCat("The window that ends with ", window.back()));
    ASSERT_OK(stock->LookupPrefill(window, expected));
    ASSERT_TRUE(program->Run(std::vector<int32_t>(window.begin(), window.end()),
                             absl::MakeSpan(output)));
    ASSERT_EQ(std::memcmp(expected.data(), output.data(),
                          expected.size() * sizeof(float)),
              0);
  }
}

TEST(EmbedderProgramTest, ComputesATinyWindowedEmbedder) {
  // Every window of a small vocabulary, with padding (-1), other negative
  // ids, and ids far beyond the table.
  const std::vector<int> tokens = {-7, -2, -1, 0, 1, 2, 3, 4, 5, 63, 64, 1000};
  std::vector<std::vector<int>> windows;
  for (const int a : tokens) {
    for (const int b : tokens) {
      for (const int c : tokens) {
        windows.push_back({a, b, c});
      }
    }
  }
  ExpectTheStockLookupsEmbeddings(BuildTinyWindowedEmbedder(), windows);
  ExpectTheStockLookupsEmbeddings(
      BuildTinyWindowedEmbedder(
          {.table = {.rows = 16, .columns = 2, .block = 1}, .layers = 3}),
      windows);
}

TEST(EmbedderProgramTest, ComputesTheIdsAtTheEdgesOfWhatAnEmbedderTreatsApart) {
  // An embedder that remaps the ids from 40 and for which the id 50 is
  // special, over ids up to 63: every window of padding, another negative id,
  // the first ids, the bound, the special id and the largest id, each with
  // its neighbours.
  const std::vector<int> ids = {-2, -1, 0, 1, 39, 40, 41, 49, 50, 51, 62, 63};
  std::vector<std::vector<int>> windows;
  for (const int a : ids) {
    for (const int b : ids) {
      for (const int c : ids) {
        windows.push_back({a, b, c});
      }
    }
  }
  const TinyWindowedEmbedder embedder = {.remap_bound = 40, .special_id = 50};
  ExpectTheStockLookupsEmbeddings(BuildTinyWindowedEmbedder(embedder), windows);

  // The embedder does treat them apart.
  Interpreter interpreter(BuildTinyWindowedEmbedder(embedder));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbedderProgram> program,
                       EmbedderProgram::Create(interpreter.model()));
  const auto row_ids_of = [&](std::vector<int32_t> window) {
    std::vector<int32_t> row_ids(program->num_rows());
    EXPECT_TRUE(program->RunRowIds(window, absl::MakeSpan(row_ids)));
    return row_ids;
  };
  EXPECT_EQ(row_ids_of({3, 2, 40}), row_ids_of({3, 2, 0}));
  EXPECT_EQ(row_ids_of({3, 2, 41}), row_ids_of({3, 2, 1}));
  EXPECT_NE(row_ids_of({3, 2, 39}), row_ids_of({3, 2, 40}));
  EXPECT_NE(row_ids_of({3, 2, 50}), row_ids_of({3, 2, 10}));
}

TEST(EmbedderProgramTest, GivesTheConstantsOfItsIntegerOperators) {
  Interpreter interpreter(BuildTinyWindowedEmbedder({.table = {.rows = 64},
                                                     .layers = 1,
                                                     .remap_bound = 900,
                                                     .special_id = 1000}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbedderProgram> program,
                       EmbedderProgram::Create(interpreter.model()));
  // Each once, in increasing order: among them the padding id, the bound,
  // the special id and the rows of the table, and not the parameters of an
  // operator such as the axes of a sum.
  const std::vector<int32_t>& constants = program->integer_constants();
  EXPECT_TRUE(std::is_sorted(constants.begin(), constants.end()));
  EXPECT_EQ(std::adjacent_find(constants.begin(), constants.end()),
            constants.end());
  EXPECT_THAT(constants, testing::IsSupersetOf({-1, 0, 1, 64, 900, 1000}));
  EXPECT_THAT(constants, testing::Not(testing::Contains(2)));
}

TEST(EmbedderProgramTest, ComputesATinyTextEmbedder) {
  const TinyTable table;
  std::vector<std::vector<int>> tokens;
  for (int token = 0; token < table.rows; ++token) {
    tokens.push_back({token});
  }
  ExpectTheStockLookupsEmbeddings(BuildTinyTextEmbedder(table), tokens);

  // A negative id is row 0; an id beyond the table is left to the stock
  // lookup, which fails.
  const std::vector<uint8_t> bytes = BuildTinyTextEmbedder(table);
  Interpreter interpreter(bytes);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbedderProgram> program,
                       EmbedderProgram::Create(interpreter.model()));
  std::vector<float> row_0(program->num_floats());
  std::vector<float> output(program->num_floats());
  ASSERT_TRUE(program->Run({0}, absl::MakeSpan(row_0)));
  ASSERT_TRUE(program->Run({-5}, absl::MakeSpan(output)));
  EXPECT_EQ(output, row_0);
  EXPECT_FALSE(program->Run({table.rows}, absl::MakeSpan(output)));
  EXPECT_FALSE(interpreter.Run({{table.rows}}).has_value());
}

TEST(EmbedderProgramTest, ComputesATinyTextEmbedderOfInt8Rows) {
  constexpr int32_t kRows = 64;
  std::vector<std::vector<int>> tokens;
  for (int token = 0; token < kRows; ++token) {
    tokens.push_back({token});
  }
  ExpectTheStockLookupsEmbeddings(BuildTinyRowScaledTextEmbedder(kRows),
                                  tokens);

  // A negative id is row 0, and an id beyond the table is left to the stock
  // lookup, as with the other tables.
  const std::vector<uint8_t> bytes = BuildTinyRowScaledTextEmbedder(kRows);
  Interpreter interpreter(bytes);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbedderProgram> program,
                       EmbedderProgram::Create(interpreter.model()));
  EXPECT_FALSE(program->blocks_split_bytes());
  std::vector<float> row_0(program->num_floats());
  std::vector<float> output(program->num_floats());
  ASSERT_TRUE(program->Run({0}, absl::MakeSpan(row_0)));
  ASSERT_TRUE(program->Run({-5}, absl::MakeSpan(output)));
  EXPECT_EQ(output, row_0);
  EXPECT_FALSE(program->Run({kRows}, absl::MakeSpan(output)));
}

TEST(EmbedderProgramTest, GivesTheRowIdsOfAWindow) {
  Interpreter ids(BuildTinyWindowedEmbedder({.output_row_ids = true}));
  Interpreter embedder(BuildTinyWindowedEmbedder());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbedderProgram> program,
                       EmbedderProgram::Create(embedder.model()));
  ASSERT_EQ(program->num_rows(), 2);
  for (const std::vector<int32_t>& window :
       {std::vector<int32_t>{-1, -1, 0}, std::vector<int32_t>{3, 1, 4},
        std::vector<int32_t>{-1, 5, 5}}) {
    std::vector<int32_t> row_ids(2);
    ASSERT_TRUE(program->RunRowIds(window, absl::MakeSpan(row_ids)));
    EXPECT_EQ(row_ids, ids.RunIntegers({window}));
  }
}

TEST(EmbedderProgramTest, ReadsATableThatTheModelKeepsOutOfMemory) {
  // A model whose table and scales have no bytes, as when the model's file
  // holds them in a section of their own, and the same model with the bytes.
  const TinyTable tiny;
  const auto build = [&](bool with_bytes) {
    EmbedderGraph graph;
    const int table =
        graph.Table(tiny.rows, tiny.columns, tiny.bits, tiny.block,
                    with_bytes ? tiny.Values() : std::vector<uint8_t>(),
                    with_bytes ? tiny.Scales() : std::vector<uint16_t>());
    return FinishLookup(graph, table, 3, tiny.columns);
  };
  Interpreter without_bytes(build(/*with_bytes=*/false));
  EXPECT_THAT(EmbedderProgram::Create(without_bytes.model()),
              StatusIs(absl::StatusCode::kUnimplemented,
                       testing::HasSubstr("not at hand")));

  const std::vector<uint8_t> values = tiny.Values();
  const std::vector<uint16_t> scales = tiny.Scales();
  int asked = 0;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<EmbedderProgram> program,
      EmbedderProgram::Create(without_bytes.model(), [&](LiteRtTensor tensor) {
        ++asked;
        LiteRtRankedTensorType type;
        EXPECT_EQ(LiteRtGetRankedTensorType(tensor, &type), kLiteRtStatusOk);
        if (type.element_type == kLiteRtElementTypeFloat16) {
          return absl::MakeConstSpan(
              reinterpret_cast<const uint8_t*>(scales.data()),
              scales.size() * sizeof(uint16_t));
        }
        return absl::MakeConstSpan(values);
      }));
  EXPECT_EQ(asked, 2);
  std::vector<float> output(program->num_floats());
  ASSERT_TRUE(program->Run({5, 0, 63}, absl::MakeSpan(output)));
  Interpreter with_bytes(build(/*with_bytes=*/true));
  const std::optional<std::vector<uint8_t>> expected =
      with_bytes.Run({{5, 0, 63}});
  ASSERT_TRUE(expected.has_value());
  EXPECT_EQ(std::memcmp(expected->data(), output.data(), expected->size()), 0);

  // Bytes of another size than the table are not its bytes.
  EXPECT_THAT(
      EmbedderProgram::Create(
          without_bytes.model(),
          [&](LiteRtTensor) { return absl::MakeConstSpan(values).subspan(1); }),
      StatusIs(absl::StatusCode::kUnimplemented));
}

// The status of the embedder program of the model `bytes`.
absl::Status EmbedderStatus(std::vector<uint8_t> bytes) {
  Interpreter interpreter(std::move(bytes));
  if (interpreter.output() == nullptr) {
    return absl::InternalError("No model.");
  }
  return EmbedderProgram::Create(interpreter.model()).status();
}

TEST(EmbedderProgramTest, RefusesEmbeddersOfAnotherStructure) {
  const TinyTable tiny;
  {
    // No lookup: a cast of the tokens.
    EmbedderGraph graph;
    const int tokens = graph.Input({1, 3});
    EXPECT_THAT(EmbedderStatus(graph.Finish(
                    graph.Plain(tflite::BuiltinOperator_CAST, {tokens}, {1, 3},
                                tflite::TensorType_FLOAT32))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("without an EMBEDDING_LOOKUP")));
  }
  {
    // An addition after the lookup.
    EmbedderGraph graph;
    const int ids = graph.Input({1});
    const int rows = graph.Lookup(ids, tiny.AddTo(graph), {1, tiny.columns});
    EXPECT_THAT(EmbedderStatus(graph.Finish(graph.Arithmetic(
                    tflite::BuiltinOperator_ADD, rows, graph.Floats({}, {2.0f}),
                    {1, tiny.columns}, tflite::ActivationFunctionType_NONE,
                    tflite::TensorType_FLOAT32))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("after the lookup")));
  }
  {
    // An operator before the lookup that the program does not know.
    EXPECT_THAT(EmbedderStatus(
                    BuildTinyWindowedEmbedder({.with_unknown_operator = true})),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("the operator of code")));
  }
  {
    // Float tokens.
    EmbedderGraph graph;
    const int tokens = graph.Input({1}, tflite::TensorType_FLOAT32);
    EXPECT_THAT(EmbedderStatus(graph.Finish(
                    graph.Plain(tflite::BuiltinOperator_ABS, {tokens}, {1},
                                tflite::TensorType_FLOAT32))),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
  {
    // Two inputs.
    EmbedderGraph graph;
    const int ids = graph.Input({1});
    graph.Input({1});
    EXPECT_THAT(EmbedderStatus(graph.Finish(
                    graph.Lookup(ids, tiny.AddTo(graph), {1, tiny.columns}))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("several inputs")));
  }
}

// A tiny text embedder whose rows are multiplied by `factor`: before the
// reshape of the rows or after it, with the rows as the first operand or as
// the second.
std::vector<uint8_t> BuildScaledTextEmbedder(
    const TinyTable& table, const std::vector<float>& factor,
    bool after_the_reshape = false, bool rows_first = true,
    tflite::ActivationFunctionType activation =
        tflite::ActivationFunctionType_NONE,
    int num_multiplications = 1) {
  EmbedderGraph graph;
  const int tokens = graph.Input({1, 1});
  const int row_id =
      graph.Reshape(graph.Plain(tflite::BuiltinOperator_MAXIMUM,
                                {tokens, graph.Int32s({1, 1}, {0})}, {1, 1}),
                    {1});
  int rows = graph.Lookup(row_id, table.AddTo(graph), {1, table.columns});
  const int constant =
      factor.size() == 1
          ? graph.Floats({}, factor)
          : graph.Floats({static_cast<int32_t>(factor.size())}, factor);
  const auto multiply = [&](int input, std::vector<int32_t> shape) {
    for (int i = 0; i < num_multiplications; ++i) {
      input = graph.Arithmetic(tflite::BuiltinOperator_MUL,
                               rows_first ? input : constant,
                               rows_first ? constant : input, shape, activation,
                               tflite::TensorType_FLOAT32);
    }
    return input;
  };
  if (!after_the_reshape) {
    rows = multiply(rows, {1, table.columns});
  }
  rows = graph.Reshape(rows, {1, 1, table.columns}, tflite::TensorType_FLOAT32);
  if (after_the_reshape) {
    rows = multiply(rows, {1, 1, table.columns});
  }
  return graph.Finish(rows);
}

TEST(EmbedderProgramTest, MultipliesTheRowsByAConstant) {
  // Scales of 1 to 4, so that no product is near the ends of the floats.
  const TinyTable table{.small_integers = true};
  std::vector<std::vector<int>> tokens;
  for (int token = 0; token < table.rows; ++token) {
    tokens.push_back({token});
  }
  for (const float factor : {2.0f, 50.596443f, -0.37f, 1e-10f, 3e20f}) {
    for (const bool after_the_reshape : {false, true}) {
      for (const bool rows_first : {false, true}) {
        SCOPED_TRACE(absl::StrCat(
            "By ", factor, after_the_reshape ? " after" : " before",
            " the reshape, the rows ", rows_first ? "first" : "second"));
        ExpectTheStockLookupsEmbeddings(
            BuildScaledTextEmbedder(table, {factor}, after_the_reshape,
                                    rows_first),
            tokens);
      }
    }
  }
}

TEST(EmbedderProgramTest, LeavesAProductThatKernelsDisagreeOnToTheInterpreter) {
  // Scales of many magnitudes. With the smallest normal float as the factor,
  // a float of the table below 1 gives a subnormal product. With a large
  // factor, a float of the table above 2 gives an infinity. The program
  // computes the rows that have no such product, and those bit for bit.
  const TinyTable table;
  for (const float factor : {FLT_MIN, 2e38f}) {
    SCOPED_TRACE(absl::StrCat("By ", factor));
    Interpreter interpreter(BuildScaledTextEmbedder(table, {factor}));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbedderProgram> program,
                         EmbedderProgram::Create(interpreter.model()));
    Interpreter unscaled_interpreter(BuildTinyTextEmbedder(table));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbedderProgram> unscaled,
                         EmbedderProgram::Create(unscaled_interpreter.model()));
    int num_computed = 0;
    int num_left = 0;
    for (int token = 0; token < table.rows; ++token) {
      std::vector<float> row(unscaled->num_floats());
      ASSERT_TRUE(unscaled->Run({token}, absl::MakeSpan(row)));
      bool every_product_is_normal_or_a_zero_of_the_table = true;
      for (const float value : row) {
        const float size = std::fabs(value * factor);
        every_product_is_normal_or_a_zero_of_the_table &=
            (size > FLT_MIN && size <= FLT_MAX) || value == 0.0f;
      }
      std::vector<float> output(program->num_floats(), -1.0f);
      const bool computed = program->Run({token}, absl::MakeSpan(output));
      EXPECT_EQ(computed, every_product_is_normal_or_a_zero_of_the_table)
          << "The token " << token;
      if (!computed) {
        ++num_left;
        continue;
      }
      ++num_computed;
      const std::optional<std::vector<uint8_t>> expected =
          interpreter.Run({{token}});
      ASSERT_TRUE(expected.has_value());
      ASSERT_EQ(expected->size(), output.size() * sizeof(float));
      EXPECT_EQ(std::memcmp(expected->data(), output.data(), expected->size()),
                0)
          << "The token " << token;
    }
    EXPECT_GT(num_computed, 0);
    EXPECT_GT(num_left, 0);
  }
}

#if defined(__x86_64__) || defined(_M_X64)

// While it lives, the calling thread computes as the threads of XNNPACK's
// pool do: a subnormal result becomes zero (FTZ of MXCSR), and a subnormal
// operand counts as zero (DAZ).
class ScopedFlushToZero {
 public:
  ScopedFlushToZero() : before_(_mm_getcsr()) { _mm_setcsr(before_ | 0x8040); }
  ~ScopedFlushToZero() { _mm_setcsr(before_); }
  ScopedFlushToZero(const ScopedFlushToZero&) = delete;
  ScopedFlushToZero& operator=(const ScopedFlushToZero&) = delete;

 private:
  const unsigned int before_;
};

// Whether the calling thread computes so now, measured with operands that
// the compiler does not know: the half of FLT_MIN is then zero, and so is a
// product of the smallest subnormal number.
bool ThreadFlushesToZero() {
  volatile float smallest_normal = FLT_MIN;
  volatile float half = 0.5f;
  volatile float smallest = FloatOfBits(0x00000001);
  volatile float large = 1e30f;
  const float result = smallest_normal * half;
  const float of_operand = smallest * large;
  uint32_t result_bits;
  uint32_t of_operand_bits;
  std::memcpy(&result_bits, &result, sizeof(result_bits));
  std::memcpy(&of_operand_bits, &of_operand, sizeof(of_operand_bits));
  return result_bits == 0 && of_operand_bits == 0;
}

TEST(EmbedderProgramTest, DoesTheSameOnAThreadThatFlushesToZero) {
  // The threads of XNNPACK's pool flush to zero, and a caller of the lookup
  // may do so as well. Neither what the program leaves to the interpreter nor
  // the floats that it gives may depend on that. A comparison of floats does:
  // on such a thread a subnormal scale is equal to zero.
  struct Embedder {
    std::string name;
    std::vector<uint8_t> bytes;
    int32_t num_inputs;
    // Whether the program leaves some of the inputs to the interpreter.
    bool leaves_some;
  };
  const TinyTable table;
  const std::vector<ScaledRow> rows = RowsWithScalesOfEveryKind();
  const std::vector<Embedder> embedders = {
      {"INT8 rows with scales of every kind", BuildLookupOfScaledRows(rows),
       static_cast<int32_t>(rows.size()), true},
      {"INT4 rows times FLT_MIN", BuildScaledTextEmbedder(table, {FLT_MIN}),
       table.rows, true},
      {"INT4 rows times 2e38", BuildScaledTextEmbedder(table, {2e38f}),
       table.rows, true},
      {"INT4 rows", BuildTinyTextEmbedder(table), table.rows, false},
  };
  ASSERT_FALSE(ThreadFlushesToZero());
  for (const Embedder& embedder : embedders) {
    SCOPED_TRACE(embedder.name);
    Interpreter interpreter(embedder.bytes);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbedderProgram> program,
                         EmbedderProgram::Create(interpreter.model()));
    int num_computed = 0;
    int num_left = 0;
    for (int32_t input = 0; input < embedder.num_inputs; ++input) {
      SCOPED_TRACE(absl::StrCat("The input ", input));
      std::vector<float> as_usual(program->num_floats(), -1.0f);
      std::vector<float> flushing(program->num_floats(), -2.0f);
      const bool computed = program->Run({input}, absl::MakeSpan(as_usual));
      bool computed_flushing = false;
      {
        const ScopedFlushToZero flush;
        ASSERT_TRUE(ThreadFlushesToZero());
        computed_flushing = program->Run({input}, absl::MakeSpan(flushing));
      }
      ASSERT_FALSE(ThreadFlushesToZero());
      EXPECT_EQ(computed_flushing, computed);
      if (computed && computed_flushing) {
        EXPECT_EQ(std::memcmp(as_usual.data(), flushing.data(),
                              as_usual.size() * sizeof(float)),
                  0);
      }
      ++(computed ? num_computed : num_left);
    }
    EXPECT_GT(num_computed, 0);
    EXPECT_EQ(num_left > 0, embedder.leaves_some);
  }
}

#endif  // defined(__x86_64__) || defined(_M_X64)

TEST(EmbedderProgramTest, RefusesOtherMultiplicationsOfTheRows) {
  const TinyTable table{.small_integers = true};
  // A fused activation.
  EXPECT_THAT(EmbedderStatus(BuildScaledTextEmbedder(
                  table, {2.0f}, /*after_the_reshape=*/false,
                  /*rows_first=*/true, tflite::ActivationFunctionType_RELU)),
              StatusIs(absl::StatusCode::kUnimplemented,
                       testing::HasSubstr("with a fused activation")));
  // A factor for each column.
  EXPECT_THAT(EmbedderStatus(BuildScaledTextEmbedder(
                  table, std::vector<float>(table.columns, 2.0f))),
              StatusIs(absl::StatusCode::kUnimplemented,
                       testing::HasSubstr("one FLOAT32 constant")));
  // Factors with which the kernels of the interpreter differ, or may.
  for (const float factor :
       {0.0f, -0.0f, 1e-40f, std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()}) {
    SCOPED_TRACE(absl::StrCat("By ", factor));
    EXPECT_THAT(EmbedderStatus(BuildScaledTextEmbedder(table, {factor})),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("by zero, by a subnormal number")));
  }
  // Two multiplications.
  EXPECT_THAT(
      EmbedderStatus(BuildScaledTextEmbedder(
          table, {2.0f}, /*after_the_reshape=*/false, /*rows_first=*/true,
          tflite::ActivationFunctionType_NONE, /*num_multiplications=*/2)),
      StatusIs(absl::StatusCode::kUnimplemented,
               testing::HasSubstr("after the lookup")));
}

TEST(EmbedderProgramTest, RefusesTablesOfAnotherKind) {
  const TinyTable tiny;
  {
    // A float table.
    EmbedderGraph graph;
    const int ids = graph.Input({1});
    const int table = graph.Floats({4, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
    EXPECT_THAT(EmbedderStatus(graph.Finish(graph.Lookup(ids, table, {1, 2}))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("INT4 or INT2")));
  }
  {
    // Blocks that are not runs of the columns: 8 columns in blocks of 3.
    EmbedderGraph graph;
    const int ids = graph.Input({1});
    const int table = graph.Table(
        4, 8, /*bits=*/4, /*block=*/3, std::vector<uint8_t>(16, 0x21),
        std::vector<uint16_t>(8, 0x3c00), /*block_size_only=*/true);
    EXPECT_THAT(EmbedderStatus(graph.Finish(graph.Lookup(ids, table, {1, 8}))),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
  {
    // Zero points, even if they are all 0.
    EmbedderGraph graph;
    const int ids = graph.Input({1});
    const int table = graph.Table(
        tiny.rows, tiny.columns, tiny.bits, tiny.block, tiny.Values(),
        tiny.Scales(), /*block_size_only=*/false, /*with_zero_points=*/true);
    EXPECT_THAT(EmbedderStatus(
                    graph.Finish(graph.Lookup(ids, table, {1, tiny.columns}))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("zero points")));
  }
  {
    // INT4 values without scales.
    EmbedderGraph graph;
    const int ids = graph.Input({1});
    const int table = graph.Int4s({4, 8}, std::vector<uint8_t>(16, 0x21));
    EXPECT_THAT(EmbedderStatus(graph.Finish(graph.Lookup(ids, table, {1, 8}))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("a scale per block")));
  }
  {
    // Rows that do not end with a byte: three INT4 columns.
    EmbedderGraph graph;
    const int ids = graph.Input({1});
    const int table = graph.Table(4, 3, /*bits=*/4, /*block=*/3,
                                  std::vector<uint8_t>(6, 0x21),
                                  std::vector<uint16_t>(4, 0x3c00));
    EXPECT_THAT(EmbedderStatus(graph.Finish(graph.Lookup(ids, table, {1, 3}))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("whole bytes")));
  }
  {
    // INT8 values with one scale for the whole table.
    EmbedderGraph graph;
    const int ids = graph.Input({1});
    const int table =
        graph.RowScaledTable(4, 2, std::vector<int8_t>(8, 3), {0.5f});
    EXPECT_THAT(EmbedderStatus(graph.Finish(graph.Lookup(ids, table, {1, 2}))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("a scale per row")));
  }
  {
    // INT8 values with a zero point that is not 0. The interpreter looks at
    // the first zero point alone.
    EmbedderGraph graph;
    const int ids = graph.Input({1});
    const int table = graph.RowScaledTable(4, 2, std::vector<int8_t>(8, 3),
                                           {0.5f, 0.25f, 2.0f, 1.0f},
                                           /*zero_points=*/{0, 0, 1, 0});
    EXPECT_THAT(EmbedderStatus(graph.Finish(graph.Lookup(ids, table, {1, 2}))),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("zero point")));
  }
  {
    // INT8 values with a scale for each column. The interpreter does not
    // take such a table, so the program is asked without it.
    EmbedderGraph graph;
    const int ids = graph.Input({1});
    const int table = graph.RowScaledTable(
        2, 2, std::vector<int8_t>(4, 3), {0.5f, 0.25f}, /*zero_points=*/{},
        /*external=*/false, /*quantized_dimension=*/1);
    const std::vector<uint8_t> bytes =
        graph.Finish(graph.Lookup(ids, table, {1, 2}));
    LITERT_ASSERT_OK_AND_ASSIGN(
        Model model, Model::CreateFromBuffer(
                         BufferRef<uint8_t>(bytes.data(), bytes.size())));
    EXPECT_THAT(EmbedderProgram::Create(model).status(),
                StatusIs(absl::StatusCode::kUnimplemented,
                         testing::HasSubstr("one per row")));
  }
}

TEST(EmbedderProgramTest,
     Int4WholeByteReadMatchesScalarBitForBitForAllBytesAndScales) {
  // Every byte value 0..255 paired with every one of the 65,536 FLOAT16 scale
  // bit patterns (including -0.0, subnormals, infinities, and all NaN bits).
  constexpr int32_t kRows = 1024;
  constexpr int32_t kBlocksPerRow = 64;
  constexpr int32_t kBlock = 512;  // 256 bytes = all byte values 0..255.
  constexpr int32_t kColumns = kBlocksPerRow * kBlock;
  static_assert(kRows * kBlocksPerRow == 65536);

  std::vector<uint8_t> table_bytes(static_cast<size_t>(kRows) * kColumns / 2);
  for (size_t row = 0; row < kRows; ++row) {
    for (size_t b = 0; b < kBlocksPerRow; ++b) {
      uint8_t* dst =
          table_bytes.data() + (row * kBlocksPerRow + b) * (kBlock / 2);
      for (int byte = 0; byte < 256; ++byte) {
        dst[byte] = static_cast<uint8_t>(byte);
      }
    }
  }
  std::vector<uint16_t> scales(65536);
  for (uint32_t bits = 0; bits < 65536; ++bits) {
    scales[bits] = static_cast<uint16_t>(bits);
  }

  EmbedderGraph graph;
  const int ids = graph.Input({1});
  const int table =
      graph.Table(kRows, kColumns, /*bits=*/4, kBlock, table_bytes, scales);
  const std::vector<uint8_t> model_bytes =
      graph.Finish(graph.Lookup(ids, table, {1, kColumns}));
  LITERT_ASSERT_OK_AND_ASSIGN(Model model,
                              Model::CreateFromBuffer(BufferRef<uint8_t>(
                                  model_bytes.data(), model_bytes.size())));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbedderProgram> program,
                       EmbedderProgram::Create(model));
  EXPECT_EQ(program->num_integer_instructions(), 0);

  // Reference scalar nibble expression, matching the pre-optimization ReadRow.
  const auto scalar_nibble = [](uint8_t byte, int odd) -> int32_t {
    const int shift = odd * 4;
    return static_cast<int8_t>(static_cast<uint8_t>(byte << (4 - shift))) >> 4;
  };

  std::vector<float> actual(kColumns);
  for (int32_t row = 0; row < kRows; ++row) {
    const int32_t token = row;
    ASSERT_TRUE(program->Run({&token, 1}, absl::MakeSpan(actual)));
    for (int32_t b = 0; b < kBlocksPerRow; ++b) {
      const uint16_t scale_bits =
          static_cast<uint16_t>(row * kBlocksPerRow + b);
      const float scale = tflite::half::from_bits(scale_bits);
      const float* block_out = actual.data() + b * kBlock;
      for (int byte = 0; byte < 256; ++byte) {
        for (int odd = 0; odd < 2; ++odd) {
          const float expected =
              scale * (static_cast<float>(
                           scalar_nibble(static_cast<uint8_t>(byte), odd)) -
                       0.0f);
          uint32_t actual_bits = 0;
          uint32_t expected_bits = 0;
          std::memcpy(&actual_bits, &block_out[2 * byte + odd],
                      sizeof(actual_bits));
          std::memcpy(&expected_bits, &expected, sizeof(expected_bits));
          ASSERT_EQ(actual_bits, expected_bits)
              << "scale_bits=0x" << std::hex << scale_bits << " byte=0x" << byte
              << " odd=" << std::dec << odd;
        }
      }
    }
  }
}

TEST(EmbedderProgramTest, ReportsIntegerInstructionCount) {
  // 1 integer instruction (MAXIMUM) for the tiny text embedder.
  {
    Interpreter interpreter(BuildTinyTextEmbedder());
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbedderProgram> program,
                         EmbedderProgram::Create(interpreter.model()));
    EXPECT_EQ(program->num_integer_instructions(), 1);
  }
  // Many integer instructions for the tiny windowed embedder.
  {
    Interpreter interpreter(BuildTinyWindowedEmbedder());
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<EmbedderProgram> program,
                         EmbedderProgram::Create(interpreter.model()));
    EXPECT_GT(program->num_integer_instructions(), 16);
  }
}

}  // namespace
}  // namespace litert::lm::nvidia
