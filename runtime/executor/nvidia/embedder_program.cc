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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/c/litert_model.h"  // from @litert
#include "litert/c/litert_model_types.h"  // from @litert
#include "litert/c/litert_op_code.h"  // from @litert
#include "litert/c/litert_op_options.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "tflite/types/half.h"  // from @litert

namespace litert::lm::nvidia {
namespace {

// More integers than the operators of any embedder compute: a bound on what
// a graph can ask the program to hold. (A table is not held, and has none.)
constexpr size_t kMaxValues = size_t{1} << 24;
// The constants of at most this many elements are listed by `constants()`.
constexpr size_t kMaxListedConstantElements = 64;

// More parameters than an operator has.
constexpr size_t kMaxParameters = 64;

absl::Status NotComputed(absl::string_view what) {
  return absl::UnimplementedError(
      absl::StrCat("The embedder program does not compute ", what, "."));
}

absl::Status Contradiction(absl::string_view what) {
  return absl::InvalidArgumentError(
      absl::StrCat("The embedder's graph has ", what, "."));
}

absl::Status Unreadable(absl::string_view what) {
  return absl::InternalError(
      absl::StrCat("The embedder's ", what, " cannot be read."));
}

// The element type and the static shape of a tensor.
struct TensorInfo {
  LiteRtElementType type = kLiteRtElementTypeNone;
  std::vector<int32_t> dims;
  size_t size = 1;
};

size_t NumElements(const std::vector<int32_t>& dims) {
  size_t size = 1;
  for (const int32_t dim : dims) {
    size *= static_cast<size_t>(dim);
  }
  return size;
}

absl::StatusOr<TensorInfo> InfoOf(LiteRtTensor tensor) {
  LiteRtTensorTypeId type_id;
  if (LiteRtGetTensorTypeId(tensor, &type_id) != kLiteRtStatusOk) {
    return Unreadable("tensor types");
  }
  if (type_id != kLiteRtRankedTensorType) {
    return NotComputed("a tensor without a rank");
  }
  LiteRtRankedTensorType type;
  if (LiteRtGetRankedTensorType(tensor, &type) != kLiteRtStatusOk) {
    return Unreadable("tensor types");
  }
  TensorInfo info;
  info.type = type.element_type;
  for (uint32_t i = 0; i < type.layout.rank; ++i) {
    const int32_t dim = type.layout.dimensions[i];
    if (dim <= 0) {
      return NotComputed("a tensor with an empty or unknown dimension");
    }
    info.dims.push_back(dim);
    if (info.size >
        std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
      return NotComputed("a tensor of that size");
    }
    info.size *= static_cast<size_t>(dim);
  }
  return info;
}

// The bytes of a tensor's weights that the model holds in memory: none
// without weights.
absl::Span<const uint8_t> WeightBytes(LiteRtTensor tensor) {
  LiteRtWeights weights = nullptr;
  const void* data = nullptr;
  size_t size = 0;
  if (LiteRtGetTensorWeights(tensor, &weights) != kLiteRtStatusOk ||
      weights == nullptr ||
      LiteRtGetWeightsBytes(weights, &data, &size) != kLiteRtStatusOk ||
      data == nullptr) {
    return {};
  }
  return absl::MakeConstSpan(static_cast<const uint8_t*>(data), size);
}

// The values of a constant INT32 or INT64 tensor, an operand that an
// operator takes its parameters from.
absl::StatusOr<std::vector<int64_t>> ConstantIntegers(LiteRtTensor tensor) {
  ABSL_ASSIGN_OR_RETURN(const TensorInfo info, InfoOf(tensor));
  if (info.size > kMaxParameters) {
    return NotComputed("an operator with that many parameters");
  }
  const absl::Span<const uint8_t> bytes = WeightBytes(tensor);
  std::vector<int64_t> values(info.size);
  if (info.type == kLiteRtElementTypeInt32 &&
      bytes.size() == info.size * sizeof(int32_t)) {
    for (size_t i = 0; i < info.size; ++i) {
      int32_t value;
      std::memcpy(&value, bytes.data() + i * sizeof(value), sizeof(value));
      values[i] = value;
    }
  } else if (info.type == kLiteRtElementTypeInt64 &&
             bytes.size() == info.size * sizeof(int64_t)) {
    std::memcpy(values.data(), bytes.data(), bytes.size());
  } else {
    return NotComputed("an operator whose parameters are not constants");
  }
  return values;
}

absl::StatusOr<std::vector<LiteRtTensor>> InputsOf(LiteRtOp op) {
  LiteRtParamIndex num_inputs = 0;
  if (LiteRtGetNumOpInputs(op, &num_inputs) != kLiteRtStatusOk) {
    return Unreadable("operators");
  }
  std::vector<LiteRtTensor> inputs(num_inputs);
  for (LiteRtParamIndex i = 0; i < num_inputs; ++i) {
    if (LiteRtGetOpInput(op, i, &inputs[i]) != kLiteRtStatusOk) {
      return Unreadable("operators");
    }
  }
  return inputs;
}

absl::StatusOr<LiteRtTensor> OnlyOutputOf(LiteRtOp op) {
  LiteRtParamIndex num_outputs = 0;
  LiteRtTensor output = nullptr;
  if (LiteRtGetNumOpOutputs(op, &num_outputs) != kLiteRtStatusOk ||
      num_outputs != 1 ||
      LiteRtGetOpOutput(op, 0, &output) != kLiteRtStatusOk) {
    return Unreadable("operators");
  }
  return output;
}

absl::StatusOr<std::vector<LiteRtOp>> OpsOf(LiteRtSubgraph subgraph) {
  LiteRtParamIndex num_ops = 0;
  if (LiteRtGetNumSubgraphOps(subgraph, &num_ops) != kLiteRtStatusOk) {
    return Unreadable("operators");
  }
  std::vector<LiteRtOp> ops(num_ops);
  for (LiteRtParamIndex i = 0; i < num_ops; ++i) {
    if (LiteRtGetSubgraphOp(subgraph, i, &ops[i]) != kLiteRtStatusOk) {
      return Unreadable("operators");
    }
  }
  return ops;
}

absl::StatusOr<LiteRtOpCode> CodeOf(LiteRtOp op) {
  LiteRtOpCode code;
  if (LiteRtGetOpCode(op, &code) != kLiteRtStatusOk) {
    return Unreadable("operators");
  }
  return code;
}

// The shape that tensors of the shapes `a` and `b` broadcast to, or nullopt
// if they do not.
std::optional<std::vector<int32_t>> BroadcastShape(
    const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  std::vector<int32_t> shape(std::max(a.size(), b.size()), 1);
  for (size_t i = 0; i < shape.size(); ++i) {
    const int32_t dim_a = i < a.size() ? a[a.size() - 1 - i] : 1;
    const int32_t dim_b = i < b.size() ? b[b.size() - 1 - i] : 1;
    if (dim_a != dim_b && dim_a != 1 && dim_b != 1) {
      return std::nullopt;
    }
    shape[shape.size() - 1 - i] = std::max(dim_a, dim_b);
  }
  return shape;
}

// For each element of a tensor of the shape `to`, in its order, the index of
// the element of a tensor of the shape `from` that broadcasts to it. `from`
// broadcasts to `to`.
std::vector<uint32_t> BroadcastIndices(const std::vector<int32_t>& from,
                                       const std::vector<int32_t>& to) {
  const size_t rank = to.size();
  // The step in `from` of each dimension of `to`: 0 where `from` has one
  // element that is repeated.
  std::vector<size_t> steps(rank, 0);
  size_t step = 1;
  for (size_t i = 0; i < from.size(); ++i) {
    const size_t from_dim = from.size() - 1 - i;
    steps[rank - 1 - i] = from[from_dim] == 1 ? 0 : step;
    step *= static_cast<size_t>(from[from_dim]);
  }
  std::vector<uint32_t> indices(NumElements(to));
  std::vector<int32_t> position(rank, 0);
  for (uint32_t& index : indices) {
    size_t flat = 0;
    for (size_t d = 0; d < rank; ++d) {
      flat += static_cast<size_t>(position[d]) * steps[d];
    }
    index = static_cast<uint32_t>(flat);
    for (size_t d = rank; d-- > 0;) {
      if (++position[d] < to[d]) {
        break;
      }
      position[d] = 0;
    }
  }
  return indices;
}

bool IsIntegerOrBool(LiteRtElementType type) {
  return type == kLiteRtElementTypeInt32 || type == kLiteRtElementTypeBool;
}

}  // namespace

// Reads the operators of a subgraph into an `EmbedderIntegerProgram`.
class EmbedderIntegerProgramBuilder {
 public:
  using Kind = EmbedderIntegerProgram::Kind;
  using Operand = EmbedderIntegerProgram::Operand;
  using Instruction = EmbedderIntegerProgram::Instruction;

  absl::Status AddInputs(LiteRtSubgraph subgraph) {
    LiteRtParamIndex num_inputs = 0;
    if (LiteRtGetNumSubgraphInputs(subgraph, &num_inputs) != kLiteRtStatusOk) {
      return Unreadable("inputs");
    }
    for (LiteRtParamIndex i = 0; i < num_inputs; ++i) {
      LiteRtTensor input = nullptr;
      if (LiteRtGetSubgraphInput(subgraph, i, &input) != kLiteRtStatusOk) {
        return Unreadable("inputs");
      }
      ABSL_ASSIGN_OR_RETURN(const TensorInfo info, InfoOf(input));
      if (!IsIntegerOrBool(info.type)) {
        return NotComputed("an input that is neither INT32 nor BOOL");
      }
      ABSL_ASSIGN_OR_RETURN(const uint32_t offset, Allocate(info.size));
      values_.emplace(input,
                      Value{.offset = offset,
                            .dims = info.dims,
                            .is_bool = info.type == kLiteRtElementTypeBool});
    }
    program_.num_inputs_ = program_.values_.size();
    return absl::OkStatus();
  }

  bool Has(LiteRtTensor tensor) const { return values_.contains(tensor); }

  absl::Status AddOp(LiteRtOp op) {
    ABSL_ASSIGN_OR_RETURN(const LiteRtOpCode code, CodeOf(op));
    ABSL_ASSIGN_OR_RETURN(const std::vector<LiteRtTensor> inputs, InputsOf(op));
    ABSL_ASSIGN_OR_RETURN(const LiteRtTensor output, OnlyOutputOf(op));
    ABSL_ASSIGN_OR_RETURN(const TensorInfo output_info, InfoOf(output));
    if (!IsIntegerOrBool(output_info.type)) {
      return NotComputed("an operator whose output is neither INT32 nor BOOL");
    }
    // Before anything is worked out for the elements of the output.
    if (output_info.size > kMaxValues) {
      return NotComputed("a graph of that size");
    }
    uint32_t fused_activation = 0;
    switch (code) {
      case kLiteRtOpCodeTflAdd:
        if (LiteRtGetAddFusedActivationOption(op, &fused_activation) !=
            kLiteRtStatusOk) {
          return Unreadable("operator options");
        }
        return AddBinary(Kind::kAdd, fused_activation, inputs, output,
                         output_info);
      case kLiteRtOpCodeTflSub:
        if (LiteRtGetSubFusedActivationOption(op, &fused_activation) !=
            kLiteRtStatusOk) {
          return Unreadable("operator options");
        }
        return AddBinary(Kind::kSub, fused_activation, inputs, output,
                         output_info);
      case kLiteRtOpCodeTflMul:
        if (LiteRtGetMulFusedActivationOption(op, &fused_activation) !=
            kLiteRtStatusOk) {
          return Unreadable("operator options");
        }
        return AddBinary(Kind::kMul, fused_activation, inputs, output,
                         output_info);
      case kLiteRtOpCodeTflDiv:
        if (LiteRtGetDivFusedActivationOption(op, &fused_activation) !=
            kLiteRtStatusOk) {
          return Unreadable("operator options");
        }
        return AddBinary(Kind::kDiv, fused_activation, inputs, output,
                         output_info);
      case kLiteRtOpCodeTflFloorMod:
        return AddBinary(Kind::kFloorMod, 0, inputs, output, output_info);
      case kLiteRtOpCodeTflMaximum:
        return AddBinary(Kind::kMaximum, 0, inputs, output, output_info);
      case kLiteRtOpCodeTflEqual:
        return AddBinary(Kind::kEqual, 0, inputs, output, output_info);
      case kLiteRtOpCodeTflNotEqual:
        return AddBinary(Kind::kNotEqual, 0, inputs, output, output_info);
      case kLiteRtOpCodeTflLess:
        return AddBinary(Kind::kLess, 0, inputs, output, output_info);
      case kLiteRtOpCodeTflLogicalAnd:
        return AddBinary(Kind::kLogicalAnd, 0, inputs, output, output_info);
      case kLiteRtOpCodeTflSign:
        return AddSign(inputs, output, output_info);
      case kLiteRtOpCodeTflSelect:
        return AddSelect(/*broadcasts=*/false, inputs, output, output_info);
      case kLiteRtOpCodeTflSelectV2:
        return AddSelect(/*broadcasts=*/true, inputs, output, output_info);
      case kLiteRtOpCodeTflReshape:
        return AddReshape(inputs, output, output_info);
      case kLiteRtOpCodeTflSlice:
        return AddSlice(inputs, output, output_info);
      case kLiteRtOpCodeTflConcatenation:
        return AddConcatenation(op, inputs, output, output_info);
      case kLiteRtOpCodeTflSum:
        return AddSum(op, inputs, output, output_info);
      default:
        return NotComputed(
            absl::StrCat("the operator of code ", static_cast<int>(code)));
    }
  }

  absl::StatusOr<EmbedderIntegerProgram> Finish(LiteRtTensor output) {
    ABSL_ASSIGN_OR_RETURN(const Value* value, ValueOf(output));
    program_.output_ = value->offset;
    program_.num_outputs_ = NumElements(value->dims);
    ABSL_RETURN_IF_ERROR(VerifyBounds());
    return std::move(program_);
  }

 private:
  // Verifies once that every offset and index used by `Run()` is in bounds,
  // and collapses single-element indexed operands to direct scalar offsets.
  absl::Status VerifyBounds() {
    const size_t values_size = program_.values_.size();
    const size_t indices_size = program_.indices_.size();
    if (program_.num_inputs_ > values_size || program_.output_ > values_size ||
        program_.num_outputs_ > values_size - program_.output_) {
      return Contradiction("program input or output outside values");
    }
    for (const uint32_t index : program_.indices_) {
      if (index >= values_size) {
        return Contradiction("index table entry outside values");
      }
    }
    const auto verify_operand = [&](Operand& operand,
                                    uint32_t count) -> absl::Status {
      if (operand.table >= 0) {
        const size_t table = static_cast<size_t>(operand.table);
        if (table > indices_size || count > indices_size - table) {
          return Contradiction("operand index table outside indices");
        }
        if (count == 1) {
          operand.base = program_.indices_[table];
          operand.step = 0;
          operand.table = -1;
        }
        return absl::OkStatus();
      }
      if (operand.step > 1 || operand.base >= values_size ||
          (operand.step == 1 && count > values_size - operand.base)) {
        return Contradiction("operand offset outside values");
      }
      return absl::OkStatus();
    };
    for (Instruction& instruction : program_.instructions_) {
      const uint32_t count = instruction.count;
      if (count == 0 || instruction.out > values_size ||
          count > values_size - instruction.out) {
        return Contradiction("instruction output outside values");
      }
      switch (instruction.kind) {
        case Kind::kSign:
          ABSL_RETURN_IF_ERROR(verify_operand(instruction.a, count));
          break;
        case Kind::kGather:
          if (instruction.a.table < 0) {
            return Contradiction("GATHER operand without index table");
          }
          ABSL_RETURN_IF_ERROR(verify_operand(instruction.a, count));
          break;
        case Kind::kAdd:
        case Kind::kSub:
        case Kind::kMul:
        case Kind::kDiv:
        case Kind::kFloorMod:
        case Kind::kMaximum:
        case Kind::kEqual:
        case Kind::kNotEqual:
        case Kind::kLess:
        case Kind::kLogicalAnd:
          ABSL_RETURN_IF_ERROR(verify_operand(instruction.a, count));
          ABSL_RETURN_IF_ERROR(verify_operand(instruction.b, count));
          break;
        case Kind::kSelect:
          ABSL_RETURN_IF_ERROR(verify_operand(instruction.a, count));
          ABSL_RETURN_IF_ERROR(verify_operand(instruction.b, count));
          ABSL_RETURN_IF_ERROR(verify_operand(instruction.c, count));
          break;
        case Kind::kSum:
          if (instruction.num_summed == 0 || instruction.a.table >= 0 ||
              instruction.a.step != 1 || instruction.a.base > values_size ||
              instruction.num_summed > values_size - instruction.a.base ||
              instruction.b.table < 0 ||
              static_cast<size_t>(instruction.b.table) > indices_size ||
              instruction.num_summed >
                  indices_size - static_cast<size_t>(instruction.b.table)) {
            return Contradiction("SUM operands outside bounds");
          }
          break;
      }
    }
    return absl::OkStatus();
  }
  // A tensor whose elements are in the program's values from `offset`.
  struct Value {
    uint32_t offset = 0;
    std::vector<int32_t> dims;
    bool is_bool = false;
  };

  absl::StatusOr<uint32_t> Allocate(size_t size) {
    if (size > kMaxValues - program_.values_.size()) {
      return NotComputed("a graph of that size");
    }
    const uint32_t offset = static_cast<uint32_t>(program_.values_.size());
    program_.values_.resize(program_.values_.size() + size, 0);
    return offset;
  }

  // The value of `tensor`: what an input or an earlier operator gives, or a
  // constant, whose elements are copied into the program.
  absl::StatusOr<const Value*> ValueOf(LiteRtTensor tensor) {
    if (const auto it = values_.find(tensor); it != values_.end()) {
      return &it->second;
    }
    ABSL_ASSIGN_OR_RETURN(const TensorInfo info, InfoOf(tensor));
    const absl::Span<const uint8_t> bytes = WeightBytes(tensor);
    if (bytes.empty()) {
      return NotComputed("an operand that no earlier operator gives");
    }
    const bool is_bool = info.type == kLiteRtElementTypeBool;
    if (!IsIntegerOrBool(info.type) ||
        bytes.size() != info.size * (is_bool ? 1 : sizeof(int32_t))) {
      return NotComputed("a constant that is neither INT32 nor BOOL");
    }
    ABSL_ASSIGN_OR_RETURN(const uint32_t offset, Allocate(info.size));
    int32_t* values = program_.values_.data() + offset;
    if (is_bool) {
      for (size_t i = 0; i < info.size; ++i) {
        values[i] = bytes[i] != 0 ? 1 : 0;
      }
    } else {
      std::memcpy(values, bytes.data(), bytes.size());
      if (info.size <= kMaxListedConstantElements) {
        std::vector<int32_t>& constants = program_.constants_;
        constants.insert(constants.end(), values, values + info.size);
        std::sort(constants.begin(), constants.end());
        constants.erase(std::unique(constants.begin(), constants.end()),
                        constants.end());
      }
    }
    return &values_
                .emplace(tensor, Value{.offset = offset,
                                       .dims = info.dims,
                                       .is_bool = is_bool})
                .first->second;
  }

  // The operand that reads `value` for the elements of an output of the
  // shape `to`, which the shape of `value` broadcasts to.
  absl::StatusOr<Operand> OperandOf(const Value& value,
                                    const std::vector<int32_t>& to) {
    const size_t size = NumElements(value.dims);
    if (size == 1) {
      return Operand{.base = value.offset, .step = 0};
    }
    if (size == NumElements(to)) {
      return Operand{.base = value.offset, .step = 1};
    }
    std::vector<uint32_t> indices = BroadcastIndices(value.dims, to);
    for (uint32_t& index : indices) {
      index += value.offset;
    }
    return TableOf(indices);
  }

  // An operand that reads the values at `indices`. The program holds no more
  // indices than values.
  absl::StatusOr<Operand> TableOf(const std::vector<uint32_t>& indices) {
    if (indices.size() > kMaxValues - program_.indices_.size()) {
      return NotComputed("a graph of that size");
    }
    Operand operand;
    operand.table = static_cast<int32_t>(program_.indices_.size());
    program_.indices_.insert(program_.indices_.end(), indices.begin(),
                             indices.end());
    return operand;
  }

  // Adds the output of an instruction: `output` gets a value of the shape and
  // the type of `info`.
  absl::StatusOr<uint32_t> AddOutput(LiteRtTensor output,
                                     const TensorInfo& info) {
    ABSL_ASSIGN_OR_RETURN(const uint32_t offset, Allocate(info.size));
    values_.insert_or_assign(
        output, Value{.offset = offset,
                      .dims = info.dims,
                      .is_bool = info.type == kLiteRtElementTypeBool});
    return offset;
  }

  absl::Status AddBinary(Kind kind, uint32_t fused_activation,
                         const std::vector<LiteRtTensor>& inputs,
                         LiteRtTensor output, const TensorInfo& output_info) {
    if (inputs.size() != 2) {
      return Contradiction("a binary operator without two operands");
    }
    if (fused_activation != 0) {
      return NotComputed("an operator with a fused activation");
    }
    ABSL_ASSIGN_OR_RETURN(const Value* a_value, ValueOf(inputs[0]));
    // A constant may have moved the values: copies, not pointers.
    const Value a = *a_value;
    ABSL_ASSIGN_OR_RETURN(const Value* b_value, ValueOf(inputs[1]));
    const Value b = *b_value;
    bool operands_are_bool = false;
    bool output_is_bool = false;
    switch (kind) {
      case Kind::kEqual:
      case Kind::kNotEqual:
        // Equality of BOOLs is that of 0 and 1.
        operands_are_bool = a.is_bool;
        output_is_bool = true;
        break;
      case Kind::kLess:
        output_is_bool = true;
        break;
      case Kind::kLogicalAnd:
        operands_are_bool = true;
        output_is_bool = true;
        break;
      default:
        break;
    }
    if (a.is_bool != operands_are_bool || b.is_bool != operands_are_bool ||
        (output_info.type == kLiteRtElementTypeBool) != output_is_bool) {
      return NotComputed("a binary operator with these element types");
    }
    const std::optional<std::vector<int32_t>> shape =
        BroadcastShape(a.dims, b.dims);
    if (!shape.has_value() || *shape != output_info.dims) {
      return Contradiction(
          "a binary operator whose shapes do not broadcast "
          "to its output");
    }
    Instruction instruction{.kind = kind};
    instruction.count = static_cast<uint32_t>(output_info.size);
    ABSL_ASSIGN_OR_RETURN(instruction.a, OperandOf(a, output_info.dims));
    ABSL_ASSIGN_OR_RETURN(instruction.b, OperandOf(b, output_info.dims));
    ABSL_ASSIGN_OR_RETURN(instruction.out, AddOutput(output, output_info));
    program_.instructions_.push_back(instruction);
    return absl::OkStatus();
  }

  absl::Status AddSign(const std::vector<LiteRtTensor>& inputs,
                       LiteRtTensor output, const TensorInfo& output_info) {
    if (inputs.size() != 1) {
      return Contradiction("a SIGN without one operand");
    }
    ABSL_ASSIGN_OR_RETURN(const Value* value, ValueOf(inputs[0]));
    const Value a = *value;
    if (a.is_bool || output_info.type != kLiteRtElementTypeInt32) {
      return NotComputed("a SIGN of another element type than INT32");
    }
    if (a.dims != output_info.dims) {
      return Contradiction("a SIGN that changes the shape");
    }
    Instruction instruction{.kind = Kind::kSign};
    instruction.count = static_cast<uint32_t>(output_info.size);
    ABSL_ASSIGN_OR_RETURN(instruction.a, OperandOf(a, output_info.dims));
    ABSL_ASSIGN_OR_RETURN(instruction.out, AddOutput(output, output_info));
    program_.instructions_.push_back(instruction);
    return absl::OkStatus();
  }

  absl::Status AddSelect(bool broadcasts,
                         const std::vector<LiteRtTensor>& inputs,
                         LiteRtTensor output, const TensorInfo& output_info) {
    if (inputs.size() != 3) {
      return Contradiction("a SELECT without three operands");
    }
    ABSL_ASSIGN_OR_RETURN(const Value* condition_value, ValueOf(inputs[0]));
    const Value condition = *condition_value;
    ABSL_ASSIGN_OR_RETURN(const Value* x_value, ValueOf(inputs[1]));
    const Value x = *x_value;
    ABSL_ASSIGN_OR_RETURN(const Value* y_value, ValueOf(inputs[2]));
    const Value y = *y_value;
    if (!condition.is_bool || x.is_bool != y.is_bool ||
        (output_info.type == kLiteRtElementTypeBool) != x.is_bool) {
      return NotComputed("a SELECT with these element types");
    }
    Instruction instruction{.kind = Kind::kSelect};
    instruction.count = static_cast<uint32_t>(output_info.size);
    const size_t condition_size = NumElements(condition.dims);
    if (broadcasts) {
      // SELECT_V2: the three operands broadcast.
      std::optional<std::vector<int32_t>> shape =
          BroadcastShape(condition.dims, x.dims);
      if (shape.has_value()) {
        shape = BroadcastShape(*shape, y.dims);
      }
      if (!shape.has_value() || *shape != output_info.dims) {
        return Contradiction(
            "a SELECT_V2 whose shapes do not broadcast to "
            "its output");
      }
      ABSL_ASSIGN_OR_RETURN(instruction.a,
                            OperandOf(condition, output_info.dims));
      ABSL_ASSIGN_OR_RETURN(instruction.b, OperandOf(x, output_info.dims));
      ABSL_ASSIGN_OR_RETURN(instruction.c, OperandOf(y, output_info.dims));
    } else if (condition_size == 1 && NumElements(x.dims) == 1 &&
               NumElements(y.dims) == 1 && output_info.size == 1) {
      // SELECT of single elements keeps the shape of its output.
      ABSL_ASSIGN_OR_RETURN(instruction.a,
                            OperandOf(condition, output_info.dims));
      ABSL_ASSIGN_OR_RETURN(instruction.b, OperandOf(x, output_info.dims));
      ABSL_ASSIGN_OR_RETURN(instruction.c, OperandOf(y, output_info.dims));
    } else {
      // SELECT: operands of one shape, or a condition that is a scalar or has
      // one element for each element of the first dimension.
      if (x.dims != y.dims || x.dims != output_info.dims) {
        return Contradiction("a SELECT whose values differ in shape");
      }
      ABSL_ASSIGN_OR_RETURN(instruction.b, OperandOf(x, output_info.dims));
      ABSL_ASSIGN_OR_RETURN(instruction.c, OperandOf(y, output_info.dims));
      if (condition.dims == x.dims || condition.dims.empty()) {
        ABSL_ASSIGN_OR_RETURN(instruction.a,
                              OperandOf(condition, output_info.dims));
      } else if (condition.dims.size() == 1 && !x.dims.empty() &&
                 condition.dims[0] == x.dims[0]) {
        const size_t inner = output_info.size / condition_size;
        std::vector<uint32_t> indices(output_info.size);
        for (size_t i = 0; i < indices.size(); ++i) {
          indices[i] = condition.offset + static_cast<uint32_t>(i / inner);
        }
        ABSL_ASSIGN_OR_RETURN(instruction.a, TableOf(indices));
      } else {
        return Contradiction(
            "a SELECT whose condition has another shape "
            "than its values");
      }
    }
    ABSL_ASSIGN_OR_RETURN(instruction.out, AddOutput(output, output_info));
    program_.instructions_.push_back(instruction);
    return absl::OkStatus();
  }

  // A reshape computes nothing: its output is its input under another shape.
  absl::Status AddReshape(const std::vector<LiteRtTensor>& inputs,
                          LiteRtTensor output, const TensorInfo& output_info) {
    if (inputs.empty() || inputs.size() > 2) {
      return Contradiction("a RESHAPE without one or two operands");
    }
    ABSL_ASSIGN_OR_RETURN(const Value* value, ValueOf(inputs[0]));
    if ((output_info.type == kLiteRtElementTypeBool) != value->is_bool ||
        NumElements(value->dims) != output_info.size) {
      return Contradiction("a RESHAPE that changes the elements");
    }
    Value reshaped = *value;
    reshaped.dims = output_info.dims;
    values_.insert_or_assign(output, std::move(reshaped));
    return absl::OkStatus();
  }

  absl::Status AddSlice(const std::vector<LiteRtTensor>& inputs,
                        LiteRtTensor output, const TensorInfo& output_info) {
    if (inputs.size() != 3) {
      return Contradiction("a SLICE without three operands");
    }
    ABSL_ASSIGN_OR_RETURN(const Value* value, ValueOf(inputs[0]));
    const Value input = *value;
    ABSL_ASSIGN_OR_RETURN(const std::vector<int64_t> begin,
                          ConstantIntegers(inputs[1]));
    ABSL_ASSIGN_OR_RETURN(const std::vector<int64_t> size,
                          ConstantIntegers(inputs[2]));
    const size_t rank = input.dims.size();
    if ((output_info.type == kLiteRtElementTypeBool) != input.is_bool ||
        begin.size() != rank || size.size() != rank ||
        output_info.dims.size() != rank) {
      return Contradiction("a SLICE whose parameters do not fit its input");
    }
    // The step of each dimension in the input.
    std::vector<size_t> steps(rank, 1);
    for (size_t d = rank; d-- > 1;) {
      steps[d - 1] = steps[d] * static_cast<size_t>(input.dims[d]);
    }
    for (size_t d = 0; d < rank; ++d) {
      // The parameters are any 64 bits: nothing is computed with a beginning
      // before it is known not to be negative. A size of -1 is all that
      // follows the beginning; the size of the output, which is positive, is
      // what the slice must have.
      const int64_t rest = begin[d] < 0 ? -1 : input.dims[d] - begin[d];
      const int64_t extent = size[d] == -1 ? rest : size[d];
      if (extent > rest || extent != output_info.dims[d]) {
        return Contradiction(
            "a SLICE that leaves its input or misses its output");
      }
    }
    std::vector<uint32_t> indices(output_info.size);
    std::vector<int32_t> position(rank, 0);
    for (uint32_t& index : indices) {
      size_t flat = 0;
      for (size_t d = 0; d < rank; ++d) {
        flat += static_cast<size_t>(begin[d] + position[d]) * steps[d];
      }
      index = input.offset + static_cast<uint32_t>(flat);
      for (size_t d = rank; d-- > 0;) {
        if (++position[d] < output_info.dims[d]) {
          break;
        }
        position[d] = 0;
      }
    }
    return AddGather(indices, output, output_info);
  }

  absl::Status AddConcatenation(LiteRtOp op,
                                const std::vector<LiteRtTensor>& inputs,
                                LiteRtTensor output,
                                const TensorInfo& output_info) {
    uint32_t fused_activation = 0;
    int32_t axis = 0;
    if (LiteRtGetConcatenationFusedActivationOption(op, &fused_activation) !=
            kLiteRtStatusOk ||
        LiteRtGetConcatenationAxisOption(op, &axis) != kLiteRtStatusOk) {
      return Unreadable("operator options");
    }
    if (fused_activation != 0) {
      return NotComputed("an operator with a fused activation");
    }
    const int32_t rank = static_cast<int32_t>(output_info.dims.size());
    if (axis < 0) {
      axis += rank;
    }
    if (inputs.empty() || axis < 0 || axis >= rank) {
      return Contradiction("a CONCATENATION without operands or axis");
    }
    std::vector<Value> parts;
    int64_t joined = 0;
    for (const LiteRtTensor input : inputs) {
      ABSL_ASSIGN_OR_RETURN(const Value* value, ValueOf(input));
      parts.push_back(*value);
      const Value& part = parts.back();
      if ((output_info.type == kLiteRtElementTypeBool) != part.is_bool ||
          part.dims.size() != output_info.dims.size()) {
        return Contradiction("a CONCATENATION of operands that do not fit");
      }
      for (int32_t d = 0; d < rank; ++d) {
        if (d != axis && part.dims[d] != output_info.dims[d]) {
          return Contradiction("a CONCATENATION of operands that do not fit");
        }
      }
      joined += part.dims[axis];
    }
    if (joined != output_info.dims[axis]) {
      return Contradiction("a CONCATENATION that misses its output");
    }
    size_t outer = 1;
    for (int32_t d = 0; d < axis; ++d) {
      outer *= static_cast<size_t>(output_info.dims[d]);
    }
    std::vector<uint32_t> indices;
    indices.reserve(output_info.size);
    for (size_t o = 0; o < outer; ++o) {
      for (const Value& part : parts) {
        // What the part holds for one element of the dimensions before the
        // axis.
        const size_t run = NumElements(part.dims) / outer;
        for (size_t i = 0; i < run; ++i) {
          indices.push_back(part.offset + static_cast<uint32_t>(o * run + i));
        }
      }
    }
    return AddGather(indices, output, output_info);
  }

  absl::Status AddGather(const std::vector<uint32_t>& indices,
                         LiteRtTensor output, const TensorInfo& output_info) {
    Instruction instruction{.kind = Kind::kGather};
    instruction.count = static_cast<uint32_t>(output_info.size);
    ABSL_ASSIGN_OR_RETURN(instruction.a, TableOf(indices));
    ABSL_ASSIGN_OR_RETURN(instruction.out, AddOutput(output, output_info));
    program_.instructions_.push_back(instruction);
    return absl::OkStatus();
  }

  absl::Status AddSum(LiteRtOp op, const std::vector<LiteRtTensor>& inputs,
                      LiteRtTensor output, const TensorInfo& output_info) {
    bool keep_dims = false;
    if (LiteRtGetSumKeepDimsOption(op, &keep_dims) != kLiteRtStatusOk) {
      return Unreadable("operator options");
    }
    if (inputs.size() != 2) {
      return Contradiction("a SUM without two operands");
    }
    ABSL_ASSIGN_OR_RETURN(const Value* value, ValueOf(inputs[0]));
    const Value input = *value;
    ABSL_ASSIGN_OR_RETURN(const std::vector<int64_t> axes,
                          ConstantIntegers(inputs[1]));
    if (input.is_bool || output_info.type != kLiteRtElementTypeInt32) {
      return NotComputed("a SUM of another element type than INT32");
    }
    const int64_t rank = static_cast<int64_t>(input.dims.size());
    std::vector<bool> summed(rank, false);
    for (int64_t axis : axes) {
      if (axis < 0) {
        axis += rank;
      }
      if (axis < 0 || axis >= rank) {
        return Contradiction("a SUM over a dimension that its input lacks");
      }
      summed[axis] = true;
    }
    // The shape of the output, and the step in it of each dimension of the
    // input: 0 for a dimension that is summed.
    std::vector<int32_t> shape;
    std::vector<size_t> steps(rank, 0);
    size_t step = 1;
    for (int64_t d = rank; d-- > 0;) {
      if (summed[d]) {
        if (keep_dims) {
          shape.insert(shape.begin(), 1);
        }
      } else {
        shape.insert(shape.begin(), input.dims[d]);
        steps[d] = step;
        step *= static_cast<size_t>(input.dims[d]);
      }
    }
    if (shape != output_info.dims) {
      return Contradiction("a SUM that misses its output");
    }
    Instruction instruction{.kind = Kind::kSum};
    instruction.count = static_cast<uint32_t>(output_info.size);
    instruction.num_summed = static_cast<uint32_t>(NumElements(input.dims));
    instruction.a = Operand{.base = input.offset, .step = 1};
    ABSL_ASSIGN_OR_RETURN(instruction.out, AddOutput(output, output_info));
    std::vector<uint32_t> indices(instruction.num_summed);
    std::vector<int32_t> position(rank, 0);
    for (uint32_t& index : indices) {
      size_t flat = 0;
      for (int64_t d = 0; d < rank; ++d) {
        flat += static_cast<size_t>(position[d]) * steps[d];
      }
      index = instruction.out + static_cast<uint32_t>(flat);
      for (int64_t d = rank; d-- > 0;) {
        if (++position[d] < input.dims[d]) {
          break;
        }
        position[d] = 0;
      }
    }
    ABSL_ASSIGN_OR_RETURN(instruction.b, TableOf(indices));
    program_.instructions_.push_back(instruction);
    return absl::OkStatus();
  }

  EmbedderIntegerProgram program_;
  absl::flat_hash_map<LiteRtTensor, Value> values_;
};

absl::StatusOr<EmbedderIntegerProgram> EmbedderIntegerProgram::Create(
    LiteRtSubgraph subgraph, LiteRtTensor output) {
  EmbedderIntegerProgramBuilder builder;
  ABSL_RETURN_IF_ERROR(builder.AddInputs(subgraph));
  ABSL_ASSIGN_OR_RETURN(const std::vector<LiteRtOp> ops, OpsOf(subgraph));
  for (const LiteRtOp op : ops) {
    if (builder.Has(output)) {
      break;
    }
    ABSL_RETURN_IF_ERROR(builder.AddOp(op));
  }
  return builder.Finish(output);
}

template <typename Body>
auto EmbedderIntegerProgram::WithOperand(const int32_t* values,
                                         const uint32_t* indices,
                                         const Operand& operand, Body body) {
  if (operand.table >= 0) {
    const uint32_t* const table = indices + operand.table;
    return body([values, table](uint32_t i) { return values[table[i]]; });
  }
  if (operand.step == 1) {
    const int32_t* const ptr = values + operand.base;
    return body([ptr](uint32_t i) { return ptr[i]; });
  }
  const int32_t scalar = values[operand.base];
  return body([scalar](uint32_t) { return scalar; });
}

template <typename Fn>
void EmbedderIntegerProgram::RunBinary(const int32_t* values,
                                       const uint32_t* indices, int32_t* out,
                                       uint32_t count, const Operand& a,
                                       const Operand& b, Fn fn) {
  WithOperand(values, indices, a, [&](auto read_a) {
    WithOperand(values, indices, b, [&](auto read_b) {
      for (uint32_t i = 0; i < count; ++i) {
        out[i] = fn(read_a(i), read_b(i));
      }
    });
  });
}

template <typename Fn>
bool EmbedderIntegerProgram::RunCheckedBinary(const int32_t* values,
                                              const uint32_t* indices,
                                              int32_t* out, uint32_t count,
                                              const Operand& a,
                                              const Operand& b, Fn fn) {
  return WithOperand(values, indices, a, [&](auto read_a) {
    return WithOperand(values, indices, b, [&](auto read_b) {
      for (uint32_t i = 0; i < count; ++i) {
        if (!fn(read_a(i), read_b(i), out[i])) {
          return false;
        }
      }
      return true;
    });
  });
}

bool EmbedderIntegerProgram::Run(absl::Span<const int32_t> inputs,
                                 absl::Span<int32_t> output) {
  if (inputs.size() != num_inputs_ || output.size() != num_outputs_) {
    return false;
  }
  int32_t* const values = values_.data();
  const uint32_t* const indices = indices_.data();
  absl::c_copy(inputs, values);
  // Sums, differences and products wrap, as the interpreter's do.
  const auto wrap = [](uint32_t value) { return static_cast<int32_t>(value); };
  constexpr int32_t kLowest = std::numeric_limits<int32_t>::min();
  const auto checked_div = [](int32_t dividend, int32_t divisor, int32_t& out) {
    if (divisor == 0 || (dividend == kLowest && divisor == -1)) {
      return false;
    }
    out = dividend / divisor;
    return true;
  };
  const auto checked_floor_mod = [](int32_t dividend, int32_t divisor,
                                    int32_t& out) {
    if (divisor == 0 || (dividend == kLowest && divisor == -1)) {
      return false;
    }
    const int32_t remainder = dividend % divisor;
    out = remainder != 0 && ((divisor < 0) != (remainder < 0))
              ? remainder + divisor
              : remainder;
    return true;
  };
  for (const Instruction& instruction : instructions_) {
    int32_t* const out = values + instruction.out;
    const uint32_t count = instruction.count;
    const Operand& a = instruction.a;
    const Operand& b = instruction.b;
    if (count == 1) {
      switch (instruction.kind) {
        case Kind::kAdd:
          *out = wrap(static_cast<uint32_t>(values[a.base]) +
                      static_cast<uint32_t>(values[b.base]));
          continue;
        case Kind::kSub:
          *out = wrap(static_cast<uint32_t>(values[a.base]) -
                      static_cast<uint32_t>(values[b.base]));
          continue;
        case Kind::kMul:
          *out = wrap(static_cast<uint32_t>(values[a.base]) *
                      static_cast<uint32_t>(values[b.base]));
          continue;
        case Kind::kDiv:
          if (!checked_div(values[a.base], values[b.base], *out)) {
            return false;
          }
          continue;
        case Kind::kFloorMod:
          if (!checked_floor_mod(values[a.base], values[b.base], *out)) {
            return false;
          }
          continue;
        case Kind::kMaximum:
          *out = std::max(values[a.base], values[b.base]);
          continue;
        case Kind::kSign: {
          const int32_t value = values[a.base];
          *out = value > 0 ? 1 : value < 0 ? -1 : 0;
          continue;
        }
        case Kind::kEqual:
          *out = values[a.base] == values[b.base] ? 1 : 0;
          continue;
        case Kind::kNotEqual:
          *out = values[a.base] != values[b.base] ? 1 : 0;
          continue;
        case Kind::kLess:
          *out = values[a.base] < values[b.base] ? 1 : 0;
          continue;
        case Kind::kLogicalAnd:
          *out = values[a.base] != 0 && values[b.base] != 0 ? 1 : 0;
          continue;
        case Kind::kSelect:
          *out =
              values[a.base] != 0 ? values[b.base] : values[instruction.c.base];
          continue;
        case Kind::kGather:
          *out = values[a.base];
          continue;
        case Kind::kSum: {
          uint32_t sum = 0;
          const int32_t* const src = values + a.base;
          const uint32_t num_summed = instruction.num_summed;
          for (uint32_t i = 0; i < num_summed; ++i) {
            sum += static_cast<uint32_t>(src[i]);
          }
          *out = wrap(sum);
          continue;
        }
      }
    }
    switch (instruction.kind) {
      case Kind::kAdd:
        RunBinary(
            values, indices, out, count, a, b, [wrap](int32_t x, int32_t y) {
              return wrap(static_cast<uint32_t>(x) + static_cast<uint32_t>(y));
            });
        break;
      case Kind::kSub:
        RunBinary(
            values, indices, out, count, a, b, [wrap](int32_t x, int32_t y) {
              return wrap(static_cast<uint32_t>(x) - static_cast<uint32_t>(y));
            });
        break;
      case Kind::kMul:
        RunBinary(
            values, indices, out, count, a, b, [wrap](int32_t x, int32_t y) {
              return wrap(static_cast<uint32_t>(x) * static_cast<uint32_t>(y));
            });
        break;
      case Kind::kDiv:
        if (!RunCheckedBinary(values, indices, out, count, a, b, checked_div)) {
          return false;
        }
        break;
      case Kind::kFloorMod:
        if (!RunCheckedBinary(values, indices, out, count, a, b,
                              checked_floor_mod)) {
          return false;
        }
        break;
      case Kind::kMaximum:
        RunBinary(values, indices, out, count, a, b,
                  [](int32_t x, int32_t y) { return std::max(x, y); });
        break;
      case Kind::kSign:
        WithOperand(values, indices, a, [&](auto read_a) {
          for (uint32_t i = 0; i < count; ++i) {
            const int32_t value = read_a(i);
            out[i] = value > 0 ? 1 : value < 0 ? -1 : 0;
          }
        });
        break;
      case Kind::kEqual:
        RunBinary(values, indices, out, count, a, b,
                  [](int32_t x, int32_t y) { return x == y ? 1 : 0; });
        break;
      case Kind::kNotEqual:
        RunBinary(values, indices, out, count, a, b,
                  [](int32_t x, int32_t y) { return x != y ? 1 : 0; });
        break;
      case Kind::kLess:
        RunBinary(values, indices, out, count, a, b,
                  [](int32_t x, int32_t y) { return x < y ? 1 : 0; });
        break;
      case Kind::kLogicalAnd:
        RunBinary(values, indices, out, count, a, b, [](int32_t x, int32_t y) {
          return x != 0 && y != 0 ? 1 : 0;
        });
        break;
      case Kind::kSelect:
        if (a.table < 0 && a.step == 0) {
          const Operand& chosen = values[a.base] != 0 ? b : instruction.c;
          WithOperand(values, indices, chosen, [&](auto read_chosen) {
            for (uint32_t i = 0; i < count; ++i) {
              out[i] = read_chosen(i);
            }
          });
        } else {
          WithOperand(values, indices, a, [&](auto read_a) {
            WithOperand(values, indices, b, [&](auto read_b) {
              WithOperand(values, indices, instruction.c, [&](auto read_c) {
                for (uint32_t i = 0; i < count; ++i) {
                  out[i] = read_a(i) != 0 ? read_b(i) : read_c(i);
                }
              });
            });
          });
        }
        break;
      case Kind::kGather: {
        const uint32_t* const table = indices + a.table;
        for (uint32_t i = 0; i < count; ++i) {
          out[i] = values[table[i]];
        }
        break;
      }
      case Kind::kSum: {
        std::fill_n(out, count, 0);
        const int32_t* const src = values + a.base;
        const uint32_t* const dst = indices + b.table;
        const uint32_t num_summed = instruction.num_summed;
        for (uint32_t i = 0; i < num_summed; ++i) {
          int32_t& sum = values[dst[i]];
          sum =
              wrap(static_cast<uint32_t>(sum) + static_cast<uint32_t>(src[i]));
        }
        break;
      }
    }
  }
  std::copy_n(values + output_, num_outputs_, output.begin());
  return true;
}

namespace {

// The subgraph of the first signature of `model`, which the stock lookup
// runs when it is given no signature key.
absl::StatusOr<LiteRtSubgraph> FirstSignatureSubgraph(LiteRtModel model) {
  LiteRtParamIndex num_signatures = 0;
  LiteRtSignature signature = nullptr;
  LiteRtSubgraph subgraph = nullptr;
  if (LiteRtGetNumModelSignatures(model, &num_signatures) != kLiteRtStatusOk ||
      num_signatures == 0 ||
      LiteRtGetModelSignature(model, 0, &signature) != kLiteRtStatusOk ||
      LiteRtGetSignatureSubgraph(signature, &subgraph) != kLiteRtStatusOk ||
      subgraph == nullptr) {
    return Unreadable("first signature");
  }
  return subgraph;
}

// Value `index` of a table of values of `bits` bits, 4 or 2, packed low bits
// first: the bits moved to the top of a byte and shifted back with their sign,
// as the interpreter reads them.
int32_t TableValue(const uint8_t* table, size_t index, int bits) {
  if (bits == 4) {
    const int shift = static_cast<int>(index & 1) * 4;
    return static_cast<int8_t>(
               static_cast<uint8_t>(table[index >> 1] << (4 - shift))) >>
           4;
  }
  const int shift = static_cast<int>(index & 3) * 2;
  return static_cast<int8_t>(
             static_cast<uint8_t>(table[index >> 2] << (6 - shift))) >>
         6;
}

// Whether the floats of a row of INT8 values with the FLOAT32 scale `scale`
// are all zero or normal floats (see `EmbedderProgram`): a scale that is
// zero, or above FLT_MIN and at most FLT_MAX / 128 in size. A NaN is neither.
//
// It reads the bits of the scale and compares no floats. A thread that takes
// subnormal operands for zero finds a subnormal scale equal to zero, and the
// rows of such a scale are among those that the program must not read.
bool GivesZeroOrNormalFloats(float scale) {
  // The bits of FLT_MIN and of FLT_MAX / 128. Positive floats are in the
  // order of their bits.
  constexpr uint32_t kMinBits = 0x00800000u;
  constexpr uint32_t kLargestBits = 0x7BFFFFFFu;
  uint32_t bits;
  std::memcpy(&bits, &scale, sizeof(bits));
  const uint32_t size = bits & 0x7FFFFFFFu;
  // Above FLT_MIN, or zero, which wraps around to the largest number. This
  // has no test for zero alone, on purpose: Clang compiles
  // `(bits & 0x7FFFFFFF) == 0` back into a comparison of floats.
  return size - 1 >= kMinBits && size <= kLargestBits;
}

// The factor of `mul`, a MUL of the rows of the lookup and `constant`: one
// FLOAT32 constant, without a fused activation. `bytes_of` gives the bytes of
// a constant.
template <typename BytesOf>
absl::StatusOr<float> FactorOf(LiteRtOp mul, LiteRtTensor constant,
                               const BytesOf& bytes_of) {
  uint32_t fused_activation = 0;
  if (LiteRtGetMulFusedActivationOption(mul, &fused_activation) !=
      kLiteRtStatusOk) {
    return Unreadable("operator options");
  }
  if (fused_activation != 0) {
    return NotComputed("a multiplication of the rows with a fused activation");
  }
  ABSL_ASSIGN_OR_RETURN(const TensorInfo info, InfoOf(constant));
  const absl::Span<const uint8_t> bytes = bytes_of(constant);
  if (info.type != kLiteRtElementTypeFloat32 || info.size != 1 ||
      bytes.size() != sizeof(float)) {
    return NotComputed(
        "a multiplication of the rows by something else than one FLOAT32 "
        "constant");
  }
  float factor;
  std::memcpy(&factor, bytes.data(), sizeof(factor));
  if (!std::isnormal(factor)) {
    return NotComputed(
        "a multiplication of the rows by zero, by a subnormal number, by an "
        "infinity or by a NaN");
  }
  return factor;
}

}  // namespace

absl::StatusOr<std::unique_ptr<EmbedderProgram>> EmbedderProgram::Create(
    const litert::Model& embedder, const ExternalWeights& external_weights) {
  ABSL_ASSIGN_OR_RETURN(const LiteRtSubgraph subgraph,
                        FirstSignatureSubgraph(embedder.Get()));
  LiteRtParamIndex num_inputs = 0;
  LiteRtParamIndex num_outputs = 0;
  LiteRtTensor tokens = nullptr;
  LiteRtTensor output = nullptr;
  if (LiteRtGetNumSubgraphInputs(subgraph, &num_inputs) != kLiteRtStatusOk ||
      LiteRtGetNumSubgraphOutputs(subgraph, &num_outputs) != kLiteRtStatusOk) {
    return Unreadable("inputs and outputs");
  }
  if (num_inputs != 1 || num_outputs != 1) {
    return NotComputed("an embedder with several inputs or outputs");
  }
  if (LiteRtGetSubgraphInput(subgraph, 0, &tokens) != kLiteRtStatusOk ||
      LiteRtGetSubgraphOutput(subgraph, 0, &output) != kLiteRtStatusOk) {
    return Unreadable("inputs and outputs");
  }
  ABSL_ASSIGN_OR_RETURN(const TensorInfo tokens_info, InfoOf(tokens));
  ABSL_ASSIGN_OR_RETURN(const TensorInfo output_info, InfoOf(output));
  if (tokens_info.type != kLiteRtElementTypeInt32 ||
      output_info.type != kLiteRtElementTypeFloat32) {
    return NotComputed("an embedder that does not turn INT32 into FLOAT32");
  }

  // The bytes of a constant: in the model's memory, or else from the caller.
  const auto bytes_of = [&](LiteRtTensor tensor) {
    absl::Span<const uint8_t> bytes = WeightBytes(tensor);
    if (bytes.empty() && external_weights != nullptr) {
      bytes = external_weights(tensor);
    }
    return bytes;
  };

  // The one lookup, and after it nothing but reshapes and one multiplication
  // by a constant up to the output.
  ABSL_ASSIGN_OR_RETURN(const std::vector<LiteRtOp> ops, OpsOf(subgraph));
  LiteRtOp lookup = nullptr;
  LiteRtTensor floats = nullptr;
  std::optional<float> factor;
  for (const LiteRtOp op : ops) {
    ABSL_ASSIGN_OR_RETURN(const LiteRtOpCode code, CodeOf(op));
    if (lookup == nullptr) {
      if (code == kLiteRtOpCodeTflEmbeddingLookup) {
        lookup = op;
        ABSL_ASSIGN_OR_RETURN(floats, OnlyOutputOf(op));
      }
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(const std::vector<LiteRtTensor> inputs, InputsOf(op));
    if (code == kLiteRtOpCodeTflMul && !factor.has_value() &&
        inputs.size() == 2 && (inputs[0] == floats) != (inputs[1] == floats)) {
      ABSL_ASSIGN_OR_RETURN(
          factor,
          FactorOf(op, inputs[0] == floats ? inputs[1] : inputs[0], bytes_of));
      ABSL_ASSIGN_OR_RETURN(floats, OnlyOutputOf(op));
      continue;
    }
    if (code != kLiteRtOpCodeTflReshape || inputs.empty() ||
        inputs[0] != floats) {
      return NotComputed(absl::StrCat(
          "the operator of code ", static_cast<int>(code),
          " after the lookup, where only reshapes of its rows and one "
          "multiplication by a constant are known"));
    }
    ABSL_ASSIGN_OR_RETURN(floats, OnlyOutputOf(op));
  }
  if (lookup == nullptr) {
    return NotComputed("an embedder without an EMBEDDING_LOOKUP");
  }
  if (floats != output) {
    return NotComputed("an embedder whose output is not its lookup's rows");
  }

  ABSL_ASSIGN_OR_RETURN(const std::vector<LiteRtTensor> lookup_inputs,
                        InputsOf(lookup));
  ABSL_ASSIGN_OR_RETURN(const LiteRtTensor rows, OnlyOutputOf(lookup));
  if (lookup_inputs.size() != 2) {
    return Contradiction("an EMBEDDING_LOOKUP without two operands");
  }
  const LiteRtTensor ids = lookup_inputs[0];
  const LiteRtTensor table = lookup_inputs[1];
  ABSL_ASSIGN_OR_RETURN(const TensorInfo ids_info, InfoOf(ids));
  ABSL_ASSIGN_OR_RETURN(const TensorInfo table_info, InfoOf(table));
  ABSL_ASSIGN_OR_RETURN(const TensorInfo rows_info, InfoOf(rows));
  const int bits = table_info.type == kLiteRtElementTypeInt8   ? 8
                   : table_info.type == kLiteRtElementTypeInt4 ? 4
                   : table_info.type == kLiteRtElementTypeInt2 ? 2
                                                               : 0;
  if (bits == 0 || table_info.dims.size() != 2 ||
      (static_cast<size_t>(table_info.dims[1]) * bits) % 8 != 0) {
    return NotComputed(
        "a table that is not INT8, INT4 or INT2 [rows, columns] "
        "with whole bytes per row");
  }
  const size_t columns = static_cast<size_t>(table_info.dims[1]);
  // The ids are values of the program: no more than it holds, which also
  // keeps the product below from wrapping.
  if (ids_info.type != kLiteRtElementTypeInt32 || ids_info.dims.size() != 1 ||
      ids_info.size > kMaxValues ||
      columns > std::numeric_limits<size_t>::max() / kMaxValues ||
      rows_info.type != kLiteRtElementTypeFloat32 ||
      rows_info.size != ids_info.size * columns ||
      output_info.size != rows_info.size) {
    return NotComputed(
        "a lookup that does not give FLOAT32 rows for INT32 "
        "ids");
  }

  LiteRtQuantizationTypeId quantization;
  if (LiteRtGetQuantizationTypeId(table, &quantization) != kLiteRtStatusOk) {
    return Unreadable("table");
  }
  // The table: a row is whole bytes, 8 / bits values in each.
  const absl::Span<const uint8_t> table_bytes = bytes_of(table);
  const bool table_at_hand = table_bytes.size() == table_info.size / (8 / bits);
  size_t block = columns;
  const float* row_scales = nullptr;
  absl::Span<const uint8_t> scales_bytes;
  if (bits == 8) {
    // One FLOAT32 scale for each row, and no zero point but 0: the table
    // that the interpreter reads row by row, each value times the scale of
    // its row.
    if (quantization != kLiteRtQuantizationPerChannel) {
      return NotComputed("an INT8 table without a scale per row");
    }
    LiteRtQuantizationPerChannel per_row;
    if (LiteRtGetPerChannelQuantization(table, &per_row) != kLiteRtStatusOk) {
      return Unreadable("table");
    }
    if (per_row.quantized_dimension != 0 || per_row.scales == nullptr ||
        per_row.zero_points == nullptr ||
        per_row.num_channels != static_cast<uint64_t>(table_info.dims[0])) {
      return NotComputed("an INT8 table whose scales are not one per row");
    }
    for (uint64_t row = 0; row < per_row.num_channels; ++row) {
      if (per_row.zero_points[row] != 0) {
        return NotComputed("an INT8 table with a zero point that is not 0");
      }
    }
    if (!table_at_hand) {
      return NotComputed("a table whose bytes are not at hand");
    }
    row_scales = per_row.scales;
  } else {
    if (quantization != kLiteRtQuantizationBlockWise) {
      return NotComputed("a table without a scale per block of columns");
    }
    LiteRtQuantizationBlockWise blockwise;
    if (LiteRtGetBlockWiseQuantization(table, &blockwise) != kLiteRtStatusOk) {
      return Unreadable("table");
    }
    if (blockwise.scales == nullptr || blockwise.zero_points != nullptr ||
        blockwise.block_size <= 0 ||
        columns % static_cast<size_t>(blockwise.block_size) != 0) {
      return NotComputed(
          "a table with zero points, or with blocks that are "
          "not runs of its columns");
    }
    block = static_cast<size_t>(blockwise.block_size);
    ABSL_ASSIGN_OR_RETURN(const TensorInfo scales_info,
                          InfoOf(blockwise.scales));
    const size_t num_scales =
        static_cast<size_t>(table_info.dims[0]) * (columns / block);
    if (scales_info.type != kLiteRtElementTypeFloat16 ||
        scales_info.size != num_scales) {
      return NotComputed("scales that are not one FLOAT16 per row and block");
    }
    // The scales are no more than the values, so their bytes are counted
    // without wrapping once the table's bytes are known to be in memory.
    scales_bytes = bytes_of(blockwise.scales);
    if (!table_at_hand ||
        scales_bytes.size() != num_scales * sizeof(uint16_t)) {
      return NotComputed("a table whose bytes are not at hand");
    }
  }

  ABSL_ASSIGN_OR_RETURN(EmbedderIntegerProgram ids_program,
                        EmbedderIntegerProgram::Create(subgraph, ids));
  auto program = absl::WrapUnique(new EmbedderProgram(std::move(ids_program)));
  program->row_ids_.resize(ids_info.size);
  program->table_rows_ = table_info.dims[0];
  program->columns_ = columns;
  program->block_ = block;
  program->bits_ = bits;
  program->table_ = table_bytes.data();
  program->scales_ = scales_bytes.data();
  program->row_scales_ = row_scales;
  program->factor_ = factor;
  return program;
}

void EmbedderProgram::ReadRow(int32_t row, float* output) const {
  if (bits_ == 8) {
    // As the interpreter: each value as a float, times the scale of its row.
    const size_t columns = columns_;
    const float scale = row_scales_[row];
    const int8_t* values = reinterpret_cast<const int8_t*>(table_) +
                           static_cast<size_t>(row) * columns;
    for (size_t i = 0; i < columns; ++i) {
      output[i] = static_cast<float>(values[i]) * scale;
    }
    return;
  }
  const size_t blocks = columns_ / block_;
  const uint8_t* scales =
      scales_ + static_cast<size_t>(row) * blocks * sizeof(uint16_t);
  if (bits_ == 4 && (block_ & 1) == 0) {
    // Byte-level INT4 read for blocks that are whole bytes: each value is the
    // same single-precision product `scale * float(q)` as the scalar loop below
    // (`float(q) - 0.0f` is `float(q)` bit for bit for all q in [-8, 7]).
    const uint8_t* row_bytes =
        table_ + (static_cast<size_t>(row) * columns_) / 2;
    const size_t block_bytes = block_ / 2;
    for (size_t b = 0; b < blocks; ++b) {
      uint16_t scale_bits;
      std::memcpy(&scale_bits, scales + b * sizeof(scale_bits),
                  sizeof(scale_bits));
      const float scale = tflite::half::from_bits(scale_bits);
      const uint8_t* src = row_bytes + b * block_bytes;
      float* dst = output + b * block_;
      for (size_t i = 0; i < block_bytes; ++i) {
        const uint8_t byte = src[i];
        const int8_t lo =
            static_cast<int8_t>(static_cast<uint8_t>(byte << 4)) >> 4;
        const int8_t hi = static_cast<int8_t>(byte) >> 4;
        dst[2 * i] = scale * static_cast<float>(lo);
        dst[2 * i + 1] = scale * static_cast<float>(hi);
      }
    }
    return;
  }
  size_t index = static_cast<size_t>(row) * columns_;
  for (size_t b = 0; b < blocks; ++b) {
    uint16_t scale_bits;
    std::memcpy(&scale_bits, scales + b * sizeof(scale_bits),
                sizeof(scale_bits));
    const float scale = tflite::half::from_bits(scale_bits);
    for (size_t k = 0; k < block_; ++k, ++index) {
      // As the interpreter writes it, with the zero point that the table
      // does not have.
      const float q = static_cast<float>(TableValue(table_, index, bits_));
      *output++ = scale * (q - 0.0f);
    }
  }
}

bool EmbedderProgram::RunRowIds(absl::Span<const int32_t> tokens,
                                absl::Span<int32_t> row_ids) {
  return ids_.Run(tokens, row_ids);
}

bool EmbedderProgram::Run(absl::Span<const int32_t> tokens,
                          absl::Span<float> output) {
  if (output.size() != num_floats() ||
      !ids_.Run(tokens, absl::MakeSpan(row_ids_))) {
    return false;
  }
  for (const int32_t row : row_ids_) {
    if (row < 0 || row >= table_rows_ ||
        (row_scales_ != nullptr &&
         !GivesZeroOrNormalFloats(row_scales_[row]))) {
      return false;
    }
  }
  float* out = output.data();
  for (const int32_t row : row_ids_) {
    ReadRow(row, out);
    out += columns_;
  }
  if (!factor_.has_value()) {
    return true;
  }
  // The products that every kernel of the interpreter gives alike: see
  // `factor_`. Such a product is a float above FLT_MIN and at most FLT_MAX in
  // size, or a zero from a zero. The loop reads the bits of the floats and
  // has no branch, so that the compiler computes several floats at a time.
  constexpr uint32_t kSizeBits = 0x7FFFFFFFu;
  constexpr uint32_t kAboveMinBits = 0x00800001u;
  constexpr uint32_t kMaxBits = 0x7F7FFFFFu;
  const float factor = *factor_;
  float* const values = output.data();
  const size_t count = output.size();
  uint32_t unlike = 0;
  for (size_t i = 0; i < count; ++i) {
    const float value = values[i];
    const float product = value * factor;
    uint32_t value_bits;
    uint32_t product_bits;
    std::memcpy(&value_bits, &value, sizeof(value_bits));
    std::memcpy(&product_bits, &product, sizeof(product_bits));
    const uint32_t size = product_bits & kSizeBits;
    // A size from that of the float after FLT_MIN to that of FLT_MAX: one
    // comparison of unsigned numbers, in which a smaller size wraps around.
    const uint32_t in_range =
        static_cast<uint32_t>(size - kAboveMinBits <= kMaxBits - kAboveMinBits);
    const uint32_t zero_of_zero =
        static_cast<uint32_t>((size | (value_bits & kSizeBits)) == 0);
    unlike |= (in_range | zero_of_zero) ^ 1u;
    values[i] = product;
  }
  return unlike == 0;
}

}  // namespace litert::lm::nvidia
