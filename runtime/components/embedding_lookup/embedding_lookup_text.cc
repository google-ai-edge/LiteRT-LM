// Copyright 2025 The ODML Authors.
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

#include "runtime/components/embedding_lookup/embedding_lookup_text.h"

#include <sys/types.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#if !defined(__EMSCRIPTEN__)
#include <thread>  // NOLINT(build/c++11)
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "litert/c/litert_common.h"  // from @litert
#include "litert/c/litert_model.h"  // from @litert
#include "litert/c/litert_model_types.h"  // from @litert
#include "litert/c/litert_op_code.h"  // from @litert
#include "litert/c/litert_op_options.h"  // from @litert
#include "litert/cc/internal/scoped_file.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/status_macros.h"  // NOLINT
#include "tflite/schema/schema_generated.h"  // from @litert
#if defined(__EMSCRIPTEN__)
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#endif
#if defined(__ANDROID__)
#include "litert/cc/options/litert_qualcomm_options.h"  // from @litert
#endif

namespace litert::lm {

using ::litert::TensorBuffer;

namespace {

// Sentinel token ID used to left-pad missing prefix history in a sliding-window
// (n-gram) embedder input.
constexpr int32_t kWindowPadTokenId = -1;

// Windowed n-gram hash token IDs at or above this limit are always routed to
// the compiled model: the graph hashes tokens with int32 base-2048 limb
// arithmetic, which is only verified against the native path below this bound.
constexpr int32_t kNgramTokenLimit = 1000000;

// Populates `prefix` with the trailing tokens of `preceding_tokens`,
// left-padding with `kWindowPadTokenId` when `preceding_tokens` is shorter than
// `prefix`.
void FillPrecedingWindowPrefix(absl::Span<const int> preceding_tokens,
                               absl::Span<int32_t> prefix) {
  std::fill(prefix.begin(), prefix.end(), kWindowPadTokenId);
  const size_t copy_len = std::min(preceding_tokens.size(), prefix.size());
  const size_t src_offset = preceding_tokens.size() - copy_len;
  const size_t dst_offset = prefix.size() - copy_len;
  for (size_t i = 0; i < copy_len; ++i) {
    prefix[dst_offset + i] =
        static_cast<int32_t>(preceding_tokens[src_offset + i]);
  }
}

// Whether the ints of `span` share a byte with the `size` bytes at `bytes`.
// An empty span, and no bytes, overlap nothing. The addresses are compared as
// integers, since the relational operators are only specified for pointers
// into one array, and without an end address, which could wrap around.
bool OverlapsBytes(absl::Span<const int> span, const uint8_t* bytes,
                   size_t size) {
  const size_t span_size = span.size() * sizeof(int);
  if (span_size == 0 || size == 0) return false;
  const uintptr_t span_begin = reinterpret_cast<uintptr_t>(span.data());
  const uintptr_t bytes_begin = reinterpret_cast<uintptr_t>(bytes);
  return span_begin <= bytes_begin ? bytes_begin - span_begin < span_size
                                   : span_begin - bytes_begin < size;
}

bool FastPathEnabled() {
  const char* val = std::getenv("LITERT_LM_EMBEDDING_FAST_PATH");
  return val == nullptr || val[0] == '\0' || std::strcmp(val, "0") != 0;
}

// Exact IEEE 754 binary16 -> binary32 conversion matching TFLite's Eigen::half.
inline float HalfBitsToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127 - 14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Nonzero unless the kernels of a compiled model all compute with `value`, as
// an operand or as a result, what IEEE arithmetic computes: `value` is +-0, or
// finite with a magnitude above the smallest normal float. On every other
// float they can differ:
// - A subnormal float, and a result that IEEE rounds up to the smallest normal
//   float. TFLite suppresses denormals while `Interpreter::Invoke()` runs a
//   model, which is how LiteRT runs a model's default signature, and XNNPACK
//   suppresses them while it runs its ops. A subnormal operand is then read as
//   zero, and a result that is tiny before it is rounded becomes zero.
// - An infinity and a NaN. TFLite's built-in MUL clamps its product to the
//   finite floats, also without a fused activation: an overflow and an
//   infinity become +-FLT_MAX, where XNNPACK returns the infinity. What the
//   minimum and the maximum of such a clamp do with a NaN depends on the
//   kernel.
// `value` is a float as IEEE arithmetic gives it: a constant of the model, or
// a result of exact operations. A result that the calling thread may have
// flushed to zero is judged with its operands
// (`ProductDiffersBetweenKernels()`, `ScaleDiffersBetweenKernels()`).
// The test is on the bits, so that a loop that calls it vectorizes.
inline uint32_t DiffersBetweenKernels(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t magnitude = bits & 0x7FFFFFFFu;
  constexpr uint32_t kSmallestNormal = 0x00800000u;  // FLT_MIN
  constexpr uint32_t kInfinity = 0x7F800000u;        // A NaN is above it.
  return static_cast<uint32_t>(magnitude != 0) &
         (static_cast<uint32_t>(magnitude <= kSmallestNormal) |
          static_cast<uint32_t>(magnitude >= kInfinity));
}

// Whether the kernels of a compiled model can differ from `DequantizeRow()`
// on the product `product` of `element` and the scalar of the model's
// multiply, or on `element` itself: `DiffersBetweenKernels()` of either, or a
// product of zero whose factors are not zero (`multiplier_is_nonzero` is 1
// for a scalar that is not zero, else 0). The thread that computed the
// product may flush a subnormal result to zero, and `DiffersBetweenKernels()`
// accepts a zero: a thread of the prefill pool keeps the floating-point mode
// of the thread that started it, which is not that of every thread that
// looks up, and a compiled model that runs the multiply itself (XNNPACK
// takes no multiply of a tensor of more than 6 dimensions) on a thread that
// does not flush (the model has a signature) returns the subnormal product.
// So the answer does not depend on the mode of the thread that multiplied: a
// product that it flushed is one that is not a zero or a normal float above
// the smallest one, as if it had not flushed. (IEEE arithmetic also rounds a
// product below half the smallest subnormal to zero; that is declined too.)
// The test is on the bits, so that a loop that calls it vectorizes.
inline uint32_t ProductDiffersBetweenKernels(float element, float product,
                                             uint32_t multiplier_is_nonzero) {
  uint32_t element_bits = 0;
  uint32_t product_bits = 0;
  std::memcpy(&element_bits, &element, sizeof(element_bits));
  std::memcpy(&product_bits, &product, sizeof(product_bits));
  const uint32_t element_magnitude = element_bits & 0x7FFFFFFFu;
  const uint32_t product_magnitude = product_bits & 0x7FFFFFFFu;
  constexpr uint32_t kSmallestNormal = 0x00800000u;  // FLT_MIN
  constexpr uint32_t kInfinity = 0x7F800000u;        // A NaN is above it.
  // The product of a zero is a zero (the scalar is finite), so a product on
  // which kernels differ has an element that is not zero.
  return static_cast<uint32_t>(element_magnitude != 0) &
         (static_cast<uint32_t>(element_magnitude <= kSmallestNormal) |
          static_cast<uint32_t>(element_magnitude >= kInfinity) |
          (multiplier_is_nonzero &
           (static_cast<uint32_t>(product_magnitude <= kSmallestNormal) |
            static_cast<uint32_t>(product_magnitude >= kInfinity))));
}

// Whether the kernels of a compiled model can differ from `DequantizeRow()`
// on a row with the per-row scale `scale`, which the lookup kernel divides by
// 2^`divisor_log2` before it multiplies the row's elements by it:
// `DiffersBetweenKernels()` of the scale or of that quotient. Decided on the
// bits of the scale alone, with no floating-point operation, so that the
// answer does not depend on the floating-point mode of the calling thread: a
// thread that flushes subnormal results to zero computes a quotient of zero
// for a scale whose quotient is subnormal, which `DiffersBetweenKernels()`
// accepts. The quotient of a normal float by 2^k is exact and has the
// magnitude bits of the float less k in the exponent field, so it is above
// the smallest normal float exactly when the scale is above 2^k times that.
inline bool ScaleDiffersBetweenKernels(float scale, uint32_t divisor_log2) {
  uint32_t bits = 0;
  std::memcpy(&bits, &scale, sizeof(bits));
  const uint32_t magnitude = bits & 0x7FFFFFFFu;
  constexpr uint32_t kSmallestNormal = 0x00800000u;  // FLT_MIN
  constexpr uint32_t kInfinity = 0x7F800000u;        // A NaN is above it.
  const uint32_t threshold = kSmallestNormal + (divisor_log2 << 23);
  return magnitude != 0 && (magnitude <= threshold || magnitude >= kInfinity);
}

struct WeightBytesView {
  const void* data = nullptr;
  size_t size = 0;
};

WeightBytesView GetWeightBytes(LiteRtTensor tensor) {
  WeightBytesView view;
  LiteRtWeights weights = nullptr;
  if (LiteRtGetTensorWeights(tensor, &weights) != kLiteRtStatusOk ||
      weights == nullptr ||
      LiteRtGetWeightsBytes(weights, &view.data, &view.size) !=
          kLiteRtStatusOk ||
      view.data == nullptr) {
    return {};
  }
  return view;
}

bool GetRankedType(LiteRtTensor tensor, LiteRtRankedTensorType* out) {
  LiteRtTensorTypeId type_id;
  if (LiteRtGetTensorTypeId(tensor, &type_id) != kLiteRtStatusOk ||
      type_id != kLiteRtRankedTensorType) {
    return false;
  }
  return LiteRtGetRankedTensorType(tensor, out) == kLiteRtStatusOk;
}

// Where a model keeps the bytes of a constant that is not in its flatbuffer:
// the name of the external buffer group, and the bytes' range in that group.
struct ExternalTensorBytes {
  std::string group;
  uint64_t offset = 0;
  uint64_t length = 0;
};

// A subgraph of the serialized model (the flatbuffer) that a LiteRT model was
// created from. It tells what LiteRT's graph API does not: whether a tensor's
// bytes are an external buffer of the model, and which kind of options an op
// carries.
struct SerializedSubgraph {
  const tflite::Model* model = nullptr;
  const tflite::SubGraph* subgraph = nullptr;
};

// The tensor `tensor_index` of `serialized`, or nullptr when it has none.
const tflite::Tensor* SerializedTensor(const SerializedSubgraph& serialized,
                                       uint32_t tensor_index) {
  const auto* tensors = serialized.subgraph->tensors();
  return tensors != nullptr && tensor_index < tensors->size()
             ? tensors->Get(tensor_index)
             : nullptr;
}

// The builtin code of `op`, an operator of `model`, as LiteRT's loader
// resolves it (the larger of the code and the deprecated code), or -1.
int32_t SerializedBuiltinCode(const tflite::Model& model,
                              const tflite::Operator& op) {
  const auto* codes = model.operator_codes();
  if (codes == nullptr || op.opcode_index() >= codes->size()) return -1;
  const tflite::OperatorCode* code = codes->Get(op.opcode_index());
  if (code == nullptr) return -1;
  return std::max(static_cast<int32_t>(code->builtin_code()),
                  static_cast<int32_t>(code->deprecated_builtin_code()));
}

// Whether the tensors `indices` of a serialized operator are the inputs
// (`inputs`) or the outputs of `op`, in order. An input of -1, an optional
// operand that is left out, is not an input of `op`: LiteRT's loader skips it.
bool SameTensorIndices(const flatbuffers::Vector<int32_t>* indices, LiteRtOp op,
                       bool inputs) {
  LiteRtParamIndex count = 0;
  if ((inputs ? LiteRtGetNumOpInputs(op, &count)
              : LiteRtGetNumOpOutputs(op, &count)) != kLiteRtStatusOk) {
    return false;
  }
  LiteRtParamIndex next = 0;
  if (indices != nullptr) {
    for (const int32_t index : *indices) {
      if (inputs && index == -1) continue;
      LiteRtTensor tensor = nullptr;
      uint32_t tensor_index = 0;
      if (index < 0 || next >= count ||
          (inputs ? LiteRtGetOpInput(op, next, &tensor)
                  : LiteRtGetOpOutput(op, next, &tensor)) != kLiteRtStatusOk ||
          tensor == nullptr ||
          LiteRtGetTensorIndex(tensor, &tensor_index) != kLiteRtStatusOk ||
          tensor_index != static_cast<uint32_t>(index)) {
        return false;
      }
      ++next;
    }
  }
  return next == count;
}

// Finds, in the serialized model `model_buffer`, the subgraph that `subgraph`,
// subgraph `subgraph_index` of `c_model`, was loaded from. nullopt when
// `model_buffer` is empty or not a valid model, and when it does not describe
// `subgraph`: the two models have as many subgraphs, the two subgraphs as
// many ops, and every op has the code, the inputs and the outputs of the
// serialized operator at its index. A caller without the view decides as one
// that was given no serialized model. (A buffer of another model with the
// same graph cannot be told apart: the buffer is the caller's statement of
// what `c_model` was created from.)
std::optional<SerializedSubgraph> FindSerializedSubgraph(
    absl::string_view model_buffer, LiteRtModel c_model,
    LiteRtSubgraph subgraph, uint32_t subgraph_index) {
  if (model_buffer.empty()) return std::nullopt;
  // Verified as LiteRT's loader verifies a model, so that a buffer that is
  // not the model (or not a model at all) is declined, not read out of bounds.
  flatbuffers::Verifier::Options verifier_options;
  verifier_options.max_size = std::numeric_limits<size_t>::max();
  flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t*>(model_buffer.data()),
      model_buffer.size(), verifier_options);
  if (!tflite::VerifyModelBuffer(verifier)) return std::nullopt;
  const tflite::Model* model = tflite::GetModel(model_buffer.data());
  LiteRtParamIndex num_subgraphs = 0;
  if (model == nullptr || model->subgraphs() == nullptr ||
      LiteRtGetNumModelSubgraphs(c_model, &num_subgraphs) != kLiteRtStatusOk ||
      model->subgraphs()->size() != num_subgraphs ||
      subgraph_index >= model->subgraphs()->size()) {
    return std::nullopt;
  }
  SerializedSubgraph serialized;
  serialized.model = model;
  serialized.subgraph = model->subgraphs()->Get(subgraph_index);
  if (serialized.subgraph == nullptr) return std::nullopt;
  const auto* operators = serialized.subgraph->operators();
  LiteRtParamIndex num_ops = 0;
  if (LiteRtGetNumSubgraphOps(subgraph, &num_ops) != kLiteRtStatusOk ||
      (operators == nullptr ? 0 : operators->size()) != num_ops) {
    return std::nullopt;
  }
  for (LiteRtParamIndex i = 0; i < num_ops; ++i) {
    const tflite::Operator* serialized_op =
        operators->Get(static_cast<flatbuffers::uoffset_t>(i));
    LiteRtOp op = nullptr;
    LiteRtOpCode code;
    if (serialized_op == nullptr ||
        LiteRtGetSubgraphOp(subgraph, i, &op) != kLiteRtStatusOk ||
        op == nullptr || LiteRtGetOpCode(op, &code) != kLiteRtStatusOk ||
        SerializedBuiltinCode(*model, *serialized_op) !=
            static_cast<int32_t>(code) ||
        !SameTensorIndices(serialized_op->inputs(), op, /*inputs=*/true) ||
        !SameTensorIndices(serialized_op->outputs(), op, /*inputs=*/false)) {
      return std::nullopt;
    }
  }
  return serialized;
}

// Whether every ADD, SUB, MUL and DIV of `serialized` carries the options of
// its own kind, or none. TFLite takes the options of another op's kind as no
// options, so a model with them runs, but a LiteRT fused activation getter
// that does not check the kind of the options it is given reads them as its
// own.
bool ArithmeticOptionsAreOfTheirOp(const SerializedSubgraph& serialized) {
  const auto* operators = serialized.subgraph->operators();
  if (operators == nullptr) return true;
  for (const tflite::Operator* op : *operators) {
    if (op == nullptr) return false;
    tflite::BuiltinOptions own = tflite::BuiltinOptions_NONE;
    switch (SerializedBuiltinCode(*serialized.model, *op)) {
      case tflite::BuiltinOperator_ADD:
        own = tflite::BuiltinOptions_AddOptions;
        break;
      case tflite::BuiltinOperator_SUB:
        own = tflite::BuiltinOptions_SubOptions;
        break;
      case tflite::BuiltinOperator_MUL:
        own = tflite::BuiltinOptions_MulOptions;
        break;
      case tflite::BuiltinOperator_DIV:
        own = tflite::BuiltinOptions_DivOptions;
        break;
      default:
        continue;
    }
    if (op->builtin_options() != nullptr &&
        op->builtin_options_type() != tflite::BuiltinOptions_NONE &&
        op->builtin_options_type() != own) {
      return false;
    }
  }
  return true;
}

// Whether no operand of an op of `serialized` is an external buffer of the
// model, the tensor `table_index` (the lookup's table) aside.
bool OperandsBesideTableAreNotExternal(const SerializedSubgraph& serialized,
                                       uint32_t table_index) {
  const auto* operators = serialized.subgraph->operators();
  if (operators == nullptr) return true;
  for (const tflite::Operator* op : *operators) {
    if (op == nullptr) return false;
    if (op->inputs() == nullptr) continue;
    for (const int32_t index : *op->inputs()) {
      if (index < 0 || static_cast<uint32_t>(index) == table_index) continue;
      const tflite::Tensor* tensor =
          SerializedTensor(serialized, static_cast<uint32_t>(index));
      if (tensor == nullptr || tensor->external_buffer() != 0) return false;
    }
  }
  return true;
}

// Reads, from the serialized subgraph `serialized`, where its tensor
// `tensor_index` keeps its bytes, when they are an external buffer of the
// model. LiteRT's graph API does not tell: the tensor's external buffer (its
// group, offset and length) is in the flatbuffer only, where the tensor is
// found by its index and must be the tensor the caller means, named `name`
// and with the dimensions of `type`. nullopt when the subgraph has no such
// tensor, and when the tensor's bytes are not exactly one unpacked external
// buffer in a named group.
std::optional<ExternalTensorBytes> FindExternalTensorBytes(
    const SerializedSubgraph& serialized, uint32_t tensor_index,
    absl::string_view name, const LiteRtRankedTensorType& type) {
  const tflite::Model* model = serialized.model;
  const tflite::Tensor* tensor = SerializedTensor(serialized, tensor_index);
  if (tensor == nullptr || tensor->shape() == nullptr ||
      tensor->shape()->size() != type.layout.rank ||
      (tensor->name() == nullptr ? absl::string_view()
                                 : tensor->name()->string_view()) != name) {
    return std::nullopt;
  }
  for (uint32_t d = 0; d < type.layout.rank; ++d) {
    if (tensor->shape()->Get(d) != type.layout.dimensions[d]) {
      return std::nullopt;
    }
  }
  const uint32_t external_id = tensor->external_buffer();
  if (external_id == 0 || model->external_buffers() == nullptr ||
      model->external_buffer_groups() == nullptr) {
    return std::nullopt;
  }
  const tflite::ExternalBuffer* external = nullptr;
  for (const tflite::ExternalBuffer* candidate : *model->external_buffers()) {
    if (candidate == nullptr || candidate->id() != external_id) continue;
    if (external != nullptr) return std::nullopt;  // not unique
    external = candidate;
  }
  if (external == nullptr ||
      external->group() >= model->external_buffer_groups()->size()) {
    return std::nullopt;
  }
  // A packed buffer does not hold the tensor's bytes as they are.
  if (external->packing() != nullptr &&
      !external->packing()->string_view().empty() &&
      external->packing()->string_view() != "unpacked") {
    return std::nullopt;
  }
  const tflite::ExternalBufferGroup* group =
      model->external_buffer_groups()->Get(external->group());
  if (group == nullptr || group->name() == nullptr ||
      group->name()->string_view().empty()) {
    return std::nullopt;
  }
  ExternalTensorBytes result;
  result.group = group->name()->str();
  result.offset = external->offset();
  result.length = external->length();
  return result;
}

bool ReadInt32ConstVector(LiteRtTensor tensor, std::vector<int32_t>* out) {
  LiteRtRankedTensorType type{};
  if (!GetRankedType(tensor, &type) ||
      type.element_type != kLiteRtElementTypeInt32) {
    return false;
  }
  const WeightBytesView bytes = GetWeightBytes(tensor);
  if (bytes.data == nullptr || bytes.size == 0 ||
      bytes.size % sizeof(int32_t) != 0) {
    return false;
  }
  const size_t count = bytes.size / sizeof(int32_t);
  out->resize(count);
  std::memcpy(out->data(), bytes.data, bytes.size);
  return true;
}

bool ReadInt32Scalar(LiteRtTensor tensor, int32_t* out) {
  std::vector<int32_t> vals;
  if (!ReadInt32ConstVector(tensor, &vals) || vals.size() != 1) {
    return false;
  }
  *out = vals[0];
  return true;
}

bool ReadFloat32Scalar(LiteRtTensor tensor, float* out) {
  LiteRtRankedTensorType type{};
  if (!GetRankedType(tensor, &type) ||
      type.element_type != kLiteRtElementTypeFloat32) {
    return false;
  }
  const WeightBytesView bytes = GetWeightBytes(tensor);
  if (bytes.data == nullptr || bytes.size != sizeof(float)) {
    return false;
  }
  std::memcpy(out, bytes.data, sizeof(float));
  return true;
}

bool GetDefiningOp(LiteRtTensor tensor, LiteRtOp* op, LiteRtOpCode* code) {
  bool has_def = false;
  LiteRtTensorDefiningOp def{};
  if (LiteRtGetTensorDefiningOp(tensor, &has_def, &def) != kLiteRtStatusOk ||
      !has_def || def.op == nullptr ||
      LiteRtGetOpCode(def.op, code) != kLiteRtStatusOk) {
    return false;
  }
  *op = def.op;
  return true;
}

bool IsShapeOnlyOp(LiteRtOpCode code) {
  return code == kLiteRtOpCodeTflReshape || code == kLiteRtOpCodeTflSqueeze ||
         code == kLiteRtOpCodeTflExpandDims;
}

// Whether `op` has exactly one output: the tensor a chain of ops is followed
// through is then all the op computes.
bool HasSingleOutput(LiteRtOp op) {
  LiteRtParamIndex num_outputs = 0;
  return LiteRtGetNumOpOutputs(op, &num_outputs) == kLiteRtStatusOk &&
         num_outputs == 1;
}

// Whether `tensor` is a constant whose bytes are in the model: it is not
// `sg_in`, the subgraph's input, no op computes it, and it has weights. A
// tensor without a defining op is not a constant by that alone: the subgraph
// input has none either, and neither has a tensor that the model gives no
// bytes. An empty constant (e.g. the shape of a reshape to a scalar) and a
// constant in an external buffer have no bytes here and are not recognized:
// such a graph keeps the compiled model.
bool IsModelConstant(LiteRtTensor tensor, LiteRtTensor sg_in) {
  if (tensor == nullptr || tensor == sg_in) return false;
  bool has_def = false;
  LiteRtTensorDefiningOp def{};
  if (LiteRtGetTensorDefiningOp(tensor, &has_def, &def) != kLiteRtStatusOk ||
      has_def) {
    return false;
  }
  const WeightBytesView bytes = GetWeightBytes(tensor);
  return bytes.data != nullptr && bytes.size != 0;
}

// Whether the shape op `op` (`IsShapeOnlyOp(code)`) gives the tensor at its
// input `data_arg` a shape that is the same for every token: the tensor is
// the op's data operand, input 0, and no other operand is computed at run
// time. A SQUEEZE has that one input (its dimensions are an option). An
// EXPAND_DIMS has its axis as a second input, and a RESHAPE may have its
// shape as one (else it is an option): a constant of the model. With an axis
// or a shape that depends on the token, the kernel rejects tokens that no
// probe covers (an axis above the rank), and with the tensor as the shape
// operand the op returns another tensor's data.
bool IsTokenIndependentShapeOp(LiteRtOp op, LiteRtOpCode code,
                               LiteRtParamIndex data_arg, LiteRtTensor sg_in) {
  LiteRtParamIndex num_inputs = 0;
  if (data_arg != 0 ||
      LiteRtGetNumOpInputs(op, &num_inputs) != kLiteRtStatusOk) {
    return false;
  }
  if (code == kLiteRtOpCodeTflSqueeze) return num_inputs == 1;
  if (code != kLiteRtOpCodeTflReshape && code != kLiteRtOpCodeTflExpandDims) {
    return false;
  }
  if (num_inputs == 1) return code == kLiteRtOpCodeTflReshape;
  LiteRtTensor operand = nullptr;
  return num_inputs == 2 &&
         LiteRtGetOpInput(op, 1, &operand) == kLiteRtStatusOk &&
         IsModelConstant(operand, sg_in);
}

// Whether `op`, an ADD, SUB, MUL or DIV (`code`), has no fused activation,
// which would clamp its result. An op that carries no options has none: that
// is TFLite's default, and what the getters report as "not found" (ADD) or as
// an invalid argument (the others). Any other failure is not understood (e.g.
// options that are not those of the op), and counts as an activation: every
// caller then keeps the compiled model.
bool HasNoFusedActivation(LiteRtOp op, LiteRtOpCode code) {
  uint32_t activation = 0;
  LiteRtStatus status = kLiteRtStatusErrorUnsupported;
  switch (code) {
    case kLiteRtOpCodeTflAdd:
      status = LiteRtGetAddFusedActivationOption(op, &activation);
      break;
    case kLiteRtOpCodeTflSub:
      status = LiteRtGetSubFusedActivationOption(op, &activation);
      break;
    case kLiteRtOpCodeTflMul:
      status = LiteRtGetMulFusedActivationOption(op, &activation);
      break;
    case kLiteRtOpCodeTflDiv:
      status = LiteRtGetDivFusedActivationOption(op, &activation);
      break;
    default:
      return false;
  }
  // 0 is `ActivationFunctionType_NONE`.
  if (status == kLiteRtStatusOk) return activation == 0;
  if (status == kLiteRtStatusErrorNotFound ||
      status == kLiteRtStatusErrorInvalidArgument) {
    return true;
  }
  ABSL_LOG(INFO) << "EmbeddingLookupText: the fused activation of an "
                    "arithmetic op cannot be read; keeping compiled model "
                    "path.";
  return false;
}

// Walks forward from `lookup_out` to `sg_out`, accepting only shape ops that
// take the walked tensor as their data and whose shape does not depend on the
// token (`IsTokenIndependentShapeOp()`; `sg_in` is the subgraph's input), and
// at most one scalar float32 multiply without a fused activation, each with
// one output. Reports whether there is a multiply in `has_mul_out`, its scalar
// in `multiplier_out`, and the ops walked in `ops_out`, from the lookup's
// output on.
bool MatchOutputSuffix(LiteRtTensor lookup_out, LiteRtTensor sg_out,
                       LiteRtTensor sg_in, bool* has_mul_out,
                       float* multiplier_out, std::vector<LiteRtOp>* ops_out) {
  float multiplier = 1.0f;
  bool seen_mul = false;
  LiteRtTensor cur = lookup_out;
  ops_out->clear();
  for (int hops = 0; hops < 8; ++hops) {
    if (cur == sg_out) {
      *has_mul_out = seen_mul;
      *multiplier_out = multiplier;
      return true;
    }
    LiteRtParamIndex num_uses = 0;
    if (LiteRtGetNumTensorUses(cur, &num_uses) != kLiteRtStatusOk ||
        num_uses != 1) {
      return false;
    }
    LiteRtOp user = nullptr;
    LiteRtParamIndex arg = 0;
    LiteRtOpCode code;
    if (LiteRtGetTensorUse(cur, 0, &user, &arg) != kLiteRtStatusOk ||
        LiteRtGetOpCode(user, &code) != kLiteRtStatusOk ||
        !HasSingleOutput(user)) {
      return false;
    }
    ops_out->push_back(user);
    if (IsShapeOnlyOp(code)) {
      // `arg` is the input of `user` that `cur` is: its data, not its shape
      // or axis operand.
      if (!IsTokenIndependentShapeOp(user, code, arg, sg_in) ||
          LiteRtGetOpOutput(user, 0, &cur) != kLiteRtStatusOk) {
        return false;
      }
      continue;
    }
    if (code == kLiteRtOpCodeTflMul && !seen_mul) {
      LiteRtParamIndex num_inputs = 0;
      LiteRtTensor other = nullptr;
      float scalar = 1.0f;
      // A fused activation (e.g. RELU) would clamp the product, which the
      // native path does not model. A MUL without options has none.
      if (!HasNoFusedActivation(user, code) ||
          LiteRtGetNumOpInputs(user, &num_inputs) != kLiteRtStatusOk ||
          num_inputs != 2 ||
          LiteRtGetOpInput(user, arg == 0 ? 1 : 0, &other) != kLiteRtStatusOk ||
          !ReadFloat32Scalar(other, &scalar) ||
          // With such a scalar the kernels would differ on every row.
          DiffersBetweenKernels(scalar) != 0 ||
          LiteRtGetOpOutput(user, 0, &cur) != kLiteRtStatusOk) {
        return false;
      }
      multiplier = scalar;
      seen_mul = true;
      continue;
    }
    return false;
  }
  return false;
}

// Whether `tensor` is a ranked tensor with one of the two integer element
// types between which a cast of a token ID is lossless.
bool IsInt32OrInt64Tensor(LiteRtTensor tensor) {
  LiteRtRankedTensorType type{};
  return GetRankedType(tensor, &type) &&
         (type.element_type == kLiteRtElementTypeInt32 ||
          type.element_type == kLiteRtElementTypeInt64);
}

bool IsInt32Tensor(LiteRtTensor tensor) {
  LiteRtRankedTensorType type{};
  return GetRankedType(tensor, &type) &&
         type.element_type == kLiteRtElementTypeInt32;
}

// Walks backwards from `indices` to `sg_in` for a single-token embedder,
// through the data operand (input 0) of shape ops whose shape does not depend
// on the token (`IsTokenIndependentShapeOp()`), lossless integer casts, and
// MAXIMUM(x, 0) non-negative clamping, each with one output. Reports the ops
// walked in `ops_out`, from the lookup's indices back.
bool MatchSingleTokenPrefix(LiteRtTensor indices, LiteRtTensor sg_in,
                            std::vector<LiteRtOp>* ops_out) {
  ops_out->clear();
  if (!IsInt32Tensor(sg_in) || !IsInt32Tensor(indices)) return false;
  LiteRtTensor cur = indices;
  for (int hops = 0; hops < 8; ++hops) {
    if (cur == sg_in) return true;
    LiteRtOp op = nullptr;
    LiteRtOpCode code;
    if (!GetDefiningOp(cur, &op, &code) || !HasSingleOutput(op)) return false;
    ops_out->push_back(op);
    if (IsShapeOnlyOp(code)) {
      // The walk continues through input 0, the op's data.
      if (!IsTokenIndependentShapeOp(op, code, /*data_arg=*/0, sg_in) ||
          LiteRtGetOpInput(op, 0, &cur) != kLiteRtStatusOk) {
        return false;
      }
      continue;
    }
    if (code == kLiteRtOpCodeTflCast) {
      // Only a cast between int32 and int64 is the identity on a token ID: a
      // cast through any other type (e.g. a float type, which cannot hold
      // every ID) changes the row that is looked up. The chain starts at an
      // int32 input and otherwise only holds shape ops and MAXIMUM(x, 0), so
      // widening to int64 and narrowing back is exact.
      LiteRtTensor cast_in = nullptr;
      if (LiteRtGetOpInput(op, 0, &cast_in) != kLiteRtStatusOk ||
          !IsInt32OrInt64Tensor(cast_in) || !IsInt32OrInt64Tensor(cur)) {
        return false;
      }
      cur = cast_in;
      continue;
    }
    if (code == kLiteRtOpCodeTflMaximum) {
      LiteRtParamIndex n = 0;
      LiteRtTensor a = nullptr;
      LiteRtTensor b = nullptr;
      if (LiteRtGetNumOpInputs(op, &n) != kLiteRtStatusOk || n != 2 ||
          LiteRtGetOpInput(op, 0, &a) != kLiteRtStatusOk ||
          LiteRtGetOpInput(op, 1, &b) != kLiteRtStatusOk) {
        return false;
      }
      int32_t c = -1;
      if (ReadInt32Scalar(b, &c) && c == 0) {
        cur = a;
        continue;
      }
      if (ReadInt32Scalar(a, &c) && c == 0) {
        cur = b;
        continue;
      }
    }
    return false;
  }
  return false;
}

// What the windowed n-gram hash graph computes, as the native path needs it.
struct WindowedNgramParams {
  int32_t eos_token_id = 0;
  size_t heads_per_ngram = 0;
  // [window_size], indexed by the distance from the current token.
  std::vector<uint64_t> multipliers;
  // [(window_size - 1) * heads_per_ngram], n-gram levels in graph order.
  std::vector<uint64_t> head_primes;
  std::vector<uint64_t> head_offsets;
  // [(window_size - 1) * heads_per_ngram]: what `ComputeWindowRows()` adds,
  // modulo the head's prime, to the remainder of a hash that has bit 63 set.
  // -2^64 mod prime for a head whose graph takes the hash as a
  // two's-complement int64, 0 for one that takes it as an unsigned integer.
  std::vector<uint64_t> head_top_bit_adjust;
};

// Strict structural matcher of the bit-decomposed windowed n-gram hash graph.
//
// The EMBEDDING_LOOKUP indices are evaluated symbolically, walking the graph
// backwards from the indices tensor to the subgraph input. Every tensor on the
// way gets a symbol from a closed set (below); an op that fits none of the
// rules, a constant with another value, a shape that would broadcast
// differently, an op with several outputs, a fused activation or a wrong
// element type rejects the graph. Every op that is evaluated, or consumed as
// part of a recognized lowering, is recorded, and the subgraph may contain no
// other op (besides the lookup and the output suffix).
//
// If `Match()` returns true then, for every window whose raw tokens are all
// below `kNgramTokenLimit` (negative ones included, i.e. exactly the windows
// the native path serves), the indices equal
// `NativeFastPath::ComputeWindowRows()` element for element, and no int32 op
// of the graph overflows: with a token `x < 10^6` and multiplier limbs
// `m <= 2047`, every limb accumulator is at most `999999 * 2047 + 2^20 - 1 <
// 2^31`; bit-parity sums are at most the window size; the weighted bit sums
// stay within the checked absolute column sums; residue sums are below
// `2 * 2^30`; and the rows are below the table's row count.
//
// Token symbols are flat lists of elements over window columns `c` (raw window
// `t`, `E` the EOS token, `s_c = t[c] < 0 ? E : t[c]`):
//   raw(c)     t[c]
//   neg(c)     t[c] < 0
//   tok(c, S)  E if s_j == E for some j in S, else s_c
//   eosp(S)    s_j == E for some j in S
// A token enters the hash only as a single tok(c, S) with S exactly the
// columns strictly between `c` and the current token, which is
// `ComputeWindowRows()`' EOS propagation rule.
//
// Hash symbols (`x` the token of column `c`, `M` the multiplier bits recovered
// so far, `P = x * M mod 2^64`):
//   prod(c, m)                x * m
//   acc(c, k, M)              v_k = floor(x * M / 2^(11 k))
//   limb(c, k, M)             v_k mod 2^11 (k <= 4), v_5 mod 2^9
//   carry(c, k, M)            floor(v_k / 2^11)
//   limbs(c, M)               the 6 limbs of P, low first
//   shift(c, M) / rem(c, M)   66 elements at 11 l + b: limb_l >> b resp.
//                             limb_l mod 2^b
//   par(A, exact)             66 ints, element i congruent mod 2 to the XOR
//                             over (c, M) in A of bit i of P; `exact`: it is
//                             that bit
//   half(A, hi)               bits [33 hi, 33 hi + 33) of X = XOR of the P
//   wprod / wsum(A, hi, W)    bit_i * W[i][h], and its sum over i
//   res(A, hi, primes)        (sum_i bit_(i + 33 hi) w(i + 33 hi)) mod prime,
//                             w(j) = 2^j, except w(63) = -2^63 in the heads
//                             flagged top_negative
//   ressum / hash(A, primes)  res_lo + res_hi, and X mod prime, X taken as an
//                             unsigned 64-bit integer, or as a
//                             two's-complement int64 in the top_negative heads
//   rows(groups)              per group: offset[h] + hash[h]
class WindowedNgramMatcher {
 public:
  WindowedNgramMatcher(LiteRtTensor sg_in, size_t window_size,
                       uint64_t num_rows)
      : sg_in_(sg_in), window_(window_size), num_rows_(num_rows) {}

  // `suffix_ops` are the ops between the lookup's output and the subgraph
  // output (see `MatchOutputSuffix`).
  bool Match(LiteRtSubgraph subgraph, LiteRtOp lookup_op,
             const std::vector<LiteRtOp>& suffix_ops,
             WindowedNgramParams* params) {
    if (window_ < 2 || window_ > kMaxWindow) return false;
    LiteRtParamIndex num_ops = 0;
    if (LiteRtGetNumSubgraphOps(subgraph, &num_ops) != kLiteRtStatusOk ||
        num_ops == 0 || num_ops > kMaxOps) {
      return false;
    }
    ops_.resize(num_ops);
    const Op* lookup = nullptr;
    for (LiteRtParamIndex i = 0; i < num_ops; ++i) {
      Op& op = ops_[i];
      LiteRtParamIndex num_inputs = 0;
      LiteRtParamIndex num_outputs = 0;
      if (LiteRtGetSubgraphOp(subgraph, i, &op.op) != kLiteRtStatusOk ||
          LiteRtGetOpCode(op.op, &op.code) != kLiteRtStatusOk ||
          LiteRtGetNumOpInputs(op.op, &num_inputs) != kLiteRtStatusOk ||
          LiteRtGetNumOpOutputs(op.op, &num_outputs) != kLiteRtStatusOk ||
          num_outputs != 1 ||
          LiteRtGetOpOutput(op.op, 0, &op.out) != kLiteRtStatusOk ||
          op.out == nullptr) {
        return false;
      }
      op.in.resize(num_inputs);
      for (LiteRtParamIndex j = 0; j < num_inputs; ++j) {
        if (LiteRtGetOpInput(op.op, j, &op.in[j]) != kLiteRtStatusOk ||
            op.in[j] == nullptr) {
          return false;
        }
      }
      if (op.op == lookup_op) lookup = &op;
    }
    for (const Op& op : ops_) {
      if (!producer_.emplace(op.out, &op).second) return false;
    }
    if (lookup == nullptr || lookup->in.size() != 2) return false;

    const Sym* rows = Eval(lookup->in[0]);
    if (rows == nullptr || rows->kind != Kind::kRows ||
        rows->groups.size() != window_ - 1 || !eos_.has_value()) {
      return false;
    }
    // N-gram level `g` hashes the current token and the `g + 1` tokens before
    // it, every column with one multiplier across the levels.
    const size_t heads = rows->groups[0].primes.size();
    std::vector<std::optional<uint64_t>> multipliers(window_);
    params->head_primes.clear();
    params->head_offsets.clear();
    params->head_top_bit_adjust.clear();
    for (size_t g = 0; g < rows->groups.size(); ++g) {
      const Group& group = rows->groups[g];
      if (heads == 0 || group.primes.size() != heads ||
          group.offsets.size() != heads ||
          group.top_negative.size() != heads || group.terms.size() != g + 2) {
        return false;
      }
      for (size_t i = 0; i < group.terms.size(); ++i) {
        // Terms are sorted by column: exactly the last `g + 2` columns.
        const Term& term = group.terms[i];
        if (term.col != window_ - 2 - g + i) return false;
        if (multipliers[term.col].has_value() &&
            *multipliers[term.col] != term.mult) {
          return false;
        }
        multipliers[term.col] = term.mult;
      }
      for (size_t h = 0; h < heads; ++h) {
        const uint64_t prime = static_cast<uint64_t>(group.primes[h]);
        params->head_primes.push_back(prime);
        params->head_offsets.push_back(static_cast<uint64_t>(group.offsets[h]));
        // -2^64 mod prime (see ComputeWindowRows()).
        params->head_top_bit_adjust.push_back(
            group.top_negative[h] != 0 ? (prime - Pow2Mod(64, prime)) % prime
                                       : 0);
      }
    }
    // Nothing else in the graph: every op is the lookup, part of the output
    // suffix, or was accounted for above, and is only one of the three.
    absl::flat_hash_set<LiteRtOp> suffix;
    for (LiteRtOp op : suffix_ops) {
      if (op == lookup->op || visited_.contains(op) ||
          !suffix.insert(op).second) {
        return false;
      }
    }
    if (visited_.contains(lookup->op) ||
        visited_.size() + 1 + suffix.size() != ops_.size()) {
      return false;
    }
    params->eos_token_id = *eos_;
    params->heads_per_ngram = heads;
    params->multipliers.assign(window_, 0);
    for (size_t s = 0; s < window_; ++s) {
      const std::optional<uint64_t>& mult = multipliers[window_ - 1 - s];
      if (!mult.has_value()) return false;
      params->multipliers[s] = *mult;
    }
    return true;
  }

 private:
  // Column sets are bit masks.
  static constexpr size_t kMaxWindow = 16;
  static constexpr size_t kMaxOps = 1 << 16;
  static constexpr size_t kMaxElements = 1 << 20;
  static constexpr int kMaxDepth = 256;
  // Bits of a 64-bit product in 6 base-2048 limbs.
  static constexpr size_t kLimbs = 6;
  static constexpr size_t kLimbBits = 11;
  static constexpr size_t kBits = kLimbs * kLimbBits;
  static constexpr size_t kHalfBits = kBits / 2;
  // The top bit of the 64-bit hash: the sign bit of a two's-complement int64.
  static constexpr size_t kTopBit = 63;

  enum class Kind {
    kToks,
    kProd,
    kAcc,
    kLimb,
    kCarry,
    kLimbs,
    kShift,
    kRem,
    kPar,
    kHalf,
    kWprod,
    kWsum,
    kRes,
    kRessum,
    kHash,
    kRows,
  };
  enum class TokKind { kRaw, kNeg, kTok, kEosp };
  struct Tok {
    TokKind kind;
    // The column (unused for kEosp).
    size_t col;
    // The columns whose EOS resets this token (kTok) or makes this predicate
    // true (kEosp).
    uint32_t set;
  };
  // A token column hashed with a multiplier.
  struct Term {
    size_t col;
    uint64_t mult;
    bool operator==(const Term& other) const {
      return col == other.col && mult == other.mult;
    }
  };
  struct Group {
    std::vector<Term> terms;
    std::vector<int32_t> primes;
    std::vector<int32_t> offsets;
    // Per head, whether bit 63 of the hash is weighed -2^63 rather than 2^63.
    std::vector<uint8_t> top_negative;
  };
  struct Sym {
    Kind kind = Kind::kToks;
    // kToks.
    std::vector<Tok> toks;
    // kProd (mult: the multiplier limb), kAcc / kLimb / kCarry (limb index
    // `limb`), kLimbs / kShift / kRem.
    size_t col = 0;
    size_t limb = 0;
    uint64_t mult = 0;
    // kPar .. kHash: the hashed terms, sorted by column.
    std::vector<Term> terms;
    bool exact = false;
    bool hi = false;
    // kWprod / kWsum: the [kHalfBits, heads] weight table.
    std::vector<int32_t> weights;
    size_t heads = 0;
    // kRes / kRessum / kHash.
    std::vector<int32_t> primes;
    // kRes (of the high half) / kRessum / kHash: per head, whether bit 63 is
    // weighed -2^63 rather than 2^63.
    std::vector<uint8_t> top_negative;
    // kRows.
    std::vector<Group> groups;
  };
  struct Op {
    LiteRtOp op = nullptr;
    LiteRtOpCode code = kLiteRtOpCodeTflAdd;
    std::vector<LiteRtTensor> in;
    LiteRtTensor out = nullptr;
  };
  struct Shape {
    LiteRtElementType type = kLiteRtElementTypeNone;
    std::vector<int32_t> dims;
    size_t count = 0;
  };
  enum class Tri { kNo, kYes, kReject };

  // --- Tensor helpers --------------------------------------------------------

  static bool GetShape(LiteRtTensor tensor, Shape* shape) {
    LiteRtRankedTensorType type{};
    if (tensor == nullptr || !GetRankedType(tensor, &type)) return false;
    shape->type = type.element_type;
    shape->dims.assign(type.layout.dimensions,
                       type.layout.dimensions + type.layout.rank);
    size_t count = 1;
    for (int32_t dim : shape->dims) {
      if (dim <= 0 || count > kMaxElements / static_cast<size_t>(dim)) {
        return false;
      }
      count *= static_cast<size_t>(dim);
    }
    shape->count = count;
    return true;
  }

  // The element count of `tensor`, or 0 (which matches nothing) if unknown.
  static size_t Count(LiteRtTensor tensor) {
    Shape shape;
    return GetShape(tensor, &shape) ? shape.count : 0;
  }

  // `n` elements along the last dimension, every other dimension 1.
  static bool VecLike(LiteRtTensor tensor, size_t n) {
    Shape shape;
    if (!GetShape(tensor, &shape) || shape.count != n) return false;
    for (size_t i = 0; i + 1 < shape.dims.size(); ++i) {
      if (shape.dims[i] != 1) return false;
    }
    return true;
  }

  // The last two dimensions are `rows`, `cols`, every other dimension 1.
  static bool Mat(LiteRtTensor tensor, size_t rows, size_t cols) {
    Shape shape;
    if (!GetShape(tensor, &shape) || shape.dims.size() < 2) return false;
    const size_t rank = shape.dims.size();
    if (static_cast<size_t>(shape.dims[rank - 2]) != rows ||
        static_cast<size_t>(shape.dims[rank - 1]) != cols) {
      return false;
    }
    for (size_t i = 0; i + 2 < rank; ++i) {
      if (shape.dims[i] != 1) return false;
    }
    return true;
  }

  // The values of an int32 constant tensor (not an op output, not the subgraph
  // input, weights of exactly its element count), or nullptr.
  const std::vector<int32_t>* Const(LiteRtTensor tensor) {
    if (tensor == nullptr || tensor == sg_in_ || producer_.contains(tensor)) {
      return nullptr;
    }
    if (auto it = consts_.find(tensor); it != consts_.end()) {
      return it->second.get();
    }
    std::unique_ptr<std::vector<int32_t>> values;
    Shape shape;
    if (GetShape(tensor, &shape) && shape.type == kLiteRtElementTypeInt32) {
      const WeightBytesView bytes = GetWeightBytes(tensor);
      if (bytes.data != nullptr &&
          bytes.size == shape.count * sizeof(int32_t)) {
        values = std::make_unique<std::vector<int32_t>>(shape.count);
        std::memcpy(values->data(), bytes.data, bytes.size);
      }
    }
    const std::vector<int32_t>* result = values.get();
    consts_.emplace(tensor, std::move(values));
    return result;
  }

  // A constant whose elements all equal `value`.
  bool AllEq(LiteRtTensor tensor, int32_t value) {
    const std::vector<int32_t>* values = Const(tensor);
    if (values == nullptr || values->empty()) return false;
    for (int32_t v : *values) {
      if (v != value) return false;
    }
    return true;
  }

  // A constant with exactly the values `expected`.
  bool ConstEquals(LiteRtTensor tensor, const std::vector<int32_t>& expected) {
    const std::vector<int32_t>* values = Const(tensor);
    return values != nullptr && *values == expected;
  }

  static bool IsSingle(const std::vector<int32_t>& values, int32_t value) {
    return values.size() == 1 && values[0] == value;
  }

  static bool AllPositive(const std::vector<int32_t>& values) {
    if (values.empty()) return false;
    for (int32_t v : values) {
      if (v <= 0) return false;
    }
    return true;
  }

  // The divisors of the bit decomposition: 1, 2, 4, ..., 2^10.
  static bool IsBitDivisors(const std::vector<int32_t>& values) {
    if (values.size() != kLimbBits) return false;
    for (size_t b = 0; b < kLimbBits; ++b) {
      if (values[b] != (int32_t{1} << b)) return false;
    }
    return true;
  }

  // The op producing `tensor`, if any, optionally only if it is a `code` op.
  const Op* OpOf(LiteRtTensor tensor) const {
    auto it = producer_.find(tensor);
    return it == producer_.end() ? nullptr : it->second;
  }
  const Op* OpOf(LiteRtTensor tensor, LiteRtOpCode code) const {
    const Op* op = OpOf(tensor);
    return op != nullptr && op->code == code ? op : nullptr;
  }

  // A fused activation would clamp the int32 result. An op that carries no
  // options has none; one whose options cannot be read is rejected
  // (`HasNoFusedActivation()`).
  static bool NoFusedActivation(const Op& op) {
    return HasNoFusedActivation(op.op, op.code);
  }

  // --- Symbol helpers --------------------------------------------------------

  // The columns strictly between `col` and the current token (the last
  // column): an EOS in any of them resets the token of `col`.
  uint32_t ExpectedResets(size_t col) const {
    uint32_t set = 0;
    for (size_t j = col + 1; j + 1 < window_; ++j) set |= uint32_t{1} << j;
    return set;
  }

  // The EOS token is one value for the whole graph: `tensor` is a constant of
  // 1 or `n` equal elements holding it.
  bool EosConst(LiteRtTensor tensor, size_t n) {
    const std::vector<int32_t>* values = Const(tensor);
    if (values == nullptr || (values->size() != 1 && values->size() != n)) {
      return false;
    }
    const int32_t eos = (*values)[0];
    for (int32_t v : *values) {
      if (v != eos) return false;
    }
    if (!eos_.has_value()) {
      if (eos < 0 || eos >= kNgramTokenLimit) return false;
      eos_ = eos;
    }
    return eos == *eos_;
  }

  // Whether `sym` is one token as the hash takes it: a single tok(c, S), which
  // must then have exactly the expected resets.
  Tri SingleTok(const Sym& sym, size_t* col) const {
    if (sym.kind != Kind::kToks || sym.toks.size() != 1 ||
        sym.toks[0].kind != TokKind::kTok) {
      return Tri::kNo;
    }
    if (sym.toks[0].set != ExpectedResets(sym.toks[0].col)) {
      return Tri::kReject;
    }
    *col = sym.toks[0].col;
    return Tri::kYes;
  }

  // Whether `sym` is a limb accumulator `v_k` of column `col`.
  Tri AsAcc(const Sym& sym, size_t* col, size_t* limb, uint64_t* mult) const {
    switch (sym.kind) {
      case Kind::kProd:
        *col = sym.col;
        *limb = 0;
        *mult = sym.mult;
        return Tri::kYes;
      case Kind::kToks: {
        const Tri single = SingleTok(sym, col);
        if (single == Tri::kYes) {
          *limb = 0;
          *mult = 1;
        }
        return single;
      }
      case Kind::kAcc:
        *col = sym.col;
        *limb = sym.limb;
        *mult = sym.mult;
        return Tri::kYes;
      case Kind::kCarry:
        *col = sym.col;
        *limb = sym.limb + 1;
        *mult = sym.mult;
        return Tri::kYes;
      default:
        return Tri::kNo;
    }
  }

  static bool AllToks(const std::vector<Tok>& toks, TokKind kind) {
    for (const Tok& tok : toks) {
      if (tok.kind != kind) return false;
    }
    return true;
  }

  // 2^exponent mod modulus, for 0 < modulus <= 2^30.
  static uint64_t Pow2Mod(size_t exponent, uint64_t modulus) {
    uint64_t value = 1 % modulus;
    for (size_t i = 0; i < exponent; ++i) value = (value * 2) % modulus;
    return value;
  }

  // --- Evaluation ------------------------------------------------------------

  // The symbol of `tensor`, or nullptr if the graph is rejected.
  const Sym* Eval(LiteRtTensor tensor) {
    if (auto it = memo_.find(tensor); it != memo_.end()) {
      return it->second.get();
    }
    auto sym = std::make_unique<Sym>();
    if (tensor == sg_in_) {
      Shape shape;
      if (!GetShape(tensor, &shape) ||
          shape.type != kLiteRtElementTypeInt32 || !VecLike(tensor, window_)) {
        return nullptr;
      }
      sym->kind = Kind::kToks;
      for (size_t c = 0; c < window_; ++c) {
        sym->toks.push_back(Tok{TokKind::kRaw, c, 0});
      }
    } else {
      const Op* op = OpOf(tensor);
      // Neither the input nor an op output, a cycle, or too deep.
      if (op == nullptr || depth_ >= kMaxDepth ||
          !in_progress_.insert(tensor).second) {
        return nullptr;
      }
      ++depth_;
      const bool ok = EvalOp(*op, sym.get());
      --depth_;
      in_progress_.erase(tensor);
      if (!ok) return nullptr;
      const bool is_predicate =
          sym->kind == Kind::kToks && !sym->toks.empty() &&
          (sym->toks[0].kind == TokKind::kNeg ||
           sym->toks[0].kind == TokKind::kEosp);
      Shape shape;
      if (!GetShape(tensor, &shape) ||
          shape.type != (is_predicate ? kLiteRtElementTypeBool
                                      : kLiteRtElementTypeInt32)) {
        return nullptr;
      }
      visited_.insert(op->op);
    }
    const Sym* result = sym.get();
    memo_.emplace(tensor, std::move(sym));
    return result;
  }

  // floor(x / d) for a non-negative `x` and a positive constant `d`: the carry
  // of a limb accumulator, or the bit shifts of the limbs.
  bool FloorDiv(LiteRtTensor x, LiteRtTensor d, Sym* out) {
    const Sym* sx = Eval(x);
    const std::vector<int32_t>* divisor = Const(d);
    if (sx == nullptr || divisor == nullptr) return false;
    size_t col = 0;
    size_t limb = 0;
    uint64_t mult = 0;
    const Tri acc = AsAcc(*sx, &col, &limb, &mult);
    if (acc == Tri::kReject) return false;
    if (acc == Tri::kYes) {
      if (limb > 4 || !IsSingle(*divisor, 2048)) return false;
      out->kind = Kind::kCarry;
      out->col = col;
      out->limb = limb;
      out->mult = mult;
      return true;
    }
    if (sx->kind == Kind::kLimbs) {
      if (!Mat(x, kLimbs, 1) || !IsBitDivisors(*divisor) ||
          !VecLike(d, kLimbBits)) {
        return false;
      }
      out->kind = Kind::kShift;
      out->col = sx->col;
      out->mult = sx->mult;
      return true;
    }
    return false;
  }

  bool EvalSelect(const Op& op, Sym* out) {
    if (op.in.size() != 3) return false;
    const LiteRtTensor cond = op.in[0];
    const LiteRtTensor true_value = op.in[1];
    const LiteRtTensor false_value = op.in[2];

    if (const Op* div = OpOf(false_value, kLiteRtOpCodeTflDiv)) {
      // The lowering of floor(x / d):
      //   SELECT(LOGICAL_AND(NOT_EQUAL(SIGN(x), 1),
      //                      NOT_EQUAL(FLOOR_MOD(x, d), 0)),
      //          SUB(DIV(x, d), 1), DIV(x, d))
      // which is DIV(x, d) because x >= 0: the remainder of 0 is 0 and the
      // sign of a positive x is 1, so the condition is never true.
      if (div->in.size() != 2 || !NoFusedActivation(*div)) return false;
      const LiteRtTensor x = div->in[0];
      const LiteRtTensor d = div->in[1];
      const std::vector<int32_t>* divisor = Const(d);
      if (divisor == nullptr || !AllPositive(*divisor)) return false;
      const Op* sub = OpOf(true_value, kLiteRtOpCodeTflSub);
      if (sub == nullptr || sub->in.size() != 2 ||
          sub->in[0] != false_value || !AllEq(sub->in[1], 1) ||
          !NoFusedActivation(*sub)) {
        return false;
      }
      const Op* both = OpOf(cond, kLiteRtOpCodeTflLogicalAnd);
      if (both == nullptr || both->in.size() != 2) return false;
      visited_.insert(both->op);
      // One operand tests the sign, the other the remainder; the operands of
      // the NOT_EQUALs may come in either order.
      bool sign_seen = false;
      bool rem_seen = false;
      for (LiteRtTensor operand : both->in) {
        const Op* ne = OpOf(operand, kLiteRtOpCodeTflNotEqual);
        if (ne == nullptr || ne->in.size() != 2) return false;
        visited_.insert(ne->op);
        LiteRtTensor a = ne->in[0];
        LiteRtTensor b = ne->in[1];
        if (Const(a) != nullptr) std::swap(a, b);
        if (const Op* sign = OpOf(a, kLiteRtOpCodeTflSign)) {
          if (sign_seen || sign->in.size() != 1 || sign->in[0] != x ||
              !AllEq(b, 1)) {
            return false;
          }
          visited_.insert(sign->op);
          sign_seen = true;
        } else {
          const Op* rem = OpOf(a, kLiteRtOpCodeTflFloorMod);
          if (rem == nullptr || rem_seen || !AllEq(b, 0) ||
              rem->in.size() != 2 || rem->in[0] != x ||
              !ConstEquals(rem->in[1], *divisor)) {
            return false;
          }
          // The FLOOR_MOD is an op of its own (a limb, or the limbs'
          // remainders): validated there.
          if (Eval(a) == nullptr) return false;
          rem_seen = true;
        }
      }
      if (!sign_seen || !rem_seen) return false;
      visited_.insert(div->op);
      visited_.insert(sub->op);
      if (!FloorDiv(x, d, out)) return false;
      return Count(op.out) == (out->kind == Kind::kShift ? kBits : 1);
    }

    const Sym* sf = Eval(false_value);
    if (sf == nullptr) return false;
    if (sf->kind == Kind::kToks) {
      // A token rewritten to EOS: where it is negative, or where a later
      // token (after its own rewrite) is EOS.
      const std::vector<Tok>& elems = sf->toks;
      const Sym* sc = Eval(cond);
      if (sc == nullptr || sc->kind != Kind::kToks ||
          !EosConst(true_value, elems.size()) ||
          Count(op.out) != elems.size()) {
        return false;
      }
      const std::vector<Tok>& conds = sc->toks;
      out->kind = Kind::kToks;
      if (AllToks(conds, TokKind::kNeg)) {
        if (conds.size() != elems.size()) return false;
        for (size_t i = 0; i < elems.size(); ++i) {
          if (elems[i].kind != TokKind::kRaw || elems[i].col != conds[i].col) {
            return false;
          }
          out->toks.push_back(Tok{TokKind::kTok, elems[i].col, 0});
        }
        return true;
      }
      if (!AllToks(conds, TokKind::kEosp) ||
          (conds.size() != 1 && conds.size() != elems.size()) ||
          !AllToks(elems, TokKind::kTok)) {
        return false;
      }
      for (size_t i = 0; i < elems.size(); ++i) {
        const uint32_t resets = conds[conds.size() > 1 ? i : 0].set;
        out->toks.push_back(
            Tok{TokKind::kTok, elems[i].col,
                (elems[i].set | resets) & ~(uint32_t{1} << elems[i].col)});
      }
      return true;
    }

    if (sf->kind == Kind::kRes || sf->kind == Kind::kHash) {
      // The non-negative fixup of a floored remainder `y`:
      //   SELECT(LOGICAL_AND(LESS(y, 0), NOT_EQUAL(y, 0)), ADD(y, primes), y)
      // which is `y`, as `y` is never negative.
      const LiteRtTensor y = false_value;
      const Op* both = OpOf(cond, kLiteRtOpCodeTflLogicalAnd);
      if (both == nullptr || both->in.size() != 2) return false;
      visited_.insert(both->op);
      bool negative_seen = false;
      bool nonzero_seen = false;
      for (LiteRtTensor operand : both->in) {
        if (const Op* less = OpOf(operand, kLiteRtOpCodeTflLess)) {
          if (negative_seen || less->in.size() != 2 || less->in[0] != y ||
              !AllEq(less->in[1], 0)) {
            return false;
          }
          visited_.insert(less->op);
          negative_seen = true;
        } else if (const Op* greater =
                       OpOf(operand, kLiteRtOpCodeTflGreater)) {
          if (negative_seen || greater->in.size() != 2 ||
              greater->in[1] != y || !AllEq(greater->in[0], 0)) {
            return false;
          }
          visited_.insert(greater->op);
          negative_seen = true;
        } else {
          const Op* ne = OpOf(operand, kLiteRtOpCodeTflNotEqual);
          if (ne == nullptr || nonzero_seen || ne->in.size() != 2 ||
              !((ne->in[0] == y && AllEq(ne->in[1], 0)) ||
                (ne->in[1] == y && AllEq(ne->in[0], 0)))) {
            return false;
          }
          visited_.insert(ne->op);
          nonzero_seen = true;
        }
      }
      if (!negative_seen || !nonzero_seen) return false;
      const Op* add = OpOf(true_value, kLiteRtOpCodeTflAdd);
      if (add == nullptr || add->in.size() != 2 || !NoFusedActivation(*add) ||
          !((add->in[0] == y && ConstEquals(add->in[1], sf->primes)) ||
            (add->in[1] == y && ConstEquals(add->in[0], sf->primes)))) {
        return false;
      }
      visited_.insert(add->op);
      if (Count(op.out) != sf->primes.size()) return false;
      *out = *sf;
      return true;
    }
    return false;
  }

  bool EvalSlice(const Op& op, Sym* out) {
    if (op.in.size() != 3) return false;
    const LiteRtTensor x = op.in[0];
    const Sym* sx = Eval(x);
    const std::vector<int32_t>* begin = Const(op.in[1]);
    const std::vector<int32_t>* size = Const(op.in[2]);
    Shape shape;
    if (sx == nullptr || begin == nullptr || size == nullptr ||
        !GetShape(x, &shape) || shape.dims.empty() ||
        begin->size() != shape.dims.size() ||
        size->size() != shape.dims.size()) {
      return false;
    }
    // Only along the last dimension.
    for (size_t i = 0; i + 1 < begin->size(); ++i) {
      if ((*begin)[i] != 0 || (*size)[i] != 1) return false;
    }
    const int64_t first = begin->back();
    const int64_t length = size->back();
    if (sx->kind == Kind::kToks) {
      const size_t n = sx->toks.size();
      if (!VecLike(x, n) || first < 0 || length < 1 ||
          first + length > static_cast<int64_t>(n) ||
          Count(op.out) != static_cast<size_t>(length)) {
        return false;
      }
      out->kind = Kind::kToks;
      out->toks.assign(sx->toks.begin() + first,
                       sx->toks.begin() + first + length);
      return true;
    }
    if (sx->kind == Kind::kPar) {
      // The low or the high half of the bits of an XOR.
      const int64_t half = static_cast<int64_t>(kHalfBits);
      if (!sx->exact || !VecLike(x, kBits) || length != half ||
          (first != 0 && first != half) || Count(op.out) != kHalfBits) {
        return false;
      }
      out->kind = Kind::kHalf;
      out->terms = sx->terms;
      out->hi = first == half;
      return true;
    }
    return false;
  }

  bool EvalFloorMod(const Op& op, Sym* out) {
    if (op.in.size() != 2) return false;
    const LiteRtTensor x = op.in[0];
    const LiteRtTensor d = op.in[1];
    const std::vector<int32_t>* modulus = Const(d);
    if (modulus == nullptr || !AllPositive(*modulus)) return false;
    const Sym* sx = Eval(x);
    if (sx == nullptr) return false;
    size_t col = 0;
    size_t limb = 0;
    uint64_t mult = 0;
    const Tri acc = AsAcc(*sx, &col, &limb, &mult);
    if (acc == Tri::kReject) return false;
    if (acc == Tri::kYes) {
      // A limb: 11 bits, the last one the 9 bits left of 64.
      if (limb > 5 || !IsSingle(*modulus, limb <= 4 ? 2048 : 512) ||
          Count(op.out) != 1) {
        return false;
      }
      out->kind = Kind::kLimb;
      out->col = col;
      out->limb = limb;
      out->mult = mult;
      return true;
    }
    switch (sx->kind) {
      case Kind::kLimbs:
        // Only used inside the floor-div lowering of the bit shifts.
        if (!Mat(x, kLimbs, 1) || !IsBitDivisors(*modulus) ||
            !VecLike(d, kLimbBits) || Count(op.out) != kBits) {
          return false;
        }
        out->kind = Kind::kRem;
        out->col = sx->col;
        out->mult = sx->mult;
        return true;
      case Kind::kShift:
        if (!IsSingle(*modulus, 2) || Count(op.out) != kBits) return false;
        out->kind = Kind::kPar;
        out->terms = {Term{sx->col, sx->mult}};
        out->exact = true;
        return true;
      case Kind::kPar:
        if (!IsSingle(*modulus, 2) || Count(op.out) != kBits) return false;
        out->kind = Kind::kPar;
        out->terms = sx->terms;
        out->exact = true;
        return true;
      case Kind::kWsum: {
        const size_t heads = sx->heads;
        if (modulus->size() != heads || !VecLike(d, heads) ||
            Count(op.out) != heads) {
          return false;
        }
        out->top_negative.assign(heads, 0);
        for (size_t h = 0; h < heads; ++h) {
          const int64_t prime = (*modulus)[h];
          if (prime > (int64_t{1} << 30)) return false;
          const uint64_t uprime = static_cast<uint64_t>(prime);
          int64_t column_sum = 0;
          for (size_t b = 0; b < kHalfBits; ++b) {
            // Any representative of a weight mod prime gives the same reduced
            // sum (FLOOR_MOD is non-negative for a positive modulus); the
            // bound on the column's absolute sum rules out int32 overflow.
            const size_t bit = b + (sx->hi ? kHalfBits : 0);
            const int64_t weight = sx->weights[b * heads + h];
            const uint64_t residue =
                static_cast<uint64_t>(((weight % prime) + prime) % prime);
            const uint64_t power = Pow2Mod(bit, uprime);
            if (bit < kTopBit) {
              if (residue != power) return false;
            } else if (bit == kTopBit) {
              // 2^63: the hash is taken as an unsigned 64-bit integer. -2^63:
              // as a two's-complement int64, which is how a model converter
              // lowers a signed remainder. (One and the same weight only for
              // a modulus that divides 2^64, where the adjustment is 0.)
              if (residue != power) {
                if (residue != (uprime - power) % uprime) return false;
                out->top_negative[h] = 1;
              }
            } else {
              // Bits 64 and 65 are always 0: the last limb is taken modulo
              // 2^9, so it has no bits 9 and 10. They weigh what the bit
              // would, or nothing.
              if (weight != 0 && residue != power) return false;
            }
            column_sum += weight < 0 ? -weight : weight;
          }
          if (column_sum > std::numeric_limits<int32_t>::max()) return false;
        }
        out->kind = Kind::kRes;
        out->terms = sx->terms;
        out->hi = sx->hi;
        out->primes = *modulus;
        return true;
      }
      case Kind::kRessum:
        if (*modulus != sx->primes || Count(op.out) != modulus->size()) {
          return false;
        }
        out->kind = Kind::kHash;
        out->terms = sx->terms;
        out->primes = sx->primes;
        out->top_negative = sx->top_negative;
        return true;
      default:
        return false;
    }
  }

  bool EvalMul(const Op& op, Sym* out) {
    if (op.in.size() != 2 || !NoFusedActivation(op)) return false;
    LiteRtTensor a = op.in[0];
    LiteRtTensor b = op.in[1];
    if (Const(a) != nullptr) std::swap(a, b);
    const std::vector<int32_t>* factor = Const(b);
    if (factor == nullptr) return false;
    const Sym* sa = Eval(a);
    if (sa == nullptr) return false;
    size_t col = 0;
    const Tri single = SingleTok(*sa, &col);
    if (single == Tri::kReject) return false;
    if (single == Tri::kYes) {
      // A token times a multiplier limb.
      if (factor->size() != 1 || (*factor)[0] < 0 || (*factor)[0] > 2047 ||
          Count(op.out) != 1) {
        return false;
      }
      out->kind = Kind::kProd;
      out->col = col;
      out->mult = static_cast<uint64_t>((*factor)[0]);
      return true;
    }
    if (sa->kind == Kind::kHalf) {
      // Half of the hash bits times their weights per head.
      const size_t heads = factor->size() / kHalfBits;
      if (heads < 1 || factor->size() != kHalfBits * heads ||
          !Mat(a, kHalfBits, 1) || !Mat(b, kHalfBits, heads) ||
          Count(op.out) != kHalfBits * heads) {
        return false;
      }
      out->kind = Kind::kWprod;
      out->terms = sa->terms;
      out->hi = sa->hi;
      out->weights = *factor;
      out->heads = heads;
      return true;
    }
    return false;
  }

  bool EvalAdd(const Op& op, Sym* out) {
    if (op.in.size() != 2 || !NoFusedActivation(op)) return false;
    LiteRtTensor a = op.in[0];
    LiteRtTensor b = op.in[1];
    if (Const(a) != nullptr) std::swap(a, b);
    if (const std::vector<int32_t>* offsets = Const(b)) {
      // The row offsets of the heads of one n-gram level.
      const Sym* sa = Eval(a);
      if (sa == nullptr || sa->kind != Kind::kHash) return false;
      const size_t heads = sa->primes.size();
      if (offsets->size() != heads || !VecLike(b, heads) ||
          Count(op.out) != heads) {
        return false;
      }
      for (size_t h = 0; h < heads; ++h) {
        if ((*offsets)[h] < 0 ||
            static_cast<uint64_t>((*offsets)[h]) +
                    static_cast<uint64_t>(sa->primes[h]) >
                num_rows_) {
          return false;
        }
      }
      out->kind = Kind::kRows;
      out->groups.push_back(
          Group{sa->terms, sa->primes, *offsets, sa->top_negative});
      return true;
    }
    const Sym* sa = Eval(a);
    const Sym* sb = Eval(b);
    if (sa == nullptr || sb == nullptr) return false;
    if (sa->kind == Kind::kCarry) std::swap(sa, sb);
    if (sb->kind == Kind::kCarry) {
      // The next limb accumulator: the carry of the previous one plus the
      // token times this limb of the multiplier (the token itself for 1).
      size_t col = 0;
      uint64_t factor = 1;
      if (sa->kind == Kind::kProd) {
        col = sa->col;
        factor = sa->mult;
      } else if (SingleTok(*sa, &col) != Tri::kYes) {
        return false;
      }
      const size_t limb = sb->limb + 1;
      if (col != sb->col || limb > 5 || (limb == 5 && factor >= 512) ||
          Count(op.out) != 1) {
        return false;
      }
      out->kind = Kind::kAcc;
      out->col = col;
      out->limb = limb;
      out->mult = sb->mult + (factor << (kLimbBits * limb));
      return true;
    }
    if (sa->kind == Kind::kPar && sb->kind == Kind::kPar) {
      // The XOR of the bits of two disjoint sets of tokens, as a sum.
      if (Count(op.out) != kBits) return false;
      out->kind = Kind::kPar;
      out->terms = sa->terms;
      for (const Term& term : sb->terms) {
        for (const Term& other : sa->terms) {
          if (other.col == term.col) return false;
        }
        out->terms.push_back(term);
      }
      std::sort(
          out->terms.begin(), out->terms.end(),
          [](const Term& lhs, const Term& rhs) { return lhs.col < rhs.col; });
      out->exact = false;
      return true;
    }
    if (sa->kind == Kind::kRes && sb->kind == Kind::kRes) {
      // The residues of the low and of the high bits.
      if (!(sa->terms == sb->terms) || sa->primes != sb->primes ||
          sa->hi == sb->hi || Count(op.out) != sa->primes.size()) {
        return false;
      }
      out->kind = Kind::kRessum;
      out->terms = sa->terms;
      out->primes = sa->primes;
      // The high half says how bit 63 is weighed.
      out->top_negative = (sa->hi ? sa : sb)->top_negative;
      return true;
    }
    return false;
  }

  bool EvalConcatenation(const Op& op, Sym* out) {
    if (op.in.empty()) return false;
    std::vector<const Sym*> syms;
    syms.reserve(op.in.size());
    for (LiteRtTensor input : op.in) {
      const Sym* sym = Eval(input);
      if (sym == nullptr) return false;
      syms.push_back(sym);
    }
    if (syms[0]->kind == Kind::kLimb) {
      // The 6 limbs of one token's product, low first.
      if (syms.size() != kLimbs || Count(op.out) != kLimbs) return false;
      const size_t col = syms[kLimbs - 1]->col;
      const uint64_t mult = syms[kLimbs - 1]->mult;
      for (size_t k = 0; k < kLimbs; ++k) {
        const size_t bits = kLimbBits * (k + 1);
        const uint64_t expected =
            bits >= 64 ? mult : mult & ((uint64_t{1} << bits) - 1);
        if (syms[k]->kind != Kind::kLimb || !VecLike(op.in[k], 1) ||
            syms[k]->col != col || syms[k]->limb != k ||
            syms[k]->mult != expected) {
          return false;
        }
      }
      out->kind = Kind::kLimbs;
      out->col = col;
      out->mult = mult;
      return true;
    }
    if (syms[0]->kind == Kind::kRows) {
      // The rows of the n-gram levels, in order.
      size_t total = 0;
      out->kind = Kind::kRows;
      for (size_t i = 0; i < syms.size(); ++i) {
        const size_t n = Count(op.in[i]);
        if (syms[i]->kind != Kind::kRows || n == 0 || !VecLike(op.in[i], n)) {
          return false;
        }
        total += n;
        out->groups.insert(out->groups.end(), syms[i]->groups.begin(),
                           syms[i]->groups.end());
      }
      return Count(op.out) == total;
    }
    return false;
  }

  bool EvalOp(const Op& op, Sym* out) {
    switch (op.code) {
      case kLiteRtOpCodeTflReshape:
      case kLiteRtOpCodeTflSqueeze:
      case kLiteRtOpCodeTflExpandDims: {
        // Shape ops keep the symbol: the elements stay in order. The symbol
        // is that of input 0, the op's data; a shape or an axis operand is an
        // int32 constant of the model, and a SQUEEZE has none
        // (`IsTokenIndependentShapeOp()`).
        if (!IsTokenIndependentShapeOp(op.op, op.code, /*data_arg=*/0,
                                       sg_in_) ||
            (op.in.size() == 2 && Const(op.in[1]) == nullptr)) {
          return false;
        }
        const Sym* sym = Eval(op.in[0]);
        const size_t n = Count(op.in[0]);
        if (sym == nullptr || n == 0 || Count(op.out) != n) return false;
        *out = *sym;
        return true;
      }
      case kLiteRtOpCodeTflSlice:
        return EvalSlice(op, out);
      case kLiteRtOpCodeTflLess:
      case kLiteRtOpCodeTflGreater:
      case kLiteRtOpCodeTflLessEqual:
      case kLiteRtOpCodeTflGreaterEqual: {
        // A raw token is negative: x < 0, 0 > x, x <= -1 or -1 >= x.
        if (op.in.size() != 2) return false;
        const bool constant_first = op.code == kLiteRtOpCodeTflGreater ||
                                    op.code == kLiteRtOpCodeTflGreaterEqual;
        const LiteRtTensor x = op.in[constant_first ? 1 : 0];
        const LiteRtTensor bound = op.in[constant_first ? 0 : 1];
        const int32_t want = op.code == kLiteRtOpCodeTflLess ||
                                     op.code == kLiteRtOpCodeTflGreater
                                 ? 0
                                 : -1;
        const Sym* sx = Eval(x);
        if (sx == nullptr || sx->kind != Kind::kToks ||
            !AllToks(sx->toks, TokKind::kRaw)) {
          return false;
        }
        const size_t n = sx->toks.size();
        const std::vector<int32_t>* values = Const(bound);
        if (values == nullptr || (values->size() != 1 && values->size() != n) ||
            !AllEq(bound, want) || Count(op.out) != n) {
          return false;
        }
        out->kind = Kind::kToks;
        for (const Tok& tok : sx->toks) {
          out->toks.push_back(Tok{TokKind::kNeg, tok.col, 0});
        }
        return true;
      }
      case kLiteRtOpCodeTflEqual: {
        // A token (after its own rewrite) is EOS.
        if (op.in.size() != 2) return false;
        LiteRtTensor a = op.in[0];
        LiteRtTensor b = op.in[1];
        if (Const(a) != nullptr) std::swap(a, b);
        const Sym* sa = Eval(a);
        if (sa == nullptr || sa->kind != Kind::kToks ||
            !AllToks(sa->toks, TokKind::kTok) ||
            !EosConst(b, sa->toks.size()) ||
            Count(op.out) != sa->toks.size()) {
          return false;
        }
        out->kind = Kind::kToks;
        for (const Tok& tok : sa->toks) {
          out->toks.push_back(
              Tok{TokKind::kEosp, 0, tok.set | (uint32_t{1} << tok.col)});
        }
        return true;
      }
      case kLiteRtOpCodeTflLogicalOr: {
        if (op.in.size() != 2) return false;
        const Sym* sa = Eval(op.in[0]);
        const Sym* sb = Eval(op.in[1]);
        if (sa == nullptr || sb == nullptr || sa->kind != Kind::kToks ||
            sb->kind != Kind::kToks || sa->toks.size() != sb->toks.size() ||
            !AllToks(sa->toks, TokKind::kEosp) ||
            !AllToks(sb->toks, TokKind::kEosp) ||
            Count(op.out) != sa->toks.size()) {
          return false;
        }
        out->kind = Kind::kToks;
        for (size_t i = 0; i < sa->toks.size(); ++i) {
          out->toks.push_back(
              Tok{TokKind::kEosp, 0, sa->toks[i].set | sb->toks[i].set});
        }
        return true;
      }
      case kLiteRtOpCodeTflSelect:
      case kLiteRtOpCodeTflSelectV2:
        return EvalSelect(op, out);
      case kLiteRtOpCodeTflFloorDiv: {
        if (op.in.size() != 2) return false;
        const std::vector<int32_t>* divisor = Const(op.in[1]);
        if (divisor == nullptr || !AllPositive(*divisor) ||
            !FloorDiv(op.in[0], op.in[1], out)) {
          return false;
        }
        return Count(op.out) == (out->kind == Kind::kShift ? kBits : 1);
      }
      case kLiteRtOpCodeTflFloorMod:
        return EvalFloorMod(op, out);
      case kLiteRtOpCodeTflMul:
        return EvalMul(op, out);
      case kLiteRtOpCodeTflAdd:
        return EvalAdd(op, out);
      case kLiteRtOpCodeTflConcatenation:
        return EvalConcatenation(op, out);
      case kLiteRtOpCodeTflSum: {
        // The weighted bits summed over the bits, per head.
        if (op.in.size() != 2) return false;
        const LiteRtTensor x = op.in[0];
        const Sym* sx = Eval(x);
        if (sx == nullptr || sx->kind != Kind::kWprod) return false;
        const std::vector<int32_t>* axis = Const(op.in[1]);
        Shape shape;
        if (axis == nullptr || axis->size() != 1 || !GetShape(x, &shape) ||
            !Mat(x, kHalfBits, sx->heads) ||
            ((*axis)[0] != static_cast<int64_t>(shape.dims.size()) - 2 &&
             (*axis)[0] != -2) ||
            Count(op.out) != sx->heads) {
          return false;
        }
        *out = *sx;
        out->kind = Kind::kWsum;
        return true;
      }
      default:
        // Anything else, casts and identity-like ops included: nothing
        // unchecked may sit on the path.
        return false;
    }
  }

  const LiteRtTensor sg_in_;
  const size_t window_;
  const uint64_t num_rows_;
  std::vector<Op> ops_;
  absl::flat_hash_map<LiteRtTensor, const Op*> producer_;
  absl::flat_hash_map<LiteRtTensor, std::unique_ptr<std::vector<int32_t>>>
      consts_;
  absl::flat_hash_map<LiteRtTensor, std::unique_ptr<Sym>> memo_;
  absl::flat_hash_set<LiteRtTensor> in_progress_;
  absl::flat_hash_set<LiteRtOp> visited_;
  std::optional<int32_t> eos_;
  int depth_ = 0;
};

// True only if every op of `subgraph` other than `lookup_op` and the
// `suffix_ops` that `MatchOutputSuffix()` walked is part of the windowed
// n-gram hash computation that `WindowedNgramMatcher` recognizes, and the
// lookup's indices are exactly the native path's rows for `params`.
bool MatchWindowedNgramHash(LiteRtSubgraph subgraph, LiteRtTensor sg_in,
                            LiteRtOp lookup_op, size_t window_size,
                            uint64_t num_rows,
                            const std::vector<LiteRtOp>& suffix_ops,
                            WindowedNgramParams* params) {
  WindowedNgramMatcher matcher(sg_in, window_size, num_rows);
  return matcher.Match(subgraph, lookup_op, suffix_ops, params);
}

}  // namespace

struct EmbeddingLookupText::NativeFastPath {
  enum class Mode { kSingleToken, kWindowedNgramHash };
  enum class QuantKind { kNone, kPerChannelF32, kBlockWiseF16 };

  Mode mode = Mode::kSingleToken;
  LiteRtElementType element_type = kLiteRtElementTypeFloat32;
  QuantKind quant = QuantKind::kNone;
  uint64_t num_rows = 0;
  uint32_t row_dim = 0;
  size_t row_bytes = 0;
  uint32_t block_size = 0;
  uint32_t blocks_per_row = 0;
  const uint8_t* table_data = nullptr;
  std::unique_ptr<MemoryMappedFile> mapped_file;
  const float* scales_f32 = nullptr;
  const uint16_t* scales_f16 = nullptr;
  // Whether the graph multiplies the looked-up rows by a scalar, and the
  // scalar.
  bool has_output_mul = false;
  float output_multiplier = 1.0f;

  // Windowed n-gram hash parameters (only used in kWindowedNgramHash mode).
  size_t window_size = 1;
  size_t heads_per_ngram = 0;
  size_t total_heads = 0;
  int32_t eos_token_id = 0;
  std::vector<uint64_t> multipliers;   // [window_size]
  std::vector<uint64_t> head_primes;   // [total_heads]
  std::vector<uint64_t> head_offsets;  // [total_heads]
  // [total_heads]: added, modulo the head's prime, to the remainder of a hash
  // with bit 63 set: -2^64 mod prime for a head whose graph takes the hash as
  // a two's-complement int64, 0 for one that takes it as unsigned.
  std::vector<uint64_t> head_top_bit_adjust;

#if !defined(__EMSCRIPTEN__)
  // Serializes `RunParallel()` callers: the pool below runs one job at a time.
  // Never taken on the inline single-window / serial prefill paths.
  absl::Mutex run_mu;
  std::mutex pool_mu;
  std::condition_variable pool_cv;
  std::condition_variable done_cv;
  std::vector<std::thread> workers;
  bool pool_stop = false;
  uint64_t pool_epoch = 0;
  size_t active_tasks = 0;
  size_t active_done = 0;
  std::atomic<size_t> next_task{0};
  const std::function<void(size_t)>* active_fn = nullptr;
#endif

  ~NativeFastPath() {
#if !defined(__EMSCRIPTEN__)
    {
      std::lock_guard<std::mutex> lock(pool_mu);
      pool_stop = true;
    }
    pool_cv.notify_all();
    for (std::thread& t : workers) {
      if (t.joinable()) t.join();
    }
#endif
  }

  void RunParallel(size_t num_tasks, const std::function<void(size_t)>& fn) {
    if (num_tasks == 0) return;
#if defined(__EMSCRIPTEN__)
    for (size_t i = 0; i < num_tasks; ++i) fn(i);
#else
    if (num_tasks <= 1) {
      fn(0);
      return;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    const size_t max_workers =
        std::min<size_t>(std::max<unsigned>(hw, 4u), 16u);
    const size_t target_workers = std::min<size_t>(max_workers, num_tasks);
    if (target_workers <= 1) {
      for (size_t i = 0; i < num_tasks; ++i) fn(i);
      return;
    }
    // Concurrent multi-token prefills share one worker pool and one job slot
    // (`active_fn`, `active_tasks`, `active_done`, `next_task`).
    absl::MutexLock run_lock(run_mu);
    std::unique_lock<std::mutex> lock(pool_mu);
    if (workers.size() < target_workers) {
      const size_t existing = workers.size();
      workers.reserve(target_workers);
      for (size_t i = existing; i < target_workers; ++i) {
        workers.emplace_back([this]() { WorkerLoop(); });
      }
    }
    active_tasks = num_tasks;
    active_fn = &fn;
    active_done = 0;
    next_task.store(0, std::memory_order_relaxed);
    ++pool_epoch;
    const size_t expected_done = workers.size();
    lock.unlock();
    pool_cv.notify_all();
    lock.lock();
    done_cv.wait(lock, [this, expected_done]() {
      return active_done == expected_done;
    });
    active_fn = nullptr;
    active_tasks = 0;
#endif
  }

#if !defined(__EMSCRIPTEN__)
  void WorkerLoop() {
    uint64_t seen_epoch = 0;
    for (;;) {
      const std::function<void(size_t)>* fn = nullptr;
      size_t total = 0;
      {
        std::unique_lock<std::mutex> lock(pool_mu);
        pool_cv.wait(lock, [this, seen_epoch]() {
          return pool_stop || pool_epoch != seen_epoch;
        });
        if (pool_stop) return;
        seen_epoch = pool_epoch;
        fn = active_fn;
        total = active_tasks;
      }
      for (;;) {
        const size_t idx = next_task.fetch_add(1, std::memory_order_relaxed);
        if (idx >= total) break;
        (*fn)(idx);
      }
      {
        std::lock_guard<std::mutex> lock(pool_mu);
        ++active_done;
        if (active_done == workers.size()) {
          done_cv.notify_one();
        }
      }
    }
  }
#endif

  inline float ReadScale(uint64_t row, uint32_t blk) const {
    const uint64_t idx =
        quant == QuantKind::kPerChannelF32 ? row : (row * blocks_per_row + blk);
    if (quant == QuantKind::kBlockWiseF16) {
      return HalfBitsToFloat(scales_f16[idx]);
    }
    return scales_f32[idx];
  }

  // Writes row `row` of the table to `dst`, as the graph computes it. False
  // when the graph multiplies the row and an element or its product is a
  // float on which kernels differ (`ProductDiffersBetweenKernels()`): `dst`
  // then does not hold the row, and the caller leaves the token to the
  // compiled model, which runs the kernel the model was compiled with. The
  // native path never returns a float whose value depends on the
  // floating-point mode of the thread that computes it, so it does not matter
  // which thread started the threads of the prefill pool: a quotient of a
  // scale and a product of an element and a scale are normal floats or zero
  // (the scales are checked when the fast path is set up), and a product with
  // the graph's scalar that a flushing thread computes as another float than
  // IEEE arithmetic is one that returns false.
  [[nodiscard]] bool DequantizeRow(uint64_t row, float* dst) const {
    const uint8_t* row_ptr = table_data + row * row_bytes;
    if (element_type == kLiteRtElementTypeFloat32) {
      std::memcpy(dst, row_ptr, row_dim * sizeof(float));
    } else if (element_type == kLiteRtElementTypeInt8) {
      const auto* src8 = reinterpret_cast<const int8_t*>(row_ptr);
      for (uint32_t blk = 0; blk < blocks_per_row; ++blk) {
        const float scale = ReadScale(row, blk);
        const uint32_t start = blk * block_size;
        const uint32_t end = start + block_size;
        for (uint32_t j = start; j < end; ++j) {
          dst[j] = static_cast<float>(src8[j]) * scale;
        }
      }
    } else if (element_type == kLiteRtElementTypeInt4) {
      // Matches TFLite's Unpack4Bit (embedding_lookup.cc) bit-for-bit.
      for (uint32_t blk = 0; blk < blocks_per_row; ++blk) {
        const float scale0 = ReadScale(row, blk) / 16.0f;
        const uint32_t start = blk * block_size;
        const uint32_t end = start + block_size;
        const uint8_t* p = row_ptr + (start >> 1);
        for (uint32_t j = start; j < end; j += 2, ++p) {
          const uint8_t packed = *p;
          const int8_t v0 = static_cast<int8_t>(packed << 4);
          const int8_t v1 = static_cast<int8_t>(packed & 0xF0u);
          dst[j] = static_cast<float>(v0) * scale0;
          dst[j + 1] = static_cast<float>(v1) * scale0;
        }
      }
    } else if (element_type == kLiteRtElementTypeInt2) {
      // Matches TFLite's Unpack2Bit (embedding_lookup.cc) bit-for-bit.
      for (uint32_t blk = 0; blk < blocks_per_row; ++blk) {
        const float scale0 = ReadScale(row, blk) / 64.0f;
        const uint32_t start = blk * block_size;
        const uint32_t end = start + block_size;
        const uint8_t* p = row_ptr + (start >> 2);
        for (uint32_t j = start; j < end; j += 4, ++p) {
          const uint8_t packed = *p;
          const int8_t v0 = static_cast<int8_t>(packed << 6);
          const int8_t v1 = static_cast<int8_t>((packed << 4) & 0xC0u);
          const int8_t v2 = static_cast<int8_t>((packed << 2) & 0xC0u);
          const int8_t v3 = static_cast<int8_t>(packed & 0xC0u);
          dst[j] = static_cast<float>(v0) * scale0;
          dst[j + 1] = static_cast<float>(v1) * scale0;
          dst[j + 2] = static_cast<float>(v2) * scale0;
          dst[j + 3] = static_cast<float>(v3) * scale0;
        }
      }
    }
    if (!has_output_mul) return true;
    // In locals: `dst` may point anywhere as far as the compiler knows, and a
    // loop that reads its bound and its scalar from this object again after
    // every store is not vectorized.
    const uint32_t count = row_dim;
    const float multiplier = output_multiplier;
    uint32_t multiplier_bits = 0;
    std::memcpy(&multiplier_bits, &multiplier, sizeof(multiplier_bits));
    const uint32_t multiplier_is_nonzero =
        static_cast<uint32_t>((multiplier_bits & 0x7FFFFFFFu) != 0);
    uint32_t differs = 0;
    for (uint32_t j = 0; j < count; ++j) {
      const float element = dst[j];
      const float product = element * multiplier;
      differs |=
          ProductDiffersBetweenKernels(element, product, multiplier_is_nonzero);
      dst[j] = product;
    }
    return differs == 0;
  }

  void ComputeWindowRows(absl::Span<const int32_t> window,
                         uint64_t* out_rows) const {
    constexpr size_t kMaxStackWindow = 16;
    int32_t shifted_stack[kMaxStackWindow];
    std::vector<int32_t> shifted_heap;
    int32_t* shifted = shifted_stack;
    if (window_size > kMaxStackWindow) {
      shifted_heap.resize(window_size);
      shifted = shifted_heap.data();
    }
    const int32_t cur_raw = window[window_size - 1];
    shifted[0] = (cur_raw < 0) ? eos_token_id : cur_raw;
    bool seen_eos = false;
    for (size_t s = 1; s < window_size; ++s) {
      if (seen_eos) {
        shifted[s] = eos_token_id;
      } else {
        const int32_t raw = window[window_size - 1 - s];
        const int32_t val = (raw < 0) ? eos_token_id : raw;
        shifted[s] = val;
        if (val == eos_token_id) {
          seen_eos = true;
        }
      }
    }
    uint64_t running_xor =
        static_cast<uint64_t>(static_cast<uint32_t>(shifted[0])) *
        multipliers[0];
    for (size_t ngram = 2; ngram <= window_size; ++ngram) {
      running_xor ^=
          static_cast<uint64_t>(static_cast<uint32_t>(shifted[ngram - 1])) *
          multipliers[ngram - 1];
      const size_t base_h = (ngram - 2) * heads_per_ngram;
      if ((running_xor >> 63) == 0) {
        for (size_t h = 0; h < heads_per_ngram; ++h) {
          const size_t idx = base_h + h;
          out_rows[idx] = head_offsets[idx] + (running_xor % head_primes[idx]);
        }
      } else {
        // Bit 63 is set. A head whose graph weighs that bit as -2^63 hashes
        // the two's-complement value, `running_xor - 2^64`: its remainder is
        // the unsigned one plus -2^64 mod prime (plus 0 for the other heads).
        for (size_t h = 0; h < heads_per_ngram; ++h) {
          const size_t idx = base_h + h;
          const uint64_t prime = head_primes[idx];
          uint64_t remainder = running_xor % prime + head_top_bit_adjust[idx];
          if (remainder >= prime) remainder -= prime;
          out_rows[idx] = head_offsets[idx] + remainder;
        }
      }
    }
  }

  bool LookupSingleWindow(absl::Span<const int32_t> window,
                          float* dst) const {
    if (mode == Mode::kSingleToken) {
      // Negative tokens never reach the table: callers substitute the default
      // embedding vector, and the compiled model decides anything else.
      const int32_t tok = window[0];
      if (tok < 0 || static_cast<uint64_t>(tok) >= num_rows) return false;
      return DequantizeRow(static_cast<uint64_t>(tok), dst);
    }
    // Guard against int32 overflow edge cases in TFLite's 2048-limb arithmetic
    // for unusually large synthetic token IDs.
    for (int32_t tok : window) {
      if (tok >= kNgramTokenLimit) return false;
    }
    constexpr size_t kMaxStackHeads = 32;
    uint64_t rows_stack[kMaxStackHeads];
    std::vector<uint64_t> rows_heap;
    uint64_t* rows = rows_stack;
    if (total_heads > kMaxStackHeads) {
      rows_heap.resize(total_heads);
      rows = rows_heap.data();
    }
    ComputeWindowRows(window, rows);
    for (size_t h = 0; h < total_heads; ++h) {
      if (!DequantizeRow(rows[h], dst + h * row_dim)) return false;
    }
    return true;
  }
};

EmbeddingLookupText::EmbeddingLookupText(
    litert::Environment& env, const litert::Model* model,
    std::optional<std::string> signature_key,
    std::optional<ScopedFile> external_weight_file,
    litert::Options::ScopedWeightSectionMap external_weight_sections,
    const absl::flat_hash_map<std::string, absl::Span<const std::byte>>*
        weight_in_memory_map,
    absl::string_view model_buffer)
    : env_(env),
      model_(model),
      signature_key_(std::move(signature_key)),
      external_weight_file_(std::move(external_weight_file)),
      external_weight_sections_(std::move(external_weight_sections)),
      weight_in_memory_map_(weight_in_memory_map),
      model_buffer_(model_buffer) {}

EmbeddingLookupText::EmbeddingLookupText(
    litert::Environment& env, litert::CompiledModel compiled_model,
    std::optional<std::string> signature_key)
    : env_(env),
      model_(nullptr),
      compiled_model_(std::move(compiled_model)),
      signature_key_(std::move(signature_key)) {}

EmbeddingLookupText::~EmbeddingLookupText() = default;

absl::Status EmbeddingLookupText::LookupWindowWithCompiledModel(
    absl::Span<const int32_t> window, absl::Span<uint8_t> buffer) {
  // One lookup at a time: the count, and the write of the input buffer, the
  // run and the read of the output buffer, which the lookups share.
  absl::MutexLock lock(compiled_model_mu_);
  ++compiled_model_lookup_count_;
  if (!compiled_model_.has_value() || input_buffers_.size() != 1 ||
      output_buffers_.empty()) {
    return absl::InvalidArgumentError(
        "The Embedding model must be initialized before being used.");
  }
  if (window.size() != token_window_size_) {
    return absl::InvalidArgumentError(
        absl::StrCat("Token window size mismatch: expected ",
                     token_window_size_, ", got ", window.size()));
  }

  // The input tensor size was verified when the model was loaded.
  LITERT_RETURN_IF_ERROR(input_buffers_[0].Write(window));

  LITERT_RETURN_IF_ERROR(compiled_model_->Run(signature_key_.value(),
                                              input_buffers_, output_buffers_));

  // The bytes a lock of the output buffer exposes, which Read() below copies
  // from: its packed size, not the size of the allocation behind it.
  LITERT_ASSIGN_OR_RETURN(auto output_buffer_size,
                          output_buffers_[0].PackedSize());

  if (buffer.size() != output_buffer_size) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The output tensor from the Embedding model must be have the same "
        "number of bytes as the requested tensor. Requested tensor bytes: ",
        buffer.size(), ". Output tensor bytes: ", output_buffer_size));
  }

  // Copy the output buffer to the requested buffer.
  LITERT_RETURN_IF_ERROR(output_buffers_[0].Read(buffer));

  return absl::OkStatus();
}

absl::Status EmbeddingLookupText::LookupWindow(absl::Span<const int32_t> window,
                                               absl::Span<uint8_t> buffer) {
  // The native path writes floats: it needs a float-aligned destination.
  if (fast_path_ != nullptr && window.size() == token_window_size_ &&
      buffer.size() == floats_per_token_output_ * sizeof(float) &&
      reinterpret_cast<uintptr_t>(buffer.data()) % alignof(float) == 0) {
    if (fast_path_->LookupSingleWindow(
            window, reinterpret_cast<float*>(buffer.data()))) {
      return absl::OkStatus();
    }
  }
  return LookupWindowWithCompiledModel(window, buffer);
}

absl::Status EmbeddingLookupText::LookupInternal(
    int token, absl::Span<uint8_t> buffer,
    absl::Span<const int> preceding_tokens) {
  if (!compiled_model_.has_value() || input_buffers_.size() != 1 ||
      output_buffers_.empty()) {
    return absl::InvalidArgumentError(
        "The Embedding model must be initialized before being used.");
  }

  // Every token is read before `buffer` is written: `token` is a copy, and
  // `preceding_tokens` are copied into the local window below. The spans of
  // the callers may therefore share memory with `buffer`.
  if (token_window_size_ == 1) {
    if (token < 0) {
      const auto* src =
          reinterpret_cast<const uint8_t*>(default_embedding_vector_.data());
      std::copy_n(src, buffer.size(), buffer.data());
      return absl::OkStatus();
    }
    const int32_t token_id = static_cast<int32_t>(token);
    return LookupWindow(absl::MakeConstSpan(&token_id, 1), buffer);
  }

  // Windowed (n-gram) embedder: pass `[preceding..., token]` directly,
  // including negative/multimodal token IDs so the model can apply its own
  // context-reset semantics.
  std::vector<int32_t> window(token_window_size_, kWindowPadTokenId);
  FillPrecedingWindowPrefix(
      preceding_tokens, absl::MakeSpan(window.data(), token_window_size_ - 1));
  window.back() = static_cast<int32_t>(token);
  return LookupWindow(window, buffer);
}

absl::Status EmbeddingLookupText::LookupDecode(
    int token, std::vector<float>& decode_output_vector) {
  return LookupPrefill(absl::MakeConstSpan(&token, 1), decode_output_vector);
}

absl::Status EmbeddingLookupText::LookupDecode(
    absl::Span<const int> tokens, std::vector<float>& decode_output_vector) {
  // For text embedding, looking up a token during decode is the same as
  // prefill.
  return LookupPrefill(tokens, decode_output_vector);
}

absl::Status EmbeddingLookupText::LookupDecode(int token,
                                               TensorBuffer* decode_output) {
  if (decode_output == nullptr) {
    return absl::InvalidArgumentError("Decode output tensor buffer is null.");
  }

  LITERT_ASSIGN_OR_RETURN(auto decode_output_type, decode_output->TensorType());
  // Float rows are written to the locked buffer: a buffer of another element
  // type packs the same shape into a different number of bytes.
  if (decode_output_type.ElementType() != litert::ElementType::Float32) {
    return absl::InvalidArgumentError(
        "The output tensor provided to the Embedding Lookup function must be "
        "of type float32.");
  }
  const auto& decode_output_layout = decode_output_type.Layout();
  const auto& output_buffer_layout = output_buffer_type_.value().Layout();

  if (decode_output_layout.Rank() != output_buffer_layout.Rank()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The output tensor from the Embedding model must be have the same "
        "number of dimensions as the requested tensor. Requested tensor dims: ",
        decode_output_layout.Rank(),
        ". Output tensor dims: ", output_buffer_layout.Rank()));
  }

  for (int i = 0; i < decode_output_layout.Rank(); ++i) {
    if (decode_output_layout.Dimensions()[i] !=
        output_buffer_layout.Dimensions()[i]) {
      return absl::InvalidArgumentError(absl::StrCat(
          "The output tensor from the Embedding model must be have the same "
          "dimensions as the requested tensor. Requested tensor dim for ",
          i, ": ", decode_output_layout.Dimensions()[i],
          ". Output tensor dims: ", output_buffer_layout.Dimensions()[i]));
    }
  }

  // The locked memory is the buffer's packed size (not Size(), the allocation
  // behind it, which can be larger), and one token's embedding is written to
  // it: checked before the buffer is locked and anything is written.
  LITERT_ASSIGN_OR_RETURN(auto decode_output_size, decode_output->PackedSize());
  const size_t bytes_per_token = GetFloatsPerToken() * sizeof(float);
  if (decode_output_size != bytes_per_token) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The output tensor provided to the Embedding Lookup function must "
        "hold exactly one token's embedding. Bytes per token: ",
        bytes_per_token, ". Output tensor bytes: ", decode_output_size));
  }

  LITERT_ASSIGN_OR_RETURN(
      auto decode_output_lock_and_addr,
      ::litert::TensorBufferScopedLock::Create(*decode_output,
                                               TensorBuffer::LockMode::kWrite));
  auto decode_output_ptr =
      reinterpret_cast<uint8_t*>(decode_output_lock_and_addr.second);

  return LookupInternal(
      token, absl::Span<uint8_t>(decode_output_ptr, decode_output_size),
      /*preceding_tokens=*/{});
}

absl::Status EmbeddingLookupText::LookupPrefill(
    int token, std::vector<float>& prefill_output_vector) {
  return LookupPrefill(absl::MakeConstSpan(&token, 1), prefill_output_vector);
}

absl::Status EmbeddingLookupText::LookupPrefill(
    absl::Span<const int> tokens, std::vector<float>& prefill_output_vector) {
  if (tokens.empty()) {
    return absl::InvalidArgumentError("Token window must not be empty.");
  }
  if (prefill_output_vector.size() != floats_per_token_output_) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The text embedding lookup output vector must be of size ",
        floats_per_token_output_, " but got ", prefill_output_vector.size()));
  }

  const size_t bytes_per_token = GetFloatsPerToken() * sizeof(float);
  uint8_t* output_ptr =
      reinterpret_cast<uint8_t*>(prefill_output_vector.data());
  return LookupInternal(tokens.back(),
                        absl::MakeSpan(output_ptr, bytes_per_token),
                        tokens.subspan(0, tokens.size() - 1));
}

size_t EmbeddingLookupText::GetFloatsPerToken() {
  return floats_per_token_output_;
}

absl::Status EmbeddingLookupText::LookupPrefill(absl::Span<const int> tokens,
                                                TensorBuffer* prefill_output,
                                                size_t byte_offset) {
  return LookupPrefill(tokens, prefill_output, byte_offset,
                       /*preceding_tokens=*/{});
}

absl::Status EmbeddingLookupText::LookupPrefill(
    absl::Span<const int> tokens, TensorBuffer* prefill_output,
    size_t byte_offset, absl::Span<const int> preceding_tokens) {
  if (prefill_output == nullptr) {
    return absl::InvalidArgumentError("Prefill output tensor buffer is null.");
  }

  LITERT_ASSIGN_OR_RETURN(auto prefill_output_type,
                          prefill_output->TensorType());
  // Float rows are written to the locked buffer: a buffer of another element
  // type packs the same shape into a different number of bytes, which the
  // bounds below (in tokens of floats) would not describe.
  if (prefill_output_type.ElementType() != litert::ElementType::Float32) {
    return absl::InvalidArgumentError(
        "The output tensor provided to the Embedding Lookup function must be "
        "of type float32.");
  }
  const auto& prefill_output_layout = prefill_output_type.Layout();
  const auto& output_buffer_layout = output_buffer_type_.value().Layout();

  if (prefill_output_layout.Rank() != output_buffer_layout.Rank()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The output tensor from the Embedding model must be have the same "
        "number of dimensions as the requested tensor. Requested tensor dims: ",
        prefill_output_layout.Rank(),
        ". Output tensor dims: ", output_buffer_layout.Rank()));
  }

  if (prefill_output_layout.Rank() < 3) {
    return absl::UnimplementedError(
        "The output tensor provided to the Embedding Lookup function must have "
        " at least 3 dimensions.");
  }

  if (output_buffer_layout.Rank() < 3) {
    return absl::UnimplementedError(
        "The output tensor from the Embedding model must have at least 3 "
        "dimensions.");
  }

  if (prefill_output_layout.Dimensions()[0] != 1) {
    return absl::UnimplementedError(
        "The output tensor to fill from the Embedding model must be have the "
        "0th dimension as 1. Other sizes are not supported yet.");
  }

  if (prefill_output_layout.Dimensions()[1] < tokens.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The output tensor to fill from the Embedding model must have a "
        "1st dimension that is at least the same size as the number of tokens. "
        "Requested tensor 1st dim: ",
        prefill_output_layout.Dimensions()[1], " but the number of tokens is ",
        tokens.size()));
  }

  for (size_t i = 2; i < prefill_output_layout.Rank(); ++i) {
    if (prefill_output_layout.Dimensions()[i] !=
        output_buffer_layout.Dimensions()[i]) {
      return absl::InvalidArgumentError(absl::StrCat(
          "The output tensor from the Embedding model must be have the same "
          "dimensions as the requested tensor for dims > 1. Requested tensor "
          "dim for ",
          i, ": ", prefill_output_layout.Dimensions()[i],
          ". Output tensor dims: ", output_buffer_layout.Dimensions()[i]));
    }
  }

  // The bytes a lock of the buffer exposes: its packed size. Size() is the
  // allocation behind the buffer, which can be larger (a tensor the hardware
  // stores with padding or in a wider type), and is not what may be written.
  LITERT_ASSIGN_OR_RETURN(auto prefill_output_size,
                          prefill_output->PackedSize());
  const size_t bytes_per_token = GetFloatsPerToken() * sizeof(float);

  // Everything below (the tokens and the padding after them) is validated
  // against those bytes before the buffer is locked, i.e. before either the
  // native path or the compiled model path writes anything.
  //
  // `byte_offset` addresses a whole token: every caller derives it from a
  // token index (EmbeddingLookupManager::LookupPrefill). Anything else would
  // misalign the float rows and the padding below.
  if (bytes_per_token == 0 || byte_offset > prefill_output_size ||
      byte_offset % bytes_per_token != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The byte offset must be a multiple of the bytes per token and must "
        "not exceed the size of the output tensor. Byte offset: ",
        byte_offset, ". Bytes per token: ", bytes_per_token,
        ". Output tensor bytes: ", prefill_output_size));
  }
  // Whole tokens that fit from `byte_offset` on: in the tensor's sequence
  // dimension and in the buffer's bytes.
  const size_t offset_tokens = byte_offset / bytes_per_token;
  const size_t sequence_tokens =
      static_cast<size_t>(prefill_output_layout.Dimensions()[1]);
  const size_t token_capacity =
      offset_tokens >= sequence_tokens
          ? 0
          : std::min(sequence_tokens - offset_tokens,
                     (prefill_output_size - byte_offset) / bytes_per_token);
  if (tokens.size() > token_capacity) {
    return absl::InvalidArgumentError(
        absl::StrCat("The byte offset and the total number of bytes to be "
                     "written must not exceed the size of the output "
                     "tensor. Byte offset: ",
                     byte_offset, ". Bytes per token: ", bytes_per_token,
                     ". Number of tokens: ", tokens.size(),
                     ". Output tensor bytes: ", prefill_output_size));
  }
  // If there are fewer tokens than the output tensor can hold from
  // `byte_offset` on, the remaining tokens are treated as if they were 0.
  const size_t num_padding_tokens = token_capacity - tokens.size();

  LITERT_ASSIGN_OR_RETURN(
      auto prefill_output_lock_and_addr,
      ::litert::TensorBufferScopedLock::Create(*prefill_output,
                                               TensorBuffer::LockMode::kWrite));
  auto prefill_output_ptr =
      reinterpret_cast<uint8_t*>(prefill_output_lock_and_addr.second);

  prefill_output_ptr += byte_offset;
  // `tokens` and `preceding_tokens` are read while and after rows are written:
  // by the worker threads of the native path, and again by the per-token path
  // below once the native path has left a row to the compiled model. A span
  // that shares bytes with the rows written here (the tokens' and the
  // padding's) would be read back as embedding data. Declined before anything
  // is written, whichever path serves the tokens.
  const size_t written_bytes = token_capacity * bytes_per_token;
  if (OverlapsBytes(tokens, prefill_output_ptr, written_bytes) ||
      OverlapsBytes(preceding_tokens, prefill_output_ptr, written_bytes)) {
    return absl::InvalidArgumentError(
        "The tokens and the preceding tokens must not overlap the bytes of "
        "the output tensor that are written.");
  }
  // Rows after the tokens, up to the capacity validated above, get the default
  // embedding.
  auto pad_remaining = [&](uint8_t* dst) {
    for (size_t i = 0; i < num_padding_tokens; ++i, dst += bytes_per_token) {
      std::memcpy(dst, default_embedding_vector_.data(), bytes_per_token);
    }
  };
  // The native path writes the rows through `float*`: it is only taken for a
  // float-aligned first row (every row then is). Anything else goes through
  // the compiled model path, which writes bytes.
  const bool float_aligned =
      reinterpret_cast<uintptr_t>(prefill_output_ptr) % alignof(float) == 0;
  if (fast_path_ != nullptr && float_aligned && !tokens.empty()) {
    bool all_in_range = true;
    if (fast_path_->mode == NativeFastPath::Mode::kSingleToken) {
      for (int token : tokens) {
        if (token >= 0 &&
            static_cast<uint64_t>(token) >= fast_path_->num_rows) {
          all_in_range = false;
          break;
        }
      }
    } else {
      for (int token : preceding_tokens) {
        if (token >= kNgramTokenLimit) {
          all_in_range = false;
          break;
        }
      }
      for (int token : tokens) {
        if (token >= kNgramTokenLimit) {
          all_in_range = false;
          break;
        }
      }
    }
    if (all_in_range) {
      auto* out_floats = reinterpret_cast<float*>(prefill_output_ptr);
      const size_t num_tokens = tokens.size();
      // Cleared when the native path leaves a row to the compiled model
      // (`DequantizeRow()`). The per-token path below then writes every token
      // again, those rows' tokens with the compiled model.
      std::atomic<bool> all_native{true};
      auto dequantize_row = [&](uint64_t row, float* dst) {
        if (!fast_path_->DequantizeRow(row, dst)) {
          all_native.store(false, std::memory_order_relaxed);
        }
      };
      if (fast_path_->mode == NativeFastPath::Mode::kSingleToken) {
        const float* default_vec = default_embedding_vector_.data();
        const size_t fpt = floats_per_token_output_;
        constexpr size_t kChunk = 16;
        if (num_tokens < 64) {
          for (size_t t = 0; t < num_tokens; ++t) {
            if (tokens[t] < 0) {
              std::memcpy(out_floats + t * fpt, default_vec, bytes_per_token);
            } else {
              dequantize_row(static_cast<uint64_t>(tokens[t]),
                             out_floats + t * fpt);
            }
          }
        } else {
          const size_t num_chunks = (num_tokens + kChunk - 1) / kChunk;
          fast_path_->RunParallel(num_chunks, [&](size_t chunk) {
            const size_t start = chunk * kChunk;
            const size_t end = std::min(num_tokens, start + kChunk);
            for (size_t t = start; t < end; ++t) {
              if (tokens[t] < 0) {
                std::memcpy(out_floats + t * fpt, default_vec, bytes_per_token);
              } else {
                dequantize_row(static_cast<uint64_t>(tokens[t]),
                               out_floats + t * fpt);
              }
            }
          });
        }
      } else {
        const size_t total_heads = fast_path_->total_heads;
        const uint32_t row_dim = fast_path_->row_dim;
        const size_t fpt = floats_per_token_output_;
        std::vector<int32_t> window(token_window_size_, kWindowPadTokenId);
        FillPrecedingWindowPrefix(
            preceding_tokens,
            absl::MakeSpan(window.data(), token_window_size_ - 1));
        if (num_tokens <= 8) {
          std::vector<uint64_t> rows(total_heads);
          for (size_t t = 0; t < num_tokens; ++t) {
            window.back() = static_cast<int32_t>(tokens[t]);
            fast_path_->ComputeWindowRows(window, rows.data());
            float* token_dst = out_floats + t * fpt;
            for (size_t h = 0; h < total_heads; ++h) {
              dequantize_row(rows[h], token_dst + h * row_dim);
            }
            std::move(window.begin() + 1, window.end(), window.begin());
          }
        } else {
          std::vector<uint64_t> all_rows(num_tokens * total_heads);
          for (size_t t = 0; t < num_tokens; ++t) {
            window.back() = static_cast<int32_t>(tokens[t]);
            fast_path_->ComputeWindowRows(window,
                                          all_rows.data() + t * total_heads);
            std::move(window.begin() + 1, window.end(), window.begin());
          }
          constexpr size_t kChunk = 4;
          const size_t num_chunks = (num_tokens + kChunk - 1) / kChunk;
          fast_path_->RunParallel(num_chunks, [&](size_t chunk) {
            const size_t start = chunk * kChunk;
            const size_t end = std::min(num_tokens, start + kChunk);
            for (size_t t = start; t < end; ++t) {
              const uint64_t* rows = all_rows.data() + t * total_heads;
              float* token_dst = out_floats + t * fpt;
              for (size_t h = 0; h < total_heads; ++h) {
                dequantize_row(rows[h], token_dst + h * row_dim);
              }
            }
          });
        }
      }
      if (all_native.load(std::memory_order_relaxed)) {
        pad_remaining(prefill_output_ptr + bytes_per_token * num_tokens);
        return absl::OkStatus();
      }
    }
  }
  if (token_window_size_ > 1) {
    // Windowed (n-gram) embedder: slide a local window over `preceding_tokens`
    // followed by `tokens` without mutating any instance state.
    std::vector<int32_t> window(token_window_size_, kWindowPadTokenId);
    FillPrecedingWindowPrefix(
        preceding_tokens,
        absl::MakeSpan(window.data(), token_window_size_ - 1));
    for (int token : tokens) {
      window.back() = static_cast<int32_t>(token);
      absl::Span<uint8_t> output_buffer(prefill_output_ptr, bytes_per_token);
      ABSL_RETURN_IF_ERROR(LookupWindow(window, output_buffer));
      std::move(window.begin() + 1, window.end(), window.begin());
      prefill_output_ptr += bytes_per_token;
    }
  } else {
    for (int token : tokens) {
      absl::Span<uint8_t> output_buffer(
          reinterpret_cast<uint8_t*>(prefill_output_ptr), bytes_per_token);
      ABSL_RETURN_IF_ERROR(LookupInternal(token, output_buffer));
      prefill_output_ptr += bytes_per_token;
    }
  }

  pad_remaining(prefill_output_ptr);

  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<EmbeddingLookupText>>
EmbeddingLookupText::Create(
    litert::Environment& env, const litert::Model* absl_nonnull model,
    std::optional<std::string> signature_key,
    std::optional<ScopedFile> external_weight_file,
    litert::Options::ScopedWeightSectionMap external_weight_sections,
    const absl::flat_hash_map<std::string, absl::Span<const std::byte>>*
        weight_in_memory_map,
    absl::string_view model_buffer) {
  auto handler = std::unique_ptr<EmbeddingLookupText>(new EmbeddingLookupText(
      env, model, std::move(signature_key), std::move(external_weight_file),
      std::move(external_weight_sections), weight_in_memory_map, model_buffer));
  ABSL_RETURN_IF_ERROR(handler->Initialize());
  return handler;
}

absl::StatusOr<std::unique_ptr<EmbeddingLookupText>>
EmbeddingLookupText::Create(litert::Environment& env,
                            litert::CompiledModel compiled_model,
                            std::optional<std::string> signature_key) {
  auto handler = std::unique_ptr<EmbeddingLookupText>(new EmbeddingLookupText(
      env, std::move(compiled_model), std::move(signature_key)));
  ABSL_RETURN_IF_ERROR(handler->Initialize());
  return handler;
}

absl::Status EmbeddingLookupText::Initialize() {
  std::vector<SimpleSignature> signatures;
  if (!compiled_model_.has_value()) {
    if (model_ == nullptr) {
      return absl::FailedPreconditionError(
          "Model is null but compiled_model_ is not provided.");
    }
    LITERT_ASSIGN_OR_RETURN(auto options, Options::Create());
#if defined(__ANDROID__)
    options.SetHardwareAccelerators(litert::HwAccelerators::kNpu |
                                    litert::HwAccelerators::kCpu);
#else
    options.SetHardwareAccelerators(litert::HwAccelerators::kCpu);
#endif
    if (external_weight_file_.has_value() &&
        !external_weight_sections_.empty()) {
      // `SetExternalWeightScopedFile` moves out of its `ScopedFile&` argument,
      // so pass a duplicate when possible and keep `external_weight_file_`
      // valid until `MaybeInitializeFastPath()` finishes mapping it.
      std::optional<ScopedFile> compiled_model_file;
      if (external_weight_file_->IsValid()) {
        if (auto dup = external_weight_file_->Duplicate(); dup.ok()) {
          compiled_model_file = std::move(*dup);
        }
      }
      ScopedFile& file_for_options = compiled_model_file.has_value()
                                         ? *compiled_model_file
                                         : *external_weight_file_;
      auto res = options.SetExternalWeightScopedFile(file_for_options,
                                                     external_weight_sections_);
      if (!res.HasValue()) {
        ABSL_LOG(ERROR) << "  SetExternalWeightScopedFile failed: "
                        << res.Error().Message();
        return absl::InternalError(res.Error().Message());
      }
    }
    if (weight_in_memory_map_ != nullptr) {
      auto res = options.SetWeightInMemoryMap(weight_in_memory_map_);
      if (!res.HasValue()) {
        ABSL_LOG(ERROR) << "  SetWeightInMemoryMap failed: "
                        << res.Error().Message();
        return absl::InternalError(res.Error().Message());
      }
    }
#if defined(__ANDROID__)
    LITERT_ASSIGN_OR_RETURN(
        ::litert::qualcomm::QualcommOptions & qnn_opts,
        options.GetOptions<::litert::qualcomm::QualcommOptions>());
    qnn_opts.SetLogLevel(::litert::qualcomm::QualcommOptions::LogLevel::kOff);
    qnn_opts.SetHtpPerformanceMode(
        ::litert::qualcomm::QualcommOptions::HtpPerformanceMode::
            kSustainedHighPerformance);
#endif

    LITERT_ASSIGN_OR_RETURN(compiled_model_, litert::CompiledModel::Create(
                                                 env_, model_->Get(), options));
    LITERT_ASSIGN_OR_RETURN(auto temp_signatures, model_->GetSignatures());
    signatures = std::move(temp_signatures);
  } else {
    LITERT_ASSIGN_OR_RETURN(auto temp_signatures,
                            compiled_model_->GetSignatures());
    signatures = std::move(temp_signatures);
  }

  if (signature_key_.has_value()) {
    bool found = false;
    for (const auto& signature : signatures) {
      if (signature.Key() == signature_key_.value()) {
        found = true;
        break;
      }
    }
    if (!found) {
      return absl::InvalidArgumentError(
          absl::StrCat("The provided signature key '", signature_key_.value(),
                       "' was not found in the model's signatures."));
    }
  } else {
    if (signatures.size() != 1) {
      ABSL_LOG(WARNING) << absl::StrCat(
                               "No signature key was provided. The Embedding "
                               "model is expected to "
                               "have exactly one signature but got ",
                               signatures.size())
                        << ". Using the first signature: "
                        << signatures.front().Key();
    }
    signature_key_ = signatures.front().Key();
  }

  ABSL_VLOG(1) << "EmbeddingLookupText::Initialize Creating input buffers";
  LITERT_ASSIGN_OR_RETURN(input_buffers_, compiled_model_->CreateInputBuffers(
                                              signature_key_.value()));

  if (input_buffers_.size() != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The Embedding model must have exactly one input tensor but got ",
        input_buffers_.size()));
  }

  LITERT_ASSIGN_OR_RETURN(auto input_buffer_size,
                          input_buffers_[0].PackedSize());
  if (input_buffer_size == 0 || input_buffer_size % sizeof(int32_t) != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Input tensor bytes must be a positive multiple of 4 but got ",
        input_buffer_size));
  }
  token_window_size_ = input_buffer_size / sizeof(int32_t);
  if (token_window_size_ > 1) {
    LITERT_ASSIGN_OR_RETURN(auto input_buffer_type,
                            input_buffers_[0].TensorType());
    if (input_buffer_type.ElementType() != litert::ElementType::Int32) {
      return absl::InvalidArgumentError(
          "The input tensor to a windowed Embedding model must be of type "
          "int32.");
    }
    // Only the last dimension may hold the token window, so that e.g. a
    // batched [B, 1] embedder is not mistaken for a windowed embedder.
    const auto input_dims = input_buffer_type.Layout().Dimensions();
    for (size_t i = 0; i + 1 < input_dims.size(); ++i) {
      if (input_dims[i] != 1) {
        return absl::InvalidArgumentError(absl::StrCat(
            "All but the last dimension of the input tensor to a windowed "
            "Embedding model must be 1, but dimension ",
            i, " is ", input_dims[i], "."));
      }
    }
  }

  LITERT_ASSIGN_OR_RETURN(output_buffers_, compiled_model_->CreateOutputBuffers(
                                               signature_key_.value()));
  LITERT_ASSIGN_OR_RETURN(output_buffer_type_, output_buffers_[0].TensorType());
  const auto& output_buffer_layout = output_buffer_type_.value().Layout();

  if (output_buffers_.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The Embedding model must have exactly one output tensor but got ",
        output_buffers_.size()));
  }

  if (output_buffer_type_.value().ElementType() !=
      litert::ElementType::Float32) {
    return absl::InvalidArgumentError(
        "The output tensor from the Embedding model must be of type float32.");
  }

  floats_per_token_output_ = 1;
  for (size_t i = 2; i < output_buffer_layout.Rank(); ++i) {
    floats_per_token_output_ *= output_buffer_layout.Dimensions()[i];
  }

  ABSL_VLOG(1) << "EmbeddingLookupText initialized: "
               << "signature=" << signature_key_.value_or("default")
               << ", rank=" << output_buffer_layout.Rank()
               << ", floats_per_token=" << floats_per_token_output_;

  // Initialize the default embedding vector to be the embedding of token 0.
  default_embedding_vector_.resize(floats_per_token_output_);
  ABSL_RETURN_IF_ERROR(LookupInternal(
      0, absl::MakeSpan(
             reinterpret_cast<uint8_t*>(default_embedding_vector_.data()),
             floats_per_token_output_ * sizeof(float))));

  MaybeInitializeFastPath();
  external_weight_file_.reset();
  external_weight_sections_.clear();
  // The caller's buffer is only promised for the duration of Create().
  model_buffer_ = {};

  return absl::OkStatus();
}

void EmbeddingLookupText::MaybeInitializeFastPath() {
  if (!FastPathEnabled() || model_ == nullptr || !compiled_model_.has_value() ||
      !signature_key_.has_value()) {
    return;
  }
  LiteRtModel c_model = model_->Get();
  if (c_model == nullptr) return;

  // A model with a `reduced_precision_support` entry in its metadata allows
  // XNNPACK to compute its float32 ops (the multiply and the shape ops after
  // the lookup) in half precision on CPUs that support it, where the native
  // path computes them in float32: 2049 times 2 is 4096 there, not 4098. The
  // probes do not tell: the rows they read may be exact in half precision.
  // The entry declines the native path whatever it says: which of its values
  // enable half precision is the delegate's business.
  const void* reduced_precision = nullptr;
  size_t reduced_precision_size = 0;
  if (LiteRtGetModelMetadata(c_model, "reduced_precision_support",
                             &reduced_precision, &reduced_precision_size) !=
      kLiteRtStatusErrorNotFound) {
    ABSL_LOG(INFO) << "EmbeddingLookupText: the model may run in reduced "
                      "precision; keeping compiled model path.";
    return;
  }

  // Locate the subgraph that the compiled model runs for `signature_key_`:
  // the subgraph of the signature at the index that `CompiledModel::Run()`
  // resolves the key to, which for an empty key is the first signature, not
  // one whose key is empty. Nothing else is tried when that fails. The
  // runtime runs a signature with the default key (the one LiteRT gives a
  // model without signatures) as the model's primary subgraph, whichever
  // subgraph the signature names.
  const auto signature_index =
      compiled_model_->GetSignatureIndex(*signature_key_);
  LiteRtSignature signature = nullptr;
  const char* resolved_key = nullptr;
  LiteRtSubgraph subgraph = nullptr;
  LiteRtSubgraph primary_subgraph = nullptr;
  const auto default_key = litert::CompiledModel::DefaultSignatureKey();
  if (!signature_index.HasValue() ||
      LiteRtGetModelSignature(c_model, *signature_index, &signature) !=
          kLiteRtStatusOk ||
      signature == nullptr ||
      LiteRtGetSignatureKey(signature, &resolved_key) != kLiteRtStatusOk ||
      resolved_key == nullptr ||
      LiteRtGetSignatureSubgraph(signature, &subgraph) != kLiteRtStatusOk ||
      subgraph == nullptr ||
      (absl::string_view(resolved_key) ==
           absl::string_view(default_key.data(), default_key.size()) &&
       (LiteRtGetModelSubgraph(c_model, 0, &primary_subgraph) !=
            kLiteRtStatusOk ||
        primary_subgraph != subgraph))) {
    ABSL_LOG(INFO) << "EmbeddingLookupText: the subgraph that the signature "
                      "runs is not resolved; keeping compiled model path.";
    return;
  }
  // The index of that subgraph in the model, which is not the index of the
  // signature: it is where the serialized model has the subgraph.
  std::optional<uint32_t> subgraph_index;
  LiteRtParamIndex num_subgraphs = 0;
  if (LiteRtGetNumModelSubgraphs(c_model, &num_subgraphs) != kLiteRtStatusOk) {
    return;
  }
  for (LiteRtParamIndex i = 0; i < num_subgraphs; ++i) {
    LiteRtSubgraph candidate = nullptr;
    if (LiteRtGetModelSubgraph(c_model, i, &candidate) != kLiteRtStatusOk) {
      return;
    }
    if (candidate == subgraph) {
      subgraph_index = static_cast<uint32_t>(i);
      break;
    }
  }
  if (!subgraph_index.has_value()) return;

  // The subgraph as the serialized model has it, if the caller passed the
  // model. Built once, and read for what the graph API does not tell.
  const std::optional<SerializedSubgraph> serialized =
      FindSerializedSubgraph(model_buffer_, c_model, subgraph, *subgraph_index);

  // Whether the caller gave the compiled model sources of external weights.
  // LiteRT resolves an external buffer group there first (the in-memory map,
  // then the sections of the weight file), and only then as a file beside the
  // model. The weights of the model that the graph API returns can then be
  // other bytes than the compiled model reads: for a model loaded from a file
  // they are a copy of the file beside it. Which constants are external
  // buffers is in the serialized model only, so without it nothing is known
  // about the constants' bytes.
  const bool has_weight_overrides =
      (weight_in_memory_map_ != nullptr && !weight_in_memory_map_->empty()) ||
      !external_weight_sections_.empty();
  if (has_weight_overrides && !serialized.has_value()) {
    ABSL_LOG(INFO) << "EmbeddingLookupText: external weight sources without "
                      "the serialized model; keeping compiled model path.";
    return;
  }

  // Before any op's fused activation is read (`HasNoFusedActivation()`).
  if (serialized.has_value() && !ArithmeticOptionsAreOfTheirOp(*serialized)) {
    ABSL_LOG(INFO) << "EmbeddingLookupText: an arithmetic op carries the "
                      "options of another op; keeping compiled model path.";
    return;
  }

  LiteRtParamIndex num_sg_inputs = 0;
  LiteRtParamIndex num_sg_outputs = 0;
  LiteRtParamIndex num_ops = 0;
  LiteRtTensor sg_in = nullptr;
  LiteRtTensor sg_out = nullptr;
  if (LiteRtGetNumSubgraphInputs(subgraph, &num_sg_inputs) != kLiteRtStatusOk ||
      num_sg_inputs != 1 ||
      LiteRtGetSubgraphInput(subgraph, 0, &sg_in) != kLiteRtStatusOk ||
      LiteRtGetNumSubgraphOutputs(subgraph, &num_sg_outputs) !=
          kLiteRtStatusOk ||
      // The native path computes the embedding and nothing else: a second
      // output would be computed by ops it does not run.
      num_sg_outputs != 1 ||
      LiteRtGetSubgraphOutput(subgraph, 0, &sg_out) != kLiteRtStatusOk ||
      LiteRtGetNumSubgraphOps(subgraph, &num_ops) != kLiteRtStatusOk ||
      num_ops == 0) {
    return;
  }

  // Require exactly one TFL_EMBEDDING_LOOKUP op in the subgraph.
  LiteRtOp lookup_op = nullptr;
  for (LiteRtParamIndex i = 0; i < num_ops; ++i) {
    LiteRtOp op = nullptr;
    LiteRtOpCode code;
    if (LiteRtGetSubgraphOp(subgraph, i, &op) != kLiteRtStatusOk ||
        LiteRtGetOpCode(op, &code) != kLiteRtStatusOk) {
      return;
    }
    if (code == kLiteRtOpCodeTflEmbeddingLookup) {
      if (lookup_op != nullptr) return;
      lookup_op = op;
    }
  }
  if (lookup_op == nullptr) return;

  LiteRtParamIndex lookup_inputs = 0;
  LiteRtTensor indices_tensor = nullptr;
  LiteRtTensor table_tensor = nullptr;
  LiteRtTensor lookup_out = nullptr;
  if (LiteRtGetNumOpInputs(lookup_op, &lookup_inputs) != kLiteRtStatusOk ||
      lookup_inputs != 2 || !HasSingleOutput(lookup_op) ||
      LiteRtGetOpInput(lookup_op, 0, &indices_tensor) != kLiteRtStatusOk ||
      LiteRtGetOpInput(lookup_op, 1, &table_tensor) != kLiteRtStatusOk ||
      LiteRtGetOpOutput(lookup_op, 0, &lookup_out) != kLiteRtStatusOk) {
    return;
  }

  // The table is a constant of the model. An op output has no weights of its
  // own: it would be decoded from whichever weights the model keeps outside
  // the flatbuffer, which are an operand of that op at best.
  bool table_has_producer = false;
  LiteRtTensorDefiningOp table_producer{};
  if (LiteRtGetTensorDefiningOp(table_tensor, &table_has_producer,
                                &table_producer) != kLiteRtStatusOk ||
      table_has_producer) {
    return;
  }

  // With external weight sources, only the table may be an external buffer:
  // every other operand of an op (a multiplier, a shape, a hash constant) is
  // then in the flatbuffer, where its weights are the bytes that the compiled
  // model reads. One that is external could be resolved to other bytes than
  // its weights here.
  uint32_t table_index = 0;
  if (serialized.has_value() &&
      LiteRtGetTensorIndex(table_tensor, &table_index) != kLiteRtStatusOk) {
    return;
  }
  if (has_weight_overrides &&
      !OperandsBesideTableAreNotExternal(*serialized, table_index)) {
    ABSL_LOG(INFO) << "EmbeddingLookupText: an operand beside the table is "
                      "an external buffer; keeping compiled model path.";
    return;
  }

  auto fp = std::make_unique<NativeFastPath>();
  std::vector<LiteRtOp> suffix_ops;
  if (!MatchOutputSuffix(lookup_out, sg_out, sg_in, &fp->has_output_mul,
                         &fp->output_multiplier, &suffix_ops)) {
    return;
  }

  // Parse the table tensor shape, dtype, quantization, and backing memory.
  // A table of rank above 2 is rows of row_dim elements for a float32 table
  // (TFLite copies whole rows) and for a per-row quantized one (one scale per
  // row); a blockwise quantized table has to be rank 2 (below).
  LiteRtRankedTensorType table_type{};
  if (!GetRankedType(table_tensor, &table_type) ||
      table_type.layout.rank < 2 || table_type.layout.dimensions[0] <= 0) {
    return;
  }
  fp->num_rows = static_cast<uint64_t>(table_type.layout.dimensions[0]);
  uint64_t row_dim_u64 = 1;
  for (uint32_t d = 1; d < table_type.layout.rank; ++d) {
    if (table_type.layout.dimensions[d] <= 0) return;
    row_dim_u64 *= static_cast<uint64_t>(table_type.layout.dimensions[d]);
  }
  if (row_dim_u64 == 0 ||
      row_dim_u64 > std::numeric_limits<uint32_t>::max()) {
    return;
  }
  fp->row_dim = static_cast<uint32_t>(row_dim_u64);
  fp->element_type = table_type.element_type;

  switch (fp->element_type) {
    case kLiteRtElementTypeInt4:
      if (fp->row_dim % 2 != 0) return;
      fp->row_bytes = fp->row_dim / 2;
      break;
    case kLiteRtElementTypeInt2:
      if (fp->row_dim % 4 != 0) return;
      fp->row_bytes = fp->row_dim / 4;
      break;
    case kLiteRtElementTypeInt8:
      fp->row_bytes = fp->row_dim;
      break;
    case kLiteRtElementTypeFloat32:
      fp->row_bytes = static_cast<size_t>(fp->row_dim) * sizeof(float);
      break;
    default:
      // Float16 tables included: TFLite's EMBEDDING_LOOKUP does not read a
      // float16 table with a float32 output as IEEE half floats (its kernel
      // takes the hybrid path, which reads the table bytes as int8), so there
      // is no native decoding of them, whatever the table holds.
      return;
  }
  if (fp->num_rows > std::numeric_limits<uint64_t>::max() / fp->row_bytes) {
    return;
  }
  const uint64_t expected_table_bytes = fp->num_rows * fp->row_bytes;

  LiteRtQuantizationTypeId qtype = kLiteRtQuantizationNone;
  if (LiteRtGetQuantizationTypeId(table_tensor, &qtype) != kLiteRtStatusOk) {
    return;
  }
  const bool is_float = fp->element_type == kLiteRtElementTypeFloat32;
  if (is_float) {
    if (qtype != kLiteRtQuantizationNone) return;
    fp->quant = NativeFastPath::QuantKind::kNone;
  } else if (qtype == kLiteRtQuantizationPerChannel) {
    LiteRtQuantizationPerChannel q{};
    if (LiteRtGetPerChannelQuantization(table_tensor, &q) != kLiteRtStatusOk ||
        q.quantized_dimension != 0 || q.num_channels != fp->num_rows ||
        q.scales == nullptr) {
      return;
    }
    if (q.zero_points != nullptr) {
      for (uint64_t i = 0; i < q.num_channels; ++i) {
        if (q.zero_points[i] != 0) return;
      }
    }
    // The lookup kernel multiplies each element by the scale of its row, and
    // first divides the scale of a 4-bit table by 16 and that of a 2-bit table
    // by 64. A compiled model that runs with denormals suppressed
    // (`DiffersBetweenKernels()`) takes a subnormal scale or quotient as zero,
    // and returns a row of zeros where `DequantizeRow()` does not. So every
    // scale and every quotient has to be zero or a normal float above the
    // smallest one. No product is subnormal then: an element is an integer,
    // and a multiple of 16 or of 64 in a 4-bit or a 2-bit table. The scales
    // are tested on their bits (`ScaleDiffersBetweenKernels()`), not by
    // dividing them here: this thread may flush a subnormal quotient to zero,
    // which passes, where a thread that decodes later does not. The float16
    // scales of a blockwise table (below) need no such check: as a float, one
    // that is not zero is at least 2^-24.
    const uint32_t scale_divisor_log2 =
        fp->element_type == kLiteRtElementTypeInt4
            ? 4
            : (fp->element_type == kLiteRtElementTypeInt2 ? 6 : 0);
    for (uint64_t i = 0; i < q.num_channels; ++i) {
      if (ScaleDiffersBetweenKernels(q.scales[i], scale_divisor_log2)) {
        return;
      }
    }
    fp->quant = NativeFastPath::QuantKind::kPerChannelF32;
    fp->block_size = fp->row_dim;
    fp->blocks_per_row = 1;
    fp->scales_f32 = q.scales;
  } else if (qtype == kLiteRtQuantizationBlockWise) {
    // Only a rank-2 table. The native path reads the scale of element `e` of
    // row `r` at `r * (row_dim / block_size) + e / block_size`, over the
    // flattened row. That is the scale TFLite uses for a [rows, row_dim] table:
    // its kernel for a table quantized with a block size requires that shape
    // and reads the scales flat at that index, and its kernel for a table
    // quantized with a block shape [1, block_size] indexes scales of shape
    // [rows, row_dim / block_size] (the only shape with the element count
    // checked below) the same way. Neither reads the quantized dimension,
    // which the graph API does not report. For a table of higher rank it is a
    // different scale: TFLite blocks each line along the last dimension on its
    // own and broadcasts scale dimensions of extent 1, e.g. a [rows, 2, 2, 4]
    // table with block shape [1, 1, 1, 8] and scales [rows, 1, 2, 1] has as
    // many scales as the native path expects (2 per row) and uses them as
    // A, B, A, B over the row's four lines, where the native path would use
    // A, A, B, B. The scale count alone does not tell.
    if (table_type.layout.rank != 2) return;
    LiteRtQuantizationBlockWise q{};
    if (LiteRtGetBlockWiseQuantization(table_tensor, &q) != kLiteRtStatusOk ||
        q.scales == nullptr || q.zero_points != nullptr || q.block_size <= 0 ||
        fp->row_dim % static_cast<uint32_t>(q.block_size) != 0) {
      return;
    }
    if (fp->element_type == kLiteRtElementTypeInt4 && (q.block_size % 2 != 0)) {
      return;
    }
    if (fp->element_type == kLiteRtElementTypeInt2 && (q.block_size % 4 != 0)) {
      return;
    }
    LiteRtRankedTensorType scales_type{};
    if (!GetRankedType(q.scales, &scales_type)) return;
    // With external weight sources, the scales are in the flatbuffer, as
    // every operand of an op is (above): the scales tensor is an operand of
    // none.
    if (has_weight_overrides) {
      uint32_t scales_index = 0;
      const tflite::Tensor* serialized_scales =
          LiteRtGetTensorIndex(q.scales, &scales_index) == kLiteRtStatusOk
              ? SerializedTensor(*serialized, scales_index)
              : nullptr;
      if (serialized_scales == nullptr ||
          serialized_scales->external_buffer() != 0) {
        ABSL_LOG(INFO) << "EmbeddingLookupText: the table's scales are an "
                          "external buffer; keeping compiled model path.";
        return;
      }
    }
    const WeightBytesView scales_bytes = GetWeightBytes(q.scales);
    const uint32_t blocks = fp->row_dim / static_cast<uint32_t>(q.block_size);
    fp->block_size = static_cast<uint32_t>(q.block_size);
    fp->blocks_per_row = blocks;
    // Only float16 scales. TFLite reads float32 scales as such only for a
    // table quantized with a block shape; for one with a block size it reads
    // the scales tensor as float16 whatever its type, and the graph API does
    // not tell the two kinds of table apart. Float16 scales are read the same
    // way for both, and both then compute the native path's values exactly.
    if (scales_type.element_type != kLiteRtElementTypeFloat16 ||
        scales_bytes.size != fp->num_rows * blocks * sizeof(uint16_t)) {
      return;
    }
    // The scales tensor's shape holds as many elements: num_rows * blocks,
    // whichever way they are laid out over its dimensions (the block size
    // kernel does not look at the shape; for a block shape it is then
    // [num_rows, blocks]).
    uint64_t scale_elements = 1;
    for (uint32_t d = 0; d < scales_type.layout.rank; ++d) {
      const int32_t extent = scales_type.layout.dimensions[d];
      if (extent <= 0 ||
          scale_elements > std::numeric_limits<uint64_t>::max() /
                               static_cast<uint64_t>(extent)) {
        return;
      }
      scale_elements *= static_cast<uint64_t>(extent);
    }
    if (scale_elements != fp->num_rows * blocks) return;
    fp->quant = NativeFastPath::QuantKind::kBlockWiseF16;
    fp->scales_f16 = reinterpret_cast<const uint16_t*>(scales_bytes.data);
  } else {
    return;
  }

  // Resolve table backing bytes: the table's weights in the flatbuffer, or
  // its external buffer, in the in-memory weight map or as a read-only mmap
  // of the external weight file (64-bit platforms). Without external weight
  // sources, weights that the model has for the table are the table: they are
  // in the flatbuffer, or LiteRT read them from the file beside the model
  // that the compiled model reads too. With such sources, the serialized
  // model tells: a table that is an external buffer is read from its source,
  // whatever weights the model has for it (a copy of a file beside the model,
  // where the compiled model reads the caller's source).
  const WeightBytesView inline_table = GetWeightBytes(table_tensor);
  const bool has_inline_table =
      inline_table.data != nullptr && inline_table.size == expected_table_bytes;
  bool table_is_external = false;
  if (has_weight_overrides) {
    const tflite::Tensor* serialized_table =
        SerializedTensor(*serialized, table_index);
    if (serialized_table == nullptr) return;
    table_is_external = serialized_table->external_buffer() != 0;
    if (!table_is_external && !has_inline_table) return;
  } else if (!has_inline_table) {
    if (inline_table.size != 0) return;
    table_is_external = true;
  }
  if (!table_is_external) {
    fp->table_data = static_cast<const uint8_t*>(inline_table.data);
  } else {
    // The table is an external buffer of the model: the bytes
    // [offset, offset + length) of a named group, as the serialized model
    // says for this very tensor. The group is looked up by that name where
    // LiteRT resolves it for the compiled model (the in-memory weight map,
    // the sections of the weight file), and nothing is read without it: not
    // "the only group" of either, and not a group that merely has the table's
    // size. Without the serialized model, or when it does not resolve to
    // exactly one source that holds the range, the compiled model is kept.
    const char* table_name = nullptr;
    if (!serialized.has_value() ||
        LiteRtGetTensorName(table_tensor, &table_name) != kLiteRtStatusOk ||
        table_name == nullptr) {
      return;
    }
    const std::optional<ExternalTensorBytes> external = FindExternalTensorBytes(
        *serialized, table_index, table_name, table_type);
    if (!external.has_value() || external->length != expected_table_bytes) {
      return;
    }
    const absl::Span<const std::byte>* in_memory = nullptr;
    if (weight_in_memory_map_ != nullptr) {
      if (auto it = weight_in_memory_map_->find(external->group);
          it != weight_in_memory_map_->end()) {
        in_memory = &it->second;
      }
    }
    const auto section_it = external_weight_sections_.find(external->group);
    const bool in_sections = section_it != external_weight_sections_.end();
    // In both: two sources for one group. In neither: a group that is
    // resolved elsewhere (a weight file by its path).
    if ((in_memory != nullptr) == in_sections) return;
    if (in_memory != nullptr) {
      if (external->offset > in_memory->size() ||
          external->length > in_memory->size() - external->offset) {
        return;
      }
      fp->table_data = reinterpret_cast<const uint8_t*>(in_memory->data()) +
                       external->offset;
    } else {
      if (sizeof(void*) < 8 || !external_weight_file_.has_value() ||
          !external_weight_file_->IsValid()) {
        return;
      }
      const uint64_t section_offset = section_it->second.offset;
      const uint64_t section_length = section_it->second.length;
      if (external->offset > section_length ||
          external->length > section_length - external->offset ||
          section_offset >
              std::numeric_limits<uint64_t>::max() - external->offset) {
        return;
      }
      auto mapped = MemoryMappedFile::Create(
          external_weight_file_->file(), section_offset + external->offset,
          external->length, /*key=*/"", MemoryMappedFile::Access::kRead);
      if (!mapped.ok() || (*mapped)->data() == nullptr ||
          (*mapped)->length() != expected_table_bytes) {
        return;
      }
      fp->mapped_file = std::move(*mapped);
      fp->table_data = static_cast<const uint8_t*>(fp->mapped_file->data());
#if defined(__unix__) || defined(__APPLE__)
      if (expected_table_bytes >= (uint64_t{1} << 20)) {
        const size_t page_size = MemoryMappedFile::GetOffsetAlignment();
        const uintptr_t raw = reinterpret_cast<uintptr_t>(fp->table_data);
        const uintptr_t aligned = raw & ~(page_size - 1);
        const size_t len = static_cast<size_t>(expected_table_bytes) +
                           static_cast<size_t>(raw - aligned);
        (void)::madvise(reinterpret_cast<void*>(aligned), len, MADV_RANDOM);
      }
#endif
    }
  }

  // Match either single-token lookup or bit-decomposed windowed n-gram hash.
  if (token_window_size_ == 1) {
    std::vector<LiteRtOp> prefix_ops;
    if (fp->row_dim != floats_per_token_output_ ||
        !MatchSingleTokenPrefix(indices_tensor, sg_in, &prefix_ops)) {
      return;
    }
    // Nothing else in the graph: every op is the lookup, one of the ops from
    // the input to the lookup's indices, or one of those from its output to
    // the subgraph's one output, and is only one of the three. The compiled
    // model runs every op of the subgraph, whether or not the embedding
    // depends on it: an op the native path does not run may fail for a token
    // (or write a state), which no probe of a few tokens tells.
    absl::flat_hash_set<LiteRtOp> accounted(prefix_ops.begin(),
                                            prefix_ops.end());
    accounted.insert(lookup_op);
    accounted.insert(suffix_ops.begin(), suffix_ops.end());
    if (accounted.size() != prefix_ops.size() + 1 + suffix_ops.size() ||
        accounted.size() != static_cast<size_t>(num_ops)) {
      ABSL_LOG(INFO) << "EmbeddingLookupText: the lookup chain accounts for "
                     << accounted.size() << " of the subgraph's " << num_ops
                     << " ops; keeping compiled model path.";
      return;
    }
    fp->mode = NativeFastPath::Mode::kSingleToken;
    fp->window_size = 1;
    fp->total_heads = 1;
  } else {
    // The whole graph is matched structurally (`WindowedNgramMatcher`): the
    // negative-token and EOS rewrites of every window column, and every op of
    // the hash, from the window to the row indices.
    WindowedNgramParams params;
    if (!MatchWindowedNgramHash(subgraph, sg_in, lookup_op, token_window_size_,
                                fp->num_rows, suffix_ops, &params)) {
      return;
    }
    fp->mode = NativeFastPath::Mode::kWindowedNgramHash;
    fp->window_size = token_window_size_;
    fp->eos_token_id = params.eos_token_id;
    fp->heads_per_ngram = params.heads_per_ngram;
    fp->multipliers = std::move(params.multipliers);
    fp->head_primes = std::move(params.head_primes);
    fp->head_offsets = std::move(params.head_offsets);
    fp->head_top_bit_adjust = std::move(params.head_top_bit_adjust);
    fp->total_heads = fp->head_primes.size();
    if (fp->total_heads == 0 || fp->multipliers.size() != token_window_size_ ||
        fp->head_top_bit_adjust.size() != fp->total_heads ||
        fp->total_heads * fp->row_dim != floats_per_token_output_) {
      return;
    }
  }

  // Self-verify bit-for-bit against the compiled model on diverse test windows
  // before activating the fast path.
  std::vector<std::vector<int32_t>> probes;
  if (fp->mode == NativeFastPath::Mode::kSingleToken) {
    probes.push_back({0});
    if (fp->num_rows > 1) probes.push_back({1});
    if (fp->num_rows > 42) probes.push_back({42});
    if (fp->num_rows > 2) {
      probes.push_back({static_cast<int32_t>(
          std::min<uint64_t>(fp->num_rows - 1, 999999))});
    }
  } else {
    const int32_t eos = fp->eos_token_id;
    auto make_window = [&](std::initializer_list<int32_t> tail) {
      std::vector<int32_t> w(token_window_size_, kWindowPadTokenId);
      size_t start =
          token_window_size_ > tail.size() ? token_window_size_ - tail.size()
                                           : 0;
      size_t skip =
          tail.size() > token_window_size_ ? tail.size() - token_window_size_
                                           : 0;
      size_t idx = 0;
      for (int32_t v : tail) {
        if (idx >= skip) w[start + idx - skip] = v;
        ++idx;
      }
      return w;
    };
    probes.push_back(make_window({-1, -1, 0}));
    probes.push_back(make_window({-1, 1, 2}));
    probes.push_back(make_window({eos, 1, 2}));
    probes.push_back(make_window({1, eos, 2}));
    probes.push_back(make_window({1, 2, eos}));
    probes.push_back(make_window({42, 100, 999}));
    const int32_t hi = eos > 1 ? eos - 1 : 7;
    probes.push_back(
        make_window({hi, std::max(0, hi - 1000), std::max(0, hi - 12345)}));

    // The structural match above already proves when tokens are replaced by
    // EOS. As a second, independent check, probe every value at which the
    // native rule changes (negative / multimodal tokens, 0 and EOS, each with
    // both neighbours) at every window position, with real tokens before and
    // after.
    const size_t window_size = token_window_size_;
    std::vector<int32_t> specials = {-4, -3, -2, -1};
    auto add_with_neighbors = [&specials](int32_t c) {
      for (int64_t v = int64_t{c} - 1; v <= int64_t{c} + 1; ++v) {
        if (v > -int64_t{kNgramTokenLimit} && v < int64_t{kNgramTokenLimit}) {
          specials.push_back(static_cast<int32_t>(v));
        }
      }
    };
    add_with_neighbors(0);
    add_with_neighbors(eos);
    std::sort(specials.begin(), specials.end());
    specials.erase(std::unique(specials.begin(), specials.end()),
                   specials.end());

    // Ordinary, pairwise distinct tokens that are not special themselves.
    std::vector<int32_t> base(window_size);
    for (size_t i = 0; i < window_size; ++i) {
      int64_t v = 5 + 2 * static_cast<int64_t>(i);
      while (v < kNgramTokenLimit &&
             std::binary_search(specials.begin(), specials.end(),
                                static_cast<int32_t>(v))) {
        v += 1024;
      }
      if (v >= kNgramTokenLimit) return;
      base[i] = static_cast<int32_t>(v);
    }
    probes.push_back(base);
    for (size_t p = 0; p < window_size; ++p) {
      for (int32_t v : specials) {
        std::vector<int32_t> w = base;
        w[p] = v;
        probes.push_back(std::move(w));
      }
    }
    const int32_t pair_values[] = {-1, eos};
    for (size_t p = 0; p < window_size; ++p) {
      for (size_t q = p + 1; q < window_size; ++q) {
        for (int32_t vp : pair_values) {
          for (int32_t vq : pair_values) {
            std::vector<int32_t> w = base;
            w[p] = vp;
            w[q] = vq;
            probes.push_back(std::move(w));
          }
        }
      }
    }
    probes.emplace_back(window_size, -1);
    probes.emplace_back(window_size, eos);

    // With the multipliers of a real model none of the windows above reaches
    // bit 63 of the hash, which a graph may weigh as -2^63. Probe the smallest
    // current tokens whose product has that bit, if the native path serves
    // them.
    const uint64_t current_multiplier = fp->multipliers[0];
    if (current_multiplier != 0) {
      const uint64_t first =
          ((uint64_t{1} << 63) - 1) / current_multiplier + 1;
      for (uint64_t token = first;
           token < first + 3 &&
           token < static_cast<uint64_t>(kNgramTokenLimit);
           ++token) {
        std::vector<int32_t> w = base;
        w[window_size - 1] = static_cast<int32_t>(token);
        probes.push_back(std::move(w));
      }
    }
  }

  const size_t bytes_per_token = floats_per_token_output_ * sizeof(float);
  std::vector<uint8_t> ref_buf(bytes_per_token);
  std::vector<float> fast_buf(floats_per_token_output_);
  for (const auto& probe : probes) {
    if (!LookupWindowWithCompiledModel(probe, absl::MakeSpan(ref_buf)).ok()) {
      return;
    }
    // A probe that the native path leaves to the compiled model verifies
    // nothing: it fails like one that differs.
    if (!fp->LookupSingleWindow(probe, fast_buf.data()) ||
        std::memcmp(ref_buf.data(), fast_buf.data(), bytes_per_token) != 0) {
      ABSL_LOG(WARNING)
          << "EmbeddingLookupText: native fast path self-verification "
             "failed on token window ["
          << absl::StrJoin(probe, ", ") << "]; keeping compiled model path.";
      return;
    }
  }

  ABSL_LOG(INFO) << "EmbeddingLookupText: enabled native fast path (mode="
                 << (fp->mode == NativeFastPath::Mode::kSingleToken
                         ? "single_token"
                         : "windowed_ngram_hash")
                 << ", rows=" << fp->num_rows << ", row_dim=" << fp->row_dim
                 << ", heads=" << fp->total_heads
                 << ", window=" << fp->window_size << ")";
  fast_path_ = std::move(fp);
}
}  // namespace litert::lm
