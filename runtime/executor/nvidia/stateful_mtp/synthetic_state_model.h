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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_SYNTHETIC_STATE_MODEL_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_SYNTHETIC_STATE_MODEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "runtime/proto/executor_metadata.pb.h"
// `third_party/tensorflow/lite/schema/schema_generated.h` is used directly for
// OSS/Copybara compatibility.
#include "tflite/schema/schema_generated.h"  // from @litert  // NOLINT(misc-include-cleaner)

// For the tests of the rolling state verifier: base models built in the
// process, operator by operator, with states of the shapes and kinds that
// recurrent, state-space and sparse-attention language models keep. They have
// no weights: every value is a small integer, kept as FLOAT32 or INT32 and
// reduced with FLOOR_MOD, so that a test can compute every byte of every
// state on its own.
//
// A model has the signatures `decode` (one row) and `verify_<W>` (W rows).
// Each takes `tokens` INT32 [1, W], `input_pos` INT32 [W] and the states, and
// returns `logits` FLOAT32 [1, W, kSyntheticVocabSize], the states, and for a
// state with `taps` the per-row outputs `kv_cache_vstep<t>_<suffix>` for t in
// [0, W - 2]: the state after the rows 0 to t.
//
// A row with the token x at the position p turns every state s into s', with
// M = kSyntheticModulus and the constants of `SyntheticCoefficientsOf()`:
//   - recurrent: s'[i] = (3 * s[i] + scale[i] * (x + 1) + offset[i]) mod M.
//   - shift register: the slices along `axis` move one index down and the
//     last one becomes r[j] = (scale[j] * (x + 2) + offset[j]) mod M.
//   - position indexed: the slice of index p along `axis` becomes
//     (scale[i] * (x + 3) + offset[i] + p) mod M, and nothing else changes.
//   - position ring: as position indexed, with the index p mod the size of
//     `axis`.
// The row's logits are -|v - next| for each token v, where next is the sum of
// weight[i] * s'[i] over every state, mod kSyntheticVocabSize. The sum of a
// position-indexed state takes the slices up to p only: later ones are never
// read.
namespace litert::lm::nvidia {

// NOLINTBEGIN(misc-include-cleaner)

inline constexpr int kSyntheticVocabSize = 17;
inline constexpr int kSyntheticContextSize = 20;
inline constexpr int kSyntheticModulus = 13;

enum class SyntheticStateKind {
  kRecurrent,
  kShiftRegister,
  kPositionIndexed,
  kPositionRing,
};

// One state of a synthetic model.
struct SyntheticState {
  std::string name;
  SyntheticStateKind kind = SyntheticStateKind::kRecurrent;
  std::vector<int32_t> shape;
  // The axis that shifts, or that the position indexes. Unused for a
  // recurrent state.
  int axis = 0;
  // INT32 in place of FLOAT32. For the position-indexed kinds only.
  bool is_int32 = false;
  // Whether the verify signatures return the per-row outputs of the state.
  bool taps = false;
  // If not negative, the per-row output that the verify signatures leave out.
  int missing_tap = -1;
  // Makes the constants of the state differ from those of the other states.
  uint32_t salt = 0;
};

// A synthetic model: its states, and the widths of its verify signatures.
struct SyntheticStateModel {
  std::vector<SyntheticState> states;
  std::vector<int> verify_widths = {2, 3, 4};
};

// The number of elements of a tensor of `shape`.
inline size_t SyntheticNumElements(const std::vector<int32_t>& shape) {
  size_t num_elements = 1;
  for (const int32_t dim : shape) {
    num_elements *= static_cast<size_t>(dim);
  }
  return num_elements;
}

// The shape of one slice of `state` along its axis.
inline std::vector<int32_t> SyntheticSliceShape(const SyntheticState& state) {
  std::vector<int32_t> shape = state.shape;
  shape[static_cast<size_t>(state.axis)] = 1;
  return shape;
}

// The constants of a state. `weight` has the shape of the state, and so have
// `scale` and `offset`, except for a shift register, where they have the
// shape of one slice.
struct SyntheticCoefficients {
  std::vector<int32_t> scale;   // In [1, 5].
  std::vector<int32_t> offset;  // In [0, kSyntheticModulus).
  std::vector<int32_t> weight;  // In [1, 7].
};

inline SyntheticCoefficients SyntheticCoefficientsOf(
    const SyntheticState& state) {
  const size_t num_elements = SyntheticNumElements(state.shape);
  const size_t num_updated =
      state.kind == SyntheticStateKind::kShiftRegister
          ? SyntheticNumElements(SyntheticSliceShape(state))
          : num_elements;
  uint32_t random = 2463534242u + 747796405u * state.salt;
  const auto next = [&random](uint32_t bound) {
    random = random * 1664525u + 1013904223u;
    return static_cast<int32_t>((random >> 16) % bound);
  };
  SyntheticCoefficients coefficients;
  coefficients.scale.reserve(num_updated);
  coefficients.offset.reserve(num_updated);
  coefficients.weight.reserve(num_elements);
  for (size_t i = 0; i < num_updated; ++i) {
    coefficients.scale.push_back(1 + next(5));
    coefficients.offset.push_back(next(kSyntheticModulus));
  }
  for (size_t i = 0; i < num_elements; ++i) {
    coefficients.weight.push_back(1 + next(7));
  }
  return coefficients;
}

// The name of the per-row output of `state_name` after the row `step`.
inline std::string SyntheticTapName(absl::string_view state_name, int step) {
  constexpr absl::string_view kStatePrefix = "kv_cache_";
  return absl::StrCat("kv_cache_vstep", step, "_",
                      state_name.substr(kStatePrefix.size()));
}

// States of the shapes of a recurrent model with short convolutions and
// sparse attention: a rank-4 recurrent state, a rank-3 convolution state of
// three rows, a key and a value cache, and an INT32 cache of the attention's
// indexer. With `taps`, the recurrent and the convolution state have per-row
// outputs.
inline SyntheticStateModel Gdp3ShapedModel(bool taps) {
  SyntheticStateModel model;
  model.states = {
      {.name = "kv_cache_r_0",
       .kind = SyntheticStateKind::kRecurrent,
       .shape = {1, 2, 4, 8},
       .taps = taps,
       .salt = 1},
      {.name = "kv_cache_c_0",
       .kind = SyntheticStateKind::kShiftRegister,
       .shape = {1, 3, 5},
       .axis = 1,
       .taps = taps,
       .salt = 2},
      {.name = "kv_cache_k_0",
       .kind = SyntheticStateKind::kPositionIndexed,
       .shape = {1, 1, kSyntheticContextSize, 2},
       .axis = 2,
       .salt = 3},
      {.name = "kv_cache_v_0",
       .kind = SyntheticStateKind::kPositionIndexed,
       .shape = {1, 1, kSyntheticContextSize, 2},
       .axis = 2,
       .salt = 4},
      {.name = "kv_cache_idx_k_0",
       .kind = SyntheticStateKind::kPositionIndexed,
       .shape = {1, kSyntheticContextSize, 2},
       .axis = 1,
       .is_int32 = true,
       .salt = 5},
  };
  return model;
}

// States of the shapes of a state-space model with grouped-query attention: a
// recurrent state and a convolution state without a batch dimension, and a
// key and a value cache whose sequence axes differ. With `taps`, the
// recurrent and the convolution state have per-row outputs.
inline SyntheticStateModel Mamba2ShapedModel(bool taps) {
  SyntheticStateModel model;
  model.states = {
      {.name = "kv_cache_r_0",
       .kind = SyntheticStateKind::kRecurrent,
       .shape = {2, 3, 4},
       .taps = taps,
       .salt = 6},
      {.name = "kv_cache_c_0",
       .kind = SyntheticStateKind::kShiftRegister,
       .shape = {3, 6},
       .axis = 0,
       .taps = taps,
       .salt = 7},
      {.name = "kv_cache_k_0",
       .kind = SyntheticStateKind::kPositionIndexed,
       .shape = {1, 2, kSyntheticContextSize, 3},
       .axis = 2,
       .salt = 8},
      {.name = "kv_cache_v_0",
       .kind = SyntheticStateKind::kPositionIndexed,
       .shape = {1, 2, 3, kSyntheticContextSize},
       .axis = 3,
       .salt = 9},
  };
  return model;
}

// The executor metadata of `model`: the position-indexed states as global key
// or value caches with their sequence axes, the others as fixed-size states.
inline proto::ExecutorMetadata SyntheticStateModelMetadata(
    const SyntheticStateModel& model) {
  proto::ExecutorMetadata metadata;
  for (const SyntheticState& state : model.states) {
    proto::StateBuffer* state_buffer =
        metadata.mutable_llm_executor_metadata()->add_state_buffers();
    state_buffer->set_prefill_input_name(state.name);
    state_buffer->set_prefill_output_name(state.name);
    state_buffer->set_decode_input_name(state.name);
    state_buffer->set_decode_output_name(state.name);
    if (state.kind != SyntheticStateKind::kPositionIndexed) {
      state_buffer->set_type(proto::StateBuffer::TYPE_LINEAR_ATTENTION);
      continue;
    }
    state_buffer->set_type(absl::StrContains(state.name, "_v_")
                               ? proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE
                               : proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE);
    state_buffer->set_sequence_axis(state.axis);
  }
  return metadata;
}

// Builds the bytes of a synthetic model, one subgraph for each signature.
class SyntheticStateModelBuilder {
 public:
  using Shape = std::vector<int32_t>;

  static std::vector<uint8_t> Build(const SyntheticStateModel& model) {
    SyntheticStateModelBuilder builder;
    builder.AddSignature(model, "decode", 1);
    for (const int width : model.verify_widths) {
      builder.AddSignature(model, absl::StrCat("verify_", width), width);
    }
    return builder.Finish();
  }

 private:
  static constexpr tflite::TensorType kFloat = tflite::TensorType_FLOAT32;
  static constexpr tflite::TensorType kInt = tflite::TensorType_INT32;
  static constexpr tflite::TensorType kBool = tflite::TensorType_BOOL;

  SyntheticStateModelBuilder() {
    buffers_.push_back(tflite::CreateBuffer(builder_));  // 0: no data
  }

  template <typename T>
  static std::vector<uint8_t> BytesOf(const std::vector<T>& values) {
    std::vector<uint8_t> bytes(values.size() * sizeof(T));
    if (!bytes.empty()) {
      std::memcpy(bytes.data(), values.data(), bytes.size());
    }
    return bytes;
  }

  int Tensor(Shape shape, tflite::TensorType type,
             const std::vector<uint8_t>& bytes, absl::string_view name = "") {
    uint32_t buffer = 0;
    if (!bytes.empty()) {
      buffer = static_cast<uint32_t>(buffers_.size());
      buffers_.push_back(
          tflite::CreateBuffer(builder_, builder_.CreateVector(bytes)));
    }
    const int index = static_cast<int>(tensors_.size());
    tensors_.push_back(tflite::CreateTensor(
        builder_, builder_.CreateVector(shape), type, buffer,
        builder_.CreateString(name.empty() ? absl::StrCat("t", index)
                                           : std::string(name))));
    return index;
  }

  int Input(absl::string_view name, Shape shape, tflite::TensorType type) {
    const int input = Tensor(std::move(shape), type, {}, name);
    inputs_.emplace_back(std::string(name), input);
    return input;
  }

  void Output(absl::string_view name, int tensor) {
    outputs_.emplace_back(std::string(name), tensor);
  }

  int Ints(Shape shape, const std::vector<int32_t>& values) {
    return Tensor(std::move(shape), kInt, BytesOf(values));
  }

  int Floats(Shape shape, const std::vector<int32_t>& values) {
    return Tensor(std::move(shape), kFloat,
                  BytesOf(std::vector<float>(values.begin(), values.end())));
  }

  // The constant `values` as `type`, FLOAT32 or INT32.
  int Constant(Shape shape, const std::vector<int32_t>& values,
               tflite::TensorType type) {
    return type == kFloat ? Floats(std::move(shape), values)
                          : Ints(std::move(shape), values);
  }

  int Op(tflite::BuiltinOperator code, std::vector<int> inputs, Shape shape,
         tflite::TensorType type,
         tflite::BuiltinOptions options_type = tflite::BuiltinOptions_NONE,
         flatbuffers::Offset<void> options = 0) {
    const int output = Tensor(std::move(shape), type, {});
    auto opcode = opcode_indices_.find(code);
    if (opcode == opcode_indices_.end()) {
      opcode =
          opcode_indices_.emplace(code, static_cast<uint32_t>(opcodes_.size()))
              .first;
      // Operators beyond the first 127 have a placeholder for their old code.
      opcodes_.push_back(tflite::CreateOperatorCode(
          builder_,
          static_cast<int8_t>(std::min<int>(
              code, tflite::BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES)),
          /*custom_code=*/0, /*version=*/1, code));
    }
    ops_.push_back(tflite::CreateOperator(
        builder_, opcode->second, builder_.CreateVector(inputs),
        builder_.CreateVector(std::vector<int32_t>{output}), options_type,
        options));
    return output;
  }

  int Add(int a, int b, Shape shape, tflite::TensorType type = kFloat) {
    return Op(tflite::BuiltinOperator_ADD, {a, b}, std::move(shape), type,
              tflite::BuiltinOptions_AddOptions,
              tflite::CreateAddOptions(builder_).Union());
  }

  int Sub(int a, int b, Shape shape, tflite::TensorType type = kFloat) {
    return Op(tflite::BuiltinOperator_SUB, {a, b}, std::move(shape), type,
              tflite::BuiltinOptions_SubOptions,
              tflite::CreateSubOptions(builder_).Union());
  }

  int Mul(int a, int b, Shape shape, tflite::TensorType type = kFloat) {
    return Op(tflite::BuiltinOperator_MUL, {a, b}, std::move(shape), type,
              tflite::BuiltinOptions_MulOptions,
              tflite::CreateMulOptions(builder_).Union());
  }

  int FloorMod(int a, int b, Shape shape, tflite::TensorType type = kFloat) {
    return Op(tflite::BuiltinOperator_FLOOR_MOD, {a, b}, std::move(shape), type,
              tflite::BuiltinOptions_FloorModOptions,
              tflite::CreateFloorModOptions(builder_).Union());
  }

  int ToFloat(int input, Shape shape) {
    return Op(tflite::BuiltinOperator_CAST, {input}, std::move(shape), kFloat,
              tflite::BuiltinOptions_CastOptions,
              tflite::CreateCastOptions(builder_, kInt, kFloat).Union());
  }

  // EQUAL or LESS_EQUAL of INT32 tensors.
  int Compare(tflite::BuiltinOperator code, int a, int b, Shape shape) {
    if (code == tflite::BuiltinOperator_EQUAL) {
      return Op(code, {a, b}, std::move(shape), kBool,
                tflite::BuiltinOptions_EqualOptions,
                tflite::CreateEqualOptions(builder_).Union());
    }
    return Op(code, {a, b}, std::move(shape), kBool,
              tflite::BuiltinOptions_LessEqualOptions,
              tflite::CreateLessEqualOptions(builder_).Union());
  }

  int Select(int condition, int x, int y, Shape shape,
             tflite::TensorType type) {
    return Op(tflite::BuiltinOperator_SELECT_V2, {condition, x, y},
              std::move(shape), type, tflite::BuiltinOptions_SelectV2Options,
              tflite::CreateSelectV2Options(builder_).Union());
  }

  int Reshape(int input, Shape shape, tflite::TensorType type) {
    const int new_shape = Ints({static_cast<int32_t>(shape.size())}, shape);
    const auto options =
        tflite::CreateReshapeOptions(builder_, builder_.CreateVector(shape));
    return Op(tflite::BuiltinOperator_RESHAPE, {input, new_shape},
              std::move(shape), type, tflite::BuiltinOptions_ReshapeOptions,
              options.Union());
  }

  int Slice(int input, const Shape& begin, const Shape& size,
            tflite::TensorType type) {
    const int32_t rank = static_cast<int32_t>(begin.size());
    return Op(tflite::BuiltinOperator_SLICE,
              {input, Ints({rank}, begin), Ints({rank}, size)}, size, type,
              tflite::BuiltinOptions_SliceOptions,
              tflite::CreateSliceOptions(builder_).Union());
  }

  int Concatenation(std::vector<int> inputs, int32_t axis, Shape shape,
                    tflite::TensorType type) {
    return Op(tflite::BuiltinOperator_CONCATENATION, std::move(inputs),
              std::move(shape), type,
              tflite::BuiltinOptions_ConcatenationOptions,
              tflite::CreateConcatenationOptions(builder_, axis).Union());
  }

  // The sum of all the elements of the FLOAT32 `input` of `rank`, as [1].
  int SumAll(int input, int32_t rank) {
    Shape axes(static_cast<size_t>(rank));
    for (int32_t i = 0; i < rank; ++i) {
      axes[static_cast<size_t>(i)] = i;
    }
    const int sum =
        Op(tflite::BuiltinOperator_SUM, {input, Ints({rank}, axes)},
           Shape(static_cast<size_t>(rank), 1), kFloat,
           tflite::BuiltinOptions_ReducerOptions,
           tflite::CreateReducerOptions(builder_, /*keep_dims=*/true).Union());
    return Reshape(sum, {1}, kFloat);
  }

  // What a row gives the states: the token and the position, as INT32 [1] and
  // FLOAT32 [1].
  struct Row {
    int token = -1;
    int token_float = -1;
    int position = -1;
    int position_float = -1;
  };

  // The state `state` after `row`, from `current`: the state before the row.
  // `first_row` is the row that reads the state input of the signature.
  int Update(const SyntheticState& state, int current, const Row& row,
             bool first_row) {
    const SyntheticCoefficients coefficients = SyntheticCoefficientsOf(state);
    const tflite::TensorType type = state.is_int32 ? kInt : kFloat;
    const Shape& shape = state.shape;
    const int modulus = Constant({1}, {kSyntheticModulus}, type);
    switch (state.kind) {
      case SyntheticStateKind::kRecurrent: {
        const int carried = Mul(current, Floats({1}, {3}), shape);
        const int fed = Mul(Floats(shape, coefficients.scale),
                            Add(row.token_float, Floats({1}, {1}), {1}), shape);
        return FloorMod(Add(Add(carried, fed, shape),
                            Floats(shape, coefficients.offset), shape),
                        modulus, shape);
      }
      case SyntheticStateKind::kShiftRegister: {
        const Shape slice_shape = SyntheticSliceShape(state);
        const int last = FloorMod(
            Add(Mul(Floats(slice_shape, coefficients.scale),
                    Add(row.token_float, Floats({1}, {2}), {1}), slice_shape),
                Floats(slice_shape, coefficients.offset), slice_shape),
            modulus, slice_shape);
        Shape begin(shape.size(), 0);
        begin[static_cast<size_t>(state.axis)] = 1;
        Shape size = shape;
        --size[static_cast<size_t>(state.axis)];
        // The slice reads all it needs of the state before the concatenation
        // writes the new one, which may be in the same memory.
        return Concatenation({Slice(current, begin, size, kFloat), last},
                             state.axis, shape, kFloat);
      }
      case SyntheticStateKind::kPositionIndexed:
      case SyntheticStateKind::kPositionRing: {
        const int token = state.is_int32 ? row.token : row.token_float;
        const int position = state.is_int32 ? row.position : row.position_float;
        const int value = FloorMod(
            Add(Add(Mul(Constant(shape, coefficients.scale, type),
                        Add(token, Constant({1}, {3}, type), {1}, type), shape,
                        type),
                    Constant(shape, coefficients.offset, type), shape, type),
                position, shape, type),
            modulus, shape, type);
        // A copy of the state input, so that no operator reads the state from
        // the memory that it writes the new state to.
        const int previous =
            first_row ? Add(current, Constant({1}, {0}, type), shape, type)
                      : current;
        return Select(Compare(tflite::BuiltinOperator_EQUAL, AxisRange(state),
                              AxisIndex(state, row), SyntheticSliceMask(state)),
                      value, previous, shape, type);
      }
    }
    return -1;
  }

  // The shape of a mask over the axis of `state`: all ones but the axis.
  static Shape SyntheticSliceMask(const SyntheticState& state) {
    Shape shape(state.shape.size(), 1);
    shape[static_cast<size_t>(state.axis)] =
        state.shape[static_cast<size_t>(state.axis)];
    return shape;
  }

  // The indices along the axis of `state`, INT32 of `SyntheticSliceMask()`.
  int AxisRange(const SyntheticState& state) {
    const int32_t size = state.shape[static_cast<size_t>(state.axis)];
    Shape range(static_cast<size_t>(size));
    for (int32_t i = 0; i < size; ++i) {
      range[static_cast<size_t>(i)] = i;
    }
    return Ints(SyntheticSliceMask(state), range);
  }

  // The index along the axis of `state` that `row` writes, INT32 [1].
  int AxisIndex(const SyntheticState& state, const Row& row) {
    if (state.kind != SyntheticStateKind::kPositionRing) {
      return row.position;
    }
    return FloorMod(row.position,
                    Ints({1}, {state.shape[static_cast<size_t>(state.axis)]}),
                    {1}, kInt);
  }

  // What `updated`, the state `state` after `row`, adds to the sum that
  // decides the row's logits, FLOAT32 [1].
  int Checksum(const SyntheticState& state, int updated, const Row& row) {
    const Shape& shape = state.shape;
    int weighted =
        Mul(state.is_int32 ? ToFloat(updated, shape) : updated,
            Floats(shape, SyntheticCoefficientsOf(state).weight), shape);
    if (state.kind == SyntheticStateKind::kPositionIndexed) {
      const Shape mask_shape = SyntheticSliceMask(state);
      weighted =
          Mul(weighted,
              ToFloat(Compare(tflite::BuiltinOperator_LESS_EQUAL,
                              AxisRange(state), row.position, mask_shape),
                      mask_shape),
              shape);
    }
    return SumAll(weighted, static_cast<int32_t>(shape.size()));
  }

  void AddSignature(const SyntheticStateModel& model, absl::string_view key,
                    int width) {
    tensors_.clear();
    ops_.clear();
    inputs_.clear();
    outputs_.clear();

    const int tokens = Input("tokens", {1, width}, kInt);
    const int positions = Input("input_pos", {width}, kInt);
    std::vector<int> current;
    current.reserve(model.states.size());
    for (const SyntheticState& state : model.states) {
      current.push_back(
          Input(state.name, state.shape, state.is_int32 ? kInt : kFloat));
    }

    std::vector<int> row_logits;
    for (int t = 0; t < width; ++t) {
      Row row;
      row.token = Reshape(Slice(tokens, {0, t}, {1, 1}, kInt), {1}, kInt);
      row.token_float = ToFloat(row.token, {1});
      row.position = Slice(positions, {t}, {1}, kInt);
      row.position_float = ToFloat(row.position, {1});

      int sum = -1;
      for (size_t i = 0; i < model.states.size(); ++i) {
        const SyntheticState& state = model.states[i];
        current[i] = Update(state, current[i], row, /*first_row=*/t == 0);
        if (state.taps && t < width - 1 && t != state.missing_tap) {
          Output(SyntheticTapName(state.name, t), current[i]);
        }
        const int checksum = Checksum(state, current[i], row);
        sum = sum < 0 ? checksum : Add(sum, checksum, {1});
      }
      const int next = FloorMod(sum, Floats({1}, {kSyntheticVocabSize}), {1});
      Shape vocab(kSyntheticVocabSize);
      for (int32_t v = 0; v < kSyntheticVocabSize; ++v) {
        vocab[static_cast<size_t>(v)] = v;
      }
      const int distance =
          Op(tflite::BuiltinOperator_ABS,
             {Sub(Floats({kSyntheticVocabSize}, vocab), next,
                  {kSyntheticVocabSize})},
             {kSyntheticVocabSize}, kFloat, tflite::BuiltinOptions_AbsOptions,
             tflite::CreateAbsOptions(builder_).Union());
      row_logits.push_back(Reshape(
          Op(tflite::BuiltinOperator_NEG, {distance}, {kSyntheticVocabSize},
             kFloat, tflite::BuiltinOptions_NegOptions,
             tflite::CreateNegOptions(builder_).Union()),
          {1, 1, kSyntheticVocabSize}, kFloat));
    }
    Output("logits",
           width == 1 ? row_logits[0]
                      : Concatenation(row_logits, /*axis=*/1,
                                      {1, width, kSyntheticVocabSize}, kFloat));
    for (size_t i = 0; i < model.states.size(); ++i) {
      Output(model.states[i].name, current[i]);
    }

    std::vector<int32_t> input_tensors;
    std::vector<flatbuffers::Offset<tflite::TensorMap>> input_maps;
    for (const auto& [name, tensor] : inputs_) {
      input_tensors.push_back(tensor);
      input_maps.push_back(tflite::CreateTensorMap(
          builder_, builder_.CreateString(name), tensor));
    }
    std::vector<int32_t> output_tensors;
    std::vector<flatbuffers::Offset<tflite::TensorMap>> output_maps;
    for (const auto& [name, tensor] : outputs_) {
      output_tensors.push_back(tensor);
      output_maps.push_back(tflite::CreateTensorMap(
          builder_, builder_.CreateString(name), tensor));
    }
    const uint32_t subgraph_index = static_cast<uint32_t>(subgraphs_.size());
    subgraphs_.push_back(tflite::CreateSubGraph(
        builder_, builder_.CreateVector(tensors_),
        builder_.CreateVector(input_tensors),
        builder_.CreateVector(output_tensors), builder_.CreateVector(ops_),
        builder_.CreateString(std::string(key))));
    signatures_.push_back(tflite::CreateSignatureDef(
        builder_, builder_.CreateVector(input_maps),
        builder_.CreateVector(output_maps),
        builder_.CreateString(std::string(key)), subgraph_index));
  }

  std::vector<uint8_t> Finish() {
    const auto model = tflite::CreateModel(
        builder_, /*version=*/3, builder_.CreateVector(opcodes_),
        builder_.CreateVector(subgraphs_), builder_.CreateString("synthetic"),
        builder_.CreateVector(buffers_), /*metadata_buffer=*/0, /*metadata=*/0,
        builder_.CreateVector(signatures_));
    tflite::FinishModelBuffer(builder_, model);
    return std::vector<uint8_t>(
        builder_.GetBufferPointer(),
        builder_.GetBufferPointer() + builder_.GetSize());
  }

  flatbuffers::FlatBufferBuilder builder_;
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers_;
  std::vector<flatbuffers::Offset<tflite::OperatorCode>> opcodes_;
  std::map<tflite::BuiltinOperator, uint32_t> opcode_indices_;
  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs_;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> signatures_;
  // Of the subgraph under construction.
  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors_;
  std::vector<flatbuffers::Offset<tflite::Operator>> ops_;
  std::vector<std::pair<std::string, int>> inputs_;
  std::vector<std::pair<std::string, int>> outputs_;
};

// The bytes of `model`.
inline std::vector<uint8_t> BuildSyntheticStateModel(
    const SyntheticStateModel& model) {
  return SyntheticStateModelBuilder::Build(model);
}

// NOLINTEND(misc-include-cleaner)

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_SYNTHETIC_STATE_MODEL_H_
