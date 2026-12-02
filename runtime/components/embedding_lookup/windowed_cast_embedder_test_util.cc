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

#include "runtime/components/embedding_lookup/windowed_cast_embedder_test_util.h"

#include <cstdint>
#include <vector>

#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
// `third_party/tensorflow/lite/schema/schema_generated.h` is used directly for
// OSS/Copybara compatibility.
#include "tflite/schema/schema_generated.h"  // from @litert  // NOLINT(misc-include-cleaner)

namespace litert::lm {

// NOLINTBEGIN(misc-include-cleaner)
std::vector<uint8_t> BuildWindowedCastEmbedderModelBuffer(
    int32_t window_size, tflite::TensorType input_type) {
  return BuildCastEmbedderModelBufferWithDims({1, 1, window_size}, input_type);
}

std::vector<uint8_t> BuildCastEmbedderModelBufferWithDims(
    const std::vector<int32_t>& dims, tflite::TensorType input_type) {
  flatbuffers::FlatBufferBuilder builder;

  auto opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_CAST);
  auto opcodes_vec = builder.CreateVector({opcode});
  auto empty_buffer = tflite::CreateBuffer(builder);
  auto buffers_vec = builder.CreateVector({empty_buffer});

  auto input_tensor =
      tflite::CreateTensor(builder, builder.CreateVector(dims), input_type,
                           /*buffer=*/0, builder.CreateString("tokens"));
  auto output_tensor = tflite::CreateTensor(
      builder, builder.CreateVector(dims), tflite::TensorType_FLOAT32,
      /*buffer=*/0, builder.CreateString("embeddings"));
  auto tensors_vec = builder.CreateVector({input_tensor, output_tensor});

  std::vector<int32_t> op_inputs = {0};
  std::vector<int32_t> op_outputs = {1};
  auto cast_options = tflite::CreateCastOptions(builder, input_type,
                                                tflite::TensorType_FLOAT32);
  auto op = tflite::CreateOperator(
      builder, /*opcode_index=*/0, builder.CreateVector(op_inputs),
      builder.CreateVector(op_outputs), tflite::BuiltinOptions_CastOptions,
      cast_options.Union());
  auto ops_vec = builder.CreateVector({op});

  std::vector<int32_t> sg_inputs = {0};
  std::vector<int32_t> sg_outputs = {1};
  auto subgraph = tflite::CreateSubGraph(
      builder, tensors_vec, builder.CreateVector(sg_inputs),
      builder.CreateVector(sg_outputs), ops_vec, builder.CreateString("main"));
  auto subgraphs_vec = builder.CreateVector({subgraph});

  auto input_map =
      tflite::CreateTensorMap(builder, builder.CreateString("tokens"), 0);
  auto output_map =
      tflite::CreateTensorMap(builder, builder.CreateString("embeddings"), 1);
  auto sig_def = tflite::CreateSignatureDef(
      builder, builder.CreateVector({input_map}),
      builder.CreateVector({output_map}),
      builder.CreateString("serving_default"), /*subgraph_index=*/0);
  auto sig_defs_vec = builder.CreateVector({sig_def});

  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, subgraphs_vec,
      builder.CreateString("windowed_cast_embedder"), buffers_vec,
      /*metadata_buffer=*/0, /*metadata=*/0, sig_defs_vec);
  builder.Finish(model, "TFL3");
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}
// NOLINTEND(misc-include-cleaner)

}  // namespace litert::lm
