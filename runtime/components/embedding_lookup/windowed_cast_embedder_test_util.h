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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_WINDOWED_CAST_EMBEDDER_TEST_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_WINDOWED_CAST_EMBEDDER_TEST_UTIL_H_

#include <cstdint>
#include <vector>

// `third_party/tensorflow/lite/schema/schema_generated.h` is used directly for
// OSS/Copybara compatibility.
#include "tflite/schema/schema_generated.h"  // from @litert  // NOLINT(misc-include-cleaner)

namespace litert::lm {

// Returns a TFLite model with a single `serving_default` signature that casts
// its input `tokens` of shape [1, 1, window_size] and type `input_type` to its
// float32 output `embeddings` of the same shape.
//
// With an int32 input, the model is a (windowed) text embedder whose embedding
// of each token is its token window [t - (window_size - 1), ..., t] as floats,
// which makes the windows that callers pass to it observable in tests. With
// `window_size` 1, it is a single-token embedder whose embedding is the token.
std::vector<uint8_t> BuildWindowedCastEmbedderModelBuffer(
    int32_t window_size,
    tflite::TensorType input_type = tflite::TensorType_INT32);

// Like BuildWindowedCastEmbedderModelBuffer(), but with input and output
// tensors of shape `dims`.
std::vector<uint8_t> BuildCastEmbedderModelBufferWithDims(
    const std::vector<int32_t>& dims,
    tflite::TensorType input_type = tflite::TensorType_INT32);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_WINDOWED_CAST_EMBEDDER_TEST_UTIL_H_
