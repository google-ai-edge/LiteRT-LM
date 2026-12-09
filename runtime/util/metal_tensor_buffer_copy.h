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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_METAL_TENSOR_BUFFER_COPY_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_METAL_TENSOR_BUFFER_COPY_H_

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "runtime/util/tensor_buffer_util.h"

namespace litert::lm {

// TODO: b/582556349 - Replace this with the LiteRT batched device copy API once
// LiteRT provides one, instead of maintaining Metal region copies in LiteRT-LM
// (see `DeviceTensorBufferRegionCopyFn` in tensor_buffer_util.h).
//
// Encodes all `copies` between Metal-backed `TensorBuffer`s in a single
// `MTLBlitCommandEncoder` on the `kMetalCommandQueue` stored in `env`, waits
// for completion, and returns true.
//
// Linking `:metal_tensor_buffer_copy` automatically registers this function
// with `RegisterDeviceTensorBufferRegionCopyFn(
//     DeviceTensorBufferCopyBackend::kMetal, ...)` so `CopyTensorBufferRegions`
// and `SupportsFastRollingStateCopy` enable the Metal fast path.
//
// returns: true once all device copies have completed, false when the batch
//   cannot be blitted on Metal (for example missing `kMetalCommandQueue`,
//   non-Metal buffers, non-zero base `Offset()`, device mismatch, or
//   overlapping sub-ranges of the same `MTLBuffer`) so the caller can fall back
//   to a host copy, or a non-OK error status on argument/bounds validation,
//   event synchronization, or Metal command buffer failure.
absl::StatusOr<bool> CopyMetalTensorBufferRegions(
    const litert::Environment& env,
    absl::Span<const TensorBufferRegionCopy> copies);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_METAL_TENSOR_BUFFER_COPY_H_
