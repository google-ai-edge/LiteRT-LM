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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_NVIDIA_TENSOR_BUFFER_COPIER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_NVIDIA_TENSOR_BUFFER_COPIER_H_

#include <cstddef>
#include <memory>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "runtime/executor/nvidia/tensor_buffer_copier.h"

namespace litert::lm::nvidia {

// One copy of the device copy function of NVIDIA's dispatch library. The
// layout is that of `LiteRtDispatchNvidiaTensorBufferCopy` of the dispatch
// library's `tensor_buffer_copy_c_api.h`, repeated here because the function
// is found by its name at run time, in whatever dispatch library is loaded.
struct NvidiaTensorBufferCopy {
  LiteRtTensorBuffer src;  // Not owned.
  size_t src_offset;       // Bytes of the packed host representation.
  LiteRtTensorBuffer dst;  // Not owned.
  size_t dst_offset;
  size_t size;  // Bytes, more than 0.
};

// `LiteRtDispatchNvidiaCopyTensorBuffers` of NVIDIA's dispatch library: copies
// on the device, in the order of `copies`, what a host copy between the
// buffers' packed host representations would copy, without locking a buffer
// on the host. It checks all copies before the first: on
// kLiteRtStatusErrorInvalidArgument and kLiteRtStatusErrorUnsupported nothing
// was written. Unsupported is for copies that cannot stay on the device (e.g.
// a buffer that is not a device buffer). After any other error the
// destinations are unspecified.
using NvidiaCopyTensorBuffersFn =
    LiteRtStatus (*)(const NvidiaTensorBufferCopy* copies, size_t num_copies);

// The name that the dispatch library exports the function under.
inline constexpr char kNvidiaCopyTensorBuffersSymbol[] =
    "LiteRtDispatchNvidiaCopyTensorBuffers";

// `LiteRtDispatchNvidiaCopyTensorBuffersAsync` of NVIDIA's dispatch library,
// under its name there: as the function above, but it returns once the copies
// are queued on the device. The dispatch library waits for them before any
// later call into it observes or changes a buffer, so they are done wherever
// they can be seen. A device error of a queued copy fails the call that waits
// for it.
inline constexpr char kNvidiaCopyTensorBuffersAsyncSymbol[] =
    "LiteRtDispatchNvidiaCopyTensorBuffersAsync";

// The device copy functions of a dispatch library.
struct NvidiaDeviceCopyFunctions {
  // `LiteRtDispatchNvidiaCopyTensorBuffers`. Must not be null.
  NvidiaCopyTensorBuffersFn copy = nullptr;
  // `LiteRtDispatchNvidiaCopyTensorBuffersAsync`; null for a dispatch library
  // without it.
  NvidiaCopyTensorBuffersFn copy_async = nullptr;
};

// How a device copier copies.
struct NvidiaTensorBufferCopierOptions {
  // Queues the copies with `NvidiaDeviceCopyFunctions::copy_async`, if there
  // is one, instead of waiting for them. `CreateTensorBufferCopierForNvidia()`
  // sets it for LITERT_NVIDIA_MTP_ASYNC_COPY=1.
  bool async_copy = false;
};

// Creates a copier that copies on NVIDIA's device with `copy_tensor_buffers`.
// It refuses the batches that every copier refuses, before the device sees
// them. A batch that the device does not support is copied with host locks
// instead, as a whole; an error of the device after its checks is returned,
// never retried on the host. `stays_on_device()` is true until a batch was
// copied with host locks.
//
// `copy_tensor_buffers` must not be null, and must stay callable for the
// copier's lifetime.
std::unique_ptr<TensorBufferCopier> CreateNvidiaTensorBufferCopier(
    NvidiaCopyTensorBuffersFn copy_tensor_buffers);

// As above, with the functions and the options spelled out: the copier above
// is the one of `{.copy = copy_tensor_buffers}` and of default options. What
// the comment above says of the device holds for whichever function copies.
std::unique_ptr<TensorBufferCopier> CreateNvidiaTensorBufferCopier(
    const NvidiaDeviceCopyFunctions& functions,
    const NvidiaTensorBufferCopierOptions& options);

// Creates the copier for a model on NVIDIA's backend: the device copier, with
// the function of the dispatch library that the LiteRT runtime has loaded from
// `dispatch_library_dir`, or the host copier if that library is not loaded,
// exports no such function, or the environment variable
// LITERT_NVIDIA_MTP_DEVICE_COPY is 0. Never loads a dispatch library itself: a
// second instance would not share the device state of the buffers.
//
// With LITERT_NVIDIA_MTP_ASYNC_COPY=1 (read once per process), the device
// copier queues its copies without waiting for them, if the dispatch library
// exports the function for that.
std::unique_ptr<TensorBufferCopier> CreateTensorBufferCopierForNvidia(
    absl::string_view dispatch_library_dir);

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_NVIDIA_TENSOR_BUFFER_COPIER_H_
