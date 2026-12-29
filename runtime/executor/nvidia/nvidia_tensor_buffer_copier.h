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
#include <cstdint>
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

// What the dispatch library did with the copies it was asked to queue, in the
// process so far. The layout is that of
// `LiteRtDispatchNvidiaTensorBufferCopyStats` of the dispatch library's
// `tensor_buffer_copy_c_api.h`, repeated here like `NvidiaTensorBufferCopy`.
struct NvidiaTensorBufferCopyStats {
  uint64_t queued_calls;        // Calls that returned without waiting.
  uint64_t queued_copies;       // The entries of those calls.
  uint64_t queued_bytes;        // The bytes of those entries.
  uint64_t joins;               // Waits for queued copies.
  uint64_t joins_that_waited;   // Of those, the copies were still running.
  uint64_t blocking_fallbacks;  // Calls that waited for their copies.
};

// `LiteRtDispatchNvidiaGetTensorBufferCopyStats` of NVIDIA's dispatch library,
// and the name it has there.
using NvidiaGetTensorBufferCopyStatsFn =
    LiteRtStatus (*)(NvidiaTensorBufferCopyStats* stats);
inline constexpr char kNvidiaGetTensorBufferCopyStatsSymbol[] =
    "LiteRtDispatchNvidiaGetTensorBufferCopyStats";

// `LiteRtDispatchNvidiaDeferBegin` and `LiteRtDispatchNvidiaDeferEnd` of
// NVIDIA's dispatch library, and the names they have there. The first opens a
// scope on the calling thread, in which a model run may return once its work
// is queued on the device; the dispatch library waits for such a run before
// any later call into it observes or changes a buffer that the run reads or
// writes, or queues work. The second waits for every such run and closes the
// scope. Both fail with kLiteRtStatusErrorRuntimeFailure when the thread's
// scope is not what they need; the second also when such a run failed.
using NvidiaDeferScopeFn = LiteRtStatus (*)();
inline constexpr char kNvidiaDeferBeginSymbol[] =
    "LiteRtDispatchNvidiaDeferBegin";
inline constexpr char kNvidiaDeferEndSymbol[] = "LiteRtDispatchNvidiaDeferEnd";

// What the dispatch library did in those scopes, in the process so far. The
// layout is that of `LiteRtDispatchNvidiaDeferStats` of the dispatch library's
// `deferred_run_c_api.h`, repeated here like `NvidiaTensorBufferCopy`.
struct NvidiaDeferStats {
  uint64_t scopes;         // Scopes opened.
  uint64_t deferred_runs;  // Runs that returned before they completed.
  uint64_t joins;          // Waits asked for while such a run was pending,
                           // and ends of scopes.
  uint64_t joins_that_found_runs;  // Of those, the ones that waited for one.
};

// `LiteRtDispatchNvidiaGetDeferStats` of NVIDIA's dispatch library, and the
// name it has there.
using NvidiaGetDeferStatsFn = LiteRtStatus (*)(NvidiaDeferStats* stats);
inline constexpr char kNvidiaGetDeferStatsSymbol[] =
    "LiteRtDispatchNvidiaGetDeferStats";

// The device copy functions of a dispatch library.
struct NvidiaDeviceCopyFunctions {
  // `LiteRtDispatchNvidiaCopyTensorBuffers`. Must not be null.
  NvidiaCopyTensorBuffersFn copy = nullptr;
  // `LiteRtDispatchNvidiaCopyTensorBuffersAsync`; null for a dispatch library
  // without it.
  NvidiaCopyTensorBuffersFn copy_async = nullptr;
  // `LiteRtDispatchNvidiaGetTensorBufferCopyStats`; null for a dispatch
  // library without it. Only called for
  // `NvidiaTensorBufferCopierOptions::stats`.
  NvidiaGetTensorBufferCopyStatsFn get_stats = nullptr;
  // `LiteRtDispatchNvidiaDeferBegin` and `LiteRtDispatchNvidiaDeferEnd`; null
  // for a dispatch library without them. Only called for
  // `NvidiaTensorBufferCopierOptions::deferred_runs`.
  NvidiaDeferScopeFn defer_begin = nullptr;
  NvidiaDeferScopeFn defer_end = nullptr;
  // `LiteRtDispatchNvidiaGetDeferStats`; null for a dispatch library without
  // it. Only called for `NvidiaTensorBufferCopierOptions::stats`.
  NvidiaGetDeferStatsFn get_defer_stats = nullptr;
};

// How a device copier copies.
struct NvidiaTensorBufferCopierOptions {
  // Queues the copies with `NvidiaDeviceCopyFunctions::copy_async`, if there
  // is one, instead of waiting for them. `CreateTensorBufferCopierForNvidia()`
  // sets it for LITERT_NVIDIA_MTP_ASYNC_COPY=1.
  bool async_copy = false;

  // Counts and times the copies, and reports them in one line when the copier
  // is destroyed:
  //   NVIDIA tensor buffer copier: calls=<n> copies=<n> bytes=<n> wall_ms=<x>
  //   host_fallbacks=<n> async=<0|1>
  // for the batches that passed the copier's checks, their entries and bytes,
  // the time spent in `Copy()`, the batches copied with host locks, and
  // whether the copies are queued. With
  // `NvidiaDeviceCopyFunctions::get_stats`, the line goes on with what the
  // dispatch library counted:
  //   queued_calls=<n> joins=<n> joins_that_waited=<n> blocking_fallbacks=<n>
  // and with `NvidiaDeviceCopyFunctions::get_defer_stats` with
  //   deferred_runs=<n> defer_joins=<n>
  // for `NvidiaDeferStats::deferred_runs` and `NvidiaDeferStats::joins`.
  // `CreateTensorBufferCopierForNvidia()` sets it for
  // LITERT_NVIDIA_MTP_STATS=1. Without it, the copier reads no clock and calls
  // neither `get_stats` nor `get_defer_stats`.
  bool stats = false;

  // Where the line of `stats` goes; logged at INFO when null.
  void (*report_stats)(absl::string_view line) = nullptr;

  // Has the deferred runs of `TensorBufferCopier::BeginDeferred()`, with
  // `NvidiaDeviceCopyFunctions::defer_begin` and `defer_end`, if both are
  // there: the scope of the copier is the scope of the dispatch library, on
  // the thread that opens it. `CreateTensorBufferCopierForNvidia()` sets it
  // for LITERT_NVIDIA_MTP_DEFERRED_RUNS=1. Without it, the copier calls
  // neither function.
  bool deferred_runs = false;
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
// exports the function for that. With LITERT_NVIDIA_MTP_STATS=1 (the same),
// it logs the line of `NvidiaTensorBufferCopierOptions::stats`. With
// LITERT_NVIDIA_MTP_DEFERRED_RUNS=1 (the same), it has the deferred runs of
// `TensorBufferCopier::BeginDeferred()`, if the dispatch library exports the
// functions for them.
std::unique_ptr<TensorBufferCopier> CreateTensorBufferCopierForNvidia(
    absl::string_view dispatch_library_dir);

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_NVIDIA_TENSOR_BUFFER_COPIER_H_
