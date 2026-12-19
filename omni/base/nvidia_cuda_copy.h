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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_NVIDIA_CUDA_COPY_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_NVIDIA_CUDA_COPY_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert

namespace litert::omni {

// Abstraction over CUDA Driver API device-memory copy primitives used to keep
// large T2I intermediate tensors (attention masks and multi-shard text
// embeddings) device-resident without host staging or PCIe round-trips.
//
// The default production implementation dynamically attaches to an already-
// loaded NVIDIA CUDA driver (`libcuda.so.1` on 64-bit Linux) and reports
// `Available() == false` cleanly on non-NVIDIA or CPU-only hosts. Unit tests
// may supply a host-memory fake to exercise every copy, broadcast, interleave,
// and fallback path on CPU.
class NvidiaDeviceCopyOps {
 public:
  virtual ~NvidiaDeviceCopyOps() = default;

  // Returns true if device copy operations are available in this process.
  virtual bool Available() const = 0;

  // Copies `bytes` from `src_host` to device address `dst_device`.
  virtual bool CopyHostToDevice(uint64_t dst_device, const void* src_host,
                                size_t bytes) const = 0;

  // Copies `bytes` from `src_device` to `dst_device` (non-overlapping ranges).
  virtual bool CopyDeviceToDevice(uint64_t dst_device, uint64_t src_device,
                                  size_t bytes) const = 0;

  // Copies `height` rows of `width_bytes` each from `(src_device, src_pitch)`
  // to `(dst_device + dst_x_bytes, dst_pitch)` on device.
  virtual bool Copy2DDeviceToDevice(uint64_t dst_device, size_t dst_pitch,
                                    size_t dst_x_bytes, uint64_t src_device,
                                    size_t src_pitch, size_t width_bytes,
                                    size_t height) const = 0;

  // Synchronizes the copy stream so subsequent invocations on non-blocking
  // dispatch streams observe all completed copies.
  virtual bool Synchronize(uint64_t context_hint_device_ptr) const = 0;
};

// Returns the process-wide default CUDA Driver API copy operations singleton.
const NvidiaDeviceCopyOps& GetDefaultNvidiaDeviceCopyOps();

// Coordinates race-free device-resident tensor handover between an upstream
// producer stage and a downstream consumer stage sharing a fixed device
// `TensorBuffer`.
//
// The producer calls `TryAcquireLease()` before writing directly into
// `buffer()`. If any prior request (device-leased OR host-fallback) is still
// queued or executing in the consumer, or if a failed host write left deferred
// host-cache state dirty, `TryAcquireLease()` returns nullptr so the producer
// falls back cleanly to a host-side copy and calls `TrackHostPrompt()` to
// attach a `FlightToken` to the output. Both `Lease` and `FlightToken`
// automatically decrement the in-flight count on destruction (completion, error,
// or session reset).
class DeviceBufferHandover
    : public std::enable_shared_from_this<DeviceBufferHandover> {
 public:
  using Lease = std::shared_ptr<void>;
  using FlightToken = std::shared_ptr<void>;

  static absl::StatusOr<std::shared_ptr<DeviceBufferHandover>> Create(
      const TensorBuffer& buffer);

  const TensorBuffer& buffer() const { return buffer_; }

  // Acquires exclusive ownership of `buffer()` for a device-resident handover
  // iff zero prompts (device-leased or host-fallback) are currently in flight
  // and `IsHostWriteDirty()` is false. Returns nullptr otherwise.
  Lease TryAcquireLease();

  // Registers a queued/active host-fallback prompt that will write to and read
  // from the shared denoiser input buffer on the host path, blocking subsequent
  // `TryAcquireLease()` calls until the returned `FlightToken` is destroyed.
  FlightToken TrackHostPrompt();

  // Records whether an unconsumed host `Write()` left deferred host-cache state
  // dirty on the shared buffer (forcing subsequent prompts onto the host path
  // until a subsequent step-0 `Run()` consumes the host write and clears it).
  void MarkHostWriteDirty(bool dirty);

  bool IsInUse() const {
    absl::MutexLock lock(mu_);
    return in_flight_ > 0;
  }

  bool IsHostWriteDirty() const {
    absl::MutexLock lock(mu_);
    return host_write_dirty_;
  }

 private:
  explicit DeviceBufferHandover(TensorBuffer buffer)
      : buffer_(std::move(buffer)) {}

  TensorBuffer buffer_;
  mutable absl::Mutex mu_;
  size_t in_flight_ ABSL_GUARDED_BY(mu_) = 0;
  bool host_write_dirty_ ABSL_GUARDED_BY(mu_) = false;
};

// Extracts the base address of `buffer` if it matches `target_type`, has zero
// offset, has at least `min_bytes` capacity, and exposes a valid backing
// address (`GetCustomHandle()` for CUDA buffers, or host pointer for
// `kLiteRtTensorBufferTypeHostMemory` in tests). Returns `0` otherwise.
uint64_t TryGetDeviceBufferAddress(const TensorBuffer& buffer, size_t min_bytes,
                                   LiteRtTensorBufferType target_type);

// Copies `bytes` from `src` to `dst` entirely on device and synchronizes.
// Returns true on success (including no-op when `src` and `dst` resolve to the
// same address); returns false without mutating host caches on mismatch or
// failure so callers can fall back to host copies.
bool CopyDeviceTensorToDeviceTensor(const TensorBuffer& src,
                                    const TensorBuffer& dst, size_t bytes,
                                    const NvidiaDeviceCopyOps& ops,
                                    LiteRtTensorBufferType target_type);

// Interleaves `src_taps.size()` contiguous `[seq_len, hidden_row_bytes]` device
// tensors into a single `[seq_len, src_taps.size() * hidden_row_bytes]` device
// tensor `dst` via 2D device-to-device copies and synchronizes.
bool InterleaveDeviceTapsToDeviceTensor(
    absl::Span<const TensorBuffer* const> src_taps, const TensorBuffer& dst,
    size_t seq_len, size_t hidden_row_bytes, const NvidiaDeviceCopyOps& ops,
    LiteRtTensorBufferType target_type);

// Uploads a single host plane (`plane_bytes`) into plane 0 of `dst` and
// broadcasts it across `num_planes` contiguous planes on device using
// `ceil(log2(num_planes))` doubling device-to-device copies, then synchronizes.
bool BroadcastHostPlaneToDeviceTensor(const TensorBuffer& dst,
                                      const void* plane0_host,
                                      size_t plane_bytes, size_t num_planes,
                                      const NvidiaDeviceCopyOps& ops,
                                      LiteRtTensorBufferType target_type);

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_NVIDIA_CUDA_COPY_H_
