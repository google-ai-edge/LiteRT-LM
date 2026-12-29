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

#include "omni/base/nvidia_cuda_copy.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#if defined(__linux__) && !defined(__ANDROID__) && \
    (defined(__x86_64__) || defined(__aarch64__))
#include <dlfcn.h>
#endif

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/vendors/nvidia/cache_layout.h"  // from @litert

namespace litert::omni {
namespace {

bool ByteRangesOverlap(uint64_t a_start, size_t a_bytes, uint64_t b_start,
                       size_t b_bytes) {
  if (a_bytes == 0 || b_bytes == 0) {
    return false;
  }
  const uint64_t a_len = static_cast<uint64_t>(a_bytes);
  const uint64_t b_len = static_cast<uint64_t>(b_bytes);
  if (a_start > std::numeric_limits<uint64_t>::max() - a_len ||
      b_start > std::numeric_limits<uint64_t>::max() - b_len) {
    return true;
  }
  return a_start < b_start + b_len && b_start < a_start + a_len;
}

#if defined(__linux__) && !defined(__ANDROID__) && \
    (defined(__x86_64__) || defined(__aarch64__))

constexpr int kCudaSuccess = 0;
constexpr int kCuPointerAttributeContext = 1;
constexpr uint32_t kCuMemoryTypeDevice = 2;

// Exact ABI match for `CUDA_MEMCPY2D_v2` from CUDA Driver API (`cuda.h`) on
// 64-bit Linux (LP64). Verified with `static_assert`s below.
struct CudaMemcpy2D {
  size_t src_x_in_bytes = 0;
  size_t src_y = 0;
  uint32_t src_memory_type = 0;
  const void* src_host = nullptr;
  uint64_t src_device = 0;
  void* src_array = nullptr;
  size_t src_pitch = 0;

  size_t dst_x_in_bytes = 0;
  size_t dst_y = 0;
  uint32_t dst_memory_type = 0;
  void* dst_host = nullptr;
  uint64_t dst_device = 0;
  void* dst_array = nullptr;
  size_t dst_pitch = 0;

  size_t width_in_bytes = 0;
  size_t height = 0;
};

static_assert(sizeof(CudaMemcpy2D) == 128);
static_assert(offsetof(CudaMemcpy2D, src_memory_type) == 16);
static_assert(offsetof(CudaMemcpy2D, src_host) == 24);
static_assert(offsetof(CudaMemcpy2D, src_device) == 32);
static_assert(offsetof(CudaMemcpy2D, src_pitch) == 48);
static_assert(offsetof(CudaMemcpy2D, dst_x_in_bytes) == 56);
static_assert(offsetof(CudaMemcpy2D, dst_memory_type) == 72);
static_assert(offsetof(CudaMemcpy2D, dst_host) == 80);
static_assert(offsetof(CudaMemcpy2D, dst_device) == 88);
static_assert(offsetof(CudaMemcpy2D, dst_pitch) == 104);
static_assert(offsetof(CudaMemcpy2D, width_in_bytes) == 112);
static_assert(offsetof(CudaMemcpy2D, height) == 120);

struct CudaDriverApi {
  using CuPointerGetAttributeFn = int (*)(void*, int, uint64_t);
  using CuCtxGetCurrentFn = int (*)(void**);
  using CuCtxPushCurrentFn = int (*)(void*);
  using CuCtxPopCurrentFn = int (*)(void**);
  using CuMemcpyHtoDFn = int (*)(uint64_t, const void*, size_t);
  using CuMemcpyDtoDFn = int (*)(uint64_t, uint64_t, size_t);
  using CuMemcpy2DFn = int (*)(const CudaMemcpy2D*);
  using CuStreamSynchronizeFn = int (*)(void*);

  void* lib_handle = nullptr;
  CuPointerGetAttributeFn pointer_get_attribute = nullptr;
  CuCtxGetCurrentFn ctx_get_current = nullptr;
  CuCtxPushCurrentFn ctx_push_current = nullptr;
  CuCtxPopCurrentFn ctx_pop_current = nullptr;
  CuMemcpyHtoDFn memcpy_htod = nullptr;
  CuMemcpyDtoDFn memcpy_dtod = nullptr;
  CuMemcpy2DFn memcpy_2d = nullptr;
  CuStreamSynchronizeFn stream_synchronize = nullptr;

  bool Complete() const {
    return pointer_get_attribute != nullptr && ctx_get_current != nullptr &&
           ctx_push_current != nullptr && ctx_pop_current != nullptr &&
           memcpy_htod != nullptr && memcpy_dtod != nullptr &&
           memcpy_2d != nullptr && stream_synchronize != nullptr;
  }
};

// Ensures a valid CUDA context is bound on the current thread before invoking
// Driver API copy/sync functions, restoring the thread's context stack on exit
// when a push was needed (e.g., on an `AsyncStageScheduler` worker thread).
class ScopedCudaContext {
 public:
  ScopedCudaContext(const CudaDriverApi& api, uint64_t device_ptr) : api_(api) {
    void* current_ctx = nullptr;
    if (api_.ctx_get_current(&current_ctx) != kCudaSuccess) {
      return;
    }
    if (current_ctx != nullptr) {
      valid_ = true;
      return;
    }
    void* ptr_ctx = nullptr;
    if (device_ptr == 0 ||
        api_.pointer_get_attribute(&ptr_ctx, kCuPointerAttributeContext,
                                   device_ptr) != kCudaSuccess ||
        ptr_ctx == nullptr) {
      return;
    }
    if (api_.ctx_push_current(ptr_ctx) != kCudaSuccess) {
      return;
    }
    pushed_ = true;
    valid_ = true;
  }

  ~ScopedCudaContext() {
    if (pushed_) {
      void* popped = nullptr;
      (void)api_.ctx_pop_current(&popped);
    }
  }

  ScopedCudaContext(const ScopedCudaContext&) = delete;
  ScopedCudaContext& operator=(const ScopedCudaContext&) = delete;

  bool ok() const { return valid_; }

 private:
  const CudaDriverApi& api_;
  bool pushed_ = false;
  bool valid_ = false;
};

class DynamicCudaDriverCopyOps final : public NvidiaDeviceCopyOps {
 public:
  bool Available() const override { return ResolveApi() != nullptr; }

  bool CopyHostToDevice(uint64_t dst_device, const void* src_host,
                        size_t bytes) const override {
    const CudaDriverApi* api = ResolveApi();
    if (api == nullptr || dst_device == 0 || src_host == nullptr ||
        bytes == 0) {
      return false;
    }
    ScopedCudaContext ctx(*api, dst_device);
    if (!ctx.ok()) {
      return false;
    }
    return api->memcpy_htod(dst_device, src_host, bytes) == kCudaSuccess;
  }

  bool CopyDeviceToDevice(uint64_t dst_device, uint64_t src_device,
                          size_t bytes) const override {
    const CudaDriverApi* api = ResolveApi();
    if (api == nullptr || dst_device == 0 || src_device == 0 || bytes == 0) {
      return false;
    }
    ScopedCudaContext ctx(*api, dst_device);
    if (!ctx.ok()) {
      return false;
    }
    return api->memcpy_dtod(dst_device, src_device, bytes) == kCudaSuccess;
  }

  bool Copy2DDeviceToDevice(uint64_t dst_device, size_t dst_pitch,
                            size_t dst_x_bytes, uint64_t src_device,
                            size_t src_pitch, size_t width_bytes,
                            size_t height) const override {
    const CudaDriverApi* api = ResolveApi();
    if (api == nullptr || dst_device == 0 || src_device == 0 ||
        width_bytes == 0 || height == 0 || src_pitch < width_bytes ||
        dst_pitch < width_bytes || dst_x_bytes > dst_pitch - width_bytes) {
      return false;
    }
    ScopedCudaContext ctx(*api, dst_device);
    if (!ctx.ok()) {
      return false;
    }
    CudaMemcpy2D desc;
    desc.src_x_in_bytes = 0;
    desc.src_y = 0;
    desc.src_memory_type = kCuMemoryTypeDevice;
    desc.src_device = src_device;
    desc.src_pitch = src_pitch;
    desc.dst_x_in_bytes = dst_x_bytes;
    desc.dst_y = 0;
    desc.dst_memory_type = kCuMemoryTypeDevice;
    desc.dst_device = dst_device;
    desc.dst_pitch = dst_pitch;
    desc.width_in_bytes = width_bytes;
    desc.height = height;
    return api->memcpy_2d(&desc) == kCudaSuccess;
  }

  bool Synchronize(uint64_t context_hint_device_ptr) const override {
    const CudaDriverApi* api = ResolveApi();
    if (api == nullptr) {
      return false;
    }
    ScopedCudaContext ctx(*api, context_hint_device_ptr);
    if (!ctx.ok()) {
      return false;
    }
    return api->stream_synchronize(nullptr) == kCudaSuccess;
  }

 private:
  const CudaDriverApi* ResolveApi() const {
    if (ready_.load(std::memory_order_acquire)) {
      return &api_;
    }
    absl::MutexLock lock(mu_);
    if (ready_.load(std::memory_order_relaxed)) {
      return &api_;
    }
    if (permanently_unavailable_) {
      return nullptr;
    }
    // Only attach to an already-loaded NVIDIA driver library (loaded by
    // LiteRT's NVIDIA dispatch library upon CUDA buffer allocation) so
    // non-NVIDIA processes never pay driver initialization overhead.
    void* handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (handle == nullptr) {
      handle = dlopen("libcuda.so", RTLD_LAZY | RTLD_NOLOAD);
    }
    if (handle == nullptr) {
      return nullptr;
    }
    CudaDriverApi loaded;
    loaded.lib_handle = handle;
    loaded.pointer_get_attribute =
        reinterpret_cast<CudaDriverApi::CuPointerGetAttributeFn>(
            dlsym(handle, "cuPointerGetAttribute"));
    loaded.ctx_get_current = reinterpret_cast<CudaDriverApi::CuCtxGetCurrentFn>(
        dlsym(handle, "cuCtxGetCurrent"));
    loaded.ctx_push_current =
        reinterpret_cast<CudaDriverApi::CuCtxPushCurrentFn>(
            dlsym(handle, "cuCtxPushCurrent_v2"));
    loaded.ctx_pop_current = reinterpret_cast<CudaDriverApi::CuCtxPopCurrentFn>(
        dlsym(handle, "cuCtxPopCurrent_v2"));
    loaded.memcpy_htod = reinterpret_cast<CudaDriverApi::CuMemcpyHtoDFn>(
        dlsym(handle, "cuMemcpyHtoD_v2"));
    loaded.memcpy_dtod = reinterpret_cast<CudaDriverApi::CuMemcpyDtoDFn>(
        dlsym(handle, "cuMemcpyDtoD_v2"));
    loaded.memcpy_2d = reinterpret_cast<CudaDriverApi::CuMemcpy2DFn>(
        dlsym(handle, "cuMemcpy2D_v2"));
    loaded.stream_synchronize =
        reinterpret_cast<CudaDriverApi::CuStreamSynchronizeFn>(
            dlsym(handle, "cuStreamSynchronize"));
    if (!loaded.Complete()) {
      dlclose(handle);
      permanently_unavailable_ = true;
      return nullptr;
    }
    api_ = loaded;
    ready_.store(true, std::memory_order_release);
    return &api_;
  }

  mutable absl::Mutex mu_;
  mutable std::atomic<bool> ready_{false};
  mutable bool permanently_unavailable_ = false;
  mutable CudaDriverApi api_;
};

#else

class DynamicCudaDriverCopyOps final : public NvidiaDeviceCopyOps {
 public:
  bool Available() const override { return false; }
  bool CopyHostToDevice(uint64_t, const void*, size_t) const override {
    return false;
  }
  bool CopyDeviceToDevice(uint64_t, uint64_t, size_t) const override {
    return false;
  }
  bool Copy2DDeviceToDevice(uint64_t, size_t, size_t, uint64_t, size_t, size_t,
                            size_t) const override {
    return false;
  }
  bool Synchronize(uint64_t) const override { return false; }
};

#endif

}  // namespace

const NvidiaDeviceCopyOps& GetDefaultNvidiaDeviceCopyOps() {
  static const auto* kDefaultOps = new DynamicCudaDriverCopyOps();
  return *kDefaultOps;
}

absl::StatusOr<std::shared_ptr<DeviceBufferHandover>>
DeviceBufferHandover::Create(const TensorBuffer& buffer) {
  LITERT_ASSIGN_OR_RETURN(TensorBuffer dup, buffer.Duplicate());
  return std::shared_ptr<DeviceBufferHandover>(
      new DeviceBufferHandover(std::move(dup)));
}

DeviceBufferHandover::Lease DeviceBufferHandover::TryAcquireLease() {
  {
    absl::MutexLock lock(mu_);
    if (in_flight_ > 0 || host_write_dirty_) {
      return nullptr;
    }
    in_flight_ = 1;
  }
  std::shared_ptr<DeviceBufferHandover> self = shared_from_this();
  return Lease(this, [self = std::move(self)](void*) {
    absl::MutexLock lock(self->mu_);
    --self->in_flight_;
  });
}

DeviceBufferHandover::FlightToken DeviceBufferHandover::TrackHostPrompt() {
  {
    absl::MutexLock lock(mu_);
    ++in_flight_;
  }
  std::shared_ptr<DeviceBufferHandover> self = shared_from_this();
  return FlightToken(this, [self = std::move(self)](void*) {
    absl::MutexLock lock(self->mu_);
    --self->in_flight_;
  });
}

void DeviceBufferHandover::MarkHostWriteDirty(bool dirty) {
  absl::MutexLock lock(mu_);
  host_write_dirty_ = dirty;
}

uint64_t TryGetDeviceBufferAddress(const TensorBuffer& buffer, size_t min_bytes,
                                   LiteRtTensorBufferType target_type) {
  auto type = buffer.BufferType();
  if (!type.HasValue() ||
      static_cast<LiteRtTensorBufferType>(*type) != target_type) {
    return 0;
  }
  auto tensor_type = buffer.TensorType();
  if (!tensor_type.HasValue() || tensor_type->Layout().HasStrides()) {
    return 0;
  }
  auto offset = buffer.Offset();
  auto size = buffer.Size();
  auto packed_size = buffer.PackedSize();
  if (!offset.HasValue() || *offset != 0 || !size.HasValue() ||
      !packed_size.HasValue() || *packed_size < min_bytes ||
      *size < *packed_size) {
    return 0;
  }
  if (target_type == ::litert::nvidia::kNvidiaCudaTensorBufferType) {
    auto handle = buffer.GetCustomHandle();
    if (!handle.HasValue() || *handle == nullptr) {
      return 0;
    }
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(*handle));
  }
  if (target_type == kLiteRtTensorBufferTypeHostMemory) {
    auto dup = buffer.Duplicate();
    if (!dup.HasValue()) {
      return 0;
    }
    auto locked = dup->Lock(TensorBuffer::LockMode::kReadWrite);
    if (!locked.HasValue() || *locked == nullptr) {
      return 0;
    }
    void* ptr = *locked;
    (void)dup->Unlock();
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
  }
  return 0;
}

bool CopyDeviceTensorToDeviceTensor(const TensorBuffer& src,
                                    const TensorBuffer& dst, size_t bytes,
                                    const NvidiaDeviceCopyOps& ops,
                                    LiteRtTensorBufferType target_type) {
  if (!ops.Available() || bytes == 0) {
    return false;
  }
  const uint64_t src_addr = TryGetDeviceBufferAddress(src, bytes, target_type);
  const uint64_t dst_addr = TryGetDeviceBufferAddress(dst, bytes, target_type);
  if (src_addr == 0 || dst_addr == 0) {
    return false;
  }
  if (src_addr == dst_addr) {
    return true;
  }
  if (ByteRangesOverlap(src_addr, bytes, dst_addr, bytes)) {
    return false;
  }
  if (!ops.CopyDeviceToDevice(dst_addr, src_addr, bytes)) {
    return false;
  }
  return ops.Synchronize(dst_addr);
}

bool InterleaveDeviceTapsToDeviceTensor(
    absl::Span<const TensorBuffer* const> src_taps, const TensorBuffer& dst,
    size_t seq_len, size_t hidden_row_bytes, const NvidiaDeviceCopyOps& ops,
    LiteRtTensorBufferType target_type) {
  if (!ops.Available() || src_taps.empty() || seq_len == 0 ||
      hidden_row_bytes == 0) {
    return false;
  }
  const size_t num_taps = src_taps.size();
  if (hidden_row_bytes > std::numeric_limits<size_t>::max() / num_taps) {
    return false;
  }
  const size_t dst_pitch = num_taps * hidden_row_bytes;
  if (dst_pitch > std::numeric_limits<size_t>::max() / seq_len) {
    return false;
  }
  const size_t tap_bytes = seq_len * hidden_row_bytes;
  const size_t dst_bytes = seq_len * dst_pitch;

  const uint64_t dst_addr =
      TryGetDeviceBufferAddress(dst, dst_bytes, target_type);
  if (dst_addr == 0) {
    return false;
  }
  std::vector<uint64_t> src_addrs;
  src_addrs.reserve(num_taps);
  for (const TensorBuffer* tap : src_taps) {
    if (tap == nullptr) {
      return false;
    }
    const uint64_t addr =
        TryGetDeviceBufferAddress(*tap, tap_bytes, target_type);
    if (addr == 0 || ByteRangesOverlap(addr, tap_bytes, dst_addr, dst_bytes)) {
      return false;
    }
    src_addrs.push_back(addr);
  }
  for (size_t s = 0; s < num_taps; ++s) {
    if (!ops.Copy2DDeviceToDevice(dst_addr, dst_pitch, s * hidden_row_bytes,
                                  src_addrs[s], hidden_row_bytes,
                                  hidden_row_bytes, seq_len)) {
      if (s > 0) {
        (void)ops.Synchronize(dst_addr);
      }
      return false;
    }
  }
  return ops.Synchronize(dst_addr);
}

bool BroadcastHostPlaneToDeviceTensor(const TensorBuffer& dst,
                                      const void* plane0_host,
                                      size_t plane_bytes, size_t num_planes,
                                      const NvidiaDeviceCopyOps& ops,
                                      LiteRtTensorBufferType target_type) {
  if (!ops.Available() || plane0_host == nullptr || plane_bytes == 0 ||
      num_planes == 0 ||
      plane_bytes > std::numeric_limits<size_t>::max() / num_planes) {
    return false;
  }
  const size_t total_bytes = plane_bytes * num_planes;
  const uint64_t dst_addr =
      TryGetDeviceBufferAddress(dst, total_bytes, target_type);
  if (dst_addr == 0) {
    return false;
  }
  if (!ops.CopyHostToDevice(dst_addr, plane0_host, plane_bytes)) {
    return false;
  }
  size_t filled_planes = 1;
  while (filled_planes < num_planes) {
    const size_t copy_planes =
        std::min(filled_planes, num_planes - filled_planes);
    const uint64_t dst_slice =
        dst_addr + static_cast<uint64_t>(filled_planes * plane_bytes);
    if (!ops.CopyDeviceToDevice(dst_slice, dst_addr,
                                copy_planes * plane_bytes)) {
      (void)ops.Synchronize(dst_addr);
      return false;
    }
    filled_planes += copy_planes;
  }
  return ops.Synchronize(dst_addr);
}

}  // namespace litert::omni
