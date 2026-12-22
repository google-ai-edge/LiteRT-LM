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

#include "runtime/executor/nvidia/nvidia_tensor_buffer_copier.h"

#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/cc/internal/litert_shared_library.h"  // from @litert
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/util/file_util.h"
#include "runtime/util/nvidia_dispatch_library.h"

namespace litert::lm::nvidia {
namespace {

class NvidiaTensorBufferCopier : public TensorBufferCopier {
 public:
  // `library` is the dispatch library of `functions`, kept loaded for the
  // copier's lifetime, if the copier got the functions from one.
  NvidiaTensorBufferCopier(const NvidiaDeviceCopyFunctions& functions,
                           const NvidiaTensorBufferCopierOptions& options,
                           std::optional<SharedLibrary> library)
      : library_(std::move(library)),
        copy_tensor_buffers_(options.async_copy &&
                                     functions.copy_async != nullptr
                                 ? functions.copy_async
                                 : functions.copy),
        host_copier_(CreateHostTensorBufferCopier()) {}

  absl::Status Copy(absl::Span<const TensorBufferRegionCopy> copies) override {
    if (copies.empty()) {
      return absl::OkStatus();
    }
    // The checks of every copier, so that the device and the host refuse the
    // same batches.
    ABSL_RETURN_IF_ERROR(CheckTensorBufferRegionCopies(copies));
    std::vector<NvidiaTensorBufferCopy> device_copies;
    device_copies.reserve(copies.size());
    for (const TensorBufferRegionCopy& copy : copies) {
      device_copies.push_back(
          NvidiaTensorBufferCopy{.src = copy.src->Get(),
                                 .src_offset = copy.src_offset,
                                 .dst = copy.dst->Get(),
                                 .dst_offset = copy.dst_offset,
                                 .size = copy.size});
    }
    const LiteRtStatus status =
        copy_tensor_buffers_(device_copies.data(), device_copies.size());
    switch (status) {
      case kLiteRtStatusOk:
        return absl::OkStatus();
      case kLiteRtStatusErrorUnsupported:
        // Nothing was written: the whole batch goes through host locks.
        if (stays_on_device_) {
          ABSL_LOG(WARNING)
              << "NVIDIA speculative backend: the device does not copy a "
                 "batch of "
              << copies.size()
              << " tensor buffer regions; copying such batches with host "
                 "locks, which is slow.";
        }
        stays_on_device_ = false;
        return host_copier_->Copy(copies);
      case kLiteRtStatusErrorInvalidArgument:
        // Nothing was written. The checks above should have refused it.
        return absl::InvalidArgumentError(
            "NVIDIA's dispatch library refused a batch of tensor buffer "
            "copies as invalid.");
      default:
        // The destinations are unspecified: a host copy cannot repair them.
        return absl::InternalError(absl::StrCat(
            "NVIDIA's dispatch library failed to copy tensor buffers on the "
            "device (status ",
            static_cast<int>(status), ")."));
    }
  }

  bool stays_on_device() const override { return stays_on_device_; }

 private:
  // Declared first: the function below is the library's.
  std::optional<SharedLibrary> library_;
  // The function that copies: the one that waits for the copies, or the one
  // that queues them.
  NvidiaCopyTensorBuffersFn copy_tensor_buffers_;
  std::unique_ptr<TensorBufferCopier> host_copier_;
  bool stays_on_device_ = true;
};

// Whether LITERT_NVIDIA_MTP_DEVICE_COPY turns the device copies off.
bool DeviceCopyTurnedOff() {
  const char* value = std::getenv("LITERT_NVIDIA_MTP_DEVICE_COPY");
  return value != nullptr && absl::string_view(value) == "0";
}

// Whether LITERT_NVIDIA_MTP_ASYNC_COPY asks for device copies that are not
// waited for. Read once per process.
bool AsyncCopyOptedIn() {
  static const bool opted_in = ReadMtpOptIn(
      "LITERT_NVIDIA_MTP_ASYNC_COPY",
      [](absl::string_view message) { ABSL_LOG(WARNING) << message; });
  return opted_in;
}

// The NVIDIA dispatch library that the runtime has loaded from `directory`,
// if any. The runtime loads it by its path in the dispatch directory; the
// plain file names are tried too, for a loader that knows it by those.
std::optional<SharedLibrary> LoadedNvidiaDispatchLibrary(
    absl::string_view directory) {
#if defined(RTLD_NOLOAD)
  std::vector<std::string> paths;
  if (!directory.empty()) {
    for (absl::string_view file_name : kNvidiaDispatchLibraryFileNames) {
      if (absl::StatusOr<std::string> path = JoinPath(directory, file_name);
          path.ok()) {
        paths.push_back(*std::move(path));
      }
    }
  }
  for (absl::string_view file_name : kNvidiaDispatchLibraryFileNames) {
    paths.emplace_back(file_name);
  }
  for (const std::string& path : paths) {
    auto library = SharedLibrary::Load(path, RtldFlags::Now().NoLoad().Local());
    if (library.HasValue()) {
      return std::move(library.Value());
    }
  }
#endif  // defined(RTLD_NOLOAD)
  // Without a way to ask for a loaded library only, none is taken.
  return std::nullopt;
}

}  // namespace

std::unique_ptr<TensorBufferCopier> CreateNvidiaTensorBufferCopier(
    NvidiaCopyTensorBuffersFn copy_tensor_buffers) {
  return CreateNvidiaTensorBufferCopier(
      NvidiaDeviceCopyFunctions{.copy = copy_tensor_buffers},
      NvidiaTensorBufferCopierOptions());
}

std::unique_ptr<TensorBufferCopier> CreateNvidiaTensorBufferCopier(
    const NvidiaDeviceCopyFunctions& functions,
    const NvidiaTensorBufferCopierOptions& options) {
  return std::make_unique<NvidiaTensorBufferCopier>(functions, options,
                                                    std::nullopt);
}

std::unique_ptr<TensorBufferCopier> CreateTensorBufferCopierForNvidia(
    absl::string_view dispatch_library_dir) {
  if (DeviceCopyTurnedOff()) {
    ABSL_LOG(INFO) << "NVIDIA speculative backend: copying tensor buffers "
                      "with host locks, as LITERT_NVIDIA_MTP_DEVICE_COPY=0 "
                      "asks for.";
    return CreateHostTensorBufferCopier();
  }
  std::optional<SharedLibrary> library =
      LoadedNvidiaDispatchLibrary(dispatch_library_dir);
  if (!library.has_value()) {
    ABSL_LOG(WARNING) << "NVIDIA speculative backend: no NVIDIA dispatch "
                         "library is loaded; copying tensor buffers with "
                         "host locks, which is slow.";
    return CreateHostTensorBufferCopier();
  }
  auto copy_tensor_buffers = library->LookupSymbol<NvidiaCopyTensorBuffersFn>(
      kNvidiaCopyTensorBuffersSymbol);
  if (!copy_tensor_buffers.HasValue() || *copy_tensor_buffers == nullptr) {
    ABSL_LOG(WARNING) << "NVIDIA speculative backend: the dispatch library "
                         "exports no "
                      << kNvidiaCopyTensorBuffersSymbol
                      << "; copying tensor buffers with host locks, which is "
                         "slow.";
    return CreateHostTensorBufferCopier();
  }
  NvidiaDeviceCopyFunctions functions{.copy = *copy_tensor_buffers};
  NvidiaTensorBufferCopierOptions options;
  if (AsyncCopyOptedIn()) {
    auto copy_async = library->LookupSymbol<NvidiaCopyTensorBuffersFn>(
        kNvidiaCopyTensorBuffersAsyncSymbol);
    if (copy_async.HasValue() && *copy_async != nullptr) {
      functions.copy_async = *copy_async;
      options.async_copy = true;
      ABSL_LOG(INFO) << "NVIDIA speculative backend: queuing tensor buffer "
                        "copies on the device without waiting for them, as "
                        "LITERT_NVIDIA_MTP_ASYNC_COPY=1 asks for.";
    } else {
      ABSL_LOG(WARNING) << "NVIDIA speculative backend: the dispatch library "
                           "exports no "
                        << kNvidiaCopyTensorBuffersAsyncSymbol
                        << "; waiting for every tensor buffer copy, whatever "
                           "LITERT_NVIDIA_MTP_ASYNC_COPY=1 asks for.";
    }
  }
  ABSL_LOG(INFO) << "NVIDIA speculative backend: copying tensor buffers on "
                    "the device.";
  return std::make_unique<NvidiaTensorBufferCopier>(functions, options,
                                                    std::move(library));
}

}  // namespace litert::lm::nvidia
