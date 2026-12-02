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

#include <chrono>  // NOLINT(build/c++11): absl/time is no dependency here.
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <ratio>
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

// What a copier with `NvidiaTensorBufferCopierOptions::stats` counts.
struct CopierStats {
  uint64_t calls = 0;
  uint64_t copies = 0;
  uint64_t bytes = 0;
  std::chrono::steady_clock::duration wall{};
  uint64_t host_fallbacks = 0;
};

// Adds the time between its creation and its destruction to `stats->wall`.
// Without `stats` it does nothing, and reads no clock.
class ScopedCopyTimer {
 public:
  explicit ScopedCopyTimer(CopierStats* stats) : stats_(stats) {
    if (stats_ != nullptr) {
      start_ = std::chrono::steady_clock::now();
    }
  }
  ~ScopedCopyTimer() {
    if (stats_ != nullptr) {
      stats_->wall += std::chrono::steady_clock::now() - start_;
    }
  }
  ScopedCopyTimer(const ScopedCopyTimer&) = delete;
  ScopedCopyTimer& operator=(const ScopedCopyTimer&) = delete;

 private:
  CopierStats* const stats_;  // Not owned.
  std::chrono::steady_clock::time_point start_;
};

class NvidiaTensorBufferCopier : public TensorBufferCopier {
 public:
  // `library` is the dispatch library of `functions`, kept loaded for the
  // copier's lifetime, if the copier got the functions from one.
  NvidiaTensorBufferCopier(const NvidiaDeviceCopyFunctions& functions,
                           const NvidiaTensorBufferCopierOptions& options,
                           std::optional<SharedLibrary> library)
      : library_(std::move(library)),
        queues_copies_(options.async_copy && functions.copy_async != nullptr),
        copy_tensor_buffers_(queues_copies_ ? functions.copy_async
                                            : functions.copy),
        get_stats_(functions.get_stats),
        get_defer_stats_(functions.get_defer_stats),
        report_stats_(options.report_stats),
        host_copier_(CreateHostTensorBufferCopier()) {
    if (options.stats) {
      stats_.emplace();
    }
    if (options.deferred_runs && functions.defer_begin != nullptr &&
        functions.defer_end != nullptr) {
      defer_begin_ = functions.defer_begin;
      defer_end_ = functions.defer_end;
    }
  }

  // Reports the line of `NvidiaTensorBufferCopierOptions::stats`.
  ~NvidiaTensorBufferCopier() override {
    if (in_deferred_scope_ && defer_end_() != kLiteRtStatusOk) {
      // Closed all the same: the thread's later runs are not in it.
      ABSL_LOG(WARNING) << "NVIDIA speculative backend: a model run that was "
                           "queued in a deferred scope failed on the device.";
    }
    if (!stats_.has_value()) {
      return;
    }
    std::string line = absl::StrCat(
        "NVIDIA tensor buffer copier: calls=", stats_->calls,
        " copies=", stats_->copies, " bytes=", stats_->bytes, " wall_ms=",
        std::chrono::duration<double, std::milli>(stats_->wall).count(),
        " host_fallbacks=", stats_->host_fallbacks,
        " async=", queues_copies_ ? 1 : 0);
    NvidiaTensorBufferCopyStats device{};
    if (get_stats_ != nullptr && get_stats_(&device) == kLiteRtStatusOk) {
      absl::StrAppend(&line, " queued_calls=", device.queued_calls,
                      " joins=", device.joins,
                      " joins_that_waited=", device.joins_that_waited,
                      " blocking_fallbacks=", device.blocking_fallbacks);
    }
    NvidiaDeferStats deferred{};
    if (get_defer_stats_ != nullptr &&
        get_defer_stats_(&deferred) == kLiteRtStatusOk) {
      absl::StrAppend(&line, " deferred_runs=", deferred.deferred_runs,
                      " defer_joins=", deferred.joins);
    }
    if (report_stats_ != nullptr) {
      report_stats_(line);
    } else {
      ABSL_LOG(INFO) << line;
    }
  }

  absl::Status Copy(absl::Span<const TensorBufferRegionCopy> copies) override {
    if (copies.empty()) {
      return absl::OkStatus();
    }
    const ScopedCopyTimer timer(stats_.has_value() ? &*stats_ : nullptr);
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
    if (stats_.has_value()) {
      ++stats_->calls;
      stats_->copies += copies.size();
      for (const TensorBufferRegionCopy& copy : copies) {
        stats_->bytes += copy.size;
      }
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
        if (stats_.has_value()) {
          ++stats_->host_fallbacks;
        }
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

  bool SupportsDeferredRuns() const override { return defer_begin_ != nullptr; }

  absl::Status BeginDeferred() override {
    if (!SupportsDeferredRuns()) {
      return TensorBufferCopier::BeginDeferred();
    }
    if (in_deferred_scope_) {
      return absl::FailedPreconditionError(
          "This tensor buffer copier has a deferred scope open.");
    }
    if (const LiteRtStatus status = defer_begin_(); status != kLiteRtStatusOk) {
      // The one reason the dispatch library has.
      return absl::FailedPreconditionError(absl::StrCat(
          "NVIDIA's dispatch library opened no deferred scope: the thread "
          "has one open (status ",
          static_cast<int>(status), ")."));
    }
    in_deferred_scope_ = true;
    return absl::OkStatus();
  }

  absl::Status EndDeferred() override {
    if (!in_deferred_scope_) {
      return SupportsDeferredRuns()
                 ? absl::FailedPreconditionError(
                       "This tensor buffer copier has no deferred scope open.")
                 : TensorBufferCopier::EndDeferred();
    }
    // The dispatch library closes its scope whether the runs succeeded or not.
    in_deferred_scope_ = false;
    if (const LiteRtStatus status = defer_end_(); status != kLiteRtStatusOk) {
      return absl::InternalError(absl::StrCat(
          "A run that NVIDIA's dispatch library queued in a deferred scope "
          "failed on the device, or the scope was not this thread's (status ",
          static_cast<int>(status), ")."));
    }
    return absl::OkStatus();
  }

 private:
  // Declared first: the functions below are the library's.
  std::optional<SharedLibrary> library_;
  // Whether `copy_tensor_buffers_` queues the copies.
  const bool queues_copies_;
  // The function that copies: the one that waits for the copies, or the one
  // that queues them.
  NvidiaCopyTensorBuffersFn copy_tensor_buffers_;
  // May be null.
  NvidiaGetTensorBufferCopyStatsFn get_stats_;
  // May be null.
  NvidiaGetDeferStatsFn get_defer_stats_;
  // May be null.
  void (*report_stats_)(absl::string_view line);
  // Both set, for a copier with deferred runs, or both null.
  NvidiaDeferScopeFn defer_begin_ = nullptr;
  NvidiaDeferScopeFn defer_end_ = nullptr;
  // Whether `BeginDeferred()` opened a scope that `EndDeferred()` has not
  // closed.
  bool in_deferred_scope_ = false;
  std::unique_ptr<TensorBufferCopier> host_copier_;
  bool stays_on_device_ = true;
  // Engaged with `NvidiaTensorBufferCopierOptions::stats`.
  std::optional<CopierStats> stats_;
};

// Whether LITERT_NVIDIA_MTP_DEVICE_COPY turns the device copies off.
bool DeviceCopyTurnedOff() {
  const char* value = std::getenv("LITERT_NVIDIA_MTP_DEVICE_COPY");
  return value != nullptr && absl::string_view(value) == "0";
}

// What `ReadMtpOptIn()` has to say of a malformed opt-in.
void LogWarning(absl::string_view message) { ABSL_LOG(WARNING) << message; }

// Whether LITERT_NVIDIA_MTP_ASYNC_COPY asks for device copies that are not
// waited for. Read once per process.
bool AsyncCopyOptedIn() {
  static const bool opted_in =
      ReadMtpOptIn("LITERT_NVIDIA_MTP_ASYNC_COPY", &LogWarning);
  return opted_in;
}

// Whether LITERT_NVIDIA_MTP_DEFERRED_RUNS asks for model runs that return
// before they completed. Read once per process.
bool DeferredRunsOptedIn() {
  static const bool opted_in =
      ReadMtpOptIn("LITERT_NVIDIA_MTP_DEFERRED_RUNS", &LogWarning);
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
  if (DeferredRunsOptedIn()) {
    auto defer_begin =
        library->LookupSymbol<NvidiaDeferScopeFn>(kNvidiaDeferBeginSymbol);
    auto defer_end =
        library->LookupSymbol<NvidiaDeferScopeFn>(kNvidiaDeferEndSymbol);
    if (defer_begin.HasValue() && *defer_begin != nullptr &&
        defer_end.HasValue() && *defer_end != nullptr) {
      functions.defer_begin = *defer_begin;
      functions.defer_end = *defer_end;
      options.deferred_runs = true;
      ABSL_LOG(INFO) << "NVIDIA speculative backend: model runs may return "
                        "before they completed where a drafter asks for it, "
                        "as LITERT_NVIDIA_MTP_DEFERRED_RUNS=1 asks for.";
    } else {
      ABSL_LOG(WARNING) << "NVIDIA speculative backend: the dispatch library "
                           "exports no "
                        << kNvidiaDeferBeginSymbol << " and "
                        << kNvidiaDeferEndSymbol
                        << "; every model run completes before it returns, "
                           "whatever LITERT_NVIDIA_MTP_DEFERRED_RUNS=1 asks "
                           "for.";
    }
  }
  if (MtpStatsOptedIn(&LogWarning)) {
    options.stats = true;
    auto get_stats = library->LookupSymbol<NvidiaGetTensorBufferCopyStatsFn>(
        kNvidiaGetTensorBufferCopyStatsSymbol);
    if (get_stats.HasValue()) {
      functions.get_stats = *get_stats;
    }
    auto get_defer_stats = library->LookupSymbol<NvidiaGetDeferStatsFn>(
        kNvidiaGetDeferStatsSymbol);
    if (get_defer_stats.HasValue()) {
      functions.get_defer_stats = *get_defer_stats;
    }
  }
  ABSL_LOG(INFO) << "NVIDIA speculative backend: copying tensor buffers on "
                    "the device.";
  return std::make_unique<NvidiaTensorBufferCopier>(functions, options,
                                                    std::move(library));
}

}  // namespace litert::lm::nvidia
