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

#include "runtime/executor/nvidia/nvidia_slot_step_runner.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/cc/internal/litert_shared_library.h"  // from @litert
#include "runtime/executor/nvidia/slot_step_runner.h"
#include "runtime/util/file_util.h"
#include "runtime/util/nvidia_dispatch_library.h"

namespace litert::lm::nvidia {
namespace {

absl::Status MapLiteRtStatus(LiteRtStatus status, absl::string_view context) {
  switch (status) {
    case kLiteRtStatusOk:
      return absl::OkStatus();
    case kLiteRtStatusErrorInvalidArgument:
      return absl::InvalidArgumentError(
          absl::StrCat("LITERT_NVIDIA_EXECUTOR_SLOTS: ", context,
                       " (invalid argument, status ", static_cast<int>(status),
                       ")."));
    case kLiteRtStatusErrorNotFound:
      return absl::NotFoundError(
          absl::StrCat("LITERT_NVIDIA_EXECUTOR_SLOTS: ", context,
                       " (not found, status ", static_cast<int>(status), ")."));
    case kLiteRtStatusErrorUnsupported:
      return absl::UnimplementedError(
          absl::StrCat("LITERT_NVIDIA_EXECUTOR_SLOTS: ", context,
                       " (unsupported, status ", static_cast<int>(status),
                       ")."));
    case kLiteRtStatusErrorFailedPrecondition:
      return absl::FailedPreconditionError(
          absl::StrCat("LITERT_NVIDIA_EXECUTOR_SLOTS: ", context,
                       " (failed precondition, status ",
                       static_cast<int>(status), ")."));
    case kLiteRtStatusCancelled:
      return absl::CancelledError(
          absl::StrCat("LITERT_NVIDIA_EXECUTOR_SLOTS: ", context,
                       " (cancelled, status ", static_cast<int>(status), ")."));
    case kLiteRtStatusErrorMemoryAllocationFailure:
      return absl::ResourceExhaustedError(
          absl::StrCat("LITERT_NVIDIA_EXECUTOR_SLOTS: ", context,
                       " (memory allocation failure, status ",
                       static_cast<int>(status), ")."));
    default:
      return absl::InternalError(
          absl::StrCat("LITERT_NVIDIA_EXECUTOR_SLOTS: ", context,
                       " (dispatch status ", static_cast<int>(status), ")."));
  }
}

// Finds the NVIDIA dispatch library already loaded by LiteRT, never loading a
// second instance.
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
  return std::nullopt;
}

template <typename Fn>
absl::Status LookupRequiredSymbol(SharedLibrary& library, const char* symbol,
                                  Fn& out) {
  auto found = library.LookupSymbol<Fn>(symbol);
  if (!found.HasValue() || *found == nullptr) {
    return absl::FailedPreconditionError(
        absl::StrCat("LITERT_NVIDIA_EXECUTOR_SLOTS: the loaded NVIDIA dispatch "
                     "library does not export required symbol ",
                     symbol, "."));
  }
  out = *found;
  return absl::OkStatus();
}

class NvidiaSlotStepRunner : public SlotStepRunner {
 public:
  NvidiaSlotStepRunner(std::optional<SharedLibrary> library,
                       const NvidiaDecodeSlotsApi& api,
                       LiteRtDispatchNvidiaDecodeSlots handle)
      : library_(std::move(library)), api_(api), handle_(handle) {}

  ~NvidiaSlotStepRunner() override {
    if (handle_ != nullptr && api_.destroy != nullptr) {
      api_.destroy(handle_);
      handle_ = nullptr;
    }
  }

  absl::Status BindSlot(
      int slot, absl::AnyInvocable<absl::Status()> run_decode) override {
    if (slot < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "LITERT_NVIDIA_EXECUTOR_SLOTS: invalid slot id ", slot, "."));
    }
    if (run_decode == nullptr) {
      return absl::InvalidArgumentError(
          "LITERT_NVIDIA_EXECUTOR_SLOTS: run_decode must not be null.");
    }
    const LiteRtStatus arm_status = api_.bind_next(handle_, slot);
    if (arm_status != kLiteRtStatusOk) {
      return MapLiteRtStatus(
          arm_status,
          absl::StrCat("failed to arm dispatch bind for slot ", slot));
    }

    const absl::Status run_status = run_decode();

    // Always disarm via Bound(), even if run_decode failed.
    const LiteRtStatus bound_status = api_.bound(handle_, slot);
    if (bound_status != kLiteRtStatusOk) {
      return MapLiteRtStatus(
          bound_status,
          absl::StrCat("dispatch refused to bind slot ", slot,
                       " (check direct CUDA buffers, in-place cache, and "
                       "absence of in-place recurrent state)"));
    }
    return run_status;
  }

  absl::Status Prepare(int max_active) override {
    if (max_active < 1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "LITERT_NVIDIA_EXECUTOR_SLOTS: invalid max_active ", max_active,
          "."));
    }
    const LiteRtStatus status = api_.prepare(handle_, max_active);
    if (status == kLiteRtStatusOk) {
      return absl::OkStatus();
    }
    if (status == kLiteRtStatusErrorNotFound) {
      return absl::NotFoundError(absl::StrCat(
          "LITERT_NVIDIA_EXECUTOR_SLOTS: missing batched decode engine "
          "artifact (.slots<n>) for up to ",
          max_active,
          " slots; compile with LITERT_NVIDIA_DISPATCH_SLOTS >= ", max_active,
          "."));
    }
    return MapLiteRtStatus(
        status, absl::StrCat("failed to prepare batched decode engines up to ",
                             max_active, " slots"));
  }

  absl::Status Step(absl::Span<const int> slots) override {
    if (slots.empty()) {
      return absl::InvalidArgumentError(
          "LITERT_NVIDIA_EXECUTOR_SLOTS: Step requires at least one slot.");
    }
    std::vector<int32_t> slot_ids;
    slot_ids.reserve(slots.size());
    int prev = -1;
    for (int slot : slots) {
      if (slot <= prev) {
        return absl::InvalidArgumentError(
            "LITERT_NVIDIA_EXECUTOR_SLOTS: Step slot ids must be non-negative "
            "and strictly ascending.");
      }
      prev = slot;
      slot_ids.push_back(static_cast<int32_t>(slot));
    }
    const LiteRtStatus status = api_.step(
        handle_, slot_ids.data(), static_cast<int32_t>(slot_ids.size()));
    return MapLiteRtStatus(status, "batched decode step failed");
  }

 private:
  // Declared first so the shared library stays loaded until `api_.destroy`
  // completes in the destructor.
  std::optional<SharedLibrary> library_;
  NvidiaDecodeSlotsApi api_;
  LiteRtDispatchNvidiaDecodeSlots handle_ = nullptr;
};

absl::StatusOr<std::unique_ptr<SlotStepRunner>> CreateRunnerInternal(
    std::optional<SharedLibrary> library, const NvidiaDecodeSlotsApi& api) {
  if (api.create == nullptr || api.destroy == nullptr ||
      api.bind_next == nullptr || api.bound == nullptr ||
      api.prepare == nullptr || api.step == nullptr) {
    return absl::InvalidArgumentError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: incomplete NVIDIA decode slots API.");
  }
  LiteRtDispatchNvidiaDecodeSlots handle = nullptr;
  const LiteRtStatus status = api.create(&handle);
  if (status != kLiteRtStatusOk) {
    return MapLiteRtStatus(status, "failed to create dispatch decode slots");
  }
  if (handle == nullptr) {
    return absl::InternalError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: dispatch decode slots create returned "
        "a null handle.");
  }
  return std::make_unique<NvidiaSlotStepRunner>(std::move(library), api,
                                                handle);
}

}  // namespace

absl::StatusOr<std::unique_ptr<SlotStepRunner>>
CreateNvidiaSlotStepRunnerWithApi(const NvidiaDecodeSlotsApi& api) {
  return CreateRunnerInternal(std::nullopt, api);
}

absl::StatusOr<std::unique_ptr<SlotStepRunner>> CreateNvidiaSlotStepRunner(
    absl::string_view dispatch_library_dir) {
  std::optional<SharedLibrary> library =
      LoadedNvidiaDispatchLibrary(dispatch_library_dir);
  if (!library.has_value()) {
    return absl::FailedPreconditionError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: continuous batching requires NVIDIA's "
        "dispatch library, which is not loaded.");
  }
  NvidiaDecodeSlotsApi api;
  if (absl::Status s = LookupRequiredSymbol(
          *library, kNvidiaDecodeSlotsCreateSymbol, api.create);
      !s.ok()) {
    return s;
  }
  if (absl::Status s = LookupRequiredSymbol(
          *library, kNvidiaDecodeSlotsDestroySymbol, api.destroy);
      !s.ok()) {
    return s;
  }
  if (absl::Status s = LookupRequiredSymbol(
          *library, kNvidiaDecodeSlotsBindNextSymbol, api.bind_next);
      !s.ok()) {
    return s;
  }
  if (absl::Status s = LookupRequiredSymbol(
          *library, kNvidiaDecodeSlotsBoundSymbol, api.bound);
      !s.ok()) {
    return s;
  }
  if (absl::Status s = LookupRequiredSymbol(
          *library, kNvidiaDecodeSlotsPrepareSymbol, api.prepare);
      !s.ok()) {
    return s;
  }
  if (absl::Status s = LookupRequiredSymbol(
          *library, kNvidiaDecodeSlotsStepSymbol, api.step);
      !s.ok()) {
    return s;
  }
  return CreateRunnerInternal(std::move(library), api);
}

}  // namespace litert::lm::nvidia
