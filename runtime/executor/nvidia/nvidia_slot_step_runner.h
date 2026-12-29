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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_NVIDIA_SLOT_STEP_RUNNER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_NVIDIA_SLOT_STEP_RUNNER_H_

#include <cstdint>
#include <memory>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "runtime/executor/nvidia/slot_step_runner.h"

namespace litert::lm::nvidia {

// Opaque handle matching `LiteRtDispatchNvidiaDecodeSlots` from NVIDIA's
// dispatch library (`decode_slots_c_api.h`), declared here because the
// functions are resolved by symbol name at runtime from the already-loaded
// dispatch library.
struct LiteRtDispatchNvidiaDecodeSlotsT;
using LiteRtDispatchNvidiaDecodeSlots = LiteRtDispatchNvidiaDecodeSlotsT*;

// Function table matching the C ABI of NVIDIA's dispatch decode slots API.
struct NvidiaDecodeSlotsApi {
  using CreateFn = LiteRtStatus (*)(LiteRtDispatchNvidiaDecodeSlots* slots);
  using DestroyFn = void (*)(LiteRtDispatchNvidiaDecodeSlots slots);
  using BindNextFn = LiteRtStatus (*)(LiteRtDispatchNvidiaDecodeSlots slots,
                                      int32_t slot);
  using BoundFn = LiteRtStatus (*)(LiteRtDispatchNvidiaDecodeSlots slots,
                                   int32_t slot);
  using PrepareFn = LiteRtStatus (*)(LiteRtDispatchNvidiaDecodeSlots slots,
                                     int32_t max_active);
  using StepFn = LiteRtStatus (*)(LiteRtDispatchNvidiaDecodeSlots slots,
                                  const int32_t* slot_ids, int32_t count);

  CreateFn create = nullptr;
  DestroyFn destroy = nullptr;
  BindNextFn bind_next = nullptr;
  BoundFn bound = nullptr;
  PrepareFn prepare = nullptr;
  StepFn step = nullptr;
};

// Symbol names exported by NVIDIA's dispatch library.
inline constexpr char kNvidiaDecodeSlotsCreateSymbol[] =
    "LiteRtDispatchNvidiaDecodeSlotsCreate";
inline constexpr char kNvidiaDecodeSlotsDestroySymbol[] =
    "LiteRtDispatchNvidiaDecodeSlotsDestroy";
inline constexpr char kNvidiaDecodeSlotsBindNextSymbol[] =
    "LiteRtDispatchNvidiaDecodeSlotsBindNext";
inline constexpr char kNvidiaDecodeSlotsBoundSymbol[] =
    "LiteRtDispatchNvidiaDecodeSlotsBound";
inline constexpr char kNvidiaDecodeSlotsPrepareSymbol[] =
    "LiteRtDispatchNvidiaDecodeSlotsPrepare";
inline constexpr char kNvidiaDecodeSlotsStepSymbol[] =
    "LiteRtDispatchNvidiaDecodeSlotsStep";

// Creates a `SlotStepRunner` backed by the provided `api` function table. All
// function pointers in `api` must be non-null and remain valid for the
// runner's lifetime. Used by unit tests and `CreateNvidiaSlotStepRunner`.
absl::StatusOr<std::unique_ptr<SlotStepRunner>>
CreateNvidiaSlotStepRunnerWithApi(const NvidiaDecodeSlotsApi& api);

// Creates a `SlotStepRunner` by resolving `LiteRtDispatchNvidiaDecodeSlots*`
// dynamically from the NVIDIA dispatch library already loaded by LiteRT (never
// loads a second instance). Returns `FailedPreconditionError` naming
// `LITERT_NVIDIA_EXECUTOR_SLOTS` if the NVIDIA dispatch library is not loaded
// or does not export the decode slots symbols.
absl::StatusOr<std::unique_ptr<SlotStepRunner>> CreateNvidiaSlotStepRunner(
    absl::string_view dispatch_library_dir);

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_NVIDIA_SLOT_STEP_RUNNER_H_
