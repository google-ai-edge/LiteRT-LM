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

#include "runtime/executor/nvidia/continuous_batching_backend.h"

#include <cstdlib>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/nvidia/slot_executor.h"
#include "runtime/executor/nvidia/slot_pool.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/util/nvidia_dispatch_library.h"

namespace litert::lm::nvidia {
namespace {

std::optional<Backend>& RegisteredBackend() {
  static absl::NoDestructor<std::optional<Backend>> backend;
  return *backend;
}

std::string DispatchLibraryDir(const LlmExecutorSettings& settings) {
  if (!settings.GetLitertDispatchLibDir().empty()) {
    return settings.GetLitertDispatchLibDir();
  }
  const std::string model_path(
      settings.GetModelAssets().GetPath().value_or(""));
  return std::filesystem::path(model_path).parent_path().string();
}

void RemoveOwnRegistration() {
  std::optional<Backend>& registered = RegisteredBackend();
  if (!registered.has_value()) {
    return;
  }
  if (const absl::Status status =
          ExecutorBackendRegistry::Instance().Unregister(*registered);
      !status.ok()) {
    ABSL_LOG(WARNING)
        << "NVIDIA continuous batching backend: registration already removed: "
        << status;
  }
  registered.reset();
}

absl::Status ValidateModelResourcesMetadata(ModelResources& model_resources) {
  absl::StatusOr<const proto::ExecutorMetadata*> metadata =
      model_resources.GetExecutorMetadata();
  if (!metadata.ok() || *metadata == nullptr) {
    return absl::OkStatus();
  }
  for (const proto::StateBuffer& sb :
       (*metadata)->llm_executor_metadata().state_buffers()) {
    if (sb.type() == proto::StateBuffer::TYPE_LINEAR_ATTENTION) {
      return absl::UnimplementedError(
          "LITERT_NVIDIA_EXECUTOR_SLOTS: models with in-place recurrent state "
          "(TYPE_LINEAR_ATTENTION) are not supported with continuous "
          "batching.");
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::optional<int>> ParseExecutorSlotsEnvValue(
    std::optional<absl::string_view> value) {
  if (!value.has_value() || value->empty()) {
    return std::nullopt;
  }
  for (char c : *value) {
    if (c < '0' || c > '9') {
      return absl::InvalidArgumentError(absl::StrCat(
          kExecutorSlotsEnvVar, "='", *value,
          "' is invalid; expected an integer in 0..",
          kMaxContinuousBatchingSlots, " (0 disables continuous batching)."));
    }
  }
  int slots = 0;
  if (!absl::SimpleAtoi(*value, &slots)) {
    return absl::InvalidArgumentError(absl::StrCat(
        kExecutorSlotsEnvVar, "='", *value,
        "' is invalid; expected an integer in 0..", kMaxContinuousBatchingSlots,
        " (0 disables continuous batching)."));
  }
  if (slots == 0) {
    return std::nullopt;
  }
  if (slots < 1 || slots > kMaxContinuousBatchingSlots) {
    return absl::InvalidArgumentError(absl::StrCat(
        kExecutorSlotsEnvVar, "=", slots, " is out of range; expected 0..",
        kMaxContinuousBatchingSlots, " (0 disables continuous batching)."));
  }
  return slots;
}

absl::StatusOr<std::optional<int>> GetExecutorSlotsFromEnv() {
  const char* raw = std::getenv(kExecutorSlotsEnvVar);
  if (raw == nullptr) {
    return std::nullopt;
  }
  return ParseExecutorSlotsEnvValue(absl::string_view(raw));
}

absl::StatusOr<std::optional<int>> ValidateContinuousBatchingRequest(
    const ContinuousBatchingRequest& request) {
  ABSL_ASSIGN_OR_RETURN(std::optional<int> slots,
                        ParseExecutorSlotsEnvValue(request.slots_env_value));
  if (!slots.has_value()) {
    return std::nullopt;
  }
  if (request.is_windows) {
    return absl::UnimplementedError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: continuous batching is not supported on "
        "Windows.");
  }
  if (request.backend == Backend::NPU) {
    if (!request.has_nvidia_dispatch_library) {
      return absl::FailedPreconditionError(
          "LITERT_NVIDIA_EXECUTOR_SLOTS: NVIDIA dispatch library was not found "
          "in the dispatch library directory.");
    }
  } else if (!request.allow_non_npu_for_testing) {
    return absl::FailedPreconditionError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: continuous batching requires the NPU "
        "(NVIDIA) backend.");
  }
  return *slots;
}

BackendTraits ContinuousBatchingRouteTraits() {
  return BackendTraits{.use_external_sampler = false,
                       .default_sampler_backend = Backend::CPU,
                       .accepted_common_options = {}};
}

absl::StatusOr<std::unique_ptr<LlmExecutor>> CreateContinuousBatchingExecutor(
    const LlmExecutorSettings& executor_settings,
    ModelResources& model_resources, int max_slots,
    bool require_nvidia_dispatch_library, SlotPool::Options pool_options) {
#if defined(_WIN32)
  constexpr bool kIsWindows = true;
#else
  constexpr bool kIsWindows = false;
#endif
  const bool has_nvidia_dispatch =
      !require_nvidia_dispatch_library ||
      executor_settings.GetBackend() != Backend::NPU ||
      HasNvidiaDispatchLibrary(DispatchLibraryDir(executor_settings));

  const std::string slots_str = absl::StrCat(max_slots);
  ABSL_ASSIGN_OR_RETURN(
      std::optional<int> validated_slots,
      ValidateContinuousBatchingRequest(ContinuousBatchingRequest{
          .slots_env_value = slots_str,
          .backend = executor_settings.GetBackend(),
          .is_windows = kIsWindows,
          .has_nvidia_dispatch_library = has_nvidia_dispatch,
          .allow_non_npu_for_testing = !require_nvidia_dispatch_library,
      }));
  if (!validated_slots.has_value()) {
    return absl::InvalidArgumentError(absl::StrCat(
        kExecutorSlotsEnvVar, ": slot count must be in 1..",
        kMaxContinuousBatchingSlots, ", got ", max_slots, "."));
  }

  ABSL_RETURN_IF_ERROR(ValidateSlotPoolExecutorSettings(executor_settings));
  ABSL_RETURN_IF_ERROR(ValidateModelResourcesMetadata(model_resources));

  ABSL_ASSIGN_OR_RETURN(
      auto pool_and_slot,
      SlotPool::AcquireOrCreate(executor_settings, *validated_slots,
                                std::move(pool_options)));
  return std::make_unique<SlotExecutor>(std::move(pool_and_slot.first),
                                        pool_and_slot.second);
}

bool MaybeRegisterContinuousBatchingBackend() {
  const char* raw = std::getenv(kExecutorSlotsEnvVar);
  std::optional<absl::string_view> value;
  if (raw != nullptr) {
    value = absl::string_view(raw);
  }
  return MaybeRegisterContinuousBatchingBackendForTesting(
      value, Backend::NPU, /*require_nvidia_dispatch_library=*/true,
      /*pool_options_factory=*/nullptr);
}

bool MaybeRegisterContinuousBatchingBackendForTesting(
    std::optional<absl::string_view> slots_env_value, Backend backend,
    bool require_nvidia_dispatch_library,
    std::function<SlotPool::Options()> pool_options_factory) {
  RemoveOwnRegistration();

  absl::StatusOr<std::optional<int>> parsed =
      ParseExecutorSlotsEnvValue(slots_env_value);
  if (parsed.ok() && !parsed->has_value()) {
    // Switch is unset, empty, or "0": register nothing so stock runs and the
    // speculative backend are completely untouched.
    return false;
  }

  ExecutorBackendRegistry& registry = ExecutorBackendRegistry::Instance();
  if (registry.IsRegistered(backend)) {
    ABSL_LOG(WARNING)
        << "NVIDIA continuous batching backend: another executor is already "
           "registered for backend "
        << GetBackendString(backend) << "; not registering.";
    return false;
  }

  ExecutorBackendRegistry::CreatorFunc creator;
  if (!parsed.ok()) {
    const absl::Status parse_error = parsed.status();
    creator = [parse_error](const LlmExecutorSettings& /*executor_settings*/,
                            ModelResources& /*model_resources*/)
        -> absl::StatusOr<std::unique_ptr<LlmExecutor>> { return parse_error; };
  } else {
    const int max_slots = **parsed;
    creator = [max_slots, require_nvidia_dispatch_library,
               pool_options_factory = std::move(pool_options_factory)](
                  const LlmExecutorSettings& executor_settings,
                  ModelResources& model_resources)
        -> absl::StatusOr<std::unique_ptr<LlmExecutor>> {
      SlotPool::Options options = pool_options_factory != nullptr
                                      ? pool_options_factory()
                                      : SlotPool::Options{};
      return CreateContinuousBatchingExecutor(
          executor_settings, model_resources, max_slots,
          require_nvidia_dispatch_library, std::move(options));
    };
  }

  const absl::Status status = registry.TryRegister(
      backend, std::move(creator), ContinuousBatchingRouteTraits());
  if (!status.ok()) {
    ABSL_LOG(WARNING)
        << "NVIDIA continuous batching backend: registration failed: "
        << status;
    return false;
  }
  RegisteredBackend() = backend;
  if (parsed.ok()) {
    ABSL_LOG(INFO) << "NVIDIA continuous batching backend registered on "
                   << GetBackendString(backend) << " with " << **parsed
                   << " slots (" << kExecutorSlotsEnvVar << ").";
  }
  return true;
}

void UnregisterContinuousBatchingBackendForTesting() {
  RemoveOwnRegistration();
}

}  // namespace litert::lm::nvidia
