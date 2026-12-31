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

#include "runtime/executor/nvidia/speculative_backend.h"

#include <cstdlib>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/llm_litert_compiled_model_executor_factory.h"
#include "runtime/executor/nvidia/nvidia_tensor_buffer_copier.h"
#include "runtime/executor/nvidia/parallel_mtp/parallel_mtp_drafter.h"
#include "runtime/executor/nvidia/prefill_host.h"
#include "runtime/executor/nvidia/prefill_host_executor.h"
#include "runtime/executor/nvidia/speculative_drafter_executor.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/stateful_mtp/stateful_mtp_drafter.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/nvidia_mtp_drafter_support.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/litert_util.h"
#include "runtime/util/nvidia_dispatch_library.h"
#include "runtime/util/status_macros.h"

namespace litert::lm::nvidia {
namespace {

constexpr absl::string_view kDecodeSignature = "decode";

// The backend that `MaybeRegisterSpeculativeBackend()` registered the executor
// for and has not unregistered since, if any.
std::optional<Backend>& RegisteredBackend() {
  static absl::NoDestructor<std::optional<Backend>> backend;
  return *backend;
}

bool SpeculationRequested(const SpeculativeBackendRequest& request) {
  if (request.mode.has_value()) {
    return *request.mode != SpeculativeDecodingMode::kOff;
  }
  return request.deprecated_enable;
}

// Whether `value`, the value of an environment variable or null, is exactly
// "0".
bool IsZero(const char* value) {
  return value != nullptr && value[0] == '0' && value[1] == '\0';
}

// The directory that LiteRT loads its dispatch library from for the executor
// of `settings`: the one they name, else the directory of the model file.
std::string DispatchLibraryDir(const LlmExecutorSettings& settings) {
  if (!settings.GetLitertDispatchLibDir().empty()) {
    return settings.GetLitertDispatchLibDir();
  }
  const std::string model_path(
      settings.GetModelAssets().GetPath().value_or(""));
  return std::filesystem::path(model_path).parent_path().string();
}

// Removes the registration of an earlier call, if it is still there.
void RemoveOwnRegistration() {
  std::optional<Backend>& registered = RegisteredBackend();
  if (!registered.has_value()) {
    return;
  }
  if (const absl::Status status =
          ExecutorBackendRegistry::Instance().Unregister(*registered);
      !status.ok()) {
    ABSL_LOG(WARNING) << "NVIDIA speculative backend: its registration was "
                         "gone already: "
                      << status;
  }
  registered.reset();
}

// Opens the model file as the engine does, for a look at its drafter model.
// Null for a file of a format that a custom loader reads: those have no
// drafter model of the kinds here.
absl::StatusOr<std::unique_ptr<ModelResources>> OpenModel(
    const std::string& model_path) {
  ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
                        ModelAssets::Create(model_path));
  if (ModelResourcesRegistry::Instance().CanLoad(model_assets)) {
    return nullptr;
  }
  return BuildLiteRtCompiledModelResources(model_assets);
}

// Opens the model at `model_path` and registers the executor of its drafter
// for `request`, if one of `kinds` runs it. Whether it is registered now.
bool RegisterForDrafter(const SpeculativeBackendRequest& request,
                        const std::string& model_path,
                        std::vector<SpeculativeDrafterKind> kinds) {
  const absl::Time start = absl::Now();
  absl::StatusOr<std::unique_ptr<ModelResources>> resources =
      OpenModel(model_path);
  if (!resources.ok()) {
    ABSL_LOG(WARNING) << "NVIDIA speculative backend: cannot inspect the "
                         "model, which is left to the stock executor: "
                      << resources.status();
    return false;
  }
  const bool registered = UpdateSpeculativeBackendRegistration(
      request, resources->get(), std::move(kinds));
  ABSL_LOG(INFO) << "NVIDIA speculative backend: inspected the model's "
                    "drafter in "
                 << absl::ToDoubleMilliseconds(absl::Now() - start) << " ms: "
                 << (registered ? "registered" : "left to the stock executor");
  return registered;
}

// Registers the creator for `backend` unless an executor is registered for
// it, which is left there. Whether the creator is registered by this call.
bool TryRegisterCreator(Backend backend, absl::string_view backend_name) {
  // The creator of this package: a function, so that the registry holds no
  // state of the package.
  absl::StatusOr<std::unique_ptr<LlmExecutor>> (*const creator)(
      const LlmExecutorSettings&, ModelResources&) =
      &CreateSpeculativeBackendExecutor;
  const absl::Status status = ExecutorBackendRegistry::Instance().TryRegister(
      backend, creator, SpeculativeBackendTraits());
  if (!status.ok()) {
    ABSL_LOG(WARNING) << "NVIDIA speculative backend: another executor is "
                         "registered for "
                      << backend_name << "; not registered.";
    return false;
  }
  return true;
}

}  // namespace

bool TestsOnCpuFromEnvironment() {
  static const bool test_on_cpu = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MTP_TEST_BACKEND");
    return value != nullptr && absl::EqualsIgnoreCase(value, "cpu");
  }();
  return test_on_cpu;
}

BackendTraits SpeculativeBackendTraits() {
  return BackendTraits{.use_external_sampler = false,
                       .default_sampler_backend = Backend::CPU,
                       .accepted_common_options = {}};
}

bool OnSpeculativeBackendRoute(const SpeculativeBackendRequest& request) {
  const bool on_nvidia_route =
      request.backend == Backend::NPU && request.has_nvidia_dispatch_library;
  const bool on_test_route =
      request.test_on_cpu && request.backend == Backend::CPU;
  return on_nvidia_route || on_test_route;
}

std::vector<SpeculativeDrafterKind> BuiltinSpeculativeDrafterKinds() {
  // No drafter model is of both kinds: each kind tells its drafters by what
  // only they have.
  return {StatefulMtpDrafterKind(), ParallelMtpDrafterKind()};
}

const SpeculativeDrafterKind* ShouldUseSpeculativeBackend(
    const SpeculativeBackendRequest& request, ModelResources& resources,
    absl::Span<const SpeculativeDrafterKind> kinds) {
  if (!OnSpeculativeBackendRoute(request) || !SpeculationRequested(request) ||
      !resources.HasTFLiteModel(proto::LlmMetadata::TF_LITE_MTP_DRAFTER)) {
    return nullptr;
  }
  for (const SpeculativeDrafterKind& kind : kinds) {
    if (kind.matches != nullptr && kind.matches(resources)) {
      return &kind;
    }
  }
  return nullptr;
}

absl::StatusOr<std::unique_ptr<LlmExecutor>> CreateSpeculativeDrafterExecutor(
    const LlmExecutorSettings& executor_settings, ModelResources& resources,
    absl::Span<const SpeculativeDrafterKind> kinds) {
  return CreateSpeculativeDrafterExecutor(
      executor_settings, resources, kinds,
      PrefillHostOptions::FromEnvironment());
}

absl::StatusOr<std::unique_ptr<LlmExecutor>> CreateSpeculativeDrafterExecutor(
    const LlmExecutorSettings& executor_settings, ModelResources& resources,
    absl::Span<const SpeculativeDrafterKind> kinds,
    const PrefillHostOptions& host_options) {
  const SpeculativeDrafterKind* kind = nullptr;
  for (const SpeculativeDrafterKind& candidate : kinds) {
    if (candidate.matches != nullptr && candidate.matches(resources)) {
      kind = &candidate;
      break;
    }
  }
  if (kind == nullptr) {
    return absl::FailedPreconditionError(
        "The model has no drafter that the NVIDIA speculative backend runs.");
  }
  LlmExecutorSettings base_settings =
      SpeculativeDrafterExecutor::BaseExecutorSettings(executor_settings);

  // The engine creates the LiteRT environment of the stock executor from its
  // settings. A registered executor gets none, so it creates its own the same
  // way, from engine settings that hold the executor's.
  ABSL_ASSIGN_OR_RETURN(
      EngineSettings engine_settings,
      EngineSettings::CreateDefault(base_settings.GetModelAssets(),
                                    base_settings.GetBackend()));
  engine_settings.GetMutableMainExecutorSettings() = base_settings;
  ABSL_ASSIGN_OR_RETURN(OwnedEnvironment environment,
                        CreateEnvironment(engine_settings, &resources));
  auto owned_env = std::make_unique<OwnedEnvironment>(std::move(environment));

  // The kind may narrow the signatures that the base model is compiled with.
  // It does so after the route's default selection, which the stock executor
  // would only make at its creation.
  if (base_settings.GetBackend() == Backend::NPU) {
    ABSL_ASSIGN_OR_RETURN(
        const Model* base_model,
        resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
    LITERT_ASSIGN_OR_RETURN(auto decode_signature,
                            base_model->FindSignature(kDecodeSignature));
    ABSL_ASSIGN_OR_RETURN(
        ModelSignatures signatures,
        GetModelSignaturesFromInputOutputNames(decode_signature.InputNames(),
                                               decode_signature.OutputNames()));
    ABSL_RETURN_IF_ERROR(SelectDefaultNvidiaSignatures(
        owned_env->env, *base_model, signatures.input_positions,
        base_settings));
  }
  if (kind->prepare_base_settings != nullptr) {
    ABSL_RETURN_IF_ERROR(kind->prepare_base_settings(resources, base_settings));
  }

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<LlmExecutor> stock_executor,
                        CreateLlmLiteRtCompiledModelExecutor(
                            base_settings, owned_env->env, resources));
  // What the environment asks of the stock executor's prefill is applied
  // before the drafter is created with the stock executor's parts.
  std::unique_ptr<PrefillHost> prefill_host;
  if (auto* stock = dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(
          stock_executor.get());
      stock != nullptr && host_options.Any()) {
    ABSL_ASSIGN_OR_RETURN(prefill_host,
                          PrefillHost::Create(host_options, *stock, resources));
  }
  // On NVIDIA's backend the copies stay on the device where its dispatch
  // library, which the stock executor has loaded by now, can copy there.
  std::unique_ptr<TensorBufferCopier> copier =
      base_settings.GetBackend() == Backend::NPU
          ? CreateTensorBufferCopierForNvidia(DispatchLibraryDir(base_settings))
          : CreateHostTensorBufferCopier();
  // The executor takes from the caller's settings what the base settings
  // replaced; what the kind changed is in the stock executor's own settings.
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<SpeculativeDrafterExecutor> executor,
      SpeculativeDrafterExecutor::Create(
          std::move(owned_env), std::move(stock_executor), std::move(copier),
          *kind, resources, executor_settings, std::move(prefill_host)));
  ABSL_LOG(INFO) << "NVIDIA speculative backend: running the " << kind->name
                 << " drafter.";
  return executor;
}

SpeculativeBackendRequest SpeculativeBackendRequestOf(
    const LlmExecutorSettings& settings, bool test_on_cpu) {
  SpeculativeBackendRequest request{
      .backend = settings.GetBackend(),
      .mode = settings.GetEffectiveSpeculativeDecodingMode(),
      .test_on_cpu = test_on_cpu};
  // Only the NPU route is asked whose dispatch library it loads.
  request.has_nvidia_dispatch_library =
      request.backend == Backend::NPU &&
      HasNvidiaDispatchLibrary(DispatchLibraryDir(settings));
  return request;
}

SpeculativeBackendChoice ChooseSpeculativeBackendExecutor(
    const SpeculativeBackendRequest& request,
    const PrefillHostOptions& host_options, ModelResources& resources,
    absl::Span<const SpeculativeDrafterKind> kinds) {
  // The cheap condition first: a run of another backend or of another
  // vendor's NPU route ends here, without a look at the model.
  if (!OnSpeculativeBackendRoute(request)) {
    return SpeculativeBackendChoice::kStockExecutor;
  }
  if (ShouldUseSpeculativeBackend(request, resources, kinds) != nullptr) {
    return SpeculativeBackendChoice::kSpeculativeDrafterExecutor;
  }
  // A run that asks for prefill host options gets them with or without a
  // drafter: the executor of a drafter applies them itself.
  return host_options.Any() ? SpeculativeBackendChoice::kPrefillHostExecutor
                            : SpeculativeBackendChoice::kStockExecutor;
}

absl::StatusOr<std::unique_ptr<LlmExecutor>> CreateSpeculativeBackendExecutor(
    const LlmExecutorSettings& settings, ModelResources& resources) {
  // What the creator reads from the process is read here, once per engine,
  // and kept in locals: nothing is shared between engines.
  const std::vector<SpeculativeDrafterKind> kinds =
      BuiltinSpeculativeDrafterKinds();
  return CreateSpeculativeBackendExecutor(
      settings, resources, kinds, TestsOnCpuFromEnvironment(),
      PrefillHostOptions::FromEnvironment());
}

absl::StatusOr<std::unique_ptr<LlmExecutor>> CreateSpeculativeBackendExecutor(
    const LlmExecutorSettings& settings, ModelResources& resources,
    absl::Span<const SpeculativeDrafterKind> kinds, bool test_on_cpu,
    const PrefillHostOptions& host_options) {
  const SpeculativeBackendRequest request =
      SpeculativeBackendRequestOf(settings, test_on_cpu);
  switch (ChooseSpeculativeBackendExecutor(request, host_options, resources,
                                           kinds)) {
    case SpeculativeBackendChoice::kSpeculativeDrafterExecutor:
      return CreateSpeculativeDrafterExecutor(settings, resources, kinds,
                                              host_options);
    case SpeculativeBackendChoice::kPrefillHostExecutor:
      return CreatePrefillHostExecutor(settings, resources, host_options);
    case SpeculativeBackendChoice::kStockExecutor:
      break;
  }
  // Not a run of this package. The engine has no executor of its own for a
  // backend that a creator is registered for, so the stock executor is
  // created here as the engine creates it, behind an executor that only
  // forwards.
  return CreatePrefillHostExecutor(settings, resources, PrefillHostOptions());
}

bool ExecutorSlotsAskForContinuousBatching(const char* value) {
  if (value == nullptr) {
    return false;
  }
  for (; *value != '\0'; ++value) {
    if (*value != '0') {
      return true;
    }
  }
  return false;
}

bool RegisterSpeculativeBackend() {
  // This runs while the binary or the shared library is loaded: it reads the
  // environment and adds to the registry, and does nothing else.
  if (IsZero(std::getenv("LITERT_NVIDIA_SPECULATIVE_BACKEND"))) {
    return false;
  }
#if defined(__linux__) && !defined(__ANDROID__)
  // One owner of the backend, chosen by the variable that both read: the
  // executor of continuous batching, which is linked on Linux only, registers
  // itself for exactly these values, whichever of the two is loaded first.
  if (ExecutorSlotsAskForContinuousBatching(
          std::getenv("LITERT_NVIDIA_EXECUTOR_SLOTS"))) {
    return false;
  }
#endif  // defined(__linux__) && !defined(__ANDROID__)
  const bool registered = TryRegisterCreator(Backend::NPU, "NPU");
  if (TestsOnCpuFromEnvironment()) {
    TryRegisterCreator(Backend::CPU, "CPU");
  }
  return registered;
}

void MaybeRegisterSpeculativeBackend(
    absl::string_view backend, const std::string& model_path,
    const std::string& dispatch_lib_dir,
    std::optional<SpeculativeDecodingMode> mode, bool deprecated_enable) {
  MaybeRegisterSpeculativeBackendWithKinds(
      backend, model_path, dispatch_lib_dir, mode, deprecated_enable,
      BuiltinSpeculativeDrafterKinds(), TestsOnCpuFromEnvironment());
}

void MaybeRegisterSpeculativeBackendWithKinds(
    absl::string_view backend, const std::string& model_path,
    const std::string& dispatch_lib_dir,
    std::optional<SpeculativeDecodingMode> mode, bool deprecated_enable,
    std::vector<SpeculativeDrafterKind> kinds, bool test_on_cpu) {
  RemoveOwnRegistration();

  // The cheap conditions first: most runs end here, without opening the
  // model.
  SpeculativeBackendRequest request{.mode = mode,
                                    .deprecated_enable = deprecated_enable,
                                    .test_on_cpu = test_on_cpu};
  const absl::StatusOr<Backend> parsed_backend = GetBackendFromString(backend);
  const bool speculation = !kinds.empty() && SpeculationRequested(request);
  // A run that asks for prefill host options gets the executor of this
  // package too, with or without a drafter.
  const bool prefill_host = PrefillHostOptions::FromEnvironment().Any();
  if (!parsed_backend.ok() || !(speculation || prefill_host)) {
    return;
  }
  request.backend = *parsed_backend;
  if (request.backend == Backend::NPU) {
    // LiteRT loads the dispatch library from the model's directory unless it
    // is given another.
    request.has_nvidia_dispatch_library = HasNvidiaDispatchLibrary(
        dispatch_lib_dir.empty()
            ? std::filesystem::path(model_path).parent_path().string()
            : dispatch_lib_dir);
    if (!request.has_nvidia_dispatch_library) {
      return;
    }
  } else if (!(test_on_cpu && request.backend == Backend::CPU)) {
    return;
  }

  if (speculation &&
      RegisterForDrafter(request, model_path, std::move(kinds))) {
    return;
  }
  if (prefill_host && UpdatePrefillHostBackendRegistration(request)) {
    ABSL_LOG(INFO) << "NVIDIA prefill host: registered for the prefill "
                      "options of the environment.";
  }
}

bool UpdatePrefillHostBackendRegistration(
    const SpeculativeBackendRequest& request) {
  RemoveOwnRegistration();
  const bool on_nvidia_route =
      request.backend == Backend::NPU && request.has_nvidia_dispatch_library;
  const bool on_test_route =
      request.test_on_cpu && request.backend == Backend::CPU;
  if (!(on_nvidia_route || on_test_route) ||
      !PrefillHostOptions::FromEnvironment().Any()) {
    return false;
  }
  ExecutorBackendRegistry& registry = ExecutorBackendRegistry::Instance();
  if (registry.IsRegistered(request.backend)) {
    ABSL_LOG(WARNING) << "NVIDIA prefill host: another executor is registered "
                         "for the backend; not used.";
    return false;
  }
  const absl::Status status = registry.TryRegister(
      request.backend,
      [](const LlmExecutorSettings& executor_settings,
         ModelResources& model_resources) {
        return CreatePrefillHostExecutor(executor_settings, model_resources);
      },
      SpeculativeBackendTraits());
  if (!status.ok()) {
    ABSL_LOG(WARNING) << "NVIDIA prefill host: not registered: " << status;
    return false;
  }
  RegisteredBackend() = request.backend;
  return true;
}

bool UpdateSpeculativeBackendRegistration(
    const SpeculativeBackendRequest& request, ModelResources* resources,
    std::vector<SpeculativeDrafterKind> kinds) {
  RemoveOwnRegistration();
  const SpeculativeDrafterKind* kind =
      resources == nullptr
          ? nullptr
          : ShouldUseSpeculativeBackend(request, *resources, kinds);
  if (kind == nullptr) {
    return false;
  }
  ExecutorBackendRegistry& registry = ExecutorBackendRegistry::Instance();
  if (registry.IsRegistered(request.backend)) {
    ABSL_LOG(WARNING) << "NVIDIA speculative backend: another executor is "
                         "registered for the backend; not used.";
    return false;
  }
  const absl::Status status = registry.TryRegister(
      request.backend,
      [kinds = std::move(kinds)](const LlmExecutorSettings& executor_settings,
                                 ModelResources& model_resources) {
        return CreateSpeculativeDrafterExecutor(executor_settings,
                                                model_resources, kinds);
      },
      SpeculativeBackendTraits());
  if (!status.ok()) {
    ABSL_LOG(WARNING) << "NVIDIA speculative backend: not registered: "
                      << status;
    return false;
  }
  RegisteredBackend() = request.backend;
  return true;
}

}  // namespace litert::lm::nvidia
