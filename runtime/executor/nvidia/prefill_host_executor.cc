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

#include "runtime/executor/nvidia/prefill_host_executor.h"

#include <memory>
#include <utility>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/llm_litert_compiled_model_executor_factory.h"
#include "runtime/executor/nvidia/prefill_host.h"
#include "runtime/util/litert_util.h"

namespace litert::lm::nvidia {

absl::StatusOr<std::unique_ptr<PrefillHostExecutor>>
PrefillHostExecutor::Create(std::unique_ptr<OwnedEnvironment> owned_env,
                            std::unique_ptr<LlmExecutor> inner,
                            std::unique_ptr<PrefillHost> prefill_host) {
  // Locals die in the reverse order of their declaration on every return
  // below, whereas the order in which parameters die depends on the platform:
  // the stock executor must die before the environment that it lives in, and
  // after what refers to it.
  std::unique_ptr<OwnedEnvironment> env_owner = std::move(owned_env);
  std::unique_ptr<LlmExecutor> inner_owner = std::move(inner);
  std::unique_ptr<PrefillHost> host_owner = std::move(prefill_host);
  if (inner_owner == nullptr) {
    return absl::InvalidArgumentError(
        "The prefill host executor needs an executor to forward to.");
  }
  auto* stock =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(inner_owner.get());
  if (host_owner != nullptr && stock == nullptr) {
    return absl::FailedPreconditionError(
        "A prefill host needs the compiled model executor of the model.");
  }
  return absl::WrapUnique(new PrefillHostExecutor(std::move(env_owner),
                                                  std::move(inner_owner), stock,
                                                  std::move(host_owner)));
}

PrefillHostExecutor::PrefillHostExecutor(
    std::unique_ptr<OwnedEnvironment> owned_env,
    std::unique_ptr<LlmExecutor> inner,
    LlmLiteRtCompiledModelExecutorBase* stock,
    std::unique_ptr<PrefillHost> prefill_host)
    : owned_env_(std::move(owned_env)),
      inner_(std::move(inner)),
      stock_(stock),
      prefill_host_(std::move(prefill_host)) {
  if (prefill_host_ != nullptr && prefill_host_->SeesGraphRuns()) {
    stock_->UpdatePreGraphRunCallback(
        [this](absl::string_view signature, int /*current_step*/,
               absl::flat_hash_map<absl::string_view, TensorBuffer>& buffers) {
          prefill_host_->OnGraphRunStart(signature, buffers);
        });
  }
}

PrefillHostExecutor::~PrefillHostExecutor() {
  if (prefill_host_ != nullptr && prefill_host_->SeesGraphRuns()) {
    stock_->UpdatePreGraphRunCallback(nullptr);
  }
}

absl::Status PrefillHostExecutor::Prefill(const ExecutorInputs& inputs) {
  if (prefill_host_ == nullptr) {
    return inner_->Prefill(inputs);
  }
  return prefill_host_->RunTurn(inputs,
                                [&] { return inner_->Prefill(inputs); });
}

absl::Status PrefillHostExecutor::Prefill(
    const ExecutorInputs& inputs, const ExecutorPrefillParams& prefill_params) {
  if (prefill_host_ == nullptr) {
    return inner_->Prefill(inputs, prefill_params);
  }
  return prefill_host_->RunTurn(
      inputs, [&] { return inner_->Prefill(inputs, prefill_params); });
}

void PrefillHostExecutor::ResetExecutorStats() {
  inner_->ResetExecutorStats();
  if (stock_ == nullptr) {
    return;
  }
  // A benchmark resets the statistics before its first decode step, and
  // creates the stock executor's sampler ahead of that step. It finds the
  // stock executor by its type, which this executor does not have.
  if (const absl::Status status = stock_->InitializeSampler(); !status.ok()) {
    ABSL_LOG(WARNING) << "Failed to create the sampler ahead of the first "
                         "decode step: "
                      << status;
  }
}

absl::StatusOr<std::unique_ptr<LlmExecutor>> CreatePrefillHostExecutor(
    const LlmExecutorSettings& executor_settings, ModelResources& resources) {
  return CreatePrefillHostExecutor(executor_settings, resources,
                                   PrefillHostOptions::FromEnvironment());
}

absl::StatusOr<std::unique_ptr<LlmExecutor>> CreatePrefillHostExecutor(
    const LlmExecutorSettings& executor_settings, ModelResources& resources,
    const PrefillHostOptions& options) {
  // The engine creates the LiteRT environment of the stock executor from its
  // settings. A registered executor gets none, so it creates its own the same
  // way, from engine settings that hold the executor's.
  ABSL_ASSIGN_OR_RETURN(
      EngineSettings engine_settings,
      EngineSettings::CreateDefault(executor_settings.GetModelAssets(),
                                    executor_settings.GetBackend()));
  engine_settings.GetMutableMainExecutorSettings() = executor_settings;
  ABSL_ASSIGN_OR_RETURN(OwnedEnvironment environment,
                        CreateEnvironment(engine_settings, &resources));
  auto owned_env = std::make_unique<OwnedEnvironment>(std::move(environment));

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<LlmExecutor> stock_executor,
                        CreateLlmLiteRtCompiledModelExecutor(
                            executor_settings, owned_env->env, resources));
  std::unique_ptr<PrefillHost> prefill_host;
  if (auto* stock = dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(
          stock_executor.get());
      stock != nullptr && options.Any()) {
    ABSL_ASSIGN_OR_RETURN(prefill_host,
                          PrefillHost::Create(options, *stock, resources));
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PrefillHostExecutor> executor,
                        PrefillHostExecutor::Create(std::move(owned_env),
                                                    std::move(stock_executor),
                                                    std::move(prefill_host)));
  // A run that asks for nothing is the stock run, and logs what that logs.
  if (options.Any()) {
    ABSL_LOG(INFO) << "NVIDIA prefill host: running the stock executor with "
                      "the prefill options of the environment.";
  }
  return executor;
}

}  // namespace litert::lm::nvidia
