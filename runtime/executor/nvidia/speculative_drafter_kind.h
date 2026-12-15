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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_DRAFTER_KIND_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_DRAFTER_KIND_H_

#include <functional>
#include <memory>
#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/nvidia/speculative_drafter.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"

namespace litert::lm::nvidia {

// What a drafter gets from the executor that hosts it. Nothing here may be
// cached beyond what is marked; the live state arrives through
// `SpeculativeDrafter::Draft()`.
struct SpeculativeDrafterHost {
  // The LiteRT environment of the base model, for the drafter's own models.
  Environment& env;

  // The resources of the model file, which hold the drafter model.
  ModelResources& resources;

  // The base executor's effective settings.
  const LlmExecutorSettings& executor_settings;

  // The compiled base model, for the verify passes. Outlives the drafter.
  CompiledModel& base_model;

  // The embedding lookups of the base model; null if the model has none.
  // They outlive the drafter.
  EmbeddingLookupManager* embedding_lookup = nullptr;
  EmbeddingLookupManager* per_layer_embedding_lookup = nullptr;

  // The executor metadata of the model file; may be null.
  const proto::ExecutorMetadata* executor_metadata = nullptr;

  // The base model's state, for inspection at creation only.
  const StateInterface* state = nullptr;

  // Makes a runner that starts verify passes like the base executor's other
  // graph runs (see `LlmLiteRtVerifier::Create()`). Each call makes a new one.
  std::function<LlmLiteRtVerifier::PassRunner()> make_verify_pass_runner;

  // Copies between the buffers of the base model and of the drafter. Outlives
  // the drafter.
  TensorBufferCopier* copier = nullptr;
};

// A kind of speculative drafter that the hosting executor can run: how to
// recognize its drafter model, and how to create the drafter.
struct SpeculativeDrafterKind {
  // The name of the kind, for logs.
  std::string name;

  // Whether the model has a drafter of this kind. Decided from signature and
  // tensor names only, never from file or model names. Cheap: it runs before
  // the engine exists, on the drafter model only.
  std::function<bool(ModelResources& resources)> matches;

  // Optional. Adjusts the settings the base executor is created with (e.g.
  // keeps one verify signature). Runs after the default signatures were
  // selected.
  std::function<absl::Status(ModelResources& resources,
                             LlmExecutorSettings& base_settings)>
      prepare_base_settings;

  // Creates the drafter for the base model of `host`.
  std::function<absl::StatusOr<std::unique_ptr<SpeculativeDrafter>>(
      const SpeculativeDrafterHost& host)>
      create;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_DRAFTER_KIND_H_
