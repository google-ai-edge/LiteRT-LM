// Copyright 2025 The ODML Authors.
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

#include "runtime/framework/resource_management/context_handler/context_handler.h"

#include <memory>
#include <utility>

#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {

// static
absl::StatusOr<std::unique_ptr<ContextHandler>> ContextHandler::Create(
    std::unique_ptr<LlmContext> llm_context,
    std::unique_ptr<AudioContext> audio_context) {
  RET_CHECK_NE(llm_context, nullptr) << "The llm_context is null.";
  ABSL_ASSIGN_OR_RETURN(auto processed_context,
                        llm_context->RetrieveProcessedContext());
  ABSL_ASSIGN_OR_RETURN(auto runtime_config,
                        llm_context->RetrieveRuntimeConfig());
  ABSL_ASSIGN_OR_RETURN(auto runtime_state,
                        llm_context->RetrieveRuntimeState());
  return std::unique_ptr<ContextHandler>(new ContextHandler(
      std::move(processed_context), std::move(runtime_config),
      std::move(runtime_state), std::move(audio_context)));
}

ContextHandler::ContextHandler(
    std::unique_ptr<ProcessedContext> processed_context,
    std::unique_ptr<RuntimeConfig> runtime_config,
    std::unique_ptr<RuntimeState> runtime_state,
    std::unique_ptr<AudioContext> audio_context)
    : processed_context_(std::move(processed_context)),
      runtime_config_(std::move(runtime_config)),
      runtime_state_(std::move(runtime_state)),
      audio_context_(std::move(audio_context)) {}

}  // namespace litert::lm
