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

#include "runtime/executor/nvidia/prefill_host.h"

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/nvidia/executor_internals.h"
#include "runtime/executor/nvidia/fast_embeddings.h"
#include "runtime/executor/nvidia/fast_prefill_mask.h"
#include "runtime/executor/nvidia/prefill_digest.h"

namespace litert::lm::nvidia {
namespace {

// The signatures of the base model that prefill: `prefill_<length>`.
constexpr absl::string_view kPrefillSignaturePrefix = "prefill";

// Whether the environment variable `name` has a value other than 0.
bool IsOn(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && value[0] != '\0' &&
         absl::string_view(value) != "0";
}

// Whether the environment variable `name` is not set, or has a value other
// than 0.
bool IsNotOff(const char* name) {
  const char* value = std::getenv(name);
  return value == nullptr || absl::string_view(value) != "0";
}

// The tokens of a prefill turn with `inputs`: those of one batch element, as
// the stock executor prefills them.
size_t NumTokens(const ExecutorInputs& inputs) {
  const auto token_ids = inputs.GetTextTokenIdsPtr();
  if (!token_ids.ok() || *token_ids == nullptr) {
    return 0;
  }
  const auto type = (*token_ids)->TensorType();
  if (!type.HasValue()) {
    return 0;
  }
  const auto dimensions = type->Layout().Dimensions();
  if (dimensions.empty()) {
    return 0;
  }
  size_t num_tokens = 1;
  for (size_t i = 1; i < dimensions.size(); ++i) {
    num_tokens *= static_cast<size_t>(dimensions[i]);
  }
  return num_tokens;
}

}  // namespace

PrefillHostOptions PrefillHostOptions::FromEnvironment() {
  return PrefillHostOptions{
      .digest = IsOn("LITERT_NVIDIA_PREFILL_DIGEST"),
      .fast_embeddings = IsNotOff("LITERT_NVIDIA_FAST_EMBEDDINGS"),
      .fast_prefill_mask = IsOn("LITERT_NVIDIA_FAST_PREFILL_MASK"),
  };
}

absl::StatusOr<std::unique_ptr<PrefillHost>> PrefillHost::Create(
    const PrefillHostOptions& options,
    LlmLiteRtCompiledModelExecutorBase& executor, ModelResources& resources) {
  if (options.fast_embeddings) {
    // An embedder that keeps its stock lookup is logged there.
    ApplyFastEmbeddings(executor, resources);
  }
  const ModelSignatures& signatures =
      ExecutorInternals::prefill_signatures(executor);
  InputNames input_names{
      .embeddings = signatures.input_embeddings,
      .per_layer_embeddings = signatures.input_per_layer_embeddings,
      .mask = signatures.input_attn_mask,
      .positions = signatures.input_positions,
  };
  std::unique_ptr<FastPrefillMask> fast_mask;
  if (options.fast_prefill_mask) {
    // A model whose masks the stock executor keeps filling is logged there.
    fast_mask = FastPrefillMask::Create(executor);
  }
  return absl::WrapUnique(
      new PrefillHost(options, std::move(input_names), std::move(fast_mask)));
}

absl::Status PrefillHost::RunTurn(const ExecutorInputs& inputs,
                                  absl::FunctionRef<absl::Status()> prefill) {
  in_turn_ = true;
  turn_status_ = absl::OkStatus();
  if (options_.digest) {
    digest_.emplace(NumTokens(inputs));
  }
  absl::Status status = prefill();
  in_turn_ = false;
  const std::optional<PrefillDigest> digest = std::move(digest_);
  digest_.reset();
  if (status.ok()) {
    status = std::move(turn_status_);
  }
  turn_status_ = absl::OkStatus();
  if (status.ok() && digest.has_value()) {
    ABSL_LOG(INFO) << digest->Format();
  }
  return status;
}

absl::Status PrefillHost::RunWithStockMasks(
    absl::FunctionRef<absl::Status()> call) {
  return fast_mask_ == nullptr ? call() : fast_mask_->RunWithStockMasks(call);
}

void PrefillHost::OnGraphRunStart(absl::string_view signature,
                                  BufferMap& input_buffers) {
  if (!absl::StartsWith(signature, kPrefillSignaturePrefix)) {
    return;
  }
  if (fast_mask_ != nullptr) {
    // Before the digest, which is of what the model gets.
    if (absl::Status status =
            fast_mask_->OnPrefillRun(signature, input_buffers);
        !status.ok()) {
      if (!in_turn_) {
        ABSL_LOG(ERROR) << "NVIDIA fast prefill mask: " << status;
      } else if (turn_status_.ok()) {
        turn_status_ = std::move(status);
      }
    }
  }
  if (!in_turn_) {
    return;
  }
  if (digest_.has_value()) {
    if (absl::Status status = ExtendDigest(input_buffers);
        !status.ok() && turn_status_.ok()) {
      turn_status_ = std::move(status);
    }
  }
}

absl::Status PrefillHost::ExtendDigest(BufferMap& input_buffers) {
  digest_->AddCall();
  const auto extend = [&](PrefillDigestInput input,
                          const std::string* name) -> absl::Status {
    if (name == nullptr || name->empty()) {
      return absl::OkStatus();
    }
    const auto buffer = input_buffers.find(*name);
    if (buffer == input_buffers.end()) {
      return absl::OkStatus();
    }
    auto size = buffer->second.PackedSize();
    auto lock_and_address = TensorBufferScopedLock::Create(
        buffer->second, TensorBuffer::LockMode::kRead);
    if (!size.HasValue() || !lock_and_address.HasValue()) {
      return absl::InternalError(absl::StrCat(
          "The prefill digest cannot read the input ", *name, "."));
    }
    digest_->Extend(
        input, absl::string_view(
                   static_cast<const char*>(lock_and_address->second), *size));
    return absl::OkStatus();
  };
  const auto name_of = [](const std::optional<std::string>& name) {
    return name.has_value() ? &*name : nullptr;
  };
  ABSL_RETURN_IF_ERROR(extend(PrefillDigestInput::kEmbeddings,
                              name_of(input_names_.embeddings)));
  ABSL_RETURN_IF_ERROR(extend(PrefillDigestInput::kPerLayerEmbeddings,
                              name_of(input_names_.per_layer_embeddings)));
  ABSL_RETURN_IF_ERROR(
      extend(PrefillDigestInput::kMask, name_of(input_names_.mask)));
  return extend(PrefillDigestInput::kPositions, &input_names_.positions);
}

}  // namespace litert::lm::nvidia
