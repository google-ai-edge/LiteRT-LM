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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PREFILL_HOST_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PREFILL_HOST_H_

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/nvidia/fast_prefill_mask.h"
#include "runtime/executor/nvidia/prefill_digest.h"

// The work that the host does for a prefill of the stock executor on NVIDIA's
// backend (looking up embeddings, filling masks), done another way or
// checked, as environment variables ask for. Nothing here changes the stock
// executor's code: an executor of this package that holds the stock executor
// applies it through the stock executor's graph run callbacks and
// `ExecutorInternals`.
namespace litert::lm::nvidia {

// What the environment asks for. LITERT_NVIDIA_FAST_EMBEDDINGS is on unless
// its value is 0. Each other variable is on with any value but 0.
struct PrefillHostOptions {
  // LITERT_NVIDIA_PREFILL_DIGEST: log a digest of the inputs that the host
  // computes for every prefill turn (see `PrefillDigest`).
  bool digest = false;

  // LITERT_NVIDIA_FAST_EMBEDDINGS: compute the embeddings of the tokens with
  // an embedder program in place of the embedders' graphs (see
  // fast_embeddings.h). `FromEnvironment()` turns it on unless the variable
  // is 0.
  bool fast_embeddings = false;

  // LITERT_NVIDIA_FAST_PREFILL_MASK: fill the attention mask of a prefill
  // call with what changed since the last call, instead of as a whole (see
  // fast_prefill_mask.h).
  bool fast_prefill_mask = false;

  // Whether anything is asked for.
  bool Any() const { return digest || fast_embeddings || fast_prefill_mask; }

  static PrefillHostOptions FromEnvironment();
};

// Applies `PrefillHostOptions` to one stock executor.
//
// The executor that holds the stock executor runs every `Prefill()` call
// through `RunTurn()`, and calls `OnGraphRunStart()` from the stock executor's
// pre-run callback. Not thread-safe, like the stock executor.
class PrefillHost {
 public:
  using BufferMap = absl::flat_hash_map<absl::string_view, TensorBuffer>;

  // Applies `options` to `executor`, right after its creation: before its
  // first prefill, and before anything else keeps a pointer to its parts.
  // `executor` and `resources` must outlive the returned object: its
  // destructor gives `executor` the mask role of its prefill signatures back
  // if it has taken it (see fast_prefill_mask.h). The lookups of the fast
  // embeddings stay with `executor`.
  static absl::StatusOr<std::unique_ptr<PrefillHost>> Create(
      const PrefillHostOptions& options,
      LlmLiteRtCompiledModelExecutorBase& executor, ModelResources& resources);

  // Runs `prefill`, a `Prefill()` call of the stock executor with `inputs`,
  // as one turn. Returns its status, or else the first error that
  // `OnGraphRunStart()` met during the turn.
  absl::Status RunTurn(const ExecutorInputs& inputs,
                       absl::FunctionRef<absl::Status()> prefill);

  // Sees the inputs of a model run of the stock executor before it starts,
  // and fills those that the host fills in its place. Only the runs of
  // prefill signatures are of interest.
  void OnGraphRunStart(absl::string_view signature, BufferMap& input_buffers);

  // Runs `call`, a call of the stock executor that brings the masks of its
  // prefill signatures with it instead of filling them for a prefill turn.
  // The call finds the stock executor as without this object. The executor
  // that holds the stock executor runs every such call through this.
  absl::Status RunWithStockMasks(absl::FunctionRef<absl::Status()> call);

  // Whether `OnGraphRunStart()` has anything to do: for the digest and for
  // the masks. The fast embeddings alone need no look at a model run. The
  // executor that holds the stock executor sets the stock executor's pre-run
  // callback only then, because the stock executor may take a slower way to
  // bind a run while a callback is set.
  bool SeesGraphRuns() const {
    return options_.digest || fast_mask_ != nullptr;
  }

  // What fills the masks of the prefill signatures, or null.
  const FastPrefillMask* fast_prefill_mask_for_testing() const {
    return fast_mask_.get();
  }

 private:
  // The names of the inputs of the prefill signatures that the host
  // computes, by their role.
  struct InputNames {
    std::optional<std::string> embeddings;
    std::optional<std::string> per_layer_embeddings;
    std::optional<std::string> mask;
    std::string positions;
  };

  PrefillHost(const PrefillHostOptions& options, InputNames input_names,
              std::unique_ptr<FastPrefillMask> fast_mask)
      : options_(options),
        input_names_(std::move(input_names)),
        fast_mask_(std::move(fast_mask)) {}

  // Extends the digest of the turn with the inputs of one of its calls.
  absl::Status ExtendDigest(BufferMap& input_buffers);

  const PrefillHostOptions options_;
  const InputNames input_names_;
  // Fills the masks of the prefill signatures, if that is asked for and the
  // model has masks that it fills.
  const std::unique_ptr<FastPrefillMask> fast_mask_;

  // Whether a turn is in progress, and the first error of its calls.
  bool in_turn_ = false;
  absl::Status turn_status_;

  // The digest of the turn in progress, if one is asked for.
  std::optional<PrefillDigest> digest_;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PREFILL_HOST_H_
