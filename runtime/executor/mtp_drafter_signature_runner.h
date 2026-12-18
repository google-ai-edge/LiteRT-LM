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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_MTP_DRAFTER_SIGNATURE_RUNNER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_MTP_DRAFTER_SIGNATURE_RUNNER_H_

#include <cstddef>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/executor/litert/state.h"
#include "runtime/executor/run_options.h"

namespace litert::lm {

// The buffers of one signature of an MTP drafter model, and its runs. Every
// kind of drafter sets up a signature the same way, so the proposers share
// this and keep only their drafting logic.
class MtpDrafterSignatureRunner {
 public:
  // Creates the buffers of the signature `signature_index` of `drafter_model`,
  // which must outlive the runner. The KV cache inputs get no buffers: they
  // read the base model's (see `BindKvCache()`). With `fp16_logits`, the
  // `logits` output is a float16 buffer for a GPU sampler.
  static absl::StatusOr<MtpDrafterSignatureRunner> Create(
      Environment& env, CompiledModel& drafter_model, size_t signature_index,
      bool fp16_logits);

  MtpDrafterSignatureRunner(MtpDrafterSignatureRunner&&) = default;
  MtpDrafterSignatureRunner& operator=(MtpDrafterSignatureRunner&&) = default;

  const SimpleSignature& signature() const { return signature_; }

  // Returns the buffer of the input or output `name`, or NotFound if the
  // signature has none. The pointer is valid until the next `BindKvCache()`.
  absl::StatusOr<TensorBuffer*> GetInputBuffer(absl::string_view name);
  absl::StatusOr<TensorBuffer*> GetOutputBuffer(absl::string_view name);

  // The input buffers by name, without the KV cache until it is bound.
  const absl::flat_hash_map<absl::string_view, TensorBuffer>& input_buffers()
      const {
    return input_buffers_;
  }

  // Binds the KV cache inputs of the signature to the buffers that hold the
  // current content of those tensors in `state`, the base model's. The
  // signature only reads them. Fails if `state` lacks one of them.
  absl::Status BindKvCache(const LitertState& state);

  // Starts a run of the signature on its buffers, with the options of
  // `run_options_factory` if it is not null. Reading an output buffer waits
  // for the run to write it.
  absl::Status Run(const RunOptionsFactory* absl_nullable run_options_factory);

 private:
  MtpDrafterSignatureRunner(
      CompiledModel& drafter_model, SimpleSignature signature,
      std::vector<absl::string_view> kv_cache_input_names,
      absl::flat_hash_map<absl::string_view, TensorBuffer> input_buffers,
      absl::flat_hash_map<absl::string_view, TensorBuffer> output_buffers)
      : drafter_model_(&drafter_model),
        signature_(std::move(signature)),
        kv_cache_input_names_(std::move(kv_cache_input_names)),
        input_buffers_(std::move(input_buffers)),
        output_buffers_(std::move(output_buffers)) {}

  // The drafter model, owned by the caller of `Create()`.
  CompiledModel* drafter_model_;
  SimpleSignature signature_;

  // The names of the inputs that read the base model's KV cache.
  std::vector<absl::string_view> kv_cache_input_names_;

  // The buffers of the runs, by tensor name. The names are the signature's.
  absl::flat_hash_map<absl::string_view, TensorBuffer> input_buffers_;
  absl::flat_hash_map<absl::string_view, TensorBuffer> output_buffers_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_MTP_DRAFTER_SIGNATURE_RUNNER_H_
