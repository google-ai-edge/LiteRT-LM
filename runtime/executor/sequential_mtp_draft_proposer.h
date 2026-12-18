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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_SEQUENTIAL_MTP_DRAFT_PROPOSER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_SEQUENTIAL_MTP_DRAFT_PROPOSER_H_

#include <memory>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/constrained_decoding/litert_logit_mask_runner.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/sampler.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/mtp_draft_proposer.h"
#include "runtime/executor/mtp_drafter_signature_runner.h"

namespace litert::lm {

// Drafts one token per run of the drafter model. A run takes the embedding of
// the previous token concatenated with an activation: the base model's for
// the first token, then the `projected_activations` of the run before.
class SequentialMtpDraftProposer : public MtpDraftProposer {
 public:
  // Creates the proposer for the first signature of `params.drafter_model`.
  // It drafts `params.verify_width - 1` tokens per round.
  static absl::StatusOr<std::unique_ptr<SequentialMtpDraftProposer>> Create(
      const MtpDraftProposerParams& params);

  int num_drafts() const override { return num_drafts_; }

  absl::StatusOr<std::vector<int>> Propose(
      const MtpDraftRequest& request) override;

 private:
  SequentialMtpDraftProposer(MtpDrafterSignatureRunner drafter,
                             EmbeddingLookupManager& embedding_manager,
                             std::unique_ptr<Sampler> sampler,
                             TensorBuffer id_tensor,
                             std::unique_ptr<LiteRtLogitMaskRunner> mask_runner,
                             ModelSignatures signatures,
                             AttentionMaskParams attn_params, int num_drafts)
      : drafter_(std::move(drafter)),
        embedding_manager_(embedding_manager),
        sampler_(std::move(sampler)),
        id_tensor_(std::move(id_tensor)),
        mask_runner_(std::move(mask_runner)),
        signatures_(std::move(signatures)),
        attn_params_(attn_params),
        num_drafts_(num_drafts) {}

  // Fills the position, attention mask and cache parameter inputs for the
  // runs of a round whose pending token is at `position`, and binds the KV
  // cache of `state`.
  absl::Status PrepareInputs(int position, const LitertState& state);

  // The buffers and runs of the drafter signature:
  //   - inputs: input_pos [1], mask [1, 1, 1, context], activations
  //     [1, 1, 2 * hidden_size], and the KV cache of the base model.
  //   - outputs: logits [1, 1, vocab_size], projected_activations
  //     [1, 1, hidden_size].
  MtpDrafterSignatureRunner drafter_;

  EmbeddingLookupManager& embedding_manager_;

  // Greedy sampler with batch size 1, and the tensor that it samples into.
  std::unique_ptr<Sampler> sampler_;
  TensorBuffer id_tensor_;

  // Applies the masks of a constraint to the logits.
  std::unique_ptr<LiteRtLogitMaskRunner> mask_runner_;

  // The names of the position, attention mask and cache parameter inputs.
  ModelSignatures signatures_;
  AttentionMaskParams attn_params_;

  const int num_drafts_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_SEQUENTIAL_MTP_DRAFT_PROPOSER_H_
