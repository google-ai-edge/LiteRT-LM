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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_MTP_DRAFT_PROPOSER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_MTP_DRAFT_PROPOSER_H_

#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/run_options.h"
#include "runtime/proto/executor_metadata.pb.h"

namespace litert::lm {

// What a speculative round hands to the drafter model.
struct MtpDraftRequest {
  // The pending token and its position.
  int position = 0;
  int pending_token = 0;

  // The base model's activation of the row that sampled the pending token:
  // row `activations_row` of `activations` ([1, rows, hidden_size], float32),
  // an output of the decode step or of the verify pass that sampled it.
  TensorBuffer& activations;
  int activations_row = 0;

  // The base model's state. The drafter reads the KV cache tensors that its
  // signature names from it.
  const LitertState& state;

  // With a constraint, its states along the draft: each drafted token is
  // sampled under its mask and appended. Null without a constraint.
  DraftConstraintStates* absl_nullable constraint_states = nullptr;

  // The factory of the LiteRT options of the drafter runs, or null to use the
  // compile-time options.
  const RunOptionsFactory* absl_nullable run_options_factory = nullptr;
};

// Drafts the tokens of a speculative round with an MTP drafter model. There is
// one proposer per kind of drafter model, which knows the signatures, inputs
// and outputs of that kind. The round around the drafts (the verify pass,
// acceptance, statistics) is `LlmLiteRtMtpDrafter`'s.
class MtpDraftProposer {
 public:
  virtual ~MtpDraftProposer() = default;

  // The number of tokens drafted per round (γ): at least 1, and at most
  // `verify_width - 1`, the drafts that a verify pass has room for.
  virtual int num_drafts() const = 0;

  // Drafts `num_drafts()` tokens after the pending token of `request`.
  virtual absl::StatusOr<std::vector<int>> Propose(
      const MtpDraftRequest& request) = 0;
};

// What a proposer is created from.
struct MtpDraftProposerParams {
  Environment& env;

  // The compiled drafter model, which must outlive the proposer.
  CompiledModel& drafter_model;

  const LlmExecutorSettings& executor_settings;

  // Looks up the embeddings of the tokens that the drafter takes. It must
  // outlive the proposer.
  EmbeddingLookupManager& embedding_manager;

  // The attention mask settings of the base model. May be null.
  const proto::ExecutorMetadata* absl_nullable executor_metadata = nullptr;

  // The number of tokens of the verify pass, which is 2 or more: the pending
  // token and the drafts.
  int verify_width = 0;

  // The vocabulary size of the base model, which the drafter must share.
  int vocab_size = 0;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_MTP_DRAFT_PROPOSER_H_
