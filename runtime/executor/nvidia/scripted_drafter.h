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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SCRIPTED_DRAFTER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SCRIPTED_DRAFTER_H_

#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/nvidia/speculative_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/status_macros.h"

namespace litert::lm::nvidia {

// A drafter for tests of the executor that hosts one. It has no drafter model:
// a test's script gives the draft tokens of each round, right or wrong as the
// test wants them. The drafts are verified for real, with one pass of the base
// model's `verify` signature, like the drafters of models do. It records the
// calls it gets in a log that the test owns.
//
// For base models that keep all their state in position-indexed KV caches,
// which need no rollback of rejected rows.
class ScriptedDrafter : public SpeculativeDrafter {
 public:
  // Returns the `num_drafts` draft tokens of the round that verifies the
  // pending token `token_id` at `position`.
  using Script = std::function<std::vector<int>(int position, int token_id,
                                                int num_drafts)>;

  struct PrefillCall {
    int start_step = 0;
    std::vector<int> row_tokens;
    int next_token = 0;
    std::vector<std::string> output_names;
  };
  struct PrimeCall {
    int position = 0;
    int token_id = 0;
    std::vector<std::string> output_names;
  };
  struct DraftCall {
    int position = 0;
    int token_id = 0;
    std::vector<int> preceding_tokens;
  };

  // The calls that a drafter got, and what a test wants of its next calls.
  struct Log {
    std::vector<PrefillCall> prefills;
    std::vector<PrimeCall> primes;
    std::vector<DraftCall> drafts;
    std::vector<proto::SamplerParameters> sampler_configs;
    int num_resets = 0;
    // If set, the next `Draft()` fails with it before it does anything.
    std::optional<absl::Status> next_draft_error;
    // Reported as the drafting and verify durations of each successful round.
    absl::Duration round_drafting_time;
    absl::Duration round_verify_time;
  };

  // Creates the drafter for the base model of `host`. `log` must outlive it.
  static absl::StatusOr<std::unique_ptr<ScriptedDrafter>> Create(
      const SpeculativeDrafterHost& host, Script script, Log* log) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<LlmLiteRtVerifier> verifier,
        LlmLiteRtVerifier::Create(
            host.env, host.base_model, "verify", host.executor_settings,
            host.embedding_lookup, host.per_layer_embedding_lookup,
            host.executor_metadata, host.make_verify_pass_runner()));
    return absl::WrapUnique(new ScriptedDrafter(
        host.base_model, std::move(verifier), std::move(script), log));
  }

  absl::Status OnPrefill(
      const absl::flat_hash_map<absl::string_view, TensorBuffer>&
          prefill_output_buffers,
      int start_step, absl::Span<const int> row_tokens,
      int next_token) override {
    log_->prefills.push_back(PrefillCall{
        .start_step = start_step,
        .row_tokens = std::vector<int>(row_tokens.begin(), row_tokens.end()),
        .next_token = next_token,
        .output_names = Names(prefill_output_buffers)});
    return absl::OkStatus();
  }

  absl::Status Prime(int position, int token_id,
                     const absl::flat_hash_map<absl::string_view, TensorBuffer>&
                         decode_output_buffers) override {
    log_->primes.push_back(
        PrimeCall{.position = position,
                  .token_id = token_id,
                  .output_names = Names(decode_output_buffers)});
    return absl::OkStatus();
  }

  absl::StatusOr<std::vector<std::vector<int>>> Draft(
      int position, int token_id, StateInterface& state,
      RandomState* absl_nullable random_state,
      ConstrainedDecoder* absl_nullable constrained_decoder,
      absl::Span<const int> preceding_tokens) override {
    if (log_->next_draft_error.has_value()) {
      const absl::Status error = *log_->next_draft_error;
      log_->next_draft_error.reset();
      return error;
    }
    log_->drafts.push_back(
        DraftCall{.position = position,
                  .token_id = token_id,
                  .preceding_tokens = std::vector<int>(
                      preceding_tokens.begin(), preceding_tokens.end())});
    std::optional<LlmLiteRtVerifier::Lenience> lenience;
    if (lenience_ > 0.0f) {
      RET_CHECK(random_state != nullptr);
      lenience.emplace(LlmLiteRtVerifier::Lenience{
          lenience_, random_state->drafter_lenience});
    }
    auto* litert_state = dynamic_cast<LitertState*>(&state);
    RET_CHECK(litert_state != nullptr);
    LITERT_ASSIGN_OR_RETURN(
        auto raw_state_buffers,
        litert_state->GetStateBuffers(base_model_, verifier_->signature_key()));
    LitertState::StateBuffers state_buffers =
        OwnStateBufferKeys(std::move(raw_state_buffers));

    const std::vector<int> drafts =
        script_(position, token_id, num_draft_steps());
    RET_CHECK_LE(static_cast<int>(drafts.size()), num_draft_steps());

    // As a decode step, the round starts by feeding the pending token to the
    // decoder's state.
    std::optional<DraftConstraintStates> constraint_states;
    if (constrained_decoder != nullptr) {
      const Constraint& constraint = *constrained_decoder->GetConstraint();
      ABSL_ASSIGN_OR_RETURN(const Constraint::State* decoder_state,
                            constrained_decoder->GetState(0));
      ABSL_ASSIGN_OR_RETURN(
          std::unique_ptr<Constraint::State> start,
          AdvanceConstraintState(constraint, *decoder_state, token_id));
      constraint_states.emplace(constraint, std::move(start));
    }
    ABSL_ASSIGN_OR_RETURN(
        VerifyPassResult pass,
        verifier_->Verify(
            position, token_id, drafts, state_buffers,
            constraint_states.has_value() ? &*constraint_states : nullptr,
            random_state != nullptr ? &random_state->sampling : nullptr,
            lenience));
    litert_state->CommitRun();
    RET_CHECK(pass.outcome.next_token.has_value());
    if (constrained_decoder != nullptr) {
      ABSL_RETURN_IF_ERROR(
          constrained_decoder->SetState(0, std::move(pass.constraint_state)));
    }

    const int num_accepted = pass.outcome.num_accepted;
    std::vector<int> tokens(drafts.begin(), drafts.begin() + num_accepted);
    tokens.push_back(*pass.outcome.next_token);
    last_round_stats_ = SpeculativeRoundStats{
        .drafted_tokens = static_cast<int>(drafts.size()),
        .accepted_tokens = num_accepted,
        .emitted_tokens = num_accepted + 1,
        .lenient_accepted_tokens = pass.outcome.num_lenient_accepted,
        .drafting_time = log_->round_drafting_time,
        .verify_time = log_->round_verify_time};
    return std::vector<std::vector<int>>{std::move(tokens)};
  }

  void Reset() override { ++log_->num_resets; }

  absl::Status UpdateVerifierSamplerConfig(
      const proto::SamplerParameters& sampler_params) override {
    log_->sampler_configs.push_back(sampler_params);
    return verifier_->UpdateSamplerConfig(sampler_params);
  }

  absl::Status SetLenience(float lenience) override {
    lenience_ = lenience;
    return absl::OkStatus();
  }
  float lenience() const override { return lenience_; }

  // A round drafts as many tokens as its verify pass takes after the pending
  // token.
  int num_draft_steps() const override { return verifier_->width() - 1; }

  const SpeculativeRoundStats& last_round_stats() const override {
    return last_round_stats_;
  }

  void SetRunOptionsFactory(
      const RunOptionsFactory* absl_nullable /*run_options_factory*/) override {
  }

 private:
  ScriptedDrafter(CompiledModel& base_model,
                  std::unique_ptr<LlmLiteRtVerifier> verifier, Script script,
                  Log* log)
      : base_model_(base_model),
        verifier_(std::move(verifier)),
        script_(std::move(script)),
        log_(log) {}

  static std::vector<std::string> Names(
      const absl::flat_hash_map<absl::string_view, TensorBuffer>& buffers) {
    std::vector<std::string> names;
    for (const auto& [name, buffer] : buffers) {
      names.emplace_back(name);
    }
    return names;
  }

  // `LlmLiteRtVerifier` keeps the `string_view` keys of the last `StateBuffers`
  // in maps that live across passes, while `LitertState::GetStateBuffers()`
  // returns views into the state object itself. A host-memory context restore
  // swaps that state object and frees its strings, so re-key the maps with
  // names owned here.
  absl::string_view InternStateName(absl::string_view name) {
    auto it = state_names_.find(name);
    if (it == state_names_.end()) {
      it = state_names_.emplace(name).first;
    }
    return *it;
  }

  LitertState::StateBuffers OwnStateBufferKeys(
      LitertState::StateBuffers buffers) {
    LitertState::StateBuffers owned;
    owned.input_buffers.reserve(buffers.input_buffers.size());
    for (auto& [name, buffer] : buffers.input_buffers) {
      owned.input_buffers.emplace(InternStateName(name), std::move(buffer));
    }
    owned.output_buffers.reserve(buffers.output_buffers.size());
    for (auto& [name, buffer] : buffers.output_buffers) {
      owned.output_buffers.emplace(InternStateName(name), std::move(buffer));
    }
    return owned;
  }

  CompiledModel& base_model_;
  // Declared before `verifier_` so the interned state buffer names outlive
  // the `string_view` keys that `verifier_` retains across passes.
  std::set<std::string, std::less<>> state_names_;
  std::unique_ptr<LlmLiteRtVerifier> verifier_;
  Script script_;
  Log* log_;
  float lenience_ = 0.0f;
  SpeculativeRoundStats last_round_stats_;
};

// The kind of the scripted drafters of `script`, which log into `log`.
inline SpeculativeDrafterKind ScriptedDrafterKind(
    ScriptedDrafter::Script script, ScriptedDrafter::Log* log) {
  return SpeculativeDrafterKind{
      .name = "scripted",
      .matches = [](ModelResources&) { return true; },
      .prepare_base_settings = nullptr,
      .create = [script = std::move(script),
                 log](const SpeculativeDrafterHost& host)
          -> absl::StatusOr<std::unique_ptr<SpeculativeDrafter>> {
        return ScriptedDrafter::Create(host, script, log);
      },
  };
}

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SCRIPTED_DRAFTER_H_
