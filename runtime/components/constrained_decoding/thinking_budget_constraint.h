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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_CONSTRAINED_DECODING_THINKING_BUDGET_CONSTRAINT_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_CONSTRAINED_DECODING_THINKING_BUDGET_CONSTRAINT_H_

#include <memory>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "runtime/components/constrained_decoding/bitmap.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/logit_mask.h"

namespace litert::lm {

// A constraint that enforces a thinking token budget limit during generation.
//
// It wraps an optional user-defined constraint (`user_constraint`) using the
// decorator pattern, forwarding constraint logic to it. When the budget of
// thinking tokens is reached, it overrides the allowed token list to force the
// generation of the thinking end-delimiters (`end_token_ids`, such as
// `<channel|>`), after which it transitions control back to the wrapped
// constraint for content generation.
//
// Before thinking starts, the mask is the wrapped constraint's mask plus
// `start_token_ids[0]`. Once `start_token_ids[0]` is sampled, the rest of the
// start sequence is forced, so `start_token_ids[0]` must only ever begin the
// thinking channel.
//
// Note: For models where the start-of-thought token is prefilled (part of the
// prompt) instead of decoded, we can set `start_token_ids` to an empty vector.
// This will bypass the start-token matching phase and treat the model as being
// in the thinking phase from the beginning of generation.
class ThinkingBudgetConstraint : public Constraint {
 public:
  // State variables for tracking the thinking progress of a single sequence.
  struct ThinkingState : public Constraint::State {
    // Number of thinking tokens generated so far in the current thinking phase.
    int thinking_token_count = 0;

    // Whether the generation is currently in the thinking phase.
    bool in_thinking = false;

    // Index of the forced end delimiter token we are currently generating,
    // or -1 if we are not currently forcing the end of the thinking channel.
    int forced_end_token_index = -1;

    // Current match progress of the end delimiters generated naturally by the
    // model.
    int natural_end_match_index = 0;

    // Current match progress of `empty_body_end_token_ids_` at the very start
    // of a thinking phase (e.g. `</think>` immediately after `<think>\n` when
    // `end_token_ids_` is `\n</think>`), or -1 once a non-matching thought
    // token is generated or no empty-body end sequence is configured.
    int empty_body_end_match_index = 0;

    // Index of the start delimiter token we are currently matching,
    // or -1 if we are not matching or have finished matching.
    int matching_start_index = 0;

    // The state of the wrapped user constraint. Set on step 0 and during the
    // content phase; null while matching later start tokens and while
    // thinking. A skipped thinking phase advances the step 0 state.
    std::unique_ptr<Constraint::State> user_state = nullptr;
  };

  // `budget` is the maximum number of thinking tokens allowed. A value of 0
  // forces `end_token_ids` as soon as thinking starts, and a negative value
  // means unlimited.
  // `empty_body_end_token_ids`, when non-empty, is an alternative end sequence
  // accepted only at the very start of the thinking phase (e.g. `</think>`
  // right after `<think>\n` when `end_token_ids` is `\n</think>`).
  ThinkingBudgetConstraint(Constraint* absl_nullable user_constraint,
                           int budget, std::vector<int> start_token_ids,
                           std::vector<int> end_token_ids, int vocab_size,
                           std::vector<int> empty_body_end_token_ids = {})
      : user_constraint_(user_constraint),
        budget_(budget),
        start_token_ids_(std::move(start_token_ids)),
        end_token_ids_(std::move(end_token_ids)),
        empty_body_end_token_ids_(std::move(empty_body_end_token_ids)),
        vocab_size_(vocab_size) {}

  std::unique_ptr<Constraint::State> Start() const override;

  bool IsEnded(const Constraint::State& state) const override;

  int GetVocabularySize() const override { return vocab_size_; }

  absl::StatusOr<std::unique_ptr<Constraint::State>> ComputeNext(
      const Constraint::State& state, int token) const override;

  absl::StatusOr<std::unique_ptr<LogitMask>> ComputeMask(
      const Constraint::State& state) const override;

  absl::StatusOr<std::unique_ptr<Bitmap>> ComputeBitmap(
      const Constraint::State& state) const override;

 private:
  void ProcessForcedEnd(ThinkingState& state, int token) const;
  bool ProcessStartMatching(ThinkingState& state, int token) const;
  void ProcessNaturalEnd(ThinkingState& state, int& natural_end_match_index,
                         int token) const;
  void CheckBudget(ThinkingState& state) const;

  Constraint* absl_nullable user_constraint_;
  const int budget_;
  const std::vector<int> start_token_ids_;
  const std::vector<int> end_token_ids_;
  const std::vector<int> empty_body_end_token_ids_;
  const int vocab_size_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_CONSTRAINED_DECODING_THINKING_BUDGET_CONSTRAINT_H_
