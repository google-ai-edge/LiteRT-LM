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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_DRAFTER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_DRAFTER_H_

#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/random_state.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/sampler_params.pb.h"

namespace litert::lm::nvidia {

// Statistics of the last successful `SpeculativeDrafter::Draft()` call.
struct SpeculativeRoundStats {
  // Number of draft steps (gamma).
  int drafted_tokens = 0;

  // Number of drafted tokens accepted by the verifier.
  int accepted_tokens = 0;

  // Number of tokens emitted: `accepted_tokens` plus the bonus token.
  int emitted_tokens = 0;

  // Of `accepted_tokens`, the drafts accepted only because of lenience (see
  // `SpeculativeDrafter::SetLenience()`).
  int lenient_accepted_tokens = 0;

  // Wall time spent in drafting (including any drafter priming/injection work
  // within the round).
  absl::Duration drafting_time;

  // Wall time of the verify pass.
  absl::Duration verify_time;
};

// Common interface for speculative decoding drafters used by
// `LlmLiteRtCompiledModelExecutorBase`.
//
// Lifecycle contract:
//  1. Prefill observation: `OnPrefill()` is called after a base-model prefill
//     pass completes submission. Because prefill may run asynchronously,
//     implementations MUST only `Duplicate()` buffer handles in `OnPrefill()`
//     and defer locking/reading their contents until `Prime()` or `Draft()`.
//     Drafters loaded lazily after prefill will not see `OnPrefill()` for the
//     already-prefilled prompt and MUST still function via `Prime()`.
//  2. Priming: Before the first `Draft()` round after prefill, `Reset()`, a
//     context switch, step rewind, or any plain decode step, the executor runs
//     a plain decode step and calls `Prime()` with its output buffers.
//  3. Speculative rounds: `Draft()` proposes draft tokens, verifies them
//     against the target model, leaves `state` rolled back to the accepted
//     prefix, and returns `[1, accepted_tokens + 1]` (accepted drafts followed
//     by the verifier's bonus token). Consecutive `Draft()` rounds may run
//     without re-priming until a non-speculative step or `Reset()` occurs.
//  4. Reset: `Reset()` invalidates all drafter-owned state (cached prefill
//     handles, priming state, and drafter KV caches). After `Reset()`, the
//     caller must call `Prime()` before the next `Draft()`.
class SpeculativeDrafter {
 public:
  virtual ~SpeculativeDrafter() = default;

  // Observes the outputs of a base-model prefill pass so stateful drafters can
  // cache prompt-tail hidden states or features without re-running the base
  // model. `prefill_output_buffers` may still have pending async GPU work;
  // implementations must only `Duplicate()` handles here and lock them later.
  //
  // `row_tokens[i]` is the token fed into row `i` of the prefill pass at step
  // position `start_step + i` (entries may be negative multimodal sentinel IDs
  // such as image/audio placeholders). `next_token` is the token immediately
  // following `row_tokens.back()` (i.e., the pending token that will be fed to
  // the next decode/priming pass at `start_step + row_tokens.size()`).
  // Default implementation is a no-op.
  virtual absl::Status OnPrefill(
      const absl::flat_hash_map<absl::string_view, TensorBuffer>&
          prefill_output_buffers,
      int start_step, absl::Span<const int> row_tokens, int next_token) {
    return absl::OkStatus();
  }

  // Primes the drafter from the output buffers of a plain decode step before
  // the first speculative `Draft()` round after prefill, `Reset()`, or a
  // non-speculative step. `position` is the step index of the token to verify
  // next (so the priming decode output corresponds to `position - 1`), and
  // `token_id` is the token sampled from that priming decode step.
  virtual absl::Status Prime(
      int position, int token_id,
      const absl::flat_hash_map<absl::string_view, TensorBuffer>&
          decode_output_buffers) = 0;

  // Runs one speculative draft + verify round starting at `position` with
  // pending input token `token_id`. Must leave `state` rolled back to the
  // accepted prefix (pending token + accepted drafts) and return emitted
  // tokens of shape `[batch_size, accepted_tokens + 1]`.
  // `preceding_tokens` carries preceding token IDs needed by windowed
  // per-layer embedding lookups during verification (empty if not needed).
  virtual absl::StatusOr<std::vector<std::vector<int>>> Draft(
      int position, int token_id, StateInterface& state,
      RandomState* absl_nullable random_state,
      ConstrainedDecoder* absl_nullable constrained_decoder,
      absl::Span<const int> preceding_tokens) = 0;

  // Clears any drafter-owned internal state (cached prefill outputs, priming
  // state, or drafter KV caches). After `Reset()`, callers must call `Prime()`
  // before the next `Draft()`. Default implementation is a no-op.
  virtual void Reset() {}

  // Reconfigures the verifier sampler to match `sampler_params`.
  virtual absl::Status UpdateVerifierSamplerConfig(
      const proto::SamplerParameters& sampler_params) = 0;

  // Sets the lenience factor c in [0, 1] of the acceptance test. The default
  // `c = 0.0f` is exact/lossless; `c > 0.0f` enables opt-in lossy acceptance.
  virtual absl::Status SetLenience(float lenience) = 0;
  virtual float lenience() const = 0;

  // Returns the number of tokens drafted per round (gamma).
  virtual int num_draft_steps() const = 0;

  // Returns the number of KV cache positions consumed by one verify pass
  // (including any padding rows when `num_draft_steps() < verify_width - 1`).
  // The executor reserves at least `max_round_tokens()` entries (plus 1 when
  // unprimed) before running a speculative round so verify passes never write
  // past the end of the context window.
  virtual int max_round_tokens() const { return num_draft_steps() + 1; }

  // Returns statistics from the most recent successful `Draft()` round.
  virtual const SpeculativeRoundStats& last_round_stats() const = 0;

  // Sets the factory of LiteRT run options for drafter model runs (not owned).
  virtual void SetRunOptionsFactory(
      const RunOptionsFactory* absl_nullable run_options_factory) = 0;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SPECULATIVE_DRAFTER_H_
