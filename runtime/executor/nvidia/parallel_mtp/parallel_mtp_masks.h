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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PARALLEL_MTP_PARALLEL_MTP_MASKS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PARALLEL_MTP_PARALLEL_MTP_MASKS_H_

#include <cstdint>
#include <optional>
#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

// The positions and the attention masks of one pass of a parallel MTP
// drafter, and the number of tokens it drafts. Plain arithmetic on spans: no
// model, no tensor buffers.
//
// A parallel MTP drafter drafts all the tokens of a round in one pass. The
// pass has a fixed number of slots, one per drafted token. Slot 0 stands at
// the position of the pending token (the last token of the context, which the
// base model has not processed yet), slot i at the position i after it, and
// row i of the outputs predicts the token after slot i. The keys that a slot
// attends to are the base model's KV cache followed by the slots themselves,
// so every mask has the columns [context | slots]:
//   - the global mask over a linear cache, whose column c holds position c;
//   - the local mask, if the model has one, over a ring cache, whose slot
//     holds the latest position that is congruent to it modulo the ring size.
// The base model's cache holds the positions before the pending token. What
// it holds at later positions (the entries of drafts that a verify pass
// rejected) is never visible.
namespace litert::lm::nvidia {

// The dimensions of a drafter's masks, as its signature declares them.
struct ParallelMtpGeometry {
  // The number of slots of a pass.
  int slot_size = 0;

  // The number of context columns of the global mask: the size of the base
  // model's linear KV cache.
  int global_context = 0;

  // The number of context columns of the local mask: the size of the base
  // model's ring KV cache. 0 for a model without a local mask.
  int local_ring = 0;

  // The number of positions, its own included, that a position attends to in
  // the local mask. 0 for a model without a local mask.
  int sliding_window = 0;
};

// What a drafter's export decides and its signature does not show: how the
// slots see each other, where the local window is anchored, where slot 0
// stands, and what the slots after the drafted ones get. The default is the
// convention that the drafter runs with: every slot attends to all the
// drafted slots, and to the context of the local window of slot 0. The other
// values are for bringing up a model whose drafts are rarely accepted with
// it. `kCausal` slots with a `kQueryRelative` window are the convention of a
// prefill pass of the base model over the slots.
struct ParallelMtpMaskConvention {
  // Which slots j a slot i attends to.
  enum class DraftVisibility {
    // The slots up to itself: j <= i.
    kCausal,
    // All the slots.
    kBidirectional,
    // Itself only: j == i.
    kSelfOnly,
  };

  // What the sliding window of the local mask is measured from.
  enum class LocalWindow {
    // From the slot's own position: slot i attends to the positions of the
    // window that ends at it, in the context and among the slots.
    kQueryRelative,
    // From the position of slot 0, for every slot: the context of the window
    // that ends there, and the slots as `DraftVisibility` says.
    kAnchorRelative,
  };

  // What the slots get that draft no token, when a round drafts fewer tokens
  // than the pass has slots.
  enum class UnusedSlots {
    // Position 0 and no attention, like the padding rows of a prefill pass.
    kMasked,
    // What they would get if the round drafted a token with them.
    kFilled,
  };

  DraftVisibility draft_visibility = DraftVisibility::kBidirectional;
  LocalWindow local_window = LocalWindow::kAnchorRelative;

  // The position of slot 0, relative to the pending token's.
  int position_offset = 0;

  UnusedSlots unused_slots = UnusedSlots::kMasked;

  friend bool operator==(const ParallelMtpMaskConvention&,
                         const ParallelMtpMaskConvention&) = default;
};

// Fills the inputs of the pass that drafts `num_drafts` tokens after the
// pending token at `position`:
//   - `input_pos [slot_size]`, the position of every slot;
//   - `mask [slot_size, global_context + slot_size]`, row-major: the global
//     mask, true where the slot of the row attends to the column;
//   - `local_mask [slot_size, local_ring + slot_size]`, likewise; empty for a
//     geometry without a local ring.
// Every element is written.
//
// With the default convention, for the slots i, j < num_drafts:
//   input_pos[i]                 = position + i
//   mask[i][c]                   = c < position
//   mask[i][global_context + j]  = true
//   local_mask[i][c]             = the ring slot c holds a position y with
//                                  0 <= y < position that is in the window of
//                                  slot 0: y > position - sliding_window
//   local_mask[i][local_ring + j] = true
// and position 0 and no attention for the slots from `num_drafts` on, which
// no slot attends to either.
//
// With causal slots and a query-relative window (see the convention), in
// place of the above:
//   mask[i][global_context + j]  = j <= i
//   local_mask[i][c]             = ... in the window of slot i:
//                                  y > input_pos[i] - sliding_window
//   local_mask[i][local_ring + j] = j <= i and i - j < sliding_window
//
// Returns InvalidArgument, with nothing written, unless
//   - the geometry has a slot, a global context column and no negative size
//     or window,
//   - 1 <= position <= global_context,
//   - 1 <= num_drafts <= slot_size,
//   - the spans have exactly the sizes above, and
//   - the positions of the slots fit their element type.
absl::Status FillParallelMtpInputs(const ParallelMtpGeometry& geometry,
                                   const ParallelMtpMaskConvention& convention,
                                   int position, int num_drafts,
                                   absl::Span<int32_t> input_pos,
                                   absl::Span<bool> mask,
                                   absl::Span<bool> local_mask);

// Parses a convention from a comma-separated list of settings, each of which
// replaces a field of the default convention:
//   draft=causal|bidirectional|self
//   window=query|anchor
//   pos=<integer>
//   unused=masked|filled
// in any order, e.g. "window=anchor,pos=-1". The empty string is the default
// convention. Returns InvalidArgument for an unknown setting or value, and for
// a setting that is given twice.
absl::StatusOr<ParallelMtpMaskConvention> ParseParallelMtpMaskConvention(
    absl::string_view text);

// Returns `convention` as `ParseParallelMtpMaskConvention()` reads it, with
// all four settings.
std::string FormatParallelMtpMaskConvention(
    const ParallelMtpMaskConvention& convention);

// Returns the number of tokens that a round drafts: `requested` if set, else
// the most that a round can draft, which is the number of draft tokens that a
// verify pass of `verify_width` tokens takes after the pending token, and no
// more than the drafter has slots.
// Returns InvalidArgument for a request below 1, and FailedPrecondition for
// one above that maximum (a request is never clamped) or when the maximum is
// below 1.
absl::StatusOr<int> ResolveDraftSteps(std::optional<int> requested,
                                      int verify_width, int slot_size);

// Returns the number of tokens to draft in the round that starts with the
// pending token at `position`: `num_drafts`, or 0 for a round whose verify
// pass of `verify_width` rows would run over the end of the local ring of
// `local_ring` slots, if `ring_wrap_guard` asks to keep such passes from the
// model. Always `num_drafts` without a local ring (`local_ring` 0).
int MaxParallelMtpDraftsAt(int position, int num_drafts, int verify_width,
                           int local_ring, bool ring_wrap_guard);

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PARALLEL_MTP_PARALLEL_MTP_MASKS_H_
