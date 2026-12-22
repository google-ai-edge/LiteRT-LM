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

#include "runtime/executor/nvidia/parallel_mtp/parallel_mtp_masks.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::lm::nvidia {
namespace {

using DraftVisibility = ParallelMtpMaskConvention::DraftVisibility;
using LocalWindow = ParallelMtpMaskConvention::LocalWindow;
using UnusedSlots = ParallelMtpMaskConvention::UnusedSlots;

// Whether slot `i` attends to slot `j`.
bool SlotAttendsTo(DraftVisibility visibility, int i, int j) {
  switch (visibility) {
    case DraftVisibility::kCausal:
      return j <= i;
    case DraftVisibility::kBidirectional:
      return true;
    case DraftVisibility::kSelfOnly:
      return j == i;
  }
  return false;
}

absl::string_view ToString(DraftVisibility visibility) {
  switch (visibility) {
    case DraftVisibility::kCausal:
      return "causal";
    case DraftVisibility::kBidirectional:
      return "bidirectional";
    case DraftVisibility::kSelfOnly:
      return "self";
  }
  return "";
}

absl::string_view ToString(LocalWindow window) {
  switch (window) {
    case LocalWindow::kQueryRelative:
      return "query";
    case LocalWindow::kAnchorRelative:
      return "anchor";
  }
  return "";
}

absl::string_view ToString(UnusedSlots unused_slots) {
  switch (unused_slots) {
    case UnusedSlots::kMasked:
      return "masked";
    case UnusedSlots::kFilled:
      return "filled";
  }
  return "";
}

absl::Status UnknownValue(absl::string_view key, absl::string_view value,
                          absl::string_view known) {
  return absl::InvalidArgumentError(
      absl::StrCat("Unknown value '", value, "' of the mask convention ", key,
                   ": expected ", known, "."));
}

}  // namespace

absl::Status FillParallelMtpInputs(const ParallelMtpGeometry& geometry,
                                   const ParallelMtpMaskConvention& convention,
                                   int position, int num_drafts,
                                   absl::Span<int32_t> input_pos,
                                   absl::Span<bool> mask,
                                   absl::Span<bool> local_mask) {
  const int num_slots = geometry.slot_size;
  const int context = geometry.global_context;
  const int ring = geometry.local_ring;
  if (num_slots < 1 || context < 1 || ring < 0 || geometry.sliding_window < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid parallel MTP geometry: ", num_slots, " slots, ",
                     context, " global context columns, ", ring,
                     " local ring slots, a sliding window of ",
                     geometry.sliding_window, "."));
  }
  if (position < 1 || position > context) {
    return absl::InvalidArgumentError(
        absl::StrCat("The position of the pending token must be in [1, ",
                     context, "], got ", position, "."));
  }
  if (num_drafts < 1 || num_drafts > num_slots) {
    return absl::InvalidArgumentError(
        absl::StrCat("The number of draft tokens must be in [1, ", num_slots,
                     "], got ", num_drafts, "."));
  }
  const size_t mask_columns =
      static_cast<size_t>(context) + static_cast<size_t>(num_slots);
  const size_t local_columns =
      ring > 0 ? static_cast<size_t>(ring) + static_cast<size_t>(num_slots) : 0;
  if (input_pos.size() != static_cast<size_t>(num_slots) ||
      mask.size() != num_slots * mask_columns ||
      local_mask.size() != num_slots * local_columns) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The parallel MTP inputs must have ", num_slots, ", ",
        num_slots * mask_columns, " and ", num_slots * local_columns,
        " elements, got ", input_pos.size(), ", ", mask.size(), " and ",
        local_mask.size(), "."));
  }
  // The position of slot 0, and of the last slot.
  const int64_t first_query =
      static_cast<int64_t>(position) + convention.position_offset;
  if (first_query < std::numeric_limits<int32_t>::min() ||
      first_query + num_slots - 1 > std::numeric_limits<int32_t>::max()) {
    return absl::InvalidArgumentError(
        absl::StrCat("The position offset ", convention.position_offset,
                     " of the mask convention is out of range."));
  }

  // The slots that are filled as slots of draft tokens.
  const int num_rows =
      convention.unused_slots == UnusedSlots::kFilled ? num_slots : num_drafts;

  std::fill(input_pos.begin(), input_pos.end(), 0);
  for (int i = 0; i < num_rows; ++i) {
    input_pos[i] = static_cast<int32_t>(first_query + i);
  }

  std::fill(mask.begin(), mask.end(), false);
  for (int i = 0; i < num_rows; ++i) {
    bool* row = mask.data() + i * mask_columns;
    // The linear cache holds position c in its column c, and what the base
    // model processed are the positions before the pending token.
    std::fill_n(row, position, true);
    for (int j = 0; j < num_rows; ++j) {
      row[context + j] = SlotAttendsTo(convention.draft_visibility, i, j);
    }
  }

  if (ring == 0) {
    return absl::OkStatus();
  }
  std::fill(local_mask.begin(), local_mask.end(), false);
  const int64_t window = geometry.sliding_window;
  const int last_cached = position - 1;
  const bool query_relative =
      convention.local_window == LocalWindow::kQueryRelative;
  for (int i = 0; i < num_rows; ++i) {
    bool* row = local_mask.data() + i * local_columns;
    // The oldest position of the window of this row.
    const int64_t oldest =
        (query_relative ? first_query + i : first_query) - window + 1;
    for (int c = 0; c < ring; ++c) {
      // The ring slot c holds the latest processed position that is congruent
      // to c: `last_cached` minus its distance to c around the ring. Slots
      // that no processed position has reached yet give a negative one.
      const int distance = ((last_cached - c) % ring + ring) % ring;
      const int64_t held = static_cast<int64_t>(last_cached) - distance;
      row[c] = held >= 0 && held >= oldest;
    }
    for (int j = 0; j < num_rows; ++j) {
      bool attends = SlotAttendsTo(convention.draft_visibility, i, j);
      if (query_relative) {
        attends = attends && std::abs(i - j) < window;
      }
      row[ring + j] = attends;
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<ParallelMtpMaskConvention> ParseParallelMtpMaskConvention(
    absl::string_view text) {
  ParallelMtpMaskConvention convention;
  if (absl::StripAsciiWhitespace(text).empty()) {
    return convention;
  }
  bool has_draft = false;
  bool has_window = false;
  bool has_pos = false;
  bool has_unused = false;
  for (absl::string_view setting : absl::StrSplit(text, ',')) {
    setting = absl::StripAsciiWhitespace(setting);
    const size_t separator = setting.find('=');
    if (separator == absl::string_view::npos) {
      return absl::InvalidArgumentError(
          absl::StrCat("Mask convention setting '", setting,
                       "' is not of the form key=value."));
    }
    const absl::string_view key =
        absl::StripAsciiWhitespace(setting.substr(0, separator));
    const absl::string_view value =
        absl::StripAsciiWhitespace(setting.substr(separator + 1));
    bool* seen = nullptr;
    if (key == "draft") {
      seen = &has_draft;
      if (value == "causal") {
        convention.draft_visibility = DraftVisibility::kCausal;
      } else if (value == "bidirectional") {
        convention.draft_visibility = DraftVisibility::kBidirectional;
      } else if (value == "self") {
        convention.draft_visibility = DraftVisibility::kSelfOnly;
      } else {
        return UnknownValue(key, value, "causal, bidirectional or self");
      }
    } else if (key == "window") {
      seen = &has_window;
      if (value == "query") {
        convention.local_window = LocalWindow::kQueryRelative;
      } else if (value == "anchor") {
        convention.local_window = LocalWindow::kAnchorRelative;
      } else {
        return UnknownValue(key, value, "query or anchor");
      }
    } else if (key == "pos") {
      seen = &has_pos;
      if (!absl::SimpleAtoi(value, &convention.position_offset)) {
        return UnknownValue(key, value, "an integer");
      }
    } else if (key == "unused") {
      seen = &has_unused;
      if (value == "masked") {
        convention.unused_slots = UnusedSlots::kMasked;
      } else if (value == "filled") {
        convention.unused_slots = UnusedSlots::kFilled;
      } else {
        return UnknownValue(key, value, "masked or filled");
      }
    } else {
      return absl::InvalidArgumentError(
          absl::StrCat("Unknown mask convention setting '", key,
                       "': expected draft, window, pos or unused."));
    }
    if (*seen) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Mask convention setting '", key, "' is given more than once."));
    }
    *seen = true;
  }
  return convention;
}

std::string FormatParallelMtpMaskConvention(
    const ParallelMtpMaskConvention& convention) {
  return absl::StrCat("draft=", ToString(convention.draft_visibility),
                      ",window=", ToString(convention.local_window),
                      ",pos=", convention.position_offset,
                      ",unused=", ToString(convention.unused_slots));
}

absl::StatusOr<int> ResolveDraftSteps(std::optional<int> requested,
                                      int verify_width, int slot_size) {
  // A verify pass takes the pending token and one draft token per further
  // row; the drafter drafts one token per slot.
  const int max_steps = std::min(verify_width - 1, slot_size);
  if (requested.has_value() && *requested < 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The number of draft steps must be at least 1, got ", *requested, "."));
  }
  if (max_steps < 1) {
    return absl::FailedPreconditionError(absl::StrCat(
        "No token can be drafted with a verify pass of ", verify_width,
        " tokens and a drafter of ", slot_size, " slots."));
  }
  if (requested.has_value() && *requested > max_steps) {
    return absl::FailedPreconditionError(absl::StrCat(
        "The model drafts at most ", max_steps, " tokens per round, but ",
        *requested, " draft steps were requested."));
  }
  return requested.value_or(max_steps);
}

int MaxParallelMtpDraftsAt(int position, int num_drafts, int verify_width,
                           int local_ring, bool ring_wrap_guard) {
  if (!ring_wrap_guard || local_ring <= 0) {
    return num_drafts;
  }
  const int ring_slot = (position % local_ring + local_ring) % local_ring;
  return ring_slot + verify_width > local_ring ? 0 : num_drafts;
}

}  // namespace litert::lm::nvidia
