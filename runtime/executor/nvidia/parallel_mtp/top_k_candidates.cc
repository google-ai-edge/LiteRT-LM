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

#include "runtime/executor/nvidia/parallel_mtp/top_k_candidates.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/cc/internal/litert_shared_library.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/vendors/nvidia/dispatch/topk_candidates_c_api.h"  // from @litert
#include "runtime/executor/nvidia_mtp_drafter_support.h"
#include "runtime/util/status_macros.h"

namespace litert::lm::nvidia {

int HostTopK(absl::Span<const float> row, int k, absl::Span<int32_t> ids,
             absl::Span<float> values) {
  if (k < 1 || ids.size() < static_cast<size_t>(k) ||
      values.size() < static_cast<size_t>(k)) {
    return 0;
  }
  // Whether the value at index `a` comes before the one at index `b`.
  const auto before = [row](int32_t a, int32_t b) {
    return row[a] > row[b] || (row[a] == row[b] && a < b);
  };
  // `ids[0, count)` is a heap of the selected indices with the last of them
  // in the order at its top: the one that a value before it replaces.
  int count = 0;
  const int32_t num_values = static_cast<int32_t>(row.size());
  for (int32_t index = 0; index < num_values; ++index) {
    if (std::isnan(row[index])) {
      continue;
    }
    if (count < k) {
      ids[count++] = index;
      std::push_heap(ids.begin(), ids.begin() + count, before);
    } else if (before(index, ids[0])) {
      std::pop_heap(ids.begin(), ids.begin() + k, before);
      ids[k - 1] = index;
      std::push_heap(ids.begin(), ids.begin() + k, before);
    }
  }
  std::sort(ids.begin(), ids.begin() + count, before);
  int num_finite = 0;
  for (int i = 0; i < count; ++i) {
    values[i] = row[ids[i]];
    if (std::isfinite(values[i])) {
      ++num_finite;
    }
  }
  for (int i = count; i < k; ++i) {
    ids[i] = -1;
    values[i] = -std::numeric_limits<float>::infinity();
  }
  return num_finite;
}

int KeepFiniteCandidates(absl::Span<int32_t> ids, absl::Span<float> values) {
  const size_t num_slots = std::min(ids.size(), values.size());
  size_t num_finite = 0;
  for (size_t i = 0; i < num_slots; ++i) {
    if (!std::isfinite(values[i])) {
      continue;
    }
    // Slot i is read before it is written: num_finite <= i.
    const int32_t id = ids[i];
    const float value = values[i];
    ids[num_finite] = id;
    values[num_finite] = value;
    ++num_finite;
  }
  if (num_finite == 0) {
    return 0;
  }
  for (size_t i = num_finite; i < num_slots; ++i) {
    ids[i] = ids[0];
    values[i] = values[0];
  }
  return static_cast<int>(num_finite);
}

absl::StatusOr<std::unique_ptr<NvidiaTopKCandidates>>
NvidiaTopKCandidates::Create(const Api& api,
                             std::optional<SharedLibrary> library) {
  if (api.max_k == nullptr || api.create == nullptr || api.destroy == nullptr ||
      api.select == nullptr) {
    return absl::InvalidArgumentError(
        "The top-k candidate selection needs all four of its functions.");
  }
  const int max_k = static_cast<int>(api.max_k());
  LiteRtDispatchNvidiaTopKCandidates selector = nullptr;
  if (const LiteRtStatus status = api.create(&selector);
      status != kLiteRtStatusOk) {
    return absl::InternalError(absl::StrCat(
        "NVIDIA top-k candidate selection: no selector was created (status ",
        static_cast<int>(status), ")."));
  }
  if (selector == nullptr) {
    return absl::InternalError(
        "NVIDIA top-k candidate selection returned a null selector.");
  }
  return absl::WrapUnique(
      new NvidiaTopKCandidates(std::move(library), api, selector, max_k));
}

absl::StatusOr<std::unique_ptr<NvidiaTopKCandidates>>
NvidiaTopKCandidates::CreateFromLoadedLibrary(const Environment& env) {
  ABSL_ASSIGN_OR_RETURN(std::optional<SharedLibrary> library,
                        LoadedDispatchLibrary(env));
  if (!library.has_value()) {
    return nullptr;
  }
  auto max_k = library->LookupSymbol<decltype(Api::max_k)>(
      "LiteRtDispatchNvidiaTopKCandidatesMaxK");
  auto create = library->LookupSymbol<decltype(Api::create)>(
      "LiteRtDispatchNvidiaTopKCandidatesCreate");
  auto destroy = library->LookupSymbol<decltype(Api::destroy)>(
      "LiteRtDispatchNvidiaTopKCandidatesDestroy");
  auto select = library->LookupSymbol<decltype(Api::select)>(
      "LiteRtDispatchNvidiaTopKCandidatesSelect");
  if (!max_k.HasValue() || !create.HasValue() || !destroy.HasValue() ||
      !select.HasValue()) {
    return nullptr;
  }
  return Create(Api{.max_k = max_k.Value(),
                    .create = create.Value(),
                    .destroy = destroy.Value(),
                    .select = select.Value()},
                std::move(library));
}

NvidiaTopKCandidates::~NvidiaTopKCandidates() { api_.destroy(selector_); }

absl::StatusOr<bool> NvidiaTopKCandidates::Select(
    const TensorBuffer& logits, int rows, int vocab_size, int k,
    absl::Span<int32_t> ids, absl::Span<float> values,
    absl::Span<int32_t> row_flags) {
  if (rows < 1 || vocab_size < 1 || k < 1 || k > vocab_size || k > max_k_) {
    return absl::InvalidArgumentError(absl::StrCat(
        "NVIDIA top-k candidate selection takes k in [1, ",
        std::min(vocab_size, max_k_), "] and at least one row, got k ", k,
        " and ", rows, " rows."));
  }
  const size_t num_slots = static_cast<size_t>(rows) * static_cast<size_t>(k);
  if (ids.size() != num_slots || values.size() != num_slots ||
      row_flags.size() != static_cast<size_t>(rows)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "NVIDIA top-k candidate selection of ", rows, " rows needs ", num_slots,
        " candidate slots and ", rows, " row flags, got ", ids.size(), ", ",
        values.size(), " and ", row_flags.size(), "."));
  }
  const LiteRtStatus status =
      api_.select(selector_, logits.Get(), static_cast<size_t>(rows),
                  static_cast<size_t>(vocab_size), k, ids.data(), values.data(),
                  row_flags.data());
  if (status == kLiteRtStatusErrorUnsupported) {
    return false;
  }
  if (status != kLiteRtStatusOk) {
    return absl::InternalError(
        absl::StrCat("NVIDIA top-k candidate selection failed (status ",
                     static_cast<int>(status), ")."));
  }
  return true;
}

TopKCandidateSelector::TopKCandidateSelector(
    std::unique_ptr<NvidiaTopKCandidates> device, int rows, int vocab_size,
    int k)
    : device_(std::move(device)),
      rows_(std::max(rows, 0)),
      vocab_size_(std::max(vocab_size, 0)),
      k_(std::max(k, 0)),
      ids_(static_cast<size_t>(rows_) * k_, -1),
      values_(static_cast<size_t>(rows_) * k_,
              -std::numeric_limits<float>::infinity()),
      row_flags_(rows_, 0) {
  if (device_ != nullptr && (k_ > device_->max_k() || k_ > vocab_size_)) {
    device_.reset();
  }
}

absl::StatusOr<TopKCandidateSelector::Path> TopKCandidateSelector::Select(
    const TensorBuffer& logits, int needed_rows) {
  if (needed_rows < 0 || needed_rows > rows_) {
    return absl::InvalidArgumentError(
        absl::StrCat("The candidates of ", needed_rows,
                     " rows were asked for, of logits with ", rows_, "."));
  }
  if (k_ < 1) {
    return absl::InvalidArgumentError("No candidate per row to select.");
  }
  if (device_ != nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        const bool selected,
        device_->Select(logits, rows_, vocab_size_, k_, absl::MakeSpan(ids_),
                        absl::MakeSpan(values_), absl::MakeSpan(row_flags_)));
    if (!selected) {
      ABSL_LOG(WARNING) << "NVIDIA top-k candidate selection does not take "
                           "the drafter's logits; the candidates are selected "
                           "on the host, which downloads the logits.";
      device_.reset();
    } else {
      // The candidates of a row with a NaN are unspecified. Only the rows
      // that are needed matter.
      const bool needed_row_has_nan = std::any_of(
          row_flags_.begin(), row_flags_.begin() + needed_rows,
          [](int32_t flags) {
            return (flags & LITERT_DISPATCH_NVIDIA_TOPK_CANDIDATES_NAN) != 0;
          });
      if (!needed_row_has_nan) {
        return Path::kDevice;
      }
    }
  }

  LITERT_ASSIGN_OR_RETURN(RankedTensorType logits_type, logits.TensorType());
  LITERT_ASSIGN_OR_RETURN(size_t packed_size, logits.PackedSize());
  const size_t num_values =
      static_cast<size_t>(rows_) * static_cast<size_t>(vocab_size_);
  if (logits_type.ElementType() != ElementType::Float32 ||
      packed_size != num_values * sizeof(float)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The host selects candidates from float32 logits of ", rows_,
        " rows of ", vocab_size_, " values, got ", packed_size, " bytes."));
  }
  LITERT_ASSIGN_OR_RETURN(auto lock_and_data,
                          TensorBufferScopedLock::Create<float>(
                              logits, TensorBuffer::LockMode::kRead));
  const absl::Span<const float> all_logits(lock_and_data.second, num_values);
  for (int row = 0; row < needed_rows; ++row) {
    HostTopK(
        all_logits.subspan(static_cast<size_t>(row) * vocab_size_, vocab_size_),
        k_, ids(row), values(row));
  }
  return Path::kHost;
}

}  // namespace litert::lm::nvidia
