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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PARALLEL_MTP_TOP_K_CANDIDATES_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PARALLEL_MTP_TOP_K_CANDIDATES_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/internal/litert_shared_library.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/vendors/nvidia/dispatch/topk_candidates_c_api.h"  // from @litert

// The candidates of a row of logits: its k largest logits and their token
// ids. A drafter with a refinement head hands the head the candidates of
// every draft step. They are selected on the device that holds the logits
// where NVIDIA's dispatch library can do that, else on the host, in the same
// order.
namespace litert::lm::nvidia {

// Selects the `k` largest values of `row` on the host: `ids` gets their
// indices and `values` the values, largest first, equal values by ascending
// index (so that of the values equal to the k-th one, those with the lowest
// indices are selected). This is the order of NVIDIA's device selection.
// NaNs are never selected. If fewer than `k` values are left, the slots after
// them get the id -1 and the value -infinity.
//
// Returns the number of selected values that are finite. Infinite values are
// selected like any other, in their place of the order.
//
// `ids` and `values` must have at least `k` elements, and `k` must be at
// least 1; otherwise nothing is selected and 0 is returned. Allocates nothing.
int HostTopK(absl::Span<const float> row, int k, absl::Span<int32_t> ids,
             absl::Span<float> values);

// Moves the candidates with a finite value to the front of `ids` and
// `values`, in their order, and repeats the first of them in the slots after
// them, so that all slots hold candidates that a model can take and the
// largest value is still the first one's. Returns the number of candidates
// with a finite value. With none, `ids` and `values` are left as they are.
// The spans must have the same size.
int KeepFiniteCandidates(absl::Span<int32_t> ids, absl::Span<float> values);

// The candidate selection of NVIDIA's dispatch library, which runs on the
// CUDA device that holds the logits: no logits are downloaded.
class NvidiaTopKCandidates {
 public:
  // The functions of the dispatch library (see topk_candidates_c_api.h).
  struct Api {
    decltype(&LiteRtDispatchNvidiaTopKCandidatesMaxK) max_k = nullptr;
    decltype(&LiteRtDispatchNvidiaTopKCandidatesCreate) create = nullptr;
    decltype(&LiteRtDispatchNvidiaTopKCandidatesDestroy) destroy = nullptr;
    decltype(&LiteRtDispatchNvidiaTopKCandidatesSelect) select = nullptr;
  };

  // Creates a selector with the functions `api`, which `library` (if given)
  // keeps loaded. Fails if a function is missing or no selector is created.
  static absl::StatusOr<std::unique_ptr<NvidiaTopKCandidates>> Create(
      const Api& api, std::optional<SharedLibrary> library = std::nullopt);

  // Creates a selector with the NVIDIA dispatch library that the runtime of
  // `env` has loaded. Returns null if it has loaded none, or one without the
  // selection. Never loads a library.
  static absl::StatusOr<std::unique_ptr<NvidiaTopKCandidates>>
  CreateFromLoadedLibrary(const Environment& env);

  ~NvidiaTopKCandidates();

  NvidiaTopKCandidates(const NvidiaTopKCandidates&) = delete;
  NvidiaTopKCandidates& operator=(const NvidiaTopKCandidates&) = delete;

  // The largest k of a selection.
  int max_k() const { return max_k_; }

  // Selects the `k` candidates of every row of `logits`, a dense
  // [1, rows, vocab_size] float buffer: `ids` and `values` get those of row r
  // at [r * k, r * k + k), ordered like `HostTopK()` orders them, and
  // `row_flags[r]` is LITERT_DISPATCH_NVIDIA_TOPK_CANDIDATES_NAN for a row
  // with a NaN, whose candidates are unspecified, else 0.
  //
  // Returns false, with nothing selected, for logits that the device selection
  // does not take (e.g. a buffer in host memory): the host has to select.
  // Returns InvalidArgument unless 1 <= k <= min(vocab_size, max_k()), `ids`
  // and `values` have rows * k elements and `row_flags` has `rows`.
  absl::StatusOr<bool> Select(const TensorBuffer& logits, int rows,
                              int vocab_size, int k, absl::Span<int32_t> ids,
                              absl::Span<float> values,
                              absl::Span<int32_t> row_flags);

 private:
  NvidiaTopKCandidates(std::optional<SharedLibrary> library, const Api& api,
                       LiteRtDispatchNvidiaTopKCandidates selector, int max_k)
      : library_(std::move(library)),
        api_(api),
        selector_(selector),
        max_k_(max_k) {}

  // Keeps the functions of `api_` loaded. Declared first: destroyed last.
  std::optional<SharedLibrary> library_;
  const Api api_;
  LiteRtDispatchNvidiaTopKCandidates selector_;
  const int max_k_;
};

// Selects the candidates of the rows of a logits output round by round, on
// the device while it takes the logits and on the host otherwise. Owns the
// candidates: a round allocates nothing.
class TopKCandidateSelector {
 public:
  // Where the candidates of a round were selected.
  enum class Path { kDevice, kHost };

  // Selects `k` candidates per row of logits of `rows` rows and `vocab_size`
  // values per row. `device` is null to select on the host only; a device
  // selection that does not take `k` is not used either.
  TopKCandidateSelector(std::unique_ptr<NvidiaTopKCandidates> device, int rows,
                        int vocab_size, int k);

  // Selects the candidates of the first `needed_rows` rows of `logits`, a
  // dense float32 [1, rows, vocab_size] buffer; see `ids()` and `values()`.
  // The other rows are ignored: their candidates are unspecified afterwards.
  //
  // The device selects, unless
  //   - it does not take the logits: then the host selects, in this round and
  //     in all the later ones; or
  //   - a needed row holds a NaN: then the host selects in this round.
  // The host selection locks the logits for reading.
  absl::StatusOr<Path> Select(const TensorBuffer& logits, int needed_rows);

  // The candidates of row `row` after `Select()`, ordered like `HostTopK()`
  // orders them. Writable, e.g. for `KeepFiniteCandidates()`.
  absl::Span<int32_t> ids(int row) {
    return absl::MakeSpan(ids_).subspan(static_cast<size_t>(row) * k_, k_);
  }
  absl::Span<float> values(int row) {
    return absl::MakeSpan(values_).subspan(static_cast<size_t>(row) * k_, k_);
  }

  int k() const { return k_; }

  // Whether the next round asks the device first.
  bool uses_device() const { return device_ != nullptr; }

 private:
  std::unique_ptr<NvidiaTopKCandidates> device_;
  const int rows_;
  const int vocab_size_;
  const int k_;
  std::vector<int32_t> ids_;
  std::vector<float> values_;
  std::vector<int32_t> row_flags_;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PARALLEL_MTP_TOP_K_CANDIDATES_H_
