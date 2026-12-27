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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_TENSOR_BUFFER_COPIER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_TENSOR_BUFFER_COPIER_H_

#include <cstddef>
#include <memory>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert

namespace litert::lm::nvidia {

// One copy between tensor buffers. Offsets and size are bytes of the buffers'
// packed host representation (what a lock exposes).
struct TensorBufferRegionCopy {
  TensorBuffer* src = nullptr;  // Not owned.
  size_t src_offset = 0;
  TensorBuffer* dst = nullptr;  // Not owned.
  size_t dst_offset = 0;
  size_t size = 0;
};

// A token for `TensorBufferCopier::FeedTokenEmbedding()`: one that the host
// knows (`ids` is null, the token is `id`), or element `index` of the int32
// buffer `ids`, which a run queued earlier in the deferred scope writes.
struct TokenSource {
  TensorBuffer* ids = nullptr;  // Not owned.
  size_t index = 0;
  int id = -1;
};

// Copies regions between tensor buffers for a speculative drafter: rolling
// verify states into the base model's states, rows of hidden states between
// the base model and the drafter. Where the copies run (on the host, or on the
// device that holds the buffers) is the implementation's business.
class TensorBufferCopier {
 public:
  virtual ~TensorBufferCopier() = default;

  // Applies `copies` in order. The result equals locking the buffers and
  // copying the bytes on the host. Buffers may be outputs of runs still in
  // flight; the copies happen after them. The copies may be in flight
  // themselves when the call returns: every later use of the buffers through
  // LiteRT (a run, a lock, another copy) comes after them.
  //
  // Every entry is checked before the first byte is copied, and a call that
  // fails a check copies nothing. InvalidArgument for an entry
  //   - without a source or a destination,
  //   - of size 0,
  //   - whose source or destination range exceeds the buffer's packed size,
  //   - between buffers of different element types,
  //   - whose offsets or size are not multiples of the element size, or
  //   - that copies within one buffer between overlapping ranges.
  // Several `TensorBuffer` objects of one underlying buffer (`Duplicate()`)
  // count as that one buffer. An empty `copies` is OK and does nothing.
  virtual absl::Status Copy(
      absl::Span<const TensorBufferRegionCopy> copies) = 0;

  // True if no buffer is locked by the host.
  virtual bool stays_on_device() const = 0;

  // Deferred runs: device work that the host queues and does not wait for,
  // one piece after the other, with a token feed that keeps the host out of a
  // drafter's step loop. A copier without them, which is every copier so far,
  // has the defaults below, and its callers keep to `Copy()`.

  // Whether `BeginDeferred()` can succeed on this copier.
  virtual bool SupportsDeferredRuns() const { return false; }

  // Opens a deferred scope on the calling thread. Until `EndDeferred()`, the
  // model runs that the caller starts on the copier's device, `Copy()` and
  // `FeedTokenEmbedding()` are queued in the order of the calls, and may
  // return before they ran. What the host wrote to an input of a run is taken
  // when the run is queued, so the host may write the same input again for
  // the next run. A lock of a buffer that queued work writes waits for that
  // work: correct, and as slow as without a scope.
  //
  // FailedPrecondition without support, or inside a scope.
  virtual absl::Status BeginDeferred();

  // Closes the scope, and returns once everything that was queued in it ran.
  // On OK, the buffers hold what the same calls leave without a scope.
  //
  // FailedPrecondition outside a scope.
  virtual absl::Status EndDeferred();

  // Whether `FeedTokenEmbedding()` can write rows of `embeddings` (float32,
  // one row per token).
  virtual bool CanFeedTokenEmbeddings(const TensorBuffer& embeddings) const {
    return false;
  }

  // Queues, in a deferred scope: the row of `embeddings` at the byte offset
  // `dst_offset` becomes the text embedding of `token`, bit for bit what
  // `EmbeddingLookupManager::LookupPrefill()` writes for it.
  //
  // Unimplemented without `CanFeedTokenEmbeddings(embeddings)`.
  virtual absl::Status FeedTokenEmbedding(const TokenSource& token,
                                          TensorBuffer& embeddings,
                                          size_t dst_offset);
};

// Checks `copies` as `TensorBufferCopier::Copy()` documents, and copies
// nothing. For the implementations of the interface, which all refuse the same
// batches.
absl::Status CheckTensorBufferRegionCopies(
    absl::Span<const TensorBufferRegionCopy> copies);

// Host locks: read lock on sources; destination locked once per call, kWrite
// if the copies cover it completely, else kReadWrite. Works for every buffer
// type. A buffer that is both a source and a destination of the call is
// locked once, kReadWrite.
//
// If a lock fails, nothing has been copied, but a destination that the call
// would have overwritten completely may have been locked for writing already:
// its contents are unspecified then.
std::unique_ptr<TensorBufferCopier> CreateHostTensorBufferCopier();

// A byte range [begin, end) of a buffer's packed host representation.
struct TensorBufferByteRange {
  size_t begin = 0;
  size_t end = 0;
};

// The lock that the host copier takes on a buffer of `packed_size` bytes whose
// ranges `written` the copies of a call write (none: the call only reads it)
// and which they read if `is_source`: kRead for a buffer that is only read,
// kWrite for a buffer that is not read and whose ranges cover all its bytes
// (the lock then needs no contents from the buffer's device), else kReadWrite.
// Exposed for tests: the lock modes don't show on host memory.
TensorBuffer::LockMode HostCopyLockMode(
    size_t packed_size, bool is_source,
    std::vector<TensorBufferByteRange> written);

// How an environment variable reads that opts in to a mechanism of the NVIDIA
// speculative backend (LITERT_NVIDIA_MTP_...).
enum class MtpOptIn {
  kOff,        // Not set, empty, or "0".
  kOn,         // "1".
  kMalformed,  // Anything else, which leaves the mechanism off.
};

// `value` is the variable's value, or null if the variable is not set.
MtpOptIn ParseMtpOptIn(const char* value);

// Whether the environment variable `variable` opts in now. Hands a malformed
// value to `warn`, in a message that names the variable; `warn` may be null.
// The callers read a variable once per process and keep the answer: the
// mechanisms do not change under a running model.
bool ReadMtpOptIn(const char* variable,
                  void (*warn)(absl::string_view message));

// Whether LITERT_NVIDIA_MTP_STATS=1 asks for the timing statistics that the
// rolling state verifier and the device copier log when they are destroyed.
// The variable is read at the first call in the process, with `warn` as
// `ReadMtpOptIn()` uses it, and the answer is kept. Thread-safe.
bool MtpStatsOptedIn(void (*warn)(absl::string_view message));

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_TENSOR_BUFFER_COPIER_H_
