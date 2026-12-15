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

// Copies regions between tensor buffers for a speculative drafter: rolling
// verify states into the base model's states, rows of hidden states between
// the base model and the drafter. Where the copies run (on the host, or on the
// device that holds the buffers) is the implementation's business.
class TensorBufferCopier {
 public:
  virtual ~TensorBufferCopier() = default;

  // Applies `copies` in order. The result equals locking the buffers and
  // copying the bytes on the host. Buffers may be outputs of runs still in
  // flight; the copies happen after them.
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

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_TENSOR_BUFFER_COPIER_H_
