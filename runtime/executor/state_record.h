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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_STATE_RECORD_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_STATE_RECORD_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_element_type.h"  // from @litert

// The form in which an executor hands its state to a checkpoint and gets it
// back: a sequence of named tensors, called records. Executors produce and
// consume records, and never deal with the file that stores them.

namespace litert::lm {

// Describes one tensor of executor state.
struct StateRecordDescriptor {
  // Identifies the tensor to the executor that wrote it, for example the name
  // of a model input. Unique within a checkpoint.
  std::string name;

  ::litert::ElementType element_type = ::litert::ElementType::None;

  // The shape of the tensor as stored. It can be a slice of the buffer that
  // the executor keeps in memory, for example the entries of a KV cache up to
  // the step of the checkpoint.
  std::vector<int64_t> dimensions;
};

// Returns the size in bytes of an element of `element_type`, or nullopt if
// records cannot hold that type. Records hold `Bool`, the signed and unsigned
// integers of 8 to 64 bits, and `Float16`, `Float32` and `Float64`.
std::optional<size_t> StateElementByteWidth(::litert::ElementType element_type);

// Returns the number of bytes that a record described by `descriptor` holds.
// Returns InvalidArgumentError if records cannot hold the element type, if a
// dimension is negative, or if the size does not fit in 64 bits.
absl::StatusOr<uint64_t> StateRecordByteSize(
    const StateRecordDescriptor& descriptor);

// Receives the state of an executor, one record at a time. Implemented by the
// writer of checkpoint files.
class StateSink {
 public:
  virtual ~StateSink() = default;

  // Starts a record. Its bytes are the concatenation of the `Append()` calls
  // that follow, up to the next `BeginRecord()` call, and must add up to
  // `StateRecordByteSize(descriptor)`.
  virtual absl::Status BeginRecord(const StateRecordDescriptor& descriptor) = 0;

  // Appends `bytes` to the record that was started last, so that a tensor can
  // be handed over in pieces. Fails if no record was started, or if the record
  // would become longer than its descriptor says.
  virtual absl::Status Append(absl::string_view bytes) = 0;
};

// Gives an executor access to the records of a checkpoint. Implemented by the
// reader of checkpoint files.
class StateSource {
 public:
  virtual ~StateSource() = default;

  // Returns the descriptors of the records, in the order they were written.
  // The span stays valid as long as the source.
  virtual absl::Span<const StateRecordDescriptor> descriptors() const = 0;

  // Returns the bytes of the record at `index` in `descriptors()`. The bytes
  // stay valid as long as the source. Returns OutOfRangeError for an index
  // that does not exist and DataLossError if the bytes are damaged.
  virtual absl::StatusOr<absl::string_view> ReadRecord(size_t index) = 0;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_STATE_RECORD_H_
