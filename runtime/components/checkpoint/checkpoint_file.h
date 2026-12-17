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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_CHECKPOINT_CHECKPOINT_FILE_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_CHECKPOINT_CHECKPOINT_FILE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/crc/crc32c.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/executor/state_record.h"
#include "runtime/proto/checkpoint_manifest.pb.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/scoped_file.h"
#include "schema/core/litertlm_writer.h"

// Reads and writes session checkpoint files.
//
// A checkpoint file is a LiteRT-LM container with two sections. The state
// section holds the bytes of the state records one after another. The manifest
// section holds a `proto::CheckpointManifest`, which describes the checkpoint
// and lists the records with their location and checksum. The manifest has a
// checksum of its own in the container header.

namespace litert::lm {

// The version of the checkpoint file layout that this code reads and writes.
inline constexpr int kCheckpointFormatVersion = 1;

// Writes a checkpoint file. The records go to the file as they arrive, so the
// writer holds no more than their descriptors in memory.
//
// Example:
//
//   ASSIGN_OR_RETURN(CheckpointWriter writer, CheckpointWriter::Create(file));
//   RETURN_IF_ERROR(writer.BeginRecord({.name = "kv_cache_k_0",
//                                       .element_type = ElementType::Float32,
//                                       .dimensions = {1, 8, 128}}));
//   RETURN_IF_ERROR(writer.Append(first_half));
//   RETURN_IF_ERROR(writer.Append(second_half));
//   RETURN_IF_ERROR(writer.Finish(std::move(manifest)));
//
// This class is not thread-safe.
class CheckpointWriter : public StateSink {
 public:
  // Starts a checkpoint file in `file`, which must be open for writing, be
  // seekable and outlive the writer. Everything already in `file` is removed,
  // and `file` holds no valid checkpoint until `Finish()` succeeds.
  static absl::StatusOr<CheckpointWriter> Create(
      const ScopedFile& file ABSL_ATTRIBUTE_LIFETIME_BOUND);

  // A writer that was moved from can only be assigned to or destroyed.
  CheckpointWriter(CheckpointWriter&&) = default;
  CheckpointWriter& operator=(CheckpointWriter&&) = default;

  // Returns InvalidArgumentError for a descriptor that has no name, whose name
  // was already used or that `StateRecordByteSize()` rejects, and
  // FailedPreconditionError if the previous record is incomplete.
  absl::Status BeginRecord(const StateRecordDescriptor& descriptor) override;

  absl::Status Append(absl::string_view bytes) override;

  // Completes the file. `manifest` is stored with its `format_version` and
  // `records` set by the writer; its other fields are stored as given. Fails
  // with FailedPreconditionError if the last record is incomplete. Any other
  // call of `Finish()` uses the writer up, whether it succeeds or not: every
  // call on the writer after it fails, so a failed `Finish()` cannot be tried
  // again.
  absl::Status Finish(proto::CheckpointManifest manifest);

 private:
  CheckpointWriter(schema::LitertlmWriter container_writer,
                   schema::LitertlmWriter::Section state_section)
      : container_writer_(std::move(container_writer)),
        state_section_(std::move(state_section)) {}

  // Fails if the record that was started last has not received all its bytes.
  absl::Status CheckLastRecordIsComplete() const;

  schema::LitertlmWriter container_writer_;
  // The section of `container_writer_` that receives the bytes of the records.
  schema::LitertlmWriter::Section state_section_;
  // The records started so far, with the location and checksum of their bytes.
  std::vector<proto::CheckpointManifest::StateRecord> records_;
  // The names of the records in `records_`, to tell that a name was already
  // used without going through all of them.
  absl::flat_hash_set<std::string> record_names_;
  // The number of bytes that the last record in `records_` still expects.
  uint64_t remaining_record_bytes_ = 0;
  // The checksum of the bytes that the last record in `records_` has received.
  absl::crc32c_t record_crc_ = absl::crc32c_t{0};
  bool finished_ = false;
};

// Reads a checkpoint file. The state section is memory-mapped, and the bytes
// of a record are checked against their checksum the first time they are
// requested.
//
// The file must not be written or resized while a reader of it exists: the
// reader would see the changes, and Windows refuses to resize a file that is
// mapped.
//
// This class is not thread-safe.
class CheckpointReader : public StateSource {
 public:
  // Opens the checkpoint file in `file`, which must be open for reading. The
  // reader does not use `file` after this returns.
  //
  // Returns InvalidArgumentError if the file is not a well-formed checkpoint
  // file, DataLossError if the manifest does not match its checksum, and
  // UnimplementedError if the file has a format version that this code does
  // not know.
  static absl::StatusOr<std::unique_ptr<CheckpointReader>> Open(
      const ScopedFile& file);

  // Returns the manifest of the file.
  const proto::CheckpointManifest& manifest() const { return manifest_; }

  absl::Span<const StateRecordDescriptor> descriptors() const override {
    return descriptors_;
  }

  // The bytes are in the mapped file, at an address that is aligned for every
  // element type.
  absl::StatusOr<absl::string_view> ReadRecord(size_t index) override;

 private:
  CheckpointReader() = default;

  proto::CheckpointManifest manifest_;
  // The descriptor of `manifest_.records(i)` is `descriptors_[i]`.
  std::vector<StateRecordDescriptor> descriptors_;
  // Whether the bytes of `manifest_.records(i)` passed their checksum.
  std::vector<bool> is_record_verified_;
  // The mapping that holds the state section, or null if the section is empty.
  std::unique_ptr<MemoryMappedFile> state_mapping_;
  // The state section inside `state_mapping_`.
  absl::string_view state_section_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_CHECKPOINT_CHECKPOINT_FILE_H_
