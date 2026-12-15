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

#ifndef THIRD_PARTY_ODML_LITERT_LM_SCHEMA_CORE_LITERTLM_WRITER_H_
#define THIRD_PARTY_ODML_LITERT_LM_SCHEMA_CORE_LITERTLM_WRITER_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/util/scoped_file.h"
#include "schema/core/litertlm_header_schema_generated.h"

namespace litert::lm::schema {

// Writes a LiteRT-LM (.litertlm) file to an open file, one section at a time.
//
// The bytes of a section can be appended in pieces, so a large section never
// has to be held in memory. The header, which is what makes the file valid, is
// written last by `Finish()`. A write that stops early therefore leaves a file
// that readers reject instead of a file with missing data.
//
// Example:
//
//   ASSIGN_OR_RETURN(LitertlmWriter writer, LitertlmWriter::Create(file));
//   ASSIGN_OR_RETURN(
//       LitertlmWriter::Section section,
//       writer.BeginSection(AnySectionDataType_GenericBinaryData,
//                           {{"name", "weights"}}));
//   RETURN_IF_ERROR(section.Append(first_chunk));
//   RETURN_IF_ERROR(section.Append(second_chunk));
//   RETURN_IF_ERROR(section.Finish());
//   RETURN_IF_ERROR(writer.Finish(/*system_metadata=*/{}));
//
// This class is not thread-safe.
class LitertlmWriter {
 public:
  // A string key and value stored in the header, either for the whole file or
  // for one section (e.g. {"name", "weights"}).
  struct StringItem {
    std::string key;
    std::string value;
  };

  // Writes one section of the file. Defined below.
  class Section;

  // Starts a LiteRT-LM file in `file`, which must be open for writing, be
  // seekable and outlive the writer. Everything already in `file` is removed,
  // so `file` holds no valid LiteRT-LM file until `Finish()` succeeds.
  static absl::StatusOr<LitertlmWriter> Create(
      const ScopedFile& file ABSL_ATTRIBUTE_LIFETIME_BOUND);

  // A section that is open stays valid when its writer is moved. A writer that
  // was moved from can only be assigned to or destroyed.
  LitertlmWriter(LitertlmWriter&&) noexcept;
  LitertlmWriter& operator=(LitertlmWriter&&) noexcept;
  ~LitertlmWriter();

  // Starts a section of type `data_type` described by `items`. Sections are
  // stored in the order they are started, and only one can be open: this
  // fails until the section before it is finished.
  absl::StatusOr<Section> BeginSection(AnySectionDataType data_type,
                                       std::vector<StringItem> items);

  // Writes the header with `system_metadata` as the file-level metadata. After
  // this succeeds the file is complete, and every other call on the writer
  // fails. Fails without writing the header if a section is still open or if
  // the header does not fit in the first block.
  absl::Status Finish(std::vector<StringItem> system_metadata);

 private:
  // What the writer shares with the section that it has open. Defined in the
  // .cc file.
  struct State;

  explicit LitertlmWriter(std::unique_ptr<State> state);

  // On the heap, so that the open section finds it after the writer moves.
  std::unique_ptr<State> state_;
};

// Writes one section of a LiteRT-LM file. `LitertlmWriter::BeginSection()`
// returns it, and it must not be used after that writer is destroyed.
//
// The section is open until `Finish()` succeeds. While it is open, the writer
// neither starts another section nor completes the file, so a section that is
// destroyed before `Finish()` leaves the file incomplete.
//
// This class is not thread-safe.
class LitertlmWriter::Section {
 public:
  // An object that was moved from behaves like one that was finished.
  Section(Section&& other) noexcept;
  Section& operator=(Section&& other) noexcept;

  // Appends `data` to the section.
  absl::Status Append(absl::string_view data);

  // Pads the section with zeros until its size is a multiple of `alignment`
  // bytes, so that the next appended byte is aligned from the start of the
  // section. A section starts at a multiple of `kLitertlmBlockSizeBytes` in
  // the file, so an alignment that divides the block size also aligns the
  // byte in the file. Fails if `alignment` is 0, or if the padded section would
  // end past the largest offset in a file.
  absl::Status AlignTo(uint64_t alignment);

  // Returns the size of the section so far in bytes, padding included, or 0
  // once the section was finished.
  uint64_t Size() const;

  // Pads the section as `AlignTo(alignment)` does and ends it. After this
  // succeeds the writer can start the next section or complete the file, every
  // other call on this object fails, and the object can be destroyed.
  absl::Status Finish(uint64_t alignment = 1);

 private:
  friend class LitertlmWriter;

  explicit Section(State* writer_state) : writer_state_(writer_state) {}

  // The state of the writer that the section belongs to. Null once the section
  // was finished or moved from.
  State* writer_state_;
};

}  // namespace litert::lm::schema

#endif  // THIRD_PARTY_ODML_LITERT_LM_SCHEMA_CORE_LITERTLM_WRITER_H_
