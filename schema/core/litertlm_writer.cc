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

#include "schema/core/litertlm_writer.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/vector.h"  // from @flatbuffers
#include "runtime/util/scoped_file.h"
#include "runtime/util/scoped_file_io.h"
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_header_schema_generated.h"

namespace litert::lm::schema {

struct LitertlmWriter::State {
  // What the header records about one section.
  struct SectionEntry {
    AnySectionDataType data_type;
    std::vector<StringItem> items;
    uint64_t begin_offset;
    uint64_t end_offset;
  };

  const ScopedFile* file = nullptr;
  // The sections started so far. The last one is still open if
  // `has_open_section` is true, in which case its `end_offset` is where the
  // next appended byte goes.
  std::vector<SectionEntry> sections;
  bool has_open_section = false;
  bool finished = false;
};

namespace {

// The largest offset in a file on any platform. A section never ends past it,
// which also keeps the sums of offsets below from wrapping around.
constexpr uint64_t kMaxFileOffset =
    static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

// Returns `offset` rounded up to a multiple of `kLitertlmBlockSizeBytes`.
uint64_t RoundUpToBlockSize(uint64_t offset) {
  return (offset + kLitertlmBlockSizeBytes - 1) / kLitertlmBlockSizeBytes *
         kLitertlmBlockSizeBytes;
}

// Appends `value` to `out` in little-endian byte order, using `num_bytes`
// bytes.
void AppendLittleEndian(uint64_t value, int num_bytes, std::string& out) {
  for (int i = 0; i < num_bytes; ++i) {
    out.push_back(static_cast<char>((value >> (8 * i)) & 0xFF));
  }
}

flatbuffers::Offset<flatbuffers::Vector<flatbuffers::Offset<KeyValuePair>>>
CreateItems(flatbuffers::FlatBufferBuilder& builder,
            const std::vector<LitertlmWriter::StringItem>& items) {
  std::vector<flatbuffers::Offset<KeyValuePair>> item_offsets;
  item_offsets.reserve(items.size());
  for (const LitertlmWriter::StringItem& item : items) {
    item_offsets.push_back(CreateKeyValuePair(builder, item.key, item.value));
  }
  return builder.CreateVector(item_offsets);
}

}  // namespace

LitertlmWriter::Section::Section(Section&& other) noexcept
    : writer_state_(std::exchange(other.writer_state_, nullptr)) {}

LitertlmWriter::Section& LitertlmWriter::Section::operator=(
    Section&& other) noexcept {
  writer_state_ = std::exchange(other.writer_state_, nullptr);
  return *this;
}

// A section that is not finished is the last one in the writer's state: the
// writer starts no other section while it is open.

absl::Status LitertlmWriter::Section::Append(absl::string_view data) {
  if (writer_state_ == nullptr) {
    return absl::FailedPreconditionError(
        "Cannot append to a section of a LiteRT-LM file that was finished.");
  }
  State::SectionEntry& section = writer_state_->sections.back();
  ABSL_RETURN_IF_ERROR(
      WriteFileAt(*writer_state_->file, section.end_offset, data));
  section.end_offset += data.size();
  return absl::OkStatus();
}

absl::Status LitertlmWriter::Section::AlignTo(uint64_t alignment) {
  if (writer_state_ == nullptr) {
    return absl::FailedPreconditionError(
        "Cannot align a section of a LiteRT-LM file that was finished.");
  }
  if (alignment == 0) {
    return absl::InvalidArgumentError(
        "Cannot align a section of a LiteRT-LM file to 0 bytes.");
  }
  // The padding is not written. Like the gap between two sections, it reads
  // as zeros once a later write or `LitertlmWriter::Finish()` grows the file
  // past it.
  const uint64_t remainder = Size() % alignment;
  if (remainder == 0) {
    return absl::OkStatus();
  }
  const uint64_t padding = alignment - remainder;
  State::SectionEntry& section = writer_state_->sections.back();
  if (section.end_offset > kMaxFileOffset ||
      padding > kMaxFileOffset - section.end_offset) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Aligning a section of ", Size(), " bytes of a LiteRT-LM file to ",
        alignment, " bytes overflows the file offset."));
  }
  section.end_offset += padding;
  return absl::OkStatus();
}

uint64_t LitertlmWriter::Section::Size() const {
  if (writer_state_ == nullptr) {
    return 0;
  }
  const State::SectionEntry& section = writer_state_->sections.back();
  return section.end_offset - section.begin_offset;
}

absl::Status LitertlmWriter::Section::Finish(uint64_t alignment) {
  if (writer_state_ == nullptr) {
    return absl::FailedPreconditionError(
        "The section of the LiteRT-LM file was already finished.");
  }
  ABSL_RETURN_IF_ERROR(AlignTo(alignment));
  writer_state_->has_open_section = false;
  writer_state_ = nullptr;
  return absl::OkStatus();
}

LitertlmWriter::LitertlmWriter(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

LitertlmWriter::LitertlmWriter(LitertlmWriter&&) noexcept = default;

LitertlmWriter& LitertlmWriter::operator=(LitertlmWriter&&) noexcept = default;

LitertlmWriter::~LitertlmWriter() = default;

absl::StatusOr<LitertlmWriter> LitertlmWriter::Create(const ScopedFile& file) {
  if (!file.IsValid()) {
    return absl::InvalidArgumentError(
        "Cannot write a LiteRT-LM file to a file that is closed.");
  }
  // Drop any earlier content, so that an old header never describes the
  // sections written from here on.
  ABSL_RETURN_IF_ERROR(ResizeFile(file, 0));
  auto state = std::make_unique<State>();
  state->file = &file;
  return LitertlmWriter(std::move(state));
}

absl::StatusOr<LitertlmWriter::Section> LitertlmWriter::BeginSection(
    AnySectionDataType data_type, std::vector<StringItem> items) {
  if (state_->finished) {
    return absl::FailedPreconditionError(
        "Cannot start a section after the LiteRT-LM file was finished.");
  }
  if (state_->has_open_section) {
    return absl::FailedPreconditionError(
        "Cannot start a section of a LiteRT-LM file while another is open.");
  }
  // The first block is reserved for the preamble and the header.
  const uint64_t begin_offset =
      state_->sections.empty()
          ? kLitertlmBlockSizeBytes
          : RoundUpToBlockSize(state_->sections.back().end_offset);
  state_->sections.push_back(State::SectionEntry{.data_type = data_type,
                                                 .items = std::move(items),
                                                 .begin_offset = begin_offset,
                                                 .end_offset = begin_offset});
  state_->has_open_section = true;
  return Section(state_.get());
}

absl::Status LitertlmWriter::Finish(std::vector<StringItem> system_metadata) {
  if (state_->finished) {
    return absl::FailedPreconditionError(
        "The LiteRT-LM file was already finished.");
  }
  if (state_->has_open_section) {
    return absl::FailedPreconditionError(
        "Cannot finish a LiteRT-LM file while one of its sections is open.");
  }

  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<SectionObject>> section_offsets;
  section_offsets.reserve(state_->sections.size());
  for (const State::SectionEntry& section : state_->sections) {
    const auto items_offset = CreateItems(builder, section.items);
    section_offsets.push_back(
        CreateSectionObject(builder, items_offset, section.begin_offset,
                            section.end_offset, section.data_type));
  }
  const auto section_metadata_offset =
      CreateSectionMetadata(builder, builder.CreateVector(section_offsets));
  const auto system_metadata_offset =
      CreateSystemMetadata(builder, CreateItems(builder, system_metadata));
  builder.Finish(CreateLiteRTLMMetaData(builder, system_metadata_offset,
                                        section_metadata_offset));

  const uint64_t header_end_offset =
      kLitertlmHeaderBeginByteOffset + builder.GetSize();
  if (header_end_offset > kLitertlmBlockSizeBytes) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The LiteRT-LM header needs ", header_end_offset,
        " bytes, but only the first ", kLitertlmBlockSizeBytes,
        " bytes of the file are reserved for it. Use fewer or shorter "
        "metadata items."));
  }

  // The preamble: magic bytes, the format version, 4 bytes of padding, and
  // the offset of the end of the header flatbuffer that follows it.
  std::string header;
  header.reserve(static_cast<size_t>(header_end_offset));
  header.append(kLitertlmMagicBytes);
  AppendLittleEndian(LITERTLM_MAJOR_VERSION, 4, header);
  AppendLittleEndian(LITERTLM_MINOR_VERSION, 4, header);
  AppendLittleEndian(LITERTLM_PATCH_VERSION, 4, header);
  AppendLittleEndian(0, 4, header);
  AppendLittleEndian(header_end_offset, 8, header);
  header.append(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                builder.GetSize());

  // A last section that is empty or ends with padding ends past the last byte
  // written. Grow the file to that offset, so that every section lies inside
  // the file.
  if (!state_->sections.empty()) {
    ABSL_RETURN_IF_ERROR(
        ResizeFile(*state_->file, state_->sections.back().end_offset));
  }

  // Written last and in one call: until it is there, the file starts with
  // zeros and readers reject it.
  ABSL_RETURN_IF_ERROR(WriteFileAt(*state_->file, 0, header));
  state_->finished = true;
  return absl::OkStatus();
}

}  // namespace litert::lm::schema
