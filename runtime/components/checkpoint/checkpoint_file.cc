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

#include "runtime/components/checkpoint/checkpoint_file.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/crc/crc32c.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_element_type.h"  // from @litert
#include "runtime/executor/state_record.h"
#include "runtime/proto/checkpoint_manifest.pb.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/scoped_file.h"
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "schema/core/litertlm_read.h"
#include "schema/core/litertlm_writer.h"

namespace litert::lm {
namespace {

using ManifestElementType = proto::CheckpointManifest::ElementType;

// The sections of a checkpoint file are found by the value of their "name"
// item in the container header.
constexpr absl::string_view kNameKey = "name";
constexpr absl::string_view kStateSectionName = "checkpoint_state";
constexpr absl::string_view kManifestSectionName = "checkpoint_manifest";
// The key of the item of the manifest section that holds the CRC-32C checksum
// of the manifest, as 8 hexadecimal digits.
constexpr absl::string_view kCrc32cKey = "crc32c";

// Records start at a multiple of this many bytes from the start of the state
// section, and the state section starts at a multiple of the container's block
// size in the file, so that the memory-mapped bytes of a record are aligned
// for every element type. The reader rejects files that do not keep to this.
constexpr uint64_t kRecordAlignmentBytes = 64;

std::optional<ManifestElementType> ToManifestElementType(
    ::litert::ElementType element_type) {
  switch (element_type) {
    case ::litert::ElementType::Bool:
      return proto::CheckpointManifest::ELEMENT_TYPE_BOOL;
    case ::litert::ElementType::Int8:
      return proto::CheckpointManifest::ELEMENT_TYPE_INT8;
    case ::litert::ElementType::Int16:
      return proto::CheckpointManifest::ELEMENT_TYPE_INT16;
    case ::litert::ElementType::Int32:
      return proto::CheckpointManifest::ELEMENT_TYPE_INT32;
    case ::litert::ElementType::Int64:
      return proto::CheckpointManifest::ELEMENT_TYPE_INT64;
    case ::litert::ElementType::UInt8:
      return proto::CheckpointManifest::ELEMENT_TYPE_UINT8;
    case ::litert::ElementType::UInt16:
      return proto::CheckpointManifest::ELEMENT_TYPE_UINT16;
    case ::litert::ElementType::UInt32:
      return proto::CheckpointManifest::ELEMENT_TYPE_UINT32;
    case ::litert::ElementType::UInt64:
      return proto::CheckpointManifest::ELEMENT_TYPE_UINT64;
    case ::litert::ElementType::Float16:
      return proto::CheckpointManifest::ELEMENT_TYPE_FLOAT16;
    case ::litert::ElementType::Float32:
      return proto::CheckpointManifest::ELEMENT_TYPE_FLOAT32;
    case ::litert::ElementType::Float64:
      return proto::CheckpointManifest::ELEMENT_TYPE_FLOAT64;
    default:
      return std::nullopt;
  }
}

std::optional<::litert::ElementType> FromManifestElementType(
    ManifestElementType element_type) {
  switch (element_type) {
    case proto::CheckpointManifest::ELEMENT_TYPE_BOOL:
      return ::litert::ElementType::Bool;
    case proto::CheckpointManifest::ELEMENT_TYPE_INT8:
      return ::litert::ElementType::Int8;
    case proto::CheckpointManifest::ELEMENT_TYPE_INT16:
      return ::litert::ElementType::Int16;
    case proto::CheckpointManifest::ELEMENT_TYPE_INT32:
      return ::litert::ElementType::Int32;
    case proto::CheckpointManifest::ELEMENT_TYPE_INT64:
      return ::litert::ElementType::Int64;
    case proto::CheckpointManifest::ELEMENT_TYPE_UINT8:
      return ::litert::ElementType::UInt8;
    case proto::CheckpointManifest::ELEMENT_TYPE_UINT16:
      return ::litert::ElementType::UInt16;
    case proto::CheckpointManifest::ELEMENT_TYPE_UINT32:
      return ::litert::ElementType::UInt32;
    case proto::CheckpointManifest::ELEMENT_TYPE_UINT64:
      return ::litert::ElementType::UInt64;
    case proto::CheckpointManifest::ELEMENT_TYPE_FLOAT16:
      return ::litert::ElementType::Float16;
    case proto::CheckpointManifest::ELEMENT_TYPE_FLOAT32:
      return ::litert::ElementType::Float32;
    case proto::CheckpointManifest::ELEMENT_TYPE_FLOAT64:
      return ::litert::ElementType::Float64;
    default:
      return std::nullopt;
  }
}

std::string Crc32cToHex(absl::crc32c_t crc) {
  return absl::StrFormat("%08x", static_cast<uint32_t>(crc));
}

// Returns the checksum that `hex` holds, or nullopt unless `hex` is 8
// hexadecimal digits. `absl::SimpleHexAtoi()` alone also reads whitespace, a
// sign and a "0x" prefix.
std::optional<uint32_t> Crc32cFromHex(absl::string_view hex) {
  uint32_t crc = 0;
  if (hex.size() != 8 ||
      !absl::c_all_of(
          hex, [](unsigned char c) { return absl::ascii_isxdigit(c); }) ||
      !absl::SimpleHexAtoi(hex, &crc)) {
    return std::nullopt;
  }
  return crc;
}

// Returns the bytes of `mapping`. Valid as long as `mapping`.
absl::string_view MappedBytes(MemoryMappedFile& mapping) {
  return absl::string_view(static_cast<const char*>(mapping.data()),
                           static_cast<size_t>(mapping.length()));
}

// Returns the string value of the item of `section` with key `key`, or nullopt
// if `section` has no such item. The view points into the header that holds
// `section`.
std::optional<absl::string_view> FindStringItem(
    const schema::SectionObject& section, absl::string_view key) {
  if (section.items() == nullptr) {
    return std::nullopt;
  }
  for (const schema::KeyValuePair* item : *section.items()) {
    // Not compared in place: where `absl::string_view` is a type of its own,
    // comparing it with the view of the flatbuffer is ambiguous.
    const absl::string_view item_key = item->key()->string_view();
    if (item_key != key || item->value_type() != schema::VData_StringValue) {
      continue;
    }
    const schema::StringValue* value = item->value_as_StringValue();
    if (value->value() == nullptr) {
      continue;
    }
    return value->value()->string_view();
  }
  return std::nullopt;
}

// Returns the generic binary section of `header` whose name is `name`. Returns
// InvalidArgumentError unless there is exactly one.
absl::StatusOr<const schema::SectionObject*> FindSection(
    const schema::LitertlmHeader& header, absl::string_view name) {
  const schema::SectionObject* found = nullptr;
  for (const schema::SectionObject* section :
       *header.metadata->section_metadata()->objects()) {
    if (section->data_type() != schema::AnySectionDataType_GenericBinaryData ||
        FindStringItem(*section, kNameKey) != name) {
      continue;
    }
    if (found != nullptr) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Not a checkpoint file: it has more than one '", name, "' section."));
    }
    found = section;
  }
  if (found == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("Not a checkpoint file: it has no '", name, "' section."));
  }
  return found;
}

}  // namespace

absl::StatusOr<CheckpointWriter> CheckpointWriter::Create(
    const ScopedFile& file) {
  ABSL_ASSIGN_OR_RETURN(schema::LitertlmWriter container_writer,
                        schema::LitertlmWriter::Create(file));
  // The state section comes first: its records are written as they arrive,
  // and the manifest that lists them can only be written after the last one.
  ABSL_ASSIGN_OR_RETURN(
      schema::LitertlmWriter::Section state_section,
      container_writer.BeginSection(
          schema::AnySectionDataType_GenericBinaryData,
          {{std::string(kNameKey), std::string(kStateSectionName)}}));
  return CheckpointWriter(std::move(container_writer),
                          std::move(state_section));
}

absl::Status CheckpointWriter::CheckLastRecordIsComplete() const {
  if (remaining_record_bytes_ == 0) {
    return absl::OkStatus();
  }
  return absl::FailedPreconditionError(
      absl::StrCat("State record '", records_.back().name(), "' is missing ",
                   remaining_record_bytes_, " of its ",
                   records_.back().size_bytes(), " bytes."));
}

absl::Status CheckpointWriter::BeginRecord(
    const StateRecordDescriptor& descriptor) {
  if (finished_) {
    return absl::FailedPreconditionError(
        "Cannot add a record to a checkpoint file that was finished.");
  }
  ABSL_RETURN_IF_ERROR(CheckLastRecordIsComplete());
  if (descriptor.name.empty()) {
    return absl::InvalidArgumentError("A state record must have a name.");
  }
  if (record_names_.contains(descriptor.name)) {
    return absl::InvalidArgumentError(
        absl::StrCat("The checkpoint already has a state record named '",
                     descriptor.name, "'."));
  }
  ABSL_ASSIGN_OR_RETURN(const uint64_t size_bytes,
                        StateRecordByteSize(descriptor));
  const std::optional<ManifestElementType> element_type =
      ToManifestElementType(descriptor.element_type);
  if (!element_type.has_value()) {
    return absl::InvalidArgumentError(
        absl::StrCat("State record '", descriptor.name,
                     "' has an element type that checkpoint files cannot "
                     "store: ",
                     static_cast<int>(descriptor.element_type)));
  }

  // Pad the state section with zeros up to the alignment of records.
  ABSL_RETURN_IF_ERROR(state_section_.AlignTo(kRecordAlignmentBytes));

  // The name is only taken from here on: a descriptor that was rejected above
  // can be given again once it is corrected.
  record_names_.insert(descriptor.name);
  proto::CheckpointManifest::StateRecord& record = records_.emplace_back();
  record.set_name(descriptor.name);
  record.set_element_type(*element_type);
  record.mutable_dimensions()->Add(descriptor.dimensions.begin(),
                                   descriptor.dimensions.end());
  record.set_offset(state_section_.Size());
  record.set_size_bytes(size_bytes);
  record_crc_ = absl::crc32c_t{0};
  record.set_crc32c(static_cast<uint32_t>(record_crc_));
  remaining_record_bytes_ = size_bytes;
  return absl::OkStatus();
}

absl::Status CheckpointWriter::Append(absl::string_view bytes) {
  if (finished_) {
    return absl::FailedPreconditionError(
        "Cannot append to a checkpoint file that was finished.");
  }
  if (records_.empty()) {
    return absl::FailedPreconditionError(
        "Cannot append to a checkpoint file before a record is started.");
  }
  if (bytes.size() > remaining_record_bytes_) {
    return absl::InvalidArgumentError(
        absl::StrCat("State record '", records_.back().name(), "' holds ",
                     records_.back().size_bytes(), " bytes, but received ",
                     bytes.size() - remaining_record_bytes_, " more."));
  }
  ABSL_RETURN_IF_ERROR(state_section_.Append(bytes));
  record_crc_ = absl::ExtendCrc32c(record_crc_, bytes);
  records_.back().set_crc32c(static_cast<uint32_t>(record_crc_));
  remaining_record_bytes_ -= bytes.size();
  return absl::OkStatus();
}

absl::Status CheckpointWriter::Finish(proto::CheckpointManifest manifest) {
  if (finished_) {
    return absl::FailedPreconditionError(
        "The checkpoint file was already finished.");
  }
  ABSL_RETURN_IF_ERROR(CheckLastRecordIsComplete());
  // The writer is used up from here on, also if a step below fails: another
  // attempt would add a second manifest to what the first one wrote.
  finished_ = true;

  manifest.set_format_version(kCheckpointFormatVersion);
  manifest.clear_records();
  for (proto::CheckpointManifest::StateRecord& record : records_) {
    *manifest.add_records() = std::move(record);
  }
  records_.clear();
  record_names_.clear();
  std::string serialized_manifest;
  if (!manifest.SerializeToString(&serialized_manifest)) {
    return absl::InternalError("Failed to serialize the checkpoint manifest.");
  }

  ABSL_RETURN_IF_ERROR(state_section_.Finish());
  ABSL_ASSIGN_OR_RETURN(
      schema::LitertlmWriter::Section manifest_section,
      container_writer_.BeginSection(
          schema::AnySectionDataType_GenericBinaryData,
          {{std::string(kNameKey), std::string(kManifestSectionName)},
           {std::string(kCrc32cKey),
            Crc32cToHex(absl::ComputeCrc32c(serialized_manifest))}}));
  ABSL_RETURN_IF_ERROR(manifest_section.Append(serialized_manifest));
  ABSL_RETURN_IF_ERROR(manifest_section.Finish());
  return container_writer_.Finish(/*system_metadata=*/{});
}

absl::StatusOr<std::unique_ptr<CheckpointReader>> CheckpointReader::Open(
    const ScopedFile& file) {
  if (!file.IsValid()) {
    return absl::InvalidArgumentError(
        "Cannot read a checkpoint from a file that is closed.");
  }
  ABSL_ASSIGN_OR_RETURN(const size_t file_size, file.GetSize());
  if (file_size == 0) {
    return absl::InvalidArgumentError(
        "Not a checkpoint file: the file is empty.");
  }

  // The container header, which locates the two sections.
  schema::LitertlmHeader header;
  {
    ABSL_ASSIGN_OR_RETURN(
        const std::unique_ptr<MemoryMappedFile> header_mapping,
        MemoryMappedFile::Create(
            file.file(), /*offset=*/0,
            std::min<uint64_t>(file_size, schema::kLitertlmBlockSizeBytes),
            /*key=*/"", MemoryMappedFile::Access::kRead));
    ABSL_RETURN_IF_ERROR(schema::ReadHeaderFromLiteRTLM(
        header_mapping->data(), header_mapping->length(), &header,
        {.verify = true, .file_size = file_size}));
  }
  ABSL_ASSIGN_OR_RETURN(const schema::SectionObject* manifest_section,
                        FindSection(header, kManifestSectionName));
  ABSL_ASSIGN_OR_RETURN(const schema::SectionObject* state_section,
                        FindSection(header, kStateSectionName));
  if (state_section->begin_offset() % schema::kLitertlmBlockSizeBytes != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Not a checkpoint file: the state section starts at offset ",
        state_section->begin_offset(), ", which is not a multiple of ",
        schema::kLitertlmBlockSizeBytes, "."));
  }

  auto reader = absl::WrapUnique(new CheckpointReader());

  // The manifest, checked against the checksum in the container header.
  const std::optional<absl::string_view> expected_crc_hex =
      FindStringItem(*manifest_section, kCrc32cKey);
  const std::optional<uint32_t> expected_crc =
      expected_crc_hex.has_value() ? Crc32cFromHex(*expected_crc_hex)
                                   : std::nullopt;
  if (!expected_crc.has_value()) {
    return absl::InvalidArgumentError(
        "Not a checkpoint file: the manifest section has no valid checksum.");
  }
  if (manifest_section->begin_offset() == manifest_section->end_offset()) {
    return absl::InvalidArgumentError(
        "Not a checkpoint file: the manifest section is empty.");
  }
  {
    ABSL_ASSIGN_OR_RETURN(
        const std::unique_ptr<MemoryMappedFile> manifest_mapping,
        MemoryMappedFile::Create(
            file.file(), manifest_section->begin_offset(),
            manifest_section->end_offset() - manifest_section->begin_offset(),
            /*key=*/"", MemoryMappedFile::Access::kRead));
    const absl::string_view manifest_bytes = MappedBytes(*manifest_mapping);
    if (static_cast<uint32_t>(absl::ComputeCrc32c(manifest_bytes)) !=
        *expected_crc) {
      return absl::DataLossError(
          "The checkpoint file is damaged: its manifest does not match its "
          "checksum.");
    }
    if (manifest_bytes.size() >
            static_cast<size_t>(std::numeric_limits<int>::max()) ||
        !reader->manifest_.ParseFromArray(
            manifest_bytes.data(), static_cast<int>(manifest_bytes.size()))) {
      return absl::InvalidArgumentError(
          "Not a checkpoint file: the manifest cannot be parsed.");
    }
  }
  if (reader->manifest_.format_version() != kCheckpointFormatVersion) {
    return absl::UnimplementedError(absl::StrCat(
        "The checkpoint file has format version ",
        reader->manifest_.format_version(), ", but this runtime reads version ",
        kCheckpointFormatVersion, "."));
  }

  // The state section. A checkpoint without records has an empty one, which
  // is not mapped: a mapping of no bytes stands for the rest of the file.
  if (state_section->begin_offset() != state_section->end_offset()) {
    ABSL_ASSIGN_OR_RETURN(
        reader->state_mapping_,
        MemoryMappedFile::Create(
            file.file(), state_section->begin_offset(),
            state_section->end_offset() - state_section->begin_offset(),
            /*key=*/"", MemoryMappedFile::Access::kRead));
    reader->state_section_ = MappedBytes(*reader->state_mapping_);
  }

  // The records must be well-formed and lie inside the state section.
  absl::flat_hash_set<absl::string_view> names;
  reader->descriptors_.reserve(reader->manifest_.records_size());
  for (const proto::CheckpointManifest::StateRecord& record :
       reader->manifest_.records()) {
    if (record.name().empty() || !names.insert(record.name()).second) {
      return absl::InvalidArgumentError(
          absl::StrCat("Not a checkpoint file: state record name '",
                       record.name(), "' is empty or used twice."));
    }
    const std::optional<::litert::ElementType> element_type =
        FromManifestElementType(record.element_type());
    if (!element_type.has_value()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Not a checkpoint file: state record '", record.name(),
                       "' has an unknown element type: ",
                       static_cast<int>(record.element_type())));
    }
    StateRecordDescriptor descriptor{
        .name = record.name(),
        .element_type = *element_type,
        .dimensions = std::vector<int64_t>(record.dimensions().begin(),
                                           record.dimensions().end())};
    ABSL_ASSIGN_OR_RETURN(const uint64_t size_bytes,
                          StateRecordByteSize(descriptor));
    if (size_bytes != record.size_bytes() ||
        record.offset() > reader->state_section_.size() ||
        size_bytes > reader->state_section_.size() - record.offset()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Not a checkpoint file: state record '", record.name(),
          "' does not fit its dimensions or the state section (offset ",
          record.offset(), ", ", record.size_bytes(), " bytes, section of ",
          reader->state_section_.size(), " bytes)."));
    }
    if (record.offset() % kRecordAlignmentBytes != 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Not a checkpoint file: state record '", record.name(),
                       "' starts at offset ", record.offset(),
                       " of the state section, which is not a multiple of ",
                       kRecordAlignmentBytes, "."));
    }
    reader->descriptors_.push_back(std::move(descriptor));
  }
  reader->is_record_verified_.assign(reader->descriptors_.size(), false);
  return reader;
}

absl::StatusOr<absl::string_view> CheckpointReader::ReadRecord(size_t index) {
  if (index >= descriptors_.size()) {
    return absl::OutOfRangeError(
        absl::StrCat("The checkpoint has ", descriptors_.size(),
                     " state records, so there is no record ", index, "."));
  }
  const proto::CheckpointManifest::StateRecord& record =
      manifest_.records(static_cast<int>(index));
  const absl::string_view bytes =
      state_section_.substr(static_cast<size_t>(record.offset()),
                            static_cast<size_t>(record.size_bytes()));
  if (!is_record_verified_[index]) {
    if (static_cast<uint32_t>(absl::ComputeCrc32c(bytes)) != record.crc32c()) {
      return absl::DataLossError(
          absl::StrCat("The checkpoint file is damaged: state record '",
                       record.name(), "' does not match its checksum."));
    }
    is_record_verified_[index] = true;
  }
  return bytes;
}

}  // namespace litert::lm
