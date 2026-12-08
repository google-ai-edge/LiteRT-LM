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

#include "schema/core/litertlm_section_info.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/base.h"  // from @flatbuffers
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_header_schema_generated.h"

namespace litert {
namespace lm {
namespace schema {

namespace {

// Length of a hex SHA-256 digest.
constexpr size_t kSha256HexLength = 64;

// Offset of the major version in the prefix, right after the magic number.
constexpr size_t kMajorVersionByteOffset = sizeof(kLitertlmMagicBytes) - 1;

// Smallest valid header end offset: the prefix plus the FlatBuffer's root
// table offset.
constexpr uint64_t kMinHeaderEndOffset =
    kLitertlmHeaderBeginByteOffset + sizeof(flatbuffers::uoffset_t);

// Reads the little-endian unsigned integer of type `T` at `offset` in `bytes`,
// which the caller must ensure is in bounds. Reads byte by byte so that this
// doesn't depend on the host's byte order or on alignment.
template <typename T>
T LoadLittleEndian(absl::string_view bytes, size_t offset) {
  T value = 0;
  for (size_t i = 0; i < sizeof(T); ++i) {
    value |= static_cast<T>(static_cast<uint8_t>(bytes[offset + i])) << (8 * i);
  }
  return value;
}

// Returns `value` in lowercase if it is a hex SHA-256 digest other than the
// all-zero placeholder, or an empty string otherwise.
std::string NormalizeSectionSha256(absl::string_view value) {
  if (value.size() != kSha256HexLength) return "";
  bool is_placeholder = true;
  for (char c : value) {
    if (!absl::ascii_isxdigit(static_cast<unsigned char>(c))) return "";
    if (c != '0') is_placeholder = false;
  }
  if (is_placeholder) return "";
  return absl::AsciiStrToLower(value);
}

}  // namespace

absl::StatusOr<uint64_t> ReadHeaderEndOffset(absl::string_view prefix) {
  if (prefix.size() < kLitertlmHeaderBeginByteOffset) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "LiteRT-LM header prefix is too short: %d bytes (expected at least "
        "%d bytes).",
        prefix.size(), kLitertlmHeaderBeginByteOffset));
  }
  if (!absl::StartsWith(prefix, kLitertlmMagicBytes)) {
    return absl::InvalidArgumentError(
        "Data does not start with the LITERTLM magic number.");
  }
  uint64_t header_end_offset =
      LoadLittleEndian<uint64_t>(prefix, kLitertlmHeaderEndLocationByteOffset);
  if (header_end_offset < kMinHeaderEndOffset) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Invalid LiteRT-LM header end offset %d (must be at least %d).",
        header_end_offset, kMinHeaderEndOffset));
  }
  return header_end_offset;
}

absl::StatusOr<std::vector<SectionInfo>> GetSectionInfos(
    const LiteRTLMMetaData* metadata) {
  if (metadata == nullptr) {
    return absl::InvalidArgumentError("LiteRT-LM metadata is null.");
  }
  std::vector<SectionInfo> sections;
  if (metadata->section_metadata() == nullptr ||
      metadata->section_metadata()->objects() == nullptr) {
    return sections;
  }
  const auto* objects = metadata->section_metadata()->objects();
  sections.reserve(objects->size());
  for (size_t i = 0; i < objects->size(); ++i) {
    const SectionObject* object = objects->Get(i);
    if (object == nullptr) continue;

    SectionInfo info;
    info.index = i;
    info.data_type = object->data_type();
    info.begin_offset = object->begin_offset();
    info.end_offset = object->end_offset();
    if (info.end_offset < info.begin_offset) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Section %d has invalid offsets: begin_offset (%d) > end_offset "
          "(%d).",
          i, info.begin_offset, info.end_offset));
    }

    if (object->items() != nullptr) {
      for (const KeyValuePair* item : *object->items()) {
        if (item == nullptr || item->key() == nullptr) continue;
        const StringValue* value = item->value_as_StringValue();
        if (value == nullptr || value->value() == nullptr) continue;
        absl::string_view key = item->key()->string_view();
        if (key == kSectionSha256Key) {
          info.sha256 = NormalizeSectionSha256(value->value()->string_view());
        } else if (key == "model_type") {
          info.model_type = value->value()->str();
        }
      }
    }
    sections.push_back(std::move(info));
  }
  return sections;
}

absl::StatusOr<std::vector<SectionInfo>> ParseSectionInfos(
    absl::string_view header_bytes) {
  ABSL_ASSIGN_OR_RETURN(uint64_t header_end_offset,
                        ReadHeaderEndOffset(header_bytes));
  // flatbuffers::Verifier asserts (rather than failing) on buffers of
  // FLATBUFFERS_MAX_BUFFER_SIZE or more, so reject those first.
  if (header_end_offset - kLitertlmHeaderBeginByteOffset >=
      FLATBUFFERS_MAX_BUFFER_SIZE) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "LiteRT-LM header end offset %d is too large.", header_end_offset));
  }
  if (header_bytes.size() < header_end_offset) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "LiteRT-LM header is truncated: got %d bytes, but the header ends at "
        "offset %d.",
        header_bytes.size(), header_end_offset));
  }

  const uint32_t major_version =
      LoadLittleEndian<uint32_t>(header_bytes, kMajorVersionByteOffset);
  if (major_version != LITERTLM_MAJOR_VERSION) {
    return absl::UnimplementedError(
        absl::StrFormat("Unimplemented Error: This reader doesn't support "
                        "version %d, expected version %d.",
                        major_version, LITERTLM_MAJOR_VERSION));
  }

  // The generated accessors read 8-byte fields straight from the buffer, and
  // the Verifier only checks alignment relative to the buffer's start, so copy
  // the header if it isn't 8-byte aligned. (The FlatBuffer starts at offset
  // 32, a multiple of 8.)
  std::unique_ptr<uint64_t[]> aligned_copy;
  if (reinterpret_cast<uintptr_t>(header_bytes.data()) % alignof(uint64_t) !=
      0) {
    aligned_copy = std::make_unique<uint64_t[]>(
        (header_end_offset + sizeof(uint64_t) - 1) / sizeof(uint64_t));
    std::memcpy(aligned_copy.get(), header_bytes.data(), header_end_offset);
    header_bytes = absl::string_view(
        reinterpret_cast<const char*>(aligned_copy.get()), header_end_offset);
  }
  const auto* metadata_bytes = reinterpret_cast<const uint8_t*>(
      header_bytes.data() + kLitertlmHeaderBeginByteOffset);
  flatbuffers::Verifier verifier(
      metadata_bytes, header_end_offset - kLitertlmHeaderBeginByteOffset);
  if (!VerifyLiteRTLMMetaDataBuffer(verifier)) {
    return absl::InvalidArgumentError("Corrupt LiteRT-LM FlatBuffer metadata.");
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<SectionInfo> sections,
                        GetSectionInfos(GetLiteRTLMMetaData(metadata_bytes)));

  // Check that the sections don't overlap the header or each other.
  std::vector<const SectionInfo*> sorted;
  sorted.reserve(sections.size());
  for (const SectionInfo& section : sections) {
    sorted.push_back(&section);
  }
  // Break ties by end offset so that the result doesn't depend on the
  // sections' order in the header, e.g. for an empty section [x, x) and a
  // section [x, y).
  std::sort(sorted.begin(), sorted.end(),
            [](const SectionInfo* a, const SectionInfo* b) {
              return a->begin_offset != b->begin_offset
                         ? a->begin_offset < b->begin_offset
                         : a->end_offset < b->end_offset;
            });
  uint64_t prev_end_offset = header_end_offset;
  for (const SectionInfo* section : sorted) {
    if (section->begin_offset < prev_end_offset) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Section %d [%d, %d) overlaps the header or another section "
          "(header_end_offset=%d, previous section end=%d).",
          section->index, section->begin_offset, section->end_offset,
          header_end_offset, prev_end_offset));
    }
    prev_end_offset = section->end_offset;
  }
  return sections;
}

}  // namespace schema
}  // namespace lm
}  // namespace litert
