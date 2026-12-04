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

#ifndef THIRD_PARTY_ODML_LITERT_LM_SCHEMA_CORE_LITERTLM_SECTION_INFO_H_
#define THIRD_PARTY_ODML_LITERT_LM_SCHEMA_CORE_LITERTLM_SECTION_INFO_H_

// Parses `SectionInfo` metadata (section types, byte ranges, and SHA-256
// hashes) from the header of a LiteRT-LM file. Unlike `litertlm_section.h`,
// which defines `SectionStreamBase` for streaming section payloads during
// writing/reading, this library only inspects the header metadata and depends
// only on the header schema, FlatBuffers, and absl (not TF Lite, SentencePiece,
// or zlib), so it can be used where the rest of the LiteRT-LM reader isn't
// wanted (e.g. ModelSync and the LiteRT-LM Web SDK's model cache).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "schema/core/litertlm_header_schema_generated.h"

namespace litert {
namespace lm {
namespace schema {

// Summary of one section of a LiteRT-LM file, from its `SectionObject` in the
// header.
struct SectionInfo {
  // Index of the section in the header's section metadata.
  size_t index = 0;
  // Type of the data in the section.
  AnySectionDataType data_type = AnySectionDataType_NONE;
  // Value of the section's "model_type" item; empty if it is not set.
  std::string model_type;
  // Lowercase hex SHA-256 digest of the section's bytes, from its
  // `kSectionSha256Key` item (see litertlm_header.h). Empty if the item is
  // missing, holds the all-zero placeholder, or is not a 64-character hex
  // string.
  std::string sha256;
  // Offset of the first byte of the section in the file.
  uint64_t begin_offset = 0;
  // Offset one past the last byte of the section in the file.
  uint64_t end_offset = 0;

  // Returns the size of the section in bytes.
  uint64_t size() const {
    return end_offset >= begin_offset ? end_offset - begin_offset : 0;
  }
};

// Reads the header end offset from the fixed-size prefix of a LiteRT-LM file
// (see litertlm_header.h). The header end offset is the number of bytes at the
// start of the file that hold the header, so callers that read a file in
// pieces (e.g. with HTTP range requests) can use it to know how many bytes to
// read before calling `ParseSectionInfos`.
//
// Args:
//   prefix: The start of the file. Must hold at least the first
//           `kLitertlmHeaderBeginByteOffset` bytes; extra bytes are ignored.
//
// Returns:
//   The header end offset, or InvalidArgumentError if `prefix` is too short,
//   doesn't start with the LiteRT-LM magic number, or the offset is too small
//   to hold any metadata. The offset comes from the file and has no upper
//   bound, so callers should cap it before allocating or fetching that many
//   bytes.
absl::StatusOr<uint64_t> ReadHeaderEndOffset(absl::string_view prefix);

// Returns the sections listed in `metadata`, in header order.
//
// This neither verifies the FlatBuffer nor checks that sections stay out of the
// header and don't overlap, so `metadata` must already be verified.
// `LitertlmHeader::metadata` from `ReadHeaderFromLiteRTLM` is not. For
// untrusted bytes, use `ParseSectionInfos` instead.
//
// Args:
//   metadata: Verified header metadata.
//
// Returns:
//   The sections (empty if `metadata` has no section metadata), or
//   InvalidArgumentError if `metadata` is null or a section ends before it
//   begins.
absl::StatusOr<std::vector<SectionInfo>> GetSectionInfos(
    const LiteRTLMMetaData* metadata);

// Parses the header at the start of a LiteRT-LM file and returns its sections.
// Unlike `ReadHeaderFromLiteRTLM`, this verifies the FlatBuffer metadata and
// checks that section offsets don't overlap the header or each other, so it can
// be used on untrusted bytes. Because the header does not record the total file
// size, section offsets are not bounded above (`end_offset` and `size()` can be
// arbitrarily large), so callers should bound them against the actual file size
// before allocating or issuing range requests. Reads the header in place if
// `header_bytes` is 8-byte aligned, and copies it otherwise.
//
// Args:
//   header_bytes: The start of the file. Must hold at least the first
//                 `ReadHeaderEndOffset(header_bytes)` bytes; extra bytes are
//                 ignored.
//
// Returns:
//   The sections, in header order. Returns UnimplementedError if the file's
//   major version is not supported, and InvalidArgumentError if the header is
//   truncated, malformed, or too large for a FlatBuffer
//   (`FLATBUFFERS_MAX_BUFFER_SIZE`), or if a section overlaps the header or
//   another section.
absl::StatusOr<std::vector<SectionInfo>> ParseSectionInfos(
    absl::string_view header_bytes);

}  // namespace schema
}  // namespace lm
}  // namespace litert

#endif  // THIRD_PARTY_ODML_LITERT_LM_SCHEMA_CORE_LITERTLM_SECTION_INFO_H_
