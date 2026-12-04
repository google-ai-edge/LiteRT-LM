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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <ios>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/base.h"  // from @flatbuffers
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "runtime/util/test_utils.h"  // NOLINT
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "schema/core/litertlm_read.h"

namespace litert {
namespace lm {
namespace schema {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;

absl::StatusOr<std::string> ReadFileToString(const std::string& filename) {
  const auto input_filename =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/schema/testdata" /
      filename;

  std::ifstream input_stream(input_filename, std::ios::binary);
  if (!input_stream.is_open()) {
    return absl::InternalError(
        absl::StrCat("Could not open file: ", input_filename.string()));
  }

  std::string content;
  content.assign((std::istreambuf_iterator<char>(input_stream)),
                 (std::istreambuf_iterator<char>()));
  return content;
}

// A section to write into a header built by `BuildHeader`.
struct TestSection {
  AnySectionDataType data_type = AnySectionDataType_GenericBinaryData;
  uint64_t begin_offset = 0;
  uint64_t end_offset = 0;
  // Value of the "sha256" item, or nullopt to leave the item out.
  std::optional<std::string> sha256;
  // Value of the "model_type" item, or empty to leave the item out.
  std::string model_type;
};

// Offset of the first test section. Large enough to be past any test header.
constexpr uint64_t kFirstSectionOffset = 16384;

constexpr char kTestSha256[] =
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

// Returns the prefix followed by the FlatBuffer finished in `builder`.
std::string WrapMetadata(const flatbuffers::FlatBufferBuilder& builder,
                         uint32_t major_version);

// Returns the bytes of a LiteRT-LM header (the prefix plus the FlatBuffer
// metadata) that lists `sections`.
std::string BuildHeader(const std::vector<TestSection>& sections,
                        uint32_t major_version = LITERTLM_MAJOR_VERSION) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<SectionObject>> objects;
  for (const TestSection& section : sections) {
    std::vector<KVPair> items;
    if (section.sha256.has_value()) {
      items.push_back(
          CreateKeyValuePair(builder, kSectionSha256Key, *section.sha256));
    }
    if (!section.model_type.empty()) {
      items.push_back(
          CreateKeyValuePair(builder, "model_type", section.model_type));
    }
    objects.push_back(CreateSectionObject(
        builder, builder.CreateVector(items), section.begin_offset,
        section.end_offset, section.data_type));
  }
  auto section_metadata =
      CreateSectionMetadata(builder, builder.CreateVector(objects));
  builder.Finish(
      CreateLiteRTLMMetaData(builder, /*system_metadata=*/0, section_metadata));
  return WrapMetadata(builder, major_version);
}

// Returns the bytes of a LiteRT-LM header whose metadata has no section
// metadata at all.
std::string BuildHeaderWithoutSectionMetadata() {
  flatbuffers::FlatBufferBuilder builder;
  builder.Finish(CreateLiteRTLMMetaData(builder));
  return WrapMetadata(builder, LITERTLM_MAJOR_VERSION);
}

// Returns the prefix followed by the FlatBuffer finished in `builder`.
std::string WrapMetadata(const flatbuffers::FlatBufferBuilder& builder,
                         uint32_t major_version) {
  // The test assumes a little-endian host, like the LiteRT-LM writers.
  std::string header(kLitertlmHeaderBeginByteOffset, '\0');
  std::memcpy(header.data(), kLitertlmMagicBytes, 8);
  const uint32_t versions[] = {major_version, LITERTLM_MINOR_VERSION,
                               LITERTLM_PATCH_VERSION};
  std::memcpy(header.data() + 8, versions, sizeof(versions));
  const uint64_t header_end_offset =
      kLitertlmHeaderBeginByteOffset + builder.GetSize();
  std::memcpy(header.data() + kLitertlmHeaderEndLocationByteOffset,
              &header_end_offset, sizeof(header_end_offset));
  header.append(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                builder.GetSize());
  return header;
}

TEST(LiteRTLMSectionInfoTest, ReadHeaderEndOffset) {
  std::string header = BuildHeader({{.begin_offset = kFirstSectionOffset,
                                     .end_offset = kFirstSectionOffset + 10}});
  EXPECT_THAT(ReadHeaderEndOffset(header), IsOkAndHolds(header.size()));
  // Only the prefix is needed.
  EXPECT_THAT(
      ReadHeaderEndOffset(header.substr(0, kLitertlmHeaderBeginByteOffset)),
      IsOkAndHolds(header.size()));
}

TEST(LiteRTLMSectionInfoTest, ReadHeaderEndOffsetFromFile) {
  ASSERT_OK_AND_ASSIGN(std::string content,
                       ReadFileToString("test_tok_tfl_llm.litertlm"));
  ASSERT_OK_AND_ASSIGN(uint64_t header_end_offset,
                       ReadHeaderEndOffset(content));
  EXPECT_GT(header_end_offset, kLitertlmHeaderBeginByteOffset);
  EXPECT_LT(header_end_offset, content.size());
}

TEST(LiteRTLMSectionInfoTest, ReadHeaderEndOffsetRejectsShortPrefix) {
  std::string header = BuildHeader({});
  EXPECT_THAT(
      ReadHeaderEndOffset(header.substr(0, kLitertlmHeaderBeginByteOffset - 1)),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRTLMSectionInfoTest, ReadHeaderEndOffsetRejectsBadMagic) {
  std::string header = BuildHeader({});
  header[0] = 'X';
  EXPECT_THAT(ReadHeaderEndOffset(header),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRTLMSectionInfoTest, ReadHeaderEndOffsetRejectsTooSmallOffset) {
  std::string header = BuildHeader({});
  const uint64_t header_end_offset = kLitertlmHeaderBeginByteOffset;
  std::memcpy(header.data() + kLitertlmHeaderEndLocationByteOffset,
              &header_end_offset, sizeof(header_end_offset));
  EXPECT_THAT(ReadHeaderEndOffset(header),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosWithHashes) {
  const std::string upper_case_sha256 = absl::AsciiStrToUpper(kTestSha256);
  std::string header = BuildHeader({
      {.data_type = AnySectionDataType_TFLiteModel,
       .begin_offset = kFirstSectionOffset,
       .end_offset = kFirstSectionOffset + 100,
       .sha256 = kTestSha256,
       .model_type = "tf_lite_prefill_decode"},
      {.data_type = AnySectionDataType_SP_Tokenizer,
       .begin_offset = 2 * kFirstSectionOffset,
       .end_offset = 2 * kFirstSectionOffset + 50,
       .sha256 = upper_case_sha256},
  });

  ASSERT_OK_AND_ASSIGN(std::vector<SectionInfo> sections,
                       ParseSectionInfos(header));
  ASSERT_EQ(sections.size(), 2);
  EXPECT_EQ(sections[0].index, 0);
  EXPECT_EQ(sections[0].data_type, AnySectionDataType_TFLiteModel);
  EXPECT_EQ(sections[0].model_type, "tf_lite_prefill_decode");
  EXPECT_EQ(sections[0].sha256, kTestSha256);
  EXPECT_EQ(sections[0].begin_offset, kFirstSectionOffset);
  EXPECT_EQ(sections[0].end_offset, kFirstSectionOffset + 100);
  EXPECT_EQ(sections[0].size(), 100);
  EXPECT_EQ(sections[1].index, 1);
  EXPECT_EQ(sections[1].data_type, AnySectionDataType_SP_Tokenizer);
  EXPECT_EQ(sections[1].model_type, "");
  // Hashes are returned in lowercase.
  EXPECT_EQ(sections[1].sha256, kTestSha256);
  EXPECT_EQ(sections[1].size(), 50);
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosWithPlaceholderHash) {
  std::string header = BuildHeader({{.begin_offset = kFirstSectionOffset,
                                     .end_offset = kFirstSectionOffset + 10,
                                     .sha256 = std::string(64, '0')}});
  ASSERT_OK_AND_ASSIGN(std::vector<SectionInfo> sections,
                       ParseSectionInfos(header));
  ASSERT_EQ(sections.size(), 1);
  EXPECT_EQ(sections[0].sha256, "");
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosWithMissingHash) {
  std::string header = BuildHeader({{.begin_offset = kFirstSectionOffset,
                                     .end_offset = kFirstSectionOffset + 10}});
  ASSERT_OK_AND_ASSIGN(std::vector<SectionInfo> sections,
                       ParseSectionInfos(header));
  ASSERT_EQ(sections.size(), 1);
  EXPECT_EQ(sections[0].sha256, "");
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosWithMalformedHashes) {
  std::string non_hex_sha256 = kTestSha256;
  non_hex_sha256[10] = 'g';
  std::string header = BuildHeader({
      {.begin_offset = kFirstSectionOffset,
       .end_offset = kFirstSectionOffset + 10,
       .sha256 = std::string(kTestSha256).substr(1)},
      {.begin_offset = 2 * kFirstSectionOffset,
       .end_offset = 2 * kFirstSectionOffset + 10,
       .sha256 = non_hex_sha256},
  });
  ASSERT_OK_AND_ASSIGN(std::vector<SectionInfo> sections,
                       ParseSectionInfos(header));
  ASSERT_EQ(sections.size(), 2);
  EXPECT_EQ(sections[0].sha256, "");
  EXPECT_EQ(sections[1].sha256, "");
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosIgnoresBytesAfterHeader) {
  std::string header = BuildHeader({{.begin_offset = kFirstSectionOffset,
                                     .end_offset = kFirstSectionOffset + 10,
                                     .sha256 = kTestSha256}});
  std::string file = header + std::string(1000, 'x');
  ASSERT_OK_AND_ASSIGN(std::vector<SectionInfo> sections,
                       ParseSectionInfos(file));
  ASSERT_EQ(sections.size(), 1);
  EXPECT_EQ(sections[0].sha256, kTestSha256);
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosMatchesReadHeaderFromFile) {
  ASSERT_OK_AND_ASSIGN(std::string content,
                       ReadFileToString("test_tok_tfl_llm.litertlm"));
  LitertlmHeader header;
  ASSERT_OK(ReadHeaderFromLiteRTLM(content.data(), content.size(), &header));
  const auto* objects = header.metadata->section_metadata()->objects();

  ASSERT_OK_AND_ASSIGN(std::vector<SectionInfo> sections,
                       ParseSectionInfos(content));
  ASSERT_EQ(sections.size(), objects->size());
  for (size_t i = 0; i < sections.size(); ++i) {
    EXPECT_EQ(sections[i].index, i);
    EXPECT_EQ(sections[i].data_type, objects->Get(i)->data_type());
    EXPECT_EQ(sections[i].begin_offset, objects->Get(i)->begin_offset());
    EXPECT_EQ(sections[i].end_offset, objects->Get(i)->end_offset());
  }

  ASSERT_OK_AND_ASSIGN(std::vector<SectionInfo> sections_from_metadata,
                       GetSectionInfos(header.metadata));
  ASSERT_EQ(sections_from_metadata.size(), sections.size());
  for (size_t i = 0; i < sections.size(); ++i) {
    EXPECT_EQ(sections_from_metadata[i].begin_offset, sections[i].begin_offset);
    EXPECT_EQ(sections_from_metadata[i].end_offset, sections[i].end_offset);
    EXPECT_EQ(sections_from_metadata[i].sha256, sections[i].sha256);
  }
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosRejectsBadMagic) {
  std::string header = BuildHeader({{.begin_offset = kFirstSectionOffset,
                                     .end_offset = kFirstSectionOffset + 10}});
  std::memcpy(header.data(), "NOTALITE", 8);
  EXPECT_THAT(ParseSectionInfos(header),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosRejectsTruncatedHeader) {
  std::string header = BuildHeader({{.begin_offset = kFirstSectionOffset,
                                     .end_offset = kFirstSectionOffset + 10}});
  EXPECT_THAT(ParseSectionInfos(header.substr(0, header.size() - 1)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseSectionInfos(header.substr(0, 16)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseSectionInfos(""),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosRejectsUnsupportedMajorVersion) {
  std::string header = BuildHeader({{.begin_offset = kFirstSectionOffset,
                                     .end_offset = kFirstSectionOffset + 10}},
                                   LITERTLM_MAJOR_VERSION + 1);
  EXPECT_THAT(ParseSectionInfos(header),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosRejectsCorruptMetadata) {
  std::string header = BuildHeader({{.begin_offset = kFirstSectionOffset,
                                     .end_offset = kFirstSectionOffset + 10}});
  // Point the FlatBuffer's root table offset past the end of the buffer.
  const uint32_t bad_root_offset = 0xFFFFFF;
  std::memcpy(header.data() + kLitertlmHeaderBeginByteOffset, &bad_root_offset,
              sizeof(bad_root_offset));
  EXPECT_THAT(ParseSectionInfos(header),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosRejectsSectionInHeader) {
  std::string header =
      BuildHeader({{.begin_offset = 8, .end_offset = kFirstSectionOffset}});
  EXPECT_THAT(ParseSectionInfos(header),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosRejectsOverlappingSections) {
  std::string header = BuildHeader({
      {.begin_offset = kFirstSectionOffset,
       .end_offset = kFirstSectionOffset + 100},
      {.begin_offset = kFirstSectionOffset + 50,
       .end_offset = kFirstSectionOffset + 150},
  });
  EXPECT_THAT(ParseSectionInfos(header),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRTLMSectionInfoTest,
     ParseSectionInfosRejectsSectionEndingBeforeBegin) {
  std::string header = BuildHeader({{.begin_offset = kFirstSectionOffset + 10,
                                     .end_offset = kFirstSectionOffset}});
  EXPECT_THAT(ParseSectionInfos(header),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosAcceptsAdjacentSections) {
  std::string header = BuildHeader({
      {.begin_offset = kFirstSectionOffset,
       .end_offset = kFirstSectionOffset + 100},
      {.begin_offset = kFirstSectionOffset + 100,
       .end_offset = kFirstSectionOffset + 200},
  });
  ASSERT_OK_AND_ASSIGN(std::vector<SectionInfo> sections,
                       ParseSectionInfos(header));
  EXPECT_EQ(sections.size(), 2);
}

TEST(LiteRTLMSectionInfoTest,
     ParseSectionInfosAcceptsEmptySectionAtStartOfAnotherInEitherOrder) {
  const TestSection empty = {.begin_offset = kFirstSectionOffset,
                             .end_offset = kFirstSectionOffset};
  const TestSection nonempty = {.begin_offset = kFirstSectionOffset,
                                .end_offset = kFirstSectionOffset + 10};
  EXPECT_OK(ParseSectionInfos(BuildHeader({empty, nonempty})));
  EXPECT_OK(ParseSectionInfos(BuildHeader({nonempty, empty})));
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosAcceptsSectionAtHeaderEnd) {
  // The header's size doesn't depend on the offsets' values, so build it once
  // to learn where it ends, then again with the section starting there.
  const uint64_t header_end_offset =
      BuildHeader({{.begin_offset = kFirstSectionOffset,
                    .end_offset = kFirstSectionOffset + 10}})
          .size();
  std::string header = BuildHeader({{.begin_offset = header_end_offset,
                                     .end_offset = header_end_offset + 10}});
  ASSERT_EQ(header.size(), header_end_offset);
  ASSERT_OK_AND_ASSIGN(std::vector<SectionInfo> sections,
                       ParseSectionInfos(header));
  ASSERT_EQ(sections.size(), 1);
  EXPECT_EQ(sections[0].begin_offset, header_end_offset);
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosWithoutSectionMetadata) {
  EXPECT_THAT(ParseSectionInfos(BuildHeaderWithoutSectionMetadata()),
              IsOkAndHolds(::testing::IsEmpty()));
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosAcceptsUnalignedBytes) {
  std::string header = BuildHeader({{.begin_offset = kFirstSectionOffset,
                                     .end_offset = kFirstSectionOffset + 10,
                                     .sha256 = kTestSha256}});
  // Put the header at an odd offset in a larger buffer.
  std::string buffer = "x" + header;
  absl::string_view unaligned = absl::string_view(buffer).substr(1);
  ASSERT_NE(reinterpret_cast<uintptr_t>(unaligned.data()) % alignof(uint64_t),
            0);
  ASSERT_OK_AND_ASSIGN(std::vector<SectionInfo> sections,
                       ParseSectionInfos(unaligned));
  ASSERT_EQ(sections.size(), 1);
  EXPECT_EQ(sections[0].begin_offset, kFirstSectionOffset);
  EXPECT_EQ(sections[0].sha256, kTestSha256);
}

TEST(LiteRTLMSectionInfoTest, ParseSectionInfosRejectsTooLargeHeaderEndOffset) {
  std::string header = BuildHeader({{.begin_offset = kFirstSectionOffset,
                                     .end_offset = kFirstSectionOffset + 10}});
  const uint64_t too_large =
      kLitertlmHeaderBeginByteOffset + FLATBUFFERS_MAX_BUFFER_SIZE;
  std::memcpy(header.data() + kLitertlmHeaderEndLocationByteOffset, &too_large,
              sizeof(too_large));
  EXPECT_THAT(ParseSectionInfos(header),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRTLMSectionInfoTest, GetSectionInfosRejectsNullMetadata) {
  EXPECT_THAT(GetSectionInfos(nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace schema
}  // namespace lm
}  // namespace litert
