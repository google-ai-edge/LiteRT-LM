// Copyright 2025 The ODML Authors.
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

#include "schema/core/litertlm_read.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/base.h"  // from @flatbuffers
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "sentencepiece_processor.h"  // from @sentencepiece
#include "tflite/model_builder.h"  // from @litert

namespace litert {
namespace lm {
namespace schema {
namespace {

absl::StatusOr<std::string> ReadFileToString(const std::string& filename) {
  const auto input_filename =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/schema/testdata" /
      filename;

  // Binary mode: text mode changes the bytes of a binary file on Windows.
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

// Returns the content of a text file with every line ending in "\n". A Git
// checkout on Windows can store the lines of a text file with "\r\n" endings.
absl::StatusOr<std::string> ReadTextFileToString(const std::string& filename) {
  absl::StatusOr<std::string> content = ReadFileToString(filename);
  if (!content.ok()) {
    return content.status();
  }
  return absl::StrReplaceAll(*content, {{"\r\n", "\n"}});
}

// The size of the part of a LiteRT-LM file before the header FlatBuffer: the
// magic number, the version, the padding and the header end offset.
constexpr uint64_t kHeaderPreambleSize = 32;

// Returns the first bytes of a LiteRT-LM file whose header FlatBuffer is
// `metadata` and whose header end offset is `header_end_offset`.
std::string MakeFileHeader(absl::string_view metadata,
                           uint64_t header_end_offset) {
  std::string bytes = "LITERTLM";
  for (uint32_t version : {LITERTLM_MAJOR_VERSION, LITERTLM_MINOR_VERSION,
                           LITERTLM_PATCH_VERSION}) {
    bytes.append(reinterpret_cast<const char*>(&version), sizeof(version));
  }
  bytes.append(4, '\0');  // Padding.
  bytes.append(reinterpret_cast<const char*>(&header_end_offset),
               sizeof(header_end_offset));
  bytes.append(metadata);
  return bytes;
}

// As above, with the header ending at the end of `metadata`.
std::string MakeFileHeader(absl::string_view metadata) {
  return MakeFileHeader(metadata, kHeaderPreambleSize + metadata.size());
}

// Returns the bytes of the FlatBuffer that `builder` has finished.
std::string FinishedBytes(const flatbuffers::FlatBufferBuilder& builder) {
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

// Returns a header FlatBuffer that has one section.
std::string MakeMetadataWithOneSection() {
  flatbuffers::FlatBufferBuilder builder;
  const flatbuffers::Offset<SectionObject> section = CreateSectionObject(
      builder, /*items=*/0, /*begin_offset=*/16384, /*end_offset=*/16484,
      AnySectionDataType_GenericBinaryData);
  builder.Finish(CreateLiteRTLMMetaData(
      builder, /*system_metadata=*/0,
      CreateSectionMetadata(builder, builder.CreateVector(&section, 1))));
  return FinishedBytes(builder);
}

TEST(LiteRTLMReadTest, IsLiteRTLMFileValidFile) {
  ASSERT_OK_AND_ASSIGN(std::string content,
                       ReadFileToString("test_tok_tfl_llm.litertlm"));
  EXPECT_TRUE(IsLiteRTLMFile(content));

  std::istringstream stream(content);
  EXPECT_TRUE(IsLiteRTLMFile(stream));
}

TEST(LiteRTLMReadTest, IsLiteRTLMFileInvalidFile) {
  ASSERT_OK_AND_ASSIGN(std::string content,
                       ReadFileToString("attention.tflite"));
  EXPECT_FALSE(IsLiteRTLMFile(content));

  std::istringstream stream(content);
  EXPECT_FALSE(IsLiteRTLMFile(stream));
}

TEST(LiteRTLMReadTest, HeaderReadFile) {
  const auto input_filename =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/schema/testdata/test_tok_tfl_llm.litertlm";

  LitertlmHeader header;

  absl::Status status =
      ReadHeaderFromLiteRTLM(input_filename.string(), &header);

  ASSERT_OK(status);
  const LiteRTLMMetaData* metadata = header.metadata;
  auto system_metadata = metadata->system_metadata();
  ASSERT_TRUE(!!system_metadata);
  auto entries = system_metadata->entries();
  ASSERT_TRUE(!!entries);         // Ensure entries is not null
  ASSERT_EQ(entries->size(), 2);  // Check the number of key-value pairs.
}

TEST(LiteRTLMReadTest, HeaderReadIstream) {
  const auto input_filename =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/schema/testdata/test_tok_tfl_llm.litertlm";

  LitertlmHeader header;

  std::ifstream input_file_stream(input_filename, std::ios::binary);
  ASSERT_TRUE(input_file_stream.is_open());
  absl::Status status = ReadHeaderFromLiteRTLM(input_file_stream, &header);
  ASSERT_TRUE(status.ok());
  const LiteRTLMMetaData* metadata = header.metadata;
  auto system_metadata = metadata->system_metadata();
  ASSERT_TRUE(!!system_metadata);
  auto entries = system_metadata->entries();
  ASSERT_TRUE(!!entries);         // Ensure entries is not null
  ASSERT_EQ(entries->size(), 2);  // Check the number of key-value pairs.
}

TEST(LiteRTLMReadTest, HeaderReadVerifiedHeader) {
  std::istringstream stream(MakeFileHeader(MakeMetadataWithOneSection()));

  LitertlmHeader header;
  ASSERT_OK(ReadHeaderFromLiteRTLM(stream, &header));
  ASSERT_NE(header.metadata, nullptr);
  ASSERT_NE(header.metadata->section_metadata(), nullptr);
  EXPECT_EQ(header.metadata->section_metadata()->objects()->size(), 1);
}

TEST(LiteRTLMReadTest, HeaderReadRejectsBytesThatAreNotAFlatBuffer) {
  // The first 4 bytes of a FlatBuffer are the offset of its root table. Here
  // that offset is 0xFFFFFFFF, far outside the 64-byte header.
  std::istringstream stream(MakeFileHeader(std::string(64, '\xff')));

  LitertlmHeader header;
  absl::Status status = ReadHeaderFromLiteRTLM(stream, &header);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), ::testing::HasSubstr("FlatBuffer is corrupt"));
}

TEST(LiteRTLMReadTest, HeaderReadRejectsVectorLengthPastEndOfHeader) {
  std::string metadata = MakeMetadataWithOneSection();
  // A FlatBuffers vector starts with its length. Overwrite the length of the
  // section vector with one that extends the vector far past the end of the
  // header.
  const auto* sections =
      GetLiteRTLMMetaData(metadata.data())->section_metadata()->objects();
  const size_t length_offset =
      reinterpret_cast<const char*>(sections) - metadata.data();
  const uint32_t oversized_length = 0x7FFFFFFF;
  std::memcpy(&metadata[length_offset], &oversized_length,
              sizeof(oversized_length));
  std::istringstream stream(MakeFileHeader(metadata));

  LitertlmHeader header;
  absl::Status status = ReadHeaderFromLiteRTLM(stream, &header);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), ::testing::HasSubstr("FlatBuffer is corrupt"));
}

TEST(LiteRTLMReadTest, HeaderReadRejectsMissingSectionMetadata) {
  flatbuffers::FlatBufferBuilder builder;
  builder.Finish(CreateLiteRTLMMetaData(builder));
  std::istringstream stream(MakeFileHeader(FinishedBytes(builder)));

  LitertlmHeader header;
  absl::Status status = ReadHeaderFromLiteRTLM(stream, &header);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(),
              ::testing::HasSubstr("section metadata is missing"));
}

TEST(LiteRTLMReadTest, HeaderReadRejectsMaxUint64HeaderEndOffset) {
  // The header end offset is UINT64_MAX, and no header bytes follow.
  std::istringstream stream(
      MakeFileHeader(/*metadata=*/"", std::numeric_limits<uint64_t>::max()));

  LitertlmHeader header;
  absl::Status status = ReadHeaderFromLiteRTLM(stream, &header);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), ::testing::HasSubstr("header is too large"));
}

TEST(LiteRTLMReadTest, HeaderReadRejectsHeaderAboveTheSizeLimit) {
  // The header end offset claims a header of 64 MiB + 1 byte, which is small
  // enough for a FlatBuffer but above the limit of the reader.
  std::istringstream stream(MakeFileHeader(
      /*metadata=*/"", kHeaderPreambleSize + uint64_t{64} * 1024 * 1024 + 1));

  LitertlmHeader header;
  absl::Status status = ReadHeaderFromLiteRTLM(stream, &header);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), ::testing::HasSubstr("header is too large"));
}

TEST(LiteRTLMReadTest, HeaderReadRejectsFileShorterThanItsHeader) {
  // The header end offset claims a 32 MiB header, which is within the limit,
  // but only a few header bytes follow.
  std::istringstream stream(MakeFileHeader(
      /*metadata=*/"abcd", kHeaderPreambleSize + uint64_t{32} * 1024 * 1024));

  LitertlmHeader header;
  absl::Status status = ReadHeaderFromLiteRTLM(stream, &header);
  EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
  EXPECT_THAT(status.message(),
              ::testing::HasSubstr("Failed to read header data"));
  EXPECT_EQ(header.metadata, nullptr);
}

TEST(LiteRTLMReadTest, TokenizerRead) {
  const auto input_filename =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/schema/testdata/test_tok_tfl_llm.litertlm";

  sentencepiece::SentencePieceProcessor sp_proc;
  absl::Status result =
      ReadSPTokenizerFromSection(input_filename.string(), 0, &sp_proc);
  ASSERT_OK(result);
}

TEST(LiteRTLMReadTest, LlmMetadataRead) {
  using litert::lm::proto::LlmMetadata;
  const auto input_filename =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/schema/testdata/test_tok_tfl_llm.litertlm";

  LlmMetadata params;
  absl::Status result =
      ReadLlmMetadataFromSection(input_filename.string(), 2, &params);
  ASSERT_OK(result);
}

TEST(LiteRTLMReadTest, TFLiteRead) {
  const auto input_filename =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/schema/testdata/test_tok_tfl_llm.litertlm";

  std::unique_ptr<tflite::FlatBufferModel> model;
  std::unique_ptr<MemoryMappedFile> mapped_file;
  absl::Status result = ReadTFLiteFileFromSection(input_filename.string(), 1,
                                                  &model, &mapped_file);
  ASSERT_OK(result);
  // Verify that buffer backing TFLite is still valid and reading data works.
  ASSERT_EQ(model->GetModel()->subgraphs()->size(), 1);
}

// NB: This API is only available on non-Windows platforms.
#if !defined(WIN32) && !defined(_WIN32) && !defined(__WIN32__) && \
    !defined(__NT__) && !defined(_WIN64)
TEST(LiteRTLMReadTest, TFLiteReadOwnedAllocation) {
  const auto input_filename =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/schema/testdata/test_tok_tfl_llm.litertlm";

  std::unique_ptr<tflite::FlatBufferModel> model;
  absl::Status result =
      ReadTFLiteFileFromSection(input_filename.string(), 1, &model);
  ASSERT_TRUE(result.ok());
  // Verify that buffer backing TFLite is still valid and reading data works.
  ASSERT_EQ(model->GetModel()->subgraphs()->size(), 1);
}
#endif

TEST(LiteRTLMReadTest, TFLiteReadBinaryData) {
  const auto input_filename =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/schema/testdata/test_tok_tfl_llm.litertlm";

  std::vector<uint8_t> data;
  absl::Status result =
      ReadBinaryDataFromSection(input_filename.string(), 3, &data);
  ASSERT_OK(result);
  EXPECT_EQ(std::string(reinterpret_cast<char*>(data.data()), data.size()),
            "Dummy Binary Data Content");
}

TEST(LiteRTLMReadTest, TFLiteReadAny) {
  const auto input_filename =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/schema/testdata/test_tok_tfl_llm.litertlm";

  std::unique_ptr<tflite::FlatBufferModel> tflite_model;
  std::unique_ptr<MemoryMappedFile> mapped_file;
  absl::Status result =
      ReadAnyTFLiteFile(input_filename.string(), &tflite_model, &mapped_file);
  ASSERT_OK(result);
}

TEST(LiteRTLMReadTest, TFLiteRead_InvalidSection) {
  const auto input_filename =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/schema/testdata/test_tok_tfl_llm.litertlm";

  std::unique_ptr<tflite::FlatBufferModel> tflite_model;
  std::unique_ptr<MemoryMappedFile> mapped_file;
  absl::Status result = ReadTFLiteFileFromSection(input_filename.string(), 0,
                                                  &tflite_model, &mapped_file);
  ASSERT_FALSE(result.ok());
  ASSERT_EQ(result.code(), absl::StatusCode::kInvalidArgument);
}

TEST(LiteRTLMReadTest, TFLiteRead_HFTokenizer) {
  const auto input_filename =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/schema/testdata/test_hf_tokenizer.litertlm";

  ASSERT_OK_AND_ASSIGN(std::string expected_tokenizer_json,
                       ReadTextFileToString("tokenizer.json"));

  std::string actual_tokenizer_json;
  absl::Status result =
      ReadAnyHfTokenizerJson(input_filename.string(), &actual_tokenizer_json);
  ASSERT_OK(result);
  EXPECT_EQ(actual_tokenizer_json, expected_tokenizer_json);
}

TEST(LiteRTLMReadTest, DecompressData_InvalidSize) {
  uint64_t huge_size = 2ULL << 30;  // 2 GB
  std::vector<uint8_t> output;
  absl::Status status = DecompressData(
      reinterpret_cast<const uint8_t*>(&huge_size), sizeof(uint64_t), &output);
  ASSERT_FALSE(status.ok());
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(),
              ::testing::HasSubstr("exceeds maximum allowed size"));
}

TEST(LiteRTLMReadTest, HeaderBufferConstructorAndMove) {
  const auto input_filename =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/schema/testdata/test_tok_tfl_llm.litertlm";
  LitertlmHeader source;
  ASSERT_OK(ReadHeaderFromLiteRTLM(input_filename.string(), &source));
  const uint8_t* raw_buffer = source.buffer.get();
  ASSERT_NE(raw_buffer, nullptr);

  LitertlmHeader owned(std::move(source.buffer));
  ASSERT_EQ(owned.buffer.get(), raw_buffer);
  ASSERT_NE(owned.metadata, nullptr);
  EXPECT_EQ(owned.metadata->system_metadata()->entries()->size(), 2);
  owned.major_version = 1;
  owned.minor_version = 2;
  owned.patch_version = 3;

  LitertlmHeader moved(std::move(owned));
  EXPECT_EQ(moved.buffer.get(), raw_buffer);
  EXPECT_NE(moved.metadata, nullptr);
  EXPECT_EQ(moved.major_version, 1);
  EXPECT_EQ(moved.minor_version, 2);
  EXPECT_EQ(moved.patch_version, 3);

  LitertlmHeader assigned;
  assigned = std::move(moved);
  EXPECT_EQ(assigned.buffer.get(), raw_buffer);
  EXPECT_NE(assigned.metadata, nullptr);
  EXPECT_EQ(assigned.major_version, 1);
  EXPECT_EQ(assigned.minor_version, 2);
  EXPECT_EQ(assigned.patch_version, 3);
}

// The location of a section in a file made by `MakeHeaderFlatbuffer()`.
struct SectionRange {
  uint64_t begin_offset;
  uint64_t end_offset;
};

// Returns a header flatbuffer that declares `sections`. With
// `has_section_metadata` false, the flatbuffer has no section metadata at all.
std::string MakeHeaderFlatbuffer(const std::vector<SectionRange>& sections,
                                 bool has_section_metadata = true) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<SectionObject>> section_offsets;
  for (const SectionRange& section : sections) {
    section_offsets.push_back(CreateSectionObject(
        builder, /*items=*/{}, section.begin_offset, section.end_offset,
        AnySectionDataType_GenericBinaryData));
  }
  flatbuffers::Offset<SectionMetadata> section_metadata_offset;
  if (has_section_metadata) {
    section_metadata_offset =
        CreateSectionMetadata(builder, builder.CreateVector(section_offsets));
  }
  builder.Finish(CreateLiteRTLMMetaData(builder, /*system_metadata=*/{},
                                        section_metadata_offset));
  return FinishedBytes(builder);
}

// Returns `value` as `num_bytes` little-endian bytes.
std::string LittleEndian(uint64_t value, int num_bytes) {
  std::string bytes;
  for (int i = 0; i < num_bytes; ++i) {
    bytes.push_back(static_cast<char>((value >> (8 * i)) & 0xFF));
  }
  return bytes;
}

// Returns the first bytes of a LiteRT-LM file: the preamble followed by
// `header_flatbuffer`. `header_end_offset` defaults to the offset just past
// the flatbuffer.
std::string MakeFilePrefix(
    absl::string_view header_flatbuffer,
    uint32_t major_version = LITERTLM_MAJOR_VERSION,
    std::optional<uint64_t> header_end_offset = std::nullopt) {
  return absl::StrCat(
      "LITERTLM", LittleEndian(major_version, 4),
      LittleEndian(LITERTLM_MINOR_VERSION, 4),
      LittleEndian(LITERTLM_PATCH_VERSION, 4), LittleEndian(0, 4),
      LittleEndian(header_end_offset.value_or(kLitertlmHeaderBeginByteOffset +
                                              header_flatbuffer.size()),
                   8),
      header_flatbuffer);
}

// Matches an InvalidArgumentError whose message contains `message`.
auto IsInvalidArgument(absl::string_view message) {
  return ::testing::status::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr(message));
}

// Reads and verifies the header of a file whose first bytes are `prefix` and
// whose size is `file_size`, if that is known.
absl::Status ReadVerifiedHeader(absl::string_view prefix,
                                std::optional<uint64_t> file_size,
                                LitertlmHeader* header) {
  return ReadHeaderFromLiteRTLM(prefix.data(), prefix.size(), header,
                                {.verify = true, .file_size = file_size});
}

// Writes `content` to a file named `name` in the test's temporary directory
// and returns its path.
std::string WriteTempFile(absl::string_view name, absl::string_view content) {
  const std::string path =
      (std::filesystem::path(::testing::TempDir()) / std::string(name))
          .string();
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(content.data(), content.size());
  return path;
}

TEST(LiteRTLMReadTest, HeaderIsNotVerifiedByDefault) {
  // A section that ends before it begins.
  const std::string prefix =
      MakeFilePrefix(MakeHeaderFlatbuffer({{1500, 1000}}));

  LitertlmHeader header;
  EXPECT_OK(ReadHeaderFromLiteRTLM(prefix.data(), prefix.size(), &header));
  EXPECT_EQ(header.header_end_offset, prefix.size());
}

TEST(LiteRTLMReadTest, TruncatedHeaderIsInvalidInputOnlyWhenVerified) {
  const std::string prefix = MakeFilePrefix(MakeHeaderFlatbuffer({}));
  const absl::string_view truncated =
      absl::string_view(prefix).substr(0, prefix.size() - 1);

  LitertlmHeader header;
  EXPECT_THAT(
      ReadHeaderFromLiteRTLM(truncated.data(), truncated.size(), &header),
      ::testing::status::StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(
      ReadVerifiedHeader(truncated, /*file_size=*/std::nullopt, &header),
      IsInvalidArgument("Failed to read header data"));
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderFromAStream) {
  const std::string prefix =
      MakeFilePrefix(MakeHeaderFlatbuffer({{1000, 1500}}));
  LitertlmHeader header;

  std::istringstream stream(prefix);
  ASSERT_OK(ReadHeaderFromLiteRTLM(stream, &header,
                                   {.verify = true, .file_size = 1500}));
  EXPECT_EQ(header.metadata->section_metadata()->objects()->size(), 1);

  std::istringstream stream_of_a_shorter_file(prefix);
  EXPECT_THAT(ReadHeaderFromLiteRTLM(stream_of_a_shorter_file, &header,
                                     {.verify = true, .file_size = 1499}),
              IsInvalidArgument("section 0 covers [1000, 1500)"));
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderFromAPathUsesTheSizeOfTheFile) {
  // The header declares one section, which ends at offset 1500.
  std::string content = MakeFilePrefix(MakeHeaderFlatbuffer({{1000, 1500}}));
  LitertlmHeader header;

  content.resize(1500, '\0');
  const std::string path = WriteTempFile("whole.litertlm", content);
  EXPECT_OK(ReadHeaderFromLiteRTLM(path, &header, {.verify = true}));

  content.resize(1499);
  const std::string short_path = WriteTempFile("cut_short.litertlm", content);
  EXPECT_THAT(ReadHeaderFromLiteRTLM(short_path, &header, {.verify = true}),
              IsInvalidArgument("section 0 covers [1000, 1500)"));
  EXPECT_OK(ReadHeaderFromLiteRTLM(short_path, &header));
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderWithoutAFileSizeAcceptsAnySectionEnd) {
  LitertlmHeader header;

  const std::string prefix =
      MakeFilePrefix(MakeHeaderFlatbuffer({{1000, uint64_t{1} << 40}}));
  EXPECT_OK(ReadVerifiedHeader(prefix, /*file_size=*/std::nullopt, &header));

  // A section must still lie after the header.
  const std::string overlapping =
      MakeFilePrefix(MakeHeaderFlatbuffer({{16, 1000}}));
  EXPECT_THAT(
      ReadVerifiedHeader(overlapping, /*file_size=*/std::nullopt, &header),
      IsInvalidArgument("section 0 covers [16, 1000)"));
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderAcceptsFilesOfTheModelBuilder) {
  for (const char* filename :
       {"test_tok_tfl_llm.litertlm", "test_tokenizer_tflite.litertlm",
        "test_hf_tokenizer.litertlm"}) {
    SCOPED_TRACE(filename);
    ASSERT_OK_AND_ASSIGN(std::string content, ReadFileToString(filename));
    LitertlmHeader expected_header;
    ASSERT_OK(ReadHeaderFromLiteRTLM(content.data(), content.size(),
                                     &expected_header));

    LitertlmHeader header;
    ASSERT_OK(
        ReadVerifiedHeader(absl::string_view(content).substr(0, 16 * 1024),
                           content.size(), &header));

    EXPECT_EQ(header.major_version, expected_header.major_version);
    EXPECT_EQ(header.minor_version, expected_header.minor_version);
    EXPECT_EQ(header.patch_version, expected_header.patch_version);
    EXPECT_EQ(header.header_end_offset, expected_header.header_end_offset);
    EXPECT_GT(header.header_end_offset, kLitertlmHeaderBeginByteOffset);
    EXPECT_LE(header.header_end_offset, kLitertlmBlockSizeBytes);
    const auto& expected_sections =
        *expected_header.metadata->section_metadata()->objects();
    const auto& sections = *header.metadata->section_metadata()->objects();
    ASSERT_EQ(sections.size(), expected_sections.size());
    for (flatbuffers::uoffset_t i = 0; i < sections.size(); ++i) {
      EXPECT_EQ(sections.Get(i)->data_type(),
                expected_sections.Get(i)->data_type());
      EXPECT_EQ(sections.Get(i)->begin_offset(),
                expected_sections.Get(i)->begin_offset());
      EXPECT_EQ(sections.Get(i)->end_offset(),
                expected_sections.Get(i)->end_offset());
    }
  }
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderReturnsTheDeclaredSections) {
  const std::string prefix =
      MakeFilePrefix(MakeHeaderFlatbuffer({{1000, 1500}, {2000, 2000}}));

  LitertlmHeader header;
  ASSERT_OK(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header));

  EXPECT_EQ(header.major_version, LITERTLM_MAJOR_VERSION);
  EXPECT_EQ(header.minor_version, LITERTLM_MINOR_VERSION);
  EXPECT_EQ(header.patch_version, LITERTLM_PATCH_VERSION);
  const auto& sections = *header.metadata->section_metadata()->objects();
  ASSERT_EQ(sections.size(), 2);
  EXPECT_EQ(sections.Get(0)->begin_offset(), 1000);
  EXPECT_EQ(sections.Get(0)->end_offset(), 1500);
  EXPECT_EQ(sections.Get(1)->begin_offset(), 2000);
  EXPECT_EQ(sections.Get(1)->end_offset(), 2000);
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderRejectsAFileThatEndsInThePreamble) {
  const std::string prefix = MakeFilePrefix(MakeHeaderFlatbuffer({}));

  LitertlmHeader header;
  EXPECT_THAT(ReadVerifiedHeader(absl::string_view(prefix).substr(0, 31),
                                 /*file_size=*/31, &header),
              IsInvalidArgument("Failed to read header end offset"));
  EXPECT_THAT(ReadVerifiedHeader(absl::string_view(prefix).substr(0, 19),
                                 /*file_size=*/19, &header),
              IsInvalidArgument("Failed to read version bytes"));
  EXPECT_THAT(ReadVerifiedHeader("", /*file_size=*/0, &header),
              IsInvalidArgument("Invalid magic number"));
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderRejectsWrongMagicBytes) {
  std::string prefix = MakeFilePrefix(MakeHeaderFlatbuffer({}));
  prefix[0] = 'X';

  LitertlmHeader header;
  EXPECT_THAT(ReadVerifiedHeader(prefix, prefix.size(), &header),
              IsInvalidArgument("Invalid magic number"));
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderRejectsAnotherMajorVersion) {
  const std::string prefix =
      MakeFilePrefix(MakeHeaderFlatbuffer({}), LITERTLM_MAJOR_VERSION + 1);

  LitertlmHeader header;
  EXPECT_THAT(ReadVerifiedHeader(prefix, prefix.size(), &header),
              ::testing::status::StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderRejectsAHeaderEndOutsideThePrefix) {
  const std::string flatbuffer = MakeHeaderFlatbuffer({});
  LitertlmHeader header;

  // The header would end inside the preamble.
  std::string prefix = MakeFilePrefix(flatbuffer, LITERTLM_MAJOR_VERSION,
                                      /*header_end_offset=*/31);
  EXPECT_THAT(ReadVerifiedHeader(prefix, prefix.size(), &header),
              IsInvalidArgument("smaller than current position"));

  // The header would end past the bytes that were passed in.
  prefix = MakeFilePrefix(flatbuffer, LITERTLM_MAJOR_VERSION,
                          /*header_end_offset=*/32 + flatbuffer.size() + 1);
  EXPECT_THAT(ReadVerifiedHeader(prefix, /*file_size=*/1 << 20, &header),
              IsInvalidArgument("Failed to read header data"));

  // The header would end past the end of the file.
  prefix = MakeFilePrefix(flatbuffer);
  EXPECT_THAT(
      ReadVerifiedHeader(prefix, /*file_size=*/prefix.size() - 1, &header),
      IsInvalidArgument("past the end of the file"));

  // A huge offset must not lead to a huge allocation.
  prefix = MakeFilePrefix(flatbuffer, LITERTLM_MAJOR_VERSION,
                          /*header_end_offset=*/uint64_t{1} << 62);
  EXPECT_THAT(
      ReadVerifiedHeader(prefix, /*file_size=*/uint64_t{1} << 63, &header),
      IsInvalidArgument("must end within the first 16384 bytes"));
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderReturnsWhereTheHeaderEnds) {
  const std::string flatbuffer = MakeHeaderFlatbuffer({});
  const std::string prefix = MakeFilePrefix(flatbuffer);

  LitertlmHeader header;
  ASSERT_OK(ReadVerifiedHeader(prefix, prefix.size(), &header));

  EXPECT_EQ(header.header_end_offset,
            kLitertlmHeaderBeginByteOffset + flatbuffer.size());
  // The header keeps what was read when it is moved.
  LitertlmHeader moved_header(std::move(header));
  EXPECT_EQ(moved_header.header_end_offset, prefix.size());
  EXPECT_EQ(moved_header.major_version, LITERTLM_MAJOR_VERSION);
  LitertlmHeader assigned_header;
  assigned_header = std::move(moved_header);
  EXPECT_EQ(assigned_header.header_end_offset, prefix.size());
  EXPECT_EQ(assigned_header.major_version, LITERTLM_MAJOR_VERSION);
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderRejectsAHeaderPastTheFirstBlock) {
  // A valid flatbuffer followed by padding, so that only the place where the
  // header ends decides.
  const std::string flatbuffer = MakeHeaderFlatbuffer({});
  const auto prefix_with_header_end = [&flatbuffer](uint64_t header_end) {
    std::string prefix =
        MakeFilePrefix(flatbuffer, LITERTLM_MAJOR_VERSION, header_end);
    prefix.resize(header_end, '\0');
    return prefix;
  };
  LitertlmHeader header;

  std::string prefix = prefix_with_header_end(kLitertlmBlockSizeBytes + 1);
  EXPECT_THAT(ReadVerifiedHeader(prefix, prefix.size(), &header),
              IsInvalidArgument("must end within the first 16384 bytes"));

  // A header that ends exactly at the end of the first block is not rejected
  // for where it ends.
  prefix = prefix_with_header_end(kLitertlmBlockSizeBytes);
  EXPECT_THAT(ReadVerifiedHeader(prefix, prefix.size(), &header),
              ::testing::Not(IsInvalidArgument("must end within")));
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderRejectsAMalformedFlatbuffer) {
  const std::string flatbuffer = MakeHeaderFlatbuffer({{1000, 1500}});
  LitertlmHeader header;

  // A root offset that points outside the buffer.
  std::string damaged = flatbuffer;
  damaged.replace(0, 4, std::string(4, '\xFF'));
  std::string prefix = MakeFilePrefix(damaged);
  EXPECT_THAT(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header),
              IsInvalidArgument("FlatBuffer is corrupt"));

  // A flatbuffer cut short.
  prefix = MakeFilePrefix(flatbuffer.substr(0, flatbuffer.size() / 2));
  EXPECT_THAT(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header),
              IsInvalidArgument("FlatBuffer is corrupt"));

  // No flatbuffer at all.
  prefix = MakeFilePrefix("");
  EXPECT_THAT(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header),
              IsInvalidArgument("FlatBuffer is corrupt"));
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderRejectsMissingSectionMetadata) {
  const std::string prefix =
      MakeFilePrefix(MakeHeaderFlatbuffer({}, /*has_section_metadata=*/false));

  LitertlmHeader header;
  EXPECT_THAT(ReadVerifiedHeader(prefix, prefix.size(), &header),
              IsInvalidArgument("section metadata is missing"));
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderRejectsASectionOutsideTheFile) {
  const std::string prefix =
      MakeFilePrefix(MakeHeaderFlatbuffer({{1000, 1500}}));
  LitertlmHeader header;

  EXPECT_OK(ReadVerifiedHeader(prefix, /*file_size=*/1500, &header));
  EXPECT_THAT(ReadVerifiedHeader(prefix, /*file_size=*/1499, &header),
              IsInvalidArgument("section 0 covers [1000, 1500)"));
}

TEST(LiteRTLMReadTest,
     ReadVerifiedHeaderRejectsASectionThatEndsBeforeItBegins) {
  const std::string prefix =
      MakeFilePrefix(MakeHeaderFlatbuffer({{1500, 1000}}));

  LitertlmHeader header;
  EXPECT_THAT(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header),
              IsInvalidArgument("section 0 covers [1500, 1000)"));
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderRejectsASectionThatOverlapsTheHeader) {
  // Offset 16 is inside the 32-byte preamble.
  const std::string prefix = MakeFilePrefix(MakeHeaderFlatbuffer({{16, 1000}}));

  LitertlmHeader header;
  EXPECT_THAT(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header),
              IsInvalidArgument("section 0 covers [16, 1000)"));
}

TEST(LiteRTLMReadTest, ReadVerifiedHeaderRejectsOverlappingSections) {
  LitertlmHeader header;

  // Partial overlap.
  std::string prefix =
      MakeFilePrefix(MakeHeaderFlatbuffer({{1000, 1500}, {1400, 2000}}));
  EXPECT_THAT(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header),
              IsInvalidArgument("overlaps"));

  // Overlap when sections are not listed in offset order.
  prefix = MakeFilePrefix(MakeHeaderFlatbuffer({{1400, 2000}, {1000, 1500}}));
  EXPECT_THAT(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header),
              IsInvalidArgument("overlaps"));

  // One section nested inside another.
  prefix = MakeFilePrefix(MakeHeaderFlatbuffer({{1000, 2000}, {1200, 1400}}));
  EXPECT_THAT(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header),
              IsInvalidArgument("overlaps"));

  // Identical non-empty ranges.
  prefix = MakeFilePrefix(MakeHeaderFlatbuffer({{1000, 1500}, {1000, 1500}}));
  EXPECT_THAT(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header),
              IsInvalidArgument("overlaps"));

  // An empty section strictly inside a non-empty section.
  prefix = MakeFilePrefix(MakeHeaderFlatbuffer({{1000, 1500}, {1200, 1200}}));
  EXPECT_THAT(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header),
              IsInvalidArgument("overlaps"));
}

TEST(LiteRTLMReadTest,
     ReadVerifiedHeaderAcceptsAdjacentOutOfOrderAndBoundaryEmptySections) {
  LitertlmHeader header;

  // Adjacent sections in either order.
  std::string prefix =
      MakeFilePrefix(MakeHeaderFlatbuffer({{1000, 1500}, {1500, 2000}}));
  EXPECT_OK(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header));

  prefix = MakeFilePrefix(MakeHeaderFlatbuffer({{1500, 2000}, {1000, 1500}}));
  EXPECT_OK(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header));

  // Empty section at the start or end of a non-empty section, in either order.
  prefix = MakeFilePrefix(MakeHeaderFlatbuffer({{1000, 1000}, {1000, 1500}}));
  EXPECT_OK(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header));

  prefix = MakeFilePrefix(MakeHeaderFlatbuffer({{1000, 1500}, {1000, 1000}}));
  EXPECT_OK(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header));

  prefix = MakeFilePrefix(MakeHeaderFlatbuffer({{1000, 1500}, {1500, 1500}}));
  EXPECT_OK(ReadVerifiedHeader(prefix, /*file_size=*/2000, &header));
}

}  // namespace
}  // namespace schema
}  // namespace lm
}  // namespace litert
