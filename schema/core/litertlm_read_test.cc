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
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/test_utils.h"  // NOLINT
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

  std::ifstream input_stream(input_filename);
  if (!input_stream.is_open()) {
    return absl::InternalError(
        absl::StrCat("Could not open file: ", input_filename.string()));
  }

  std::string content;
  content.assign((std::istreambuf_iterator<char>(input_stream)),
                 (std::istreambuf_iterator<char>()));
  return content;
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
                       ReadFileToString("tokenizer.json"));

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

}  // namespace
}  // namespace schema
}  // namespace lm
}  // namespace litert
