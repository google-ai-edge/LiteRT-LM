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

#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "runtime/util/litert_lm_loader.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "schema/core/litertlm_read.h"

namespace litert::lm::schema {
namespace {

using ::testing::UnorderedElementsAre;
using ::testing::status::StatusIs;

// Returns the path of a new empty file named `name` in the test's temporary
// directory.
std::string CreateEmptyFile(absl::string_view name) {
  const std::string path =
      (std::filesystem::path(::testing::TempDir()) / std::string(name))
          .string();
  std::ofstream(path, std::ios::binary | std::ios::trunc).close();
  return path;
}

std::string ReadFile(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(stream),
                     std::istreambuf_iterator<char>());
}

// Reads and verifies the header of the LiteRT-LM file in `content`.
absl::Status ReadVerifiedHeader(absl::string_view content,
                                LitertlmHeader* header) {
  return ReadHeaderFromLiteRTLM(content.data(), content.size(), header,
                                {.verify = true, .file_size = content.size()});
}

// Returns the bytes of the section of `content` that `section` describes.
absl::string_view SectionBytes(absl::string_view content,
                               const SectionObject& section) {
  return content.substr(section.begin_offset(),
                        section.end_offset() - section.begin_offset());
}

std::string ToString(const litert::BufferRef<uint8_t>& buffer) {
  return std::string(reinterpret_cast<const char*>(buffer.Data()),
                     buffer.Size());
}

// Writes a whole section that holds `data` and is described by `items`.
void WriteSection(LitertlmWriter& writer,
                  std::vector<LitertlmWriter::StringItem> items,
                  absl::string_view data) {
  ASSERT_OK_AND_ASSIGN(LitertlmWriter::Section section,
                       writer.BeginSection(AnySectionDataType_GenericBinaryData,
                                           std::move(items)));
  ASSERT_OK(section.Append(data));
  ASSERT_OK(section.Finish());
}

TEST(LitertlmWriterTest, WritesSectionsThatTheModelLoaderReadsBack) {
  const std::string path = CreateEmptyFile("loader_round_trip.litertlm");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
    ASSERT_OK_AND_ASSIGN(
        LitertlmWriter::Section first,
        writer.BeginSection(AnySectionDataType_GenericBinaryData,
                            {{"name", "first"}}));
    ASSERT_OK(first.Append("hello "));
    ASSERT_OK(first.Append("world"));
    ASSERT_OK(first.Finish());
    ASSERT_OK_AND_ASSIGN(
        LitertlmWriter::Section second,
        writer.BeginSection(AnySectionDataType_GenericBinaryData,
                            {{"name", "second"}}));
    ASSERT_OK(second.Append("!"));
    ASSERT_OK(second.Finish());
    ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
  }

  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::Open(path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LitertLmLoader> loader,
                       LitertLmLoader::Create(std::move(file)));
  EXPECT_THAT(loader->GetGenericBinaryDataNames(),
              UnorderedElementsAre("first", "second"));
  std::optional<litert::BufferRef<uint8_t>> first =
      loader->GetGenericBinaryData("first");
  ASSERT_TRUE(first.has_value());
  EXPECT_EQ(ToString(*first), "hello world");
  std::optional<litert::BufferRef<uint8_t>> second =
      loader->GetGenericBinaryData("second");
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(ToString(*second), "!");
}

TEST(LitertlmWriterTest, HeaderRecordsVersionMetadataAndSections) {
  const std::string path = CreateEmptyFile("header_contents.litertlm");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
    WriteSection(writer, {{"name", "payload"}, {"kind", "test"}},
                 "payload bytes");
    ASSERT_OK(writer.Finish({{"producer", "litertlm_writer_test"}}));
  }

  const std::string content = ReadFile(path);
  LitertlmHeader header;
  ASSERT_OK(ReadVerifiedHeader(content, &header));
  EXPECT_EQ(header.major_version, LITERTLM_MAJOR_VERSION);
  EXPECT_EQ(header.minor_version, LITERTLM_MINOR_VERSION);
  EXPECT_EQ(header.patch_version, LITERTLM_PATCH_VERSION);

  const auto& system_entries = *header.metadata->system_metadata()->entries();
  ASSERT_EQ(system_entries.size(), 1);
  EXPECT_EQ(system_entries.Get(0)->key()->str(), "producer");
  EXPECT_EQ(system_entries.Get(0)->value_as_StringValue()->value()->str(),
            "litertlm_writer_test");

  const auto& sections = *header.metadata->section_metadata()->objects();
  ASSERT_EQ(sections.size(), 1);
  const SectionObject& section = *sections.Get(0);
  EXPECT_EQ(section.data_type(), AnySectionDataType_GenericBinaryData);
  ASSERT_EQ(section.items()->size(), 2);
  EXPECT_EQ(section.items()->Get(0)->key()->str(), "name");
  EXPECT_EQ(section.items()->Get(0)->value_as_StringValue()->value()->str(),
            "payload");
  EXPECT_EQ(section.items()->Get(1)->key()->str(), "kind");
  EXPECT_EQ(section.items()->Get(1)->value_as_StringValue()->value()->str(),
            "test");
  EXPECT_EQ(SectionBytes(content, section), "payload bytes");
}

TEST(LitertlmWriterTest, SectionsStartOnBlockBoundariesAfterTheFirstBlock) {
  const std::string path = CreateEmptyFile("block_alignment.litertlm");
  // The second section ends exactly on a block boundary, where the third one
  // then starts.
  const std::string one_block(kLitertlmBlockSizeBytes, 'b');
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
    WriteSection(writer, {}, "a");
    WriteSection(writer, {}, one_block);
    WriteSection(writer, {}, "c");
    ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
  }

  const std::string content = ReadFile(path);
  LitertlmHeader header;
  ASSERT_OK(ReadVerifiedHeader(content, &header));
  const auto& sections = *header.metadata->section_metadata()->objects();
  ASSERT_EQ(sections.size(), 3);
  EXPECT_EQ(sections.Get(0)->begin_offset(), kLitertlmBlockSizeBytes);
  EXPECT_EQ(sections.Get(0)->end_offset(), kLitertlmBlockSizeBytes + 1);
  EXPECT_EQ(sections.Get(1)->begin_offset(), 2 * kLitertlmBlockSizeBytes);
  EXPECT_EQ(sections.Get(1)->end_offset(), 3 * kLitertlmBlockSizeBytes);
  EXPECT_EQ(sections.Get(2)->begin_offset(), 3 * kLitertlmBlockSizeBytes);
  EXPECT_EQ(sections.Get(2)->end_offset(), 3 * kLitertlmBlockSizeBytes + 1);
  EXPECT_EQ(SectionBytes(content, *sections.Get(0)), "a");
  EXPECT_EQ(SectionBytes(content, *sections.Get(1)), one_block);
  EXPECT_EQ(SectionBytes(content, *sections.Get(2)), "c");
  EXPECT_EQ(content.size(), 3 * kLitertlmBlockSizeBytes + 1);
}

TEST(LitertlmWriterTest, SizeCountsTheBytesOfItsOwnSection) {
  const std::string path = CreateEmptyFile("section_size.litertlm");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));

  ASSERT_OK_AND_ASSIGN(
      LitertlmWriter::Section first,
      writer.BeginSection(AnySectionDataType_GenericBinaryData, {}));
  EXPECT_EQ(first.Size(), 0);
  ASSERT_OK(first.Append("abc"));
  ASSERT_OK(first.Append("de"));
  EXPECT_EQ(first.Size(), 5);
  ASSERT_OK(first.Finish());

  ASSERT_OK_AND_ASSIGN(
      LitertlmWriter::Section second,
      writer.BeginSection(AnySectionDataType_GenericBinaryData, {}));
  EXPECT_EQ(second.Size(), 0);
}

TEST(LitertlmWriterTest, AlignToPadsTheSectionWithZeros) {
  const std::string path = CreateEmptyFile("aligned_section.litertlm");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
    ASSERT_OK_AND_ASSIGN(
        LitertlmWriter::Section section,
        writer.BeginSection(AnySectionDataType_GenericBinaryData, {}));
    ASSERT_OK(section.Append("abc"));
    ASSERT_OK(section.AlignTo(8));
    EXPECT_EQ(section.Size(), 8);
    ASSERT_OK(section.Append("de"));
    ASSERT_OK(section.Finish());
    ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
  }

  const std::string content = ReadFile(path);
  LitertlmHeader header;
  ASSERT_OK(ReadVerifiedHeader(content, &header));
  const auto& sections = *header.metadata->section_metadata()->objects();
  ASSERT_EQ(sections.size(), 1);
  EXPECT_EQ(SectionBytes(content, *sections.Get(0)),
            std::string("abc") + std::string(5, '\0') + "de");
}

TEST(LitertlmWriterTest, AlignToLeavesAnAlignedSectionUnchanged) {
  const std::string path = CreateEmptyFile("already_aligned.litertlm");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
  ASSERT_OK_AND_ASSIGN(
      LitertlmWriter::Section section,
      writer.BeginSection(AnySectionDataType_GenericBinaryData, {}));

  ASSERT_OK(section.AlignTo(8));
  EXPECT_EQ(section.Size(), 0);

  ASSERT_OK(section.Append("12345678"));
  ASSERT_OK(section.AlignTo(8));
  ASSERT_OK(section.AlignTo(4));
  ASSERT_OK(section.AlignTo(1));
  EXPECT_EQ(section.Size(), 8);
}

TEST(LitertlmWriterTest, AlignToFailsForAnAlignmentOfZero) {
  const std::string path = CreateEmptyFile("align_to_zero.litertlm");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
  ASSERT_OK_AND_ASSIGN(
      LitertlmWriter::Section section,
      writer.BeginSection(AnySectionDataType_GenericBinaryData, {}));
  ASSERT_OK(section.Append("abc"));

  EXPECT_THAT(section.AlignTo(0), StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(section.Size(), 3);
}

TEST(LitertlmWriterTest, AlignToFailsWhenThePaddingOverflowsTheFileOffset) {
  const std::string path = CreateEmptyFile("align_overflow.litertlm");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
  ASSERT_OK_AND_ASSIGN(
      LitertlmWriter::Section section,
      writer.BeginSection(AnySectionDataType_GenericBinaryData, {}));
  ASSERT_OK(section.Append("a"));

  // The padded section would end past the largest 64-bit offset, where the
  // offset wraps around to one before the start of the section.
  EXPECT_THAT(section.AlignTo(std::numeric_limits<uint64_t>::max()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // The padded section would end past the largest offset of a file.
  EXPECT_THAT(section.AlignTo(uint64_t{1} << 63),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(section.Finish(std::numeric_limits<uint64_t>::max()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // The section is unchanged and still open.
  EXPECT_EQ(section.Size(), 1);
  EXPECT_OK(section.Finish());
  EXPECT_OK(writer.Finish(/*system_metadata=*/{}));
}

TEST(LitertlmWriterTest, FinishPadsTheSectionToItsAlignment) {
  const std::string path = CreateEmptyFile("padded_last_section.litertlm");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
    ASSERT_OK_AND_ASSIGN(
        LitertlmWriter::Section section,
        writer.BeginSection(AnySectionDataType_GenericBinaryData, {}));
    ASSERT_OK(section.Append("abc"));
    ASSERT_OK(section.Finish(/*alignment=*/8));
    ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
  }

  // The padding ends the file, which is as long as if it had been written.
  const std::string content = ReadFile(path);
  EXPECT_EQ(content.size(), kLitertlmBlockSizeBytes + 8);
  LitertlmHeader header;
  ASSERT_OK(ReadVerifiedHeader(content, &header));
  const auto& sections = *header.metadata->section_metadata()->objects();
  ASSERT_EQ(sections.size(), 1);
  EXPECT_EQ(SectionBytes(content, *sections.Get(0)),
            std::string("abc") + std::string(5, '\0'));
}

TEST(LitertlmWriterTest, FinishWithAnAlignmentOfZeroLeavesTheSectionOpen) {
  const std::string path = CreateEmptyFile("finish_to_zero.litertlm");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
  ASSERT_OK_AND_ASSIGN(
      LitertlmWriter::Section section,
      writer.BeginSection(AnySectionDataType_GenericBinaryData, {}));

  EXPECT_THAT(section.Finish(/*alignment=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_OK(section.Append("abc"));
  EXPECT_OK(section.Finish());
  EXPECT_OK(writer.Finish(/*system_metadata=*/{}));
}

TEST(LitertlmWriterTest, CallsOnAFinishedSectionFail) {
  const std::string path = CreateEmptyFile("finished_section.litertlm");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
  ASSERT_OK_AND_ASSIGN(
      LitertlmWriter::Section section,
      writer.BeginSection(AnySectionDataType_GenericBinaryData, {}));
  ASSERT_OK(section.Append("abc"));
  ASSERT_OK(section.Finish());

  EXPECT_THAT(section.Append("data"),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(section.AlignTo(8),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(section.Finish(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(section.Size(), 0);
}

TEST(LitertlmWriterTest, WriterWaitsForTheOpenSectionToFinish) {
  const std::string path = CreateEmptyFile("open_section.litertlm");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
  ASSERT_OK_AND_ASSIGN(
      LitertlmWriter::Section section,
      writer.BeginSection(AnySectionDataType_GenericBinaryData, {}));
  ASSERT_OK(section.Append("abc"));

  EXPECT_THAT(writer.BeginSection(AnySectionDataType_GenericBinaryData, {}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(writer.Finish(/*system_metadata=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_FALSE(IsLiteRTLMFile(ReadFile(path)));

  ASSERT_OK(section.Finish());
  EXPECT_OK(writer.Finish(/*system_metadata=*/{}));
  EXPECT_TRUE(IsLiteRTLMFile(ReadFile(path)));
}

TEST(LitertlmWriterTest, ASectionDestroyedBeforeFinishLeavesTheFileIncomplete) {
  const std::string path = CreateEmptyFile("dropped_section.litertlm");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
  {
    ASSERT_OK_AND_ASSIGN(
        LitertlmWriter::Section section,
        writer.BeginSection(AnySectionDataType_GenericBinaryData, {}));
    ASSERT_OK(section.Append("abc"));
  }

  EXPECT_THAT(writer.BeginSection(AnySectionDataType_GenericBinaryData, {}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(writer.Finish(/*system_metadata=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_FALSE(IsLiteRTLMFile(ReadFile(path)));
}

TEST(LitertlmWriterTest, SectionStaysOpenWhenItAndItsWriterAreMoved) {
  const std::string path = CreateEmptyFile("moved_writer.litertlm");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
    ASSERT_OK_AND_ASSIGN(
        LitertlmWriter::Section section,
        writer.BeginSection(AnySectionDataType_GenericBinaryData, {}));
    ASSERT_OK(section.Append("abc"));

    LitertlmWriter moved_writer = std::move(writer);
    LitertlmWriter::Section moved_section = std::move(section);
    ASSERT_OK(moved_section.Append("de"));
    EXPECT_EQ(moved_section.Size(), 5);
    ASSERT_OK(moved_section.Finish());
    ASSERT_OK(moved_writer.Finish(/*system_metadata=*/{}));
  }

  const std::string content = ReadFile(path);
  LitertlmHeader header;
  ASSERT_OK(ReadVerifiedHeader(content, &header));
  const auto& sections = *header.metadata->section_metadata()->objects();
  ASSERT_EQ(sections.size(), 1);
  EXPECT_EQ(SectionBytes(content, *sections.Get(0)), "abcde");
}

TEST(LitertlmWriterTest, FinishWithNoSectionsWritesAValidFile) {
  const std::string path = CreateEmptyFile("no_sections.litertlm");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
    ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
  }

  LitertlmHeader header;
  ASSERT_OK(ReadVerifiedHeader(ReadFile(path), &header));
  EXPECT_EQ(header.metadata->section_metadata()->objects()->size(), 0);
}

TEST(LitertlmWriterTest, EmptyLastSectionLiesInsideTheFile) {
  const std::string path = CreateEmptyFile("empty_last_section.litertlm");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
    WriteSection(writer, {{"name", "empty"}}, "");
    ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
  }

  const std::string content = ReadFile(path);
  EXPECT_EQ(content.size(), kLitertlmBlockSizeBytes);
  LitertlmHeader header;
  ASSERT_OK(ReadVerifiedHeader(content, &header));
  const auto& sections = *header.metadata->section_metadata()->objects();
  ASSERT_EQ(sections.size(), 1);
  EXPECT_EQ(sections.Get(0)->begin_offset(), kLitertlmBlockSizeBytes);
  EXPECT_EQ(sections.Get(0)->end_offset(), kLitertlmBlockSizeBytes);
}

TEST(LitertlmWriterTest, FileIsInvalidUntilFinish) {
  const std::string path = CreateEmptyFile("unfinished.litertlm");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
    WriteSection(writer, {}, "data that was written before the crash");
  }

  const std::string content = ReadFile(path);
  EXPECT_FALSE(IsLiteRTLMFile(content));
  LitertlmHeader header;
  EXPECT_THAT(ReadVerifiedHeader(content, &header),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LitertlmWriterTest, CreateInvalidatesAnEarlierFile) {
  const std::string path = CreateEmptyFile("rewritten.litertlm");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
    WriteSection(writer, {}, "the first version of the file");
    ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
  }
  ASSERT_TRUE(IsLiteRTLMFile(ReadFile(path)));

  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
    WriteSection(writer, {}, "a second version that is never finished");
  }

  EXPECT_FALSE(IsLiteRTLMFile(ReadFile(path)));
}

TEST(LitertlmWriterTest, RewritingAFileDropsTheBytesOfTheEarlierOne) {
  const std::string path = CreateEmptyFile("shorter_rewrite.litertlm");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
    WriteSection(writer, {}, std::string(3 * kLitertlmBlockSizeBytes, 'x'));
    ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
  }
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
    WriteSection(writer, {}, "short");
    ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
  }

  const std::string content = ReadFile(path);
  EXPECT_EQ(content.size(), kLitertlmBlockSizeBytes + 5);
  LitertlmHeader header;
  ASSERT_OK(ReadVerifiedHeader(content, &header));
  const auto& sections = *header.metadata->section_metadata()->objects();
  ASSERT_EQ(sections.size(), 1);
  EXPECT_EQ(SectionBytes(content, *sections.Get(0)), "short");
}

TEST(LitertlmWriterTest, CallsAfterFinishFail) {
  const std::string path = CreateEmptyFile("calls_after_finish.litertlm");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
  WriteSection(writer, {}, "data");
  ASSERT_OK(writer.Finish(/*system_metadata=*/{}));

  EXPECT_THAT(writer.BeginSection(AnySectionDataType_GenericBinaryData, {}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(writer.Finish(/*system_metadata=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(LitertlmWriterTest, FinishFailsWhenTheHeaderDoesNotFitInTheFirstBlock) {
  const std::string path = CreateEmptyFile("header_too_large.litertlm");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(LitertlmWriter writer, LitertlmWriter::Create(file));
  WriteSection(writer, {}, "data");

  EXPECT_THAT(
      writer.Finish({{"too_long", std::string(kLitertlmBlockSizeBytes, 'x')}}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(IsLiteRTLMFile(ReadFile(path)));
}

TEST(LitertlmWriterTest, CreateFailsOnAClosedFile) {
  const ScopedFile closed_file;

  EXPECT_THAT(LitertlmWriter::Create(closed_file),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LitertlmWriterTest, CreateFailsOnAReadOnlyFile) {
  const std::string path = CreateEmptyFile("read_only.litertlm");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::Open(path));

  EXPECT_FALSE(LitertlmWriter::Create(file).ok());
}

}  // namespace
}  // namespace litert::lm::schema
