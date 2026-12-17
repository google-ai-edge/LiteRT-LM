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

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__) && !defined(__ANDROID__)
#include <sys/resource.h>

#include <csignal>
#endif

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/crc/crc32c.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_element_type.h"  // from @litert
#include "runtime/executor/state_record.h"
#include "runtime/proto/checkpoint_manifest.pb.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "schema/core/litertlm_writer.h"

namespace litert::lm {
namespace {

using ::litert::ElementType;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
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

void WriteFile(const std::string& path, absl::string_view content) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(content.data(), content.size());
}

// The two records that most tests write.
StateRecordDescriptor FloatRecord() {
  return {.name = "kv_cache_k_0",
          .element_type = ElementType::Float32,
          .dimensions = {2, 3}};
}
constexpr absl::string_view kFloatRecordBytes = "000011112222333344445555";

StateRecordDescriptor Int16Record() {
  return {.name = "kv_cache_v_0",
          .element_type = ElementType::Int16,
          .dimensions = {4}};
}
constexpr absl::string_view kInt16RecordBytes = "aabbccdd";

// Writes a checkpoint with `FloatRecord()` and `Int16Record()` to a new file
// and returns its path, or an empty string after a test failure.
std::string WriteCheckpointWithTwoRecords(absl::string_view name) {
  const std::string path = CreateEmptyFile(name);
  auto file = ScopedFile::OpenWritable(path);
  EXPECT_OK(file);
  if (!file.ok()) return "";
  auto writer = CheckpointWriter::Create(*file);
  EXPECT_OK(writer);
  if (!writer.ok()) return "";
  EXPECT_OK(writer->BeginRecord(FloatRecord()));
  EXPECT_OK(writer->Append(kFloatRecordBytes));
  EXPECT_OK(writer->BeginRecord(Int16Record()));
  EXPECT_OK(writer->Append(kInt16RecordBytes));
  EXPECT_OK(writer->Finish(proto::CheckpointManifest()));
  return path;
}

// Opens the checkpoint file at `path`.
absl::StatusOr<std::unique_ptr<CheckpointReader>> OpenCheckpoint(
    const std::string& path) {
  auto file = ScopedFile::Open(path);
  if (!file.ok()) return file.status();
  return CheckpointReader::Open(*file);
}

// Writes a whole section with `items` and `content` to `writer`.
void WriteSection(schema::LitertlmWriter& writer,
                  std::vector<schema::LitertlmWriter::StringItem> items,
                  absl::string_view content) {
  ASSERT_OK_AND_ASSIGN(
      schema::LitertlmWriter::Section section,
      writer.BeginSection(schema::AnySectionDataType_GenericBinaryData,
                          std::move(items)));
  ASSERT_OK(section.Append(content));
  ASSERT_OK(section.Finish());
}

// Writes a container that has the two sections of a checkpoint file, with
// `manifest` and `state` as their contents. `manifest_crc_hex` replaces the
// checksum of the manifest; an empty optional leaves the checksum item out.
// This lets tests make files that `CheckpointWriter` never writes.
void WriteCheckpointContainer(const std::string& path,
                              const proto::CheckpointManifest& manifest,
                              absl::string_view state,
                              std::optional<std::string> manifest_crc_hex) {
  const std::string serialized_manifest = manifest.SerializeAsString();
  std::vector<schema::LitertlmWriter::StringItem> manifest_items = {
      {"name", "checkpoint_manifest"}};
  if (manifest_crc_hex.has_value()) {
    manifest_items.push_back({"crc32c", *manifest_crc_hex});
  }
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(schema::LitertlmWriter writer,
                       schema::LitertlmWriter::Create(file));
  WriteSection(writer, {{"name", "checkpoint_state"}}, state);
  WriteSection(writer, std::move(manifest_items), serialized_manifest);
  ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
}

// Returns the checksum of `manifest` in the form the container header stores.
std::string ManifestCrcHex(const proto::CheckpointManifest& manifest) {
  return absl::StrFormat(
      "%08x",
      static_cast<uint32_t>(absl::ComputeCrc32c(manifest.SerializeAsString())));
}

// A section of a container that `WriteContainer()` writes.
struct TestSection {
  // The items of the section in the container header.
  std::vector<schema::LitertlmWriter::StringItem> items;
  std::string content;
};

TestSection StateSection(absl::string_view state) {
  return {.items = {{"name", "checkpoint_state"}},
          .content = std::string(state)};
}

// Returns a manifest section with a correct checksum.
TestSection ManifestSection(const proto::CheckpointManifest& manifest) {
  return {.items = {{"name", "checkpoint_manifest"},
                    {"crc32c", ManifestCrcHex(manifest)}},
          .content = manifest.SerializeAsString()};
}

// Writes a container with `sections`, in that order, to `path`.
void WriteContainer(const std::string& path,
                    const std::vector<TestSection>& sections) {
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(schema::LitertlmWriter writer,
                       schema::LitertlmWriter::Create(file));
  for (const TestSection& section : sections) {
    WriteSection(writer, section.items, section.content);
  }
  ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
}

// Returns `value` as `num_bytes` little-endian bytes.
std::string LittleEndian(uint64_t value, int num_bytes) {
  std::string bytes;
  for (int i = 0; i < num_bytes; ++i) {
    bytes.push_back(static_cast<char>((value >> (8 * i)) & 0xFF));
  }
  return bytes;
}

// Returns the content of a checkpoint file whose state section starts at
// `state_begin_offset`, which must be in the second block of the file. The
// container writer only starts sections at the start of a block, so this file
// is put together by hand.
std::string MakeCheckpointWithStateAt(
    uint64_t state_begin_offset, absl::string_view state,
    const proto::CheckpointManifest& manifest) {
  const std::string serialized_manifest = manifest.SerializeAsString();
  const uint64_t manifest_begin_offset = 2 * schema::kLitertlmBlockSizeBytes;

  flatbuffers::FlatBufferBuilder builder;
  const std::vector<schema::KVPair> state_items = {
      schema::CreateKeyValuePair<std::string>(builder, "name",
                                              "checkpoint_state")};
  const auto state_section = schema::CreateSectionObject(
      builder, builder.CreateVector(state_items), state_begin_offset,
      state_begin_offset + state.size(),
      schema::AnySectionDataType_GenericBinaryData);
  const std::vector<schema::KVPair> manifest_items = {
      schema::CreateKeyValuePair<std::string>(builder, "name",
                                              "checkpoint_manifest"),
      schema::CreateKeyValuePair(builder, "crc32c", ManifestCrcHex(manifest))};
  const auto manifest_section = schema::CreateSectionObject(
      builder, builder.CreateVector(manifest_items), manifest_begin_offset,
      manifest_begin_offset + serialized_manifest.size(),
      schema::AnySectionDataType_GenericBinaryData);
  const std::vector<flatbuffers::Offset<schema::SectionObject>> sections = {
      state_section, manifest_section};
  builder.Finish(schema::CreateLiteRTLMMetaData(
      builder, /*system_metadata=*/{},
      schema::CreateSectionMetadata(builder, builder.CreateVector(sections))));

  std::string content = absl::StrCat(
      "LITERTLM", LittleEndian(schema::LITERTLM_MAJOR_VERSION, 4),
      LittleEndian(schema::LITERTLM_MINOR_VERSION, 4),
      LittleEndian(schema::LITERTLM_PATCH_VERSION, 4), LittleEndian(0, 4),
      LittleEndian(schema::kLitertlmHeaderBeginByteOffset + builder.GetSize(),
                   8),
      absl::string_view(
          reinterpret_cast<const char*>(builder.GetBufferPointer()),
          builder.GetSize()));
  content.resize(state_begin_offset, '\0');
  content.append(state);
  content.resize(manifest_begin_offset, '\0');
  content.append(serialized_manifest);
  return content;
}

#if defined(__linux__) && !defined(__ANDROID__)
// While it lives, a write that would make a file larger than `max_file_size`
// bytes fails. This stands in for a disk that becomes full.
class ScopedFileSizeLimit {
 public:
  explicit ScopedFileSizeLimit(rlim_t max_file_size) {
    // By default, the signal that such a write raises ends the process.
    previous_handler_ = std::signal(SIGXFSZ, SIG_IGN);
    getrlimit(RLIMIT_FSIZE, &previous_limit_);
    rlimit limit = previous_limit_;
    limit.rlim_cur = max_file_size;
    setrlimit(RLIMIT_FSIZE, &limit);
  }
  ~ScopedFileSizeLimit() {
    setrlimit(RLIMIT_FSIZE, &previous_limit_);
    std::signal(SIGXFSZ, previous_handler_);
  }

  ScopedFileSizeLimit(const ScopedFileSizeLimit&) = delete;
  ScopedFileSizeLimit& operator=(const ScopedFileSizeLimit&) = delete;

 private:
  rlimit previous_limit_ = {};
  void (*previous_handler_)(int) = SIG_DFL;
};
#endif  // defined(__linux__) && !defined(__ANDROID__)

// Returns a manifest of the current format version with one record of 8 int8
// elements at the start of the state section.
proto::CheckpointManifest ManifestWithOneRecord() {
  proto::CheckpointManifest manifest;
  manifest.set_format_version(kCheckpointFormatVersion);
  proto::CheckpointManifest::StateRecord* record = manifest.add_records();
  record->set_name("state");
  record->set_element_type(proto::CheckpointManifest::ELEMENT_TYPE_INT8);
  record->add_dimensions(8);
  record->set_offset(0);
  record->set_size_bytes(8);
  record->set_crc32c(static_cast<uint32_t>(absl::ComputeCrc32c("01234567")));
  return manifest;
}

TEST(CheckpointFileTest, ReaderReturnsTheManifestAndRecordsThatWereWritten) {
  const std::string path = CreateEmptyFile("round_trip.checkpoint");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(CheckpointWriter writer,
                         CheckpointWriter::Create(file));
    ASSERT_OK(writer.BeginRecord(FloatRecord()));
    // The bytes of a record can arrive in pieces.
    ASSERT_OK(writer.Append(kFloatRecordBytes.substr(0, 10)));
    ASSERT_OK(writer.Append(kFloatRecordBytes.substr(10)));
    ASSERT_OK(writer.BeginRecord(Int16Record()));
    ASSERT_OK(writer.Append(kInt16RecordBytes));
    proto::CheckpointManifest manifest;
    manifest.set_runtime_version("1.2.3");
    ASSERT_OK(writer.Finish(std::move(manifest)));
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CheckpointReader> reader,
                       OpenCheckpoint(path));
  EXPECT_EQ(reader->manifest().format_version(), kCheckpointFormatVersion);
  EXPECT_EQ(reader->manifest().runtime_version(), "1.2.3");
  ASSERT_EQ(reader->descriptors().size(), 2);
  EXPECT_EQ(reader->descriptors()[0].name, "kv_cache_k_0");
  EXPECT_EQ(reader->descriptors()[0].element_type, ElementType::Float32);
  EXPECT_THAT(reader->descriptors()[0].dimensions, ElementsAre(2, 3));
  EXPECT_EQ(reader->descriptors()[1].name, "kv_cache_v_0");
  EXPECT_EQ(reader->descriptors()[1].element_type, ElementType::Int16);
  EXPECT_THAT(reader->descriptors()[1].dimensions, ElementsAre(4));
  EXPECT_THAT(reader->ReadRecord(0),
              ::testing::status::IsOkAndHolds(kFloatRecordBytes));
  EXPECT_THAT(reader->ReadRecord(1),
              ::testing::status::IsOkAndHolds(kInt16RecordBytes));
  // A record can be read more than once.
  EXPECT_THAT(reader->ReadRecord(0),
              ::testing::status::IsOkAndHolds(kFloatRecordBytes));
}

TEST(CheckpointFileTest, RecordsStartAtAlignedOffsets) {
  const std::string path = WriteCheckpointWithTwoRecords("aligned.checkpoint");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CheckpointReader> reader,
                       OpenCheckpoint(path));
  ASSERT_EQ(reader->manifest().records_size(), 2);
  EXPECT_EQ(reader->manifest().records(0).offset(), 0);
  // The first record is 24 bytes long, so the second one is padded to the next
  // multiple of 64.
  EXPECT_EQ(reader->manifest().records(1).offset(), 64);
}

TEST(CheckpointFileTest, StoresEveryElementTypeThatRecordsCanHold) {
  const std::vector<ElementType> element_types = {
      ElementType::Bool,    ElementType::Int8,    ElementType::Int16,
      ElementType::Int32,   ElementType::Int64,   ElementType::UInt8,
      ElementType::UInt16,  ElementType::UInt32,  ElementType::UInt64,
      ElementType::Float16, ElementType::Float32, ElementType::Float64};
  const std::string path = CreateEmptyFile("element_types.checkpoint");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(CheckpointWriter writer,
                         CheckpointWriter::Create(file));
    for (const ElementType element_type : element_types) {
      const StateRecordDescriptor descriptor = {
          .name = absl::StrFormat("type_%d", static_cast<int>(element_type)),
          .element_type = element_type,
          .dimensions = {1}};
      ASSERT_OK(writer.BeginRecord(descriptor));
      ASSERT_OK_AND_ASSIGN(const uint64_t size,
                           StateRecordByteSize(descriptor));
      ASSERT_OK(writer.Append(std::string(size, 'x')));
    }
    ASSERT_OK(writer.Finish(proto::CheckpointManifest()));
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CheckpointReader> reader,
                       OpenCheckpoint(path));
  ASSERT_EQ(reader->descriptors().size(), element_types.size());
  for (size_t i = 0; i < element_types.size(); ++i) {
    EXPECT_EQ(reader->descriptors()[i].element_type, element_types[i]);
    EXPECT_OK(reader->ReadRecord(i));
  }
}

TEST(CheckpointFileTest, WritesACheckpointWithoutRecords) {
  const std::string path = CreateEmptyFile("no_records.checkpoint");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(CheckpointWriter writer,
                         CheckpointWriter::Create(file));
    ASSERT_OK(writer.Finish(proto::CheckpointManifest()));
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CheckpointReader> reader,
                       OpenCheckpoint(path));
  EXPECT_THAT(reader->descriptors(), IsEmpty());
  EXPECT_THAT(reader->ReadRecord(0), StatusIs(absl::StatusCode::kOutOfRange));
}

TEST(CheckpointFileTest, StoresARecordWithoutBytes) {
  const std::string path = CreateEmptyFile("empty_record.checkpoint");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(CheckpointWriter writer,
                         CheckpointWriter::Create(file));
    ASSERT_OK(writer.BeginRecord({.name = "empty",
                                  .element_type = ElementType::Float32,
                                  .dimensions = {0, 4}}));
    ASSERT_OK(writer.Finish(proto::CheckpointManifest()));
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CheckpointReader> reader,
                       OpenCheckpoint(path));
  ASSERT_EQ(reader->descriptors().size(), 1);
  EXPECT_THAT(reader->descriptors()[0].dimensions, ElementsAre(0, 4));
  EXPECT_THAT(reader->ReadRecord(0), ::testing::status::IsOkAndHolds(""));
}

TEST(CheckpointFileTest, WriterSetsTheFormatVersionAndRecordsOfTheManifest) {
  const std::string path = CreateEmptyFile("manifest_fields.checkpoint");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(CheckpointWriter writer,
                         CheckpointWriter::Create(file));
    ASSERT_OK(writer.BeginRecord(Int16Record()));
    ASSERT_OK(writer.Append(kInt16RecordBytes));
    // The caller's version and records are replaced.
    proto::CheckpointManifest manifest;
    manifest.set_format_version(kCheckpointFormatVersion + 41);
    manifest.add_records()->set_name("not a record of this file");
    ASSERT_OK(writer.Finish(std::move(manifest)));
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CheckpointReader> reader,
                       OpenCheckpoint(path));
  EXPECT_EQ(reader->manifest().format_version(), kCheckpointFormatVersion);
  ASSERT_EQ(reader->manifest().records_size(), 1);
  EXPECT_EQ(reader->manifest().records(0).name(), "kv_cache_v_0");
}

TEST(CheckpointFileTest, BeginRecordRejectsBadDescriptors) {
  const std::string path = CreateEmptyFile("bad_descriptors.checkpoint");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(CheckpointWriter writer, CheckpointWriter::Create(file));
  ASSERT_OK(writer.BeginRecord(Int16Record()));
  ASSERT_OK(writer.Append(kInt16RecordBytes));

  EXPECT_THAT(writer.BeginRecord(Int16Record()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("already has a state record named")));
  EXPECT_THAT(writer.BeginRecord({.name = "",
                                  .element_type = ElementType::Float32,
                                  .dimensions = {1}}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must have a name")));
  EXPECT_THAT(writer.BeginRecord({.name = "string",
                                  .element_type = ElementType::TfString,
                                  .dimensions = {1}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(writer.BeginRecord({.name = "negative",
                                  .element_type = ElementType::Float32,
                                  .dimensions = {-1}}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // A rejected record leaves the writer usable.
  EXPECT_OK(writer.BeginRecord(FloatRecord()));
  EXPECT_OK(writer.Append(kFloatRecordBytes));
  EXPECT_OK(writer.Finish(proto::CheckpointManifest()));
}

TEST(CheckpointFileTest, ARejectedRecordDoesNotUseUpItsName) {
  const std::string path = CreateEmptyFile("rejected_name.checkpoint");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(CheckpointWriter writer, CheckpointWriter::Create(file));
  StateRecordDescriptor descriptor = Int16Record();
  descriptor.dimensions = {-1};
  ASSERT_THAT(writer.BeginRecord(descriptor),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_OK(writer.BeginRecord(Int16Record()));
  EXPECT_OK(writer.Append(kInt16RecordBytes));
  EXPECT_OK(writer.Finish(proto::CheckpointManifest()));
}

TEST(CheckpointFileTest, BeginRecordFailsWhileTheLastRecordIsIncomplete) {
  const std::string path = CreateEmptyFile("incomplete_record.checkpoint");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(CheckpointWriter writer, CheckpointWriter::Create(file));
  ASSERT_OK(writer.BeginRecord(FloatRecord()));
  ASSERT_OK(writer.Append(kFloatRecordBytes.substr(0, 23)));

  EXPECT_THAT(writer.BeginRecord(Int16Record()),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("missing 1 of its 24 bytes")));
}

TEST(CheckpointFileTest, AppendFailsBeforeARecordIsStarted) {
  const std::string path = CreateEmptyFile("append_first.checkpoint");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(CheckpointWriter writer, CheckpointWriter::Create(file));

  EXPECT_THAT(writer.Append("bytes"),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(CheckpointFileTest, AppendRejectsMoreBytesThanTheRecordHolds) {
  const std::string path = CreateEmptyFile("too_many_bytes.checkpoint");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(CheckpointWriter writer, CheckpointWriter::Create(file));
  ASSERT_OK(writer.BeginRecord(Int16Record()));
  ASSERT_OK(writer.Append(kInt16RecordBytes.substr(0, 6)));

  EXPECT_THAT(writer.Append("123"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("holds 8 bytes, but received 1 more")));
  // The rejected bytes were not stored.
  EXPECT_OK(writer.Append("12"));
  EXPECT_OK(writer.Finish(proto::CheckpointManifest()));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CheckpointReader> reader,
                       OpenCheckpoint(path));
  EXPECT_THAT(reader->ReadRecord(0),
              ::testing::status::IsOkAndHolds("aabbcc12"));
}

TEST(CheckpointFileTest, FinishFailsWhileTheLastRecordIsIncomplete) {
  const std::string path = CreateEmptyFile("finish_incomplete.checkpoint");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(CheckpointWriter writer,
                         CheckpointWriter::Create(file));
    ASSERT_OK(writer.BeginRecord(Int16Record()));

    EXPECT_THAT(writer.Finish(proto::CheckpointManifest()),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }

  // No valid checkpoint was left behind.
  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CheckpointFileTest, FinishSucceedsOnceTheLastRecordIsComplete) {
  const std::string path = CreateEmptyFile("finish_again.checkpoint");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(CheckpointWriter writer,
                         CheckpointWriter::Create(file));
    ASSERT_OK(writer.BeginRecord(Int16Record()));
    ASSERT_OK(writer.Append(kInt16RecordBytes.substr(0, 6)));
    // A `Finish()` that fails for an incomplete record does not use the writer
    // up.
    ASSERT_THAT(writer.Finish(proto::CheckpointManifest()),
                StatusIs(absl::StatusCode::kFailedPrecondition));

    ASSERT_OK(writer.Append(kInt16RecordBytes.substr(6)));
    EXPECT_OK(writer.Finish(proto::CheckpointManifest()));
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CheckpointReader> reader,
                       OpenCheckpoint(path));
  EXPECT_THAT(reader->ReadRecord(0),
              ::testing::status::IsOkAndHolds(kInt16RecordBytes));
}

TEST(CheckpointFileTest, WriterCallsFailAfterFinish) {
  const std::string path = CreateEmptyFile("after_finish.checkpoint");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(CheckpointWriter writer, CheckpointWriter::Create(file));
  ASSERT_OK(writer.BeginRecord(Int16Record()));
  ASSERT_OK(writer.Append(kInt16RecordBytes));
  ASSERT_OK(writer.Finish(proto::CheckpointManifest()));

  EXPECT_THAT(writer.BeginRecord(FloatRecord()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(writer.Append("bytes"),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(writer.Finish(proto::CheckpointManifest()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

#if defined(__linux__) && !defined(__ANDROID__)
TEST(CheckpointFileTest, WriterCallsFailAfterAFinishThatFailed) {
  const std::string path = CreateEmptyFile("failed_finish.checkpoint");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(CheckpointWriter writer, CheckpointWriter::Create(file));
  ASSERT_OK(writer.BeginRecord(Int16Record()));
  ASSERT_OK(writer.Append(kInt16RecordBytes));
  absl::Status finish_status;
  {
    // The manifest section starts at the third block of the file, which the
    // limit does not let the file reach.
    const ScopedFileSizeLimit limit(2 * schema::kLitertlmBlockSizeBytes);
    finish_status = writer.Finish(proto::CheckpointManifest());
  }
  ASSERT_FALSE(finish_status.ok());

  // The writer does not start over: that would leave two manifests.
  EXPECT_THAT(writer.Finish(proto::CheckpointManifest()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(writer.BeginRecord(FloatRecord()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(writer.Append("bytes"),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument));
}
#endif  // defined(__linux__) && !defined(__ANDROID__)

TEST(CheckpointFileTest, CreateFailsOnAClosedFile) {
  const ScopedFile closed_file;

  EXPECT_THAT(CheckpointWriter::Create(closed_file),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CheckpointFileTest, OpenRejectsFilesThatAreNotContainers) {
  const ScopedFile closed_file;
  EXPECT_THAT(CheckpointReader::Open(closed_file),
              StatusIs(absl::StatusCode::kInvalidArgument));

  const std::string empty_path = CreateEmptyFile("empty.checkpoint");
  EXPECT_THAT(OpenCheckpoint(empty_path),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("the file is empty")));

  const std::string garbage_path = CreateEmptyFile("garbage.checkpoint");
  WriteFile(garbage_path, std::string(100000, 'g'));
  EXPECT_THAT(OpenCheckpoint(garbage_path),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CheckpointFileTest, OpenRejectsAContainerWithoutTheCheckpointSections) {
  const std::string path = CreateEmptyFile("other_container.checkpoint");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(schema::LitertlmWriter writer,
                         schema::LitertlmWriter::Create(file));
    WriteSection(writer, {{"name", "something_else"}}, "bytes");
    ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
  }

  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has no 'checkpoint_manifest' section")));
}

TEST(CheckpointFileTest, OpenRejectsAContainerWithoutAStateSection) {
  const std::string path = CreateEmptyFile("no_state_section.checkpoint");
  WriteContainer(path, {ManifestSection(ManifestWithOneRecord())});

  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has no 'checkpoint_state' section")));
}

TEST(CheckpointFileTest, OpenRejectsAStateSectionOfAnotherDataType) {
  const proto::CheckpointManifest manifest = ManifestWithOneRecord();
  const std::string path = CreateEmptyFile("state_data_type.checkpoint");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(schema::LitertlmWriter writer,
                         schema::LitertlmWriter::Create(file));
    ASSERT_OK_AND_ASSIGN(
        schema::LitertlmWriter::Section state_section,
        writer.BeginSection(schema::AnySectionDataType_TFLiteWeights,
                            {{"name", "checkpoint_state"}}));
    ASSERT_OK(state_section.Append("01234567"));
    ASSERT_OK(state_section.Finish());
    WriteSection(
        writer,
        {{"name", "checkpoint_manifest"}, {"crc32c", ManifestCrcHex(manifest)}},
        manifest.SerializeAsString());
    ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
  }

  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has no 'checkpoint_state' section")));
}

TEST(CheckpointFileTest, OpenRejectsASectionThatIsThereTwice) {
  const proto::CheckpointManifest manifest = ManifestWithOneRecord();
  const std::string path = CreateEmptyFile("duplicate_section.checkpoint");

  WriteContainer(path, {StateSection("01234567"), ManifestSection(manifest),
                        ManifestSection(manifest)});
  EXPECT_THAT(
      OpenCheckpoint(path),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("more than one 'checkpoint_manifest' section")));

  WriteContainer(path, {StateSection("01234567"), StateSection("01234567"),
                        ManifestSection(manifest)});
  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("more than one 'checkpoint_state' section")));
}

TEST(CheckpointFileTest, OpenRejectsAnEmptyManifestSection) {
  const std::string path = CreateEmptyFile("empty_manifest.checkpoint");
  // An empty manifest is what a manifest without any field serializes to, so
  // its checksum is correct.
  WriteContainer(path, {StateSection("01234567"),
                        ManifestSection(proto::CheckpointManifest())});

  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("the manifest section is empty")));
}

TEST(CheckpointFileTest, OpenRejectsAStateSectionThatIsNotAligned) {
  const proto::CheckpointManifest manifest = ManifestWithOneRecord();
  const std::string path = CreateEmptyFile("unaligned_state.checkpoint");

  // The same file is accepted when the state section starts at a block.
  WriteFile(path, MakeCheckpointWithStateAt(schema::kLitertlmBlockSizeBytes,
                                            "01234567", manifest));
  ASSERT_OK(OpenCheckpoint(path));

  WriteFile(path, MakeCheckpointWithStateAt(schema::kLitertlmBlockSizeBytes + 8,
                                            "01234567", manifest));
  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("the state section starts at offset 16392")));
}

TEST(CheckpointFileTest, OpenRejectsATruncatedFile) {
  const std::string path =
      WriteCheckpointWithTwoRecords("truncated.checkpoint");
  const std::string content = ReadFile(path);
  // Cut the file inside the manifest section, which is the last one.
  WriteFile(path, content.substr(0, content.size() - 1));

  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CheckpointFileTest, OpenRejectsAManifestWithoutAValidChecksum) {
  const proto::CheckpointManifest manifest = ManifestWithOneRecord();
  const std::string path = CreateEmptyFile("no_checksum.checkpoint");

  WriteCheckpointContainer(path, manifest, "01234567", std::nullopt);
  EXPECT_THAT(OpenCheckpoint(path), StatusIs(absl::StatusCode::kInvalidArgument,
                                             HasSubstr("no valid checksum")));

  WriteCheckpointContainer(path, manifest, "01234567", "not hex!");
  EXPECT_THAT(OpenCheckpoint(path), StatusIs(absl::StatusCode::kInvalidArgument,
                                             HasSubstr("no valid checksum")));

  // Hexadecimal digits, but not the eight of a checksum.
  for (const char* crc_hex : {"1234567", "123456789", ""}) {
    WriteCheckpointContainer(path, manifest, "01234567", crc_hex);
    EXPECT_THAT(OpenCheckpoint(path),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("no valid checksum")));
  }

  // Eight characters that a lenient parser reads as a hexadecimal number.
  for (const char* crc_hex : {"0x123456", "+1234567", " 1234567", "1234567 "}) {
    SCOPED_TRACE(crc_hex);
    WriteCheckpointContainer(path, manifest, "01234567", crc_hex);
    EXPECT_THAT(OpenCheckpoint(path),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("no valid checksum")));
  }
}

TEST(CheckpointFileTest, OpenReportsDataLossForADamagedManifest) {
  const proto::CheckpointManifest manifest = ManifestWithOneRecord();
  const std::string path = CreateEmptyFile("damaged_manifest.checkpoint");
  // The stored checksum belongs to a different manifest, as it would after a
  // bit flip in the manifest.
  proto::CheckpointManifest other_manifest = manifest;
  other_manifest.set_runtime_version("changed");
  WriteCheckpointContainer(path, manifest, "01234567",
                           ManifestCrcHex(other_manifest));

  EXPECT_THAT(OpenCheckpoint(path), StatusIs(absl::StatusCode::kDataLoss));
}

TEST(CheckpointFileTest, OpenAcceptsAHandWrittenFileThatIsValid) {
  const proto::CheckpointManifest manifest = ManifestWithOneRecord();
  const std::string path = CreateEmptyFile("hand_written.checkpoint");
  WriteCheckpointContainer(path, manifest, "01234567",
                           ManifestCrcHex(manifest));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CheckpointReader> reader,
                       OpenCheckpoint(path));
  EXPECT_THAT(reader->ReadRecord(0),
              ::testing::status::IsOkAndHolds("01234567"));
}

TEST(CheckpointFileTest, OpenRejectsAnUnknownFormatVersion) {
  proto::CheckpointManifest manifest = ManifestWithOneRecord();
  manifest.set_format_version(kCheckpointFormatVersion + 1);
  const std::string path = CreateEmptyFile("future_version.checkpoint");
  WriteCheckpointContainer(path, manifest, "01234567",
                           ManifestCrcHex(manifest));

  EXPECT_THAT(OpenCheckpoint(path), StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(CheckpointFileTest, OpenRejectsAManifestThatCannotBeParsed) {
  const std::string path = CreateEmptyFile("unparsable.checkpoint");
  // Field 1 with wire type 7, which does not exist.
  const std::string not_a_proto = "\x0f\xff\xff\xff";
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK_AND_ASSIGN(schema::LitertlmWriter writer,
                         schema::LitertlmWriter::Create(file));
    WriteSection(writer, {{"name", "checkpoint_state"}}, "");
    WriteSection(
        writer,
        {{"name", "checkpoint_manifest"},
         {"crc32c",
          absl::StrFormat("%08x", static_cast<uint32_t>(
                                      absl::ComputeCrc32c(not_a_proto)))}},
        not_a_proto);
    ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
  }

  EXPECT_THAT(OpenCheckpoint(path), StatusIs(absl::StatusCode::kInvalidArgument,
                                             HasSubstr("cannot be parsed")));
}

TEST(CheckpointFileTest, OpenRejectsRecordsThatDoNotFitTheStateSection) {
  const std::string path = CreateEmptyFile("bad_records.checkpoint");

  // A record that ends past the state section.
  proto::CheckpointManifest manifest = ManifestWithOneRecord();
  manifest.mutable_records(0)->set_dimensions(0, 16);
  manifest.mutable_records(0)->set_size_bytes(16);
  WriteCheckpointContainer(path, manifest, "01234567",
                           ManifestCrcHex(manifest));
  EXPECT_THAT(OpenCheckpoint(path), StatusIs(absl::StatusCode::kInvalidArgument,
                                             HasSubstr("does not fit")));

  // A record that starts past the state section.
  manifest = ManifestWithOneRecord();
  manifest.mutable_records(0)->set_offset(uint64_t{1} << 60);
  WriteCheckpointContainer(path, manifest, "01234567",
                           ManifestCrcHex(manifest));
  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // A size that does not match the dimensions.
  manifest = ManifestWithOneRecord();
  manifest.mutable_records(0)->set_size_bytes(4);
  WriteCheckpointContainer(path, manifest, "01234567",
                           ManifestCrcHex(manifest));
  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Dimensions whose product overflows.
  manifest = ManifestWithOneRecord();
  manifest.mutable_records(0)->add_dimensions(int64_t{1} << 62);
  WriteCheckpointContainer(path, manifest, "01234567",
                           ManifestCrcHex(manifest));
  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // A negative dimension.
  manifest = ManifestWithOneRecord();
  manifest.mutable_records(0)->set_dimensions(0, -8);
  WriteCheckpointContainer(path, manifest, "01234567",
                           ManifestCrcHex(manifest));
  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CheckpointFileTest, OpenRejectsARecordThatIsNotAligned) {
  const std::string path = CreateEmptyFile("unaligned_record.checkpoint");
  // A state section in which the record fits at offset 8 and at offset 64.
  const std::string state = std::string(64, '-') + "01234567";

  proto::CheckpointManifest manifest = ManifestWithOneRecord();
  manifest.mutable_records(0)->set_offset(64);
  WriteCheckpointContainer(path, manifest, state, ManifestCrcHex(manifest));
  {
    // The reader is gone before the file is written again: a file cannot be
    // changed while a reader has it mapped.
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<CheckpointReader> reader,
                         OpenCheckpoint(path));
    EXPECT_THAT(reader->ReadRecord(0),
                ::testing::status::IsOkAndHolds("01234567"));
  }

  manifest.mutable_records(0)->set_offset(8);
  WriteCheckpointContainer(path, manifest, state, ManifestCrcHex(manifest));
  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("starts at offset 8 of the state section")));
}

TEST(CheckpointFileTest, ReadRecordReturnsAlignedBytes) {
  const std::string path =
      WriteCheckpointWithTwoRecords("aligned_bytes.checkpoint");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CheckpointReader> reader,
                       OpenCheckpoint(path));
  for (size_t i = 0; i < 2; ++i) {
    ASSERT_OK_AND_ASSIGN(const absl::string_view bytes, reader->ReadRecord(i));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(bytes.data()) % 64, 0);
  }
}

TEST(CheckpointFileTest, OpenRejectsRecordsWithBadNamesOrTypes) {
  const std::string path = CreateEmptyFile("bad_names.checkpoint");

  // Two records with the same name.
  proto::CheckpointManifest manifest = ManifestWithOneRecord();
  *manifest.add_records() = manifest.records(0);
  WriteCheckpointContainer(path, manifest, "01234567",
                           ManifestCrcHex(manifest));
  EXPECT_THAT(OpenCheckpoint(path), StatusIs(absl::StatusCode::kInvalidArgument,
                                             HasSubstr("empty or used twice")));

  // A record without a name.
  manifest = ManifestWithOneRecord();
  manifest.mutable_records(0)->clear_name();
  WriteCheckpointContainer(path, manifest, "01234567",
                           ManifestCrcHex(manifest));
  EXPECT_THAT(OpenCheckpoint(path), StatusIs(absl::StatusCode::kInvalidArgument,
                                             HasSubstr("empty or used twice")));

  // A record without an element type.
  manifest = ManifestWithOneRecord();
  manifest.mutable_records(0)->clear_element_type();
  WriteCheckpointContainer(path, manifest, "01234567",
                           ManifestCrcHex(manifest));
  EXPECT_THAT(OpenCheckpoint(path),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unknown element type")));
}

TEST(CheckpointFileTest, ReadRecordReportsDataLossOnlyForTheDamagedRecord) {
  const std::string path = WriteCheckpointWithTwoRecords("damaged.checkpoint");
  std::string content = ReadFile(path);
  // The state section is the first section, so it starts at the first block
  // boundary, and the first record starts at its beginning.
  ASSERT_EQ(
      content.substr(schema::kLitertlmBlockSizeBytes, kFloatRecordBytes.size()),
      kFloatRecordBytes);
  content[schema::kLitertlmBlockSizeBytes + 5] ^= 0x01;
  WriteFile(path, content);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CheckpointReader> reader,
                       OpenCheckpoint(path));
  EXPECT_THAT(reader->ReadRecord(0),
              StatusIs(absl::StatusCode::kDataLoss,
                       HasSubstr("'kv_cache_k_0' does not match")));
  // The failure is not forgotten.
  EXPECT_THAT(reader->ReadRecord(0), StatusIs(absl::StatusCode::kDataLoss));
  EXPECT_THAT(reader->ReadRecord(1),
              ::testing::status::IsOkAndHolds(kInt16RecordBytes));
}

TEST(CheckpointFileTest, ReadRecordRejectsAnIndexWithoutARecord) {
  const std::string path =
      WriteCheckpointWithTwoRecords("out_of_range.checkpoint");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CheckpointReader> reader,
                       OpenCheckpoint(path));
  EXPECT_THAT(reader->ReadRecord(2), StatusIs(absl::StatusCode::kOutOfRange));
}

}  // namespace
}  // namespace litert::lm
