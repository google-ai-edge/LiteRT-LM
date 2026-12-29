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

#include "runtime/util/zip_utils.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/model_asset_bundle_resources.h"
#include "runtime/util/test_utils.h"  // NOLINT

namespace litert::lm {

namespace {

using ::testing::HasSubstr;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;
using ::testing::status::StatusIs;

void AppendLe16(std::string& out, uint16_t val) {
  out.push_back(static_cast<char>(val & 0xFF));
  out.push_back(static_cast<char>((val >> 8) & 0xFF));
}

void AppendLe32(std::string& out, uint32_t val) {
  out.push_back(static_cast<char>(val & 0xFF));
  out.push_back(static_cast<char>((val >> 8) & 0xFF));
  out.push_back(static_cast<char>((val >> 16) & 0xFF));
  out.push_back(static_cast<char>((val >> 24) & 0xFF));
}

// Builds a minimal STORE-mode ZIP archive with one entry whose central
// directory and local header report `claimed_size` bytes.
std::string BuildSingleEntryStoreZip(absl::string_view entry_name,
                                     absl::string_view payload,
                                     uint32_t claimed_size) {
  std::string zip;
  const uint16_t name_len = static_cast<uint16_t>(entry_name.size());

  // Local file header (30 bytes + name_len).
  AppendLe32(zip, 0x04034b50);    // Local file header signature.
  AppendLe16(zip, 20);            // Version needed to extract.
  AppendLe16(zip, 0);             // General purpose bit flag.
  AppendLe16(zip, 0);             // Compression method: STORE (0).
  AppendLe16(zip, 0);             // Last mod file time.
  AppendLe16(zip, 0);             // Last mod file date.
  AppendLe32(zip, 0);             // CRC-32.
  AppendLe32(zip, claimed_size);  // Compressed size.
  AppendLe32(zip, claimed_size);  // Uncompressed size.
  AppendLe16(zip, name_len);      // File name length.
  AppendLe16(zip, 0);             // Extra field length.
  zip.append(entry_name.data(), entry_name.size());

  // File data.
  zip.append(payload.data(), payload.size());

  const uint32_t cd_offset = static_cast<uint32_t>(zip.size());

  // Central directory file header (46 bytes + name_len).
  AppendLe32(zip, 0x02014b50);    // Central file header signature.
  AppendLe16(zip, 20);            // Version made by.
  AppendLe16(zip, 20);            // Version needed to extract.
  AppendLe16(zip, 0);             // General purpose bit flag.
  AppendLe16(zip, 0);             // Compression method: STORE (0).
  AppendLe16(zip, 0);             // Last mod file time.
  AppendLe16(zip, 0);             // Last mod file date.
  AppendLe32(zip, 0);             // CRC-32.
  AppendLe32(zip, claimed_size);  // Compressed size.
  AppendLe32(zip, claimed_size);  // Uncompressed size.
  AppendLe16(zip, name_len);      // File name length.
  AppendLe16(zip, 0);             // Extra field length.
  AppendLe16(zip, 0);             // File comment length.
  AppendLe16(zip, 0);             // Disk number start.
  AppendLe16(zip, 0);             // Internal file attributes.
  AppendLe32(zip, 0);             // External file attributes.
  AppendLe32(zip, 0);             // Relative offset of local header.
  zip.append(entry_name.data(), entry_name.size());

  const uint32_t cd_size = static_cast<uint32_t>(zip.size()) - cd_offset;

  // End of central directory record (22 bytes).
  AppendLe32(zip, 0x06054b50);  // End of central dir signature.
  AppendLe16(zip, 0);           // Number of this disk.
  AppendLe16(zip, 0);           // Disk where central directory starts.
  AppendLe16(zip, 1);           // Number of central dir records on this disk.
  AppendLe16(zip, 1);           // Total number of central dir records.
  AppendLe32(zip, cd_size);     // Size of central directory.
  AppendLe32(zip, cd_offset);   // Offset of start of central directory.
  AppendLe16(zip, 0);           // ZIP file comment length.

  return zip;
}

TEST(ZipUtilsTest, ExtractFilesFromZipFile) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_new_metadata.task";

  ASSERT_OK_AND_ASSIGN(auto file,
                       MemoryMappedFile::Create(model_path.string()));
  absl::string_view data(reinterpret_cast<const char*>(file->data()),
                         file->length());

  ASSERT_OK_AND_ASSIGN(auto files, ExtractFilesfromZipFile(data));

  EXPECT_THAT(files,
              UnorderedElementsAre(
                  Pair("TF_LITE_PREFILL_DECODE", OffsetAndSize{56, 27440104}),
                  Pair("TOKENIZER_MODEL", OffsetAndSize{27440208, 4689074}),
                  Pair("METADATA", OffsetAndSize{32129324, 22})));
}

TEST(ZipUtilsTest, RejectsEntryExtendingPastArchiveBounds) {
  constexpr absl::string_view kEntryName = "TOKENIZER_MODEL";
  constexpr absl::string_view kPayload = "ABCD";
  // Local header is 30 + 15 = 45 bytes; total archive size is 132 bytes.
  constexpr size_t kEntryOffset = 30 + kEntryName.size();
  const std::string valid_zip =
      BuildSingleEntryStoreZip(kEntryName, kPayload, kPayload.size());
  const size_t archive_size = valid_zip.size();
  ASSERT_EQ(archive_size, 132);

  // Exact payload size succeeds.
  ASSERT_OK_AND_ASSIGN(auto valid_files, ExtractFilesfromZipFile(valid_zip));
  EXPECT_THAT(valid_files,
              UnorderedElementsAre(Pair(
                  kEntryName, OffsetAndSize{kEntryOffset, kPayload.size()})));

  // Exact boundary (offset + size == archive_size) is accepted.
  const uint32_t max_valid_size =
      static_cast<uint32_t>(archive_size - kEntryOffset);
  const std::string boundary_zip =
      BuildSingleEntryStoreZip(kEntryName, kPayload, max_valid_size);
  ASSERT_OK_AND_ASSIGN(auto boundary_files,
                       ExtractFilesfromZipFile(boundary_zip));
  EXPECT_THAT(boundary_files,
              UnorderedElementsAre(Pair(
                  kEntryName, OffsetAndSize{kEntryOffset, max_valid_size})));

  // Off-by-one past end, large claimed size (4 MiB), and max uint32_t size
  // must all be rejected by both ExtractFilesfromZipFile and
  // ModelAssetBundleResources::Create.
  for (uint32_t bad_size :
       {max_valid_size + 1, uint32_t{0x00400000}, uint32_t{0xFFFFFFFF}}) {
    std::string bad_zip =
        BuildSingleEntryStoreZip(kEntryName, kPayload, bad_size);
    EXPECT_THAT(ExtractFilesfromZipFile(bad_zip),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("extends past end of archive")))
        << "bad_size=" << bad_size;

    ASSERT_OK_AND_ASSIGN(auto in_mem_file,
                         InMemoryFile::Create(std::move(bad_zip)));
    std::shared_ptr<MemoryMappedFile> mapped_file = std::move(in_mem_file);
    EXPECT_THAT(ModelAssetBundleResources::Create("test_tag", mapped_file),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("extends past end of archive")))
        << "bad_size=" << bad_size;
  }
}

class ShrinkableMemoryMappedFile : public MemoryMappedFile {
 public:
  explicit ShrinkableMemoryMappedFile(std::string blob)
      : blob_(std::move(blob)), reported_length_(blob_.size()) {}

  uint64_t length() override { return reported_length_; }
  void* data() override { return blob_.data(); }

  void set_reported_length(uint64_t length) { reported_length_ = length; }

 private:
  std::string blob_;
  uint64_t reported_length_;
};

TEST(ZipUtilsTest, ModelAssetBundleResourcesGetFileRejectsOutOfRangeEntry) {
  constexpr absl::string_view kEntryName = "TOKENIZER_MODEL";
  constexpr absl::string_view kPayload = "ABCD";
  constexpr size_t kEntryOffset = 30 + kEntryName.size();
  std::string valid_zip =
      BuildSingleEntryStoreZip(kEntryName, kPayload, kPayload.size());

  auto shrinkable_file =
      std::make_shared<ShrinkableMemoryMappedFile>(std::move(valid_zip));
  ASSERT_OK_AND_ASSIGN(auto resources, ModelAssetBundleResources::Create(
                                           "test_tag", shrinkable_file));

  // Succeeds while reported length covers [offset, offset + size).
  ASSERT_OK_AND_ASSIGN(absl::string_view content,
                       resources->GetFile(kEntryName));
  EXPECT_EQ(content, kPayload);

  // Fails with kOutOfRange if size exceeds remaining length.
  shrinkable_file->set_reported_length(kEntryOffset + kPayload.size() - 1);
  EXPECT_THAT(resources->GetFile(kEntryName),
              StatusIs(absl::StatusCode::kOutOfRange));

  // Fails with kOutOfRange if offset itself exceeds reported length.
  shrinkable_file->set_reported_length(kEntryOffset - 1);
  EXPECT_THAT(resources->GetFile(kEntryName),
              StatusIs(absl::StatusCode::kOutOfRange));
}

}  // namespace

}  // namespace litert::lm
