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

#include "runtime/components/checkpoint/model_identity.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <ios>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/crc/crc32c.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/proto/checkpoint_manifest.pb.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ModelIdentity = proto::CheckpointManifest::ModelIdentity;
using ::testing::status::StatusIs;

constexpr size_t kKiB = 1024;

// Returns `size` bytes that differ from one position to the next, and from one
// 4 KiB block to the next.
std::string MakeContent(size_t size) {
  std::string content(size, '\0');
  for (size_t i = 0; i < size; ++i) {
    content[i] = static_cast<char>((i * 31 + i / 4096) % 251);
  }
  return content;
}

// Writes `content` to a file in the test's temporary directory and returns the
// identity of that file.
absl::StatusOr<ModelIdentity> IdentityOf(absl::string_view content) {
  const std::string path =
      (std::filesystem::path(::testing::TempDir()) / "model.bin").string();
  {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(content.data(), content.size());
  }
  absl::StatusOr<ScopedFile> file = ScopedFile::Open(path);
  if (!file.ok()) return file.status();
  return ComputeModelIdentity(*file);
}

// Returns `content` with the byte at `offset` changed.
std::string WithByteChanged(std::string content, size_t offset) {
  content[offset] ^= 0x5A;
  return content;
}

TEST(ModelIdentityTest, RecordsTheSchemeAndTheFileSize) {
  ASSERT_OK_AND_ASSIGN(const ModelIdentity identity,
                       IdentityOf(MakeContent(1000)));

  EXPECT_EQ(identity.scheme(), ModelIdentity::SCHEME_SAMPLED_BLOCKS_V1);
  EXPECT_EQ(identity.size_bytes(), 1000);
}

TEST(ModelIdentityTest, IsTheSameForTheSameContent) {
  const std::string content = MakeContent(300 * kKiB);
  ASSERT_OK_AND_ASSIGN(const ModelIdentity first, IdentityOf(content));
  ASSERT_OK_AND_ASSIGN(const ModelIdentity second, IdentityOf(content));

  EXPECT_TRUE(IsSameModel(first, second));
  EXPECT_EQ(first.content_crc32c(), second.content_crc32c());
}

TEST(ModelIdentityTest, CoversAllOfASmallFile) {
  // 128 KiB is the largest file that is covered in full.
  const std::string content = MakeContent(128 * kKiB);
  ASSERT_OK_AND_ASSIGN(const ModelIdentity identity, IdentityOf(content));

  EXPECT_EQ(identity.content_crc32c(),
            static_cast<uint32_t>(absl::ComputeCrc32c(content)));
  for (const size_t offset :
       {size_t{0}, 20 * kKiB, 77 * kKiB + 123, 128 * kKiB - 1}) {
    SCOPED_TRACE(absl::StrCat("offset ", offset));
    ASSERT_OK_AND_ASSIGN(const ModelIdentity changed,
                         IdentityOf(WithByteChanged(content, offset)));
    EXPECT_FALSE(IsSameModel(identity, changed));
  }
}

TEST(ModelIdentityTest, SamplesALargeFileAsTheSchemeSays) {
  // The file is 1 byte larger than the largest file covered in full.
  const size_t file_size = 128 * kKiB + 1;
  const std::string content = MakeContent(file_size);
  // The first 16 KiB, then 16 blocks of 4 KiB: block i starts at
  // i * ((file_size - 4096) / 16) for i in [1, 15], and the last block ends at
  // the end of the file.
  const size_t stride = (file_size - 4 * kKiB) / 16;
  absl::crc32c_t expected_crc =
      absl::ComputeCrc32c(content.substr(0, 16 * kKiB));
  for (size_t i = 1; i <= 15; ++i) {
    expected_crc =
        absl::ExtendCrc32c(expected_crc, content.substr(i * stride, 4 * kKiB));
  }
  expected_crc =
      absl::ExtendCrc32c(expected_crc, content.substr(file_size - 4 * kKiB));

  ASSERT_OK_AND_ASSIGN(const ModelIdentity identity, IdentityOf(content));

  EXPECT_EQ(identity.size_bytes(), file_size);
  EXPECT_EQ(identity.content_crc32c(), static_cast<uint32_t>(expected_crc));
}

TEST(ModelIdentityTest, DetectsChangesInTheSampledPartsOfALargeFile) {
  const size_t file_size = 5000 * kKiB + 321;
  const std::string content = MakeContent(file_size);
  ASSERT_OK_AND_ASSIGN(const ModelIdentity identity, IdentityOf(content));
  const size_t stride = (file_size - 4 * kKiB) / 16;

  for (const size_t offset : {
           size_t{0},                  // The first byte.
           16 * kKiB - 1,              // The last byte of the first 16 KiB.
           stride,                     // The first byte of block 1.
           7 * stride + 4 * kKiB - 1,  // The last byte of block 7.
           15 * stride + 100,          // Inside block 15.
           file_size - 4 * kKiB,       // The first byte of the last block.
           file_size - 1,              // The last byte.
       }) {
    SCOPED_TRACE(absl::StrCat("offset ", offset));
    ASSERT_OK_AND_ASSIGN(const ModelIdentity changed,
                         IdentityOf(WithByteChanged(content, offset)));
    EXPECT_FALSE(IsSameModel(identity, changed));
  }
}

TEST(ModelIdentityTest, DiffersForFilesOfDifferentSizes) {
  const std::string content = MakeContent(300 * kKiB);
  ASSERT_OK_AND_ASSIGN(const ModelIdentity identity, IdentityOf(content));
  ASSERT_OK_AND_ASSIGN(const ModelIdentity shorter,
                       IdentityOf(content.substr(0, content.size() - 1)));

  EXPECT_FALSE(IsSameModel(identity, shorter));
}

TEST(ModelIdentityTest, ABufferGetsTheIdentityOfAFileWithTheSameBytes) {
  // An empty model, one that is covered in full, the two sizes around the
  // limit of that, and one that is sampled.
  for (const size_t size : {size_t{0}, size_t{1000}, 128 * kKiB, 128 * kKiB + 1,
                            5000 * kKiB + 321}) {
    SCOPED_TRACE(absl::StrCat("size ", size));
    const std::string content = MakeContent(size);
    ASSERT_OK_AND_ASSIGN(const ModelIdentity file_identity,
                         IdentityOf(content));

    const ModelIdentity buffer_identity =
        ComputeModelIdentityFromBuffer(content);

    EXPECT_EQ(buffer_identity.scheme(), file_identity.scheme());
    EXPECT_EQ(buffer_identity.size_bytes(), file_identity.size_bytes());
    EXPECT_EQ(buffer_identity.content_crc32c(), file_identity.content_crc32c());
    EXPECT_TRUE(IsSameModel(buffer_identity, file_identity));
  }
}

TEST(ModelIdentityTest, ABufferWithOtherBytesGetsAnotherIdentity) {
  const std::string content = MakeContent(300 * kKiB);

  EXPECT_FALSE(
      IsSameModel(ComputeModelIdentityFromBuffer(content),
                  ComputeModelIdentityFromBuffer(WithByteChanged(content, 0))));
}

TEST(ModelIdentityTest, IdentifiesAnEmptyFile) {
  ASSERT_OK_AND_ASSIGN(const ModelIdentity identity, IdentityOf(""));

  EXPECT_EQ(identity.scheme(), ModelIdentity::SCHEME_SAMPLED_BLOCKS_V1);
  EXPECT_EQ(identity.size_bytes(), 0);
  EXPECT_EQ(identity.content_crc32c(), 0);
}

TEST(ModelIdentityTest, FailsOnAClosedFile) {
  const ScopedFile closed_file;

  EXPECT_THAT(ComputeModelIdentity(closed_file),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ModelIdentityTest, IsSameModelComparesEveryField) {
  ModelIdentity identity;
  identity.set_scheme(ModelIdentity::SCHEME_SAMPLED_BLOCKS_V1);
  identity.set_size_bytes(1000);
  identity.set_content_crc32c(0x12345678);
  EXPECT_TRUE(IsSameModel(identity, identity));

  ModelIdentity other = identity;
  other.set_size_bytes(1001);
  EXPECT_FALSE(IsSameModel(identity, other));

  other = identity;
  other.set_content_crc32c(0x12345679);
  EXPECT_FALSE(IsSameModel(identity, other));

  // Another scheme with the same size and checksum.
  other = identity;
  other.set_scheme(ModelIdentity::SCHEME_LITERTLM_HEADER_V1);
  EXPECT_FALSE(IsSameModel(identity, other));
  EXPECT_FALSE(IsSameModel(other, identity));
}

TEST(ModelIdentityTest, IsSameModelNeverMatchesWithoutAScheme) {
  // An identity that was never computed, as a default manifest has.
  const ModelIdentity unset;
  EXPECT_FALSE(IsSameModel(unset, unset));

  ModelIdentity identity;
  identity.set_scheme(ModelIdentity::SCHEME_SAMPLED_BLOCKS_V1);
  EXPECT_FALSE(IsSameModel(identity, unset));
  EXPECT_FALSE(IsSameModel(unset, identity));
}

TEST(ModelIdentityTest, IsSameModelNeverMatchesASchemeItDoesNotKnow) {
  // A scheme that a later version of the runtime could have written.
  ModelIdentity identity;
  identity.set_scheme(static_cast<ModelIdentity::Scheme>(99));
  identity.set_size_bytes(1000);
  identity.set_content_crc32c(0x12345678);

  EXPECT_FALSE(IsSameModel(identity, identity));
}

}  // namespace
}  // namespace litert::lm
