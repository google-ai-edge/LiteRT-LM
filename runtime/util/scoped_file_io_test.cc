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

#include "runtime/util/scoped_file_io.h"

#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <string>

#if defined(_WIN32)
#include <Windows.h>
#else
#include <unistd.h>

#include <cstdio>
#endif

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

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

// Returns the current position of `file`, which reads and writes without an
// explicit offset start from, or -1 if it cannot be read.
int64_t GetFilePosition(const ScopedFile& file) {
#if defined(_WIN32)
  LARGE_INTEGER position = {};
  if (!::SetFilePointerEx(file.file(), LARGE_INTEGER{}, &position,
                          FILE_CURRENT)) {
    return -1;
  }
  return position.QuadPart;
#else
  return ::lseek(file.file(), 0, SEEK_CUR);
#endif
}

TEST(ScopedFileIoTest, WriteFileAtWritesAtOffsetsInAnyOrder) {
  const std::string path = CreateEmptyFile("write_any_order.bin");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    EXPECT_OK(WriteFileAt(file, 5, "world"));
    EXPECT_OK(WriteFileAt(file, 0, "hello"));
  }

  EXPECT_EQ(ReadFile(path), "helloworld");
}

TEST(ScopedFileIoTest, WriteFileAtPastTheEndLeavesZerosInTheGap) {
  const std::string path = CreateEmptyFile("write_gap.bin");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    EXPECT_OK(WriteFileAt(file, 0, "ab"));
    EXPECT_OK(WriteFileAt(file, 4, "cd"));
  }

  EXPECT_EQ(ReadFile(path), std::string("ab\0\0cd", 6));
}

TEST(ScopedFileIoTest, WriteFileAtOverwritesWithoutChangingTheSize) {
  const std::string path = CreateEmptyFile("overwrite.bin");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    EXPECT_OK(WriteFileAt(file, 0, "abcdef"));
    EXPECT_OK(WriteFileAt(file, 2, "XY"));
  }

  EXPECT_EQ(ReadFile(path), "abXYef");
}

TEST(ScopedFileIoTest, WriteFileAtWithNoDataDoesNotGrowTheFile) {
  const std::string path = CreateEmptyFile("write_empty.bin");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    EXPECT_OK(WriteFileAt(file, 100, ""));
  }

  EXPECT_EQ(ReadFile(path), "");
}

TEST(ScopedFileIoTest, WriteFileAtDoesNotMoveTheFilePosition) {
  const std::string path = CreateEmptyFile("write_position.bin");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_EQ(GetFilePosition(file), 0);

  ASSERT_OK(WriteFileAt(file, 3, "abc"));

  EXPECT_EQ(GetFilePosition(file), 0);
}

TEST(ScopedFileIoTest, WriteFileAtRejectsAnOffsetThatOverflows) {
  const std::string path = CreateEmptyFile("write_overflow.bin");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    // The write would end past the largest offset.
    EXPECT_THAT(
        WriteFileAt(file, std::numeric_limits<uint64_t>::max() - 1, "abc"),
        StatusIs(absl::StatusCode::kInvalidArgument));
    // File offsets are signed: the write would start at the largest one and
    // end past it.
    EXPECT_THAT(WriteFileAt(file, std::numeric_limits<int64_t>::max(), "ab"),
                StatusIs(absl::StatusCode::kInvalidArgument));
    // An offset past the largest one is invalid even when nothing is written.
    EXPECT_THAT(WriteFileAt(file, uint64_t{1} << 63, ""),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  EXPECT_EQ(ReadFile(path), "");
}

TEST(ScopedFileIoTest, WriteFileAtFailsOnAClosedFile) {
  EXPECT_THAT(WriteFileAt(ScopedFile(), 0, "data"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ScopedFileIoTest, WriteFileAtFailsOnAReadOnlyFile) {
  const std::string path = CreateEmptyFile("read_only.bin");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::Open(path));

  EXPECT_FALSE(WriteFileAt(file, 0, "data").ok());
}

TEST(ScopedFileIoTest, ResizeFileShrinksTheFile) {
  const std::string path = CreateEmptyFile("shrink.bin");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK(WriteFileAt(file, 0, "abcdef"));
    EXPECT_OK(ResizeFile(file, 2));
  }

  EXPECT_EQ(ReadFile(path), "ab");
}

TEST(ScopedFileIoTest, ResizeFileGrowsTheFileWithZeros) {
  const std::string path = CreateEmptyFile("grow.bin");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK(WriteFileAt(file, 0, "ab"));
    EXPECT_OK(ResizeFile(file, 4));
  }

  EXPECT_EQ(ReadFile(path), std::string("ab\0\0", 4));
}

TEST(ScopedFileIoTest, ResizeFileRejectsASizeThatOverflows) {
  const std::string path = CreateEmptyFile("resize_overflow.bin");
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
    ASSERT_OK(WriteFileAt(file, 0, "ab"));
    EXPECT_THAT(ResizeFile(file, std::numeric_limits<uint64_t>::max()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  EXPECT_EQ(ReadFile(path), "ab");
}

TEST(ScopedFileIoTest, ResizeFileFailsOnAReadOnlyFile) {
  const std::string path = CreateEmptyFile("resize_read_only.bin");
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::Open(path));

  EXPECT_FALSE(ResizeFile(file, 4).ok());
}

TEST(ScopedFileIoTest, ResizeFileFailsOnAClosedFile) {
  EXPECT_THAT(ResizeFile(ScopedFile(), 0),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::lm
