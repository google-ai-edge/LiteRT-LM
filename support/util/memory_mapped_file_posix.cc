// Copyright 2024 The ODML Authors.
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

#include <fcntl.h>
#include <sys/mman.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "support/util/memory_mapped_file.h"
#include "support/util/scoped_file.h"
#include "support/util/status_macros.h"

namespace litert::support {
namespace {

class MemoryMappedFilePosix : public MemoryMappedFile {
 public:
  // `mapping` is what mmap() returned for `mapping_length` bytes. The range of
  // the file starts `data_offset` bytes into the mapping and has `length`
  // bytes.
  MemoryMappedFilePosix(void* mapping, uint64_t mapping_length,
                        uint64_t data_offset, uint64_t length)
      : mapping_(mapping),
        mapping_length_(mapping_length),
        data_(static_cast<char*>(mapping) + data_offset),
        length_(length) {}
  ~MemoryMappedFilePosix() override { munmap(mapping_, mapping_length_); }

  // The object owns the mapping and is only handed out behind a pointer, so it
  // is neither copied nor moved.
  MemoryMappedFilePosix(const MemoryMappedFilePosix&) = delete;
  MemoryMappedFilePosix& operator=(const MemoryMappedFilePosix&) = delete;

  uint64_t length() override { return length_; }

  void* data() override { return data_; }

 private:
  // The mapping, which starts at an aligned offset of the file.
  void* mapping_;
  uint64_t mapping_length_;
  // The range of the file inside the mapping.
  void* data_;
  uint64_t length_;
};

}  // namespace

// static
size_t MemoryMappedFile::GetOffsetAlignment() { return getpagesize(); }

// static
absl::StatusOr<std::unique_ptr<MemoryMappedFile>> MemoryMappedFile::Create(
    absl::string_view path, Access access) {
  ASSIGN_OR_RETURN(auto scoped_file, ScopedFile::Open(path));
  return Create(scoped_file.file(), 0, 0, "", access);
}

// static
absl::StatusOr<std::unique_ptr<MemoryMappedFile>> MemoryMappedFile::Create(
    int file, uint64_t offset, uint64_t length, absl::string_view key,
    Access access) {
  ASSIGN_OR_RETURN(size_t file_size, ScopedFile::GetSize(file));
  RET_CHECK_LE(offset, file_size)
      << "Offset (" << offset << ") is greater than file size (" << file_size
      << ").";

  // Compared without adding `offset` to `length`: the sum can wrap around.
  if (length > file_size - offset) {
    if (file_size % GetOffsetAlignment() != 0) {
      RET_CHECK(false) << "Length (" << length << ") and offset (" << offset
                       << ") are too large for file size (" << file_size
                       << ") and the file size is not a multiple of the OS "
                          "alignment requirement ("
                       << GetOffsetAlignment()
                       << "). The file might not have enough padding.";
    } else {
      RET_CHECK(false) << "Length (" << length << ") and offset (" << offset
                       << ") are too large for file size (" << file_size
                       << ").";
    }
  }

  if (length == 0) {
    length = file_size - offset;
  }
  RET_CHECK_GT(length, 0) << "Cannot map an empty range of a file.";

  // mmap() only maps from a multiple of the page size, so the mapping starts
  // at the last one at or before `offset`.
  const uint64_t alignment_gap = offset % GetOffsetAlignment();
  const uint64_t mapping_offset = offset - alignment_gap;
  const uint64_t mapping_length = length + alignment_gap;

#ifdef __APPLE__
  const int prot =
      access == Access::kRead ? PROT_READ : (PROT_READ | PROT_WRITE);
  const int flags = access == Access::kRead ? MAP_SHARED : MAP_PRIVATE;
  void* data = mmap(nullptr, mapping_length, prot, flags, file, mapping_offset);
#else
  void* data = mmap(nullptr, mapping_length, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE, file, mapping_offset);
#endif
  RET_CHECK_NE(data, MAP_FAILED) << "Failed to map, error: " << strerror(errno);
  RET_CHECK_NE(data, nullptr) << "Failed to map.";
#ifdef __APPLE__
  // Mark it not needed to avoid unnecessary page loading on MacOS or iOS.
  // Skip MADV_DONTNEED for read-only mappings (e.g., host-mapped GPU weights)
  // so existing warm page-table entries are not evicted.
  if (access != Access::kRead &&
      madvise(data, mapping_length, MADV_DONTNEED) != 0) {
    ABSL_LOG(WARNING) << "madvise failed: " << strerror(errno);
  }
#else
  // Skip MADV_WILLNEED for read-only mappings so callers inspecting only
  // metadata pages do not trigger kernel readahead for the entire region.
  if (access != Access::kRead &&
      madvise(data, mapping_length, MADV_WILLNEED) != 0) {
    ABSL_LOG(WARNING) << "madvise failed: " << strerror(errno);
  }
#endif

  return std::make_unique<MemoryMappedFilePosix>(data, mapping_length,
                                                 alignment_gap, length);
}

absl::StatusOr<std::unique_ptr<MemoryMappedFile>>
MemoryMappedFile::CreateMutable(absl::string_view path) {
  ASSIGN_OR_RETURN(auto scoped_file, ScopedFile::OpenWritable(path));
  return CreateMutable(scoped_file.file());
}

absl::StatusOr<std::unique_ptr<MemoryMappedFile>>
MemoryMappedFile::CreateMutable(int file, uint64_t offset, uint64_t length,
                                absl::string_view key) {
  ASSIGN_OR_RETURN(size_t file_size, ScopedFile::GetSize(file));
  RET_CHECK_LE(offset, file_size)
      << "Offset (" << offset << ") is greater than file size (" << file_size
      << ").";

  // Compared without adding `offset` to `length`: the sum can wrap around.
  if (length > file_size - offset) {
    if (file_size % GetOffsetAlignment() != 0) {
      RET_CHECK(false) << "Length (" << length << ") and offset (" << offset
                       << ") are too large for file size (" << file_size
                       << ") and the file size is not a multiple of the OS "
                          "alignment requirement ("
                       << GetOffsetAlignment()
                       << "). The file might not have enough padding.";
    } else {
      RET_CHECK(false) << "Length (" << length << ") and offset (" << offset
                       << ") are too large for file size (" << file_size
                       << ").";
    }
  }

  if (length == 0) {
    length = file_size - offset;
  }
  RET_CHECK_GT(length, 0) << "Cannot map an empty range of a file.";

  // mmap() only maps from a multiple of the page size, so the mapping starts
  // at the last one at or before `offset`.
  const uint64_t alignment_gap = offset % GetOffsetAlignment();
  const uint64_t mapping_length = length + alignment_gap;
  void* data = mmap(nullptr, mapping_length, PROT_READ | PROT_WRITE, MAP_SHARED,
                    file, offset - alignment_gap);
  RET_CHECK_NE(data, MAP_FAILED) << "Failed to map, error: " << strerror(errno);
  RET_CHECK_NE(data, nullptr) << "Failed to map.";

  return std::make_unique<MemoryMappedFilePosix>(data, mapping_length,
                                                 alignment_gap, length);
}

}  // namespace litert::support
