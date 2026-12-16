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

#include <windows.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "support/util/memory_mapped_file.h"
#include "support/util/scoped_file.h"
#include "support/util/status_macros.h"

namespace litert::support {
namespace {

class MemoryMappedFileWin : public MemoryMappedFile {
 public:
  // `view` is what MapViewOfFile() returned for `hmap`. The range of the file
  // starts `data_offset` bytes into the view and has `length` bytes.
  MemoryMappedFileWin(HANDLE hmap, void* view, uint64_t data_offset,
                      uint64_t length)
      : hmap_(hmap),
        view_(view),
        data_(static_cast<char*>(view) + data_offset),
        length_(length) {}

  ~MemoryMappedFileWin() override {
    ::UnmapViewOfFile(view_);
    ::CloseHandle(hmap_);
  }

  // The object owns the mapping and is only handed out behind a pointer, so it
  // is neither copied nor moved.
  MemoryMappedFileWin(const MemoryMappedFileWin&) = delete;
  MemoryMappedFileWin& operator=(const MemoryMappedFileWin&) = delete;

  uint64_t length() override { return length_; }

  void* data() override { return data_; }

 private:
  HANDLE hmap_;
  // The view of the mapping, which starts at an aligned offset of the file.
  void* view_;
  // The range of the file inside the view.
  void* data_;
  uint64_t length_;
};

absl::StatusOr<std::unique_ptr<MemoryMappedFile>> CreateImpl(
    HANDLE hfile, uint64_t offset, uint64_t length, const char* key,
    MemoryMappedFile::Access access) {
  ASSIGN_OR_RETURN(size_t file_size, ScopedFile::GetSize(hfile));
  RET_CHECK_LE(offset, file_size)
      << "Offset (" << offset << ") is greater than file size (" << file_size
      << ").";

  // Compared without adding `offset` to `length`: the sum can wrap around.
  if (length > file_size - offset) {
    if (file_size % MemoryMappedFile::GetOffsetAlignment() != 0) {
      RET_CHECK(false) << "Length (" << length << ") and offset (" << offset
                       << ") are too large for file size (" << file_size
                       << ") and the file size is not a multiple of the OS "
                          "alignment requirement ("
                       << MemoryMappedFile::GetOffsetAlignment()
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

  // MapViewOfFile() only maps from a multiple of the allocation granularity,
  // so the view starts at the last one at or before `offset`.
  const uint64_t alignment_gap =
      offset % MemoryMappedFile::GetOffsetAlignment();

  DWORD win_access;
  DWORD protect;
  switch (access) {
    case MemoryMappedFile::Access::kRead:
      win_access = FILE_MAP_READ;
      protect = PAGE_READONLY;
      break;
    case MemoryMappedFile::Access::kCopy:
      win_access = FILE_MAP_COPY;
      protect = PAGE_WRITECOPY;
      break;
    case MemoryMappedFile::Access::kWrite:
      win_access = FILE_MAP_ALL_ACCESS;
      protect = PAGE_READWRITE;
      break;
  }

  HANDLE hmap = ::OpenFileMappingA(win_access, false, key);
  if (hmap == NULL) {
    hmap = ::CreateFileMappingA(hfile, nullptr, protect, 0, 0, key);
  }

  RET_CHECK(hmap) << "Failed to create mapping.";
  auto close_hmap = absl::MakeCleanup([hmap] { ::CloseHandle(hmap); });

  ULARGE_INTEGER map_start = {};
  map_start.QuadPart = offset - alignment_gap;
  void* mapped_region =
      ::MapViewOfFile(hmap, win_access, map_start.HighPart, map_start.LowPart,
                      length + alignment_gap);
  RET_CHECK(mapped_region) << "Failed to map.";

  std::move(close_hmap).Cancel();

  return std::make_unique<MemoryMappedFileWin>(hmap, mapped_region,
                                               alignment_gap, length);
}

}  // namespace

// static
size_t MemoryMappedFile::GetOffsetAlignment() {
  SYSTEM_INFO sys_info;
  ::GetSystemInfo(&sys_info);
  return sys_info.dwAllocationGranularity;
}

// static
absl::StatusOr<std::unique_ptr<MemoryMappedFile>> MemoryMappedFile::Create(
    absl::string_view path, Access access) {
  ASSIGN_OR_RETURN(auto scoped_file, ScopedFile::Open(path));
  return CreateImpl(scoped_file.file(), 0, 0, nullptr, access);
}

// static
absl::StatusOr<std::unique_ptr<MemoryMappedFile>> MemoryMappedFile::Create(
    HANDLE file, uint64_t offset, uint64_t length, absl::string_view key,
    Access access) {
  return CreateImpl(file, offset, length, key.empty() ? nullptr : key.data(),
                    access);
}

// static
absl::StatusOr<std::unique_ptr<MemoryMappedFile>>
MemoryMappedFile::CreateMutable(absl::string_view path) {
  ASSIGN_OR_RETURN(auto scoped_file, ScopedFile::OpenWritable(path));
  return CreateImpl(scoped_file.file(), 0, 0, nullptr,
                    MemoryMappedFile::Access::kWrite);
}

absl::StatusOr<std::unique_ptr<MemoryMappedFile>>
MemoryMappedFile::CreateMutable(HANDLE file, uint64_t offset, uint64_t length,
                                absl::string_view key) {
  return CreateImpl(file, offset, length, key.empty() ? nullptr : key.data(),
                    MemoryMappedFile::Access::kWrite);
}

}  // namespace litert::support
