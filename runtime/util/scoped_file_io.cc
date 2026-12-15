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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(_WIN32)
#include <Windows.h>
#else
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#endif

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/util/scoped_file.h"

namespace litert::lm {
namespace {

// The most bytes passed to one write call. Both `pwrite` and `WriteFile` take
// a count narrower than `size_t` or cap what they transfer, so large buffers
// are written in pieces.
constexpr size_t kMaxWriteChunkBytes = size_t{1} << 30;

}  // namespace

#if defined(_WIN32)

namespace {

// Writes all of `data` to `file` at byte `offset`. Moves the file pointer.
absl::Status WriteAllAt(HANDLE file, uint64_t offset, absl::string_view data) {
  while (!data.empty()) {
    // An OVERLAPPED with an offset makes a synchronous handle write at that
    // offset instead of at the file pointer. The write still moves the file
    // pointer to its end.
    OVERLAPPED overlapped = {};
    overlapped.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFu);
    overlapped.OffsetHigh = static_cast<DWORD>(offset >> 32);
    const DWORD chunk_size =
        static_cast<DWORD>(std::min(data.size(), kMaxWriteChunkBytes));
    DWORD bytes_written = 0;
    if (!::WriteFile(file, data.data(), chunk_size, &bytes_written,
                     &overlapped)) {
      return absl::UnknownError(absl::StrCat("Failed to write ", chunk_size,
                                             " bytes at offset ", offset,
                                             ": error ", ::GetLastError()));
    }
    if (bytes_written == 0) {
      return absl::DataLossError(absl::StrCat(
          "Wrote no bytes at offset ", offset, "; the disk may be full."));
    }
    data.remove_prefix(bytes_written);
    offset += bytes_written;
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status WriteFileAt(const ScopedFile& file, uint64_t offset,
                         absl::string_view data) {
  if (!file.IsValid()) {
    return absl::InvalidArgumentError("Cannot write to a file that is closed.");
  }
  // File offsets are signed, so the last byte written must stay within the
  // range of `LONGLONG`.
  constexpr uint64_t kMaxOffset =
      static_cast<uint64_t>(std::numeric_limits<LONGLONG>::max());
  if (offset > kMaxOffset || data.size() > kMaxOffset - offset) {
    return absl::InvalidArgumentError(
        absl::StrCat("Writing ", data.size(), " bytes at offset ", offset,
                     " overflows the file offset."));
  }
  // The write moves the file pointer, so it is put back afterwards.
  LARGE_INTEGER original_position = {};
  if (!::SetFilePointerEx(file.file(), LARGE_INTEGER{}, &original_position,
                          FILE_CURRENT)) {
    return absl::UnknownError(absl::StrCat(
        "Failed to read the position of the file: error ", ::GetLastError()));
  }
  const absl::Status write_status = WriteAllAt(file.file(), offset, data);
  if (!::SetFilePointerEx(file.file(), original_position, nullptr,
                          FILE_BEGIN) &&
      write_status.ok()) {
    return absl::UnknownError(
        absl::StrCat("Failed to restore the position of the file: error ",
                     ::GetLastError()));
  }
  return write_status;
}

absl::Status ResizeFile(const ScopedFile& file, uint64_t size) {
  if (!file.IsValid()) {
    return absl::InvalidArgumentError("Cannot resize a file that is closed.");
  }
  if (size > static_cast<uint64_t>(std::numeric_limits<LONGLONG>::max())) {
    return absl::InvalidArgumentError(
        absl::StrCat("File size ", size, " is too large."));
  }
  // Unlike SetEndOfFile, this does not depend on the file pointer.
  FILE_END_OF_FILE_INFO end_of_file_info = {};
  end_of_file_info.EndOfFile.QuadPart = static_cast<LONGLONG>(size);
  if (!::SetFileInformationByHandle(file.file(), FileEndOfFileInfo,
                                    &end_of_file_info,
                                    sizeof(end_of_file_info))) {
    return absl::UnknownError(absl::StrCat("Failed to resize the file to ",
                                           size, " bytes: error ",
                                           ::GetLastError()));
  }
  return absl::OkStatus();
}

#else  // !defined(_WIN32)

absl::Status WriteFileAt(const ScopedFile& file, uint64_t offset,
                         absl::string_view data) {
  if (!file.IsValid()) {
    return absl::InvalidArgumentError("Cannot write to a file that is closed.");
  }
  // `off_t` is signed, so the last byte written must stay within its range.
  constexpr uint64_t kMaxOffset =
      static_cast<uint64_t>(std::numeric_limits<off_t>::max());
  if (offset > kMaxOffset || data.size() > kMaxOffset - offset) {
    return absl::InvalidArgumentError(
        absl::StrCat("Writing ", data.size(), " bytes at offset ", offset,
                     " overflows the file offset."));
  }
  while (!data.empty()) {
    const size_t chunk_size = std::min(data.size(), kMaxWriteChunkBytes);
    const ssize_t bytes_written = ::pwrite(file.file(), data.data(), chunk_size,
                                           static_cast<off_t>(offset));
    if (bytes_written < 0) {
      if (errno == EINTR) {
        continue;
      }
      return absl::ErrnoToStatus(errno,
                                 absl::StrCat("Failed to write ", chunk_size,
                                              " bytes at offset ", offset));
    }
    if (bytes_written == 0) {
      return absl::DataLossError(absl::StrCat(
          "Wrote no bytes at offset ", offset, "; the disk may be full."));
    }
    data.remove_prefix(static_cast<size_t>(bytes_written));
    offset += static_cast<uint64_t>(bytes_written);
  }
  return absl::OkStatus();
}

absl::Status ResizeFile(const ScopedFile& file, uint64_t size) {
  if (!file.IsValid()) {
    return absl::InvalidArgumentError("Cannot resize a file that is closed.");
  }
  if (size > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
    return absl::InvalidArgumentError(
        absl::StrCat("File size ", size, " is too large."));
  }
  int result;
  do {
    result = ::ftruncate(file.file(), static_cast<off_t>(size));
  } while (result != 0 && errno == EINTR);
  if (result != 0) {
    return absl::ErrnoToStatus(
        errno, absl::StrCat("Failed to resize the file to ", size, " bytes"));
  }
  return absl::OkStatus();
}

#endif  // defined(_WIN32)

}  // namespace litert::lm
