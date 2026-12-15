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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_SCOPED_FILE_IO_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_SCOPED_FILE_IO_H_

#include <cstdint>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/util/scoped_file.h"

namespace litert::lm {

// Writes to an open file at explicit offsets. These functions do not use the
// file's current position, and it is where it was when they return.
//
// On POSIX the position is never touched, so other threads may read or write
// the same file descriptor meanwhile. On Windows a write moves the position
// and puts it back, so other threads must not use the position of the same
// handle while `WriteFileAt()` runs.

// Writes all of `data` to `file` at byte `offset`, growing the file if the
// write ends past its current size. `file` must be open for writing and
// seekable.
absl::Status WriteFileAt(const ScopedFile& file, uint64_t offset,
                         absl::string_view data);

// Sets the size of `file` to `size` bytes: bytes past `size` are dropped, and
// a file that grows reads as zeros in the new range. `file` must be open for
// writing.
absl::Status ResizeFile(const ScopedFile& file, uint64_t size);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_SCOPED_FILE_IO_H_
