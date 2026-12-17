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

#include "runtime/executor/state_record.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "litert/cc/litert_element_type.h"  // from @litert

namespace litert::lm {

std::optional<size_t> StateElementByteWidth(
    ::litert::ElementType element_type) {
  switch (element_type) {
    case ::litert::ElementType::Bool:
    case ::litert::ElementType::Int8:
    case ::litert::ElementType::UInt8:
      return 1;
    case ::litert::ElementType::Int16:
    case ::litert::ElementType::UInt16:
    case ::litert::ElementType::Float16:
      return 2;
    case ::litert::ElementType::Int32:
    case ::litert::ElementType::UInt32:
    case ::litert::ElementType::Float32:
      return 4;
    case ::litert::ElementType::Int64:
    case ::litert::ElementType::UInt64:
    case ::litert::ElementType::Float64:
      return 8;
    default:
      return std::nullopt;
  }
}

absl::StatusOr<uint64_t> StateRecordByteSize(
    const StateRecordDescriptor& descriptor) {
  const std::optional<size_t> element_byte_width =
      StateElementByteWidth(descriptor.element_type);
  if (!element_byte_width.has_value()) {
    return absl::InvalidArgumentError(
        absl::StrCat("State record '", descriptor.name,
                     "' has an element type that records cannot hold: ",
                     static_cast<int>(descriptor.element_type)));
  }
  bool has_zero_dimension = false;
  for (const int64_t dimension : descriptor.dimensions) {
    if (dimension < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("State record '", descriptor.name,
                       "' has a negative dimension: ", dimension));
    }
    has_zero_dimension |= (dimension == 0);
  }
  // An empty tensor has no bytes, whatever its other dimensions are.
  if (has_zero_dimension) {
    return 0;
  }
  uint64_t byte_size = *element_byte_width;
  for (const int64_t dimension : descriptor.dimensions) {
    const uint64_t unsigned_dimension = static_cast<uint64_t>(dimension);
    if (byte_size > std::numeric_limits<uint64_t>::max() / unsigned_dimension) {
      return absl::InvalidArgumentError(
          absl::StrCat("The size of state record '", descriptor.name,
                       "' does not fit in 64 bits."));
    }
    byte_size *= unsigned_dimension;
  }
  return byte_size;
}

}  // namespace litert::lm
