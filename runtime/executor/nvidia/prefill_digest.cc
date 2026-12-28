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

#include "runtime/executor/nvidia/prefill_digest.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "absl/crc/crc32c.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::lm::nvidia {
namespace {

std::string FormatChecksum(const std::optional<absl::crc32c_t>& checksum) {
  if (!checksum.has_value()) {
    return "-";
  }
  return absl::StrFormat("%08x", static_cast<uint32_t>(*checksum));
}

}  // namespace

void PrefillDigest::Extend(PrefillDigestInput input, absl::string_view bytes) {
  std::optional<absl::crc32c_t>& checksum =
      checksums_[static_cast<size_t>(input)];
  checksum = absl::ExtendCrc32c(checksum.value_or(absl::crc32c_t{0}), bytes);
}

std::string PrefillDigest::Format() const {
  const auto checksum = [this](PrefillDigestInput input) {
    return FormatChecksum(checksums_[static_cast<size_t>(input)]);
  };
  return absl::StrFormat(
      "NVIDIA prefill digest: tokens=%d calls=%d embeddings=%s "
      "per_layer_embeddings=%s mask=%s positions=%s",
      tokens_, calls_, checksum(PrefillDigestInput::kEmbeddings),
      checksum(PrefillDigestInput::kPerLayerEmbeddings),
      checksum(PrefillDigestInput::kMask),
      checksum(PrefillDigestInput::kPositions));
}

}  // namespace litert::lm::nvidia
