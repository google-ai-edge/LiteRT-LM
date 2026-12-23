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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATE_DIGEST_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATE_DIGEST_H_

#include <cstddef>
#include <cstdint>
#include <string>

#include "absl/strings/str_cat.h"  // from @com_google_absl

namespace litert::lm::nvidia {

// Deterministic, process-independent FNV-1a 64-bit hash: the digests that
// `LITERT_NVIDIA_MTP_STATE_DIGEST=1` logs, so that two runs can be compared
// bit for bit from their logs.
class Fnv1a64 {
 public:
  static constexpr uint64_t kOffsetBasis = 0xcbf29ce484222325ULL;
  static constexpr uint64_t kPrime = 0x100000001b3ULL;

  void UpdateBytes(const void* data, size_t size) {
    if (size == 0 || data == nullptr) return;
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
      hash_ ^= static_cast<uint64_t>(bytes[i]);
      hash_ *= kPrime;
    }
  }

  // The four bytes of `value`, least significant first.
  void UpdateInt32(int32_t value) {
    uint8_t bytes[4];
    const uint32_t u = static_cast<uint32_t>(value);
    bytes[0] = static_cast<uint8_t>(u & 0xffu);
    bytes[1] = static_cast<uint8_t>((u >> 8) & 0xffu);
    bytes[2] = static_cast<uint8_t>((u >> 16) & 0xffu);
    bytes[3] = static_cast<uint8_t>((u >> 24) & 0xffu);
    UpdateBytes(bytes, sizeof(bytes));
  }

  uint64_t value() const { return hash_; }

 private:
  uint64_t hash_ = kOffsetBasis;
};

// Formats a 64-bit digest as 16 lowercase zero-padded hex digits.
inline std::string FormatHex64(uint64_t value) {
  return absl::StrCat(absl::Hex(value, absl::kZeroPad16));
}

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATE_DIGEST_H_
