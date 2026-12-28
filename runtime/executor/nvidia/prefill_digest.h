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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PREFILL_DIGEST_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PREFILL_DIGEST_H_

#include <array>
#include <cstddef>
#include <optional>
#include <string>

#include "absl/crc/crc32c.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::lm::nvidia {

// The inputs of a prefill call that the host computes, and that a digest
// covers.
enum class PrefillDigestInput {
  kEmbeddings,
  kPerLayerEmbeddings,
  kMask,
  kPositions,
};

// The digest of one prefill turn: for each of the inputs above, one CRC32C
// over all the bytes that the model was given for it, call after call. Two
// turns with the same line gave the model the same bytes in the same calls,
// which is how a run that computes these inputs another way is shown to
// compute the same ones.
class PrefillDigest {
 public:
  // The digest of a turn of `num_tokens` tokens, before its first call.
  explicit PrefillDigest(size_t num_tokens) : tokens_(num_tokens) {}

  // Counts one model call of the turn.
  void AddCall() { ++calls_; }

  // Extends the checksum of `input` with `bytes`: the whole buffer that a
  // call binds to it, the rows that the call does not use included.
  void Extend(PrefillDigestInput input, absl::string_view bytes);

  // The line of the turn. An input that no call had is "-":
  //   NVIDIA prefill digest: tokens=40 calls=5 embeddings=1a2b3c4d
  //   per_layer_embeddings=5e6f7081 mask=92a3b4c5 positions=d6e7f809
  // (one line, with one space where the comment breaks it).
  std::string Format() const;

 private:
  size_t tokens_;
  int calls_ = 0;
  // By PrefillDigestInput.
  std::array<std::optional<absl::crc32c_t>, 4> checksums_;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_PREFILL_DIGEST_H_
