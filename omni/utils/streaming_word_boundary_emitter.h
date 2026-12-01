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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_STREAMING_WORD_BOUNDARY_EMITTER_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_STREAMING_WORD_BOUNDARY_EMITTER_H_

#include <string>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::omni {

// Accumulates streamed UTF-8 text fragments and emits complete words bounded
// by ASCII whitespace or CJK sentence-ending punctuation (`。`, `！`, `？`,
// `｡`), retaining any incomplete trailing token until the next boundary or
// `flush_remainder = true`.
class StreamingWordBoundaryEmitter {
 public:
  // Appends a decoded text fragment to the internal buffer.
  void Append(absl::string_view text);

  // Extracts all ready words from the buffer. When `flush_remainder` is true,
  // emits any trimmed trailing text remaining in the buffer as a final word.
  std::vector<std::string> PopReadyWords(bool flush_remainder = false);

  // Returns true if no buffered text remains.
  bool empty() const { return buffer_.empty(); }

  // Clears all buffered state.
  void Reset() { buffer_.clear(); }

 private:
  std::string buffer_;
};

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_STREAMING_WORD_BOUNDARY_EMITTER_H_
