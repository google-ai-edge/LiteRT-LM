// Copyright 2025 Google LLC.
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

#ifndef THIRD_PARTY_ODML_LITERT_LM_SUPPORT_TOKENIZER_HUGGING_FACE_TOKENIZER_H_
#define THIRD_PARTY_ODML_LITERT_LM_SUPPORT_TOKENIZER_HUGGING_FACE_TOKENIZER_H_

#include <memory>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "support/tokenizer/tokenizer.h"

namespace litert::support {

using TokenizerHandle = void*;

// A Tokenizer implementation using HuggingFace.
class HuggingFaceTokenizer : public Tokenizer {
 public:
  // Creates a HuggingFaceTokenizer from the JSON file
  static absl::StatusOr<std::unique_ptr<HuggingFaceTokenizer>> CreateFromFile(
      absl::string_view json_path);

  // Creates a HuggingFaceTokenizer from a JSON string.
  static absl::StatusOr<std::unique_ptr<HuggingFaceTokenizer>> CreateFromJson(
      const std::string& json);

  ~HuggingFaceTokenizer() override;

  TokenizerType GetTokenizerType() const override {
    return TokenizerType::kHuggingFace;
  }

  // Encodes the given text into a sequence of token ids.
  absl::StatusOr<std::vector<int>> TextToTokenIds(
      absl::string_view text) const override;

  absl::StatusOr<int> TokenToId(absl::string_view token) override;

  // Decodes the given sequence of token ids into a string.
  // Returns absl::DataLossError if any of the tokens are part of an incomplete
  // BPE sequence.
  using Tokenizer::TokenIdsToText;  // For skip_special_tokens=false case.
  absl::StatusOr<std::string> TokenIdsToText(absl::Span<const int> token_ids,
                                             bool skip_special_tokens) override;

  std::vector<std::string> GetTokens() const override;

  int GetVocabSize() const override;

 private:
  // Constructor.
  HuggingFaceTokenizer(TokenizerHandle absl_nonnull handle, int vocab_size)
      : vocab_size_(vocab_size), handle_(handle) {}

  // Vocabulary size, read once at creation (the vocabulary is immutable).
  const int vocab_size_;

  // Guards concurrent Rust FFI calls (`&mut TokenizerWrapper` in
  // `tokenizers_c`, including the shared `decode_str` buffer) when a
  // `Tokenizer` is shared across threads via `Engine`.
  mutable absl::Mutex mutex_;

  // HuggingFace processor.
  TokenizerHandle absl_nonnull handle_ ABSL_GUARDED_BY(mutex_);
};

}  // namespace litert::support

#endif  // THIRD_PARTY_ODML_LITERT_LM_SUPPORT_TOKENIZER_HUGGING_FACE_TOKENIZER_H_
