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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_TOKEN_EMBEDDER_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_TOKEN_EMBEDDER_UTILS_H_

#include <memory>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "omni/base/litert_runner.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni {

// Literal control token string paired with its fallback vocabulary ID.
struct SpecialTokenEntry {
  absl::string_view literal;
  int fallback_id = -1;
};

// Looks up `token_str` in `tokenizer`, returning `fallback_id` if absent.
int ResolveSpecialTokenId(support::Tokenizer& tokenizer,
                          absl::string_view token_str, int fallback_id);

// Tokenizes trusted control text containing special token literals, mapping
// matched `special_tokens` explicitly via `ResolveSpecialTokenId`. Returns an
// error if a matched special token resolves to a negative ID.
absl::StatusOr<std::vector<int>> TokenizeControlText(
    support::Tokenizer& tokenizer, absl::string_view text,
    absl::Span<const SpecialTokenEntry> special_tokens);

// Tokenizes untrusted user text while splitting at `control_prefixes` so user
// text cannot coalesce into special control tokens.
absl::StatusOr<std::vector<int>> TokenizeUntrustedText(
    support::Tokenizer& tokenizer, absl::string_view text,
    absl::Span<const absl::string_view> control_prefixes);

// Validates that every token ID in `token_ids` is in `[0, vocab_size)`.
absl::Status ValidateTokenIdsInVocab(
    absl::Span<const int> token_ids, int vocab_size,
    absl::string_view caller_label = "ValidateTokenIdsInVocab");

// Batched Int32->Float32 token embedder wrapping a `LiteRtRunner` with overflow
// checking and optional mutex serialization.
class LiteRtTokenEmbedder {
 public:
  struct Options {
    int hidden_size = 0;
    int vocab_size = 0;
    absl::string_view signature_name;
    bool thread_safe = true;
  };

  static absl::StatusOr<std::shared_ptr<LiteRtTokenEmbedder>> Create(
      std::shared_ptr<LiteRtRunner> absl_nullable runner,
      const Options& options);

  // Validates `token_ids` against `[0, vocab_size)` and embeds them in chunks
  // of `max_batch()`.
  absl::StatusOr<std::vector<float>> EmbedTokens(
      absl::Span<const int> token_ids);

  // Tokenizes `control_text` via `TokenizeControlText` and embeds the tokens.
  absl::StatusOr<std::vector<float>> EmbedControlSnippet(
      support::Tokenizer& tokenizer, absl::string_view control_text,
      absl::Span<const SpecialTokenEntry> special_tokens);

  int hidden_size() const { return hidden_size_; }
  int vocab_size() const { return vocab_size_; }
  int max_batch() const { return max_batch_; }

 private:
  LiteRtTokenEmbedder(std::shared_ptr<LiteRtRunner> absl_nonnull runner,
                      std::vector<TensorBuffer> input_buffers,
                      std::vector<TensorBuffer> output_buffers, int hidden_size,
                      int vocab_size, int max_batch, absl::string_view sig,
                      bool thread_safe);

  absl::StatusOr<std::vector<float>> EmbedTokensUnlocked(
      absl::Span<const int> token_ids);

  const int hidden_size_;
  const int vocab_size_;
  const int max_batch_;
  const std::string signature_name_;
  std::unique_ptr<absl::Mutex> mutex_;
  std::shared_ptr<LiteRtRunner> absl_nonnull runner_;
  std::vector<TensorBuffer> input_buffers_;
  std::vector<TensorBuffer> output_buffers_;
};

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_TOKEN_EMBEDDER_UTILS_H_
