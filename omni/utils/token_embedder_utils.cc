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

#include "omni/utils/token_embedder_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "omni/base/litert_runner.h"
#include "omni/utils/tensor_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni {

int ResolveSpecialTokenId(support::Tokenizer& tokenizer,
                          absl::string_view token_str, int fallback_id) {
  absl::StatusOr<int> tok_id = tokenizer.TokenToId(token_str);
  return tok_id.ok() ? *tok_id : fallback_id;
}

absl::StatusOr<std::vector<int>> TokenizeControlText(
    support::Tokenizer& tokenizer, absl::string_view text,
    absl::Span<const SpecialTokenEntry> special_tokens) {
  std::vector<int> all_tokens;
  size_t pos = 0;
  while (pos < text.size()) {
    size_t next_special_pos = absl::string_view::npos;
    const SpecialTokenEntry* matched = nullptr;
    for (const SpecialTokenEntry& entry : special_tokens) {
      if (entry.literal.empty()) {
        continue;
      }
      const size_t found = text.find(entry.literal, pos);
      if (found != absl::string_view::npos &&
          (next_special_pos == absl::string_view::npos ||
           found < next_special_pos)) {
        next_special_pos = found;
        matched = &entry;
      }
    }
    if (matched == nullptr) {
      ABSL_ASSIGN_OR_RETURN(support::TokenIds part_ids,
                            tokenizer.TextToTokenIds(text.substr(pos)));
      all_tokens.insert(all_tokens.end(), part_ids.begin(), part_ids.end());
      break;
    }
    if (next_special_pos > pos) {
      ABSL_ASSIGN_OR_RETURN(
          support::TokenIds part_ids,
          tokenizer.TextToTokenIds(text.substr(pos, next_special_pos - pos)));
      all_tokens.insert(all_tokens.end(), part_ids.begin(), part_ids.end());
    }
    const int resolved_id = ResolveSpecialTokenId(tokenizer, matched->literal,
                                                  matched->fallback_id);
    if (resolved_id < 0) {
      return absl::NotFoundError(absl::StrCat(
          "TokenizeControlText: unable to resolve special token '",
          matched->literal, "' (fallback_id=", matched->fallback_id, ")."));
    }
    all_tokens.push_back(resolved_id);
    pos = next_special_pos + matched->literal.size();
  }
  return all_tokens;
}

absl::StatusOr<std::vector<int>> TokenizeUntrustedText(
    support::Tokenizer& tokenizer, absl::string_view text,
    absl::Span<const absl::string_view> control_prefixes) {
  std::vector<int> token_ids;
  size_t pos = 0;
  while (pos < text.size()) {
    size_t next_delim = absl::string_view::npos;
    for (absl::string_view prefix : control_prefixes) {
      if (prefix.empty()) {
        continue;
      }
      next_delim = std::min(next_delim, text.find(prefix, pos));
    }
    if (next_delim == absl::string_view::npos) {
      ABSL_ASSIGN_OR_RETURN(support::TokenIds part_ids,
                            tokenizer.TextToTokenIds(text.substr(pos)));
      token_ids.insert(token_ids.end(), part_ids.begin(), part_ids.end());
      break;
    }
    ABSL_ASSIGN_OR_RETURN(
        support::TokenIds part_ids,
        tokenizer.TextToTokenIds(text.substr(pos, next_delim - pos + 1)));
    token_ids.insert(token_ids.end(), part_ids.begin(), part_ids.end());
    pos = next_delim + 1;
  }
  return token_ids;
}

absl::Status ValidateTokenIdsInVocab(absl::Span<const int> token_ids,
                                     int vocab_size,
                                     absl::string_view caller_label) {
  if (vocab_size <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat(caller_label, ": vocab_size must be positive."));
  }
  for (size_t i = 0; i < token_ids.size(); ++i) {
    if (token_ids[i] < 0 || token_ids[i] >= vocab_size) {
      return absl::InvalidArgumentError(absl::StrCat(
          caller_label, ": token_id at index ", i, " (", token_ids[i],
          ") is out of valid vocabulary range [0, ", vocab_size, ")."));
    }
  }
  return absl::OkStatus();
}

LiteRtTokenEmbedder::LiteRtTokenEmbedder(
    std::shared_ptr<LiteRtRunner> absl_nonnull runner,
    std::vector<TensorBuffer> input_buffers,
    std::vector<TensorBuffer> output_buffers, int hidden_size, int vocab_size,
    int max_batch, absl::string_view sig, bool thread_safe)
    : hidden_size_(hidden_size),
      vocab_size_(vocab_size),
      max_batch_(max_batch),
      signature_name_(sig),
      mutex_(thread_safe ? std::make_unique<absl::Mutex>() : nullptr),
      runner_(std::move(runner)),
      input_buffers_(std::move(input_buffers)),
      output_buffers_(std::move(output_buffers)) {}

absl::StatusOr<std::shared_ptr<LiteRtTokenEmbedder>>
LiteRtTokenEmbedder::Create(std::shared_ptr<LiteRtRunner> absl_nullable runner,
                            const Options& options) {
  if (runner == nullptr) {
    return absl::InvalidArgumentError(
        "LiteRtTokenEmbedder: runner must not be null.");
  }
  if (options.hidden_size <= 0 || options.vocab_size <= 0) {
    return absl::InvalidArgumentError(
        "LiteRtTokenEmbedder: hidden_size and vocab_size must be positive.");
  }
  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> input_buffers,
                        runner->CreateInputBuffers(options.signature_name));
  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> output_buffers,
                        runner->CreateOutputBuffers(options.signature_name));
  if (input_buffers.empty() || output_buffers.empty()) {
    return absl::InvalidArgumentError(
        "LiteRtTokenEmbedder: runner must provide non-empty I/O buffers.");
  }
  LITERT_ASSIGN_OR_RETURN(RankedTensorType in_type,
                          input_buffers[0].TensorType());
  if (in_type.ElementType() != ElementType::Int32) {
    return absl::InvalidArgumentError(
        "LiteRtTokenEmbedder: input buffer must have Int32 element type.");
  }
  LITERT_ASSIGN_OR_RETURN(size_t input_elements,
                          in_type.Layout().NumElements());
  if (input_elements == 0) {
    return absl::InvalidArgumentError(
        "LiteRtTokenEmbedder: input buffer must have at least 1 element.");
  }
  const size_t max_int = static_cast<size_t>(std::numeric_limits<int>::max());
  const size_t max_float_elems = static_cast<size_t>(kMaxFloatBufferElements);
  if (input_elements > max_int ||
      input_elements >
          max_float_elems / static_cast<size_t>(options.hidden_size)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "LiteRtTokenEmbedder: input buffer element count (", input_elements,
        ") with hidden_size (", options.hidden_size,
        ") exceeds supported tensor bounds."));
  }
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      output_buffers[0], ElementType::Float32,
      input_elements * static_cast<size_t>(options.hidden_size),
      "LiteRtTokenEmbedder output"));
  return std::shared_ptr<LiteRtTokenEmbedder>(new LiteRtTokenEmbedder(
      std::move(runner), std::move(input_buffers), std::move(output_buffers),
      options.hidden_size, options.vocab_size, static_cast<int>(input_elements),
      options.signature_name, options.thread_safe));
}

absl::StatusOr<std::vector<float>> LiteRtTokenEmbedder::EmbedTokens(
    absl::Span<const int> token_ids) {
  ABSL_RETURN_IF_ERROR(
      ValidateTokenIdsInVocab(token_ids, vocab_size_, "LiteRtTokenEmbedder"));
  if (token_ids.empty()) {
    return std::vector<float>{};
  }
  const size_t hidden = static_cast<size_t>(hidden_size_);
  if (token_ids.size() > std::vector<float>{}.max_size() / hidden) {
    return absl::InvalidArgumentError(
        "LiteRtTokenEmbedder: output embedding allocation exceeds vector "
        "max_size.");
  }
  if (mutex_ != nullptr) {
    absl::MutexLock lock(*mutex_);
    return EmbedTokensUnlocked(token_ids);
  }
  return EmbedTokensUnlocked(token_ids);
}

absl::StatusOr<std::vector<float>> LiteRtTokenEmbedder::EmbedTokensUnlocked(
    absl::Span<const int> token_ids) {
  const size_t hidden = static_cast<size_t>(hidden_size_);
  std::vector<float> embeddings(token_ids.size() * hidden);
  std::vector<int32_t> batch_ids(static_cast<size_t>(max_batch_), 0);
  std::vector<float> batch_out(static_cast<size_t>(max_batch_) * hidden);

  size_t offset = 0;
  while (offset < token_ids.size()) {
    const size_t count =
        std::min(static_cast<size_t>(max_batch_), token_ids.size() - offset);
    absl::c_fill(batch_ids, 0);
    for (size_t i = 0; i < count; ++i) {
      batch_ids[i] = static_cast<int32_t>(token_ids[offset + i]);
    }
    LITERT_RETURN_IF_ERROR(
        input_buffers_[0].Write<int32_t>(absl::MakeConstSpan(batch_ids)));
    ABSL_RETURN_IF_ERROR(
        runner_->Run(signature_name_, input_buffers_, output_buffers_));
    LITERT_RETURN_IF_ERROR(
        output_buffers_[0].Read<float>(absl::MakeSpan(batch_out)));
    const size_t copy_elems = count * hidden;
    absl::c_copy(
        absl::MakeConstSpan(batch_out).first(copy_elems),
        embeddings.begin() + static_cast<std::ptrdiff_t>(offset * hidden));
    offset += count;
  }
  return embeddings;
}

absl::StatusOr<std::vector<float>> LiteRtTokenEmbedder::EmbedControlSnippet(
    support::Tokenizer& tokenizer, absl::string_view control_text,
    absl::Span<const SpecialTokenEntry> special_tokens) {
  ABSL_ASSIGN_OR_RETURN(
      const std::vector<int> token_ids,
      TokenizeControlText(tokenizer, control_text, special_tokens));
  return EmbedTokens(token_ids);
}

}  // namespace litert::omni
