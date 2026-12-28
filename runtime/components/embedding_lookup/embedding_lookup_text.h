// Copyright 2025 The ODML Authors.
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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_EMBEDDING_LOOKUP_TEXT_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_EMBEDDING_LOOKUP_TEXT_H_

#include <sys/types.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/internal/scoped_file.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup.h"

namespace litert::lm {

// Class used for looking up text embeddings on the CPU.
//
// Ideally text embedding lookups should be a part of the main model but there
// are cases where the embedding lookup needs to be done separately for now. For
// example, large embedding tables may use too much memory on the accelerator
// and so they need to be placed on the CPU. Currently there is no mechanism
// to tell a delegate to move embedding lookups to the CPU.
class EmbeddingLookupText : public EmbeddingLookup {
 public:
  ~EmbeddingLookupText() override;

  // Creates a EmbeddingLookupText instance. The reference of |model| is kept
  // in the returned instance, so the caller must ensure that |model| outlives
  // the returned instance.  If the model has more than one signature, and
  // signature_key is not provided, the first signature will be used by default.
  //
  // |model_buffer| is the serialized model (the flatbuffer) that |model| was
  // created from, when the caller has it. It is read during Create() only,
  // for what the model's graph does not tell: which of the model's constants
  // are external buffers, where a model with external weights keeps its
  // embedding table (the table's external buffer group, offset and length),
  // and which kind of options an op carries. It is needed whenever
  // |external_weight_sections| or |weight_in_memory_map| are passed, with the
  // table in them or not: without it such a model is served by the compiled
  // model, not by the native fast path. A model that is given no weight
  // sources and has its table in the flatbuffer does not need it.
  static absl::StatusOr<std::unique_ptr<EmbeddingLookupText>> Create(
      litert::Environment& env, const litert::Model* absl_nonnull model,
      std::optional<std::string> signature_key = std::nullopt,
      std::optional<ScopedFile> external_weight_file = std::nullopt,
      litert::Options::ScopedWeightSectionMap external_weight_sections = {},
      const absl::flat_hash_map<std::string, absl::Span<const std::byte>>*
          weight_in_memory_map = nullptr,
      absl::string_view model_buffer = {});

  static absl::StatusOr<std::unique_ptr<EmbeddingLookupText>> Create(
      litert::Environment& env, litert::CompiledModel compiled_model,
      std::optional<std::string> signature_key = std::nullopt);

  // For a given token, looks up the embedding and stores it in the
  // provided vector. The caller is responsible for ensuring that the vector is
  // the correct size for the embedding.
  //
  // This is used for the case where the llm_litert_executor needs to look up
  // embeddings for the current step and then use the result for the next step.
  // At that point, it does not have a LiteRtTensor to store the result in.
  absl::Status LookupDecode(int token,
                            std::vector<float>& decode_output_vector) override;
  // Windowed overload: `tokens` is `[preceding..., current_token]` (non-empty,
  // left-padded with `-1` when shorter than `GetTokenWindowSize()`).
  absl::Status LookupDecode(absl::Span<const int> tokens,
                            std::vector<float>& decode_output_vector);

  // For a given token, looks up the embedding and stores it in the
  // output tensor.
  absl::Status LookupDecode(int token,
                            litert::TensorBuffer* decode_output) override;

  // For a given token, looks up the embedding and stores it in the
  // provided vector. The caller is responsible for ensuring that the vector is
  // the correct size for the embedding model output.
  //
  // This is used for the case where the llm_litert_executor needs to look up
  // embeddings for the current step and then use the result for the next step.
  // At that point, it does not have a LiteRtTensor to store the result in.
  absl::Status LookupPrefill(
      int token, std::vector<float>& prefill_output_vector) override;
  // Windowed overload: `tokens` is `[preceding..., current_token]` (non-empty,
  // left-padded with `-1` when shorter than `GetTokenWindowSize()`).
  absl::Status LookupPrefill(absl::Span<const int> tokens,
                             std::vector<float>& prefill_output_vector);

  // For a given list of tokens, looks up the embeddings, concatenates them and
  // returns the result through the output tensor.
  //
  // Support is only partially implemented right now. This function only
  // supports the case where the output tensor's 0th dimension is of size
  // 1, its 1st dimension is greater than or equal to tokens.size(), and its
  // subsequent dimensions match the dimensions of the embedding model output.
  // In other words, if the embedding model outputs [B=1, T=1, N, H], then the
  // output tensor must be [1, >=tokens.size(), N, H].
  //
  // bytes_offset is used to indicate what byte to start writing to in the
  // output_tensor. This is used in cases where the output_tensor has already
  // had some embeddings written to it. It must address a whole token: a
  // multiple of the bytes per token (GetFloatsPerToken() * sizeof(float)) that
  // leaves room for `tokens` in the output tensor. Anything else is an
  // InvalidArgumentError, returned before anything is written. The tokens the
  // output tensor can hold after `tokens` get the default embedding.
  //
  // `tokens` and `preceding_tokens` must not overlap the bytes of the output
  // tensor that the call writes (the tokens' rows and the default embeddings
  // after them): that, too, is an InvalidArgumentError, returned before
  // anything is written. Token IDs kept elsewhere in the tensor's memory (e.g.
  // in rows before `byte_offset`) are fine.
  absl::Status LookupPrefill(absl::Span<const int> tokens,
                             litert::TensorBuffer* prefill_output,
                             size_t byte_offset) override;
  absl::Status LookupPrefill(absl::Span<const int> tokens,
                             litert::TensorBuffer* prefill_output,
                             size_t byte_offset,
                             absl::Span<const int> preceding_tokens);

  // Returns number of floats per token in the output tensor.
  size_t GetFloatsPerToken();

  // Returns the number of int32 token IDs expected in the model's input
  // window (1 for standard single-token embedders, N > 1 for sliding-window /
  // n-gram embedders expecting `[t - (N - 1), ..., t]`).
  size_t GetTokenWindowSize() const { return token_window_size_; }

  // Returns the default embedding vector to use when a token is not found in
  // the lookup table.
  const std::vector<float>& GetDefaultEmbeddingVector() const {
    return default_embedding_vector_;
  }

  // Returns the signature key to use for the embedding model.
  std::optional<litert::RankedTensorType> GetOutputBufferType() const {
    return output_buffer_type_;
  }

  // Returns true if the direct CPU fast path is active (for testing).
  bool HasNativeFastPathForTesting() const { return fast_path_ != nullptr; }

  // Returns how many token windows were sent through the compiled model, i.e.
  // were not served by the direct CPU fast path (for testing).
  size_t CompiledModelLookupCountForTesting() const {
    absl::MutexLock lock(compiled_model_mu_);
    return compiled_model_lookup_count_;
  }

 protected:
  EmbeddingLookupText(
      litert::Environment& env, const litert::Model* model,
      std::optional<std::string> signature_key,
      std::optional<ScopedFile> external_weight_file,
      litert::Options::ScopedWeightSectionMap external_weight_sections,
      const absl::flat_hash_map<std::string, absl::Span<const std::byte>>*
          weight_in_memory_map = nullptr,
      absl::string_view model_buffer = {});

  // Creates a EmbeddingLookupText instance with an already compiled LiteRT
  // model. Used in the streaming model loading path.
  EmbeddingLookupText(litert::Environment& env,
                      litert::CompiledModel compiled_model,
                      std::optional<std::string> signature_key);

  // Loads the provided model. This must be called before Lookup.
  absl::Status Initialize();

  // Internal implementation of Lookup for both the single and multiple token
  // cases. For windowed embedders (`token_window_size_ > 1`),
  // `preceding_tokens` supplies the tokens immediately before `token`
  // (left-padded with -1 if shorter than `token_window_size_ - 1`).
  absl::Status LookupInternal(int token, absl::Span<uint8_t> buffer,
                              absl::Span<const int> preceding_tokens = {});

  // Executes the compiled model for a fully populated token window of length
  // `token_window_size_` and copies the output into `buffer`.
  absl::Status LookupWindow(absl::Span<const int32_t> window,
                            absl::Span<uint8_t> buffer);
  // The compiled model path of `LookupWindow()`. Calls from several threads
  // are serialized (`compiled_model_mu_`).
  absl::Status LookupWindowWithCompiledModel(absl::Span<const int32_t> window,
                                             absl::Span<uint8_t> buffer)
      ABSL_LOCKS_EXCLUDED(compiled_model_mu_);

  // Attempts to build and bit-for-bit self-verify a direct CPU fast path
  // (bypassing per-token TFLite interpreter dispatch for supported single-table
  // and windowed n-gram hash embedders). Silently leaves `fast_path_` null on
  // any unsupported graph or verification mismatch.
  void MaybeInitializeFastPath();

  struct NativeFastPath;
  std::unique_ptr<NativeFastPath> fast_path_;

  // Serializes the compiled model path. A lookup there writes the model's one
  // input buffer, runs the model and reads its output buffer: one step for
  // the lookups of every thread, together with the count below. The model and
  // the buffer vectors themselves are set by `Initialize()` and never changed
  // afterwards. Lookups that the direct CPU fast path serves do not take it.
  mutable absl::Mutex compiled_model_mu_;

  // Number of `LookupWindowWithCompiledModel()` calls.
  size_t compiled_model_lookup_count_ ABSL_GUARDED_BY(compiled_model_mu_) = 0;

  // The environment for the embedding lookup.
  litert::Environment& env_;
  // The model for the embedding lookup. The actual model instance is owned by
  // the model resources. Can be null if created with pre-compiled model.
  const litert::Model* model_;
  // The compiled model for the embedding model.
  std::optional<litert::CompiledModel> compiled_model_;

  // The input buffer for the embedding model.
  std::vector<litert::TensorBuffer> input_buffers_;

  // The output buffers for the embedding model.
  std::vector<litert::TensorBuffer> output_buffers_;
  // The output buffer type for the embedding model.
  std::optional<litert::RankedTensorType> output_buffer_type_;

  // The size of the output tensor needed for a single token.
  size_t floats_per_token_output_;

  // Number of int32 token IDs expected in the single-step input tensor (1 for
  // standard embedders, N > 1 for sliding-window / n-gram embedders).
  size_t token_window_size_ = 1;

  // The default embedding vector to use when a token is not found in the
  // lookup table. This is set to the value of token id 0.
  std::vector<float> default_embedding_vector_;

  // The signature key to use for the embedding model. If not provided, the
  // first signature key will be used.
  std::optional<std::string> signature_key_;

  // Optional external weights section for embedding lookup models whose
  // constants have been moved into the LiteRT-LM container.
  std::optional<ScopedFile> external_weight_file_;
  litert::Options::ScopedWeightSectionMap external_weight_sections_;
  const absl::flat_hash_map<std::string, absl::Span<const std::byte>>*
      weight_in_memory_map_ = nullptr;
  // The serialized model that `model_` was created from, if the caller passed
  // it. Only valid, and only read, while `Initialize()` runs.
  absl::string_view model_buffer_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_EMBEDDING_LOOKUP_TEXT_H_
