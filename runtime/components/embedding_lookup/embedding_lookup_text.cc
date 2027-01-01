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

#include "runtime/components/embedding_lookup/embedding_lookup_text.h"

#include <sys/types.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif  // defined(__APPLE__)

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/internal/scoped_file.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/util/status_macros.h"  // NOLINT
#if defined(__EMSCRIPTEN__)
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#endif
#if defined(__ANDROID__)
#include "litert/cc/options/litert_qualcomm_options.h"  // from @litert
#endif
#if defined(__APPLE__) && TARGET_OS_OSX
#include "litert/cc/options/litert_runtime_options.h"  // from @litert
#endif

namespace litert::lm {

using ::litert::TensorBuffer;

namespace {

// Sentinel token ID used to left-pad missing prefix history in a sliding-window
// (n-gram) embedder input.
constexpr int32_t kWindowPadTokenId = -1;

// Populates `prefix` with the trailing tokens of `preceding_tokens`,
// left-padding with `kWindowPadTokenId` when `preceding_tokens` is shorter than
// `prefix`.
void FillPrecedingWindowPrefix(absl::Span<const int> preceding_tokens,
                               absl::Span<int32_t> prefix) {
  std::fill(prefix.begin(), prefix.end(), kWindowPadTokenId);
  const size_t copy_len = std::min(preceding_tokens.size(), prefix.size());
  const size_t src_offset = preceding_tokens.size() - copy_len;
  const size_t dst_offset = prefix.size() - copy_len;
  for (size_t i = 0; i < copy_len; ++i) {
    prefix[dst_offset + i] =
        static_cast<int32_t>(preceding_tokens[src_offset + i]);
  }
}

}  // namespace

absl::Status EmbeddingLookupText::LookupWindow(absl::Span<const int32_t> window,
                                               absl::Span<uint8_t> buffer) {
  if (!compiled_model_.has_value() || input_buffers_.size() != 1 ||
      output_buffers_.empty()) {
    return absl::InvalidArgumentError(
        "The Embedding model must be initialized before being used.");
  }
  if (window.size() != token_window_size_) {
    return absl::InvalidArgumentError(
        absl::StrCat("Token window size mismatch: expected ",
                     token_window_size_, ", got ", window.size()));
  }

  // The input tensor size was verified when the model was loaded.
  LITERT_RETURN_IF_ERROR(input_buffers_[0].Write(window));

  LITERT_RETURN_IF_ERROR(compiled_model_->Run(signature_key_.value(),
                                              input_buffers_, output_buffers_));

  LITERT_ASSIGN_OR_RETURN(auto output_buffer_size, output_buffers_[0].Size());

  if (buffer.size() != output_buffer_size) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The output tensor from the Embedding model must be have the same "
        "number of bytes as the requested tensor. Requested tensor bytes: ",
        buffer.size(), ". Output tensor bytes: ", output_buffer_size));
  }

  // Copy the output buffer to the requested buffer.
  LITERT_RETURN_IF_ERROR(output_buffers_[0].Read(buffer));

  return absl::OkStatus();
}

absl::Status EmbeddingLookupText::LookupInternal(
    int token, absl::Span<uint8_t> buffer,
    absl::Span<const int> preceding_tokens) {
  if (!compiled_model_.has_value() || input_buffers_.size() != 1 ||
      output_buffers_.empty()) {
    return absl::InvalidArgumentError(
        "The Embedding model must be initialized before being used.");
  }

  if (token_window_size_ == 1) {
    if (token < 0) {
      const auto* src =
          reinterpret_cast<const uint8_t*>(default_embedding_vector_.data());
      std::copy_n(src, buffer.size(), buffer.data());
      return absl::OkStatus();
    }
    const int32_t token_id = static_cast<int32_t>(token);
    return LookupWindow(absl::MakeConstSpan(&token_id, 1), buffer);
  }

  // Windowed (n-gram) embedder: pass `[preceding..., token]` directly,
  // including negative/multimodal token IDs so the model can apply its own
  // context-reset semantics.
  std::vector<int32_t> window(token_window_size_, kWindowPadTokenId);
  FillPrecedingWindowPrefix(
      preceding_tokens, absl::MakeSpan(window.data(), token_window_size_ - 1));
  window.back() = static_cast<int32_t>(token);
  return LookupWindow(window, buffer);
}

absl::Status EmbeddingLookupText::LookupDecode(
    int token, std::vector<float>& decode_output_vector) {
  return LookupPrefill(absl::MakeConstSpan(&token, 1), decode_output_vector);
}

absl::Status EmbeddingLookupText::LookupDecode(
    absl::Span<const int> tokens, std::vector<float>& decode_output_vector) {
  // For text embedding, looking up a token during decode is the same as
  // prefill.
  return LookupPrefill(tokens, decode_output_vector);
}

absl::Status EmbeddingLookupText::LookupDecode(int token,
                                               TensorBuffer* decode_output) {
  if (decode_output == nullptr) {
    return absl::InvalidArgumentError("Decode output tensor buffer is null.");
  }

  LITERT_ASSIGN_OR_RETURN(auto decode_output_type, decode_output->TensorType());
  const auto& decode_output_layout = decode_output_type.Layout();
  const auto& output_buffer_layout = output_buffer_type_.value().Layout();

  if (decode_output_layout.Rank() != output_buffer_layout.Rank()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The output tensor from the Embedding model must be have the same "
        "number of dimensions as the requested tensor. Requested tensor dims: ",
        decode_output_layout.Rank(),
        ". Output tensor dims: ", output_buffer_layout.Rank()));
  }

  for (int i = 0; i < decode_output_layout.Rank(); ++i) {
    if (decode_output_layout.Dimensions()[i] !=
        output_buffer_layout.Dimensions()[i]) {
      return absl::InvalidArgumentError(absl::StrCat(
          "The output tensor from the Embedding model must be have the same "
          "dimensions as the requested tensor. Requested tensor dim for ",
          i, ": ", decode_output_layout.Dimensions()[i],
          ". Output tensor dims: ", output_buffer_layout.Dimensions()[i]));
    }
  }

  LITERT_ASSIGN_OR_RETURN(
      auto decode_output_lock_and_addr,
      ::litert::TensorBufferScopedLock::Create(*decode_output,
                                               TensorBuffer::LockMode::kWrite));
  auto decode_output_ptr =
      reinterpret_cast<uint8_t*>(decode_output_lock_and_addr.second);

  LITERT_ASSIGN_OR_RETURN(auto decode_output_size, decode_output->Size());

  return LookupInternal(
      token, absl::Span<uint8_t>(decode_output_ptr, decode_output_size),
      /*preceding_tokens=*/{});
}

absl::Status EmbeddingLookupText::LookupPrefill(
    int token, std::vector<float>& prefill_output_vector) {
  return LookupPrefill(absl::MakeConstSpan(&token, 1), prefill_output_vector);
}

absl::Status EmbeddingLookupText::LookupPrefill(
    absl::Span<const int> tokens, std::vector<float>& prefill_output_vector) {
  if (tokens.empty()) {
    return absl::InvalidArgumentError("Token window must not be empty.");
  }
  if (prefill_output_vector.size() != floats_per_token_output_) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The text embedding lookup output vector must be of size ",
        floats_per_token_output_, " but got ", prefill_output_vector.size()));
  }

  const size_t bytes_per_token = GetFloatsPerToken() * sizeof(float);
  uint8_t* output_ptr =
      reinterpret_cast<uint8_t*>(prefill_output_vector.data());
  return LookupInternal(tokens.back(),
                        absl::MakeSpan(output_ptr, bytes_per_token),
                        tokens.subspan(0, tokens.size() - 1));
}

size_t EmbeddingLookupText::GetFloatsPerToken() {
  return floats_per_token_output_;
}

absl::Status EmbeddingLookupText::LookupPrefill(absl::Span<const int> tokens,
                                                TensorBuffer* prefill_output,
                                                size_t byte_offset) {
  return LookupPrefill(tokens, prefill_output, byte_offset,
                       /*preceding_tokens=*/{});
}

absl::Status EmbeddingLookupText::LookupPrefill(
    absl::Span<const int> tokens, TensorBuffer* prefill_output,
    size_t byte_offset, absl::Span<const int> preceding_tokens) {
  if (prefill_output == nullptr) {
    return absl::InvalidArgumentError("Prefill output tensor buffer is null.");
  }

  LITERT_ASSIGN_OR_RETURN(auto prefill_output_type,
                          prefill_output->TensorType());
  const auto& prefill_output_layout = prefill_output_type.Layout();
  const auto& output_buffer_layout = output_buffer_type_.value().Layout();

  if (prefill_output_layout.Rank() != output_buffer_layout.Rank()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The output tensor from the Embedding model must be have the same "
        "number of dimensions as the requested tensor. Requested tensor dims: ",
        prefill_output_layout.Rank(),
        ". Output tensor dims: ", output_buffer_layout.Rank()));
  }

  if (prefill_output_layout.Rank() < 3) {
    return absl::UnimplementedError(
        "The output tensor provided to the Embedding Lookup function must have "
        " at least 3 dimensions.");
  }

  if (output_buffer_layout.Rank() < 3) {
    return absl::UnimplementedError(
        "The output tensor from the Embedding model must have at least 3 "
        "dimensions.");
  }

  if (prefill_output_layout.Dimensions()[0] != 1) {
    return absl::UnimplementedError(
        "The output tensor to fill from the Embedding model must be have the "
        "0th dimension as 1. Other sizes are not supported yet.");
  }

  if (prefill_output_layout.Dimensions()[1] < tokens.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The output tensor to fill from the Embedding model must have a "
        "1st dimension that is at least the same size as the number of tokens. "
        "Requested tensor 1st dim: ",
        prefill_output_layout.Dimensions()[1], " but the number of tokens is ",
        tokens.size()));
  }

  for (size_t i = 2; i < prefill_output_layout.Rank(); ++i) {
    if (prefill_output_layout.Dimensions()[i] !=
        output_buffer_layout.Dimensions()[i]) {
      return absl::InvalidArgumentError(absl::StrCat(
          "The output tensor from the Embedding model must be have the same "
          "dimensions as the requested tensor for dims > 1. Requested tensor "
          "dim for ",
          i, ": ", prefill_output_layout.Dimensions()[i],
          ". Output tensor dims: ", output_buffer_layout.Dimensions()[i]));
    }
  }

  LITERT_ASSIGN_OR_RETURN(auto prefill_output_size, prefill_output->Size());
  const size_t bytes_per_token = GetFloatsPerToken() * sizeof(float);

  if (byte_offset + bytes_per_token * tokens.size() > prefill_output_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("The byte offset and the total number of bytes to be "
                     "written must not exceed the size of the output "
                     "tensor. Byte offset: ",
                     byte_offset, ". Bytes per token: ", bytes_per_token,
                     ". Number of tokens: ", tokens.size(),
                     ". Output tensor bytes: ", prefill_output->Size()));
  }

  LITERT_ASSIGN_OR_RETURN(
      auto prefill_output_lock_and_addr,
      ::litert::TensorBufferScopedLock::Create(*prefill_output,
                                               TensorBuffer::LockMode::kWrite));
  auto prefill_output_ptr =
      reinterpret_cast<uint8_t*>(prefill_output_lock_and_addr.second);

  prefill_output_ptr += byte_offset;
  if (token_window_size_ > 1) {
    // Windowed (n-gram) embedder: slide a local window over `preceding_tokens`
    // followed by `tokens` without mutating any instance state.
    std::vector<int32_t> window(token_window_size_, kWindowPadTokenId);
    FillPrecedingWindowPrefix(
        preceding_tokens,
        absl::MakeSpan(window.data(), token_window_size_ - 1));
    for (int token : tokens) {
      window.back() = static_cast<int32_t>(token);
      absl::Span<uint8_t> output_buffer(prefill_output_ptr, bytes_per_token);
      ABSL_RETURN_IF_ERROR(LookupWindow(window, output_buffer));
      std::move(window.begin() + 1, window.end(), window.begin());
      prefill_output_ptr += bytes_per_token;
    }
  } else {
    for (int token : tokens) {
      absl::Span<uint8_t> output_buffer(
          reinterpret_cast<uint8_t*>(prefill_output_ptr), bytes_per_token);
      ABSL_RETURN_IF_ERROR(LookupInternal(token, output_buffer));
      prefill_output_ptr += bytes_per_token;
    }
  }

  // If there are fewer tokens than the output tensor can hold, we need to treat
  // the remaining tokens as if they were 0.
  size_t starting_token = byte_offset / bytes_per_token + tokens.size();
  size_t num_tokens_to_fill = prefill_output_layout.Dimensions()[1];
  for (size_t i = starting_token; i < num_tokens_to_fill; ++i) {
    memcpy(prefill_output_ptr, default_embedding_vector_.data(),
           bytes_per_token);
    prefill_output_ptr += bytes_per_token;
  }

  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<EmbeddingLookupText>>
EmbeddingLookupText::Create(
    litert::Environment& env, const litert::Model* absl_nonnull model,
    std::optional<std::string> signature_key,
    std::optional<ScopedFile> external_weight_file,
    litert::Options::ScopedWeightSectionMap external_weight_sections,
    const absl::flat_hash_map<std::string, absl::Span<const std::byte>>*
        weight_in_memory_map) {
  auto handler = std::unique_ptr<EmbeddingLookupText>(new EmbeddingLookupText(
      env, model, std::move(signature_key), std::move(external_weight_file),
      std::move(external_weight_sections), weight_in_memory_map));
  ABSL_RETURN_IF_ERROR(handler->Initialize());
  return handler;
}

absl::StatusOr<std::unique_ptr<EmbeddingLookupText>>
EmbeddingLookupText::Create(litert::Environment& env,
                            litert::CompiledModel compiled_model,
                            std::optional<std::string> signature_key) {
  auto handler = std::unique_ptr<EmbeddingLookupText>(new EmbeddingLookupText(
      env, std::move(compiled_model), std::move(signature_key)));
  ABSL_RETURN_IF_ERROR(handler->Initialize());
  return handler;
}

absl::Status EmbeddingLookupText::Initialize() {
  std::vector<SimpleSignature> signatures;
  if (!compiled_model_.has_value()) {
    if (model_ == nullptr) {
      return absl::FailedPreconditionError(
          "Model is null but compiled_model_ is not provided.");
    }
    LITERT_ASSIGN_OR_RETURN(auto options, Options::Create());
#if defined(__ANDROID__)
    options.SetHardwareAccelerators(litert::HwAccelerators::kNpu |
                                    litert::HwAccelerators::kCpu);
#else
    options.SetHardwareAccelerators(litert::HwAccelerators::kCpu);
#endif
#if defined(__APPLE__) && TARGET_OS_OSX
    // Limited to macOS, where it has been validated: creating the runtime
    // options also changes other interpreter defaults for this model.
    LITERT_ASSIGN_OR_RETURN(auto& runtime_options, options.GetRuntimeOptions());
    LITERT_RETURN_IF_ERROR(
        runtime_options.SetCompressQuantizationZeroPoints(true));
#endif  // defined(__APPLE__) && TARGET_OS_OSX
    if (external_weight_file_.has_value() &&
        !external_weight_sections_.empty()) {
      auto res = options.SetExternalWeightScopedFile(
          *external_weight_file_, std::move(external_weight_sections_));
      if (!res.HasValue()) {
        ABSL_LOG(ERROR) << "  SetExternalWeightScopedFile failed: "
                        << res.Error().Message();
        return absl::InternalError(res.Error().Message());
      }
    }
    if (weight_in_memory_map_ != nullptr) {
      auto res = options.SetWeightInMemoryMap(weight_in_memory_map_);
      if (!res.HasValue()) {
        ABSL_LOG(ERROR) << "  SetWeightInMemoryMap failed: "
                        << res.Error().Message();
        return absl::InternalError(res.Error().Message());
      }
    }
#if defined(__ANDROID__)
    LITERT_ASSIGN_OR_RETURN(
        ::litert::qualcomm::QualcommOptions & qnn_opts,
        options.GetOptions<::litert::qualcomm::QualcommOptions>());
    qnn_opts.SetLogLevel(::litert::qualcomm::QualcommOptions::LogLevel::kOff);
    qnn_opts.SetHtpPerformanceMode(
        ::litert::qualcomm::QualcommOptions::HtpPerformanceMode::
            kSustainedHighPerformance);
#endif

    LITERT_ASSIGN_OR_RETURN(compiled_model_, litert::CompiledModel::Create(
                                                 env_, model_->Get(), options));
    LITERT_ASSIGN_OR_RETURN(auto temp_signatures, model_->GetSignatures());
    signatures = std::move(temp_signatures);
  } else {
    LITERT_ASSIGN_OR_RETURN(auto temp_signatures,
                            compiled_model_->GetSignatures());
    signatures = std::move(temp_signatures);
  }

  if (signature_key_.has_value()) {
    bool found = false;
    for (const auto& signature : signatures) {
      if (signature.Key() == signature_key_.value()) {
        found = true;
        break;
      }
    }
    if (!found) {
      return absl::InvalidArgumentError(
          absl::StrCat("The provided signature key '", signature_key_.value(),
                       "' was not found in the model's signatures."));
    }
  } else {
    if (signatures.size() != 1) {
      ABSL_LOG(WARNING) << absl::StrCat(
                               "No signature key was provided. The Embedding "
                               "model is expected to "
                               "have exactly one signature but got ",
                               signatures.size())
                        << ". Using the first signature: "
                        << signatures.front().Key();
    }
    signature_key_ = signatures.front().Key();
  }

  ABSL_VLOG(1) << "EmbeddingLookupText::Initialize Creating input buffers";
  LITERT_ASSIGN_OR_RETURN(input_buffers_, compiled_model_->CreateInputBuffers(
                                              signature_key_.value()));

  if (input_buffers_.size() != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The Embedding model must have exactly one input tensor but got ",
        input_buffers_.size()));
  }

  LITERT_ASSIGN_OR_RETURN(auto input_buffer_size,
                          input_buffers_[0].PackedSize());
  if (input_buffer_size == 0 || input_buffer_size % sizeof(int32_t) != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Input tensor bytes must be a positive multiple of 4 but got ",
        input_buffer_size));
  }
  token_window_size_ = input_buffer_size / sizeof(int32_t);
  if (token_window_size_ > 1) {
    LITERT_ASSIGN_OR_RETURN(auto input_buffer_type,
                            input_buffers_[0].TensorType());
    if (input_buffer_type.ElementType() != litert::ElementType::Int32) {
      return absl::InvalidArgumentError(
          "The input tensor to a windowed Embedding model must be of type "
          "int32.");
    }
    // Only the last dimension may hold the token window, so that e.g. a
    // batched [B, 1] embedder is not mistaken for a windowed embedder.
    const auto input_dims = input_buffer_type.Layout().Dimensions();
    for (size_t i = 0; i + 1 < input_dims.size(); ++i) {
      if (input_dims[i] != 1) {
        return absl::InvalidArgumentError(absl::StrCat(
            "All but the last dimension of the input tensor to a windowed "
            "Embedding model must be 1, but dimension ",
            i, " is ", input_dims[i], "."));
      }
    }
  }

  LITERT_ASSIGN_OR_RETURN(output_buffers_, compiled_model_->CreateOutputBuffers(
                                               signature_key_.value()));
  LITERT_ASSIGN_OR_RETURN(output_buffer_type_, output_buffers_[0].TensorType());
  const auto& output_buffer_layout = output_buffer_type_.value().Layout();

  if (output_buffers_.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The Embedding model must have exactly one output tensor but got ",
        output_buffers_.size()));
  }

  if (output_buffer_type_.value().ElementType() !=
      litert::ElementType::Float32) {
    return absl::InvalidArgumentError(
        "The output tensor from the Embedding model must be of type float32.");
  }

  floats_per_token_output_ = 1;
  for (size_t i = 2; i < output_buffer_layout.Rank(); ++i) {
    floats_per_token_output_ *= output_buffer_layout.Dimensions()[i];
  }

  ABSL_VLOG(1) << "EmbeddingLookupText initialized: "
               << "signature=" << signature_key_.value_or("default")
               << ", rank=" << output_buffer_layout.Rank()
               << ", floats_per_token=" << floats_per_token_output_;

  // Initialize the default embedding vector to be the embedding of token 0.
  default_embedding_vector_.resize(floats_per_token_output_);
  ABSL_RETURN_IF_ERROR(LookupInternal(
      0, absl::MakeSpan(
             reinterpret_cast<uint8_t*>(default_embedding_vector_.data()),
             floats_per_token_output_ * sizeof(float))));

  return absl::OkStatus();
}
}  // namespace litert::lm
