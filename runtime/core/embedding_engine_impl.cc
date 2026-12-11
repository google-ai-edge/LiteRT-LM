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

#include "runtime/core/embedding_engine_impl.h"

#include <algorithm>
#include <chrono>  // NOLINT(build/c++11)
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <future>  // NOLINT(build/c++11)
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/optional.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/model_resources_streaming.h"
#include "runtime/engine/cpu_affinity_utils.h"
#include "runtime/engine/embedding_engine.h"
#include "runtime/engine/embedding_engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/audio/audio_executor.h"
#include "runtime/executor/audio_litert_compiled_model_executor.h"
#include "runtime/executor/embedding/embedding_executor_base.h"
#include "runtime/executor/embedding/embedding_executor_settings.h"
#include "runtime/executor/embedding_litert_compiled_model_executor.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/model_signature_utils.h"
#include "runtime/executor/vision/vision_executor.h"
#include "runtime/executor/vision/vision_executor_settings.h"
#include "runtime/executor/vision_litert_compiled_model_executor.h"
#include "runtime/proto/embedding_metadata.pb.h"
#include "runtime/proto/embedding_model_type.pb.h"
#include "runtime/proto/engine.pb.h"
#include "runtime/proto/token.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/data_stream.h"
#include "runtime/util/executor_data_util.h"
#include "runtime/util/litert_lm_streaming_loader.h"
#include "runtime/util/litert_util.h"
#include "runtime/util/status_macros.h"
#include "runtime/util/tensor_buffer_util.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "schema/core/litertlm_read.h"
#include "support/preprocessor/audio_preprocessor.h"
#include "support/preprocessor/audio_preprocessor_miniaudio.h"
#include "support/preprocessor/image_preprocessor.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/io_types.h"

namespace litert::lm {

namespace {

constexpr absl::string_view kMarkVisionExecutor = "vision_executor";
constexpr absl::string_view kMarkImagePreprocessor = "image_preprocessor";
constexpr absl::string_view kMarkAudioExecutor = "audio_executor";
constexpr absl::string_view kMarkAudioPreprocessor = "audio_preprocessor";

constexpr absl::string_view kEmbeddingModuleName = "Embedding";

absl::StatusOr<std::vector<int>> TokenUnionToTokenIds(
    const proto::TokenUnion& token_union,
    ::litert::support::Tokenizer& tokenizer) {
  if (token_union.has_token_ids()) {
    return std::vector<int>(token_union.token_ids().ids().begin(),
                            token_union.token_ids().ids().end());
  } else if (token_union.has_token_str()) {
    return tokenizer.TextToTokenIds(token_union.token_str());
  }
  return absl::InvalidArgumentError(
      "Neither token_str nor token_ids is set in TokenUnion.");
}

absl::StatusOr<SpecialTokens> ExtractSpecialTokens(
    const proto::EmbeddingMetadata& metadata,
    ::litert::support::Tokenizer& tokenizer) {
  SpecialTokens special_tokens;
  if (metadata.has_bos_token()) {
    LITERT_ASSIGN_OR_RETURN(
        special_tokens.bos_token_ids,
        TokenUnionToTokenIds(metadata.bos_token(), tokenizer));
  }
  if (metadata.has_eos_token()) {
    LITERT_ASSIGN_OR_RETURN(
        special_tokens.eos_token_ids,
        TokenUnionToTokenIds(metadata.eos_token(), tokenizer));
  }
  if (!metadata.has_embedding_model_type()) {
    return special_tokens;
  }
  const auto& model_type = metadata.embedding_model_type();
  if (model_type.has_embedding_gemma_v2()) {
    const auto& embedding_gemma_v2 = model_type.embedding_gemma_v2();
    if (embedding_gemma_v2.has_start_of_image_token()) {
      LITERT_ASSIGN_OR_RETURN(
          special_tokens.start_of_image_token_ids,
          TokenUnionToTokenIds(embedding_gemma_v2.start_of_image_token(),
                               tokenizer));
    }
    if (embedding_gemma_v2.has_end_of_image_token()) {
      LITERT_ASSIGN_OR_RETURN(
          special_tokens.end_of_image_token_ids,
          TokenUnionToTokenIds(embedding_gemma_v2.end_of_image_token(),
                               tokenizer));
    }
    if (embedding_gemma_v2.has_start_of_audio_token()) {
      LITERT_ASSIGN_OR_RETURN(
          special_tokens.start_of_audio_token_ids,
          TokenUnionToTokenIds(embedding_gemma_v2.start_of_audio_token(),
                               tokenizer));
    }
    if (embedding_gemma_v2.has_end_of_audio_token()) {
      LITERT_ASSIGN_OR_RETURN(
          special_tokens.end_of_audio_token_ids,
          TokenUnionToTokenIds(embedding_gemma_v2.end_of_audio_token(),
                               tokenizer));
    }
  }
  return special_tokens;
}

std::optional<::litert::support::ImagePreprocessParameter>
ExtractImagePreprocessParameter(const proto::EmbeddingMetadata& metadata) {
  if (!metadata.has_embedding_model_type()) {
    return std::nullopt;
  }
  const auto& model_type = metadata.embedding_model_type();
  if (model_type.has_embedding_gemma_v2()) {
    const auto& embedding_gemma_v2 = model_type.embedding_gemma_v2();
    if (embedding_gemma_v2.patch_width() > 0 ||
        embedding_gemma_v2.patch_height() > 0 ||
        embedding_gemma_v2.max_num_patches() > 0 ||
        embedding_gemma_v2.pooling_kernel_size() > 0) {
      ::litert::support::ImagePreprocessParameter parameter;
      parameter.SetPatchifyConfig(
          ::litert::support::ImagePreprocessParameter::PatchifyConfig{
              .patch_width = embedding_gemma_v2.patch_width(),
              .patch_height = embedding_gemma_v2.patch_height(),
              .max_num_patches = embedding_gemma_v2.max_num_patches(),
              .pooling_kernel_size =
                  embedding_gemma_v2.pooling_kernel_size() > 0
                      ? embedding_gemma_v2.pooling_kernel_size()
                      : 3,
          });
      return parameter;
    }
  }
  return std::nullopt;
}

std::optional<int> GetVisionTokensPerImageFromMetadata(
    const proto::EmbeddingMetadata& metadata) {
  if (!metadata.has_embedding_model_type()) {
    return std::nullopt;
  }
  const auto& model_type = metadata.embedding_model_type();
  if (model_type.has_embedding_gemma_v2()) {
    const auto& embedding_gemma_v2 = model_type.embedding_gemma_v2();
    if (embedding_gemma_v2.max_num_patches() > 0) {
      const int pooling_kernel_size =
          embedding_gemma_v2.pooling_kernel_size() > 0
              ? embedding_gemma_v2.pooling_kernel_size()
              : 3;
      const int patch_num_shrink_factor =
          pooling_kernel_size * pooling_kernel_size;
      return embedding_gemma_v2.max_num_patches() / patch_num_shrink_factor;
    }
  }
  return std::nullopt;
}

absl::StatusOr<std::unique_ptr<::litert::support::AudioPreprocessor>>
ExtractAudioPreprocessor(const proto::EmbeddingMetadata& metadata) {
  if (metadata.has_audio_preprocessor()) {
    const auto& audio_preprocessor_proto = metadata.audio_preprocessor();
    switch (audio_preprocessor_proto.preprocessor_case()) {
      case proto::AudioPreprocessorConfig::kMiniaudio: {
        const auto& miniaudio = audio_preprocessor_proto.miniaudio();
        using FftPaddingType =
            ::litert::support::AudioPreprocessorConfig::FftPaddingType;
        FftPaddingType padding_type = FftPaddingType::kRight;
        if (miniaudio.fft_padding_type() ==
            proto::MiniAudioPreprocessorConfig::FFT_PADDING_TYPE_CENTER) {
          padding_type = FftPaddingType::kCenter;
        }
        auto config = ::litert::support::AudioPreprocessorConfig::Create(
            miniaudio.sample_rate_hz(), miniaudio.num_channels(),
            miniaudio.frame_length(), miniaudio.hop_length(),
            miniaudio.fft_length(), miniaudio.input_scale(),
            miniaudio.pre_emphasis_factor(), miniaudio.num_mel_bins(),
            miniaudio.mel_low_hz(), miniaudio.mel_high_hz(),
            miniaudio.mel_floor(), miniaudio.normalize_mel(),
            miniaudio.add_floor_to_mel_before_log(),
            miniaudio.semicausal_padding(), miniaudio.non_zero_hanning(),
            miniaudio.periodic_hanning(), padding_type,
            miniaudio.skip_mel_spectrogram_extraction());
        return ::litert::support::AudioPreprocessorMiniAudio::Create(config);
      }
      case proto::AudioPreprocessorConfig::PREPROCESSOR_NOT_SET:
        break;
    }
  }

  // For backward compatibility: if the model type is embedding_gemma_v2 and no
  // audio preprocessor config was explicitly set in metadata, use the default
  // Gemma4 audio preprocessor configuration.
  if (metadata.embedding_model_type().has_embedding_gemma_v2()) {
    const auto& embedding_gemma_v2 =
        metadata.embedding_model_type().embedding_gemma_v2();
    return ::litert::support::AudioPreprocessorMiniAudio::Create(
        ::litert::support::AudioPreprocessorConfig::CreateDefaultGemma4Config(
            embedding_gemma_v2.skip_mel_spectrogram_extraction()));
  }

  return nullptr;
}

std::vector<float> L2Norm(const std::vector<float>& vec) {
  float sum_sq = 0.0f;
  for (float val : vec) {
    sum_sq += val * val;
  }

  if (sum_sq <= 0.0) {
    return vec;
  }

  float norm = std::sqrt(sum_sq);
  std::vector<float> result = vec;
  for (float& val : result) {
    val /= norm;
  }

  return result;
};

absl::StatusOr<uint64_t> GetNumTokens(const ExecutorInputs& executor_inputs) {
  ABSL_ASSIGN_OR_RETURN(auto text_data, executor_inputs.GetTextDataPtr());
  if (text_data == nullptr) {
    return 0;
  }

  const auto& token_ids = text_data->GetTokenIds();
  LITERT_ASSIGN_OR_RETURN(auto span, ReferTensorBufferAsSpan<int>(token_ids));
  return span.size();
}

// Selects the vision encoder and adapter signatures that produce
// `vision_tokens_per_image` soft tokens per image, records them in
// `vision_executor_settings` and returns the selection. Signatures smaller than
// `min_vision_tokens_per_image` (if set) are skipped. `max_num_patches` is the
// number of image patches matching `vision_tokens_per_image`, and is only
// reported back in the returned info.
absl::StatusOr<SelectedVisionSignatureInfo> SelectAndApplyVisionSignatures(
    ModelResources& resources, int vision_tokens_per_image,
    std::optional<int> min_vision_tokens_per_image, int max_num_patches,
    VisionExecutorSettings& vision_executor_settings) {
  LITERT_ASSIGN_OR_RETURN(
      auto vision_sig_info,
      SelectVisionEncoderSignatures(resources, vision_tokens_per_image,
                                    min_vision_tokens_per_image));
  vision_executor_settings.SetEncoderSelectedSignatures(
      vision_sig_info.signature_names);

  LITERT_ASSIGN_OR_RETURN(
      auto adapter_sig_info,
      SelectVisionAdapterSignatures(resources, vision_tokens_per_image,
                                    min_vision_tokens_per_image));
  if (adapter_sig_info.has_value()) {
    vision_executor_settings.SetAdapterSelectedSignatures(
        adapter_sig_info->signature_names);
  }

  SelectedVisionSignatureInfo selected_vision_info;
  selected_vision_info.signature_names = vision_sig_info.signature_names;
  selected_vision_info.signature_lengths = vision_sig_info.signature_lengths;
  selected_vision_info.max_signature_length =
      vision_sig_info.max_signature_length;
  if (adapter_sig_info.has_value()) {
    selected_vision_info.adapter_signature_names =
        adapter_sig_info->signature_names;
    selected_vision_info.adapter_signature_lengths =
        adapter_sig_info->signature_lengths;
  }
  selected_vision_info.max_num_patches = max_num_patches;
  return selected_vision_info;
}

// Resolves the smallest vision signature capacity to load, given the resolved
// `vision_tokens_per_image`, and stores it in `settings`. When unset, it
// defaults to `vision_tokens_per_image` (loading a single vision signature) on
// Web and whenever the vision encoder runs on NPU. Returns an error if it
// exceeds `vision_tokens_per_image`, which may come from the model's metadata
// rather than the caller.
absl::Status ResolveMinVisionTokensPerImage(EmbeddingEngineSettings& settings,
                                            int vision_tokens_per_image) {
  if (!settings.GetMinVisionTokensPerImage().has_value() &&
      settings.GetVisionExecutorSettings().has_value() &&
      LoadsSingleVisionSignatureByDefault(
          settings.GetVisionExecutorSettings()->GetEncoderBackend())) {
    ABSL_LOG(INFO)
        << "Defaulting min_vision_tokens_per_image to "
        << vision_tokens_per_image << " for vision backend "
        << settings.GetVisionExecutorSettings()->GetEncoderBackend()
        << " to load a single vision signature (set "
           "min_vision_tokens_per_image to 0 to load all signatures up to "
           "vision_tokens_per_image).";
    settings.SetMinVisionTokensPerImage(vision_tokens_per_image);
  }
  const std::optional<int> min_vision_tokens_per_image =
      settings.GetMinVisionTokensPerImage();
  if (min_vision_tokens_per_image.has_value() &&
      *min_vision_tokens_per_image > vision_tokens_per_image) {
    return absl::InvalidArgumentError(absl::StrCat(
        "min_vision_tokens_per_image (", *min_vision_tokens_per_image,
        ") cannot be greater than vision_tokens_per_image (",
        vision_tokens_per_image, ")"));
  }
  return absl::OkStatus();
}

// Resolves defaults and validates `settings` against the model, pulling the
// backend constraints and preferred activation types out of `resources`.
// `metadata_from_file` may be null. Idempotent.
absl::Status ResolveAndValidateSettings(
    ModelResources& resources, EmbeddingEngineSettings& settings,
    const proto::EmbeddingMetadata* metadata_from_file) {
  LITERT_RETURN_IF_ERROR(settings.ResolveDefaults(
      metadata_from_file,
      resources.GetTFLiteModelPreferActivationType(
          proto::EmbeddingMetadata::TF_LITE_TEXT_ENCODER),
      resources.GetTFLiteModelPreferActivationType(
          proto::EmbeddingMetadata::TF_LITE_VISION_ENCODER),
      resources.GetTFLiteModelPreferActivationType(
          proto::EmbeddingMetadata::TF_LITE_AUDIO_ENCODER_HW)));
  return settings.Validate(
      resources.GetTFLiteModelBackendConstraint(
          proto::EmbeddingMetadata::TF_LITE_TEXT_ENCODER),
      resources.GetTFLiteModelBackendConstraint(
          proto::EmbeddingMetadata::TF_LITE_VISION_ENCODER),
      resources.GetTFLiteModelBackendConstraint(
          proto::EmbeddingMetadata::TF_LITE_AUDIO_ENCODER_HW));
}

// Selects the text encoder signatures to load from the (already validated)
// input length bounds in `settings`, records them there, and returns the
// selection. Returns nullopt when neither bound is set, which leaves every
// signature in the model loaded.
absl::StatusOr<std::optional<SelectedTextSignaturesInfo>>
SetTextEncoderSignaturesFromSettings(ModelResources& resources,
                                     EmbeddingEngineSettings& settings) {
  if (!settings.GetMaxInputLength().has_value() &&
      !settings.GetMinInputLength().has_value()) {
    return std::nullopt;
  }
  LITERT_ASSIGN_OR_RETURN(
      auto text_sig_info,
      SelectTextEncoderSignatures(resources, settings.GetMaxInputLength(),
                                  settings.GetMinInputLength()));
  settings.GetMutableMainExecutorSettings().SetSelectedSignatures(
      text_sig_info.signature_names);
  return text_sig_info;
}

// Parses a model type wire string into the embedding capability-scoped
// Protobuf enum. Returns TF_LITE_MODEL_TYPE_UNSPECIFIED for model types that
// do not belong to the embedding capability.
proto::EmbeddingMetadata::TfLiteModelType ParseEmbeddingModelType(
    absl::string_view model_type_str) {
  proto::EmbeddingMetadata::TfLiteModelType model_type;
  if (!proto::EmbeddingMetadata::TfLiteModelType_Parse(
          absl::AsciiStrToUpper(model_type_str), &model_type)) {
    return proto::EmbeddingMetadata::TF_LITE_MODEL_TYPE_UNSPECIFIED;
  }
  return model_type;
}

absl::Status ValidateOutputSize(std::optional<int> output_size,
                                size_t default_output_size) {
  if (!output_size.has_value()) {
    return absl::OkStatus();
  }
  if (*output_size < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("output_size cannot be negative, got: ", *output_size));
  }
  if (static_cast<size_t>(*output_size) > default_output_size) {
    return absl::InvalidArgumentError(absl::StrCat(
        "output_size cannot be larger than default output embedding size (",
        default_output_size, "), got: ", *output_size));
  }
  return absl::OkStatus();
}

}  // namespace

// static
absl::StatusOr<std::unique_ptr<EmbeddingEngine>> EmbeddingEngineImpl::Create(
    std::unique_ptr<ModelResources> resources,
    std::unique_ptr<OwnedEnvironment> env, EmbeddingEngineSettings settings,
    std::optional<BenchmarkInfo> benchmark_info) {
  return Create(std::move(resources), std::move(env), /*tokenizer=*/nullptr,
                std::move(settings), std::move(benchmark_info));
}

// static
absl::StatusOr<std::unique_ptr<EmbeddingEngine>> EmbeddingEngineImpl::Create(
    std::unique_ptr<ModelResources> resources,
    std::unique_ptr<OwnedEnvironment> env,
    std::unique_ptr<::litert::support::Tokenizer> tokenizer,
    EmbeddingEngineSettings settings,
    std::optional<BenchmarkInfo> benchmark_info) {
  std::promise<absl::StatusOr<std::unique_ptr<::litert::support::Tokenizer>>>
      tokenizer_promise;
  tokenizer_promise.set_value(std::move(tokenizer));
  return Create(std::move(resources), std::move(env),
                tokenizer_promise.get_future(), std::move(settings),
                std::move(benchmark_info));
}

// static
absl::StatusOr<std::unique_ptr<EmbeddingEngine>> EmbeddingEngineImpl::Create(
    std::unique_ptr<ModelResources> resources,
    std::unique_ptr<OwnedEnvironment> env,
    std::future<absl::StatusOr<std::unique_ptr<::litert::support::Tokenizer>>>
        tokenizer_future,
    EmbeddingEngineSettings settings,
    std::optional<BenchmarkInfo> benchmark_info) {
  // The model resources are shared by the embedding executor and the vision
  // executor (and kept by the engine to compile the multimodal encoders on
  // their first use), so that each executor can be destroyed independently.
  std::shared_ptr<ModelResources> shared_resources = std::move(resources);

  if (!tokenizer_future.valid()) {
    return absl::InvalidArgumentError("Tokenizer future must be valid.");
  }
  // The task creating the tokenizer may still be running and borrowing the
  // model resources. Declared after `shared_resources` so that, on every
  // return path, the task is waited for before the resources can be destroyed.
  // A deferred task (which never runs concurrently) is not run just to be
  // waited for.
  absl::Cleanup wait_for_tokenizer = [&tokenizer_future] {
    if (tokenizer_future.valid() &&
        tokenizer_future.wait_for(std::chrono::seconds(0)) !=
            std::future_status::deferred) {
      tokenizer_future.wait();
    }
  };

  if (shared_resources == nullptr) {
    return absl::InvalidArgumentError("ModelResources cannot be null.");
  }
  if (env == nullptr) {
    return absl::InvalidArgumentError("OwnedEnvironment cannot be null.");
  }

  if (IsPixelTensorDevice()) {
    auto cores = GetPixelPerformanceCores();
    auto status = SetCpuAffinity(cores);
    if (!status.ok()) {
      ABSL_LOG(WARNING) << "Failed to set CPU affinity: " << status;
    }
  }

  // Resolve and validate first, then read the resolved metadata back out.
  const proto::EmbeddingMetadata* metadata_from_file = nullptr;
  auto resources_metadata = shared_resources->GetEmbeddingMetadata();
  if (resources_metadata.ok()) {
    metadata_from_file = *resources_metadata;
  }
  LITERT_RETURN_IF_ERROR(ResolveAndValidateSettings(*shared_resources, settings,
                                                    metadata_from_file));
  std::optional<proto::EmbeddingMetadata> metadata =
      settings.GetEmbeddingMetadata();

  // Default vision_tokens_per_image from metadata if not explicitly set in
  // settings.
  if (settings.GetVisionExecutorSettings().has_value() &&
      !settings.GetVisionTokensPerImage().has_value() && metadata.has_value()) {
    auto vision_tokens_per_image =
        GetVisionTokensPerImageFromMetadata(*metadata);
    if (vision_tokens_per_image.has_value() && *vision_tokens_per_image > 0) {
      settings.SetVisionTokensPerImage(*vision_tokens_per_image);
    }
  }

  LITERT_ASSIGN_OR_RETURN(
      std::optional<SelectedTextSignaturesInfo> selected_text_signatures_info,
      SetTextEncoderSignaturesFromSettings(*shared_resources, settings));

  // Auto-select vision encoder and adapter signatures if
  // vision_tokens_per_image is set.
  const bool lazy_load_multimodal_encoders =
      settings.GetLazyLoadMultimodalEncoders();
  // When the encoders are loaded lazily, the model is not read until the first
  // image input, and EnsureVisionExecutorLoaded() checks for the encoder then.
  const bool has_vision_encoder =
      !lazy_load_multimodal_encoders &&
      shared_resources
          ->GetTFLiteModel(proto::EmbeddingMetadata::TF_LITE_VISION_ENCODER)
          .ok();
  std::optional<SelectedVisionSignatureInfo> selected_vision_signature_info =
      std::nullopt;
  int vision_max_num_patches = 0;
  if (settings.GetVisionTokensPerImage().has_value()) {
    if (!settings.GetVisionExecutorSettings().has_value()) {
      return absl::FailedPreconditionError(
          "Vision executor settings are not configured.");
    }
    const int vision_tokens_per_image = *settings.GetVisionTokensPerImage();
    if (vision_tokens_per_image <= 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("vision_tokens_per_image must be positive, got: ",
                       vision_tokens_per_image));
    }
    LITERT_RETURN_IF_ERROR(
        ResolveMinVisionTokensPerImage(settings, vision_tokens_per_image));

    // Configure vision patch metadata.
    int pooling_kernel_size = 1;
    if (metadata.has_value() && metadata->has_embedding_model_type() &&
        metadata->embedding_model_type().has_embedding_gemma_v2()) {
      const auto& gemma_v2 =
          metadata->embedding_model_type().embedding_gemma_v2();
      pooling_kernel_size = gemma_v2.pooling_kernel_size() > 0
                                ? gemma_v2.pooling_kernel_size()
                                : 3;
    }

    const int patch_num_shrink_factor =
        pooling_kernel_size * pooling_kernel_size;
    vision_max_num_patches = vision_tokens_per_image * patch_num_shrink_factor;

    if (!metadata.has_value()) {
      metadata = proto::EmbeddingMetadata();
    }
    metadata->mutable_embedding_model_type()
        ->mutable_embedding_gemma_v2()
        ->set_max_num_patches(vision_max_num_patches);
    if (pooling_kernel_size > 1) {
      metadata->mutable_embedding_model_type()
          ->mutable_embedding_gemma_v2()
          ->set_pooling_kernel_size(pooling_kernel_size);
    }

    // Selecting the signatures requires reading the vision encoder model. When
    // lazy loading is enabled this is deferred to the first image input, and
    // performed together with the compilation of the vision encoder.
    if (has_vision_encoder) {
      LITERT_ASSIGN_OR_RETURN(
          selected_vision_signature_info,
          SelectAndApplyVisionSignatures(
              *shared_resources, vision_tokens_per_image,
              settings.GetMinVisionTokensPerImage(), vision_max_num_patches,
              *settings.GetMutableVisionExecutorSettings()));
    } else if (!lazy_load_multimodal_encoders) {
      // The value may come from the model metadata rather than the caller, so
      // a text-only model must still be usable.
      ABSL_LOG(WARNING) << "vision_tokens_per_image is set, but the model does "
                           "not contain a vision encoder. Image inputs will "
                           "not be supported.";
    }
  }

  std::optional<::litert::support::ImagePreprocessParameter>
      image_preprocess_parameter = std::nullopt;
  std::unique_ptr<::litert::support::AudioPreprocessor> audio_preprocessor =
      nullptr;
  if (metadata.has_value()) {
    image_preprocess_parameter = ExtractImagePreprocessParameter(*metadata);
    LITERT_ASSIGN_OR_RETURN(audio_preprocessor,
                            ExtractAudioPreprocessor(*metadata));
  }

  // Initialize BenchmarkInfo if benchmarking is enabled and it wasn't passed
  // in as an argument.
  if (settings.IsBenchmarkEnabled() && !benchmark_info.has_value()) {
    benchmark_info = BenchmarkInfo(*settings.GetBenchmarkParams());
    ABSL_RETURN_IF_ERROR(
        benchmark_info->TimeInitPhaseStart(BenchmarkInfo::InitPhase::kTotal));
  }

  if (benchmark_info.has_value()) {
    ABSL_RETURN_IF_ERROR(benchmark_info->TimeInitPhaseStart(
        BenchmarkInfo::InitPhase::kExecutor));
  }

  // Initialize the vision executor.
  std::unique_ptr<VisionExecutor> vision_executor = nullptr;
  if (has_vision_encoder && settings.GetVisionExecutorSettings().has_value()) {
    LITERT_ASSIGN_OR_RETURN(
        vision_executor,
        VisionLiteRtCompiledModelExecutor::Create(
            *settings.GetVisionExecutorSettings(), env->env, shared_resources));
  }

  // Initialize the audio executor.
  std::unique_ptr<AudioExecutor> audio_executor = nullptr;
  if (!lazy_load_multimodal_encoders &&
      (shared_resources
           ->GetTFLiteModel(proto::EmbeddingMetadata::TF_LITE_AUDIO_ENCODER_HW)
           .ok()) &&
      settings.GetAudioExecutorSettings().has_value()) {
    LITERT_ASSIGN_OR_RETURN(
        audio_executor,
        AudioLiteRtCompiledModelExecutor::Create(
            *settings.GetAudioExecutorSettings(), env->env, shared_resources));
  }

  const bool has_end_of_vision_model =
      shared_resources
          ->GetTFLiteModel(proto::EmbeddingMetadata::TF_LITE_END_OF_VISION)
          .ok();
  const bool has_end_of_audio_model =
      shared_resources
          ->GetTFLiteModel(proto::EmbeddingMetadata::TF_LITE_END_OF_AUDIO)
          .ok();

  // Initialize the image preprocessor if requisite parameters are available in
  // metadata.
  std::unique_ptr<::litert::support::ImagePreprocessor> image_preprocessor =
      nullptr;
  if (image_preprocess_parameter.has_value()) {
    image_preprocessor = ::litert::support::ImagePreprocessor::Create();
  }

  // Capture what is needed to compile the vision and audio encoders on their
  // first use (and to recompile them after they are unloaded).
  std::optional<LazyMultimodalLoadingConfig> lazy_multimodal_loading_config =
      std::nullopt;
  if (lazy_load_multimodal_encoders) {
    lazy_multimodal_loading_config = LazyMultimodalLoadingConfig{
        .resources = shared_resources,
        .vision_executor_settings = settings.GetVisionExecutorSettings(),
        .audio_executor_settings = settings.GetAudioExecutorSettings(),
        .vision_tokens_per_image = settings.GetVisionTokensPerImage(),
        .min_vision_tokens_per_image = settings.GetMinVisionTokensPerImage(),
        .vision_max_num_patches = vision_max_num_patches,
    };
  }

  // Initialize the embedding model executor.
  LITERT_ASSIGN_OR_RETURN(
      auto embedding_executor,
      EmbeddingLiteRtCompiledModelExecutor::Create(
          std::move(settings.GetMutableMainExecutorSettings()), env->env,
          shared_resources));

  if (benchmark_info.has_value()) {
    ABSL_RETURN_IF_ERROR(
        benchmark_info->TimeInitPhaseEnd(BenchmarkInfo::InitPhase::kExecutor));
  }

  // Now that the executors are created, wait for the tokenizer, whose creation
  // may have been running concurrently.
  LITERT_ASSIGN_OR_RETURN(
      std::unique_ptr<::litert::support::Tokenizer> tokenizer,
      tokenizer_future.get());
  SpecialTokens special_tokens;
  if (metadata.has_value() && tokenizer != nullptr) {
    LITERT_ASSIGN_OR_RETURN(special_tokens,
                            ExtractSpecialTokens(*metadata, *tokenizer));
  }
  special_tokens.has_end_of_vision_model = has_end_of_vision_model;
  special_tokens.has_end_of_audio_model = has_end_of_audio_model;

  if (benchmark_info.has_value()) {
    ABSL_RETURN_IF_ERROR(
        benchmark_info->TimeInitPhaseEnd(BenchmarkInfo::InitPhase::kTotal));
  }

  return std::make_unique<EmbeddingEngineImpl>(
      std::move(env), std::move(tokenizer), std::move(embedding_executor),
      std::move(vision_executor), std::move(audio_executor),
      std::move(benchmark_info), std::move(special_tokens),
      std::move(image_preprocessor), std::move(image_preprocess_parameter),
      std::move(audio_preprocessor), std::move(metadata),
      std::move(selected_text_signatures_info),
      std::move(selected_vision_signature_info),
      std::move(lazy_multimodal_loading_config));
}

// static
absl::StatusOr<std::unique_ptr<EmbeddingEngine>>
EmbeddingEngineImpl::CreateStreamingWeights(EmbeddingEngineSettings settings) {
  if (IsPixelTensorDevice()) {
    auto cores = GetPixelPerformanceCores();
    auto status = SetCpuAffinity(cores);
    if (!status.ok()) {
      ABSL_LOG(WARNING) << "Failed to set CPU affinity: " << status;
    }
  }

  if (settings.GetLazyLoadMultimodalEncoders()) {
    // The weights of every submodel are consumed in a single pass over the
    // data stream, so the encoders cannot be compiled after creation.
    ABSL_LOG(WARNING) << "Lazy loading of the vision and audio encoders is not "
                         "supported when streaming model weights; the "
                         "encoders will be loaded at creation time.";
  }

  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<litert::lm::DataStream> data_stream,
      settings.GetMainExecutorSettings().GetModelAssets().GetDataStream());
  ABSL_LOG(INFO) << "Got data stream for EmbeddingEngine. Loading header...";

  LitertLmStreamingLoader loader(data_stream);
  ABSL_RETURN_IF_ERROR(loader.LoadHeader());
  ABSL_LOG(INFO) << "Header loaded. Processing sections...";

  proto::EmbeddingMetadata embedding_metadata;
  bool set_embedding_metadata = false;
  std::unique_ptr<Tokenizer> tokenizer;
  std::unique_ptr<OwnedEnvironment> owned_env;
  std::unique_ptr<EmbeddingLookupManager> embedding_lookup;
  std::unique_ptr<EmbeddingLookupManager> per_layer_embedding_lookup;
  std::optional<CompiledTextEncoderInfo> compiled_text_encoder_info;
  std::optional<SelectedTextSignaturesInfo> selected_text_signatures_info;
  std::optional<BenchmarkInfo> benchmark_info = std::nullopt;
  if (settings.IsBenchmarkEnabled()) {
    benchmark_info = BenchmarkInfo(*settings.GetBenchmarkParams());
    ABSL_RETURN_IF_ERROR(
        benchmark_info->TimeInitPhaseStart(BenchmarkInfo::InitPhase::kTotal));
  }

  auto streaming_resources = std::make_unique<ModelResourcesStreaming>();
  // The stream of the text encoder's TFLiteWeights section, from which its
  // weights are uploaded while it is compiled. Held until then if the section
  // precedes the text encoder model.
  std::shared_ptr<DataStream> text_encoder_weights_stream;

  // Unlike Create, the streamed path cannot resolve settings up front: the
  // metadata they depend on only arrives partway through the stream. Run this
  // whenever a section feeds into the settings, and before anything reads them.
  auto resolve_and_validate_settings =
      [&settings, &streaming_resources, &embedding_metadata,
       &set_embedding_metadata]() -> absl::Status {
    return ResolveAndValidateSettings(
        *streaming_resources, settings,
        set_embedding_metadata ? &embedding_metadata : nullptr);
  };

  ABSL_RETURN_IF_ERROR(settings.Validate());

  for (;;) {
    ABSL_ASSIGN_OR_RETURN(auto section, loader.GetNextSection());
    if (!section.has_value()) {
      ABSL_LOG(INFO) << "No more sections to process.";
      break;
    }

    const schema::SectionObject* section_metadata = section->section;
    switch (section_metadata->data_type()) {
      case schema::AnySectionDataType_NONE:
      case schema::AnySectionDataType_GenericBinaryData:
      case schema::AnySectionDataType_Deprecated:
        ABSL_LOG(INFO) << "Skipping non-essential section: "
                       << section_metadata->data_type();
        break;
      case schema::AnySectionDataType_EmbeddingMetadataProto: {
        ABSL_LOG(INFO)
            << "Processing section data type: EmbeddingMetadataProto";
        std::vector<char> buffer(section_metadata->end_offset() -
                                 section_metadata->begin_offset());
        ABSL_RETURN_IF_ERROR(section->data_stream->ReadAndDiscard(
            buffer.data(), 0, buffer.size()));
        if (!embedding_metadata.ParseFromString(
                absl::string_view(buffer.data(), buffer.size()))) {
          return absl::InternalError("Failed to parse EmbeddingMetadataProto");
        }
        streaming_resources->SetEmbeddingMetadata(embedding_metadata);
        set_embedding_metadata = true;
        ABSL_RETURN_IF_ERROR(resolve_and_validate_settings());
        ABSL_LOG(INFO) << "EmbeddingMetadataProto processed.";
        break;
      }
      case schema::AnySectionDataType_SP_Tokenizer: {
        ABSL_LOG(INFO) << "Processing section data type: SP_Tokenizer";
        if (benchmark_info.has_value()) {
          ABSL_RETURN_IF_ERROR(benchmark_info->TimeInitPhaseStart(
              BenchmarkInfo::InitPhase::kTokenizer));
        }
        std::vector<char> buffer(section_metadata->end_offset() -
                                 section_metadata->begin_offset());
        ABSL_RETURN_IF_ERROR(section->data_stream->ReadAndDiscard(
            buffer.data(), 0, buffer.size()));
#ifdef ENABLE_SENTENCEPIECE_TOKENIZER
        ABSL_ASSIGN_OR_RETURN(
            tokenizer, SentencePieceTokenizer::CreateFromBuffer(
                           absl::string_view(buffer.data(), buffer.size())));
        ABSL_LOG(INFO) << "SentencePieceTokenizer created.";
#else
        return absl::UnimplementedError(
            "SentencePieceTokenizer is not enabled in build.");
#endif  // ENABLE_SENTENCEPIECE_TOKENIZER
        if (benchmark_info.has_value()) {
          ABSL_RETURN_IF_ERROR(benchmark_info->TimeInitPhaseEnd(
              BenchmarkInfo::InitPhase::kTokenizer));
        }
        break;
      }
      case schema::AnySectionDataType_HF_Tokenizer_Zlib: {
        ABSL_LOG(INFO) << "Processing section data type: HF_Tokenizer_Zlib";
        if (benchmark_info.has_value()) {
          ABSL_RETURN_IF_ERROR(benchmark_info->TimeInitPhaseStart(
              BenchmarkInfo::InitPhase::kTokenizer));
        }
        std::vector<uint8_t> compressed_buffer(
            section_metadata->end_offset() - section_metadata->begin_offset());
        ABSL_RETURN_IF_ERROR(section->data_stream->ReadAndDiscard(
            reinterpret_cast<char*>(compressed_buffer.data()), 0,
            compressed_buffer.size()));

        std::vector<uint8_t> decompressed_buffer;
        ABSL_RETURN_IF_ERROR(schema::DecompressData(compressed_buffer.data(),
                                                    compressed_buffer.size(),
                                                    &decompressed_buffer));

#ifdef ENABLE_HUGGINGFACE_TOKENIZER
        std::string json_data(
            reinterpret_cast<const char*>(decompressed_buffer.data()),
            decompressed_buffer.size());
        ABSL_ASSIGN_OR_RETURN(tokenizer,
                              HuggingFaceTokenizer::CreateFromJson(json_data));
        ABSL_LOG(INFO) << "HuggingFaceTokenizer created.";
#else
        return absl::UnimplementedError(
            "HuggingFaceTokenizer is not enabled in build.");
#endif  // ENABLE_HUGGINGFACE_TOKENIZER
        if (benchmark_info.has_value()) {
          ABSL_RETURN_IF_ERROR(benchmark_info->TimeInitPhaseEnd(
              BenchmarkInfo::InitPhase::kTokenizer));
        }
        break;
      }
      case schema::AnySectionDataType_TFLiteModel: {
        if (!section->buffer_key.model_type.has_value()) {
          return absl::InvalidArgumentError(
              "Model type is not set for TFLiteModel section.");
        }
        const std::string& model_type_str = *section->buffer_key.model_type;
        const proto::EmbeddingMetadata::TfLiteModelType model_type =
            ParseEmbeddingModelType(model_type_str);
        ABSL_LOG(INFO) << "Caching model from stream for type: "
                       << model_type_str;
        std::vector<char> buffer(section_metadata->end_offset() -
                                 section_metadata->begin_offset());
        ABSL_RETURN_IF_ERROR(section->data_stream->ReadAndDiscard(
            buffer.data(), 0, buffer.size()));
        streaming_resources->SetModelBuffer(model_type_str, std::move(buffer));
        if (model_type == proto::EmbeddingMetadata::TF_LITE_TEXT_ENCODER &&
            owned_env == nullptr) {
          ABSL_ASSIGN_OR_RETURN(
              auto temp_owned_env,
              CreateEnvironment(settings, streaming_resources.get()));
          owned_env =
              std::make_unique<OwnedEnvironment>(std::move(temp_owned_env));
        }
        break;
      }
      case schema::AnySectionDataType_TFLiteWeights: {
        if (!section->buffer_key.model_type.has_value()) {
          return absl::InvalidArgumentError(
              "Model type is not set for TFLiteWeights section.");
        }
        const std::string& model_type_str = *section->buffer_key.model_type;
        const proto::EmbeddingMetadata::TfLiteModelType model_type =
            ParseEmbeddingModelType(model_type_str);
        if (model_type ==
            proto::EmbeddingMetadata::TF_LITE_PER_LAYER_EMBEDDER) {
          size_t size =
              section_metadata->end_offset() - section_metadata->begin_offset();
          ABSL_RETURN_IF_ERROR(streaming_resources->SetWeightsFromStream(
              model_type, *section->data_stream, size));
        } else if (model_type == proto::EmbeddingMetadata::TF_LITE_EMBEDDER) {
          size_t size =
              section_metadata->end_offset() - section_metadata->begin_offset();
          ABSL_LOG(INFO) << "Reading embedder weights (" << size
                         << " bytes) into host memory...";
          ABSL_RETURN_IF_ERROR(streaming_resources->SetWeightsFromStream(
              model_type, *section->data_stream, size));
          ABSL_LOG(INFO) << "Embedder weights read.";
          if (owned_env == nullptr) {
            ABSL_ASSIGN_OR_RETURN(
                auto temp_owned_env,
                CreateEnvironment(settings, streaming_resources.get()));
            owned_env =
                std::make_unique<OwnedEnvironment>(std::move(temp_owned_env));
          }
          if (streaming_resources
                  ->GetTFLiteModel(proto::EmbeddingMetadata::TF_LITE_EMBEDDER)
                  .ok()) {
            ABSL_LOG(INFO) << "Compiling embedding_lookup on CPU...";
            ABSL_RETURN_IF_ERROR(InitializeEmbeddingLookups(
                owned_env->env, *streaming_resources, embedding_lookup,
                per_layer_embedding_lookup));
            ABSL_LOG(INFO) << "embedding_lookup compiled on CPU.";
          }
        } else if (model_type ==
                   proto::EmbeddingMetadata::TF_LITE_TEXT_ENCODER) {
          // Last chance to resolve settings: the backend decides how the
          // weights are handed to the compiler, compiling below freezes them,
          // and EmbeddingExecutor has no UpdateExecutorSettings.
          ABSL_RETURN_IF_ERROR(resolve_and_validate_settings());
          if (settings.GetMainExecutorSettings().GetBackend() == Backend::CPU) {
            // The CPU backend restores external weights from host memory and
            // cannot consume a weights stream, so read them in here.
            const size_t size = section_metadata->end_offset() -
                                section_metadata->begin_offset();
            ABSL_LOG(INFO) << "Reading text encoder weights (" << size
                           << " bytes) into host memory...";
            ABSL_RETURN_IF_ERROR(streaming_resources->SetWeightsFromStream(
                model_type, *section->data_stream, size));
            ABSL_LOG(INFO) << "Text encoder weights read.";
          } else {
            text_encoder_weights_stream = std::move(section->data_stream);
          }
          if (owned_env == nullptr) {
            ABSL_ASSIGN_OR_RETURN(
                auto temp_owned_env,
                CreateEnvironment(settings, streaming_resources.get()));
            owned_env =
                std::make_unique<OwnedEnvironment>(std::move(temp_owned_env));
          }
          if (streaming_resources
                  ->GetTFLiteModel(
                      proto::EmbeddingMetadata::TF_LITE_TEXT_ENCODER)
                  .ok()) {
            ABSL_LOG(INFO) << "Compiling text_encoder on stream...";
            ABSL_ASSIGN_OR_RETURN(selected_text_signatures_info,
                                  SetTextEncoderSignaturesFromSettings(
                                      *streaming_resources, settings));
            ABSL_ASSIGN_OR_RETURN(
                compiled_text_encoder_info,
                EmbeddingLiteRtCompiledModelExecutor::CompileTextEncoder(
                    settings.GetMainExecutorSettings(), owned_env->env,
                    *streaming_resources,
                    std::move(text_encoder_weights_stream)));
            ABSL_LOG(INFO) << "text_encoder compiled.";
          }
        } else if (model_type ==
                       proto::EmbeddingMetadata::TF_LITE_VISION_ENCODER ||
                   model_type ==
                       proto::EmbeddingMetadata::TF_LITE_VISION_ADAPTER ||
                   model_type ==
                       proto::EmbeddingMetadata::TF_LITE_AUDIO_ENCODER_HW ||
                   model_type ==
                       proto::EmbeddingMetadata::TF_LITE_AUDIO_ADAPTER) {
          // Vision and audio weights are always stored in host memory before
          // being loaded, even when their encoder runs on GPU, due to an issue
          // with streaming float32 weights.
          const size_t size =
              section_metadata->end_offset() - section_metadata->begin_offset();
          ABSL_LOG(INFO) << "Reading weights (" << size
                         << " bytes) for model type "
                         << proto::EmbeddingMetadata::TfLiteModelType_Name(
                                model_type)
                         << " into host memory...";
          ABSL_RETURN_IF_ERROR(streaming_resources->SetWeightsFromStream(
              model_type, *section->data_stream, size));
          ABSL_LOG(INFO) << "Weights read.";
        } else {
          // No other model is compiled from streamed weights. The section is
          // discarded when its stream is dropped.
          ABSL_LOG(INFO) << "Skipping TFLiteWeights section for model type: "
                         << model_type_str;
        }
        break;
      }
      default:
        ABSL_LOG(WARNING) << "Unhandled section data type: "
                          << section_metadata->data_type();
        break;
    }
  }

  // Covers bundles that never hit a resolution point above, e.g. ones with no
  // metadata section.
  ABSL_RETURN_IF_ERROR(resolve_and_validate_settings());

  if (tokenizer == nullptr) {
    return absl::InvalidArgumentError("Tokenizer cannot be null.");
  }

  if (owned_env == nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        auto temp_owned_env,
        CreateEnvironment(settings, streaming_resources.get()));
    owned_env = std::make_unique<OwnedEnvironment>(std::move(temp_owned_env));
  }

  if (embedding_lookup == nullptr) {
    ABSL_RETURN_IF_ERROR(InitializeEmbeddingLookups(
        owned_env->env, *streaming_resources, embedding_lookup,
        per_layer_embedding_lookup));
  }

  if (!compiled_text_encoder_info.has_value()) {
    if (!selected_text_signatures_info.has_value()) {
      ABSL_ASSIGN_OR_RETURN(
          selected_text_signatures_info,
          SetTextEncoderSignaturesFromSettings(*streaming_resources, settings));
    }
    ABSL_ASSIGN_OR_RETURN(
        compiled_text_encoder_info,
        EmbeddingLiteRtCompiledModelExecutor::CompileTextEncoder(
            settings.GetMainExecutorSettings(), owned_env->env,
            *streaming_resources, std::move(text_encoder_weights_stream)));
  }

  // Default vision_tokens_per_image from metadata if not explicitly set in
  // settings.
  if (settings.GetVisionExecutorSettings().has_value() &&
      !settings.GetVisionTokensPerImage().has_value() &&
      settings.GetEmbeddingMetadata().has_value()) {
    auto vision_tokens_per_image =
        GetVisionTokensPerImageFromMetadata(*settings.GetEmbeddingMetadata());
    if (vision_tokens_per_image.has_value() && *vision_tokens_per_image > 0) {
      settings.SetVisionTokensPerImage(*vision_tokens_per_image);
    }
  }

  // Auto-select vision encoder and adapter signatures if
  // vision_tokens_per_image is set.
  const bool has_vision_encoder =
      streaming_resources
          ->GetTFLiteModel(proto::EmbeddingMetadata::TF_LITE_VISION_ENCODER)
          .ok();
  std::optional<SelectedVisionSignatureInfo> selected_vision_signature_info =
      std::nullopt;
  if (settings.GetVisionTokensPerImage().has_value()) {
    if (!settings.GetVisionExecutorSettings().has_value()) {
      return absl::FailedPreconditionError(
          "Vision executor settings are not configured.");
    }
    const int vision_tokens_per_image = *settings.GetVisionTokensPerImage();
    if (vision_tokens_per_image <= 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("vision_tokens_per_image must be positive, got: ",
                       vision_tokens_per_image));
    }
    LITERT_RETURN_IF_ERROR(
        ResolveMinVisionTokensPerImage(settings, vision_tokens_per_image));

    int pooling_kernel_size = 1;
    if (settings.GetEmbeddingMetadata().has_value() &&
        settings.GetEmbeddingMetadata()->has_embedding_model_type() &&
        settings.GetEmbeddingMetadata()
            ->embedding_model_type()
            .has_embedding_gemma_v2()) {
      const auto& gemma_v2 = settings.GetEmbeddingMetadata()
                                 ->embedding_model_type()
                                 .embedding_gemma_v2();
      pooling_kernel_size = gemma_v2.pooling_kernel_size() > 0
                                ? gemma_v2.pooling_kernel_size()
                                : 3;
    }

    const int patch_num_shrink_factor =
        pooling_kernel_size * pooling_kernel_size;
    const int max_num_patches =
        vision_tokens_per_image * patch_num_shrink_factor;

    if (!settings.GetEmbeddingMetadata().has_value()) {
      settings.GetMutableEmbeddingMetadata() = proto::EmbeddingMetadata();
    }
    settings.GetMutableEmbeddingMetadata()
        .mutable_embedding_model_type()
        ->mutable_embedding_gemma_v2()
        ->set_max_num_patches(max_num_patches);
    if (pooling_kernel_size > 1) {
      settings.GetMutableEmbeddingMetadata()
          .mutable_embedding_model_type()
          ->mutable_embedding_gemma_v2()
          ->set_pooling_kernel_size(pooling_kernel_size);
    }

    if (has_vision_encoder) {
      LITERT_ASSIGN_OR_RETURN(
          selected_vision_signature_info,
          SelectAndApplyVisionSignatures(
              *streaming_resources, vision_tokens_per_image,
              settings.GetMinVisionTokensPerImage(), max_num_patches,
              *settings.GetMutableVisionExecutorSettings()));
    } else {
      // The value may come from the model metadata rather than the caller, so
      // a text-only model must still be usable.
      ABSL_LOG(WARNING) << "vision_tokens_per_image is set, but the model does "
                           "not contain a vision encoder. Image inputs will "
                           "not be supported.";
    }
  }

  SpecialTokens special_tokens;
  std::optional<::litert::support::ImagePreprocessParameter>
      image_preprocess_parameter = std::nullopt;
  std::unique_ptr<::litert::support::AudioPreprocessor> audio_preprocessor =
      nullptr;
  if (settings.GetEmbeddingMetadata().has_value()) {
    if (tokenizer != nullptr) {
      LITERT_ASSIGN_OR_RETURN(
          special_tokens,
          ExtractSpecialTokens(*settings.GetEmbeddingMetadata(), *tokenizer));
    }
    image_preprocess_parameter =
        ExtractImagePreprocessParameter(*settings.GetEmbeddingMetadata());
    LITERT_ASSIGN_OR_RETURN(
        audio_preprocessor,
        ExtractAudioPreprocessor(*settings.GetEmbeddingMetadata()));
  }

  if (benchmark_info.has_value()) {
    ABSL_RETURN_IF_ERROR(benchmark_info->TimeInitPhaseStart(
        BenchmarkInfo::InitPhase::kExecutor));
  }

  // Initialize the vision executor.
  std::unique_ptr<VisionExecutor> vision_executor = nullptr;
  if (has_vision_encoder && settings.GetVisionExecutorSettings().has_value()) {
    if (owned_env == nullptr) {
      ABSL_ASSIGN_OR_RETURN(
          auto temp_owned_env,
          CreateEnvironment(settings, streaming_resources.get()));
      owned_env = std::make_unique<OwnedEnvironment>(std::move(temp_owned_env));
    }
    LITERT_ASSIGN_OR_RETURN(vision_executor,
                            VisionLiteRtCompiledModelExecutor::Create(
                                *settings.GetVisionExecutorSettings(),
                                owned_env->env, *streaming_resources));
    // We only need to keep the weights in CPU memory when running on CPU.
    if (settings.GetVisionExecutorSettings()->GetBackend() != Backend::CPU) {
      streaming_resources->ReleaseWeights(
          proto::EmbeddingMetadata::TF_LITE_VISION_ENCODER);
      // Don't clear the vision adapter. It always runs on CPU.
      ABSL_LOG(INFO) << "Released host memory for vision encoder weights.";
    }
  }

  // Initialize the audio executor.
  std::unique_ptr<AudioExecutor> audio_executor = nullptr;
  if ((streaming_resources
           ->GetTFLiteModel(proto::EmbeddingMetadata::TF_LITE_AUDIO_ENCODER_HW)
           .ok()) &&
      settings.GetAudioExecutorSettings().has_value()) {
    if (owned_env == nullptr) {
      ABSL_ASSIGN_OR_RETURN(
          auto temp_owned_env,
          CreateEnvironment(settings, streaming_resources.get()));
      owned_env = std::make_unique<OwnedEnvironment>(std::move(temp_owned_env));
    }
    LITERT_ASSIGN_OR_RETURN(audio_executor,
                            AudioLiteRtCompiledModelExecutor::Create(
                                *settings.GetAudioExecutorSettings(),
                                owned_env->env, *streaming_resources));
    // Same as vision encoder above, we only need to keep the weights in CPU
    // memory when running on CPU.
    if (settings.GetAudioExecutorSettings()->GetBackend() != Backend::CPU) {
      streaming_resources->ReleaseWeights(
          proto::EmbeddingMetadata::TF_LITE_AUDIO_ENCODER_HW);
      // Don't clear the audio adapter. It always runs on CPU.
      ABSL_LOG(INFO) << "Released host memory for audio encoder weights.";
    }
  }

  special_tokens.has_end_of_vision_model =
      streaming_resources
          ->GetTFLiteModel(proto::EmbeddingMetadata::TF_LITE_END_OF_VISION)
          .ok();
  special_tokens.has_end_of_audio_model =
      streaming_resources
          ->GetTFLiteModel(proto::EmbeddingMetadata::TF_LITE_END_OF_AUDIO)
          .ok();

  std::unique_ptr<::litert::support::ImagePreprocessor> image_preprocessor =
      nullptr;
  if (image_preprocess_parameter.has_value()) {
    image_preprocessor = ::litert::support::ImagePreprocessor::Create();
  }

  LITERT_ASSIGN_OR_RETURN(
      auto embedding_executor,
      EmbeddingLiteRtCompiledModelExecutor::Create(
          std::move(settings.GetMutableMainExecutorSettings()), owned_env->env,
          std::move(streaming_resources), std::move(embedding_lookup),
          std::move(per_layer_embedding_lookup),
          std::move(*compiled_text_encoder_info)));

  if (benchmark_info.has_value()) {
    ABSL_RETURN_IF_ERROR(
        benchmark_info->TimeInitPhaseEnd(BenchmarkInfo::InitPhase::kExecutor));
    ABSL_RETURN_IF_ERROR(
        benchmark_info->TimeInitPhaseEnd(BenchmarkInfo::InitPhase::kTotal));
  }

  return std::make_unique<EmbeddingEngineImpl>(
      std::move(owned_env), std::move(tokenizer), std::move(embedding_executor),
      std::move(vision_executor), std::move(audio_executor),
      std::move(benchmark_info), std::move(special_tokens),
      std::move(image_preprocessor), std::move(image_preprocess_parameter),
      std::move(audio_preprocessor), settings.GetEmbeddingMetadata(),
      std::move(selected_text_signatures_info),
      std::move(selected_vision_signature_info));
}

// static
absl::StatusOr<std::unique_ptr<EmbeddingEngine>> EmbeddingEngineImpl::Create(
    EmbeddingEngineSettings settings) {
  const auto& model_assets =
      settings.GetMainExecutorSettings().GetModelAssets();
  if (model_assets.GetDataStream().ok()) {
    return CreateStreamingWeights(std::move(settings));
  }
  const bool enable_file_backed_model_loading =
      settings.GetMainExecutorSettings().GetBackend() == Backend::NPU;

  // Build model resources.
  LITERT_ASSIGN_OR_RETURN(auto resources,
                          BuildLiteRtCompiledModelResources(
                              model_assets, enable_file_backed_model_loading));

  if (resources == nullptr) {
    return absl::InvalidArgumentError("ModelResources cannot be null.");
  }

  // Initialize BenchmarkInfo if benchmarking is enabled.
  std::optional<BenchmarkInfo> benchmark_info = std::nullopt;
  if (settings.IsBenchmarkEnabled()) {
    benchmark_info = BenchmarkInfo(*settings.GetBenchmarkParams());
    ABSL_RETURN_IF_ERROR(
        benchmark_info->TimeInitPhaseStart(BenchmarkInfo::InitPhase::kTotal));
  }
  const bool benchmark_enabled = benchmark_info.has_value();

  // Load the tokenizer on a separate thread while the LiteRT environment and
  // the executors are created. Loading the tokenizer is CPU-only work that
  // does not depend on them. The task only borrows the model resources (whose
  // tokenizer sections are read through the thread-safe LitertLmLoader) and
  // `tokenizer_duration`. The Create() overload below, which takes ownership of
  // the resources, always waits for the task before returning, and
  // `tokenizer_duration` is declared before `tokenizer_future`, whose
  // destructor joins the thread, so both outlive the task.
  absl::Duration tokenizer_duration = absl::ZeroDuration();
  auto create_tokenizer = [resources_ptr = resources.get(),
                           &tokenizer_duration]()
      -> absl::StatusOr<std::unique_ptr<::litert::support::Tokenizer>> {
    const absl::Time start_time = absl::Now();
    LITERT_ASSIGN_OR_RETURN(auto tokenizer, resources_ptr->GetTokenizer());
    tokenizer_duration = absl::Now() - start_time;
    if (tokenizer == nullptr) {
      return absl::InvalidArgumentError("Tokenizer cannot be null.");
    }
    return tokenizer;
  };
#ifdef __EMSCRIPTEN__
  // Threads are not available on web; create the tokenizer when it is needed.
  constexpr std::launch kTokenizerLaunchPolicy = std::launch::deferred;
#else
  constexpr std::launch kTokenizerLaunchPolicy = std::launch::async;
#endif  // __EMSCRIPTEN__
  std::future<absl::StatusOr<std::unique_ptr<::litert::support::Tokenizer>>>
      tokenizer_future = std::async(kTokenizerLaunchPolicy, create_tokenizer);

  // Create LiteRT environment.
  std::unique_ptr<OwnedEnvironment> owned_env;
  {
    LITERT_ASSIGN_OR_RETURN(auto env,
                            CreateEnvironment(settings, resources.get()));
    owned_env = std::make_unique<OwnedEnvironment>(std::move(env));
  }

  LITERT_ASSIGN_OR_RETURN(
      std::unique_ptr<EmbeddingEngine> engine,
      Create(std::move(resources), std::move(owned_env),
             std::move(tokenizer_future), std::move(settings),
             std::move(benchmark_info)));
  // The tokenizer future has been consumed, so `tokenizer_duration` is set.
  if (benchmark_enabled) {
    ABSL_RETURN_IF_ERROR(engine->GetMutableBenchmarkInfo()->InitPhaseRecord(
        BenchmarkInfo::InitPhase::kTokenizer, tokenizer_duration));
  }
  return engine;
}

EmbeddingEngineImpl::EmbeddingEngineImpl(
    std::unique_ptr<OwnedEnvironment> env,
    std::unique_ptr<::litert::support::Tokenizer> tokenizer,
    std::unique_ptr<EmbeddingExecutorBase> embedding_executor,
    std::unique_ptr<VisionExecutor> vision_executor,
    std::unique_ptr<AudioExecutor> audio_executor,
    std::optional<BenchmarkInfo> benchmark_info, SpecialTokens special_tokens,
    std::unique_ptr<::litert::support::ImagePreprocessor> image_preprocessor,
    std::optional<::litert::support::ImagePreprocessParameter>
        image_preprocess_parameter,
    std::unique_ptr<::litert::support::AudioPreprocessor> audio_preprocessor,
    std::optional<proto::EmbeddingMetadata> metadata,
    std::optional<SelectedTextSignaturesInfo> selected_text_signatures_info,
    std::optional<SelectedVisionSignatureInfo> selected_vision_signature_info,
    std::optional<LazyMultimodalLoadingConfig> lazy_multimodal_loading_config)
    : env_(std::move(env)),
      tokenizer_(std::move(tokenizer)),
      embedding_executor_(std::move(embedding_executor)),
      vision_executor_(std::move(vision_executor)),
      audio_executor_(std::move(audio_executor)),
      benchmark_info_(std::move(benchmark_info)),
      special_tokens_(std::move(special_tokens)),
      image_preprocessor_(std::move(image_preprocessor)),
      image_preprocess_parameter_(std::move(image_preprocess_parameter)),
      audio_preprocessor_(std::move(audio_preprocessor)),
      metadata_(std::move(metadata)),
      selected_text_signatures_info_(std::move(selected_text_signatures_info)),
      selected_vision_signature_info_(
          std::move(selected_vision_signature_info)),
      lazy_multimodal_loading_config_(
          std::move(lazy_multimodal_loading_config)) {}

absl::Status EmbeddingEngineImpl::EnsureVisionExecutorLoaded() {
  if (vision_executor_ != nullptr) {
    return absl::OkStatus();
  }
  if (!lazy_multimodal_loading_config_.has_value() ||
      lazy_multimodal_loading_config_->resources == nullptr ||
      !lazy_multimodal_loading_config_->vision_executor_settings.has_value()) {
    return absl::FailedPreconditionError(
        "Vision executor is not available for image input.");
  }
  LazyMultimodalLoadingConfig& config = *lazy_multimodal_loading_config_;
  ModelResources& resources = *config.resources;
  if (!resources
           .GetTFLiteModel(proto::EmbeddingMetadata::TF_LITE_VISION_ENCODER)
           .ok()) {
    return absl::FailedPreconditionError(
        "Vision executor is not available for image input: the model does not "
        "contain a vision encoder.");
  }

  ABSL_LOG(INFO) << "Loading the vision encoder on first image input.";
  if (config.vision_tokens_per_image.has_value() &&
      !selected_vision_signature_info_.has_value()) {
    LITERT_ASSIGN_OR_RETURN(
        selected_vision_signature_info_,
        SelectAndApplyVisionSignatures(
            resources, *config.vision_tokens_per_image,
            config.min_vision_tokens_per_image, config.vision_max_num_patches,
            *config.vision_executor_settings));
  }
  LITERT_ASSIGN_OR_RETURN(
      vision_executor_,
      VisionLiteRtCompiledModelExecutor::Create(
          *config.vision_executor_settings, env_->env, config.resources));
  if (benchmark_info_.has_value()) {
    // Profiling of this request was started before the executor existed.
    ABSL_RETURN_IF_ERROR(vision_executor_->StartProfiling());
  }
  return absl::OkStatus();
}

absl::Status EmbeddingEngineImpl::EnsureAudioExecutorLoaded() {
  if (audio_executor_ != nullptr) {
    return absl::OkStatus();
  }
  if (!lazy_multimodal_loading_config_.has_value() ||
      lazy_multimodal_loading_config_->resources == nullptr ||
      !lazy_multimodal_loading_config_->audio_executor_settings.has_value()) {
    return absl::FailedPreconditionError(
        "Audio executor is not available for audio input.");
  }
  LazyMultimodalLoadingConfig& config = *lazy_multimodal_loading_config_;
  ModelResources& resources = *config.resources;
  if (!resources
           .GetTFLiteModel(proto::EmbeddingMetadata::TF_LITE_AUDIO_ENCODER_HW)
           .ok()) {
    return absl::FailedPreconditionError(
        "Audio executor is not available for audio input: the model does not "
        "contain an audio encoder.");
  }

  ABSL_LOG(INFO) << "Loading the audio encoder on first audio input.";
  LITERT_ASSIGN_OR_RETURN(
      audio_executor_,
      AudioLiteRtCompiledModelExecutor::Create(*config.audio_executor_settings,
                                               env_->env, config.resources));
  if (benchmark_info_.has_value()) {
    // Profiling of this request was started before the executor existed.
    ABSL_RETURN_IF_ERROR(audio_executor_->StartProfiling());
  }
  return absl::OkStatus();
}

absl::Status EmbeddingEngineImpl::UnloadVisionEncoder() {
  if (!lazy_multimodal_loading_config_.has_value() ||
      !lazy_multimodal_loading_config_->vision_executor_settings.has_value()) {
    return absl::FailedPreconditionError(
        "Unloading the vision encoder requires lazy loading of the multimodal "
        "encoders (EmbeddingEngineSettings::SetLazyLoadMultimodalEncoders) "
        "and a configured vision modality, so that the encoder can be "
        "reloaded on the next image input.");
  }
  if (vision_executor_ != nullptr) {
    ABSL_LOG(INFO) << "Unloading the vision encoder.";
    vision_executor_.reset();
  }
  return absl::OkStatus();
}

absl::Status EmbeddingEngineImpl::UnloadAudioEncoder() {
  if (!lazy_multimodal_loading_config_.has_value() ||
      !lazy_multimodal_loading_config_->audio_executor_settings.has_value()) {
    return absl::FailedPreconditionError(
        "Unloading the audio encoder requires lazy loading of the multimodal "
        "encoders (EmbeddingEngineSettings::SetLazyLoadMultimodalEncoders) "
        "and a configured audio modality, so that the encoder can be "
        "reloaded on the next audio input.");
  }
  if (audio_executor_ != nullptr) {
    ABSL_LOG(INFO) << "Unloading the audio encoder.";
    audio_executor_.reset();
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<InputData>> EmbeddingEngineImpl::InsertSpecialTokens(
    const std::vector<InputData>& contents) const {
  std::vector<InputData> new_contents;
  if (!special_tokens_.bos_token_ids.empty()) {
    LITERT_ASSIGN_OR_RETURN(auto bos_tensor,
                            litert::support::Tokenizer::TokenIdsToTensorBuffer(
                                special_tokens_.bos_token_ids));
    new_contents.push_back(InputText(std::move(bos_tensor)));
  }
  for (const auto& item : contents) {
    if (const auto* input_image = std::get_if<InputImage>(&item)) {
      if (!special_tokens_.start_of_image_token_ids.empty()) {
        LITERT_ASSIGN_OR_RETURN(
            auto start_tensor,
            litert::support::Tokenizer::TokenIdsToTensorBuffer(
                special_tokens_.start_of_image_token_ids));
        new_contents.push_back(InputText(std::move(start_tensor)));
      }
      LITERT_ASSIGN_OR_RETURN(auto image_copy, input_image->CreateCopy());
      new_contents.push_back(std::move(image_copy));
      if (special_tokens_.has_end_of_vision_model) {
        new_contents.push_back(InputImageEnd());
      } else if (!special_tokens_.end_of_image_token_ids.empty()) {
        LITERT_ASSIGN_OR_RETURN(
            auto end_tensor, litert::support::Tokenizer::TokenIdsToTensorBuffer(
                                 special_tokens_.end_of_image_token_ids));
        new_contents.push_back(InputText(std::move(end_tensor)));
      }
    } else if (const auto* input_audio = std::get_if<InputAudio>(&item)) {
      if (!special_tokens_.start_of_audio_token_ids.empty()) {
        LITERT_ASSIGN_OR_RETURN(
            auto start_tensor,
            litert::support::Tokenizer::TokenIdsToTensorBuffer(
                special_tokens_.start_of_audio_token_ids));
        new_contents.push_back(InputText(std::move(start_tensor)));
      }
      LITERT_ASSIGN_OR_RETURN(auto audio_copy, input_audio->CreateCopy());
      new_contents.push_back(std::move(audio_copy));
      if (special_tokens_.has_end_of_audio_model) {
        new_contents.push_back(InputAudioEnd());
      } else if (!special_tokens_.end_of_audio_token_ids.empty()) {
        LITERT_ASSIGN_OR_RETURN(
            auto end_tensor, litert::support::Tokenizer::TokenIdsToTensorBuffer(
                                 special_tokens_.end_of_audio_token_ids));
        new_contents.push_back(InputText(std::move(end_tensor)));
      }
    } else {
      LITERT_ASSIGN_OR_RETURN(auto item_copy, CreateInputDataCopy(item));
      new_contents.push_back(std::move(item_copy));
    }
  }
  if (!special_tokens_.eos_token_ids.empty()) {
    LITERT_ASSIGN_OR_RETURN(auto eos_tensor,
                            litert::support::Tokenizer::TokenIdsToTensorBuffer(
                                special_tokens_.eos_token_ids));
    new_contents.push_back(InputText(std::move(eos_tensor)));
  }
  return new_contents;
}

absl::StatusOr<ExecutorInputs> EmbeddingEngineImpl::ProcessAndCombineContents(
    const std::vector<InputData>& contents, const EmbeddingOptions& options) {
  if (options.vision_tokens_per_image.has_value() &&
      *options.vision_tokens_per_image <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("vision_tokens_per_image must be positive, got: ",
                     *options.vision_tokens_per_image));
  }

  std::vector<int> combined_token_ids;
  std::vector<ExecutorVisionData> all_image_data;
  std::vector<ExecutorAudioData> all_audio_data;

  for (const auto& content : contents) {
    if (const auto* input_text = std::get_if<InputText>(&content)) {
      if (input_text->IsTensorBuffer()) {
        LITERT_ASSIGN_OR_RETURN(const auto* token_ids,
                                input_text->GetPreprocessedTextTensor());
        if (token_ids == nullptr) {
          return absl::InvalidArgumentError("Token IDs is null in contents.");
        }
        LITERT_ASSIGN_OR_RETURN(auto ids_buffer_span,
                                ReferTensorBufferAsSpan<int>(*token_ids));
        combined_token_ids.insert(combined_token_ids.end(),
                                  ids_buffer_span.begin(),
                                  ids_buffer_span.end());
      } else {
        if (tokenizer_ == nullptr) {
          return absl::InvalidArgumentError(
              "Raw text input requires a tokenizer, but no tokenizer was "
              "provided.");
        }
        if (benchmark_info_.has_value()) {
          ABSL_RETURN_IF_ERROR(benchmark_info_->TimeTextToTokenIdsStart());
        }
        LITERT_ASSIGN_OR_RETURN(auto raw_text, input_text->GetRawTextString());
        LITERT_ASSIGN_OR_RETURN(auto token_ids,
                                tokenizer_->TextToTokenIds(raw_text));
        if (benchmark_info_.has_value() &&
            benchmark_info_->GetBenchmarkParams().num_prefill_tokens() > 0) {
          token_ids.resize(
              benchmark_info_->GetBenchmarkParams().num_prefill_tokens());
        }
        combined_token_ids.insert(combined_token_ids.end(), token_ids.begin(),
                                  token_ids.end());
        if (benchmark_info_.has_value()) {
          ABSL_RETURN_IF_ERROR(
              benchmark_info_->TimeTextToTokenIdsEnd(token_ids.size()));
        }
      }
    } else if (const auto* input_image = std::get_if<InputImage>(&content)) {
      // Compiles the vision encoder here if it is loaded lazily.
      ABSL_RETURN_IF_ERROR(EnsureVisionExecutorLoaded());
      ExecutorVisionData single_image_data;
      if (input_image->IsTensorBuffer()) {
        LITERT_ASSIGN_OR_RETURN(auto tensor_buffer,
                                input_image->GetPreprocessedImageTensor());
        if (benchmark_info_.has_value()) {
          ABSL_RETURN_IF_ERROR(
              benchmark_info_->TimeMarkDelta(std::string(kMarkVisionExecutor)));
        }
        LITERT_ASSIGN_OR_RETURN(single_image_data,
                                vision_executor_->Encode(*tensor_buffer));
        if (benchmark_info_.has_value()) {
          ABSL_RETURN_IF_ERROR(
              benchmark_info_->TimeMarkDelta(std::string(kMarkVisionExecutor)));
        }
      } else if (input_image->IsTensorBufferMap()) {
        LITERT_ASSIGN_OR_RETURN(auto tensor_buffer_map,
                                input_image->GetPreprocessedImageTensorMap());
        if (benchmark_info_.has_value()) {
          ABSL_RETURN_IF_ERROR(
              benchmark_info_->TimeMarkDelta(std::string(kMarkVisionExecutor)));
        }
        LITERT_ASSIGN_OR_RETURN(single_image_data,
                                vision_executor_->Encode(*tensor_buffer_map));
        if (benchmark_info_.has_value()) {
          ABSL_RETURN_IF_ERROR(
              benchmark_info_->TimeMarkDelta(std::string(kMarkVisionExecutor)));
        }
      } else {
        if (image_preprocessor_ == nullptr) {
          return absl::FailedPreconditionError(
              "Image preprocessor is not available for raw image input.");
        }
        if (!image_preprocess_parameter_.has_value()) {
          return absl::FailedPreconditionError(
              "Image preprocess parameter is not available for raw image "
              "input.");
        }
        ::litert::support::ImagePreprocessParameter
            per_call_image_preprocess_parameter = *image_preprocess_parameter_;
        if (options.vision_tokens_per_image.has_value() &&
            per_call_image_preprocess_parameter.GetPatchifyConfig()
                .has_value()) {
          auto patchify_config =
              *per_call_image_preprocess_parameter.GetPatchifyConfig();
          const int pooling_kernel_size =
              std::max(patchify_config.pooling_kernel_size, 1);
          const int patches_per_vision_token =
              pooling_kernel_size * pooling_kernel_size;
          patchify_config.max_num_patches =
              *options.vision_tokens_per_image * patches_per_vision_token;
          per_call_image_preprocess_parameter.SetPatchifyConfig(
              patchify_config);
        }
        if (benchmark_info_.has_value()) {
          ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta(
              std::string(kMarkImagePreprocessor)));
        }
        LITERT_ASSIGN_OR_RETURN(
            auto preprocessed_image,
            image_preprocessor_->Preprocess(
                *input_image, per_call_image_preprocess_parameter));
        if (benchmark_info_.has_value()) {
          ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta(
              std::string(kMarkImagePreprocessor)));
        }
        if (preprocessed_image.IsTensorBuffer()) {
          LITERT_ASSIGN_OR_RETURN(
              auto tensor_buffer,
              preprocessed_image.GetPreprocessedImageTensor());
          if (benchmark_info_.has_value()) {
            ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta(
                std::string(kMarkVisionExecutor)));
          }
          LITERT_ASSIGN_OR_RETURN(single_image_data,
                                  vision_executor_->Encode(*tensor_buffer));
          if (benchmark_info_.has_value()) {
            ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta(
                std::string(kMarkVisionExecutor)));
          }
        } else if (preprocessed_image.IsTensorBufferMap()) {
          LITERT_ASSIGN_OR_RETURN(
              auto tensor_buffer_map,
              preprocessed_image.GetPreprocessedImageTensorMap());
          if (benchmark_info_.has_value()) {
            ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta(
                std::string(kMarkVisionExecutor)));
          }
          LITERT_ASSIGN_OR_RETURN(
              single_image_data,
              vision_executor_->Encode(*tensor_buffer_map));
          if (benchmark_info_.has_value()) {
            ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta(
                std::string(kMarkVisionExecutor)));
          }
        } else {
          return absl::InternalError(
              "Failed to get tensor buffer from preprocessed image.");
        }
      }
      LITERT_ASSIGN_OR_RETURN(auto embeddings_ptr,
                              single_image_data.GetEmbeddingsPtr());
      LITERT_ASSIGN_OR_RETURN(const auto& dimensions,
                              TensorBufferDims(*embeddings_ptr));
      const int image_token_num = dimensions.at(dimensions.size() - 2);
      combined_token_ids.insert(combined_token_ids.end(), image_token_num,
                                ExecutorVisionData::kSpecialToken);
      all_image_data.push_back(std::move(single_image_data));
    } else if (std::holds_alternative<InputImageEnd>(content)) {
      combined_token_ids.push_back(ExecutorVisionData::kEndToken);
    } else if (const auto* input_audio = std::get_if<InputAudio>(&content)) {
      // Compiles the audio encoder here if it is loaded lazily.
      ABSL_RETURN_IF_ERROR(EnsureAudioExecutorLoaded());
      const ::litert::TensorBuffer* spectrogram_tensor = nullptr;
      std::optional<InputAudio> preprocessed_audio;
      if (input_audio->IsTensorBuffer()) {
        LITERT_ASSIGN_OR_RETURN(spectrogram_tensor,
                                input_audio->GetPreprocessedAudioTensor());
      } else {
        if (audio_preprocessor_ == nullptr) {
          return absl::FailedPreconditionError(
              "Audio preprocessor is not available for unprocessed audio "
              "input.");
        }
        if (benchmark_info_.has_value()) {
          ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta(
              std::string(kMarkAudioPreprocessor)));
        }
        LITERT_ASSIGN_OR_RETURN(InputAudio temp_audio,
                                audio_preprocessor_->Preprocess(*input_audio));
        if (benchmark_info_.has_value()) {
          ABSL_RETURN_IF_ERROR(benchmark_info_->TimeMarkDelta(
              std::string(kMarkAudioPreprocessor)));
        }
        preprocessed_audio.emplace(std::move(temp_audio));
        LITERT_ASSIGN_OR_RETURN(
            spectrogram_tensor,
            preprocessed_audio->GetPreprocessedAudioTensor());
      }
      if (benchmark_info_.has_value()) {
        ABSL_RETURN_IF_ERROR(
            benchmark_info_->TimeMarkDelta(std::string(kMarkAudioExecutor)));
      }
      LITERT_ASSIGN_OR_RETURN(auto single_audio_data,
                              audio_executor_->Encode(*spectrogram_tensor));
      if (benchmark_info_.has_value()) {
        ABSL_RETURN_IF_ERROR(
            benchmark_info_->TimeMarkDelta(std::string(kMarkAudioExecutor)));
      }
      const int num_audio_tokens = single_audio_data.GetValidTokens();
      if (num_audio_tokens > 0) {
        all_audio_data.push_back(std::move(single_audio_data));
        combined_token_ids.insert(combined_token_ids.end(), num_audio_tokens,
                                  ExecutorAudioData::kSpecialToken);
      }
    } else if (std::holds_alternative<InputAudioEnd>(content)) {
      if (audio_executor_ != nullptr) {
        auto flushed_audio_data = audio_executor_->Flush();
        if (flushed_audio_data.ok()) {
          const int flushed_tokens = flushed_audio_data->GetValidTokens();
          if (flushed_tokens > 0) {
            all_audio_data.push_back(std::move(*flushed_audio_data));
            combined_token_ids.insert(combined_token_ids.end(), flushed_tokens,
                                      ExecutorAudioData::kSpecialToken);
          }
        } else if (!absl::IsUnimplemented(flushed_audio_data.status())) {
          return flushed_audio_data.status();
        }
        // If underlying audio encoder is stateful, (e.g. streaming
        // AudioEncoder), we must reset the state.
        if (audio_preprocessor_ != nullptr) {
          audio_preprocessor_->Reset();
        }
        auto reset_status = audio_executor_->Reset();
        if (!reset_status.ok() && !absl::IsUnimplemented(reset_status)) {
          return reset_status;
        }
      }
      combined_token_ids.push_back(ExecutorAudioData::kEndToken);
    } else {
      return absl::InvalidArgumentError("Unsupported input type in contents.");
    }
  }

  if (combined_token_ids.empty()) {
    return absl::InvalidArgumentError("No token IDs found in contents.");
  }

  std::optional<ExecutorVisionData> combined_image_data = std::nullopt;
  if (!all_image_data.empty()) {
    LITERT_ASSIGN_OR_RETURN(combined_image_data,
                            CombineExecutorVisionData(all_image_data));
  }
  std::optional<ExecutorAudioData> combined_audio_data = std::nullopt;
  if (!all_audio_data.empty()) {
    LITERT_ASSIGN_OR_RETURN(combined_audio_data,
                            CombineExecutorAudioData(all_audio_data));
  }

  if (benchmark_info_.has_value() &&
      benchmark_info_->GetBenchmarkParams().num_prefill_tokens() > 0 &&
      all_image_data.empty() && all_audio_data.empty()) {
    combined_token_ids.resize(
        benchmark_info_->GetBenchmarkParams().num_prefill_tokens());
  }

  LITERT_ASSIGN_OR_RETURN(
      auto token_ids_buffer,
      litert::support::Tokenizer::TokenIdsToTensorBuffer(combined_token_ids));

  return ExecutorInputs(ExecutorTextData(std::move(token_ids_buffer)),
                        std::move(combined_image_data),
                        std::move(combined_audio_data));
}

ComputeEmbeddingOptions EmbeddingEngineImpl::GetComputeEmbeddingOptions(
    const EmbeddingOptions& options) const {
  ComputeEmbeddingOptions compute_options{
      .input_overflow_strategy = options.input_overflow_strategy,
  };
  if (options.insert_special_tokens && !special_tokens_.eos_token_ids.empty()) {
    compute_options.eos_token_ids = special_tokens_.eos_token_ids;
  }
  return compute_options;
}

absl::StatusOr<EmbeddingResponse> EmbeddingEngineImpl::ToEmbeddingResponse(
    EmbeddingOutput embedding_output, const EmbeddingOptions& options) {
  EmbeddingResponse response;
  response.embedding = std::move(embedding_output.embedding);
  response.input_length = embedding_output.input_length;
  response.truncated_length = embedding_output.truncated_length;
  response.num_chunks = embedding_output.num_chunks;

  ABSL_RETURN_IF_ERROR(
      ValidateOutputSize(options.output_size, response.embedding.size()));
  if (options.output_size.has_value()) {
    response.embedding.resize(*options.output_size);
  }

  if (options.normalize) {
    response.embedding = L2Norm(response.embedding);
  }
  return response;
}

absl::StatusOr<EmbeddingResponse> EmbeddingEngineImpl::ComputeEmbeddingInternal(
    const ExecutorInputs& inputs, const EmbeddingOptions& options) {
  LITERT_ASSIGN_OR_RETURN(auto embedding_output,
                          embedding_executor_->ComputeEmbedding(
                              inputs, GetComputeEmbeddingOptions(options)));
  return ToEmbeddingResponse(std::move(embedding_output), options);
}

absl::StatusOr<EmbeddingResponse> EmbeddingEngineImpl::ComputeEmbedding(
    const std::vector<InputData>& contents, const EmbeddingOptions& options) {
  if (benchmark_info_.has_value()) {
    ABSL_RETURN_IF_ERROR(benchmark_info_->TimePrefillTurnStart());
    ABSL_RETURN_IF_ERROR(StartExecutorProfiling());
  }

  const std::vector<InputData>* contents_to_process = &contents;
  std::vector<InputData> expanded_contents;
  if (options.insert_special_tokens) {
    LITERT_ASSIGN_OR_RETURN(expanded_contents, InsertSpecialTokens(contents));
    contents_to_process = &expanded_contents;
  }

  LITERT_ASSIGN_OR_RETURN(
      auto executor_inputs,
      ProcessAndCombineContents(*contents_to_process, options));
  ABSL_ASSIGN_OR_RETURN(auto response,
                        ComputeEmbeddingInternal(executor_inputs, options));

  if (benchmark_info_.has_value()) {
    ABSL_ASSIGN_OR_RETURN(uint64_t num_tokens, GetNumTokens(executor_inputs));
    ABSL_RETURN_IF_ERROR(benchmark_info_->TimePrefillTurnEnd(num_tokens));
    ABSL_RETURN_IF_ERROR(StopExecutorProfiling());
  }

  return response;
}

absl::StatusOr<std::vector<EmbeddingResponse>>
EmbeddingEngineImpl::ComputeEmbeddingBatch(
    const std::vector<std::vector<InputData>>& contents,
    const EmbeddingOptions& options) {
  if (benchmark_info_.has_value()) {
    ABSL_RETURN_IF_ERROR(benchmark_info_->TimePrefillTurnStart());
    ABSL_RETURN_IF_ERROR(StartExecutorProfiling());
  }

  // Fail fast on an invalid output size instead of after running the batch.
  if (options.output_size.has_value()) {
    ABSL_ASSIGN_OR_RETURN(int embedding_dimension,
                          embedding_executor_->GetEmbeddingDimension());
    if (embedding_dimension >= 0) {
      ABSL_RETURN_IF_ERROR(ValidateOutputSize(
          options.output_size, static_cast<size_t>(embedding_dimension)));
    } else if (*options.output_size < 0) {
      // A dynamic embedding dimension is only known once the encoder has run,
      // so the upper bound is checked per response in ToEmbeddingResponse.
      return absl::InvalidArgumentError(absl::StrCat(
          "output_size cannot be negative, got: ", *options.output_size));
    }
  }

  std::vector<std::optional<EmbeddingResponse>> responses(contents.size());
  // Text-only requests are deferred so that the executor can batch them, in
  // windows of at most kMaxTextRequestsPerExecutorBatch requests so that the
  // inputs held for them stay bounded. Requests with image or audio inputs run
  // right away, so that their encoded multimodal embeddings are not held for
  // the whole batch.
  std::vector<ExecutorInputs> text_executor_inputs;
  std::vector<size_t> text_indices;
  uint64_t total_tokens = 0;
  const ComputeEmbeddingOptions compute_options =
      GetComputeEmbeddingOptions(options);

  // Runs the deferred text-only requests.
  auto flush_text_requests = [&]() -> absl::Status {
    if (text_executor_inputs.empty()) return absl::OkStatus();
    LITERT_ASSIGN_OR_RETURN(auto embedding_outputs,
                            embedding_executor_->ComputeEmbeddingBatch(
                                text_executor_inputs, compute_options));
    RET_CHECK_EQ(embedding_outputs.size(), text_indices.size());
    for (size_t j = 0; j < text_indices.size(); ++j) {
      ABSL_ASSIGN_OR_RETURN(
          responses[text_indices[j]],
          ToEmbeddingResponse(std::move(embedding_outputs[j]), options));
    }
    text_executor_inputs.clear();
    text_indices.clear();
    return absl::OkStatus();
  };

  for (size_t i = 0; i < contents.size(); ++i) {
    const std::vector<InputData>* contents_to_process = &contents[i];
    std::vector<InputData> expanded_contents;
    if (options.insert_special_tokens) {
      LITERT_ASSIGN_OR_RETURN(expanded_contents,
                              InsertSpecialTokens(contents[i]));
      contents_to_process = &expanded_contents;
    }
    LITERT_ASSIGN_OR_RETURN(
        auto executor_inputs,
        ProcessAndCombineContents(*contents_to_process, options));
    if (benchmark_info_.has_value()) {
      ABSL_ASSIGN_OR_RETURN(uint64_t num_tokens, GetNumTokens(executor_inputs));
      total_tokens += num_tokens;
    }
    if (executor_inputs.GetVisionDataPtr().ok() ||
        executor_inputs.GetAudioDataPtr().ok()) {
      ABSL_ASSIGN_OR_RETURN(responses[i],
                            ComputeEmbeddingInternal(executor_inputs, options));
    } else {
      text_executor_inputs.push_back(std::move(executor_inputs));
      text_indices.push_back(i);
      if (text_executor_inputs.size() >= kMaxTextRequestsPerExecutorBatch) {
        ABSL_RETURN_IF_ERROR(flush_text_requests());
      }
    }
  }
  ABSL_RETURN_IF_ERROR(flush_text_requests());

  std::vector<EmbeddingResponse> batch_responses;
  batch_responses.reserve(responses.size());
  for (auto& response : responses) {
    RET_CHECK(response.has_value());
    batch_responses.push_back(*std::move(response));
  }

  if (benchmark_info_.has_value()) {
    ABSL_RETURN_IF_ERROR(benchmark_info_->TimePrefillTurnEnd(total_tokens));
    ABSL_RETURN_IF_ERROR(StopExecutorProfiling());
  }

  return batch_responses;
}

absl::optional<BenchmarkInfo> EmbeddingEngineImpl::GetBenchmarkInfo() {
  return benchmark_info_;
}

BenchmarkInfo* EmbeddingEngineImpl::GetMutableBenchmarkInfo() {
  if (!benchmark_info_.has_value()) {
    benchmark_info_ = BenchmarkInfo(proto::BenchmarkParams());
  }
  return &(*benchmark_info_);
}

const std::optional<proto::EmbeddingMetadata>&
EmbeddingEngineImpl::GetEmbeddingMetadata() const {
  return metadata_;
}

absl::Status EmbeddingEngineImpl::StartExecutorProfiling() {
  if (embedding_executor_ != nullptr) {
    ABSL_RETURN_IF_ERROR(embedding_executor_->StartProfiling());
  }
  if (vision_executor_ != nullptr) {
    ABSL_RETURN_IF_ERROR(vision_executor_->StartProfiling());
  }
  if (audio_executor_ != nullptr) {
    ABSL_RETURN_IF_ERROR(audio_executor_->StartProfiling());
  }
  return absl::OkStatus();
}

absl::Status EmbeddingEngineImpl::StopExecutorProfiling() {
  ExecutorStats stats;
  stats.module_name = kEmbeddingModuleName;

  if (embedding_executor_ != nullptr) {
    ABSL_ASSIGN_OR_RETURN(stats, embedding_executor_->StopProfiling());
  }

  if (vision_executor_ != nullptr) {
    ABSL_ASSIGN_OR_RETURN(auto vision_stats, vision_executor_->StopProfiling());
    if (!vision_stats.latencies.empty() || !vision_stats.metrics.empty()) {
      stats.substats.push_back(std::move(vision_stats));
    }
  }

  if (audio_executor_ != nullptr) {
    ABSL_ASSIGN_OR_RETURN(auto audio_stats, audio_executor_->StopProfiling());
    if (!audio_stats.latencies.empty() || !audio_stats.metrics.empty()) {
      stats.substats.push_back(std::move(audio_stats));
    }
  }

  if (benchmark_info_.has_value()) {
    benchmark_info_->SetExecutorStats(std::move(stats));
  }

  return absl::OkStatus();
}

}  // namespace litert::lm
