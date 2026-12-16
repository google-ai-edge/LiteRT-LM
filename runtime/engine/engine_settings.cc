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

#include "runtime/engine/engine_settings.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/components/model_resources.h"
#include "runtime/core/version.h"
#include "runtime/engine/engine_defaults.h"
#include "runtime/executor/audio/audio_executor_settings.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/vision/vision_executor_settings.h"
#include "runtime/executor/ynnpack_mode.h"
#include "runtime/proto/engine.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/proto/token.pb.h"
#include "runtime/util/file_util.h"
#include "runtime/util/litert_lm_loader.h"
#include "runtime/util/litert_lm_streaming_loader.h"
#include "runtime/util/model_type_utils.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/status_macros.h"  // IWYU pragma: keep
#include "schema/core/litertlm_header_schema_generated.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {
namespace {

// Returns an InvalidArgument error if `config` holds an invalid value.
absl::Status ValidateSpeculativeDecodingConfig(
    const SpeculativeDecodingConfig& config) {
  if (config.mode.has_value()) {
    switch (*config.mode) {
      case SpeculativeDecodingMode::kOff:
      case SpeculativeDecodingMode::kOn:
      case SpeculativeDecodingMode::kAdaptive:
        break;
      default:
        return absl::InvalidArgumentError(
            absl::StrCat("Invalid speculative decoding mode: ",
                         static_cast<int>(*config.mode)));
    }
  }
  if (config.lenience.has_value() &&
      !(*config.lenience >= 0.0f && *config.lenience <= 1.0f)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Speculative lenience must be in [0, 1], but got: ", *config.lenience));
  }
  return absl::OkStatus();
}

// Returns an InvalidArgument error if `benchmark_params` holds negative token
// counts.
absl::Status ValidateBenchmarkParams(
    const std::optional<proto::BenchmarkParams>& benchmark_params) {
  if (!benchmark_params.has_value()) {
    return absl::OkStatus();
  }
  if (benchmark_params->num_prefill_tokens() < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Benchmark num_prefill_tokens must be >= 0, but got: ",
                     benchmark_params->num_prefill_tokens()));
  }
  if (benchmark_params->num_decode_tokens() < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Benchmark num_decode_tokens must be >= 0, but got: ",
                     benchmark_params->num_decode_tokens()));
  }
  return absl::OkStatus();
}

// Rejects combining speculative decoding with fixed-token benchmarking
// (`num_prefill_tokens > 0` or `num_decode_tokens > 0`), because synthetic
// prefill tokens and decoding past stop tokens skew draft acceptance rates.
absl::Status ValidateSpeculativeDecodingWithBenchmarkParams(
    SpeculativeDecodingMode mode,
    const std::optional<proto::BenchmarkParams>& benchmark_params) {
  if ((mode == SpeculativeDecodingMode::kOn ||
       mode == SpeculativeDecodingMode::kAdaptive) &&
      benchmark_params.has_value() &&
      (benchmark_params->num_prefill_tokens() > 0 ||
       benchmark_params->num_decode_tokens() > 0)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Speculative decoding (", mode,
        ") cannot be used with fixed-token benchmarking (num_prefill_tokens=",
        benchmark_params->num_prefill_tokens(),
        ", num_decode_tokens=", benchmark_params->num_decode_tokens(),
        "), because synthetic prefill tokens and decoding past stop tokens "
        "skew draft acceptance rates. Set both num_prefill_tokens and "
        "num_decode_tokens to 0 and benchmark with a real prompt, or disable "
        "speculative decoding."));
  }
  return absl::OkStatus();
}

// Returns an InvalidArgument error if `sampler_params` (prior to
// `NormalizeSamplerParams`) holds an unrecognized `type`, a non-positive `k`
// for `TOP_K` / `TOP_P`, a `p` outside [0, 1] for `TOP_P`, or a negative /
// non-finite `temperature` for `TOP_K` / `TOP_P`. `GREEDY` ignores `k`, `p`,
// and `temperature`. `TYPE_UNSPECIFIED` validates any explicitly set `k`, `p`,
// or `temperature` so invalid session overrides are rejected before reaching
// backend runners.
absl::Status ValidateSamplerParams(
    const proto::SamplerParameters& sampler_params) {
  switch (sampler_params.type()) {
    case proto::SamplerParameters::TYPE_UNSPECIFIED: {
      if (sampler_params.has_k() && sampler_params.k() <= 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Sampler top-k must be >= 1, but got: ", sampler_params.k()));
      }
      if (sampler_params.has_p()) {
        const float p = sampler_params.p();
        if (!(p >= 0.0f && p <= 1.0f)) {
          return absl::InvalidArgumentError(
              absl::StrCat("Sampler top-p must be in [0, 1], but got: ", p));
        }
      }
      if (sampler_params.has_temperature()) {
        const float temperature = sampler_params.temperature();
        if (!(temperature >= 0.0f && std::isfinite(temperature))) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Sampler temperature must be finite and >= 0, but got: ",
              temperature));
        }
      }
      return absl::OkStatus();
    }
    case proto::SamplerParameters::GREEDY:
      return absl::OkStatus();
    case proto::SamplerParameters::TOP_K:
      break;
    case proto::SamplerParameters::TOP_P: {
      const float p = sampler_params.p();
      if (!(p >= 0.0f && p <= 1.0f)) {
        return absl::InvalidArgumentError(
            absl::StrCat("Sampler top-p must be in [0, 1], but got: ", p));
      }
      break;
    }
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported sampler type: ", sampler_params.type()));
  }
  if (sampler_params.k() <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Sampler top-k must be >= 1, but got: ", sampler_params.k()));
  }
  const float temperature = sampler_params.temperature();
  if (!(temperature >= 0.0f && std::isfinite(temperature))) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Sampler temperature must be finite and >= 0, but got: ", temperature));
  }
  return absl::OkStatus();
}

// Returns the model's sampler params `model` with the fields that the session
// sets in `session` taking precedence: a `type` other than `TYPE_UNSPECIFIED`,
// each of `k`, `p`, `temperature`, and `seed` that has a value, a `backend`
// other than `UNSPECIFIED`, and `compute_exact_log_probs` when true. Fields
// that the session leaves unset keep the model's values, so that, e.g.,
// setting only the temperature keeps the model's sampler type, top-k, top-p,
// and seed.
//
// When the session leaves `type` unspecified but sets `k`, `p`, or
// `temperature`, a `TOP_K` or `GREEDY` model sampler is first rewritten into
// its equivalent `TOP_P` parameters (as `NormalizeSamplerParams` does), so
// that every field the session sets takes effect while the fields it leaves
// unset still sample like the model's sampler.
proto::SamplerParameters MergeSamplerParams(
    const proto::SamplerParameters& model,
    const proto::SamplerParameters& session) {
  proto::SamplerParameters merged = model;
  if (session.type() != proto::SamplerParameters::TYPE_UNSPECIFIED) {
    merged.set_type(session.type());
  } else if (session.has_k() || session.has_p() || session.has_temperature()) {
    switch (model.type()) {
      case proto::SamplerParameters::GREEDY:
        merged.set_type(proto::SamplerParameters::TOP_P);
        merged.set_k(1);
        // Use p = 1.0f (rather than NormalizeSamplerParams's 0.0f) because the
        // legacy CPU TopPSamplerCpu rejects p <= 0; with k = 1, p = 1.0f still
        // picks top-1 greedily.
        merged.set_p(1.0f);
        merged.set_temperature(1.0f);
        break;
      case proto::SamplerParameters::TOP_K:
        merged.set_type(proto::SamplerParameters::TOP_P);
        merged.set_p(1.0f);
        break;
      default:
        break;
    }
  }
  if (session.has_k()) {
    merged.set_k(session.k());
  }
  if (session.has_p()) {
    merged.set_p(session.p());
  }
  if (session.has_temperature()) {
    merged.set_temperature(session.temperature());
  }
  if (session.has_seed()) {
    merged.set_seed(session.seed());
  }
  if (session.backend() != proto::SamplerParameters::UNSPECIFIED) {
    merged.set_backend(session.backend());
  }
  if (session.compute_exact_log_probs()) {
    merged.set_compute_exact_log_probs(true);
  }
  return merged;
}

// Margin for the default prefill batch size assuming the tokens to indicate the
// start and end of the input prompt.
constexpr int kDefaultPrefillBatchSizeMargin = 2;

std::ostream& operator<<(std::ostream& os, const std::vector<int>& vec) {
  constexpr int newline_num = 10;
  os << "vector size: " << vec.size() << ": [";
  for (int i = 0; i < vec.size(); ++i) {
    os << vec[i];
    if (i < vec.size() - 1) {
      os << ", ";
    }
    if ((i + 1) % newline_num == 0) {
      os << "\n";
    }
  }
  os << "]";
  return os;
}

absl::Status ValidateBackendConstraint(
    ExecutorSettingsBase& executor_settings,  // Polymorphic executor settings.
    const std::optional<std::string>& backend_constraint,
    absl::string_view modality_name) {
  if (backend_constraint.has_value()) {
    // When both the executor settings and the backend constraint are set, we
    // check if the backend constraint contains the backend of the executor
    // settings.
    std::string backend_constraint_str = backend_constraint.value();
    std::string backend = GetBackendString(executor_settings.GetBackend());
    std::vector<std::string> constraints =
        absl::StrSplit(backend_constraint_str, ',');
    bool found =
        std::any_of(constraints.begin(), constraints.end(),
                    [&](absl::string_view constraint) {
                      return absl::EqualsIgnoreCase(
                          absl::StripAsciiWhitespace(constraint), backend);
                    });
    if (!found) {
      return absl::InvalidArgumentError(
          absl::StrCat(modality_name,
                       " backend constraint mismatch. Model requires one of [",
                       backend_constraint_str, "] but ", modality_name,
                       " backend is ", backend));
    }
    ABSL_VLOG(1) << "The " << modality_name
                 << " backend constraint is matched: " << backend;
  } else {
    ABSL_VLOG(1) << "The " << modality_name
                 << " backend constraint is not set.";
  }
  return absl::OkStatus();
}

// Maybe override the activation data type for the executor settings.
// If the activation data type is set or the prefer_activation_type is not
// set, we use the system default activation data type:
// - Text executor defaults to F16.
// - Vision executor defaults to F32.
// - Audio executor defaults to F32.
//
// If the prefer_activation_type is set, we override the activation data type
// to the prefer_activation_type.
//
// If the prefer_activation_type is "fp32_fp16", we set the activation data
// type to F32 and set the enable_mixed_precision to true.
//
// If the prefer_activation_type is "fp16_fp32_accum", we set the activation
// data type to F32 and, unless mixed precision is enabled, ask the GPU for
// fp16 with fp32 accumulation.
absl::Status MaybeOverrideActivationType(
    ExecutorSettingsBase& executor_settings,
    const std::optional<std::string>& prefer_activation_type) {
  if (!prefer_activation_type.has_value()) return absl::OkStatus();
  return executor_settings.ApplyActivationPreference(*prefer_activation_type);
}

// Returns true if `cache_dir` names a real directory rather than being unset
// or one of the ":nocache" / ":memory" sentinels.
bool IsPersistentCacheDir(absl::string_view cache_dir) {
  return !cache_dir.empty() && cache_dir != ":nocache" &&
         cache_dir != ":memory";
}

absl::Status ValidateCacheDir(absl::string_view cache_dir) {
  if (!IsPersistentCacheDir(cache_dir)) {
    return absl::OkStatus();
  }
  if (!IsDirectoryWritable(cache_dir)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Cache directory does not exist or is not writable: ", cache_dir));
  }
  return absl::OkStatus();
}

}  // namespace

// static
absl::StatusOr<EngineSettings> EngineSettings::CreateDefault(
    ModelAssets model_assets, Backend backend,
    std::optional<Backend> vision_backend, std::optional<Backend> audio_backend,
    std::optional<Backend> sampler_backend) {
  // Resolve the default first, so the GPU -> GPU_ARTISAN switch below also
  // applies when GPU is the platform default (Web).
  if (backend == Backend::UNSPECIFIED) {
    backend = GetDefaultBackend();
  }
  if (backend == Backend::GPU) {
    bool is_text_artisan = false;
    bool has_tflite_audio_encoder = false;

    std::optional<absl::StatusOr<std::unique_ptr<LitertLmLoader>>>
        loader_status;
    // Optimize peak memory usage by reusing the existing memory mapping if
    // available, avoiding duplicating file descriptors and creating new
    // mappings.
    if (model_assets.HasMemoryMappedFile()) {
      auto mapped_file_status = model_assets.GetMemoryMappedFile();
      if (mapped_file_status.ok()) {
        loader_status = LitertLmLoader::Create(*mapped_file_status);
      }
    } else if (model_assets.HasDataStream()) {
      auto data_stream_status = model_assets.GetDataStream();
      if (data_stream_status.ok()) {
        LitertLmStreamingLoader streaming_loader(*data_stream_status);
        absl::Status load_header_status =
            streaming_loader.LoadHeader(/*preserve_stream=*/true);
        if (!load_header_status.ok()) {
          ABSL_LOG(WARNING)
              << "Failed to load LitertLm header from data stream: "
              << load_header_status;
        } else {
          is_text_artisan = streaming_loader.HasSection(
              BufferKey(schema::AnySectionDataType_TFLiteModel,
                        proto::LlmMetadata::TF_LITE_ARTISAN_TEXT_DECODER));
          has_tflite_audio_encoder = streaming_loader.HasSection(
              BufferKey(schema::AnySectionDataType_TFLiteModel,
                        proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW));
        }
      } else {
        ABSL_LOG(WARNING) << "Failed to get data stream from ModelAssets: "
                          << data_stream_status.status();
      }
    } else {
      auto scoped_file_status = model_assets.GetOrCreateScopedFile();
      if (scoped_file_status.ok()) {
        auto duplicated_file_status = (*scoped_file_status)->Duplicate();
        if (duplicated_file_status.ok()) {
          loader_status =
              LitertLmLoader::Create(std::move(*duplicated_file_status));
        }
      }
    }

    if (loader_status.has_value() && (*loader_status).ok()) {
      // loader_status is
      // std::optional<absl::StatusOr<std::unique_ptr<LitertLmLoader>>>. We need
      // to dereference 3 times to get to the LitertLmLoader object:
      // 1. *loader_status gets the StatusOr.
      // 2. **loader_status gets the unique_ptr.
      // 3. ***loader_status gets the LitertLmLoader.
      const auto& loader = ***loader_status;
      is_text_artisan =
          loader
              .GetSectionLocation(
                  BufferKey(schema::AnySectionDataType_TFLiteModel,
                            proto::LlmMetadata::TF_LITE_ARTISAN_TEXT_DECODER))
              .ok();
      has_tflite_audio_encoder =
          loader
              .GetSectionLocation(
                  BufferKey(schema::AnySectionDataType_TFLiteModel,
                            proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW))
              .ok();
    }

    if (is_text_artisan) {
      ABSL_VLOG(1) << "Artisan model detected. Switching backend from GPU to "
                      "GPU_ARTISAN.";
      backend = Backend::GPU_ARTISAN;
      // GPU_ARTISAN audio only works for audio encoders that are part of the
      // artisan model's weights; LiteRT audio encoders run on the LiteRT GPU
      // backend.
      if (!has_tflite_audio_encoder && audio_backend.has_value() &&
          audio_backend.value() == Backend::GPU) {
        audio_backend = Backend::GPU_ARTISAN;
      }
    }
  }

  ABSL_ASSIGN_OR_RETURN(  // NOLINT
      auto executor_settings, LlmExecutorSettings::CreateDefault(
                                  model_assets, backend, sampler_backend));
  std::optional<VisionExecutorSettings> vision_executor_settings;
  if (vision_backend.has_value()) {
    // Allow image inputs on the main executor when vision is enabled, unless
    // max_num_images is already set to a positive value.
    if (executor_settings.GetMaxNumImages() == 0) {
      executor_settings.SetMaxNumImages(kDefaultMaxNumImages);
    }
    ABSL_ASSIGN_OR_RETURN(
        vision_executor_settings,
        VisionExecutorSettings::CreateDefault(
            model_assets, /*encoder_backend=*/vision_backend.value(),
            // Vision adapter can only run on CPU.
            /*adapter_backend=*/Backend::CPU));
  }
  std::optional<AudioExecutorSettings> audio_executor_settings;
  if (audio_backend.has_value()) {
    ABSL_ASSIGN_OR_RETURN(audio_executor_settings,
                          AudioExecutorSettings::CreateDefault(
                              model_assets, executor_settings.GetMaxNumTokens(),
                              /*encoder_backend=*/audio_backend.value(),
                              /*adapter_backend=*/Backend::CPU));
  }
  return EngineSettings(std::move(executor_settings),
                        std::move(vision_executor_settings),
                        std::move(audio_executor_settings));
}

// TODO(b/488067258): Refactor the method to smaller methods.
// For now, support 2 use cases:
// 1. The tokenizer is available.
// 2. The tokenizer is not available, when it is nullptr.
absl::Status EngineSettings::MaybeUpdateAndValidate(
    support::Tokenizer* tokenizer,
    const proto::LlmMetadata* absl_nullable metadata_from_file,
    absl::string_view input_prompt_as_hint,
    const std::optional<std::string>& text_backend_constraint,
    const std::optional<std::string>& vision_backend_constraint,
    const std::optional<std::string>& audio_backend_constraint,
    const std::optional<std::string>& text_prefer_activation_type,
    const std::optional<std::string>& vision_prefer_activation_type,
    const std::optional<std::string>& audio_prefer_activation_type) {
  proto::LlmMetadata& metadata = GetMutableLlmMetadata();
  // Copy the metadata from the file if it is provided.
  if (metadata_from_file != nullptr) {
    metadata = *metadata_from_file;
  }

  // Graceful runtime version compatibility check.
  if (!metadata.min_runtime_version().empty()) {
    if (CompareVersions(LITERT_LM_VERSION, metadata.min_runtime_version()) <
        0) {
      ABSL_LOG(WARNING) << absl::StrFormat(
          "Model expects minimum LiteRT-LM runtime version %s, but current "
          "runtime version is %s. If errors are encountered, please upgrade "
          "the LiteRT-LM runtime to version %s or newer.",
          metadata.min_runtime_version(), LITERT_LM_VERSION,
          metadata.min_runtime_version());
    }
  }

  // Convert the start/stop tokens from string to token ids.
  if (tokenizer != nullptr) {
    for (auto& stop_token : *metadata.mutable_stop_tokens()) {
      if (stop_token.has_token_str()) {
        auto stop_token_id = tokenizer->TokenToId(stop_token.token_str());
        if (stop_token_id.ok()) {
          stop_token.mutable_token_ids()->mutable_ids()->Add(*stop_token_id);
        } else {
          auto stop_token_ids =
              tokenizer->TextToTokenIds(stop_token.token_str());
          if (stop_token_ids.ok()) {
            stop_token.mutable_token_ids()->mutable_ids()->Add(
                stop_token_ids->begin(), stop_token_ids->end());
          }
        }
      }
    }
    if (metadata.start_token().has_token_str()) {
      auto start_token_id =
          tokenizer->TokenToId(metadata.start_token().token_str());
      if (start_token_id.ok()) {
        metadata.mutable_start_token()->mutable_token_ids()->mutable_ids()->Add(
            *start_token_id);
      } else {
        auto start_token_ids =
            tokenizer->TextToTokenIds(metadata.start_token().token_str());
        if (start_token_ids.ok()) {
          metadata.mutable_start_token()
              ->mutable_token_ids()
              ->mutable_ids()
              ->Add(start_token_ids->begin(), start_token_ids->end());
        }
      }
    }
  }

  int num_prompt_tokens = 0;
  if (!input_prompt_as_hint.empty()) {
    if (tokenizer == nullptr) {
      // If the tokenizer is not available, we estimate the number of tokens
      // in the input prompt by dividing the number of characters by 4.
      num_prompt_tokens = 1 + input_prompt_as_hint.size() / 4;
    } else {
      num_prompt_tokens = tokenizer->TextToTokenIds(input_prompt_as_hint)
                              .value_or(std::vector<int>())
                              .size();
    }
  }

  const Backend& backend = main_executor_settings_.GetBackend();
  // Load the max num tokens from the model file.
  // If not set, we set the default value to one based on the number of tokens
  // in the prompt.
  if (main_executor_settings_.GetMaxNumTokens() == 0) {
    // The default maximum number of tokens is set to the smallest multiple of
    // kDefaultMaxNumTokens greater than the number of tokens in the prompt plus
    // the default decode length, 1024.
    int max_num_tokens =
        ((num_prompt_tokens + 1023) / kDefaultMaxNumTokens + 1) *
        kDefaultMaxNumTokens;
    if (metadata.max_num_tokens() > 0) {
      max_num_tokens = metadata.max_num_tokens();
#if !defined(__APPLE__)
      // Metal does not constraint the max allocated GPU buffer size.
      if (backend == Backend::GPU && max_num_tokens > 4096) {
        max_num_tokens =
            ((num_prompt_tokens + 1023) / kDefaultMaxNumTokens + 1) *
            kDefaultMaxNumTokens;
      }
#endif  // !__APPLE__
    }
    main_executor_settings_.SetMaxNumTokens(max_num_tokens);
  }

  if (main_executor_settings_.GetPadTokenId() == -1 &&
      metadata.has_pad_token()) {
    if (metadata.pad_token().has_token_str()) {
      if (tokenizer != nullptr) {
        auto pad_token_id =
            tokenizer->TokenToId(metadata.pad_token().token_str());
        if (pad_token_id.ok()) {
          main_executor_settings_.SetPadTokenId(*pad_token_id);
        } else {
          auto pad_token_ids =
              tokenizer->TextToTokenIds(metadata.pad_token().token_str());
          if (pad_token_ids.ok()) {
            if (pad_token_ids->size() != 1) {
              return absl::InvalidArgumentError(absl::StrCat(
                  "Pad token should only contain a single token ID, but got ",
                  pad_token_ids->size()));
            }
            main_executor_settings_.SetPadTokenId((*pad_token_ids)[0]);
          }
        }
      }
    } else if (metadata.pad_token().token_ids().ids_size() > 0) {
      if (metadata.pad_token().token_ids().ids_size() != 1) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Pad token should only contain a single token ID, but got ",
            metadata.pad_token().token_ids().ids_size()));
      }
      main_executor_settings_.SetPadTokenId(
          metadata.pad_token().token_ids().ids(0));
    }
  }

  // By default, the audio executor is configured to use the same max num
  // tokens as the main executor.
  if (audio_executor_settings_.has_value() &&
      audio_executor_settings_->GetMaxSequenceLength() == 0) {
    audio_executor_settings_->SetMaxSequenceLength(
        main_executor_settings_.GetMaxNumTokens());
  }

  if (num_prompt_tokens > 0) {
    AdvancedSettings advanced_settings;
    if (main_executor_settings_.GetAdvancedSettings()) {
      advanced_settings = *main_executor_settings_.GetAdvancedSettings();
    }
    if (advanced_settings.prefill_batch_sizes.empty()) {
      // If the prefill batch size is not set, set it to the number of tokens
      // in the input prompt with some margin.
      advanced_settings.prefill_batch_sizes.insert(
          num_prompt_tokens + kDefaultPrefillBatchSizeMargin);
      main_executor_settings_.SetAdvancedSettings(advanced_settings);
    }
  }

  // Look up registry traits once; each lookup acquires the registry mutex.
  const std::optional<BackendTraits> registered_traits =
      ExecutorBackendRegistry::Instance().GetTraits(backend);
  const bool uses_external_sampler =
      registered_traits.has_value() && registered_traits->use_external_sampler;

  // Set the default values for the sampler params.
  if (!metadata.has_sampler_params()) {
    proto::SamplerParameters& sampler_params =
        *metadata.mutable_sampler_params();
    if (backend == Backend::NPU ||
        backend == Backend::GPU_ARTISAN
    ) {
      sampler_params.set_type(proto::SamplerParameters::TYPE_UNSPECIFIED);
    } else if (backend == Backend::CPU || backend == Backend::GPU ||
               uses_external_sampler
    ) {
      sampler_params.set_type(proto::SamplerParameters::TOP_P);
      sampler_params.set_k(1);
      sampler_params.set_p(0.95f);
      sampler_params.set_temperature(1.0f);
      sampler_params.set_seed(0);
    } else if (registered_traits.has_value()) {
      sampler_params.set_type(proto::SamplerParameters::TYPE_UNSPECIFIED);
    } else {
      return absl::InvalidArgumentError(
          absl::StrCat("Not recognized backend: ", backend));
    }
  }

  if (metadata.sampler_params().type() ==
          proto::SamplerParameters::TYPE_UNSPECIFIED &&
      (backend == Backend::CPU || backend == Backend::GPU ||
       uses_external_sampler)) {
    metadata.mutable_sampler_params()->set_type(
        proto::SamplerParameters::TOP_P);
  }

  if (metadata.has_sampler_params() &&
      metadata.sampler_params().type() != proto::SamplerParameters::GREEDY &&
      metadata.sampler_params().k() > 0) {
    const uint32_t metadata_top_k =
        static_cast<uint32_t>(metadata.sampler_params().k());
    if (backend == Backend::GPU_ARTISAN
    ) {
      auto gpu_artisan_config =
          main_executor_settings_.MutableBackendConfig<GpuArtisanConfig>();
      if (gpu_artisan_config.ok() &&
          metadata_top_k > gpu_artisan_config->max_top_k) {
        gpu_artisan_config->max_top_k = metadata_top_k;
        main_executor_settings_.SetBackendConfig(*gpu_artisan_config);
      }
    } else if (backend == Backend::GPU) {
      auto gpu_config =
          main_executor_settings_.MutableBackendConfig<GpuConfig>();
      if (gpu_config.ok() && metadata_top_k > gpu_config->max_top_k) {
        gpu_config->max_top_k = metadata_top_k;
        main_executor_settings_.SetBackendConfig(*gpu_config);
      }
    }
  }

  if (!metadata.has_llm_model_type()) {
    if (tokenizer != nullptr) {
      ABSL_ASSIGN_OR_RETURN(*metadata.mutable_llm_model_type(),
                            InferLlmModelType(metadata, tokenizer));
    } else {
      return absl::InvalidArgumentError(
          "Tokenizer is null and LLM model type is not set.");
    }
  }

  // Set allow_src_quantized_fc_conv_ops to default values depending on the
  // model type if it is not set.
  auto advanced_settings = AdvancedSettings();
  if (main_executor_settings_.GetAdvancedSettings()) {
    advanced_settings = *main_executor_settings_.GetAdvancedSettings();
  }
  if (!advanced_settings.allow_src_quantized_fc_conv_ops.has_value()) {
    // Disable src quantized fc conv ops for generic models. If it's well-known,
    // the quality is acceptable with int8 quantized fc/conv ops.
    advanced_settings.allow_src_quantized_fc_conv_ops =
        metadata.has_llm_model_type() &&
        !metadata.llm_model_type().has_generic_model();
    main_executor_settings_.SetAdvancedSettings(advanced_settings);
  }

  if (!advanced_settings.hint_waiting_for_completion.has_value()) {
    // Enable a hint for waiting for completion for generic models on GPU.
    advanced_settings.hint_waiting_for_completion =
        metadata.has_llm_model_type() &&
        metadata.llm_model_type().has_generic_model();
    main_executor_settings_.SetAdvancedSettings(advanced_settings);
  }

  // TODO: b/482450588 - Remove this once the bug is fixed.
  if (metadata.has_llm_model_type() &&
      metadata.llm_model_type().has_function_gemma()) {
    advanced_settings.convert_weights_on_gpu = false;
    main_executor_settings_.SetAdvancedSettings(advanced_settings);
  }

  // Disable delegate clustering for Gemma 4 models.
  if (metadata.has_llm_model_type() && metadata.llm_model_type().has_gemma4()) {
    advanced_settings.disable_delegate_clustering = true;
    main_executor_settings_.SetAdvancedSettings(advanced_settings);
  }
  // Disable YNNPACK when set to auto for Gemma models.
  if (backend == Backend::CPU && metadata.has_llm_model_type() &&
      IsGemmaModel(metadata.llm_model_type())) {
    auto cpu_config = main_executor_settings_.MutableBackendConfig<CpuConfig>();
    if (cpu_config.ok() && cpu_config->enable_ynnpack == YnnpackMode::kAuto) {
      cpu_config->enable_ynnpack = YnnpackMode::kOff;
      main_executor_settings_.SetBackendConfig(*cpu_config);
    }
  }
  if (IsBenchmarkEnabled()) {
    advanced_settings.is_benchmark = true;
    main_executor_settings_.SetAdvancedSettings(advanced_settings);
  }
  // Set the hint kernel batch size for generic models on GPU.
  if (!advanced_settings.hint_kernel_batch_size.has_value() &&
      metadata.has_llm_model_type() &&
      metadata.llm_model_type().has_generic_model()) {
    advanced_settings.hint_kernel_batch_size = 4;
    main_executor_settings_.SetAdvancedSettings(advanced_settings);
  }
  if (!metadata.has_jinja_prompt_template()) {
    ABSL_ASSIGN_OR_RETURN(
        *metadata.mutable_jinja_prompt_template(),
        GetDefaultJinjaPromptTemplate(metadata.prompt_templates(),
                                      metadata.llm_model_type()));
  }

  // If the executor settings is set, then check if the input backend
  // constraint is compatible with the executor settings.
  ABSL_RETURN_IF_ERROR(ValidateBackendConstraint(
      main_executor_settings_, text_backend_constraint, "Main"));
  ABSL_RETURN_IF_ERROR(MaybeOverrideActivationType(
      main_executor_settings_, text_prefer_activation_type));

  if (vision_executor_settings_.has_value()) {
    ABSL_RETURN_IF_ERROR(
        ValidateBackendConstraint(vision_executor_settings_.value(),
                                  vision_backend_constraint, "Vision"));
    ABSL_RETURN_IF_ERROR(MaybeOverrideActivationType(
        vision_executor_settings_.value(), vision_prefer_activation_type));
  }
  if (audio_executor_settings_.has_value()) {
    ABSL_RETURN_IF_ERROR(ValidateBackendConstraint(
        audio_executor_settings_.value(), audio_backend_constraint, "Audio"));
    ABSL_RETURN_IF_ERROR(MaybeOverrideActivationType(
        audio_executor_settings_.value(), audio_prefer_activation_type));
  }

  ABSL_RETURN_IF_ERROR(ValidateCacheDir(main_executor_settings_.GetCacheDir()));
  if (enable_debugger_) {
    const absl::string_view cache_dir = main_executor_settings_.GetCacheDir();
    if (!IsPersistentCacheDir(cache_dir)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "The AI Edge Debugger requires a cache directory to write captures "
          "to, but the cache dir is \"",
          cache_dir, "\". Set a cache directory or disable the debugger."));
    }
  }
  if (vision_executor_settings_.has_value()) {
    ABSL_RETURN_IF_ERROR(
        ValidateCacheDir(vision_executor_settings_->GetCacheDir()));
  }
  if (audio_executor_settings_.has_value()) {
    ABSL_RETURN_IF_ERROR(
        ValidateCacheDir(audio_executor_settings_->GetCacheDir()));
  }

  ABSL_RETURN_IF_ERROR(ValidateSpeculativeDecodingConfig(
      main_executor_settings_.GetSpeculativeDecodingConfig()));
  ABSL_RETURN_IF_ERROR(ValidateBenchmarkParams(benchmark_params_));
  ABSL_RETURN_IF_ERROR(ValidateSpeculativeDecodingWithBenchmarkParams(
      main_executor_settings_.GetEffectiveSpeculativeDecodingMode(),
      benchmark_params_));

  ABSL_VLOG(5) << "The llm metadata: " << metadata.DebugString();
  ABSL_VLOG(1) << "The validated engine settings: " << *this;
  return absl::OkStatus();
}

EngineSettings::EngineSettings(
    LlmExecutorSettings executor_settings,
    std::optional<VisionExecutorSettings> vision_executor_settings,
    std::optional<AudioExecutorSettings> audio_executor_settings,
    std::optional<proto::BenchmarkParams> benchmark_params)
    : main_executor_settings_(std::move(executor_settings)),
      vision_executor_settings_(std::move(vision_executor_settings)),
      audio_executor_settings_(std::move(audio_executor_settings)),
      benchmark_params_(benchmark_params) {}

const SpeculativeDecodingConfig& EngineSettings::GetSpeculativeDecodingConfig()
    const {
  return main_executor_settings_.GetSpeculativeDecodingConfig();
}

void EngineSettings::SetSpeculativeDecodingConfig(
    const SpeculativeDecodingConfig& speculative_decoding_config) {
  main_executor_settings_.SetSpeculativeDecodingConfig(
      speculative_decoding_config);
}

const LlmExecutorSettings& EngineSettings::GetMainExecutorSettings() const {
  return main_executor_settings_;
}

LlmExecutorSettings& EngineSettings::GetMutableMainExecutorSettings() {
  return main_executor_settings_;
}

absl::Status EngineSettings::SetExperimentalGpuKernelBatchSize(int size) {
  if (size < 0) {
    return absl::InvalidArgumentError("GPU kernel batch size must be >= 0.");
  }
  if (main_executor_settings_.GetBackend() != Backend::GPU) {
    return absl::InvalidArgumentError(
        "GPU kernel batch size requires the GPU backend.");
  }
  auto advanced = main_executor_settings_.GetAdvancedSettings().value_or(
      AdvancedSettings{});
  advanced.hint_kernel_batch_size = size;
  main_executor_settings_.SetAdvancedSettings(advanced);
  return absl::OkStatus();
}

const std::optional<VisionExecutorSettings>&
EngineSettings::GetVisionExecutorSettings() const {
  return vision_executor_settings_;
}

std::optional<VisionExecutorSettings>&
EngineSettings::GetMutableVisionExecutorSettings() {
  return vision_executor_settings_;
}

const std::optional<AudioExecutorSettings>&
EngineSettings::GetAudioExecutorSettings() const {
  return audio_executor_settings_;
}

std::optional<AudioExecutorSettings>&
EngineSettings::GetMutableAudioExecutorSettings() {
  return audio_executor_settings_;
}

// Benchmark parameters:
// Returns true if the benchmark is enabled.
bool EngineSettings::IsBenchmarkEnabled() const {
  return benchmark_params_.has_value();
}
// Returns the benchmark parameters.
const std::optional<proto::BenchmarkParams>&
EngineSettings::GetBenchmarkParams() const {
  return benchmark_params_;
}
// Returns the mutable benchmark parameters.
proto::BenchmarkParams& EngineSettings::GetMutableBenchmarkParams() {
  if (!benchmark_params_.has_value()) {
    benchmark_params_ = proto::BenchmarkParams();
  }
  return benchmark_params_.value();
}

const std::optional<proto::LlmMetadata>& EngineSettings::GetLlmMetadata()
    const {
  return metadata_;
}

std::ostream& operator<<(std::ostream& os, const EngineSettings& settings) {
  os << "EngineSettings: " << std::endl;
  os << "  MainExecutorSettings: " << settings.GetMainExecutorSettings();
  if (settings.GetLlmMetadata().has_value()) {
    os << "  LlmMetadata: " << settings.GetLlmMetadata().value().DebugString();
  } else {
    os << "  LlmMetadata: Not set" << std::endl;
  }
  if (settings.GetBenchmarkParams().has_value()) {
    os << "  BenchmarkParams: "
       << settings.GetBenchmarkParams().value().DebugString();
  } else {
    os << "  BenchmarkParams: Not set" << std::endl;
  }
  if (settings.GetVisionExecutorSettings().has_value()) {
    os << "  VisionExecutorSettings: "
       << settings.GetVisionExecutorSettings().value();
  } else {
    os << "  VisionExecutorSettings: Not set" << std::endl;
  }
  if (settings.GetAudioExecutorSettings().has_value()) {
    os << "  AudioExecutorSettings: "
       << settings.GetAudioExecutorSettings().value();
  } else {
    os << "  AudioExecutorSettings: Not set" << std::endl;
  }
  if (settings.GetMaxVisionTokensPerImage().has_value()) {
    os << "  MaxVisionTokensPerImage: "
       << settings.GetMaxVisionTokensPerImage().value() << std::endl;
  }
  if (settings.GetMinVisionTokensPerImage().has_value()) {
    os << "  MinVisionTokensPerImage: "
       << settings.GetMinVisionTokensPerImage().value() << std::endl;
  }
  os << "  ParallelFileSectionLoading: "
     << settings.GetParallelFileSectionLoading() << std::endl;
  os << "  SingleThreadedExecution: " << settings.GetSingleThreadedExecution()
     << std::endl;
  os << "  EnableDebugger: " << settings.GetEnableDebugger() << std::endl;
  return os;
}

std::optional<int> EngineSettings::GetMaxVisionTokensPerImage() const {
  return max_vision_tokens_per_image_;
}

void EngineSettings::SetMaxVisionTokensPerImage(
    int max_vision_tokens_per_image) {
  max_vision_tokens_per_image_ = max_vision_tokens_per_image;
}

std::optional<int> EngineSettings::GetMinVisionTokensPerImage() const {
  return min_vision_tokens_per_image_;
}

void EngineSettings::SetMinVisionTokensPerImage(
    int min_vision_tokens_per_image) {
  min_vision_tokens_per_image_ = min_vision_tokens_per_image;
}

proto::LlmMetadata& EngineSettings::GetMutableLlmMetadata() {
  if (!metadata_.has_value()) {
    metadata_ = proto::LlmMetadata();
  }
  return metadata_.value();
}

bool EngineSettings::GetParallelFileSectionLoading() const {
  return parallel_file_section_loading_;
}

void EngineSettings::SetParallelFileSectionLoading(
    bool parallel_file_section_loading) {
  parallel_file_section_loading_ = parallel_file_section_loading;
}

bool EngineSettings::GetSingleThreadedExecution() const {
  return single_threaded_execution_;
}

void EngineSettings::SetSingleThreadedExecution(
    bool single_threaded_execution) {
  single_threaded_execution_ = single_threaded_execution;
}

bool EngineSettings::GetEnableDebugger() const { return enable_debugger_; }

void EngineSettings::SetEnableDebugger(bool enable_debugger) {
  enable_debugger_ = enable_debugger;
}

SessionConfig SessionConfig::CreateDefault() {
  proto::SamplerParameters sampler_params;
  sampler_params.set_type(proto::SamplerParameters::TYPE_UNSPECIFIED);
  auto config = SessionConfig(sampler_params);
  config.SetNumOutputCandidates(1);
  // Default to -1 to indicate the start token is not set. This is to be
  // overridden by the EngineSettings.
  config.SetStartTokenId(-1);
  return config;
}

absl::Status SessionConfig::MaybeUpdateAndValidate(
    const EngineSettings& engine_settings) {
  if ((stop_token_ids_.empty()) &&
      !engine_settings.GetLlmMetadata().has_value()) {
    return absl::InvalidArgumentError(
        "Required: set stop tokens, or provide LlmMetadata.");
  }

  // Update the parameters from the engine settings when the LlmMetadata is
  // present.
  if (engine_settings.GetLlmMetadata().has_value()) {
    const auto llm_metadata = engine_settings.GetLlmMetadata().value();
    proto::SamplerParameters& sampler_params = GetMutableSamplerParams();
    // Fill in the sampler params that the session config leaves unset from
    // the engine settings (probably read from the model file).
    if (llm_metadata.has_sampler_params()) {
      sampler_params =
          MergeSamplerParams(llm_metadata.sampler_params(), sampler_params);
    }
    if (sampler_backend_ == Backend::UNSPECIFIED) {
      proto::SamplerParameters::Backend backend_to_use =
          sampler_params.backend();
      if (backend_to_use == proto::SamplerParameters::UNSPECIFIED &&
          llm_metadata.has_sampler_params()) {
        // Prefer the sampler backend from user-provided value, and only if the
        // user-provided value is unspecified, use the value from LlmMetadata.
        backend_to_use = llm_metadata.sampler_params().backend();
      }
      // If the sampler backend is still unspecified, then it will be set later
      // based on the main executor settings.
      if (backend_to_use != proto::SamplerParameters::UNSPECIFIED) {
        ABSL_ASSIGN_OR_RETURN(
            sampler_backend_,
            GetBackendFromString(
                proto::SamplerParameters::Backend_Name(backend_to_use)));
      }
    }

    // Set and validate the start token.
    if (start_token_id_ == -1) {
      if (llm_metadata.has_start_token()) {
        if (llm_metadata.start_token().token_ids().ids_size() > 1) {
          ABSL_LOG(WARNING) << "The start token has more than one token ids: ";
        }
        start_token_id_ = llm_metadata.start_token().token_ids().ids(0);
      }
    }

    // Set and validate the stop tokens.
    if (stop_token_ids_.empty()) {
      for (const auto& stop_token : llm_metadata.stop_tokens()) {
        if (stop_token.has_token_ids() &&
            stop_token.token_ids().ids_size() > 0) {
          std::vector<int> stop_token_ids(stop_token.token_ids().ids().begin(),
                                          stop_token.token_ids().ids().end());
          stop_token_ids_.push_back(stop_token_ids);
        }
      }
    }

    // Set the prompt template from LlmMetadata, if not provided in
    // SessionConfig.
    //
    // Hack: use the user field to check if the prompt template is being set.
    // To use the empty prompt_template, set the user field with empty prefix.
    //
    // TODO(b/439648399): Remove this logic when LiteRT-LM no longer use
    // template in Session level.
    if (!prompt_templates_.has_user() && llm_metadata.has_prompt_templates()) {
      prompt_templates_ = llm_metadata.prompt_templates();
    }

    if (llm_model_type_.model_type_case() ==
        proto::LlmModelType::MODEL_TYPE_NOT_SET) {
      llm_model_type_ = llm_metadata.llm_model_type();
    }

    if (llm_metadata.has_suppress_tokens() &&
        !llm_metadata.suppress_tokens().ids().empty()) {
      suppress_tokens_config_ = SuppressTokensConfig(absl::flat_hash_set<int>(
          llm_metadata.suppress_tokens().ids().cbegin(),
          llm_metadata.suppress_tokens().ids().cend()));
    }
  }

  // Validating the required fields are set correctly.
  if (stop_token_ids_.empty()) {
    return absl::InvalidArgumentError(
        "Stop tokens are required. Either set the stop token ids or "
        "provide "
        "a valid stop token in the model file/engine settings.");
  }
  if (num_output_candidates_ < 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Number of output candidates need to be at least 1, but got: ",
        num_output_candidates_));
  }
  // Runs after the merge above so that it also covers the model's defaults.
  ABSL_RETURN_IF_ERROR(ValidateSamplerParams(sampler_params_));
  const Backend main_backend =
      engine_settings.GetMainExecutorSettings().GetBackend();
  const auto registered_traits =
      ExecutorBackendRegistry::Instance().GetTraits(main_backend);

  // If the sampler backend is not specified, then use the same backend as the
  // main executor settings.
  if (sampler_backend_ == Backend::UNSPECIFIED) {
    if (registered_traits.has_value() &&
        registered_traits->default_sampler_backend != Backend::UNSPECIFIED) {
      sampler_backend_ = registered_traits->default_sampler_backend;
    } else if (main_backend == Backend::GPU) {
      sampler_backend_ = Backend::GPU;
    } else {
      sampler_backend_ = Backend::CPU;
    }
  }

  if (registered_traits.has_value()) {
    use_external_sampler_ = registered_traits->use_external_sampler;
  }

  // Fields of the speculative decoding config left unset inherit the engine's
  // configuration. Validation runs after the inheritance so that it also covers
  // an engine config that was not validated yet.
  if (!speculative_decoding_config_.mode.has_value()) {
    speculative_decoding_config_.mode =
        engine_settings.GetMainExecutorSettings()
            .GetEffectiveSpeculativeDecodingMode();
  }
  if (!speculative_decoding_config_.lenience.has_value()) {
    speculative_decoding_config_.lenience =
        engine_settings.GetSpeculativeDecodingConfig().lenience;
  }
  ABSL_RETURN_IF_ERROR(
      ValidateSpeculativeDecodingConfig(speculative_decoding_config_));
  ABSL_RETURN_IF_ERROR(ValidateSpeculativeDecodingWithBenchmarkParams(
      *speculative_decoding_config_.mode,
      engine_settings.GetBenchmarkParams()));

  ABSL_VLOG(5) << "The validated session config: " << *this;
  return absl::OkStatus();
}

SessionConfig::SessionConfig(const proto::SamplerParameters& sampler_params)
    : sampler_params_(sampler_params) {}

const proto::SamplerParameters& SessionConfig::GetSamplerParams() const {
  return sampler_params_;
}

proto::SamplerParameters& SessionConfig::GetMutableSamplerParams() {
  return sampler_params_;
}

const std::vector<std::vector<int>>& SessionConfig::GetStopTokenIds() const {
  return stop_token_ids_;
}

std::vector<std::vector<int>>& SessionConfig::GetMutableStopTokenIds() {
  return stop_token_ids_;
}

int SessionConfig::GetStartTokenId() const { return start_token_id_; }

void SessionConfig::SetStartTokenId(int start_token_id) {
  start_token_id_ = start_token_id;
}

int SessionConfig::GetNumOutputCandidates() const {
  return num_output_candidates_;
}

void SessionConfig::SetNumOutputCandidates(int num_output_candidates) {
  num_output_candidates_ = num_output_candidates;
}

const proto::PromptTemplates& SessionConfig::GetPromptTemplates() const {
  return prompt_templates_;
}

proto::PromptTemplates& SessionConfig::GetMutablePromptTemplates() {
  return prompt_templates_;
}

const proto::LlmModelType& SessionConfig::GetLlmModelType() const {
  return llm_model_type_;
}

proto::LlmModelType& SessionConfig::GetMutableLlmModelType() {
  return llm_model_type_;
}

const SuppressTokensConfig& SessionConfig::GetSuppressTokensConfig() const {
  return suppress_tokens_config_;
}

void SessionConfig::SetSuppressTokensConfig(
    const SuppressTokensConfig& suppress_tokens_config) {
  suppress_tokens_config_ = suppress_tokens_config;
}

std::shared_ptr<ScopedFile> SessionConfig::GetScopedLoraFile() const {
  return scoped_lora_file_;
}

void SessionConfig::SetScopedLoraFile(
    std::shared_ptr<ScopedFile> scoped_lora_file) {
  scoped_lora_file_ = std::move(scoped_lora_file);
}

std::shared_ptr<ScopedFile> SessionConfig::GetAudioScopedLoraFile() const {
  return scoped_audio_lora_file_;
}

void SessionConfig::SetAudioScopedLoraFile(
    std::shared_ptr<ScopedFile> scoped_audio_lora_file) {
  scoped_audio_lora_file_ = std::move(scoped_audio_lora_file);
}

std::ostream& operator<<(std::ostream& os, const SessionConfig& config) {
  os << "SessionConfig: " << std::endl;
  os << "  AudioModalityEnabled: " << config.AudioModalityEnabled()
     << std::endl;
  os << "  VisionModalityEnabled: " << config.VisionModalityEnabled()
     << std::endl;
  os << "  EnableAudioSessionAdvanced: " << config.EnableAudioSessionAdvanced()
     << std::endl;
  os << "  SamplerParams: " << config.GetSamplerParams().DebugString()
     << std::endl;
  os << "  SamplerBackend: " << config.GetSamplerBackend() << std::endl;
  os << "  StartTokenId: " << config.GetStartTokenId() << std::endl;
  os << "  StopTokenIds: " << std::endl;
  for (const auto& stop_token_ids : config.GetStopTokenIds()) {
    os << "    " << stop_token_ids << std::endl;
  }
  os << "  NumOutputCandidates: " << config.GetNumOutputCandidates()
     << std::endl;
  os << "  LlmModelType: " << config.GetLlmModelType().DebugString()
     << std::endl;
  os << "  PromptTemplates: " << config.GetPromptTemplates().DebugString()
     << std::endl;
  os << "  ApplyPromptTemplatesInSession: "
     << config.GetApplyPromptTemplateInSession() << std::endl;
  os << "  ScopedLoraFile: "
     << (config.GetScopedLoraFile() != nullptr ? "Present" : "Not present")
     << std::endl;
  os << "  ScopedAudioLoraFile: "
     << (config.GetAudioScopedLoraFile() != nullptr ? "Present" : "Not present")
     << std::endl;
  os << "  SpeculativeDecodingConfig: " << config.GetSpeculativeDecodingConfig()
     << std::endl;
  return os;
}

Backend SessionConfig::GetSamplerBackend() const { return sampler_backend_; }
void SessionConfig::SetSamplerBackend(Backend sampler_backend) {
  sampler_backend_ = sampler_backend;
}

}  // namespace litert::lm
