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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_ENGINE_SETTINGS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_ENGINE_SETTINGS_H_

#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/executor/audio/audio_executor_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/vision/vision_executor_settings.h"
#include "runtime/proto/engine.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/scoped_file.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {

// Note for development conventions:
// 1. Any optional field should use std::optional.
// 2. All member variables should be private and have their corresponding
// getters and setters.
// 3. For basic types, e.g. int, float, bool, etc., the getters and setters
// should be Get*() and Set*().
// 4. For complex types, e.g. proto::BenchmarkParams, the getters and setters
// should be Get*() and GetMutable*().
// 5. For optional fields, the mutable getter should create a default instance
// if the field is not set. But the non-mutable getter should return a
// const reference to the std::optional<T> field.

// Settings used for initializing LiteRT LM Engine.
// This class encapsulates the model-specific settings that are used for
// initializing the LiteRT LM. These settings are typically fixed for a given
// model and are not expected to change during the inference process.
//
// This class is used to initialize the LiteRT LM Engine. The user should
// create an EngineSettings object and then call the MaybeUpdateAndValidate()
// method to validate the settings. If the validation fails, the user should
// not use the EngineSettings object.
//
// Example:
//
//   ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
//                    ModelAssets::Create(model_path));
//   ABSL_ASSIGN_OR_RETURN(EngineSettings engine_settings,
//                    EngineSettings::CreateDefault(model_assets));
//    ...initialize the Engine...
//   ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Engine> engine,
//                    Engine::CreateEngine(engine_settings));
// TODO(b/397975034) Add overloading << operator for debugging.
class EngineSettings {
 public:
  // Creates a default EngineSettings with the given model assets and specified
  // backend.
  //
  // If `backend` is `Backend::UNSPECIFIED` (the default), the engine picks the
  // platform default from `GetDefaultBackend()`: CPU, or GPU on Web. A GPU
  // backend (explicit or default) becomes GPU_ARTISAN for Artisan models.
  // Leaving `vision_backend` or `audio_backend` unset turns that modality off.
  // See g3doc/backend_selection.md.
  static absl::StatusOr<EngineSettings> CreateDefault(
      ModelAssets model_assets, Backend backend = Backend::UNSPECIFIED,
      std::optional<Backend> vision_backend = std::nullopt,
      std::optional<Backend> audio_backend = std::nullopt,
      std::optional<Backend> sampler_backend = std::nullopt);

  // Updates the EngineSettings fields by loading the metadata from the model
  // assets. The function also validates to check if all of the required fields
  // are set correctly. Returns an error if the validation fails.
  absl::Status MaybeUpdateAndValidate(
      support::Tokenizer* tokenizer,
      const proto::LlmMetadata* absl_nullable metadata_from_file,
      absl::string_view input_prompt_as_hint = "",
      const std::optional<std::string>& text_backend_constraint = std::nullopt,
      const std::optional<std::string>& vision_backend_constraint =
          std::nullopt,
      const std::optional<std::string>& audio_backend_constraint = std::nullopt,
      const std::optional<std::string>& text_prefer_activation_type =
          std::nullopt,
      const std::optional<std::string>& vision_prefer_activation_type =
          std::nullopt,
      const std::optional<std::string>& audio_prefer_activation_type =
          std::nullopt);

  // Returns the LlmExecutorSettings.
  const LlmExecutorSettings& GetMainExecutorSettings() const;
  // Returns the mutable LlmExecutorSettings.
  LlmExecutorSettings& GetMutableMainExecutorSettings();

  // Experimental, for debugging only: overrides the main GPU executor's
  // periodic flush interval, in kernels. 0 leaves flush scheduling to the GPU
  // backend. If this is not called, the model's default interval applies.
  // Returns InvalidArgumentError if `size` is negative or if the main
  // executor's backend is not GPU.
  absl::Status SetExperimentalGpuKernelBatchSize(int size);

  // Returns the VisionExecutorSettings for the vision model.
  const std::optional<VisionExecutorSettings>& GetVisionExecutorSettings()
      const;
  // Returns the mutable VisionExecutorSettings for the vision model.
  std::optional<VisionExecutorSettings>& GetMutableVisionExecutorSettings();

  // Returns the AudioExecutorSettings for the audio model.
  const std::optional<AudioExecutorSettings>& GetAudioExecutorSettings() const;
  // Returns the mutable AudioExecutorSettings for the audio model.
  std::optional<AudioExecutorSettings>& GetMutableAudioExecutorSettings();

  // Benchmark parameters:
  // Returns true if the benchmark is enabled.
  bool IsBenchmarkEnabled() const;
  // Returns the benchmark parameters.
  const std::optional<proto::BenchmarkParams>& GetBenchmarkParams() const;
  // Returns the mutable benchmark parameters.
  proto::BenchmarkParams& GetMutableBenchmarkParams();

  // Returns the LlmMetadata parameters.
  const std::optional<proto::LlmMetadata>& GetLlmMetadata() const;
  // Returns the mutable LlmMetadata parameters. Note that is the metadata_ is
  // not set (i.e. std::nullopt), then the default LlmMetadata will be
  // created and returned.
  proto::LlmMetadata& GetMutableLlmMetadata();

  // Returns true if the engine may load different sections of the litertlm file
  // in parallel.
  bool GetParallelFileSectionLoading() const;
  // Sets whether the engine should load different sections of the litertlm file
  // in parallel.
  void SetParallelFileSectionLoading(bool parallel_file_section_loading);

  // Returns true if the engine should run tasks in a single thread. Defaults
  // to false. Typically enabled when running in Wasm (and required for wasm
  // without pthreads).
  bool GetSingleThreadedExecution() const;
  // Sets whether the engine should run tasks in a single thread. Defaults to
  // false.
  void SetSingleThreadedExecution(bool single_threaded_execution);

  // Experimental: whether the AI Edge Debugger is enabled. Defaults to false.
  // Requires a real main-executor cache dir (`MaybeUpdateAndValidate()` fails
  // otherwise). See
  // `litert_lm_experimental_engine_settings_set_enable_debugger` in
  // c/experimental.h for details.
  bool GetEnableDebugger() const;
  // Sets whether the AI Edge Debugger is enabled for the engine.
  void SetEnableDebugger(bool enable_debugger);

  // Desired maximum number of vision tokens generated per image. If set,
  // the engine will automatically select vision encoder (and adapter)
  // signatures with capacity up to this length and the smallest signature that
  // fits it.
  std::optional<int> GetMaxVisionTokensPerImage() const;
  void SetMaxVisionTokensPerImage(int max_vision_tokens_per_image);

  // Smallest vision signature capacity to load, or std::nullopt for no
  // minimum. Smaller signatures are skipped to save memory. On web, the engine
  // defaults this to the max, so only one signature is loaded.
  std::optional<int> GetMinVisionTokensPerImage() const;
  // Must be non-negative and not exceed the max vision tokens per image.
  void SetMinVisionTokensPerImage(int min_vision_tokens_per_image);

  // Default speculative decoding (MTP) configuration for the sessions of the
  // engine. Each session can override any field with
  // `SessionConfig::SetSpeculativeDecodingConfig()`.
  //
  // `mode`:
  // - std::nullopt (default): kOff, unless the deprecated
  //   `AdvancedSettings::enable_speculative_decoding` is true, which means
  //   kOn.
  // - kOff: sessions don't speculate unless they request it.
  // - kOn / kAdaptive: the MTP drafter is loaded when the engine is created,
  //   and sessions use this mode unless they request another one.
  //
  // The settings are stored in the main executor settings.
  const SpeculativeDecodingConfig& GetSpeculativeDecodingConfig() const;
  void SetSpeculativeDecodingConfig(
      const SpeculativeDecodingConfig& speculative_decoding_config);

 private:
  explicit EngineSettings(
      LlmExecutorSettings executor_settings,
      std::optional<VisionExecutorSettings> vision_executor_settings,
      std::optional<AudioExecutorSettings> audio_executor_settings,
      std::optional<proto::BenchmarkParams> benchmark_params = std::nullopt);

  // Settings for the main executor.
  LlmExecutorSettings main_executor_settings_;

  // Settings for the vision executor.
  std::optional<VisionExecutorSettings> vision_executor_settings_;

  // Settings for the audio executor.
  std::optional<AudioExecutorSettings> audio_executor_settings_;

  // Parameters used to configure the benchmarking process.
  std::optional<proto::BenchmarkParams> benchmark_params_;

  // Default metadata for the model. This is loaded from the model assets (if
  // present).
  std::optional<proto::LlmMetadata> metadata_;

  // Whether the engine should load different sections of the litertlm file in
  // parallel.
  bool parallel_file_section_loading_ = true;

  // Whether the advanced engine should run tasks in a single thread.
  bool single_threaded_execution_ = false;

  // Whether the AI Edge Debugger is enabled.
  bool enable_debugger_ = false;

  // Desired maximum number of vision tokens generated per image.
  std::optional<int> max_vision_tokens_per_image_;

  // Smallest vision signature capacity to load.
  std::optional<int> min_vision_tokens_per_image_;
};
std::ostream& operator<<(std::ostream& os, const EngineSettings& settings);

// Configurations used for the session.
// This class encapsulates the session-specific configurations that are used for
// creating a LiteRT LM session.
class SessionConfig {
 public:
  // Creates a default SessionConfig.
  static SessionConfig CreateDefault();

  // Updates the SessionConfig fields from the EngineSettings when not set. The
  // function also validates to check if all of the required fields are set
  // correctly. Returns an error if the validation fails.
  absl::Status MaybeUpdateAndValidate(const EngineSettings& engine_settings);

  // Configures the audio modality in the session.
  bool AudioModalityEnabled() const { return audio_modality_enabled_; }
  void SetAudioModalityEnabled(bool enable_audio_modality) {
    audio_modality_enabled_ = enable_audio_modality;
  }

  // Configures the vision modality in the session.
  bool VisionModalityEnabled() const { return vision_modality_enabled_; }
  void SetVisionModalityEnabled(bool enable_vision_modality) {
    vision_modality_enabled_ = enable_vision_modality;
  }

  // Configures whether to instantiate AudioSessionAdvanced.
  bool EnableAudioSessionAdvanced() const {
    return enable_audio_session_advanced_;
  }
  void SetEnableAudioSessionAdvanced(bool enable_audio_session_advanced) {
    enable_audio_session_advanced_ = enable_audio_session_advanced;
  }

  // Sampler parameters:
  // Getters for the sampler parameters. `MaybeUpdateAndValidate` fills the
  // fields left unset (a `TYPE_UNSPECIFIED` type, unset `k`, `p`,
  // `temperature`, and `seed`, and an `UNSPECIFIED` backend) from the model's
  // sampler parameters in `LlmMetadata`; the fields that are set override only
  // themselves.
  const proto::SamplerParameters& GetSamplerParams() const;
  proto::SamplerParameters& GetMutableSamplerParams();

  // Stop token ids:
  // Getters for the stop token ids.
  const std::vector<std::vector<int>>& GetStopTokenIds() const;
  std::vector<std::vector<int>>& GetMutableStopTokenIds();

  // Set the start token ids.
  int GetStartTokenId() const;
  void SetStartTokenId(int start_token_id);

  // Number of output candidates:
  // Getters for the number of output candidates.
  int GetNumOutputCandidates() const;
  void SetNumOutputCandidates(int num_output_candidates);

  // Sampler backend:
  // Getters for the backend of the sampler.
  Backend GetSamplerBackend() const;
  void SetSamplerBackend(Backend sampler_backend);

  // Prompt templates:
  // Getters for the prompt templates.

  const proto::PromptTemplates& GetPromptTemplates() const;
  proto::PromptTemplates& GetMutablePromptTemplates();

  // Llm model type:
  // Getters for the LLM model type.
  const proto::LlmModelType& GetLlmModelType() const;
  proto::LlmModelType& GetMutableLlmModelType();

  // Suppress tokens config:
  // Getters for the suppress tokens config.
  const SuppressTokensConfig& GetSuppressTokensConfig() const;
  void SetSuppressTokensConfig(
      const SuppressTokensConfig& suppress_tokens_config);

  // Whether to apply the basic prompt templates in the session.
  bool GetApplyPromptTemplateInSession() const {
    return apply_prompt_template_in_session_;
  }
  void SetApplyPromptTemplateInSession(bool apply_prompt_template_in_session) {
    apply_prompt_template_in_session_ = apply_prompt_template_in_session;
  }

  // Whether to use external sampler.
  bool UseExternalSampler() const { return use_external_sampler_; }
  void SetUseExternalSampler(bool use_external_sampler) {
    use_external_sampler_ = use_external_sampler;
  }

  // Scoped LoRA file:
  // Getters for the scoped LoRA file.
  std::shared_ptr<ScopedFile> GetScopedLoraFile() const;
  void SetScopedLoraFile(std::shared_ptr<ScopedFile> scoped_lora_file);

  // Scoped Audio LoRA file:
  // Getters for the scoped audio LoRA file.
  std::shared_ptr<ScopedFile> GetAudioScopedLoraFile() const;
  void SetAudioScopedLoraFile(
      std::shared_ptr<ScopedFile> scoped_audio_lora_file);

  // The maximum number of tokens to generate in a single request. For thinking
  // models, both thinking (reasoning) tokens and the final response tokens
  // count towards this limit:
  int GetMaxOutputTokens() const { return max_output_tokens_; }
  void SetMaxOutputTokens(int max_output_tokens) {
    max_output_tokens_ = max_output_tokens;
  }

  // Speculative decoding (MTP) configuration for the session. Fields left
  // unset inherit the engine's configuration
  // (`EngineSettings::GetSpeculativeDecodingConfig()`) when the session is
  // created; `MaybeUpdateAndValidate()` fills them in.
  //
  // `mode`:
  // - std::nullopt (default): inherits the engine's mode (kOff by default).
  // - kOff: never speculate, even if the engine speculates by default.
  // - kOn: speculate on every decode step.
  // - kAdaptive: speculate only while it is measured to be faster than plain
  //   decoding, including under decoding constraints (e.g. a constrained
  //   decoder, a repetition penalty or a thinking budget). Adaptive gating is
  //   best effort:
  //   - If the model has no usable MTP drafter, the session decodes plainly
  //     instead of failing (kOn fails).
  //   - The NPU executor does not support gating and speculates on every step,
  //     like kOn.
  //
  // Caveats:
  // - Lazy loading: If the engine's mode is kOff (the MTP drafter was not
  //   loaded at startup), kOn and kAdaptive lazily load the MTP drafter on the
  //   first session request that requires it (CPU/GPU only). This may incur a
  //   one-time initialization latency and requires that the model asset
  //   package contains MTP drafter artifacts. Lazy loading is not available
  //   on the GPU_ARTISAN executor (kOn fails and kAdaptive falls back to plain
  //   decoding unless the engine's mode is kOn or kAdaptive), on the NPU
  //   executor (the session decodes plainly), or when the engine streams the
  //   model weights at creation, which skips the drafter weights.
  // - Batching: Speculative decoding (MTP) only supports a single output head
  //   (batch size 1).
  //
  // `lenience`: see `SpeculativeDecodingConfig::lenience`. std::nullopt
  // inherits the engine's lenience (exact by default). Validated in
  // `MaybeUpdateAndValidate()`.
  const SpeculativeDecodingConfig& GetSpeculativeDecodingConfig() const {
    return speculative_decoding_config_;
  }
  void SetSpeculativeDecodingConfig(
      const SpeculativeDecodingConfig& speculative_decoding_config) {
    speculative_decoding_config_ = speculative_decoding_config;
  }

 private:
  // Private constructor for the SessionConfig. The user should use the
  // CreateDefault() method to create a SessionConfig.
  explicit SessionConfig(const proto::SamplerParameters& sampler_params);

  // Whether to enable audio modality in the session.
  bool audio_modality_enabled_ = false;

  // Whether to enable vision modality in the session.
  bool vision_modality_enabled_ = false;

  // Whether to instantiate AudioSessionAdvanced instead of SessionAdvanced.
  bool enable_audio_session_advanced_ = false;

  // Parameters used to configure the sampling process.
  proto::SamplerParameters sampler_params_;

  // Stop token ids for the session. Note that the stop token could be a
  // sequence of token ids (as opposed to a single token id). The first
  // dimension is the index of the stop token in the session, and the second
  // dimension is the sequence of token ids that constitutes the stop token.
  std::vector<std::vector<int>> stop_token_ids_;

  // Start token id for the session.
  int start_token_id_ = -1;

  // Prompt templates for the session. This is loaded from the model assets (if
  // present).
  proto::PromptTemplates prompt_templates_;

  // Llm model type for the session. This is loaded from the model assets (if
  // present).
  proto::LlmModelType llm_model_type_;

  // Suppress tokens config for the session. This is loaded from the model
  // assets (if present).
  SuppressTokensConfig suppress_tokens_config_ =
      SuppressTokensConfig::Default();

  // The number of output candidates to generate. Default value is 1 and setting
  // it to a value greater than 1 will require the model to support batching.
  int num_output_candidates_ = 1;

  // Backend to use for sampling.
  Backend sampler_backend_ = Backend::UNSPECIFIED;

  // Whether to apply the prompt templates in the session.
  bool apply_prompt_template_in_session_ = true;

  // Whether to use external sampler.
  // notice: this is only used in advanced engine.
  bool use_external_sampler_ = false;

  // Scoped file for the LoRA weights.
  std::shared_ptr<ScopedFile> scoped_lora_file_;

  // Scoped file for the Audio LoRA weights.
  std::shared_ptr<ScopedFile> scoped_audio_lora_file_;

  // The maximum number of tokens to generate in a single request. This limits
  // the number of decoding steps for a request, as opposed to
  // LlmExecutorSettings::GetMaxNumTokens(), which limits the total number of
  // tokens (input + output) stored in the KV cache over the lifetime of a
  // session.
  int max_output_tokens_ = std::numeric_limits<int>::max();

  // Speculative decoding configuration for the session.
  // By default, every field is unset (inherits the engine's configuration).
  SpeculativeDecodingConfig speculative_decoding_config_;
};

std::ostream& operator<<(std::ostream& os, const SessionConfig& config);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_ENGINE_SETTINGS_H_
