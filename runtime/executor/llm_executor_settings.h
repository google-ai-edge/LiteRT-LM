// Copyright 2024 The ODML Authors.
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

#ifndef THIRD_PARTY_ODML_LITE_RT_LLM_EXECUTOR_LLM_EXECUTOR_SETTINGS_H_
#define THIRD_PARTY_ODML_LITE_RT_LLM_EXECUTOR_LLM_EXECUTOR_SETTINGS_H_

#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/log/log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/mtp_gating_policy.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/ynnpack_mode.h"

namespace litert {
class TensorBuffer;
}  // namespace litert

namespace litert::lm {

class Sampler;

// KV cache quantization type on global attention layers for supported models.
enum class KvCacheType {
  DEFAULT = 0,
  INT8 = 1,
};
std::ostream& operator<<(std::ostream& os, const KvCacheType& kv_cache_type);

struct GpuArtisanConfig {
  // Number of output candidates.
  uint32_t num_output_candidates = 1;

  // Whether to wait for weight uploads before prefilling.
  bool wait_for_weight_uploads = false;

  // Number of decode steps per sync. Used by GPU only.
  //
  // Increasing the value might give better performance but can break logit
  // processing features like repeated token penalties, and constrained
  // decoding. Only increase if you are not using those.
  uint32_t num_decode_steps_per_sync = 1;

  // Sequence batch size for encoding. Used by GPU only. Number of input
  // tokens to process at a time for batch processing. Setting this value to 1
  // means both the encoding and decoding share the same graph of sequence
  // length of 1. Setting this value to 0 means the batch size will be
  // optimized programmatically.
  uint32_t sequence_batch_size = 0;

  // The supported lora ranks for the base model. Used by GPU only. By default
  // it will be empty, meaning not supporting any lora ranks.
  std::vector<uint32_t> supported_lora_ranks = {};

  // Maximum top k, which is the max Top-K value supported for all
  // sessions created with the engine, used by GPU only. If a session with
  // Top-K value larger than this is being asked to be created, it will be
  // rejected(throw error). The max top k will be 64, which means limited
  // sampling is supported by default.
  uint32_t max_top_k = 64;

  // Enables decode logits.
  // AiCore uses decode logits, so this is enabled for AiCore.
  // LLM Engine defaults to disabling decode logits.
  bool enable_decode_logits = false;

  // Enables external embeddings.
  // AiCore uses external embeddings, so this is enabled for AiCore.
  // LLM Engine defaults to disabling external embeddings.
  bool enable_external_embeddings = false;

  // Whether the submodel should be used if available.
  bool use_submodel = false;

  // Whether to prefer texture weights over buffers.
  // We default to buffer weights on Apple platforms, and textures otherwise.
  // MLDrift often overrides this internally, so this default is more for code
  // consistency, since it should match LiteRT-LM's settings in other locations,
  // like litert_lm/runtime/executor/litert_compiled_model_executor_utils.cc.
#ifdef __APPLE__
  bool prefer_texture_weights = false;
#else
  bool prefer_texture_weights = true;
#endif  // __APPLE__

  // Whether the backend should directly map host memory to the GPU if possible.
  bool set_enable_host_mapped_pointer = true;

  // Performs f32 convolutions instead of any 8 bit convolutions.
  bool disallow_8bit_convs = true;

  // For low GPU memory with long contexts, use minimally sized ringbuffers for
  // local attention. Prevents instantaneous rewinding, but saves a lot of
  // memory, especially for large models.
  bool use_autosized_ringbuffers = false;

  // Target size in MiB for splitting multi-token GQA prefill attention scores
  // across query-head chunks to reduce peak intermediate score buffer size.
  // Negative values disable chunking, 0 (default) autosizes up to 768 MiB based
  // on available GPU memory (using 768 MiB when GPU memory is unknown), and
  // positive values specify an explicit per-chunk target in MiB.
  int32_t head_chunked_attention_mib = 0;

  // KV cache quantization type on global attention layers for supported models
  // when static range quantization is not used.
  KvCacheType kv_cache_type = KvCacheType::DEFAULT;

  // Default and maximum number of draft tokens for speculative decoding.
  static constexpr uint32_t kDefaultNumDraftTokens = 3;
  static constexpr uint32_t kMaxNumDraftTokens = 16;

  // Number of draft tokens for speculative decoding, in
  // [1, kMaxNumDraftTokens]. 0 uses the model's configured draft count when
  // present, otherwise kDefaultNumDraftTokens.
  uint32_t num_draft_tokens = 0;
};

std::ostream& operator<<(std::ostream& os, const GpuArtisanConfig& config);

struct GpuConfig {
  // Maximum top k, which is the max Top-K value supported for all
  // sessions created with the engine, used by GPU only. If a session with
  // Top-K value larger than this is being asked to be created, it will be
  // rejected(throw error). The default max top k will be 64, which
  // means limited sampling is supported for any sessions created with
  // this engine.
  uint32_t max_top_k = 64;

  // Whether to use external tensor mode.
  bool external_tensor_mode = false;
};
std::ostream& operator<<(std::ostream& os, const GpuConfig& config);

struct CpuConfig {
  // The increment size of the kv-cache. This is used by dynamically exported
  // models. Each time during decode, the kv-cache size is increased by this
  // size.
  uint32_t kv_increment_size = 16;

  // The maximum number of tokens to process in a single prefill chunk. This
  // setting is only applicable to dynamically exported models. Using smaller
  // chunk sizes can reduce peak memory usage and allow for more timely
  // cancellation of long input sequences. A value of -1 indicates that no
  // chunking is applied, and the entire prefill is processed at once.
  int prefill_chunk_size = -1;

  // Number of threads. The default value is 4.
  uint32_t number_of_threads = 4;

  // Whether YNNPACK should delegate supported operations before XNNPACK.
  // Can be true (on), false (off), or auto (enabled only for non-Gemma models
  // if SDPA ops are present and odml.fused_sdpa_cache_update is absent). Auto
  // enables YNNPACK only in builds that have it, i.e. built with
  // --define=litert_enable_ynnpack=true. Other builds keep using XNNPACK. On
  // iOS, auto keeps using XNNPACK.
  YnnpackMode enable_ynnpack = YnnpackMode::kAuto;
};
std::ostream& operator<<(std::ostream& os, const CpuConfig& config);

struct NpuConfig {
  // Whether the NPU backend is using LiteRT's generic compiler-plugin path
  // instead of the specialized TF_LITE_AUX NPU executor.
  bool use_generic_litert_compiler_plugin = false;

  // For the following NPU options, std::nullopt means "not set by the user":
  // the value is then taken from the model's LlmNpuExecutorMetadata if present
  // (see LlmExecutorSettings::ResolveNpuSettings), and otherwise treated as
  // false.

  // Whether to use NEON optimizations for greedy sampling on NPU.
  std::optional<bool> enable_neon_for_npu_greedy_sampling = std::nullopt;

  // Whether to use manual mask update logic on NPU.
  std::optional<bool> use_hw_masking_for_npu = std::nullopt;

  // Whether to use manual KV-cache update logic on NPU.
  std::optional<bool> use_hw_cache_update_for_npu = std::nullopt;

  // Whether to use manual per-layer embedding lookup on NPU.
  std::optional<bool> use_hw_ple_for_npu = std::nullopt;

  // Whether to enable non-greedy CPU sampling (e.g., TOP_P) inside the NPU
  // executor when non-greedy sampler parameters are configured. Defaults to
  // false (greedy) when unset in both user config and model metadata.
  std::optional<bool> enable_npu_non_greedy_sampling = std::nullopt;

  // Whether enable debug logging for NPU.
  bool enable_npu_debug_logging = false;

  // The following two settings only apply to models exported with a dynamic
  // (resizable) KV cache. They are ignored for static models.
  //
  // Number of tokens the KV cache is allocated for when the executor is
  // created.
  // - 0 (default): allocate the full `max_num_tokens` up front, so that all
  //   tensor allocation cost is paid during executor initialization.
  // - > 0: allocate only this many tokens initially and grow the KV cache on
  //   demand during prefill/decode, bounded by `max_num_tokens`. Growing
  //   re-allocates the KV cache buffers and migrates the already processed
  //   tokens, which adds latency to the prefill/decode call that triggers it.
  // The actual allocation may be larger than requested due to hardware
  // bucketing. The KV cache is never shrunk automatically.
  int dynamic_kv_cache_initial_size = 0;

  // Minimum number of tokens by which the dynamic KV cache is grown whenever it
  // runs out of capacity (only used when `dynamic_kv_cache_initial_size` > 0).
  // Larger values reduce the number of re-allocations at the cost of memory.
  int dynamic_kv_cache_growth_step = 512;
};
std::ostream& operator<<(std::ostream& os, const NpuConfig& config);

// Key-value configuration for dynamically registered custom executor backends.
// Unlike built-in backend configs, `CustomBackendConfig` starts empty so
// user-specified options are forwarded directly to the custom backend without
// intermediate core overrides.
struct CustomBackendConfig {
  absl::flat_hash_map<std::string, std::string> options;

  void SetOption(absl::string_view key, absl::string_view value) {
    options[std::string(key)] = std::string(value);
  }

  std::optional<absl::string_view> GetOption(absl::string_view key) const {
    auto it = options.find(key);
    if (it == options.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  // Parses "key=value" entries and inserts them into `options`.
  absl::Status SetOptionsFromStrings(
      const std::vector<std::string>& key_value_pairs);
};
std::ostream& operator<<(std::ostream& os, const CustomBackendConfig& config);

// Optional advanced settings for the LLM executor.
struct AdvancedSettings {
  // Ordered set of the maximum number of prefill tokens processed at once when
  // the graph has dynamic prefill lengths.
  std::set<int> prefill_batch_sizes;

  // The number of output candidates, or the decode batch size.
  int num_output_candidates = 1;

  // Whether to configure magic numbers when the model contains magic numbers.
  // Magic number for the context length will be replaced with max_num_tokens_
  // in LlmExecutorSettings.
  // Magic numbers of the prefill lengths will be replaced with the
  // prefill_batch_sizes above with best match which means, a subgraph of
  // prefill will be chosen to have the smallest magic number greater than or
  // equal to the given prefill batch size.
  // By default, replacements must be less than their magic numbers.
  // Otherwise, default values less than magic numbers will be used that are
  // chosen by some heuristics.
  bool configure_magic_numbers = true;

  // Experimental: allow max_num_tokens_ to exceed the exported context magic
  // number. Only the context dimension may grow; prefill and decode batch
  // limits still apply. The caller must ensure the model supports the requested
  // positions. LiteRT rejects expansion of undersized constant buffers.
  bool allow_context_length_expansion = false;

  // Whether to verify magic numbers when the model contains magic numbers and
  // test signatures.
  // If true, the subgraphs replacing magic numbers with real dimensions must be
  // the same as or supersets of the subgraphs in test signatures of the same
  // dimensions.
  bool verify_magic_numbers = false;

  // Whether to clear kv cache before the first prefill step which may help to
  // disclose any issues related to kv cache.
  // When mask is in floating point and KV cache is not cleared, some
  // uninitialized values in KV cache, .e.g. NaN, may disrupt calculations
  // improperly.
  // Disable it if it's safe to keep the KV cache uninitialized, e.g. quantized,
  // so, they can't be NaN.
  bool clear_kv_cache_before_prefill = true;

  // For debugging purpose, the number of values at the beginning of logits, in
  // the middle of logits, and at the end of logits to print after each decode
  // step. If 0, disables printing logits.
  uint32_t num_logits_to_print_after_decode = 0;

  // If true, the GPU backend will madvise the original shared tensors after
  // use.
  bool gpu_madvise_original_shared_tensors = true;

  // If true, the GPU backend will use MTLResidencySet to prevent memory
  // swapping on macOS.
  bool gpu_enable_metal_residency_set = false;

  // If true, the executor is running a benchmark.
  bool is_benchmark = false;

  // If true, the executor enables per-op profiling.
  bool enable_profiling = false;

  // Preferred WebGPU device name substring, case-insensitive.
  // If not empty, the adapter which the device name contains the substring will
  // be chosen.
  // If empty, the device will be determined by other factors.
  std::string preferred_device_substr;

  // Number of threads for WebGPU weight upload. -1 means it's determined by
  // the runtime.
  int num_threads_to_upload = -1;
  // Number of threads for WebGPU kernel shader compilation. -1 means it's
  // determined by the runtime.
  int num_threads_to_compile = -1;
  // Number of future steps for which the GPU backend (WebGPU or Vulkan)
  // encodes command buffers ahead of time. -1 uses the LiteRT-LM default
  // (currently 2, see CreateCompilationOptions). 0 disables the preparation,
  // which avoids redundant encoding when other inference contexts dispatch on
  // the same GPU environment between steps (e.g. streaming ASR).
  int num_steps_of_command_buffer_preparations = -1;

  // If true, the executor will convert weights on GPU.
  // It is not supported by the all backends so this flag is ignored when using
  // non-OpenCL and non-WebGPU backends.
  bool convert_weights_on_gpu = true;

  // If false, the executor does not wait for weights conversion on GPU to
  // complete during benchmark. It's meaningful only when both is_benchmark and
  // convert_weights_on_gpu are true.
  bool wait_for_weights_conversion_complete_in_benchmark = true;

  // If true (by default), the executor enables Vulkan kernel shader
  // optimization.
  // Some GPU backends like Vulkan don't get much performance benefit from the
  // shader optimization but just increase initialization time with longer
  // shader compilation time.
  bool optimize_shader_compilation = true;

  // If true, the executor only cache the compiled shaders. If false, gpu graph
  // info including work group sizes (and compiled shaders depending on backend,
  // e.g. OpenCL includes compiled shaders, but WebGPU doesn't) will be cached.
  bool cache_compiled_shaders_only = false;

  // If true (by default), the executor enables constant tensor sharing.
  // Some GPU backends like Vulkan may degrade the performance when constant
  // tensor sharing is enabled.
  bool share_constant_tensors = true;

  // If true and the sampler supports, the sampler manipulates decode input
  // tensors including tokens, positions, and mask.
  bool sampler_handles_input = true;

  // If true, the executor allows src quantized fc conv ops on the GPU.
  // This feature is only supported by some GPUs. It can greatly improve
  // performance at the risk of reducing quality.
  std::optional<bool> allow_src_quantized_fc_conv_ops;

  // If true, the executor hints waiting for completion. This is to wait for all
  // the enqueued commands to be completed after each invoke.
  // This feature is only applied to the OpenCL backend and the goal is to fix
  // a known quality issue on AMD and Mali GPUs.
  // This flag is by default nullopt, which means the decision is made by the
  // runtime.
  // And for runtime, by default, it is false. But if we are running a Generic
  // model (most OSS models) on AMD or Mali GPU, we would set this flag to true.
  std::optional<bool> hint_waiting_for_completion;

  // If true, the GPU context priority will be set to low.
  // This flag is by default nullopt, which means the decision is made by the
  // runtime.
  // And for runtime, by default, it is false. If we are running a Generic model
  // (most OSS models), we would set this flag to true to ensure smooth UI.
  std::optional<bool> gpu_context_low_priority;

  // Deprecated: set the speculative decoding mode with
  // `EngineSettings::SetSpeculativeDecodingConfig()` (or
  // `LlmExecutorSettings::SetSpeculativeDecodingConfig()`) instead. Read only
  // when that config sets no mode: true is equivalent to
  // `SpeculativeDecodingMode::kOn` and false to
  // `SpeculativeDecodingMode::kOff`.
  [[deprecated(
      "Use EngineSettings::SetSpeculativeDecodingConfig() instead.")]] bool
      enable_speculative_decoding = false;

  // If true, the executor disables delegate clustering. Can be useful for cases
  // where the default model delegate partitioning is not optimal.
  bool disable_delegate_clustering = false;

  // If > 0, specifies the batch size of kernels (ops) for GPU flushing. This is
  // to flush the enqueued commands periodically to ensure smooth UI.
  // This feature is by default not enabled. Applications can enable it by
  // setting a positive value. Based on the experiments on runtime, the value
  // should be set to a smaller positive numbers (e.g. 4) for applications that
  // are sensitive to UI stuttering.
  // Currently, if this is not set, and we are running a Generic model (most
  // OSS models), we would set this flag to 4 to ensure smooth UI.
  std::optional<int> hint_kernel_batch_size;

  // If true, the executor will return an error if an invalid token id is
  // sampled during decoding. If false, the llm executor will continue decoding
  // with the invalid token id, which helps batch decoding to continue even if
  // some of the candidates have EOS token.
  // This feature is by default false. Applications can enable it by setting it
  // to true if they want to ensure the quality of the decoded output.
  bool error_on_invalid_sampled_token_id = false;

  // Diagnostic override of the adaptive speculative decoding policy
  // configuration, for tuning and benchmarking. If unset, the policy uses the
  // `MtpGatingConfig` defaults.
  std::optional<MtpGatingConfig> mtp_gating_config;

  bool operator==(const AdvancedSettings& other) const = default;
};
std::ostream& operator<<(std::ostream& os, const AdvancedSettings& settings);

// Default maximum number of images per prefill when vision is enabled and the
// application does not set max_num_images. Backends that need a fixed-size
// media embedding cache (e.g. GPU_ARTISAN) split a prefill with more images
// into multiple prefills.
inline constexpr uint32_t kDefaultMaxNumImages = 4;

namespace proto {
class LlmNpuExecutorMetadata;
}  // namespace proto
// Settings for the LLM executor.
//
// This class holds the settings for the LLM executor, including the
// model assets, cache directory, maximum number of tokens, backend,
// activation data type, and backend-specific settings.
//
// The user should construct the class using ModelAssets and then set the
// remaining settings using the setter APIs.
class LlmExecutorSettings : public ExecutorSettingsBase {
 public:
  // Creates a LlmExecutorSettings with default values using the provided
  // ModelAssets.
  static absl::StatusOr<LlmExecutorSettings> CreateDefault(
      ModelAssets model_assets, Backend backend = Backend::CPU,
      std::optional<Backend> sampler_backend = std::nullopt);

  uint32_t GetMaxNumTokens() const { return max_num_tokens_; }
  void SetMaxNumTokens(uint32_t max_num_tokens) {
    max_num_tokens_ = max_num_tokens;
  }

  // Getters and setter for NPU options used when compiling for the NPU backend.
  const NpuOptions& GetNpuOptions() const { return npu_options_; }
  NpuOptions& GetMutableNpuOptions() { return npu_options_; }
  void SetNpuOptions(NpuOptions npu_options) {
    npu_options_ = std::move(npu_options);
  }

  uint32_t GetMaxNumImages() const { return max_num_images_; }
  void SetMaxNumImages(uint32_t max_num_images) {
    max_num_images_ = max_num_images;
  }

  uint32_t GetLoraRank() const { return lora_rank_; }
  void SetLoraRank(uint32_t lora_rank) { lora_rank_ = lora_rank; }

  int32_t GetPadTokenId() const { return pad_token_id_; }
  void SetPadTokenId(int32_t pad_token_id) { pad_token_id_ = pad_token_id; }

  template <typename T>
  absl::StatusOr<const T> GetBackendConfig() const {
    if (std::holds_alternative<T>(backend_config_)) {
      return std::get<T>(backend_config_);
    }
    return absl::InvalidArgumentError("Backend config is not valid.");
  }

  template <typename T>
  absl::StatusOr<T> MutableBackendConfig() {
    if (std::holds_alternative<T>(backend_config_)) {
      return std::get<T>(backend_config_);
    }
    return absl::InvalidArgumentError("Backend config is not valid.");
  }

  void SetBackendConfig(
      const std::variant<GpuArtisanConfig, GpuConfig, CpuConfig, NpuConfig,
                         CustomBackendConfig>& config) {
    backend_config_ = config;
  }

  // Validates that `key` is prefixed with `<backend>.<option>` matching this
  // executor's `GetBackend()`, strips the `<backend>.` prefix, and stores the
  // unqualified `<option>` in `CustomBackendConfig`. Returns
  // `InvalidArgumentError` if this `LlmExecutorSettings` is not configured for
  // a custom backend, if `key` is not in `<backend>.<option>` format, or if
  // `<backend>` does not match `GetBackend()`.
  absl::Status SetCustomBackendOption(absl::string_view key,
                                      absl::string_view value);

  // Parses "<backend>.<option>=<value>" entries and applies them via
  // `SetCustomBackendOption`.
  absl::Status SetCustomBackendOptionsFromStrings(
      const std::vector<std::string>& key_value_pairs);

  // Returns the value for `key` if `backend_config_` holds
  // `CustomBackendConfig` and contains `key` (supports both unqualified
  // `<option>` and `<backend>.<option>` lookup).
  std::optional<absl::string_view> GetCustomBackendOption(
      absl::string_view key) const;

  // Fills NPU options that are unset (std::nullopt) in the NpuConfig with the
  // corresponding values from the model's NPU executor metadata. Options that
  // were explicitly set by the user always take precedence. Fields that are
  // absent from the metadata are left unchanged. Returns FailedPrecondition if
  // the backend config is not an NpuConfig.
  absl::Status ResolveNpuSettings(
      const proto::LlmNpuExecutorMetadata& metadata);

  // Host tests can record sampler creation and inspect the buffers it will use.
  using SamplerFactoryForTesting = std::function<std::unique_ptr<Sampler>(
      ActivationDataType, const TensorBuffer&,
      const absl::flat_hash_map<absl::string_view, TensorBuffer>&)>;
  const SamplerFactoryForTesting& GetSamplerFactoryForTesting() const {
    return sampler_factory_for_testing_;
  }
  void SetSamplerFactoryForTesting(SamplerFactoryForTesting factory) {
    sampler_factory_for_testing_ = std::move(factory);
  }

  Backend GetSamplerBackend() const { return sampler_backend_; }
  void SetSamplerBackend(Backend sampler_backend) {
    sampler_backend_ = sampler_backend;
  }

  const std::optional<AdvancedSettings>& GetAdvancedSettings() const {
    return advanced_settings_;
  }
  void SetAdvancedSettings(const AdvancedSettings& advanced_settings) {
    advanced_settings_ = advanced_settings;
  }

  // Default speculative decoding (MTP) configuration of the engine. See
  // `EngineSettings::SetSpeculativeDecodingConfig()`.
  const SpeculativeDecodingConfig& GetSpeculativeDecodingConfig() const {
    return speculative_decoding_config_;
  }
  void SetSpeculativeDecodingConfig(
      const SpeculativeDecodingConfig& speculative_decoding_config) {
    speculative_decoding_config_ = speculative_decoding_config;
  }

  // Returns the engine's speculative decoding mode: the mode of
  // `GetSpeculativeDecodingConfig()` if set, otherwise `kOn` if the deprecated
  // `AdvancedSettings::enable_speculative_decoding` is true, otherwise `kOff`.
  // The MTP drafter is loaded at creation unless this is `kOff`.
  SpeculativeDecodingMode GetEffectiveSpeculativeDecodingMode() const;

  absl::Status SetSupportedLoraRanks(const std::vector<uint32_t>& lora_ranks) {
    if (std::holds_alternative<GpuArtisanConfig>(backend_config_)) {
      std::get<GpuArtisanConfig>(backend_config_).supported_lora_ranks =
          lora_ranks;
      return absl::OkStatus();
    } else if (!lora_ranks.empty()) {
      // If lora_ranks is not empty, but the backend is not GpuArtisanConfig,
      // we log a warning and ignore the lora ranks.
      ABSL_LOG(ERROR) << "supported_lora_ranks is only supported for "
                         "GpuArtisanConfig. The provided lora ranks will be "
                         "ignored.";
    }
    return absl::OkStatus();
  }

  // Selected signatures APIs.
  const std::vector<std::string>& GetSelectedSignatures() const {
    return selected_signatures_;
  }
  void SetSelectedSignatures(std::vector<std::string> selected_signatures) {
    selected_signatures_ = std::move(selected_signatures);
  }

 private:
  explicit LlmExecutorSettings(ModelAssets model_assets)
      : ExecutorSettingsBase(std::move(model_assets)) {}

  // Maximum number of the sum of input and output tokens. It is equivalent to
  // the size of the kv-cache.
  uint32_t max_num_tokens_;

  // Maximum number of images per prefill the model can handle. 0 means image
  // input is disabled; EngineSettings::CreateDefault() resets it to
  // kDefaultMaxNumImages when vision is enabled.
  uint32_t max_num_images_ = kDefaultMaxNumImages;

  // LoRA rank. 0 means LoRA is disabled.
  uint32_t lora_rank_ = 0;

  // The pad token id.
  int32_t pad_token_id_ = -1;

  // Backend specific config.
  std::variant<GpuArtisanConfig, GpuConfig, CpuConfig, NpuConfig,
               CustomBackendConfig>
      backend_config_;

  // Backend to use for sampling.
  Backend sampler_backend_ = Backend::UNSPECIFIED;

  // Optional advanced settings.
  std::optional<AdvancedSettings> advanced_settings_;

  // Default speculative decoding configuration of the engine.
  SpeculativeDecodingConfig speculative_decoding_config_;

  std::vector<std::string> selected_signatures_;

  // NPU options applied when compiling for the NPU backend.
  NpuOptions npu_options_;

  // Declare the output stream operator as a friend such that it can be used
  // to print the LlmExecutorSettings private member.
  friend std::ostream& operator<<(std::ostream& os,
                                  const LlmExecutorSettings& config);

  SamplerFactoryForTesting sampler_factory_for_testing_;
};
std::ostream& operator<<(std::ostream& os, const LlmExecutorSettings& config);

// Struct to host the runtime settings for the executor.
// Settings will not be changed by the executor while executing task.
// TODO: b/404279705 - Set default values in LLM Executor RuntimeConfig
struct RuntimeConfig {
  // Sampler parameters.
  std::optional<proto::SamplerParameters> sampler_params;

  // The number of output heads.
  // Multiple output heads might be supported in the future. For now, it is
  // always 1.
  std::optional<int> output_heads;

  // The number of tokens per decode function call.
  std::optional<int> tokens_per_decode;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITE_RT_LLM_EXECUTOR_LLM_EXECUTOR_SETTINGS_H_
