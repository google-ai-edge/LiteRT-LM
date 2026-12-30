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

#include "runtime/executor/llm_executor_settings.h"

#include <cstddef>
#include <iostream>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/mtp_gating_policy.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/util/logging.h"
#include "runtime/util/status_macros.h"  // NOLINT

namespace litert::lm {
namespace {

// Returns the deprecated `AdvancedSettings::enable_speculative_decoding`. This
// is the only place that reads it, so that the deprecation warning is
// suppressed once.
bool LegacyEnableSpeculativeDecoding(const AdvancedSettings& settings) {
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
  return settings.enable_speculative_decoding;
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
}

}  // namespace

std::ostream& operator<<(std::ostream& os, const KvCacheType& kv_cache_type) {
  switch (kv_cache_type) {
    case KvCacheType::DEFAULT:
      return os << "DEFAULT";
    case KvCacheType::INT8:
      return os << "INT8";
  }
  return os << "UNKNOWN";
}

std::ostream& operator<<(std::ostream& os, const GpuArtisanConfig& config) {
  os << "num_output_candidates: " << config.num_output_candidates << "\n";
  os << "wait_for_weight_uploads: " << config.wait_for_weight_uploads << "\n";
  os << "num_decode_steps_per_sync: " << config.num_decode_steps_per_sync
     << "\n";
  os << "sequence_batch_size: " << config.sequence_batch_size << "\n";
  os << "supported_lora_ranks: " << config.supported_lora_ranks << "\n";
  os << "max_top_k: " << config.max_top_k << "\n";
  os << "enable_decode_logits: " << config.enable_decode_logits << "\n";
  os << "enable_external_embeddings: " << config.enable_external_embeddings
     << "\n";
  os << "use_submodel: " << config.use_submodel << "\n";
  os << "prefer_texture_weights: " << config.prefer_texture_weights << "\n";
  os << "set_enable_host_mapped_pointer: "
     << config.set_enable_host_mapped_pointer << "\n";
  os << "disallow_8bit_convs: " << config.disallow_8bit_convs << "\n";
  os << "head_chunked_attention_mib: " << config.head_chunked_attention_mib
     << "\n";
  os << "kv_cache_type: " << config.kv_cache_type << "\n";
  os << "num_draft_tokens: " << config.num_draft_tokens << "\n";
  return os;
}

std::ostream& operator<<(std::ostream& os, const GpuConfig& config) {
  os << "max_top_k: " << config.max_top_k << "\n";
  return os;
}

std::ostream& operator<<(std::ostream& os, const CpuConfig& config) {
  os << "kv_increment_size: " << config.kv_increment_size << "\n";
  os << "prefill_chunk_size: " << config.prefill_chunk_size << "\n";
  os << "number_of_threads: " << config.number_of_threads << "\n";
  os << "enable_ynnpack: " << config.enable_ynnpack << "\n";
  return os;
}

std::ostream& operator<<(std::ostream& os, const NpuConfig& config) {
  auto print_opt_bool = [](std::optional<bool> val) -> std::string {
    return val.has_value() ? (*val ? "true" : "false") : "nullopt";
  };
  os << "enable_neon_for_npu_greedy_sampling: "
     << print_opt_bool(config.enable_neon_for_npu_greedy_sampling) << "\n";
  os << "use_hw_masking_for_npu: "
     << print_opt_bool(config.use_hw_masking_for_npu) << "\n";
  os << "use_hw_cache_update_for_npu: "
     << print_opt_bool(config.use_hw_cache_update_for_npu) << "\n";
  os << "use_hw_ple_for_npu: " << print_opt_bool(config.use_hw_ple_for_npu)
     << "\n";
  os << "enable_npu_non_greedy_sampling: "
     << print_opt_bool(config.enable_npu_non_greedy_sampling) << "\n";
  os << "enable_npu_debug_logging: " << config.enable_npu_debug_logging << "\n";
  os << "dynamic_kv_cache_initial_size: "
     << config.dynamic_kv_cache_initial_size << "\n";
  os << "dynamic_kv_cache_growth_step: " << config.dynamic_kv_cache_growth_step
     << "\n";
  return os;
}

absl::Status CustomBackendConfig::SetOptionsFromStrings(
    const std::vector<std::string>& key_value_pairs) {
  for (absl::string_view entry : key_value_pairs) {
    entry = absl::StripAsciiWhitespace(entry);
    if (entry.empty()) {
      continue;
    }
    const size_t eq_pos = entry.find('=');
    if (eq_pos == absl::string_view::npos) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid custom backend option '", entry,
                       "': expected 'key=value' format."));
    }
    const absl::string_view key =
        absl::StripAsciiWhitespace(entry.substr(0, eq_pos));
    const absl::string_view value =
        absl::StripAsciiWhitespace(entry.substr(eq_pos + 1));
    if (key.empty()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid custom backend option '", entry,
                       "': key must not be empty."));
    }
    SetOption(key, value);
  }
  return absl::OkStatus();
}

std::ostream& operator<<(std::ostream& os, const CustomBackendConfig& config) {
  for (const auto& [key, value] : config.options) {
    os << key << ": " << value << "\n";
  }
  return os;
}

std::ostream& operator<<(std::ostream& os, const AdvancedSettings& settings) {
  os << "prefill_batch_sizes: ["
     << absl::StrJoin(settings.prefill_batch_sizes, ", ") << "]\n";
  os << "num_output_candidates: " << settings.num_output_candidates << "\n";
  os << "configure_magic_numbers: " << settings.configure_magic_numbers << "\n";
  os << "allow_context_length_expansion: "
     << settings.allow_context_length_expansion << "\n";
  os << "verify_magic_numbers: " << settings.verify_magic_numbers << "\n";
  os << "clear_kv_cache_before_prefill: "
     << settings.clear_kv_cache_before_prefill << "\n";
  os << "num_logits_to_print_after_decode: "
     << settings.num_logits_to_print_after_decode << "\n";
  os << "gpu_madvise_original_shared_tensors: "
     << settings.gpu_madvise_original_shared_tensors << "\n";
  os << "gpu_enable_metal_residency_set: "
     << settings.gpu_enable_metal_residency_set << "\n";
  os << "is_benchmark: " << settings.is_benchmark << "\n";
  os << "enable_profiling: " << settings.enable_profiling << "\n";
  os << "preferred_device_substr: " << settings.preferred_device_substr << "\n";
  os << "num_threads_to_upload: " << settings.num_threads_to_upload << "\n";
  os << "num_threads_to_compile: " << settings.num_threads_to_compile << "\n";
  os << "num_steps_of_command_buffer_preparations: "
     << settings.num_steps_of_command_buffer_preparations << "\n";
  os << "convert_weights_on_gpu: " << settings.convert_weights_on_gpu << "\n";
  os << "wait_for_weights_conversion_complete_in_benchmark: "
     << settings.wait_for_weights_conversion_complete_in_benchmark << "\n";
  os << "optimize_shader_compilation: " << settings.optimize_shader_compilation
     << "\n";
  os << "cache_compiled_shaders_only: " << settings.cache_compiled_shaders_only
     << "\n";
  os << "share_constant_tensors: " << settings.share_constant_tensors << "\n";
  os << "sampler_handles_input: " << settings.sampler_handles_input << "\n";
  if (settings.allow_src_quantized_fc_conv_ops.has_value()) {
    os << "allow_src_quantized_fc_conv_ops: "
       << settings.allow_src_quantized_fc_conv_ops.value() << "\n";
  } else {
    os << "allow_src_quantized_fc_conv_ops: Not set\n";
  }
  if (settings.hint_waiting_for_completion.has_value()) {
    os << "hint_waiting_for_completion: "
       << settings.hint_waiting_for_completion.value() << "\n";
  } else {
    os << "hint_waiting_for_completion: Not set\n";
  }
  if (settings.gpu_context_low_priority.has_value()) {
    os << "gpu_context_low_priority: "
       << settings.gpu_context_low_priority.value() << "\n";
  } else {
    os << "gpu_context_low_priority: Not set\n";
  }
  os << "enable_speculative_decoding: "
     << LegacyEnableSpeculativeDecoding(settings) << "\n";
  os << "disable_delegate_clustering: " << settings.disable_delegate_clustering
     << "\n";
  if (settings.hint_kernel_batch_size.has_value()) {
    os << "hint_kernel_batch_size: " << settings.hint_kernel_batch_size.value()
       << "\n";
  } else {
    os << "hint_kernel_batch_size: Not set\n";
  }
  os << "error_on_invalid_sampled_token_id: "
     << settings.error_on_invalid_sampled_token_id << "\n";
  if (settings.mtp_gating_config.has_value()) {
    os << "mtp_gating_config: " << *settings.mtp_gating_config << "\n";
  } else {
    os << "mtp_gating_config: Not set\n";
  }
  return os;
}

SpeculativeDecodingMode
LlmExecutorSettings::GetEffectiveSpeculativeDecodingMode() const {
  if (speculative_decoding_config_.mode.has_value()) {
    return *speculative_decoding_config_.mode;
  }
  // The deprecated `AdvancedSettings::enable_speculative_decoding` is read only
  // when the config sets no mode.
  return advanced_settings_.has_value() &&
                 LegacyEnableSpeculativeDecoding(*advanced_settings_)
             ? SpeculativeDecodingMode::kOn
             : SpeculativeDecodingMode::kOff;
}

std::ostream& operator<<(std::ostream& os, const LlmExecutorSettings& config) {
  os << "backend: " << config.GetBackend() << "\n";
  std::visit(
      [&os](const auto& backend_config) {
        os << "backend_config:\n" << backend_config << "\n";
      },
      config.backend_config_);
  os << "max_tokens: " << config.GetMaxNumTokens() << "\n";
  os << "activation_data_type: " << config.GetActivationDataType() << "\n";
  os << "max_num_images: " << config.GetMaxNumImages() << "\n";
  os << "lora_rank: " << config.GetLoraRank() << "\n";
  os << "pad_token_id: " << config.GetPadTokenId() << "\n";
  os << "cache_dir: " << config.GetCacheDir() << "\n";
  if (config.GetScopedCacheFile()) {
    os << "cache_file: " << config.GetScopedCacheFile()->file() << "\n";
  } else {
    os << "cache_file: Not set\n";
  }
  if (config.GetLitertDispatchLibDir().empty()) {
    os << "litert_dispatch_lib_dir: Not set\n";
  } else {
    os << "litert_dispatch_lib_dir: " << config.GetLitertDispatchLibDir()
       << "\n";
  }
  if (config.GetLitertCompilerLibDir().empty()) {
    os << "litert_compiler_lib_dir: Not set\n";
  } else {
    os << "litert_compiler_lib_dir: " << config.GetLitertCompilerLibDir()
       << "\n";
  }
  os << "model_assets: " << config.GetModelAssets() << "\n";
  if (config.GetAdvancedSettings().has_value()) {
    os << "advanced_settings: " << *config.GetAdvancedSettings() << "\n";
  } else {
    os << "advanced_settings: Not set\n";
  }
  os << "speculative_decoding_config: " << config.GetSpeculativeDecodingConfig()
     << "\n";
  return os;
}

// static
absl::StatusOr<LlmExecutorSettings> LlmExecutorSettings::CreateDefault(
    ModelAssets model_assets, Backend backend,
    std::optional<Backend> sampler_backend) {
  LlmExecutorSettings settings(std::move(model_assets));
  if (backend == Backend::CPU) {
    CpuConfig config;
    config.kv_increment_size = 16;
    config.prefill_chunk_size = -1;
    config.number_of_threads = 4;
    settings.SetBackendConfig(config);
  } else if (IsCustomBackend(backend)) {
    settings.SetBackendConfig(CustomBackendConfig());
  } else if (backend == Backend::GPU) {
    GpuConfig config;
    // Default max top k to 64 for GPU.
    config.max_top_k = 64;
    settings.SetBackendConfig(config);
  } else if (backend == Backend::NPU) {
    settings.SetBackendConfig(NpuConfig());
  } else if (backend == Backend::GPU_ARTISAN) {
    settings.SetBackendConfig(GpuArtisanConfig());
  } else {
    return absl::InvalidArgumentError(
        absl::StrCat("Unsupported backend: ", backend));
  }
  ABSL_RETURN_IF_ERROR(settings.SetBackend(backend));
  // Explicitly set the field value to avoid undefined behavior. Setting to 0
  // means that the maximum number of tokens is not set can could be inferred
  // from the model assets (but note that for the model or backend which does
  // not support this, an error will be thrown during initialization).
  settings.SetMaxNumTokens(0);
  // Disable LoRA by default.
  settings.SetLoraRank(0);

  if (sampler_backend.has_value() && *sampler_backend != Backend::UNSPECIFIED) {
    settings.SetSamplerBackend(*sampler_backend);
  }
  return settings;
}

absl::Status LlmExecutorSettings::SetCustomBackendOption(
    absl::string_view key, absl::string_view value) {
  if (!IsCustomBackend(backend_)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Cannot set custom backend option '", key,
                     "' on non-custom backend: ", GetBackendString(backend_)));
  }
  key = absl::StripAsciiWhitespace(key);
  const size_t dot_pos = key.find('.');
  if (dot_pos == absl::string_view::npos || dot_pos == 0 ||
      dot_pos + 1 == key.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid custom backend option key '", key,
        "': expected '<backend>.<option>' format (e.g. '",
        absl::AsciiStrToLower(GetBackendString(backend_)), ".num_threads')."));
  }
  const absl::string_view backend_prefix =
      absl::StripAsciiWhitespace(key.substr(0, dot_pos));
  const absl::string_view option_name =
      absl::StripAsciiWhitespace(key.substr(dot_pos + 1));
  if (backend_prefix.empty() || option_name.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid custom backend option key '", key,
        "': expected '<backend>.<option>' format (e.g. '",
        absl::AsciiStrToLower(GetBackendString(backend_)), ".num_threads')."));
  }
  auto option_backend = GetBackendFromString(backend_prefix);
  if (!option_backend.ok() || *option_backend != backend_) {
    return absl::InvalidArgumentError(
        absl::StrCat("Custom backend option '", key, "' is for backend '",
                     backend_prefix, "', which does not match active backend '",
                     GetBackendString(backend_), "'."));
  }
  if (!std::holds_alternative<CustomBackendConfig>(backend_config_)) {
    backend_config_ = CustomBackendConfig();
  }
  std::get<CustomBackendConfig>(backend_config_).SetOption(option_name, value);
  return absl::OkStatus();
}

absl::Status LlmExecutorSettings::SetCustomBackendOptionsFromStrings(
    const std::vector<std::string>& key_value_pairs) {
  CustomBackendConfig parsed;
  ABSL_RETURN_IF_ERROR(parsed.SetOptionsFromStrings(key_value_pairs));
  for (const auto& [key, value] : parsed.options) {
    ABSL_RETURN_IF_ERROR(SetCustomBackendOption(key, value));
  }
  return absl::OkStatus();
}

std::optional<absl::string_view> LlmExecutorSettings::GetCustomBackendOption(
    absl::string_view key) const {
  if (!std::holds_alternative<CustomBackendConfig>(backend_config_)) {
    return std::nullopt;
  }
  const auto& config = std::get<CustomBackendConfig>(backend_config_);
  key = absl::StripAsciiWhitespace(key);
  if (auto val = config.GetOption(key); val.has_value()) {
    return val;
  }
  const size_t dot_pos = key.find('.');
  if (dot_pos != absl::string_view::npos) {
    auto option_backend = GetBackendFromString(
        absl::StripAsciiWhitespace(key.substr(0, dot_pos)));
    if (option_backend.ok() && *option_backend == backend_) {
      return config.GetOption(
          absl::StripAsciiWhitespace(key.substr(dot_pos + 1)));
    }
  }
  return std::nullopt;
}

absl::Status LlmExecutorSettings::ResolveNpuSettings(
    const proto::LlmNpuExecutorMetadata& metadata) {
  if (!std::holds_alternative<NpuConfig>(backend_config_)) {
    return absl::FailedPreconditionError("Backend config is not NpuConfig");
  }
  NpuConfig& npu_config = std::get<NpuConfig>(backend_config_);
  if (!npu_config.enable_neon_for_npu_greedy_sampling.has_value() &&
      metadata.has_enable_neon_for_npu_greedy_sampling()) {
    npu_config.enable_neon_for_npu_greedy_sampling =
        metadata.enable_neon_for_npu_greedy_sampling();
  }
  if (!npu_config.use_hw_masking_for_npu.has_value() &&
      metadata.has_use_hw_masking_for_npu()) {
    npu_config.use_hw_masking_for_npu = metadata.use_hw_masking_for_npu();
  }
  if (!npu_config.use_hw_cache_update_for_npu.has_value() &&
      metadata.has_use_hw_cache_update_for_npu()) {
    npu_config.use_hw_cache_update_for_npu =
        metadata.use_hw_cache_update_for_npu();
  }
  if (!npu_config.use_hw_ple_for_npu.has_value() &&
      metadata.has_use_hw_ple_for_npu()) {
    npu_config.use_hw_ple_for_npu = metadata.use_hw_ple_for_npu();
  }
  if (!npu_config.enable_npu_non_greedy_sampling.has_value() &&
      metadata.has_enable_npu_non_greedy_sampling()) {
    npu_config.enable_npu_non_greedy_sampling =
        metadata.enable_npu_non_greedy_sampling();
  }
  return absl::OkStatus();
}
}  // namespace litert::lm
