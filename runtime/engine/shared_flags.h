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
//
// This library defines the common flags for litert_lm_main and
// litert_lm_advanced_main.

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_SHARED_FLAGS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_SHARED_FLAGS_H_

#include <optional>
#include <string>
#include <vector>

#include "absl/flags/declare.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/mtp_gating_policy.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/ynnpack_mode.h"

// Common flags for litert_lm_main and litert_lm_example.
ABSL_DECLARE_FLAG(std::optional<std::string>, vision_backend);
ABSL_DECLARE_FLAG(std::optional<std::string>, audio_backend);
ABSL_DECLARE_FLAG(std::string, sampler_backend);
ABSL_DECLARE_FLAG(std::string, expected_output);
ABSL_DECLARE_FLAG(std::optional<std::string>, log_sink_file);
ABSL_DECLARE_FLAG(int, max_num_tokens);
ABSL_DECLARE_FLAG(int, max_output_tokens);
ABSL_DECLARE_FLAG(int, max_num_images);
ABSL_DECLARE_FLAG(int, visual_token_budget);
ABSL_DECLARE_FLAG(std::vector<std::string>, prefill_batch_sizes);
ABSL_DECLARE_FLAG(int, num_output_candidates);
ABSL_DECLARE_FLAG(bool, benchmark);
ABSL_DECLARE_FLAG(bool, enable_profiling);
ABSL_DECLARE_FLAG(int, benchmark_prefill_tokens);
ABSL_DECLARE_FLAG(int, benchmark_decode_tokens);
ABSL_DECLARE_FLAG(int, benchmark_append_chunks);
ABSL_DECLARE_FLAG(bool, async);
ABSL_DECLARE_FLAG(bool, report_peak_memory_footprint);
ABSL_DECLARE_FLAG(bool, force_f32);
ABSL_DECLARE_FLAG(bool, multi_turns);
ABSL_DECLARE_FLAG(int, num_cpu_threads);
ABSL_DECLARE_FLAG(litert::lm::YnnpackMode, enable_ynnpack);
ABSL_DECLARE_FLAG(bool, gpu_external_tensor_mode);
ABSL_DECLARE_FLAG(bool, configure_magic_numbers);
ABSL_DECLARE_FLAG(bool, allow_context_length_expansion);
ABSL_DECLARE_FLAG(std::optional<bool>, enable_thinking);
ABSL_DECLARE_FLAG(std::optional<int>, thinking_token_budget);
ABSL_DECLARE_FLAG(bool, verify_magic_numbers);
ABSL_DECLARE_FLAG(bool, clear_kv_cache_before_prefill);
ABSL_DECLARE_FLAG(int, num_logits_to_print_after_decode);
ABSL_DECLARE_FLAG(std::string, score_target_text);
ABSL_DECLARE_FLAG(bool, gpu_madvise_original_shared_tensors);
ABSL_DECLARE_FLAG(bool, disable_cache);
ABSL_DECLARE_FLAG(bool, disable_weight_cache);
ABSL_DECLARE_FLAG(bool, disable_gpu_program_cache);
ABSL_DECLARE_FLAG(std::string, cache_dir);
ABSL_DECLARE_FLAG(std::string, preferred_device_substr);
ABSL_DECLARE_FLAG(int, num_threads_to_upload);
ABSL_DECLARE_FLAG(int, num_threads_to_compile);
ABSL_DECLARE_FLAG(bool, convert_weights_on_gpu);
ABSL_DECLARE_FLAG(bool, wait_for_weights_conversion_complete_in_benchmark);
ABSL_DECLARE_FLAG(bool, optimize_shader_compilation);
ABSL_DECLARE_FLAG(bool, share_constant_tensors);
ABSL_DECLARE_FLAG(int, num_iterations);
ABSL_DECLARE_FLAG(absl::Duration, sleep_between_iterations);
ABSL_DECLARE_FLAG(std::string, litert_dispatch_lib_dir);
ABSL_DECLARE_FLAG(std::string, litert_compiler_lib_dir);
ABSL_DECLARE_FLAG(bool, sampler_handles_input);
ABSL_DECLARE_FLAG(std::string, conv_type);
ABSL_DECLARE_FLAG(bool, cache_compiled_shaders_only);
ABSL_DECLARE_FLAG(double, repetition_penalty);
ABSL_DECLARE_FLAG(double, presence_penalty);
ABSL_DECLARE_FLAG(double, frequency_penalty);
ABSL_DECLARE_FLAG(int, repetition_window_size);
ABSL_DECLARE_FLAG(int, no_repeat_ngram_size);
ABSL_DECLARE_FLAG(int, no_repeat_ngram_window_size);
ABSL_DECLARE_FLAG(std::string, suppress_tokens);
ABSL_DECLARE_FLAG(std::string, constraint_regex);
ABSL_DECLARE_FLAG(bool, use_submodel);
ABSL_DECLARE_FLAG(std::string, speculative_decoding);
// Deprecated: use --speculative_decoding=on instead.
ABSL_DECLARE_FLAG(bool, enable_speculative_decoding);
ABSL_DECLARE_FLAG(std::optional<double>, mtp_gating_half_life);
ABSL_DECLARE_FLAG(std::optional<double>, mtp_gating_deadband);
ABSL_DECLARE_FLAG(std::optional<double>, mtp_gating_margin);
ABSL_DECLARE_FLAG(std::optional<int>, mtp_gating_probe_interval);
ABSL_DECLARE_FLAG(std::optional<int>, mtp_gating_probe_length);
ABSL_DECLARE_FLAG(std::optional<int>, mtp_gating_forced_switch_period);
ABSL_DECLARE_FLAG(std::optional<int>, mtp_num_draft_tokens);
ABSL_DECLARE_FLAG(std::optional<double>, speculative_lenience);
ABSL_DECLARE_FLAG(std::optional<int>, sampler_top_k);
ABSL_DECLARE_FLAG(std::optional<double>, sampler_top_p);
ABSL_DECLARE_FLAG(std::optional<double>, sampler_temperature);
ABSL_DECLARE_FLAG(std::optional<int>, sampler_seed);
ABSL_DECLARE_FLAG(std::optional<bool>, enable_neon_for_npu_greedy_sampling);
ABSL_DECLARE_FLAG(std::optional<bool>, use_hw_masking_for_npu);
ABSL_DECLARE_FLAG(std::optional<bool>, use_hw_cache_update_for_npu);
ABSL_DECLARE_FLAG(std::optional<bool>, use_hw_ple_for_npu);
ABSL_DECLARE_FLAG(std::optional<bool>, enable_npu_non_greedy_sampling);
ABSL_DECLARE_FLAG(bool, enable_npu_debug_logging);
ABSL_DECLARE_FLAG(int, npu_dynamic_kv_cache_initial_size);
ABSL_DECLARE_FLAG(int, npu_dynamic_kv_cache_growth_step);
ABSL_DECLARE_FLAG(bool, disable_input_prompt_as_hint);
ABSL_DECLARE_FLAG(bool, gpu_enable_metal_residency_set);
ABSL_DECLARE_FLAG(std::optional<int>, experimental_gpu_kernel_batch_size);
ABSL_DECLARE_FLAG(std::string, gpu_use_ir_model);
ABSL_DECLARE_FLAG(std::vector<std::string>, custom_backend_options);

namespace litert::lm {

// Parses a `--speculative_decoding` value, case-insensitively, into the
// engine's default speculative decoding mode:
// - "" (unset): std::nullopt, the runtime default (off).
// - "off": no speculative decoding.
// - "on": loads the drafter and speculates on every decode step.
// - "adaptive": loads the drafter and speculates while it is measured to be
//   faster than plain decoding (on every step on backends that do not support
//   adaptive gating).
// Returns an InvalidArgument error for any other value.
absl::StatusOr<std::optional<SpeculativeDecodingMode>>
ParseSpeculativeDecodingFlag(absl::string_view value);

// Parses `--speculative_decoding`, `--enable_speculative_decoding`
// (deprecated), and `--speculative_lenience` flags into a validated
// `SpeculativeDecodingConfig`. Returns an InvalidArgument error if
// `--speculative_decoding` is invalid or `--speculative_lenience` is outside
// `[0, 1]`.
absl::StatusOr<SpeculativeDecodingConfig> ParseSpeculativeDecodingFlags();

// Parses `--mtp_gating_*` override flags into a validated `MtpGatingConfig`,
// or returns `std::nullopt` when no `--mtp_gating_*` override is set.
absl::StatusOr<std::optional<MtpGatingConfig>> ParseMtpGatingFlags();

// Applies non-empty `--litert_dispatch_lib_dir` and `--litert_compiler_lib_dir`
// flag values to `executor_settings`.
void ApplyLiteRtLibDirFlags(ExecutorSettingsBase& executor_settings);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_SHARED_FLAGS_H_
