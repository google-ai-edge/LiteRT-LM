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

#include "runtime/engine/shared_flags.h"

#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/mtp_gating_policy.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/ynnpack_mode.h"

ABSL_FLAG(std::optional<std::string>, vision_backend, std::nullopt,
          "Backend to use for the vision model (cpu, gpu, or npu). If not "
          "specified, the vision backend will be chosen based on the main "
          "backend.");
ABSL_FLAG(std::optional<std::string>, audio_backend, std::nullopt,
          "Backend to use for the audio model (cpu or gpu). If not specified, "
          "the audio backend will be chosen based on the main backend.");
ABSL_FLAG(std::string, sampler_backend, "",
          "Sampler backend to use for LLM execution (cpu, gpu, etc.). If "
          "empty, the sampler backend will be chosen for the best according to "
          "the main executor, for example, gpu for gpu main executor.");
ABSL_FLAG(std::string, expected_output, "",
          "If not empty, the output will be checked against this string. If "
          "the output does not contain the string, the program will exit with "
          "an error.");
ABSL_FLAG(std::optional<std::string>, log_sink_file, std::nullopt,
          "If specified, the logs will be written to this file.");
ABSL_FLAG(int, max_num_tokens, 0,
          "Maximum number of tokens or context length to use for LLM execution "
          "of a graph with dynamic context length. If 0, the maximum context "
          "length will be determined by some heuristic. On benchmark mode, it "
          "is not derived from benchmark_prefill_tokens and "
          "benchmark_decode_tokens; set it explicitly (e.g. to their sum) to "
          "benchmark with a specific KV cache size.");
ABSL_FLAG(int, max_output_tokens, -1,
          "Maximum number of output tokens for generation. For thinking "
          "models, both thinking (reasoning) tokens and the final response "
          "tokens count towards this limit.");
ABSL_FLAG(int, max_num_images, 0,
          "Maximum number of images per prefill for LLM execution. If not "
          "positive, the default is used.");
ABSL_FLAG(int, visual_token_budget, -1,
          "Visual token budget for multimodal processing (maximum number of "
          "vision tokens per image).");
ABSL_FLAG(std::vector<std::string>, prefill_batch_sizes, {},
          "A list of maximum numbers of prefill tokens processed at once. If "
          "empty, it will be the list of one entry with the length of input "
          "prompt tokens or benchmark_prefill_tokens when benchmark mode is "
          "enabled.");
ABSL_FLAG(int, num_output_candidates, 1,
          "The number of candidates generated for the given prompt, or the "
          "batch size of the decode signature.");
ABSL_FLAG(bool, benchmark, false, "Benchmark the LLM execution.");
ABSL_FLAG(bool, enable_profiling, false, "Enable per-op profiling.");
ABSL_FLAG(int, benchmark_prefill_tokens, 0,
          "If benchmark is true and the value is larger than 0, the benchmark "
          "will use this number to set the number of prefill tokens "
          "(regardless of the input prompt). For better performance, a number "
          "of multiple of 128 is recommended, like 1024.");
ABSL_FLAG(int, benchmark_decode_tokens, 0,
          "If benchmark is true and the value is larger than 0, the benchmark "
          "will use this number to set the number of decode steps (regardless "
          "of the input prompt).");
ABSL_FLAG(int, benchmark_append_chunks, 0,
          "If benchmark is true and the value is larger than 0, appends this "
          "many user message chunks via OptionalArgs{.has_pending_message = "
          "true} (each resized to --benchmark_prefill_tokens when set) before "
          "closing the turn with an empty message (has_pending_message = "
          "false) and decoding once.");
ABSL_FLAG(bool, async, true, "Run the LLM execution asynchronously.");
ABSL_FLAG(bool, report_peak_memory_footprint, false,
          "Report the peak host memory of the process. On supported devices, "
          "the accelerator memory may also be reported.");
ABSL_FLAG(bool, force_f32, false,
          "Force float 32 precision for the activation data type.");
ABSL_FLAG(bool, multi_turns, false,
          "If true, the command line will ask for multi-turns input.");
ABSL_FLAG(int, num_cpu_threads, 0,
          "If greater than 0, the number of CPU threads to use for the LLM "
          "execution with CPU backend.");
ABSL_FLAG(litert::lm::YnnpackMode, enable_ynnpack,
          litert::lm::YnnpackMode::kAuto,
          "Delegate supported CPU operations to YNNPACK before XNNPACK. "
          "Supported values: true, false, auto. Auto enables YNNPACK for "
          "non-Gemma models that have SDPA ops and no "
          "odml.fused_sdpa_cache_update op, and only in builds that have "
          "YNNPACK (--define=litert_enable_ynnpack=true). Auto keeps YNNPACK "
          "off on iOS.");
ABSL_FLAG(bool, gpu_external_tensor_mode, false,
          "If false (by default), the GPU backend will use no external tensor "
          "mode which runs slightly faster during decode. It should be set "
          "true when GPU backend doesn't support no external tensor mode, "
          "e.g. Vulkan or OpenGL.");
ABSL_FLAG(bool, configure_magic_numbers, true,
          "If true and the model contains magic numbers, present magic number "
          "configs when the model is initialized.");
ABSL_FLAG(bool, allow_context_length_expansion, false,
          "Experimental: allow --max_num_tokens to exceed the exported context "
          "magic number. Requires --configure_magic_numbers and a model whose "
          "position encoding and constants support the requested length. Does "
          "not extend prefill/decode batch limits or establish model quality.");
ABSL_FLAG(
    std::optional<bool>, enable_thinking, std::nullopt,
    "If set (pass --enable_thinking=true or --enable_thinking=false), "
    "overrides the model's default thinking behavior (the chat template's "
    "enable_thinking). When unset, uses the model default unless "
    "--thinking_token_budget is set. The thinking and the answer both count "
    "towards --max_output_tokens.");
ABSL_FLAG(
    std::optional<int>, thinking_token_budget, std::nullopt,
    "If set, sets the maximum number of thinking (reasoning) tokens before "
    "forcing the model to end its thinking block (-1 for unlimited, 0 to "
    "disable thinking, > 0 for a fixed token budget). If set without "
    "--enable_thinking, enables thinking when non-zero and disables it when "
    "0. When both flags are unset, uses the model default.");
ABSL_FLAG(bool, verify_magic_numbers, false,
          "If true and the model contains magic numbers and test signatures, "
          "verify magic number configs when the real dimensions that replaced "
          "magic numbers match with ones of test signatures.");
ABSL_FLAG(bool, clear_kv_cache_before_prefill, true,
          "If true, clear kv cache before the first prefill step. This may "
          "help to disclose any issues related to kv cache.");
ABSL_FLAG(int, num_logits_to_print_after_decode, 0,
          "The number of values at the beginning of logits, in the middle of "
          "logits, and at the end of logits to print after each decode step. "
          "If 0, disables printing logits.");
ABSL_FLAG(std::string, score_target_text, "", "Target text to score.");
ABSL_FLAG(bool, gpu_madvise_original_shared_tensors, true,
          "If true, the GPU backend will madvise the original shared tensors "
          "after use.");
ABSL_FLAG(
    bool, disable_cache, false,
    "Disable both the weight and program caches. If set to true, "
    "--disable_weight_cache and --disable_gpu_program_cache will be ignored.");
ABSL_FLAG(bool, disable_weight_cache, false,
          "Disable only the weight cache. Applies to both CPU and GPU.");
ABSL_FLAG(bool, disable_gpu_program_cache, false,
          "Disable only the program cache. GPU path only.");
ABSL_FLAG(std::string, cache_dir, "",
          "Directory for cache files, including the NPU compiler cache. Use "
          "':memory' for in-memory cache.");
ABSL_FLAG(std::string, preferred_device_substr, "",
          "Preferred WebGPU device name substring, case-insensitive. "
          "If not empty, the adapter which the device name contains the "
          "substring will be chosen. "
          "If empty, the device will be determined by other factors.");
ABSL_FLAG(int, num_threads_to_upload, -1,
          "Number of threads for WebGPU weight upload. By default (-1), it's "
          "determined by the runtime.");
ABSL_FLAG(int, num_threads_to_compile, -1,
          "Number of threads for WebGPU kernel compilation. By default (-1), "
          "it's determined by the runtime.");
ABSL_FLAG(bool, convert_weights_on_gpu, true,
          "If true, the executor will convert weights on GPU. It is not "
          "supported by the all backends so this flag is ignored when using "
          "non-OpenCL and non-WebGPU backends.");
ABSL_FLAG(bool, wait_for_weights_conversion_complete_in_benchmark, true,
          "If false, the executor does not wait for weights conversion on GPU "
          "to complete during benchmark. It's meaningful only when benchmark "
          "and convert_weights_on_gpu are true.");
ABSL_FLAG(bool, optimize_shader_compilation, true,
          "If true, optimize Vulkan shader compilation.");
ABSL_FLAG(bool, share_constant_tensors, true,
          "If true, the executor will enable constant tensor sharing.");
ABSL_FLAG(int, num_iterations, 1,
          "Number of iterations to run the model. By default, it's 1.");
ABSL_FLAG(absl::Duration, sleep_between_iterations, absl::ZeroDuration(),
          "Duration to sleep between consecutive iterations when "
          "--num_iterations > 1 (e.g., 60s or 1m). Only supported by "
          "litert_lm_advanced_main.");
ABSL_FLAG(std::string, litert_dispatch_lib_dir, "",
          "Directory of the LiteRT dispatch library. If not set, the runtime "
          "will look for the library in the path defined as the environment "
          "variables.");
ABSL_FLAG(std::string, litert_compiler_lib_dir, "",
          "Directory of the LiteRT compiler plugin library. If set, models "
          "that are not compiled ahead of time are JIT-compiled for the NPU. "
          "If not set, they run on the CPU.");
ABSL_FLAG(bool, sampler_handles_input, true,
          "If true and the sampler supports, the sampler manipulates decode "
          "input tensors including tokens, positions, and mask.");
ABSL_FLAG(std::string, conv_type, "auto",
          "Convolution data type. It can be auto, float, or int8. float will "
          "be either float32 or float16 depending on the activation data type. "
          "See --force_f32. int8 would have better latency with lower "
          "accuracy. auto will choose the best type based on the model.");
ABSL_FLAG(bool, cache_compiled_shaders_only, false,
          "If true, only the compiled shaders will be cached. If false, gpu "
          "graph info including work group sizes (and all compiled shaders "
          "depending on backend) will be cached.");
ABSL_FLAG(double, repetition_penalty, 1.0,
          "Multiplicative penalty for any token already generated. "
          "Values >= 1.0 (e.g., 1.0 = no penalty, 1.2 = moderate penalty). "
          "Positive logits are divided by this penalty, and negative logits "
          "are multiplied.");
ABSL_FLAG(double, presence_penalty, 0.0,
          "Scalar subtracted globally from a logit if a token has appeared at "
          "least once within the currently generated sequence.");
ABSL_FLAG(
    double, frequency_penalty, 0.0,
    "Scalar subtracted from a token's logit, scaled linearly by the number "
    "of times that token has previously appeared.");
ABSL_FLAG(int, repetition_window_size, 0,
          "The maximum number of recent tokens to consider for penalization. "
          "Tokens older than this are forgotten. 0 means track all history.");
ABSL_FLAG(int, no_repeat_ngram_size, 0,
          "If greater than 0, all ngrams of this size can only occur once in "
          "the generated sequence. The logits of the banned tokens will be set "
          "to -inf.");
ABSL_FLAG(int, no_repeat_ngram_window_size, 0,
          "The maximum number of recent tokens to consider for banning. "
          "Tokens older than this are forgotten. 0 means track all history.");
ABSL_FLAG(std::string, suppress_tokens, "",
          "A comma-separated list of tokens to suppress.");
ABSL_FLAG(std::string, constraint_regex, "",
          "Regular expression to constrain the output generation.");
ABSL_FLAG(bool, use_submodel, false,
          "Whether the submodel should be used if available.");
ABSL_FLAG(std::string, speculative_decoding, "",
          "Default speculative decoding (MTP) mode of the engine: on, off or "
          "adaptive. on speculates on every decode step; adaptive speculates "
          "while it is measured to be faster than plain decoding (on every "
          "step on backends that do not support it). on and adaptive load the "
          "drafter when the engine is created. Unset uses the runtime default "
          "(off).");
ABSL_FLAG(bool, enable_speculative_decoding, false,
          "Deprecated: use --speculative_decoding=on instead. If true and "
          "--speculative_decoding is unset, equivalent to "
          "--speculative_decoding=on.");
ABSL_FLAG(std::optional<double>, mtp_gating_half_life, std::nullopt,
          "Diagnostic: half-life, in steps, of the cost estimates of the "
          "adaptive speculative decoding policy.");
ABSL_FLAG(std::optional<double>, mtp_gating_deadband, std::nullopt,
          "Diagnostic: relative cost excess tolerated before the adaptive "
          "speculative decoding policy disables speculation.");
ABSL_FLAG(std::optional<double>, mtp_gating_margin, std::nullopt,
          "Diagnostic: relative saving a probe must show before the adaptive "
          "speculative decoding policy re-enables speculation.");
ABSL_FLAG(std::optional<int>, mtp_gating_probe_interval, std::nullopt,
          "Diagnostic: plain steps between probes of the adaptive speculative "
          "decoding policy while speculation is disabled.");
ABSL_FLAG(std::optional<int>, mtp_gating_probe_length, std::nullopt,
          "Diagnostic: speculative steps per probe of the adaptive speculative "
          "decoding policy.");
ABSL_FLAG(std::optional<int>, mtp_gating_forced_switch_period, std::nullopt,
          "Diagnostic: if > 0, the adaptive speculative decoding policy "
          "ignores its estimates and alternates between speculative and plain "
          "decoding every this many steps.");
ABSL_FLAG(std::optional<int>, mtp_num_draft_tokens, std::nullopt,
          "Number of draft tokens per MTP speculative decoding round on "
          "GPU_ARTISAN, in [1, 16]. Unset uses the model's configured draft "
          "count when present, otherwise 3.");
ABSL_FLAG(std::optional<double>, speculative_lenience, std::nullopt,
          "Lenience factor c in [0, 1] of the speculative decoding acceptance "
          "test. With c > 0, drafted tokens are also accepted with probability "
          "c when the verifier disagrees, so tokens follow "
          "(1 - c) * p + c * draft instead of the sampling distribution p. "
          "Trades output quality for speed. Unset or 0: exact.");
ABSL_FLAG(std::optional<int>, sampler_top_k, std::nullopt,
          "If set, samples with top-k/top-p sampling using this k instead of "
          "the model's default sampler. Defaults to 40 when only "
          "--sampler_top_p or --sampler_temperature is given.");
ABSL_FLAG(std::optional<double>, sampler_top_p, std::nullopt,
          "If set, samples with top-k/top-p sampling using this p instead of "
          "the model's default sampler (p defaults to 1.0).");
ABSL_FLAG(std::optional<double>, sampler_temperature, std::nullopt,
          "If set, samples with top-k/top-p sampling using this temperature "
          "instead of the model's default sampler (defaults to 1.0).");
ABSL_FLAG(std::optional<int>, sampler_seed, std::nullopt,
          "If set, the random seed of the sampler. Requires --sampler_top_k, "
          "--sampler_top_p or --sampler_temperature.");
ABSL_FLAG(std::optional<bool>, enable_neon_for_npu_greedy_sampling,
          std::nullopt, "If true, enable NEON for NPU greedy sampling.");
ABSL_FLAG(std::optional<bool>, use_hw_masking_for_npu, std::nullopt,
          "If true, use handwritten masking for NPU.");
ABSL_FLAG(std::optional<bool>, use_hw_cache_update_for_npu, std::nullopt,
          "If true, use handwritten cache update for NPU.");
ABSL_FLAG(std::optional<bool>, use_hw_ple_for_npu, std::nullopt,
          "If true, use handwritten PLE for NPU.");
ABSL_FLAG(std::optional<bool>, enable_npu_non_greedy_sampling, std::nullopt,
          "If true, enable non-greedy CPU sampling (e.g., TOP_P) inside the "
          "NPU executor when non-greedy sampler parameters are configured.");
ABSL_FLAG(bool, enable_npu_debug_logging, false,
          "If true, enable debug logging for NPU.");
ABSL_FLAG(int, npu_dynamic_kv_cache_initial_size, 0,
          "NPU models with a dynamic KV cache only. Number of tokens to "
          "allocate the KV cache for at creation time; the cache grows on "
          "demand up to max_num_tokens. 0 allocates max_num_tokens up front.");
ABSL_FLAG(int, npu_dynamic_kv_cache_growth_step, 512,
          "NPU models with a dynamic KV cache only. Minimum number of tokens "
          "to grow the KV cache by when it runs out of capacity.");
ABSL_FLAG(
    bool, disable_input_prompt_as_hint, false,
    "If true, disable the input prompt as a hint when creating the engine. "
    "This is useful to align the behavior of other languages with C++, where "
    "the input prompt is not used as a hint.");
ABSL_FLAG(bool, gpu_enable_metal_residency_set, false,
          "If true, enable metal residency set for GPU backend which prevents "
          "model weigths from being swapped out from memory. Note that it will "
          "increase the memory pressure for other applications and may cause "
          "others' crash with out-of-memory failures.");
ABSL_FLAG(std::optional<int>, experimental_gpu_kernel_batch_size, std::nullopt,
          "Experimental, for debugging only. Main GPU executor hint for the "
          "number of kernels between periodic flushes. Omit to use the model "
          "default (4 for generic models). Zero leaves flush scheduling to the "
          "backend. Smaller batches can improve UI responsiveness.");
ABSL_FLAG(std::string, gpu_use_ir_model, "default",
          "Whether to use the IR model path on the GPU backend. One of "
          "\"enabled\", \"disabled\", or \"default\". \"default\" is currently "
          "disabled.");
ABSL_FLAG(std::vector<std::string>, custom_backend_options, {},
          "Comma-separated <backend>.<option>=<value> pairs forwarded to "
          "custom executor backends (e.g., "
          "--custom_backend_options=gemma_cpp.num_threads=64).");

namespace litert::lm {

absl::StatusOr<std::optional<SpeculativeDecodingMode>>
ParseSpeculativeDecodingFlag(absl::string_view value) {
  if (value.empty()) {
    return std::nullopt;
  }
  if (absl::EqualsIgnoreCase(value, "off")) {
    return SpeculativeDecodingMode::kOff;
  }
  if (absl::EqualsIgnoreCase(value, "on")) {
    return SpeculativeDecodingMode::kOn;
  }
  if (absl::EqualsIgnoreCase(value, "adaptive")) {
    return SpeculativeDecodingMode::kAdaptive;
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Invalid --speculative_decoding: \"", value,
                   "\". Expected on, off or adaptive."));
}

// Explicit `--speculative_decoding` wins over deprecated
// `--enable_speculative_decoding`, and finite `--speculative_lenience` values
// in [0, 1] narrow cleanly from double flag storage to float.
absl::StatusOr<SpeculativeDecodingConfig> ParseSpeculativeDecodingFlags() {
  ABSL_ASSIGN_OR_RETURN(
      std::optional<SpeculativeDecodingMode> mode,
      ParseSpeculativeDecodingFlag(absl::GetFlag(FLAGS_speculative_decoding)));
  if (absl::GetFlag(FLAGS_enable_speculative_decoding)) {
    ABSL_LOG(WARNING) << "--enable_speculative_decoding is deprecated; use "
                         "--speculative_decoding=on instead.";
    if (!mode.has_value()) {
      mode = SpeculativeDecodingMode::kOn;
    }
  }
  std::optional<float> lenience;
  if (const std::optional<double> raw =
          absl::GetFlag(FLAGS_speculative_lenience);
      raw.has_value()) {
    if (!std::isfinite(*raw) || *raw < 0.0 || *raw > 1.0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid --speculative_lenience: ", *raw,
                       ". Expected a finite value in [0, 1]."));
    }
    lenience = static_cast<float>(*raw);
  }
  return SpeculativeDecodingConfig{.mode = mode, .lenience = lenience};
}

// Leaves unset executor defaults intact by returning `std::nullopt` unless at
// least one `--mtp_gating_*` override is set; otherwise validates the merged
// `MtpGatingConfig`.
absl::StatusOr<std::optional<MtpGatingConfig>> ParseMtpGatingFlags() {
  MtpGatingConfig config;
  bool overridden = false;
  auto apply = [&overridden](const auto& flag_val, auto& field) {
    if (flag_val.has_value()) {
      field = *flag_val;
      overridden = true;
    }
  };
  apply(absl::GetFlag(FLAGS_mtp_gating_half_life), config.ema_half_life_steps);
  apply(absl::GetFlag(FLAGS_mtp_gating_deadband), config.deadband);
  apply(absl::GetFlag(FLAGS_mtp_gating_margin), config.profit_margin);
  apply(absl::GetFlag(FLAGS_mtp_gating_probe_interval), config.probe_interval);
  apply(absl::GetFlag(FLAGS_mtp_gating_probe_length), config.probe_length);
  apply(absl::GetFlag(FLAGS_mtp_gating_forced_switch_period),
        config.forced_switch_period);
  if (!overridden) {
    return std::nullopt;
  }
  ABSL_RETURN_IF_ERROR(ValidateMtpGatingConfig(config));
  return config;
}

void ApplyLiteRtLibDirFlags(ExecutorSettingsBase& executor_settings) {
  const std::string litert_dispatch_lib_dir =
      absl::GetFlag(FLAGS_litert_dispatch_lib_dir);
  if (!litert_dispatch_lib_dir.empty()) {
    executor_settings.SetLitertDispatchLibDir(litert_dispatch_lib_dir);
  }
  const std::string litert_compiler_lib_dir =
      absl::GetFlag(FLAGS_litert_compiler_lib_dir);
  if (!litert_compiler_lib_dir.empty()) {
    executor_settings.SetLitertCompilerLibDir(litert_compiler_lib_dir);
  }
}

}  // namespace litert::lm
