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

// ODML pipeline to execute or benchmark LLM graph on device.
//
// The pipeline does the following
// 1) Read the corresponding parameters, weight and model file paths.
// 2) Construct a graph model with the setting.
// 3) Execute model inference and generate the output.
//
// Consider run_llm_inference_engine.sh as an example to run on android device.

#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "runtime/components/constrained_decoding/no_repeat_ngram_config.h"
#include "runtime/components/constrained_decoding/repetition_penalty_config.h"
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/engine/litert_lm_lib.h"
#include "runtime/engine/shared_flags.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/litert_lm_metrics.pb.h"
#include "runtime/util/logging.h"
#include "runtime/util/metrics_util.h"
#include "runtime/util/status_macros.h"
#if defined(LITERT_LM_NVIDIA_SPECULATIVE_BACKEND)
#include "runtime/executor/nvidia/speculative_backend.h"
#endif  // defined(LITERT_LM_NVIDIA_SPECULATIVE_BACKEND)

ABSL_FLAG(std::string, backend, "cpu",
          "Executor backend to use for LLM execution (cpu, gpu, etc.)");
ABSL_FLAG(std::string, model_path, "", "Model path to use for LLM execution.");
ABSL_FLAG(
    std::optional<std::string>, model_name, std::nullopt,
    "The name of the model being tested. In Chrome performance tests, this "
    "name is added to performance metrics to distinguish between different "
    "models.");
ABSL_FLAG(
    bool, load_model_from_descriptor, false,
    "Whether to load the model from a file descriptor rather than by path.");
ABSL_FLAG(std::string, input_prompt, "",
          "Input prompt to use for testing LLM execution.");
ABSL_FLAG(std::string, input_prompt_file, "", "File path to the input prompt.");
ABSL_FLAG(std::vector<std::string>, selected_signatures, {},
          "Optional comma-separated main-model signatures to initialize. "
          "Uses LiteRT runtime signature selection to prune inactive "
          "graphs. Empty keeps all signatures, except that NVIDIA's "
          "TensorRT-RTX backend leaves out every prefill signature but the "
          "largest. Include decode and a prefill signature; include verify "
          "when using speculative decoding.");
ABSL_FLAG(std::string, metric_proto_file_path, "",
          "Path to the file where the benchmark metrics will be saved in "
          "protobuf format. Only collected when --benchmark is true.");
ABSL_FLAG(int, prefill_chunk_size, -1,
          "Prefill chunk size for LLM execution. A positive value enables "
          "breaking the input prefill sequence into smaller chunks for "
          "incremental processing. For example, a chunk size of 128 with an "
          "input length of 300 results in 3 chunks: 128, 128, and 44 tokens. "
          "A value of -1 disables chunking. Only supported by the dynamic "
          "executor.");
ABSL_FLAG(bool, use_session, false,
          "If true, use Session instead of Conversation to run inference. "
          "Note that session does not use Jinja templates. As such, if using "
          "Jinja in LLM Metadata, the user is responsible for manually "
          "applying the prompt template to the input prompt.");
ABSL_FLAG(bool, enable_debugger, false,
          "Enable the AI Edge Debugger to write unencrypted tensor and token "
          "captures to <cache_dir>/litert_lm_debugger/<session_id>/ "
          "(overwriting any existing captures for that session). Requires "
          "--cache_dir to be set to a writable directory and "
          "--disable_cache=false.");
ABSL_FLAG(int, min_log_severity, -1,
          "Minimum log severity (-1:Default Behavior, 0:Verbose, 1:Debug, "
          "2:Info, 3:Warning, 4:Error, 5:Fatal, 1000:Silent)");

namespace {

absl::StatusOr<std::set<int>> ParsePrefillBatchSizes(
    const std::vector<std::string>& prefill_batch_sizes) {
  std::set<int> parsed_prefill_batch_sizes;
  for (const auto& prefill_batch_size : prefill_batch_sizes) {
    int size;
    if (!absl::SimpleAtoi(prefill_batch_size, &size)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid prefill batch size: ", prefill_batch_size));
    }
    parsed_prefill_batch_sizes.insert(size);
  }
  return parsed_prefill_batch_sizes;
}

std::string GetInputPrompt() {
  const std::string input_prompt = absl::GetFlag(FLAGS_input_prompt);
  const std::string input_prompt_file = absl::GetFlag(FLAGS_input_prompt_file);
  if (!input_prompt.empty() && !input_prompt_file.empty()) {
    ABSL_LOG(FATAL) << "Only one of --input_prompt and --input_prompt_file can "
                       "be specified. Currently both are specified as "
                    << input_prompt << " and " << input_prompt_file;
  }
  if (!input_prompt.empty()) {
    return input_prompt;
  }
  if (!input_prompt_file.empty()) {
    std::ifstream file(input_prompt_file);
    if (!file.is_open()) {
      std::cerr << "Error: Could not open file " << input_prompt_file
                << std::endl;
      return "";
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
  }
  // If no input prompt is provided, use the default prompt.
  return "What is the tallest building in the world?";
}

litert::lm::RepetitionPenaltyConfig GetRepetitionPenaltyConfig() {
  return litert::lm::RepetitionPenaltyConfig(
      /*repetition_penalty=*/absl::GetFlag(FLAGS_repetition_penalty),
      /*presence_penalty=*/
      absl::GetFlag(FLAGS_presence_penalty),
      /*frequency_penalty=*/
      absl::GetFlag(FLAGS_frequency_penalty),
      /*window_size=*/
      absl::GetFlag(FLAGS_repetition_window_size));
}

litert::lm::NoRepeatNgramConfig GetNoRepeatNgramConfig() {
  return litert::lm::NoRepeatNgramConfig(
      /*no_repeat_ngram_size=*/absl::GetFlag(FLAGS_no_repeat_ngram_size),
      /*window_size=*/absl::GetFlag(FLAGS_no_repeat_ngram_window_size));
}

::litert::lm::SuppressTokensConfig GetSuppressTokensConfig(
    absl::string_view input) {
  absl::flat_hash_set<int> suppress_tokens;

  for (absl::string_view s :
       absl::StrSplit(input, ',', absl::SkipWhitespace())) {
    int val;
    if (absl::SimpleAtoi(s, &val)) {
      suppress_tokens.insert(val);
    }
  }

  return ::litert::lm::SuppressTokensConfig(std::move(suppress_tokens));
}

// Writes the metrics to the given file path in protobuf format. Only used in
// benchmark mode when the metric file path is specified.
absl::Status WriteMetricsToFile(
    const std::vector<litert::lm::LitertLmMetrics>& metrics,
    const std::string& file_path) {
  if (metrics.empty()) {
    return absl::InvalidArgumentError("No metrics to write.");
  }

  ABSL_ASSIGN_OR_RETURN(auto proto_list, litert::lm::ToProtoList(metrics));

  std::ofstream out(file_path, std::ios::out | std::ios::binary);
  if (!out) {
    return absl::InternalError(
        absl::StrCat("Failed to open metric file: ", file_path));
  }
  if (!proto_list.SerializeToOstream(&out)) {
    return absl::InternalError("Failed to serialize metrics to file.");
  }
  ABSL_LOG(INFO) << "Metrics written to: " << file_path;
  return absl::OkStatus();
}

absl::Status MainHelper(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);

  int min_log_severity = absl::GetFlag(FLAGS_min_log_severity);
  if (min_log_severity >= 0) {
    litert::lm::SetMinLogSeverity(
        static_cast<litert::lm::LogSeverity>(min_log_severity));
  }

  if (argc <= 1) {
    ABSL_LOG(INFO)
        << "Example usage: ./litert_lm_main --model_path=<model_path> "
           "[--input_prompt=<input_prompt>] "
           "[--input_prompt_file=<input_prompt_file>] "
           "[--expected_output=<expected_output>] [--backend=<cpu|gpu|npu>] "
           "[--log_sink_file=<log_sink_file>] "
           "[--max_num_tokens=<max_num_tokens>] "
           "[--prefill_batch_sizes=<size1>[,<size2>,...]] "
           "[--prefill_chunk_size=<prefill_chunk_size>] "
           "[--vision_backend=<cpu|gpu|npu>] [--audio_backend=<cpu|gpu>] "
           "[--sampler_backend=<cpu|gpu>] [--benchmark] "
           "[--cache_dir=<cache_dir>] [--enable_debugger=<true|false>] "
           "[--benchmark_prefill_tokens=<num_prefill_tokens>] "
           "[--benchmark_decode_tokens=<num_decode_tokens>] "
           "[--benchmark_append_chunks=<num_chunks>] "
           "[--async=<true|false>] [--force_f32=<true|false] "
           "[--report_peak_memory_footprint] [--multi_turns=<true|false>] "
           "[--num_cpu_threads=<num_cpu_threads>] "
           "[--enable_ynnpack=<true|false|auto>] "
           "[--gpu_external_tensor_mode=<true|false>] "
           "[--configure_magic_numbers=<true|false>] "
           "[--allow_context_length_expansion=<true|false>] "
           "[--enable_thinking=<true|false>] "
           "[--thinking_token_budget=<budget>] "
           "[--verify_magic_numbers=<true|false>] "
           "[--clear_kv_cache_before_prefill=<true|false>] "
           "[--num_logits_to_print_after_decode=<num_logits_to_print>] "
           "[--score_target_text=<target_text>] "
           "[--gpu_madvise_original_shared_tensors=<true|false>] "
           "[--gpu_enable_metal_residency_set=<true|false>] "
           "[--experimental_gpu_kernel_batch_size=<nonnegative integer>] "
           "[--gpu_use_ir_model=<enabled|disabled|default>] "
           "[--preferred_device_substr=<device_substr>] "
           "[--num_threads_to_upload=<num_threads_to_upload>] "
           "[--num_threads_to_compile=<num_threads_to_compile>] "
           "[--convert_weights_on_gpu=<true|false>] "
           "[--wait_for_weights_conversion_complete_in_benchmark=<true|false>] "
           "[--optimize_shader_compilation=<true|false>] "
           "[--share_constant_tensors=<true|false>] "
           "[--num_iterations=<num_iterations>] "
           "[--sleep_between_iterations=<duration>] "
           "[--litert_dispatch_lib_dir=<litert_dispatch_lib_dir>] "
           "[--litert_compiler_lib_dir=<litert_compiler_lib_dir>] "
           "[--sampler_handles_input=<true|false>] "
           "[--disable_cache=<true|false>] "
           "[--disable_weight_cache=<true|false>] "
           "[--disable_gpu_program_cache=<true|false>] "
           "[--cache_compiled_shader_only=<true|false>] "
           "[--conv_type=<auto|float|int8>] "
           "[--repetition_penalty=<repetition_penalty>] "
           "[--presence_penalty=<presence_penalty>] "
           "[--frequency_penalty=<frequency_penalty>] "
           "[--repetition_window_size=<repetition_window_size>] "
           "[--no_repeat_ngram_size=<no_repeat_ngram_size>] "
           "[--no_repeat_ngram_window_size=<no_repeat_ngram_window_size>] "
           "[--suppress_tokens=<token1,token2,...>] "
           "[--constraint_regex=<constraint_regex>] "
           "[--speculative_decoding=<on|off|adaptive>] "
           "[--mtp_num_draft_tokens=<n in [1, 16]>] "
           "[--speculative_lenience=<c in [0, 1]>] "
           "[--sampler_top_k=<k>] [--sampler_top_p=<p>] "
           "[--sampler_temperature=<t>] [--sampler_seed=<seed>]";
    ABSL_LOG(INFO)
        << "To provide data for multimodality, use [image:/path/to/image.jpg] "
           "or [audio:/path/to/audio.wav] in the input prompt. e.g. \"Describe "
           "the image: [image:/path/to/image.jpg]\", or \"Transcribe the audio "
           "[audio:/path/to/audio.wav]\"";
    return absl::InvalidArgumentError("No arguments provided.");
  }

  litert::lm::LiteRtLmSettings settings;

  settings.backend = absl::GetFlag(FLAGS_backend);
  settings.vision_backend = absl::GetFlag(FLAGS_vision_backend);
  settings.audio_backend = absl::GetFlag(FLAGS_audio_backend);
  settings.sampler_backend = absl::GetFlag(FLAGS_sampler_backend);
  settings.model_path = absl::GetFlag(FLAGS_model_path);
  settings.model_name = absl::GetFlag(FLAGS_model_name);
  settings.load_model_from_descriptor =
      absl::GetFlag(FLAGS_load_model_from_descriptor);
  settings.input_prompt = GetInputPrompt();
  settings.selected_signatures = absl::GetFlag(FLAGS_selected_signatures);
  settings.expected_output = absl::GetFlag(FLAGS_expected_output);
  settings.log_sink_file = absl::GetFlag(FLAGS_log_sink_file);
  settings.max_num_tokens = absl::GetFlag(FLAGS_max_num_tokens);
  settings.max_output_tokens = absl::GetFlag(FLAGS_max_output_tokens);
  settings.max_num_images = absl::GetFlag(FLAGS_max_num_images);
  settings.visual_token_budget = absl::GetFlag(FLAGS_visual_token_budget);
  ABSL_ASSIGN_OR_RETURN(
      settings.prefill_batch_sizes,
      ParsePrefillBatchSizes(absl::GetFlag(FLAGS_prefill_batch_sizes)));
  settings.prefill_chunk_size = absl::GetFlag(FLAGS_prefill_chunk_size);
  settings.num_output_candidates = absl::GetFlag(FLAGS_num_output_candidates);
  settings.benchmark = absl::GetFlag(FLAGS_benchmark);
  settings.enable_profiling = absl::GetFlag(FLAGS_enable_profiling);
  settings.enable_debugger = absl::GetFlag(FLAGS_enable_debugger);
  settings.benchmark_prefill_tokens =
      absl::GetFlag(FLAGS_benchmark_prefill_tokens);
  settings.benchmark_decode_tokens =
      absl::GetFlag(FLAGS_benchmark_decode_tokens);
  settings.benchmark_append_chunks =
      absl::GetFlag(FLAGS_benchmark_append_chunks);
  settings.async = absl::GetFlag(FLAGS_async);
  settings.report_peak_memory_footprint =
      absl::GetFlag(FLAGS_report_peak_memory_footprint);
  settings.force_f32 = absl::GetFlag(FLAGS_force_f32);
  settings.multi_turns = absl::GetFlag(FLAGS_multi_turns);
  settings.num_cpu_threads = absl::GetFlag(FLAGS_num_cpu_threads);
  settings.enable_ynnpack = absl::GetFlag(FLAGS_enable_ynnpack);
  settings.gpu_external_tensor_mode =
      absl::GetFlag(FLAGS_gpu_external_tensor_mode);
  settings.configure_magic_numbers =
      absl::GetFlag(FLAGS_configure_magic_numbers);
  settings.allow_context_length_expansion =
      absl::GetFlag(FLAGS_allow_context_length_expansion);
  settings.enable_thinking = absl::GetFlag(FLAGS_enable_thinking);
  settings.thinking_token_budget = absl::GetFlag(FLAGS_thinking_token_budget);
  settings.verify_magic_numbers = absl::GetFlag(FLAGS_verify_magic_numbers);
  settings.clear_kv_cache_before_prefill =
      absl::GetFlag(FLAGS_clear_kv_cache_before_prefill);
  settings.num_logits_to_print_after_decode =
      absl::GetFlag(FLAGS_num_logits_to_print_after_decode);
  settings.score_target_text = absl::GetFlag(FLAGS_score_target_text);
  settings.gpu_madvise_original_shared_tensors =
      absl::GetFlag(FLAGS_gpu_madvise_original_shared_tensors);
  settings.gpu_enable_metal_residency_set =
      absl::GetFlag(FLAGS_gpu_enable_metal_residency_set);
  settings.experimental_gpu_kernel_batch_size =
      absl::GetFlag(FLAGS_experimental_gpu_kernel_batch_size);
  ABSL_ASSIGN_OR_RETURN(settings.gpu_use_ir_model,
                        litert::lm::GetUseIrModelFromString(
                            absl::GetFlag(FLAGS_gpu_use_ir_model)));
  settings.disable_cache = absl::GetFlag(FLAGS_disable_cache);
  settings.disable_weight_cache = absl::GetFlag(FLAGS_disable_weight_cache);
  settings.disable_gpu_program_cache =
      absl::GetFlag(FLAGS_disable_gpu_program_cache);
  settings.cache_dir = absl::GetFlag(FLAGS_cache_dir);
  settings.cache_compiled_shaders_only =
      absl::GetFlag(FLAGS_cache_compiled_shaders_only);
  settings.preferred_device_substr =
      absl::GetFlag(FLAGS_preferred_device_substr);
  settings.num_threads_to_upload = absl::GetFlag(FLAGS_num_threads_to_upload);
  settings.num_threads_to_compile = absl::GetFlag(FLAGS_num_threads_to_compile);
  settings.convert_weights_on_gpu = absl::GetFlag(FLAGS_convert_weights_on_gpu);
  settings.wait_for_weights_conversion_complete_in_benchmark =
      absl::GetFlag(FLAGS_wait_for_weights_conversion_complete_in_benchmark);
  settings.optimize_shader_compilation =
      absl::GetFlag(FLAGS_optimize_shader_compilation);
  settings.share_constant_tensors = absl::GetFlag(FLAGS_share_constant_tensors);
  settings.use_session = absl::GetFlag(FLAGS_use_session);
  settings.num_iterations = absl::GetFlag(FLAGS_num_iterations);
  settings.sleep_between_iterations =
      absl::GetFlag(FLAGS_sleep_between_iterations);
  settings.litert_dispatch_lib_dir =
      absl::GetFlag(FLAGS_litert_dispatch_lib_dir);
  settings.litert_compiler_lib_dir =
      absl::GetFlag(FLAGS_litert_compiler_lib_dir);
  settings.sampler_handles_input = absl::GetFlag(FLAGS_sampler_handles_input);
  settings.conv_type =
      absl::GetFlag(FLAGS_conv_type) == "float"  ? litert::lm::ConvType::kFloat
      : absl::GetFlag(FLAGS_conv_type) == "int8" ? litert::lm::ConvType::kInt8
                                                 : litert::lm::ConvType::kAuto;
  settings.repetition_penalty_config = GetRepetitionPenaltyConfig();
  settings.no_repeat_ngram_config = GetNoRepeatNgramConfig();
  settings.suppress_tokens_config =
      GetSuppressTokensConfig(absl::GetFlag(FLAGS_suppress_tokens));
  settings.constraint_regex = absl::GetFlag(FLAGS_constraint_regex);
  settings.use_submodel = absl::GetFlag(FLAGS_use_submodel);
  ABSL_ASSIGN_OR_RETURN(
      const litert::lm::SpeculativeDecodingConfig speculative_config,
      litert::lm::ParseSpeculativeDecodingFlags());
  settings.speculative_decoding_mode = speculative_config.mode;
  settings.speculative_lenience = speculative_config.lenience;
  settings.mtp_gating_half_life = absl::GetFlag(FLAGS_mtp_gating_half_life);
  settings.mtp_gating_deadband = absl::GetFlag(FLAGS_mtp_gating_deadband);
  settings.mtp_gating_margin = absl::GetFlag(FLAGS_mtp_gating_margin);
  settings.mtp_gating_probe_interval =
      absl::GetFlag(FLAGS_mtp_gating_probe_interval);
  settings.mtp_gating_probe_length =
      absl::GetFlag(FLAGS_mtp_gating_probe_length);
  settings.mtp_gating_forced_switch_period =
      absl::GetFlag(FLAGS_mtp_gating_forced_switch_period);
  settings.mtp_num_draft_tokens = absl::GetFlag(FLAGS_mtp_num_draft_tokens);
  settings.sampler_top_k = absl::GetFlag(FLAGS_sampler_top_k);
  settings.sampler_top_p = absl::GetFlag(FLAGS_sampler_top_p);
  settings.sampler_temperature = absl::GetFlag(FLAGS_sampler_temperature);
  settings.sampler_seed = absl::GetFlag(FLAGS_sampler_seed);
  settings.enable_neon_for_npu_greedy_sampling =
      absl::GetFlag(FLAGS_enable_neon_for_npu_greedy_sampling);
  settings.use_hw_masking_for_npu = absl::GetFlag(FLAGS_use_hw_masking_for_npu);
  settings.use_hw_cache_update_for_npu =
      absl::GetFlag(FLAGS_use_hw_cache_update_for_npu);
  settings.use_hw_ple_for_npu = absl::GetFlag(FLAGS_use_hw_ple_for_npu);
  settings.enable_npu_non_greedy_sampling =
      absl::GetFlag(FLAGS_enable_npu_non_greedy_sampling);
  settings.enable_npu_debug_logging =
      absl::GetFlag(FLAGS_enable_npu_debug_logging);
  settings.npu_dynamic_kv_cache_initial_size =
      absl::GetFlag(FLAGS_npu_dynamic_kv_cache_initial_size);
  settings.npu_dynamic_kv_cache_growth_step =
      absl::GetFlag(FLAGS_npu_dynamic_kv_cache_growth_step);
  settings.disable_input_prompt_as_hint =
      absl::GetFlag(FLAGS_disable_input_prompt_as_hint);
  litert::lm::CustomBackendConfig custom_backend_config;
  ABSL_RETURN_IF_ERROR(custom_backend_config.SetOptionsFromStrings(
      absl::GetFlag(FLAGS_custom_backend_options)));
  settings.custom_backend_options = std::move(custom_backend_config.options);

  // Match the prefill signature to the benchmarked prefill length if not set on
  // benchmark mode. max_num_tokens (the KV cache size) is not derived from the
  // benchmark tokens: pass --max_num_tokens explicitly to benchmark with a
  // specific KV cache size, otherwise the model or engine default is used.
  if (settings.benchmark && settings.benchmark_prefill_tokens > 0 &&
      settings.prefill_batch_sizes.empty()) {
    settings.prefill_batch_sizes.insert(settings.benchmark_prefill_tokens);
  }

#if defined(LITERT_LM_NVIDIA_SPECULATIVE_BACKEND)
  // Registers the NVIDIA speculative decoding backend if the model has a drafter
  // that only it runs. Does nothing for every other model, backend and flag.
  // ParseSpeculativeDecodingFlags() already folds --enable_speculative_decoding
  // into settings.speculative_decoding_mode.
  // TODO(jingjiangli): Follow the static registration pattern used by other
  // backends once the new Executor API lands.
  litert::lm::nvidia::MaybeRegisterSpeculativeBackend(
      settings.backend, settings.model_path, settings.litert_dispatch_lib_dir,
      settings.speculative_decoding_mode, /*deprecated_enable=*/false);
#endif  // defined(LITERT_LM_NVIDIA_SPECULATIVE_BACKEND)

  std::vector<litert::lm::LitertLmMetrics> metrics;
  const std::string metric_proto_file_path =
      absl::GetFlag(FLAGS_metric_proto_file_path);
  const bool collect_metrics =
      (settings.benchmark && !metric_proto_file_path.empty());

  ABSL_RETURN_IF_ERROR(
      litert::lm::RunLiteRtLm(settings, collect_metrics ? &metrics : nullptr));

  if (collect_metrics) {
    ABSL_RETURN_IF_ERROR(WriteMetricsToFile(metrics, metric_proto_file_path));
  }

  return absl::OkStatus();
}

}  // namespace

int main(int argc, char** argv) {
  absl::Status status = MainHelper(argc, argv);
  if (!status.ok()) {
    ABSL_LOG(ERROR) << "Failed to run litert_lm: " << status;
    return static_cast<int>(status.code());
  }
  return 0;
}
