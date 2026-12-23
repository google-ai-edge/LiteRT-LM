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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_LITERT_LM_LIB_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_LITERT_LM_LIB_H_

#include <filesystem>
#include <fstream>
#include <ios>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/log_severity.h"  // from @com_google_absl
#include "absl/container/btree_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/log_entry.h"  // from @com_google_absl
#include "absl/log/log_sink.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "litert/core/util/memory_profiling/memory_monitor.h"  // from @litert
#include "runtime/components/constrained_decoding/no_repeat_ngram_config.h"
#include "runtime/components/constrained_decoding/repetition_penalty_config.h"
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/conversation/conversation.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/thinking_config.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/ynnpack_mode.h"
#include "runtime/proto/llm_model_type.pb.h"

namespace litert {
namespace lm {

class FileLogSink : public absl::LogSink {
 public:
  explicit FileLogSink(const std::string& filename) {
    std::filesystem::path path(filename);
    if (path.has_parent_path()) {
      std::filesystem::create_directories(path.parent_path());
    }
    file_.open(filename, std::ios_base::app);
  }

  void Send(const absl::LogEntry& entry) override {
    absl::MutexLock lock(&mutex_);
    file_ << entry.text_message_with_prefix_and_newline();
  }

 private:
  absl::Mutex mutex_;
  std::ofstream file_;
};

// Input data type for GPU Convolution and Fully Connected operations.
enum class ConvType {
  kAuto,   // Either float32/16 or int8 depending on the model.
  kFloat,  // Either float32 or float16 depending on the activation data type.
  kInt8,   // int8 quantized. Better latency with risk of less accuracy.
};

struct LiteRtLmSettings {
  std::string backend = "gpu";
  std::optional<std::string> vision_backend = std::nullopt;
  std::optional<std::string> audio_backend = std::nullopt;
  std::string sampler_backend = "";
  std::string model_path;
  std::optional<std::string> model_name = std::nullopt;
  bool load_model_from_descriptor = false;
  std::string input_prompt = "What is the tallest building in the world?";
  std::optional<std::string> expected_output = std::nullopt;
  std::optional<std::string> log_sink_file = std::nullopt;
  int max_num_tokens = 0;
  bool use_ringbuffers = false;
  // The maximum number of tokens to generate. For thinking models, both
  // thinking (reasoning) tokens and the final response tokens count towards
  // this limit.
  int max_output_tokens = -1;
  int max_num_images = 0;
  int visual_token_budget = -1;
  absl::LogSeverity min_log_level = absl::LogSeverity::kInfo;
  std::set<int> prefill_batch_sizes;
  // Empty preserves the model's default signature set.
  std::vector<std::string> selected_signatures;
  int num_output_candidates = 1;
  bool benchmark = false;
  bool enable_profiling = false;
  bool enable_debugger = false;
  int benchmark_prefill_tokens = 0;
  int benchmark_decode_tokens = 0;
  // Number of user message chunks appended with `has_pending_message = true`
  // before closing the turn with an empty message (`has_pending_message =
  // false`) and decoding once. `0` runs the standard single-message path.
  int benchmark_append_chunks = 0;
  bool async = true;
  // Reports the peak host memory of the process. On supported devices, the
  // accelerator memory may also be reported.
  bool report_peak_memory_footprint = false;
  bool force_f32 = false;
  bool multi_turns = false;
  int num_cpu_threads = 0;
  // Delegate supported CPU operations to YNNPACK before XNNPACK.
  // Can be true (on), false (off), or auto (enabled only for non-Gemma models
  // if SDPA ops are present and odml.fused_sdpa_cache_update is absent, and
  // only in builds that have YNNPACK, and not on iOS).
  YnnpackMode enable_ynnpack = YnnpackMode::kAuto;
  // Set external tensor mode false by default since it runs slightly faster
  // during decode as the layout changes optimized for GPU inference is done by
  // GPU, not by CPU.
  bool gpu_external_tensor_mode = false;
  bool configure_magic_numbers = true;
  bool allow_context_length_expansion = false;
  // If set, overrides the model's default thinking behavior (the chat
  // template's enable_thinking). When both `enable_thinking` and
  // `thinking_token_budget` are std::nullopt, uses the model default.
  std::optional<bool> enable_thinking = std::nullopt;
  // If set, caps the number of thinking (reasoning) tokens (-1 for unlimited,
  // 0 for disabled, > 0 for max thinking tokens). If set without
  // `enable_thinking`, enables thinking when non-zero and disables it when 0.
  std::optional<int> thinking_token_budget = std::nullopt;
  bool verify_magic_numbers = false;
  bool clear_kv_cache_before_prefill = true;
  int num_logits_to_print_after_decode = 0;
  std::optional<std::string> score_target_text = std::nullopt;
  bool gpu_madvise_original_shared_tensors = true;
  bool gpu_enable_metal_residency_set = false;
  std::optional<int> experimental_gpu_kernel_batch_size = std::nullopt;
  // std::nullopt means "default", which is currently disabled.
  std::optional<bool> gpu_use_ir_model = std::nullopt;
  bool disable_cache = false;
  bool disable_weight_cache = false;
  bool disable_gpu_program_cache = false;
  std::string cache_dir = "";
  int prefill_chunk_size = -1;
  std::string preferred_device_substr = "";
  int num_threads_to_upload = -1;
  int num_threads_to_compile = -1;
  bool convert_weights_on_gpu = true;
  bool wait_for_weights_conversion_complete_in_benchmark = true;
  bool optimize_shader_compilation = true;
  bool share_constant_tensors = true;
  // If true, use Session instead of Conversation to run the inference.
  // Note that session does not add necessary prompt templates.
  bool use_session = false;
  int num_iterations = 1;
  absl::Duration sleep_between_iterations = absl::ZeroDuration();
  std::string litert_dispatch_lib_dir = "";
  std::string litert_compiler_lib_dir = "";
  bool sampler_handles_input = true;
  ConvType conv_type = ConvType::kAuto;
  bool cache_compiled_shaders_only = false;
  RepetitionPenaltyConfig repetition_penalty_config =
      RepetitionPenaltyConfig::Default();
  NoRepeatNgramConfig no_repeat_ngram_config = NoRepeatNgramConfig::Default();
  SuppressTokensConfig suppress_tokens_config = SuppressTokensConfig::Default();
  std::string constraint_regex = "";
  bool use_submodel = false;
  // Default speculative decoding mode of the engine, which sessions inherit.
  // kOn and kAdaptive load the MTP drafter when the engine is created.
  // std::nullopt uses the runtime default (off).
  std::optional<SpeculativeDecodingMode> speculative_decoding_mode;
  // Deprecated: use `speculative_decoding_mode` instead. If true and
  // `speculative_decoding_mode` is unset, equivalent to kOn.
  bool enable_speculative_decoding = false;
  // Diagnostic overrides of the adaptive speculative decoding policy.
  std::optional<double> mtp_gating_half_life;
  std::optional<double> mtp_gating_deadband;
  std::optional<double> mtp_gating_margin;
  std::optional<int> mtp_gating_probe_interval;
  std::optional<int> mtp_gating_probe_length;
  std::optional<int> mtp_gating_forced_switch_period;
  // Number of draft tokens per MTP speculative decoding round on GPU_ARTISAN,
  // in [1, GpuArtisanConfig::kMaxNumDraftTokens]. Unset uses the model's
  // configured draft count when present, otherwise
  // GpuArtisanConfig::kDefaultNumDraftTokens.
  std::optional<int> mtp_num_draft_tokens;
  // Lenience factor of the speculative acceptance test.
  std::optional<float> speculative_lenience;
  // Session sampler overrides. If any of top-k, top-p or temperature is set,
  // the session samples with TOP_P sampling; unset fields default to k=40, p=1
  // and temperature=1. `sampler_seed` requires one of them: without a sampler
  // type, the session takes the model's default sampler parameters, seed
  // included.
  std::optional<int> sampler_top_k;
  std::optional<double> sampler_top_p;
  std::optional<double> sampler_temperature;
  std::optional<int> sampler_seed;
  std::optional<bool> enable_neon_for_npu_greedy_sampling = std::nullopt;
  std::optional<bool> use_hw_masking_for_npu = std::nullopt;
  std::optional<bool> use_hw_cache_update_for_npu = std::nullopt;
  std::optional<bool> use_hw_ple_for_npu = std::nullopt;
  std::optional<bool> enable_npu_non_greedy_sampling = std::nullopt;
  bool enable_npu_debug_logging = false;
  // NPU dynamic KV cache allocation. See NpuConfig for semantics.
  int npu_dynamic_kv_cache_initial_size = 0;
  int npu_dynamic_kv_cache_growth_step = 512;
  bool disable_input_prompt_as_hint = false;
  absl::flat_hash_map<std::string, std::string> custom_backend_options;
};

// Memory usage in megabytes (MiB), split into CPU and accelerator (GPU / NPU)
// shares. For a single sample, `total_mb == cpu_mb + accelerator_mb`.
struct MemorySplitMb {
  float total_mb = 0.0f;
  float cpu_mb = 0.0f;
  float accelerator_mb = 0.0f;
};

struct LitertLmMetrics {
  std::optional<BenchmarkInfo> benchmark_info;
  // All peak memory fields below are cumulative high-water marks measured from
  // before engine creation through the end of the current iteration (so across
  // iterations of a multi-iteration run they are monotonically non-decreasing,
  // and the final iteration reflects the overall peak of the run).

  // Deprecated: use `peak_resident_ram_mb` instead. Populated with
  // `peak_resident_ram_mb->total_mb` (CPU + accelerator) when available.
  float peak_mem_mb = 0.0f;
  // Deprecated: use `peak_os_attributed_mb` instead. Populated with
  // `peak_os_attributed_mb->total_mb` (CPU + accelerator) when available.
  float peak_private_mb = 0.0f;
  // Cumulative peak physical memory resident in RAM (CPU + accelerator), in MB,
  // kept as the whole split from the sample where total resident RAM peaked.
  // Unset when peak memory reporting is disabled or unsupported.
  std::optional<MemorySplitMb> peak_resident_ram_mb;
  // Cumulative peak memory attributed to the process by the OS (CPU +
  // accelerator), in MB, kept as the whole split from the sample where total
  // OS-attributed memory peaked. Unset when peak memory reporting is disabled
  // or unsupported.
  std::optional<MemorySplitMb> peak_os_attributed_mb;
  // Cumulative peak accelerator (GPU / NPU) memory used by the process, in MB.
  // Unset when peak memory reporting is disabled or accelerator memory is not
  // reported for this run.
  std::optional<float> peak_accelerator_mb;
  // Breakdown of `peak_accelerator_mb` into platform-specific categories from
  // the sample where accelerator memory peaked, in MB.
  std::vector<std::pair<std::string, float>> peak_accelerator_breakdown_mb;
};

// Aggregated statistics of the metrics collected over multiple iterations of
// the same benchmark: medians for timing/throughput metrics and maxima for
// cumulative peak memory metrics. Metrics which were not reported by any
// iteration are left empty / unset.
struct AggregatedLitertLmMetrics {
  // The number of iterations the statistics are computed from.
  int num_iterations = 0;
  // Median duration of each initialization phase, keyed by the phase name.
  absl::btree_map<std::string, absl::Duration> init_phases;
  // Median duration of each profiling mark, keyed by the mark name.
  absl::btree_map<std::string, absl::Duration> mark_durations;
  // Median time to the first token, in seconds.
  std::optional<double> time_to_first_token_sec;
  // Median elapsed time from engine init start to first decoded token, in
  // seconds.
  std::optional<double> init_to_first_token_sec;
  // Median prefill / decode speed, in tokens per second, indexed by the turn
  // index within an iteration.
  std::vector<double> prefill_tokens_per_sec;
  std::vector<double> decode_tokens_per_sec;
  // Deprecated: use `peak_resident_ram_mb` and `peak_os_attributed_mb` instead.
  // Maximum peak memory usage across iterations, in MB.
  std::optional<float> peak_mem_mb;
  std::optional<float> peak_private_mb;
  // Maximum peak physical memory resident in RAM (CPU + accelerator) across
  // iterations, in MB. Selected as the whole `MemorySplitMb` from the iteration
  // with the highest `total_mb` so `total_mb == cpu_mb + accelerator_mb` is
  // preserved.
  std::optional<MemorySplitMb> peak_resident_ram_mb;
  // Maximum peak memory attributed to the process by the OS (CPU + accelerator)
  // across iterations, in MB. Selected as the whole `MemorySplitMb` from the
  // iteration with the highest `total_mb` so `total_mb == cpu_mb +
  // accelerator_mb` is preserved.
  std::optional<MemorySplitMb> peak_os_attributed_mb;
  // Maximum peak accelerator (GPU / NPU) memory across iterations, in MB.
  std::optional<float> peak_accelerator_mb;
  // Breakdown of `peak_accelerator_mb` into platform-specific categories, in
  // MB, keyed by category name, taken from the iteration with the highest
  // `peak_accelerator_mb`.
  absl::btree_map<std::string, float> peak_accelerator_breakdown_mb;
};

// Aggregates per-iteration benchmark metrics collected by RunLiteRtLm.
// Timing and throughput metrics are aggregated by median (for an even number of
// values, the average of the two middle values). Cumulative peak memory metrics
// are aggregated by maximum across iterations (for a monotonically
// non-decreasing series this equals the final iteration / overall run peak).
AggregatedLitertLmMetrics ComputeMedianMetrics(
    const std::vector<LitertLmMetrics>& metrics);

// Logs single-iteration benchmark metrics to INFO (and any registered log
// sinks, e.g. when `settings.log_sink_file` is set).
void LogBenchmarkInfo(const BenchmarkInfo& benchmark_info,
                      const LiteRtLmSettings& settings);

// Logs aggregated benchmark metrics (medians for timing/throughput and maxima
// for peak memory) to INFO (and any registered log sinks, e.g. when
// `settings.log_sink_file` is set).
void LogAggregatedMetrics(const AggregatedLitertLmMetrics& aggregated,
                          const LiteRtLmSettings& settings);

// Builds the content list from the input data.
absl::StatusOr<nlohmann::json> BuildContentList(
    const std::vector<InputData>& input_data, const LiteRtLmSettings& settings);

// Creates the EngineSettings from the LiteRtLmSettings.
absl::StatusOr<EngineSettings> CreateEngineSettings(
    const LiteRtLmSettings& settings);

// Creates an Engine instance from the settings.
absl::StatusOr<std::unique_ptr<Engine>> CreateEngine(
    const LiteRtLmSettings& settings, const EngineSettings& engine_settings);

// Creates the SessionConfig from the LiteRtLmSettings.
SessionConfig CreateSessionConfig(const LiteRtLmSettings& settings);

// Resolves `settings.enable_thinking` and `settings.thinking_token_budget` into
// a `ThinkingConfig` for `ConversationConfig`. Returns `std::nullopt` when both
// fields are unset (deferring to the model default), or `InvalidArgumentError`
// if `thinking_token_budget < -1` or if the two fields contradict each other
// (`enable_thinking == true` with `thinking_token_budget == 0`, or
// `enable_thinking == false` with a non-zero `thinking_token_budget`).
absl::StatusOr<std::optional<ThinkingConfig>> ResolveThinkingConfig(
    const LiteRtLmSettings& settings);

// Builds OptionalArgs for Conversation::SendMessage from settings and model
// type (including per-model visual_token_budget arguments).
OptionalArgs BuildOptionalArgs(const LiteRtLmSettings& settings,
                               const proto::LlmModelType& llm_model_type);
// Runs a single Conversation turn, optionally appending
// `settings.benchmark_append_chunks` user chunks (`has_pending_message = true`)
// before closing the turn and decoding once.
absl::StatusOr<Message> RunSingleTurnConversation(
    const nlohmann::json& content_list, const LiteRtLmSettings& settings,
    Engine* engine, Conversation* conversation);

// Runs the LLM inference with the given settings.
// If metrics is not null, the metrics will be populated with the metrics from
// the inference. Results from each iteration is saved in the vector.
absl::Status RunLiteRtLm(const LiteRtLmSettings& settings,
                         std::vector<LitertLmMetrics>* metrics = nullptr);

// Returns true if stdout is a TTY and colors should be used.
bool UseColor();

// Prints a JSON-formatted message to stdout and captures the text content.
// Handles streaming and non-streaming modes, as well as multiple channels
// (e.g. thinking vs final answer) and applies color coding if UseColor() is
// true.
//
// Parameters:
//   - message: The JSON message to print.
//   - captured_output: Stream to collect the raw text content (without tags or
//   colors).
//   - active_channel: In streaming mode, tracks the currently active channel.
//                     Must be persisted between calls for the same stream.
//   - streaming: Set to true if printing chunks as they arrive.
absl::Status PrintMessage(const nlohmann::ordered_json& message,
                          std::stringstream& captured_output,
                          std::string* active_channel = nullptr,
                          bool streaming = false);

namespace internal {

// Populates the peak memory fields of `metric` from `peaks`.
void PopulateMemoryMetrics(const litert::profiling::MemoryPeaks& peaks,
                           LitertLmMetrics& metric);

// Returns whether `MemoryMonitor::Start()` should be deferred until after
// `CreateEngine()` for `engine_settings`.
//
// TODO(b/586565370): Remove once spawning a background thread before CPU engine
// initialization on Windows no longer slows down CPU decode.
bool ShouldDeferMemoryMonitorStart(const EngineSettings& engine_settings);

}  // namespace internal

}  // namespace lm
}  // namespace litert

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_LITERT_LM_LIB_H_
