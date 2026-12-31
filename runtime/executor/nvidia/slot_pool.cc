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

#include "runtime/executor/nvidia/slot_pool.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/embedding_lookup/embedding_lookup_text.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/components/sampling_uniforms.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/llm_litert_compiled_model_executor_factory.h"
#include "runtime/executor/llm_processed_context.h"
#include "runtime/executor/nvidia/executor_internals.h"
#include "runtime/executor/nvidia/host_slot_step_runner.h"
#include "runtime/executor/nvidia/nvidia_slot_step_runner.h"
#include "runtime/executor/nvidia/slot_step_runner.h"
#include "runtime/executor/nvidia_mtp_drafter_support.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/litert_util.h"
#include "runtime/util/log_tensor_buffer.h"
#include "runtime/util/lora_util.h"
#include "runtime/util/status_macros.h"

namespace litert::lm::nvidia {
namespace {

using Internals = ExecutorInternals;

constexpr absl::string_view kDecodeSignature = "decode";
constexpr char kWaitUsEnvVar[] = "LITERT_NVIDIA_EXECUTOR_SLOTS_WAIT_US";

std::atomic<int64_t> g_total_pools_created{0};

struct PoolRegistryEntry {
  absl::Mutex init_mu;
  absl::CondVar init_cv;
  std::weak_ptr<SlotPool> pool ABSL_GUARDED_BY(init_mu);
  // True from the moment a registry-managed `SlotPool` is published until its
  // full destructor (including `runner_`, `slots_`, `stock_owner_`,
  // `owned_env_`, and `owned_resources_`) has finished running. Prevents a
  // concurrent `AcquireOrCreate` for the same model from loading a second copy
  // while the previous pool is still releasing GPU memory / dispatch handles.
  bool active ABSL_GUARDED_BY(init_mu) = false;
};

class SlotPoolRegistry {
 public:
  static SlotPoolRegistry& Instance() {
    static absl::NoDestructor<SlotPoolRegistry> instance;
    return *instance;
  }

  std::shared_ptr<PoolRegistryEntry> GetOrCreateEntry(const std::string& key) {
    absl::MutexLock lock(&mu_);
    auto& entry = entries_[key];
    if (entry == nullptr) {
      entry = std::make_shared<PoolRegistryEntry>();
    }
    return entry;
  }

  // Erases `key` from `entries_` if `entries_[key]` is `caller_entry` and no
  // other thread or pool deleter holds a reference to it (`use_count() == 2`:
  // the map slot plus `caller_entry`). Never locks `init_mu`, so `mu_` and
  // `init_mu` are never nested.
  void PruneIfUnused(const std::string& key,
                     const std::shared_ptr<PoolRegistryEntry>& caller_entry) {
    if (key.empty() || caller_entry == nullptr) {
      return;
    }
    absl::MutexLock lock(&mu_);
    auto it = entries_.find(key);
    if (it != entries_.end() && it->second == caller_entry &&
        it->second.use_count() == 2) {
      entries_.erase(it);
    }
  }

 private:
  absl::Mutex mu_;
  absl::flat_hash_map<std::string, std::shared_ptr<PoolRegistryEntry>> entries_
      ABSL_GUARDED_BY(mu_);
};

std::optional<ActivationDataType> SamplerDataType(ElementType type) {
  if (type == ElementType::Float16) {
    return ActivationDataType::FLOAT16;
  }
  if (type == ElementType::Float32) {
    return ActivationDataType::FLOAT32;
  }
  return std::nullopt;
}

proto::SamplerParameters ResolveExecutorSamplerParams(
    const std::optional<proto::SamplerParameters>& sampler_params) {
  if (!sampler_params.has_value() ||
      sampler_params->type() == proto::SamplerParameters::TYPE_UNSPECIFIED) {
    return GreedySamplerParams();
  }
  return NormalizeSamplerParams(*sampler_params);
}

const TensorBuffer* FindBufferOrNull(
    const absl::flat_hash_map<absl::string_view, TensorBuffer>& buffers,
    const std::optional<std::string>& name) {
  if (!name.has_value()) {
    return nullptr;
  }
  if (const auto it = buffers.find(*name); it != buffers.end()) {
    return &it->second;
  }
  return nullptr;
}

size_t GetTokenWindowSize(const EmbeddingLookupManager* lookup) {
  if (lookup == nullptr) {
    return 1;
  }
  const EmbeddingLookupText* text_lookup = lookup->GetTextEmbeddingLookup();
  return text_lookup == nullptr ? 1 : text_lookup->GetTokenWindowSize();
}

std::vector<int> GetPrecedingTokens(const ProcessedTokens& processed_tokens,
                                    int num_tokens,
                                    int num_trailing_tokens_to_skip) {
  if (num_tokens <= 0) {
    return {};
  }
  const int end = processed_tokens.TokenCount() - num_trailing_tokens_to_skip;
  if (end <= 0) {
    return {};
  }
  std::vector<int> preceding;
  preceding.reserve(num_tokens);
  for (int step = std::max(0, end - num_tokens); step < end; ++step) {
    const std::vector<int> token = processed_tokens.GetTokenAtStep(step);
    preceding.push_back(token.empty() ? -1 : token[0]);
  }
  return preceding;
}

absl::StatusOr<TensorBuffer> CreateHostOutputBuffer(
    Environment& env, CompiledModel& compiled_model, size_t signature_index,
    size_t output_index, RankedTensorType tensor_type) {
  LITERT_ASSIGN_OR_RETURN(
      std::vector<Layout> runtime_layouts,
      compiled_model.GetOutputTensorLayouts(signature_index,
                                            /*update_allocation=*/true));
  Layout runtime_layout = runtime_layouts[output_index];
  LITERT_ASSIGN_OR_RETURN(auto requirements,
                          compiled_model.GetOutputBufferRequirements(
                              signature_index, output_index));
  LITERT_ASSIGN_OR_RETURN(auto strides, requirements.Strides());
  if (!strides.empty()) {
    auto dims = runtime_layout.Dimensions();
    runtime_layout = Layout(litert::Dimensions(dims.begin(), dims.end()),
                            litert::Strides(strides.begin(), strides.end()));
  }
  RankedTensorType host_tensor_type(tensor_type.ElementType(),
                                    std::move(runtime_layout));
  LITERT_ASSIGN_OR_RETURN(size_t size, requirements.BufferSize());
  LITERT_ASSIGN_OR_RETURN(auto buffer, TensorBuffer::CreateManaged(
                                           env, TensorBufferType::kHostMemory,
                                           std::move(host_tensor_type), size));
  return buffer;
}

// Returns the directory LiteRT loads its dispatch library from for `settings`.
std::string DispatchLibraryDir(const LlmExecutorSettings& settings) {
  if (!settings.GetLitertDispatchLibDir().empty()) {
    return settings.GetLitertDispatchLibDir();
  }
  const std::string model_path(
      settings.GetModelAssets().GetPath().value_or(""));
  return std::filesystem::path(model_path).parent_path().string();
}

// Opens a dedicated `ModelResources` instance for the pool so the pool's
// resources outlive whichever engine handle created it first.
absl::StatusOr<std::unique_ptr<ModelResources>> OpenPoolModelResources(
    const std::string& model_path) {
  ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
                        ModelAssets::Create(model_path));
  if (ModelResourcesRegistry::Instance().CanLoad(model_assets)) {
    return ModelResourcesRegistry::Instance().Create(model_assets);
  }
  return BuildLiteRtCompiledModelResources(model_assets);
}

// Returns the settings for creating the shared stock executor: speculative
// decoding off and sampler input handling disabled (each slot manages its own
// decode inputs and sampling).
LlmExecutorSettings BaseStockExecutorSettings(
    const LlmExecutorSettings& caller_settings) {
  LlmExecutorSettings settings = caller_settings;
  SpeculativeDecodingConfig spec_config =
      settings.GetSpeculativeDecodingConfig();
  spec_config.mode = SpeculativeDecodingMode::kOff;
  settings.SetSpeculativeDecodingConfig(spec_config);
  AdvancedSettings advanced =
      settings.GetAdvancedSettings().value_or(AdvancedSettings());
  advanced.sampler_handles_input = false;
  settings.SetAdvancedSettings(advanced);
  return settings;
}

bool BackendConfigsMatch(const LlmExecutorSettings& a,
                         const LlmExecutorSettings& b) {
  const auto a_cpu = a.GetBackendConfig<CpuConfig>();
  const auto b_cpu = b.GetBackendConfig<CpuConfig>();
  if (a_cpu.ok() != b_cpu.ok()) return false;
  if (a_cpu.ok()) {
    return a_cpu->kv_increment_size == b_cpu->kv_increment_size &&
           a_cpu->prefill_chunk_size == b_cpu->prefill_chunk_size &&
           a_cpu->number_of_threads == b_cpu->number_of_threads &&
           a_cpu->enable_ynnpack == b_cpu->enable_ynnpack;
  }
  const auto a_npu = a.GetBackendConfig<NpuConfig>();
  const auto b_npu = b.GetBackendConfig<NpuConfig>();
  if (a_npu.ok() != b_npu.ok()) return false;
  if (a_npu.ok()) {
    return a_npu->use_generic_litert_compiler_plugin ==
               b_npu->use_generic_litert_compiler_plugin &&
           a_npu->enable_neon_for_npu_greedy_sampling ==
               b_npu->enable_neon_for_npu_greedy_sampling &&
           a_npu->use_hw_masking_for_npu == b_npu->use_hw_masking_for_npu &&
           a_npu->use_hw_cache_update_for_npu ==
               b_npu->use_hw_cache_update_for_npu &&
           a_npu->use_hw_ple_for_npu == b_npu->use_hw_ple_for_npu &&
           a_npu->enable_npu_non_greedy_sampling ==
               b_npu->enable_npu_non_greedy_sampling &&
           a_npu->enable_npu_debug_logging == b_npu->enable_npu_debug_logging;
  }
  const auto a_gpu = a.GetBackendConfig<GpuConfig>();
  const auto b_gpu = b.GetBackendConfig<GpuConfig>();
  if (a_gpu.ok() != b_gpu.ok()) return false;
  if (a_gpu.ok()) {
    return a_gpu->max_top_k == b_gpu->max_top_k &&
           a_gpu->external_tensor_mode == b_gpu->external_tensor_mode;
  }
  const auto a_custom = a.GetBackendConfig<CustomBackendConfig>();
  const auto b_custom = b.GetBackendConfig<CustomBackendConfig>();
  if (a_custom.ok() != b_custom.ok()) return false;
  if (a_custom.ok()) {
    return a_custom->options == b_custom->options;
  }
  const auto a_artisan = a.GetBackendConfig<GpuArtisanConfig>();
  const auto b_artisan = b.GetBackendConfig<GpuArtisanConfig>();
  if (a_artisan.ok() != b_artisan.ok()) return false;
  if (a_artisan.ok()) {
    return a_artisan->num_output_candidates ==
               b_artisan->num_output_candidates &&
           a_artisan->max_top_k == b_artisan->max_top_k &&
           a_artisan->sequence_batch_size == b_artisan->sequence_batch_size;
  }
  return true;
}

absl::Status ValidateRuntimeConfigForSlot(const RuntimeConfig& config) {
  if (config.output_heads.has_value() && *config.output_heads != 1) {
    return absl::UnimplementedError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: more than one output candidate is not "
        "supported with continuous batching.");
  }
  return absl::OkStatus();
}

std::unique_ptr<LlmContext> MakeEmptyContext() {
  auto processed_context = std::make_unique<LlmProcessedContext>(
      std::nullopt, nullptr, ProcessedTokens());
  auto runtime_config = std::make_unique<RuntimeConfig>();
  runtime_config->output_heads = 1;
  auto runtime_state = std::make_unique<RuntimeState>();
  return std::make_unique<LlmContext>(std::move(processed_context),
                                      std::move(runtime_config),
                                      std::move(runtime_state));
}

}  // namespace

absl::Duration GetExecutorSlotsWaitTimeout() {
  const char* raw = std::getenv(kWaitUsEnvVar);
  if (raw == nullptr || *raw == '\0') {
    return absl::Microseconds(kDefaultExecutorSlotsWaitUs);
  }
  int64_t wait_us = 0;
  if (!absl::SimpleAtoi(raw, &wait_us) || wait_us < 0) {
    ABSL_LOG(WARNING) << kWaitUsEnvVar << "='" << raw
                      << "' is invalid; using default "
                      << kDefaultExecutorSlotsWaitUs << " us.";
    return absl::Microseconds(kDefaultExecutorSlotsWaitUs);
  }
  return absl::Microseconds(wait_us);
}

// =============================================================================
// SlotScheduler
// =============================================================================

SlotScheduler::SlotScheduler(
    int max_slots, SlotStepRunner& runner, absl::Duration wait_timeout,
    std::function<void(absl::Span<const int>)> on_launch)
    : runner_(runner),
      wait_timeout_(wait_timeout),
      on_launch_(std::move(on_launch)),
      slots_(static_cast<size_t>(max_slots)) {}

absl::StatusOr<int> SlotScheduler::AcquireSlot() {
  absl::MutexLock lock(&mu_);
  for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
    if (slots_[i].state == SlotState::kFree) {
      slots_[i] = SlotEntry{.state = SlotState::kIdle};
      return i;
    }
  }
  return absl::ResourceExhaustedError(absl::StrCat(
      "LITERT_NVIDIA_EXECUTOR_SLOTS: all ", slots_.size(),
      " slots are in use."));
}

void SlotScheduler::ReleaseSlot(int slot) {
  absl::MutexLock lock(&mu_);
  slots_[slot] = SlotEntry{.state = SlotState::kFree};
  cv_.SignalAll();
}

void SlotScheduler::EnterPrefill(int slot) {
  absl::MutexLock lock(&mu_);
  slots_[slot].state = SlotState::kPrefilling;
  slots_[slot].thinking_expected = false;
  slots_[slot].thinking_deadline = absl::InfinitePast();
  cv_.SignalAll();
}

void SlotScheduler::MarkIdle(int slot) {
  absl::MutexLock lock(&mu_);
  slots_[slot].state = SlotState::kIdle;
  slots_[slot].thinking_expected = false;
  slots_[slot].thinking_deadline = absl::InfinitePast();
  cv_.SignalAll();
}

absl::Status SlotScheduler::Step(int slot, bool budget_exhausted_after_step) {
  bool staged = false;
  while (true) {
    std::vector<int> batch;
    {
      absl::MutexLock lock(&mu_);
      if (!staged) {
        SlotEntry& self = slots_[slot];
        self.state = SlotState::kStaged;
        self.thinking_expected = false;
        self.thinking_deadline = absl::InfinitePast();
        self.budget_exhausted_after_step = budget_exhausted_after_step;
        self.in_launch = false;
        self.step_done = false;
        self.step_status = absl::OkStatus();
        staged = true;
        cv_.SignalAll();
      }

      while (true) {
        if (slots_[slot].step_done) {
          slots_[slot].step_done = false;
          return slots_[slot].step_status;
        }
        if (slots_[slot].in_launch || launch_in_progress_) {
          cv_.Wait(&mu_);
          continue;
        }

        // Check whether all expected slots have staged, expiring any thinking
        // slot whose wait window has elapsed (single wait per departure).
        const absl::Time now = absl::Now();
        absl::Time earliest_deadline = absl::InfiniteFuture();
        for (SlotEntry& entry : slots_) {
          if (entry.state == SlotState::kThinking && entry.thinking_expected) {
            if (now >= entry.thinking_deadline) {
              entry.thinking_expected = false;
              ++expired_departures_;
            } else if (entry.thinking_deadline < earliest_deadline) {
              earliest_deadline = entry.thinking_deadline;
            }
          }
        }

        if (earliest_deadline < absl::InfiniteFuture()) {
          ++deadline_waits_;
          cv_.WaitWithDeadline(&mu_, earliest_deadline);
          continue;
        }

        // All expected slots are staged: take every staged slot in ascending
        // slot order for a single runner launch.
        batch.reserve(slots_.size());
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
          if (slots_[i].state == SlotState::kStaged) {
            slots_[i].in_launch = true;
            batch.push_back(i);
          }
        }
        ABSL_CHECK(!batch.empty());
        launch_in_progress_ = true;
        ++total_launches_;
        break;
      }
    }

    if (on_launch_ != nullptr) {
      on_launch_(batch);
    }
    const absl::Status status = runner_.Step(batch);
    const absl::Time finish_time = absl::Now();

    {
      absl::MutexLock lock(&mu_);
      launch_in_progress_ = false;
      for (int s : batch) {
        SlotEntry& entry = slots_[s];
        entry.in_launch = false;
        entry.step_status = status;
        entry.step_done = true;
        if (status.ok()) {
          entry.state = SlotState::kThinking;
          if (entry.budget_exhausted_after_step) {
            entry.thinking_expected = false;
            entry.thinking_deadline = absl::InfinitePast();
          } else {
            entry.thinking_expected = true;
            entry.thinking_deadline = finish_time + wait_timeout_;
          }
        } else {
          entry.state = SlotState::kIdle;
          entry.thinking_expected = false;
          entry.thinking_deadline = absl::InfinitePast();
        }
      }
      cv_.SignalAll();
    }
  }
}

int64_t SlotScheduler::deadline_waits() const {
  absl::MutexLock lock(&mu_);
  return deadline_waits_;
}

int64_t SlotScheduler::expired_departures() const {
  absl::MutexLock lock(&mu_);
  return expired_departures_;
}

int64_t SlotScheduler::total_launches() const {
  absl::MutexLock lock(&mu_);
  return total_launches_;
}

int SlotScheduler::active_handle_count() const {
  absl::MutexLock lock(&mu_);
  int count = 0;
  for (const SlotEntry& entry : slots_) {
    if (entry.state != SlotState::kFree) {
      ++count;
    }
  }
  return count;
}

int SlotScheduler::staged_count() const {
  absl::MutexLock lock(&mu_);
  int count = 0;
  for (const SlotEntry& entry : slots_) {
    if (entry.state == SlotState::kStaged) {
      ++count;
    }
  }
  return count;
}

// =============================================================================
// Settings validation & comparison
// =============================================================================

bool ExecutorSettingsMatchForSlotPool(const LlmExecutorSettings& a,
                                      const LlmExecutorSettings& b) {
  const auto a_path = a.GetModelAssets().GetPath();
  const auto b_path = b.GetModelAssets().GetPath();
  if (a_path.ok() != b_path.ok() || (a_path.ok() && *a_path != *b_path)) {
    return false;
  }
  if (a.GetModelAssets().fake_weights_mode() !=
      b.GetModelAssets().fake_weights_mode()) {
    return false;
  }
  if (a.GetBackend() != b.GetBackend() ||
      a.GetActivationDataType() != b.GetActivationDataType() ||
      a.IsMixedPrecisionEnabled() != b.IsMixedPrecisionEnabled() ||
      a.UsesGpuFp16WithFp32Accum() != b.UsesGpuFp16WithFp32Accum() ||
      a.GetCacheDir() != b.GetCacheDir() ||
      a.GetLitertDispatchLibDir() != b.GetLitertDispatchLibDir() ||
      a.GetLitertCompilerLibDir() != b.GetLitertCompilerLibDir() ||
      a.IsWeightCacheDisabled() != b.IsWeightCacheDisabled() ||
      a.IsProgramCacheDisabled() != b.IsProgramCacheDisabled() ||
      a.UseIrModel() != b.UseIrModel() ||
      a.GetMaxNumTokens() != b.GetMaxNumTokens() ||
      a.GetMaxNumImages() != b.GetMaxNumImages() ||
      a.GetLoraRank() != b.GetLoraRank() ||
      a.GetPadTokenId() != b.GetPadTokenId() ||
      a.GetSamplerBackend() != b.GetSamplerBackend() ||
      a.GetAdvancedSettings() != b.GetAdvancedSettings() ||
      a.GetSelectedSignatures() != b.GetSelectedSignatures()) {
    return false;
  }
  const SpeculativeDecodingConfig& a_spec = a.GetSpeculativeDecodingConfig();
  const SpeculativeDecodingConfig& b_spec = b.GetSpeculativeDecodingConfig();
  if (a_spec.mode != b_spec.mode || a_spec.lenience != b_spec.lenience) {
    return false;
  }
  const NpuOptions& a_npu = a.GetNpuOptions();
  const NpuOptions& b_npu = b.GetNpuOptions();
  if (a_npu.performance_mode != b_npu.performance_mode ||
      a_npu.performance_control != b_npu.performance_control ||
      a_npu.mediatek_options.sdk_version !=
          b_npu.mediatek_options.sdk_version ||
      a_npu.qualcomm_options.htp_context_init_acceleration !=
          b_npu.qualcomm_options.htp_context_init_acceleration) {
    return false;
  }
  if (a.HasCacheFileProvider() != b.HasCacheFileProvider() ||
      a.GetScopedCacheFile() != b.GetScopedCacheFile()) {
    return false;
  }
  return BackendConfigsMatch(a, b);
}

absl::Status ValidateSlotPoolExecutorSettings(
    const LlmExecutorSettings& settings) {
  if (settings.GetEffectiveSpeculativeDecodingMode() !=
      SpeculativeDecodingMode::kOff) {
    return absl::FailedPreconditionError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: speculative decoding (MTP) is not "
        "supported with continuous batching.");
  }
  if (settings.GetLoraRank() > 0) {
    return absl::UnimplementedError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: LoRA is not supported with continuous "
        "batching.");
  }
  if (settings.GetAdvancedSettings().has_value() &&
      settings.GetAdvancedSettings()->num_output_candidates > 1) {
    return absl::UnimplementedError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: more than one output candidate is not "
        "supported with continuous batching.");
  }
  return absl::OkStatus();
}

// =============================================================================
// SlotPool
// =============================================================================

int64_t SlotPool::TotalPoolsCreatedForTesting() {
  return g_total_pools_created.load(std::memory_order_relaxed);
}

absl::StatusOr<std::pair<std::shared_ptr<SlotPool>, int>>
SlotPool::AcquireOrCreate(const LlmExecutorSettings& settings, int max_slots,
                          Options options) {
  if (max_slots < 1 || max_slots > kMaxContinuousBatchingSlots) {
    return absl::InvalidArgumentError(absl::StrCat(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: slot count must be in 1..",
        kMaxContinuousBatchingSlots, ", got ", max_slots, "."));
  }
  ABSL_RETURN_IF_ERROR(ValidateSlotPoolExecutorSettings(settings));

  const absl::StatusOr<absl::string_view> path_or =
      settings.GetModelAssets().GetPath();
  if (!path_or.ok() || path_or->empty()) {
    return absl::InvalidArgumentError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: continuous batching requires the model "
        "to be provided by file path.");
  }
  const std::string model_path(*path_or);

  std::shared_ptr<PoolRegistryEntry> entry =
      SlotPoolRegistry::Instance().GetOrCreateEntry(model_path);
  std::shared_ptr<SlotPool> pool;
  bool published_or_attached = false;
  // Runs after `init_lock` is released on any early error return, cleaning up
  // an unused entry without ever nesting `mu_` and `init_mu`.
  absl::Cleanup prune_on_failure = [&]() {
    if (!published_or_attached) {
      SlotPoolRegistry::Instance().PruneIfUnused(model_path, entry);
    }
  };
  {
    absl::MutexLock init_lock(&entry->init_mu);
    while (true) {
      pool = entry->pool.lock();
      if (pool != nullptr) {
        break;
      }
      if (entry->active) {
        // Wait for the previous pool's full destructor (including all member
        // destructors) to complete before constructing a replacement pool.
        entry->init_cv.Wait(&entry->init_mu);
        continue;
      }
      break;
    }
    if (pool == nullptr) {
      absl::StatusOr<std::unique_ptr<ModelResources>> owned_resources =
          options.open_resources_for_testing != nullptr
              ? options.open_resources_for_testing(model_path)
              : OpenPoolModelResources(model_path);
      if (!owned_resources.ok()) {
        return absl::FailedPreconditionError(absl::StrCat(
            "LITERT_NVIDIA_EXECUTOR_SLOTS: failed to open model resources for ",
            model_path, ": ", owned_resources.status().message()));
      }
      ModelResources& resources_ref = **owned_resources;
      ABSL_ASSIGN_OR_RETURN(
          std::unique_ptr<SlotPool> created_pool,
          CreateInternal(settings, std::move(*owned_resources), resources_ref,
                         max_slots, std::move(options)));
      entry->active = true;
      pool = std::shared_ptr<SlotPool>(
          created_pool.release(), [key = model_path, entry](SlotPool* p) {
            // Destroy `p` and all its members (`scheduler_`, `runner_`,
            // `slots_`, `decode_*_lookup_`, `stock_owner_`, `owned_env_`,
            // `owned_resources_`) completely before marking the entry inactive
            // and waking any waiting creator.
            delete p;
            {
              absl::MutexLock lock(&entry->init_mu);
              entry->active = false;
              entry->init_cv.SignalAll();
            }
            SlotPoolRegistry::Instance().PruneIfUnused(key, entry);
          });
      entry->pool = pool;
    } else {
      if (pool->max_slots() != max_slots) {
        return absl::FailedPreconditionError(absl::StrCat(
            "LITERT_NVIDIA_EXECUTOR_SLOTS: existing pool for ", model_path,
            " has ", pool->max_slots(), " slots, cannot attach handle with ",
            max_slots, " slots."));
      }
      if (!ExecutorSettingsMatchForSlotPool(pool->caller_settings(),
                                            settings)) {
        return absl::FailedPreconditionError(
            "LITERT_NVIDIA_EXECUTOR_SLOTS: all handles sharing a model pool "
            "must use identical executor settings.");
      }
    }
    published_or_attached = true;
  }

  ABSL_ASSIGN_OR_RETURN(int slot_id, pool->AcquireSlot());
  return std::make_pair(std::move(pool), slot_id);
}

absl::StatusOr<std::shared_ptr<SlotPool>> SlotPool::CreateStandalone(
    const LlmExecutorSettings& settings, ModelResources& resources,
    int max_slots, Options options) {
  if (max_slots < 1 || max_slots > kMaxContinuousBatchingSlots) {
    return absl::InvalidArgumentError(absl::StrCat(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: slot count must be in 1..",
        kMaxContinuousBatchingSlots, ", got ", max_slots, "."));
  }
  ABSL_RETURN_IF_ERROR(ValidateSlotPoolExecutorSettings(settings));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<SlotPool> pool,
      CreateInternal(settings, /*owned_resources=*/nullptr, resources,
                     max_slots, std::move(options)));
  return std::shared_ptr<SlotPool>(std::move(pool));
}

absl::StatusOr<std::unique_ptr<SlotPool>> SlotPool::CreateInternal(
    const LlmExecutorSettings& caller_settings,
    std::unique_ptr<ModelResources> owned_resources, ModelResources& resources,
    int max_slots, Options options) {
  LlmExecutorSettings base_settings = BaseStockExecutorSettings(caller_settings);

  // Create the pool's own LiteRT environment (registered backends do not
  // receive one from the engine).
  ABSL_ASSIGN_OR_RETURN(
      EngineSettings engine_settings,
      EngineSettings::CreateDefault(base_settings.GetModelAssets(),
                                    base_settings.GetBackend()));
  engine_settings.GetMutableMainExecutorSettings() = base_settings;
  ABSL_ASSIGN_OR_RETURN(OwnedEnvironment environment,
                        CreateEnvironment(engine_settings, &resources));
  auto owned_env = std::make_unique<OwnedEnvironment>(std::move(environment));

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<LlmExecutor> stock_owner,
      CreateLlmLiteRtCompiledModelExecutor(base_settings, owned_env->env,
                                           resources));
  auto* stock =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(stock_owner.get());
  if (stock == nullptr) {
    return absl::FailedPreconditionError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: continuous batching requires the "
        "LiteRT compiled model executor (generic NPU/CPU path).");
  }

  // Validate model-level out-of-scope features before allocating slot state.
  if (Internals::context(*stock).runtime_config().output_heads.value_or(1) !=
      1) {
    return absl::UnimplementedError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: more than one output candidate is not "
        "supported with continuous batching.");
  }
  const ModelSignatures& signatures = Internals::signatures(*stock);
  const ModelSignatures& prefill_signatures =
      Internals::prefill_signatures(*stock);
  if (signatures.input_mrope_positions.has_value() ||
      prefill_signatures.input_mrope_positions.has_value()) {
    return absl::UnimplementedError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: mRoPE position inputs are not supported "
        "with continuous batching.");
  }
  const proto::ExecutorMetadata* metadata = Internals::executor_metadata(*stock);
  if (metadata != nullptr) {
    for (const proto::StateBuffer& sb :
         metadata->llm_executor_metadata().state_buffers()) {
      if (sb.type() == proto::StateBuffer::TYPE_LINEAR_ATTENTION) {
        return absl::UnimplementedError(
            "LITERT_NVIDIA_EXECUTOR_SLOTS: models with in-place recurrent "
            "state (TYPE_LINEAR_ATTENTION) are not supported with continuous "
            "batching.");
      }
    }
  }
  CompiledModel& compiled_model = Internals::compiled_model(*stock);
  LITERT_ASSIGN_OR_RETURN(auto decode_sig,
                          compiled_model.FindSignature(kDecodeSignature));
  for (absl::string_view input_name : decode_sig.InputNames()) {
    if (IsLinearAttentionStateName(input_name)) {
      return absl::UnimplementedError(
          "LITERT_NVIDIA_EXECUTOR_SLOTS: models with in-place recurrent state "
          "(TYPE_LINEAR_ATTENTION) are not supported with continuous "
          "batching.");
    }
  }

  ABSL_ASSIGN_OR_RETURN(std::string prefill_signature_key,
                        Internals::GetPrefillSignatureKey(*stock));
  ABSL_ASSIGN_OR_RETURN(int vocab_size, stock->GetVocabSize());

  // Create separate decode embedding lookup managers so decode steps never
  // contend with prefill's lookups or `stock_mu_`.
  std::unique_ptr<EmbeddingLookupManager> decode_embedding_lookup;
  std::unique_ptr<EmbeddingLookupManager> decode_per_layer_embedding_lookup;
  if (signatures.input_embeddings.has_value() ||
      signatures.input_per_layer_embeddings.has_value()) {
    ABSL_RETURN_IF_ERROR(InitializeEmbeddingLookups(
        owned_env->env, resources, decode_embedding_lookup,
        decode_per_layer_embedding_lookup));
  }

  bool use_generic_npu_compiler_plugin = false;
  if (base_settings.GetBackend() == Backend::NPU) {
    auto npu_config =
        Internals::executor_settings(*stock).GetBackendConfig<NpuConfig>();
    use_generic_npu_compiler_plugin =
        npu_config.ok() && npu_config->use_generic_litert_compiler_plugin;
  }

  const bool use_default_host_runner =
      options.runner == nullptr && base_settings.GetBackend() != Backend::NPU;

  std::unique_ptr<SlotPool> pool(new SlotPool(
      caller_settings, max_slots, std::move(owned_resources),
      std::move(owned_env), std::move(stock_owner), stock,
      std::move(prefill_signature_key), vocab_size,
      use_generic_npu_compiler_plugin, std::move(decode_embedding_lookup),
      std::move(decode_per_layer_embedding_lookup),
      /*use_host_model_mu=*/use_default_host_runner,
      std::move(options.on_prefill_start_for_testing)));

  if (options.runner != nullptr) {
    pool->runner_ = std::move(options.runner);
  } else if (base_settings.GetBackend() == Backend::NPU) {
    ABSL_ASSIGN_OR_RETURN(
        pool->runner_,
        CreateNvidiaSlotStepRunner(DispatchLibraryDir(base_settings)));
  } else {
    pool->runner_ =
        std::make_unique<HostSlotStepRunner>(&pool->host_model_mu_);
  }

  const absl::Duration wait_timeout =
      options.wait_timeout.value_or(GetExecutorSlotsWaitTimeout());
  pool->scheduler_ = std::make_unique<SlotScheduler>(
      max_slots, *pool->runner_, wait_timeout,
      std::move(options.on_launch_for_testing));

  // Take the stock executor's initial state for slot 0 and leave the stock
  // executor with an empty context of its own (never null: `RunSignature` reads
  // `GetCurrentStep()`) and no state between activations.
  {
    absl::MutexLock stock_lock(&pool->stock_mu_);
    std::unique_ptr<StateInterface> slot0_state =
        std::move(Internals::state_ptr(*pool->stock_));
    Internals::context_ptr(*pool->stock_) = MakeEmptyContext();
    ABSL_RETURN_IF_ERROR(
        pool->InitializeSlotLocked(/*slot_id=*/0, std::move(slot0_state)));
    // Prepare batched engines now (after slot 0 is bound so NVIDIA dispatch
    // knows the decode context and artifact path).
    absl::Status prepare_status = pool->runner_->Prepare(max_slots);
    if (!prepare_status.ok()) {
      if (absl::IsNotFound(prepare_status)) {
        return absl::FailedPreconditionError(absl::StrCat(
            "LITERT_NVIDIA_EXECUTOR_SLOTS: missing batched decode engine "
            "artifact (.slots<n>) for ",
            max_slots, " slots (ensure LITERT_NVIDIA_DISPATCH_SLOTS >= ",
            max_slots, "): ", prepare_status.message()));
      }
      return prepare_status;
    }
  }

  g_total_pools_created.fetch_add(1, std::memory_order_relaxed);
  ABSL_LOG(INFO) << "NVIDIA continuous batching pool created: max_slots="
                 << max_slots << " wait_us="
                 << absl::ToInt64Microseconds(wait_timeout)
                 << " backend=" << GetBackendString(pool->backend_);
  return pool;
}

SlotPool::SlotPool(
    LlmExecutorSettings caller_settings, int max_slots,
    std::unique_ptr<ModelResources> owned_resources,
    std::unique_ptr<OwnedEnvironment> owned_env,
    std::unique_ptr<LlmExecutor> stock_owner,
    LlmLiteRtCompiledModelExecutorBase* stock,
    std::string prefill_signature_key, int vocab_size,
    bool use_generic_npu_compiler_plugin,
    std::unique_ptr<EmbeddingLookupManager> decode_embedding_lookup,
    std::unique_ptr<EmbeddingLookupManager> decode_per_layer_embedding_lookup,
    bool use_host_model_mu,
    std::function<void(int slot)> on_prefill_start_for_testing)
    : caller_settings_(std::move(caller_settings)),
      max_slots_(max_slots),
      prefill_signature_key_(std::move(prefill_signature_key)),
      vocab_size_(vocab_size),
      use_generic_npu_compiler_plugin_(use_generic_npu_compiler_plugin),
      backend_name_(stock->ExecutorBackendName()),
      backend_(Internals::executor_settings(*stock).GetBackend()),
      sampler_backend_(
          GetSamplerBackend(Internals::executor_settings(*stock))
              .value_or(Backend::CPU)),
      use_fp16_precision_(Internals::use_fp16_precision(*stock)),
      gpu_optimized_single_buffer_cache_(
          Internals::gpu_optimized_single_buffer_cache(*stock)),
      logits_data_type_(Internals::logits_data_type(*stock)),
      signatures_(Internals::signatures(*stock)),
      executor_metadata_(Internals::executor_metadata(*stock)),
      owned_resources_(std::move(owned_resources)),
      owned_env_(std::move(owned_env)),
      stock_owner_(std::move(stock_owner)),
      stock_(stock),
      decode_embedding_lookup_(std::move(decode_embedding_lookup)),
      decode_per_layer_embedding_lookup_(
          std::move(decode_per_layer_embedding_lookup)),
      use_host_model_mu_(use_host_model_mu),
      on_prefill_start_for_testing_(std::move(on_prefill_start_for_testing)),
      slots_(static_cast<size_t>(max_slots)) {
  if (const auto& adv =
          Internals::executor_settings(*stock_).GetAdvancedSettings();
      adv.has_value()) {
    error_on_invalid_sampled_token_id_.store(
        adv->error_on_invalid_sampled_token_id, std::memory_order_relaxed);
    num_logits_to_print_after_decode_.store(
        adv->num_logits_to_print_after_decode, std::memory_order_relaxed);
  }
}

SlotPool::~SlotPool() {
  // Destroy scheduler and runner before slot buffers, compiled model, and
  // LiteRT environment.
  scheduler_.reset();
  runner_.reset();
  slots_.clear();
}

template <typename Fn>
auto SlotPool::WithStockActivationLocked(int slot_id, Fn&& fn) {
  OptionalHostModelLock host_lock(host_model_mu_, use_host_model_mu_);
  Slot& s = slots_[slot_id];
  std::swap(Internals::context_ptr(*stock_), s.context);
  std::swap(Internals::state_ptr(*stock_), s.state);
  absl::Cleanup restore = [this, &s]() {
    std::swap(Internals::context_ptr(*stock_), s.context);
    std::swap(Internals::state_ptr(*stock_), s.state);
  };
  return std::forward<Fn>(fn)();
}

absl::Status SlotPool::InitializeSlotLocked(
    int slot_id, std::unique_ptr<StateInterface> initial_state) {
  Slot& s = slots_[slot_id];
  if (s.initialized) {
    return absl::OkStatus();
  }
  OptionalHostModelLock host_lock(host_model_mu_, use_host_model_mu_);
  CompiledModel& compiled_model = Internals::compiled_model(*stock_);
  if (initial_state != nullptr) {
    s.state = std::move(initial_state);
  } else {
    LitertState::AllocationPolicy allocation_policy =
        LitertState::AllocationPolicy::kInplace;
    if (backend_ == Backend::GPU) {
      allocation_policy = signatures_.input_int32_param.has_value()
                              ? LitertState::AllocationPolicy::kGpuOptimizedInplace
                              : LitertState::AllocationPolicy::kPingPong;
    }
    const bool clear_kv_cache_before_prefill =
        !Internals::executor_settings(*stock_).GetAdvancedSettings() ||
        Internals::executor_settings(*stock_)
            .GetAdvancedSettings()
            ->clear_kv_cache_before_prefill;
    LITERT_ASSIGN_OR_RETURN(
        s.state,
        LitertState::Create(owned_env_->env, compiled_model,
                            prefill_signature_key_, executor_metadata_,
                            allocation_policy, /*batch_size=*/1,
                            clear_kv_cache_before_prefill));
  }

  s.context = MakeEmptyContext();

  // Create per-slot non-KV decode input and output buffers, mirroring
  // `LlmLiteRtCompiledModelExecutorStatic::Create`.
  LITERT_ASSIGN_OR_RETURN(auto decode_sig,
                          compiled_model.FindSignature(kDecodeSignature));
  LITERT_ASSIGN_OR_RETURN(size_t decode_sig_index,
                          compiled_model.GetSignatureIndex(kDecodeSignature));

  for (absl::string_view input_name : decode_sig.InputNames()) {
    if (IsLoRABufferInputName(input_name) || s.state->Contains(input_name)) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer input_buffer,
        compiled_model.CreateInputBuffer(kDecodeSignature, input_name));
    owned_decode_buffer_names_.emplace_back(input_name);
    s.decode_input_buffers.insert_or_assign(owned_decode_buffer_names_.back(),
                                            std::move(input_buffer));
  }

  for (size_t i = 0; i < decode_sig.OutputNames().size(); ++i) {
    absl::string_view output_name = decode_sig.OutputNames()[i];
    if (s.state->Contains(output_name)) {
      continue;
    }
    if (output_name == signatures_.output_logits && use_fp16_precision_ &&
        sampler_backend_ == Backend::GPU) {
      LITERT_ASSIGN_OR_RETURN(
          TensorBuffer output_buffer,
          CreateFP16OutputBuffer(owned_env_->env, compiled_model,
                                 decode_sig_index, output_name, i));
      owned_decode_buffer_names_.emplace_back(output_name);
      s.decode_output_buffers.insert_or_assign(
          owned_decode_buffer_names_.back(), std::move(output_buffer));
    } else {
      auto output_buffer_or =
          compiled_model.CreateOutputBuffer(kDecodeSignature, output_name);
      if (output_buffer_or.HasValue()) {
        owned_decode_buffer_names_.emplace_back(output_name);
        s.decode_output_buffers.insert_or_assign(
            owned_decode_buffer_names_.back(), std::move(*output_buffer_or));
        continue;
      }
      if (!use_generic_npu_compiler_plugin_) {
        LITERT_RETURN_IF_ERROR(::litert::Unexpected(output_buffer_or.Error()));
      }
      LITERT_ASSIGN_OR_RETURN(auto output_tensor_type,
                              decode_sig.OutputTensorType(i));
      ABSL_ASSIGN_OR_RETURN(
          TensorBuffer output_buffer,
          CreateHostOutputBuffer(owned_env_->env, compiled_model,
                                 decode_sig_index, i,
                                 std::move(output_tensor_type)));
      owned_decode_buffer_names_.emplace_back(output_name);
      s.decode_output_buffers.insert_or_assign(
          owned_decode_buffer_names_.back(), std::move(output_buffer));
    }
  }

  s.initialized = true;
  return BindSlotLocked(slot_id);
}

absl::Status SlotPool::ResetSlotForReuseLocked(int slot_id) {
  Slot& s = slots_[slot_id];
  s.context = MakeEmptyContext();
  s.sampler.reset();
  s.gpu_sampler_max_top_k = 0;
  s.sampling_uniforms.clear();
  s.executor_stats = ExecutorStats{.module_name = std::string(kLlmModuleName)};
  s.executor_stats_at_reset =
      ExecutorStats{.module_name = std::string(kLlmModuleName)};
  if (auto* litert_state = dynamic_cast<LitertState*>(s.state.get());
      litert_state != nullptr) {
    ABSL_RETURN_IF_ERROR(litert_state->Reset());
  } else if (s.state != nullptr) {
    ABSL_RETURN_IF_ERROR(s.state->Clear());
  }
  return RebindIfStateHandlesChangedLocked(slot_id);
}

absl::StatusOr<std::vector<std::pair<std::string, LiteRtTensorBuffer>>>
SlotPool::SnapshotStateHandlesLocked(int slot_id) {
  if (use_host_model_mu_) {
    host_model_mu_.AssertHeld();
  }
  Slot& s = slots_[slot_id];
  auto* litert_state = dynamic_cast<LitertState*>(s.state.get());
  RET_CHECK(litert_state != nullptr);
  LITERT_ASSIGN_OR_RETURN(
      auto state_buffers,
      litert_state->GetStateBuffers(Internals::compiled_model(*stock_),
                                    kDecodeSignature));
  std::vector<std::pair<std::string, LiteRtTensorBuffer>> handles;
  handles.reserve(state_buffers.input_buffers.size() +
                  state_buffers.output_buffers.size());
  for (const auto& [name, buf] : state_buffers.input_buffers) {
    handles.emplace_back(absl::StrCat("in:", name), buf.Get());
  }
  for (const auto& [name, buf] : state_buffers.output_buffers) {
    handles.emplace_back(absl::StrCat("out:", name), buf.Get());
  }
  std::sort(handles.begin(), handles.end());
  return handles;
}

absl::Status SlotPool::BindSlotLocked(int slot_id) {
  if (use_host_model_mu_) {
    host_model_mu_.AssertHeld();
  }
  ABSL_ASSIGN_OR_RETURN(auto handles, SnapshotStateHandlesLocked(slot_id));

  // Build the synchronous single-slot decode runner callback.
  auto run_decode = [this, slot_id]() -> absl::Status {
    Slot& s = slots_[slot_id];
    CompiledModel& compiled_model = Internals::compiled_model(*stock_);
    auto* litert_state = dynamic_cast<LitertState*>(s.state.get());
    RET_CHECK(litert_state != nullptr);

    absl::flat_hash_map<absl::string_view, TensorBuffer> input_buffers;
    input_buffers.reserve(s.decode_input_buffers.size() + 32);
    for (const auto& [name, buffer] : s.decode_input_buffers) {
      LITERT_ASSIGN_OR_RETURN(auto dup, buffer.Duplicate());
      input_buffers.insert_or_assign(name, std::move(dup));
    }
    absl::flat_hash_map<absl::string_view, TensorBuffer> output_buffers;
    output_buffers.reserve(s.decode_output_buffers.size() + 32);
    for (const auto& [name, buffer] : s.decode_output_buffers) {
      LITERT_ASSIGN_OR_RETURN(auto dup, buffer.Duplicate());
      dup.ClearEvent();
      output_buffers.insert_or_assign(name, std::move(dup));
    }
    LITERT_ASSIGN_OR_RETURN(
        auto state_buffers,
        litert_state->GetStateBuffers(compiled_model, kDecodeSignature));
    for (auto& [name, buffer] : state_buffers.input_buffers) {
      input_buffers.insert_or_assign(name, std::move(buffer));
    }
    for (auto& [name, buffer] : state_buffers.output_buffers) {
      buffer.ClearEvent();
      output_buffers.insert_or_assign(name, std::move(buffer));
    }

    ABSL_RETURN_IF_ERROR(Internals::RunSignature(
        *stock_, kDecodeSignature, input_buffers, output_buffers,
        /*async=*/false));
    litert_state->CommitRun();
    return absl::OkStatus();
  };

  ABSL_RETURN_IF_ERROR(runner_->BindSlot(slot_id, std::move(run_decode)));
  slots_[slot_id].bound_state_handles = std::move(handles);
  slots_[slot_id].bound = true;
  return absl::OkStatus();
}

absl::Status SlotPool::RebindIfStateHandlesChangedLocked(int slot_id) {
  OptionalHostModelLock host_lock(host_model_mu_, use_host_model_mu_);
  ABSL_ASSIGN_OR_RETURN(auto current_handles,
                        SnapshotStateHandlesLocked(slot_id));
  if (!slots_[slot_id].bound ||
      current_handles != slots_[slot_id].bound_state_handles) {
    return BindSlotLocked(slot_id);
  }
  return absl::OkStatus();
}

absl::StatusOr<int> SlotPool::AcquireSlot() {
  ABSL_ASSIGN_OR_RETURN(int slot_id, scheduler_->AcquireSlot());
  absl::Status status;
  {
    absl::MutexLock stock_lock(&stock_mu_);
    if (!slots_[slot_id].initialized) {
      status = InitializeSlotLocked(slot_id, /*initial_state=*/nullptr);
    } else {
      status = ResetSlotForReuseLocked(slot_id);
    }
  }
  if (!status.ok()) {
    scheduler_->ReleaseSlot(slot_id);
    return status;
  }
  return slot_id;
}

void SlotPool::ReleaseSlot(int slot_id) { scheduler_->ReleaseSlot(slot_id); }

absl::Status SlotPool::Prefill(int slot_id, const ExecutorInputs& inputs,
                               const ExecutorPrefillParams& params) {
  if (inputs.GetVisionDataPtr().ok() || inputs.GetAudioDataPtr().ok()) {
    return absl::UnimplementedError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: vision and audio inputs are not "
        "supported with continuous batching.");
  }
  ABSL_RETURN_IF_ERROR(
      ValidateRuntimeConfigForSlot(slots_[slot_id].context->runtime_config()));

  ExecutorPrefillParams sync_params = params;
  sync_params.SetWaitForCompletion(true);

  scheduler_->EnterPrefill(slot_id);
  absl::Cleanup exit_prefill = [this, slot_id]() {
    scheduler_->MarkIdle(slot_id);
  };

  absl::MutexLock stock_lock(&stock_mu_);
  if (on_prefill_start_for_testing_ != nullptr) {
    on_prefill_start_for_testing_(slot_id);
  }
  return WithStockActivationLocked(
      slot_id, [&] { return stock_->Prefill(inputs, sync_params); });
}

absl::Status SlotPool::LookupDecodeTokenEmbeddings(
    const ProcessedTokens& processed_tokens, TokenData& token) {
  if (!signatures_.input_embeddings.has_value() || !token.embedding().empty()) {
    return absl::OkStatus();
  }
  absl::MutexLock lock(&decode_lookup_mu_);
  if (decode_embedding_lookup_ == nullptr) {
    return absl::FailedPreconditionError(
        "Decode requires decode_embedding_lookup_ when input_embeddings are "
        "used, but decode_embedding_lookup_ is null.");
  }
  ABSL_RETURN_IF_ERROR(decode_embedding_lookup_->LookupDecode(
      token.id(), token.mutable_embedding()));
  if (signatures_.input_per_layer_embeddings.has_value()) {
    if (decode_per_layer_embedding_lookup_ == nullptr) {
      return absl::FailedPreconditionError(
          "Decode requires decode_per_layer_embedding_lookup_ when required by "
          "signature, but decode_per_layer_embedding_lookup_ is null.");
    }
    const int history_size =
        static_cast<int>(
            GetTokenWindowSize(decode_per_layer_embedding_lookup_.get())) -
        1;
    if (history_size > 0) {
      std::vector<int> window = GetPrecedingTokens(
          processed_tokens, history_size, /*num_trailing_tokens_to_skip=*/1);
      window.push_back(token.id());
      ABSL_RETURN_IF_ERROR(decode_per_layer_embedding_lookup_->LookupDecode(
          window, token.mutable_per_layer_embedding()));
    } else {
      ABSL_RETURN_IF_ERROR(decode_per_layer_embedding_lookup_->LookupDecode(
          token.id(), token.mutable_per_layer_embedding()));
    }
  }
  return absl::OkStatus();
}

absl::Status SlotPool::EnsureSlotSampler(Slot& s, const TensorBuffer& logits) {
  if (s.sampler != nullptr) {
    return absl::OkStatus();
  }
  LITERT_ASSIGN_OR_RETURN(auto logits_tensor_type, logits.TensorType());
  std::optional<ActivationDataType> data_type =
      SamplerDataType(logits_tensor_type.ElementType());
  if (!data_type.has_value()) {
    data_type = logits_data_type_;
  }
  if (!data_type.has_value()) {
    return absl::InvalidArgumentError(
        "Unsupported logits data type for sampler.");
  }

  proto::SamplerParameters sampler_params =
      ResolveExecutorSamplerParams(s.context->runtime_config().sampler_params);
  const int sampler_top_k = sampler_params.k();
  if (caller_settings_.GetSamplerFactoryForTesting()) {
    s.sampler = caller_settings_.GetSamplerFactoryForTesting()(
        *data_type, logits, s.decode_input_buffers);
  } else if (backend_ == Backend::NPU && sampler_backend_ == Backend::CPU) {
    // Use NVIDIA's on-device argmax/top-k candidate selection without telling
    // the single-context step feed (`tells_step_feed = false`).
    ABSL_ASSIGN_OR_RETURN(
        s.sampler,
        CreateMtpGreedySampler(Backend::NPU, /*batch_size=*/1,
                               std::move(sampler_params),
                               std::cref(owned_env_->env), /*sequence_size=*/1,
                               vocab_size_, *data_type,
                               /*tells_step_feed=*/false));
  } else {
    ABSL_ASSIGN_OR_RETURN(
        s.sampler,
        CreateExecutorSampler(backend_, sampler_backend_, /*batch_size=*/1,
                              std::move(sampler_params),
                              std::cref(owned_env_->env), /*sequence_size=*/1,
                              vocab_size_, *data_type));
  }
  s.gpu_sampler_max_top_k = sampler_top_k;
  return absl::OkStatus();
}

absl::Status SlotPool::UpdateSlotSamplerConfig(Slot& s) {
  if (s.sampler == nullptr) {
    return absl::OkStatus();
  }
  const proto::SamplerParameters sampler_params =
      ResolveExecutorSamplerParams(s.context->runtime_config().sampler_params);
  if (sampler_backend_ == Backend::GPU &&
      sampler_params.k() > s.gpu_sampler_max_top_k) {
    s.sampler.reset();
    return absl::OkStatus();
  }
  return s.sampler->UpdateConfig(sampler_params, /*batch_size=*/1);
}

absl::StatusOr<std::vector<std::vector<int>>> SlotPool::DecodeViaStockFallback(
    int slot_id, const ExecutorDecodeParams& decode_params) {
  scheduler_->MarkIdle(slot_id);
  const absl::Time start = absl::Now();
  absl::StatusOr<std::vector<std::vector<int>>> tokens;
  {
    absl::MutexLock stock_lock(&stock_mu_);
    tokens = WithStockActivationLocked(slot_id, [&]() -> absl::StatusOr<
                                                          std::vector<
                                                              std::vector<int>>> {
      ABSL_RETURN_IF_ERROR(stock_->UpdateSamplerConfig());
      return stock_->Decode(decode_params);
    });
  }
  if (tokens.ok()) {
    slots_[slot_id].executor_stats.AccumulatePlainStep(absl::Now() - start);
  }
  return tokens;
}

// Mirrors the stock plain decode path in `llm_litert_compiled_model_executor.cc`:
// - pending token embedding lookup: `:1321-1358` (through the pool's dedicated
//   decode lookup managers, never `stock_mu_`),
// - input filling (tokens/embeddings, position, masks, single-buffer param):
//   `:1391-1564`,
// - plain step orchestration and invalid-token / pending-token bookkeeping:
//   `:1720-1800`, `:1898-1945`,
// - logits step, constrained-decoder hook, and step increment: `:1978-2019`,
// - per-slot sampling with session uniforms (without `TellNvidiaStepDraws` /
//   `TellNvidiaDecodeBudget`): `:2465-2513`.
absl::StatusOr<std::vector<std::vector<int>>> SlotPool::Decode(
    int slot_id, const ExecutorDecodeParams& decode_params) {
  if (const auto mode = decode_params.GetSpeculativeDecodingConfig().mode;
      mode.has_value() && *mode != SpeculativeDecodingMode::kOff) {
    return absl::FailedPreconditionError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: speculative decoding (MTP) is not "
        "supported with continuous batching.");
  }
  if (decode_params.GetCancelled() != nullptr &&
      decode_params.GetCancelled()->load(std::memory_order_relaxed)) {
    scheduler_->MarkIdle(slot_id);
    return absl::CancelledError("Decode was cancelled.");
  }

  Slot& s = slots_[slot_id];
  ABSL_RETURN_IF_ERROR(
      ValidateRuntimeConfigForSlot(s.context->runtime_config()));

  const proto::SamplerParameters sampler_params =
      ResolveExecutorSamplerParams(s.context->runtime_config().sampler_params);
  RandomState* random_state = decode_params.GetRandomState();
  if (random_state == nullptr && SamplingDrawsUniforms(sampler_params)) {
    return absl::FailedPreconditionError(
        "Sampling that isn't greedy, and lenient speculative decoding, need "
        "the session's random state (`ExecutorDecodeParams::SetRandomState`).");
  }

  // A step after a rewind (tokens to roll back) takes path 1 through the stock
  // executor so `RollBackProcessedTokens` runs unchanged.
  ProcessedTokens& processed_tokens =
      s.context->processed_context().processed_tokens();
  if (s.context->runtime_state().current_step != processed_tokens.TokenCount()) {
    return DecodeViaStockFallback(slot_id, decode_params);
  }

  // Path 2: slot-native decode step without `stock_mu_`.
  const absl::Time plain_start = absl::Now();
  const bool last_run_is_decode = s.context->runtime_state().ran_decode;
  s.context->runtime_state().ran_decode = true;

  ProcessedTokens::StepAndToken step_and_token =
      processed_tokens.GetNextUnprocessedToken();
  if (step_and_token.token.empty()) {
    return absl::InvalidArgumentError("Unprocessed token is null.");
  }
  RET_CHECK_EQ(step_and_token.token.size(), 1);
  ABSL_RETURN_IF_ERROR(
      LookupDecodeTokenEmbeddings(processed_tokens, *step_and_token.token[0]));

  const int step = s.context->runtime_state().current_step - 1;

  // Fill input tokens or embeddings (reads no member of `stock_`).
  const bool use_token_as_lookup = !signatures_.input_tokens.empty();
  if (use_token_as_lookup) {
    ABSL_RETURN_IF_ERROR(Internals::FillInputBufferWithToken(
        *stock_, step_and_token.token,
        s.decode_input_buffers.at(signatures_.input_tokens),
        /*is_per_layer_embedding=*/false, /*write_token_id=*/true));
  } else {
    if (!signatures_.input_embeddings.has_value()) {
      return absl::InvalidArgumentError(
          "Input tokens or embeddings must be provided.");
    }
    ABSL_RETURN_IF_ERROR(Internals::FillInputBufferWithToken(
        *stock_, step_and_token.token,
        s.decode_input_buffers.at(*signatures_.input_embeddings)));
    if (signatures_.input_per_layer_embeddings.has_value()) {
      ABSL_RETURN_IF_ERROR(Internals::FillInputBufferWithToken(
          *stock_, step_and_token.token,
          s.decode_input_buffers.at(*signatures_.input_per_layer_embeddings),
          /*is_per_layer_embedding=*/true));
    }
  }

  // Fill position input.
  {
    TensorBuffer& input_pos_buf =
        s.decode_input_buffers.at(signatures_.input_positions);
    LITERT_ASSIGN_OR_RETURN(
        auto lock_and_addr,
        TensorBufferScopedLock::Create(input_pos_buf,
                                       TensorBuffer::LockMode::kWrite));
    *static_cast<int32_t*>(lock_and_addr.second) = step;
  }

  // Fill global and optional local attention masks unless the GPU graph skips
  // host causal mask filling.
  {
    const AttentionMaskParams attn_params =
        GetAttentionMaskParams(executor_metadata_);
    const TensorBuffer* attn_mask_buf =
        FindBufferOrNull(s.decode_input_buffers, signatures_.input_attn_mask);
    const TensorBuffer* attn_mask_local_buf = FindBufferOrNull(
        s.decode_input_buffers, signatures_.input_attn_mask_local);
    const bool skip_global_causal_mask = ShouldSkipGlobalCausalAttentionMask(
        backend_, gpu_optimized_single_buffer_cache_, signatures_, attn_params,
        attn_mask_buf, attn_mask_local_buf);
    if (signatures_.input_attn_mask.has_value() && !skip_global_causal_mask) {
      const bool needs_token_ids =
          attn_params.global_type ==
              proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL ||
          (signatures_.input_attn_mask_local.has_value() &&
           attn_params.local_type ==
               proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL);
      std::vector<std::vector<int>> tokens_copy;
      std::optional<absl::Span<const int>> token_ids_span = std::nullopt;
      if (needs_token_ids) {
        tokens_copy = processed_tokens.GetCopyOfTokens();
        token_ids_span = tokens_copy.empty()
                             ? absl::Span<const int>()
                             : absl::MakeConstSpan(tokens_copy[0]);
      }
      ABSL_RETURN_IF_ERROR(InitializeAndFillAttentionMask(
          s.decode_input_buffers.at(*signatures_.input_attn_mask),
          use_fp16_precision_, step, /*steps=*/1, attn_params.global_type,
          token_ids_span));
      if (signatures_.input_attn_mask_local.has_value()) {
        ABSL_RETURN_IF_ERROR(InitializeAndFillAttentionMask(
            s.decode_input_buffers.at(*signatures_.input_attn_mask_local),
            use_fp16_precision_, step, /*steps=*/1, attn_params.local_type,
            token_ids_span, attn_params.sliding_window_size,
            RingBufferAttentionMaskMode::kDecode));
      }
    }
  }

  if (gpu_optimized_single_buffer_cache_) {
    RET_CHECK(signatures_.input_int32_param.has_value());
    ABSL_RETURN_IF_ERROR(FillSingleBufferCacheParamTensor(
        s.decode_input_buffers.at(*signatures_.input_int32_param), step,
        /*update_length=*/1));
  }

  // Stage and execute in the next batched launch (complete on return).
  const bool budget_exhausted =
      decode_params.GetMaxNumTokensToEmit().has_value() &&
      *decode_params.GetMaxNumTokensToEmit() <= 1;
  ABSL_RETURN_IF_ERROR(scheduler_->Step(slot_id, budget_exhausted));

  // Mark pending token processed and advance step.
  const absl::Status mark_status =
      processed_tokens.MarkPendingInputTokenAsProcessed();
  if (!mark_status.ok()) {
    if (mark_status.code() != absl::StatusCode::kNotFound) {
      return mark_status;
    }
    processed_tokens.AddProcessedTokens({step_and_token.token[0]->id()});
  }
  TensorBuffer& output_logits =
      s.decode_output_buffers.at(signatures_.output_logits);

  // `Tasks::DecodeOneStep` wraps model/session defaults (`suppress_tokens`,
  // repetition penalty, no-repeat n-gram, thinking budget) and any user
  // constraint together behind a single opaque `ConstrainedDecoder*`
  // (`CompositeConstraint` with anonymous `UnownedConstraint` wrappers), so
  // the executor cannot distinguish user tool/grammar constraints from model
  // defaults through this pointer. Apply the stock per-step hook
  // (`llm_litert_compiled_model_executor.cc:1992-2007`) on this slot's own
  // logits and the session's own decoder state so model defaults work; user
  // tool/grammar constraints remain untested / out of scope.
  if (ConstrainedDecoder* constrained_decoder =
          decode_params.GetConstrainedDecoder();
      constrained_decoder != nullptr && !step_and_token.token.empty()) {
    std::vector<int> current_token_ids;
    current_token_ids.reserve(step_and_token.token.size());
    for (const auto& token : step_and_token.token) {
      current_token_ids.push_back(token->id());
    }
    if (last_run_is_decode) {
      ABSL_RETURN_IF_ERROR(
          constrained_decoder->UpdateState(absl::MakeSpan(current_token_ids)));
    }
    ABSL_RETURN_IF_ERROR(constrained_decoder->ProcessLogits(output_logits));
  }

  ++s.context->runtime_state().current_step;

  if (const uint32_t num_to_print =
          num_logits_to_print_after_decode_.load(std::memory_order_relaxed);
      num_to_print > 0) {
    LogTensor(output_logits, num_to_print, "Logits").IgnoreError();
  }

  // Sample per slot with this session's `RandomState` (never telling the step
  // feed).
  ABSL_RETURN_IF_ERROR(EnsureSlotSampler(s, output_logits));
  LITERT_ASSIGN_OR_RETURN(auto logits_type, output_logits.TensorType());
  const auto dims = logits_type.Layout().Dimensions();
  RET_CHECK_EQ(dims.size(), 3);
  LITERT_ASSIGN_OR_RETURN(TensorBuffer output_tokens,
                          CreateTensorBuffer<int>({dims[0], dims[1]}));
  s.sampling_uniforms.resize(1);
  ABSL_RETURN_IF_ERROR(DrawSamplingUniforms(
      sampler_params,
      random_state != nullptr ? &random_state->sampling : nullptr,
      absl::MakeSpan(s.sampling_uniforms)));
  ABSL_RETURN_IF_ERROR(s.sampler->SampleToIdAndScoreBuffer(
      output_logits, output_tokens, /*scores_tensor=*/nullptr,
      absl::MakeConstSpan(s.sampling_uniforms)));
  LITERT_ASSIGN_OR_RETURN(std::vector<std::vector<int>> output_tokens_vector,
                          CopyFromTensorBuffer2D<int>(output_tokens));

  s.executor_stats.AccumulatePlainStep(absl::Now() - plain_start);

  bool has_invalid_output_token = false;
  for (auto& head_tokens : output_tokens_vector) {
    for (int& token_id : head_tokens) {
      if (token_id < 0) {
        has_invalid_output_token = true;
        token_id = 0;
      }
    }
  }
  if (has_invalid_output_token) {
    if (error_on_invalid_sampled_token_id_.load(std::memory_order_relaxed)) {
      return absl::InternalError(
          "Invalid decode and sample result. The sampled token is negative.");
    }
    ABSL_LOG(WARNING) << "Invalid decode and sample result. The sampled token "
                         "is casted to 0 to avoid crash.";
  }

  std::vector<int> extra_processed;
  std::vector<std::shared_ptr<TokenData>> pending_tokens;
  for (const auto& head_tokens : output_tokens_vector) {
    for (size_t i = 0; i < head_tokens.size(); ++i) {
      if (i + 1 == head_tokens.size()) {
        pending_tokens.push_back(std::make_shared<TokenData>(head_tokens[i]));
      } else {
        extra_processed.push_back(head_tokens[i]);
      }
    }
  }
  if (!extra_processed.empty()) {
    processed_tokens.AddProcessedTokens(extra_processed);
  }
  ABSL_RETURN_IF_ERROR(processed_tokens.AddPendingInputToken(pending_tokens));
  return output_tokens_vector;
}

absl::Status SlotPool::SetCurrentStep(int slot_id, int new_step) {
  scheduler_->MarkIdle(slot_id);
  absl::MutexLock stock_lock(&stock_mu_);
  return WithStockActivationLocked(slot_id, [&]() -> absl::Status {
    ABSL_RETURN_IF_ERROR(stock_->SetCurrentStep(new_step));
    return absl::OkStatus();
  });
}

absl::Status SlotPool::UpdateRuntimeConfig(
    int slot_id, const RuntimeConfig& runtime_config) {
  ABSL_RETURN_IF_ERROR(ValidateRuntimeConfigForSlot(runtime_config));
  Slot& s = slots_[slot_id];
  s.context->runtime_config() = runtime_config;
  return UpdateSlotSamplerConfig(s);
}

absl::Status SlotPool::UpdateRuntimeState(int slot_id,
                                          const RuntimeState& runtime_state) {
  scheduler_->MarkIdle(slot_id);
  absl::MutexLock stock_lock(&stock_mu_);
  return WithStockActivationLocked(
      slot_id, [&] { return stock_->UpdateRuntimeState(runtime_state); });
}

absl::Status SlotPool::Reset(int slot_id) {
  scheduler_->MarkIdle(slot_id);
  absl::MutexLock stock_lock(&stock_mu_);
  ABSL_RETURN_IF_ERROR(
      WithStockActivationLocked(slot_id, [&] { return stock_->Reset(); }));
  return RebindIfStateHandlesChangedLocked(slot_id);
}

absl::StatusOr<std::unique_ptr<LlmContext>> SlotPool::CreateNewContext(
    std::optional<uint32_t> lora_id, RuntimeConfig runtime_config) const {
  if (lora_id.has_value()) {
    return absl::UnimplementedError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: LoRA is not supported with continuous "
        "batching.");
  }
  ABSL_RETURN_IF_ERROR(ValidateRuntimeConfigForSlot(runtime_config));
  std::unique_ptr<ProcessedContext> processed_context =
      std::make_unique<LlmProcessedContext>(std::nullopt, nullptr);
  return std::make_unique<LlmContext>(
      std::move(processed_context),
      std::make_unique<RuntimeConfig>(std::move(runtime_config)),
      std::make_unique<RuntimeState>());
}

absl::StatusOr<std::unique_ptr<LlmContext>> SlotPool::CloneContext(
    int slot_id) {
  absl::MutexLock stock_lock(&stock_mu_);
  return WithStockActivationLocked(slot_id,
                                   [&] { return stock_->CloneContext(); });
}

absl::Status SlotPool::RestoreContext(
    int slot_id, std::unique_ptr<LlmContext> context_data) {
  if (context_data == nullptr) {
    return absl::InvalidArgumentError("LlmContext cannot be null.");
  }
  if (context_data->processed_context().lora_id().has_value()) {
    return absl::UnimplementedError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: LoRA is not supported with continuous "
        "batching.");
  }
  ABSL_RETURN_IF_ERROR(
      ValidateRuntimeConfigForSlot(context_data->runtime_config()));

  scheduler_->MarkIdle(slot_id);
  {
    absl::MutexLock stock_lock(&stock_mu_);
    ABSL_RETURN_IF_ERROR(WithStockActivationLocked(slot_id, [&] {
      return stock_->RestoreContext(std::move(context_data));
    }));
    ABSL_RETURN_IF_ERROR(RebindIfStateHandlesChangedLocked(slot_id));
  }
  return UpdateSlotSamplerConfig(slots_[slot_id]);
}

absl::StatusOr<std::unique_ptr<ProcessedContext>> SlotPool::SaveContext(
    int slot_id) {
  absl::MutexLock stock_lock(&stock_mu_);
  return WithStockActivationLocked(slot_id,
                                   [&] { return stock_->SaveContext(); });
}

absl::Status SlotPool::RestoreContext(
    int slot_id, std::unique_ptr<ProcessedContext> processed_context) {
  if (processed_context == nullptr) {
    return absl::InvalidArgumentError("ProcessedContext cannot be null.");
  }
  if (processed_context->lora_id().has_value()) {
    return absl::UnimplementedError(
        "LITERT_NVIDIA_EXECUTOR_SLOTS: LoRA is not supported with continuous "
        "batching.");
  }

  scheduler_->MarkIdle(slot_id);
  absl::MutexLock stock_lock(&stock_mu_);
  ABSL_RETURN_IF_ERROR(WithStockActivationLocked(slot_id, [&] {
    return stock_->RestoreContext(std::move(processed_context));
  }));
  return RebindIfStateHandlesChangedLocked(slot_id);
}

absl::Status SlotPool::UpdateExecutorSettings(
    int slot_id, const LlmExecutorSettings& executor_settings) {
  ABSL_RETURN_IF_ERROR(ValidateSlotPoolExecutorSettings(executor_settings));
  absl::MutexLock stock_lock(&stock_mu_);
  if (updated_settings_.has_value()) {
    if (!ExecutorSettingsMatchForSlotPool(*updated_settings_,
                                          executor_settings) &&
        !ExecutorSettingsMatchForSlotPool(caller_settings_,
                                          executor_settings)) {
      return absl::FailedPreconditionError(
          "LITERT_NVIDIA_EXECUTOR_SLOTS: all handles sharing a model pool must "
          "use identical executor settings.");
    }
    return absl::OkStatus();
  }
  const LlmExecutorSettings base_settings =
      BaseStockExecutorSettings(executor_settings);
  ABSL_RETURN_IF_ERROR(WithStockActivationLocked(slot_id, [&] {
    return stock_->UpdateExecutorSettings(base_settings);
  }));
  updated_settings_ = executor_settings;
  if (const auto& adv =
          Internals::executor_settings(*stock_).GetAdvancedSettings();
      adv.has_value()) {
    error_on_invalid_sampled_token_id_.store(
        adv->error_on_invalid_sampled_token_id, std::memory_order_relaxed);
    num_logits_to_print_after_decode_.store(
        adv->num_logits_to_print_after_decode, std::memory_order_relaxed);
  }
  return absl::OkStatus();
}

absl::StatusOr<LlmExecutorSettings> SlotPool::GetExecutorSettings() {
  absl::MutexLock stock_lock(&stock_mu_);
  return stock_->GetExecutorSettings();
}

absl::Status SlotPool::SetRunOptions(RunOptionsFactory run_options_factory) {
  absl::MutexLock stock_lock(stock_mu_);
  OptionalHostModelLock host_lock(host_model_mu_, use_host_model_mu_);
  return stock_->SetRunOptions(std::move(run_options_factory));
}

absl::Status SlotPool::StartProfiling() {
  absl::MutexLock stock_lock(stock_mu_);
  OptionalHostModelLock host_lock(host_model_mu_, use_host_model_mu_);
  return stock_->StartProfiling();
}

absl::Status SlotPool::StopProfiling() {
  absl::MutexLock stock_lock(stock_mu_);
  OptionalHostModelLock host_lock(host_model_mu_, use_host_model_mu_);
  return stock_->StopProfiling();
}

absl::StatusOr<std::string> SlotPool::GetProfileSummary() {
  absl::MutexLock stock_lock(stock_mu_);
  OptionalHostModelLock host_lock(host_model_mu_, use_host_model_mu_);
  return stock_->GetProfileSummary();
}

}  // namespace litert::lm::nvidia
