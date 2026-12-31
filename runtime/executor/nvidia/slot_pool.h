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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SLOT_POOL_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SLOT_POOL_H_

#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/nvidia/slot_step_runner.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/util/litert_util.h"

namespace litert::lm::nvidia {

// Maximum number of concurrent sequence slots supported by continuous batching.
inline constexpr int kMaxContinuousBatchingSlots = 8;

// Default departure wait window for `LITERT_NVIDIA_EXECUTOR_SLOTS_WAIT_US`.
inline constexpr int64_t kDefaultExecutorSlotsWaitUs = 2000;

// Reads `LITERT_NVIDIA_EXECUTOR_SLOTS_WAIT_US` (defaults to 2000 us).
absl::Duration GetExecutorSlotsWaitTimeout();

// Coordinates batched decode launches across up to `max_slots` sequence slots.
//
// Each slot is in one of five states:
// - `kFree`: no handle owns this slot.
// - `kIdle`: handle owns the slot, not currently decoding (e.g. before first
//   decode, after reset/restore, or after an error).
// - `kPrefilling`: handle is running prefill; not expected to join decode.
// - `kStaged`: handle wrote its decode inputs and is waiting for a launch.
// - `kThinking`: handle's previous decode step returned a token and the caller
//   is deciding whether to call Decode again.
//
// A launch takes every `kStaged` slot in ascending slot order as a single
// `runner.Step(slots)` call as soon as every expected slot has staged. A
// `kThinking` slot is expected for at most `wait_timeout` once after each
// step (and not at all if its last step used up its budget); once expired, it
// is not waited for again until it stages another step (single wait per
// departure).
class SlotScheduler {
 public:
  enum class SlotState {
    kFree,
    kIdle,
    kPrefilling,
    kStaged,
    kThinking,
  };

  SlotScheduler(
      int max_slots, SlotStepRunner& runner, absl::Duration wait_timeout,
      std::function<void(absl::Span<const int>)> on_launch = nullptr);

  // Acquires the lowest `kFree` slot and marks it `kIdle`. Fails with
  // `ResourceExhaustedError` naming `LITERT_NVIDIA_EXECUTOR_SLOTS` if all
  // slots are already in use.
  absl::StatusOr<int> AcquireSlot() ABSL_LOCKS_EXCLUDED(mu_);

  // Releases `slot` back to `kFree` and wakes any waiting threads.
  void ReleaseSlot(int slot) ABSL_LOCKS_EXCLUDED(mu_);

  // Marks `slot` as `kPrefilling` (not expected for decode) and wakes waiters.
  void EnterPrefill(int slot) ABSL_LOCKS_EXCLUDED(mu_);

  // Marks `slot` as `kIdle` (not expected for decode) and wakes waiters.
  void MarkIdle(int slot) ABSL_LOCKS_EXCLUDED(mu_);

  // Stages `slot` for decode and blocks until a launch containing `slot` has
  // completed. Returns the launch's status (errors fan out to every slot in
  // the launch). When `budget_exhausted_after_step` is true (caller asked for
  // `max_num_tokens_to_emit <= 1`), the slot is not expected back after this
  // step so other slots do not wait `wait_timeout` for it.
  absl::Status Step(int slot, bool budget_exhausted_after_step)
      ABSL_LOCKS_EXCLUDED(mu_);

  // Observability counters for tests.
  int64_t deadline_waits() const ABSL_LOCKS_EXCLUDED(mu_);
  int64_t expired_departures() const ABSL_LOCKS_EXCLUDED(mu_);
  int64_t total_launches() const ABSL_LOCKS_EXCLUDED(mu_);
  int active_handle_count() const ABSL_LOCKS_EXCLUDED(mu_);
  int staged_count() const ABSL_LOCKS_EXCLUDED(mu_);

 private:
  struct SlotEntry {
    SlotState state = SlotState::kFree;
    bool thinking_expected = false;
    absl::Time thinking_deadline = absl::InfinitePast();
    bool budget_exhausted_after_step = false;
    bool in_launch = false;
    bool step_done = false;
    absl::Status step_status;
  };

  SlotStepRunner& runner_;
  const absl::Duration wait_timeout_;
  std::function<void(absl::Span<const int>)> on_launch_;

  mutable absl::Mutex mu_;
  absl::CondVar cv_;
  std::vector<SlotEntry> slots_ ABSL_GUARDED_BY(mu_);
  bool launch_in_progress_ ABSL_GUARDED_BY(mu_) = false;
  int64_t deadline_waits_ ABSL_GUARDED_BY(mu_) = 0;
  int64_t expired_departures_ ABSL_GUARDED_BY(mu_) = 0;
  int64_t total_launches_ ABSL_GUARDED_BY(mu_) = 0;
};

// Returns whether two `LlmExecutorSettings` match closely enough to share one
// `SlotPool`.
bool ExecutorSettingsMatchForSlotPool(const LlmExecutorSettings& a,
                                      const LlmExecutorSettings& b);

// Validates creation-time `LlmExecutorSettings` for continuous batching (no
// MTP, no LoRA, single output candidate). Errors name
// `LITERT_NVIDIA_EXECUTOR_SLOTS`.
absl::Status ValidateSlotPoolExecutorSettings(
    const LlmExecutorSettings& settings);

// Process-wide shared pool holding one loaded model (one `CompiledModel`, one
// stock executor for load/prefill/context ops, separate decode embedding lookup
// managers, and one `SlotStepRunner`) serving up to `max_slots` independent
// `SlotExecutor` handles.
//
// Single-sequence equivalence caveat:
// Each slot's inputs are written from its own tokens and position into its own
// buffers, and its sampling uniforms come from its own session's `RandomState`
// in step order. On NVIDIA, a sequence's decode steps execute on whichever
// `.slots<n>` engine (or the single-slot decode engine) matches the active
// count at each step. Equality with a single-sequence run holds bit for bit as
// long as TensorRT-RTX picks the same kernels for a repeated layer across the
// decode engine and `.slots2..N`.
class SlotPool : public std::enable_shared_from_this<SlotPool> {
 public:
  struct Options {
    // Override for `LITERT_NVIDIA_EXECUTOR_SLOTS_WAIT_US`.
    std::optional<absl::Duration> wait_timeout;
    // Optional custom runner (e.g. a fake runner in `slot_pool_test`). When
    // null, `SlotPool` uses `CreateNvidiaSlotStepRunner` on `Backend::NPU` and
    // `HostSlotStepRunner` on other backends (CPU tests).
    std::unique_ptr<SlotStepRunner> runner;
    // Optional callback invoked for every launch with the ascending slot ids.
    std::function<void(absl::Span<const int>)> on_launch_for_testing;
    // Optional callback invoked inside `Prefill` after marking the slot
    // `kPrefilling` and acquiring `stock_mu_`, before invoking the stock
    // executor's `Prefill`. Used by tests to verify decode steps never wait on
    // `stock_mu_`.
    std::function<void(int slot)> on_prefill_start_for_testing;
    // Optional custom `ModelResources` opener for `AcquireOrCreate` tests with
    // standalone `.tflite` models.
    std::function<absl::StatusOr<std::unique_ptr<ModelResources>>(
        const std::string& model_path)>
        open_resources_for_testing;
  };

  // Per-slot state owned by the pool and accessed exclusively by the owning
  // `SlotExecutor` (except during scheduler launches when `Decode` is blocked
  // inside `Step`).
  struct Slot {
    bool initialized = false;
    bool bound = false;
    std::unique_ptr<StateInterface> state;
    std::unique_ptr<LlmContext> context;
    absl::flat_hash_map<absl::string_view, TensorBuffer> decode_input_buffers;
    absl::flat_hash_map<absl::string_view, TensorBuffer> decode_output_buffers;
    // Snapshot of `(tensor_name, handle)` from `state->GetStateBuffers` at the
    // last `BindSlot`, used to detect handle changes after `RestoreContext`.
    std::vector<std::pair<std::string, LiteRtTensorBuffer>> bound_state_handles;
    std::unique_ptr<Sampler> sampler;
    int gpu_sampler_max_top_k = 0;
    std::vector<float> sampling_uniforms;
    ExecutorStats executor_stats{.module_name = std::string(kLlmModuleName)};
    ExecutorStats executor_stats_at_reset{
        .module_name = std::string(kLlmModuleName)};
  };

  // Acquires an existing process-wide pool for `settings.GetModelAssets().GetPath()`
  // or creates one (loading the model once), validates that `settings` matches
  // the pool's settings, and allocates the lowest free slot. The pool is
  // destroyed automatically when the last handle drops its `shared_ptr`.
  static absl::StatusOr<std::pair<std::shared_ptr<SlotPool>, int>>
  AcquireOrCreate(const LlmExecutorSettings& settings, int max_slots,
                  Options options = {});

  // Creates a standalone (non-registry) pool around `resources` and `env` (or
  // its own environment when `owned_env` is null and `env` is omitted). Used
  // by unit tests that construct fake `ModelResources` directly.
  static absl::StatusOr<std::shared_ptr<SlotPool>> CreateStandalone(
      const LlmExecutorSettings& settings, ModelResources& resources,
      int max_slots, Options options = {});

  ~SlotPool();

  // Acquires a free slot from this pool, lazily initializing its KV cache and
  // decode buffers and binding it to the `SlotStepRunner`.
  absl::StatusOr<int> AcquireSlot();

  // Releases `slot_id` back to the pool so a later handle can reuse it.
  void ReleaseSlot(int slot_id);

  // Runs `Prefill` for `slot_id` through the stock executor under `stock_mu_`,
  // forcing synchronous completion (`SetWaitForCompletion(true)`).
  absl::Status Prefill(int slot_id, const ExecutorInputs& inputs,
                       const ExecutorPrefillParams& params);

  // Executes one slot-native decode step (or falls back to the stock executor
  // under `stock_mu_` when a rewind left tokens to roll back).
  absl::StatusOr<std::vector<std::vector<int>>> Decode(
      int slot_id, const ExecutorDecodeParams& decode_params);

  // Context and state operations forwarded to the stock executor with
  // `slot_id`'s context and state swapped in under `stock_mu_`.
  absl::Status SetCurrentStep(int slot_id, int new_step);
  absl::Status UpdateRuntimeConfig(int slot_id,
                                   const RuntimeConfig& runtime_config);
  absl::Status UpdateRuntimeState(int slot_id,
                                  const RuntimeState& runtime_state);
  absl::Status Reset(int slot_id);
  absl::StatusOr<std::unique_ptr<LlmContext>> CreateNewContext(
      std::optional<uint32_t> lora_id, RuntimeConfig runtime_config) const;
  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext(int slot_id);
  absl::Status RestoreContext(int slot_id,
                              std::unique_ptr<LlmContext> context_data);
  absl::StatusOr<std::unique_ptr<ProcessedContext>> SaveContext(int slot_id);
  absl::Status RestoreContext(
      int slot_id, std::unique_ptr<ProcessedContext> processed_context);
  absl::Status UpdateExecutorSettings(
      int slot_id, const LlmExecutorSettings& executor_settings);
  absl::Status SetRunOptions(RunOptionsFactory run_options_factory);
  absl::Status StartProfiling();
  absl::Status StopProfiling();
  absl::StatusOr<std::string> GetProfileSummary();

  // Direct read-only accessors for `SlotExecutor` (no `stock_mu_` required for
  // per-slot context/stats owned exclusively by the calling handle).
  Slot& slot(int slot_id) { return slots_[slot_id]; }
  const Slot& slot(int slot_id) const { return slots_[slot_id]; }
  int max_slots() const { return max_slots_; }
  int vocab_size() const { return vocab_size_; }
  ::litert::Environment& env() { return owned_env_->env; }
  absl::string_view backend_name() const { return backend_name_; }
  absl::StatusOr<LlmExecutorSettings> GetExecutorSettings();
  const LlmExecutorSettings& caller_settings() const {
    return caller_settings_;
  }
  const SlotScheduler& scheduler() const { return *scheduler_; }

  // Total number of `SlotPool` instances created in this process (for tests
  // verifying that multiple engines share one loaded model).
  static int64_t TotalPoolsCreatedForTesting();

 private:
  SlotPool(LlmExecutorSettings caller_settings, int max_slots,
           std::unique_ptr<ModelResources> owned_resources,
           std::unique_ptr<OwnedEnvironment> owned_env,
           std::unique_ptr<LlmExecutor> stock_owner,
           LlmLiteRtCompiledModelExecutorBase* stock,
           std::string prefill_signature_key, int vocab_size,
           bool use_generic_npu_compiler_plugin,
           std::unique_ptr<EmbeddingLookupManager> decode_embedding_lookup,
           std::unique_ptr<EmbeddingLookupManager>
               decode_per_layer_embedding_lookup,
           bool use_host_model_mu,
           std::function<void(int slot)> on_prefill_start_for_testing);

  static absl::StatusOr<std::unique_ptr<SlotPool>> CreateInternal(
      const LlmExecutorSettings& caller_settings,
      std::unique_ptr<ModelResources> owned_resources,
      ModelResources& resources, int max_slots, Options options);

  // Conditionally locks `mu` when `enabled` is true (`use_host_model_mu_`),
  // while exposing a scoped-lockable contract to Clang thread-safety analysis
  // with zero locking overhead on NVIDIA (`enabled == false`).
  class ABSL_SCOPED_LOCKABLE OptionalHostModelLock {
   public:
    OptionalHostModelLock(absl::Mutex& mu, bool enabled)
        ABSL_EXCLUSIVE_LOCK_FUNCTION(mu) ABSL_NO_THREAD_SAFETY_ANALYSIS {
      if (enabled) {
        lock_.emplace(mu);
      }
    }
    ~OptionalHostModelLock()
        ABSL_UNLOCK_FUNCTION() ABSL_NO_THREAD_SAFETY_ANALYSIS {}

    OptionalHostModelLock(const OptionalHostModelLock&) = delete;
    OptionalHostModelLock& operator=(const OptionalHostModelLock&) = delete;

   private:
    std::optional<absl::MutexLock> lock_;
  };

  // Runs `fn` with `slot_id`'s `LlmContext` and `StateInterface` swapped into
  // `stock_`. Caller must hold `stock_mu_`.
  template <typename Fn>
  auto WithStockActivationLocked(int slot_id, Fn&& fn)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(stock_mu_)
          ABSL_LOCKS_EXCLUDED(host_model_mu_);

  // Allocates KV cache state, `LlmContext`, and decode I/O buffers for
  // `slot_id` (slot 0 reuses `stock_`'s initial state). Caller must hold
  // `stock_mu_`.
  absl::Status InitializeSlotLocked(
      int slot_id, std::unique_ptr<StateInterface> initial_state)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(stock_mu_)
          ABSL_LOCKS_EXCLUDED(host_model_mu_);

  // Resets an already-initialized slot before handing it to a new handle.
  absl::Status ResetSlotForReuseLocked(int slot_id)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(stock_mu_)
          ABSL_LOCKS_EXCLUDED(host_model_mu_);

  // Binds `slot_id`'s decode buffers with `runner_` and records the bound
  // state buffer handles. Caller must hold `stock_mu_` (and `host_model_mu_`
  // via `OptionalHostModelLock` when `use_host_model_mu_` is true).
  absl::Status BindSlotLocked(int slot_id)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(stock_mu_, host_model_mu_);

  // Rebinds `slot_id` if any state buffer handle changed (e.g. after a context
  // restore). Caller must hold `stock_mu_`.
  absl::Status RebindIfStateHandlesChangedLocked(int slot_id)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(stock_mu_)
          ABSL_LOCKS_EXCLUDED(host_model_mu_);

  // Caller must hold `stock_mu_` (and `host_model_mu_` via
  // `OptionalHostModelLock` when `use_host_model_mu_` is true).
  absl::StatusOr<std::vector<std::pair<std::string, LiteRtTensorBuffer>>>
  SnapshotStateHandlesLocked(int slot_id)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(stock_mu_, host_model_mu_);

  // Looks up decode embeddings for `token` using the pool's dedicated decode
  // embedding lookup managers (never touching `stock_mu_`).
  absl::Status LookupDecodeTokenEmbeddings(
      const ProcessedTokens& processed_tokens, TokenData& token);

  // Initializes or updates `slot`'s per-slot sampler.
  absl::Status EnsureSlotSampler(Slot& slot, const TensorBuffer& logits);
  absl::Status UpdateSlotSamplerConfig(Slot& slot);

  // Runs a decode step after a rewind via the stock executor under `stock_mu_`.
  absl::StatusOr<std::vector<std::vector<int>>> DecodeViaStockFallback(
      int slot_id, const ExecutorDecodeParams& decode_params);

  const LlmExecutorSettings caller_settings_;
  const int max_slots_;
  const std::string prefill_signature_key_;
  const int vocab_size_;
  const bool use_generic_npu_compiler_plugin_;
  const std::string backend_name_;

  // Cached immutable executor metadata read on the decode hot path without
  // taking `stock_mu_`.
  const Backend backend_;
  const Backend sampler_backend_;
  const bool use_fp16_precision_;
  const bool gpu_optimized_single_buffer_cache_;
  const std::optional<LlmLiteRtCompiledModelExecutorBase::LogitsDataType>
      logits_data_type_;
  const ModelSignatures signatures_;
  const proto::ExecutorMetadata* absl_nullable executor_metadata_;
  std::atomic<bool> error_on_invalid_sampled_token_id_{false};
  std::atomic<uint32_t> num_logits_to_print_after_decode_{0};

  // Lifetime order: declared top-to-bottom so destruction runs bottom-to-top:
  // `scheduler_` -> `runner_` -> `slots_` -> decode lookups -> `stock_owner_`
  // -> `owned_env_` -> `owned_resources_`.
  std::unique_ptr<ModelResources> owned_resources_;
  std::unique_ptr<OwnedEnvironment> owned_env_;
  std::unique_ptr<LlmExecutor> stock_owner_;
  LlmLiteRtCompiledModelExecutorBase* stock_ = nullptr;

  // Separate embedding lookup managers for decode steps so decode never waits
  // on prefill's lookups or `stock_mu_`.
  absl::Mutex decode_lookup_mu_;
  std::unique_ptr<EmbeddingLookupManager> decode_embedding_lookup_
      ABSL_GUARDED_BY(decode_lookup_mu_);
  std::unique_ptr<EmbeddingLookupManager> decode_per_layer_embedding_lookup_
      ABSL_GUARDED_BY(decode_lookup_mu_);

  // Serializes all stock executor operations (prefill, context ops, bind,
  // rewind fallback). Never held during slot-native decode steps.
  absl::Mutex stock_mu_;
  std::optional<LlmExecutorSettings> updated_settings_
      ABSL_GUARDED_BY(stock_mu_);
  std::list<std::string> owned_decode_buffer_names_ ABSL_GUARDED_BY(stock_mu_);

  // Used only with `HostSlotStepRunner` (CPU tests) to serialize TFLite
  // `CompiledModel` access across prefill, slot initialization/rebind,
  // profiling, and CPU decode steps. Always acquired after `stock_mu_` when
  // both are held. Never locked on NVIDIA (`use_host_model_mu_ == false`).
  const bool use_host_model_mu_;
  absl::Mutex host_model_mu_;

  std::function<void(int slot)> on_prefill_start_for_testing_;

  std::vector<Slot> slots_;
  std::unique_ptr<SlotStepRunner> runner_;
  std::unique_ptr<SlotScheduler> scheduler_;
};

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_SLOT_POOL_H_
