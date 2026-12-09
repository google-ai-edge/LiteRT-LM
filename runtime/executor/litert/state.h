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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LITERT_STATE_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LITERT_STATE_H_

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"

namespace litert::lm {

class LitertState : public StateInterface {
 public:
  enum class AllocationPolicy {
    // In-place update. The same buffer is used for both input and output KV
    // cache tensors.
    kInplace = 0,
    // Ping-pong update. Two sets of buffers are used and swapped between
    // inputs and outputs at each step. Required when the backend/model
    // does not support updating buffers in-place.
    kPingPong = 1,
    // GPU-optimized in-place update. Similar to kInplace, but optimized for
    // GPU backends that handle KV cache updates internally. In this mode,
    // KV cache buffers are allocated as GPU buffers (outputs) and we skip
    // passing them as inputs during execution to avoid overhead.
    kGpuOptimizedInplace = 2,
  };

  static absl::StatusOr<std::unique_ptr<LitertState>> Create(
      Environment& env, CompiledModel& compiled_model,
      absl::string_view signature_name,
      const proto::ExecutorMetadata* executor_metadata,
      AllocationPolicy allocation_policy, int batch_size,
      bool clear_kv_cache_before_prefill = true);

  int GetNumEntries() const override { return num_entries_; }

  int GetBatchSize() const override { return batch_size_; }

  absl::StatusOr<std::string> Serialize() const override {
    return absl::UnimplementedError("Not implemented");
  }

  absl::Status Load(absl::string_view serialized_state) override {
    return absl::UnimplementedError("Not implemented");
  }

  absl::Status SelectAndCopyFrom(StateInterface& other,
                                 int batch_index) override;

  absl::Status BroadcastAndCopyFrom(StateInterface& other) override;

  absl::StatusOr<std::unique_ptr<StateInterface>> DeepCopy() const override;

  absl::StatusOr<std::unique_ptr<StateInterface>> CopyLocalOrRecurrentState()
      const override;

  absl::Status RestoreLocalOrRecurrentState(
      const StateInterface& other) override;

  // Returns true if this state contains any local or recurrent state buffers
  // (e.g., Gated DeltaNet conv/recurrent states or PLE conv states).
  bool HasLocalOrRecurrentState() const;

  // Creates a deep copy of this state with all state buffers backed by host
  // memory (`TensorBufferType::kHostMemory`), preserving allocation policy,
  // metadata, and ping-pong bank state.
  absl::StatusOr<std::unique_ptr<LitertState>> DeepCopyToHostMemoryForTesting()
      const;

  bool Contains(absl::string_view tensor_name) const override;

  absl::Status Clear() override;

  bool IsRewindable() const override;

  // Returns true if all state buffers are backed by host memory.
  bool IsHostMemory() const;

  // Returns whether `CopyContentsFrom(other)` is supported, i.e. `other` has
  // the same allocation policy, batch size, number of entries and set of state
  // buffers as this state.
  //
  // args:
  //   other: the state whose contents would be copied into this state.
  // returns: true if the layouts of both states match.
  bool CanCopyContentsFrom(const LitertState& other) const;

  // Copies the contents of all active input state buffers from `other` into
  // this state's existing active input buffers, without reallocating them.
  // `other` must satisfy `CanCopyContentsFrom()`. The buffer types may differ
  // (e.g. restoring a host memory snapshot into NPU or GPU buffers in place
  // without replacing bound hardware buffer handles).
  //
  // For `kPingPong`, only the active input bank is copied because the inactive
  // bank is overwritten as `output_buffers` on the next run. Leaving the
  // inactive bank and `bank_1_is_input_` untouched keeps this state's ping-pong
  // bank parity so the GPU resource bindings of the next runs stay identical to
  // the ones before the copy, which GPU command buffers prepared in advance
  // (`SetNumStepsOfCommandBufferPreparations()`) rely on.
  //
  // args:
  //   other: the state to copy contents from.
  // returns: OK on success, or an error if the layouts mismatch or a copy
  //   fails.
  absl::Status CopyContentsFrom(const LitertState& other);

  // Resizes the KV cache to the given number of entries (sequence length).
  // Note: Resize is a no-op if the requested size is smaller than the current
  // size.
  absl::Status Resize(CompiledModel& compiled_model,
                      absl::string_view signature_name, int num_entries);

  struct StateBuffers {
    absl::flat_hash_map<absl::string_view, TensorBuffer> input_buffers;
    absl::flat_hash_map<absl::string_view, TensorBuffer> output_buffers;
    // Under `kGpuOptimizedInplace`, the skipped input states that the
    // signature still reads (e.g. outside in-place composites). The caller
    // must bind a copy of their current value (`output_buffers`) as input.
    std::vector<std::string> inputs_needing_copy;
  };

  // For backends that support inplace update, this returns a single set of
  // state cache buffers that can be used for both input and output (i.e,
  // input_buffers and output_buffers point to the same data).
  // For backends that don't support inplace update, this returns two distinct
  // sets of state cache buffers, one for input and one for output. On each
  // call, the input/output buffers will be swapped.
  //
  // Under `kGpuOptimizedInplace`, skipped state inputs are expected to be
  // dropped by in-place GPU composites (host-only input requirement). When
  // `allow_inputs_needing_copy` is false (default), any skipped input that
  // still requires a device buffer fails fast. Callers that explicitly copy
  // and bind `StateBuffers::inputs_needing_copy` (e.g., speculative verifiers)
  // pass `allow_inputs_needing_copy = true`.
  absl::StatusOr<StateBuffers> GetStateBuffers(
      CompiledModel& compiled_model, absl::string_view signature_name,
      bool allow_inputs_needing_copy = false);

  // Test-only helper exposing validation of a skipped `kGpuOptimizedInplace`
  // input's preferred buffer type. Returns `false` if the input was dropped
  // (`kHostMemory`), `true` if the caller must bind a copy
  // (`allow_inputs_needing_copy` is true), or an error when a device buffer is
  // required and `allow_inputs_needing_copy` is false.
  static absl::StatusOr<bool> CheckSkippedGpuInplaceInputRequirementForTesting(
      absl::string_view signature_name, absl::string_view input_name,
      TensorBufferType supported_type, bool allow_inputs_needing_copy);

  // Test-only helper to seed cached `kGpuOptimizedInplace` verification state
  // (e.g., to verify cloning preserves `inputs_needing_copy_`).
  void SetVerifiedGpuInplaceInputsNeedingCopyForTesting(
      absl::string_view signature_name, std::vector<std::string> inputs) {
    verified_gpu_inplace_signatures_.insert(std::string(signature_name));
    if (inputs.empty()) {
      inputs_needing_copy_.erase(signature_name);
    } else {
      inputs_needing_copy_.insert_or_assign(std::string(signature_name),
                                            std::move(inputs));
    }
  }

 private:
  struct StateBuffer {
    TensorBuffer buffer;
    proto::StateBuffer::Type type = proto::StateBuffer::TYPE_UNSPECIFIED;
    std::optional<int> dynamic_dim;
  };

  // Validates a skipped `kGpuOptimizedInplace` input's preferred buffer type.
  static absl::StatusOr<bool> CheckSkippedGpuInplaceInputRequirement(
      absl::string_view signature_name, absl::string_view input_name,
      TensorBufferType supported_type, bool allow_inputs_needing_copy);

  // Returns the state buffer bank that will be bound as input on the next step.
  const absl::flat_hash_map<std::string, StateBuffer>& ActiveInputBank() const;
  absl::flat_hash_map<std::string, StateBuffer>& ActiveInputBank();

  // Returns true if `DeepCopy()` snapshots buffers of `buffer_type` into host
  // memory (`TensorBufferType::kHostMemory`) instead of allocating new hardware
  // buffers of the same type.
  static bool ShouldSnapshotToHostMemory(TensorBufferType buffer_type);

  // Copies the contents of every buffer in the `src` bank into the buffer of
  // the same name in the `dst` bank, without changing the buffer objects.
  //
  // args:
  //   env: LiteRT environment owning device/queue handles for device copies.
  //   dst: the bank to copy into.
  //   src: the bank to copy from. Must have the same buffer names as `dst`.
  // returns: OK on success, or an error if the banks have different buffer
  //   names or a copy fails.
  static absl::Status CopyBankContents(
      const Environment& env,
      absl::flat_hash_map<std::string, StateBuffer>& dst,
      const absl::flat_hash_map<std::string, StateBuffer>& src);

  // Deep copies all state buffers. Buffers are snapshotted into host memory if
  // `force_host_memory` is true or `ShouldSnapshotToHostMemory()` returns true
  // for their buffer type.
  absl::StatusOr<std::unique_ptr<LitertState>> CloneInternal(
      bool force_host_memory = false) const;

  absl::Status SyncShapes(CompiledModel& compiled_model,
                          absl::string_view signature_name);

  static absl::StatusOr<std::unique_ptr<LitertState>> HeuristicBasedCreate(
      Environment& env, CompiledModel& compiled_model,
      absl::string_view signature_name, AllocationPolicy allocation_policy,
      int batch_size, bool clear_kv_cache_before_prefill);

  static absl::StatusOr<std::unique_ptr<LitertState>> MetadataBasedCreate(
      Environment& env, CompiledModel& compiled_model,
      absl::string_view signature_name,
      const proto::ExecutorMetadata& executor_metadata,
      AllocationPolicy allocation_policy, int batch_size,
      bool clear_kv_cache_before_prefill);

  LitertState(
      int batch_size, int num_entries, Environment& env,
      absl::flat_hash_map<std::string, StateBuffer> bank_1_state_buffers,
      std::optional<absl::flat_hash_map<std::string, StateBuffer>>
          bank_2_state_buffers,
      AllocationPolicy allocation_policy)
      : batch_size_(batch_size),
        num_entries_(num_entries),
        env_(env),
        bank_1_state_buffers_(std::move(bank_1_state_buffers)),
        bank_2_state_buffers_(std::move(bank_2_state_buffers)),
        allocation_policy_(allocation_policy) {}

  // Batch size of the KV cache buffers.
  int batch_size_;
  // Number of entries in the KV cache.
  int num_entries_;
  // Environment to create new TensorBuffers (required for resizing).
  Environment& env_;
  // Primary state buffers.
  absl::flat_hash_map<std::string, StateBuffer> bank_1_state_buffers_;
  // Secondary state buffers - only used when inplace update is not
  // supported.
  std::optional<absl::flat_hash_map<std::string, StateBuffer>>
      bank_2_state_buffers_;

  bool bank_1_is_input_ = true;

  AllocationPolicy allocation_policy_;

  // Signatures for which skipped kGpuOptimizedInplace input buffer requirements
  // have already been verified.
  absl::flat_hash_set<std::string> verified_gpu_inplace_signatures_;
  // Per signature, the skipped input states it still reads (see
  // `StateBuffers::inputs_needing_copy`).
  absl::flat_hash_map<std::string, std::vector<std::string>>
      inputs_needing_copy_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_LITERT_STATE_H_
