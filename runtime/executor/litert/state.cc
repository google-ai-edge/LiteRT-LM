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

#include "runtime/executor/litert/state.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/executor/common_utils.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/state_interface.h"
#include "runtime/util/status_macros.h"
#include "runtime/util/tensor_buffer_util.h"

namespace litert::lm {

namespace {

constexpr int kDynamicDimValue = -1;

absl::StatusOr<std::optional<int>> GetDynamicDimIndex(
    const CompiledModel& compiled_model, absl::string_view signature,
    absl::string_view tensor_name) {
  LITERT_ASSIGN_OR_RETURN(
      const RankedTensorType ranked_tensor_type,
      compiled_model.GetInputTensorType(signature, tensor_name));
  auto dimensions = ranked_tensor_type.Layout().Dimensions();
  std::optional<int> dynamic_dim_index;
  for (int i = 0; i < dimensions.size(); ++i) {
    if (dimensions[i] == kDynamicDimValue) {
      RET_CHECK(!dynamic_dim_index.has_value())
          << "Multiple dynamic dimensions are not supported.";
      dynamic_dim_index = i;
    }
  }
  return dynamic_dim_index;
}

absl::Status ResolveDynamicShape(CompiledModel& compiled_model,
                                 absl::string_view signature,
                                 absl::string_view tensor_name, int new_value) {
  LITERT_ASSIGN_OR_RETURN(
      const RankedTensorType ranked_tensor_type,
      compiled_model.GetInputTensorType(signature, tensor_name));
  auto dimensions = ranked_tensor_type.Layout().Dimensions();

  bool has_dynamic_dim = false;
  std::vector<int> new_shape;
  new_shape.reserve(dimensions.size());
  for (int i = 0; i < dimensions.size(); ++i) {
    if (dimensions[i] == kDynamicDimValue) {
      has_dynamic_dim = true;
      new_shape.push_back(new_value);
    } else {
      new_shape.push_back(dimensions[i]);
    }
  }

  if (has_dynamic_dim) {
    LITERT_RETURN_IF_ERROR(
        compiled_model.ResizeInputTensor(signature, tensor_name, new_shape));
  }

  return absl::OkStatus();
}

absl::StatusOr<TensorBuffer> ResizeTensorBuffer(Environment& env,
                                                TensorBuffer& tensor_buffer,
                                                int dynamic_dim_index,
                                                int num_entries_to_insert) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType& tensor_type,
                          tensor_buffer.TensorType());
  RET_CHECK(!tensor_type.Layout().HasStrides());
  auto dimensions = tensor_type.Layout().Dimensions();
  std::vector<int> new_dimensions;
  new_dimensions.reserve(dimensions.size());
  for (int i = 0; i < dimensions.size(); ++i) {
    if (i == dynamic_dim_index) {
      new_dimensions.push_back(dimensions[i] + num_entries_to_insert);
    } else {
      new_dimensions.push_back(dimensions[i]);
    }
  }

  LITERT_ASSIGN_OR_RETURN(TensorBufferType buffer_type,
                          tensor_buffer.BufferType());
  Layout new_layout(Dimensions(new_dimensions.begin(), new_dimensions.end()));
  auto new_out_type =
      RankedTensorType(tensor_type.ElementType(), std::move(new_layout));
  LITERT_ASSIGN_OR_RETURN(size_t new_size, new_out_type.Bytes());

  LITERT_ASSIGN_OR_RETURN(
      TensorBuffer new_tensor_buffer,
      TensorBuffer::CreateManaged(env, buffer_type, new_out_type, new_size));
  LITERT_RETURN_IF_ERROR(new_tensor_buffer.Clear());

  LITERT_ASSIGN_OR_RETURN(auto tensor_buffer_lock_and_addr,
                          TensorBufferScopedLock::Create(
                              tensor_buffer, TensorBuffer::LockMode::kRead));
  auto* tensor_buffer_ptr =
      static_cast<uint8_t*>(tensor_buffer_lock_and_addr.second);
  LITERT_ASSIGN_OR_RETURN(
      auto new_tensor_buffer_lock_and_addr,
      TensorBufferScopedLock::Create(new_tensor_buffer,
                                     TensorBuffer::LockMode::kWrite));
  auto* new_tensor_buffer_ptr =
      static_cast<uint8_t*>(new_tensor_buffer_lock_and_addr.second);
  std::optional<size_t> element_size = GetByteWidth(tensor_type.ElementType());
  RET_CHECK(element_size.has_value());

  ABSL_RETURN_IF_ERROR(ExpandBuffer(tensor_buffer_ptr, dimensions,
                                    new_tensor_buffer_ptr, new_dimensions,
                                    element_size.value()));

  return new_tensor_buffer;
}

absl::Status SelectAndCopyBuffer(TensorBuffer& dst, const TensorBuffer& src,
                                 int batch_index) {
  LITERT_ASSIGN_OR_RETURN(
      auto src_buffer_lock_and_addr,
      TensorBufferScopedLock::Create(src, TensorBuffer::LockMode::kRead));
  const char* src_buffer_ptr =
      static_cast<const char*>(src_buffer_lock_and_addr.second);

  LITERT_ASSIGN_OR_RETURN(
      auto dst_buffer_lock_and_addr,
      TensorBufferScopedLock::Create(dst, TensorBuffer::LockMode::kWrite));
  LITERT_ASSIGN_OR_RETURN(size_t dst_buffer_size, dst.PackedSize());
  char* dst_buffer_ptr =
      static_cast<char*>(const_cast<void*>(dst_buffer_lock_and_addr.second));
  // This copy is based on the assumption that the KV cache buffers are in the
  // layout of [batch * X, ...] or [1, batch * X, ...] where X could be 1 or
  // more and X doesn't make values interleaved across batches which is true
  // for the current LLM models of all backends.
  src_buffer_ptr += batch_index * dst_buffer_size;
  memcpy(dst_buffer_ptr, src_buffer_ptr, dst_buffer_size);
  return absl::OkStatus();
}

absl::Status BroadcastAndCopyBuffer(TensorBuffer& dst, int dst_batch_size,
                                    const TensorBuffer& src) {
  LITERT_ASSIGN_OR_RETURN(
      auto src_buffer_lock_and_addr,
      TensorBufferScopedLock::Create(src, TensorBuffer::LockMode::kRead));
  LITERT_ASSIGN_OR_RETURN(size_t src_buffer_size, src.PackedSize());
  const char* src_buffer_ptr =
      static_cast<const char*>(src_buffer_lock_and_addr.second);

  LITERT_ASSIGN_OR_RETURN(
      auto dst_buffer_lock_and_addr,
      TensorBufferScopedLock::Create(dst, TensorBuffer::LockMode::kWrite));
  char* dst_buffer_ptr =
      static_cast<char*>(const_cast<void*>(dst_buffer_lock_and_addr.second));

  for (int i = 0; i < dst_batch_size; ++i) {
    memcpy(dst_buffer_ptr, src_buffer_ptr, src_buffer_size);
    dst_buffer_ptr += src_buffer_size;
  }
  return absl::OkStatus();
}

bool IsLocalOrRecurrentStateBuffer(proto::StateBuffer::Type type) {
  switch (type) {
    case proto::StateBuffer::TYPE_LOCAL_KEY_CACHE:
    case proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE:
    case proto::StateBuffer::TYPE_LINEAR_ATTENTION:
      return true;
    case proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE:
    case proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE:
    case proto::StateBuffer::TYPE_UNSPECIFIED:
      return false;
    default:
      return false;
  }
}

}  // namespace

absl::StatusOr<std::unique_ptr<LitertState>> LitertState::Create(
    Environment& env, CompiledModel& compiled_model,
    absl::string_view signature_name,
    const proto::ExecutorMetadata* executor_metadata,
    AllocationPolicy allocation_policy, int batch_size,
    bool clear_kv_cache_before_prefill) {
  if (executor_metadata == nullptr) {
    return HeuristicBasedCreate(env, compiled_model, signature_name,
                                allocation_policy, batch_size,
                                clear_kv_cache_before_prefill);
  }

  return MetadataBasedCreate(env, compiled_model, signature_name,
                             *executor_metadata, allocation_policy, batch_size,
                             clear_kv_cache_before_prefill);
}

absl::Status LitertState::SelectAndCopyFrom(StateInterface& other,
                                            int batch_index) {
  auto other_litert = dynamic_cast<LitertState*>(&other);
  RET_CHECK(other_litert != nullptr) << "Only support LitertState.";
  RET_CHECK(!bank_2_state_buffers_.has_value());
  RET_CHECK(!other_litert->bank_2_state_buffers_.has_value());
  RET_CHECK_GT(other_litert->batch_size_, batch_size_);
  RET_CHECK_LT(batch_index, other_litert->batch_size_);
  RET_CHECK_EQ(num_entries_, other_litert->num_entries_);

  for (auto& [input_name, state_buffer] : bank_1_state_buffers_) {
    auto it = other_litert->bank_1_state_buffers_.find(input_name);
    RET_CHECK(it != other_litert->bank_1_state_buffers_.end());
    ABSL_RETURN_IF_ERROR(SelectAndCopyBuffer(state_buffer.buffer,
                                             it->second.buffer, batch_index));
  }
  return absl::OkStatus();
}

absl::Status LitertState::BroadcastAndCopyFrom(StateInterface& other) {
  auto other_litert = dynamic_cast<LitertState*>(&other);
  RET_CHECK(other_litert != nullptr) << "Only support LitertState.";
  RET_CHECK(!bank_2_state_buffers_.has_value());
  RET_CHECK(!other_litert->bank_2_state_buffers_.has_value());
  RET_CHECK_EQ(other_litert->batch_size_, 1);
  RET_CHECK_GT(batch_size_, other_litert->batch_size_);
  RET_CHECK_EQ(num_entries_, other_litert->num_entries_);

  for (auto& [input_name, state_buffer] : bank_1_state_buffers_) {
    auto it = other_litert->bank_1_state_buffers_.find(input_name);
    RET_CHECK(it != other_litert->bank_1_state_buffers_.end());
    ABSL_RETURN_IF_ERROR(BroadcastAndCopyBuffer(
        state_buffer.buffer, batch_size_, it->second.buffer));
  }

  return absl::OkStatus();
}

const absl::flat_hash_map<std::string, LitertState::StateBuffer>&
LitertState::ActiveInputBank() const {
  return (bank_2_state_buffers_.has_value() && !bank_1_is_input_)
             ? *bank_2_state_buffers_
             : bank_1_state_buffers_;
}

absl::flat_hash_map<std::string, LitertState::StateBuffer>&
LitertState::ActiveInputBank() {
  return (bank_2_state_buffers_.has_value() && !bank_1_is_input_)
             ? *bank_2_state_buffers_
             : bank_1_state_buffers_;
}

bool LitertState::ShouldSnapshotToHostMemory(TensorBufferType buffer_type) {
  switch (buffer_type) {
    case TensorBufferType::kAhwb:
    case TensorBufferType::kIon:
    case TensorBufferType::kDmaBuf:
    case TensorBufferType::kFastRpc:
      return true;
    default:
      return false;
  }
}

absl::StatusOr<std::unique_ptr<LitertState>> LitertState::CloneInternal(
    bool force_host_memory) const {
  auto clone_state_buffer =
      [this, force_host_memory](
          const StateBuffer& state_buffer) -> absl::StatusOr<StateBuffer> {
    LITERT_ASSIGN_OR_RETURN(TensorBufferType buffer_type,
                            state_buffer.buffer.BufferType());
    const bool to_host =
        force_host_memory || ShouldSnapshotToHostMemory(buffer_type);
    ABSL_ASSIGN_OR_RETURN(
        TensorBuffer buf_copy,
        to_host ? CopyTensorBufferToHostMemory(env_, state_buffer.buffer)
                : CopyTensorBuffer(env_, state_buffer.buffer));
    return StateBuffer{
        .buffer = std::move(buf_copy),
        .type = state_buffer.type,
        .dynamic_dim = state_buffer.dynamic_dim,
    };
  };

  absl::flat_hash_map<std::string, StateBuffer> bank_1_state_buffers;
  for (const auto& [name, state_buffer] : bank_1_state_buffers_) {
    ABSL_ASSIGN_OR_RETURN(StateBuffer cloned, clone_state_buffer(state_buffer));
    bank_1_state_buffers.insert_or_assign(name, std::move(cloned));
  }

  std::optional<absl::flat_hash_map<std::string, StateBuffer>>
      bank_2_state_buffers;
  if (bank_2_state_buffers_.has_value()) {
    auto& map = bank_2_state_buffers.emplace();
    for (const auto& [name, state_buffer] : *bank_2_state_buffers_) {
      ABSL_ASSIGN_OR_RETURN(StateBuffer cloned,
                            clone_state_buffer(state_buffer));
      map.insert_or_assign(name, std::move(cloned));
    }
  }

  auto copy = absl::WrapUnique(new LitertState(
      batch_size_, num_entries_, env_, std::move(bank_1_state_buffers),
      std::move(bank_2_state_buffers), allocation_policy_));
  copy->bank_1_is_input_ = bank_1_is_input_;
  copy->verified_gpu_inplace_signatures_ = verified_gpu_inplace_signatures_;

  return copy;
}

absl::StatusOr<std::unique_ptr<StateInterface>> LitertState::DeepCopy() const {
  return CloneInternal();
}

absl::StatusOr<std::unique_ptr<StateInterface>>
LitertState::CopyLocalOrRecurrentState() const {
  absl::flat_hash_map<std::string, StateBuffer>
      local_or_recurrent_state_buffers;
  for (const auto& [name, state_buffer] : ActiveInputBank()) {
    if (!IsLocalOrRecurrentStateBuffer(state_buffer.type)) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(TensorBufferType buffer_type,
                            state_buffer.buffer.BufferType());
    const bool to_host = ShouldSnapshotToHostMemory(buffer_type);
    ABSL_ASSIGN_OR_RETURN(
        TensorBuffer buf_copy,
        to_host ? CopyTensorBufferToHostMemory(env_, state_buffer.buffer)
                : CopyTensorBuffer(env_, state_buffer.buffer));
    local_or_recurrent_state_buffers.insert_or_assign(
        name, StateBuffer{
                  .buffer = std::move(buf_copy),
                  .type = state_buffer.type,
                  .dynamic_dim = state_buffer.dynamic_dim,
              });
  }

  auto copy = absl::WrapUnique(new LitertState(
      batch_size_, num_entries_, env_,
      std::move(local_or_recurrent_state_buffers),
      /*bank_2_state_buffers=*/std::nullopt, allocation_policy_));
  copy->bank_1_is_input_ = true;
  copy->verified_gpu_inplace_signatures_ = verified_gpu_inplace_signatures_;
  return copy;
}

absl::Status LitertState::RestoreLocalOrRecurrentState(StateInterface& other) {
  auto* other_litert = dynamic_cast<LitertState*>(&other);
  RET_CHECK(other_litert != nullptr) << "Only support LitertState.";
  if (this == other_litert) {
    return absl::OkStatus();
  }
  RET_CHECK(allocation_policy_ == other_litert->allocation_policy_)
      << "Allocation policy mismatch.";
  RET_CHECK_EQ(batch_size_, other_litert->batch_size_);

  auto& dst_bank = ActiveInputBank();
  auto& src_bank = other_litert->ActiveInputBank();

  for (const auto& [name, _] : src_bank) {
    RET_CHECK(dst_bank.contains(name)) << "Missing state buffer: " << name;
  }

  for (auto& [name, src_state_buffer] : src_bank) {
    auto it = dst_bank.find(name);
    LITERT_ASSIGN_OR_RETURN(TensorBufferType dst_buffer_type,
                            it->second.buffer.BufferType());
    LITERT_ASSIGN_OR_RETURN(TensorBufferType src_buffer_type,
                            src_state_buffer.buffer.BufferType());
    if (dst_buffer_type == TensorBufferType::kHostMemory &&
        src_buffer_type == TensorBufferType::kHostMemory) {
      LITERT_ASSIGN_OR_RETURN(const auto dst_type,
                              it->second.buffer.TensorType());
      LITERT_ASSIGN_OR_RETURN(const auto src_type,
                              src_state_buffer.buffer.TensorType());
      LITERT_ASSIGN_OR_RETURN(const size_t dst_size, it->second.buffer.Size());
      LITERT_ASSIGN_OR_RETURN(const size_t src_size,
                              src_state_buffer.buffer.Size());
      if (dst_type == src_type && dst_size == src_size) {
        it->second.buffer = std::move(src_state_buffer.buffer);
        continue;
      }
    }
    // Restore hardware (GPU/NPU) state buffers in place so live device buffer
    // handles stay intact (GPU accelerators prepare command buffers bound to
    // the live handles via `SetNumStepsOfCommandBufferPreparations()`, and NPU
    // delegates bind hardware buffers directly). When both buffers are on the
    // same supported GPU backend (e.g. WebGPU), `CopyTensorBufferContents`
    // performs a device-to-device copy without staging through host memory.
    ABSL_RETURN_IF_ERROR(CopyTensorBufferContents(env_, it->second.buffer,
                                                  src_state_buffer.buffer));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<LitertState>>
LitertState::DeepCopyToHostMemoryForTesting() const {
  return CloneInternal(/*force_host_memory=*/true);
}

bool LitertState::IsHostMemory() const {
  auto is_host = [](const StateBuffer& state_buffer) {
    auto buffer_type = state_buffer.buffer.BufferType();
    return buffer_type && *buffer_type == TensorBufferType::kHostMemory;
  };
  for (const auto& [_, state_buffer] : bank_1_state_buffers_) {
    if (!is_host(state_buffer)) return false;
  }
  if (bank_2_state_buffers_.has_value()) {
    for (const auto& [_, state_buffer] : *bank_2_state_buffers_) {
      if (!is_host(state_buffer)) return false;
    }
  }
  return true;
}

bool LitertState::CanCopyContentsFrom(const LitertState& other) const {
  if (allocation_policy_ != other.allocation_policy_ ||
      batch_size_ != other.batch_size_ || num_entries_ != other.num_entries_ ||
      bank_2_state_buffers_.has_value() !=
          other.bank_2_state_buffers_.has_value() ||
      bank_1_state_buffers_.size() != other.bank_1_state_buffers_.size()) {
    return false;
  }
  for (const auto& [name, _] : bank_1_state_buffers_) {
    if (!other.bank_1_state_buffers_.contains(name)) {
      return false;
    }
  }
  return true;
}

absl::Status LitertState::CopyBankContents(
    const Environment& env, absl::flat_hash_map<std::string, StateBuffer>& dst,
    const absl::flat_hash_map<std::string, StateBuffer>& src) {
  RET_CHECK_EQ(dst.size(), src.size());
  for (auto& [name, state_buffer] : dst) {
    const auto it = src.find(name);
    RET_CHECK(it != src.end()) << "Missing state buffer: " << name;
    ABSL_RETURN_IF_ERROR(
        CopyTensorBufferContents(env, state_buffer.buffer, it->second.buffer));
  }
  return absl::OkStatus();
}

absl::Status LitertState::CopyContentsFrom(const LitertState& other) {
  if (this == &other) {
    return absl::OkStatus();
  }
  RET_CHECK(allocation_policy_ == other.allocation_policy_)
      << "Allocation policy mismatch.";
  RET_CHECK_EQ(batch_size_, other.batch_size_);
  RET_CHECK_EQ(num_entries_, other.num_entries_);
  RET_CHECK_EQ(bank_2_state_buffers_.has_value(),
               other.bank_2_state_buffers_.has_value());

  // Only the active input bank needs to be copied: for kPingPong, the inactive
  // bank is overwritten as `output_buffers` by the next run, and leaving
  // `bank_1_is_input_` untouched keeps this state's bank parity so subsequent
  // runs bind the same buffers as before.
  return CopyBankContents(env_, ActiveInputBank(), other.ActiveInputBank());
}

bool LitertState::Contains(absl::string_view tensor_name) const {
  return bank_1_state_buffers_.contains(tensor_name);
}

absl::Status LitertState::Clear() {
  for (auto& [_, state_buffer] : bank_1_state_buffers_) {
    LITERT_RETURN_IF_ERROR(state_buffer.buffer.Clear());
  }
  if (bank_2_state_buffers_.has_value()) {
    for (auto& [_, state_buffer] : *bank_2_state_buffers_) {
      LITERT_RETURN_IF_ERROR(state_buffer.buffer.Clear());
    }
  }
  return absl::OkStatus();
}

absl::Status LitertState::Reset() {
  // Only recurrent (linear/conv attention) state buffers need zeroing for a new
  // sequence; global and local sliding-window KV caches are masked by position
  // from step 0. For kPingPong, only the active input bank is read next.
  for (auto& [_, state_buffer] : ActiveInputBank()) {
    switch (state_buffer.type) {
      case proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE:
      case proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE:
      case proto::StateBuffer::TYPE_LOCAL_KEY_CACHE:
      case proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE:
      case proto::StateBuffer::TYPE_UNSPECIFIED:
        break;
      case proto::StateBuffer::TYPE_LINEAR_ATTENTION:
      default:
        LITERT_RETURN_IF_ERROR(state_buffer.buffer.Clear());
        break;
    }
  }
  return absl::OkStatus();
}

bool LitertState::IsRewindable() const {
  for (const auto& [name, state_buffer] : bank_1_state_buffers_) {
    if (IsLocalOrRecurrentStateBuffer(state_buffer.type)) {
      return false;
    }
  }
  return true;
}

absl::Status LitertState::Resize(CompiledModel& compiled_model,
                                 absl::string_view signature_name,
                                 int num_entries) {
  RET_CHECK(!bank_2_state_buffers_.has_value())
          .SetCode(absl::StatusCode::kInvalidArgument)
      << "Out of place KV cache cannot be resized.";

  bool has_dynamic = false;
  for (const auto& [input_name, state_buffer] : bank_1_state_buffers_) {
    if (state_buffer.dynamic_dim.has_value()) {
      has_dynamic = true;
      break;
    }
  }
  if (!has_dynamic) {
    return absl::InvalidArgumentError(
        "KV cache is not dynamic and cannot be resized.");
  }

  int entries_to_add = num_entries - num_entries_;
  if (entries_to_add <= 0) {
    return absl::OkStatus();
  }

  for (const auto& [input_name, state_buffer] : bank_1_state_buffers_) {
    if (state_buffer.dynamic_dim.has_value()) {
      ABSL_RETURN_IF_ERROR(ResolveDynamicShape(compiled_model, signature_name,
                                               input_name, num_entries));
    }
  }

  for (auto& [input_name, state_buffer] : bank_1_state_buffers_) {
    if (state_buffer.dynamic_dim.has_value()) {
      LITERT_ASSIGN_OR_RETURN(
          state_buffer.buffer,
          ResizeTensorBuffer(env_, state_buffer.buffer,
                             state_buffer.dynamic_dim.value(), entries_to_add));
    }
  }
  num_entries_ = num_entries;
  return absl::OkStatus();
}

absl::StatusOr<LitertState::StateBuffers> LitertState::GetStateBuffers(
    CompiledModel& compiled_model, absl::string_view signature_name) {
  LITERT_RETURN_IF_ERROR(SyncShapes(compiled_model, signature_name));
  // The run reads the bank that holds the state. With two banks it writes the
  // other one, which CommitRun() then makes the bank that holds the state.
  const auto* input_bank = &ActiveInputBank();
  const auto* output_bank = input_bank;
  if (bank_2_state_buffers_.has_value()) {
    output_bank = bank_1_is_input_ ? &bank_2_state_buffers_.value()
                                   : &bank_1_state_buffers_;
  }

  StateBuffers buffers;
  const bool should_skip_inputs =
      allocation_policy_ == AllocationPolicy::kGpuOptimizedInplace;
  const bool should_verify_skipped_inputs =
      should_skip_inputs &&
      !verified_gpu_inplace_signatures_.contains(signature_name);
  const bool is_prefill = absl::StartsWith(signature_name, "prefill");

  for (const auto& [input_name, state_buffer] : *input_bank) {
    const bool is_local_kv_cache =
        state_buffer.type == proto::StateBuffer::TYPE_LOCAL_KEY_CACHE ||
        state_buffer.type == proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE;
    if (should_skip_inputs && (!is_prefill || !is_local_kv_cache)) {
      // For GPU optimized in place updates, we are required to pass the local
      // KV cache buffers as inputs too in the prefill stage (sliding-window /
      // ring-buffer local attention reads the existing local KV cache during
      // prefill rather than using an in-place cache_update op that drops the
      // input tensor).
      // Verify once per signature that any input state tensor skipped under
      // kGpuOptimizedInplace was dropped by an in-place composite op on the
      // GPU delegate (leaving its input buffer requirement as kHostMemory).
      if (should_verify_skipped_inputs) {
        auto input_reqs = compiled_model.GetInputBufferRequirements(
            signature_name, input_name);
        if (input_reqs.HasValue()) {
          LITERT_ASSIGN_OR_RETURN(auto supported_types,
                                  input_reqs->SupportedTypes());
          RET_CHECK(!supported_types.empty());
          RET_CHECK(supported_types[0] == TensorBufferType::kHostMemory)
              << "kGpuOptimizedInplace skipped binding input state tensor '"
              << input_name << "' for signature '" << signature_name
              << "', but the compiled model requires a device buffer (type "
              << static_cast<int>(supported_types[0])
              << "). Ensure in-place GPU composite ops are enabled.";
        } else {
          absl::Status status = ErrorStatusBuilder(std::move(input_reqs));
          RET_CHECK(absl::IsNotFound(status)) << status;
        }
      }
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(auto duplicated, state_buffer.buffer.Duplicate());
    buffers.input_buffers.insert_or_assign(input_name, std::move(duplicated));
  }
  if (should_verify_skipped_inputs) {
    verified_gpu_inplace_signatures_.insert(std::string(signature_name));
  }

  for (const auto& [input_name, state_buffer] : *output_bank) {
    LITERT_ASSIGN_OR_RETURN(auto duplicated, state_buffer.buffer.Duplicate());
    buffers.output_buffers.insert_or_assign(input_name, std::move(duplicated));
  }
  return buffers;
}

void LitertState::CommitRun() {
  if (bank_2_state_buffers_.has_value()) {
    bank_1_is_input_ = !bank_1_is_input_;
  }
}

absl::StatusOr<TensorBuffer> LitertState::GetCurrentBuffer(
    absl::string_view tensor_name) const {
  // The bank that the next run reads is the one that holds the state.
  const auto& bank = ActiveInputBank();
  const auto it = bank.find(tensor_name);
  if (it == bank.end()) {
    return absl::NotFoundError(
        absl::StrCat("The state has no tensor ", tensor_name, "."));
  }
  LITERT_ASSIGN_OR_RETURN(TensorBuffer buffer, it->second.buffer.Duplicate());
  return buffer;
}

absl::Status LitertState::SyncShapes(CompiledModel& compiled_model,
                                     absl::string_view signature_name) {
  for (const auto& [input_name, state_buffer] : bank_1_state_buffers_) {
    if (state_buffer.dynamic_dim.has_value()) {
      ABSL_RETURN_IF_ERROR(ResolveDynamicShape(compiled_model, signature_name,
                                               input_name, num_entries_));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<LitertState>> LitertState::HeuristicBasedCreate(
    Environment& env, CompiledModel& compiled_model,
    absl::string_view signature_name, AllocationPolicy allocation_policy,
    int batch_size, bool clear_kv_cache_before_prefill) {
  LITERT_ASSIGN_OR_RETURN(
      auto sig_input_names,
      compiled_model.GetSignatureInputNames(signature_name));
  LITERT_ASSIGN_OR_RETURN(
      auto sig_output_names,
      compiled_model.GetSignatureOutputNames(signature_name));

  std::string k_root_name;
  std::string v_root_name;
  ABSL_RETURN_IF_ERROR(GetKVCacheRootNames(sig_input_names, sig_output_names,
                                           k_root_name, v_root_name));

  std::vector<std::string> key_cache_input_names;
  std::vector<std::string> value_cache_input_names;
  std::vector<std::string> linear_attention_input_names;
  std::string mask_input_name;
  for (auto input_name : sig_input_names) {
    if (IsLinearAttentionStateName(input_name)) {
      linear_attention_input_names.push_back(std::string(input_name));
    } else {
      if (absl::StartsWith(input_name, k_root_name)) {
        key_cache_input_names.push_back(std::string(input_name));
      }
      if (absl::StartsWith(input_name, v_root_name)) {
        value_cache_input_names.push_back(std::string(input_name));
      }
    }
    if (absl::StrContains(input_name, "mask")) {
      mask_input_name = input_name;
    }
  }
  if (key_cache_input_names.empty() != value_cache_input_names.empty() ||
      (key_cache_input_names.empty() && linear_attention_input_names.empty())) {
    return absl::FailedPreconditionError("No KV cache inputs found.");
  }

  std::optional<int> k_dynamic_dim;
  std::optional<int> v_dynamic_dim;
  if (!key_cache_input_names.empty()) {
    ABSL_ASSIGN_OR_RETURN(k_dynamic_dim,
                          GetDynamicDimIndex(compiled_model, signature_name,
                                             key_cache_input_names[0]));
    ABSL_ASSIGN_OR_RETURN(v_dynamic_dim,
                          GetDynamicDimIndex(compiled_model, signature_name,
                                             value_cache_input_names[0]));
    RET_CHECK(k_dynamic_dim.has_value() == v_dynamic_dim.has_value());
  }

  auto create_and_init_buffer =
      [&](absl::string_view input_name, proto::StateBuffer::Type type,
          const std::optional<int>& dynamic_dim, bool is_output,
          bool clear_buffer) -> absl::StatusOr<StateBuffer> {
    if (dynamic_dim.has_value()) {
      ABSL_RETURN_IF_ERROR(ResolveDynamicShape(compiled_model, signature_name,
                                               input_name, /*new_value=*/1));
    }

    // LiteRT macros don't support trinary operators. Hence the following block.
    std::optional<TensorBuffer> buffer;
    if (is_output) {
      LITERT_ASSIGN_OR_RETURN(buffer, compiled_model.CreateOutputBuffer(
                                          signature_name, input_name));
    } else {
      LITERT_ASSIGN_OR_RETURN(
          buffer, compiled_model.CreateInputBuffer(signature_name, input_name));
    }

    if (clear_buffer) {
      LITERT_RETURN_IF_ERROR(buffer->Clear());
    }
    return StateBuffer{
        .buffer = std::move(buffer.value()),
        .type = type,
        .dynamic_dim = dynamic_dim,
    };
  };

  const bool is_gpu_optimized =
      allocation_policy == AllocationPolicy::kGpuOptimizedInplace;
  absl::flat_hash_map<std::string, StateBuffer> bank_1_state_buffers;

  for (const auto& input_name : key_cache_input_names) {
    LITERT_ASSIGN_OR_RETURN(
        StateBuffer state_buf,
        create_and_init_buffer(input_name, proto::StateBuffer::TYPE_UNSPECIFIED,
                               k_dynamic_dim, /*is_output=*/is_gpu_optimized,
                               /*clear_buffer=*/clear_kv_cache_before_prefill));
    bank_1_state_buffers.insert_or_assign(input_name, std::move(state_buf));
  }
  for (const auto& input_name : value_cache_input_names) {
    LITERT_ASSIGN_OR_RETURN(
        StateBuffer state_buf,
        create_and_init_buffer(input_name, proto::StateBuffer::TYPE_UNSPECIFIED,
                               v_dynamic_dim, /*is_output=*/is_gpu_optimized,
                               /*clear_buffer=*/clear_kv_cache_before_prefill));
    bank_1_state_buffers.insert_or_assign(input_name, std::move(state_buf));
  }
  for (const auto& input_name : linear_attention_input_names) {
    LITERT_ASSIGN_OR_RETURN(
        StateBuffer state_buf,
        create_and_init_buffer(input_name,
                               proto::StateBuffer::TYPE_LINEAR_ATTENTION,
                               /*dynamic_dim=*/std::nullopt,
                               /*is_output=*/is_gpu_optimized,
                               /*clear_buffer=*/clear_kv_cache_before_prefill));
    bank_1_state_buffers.insert_or_assign(input_name, std::move(state_buf));
  }

  std::optional<absl::flat_hash_map<std::string, StateBuffer>>
      bank_2_state_buffers;
  if (allocation_policy == AllocationPolicy::kPingPong) {
    auto& bank_2 = bank_2_state_buffers.emplace();
    for (const auto& [input_name, bank_1_buf] : bank_1_state_buffers) {
      LITERT_ASSIGN_OR_RETURN(
          StateBuffer bank_2_buf,
          create_and_init_buffer(input_name, bank_1_buf.type,
                                 /*dynamic_dim=*/std::nullopt,
                                 /*is_output=*/true,
                                 /*clear_buffer=*/false));
      LITERT_ASSIGN_OR_RETURN(auto in_buf_type, bank_1_buf.buffer.BufferType());
      LITERT_ASSIGN_OR_RETURN(auto out_buf_type,
                              bank_2_buf.buffer.BufferType());
      RET_CHECK(in_buf_type == out_buf_type)
          << "AllocationPolicy::kPingPong requires matching input and output "
             "buffer types for state tensor '"
          << input_name << "', but got " << static_cast<int>(in_buf_type)
          << " vs " << static_cast<int>(out_buf_type)
          << ". In-place GPU composite ops cannot be used with kPingPong.";
      bank_2.insert_or_assign(input_name, std::move(bank_2_buf));
    }
  }

  int context_size = 1;
  const bool is_dynamic_kv_cache = k_dynamic_dim.has_value();
  if (!is_dynamic_kv_cache) {
    if (!mask_input_name.empty()) {
      // Mask is our best bet for inferring context size. Key and value tensors
      // have different layouts and as such cannot be used directly.
      LITERT_ASSIGN_OR_RETURN(
          const RankedTensorType mask_tensor_type,
          compiled_model.GetInputTensorType(signature_name, mask_input_name));
      auto dims = mask_tensor_type.Layout().Dimensions();
      // Expect [1, 1, Sequence, KV Length]
      RET_CHECK_EQ(dims.size(), 4);
      context_size = dims[3];
    } else if (!key_cache_input_names.empty()) {
      // Fallback: get capacity from key cache tensor layout.
      // Usually key cache layout is [batch, num_heads, sequence_length,
      // head_dim]
      LITERT_ASSIGN_OR_RETURN(const RankedTensorType k_tensor_type,
                              compiled_model.GetInputTensorType(
                                  signature_name, key_cache_input_names[0]));
      auto dims = k_tensor_type.Layout().Dimensions();
      RET_CHECK_GE(dims.size(), 3);
      context_size = dims[2];
    } else {
      context_size = std::numeric_limits<int>::max();
    }
  }

  return absl::WrapUnique(new LitertState(
      batch_size, context_size, env, std::move(bank_1_state_buffers),
      std::move(bank_2_state_buffers), allocation_policy));
}

absl::StatusOr<std::unique_ptr<LitertState>> LitertState::MetadataBasedCreate(
    Environment& env, CompiledModel& compiled_model,
    absl::string_view signature_name,
    const proto::ExecutorMetadata& executor_metadata,
    AllocationPolicy allocation_policy, int batch_size,
    bool clear_kv_cache_before_prefill) {
  struct StateBufferMeta {
    std::string name;
    proto::StateBuffer::Type type;
    std::optional<int> dynamic_dim;
    bool is_global;
  };

  std::vector<StateBufferMeta> state_buffer_metas;
  std::optional<int> max_supported_sequence_size;

  for (const auto& state_buffer :
       executor_metadata.llm_executor_metadata().state_buffers()) {
    std::vector<absl::string_view> names;
    if (!state_buffer.prefill_input_name().empty()) {
      names.push_back(state_buffer.prefill_input_name());
    }
    if (!state_buffer.prefill_output_name().empty()) {
      names.push_back(state_buffer.prefill_output_name());
    }
    if (!state_buffer.decode_input_name().empty()) {
      names.push_back(state_buffer.decode_input_name());
    }
    if (!state_buffer.decode_output_name().empty()) {
      names.push_back(state_buffer.decode_output_name());
    }
    for (size_t i = 1; i < names.size(); ++i) {
      RET_CHECK_EQ(names[0], names[i])
          << "Current implementation requires all state names in StateBuffer"
             " to be the same: "
          << names[0] << " vs " << names[i];
    }

    RET_CHECK(!names.empty()) << "At least one state name must be defined";
    std::string input_name = std::string(names[0]);

    bool is_global = false;
    switch (state_buffer.type()) {
      case proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE:
      case proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE:
        is_global = true;
        break;
      case proto::StateBuffer::TYPE_LOCAL_KEY_CACHE:
      case proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE:
      case proto::StateBuffer::TYPE_LINEAR_ATTENTION:
        break;
      default:
        return absl::InvalidArgumentError(absl::StrCat(
            "Unsupported state buffer type: ", state_buffer.type()));
    }

    LITERT_ASSIGN_OR_RETURN(
        const RankedTensorType ranked_tensor_type,
        compiled_model.GetInputTensorType(signature_name, input_name));
    auto dimensions = ranked_tensor_type.Layout().Dimensions();

    std::optional<int> dynamic_dim;
    if (state_buffer.has_sequence_axis()) {
      int axis = state_buffer.sequence_axis();
      RET_CHECK_GE(axis, 0);
      RET_CHECK_LT(axis, dimensions.size());
      if (dimensions[axis] == kDynamicDimValue) {
        dynamic_dim = axis;
      } else if (is_global) {
        int seq_size = dimensions[axis];
        if (max_supported_sequence_size.has_value()) {
          max_supported_sequence_size =
              std::min(*max_supported_sequence_size, seq_size);
        } else {
          max_supported_sequence_size = seq_size;
        }
      }
    } else {
      RET_CHECK(state_buffer.type() ==
                proto::StateBuffer::TYPE_LINEAR_ATTENTION)
          << "Sequence axis must be defined for state buffers in the current "
             "implementation.";
    }

    state_buffer_metas.push_back(StateBufferMeta{
        .name = std::move(input_name),
        .type = state_buffer.type(),
        .dynamic_dim = dynamic_dim,
        .is_global = is_global,
    });
  }

  if (state_buffer_metas.empty()) {
    return absl::InvalidArgumentError(
        "No state buffers found for the current signature");
  }

  auto create_and_init_buffer =
      [&](absl::string_view input_name, proto::StateBuffer::Type type,
          const std::optional<int>& dynamic_dim, bool is_output,
          bool clear_buffer) -> absl::StatusOr<StateBuffer> {
    if (dynamic_dim.has_value()) {
      ABSL_RETURN_IF_ERROR(ResolveDynamicShape(compiled_model, signature_name,
                                               input_name, /*new_value=*/1));
    }

    // LiteRT macros don't support trinary operators. Hence the following block.
    std::optional<TensorBuffer> buffer;
    if (is_output) {
      LITERT_ASSIGN_OR_RETURN(buffer, compiled_model.CreateOutputBuffer(
                                          signature_name, input_name));
    } else {
      LITERT_ASSIGN_OR_RETURN(
          buffer, compiled_model.CreateInputBuffer(signature_name, input_name));
    }
    if (clear_buffer) {
      LITERT_RETURN_IF_ERROR(buffer->Clear());
    }
    return StateBuffer{
        .buffer = std::move(buffer.value()),
        .type = type,
        .dynamic_dim = dynamic_dim,
    };
  };

  const bool is_gpu_optimized =
      allocation_policy == AllocationPolicy::kGpuOptimizedInplace;
  absl::flat_hash_map<std::string, StateBuffer> bank_1_state_buffers;
  for (const auto& meta : state_buffer_metas) {
    LITERT_ASSIGN_OR_RETURN(
        StateBuffer state_buf,
        create_and_init_buffer(meta.name, meta.type, meta.dynamic_dim,
                               /*is_output=*/is_gpu_optimized,
                               /*clear_buffer=*/clear_kv_cache_before_prefill));
    bank_1_state_buffers.insert_or_assign(meta.name, std::move(state_buf));
  }

  std::optional<absl::flat_hash_map<std::string, StateBuffer>>
      bank_2_state_buffers;
  if (allocation_policy == AllocationPolicy::kPingPong) {
    auto& bank_2 = bank_2_state_buffers.emplace();
    for (const auto& meta : state_buffer_metas) {
      LITERT_ASSIGN_OR_RETURN(
          StateBuffer bank_2_buf,
          create_and_init_buffer(meta.name, meta.type,
                                 /*dynamic_dim=*/std::nullopt,
                                 /*is_output=*/true,
                                 /*clear_buffer=*/false));
      LITERT_ASSIGN_OR_RETURN(
          auto in_buf_type,
          bank_1_state_buffers.at(meta.name).buffer.BufferType());
      LITERT_ASSIGN_OR_RETURN(auto out_buf_type,
                              bank_2_buf.buffer.BufferType());
      RET_CHECK(in_buf_type == out_buf_type)
          << "AllocationPolicy::kPingPong requires matching input and output "
             "buffer types for state tensor '"
          << meta.name << "', but got " << static_cast<int>(in_buf_type)
          << " vs " << static_cast<int>(out_buf_type)
          << ". In-place GPU composite ops cannot be used with kPingPong.";
      bank_2.insert_or_assign(meta.name, std::move(bank_2_buf));
    }
  }

  int context_size = 1;
  bool is_dynamic = false;
  for (const auto& meta : state_buffer_metas) {
    if (meta.dynamic_dim.has_value()) {
      is_dynamic = true;
      break;
    }
  }
  if (!is_dynamic) {
    if (max_supported_sequence_size.has_value()) {
      context_size = *max_supported_sequence_size;
    } else {
      context_size = std::numeric_limits<int>::max();
    }
  }

  return absl::WrapUnique(new LitertState(
      batch_size, context_size, env, std::move(bank_1_state_buffers),
      std::move(bank_2_state_buffers), allocation_policy));
}

}  // namespace litert::lm
