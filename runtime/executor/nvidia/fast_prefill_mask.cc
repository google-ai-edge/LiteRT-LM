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

#include "runtime/executor/nvidia/fast_prefill_mask.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/nvidia/executor_internals.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/util/status_macros.h"

namespace litert::lm::nvidia {
namespace {

static_assert(sizeof(bool) == 1, "A BOOL mask has one byte for each element.");

// The signatures of the base model that prefill: `prefill_<length>`.
constexpr absl::string_view kPrefillSignaturePrefix = "prefill";

// More characters than a standard library keeps inside a string object: a
// string with room for them has its characters on the heap.
constexpr size_t kRoleCapacity = 64;

absl::string_view NameOf(ElementType type) {
  switch (type) {
    case ElementType::Bool:
      return "BOOL";
    case ElementType::Float32:
      return "FLOAT32";
    case ElementType::Float16:
      return "FLOAT16";
    default:
      return "of another type";
  }
}

// The rows of a prefill call with the positions `positions`: the stock
// executor writes the steps of its rows, one after the other from the first
// one, and zeros after them.
absl::Status ReadRows(TensorBuffer& positions, int& start, int& num_rows) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType type, positions.TensorType());
  LITERT_ASSIGN_OR_RETURN(const size_t size, positions.PackedSize());
  if (type.ElementType() != ElementType::Int32 || size < sizeof(int32_t)) {
    return absl::InternalError("The positions of a prefill are not INT32.");
  }
  LITERT_ASSIGN_OR_RETURN(
      auto lock_and_address,
      TensorBufferScopedLock::Create(positions, TensorBuffer::LockMode::kRead));
  const auto* steps = static_cast<const int32_t*>(lock_and_address.second);
  const int num_steps = static_cast<int>(size / sizeof(int32_t));
  start = steps[0];
  num_rows = 1;
  while (num_rows < num_steps &&
         int64_t{steps[num_rows]} == int64_t{start} + num_rows) {
    ++num_rows;
  }
  return absl::OkStatus();
}

// What `FastPrefillMask` needs of `executor`, or why the stock executor keeps
// filling its masks.
absl::Status ConfigOf(LlmLiteRtCompiledModelExecutorBase& executor,
                      FastPrefillMask::Config& config) {
  if (dynamic_cast<LlmLiteRtCompiledModelExecutorStatic*>(&executor) ==
      nullptr) {
    return absl::FailedPreconditionError(
        "the executor is not the one of models of static shapes");
  }
  ModelSignatures& signatures =
      ExecutorInternals::mutable_prefill_signatures(executor);
  if (!signatures.input_attn_mask.has_value()) {
    return absl::FailedPreconditionError(
        "the prefill signatures have no mask input");
  }
  const std::string& name = *signatures.input_attn_mask;
  const LlmExecutorSettings& settings =
      ExecutorInternals::executor_settings(executor);
  if (settings.GetBackend() == Backend::GPU) {
    return absl::FailedPreconditionError(
        "on the GPU backend the stock executor may leave the mask to the "
        "graph");
  }
  const AttentionMaskParams params =
      GetAttentionMaskParams(ExecutorInternals::executor_metadata(executor));
  if (params.global_type != proto::ATTENTION_MASK_TYPE_CAUSAL) {
    return absl::FailedPreconditionError(
        absl::StrCat("the mask input \"", name, "\" is not causal"));
  }
  if (signatures.input_attn_mask_local.has_value() &&
      params.local_type == proto::ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL) {
    return absl::FailedPreconditionError(absl::StrCat(
        "the local mask input \"", *signatures.input_attn_mask_local,
        "\" depends on the tokens"));
  }
  // The prefill signatures that the stock executor may run, as it lists them.
  CompiledModel& model = ExecutorInternals::compiled_model(executor);
  const auto prefill_signatures = GetPrefillRunnerSetFromModel(
      model, kPrefillSignaturePrefix, signatures.input_positions,
      settings.GetSelectedSignatures());
  if (!prefill_signatures.ok() || prefill_signatures->empty()) {
    return absl::FailedPreconditionError(
        "its prefill signatures cannot be listed");
  }
  for (const auto& [length, signature] : *prefill_signatures) {
    const auto type = model.GetInputTensorType(signature, name);
    if (!type.HasValue()) {
      return absl::FailedPreconditionError(
          absl::StrCat("a prefill signature has no mask input \"", name, "\""));
    }
    if (const absl::Status supported = CausalMaskFill::Supports(*type);
        !supported.ok()) {
      return absl::FailedPreconditionError(
          absl::StrCat("the mask input \"", name, "\" ", supported.message()));
    }
    config.signatures.push_back(signature);
  }
  config.role = &signatures.input_attn_mask;
  config.positions_name = signatures.input_positions;
  config.local_name = signatures.input_attn_mask_local;
  config.local_type = params.local_type;
  config.sliding_window_size = params.sliding_window_size;
  config.use_fp16_precision = ExecutorInternals::use_fp16_precision(executor);
  return absl::OkStatus();
}

}  // namespace

absl::Status CausalMaskFill::Supports(const RankedTensorType& type) {
  if (type.ElementType() != ElementType::Bool) {
    return absl::FailedPreconditionError(
        absl::StrCat("is ", NameOf(type.ElementType()), ", not BOOL"));
  }
  const auto dimensions = type.Layout().Dimensions();
  if (dimensions.size() != 4 || dimensions[0] != 1 || dimensions[1] != 1) {
    return absl::FailedPreconditionError(
        "is not of the shape [1, 1, rows, columns]");
  }
  if (dimensions[2] < 1 || dimensions[3] < 1) {
    return absl::FailedPreconditionError("has a dynamic shape");
  }
  return absl::OkStatus();
}

bool CausalMaskFill::Holds(const uint8_t* bytes, int rows, int columns) const {
  if (address_ == nullptr || address_ != bytes || columns_ != columns ||
      ones_.size() != static_cast<size_t>(rows)) {
    return false;
  }
  for (int row = 0; row < rows; ++row) {
    const uint8_t* row_bytes = bytes + static_cast<size_t>(row) * columns;
    const int32_t ones = ones_[row];
    if ((ones > 0 && row_bytes[ones - 1] != 1) ||
        (ones < columns && row_bytes[ones] != 0)) {
      return false;
    }
  }
  return true;
}

absl::Status CausalMaskFill::Fill(TensorBuffer& mask, int start, int num_rows) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType type, mask.TensorType());
  if (const absl::Status supported = Supports(type); !supported.ok()) {
    return absl::InvalidArgumentError(
        absl::StrCat("The mask ", supported.message(), "."));
  }
  const auto dimensions = type.Layout().Dimensions();
  const int rows = dimensions[2];
  const int columns = dimensions[3];
  if (start < 0 || num_rows < 0 || num_rows > rows ||
      start > columns - num_rows) {
    return absl::InvalidArgumentError(
        absl::StrCat("The mask has no room for ", num_rows,
                     " rows from the step ", start, "."));
  }
  const void* address = nullptr;
  {
    // As the stock fill locks the mask, so that whoever reads it later is
    // told of a write in the same way. The bytes that `Holds()` reads are
    // those of the host memory that the last call wrote; if the buffer is of
    // a kind that gives other memory, they are not what was left there, and
    // the whole mask is written.
    LITERT_ASSIGN_OR_RETURN(
        auto lock_and_address,
        TensorBufferScopedLock::Create(mask, TensorBuffer::LockMode::kWrite));
    auto* bytes = static_cast<uint8_t*>(lock_and_address.second);
    address = bytes;
    if (Holds(bytes, rows, columns)) {
      for (int row = 0; row < rows; ++row) {
        const int32_t ones = row < num_rows ? start + row + 1 : 0;
        int32_t& held = ones_[row];
        uint8_t* row_bytes = bytes + static_cast<size_t>(row) * columns;
        if (ones > held) {
          std::memset(row_bytes + held, 1, ones - held);
        } else if (ones < held) {
          std::memset(row_bytes + ones, 0, held - ones);
        }
        held = ones;
      }
      return absl::OkStatus();
    }
  }
  address_ = nullptr;
  ABSL_RETURN_IF_ERROR(
      InitializeAndFillAttentionMask(mask, /*is_f16=*/false, start, num_rows,
                                     proto::ATTENTION_MASK_TYPE_CAUSAL));
  ++num_whole_fills_;
  address_ = address;
  columns_ = columns;
  ones_.assign(rows, 0);
  for (int row = 0; row < num_rows; ++row) {
    ones_[row] = start + row + 1;
  }
  return absl::OkStatus();
}

std::unique_ptr<FastPrefillMask> FastPrefillMask::Create(
    LlmLiteRtCompiledModelExecutorBase& executor) {
  Config config;
  absl::Status status = ConfigOf(executor, config);
  std::unique_ptr<FastPrefillMask> mask;
  if (status.ok()) {
    const size_t num_signatures = config.signatures.size();
    const std::string name = **config.role;
    mask = Create(std::move(config));
    if (mask != nullptr) {
      ABSL_LOG(INFO) << "NVIDIA fast prefill mask: the mask input \"" << name
                     << "\" (BOOL, causal) is filled by the stock executor "
                        "until it has made the buffers of its "
                     << num_signatures
                     << " prefill signature(s), and from then on by the "
                        "incremental fill.";
      return mask;
    }
    status = absl::FailedPreconditionError(
        "this standard library moves the characters of a string that it "
        "moves");
  }
  ABSL_LOG(INFO) << "NVIDIA fast prefill mask: the masks of the prefill "
                    "signatures are filled by the stock executor: "
                 << status.message() << ".";
  ABSL_LOG(WARNING) << "NVIDIA fast prefill mask: the stock executor keeps "
                       "filling its masks: "
                    << status.message();
  return nullptr;
}

std::unique_ptr<FastPrefillMask> FastPrefillMask::Create(Config config) {
  if (config.role == nullptr || !config.role->has_value()) {
    return nullptr;
  }
  std::optional<std::string>& role = *config.role;
  role->reserve(kRoleCapacity);
  const char* const characters = role->data();
  // A move out of the stock executor and one back, as `TakeRole()` and
  // `GiveRoleBack()` do them.
  std::optional<std::string> taken;
  taken.emplace(std::move(*role));
  const bool kept = taken->data() == characters;
  role.emplace(std::move(*taken));
  if (!kept || role->data() != characters) {
    return nullptr;
  }
  return absl::WrapUnique(new FastPrefillMask(std::move(config), characters));
}

FastPrefillMask::FastPrefillMask(Config config, const char* characters)
    : role_(config.role),
      characters_(characters),
      mask_name_(**config.role),
      config_(std::move(config)) {}

FastPrefillMask::~FastPrefillMask() {
  if (active()) {
    GiveRoleBack();
  }
}

void FastPrefillMask::TakeRole() {
  taken_role_.emplace(std::move(**role_));
  role_->reset();
  ABSL_CHECK(taken_role_->data() == characters_);
}

void FastPrefillMask::GiveRoleBack() {
  role_->emplace(std::move(*taken_role_));
  taken_role_.reset();
  ABSL_CHECK((*role_)->data() == characters_);
}

void FastPrefillMask::TakeRoleIfAllSignaturesRan() {
  for (const std::string& signature : config_.signatures) {
    if (!signatures_that_ran_.contains(signature)) {
      return;
    }
  }
  TakeRole();
  ABSL_LOG(INFO) << "NVIDIA fast prefill mask: the incremental fill of the "
                    "mask input \""
                 << mask_name_
                 << "\" (BOOL, causal) is active: a prefill call writes only "
                    "the columns that changed.";
}

absl::Status FastPrefillMask::OnPrefillRun(absl::string_view signature,
                                           BufferMap& input_buffers) {
  if (!signatures_that_ran_.contains(signature)) {
    signatures_that_ran_.emplace(signature);
  }
  if (stock_masks_) {
    return absl::OkStatus();
  }
  if (!active()) {
    // The stock executor filled the masks of this run.
    TakeRoleIfAllSignaturesRan();
    return absl::OkStatus();
  }
  const auto positions = input_buffers.find(config_.positions_name);
  const auto mask = input_buffers.find(mask_name_);
  if (positions == input_buffers.end() || mask == input_buffers.end()) {
    return absl::InternalError(
        absl::StrCat("The stock executor gave the signature ", signature,
                     " no positions or no mask."));
  }
  int start = 0;
  int num_rows = 0;
  ABSL_RETURN_IF_ERROR(ReadRows(positions->second, start, num_rows));
  auto fill = fills_.find(signature);
  if (fill == fills_.end()) {
    fill = fills_.try_emplace(signature).first;
  }
  ABSL_RETURN_IF_ERROR(fill->second.Fill(mask->second, start, num_rows));
  if (config_.local_name.has_value()) {
    // As the stock executor fills it: it is small.
    const auto local = input_buffers.find(*config_.local_name);
    if (local == input_buffers.end()) {
      return absl::InternalError(
          absl::StrCat("The stock executor gave the signature ", signature,
                       " no local mask."));
    }
    ABSL_RETURN_IF_ERROR(InitializeAndFillAttentionMask(
        local->second, config_.use_fp16_precision, start, num_rows,
        config_.local_type, /*token_ids=*/std::nullopt,
        config_.sliding_window_size, RingBufferAttentionMaskMode::kPrefill));
  }
  return absl::OkStatus();
}

int FastPrefillMask::num_whole_fills() const {
  int num_whole_fills = 0;
  for (const auto& [signature, fill] : fills_) {
    num_whole_fills += fill.num_whole_fills();
  }
  return num_whole_fills;
}

absl::Status FastPrefillMask::RunWithStockMasks(
    absl::FunctionRef<absl::Status()> call) {
  if (stock_masks_) {
    return call();
  }
  const bool was_active = active();
  if (was_active) {
    GiveRoleBack();
  }
  stock_masks_ = true;
  absl::Status status = call();
  stock_masks_ = false;
  if (was_active) {
    TakeRole();
    // The call wrote the masks.
    for (auto& [signature, fill] : fills_) {
      fill.Forget();
    }
  } else {
    TakeRoleIfAllSignaturesRan();
  }
  return status;
}

}  // namespace litert::lm::nvidia
