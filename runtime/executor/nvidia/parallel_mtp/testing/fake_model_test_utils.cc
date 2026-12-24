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

#include "runtime/executor/nvidia/parallel_mtp/testing/fake_model_test_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/nvidia/parallel_mtp/parallel_mtp_masks.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/status_macros.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

constexpr char kParallelTestdataDir[] =
    "litert_lm/runtime/executor/nvidia/parallel_mtp/testdata";

std::string ResolveModelFilePath(absl::string_view file_name) {
  if (!file_name.empty() && file_name[0] == '/') {
    return std::string(file_name);
  }
  return FakeParallelModelPath(file_name);
}

void AddKvStateBuffer(proto::LlmExecutorMetadata& llm_metadata,
                      absl::string_view name, proto::StateBuffer::Type type,
                      int sequence_axis, std::optional<int> min_seq_len,
                      int max_seq_len) {
  proto::StateBuffer* state_buffer = llm_metadata.add_state_buffers();
  state_buffer->set_prefill_input_name(name);
  state_buffer->set_prefill_output_name(name);
  state_buffer->set_decode_input_name(name);
  state_buffer->set_decode_output_name(name);
  state_buffer->set_type(type);
  state_buffer->set_sequence_axis(sequence_axis);
  if (min_seq_len.has_value()) {
    state_buffer->set_minimum_sequence_length(*min_seq_len);
  }
  state_buffer->set_maximum_sequence_length(max_seq_len);
}

bool DraftSlotVisible(ParallelMtpMaskConvention::DraftVisibility visibility,
                      int row, int col, int active_rows) {
  if (col < 0 || col >= active_rows) {
    return false;
  }
  switch (visibility) {
    case ParallelMtpMaskConvention::DraftVisibility::kCausal:
      return col <= row;
    case ParallelMtpMaskConvention::DraftVisibility::kBidirectional:
      return true;
    case ParallelMtpMaskConvention::DraftVisibility::kSelfOnly:
      return col == row;
  }
  return false;
}

}  // namespace

std::string FakeParallelModelPath(absl::string_view file_name) {
  return (std::filesystem::path(::testing::SrcDir()) / kParallelTestdataDir /
          std::string(file_name))
      .string();
}

int FakeParallelNextToken(const FakeParallelFamily& family,
                          absl::Span<const int> context) {
  ABSL_CHECK(!context.empty());
  ABSL_CHECK_GT(family.vocab_size, 0);
  const int len = static_cast<int>(context.size());
  const int query_pos = len - 1;
  const int global_sum = std::accumulate(context.begin(), context.end(), 0);
  int local_sum = 0;
  if (family.has_local_ring()) {
    const int window = std::min(family.sliding_window, len);
    local_sum = std::accumulate(context.end() - window, context.end(), 0);
  }
  const int checksum = global_sum + 3 * local_sum + query_pos;
  return ((checksum % family.vocab_size) + family.vocab_size) %
         family.vocab_size;
}

std::vector<int> FakeParallelContinuation(const FakeParallelFamily& family,
                                          std::vector<int> start,
                                          int num_tokens) {
  for (int i = 0; i < num_tokens; ++i) {
    start.push_back(FakeParallelNextToken(family, start));
  }
  return start;
}

proto::ExecutorMetadata FakeParallelExecutorMetadata(
    const FakeParallelFamily& family) {
  proto::ExecutorMetadata metadata;
  proto::LlmExecutorMetadata& llm_metadata =
      *metadata.mutable_llm_executor_metadata();
  AddKvStateBuffer(
      llm_metadata, "kv_cache_k_0", proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE,
      /*sequence_axis=*/2, /*min_seq_len=*/std::nullopt, family.global_context);
  AddKvStateBuffer(
      llm_metadata, "kv_cache_v_0", proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE,
      /*sequence_axis=*/2, /*min_seq_len=*/std::nullopt, family.global_context);

  proto::AttentionMaskSettings& mask_settings =
      *llm_metadata.mutable_attention_mask_settings();
  mask_settings.set_attention_mask_type(proto::ATTENTION_MASK_TYPE_CAUSAL);

  if (family.has_local_ring()) {
    AddKvStateBuffer(
        llm_metadata, "kv_cache_k_1", proto::StateBuffer::TYPE_LOCAL_KEY_CACHE,
        /*sequence_axis=*/2, family.sliding_window, family.local_ring);
    AddKvStateBuffer(llm_metadata, "kv_cache_v_1",
                     proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE,
                     /*sequence_axis=*/2, family.sliding_window,
                     family.local_ring);
    mask_settings.set_local_attention_mask_type(
        proto::ATTENTION_MASK_TYPE_CAUSAL);
    mask_settings.set_sliding_window_size(family.sliding_window);
  }
  return metadata;
}

FakeParallelModelBundle FakeParallelModelBundleForFamily(
    const FakeParallelFamily& family, std::optional<std::string> drafter_file) {
  return FakeParallelModelBundle{
      .base_model_file = family.has_local_ring()
                             ? "fake_parallel_base.tflite"
                             : "fake_parallel_base_global.tflite",
      .embedder_file = "fake_parallel_embedder.tflite",
      .drafter_file = std::move(drafter_file),
      .executor_metadata = FakeParallelExecutorMetadata(family),
  };
}

FakeParallelModelResources::FakeParallelModelResources(
    Environment env, Model base_model, std::optional<Model> embedder,
    std::optional<Model> drafter, std::optional<std::string> drafter_bytes,
    std::optional<proto::ExecutorMetadata> executor_metadata)
    : env_(std::move(env)),
      base_model_(std::move(base_model)),
      embedder_(std::move(embedder)),
      drafter_(std::move(drafter)),
      drafter_bytes_(std::move(drafter_bytes)),
      executor_metadata_(std::move(executor_metadata)) {}

absl::StatusOr<std::unique_ptr<FakeParallelModelResources>>
FakeParallelModelResources::Create(const FakeParallelModelBundle& bundle) {
  LITERT_ASSIGN_OR_RETURN(Environment env, Environment::Create({}));
  LITERT_ASSIGN_OR_RETURN(
      Model base_model,
      Model::CreateFromFile(env, ResolveModelFilePath(bundle.base_model_file)));
  std::optional<Model> embedder;
  if (bundle.embedder_file.has_value()) {
    LITERT_ASSIGN_OR_RETURN(
        embedder, Model::CreateFromFile(
                      env, ResolveModelFilePath(*bundle.embedder_file)));
  }
  std::optional<Model> drafter;
  std::optional<std::string> drafter_bytes;
  if (bundle.drafter_file.has_value()) {
    const std::string drafter_path = ResolveModelFilePath(*bundle.drafter_file);
    LITERT_ASSIGN_OR_RETURN(drafter, Model::CreateFromFile(env, drafter_path));
    std::ifstream in(drafter_path, std::ios::binary);
    if (!in.is_open()) {
      return absl::NotFoundError("Failed to read fake parallel drafter file.");
    }
    drafter_bytes.emplace(std::istreambuf_iterator<char>(in),
                          std::istreambuf_iterator<char>());
  }
  return absl::WrapUnique(new FakeParallelModelResources(
      std::move(env), std::move(base_model), std::move(embedder),
      std::move(drafter), std::move(drafter_bytes), bundle.executor_metadata));
}

bool FakeParallelModelResources::HasTFLiteModel(
    proto::LlmMetadata::TfLiteModelType model_type) {
  switch (model_type) {
    case proto::LlmMetadata::TF_LITE_PREFILL_DECODE:
      return true;
    case proto::LlmMetadata::TF_LITE_EMBEDDER:
      return embedder_.has_value();
    case proto::LlmMetadata::TF_LITE_MTP_DRAFTER:
      return drafter_.has_value();
    default:
      return false;
  }
}

absl::StatusOr<const Model*> FakeParallelModelResources::GetTFLiteModel(
    proto::LlmMetadata::TfLiteModelType model_type) {
  switch (model_type) {
    case proto::LlmMetadata::TF_LITE_PREFILL_DECODE:
      return &base_model_;
    case proto::LlmMetadata::TF_LITE_EMBEDDER:
      if (embedder_.has_value()) {
        return &*embedder_;
      }
      break;
    case proto::LlmMetadata::TF_LITE_MTP_DRAFTER:
      if (drafter_.has_value()) {
        return &*drafter_;
      }
      break;
    default:
      break;
  }
  return absl::NotFoundError("Fake parallel model bundle has no such section.");
}

absl::StatusOr<absl::string_view>
FakeParallelModelResources::GetTFLiteModelBuffer(
    proto::LlmMetadata::TfLiteModelType model_type) {
  if (model_type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER &&
      drafter_bytes_.has_value()) {
    return absl::string_view(*drafter_bytes_);
  }
  return absl::NotFoundError(
      "Fake parallel model bundle has no buffer for section.");
}

absl::StatusOr<std::unique_ptr<Tokenizer>>
FakeParallelModelResources::GetTokenizer() {
  return absl::UnimplementedError(
      "Fake parallel model bundle has no tokenizer.");
}

absl::StatusOr<const proto::LlmMetadata*>
FakeParallelModelResources::GetLlmMetadata() {
  return absl::UnimplementedError(
      "Fake parallel model bundle has no LLM metadata.");
}

absl::StatusOr<const proto::ExecutorMetadata*>
FakeParallelModelResources::GetExecutorMetadata() {
  if (!executor_metadata_.has_value()) {
    return absl::UnimplementedError(
        "Fake parallel model bundle has no executor metadata.");
  }
  return &*executor_metadata_;
}

ReferenceParallelMtpMaskData ReferenceParallelMtpMasks(
    const ParallelMtpGeometry& geometry,
    const ParallelMtpMaskConvention& convention, int position, int num_drafts) {
  const int n = geometry.slot_size;
  const int global_ctx = geometry.global_context;
  const int local_ring = geometry.local_ring;
  const int window = geometry.sliding_window;
  ABSL_CHECK_GE(n, 1);
  ABSL_CHECK_GE(global_ctx, 1);
  ABSL_CHECK_GE(local_ring, 0);
  ABSL_CHECK_GE(position, 1);
  ABSL_CHECK_LE(position, global_ctx);
  ABSL_CHECK_GE(num_drafts, 1);
  ABSL_CHECK_LE(num_drafts, n);

  // Simulate writing tokens at positions [0, position) into the base caches.
  std::vector<int> global_slot_pos(static_cast<size_t>(global_ctx), -1);
  std::vector<int> local_slot_pos(static_cast<size_t>(local_ring), -1);
  for (int pos = 0; pos < position; ++pos) {
    global_slot_pos[static_cast<size_t>(pos)] = pos;
    if (local_ring > 0) {
      local_slot_pos[static_cast<size_t>(pos % local_ring)] = pos;
    }
  }

  const int active_rows =
      convention.unused_slots == ParallelMtpMaskConvention::UnusedSlots::kFilled
          ? n
          : num_drafts;
  const int global_cols = global_ctx + n;
  const int local_cols = local_ring > 0 ? local_ring + n : 0;

  ReferenceParallelMtpMaskData out;
  out.input_pos.assign(static_cast<size_t>(n), 0);
  out.mask.assign(static_cast<size_t>(n) * static_cast<size_t>(global_cols), 0);
  out.local_mask.assign(
      static_cast<size_t>(n) * static_cast<size_t>(local_cols), 0);

  const int q0 = position + convention.position_offset;
  for (int i = 0; i < active_rows; ++i) {
    const int qi = q0 + i;
    out.input_pos[static_cast<size_t>(i)] = static_cast<int32_t>(qi);

    const size_t global_row_off =
        static_cast<size_t>(i) * static_cast<size_t>(global_cols);
    for (int c = 0; c < global_ctx; ++c) {
      if (global_slot_pos[static_cast<size_t>(c)] >= 0) {
        out.mask[global_row_off + static_cast<size_t>(c)] = 1;
      }
    }
    for (int j = 0; j < n; ++j) {
      if (DraftSlotVisible(convention.draft_visibility, i, j, active_rows)) {
        out.mask[global_row_off + static_cast<size_t>(global_ctx + j)] = 1;
      }
    }

    if (local_ring > 0) {
      const size_t local_row_off =
          static_cast<size_t>(i) * static_cast<size_t>(local_cols);
      const bool is_anchor =
          convention.local_window ==
          ParallelMtpMaskConvention::LocalWindow::kAnchorRelative;
      const int min_ctx_pos = (is_anchor ? q0 : qi) - window + 1;
      for (int c = 0; c < local_ring; ++c) {
        const int y = local_slot_pos[static_cast<size_t>(c)];
        if (y >= 0 && y >= min_ctx_pos) {
          out.local_mask[local_row_off + static_cast<size_t>(c)] = 1;
        }
      }
      for (int j = 0; j < n; ++j) {
        if (!DraftSlotVisible(convention.draft_visibility, i, j, active_rows)) {
          continue;
        }
        const bool within_window = is_anchor || (std::abs(i - j) <= window - 1);
        if (within_window) {
          out.local_mask[local_row_off + static_cast<size_t>(local_ring + j)] =
              1;
        }
      }
    }
  }
  return out;
}

}  // namespace litert::lm::nvidia
