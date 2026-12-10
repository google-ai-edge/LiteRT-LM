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

#include "runtime/executor/llm_litert_stateful_mtp_drafter.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_expected.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampling_uniforms.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/executor/llm_litert_mtp_drafter.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/speculative_drafter.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {

namespace {

constexpr absl::string_view kVerifySignatureRunner = "verify";
constexpr absl::string_view kDefaultTargetHiddenOutput = "mtp_hidden";
constexpr absl::string_view kFallbackTargetHiddenOutput = "activations";
constexpr absl::string_view kEmbeddingsInput = "embeddings";
constexpr absl::string_view kHiddenInput = "hidden";
constexpr absl::string_view kInputPosInput = "input_pos";
constexpr absl::string_view kCacheSlotInput = "cache_slot";
constexpr absl::string_view kMaskInput = "mask";
constexpr absl::string_view kDraftIdsOutput = "draft_ids";
constexpr absl::string_view kProjectedOutput = "projected";
constexpr absl::string_view kMtpKvPrefix = "mtp_kv";
// Large enough to zero out softmax weights, small enough to stay finite in
// FP16 activations.
constexpr float kMaskedValue = -45824.0f;

// Accesses the protected `CompiledModel::Create(env, LiteRtModel, options)`
// overload, matching `embedding_litert_compiled_model_executor.cc`.
class CompiledModelWrapper : public ::litert::CompiledModel {
 public:
  static Expected<CompiledModel> Create(const ::litert::Environment& env,
                                        LiteRtModel litert_model,
                                        Options& compilation_options) {
    return ::litert::CompiledModel::Create(env, litert_model,
                                           compilation_options);
  }
};

absl::StatusOr<SimpleSignature> FindSignatureByKey(const CompiledModel& model,
                                                   absl::string_view key) {
  LITERT_ASSIGN_OR_RETURN(size_t idx, model.GetSignatureIndex(key));
  LITERT_ASSIGN_OR_RETURN(SimpleSignature sig, model.GetSignature(idx));
  return sig;
}

bool HasRecurrentOrLocalVerifyState(
    const SimpleSignature& verify_sig,
    const proto::ExecutorMetadata* executor_metadata) {
  for (absl::string_view name : verify_sig.InputNames()) {
    if (absl::StartsWith(name, "kv_cache_c_") ||
        absl::StartsWith(name, "kv_cache_r_") ||
        absl::StartsWith(name, "kv_cache_ple_c_") ||
        absl::StartsWith(name, "kv_cache_ple_ng_")) {
      return true;
    }
  }
  if (executor_metadata != nullptr &&
      executor_metadata->has_llm_executor_metadata()) {
    for (const auto& state_buf :
         executor_metadata->llm_executor_metadata().state_buffers()) {
      if (state_buf.type() == proto::StateBuffer::TYPE_LINEAR_ATTENTION ||
          state_buf.type() == proto::StateBuffer::TYPE_LOCAL_KEY_CACHE ||
          state_buf.type() == proto::StateBuffer::TYPE_LOCAL_VALUE_CACHE) {
        return true;
      }
    }
  }
  return false;
}

absl::Status CheckFloat32HiddenBuffer(const TensorBuffer& buf, size_t min_rows,
                                      int hidden_dim, absl::string_view label) {
  LITERT_ASSIGN_OR_RETURN(auto tensor_type, buf.TensorType());
  if (tensor_type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Stateful MTP ", label, " buffer must be float32, got element type ",
        static_cast<int>(tensor_type.ElementType()), "."));
  }
  const auto dims = tensor_type.Layout().Dimensions();
  int64_t buf_rows = -1;
  int64_t trailing_dim = -1;
  if (dims.size() == 3) {
    if (dims[0] != 1) {
      return absl::InvalidArgumentError(
          absl::StrCat("Stateful MTP ", label,
                       " buffer batch dim must be 1, got ", dims[0], "."));
    }
    buf_rows = dims[1];
    trailing_dim = dims[2];
  } else if (dims.size() == 2) {
    buf_rows = dims[0];
    trailing_dim = dims[1];
  } else {
    return absl::InvalidArgumentError(absl::StrCat(
        "Stateful MTP ", label, " buffer must have rank 2 or 3, got rank ",
        dims.size(), "."));
  }
  if (trailing_dim != hidden_dim) {
    return absl::InvalidArgumentError(
        absl::StrCat("Stateful MTP ", label, " trailing dim mismatch: got ",
                     trailing_dim, ", expected ", hidden_dim, "."));
  }
  if (buf_rows < 0 || static_cast<size_t>(buf_rows) < min_rows) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Stateful MTP ", label, " buffer has too few rows: ", buf_rows, " < ",
        min_rows, "."));
  }
  if (min_rows >
      std::numeric_limits<size_t>::max() / static_cast<size_t>(hidden_dim)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Stateful MTP ", label, " element count overflows."));
  }
  const size_t min_elements = min_rows * static_cast<size_t>(hidden_dim);
  LITERT_ASSIGN_OR_RETURN(size_t packed_bytes, buf.PackedSize());
  if (packed_bytes / sizeof(float) < min_elements) {
    return absl::InvalidArgumentError(
        absl::StrCat("Stateful MTP ", label,
                     " buffer too small: ", packed_bytes / sizeof(float), " < ",
                     min_elements, " float32 elements."));
  }
  return absl::OkStatus();
}

absl::Status CheckFloat32BufferWithMinElements(const TensorBuffer& buf,
                                               size_t min_elements,
                                               absl::string_view label) {
  LITERT_ASSIGN_OR_RETURN(auto tensor_type, buf.TensorType());
  if (tensor_type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Stateful MTP ", label, " buffer must be float32, got element type ",
        static_cast<int>(tensor_type.ElementType()), "."));
  }
  LITERT_ASSIGN_OR_RETURN(size_t packed_bytes, buf.PackedSize());
  if (packed_bytes / sizeof(float) < min_elements) {
    return absl::InvalidArgumentError(
        absl::StrCat("Stateful MTP ", label,
                     " buffer too small: ", packed_bytes / sizeof(float), " < ",
                     min_elements, " float32 elements."));
  }
  return absl::OkStatus();
}

absl::Status CheckInt32BufferWithMinElements(const TensorBuffer& buf,
                                             size_t min_elements,
                                             absl::string_view label) {
  LITERT_ASSIGN_OR_RETURN(auto tensor_type, buf.TensorType());
  if (tensor_type.ElementType() != ElementType::Int32) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Stateful MTP ", label, " buffer must be int32, got element type ",
        static_cast<int>(tensor_type.ElementType()), "."));
  }
  LITERT_ASSIGN_OR_RETURN(size_t packed_bytes, buf.PackedSize());
  if (packed_bytes / sizeof(int32_t) < min_elements) {
    return absl::InvalidArgumentError(
        absl::StrCat("Stateful MTP ", label,
                     " buffer too small: ", packed_bytes / sizeof(int32_t),
                     " < ", min_elements, " int32 elements."));
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status FillMtpRingMask(absl::Span<const int> slot_pos,
                             absl::Span<const int> query_pos,
                             int num_valid_rows, int fallback_slot,
                             float masked_value, absl::Span<float> mask) {
  const size_t ring = slot_pos.size();
  const size_t rows = query_pos.size();
  if (ring > 0 && rows > std::numeric_limits<size_t>::max() / ring) {
    return absl::InvalidArgumentError(
        "FillMtpRingMask dimensions overflow size_t.");
  }
  const size_t required = rows * ring;
  if (mask.size() < required) {
    return absl::InvalidArgumentError(
        absl::StrCat("FillMtpRingMask output buffer too small: ", mask.size(),
                     " < ", required, "."));
  }
  const int ring_int = static_cast<int>(ring);
  const int rows_int = static_cast<int>(rows);
  std::fill(mask.begin(), mask.end(), masked_value);
  for (int r = 0; r < rows_int; ++r) {
    float* row = mask.data() + static_cast<size_t>(r) * ring;
    if (r >= num_valid_rows) {
      if (fallback_slot >= 0 && fallback_slot < ring_int) {
        row[fallback_slot] = 0.0f;
      }
      continue;
    }
    const int q = query_pos[r];
    for (int s = 0; s < ring_int; ++s) {
      const int p = slot_pos[s];
      if (p >= 0 && p <= q && p > q - ring_int) {
        row[s] = 0.0f;
      }
    }
  }
  return absl::OkStatus();
}

LlmLiteRtStatefulMtpDrafter::~LlmLiteRtStatefulMtpDrafter() {
  if (total_drafted_tokens_ > 0) {
    ABSL_LOG(INFO) << "Stateful MTP Drafter - Acceptance rate: "
                   << static_cast<double>(total_accepted_tokens_) /
                          total_drafted_tokens_
                   << " (" << total_accepted_tokens_ << "/"
                   << total_drafted_tokens_ << ")";
  }
}

LlmLiteRtStatefulMtpDrafter::LlmLiteRtStatefulMtpDrafter(
    CompiledModel mtp_model, StatefulMtpDrafterConfig config,
    CompiledModel& base_model, EmbeddingLookupManager& embedding_manager,
    std::unique_ptr<LlmLiteRtVerifier> verifier, int num_draft_tokens,
    int embed_dim, int hidden_dim, int ring_size, SignatureBuffers step,
    SignatureBuffers prime, std::vector<std::string> kv_names,
    std::vector<TensorBuffer> kv_bank_a, std::vector<TensorBuffer> kv_bank_b)
    : mtp_model_(std::move(mtp_model)),
      config_(std::move(config)),
      base_model_(base_model),
      embedding_manager_(embedding_manager),
      verifier_(std::move(verifier)),
      num_draft_tokens_(num_draft_tokens),
      embed_dim_(embed_dim),
      hidden_dim_(hidden_dim),
      ring_size_(ring_size),
      prime_width_(prime.rows),
      step_(std::move(step)),
      prime_(std::move(prime)),
      kv_names_(std::move(kv_names)),
      kv_bank_a_(std::move(kv_bank_a)),
      kv_bank_b_(std::move(kv_bank_b)),
      slot_pos_(ring_size, -1) {}

bool LlmLiteRtStatefulMtpDrafter::IsStatefulMtpModel(
    const Model& model, const StatefulMtpDrafterConfig& config) {
  return model.GetSignatureIndex(config.step_signature_key).HasValue() &&
         model.GetSignatureIndex(config.prime_signature_key).HasValue();
}

absl::StatusOr<std::unique_ptr<LlmLiteRtStatefulMtpDrafter>>
LlmLiteRtStatefulMtpDrafter::Create(
    Environment& env, ModelResources& resources,
    const StatefulMtpDrafterConfig& config,
    const LlmExecutorSettings& executor_settings, CompiledModel& base_model,
    EmbeddingLookupManager& embedding_manager,
    EmbeddingLookupManager* absl_nullable ple_manager,
    const proto::ExecutorMetadata* executor_metadata,
    LlmLiteRtVerifier::PassRunner verify_pass_runner) {
  ActivationDataType activation_data_type =
      executor_settings.GetActivationDataType().value_or(
          ActivationDataType::FLOAT16);
  auto cache_suffix = std::string(ExecutorSettingsBase::GetCacheModelName(
      ExecutorSettingsBase::CacheModel::kMtpDrafter));
  LlmExecutorSettings drafter_settings = executor_settings;
  drafter_settings.SetSelectedSignatures({});
  ABSL_ASSIGN_OR_RETURN(
      const Model* drafter_model,
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
  RET_CHECK(drafter_model != nullptr) << "Stateful MTP drafter model is null.";

  auto compile = [&](bool allow_cpu_fallback) -> absl::StatusOr<CompiledModel> {
    ABSL_ASSIGN_OR_RETURN(
        auto compilation_options,
        CreateCompilationOptions(drafter_settings, activation_data_type,
                                 /*signatures=*/std::nullopt,
                                 /*cache_suffix=*/cache_suffix, &resources));
    ABSL_RETURN_IF_ERROR(
        UpdateCompilationOptions(executor_settings, compilation_options));
    if (allow_cpu_fallback && executor_settings.GetBackend() == Backend::GPU) {
      LITERT_RETURN_IF_ERROR(compilation_options.SetHardwareAccelerators(
          HwAccelerators::kGpu | HwAccelerators::kCpu));
      if (auto gpu_opts = compilation_options.GetGpuOptions();
          gpu_opts.HasValue()) {
        gpu_opts->SetHintFullyDelegatedToSingleDelegate(false);
      }
    }
    ABSL_RETURN_IF_ERROR(SetExternalWeightOptions(
        resources, proto::LlmMetadata::TF_LITE_MTP_DRAFTER,
        compilation_options));
    LITERT_ASSIGN_OR_RETURN(auto compiled_model, CompiledModelWrapper::Create(
                                                     env, drafter_model->Get(),
                                                     compilation_options));
    return compiled_model;
  };

  auto compiled_model = compile(/*allow_cpu_fallback=*/false);
  if (!compiled_model.ok() && executor_settings.GetBackend() == Backend::GPU) {
    ABSL_LOG(WARNING) << "Stateful MTP drafter is not fully GPU delegated ("
                      << compiled_model.status()
                      << "); retrying with CPU fallback.";
    compiled_model = compile(/*allow_cpu_fallback=*/true);
  }
  ABSL_RETURN_IF_ERROR(compiled_model.status());
  return Create(env, *std::move(compiled_model), config, executor_settings,
                base_model, embedding_manager, ple_manager, executor_metadata,
                std::move(verify_pass_runner));
}

absl::StatusOr<std::unique_ptr<LlmLiteRtStatefulMtpDrafter>>
LlmLiteRtStatefulMtpDrafter::Create(
    Environment& env, CompiledModel mtp_model,
    const StatefulMtpDrafterConfig& config,
    const LlmExecutorSettings& executor_settings, CompiledModel& base_model,
    EmbeddingLookupManager& embedding_manager,
    EmbeddingLookupManager* absl_nullable ple_manager,
    const proto::ExecutorMetadata* executor_metadata,
    LlmLiteRtVerifier::PassRunner verify_pass_runner) {
  struct ParsedSignature {
    SignatureBuffers buffers;
    int embed_dim = 0;
    int hidden_dim = 0;
    int ring_size = 0;
    std::vector<std::string> kv_names;
    absl::flat_hash_map<std::string, RankedTensorType> kv_input_types;
    absl::flat_hash_map<std::string, RankedTensorType> kv_output_types;
  };

  auto make_buffers =
      [&](absl::string_view key) -> absl::StatusOr<ParsedSignature> {
    ABSL_ASSIGN_OR_RETURN(SimpleSignature sig,
                          FindSignatureByKey(mtp_model, key));
    ParsedSignature parsed;
    int hidden_rows = 0;
    int mask_rows = 0;
    for (absl::string_view name : sig.InputNames()) {
      if (absl::StartsWith(name, kMtpKvPrefix)) {
        LITERT_ASSIGN_OR_RETURN(RankedTensorType kv_type,
                                mtp_model.GetInputTensorType(key, name));
        if (absl::c_find(parsed.kv_names, name) == parsed.kv_names.end()) {
          parsed.kv_names.emplace_back(name);
        }
        parsed.kv_input_types.insert_or_assign(std::string(name),
                                               std::move(kv_type));
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(TensorBuffer buf,
                              mtp_model.CreateInputBuffer(key, name));
      LITERT_ASSIGN_OR_RETURN(auto tensor_type, buf.TensorType());
      auto dims = tensor_type.Layout().Dimensions();
      if (name == kEmbeddingsInput) {
        RET_CHECK_EQ(dims.size(), 3);
        RET_CHECK_EQ(dims[0], 1)
            << "Stateful MTP embeddings batch size must be 1.";
        RET_CHECK(tensor_type.ElementType() == ElementType::Float32)
            << "Stateful MTP embeddings must be float32.";
        parsed.buffers.rows = static_cast<int>(dims[1]);
        parsed.embed_dim = static_cast<int>(dims[2]);
      } else if (name == kHiddenInput) {
        RET_CHECK_EQ(dims.size(), 3);
        RET_CHECK_EQ(dims[0], 1) << "Stateful MTP hidden batch size must be 1.";
        RET_CHECK(tensor_type.ElementType() == ElementType::Float32)
            << "Stateful MTP hidden input must be float32.";
        hidden_rows = static_cast<int>(dims[1]);
        parsed.hidden_dim = static_cast<int>(dims[2]);
      } else if (name == kMaskInput) {
        RET_CHECK_EQ(dims.size(), 4);
        RET_CHECK_EQ(dims[0], 1) << "Stateful MTP mask dims[0] must be 1.";
        RET_CHECK_EQ(dims[1], 1) << "Stateful MTP mask dims[1] must be 1.";
        RET_CHECK(tensor_type.ElementType() == ElementType::Float32)
            << "Stateful MTP mask must be float32.";
        mask_rows = static_cast<int>(dims[2]);
        parsed.ring_size = static_cast<int>(dims[3]);
      } else if (name == kInputPosInput || name == kCacheSlotInput) {
        RET_CHECK(tensor_type.ElementType() == ElementType::Int32)
            << "Stateful MTP " << name << " must be int32.";
      }
      parsed.buffers.inputs.insert_or_assign(std::string(name), std::move(buf));
    }
    for (absl::string_view name : sig.OutputNames()) {
      if (absl::StartsWith(name, kMtpKvPrefix)) {
        LITERT_ASSIGN_OR_RETURN(RankedTensorType kv_type,
                                mtp_model.GetOutputTensorType(key, name));
        parsed.kv_output_types.insert_or_assign(std::string(name),
                                                std::move(kv_type));
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(TensorBuffer buf,
                              mtp_model.CreateOutputBuffer(key, name));
      LITERT_ASSIGN_OR_RETURN(auto tensor_type, buf.TensorType());
      if (name == kDraftIdsOutput) {
        RET_CHECK(tensor_type.ElementType() == ElementType::Int32)
            << "Stateful MTP draft_ids must be int32.";
      } else if (name == kProjectedOutput) {
        RET_CHECK(tensor_type.ElementType() == ElementType::Float32)
            << "Stateful MTP projected output must be float32.";
      }
      parsed.buffers.outputs.insert_or_assign(std::string(name),
                                              std::move(buf));
    }
    for (absl::string_view required :
         {kEmbeddingsInput, kHiddenInput, kInputPosInput, kCacheSlotInput,
          kMaskInput}) {
      RET_CHECK(parsed.buffers.inputs.contains(required))
          << "Stateful MTP signature " << key << " lacks input " << required;
    }
    for (absl::string_view required : {kDraftIdsOutput, kProjectedOutput}) {
      RET_CHECK(parsed.buffers.outputs.contains(required))
          << "Stateful MTP signature " << key << " lacks output " << required;
    }
    RET_CHECK_GE(parsed.buffers.rows, 1);
    RET_CHECK_GT(parsed.embed_dim, 0);
    RET_CHECK_GT(parsed.hidden_dim, 0);
    RET_CHECK_GT(parsed.ring_size, 0);
    RET_CHECK_EQ(hidden_rows, parsed.buffers.rows)
        << "Stateful MTP signature " << key
        << " hidden dims[1] must match embeddings rows.";
    RET_CHECK_EQ(mask_rows, parsed.buffers.rows)
        << "Stateful MTP signature " << key
        << " mask dims[2] must match embeddings rows.";
    ABSL_RETURN_IF_ERROR(CheckFloat32BufferWithMinElements(
        parsed.buffers.inputs.at(kEmbeddingsInput),
        static_cast<size_t>(parsed.buffers.rows) *
            static_cast<size_t>(parsed.embed_dim),
        kEmbeddingsInput));
    ABSL_RETURN_IF_ERROR(CheckFloat32BufferWithMinElements(
        parsed.buffers.inputs.at(kHiddenInput),
        static_cast<size_t>(parsed.buffers.rows) *
            static_cast<size_t>(parsed.hidden_dim),
        kHiddenInput));
    ABSL_RETURN_IF_ERROR(CheckFloat32BufferWithMinElements(
        parsed.buffers.inputs.at(kMaskInput),
        static_cast<size_t>(parsed.buffers.rows) *
            static_cast<size_t>(parsed.ring_size),
        kMaskInput));
    ABSL_RETURN_IF_ERROR(CheckInt32BufferWithMinElements(
        parsed.buffers.inputs.at(kInputPosInput),
        static_cast<size_t>(parsed.buffers.rows), kInputPosInput));
    ABSL_RETURN_IF_ERROR(CheckInt32BufferWithMinElements(
        parsed.buffers.inputs.at(kCacheSlotInput),
        static_cast<size_t>(parsed.buffers.rows), kCacheSlotInput));
    ABSL_RETURN_IF_ERROR(CheckInt32BufferWithMinElements(
        parsed.buffers.outputs.at(kDraftIdsOutput),
        static_cast<size_t>(parsed.buffers.rows), kDraftIdsOutput));
    ABSL_RETURN_IF_ERROR(
        CheckFloat32HiddenBuffer(parsed.buffers.outputs.at(kProjectedOutput),
                                 static_cast<size_t>(parsed.buffers.rows),
                                 parsed.hidden_dim, kProjectedOutput));
    RET_CHECK_EQ(parsed.kv_input_types.size(), parsed.kv_output_types.size())
        << "Stateful MTP signature " << key
        << " mtp_kv input/output count mismatch.";
    for (const auto& [kv_name, in_type] : parsed.kv_input_types) {
      auto out_it = parsed.kv_output_types.find(kv_name);
      RET_CHECK(out_it != parsed.kv_output_types.end())
          << "Stateful MTP signature " << key << " lacks mtp_kv output "
          << kv_name;
      RET_CHECK(in_type.ElementType() == out_it->second.ElementType() &&
                in_type.Layout().Dimensions() ==
                    out_it->second.Layout().Dimensions())
          << "Stateful MTP signature " << key
          << " mtp_kv input/output shape mismatch for " << kv_name;
    }
    return parsed;
  };

  ABSL_ASSIGN_OR_RETURN(ParsedSignature step_parsed,
                        make_buffers(config.step_signature_key));
  ABSL_ASSIGN_OR_RETURN(ParsedSignature prime_parsed,
                        make_buffers(config.prime_signature_key));
  RET_CHECK_EQ(step_parsed.buffers.rows, 1) << "mtp_step must take one row.";
  RET_CHECK_EQ(step_parsed.embed_dim, prime_parsed.embed_dim)
      << "mtp_step and mtp_prime embed_dim mismatch.";
  RET_CHECK_EQ(step_parsed.hidden_dim, prime_parsed.hidden_dim)
      << "mtp_step and mtp_prime hidden_dim mismatch.";
  RET_CHECK_EQ(step_parsed.ring_size, prime_parsed.ring_size)
      << "mtp_step and mtp_prime ring_size mismatch.";
  RET_CHECK_EQ(step_parsed.kv_input_types.size(),
               prime_parsed.kv_input_types.size())
      << "mtp_step and mtp_prime mtp_kv count mismatch.";
  for (const auto& [kv_name, step_type] : step_parsed.kv_input_types) {
    auto prime_it = prime_parsed.kv_input_types.find(kv_name);
    RET_CHECK(prime_it != prime_parsed.kv_input_types.end())
        << "mtp_prime lacks mtp_kv tensor " << kv_name;
    RET_CHECK(step_type.ElementType() == prime_it->second.ElementType() &&
              step_type.Layout().Dimensions() ==
                  prime_it->second.Layout().Dimensions())
        << "mtp_step and mtp_prime mtp_kv shape mismatch for " << kv_name;
  }

  const int embed_dim = step_parsed.embed_dim;
  const int hidden_dim = step_parsed.hidden_dim;
  const int ring_size = step_parsed.ring_size;
  std::vector<std::string> kv_names = std::move(step_parsed.kv_names);
  SignatureBuffers step = std::move(step_parsed.buffers);
  SignatureBuffers prime = std::move(prime_parsed.buffers);

  RET_CHECK_LE(prime.rows, ring_size)
      << "mtp_prime width (" << prime.rows << ") exceeds ring size ("
      << ring_size << ").";
  RET_CHECK(!kv_names.empty()) << "Stateful MTP drafter has no mtp_kv inputs.";

  std::vector<TensorBuffer> kv_bank_a;
  std::vector<TensorBuffer> kv_bank_b;
  for (const std::string& name : kv_names) {
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer a,
        mtp_model.CreateInputBuffer(config.step_signature_key, name));
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer b,
        mtp_model.CreateInputBuffer(config.step_signature_key, name));
    // Masked slots get zero attention weight, but NaN garbage would still
    // poison the weighted sum, so the banks start zeroed.
    LITERT_RETURN_IF_ERROR(a.Clear());
    LITERT_RETURN_IF_ERROR(b.Clear());
    kv_bank_a.push_back(std::move(a));
    kv_bank_b.push_back(std::move(b));
  }

  // Prefer the narrowest verify signature that fits the configured drafts
  // (`verify_<W>`, W = drafts + 1): a narrower pass activates fewer experts.
  std::string verify_key(kVerifySignatureRunner);
  if (config.max_draft_tokens > 0) {
    const std::string narrow =
        absl::StrCat(kVerifySignatureRunner, "_",
                     static_cast<int64_t>(config.max_draft_tokens) + 1);
    const auto& selected_sigs = executor_settings.GetSelectedSignatures();
    const bool narrow_selected =
        selected_sigs.empty() ||
        absl::c_find(selected_sigs, narrow) != selected_sigs.end();
    if (narrow_selected && base_model.GetSignatureIndex(narrow).HasValue()) {
      verify_key = narrow;
    }
  }
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<LlmLiteRtVerifier> verifier,
      LlmLiteRtVerifier::Create(
          env, base_model, verify_key, executor_settings, &embedding_manager,
          ple_manager, executor_metadata, std::move(verify_pass_runner)));
  ABSL_ASSIGN_OR_RETURN(SimpleSignature verify_sig,
                        FindSignatureByKey(base_model, verify_key));
  if (!verifier->has_step_states() &&
      HasRecurrentOrLocalVerifyState(verify_sig, executor_metadata)) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Stateful MTP drafter cannot run on target with recurrent/local state "
        "tensors unless verify signature \"",
        verify_key, "\" exports per-row kv_cache_vstep* rollback states."));
  }
  ABSL_RETURN_IF_ERROR(verifier->CheckRollingStateCopySupport());

  StatefulMtpDrafterConfig resolved_config = config;
  if (!verifier->GetOutputBuffer(resolved_config.target_hidden_output_name)
           .ok()) {
    if (resolved_config.target_hidden_output_name ==
            kDefaultTargetHiddenOutput &&
        verifier->GetOutputBuffer(kFallbackTargetHiddenOutput).ok()) {
      resolved_config.target_hidden_output_name =
          std::string(kFallbackTargetHiddenOutput);
    } else {
      return absl::FailedPreconditionError(
          absl::StrCat("Stateful MTP drafter needs the verify output \"",
                       resolved_config.target_hidden_output_name, "\"."));
    }
  }
  ABSL_ASSIGN_OR_RETURN(
      TensorBuffer * verify_hidden,
      verifier->GetOutputBuffer(resolved_config.target_hidden_output_name));
  ABSL_RETURN_IF_ERROR(CheckFloat32HiddenBuffer(
      *verify_hidden, static_cast<size_t>(verifier->width()), hidden_dim,
      resolved_config.target_hidden_output_name));

  const int max_drafts = verifier->width() - 1;
  RET_CHECK_GE(max_drafts, 1) << "Verifier width must be at least 2.";
  const int num_draft_tokens =
      resolved_config.max_draft_tokens > 0
          ? std::min(resolved_config.max_draft_tokens, max_drafts)
          : max_drafts;

  ABSL_LOG(INFO) << "Stateful MTP drafter: drafts=" << num_draft_tokens
                 << " verify=" << verify_key
                 << " verify_width=" << verifier->width()
                 << " prime_rows=" << prime.rows << " ring=" << ring_size
                 << " embed_dim=" << embed_dim << " hidden_dim=" << hidden_dim
                 << " hidden_out=" << resolved_config.target_hidden_output_name
                 << " step_states=" << verifier->has_step_states();

  return absl::WrapUnique(new LlmLiteRtStatefulMtpDrafter(
      std::move(mtp_model), std::move(resolved_config), base_model,
      embedding_manager, std::move(verifier), num_draft_tokens, embed_dim,
      hidden_dim, ring_size, std::move(step), std::move(prime),
      std::move(kv_names), std::move(kv_bank_a), std::move(kv_bank_b)));
}

void LlmLiteRtStatefulMtpDrafter::ResetRingAndQueue() {
  std::fill(slot_pos_.begin(), slot_pos_.end(), -1);
  queue_.clear();
}

void LlmLiteRtStatefulMtpDrafter::ClearCachedPrefill() {
  cached_prefill_.hidden.reset();
  cached_prefill_.start_step = -1;
  cached_prefill_.row_tokens.clear();
  cached_prefill_.next_token = -1;
}

void LlmLiteRtStatefulMtpDrafter::Reset() {
  ResetRingAndQueue();
  ClearCachedPrefill();
}

absl::Status LlmLiteRtStatefulMtpDrafter::UpdateVerifierSamplerConfig(
    const proto::SamplerParameters& sampler_params) {
  return verifier_->UpdateSamplerConfig(sampler_params);
}

absl::Status LlmLiteRtStatefulMtpDrafter::SetLenience(float lenience) {
  if (lenience < 0.0f || lenience > 1.0f || std::isnan(lenience)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Lenience must be in [0, 1], got ", lenience));
  }
  lenience_ = lenience;
  return absl::OkStatus();
}

absl::Status LlmLiteRtStatefulMtpDrafter::OnPrefill(
    const absl::flat_hash_map<absl::string_view, TensorBuffer>&
        prefill_output_buffers,
    int start_step, absl::Span<const int> row_tokens, int next_token) {
  ClearCachedPrefill();
  auto it = prefill_output_buffers.find(config_.target_hidden_output_name);
  if (it == prefill_output_buffers.end() || row_tokens.empty()) {
    return absl::OkStatus();
  }
  LITERT_ASSIGN_OR_RETURN(auto hidden_dup, it->second.Duplicate());
  cached_prefill_.hidden = std::move(hidden_dup);
  cached_prefill_.start_step = start_step;
  cached_prefill_.row_tokens.assign(row_tokens.begin(), row_tokens.end());
  cached_prefill_.next_token = next_token;
  return absl::OkStatus();
}

absl::Status LlmLiteRtStatefulMtpDrafter::Prime(
    int position, int token_id,
    const absl::flat_hash_map<absl::string_view, TensorBuffer>&
        decode_output_buffers) {
  ResetRingAndQueue();

  // Prime trailing rows from the most recent prefill pass if contiguous with
  // the priming decode row (`position - 1`). Skip rows containing multimodal
  // sentinel tokens (< 0) since `LookupDecode` only accepts text token IDs,
  // and skip gracefully if prefill only exported a single trailing row.
  const int num_prefill_rows =
      static_cast<int>(cached_prefill_.row_tokens.size());
  if (config_.prompt_tail_rows > 0 && num_prefill_rows > 0 &&
      cached_prefill_.next_token >= 0 &&
      cached_prefill_.start_step + num_prefill_rows == position - 1 &&
      cached_prefill_.hidden.has_value()) {
    const int n = std::min(config_.prompt_tail_rows, num_prefill_rows);
    int first = num_prefill_rows - n;
    for (int i = num_prefill_rows - 1; i >= first; --i) {
      if (cached_prefill_.row_tokens[i] < 0) {
        first = i + 1;
        break;
      }
    }
    const int valid_n = num_prefill_rows - first;
    if (valid_n > 0 &&
        CheckFloat32HiddenBuffer(*cached_prefill_.hidden,
                                 static_cast<size_t>(first + valid_n),
                                 hidden_dim_, config_.target_hidden_output_name)
            .ok()) {
      std::vector<int> next_tokens(
          cached_prefill_.row_tokens.begin() + first + 1,
          cached_prefill_.row_tokens.end());
      next_tokens.push_back(cached_prefill_.next_token);
      ABSL_RETURN_IF_ERROR(AppendTargetRows(
          *cached_prefill_.hidden, /*row_offset=*/first,
          cached_prefill_.start_step + first, valid_n, next_tokens));
    }
  }
  ClearCachedPrefill();

  auto it = decode_output_buffers.find(config_.target_hidden_output_name);
  if (it == decode_output_buffers.end()) {
    return absl::FailedPreconditionError(
        absl::StrCat("Stateful MTP drafter needs decode output \"",
                     config_.target_hidden_output_name, "\"."));
  }
  return AppendTargetRows(it->second, /*row_offset=*/0, position - 1,
                          /*num_rows=*/1, absl::MakeConstSpan(&token_id, 1));
}

absl::Status LlmLiteRtStatefulMtpDrafter::AppendTargetRows(
    const TensorBuffer& hidden, int row_offset, int start_pos, int num_rows,
    absl::Span<const int> next_tokens) {
  if (num_rows <= 0) {
    return absl::OkStatus();
  }
  if (row_offset < 0 || start_pos < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Stateful MTP AppendTargetRows requires non-negative "
                     "row_offset and start_pos; got row_offset=",
                     row_offset, ", start_pos=", start_pos, "."));
  }
  RET_CHECK_EQ(static_cast<int>(next_tokens.size()), num_rows);
  if (!queue_.empty()) {
    RET_CHECK_EQ(queue_.back().pos + 1, start_pos)
        << "Stateful MTP target rows must be contiguous.";
    if (queue_.back().next_token < 0) {
      return absl::FailedPreconditionError(
          "Stateful MTP queued row has no next token.");
    }
  }
  const size_t total_rows =
      static_cast<size_t>(row_offset) + static_cast<size_t>(num_rows);
  ABSL_RETURN_IF_ERROR(CheckFloat32HiddenBuffer(
      hidden, total_rows, hidden_dim_, config_.target_hidden_output_name));
  LITERT_ASSIGN_OR_RETURN(auto lock, TensorBufferScopedLock::Create(
                                         const_cast<TensorBuffer&>(hidden),
                                         TensorBuffer::LockMode::kRead));
  const auto* base = static_cast<const float*>(lock.second);
  for (int i = 0; i < num_rows; ++i) {
    TargetRow row;
    row.pos = start_pos + i;
    row.next_token = next_tokens[i];
    const float* src = base + static_cast<size_t>(row_offset + i) * hidden_dim_;
    row.hidden.assign(src, src + hidden_dim_);
    queue_.push_back(std::move(row));
  }
  return absl::OkStatus();
}

absl::StatusOr<int> LlmLiteRtStatefulMtpDrafter::RunMtp(
    bool use_prime, absl::Span<const int> positions,
    absl::Span<const int> tokens, absl::Span<const float* const> hidden_rows,
    std::vector<float>& last_streams) {
  SignatureBuffers& sig = use_prime ? prime_ : step_;
  const absl::string_view key =
      use_prime ? config_.prime_signature_key : config_.step_signature_key;
  const int rows = sig.rows;
  const int n = static_cast<int>(positions.size());
  RET_CHECK_GE(n, 1);
  RET_CHECK_LE(n, rows);
  RET_CHECK_EQ(static_cast<int>(tokens.size()), n);
  RET_CHECK_EQ(static_cast<int>(hidden_rows.size()), n);

  // Token embeddings `[1, rows, D]`.
  {
    TensorBuffer& buf = sig.inputs.at(kEmbeddingsInput);
    LITERT_ASSIGN_OR_RETURN(
        auto lock,
        TensorBufferScopedLock::Create(buf, TensorBuffer::LockMode::kWrite));
    auto* dst = static_cast<float*>(lock.second);
    for (int r = 0; r < rows; ++r) {
      float* row = dst + static_cast<size_t>(r) * embed_dim_;
      if (r >= n) {
        std::fill(row, row + embed_dim_, 0.0f);
        continue;
      }
      if (tokens[r] < 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Stateful MTP cannot look up negative token id ", tokens[r], "."));
      }
      ABSL_RETURN_IF_ERROR(
          embedding_manager_.LookupDecode(tokens[r], embed_scratch_));
      RET_CHECK_EQ(static_cast<int>(embed_scratch_.size()), embed_dim_);
      std::memcpy(row, embed_scratch_.data(), embed_dim_ * sizeof(float));
    }
  }
  // Hidden states `[1, rows, hidden_dim]`.
  {
    TensorBuffer& buf = sig.inputs.at(kHiddenInput);
    LITERT_ASSIGN_OR_RETURN(
        auto lock,
        TensorBufferScopedLock::Create(buf, TensorBuffer::LockMode::kWrite));
    auto* dst = static_cast<float*>(lock.second);
    for (int r = 0; r < rows; ++r) {
      float* row = dst + static_cast<size_t>(r) * hidden_dim_;
      if (r >= n) {
        std::fill(row, row + hidden_dim_, 0.0f);
      } else {
        std::memcpy(row, hidden_rows[r], hidden_dim_ * sizeof(float));
      }
    }
  }
  // Positions, ring slots and slot bookkeeping.
  std::vector<int32_t> input_pos(rows, positions[n - 1]);
  std::vector<int32_t> cache_slot(rows, -1);
  std::vector<int> query_pos(rows, positions[n - 1]);
  for (int r = 0; r < n; ++r) {
    RET_CHECK_GE(positions[r], 0);
    input_pos[r] = positions[r];
    query_pos[r] = positions[r];
    cache_slot[r] = positions[r] % ring_size_;
    slot_pos_[cache_slot[r]] = positions[r];
  }
  LITERT_RETURN_IF_ERROR(sig.inputs.at(kInputPosInput)
                             .Write<int32_t>(absl::MakeConstSpan(input_pos)));
  LITERT_RETURN_IF_ERROR(sig.inputs.at(kCacheSlotInput)
                             .Write<int32_t>(absl::MakeConstSpan(cache_slot)));
  mask_scratch_.resize(static_cast<size_t>(rows) * ring_size_);
  ABSL_RETURN_IF_ERROR(FillMtpRingMask(slot_pos_, query_pos, n,
                                       /*fallback_slot=*/cache_slot[0],
                                       kMaskedValue,
                                       absl::MakeSpan(mask_scratch_)));
  LITERT_RETURN_IF_ERROR(sig.inputs.at(kMaskInput)
                             .Write<float>(absl::MakeConstSpan(mask_scratch_)));

  // Bind buffers: the current KV bank is the input, the other is the output.
  std::vector<TensorBuffer>& kv_in = kv_current_is_a_ ? kv_bank_a_ : kv_bank_b_;
  std::vector<TensorBuffer>& kv_out =
      kv_current_is_a_ ? kv_bank_b_ : kv_bank_a_;
  absl::flat_hash_map<absl::string_view, TensorBuffer> run_inputs;
  absl::flat_hash_map<absl::string_view, TensorBuffer> run_outputs;
  for (auto& [name, buf] : sig.inputs) {
    LITERT_ASSIGN_OR_RETURN(auto dup, buf.Duplicate());
    run_inputs.insert_or_assign(name, std::move(dup));
  }
  for (auto& [name, buf] : sig.outputs) {
    LITERT_RETURN_IF_ERROR(buf.ClearEvent());
    LITERT_ASSIGN_OR_RETURN(auto dup, buf.Duplicate());
    run_outputs.insert_or_assign(name, std::move(dup));
  }
  for (size_t i = 0; i < kv_names_.size(); ++i) {
    LITERT_ASSIGN_OR_RETURN(auto in_dup, kv_in[i].Duplicate());
    run_inputs.insert_or_assign(kv_names_[i], std::move(in_dup));
    LITERT_RETURN_IF_ERROR(kv_out[i].ClearEvent());
    LITERT_ASSIGN_OR_RETURN(auto out_dup, kv_out[i].Duplicate());
    run_outputs.insert_or_assign(kv_names_[i], std::move(out_dup));
  }

  bool async = true;
  std::optional<::litert::Options> run_options;
  if (run_options_factory_ != nullptr) {
    ABSL_ASSIGN_OR_RETURN(run_options, CreateRunOptions(*run_options_factory_));
  }
  LITERT_RETURN_IF_ERROR(mtp_model_.RunAsync(
      key, run_inputs, run_outputs, async, GetRunOptionsPtr(run_options)));
  kv_current_is_a_ = !kv_current_is_a_;

  LITERT_ASSIGN_OR_RETURN(auto draft_ids, CopyFromTensorBuffer<int32_t>(
                                              sig.outputs.at(kDraftIdsOutput)));
  RET_CHECK_GE(static_cast<int>(draft_ids.size()), n);
  const int draft_token = static_cast<int>(draft_ids[n - 1]);
  ABSL_RETURN_IF_ERROR(ValidateDraftTokenIds(
      absl::MakeConstSpan(&draft_token, 1), verifier_->vocab_size()));
  {
    TensorBuffer& buf = sig.outputs.at(kProjectedOutput);
    LITERT_ASSIGN_OR_RETURN(auto lock, TensorBufferScopedLock::Create(
                                           buf, TensorBuffer::LockMode::kRead));
    const auto* src = static_cast<const float*>(lock.second) +
                      static_cast<size_t>(n - 1) * hidden_dim_;
    last_streams.assign(src, src + hidden_dim_);
  }
  return draft_token;
}

absl::StatusOr<std::vector<std::vector<int>>>
LlmLiteRtStatefulMtpDrafter::Draft(
    int position, int token_id, StateInterface& state,
    RandomState* absl_nullable random_state,
    ConstrainedDecoder* absl_nullable constrained_decoder,
    absl::Span<const int> preceding_tokens) {
  std::optional<LlmLiteRtVerifier::Lenience> lenience;
  if (lenience_ > 0.0f) {
    if (random_state == nullptr) {
      return absl::FailedPreconditionError(
          "Lenient stateful MTP rounds need the session's random state.");
    }
    lenience.emplace(
        LlmLiteRtVerifier::Lenience{lenience_, random_state->drafter_lenience});
  }
  if (random_state == nullptr &&
      SamplingDrawsUniforms(verifier_->sampler_params())) {
    return absl::FailedPreconditionError(
        "Sampled stateful MTP rounds need the session's random state.");
  }
  if (queue_.empty() || queue_.back().pos != position - 1) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Stateful MTP has no target row for position ", position - 1,
        " (queued up to ", queue_.empty() ? -1 : queue_.back().pos, ")."));
  }
  if (queue_.back().next_token < 0) {
    queue_.back().next_token = token_id;
  } else if (queue_.back().next_token != token_id) {
    return absl::InternalError(
        absl::StrCat("Stateful MTP pending token mismatch: queued ",
                     queue_.back().next_token, ", got ", token_id));
  }

  auto* litert_state = dynamic_cast<LitertState*>(&state);
  RET_CHECK(litert_state != nullptr);
  if (!verifier_->has_step_states() &&
      litert_state->HasLocalOrRecurrentState()) {
    return absl::FailedPreconditionError(
        "Stateful MTP drafter requires per-row kv_cache_vstep* rollback states "
        "on targets with local or recurrent state.");
  }
  LITERT_ASSIGN_OR_RETURN(
      auto state_buffers,
      litert_state->GetStateBuffers(base_model_, verifier_->signature_key(),
                                    /*allow_inputs_needing_copy=*/true));

  // 1. Prime the MTP KV ring with the queued exact target rows.
  const absl::Time prime_start = absl::Now();
  const int primed_rows = static_cast<int>(queue_.size());
  std::vector<float> streams;
  int draft_token = -1;
  while (!queue_.empty()) {
    const int n = std::min(static_cast<int>(queue_.size()), prime_width_);
    std::vector<int> positions(n);
    std::vector<int> tokens(n);
    std::vector<const float*> hidden_rows(n);
    for (int r = 0; r < n; ++r) {
      positions[r] = queue_[r].pos;
      tokens[r] = queue_[r].next_token;
      hidden_rows[r] = queue_[r].hidden.data();
    }
    ABSL_ASSIGN_OR_RETURN(draft_token, RunMtp(/*use_prime=*/n > 1, positions,
                                              tokens, hidden_rows, streams));
    queue_.erase(queue_.begin(), queue_.begin() + n);
  }
  const absl::Duration prime_time = absl::Now() - prime_start;

  // 2. Recursive draft steps.
  const absl::Time draft_start = absl::Now();
  std::vector<int> drafts;
  drafts.reserve(num_draft_tokens_);
  drafts.push_back(draft_token);
  std::vector<float> next_streams;
  for (int k = 1; k < num_draft_tokens_; ++k) {
    const int pos = position - 1 + k;
    const float* hidden_row = streams.data();
    ABSL_ASSIGN_OR_RETURN(
        int token, RunMtp(/*use_prime=*/false, absl::MakeConstSpan(&pos, 1),
                          absl::MakeConstSpan(&drafts.back(), 1),
                          absl::MakeConstSpan(&hidden_row, 1), next_streams));
    drafts.push_back(token);
    std::swap(streams, next_streams);
  }
  const absl::Duration drafting_time = absl::Now() - draft_start;

  // 3. Verify.
  std::optional<DraftConstraintStates> constraint_states;
  if (constrained_decoder != nullptr) {
    const Constraint& constraint = *constrained_decoder->GetConstraint();
    ABSL_ASSIGN_OR_RETURN(const Constraint::State* decoder_state,
                          constrained_decoder->GetState(0));
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Constraint::State> start,
        AdvanceConstraintState(constraint, *decoder_state, token_id));
    constraint_states.emplace(constraint, std::move(start));
  }
  const absl::Time verify_start = absl::Now();
  ABSL_ASSIGN_OR_RETURN(
      VerifyPassResult pass,
      verifier_->Verify(
          position, token_id, drafts, state_buffers,
          constraint_states.has_value() ? &*constraint_states : nullptr,
          random_state != nullptr ? &random_state->sampling : nullptr, lenience,
          preceding_tokens));
  const absl::Duration verify_time = absl::Now() - verify_start;
  RET_CHECK(pass.outcome.next_token.has_value());
  const int num_accepted = pass.outcome.num_accepted;
  const int bonus_token = *pass.outcome.next_token;

  // 4. Queue the exact target rows (pending token + accepted drafts).
  std::vector<int> next_tokens(drafts.begin(), drafts.begin() + num_accepted);
  next_tokens.push_back(bonus_token);
  ABSL_ASSIGN_OR_RETURN(
      TensorBuffer * hidden,
      verifier_->GetOutputBuffer(config_.target_hidden_output_name));
  ABSL_RETURN_IF_ERROR(AppendTargetRows(*hidden, /*row_offset=*/0, position,
                                        num_accepted + 1, next_tokens));

  if (constrained_decoder != nullptr) {
    ABSL_RETURN_IF_ERROR(
        constrained_decoder->SetState(0, std::move(pass.constraint_state)));
  }

  std::vector<int> output_tokens(drafts.begin(), drafts.begin() + num_accepted);
  output_tokens.push_back(bonus_token);

  total_drafted_tokens_ += num_draft_tokens_;
  total_accepted_tokens_ += num_accepted;
  last_round_stats_ = StatefulMtpRoundStats{
      .drafted_tokens = num_draft_tokens_,
      .accepted_tokens = num_accepted,
      .emitted_tokens = num_accepted + 1,
      .lenient_accepted_tokens = pass.outcome.num_lenient_accepted,
      .primed_rows = primed_rows,
      .prime_time = prime_time,
      .drafting_time = drafting_time,
      .verify_time = verify_time,
  };
  last_speculative_stats_ = SpeculativeRoundStats{
      .drafted_tokens = num_draft_tokens_,
      .accepted_tokens = num_accepted,
      .emitted_tokens = num_accepted + 1,
      .lenient_accepted_tokens = pass.outcome.num_lenient_accepted,
      .drafting_time = prime_time + drafting_time,
      .verify_time = verify_time,
  };
  return std::vector<std::vector<int>>{std::move(output_tokens)};
}

}  // namespace litert::lm
