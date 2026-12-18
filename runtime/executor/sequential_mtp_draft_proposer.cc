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

#include "runtime/executor/sequential_mtp_draft_proposer.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/constrained_decoding/litert_logit_mask_runner.h"
#include "runtime/components/constrained_decoding/logit_mask.h"
#include "runtime/components/sampler.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/mtp_draft_proposer.h"
#include "runtime/executor/mtp_drafter_signature_runner.h"
#include "runtime/executor/nvidia_mtp_drafter_support.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {
namespace {

// Writes the input of a drafter run to `output`: `embedding` followed by row
// `row` of `activations` ([1, rows, embedding.size()], float32). Fails if the
// buffers don't have those sizes, as with models that don't match each other.
absl::Status ConcatenateEmbeddingAndActivation(
    const std::vector<float>& embedding, TensorBuffer& activations, int row,
    TensorBuffer& output) {
  RET_CHECK_GE(row, 0);
  const size_t chunk_size_bytes = embedding.size() * sizeof(float);
  LITERT_ASSIGN_OR_RETURN(const size_t output_size, output.PackedSize());
  LITERT_ASSIGN_OR_RETURN(const size_t activations_size,
                          activations.PackedSize());
  if (output_size != 2 * chunk_size_bytes ||
      activations_size < (static_cast<size_t>(row) + 1) * chunk_size_bytes) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The MTP drafter input of ", output_size,
        " bytes must hold an embedding and an activation of ", chunk_size_bytes,
        " bytes each, with the activation read from row ", row, " of ",
        activations_size, " bytes of activations."));
  }
  LITERT_ASSIGN_OR_RETURN(
      auto output_lock_and_addr,
      TensorBufferScopedLock::Create(output, TensorBuffer::LockMode::kWrite));
  memcpy(static_cast<char*>(output_lock_and_addr.second), embedding.data(),
         chunk_size_bytes);

  LITERT_ASSIGN_OR_RETURN(auto activations_lock_and_addr,
                          TensorBufferScopedLock::Create(
                              activations, TensorBuffer::LockMode::kRead));
  memcpy(static_cast<char*>(output_lock_and_addr.second) + chunk_size_bytes,
         static_cast<const char*>(activations_lock_and_addr.second) +
             row * chunk_size_bytes,
         chunk_size_bytes);
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::unique_ptr<SequentialMtpDraftProposer>>
SequentialMtpDraftProposer::Create(const MtpDraftProposerParams& params) {
  RET_CHECK_GE(params.verify_width, 2)
      << "The verify pass has no room for a draft.";
  const LlmExecutorSettings& executor_settings = params.executor_settings;
  const Backend backend = executor_settings.GetBackend();
  // Like the static executor, keep the logits in fp32 unless a GPU sampler
  // reads them: the GPU writes fp32 logits when the sampler runs on the CPU.
  ABSL_ASSIGN_OR_RETURN(const Backend sampler_backend,
                        GetSamplerBackend(executor_settings));
  const bool use_fp16_precision =
      executor_settings.UsesGpuFp16Buffers() && sampler_backend == Backend::GPU;

  ABSL_ASSIGN_OR_RETURN(
      MtpDrafterSignatureRunner drafter,
      MtpDrafterSignatureRunner::Create(params.env, params.drafter_model,
                                        /*signature_index=*/0,
                                        /*fp16_logits=*/use_fp16_precision));

  ActivationDataType logits_data_type;
  int vocab_size;
  {
    auto logits = drafter.GetOutputBuffer("logits");
    if (!logits.ok()) {
      return absl::InvalidArgumentError("The MTP drafter has no logits.");
    }
    LITERT_ASSIGN_OR_RETURN(auto logits_type, (*logits)->TensorType());
    if (logits_type.ElementType() == ElementType::Float16) {
      logits_data_type = ActivationDataType::FLOAT16;
    } else if (logits_type.ElementType() == ElementType::Float32) {
      logits_data_type = ActivationDataType::FLOAT32;
    } else {
      return absl::InvalidArgumentError("Unsupported drafter logits type");
    }
    // The drafter logits shape is [batch, seq, vocab].
    const auto& logits_dims = logits_type.Layout().Dimensions();
    RET_CHECK_EQ(logits_dims.size(), 3);
    vocab_size = logits_dims[2];
  }
  // The drafted tokens are verified by the base model and masked by the same
  // constraint, so the drafter and the base model must share a vocabulary.
  if (vocab_size != params.vocab_size) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The vocabulary size of the MTP drafter (", vocab_size,
        ") differs from the base model's (", params.vocab_size, ")."));
  }
  // The verify pass covers the token before the drafted tokens.
  const int num_drafts = params.verify_width - 1;

  for (absl::string_view input_name : {"activations", "input_pos"}) {
    ABSL_RETURN_IF_ERROR(drafter.GetInputBuffer(input_name).status());
  }

  // A run takes float32 values, which the proposer copies as they are.
  {
    LITERT_ASSIGN_OR_RETURN(auto activations_type,
                            drafter.signature().InputTensorType("activations"));
    if (activations_type.ElementType() != ElementType::Float32) {
      return absl::InvalidArgumentError(
          "Unsupported drafter activations type: must be float32");
    }
  }

  {
    LITERT_ASSIGN_OR_RETURN(
        auto projected_activations_type,
        drafter.signature().OutputTensorType("projected_activations"));
    if (projected_activations_type.ElementType() != ElementType::Float32) {
      return absl::InvalidArgumentError(
          "Unsupported drafter projected activations type: must be float32");
    }
  }

  std::unique_ptr<Sampler> sampler;
  if (executor_settings.GetSamplerFactoryForTesting()) {
    ABSL_ASSIGN_OR_RETURN(TensorBuffer * logits,
                          drafter.GetOutputBuffer("logits"));
    sampler = executor_settings.GetSamplerFactoryForTesting()(
        logits_data_type, *logits, drafter.input_buffers());
  } else {
    // On NVIDIA's TensorRT-RTX backend (Backend::NPU) the argmax runs on the
    // device next to the logits; elsewhere this is CreateSampler().
    ABSL_ASSIGN_OR_RETURN(
        sampler, CreateMtpGreedySampler(backend, /*output_heads=*/1,
                                        GreedySamplerParams(), params.env,
                                        /*sequence_size=*/1, vocab_size,
                                        logits_data_type));
  }

  LITERT_ASSIGN_OR_RETURN(auto id_tensor, CreateTensorBuffer<int32_t>({1, 1}));

  ABSL_ASSIGN_OR_RETURN(auto signatures, GetModelSignaturesFromInputOutputNames(
                                             drafter.signature().InputNames(),
                                             drafter.signature().OutputNames(),
                                             /*strict=*/false));

  ABSL_ASSIGN_OR_RETURN(auto mask_runner,
                        LiteRtLogitMaskRunner::Create(
                            params.env, GetHwAcceleratorForBackend(backend)));

  auto attn_params = GetAttentionMaskParams(params.executor_metadata);
  // Give the fp16-safe mask value only with fp16 with fp32 accumulation; the
  // mask value for every other activation type stays as it was.
  attn_params.use_fp16_mask_value =
      executor_settings.UsesGpuFp16WithFp32Accum();

  return absl::WrapUnique(new SequentialMtpDraftProposer(
      std::move(drafter), params.embedding_manager, std::move(sampler),
      std::move(id_tensor), std::move(mask_runner), std::move(signatures),
      attn_params, num_drafts));
}

absl::Status SequentialMtpDraftProposer::PrepareInputs(
    int position, const LitertState& state) {
  ABSL_RETURN_IF_ERROR(drafter_.BindKvCache(state));

  // The drafter runs at the position of the last token of the base model's
  // context, the one before the pending token.
  const int context_end = position - 1;
  ABSL_ASSIGN_OR_RETURN(TensorBuffer * input_pos,
                        drafter_.GetInputBuffer("input_pos"));
  LITERT_RETURN_IF_ERROR(
      input_pos->Write<int32_t>(absl::MakeConstSpan(&context_end, 1)));
  if (signatures_.input_attn_mask.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        TensorBuffer * mask,
        drafter_.GetInputBuffer(*signatures_.input_attn_mask));
    ABSL_RETURN_IF_ERROR(
        InitializeAndFillAttentionMask(*mask, attn_params_.use_fp16_mask_value,
                                       /*start_timestep=*/context_end,
                                       /*steps=*/1, attn_params_.global_type));
  }
  if (signatures_.input_attn_mask_local.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        TensorBuffer * mask,
        drafter_.GetInputBuffer(*signatures_.input_attn_mask_local));
    ABSL_RETURN_IF_ERROR(InitializeAndFillAttentionMask(
        *mask, attn_params_.use_fp16_mask_value,
        /*start_timestep=*/context_end,
        /*steps=*/1, attn_params_.local_type,
        /*token_ids=*/std::nullopt, attn_params_.sliding_window_size,
        RingBufferAttentionMaskMode::kDecode));
  }
  if (signatures_.input_int32_param.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        TensorBuffer * param_tensor,
        drafter_.GetInputBuffer(*signatures_.input_int32_param));
    ABSL_RETURN_IF_ERROR(FillSingleBufferCacheParamTensor(
        *param_tensor, context_end, /*update_length=*/1));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<int>> SequentialMtpDraftProposer::Propose(
    const MtpDraftRequest& request) {
  ABSL_RETURN_IF_ERROR(PrepareInputs(request.position, request.state));
  ABSL_ASSIGN_OR_RETURN(TensorBuffer * drafter_input,
                        drafter_.GetInputBuffer("activations"));
  ABSL_ASSIGN_OR_RETURN(TensorBuffer * logits,
                        drafter_.GetOutputBuffer("logits"));
  ABSL_ASSIGN_OR_RETURN(TensorBuffer * projected_activations,
                        drafter_.GetOutputBuffer("projected_activations"));

  std::vector<int> drafted_tokens;
  drafted_tokens.reserve(num_drafts_);
  // What the next run takes: the token before the one it drafts, and the
  // activation that goes with it.
  int previous_token = request.pending_token;
  TensorBuffer* activations = &request.activations;
  int activations_row = request.activations_row;
  std::vector<float> embedding;
  for (int i = 0; i < num_drafts_; ++i) {
    // The input is the embedding [hidden_size] followed by the activation
    // [hidden_size].
    ABSL_RETURN_IF_ERROR(
        embedding_manager_.LookupDecode(previous_token, embedding));
    ABSL_RETURN_IF_ERROR(ConcatenateEmbeddingAndActivation(
        embedding, *activations, activations_row, *drafter_input));

    // The run comes only now because it clears the events of the output
    // buffers: after the first step, the concatenation above reads the
    // previous step's projected activations, and its lock waits on their
    // event for the previous step to finish writing them.
    ABSL_RETURN_IF_ERROR(drafter_.Run(request.run_options_factory));

    if (request.constraint_states != nullptr) {
      ABSL_ASSIGN_OR_RETURN(const LogitMask* mask,
                            request.constraint_states->NextMask());
      ABSL_RETURN_IF_ERROR(mask_runner_->Apply(*logits, mask));
    }

    // The drafter samples greedily, which ignores the uniforms.
    constexpr float kDrafterUniforms[] = {0.0f};
    ABSL_RETURN_IF_ERROR(sampler_->SampleToIdAndScoreBuffer(
        *logits, id_tensor_, /*scores_tensor=*/nullptr, kDrafterUniforms));
    LITERT_ASSIGN_OR_RETURN(auto id_vector,
                            CopyFromTensorBuffer<int32_t>(id_tensor_));
    RET_CHECK_EQ(id_vector.size(), 1);
    const int drafted_token = id_vector[0];
    drafted_tokens.push_back(drafted_token);

    if (request.constraint_states != nullptr) {
      ABSL_RETURN_IF_ERROR(request.constraint_states->Append(drafted_token));
    }

    previous_token = drafted_token;
    activations = projected_activations;
    activations_row = 0;
  }
  return drafted_tokens;
}

}  // namespace litert::lm
