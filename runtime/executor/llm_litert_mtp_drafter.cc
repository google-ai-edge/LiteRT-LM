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

#include "runtime/executor/llm_litert_mtp_drafter.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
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
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/mtp_draft_proposer.h"
#include "runtime/executor/nvidia_mtp_drafter_support.h"
#include "runtime/executor/sequential_mtp_draft_proposer.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {

namespace {

constexpr bool kEnableMtpDrafterLogs = false;

#define MTP_DRAFTER_LOG() \
  ABSL_LOG_IF(INFO, kEnableMtpDrafterLogs) << "MTP Drafter - "

constexpr absl::string_view kVerifySignatureRunner = "verify";

// Creates the proposer for the drafter model of `params`. This is the one
// place that lists the kinds of drafter model.
absl::StatusOr<std::unique_ptr<MtpDraftProposer>> CreateDraftProposer(
    const MtpDraftProposerParams& params) {
  return SequentialMtpDraftProposer::Create(params);
}

}  // namespace

absl::Status UpdateCompilationOptions(
    const LlmExecutorSettings& executor_settings,
    litert::Options& compilation_options) {
  switch (executor_settings.GetBackend()) {
    case Backend::GPU: {
      LITERT_ASSIGN_OR_RETURN(auto& gpu_compilation_options,
                              compilation_options.GetGpuOptions());
      gpu_compilation_options.AddExternalTensorPattern("kv_cache_");
      gpu_compilation_options.AddBufferStorageTensorPattern("kv_cache_");
      gpu_compilation_options.AddExternalTensorPattern("param_tensor");
      gpu_compilation_options.AddBufferStorageTensorPattern("param_tensor");
      break;
    }
    case Backend::CPU:
    case Backend::NPU: {
      break;
    }
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported backend: ", executor_settings.GetBackend()));
  }

  return absl::OkStatus();
}
LlmLiteRtMtpDrafter::~LlmLiteRtMtpDrafter() {
  ABSL_VLOG(1) << "Num drafted tokens: " << num_drafted_tokens_;
  ABSL_VLOG(1) << "Num verified tokens: " << num_verified_tokens_;
  if (num_drafted_tokens_ > 0) {
    ABSL_LOG(INFO) << "MTP Drafter - Success rate: "
                   << static_cast<double>(num_verified_tokens_) /
                          num_drafted_tokens_;
  }
}

absl::StatusOr<std::unique_ptr<LlmLiteRtMtpDrafter>>
LlmLiteRtMtpDrafter::Create(
    Environment& env, ModelResources& resources,
    const LlmExecutorSettings& executor_settings, CompiledModel& base_model,
    EmbeddingLookupManager& embedding_manager,
    std::optional<std::reference_wrapper<EmbeddingLookupManager>> ple_manager,
    const proto::ExecutorMetadata* executor_metadata,
    LlmLiteRtVerifier::PassRunner verify_pass_runner) {
  ActivationDataType activation_data_type =
      executor_settings.GetActivationDataType().value_or(
          ActivationDataType::FLOAT16);
  auto cache_suffix = std::string(ExecutorSettingsBase::GetCacheModelName(
      ExecutorSettingsBase::CacheModel::kMtpDrafter));
  // The selected signatures name signatures of the base model. The drafter
  // model has its own, and compiles all of them.
  LlmExecutorSettings drafter_settings = executor_settings;
  drafter_settings.SetSelectedSignatures({});
  ABSL_ASSIGN_OR_RETURN(
      auto compilation_options,
      CreateCompilationOptions(drafter_settings, activation_data_type,
                               /*signatures=*/std::nullopt,
                               /*cache_suffix=*/cache_suffix, &resources));
  ABSL_RETURN_IF_ERROR(
      UpdateCompilationOptions(executor_settings, compilation_options));
  ABSL_RETURN_IF_ERROR(SetExternalWeightOptions(
      resources, proto::LlmMetadata::TF_LITE_MTP_DRAFTER, compilation_options));
  ABSL_ASSIGN_OR_RETURN(
      auto model,
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
  ABSL_RETURN_IF_ERROR(AddNvidiaSharedValueCacheOptions(
      executor_settings.GetBackend(), *model, base_model, compilation_options));
  LITERT_ASSIGN_OR_RETURN(
      auto compiled_model,
      CompiledModel::Create(env, model->Get(), compilation_options));
  ABSL_ASSIGN_OR_RETURN(
      auto base_model_desc,
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE));

  return Create(env, std::move(compiled_model), executor_settings, base_model,
                *base_model_desc, embedding_manager, ple_manager,
                executor_metadata, std::move(verify_pass_runner));
}

absl::StatusOr<std::unique_ptr<LlmLiteRtMtpDrafter>>
LlmLiteRtMtpDrafter::Create(
    Environment& env, CompiledModel mtp_drafter_model,
    const LlmExecutorSettings& executor_settings, CompiledModel& base_model,
    const Model& base_model_desc, EmbeddingLookupManager& embedding_manager,
    std::optional<std::reference_wrapper<EmbeddingLookupManager>> ple_manager,
    const proto::ExecutorMetadata* executor_metadata,
    LlmLiteRtVerifier::PassRunner verify_pass_runner) {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<LlmLiteRtVerifier> verifier,
      LlmLiteRtVerifier::Create(
          env, base_model, kVerifySignatureRunner, executor_settings,
          &embedding_manager,
          ple_manager.has_value() ? &ple_manager->get() : nullptr,
          executor_metadata, std::move(verify_pass_runner)));
  // The verify pass covers the pending token and the drafted tokens.
  if (verifier->width() < 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "MTP drafting needs a verify signature of width 2 or more, got ",
        verifier->width(), "."));
  }
  {
    ABSL_ASSIGN_OR_RETURN(TensorBuffer * verifier_activations,
                          verifier->GetOutputBuffer("activations"));
    LITERT_ASSIGN_OR_RETURN(auto verifier_activations_type,
                            verifier_activations->TensorType());
    if (verifier_activations_type.ElementType() != ElementType::Float32) {
      return absl::InvalidArgumentError(
          "Unsupported verifier activations type: must be float32");
    }
  }

  // The proposer keeps a reference to the drafter model, so the model moves to
  // its final address first.
  auto drafter_model =
      std::make_unique<CompiledModel>(std::move(mtp_drafter_model));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<MtpDraftProposer> proposer,
                        CreateDraftProposer(MtpDraftProposerParams{
                            .env = env,
                            .drafter_model = *drafter_model,
                            .executor_settings = executor_settings,
                            .embedding_manager = embedding_manager,
                            .executor_metadata = executor_metadata,
                            .verify_width = verifier->width(),
                            .vocab_size = verifier->vocab_size(),
                        }));
  return absl::WrapUnique(
      new LlmLiteRtMtpDrafter(std::move(drafter_model), std::move(proposer),
                              base_model, std::move(verifier)));
}

absl::Status LlmLiteRtMtpDrafter::UpdateVerifierSamplerConfig(
    const proto::SamplerParameters& sampler_params) {
  return verifier_->UpdateSamplerConfig(sampler_params);
}

absl::Status LlmLiteRtMtpDrafter::SetLenience(float lenience) {
  if (!(lenience >= 0.0f && lenience <= 1.0f)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Speculative lenience must be in [0, 1], got ", lenience));
  }
  lenience_ = lenience;
  return absl::OkStatus();
}

absl::StatusOr<std::vector<std::vector<int>>> LlmLiteRtMtpDrafter::Draft(
    int position, int token_id, std::optional<TensorBuffer> activations,
    StateInterface& state, RandomState* absl_nullable random_state,
    ConstrainedDecoder* constrained_decoder) {
  // Fails before anything changes if the round would draw without the
  // session's random state.
  std::optional<LlmLiteRtVerifier::Lenience> lenience;
  if (lenience_ > 0.0f) {
    if (random_state == nullptr) {
      return absl::FailedPreconditionError(
          "Lenient MTP rounds need the session's random state.");
    }
    lenience.emplace(
        LlmLiteRtVerifier::Lenience{lenience_, random_state->drafter_lenience});
  }
  if (random_state == nullptr &&
      SamplingDrawsUniforms(verifier_->sampler_params())) {
    return absl::FailedPreconditionError(
        "Sampled MTP rounds need the session's random state.");
  }
  auto* litert_state = dynamic_cast<LitertState*>(&state);
  RET_CHECK(litert_state != nullptr);

  // The activation of the row that sampled `token_id`: the caller's, of a
  // decode step, or else that of the last verify pass.
  TensorBuffer* pending_activations;
  int pending_activations_row = 0;
  if (activations.has_value()) {
    pending_activations = &*activations;
  } else {
    if (last_verified_token_id_idx_ < 0) {
      return absl::FailedPreconditionError(
          "The first MTP round needs the activations of a decode step.");
    }
    ABSL_ASSIGN_OR_RETURN(pending_activations,
                          verifier_->GetOutputBuffer("activations"));
    pending_activations_row = last_verified_token_id_idx_;
  }

  // The constraint states along the drafted tokens, which give the masks of
  // the drafting steps and of the verify pass. Like a decode step, the round
  // starts by feeding `token_id` to the decoder's state.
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
  DraftConstraintStates* constraint_states_ptr =
      constraint_states.has_value() ? &*constraint_states : nullptr;

  // The drafter reads the KV cache as the last run of the base model left it.
  const absl::Time draft_start = absl::Now();
  ABSL_ASSIGN_OR_RETURN(std::vector<int> drafted_tokens,
                        proposer_->Propose(MtpDraftRequest{
                            .position = position,
                            .pending_token = token_id,
                            .activations = *pending_activations,
                            .activations_row = pending_activations_row,
                            .state = *litert_state,
                            .constraint_states = constraint_states_ptr,
                            .run_options_factory = run_options_factory_,
                        }));
  const absl::Duration drafting_time = absl::Now() - draft_start;
  const int num_drafted_tokens = static_cast<int>(drafted_tokens.size());
  // The verify pass has room for the pending token and `width - 1` drafts. It
  // would accept a further draft without decoding the bonus token.
  RET_CHECK_LT(num_drafted_tokens, verifier_->width());

  LITERT_ASSIGN_OR_RETURN(
      auto state_buffers,
      litert_state->GetStateBuffers(base_model_, verifier_->signature_key()));
  const absl::Time verify_start = absl::Now();
  ABSL_ASSIGN_OR_RETURN(
      VerifyPassResult pass,
      verifier_->Verify(
          position, token_id, drafted_tokens, state_buffers,
          constraint_states_ptr,
          random_state != nullptr ? &random_state->sampling : nullptr,
          lenience));
  litert_state->CommitRun();
  const absl::Duration verify_time = absl::Now() - verify_start;

  // The pass takes all the drafted tokens, so it always decodes a bonus token.
  RET_CHECK(pass.outcome.next_token.has_value());
  const int num_correct_tokens = pass.outcome.num_accepted;
  const int bonus_token = *pass.outcome.next_token;
  last_verified_token_id_idx_ = num_correct_tokens;

  // The decoder follows the accepted draft tokens. The bonus token is the new
  // pending token, which the next step feeds to it.
  if (constrained_decoder != nullptr) {
    ABSL_RETURN_IF_ERROR(
        constrained_decoder->SetState(0, std::move(pass.constraint_state)));
  }

  MTP_DRAFTER_LOG() << "drafted_tokens: "
                    << absl::StrJoin(drafted_tokens, ", ");
  MTP_DRAFTER_LOG() << "bonus_token: " << bonus_token;
  MTP_DRAFTER_LOG() << "num_correct_tokens: " << num_correct_tokens;

  // The first token comes from the decode output and is always correct.
  std::vector<int> output_tokens = std::move(drafted_tokens);
  output_tokens.resize(num_correct_tokens);
  output_tokens.push_back(bonus_token);
  num_drafted_tokens_ += num_drafted_tokens;
  num_verified_tokens_ += num_correct_tokens;
  last_round_stats_ = MtpRoundStats{
      .drafted_tokens = num_drafted_tokens,
      .accepted_tokens = num_correct_tokens,
      .emitted_tokens = num_correct_tokens + 1,
      .lenient_accepted_tokens = pass.outcome.num_lenient_accepted,
      .drafting_time = drafting_time,
      .verify_time = verify_time,
  };

  MTP_DRAFTER_LOG() << "drafter output: " << absl::StrJoin(output_tokens, ", ");
  MTP_DRAFTER_LOG() << "--------------------------------------------------";

  return std::vector<std::vector<int>>{std::move(output_tokens)};
}

}  // namespace litert::lm
