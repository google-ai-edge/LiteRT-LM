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

#include "runtime/executor/nvidia/stateful_mtp/stateful_mtp_drafter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_requirements.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampling_uniforms.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/executor/llm_litert_mtp_drafter.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/nvidia/speculative_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/state_digest.h"
#include "runtime/executor/nvidia/stateful_mtp/ring_attention_mask.h"
#include "runtime/executor/nvidia/stateful_mtp/rolling_state_verifier.h"
#include "runtime/executor/nvidia/stateful_mtp/verify_prepare_bridge.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/nvidia_mtp_drafter_support.h"
#include "runtime/executor/run_options.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/status_macros.h"

namespace litert::lm::nvidia {
namespace {

constexpr absl::string_view kStepSignature = "mtp_step";
constexpr absl::string_view kPrimeSignature = "mtp_prime";
constexpr absl::string_view kEmbeddingsInput = "embeddings";
constexpr absl::string_view kHiddenInput = "hidden";
constexpr absl::string_view kInputPosInput = "input_pos";
constexpr absl::string_view kCacheSlotInput = "cache_slot";
constexpr absl::string_view kMaskInput = "mask";
constexpr absl::string_view kDraftIdsOutput = "draft_ids";
constexpr absl::string_view kProjectedOutput = "projected";
constexpr absl::string_view kTargetHiddenOutput = "mtp_hidden";
constexpr absl::string_view kMtpKvPrefix = "mtp_kv";
constexpr absl::string_view kVerifyPrefix = "verify";

constexpr char kEnvDraftTokens[] = "LITERT_NVIDIA_MTP_DRAFT_TOKENS";
constexpr char kEnvPromptRows[] = "LITERT_NVIDIA_MTP_PROMPT_ROWS";
constexpr char kEnvKvInPlace[] = "LITERT_NVIDIA_MTP_KV_IN_PLACE";
constexpr char kEnvRingGuard[] = "LITERT_NVIDIA_MTP_RING_GUARD";
constexpr char kEnvPolicyStats[] = "LITERT_NVIDIA_MTP_POLICY_STATS";
constexpr char kEnvStateDigest[] = "LITERT_NVIDIA_MTP_STATE_DIGEST";

absl::StatusOr<std::optional<int>> ParseOptionalEnvInt(const char* name,
                                                       int min_value) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return std::nullopt;
  int value = 0;
  if (!absl::SimpleAtoi(raw, &value) || value < min_value) {
    return absl::InvalidArgumentError(
        absl::StrCat("Environment variable ", name, " must be >= ", min_value,
                     ", got '", raw, "'."));
  }
  return value;
}

absl::StatusOr<std::optional<bool>> ParseOptionalEnvBool(const char* name) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return std::nullopt;
  if (absl::string_view(raw) == "1") return true;
  if (absl::string_view(raw) == "0") return false;
  return absl::InvalidArgumentError(absl::StrCat(
      "Environment variable ", name, " must be '0' or '1', got '", raw, "'."));
}

struct DrafterSignatureShape {
  int rows = 0;
  int embed_dim = 0;
  int hidden_dim = 0;
  int ring_size = 0;
  std::vector<std::string> kv_names;
};

absl::Status ValidateRequiredTensors(const SimpleSignature& sig,
                                     std::vector<std::string>& kv_names_out) {
  const std::vector<absl::string_view> input_names = sig.InputNames();
  const std::vector<absl::string_view> output_names = sig.OutputNames();
  absl::flat_hash_set<absl::string_view> inputs(input_names.begin(),
                                                input_names.end());
  absl::flat_hash_set<absl::string_view> outputs(output_names.begin(),
                                                 output_names.end());
  for (absl::string_view req : {kEmbeddingsInput, kHiddenInput, kInputPosInput,
                                kCacheSlotInput, kMaskInput}) {
    if (!inputs.contains(req)) {
      return absl::FailedPreconditionError(
          absl::StrCat("Signature ", sig.Key(), " missing input ", req, "."));
    }
  }
  for (absl::string_view req : {kDraftIdsOutput, kProjectedOutput}) {
    if (!outputs.contains(req)) {
      return absl::FailedPreconditionError(
          absl::StrCat("Signature ", sig.Key(), " missing output ", req, "."));
    }
  }
  kv_names_out.clear();
  for (absl::string_view name : input_names) {
    if (absl::StartsWith(name, kMtpKvPrefix)) {
      if (!outputs.contains(name)) {
        return absl::FailedPreconditionError(absl::StrCat(
            "Signature ", sig.Key(), " KV input lacks output: ", name, "."));
      }
      kv_names_out.emplace_back(name);
    }
  }
  absl::c_sort(kv_names_out);
  if (kv_names_out.empty()) {
    return absl::FailedPreconditionError(
        absl::StrCat("Signature ", sig.Key(), " has no mtp_kv* inputs."));
  }
  return absl::OkStatus();
}

absl::StatusOr<DrafterSignatureShape> InspectDrafterSignature(
    const SimpleSignature& sig) {
  DrafterSignatureShape shape;
  ABSL_RETURN_IF_ERROR(ValidateRequiredTensors(sig, shape.kv_names));

  LITERT_ASSIGN_OR_RETURN(RankedTensorType emb_type,
                          sig.InputTensorType(kEmbeddingsInput));
  const auto emb_dims = emb_type.Layout().Dimensions();
  if (emb_dims.size() != 3 || emb_dims[0] != 1 || emb_dims[1] < 1 ||
      emb_dims[2] < 1) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Signature ", sig.Key(), " embeddings must be [1, R, D]."));
  }
  shape.rows = static_cast<int>(emb_dims[1]);
  shape.embed_dim = static_cast<int>(emb_dims[2]);

  LITERT_ASSIGN_OR_RETURN(RankedTensorType hidden_type,
                          sig.InputTensorType(kHiddenInput));
  const auto hidden_dims = hidden_type.Layout().Dimensions();
  if (hidden_dims.size() != 3 || hidden_dims[0] != 1 ||
      hidden_dims[1] != shape.rows || hidden_dims[2] < 1 ||
      hidden_type.ElementType() != ElementType::Float32) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Signature ", sig.Key(), " hidden must be float32 [1, R, H]."));
  }
  shape.hidden_dim = static_cast<int>(hidden_dims[2]);

  LITERT_ASSIGN_OR_RETURN(RankedTensorType proj_type,
                          sig.OutputTensorType(kProjectedOutput));
  const auto proj_dims = proj_type.Layout().Dimensions();
  if (proj_dims.size() != 3 || proj_dims[0] != 1 ||
      proj_dims[1] != shape.rows || proj_dims[2] != shape.hidden_dim ||
      proj_type.ElementType() != ElementType::Float32) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Signature ", sig.Key(), " projected must match hidden [1, R, H]."));
  }

  LITERT_ASSIGN_OR_RETURN(RankedTensorType mask_type,
                          sig.InputTensorType(kMaskInput));
  const auto mask_dims = mask_type.Layout().Dimensions();
  if (mask_dims.size() != 4 || mask_dims[2] != shape.rows || mask_dims[3] < 1) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Signature ", sig.Key(), " mask must be [1, 1, R, ring]."));
  }
  shape.ring_size = static_cast<int>(mask_dims[3]);
  return shape;
}

TensorBuffer& MustFindBuffer(
    absl::flat_hash_map<std::string, TensorBuffer>& map,
    absl::string_view key) {
  return map.find(key)->second;
}

absl::Status CollectSignatureSupportedTypes(
    const CompiledModel& mtp_model, absl::string_view signature_key,
    absl::Span<const std::string> kv_names,
    std::vector<std::vector<TensorBufferType>>& in_types,
    std::vector<std::vector<TensorBufferType>>& out_types) {
  in_types.clear();
  out_types.clear();
  in_types.reserve(kv_names.size());
  out_types.reserve(kv_names.size());
  for (const std::string& kv_name : kv_names) {
    LITERT_ASSIGN_OR_RETURN(
        TensorBufferRequirements in_req,
        mtp_model.GetInputBufferRequirements(signature_key, kv_name));
    LITERT_ASSIGN_OR_RETURN(std::vector<TensorBufferType> in_supported,
                            in_req.SupportedTypes());
    in_types.push_back(std::move(in_supported));

    LITERT_ASSIGN_OR_RETURN(
        TensorBufferRequirements out_req,
        mtp_model.GetOutputBufferRequirements(signature_key, kv_name));
    LITERT_ASSIGN_OR_RETURN(std::vector<TensorBufferType> out_supported,
                            out_req.SupportedTypes());
    out_types.push_back(std::move(out_supported));
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status CheckDrafterKvBufferCompatibility(
    absl::Span<const DrafterKvBufferCheck> checks, bool has_prime) {
  std::vector<StateBufferCompatibilityCheck> step_checks;
  step_checks.reserve(checks.size());
  for (const DrafterKvBufferCheck& check : checks) {
    step_checks.push_back(StateBufferCompatibilityCheck{
        .tensor_name = check.tensor_name,
        .state_type = check.kv_type,
        .input_supported_types = check.step_input_supported_types,
        .output_supported_types = check.step_output_supported_types,
    });
  }
  ABSL_RETURN_IF_ERROR(
      CheckStateBufferCompatibility(kStepSignature, step_checks));

  if (!has_prime) return absl::OkStatus();
  std::vector<StateBufferCompatibilityCheck> prime_checks;
  prime_checks.reserve(checks.size());
  for (const DrafterKvBufferCheck& check : checks) {
    prime_checks.push_back(StateBufferCompatibilityCheck{
        .tensor_name = check.tensor_name,
        .state_type = check.kv_type,
        .input_supported_types = check.prime_input_supported_types,
        .output_supported_types = check.prime_output_supported_types,
    });
  }
  return CheckStateBufferCompatibility(kPrimeSignature, prime_checks);
}

absl::StatusOr<StatefulMtpPolicyOptions> StatefulMtpPolicyOptionsFromEnv() {
  StatefulMtpPolicyOptions options;
  ABSL_ASSIGN_OR_RETURN(std::optional<bool> log_stats,
                        ParseOptionalEnvBool(kEnvPolicyStats));
  options.log_stats = log_stats.value_or(false);
  ABSL_ASSIGN_OR_RETURN(std::optional<bool> state_digest,
                        ParseOptionalEnvBool(kEnvStateDigest));
  options.state_digest = state_digest.value_or(false);
  return options;
}

bool IsStatefulMtpDrafterModel(const Model& drafter_model) {
  auto sig_or = drafter_model.FindSignature(kStepSignature);
  if (!sig_or.HasValue()) return false;
  std::vector<std::string> kv_names;
  return ValidateRequiredTensors(*sig_or, kv_names).ok();
}

absl::Status PrepareStatefulMtpBaseSettings(
    ModelResources& resources, LlmExecutorSettings& base_settings,
    std::optional<int> requested_draft_tokens) {
  const std::vector<std::string>& selected =
      base_settings.GetSelectedSignatures();
  if (selected.empty()) return absl::OkStatus();
  ABSL_ASSIGN_OR_RETURN(
      const Model* base_model,
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  ABSL_ASSIGN_OR_RETURN(const SelectedVerifySignature chosen,
                        SelectRollingVerifySignature(
                            *base_model, requested_draft_tokens, selected));
  std::vector<std::string> filtered;
  filtered.reserve(selected.size());
  for (const std::string& key : selected) {
    if (!absl::StartsWith(key, kVerifyPrefix) || key == chosen.key) {
      filtered.push_back(key);
    }
  }
  base_settings.SetSelectedSignatures(std::move(filtered));
  return absl::OkStatus();
}

SpeculativeDrafterKind StatefulMtpDrafterKind() {
  return SpeculativeDrafterKind{
      .name = "stateful_mtp",
      .matches = [](ModelResources& resources) -> bool {
        if (!resources.HasTFLiteModel(
                proto::LlmMetadata::TF_LITE_MTP_DRAFTER)) {
          return false;
        }
        auto model_or =
            resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_MTP_DRAFTER);
        return model_or.ok() && *model_or != nullptr &&
               IsStatefulMtpDrafterModel(**model_or);
      },
      .prepare_base_settings =
          [](ModelResources& resources,
             LlmExecutorSettings& base_settings) -> absl::Status {
        ABSL_ASSIGN_OR_RETURN(std::optional<int> requested_drafts,
                              ParseOptionalEnvInt(kEnvDraftTokens, 1));
        return PrepareStatefulMtpBaseSettings(resources, base_settings,
                                              requested_drafts);
      },
      .create = [](const SpeculativeDrafterHost& host)
          -> absl::StatusOr<std::unique_ptr<SpeculativeDrafter>> {
        StatefulMtpDrafterOptions options;
        ABSL_ASSIGN_OR_RETURN(options.requested_draft_tokens,
                              ParseOptionalEnvInt(kEnvDraftTokens, 1));
        ABSL_ASSIGN_OR_RETURN(std::optional<int> prompt_rows,
                              ParseOptionalEnvInt(kEnvPromptRows, 0));
        if (prompt_rows.has_value()) options.prompt_rows = *prompt_rows;
        ABSL_ASSIGN_OR_RETURN(options.kv_in_place,
                              ParseOptionalEnvBool(kEnvKvInPlace));
        ABSL_ASSIGN_OR_RETURN(std::optional<bool> ring_guard,
                              ParseOptionalEnvBool(kEnvRingGuard));
        if (ring_guard.has_value()) {
          options.verifier_options.enable_ring_guard = *ring_guard;
        }
        ABSL_ASSIGN_OR_RETURN(options.policy_options,
                              StatefulMtpPolicyOptionsFromEnv());
        return StatefulMtpDrafter::Create(host, options);
      },
  };
}

StatefulMtpDrafter::StatefulMtpDrafter(
    CompiledModel mtp_model, EmbeddingLookupManager& embedding_lookup,
    TensorBufferCopier& copier, std::unique_ptr<RollingStateVerifier> verifier,
    int num_draft_steps, int hidden_dim, int ring_size, int prompt_rows,
    bool kv_in_place, SignatureBuffers step,
    std::optional<SignatureBuffers> prime, std::vector<std::string> kv_names,
    std::vector<TensorBuffer> kv_bank_a, std::vector<TensorBuffer> kv_bank_b,
    const StatefulMtpPolicyOptions& policy_options,
    bool verify_prepare_requested,
    std::unique_ptr<VerifyPrepareHooks> owned_hooks,
    VerifyPrepareHooks* absl_nullable verify_prepare_hooks)
    : mtp_model_(std::move(mtp_model)),
      embedding_lookup_(embedding_lookup),
      copier_(copier),
      verifier_(std::move(verifier)),
      num_draft_steps_(num_draft_steps),
      hidden_dim_(hidden_dim),
      hidden_row_bytes_(static_cast<size_t>(hidden_dim) * sizeof(float)),
      ring_size_(ring_size),
      prompt_rows_(prompt_rows),
      kv_in_place_(kv_in_place),
      step_(std::move(step)),
      prime_(std::move(prime)),
      kv_names_(std::move(kv_names)),
      kv_bank_a_(std::move(kv_bank_a)),
      kv_bank_b_(std::move(kv_bank_b)),
      slot_pos_(static_cast<size_t>(ring_size), -1),
      policy_options_(policy_options),
      verify_prepare_requested_(verify_prepare_requested),
      owned_verify_prepare_hooks_(std::move(owned_hooks)),
      verify_prepare_hooks_(verify_prepare_hooks) {
  policy_stats_.rounds_by_drafts.assign(
      static_cast<size_t>(num_draft_steps) + 1, 0);
}

StatefulMtpDrafter::~StatefulMtpDrafter() {
  const TimingStats stats = timing_stats();
  ABSL_LOG(INFO) << "StatefulMtpDrafter timing: prime_runs=" << stats.prime_runs
                 << " step_runs=" << stats.step_runs
                 << " prompt_rows_primed=" << stats.prompt_rows_primed
                 << " rollbacks=" << stats.rollbacks << " rollback_ms="
                 << absl::ToDoubleMilliseconds(stats.rollback_time)
                 << " hidden_copy_ms="
                 << absl::ToDoubleMilliseconds(stats.hidden_copy_time)
                 << " host_fill_ms="
                 << absl::ToDoubleMilliseconds(stats.host_fill_time);
  if (policy_options_.log_stats || policy_options_.state_digest) {
    ABSL_LOG(INFO) << PolicyStatsSummary();
  }
}

std::string StatefulMtpDrafter::PolicyStatsSummary() const {
  const PolicyStats& stats = policy_stats_;
  // Rounds by their number of drafts, from one draft on.
  const absl::Span<const int64_t> rounds_by_drafts =
      absl::MakeConstSpan(stats.rounds_by_drafts).subspan(1);
  std::string summary = absl::StrCat(
      "StatefulMtpDrafter policy: rounds=", stats.rounds,
      " rounds_by_drafts=", absl::StrJoin(rounds_by_drafts, "/"),
      " verify=", verifier_->signature_key(), ":", stats.verify_passes, ":",
      absl::ToDoubleMilliseconds(stats.verify_time),
      " drafter_runs=", stats.drafter_runs,
      " drafter_ms=", absl::ToDoubleMilliseconds(stats.drafting_time),
      " round_ms=", absl::ToDoubleMilliseconds(stats.round_time),
      " emitted=", stats.emitted);
  if (policy_options_.state_digest) {
    absl::StrAppend(&summary,
                    " hidden_digest=", FormatHex64(hidden_digest_.value()),
                    " digest_rows=", digest_rows_);
  }
  if (verify_prepare_requested_) {
    absl::StrAppend(&summary, " verify_prepare=",
                    verify_prepare_hooks_ != nullptr ? "on" : "off",
                    " prepared_rounds=", prepared_rounds_,
                    " prepared_passes=", prepared_passes_,
                    " prepare_ms=", absl::ToDoubleMilliseconds(prepare_time_));
  }
  return summary;
}

void StatefulMtpDrafter::RecordRoundEvent(absl::string_view event) {
  if (policy_options_.round_events_for_testing != nullptr) {
    policy_options_.round_events_for_testing->emplace_back(event);
  }
}

absl::Status StatefulMtpDrafter::RecordHiddenDigest(
    int position, int num_rows, const TensorBuffer& hidden_buf) {
  if (!policy_options_.state_digest || num_rows <= 0) return absl::OkStatus();
  const size_t byte_count = static_cast<size_t>(num_rows) * hidden_row_bytes_;
  LITERT_ASSIGN_OR_RETURN(const size_t packed_size, hidden_buf.PackedSize());
  RET_CHECK_GE(packed_size, byte_count);
  LITERT_ASSIGN_OR_RETURN(auto lock_and_ptr,
                          TensorBufferScopedLock::Create<uint8_t>(
                              hidden_buf, TensorBuffer::LockMode::kRead));
  hidden_digest_.UpdateInt32(static_cast<int32_t>(position));
  hidden_digest_.UpdateInt32(static_cast<int32_t>(num_rows));
  hidden_digest_.UpdateBytes(lock_and_ptr.second, byte_count);
  digest_rows_ += num_rows;
  return absl::OkStatus();
}

StatefulMtpDrafter::TimingStats StatefulMtpDrafter::timing_stats() const {
  return TimingStats{
      .prime_runs = prime_runs_,
      .step_runs = step_runs_,
      .prompt_rows_primed = prompt_rows_primed_,
      .rollbacks = verifier_ != nullptr ? verifier_->rollbacks() : 0,
      .rollback_time = verifier_ != nullptr ? verifier_->rollback_time()
                                            : absl::ZeroDuration(),
      .hidden_copy_time = hidden_copy_time_,
      .host_fill_time = host_fill_time_,
  };
}

absl::StatusOr<std::unique_ptr<StatefulMtpDrafter>> StatefulMtpDrafter::Create(
    const SpeculativeDrafterHost& host,
    const StatefulMtpDrafterOptions& options) {
  if (host.copier == nullptr) {
    return absl::InvalidArgumentError(
        "StatefulMtpDrafter requires a non-null TensorBufferCopier.");
  }
  if (host.embedding_lookup == nullptr) {
    return absl::FailedPreconditionError(
        "StatefulMtpDrafter requires an embedding lookup manager.");
  }
  if (options.prompt_rows < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "prompt_rows must be >= 0, got ", options.prompt_rows, "."));
  }

  const ActivationDataType act_type =
      host.executor_settings.GetActivationDataType().value_or(
          ActivationDataType::FLOAT16);
  const std::string cache_suffix(ExecutorSettingsBase::GetCacheModelName(
      ExecutorSettingsBase::CacheModel::kMtpDrafter));
  LlmExecutorSettings drafter_settings = host.executor_settings;
  drafter_settings.SetSelectedSignatures({});
  ABSL_ASSIGN_OR_RETURN(
      Options compilation_options,
      CreateCompilationOptions(drafter_settings, act_type,
                               /*signatures=*/std::nullopt, cache_suffix,
                               &host.resources));
  ABSL_RETURN_IF_ERROR(
      UpdateCompilationOptions(host.executor_settings, compilation_options));
  ABSL_RETURN_IF_ERROR(SetExternalWeightOptions(
      host.resources, proto::LlmMetadata::TF_LITE_MTP_DRAFTER,
      compilation_options));
  ABSL_ASSIGN_OR_RETURN(
      const Model* drafter_model,
      host.resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
  ABSL_RETURN_IF_ERROR(AddNvidiaSharedValueCacheOptions(
      host.executor_settings.GetBackend(), *drafter_model, host.base_model,
      compilation_options));
  ABSL_ASSIGN_OR_RETURN(absl::string_view model_buf,
                        host.resources.GetTFLiteModelBuffer(
                            proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
  LITERT_ASSIGN_OR_RETURN(
      CompiledModel mtp_model,
      CompiledModel::Create(
          host.env,
          BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(model_buf.data()),
                             model_buf.size()),
          compilation_options));

  LITERT_ASSIGN_OR_RETURN(SimpleSignature step_sig,
                          mtp_model.FindSignature(kStepSignature));
  ABSL_ASSIGN_OR_RETURN(DrafterSignatureShape step_shape,
                        InspectDrafterSignature(step_sig));
  if (step_shape.rows != 1) {
    return absl::FailedPreconditionError(absl::StrCat(
        kStepSignature, " must take 1 row, got ", step_shape.rows, "."));
  }

  auto build_sig_buffers = [&](const SimpleSignature& sig,
                               int rows) -> absl::StatusOr<SignatureBuffers> {
    SignatureBuffers buffers;
    buffers.rows = rows;
    for (absl::string_view name : sig.InputNames()) {
      if (absl::StartsWith(name, kMtpKvPrefix)) continue;
      LITERT_ASSIGN_OR_RETURN(TensorBuffer buf,
                              mtp_model.CreateInputBuffer(sig.Key(), name));
      if (name == kHiddenInput || name == kEmbeddingsInput) {
        LITERT_RETURN_IF_ERROR(buf.Clear());
      }
      buffers.inputs.insert_or_assign(std::string(name), std::move(buf));
    }
    for (absl::string_view name : sig.OutputNames()) {
      if (absl::StartsWith(name, kMtpKvPrefix)) continue;
      LITERT_ASSIGN_OR_RETURN(TensorBuffer buf,
                              mtp_model.CreateOutputBuffer(sig.Key(), name));
      buffers.outputs.insert_or_assign(std::string(name), std::move(buf));
    }
    return buffers;
  };

  ABSL_ASSIGN_OR_RETURN(SignatureBuffers step_buffers,
                        build_sig_buffers(step_sig, step_shape.rows));

  std::optional<SignatureBuffers> prime_buffers;
  if (auto prime_sig_or = mtp_model.FindSignature(kPrimeSignature);
      prime_sig_or.HasValue()) {
    ABSL_ASSIGN_OR_RETURN(DrafterSignatureShape prime_shape,
                          InspectDrafterSignature(*prime_sig_or));
    if (prime_shape.embed_dim != step_shape.embed_dim ||
        prime_shape.hidden_dim != step_shape.hidden_dim ||
        prime_shape.ring_size != step_shape.ring_size ||
        prime_shape.kv_names != step_shape.kv_names) {
      return absl::FailedPreconditionError(
          "mtp_prime signature does not match mtp_step shapes or KV tensors.");
    }
    if (prime_shape.rows > 1) {
      ABSL_ASSIGN_OR_RETURN(prime_buffers,
                            build_sig_buffers(*prime_sig_or, prime_shape.rows));
    }
  }

  const bool kv_in_place = options.kv_in_place.value_or(
      host.executor_settings.GetBackend() == Backend::NPU);
  std::vector<TensorBuffer> kv_bank_a;
  std::vector<TensorBuffer> kv_bank_b;
  kv_bank_a.reserve(step_shape.kv_names.size());
  if (!kv_in_place) kv_bank_b.reserve(step_shape.kv_names.size());
  for (const std::string& kv_name : step_shape.kv_names) {
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer a, mtp_model.CreateInputBuffer(kStepSignature, kv_name));
    LITERT_RETURN_IF_ERROR(a.Clear());
    kv_bank_a.push_back(std::move(a));
    if (!kv_in_place) {
      LITERT_ASSIGN_OR_RETURN(
          TensorBuffer b, mtp_model.CreateInputBuffer(kStepSignature, kv_name));
      LITERT_RETURN_IF_ERROR(b.Clear());
      kv_bank_b.push_back(std::move(b));
    }
  }

  std::vector<TensorBufferType> kv_types;
  kv_types.reserve(kv_bank_a.size());
  for (const TensorBuffer& kv_buf : kv_bank_a) {
    LITERT_ASSIGN_OR_RETURN(TensorBufferType kv_type, kv_buf.BufferType());
    kv_types.push_back(kv_type);
  }
  std::vector<std::vector<TensorBufferType>> step_in_types;
  std::vector<std::vector<TensorBufferType>> step_out_types;
  ABSL_RETURN_IF_ERROR(CollectSignatureSupportedTypes(
      mtp_model, kStepSignature, step_shape.kv_names, step_in_types,
      step_out_types));
  std::vector<std::vector<TensorBufferType>> prime_in_types;
  std::vector<std::vector<TensorBufferType>> prime_out_types;
  if (prime_buffers.has_value()) {
    ABSL_RETURN_IF_ERROR(CollectSignatureSupportedTypes(
        mtp_model, kPrimeSignature, step_shape.kv_names, prime_in_types,
        prime_out_types));
  }
  std::vector<DrafterKvBufferCheck> kv_checks;
  kv_checks.reserve(step_shape.kv_names.size());
  for (size_t i = 0; i < step_shape.kv_names.size(); ++i) {
    kv_checks.push_back(DrafterKvBufferCheck{
        .tensor_name = step_shape.kv_names[i],
        .kv_type = kv_types[i],
        .step_input_supported_types = step_in_types[i],
        .step_output_supported_types = step_out_types[i],
        .prime_input_supported_types =
            prime_buffers.has_value() ? absl::MakeConstSpan(prime_in_types[i])
                                      : absl::Span<const TensorBufferType>(),
        .prime_output_supported_types =
            prime_buffers.has_value() ? absl::MakeConstSpan(prime_out_types[i])
                                      : absl::Span<const TensorBufferType>(),
    });
  }
  ABSL_RETURN_IF_ERROR(
      CheckDrafterKvBufferCompatibility(kv_checks, prime_buffers.has_value()));

  RollingStateVerifier::Options verifier_options = options.verifier_options;
  if (options.requested_draft_tokens.has_value()) {
    verifier_options.requested_draft_tokens = options.requested_draft_tokens;
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<RollingStateVerifier> verifier,
                        RollingStateVerifier::Create(host, verifier_options));

  ABSL_ASSIGN_OR_RETURN(TensorBuffer * target_hidden,
                        verifier->GetOutputBuffer(kTargetHiddenOutput));
  LITERT_ASSIGN_OR_RETURN(RankedTensorType th_type,
                          target_hidden->TensorType());
  const auto th_dims = th_type.Layout().Dimensions();
  if (th_dims.size() != 3 || th_dims[0] != 1 ||
      th_dims[1] != verifier->width() || th_dims[2] != step_shape.hidden_dim ||
      th_type.ElementType() != ElementType::Float32) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Target output ", kTargetHiddenOutput, " must be float32 [1, ",
        verifier->width(), ", ", step_shape.hidden_dim, "]."));
  }

  const int num_draft_steps = verifier->width() - 1;
  ABSL_LOG(INFO) << "StatefulMtpDrafter: drafts=" << num_draft_steps
                 << " verify=" << verifier->signature_key()
                 << " width=" << verifier->width() << " prime_rows="
                 << (prime_buffers.has_value() ? prime_buffers->rows : 0)
                 << " ring=" << step_shape.ring_size
                 << " kv_in_place=" << (kv_in_place ? 1 : 0)
                 << " prompt_rows=" << options.prompt_rows << " rollback="
                 << (verifier->rollback_mode() ==
                             RollingStateVerifier::RollbackMode::kReplay
                         ? "replay"
                         : "rows")
                 << " checkpoint_states=" << verifier->checkpoint_states();

  // The prepared verify pass has no option of its own here. It is asked for
  // where the verifier can prepare a pass, and taken where the copier also
  // defers runs; the two say what their own opt-ins said. A test gives the
  // interface in their place.
  std::unique_ptr<VerifyPrepareHooks> owned_verify_prepare_hooks;
  VerifyPrepareHooks* verify_prepare_hooks =
      options.policy_options.verify_prepare_hooks_for_testing;
  bool verify_prepare_requested = verify_prepare_hooks != nullptr;
  bool deferred_runs = verify_prepare_hooks != nullptr &&
                       verify_prepare_hooks->SupportsDeferredRuns();
  if (verify_prepare_hooks == nullptr &&
      verify_prepare_bridge::CanPrepare(*verifier)) {
    verify_prepare_requested = true;
    deferred_runs = verify_prepare_bridge::SupportsDeferredRuns(*host.copier);
    if (deferred_runs) {
      owned_verify_prepare_hooks = CreateVerifyPrepareHooks(*host.copier);
      verify_prepare_hooks = owned_verify_prepare_hooks.get();
    }
  }
  if (verify_prepare_requested) {
    const bool can_prepare = verify_prepare_hooks != nullptr &&
                             verify_prepare_hooks->CanPrepare(*verifier);
    ABSL_LOG(INFO) << "StatefulMtpDrafter: verify prepare: on (deferred runs "
                   << (deferred_runs ? 1 : 0) << ", verifiers that can prepare "
                   << (can_prepare ? 1 : 0) << " of 1)";
  }

  return absl::WrapUnique(new StatefulMtpDrafter(
      std::move(mtp_model), *host.embedding_lookup, *host.copier,
      std::move(verifier), num_draft_steps, step_shape.hidden_dim,
      step_shape.ring_size, options.prompt_rows, kv_in_place,
      std::move(step_buffers), std::move(prime_buffers),
      std::move(step_shape.kv_names), std::move(kv_bank_a),
      std::move(kv_bank_b), options.policy_options, verify_prepare_requested,
      std::move(owned_verify_prepare_hooks), verify_prepare_hooks));
}

void StatefulMtpDrafter::Reset() {
  std::fill(slot_pos_.begin(), slot_pos_.end(), -1);
  prefill_record_.reset();
  pending_verify_prime_.reset();
  primed_first_draft_.reset();
  primed_for_position_ = -1;
  primed_token_id_ = -1;
  primed_from_prime_ = false;
  primed_proj_row_ = 0;
}

absl::Status StatefulMtpDrafter::UpdateVerifierSamplerConfig(
    const proto::SamplerParameters& sampler_params) {
  return verifier_->UpdateSamplerConfig(sampler_params);
}

absl::Status StatefulMtpDrafter::SetLenience(float lenience) {
  if (std::isnan(lenience) || lenience < 0.0f || lenience > 1.0f) {
    return absl::InvalidArgumentError(
        absl::StrCat("Lenience must be in [0, 1], got ", lenience, "."));
  }
  lenience_ = lenience;
  return absl::OkStatus();
}

absl::Status StatefulMtpDrafter::OnPrefill(
    const absl::flat_hash_map<absl::string_view, TensorBuffer>&
        prefill_output_buffers,
    int start_step, absl::Span<const int> row_tokens, int next_token) {
  prefill_record_.reset();
  if (row_tokens.empty()) return absl::OkStatus();
  auto it = prefill_output_buffers.find(kTargetHiddenOutput);
  if (it == prefill_output_buffers.end()) return absl::OkStatus();
  LITERT_ASSIGN_OR_RETURN(TensorBuffer hidden_dup, it->second.Duplicate());
  prefill_record_.emplace(PrefillRecord{
      .mtp_hidden = std::move(hidden_dup),
      .start_step = start_step,
      .row_tokens = std::vector<int>(row_tokens.begin(), row_tokens.end()),
      .next_token = next_token,
  });
  return absl::OkStatus();
}

absl::Status StatefulMtpDrafter::StartMtp(
    bool use_prime, absl::Span<const int> positions,
    absl::Span<const int> tokens,
    absl::Span<const TensorBufferRegionCopy> hidden_copies, MtpRun& run) {
  RecordRoundEvent("StartMtp");
  if (use_prime) RET_CHECK(prime_.has_value());
  SignatureBuffers& sig = use_prime ? *prime_ : step_;
  const absl::string_view key = use_prime ? kPrimeSignature : kStepSignature;
  const int rows = sig.rows;
  const int n = static_cast<int>(positions.size());
  RET_CHECK_GE(n, 1);
  RET_CHECK_LE(n, rows);
  RET_CHECK_EQ(static_cast<int>(tokens.size()), n);
  RET_CHECK(!hidden_copies.empty());
  size_t copied_bytes = 0;
  for (const TensorBufferRegionCopy& copy : hidden_copies) {
    copied_bytes += copy.size;
  }
  RET_CHECK_EQ(copied_bytes, static_cast<size_t>(n) * hidden_row_bytes_);
  run.sig = &sig;
  run.num_rows = n;
  // The run keeps what the copier and the model are given: a deferred run
  // may use it after this call.
  run.hidden_copies.assign(hidden_copies.begin(), hidden_copies.end());

  const absl::Time hidden_copy_start = absl::Now();
  ABSL_RETURN_IF_ERROR(copier_.Copy(run.hidden_copies));
  hidden_copy_time_ += absl::Now() - hidden_copy_start;

  const absl::Time host_fill_start = absl::Now();
  ABSL_RETURN_IF_ERROR(embedding_lookup_.LookupPrefill(
      tokens, &MustFindBuffer(sig.inputs, kEmbeddingsInput),
      /*token_offset=*/0));

  std::vector<int32_t> input_pos(static_cast<size_t>(rows),
                                 static_cast<int32_t>(positions[n - 1]));
  std::vector<int32_t> cache_slot(static_cast<size_t>(rows), -1);
  std::vector<int> query_pos(static_cast<size_t>(rows), positions[n - 1]);
  for (int r = 0; r < n; ++r) {
    RET_CHECK_GE(positions[r], 0);
    input_pos[r] = static_cast<int32_t>(positions[r]);
    query_pos[r] = positions[r];
    const int slot = positions[r] % ring_size_;
    cache_slot[r] = static_cast<int32_t>(slot);
    slot_pos_[slot] = positions[r];
  }
  LITERT_RETURN_IF_ERROR(MustFindBuffer(sig.inputs, kInputPosInput)
                             .Write<int32_t>(absl::MakeConstSpan(input_pos)));
  LITERT_RETURN_IF_ERROR(MustFindBuffer(sig.inputs, kCacheSlotInput)
                             .Write<int32_t>(absl::MakeConstSpan(cache_slot)));

  mask_scratch_.resize(static_cast<size_t>(rows) *
                       static_cast<size_t>(ring_size_));
  ABSL_RETURN_IF_ERROR(FillRingAttentionMask(
      slot_pos_, query_pos, /*num_valid_rows=*/n,
      /*fallback_slot=*/static_cast<int>(cache_slot[0]),
      kRingAttentionMaskedValue, absl::MakeSpan(mask_scratch_)));
  LITERT_RETURN_IF_ERROR(MustFindBuffer(sig.inputs, kMaskInput)
                             .Write<float>(absl::MakeConstSpan(mask_scratch_)));
  host_fill_time_ += absl::Now() - host_fill_start;

  std::vector<TensorBuffer>& kv_in =
      (kv_in_place_ || kv_current_is_a_) ? kv_bank_a_ : kv_bank_b_;
  std::vector<TensorBuffer>& kv_out =
      kv_in_place_ ? kv_bank_a_ : (kv_current_is_a_ ? kv_bank_b_ : kv_bank_a_);

  absl::flat_hash_map<absl::string_view, TensorBuffer>& run_inputs = run.inputs;
  absl::flat_hash_map<absl::string_view, TensorBuffer>& run_outputs =
      run.outputs;
  for (auto& [name, buf] : sig.inputs) {
    LITERT_ASSIGN_OR_RETURN(TensorBuffer dup, buf.Duplicate());
    run_inputs.insert_or_assign(name, std::move(dup));
  }
  for (auto& [name, buf] : sig.outputs) {
    LITERT_RETURN_IF_ERROR(buf.ClearEvent());
    LITERT_ASSIGN_OR_RETURN(TensorBuffer dup, buf.Duplicate());
    run_outputs.insert_or_assign(name, std::move(dup));
  }
  for (size_t i = 0; i < kv_names_.size(); ++i) {
    LITERT_ASSIGN_OR_RETURN(TensorBuffer in_dup, kv_in[i].Duplicate());
    run_inputs.insert_or_assign(kv_names_[i], std::move(in_dup));
    LITERT_RETURN_IF_ERROR(kv_out[i].ClearEvent());
    LITERT_ASSIGN_OR_RETURN(TensorBuffer out_dup, kv_out[i].Duplicate());
    run_outputs.insert_or_assign(kv_names_[i], std::move(out_dup));
  }

  bool async = true;
  if (run_options_factory_ != nullptr) {
    ABSL_ASSIGN_OR_RETURN(run.run_options,
                          CreateRunOptions(*run_options_factory_));
  }
  LITERT_RETURN_IF_ERROR(mtp_model_.RunAsync(
      key, run_inputs, run_outputs, async, GetRunOptionsPtr(run.run_options)));
  if (!kv_in_place_) kv_current_is_a_ = !kv_current_is_a_;

  if (use_prime) {
    ++prime_runs_;
  } else {
    ++step_runs_;
  }
  return absl::OkStatus();
}

absl::StatusOr<int> StatefulMtpDrafter::FinishMtp(MtpRun& run) {
  RecordRoundEvent("ReadDraftId");
  RET_CHECK(run.sig != nullptr);
  LITERT_ASSIGN_OR_RETURN(std::vector<int32_t> draft_ids,
                          CopyFromTensorBuffer<int32_t>(MustFindBuffer(
                              run.sig->outputs, kDraftIdsOutput)));
  RET_CHECK_GE(static_cast<int>(draft_ids.size()), run.num_rows);
  return static_cast<int>(draft_ids[run.num_rows - 1]);
}

absl::StatusOr<int> StatefulMtpDrafter::RunMtpWithHiddenCopies(
    bool use_prime, absl::Span<const int> positions,
    absl::Span<const int> tokens,
    absl::Span<const TensorBufferRegionCopy> hidden_copies,
    const PreparedPass* absl_nullable prepared) {
  // Declared ahead of the scope of a deferred run: what the run was started
  // with outlives the scope on every path.
  MtpRun run;
  if (prepared == nullptr) {
    ABSL_RETURN_IF_ERROR(
        StartMtp(use_prime, positions, tokens, hidden_copies, run));
    return FinishMtp(run);
  }

  RET_CHECK(verify_prepare_hooks_ != nullptr);
  RET_CHECK(verifier_ != nullptr);
  absl::Status prepare_status;
  absl::Status end_status;
  {
    DeferredRunScope<VerifyPrepareHooks> scope(*verify_prepare_hooks_);
    ABSL_RETURN_IF_ERROR(scope.Begin());
    // If the run does not start, the scope ends as this returns.
    ABSL_RETURN_IF_ERROR(
        StartMtp(use_prime, positions, tokens, hidden_copies, run));
    const absl::Time prepare_start = absl::Now();
    prepare_status = verify_prepare_hooks_->Prepare(*verifier_, prepared->args);
    prepare_time_ += absl::Now() - prepare_start;
    end_status = scope.End();
  }
  // The run was started: its draft id is read whatever the preparation and
  // the end of the scope returned, so that no run stays in flight.
  absl::StatusOr<int> draft_id = FinishMtp(run);
  ABSL_RETURN_IF_ERROR(prepare_status);
  ABSL_RETURN_IF_ERROR(end_status);
  if (draft_id.ok()) {
    ++prepared_passes_;
  }
  return draft_id;
}

absl::StatusOr<int> StatefulMtpDrafter::RunMtp(
    bool use_prime, absl::Span<const int> positions,
    absl::Span<const int> tokens, TensorBuffer& hidden_src, int src_row_offset,
    const PreparedPass* absl_nullable prepared) {
  if (use_prime) RET_CHECK(prime_.has_value());
  SignatureBuffers& sig = use_prime ? *prime_ : step_;
  const int n = static_cast<int>(positions.size());
  RET_CHECK_GE(n, 1);
  RET_CHECK_GE(src_row_offset, 0);
  const TensorBufferRegionCopy hidden_copy{
      .src = &hidden_src,
      .src_offset = static_cast<size_t>(src_row_offset) * hidden_row_bytes_,
      .dst = &MustFindBuffer(sig.inputs, kHiddenInput),
      .dst_offset = 0,
      .size = static_cast<size_t>(n) * hidden_row_bytes_,
  };
  return RunMtpWithHiddenCopies(use_prime, positions, tokens,
                                absl::MakeConstSpan(&hidden_copy, 1), prepared);
}

absl::StatusOr<int> StatefulMtpDrafter::RunMtpChunks(
    absl::Span<const int> positions, absl::Span<const int> tokens,
    TensorBuffer& hidden_src, int src_row_offset, TensorBuffer*& last_proj_buf,
    int& last_proj_row, const PreparedPass* absl_nullable prepared) {
  const int total = static_cast<int>(positions.size());
  RET_CHECK_GE(total, 1);
  RET_CHECK_EQ(static_cast<int>(tokens.size()), total);
  const int max_chunk =
      prime_.has_value() ? std::min(prime_->rows, ring_size_) : 1;
  int offset = 0;
  int draft_token = -1;
  while (offset < total) {
    const int chunk = std::min(total - offset, max_chunk);
    const bool use_prime = prime_.has_value() && chunk > 1;
    const bool is_last_chunk = offset + chunk == total;
    ABSL_ASSIGN_OR_RETURN(
        draft_token,
        RunMtp(use_prime, positions.subspan(offset, chunk),
               tokens.subspan(offset, chunk), hidden_src,
               src_row_offset + offset, is_last_chunk ? prepared : nullptr));
    SignatureBuffers& sig = use_prime ? *prime_ : step_;
    last_proj_buf = &MustFindBuffer(sig.outputs, kProjectedOutput);
    last_proj_row = chunk - 1;
    offset += chunk;
  }
  return draft_token;
}

absl::Status StatefulMtpDrafter::Prime(
    int position, int token_id,
    const absl::flat_hash_map<absl::string_view, TensorBuffer>&
        decode_output_buffers) {
  if (position < 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("Prime position must be >= 1, got ", position, "."));
  }
  auto hidden_it = decode_output_buffers.find(kTargetHiddenOutput);
  if (hidden_it == decode_output_buffers.end()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Decode outputs do not contain ", kTargetHiddenOutput, "."));
  }
  LITERT_ASSIGN_OR_RETURN(TensorBuffer decode_hidden,
                          hidden_it->second.Duplicate());

  const int decode_pos = position - 1;

  // Contiguous after a verify round whose kept rows end at `position - 2`:
  // prime the pending verify rows and this decode row together while keeping
  // the drafter's ring bookkeeping intact.
  if (!prefill_record_.has_value() && pending_verify_prime_.has_value() &&
      pending_verify_prime_->start_pos + pending_verify_prime_->num_rows ==
          decode_pos) {
    const PendingVerifyPrime pending = std::move(*pending_verify_prime_);
    pending_verify_prime_.reset();
    primed_first_draft_.reset();
    primed_for_position_ = -1;
    primed_token_id_ = -1;
    primed_from_prime_ = false;
    primed_proj_row_ = 0;

    ABSL_ASSIGN_OR_RETURN(TensorBuffer * verify_hidden,
                          verifier_->GetOutputBuffer(kTargetHiddenOutput));
    const int verify_rows = pending.num_rows;
    const int total_rows = verify_rows + 1;
    std::vector<int> all_positions;
    std::vector<int> all_tokens;
    all_positions.reserve(static_cast<size_t>(total_rows));
    all_tokens.reserve(static_cast<size_t>(total_rows));
    for (int i = 0; i < verify_rows; ++i) {
      all_positions.push_back(pending.start_pos + i);
    }
    all_positions.push_back(decode_pos);
    all_tokens.insert(all_tokens.end(), pending.accepted_drafts.begin(),
                      pending.accepted_drafts.end());
    all_tokens.push_back(pending.next_token);
    all_tokens.push_back(token_id);

    const int max_chunk =
        prime_.has_value() ? std::min(prime_->rows, ring_size_) : 1;
    int offset = 0;
    int first_draft = -1;
    bool last_used_prime = false;
    int last_proj_row = 0;
    while (offset < total_rows) {
      const int chunk = std::min(total_rows - offset, max_chunk);
      const bool use_prime = prime_.has_value() && chunk > 1;
      SignatureBuffers& sig = use_prime ? *prime_ : step_;
      TensorBuffer& dst_hidden = MustFindBuffer(sig.inputs, kHiddenInput);

      std::array<TensorBufferRegionCopy, 2> copies{};
      size_t num_copies = 0;
      if (offset + chunk <= verify_rows) {
        copies[num_copies++] = TensorBufferRegionCopy{
            .src = verify_hidden,
            .src_offset = static_cast<size_t>(offset) * hidden_row_bytes_,
            .dst = &dst_hidden,
            .dst_offset = 0,
            .size = static_cast<size_t>(chunk) * hidden_row_bytes_,
        };
      } else if (offset >= verify_rows) {
        copies[num_copies++] = TensorBufferRegionCopy{
            .src = &decode_hidden,
            .src_offset = 0,
            .dst = &dst_hidden,
            .dst_offset = 0,
            .size = hidden_row_bytes_,
        };
      } else {
        const int verify_part = verify_rows - offset;
        copies[num_copies++] = TensorBufferRegionCopy{
            .src = verify_hidden,
            .src_offset = static_cast<size_t>(offset) * hidden_row_bytes_,
            .dst = &dst_hidden,
            .dst_offset = 0,
            .size = static_cast<size_t>(verify_part) * hidden_row_bytes_,
        };
        copies[num_copies++] = TensorBufferRegionCopy{
            .src = &decode_hidden,
            .src_offset = 0,
            .dst = &dst_hidden,
            .dst_offset = static_cast<size_t>(verify_part) * hidden_row_bytes_,
            .size = hidden_row_bytes_,
        };
      }

      ABSL_ASSIGN_OR_RETURN(
          first_draft,
          RunMtpWithHiddenCopies(
              use_prime,
              absl::MakeConstSpan(all_positions).subspan(offset, chunk),
              absl::MakeConstSpan(all_tokens).subspan(offset, chunk),
              absl::MakeConstSpan(copies.data(), num_copies)));
      last_used_prime = use_prime;
      last_proj_row = chunk - 1;
      offset += chunk;
    }

    primed_first_draft_ = first_draft;
    primed_for_position_ = position;
    primed_token_id_ = token_id;
    primed_from_prime_ = last_used_prime;
    primed_proj_row_ = last_proj_row;
    ABSL_RETURN_IF_ERROR(
        RecordHiddenDigest(decode_pos, /*num_rows=*/1, decode_hidden));
    return absl::OkStatus();
  }

  // Contiguous after an earlier `Prime()` for `position - 1`: advance the ring
  // by one `mtp_step` without discarding existing ring slots.
  if (!prefill_record_.has_value() && !pending_verify_prime_.has_value() &&
      primed_first_draft_.has_value() && primed_for_position_ == decode_pos) {
    primed_first_draft_.reset();
    primed_for_position_ = -1;
    primed_token_id_ = -1;
    primed_from_prime_ = false;
    primed_proj_row_ = 0;

    ABSL_ASSIGN_OR_RETURN(
        const int first_draft,
        RunMtp(/*use_prime=*/false, absl::MakeConstSpan(&decode_pos, 1),
               absl::MakeConstSpan(&token_id, 1), decode_hidden,
               /*src_row_offset=*/0));
    primed_first_draft_ = first_draft;
    primed_for_position_ = position;
    primed_token_id_ = token_id;
    primed_from_prime_ = false;
    primed_proj_row_ = 0;
    ABSL_RETURN_IF_ERROR(
        RecordHiddenDigest(decode_pos, /*num_rows=*/1, decode_hidden));
    return absl::OkStatus();
  }

  std::fill(slot_pos_.begin(), slot_pos_.end(), -1);
  pending_verify_prime_.reset();
  primed_first_draft_.reset();
  primed_for_position_ = -1;
  primed_token_id_ = -1;
  primed_from_prime_ = false;
  primed_proj_row_ = 0;

  if (prefill_record_.has_value() && prompt_rows_ > 0 && ring_size_ > 1) {
    PrefillRecord& rec = *prefill_record_;
    const int num_prefill = static_cast<int>(rec.row_tokens.size());
    LITERT_ASSIGN_OR_RETURN(size_t prefill_bytes, rec.mtp_hidden.PackedSize());
    if (num_prefill > 0 && rec.start_step + num_prefill == position - 1 &&
        static_cast<size_t>(num_prefill) * hidden_row_bytes_ <= prefill_bytes) {
      const int max_tail =
          std::min({num_prefill, prompt_rows_, ring_size_ - 1});
      int suffix_start = num_prefill;
      for (int i = num_prefill - 1; i >= num_prefill - max_tail; --i) {
        const int next_tok =
            (i + 1 < num_prefill) ? rec.row_tokens[i + 1] : rec.next_token;
        if (next_tok < 0) break;
        suffix_start = i;
      }
      const int tail_len = num_prefill - suffix_start;
      if (tail_len > 0) {
        std::vector<int> tail_pos;
        std::vector<int> tail_next_tokens;
        tail_pos.reserve(static_cast<size_t>(tail_len));
        tail_next_tokens.reserve(static_cast<size_t>(tail_len));
        for (int i = suffix_start; i < num_prefill; ++i) {
          tail_pos.push_back(rec.start_step + i);
          tail_next_tokens.push_back(
              (i + 1 < num_prefill) ? rec.row_tokens[i + 1] : rec.next_token);
        }
        TensorBuffer* unused_proj = nullptr;
        int unused_row = 0;
        ABSL_RETURN_IF_ERROR(RunMtpChunks(tail_pos, tail_next_tokens,
                                          rec.mtp_hidden, suffix_start,
                                          unused_proj, unused_row)
                                 .status());
        prompt_rows_primed_ += tail_len;
      }
    }
  }
  prefill_record_.reset();

  ABSL_ASSIGN_OR_RETURN(
      const int first_draft,
      RunMtp(/*use_prime=*/false, absl::MakeConstSpan(&decode_pos, 1),
             absl::MakeConstSpan(&token_id, 1), decode_hidden,
             /*src_row_offset=*/0));
  primed_first_draft_ = first_draft;
  primed_for_position_ = position;
  primed_token_id_ = token_id;
  primed_from_prime_ = false;
  primed_proj_row_ = 0;
  ABSL_RETURN_IF_ERROR(
      RecordHiddenDigest(decode_pos, /*num_rows=*/1, decode_hidden));
  return absl::OkStatus();
}

absl::StatusOr<std::vector<std::vector<int>>> StatefulMtpDrafter::Draft(
    int position, int token_id, StateInterface& state,
    RandomState* absl_nullable random_state,
    ConstrainedDecoder* absl_nullable constrained_decoder,
    absl::Span<const int> preceding_tokens) {
  if (lenience_ > 0.0f && random_state == nullptr) {
    return absl::FailedPreconditionError(
        "Lenient stateful MTP rounds require the session's random state.");
  }
  if (random_state == nullptr &&
      SamplingDrawsUniforms(verifier_->sampler_params())) {
    return absl::FailedPreconditionError(
        "Non-greedy stateful MTP rounds require the session's random state.");
  }

  const absl::Time drafting_start = absl::Now();
  const int64_t drafter_runs_before = prime_runs_ + step_runs_;
  int first_draft = -1;
  TensorBuffer* proj_buf = nullptr;
  int proj_row = 0;

  // Step 1: The source of the round's first draft: the rows of the last verify
  // pass, which a prime run turns into it below, or the draft that `Prime()`
  // left. No run yet.
  std::optional<PendingVerifyPrime> pending;
  if (pending_verify_prime_.has_value()) {
    pending = std::move(*pending_verify_prime_);
    pending_verify_prime_.reset();
    if (pending->start_pos + pending->num_rows != position) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Expected consecutive round at position ",
          pending->start_pos + pending->num_rows, ", got ", position, "."));
    }
    if (pending->next_token != token_id) {
      return absl::FailedPreconditionError(
          absl::StrCat("Pending token mismatch: expected ", pending->next_token,
                       ", got ", token_id, "."));
    }
  } else if (primed_first_draft_.has_value()) {
    if (primed_for_position_ != position || primed_token_id_ != token_id) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Primed for (pos=", primed_for_position_, ", tok=", primed_token_id_,
          "), got (pos=", position, ", tok=", token_id, ")."));
    }
    first_draft = *primed_first_draft_;
    primed_first_draft_.reset();
    SignatureBuffers& primed_sig = primed_from_prime_ ? *prime_ : step_;
    proj_buf = &MustFindBuffer(primed_sig.outputs, kProjectedOutput);
    proj_row = primed_proj_row_;
    primed_from_prime_ = false;
    primed_proj_row_ = 0;
  } else {
    return absl::FailedPreconditionError(
        "StatefulMtpDrafter must be primed before Draft().");
  }

  // Step 2: The round drafts up to `verifier_->max_draft_tokens(position)`
  // tokens (may be 0 under the micro-block guard). The number depends on the
  // position only, so it is known ahead of the round's first run.
  const int round_drafts = verifier_->max_draft_tokens(position);

  // Step 3: Whether the verify pass is prepared while the round's last
  // drafter run is in flight: only an unconstrained pass without lenience,
  // with a draft, that the verifier can prepare. The pass also needs a drafter
  // run of the round: a round whose only draft `Prime()` left has none.
  const bool prepared = verify_prepare_hooks_ != nullptr &&
                        constrained_decoder == nullptr && lenience_ == 0.0f &&
                        round_drafts >= 1 &&
                        (pending.has_value() || round_drafts >= 2) &&
                        verify_prepare_hooks_->CanPrepare(*verifier_);

  // Step 4: The drafter runs. The prime always runs (even when
  // `round_drafts == 0`) so the drafter's ring KV stays contiguous across
  // consecutive rounds; then `round_drafts - 1` steps. The last of the runs
  // is the one under which a prepared pass is prepared.
  PreparedPass prepared_pass{
      .args = VerifyPrepareArgs{.position = position,
                                .pending_token = token_id,
                                .known_drafts = {},
                                .round_drafts = round_drafts,
                                .state = &state,
                                .preceding_tokens = preceding_tokens}};
  if (pending.has_value()) {
    ABSL_ASSIGN_OR_RETURN(TensorBuffer * verify_hidden,
                          verifier_->GetOutputBuffer(kTargetHiddenOutput));
    std::vector<int> prime_positions;
    std::vector<int> prime_next_tokens;
    prime_positions.reserve(static_cast<size_t>(pending->num_rows));
    prime_next_tokens.reserve(static_cast<size_t>(pending->num_rows));
    for (int i = 0; i < pending->num_rows; ++i) {
      prime_positions.push_back(pending->start_pos + i);
    }
    prime_next_tokens.insert(prime_next_tokens.end(),
                             pending->accepted_drafts.begin(),
                             pending->accepted_drafts.end());
    prime_next_tokens.push_back(token_id);
    ABSL_ASSIGN_OR_RETURN(
        first_draft,
        RunMtpChunks(prime_positions, prime_next_tokens, *verify_hidden,
                     /*src_row_offset=*/0, proj_buf, proj_row,
                     prepared && round_drafts == 1 ? &prepared_pass : nullptr));
  }
  // `first_draft` is unused in a round without drafts.
  std::vector<int> drafts;
  if (round_drafts > 0) {
    drafts.reserve(static_cast<size_t>(round_drafts));
    drafts.push_back(first_draft);
    for (int k = 1; k < round_drafts; ++k) {
      const int step_pos = position - 1 + k;
      const int prev_draft = drafts.back();
      const bool prepare_under_step = prepared && k == round_drafts - 1;
      if (prepare_under_step) {
        prepared_pass.args.known_drafts = drafts;
      }
      RET_CHECK(proj_buf != nullptr);
      ABSL_ASSIGN_OR_RETURN(
          const int next_draft,
          RunMtp(/*use_prime=*/false, absl::MakeConstSpan(&step_pos, 1),
                 absl::MakeConstSpan(&prev_draft, 1), *proj_buf, proj_row,
                 prepare_under_step ? &prepared_pass : nullptr));
      drafts.push_back(next_draft);
      proj_buf = &MustFindBuffer(step_.outputs, kProjectedOutput);
      proj_row = 0;
    }
  }
  if (prepared) {
    ++prepared_rounds_;
  }
  // The drafting time has the preparation of the pass, which overlaps the
  // last run.
  const absl::Duration drafting_time = absl::Now() - drafting_start;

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

  RecordRoundEvent("Verify");
  const absl::Time verify_start = absl::Now();
  ABSL_ASSIGN_OR_RETURN(
      RollingStateVerifier::Result pass,
      verifier_->Verify(
          position, token_id, drafts, state,
          constraint_states.has_value() ? &*constraint_states : nullptr,
          random_state, lenience_, preceding_tokens));
  const absl::Duration verify_time = absl::Now() - verify_start;

  if (constrained_decoder != nullptr) {
    ABSL_RETURN_IF_ERROR(
        constrained_decoder->SetState(0, std::move(pass.constraint_state)));
  }

  if (policy_options_.state_digest) {
    ABSL_ASSIGN_OR_RETURN(TensorBuffer * kept_hidden,
                          verifier_->GetOutputBuffer(kTargetHiddenOutput));
    ABSL_RETURN_IF_ERROR(
        RecordHiddenDigest(position, 1 + pass.num_accepted, *kept_hidden));
  }

  std::vector<int> accepted_drafts(drafts.begin(),
                                   drafts.begin() + pass.num_accepted);
  pending_verify_prime_.emplace(PendingVerifyPrime{
      .start_pos = position,
      .num_rows = 1 + pass.num_accepted,
      .accepted_drafts = accepted_drafts,
      .next_token = pass.next_token,
  });

  std::vector<int> output_tokens = std::move(accepted_drafts);
  output_tokens.push_back(pass.next_token);

  last_round_stats_ = SpeculativeRoundStats{
      .drafted_tokens = round_drafts,
      .accepted_tokens = pass.num_accepted,
      .emitted_tokens = pass.num_accepted + 1,
      .lenient_accepted_tokens = pass.num_lenient_accepted,
      .drafting_time = drafting_time,
      .verify_time = verify_time,
  };
  ++policy_stats_.rounds;
  ++policy_stats_.rounds_by_drafts[static_cast<size_t>(
      std::clamp(round_drafts, 0, num_draft_steps_))];
  ++policy_stats_.verify_passes;
  policy_stats_.verify_time += verify_time;
  policy_stats_.drafter_runs += prime_runs_ + step_runs_ - drafter_runs_before;
  policy_stats_.drafting_time += drafting_time;
  policy_stats_.round_time += absl::Now() - drafting_start;
  policy_stats_.emitted += pass.num_accepted + 1;
  return std::vector<std::vector<int>>{std::move(output_tokens)};
}

}  // namespace litert::lm::nvidia
