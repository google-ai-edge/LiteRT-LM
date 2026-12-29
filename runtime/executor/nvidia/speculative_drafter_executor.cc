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

#include "runtime/executor/nvidia/speculative_drafter_executor.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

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
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/embedding_lookup/embedding_lookup_text.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/mtp_gating_policy.h"
#include "runtime/executor/nvidia/executor_internals.h"
#include "runtime/executor/nvidia/positional_drafter.h"
#include "runtime/executor/nvidia/prefill_host.h"
#include "runtime/executor/nvidia/speculative_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/state_digest.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/speculative_decoding_controller.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/litert_util.h"
#include "runtime/util/status_macros.h"

namespace litert::lm::nvidia {
namespace {

// The signatures of the base model: `prefill_<length>` and `decode`.
constexpr absl::string_view kPrefillSignaturePrefix = "prefill";
constexpr absl::string_view kDecodeSignature = "decode";

constexpr char kEnvPolicyStats[] = "LITERT_NVIDIA_MTP_POLICY_STATS";
constexpr char kEnvStateDigest[] = "LITERT_NVIDIA_MTP_STATE_DIGEST";

using Internals = ExecutorInternals;

// The preceding tokens that a windowed per-layer embedding lookup needs to
// embed the pending token, which `processed_tokens` ends with: its window less
// the token itself. Empty without such a lookup. As the stock executor
// collects them for its own drafter.
std::vector<int> PrecedingTokens(const EmbeddingLookupManager* lookup,
                                 const ProcessedTokens& processed_tokens) {
  const EmbeddingLookupText* text_lookup =
      lookup == nullptr ? nullptr : lookup->GetTextEmbeddingLookup();
  const int num_tokens =
      text_lookup == nullptr
          ? 0
          : static_cast<int>(text_lookup->GetTokenWindowSize()) - 1;
  const int end = processed_tokens.TokenCount() - 1;
  if (num_tokens <= 0 || end <= 0) {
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

// `decode_params` for a plain step of the stock executor.
ExecutorDecodeParams PlainDecodeParams(
    const ExecutorDecodeParams& decode_params,
    std::optional<int> max_num_tokens_to_emit) {
  ExecutorDecodeParams plain_params = decode_params;
  SpeculativeDecodingConfig config =
      plain_params.GetSpeculativeDecodingConfig();
  config.mode = SpeculativeDecodingMode::kOff;
  plain_params.SetSpeculativeDecodingConfig(config);
  if (max_num_tokens_to_emit.has_value()) {
    plain_params.SetMaxNumTokensToEmit(*max_num_tokens_to_emit);
  }
  return plain_params;
}

// Whether the environment variable `name` is `1`: not if it is unset, empty
// or `0`. InvalidArgument, naming the variable, for any other value.
absl::StatusOr<bool> ParseOptionalEnvBool(const char* name) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0' || absl::string_view(raw) == "0") {
    return false;
  }
  if (absl::string_view(raw) == "1") {
    return true;
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Environment variable ", name, " must be '0' or '1', got '", raw, "'."));
}

}  // namespace

LlmExecutorSettings SpeculativeDrafterExecutor::BaseExecutorSettings(
    const LlmExecutorSettings& caller_settings) {
  LlmExecutorSettings settings = caller_settings;
  // An explicit mode also overrides the deprecated flag of the advanced
  // settings, which is read only without one.
  SpeculativeDecodingConfig config = settings.GetSpeculativeDecodingConfig();
  config.mode = SpeculativeDecodingMode::kOff;
  settings.SetSpeculativeDecodingConfig(config);
  AdvancedSettings advanced_settings =
      settings.GetAdvancedSettings().value_or(AdvancedSettings());
  advanced_settings.sampler_handles_input = false;
  settings.SetAdvancedSettings(advanced_settings);
  return settings;
}

absl::StatusOr<std::unique_ptr<SpeculativeDrafterExecutor>>
SpeculativeDrafterExecutor::Create(std::unique_ptr<OwnedEnvironment> owned_env,
                                   std::unique_ptr<LlmExecutor> inner,
                                   std::unique_ptr<TensorBufferCopier> copier,
                                   const SpeculativeDrafterKind& kind,
                                   ModelResources& resources,
                                   const LlmExecutorSettings& caller_settings,
                                   std::unique_ptr<PrefillHost> prefill_host) {
  // Locals die in the reverse order of their declaration on every return
  // below, whereas the order in which parameters die depends on the platform:
  // the stock executor must die before the environment that it lives in.
  std::unique_ptr<OwnedEnvironment> env_owner = std::move(owned_env);
  std::unique_ptr<LlmExecutor> inner_owner = std::move(inner);
  std::unique_ptr<PrefillHost> host_owner = std::move(prefill_host);
  std::unique_ptr<TensorBufferCopier> copier_owner = std::move(copier);
  auto* base =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(inner_owner.get());
  if (base == nullptr) {
    return absl::FailedPreconditionError(
        "A speculative drafter needs the compiled model executor of the base "
        "model.");
  }
  if (copier_owner == nullptr || kind.create == nullptr) {
    return absl::InvalidArgumentError(
        "A speculative drafter needs a tensor buffer copier and a drafter "
        "kind that creates it.");
  }
  ABSL_ASSIGN_OR_RETURN(const bool log_policy_stats,
                        ParseOptionalEnvBool(kEnvPolicyStats));
  ABSL_ASSIGN_OR_RETURN(const bool state_digest,
                        ParseOptionalEnvBool(kEnvStateDigest));
  ::litert::Environment* env = base->GetEnvironment();
  RET_CHECK(env != nullptr);
  auto executor = absl::WrapUnique(new SpeculativeDrafterExecutor(
      std::move(env_owner), std::move(inner_owner), base,
      std::move(copier_owner), caller_settings, log_policy_stats,
      state_digest));
  executor->prefill_host_ = std::move(host_owner);
  const SpeculativeDrafterHost host{
      .env = *env,
      .resources = resources,
      .executor_settings = Internals::executor_settings(*base),
      .base_model = Internals::compiled_model(*base),
      .embedding_lookup = Internals::embedding_lookup(*base),
      .per_layer_embedding_lookup =
          Internals::per_layer_embedding_lookup(*base),
      .executor_metadata = Internals::executor_metadata(*base),
      .state = &Internals::state(*base),
      .make_verify_pass_runner =
          [base] { return Internals::VerifyPassRunner(*base); },
      .copier = executor->copier_.get(),
  };
  ABSL_ASSIGN_OR_RETURN(executor->drafter_, kind.create(host));
  RET_CHECK(executor->drafter_ != nullptr)
      << "The drafter kind " << kind.name << " created no drafter.";
  executor->positional_drafter_ =
      dynamic_cast<const PositionalDrafter*>(executor->drafter_.get());
  executor->drafter_->SetRunOptionsFactory(
      Internals::run_options_factory(*base));
  return executor;
}

SpeculativeDrafterExecutor::SpeculativeDrafterExecutor(
    std::unique_ptr<OwnedEnvironment> owned_env,
    std::unique_ptr<LlmExecutor> inner_owner,
    LlmLiteRtCompiledModelExecutorBase* inner,
    std::unique_ptr<TensorBufferCopier> copier,
    const LlmExecutorSettings& caller_settings, bool log_policy_stats,
    bool state_digest)
    : owned_env_(std::move(owned_env)),
      inner_owner_(std::move(inner_owner)),
      inner_(inner),
      copier_(std::move(copier)),
      // As the stock executor creates its own: the caller's gating
      // configuration, and the caller's mode for steps that request none.
      controller_(caller_settings.GetAdvancedSettings()
                      .value_or(AdvancedSettings())
                      .mtp_gating_config.value_or(MtpGatingConfig()),
                  caller_settings.GetEffectiveSpeculativeDecodingMode()),
      log_policy_stats_(log_policy_stats),
      state_digest_(state_digest) {
  KeepCallerSettings(caller_settings);
  inner_->UpdatePreGraphRunCallback(
      [this](absl::string_view signature, int /*current_step*/,
             absl::flat_hash_map<absl::string_view, TensorBuffer>& buffers) {
        OnGraphRunStart(signature, buffers);
      });
  inner_->UpdatePostGraphRunCallback(
      [this](absl::string_view signature, int /*current_step*/,
             absl::flat_hash_map<absl::string_view, TensorBuffer>& buffers) {
        OnGraphRunStarted(signature, buffers);
      });
}

SpeculativeDrafterExecutor::~SpeculativeDrafterExecutor() {
  inner_->UpdatePreGraphRunCallback(nullptr);
  inner_->UpdatePostGraphRunCallback(nullptr);
  ABSL_LOG(INFO) << "NVIDIA speculative backend: rounds=" << num_rounds_
                 << " drafted=" << num_drafted_tokens_
                 << " accepted=" << num_accepted_tokens_
                 << " emitted=" << num_emitted_tokens_
                 << " plain_steps=" << num_plain_steps_
                 << " zero_draft_rounds=" << num_zero_draft_rounds_
                 << " drafting_ms="
                 << absl::ToDoubleMilliseconds(drafting_time_)
                 << " verify_ms=" << absl::ToDoubleMilliseconds(verify_time_)
                 << " round_ms=" << absl::ToDoubleMilliseconds(round_time_)
                 << " guard_plain_steps=" << num_guard_plain_steps_;
  if (log_policy_stats_ || state_digest_) {
    const StepStats stats = step_stats();
    std::string policy_line = absl::StrCat(
        "NVIDIA speculative backend policy: decode_calls=", stats.decode_calls,
        " decode_ms=", absl::ToDoubleMilliseconds(stats.decode_time),
        " priming_steps=", stats.priming_steps,
        " priming_ms=", absl::ToDoubleMilliseconds(stats.priming_time),
        " guard_plain_steps=", stats.guard_plain_steps,
        " guard_plain_ms=", absl::ToDoubleMilliseconds(stats.guard_plain_time),
        " plain_steps=", stats.plain_steps,
        " plain_ms=", absl::ToDoubleMilliseconds(stats.plain_time),
        " round_calls=", stats.rounds,
        " round_ms=", absl::ToDoubleMilliseconds(stats.round_time),
        " emitted=", stats.emitted_tokens);
    if (state_digest_) {
      absl::StrAppend(&policy_line,
                      " token_digest=", FormatHex64(token_digest_.value()));
    }
    ABSL_LOG(INFO) << policy_line;
  }
}

SpeculativeDrafterExecutor::StepStats SpeculativeDrafterExecutor::step_stats()
    const {
  return StepStats{.decode_calls = num_decode_calls_,
                   .decode_time = decode_time_,
                   .emitted_tokens = num_decoded_tokens_,
                   .priming_steps = num_priming_steps_,
                   .priming_time = priming_time_,
                   .guard_plain_steps = num_guard_plain_steps_,
                   .guard_plain_time = guard_plain_time_,
                   .plain_steps = num_controller_plain_steps_,
                   .plain_time = controller_plain_time_,
                   .rounds = num_rounds_,
                   .round_time = round_time_};
}

void SpeculativeDrafterExecutor::KeepCallerSettings(
    const LlmExecutorSettings& caller_settings) {
  caller_speculative_decoding_config_ =
      caller_settings.GetSpeculativeDecodingConfig();
  caller_sampler_handles_input_ = caller_settings.GetAdvancedSettings()
                                      .value_or(AdvancedSettings())
                                      .sampler_handles_input;
}

void SpeculativeDrafterExecutor::OnGraphRunStart(
    absl::string_view signature,
    absl::flat_hash_map<absl::string_view, TensorBuffer>& input_buffers) {
  if (prefill_host_ != nullptr) {
    prefill_host_->OnGraphRunStart(signature, input_buffers);
  }
  if (!absl::StartsWith(signature, kPrefillSignaturePrefix)) {
    return;
  }
  // The positions are an int32 input that the executor has just written: its
  // first one is the position of the pass's first row.
  starting_prefill_.reset();
  const auto positions = input_buffers.find(
      Internals::prefill_signatures(*inner_).input_positions);
  if (positions == input_buffers.end()) {
    return;
  }
  auto packed_size = positions->second.PackedSize();
  auto lock_and_address = TensorBufferScopedLock::Create<int32_t>(
      positions->second, TensorBuffer::LockMode::kRead);
  if (!packed_size.HasValue() || !lock_and_address.HasValue() ||
      *packed_size < sizeof(int32_t)) {
    return;
  }
  starting_prefill_ = PrefillPass{
      .first_position = lock_and_address->second[0],
      .width = static_cast<int>(*packed_size / sizeof(int32_t)),
  };
}

void SpeculativeDrafterExecutor::OnGraphRunStarted(
    absl::string_view signature,
    absl::flat_hash_map<absl::string_view, TensorBuffer>& output_buffers) {
  const bool is_prefill = absl::StartsWith(signature, kPrefillSignaturePrefix);
  const bool is_kept_decode = keep_outputs_ && signature == kDecodeSignature;
  if (!(is_prefill && starting_prefill_.has_value()) && !is_kept_decode) {
    return;
  }
  // Only duplicates here: the run may still be writing the buffers. The state
  // stays with the executor.
  RunOutputs outputs;
  const StateInterface& state = Internals::state(*inner_);
  for (const auto& [name, buffer] : output_buffers) {
    if (state.Contains(name)) {
      continue;
    }
    auto duplicate = buffer.Duplicate();
    if (!duplicate.HasValue()) {
      starting_prefill_.reset();
      return;
    }
    outputs.names.emplace_back(name);
    outputs.buffers.insert_or_assign(outputs.names.back(),
                                     std::move(*duplicate));
  }
  if (is_prefill) {
    last_prefill_ = std::move(starting_prefill_);
    last_prefill_->outputs = std::move(outputs);
    starting_prefill_.reset();
  } else {
    decode_outputs_ = std::move(outputs);
  }
}

void SpeculativeDrafterExecutor::InvalidateDrafter() {
  primed_ = false;
  drafter_->Reset();
}

absl::Status SpeculativeDrafterExecutor::ObservePrefill() {
  if (!last_prefill_.has_value()) {
    return absl::OkStatus();
  }
  const PrefillPass pass = std::move(*last_prefill_);
  last_prefill_.reset();
  LlmContext& context = Internals::context(*inner_);
  const ProcessedTokens& processed_tokens =
      context.processed_context().processed_tokens();
  // After a prefill, the last token of the input is pending and the current
  // step counts it. The rows of the last pass are then the tokens
  // [first_position, current_step - 1).
  const ProcessedTokens::StepAndToken pending =
      processed_tokens.GetNextUnprocessedToken();
  const int end = context.runtime_state().current_step - 1;
  const int num_rows = end - pass.first_position;
  if (pending.token.size() != 1 || pending.token[0] == nullptr ||
      pending.step != end || num_rows < 1 || num_rows > pass.width) {
    return absl::OkStatus();
  }
  std::vector<int> row_tokens;
  row_tokens.reserve(num_rows);
  for (int step = pass.first_position; step < end; ++step) {
    const std::vector<int> token = processed_tokens.GetTokenAtStep(step);
    if (token.size() != 1) {
      return absl::OkStatus();
    }
    row_tokens.push_back(token[0]);
  }
  return drafter_->OnPrefill(pass.outputs.buffers, pass.first_position,
                             row_tokens, pending.token[0]->id());
}

absl::Status SpeculativeDrafterExecutor::Prefill(const ExecutorInputs& inputs) {
  return Prefill(inputs, ExecutorPrefillParams());
}

absl::Status SpeculativeDrafterExecutor::Prefill(
    const ExecutorInputs& inputs, const ExecutorPrefillParams& prefill_params) {
  primed_ = false;
  // A prefill into an empty KV cache starts a new conversation.
  controller_.OnPrefill(/*new_conversation=*/Internals::context(*inner_)
                            .runtime_state()
                            .current_step == 0);
  starting_prefill_.reset();
  last_prefill_.reset();
  const absl::Status status =
      prefill_host_ == nullptr
          ? inner_->Prefill(inputs, prefill_params)
          : prefill_host_->RunTurn(inputs, [&] {
              return inner_->Prefill(inputs, prefill_params);
            });
  if (!status.ok()) {
    // Nothing of a failed prefill is kept.
    starting_prefill_.reset();
    last_prefill_.reset();
    return status;
  }
  return ObservePrefill();
}

absl::StatusOr<std::vector<std::vector<int>>>
SpeculativeDrafterExecutor::PlainStep(
    const ExecutorDecodeParams& decode_params,
    std::optional<int> max_num_tokens_to_emit) {
  auto tokens =
      inner_->Decode(PlainDecodeParams(decode_params, max_num_tokens_to_emit));
  if (tokens.ok()) {
    ++num_plain_steps_;
  }
  return tokens;
}

absl::StatusOr<int> SpeculativeDrafterExecutor::PrimeWithPlainStep(
    const ExecutorDecodeParams& decode_params) {
  decode_outputs_.reset();
  keep_outputs_ = true;
  auto priming_tokens = PlainStep(decode_params, /*max_num_tokens_to_emit=*/1);
  keep_outputs_ = false;
  std::optional<RunOutputs> decode_outputs = std::move(decode_outputs_);
  decode_outputs_.reset();
  ABSL_RETURN_IF_ERROR(priming_tokens.status());
  RET_CHECK_EQ(priming_tokens->size(), 1);
  RET_CHECK_EQ((*priming_tokens)[0].size(), 1);
  RET_CHECK(decode_outputs.has_value())
      << "The priming decode step ran no decode pass.";
  const int token = (*priming_tokens)[0][0];
  // The decode step moved the current step past its token, which is the
  // pending token that the next round verifies.
  ABSL_RETURN_IF_ERROR(drafter_->Prime(
      Internals::context(*inner_).runtime_state().current_step - 1, token,
      decode_outputs->buffers));
  return token;
}

absl::StatusOr<std::vector<std::vector<int>>>
SpeculativeDrafterExecutor::SpeculativeStep(
    const ExecutorDecodeParams& decode_params, bool primed, float lenience) {
  ABSL_RETURN_IF_ERROR(drafter_->SetLenience(lenience));
  // The verify passes sample with the session's sampler parameters.
  const proto::SamplerParameters sampler_params =
      Internals::VerifierSamplerParams(*inner_);
  std::string serialized_sampler_params = sampler_params.SerializeAsString();
  if (verifier_sampler_params_ != serialized_sampler_params) {
    ABSL_RETURN_IF_ERROR(drafter_->UpdateVerifierSamplerConfig(sampler_params));
    verifier_sampler_params_ = std::move(serialized_sampler_params);
  }

  // A drafter that is not primed needs the outputs of a plain decode step
  // first. The step emits its token and leaves nothing running ahead.
  std::vector<int> round_tokens;
  if (!primed) {
    const absl::Time priming_start = absl::Now();
    ABSL_ASSIGN_OR_RETURN(const int token, PrimeWithPlainStep(decode_params));
    ++num_priming_steps_;
    priming_time_ += absl::Now() - priming_start;
    round_tokens.push_back(token);
  }

  // The round verifies the pending token. Nothing of the context changes
  // before the round has succeeded.
  LlmContext& context = Internals::context(*inner_);
  ProcessedTokens& processed_tokens =
      context.processed_context().processed_tokens();
  ABSL_ASSIGN_OR_RETURN(const ProcessedTokens::StepAndToken pending,
                        Internals::PendingToken(*inner_));
  RET_CHECK_EQ(pending.token.size(), 1);
  RET_CHECK(pending.token[0] != nullptr);
  if (positional_drafter_ != nullptr &&
      positional_drafter_->MaxDraftTokensAt(pending.step) <= 0) {
    if (!primed) {
      // The priming decode already emitted a token in this call; let the next
      // call decide again at `pending.step`.
      return std::vector<std::vector<int>>{std::move(round_tokens)};
    }
    // Avoid a zero-draft verify pass and its state rollback: run one plain
    // decode step and pass its outputs to `Prime()` so the drafter can keep
    // its state across the step.
    const absl::Time guard_start = absl::Now();
    ABSL_ASSIGN_OR_RETURN(const int token, PrimeWithPlainStep(decode_params));
    ++num_guard_plain_steps_;
    guard_plain_time_ += absl::Now() - guard_start;
    return std::vector<std::vector<int>>{{token}};
  }
  const std::vector<int> preceding_tokens = PrecedingTokens(
      Internals::per_layer_embedding_lookup(*inner_), processed_tokens);

  const absl::Time round_start = absl::Now();
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::vector<int>> drafted,
      drafter_->Draft(pending.step, pending.token[0]->id(),
                      Internals::state(*inner_), decode_params.GetRandomState(),
                      decode_params.GetConstrainedDecoder(), preceding_tokens));
  const absl::Duration round_time = absl::Now() - round_start;
  RET_CHECK_EQ(drafted.size(), 1);
  RET_CHECK(!drafted[0].empty());
  std::vector<int>& tokens = drafted[0];

  const SpeculativeRoundStats& round_stats = drafter_->last_round_stats();
  ExecutorStats& stats = Internals::executor_stats(*inner_);
  stats.AccumulateMtpRound(
      round_stats.drafted_tokens, round_stats.accepted_tokens,
      round_stats.emitted_tokens, round_stats.drafting_time,
      round_stats.verify_time, round_time);
  stats.AccumulateMtpLenientAccepted(round_stats.lenient_accepted_tokens);
  ++num_rounds_;
  if (round_stats.drafted_tokens == 0) {
    ++num_zero_draft_rounds_;
  }
  num_drafted_tokens_ += round_stats.drafted_tokens;
  num_accepted_tokens_ += round_stats.accepted_tokens;
  num_emitted_tokens_ += round_stats.emitted_tokens;
  drafting_time_ += round_stats.drafting_time;
  verify_time_ += round_stats.verify_time;
  round_time_ += round_time;

  // A negative token is an invalid sample: 0, or an error, as for a plain
  // step.
  bool has_invalid_token = false;
  for (int& token : tokens) {
    if (token < 0) {
      has_invalid_token = true;
      token = 0;
    }
  }
  if (has_invalid_token) {
    const auto& advanced_settings =
        Internals::executor_settings(*inner_).GetAdvancedSettings();
    if (advanced_settings.has_value() &&
        advanced_settings->error_on_invalid_sampled_token_id) {
      return absl::InternalError(
          "Invalid decode and sample result. The sampled token is negative. "
          "This is caused by invalid sampling or sampling from an invalid "
          "logits tensor, usually an overflowed logits tensor.");
    }
    ABSL_LOG(WARNING) << "Invalid decode and sample result. The sampled token "
                         "is casted to 0 to avoid crash.";
  }

  // The pending token and the accepted tokens are processed; the last token
  // is the new pending one.
  ABSL_RETURN_IF_ERROR(Internals::ConsumePendingToken(*inner_, pending.token));
  context.runtime_state().current_step += static_cast<int>(tokens.size());
  if (tokens.size() > 1) {
    processed_tokens.AddProcessedTokens(
        std::vector<int>(tokens.begin(), tokens.end() - 1));
  }
  ABSL_RETURN_IF_ERROR(processed_tokens.AddPendingInputToken(
      {std::make_shared<TokenData>(tokens.back())}));

  round_tokens.insert(round_tokens.end(), tokens.begin(), tokens.end());
  return std::vector<std::vector<int>>{std::move(round_tokens)};
}

absl::StatusOr<std::vector<std::vector<int>>>
SpeculativeDrafterExecutor::Decode() {
  return Decode(ExecutorDecodeParams());
}

absl::StatusOr<std::vector<std::vector<int>>>
SpeculativeDrafterExecutor::Decode(const ExecutorDecodeParams& decode_params) {
  const absl::Time decode_start = absl::Now();
  absl::StatusOr<std::vector<std::vector<int>>> tokens =
      DecodeStep(decode_params);
  ++num_decode_calls_;
  decode_time_ += absl::Now() - decode_start;
  if (tokens.ok() && !tokens->empty()) {
    const absl::Span<const int> emitted = tokens->front();
    num_decoded_tokens_ += static_cast<int64_t>(emitted.size());
    if (state_digest_) {
      for (int token : emitted) {
        token_digest_.UpdateInt32(static_cast<int32_t>(token));
      }
    }
  }
  return tokens;
}

absl::StatusOr<std::vector<std::vector<int>>>
SpeculativeDrafterExecutor::DecodeStep(
    const ExecutorDecodeParams& decode_params) {
  // The drafter continues from its last round only right after it. Cleared up
  // front, so that every error below leaves it cleared.
  const bool was_primed = primed_;
  primed_ = false;

  LlmContext& context = Internals::context(*inner_);
  ABSL_ASSIGN_OR_RETURN(SpeculativeDecodingController::Decision decision,
                        controller_.Decide(
                            decode_params.GetSpeculativeDecodingConfig().mode,
                            /*drafter_loaded=*/true,
                            /*load_drafter=*/[] { return absl::OkStatus(); },
                            context.runtime_config().sampler_params));
  const bool primed = context.runtime_state().ran_decode && was_primed;
  // A round moves the current step by up to `max_round_tokens()` tokens, and
  // by one more with a priming decode, all at once. Near the end of the
  // context, and where the caller takes fewer tokens than that, decode plainly
  // instead; such steps are not reported to the adaptive policy.
  if (decision.speculate) {
    if (Internals::signatures(*inner_).input_mrope_positions.has_value() ||
        Internals::prefill_signatures(*inner_)
            .input_mrope_positions.has_value()) {
      return absl::UnimplementedError(
          "Speculative decoding is not yet supported for 3D mRoPE models.");
    }
    RET_CHECK_EQ(context.runtime_config().output_heads.value_or(1), 1)
        << "Speculative decoding (MTP) only supports a single output head.";
    const int round_tokens = drafter_->max_round_tokens() + (primed ? 0 : 1);
    const int remaining_tokens =
        static_cast<int>(
            Internals::executor_settings(*inner_).GetMaxNumTokens()) -
        context.runtime_state().current_step;
    // The tokens that the caller takes before its response ends, if it said:
    // a round that emitted more would leave tokens in the context that the
    // caller never asked for.
    const std::optional<int> max_num_tokens_to_emit =
        decode_params.GetMaxNumTokensToEmit();
    if (round_tokens > remaining_tokens ||
        (max_num_tokens_to_emit.has_value() &&
         round_tokens > *max_num_tokens_to_emit)) {
      decision = SpeculativeDecodingController::Decision();
    }
  }
  const float lenience =
      decision.speculate
          ? decode_params.GetSpeculativeDecodingConfig().lenience.value_or(0.0f)
          : 0.0f;
  ABSL_RETURN_IF_ERROR(Internals::CheckSessionRandomState(
      *inner_, decode_params.GetRandomState(), lenience));

  const absl::Time step_start = absl::Now();
  std::vector<std::vector<int>> tokens;
  if (!decision.speculate) {
    ABSL_ASSIGN_OR_RETURN(tokens, PlainStep(decode_params));
  } else {
    auto round_tokens = SpeculativeStep(decode_params, primed, lenience);
    if (!round_tokens.ok()) {
      // Whatever the drafter knows of the context may be wrong now.
      InvalidateDrafter();
      return round_tokens.status();
    }
    tokens = *std::move(round_tokens);
  }
  const absl::Duration step_time = absl::Now() - step_start;
  if (!decision.speculate) {
    ++num_controller_plain_steps_;
    controller_plain_time_ += step_time;
  }

  if (decision.adaptive) {
    RET_CHECK(!tokens.empty());
    const int64_t switches = controller_.Observe(
        decision, /*tokens_emitted=*/static_cast<int>(tokens[0].size()),
        step_time);
    if (switches > 0) {
      Internals::executor_stats(*inner_).Accumulate(kMtpModeSwitchesMetric,
                                                    switches);
    }
  }
  primed_ = decision.speculate;
  return tokens;
}

absl::Status SpeculativeDrafterExecutor::SetCurrentStep(int current_step) {
  const absl::Status status = inner_->SetCurrentStep(current_step);
  InvalidateDrafter();
  return status;
}

absl::StatusOr<LlmExecutorSettings>
SpeculativeDrafterExecutor::GetExecutorSettings() const {
  ABSL_ASSIGN_OR_RETURN(LlmExecutorSettings settings,
                        inner_->GetExecutorSettings());
  settings.SetSpeculativeDecodingConfig(caller_speculative_decoding_config_);
  AdvancedSettings advanced_settings =
      settings.GetAdvancedSettings().value_or(AdvancedSettings());
  advanced_settings.sampler_handles_input = caller_sampler_handles_input_;
  settings.SetAdvancedSettings(advanced_settings);
  return settings;
}

absl::Status SpeculativeDrafterExecutor::ValidateConfig(
    const LlmExecutorSettings& executor_settings) const {
  return inner_->ValidateConfig(BaseExecutorSettings(executor_settings));
}

absl::Status SpeculativeDrafterExecutor::UpdateExecutorSettings(
    const LlmExecutorSettings& executor_settings) {
  ABSL_RETURN_IF_ERROR(
      inner_->UpdateExecutorSettings(BaseExecutorSettings(executor_settings)));
  KeepCallerSettings(executor_settings);
  return absl::OkStatus();
}

absl::Status SpeculativeDrafterExecutor::UpdateRuntimeState(
    const RuntimeState& runtime_state) {
  // The executor switches to another context, as in `RestoreContext()`.
  const absl::Status status = inner_->UpdateRuntimeState(runtime_state);
  InvalidateDrafter();
  controller_.OnContextSwitch();
  return status;
}

absl::Status SpeculativeDrafterExecutor::Reset() {
  const absl::Status status = inner_->Reset();
  InvalidateDrafter();
  return status;
}

absl::Status SpeculativeDrafterExecutor::RestoreContext(
    std::unique_ptr<LlmContext> context_data) {
  const absl::Status status = inner_->RestoreContext(std::move(context_data));
  InvalidateDrafter();
  controller_.OnContextSwitch();
  return status;
}

absl::Status SpeculativeDrafterExecutor::RestoreContext(
    std::unique_ptr<ProcessedContext> processed_context) {
  const absl::Status status =
      inner_->RestoreContext(std::move(processed_context));
  InvalidateDrafter();
  return status;
}

void SpeculativeDrafterExecutor::ResetExecutorStats() {
  inner_->ResetExecutorStats();
  // A benchmark resets the statistics before its first decode step, and
  // creates the stock executor's sampler ahead of that step. It finds the
  // stock executor by its type, which this executor does not have.
  if (const absl::Status status = inner_->InitializeSampler(); !status.ok()) {
    ABSL_LOG(WARNING) << "Failed to create the sampler ahead of the first "
                         "decode step: "
                      << status;
  }
}

}  // namespace litert::lm::nvidia
