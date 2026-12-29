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

#include "runtime/executor/nvidia/stateful_mtp/rolling_state_verifier.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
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
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_model_types.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_requirements.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampling_uniforms.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/status_macros.h"

namespace litert::lm::nvidia {
namespace {

constexpr absl::string_view kDecodeSignature = "decode";
constexpr absl::string_view kLogitsOutput = "logits";
// What checkpoint and replay may save before every pass.
constexpr size_t kMaxCheckpointBytes = size_t{1} << 30;
constexpr absl::string_view kPrefillPrefix = "prefill";
constexpr absl::string_view kVerifyPrefix = "verify";
constexpr absl::string_view kVstepPrefix = "kv_cache_vstep";
constexpr absl::string_view kStatePrefix = "kv_cache_";

// The name prefixes of the states that are indexed by position: a row of a
// pass writes the entry of its own position (or of its completed block) and
// reads only entries before it, so the entries of rejected rows are never
// read. Every other state needs per-row outputs to be rolled back.
constexpr absl::string_view kPositionIndexedStatePrefixes[] = {
    "kv_cache_k_",
    "kv_cache_v_",
    "k_cache_",
    "v_cache_",
    "kv_cache_idx_k_",
    "kv_cache_idx_blk_",
    "kv_cache_idx_block_k_",
};

// What `MtpStatsOptedIn()` has to say of a malformed LITERT_NVIDIA_MTP_STATS.
void LogWarning(absl::string_view message) { ABSL_LOG(WARNING) << message; }

// Whether LITERT_NVIDIA_MTP_VERIFY_PREPARE asks for
// `RollingStateVerifier::Options::prepare`. Read once per process.
bool PrepareOptedIn() {
  static const bool opted_in =
      ReadMtpOptIn("LITERT_NVIDIA_MTP_VERIFY_PREPARE", &LogWarning);
  return opted_in;
}

// Whether the environment leaves `Options::allow_checkpoint_replay` on:
// LITERT_NVIDIA_MTP_CHECKPOINT_REPLAY=0 turns it off, and a malformed value
// leaves it on. Read once per process.
bool CheckpointReplayAllowed() {
  static const bool allowed = [] {
    constexpr char kVariable[] = "LITERT_NVIDIA_MTP_CHECKPOINT_REPLAY";
    const char* value = std::getenv(kVariable);
    if (value == nullptr || value[0] == '\0') {
      return true;
    }
    switch (ParseMtpOptIn(value)) {
      case MtpOptIn::kOn:
        return true;
      case MtpOptIn::kOff:
        return false;
      case MtpOptIn::kMalformed:
        break;
    }
    LogWarning(
        absl::StrCat("Ignoring ", kVariable, "=", value, ": expected 0 or 1."));
    return true;
  }();
  return allowed;
}

// The buffer of `buffers` that holds the state `name` before a run: its
// input, or its output for a state whose inputs are not handed out. Null if
// the state has neither.
TensorBuffer* FindStateBuffer(LitertState::StateBuffers& buffers,
                              absl::string_view name) {
  if (const auto it = buffers.input_buffers.find(name);
      it != buffers.input_buffers.end()) {
    return &it->second;
  }
  if (const auto it = buffers.output_buffers.find(name);
      it != buffers.output_buffers.end()) {
    return &it->second;
  }
  return nullptr;
}

// Whether a pass with `buffers` binds the state buffers of `bound`: the same
// names, each with the same underlying buffer.
bool SameStateBuffers(const LitertState::StateBuffers& buffers,
                      const LitertState::StateBuffers& bound) {
  const auto same = [](const auto& map, const auto& bound_map) {
    if (map.size() != bound_map.size()) {
      return false;
    }
    for (const auto& [name, buffer] : map) {
      const auto it = bound_map.find(name);
      if (it == bound_map.end() || it->second.Get() != buffer.Get()) {
        return false;
      }
    }
    return true;
  };
  return same(buffers.input_buffers, bound.input_buffers) &&
         same(buffers.output_buffers, bound.output_buffers);
}

// Gives the rows from `first_row` on of `buffer`, an embedding input of a
// pass of `width` rows, the embeddings of `tokens`, which follow `preceding`,
// as the pass's lookup of all its rows gives them. With `zero_padding`, the
// rows after the tokens are zeroed, which is what the base model's verifier
// leaves there; the lookup leaves the default embedding.
absl::Status FillLateRows(EmbeddingLookupManager& lookup, TensorBuffer& buffer,
                          absl::Span<const int> tokens, int first_row,
                          absl::Span<const int> preceding, int width,
                          bool zero_padding) {
  ABSL_RETURN_IF_ERROR(lookup.LookupPrefill(
      tokens, &buffer, static_cast<size_t>(first_row), preceding));
  const int num_rows = first_row + static_cast<int>(tokens.size());
  if (!zero_padding || num_rows >= width) {
    return absl::OkStatus();
  }
  LITERT_ASSIGN_OR_RETURN(const size_t packed_size, buffer.PackedSize());
  const size_t row_size = packed_size / static_cast<size_t>(width);
  LITERT_ASSIGN_OR_RETURN(
      auto lock_and_address,
      TensorBufferScopedLock::Create(buffer, TensorBuffer::LockMode::kWrite));
  std::memset(static_cast<char*>(lock_and_address.second) +
                  static_cast<size_t>(num_rows) * row_size,
              0, static_cast<size_t>(width - num_rows) * row_size);
  return absl::OkStatus();
}

// Parses `kv_cache_vstep<t>_<suffix>` into `(t, "kv_cache_<suffix>")`.
absl::StatusOr<std::pair<int, std::string>> ParseVstepOutputName(
    absl::string_view output_name, int width) {
  absl::string_view rest = output_name.substr(kVstepPrefix.size());
  const size_t sep = rest.find('_');
  int step = -1;
  if (sep == absl::string_view::npos || sep == 0 || sep + 1 >= rest.size() ||
      !absl::SimpleAtoi(rest.substr(0, sep), &step)) {
    return absl::FailedPreconditionError(
        absl::StrCat("Malformed verify step state output: ", output_name, "."));
  }
  if (step < 0 || step >= width - 1) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Verify step state output ", output_name, " has step index ", step,
        " outside [0, ", width - 2, "]."));
  }
  return std::make_pair(step, absl::StrCat(kStatePrefix, rest.substr(sep + 1)));
}

bool HasRingNameToken(absl::string_view name) {
  for (absl::string_view token : absl::StrSplit(name, '_')) {
    if (token == "ring") return true;
  }
  return false;
}

// Whether the executor metadata declares `state_name` a global key or value
// cache, which is indexed by position.
bool IsGlobalCacheInMetadata(const proto::ExecutorMetadata* executor_metadata,
                             absl::string_view state_name) {
  if (executor_metadata == nullptr) {
    return false;
  }
  for (const proto::StateBuffer& state_buffer :
       executor_metadata->llm_executor_metadata().state_buffers()) {
    if (state_buffer.type() != proto::StateBuffer::TYPE_GLOBAL_KEY_CACHE &&
        state_buffer.type() != proto::StateBuffer::TYPE_GLOBAL_VALUE_CACHE) {
      continue;
    }
    if (state_buffer.prefill_input_name() == state_name ||
        state_buffer.prefill_output_name() == state_name ||
        state_buffer.decode_input_name() == state_name ||
        state_buffer.decode_output_name() == state_name) {
      return true;
    }
  }
  return false;
}

// Whether `state_name` is positively known to be indexed by position: by the
// executor metadata, or by its name.
bool IsPositionIndexedState(const proto::ExecutorMetadata* executor_metadata,
                            absl::string_view state_name) {
  if (IsGlobalCacheInMetadata(executor_metadata, state_name)) {
    return true;
  }
  for (absl::string_view prefix : kPositionIndexedStatePrefixes) {
    if (absl::StartsWith(state_name, prefix)) {
      return true;
    }
  }
  return false;
}

absl::string_view InternKey(std::set<std::string, std::less<>>& pool,
                            absl::string_view key) {
  auto it = pool.find(key);
  if (it == pool.end()) {
    it = pool.emplace(key).first;
  }
  return *it;
}

LitertState::StateBuffers RekeyStateBuffers(
    std::set<std::string, std::less<>>& pool, LitertState::StateBuffers raw) {
  LitertState::StateBuffers rekeyed;
  rekeyed.input_buffers.reserve(raw.input_buffers.size());
  for (auto& [key, buf] : raw.input_buffers) {
    rekeyed.input_buffers.emplace(InternKey(pool, key), std::move(buf));
  }
  rekeyed.output_buffers.reserve(raw.output_buffers.size());
  for (auto& [key, buf] : raw.output_buffers) {
    rekeyed.output_buffers.emplace(InternKey(pool, key), std::move(buf));
  }
  return rekeyed;
}

absl::StatusOr<SelectedVerifySignature> SelectFromSignatures(
    absl::Span<const SimpleSignature> signatures,
    std::optional<int> requested_draft_tokens,
    absl::Span<const std::string> selected_signatures) {
  if (requested_draft_tokens.has_value() && *requested_draft_tokens < 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("Requested draft tokens must be >= 1, got ",
                     *requested_draft_tokens, "."));
  }
  const int min_width =
      requested_draft_tokens.has_value() ? *requested_draft_tokens + 1 : 2;
  std::optional<SelectedVerifySignature> best;
  std::vector<int> available_widths;
  for (const SimpleSignature& sig : signatures) {
    if (!absl::StartsWith(sig.Key(), kVerifyPrefix)) continue;
    if (!selected_signatures.empty() &&
        !absl::c_linear_search(selected_signatures, sig.Key())) {
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(
        ModelSignatures sig_names,
        GetModelSignaturesFromInputOutputNames(
            sig.InputNames(), sig.OutputNames(), /*strict=*/false));
    if (sig_names.input_positions.empty() || sig_names.output_logits.empty()) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(RankedTensorType pos_type,
                            sig.InputTensorType(sig_names.input_positions));
    const auto dims = pos_type.Layout().Dimensions();
    if (dims.size() != 1 || dims[0] < 2) continue;
    const int width = static_cast<int>(dims[0]);
    available_widths.push_back(width);
    if (width >= min_width && (!best.has_value() || width < best->width)) {
      best = SelectedVerifySignature{.key = std::string(sig.Key()),
                                     .width = width};
    }
  }
  if (!best.has_value()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "No usable verify signature with width >= ", min_width,
        " (available widths: [", absl::StrJoin(available_widths, ", "), "])."));
  }
  return *std::move(best);
}

struct RollingStateEntry {
  std::string state_name;
  size_t byte_size = 0;
  // Owned strings whose `string_view`s are bound as output map keys.
  std::vector<std::string> vstep_names;
  // Fixed output buffers indexed by step t in [0, W - 2].
  std::vector<TensorBuffer> vstep_buffers;
  // Optional scratch input buffer when `copy_rolling_inputs` is enabled.
  std::optional<TensorBuffer> input_scratch;
};

// Checks that every shared state tensor of `verify_signature` supports the
// non-host buffer type used by `decode` (or any active `prefill*` signature,
// matching `LitertState::Create`) on both input and output bindings.
absl::Status CheckVerifyStateBufferCompatibility(
    const CompiledModel& base_model, absl::string_view verify_signature,
    absl::Span<const std::string> state_names,
    absl::Span<const std::string> selected_signatures) {
  if (state_names.empty()) return absl::OkStatus();

  LITERT_ASSIGN_OR_RETURN(std::vector<absl::string_view> sig_keys,
                          base_model.GetSignatureKeys());
  auto is_selected = [&](absl::string_view key) {
    return selected_signatures.empty() ||
           absl::c_linear_search(selected_signatures, key);
  };

  std::vector<absl::string_view> reference_sigs;
  if (absl::c_linear_search(sig_keys, kDecodeSignature) &&
      is_selected(kDecodeSignature)) {
    reference_sigs.push_back(kDecodeSignature);
  }
  for (absl::string_view key : sig_keys) {
    if (absl::StartsWith(key, kPrefillPrefix) && is_selected(key)) {
      reference_sigs.push_back(key);
    }
  }

  std::vector<TensorBufferType> state_types;
  std::vector<std::vector<TensorBufferType>> verify_in_types;
  std::vector<std::vector<TensorBufferType>> verify_out_types;
  state_types.reserve(state_names.size());
  verify_in_types.reserve(state_names.size());
  verify_out_types.reserve(state_names.size());

  for (const std::string& state_name : state_names) {
    std::vector<std::vector<TensorBufferType>> ref_type_lists;
    ref_type_lists.reserve(reference_sigs.size());
    for (absl::string_view ref_sig : reference_sigs) {
      auto req = base_model.GetInputBufferRequirements(ref_sig, state_name);
      if (!req.HasValue()) continue;
      auto types = req->SupportedTypes();
      if (!types.HasValue() || types->empty()) continue;
      ref_type_lists.push_back(std::move(*types));
    }
    std::vector<absl::Span<const TensorBufferType>> ref_spans;
    ref_spans.reserve(ref_type_lists.size());
    for (const std::vector<TensorBufferType>& list : ref_type_lists) {
      ref_spans.push_back(list);
    }
    state_types.push_back(ResolvePreferredStateBufferType(ref_spans));

    LITERT_ASSIGN_OR_RETURN(
        TensorBufferRequirements in_req,
        base_model.GetInputBufferRequirements(verify_signature, state_name));
    LITERT_ASSIGN_OR_RETURN(std::vector<TensorBufferType> in_supported,
                            in_req.SupportedTypes());
    verify_in_types.push_back(std::move(in_supported));

    LITERT_ASSIGN_OR_RETURN(
        TensorBufferRequirements out_req,
        base_model.GetOutputBufferRequirements(verify_signature, state_name));
    LITERT_ASSIGN_OR_RETURN(std::vector<TensorBufferType> out_supported,
                            out_req.SupportedTypes());
    verify_out_types.push_back(std::move(out_supported));
  }

  std::vector<StateBufferCompatibilityCheck> checks;
  checks.reserve(state_names.size());
  for (size_t i = 0; i < state_names.size(); ++i) {
    checks.push_back(StateBufferCompatibilityCheck{
        .tensor_name = state_names[i],
        .state_type = state_types[i],
        .input_supported_types = verify_in_types[i],
        .output_supported_types = verify_out_types[i],
    });
  }
  return CheckStateBufferCompatibility(verify_signature, checks);
}

}  // namespace

struct RollingStateVerifier::PassContext {
  CompiledModel& base_model;
  TensorBufferCopier& copier;
  EmbeddingLookupManager* per_layer_embedding_lookup = nullptr;
  std::optional<std::string> ple_input_name;
  bool ple_is_windowed = false;
  bool copy_rolling_inputs = false;
  std::vector<RollingStateEntry> rolling_states;
  LlmLiteRtVerifier::PassRunner inner_runner;

  // Valid only during a single `Verify()` call.
  absl::Span<const int> current_pass_ids;
  absl::Span<const int> current_preceding_tokens;

  // The step-state outputs bound so far.
  int64_t step_output_binds = 0;

  // With `Options::timing_stats`: when the pass runner of the `Verify()` call
  // under way got to each of its steps. A `Verify()` call that succeeds ran
  // the runner, and counts the times between them.
  struct RunnerTimes {
    absl::Time entry;
    absl::Time step_outputs_bound;
    absl::Time inputs_copied;
    absl::Time run_start;
    absl::Time run_end;
  };
  bool time_runs = false;
  RunnerTimes times;

  // For `Prepare()`: the lookup and the input of the token embeddings; the
  // input is unset for a signature that takes token ids.
  EmbeddingLookupManager* embedding_lookup = nullptr;
  std::optional<std::string> embeddings_input_name;
  // `Prepare()` is under way: the runner does all but the run, which it
  // leaves to `StartPostponedRun()`.
  bool postpone = false;
  // What the runner of the postponed run was given. The maps are the base
  // model verifier's own, which live as long as this.
  std::string postponed_signature_key;
  absl::flat_hash_map<absl::string_view, TensorBuffer>* postponed_inputs =
      nullptr;
  absl::flat_hash_map<absl::string_view, TensorBuffer>* postponed_outputs =
      nullptr;

  // Starts the run that the runner postponed, as the runner starts one.
  absl::Status StartPostponedRun() {
    if (inner_runner != nullptr) {
      return inner_runner(postponed_signature_key, *postponed_inputs,
                          *postponed_outputs);
    }
    bool async = true;
    LITERT_RETURN_IF_ERROR(base_model.RunAsync(
        postponed_signature_key, *postponed_inputs, *postponed_outputs, async));
    return absl::OkStatus();
  }
};

// A pass that `Prepare()` prepared, up to its run.
struct RollingStateVerifier::PreparedPass {
  // What the `Verify()` call that completes the pass has to match.
  int position = 0;
  int pending_token = 0;
  std::vector<int> known_drafts;
  int num_drafts = 0;
  const StateInterface* state = nullptr;
  std::vector<int> preceding_tokens;
  // The state buffers that the pass binds.
  LitertState::StateBuffers state_buffers;

  // With `Options::timing_stats`, for the statistics of the pass: the time of
  // `Prepare()` before the base model's verifier, the times in it (`fill`,
  // the three steps of the binding, and `tail`, after the binding), and those
  // of `Verify()` (the rows left to it, the run, sampling and acceptance).
  absl::Duration prep_time = absl::ZeroDuration();
  absl::Duration fill_time = absl::ZeroDuration();
  absl::Duration vstep_bind_time = absl::ZeroDuration();
  absl::Duration input_copy_time = absl::ZeroDuration();
  absl::Duration ple_refill_time = absl::ZeroDuration();
  absl::Duration tail_time = absl::ZeroDuration();
  absl::Duration late_time = absl::ZeroDuration();
  absl::Duration run_time = absl::ZeroDuration();
  absl::Duration sample_time = absl::ZeroDuration();
};

// With `RollbackMode::kReplay`: what saves and restores the states, and what
// runs the kept rows again.
struct RollingStateVerifier::ReplayContext {
  // A state that is saved before every pass.
  struct SavedState {
    std::string state_name;
    size_t byte_size = 0;
    TensorBuffer scratch;
  };

  CompiledModel& base_model;
  // Every state that is not indexed by position.
  std::vector<SavedState> saved_states;
  EmbeddingLookupManager* per_layer_embedding_lookup = nullptr;
  // The per-layer embedding input of `decode`, if its embeddings are windowed:
  // the runner refills it, as the runner of the verify passes does.
  std::optional<std::string> windowed_ple_input_name;
  LlmLiteRtVerifier::PassRunner inner_runner;

  // Valid only during one replayed row: its token, and the tokens before it.
  absl::Span<const int> current_row;
  absl::Span<const int> current_preceding_tokens;

  // Runs single rows on the `decode` signature. Never samples.
  std::unique_ptr<LlmLiteRtVerifier> replayer;
};

absl::StatusOr<SelectedVerifySignature> SelectRollingVerifySignature(
    const Model& base_model, std::optional<int> requested_draft_tokens,
    absl::Span<const std::string> selected_signatures) {
  LITERT_ASSIGN_OR_RETURN(std::vector<SimpleSignature> signatures,
                          base_model.GetSignatures());
  return SelectFromSignatures(signatures, requested_draft_tokens,
                              selected_signatures);
}

absl::StatusOr<SelectedVerifySignature> SelectRollingVerifySignature(
    const CompiledModel& base_model, std::optional<int> requested_draft_tokens,
    absl::Span<const std::string> selected_signatures) {
  LITERT_ASSIGN_OR_RETURN(std::vector<SimpleSignature> signatures,
                          base_model.GetSignatures());
  return SelectFromSignatures(signatures, requested_draft_tokens,
                              selected_signatures);
}

TensorBufferType ResolvePreferredStateBufferType(
    absl::Span<const absl::Span<const TensorBufferType>>
        reference_supported_types) {
  for (absl::Span<const TensorBufferType> types : reference_supported_types) {
    if (!types.empty() && types[0] != TensorBufferType::kHostMemory) {
      return types[0];
    }
  }
  return TensorBufferType::kHostMemory;
}

absl::Status CheckStateBufferCompatibility(
    absl::string_view signature_key,
    absl::Span<const StateBufferCompatibilityCheck> checks) {
  int mismatch_count = 0;
  absl::string_view first_mismatch;
  for (const StateBufferCompatibilityCheck& check : checks) {
    if (check.state_type == TensorBufferType::kHostMemory) {
      continue;
    }
    const bool input_ok =
        absl::c_linear_search(check.input_supported_types, check.state_type);
    const bool output_ok =
        absl::c_linear_search(check.output_supported_types, check.state_type);
    if (!input_ok || !output_ok) {
      if (mismatch_count == 0) {
        first_mismatch = check.tensor_name;
      }
      ++mismatch_count;
    }
  }
  if (mismatch_count > 0) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Signature ", signature_key, " has ", mismatch_count,
        " incompatible state tensor(s) (first: ", first_mismatch,
        "): the installed NVIDIA compiler plugin runs these states on the CPU "
        "in ",
        signature_key,
        ", so it cannot share the model's device state buffers; update the "
        "NVIDIA compiler and dispatch libraries, or pass "
        "--speculative_decoding=off."));
  }
  return absl::OkStatus();
}

RollingStateVerifier::RollingStateVerifier(
    CompiledModel& base_model, TensorBufferCopier& copier,
    bool enable_ring_guard, bool timing_stats, bool prepare,
    StatePlanSummary state_plan_summary, std::vector<int> ring_sizes,
    std::unique_ptr<PassContext> pass_context,
    std::unique_ptr<ReplayContext> replay, int checkpoint_states,
    std::unique_ptr<LlmLiteRtVerifier> verifier)
    : base_model_(base_model),
      copier_(copier),
      enable_ring_guard_(enable_ring_guard),
      state_plan_summary_(state_plan_summary),
      ring_sizes_(std::move(ring_sizes)),
      pass_context_(std::move(pass_context)),
      replay_(std::move(replay)),
      checkpoint_states_(checkpoint_states),
      verifier_(std::move(verifier)),
      prepare_(prepare) {
  if (timing_stats) {
    timing_ = TimingStats{};
    timing_->kept.assign(static_cast<size_t>(width()), 0);
  }
}

RollingStateVerifier::~RollingStateVerifier() {
  if (const std::optional<TimingStats> stats = timing_stats();
      stats.has_value()) {
    ABSL_LOG(INFO) << FormatTimingStats(*stats);
  }
}

std::optional<RollingStateVerifier::TimingStats>
RollingStateVerifier::timing_stats() const {
  if (!timing_.has_value()) {
    return std::nullopt;
  }
  TimingStats stats = *timing_;
  stats.rollbacks = rollbacks_;
  stats.rollback_time = rollback_time_;
  return stats;
}

int64_t RollingStateVerifier::step_output_binds() const {
  return pass_context_->step_output_binds;
}

std::string RollingStateVerifier::FormatTimingStats(const TimingStats& stats) {
  return absl::StrCat(
      "RollingStateVerifier timing: passes=", stats.passes,
      " rollbacks=", stats.rollbacks, " full=", stats.full, " kept=[",
      absl::StrJoin(stats.kept, ","), "]",
      " prep_ms=", absl::ToDoubleMilliseconds(stats.prep_time),
      " pass_ms=", absl::ToDoubleMilliseconds(stats.pass_time),
      " bind_ms=", absl::ToDoubleMilliseconds(stats.bind_time),
      " run_ms=", absl::ToDoubleMilliseconds(stats.run_time),
      " rollback_ms=", absl::ToDoubleMilliseconds(stats.rollback_time),
      " commit_ms=", absl::ToDoubleMilliseconds(stats.commit_time),
      " fill_ms=", absl::ToDoubleMilliseconds(stats.fill_time),
      " vstep_bind_ms=", absl::ToDoubleMilliseconds(stats.vstep_bind_time),
      " input_copy_ms=", absl::ToDoubleMilliseconds(stats.input_copy_time),
      " ple_refill_ms=", absl::ToDoubleMilliseconds(stats.ple_refill_time),
      " sample_ms=", absl::ToDoubleMilliseconds(stats.sample_time),
      " prepared=", stats.prepared,
      " late_ms=", absl::ToDoubleMilliseconds(stats.late_time),
      " rollback_bytes=", stats.rollback_bytes);
}

absl::StatusOr<std::unique_ptr<RollingStateVerifier>>
RollingStateVerifier::Create(const SpeculativeDrafterHost& host,
                             std::optional<int> requested_draft_tokens) {
  return Create(host,
                Options{.requested_draft_tokens = requested_draft_tokens});
}

absl::StatusOr<std::unique_ptr<RollingStateVerifier>>
RollingStateVerifier::Create(const SpeculativeDrafterHost& host,
                             const Options& options) {
  if (host.copier == nullptr) {
    return absl::InvalidArgumentError(
        "RollingStateVerifier requires a non-null TensorBufferCopier.");
  }

  ABSL_ASSIGN_OR_RETURN(const SelectedVerifySignature selected,
                        SelectRollingVerifySignature(
                            host.base_model, options.requested_draft_tokens,
                            host.executor_settings.GetSelectedSignatures()));
  LITERT_ASSIGN_OR_RETURN(SimpleSignature sig,
                          host.base_model.FindSignature(selected.key));
  const int width = selected.width;

  const std::vector<absl::string_view> sig_input_names = sig.InputNames();
  const std::vector<absl::string_view> sig_output_names = sig.OutputNames();
  absl::flat_hash_set<absl::string_view> output_names(sig_output_names.begin(),
                                                      sig_output_names.end());
  std::vector<std::string> state_names;
  absl::flat_hash_set<std::string> state_name_set;
  for (absl::string_view name : sig_input_names) {
    const bool is_state = host.state != nullptr ? host.state->Contains(name)
                                                : absl::StrContains(name, "kv");
    if (is_state && output_names.contains(name)) {
      state_names.emplace_back(name);
      state_name_set.emplace(name);
    }
  }
  absl::c_sort(state_names);

  ABSL_RETURN_IF_ERROR(CheckVerifyStateBufferCompatibility(
      host.base_model, selected.key, state_names,
      host.executor_settings.GetSelectedSignatures()));

  // Group `kv_cache_vstep<t>_<suffix>` outputs by their base state name.
  absl::flat_hash_map<std::string, std::vector<std::optional<std::string>>>
      vstep_by_state;
  for (absl::string_view output_name : sig_output_names) {
    if (!absl::StartsWith(output_name, kVstepPrefix)) continue;
    ABSL_ASSIGN_OR_RETURN(auto parsed,
                          ParseVstepOutputName(output_name, width));
    const int step = parsed.first;
    const std::string& state_name = parsed.second;
    if (!state_name_set.contains(state_name)) {
      return absl::FailedPreconditionError(
          absl::StrCat("Verify step state output ", output_name,
                       " has no matching state tensor ", state_name, "."));
    }
    auto& slots = vstep_by_state[state_name];
    if (slots.empty()) slots.resize(static_cast<size_t>(width - 1));
    if (slots[step].has_value()) {
      return absl::FailedPreconditionError(
          absl::StrCat("Duplicate verify step state output for ", state_name,
                       " step ", step, "."));
    }
    slots[step] = std::string(output_name);
  }

  std::vector<RollingStateEntry> rolling_states;
  std::vector<int> ring_sizes;
  StatePlanSummary summary;
  // The states that are not indexed by position, with their sizes: what
  // checkpoint and replay saves. And those of them that nothing else can roll
  // back, which make the verifier use it.
  std::vector<std::pair<std::string, size_t>> saved_states;
  std::vector<std::pair<std::string, size_t>> checkpoint_states;

  for (const std::string& state_name : state_names) {
    LITERT_ASSIGN_OR_RETURN(RankedTensorType state_type,
                            sig.InputTensorType(state_name));
    LITERT_ASSIGN_OR_RETURN(size_t state_bytes, state_type.Bytes());

    if (auto it = vstep_by_state.find(state_name); it != vstep_by_state.end()) {
      RollingStateEntry entry;
      entry.state_name = state_name;
      entry.byte_size = state_bytes;
      entry.vstep_names.reserve(static_cast<size_t>(width - 1));
      entry.vstep_buffers.reserve(static_cast<size_t>(width - 1));
      for (int t = 0; t < width - 1; ++t) {
        if (!it->second[t].has_value()) {
          return absl::FailedPreconditionError(
              absl::StrCat("Incomplete rolling verify states for ", state_name,
                           ": missing step ", t, " of [0, ", width - 2, "]."));
        }
        const std::string& vstep_name = *it->second[t];
        LITERT_ASSIGN_OR_RETURN(
            TensorBuffer buf,
            host.base_model.CreateOutputBuffer(selected.key, vstep_name));
        LITERT_ASSIGN_OR_RETURN(size_t vstep_bytes, buf.PackedSize());
        LITERT_ASSIGN_OR_RETURN(RankedTensorType vstep_type, buf.TensorType());
        if (vstep_bytes != state_bytes ||
            vstep_type.ElementType() != state_type.ElementType()) {
          return absl::FailedPreconditionError(
              absl::StrCat("Verify step state ", vstep_name, " (", vstep_bytes,
                           " bytes) does not match state ", state_name, " (",
                           state_bytes, " bytes)."));
        }
        entry.vstep_names.push_back(vstep_name);
        entry.vstep_buffers.push_back(std::move(buf));
      }
      if (options.copy_rolling_inputs) {
        LITERT_ASSIGN_OR_RETURN(
            TensorBuffer scratch,
            host.base_model.CreateInputBuffer(selected.key, state_name));
        entry.input_scratch = std::move(scratch);
      }
      rolling_states.push_back(std::move(entry));
      ++summary.rolling_states;
      saved_states.emplace_back(state_name, state_bytes);
      continue;
    }

    const auto dims = state_type.Layout().Dimensions();
    if (HasRingNameToken(state_name) && dims.size() == 3 && dims[0] == 1) {
      const int ring_size = static_cast<int>(dims[1]);
      if (ring_size < 1) {
        return absl::FailedPreconditionError(
            absl::StrCat("Position ring state ", state_name,
                         " has invalid ring size ", ring_size, "."));
      }
      ring_sizes.push_back(ring_size);
      ++summary.position_ring_states;
      saved_states.emplace_back(state_name, state_bytes);
      continue;
    }

    if (IsPositionIndexedState(host.executor_metadata, state_name)) {
      ++summary.position_indexed_states;
      continue;
    }

    // Neither per-row outputs nor a cache that is indexed by position: the
    // rows of rejected drafts would stay in the state.
    saved_states.emplace_back(state_name, state_bytes);
    checkpoint_states.emplace_back(state_name, state_bytes);
  }

  const bool replay = !checkpoint_states.empty();
  if (replay) {
    const auto& [first_name, first_bytes] = checkpoint_states.front();
    const absl::string_view first_suffix =
        absl::StartsWith(first_name, kStatePrefix)
            ? absl::string_view(first_name).substr(kStatePrefix.size())
            : absl::string_view(first_name);
    const bool allowed = options.allow_checkpoint_replay.has_value()
                             ? *options.allow_checkpoint_replay
                             : CheckpointReplayAllowed();
    if (!allowed) {
      return absl::FailedPreconditionError(absl::StrCat(
          "State tensor ", first_name, " (", first_bytes,
          " bytes) of signature ", selected.key, " has no per-row outputs ",
          kVstepPrefix, "<t>_", first_suffix, " for t in [0, ", width - 2,
          "] and is not a cache that is indexed by position, so a verify pass "
          "that rejects a draft could not roll it back, and checkpoint and "
          "replay is turned off; export the per-row verify states, or pass "
          "--speculative_decoding=off."));
    }
    LITERT_ASSIGN_OR_RETURN(std::vector<absl::string_view> signature_keys,
                            host.base_model.GetSignatureKeys());
    const std::vector<std::string>& selected_signatures =
        host.executor_settings.GetSelectedSignatures();
    if (!absl::c_linear_search(signature_keys, kDecodeSignature) ||
        (!selected_signatures.empty() &&
         !absl::c_linear_search(selected_signatures, kDecodeSignature))) {
      return absl::FailedPreconditionError(absl::StrCat(
          "State tensor ", first_name, " of signature ", selected.key,
          " has no per-row outputs ", kVstepPrefix, "<t>_", first_suffix,
          " and can only be rolled back by replaying rows on the ",
          kDecodeSignature,
          " signature, which is not among the model's selected signatures; "
          "export the per-row verify states, or pass "
          "--speculative_decoding=off."));
    }
    size_t saved_bytes = 0;
    for (const auto& [name, bytes] : saved_states) {
      saved_bytes += bytes;
    }
    if (saved_bytes > kMaxCheckpointBytes) {
      return absl::FailedPreconditionError(absl::StrCat(
          "State tensor ", first_name, " of signature ", selected.key,
          " has no per-row outputs ", kVstepPrefix, "<t>_", first_suffix,
          ", and rolling it back by checkpoint and replay would copy ",
          saved_bytes, " bytes before every verify pass, more than the ",
          kMaxCheckpointBytes,
          " allowed; if it is a cache that is indexed by position, declare it "
          "a global key or value cache in the executor metadata, else export "
          "the per-row verify states, or pass --speculative_decoding=off."));
    }
    for (const auto& [name, bytes] : checkpoint_states) {
      ABSL_LOG(WARNING)
          << "RollingStateVerifier (" << selected.key << "): state " << name
          << " (" << bytes
          << " bytes) has no per-row outputs and is not known to be indexed "
             "by position; rolling back by checkpoint and replay, which runs "
             "the kept rows of every partially accepted pass again.";
    }
  }

  ABSL_LOG(INFO) << "RollingStateVerifier (" << selected.key << ", W=" << width
                 << "): " << summary.rolling_states << " rolling, "
                 << summary.position_ring_states << " position_ring, "
                 << summary.position_indexed_states
                 << " position_indexed states, " << checkpoint_states.size()
                 << " checkpoint states; rollback by "
                 << (replay ? "checkpoint and replay." : "rows.");
  if (!options.enable_ring_guard && !ring_sizes.empty()) {
    ABSL_LOG(WARNING)
        << "RollingStateVerifier (" << selected.key
        << "): micro-block guard disabled (measurements only; output is not "
           "exact without ring step outputs).";
  }

  ABSL_ASSIGN_OR_RETURN(ModelSignatures sig_names,
                        GetModelSignaturesFromInputOutputNames(
                            sig.InputNames(), sig.OutputNames(),
                            /*strict=*/false));
  const bool ple_is_windowed =
      sig_names.input_per_layer_embeddings.has_value() &&
      host.per_layer_embedding_lookup != nullptr &&
      host.per_layer_embedding_lookup->GetTextEmbeddingLookup() != nullptr &&
      host.per_layer_embedding_lookup->GetTextEmbeddingLookup()
              ->GetTokenWindowSize() > 1;

  LlmLiteRtVerifier::PassRunner inner_runner;
  if (host.make_verify_pass_runner != nullptr) {
    inner_runner = host.make_verify_pass_runner();
  }

  const bool timing_stats = options.timing_stats.has_value()
                                ? *options.timing_stats
                                : MtpStatsOptedIn(&LogWarning);

  auto pass_context = std::make_unique<PassContext>(PassContext{
      .base_model = host.base_model,
      .copier = *host.copier,
      .per_layer_embedding_lookup = host.per_layer_embedding_lookup,
      .ple_input_name = sig_names.input_per_layer_embeddings,
      .ple_is_windowed = ple_is_windowed,
      .copy_rolling_inputs = options.copy_rolling_inputs,
      .rolling_states = std::move(rolling_states),
      .inner_runner = std::move(inner_runner),
  });
  pass_context->time_runs = timing_stats;
  pass_context->embedding_lookup = host.embedding_lookup;
  pass_context->embeddings_input_name = sig_names.input_embeddings;
  const bool prepare =
      options.prepare.has_value() ? *options.prepare : PrepareOptedIn();

  PassContext* raw_ctx = pass_context.get();
  LlmLiteRtVerifier::PassRunner wrapped_runner =
      [raw_ctx](
          absl::string_view signature_key,
          absl::flat_hash_map<absl::string_view, TensorBuffer>& input_buffers,
          absl::flat_hash_map<absl::string_view, TensorBuffer>& output_buffers)
      -> absl::Status {
    if (raw_ctx->time_runs) {
      raw_ctx->times.entry = absl::Now();
    }
    // 1. Bind fixed `kv_cache_vstep*` output buffers (never pre-filled).
    for (RollingStateEntry& entry : raw_ctx->rolling_states) {
      for (size_t t = 0; t < entry.vstep_buffers.size(); ++t) {
        LITERT_RETURN_IF_ERROR(entry.vstep_buffers[t].ClearEvent());
        LITERT_ASSIGN_OR_RETURN(TensorBuffer dup,
                                entry.vstep_buffers[t].Duplicate());
        output_buffers.insert_or_assign(absl::string_view(entry.vstep_names[t]),
                                        std::move(dup));
        ++raw_ctx->step_output_binds;
      }
    }

    // 2. Optional CPU read-after-write guard for in-place rolling states.
    if (raw_ctx->time_runs) {
      raw_ctx->times.step_outputs_bound = absl::Now();
    }
    if (raw_ctx->copy_rolling_inputs && !raw_ctx->rolling_states.empty()) {
      std::vector<TensorBufferRegionCopy> input_copies;
      input_copies.reserve(raw_ctx->rolling_states.size());
      for (RollingStateEntry& entry : raw_ctx->rolling_states) {
        auto it = input_buffers.find(entry.state_name);
        if (it == input_buffers.end() || !entry.input_scratch.has_value()) {
          continue;
        }
        input_copies.push_back(TensorBufferRegionCopy{
            .src = &it->second,
            .src_offset = 0,
            .dst = &*entry.input_scratch,
            .dst_offset = 0,
            .size = entry.byte_size,
        });
      }
      ABSL_RETURN_IF_ERROR(raw_ctx->copier.Copy(input_copies));
      for (RollingStateEntry& entry : raw_ctx->rolling_states) {
        if (!entry.input_scratch.has_value() ||
            !input_buffers.contains(entry.state_name)) {
          continue;
        }
        LITERT_ASSIGN_OR_RETURN(TensorBuffer dup,
                                entry.input_scratch->Duplicate());
        input_buffers.insert_or_assign(absl::string_view(entry.state_name),
                                       std::move(dup));
      }
    }

    // 3. Refill windowed per-layer embeddings with `preceding_tokens`.
    if (raw_ctx->time_runs) {
      raw_ctx->times.inputs_copied = absl::Now();
    }
    if (raw_ctx->ple_is_windowed && raw_ctx->ple_input_name.has_value()) {
      auto it = input_buffers.find(*raw_ctx->ple_input_name);
      if (it == input_buffers.end()) {
        return absl::InternalError(
            absl::StrCat("Missing per-layer embedding input buffer: ",
                         *raw_ctx->ple_input_name, "."));
      }
      ABSL_RETURN_IF_ERROR(raw_ctx->per_layer_embedding_lookup->LookupPrefill(
          raw_ctx->current_pass_ids, &it->second, /*token_offset=*/0,
          raw_ctx->current_preceding_tokens));
    }

    // 4. Invoke the wrapped base-model pass runner.
    if (raw_ctx->time_runs) {
      raw_ctx->times.run_start = absl::Now();
    }
    if (raw_ctx->postpone) {
      // `Prepare()`: the run is `StartPostponedRun()`'s, with these buffers.
      raw_ctx->postponed_signature_key = std::string(signature_key);
      raw_ctx->postponed_inputs = &input_buffers;
      raw_ctx->postponed_outputs = &output_buffers;
      return absl::OkStatus();
    }
    // Notes the end of the run, however it ends.
    const absl::Cleanup time_run = [raw_ctx] {
      if (raw_ctx->time_runs) {
        raw_ctx->times.run_end = absl::Now();
      }
    };
    if (raw_ctx->inner_runner != nullptr) {
      return raw_ctx->inner_runner(signature_key, input_buffers,
                                   output_buffers);
    }
    bool async = true;
    LITERT_RETURN_IF_ERROR(raw_ctx->base_model.RunAsync(
        signature_key, input_buffers, output_buffers, async));
    return absl::OkStatus();
  };

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<LlmLiteRtVerifier> verifier,
      LlmLiteRtVerifier::Create(
          host.env, host.base_model, selected.key, host.executor_settings,
          host.embedding_lookup, host.per_layer_embedding_lookup,
          host.executor_metadata, std::move(wrapped_runner)));

  std::unique_ptr<ReplayContext> replay_context;
  if (replay) {
    replay_context = std::make_unique<ReplayContext>(ReplayContext{
        .base_model = host.base_model,
        .per_layer_embedding_lookup = host.per_layer_embedding_lookup,
    });
    replay_context->saved_states.reserve(saved_states.size());
    for (const auto& [name, bytes] : saved_states) {
      LITERT_ASSIGN_OR_RETURN(
          TensorBuffer scratch,
          host.base_model.CreateInputBuffer(selected.key, name));
      replay_context->saved_states.push_back(ReplayContext::SavedState{
          .state_name = name,
          .byte_size = bytes,
          .scratch = std::move(scratch),
      });
    }
    LITERT_ASSIGN_OR_RETURN(SimpleSignature decode_sig,
                            host.base_model.FindSignature(kDecodeSignature));
    ABSL_ASSIGN_OR_RETURN(ModelSignatures decode_names,
                          GetModelSignaturesFromInputOutputNames(
                              decode_sig.InputNames(), decode_sig.OutputNames(),
                              /*strict=*/false));
    if (decode_names.input_per_layer_embeddings.has_value() &&
        host.per_layer_embedding_lookup != nullptr &&
        host.per_layer_embedding_lookup->GetTextEmbeddingLookup() != nullptr &&
        host.per_layer_embedding_lookup->GetTextEmbeddingLookup()
                ->GetTokenWindowSize() > 1) {
      replay_context->windowed_ple_input_name =
          decode_names.input_per_layer_embeddings;
    }
    if (host.make_verify_pass_runner != nullptr) {
      replay_context->inner_runner = host.make_verify_pass_runner();
    }
    ReplayContext* raw_replay = replay_context.get();
    LlmLiteRtVerifier::PassRunner replay_runner =
        [raw_replay](
            absl::string_view signature_key,
            absl::flat_hash_map<absl::string_view, TensorBuffer>& input_buffers,
            absl::flat_hash_map<absl::string_view, TensorBuffer>&
                output_buffers) -> absl::Status {
      if (raw_replay->windowed_ple_input_name.has_value()) {
        auto it = input_buffers.find(*raw_replay->windowed_ple_input_name);
        if (it == input_buffers.end()) {
          return absl::InternalError(
              absl::StrCat("Missing per-layer embedding input buffer: ",
                           *raw_replay->windowed_ple_input_name, "."));
        }
        ABSL_RETURN_IF_ERROR(
            raw_replay->per_layer_embedding_lookup->LookupPrefill(
                raw_replay->current_row, &it->second, /*token_offset=*/0,
                raw_replay->current_preceding_tokens));
      }
      if (raw_replay->inner_runner != nullptr) {
        return raw_replay->inner_runner(signature_key, input_buffers,
                                        output_buffers);
      }
      bool async = true;
      LITERT_RETURN_IF_ERROR(raw_replay->base_model.RunAsync(
          signature_key, input_buffers, output_buffers, async));
      return absl::OkStatus();
    };
    ABSL_ASSIGN_OR_RETURN(
        replay_context->replayer,
        LlmLiteRtVerifier::Create(
            host.env, host.base_model, kDecodeSignature, host.executor_settings,
            host.embedding_lookup, host.per_layer_embedding_lookup,
            host.executor_metadata, std::move(replay_runner)));
  }

  // Checkpoint and replay restores and replays the position rings too, so it
  // needs no micro-block guard.
  return absl::WrapUnique(new RollingStateVerifier(
      host.base_model, *host.copier, options.enable_ring_guard && !replay,
      timing_stats, prepare, summary, std::move(ring_sizes),
      std::move(pass_context), std::move(replay_context),
      static_cast<int>(checkpoint_states.size()), std::move(verifier)));
}

int RollingStateVerifier::max_draft_tokens(int position) const {
  if (position < 0) return 0;
  int max_rows = width();
  if (enable_ring_guard_) {
    for (int ring_size : ring_sizes_) {
      const int slot = position % ring_size;
      const int allowed = (slot == ring_size - 1)
                              ? std::min(width(), ring_size)
                              : std::min(width(), ring_size - 1 - slot);
      max_rows = std::min(max_rows, allowed);
    }
  }
  return std::max(0, max_rows - 1);
}

absl::Status RollingStateVerifier::UpdateSamplerConfig(
    const proto::SamplerParameters& params) {
  return verifier_->UpdateSamplerConfig(params);
}

absl::StatusOr<RollingStateVerifier::Result> RollingStateVerifier::Verify(
    int position, int pending_token, absl::Span<const int> drafts,
    StateInterface& state,
    DraftConstraintStates* absl_nullable constraint_states,
    RandomState* absl_nullable random_state, float lenience,
    absl::Span<const int> preceding_tokens) {
  // What `Prepare()` prepared is for this call, or for none.
  std::unique_ptr<PreparedPass> prepared = std::move(prepared_);
  const bool timed = timing_.has_value();
  const absl::Time verify_start = timed ? absl::Now() : absl::UnixEpoch();
  if (position < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Verify position must be >= 0, got ", position, "."));
  }
  const int allowed_drafts = max_draft_tokens(position);
  if (static_cast<int>(drafts.size()) > allowed_drafts) {
    return absl::InvalidArgumentError(absl::StrCat(
        "RollingStateVerifier (", signature_key(), ") allows at most ",
        allowed_drafts, " drafts at position ", position, ", got ",
        drafts.size(), "."));
  }
  if (std::isnan(lenience) || lenience < 0.0f || lenience > 1.0f) {
    return absl::InvalidArgumentError(
        absl::StrCat("Lenience must be in [0, 1], got ", lenience, "."));
  }
  std::optional<LlmLiteRtVerifier::Lenience> verifier_lenience;
  if (lenience > 0.0f) {
    if (random_state == nullptr) {
      return absl::FailedPreconditionError(
          "Lenient verification requires the session's random state.");
    }
    verifier_lenience.emplace(
        LlmLiteRtVerifier::Lenience{lenience, random_state->drafter_lenience});
  }
  if (random_state == nullptr &&
      SamplingDrawsUniforms(verifier_->sampler_params())) {
    return absl::FailedPreconditionError(
        "Non-greedy verification requires the session's random state.");
  }

  auto* litert_state = dynamic_cast<LitertState*>(&state);
  if (litert_state == nullptr) {
    return absl::InvalidArgumentError(
        "RollingStateVerifier requires a LitertState.");
  }

  ABSL_ASSIGN_OR_RETURN(
      LitertState::StateBuffers raw_state_buffers,
      litert_state->GetStateBuffers(base_model_, signature_key()));
  // `LlmLiteRtVerifier` caches `string_view` keys across passes; intern them in
  // `owned_state_keys_` so destroying/swapping a host-memory `LitertState`
  // never leaves dangling keys inside `verifier_`.
  LitertState::StateBuffers state_buffers =
      RekeyStateBuffers(owned_state_keys_, std::move(raw_state_buffers));

  if (prepared != nullptr &&
      !(constraint_states == nullptr && lenience == 0.0f &&
        prepared->position == position &&
        prepared->pending_token == pending_token && prepared->state == &state &&
        static_cast<int>(drafts.size()) == prepared->num_drafts &&
        std::equal(prepared->known_drafts.begin(), prepared->known_drafts.end(),
                   drafts.begin()) &&
        absl::c_equal(prepared->preceding_tokens, preceding_tokens) &&
        SameStateBuffers(state_buffers, prepared->state_buffers))) {
    // Not the call that the pass was prepared for: the pass starts over.
    prepared.reset();
  }

  std::vector<int> pass_ids;
  pass_ids.reserve(1 + drafts.size());
  pass_ids.push_back(pending_token);
  pass_ids.insert(pass_ids.end(), drafts.begin(), drafts.end());

  if (replay_ != nullptr) {
    // Checkpoint: the states that the pass may leave rows of rejected drafts
    // in, as they are before it.
    std::vector<TensorBufferRegionCopy> checkpoint_copies;
    checkpoint_copies.reserve(replay_->saved_states.size());
    for (ReplayContext::SavedState& saved : replay_->saved_states) {
      TensorBuffer* held = FindStateBuffer(state_buffers, saved.state_name);
      if (held == nullptr) {
        return absl::FailedPreconditionError(absl::StrCat(
            "Missing state buffer to checkpoint: ", saved.state_name, "."));
      }
      checkpoint_copies.push_back(TensorBufferRegionCopy{
          .src = held,
          .src_offset = 0,
          .dst = &saved.scratch,
          .dst_offset = 0,
          .size = saved.byte_size,
      });
    }
    ABSL_RETURN_IF_ERROR(copier_.Copy(checkpoint_copies));
  }

  pass_context_->current_pass_ids = pass_ids;
  pass_context_->current_preceding_tokens = preceding_tokens;
  absl::Cleanup clear_pass_context([this]() {
    pass_context_->current_pass_ids = {};
    pass_context_->current_preceding_tokens = {};
  });

  const absl::Time pass_start = timed ? absl::Now() : absl::UnixEpoch();
  ABSL_ASSIGN_OR_RETURN(
      VerifyPassResult pass,
      prepared != nullptr
          ? CompletePreparedPass(
                *prepared, drafts,
                random_state != nullptr ? &random_state->sampling : nullptr)
          : verifier_->Verify(
                position, pending_token, drafts, state_buffers,
                constraint_states,
                random_state != nullptr ? &random_state->sampling : nullptr,
                verifier_lenience));
  const absl::Time pass_end = timed ? absl::Now() : absl::UnixEpoch();
  RET_CHECK(pass.outcome.next_token.has_value());

  const int kept = 1 + pass.outcome.num_accepted;
  int64_t rollback_bytes = 0;
  bool replayed = false;
  if (kept < width() && replay_ != nullptr) {
    std::vector<TensorBufferRegionCopy> restore_copies;
    restore_copies.reserve(replay_->saved_states.size());
    for (ReplayContext::SavedState& saved : replay_->saved_states) {
      TensorBuffer* held = FindStateBuffer(state_buffers, saved.state_name);
      RET_CHECK(held != nullptr);
      restore_copies.push_back(TensorBufferRegionCopy{
          .src = &saved.scratch,
          .src_offset = 0,
          .dst = held,
          .dst_offset = 0,
          .size = saved.byte_size,
      });
      rollback_bytes += static_cast<int64_t>(saved.byte_size);
    }
    const absl::Time rollback_start = absl::Now();
    ABSL_RETURN_IF_ERROR(copier_.Copy(restore_copies));
    const absl::Time replay_start = absl::Now();
    rollback_time_ += replay_start - rollback_start;
    ++rollbacks_;
    // The pass is not committed: the buffers that it read stay the state,
    // with the contents that they had before it, and the kept rows run again.
    // The entries that the pass wrote to the caches that are indexed by
    // position are written again or never read.
    ABSL_RETURN_IF_ERROR(ReplayRows(position,
                                    absl::MakeConstSpan(pass_ids).first(kept),
                                    *litert_state, preceding_tokens));
    replay_time_ += absl::Now() - replay_start;
    replayed = true;
  } else if (kept < width() && !pass_context_->rolling_states.empty()) {
    std::vector<TensorBufferRegionCopy> rollback_copies;
    rollback_copies.reserve(pass_context_->rolling_states.size());
    for (RollingStateEntry& entry : pass_context_->rolling_states) {
      auto dst_it = state_buffers.output_buffers.find(entry.state_name);
      if (dst_it == state_buffers.output_buffers.end()) {
        return absl::FailedPreconditionError(absl::StrCat(
            "Missing rolling state output buffer: ", entry.state_name, "."));
      }
      rollback_copies.push_back(TensorBufferRegionCopy{
          .src = &entry.vstep_buffers[kept - 1],
          .src_offset = 0,
          .dst = &dst_it->second,
          .dst_offset = 0,
          .size = entry.byte_size,
      });
      rollback_bytes += static_cast<int64_t>(entry.byte_size);
    }
    const absl::Time rollback_start = absl::Now();
    ABSL_RETURN_IF_ERROR(copier_.Copy(rollback_copies));
    rollback_time_ += absl::Now() - rollback_start;
    ++rollbacks_;
  }

  // The rollback wrote into the buffers of the pass, so they become the state
  // only now. A replay committed its own runs.
  const absl::Time commit_start = timed ? absl::Now() : absl::UnixEpoch();
  if (!replayed) {
    litert_state->CommitRun();
  }
  if (timed) {
    ++timing_->passes;
    if (kept == width()) {
      ++timing_->full;
    }
    ++timing_->kept[static_cast<size_t>(kept - 1)];
    if (prepared != nullptr) {
      // The pass was split between `Prepare()` and this call, with other work
      // in between: its times are the sums of its steps.
      ++timing_->prepared;
      const absl::Duration bind_time = prepared->vstep_bind_time +
                                       prepared->input_copy_time +
                                       prepared->ple_refill_time;
      const absl::Duration sample_time =
          prepared->tail_time + prepared->sample_time;
      timing_->prep_time += prepared->prep_time + (pass_start - verify_start);
      timing_->pass_time +=
          prepared->fill_time + bind_time + prepared->run_time + sample_time;
      timing_->fill_time += prepared->fill_time;
      timing_->vstep_bind_time += prepared->vstep_bind_time;
      timing_->input_copy_time += prepared->input_copy_time;
      timing_->ple_refill_time += prepared->ple_refill_time;
      timing_->bind_time += bind_time;
      timing_->run_time += prepared->run_time;
      timing_->sample_time += sample_time;
      timing_->late_time += prepared->late_time;
    } else {
      timing_->prep_time += pass_start - verify_start;
      timing_->pass_time += pass_end - pass_start;
      // The pass ran the runner, so its times are those of this pass. They
      // split the pass without a gap: fill, bind (in three steps), run,
      // sample.
      const PassContext::RunnerTimes& times = pass_context_->times;
      timing_->fill_time += times.entry - pass_start;
      timing_->vstep_bind_time += times.step_outputs_bound - times.entry;
      timing_->input_copy_time +=
          times.inputs_copied - times.step_outputs_bound;
      timing_->ple_refill_time += times.run_start - times.inputs_copied;
      timing_->bind_time += times.run_start - times.entry;
      timing_->run_time += times.run_end - times.run_start;
      timing_->sample_time += pass_end - times.run_end;
    }
    timing_->commit_time += absl::Now() - commit_start;
    timing_->rollback_bytes += rollback_bytes;
  }
  return Result{
      .num_accepted = pass.outcome.num_accepted,
      .next_token = *pass.outcome.next_token,
      .num_lenient_accepted = pass.outcome.num_lenient_accepted,
      .constraint_state = std::move(pass.constraint_state),
  };
}

absl::Status RollingStateVerifier::ReplayRows(
    int position, absl::Span<const int> rows, LitertState& state,
    absl::Span<const int> preceding_tokens) {
  ReplayContext& replay = *replay_;
  // The tokens before each row, for windowed per-layer embeddings.
  std::vector<int> preceding;
  preceding.reserve(preceding_tokens.size() + rows.size());
  preceding.assign(preceding_tokens.begin(), preceding_tokens.end());
  const absl::Cleanup clear_replay = [&replay] {
    replay.current_row = {};
    replay.current_preceding_tokens = {};
  };
  for (size_t i = 0; i < rows.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(LitertState::StateBuffers raw_state_buffers,
                          state.GetStateBuffers(base_model_, kDecodeSignature));
    const LitertState::StateBuffers state_buffers =
        RekeyStateBuffers(owned_state_keys_, std::move(raw_state_buffers));
    replay.current_row = rows.subspan(i, 1);
    replay.current_preceding_tokens = preceding;
    ABSL_RETURN_IF_ERROR(replay.replayer->Run(
        position + static_cast<int>(i), rows.subspan(i, 1), state_buffers));
    state.CommitRun();
    ++replay_rows_;
    preceding.push_back(rows[i]);
  }
  // Waits for the last run, so that a replay that fails does so here.
  ABSL_ASSIGN_OR_RETURN(TensorBuffer * logits,
                        replay.replayer->GetOutputBuffer(kLogitsOutput));
  LITERT_ASSIGN_OR_RETURN(
      auto lock_and_address,
      TensorBufferScopedLock::Create(*logits, TensorBuffer::LockMode::kRead));
  (void)lock_and_address;
  return absl::OkStatus();
}

absl::StatusOr<TensorBuffer*> RollingStateVerifier::GetOutputBuffer(
    absl::string_view name) {
  return verifier_->GetOutputBuffer(name);
}

bool RollingStateVerifier::CanPrepare() const {
  const PassContext& context = *pass_context_;
  return prepare_ && replay_ == nullptr && !context.copy_rolling_inputs &&
         context.embeddings_input_name.has_value() &&
         context.embedding_lookup != nullptr &&
         (!context.ple_input_name.has_value() ||
          context.per_layer_embedding_lookup != nullptr);
}

absl::Status RollingStateVerifier::Prepare(
    int position, int pending_token, absl::Span<const int> known_drafts,
    int num_drafts, StateInterface& state,
    absl::Span<const int> preceding_tokens) {
  prepared_.reset();
  if (!CanPrepare()) {
    return absl::OkStatus();
  }
  const bool timed = timing_.has_value();
  const absl::Time prepare_start = timed ? absl::Now() : absl::UnixEpoch();
  if (position < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Verify position must be >= 0, got ", position, "."));
  }
  const int allowed_drafts = max_draft_tokens(position);
  if (num_drafts > allowed_drafts) {
    return absl::InvalidArgumentError(absl::StrCat(
        "RollingStateVerifier (", signature_key(), ") allows at most ",
        allowed_drafts, " drafts at position ", position, ", got ", num_drafts,
        "."));
  }
  if (static_cast<int>(known_drafts.size()) > num_drafts) {
    return absl::InvalidArgumentError(absl::StrCat("A pass of ", num_drafts,
                                                   " drafts cannot be prepared "
                                                   "with ",
                                                   known_drafts.size(),
                                                   " known drafts."));
  }
  auto* litert_state = dynamic_cast<LitertState*>(&state);
  if (litert_state == nullptr) {
    return absl::InvalidArgumentError(
        "RollingStateVerifier requires a LitertState.");
  }

  ABSL_ASSIGN_OR_RETURN(
      LitertState::StateBuffers raw_state_buffers,
      litert_state->GetStateBuffers(base_model_, signature_key()));
  auto prepared = std::make_unique<PreparedPass>();
  prepared->position = position;
  prepared->pending_token = pending_token;
  prepared->known_drafts.assign(known_drafts.begin(), known_drafts.end());
  prepared->num_drafts = num_drafts;
  prepared->state = &state;
  prepared->preceding_tokens.assign(preceding_tokens.begin(),
                                    preceding_tokens.end());
  prepared->state_buffers =
      RekeyStateBuffers(owned_state_keys_, std::move(raw_state_buffers));

  // The rows of the drafts that are not known yet take the pending token, a
  // token that has an embedding, until `Verify()` fills them in.
  std::vector<int> pass_ids;
  pass_ids.reserve(static_cast<size_t>(1 + num_drafts));
  pass_ids.push_back(pending_token);
  pass_ids.insert(pass_ids.end(), known_drafts.begin(), known_drafts.end());
  pass_ids.resize(static_cast<size_t>(1 + num_drafts), pending_token);

  PassContext& context = *pass_context_;
  context.current_pass_ids = pass_ids;
  context.current_preceding_tokens = prepared->preceding_tokens;
  context.postpone = true;
  const absl::Cleanup clear_pass_context = [&context] {
    context.current_pass_ids = {};
    context.current_preceding_tokens = {};
    context.postpone = false;
  };
  const absl::Time fill_start = timed ? absl::Now() : absl::UnixEpoch();
  ABSL_RETURN_IF_ERROR(
      verifier_->Run(position, pass_ids, prepared->state_buffers));
  if (timed) {
    const PassContext::RunnerTimes& times = context.times;
    prepared->prep_time = fill_start - prepare_start;
    prepared->fill_time = times.entry - fill_start;
    prepared->vstep_bind_time = times.step_outputs_bound - times.entry;
    prepared->input_copy_time = times.inputs_copied - times.step_outputs_bound;
    prepared->ple_refill_time = times.run_start - times.inputs_copied;
    prepared->tail_time = absl::Now() - times.run_start;
  }
  prepared_ = std::move(prepared);
  return absl::OkStatus();
}

absl::StatusOr<VerifyPassResult> RollingStateVerifier::CompletePreparedPass(
    PreparedPass& prepared, absl::Span<const int> drafts,
    std::default_random_engine* absl_nullable rng) {
  const bool timed = timing_.has_value();
  PassContext& context = *pass_context_;
  const absl::Time late_start = timed ? absl::Now() : absl::UnixEpoch();
  const size_t num_known = prepared.known_drafts.size();
  if (num_known < drafts.size()) {
    // The rows from `first_row` on take the drafts that `Prepare()` did not
    // know. A lookup of the whole pass has seen the tokens of the rows before
    // them when it gets there.
    const int first_row = 1 + static_cast<int>(num_known);
    const absl::Span<const int> late_tokens = drafts.subspan(num_known);
    std::vector<int> earlier_rows;
    earlier_rows.reserve(static_cast<size_t>(first_row));
    earlier_rows.push_back(prepared.pending_token);
    earlier_rows.insert(earlier_rows.end(), drafts.begin(),
                        drafts.begin() + num_known);

    const auto embeddings =
        context.postponed_inputs->find(*context.embeddings_input_name);
    RET_CHECK(embeddings != context.postponed_inputs->end());
    ABSL_RETURN_IF_ERROR(FillLateRows(*context.embedding_lookup,
                                      embeddings->second, late_tokens,
                                      first_row, earlier_rows, width(),
                                      /*zero_padding=*/true));
    if (context.ple_input_name.has_value()) {
      const auto per_layer =
          context.postponed_inputs->find(*context.ple_input_name);
      RET_CHECK(per_layer != context.postponed_inputs->end());
      if (context.ple_is_windowed) {
        // The runner refilled these embeddings with windows that reach back
        // beyond the pass, into the caller's preceding tokens, and zeroed
        // nothing.
        std::vector<int> preceding = prepared.preceding_tokens;
        preceding.insert(preceding.end(), earlier_rows.begin(),
                         earlier_rows.end());
        ABSL_RETURN_IF_ERROR(FillLateRows(*context.per_layer_embedding_lookup,
                                          per_layer->second, late_tokens,
                                          first_row, preceding, width(),
                                          /*zero_padding=*/false));
      } else {
        ABSL_RETURN_IF_ERROR(FillLateRows(*context.per_layer_embedding_lookup,
                                          per_layer->second, late_tokens,
                                          first_row, earlier_rows, width(),
                                          /*zero_padding=*/true));
      }
    }
  }

  const absl::Time run_start = timed ? absl::Now() : absl::UnixEpoch();
  ABSL_RETURN_IF_ERROR(context.StartPostponedRun());
  const absl::Time run_end = timed ? absl::Now() : absl::UnixEpoch();

  // As `LlmLiteRtVerifier::Verify()` samples and accepts for a pass without
  // constraint and lenience, in its order.
  ABSL_ASSIGN_OR_RETURN(std::vector<int> pass_tokens,
                        verifier_->MaskAndSample({}, rng));
  const int num_draft_inputs =
      std::min(width() - 1, static_cast<int>(drafts.size()));
  pass_tokens.resize(static_cast<size_t>(num_draft_inputs + 1));
  VerifyPassResult result;
  result.outcome = EvaluateVerifyPass(pass_tokens, drafts, num_draft_inputs);
  if (timed) {
    prepared.late_time = run_start - late_start;
    prepared.run_time = run_end - run_start;
    prepared.sample_time = absl::Now() - run_end;
  }
  return result;
}

}  // namespace litert::lm::nvidia
