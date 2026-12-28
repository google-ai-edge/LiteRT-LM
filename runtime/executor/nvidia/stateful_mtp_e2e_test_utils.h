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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_E2E_TEST_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_E2E_TEST_UTILS_H_

// What the end-to-end tests of the stateful MTP drafter share: an executor
// over the fake models of `stateful_mtp/testdata` with a drafter of given
// options, and the prompts that they run through it.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include "absl/base/log_severity.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/scoped_mock_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_macros.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_drafter.h"
#include "runtime/executor/nvidia/speculative_drafter_executor.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/nvidia/stateful_mtp/stateful_mtp_drafter.h"
#include "runtime/executor/nvidia/tensor_buffer_copier.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"

namespace litert::lm::nvidia {

inline constexpr char kEnvDraftTokens[] = "LITERT_NVIDIA_MTP_DRAFT_TOKENS";
inline constexpr char kEnvRingGuard[] = "LITERT_NVIDIA_MTP_RING_GUARD";
inline constexpr char kEnvPolicyStats[] = "LITERT_NVIDIA_MTP_POLICY_STATS";
inline constexpr char kEnvStateDigest[] = "LITERT_NVIDIA_MTP_STATE_DIGEST";
// Variables of the verifier and of the copier, which read them once per
// process.
inline constexpr char kEnvVerifyPrepare[] = "LITERT_NVIDIA_MTP_VERIFY_PREPARE";
inline constexpr char kEnvMtpStats[] = "LITERT_NVIDIA_MTP_STATS";

// The verify signatures of the fake base model with the others that an
// executor needs, for a drafter of any number of drafts.
inline std::vector<std::string> AllFakeSignatures() {
  return {"prefill_8", "decode", "verify_2", "verify_3", "verify"};
}

// Sets an environment variable, or unsets it for a null value, and puts back
// what it was.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* old_value = std::getenv(name); old_value != nullptr) {
      old_value_ = old_value;
    }
    Set(value);
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;
  ~ScopedEnv() { Set(old_value_.has_value() ? old_value_->c_str() : nullptr); }

 private:
  void Set(const char* value) {
#if defined(_WIN32)
    ABSL_CHECK_EQ(_putenv_s(name_, value == nullptr ? "" : value), 0);
#else
    if (value == nullptr) {
      ABSL_CHECK_EQ(unsetenv(name_), 0);
    } else {
      ABSL_CHECK_EQ(setenv(name_, value, /*overwrite=*/1), 0);
    }
#endif
  }

  const char* name_;
  std::optional<std::string> old_value_;
};

// Settings of an executor over the fake base model on the CPU.
inline LlmExecutorSettings FakeExecutorSettings(
    SpeculativeDecodingMode mode = SpeculativeDecodingMode::kOn,
    std::vector<std::string> selected_signatures = {}) {
  auto model_assets = ModelAssets::Create(FakeModelPath("fake_base.tflite"));
  ABSL_CHECK_OK(model_assets);
  auto settings =
      LlmExecutorSettings::CreateDefault(*model_assets, Backend::CPU);
  ABSL_CHECK_OK(settings);
  settings->SetCacheDir(":nocache");
  settings->SetMaxNumTokens(kFakeContextSize);
  CpuConfig cpu_config;
  cpu_config.number_of_threads = 1;
  settings->SetBackendConfig(cpu_config);
  settings->SetSpeculativeDecodingConfig(
      SpeculativeDecodingConfig{.mode = mode});
  if (!selected_signatures.empty()) {
    settings->SetSelectedSignatures(std::move(selected_signatures));
  }
  return *settings;
}

// A copier that says that it defers runs, over another copier: it records
// the scopes, and defers nothing. A drafter that is given it takes the
// deferred-run interface of its copier as it does on a device, with every run
// finished when the call that started it returns.
class ScopeRecordingCopier : public TensorBufferCopier {
 public:
  explicit ScopeRecordingCopier(TensorBufferCopier& inner) : inner_(inner) {}

  absl::Status Copy(absl::Span<const TensorBufferRegionCopy> copies) override {
    if (open_) ++copies_in_scope_;
    return inner_.Copy(copies);
  }
  bool stays_on_device() const override { return inner_.stays_on_device(); }
  bool SupportsDeferredRuns() const override { return true; }
  absl::Status BeginDeferred() override {
    ++begin_calls_;
    if (open_) ++nested_scopes_;
    open_ = true;
    return absl::OkStatus();
  }
  absl::Status EndDeferred() override {
    ++end_calls_;
    if (!open_) ++unmatched_ends_;
    open_ = false;
    return absl::OkStatus();
  }

  int64_t begin_calls() const { return begin_calls_; }
  int64_t end_calls() const { return end_calls_; }
  int64_t nested_scopes() const { return nested_scopes_; }
  int64_t unmatched_ends() const { return unmatched_ends_; }
  int64_t copies_in_scope() const { return copies_in_scope_; }

 private:
  TensorBufferCopier& inner_;
  bool open_ = false;
  // What the copier saw.
  int64_t begin_calls_ = 0;
  int64_t end_calls_ = 0;
  int64_t nested_scopes_ = 0;
  int64_t unmatched_ends_ = 0;
  int64_t copies_in_scope_ = 0;
};

// The stateful MTP drafter kind, with `options` in place of the environment.
// `*drafter` is the drafter that it creates, which the executor owns. With
// `scope_copier`, the drafter and its verifier get a `ScopeRecordingCopier`
// over the executor's copier, which is put into `*scope_copier` and must
// outlive the executor.
inline SpeculativeDrafterKind KindWithOptions(
    const StatefulMtpDrafterOptions& options,
    StatefulMtpDrafter** drafter = nullptr,
    std::unique_ptr<ScopeRecordingCopier>* scope_copier = nullptr) {
  SpeculativeDrafterKind kind = StatefulMtpDrafterKind();
  kind.prepare_base_settings = [options](ModelResources& resources,
                                         LlmExecutorSettings& base_settings) {
    return PrepareStatefulMtpBaseSettings(resources, base_settings,
                                          options.requested_draft_tokens);
  };
  kind.create = [options, drafter,
                 scope_copier](const SpeculativeDrafterHost& host)
      -> absl::StatusOr<std::unique_ptr<SpeculativeDrafter>> {
    SpeculativeDrafterHost drafter_host = host;
    if (scope_copier != nullptr) {
      if (host.copier == nullptr) {
        return absl::InternalError("Expected a copier.");
      }
      *scope_copier = std::make_unique<ScopeRecordingCopier>(*host.copier);
      drafter_host.copier = scope_copier->get();
    }
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<StatefulMtpDrafter> created,
                          StatefulMtpDrafter::Create(drafter_host, options));
    if (drafter != nullptr) *drafter = created.get();
    return created;
  };
  return kind;
}

inline absl::Status PrefillTokens(LlmExecutor& executor,
                                  absl::Span<const int> tokens) {
  std::vector<int> vec(tokens.begin(), tokens.end());
  LITERT_ASSIGN_OR_RETURN(
      auto tokens_buffer,
      CopyToTensorBuffer<int>(vec, {1, static_cast<int>(vec.size())}));
  ExecutorInputs inputs;
  inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
  return executor.Prefill(inputs);
}

// Starts a new context with `prompt`.
inline absl::Status StartContext(
    LlmExecutor& executor, absl::Span<const int> prompt,
    const proto::SamplerParameters& sampler_params = GreedySamplerParams()) {
  RuntimeConfig runtime_config;
  runtime_config.sampler_params = sampler_params;
  ABSL_ASSIGN_OR_RETURN(
      auto context, executor.CreateNewContext(std::nullopt, runtime_config));
  ABSL_RETURN_IF_ERROR(executor.RestoreContext(std::move(context)));
  return PrefillTokens(executor, prompt);
}

// The first `num_tokens` tokens that `executor` generates after `prompt` in a
// new context.
inline absl::StatusOr<std::vector<int>> GenerateTokens(
    LlmExecutor& executor, absl::Span<const int> prompt, int num_tokens,
    const proto::SamplerParameters& sampler_params = GreedySamplerParams(),
    RandomState* random_state = nullptr,
    ConstrainedDecoder* constrained_decoder = nullptr,
    std::optional<float> lenience = std::nullopt) {
  ABSL_RETURN_IF_ERROR(StartContext(executor, prompt, sampler_params));
  ExecutorDecodeParams params;
  if (random_state != nullptr) params.SetRandomState(random_state);
  if (constrained_decoder != nullptr) {
    params.SetConstrainedDecoder(constrained_decoder);
  }
  if (lenience.has_value()) {
    params.SetSpeculativeDecodingConfig(SpeculativeDecodingConfig{
        .mode = SpeculativeDecodingMode::kOn, .lenience = *lenience});
  }
  std::vector<int> generated;
  generated.reserve(static_cast<size_t>(num_tokens));
  while (static_cast<int>(generated.size()) < num_tokens) {
    ABSL_ASSIGN_OR_RETURN(auto step_tokens, executor.Decode(params));
    if (step_tokens.size() != 1 || step_tokens[0].empty()) {
      return absl::InternalError("Expected one non-empty candidate.");
    }
    generated.insert(generated.end(), step_tokens[0].begin(),
                     step_tokens[0].end());
  }
  generated.resize(static_cast<size_t>(num_tokens));
  return generated;
}

// Deterministic prompt of length `len` with tokens in [1, kFakeVocabSize - 1].
inline std::vector<int> PromptOfLength(int len) {
  std::vector<int> prompt;
  prompt.reserve(static_cast<size_t>(len));
  for (int i = 0; i < len; ++i) {
    prompt.push_back(1 + ((3 * i + 2) % (kFakeVocabSize - 1)));
  }
  return prompt;
}

// The tokens that plain decoding generates after `prompt`.
inline std::vector<int> ExpectedTokens(const std::vector<int>& prompt,
                                       int num_tokens) {
  const std::vector<int> full = FakeBaseContinuation(prompt, num_tokens);
  return std::vector<int>(full.begin() + prompt.size(), full.end());
}

// A run of the prompts of the exactness matrix through one executor: the
// tokens of every prompt, and the counters and digests at the end.
struct MatrixRun {
  std::vector<std::vector<int>> tokens;
  // Of the executor.
  int64_t rounds = 0;
  int64_t drafted = 0;
  int64_t accepted = 0;
  int64_t emitted = 0;
  int64_t guard_plain_steps = 0;
  SpeculativeDrafterExecutor::StepStats steps;
  uint64_t token_digest = 0;
  // Of the drafter.
  StatefulMtpDrafter::PolicyStats policy;
  uint64_t hidden_digest = 0;
  int64_t digest_rows = 0;
  bool verify_prepare_requested = false;
  bool verify_prepare_available = false;
  int64_t prepared_rounds = 0;
  int64_t prepared_passes = 0;
  // Of the `ScopeRecordingCopier`, if the run had one.
  int64_t copier_begin_calls = 0;
  int64_t copier_end_calls = 0;
  int64_t copier_nested_scopes = 0;
  int64_t copier_unmatched_ends = 0;
  // The lines that were logged with the run, by their beginning: the timing
  // lines of the verifier (with `RollingStateVerifier::Options::timing_stats`
  // or `LITERT_NVIDIA_MTP_STATS=1`) as the executor went, and the line of the
  // prepared verify pass as the drafter was created.
  std::vector<std::string> verifier_timing_lines;
  std::vector<std::string> verify_prepare_lines;
};

// A number as `absl::StrCat` writes a count or a time in milliseconds.
inline constexpr char kNumberRegex[] = "[0-9.e+-]+";

// The fields of the prepared verify pass in the statistics line of the
// drafter: any or none, none, or those of a pass that is taken (`on`) or only
// asked for (`off`).
enum class VerifyPrepareFields { kAnyOrNone, kNone, kOn, kOff };

// The statistics line of the drafter, with the digest of the hidden rows or
// without. The fields of the prepared verify pass are there where the
// verifier can prepare a pass, which a variable that it reads once per process
// decides, unless the options of the verifier say so.
inline std::string DrafterLineRegex(
    bool with_digest,
    VerifyPrepareFields verify_prepare = VerifyPrepareFields::kAnyOrNone) {
  std::string regex = absl::StrCat(
      "StatefulMtpDrafter policy: rounds=", kNumberRegex,
      " rounds_by_drafts=[0-9/]+ verify=[a-z_0-9]+:", kNumberRegex, ":",
      kNumberRegex, " drafter_runs=", kNumberRegex,
      " drafter_ms=", kNumberRegex, " round_ms=", kNumberRegex,
      " emitted=", kNumberRegex,
      with_digest ? " hidden_digest=[0-9a-f]{16} digest_rows=[0-9]+" : "");
  const auto fields = [](const char* state) {
    return absl::StrCat(" verify_prepare=", state,
                        " prepared_rounds=[0-9]+ prepared_passes=[0-9]+"
                        " prepare_ms=",
                        kNumberRegex);
  };
  switch (verify_prepare) {
    case VerifyPrepareFields::kAnyOrNone:
      absl::StrAppend(&regex, "(", fields("(on|off)"), ")?");
      break;
    case VerifyPrepareFields::kNone:
      break;
    case VerifyPrepareFields::kOn:
      absl::StrAppend(&regex, fields("on"));
      break;
    case VerifyPrepareFields::kOff:
      absl::StrAppend(&regex, fields("off"));
      break;
  }
  return regex;
}

// The value of the counter `name` (with its `=`) in each of the lines, added
// up. -1 if a line lacks it.
inline int64_t SumOfCounter(const std::vector<std::string>& lines,
                            const std::string& name) {
  int64_t sum = 0;
  for (const std::string& line : lines) {
    const size_t at = line.find(name);
    if (at == std::string::npos) {
      return -1;
    }
    sum += std::strtoll(line.c_str() + at + name.size(), nullptr, 10);
  }
  return sum;
}

// The tokens that plain decoding generates for the prompts of
// `RunPromptMatrix()`.
inline std::vector<std::vector<int>> ExpectedMatrixTokens() {
  std::vector<std::vector<int>> tokens;
  for (int len = 1; len <= 9; ++len) {
    tokens.push_back(ExpectedTokens(PromptOfLength(len), 40));
  }
  const std::vector<int> eoc_prompt = PromptOfLength(5);
  tokens.push_back(ExpectedTokens(
      eoc_prompt, kFakeContextSize - static_cast<int>(eoc_prompt.size())));
  return tokens;
}

// The body of `RunPromptMatrix()`, which captures the log around it.
inline absl::Status RunPromptMatrixInto(ModelResources& resources,
                                        StatefulMtpDrafterOptions options,
                                        bool with_scope_copier,
                                        MatrixRun& run) {
  options.policy_options.state_digest = true;
  StatefulMtpDrafter* drafter = nullptr;
  // Declared ahead of the executor: outlives it.
  std::unique_ptr<ScopeRecordingCopier> scope_copier;
  const std::vector<SpeculativeDrafterKind> kinds = {KindWithOptions(
      options, &drafter, with_scope_copier ? &scope_copier : nullptr)};
  std::unique_ptr<LlmExecutor> executor;
  {
    const ScopedEnv e_digest(kEnvStateDigest, "1");
    ABSL_ASSIGN_OR_RETURN(executor,
                          CreateSpeculativeDrafterExecutor(
                              FakeExecutorSettings(SpeculativeDecodingMode::kOn,
                                                   AllFakeSignatures()),
                              resources, kinds));
  }
  auto* spec = dynamic_cast<SpeculativeDrafterExecutor*>(executor.get());
  if (spec == nullptr || drafter == nullptr) {
    return absl::InternalError("Expected executor and drafter.");
  }

  for (int len = 1; len <= 9; ++len) {
    ABSL_ASSIGN_OR_RETURN(std::vector<int> tokens,
                          GenerateTokens(*executor, PromptOfLength(len), 40));
    run.tokens.push_back(std::move(tokens));
  }
  // To the end of the context, where the last steps are plain.
  const std::vector<int> eoc_prompt = PromptOfLength(5);
  ABSL_RETURN_IF_ERROR(StartContext(*executor, eoc_prompt));
  std::vector<int> eoc_tokens;
  while (static_cast<int>(eoc_prompt.size() + eoc_tokens.size()) <
         kFakeContextSize) {
    ABSL_ASSIGN_OR_RETURN(auto step_tokens, executor->Decode());
    if (step_tokens.size() != 1 || step_tokens[0].empty()) {
      return absl::InternalError("Expected one non-empty candidate.");
    }
    eoc_tokens.insert(eoc_tokens.end(), step_tokens[0].begin(),
                      step_tokens[0].end());
  }
  run.tokens.push_back(std::move(eoc_tokens));

  const std::optional<ExecutorStats> stats = executor->GetExecutorStats();
  if (!stats.has_value()) {
    return absl::InternalError("Expected executor statistics.");
  }
  run.rounds = stats->mtp_rounds();
  run.drafted = stats->mtp_num_draft_tokens();
  run.accepted = stats->mtp_num_accepted_tokens();
  run.emitted = stats->mtp_emitted_tokens();
  run.guard_plain_steps = spec->guard_plain_steps_for_testing();
  run.steps = spec->step_stats();
  run.token_digest = spec->token_digest();
  run.policy = drafter->policy_stats();
  run.hidden_digest = drafter->hidden_digest();
  run.digest_rows = drafter->digest_rows();
  run.verify_prepare_requested = drafter->verify_prepare_requested();
  run.verify_prepare_available = drafter->verify_prepare_available();
  run.prepared_rounds = drafter->prepared_rounds();
  run.prepared_passes = drafter->prepared_passes();
  // The executor goes, and with it the drafter and its verifier, ahead of the
  // copier that they were given.
  executor.reset();
  if (scope_copier != nullptr) {
    run.copier_begin_calls = scope_copier->begin_calls();
    run.copier_end_calls = scope_copier->end_calls();
    run.copier_nested_scopes = scope_copier->nested_scopes();
    run.copier_unmatched_ends = scope_copier->unmatched_ends();
  }
  return absl::OkStatus();
}

// Runs prompts of 1 to 9 tokens, 40 tokens each, and one prompt to the end of
// the context, with a drafter of `options` and the state digests; with
// `with_scope_copier`, the drafter has a `ScopeRecordingCopier`. The executor
// is gone when this returns.
inline absl::StatusOr<MatrixRun> RunPromptMatrix(
    ModelResources& resources, const StatefulMtpDrafterOptions& options,
    bool with_scope_copier = false) {
  MatrixRun run;
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kInfo, ::testing::_,
               ::testing::StartsWith("RollingStateVerifier timing: passes=")))
      .WillRepeatedly([&run](absl::LogSeverity, const std::string&,
                             const std::string& message) {
        run.verifier_timing_lines.push_back(message);
      });
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kInfo, ::testing::_,
                  ::testing::StartsWith("StatefulMtpDrafter: verify prepare:")))
      .WillRepeatedly([&run](absl::LogSeverity, const std::string&,
                             const std::string& message) {
        run.verify_prepare_lines.push_back(message);
      });
  log.StartCapturingLogs();
  const absl::Status status =
      RunPromptMatrixInto(resources, options, with_scope_copier, run);
  log.StopCapturingLogs();
  ABSL_RETURN_IF_ERROR(status);
  return run;
}

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_STATEFUL_MTP_E2E_TEST_UTILS_H_
