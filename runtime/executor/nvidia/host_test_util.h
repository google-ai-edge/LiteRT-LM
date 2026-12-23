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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_HOST_TEST_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_HOST_TEST_UTIL_H_

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/log_entry.h"  // from @com_google_absl
#include "absl/log/log_sink.h"  // from @com_google_absl
#include "absl/log/log_sink_registry.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_macros.h"  // from @litert
#include "runtime/components/sampler_params_util.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/status_macros.h"

// For the tests of the prefill host: an executor on the CPU with the fake
// models of the stateful MTP drafter, the environment variables, and the
// lines that are logged.
namespace litert::lm::nvidia {

// Gives the environment variable `name` the value `value`, or none for
// nullptr, and takes it out of the environment at the end.
class ScopedEnvironmentVariable {
 public:
  ScopedEnvironmentVariable(const char* name, const char* value) : name_(name) {
    Set(value);
  }
  ~ScopedEnvironmentVariable() { Set(nullptr); }

  ScopedEnvironmentVariable(const ScopedEnvironmentVariable&) = delete;
  ScopedEnvironmentVariable& operator=(const ScopedEnvironmentVariable&) =
      delete;

 private:
  void Set(const char* value) {
#if defined(_WIN32)
    _putenv_s(name_.c_str(), value == nullptr ? "" : value);
#else
    if (value == nullptr) {
      unsetenv(name_.c_str());
    } else {
      setenv(name_.c_str(), value, /*overwrite=*/1);
    }
#endif
  }

  const std::string name_;
};

// The lines that start with `prefix` and are logged during its lifetime.
class LoggedLines : public absl::LogSink {
 public:
  explicit LoggedLines(absl::string_view prefix) : prefix_(prefix) {
    absl::AddLogSink(this);
  }
  ~LoggedLines() override { absl::RemoveLogSink(this); }

  void Send(const absl::LogEntry& entry) override {
    if (absl::StartsWith(entry.text_message(), prefix_)) {
      lines_.emplace_back(entry.text_message());
    }
  }

  const std::vector<std::string>& lines() const { return lines_; }

 private:
  const std::string prefix_;
  std::vector<std::string> lines_;
};

// The settings of an executor of `fake_base.tflite` on the CPU, with the
// whole context of the model.
inline LlmExecutorSettings FakeBaseSettings(
    SpeculativeDecodingMode mode = SpeculativeDecodingMode::kOff,
    std::vector<std::string> selected_signatures = {},
    absl::string_view base_model_file = "fake_base.tflite") {
  auto model_assets = ModelAssets::Create(FakeModelPath(base_model_file));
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

// A prompt of `num_tokens` tokens of the fake models' vocabulary, none of
// them 0.
inline std::vector<int> FakePrompt(int num_tokens) {
  std::vector<int> prompt;
  for (int i = 0; i < num_tokens; ++i) {
    prompt.push_back(1 + (3 + 7 * i) % (kFakeVocabSize - 1));
  }
  return prompt;
}

// The `num_tokens` tokens that `fake_base.tflite` decodes after `prompt`.
inline std::vector<int> FakeBaseTokensAfter(const std::vector<int>& prompt,
                                            int num_tokens) {
  const std::vector<int> continuation =
      FakeBaseContinuation(prompt, num_tokens);
  return std::vector<int>(continuation.begin() + prompt.size(),
                          continuation.end());
}

// Gives `executor` a new context that samples greedily.
inline absl::Status StartGreedyContext(LlmExecutor& executor) {
  RuntimeConfig runtime_config;
  runtime_config.sampler_params = GreedySamplerParams();
  auto context = executor.CreateNewContext(std::nullopt, runtime_config);
  if (!context.ok()) {
    return context.status();
  }
  return executor.RestoreContext(*std::move(context));
}

// One prefill turn of `executor` with `tokens`. With `wait_for_completion`
// the stock executor runs the last model call of the turn synchronously.
inline absl::Status PrefillTokens(LlmExecutor& executor,
                                  const std::vector<int>& tokens,
                                  bool wait_for_completion = true) {
  LITERT_ASSIGN_OR_RETURN(
      auto tokens_buffer,
      CopyToTensorBuffer<int>(tokens, {1, static_cast<int>(tokens.size())}));
  ExecutorInputs inputs;
  inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
  ExecutorPrefillParams params;
  params.SetWaitForCompletion(wait_for_completion);
  return executor.Prefill(inputs, params);
}

// The next `num_tokens` tokens that `executor` decodes.
inline absl::StatusOr<std::vector<int>> DecodeTokens(LlmExecutor& executor,
                                                     int num_tokens) {
  std::vector<int> tokens;
  while (static_cast<int>(tokens.size()) < num_tokens) {
    auto step_tokens = executor.Decode(ExecutorDecodeParams());
    if (!step_tokens.ok()) {
      return step_tokens.status();
    }
    if (step_tokens->size() != 1 || (*step_tokens)[0].empty()) {
      return absl::InternalError("Expected one candidate with tokens.");
    }
    tokens.insert(tokens.end(), (*step_tokens)[0].begin(),
                  (*step_tokens)[0].end());
  }
  tokens.resize(num_tokens);
  return tokens;
}

}  // namespace litert::lm::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_HOST_TEST_UTIL_H_
