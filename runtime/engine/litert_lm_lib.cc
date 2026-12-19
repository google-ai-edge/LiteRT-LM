// Copyright 2025 The ODML Authors.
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

// ODML pipeline to execute or benchmark LLM graph on device.
//
// The pipeline does the following
// 1) Read the corresponding parameters, weight and model file paths.
// 2) Construct a graph model with the setting.
// 3) Execute model inference and generate the output.
//
// Consider run_llm_inference_engine.sh as an example to run on android device.

#include "runtime/engine/litert_lm_lib.h"

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/btree_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/log/log_sink_registry.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/escaping.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "litert/cc/internal/scoped_file.h"  // from @litert
#include "litert/core/util/memory_profiling/accelerator_memory_monitor.h"  // from @litert
#include "litert/core/util/memory_profiling/memory_monitor.h"  // from @litert
#include "litert/core/util/memory_profiling/memory_snapshot.h"  // from @litert
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/constraint_provider_factory.h"
#include "runtime/components/constrained_decoding/llg_constraint_config.h"
#include "runtime/conversation/conversation.h"
#include "runtime/conversation/end_of_turn.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/gemma4_data_processor_config.h"
#include "runtime/conversation/model_data_processor/qwen4_data_processor_config.h"
#include "runtime/conversation/thinking_config.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_factory.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/engine/memory_usage_formatter.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/mtp_gating_policy.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/executor/ynnpack_mode.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/status_macros.h"  // NOLINT
#include "re2/re2.h"  // from @com_googlesource_code_re2

namespace litert {
namespace lm {

using ::litert::ScopedFile;
using ::litert::lm::Backend;
using ::litert::lm::Engine;
using ::litert::lm::EngineSettings;
using ::litert::lm::InputData;
using ::litert::lm::InputText;

using ::litert::lm::LlmExecutorSettings;
using ::litert::lm::Message;
using ::litert::lm::ModelAssets;
using ::litert::profiling::AcceleratorMemoryBytesToMb;
using ::litert::profiling::MemoryMonitor;
using ::litert::profiling::MemoryPeaks;
using ::litert::profiling::MemorySplit;
using ::nlohmann::json;

// Memory check interval.
constexpr absl::Duration kMemoryCheckInterval = absl::Milliseconds(50);

namespace {

std::string ColorBlue(const std::string& s) {
  if (UseColor()) {
    return std::string("\033[34m") + s + "\033[0m";
  }
  return s;
}

std::string ColorYellow(const std::string& s) {
  if (UseColor()) {
    return std::string("\033[33m") + s + "\033[0m";
  }
  return s;
}

// Creates the ModelAssets from the LiteRtLmSettings.
absl::StatusOr<ModelAssets> CreateModelAssets(
    const LiteRtLmSettings& settings) {
  if (settings.model_path.empty()) {
    return absl::InvalidArgumentError("Model path is empty.");
  }
  ABSL_VLOG(1) << "Model path: " << settings.model_path;
  if (!settings.load_model_from_descriptor) {
    return ModelAssets::Create(settings.model_path);
  }
  ABSL_ASSIGN_OR_RETURN(auto scoped_file,
                        ScopedFile::Open(settings.model_path));
  return ModelAssets::Create(
      std::make_shared<ScopedFile>(std::move(scoped_file)));
}

// Helper to process the sampler backend string and return a sampler backend
// if possible. Otherwise, return std::nullopt.
std::optional<Backend> GetSamplerBackend(const LiteRtLmSettings& settings) {
  const std::string& sampler_backend_str = settings.sampler_backend;
  if (sampler_backend_str.empty()) {
    return std::nullopt;
  }
  const absl::StatusOr<Backend> sampler_backend =
      GetBackendFromString(sampler_backend_str);
  if (!sampler_backend.ok()) {
    ABSL_LOG(WARNING) << "Ignore invalid sampler backend string: "
                      << sampler_backend.status();
    return std::nullopt;
  }
  return *sampler_backend;
}

// Returns the adaptive speculative decoding policy configuration with the
// `mtp_gating_*` overrides of `settings` applied to the defaults, or
// std::nullopt if no override is set.
std::optional<MtpGatingConfig> GetMtpGatingConfig(
    const LiteRtLmSettings& settings) {
  MtpGatingConfig config;
  bool overridden = false;
  auto apply = [&overridden](const auto& flag, auto& field) {
    if (flag.has_value()) {
      field = *flag;
      overridden = true;
    }
  };
  apply(settings.mtp_gating_half_life, config.ema_half_life_steps);
  apply(settings.mtp_gating_deadband, config.deadband);
  apply(settings.mtp_gating_margin, config.profit_margin);
  apply(settings.mtp_gating_probe_interval, config.probe_interval);
  apply(settings.mtp_gating_probe_length, config.probe_length);
  apply(settings.mtp_gating_forced_switch_period, config.forced_switch_period);
  if (!overridden) {
    return std::nullopt;
  }
  return config;
}

// Registers a FileLogSink with Abseil's global log sink registry for the
// lifetime of the scope.
class ScopedFileLogSink {
 public:
  explicit ScopedFileLogSink(const std::string& filename) : sink_(filename) {
    absl::AddLogSink(&sink_);
  }
  ~ScopedFileLogSink() { absl::RemoveLogSink(&sink_); }

  ScopedFileLogSink(const ScopedFileLogSink&) = delete;
  ScopedFileLogSink& operator=(const ScopedFileLogSink&) = delete;

 private:
  FileLogSink sink_;
};

// Shared state for asynchronous Conversation::SendMessageAsync callbacks.
// Heap-allocated via std::shared_ptr so callbacks remain memory-safe even if
// Engine::WaitUntilDone returns early on timeout while background tasks drain.
struct AsyncMessageCallbackState {
  absl::Mutex mu;
  absl::Status status ABSL_GUARDED_BY(mu);
  std::stringstream captured_output ABSL_GUARDED_BY(mu);
  std::string active_channel ABSL_GUARDED_BY(mu);

  void RecordError(const absl::Status& err) {
    absl::MutexLock lock(mu);
    if (status.ok()) {
      status = err;
    }
  }

  absl::Status GetStatus() {
    absl::MutexLock lock(mu);
    return status;
  }

  std::string GetCapturedOutput() {
    absl::MutexLock lock(mu);
    return captured_output.str();
  }
};

absl::AnyInvocable<void(absl::StatusOr<Message>)> CreatePrintMessageCallback(
    std::shared_ptr<AsyncMessageCallbackState> state) {
  return [state = std::move(state)](absl::StatusOr<Message> message) {
    if (!message.ok()) {
      state->RecordError(message.status());
      std::cout << message.status().message() << std::endl;
      return;
    }
    absl::MutexLock lock(state->mu);
    if (::litert::lm::IsEndOfTurnMessage(*message)) {
      if (!state->active_channel.empty()) {
        std::cout << ColorBlue("[/" + state->active_channel + "]") << std::endl;
      } else {
        std::cout << std::endl << std::flush;
      }
      return;
    }
    auto status = PrintMessage(*message, state->captured_output,
                               &state->active_channel, /*streaming=*/true);
    if (!status.ok()) {
      ABSL_LOG(ERROR) << "Failed to print message: " << status;
    }
  };
}

absl::Status CheckExpectedOutput(const std::string& captured_output,
                                 const LiteRtLmSettings& settings) {
  // Skip printing the output when using fake prefill tokens.
  bool should_print_output = settings.benchmark_prefill_tokens == 0;
  if (should_print_output) {
    ABSL_LOG(INFO) << "Captured model output: " << captured_output;
  }
  if (settings.expected_output.has_value()) {
    if (!absl::StrContainsIgnoreCase(captured_output,
                                     *settings.expected_output)) {
      ABSL_LOG(ERROR) << "Expected output: " << *settings.expected_output
                      << " was not found in response: " << captured_output;
      return absl::InternalError("Expected output not found in response: " +
                                 captured_output);
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<Constraint>> CreateRegexConstraint(
    const Tokenizer& tokenizer,
    const std::vector<std::vector<int>>& stop_token_ids,
    std::string constraint_regex) {
  ABSL_ASSIGN_OR_RETURN(
      auto constraint_provider,
      CreateConstraintProvider(LlGuidanceConfig(), tokenizer, stop_token_ids));
  return constraint_provider->CreateConstraint(
      LlGuidanceConstraintArg{.constraint_type = LlgConstraintType::kRegex,
                              .constraint_string = constraint_regex});
}

}  // namespace

absl::StatusOr<Message> RunSingleTurnConversation(
    const json& content_list, const LiteRtLmSettings& settings,
    litert::lm::Engine* engine, Conversation* conversation) {
  std::stringstream captured_output;
  OptionalArgs optional_args;
  if (settings.repetition_penalty_config.enabled()) {
    optional_args.repetition_penalty_config =
        settings.repetition_penalty_config;
  }
  if (settings.no_repeat_ngram_config.enabled()) {
    optional_args.no_repeat_ngram_config = settings.no_repeat_ngram_config;
  }
  if (settings.suppress_tokens_config.enabled()) {
    optional_args.suppress_tokens_config = settings.suppress_tokens_config;
  }
  if (settings.max_output_tokens > 0) {
    optional_args.max_output_tokens = settings.max_output_tokens;
  }
  if (settings.visual_token_budget > 0) {
    const auto& llm_model_type =
        conversation->GetConfig().GetSessionConfig().GetLlmModelType();
    if (llm_model_type.has_gemma4()) {
      optional_args.args = Gemma4DataProcessorArguments{
          .visual_token_budget = settings.visual_token_budget};
    } else if (llm_model_type.has_qwen4()) {
      optional_args.args = Qwen4DataProcessorArguments{
          .visual_token_budget = settings.visual_token_budget};
    }
  }

  auto send_message = [&](const json& content, OptionalArgs args,
                          bool allow_printing) -> absl::StatusOr<Message> {
    const Message user_message =
        json::object({{"role", "user"}, {"content", content}});
    // Skip printing the output when using fake prefill tokens.
    const bool should_print_output =
        allow_printing && settings.benchmark_prefill_tokens == 0;
    if (settings.async) {
      auto callback_state = std::make_shared<AsyncMessageCallbackState>();
      absl::AnyInvocable<void(absl::StatusOr<Message>)> callback =
          should_print_output
              ? CreatePrintMessageCallback(callback_state)
              : absl::AnyInvocable<void(absl::StatusOr<Message>)>(
                    [callback_state](absl::StatusOr<Message> message) {
                      if (!message.ok()) {
                        callback_state->RecordError(message.status());
                      }
                    });
      ABSL_RETURN_IF_ERROR(conversation->SendMessageAsync(
          user_message, std::move(callback), std::move(args)));
      // Wait on the conversation's session, whose timeout is a stall timeout
      // that restarts on progress (e.g. each prefill chunk). The engine-wide
      // `Engine::WaitUntilDone(timeout)` is a total deadline, which fails a
      // single CPU prefill longer than the deadline (b/587577768).
      if (absl::Status wait_status = conversation->WaitUntilDone();
          !wait_status.ok()) {
        conversation->CancelProcess();
        return wait_status;
      }
      ABSL_RETURN_IF_ERROR(callback_state->GetStatus());
      if (!allow_printing) {
        return Message();
      }
      ABSL_RETURN_IF_ERROR(
          CheckExpectedOutput(callback_state->GetCapturedOutput(), settings));
      const auto history = conversation->GetHistory();
      if (history.empty()) {
        return absl::InternalError(
            "Conversation history is empty after SendMessageAsync.");
      }
      return history.back();
    }
    ABSL_ASSIGN_OR_RETURN(
        auto model_message,
        conversation->SendMessage(user_message, std::move(args)));
    if (!allow_printing) {
      return model_message;
    }
    if (should_print_output) {
      ABSL_RETURN_IF_ERROR(PrintMessage(model_message, captured_output, nullptr,
                                        /*streaming=*/false));
    }
    ABSL_RETURN_IF_ERROR(CheckExpectedOutput(captured_output.str(), settings));
    return model_message;
  };

  // Multi-prefill benchmark: append the prompt `benchmark_append_chunks` times
  // as pending parts of the user turn, which are only prefilled. The closing
  // message below is then empty and runs the closing prefill and the decode.
  for (int chunk = 0; chunk < settings.benchmark_append_chunks; ++chunk) {
    OptionalArgs append_args;
    append_args.has_pending_message = true;
    append_args.args = optional_args.args;
    ABSL_RETURN_IF_ERROR(
        send_message(content_list, std::move(append_args),
                     /*allow_printing=*/false)
            .status());
  }
  return send_message(
      settings.benchmark_append_chunks > 0 ? json("") : content_list,
      std::move(optional_args), /*allow_printing=*/true);
}

namespace {

absl::Status RunMultiTurnConversation(const LiteRtLmSettings& settings,
                                      litert::lm::Engine* engine,
                                      Conversation* conversation) {
  std::string input_prompt;
  std::stringstream captured_output;
  do {
    std::cout << "Please enter the prompt (or press Enter to end): ";
    std::getline(std::cin, input_prompt);
    if (input_prompt.empty()) {
      break;
    }
    // If there is an error building the content list, skip the prompt and
    // continue.
    std::vector<InputData> input_data;
    input_data.push_back(InputText(input_prompt));
    auto content_list_or = BuildContentList(input_data, settings);
    if (!content_list_or.ok()) {
      std::cout << content_list_or.status().message() << std::endl;
      continue;
    }
    const json& content_list = *content_list_or;
    if (content_list.empty()) {
      continue;
    }
    OptionalArgs optional_args;
    if (settings.repetition_penalty_config.enabled()) {
      optional_args.repetition_penalty_config =
          settings.repetition_penalty_config;
    }
    if (settings.no_repeat_ngram_config.enabled()) {
      optional_args.no_repeat_ngram_config = settings.no_repeat_ngram_config;
    }
    if (settings.suppress_tokens_config.enabled()) {
      optional_args.suppress_tokens_config = settings.suppress_tokens_config;
    }
    if (settings.max_output_tokens > 0) {
      optional_args.max_output_tokens = settings.max_output_tokens;
    }
    if (settings.visual_token_budget > 0) {
      const auto& llm_model_type =
          conversation->GetConfig().GetSessionConfig().GetLlmModelType();
      if (llm_model_type.has_gemma4()) {
        optional_args.args = Gemma4DataProcessorArguments{
            .visual_token_budget = settings.visual_token_budget};
      } else if (llm_model_type.has_qwen4()) {
        optional_args.args = Qwen4DataProcessorArguments{
            .visual_token_budget = settings.visual_token_budget};
      }
    }

    if (settings.async) {
      auto callback_state = std::make_shared<AsyncMessageCallbackState>();
      ABSL_RETURN_IF_ERROR(conversation->SendMessageAsync(
          json::object({{"role", "user"}, {"content", content_list}}),
          CreatePrintMessageCallback(callback_state),
          std::move(optional_args)));
      // Wait on the conversation's session, whose timeout is a stall timeout
      // that restarts on progress (e.g. each prefill chunk). The engine-wide
      // `Engine::WaitUntilDone(timeout)` is a total deadline, which fails a
      // single CPU prefill longer than the deadline (b/587577768).
      if (absl::Status wait_status = conversation->WaitUntilDone();
          !wait_status.ok()) {
        conversation->CancelProcess();
        return wait_status;
      }
      ABSL_RETURN_IF_ERROR(callback_state->GetStatus());
      captured_output << callback_state->GetCapturedOutput();
    } else {
      ABSL_ASSIGN_OR_RETURN(
          auto model_message,
          conversation->SendMessage(
              json::object({{"role", "user"}, {"content", content_list}}),
              std::move(optional_args)));
      ABSL_RETURN_IF_ERROR(PrintMessage(model_message, captured_output, nullptr,
                                        /*streaming=*/false));
    }
  } while (true);
  ABSL_RETURN_IF_ERROR(CheckExpectedOutput(captured_output.str(), settings));
  return absl::OkStatus();
}

absl::Status RunSingleTurnSession(const std::string& input_prompt,
                                  const LiteRtLmSettings& settings,
                                  Engine* engine, Engine::Session* session) {
  std::stringstream captured_output;
  if (settings.async) {
    return absl::UnimplementedError(
        "Async mode is not supported for single turn session.");
  }

  ABSL_VLOG(1) << "Running single turn session with prompt: " << input_prompt;
  DecodeConfig decode_config = DecodeConfig::CreateDefault();
  if (settings.repetition_penalty_config.enabled()) {
    decode_config.SetRepetitionPenaltyConfig(
        settings.repetition_penalty_config);
  }
  if (settings.no_repeat_ngram_config.enabled()) {
    decode_config.SetNoRepeatNgramConfig(settings.no_repeat_ngram_config);
  }
  if (settings.suppress_tokens_config.enabled()) {
    decode_config.SetSuppressTokensConfig(settings.suppress_tokens_config);
  }
  if (settings.max_output_tokens > 0) {
    decode_config.SetMaxOutputTokens(settings.max_output_tokens);
  }

  std::unique_ptr<Constraint> constraint;
  if (!settings.constraint_regex.empty()) {
    ABSL_ASSIGN_OR_RETURN(
        constraint,
        CreateRegexConstraint(engine->GetTokenizer(),
                              session->GetSessionConfig().GetStopTokenIds(),
                              settings.constraint_regex));
    decode_config.SetConstraint(constraint.get());
  }

  std::vector<InputData> inputs;
  inputs.emplace_back(InputText(input_prompt));
  ABSL_RETURN_IF_ERROR(session->RunPrefill(inputs));
  ABSL_ASSIGN_OR_RETURN(auto responses, session->RunDecode(decode_config));
  for (const auto& response : responses.GetTexts()) {
    captured_output << response << std::endl << std::flush;
  }
  std::cout << "output: " << captured_output.str();
  ABSL_RETURN_IF_ERROR(CheckExpectedOutput(captured_output.str(), settings));
  return absl::OkStatus();
}

absl::StatusOr<std::vector<litert::lm::ScorerOutput>> RunScoreText(
    litert::lm::Engine* llm, litert::lm::Engine::Session* session,
    absl::string_view input_prompt,
    const std::vector<absl::string_view>& target_text_vector,
    bool store_char_and_token_lengths = false) {
  std::vector<litert::lm::InputData> inputs;
  inputs.emplace_back(InputText(std::string(input_prompt)));
  ABSL_RETURN_IF_ERROR(session->RunPrefill(inputs));
  ABSL_ASSIGN_OR_RETURN(litert::lm::Responses response,
                        session->RunTextScoring(target_text_vector,
                                                store_char_and_token_lengths));
  const std::vector<float>& scores = response.GetScores();
  if (scores.empty()) {
    ABSL_LOG(WARNING) << "No score found.";
  } else {
    // Multiply by -1 to get the negative log likelihood.
    ABSL_VLOG(1) << "Score: " << -1 * (scores[0]) << std::endl;
  }
  if (scores.size() != target_text_vector.size()) {
    return absl::InternalError(absl::StrCat("Scores size ", scores.size(),
                                            " does not match target text size ",
                                            target_text_vector.size()));
  }
  const std::optional<std::vector<int>>& token_lengths =
      response.GetTokenLengths();
  if (store_char_and_token_lengths) {
    if (!token_lengths.has_value()) {
      return absl::InternalError("Token lengths are not available.");
    }
    if (scores.size() != token_lengths->size()) {
      return absl::InternalError(absl::StrCat(
          "Scores size ", scores.size(), " does not match token lengths size ",
          token_lengths->size()));
    }
  }
  // Write the scores and char/token lengths (if requested) to `ScorerOutputs`.
  std::vector<litert::lm::ScorerOutput> scorer_outputs;
  scorer_outputs.reserve(scores.size());
  for (int i = 0; i < scores.size(); ++i) {
    litert::lm::ScorerOutput& scorer_output = scorer_outputs.emplace_back();
    scorer_output.score = scores[i];
    if (store_char_and_token_lengths) {
      scorer_output.option_text_char_length = target_text_vector[i].size();
      scorer_output.option_text_token_length = (*token_lengths)[i];
    }
  }
  return scorer_outputs;
}

}  // namespace

void LogBenchmarkInfo(const litert::lm::BenchmarkInfo& benchmark_info,
                      const LiteRtLmSettings& settings) {
  if (!settings.log_sink_file.has_value()) {
    std::stringstream ss;
    ss << benchmark_info;
    std::string line;
    bool is_first_line = true;
    while (std::getline(ss, line)) {
      if (is_first_line) {
        ABSL_LOG(INFO) << line;
        is_first_line = false;
      } else {
        ABSL_LOG(INFO).NoPrefix() << line;
      }
    }
  } else {
    std::string extra_flags = "";
    if (settings.model_name.has_value() && !settings.model_name->empty()) {
      absl::StrAppend(&extra_flags, ",model_name=", *settings.model_name);
    }
    if (settings.vision_backend.has_value() &&
        !settings.vision_backend->empty()) {
      absl::StrAppend(&extra_flags,
                      ",vision_backend=", *settings.vision_backend);
    }
    if (settings.audio_backend.has_value() &&
        !settings.audio_backend->empty()) {
      absl::StrAppend(&extra_flags, ",audio_backend=", *settings.audio_backend);
    }
    if (settings.benchmark_append_chunks > 0) {
      absl::StrAppend(&extra_flags,
                      ",append_chunks=", settings.benchmark_append_chunks);
    }
    ABSL_LOG(INFO) << absl::StrFormat(
        "Benchmark flags: "
        "benchmark_prefill_tokens=%d,benchmark_decode_tokens=%d,backend=%s%s",
        benchmark_info.GetBenchmarkParams().num_prefill_tokens(),
        benchmark_info.GetBenchmarkParams().num_decode_tokens(),
        settings.backend, extra_flags);
    for (const auto& phase : benchmark_info.GetInitPhases()) {
      ABSL_LOG(INFO) << absl::StrFormat(
          "%s: %.2f ms", phase.first, absl::ToDoubleMilliseconds(phase.second));
    }
    for (const auto& mark : benchmark_info.GetMarkDurations()) {
      ABSL_LOG(INFO) << absl::StrFormat(
          "%s: %.2f ms", mark.first, absl::ToDoubleMilliseconds(mark.second));
    }
    ABSL_LOG(INFO) << absl::StrFormat("Time to first token: %.2f s",
                                      benchmark_info.GetTimeToFirstToken());
    if (const absl::Duration init_to_first_token =
            benchmark_info.GetInitToFirstTokenTime();
        init_to_first_token > absl::ZeroDuration()) {
      ABSL_LOG(INFO) << absl::StrFormat(
          "Init to first token: %.2f s",
          absl::ToDoubleSeconds(init_to_first_token));
    }
    for (int i = 0; i < benchmark_info.GetTotalPrefillTurns(); ++i) {
      ABSL_LOG(INFO) << absl::StrFormat(
          "Prefill speed turn %d: %.2f tk/s", i,
          benchmark_info.GetPrefillTokensPerSec(i));
    }
    for (int i = 0; i < benchmark_info.GetTotalDecodeTurns(); ++i) {
      ABSL_LOG(INFO) << absl::StrFormat(
          "Decode speed turn %d: %.2f tk/s", i,
          benchmark_info.GetDecodeTokensPerSec(i));
    }
  }
}

namespace {

MemorySplitMb ToMemorySplitMb(const MemorySplit& split) {
  return MemorySplitMb{
      .total_mb = AcceleratorMemoryBytesToMb(split.total_bytes),
      .cpu_mb = AcceleratorMemoryBytesToMb(split.cpu_bytes),
      .accelerator_mb = AcceleratorMemoryBytesToMb(split.accelerator_bytes),
  };
}

void LogMemoryUsage(const LiteRtLmSettings& settings,
                    const MemoryPeaks& peaks) {
  const PeakMemoryLineFormat format = settings.log_sink_file.has_value()
                                          ? PeakMemoryLineFormat::kStandard
                                          : PeakMemoryLineFormat::kLegacyStdout;
  for (const std::string& line : FormatPeakMemoryUsageLines(peaks, format)) {
    ABSL_LOG(INFO) << line;
  }
}

// Returns true if any executor (main, vision, audio or sampler) runs on an
// accelerator rather than the CPU. Accelerator memory is only tracked for such
// engines: a CPU-only run holds none, and sampling it is not free
// (b/581640795).
bool UsesAccelerator(const EngineSettings& engine_settings) {
  const LlmExecutorSettings& main = engine_settings.GetMainExecutorSettings();
  if (!IsCpuBackend(main.GetBackend())) return true;
  if (main.GetSamplerBackend() != Backend::UNSPECIFIED &&
      !IsCpuBackend(main.GetSamplerBackend())) {
    return true;
  }
  if (const auto& vision = engine_settings.GetVisionExecutorSettings();
      vision.has_value() && !IsCpuBackend(vision->GetBackend())) {
    return true;
  }
  if (const auto& audio = engine_settings.GetAudioExecutorSettings();
      audio.has_value() && !IsCpuBackend(audio->GetBackend())) {
    return true;
  }
  return false;
}

// Creates and starts a MemoryMonitor scoped to match whether `engine_settings`
// uses an accelerator. Only query the accelerator when the engine uses one (a
// CPU-only run holds no accelerator memory, and querying a sleeping discrete
// GPU can wake it and slow down the run; b/581640795).
std::unique_ptr<MemoryMonitor> StartMemoryMonitor(
    const EngineSettings& engine_settings) {
  const MemoryMonitor::Scope scope =
      UsesAccelerator(engine_settings)
          ? MemoryMonitor::Scope::kHostAndAccelerator
          : MemoryMonitor::Scope::kHostOnly;
  auto mem_monitor =
      std::make_unique<MemoryMonitor>(scope, kMemoryCheckInterval);
  mem_monitor->Start();
  return mem_monitor;
}

// Returns the median of `values`, or zero if there is nothing to aggregate. For
// an even number of values, the average of the two middle values is returned.
double Median(std::vector<double> values) {
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const size_t middle = values.size() / 2;
  if (values.size() % 2 == 1) {
    return values[middle];
  }
  return (values[middle - 1] + values[middle]) / 2.0;
}

// Same as above, for durations.
absl::Duration MedianDuration(std::vector<absl::Duration> values) {
  if (values.empty()) {
    return absl::ZeroDuration();
  }
  std::sort(values.begin(), values.end());
  const size_t middle = values.size() / 2;
  if (values.size() % 2 == 1) {
    return values[middle];
  }
  return (values[middle - 1] + values[middle]) / 2;
}

// Updates `max_split` with `candidate` when `candidate` is set, non-NaN, and
// strictly larger than the current max (or when `max_split` is unset).
void UpdateMaxMemorySplit(const std::optional<MemorySplitMb>& candidate,
                          std::optional<MemorySplitMb>& max_split) {
  if (!candidate.has_value() || std::isnan(candidate->total_mb)) {
    return;
  }
  if (!max_split.has_value() || candidate->total_mb > max_split->total_mb) {
    max_split = candidate;
  }
}

// Updates `max_mb` with `candidate_mb` when it is non-NaN and strictly larger
// than the current max (or when `max_mb` is unset).
void UpdateMaxMemoryMb(float candidate_mb, std::optional<float>& max_mb) {
  if (std::isnan(candidate_mb)) {
    return;
  }
  if (!max_mb.has_value() || candidate_mb > *max_mb) {
    max_mb = candidate_mb;
  }
}

// Formats the aggregated accelerator memory breakdown as
// "name=1.00 MB, other=2.00 MB", matching the per-iteration format produced by
// FormatAcceleratorMemoryBreakdown().
std::string FormatAggregatedAcceleratorMemoryBreakdown(
    const absl::btree_map<std::string, float>& breakdown_mb) {
  return absl::StrJoin(
      breakdown_mb, ", ", [](std::string* out, const auto& entry) {
        absl::StrAppendFormat(out, "%s=%.2f MB", entry.first, entry.second);
      });
}

}  // namespace

namespace internal {

void PopulateMemoryMetrics(const MemoryPeaks& peaks, LitertLmMetrics& metric) {
  if (peaks.resident_in_ram.has_value()) {
    metric.peak_resident_ram_mb = ToMemorySplitMb(*peaks.resident_in_ram);
    metric.peak_mem_mb = metric.peak_resident_ram_mb->total_mb;
  }
  if (peaks.attributed_by_os.has_value()) {
    metric.peak_os_attributed_mb = ToMemorySplitMb(*peaks.attributed_by_os);
    metric.peak_private_mb = metric.peak_os_attributed_mb->total_mb;
  }
  if (peaks.accelerator.has_value()) {
    metric.peak_accelerator_mb =
        AcceleratorMemoryBytesToMb(peaks.accelerator->total_bytes);
    metric.peak_accelerator_breakdown_mb.clear();
    metric.peak_accelerator_breakdown_mb.reserve(
        peaks.accelerator->breakdown.size());
    for (const auto& [category, bytes] : peaks.accelerator->breakdown) {
      metric.peak_accelerator_breakdown_mb.emplace_back(
          category, AcceleratorMemoryBytesToMb(bytes));
    }
  }
}

bool ShouldDeferMemoryMonitorStart(
    [[maybe_unused]] const EngineSettings& engine_settings) {
#if defined(_WIN32)
  // TODO(b/586565370): Remove once spawning a background thread before CPU
  // engine initialization on Windows no longer slows down CPU decode
  // (b/598016306). Gate on the main CPU backend rather than `kHostOnly` so
  // hybrid runs (e.g., CPU main + GPU vision) are also protected.
  return IsCpuBackend(engine_settings.GetMainExecutorSettings().GetBackend());
#else
  return false;
#endif
}

}  // namespace internal

// Logs the aggregated metrics of a multi-iteration benchmark run (medians for
// timing/throughput metrics, maxima for cumulative peak memory metrics).
//
// The metric labels are deliberately identical to the ones used by
// LogBenchmarkInfo() and LogMemoryUsage() so that the log parsers, which keep
// the last occurrence of each metric, pick up the aggregated summary.
void LogAggregatedMetrics(const AggregatedLitertLmMetrics& aggregated,
                          const LiteRtLmSettings& settings) {
  if (!settings.log_sink_file.has_value()) {
    std::stringstream ss;
    ss << std::fixed << std::setprecision(2);
    ss << "Aggregated BenchmarkInfo (median of " << aggregated.num_iterations
       << " iterations):" << std::endl;
    if (!aggregated.init_phases.empty()) {
      ss << "  Init Phases (" << aggregated.init_phases.size()
         << "):" << std::endl;
      for (const auto& [phase_name, duration] : aggregated.init_phases) {
        ss << "    - " << phase_name << ": "
           << absl::ToDoubleMilliseconds(duration) << " ms" << std::endl;
      }
      ss << "--------------------------------------------------" << std::endl;
    }
    if (aggregated.time_to_first_token_sec.has_value()) {
      ss << "  Time to first token: " << *aggregated.time_to_first_token_sec
         << " s" << std::endl;
      if (aggregated.init_to_first_token_sec.has_value()) {
        ss << "  Init to first token: " << *aggregated.init_to_first_token_sec
           << " s" << std::endl;
      }
      ss << "--------------------------------------------------" << std::endl;
    }
    for (size_t i = 0; i < aggregated.prefill_tokens_per_sec.size(); ++i) {
      ss << "    Prefill Turn " << i + 1 << ":" << std::endl;
      ss << "      Prefill Speed: " << aggregated.prefill_tokens_per_sec[i]
         << " tokens/sec." << std::endl;
    }
    for (size_t i = 0; i < aggregated.decode_tokens_per_sec.size(); ++i) {
      ss << "    Decode Turn " << i + 1 << ":" << std::endl;
      ss << "      Decode Speed: " << aggregated.decode_tokens_per_sec[i]
         << " tokens/sec." << std::endl;
    }
    if (!aggregated.mark_durations.empty()) {
      ss << "--------------------------------------------------" << std::endl;
      ss << "  Mark Durations (" << aggregated.mark_durations.size()
         << "):" << std::endl;
      for (const auto& [mark_name, duration] : aggregated.mark_durations) {
        ss << "    - " << mark_name << ": " << duration << std::endl;
      }
    }
    ss << "--------------------------------------------------" << std::endl;
    if (aggregated.peak_mem_mb.has_value()) {
      ss << "  Peak system ram usage: " << *aggregated.peak_mem_mb << "MB."
         << std::endl;
    }
    if (aggregated.peak_private_mb.has_value()) {
      ss << "  Peak private footprint: " << *aggregated.peak_private_mb << "MB."
         << std::endl;
    }
    if (aggregated.peak_resident_ram_mb.has_value()) {
      ss << "  Resident RAM peak: " << aggregated.peak_resident_ram_mb->total_mb
         << " MB\n";
      ss << "  Resident RAM at peak (CPU): "
         << aggregated.peak_resident_ram_mb->cpu_mb << " MB\n";
      ss << "  Resident RAM at peak (accelerator): "
         << aggregated.peak_resident_ram_mb->accelerator_mb << " MB\n";
    }
    if (aggregated.peak_os_attributed_mb.has_value()) {
      ss << "  OS-attributed memory peak: "
         << aggregated.peak_os_attributed_mb->total_mb << " MB\n";
      ss << "  OS-attributed memory at peak (CPU): "
         << aggregated.peak_os_attributed_mb->cpu_mb << " MB\n";
      ss << "  OS-attributed memory at peak (accelerator): "
         << aggregated.peak_os_attributed_mb->accelerator_mb << " MB\n";
    }
    if (aggregated.peak_accelerator_mb.has_value()) {
      ss << "  Peak accelerator memory usage: "
         << *aggregated.peak_accelerator_mb << " MB." << std::endl;
      if (!aggregated.peak_accelerator_breakdown_mb.empty()) {
        ss << "  Peak accelerator memory usage breakdown: "
           << FormatAggregatedAcceleratorMemoryBreakdown(
                  aggregated.peak_accelerator_breakdown_mb)
           << std::endl;
      }
    }
    std::string line;
    bool is_first_line = true;
    while (std::getline(ss, line)) {
      if (is_first_line) {
        ABSL_LOG(INFO) << line;
        is_first_line = false;
      } else {
        ABSL_LOG(INFO).NoPrefix() << line;
      }
    }
  } else {
    ABSL_LOG(INFO) << absl::StrFormat("Aggregated metrics (median of %d runs)",
                                      aggregated.num_iterations);
    for (const auto& [phase_name, duration] : aggregated.init_phases) {
      ABSL_LOG(INFO) << absl::StrFormat("%s: %.2f ms", phase_name,
                                        absl::ToDoubleMilliseconds(duration));
    }
    for (const auto& [mark_name, duration] : aggregated.mark_durations) {
      ABSL_LOG(INFO) << absl::StrFormat("%s: %.2f ms", mark_name,
                                        absl::ToDoubleMilliseconds(duration));
    }
    if (aggregated.time_to_first_token_sec.has_value()) {
      ABSL_LOG(INFO) << absl::StrFormat("Time to first token: %.2f s",
                                        *aggregated.time_to_first_token_sec);
    }
    if (aggregated.init_to_first_token_sec.has_value()) {
      ABSL_LOG(INFO) << absl::StrFormat("Init to first token: %.2f s",
                                        *aggregated.init_to_first_token_sec);
    }
    for (size_t i = 0; i < aggregated.prefill_tokens_per_sec.size(); ++i) {
      ABSL_LOG(INFO) << absl::StrFormat("Prefill speed turn %zu: %.2f tk/s", i,
                                        aggregated.prefill_tokens_per_sec[i]);
    }
    for (size_t i = 0; i < aggregated.decode_tokens_per_sec.size(); ++i) {
      ABSL_LOG(INFO) << absl::StrFormat("Decode speed turn %zu: %.2f tk/s", i,
                                        aggregated.decode_tokens_per_sec[i]);
    }
    if (aggregated.peak_mem_mb.has_value()) {
      ABSL_LOG(INFO) << absl::StrFormat("Peak system ram usage: %.2f MB",
                                        *aggregated.peak_mem_mb);
    }
    if (aggregated.peak_private_mb.has_value()) {
      ABSL_LOG(INFO) << absl::StrFormat("Peak private footprint: %.2f MB",
                                        *aggregated.peak_private_mb);
    }
    if (aggregated.peak_resident_ram_mb.has_value()) {
      ABSL_LOG(INFO) << absl::StrFormat(
          "Resident RAM peak: %.2f MB",
          aggregated.peak_resident_ram_mb->total_mb);
      ABSL_LOG(INFO) << absl::StrFormat(
          "Resident RAM at peak (CPU): %.2f MB",
          aggregated.peak_resident_ram_mb->cpu_mb);
      ABSL_LOG(INFO) << absl::StrFormat(
          "Resident RAM at peak (accelerator): %.2f MB",
          aggregated.peak_resident_ram_mb->accelerator_mb);
    }
    if (aggregated.peak_os_attributed_mb.has_value()) {
      ABSL_LOG(INFO) << absl::StrFormat(
          "OS-attributed memory peak: %.2f MB",
          aggregated.peak_os_attributed_mb->total_mb);
      ABSL_LOG(INFO) << absl::StrFormat(
          "OS-attributed memory at peak (CPU): %.2f MB",
          aggregated.peak_os_attributed_mb->cpu_mb);
      ABSL_LOG(INFO) << absl::StrFormat(
          "OS-attributed memory at peak (accelerator): %.2f MB",
          aggregated.peak_os_attributed_mb->accelerator_mb);
    }
    if (aggregated.peak_accelerator_mb.has_value()) {
      ABSL_LOG(INFO) << absl::StrFormat(
          "Peak accelerator memory usage: %.2f MB",
          *aggregated.peak_accelerator_mb);
      if (!aggregated.peak_accelerator_breakdown_mb.empty()) {
        ABSL_LOG(INFO) << "Peak accelerator memory usage breakdown: "
                       << FormatAggregatedAcceleratorMemoryBreakdown(
                              aggregated.peak_accelerator_breakdown_mb);
      }
    }
  }
}

namespace {

// Checks that `benchmark_append_chunks`, which enables the multi-prefill
// benchmark, is consistent with the other settings.
absl::Status ValidateBenchmarkAppendChunks(const LiteRtLmSettings& settings) {
  if (settings.benchmark_append_chunks < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("benchmark_append_chunks must be >= 0, but got ",
                     settings.benchmark_append_chunks, "."));
  }
  if (settings.benchmark_append_chunks == 0) {
    return absl::OkStatus();
  }
  if (!settings.benchmark || settings.use_session || settings.multi_turns ||
      settings.input_prompt.empty() ||
      (settings.score_target_text.has_value() &&
       !settings.score_target_text->empty())) {
    return absl::InvalidArgumentError(
        "benchmark_append_chunks requires --benchmark=true and a non-empty "
        "--input_prompt with single-turn Conversation execution.");
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::optional<ThinkingConfig>> ResolveThinkingConfig(
    const LiteRtLmSettings& settings) {
  if (settings.thinking_token_budget.has_value() &&
      *settings.thinking_token_budget < -1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "thinking_token_budget must be >= -1 (-1 for unlimited, 0 for "
        "disabled, or > 0 for max thinking tokens), but got ",
        *settings.thinking_token_budget, "."));
  }
  if (!settings.enable_thinking.has_value() &&
      !settings.thinking_token_budget.has_value()) {
    return std::nullopt;
  }
  const bool enable_thinking = settings.enable_thinking.has_value()
                                   ? *settings.enable_thinking
                                   : (*settings.thinking_token_budget != 0);
  const int thinking_token_budget =
      settings.thinking_token_budget.value_or(enable_thinking ? -1 : 0);
  if (enable_thinking && thinking_token_budget == 0) {
    return absl::InvalidArgumentError(
        "thinking_token_budget cannot be 0 when enable_thinking is true; "
        "pass enable_thinking=false or thinking_token_budget=0 alone to "
        "disable thinking.");
  }
  if (!enable_thinking && thinking_token_budget != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "thinking_token_budget must be 0 (or unset) when enable_thinking is "
        "false, but got ",
        thinking_token_budget, "."));
  }
  return ThinkingConfig(enable_thinking, thinking_token_budget);
}

absl::StatusOr<EngineSettings> CreateEngineSettings(
    const LiteRtLmSettings& settings) {
  ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets, CreateModelAssets(settings));
  auto backend_str = settings.backend;
  ABSL_LOG(INFO) << "Choose backend: " << backend_str;
  ABSL_ASSIGN_OR_RETURN(Backend backend,
                        litert::lm::GetBackendFromString(backend_str));
  std::optional<Backend> vision_backend = std::nullopt;
  if (settings.vision_backend.has_value()) {
    ABSL_LOG(INFO) << "Provided vision backend: " << *settings.vision_backend;
    ABSL_ASSIGN_OR_RETURN(vision_backend, litert::lm::GetBackendFromString(
                                              *settings.vision_backend));
  }
  std::optional<Backend> audio_backend = std::nullopt;
  if (settings.audio_backend.has_value()) {
    ABSL_LOG(INFO) << "Provided audio backend: " << *settings.audio_backend;
    ABSL_ASSIGN_OR_RETURN(audio_backend, litert::lm::GetBackendFromString(
                                             *settings.audio_backend));
  }

  ABSL_ASSIGN_OR_RETURN(
      EngineSettings engine_settings,
      EngineSettings::CreateDefault(std::move(model_assets), backend,
                                    vision_backend, audio_backend));
  backend = engine_settings.GetMainExecutorSettings().GetBackend();
  engine_settings.SetEnableDebugger(settings.enable_debugger);
  // The deprecated `enable_speculative_decoding` means kOn when no mode is set.
  std::optional<SpeculativeDecodingMode> speculative_decoding_mode =
      settings.speculative_decoding_mode;
  if (settings.enable_speculative_decoding) {
    ABSL_LOG(WARNING) << "--enable_speculative_decoding is deprecated; use "
                         "--speculative_decoding=on instead.";
    if (!speculative_decoding_mode.has_value()) {
      speculative_decoding_mode = SpeculativeDecodingMode::kOn;
    }
  }
  engine_settings.SetSpeculativeDecodingConfig(
      {.mode = speculative_decoding_mode,
       .lenience = settings.speculative_lenience});
  if (settings.max_num_tokens > 0) {
    engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(
        settings.max_num_tokens);
  }
  if (settings.visual_token_budget > 0) {
    engine_settings.SetMaxVisionTokensPerImage(settings.visual_token_budget);
  }
  if (settings.force_f32) {
    engine_settings.GetMutableMainExecutorSettings().SetActivationDataType(
        litert::lm::ActivationDataType::FLOAT32);
    if (settings.vision_backend.has_value()) {
      engine_settings.GetMutableVisionExecutorSettings()->SetActivationDataType(
          litert::lm::ActivationDataType::FLOAT32);
    }
    if (settings.audio_backend.has_value()) {
      engine_settings.GetMutableAudioExecutorSettings()->SetActivationDataType(
          litert::lm::ActivationDataType::FLOAT32);
    }
  }
  if (settings.disable_cache) {
    engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
    if (settings.vision_backend.has_value()) {
      engine_settings.GetMutableVisionExecutorSettings()->SetCacheDir(
          ":nocache");
    }
    if (settings.audio_backend.has_value()) {
      engine_settings.GetMutableAudioExecutorSettings()->SetCacheDir(
          ":nocache");
    }
  } else {
    auto configure_caches = [&](auto& executor_settings) {
      if (!settings.cache_dir.empty()) {
        executor_settings.SetCacheDir(settings.cache_dir);
      }
      executor_settings.SetDisableWeightCache(settings.disable_weight_cache);
      executor_settings.SetDisableProgramCache(
          settings.disable_gpu_program_cache);
    };
    configure_caches(engine_settings.GetMutableMainExecutorSettings());
    if (settings.vision_backend.has_value() &&
        engine_settings.GetMutableVisionExecutorSettings().has_value()) {
      configure_caches(*engine_settings.GetMutableVisionExecutorSettings());
    }
    if (settings.audio_backend.has_value() &&
        engine_settings.GetMutableAudioExecutorSettings().has_value()) {
      configure_caches(*engine_settings.GetMutableAudioExecutorSettings());
    }
  }
  engine_settings.GetMutableMainExecutorSettings().SetUseIrModel(
      settings.gpu_use_ir_model);
  if (settings.vision_backend.has_value() &&
      engine_settings.GetMutableVisionExecutorSettings().has_value()) {
    engine_settings.GetMutableVisionExecutorSettings()->SetUseIrModel(
        settings.gpu_use_ir_model);
    // Warm up the vision encoder on creation by default only for NPU.
    engine_settings.GetMutableVisionExecutorSettings()->SetWarmupOnCreate(
        settings.vision_warmup.value_or(
            engine_settings.GetVisionExecutorSettings()->GetEncoderBackend() ==
            Backend::NPU));
  }
  if (settings.audio_backend.has_value() &&
      engine_settings.GetMutableAudioExecutorSettings().has_value()) {
    engine_settings.GetMutableAudioExecutorSettings()->SetUseIrModel(
        settings.gpu_use_ir_model);
  }
  if (!settings.litert_dispatch_lib_dir.empty()) {
    engine_settings.GetMutableMainExecutorSettings().SetLitertDispatchLibDir(
        settings.litert_dispatch_lib_dir);
  }
  if (!settings.litert_compiler_lib_dir.empty()) {
    engine_settings.GetMutableMainExecutorSettings().SetLitertCompilerLibDir(
        settings.litert_compiler_lib_dir);
  }
  if (!settings.selected_signatures.empty()) {
    engine_settings.GetMutableMainExecutorSettings().SetSelectedSignatures(
        settings.selected_signatures);
  }
  if (!settings.custom_backend_options.empty()) {
    auto& executor_settings = engine_settings.GetMutableMainExecutorSettings();
    for (const auto& [key, value] : settings.custom_backend_options) {
      ABSL_RETURN_IF_ERROR(
          executor_settings.SetCustomBackendOption(key, value));
    }
  }
  if (backend == Backend::CPU) {
    auto& executor_settings = engine_settings.GetMutableMainExecutorSettings();
    ABSL_ASSIGN_OR_RETURN(
        auto cpu_settings,
        executor_settings.MutableBackendConfig<litert::lm::CpuConfig>());
    if (settings.num_cpu_threads > 0) {
      cpu_settings.number_of_threads = settings.num_cpu_threads;
    }
    cpu_settings.enable_ynnpack = settings.enable_ynnpack;
    cpu_settings.prefill_chunk_size = settings.prefill_chunk_size;
    executor_settings.SetBackendConfig(cpu_settings);
  } else if (IsCustomBackend(backend)) {
    // Custom backends always use the `CustomBackendConfig` set by
    // `LlmExecutorSettings::CreateDefault`, so the common CPU flags are routed
    // through `SetCustomBackendOption` as `<backend>.<option>`, but only to
    // backends whose `BackendTraits` accept them, and never over an explicit
    // `--custom_backend_options` entry.
    auto& executor_settings = engine_settings.GetMutableMainExecutorSettings();
    const std::optional<BackendTraits> traits =
        ExecutorBackendRegistry::Instance().GetTraits(backend);
    const std::string backend_name = GetBackendString(backend);
    const auto forward_common_option =
        [&](absl::string_view flag, absl::string_view option,
            absl::string_view value) -> absl::Status {
      if (executor_settings.GetCustomBackendOption(option).has_value()) {
        return absl::OkStatus();
      }
      if (!traits.has_value() || !traits->AcceptsCommonOption(option)) {
        ABSL_LOG(WARNING) << "Ignoring --" << flag << " for backend '"
                          << backend_name << "', which does not accept the '"
                          << option << "' option.";
        return absl::OkStatus();
      }
      return executor_settings.SetCustomBackendOption(
          absl::StrCat(backend_name, ".", option), value);
    };
    if (settings.num_cpu_threads > 0) {
      ABSL_RETURN_IF_ERROR(forward_common_option(
          "num_cpu_threads", kCommonBackendOptionNumThreads,
          absl::StrCat(settings.num_cpu_threads)));
    }
    if (settings.enable_ynnpack != YnnpackMode::kOff) {
      ABSL_RETURN_IF_ERROR(forward_common_option(
          "enable_ynnpack", kCommonBackendOptionEnableYnnpack,
          YnnpackModeName(settings.enable_ynnpack)));
    }
  }
  if (backend == Backend::GPU) {
    auto& executor_settings = engine_settings.GetMutableMainExecutorSettings();
    ABSL_ASSIGN_OR_RETURN(
        auto gpu_settings,
        executor_settings.MutableBackendConfig<litert::lm::GpuConfig>());
    gpu_settings.external_tensor_mode = settings.gpu_external_tensor_mode;
    if (settings.sampler_top_k.has_value() &&
        *settings.sampler_top_k > static_cast<int>(gpu_settings.max_top_k)) {
      gpu_settings.max_top_k = static_cast<uint32_t>(*settings.sampler_top_k);
    }
    executor_settings.SetBackendConfig(gpu_settings);
  }
  if (settings.mtp_num_draft_tokens.has_value()) {
    if (*settings.mtp_num_draft_tokens < 1 ||
        *settings.mtp_num_draft_tokens >
            static_cast<int>(
                litert::lm::GpuArtisanConfig::kMaxNumDraftTokens)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Invalid mtp_num_draft_tokens: ", *settings.mtp_num_draft_tokens,
          ". Expected a value in [1, ",
          litert::lm::GpuArtisanConfig::kMaxNumDraftTokens, "]."));
    }
    if (backend != Backend::GPU_ARTISAN) {
      ABSL_LOG(WARNING) << "Ignoring --mtp_num_draft_tokens for backend '"
                        << GetBackendString(backend)
                        << "'; only GPU_ARTISAN supports overriding the MTP "
                           "draft count.";
    }
  }
  if (backend == Backend::GPU_ARTISAN) {
    auto& executor_settings = engine_settings.GetMutableMainExecutorSettings();
    // A non-positive max_num_images keeps the default.
    if (settings.max_num_images > 0) {
      executor_settings.SetMaxNumImages(settings.max_num_images);
    }
    ABSL_ASSIGN_OR_RETURN(
        auto gpu_artisan_settings,
        executor_settings.MutableBackendConfig<litert::lm::GpuArtisanConfig>());
    gpu_artisan_settings.use_submodel = settings.use_submodel;
    if (settings.use_ringbuffers) {
      gpu_artisan_settings.use_autosized_ringbuffers = true;
    }
    if (settings.benchmark) {
      gpu_artisan_settings.wait_for_weight_uploads =
          settings.wait_for_weights_conversion_complete_in_benchmark;
    }
    if (settings.mtp_num_draft_tokens.has_value()) {
      gpu_artisan_settings.num_draft_tokens =
          static_cast<uint32_t>(*settings.mtp_num_draft_tokens);
    }
    // The GPU artisan runner fixes its top-k capacity at creation and rejects
    // a larger session k, so make room for `--sampler_top_k`.
    if (settings.sampler_top_k.has_value() &&
        *settings.sampler_top_k >
            static_cast<int>(gpu_artisan_settings.max_top_k)) {
      gpu_artisan_settings.max_top_k =
          static_cast<uint32_t>(*settings.sampler_top_k);
    }
    executor_settings.SetBackendConfig(gpu_artisan_settings);
  }
  if (backend == Backend::NPU) {
    auto& executor_settings = engine_settings.GetMutableMainExecutorSettings();
    ABSL_ASSIGN_OR_RETURN(
        auto npu_settings,
        executor_settings.MutableBackendConfig<litert::lm::NpuConfig>());
    npu_settings.enable_neon_for_npu_greedy_sampling =
        settings.enable_neon_for_npu_greedy_sampling;
    npu_settings.use_hw_masking_for_npu = settings.use_hw_masking_for_npu;
    npu_settings.use_hw_cache_update_for_npu =
        settings.use_hw_cache_update_for_npu;
    npu_settings.use_hw_ple_for_npu = settings.use_hw_ple_for_npu;
    npu_settings.enable_npu_non_greedy_sampling =
        settings.enable_npu_non_greedy_sampling;
    npu_settings.enable_npu_debug_logging = settings.enable_npu_debug_logging;
    executor_settings.SetBackendConfig(npu_settings);
  }
  const std::optional<Backend> sampler_backend = GetSamplerBackend(settings);
  if (sampler_backend.has_value()) {
    engine_settings.GetMutableMainExecutorSettings().SetSamplerBackend(
        *sampler_backend);
  }

  AdvancedSettings advanced_settings{
      .prefill_batch_sizes = settings.prefill_batch_sizes,
      .num_output_candidates = settings.num_output_candidates,
      .configure_magic_numbers = settings.configure_magic_numbers,
      .allow_context_length_expansion = settings.allow_context_length_expansion,
      .verify_magic_numbers = settings.verify_magic_numbers,
      .clear_kv_cache_before_prefill = settings.clear_kv_cache_before_prefill,
      .num_logits_to_print_after_decode =
          static_cast<uint32_t>(settings.num_logits_to_print_after_decode),
      .gpu_madvise_original_shared_tensors =
          settings.gpu_madvise_original_shared_tensors,
      .gpu_enable_metal_residency_set = settings.gpu_enable_metal_residency_set,
      .is_benchmark = settings.benchmark,
      .enable_profiling = settings.enable_profiling,
      .preferred_device_substr = settings.preferred_device_substr,
      .num_threads_to_upload = settings.num_threads_to_upload,
      .num_threads_to_compile = settings.num_threads_to_compile,
      .convert_weights_on_gpu = settings.convert_weights_on_gpu,
      .wait_for_weights_conversion_complete_in_benchmark =
          settings.wait_for_weights_conversion_complete_in_benchmark,
      .optimize_shader_compilation = settings.optimize_shader_compilation,
      .cache_compiled_shaders_only = settings.cache_compiled_shaders_only,
      .share_constant_tensors = settings.share_constant_tensors,
      .sampler_handles_input = settings.sampler_handles_input,
      .mtp_gating_config = GetMtpGatingConfig(settings),
  };
  if (advanced_settings.mtp_gating_config.has_value()) {
    ABSL_RETURN_IF_ERROR(
        ValidateMtpGatingConfig(*advanced_settings.mtp_gating_config));
  }
  if (settings.speculative_lenience.has_value() &&
      !(*settings.speculative_lenience >= 0.0f &&
        *settings.speculative_lenience <= 1.0f)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid speculative_lenience: ", *settings.speculative_lenience,
        ". Expected a value in [0, 1]."));
  }
  if (settings.sampler_seed.has_value() &&
      !settings.sampler_top_k.has_value() &&
      !settings.sampler_top_p.has_value() &&
      !settings.sampler_temperature.has_value()) {
    // Without a sampler type, `SessionConfig::MaybeUpdateAndValidate()`
    // replaces the session sampler parameters, seed included, with the model's
    // defaults, so the seed would be silently ignored.
    return absl::InvalidArgumentError(
        "sampler_seed requires sampler_top_k, sampler_top_p or "
        "sampler_temperature.");
  }
  // The session sampler is updated in place rather than recreated, which skips
  // the samplers' creation-time checks, so the overrides are validated here.
  if (settings.sampler_top_k.has_value() && *settings.sampler_top_k < 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "sampler_top_k must be >= 1, but got ", *settings.sampler_top_k, "."));
  }
  // Negated comparisons so that NaN is rejected too.
  if (settings.sampler_top_p.has_value() &&
      !(*settings.sampler_top_p >= 0.0 && *settings.sampler_top_p <= 1.0)) {
    return absl::InvalidArgumentError(
        absl::StrCat("sampler_top_p must be in [0, 1], but got ",
                     *settings.sampler_top_p, "."));
  }
  if (settings.sampler_temperature.has_value() &&
      !(std::isfinite(*settings.sampler_temperature) &&
        *settings.sampler_temperature >= 0.0)) {
    return absl::InvalidArgumentError(
        absl::StrCat("sampler_temperature must be finite and >= 0, but got ",
                     *settings.sampler_temperature, "."));
  }
  ABSL_RETURN_IF_ERROR(ResolveThinkingConfig(settings).status());
  if (settings.conv_type == ConvType::kFloat) {
    advanced_settings.allow_src_quantized_fc_conv_ops = false;
  } else if (settings.conv_type == ConvType::kInt8) {
    advanced_settings.allow_src_quantized_fc_conv_ops = true;
  }
  if (advanced_settings != AdvancedSettings()) {
    engine_settings.GetMutableMainExecutorSettings().SetAdvancedSettings(
        advanced_settings);
  }

  if (settings.experimental_gpu_kernel_batch_size.has_value()) {
    ABSL_RETURN_IF_ERROR(engine_settings.SetExperimentalGpuKernelBatchSize(
        *settings.experimental_gpu_kernel_batch_size));
  }

  ABSL_LOG(INFO) << "executor_settings: "
                 << engine_settings.GetMainExecutorSettings();

  if (engine_settings.GetVisionExecutorSettings().has_value()) {
    ABSL_LOG(INFO) << "vision_executor_settings: "
                   << engine_settings.GetVisionExecutorSettings().value();
  } else {
    ABSL_LOG(INFO) << "vision_executor_settings: not set";
  }
  if (engine_settings.GetAudioExecutorSettings().has_value()) {
    ABSL_LOG(INFO) << "audio_executor_settings: "
                   << engine_settings.GetAudioExecutorSettings().value();
  } else {
    ABSL_LOG(INFO) << "audio_executor_settings: not set";
  }

  ABSL_RETURN_IF_ERROR(ValidateBenchmarkAppendChunks(settings));

  if (settings.benchmark) {
    if (settings.multi_turns && settings.async) {
      // TODO(b/483699181) - Support benchmarking for multi-turns and async.
      ABSL_LOG(ERROR) << "Benchmark with multi-turns and async do not show "
                         "results, use sync mode instead.";
    }

    litert::lm::proto::BenchmarkParams benchmark_params;
    benchmark_params.set_num_prefill_tokens(settings.benchmark_prefill_tokens);
    benchmark_params.set_num_decode_tokens(settings.benchmark_decode_tokens);
    engine_settings.GetMutableBenchmarkParams() = benchmark_params;
    // Set the single threaded execution for benchmarking.
    engine_settings.SetSingleThreadedExecution(true);
  }

  return engine_settings;
}

absl::StatusOr<std::unique_ptr<litert::lm::Engine>> CreateEngine(
    const LiteRtLmSettings& settings, const EngineSettings& engine_settings) {
  ABSL_LOG(INFO) << "Creating engine";
  absl::string_view input_prompt_as_hint =
      (settings.disable_input_prompt_as_hint) ? absl::string_view()
                                              : settings.input_prompt;
  ABSL_ASSIGN_OR_RETURN(auto engine,
                        litert::lm::EngineFactory::CreateDefault(
                            std::move(engine_settings), input_prompt_as_hint));
  if (settings.vision_backend.has_value()) {
    ABSL_ASSIGN_OR_RETURN(auto vision_executor_properties,
                          engine->GetVisionExecutorProperties());
    ABSL_LOG(INFO) << "Vision executor properties: "
                   << vision_executor_properties;
  }
  if (settings.audio_backend.has_value()) {
    ABSL_ASSIGN_OR_RETURN(auto audio_executor_properties,
                          engine->GetAudioExecutorProperties());
    ABSL_LOG(INFO) << "Audio executor properties: "
                   << audio_executor_properties;
  }
  return engine;
}

SessionConfig CreateSessionConfig(const LiteRtLmSettings& settings) {
  // Set the session config.
  auto session_config = litert::lm::SessionConfig::CreateDefault();
  session_config.SetNumOutputCandidates(settings.num_output_candidates);
  const std::optional<Backend> sampler_backend = GetSamplerBackend(settings);
  if (sampler_backend.has_value()) {
    session_config.SetSamplerBackend(*sampler_backend);
  }
  if (settings.vision_backend.has_value()) {
    session_config.SetVisionModalityEnabled(true);
  }
  if (settings.audio_backend.has_value()) {
    session_config.SetAudioModalityEnabled(true);
  }
  if (settings.sampler_top_k.has_value() ||
      settings.sampler_top_p.has_value() ||
      settings.sampler_temperature.has_value()) {
    // `--sampler_top_p` / `--sampler_temperature` alone ask for stochastic
    // sampling, so top-k must not default to 1 (greedy): use a conventional
    // top-k of 40 unless `--sampler_top_k` is given.
    constexpr int kDefaultTopK = 40;
    proto::SamplerParameters& sampler_params =
        session_config.GetMutableSamplerParams();
    sampler_params.set_type(proto::SamplerParameters::TOP_P);
    sampler_params.set_k(settings.sampler_top_k.value_or(kDefaultTopK));
    sampler_params.set_p(settings.sampler_top_p.value_or(1.0));
    sampler_params.set_temperature(settings.sampler_temperature.value_or(1.0));
    if (settings.sampler_seed.has_value()) {
      sampler_params.set_seed(*settings.sampler_seed);
    }
  }
  return session_config;
}

AggregatedLitertLmMetrics ComputeMedianMetrics(
    const std::vector<LitertLmMetrics>& metrics) {
  AggregatedLitertLmMetrics aggregated;
  aggregated.num_iterations = static_cast<int>(metrics.size());

  // Values of each metric, collected over all the iterations.
  absl::flat_hash_map<std::string, std::vector<absl::Duration>> init_phases;
  absl::flat_hash_map<std::string, std::vector<absl::Duration>> mark_durations;
  std::vector<double> time_to_first_token_sec;
  std::vector<double> init_to_first_token_sec;
  // Prefill / decode speeds, grouped by the turn index within an iteration.
  std::vector<std::vector<double>> prefill_tokens_per_sec;
  std::vector<std::vector<double>> decode_tokens_per_sec;

  for (const LitertLmMetrics& metric : metrics) {
    // Memory usage is only reported when --report_peak_memory_footprint is set.
    // Per-iteration memory metrics are cumulative high-water marks, so
    // aggregate by maximum across iterations (preserving split and breakdown
    // consistency from the peak iteration). When the structured split is
    // present, even an explicit 0.0 MB reading is a real measurement and is
    // used as the authoritative total for the deprecated legacy field too.
    if (metric.peak_resident_ram_mb.has_value()) {
      UpdateMaxMemorySplit(metric.peak_resident_ram_mb,
                           aggregated.peak_resident_ram_mb);
      UpdateMaxMemoryMb(metric.peak_resident_ram_mb->total_mb,
                        aggregated.peak_mem_mb);
    } else if (metric.peak_mem_mb > 0.0f) {
      UpdateMaxMemoryMb(metric.peak_mem_mb, aggregated.peak_mem_mb);
    }
    if (metric.peak_os_attributed_mb.has_value()) {
      UpdateMaxMemorySplit(metric.peak_os_attributed_mb,
                           aggregated.peak_os_attributed_mb);
      UpdateMaxMemoryMb(metric.peak_os_attributed_mb->total_mb,
                        aggregated.peak_private_mb);
    } else if (metric.peak_private_mb > 0.0f) {
      UpdateMaxMemoryMb(metric.peak_private_mb, aggregated.peak_private_mb);
    }
    // Unset when accelerator memory tracking is unsupported. A supported
    // platform reporting zero is a real measurement and is aggregated.
    if (metric.peak_accelerator_mb.has_value() &&
        !std::isnan(*metric.peak_accelerator_mb) &&
        (!aggregated.peak_accelerator_mb.has_value() ||
         *metric.peak_accelerator_mb > *aggregated.peak_accelerator_mb)) {
      aggregated.peak_accelerator_mb = *metric.peak_accelerator_mb;
      aggregated.peak_accelerator_breakdown_mb.clear();
      for (const auto& [category, mb] : metric.peak_accelerator_breakdown_mb) {
        aggregated.peak_accelerator_breakdown_mb[category] = mb;
      }
    }
    if (!metric.benchmark_info.has_value()) {
      continue;
    }
    const BenchmarkInfo& benchmark_info = *metric.benchmark_info;
    for (const auto& [phase_name, duration] : benchmark_info.GetInitPhases()) {
      init_phases[phase_name].push_back(duration);
    }
    for (const auto& [mark_name, duration] :
         benchmark_info.GetMarkDurations()) {
      mark_durations[mark_name].push_back(duration);
    }
    if (const double ttft = benchmark_info.GetTimeToFirstToken(); ttft > 0.0) {
      time_to_first_token_sec.push_back(ttft);
    }
    if (const absl::Duration init_to_first_token =
            benchmark_info.GetInitToFirstTokenTime();
        init_to_first_token > absl::ZeroDuration()) {
      init_to_first_token_sec.push_back(
          absl::ToDoubleSeconds(init_to_first_token));
    }
    if (prefill_tokens_per_sec.size() < benchmark_info.GetTotalPrefillTurns()) {
      prefill_tokens_per_sec.resize(benchmark_info.GetTotalPrefillTurns());
    }
    for (uint64_t turn = 0; turn < benchmark_info.GetTotalPrefillTurns();
         ++turn) {
      prefill_tokens_per_sec[turn].push_back(
          benchmark_info.GetPrefillTokensPerSec(static_cast<int>(turn)));
    }
    if (decode_tokens_per_sec.size() < benchmark_info.GetTotalDecodeTurns()) {
      decode_tokens_per_sec.resize(benchmark_info.GetTotalDecodeTurns());
    }
    for (uint64_t turn = 0; turn < benchmark_info.GetTotalDecodeTurns();
         ++turn) {
      decode_tokens_per_sec[turn].push_back(
          benchmark_info.GetDecodeTokensPerSec(static_cast<int>(turn)));
    }
  }

  for (const auto& [phase_name, durations] : init_phases) {
    aggregated.init_phases[phase_name] = MedianDuration(durations);
  }
  for (const auto& [mark_name, durations] : mark_durations) {
    aggregated.mark_durations[mark_name] = MedianDuration(durations);
  }
  if (!time_to_first_token_sec.empty()) {
    aggregated.time_to_first_token_sec = Median(time_to_first_token_sec);
  }
  if (!init_to_first_token_sec.empty()) {
    aggregated.init_to_first_token_sec = Median(init_to_first_token_sec);
  }
  aggregated.prefill_tokens_per_sec.reserve(prefill_tokens_per_sec.size());
  for (const std::vector<double>& speeds : prefill_tokens_per_sec) {
    aggregated.prefill_tokens_per_sec.push_back(Median(speeds));
  }
  aggregated.decode_tokens_per_sec.reserve(decode_tokens_per_sec.size());
  for (const std::vector<double>& speeds : decode_tokens_per_sec) {
    aggregated.decode_tokens_per_sec.push_back(Median(speeds));
  }
  return aggregated;
}

// TODO(b/453071109): Check if returning the content list is more appropriate.
absl::StatusOr<nlohmann::json> BuildContentList(
    const std::vector<InputData>& input_data,
    const LiteRtLmSettings& settings) {
  nlohmann::json content_list = nlohmann::json::array();
  // We expect the media path to be in the format of [image:/path/to/image.jpg]
  // or [audio:/path/to/audio.wav]
  //
  // So the prompt can be like:
  // 1. Briefly describe the two images [image:/path/to/image1.jpg] and
  // [image:/path/to/image2.jpg]
  //
  // 2. Transcribe the audio [audio:/path/to/audio.wav]
  //
  // 3. First transcribe the [audio:/path/to/audio.wav] then describe the
  // content in the [image:/path/to/image.jpg]
  RE2 re_media("\\[(image|audio):([^\\s\\]]+)\\]");  // Regex to find image
                                                     // or audio paths
  constexpr int kBracketShift = 3;  // account for [] in the string

  for (const auto& data : input_data) {
    if (const auto* text = std::get_if<InputText>(&data)) {
      ABSL_ASSIGN_OR_RETURN(auto prompt_view, text->GetRawTextString());
      absl::string_view whole_prompt(prompt_view);
      int last_pos = 0;
      std::string media_type;
      std::string media_path;

      while (RE2::FindAndConsume(&prompt_view, re_media, &media_type,
                                 &media_path)) {
        if (!std::filesystem::exists(media_path)) {
          return absl::NotFoundError(absl::StrCat(
              "[ERROR] Media path ", media_path, " does not exist."));
        }
        // Calculate the position of the match in the original string
        const int media_string_size =
            media_type.size() + media_path.size() + kBracketShift;
        int match_pos =
            whole_prompt.size() - prompt_view.size() - media_string_size;
        // Add text part before the media path
        if (match_pos > last_pos) {
          content_list.push_back(
              {{"type", "text"},
               {"text", whole_prompt.substr(last_pos, match_pos - last_pos)}});
        }
        if (media_type == "image" && !settings.vision_backend.has_value()) {
          return absl::InvalidArgumentError(
              "Image backend is not specified. Please specify the vision "
              "backend "
              "with --vision_backend=<cpu|gpu|npu>");
        }
        if (media_type == "audio" && !settings.audio_backend.has_value()) {
          return absl::InvalidArgumentError(
              "Audio backend is not specified. Please specify the audio "
              "backend "
              "with --audio_backend=<cpu|gpu|npu>");
        }
        // Add media part
        content_list.push_back({{"type", media_type}, {"path", media_path}});
        last_pos = match_pos + media_string_size;
      }
      // Add any remaining text part
      if (!prompt_view.empty()) {
        content_list.push_back({{"type", "text"}, {"text", prompt_view}});
      }
    } else if (const auto* image = std::get_if<InputImage>(&data)) {
      ABSL_ASSIGN_OR_RETURN(auto raw_bytes, image->GetRawImageBytes());
      content_list.push_back(
          {{"type", "image"}, {"blob", absl::Base64Escape(raw_bytes)}});
    } else if (const auto* audio = std::get_if<InputAudio>(&data)) {
      ABSL_ASSIGN_OR_RETURN(auto raw_bytes, audio->GetRawAudioBytes());
      content_list.push_back(
          {{"type", "audio"}, {"blob", absl::Base64Escape(raw_bytes)}});
    }
  }

  return content_list;
}

absl::Status RunLiteRtLm(const LiteRtLmSettings& settings,
                         std::vector<LitertLmMetrics>* metrics) {
  if (settings.sleep_between_iterations < absl::ZeroDuration()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "sleep_between_iterations must be non-negative, but got ",
        absl::FormatDuration(settings.sleep_between_iterations), "."));
  }
  std::optional<ScopedFileLogSink> log_sink;
  if (settings.log_sink_file.has_value()) {
    log_sink.emplace(*settings.log_sink_file);
  }

  ABSL_ASSIGN_OR_RETURN(EngineSettings engine_settings,
                        CreateEngineSettings(settings));

  // Started before the engine is created so that the peak covers model loading
  // as well as inference, except on Windows CPU where spawning a background
  // thread before engine creation slows down CPU decode (TODO(b/586565370)).
  std::unique_ptr<MemoryMonitor> mem_monitor;
  const bool defer_memory_monitor_start =
      internal::ShouldDeferMemoryMonitorStart(engine_settings);
  if (settings.report_peak_memory_footprint && !defer_memory_monitor_start) {
    mem_monitor = StartMemoryMonitor(engine_settings);
  }

  ABSL_ASSIGN_OR_RETURN(auto engine, CreateEngine(settings, engine_settings));

  if (settings.report_peak_memory_footprint && defer_memory_monitor_start) {
    mem_monitor = StartMemoryMonitor(engine_settings);
  }

  // Get the session config.
  SessionConfig session_config = CreateSessionConfig(settings);

  // Metrics of each iteration. They are always collected so that aggregated
  // statistics over all iterations can be reported at the end of the run.
  std::vector<LitertLmMetrics> iteration_metrics;
  iteration_metrics.reserve(settings.num_iterations);

  for (int i = 0; i < settings.num_iterations; ++i) {
    if (i > 0 && mem_monitor != nullptr) {
      // Resume accumulating into the monitor's peaks after any inter-iteration
      // cooldown sleep.
      mem_monitor->Start();
    }

    // Session and Conversation are mutually exclusive. Only when
    // settings.score_target_text is set, we will create a Session to run the
    // scoring. Otherwise, we will create a Conversation.
    std::unique_ptr<Engine::Session> session;
    std::unique_ptr<Conversation> conversation;
      if (settings.score_target_text.has_value() &&
          !settings.score_target_text->empty()) {
      ABSL_LOG(INFO) << "Creating session";
      ABSL_ASSIGN_OR_RETURN(session, engine->CreateSession(session_config));
      std::string input_prompt = settings.input_prompt;
      std::string score_target_text = settings.score_target_text.value();
      ABSL_RETURN_IF_ERROR(RunScoreText(engine.get(), session.get(),
                                        input_prompt, {score_target_text},
                                        /*store_char_and_token_lengths=*/false)
                               .status());
    } else if (settings.use_session) {
      ABSL_LOG(INFO) << "Creating session";
      ABSL_ASSIGN_OR_RETURN(session, engine->CreateSession(session_config));
      if (settings.multi_turns) {
        return absl::UnimplementedError(
            "Multi-turns is not supported with Session.");
      } else {
        ABSL_RETURN_IF_ERROR(RunSingleTurnSession(
            settings.input_prompt, settings, engine.get(), session.get()));
      }
    } else {
      ABSL_LOG(INFO) << "Creating conversation";
      auto conversation_builder =
          ConversationConfig::Builder().SetSessionConfig(session_config);
      ABSL_ASSIGN_OR_RETURN(std::optional<ThinkingConfig> thinking_config,
                            ResolveThinkingConfig(settings));
      if (thinking_config.has_value()) {
        conversation_builder.SetThinkingConfig(*thinking_config);
      }
      ABSL_ASSIGN_OR_RETURN(auto conversation_config,
                            conversation_builder.Build(*engine));
      ABSL_ASSIGN_OR_RETURN(conversation,
                            Conversation::Create(*engine, conversation_config));
      if (settings.multi_turns) {
        ABSL_LOG(INFO) << "Running multi-turns conversation";
        ABSL_RETURN_IF_ERROR(RunMultiTurnConversation(settings, engine.get(),
                                                      conversation.get()));
      } else {
        ABSL_LOG(INFO) << "Running single-turn conversation";
        std::vector<InputData> input_data;
        input_data.push_back(InputText(settings.input_prompt));
        ABSL_ASSIGN_OR_RETURN(auto content_list,
                              BuildContentList(input_data, settings));
        ABSL_RETURN_IF_ERROR(RunSingleTurnConversation(content_list, settings,
                                                       engine.get(),
                                                       conversation.get())
                                 .status());
      }
    }
    LitertLmMetrics metric;
    if (settings.benchmark) {
      absl::StatusOr<BenchmarkInfo> benchmark_info;
      if (conversation != nullptr) {
        benchmark_info = conversation->GetBenchmarkInfo();
      } else if (session != nullptr) {
        benchmark_info = session->GetBenchmarkInfo();
      } else {
        return absl::InternalError("No session or conversation to benchmark.");
      }
      if (benchmark_info.ok()) {
        LogBenchmarkInfo(*benchmark_info, settings);
        metric.benchmark_info = *benchmark_info;
      }
    }

    if (mem_monitor != nullptr) {
      // Stop before tearing down the session/conversation so that Stop()'s
      // final sample captures active KV-cache and session memory even on fast
      // runs shorter than the sampling interval.
      mem_monitor->Stop();
      const MemoryPeaks peaks = mem_monitor->GetPeaks();
      internal::PopulateMemoryMetrics(peaks, metric);
      LogMemoryUsage(settings, peaks);
    }

    conversation.reset();
    session.reset();
    iteration_metrics.push_back(std::move(metric));
    if (i + 1 < settings.num_iterations &&
        settings.sleep_between_iterations > absl::ZeroDuration()) {
      ABSL_LOG(INFO) << "Sleeping for " << settings.sleep_between_iterations
                     << " before iteration " << (i + 2) << " of "
                     << settings.num_iterations << "...";
      absl::SleepFor(settings.sleep_between_iterations);
    }
  }

  // Report the aggregated per-iteration metrics (medians for timing/throughput
  // and maxima for cumulative peak memory). A single iteration is already fully
  // reported by the logs above.
  if (iteration_metrics.size() > 1) {
    LogAggregatedMetrics(ComputeMedianMetrics(iteration_metrics), settings);
  }
  if (metrics != nullptr) {
    metrics->insert(metrics->end(),
                    std::make_move_iterator(iteration_metrics.begin()),
                    std::make_move_iterator(iteration_metrics.end()));
  }

  return absl::OkStatus();
}

bool UseColor() {
#if defined(_WIN32)
  return _isatty(1);
#else
  return isatty(1);
#endif
}

absl::Status PrintMessage(const nlohmann::ordered_json& message,
                          std::stringstream& captured_output,
                          std::string* active_channel, bool streaming) {
  std::stringstream output;
  bool printed_something = false;

  if (message.contains("channels") && message["channels"].is_object()) {
    for (const auto& [channel_name, channel_content] :
         message["channels"].items()) {
      if (channel_content.is_string()) {
        std::string content_str = channel_content.get<std::string>();
        if (streaming) {
          if (active_channel && *active_channel != channel_name) {
            if (!active_channel->empty()) {
              output << ColorBlue("[/" + *active_channel + "]") << "\n";
            }
            output << ColorBlue("[" + channel_name + "] ");
            *active_channel = channel_name;
          }
          output << ColorBlue(content_str) << std::flush;
        } else {
          output << ColorBlue("[" + channel_name + "] " + content_str + "[/" +
                              channel_name + "]")
                 << "\n";
        }
        captured_output << content_str;
        printed_something = true;
      }
    }
  }

  if (message.contains("content")) {
    if (streaming && active_channel && !active_channel->empty()) {
      output << ColorBlue("[/" + *active_channel + "]") << "\n";
      *active_channel = "";
    }

    if (message["content"].is_array()) {
      for (const auto& content : message["content"]) {
        if (content.contains("type") && content["type"] == "text" &&
            content.contains("text")) {
          captured_output << content["text"].get<std::string>();
          output << ColorYellow(content["text"].get<std::string>());
          printed_something = true;
        }
      }
    } else if (message["content"].is_object() &&
               message["content"].contains("text") &&
               message["content"]["text"].is_string()) {
      captured_output << message["content"]["text"].get<std::string>();
      output << ColorYellow(message["content"]["text"].get<std::string>());
      printed_something = true;
    } else if (message["content"].is_string()) {
      captured_output << message["content"].get<std::string>();
      output << ColorYellow(message["content"].get<std::string>());
      printed_something = true;
    }
  }

  if (printed_something) {
    if (streaming) {
      std::cout << output.str() << std::flush;
    } else {
      captured_output << std::endl;
      std::string out_str = output.str();
      std::cout << out_str;
      if (out_str.empty() || out_str.back() != '\n') {
        std::cout << std::endl;
      } else {
        std::cout << std::flush;
      }
    }
    return absl::OkStatus();
  }

  if (message.contains("tool_calls") ||
      (message.contains("type") && message["type"] == "function")) {
    // Gracefully handle function calls without throwing or failing
    return absl::OkStatus();
  }

  return absl::InvalidArgumentError("Invalid message: " + message.dump());
}

}  // namespace lm
}  // namespace litert
