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

#include "runtime/conversation/conversation.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <ios>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/constrained_decoding/bitmap.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/external_constraint_config.h"
#include "runtime/components/constrained_decoding/no_repeat_ngram_config.h"
#include "runtime/components/constrained_decoding/repetition_penalty_config.h"
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/components/constrained_decoding/tool_choice.h"
#include "runtime/components/prompt_template.h"
#include "runtime/conversation/end_of_turn.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/gemma4_data_processor_config.h"
#include "runtime/conversation/thinking_config.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_factory.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/status_macros.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "support/tokenizer/sentencepiece_tokenizer.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {
namespace {

using ::litert::support::SentencePieceTokenizer;
using ::litert::support::Tokenizer;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::Optional;
using ::testing::Return;
using ::testing::VariantWith;
using ::testing::status::StatusIs;

absl::string_view kTestLlmPath =
    "litert_lm/runtime/testdata/test_lm.litertlm";

constexpr char kTestTokenizerPath[] =
    "litert_lm/runtime/components/testdata/gemma3_sentencepiece.model";

constexpr char kGemma3ToolsMultiPrefillTemplatePath[] =
    "litert_lm/runtime/components/testdata/"
    "google-gemma-3n-e2b-it-tools-multi-prefill.jinja";

constexpr char kGemma3TemplatePath[] =
    "litert_lm/runtime/components/testdata/google-gemma-3-1b-it.jinja";

constexpr char kGemma4TemplatePath[] =
    "litert_lm/runtime/components/testdata/google-gemma-4-multi-prefill.jinja";

constexpr char kGemma4LargeTemplatePath[] =
    "litert_lm/models/gemma4/chat_template.jinja";

constexpr char kTestImageFilePath[] =
    "litert_lm/support/preprocessor/testdata/apple.png";

constexpr absl::string_view kTestJinjaPromptTemplate = R"jinja(
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
)jinja";

constexpr absl::string_view kTestJinjaToolsPromptTemplate = R"jinja(
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.role == 'tool' -%}
    {%- for item in message.content -%}
      {{- '<tool_response>' + (item.text if item.text is defined else (item.response | string)) + '<end_of_turn>\n' -}}
    {%- endfor -%}
  {%- elif message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
)jinja";

std::string GetTestdataPath(absl::string_view file_path) {
  return absl::StrCat(::testing::SrcDir(), "/", file_path);
}

std::string ReadFile(absl::string_view path) {
  std::ifstream ifstr(std::string(path), std::ios::binary);
  std::stringstream contents;
  contents << ifstr.rdbuf();
  return contents.str();
}

class MockSession : public SessionInterface {
 public:
  MOCK_METHOD(absl::StatusOr<Responses>, GenerateContent,
              (const std::vector<InputData>& contents), (override));
  MOCK_METHOD(
      absl::Status, GenerateContentStream,
      (const std::vector<InputData>& contents,
       absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback),
      (override));
  MOCK_METHOD(
      absl::Status, GenerateContentStream,
      (const std::vector<InputData>& contents,
       absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
       const DecodeConfig& decode_config),
      (override));
  MOCK_METHOD(absl::StatusOr<Responses>, RunTextScoring,
              (const std::vector<absl::string_view>& target_text,
               bool store_token_lengths),
              (override));
  MOCK_METHOD(absl::StatusOr<std::unique_ptr<SessionInterface::TaskController>>,
              RunTextScoringAsync,
              (const std::vector<absl::string_view>& target_text,
               absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
               bool store_token_lengths),
              (override));

  MOCK_METHOD(absl::Status, RunPrefill,
              (const std::vector<InputData>& contents), (override));
  MOCK_METHOD(
      absl::StatusOr<std::unique_ptr<SessionInterface::TaskController>>,
      RunPrefillAsync,
      (const std::vector<InputData>& contents,
       absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback),
      (override));
  MOCK_METHOD(absl::StatusOr<Responses>, RunDecode, (), (override));
  MOCK_METHOD(absl::StatusOr<Responses>, RunDecode,
              (const DecodeConfig& decode_config), (override));
  MOCK_METHOD(
      absl::StatusOr<std::unique_ptr<SessionInterface::TaskController>>,
      RunDecodeAsync,
      (absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback),
      (override));
  MOCK_METHOD(
      absl::StatusOr<std::unique_ptr<SessionInterface::TaskController>>,
      RunDecodeAsync,
      (absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
       const DecodeConfig& decode_config),
      (override));
  MOCK_METHOD(absl::StatusOr<std::unique_ptr<SessionInterface>>, Clone, (),
              (override));
  MOCK_METHOD(absl::StatusOr<std::unique_ptr<SessionInterface>>, CloneAsync,
              (absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback),
              (override));
  MOCK_METHOD(absl::StatusOr<BenchmarkInfo>, GetBenchmarkInfo, (), (override));
  MOCK_METHOD(absl::StatusOr<BenchmarkInfo*>, GetMutableBenchmarkInfo, (),
              (override));
  MOCK_METHOD(void, CancelProcess, (), (override));
  MOCK_METHOD(absl::Status, WaitUntilDone, (), (override));
  MOCK_METHOD(absl::Status, SaveCheckpoint, (absl::string_view label),
              (override));
  MOCK_METHOD(absl::Status, SaveContext, (absl::string_view label), (override));
  MOCK_METHOD(absl::Status, RewindToCheckpoint, (absl::string_view label),
              (override));
  MOCK_METHOD(absl::Status, RestoreContext, (absl::string_view label),
              (override));
  MOCK_METHOD(absl::StatusOr<int>, GetCurrentStep, (), (const, override));
  MOCK_METHOD(const SessionConfig&, GetSessionConfig, (), (const, override));
};

class MockEngine : public Engine {
 public:
  MOCK_METHOD(const EngineSettings&, GetEngineSettings, (), (const, override));
  MOCK_METHOD(const Tokenizer&, GetTokenizer, (), (const, override));
  MOCK_METHOD(absl::StatusOr<AudioExecutorProperties>,
              GetAudioExecutorProperties, (), (const, override));
  MOCK_METHOD(absl::StatusOr<VisionExecutorProperties>,
              GetVisionExecutorProperties, (), (const, override));
  MOCK_METHOD(absl::StatusOr<LlmExecutorProperties>, GetLlmExecutorProperties,
              (), (const, override));
  MOCK_METHOD(absl::StatusOr<std::unique_ptr<SessionInterface>>, CreateSession,
              (const SessionConfig& session_config), (override));
  MOCK_METHOD(absl::Status, WaitUntilDone, (absl::Duration timeout),
              (override));
};

class MockTaskController : public SessionInterface::TaskController {
 public:
  MockTaskController() = default;
  ~MockTaskController() override = default;
  MOCK_METHOD(absl::Status, Cancel, (), (override));
};

// Returns `message` without the end-of-turn fields that `SendMessage` adds to
// the complete message.
Message WithoutEndOfTurnFields(Message message) {
  message.erase(std::string(kFinishReasonKey));
  message.erase(std::string(kExecutorStatsKey));
  return message;
}

absl::AnyInvocable<void(absl::StatusOr<Message>)> CreateTestMessageCallback(
    Message& expected_message, absl::Notification& done) {
  return [&expected_message, &done](absl::StatusOr<Message> message) mutable {
    // If the message is not ok, fail the test.
    if (!message.ok()) {
      FAIL() << "Message user_callback failed: " << message.status();
      return;
    }
    // If the message is null, the last callback is received.
    if (IsEndOfTurnMessage(*message)) {
      ASSERT_TRUE(expected_message["content"][0]["text"].is_string());
      std::string expected_string = expected_message["content"][0]["text"];
      // The expected string should be empty after the last callback.
      EXPECT_TRUE(expected_string.empty());
      done.Notify();
      return;
    }
    // Otherwise, this is a partial response.
    // Compare the message text content by prefix, and update the expected
    // message to the remaining text for the next user_callback.
    ASSERT_TRUE(expected_message["content"][0]["text"].is_string());
    ASSERT_TRUE((*message)["content"][0]["text"].is_string());
    std::string expected_string = expected_message["content"][0]["text"];
    std::string actual_string = (*message)["content"][0]["text"];
    EXPECT_TRUE(absl::StartsWith(expected_string, actual_string))
        << "Expected: " << expected_string << "\nActual: " << actual_string;
    expected_message["content"][0]["text"] =
        expected_string.substr(actual_string.size());
  };
}

absl::AnyInvocable<void(absl::StatusOr<Message>)>
CreateTestMultiMessageCallback(const std::vector<Message>& expected_messages,
                               absl::Notification& done) {
  return [&expected_messages, &done,
          current_index = 0](absl::StatusOr<Message> message) mutable {
    ASSERT_OK(message);

    // If the message is null, the message stream is complete.
    if (IsEndOfTurnMessage(*message)) {
      EXPECT_TRUE(current_index == expected_messages.size())
          << "Expected " << expected_messages.size()
          << " messages but only got " << current_index;
      done.Notify();
      return;
    }

    ASSERT_LT(current_index, expected_messages.size())
        << "Received more messages than expected. Expected size: "
        << expected_messages.size();
    EXPECT_THAT(*message, testing::Eq(expected_messages[current_index]));
    ++current_index;
  };
}

TEST(ConversationConfigTest, CreateDefault) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(auto config, ConversationConfig::CreateDefault(*engine));
  EXPECT_OK(Conversation::Create(*engine, config));
}

TEST(ConversationConfigTest, StressCreateDelete) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(auto config, ConversationConfig::CreateDefault(*engine));

  for (int i = 0; i < 50; ++i) {
    ASSERT_OK_AND_ASSIGN(auto conversation,
                         Conversation::Create(*engine, config));
    Message user_message = {{"role", "user"}, {"content", "Hello world!"}};
    ASSERT_OK_AND_ASSIGN(const Message message,
                         conversation->SendMessage(user_message));
    EXPECT_EQ(message["role"], "assistant");
    ASSERT_TRUE(message["content"].is_array());
    ASSERT_FALSE(message["content"].empty());
    EXPECT_EQ(message["content"][0]["type"], "text");
    EXPECT_FALSE(message["content"][0]["text"].get<std::string>().empty());
  }
}

TEST(ConversationConfigTest, CreateDefaultWithOverwritePromptTemplate) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(auto config, ConversationConfig::Builder()
                                        .SetOverwritePromptTemplate(
                                            PromptTemplate("Hello world!"))
                                        .Build(*engine));
  EXPECT_EQ(config.GetPromptTemplate().GetTemplateSource(), "Hello world!");
  EXPECT_TRUE(
      config.GetSessionConfig().GetPromptTemplates().user().prefix().empty());
}

TEST(ConversationConfigTest, CreateWithBuilder) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  auto session_config = SessionConfig::CreateDefault();
  session_config.GetMutableLlmModelType().mutable_gemma3n();

  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetPreface(JsonPreface{
              .messages = {{{"role", "system"},
                            {"content", "You are a helpful assistant."}}}})
          .Build(*engine));
  EXPECT_TRUE(std::holds_alternative<JsonPreface>(config.GetPreface()));
  EXPECT_EQ(
      std::get<JsonPreface>(config.GetPreface()).messages,
      nlohmann::ordered_json(
          {{{"role", "system"}, {"content", "You are a helpful assistant."}}}));
  EXPECT_EQ(config.GetSessionConfig().GetLlmModelType().model_type_case(),
            proto::LlmModelType::kGemma3N);
  EXPECT_TRUE(
      config.GetSessionConfig().GetPromptTemplates().user().prefix().empty());
  EXPECT_OK(Conversation::Create(*engine, config));
}

TEST(ConversationConfigTest, RejectsInvalidJsonPrefaceFields) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  // Two pairs of braces construct a JSON object instead of an array of message
  // objects.
  EXPECT_THAT(
      ConversationConfig::Builder()
          .SetPreface(JsonPreface{
              .messages = {{"role", "system"}, {"content", "Be concise."}}})
          .Build(*engine),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("JsonPreface.messages")));

  EXPECT_THAT(ConversationConfig::Builder()
                  .SetPreface(JsonPreface{
                      .messages = nlohmann::ordered_json::array({"bad"})})
                  .Build(*engine),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("JsonPreface.messages")));

  EXPECT_THAT(ConversationConfig::Builder()
                  .SetPreface(JsonPreface{
                      .tools = nlohmann::ordered_json::object({{"a", 1}})})
                  .Build(*engine),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("JsonPreface.tools")));

  EXPECT_THAT(ConversationConfig::Builder()
                  .SetPreface(JsonPreface{
                      .extra_context = nlohmann::ordered_json::array({"bad"})})
                  .Build(*engine),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("JsonPreface.extra_context")));
}

TEST(ConversationConfigTest, FilterChannelContentFromKvCache) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  ASSERT_OK_AND_ASSIGN(auto config,
                       ConversationConfig::Builder()
                           .SetFilterChannelContentFromKvCache(true)
                           .Build(*engine));
  EXPECT_TRUE(config.filter_channel_content_from_kv_cache());
  EXPECT_FALSE(config.wait_for_channel_content_refill());

  ASSERT_OK_AND_ASSIGN(auto wait_config,
                       ConversationConfig::Builder()
                           .SetFilterChannelContentFromKvCache(true)
                           .SetWaitForChannelContentRefill(true)
                           .Build(*engine));
  EXPECT_TRUE(wait_config.wait_for_channel_content_refill());
}

TEST(ConversationConfigTest, FilterChannelContentFromKvCacheInBenchmark) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  // A benchmark that prefills the given prompt as is.
  engine_settings.GetMutableBenchmarkParams().set_num_prefill_tokens(0);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  ASSERT_OK_AND_ASSIGN(auto config,
                       ConversationConfig::Builder()
                           .SetFilterChannelContentFromKvCache(true)
                           .Build(*engine));
  EXPECT_TRUE(config.filter_channel_content_from_kv_cache());
}

TEST(ConversationConfigTest,
     NoFilterChannelContentFromKvCacheInBenchmarkWithPrefillTokens) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  // A benchmark that resizes every prefill to 8 tokens.
  engine_settings.GetMutableBenchmarkParams().set_num_prefill_tokens(8);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  ASSERT_OK_AND_ASSIGN(auto config,
                       ConversationConfig::Builder()
                           .SetFilterChannelContentFromKvCache(true)
                           .Build(*engine));
  EXPECT_FALSE(config.filter_channel_content_from_kv_cache());
}

// The NPU executor rolls back more than one token, and restores its ring buffer
// KV cache from a context saved with `SaveContext` (the NPU default, see
// DefaultEnableRewindingByBackend), so channel content is filtered from the KV
// cache on NPU too.
TEST(ConversationConfigTest, FilterChannelContentFromKvCacheOnNpu) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  // An NPU engine can't be created on host, so reuse the CPU engine's settings
  // with the main backend switched to NPU behind a mock engine.
  EngineSettings npu_settings = engine->GetEngineSettings();
  ASSERT_OK(
      npu_settings.GetMutableMainExecutorSettings().SetBackend(Backend::NPU));
  testing::NiceMock<MockEngine> npu_engine;
  ON_CALL(npu_engine, GetEngineSettings())
      .WillByDefault(testing::ReturnRef(npu_settings));
  ON_CALL(npu_engine, GetTokenizer())
      .WillByDefault(testing::ReturnRef(engine->GetTokenizer()));

  ASSERT_OK_AND_ASSIGN(auto config,
                       ConversationConfig::Builder()
                           .SetFilterChannelContentFromKvCache(true)
                           .Build(npu_engine));
  EXPECT_TRUE(config.filter_channel_content_from_kv_cache());
  EXPECT_FALSE(config.enable_rewinding());
}

TEST(ConversationConfigTest, OverwritePromptTemplate) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);

  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetOverwritePromptTemplate(PromptTemplate("overwrite template"))
          .Build(*engine));

  EXPECT_EQ(config.GetPromptTemplate().GetTemplateSource(),
            "overwrite template");
}

TEST(ConversationConfigTest, DefaultEnableRewindingByBackend) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};

  auto build_for_settings = [&](const EngineSettings& settings,
                                std::optional<bool> explicit_rewinding =
                                    std::nullopt) {
    MockEngine mock_engine;
    EXPECT_CALL(mock_engine, GetEngineSettings())
        .WillRepeatedly(testing::ReturnRef(settings));
    auto builder = ConversationConfig::Builder()
                       .SetSessionConfig(session_config)
                       .SetOverwritePromptTemplate(
                           PromptTemplate(kTestJinjaPromptTemplate));
    if (explicit_rewinding.has_value()) {
      builder.SetEnableRewinding(*explicit_rewinding);
    }
    return builder.Build(mock_engine);
  };

  // CPU and GPU (LiteRT compiled model backends) default to
  // enable_rewinding = false (SaveContext / RestoreContext), while respecting
  // an explicit SetEnableRewinding(true) override.
  for (Backend backend : {Backend::CPU, Backend::GPU}) {
    ASSERT_OK_AND_ASSIGN(auto settings,
                         EngineSettings::CreateDefault(model_assets, backend));
    ASSERT_OK_AND_ASSIGN(auto default_config, build_for_settings(settings));
    EXPECT_FALSE(default_config.enable_rewinding());
    ASSERT_OK_AND_ASSIGN(auto overridden_config,
                         build_for_settings(settings, true));
    EXPECT_TRUE(overridden_config.enable_rewinding());
  }

  // GPU_ARTISAN defaults to enable_rewinding = true unless
  // use_autosized_ringbuffers is enabled.
  {
    ASSERT_OK_AND_ASSIGN(
        auto artisan_settings,
        EngineSettings::CreateDefault(model_assets, Backend::GPU_ARTISAN));
    ASSERT_OK_AND_ASSIGN(auto default_artisan_config,
                         build_for_settings(artisan_settings));
    EXPECT_TRUE(default_artisan_config.enable_rewinding());

    ASSERT_OK_AND_ASSIGN(GpuArtisanConfig gpu_artisan_config,
                         artisan_settings.GetMutableMainExecutorSettings()
                             .MutableBackendConfig<GpuArtisanConfig>());
    gpu_artisan_config.use_autosized_ringbuffers = true;
    artisan_settings.GetMutableMainExecutorSettings().SetBackendConfig(
        gpu_artisan_config);
    ASSERT_OK_AND_ASSIGN(auto ringbuffer_artisan_config,
                         build_for_settings(artisan_settings));
    EXPECT_FALSE(ringbuffer_artisan_config.enable_rewinding());
  }

  // NPU defaults to enable_rewinding = false (SaveContext / RestoreContext,
  // which save and restore the NPU executor's ring buffer KV cache), while
  // respecting an explicit SetEnableRewinding(true) override.
  {
    ASSERT_OK_AND_ASSIGN(auto npu_settings, EngineSettings::CreateDefault(
                                                model_assets, Backend::NPU));
    ASSERT_OK_AND_ASSIGN(auto default_npu_config,
                         build_for_settings(npu_settings));
    EXPECT_FALSE(default_npu_config.enable_rewinding());
    ASSERT_OK_AND_ASSIGN(auto overridden_npu_config,
                         build_for_settings(npu_settings, true));
    EXPECT_TRUE(overridden_npu_config.enable_rewinding());
  }
}

struct ConversationTestParams {
  bool enable_constrained_decoding;
  bool prefill_preface_on_init;
};

class ConversationTest : public testing::TestWithParam<ConversationTestParams> {
 public:
  static std::vector<ConversationTestParams> GetTestParams() {
    std::vector<ConversationTestParams> params;
    for (bool enable_constrained_decoding : {true, false}) {
      for (bool prefill_preface_on_init : {true, false}) {
        params.push_back(
            {enable_constrained_decoding, prefill_preface_on_init});
      }
    }
    return params;
  }

 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(
        tokenizer_,
        SentencePieceTokenizer::CreateFromFile(
            (std::filesystem::path(::testing::SrcDir()) / kTestTokenizerPath)
                .string()));
    model_assets_ = ModelAssets::Create(GetTestdataPath(kTestLlmPath));
    ASSERT_OK(model_assets_);
    engine_settings_ =
        EngineSettings::CreateDefault(*model_assets_, Backend::CPU);
    ASSERT_OK(engine_settings_);

    session_config_ = SessionConfig::CreateDefault();
    session_config_.SetStartTokenId(0);
    session_config_.GetMutableStopTokenIds().push_back({1});
    *session_config_.GetMutableLlmModelType().mutable_gemma3() = {};
  }

  std::unique_ptr<MockSession> CreateMockSession() {
    auto mock_session = std::make_unique<testing::NiceMock<MockSession>>();
    EXPECT_CALL(*mock_session, GetSessionConfig())
        .WillRepeatedly(testing::ReturnRef(session_config_));
    ON_CALL(*mock_session, WaitUntilDone())
        .WillByDefault(Return(absl::OkStatus()));
    return mock_session;
  }

  std::unique_ptr<MockEngine> CreateMockEngine(
      std::unique_ptr<MockSession> mock_session) {
    auto mock_engine = std::make_unique<MockEngine>();
    ABSL_CHECK_OK(engine_settings_);
    EXPECT_CALL(*mock_engine, GetEngineSettings())
        .WillRepeatedly(testing::ReturnRef(*engine_settings_));
    EXPECT_CALL(*mock_engine, CreateSession(testing::_))
        .WillOnce(testing::Return(std::move(mock_session)));
    EXPECT_CALL(*mock_engine, GetTokenizer())
        .WillRepeatedly(testing::ReturnRef(*tokenizer_));
    return mock_engine;
  }

  struct MockConversation {
    std::unique_ptr<MockEngine> engine;
    std::unique_ptr<Conversation> conversation;
  };

  absl::StatusOr<MockConversation> CreateMockConversation(
      std::unique_ptr<MockSession> mock_session) {
    std::unique_ptr<MockEngine> mock_engine =
        CreateMockEngine(std::move(mock_session));
    ABSL_ASSIGN_OR_RETURN(ConversationConfig conversation_config,
                          ConversationConfig::Builder()
                              .SetSessionConfig(session_config_)
                              .SetOverwritePromptTemplate(
                                  PromptTemplate(kTestJinjaPromptTemplate))
                              .Build(*mock_engine));
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Conversation> conversation,
        Conversation::Create(*mock_engine, conversation_config));
    return MockConversation{std::move(mock_engine), std::move(conversation)};
  }

  struct RefillHarness {
    std::unique_ptr<MockEngine> engine;
    std::unique_ptr<Conversation> conversation;
    int current_step = 10;
    absl::AnyInvocable<void(absl::StatusOr<Responses>)> refill_callback;
  };

  using RefillHandler = absl::AnyInvocable<
      absl::StatusOr<std::unique_ptr<Engine::Session::TaskController>>(
          int&, absl::AnyInvocable<void(absl::StatusOr<Responses>)>)>;

  absl::StatusOr<std::unique_ptr<RefillHarness>> CreateRefillHarness(
      bool wait_for_refill, RefillHandler refill_handler = nullptr) {
    auto harness = std::make_unique<RefillHarness>();
    auto mock_session = CreateMockSession();
    auto* session = mock_session.get();
    EXPECT_CALL(*session, SaveCheckpoint(testing::_))
        .WillRepeatedly(testing::Return(absl::OkStatus()));
    EXPECT_CALL(*session, RewindToCheckpoint(testing::_))
        .WillRepeatedly(testing::Return(absl::OkStatus()));
    EXPECT_CALL(*session, GetCurrentStep())
        .WillRepeatedly([harness_ptr = harness.get()]() {
          return harness_ptr->current_step;
        });
    EXPECT_CALL(*session, RunPrefillAsync(testing::_, testing::_))
        .WillOnce([](const auto&, auto callback) {
          callback(Responses(TaskState::kDone));
          auto controller = std::make_unique<MockTaskController>();
          EXPECT_CALL(*controller, Cancel())
              .WillRepeatedly(testing::Return(absl::OkStatus()));
          return controller;
        })
        .WillOnce(
            [harness_ptr = harness.get(), handler = std::move(refill_handler)](
                const auto&, auto callback) mutable
                -> absl::StatusOr<
                    std::unique_ptr<Engine::Session::TaskController>> {
              if (handler) {
                return handler(harness_ptr->current_step, std::move(callback));
              }
              harness_ptr->refill_callback = std::move(callback);
              auto controller = std::make_unique<MockTaskController>();
              EXPECT_CALL(*controller, Cancel()).Times(0);
              return controller;
            });
    EXPECT_CALL(*session, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](auto callback, const DecodeConfig&) {
          callback(Responses(TaskState::kProcessing,
                             {"<|channel>thought\nplan<channel|>Hello"}));
          callback(Responses(TaskState::kDone));
          auto controller = std::make_unique<MockTaskController>();
          EXPECT_CALL(*controller, Cancel())
              .WillRepeatedly(testing::Return(absl::OkStatus()));
          return controller;
        });
    harness->engine = CreateMockEngine(std::move(mock_session));
    ABSL_ASSIGN_OR_RETURN(
        auto config, ConversationConfig::Builder()
                         .SetSessionConfig(session_config_)
                         .SetOverwritePromptTemplate(
                             PromptTemplate(kTestJinjaPromptTemplate))
                         .SetChannels({Channel{.channel_name = "thought",
                                               .start = "<|channel>thought\n",
                                               .end = "<channel|>"}})
                         .SetFilterChannelContentFromKvCache(true)
                         .SetWaitForChannelContentRefill(wait_for_refill)
                         .SetEnableRewinding(true)
                         .Build(*harness->engine));
    ABSL_ASSIGN_OR_RETURN(harness->conversation,
                          Conversation::Create(*harness->engine, config));
    return harness;
  }

  std::unique_ptr<Tokenizer> tokenizer_;
  absl::StatusOr<ModelAssets> model_assets_;
  absl::StatusOr<EngineSettings> engine_settings_;
  SessionConfig session_config_ = SessionConfig::CreateDefault();
  bool enable_constrained_decoding_ = GetParam().enable_constrained_decoding;
  bool prefill_preface_on_init_ = GetParam().prefill_preface_on_init;
};

TEST_P(ConversationTest, SendMessage) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));
  EXPECT_THAT(conversation->GetHistory(), testing::IsEmpty());
  Message user_message = {{"role", "user"}, {"content", "Hello world!"}};
  ASSERT_OK_AND_ASSIGN(const Message message,
                       conversation->SendMessage(user_message));
  // The expected message is just some gibberish text, because the test LLM has
  // random weights.
  Message expected_message = {
      {"role", "assistant"},
      {"content",
       {{{"type", "text"},
         {"text",
          " spectrophot "
          "spectrophot<unused178><unused178><unused178><unused178>"}}}}};
  EXPECT_EQ(WithoutEndOfTurnFields(message), expected_message);
  EXPECT_THAT(conversation->GetHistory(),
              testing::ElementsAre(user_message, expected_message));
}

TEST_P(ConversationTest, CountTokens) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(50);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));

  // Empty vector returns 0 tokens.
  EXPECT_THAT(conversation->CountTokens({}), testing::status::IsOkAndHolds(0));

  Message user_message = {{"role", "user"}, {"content", "Hello"}};
  ASSERT_OK_AND_ASSIGN(int tokens, conversation->CountTokens({user_message}));
  EXPECT_GT(tokens, 0);

  // Multi-message vector returns more tokens than a single message.
  std::vector<Message> multi_messages = {
      {{"role", "user"}, {"content", "Hello"}},
      {{"role", "model"}, {"content", "Hi"}},
      {{"role", "user"}, {"content", "How are you?"}},
  };
  ASSERT_OK_AND_ASSIGN(int multi_tokens,
                       conversation->CountTokens(multi_messages));
  EXPECT_GT(multi_tokens, tokens);

  // Verify that CountTokens did not mutate the conversation or prefill the
  // session.
  ASSERT_OK_AND_ASSIGN(int current_tokens, conversation->GetTokenCount());
  EXPECT_EQ(current_tokens, 0);
  EXPECT_TRUE(conversation->GetHistory().empty());

  // Message array input (non-object Message) should fail.
  Message array_message = nlohmann::ordered_json::array({
      {{"role", "user"}, {"content", "Hello"}},
      {{"role", "model"}, {"content", "Hi"}},
      {{"role", "user"}, {"content", "How are you?"}},
  });
  EXPECT_THAT(conversation->CountTokens({array_message}),
              testing::status::StatusIs(absl::StatusCode::kInvalidArgument));

  // Multi-turn history: send first turn and count prospective next turns
  // on non-empty conversation history.
  ASSERT_OK(conversation->SendMessage(user_message).status());
  Message next_message = {{"role", "user"}, {"content", "Next question"}};
  ASSERT_OK_AND_ASSIGN(int next_tokens,
                       conversation->CountTokens({next_message}));
  EXPECT_GT(next_tokens, 0);

  ASSERT_OK_AND_ASSIGN(int next_multi_tokens,
                       conversation->CountTokens(multi_messages));
  EXPECT_GT(next_multi_tokens, next_tokens);
}

TEST_P(ConversationTest, CountTokensWithPreface) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(50);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  JsonPreface preface;
  preface.messages = {
      {{"role", "system"}, {"content", "You are a helpful assistant."}}};

  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetPreface(preface)
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));

  Message user_message = {{"role", "user"}, {"content", "Hello"}};
  ASSERT_OK_AND_ASSIGN(int tokens, conversation->CountTokens({user_message}));
  EXPECT_GT(tokens, 0);

  // When prefill_preface_on_init is enabled, the preface tokens were already
  // prefilled on init, so CountTokens only counts the user turn. When disabled,
  // CountTokens includes the preface tokens on turn 1.
  if (prefill_preface_on_init_) {
    ASSERT_OK_AND_ASSIGN(int init_tokens, conversation->GetTokenCount());
    EXPECT_GT(init_tokens, 0);
  } else {
    ASSERT_OK_AND_ASSIGN(int init_tokens, conversation->GetTokenCount());
    EXPECT_EQ(init_tokens, 0);
  }
}

TEST_P(ConversationTest, CountTokensWithImage) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  // CountTokens() does not prefill the session.
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .Times(0);
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  constexpr int kNumTokensPerImage = 256;
  EXPECT_CALL(*mock_engine, GetVisionExecutorProperties())
      .WillRepeatedly(Return(VisionExecutorProperties{.num_tokens_per_image =
                                                          kNumTokensPerImage}));

  ASSERT_OK_AND_ASSIGN(auto conversation_config,
                       ConversationConfig::Builder()
                           .SetSessionConfig(session_config_)
                           .SetOverwritePromptTemplate(PromptTemplate(
                               ReadFile(GetTestdataPath(kGemma3TemplatePath))))
                           .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message text_message = {
      {"role", "user"},
      {"content", {{{"type", "text"}, {"text", "What is this?"}}}}};
  Message image_message = {
      {"role", "user"},
      {"content",
       {{{"type", "text"}, {"text", "What is this?"}},
        {{"type", "image"}, {"path", GetTestdataPath(kTestImageFilePath)}}}}};
  ASSERT_OK_AND_ASSIGN(int text_tokens,
                       conversation->CountTokens({text_message}));
  ASSERT_OK_AND_ASSIGN(int image_tokens,
                       conversation->CountTokens({image_message}));
  // The image consumes kNumTokensPerImage tokens, plus a few tokens for the
  // delimiters around it.
  EXPECT_GE(image_tokens - text_tokens, kNumTokensPerImage);
  EXPECT_LT(image_tokens - text_tokens, kNumTokensPerImage + 16);
  EXPECT_TRUE(conversation->GetHistory().empty());

  // An invalid image fails to be counted, as it would fail to be sent.
  Message invalid_image_message = {
      {"role", "user"},
      {"content",
       {{{"type", "text"}, {"text", "What is this?"}},
        {{"type", "image"}, {"path", GetTestdataPath(kTestTokenizerPath)}}}}};
  EXPECT_THAT(conversation->CountTokens({invalid_image_message}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(ConversationTest, CountTokensWithImageInPreface) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  if (prefill_preface_on_init_) {
    EXPECT_CALL(*mock_session_ptr, RunPrefill(testing::_))
        .WillOnce(Return(absl::OkStatus()));
  } else {
    EXPECT_CALL(*mock_session_ptr, RunPrefill(testing::_)).Times(0);
  }
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .Times(0);
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  constexpr int kNumTokensPerImage = 256;
  EXPECT_CALL(*mock_engine, GetVisionExecutorProperties())
      .WillRepeatedly(Return(VisionExecutorProperties{.num_tokens_per_image =
                                                          kNumTokensPerImage}));

  JsonPreface preface;
  preface.messages = {
      {{"role", "user"},
       {"content",
        {{{"type", "image"}, {"path", GetTestdataPath(kTestImageFilePath)}},
         {{"type", "text"}, {"text", "Describe this."}}}}},
      {{"role", "assistant"}, {"content", "A test image."}}};

  ASSERT_OK_AND_ASSIGN(auto conversation_config,
                       ConversationConfig::Builder()
                           .SetSessionConfig(session_config_)
                           .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
                           .SetPreface(preface)
                           .SetOverwritePromptTemplate(PromptTemplate(
                               ReadFile(GetTestdataPath(kGemma3TemplatePath))))
                           .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message follow_up = {{"role", "user"}, {"content", "Tell me more."}};
  ASSERT_OK_AND_ASSIGN(int tokens, conversation->CountTokens({follow_up}));
  if (prefill_preface_on_init_) {
    EXPECT_LT(tokens, kNumTokensPerImage);
  } else {
    EXPECT_GE(tokens, kNumTokensPerImage);
  }
}

TEST_P(ConversationTest, FilterChannelContentRewindWithImageInPreface) {
  if (prefill_preface_on_init_) {
    GTEST_SKIP()
        << "Targets lazy preface replay (prefill_preface_on_init=false).";
  }
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Minimal template with image placeholder and an open <think> channel on the
  // generation prompt (as in reasoning chat templates), which forces checkpoint
  // saving before prefill on turn 1 so rewind must include JsonPreface media.
  constexpr absl::string_view kOpenThinkImageTemplate = R"jinja(
{%- for message in messages -%}
<start_of_turn>{{ message.role }}
{%- if message.content is string -%}
{{ message.content }}
{%- else -%}
{%- for item in message.content -%}
{%- if item.type == 'image' -%}<start_of_image>{%- elif item.type == 'text' -%}{{ item.text }}{%- endif -%}
{%- endfor -%}
{%- endif -%}
<end_of_turn>
{%- endfor -%}
{%- if add_generation_prompt -%}
<start_of_turn>model
<think>
{%- endif -%}
)jinja";

  JsonPreface preface;
  preface.messages = {
      {{"role", "user"},
       {"content",
        {{{"type", "image"}, {"path", GetTestdataPath(kTestImageFilePath)}},
         {{"type", "text"}, {"text", "What is in this image?"}}}}},
      {{"role", "assistant"}, {"content", "A test image."}}};

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(false)
          .SetPreface(preface)
          .SetOverwritePromptTemplate(PromptTemplate(kOpenThinkImageTemplate))
          .SetFilterChannelContentFromKvCache(true)
          .SetEnableRewinding(true)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<think>",
              .end = "</think>",
          }})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  {
    testing::InSequence seq;
    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));
    // Initial turn prefill includes the preface image.
    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(testing::Contains(VariantWith<InputImage>(testing::_)),
                        testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });
    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(Responses(TaskState::kProcessing,
                                  {"thinking...</think>Answer."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });
    EXPECT_CALL(*mock_session_ptr,
                RewindToCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));
    // Rewind refill must also include the preface image rather than failing
    // with "Provided less images than expected in the prompt."
    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(testing::Contains(VariantWith<InputImage>(testing::_)),
                        testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });
  }

  Message follow_up = {{"role", "user"}, {"content", "Tell me more."}};
  ASSERT_OK(conversation->SendMessage(follow_up));
}

TEST_P(ConversationTest,
       CountTokensVisualTokenBudgetExceedingEngineSettingFails) {
  ASSERT_OK(engine_settings_);
  engine_settings_->SetMaxVisionTokensPerImage(200);
  auto mock_session = CreateMockSession();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate("{{ prompt }}"))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "Hello"}};
  OptionalArgs optional_args;
  optional_args.args = Gemma4DataProcessorArguments{.visual_token_budget = 300};

  EXPECT_THAT(
      conversation->CountTokens({user_message}, optional_args),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Visual token budget (300) cannot be larger than the "
                         "engine's max vision tokens per image (200).")));
}

TEST_P(ConversationTest, GetTokenCount) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(20);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));

  ASSERT_OK_AND_ASSIGN(int initial_tokens, conversation->GetTokenCount());
  EXPECT_EQ(initial_tokens, 0);

  Message user_message = {{"role", "user"}, {"content", "Hello"}};
  ASSERT_OK(conversation->SendMessage(user_message).status());

  ASSERT_OK_AND_ASSIGN(int tokens_after, conversation->GetTokenCount());
  EXPECT_EQ(tokens_after, 20);
}

TEST_P(ConversationTest, GetTokenCountWithPreface) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(50);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  JsonPreface preface;
  preface.messages = {
      {{"role", "system"}, {"content", "You are a helpful assistant."}}};

  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetPreface(preface)
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));

  ASSERT_OK_AND_ASSIGN(int initial_tokens, conversation->GetTokenCount());
  if (prefill_preface_on_init_) {
    EXPECT_EQ(initial_tokens, 7);
  } else {
    EXPECT_EQ(initial_tokens, 0);
  }

  Message user_message = {{"role", "user"}, {"content", "Hello"}};
  ASSERT_OK(conversation->SendMessage(user_message).status());

  ASSERT_OK_AND_ASSIGN(int tokens_after, conversation->GetTokenCount());
  EXPECT_EQ(tokens_after, 50);
}

TEST_P(ConversationTest, SendMessageWhenContextIsFullFails) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(20);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));

  // The first turn decodes until the context window is full.
  Message user_message = {{"role", "user"}, {"content", "Hello"}};
  ASSERT_OK(conversation->SendMessage(user_message).status());
  ASSERT_OK_AND_ASSIGN(int tokens_after_first_turn,
                       conversation->GetTokenCount());
  ASSERT_EQ(tokens_after_first_turn, 20);
  ASSERT_THAT(conversation->GetHistory(), testing::SizeIs(2));

  // The next turn does not fit anymore. It must fail instead of returning an
  // empty response, and must not be added to the history.
  auto second_turn = conversation->SendMessage(user_message);
  EXPECT_THAT(second_turn, StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(IsContextLimitReachedError(second_turn.status()));
  ASSERT_OK_AND_ASSIGN(int tokens_after_second_turn,
                       conversation->GetTokenCount());
  EXPECT_EQ(tokens_after_second_turn, 20);
  EXPECT_THAT(conversation->GetHistory(), testing::SizeIs(2));
}

TEST_P(ConversationTest, SendMessageNotFittingInContextFails) {
  constexpr int kMaxNumTokens = 30;
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(
      kMaxNumTokens);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));

  // The first turn ends before the context window is full.
  Message user_message = {{"role", "user"}, {"content", "Hello"}};
  ASSERT_OK(
      conversation
          ->SendMessage(user_message, OptionalArgs{.max_output_tokens = 2})
          .status());
  ASSERT_OK_AND_ASSIGN(int tokens_after_first_turn,
                       conversation->GetTokenCount());
  ASSERT_LT(tokens_after_first_turn, kMaxNumTokens);
  ASSERT_THAT(conversation->GetHistory(), testing::SizeIs(2));

  // The next message fits in an empty context window, but not in the space
  // left.
  std::string long_text = "Hello";
  Message long_message = {{"role", "user"}, {"content", long_text}};
  ASSERT_OK_AND_ASSIGN(int long_message_tokens,
                       conversation->CountTokens({long_message}));
  while (tokens_after_first_turn + long_message_tokens <= kMaxNumTokens) {
    absl::StrAppend(&long_text, " Hello");
    long_message = {{"role", "user"}, {"content", long_text}};
    ASSERT_OK_AND_ASSIGN(long_message_tokens,
                         conversation->CountTokens({long_message}));
  }
  ASSERT_LT(long_message_tokens, kMaxNumTokens);

  // The message must be rejected instead of being written past the context
  // window, and must not be added to the history.
  auto second_turn = conversation->SendMessage(long_message);
  EXPECT_THAT(second_turn, StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(IsContextLimitReachedError(second_turn.status()));
  ASSERT_OK_AND_ASSIGN(int tokens_after_second_turn,
                       conversation->GetTokenCount());
  EXPECT_EQ(tokens_after_second_turn, tokens_after_first_turn);
  EXPECT_THAT(conversation->GetHistory(), testing::SizeIs(2));

  // The rejected message must not keep the next message from running.
  ASSERT_OK(
      conversation
          ->SendMessage(user_message, OptionalArgs{.max_output_tokens = 2})
          .status());
  EXPECT_THAT(conversation->GetHistory(), testing::SizeIs(4));
}

TEST_P(ConversationTest, SendMessageGemma3Template) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(20);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  std::string gemma3_prompt_template =
      ReadFile(GetTestdataPath(kGemma3TemplatePath));

  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetOverwritePromptTemplate(PromptTemplate(gemma3_prompt_template))
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));
  EXPECT_THAT(conversation->GetHistory(), testing::IsEmpty());
  Message user_message = {{"role", "user"}, {"content", "Hello world!"}};
  EXPECT_OK(conversation->SendMessage(user_message));
}

TEST_P(ConversationTest, SendSingleMessage) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // We will send a single message.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  absl::string_view expected_input_text =
      "<start_of_turn>user\n"
      "How are you?<end_of_turn>\n";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
      .WillOnce(Return(absl::OkStatus()));

  ASSERT_OK_AND_ASSIGN(const Message response,
                       conversation->SendMessage(user_message));
  testing::Mock::VerifyAndClearExpectations(mock_session_ptr);

  Message assistant_message = nlohmann::ordered_json::parse(R"({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "I am good."
      }
    ]
  })");
  EXPECT_EQ(WithoutEndOfTurnFields(response), assistant_message);
  EXPECT_THAT(conversation->GetHistory(),
              testing::ElementsAre(user_message, assistant_message));
  // The decode reported no executor stats, so the turn ends with null stats.
  EXPECT_EQ(response.value(kFinishReasonKey, ""), "stop");
  ASSERT_TRUE(response.contains(kExecutorStatsKey));
  EXPECT_TRUE(response[kExecutorStatsKey].is_null());
}

TEST_P(ConversationTest, SendMessageReturnsTheEndOfTurnFields) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ExecutorStats stats{.module_name = "LLM"};
  stats.AccumulatePlainStep(absl::Microseconds(10));
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [&stats](
              absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
              const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            Responses done(TaskState::kDone);
            done.SetExecutorStats(stats);
            user_callback(std::move(done));
            return nullptr;
          });
  EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
      .WillOnce(Return(absl::OkStatus()));
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  ASSERT_OK_AND_ASSIGN(const Message response,
                       conversation->SendMessage(user_message));
  testing::Mock::VerifyAndClearExpectations(mock_session_ptr);

  EXPECT_EQ(response[kFinishReasonKey], "stop");
  EXPECT_EQ(response[kExecutorStatsKey], ExecutorStatsToJson(stats));
  // The history keeps the complete message without the end-of-turn fields.
  EXPECT_THAT(
      conversation->GetHistory(),
      testing::ElementsAre(user_message, WithoutEndOfTurnFields(response)));
  EXPECT_FALSE(conversation->GetHistory().back().contains(kFinishReasonKey));
}

TEST_P(ConversationTest, SendMessageAsyncEndsTheTurnWithTheEndOfTurnMessage) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ExecutorStats stats{.module_name = "LLM"};
  stats.AccumulateMtpRound(/*drafted_tokens=*/3, /*accepted_tokens=*/2,
                           /*emitted_tokens=*/3, absl::Microseconds(1),
                           absl::Microseconds(2), absl::Microseconds(3));
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [&stats](
              absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
              const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            Responses done(TaskState::kMaxNumTokensReached);
            done.SetExecutorStats(stats);
            user_callback(std::move(done));
            return nullptr;
          });
  std::vector<Message> messages;
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  ASSERT_OK(conversation->SendMessageAsync(
      user_message, [&messages](absl::StatusOr<Message> message) {
        ASSERT_OK(message);
        messages.push_back(*std::move(message));
      }));

  ASSERT_THAT(messages, testing::SizeIs(2));
  EXPECT_FALSE(IsEndOfTurnMessage(messages[0]));
  EXPECT_EQ(messages[1],
            CreateEndOfTurnMessage(FinishReason::kMaxTokens, stats));
}

TEST_P(ConversationTest, SendMessageWithPrefaceAndImage) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();

  if (prefill_preface_on_init_) {
    EXPECT_CALL(*mock_session_ptr, RunPrefill(testing::_))
        .WillOnce(Return(absl::OkStatus()));
  } else {
    EXPECT_CALL(*mock_session_ptr, RunPrefill(testing::_)).Times(0);
  }

  auto mock_engine = CreateMockEngine(std::move(mock_session));

  std::string image_path = GetTestdataPath(kTestImageFilePath);

  JsonPreface preface;
  preface.messages = {{{"role", "user"},
                       {"content",
                        {{{"type", "text"}, {"text", "Hello: "}},
                         {{"type", "image"}, {"path", image_path}}}}},
                      {{"role", "assistant"}, {"content", "Hi"}}};

  std::string gemma3_prompt_template =
      ReadFile(GetTestdataPath(kGemma3TemplatePath));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(gemma3_prompt_template))
          .SetPreface(preface)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  if (prefill_preface_on_init_) {
    EXPECT_CALL(*mock_session_ptr,
                RunPrefillAsync(testing::SizeIs(1), testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });
  } else {
    EXPECT_CALL(*mock_session_ptr,
                RunPrefillAsync(testing::SizeIs(4), testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });
  }

  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
      .WillOnce(Return(absl::OkStatus()));

  ASSERT_OK_AND_ASSIGN(const Message response,
                       conversation->SendMessage(user_message));
  testing::Mock::VerifyAndClearExpectations(mock_session_ptr);
}

TEST_P(ConversationTest, SendSingleMessageWithExtraContext) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation and overwrite prompt template.
  absl::string_view prompt_template = R"jinja(
{%- if enable_thinking -%}
<start_of_turn>system
Thinking enabled.<end_of_turn>
{% else %}
<start_of_turn>system
Thinking disabled.<end_of_turn>
{%- endif -%}
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
)jinja";

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(prompt_template))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // We will send a single message.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};
  OptionalArgs optional_args;
  optional_args.extra_context = absl::flat_hash_map<std::string, std::string>{
      {"enable_thinking", "true"}};

  absl::string_view expected_input_text =
      "<start_of_turn>system\nThinking enabled.<end_of_turn>\n"
      "<start_of_turn>user\n"
      "How are you?<end_of_turn>\n";

  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(
      const Message response,
      conversation->SendMessage(user_message, std::move(optional_args)));

  Message assistant_message = nlohmann::ordered_json::parse(R"({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "I am good."
      }
    ]
  })");
  EXPECT_EQ(WithoutEndOfTurnFields(response), assistant_message);
  EXPECT_THAT(conversation->GetHistory(),
              testing::ElementsAre(user_message, assistant_message));
}

TEST_P(ConversationTest, SendSingleMessageWithEnableThinkingFromConfig) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation and overwrite prompt template.
  absl::string_view prompt_template = R"jinja(
{%- if enable_thinking -%}
<start_of_turn>system
Thinking enabled.<end_of_turn>
{% else %}
<start_of_turn>system
Thinking disabled.<end_of_turn>
{%- endif -%}
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
)jinja";

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(prompt_template))
          .SetThinkingConfig(ThinkingConfig(true, -1))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // We will send a single message.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  absl::string_view expected_input_text =
      "<start_of_turn>system\nThinking enabled.<end_of_turn>\n"
      "<start_of_turn>user\n"
      "How are you?<end_of_turn>\n";

  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(const Message response,
                       conversation->SendMessage(user_message));

  Message assistant_message = nlohmann::ordered_json::parse(R"({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "I am good."
      }
    ]
  })");
  EXPECT_EQ(WithoutEndOfTurnFields(response), assistant_message);
  EXPECT_THAT(conversation->GetHistory(),
              testing::ElementsAre(user_message, assistant_message));
}

TEST_P(ConversationTest, SendSingleMessageWithEnableThinkingOverriddenToFalse) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation and overwrite prompt template.
  absl::string_view prompt_template = R"jinja(
{%- if enable_thinking -%}
<start_of_turn>system
Thinking enabled.<end_of_turn>
{% else %}
<start_of_turn>system
Thinking disabled.<end_of_turn>
{%- endif -%}
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
)jinja";

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(prompt_template))
          .SetThinkingConfig(ThinkingConfig(true, -1))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // We will send a single message with thinking_token_budget = 0.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  absl::string_view expected_input_text =
      "<start_of_turn>system\nThinking disabled.<end_of_turn>"
      "<start_of_turn>user\n"
      "How are you?<end_of_turn>\n";

  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(
      const Message response,
      conversation->SendMessage(
          user_message, {.thinking_config = ThinkingConfig(false, -1)}));

  Message assistant_message = nlohmann::ordered_json::parse(R"({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "I am good."
      }
    ]
  })");
  EXPECT_EQ(WithoutEndOfTurnFields(response), assistant_message);
  EXPECT_THAT(conversation->GetHistory(),
              testing::ElementsAre(user_message, assistant_message));
}

TEST_P(ConversationTest,
       SendSingleMessageWithThinkingTokenBudgetOneAndLeakingTokens) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  std::vector<Channel> channels = {{.channel_name = "thought",
                                    .start = "<|thought_start|>",
                                    .end = "<|thought_end|>"}};

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetChannels(channels)
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .Times(2)
      .WillRepeatedly([](const std::vector<InputData>& contents,
                         absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                             user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });

  // Simulate model returning START + END + content when budget is 1.
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            EXPECT_EQ(decode_config.GetThinkingTokenBudget(), 1);
            user_callback(
                Responses(TaskState::kProcessing,
                          {"<|thought_start|><|thought_end|>I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(
      const Message response,
      conversation->SendMessage(user_message,
                                {.thinking_config = ThinkingConfig(true, 1)}));

  Message assistant_message = nlohmann::ordered_json::parse(R"({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "I am good."
      }
    ],
    "channels": {
      "thought": ""
    },
    "reasoning_content": ""
  })");
  EXPECT_EQ(WithoutEndOfTurnFields(response), assistant_message);
}

TEST_P(ConversationTest, SendSingleMessageWithEnableThinkingOverriddenToTrue) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation and overwrite prompt template.
  absl::string_view prompt_template = R"jinja(
{%- if enable_thinking -%}
<start_of_turn>system
Thinking enabled.<end_of_turn>
{% else %}
<start_of_turn>system
Thinking disabled.<end_of_turn>
{%- endif -%}
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
)jinja";

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(prompt_template))
          .SetThinkingConfig(ThinkingConfig(false, 0))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // We will send a single message with enable_thinking = true.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  absl::string_view expected_input_text =
      "<start_of_turn>system\nThinking enabled.<end_of_turn>\n"
      "<start_of_turn>user\n"
      "How are you?<end_of_turn>\n";

  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(
      const Message response,
      conversation->SendMessage(user_message,
                                {.thinking_config = ThinkingConfig(true, -1)}));

  Message assistant_message = nlohmann::ordered_json::parse(R"({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "I am good."
      }
    ]
  })");
  EXPECT_EQ(WithoutEndOfTurnFields(response), assistant_message);
  EXPECT_THAT(conversation->GetHistory(),
              testing::ElementsAre(user_message, assistant_message));
}

TEST_P(ConversationTest, SendSingleMessageWithEnableThinkingFromPreface) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation and overwrite prompt template.
  absl::string_view prompt_template = R"jinja(
{%- if enable_thinking -%}
<start_of_turn>system
Thinking enabled.<end_of_turn>
{% else %}
<start_of_turn>system
Thinking disabled.<end_of_turn>
{%- endif -%}
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
)jinja";

  JsonPreface preface;
  preface.extra_context["enable_thinking"] = true;

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetPreface(preface)
          .SetOverwritePromptTemplate(PromptTemplate(prompt_template))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  absl::string_view expected_input_text =
      "<start_of_turn>system\nThinking enabled.<end_of_turn>\n"
      "<start_of_turn>user\n"
      "How are you?<end_of_turn>\n";

  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(const Message response,
                       conversation->SendMessage(user_message));
}

TEST_P(ConversationTest,
       SendSingleMessageWithEnableThinkingFromPrefaceOverriddenToFalse) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation and overwrite prompt template.
  absl::string_view prompt_template = R"jinja(
{%- if enable_thinking -%}
<start_of_turn>system
Thinking enabled.<end_of_turn>
{% else %}
<start_of_turn>system
Thinking disabled.<end_of_turn>
{%- endif -%}
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
)jinja";

  JsonPreface preface;
  preface.extra_context["enable_thinking"] = true;

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetPreface(preface)
          .SetOverwritePromptTemplate(PromptTemplate(prompt_template))
          .SetThinkingConfig(ThinkingConfig(false, -1))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  absl::string_view expected_input_text =
      "<start_of_turn>system\nThinking disabled.<end_of_turn>"
      "<start_of_turn>user\n"
      "How are you?<end_of_turn>\n";

  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(const Message response,
                       conversation->SendMessage(user_message));
}

TEST_P(ConversationTest, SendSingleMessageWithExtraContextOverwritingPreface) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation and overwrite prompt template.
  absl::string_view prompt_template = R"jinja(
{%- if key1 -%}
Key1: {{ key1 + "\n"}}
{%- endif -%}
{%- if key2 -%}
Key2: {{ key2 + "\n"}}
{%- endif -%}
{%- if key3 -%}
Key3: {{ key3 + "\n"}}
{%- endif -%}
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
)jinja";

  JsonPreface preface;

  // This extra context will be set at the Conversation level.
  preface.extra_context = {{"key1", "val1"}, {"key2", "val2"}};

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetPreface(preface)
          .SetOverwritePromptTemplate(PromptTemplate(prompt_template))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // We will send a single message with extra context that overwrites key1 and
  // adds key3.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};
  OptionalArgs optional_args;
  optional_args.extra_context =
      nlohmann::ordered_json{{"key1", "val1_new"}, {"key3", "val3"}};

  // key1 should be overwritten to val1_new.
  // key2 should remain val2.
  // key3 should be added as val3.
  absl::string_view expected_input_text =
      "Key1: val1_new\n"
      "Key2: val2\n"
      "Key3: val3\n"
      "<start_of_turn>user\n"
      "How are you?<end_of_turn>\n";

  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(
      const Message response,
      conversation->SendMessage(user_message, std::move(optional_args)));

  Message assistant_message = nlohmann::ordered_json::parse(R"({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "I am good."
      }
    ]
  })");
  EXPECT_EQ(WithoutEndOfTurnFields(response), assistant_message);
}

TEST_P(ConversationTest, SendMessageWithParserErrorFailFast) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  JsonPreface preface;
  preface.tools = {{{"name", "test_tool"}}};
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetPreface(preface)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));
  Message user_message = {{"role", "user"}, {"content", "Call tool"}};
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing,
                                    {"```tool_code\ninvalid_code\n```"}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  auto response = conversation->SendMessage(user_message);
  EXPECT_FALSE(response.ok());
}

TEST_P(ConversationTest, SendMessageWithParserErrorSoftError) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  JsonPreface preface;
  preface.tools = {{{"name", "test_tool"}}};
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetPreface(preface)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetReturnErrorOnParseFailure(false)
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));
  Message user_message = {{"role", "user"}, {"content", "Call tool"}};
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing,
                                    {"```tool_code\ninvalid_code\n```"}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
      .WillOnce(Return(absl::OkStatus()));
  auto response = conversation->SendMessage(user_message);
  testing::Mock::VerifyAndClearExpectations(mock_session_ptr);
  ASSERT_OK(response);
  EXPECT_TRUE(response->contains("content"));
  EXPECT_TRUE((*response)["content"][0].contains("error"));
}

TEST_P(ConversationTest, WaitUntilDoneForwardsToSession) {
  std::unique_ptr<MockSession> mock_session = CreateMockSession();
  MockSession& session = *mock_session;
  ASSERT_OK_AND_ASSIGN(MockConversation mock_conv,
                       CreateMockConversation(std::move(mock_session)));

  EXPECT_CALL(session, WaitUntilDone()).WillOnce(Return(absl::OkStatus()));

  EXPECT_OK(mock_conv.conversation->WaitUntilDone());
  testing::Mock::VerifyAndClearExpectations(&session);
}

TEST_P(ConversationTest, WaitUntilDonePropagatesSessionError) {
  std::unique_ptr<MockSession> mock_session = CreateMockSession();
  MockSession& session = *mock_session;
  ASSERT_OK_AND_ASSIGN(MockConversation mock_conv,
                       CreateMockConversation(std::move(mock_session)));

  EXPECT_CALL(session, WaitUntilDone())
      .WillOnce(Return(absl::InternalError("session failed")));

  EXPECT_THAT(
      mock_conv.conversation->WaitUntilDone(),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("session failed")));
  testing::Mock::VerifyAndClearExpectations(&session);
}

TEST_P(ConversationTest, SendMessageArrayFails) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message array_message = nlohmann::ordered_json::array({
      {{"role", "user"}, {"content", "Hello world!"}},
      {{"role", "user"}, {"content", "How are you?"}},
  });

  EXPECT_THAT(conversation->SendMessage(array_message),
              testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(conversation->GetHistory().empty());
}

TEST_P(ConversationTest, SendSingleMessageWithChannel) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<|channel>thought\n",
              .end = "<channel|>",
          }})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // Send a single message.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  absl::string_view expected_input_text =
      "<start_of_turn>user\n"
      "How are you?<end_of_turn>\n";
  absl::string_view expected_refill_text =
      "<start_of_turn>assistant\n"
      "I am good.<end_of_turn>\n";

  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(
                Responses(TaskState::kProcessing,
                          {"<|channel>thought\nhmm<channel|>I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_refill_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });

  // Send the message.
  ASSERT_OK_AND_ASSIGN(const Message response,
                       conversation->SendMessage(user_message));

  Message assistant_message = nlohmann::ordered_json::parse(R"({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "I am good."
      }
    ],
    "channels": {
      "thought": "hmm"
    },
    "reasoning_content": "hmm"
  })");
  EXPECT_THAT(WithoutEndOfTurnFields(response), testing::Eq(assistant_message));
  EXPECT_THAT(conversation->GetHistory(),
              testing::ElementsAre(user_message, assistant_message));
}

TEST_P(ConversationTest, RenderMessageIntoString) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "Hello world!"}};

  ASSERT_OK_AND_ASSIGN(std::string rendered,
                       conversation->RenderMessageIntoString(user_message, {}));

  EXPECT_EQ(rendered, "<start_of_turn>user\nHello world!<end_of_turn>\n");
}

TEST_P(ConversationTest, RenderPrefaceIntoString) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation with Preface and Tools.
  JsonPreface preface;
  preface.messages = {
      {{"role", "system"}, {"content", "You are a helpful assistant."}}};
  preface.tools = nlohmann::ordered_json::parse(R"json(
    [
      {
        "name": "test_tool",
        "description": "This is a test tool.",
        "parameters": {
          "properties": {
            "test_param_1": {
              "type": "string",
              "description": "First parameter."
            }
          }
        }
      }
    ]
  )json");

  // We need a template that renders tools.
  constexpr absl::string_view kTestJinjaPromptTemplateWithTools = R"jinja(
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content -}}
  {%- else -%}
    {{- message.content[0].text -}}
  {%- endif -%}
  {%- if message.role == 'system' and tools -%}
{{ '\n' -}}
{% for tool in tools -%}
{{ tool }}
{%- endfor -%}
{% endif -%}
  {{ '<end_of_turn>\n' }}
{%- endfor -%}
)jinja";

  ASSERT_OK_AND_ASSIGN(auto conversation_config,
                       ConversationConfig::Builder()
                           .SetSessionConfig(session_config_)
                           .SetOverwritePromptTemplate(PromptTemplate(
                               kTestJinjaPromptTemplateWithTools))
                           .SetPreface(preface)
                           .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  ASSERT_OK_AND_ASSIGN(std::string rendered,
                       conversation->RenderPrefaceIntoString({}));

  std::string expected_tools = R"(def test_tool(
    test_param_1: str | None = None,
) -> dict:
  """This is a test tool.

  Args:
    test_param_1: First parameter.
  """
)";

  EXPECT_EQ(rendered, absl::StrCat("<start_of_turn>system\n"
                                   "You are a helpful assistant.\n",
                                   expected_tools, "<end_of_turn>\n"));
}

TEST_P(ConversationTest, SendSingleMessageWithChannelQwenThink) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<think>\n",
              .end = "\n</think>",
          }})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // Send a single message.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  absl::string_view expected_input_text =
      "<start_of_turn>user\n"
      "How are you?<end_of_turn>\n";
  absl::string_view expected_refill_text =
      "<start_of_turn>assistant\n"
      "I am good.<end_of_turn>\n";

  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing,
                                    {"<think>\nhmm\n</think>I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_refill_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });

  // Send the message.
  ASSERT_OK_AND_ASSIGN(const Message response,
                       conversation->SendMessage(user_message));

  Message assistant_message = nlohmann::ordered_json::parse(R"({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "I am good."
      }
    ],
    "channels": {
      "thought": "hmm"
    },
    "reasoning_content": "hmm"
  })");
  EXPECT_THAT(WithoutEndOfTurnFields(response), testing::Eq(assistant_message));
  EXPECT_THAT(conversation->GetHistory(),
              testing::ElementsAre(user_message, assistant_message));
}

TEST_P(ConversationTest, SendMessageWithChannelContentFiltering) {
  // Helper to get the raw text string from `InputText`.
  auto get_text = [](const InputText& it) -> std::string {
    auto status_or_view = it.GetRawTextString();
    if (!status_or_view.ok()) return "";
    return std::string(*status_or_view);
  };

  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetFilterChannelContentFromKvCache(true)
          .SetEnableRewinding(true)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<|channel>thought\n",
              .end = "<channel|>",
          }})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  {
    testing::InSequence seq;

    // Expect prefill of first user message.
    EXPECT_CALL(*mock_session_ptr,
                RunPrefillAsync(ElementsAre(VariantWith<InputText>(ResultOf(
                                    get_text, HasSubstr("How are you?")))),
                                testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // Expect checkpoint to be saved after prefilling the first user message.
    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    // Expect decode after first user message. Return response with channel
    // content.
    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(
              Responses(TaskState::kProcessing,
                        {"<|channel>thought\nhmm<channel|>I am good."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // Expect eager rewind to checkpoint and prefill of the stripped assistant
    // message before SendMessage returns.
    EXPECT_CALL(*mock_session_ptr,
                RewindToCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(
            ElementsAre(VariantWith<InputText>(ResultOf(
                get_text, AllOf(HasSubstr("I am good."), Not(HasSubstr("hmm")),
                                Not(HasSubstr("How are you?")))))),
            testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });
  }

  // Send the first user message.
  Message user_message_1 = {{"role", "user"}, {"content", "How are you?"}};
  ASSERT_OK(conversation->SendMessage(user_message_1));

  {
    testing::InSequence seq;

    // Expect prefill of the second user message.
    EXPECT_CALL(*mock_session_ptr,
                RunPrefillAsync(ElementsAre(VariantWith<InputText>(ResultOf(
                                    get_text, HasSubstr("That's great.")))),
                                testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // Expect a new checkpoint to be saved after prefilling the second user
    // message.
    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    // Expect decode after the second user message.
    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(Responses(TaskState::kProcessing, {"Thank you."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });
  }

  // Send the second user message.
  Message user_message_2 = {{"role", "user"}, {"content", "That's great."}};
  ASSERT_OK(conversation->SendMessage(user_message_2));
}

TEST_P(ConversationTest,
       SendMessageWithChannelContentFilteringAndGenerationPrompt) {
  constexpr absl::string_view kPromptTemplateWithGenerationPrompt = R"jinja(
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<start_of_turn>assistant\n' -}}
{%- endif -%}
)jinja";

  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(
              PromptTemplate(kPromptTemplateWithGenerationPrompt))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetFilterChannelContentFromKvCache(true)
          .SetEnableRewinding(true)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<|channel>thought\n",
              .end = "<channel|>",
          }})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  {
    testing::InSequence seq;

    // Expect prefill of first user message (including generation prompt).
    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(ElementsAre(VariantWith<InputText>(testing::Property(
                            &InputText::GetRawTextString,
                            "<start_of_turn>user\nHow are you?<end_of_turn>\n"
                            "<start_of_turn>assistant\n"))),
                        testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // Expect checkpoint to be saved after prefilling the first user message.
    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    // Expect decode after first user message. Return response with channel
    // content.
    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(
              Responses(TaskState::kProcessing,
                        {"<|channel>thought\nhmm<channel|>I am good."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // Expect eager rewind to checkpoint and prefill of the stripped assistant
    // message (without duplicating <start_of_turn>assistant\n) before
    // SendMessage returns.
    EXPECT_CALL(*mock_session_ptr,
                RewindToCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(
            ElementsAre(VariantWith<InputText>(testing::Property(
                &InputText::GetRawTextString, "I am good.<end_of_turn>\n"))),
            testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });
  }

  // Send the first user message.
  Message user_message_1 = {{"role", "user"}, {"content", "How are you?"}};
  ASSERT_OK(conversation->SendMessage(user_message_1));

  {
    testing::InSequence seq;

    // Expect prefill of the second user message.
    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(ElementsAre(VariantWith<InputText>(testing::Property(
                            &InputText::GetRawTextString,
                            "<start_of_turn>user\nThat's great.<end_of_turn>\n"
                            "<start_of_turn>assistant\n"))),
                        testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // Expect a new checkpoint to be saved after prefilling the second user
    // message.
    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    // Expect decode after the second user message.
    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(Responses(TaskState::kProcessing, {"Thank you."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });
  }

  // Send the second user message.
  Message user_message_2 = {{"role", "user"}, {"content", "That's great."}};
  ASSERT_OK(conversation->SendMessage(user_message_2));
}

TEST_P(ConversationTest,
       SendMessageWithChannelContentFilteringOpenChannelInPrompt) {
  constexpr absl::string_view kPromptTemplateWithOpenChannel = R"jinja(
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<start_of_turn>assistant\n<|channel>thought\n' -}}
{%- endif -%}
)jinja";

  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(
              PromptTemplate(kPromptTemplateWithOpenChannel))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetFilterChannelContentFromKvCache(true)
          .SetEnableRewinding(true)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<|channel>thought\n",
              .end = "<channel|>",
          }})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  {
    testing::InSequence seq;

    // Because the prompt template opens a channel in add_generation_prompt,
    // the checkpoint is saved before prefilling the user message after waiting
    // for any in-flight tasks.
    EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
        .WillOnce(Return(absl::OkStatus()));
    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(ElementsAre(VariantWith<InputText>(testing::Property(
                            &InputText::GetRawTextString,
                            "<start_of_turn>user\nHow are you?<end_of_turn>\n"
                            "<start_of_turn>assistant\n<|channel>thought\n"))),
                        testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(
              Responses(TaskState::kProcessing, {"hmm<channel|>I am good."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // Eagerly rewind to before the user turn and refill both the user turn and
    // the stripped assistant turn without the open channel start tag.
    EXPECT_CALL(*mock_session_ptr,
                RewindToCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(
            ElementsAre(VariantWith<InputText>(testing::Property(
                &InputText::GetRawTextString,
                "<start_of_turn>user\nHow are you?<end_of_turn>\n"
                "<start_of_turn>assistant\nI am good.<end_of_turn>\n"))),
            testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
        .WillOnce(Return(absl::OkStatus()));
  }

  Message user_message = {{"role", "user"}, {"content", "How are you?"}};
  ASSERT_OK(conversation->SendMessage(user_message));
  testing::Mock::VerifyAndClearExpectations(mock_session_ptr);
}

TEST_P(ConversationTest,
       SendMessageWithChannelContentFilteringClosedChannelInGemma4Prompt) {
  // Mirrors Gemma 4 12B/26B/31B when enable_thinking=false:
  // add_generation_prompt emits a closed empty thought channel block that is
  // omitted when re-rendering completed model turns.
  constexpr absl::string_view kGemma4ClosedChannelTemplate = R"jinja(
{%- for message in messages -%}
  {%- set role = 'model' if message.role == 'assistant' else message.role -%}
  {{- '<|turn>' + role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<turn|>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<turn|>\n' -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<|turn>model\n<|channel>thought\n<channel|>' -}}
{%- endif -%}
)jinja";

  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(
              PromptTemplate(kGemma4ClosedChannelTemplate))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetFilterChannelContentFromKvCache(true)
          .SetEnableRewinding(true)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<|channel>thought\n",
              .end = "<channel|>",
          }})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  {
    testing::InSequence seq;

    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(ElementsAre(VariantWith<InputText>(testing::Property(
                            &InputText::GetRawTextString,
                            "<|turn>user\nHow are you?<turn|>\n"
                            "<|turn>model\n<|channel>thought\n<channel|>"))),
                        testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // Checkpoint is still saved post-user-prefill (no re-prefill of user turn).
    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    // Model spontaneously emits a thought block plus a short visible reply
    // (shorter than the closed channel tag in old_string).
    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(
              Responses(TaskState::kProcessing,
                        {"<|channel>thought\ninternal<channel|>OK"}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr,
                RewindToCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    // Refill contains only the stripped assistant suffix after
    // `<|turn>model\n`.
    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(
            ElementsAre(VariantWith<InputText>(testing::Property(
                &InputText::GetRawTextString, "OK<turn|>\n"))),
            testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
        .WillOnce(Return(absl::OkStatus()));
  }

  Message user_message_1 = {{"role", "user"}, {"content", "How are you?"}};
  ASSERT_OK_AND_ASSIGN(Message response_1,
                       conversation->SendMessage(user_message_1));
  EXPECT_EQ(response_1["content"][0]["text"], "OK");
  EXPECT_EQ(response_1["channels"]["thought"], "internal");

  // Subsequent turn continues cleanly without prefix mismatch.
  {
    testing::InSequence seq;

    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(ElementsAre(VariantWith<InputText>(testing::Property(
                            &InputText::GetRawTextString,
                            "<|turn>user\nThanks<turn|>\n"
                            "<|turn>model\n<|channel>thought\n<channel|>"))),
                        testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(Responses(TaskState::kProcessing, {"You're welcome."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
        .WillOnce(Return(absl::OkStatus()));
  }

  Message user_message_2 = {{"role", "user"}, {"content", "Thanks"}};
  ASSERT_OK_AND_ASSIGN(Message response_2,
                       conversation->SendMessage(user_message_2));
  EXPECT_EQ(response_2["content"][0]["text"], "You're welcome.");
  testing::Mock::VerifyAndClearExpectations(mock_session_ptr);
}

TEST_P(ConversationTest,
       SendMessageAsyncGemma4LargeMultiTurnWithClosedThoughtPrompt) {
  // Reproduces b/600951919: fresh Gemma 4 26B/31B conversation initialized with
  // multi-turn context in JsonPreface.messages (no OpenAI `tools`, thinking
  // disabled by default so the real `models/gemma4/chat_template.jinja` appends
  // `<|channel>thought\n<channel|>` on `add_generation_prompt=true`), streaming
  // a spontaneous thought block plus visible text containing `<|tool_call>`.
  SessionConfig gemma4_session_config = SessionConfig::CreateDefault();
  gemma4_session_config.SetStartTokenId(0);
  gemma4_session_config.GetMutableStopTokenIds().push_back({1});
  auto* gemma4 =
      gemma4_session_config.GetMutableLlmModelType().mutable_gemma4();
  gemma4->set_code_fence_start("<|tool_call>");
  gemma4->set_code_fence_end("<tool_call|>");
  gemma4_session_config.SetApplyPromptTemplateInSession(false);

  auto mock_session = std::make_unique<testing::NiceMock<MockSession>>();
  MockSession* mock_session_ptr = mock_session.get();
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(gemma4_session_config));
  ON_CALL(*mock_session_ptr, WaitUntilDone())
      .WillByDefault(Return(absl::OkStatus()));
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  JsonPreface preface;
  preface.messages = nlohmann::ordered_json::array({
      {{"role", "system"},
       {"content",
        {{{"type", "text"},
          {"text",
           "Describe tool calls with "
           "<|tool_call>call:run_command{command:<|\"|>...<|\"|>}"
           "<tool_call|>."}}}}},
      {{"role", "user"},
       {"content", {{{"type", "text"}, {"text", "Check workspace."}}}}},
      {{"role", "assistant"},
       {"content", {{{"type", "text"}, {"text", "Ready to inspect."}}}}},
  });

  const std::string expected_preface_text =
      "<|turn>system\n"
      "Describe tool calls with "
      "<|tool_call>call:run_command{command:<|\"|>...<|\"|>}<tool_call|>."
      "<turn|>\n"
      "<|turn>user\nCheck workspace.<turn|>\n"
      "<|turn>model\nReady to inspect.<turn|>\n";
  const std::string expected_user_turn_text =
      "<|turn>user\nList files.<turn|>\n"
      "<|turn>model\n<|channel>thought\n<channel|>";
  const std::string expected_assistant_text =
      "I will inspect the directory.\n\n"
      "<|tool_call>call:run_command{command:<|\"|>ls<|\"|>}<tool_call|>";

  if (prefill_preface_on_init_) {
    EXPECT_CALL(*mock_session_ptr,
                RunPrefill(ElementsAre(VariantWith<InputText>(testing::Property(
                    &InputText::GetRawTextString, expected_preface_text)))))
        .WillOnce(Return(absl::OkStatus()));
  }

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(gemma4_session_config)
          .SetPreface(preface)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(PromptTemplate(
              ReadFile(GetTestdataPath(kGemma4LargeTemplatePath))))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetFilterChannelContentFromKvCache(true)
          .SetEnableRewinding(true)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<|channel>thought\n",
              .end = "<channel|>",
          }})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  {
    testing::InSequence seq;

    const std::string expected_initial_prefill =
        prefill_preface_on_init_
            ? expected_user_turn_text
            : absl::StrCat(expected_preface_text, expected_user_turn_text);
    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(ElementsAre(VariantWith<InputText>(testing::Property(
                            &InputText::GetRawTextString,
                            expected_initial_prefill))),
                        testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(Responses(TaskState::kProcessing,
                                  {"<|channel>thought\nNeed to list files."
                                   "<channel|>"}));
          user_callback(Responses(TaskState::kProcessing,
                                  {"I will inspect the directory.\n\n"}));
          user_callback(Responses(
              TaskState::kProcessing,
              {"<|tool_call>call:run_command{command:<|\"|>ls<|\"|>}"
               "<tool_call|>"}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr,
                RewindToCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    // Refill contains only the stripped assistant response, never re-prefilling
    // the context messages or user turn.
    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(ElementsAre(VariantWith<InputText>(testing::Property(
                            &InputText::GetRawTextString,
                            absl::StrCat(expected_assistant_text,
                                         "<turn|>\n")))),
                        testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });
  }

  std::string streamed_text;
  std::string streamed_thought;
  absl::Status final_status = absl::OkStatus();
  bool got_end_of_turn = false;
  absl::Notification done;

  Message user_message = {{"role", "user"}, {"content", "List files."}};
  ASSERT_OK(conversation->SendMessageAsync(
      user_message, [&](absl::StatusOr<Message> chunk) {
        if (!chunk.ok()) {
          final_status = chunk.status();
          done.Notify();
          return;
        }
        if (IsEndOfTurnMessage(*chunk)) {
          got_end_of_turn = true;
          done.Notify();
          return;
        }
        if (chunk->contains("channels") &&
            (*chunk)["channels"].contains("thought")) {
          streamed_thought +=
              (*chunk)["channels"]["thought"].get<std::string>();
        }
        if (chunk->contains("content") && (*chunk)["content"].is_array()) {
          for (const auto& item : (*chunk)["content"]) {
            if (item.contains("text")) {
              streamed_text += item["text"].get<std::string>();
            }
          }
        }
      }));

  done.WaitForNotification();
  EXPECT_OK(final_status);
  EXPECT_TRUE(got_end_of_turn);
  EXPECT_EQ(streamed_thought, "Need to list files.");
  EXPECT_EQ(streamed_text, expected_assistant_text);
  testing::Mock::VerifyAndClearExpectations(mock_session_ptr);
}

TEST_P(ConversationTest,
       SendMessageWithChannelContentFilteringClosedChannelInQwenPrompt) {
  // Mirrors Qwen 3 / Qwen 3.5 when enable_thinking=false:
  // add_generation_prompt appends `<think>\n\n</think>\n\n`, omitted on
  // completed assistant turns.
  constexpr absl::string_view kQwenClosedChannelTemplate = R"jinja(
{%- for message in messages -%}
  {{- '<|im_start|>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<|im_end|>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<|im_end|>\n' -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<|im_start|>assistant\n<think>\n\n</think>\n\n' -}}
{%- endif -%}
)jinja";

  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(
              PromptTemplate(kQwenClosedChannelTemplate))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetFilterChannelContentFromKvCache(true)
          .SetEnableRewinding(true)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<think>\n",
              .end = "\n</think>",
          }})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  {
    testing::InSequence seq;

    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(
            ElementsAre(VariantWith<InputText>(testing::Property(
                &InputText::GetRawTextString,
                "<|im_start|>user\nHi<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"))),
            testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(Responses(TaskState::kProcessing,
                                  {"<think>\nhmm\n</think>\n\nI am good."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr,
                RewindToCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    // The leading "\n\n" after `</think>` is already in the KV cache from
    // `add_generation_prompt`, so the refill does not duplicate it.
    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(
            ElementsAre(VariantWith<InputText>(testing::Property(
                &InputText::GetRawTextString, "I am good.<|im_end|>\n"))),
            testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
        .WillOnce(Return(absl::OkStatus()));
  }

  Message user_message = {{"role", "user"}, {"content", "Hi"}};
  ASSERT_OK_AND_ASSIGN(Message response,
                       conversation->SendMessage(user_message));
  EXPECT_EQ(response["content"][0]["text"], "\n\nI am good.");
  EXPECT_EQ(response["channels"]["thought"], "hmm");

  // Subsequent turn continues cleanly after the post-refill KV-cache update.
  {
    testing::InSequence seq;

    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(
            ElementsAre(VariantWith<InputText>(testing::Property(
                &InputText::GetRawTextString,
                "<|im_start|>user\nNext<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"))),
            testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(Responses(TaskState::kProcessing, {"Sure."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
        .WillOnce(Return(absl::OkStatus()));
  }

  Message user_message_2 = {{"role", "user"}, {"content", "Next"}};
  ASSERT_OK_AND_ASSIGN(Message response_2,
                       conversation->SendMessage(user_message_2));
  EXPECT_EQ(response_2["content"][0]["text"], "Sure.");
  testing::Mock::VerifyAndClearExpectations(mock_session_ptr);
}

TEST_P(ConversationTest,
       SendMessageWithChannelContentFilteringNonChannelMismatchStillFails) {
  // Even when add_generation_prompt ends with a closed channel block, extra
  // non-channel prefix text omitted on completed assistant turns must still
  // fail the prefix check.
  constexpr absl::string_view kMismatchedTemplate = R"jinja(
{%- for message in messages -%}
  {{- '<|turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<turn|>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<turn|>\n' -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<|turn>assistant\nNON_CHANNEL_PREFIX:<|channel>thought\n<channel|>' -}}
{%- endif -%}
)jinja";

  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(PromptTemplate(kMismatchedTemplate))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetFilterChannelContentFromKvCache(true)
          .SetEnableRewinding(true)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<|channel>thought\n",
              .end = "<channel|>",
          }})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
      .WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback,
                   const DecodeConfig& decode_config) {
        user_callback(
            Responses(TaskState::kProcessing,
                      {"<|channel>thought\nhmm<channel|>Hello, this is a "
                       "longer assistant response that exceeds the "
                       "generation prompt length."}));
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr,
              RewindToCheckpoint("channel_content_checkpoint"))
      .Times(testing::AtMost(1))
      .WillRepeatedly(Return(absl::OkStatus()));
  EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
      .WillRepeatedly(Return(absl::OkStatus()));

  Message user_message = {{"role", "user"}, {"content", "Hi"}};
  EXPECT_THAT(conversation->SendMessage(user_message),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("The new rendered string does not start "
                                 "with the previous rendered string.")));
  testing::Mock::VerifyAndClearExpectations(mock_session_ptr);
}

TEST_P(ConversationTest,
       SendMessageWithChannelContentFilteringPreservedChannelStillFails) {
  // Mirrors Qwen 4 with preserve_thinking=true and enable_thinking=false:
  // add_generation_prompt emits `<think></think>`, while completed assistant
  // turns re-render `<think>{{ reasoning_content }}</think>`. Refilling after
  // the post-user-prefill `<think></think>` would duplicate `<think>` blocks in
  // the KV cache, so the prefix check must still fail.
  constexpr absl::string_view kPreservedChannelTemplate = R"jinja(
{%- for message in messages -%}
  {{- '<|im_start|>' + message.role + '\n' -}}
  {%- if message.role == 'assistant' -%}
    {{- '<think>' + (message.reasoning_content | default('')) + '</think>' -}}
  {%- endif -%}
  {%- if message.content is string -%}
    {{- message.content + '<|im_end|>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<|im_end|>\n' -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<|im_start|>assistant\n<think></think>' -}}
{%- endif -%}
)jinja";

  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(PromptTemplate(kPreservedChannelTemplate))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetFilterChannelContentFromKvCache(true)
          .SetEnableRewinding(true)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<think>",
              .end = "</think>",
              .is_reasoning_channel = true,
          }})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
      .WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback,
                   const DecodeConfig& decode_config) {
        user_callback(
            Responses(TaskState::kProcessing, {"<think>hmm</think>OK"}));
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr,
              RewindToCheckpoint("channel_content_checkpoint"))
      .Times(testing::AtMost(1))
      .WillRepeatedly(Return(absl::OkStatus()));
  EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
      .WillRepeatedly(Return(absl::OkStatus()));

  Message user_message = {{"role", "user"}, {"content", "Hi"}};
  EXPECT_THAT(conversation->SendMessage(user_message),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("The new rendered string does not start "
                                 "with the previous rendered string.")));
  testing::Mock::VerifyAndClearExpectations(mock_session_ptr);
}

TEST_P(ConversationTest,
       SendMessageSkipsChannelCheckpointWhenNoChannelsConfigured) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetFilterChannelContentFromKvCache(true)
          .SetChannels({})
          .Build(*mock_engine));
  EXPECT_TRUE(conversation_config.GetChannels().empty());
  EXPECT_FALSE(conversation_config.enable_rewinding());
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  EXPECT_CALL(*mock_session_ptr, SaveCheckpoint(testing::_)).Times(0);
  EXPECT_CALL(*mock_session_ptr, SaveContext(testing::_)).Times(0);
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(ElementsAre(VariantWith<InputText>(testing::Property(
                          &InputText::GetRawTextString,
                          "<start_of_turn>user\nHow are you?<end_of_turn>\n"))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  Message user_message = {{"role", "user"}, {"content", "How are you?"}};
  ASSERT_OK(conversation->SendMessage(user_message));
}

TEST_P(ConversationTest, SendMessageWithChannelContentFilteringRewindToStart) {
  constexpr absl::string_view kPromptTemplateWithGenerationPrompt = R"jinja(
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<start_of_turn>assistant\n' -}}
{%- endif -%}
)jinja";

  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(
              PromptTemplate(kPromptTemplateWithGenerationPrompt))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetFilterChannelContentFromKvCache(true)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<|channel>thought\n",
              .end = "<channel|>",
          }})
          .Build(*mock_engine));
  EXPECT_FALSE(conversation_config.enable_rewinding());
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  {
    testing::InSequence seq;

    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(ElementsAre(VariantWith<InputText>(testing::Property(
                            &InputText::GetRawTextString,
                            "<start_of_turn>user\nHow are you?<end_of_turn>\n"
                            "<start_of_turn>assistant\n"))),
                        testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // When rewinding is disabled, the context is saved after prefilling
    // the user turn.
    EXPECT_CALL(*mock_session_ptr, SaveContext("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(
              Responses(TaskState::kProcessing,
                        {"<|channel>thought\nhmm<channel|>I am good."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // Restore the saved context and refill the stripped assistant message.
    EXPECT_CALL(*mock_session_ptr, RestoreContext("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(
            ElementsAre(VariantWith<InputText>(testing::Property(
                &InputText::GetRawTextString, "I am good.<end_of_turn>\n"))),
            testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });
  }

  Message user_message_1 = {{"role", "user"}, {"content", "How are you?"}};
  ASSERT_OK(conversation->SendMessage(user_message_1));

  {
    testing::InSequence seq;

    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(ElementsAre(VariantWith<InputText>(testing::Property(
                            &InputText::GetRawTextString,
                            "<start_of_turn>user\nThat's great.<end_of_turn>\n"
                            "<start_of_turn>assistant\n"))),
                        testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr, SaveContext("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(Responses(
              TaskState::kProcessing,
              {"<|channel>thought\nthinking again<channel|>Thank you."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // Restore the saved context and refill the stripped assistant message.
    EXPECT_CALL(*mock_session_ptr, RestoreContext("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(
            ElementsAre(VariantWith<InputText>(testing::Property(
                &InputText::GetRawTextString, "Thank you.<end_of_turn>\n"))),
            testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });
  }

  Message user_message_2 = {{"role", "user"}, {"content", "That's great."}};
  ASSERT_OK(conversation->SendMessage(user_message_2));
}

TEST_P(ConversationTest, SendMessageWithMultipleToolResponses) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(
              PromptTemplate(kTestJinjaToolsPromptTemplate))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message tool_message = nlohmann::ordered_json::parse(R"json(
    {
      "role": "tool",
      "content": [
        {
          "type": "tool_response",
          "name": "get_weather",
          "response": "sunny"
        },
        {
          "type": "tool_response",
          "name": "get_time",
          "response": "12:00"
        }
      ]
    }
  )json");

  absl::string_view expected_input_text =
      "<start_of_turn>tool\n"
      "<tool_response>\"sunny\"<end_of_turn>\n"
      "<tool_response>\"12:00\"<end_of_turn>\n";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(
                Responses(TaskState::kProcessing, {"Processed tools."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(const Message response,
                       conversation->SendMessage(tool_message));

  Message assistant_message = nlohmann::ordered_json::parse(R"({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "Processed tools."
      }
    ]
  })");
  EXPECT_EQ(WithoutEndOfTurnFields(response), assistant_message);
  EXPECT_THAT(conversation->GetHistory(),
              testing::ElementsAre(tool_message, assistant_message));
}

TEST_P(ConversationTest, RunTextScoring) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // Test sync scoring.
  auto cloned_session_sync = std::make_unique<MockSession>();
  EXPECT_CALL(*cloned_session_sync,
              RunTextScoring(testing::ElementsAre("I am good."), true))
      .WillOnce(
          testing::Return(Responses(TaskState::kProcessing, {"I am good."})));
  EXPECT_CALL(*mock_session_ptr, Clone())
      .WillOnce(testing::Return(std::move(cloned_session_sync)));

  ASSERT_OK_AND_ASSIGN(const Responses response,
                       conversation->RunTextScoring({"I am good."}));
  EXPECT_EQ(response.GetTexts()[0], "I am good.");

  // Test async scoring.
  auto cloned_session_async = std::make_unique<MockSession>();
  EXPECT_CALL(
      *cloned_session_async,
      RunTextScoringAsync(testing::ElementsAre("I am good."), testing::_, true))
      .WillOnce([](const std::vector<absl::string_view>& target_text,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
                   bool store_token_lengths) {
        callback(Responses(TaskState::kProcessing, {"I am good."}));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, CloneAsync(testing::_))
      .WillOnce(testing::Return(std::move(cloned_session_async)));

  absl::Notification done;
  std::string response_text;
  EXPECT_OK(conversation->RunTextScoringAsync(
      {"I am good."}, [&](absl::StatusOr<Responses> responses) {
        ASSERT_OK(responses);
        response_text = responses->GetTexts()[0];
        done.Notify();
      }));
  done.WaitForNotificationWithTimeout(absl::Seconds(10));
  EXPECT_EQ(response_text, "I am good.");
}

TEST_P(ConversationTest, SendMessageAsync) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));

  Message user_message = {{"role", "user"}, {"content", "Hello world!"}};
  // The expected message is just some gibberish text, because the test LLM has
  // random weights.
  Message expected_message = Message(
      {{"role", "assistant"},
       {"content",
        {{{"type", "text"},
          {"text",
           " spectrophot "
           "spectrophot<unused178><unused178><unused178><unused178>"}}}}});
  Message expected_message_for_confirm = expected_message;

  absl::Notification done;
  EXPECT_OK(conversation->SendMessageAsync(
      user_message, CreateTestMessageCallback(expected_message, done)));
  // Wait for the async message to be processed.
  EXPECT_OK(engine->WaitUntilDone(absl::Seconds(100)));
  done.WaitForNotificationWithTimeout(absl::Seconds(10));
  EXPECT_THAT(conversation->GetHistory(),
              testing::ElementsAre(user_message, expected_message_for_confirm));
}

// Regression test: clients (e.g. inference metrics trackers) call
// GetBenchmarkInfo() on the first streamed token and GetTokenCount() /
// GetBenchmarkInfo() on the completion sentinel, from inside the
// SendMessageAsync callback. Those callbacks run while the decode task is still
// registered as active in the execution manager, so these getters must never
// wait for the session to become idle or they self-deadlock.
TEST_P(ConversationTest, SendMessageAsyncGettersInsideCallbackDoNotDeadlock) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  engine_settings.GetMutableBenchmarkParams();  // Enables benchmark info.
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));

  Message user_message = {{"role", "user"}, {"content", "Hello world!"}};

  absl::Notification done;
  int num_streamed_messages = 0;
  absl::Status getter_status = absl::OkStatus();
  auto record_error = [&](const absl::Status& status) {
    if (!status.ok() && getter_status.ok()) getter_status = status;
  };
  EXPECT_OK(conversation->SendMessageAsync(
      user_message, [&](absl::StatusOr<Message> message) {
        record_error(message.status());
        if (!message.ok()) {
          done.Notify();
          return;
        }
        if (IsEndOfTurnMessage(*message)) {
          // Turn completion (`onDone`): query final diagnostics.
          record_error(conversation->GetTokenCount().status());
          record_error(conversation->GetBenchmarkInfo().status());
          done.Notify();
          return;
        }
        // Streamed token (`onNewToken`): query the prefill benchmark (TTFT).
        // Note: GetTokenCount() is intentionally not called here because it
        // acquires the executor lock held by `Tasks::Decode` on this thread.
        ++num_streamed_messages;
        record_error(conversation->GetBenchmarkInfo().status());
      }));
  // The pre-fix behavior blocked here for Engine::kDefaultTimeout (10 min).
  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(60)))
      << "SendMessageAsync callback did not complete: getters deadlocked.";
  EXPECT_OK(getter_status);
  EXPECT_GT(num_streamed_messages, 0);
  EXPECT_OK(engine->WaitUntilDone(absl::Seconds(100)));
  ASSERT_OK_AND_ASSIGN(int token_count, conversation->GetTokenCount());
  EXPECT_GT(token_count, 0);
}

TEST_P(ConversationTest, SendSingleMessageAsync) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // We will send a single message.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  absl::string_view expected_input_text =
      "<start_of_turn>user\n"
      "How are you?<end_of_turn>\n";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  Message assistant_message = Message(nlohmann::ordered_json::parse(R"({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "I am good."
      }
    ]
  })"));
  Message assistant_message_for_confirm = assistant_message;
  absl::Notification done;
  auto message_callback = CreateTestMessageCallback(assistant_message, done);
  EXPECT_OK(conversation->SendMessageAsync(user_message,
                                           std::move(message_callback)));
  done.WaitForNotificationWithTimeout(absl::Seconds(10));

  EXPECT_THAT(
      conversation->GetHistory(),
      testing::ElementsAre(user_message, assistant_message_for_confirm));
}

TEST_P(ConversationTest, SendMessageAsyncWithChannelContent) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  std::vector<Channel> custom_channels = {{"thought", "<think>", "</think>"}};
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetChannels(custom_channels)
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  absl::string_view expected_input_text =
      "<start_of_turn>user\n"
      "How are you?<end_of_turn>\n";
  absl::string_view expected_refill_text =
      "<start_of_turn>assistant\n"
      "Hello  World!<end_of_turn>\n";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });

  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing,
                                    {"Hello <think>hmm</think> World!"}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_refill_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });

  absl::Notification done;

  std::vector<Message> expected_messages = {
      Message{{"role", "assistant"},
              {"content", {{{"type", "text"}, {"text", "Hello "}}}}},
      Message{{"role", "assistant"},
              {"channels", {{"thought", "hmm"}}},
              {"reasoning_content", "hmm"}},
      Message{{"role", "assistant"},
              {"content", {{{"type", "text"}, {"text", " World!"}}}}},
  };
  auto message_callback =
      CreateTestMultiMessageCallback(expected_messages, done);
  EXPECT_OK(conversation->SendMessageAsync(user_message,
                                           std::move(message_callback)));
  done.WaitForNotificationWithTimeout(absl::Seconds(10));

  // Verify the final message in history.
  Message expected_assistant_message = nlohmann::ordered_json::parse(R"({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "Hello  World!"
      }
    ],
    "channels": {
      "thought": "hmm"
    },
    "reasoning_content": "hmm"
  })");

  EXPECT_THAT(conversation->GetHistory(),
              testing::ElementsAre(user_message, expected_assistant_message));
}

TEST_P(ConversationTest, SendSingleMessageAsyncWithExtraContext) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation and overwrite prompt template.
  absl::string_view prompt_template = R"jinja(
{%- if enable_thinking -%}
<start_of_turn>system
Thinking enabled.<end_of_turn>
{% else %}
<start_of_turn>system
Thinking disabled.<end_of_turn>
{%- endif -%}
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
)jinja";

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(prompt_template))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // We will send a single message.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};
  OptionalArgs optional_args;
  optional_args.extra_context = absl::flat_hash_map<std::string, std::string>{
      {"enable_thinking", "true"}};

  absl::string_view expected_input_text =
      "<start_of_turn>system\nThinking enabled.<end_of_turn>\n"
      "<start_of_turn>user\n"
      "How are you?<end_of_turn>\n";

  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(
                Responses(TaskState::kProcessing, {"I am good async."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  Message assistant_message = Message(nlohmann::ordered_json::parse(R"({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "I am good async."
      }
    ]
  })"));
  Message assistant_message_for_confirm = assistant_message;
  absl::Notification done;
  auto message_callback = CreateTestMessageCallback(assistant_message, done);
  EXPECT_OK(conversation->SendMessageAsync(
      user_message, std::move(message_callback), std::move(optional_args)));
  done.WaitForNotificationWithTimeout(absl::Seconds(10));

  EXPECT_THAT(
      conversation->GetHistory(),
      testing::ElementsAre(user_message, assistant_message_for_confirm));
}

TEST_P(ConversationTest, SendMessageAsyncArrayFails) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message array_message = nlohmann::ordered_json::array({
      {{"role", "user"}, {"content", "Hello world!"}},
      {{"role", "user"}, {"content", "How are you?"}},
  });

  EXPECT_THAT(conversation->SendMessageAsync(array_message,
                                             [](absl::StatusOr<Message>) {}),
              testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(conversation->GetHistory().empty());
}

TEST_P(ConversationTest, SendMessageAsyncWithChannelContentFiltering) {
  // Helper to get the raw text string from `InputText`.
  auto get_text = [](const InputText& it) -> std::string {
    auto status_or_view = it.GetRawTextString();
    if (!status_or_view.ok()) return "";
    return std::string(*status_or_view);
  };

  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation with channel content filtering enabled.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetFilterChannelContentFromKvCache(true)
          .SetEnableRewinding(true)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<|channel>thought\n",
              .end = "<channel|>",
          }})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  {
    testing::InSequence seq;

    // Expect prefill of first user message.
    EXPECT_CALL(*mock_session_ptr,
                RunPrefillAsync(ElementsAre(VariantWith<InputText>(ResultOf(
                                    get_text, HasSubstr("How are you?")))),
                                testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // Expect checkpoint to be saved after prefilling the first user message.
    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    // Expect decode after first user message.
    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(
              Responses(TaskState::kProcessing,
                        {"<|channel>thought\nhmm<channel|>I am good."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // Expect rewind to checkpoint and async prefill of the stripped assistant
    // message to be scheduled in the background without blocking turn
    // completion.
    EXPECT_CALL(*mock_session_ptr,
                RewindToCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(
            ElementsAre(VariantWith<InputText>(ResultOf(
                get_text, AllOf(HasSubstr("I am good."), Not(HasSubstr("hmm")),
                                Not(HasSubstr("How are you?")))))),
            testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          // Do not invoke user_callback(Responses(TaskState::kDone)) here,
          // verifying that SendMessageAsync still emits the completion
          // Message() sentinel immediately without waiting for the background
          // refill task to finish.
          return nullptr;
        });
  }

  // Send the first user message.
  Message user_message_1 = {{"role", "user"}, {"content", "How are you?"}};
  absl::Notification done_1;
  auto message_callback_1 = [&done_1](absl::StatusOr<Message> message) {
    if (!message.ok()) {
      done_1.Notify();
      return;
    }
    if (IsEndOfTurnMessage(*message)) {
      done_1.Notify();
    }
  };
  EXPECT_OK(conversation->SendMessageAsync(user_message_1,
                                           std::move(message_callback_1)));
  ASSERT_TRUE(done_1.WaitForNotificationWithTimeout(absl::Seconds(10)));

  {
    testing::InSequence seq;

    // Expect prefill of the second user message.
    EXPECT_CALL(*mock_session_ptr,
                RunPrefillAsync(ElementsAre(VariantWith<InputText>(ResultOf(
                                    get_text, HasSubstr("That's great.")))),
                                testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    // Expect a new checkpoint to be saved after prefilling the second user
    // message.
    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    // Expect decode after second user message.
    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(Responses(TaskState::kProcessing, {"Thank you."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });
  }

  // Send the second user message.
  Message user_message_2 = {{"role", "user"}, {"content", "That's great."}};
  absl::Notification done_2;
  auto message_callback_2 = [&done_2](absl::StatusOr<Message> message) {
    if (!message.ok()) {
      done_2.Notify();
      return;
    }
    if (IsEndOfTurnMessage(*message)) {
      done_2.Notify();
    }
  };
  EXPECT_OK(conversation->SendMessageAsync(user_message_2,
                                           std::move(message_callback_2)));
  ASSERT_TRUE(done_2.WaitForNotificationWithTimeout(absl::Seconds(10)));

  // Verify GetTokenCount and GetBenchmarkInfo query the session directly
  // without waiting for in-flight tasks (such as the background KV-cache
  // refill). Waiting here would self-deadlock when these getters are invoked
  // from inside a SendMessageAsync callback.
  {
    testing::InSequence seq;
    EXPECT_CALL(*mock_session_ptr, WaitUntilDone()).Times(0);
    EXPECT_CALL(*mock_session_ptr, GetCurrentStep()).WillOnce(Return(42));
    EXPECT_CALL(*mock_session_ptr, GetBenchmarkInfo())
        .WillOnce(Return(BenchmarkInfo(proto::BenchmarkParams())));
  }
  ASSERT_OK_AND_ASSIGN(int token_count, conversation->GetTokenCount());
  EXPECT_EQ(token_count, 42);
  EXPECT_OK(conversation->GetBenchmarkInfo());
  testing::Mock::VerifyAndClearExpectations(mock_session_ptr);
}

// Verifies that if scheduling the post-decode KV-cache refill task fails
// synchronously during channel content filtering, SendMessageAsync reports the
// error status to the user callback and suppresses the trailing null
// completion sentinel.
TEST_P(ConversationTest,
       SendMessageAsyncWithChannelContentFilteringRefillError) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetFilterChannelContentFromKvCache(true)
          .SetEnableRewinding(true)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<|channel>thought\n",
              .end = "<channel|>",
          }})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  {
    testing::InSequence seq;

    EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
        .WillOnce([](const std::vector<InputData>& contents,
                     absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback) {
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr, SaveCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
        .WillOnce([](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                         user_callback,
                     const DecodeConfig& decode_config) {
          user_callback(
              Responses(TaskState::kProcessing,
                        {"<|channel>thought\nhmm<channel|>I am good."}));
          user_callback(Responses(TaskState::kDone));
          return nullptr;
        });

    EXPECT_CALL(*mock_session_ptr,
                RewindToCheckpoint("channel_content_checkpoint"))
        .WillOnce(Return(absl::OkStatus()));

    // Simulate synchronous failure when scheduling the background refill task.
    EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
        .WillOnce(Return(absl::InternalError("Refill queue failed")));
  }

  Message user_message = {{"role", "user"}, {"content", "How are you?"}};
  absl::Status received_error;
  bool received_null_completion = false;
  auto message_callback = [&](absl::StatusOr<Message> message) {
    if (!message.ok()) {
      received_error = message.status();
      return;
    }
    if (IsEndOfTurnMessage(*message)) {
      received_null_completion = true;
    }
  };
  EXPECT_OK(conversation->SendMessageAsync(user_message,
                                           std::move(message_callback)));
  EXPECT_THAT(received_error,
              StatusIs(absl::StatusCode::kInternal, "Refill queue failed"));
  EXPECT_FALSE(received_null_completion);
}

TEST_P(ConversationTest, SendMessageAsyncWithMultipleToolResponses) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(
              PromptTemplate(kTestJinjaToolsPromptTemplate))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message tool_message = nlohmann::ordered_json::parse(R"json(
    {
      "role": "tool",
      "content": [
        {
          "type": "tool_response",
          "name": "get_weather",
          "response": "sunny"
        },
        {
          "type": "tool_response",
          "name": "get_time",
          "response": "12:00"
        }
      ]
    }
  )json");

  absl::string_view expected_input_text =
      "<start_of_turn>tool\n"
      "<tool_response>\"sunny\"<end_of_turn>\n"
      "<tool_response>\"12:00\"<end_of_turn>\n";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_input_text))),
                      testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(
                Responses(TaskState::kProcessing, {"Processed tools."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  Message assistant_message = Message(nlohmann::ordered_json::parse(R"json({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "Processed tools."
      }
    ]
  })json"));
  Message assistant_message_for_confirm = assistant_message;
  absl::Notification done;
  auto message_callback = CreateTestMessageCallback(assistant_message, done);
  EXPECT_OK(conversation->SendMessageAsync(tool_message,
                                           std::move(message_callback)));
  done.WaitForNotificationWithTimeout(absl::Seconds(10));

  EXPECT_THAT(
      conversation->GetHistory(),
      testing::ElementsAre(tool_message, assistant_message_for_confirm));
}

TEST_P(ConversationTest, SendMessageWithPreface) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(15);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetPreface(JsonPreface{
              .messages = {{{"role", "system"},
                            {"content", "You are a helpful assistant."}}}})
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));
  ASSERT_OK_AND_ASSIGN(const Message message,
                       conversation->SendMessage(Message{
                           {"role", "user"}, {"content", "Hello world!"}}));
  // The expected message is just some gibberish text, because the test LLM has
  // random weights.
  Message expected_message = {
      {"role", "assistant"},
      {"content",
       {{{"type", "text"},
         {"text",
          "debugElementdebugElementdebugElementdebugElementdebugElement"}}}}};
  EXPECT_EQ(WithoutEndOfTurnFields(message), expected_message);
}

TEST_P(ConversationTest, GetBenchmarkInfo) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  proto::BenchmarkParams benchmark_params;
  engine_settings.GetMutableBenchmarkParams() = benchmark_params;
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetPreface(JsonPreface{
              .messages = {{{"role", "system"},
                            {"content", "You are a helpful assistant."}}}})
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));
  ASSERT_OK_AND_ASSIGN(
      const Message message_1,
      conversation->SendMessage(
          Message{{"role", "user"}, {"content", "Hello world!"}},
          {.max_output_tokens = 8}));
  ASSERT_OK_AND_ASSIGN(const BenchmarkInfo benchmark_info_1,
                       conversation->GetBenchmarkInfo());
  EXPECT_EQ(benchmark_info_1.GetTotalPrefillTurns(),
            prefill_preface_on_init_ ? 2 : 1);

  ASSERT_OK_AND_ASSIGN(
      const Message message_2,
      conversation->SendMessage(
          Message{{"role", "user"}, {"content", "Hello world!"}},
          {.max_output_tokens = 8}));
  ASSERT_OK_AND_ASSIGN(const BenchmarkInfo benchmark_info_2,
                       conversation->GetBenchmarkInfo());
  EXPECT_EQ(benchmark_info_2.GetTotalPrefillTurns(),
            prefill_preface_on_init_ ? 3 : 2);
}

TEST_P(ConversationTest, GetBenchmarkInfoWithChannelContent) {
  // The prompt ends with an open channel, so that the whole reply is channel
  // content.
  constexpr absl::string_view kPromptTemplateWithOpenChannel = R"jinja(
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content -}}
  {%- else -%}
    {%- for item in message.content -%}
      {{- item.text -}}
    {%- endfor -%}
  {%- endif -%}
  {{- '<end_of_turn>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<start_of_turn>assistant\n<|channel>thought\n' -}}
{%- endif -%}
)jinja";

  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(32);
  proto::BenchmarkParams& benchmark_params =
      engine_settings.GetMutableBenchmarkParams();
  benchmark_params.set_num_prefill_tokens(8);
  benchmark_params.set_num_decode_tokens(4);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(
              PromptTemplate(kPromptTemplateWithOpenChannel))
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .SetFilterChannelContentFromKvCache(true)
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<|channel>thought\n",
              .end = "<channel|>",
          }})
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));
  ASSERT_OK_AND_ASSIGN(const Message message,
                       conversation->SendMessage(Message{
                           {"role", "user"}, {"content", "Hello world!"}}));
  EXPECT_TRUE(message.contains("channels"));

  // The prompt is the only prefill turn: the reply isn't prefilled again
  // without its channel content, which would be resized to 8 tokens too.
  ASSERT_OK_AND_ASSIGN(const BenchmarkInfo benchmark_info,
                       conversation->GetBenchmarkInfo());
  ASSERT_EQ(benchmark_info.GetTotalPrefillTurns(), 1);
  ASSERT_OK_AND_ASSIGN(const BenchmarkTurnData prefill_turn,
                       benchmark_info.GetPrefillTurn(0));
  EXPECT_EQ(prefill_turn.num_tokens, 8);
  ASSERT_EQ(benchmark_info.GetTotalDecodeTurns(), 1);
  ASSERT_OK_AND_ASSIGN(const BenchmarkTurnData decode_turn,
                       benchmark_info.GetDecodeTurn(0));
  EXPECT_EQ(decode_turn.num_tokens, 4);
}

TEST(ConversationBenchmarkTest,
     GetBenchmarkInfoDoesNotResizeClosingPrefillOfAppendedTurn) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(128);
  proto::BenchmarkParams& benchmark_params =
      engine_settings.GetMutableBenchmarkParams();
  benchmark_params.set_num_prefill_tokens(8);
  benchmark_params.set_num_decode_tokens(4);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  SessionConfig session_config = SessionConfig::CreateDefault();
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};
  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(
              ReadFile(GetTestdataPath(kGemma3ToolsMultiPrefillTemplatePath))))
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));

  // Append two chunks, then close the turn with an empty message to decode.
  ASSERT_OK_AND_ASSIGN(
      const Message first_chunk_response,
      conversation->SendMessage(
          Message{{"role", "user"}, {"content", "Hello world!"}},
          {.has_pending_message = true}));
  EXPECT_EQ(first_chunk_response,
            CreateEndOfTurnMessage(FinishReason::kAppended, std::nullopt));
  ASSERT_OK_AND_ASSIGN(
      const Message second_chunk_response,
      conversation->SendMessage(
          Message{{"role", "user"}, {"content", " This is a long message."}},
          {.has_pending_message = true}));
  EXPECT_EQ(second_chunk_response,
            CreateEndOfTurnMessage(FinishReason::kAppended, std::nullopt));
  ASSERT_OK_AND_ASSIGN(
      const Message closing_response,
      conversation->SendMessage(Message{{"role", "user"}, {"content", ""}},
                                {.has_pending_message = false}));
  ASSERT_TRUE(closing_response.is_object());
  EXPECT_EQ(closing_response.value("role", ""), "assistant");

  // Each appended chunk is resized to 8 tokens, while the closing prefill only
  // holds the closing prompt template tokens.
  ASSERT_OK_AND_ASSIGN(
      const std::vector<int> closing_token_ids,
      engine->GetTokenizer().TextToTokenIds(
          "<end_of_turn>\n<start_of_turn>model\n"));
  ASSERT_OK_AND_ASSIGN(const BenchmarkInfo benchmark_info,
                       conversation->GetBenchmarkInfo());
  ASSERT_EQ(benchmark_info.GetTotalPrefillTurns(), 3);
  for (int turn = 0; turn < 2; ++turn) {
    ASSERT_OK_AND_ASSIGN(const BenchmarkTurnData prefill_turn,
                         benchmark_info.GetPrefillTurn(turn));
    EXPECT_EQ(prefill_turn.num_tokens, 8);
  }
  ASSERT_OK_AND_ASSIGN(const BenchmarkTurnData closing_prefill_turn,
                       benchmark_info.GetPrefillTurn(2));
  EXPECT_EQ(closing_prefill_turn.num_tokens, closing_token_ids.size());
  ASSERT_EQ(benchmark_info.GetTotalDecodeTurns(), 1);
  ASSERT_OK_AND_ASSIGN(const BenchmarkTurnData decode_turn,
                       benchmark_info.GetDecodeTurn(0));
  EXPECT_EQ(decode_turn.num_tokens, 4);
}

TEST(ConversationBenchmarkTest,
     ClosingAppendedTurnWithNonStringContentItemTypeDoesNotCrash) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(128);
  proto::BenchmarkParams& benchmark_params =
      engine_settings.GetMutableBenchmarkParams();
  benchmark_params.set_num_prefill_tokens(8);
  benchmark_params.set_num_decode_tokens(4);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));

  SessionConfig session_config = SessionConfig::CreateDefault();
  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwriteProcessorConfig(GenericDataProcessorConfig())
          .SetOverwritePromptTemplate(PromptTemplate(
              ReadFile(GetTestdataPath(kGemma3ToolsMultiPrefillTemplatePath))))
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));

  ASSERT_OK_AND_ASSIGN(
      const Message first_chunk_response,
      conversation->SendMessage(
          Message{{"role", "user"}, {"content", "Hello world!"}},
          {.has_pending_message = true}));
  EXPECT_EQ(first_chunk_response,
            CreateEndOfTurnMessage(FinishReason::kAppended, std::nullopt));
  ASSERT_OK_AND_ASSIGN(
      const Message closing_response,
      conversation->SendMessage(
          Message{{"role", "user"},
                  {"content", nlohmann::ordered_json::array({{{"type", 123}}})}},
          {.has_pending_message = false}));
  ASSERT_TRUE(closing_response.is_object());
  EXPECT_EQ(closing_response.value("role", ""), "assistant");
}

TEST_P(ConversationTest, CancelGroupWithSendMessageAsync) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // We will send a single message.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  auto mock_task_controller1 = std::make_unique<MockTaskController>();
  // Expect Cancel() to be called on the first task controller when
  // CancelGroup("group1") is called.
  EXPECT_CALL(*mock_task_controller1, Cancel())
      .WillOnce(testing::Return(absl::OkStatus()));
  auto mock_task_controller2 = std::make_unique<MockTaskController>();
  // Expect Cancel() to be called on the second task controller when
  // CancelGroup("group1") is called.
  EXPECT_CALL(*mock_task_controller2, Cancel())
      .WillOnce(testing::Return(absl::OkStatus()));

  // Expect RunPrefillAsync to be called and return the first task controller.
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([&](const std::vector<InputData>& contents,
                    absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                        user_callback) {
        user_callback(Responses(TaskState::kDone));
        return std::move(mock_task_controller1);
      });
  // Expect RunDecodeAsync to be called and return the second task controller.
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [&](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
              const DecodeConfig& decode_config) {
            return std::move(mock_task_controller2);
          });

  absl::Notification done;
  absl::Status status;
  EXPECT_OK(
      conversation->SendMessageAsync(user_message,
                                     [&](absl::StatusOr<Message> message) {
                                       status = message.status();
                                       done.Notify();
                                     },
                                     {.task_group_id = "group1"}));

  conversation->CancelGroup("group1");
}

TEST_P(ConversationTest,
       WaitForChannelContentRefillDefersEndOfTurnUntilRefillDone) {
  const Message user_message = {{"role", "user"}, {"content", "Hi"}};

  // Default (false): end-of-turn fires immediately while detached refill runs.
  {
    ASSERT_OK_AND_ASSIGN(auto harness,
                         CreateRefillHarness(/*wait_for_refill=*/false));
    int end_of_turn_count = 0;
    ASSERT_OK(harness->conversation->SendMessageAsync(
        user_message,
        [&](absl::StatusOr<Message> message) {
          ASSERT_OK(message);
          if (IsEndOfTurnMessage(*message)) {
            ++end_of_turn_count;
            harness->conversation->CancelGroup("group1");
          }
        },
        {.task_group_id = "group1"}));
    EXPECT_EQ(end_of_turn_count, 1);
    ASSERT_TRUE(harness->refill_callback != nullptr);
    harness->refill_callback(Responses(TaskState::kDone));
  }

  // Wait mode (true), async refill: holds end-of-turn until refill kDone.
  {
    ASSERT_OK_AND_ASSIGN(auto harness,
                         CreateRefillHarness(/*wait_for_refill=*/true));
    int end_of_turn_count = 0;
    int token_count = -1;
    std::string finish_reason;
    ASSERT_OK(harness->conversation->SendMessageAsync(
        user_message,
        [&](absl::StatusOr<Message> message) {
          ASSERT_OK(message);
          if (IsEndOfTurnMessage(*message)) {
            ++end_of_turn_count;
            finish_reason = message->value("finish_reason", "");
            ASSERT_OK_AND_ASSIGN(token_count,
                                 harness->conversation->GetTokenCount());
          }
        },
        {.task_group_id = "group1"}));
    EXPECT_EQ(end_of_turn_count, 0);
    harness->conversation->CancelGroup("group1");
    harness->refill_callback(Responses(TaskState::kProcessing));
    EXPECT_EQ(end_of_turn_count, 0);
    harness->current_step = 17;
    harness->refill_callback(Responses(TaskState::kDone));
    harness->refill_callback(Responses(TaskState::kDone));
    EXPECT_EQ(end_of_turn_count, 1);
    EXPECT_EQ(finish_reason, "stop");
    EXPECT_EQ(token_count, 17);
  }

  // Wait mode (true), synchronous kDone inside RunPrefillAsync.
  {
    ASSERT_OK_AND_ASSIGN(
        auto harness,
        CreateRefillHarness(
            /*wait_for_refill=*/true, [](int& current_step, auto callback) {
              current_step = 17;
              callback(Responses(TaskState::kDone));
              return std::make_unique<MockTaskController>();
            }));
    int end_of_turn_count = 0;
    int token_count = -1;
    ASSERT_OK(harness->conversation->SendMessageAsync(
        user_message, [&](absl::StatusOr<Message> message) {
          ASSERT_OK(message);
          if (IsEndOfTurnMessage(*message)) {
            ++end_of_turn_count;
            ASSERT_OK_AND_ASSIGN(token_count,
                                 harness->conversation->GetTokenCount());
          }
        }));
    EXPECT_EQ(end_of_turn_count, 1);
    EXPECT_EQ(token_count, 17);
  }
}

TEST_P(ConversationTest, WaitForChannelContentRefillPropagatesRefillErrors) {
  const Message user_message = {{"role", "user"}, {"content", "Hi"}};
  const std::vector<std::pair<absl::StatusOr<Responses>, absl::StatusCode>>
      async_cases = {
          {absl::InternalError("boom"), absl::StatusCode::kInternal},
          {Responses(TaskState::kCancelled), absl::StatusCode::kCancelled},
          {Responses(TaskState::kFailed), absl::StatusCode::kInternal},
          {Responses(TaskState::kMaxNumTokensReached),
           absl::StatusCode::kResourceExhausted},
  };
  for (const auto& [event, expected_code] : async_cases) {
    ASSERT_OK_AND_ASSIGN(auto harness,
                         CreateRefillHarness(/*wait_for_refill=*/true));
    int end_of_turn_count = 0;
    absl::Status error_status;
    ASSERT_OK(harness->conversation->SendMessageAsync(
        user_message, [&](absl::StatusOr<Message> message) {
          if (!message.ok()) {
            error_status = message.status();
          } else if (IsEndOfTurnMessage(*message)) {
            ++end_of_turn_count;
          }
        }));
    harness->refill_callback(event);
    EXPECT_EQ(end_of_turn_count, 0);
    EXPECT_THAT(error_status, StatusIs(expected_code));
  }

  // Synchronous error/cancellation inside RunPrefillAsync while returning Ok.
  {
    ASSERT_OK_AND_ASSIGN(
        auto harness,
        CreateRefillHarness(
            /*wait_for_refill=*/true, [](int&, auto callback) {
              callback(Responses(TaskState::kDependentTaskCancelled));
              return std::make_unique<MockTaskController>();
            }));
    int end_of_turn_count = 0;
    absl::Status error_status;
    ASSERT_OK(harness->conversation->SendMessageAsync(
        user_message, [&](absl::StatusOr<Message> message) {
          if (!message.ok()) {
            error_status = message.status();
          } else if (IsEndOfTurnMessage(*message)) {
            ++end_of_turn_count;
          }
        }));
    EXPECT_EQ(end_of_turn_count, 0);
    EXPECT_THAT(error_status, StatusIs(absl::StatusCode::kCancelled));
  }

  // Sync RunPrefillAsync error suppresses end-of-turn; empty-input is ignored.
  for (const bool empty_input : {false, true}) {
    ASSERT_OK_AND_ASSIGN(
        auto harness,
        CreateRefillHarness(
            /*wait_for_refill=*/true,
            [empty_input](int&, auto)
                -> absl::StatusOr<
                    std::unique_ptr<Engine::Session::TaskController>> {
              return empty_input ? absl::InvalidArgumentError("Input is empty")
                                 : absl::UnavailableError("refill failed");
            }));
    int end_of_turn_count = 0;
    absl::Status error_status;
    ASSERT_OK(harness->conversation->SendMessageAsync(
        user_message, [&](absl::StatusOr<Message> message) {
          if (!message.ok()) {
            error_status = message.status();
          } else if (IsEndOfTurnMessage(*message)) {
            ++end_of_turn_count;
          }
        }));
    EXPECT_EQ(end_of_turn_count, empty_input ? 1 : 0);
    EXPECT_THAT(error_status,
                StatusIs(empty_input ? absl::StatusCode::kOk
                                     : absl::StatusCode::kUnavailable));
  }
}

TEST_P(ConversationTest, CancelProcessDuringSendMessageAsync) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  absl::Notification done;
  absl::Status status;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> stored_callback;

  // Expect RunPrefillAsync to be called.
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([&](const std::vector<InputData>& contents,
                    absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                        user_callback) {
        stored_callback = std::move(user_callback);
        return nullptr;
      });

  EXPECT_OK(conversation->SendMessageAsync(
      user_message, [&](absl::StatusOr<Message> message) {
        if (!message.ok()) {
          status = message.status();
          done.Notify();
        }
      }));

  // Expect CancelProcess to be called on the mock session.
  EXPECT_CALL(*mock_session_ptr, CancelProcess()).WillOnce([&]() {
    if (stored_callback) {
      stored_callback(Responses(TaskState::kCancelled));
    }
  });

  conversation->CancelProcess();

  done.WaitForNotification();
  EXPECT_THAT(status, testing::status::StatusIs(absl::StatusCode::kCancelled));
}

// Expects every call that runs or changes `conversation` to be rejected with
// FAILED_PRECONDITION because the conversation was cancelled.
void ExpectCancelledConversationRejectsCalls(Conversation& conversation) {
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};
  EXPECT_THAT(conversation.SendMessage(user_message),
              testing::status::StatusIs(absl::StatusCode::kFailedPrecondition));
  bool callback_called = false;
  EXPECT_THAT(
      conversation.SendMessageAsync(
          user_message,
          [&](absl::StatusOr<Message> message) { callback_called = true; }),
      testing::status::StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_FALSE(callback_called);
  EXPECT_THAT(conversation.RunTextScoring({"I am good."}),
              testing::status::StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(conversation.RunTextScoringAsync(
                  {"I am good."},
                  [&](absl::StatusOr<Responses>) { callback_called = true; }),
              testing::status::StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_FALSE(callback_called);
  EXPECT_THAT(conversation.Clone(),
              testing::status::StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_P(ConversationTest, CancelProcessWhileIdleIsIgnored) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  ASSERT_OK_AND_ASSIGN(MockConversation mock_conversation,
                       CreateMockConversation(std::move(mock_session)));
  Conversation& conversation = *mock_conversation.conversation;

  // No message is in progress, so the cancel does nothing.
  EXPECT_CALL(*mock_session_ptr, CancelProcess()).Times(0);
  conversation.CancelProcess();

  // The conversation stays usable.
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> stored_callback;
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([&](const std::vector<InputData>& contents,
                    absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                        user_callback) {
        stored_callback = std::move(user_callback);
        return nullptr;
      });
  EXPECT_OK(conversation.SendMessageAsync(
      {{"role", "user"}, {"content", "How are you?"}},
      [](absl::StatusOr<Message> message) {}));
  EXPECT_TRUE(stored_callback != nullptr);
  EXPECT_THAT(conversation.GetHistory(), testing::SizeIs(1));
}

TEST_P(ConversationTest, CancelProcessDuringRefillAfterEndOfTurnInterruptsIt) {
  ASSERT_OK_AND_ASSIGN(auto harness,
                       CreateRefillHarness(/*wait_for_refill=*/false));
  int end_of_turn_count = 0;
  ASSERT_OK(harness->conversation->SendMessageAsync(
      {{"role", "user"}, {"content", "Hi"}},
      [&](absl::StatusOr<Message> message) {
        ASSERT_OK(message);
        if (IsEndOfTurnMessage(*message)) {
          ++end_of_turn_count;
        }
      }));
  // The end-of-turn message is delivered while the KV-cache refill still runs,
  // so the conversation is still running.
  ASSERT_EQ(end_of_turn_count, 1);
  ASSERT_TRUE(harness->refill_callback != nullptr);

  harness->conversation->CancelProcess();
  harness->refill_callback(Responses(TaskState::kCancelled));

  ExpectCancelledConversationRejectsCalls(*harness->conversation);
}

TEST_P(ConversationTest, CancelProcessAfterRefillIsIgnored) {
  ASSERT_OK_AND_ASSIGN(auto harness,
                       CreateRefillHarness(/*wait_for_refill=*/false));
  ASSERT_OK(harness->conversation->SendMessageAsync(
      {{"role", "user"}, {"content", "Hi"}},
      [](absl::StatusOr<Message> message) { ASSERT_OK(message); }));
  ASSERT_TRUE(harness->refill_callback != nullptr);
  harness->refill_callback(Responses(TaskState::kDone));

  // The turn and its refill are done, so the cancel does nothing.
  harness->conversation->CancelProcess();
  EXPECT_THAT(harness->conversation->GetHistory(), testing::SizeIs(2));
  // Calls are not rejected for being cancelled: scoring reaches the mock
  // session (whose Clone() has no expectation and fails with UNKNOWN).
  EXPECT_THAT(harness->conversation->RunTextScoring({"Hello"}),
              testing::status::StatusIs(absl::StatusCode::kUnknown));
}

TEST_P(ConversationTest,
       SendMessageInterruptedByCancelProcessFailsWithCancelled) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  ASSERT_OK_AND_ASSIGN(MockConversation mock_conversation,
                       CreateMockConversation(std::move(mock_session)));
  Conversation& conversation = *mock_conversation.conversation;

  absl::AnyInvocable<void(absl::StatusOr<Responses>)> stored_callback;
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([&](const std::vector<InputData>& contents,
                    absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                        user_callback) {
        stored_callback = std::move(user_callback);
        return nullptr;
      });
  // Cancel while SendMessage waits for the turn: the session ends the
  // in-flight prefill in a cancelled state.
  EXPECT_CALL(*mock_session_ptr, CancelProcess()).WillOnce([&]() {
    if (stored_callback) {
      stored_callback(Responses(TaskState::kCancelled));
    }
  });
  EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
      .WillOnce([&]() {
        conversation.CancelProcess();
        return absl::OkStatus();
      })
      .WillRepeatedly(Return(absl::OkStatus()));

  EXPECT_THAT(
      conversation.SendMessage({{"role", "user"}, {"content", "How are you?"}}),
      testing::status::StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(conversation.GetHistory(), testing::IsEmpty());

  ExpectCancelledConversationRejectsCalls(conversation);
}

TEST_P(ConversationTest,
       CallsAfterCancelProcessDuringSendMessageAsyncFailWithPrecondition) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  ASSERT_OK_AND_ASSIGN(MockConversation mock_conversation,
                       CreateMockConversation(std::move(mock_session)));
  Conversation& conversation = *mock_conversation.conversation;

  absl::AnyInvocable<void(absl::StatusOr<Responses>)> stored_callback;
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([&](const std::vector<InputData>& contents,
                    absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                        user_callback) {
        stored_callback = std::move(user_callback);
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, CancelProcess()).WillOnce([&]() {
    if (stored_callback) {
      stored_callback(Responses(TaskState::kCancelled));
    }
  });

  absl::Status status;
  absl::Notification done;
  ASSERT_OK(conversation.SendMessageAsync(
      {{"role", "user"}, {"content", "How are you?"}},
      [&](absl::StatusOr<Message> message) {
        if (!message.ok()) {
          status = message.status();
          done.Notify();
        }
      }));
  conversation.CancelProcess();
  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  // The in-flight message ends with CANCELLED; later calls are rejected.
  EXPECT_THAT(status, testing::status::StatusIs(absl::StatusCode::kCancelled));

  ExpectCancelledConversationRejectsCalls(conversation);
}

TEST_P(ConversationTest,
       CancelProcessAfterPrefillEndsInFlightMessageWithCancelled) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  ASSERT_OK_AND_ASSIGN(MockConversation mock_conversation,
                       CreateMockConversation(std::move(mock_session)));
  Conversation& conversation = *mock_conversation.conversation;

  absl::AnyInvocable<void(absl::StatusOr<Responses>)> stored_callback;
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([&](const std::vector<InputData>& contents,
                    absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                        user_callback) {
        stored_callback = std::move(user_callback);
        return nullptr;
      });
  // The prefill finished after the cancellation, so the conversation ends the
  // turn instead of starting the decode.
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .Times(0);
  EXPECT_CALL(*mock_session_ptr, CancelProcess());

  absl::Status status;
  absl::Notification done;
  ASSERT_OK(conversation.SendMessageAsync(
      {{"role", "user"}, {"content", "How are you?"}},
      [&](absl::StatusOr<Message> message) {
        if (!message.ok()) {
          status = message.status();
          done.Notify();
        }
      }));
  conversation.CancelProcess();
  ASSERT_TRUE(stored_callback != nullptr);
  stored_callback(Responses(TaskState::kDone));

  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_THAT(status, testing::status::StatusIs(absl::StatusCode::kCancelled));
}

TEST_P(ConversationTest, CancelProcessWhileSchedulingCancelsTheScheduledTask) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  ASSERT_OK_AND_ASSIGN(MockConversation mock_conversation,
                       CreateMockConversation(std::move(mock_session)));
  Conversation& conversation = *mock_conversation.conversation;

  // The cancel lands while the prefill is being scheduled, before the session
  // has a task to cancel, so the conversation cancels the scheduled task.
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> stored_callback;
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([&](const std::vector<InputData>& contents,
                    absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                        user_callback) {
        stored_callback = std::move(user_callback);
        conversation.CancelProcess();
        auto task_controller = std::make_unique<MockTaskController>();
        EXPECT_CALL(*task_controller, Cancel())
            .WillOnce(Return(absl::OkStatus()));
        return task_controller;
      });

  absl::Status status;
  absl::Notification done;
  ASSERT_OK(conversation.SendMessageAsync(
      {{"role", "user"}, {"content", "How are you?"}},
      [&](absl::StatusOr<Message> message) {
        if (!message.ok()) {
          status = message.status();
          done.Notify();
        }
      }));
  // The cancelled task ends as such.
  ASSERT_TRUE(stored_callback != nullptr);
  stored_callback(Responses(TaskState::kCancelled));
  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_THAT(status, testing::status::StatusIs(absl::StatusCode::kCancelled));
  ExpectCancelledConversationRejectsCalls(conversation);
}

TEST_P(ConversationTest,
       CancelProcessWhileSchedulingRejectedByTheSessionIsCancelled) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  ASSERT_OK_AND_ASSIGN(MockConversation mock_conversation,
                       CreateMockConversation(std::move(mock_session)));
  Conversation& conversation = *mock_conversation.conversation;

  // The cancel interrupts the turn while the session schedules the prefill,
  // and the session rejects the prefill because it was cancelled.
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce(
          [&](const std::vector<InputData>& contents,
              absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback)
              -> absl::StatusOr<
                  std::unique_ptr<Engine::Session::TaskController>> {
            conversation.CancelProcess();
            return absl::FailedPreconditionError("Session was cancelled");
          });

  EXPECT_THAT(conversation.SendMessageAsync(
                  {{"role", "user"}, {"content", "How are you?"}},
                  [](absl::StatusOr<Message> message) {}),
              testing::status::StatusIs(absl::StatusCode::kCancelled));
  // The cancelled turn is not part of the history.
  EXPECT_THAT(conversation.GetHistory(), testing::IsEmpty());
  ExpectCancelledConversationRejectsCalls(conversation);
}

TEST_P(ConversationTest, CancelGroupWithRunTextScoringAsync) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();

  auto cloned_session = std::make_unique<MockSession>();
  // Expect GetSessionConfig to be called on the cloned session.
  MockSession* cloned_session_ptr = cloned_session.get();
  EXPECT_CALL(*cloned_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config_));

  // Expect CloneAsync to be called and return the cloned session.
  EXPECT_CALL(*mock_session_ptr, CloneAsync(testing::_))
      .WillOnce(testing::Return(std::move(cloned_session)));
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer_));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  auto mock_task_controller = std::make_unique<MockTaskController>();
  // Expect Cancel() to be called on the task controller when
  // CancelGroup("group1") is called.
  EXPECT_CALL(*mock_task_controller, Cancel())
      .WillOnce(testing::Return(absl::OkStatus()));

  // Expect RunTextScoringAsync to be called on the cloned session and return
  // the task controller.
  EXPECT_CALL(
      *cloned_session_ptr,
      RunTextScoringAsync(testing::ElementsAre("I am good."), testing::_, true))
      .WillOnce(
          [&](const std::vector<absl::string_view>& target_text,
              absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback,
              bool store_token_lengths) {
            return std::move(mock_task_controller);
          });

  absl::Notification done;
  std::string response_text;
  EXPECT_OK(conversation->RunTextScoringAsync(
      {"I am good."},
      [&](absl::StatusOr<Responses> responses) {
        ASSERT_OK(responses);
        response_text = responses->GetTexts()[0];
        done.Notify();
      },
      {.task_group_id = "group1"}));

  conversation->CancelGroup("group1");
}

INSTANTIATE_TEST_SUITE_P(
    ConversationTest, ConversationTest,
    testing::ValuesIn(ConversationTest::GetTestParams()),
    [](const testing::TestParamInfo<ConversationTestParams>& info) {
      return absl::StrCat(
          info.param.enable_constrained_decoding ? "Constrained" : "Free", "_",
          info.param.prefill_preface_on_init ? "PrefillOnInit"
                                             : "NoPrefillOnInit");
    });

absl::AnyInvocable<void(absl::StatusOr<Message>)>
CreateCancelledMessageCallback(absl::Status& status, absl::Notification& done) {
  return [&status, &done](absl::StatusOr<Message> message) mutable {
    if (!message.ok()) {
      status = message.status();
      done.Notify();
      return;
    }
    if (IsEndOfTurnMessage(*message)) {
      status = absl::OkStatus();
      done.Notify();
      return;
    }
    // Wait for a short time to slow down the decoding process, so that the
    // cancellation can be triggered in the middle of decoding.
    absl::SleepFor(absl::Milliseconds(100));
  };
}

TEST(ConversationAccessHistoryTest, AccessHistory) {
  // Create a Conversation.
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(auto config, ConversationConfig::CreateDefault(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));

  // Send a message to the LLM.
  Message user_message = {{"role", "user"}, {"content", "Hello world!"}};
  Message expected_assistant_message = Message(
      {{"role", "assistant"},
       {"content",
        {{{"type", "text"},
          {"text",
           " spectrophot "
           "spectrophot<unused178><unused178><unused178><unused178>"}}}}});
  Message expected_assistant_message_for_confirm = expected_assistant_message;
  absl::Notification done;
  EXPECT_OK(conversation->SendMessageAsync(
      user_message,
      CreateTestMessageCallback(expected_assistant_message, done)));
  done.WaitForNotificationWithTimeout(absl::Seconds(10));

  // Get the history copy.
  auto history = conversation->GetHistory();
  ASSERT_THAT(history.size(), 2);
  ASSERT_THAT(history.back(),
              testing::Eq(expected_assistant_message_for_confirm));

  // Access the history with visitor function, and copy the last message.
  Message last_message;
  conversation->AccessHistory(
      [&last_message](const std::vector<Message>& history_view) {
        // Copy the last message to last_message. So we don't need to
        // copy the whole history, if we only need the last message.
        last_message = history_view.back();
      });
  EXPECT_THAT(last_message,
              testing::Eq(expected_assistant_message_for_confirm));
}

class ConversationCancellationTest : public testing::TestWithParam<bool> {
 protected:
  bool use_benchmark_info_ = GetParam();
};

TEST_P(ConversationCancellationTest, CancelProcessWithBenchmarkInfo) {
  bool use_benchmark_info = use_benchmark_info_;
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  if (use_benchmark_info) {
    proto::BenchmarkParams benchmark_params;
    engine_settings.GetMutableBenchmarkParams() = benchmark_params;
  }
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(auto config, ConversationConfig::CreateDefault(*engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*engine, config));

  absl::Status status;
  absl::Notification done_1;
  ASSERT_OK(conversation->SendMessageAsync(
      Message{{"role", "user"}, {"content", "Hello world!"}},
      CreateCancelledMessageCallback(status, done_1),
      {.max_output_tokens = 128}));
  // Wait for a short time to ensure the decoding has started.
  absl::SleepFor(absl::Milliseconds(100));
  conversation->CancelProcess();
  // Wait for the callback to be done.
  done_1.WaitForNotificationWithTimeout(absl::Seconds(10));
  EXPECT_THAT(status, testing::status::StatusIs(absl::StatusCode::kCancelled));

  // The history should be empty after cancellation.
  EXPECT_THAT(conversation->GetHistory().size(), 0);
}

INSTANTIATE_TEST_SUITE_P(ConversationCancellationTest,
                         ConversationCancellationTest, testing::Bool(),
                         testing::PrintToStringParamName());

class ConversationCloneCancellationTest : public testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(auto model_assets,
                         ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
    ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                   model_assets, Backend::CPU));
    engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
    ASSERT_OK_AND_ASSIGN(engine_,
                         EngineFactory::CreateDefault(engine_settings));
    ASSERT_OK_AND_ASSIGN(auto config,
                         ConversationConfig::CreateDefault(*engine_));
    config_.emplace(std::move(config));
  }

  // Sends a message to `conversation` and cancels it twice from the callback
  // of its first chunk. Returns the status that ends the message, after
  // checking that exactly one callback ended it.
  absl::Status SendAndCancelFromCallback(Conversation& conversation) {
    absl::Mutex mutex;
    absl::Status status;
    int final_callbacks = 0;
    bool cancelled = false;
    absl::Notification done;
    absl::Status send_status = conversation.SendMessageAsync(
        user_message_,
        [&](absl::StatusOr<Message> message) {
          absl::MutexLock lock(mutex);
          if (!message.ok() || IsEndOfTurnMessage(*message)) {
            status = message.status();
            if (final_callbacks++ == 0) {
              done.Notify();
            }
            return;
          }
          if (!cancelled) {
            cancelled = true;
            conversation.CancelProcess();
            conversation.CancelProcess();
          }
        },
        {.max_output_tokens = 128});
    if (!send_status.ok()) {
      return send_status;
    }
    EXPECT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(10)));
    EXPECT_OK(conversation.WaitUntilDone());
    absl::MutexLock lock(mutex);
    EXPECT_EQ(final_callbacks, 1);
    EXPECT_TRUE(cancelled);
    return status;
  }

  // Expects `conversation` to answer a short message.
  void ExpectWorks(Conversation& conversation) {
    EXPECT_OK(
        conversation.SendMessage(user_message_, {.max_output_tokens = 4}));
  }

  // Expects the cancelled `conversation` to reject calls that run it and to
  // keep answering calls that read its state.
  void ExpectCancelled(Conversation& conversation) {
    const size_t history_size = conversation.GetHistory().size();
    // A late cancel changes nothing.
    conversation.CancelProcess();
    ExpectCancelledConversationRejectsCalls(conversation);
    EXPECT_OK(conversation.GetTokenCount());
    EXPECT_EQ(conversation.GetHistory().size(), history_size);
    EXPECT_THAT(conversation.GetBenchmarkInfo(),
                testing::Not(testing::status::StatusIs(
                    absl::StatusCode::kFailedPrecondition)));
  }

  const Message user_message_ = {{"role", "user"}, {"content", "Hello world!"}};
  std::unique_ptr<Engine> engine_;
  std::optional<ConversationConfig> config_;
};

TEST_F(ConversationCloneCancellationTest, CancelOnCloneLeavesSourceUsable) {
  ASSERT_OK_AND_ASSIGN(auto source, Conversation::Create(*engine_, *config_));
  ExpectWorks(*source);
  ASSERT_OK_AND_ASSIGN(auto clone, source->Clone());

  EXPECT_THAT(SendAndCancelFromCallback(*clone),
              testing::status::StatusIs(absl::StatusCode::kCancelled));
  ExpectCancelled(*clone);

  // The source and a new clone of it still work.
  ExpectWorks(*source);
  ASSERT_OK_AND_ASSIGN(auto new_clone, source->Clone());
  ExpectWorks(*new_clone);
}

TEST_F(ConversationCloneCancellationTest,
       CancelOnSourceLeavesEarlierCloneUsable) {
  ASSERT_OK_AND_ASSIGN(auto source, Conversation::Create(*engine_, *config_));
  ExpectWorks(*source);
  ASSERT_OK_AND_ASSIGN(auto clone, source->Clone());

  EXPECT_THAT(SendAndCancelFromCallback(*source),
              testing::status::StatusIs(absl::StatusCode::kCancelled));
  ExpectCancelled(*source);

  // The earlier clone still works.
  ExpectWorks(*clone);
}

class MockConstraint : public Constraint {
 public:
  class MockState : public State {
   public:
    ~MockState() override = default;
  };
  MOCK_METHOD(std::unique_ptr<State>, Start, (), (const, override));
  MOCK_METHOD(bool, IsEnded, (const State& state), (const, override));
  MOCK_METHOD(int, GetVocabularySize, (), (const, override));
  MOCK_METHOD(absl::StatusOr<std::unique_ptr<State>>, ComputeNext,
              (const State& state, int token), (const, override));
  MOCK_METHOD(absl::StatusOr<std::unique_ptr<Bitmap>>, ComputeBitmap,
              (const State& state), (const, override));
};

TEST_P(ConversationTest, SendMessageWithRepetitionPenalty) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  RepetitionPenaltyConfig repetition_penalty_config(
      /*repetition_penalty=*/1.2f, /*presence_penalty=*/0.5f,
      /*frequency_penalty=*/0.2f, /*window_size=*/10);

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // Send a message.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });

  // Verify that the repetition penalty config is passed to RunDecode.
  EXPECT_CALL(
      *mock_session_ptr,
      RunDecodeAsync(
          testing::_,
          testing::Property(
              &DecodeConfig::GetRepetitionPenaltyConfig,
              testing::AllOf(
                  testing::Property(
                      &RepetitionPenaltyConfig::repetition_penalty, 1.2f),
                  testing::Property(&RepetitionPenaltyConfig::presence_penalty,
                                    0.5f),
                  testing::Property(&RepetitionPenaltyConfig::frequency_penalty,
                                    0.2f),
                  testing::Property(&RepetitionPenaltyConfig::window_size,
                                    10)))))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  // Send a message with the repetition penalty config.
  ASSERT_OK_AND_ASSIGN(
      const Message response,
      conversation->SendMessage(user_message, {.repetition_penalty_config =
                                                   repetition_penalty_config}));
}

TEST_P(ConversationTest, SendMessageWithNoRepeatNgramConfig) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  NoRepeatNgramConfig no_repeat_ngram_config(
      /*no_repeat_ngram_size=*/3, /*window_size=*/10);

  // Create Conversation with NoRepeatNgramConfig.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // Send a message.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });

  // Verify that the no repeat ngram config is passed to RunDecode.
  EXPECT_CALL(
      *mock_session_ptr,
      RunDecodeAsync(
          testing::_,
          testing::Property(
              &DecodeConfig::GetNoRepeatNgramConfig,
              testing::AllOf(
                  testing::Property(&NoRepeatNgramConfig::no_repeat_ngram_size,
                                    3),
                  testing::Property(&NoRepeatNgramConfig::window_size, 10)))))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(
      const Message response,
      conversation->SendMessage(
          user_message, {.no_repeat_ngram_config = no_repeat_ngram_config}));
}

TEST_P(ConversationTest, SendMessageWithSuppressTokens) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  SuppressTokensConfig suppress_tokens_config(/*suppress_tokens=*/{
      5678,
      9012,
  });

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // Send a message.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });

  // Verify that the suppress tokens config is passed to RunDecode.
  EXPECT_CALL(
      *mock_session_ptr,
      RunDecodeAsync(
          testing::_,
          testing::Property(&DecodeConfig::GetSuppressTokensConfig,
                            Optional(testing::Property(
                                &SuppressTokensConfig::suppress_tokens,
                                testing::UnorderedElementsAre(5678, 9012))))))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  // Send a message with the suppress tokens config.
  ASSERT_OK_AND_ASSIGN(
      const Message response,
      conversation->SendMessage(
          user_message, {.suppress_tokens_config = suppress_tokens_config}));
}

TEST_P(ConversationTest, SendMessageWithConstraint) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  // Create Conversation with ExternalConstraintConfig.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetConstraintProviderConfig(ExternalConstraintConfig())
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // Create a mock constraint.
  auto mock_constraint = std::make_unique<MockConstraint>();
  Constraint* mock_constraint_ptr = mock_constraint.get();
  ExternalConstraintArg constraint_arg;
  constraint_arg.constraint = std::move(mock_constraint);

  // Send a message with the constraint.
  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });

  // Verify that the constraint is passed to RunDecode.
  EXPECT_CALL(
      *mock_session_ptr,
      RunDecodeAsync(testing::_, testing::Property(&DecodeConfig::GetConstraint,
                                                   mock_constraint_ptr)))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(
      const Message response,
      conversation->SendMessage(
          user_message, {
                            .decoding_constraint = std::move(constraint_arg),
                        }));
}

// A preface with one tool, so that constrained decoding creates a tool call
// constraint.
JsonPreface WeatherToolPreface() {
  JsonPreface preface;
  preface.tools = nlohmann::ordered_json::parse(R"json([
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "parameters": {
          "type": "object",
          "properties": {"location": {"type": "string"}},
          "required": ["location"]
        }
      }
    }
  ])json");
  return preface;
}

// A tool choice only applies to the message it is sent with. The next message
// without one gets the default tool call constraint again.
TEST_P(ConversationTest, SendMessageWithToolChoiceOnlyAffectsThatMessage) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(
              PromptTemplate(kTestJinjaToolsPromptTemplate))
          .SetPreface(WeatherToolPreface())
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillRepeatedly([](const std::vector<InputData>& contents,
                         absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                             user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  std::vector<const Constraint*> constraints;
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillRepeatedly(
          [&constraints](
              absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
              const DecodeConfig& decode_config) {
            constraints.push_back(decode_config.GetConstraint());
            user_callback(Responses(TaskState::kProcessing, {"It is sunny."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  Message user_message = {{"role", "user"}, {"content", "How is the weather?"}};
  // Every tool call constraint implementation supports "auto".
  ASSERT_OK(conversation
                ->SendMessage(
                    user_message,
                    {.tool_choice = ToolChoice{.choice = ToolChoice::Auto{}}})
                .status());
  ASSERT_OK(conversation->SendMessage(user_message).status());

  ASSERT_THAT(constraints, testing::SizeIs(2));
  if (enable_constrained_decoding_) {
    EXPECT_NE(constraints[0], nullptr);
    EXPECT_NE(constraints[1], nullptr);
    EXPECT_NE(constraints[0], constraints[1]);
  } else {
    EXPECT_THAT(constraints, testing::Each(testing::IsNull()));
  }
}

TEST_P(ConversationTest, SendMessageWithInvalidToolChoiceFails) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(
              PromptTemplate(kTestJinjaToolsPromptTemplate))
          .SetPreface(WeatherToolPreface())
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillRepeatedly([](const std::vector<InputData>& contents,
                         absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                             user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillRepeatedly(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"It is sunny."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  Message user_message = {{"role", "user"}, {"content", "How is the weather?"}};
  // The forced function isn't one of the tools.
  absl::StatusOr<Message> response = conversation->SendMessage(
      user_message,
      {.tool_choice = ToolChoice{
           .choice = ToolChoice::ForcedFunction{.name = "unknown_function"}}});
  if (!enable_constrained_decoding_) {
    // Without constrained decoding, the tool choice isn't used.
    EXPECT_OK(response);
  } else {
    EXPECT_THAT(response, StatusIs(absl::StatusCode::kInvalidArgument,
                                   HasSubstr("unknown_function")));
  }
}

TEST_P(ConversationTest, SendMessageWithEmptyToolsSkipsToolConstraint) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  JsonPreface empty_tools_preface;
  empty_tools_preface.tools = nlohmann::ordered_json::array();
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(
              PromptTemplate(kTestJinjaToolsPromptTemplate))
          .SetPreface(std::move(empty_tools_preface))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillRepeatedly([](const std::vector<InputData>& contents,
                         absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                             user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  std::vector<const Constraint*> constraints;
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillRepeatedly(
          [&constraints](
              absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
              const DecodeConfig& decode_config) {
            constraints.push_back(decode_config.GetConstraint());
            user_callback(
                Responses(TaskState::kProcessing, {"Line 1.\nLine 2."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  Message user_message = {{"role", "user"}, {"content", "Translate.\nPlease."}};
  // Both per-message tool_choice and the default path must skip creating a
  // tool-call constraint when tools is an empty array.
  ASSERT_OK(conversation
                ->SendMessage(
                    user_message,
                    {.tool_choice = ToolChoice{.choice = ToolChoice::Auto{}}})
                .status());
  ASSERT_OK(conversation->SendMessage(user_message).status());

  ASSERT_THAT(constraints, testing::SizeIs(2));
  EXPECT_THAT(constraints, testing::Each(testing::IsNull()));
}

TEST_P(ConversationTest,
       SendMessageWithEmptyToolsStillAllowsExplicitDecodingConstraint) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  JsonPreface empty_tools_preface;
  empty_tools_preface.tools = nlohmann::ordered_json::array();
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetOverwritePromptTemplate(
              PromptTemplate(kTestJinjaToolsPromptTemplate))
          .SetPreface(std::move(empty_tools_preface))
          .SetConstraintProviderConfig(ExternalConstraintConfig())
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  auto mock_constraint = std::make_unique<MockConstraint>();
  Constraint* mock_constraint_ptr = mock_constraint.get();
  ExternalConstraintArg constraint_arg;
  constraint_arg.constraint = std::move(mock_constraint);

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(
      *mock_session_ptr,
      RunDecodeAsync(testing::_, testing::Property(&DecodeConfig::GetConstraint,
                                                   mock_constraint_ptr)))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"{\"ok\":true}"}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  Message user_message = {{"role", "user"}, {"content", "Return JSON."}};
  ASSERT_OK(conversation
                ->SendMessage(user_message,
                              {.decoding_constraint = std::move(constraint_arg)})
                .status());
}

TEST_P(ConversationTest, Clone) {
  // Set up mock Session.
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer_));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // Send a message to populate history.
  Message user_message = {{"role", "user"}, {"content", "Hello"}};
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"Hi"}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  ASSERT_OK(conversation->SendMessage(user_message));

  // Expect Session::Clone to be called.
  auto cloned_mock_session = std::make_unique<MockSession>();
  MockSession* cloned_mock_session_ptr = cloned_mock_session.get();
  EXPECT_CALL(*cloned_mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config_));
  EXPECT_CALL(*mock_session_ptr, Clone())
      .WillOnce(testing::Return(std::move(cloned_mock_session)));

  // Clone the conversation.
  ASSERT_OK_AND_ASSIGN(auto cloned_conversation, conversation->Clone());

  // Verify the history in the cloned conversation.
  auto history = cloned_conversation->GetHistory();
  EXPECT_EQ(history.size(), 2);
  EXPECT_EQ(history[0], user_message);

  // Verify that sending a message in the cloned conversation works and uses the
  // cloned session.
  Message user_message2 = {{"role", "user"}, {"content", "How are you?"}};
  EXPECT_CALL(*cloned_mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*cloned_mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK(cloned_conversation->SendMessage(user_message2));

  // Verify that the original conversation is unaffected by the new message in
  // the cloned one.
  EXPECT_EQ(conversation->GetHistory().size(), 2);
  EXPECT_EQ(cloned_conversation->GetHistory().size(), 4);
}

TEST_P(ConversationTest, CloneWithThinkingConfig) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer_));

  absl::string_view prompt_template = R"jinja(
{%- if enable_thinking -%}
<start_of_turn>system
Thinking enabled.<end_of_turn>
{% else %}
<start_of_turn>system
Thinking disabled.<end_of_turn>
{%- endif -%}
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content + '<end_of_turn>\n' -}}
  {%- else -%}
    {{- message.content[0].text + '<end_of_turn>\n' -}}
  {%- endif -%}
{%- endfor -%}
)jinja";

  std::vector<Channel> channels = {{.channel_name = "thought",
                                    .start = "<|thought_start|>",
                                    .end = "<|thought_end|>"}};
  constexpr int kThinkingBudget = 64;
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(prompt_template))
          .SetChannels(channels)
          .SetThinkingConfig(
              ThinkingConfig(/*enable_thinking=*/true, kThinkingBudget))
          .SetEnableConstrainedDecoding(enable_constrained_decoding_)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init_)
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  ASSERT_OK_AND_ASSIGN(std::vector<int> expected_start_token_ids,
                       tokenizer_->TextToTokenIds("<|thought_start|>"));
  ASSERT_OK_AND_ASSIGN(std::vector<int> expected_end_token_ids,
                       tokenizer_->TextToTokenIds("<|thought_end|>"));

  auto thinking_decode_config_matcher = testing::AllOf(
      testing::Property(&DecodeConfig::GetThinkingTokenBudget,
                        std::make_optional(kThinkingBudget)),
      testing::Property(&DecodeConfig::GetThinkingStartTokenIds,
                        testing::Eq(expected_start_token_ids)),
      testing::Property(&DecodeConfig::GetThinkingEndTokenIds,
                        testing::Eq(expected_end_token_ids)));

  // Send a first turn with thinking enabled on the original conversation.
  // With thought channel filtering enabled (default), Conversation re-prefills
  // the thought-stripped assistant response after decoding.
  Message user_message1 = {{"role", "user"}, {"content", "Hello"}};
  auto complete_prefill =
      [](const std::vector<InputData>& contents,
         absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      };
  {
    testing::InSequence seq;
    EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
        .WillOnce(complete_prefill);
    EXPECT_CALL(*mock_session_ptr,
                RunDecodeAsync(testing::_, thinking_decode_config_matcher))
        .WillOnce(
            [](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                   user_callback,
               const DecodeConfig& decode_config) {
              user_callback(Responses(
                  TaskState::kProcessing,
                  {"<|thought_start|>thinking 1<|thought_end|>Answer 1."}));
              user_callback(Responses(TaskState::kDone));
              return nullptr;
            });
    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(
            testing::ElementsAre(testing::VariantWith<InputText>(
                testing::Property(
                    &InputText::GetRawTextString,
                    testing::status::IsOkAndHolds(testing::AllOf(
                        testing::HasSubstr("Answer 1."),
                        testing::Not(testing::HasSubstr("thinking 1"))))))),
            testing::_))
        .WillOnce(complete_prefill);
  }
  ASSERT_OK_AND_ASSIGN(const Message response1,
                       conversation->SendMessage(user_message1));
  EXPECT_EQ(response1["channels"]["thought"], "thinking 1");
  EXPECT_EQ(response1["content"][0]["text"], "Answer 1.");

  // Clone the conversation.
  auto cloned_mock_session = std::make_unique<MockSession>();
  MockSession* cloned_mock_session_ptr = cloned_mock_session.get();
  EXPECT_CALL(*cloned_mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config_));
  EXPECT_CALL(*mock_session_ptr, Clone())
      .WillOnce(testing::Return(std::move(cloned_mock_session)));

  ASSERT_OK_AND_ASSIGN(auto cloned_conversation, conversation->Clone());
  EXPECT_EQ(cloned_conversation->GetHistory().size(), 2);

  // Send a follow-up turn on the cloned conversation and verify ThinkingConfig,
  // thought-channel parsing, and KV-cache thought filtering are preserved after
  // Clone().
  Message user_message2 = {{"role", "user"}, {"content", "Follow up"}};
  {
    testing::InSequence seq;
    EXPECT_CALL(*cloned_mock_session_ptr,
                RunPrefillAsync(testing::_, testing::_))
        .WillOnce(complete_prefill);
    EXPECT_CALL(*cloned_mock_session_ptr,
                RunDecodeAsync(testing::_, thinking_decode_config_matcher))
        .WillOnce(
            [](absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                   user_callback,
               const DecodeConfig& decode_config) {
              user_callback(Responses(
                  TaskState::kProcessing,
                  {"<|thought_start|>thinking 2<|thought_end|>Answer 2."}));
              user_callback(Responses(TaskState::kDone));
              return nullptr;
            });
    EXPECT_CALL(
        *cloned_mock_session_ptr,
        RunPrefillAsync(
            testing::ElementsAre(testing::VariantWith<InputText>(
                testing::Property(
                    &InputText::GetRawTextString,
                    testing::status::IsOkAndHolds(testing::AllOf(
                        testing::HasSubstr("Answer 2."),
                        testing::Not(testing::HasSubstr("thinking 2"))))))),
            testing::_))
        .WillOnce(complete_prefill);
  }

  ASSERT_OK_AND_ASSIGN(const Message response2,
                       cloned_conversation->SendMessage(user_message2));
  EXPECT_EQ(response2["channels"]["thought"], "thinking 2");
  EXPECT_EQ(response2["content"][0]["text"], "Answer 2.");

  // Verify the original conversation's history is unaffected.
  EXPECT_EQ(conversation->GetHistory().size(), 2);
  EXPECT_EQ(cloned_conversation->GetHistory().size(), 4);
}

TEST_P(ConversationTest, SendMessageWithMaxOutputTokens) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer_));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  // Create Conversation with default config.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });

  // Verify that the max_output_tokens is passed to RunDecode.
  EXPECT_CALL(*mock_session_ptr,
              RunDecodeAsync(testing::_, testing::Property(
                                             &DecodeConfig::GetMaxOutputTokens,
                                             std::make_optional(42))))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(
      const Message response,
      conversation->SendMessage(user_message, {.max_output_tokens = 42}));
}

TEST_P(ConversationTest, SendMessageWithThinkingTokenBudget) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer_));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  // Create Conversation with a configured "thought" channel.
  std::vector<Channel> channels = {{.channel_name = "thought",
                                    .start = "<|thought_start|>",
                                    .end = "<|thought_end|>"}};
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetChannels(channels)
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });

  // Verify that the thinking_token_budget, thinking_start_token_ids and
  // thinking_end_token_ids are passed to RunDecode.
  ASSERT_OK_AND_ASSIGN(std::vector<int> expected_start_token_ids,
                       tokenizer_->TextToTokenIds("<|thought_start|>"));
  ASSERT_OK_AND_ASSIGN(std::vector<int> expected_end_token_ids,
                       tokenizer_->TextToTokenIds("<|thought_end|>"));

  EXPECT_CALL(*mock_session_ptr,
              RunDecodeAsync(
                  testing::_,
                  testing::AllOf(
                      testing::Property(&DecodeConfig::GetThinkingTokenBudget,
                                        std::make_optional(100)),
                      testing::Property(&DecodeConfig::GetThinkingStartTokenIds,
                                        testing::Eq(expected_start_token_ids)),
                      testing::Property(&DecodeConfig::GetThinkingEndTokenIds,
                                        testing::Eq(expected_end_token_ids)))))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(
      const Message response,
      conversation->SendMessage(
          user_message, {.thinking_config = ThinkingConfig(true, 100)}));
}

TEST_P(ConversationTest,
       SendMessageWithReasoningContentChannelAndThinkingBudget) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer_));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  // Create Conversation with a configured "reasoning_content" channel.
  std::vector<Channel> channels = {{.channel_name = "reasoning_content",
                                    .start = "<think>\n",
                                    .end = "\n</think>"}};
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(
              absl::StrCat(kTestJinjaPromptTemplate, "<think>\n")))
          .SetChannels(channels)
          .Build(*mock_engine));
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillRepeatedly([](const std::vector<InputData>& contents,
                         absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                             user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });

  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "How are you?"}};

  // Verify that for reasoning_content channel, start_token_ids is empty (`{}`)
  // because the start token is prefilled by the prompt template, while
  // end_token_ids is populated.
  ASSERT_OK_AND_ASSIGN(std::vector<int> expected_end_token_ids,
                       tokenizer_->TextToTokenIds("\n</think>"));

  EXPECT_CALL(*mock_session_ptr,
              RunDecodeAsync(
                  testing::_,
                  testing::AllOf(
                      testing::Property(&DecodeConfig::GetThinkingTokenBudget,
                                        std::make_optional(100)),
                      testing::Property(&DecodeConfig::GetThinkingStartTokenIds,
                                        testing::Eq(std::vector<int>{})),
                      testing::Property(&DecodeConfig::GetThinkingEndTokenIds,
                                        testing::Eq(expected_end_token_ids)))))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(
      const Message response,
      conversation->SendMessage(
          user_message, {.thinking_config = ThinkingConfig(true, 100)}));
}

// The prompt template opens a channel and no ThinkingConfig is set, e.g. the
// Gemma 4 template after a tool response when only the extra context enables
// thinking. With constrained decoding, the constraint applies only after the
// model closes the channel, as when thinking is enabled.
TEST_P(ConversationTest, SendMessageClosesChannelOpenedByPromptFirst) {
  const bool enable_constrained_decoding =
      GetParam().enable_constrained_decoding;
  std::unique_ptr<MockSession> mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  std::unique_ptr<MockEngine> mock_engine =
      CreateMockEngine(std::move(mock_session));

  std::vector<Channel> channels = {
      {.channel_name = "thought", .start = "<think>\n", .end = "\n</think>"}};
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(
              absl::StrCat(kTestJinjaPromptTemplate, "<think>\n")))
          .SetChannels(channels)
          .SetEnableConstrainedDecoding(enable_constrained_decoding)
          .Build(*mock_engine));
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillRepeatedly([](const std::vector<InputData>& contents,
                         absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                             user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  ASSERT_OK_AND_ASSIGN(std::vector<int> expected_end_token_ids,
                       tokenizer_->TextToTokenIds("\n</think>"));
  ASSERT_OK_AND_ASSIGN(std::vector<int> expected_empty_body_end_token_ids,
                       tokenizer_->TextToTokenIds("</think>"));
  // Without constrained decoding, nothing changes.
  testing::Matcher<const DecodeConfig&> decode_config_matcher =
      testing::Property(&DecodeConfig::GetThinkingTokenBudget,
                        std::make_optional(0));
  if (enable_constrained_decoding) {
    decode_config_matcher = testing::AllOf(
        testing::Property(&DecodeConfig::GetThinkingTokenBudget,
                          std::make_optional(-1)),
        testing::Property(&DecodeConfig::GetThinkingStartTokenIds,
                          testing::Eq(std::vector<int>{})),
        testing::Property(&DecodeConfig::GetThinkingEndTokenIds,
                          testing::Eq(expected_end_token_ids)),
        testing::Property(&DecodeConfig::GetThinkingEmptyBodyEndTokenIds,
                          testing::Eq(expected_empty_body_end_token_ids)));
  }
  EXPECT_CALL(*mock_session_ptr,
              RunDecodeAsync(testing::_, decode_config_matcher))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });

  Message user_message = {{"role", "user"}, {"content", "How are you?"}};
  ASSERT_OK_AND_ASSIGN(const Message response,
                       conversation->SendMessage(user_message));
}

TEST(AppendMessageTest, Gemma3Sync) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};
  session_config.SetApplyPromptTemplateInSession(false);
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));
  ASSERT_OK_AND_ASSIGN(
      auto tokenizer,
      SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestTokenizerPath)
              .string()));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  std::string template_text =
      ReadFile(GetTestdataPath(kGemma3ToolsMultiPrefillTemplatePath));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(template_text))
          .SetPreface(JsonPreface{
              .messages = {{{"role", "system"},
                            {"content", "You are a helpful assistant."}}}})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // Append the 1st message.
  absl::string_view expected_prefill_1 =
      "<start_of_turn>user\nYou are a helpful "
      "assistant.\n\n<end_of_turn>\n<start_of_turn>user\nHello world!";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_1))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "user"}, {"content", "Hello world!"}},
      {.has_pending_message = true}));

  // Append the 2nd message.
  absl::string_view expected_prefill_2 = " This is a long message.";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_2))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "user"}, {"content", " This is a long message."}},
      {.has_pending_message = true}));

  // Append the 3rd message.
  absl::string_view expected_prefill_3 = " continuing...";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_3))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "user"}, {"content", " continuing..."}},
      {.has_pending_message = true}));

  // Finish appending message.
  absl::string_view expected_prefill_4 =
      " The message is ended.<end_of_turn>\n<start_of_turn>model\n";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_4))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  ASSERT_OK_AND_ASSIGN(
      const Message response_appending,
      conversation->SendMessage(
          Message{{"role", "user"}, {"content", " The message is ended."}}));
}

TEST(AppendMessageTest, Gemma3Async) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};
  session_config.SetApplyPromptTemplateInSession(false);
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));
  ASSERT_OK_AND_ASSIGN(
      auto tokenizer,
      SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestTokenizerPath)
              .string()));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  std::string template_text =
      ReadFile(GetTestdataPath(kGemma3ToolsMultiPrefillTemplatePath));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(template_text))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  auto test_callback =
      [](const std::vector<InputData>& contents,
         absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      };

  // Append the 1st message.
  absl::string_view expected_prefill_1 = "<start_of_turn>user\nHello world!";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_1))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  absl::Notification done1;
  Message end_of_turn1;
  ASSERT_OK(conversation->SendMessageAsync(
      Message{{"role", "user"}, {"content", "Hello world!"}},
      [&done1, &end_of_turn1](absl::StatusOr<Message> message) {
        EXPECT_OK(message);
        if (message.ok()) {
          end_of_turn1 = *std::move(message);
        }
        done1.Notify();
      },
      {.has_pending_message = true}));
  ASSERT_TRUE(done1.WaitForNotificationWithTimeout(absl::Seconds(3)));
  // An appended message ends its turn without a response or stats.
  EXPECT_EQ(end_of_turn1,
            CreateEndOfTurnMessage(FinishReason::kAppended, std::nullopt));

  // Append the 2nd message.
  absl::string_view expected_prefill_2 = " This is a long message.";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_2))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  absl::Notification done2;
  ASSERT_OK(conversation->SendMessageAsync(
      Message{{"role", "user"}, {"content", " This is a long message."}},
      [&done2](absl::StatusOr<Message> message) { done2.Notify(); },
      {.has_pending_message = true}));
  done2.WaitForNotificationWithTimeout(absl::Seconds(3));

  // Append the 3rd message.
  absl::string_view expected_prefill_3 = " continuing...";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_3))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  absl::Notification done3;
  ASSERT_OK(conversation->SendMessageAsync(
      Message{{"role", "user"}, {"content", " continuing..."}},
      [&done3](absl::StatusOr<Message> message) { done3.Notify(); },
      {.has_pending_message = true}));
  done3.WaitForNotificationWithTimeout(absl::Seconds(3));

  // Append the 4th message.
  absl::string_view expected_prefill_4 = " The message is ended.";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_4))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  absl::Notification done4;
  EXPECT_OK(conversation->SendMessageAsync(
      Message{{"role", "user"}, {"content", " The message is ended."}},
      [&done4](absl::StatusOr<Message> message) { done4.Notify(); },
      {.has_pending_message = true}));
  done4.WaitForNotificationWithTimeout(absl::Seconds(3));

  // The 5th message triggers the decode.
  absl::string_view expected_prefill_5 =
      "<end_of_turn>\n<start_of_turn>model\n";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_5))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  Message expected_assistant_message =
      Message({{"role", "assistant"},
               {"content", {{{"type", "text"}, {"text", "I am good."}}}}});
  absl::Notification done5;
  // Trigger the decode by sending an empty message.
  EXPECT_OK(conversation->SendMessageAsync(
      Message{{"role", "user"}, {"content", ""}},
      CreateTestMessageCallback(expected_assistant_message, done5),
      {.has_pending_message = false}));
  done5.WaitForNotificationWithTimeout(absl::Seconds(3));
}

TEST(AppendMessageTest, Gemma3SyncPrefillPrefaceOnInitAndAlternateRoles) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};
  session_config.SetApplyPromptTemplateInSession(false);
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));
  ASSERT_OK_AND_ASSIGN(
      auto tokenizer,
      SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestTokenizerPath)
              .string()));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  std::string template_text =
      ReadFile(GetTestdataPath(kGemma3ToolsMultiPrefillTemplatePath));

  // Init with preface.
  absl::string_view expected_prefill_preface = R"(<start_of_turn>system
def tool_name(
    x: int | None = None,
) -> dict:
  """
  Args:
    x  """

<end_of_turn>
<start_of_turn>user
You are a helpful assistant.

<end_of_turn>
)";
  EXPECT_CALL(*mock_session_ptr,
              RunPrefill(testing::ElementsAre(testing::VariantWith<InputText>(
                  testing::Property(&InputText::GetRawTextString,
                                    expected_prefill_preface)))))
      .Times(1)
      .WillOnce(testing::Return(absl::OkStatus()));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(template_text))
          .SetPreface(JsonPreface{
              .messages = {{{"role", "system"},
                            {"content", "You are a helpful assistant."}}},
              .tools = nlohmann::ordered_json::parse(
                  R"json([{
                            "name": "tool_name",
                            "parameters": {
                              "properties": {
                                "x": {
                                  "type": "integer"
                                }
                              }
                            }
                          }])json")})
          .SetPrefillPrefaceOnInit(true)
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // Append the 1st message.
  absl::string_view expected_prefill_1 = "<start_of_turn>user\nHello world!";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_1))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "user"}, {"content", "Hello world!"}},
      {.has_pending_message = true}));

  // Append the 2nd message.
  absl::string_view expected_prefill_2 =
      "<end_of_turn>\n<start_of_turn>model\nNice to meet you.";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_2))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "model"}, {"content", "Nice to meet you."}},
      {.has_pending_message = true}));

  // Append the 3rd message.
  absl::string_view expected_prefill_3 = " How can I help you today?";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_3))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "model"}, {"content", " How can I help you today?"}},
      {.has_pending_message = true}));

  // Append the 4th message.
  absl::string_view expected_prefill_4 = " The message is ended.";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_4))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "model"}, {"content", " The message is ended."}},
      {.has_pending_message = true}));

  // Append the 5th message.
  absl::string_view expected_prefill_5 = R"(<end_of_turn>
<start_of_turn>user
```tool_outputs
{"location": "Paris", "temperature": 20, "unit": "C", "weather": "Sunny"}
)";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_5))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ASSERT_OK(conversation->SendMessage(Message{{"role", "tool"},
                                              {"content",
                                               {
                                                   {"type", "tool_response"},
                                                   {"tool_response",
                                                    {
                                                        {"location", "Paris"},
                                                        {"temperature", 20},
                                                        {"unit", "C"},
                                                        {"weather", "Sunny"},
                                                    }},
                                               }}},
                                      {.has_pending_message = true}));

  // Append the 6th message.
  absl::string_view expected_prefill_6 =
      R"({"location": "London", "temperature": 15, "unit": "C", "weather": "Cloudy"}

```<end_of_turn>
<start_of_turn>model
)";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_6))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  ASSERT_OK(conversation->SendMessage(Message{{"role", "tool"},
                                              {"content",
                                               {
                                                   {"type", "tool_response"},
                                                   {"tool_response",
                                                    {
                                                        {"location", "London"},
                                                        {"temperature", 15},
                                                        {"unit", "C"},
                                                        {"weather", "Cloudy"},
                                                    }},
                                               }}},
                                      {.has_pending_message = false}));
}

TEST(AppendMessageTest, CancelProcessDuringSendMessageAsyncWithPendingMessage) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};
  session_config.SetApplyPromptTemplateInSession(false);
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));
  ASSERT_OK_AND_ASSIGN(
      auto tokenizer,
      SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestTokenizerPath)
              .string()));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  std::string template_text =
      ReadFile(GetTestdataPath(kGemma3ToolsMultiPrefillTemplatePath));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(template_text))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "Hello world!"}};

  absl::Notification done;
  absl::Status status;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> stored_callback;

  // Expect RunPrefillAsync to be called.
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([&](const std::vector<InputData>& contents,
                    absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                        user_callback) {
        stored_callback = std::move(user_callback);
        return nullptr;
      });

  EXPECT_OK(
      conversation->SendMessageAsync(user_message,
                                     [&](absl::StatusOr<Message> message) {
                                       if (!message.ok()) {
                                         status = message.status();
                                         done.Notify();
                                       }
                                     },
                                     {.has_pending_message = true}));

  // Expect CancelProcess to be called on the mock session.
  EXPECT_CALL(*mock_session_ptr, CancelProcess()).WillOnce([&]() {
    if (stored_callback) {
      stored_callback(Responses(TaskState::kCancelled));
    }
  });

  conversation->CancelProcess();

  done.WaitForNotification();
  EXPECT_THAT(status, testing::status::StatusIs(absl::StatusCode::kCancelled));
  EXPECT_TRUE(conversation->GetHistory().empty());
}

TEST(AppendMessageTest, CancelGroupWithSendMessageAsyncWithPendingMessage) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};
  session_config.SetApplyPromptTemplateInSession(false);
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));
  ASSERT_OK_AND_ASSIGN(
      auto tokenizer,
      SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestTokenizerPath)
              .string()));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  std::string template_text =
      ReadFile(GetTestdataPath(kGemma3ToolsMultiPrefillTemplatePath));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(template_text))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "Hello world!"}};

  absl::Notification done;
  absl::Status status;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> stored_callback;

  auto mock_task_controller = std::make_unique<MockTaskController>();
  EXPECT_CALL(*mock_task_controller, Cancel()).WillOnce([&]() {
    if (stored_callback) {
      stored_callback(Responses(TaskState::kCancelled));
    }
    return absl::OkStatus();
  });

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([&](const std::vector<InputData>& contents,
                    absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                        user_callback) {
        stored_callback = std::move(user_callback);
        return std::move(mock_task_controller);
      });

  EXPECT_OK(conversation->SendMessageAsync(
      user_message,
      [&](absl::StatusOr<Message> message) {
        if (!message.ok()) {
          status = message.status();
          done.Notify();
        }
      },
      {.has_pending_message = true, .task_group_id = "group1"}));

  conversation->CancelGroup("group1");

  done.WaitForNotification();
  EXPECT_THAT(status, testing::status::StatusIs(absl::StatusCode::kCancelled));
  EXPECT_TRUE(conversation->GetHistory().empty());
}

TEST(AppendMessageTest, CancelProcessDuringSendMessageAsync) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};
  session_config.SetApplyPromptTemplateInSession(false);
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));
  ASSERT_OK_AND_ASSIGN(
      auto tokenizer,
      SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestTokenizerPath)
              .string()));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  std::string template_text =
      ReadFile(GetTestdataPath(kGemma3ToolsMultiPrefillTemplatePath));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(template_text))
          .SetPreface(JsonPreface{
              .messages = {{{"role", "system"},
                            {"content", "You are a helpful assistant."}}}})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "Message 1"}};

  absl::Notification done;
  absl::Status status;
  absl::AnyInvocable<void(absl::StatusOr<Responses>)> stored_callback;

  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([&](const std::vector<InputData>& contents,
                    absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                        user_callback) {
        stored_callback = std::move(user_callback);
        return nullptr;
      });

  EXPECT_OK(
      conversation->SendMessageAsync(user_message,
                                     [&](absl::StatusOr<Message> message) {
                                       if (!message.ok()) {
                                         status = message.status();
                                         done.Notify();
                                       }
                                     },
                                     {.has_pending_message = true}));

  // Expect CancelProcess to be called on the mock session.
  EXPECT_CALL(*mock_session_ptr, CancelProcess()).WillOnce([&]() {
    if (stored_callback) {
      stored_callback(Responses(TaskState::kCancelled));
    }
  });

  conversation->CancelProcess();

  done.WaitForNotification();
  EXPECT_THAT(status, testing::status::StatusIs(absl::StatusCode::kCancelled));
  EXPECT_TRUE(conversation->GetHistory().empty());
}

TEST(AppendMessageTest, DependentTaskFailedRemovesTurnFromHistory) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};
  session_config.SetApplyPromptTemplateInSession(false);
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));
  ASSERT_OK_AND_ASSIGN(
      auto tokenizer,
      SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestTokenizerPath)
              .string()));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  std::string template_text =
      ReadFile(GetTestdataPath(kGemma3ToolsMultiPrefillTemplatePath));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(template_text))
          .SetPreface(JsonPreface{
              .messages = {{{"role", "system"},
                            {"content", "You are a helpful assistant."}}}})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // An earlier task on the session failed, so the prefill of the appended
  // message was skipped.
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDependentTaskFailed));
        return nullptr;
      });

  absl::StatusOr<Message> response = conversation->SendMessage(
      Message{{"role", "user"}, {"content", "Message 1"}},
      {.has_pending_message = true});

  EXPECT_THAT(response, StatusIs(absl::StatusCode::kInternal));
  EXPECT_TRUE(IsDependentTaskFailedError(response.status()));
  // The message was not prefilled, so it is not part of the conversation.
  EXPECT_TRUE(conversation->GetHistory().empty());
}

TEST(ConversationTest, PrefillDependentTaskFailedRemovesTurnFromHistory) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma3() = {};
  session_config.SetApplyPromptTemplateInSession(false);
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));
  ASSERT_OK_AND_ASSIGN(
      auto tokenizer,
      SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestTokenizerPath)
              .string()));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  std::string template_text =
      ReadFile(GetTestdataPath(kGemma3ToolsMultiPrefillTemplatePath));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(template_text))
          .SetPreface(JsonPreface{
              .messages = {{{"role", "system"},
                            {"content", "You are a helpful assistant."}}}})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // An earlier task on the session failed, so prefill for this turn was
  // skipped and decode should not run.
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDependentTaskFailed));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .Times(0);

  absl::StatusOr<Message> response = conversation->SendMessage(
      Message{{"role", "user"}, {"content", "Message 1"}});

  EXPECT_THAT(response, StatusIs(absl::StatusCode::kInternal));
  EXPECT_TRUE(IsDependentTaskFailedError(response.status()));
  // The message was not prefilled, so it is not part of the conversation.
  EXPECT_TRUE(conversation->GetHistory().empty());
}

TEST(AppendMessageTest, Gemma4Sync) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma4() = {};
  session_config.SetApplyPromptTemplateInSession(false);
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));
  ASSERT_OK_AND_ASSIGN(
      auto tokenizer,
      SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestTokenizerPath)
              .string()));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  std::string template_text = ReadFile(GetTestdataPath(kGemma4TemplatePath));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(template_text))
          .SetPreface(JsonPreface{
              .messages = {{{"role", "system"},
                            {"content", "You are a helpful assistant."}}}})
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  // Append the 1st message.
  absl::string_view expected_prefill_1 =
      "<|turn>system\nYou are a helpful "
      "assistant.<turn|>\n<|turn>user\nHello world!";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_1))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "user"}, {"content", "Hello world!"}},
      {.has_pending_message = true}));

  // Append the 2nd message.
  absl::string_view expected_prefill_2 = " This is a long message.";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_2))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "user"}, {"content", " This is a long message."}},
      {.has_pending_message = true}));

  // Append the 3rd message.
  absl::string_view expected_prefill_3 = " continuing...";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_3))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "user"}, {"content", " continuing..."}},
      {.has_pending_message = true}));

  // Finish appending message.
  absl::string_view expected_prefill_4 =
      " The message is ended.<turn|>\n<|turn>model\n";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_4))),
                      testing::_))
      .Times(1)
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)>
                       user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  ASSERT_OK_AND_ASSIGN(
      const Message response_appending,
      conversation->SendMessage(
          Message{{"role", "user"}, {"content", " The message is ended."}}));
}

TEST(AppendMessageTest, Gemma4Async) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma4() = {};
  session_config.SetApplyPromptTemplateInSession(false);
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));
  ASSERT_OK_AND_ASSIGN(
      auto tokenizer,
      SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestTokenizerPath)
              .string()));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  std::string template_text = ReadFile(GetTestdataPath(kGemma4TemplatePath));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(template_text))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  auto test_callback =
      [](const std::vector<InputData>& contents,
         absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      };

  // Append the 1st message.
  absl::string_view expected_prefill_1 = "<|turn>user\nHello world!";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_1))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  absl::Notification done1;
  Message end_of_turn1;
  ASSERT_OK(conversation->SendMessageAsync(
      Message{{"role", "user"}, {"content", "Hello world!"}},
      [&done1, &end_of_turn1](absl::StatusOr<Message> message) {
        EXPECT_OK(message);
        if (message.ok()) {
          end_of_turn1 = *std::move(message);
        }
        done1.Notify();
      },
      {.has_pending_message = true}));
  ASSERT_TRUE(done1.WaitForNotificationWithTimeout(absl::Seconds(3)));
  // An appended message ends its turn without a response or stats.
  EXPECT_EQ(end_of_turn1,
            CreateEndOfTurnMessage(FinishReason::kAppended, std::nullopt));

  // Append the 2nd message.
  absl::string_view expected_prefill_2 = " This is a long message.";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_2))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  absl::Notification done2;
  ASSERT_OK(conversation->SendMessageAsync(
      Message{{"role", "user"}, {"content", " This is a long message."}},
      [&done2](absl::StatusOr<Message> message) { done2.Notify(); },
      {.has_pending_message = true}));
  done2.WaitForNotificationWithTimeout(absl::Seconds(3));

  // Append the 3rd message.
  absl::string_view expected_prefill_3 = " continuing...";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_3))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  absl::Notification done3;
  ASSERT_OK(conversation->SendMessageAsync(
      Message{{"role", "user"}, {"content", " continuing..."}},
      [&done3](absl::StatusOr<Message> message) { done3.Notify(); },
      {.has_pending_message = true}));
  done3.WaitForNotificationWithTimeout(absl::Seconds(3));

  // Append the 4th message.
  absl::string_view expected_prefill_4 = " The message is ended.";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_4))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  absl::Notification done4;
  EXPECT_OK(conversation->SendMessageAsync(
      Message{{"role", "user"}, {"content", " The message is ended."}},
      [&done4](absl::StatusOr<Message> message) { done4.Notify(); },
      {.has_pending_message = true}));
  done4.WaitForNotificationWithTimeout(absl::Seconds(3));

  // The 5th message triggers the decode.
  absl::string_view expected_prefill_5 = "<turn|>\n<|turn>model\n";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_5))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  Message expected_assistant_message =
      Message({{"role", "assistant"},
               {"content", {{{"type", "text"}, {"text", "I am good."}}}}});
  absl::Notification done5;
  // Trigger the decode by sending an empty message.
  EXPECT_OK(conversation->SendMessageAsync(
      Message{{"role", "user"}, {"content", ""}},
      CreateTestMessageCallback(expected_assistant_message, done5),
      {.has_pending_message = false}));
  done5.WaitForNotificationWithTimeout(absl::Seconds(3));
}

TEST(AppendMessageTest, Gemma4SyncPrefillPrefaceOnInitAndAlternateRoles) {
  // Set up mock Session.
  auto mock_session = std::make_unique<MockSession>();
  MockSession* mock_session_ptr = mock_session.get();
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma4() = {};
  session_config.SetApplyPromptTemplateInSession(false);
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config));
  ASSERT_OK_AND_ASSIGN(
      auto tokenizer,
      SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestTokenizerPath)
              .string()));

  // Set up mock Engine.
  auto mock_engine = std::make_unique<MockEngine>();
  EXPECT_CALL(*mock_engine, CreateSession(testing::_))
      .WillOnce(testing::Return(std::move(mock_session)));
  EXPECT_CALL(*mock_engine, GetTokenizer())
      .WillRepeatedly(testing::ReturnRef(*tokenizer));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  EXPECT_CALL(*mock_engine, GetEngineSettings())
      .WillRepeatedly(testing::ReturnRef(engine_settings));

  std::string template_text = ReadFile(GetTestdataPath(kGemma4TemplatePath));

  // Init with preface.
  absl::string_view expected_prefill_preface =
      "<|turn>system\n"
      "You are a helpful assistant.\n"
      "<|tool>declaration:tool_name{"
      "description:<|\"|><|\"|>,"
      "parameters:{"
      "properties:{"
      "x:{"
      "type:<|\"|>INTEGER<|\"|>"
      "}"   // x
      "},"  // properties
      "required:[<|\"|>x<|\"|>],"
      "type:<|\"|>OBJECT<|\"|>}"
      "}<tool|><turn|>\n";

  EXPECT_CALL(*mock_session_ptr,
              RunPrefill(testing::ElementsAre(testing::VariantWith<InputText>(
                  testing::Property(&InputText::GetRawTextString,
                                    expected_prefill_preface)))))
      .Times(1)
      .WillOnce(testing::Return(absl::OkStatus()));

  // Create Conversation.
  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetOverwritePromptTemplate(PromptTemplate(template_text))
          .SetPreface(JsonPreface{
              .messages = {{{"role", "system"},
                            {"content", "You are a helpful assistant."}}},
              .tools = nlohmann::ordered_json::parse(
                  R"json([{
                            "type": "function",
                            "function": {
                              "name": "tool_name",
                              "description": "",
                              "parameters": {
                                "type": "object",
                                "properties": {
                                  "x": {
                                    "type": "integer"
                                  }
                                },
                                "required": ["x"]
                              }
                            }
                          }])json")})
          .SetPrefillPrefaceOnInit(true)
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  auto test_callback =
      [](const std::vector<InputData>& contents,
         absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback) {
        user_callback(Responses(TaskState::kDone));
        return nullptr;
      };

  // Append the 1st message.
  absl::string_view expected_prefill_1 = "<|turn>user\nHello world!";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_1))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "user"}, {"content", "Hello world!"}},
      {.has_pending_message = true}));

  // Append the 2nd message.
  absl::string_view expected_prefill_2 =
      "<turn|>\n<|turn>model\nNice to meet you.";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_2))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "model"}, {"content", "Nice to meet you."}},
      {.has_pending_message = true}));

  // Append the 3rd message.
  absl::string_view expected_prefill_3 = " How can I help you today?";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_3))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "model"}, {"content", " How can I help you today?"}},
      {.has_pending_message = true}));

  // Append the 4th message.
  absl::string_view expected_prefill_4 = " The message is ended.";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_4))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  ASSERT_OK(conversation->SendMessage(
      Message{{"role", "model"}, {"content", " The message is ended."}},
      {.has_pending_message = true}));

  // Append the 5th message. When appending, the template cannot see the
  // previous message, so it assumes that a new tool message follows a model
  // message with tool calls, which already ends with `<|tool_response>`.
  absl::string_view expected_prefill_5 =
      "<turn|>\n"
      "response:tool_name{"
      "location:<|\"|>Paris<|\"|>,"
      "temperature:20,"
      "unit:<|\"|>C<|\"|>,"
      "weather:<|\"|>Sunny<|\"|>"
      "}<tool_response|>";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_5))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  ASSERT_OK(conversation->SendMessage(nlohmann::json::parse(R"json({
        "role": "tool",
        "content": [
          {
            "name": "tool_name",
            "response": {
              "location": "Paris",
              "temperature": 20,
              "unit": "C",
              "weather": "Sunny"
            }
          }
        ]
      })json"),
                                      {.has_pending_message = true}));

  // Append the 6th message.
  absl::string_view expected_prefill_6 =
      "<|tool_response>response:tool_name{"
      "location:<|\"|>London<|\"|>,"
      "temperature:15,"
      "unit:<|\"|>C<|\"|>,"
      "weather:<|\"|>Cloudy<|\"|>"
      "}<tool_response|>";
  EXPECT_CALL(
      *mock_session_ptr,
      RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                          testing::Property(&InputText::GetRawTextString,
                                            expected_prefill_6))),
                      testing::_))
      .Times(1)
      .WillOnce(test_callback);
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce(
          [](absl::AnyInvocable<void(absl::StatusOr<Responses>)> user_callback,
             const DecodeConfig& decode_config) {
            user_callback(Responses(TaskState::kProcessing, {"I am good."}));
            user_callback(Responses(TaskState::kDone));
            return nullptr;
          });
  ASSERT_OK(conversation->SendMessage(nlohmann::json::parse(R"json({
        "role": "tool",
        "content": [
          {
            "name": "tool_name",
            "response": {
              "location": "London",
              "temperature": 15,
              "unit": "C",
              "weather": "Cloudy"
            }
          }
        ]
      })json"),
                                      {.has_pending_message = false}));
}

TEST(AppendMessageTest, Gemma4ToolsPrefaceWithoutSystemMessage) {
  std::string template_text = ReadFile(GetTestdataPath(kGemma4TemplatePath));
  ASSERT_OK_AND_ASSIGN(
      auto tokenizer,
      SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestTokenizerPath)
              .string()));
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));

  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetStartTokenId(0);
  session_config.GetMutableStopTokenIds().push_back({1});
  *session_config.GetMutableLlmModelType().mutable_gemma4() = {};
  session_config.SetApplyPromptTemplateInSession(false);

  const JsonPreface tools_only_preface{.tools = nlohmann::ordered_json::parse(
                                           R"json([{
                    "type": "function",
                    "function": {
                      "name": "tool_name",
                      "description": "",
                      "parameters": {
                        "type": "object",
                        "properties": {
                          "x": {
                            "type": "integer"
                          }
                        },
                        "required": ["x"]
                      }
                    }
                  }])json")};

  absl::string_view expected_tools_preface =
      "<|turn>system\n"
      "<|tool>declaration:tool_name{"
      "description:<|\"|><|\"|>,"
      "parameters:{"
      "properties:{"
      "x:{"
      "type:<|\"|>INTEGER<|\"|>"
      "}"   // x
      "},"  // properties
      "required:[<|\"|>x<|\"|>],"
      "type:<|\"|>OBJECT<|\"|>}"
      "}<tool|><turn|>\n";

  // 1. With prefill_preface_on_init = true: renders the tool-only preface on
  //    Conversation::Create when Preface.messages is empty.
  {
    auto mock_session = std::make_unique<MockSession>();
    MockSession* mock_session_ptr = mock_session.get();
    EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
        .WillRepeatedly(testing::ReturnRef(session_config));
    EXPECT_CALL(*mock_session_ptr,
                RunPrefill(testing::ElementsAre(testing::VariantWith<InputText>(
                    testing::Property(&InputText::GetRawTextString,
                                      expected_tools_preface)))))
        .Times(1)
        .WillOnce(testing::Return(absl::OkStatus()));

    auto mock_engine = std::make_unique<MockEngine>();
    EXPECT_CALL(*mock_engine, CreateSession(testing::_))
        .WillOnce(testing::Return(std::move(mock_session)));
    EXPECT_CALL(*mock_engine, GetTokenizer())
        .WillRepeatedly(testing::ReturnRef(*tokenizer));
    EXPECT_CALL(*mock_engine, GetEngineSettings())
        .WillRepeatedly(testing::ReturnRef(engine_settings));

    ASSERT_OK_AND_ASSIGN(auto config, ConversationConfig::Builder()
                                          .SetSessionConfig(session_config)
                                          .SetOverwritePromptTemplate(
                                              PromptTemplate(template_text))
                                          .SetPreface(tools_only_preface)
                                          .SetPrefillPrefaceOnInit(true)
                                          .Build(*mock_engine));
    ASSERT_OK_AND_ASSIGN(auto conversation,
                         Conversation::Create(*mock_engine, config));
  }

  // 2. With prefill_preface_on_init = false: renders the tool-only preface on
  //    the first SendMessage via RenderSingleTurnTemplate when Preface.messages
  //    is empty.
  {
    auto mock_session = std::make_unique<MockSession>();
    MockSession* mock_session_ptr = mock_session.get();
    EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
        .WillRepeatedly(testing::ReturnRef(session_config));

    std::string expected_first_turn =
        absl::StrCat(expected_tools_preface, "<|turn>user\nHello world!");
    EXPECT_CALL(
        *mock_session_ptr,
        RunPrefillAsync(testing::ElementsAre(testing::VariantWith<InputText>(
                            testing::Property(&InputText::GetRawTextString,
                                              expected_first_turn))),
                        testing::_))
        .Times(1)
        .WillOnce(
            [](const std::vector<InputData>& contents,
               absl::AnyInvocable<void(absl::StatusOr<Responses>)> callback) {
              callback(Responses(TaskState::kDone));
              return nullptr;
            });

    auto mock_engine = std::make_unique<MockEngine>();
    EXPECT_CALL(*mock_engine, CreateSession(testing::_))
        .WillOnce(testing::Return(std::move(mock_session)));
    EXPECT_CALL(*mock_engine, GetTokenizer())
        .WillRepeatedly(testing::ReturnRef(*tokenizer));
    EXPECT_CALL(*mock_engine, GetEngineSettings())
        .WillRepeatedly(testing::ReturnRef(engine_settings));

    ASSERT_OK_AND_ASSIGN(auto config, ConversationConfig::Builder()
                                          .SetSessionConfig(session_config)
                                          .SetOverwritePromptTemplate(
                                              PromptTemplate(template_text))
                                          .SetPreface(tools_only_preface)
                                          .SetPrefillPrefaceOnInit(false)
                                          .Build(*mock_engine));
    ASSERT_OK_AND_ASSIGN(auto conversation,
                         Conversation::Create(*mock_engine, config));
    ASSERT_OK(conversation->SendMessage(
        Message{{"role", "user"}, {"content", "Hello world!"}},
        {.has_pending_message = true}));
  }
}

TEST_P(ConversationTest,
       SendMessageVisualTokenBudgetExceedingEngineSettingFails) {
  ASSERT_OK(engine_settings_);
  engine_settings_->SetMaxVisionTokensPerImage(200);
  auto mock_session = CreateMockSession();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate("{{ prompt }}"))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message user_message = {{"role", "user"}, {"content", "Hello"}};
  OptionalArgs optional_args;
  optional_args.args = Gemma4DataProcessorArguments{.visual_token_budget = 300};

  EXPECT_THAT(
      conversation->SendMessage(user_message, std::move(optional_args)),
      testing::status::StatusIs(
          absl::StatusCode::kInvalidArgument,
          testing::HasSubstr(
              "Visual token budget (300) cannot be larger than the engine's "
              "max vision tokens per image (200).")));
}

TEST(ConversationAsyncLifecycleTest,
     CloseConversationInTerminalCallbackDoesNotBlockNextTurn) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(10);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(auto config, ConversationConfig::CreateDefault(*engine));

  // Turn 1: Create a single-use Conversation and destroy it inside its
  // terminal callback (when IsEndOfTurnMessage(*message)).
  ASSERT_OK_AND_ASSIGN(auto conv1, Conversation::Create(*engine, config));
  absl::Notification conv1_done;
  Message user_message = {{"role", "user"}, {"content", "Hello world!"}};
  ASSERT_OK(conv1->SendMessageAsync(
      user_message, [&conv1, &conv1_done](absl::StatusOr<Message> message) {
        EXPECT_OK(message);
        if (!message.ok() || IsEndOfTurnMessage(*message)) {
          conv1.reset();
          if (!conv1_done.HasBeenNotified()) {
            conv1_done.Notify();
          }
        }
      }));
  EXPECT_TRUE(conv1_done.WaitForNotificationWithTimeout(absl::Seconds(5)));

  // Turn 2: A subsequent Conversation on the same Engine must complete
  // normally without hanging on the callback thread pool.
  ASSERT_OK_AND_ASSIGN(auto conv2, Conversation::Create(*engine, config));
  absl::Notification conv2_done;
  ASSERT_OK(conv2->SendMessageAsync(
      user_message, [&conv2_done](absl::StatusOr<Message> message) {
        EXPECT_OK(message);
        if (!message.ok() || IsEndOfTurnMessage(*message)) {
          if (!conv2_done.HasBeenNotified()) {
            conv2_done.Notify();
          }
        }
      }));
  EXPECT_TRUE(conv2_done.WaitForNotificationWithTimeout(absl::Seconds(5)));
}

TEST(ConversationAsyncLifecycleTest,
     CloseConversationInTerminalCallbackWithChannelFilteringDoesNotDeadlock) {
  constexpr absl::string_view kPromptTemplateWithOpenChannel = R"jinja(
{%- for message in messages -%}
  {{- '<start_of_turn>' + message.role + '\n' -}}
  {%- if message.content is string -%}
    {{- message.content -}}
  {%- else -%}
    {%- for item in message.content -%}
      {{- item.text -}}
    {%- endfor -%}
  {%- endif -%}
  {{- '<end_of_turn>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<start_of_turn>assistant\n<|channel>thought\n' -}}
{%- endif -%}
)jinja";

  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(32);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(auto config,
                       ConversationConfig::Builder()
                           .SetOverwritePromptTemplate(
                               PromptTemplate(kPromptTemplateWithOpenChannel))
                           .SetFilterChannelContentFromKvCache(true)
                           .SetChannels({litert::lm::Channel{
                               .channel_name = "thought",
                               .start = "<|channel>thought\n",
                               .end = "<channel|>",
                           }})
                           .Build(*engine));

  // Turn 1: Closing the Conversation inside the terminal callback when
  // filter_channel_content_from_kv_cache is enabled (which schedules a
  // background refill prefill task right before onDone) must not deadlock.
  ASSERT_OK_AND_ASSIGN(auto conv1, Conversation::Create(*engine, config));
  absl::Notification conv1_done;
  Message user_message = {{"role", "user"}, {"content", "Hello world!"}};
  ASSERT_OK(conv1->SendMessageAsync(
      user_message, [&conv1, &conv1_done](absl::StatusOr<Message> message) {
        EXPECT_OK(message);
        if (!message.ok() || IsEndOfTurnMessage(*message)) {
          conv1.reset();
          if (!conv1_done.HasBeenNotified()) {
            conv1_done.Notify();
          }
        }
      }));
  EXPECT_TRUE(conv1_done.WaitForNotificationWithTimeout(absl::Seconds(5)));

  // Turn 2: A subsequent Conversation on the same Engine must also complete
  // normally.
  ASSERT_OK_AND_ASSIGN(auto conv2, Conversation::Create(*engine, config));
  absl::Notification conv2_done;
  ASSERT_OK(conv2->SendMessageAsync(
      user_message, [&conv2_done](absl::StatusOr<Message> message) {
        EXPECT_OK(message);
        if (!message.ok() || IsEndOfTurnMessage(*message)) {
          if (!conv2_done.HasBeenNotified()) {
            conv2_done.Notify();
          }
        }
      }));
  EXPECT_TRUE(conv2_done.WaitForNotificationWithTimeout(absl::Seconds(5)));
}

TEST(ConversationAsyncLifecycleTest,
     WaitForChannelContentRefillGetTokenCountAndCancelGroup) {
  constexpr absl::string_view kOpenThoughtTemplate =
      "{%- for m in messages -%}<start_of_turn>{{ m.role }}\n"
      "{%- if m.content is string -%}{{ m.content }}"
      "{%- else -%}{%- for i in m.content -%}{{ i.text }}{%- endfor -%}"
      "{%- endif -%}<end_of_turn>\n{%- endfor -%}"
      "{%- if add_generation_prompt -%}"
      "<start_of_turn>assistant\n<|channel>thought\n{% endif %}";
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(
      auto settings, EngineSettings::CreateDefault(model_assets, Backend::CPU));
  settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  settings.GetMutableMainExecutorSettings().SetMaxNumTokens(128);
  ASSERT_OK_AND_ASSIGN(auto engine, EngineFactory::CreateDefault(settings));
  ASSERT_OK_AND_ASSIGN(
      auto config,
      ConversationConfig::Builder()
          .SetOverwritePromptTemplate(PromptTemplate(kOpenThoughtTemplate))
          .SetFilterChannelContentFromKvCache(true)
          .SetWaitForChannelContentRefill(true)
          .SetChannels({Channel{.channel_name = "thought",
                                .start = "<|channel>thought\n",
                                .end = "<channel|>"}})
          .Build(*engine));

  // Declare callback-captured state before `conv` so `~Conversation()` drains
  // callbacks before locals are destroyed on early assertion failure.
  absl::Notification done;
  absl::StatusOr<int> callback_tokens = absl::InternalError("not called");
  ASSERT_OK_AND_ASSIGN(auto conv, Conversation::Create(*engine, config));

  const Message user_message = {{"role", "user"}, {"content", "Hello world!"}};
  ASSERT_OK(conv->SendMessageAsync(
      user_message,
      [&](absl::StatusOr<Message> msg) {
        EXPECT_OK(msg);
        if ((!msg.ok() || IsEndOfTurnMessage(*msg)) &&
            !done.HasBeenNotified()) {
          callback_tokens = conv->GetTokenCount();
          conv->CancelGroup("turn1");
          done.Notify();
        }
      },
      {.max_output_tokens = 8, .task_group_id = "turn1"}));
  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  ASSERT_OK(conv->WaitUntilDone());

  const std::vector<Message> history = conv->GetHistory();
  ASSERT_GE(history.size(), 2);
  EXPECT_TRUE(history.back().contains("channels"));
  ASSERT_OK_AND_ASSIGN(int settled_tokens, conv->GetTokenCount());
  EXPECT_GT(settled_tokens, 0);
  EXPECT_THAT(callback_tokens, testing::status::IsOkAndHolds(settled_tokens));
  EXPECT_OK(conv->SendMessage(user_message, {.max_output_tokens = 8}));
}

TEST(ConversationAsyncLifecycleTest,
     CloseConversationInDependentCancelledCallbackDoesNotDeadlock) {
  ASSERT_OK_AND_ASSIGN(auto model_assets,
                       ModelAssets::Create(GetTestdataPath(kTestLlmPath)));
  ASSERT_OK_AND_ASSIGN(auto engine_settings, EngineSettings::CreateDefault(
                                                 model_assets, Backend::CPU));
  engine_settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  engine_settings.GetMutableMainExecutorSettings().SetMaxNumTokens(15);
  ASSERT_OK_AND_ASSIGN(auto engine,
                       EngineFactory::CreateDefault(engine_settings));
  ASSERT_OK_AND_ASSIGN(auto config, ConversationConfig::CreateDefault(*engine));

  ASSERT_OK_AND_ASSIGN(auto conv1, Conversation::Create(*engine, config));
  absl::Notification first_chunk_received;
  absl::Notification dependent_turn_queued_and_cancelled;
  absl::Notification conv1_closed;
  Message user_message = {{"role", "user"}, {"content", "Hello world!"}};

  ASSERT_OK(conv1->SendMessageAsync(
      user_message,
      [&first_chunk_received,
       &dependent_turn_queued_and_cancelled](absl::StatusOr<Message> message) {
        if (message.ok() && !IsEndOfTurnMessage(*message) &&
            !first_chunk_received.HasBeenNotified()) {
          first_chunk_received.Notify();
          dependent_turn_queued_and_cancelled.WaitForNotificationWithTimeout(
              absl::Seconds(3));
        }
      }));

  // Wait until the first turn's decode task is actively running, then queue a
  // dependent turn and cancel the session from the main thread so FinishTask
  // cascades TaskState::kDependentTaskCancelled via UpdateAllTasksToState.
  ASSERT_TRUE(
      first_chunk_received.WaitForNotificationWithTimeout(absl::Seconds(5)));
  ASSERT_OK(conv1->SendMessageAsync(
      user_message,
      [&conv1, &conv1_closed](absl::StatusOr<Message> dep_message) {
        if (!dep_message.ok()) {
          conv1.reset();
          conv1_closed.Notify();
        }
      }));
  conv1->CancelProcess();
  dependent_turn_queued_and_cancelled.Notify();
  EXPECT_TRUE(conv1_closed.WaitForNotificationWithTimeout(absl::Seconds(5)));

  // A subsequent Conversation on the same Engine must also complete normally.
  ASSERT_OK_AND_ASSIGN(auto conv2, Conversation::Create(*engine, config));
  absl::Notification conv2_done;
  ASSERT_OK(conv2->SendMessageAsync(
      user_message, [&conv2_done](absl::StatusOr<Message> message) {
        EXPECT_OK(message);
        if (!message.ok() || IsEndOfTurnMessage(*message)) {
          if (!conv2_done.HasBeenNotified()) {
            conv2_done.Notify();
          }
        }
      }));
  EXPECT_TRUE(conv2_done.WaitForNotificationWithTimeout(absl::Seconds(5)));
}

TEST_P(ConversationTest, SendMessageTimeoutCancelsAndAvoidsStackUseAfterFree) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  absl::AnyInvocable<void(absl::StatusOr<Responses>)> stored_prefill_callback;
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([&](const std::vector<InputData>& contents,
                    absl::AnyInvocable<void(absl::StatusOr<Responses>)> cb) {
        stored_prefill_callback = std::move(cb);
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
      .WillOnce(Return(absl::DeadlineExceededError("Session stalled")));
  EXPECT_CALL(*mock_session_ptr, CancelProcess()).Times(2);

  Message user_message = {{"role", "user"}, {"content", "Hello"}};
  EXPECT_THAT(conversation->SendMessage(user_message),
              StatusIs(absl::StatusCode::kDeadlineExceeded));

  // SendMessage's stack frame has returned. Delivering the late callback must
  // not touch destroyed stack state.
  ASSERT_TRUE(stored_prefill_callback != nullptr);
  stored_prefill_callback(Responses(TaskState::kCancelled));
  EXPECT_TRUE(conversation->GetHistory().empty());
}

TEST_P(ConversationTest,
       DestroyWhileDecodeInFlightWithChannelFilteringDoesNotCrash) {
  class DrainOnDestroyMockSession : public MockSession {
   public:
    ~DrainOnDestroyMockSession() override { FirePendingDecodeIfAny(); }

    void FirePendingDecodeIfAny() {
      if (pending_decode_callback_) {
        auto cb = std::move(pending_decode_callback_);
        cb(Responses(TaskState::kProcessing,
                     {"<|channel>thought\nhmm<channel|>Beijing"}));
        cb(Responses(TaskState::kDone));
      }
    }

    absl::AnyInvocable<void(absl::StatusOr<Responses>)>
        pending_decode_callback_;
  };

  auto mock_session =
      std::make_unique<testing::NiceMock<DrainOnDestroyMockSession>>();
  DrainOnDestroyMockSession* mock_session_ptr = mock_session.get();
  EXPECT_CALL(*mock_session_ptr, GetSessionConfig())
      .WillRepeatedly(testing::ReturnRef(session_config_));
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetChannels({litert::lm::Channel{
              .channel_name = "thought",
              .start = "<|channel>thought\n",
              .end = "<channel|>",
          }})
          .SetFilterChannelContentFromKvCache(true)
          .SetEnableRewinding(true)
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  EXPECT_CALL(*mock_session_ptr, SaveCheckpoint(testing::_))
      .WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock_session_ptr, RewindToCheckpoint(testing::_))
      .WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock_session_ptr, RunPrefillAsync(testing::_, testing::_))
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)> cb) {
        cb(Responses(TaskState::kDone));
        return nullptr;
      })
      .WillOnce([](const std::vector<InputData>& contents,
                   absl::AnyInvocable<void(absl::StatusOr<Responses>)> cb) {
        cb(Responses(TaskState::kDone));
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, RunDecodeAsync(testing::_, testing::_))
      .WillOnce([mock_session_ptr](
                    absl::AnyInvocable<void(absl::StatusOr<Responses>)> cb,
                    const DecodeConfig&) {
        mock_session_ptr->pending_decode_callback_ = std::move(cb);
        return nullptr;
      });
  EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
      .WillRepeatedly([mock_session_ptr]() {
        mock_session_ptr->FirePendingDecodeIfAny();
        return absl::OkStatus();
      });

  bool saw_end_of_turn = false;
  EXPECT_OK(conversation->SendMessageAsync(
      Message{{"role", "user"}, {"content", "How about China?"}},
      [&saw_end_of_turn](absl::StatusOr<Message> message) {
        EXPECT_OK(message);
        if (message.ok() && IsEndOfTurnMessage(*message)) {
          saw_end_of_turn = true;
        }
      }));

  // Destroying while decode is still in flight must wait and allow the
  // completion callback (including checkpoint rewind and KV-cache refill) to
  // finish while `session_` is still alive and non-null.
  conversation.reset();
  EXPECT_TRUE(saw_end_of_turn);
}

TEST_P(ConversationTest, DestroyCancelsWhenWaitUntilDoneFails) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
      .WillOnce(Return(absl::DeadlineExceededError("Session stalled")));
  EXPECT_CALL(*mock_session_ptr, CancelProcess()).Times(1);

  conversation.reset();
}

TEST_P(ConversationTest, DestroyAfterWaitTimeoutSkipsSecondWaitAndCancels) {
  // Case 1: WaitUntilDone times out -> ~Conversation skips WaitUntilDone and
  // cancels directly.
  {
    auto mock_session = CreateMockSession();
    MockSession* mock_session_ptr = mock_session.get();
    auto mock_engine = CreateMockEngine(std::move(mock_session));

    ASSERT_OK_AND_ASSIGN(auto conversation_config,
                         ConversationConfig::Builder()
                             .SetSessionConfig(session_config_)
                             .SetOverwritePromptTemplate(
                                 PromptTemplate(kTestJinjaPromptTemplate))
                             .Build(*mock_engine));
    ASSERT_OK_AND_ASSIGN(
        auto conversation,
        Conversation::Create(*mock_engine, conversation_config));

    EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
        .WillOnce(Return(absl::DeadlineExceededError("Session stalled")));
    EXPECT_CALL(*mock_session_ptr, CancelProcess()).Times(1);

    EXPECT_THAT(conversation->WaitUntilDone(),
                StatusIs(absl::StatusCode::kDeadlineExceeded));
    conversation.reset();
  }

  // Case 2: A later WaitUntilDone succeeds -> ~Conversation waits normally.
  {
    auto mock_session = CreateMockSession();
    MockSession* mock_session_ptr = mock_session.get();
    auto mock_engine = CreateMockEngine(std::move(mock_session));

    ASSERT_OK_AND_ASSIGN(auto conversation_config,
                         ConversationConfig::Builder()
                             .SetSessionConfig(session_config_)
                             .SetOverwritePromptTemplate(
                                 PromptTemplate(kTestJinjaPromptTemplate))
                             .Build(*mock_engine));
    ASSERT_OK_AND_ASSIGN(
        auto conversation,
        Conversation::Create(*mock_engine, conversation_config));

    EXPECT_CALL(*mock_session_ptr, WaitUntilDone())
        .WillOnce(Return(absl::DeadlineExceededError("Session stalled")))
        .WillOnce(Return(absl::OkStatus()))
        .WillOnce(Return(absl::OkStatus()));
    EXPECT_CALL(*mock_session_ptr, CancelProcess()).Times(0);

    EXPECT_THAT(conversation->WaitUntilDone(),
                StatusIs(absl::StatusCode::kDeadlineExceeded));
    EXPECT_OK(conversation->WaitUntilDone());
    conversation.reset();
  }
}

TEST_P(ConversationTest,
       CreatePrefacePrefillTimeoutSkipsSecondWaitInDestructor) {
  auto mock_session = CreateMockSession();
  MockSession* mock_session_ptr = mock_session.get();
  auto mock_engine = CreateMockEngine(std::move(mock_session));

  ASSERT_OK_AND_ASSIGN(
      auto conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(session_config_)
          .SetOverwritePromptTemplate(PromptTemplate(kTestJinjaPromptTemplate))
          .SetPreface(JsonPreface{
              .messages = {{{"role", "system"},
                            {"content", "You are a helpful assistant."}}}})
          .SetPrefillPrefaceOnInit(true)
          .Build(*mock_engine));

  EXPECT_CALL(*mock_session_ptr, RunPrefill(testing::_))
      .WillOnce(Return(absl::DeadlineExceededError("Preface prefill stalled")));
  EXPECT_CALL(*mock_session_ptr, WaitUntilDone()).Times(0);
  EXPECT_CALL(*mock_session_ptr, CancelProcess()).Times(1);

  EXPECT_THAT(Conversation::Create(*mock_engine, conversation_config),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
}

TEST_P(ConversationTest, RejectsFilePathsWhenDisallowed) {
  auto mock_session = CreateMockSession();
  auto mock_engine = CreateMockEngine(std::move(mock_session));
  EXPECT_CALL(*mock_engine, GetVisionExecutorProperties())
      .WillRepeatedly(
          Return(VisionExecutorProperties{.num_tokens_per_image = 256}));

  ASSERT_OK_AND_ASSIGN(auto conversation_config,
                       ConversationConfig::Builder()
                           .SetSessionConfig(session_config_)
                           .SetAllowFilePaths(false)
                           .SetOverwritePromptTemplate(PromptTemplate(
                               ReadFile(GetTestdataPath(kGemma3TemplatePath))))
                           .Build(*mock_engine));
  ASSERT_OK_AND_ASSIGN(auto conversation,
                       Conversation::Create(*mock_engine, conversation_config));

  Message path_image_message = {
      {"role", "user"},
      {"content",
       {{{"type", "text"}, {"text", "What is this?"}},
        {{"type", "image"}, {"path", GetTestdataPath(kTestImageFilePath)}}}}};
  EXPECT_THAT(conversation->CountTokens({path_image_message}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  const std::string image_bytes = ReadFile(GetTestdataPath(kTestImageFilePath));
  Message blob_image_message = {
      {"role", "user"},
      {"content",
       {{{"type", "text"}, {"text", "What is this?"}},
        {{"type", "image"},
         {"blob", nlohmann::ordered_json::binary(std::vector<uint8_t>(
                      image_bytes.begin(), image_bytes.end()))}}}}};
  EXPECT_OK(conversation->CountTokens({blob_image_message}));

  EXPECT_THAT(conversation->SendMessage(path_image_message),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::lm
