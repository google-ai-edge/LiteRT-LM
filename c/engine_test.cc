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

#include "c/engine.h"

#include <fcntl.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <filesystem>  // NOLINT: Required for test directories.
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT: Runs a blocking call while cancelling it.
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"  // from @com_google_absl
#include "absl/log/scoped_mock_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "c/c_abi_enum_test_helper.h"
#include "c/conversation.h"
#include "c/conversation_internal.h"
#include "c/engine_internal.h"
#include "c/error_reporter.h"
#include "c/experimental.h"
#include "c/experimental_internal.h"  // IWYU pragma: keep
#include "runtime/components/constrained_decoding/tool_choice.h"
#include "runtime/conversation/conversation.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/thinking_config.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AnyOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Optional;

std::string GetTestdataPath(const std::string& filename) {
  std::string srcdir = ::testing::SrcDir();
  // On Windows, SrcDir() may return paths with backslashes. The LiteRT LM C API
  // expects forward slashes.
  std::replace(srcdir.begin(), srcdir.end(), '\\', '/');
  return srcdir + "/" + filename;
}

// Use unique_ptr for automatic resource management of C API objects.
using EngineSettingsPtr =
    std::unique_ptr<LiteRtLmEngineSettings,
                    decltype(&litert_lm_engine_settings_delete)>;
using EnginePtr =
    std::unique_ptr<LiteRtLmEngine, decltype(&litert_lm_engine_delete)>;
using SessionPtr =
    std::unique_ptr<LiteRtLmSession, decltype(&litert_lm_session_delete)>;
using ResponsesPtr =
    std::unique_ptr<LiteRtLmResponses, decltype(&litert_lm_responses_delete)>;
using InputDataPtr =
    std::unique_ptr<LiteRtLmInputData, decltype(&litert_lm_input_data_delete)>;
using ConversationPtr =
    std::unique_ptr<LiteRtLmConversation,
                    decltype(&litert_lm_conversation_delete)>;
using JsonResponsePtr =
    std::unique_ptr<LiteRtLmJsonResponse,
                    decltype(&litert_lm_json_response_delete)>;
using SessionConfigPtr =
    std::unique_ptr<LiteRtLmSessionConfig,
                    decltype(&litert_lm_session_config_delete)>;
using SamplerParamsPtr =
    std::unique_ptr<LiteRtLmSamplerParams,
                    decltype(&litert_lm_sampler_params_delete)>;
using ConversationConfigPtr =
    std::unique_ptr<LiteRtLmConversationConfig,
                    decltype(&litert_lm_conversation_config_delete)>;
using RepetitionPenaltyConfigPtr =
    std::unique_ptr<LiteRtLmRepetitionPenaltyConfig,
                    decltype(&litert_lm_repetition_penalty_config_delete)>;
using NoRepeatNgramConfigPtr =
    std::unique_ptr<LiteRtLmNoRepeatNgramConfig,
                    decltype(&litert_lm_no_repeat_ngram_config_delete)>;
using SuppressTokensConfigPtr =
    std::unique_ptr<LiteRtLmSuppressTokensConfig,
                    decltype(&litert_lm_suppress_tokens_config_delete)>;
using OptionalArgsPtr =
    std::unique_ptr<LiteRtLmConversationOptionalArgs,
                    decltype(&litert_lm_conversation_optional_args_delete)>;
using TokenizeResultPtr =
    std::unique_ptr<LiteRtLmTokenizeResult,
                    decltype(&litert_lm_tokenize_result_delete)>;
using DetokenizeResultPtr =
    std::unique_ptr<LiteRtLmDetokenizeResult,
                    decltype(&litert_lm_detokenize_result_delete)>;
using TokenUnionPtr = std::unique_ptr<LiteRtLmTokenUnion,
                                      decltype(&litert_lm_token_union_delete)>;
using TokenUnionsPtr =
    std::unique_ptr<LiteRtLmTokenUnions,
                    decltype(&litert_lm_token_unions_delete)>;

// The C API constructors return a status code and deliver the new handle
// through a trailing out-parameter. The helpers below return the handle (or
// NULL on failure) so that it can be adopted directly by a smart pointer. On
// failure they also check that a last error message was recorded.
template <typename T>
T* HandleOrNull(int status, T* handle) {
  if (status == kLiteRtLmStatusOk) {
    EXPECT_NE(handle, nullptr);
  } else {
    EXPECT_EQ(handle, nullptr);
    EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  }
  return handle;
}

LiteRtLmEngineSettings* CreateEngineSettings(const char* model_path,
                                             const char* backend_str,
                                             const char* vision_backend_str,
                                             const char* audio_backend_str) {
  LiteRtLmEngineSettings* settings = nullptr;
  const int status = litert_lm_engine_settings_create(
      model_path, backend_str, vision_backend_str, audio_backend_str,
      &settings);
  return HandleOrNull(status, settings);
}

LiteRtLmEngineSettings* CreateEngineSettingsFromFd(
    int fd, const char* backend_str, const char* vision_backend_str,
    const char* audio_backend_str) {
  LiteRtLmEngineSettings* settings = nullptr;
  const int status = litert_lm_engine_settings_create_from_raw_file_descriptor(
      fd, backend_str, vision_backend_str, audio_backend_str, &settings);
  return HandleOrNull(status, settings);
}

LiteRtLmEngine* CreateEngine(const LiteRtLmEngineSettings* settings) {
  LiteRtLmEngine* engine = nullptr;
  const int status = litert_lm_engine_create(settings, &engine);
  return HandleOrNull(status, engine);
}

LiteRtLmSession* CreateSession(LiteRtLmEngine* engine,
                               LiteRtLmSessionConfig* config) {
  LiteRtLmSession* session = nullptr;
  const int status = litert_lm_engine_create_session(engine, config, &session);
  return HandleOrNull(status, session);
}

LiteRtLmSession* CloneSession(LiteRtLmSession* session) {
  LiteRtLmSession* cloned = nullptr;
  const int status = litert_lm_session_clone(session, &cloned);
  return HandleOrNull(status, cloned);
}

LiteRtLmSessionConfig* CreateSessionConfig() {
  LiteRtLmSessionConfig* config = nullptr;
  const int status = litert_lm_session_config_create(&config);
  return HandleOrNull(status, config);
}

LiteRtLmSamplerParams* CreateSamplerParams(LiteRtLmSamplerType type) {
  LiteRtLmSamplerParams* params = nullptr;
  const int status = litert_lm_sampler_params_create(type, &params);
  return HandleOrNull(status, params);
}

LiteRtLmRepetitionPenaltyConfig* CreateRepetitionPenaltyConfig() {
  LiteRtLmRepetitionPenaltyConfig* config = nullptr;
  const int status = litert_lm_repetition_penalty_config_create(&config);
  return HandleOrNull(status, config);
}

LiteRtLmNoRepeatNgramConfig* CreateNoRepeatNgramConfig() {
  LiteRtLmNoRepeatNgramConfig* config = nullptr;
  const int status = litert_lm_no_repeat_ngram_config_create(&config);
  return HandleOrNull(status, config);
}

LiteRtLmSuppressTokensConfig* CreateSuppressTokensConfig() {
  LiteRtLmSuppressTokensConfig* config = nullptr;
  const int status = litert_lm_suppress_tokens_config_create(&config);
  return HandleOrNull(status, config);
}

LiteRtLmInputData* CreateInputData(LiteRtLmInputDataType type, const void* data,
                                   size_t size) {
  LiteRtLmInputData* input_data = nullptr;
  const int status = litert_lm_input_data_create(type, data, size, &input_data);
  return HandleOrNull(status, input_data);
}

LiteRtLmResponses* GenerateContent(LiteRtLmSession* session,
                                   const LiteRtLmInputData* const* inputs,
                                   size_t num_inputs) {
  LiteRtLmResponses* responses = nullptr;
  const int status = litert_lm_session_generate_content(session, inputs,
                                                        num_inputs, &responses);
  return HandleOrNull(status, responses);
}

LiteRtLmResponses* RunDecode(LiteRtLmSession* session) {
  LiteRtLmResponses* responses = nullptr;
  const int status = litert_lm_session_run_decode(session, &responses);
  return HandleOrNull(status, responses);
}

LiteRtLmResponses* RunTextScoring(LiteRtLmSession* session,
                                  const char** target_text, size_t num_targets,
                                  bool store_token_lengths) {
  LiteRtLmResponses* responses = nullptr;
  const int status = litert_lm_session_run_text_scoring(
      session, target_text, num_targets, store_token_lengths, &responses);
  return HandleOrNull(status, responses);
}

LiteRtLmBenchmarkInfo* GetBenchmarkInfo(LiteRtLmSession* session) {
  LiteRtLmBenchmarkInfo* benchmark_info = nullptr;
  const int status =
      litert_lm_session_get_benchmark_info(session, &benchmark_info);
  return HandleOrNull(status, benchmark_info);
}

LiteRtLmTokenizeResult* Tokenize(LiteRtLmEngine* engine, const char* text) {
  LiteRtLmTokenizeResult* result = nullptr;
  const int status = litert_lm_engine_tokenize(engine, text, &result);
  return HandleOrNull(status, result);
}

LiteRtLmDetokenizeResult* Detokenize(LiteRtLmEngine* engine, const int* tokens,
                                     size_t num_tokens) {
  LiteRtLmDetokenizeResult* result = nullptr;
  const int status =
      litert_lm_engine_detokenize(engine, tokens, num_tokens, &result);
  return HandleOrNull(status, result);
}

// Returns the token union at `index`, borrowed from `tokens`.
const LiteRtLmTokenUnion* GetTokenAt(const LiteRtLmTokenUnions* tokens,
                                     size_t index) {
  const LiteRtLmTokenUnion* token = nullptr;
  const int status = litert_lm_token_unions_get_token_at(tokens, index, &token);
  return HandleOrNull(status, token);
}

LiteRtLmConversationConfig* CreateConversationConfig() {
  LiteRtLmConversationConfig* config = nullptr;
  const int status = litert_lm_conversation_config_create(&config);
  return HandleOrNull(status, config);
}

LiteRtLmThinkingConfig* CreateThinkingConfig() {
  LiteRtLmThinkingConfig* config = nullptr;
  const int status = litert_lm_thinking_config_create(&config);
  return HandleOrNull(status, config);
}

LiteRtLmConversationOptionalArgs* CreateConversationOptionalArgs() {
  LiteRtLmConversationOptionalArgs* optional_args = nullptr;
  const int status =
      litert_lm_conversation_optional_args_create(&optional_args);
  return HandleOrNull(status, optional_args);
}

LiteRtLmConversation* CreateConversation(LiteRtLmEngine* engine,
                                         LiteRtLmConversationConfig* config) {
  LiteRtLmConversation* conversation = nullptr;
  const int status =
      litert_lm_conversation_create(engine, config, &conversation);
  return HandleOrNull(status, conversation);
}

LiteRtLmConversation* CloneConversation(LiteRtLmConversation* conversation) {
  LiteRtLmConversation* cloned = nullptr;
  const int status = litert_lm_conversation_clone(conversation, &cloned);
  return HandleOrNull(status, cloned);
}

LiteRtLmJsonResponse* ConversationSendMessage(
    LiteRtLmConversation* conversation, const char* message_json,
    const char* extra_context,
    const LiteRtLmConversationOptionalArgs* optional_args) {
  LiteRtLmJsonResponse* response = nullptr;
  const int status = litert_lm_conversation_send_message(
      conversation, message_json, extra_context, optional_args, &response);
  return HandleOrNull(status, response);
}

// Returns the response JSON string. Expects the call to succeed.
const char* GetResponseString(const LiteRtLmJsonResponse* response) {
  const char* json = nullptr;
  EXPECT_EQ(litert_lm_json_response_get_string(response, &json),
            kLiteRtLmStatusOk);
  return json;
}

// Returns the rendered preface, or NULL on failure.
const char* RenderPreface(LiteRtLmConversation* conversation) {
  const char* text = nullptr;
  const int status =
      litert_lm_conversation_render_preface_to_string(conversation, &text);
  return HandleOrNull(status, text);
}

// Returns the rendered message, or NULL on failure.
const char* RenderMessage(LiteRtLmConversation* conversation,
                          const char* message_json) {
  const char* text = nullptr;
  const int status = litert_lm_conversation_render_message_to_string(
      conversation, message_json, &text);
  return HandleOrNull(status, text);
}

// Calls a C API getter that delivers its result through a trailing
// out-parameter of type `T*`, expects it to succeed, and returns the result.
template <typename T, typename Getter, typename... Args>
T GetOk(Getter getter, Args... args) {
  T out{};
  EXPECT_EQ(getter(args..., &out), kLiteRtLmStatusOk);
  return out;
}

// Returns the engine's start token, or NULL if none is configured. Expects the
// call to succeed.
LiteRtLmTokenUnion* GetStartToken(LiteRtLmEngine* engine) {
  LiteRtLmTokenUnion* token = nullptr;
  EXPECT_EQ(litert_lm_engine_get_start_token(engine, &token),
            kLiteRtLmStatusOk);
  return token;
}

// Returns the engine's stop tokens, or NULL if none are configured. Expects
// the call to succeed.
LiteRtLmTokenUnions* GetStopTokens(LiteRtLmEngine* engine) {
  LiteRtLmTokenUnions* tokens = nullptr;
  EXPECT_EQ(litert_lm_engine_get_stop_tokens(engine, &tokens),
            kLiteRtLmStatusOk);
  return tokens;
}

// LITERT_LM_EXPECTED_C_API_VERSION is C_API_VERSION from version.bzl, passed in
// by the BUILD file.
TEST(EngineCVersionTest, VersionMacrosMatchVersionBzl) {
  EXPECT_EQ(absl::StrCat(LITERT_LM_C_API_VERSION_MAJOR, ".",
                         LITERT_LM_C_API_VERSION_MINOR, ".",
                         LITERT_LM_C_API_VERSION_PATCH),
            LITERT_LM_EXPECTED_C_API_VERSION)
      << "Update LITERT_LM_C_API_VERSION_* in engine.h and C_API_VERSION in "
         "version.bzl together.";
}

TEST(EngineCVersionTest, GetApiVersionReturnsLibraryVersion) {
  int major = -1;
  int minor = -1;
  int patch = -1;
  EXPECT_EQ(litert_lm_get_api_version(&major, &minor, &patch),
            kLiteRtLmStatusOk);
  EXPECT_EQ(major, LITERT_LM_C_API_VERSION_MAJOR);
  EXPECT_EQ(minor, LITERT_LM_C_API_VERSION_MINOR);
  EXPECT_EQ(patch, LITERT_LM_C_API_VERSION_PATCH);
}

TEST(EngineCVersionTest, GetApiVersionRejectsNullOutParams) {
  int major = -1;
  int minor = -1;
  int patch = -1;

  EXPECT_EQ(litert_lm_get_api_version(nullptr, &minor, &patch),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              HasSubstr("out_major must not be NULL"));

  EXPECT_EQ(litert_lm_get_api_version(&major, nullptr, &patch),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              HasSubstr("out_minor must not be NULL"));

  EXPECT_EQ(litert_lm_get_api_version(&major, &minor, nullptr),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              HasSubstr("out_patch must not be NULL"));

  // Scalar out-parameters are not written on failure.
  EXPECT_EQ(major, -1);
  EXPECT_EQ(minor, -1);
  EXPECT_EQ(patch, -1);
}

TEST(EngineCTest, CreateSettingsWithNoVisionAndAudioBackend) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  EXPECT_FALSE(settings->settings->GetVisionExecutorSettings().has_value());
  EXPECT_FALSE(settings->settings->GetAudioExecutorSettings().has_value());
}

TEST(EngineCTest, CreateSettingsWithVisionAndAudioBackend) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ "gpu",
                           /* audio_backend_str */ "cpu"),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  EXPECT_TRUE(settings->settings->GetVisionExecutorSettings().has_value());
  EXPECT_TRUE(settings->settings->GetAudioExecutorSettings().has_value());
  EXPECT_EQ(settings->settings->GetVisionExecutorSettings()->GetBackend(),
            litert::lm::Backend::GPU);
  EXPECT_EQ(settings->settings->GetAudioExecutorSettings()->GetBackend(),
            litert::lm::Backend::CPU);
}

TEST(EngineCTest, CreateSettingsWithInvalidVisionBackend) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ "dummy_backend",
                           /* audio_backend_str */ "cpu"),
      &litert_lm_engine_settings_delete);
  ASSERT_EQ(settings, nullptr);
}

TEST(EngineCTest, CreateSettingsWithNullBackendUsesEngineDefault) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), /* backend_str */ nullptr,
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  EXPECT_EQ(settings->settings->GetMainExecutorSettings().GetBackend(),
            litert::lm::Backend::CPU);
  EXPECT_FALSE(settings->settings->GetVisionExecutorSettings().has_value());
  EXPECT_FALSE(settings->settings->GetAudioExecutorSettings().has_value());
}

TEST(EngineCTest, CreateSettingsWithEmptyBackendUsesEngineDefault) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), /* backend_str */ "",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  EXPECT_EQ(settings->settings->GetMainExecutorSettings().GetBackend(),
            litert::lm::Backend::CPU);
}

TEST(EngineCTest, CreateSettingsWithInvalidBackendFails) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "dummy_backend",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  EXPECT_EQ(settings, nullptr);
}

TEST(EngineCTest, SetCacheDir) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  const std::string cache_dir = "test_cache_dir";
  litert_lm_engine_settings_set_cache_dir(settings.get(), cache_dir.c_str());
  EXPECT_EQ(settings->settings->GetMainExecutorSettings().GetCacheDir(),
            cache_dir);
}

TEST(EngineCTest, SetCacheDirWithVisionAndAudio) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ "gpu",
                           /* audio_backend_str */ "cpu"),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  EXPECT_TRUE(settings->settings->GetVisionExecutorSettings().has_value());
  EXPECT_TRUE(settings->settings->GetAudioExecutorSettings().has_value());

  const std::string cache_dir = "test_cache_dir";
  litert_lm_engine_settings_set_cache_dir(settings.get(), cache_dir.c_str());

  EXPECT_EQ(settings->settings->GetMainExecutorSettings().GetCacheDir(),
            cache_dir);
  EXPECT_EQ(settings->settings->GetVisionExecutorSettings()->GetCacheDir(),
            cache_dir);
  EXPECT_EQ(settings->settings->GetAudioExecutorSettings()->GetCacheDir(),
            cache_dir);
}

TEST(EngineCTest, SetMaxNumImages) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_images(settings.get(), 10);
  EXPECT_EQ(settings->settings->GetMainExecutorSettings().GetMaxNumImages(),
            10);
}

TEST(EngineCTest, SetMaxVisionTokensPerImage) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  EXPECT_FALSE(settings->settings->GetMaxVisionTokensPerImage().has_value());

  litert_lm_engine_settings_set_max_vision_tokens_per_image(settings.get(),
                                                            280);
  EXPECT_TRUE(settings->settings->GetMaxVisionTokensPerImage().has_value());
  EXPECT_EQ(settings->settings->GetMaxVisionTokensPerImage().value(), 280);
}

TEST(EngineCTest, SetPrefillChunkSize) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  int prefill_chunk_size = 128;
  litert_lm_engine_settings_set_prefill_chunk_size(settings.get(),
                                                   prefill_chunk_size);
  auto config = settings->settings->GetMainExecutorSettings()
                    .GetBackendConfig<litert::lm::CpuConfig>();
  ASSERT_OK(config);
  EXPECT_EQ(config->prefill_chunk_size, prefill_chunk_size);
}

TEST(EngineCTest, SetEnableYNNPack) {
  // Test with nullptr settings (should not crash).
  litert_lm_engine_settings_set_enable_ynnpack(nullptr, true);

  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_enable_ynnpack(settings.get(), true);
  auto config1 = settings->settings->GetMainExecutorSettings()
                     .GetBackendConfig<litert::lm::CpuConfig>();
  ASSERT_OK(config1);
  EXPECT_TRUE(config1->enable_ynnpack);  // NOLINT: config is checked above.

  litert_lm_engine_settings_set_enable_ynnpack(settings.get(), false);
  auto config2 = settings->settings->GetMainExecutorSettings()
                     .GetBackendConfig<litert::lm::CpuConfig>();
  ASSERT_OK(config2);
  EXPECT_FALSE(config2->enable_ynnpack);  // NOLINT: config is checked above.
}

TEST(EngineCTest, SetParallelFileSectionLoading) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  // Default should be true.
  EXPECT_TRUE(settings->settings->GetParallelFileSectionLoading());

  litert_lm_engine_settings_set_parallel_file_section_loading(settings.get(),
                                                              false);
  EXPECT_FALSE(settings->settings->GetParallelFileSectionLoading());

  litert_lm_engine_settings_set_parallel_file_section_loading(settings.get(),
                                                              true);
  EXPECT_TRUE(settings->settings->GetParallelFileSectionLoading());
}

TEST(EngineCTest, SetSingleThreadedExecution) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  // Default should be false.
  EXPECT_FALSE(settings->settings->GetSingleThreadedExecution());

  litert_lm_engine_settings_set_single_threaded_execution(settings.get(), true);
  EXPECT_TRUE(settings->settings->GetSingleThreadedExecution());

  litert_lm_engine_settings_set_single_threaded_execution(settings.get(),
                                                          false);
  EXPECT_FALSE(settings->settings->GetSingleThreadedExecution());
}

TEST(EngineCTest, BenchmarkSettings) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  litert_lm_engine_settings_enable_benchmark(settings.get());
  litert_lm_engine_settings_set_num_prefill_tokens(settings.get(), 100);
  litert_lm_engine_settings_set_num_decode_tokens(settings.get(), 200);

  const auto& params = settings->settings->GetBenchmarkParams();
  EXPECT_EQ(params->num_prefill_tokens(), 100);
  EXPECT_EQ(params->num_decode_tokens(), 200);
}

// The deprecated setter must keep working until it is removed.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
TEST(EngineCTest, SetEnableSpeculativeDecoding) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  // By default, the mode is not set (off).
  EXPECT_FALSE(settings->settings->GetSpeculativeDecodingConfig().mode);

  // The deprecated setter writes the engine's mode.
  litert_lm_engine_settings_set_enable_speculative_decoding(settings.get(),
                                                            true);
  EXPECT_EQ(settings->settings->GetSpeculativeDecodingConfig().mode,
            litert::lm::SpeculativeDecodingMode::kOn);

  litert_lm_engine_settings_set_enable_speculative_decoding(settings.get(),
                                                            false);
  EXPECT_EQ(settings->settings->GetSpeculativeDecodingConfig().mode,
            litert::lm::SpeculativeDecodingMode::kOff);
}
#pragma GCC diagnostic pop

TEST(EngineCTest, SetEngineSpeculativeDecodingConfig) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  LiteRtLmSpeculativeDecodingConfig* speculative_decoding_config = nullptr;
  ASSERT_EQ(litert_lm_speculative_decoding_config_create(
                &speculative_decoding_config),
            kLiteRtLmStatusOk);
  ASSERT_EQ(litert_lm_speculative_decoding_config_set_mode(
                speculative_decoding_config,
                kLiteRtLmSpeculativeDecodingModeAdaptive),
            kLiteRtLmStatusOk);
  EXPECT_EQ(litert_lm_engine_settings_set_speculative_decoding_config(
                settings.get(), speculative_decoding_config),
            kLiteRtLmStatusOk);
  // The setter copies the config.
  litert_lm_speculative_decoding_config_delete(speculative_decoding_config);
  EXPECT_EQ(settings->settings->GetSpeculativeDecodingConfig().mode,
            litert::lm::SpeculativeDecodingMode::kAdaptive);
  EXPECT_EQ(settings->settings->GetMainExecutorSettings()
                .GetEffectiveSpeculativeDecodingMode(),
            litert::lm::SpeculativeDecodingMode::kAdaptive);

  // A null config is rejected.
  EXPECT_EQ(litert_lm_engine_settings_set_speculative_decoding_config(
                settings.get(), nullptr),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(settings->settings->GetSpeculativeDecodingConfig().mode,
            litert::lm::SpeculativeDecodingMode::kAdaptive);
}

TEST(EngineCTest, SpeculativeDecodingConfigLifecycle) {
  EXPECT_EQ(litert_lm_speculative_decoding_config_create(nullptr),
            kLiteRtLmStatusInvalidArgument);
  // Deleting NULL is a no-op.
  litert_lm_speculative_decoding_config_delete(nullptr);

  LiteRtLmSpeculativeDecodingConfig* config = nullptr;
  ASSERT_EQ(litert_lm_speculative_decoding_config_create(&config),
            kLiteRtLmStatusOk);
  ASSERT_NE(config, nullptr);
  // Every field starts unset.
  EXPECT_FALSE(config->config.mode.has_value());

  EXPECT_EQ(litert_lm_speculative_decoding_config_set_mode(
                config, kLiteRtLmSpeculativeDecodingModeOn),
            kLiteRtLmStatusOk);
  EXPECT_EQ(config->config.mode, litert::lm::SpeculativeDecodingMode::kOn);
  EXPECT_EQ(litert_lm_speculative_decoding_config_set_mode(
                config, kLiteRtLmSpeculativeDecodingModeOff),
            kLiteRtLmStatusOk);
  EXPECT_EQ(config->config.mode, litert::lm::SpeculativeDecodingMode::kOff);
  EXPECT_EQ(litert_lm_speculative_decoding_config_set_mode(
                config, kLiteRtLmSpeculativeDecodingModeAdaptive),
            kLiteRtLmStatusOk);
  EXPECT_EQ(config->config.mode,
            litert::lm::SpeculativeDecodingMode::kAdaptive);

  // An invalid mode leaves the config unchanged. (3 is the only invalid value
  // representable by the enum without undefined behavior.)
  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_speculative_decoding_config_set_mode(
                config, static_cast<LiteRtLmSpeculativeDecodingMode>(3)),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              HasSubstr("Invalid speculative decoding mode"));
  EXPECT_EQ(config->config.mode,
            litert::lm::SpeculativeDecodingMode::kAdaptive);

  // A null config is rejected.
  EXPECT_EQ(litert_lm_speculative_decoding_config_set_mode(
                nullptr, kLiteRtLmSpeculativeDecodingModeOn),
            kLiteRtLmStatusInvalidArgument);

  litert_lm_speculative_decoding_config_delete(config);
}

TEST(EngineCTest, SpeculativeDecodingConfigLenience) {
  LiteRtLmSpeculativeDecodingConfig* config = nullptr;
  ASSERT_EQ(litert_lm_speculative_decoding_config_create(&config),
            kLiteRtLmStatusOk);
  EXPECT_FALSE(config->config.lenience.has_value());

  for (const float lenience : {0.0f, 0.25f, 1.0f}) {
    EXPECT_EQ(
        litert_lm_speculative_decoding_config_set_lenience(config, lenience),
        kLiteRtLmStatusOk);
    EXPECT_EQ(config->config.lenience, lenience);
  }

  // Invalid values leave the config unchanged.
  for (const float lenience :
       {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
    litert_lm_clear_last_error();
    EXPECT_EQ(
        litert_lm_speculative_decoding_config_set_lenience(config, lenience),
        kLiteRtLmStatusInvalidArgument)
        << lenience;
    EXPECT_THAT(litert_lm_get_last_error_message(),
                HasSubstr("Speculative lenience must be in [0, 1]"));
    EXPECT_EQ(config->config.lenience, 1.0f);
  }
  EXPECT_EQ(litert_lm_speculative_decoding_config_set_lenience(nullptr, 0.5f),
            kLiteRtLmStatusInvalidArgument);

  // The engine and session setters copy the lenience.
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  ASSERT_EQ(litert_lm_engine_settings_set_speculative_decoding_config(
                settings.get(), config),
            kLiteRtLmStatusOk);
  EXPECT_EQ(settings->settings->GetSpeculativeDecodingConfig().lenience, 1.0f);

  SessionConfigPtr session_config(CreateSessionConfig(),
                                  &litert_lm_session_config_delete);
  ASSERT_NE(session_config, nullptr);
  ASSERT_EQ(litert_lm_session_config_set_speculative_decoding_config(
                session_config.get(), config),
            kLiteRtLmStatusOk);
  EXPECT_EQ(session_config->config->GetSpeculativeDecodingConfig().lenience,
            1.0f);

  litert_lm_speculative_decoding_config_delete(config);
}

TEST(EngineCTest, SetUseRingbuffersLocalAttention) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "gpu_artisan",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  litert_lm_engine_settings_set_use_ringbuffers_local_attention(settings.get(),
                                                                true);
  auto config1 = settings->settings->GetMainExecutorSettings()
                     .GetBackendConfig<litert::lm::GpuArtisanConfig>();
  ASSERT_OK(config1);
  EXPECT_TRUE(config1->use_autosized_ringbuffers);

  litert_lm_engine_settings_set_use_ringbuffers_local_attention(settings.get(),
                                                                false);
  auto config2 = settings->settings->GetMainExecutorSettings()
                     .GetBackendConfig<litert::lm::GpuArtisanConfig>();
  ASSERT_OK(config2);
  EXPECT_FALSE(config2->use_autosized_ringbuffers);
}

TEST(EngineCTest, SetHeadChunkedAttentionMib) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "gpu_artisan",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  auto default_config = settings->settings->GetMainExecutorSettings()
                            .GetBackendConfig<litert::lm::GpuArtisanConfig>();
  ASSERT_OK(default_config);
  EXPECT_EQ(default_config->head_chunked_attention_mib, 0);

  EXPECT_EQ(
      litert_lm_experimental_engine_settings_set_head_chunked_attention_mib(
          settings.get(), -1),
      kLiteRtLmStatusOk);
  auto config_off = settings->settings->GetMainExecutorSettings()
                        .GetBackendConfig<litert::lm::GpuArtisanConfig>();
  ASSERT_OK(config_off);
  EXPECT_EQ(config_off->head_chunked_attention_mib, -1);

  EXPECT_EQ(
      litert_lm_experimental_engine_settings_set_head_chunked_attention_mib(
          settings.get(), 512),
      kLiteRtLmStatusOk);
  auto config_custom = settings->settings->GetMainExecutorSettings()
                           .GetBackendConfig<litert::lm::GpuArtisanConfig>();
  ASSERT_OK(config_custom);
  EXPECT_EQ(config_custom->head_chunked_attention_mib, 512);

  EXPECT_EQ(
      litert_lm_experimental_engine_settings_set_head_chunked_attention_mib(
          settings.get(), 0),
      kLiteRtLmStatusOk);
  auto config_auto = settings->settings->GetMainExecutorSettings()
                         .GetBackendConfig<litert::lm::GpuArtisanConfig>();
  ASSERT_OK(config_auto);
  EXPECT_EQ(config_auto->head_chunked_attention_mib, 0);
}

TEST(EngineCTest, SetKvCacheType) {
  const std::string task_path = "test_model_path_1";
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "gpu_artisan",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  auto default_config = settings->settings->GetMainExecutorSettings()
                            .GetBackendConfig<litert::lm::GpuArtisanConfig>();
  ASSERT_OK(default_config);
  EXPECT_EQ(default_config->kv_cache_type, litert::lm::KvCacheType::DEFAULT);

  EXPECT_EQ(litert_lm_experimental_engine_settings_set_kv_cache_type(
                settings.get(), kLiteRtLmKvCacheTypeInt8),
            kLiteRtLmStatusOk);
  auto config1 = settings->settings->GetMainExecutorSettings()
                     .GetBackendConfig<litert::lm::GpuArtisanConfig>();
  ASSERT_OK(config1);
  EXPECT_EQ(config1->kv_cache_type, litert::lm::KvCacheType::INT8);

  EXPECT_EQ(litert_lm_experimental_engine_settings_set_kv_cache_type(
                settings.get(), kLiteRtLmKvCacheTypeDefault),
            kLiteRtLmStatusOk);
  auto config2 = settings->settings->GetMainExecutorSettings()
                     .GetBackendConfig<litert::lm::GpuArtisanConfig>();
  ASSERT_OK(config2);
  EXPECT_EQ(config2->kv_cache_type, litert::lm::KvCacheType::DEFAULT);
}

TEST(EngineCTest, SetKvCacheTypeInt8WarnsAndContinuesOnNonArtisanModels) {
  for (const char* backend : {"cpu", "gpu"}) {
    SCOPED_TRACE(backend);
    EngineSettingsPtr settings(
        CreateEngineSettings("test_model_path_1", backend,
                             /* vision_backend_str */ nullptr,
                             /* audio_backend_str */ nullptr),
        &litert_lm_engine_settings_delete);
    ASSERT_NE(settings, nullptr);

    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, testing::_,
                         HasSubstr("INT8 KV cache is not supported")))
        .Times(1);
    log.StartCapturingLogs();

    EXPECT_EQ(litert_lm_experimental_engine_settings_set_kv_cache_type(
                  settings.get(), kLiteRtLmKvCacheTypeInt8),
              kLiteRtLmStatusOk);
    // DEFAULT on a non-Artisan model should not emit the warning.
    EXPECT_EQ(litert_lm_experimental_engine_settings_set_kv_cache_type(
                  settings.get(), kLiteRtLmKvCacheTypeDefault),
              kLiteRtLmStatusOk);
  }
}

TEST(EngineCTest, SetSelectedSignatures) {
  EngineSettingsPtr settings(
      CreateEngineSettings("test_model_path_1", "npu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  EXPECT_THAT(
      settings->settings->GetMainExecutorSettings().GetSelectedSignatures(),
      IsEmpty());

  const char* const signatures[] = {"prefill_1024", "decode"};
  EXPECT_EQ(litert_lm_engine_settings_set_selected_signatures(settings.get(),
                                                              signatures, 2),
            kLiteRtLmStatusOk);
  EXPECT_THAT(
      settings->settings->GetMainExecutorSettings().GetSelectedSignatures(),
      ElementsAre("prefill_1024", "decode"));

  const char* const with_null[] = {"decode", nullptr};
  EXPECT_EQ(litert_lm_engine_settings_set_selected_signatures(settings.get(),
                                                              with_null, 2),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(litert_lm_engine_settings_set_selected_signatures(settings.get(),
                                                              signatures, 0),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(litert_lm_engine_settings_set_selected_signatures(nullptr,
                                                              signatures, 2),
            kLiteRtLmStatusInvalidArgument);
  // A rejected call leaves the previous selection in place.
  EXPECT_THAT(
      settings->settings->GetMainExecutorSettings().GetSelectedSignatures(),
      ElementsAre("prefill_1024", "decode"));
}

TEST(EngineCTest, CreateSettingsFromRawFileDescriptor) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");
  int fd = open(task_path.c_str(), O_RDONLY);
  ASSERT_GE(fd, 0);
  EngineSettingsPtr settings(
      CreateEngineSettingsFromFd(fd, "cpu", /* vision_backend_str */ nullptr,
                                 /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  EXPECT_TRUE(settings->settings->GetMainExecutorSettings()
                  .GetModelAssets()
                  .HasScopedFile());
  EXPECT_FALSE(settings->settings->GetMainExecutorSettings()
                   .GetModelAssets()
                   .GetPath()
                   .ok());
}

TEST(EngineCTest, CreateSettingsFromRawFileDescriptorWithNullBackend) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");
  int fd = open(task_path.c_str(), O_RDONLY);
  ASSERT_GE(fd, 0);
  EngineSettingsPtr settings(
      CreateEngineSettingsFromFd(fd, /* backend_str */ nullptr,
                                 /* vision_backend_str */ nullptr,
                                 /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  EXPECT_EQ(settings->settings->GetMainExecutorSettings().GetBackend(),
            litert::lm::Backend::CPU);
}

TEST(EngineCTest, CreateSessionConfigWithSamplerParams) {
  SamplerParamsPtr sampler_params(CreateSamplerParams(kLiteRtLmSamplerTypeTopP),
                                  &litert_lm_sampler_params_delete);
  ASSERT_NE(sampler_params, nullptr);
  litert_lm_sampler_params_set_top_k(sampler_params.get(), 10);
  litert_lm_sampler_params_set_top_p(sampler_params.get(), 0.5f);
  litert_lm_sampler_params_set_temperature(sampler_params.get(), 0.1f);
  litert_lm_sampler_params_set_seed(sampler_params.get(), 1234);

  SessionConfigPtr config(CreateSessionConfig(),
                          &litert_lm_session_config_delete);
  ASSERT_NE(config, nullptr);
  litert_lm_session_config_set_sampler_params(config.get(),
                                              sampler_params.get());

  const auto& params = config->config->GetSamplerParams();
  EXPECT_EQ(params.k(), 10);
  EXPECT_FLOAT_EQ(params.p(), 0.5f);
  EXPECT_FLOAT_EQ(params.temperature(), 0.1f);
  EXPECT_EQ(params.seed(), 1234);
}

TEST(EngineCTest, CreateSessionConfigWithOneSamplerFieldLeavesOthersUnset) {
  SamplerParamsPtr sampler_params(
      CreateSamplerParams(kLiteRtLmSamplerTypeUnspecified),
      &litert_lm_sampler_params_delete);
  ASSERT_NE(sampler_params, nullptr);
  ASSERT_EQ(
      litert_lm_sampler_params_set_temperature(sampler_params.get(), 0.8f),
      kLiteRtLmStatusOk);
  SessionConfigPtr config(CreateSessionConfig(),
                          &litert_lm_session_config_delete);
  ASSERT_NE(config, nullptr);

  ASSERT_EQ(litert_lm_session_config_set_sampler_params(config.get(),
                                                        sampler_params.get()),
            kLiteRtLmStatusOk);

  // Unset fields keep the model's defaults when the session is created.
  const auto& params = config->config->GetSamplerParams();
  EXPECT_EQ(params.type(),
            litert::lm::proto::SamplerParameters::TYPE_UNSPECIFIED);
  EXPECT_TRUE(params.has_temperature());
  EXPECT_FLOAT_EQ(params.temperature(), 0.8f);
  EXPECT_FALSE(params.has_k());
  EXPECT_FALSE(params.has_p());
  EXPECT_FALSE(params.has_seed());
}

TEST(EngineCTest, CreateSessionConfigWithNoSamplerFieldSetLeavesAllUnset) {
  SamplerParamsPtr sampler_params(CreateSamplerParams(kLiteRtLmSamplerTypeTopK),
                                  &litert_lm_sampler_params_delete);
  ASSERT_NE(sampler_params, nullptr);
  SessionConfigPtr config(CreateSessionConfig(),
                          &litert_lm_session_config_delete);
  ASSERT_NE(config, nullptr);

  ASSERT_EQ(litert_lm_session_config_set_sampler_params(config.get(),
                                                        sampler_params.get()),
            kLiteRtLmStatusOk);

  const auto& params = config->config->GetSamplerParams();
  EXPECT_EQ(params.type(), litert::lm::proto::SamplerParameters::TOP_K);
  EXPECT_FALSE(params.has_k());
  EXPECT_FALSE(params.has_p());
  EXPECT_FALSE(params.has_temperature());
  EXPECT_FALSE(params.has_seed());
}

TEST(EngineCTest, SetSamplerParamsClearsFieldsUnsetInNewParams) {
  SamplerParamsPtr all_set(CreateSamplerParams(kLiteRtLmSamplerTypeTopP),
                           &litert_lm_sampler_params_delete);
  ASSERT_NE(all_set, nullptr);
  ASSERT_EQ(litert_lm_sampler_params_set_top_k(all_set.get(), 10),
            kLiteRtLmStatusOk);
  ASSERT_EQ(litert_lm_sampler_params_set_top_p(all_set.get(), 0.5f),
            kLiteRtLmStatusOk);
  ASSERT_EQ(litert_lm_sampler_params_set_temperature(all_set.get(), 0.1f),
            kLiteRtLmStatusOk);
  ASSERT_EQ(litert_lm_sampler_params_set_seed(all_set.get(), 1234),
            kLiteRtLmStatusOk);
  SamplerParamsPtr seed_only(
      CreateSamplerParams(kLiteRtLmSamplerTypeUnspecified),
      &litert_lm_sampler_params_delete);
  ASSERT_NE(seed_only, nullptr);
  ASSERT_EQ(litert_lm_sampler_params_set_seed(seed_only.get(), 0),
            kLiteRtLmStatusOk);
  SessionConfigPtr config(CreateSessionConfig(),
                          &litert_lm_session_config_delete);
  ASSERT_NE(config, nullptr);
  ASSERT_EQ(
      litert_lm_session_config_set_sampler_params(config.get(), all_set.get()),
      kLiteRtLmStatusOk);

  ASSERT_EQ(litert_lm_session_config_set_sampler_params(config.get(),
                                                        seed_only.get()),
            kLiteRtLmStatusOk);

  const auto& params = config->config->GetSamplerParams();
  EXPECT_EQ(params.type(),
            litert::lm::proto::SamplerParameters::TYPE_UNSPECIFIED);
  EXPECT_FALSE(params.has_k());
  EXPECT_FALSE(params.has_p());
  EXPECT_FALSE(params.has_temperature());
  EXPECT_TRUE(params.has_seed());
  EXPECT_EQ(params.seed(), 0);
}

TEST(EngineCTest, CreateSessionConfigWithNoSamplerParams) {
  SessionConfigPtr config(CreateSessionConfig(),
                          &litert_lm_session_config_delete);
  ASSERT_NE(config, nullptr);

  // Verify that the default sampler parameters are used.
  const auto& params = config->config->GetSamplerParams();
  EXPECT_EQ(params.type(),
            litert::lm::proto::SamplerParameters::TYPE_UNSPECIFIED);
}

TEST(EngineCTest, CreateSessionConfigWithApplyPromptTemplate) {
  SessionConfigPtr config(CreateSessionConfig(),
                          &litert_lm_session_config_delete);
  ASSERT_NE(config, nullptr);

  // By default, it is true.
  EXPECT_TRUE(config->config->GetApplyPromptTemplateInSession());

  litert_lm_session_config_set_apply_prompt_template(config.get(), false);
  EXPECT_FALSE(config->config->GetApplyPromptTemplateInSession());

  litert_lm_session_config_set_apply_prompt_template(config.get(), true);
  EXPECT_TRUE(config->config->GetApplyPromptTemplateInSession());
}

// The deprecated setter must keep working until it is removed.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
TEST(EngineCTest, CreateSessionConfigWithEnableSpeculativeDecoding) {
  SessionConfigPtr config(CreateSessionConfig(),
                          &litert_lm_session_config_delete);
  ASSERT_NE(config, nullptr);

  // By default, the speculative decoding mode is std::nullopt.
  EXPECT_FALSE(config->config->GetSpeculativeDecodingConfig().mode.has_value());

  litert_lm_session_config_set_enable_speculative_decoding(config.get(), true);
  EXPECT_EQ(config->config->GetSpeculativeDecodingConfig().mode,
            litert::lm::SpeculativeDecodingMode::kOn);

  litert_lm_session_config_set_enable_speculative_decoding(config.get(), false);
  EXPECT_EQ(config->config->GetSpeculativeDecodingConfig().mode,
            litert::lm::SpeculativeDecodingMode::kOff);

  // The deprecated setter and the config setter write the same mode, so the
  // last call wins.
  LiteRtLmSpeculativeDecodingConfig* speculative_decoding_config = nullptr;
  ASSERT_EQ(litert_lm_speculative_decoding_config_create(
                &speculative_decoding_config),
            kLiteRtLmStatusOk);
  ASSERT_EQ(litert_lm_speculative_decoding_config_set_mode(
                speculative_decoding_config,
                kLiteRtLmSpeculativeDecodingModeAdaptive),
            kLiteRtLmStatusOk);
  ASSERT_EQ(litert_lm_session_config_set_speculative_decoding_config(
                config.get(), speculative_decoding_config),
            kLiteRtLmStatusOk);
  litert_lm_speculative_decoding_config_delete(speculative_decoding_config);
  EXPECT_EQ(config->config->GetSpeculativeDecodingConfig().mode,
            litert::lm::SpeculativeDecodingMode::kAdaptive);
  litert_lm_session_config_set_enable_speculative_decoding(config.get(), true);
  EXPECT_EQ(config->config->GetSpeculativeDecodingConfig().mode,
            litert::lm::SpeculativeDecodingMode::kOn);
}
#pragma GCC diagnostic pop

TEST(EngineCTest, CreateSessionConfigWithSpeculativeDecodingConfig) {
  SessionConfigPtr config(CreateSessionConfig(),
                          &litert_lm_session_config_delete);
  ASSERT_NE(config, nullptr);

  // By default, the mode is not set (inherits the engine's).
  EXPECT_FALSE(config->config->GetSpeculativeDecodingConfig().mode.has_value());

  LiteRtLmSpeculativeDecodingConfig* speculative_decoding_config = nullptr;
  ASSERT_EQ(litert_lm_speculative_decoding_config_create(
                &speculative_decoding_config),
            kLiteRtLmStatusOk);
  ASSERT_EQ(
      litert_lm_speculative_decoding_config_set_mode(
          speculative_decoding_config, kLiteRtLmSpeculativeDecodingModeOn),
      kLiteRtLmStatusOk);
  EXPECT_EQ(litert_lm_session_config_set_speculative_decoding_config(
                config.get(), speculative_decoding_config),
            kLiteRtLmStatusOk);
  EXPECT_EQ(config->config->GetSpeculativeDecodingConfig().mode,
            litert::lm::SpeculativeDecodingMode::kOn);

  // The setter copies the config: later changes to it don't apply.
  ASSERT_EQ(
      litert_lm_speculative_decoding_config_set_mode(
          speculative_decoding_config, kLiteRtLmSpeculativeDecodingModeOff),
      kLiteRtLmStatusOk);
  EXPECT_EQ(config->config->GetSpeculativeDecodingConfig().mode,
            litert::lm::SpeculativeDecodingMode::kOn);
  litert_lm_speculative_decoding_config_delete(speculative_decoding_config);

  // An empty config clears the override.
  LiteRtLmSpeculativeDecodingConfig* empty_config = nullptr;
  ASSERT_EQ(litert_lm_speculative_decoding_config_create(&empty_config),
            kLiteRtLmStatusOk);
  EXPECT_EQ(litert_lm_session_config_set_speculative_decoding_config(
                config.get(), empty_config),
            kLiteRtLmStatusOk);
  EXPECT_FALSE(config->config->GetSpeculativeDecodingConfig().mode.has_value());

  // Null arguments are rejected.
  EXPECT_EQ(litert_lm_session_config_set_speculative_decoding_config(
                config.get(), nullptr),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(litert_lm_session_config_set_speculative_decoding_config(
                nullptr, empty_config),
            kLiteRtLmStatusInvalidArgument);
  litert_lm_speculative_decoding_config_delete(empty_config);
}

TEST(EngineCTest, CreateConversationConfig) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create Sampler Params.
  SamplerParamsPtr sampler_params(CreateSamplerParams(kLiteRtLmSamplerTypeTopP),
                                  &litert_lm_sampler_params_delete);
  ASSERT_NE(sampler_params, nullptr);
  litert_lm_sampler_params_set_top_k(sampler_params.get(), 10);
  litert_lm_sampler_params_set_top_p(sampler_params.get(), 0.5f);
  litert_lm_sampler_params_set_temperature(sampler_params.get(), 0.1f);
  litert_lm_sampler_params_set_seed(sampler_params.get(), 1234);
  SessionConfigPtr session_config(CreateSessionConfig(),
                                  &litert_lm_session_config_delete);
  ASSERT_NE(session_config, nullptr);
  litert_lm_session_config_set_sampler_params(session_config.get(),
                                              sampler_params.get());

  // 3. Create a Conversation Config with the Engine Handle, Session Config
  // and System Message.
  const std::string system_message =
      R"({"type":"text","text":"You are a helpful assistant."})";
  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  litert_lm_conversation_config_set_session_config(conversation_config.get(),
                                                   session_config.get());
  litert_lm_conversation_config_set_system_message(conversation_config.get(),
                                                   system_message.c_str());

  // 4. Test to see if the Conversation has the Sampler Params.
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const auto& params = conversation->conversation->GetConfig()
                           .GetSessionConfig()
                           .GetSamplerParams();
  EXPECT_EQ(params.k(), 10);
  EXPECT_FLOAT_EQ(params.p(), 0.5f);
  EXPECT_FLOAT_EQ(params.temperature(), 0.1f);
  EXPECT_EQ(params.seed(), 1234);

  // 5. Test to see if the Conversation has the correct System Message.
  const auto& preface = std::get<litert::lm::JsonPreface>(
      conversation->conversation->GetConfig().GetPreface());
  nlohmann::ordered_json message;
  message["role"] = "system";
  message["content"] = nlohmann::ordered_json::parse(system_message);
  nlohmann::ordered_json expected_messages =
      nlohmann::ordered_json::array({message});
  EXPECT_EQ(preface.messages, expected_messages);

  litert_lm_engine_settings_set_gpu_enable_metal_residency_set(settings.get(),
                                                               true);
  EXPECT_EQ(litert_lm_experimental_engine_update_gpu_enable_metal_residency_set(
                engine.get(), true),
            kLiteRtLmStatusOk);
  EXPECT_EQ(litert_lm_experimental_engine_update_gpu_enable_metal_residency_set(
                engine.get(), false),
            kLiteRtLmStatusOk);
}

TEST(EngineCTest, CreateConversationConfigWithNoSamplerParams) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create a Conversation Config with the System Message.
  const std::string system_message =
      R"({"type":"text","text":"You are a helpful assistant."})";
  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  litert_lm_conversation_config_set_system_message(conversation_config.get(),
                                                   system_message.c_str());

  // 3. Test to see if the Conversation has the correct System Message.
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const auto& preface = std::get<litert::lm::JsonPreface>(
      conversation->conversation->GetConfig().GetPreface());
  nlohmann::ordered_json message;
  message["role"] = "system";
  message["content"] = nlohmann::ordered_json::parse(system_message);
  nlohmann::ordered_json expected_messages =
      nlohmann::ordered_json::array({message});
  EXPECT_EQ(preface.messages, expected_messages);
}

TEST(EngineCTest, CreateConversationConfigWithPromptTemplate) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  const std::string custom_template = "custom template content";
  litert_lm_conversation_config_set_prompt_template(conversation_config.get(),
                                                    custom_template.c_str());

  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);
}

TEST(EngineCTest, CreateConversationConfigWithNoSamplerParamsNoSystemMessage) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create a Conversation Config with the Session Config.
  SessionConfigPtr session_config(CreateSessionConfig(),
                                  &litert_lm_session_config_delete);
  ASSERT_NE(session_config, nullptr);
  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  litert_lm_conversation_config_set_session_config(conversation_config.get(),
                                                   session_config.get());

  // 4. Test to see if the Conversation has the correct System Message.
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const auto& preface = std::get<litert::lm::JsonPreface>(
      conversation->conversation->GetConfig().GetPreface());
  EXPECT_EQ(preface.messages, nullptr);
}

TEST(EngineCTest, CreateConversationConfigWithSamplerBackend) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  SessionConfigPtr session_config(CreateSessionConfig(),
                                  &litert_lm_session_config_delete);
  ASSERT_NE(session_config, nullptr);
  session_config->config->SetSamplerBackend(litert::lm::Backend::GPU);

  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  litert_lm_conversation_config_set_session_config(conversation_config.get(),
                                                   session_config.get());

  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const auto& final_session_config =
      conversation->conversation->GetConfig().GetSessionConfig();
  EXPECT_EQ(final_session_config.GetSamplerBackend(), litert::lm::Backend::GPU);
}

TEST(EngineCTest, CreateConversationConfigWithTools) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create a Conversation Config with tools.
  const std::string tools_json = R"([
    {
      "type": "function",
      "function": {
        "name": "get_current_weather",
        "description": "Get the current weather",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string", "description": "The city and state, e.g. San Francisco, CA"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
          },
          "required": ["location"]
        }
      }
    }
  ])";

  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  litert_lm_conversation_config_set_tools(conversation_config.get(),
                                          tools_json.c_str());

  // 3. Test to see if the Conversation has the correct tools.
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const auto& preface = std::get<litert::lm::JsonPreface>(
      conversation->conversation->GetConfig().GetPreface());
  EXPECT_EQ(preface.tools, nlohmann::ordered_json::parse(tools_json));
}

TEST(EngineCTest, CreateConversationConfigWithInvalidTools) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create a Conversation Config with an invalid tools json.
  const std::string tools_json = R"({"type": "function"})";  // Not an array

  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  litert_lm_conversation_config_set_tools(conversation_config.get(),
                                          tools_json.c_str());

  // 3. Test to see if the Conversation has no tools.
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const auto& preface = std::get<litert::lm::JsonPreface>(
      conversation->conversation->GetConfig().GetPreface());
  EXPECT_TRUE(preface.tools.is_null());
}

TEST(EngineCTest, CreateConversationConfigWithEmptyToolsArray) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create a Conversation Config with an empty tools array.
  const std::string tools_json = R"([])";

  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  litert_lm_conversation_config_set_tools(conversation_config.get(),
                                          tools_json.c_str());

  // 3. Test to see if the Conversation has empty tools.
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const auto& preface = std::get<litert::lm::JsonPreface>(
      conversation->conversation->GetConfig().GetPreface());
  EXPECT_TRUE(preface.tools.is_array());
  EXPECT_TRUE(preface.tools.empty());
}

TEST(EngineCTest, CreateConversationConfigWithMalformedToolsJson) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create a Conversation Config with malformed tools json.
  const std::string tools_json = R"([{"type": "function", ...}])";

  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  litert_lm_conversation_config_set_tools(conversation_config.get(),
                                          tools_json.c_str());

  // 3. Test to see if the Conversation has no tools.
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const auto& preface = std::get<litert::lm::JsonPreface>(
      conversation->conversation->GetConfig().GetPreface());
  EXPECT_TRUE(preface.tools.is_null());
}

TEST(EngineCTest, CreateConversationConfigWithNoSystemMessage) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create Sampler Params.
  SamplerParamsPtr sampler_params(CreateSamplerParams(kLiteRtLmSamplerTypeTopP),
                                  &litert_lm_sampler_params_delete);
  ASSERT_NE(sampler_params, nullptr);
  litert_lm_sampler_params_set_top_k(sampler_params.get(), 10);
  litert_lm_sampler_params_set_top_p(sampler_params.get(), 0.5f);
  litert_lm_sampler_params_set_temperature(sampler_params.get(), 0.1f);
  litert_lm_sampler_params_set_seed(sampler_params.get(), 1234);
  SessionConfigPtr session_config(CreateSessionConfig(),
                                  &litert_lm_session_config_delete);
  ASSERT_NE(session_config, nullptr);
  litert_lm_session_config_set_sampler_params(session_config.get(),
                                              sampler_params.get());

  // 3. Create a Conversation Config with the Session Config.
  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  litert_lm_conversation_config_set_session_config(conversation_config.get(),
                                                   session_config.get());

  // 4. Test to see if the Conversation has the default Sampler Params.
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const auto& params = conversation->conversation->GetConfig()
                           .GetSessionConfig()
                           .GetSamplerParams();
  EXPECT_EQ(params.k(), 10);
  EXPECT_FLOAT_EQ(params.p(), 0.5f);
  EXPECT_FLOAT_EQ(params.temperature(), 0.1f);
  EXPECT_EQ(params.seed(), 1234);

  // 5. Test to see if the Conversation has the correct System Message.
  const auto& preface = std::get<litert::lm::JsonPreface>(
      conversation->conversation->GetConfig().GetPreface());
  EXPECT_EQ(preface.messages, nullptr);
}

TEST(EngineCTest, ThinkingConfig) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu", nullptr, nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  SessionConfigPtr session_config(CreateSessionConfig(),
                                  &litert_lm_session_config_delete);
  ASSERT_NE(session_config, nullptr);

  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  litert_lm_conversation_config_set_session_config(conversation_config.get(),
                                                   session_config.get());

  // Set thinking_config on conversation config.
  LiteRtLmThinkingConfig* thinking_config = CreateThinkingConfig();
  ASSERT_NE(thinking_config, nullptr);
  litert_lm_thinking_config_set_enable_thinking(thinking_config, true);
  litert_lm_thinking_config_set_thinking_token_budget(thinking_config, 42);
  litert_lm_conversation_config_set_thinking_config(conversation_config.get(),
                                                    thinking_config);
  litert_lm_thinking_config_delete(thinking_config);

  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  ASSERT_TRUE(
      conversation->conversation->GetConfig().thinking_config().has_value());
  EXPECT_TRUE(conversation->conversation->GetConfig()
                  .thinking_config()
                  ->enable_thinking());
  EXPECT_EQ(conversation->conversation->GetConfig()
                .thinking_config()
                ->thinking_token_budget(),
            42);

  // Test resetting thinking_config to nullptr on conversation_config.
  litert_lm_conversation_config_set_thinking_config(conversation_config.get(),
                                                    nullptr);
  EXPECT_FALSE(conversation_config->thinking_config.has_value());
}

TEST(EngineCTest, OptionalArgsThinkingConfig) {
  LiteRtLmConversationOptionalArgs* optional_args =
      CreateConversationOptionalArgs();
  ASSERT_NE(optional_args, nullptr);

  LiteRtLmThinkingConfig* thinking_config = CreateThinkingConfig();
  ASSERT_NE(thinking_config, nullptr);
  litert_lm_thinking_config_set_enable_thinking(thinking_config, false);
  litert_lm_thinking_config_set_thinking_token_budget(thinking_config, 0);
  litert_lm_conversation_optional_args_set_thinking_config(optional_args,
                                                           thinking_config);
  litert_lm_thinking_config_delete(thinking_config);

  ASSERT_TRUE(optional_args->thinking_config.has_value());
  EXPECT_FALSE(optional_args->thinking_config->enable_thinking());
  EXPECT_EQ(optional_args->thinking_config->thinking_token_budget(), 0);

  // Test resetting thinking_config to nullptr on optional_args.
  litert_lm_conversation_optional_args_set_thinking_config(optional_args,
                                                           nullptr);
  EXPECT_FALSE(optional_args->thinking_config.has_value());

  litert_lm_conversation_optional_args_delete(optional_args);
}

TEST(EngineCTest, TokenizerTest) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu", nullptr, nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  const char* text = "hello";
  TokenizeResultPtr tokenize_result(Tokenize(engine.get(), text),
                                    &litert_lm_tokenize_result_delete);
  ASSERT_NE(tokenize_result, nullptr);
  size_t num_tokens = GetOk<size_t>(litert_lm_tokenize_result_get_num_tokens,
                                    tokenize_result.get());
  EXPECT_GT(num_tokens, 0);

  const int* tokens = GetOk<const int*>(litert_lm_tokenize_result_get_tokens,
                                        tokenize_result.get());
  DetokenizeResultPtr detokenize_result(
      Detokenize(engine.get(), tokens, num_tokens),
      &litert_lm_detokenize_result_delete);
  ASSERT_NE(detokenize_result, nullptr);
  EXPECT_STREQ(GetOk<const char*>(litert_lm_detokenize_result_get_string,
                                  detokenize_result.get()),
               text);

  TokenUnionPtr start_token(GetStartToken(engine.get()),
                            &litert_lm_token_union_delete);
  if (start_token != nullptr) {
    if (GetOk<LiteRtLmTokenUnionType>(litert_lm_token_union_get_type,
                                      start_token.get()) ==
        kLiteRtLmTokenUnionTypeIds) {
      const int* ids;
      size_t num_ids;
      EXPECT_EQ(
          litert_lm_token_union_get_ids(start_token.get(), &ids, &num_ids),
          kLiteRtLmStatusOk);
      EXPECT_GT(num_ids, 0);
    } else {
      EXPECT_NE(GetOk<const char*>(litert_lm_token_union_get_string,
                                   start_token.get()),
                nullptr);
    }
  }

  TokenUnionsPtr stop_tokens(GetStopTokens(engine.get()),
                             &litert_lm_token_unions_delete);
  if (stop_tokens != nullptr) {
    size_t num_tokens =
        GetOk<size_t>(litert_lm_token_unions_get_num_tokens, stop_tokens.get());
    for (size_t i = 0; i < num_tokens; ++i) {
      const LiteRtLmTokenUnion* stop_token = GetTokenAt(stop_tokens.get(), i);
      ASSERT_NE(stop_token, nullptr);
      if (GetOk<LiteRtLmTokenUnionType>(litert_lm_token_union_get_type,
                                        stop_token) ==
          kLiteRtLmTokenUnionTypeIds) {
        const int* ids;
        size_t num_ids;
        EXPECT_EQ(litert_lm_token_union_get_ids(stop_token, &ids, &num_ids),
                  kLiteRtLmStatusOk);
        EXPECT_GT(num_ids, 0);
      } else {
        EXPECT_NE(
            GetOk<const char*>(litert_lm_token_union_get_string, stop_token),
            nullptr);
      }
    }
  }
}

TEST(EngineCTest, GenerateContent) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};
  ResponsesPtr responses(GenerateContent(session.get(), inputs, 1),
                         &litert_lm_responses_delete);
  ASSERT_NE(responses, nullptr);

  EXPECT_EQ(
      GetOk<size_t>(litert_lm_responses_get_num_candidates, responses.get()),
      1);
  const char* response_text = GetOk<const char*>(
      litert_lm_responses_get_response_text_at, responses.get(), 0);
  ASSERT_NE(response_text, nullptr);
  EXPECT_GT(strlen(response_text), 0);
}

TEST(EngineCTest, CreateSessionWithMaxOutputTokens) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // Test with max_output_tokens=1. The response length should be short (<10).
  {
    SessionConfigPtr session_config(CreateSessionConfig(),
                                    &litert_lm_session_config_delete);
    ASSERT_NE(session_config, nullptr);
    litert_lm_session_config_set_max_output_tokens(session_config.get(), 1);

    SessionPtr session(CreateSession(engine.get(), session_config.get()),
                       &litert_lm_session_delete);
    ASSERT_NE(session, nullptr);

    const char* prompt = "Hello world!";
    InputDataPtr input_data(
        CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
        &litert_lm_input_data_delete);
    ASSERT_NE(input_data, nullptr);
    const LiteRtLmInputData* inputs[] = {input_data.get()};
    ResponsesPtr responses(GenerateContent(session.get(), inputs, 1),
                           &litert_lm_responses_delete);
    ASSERT_NE(responses, nullptr);

    EXPECT_EQ(
        GetOk<size_t>(litert_lm_responses_get_num_candidates, responses.get()),
        1);
    const char* response_text = GetOk<const char*>(
        litert_lm_responses_get_response_text_at, responses.get(), 0);
    ASSERT_NE(response_text, nullptr);
    EXPECT_GT(strlen(response_text), 0);
    EXPECT_LT(strlen(response_text), 10);
  }

  // Test without max_output_tokens. The response length should be long (>=10).
  {
    SessionConfigPtr session_config(CreateSessionConfig(),
                                    &litert_lm_session_config_delete);
    ASSERT_NE(session_config, nullptr);

    SessionPtr session(CreateSession(engine.get(), session_config.get()),
                       &litert_lm_session_delete);
    ASSERT_NE(session, nullptr);

    const char* prompt = "Hello world!";
    InputDataPtr input_data(
        CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
        &litert_lm_input_data_delete);
    ASSERT_NE(input_data, nullptr);
    const LiteRtLmInputData* inputs[] = {input_data.get()};
    ResponsesPtr responses(GenerateContent(session.get(), inputs, 1),
                           &litert_lm_responses_delete);
    ASSERT_NE(responses, nullptr);

    EXPECT_EQ(
        GetOk<size_t>(litert_lm_responses_get_num_candidates, responses.get()),
        1);
    const char* response_text = GetOk<const char*>(
        litert_lm_responses_get_response_text_at, responses.get(), 0);
    ASSERT_NE(response_text, nullptr);
    EXPECT_GT(strlen(response_text), 10);
  }
}

TEST(EngineCTest, ConversationSendMessage) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  ConversationPtr conversation(CreateConversation(engine.get(),
                                                  /*config=*/nullptr),
                               &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  JsonResponsePtr response(
      ConversationSendMessage(conversation.get(), message_json,
                              /*extra_context=*/nullptr,
                              /*optional_args=*/nullptr),
      &litert_lm_json_response_delete);
  ASSERT_NE(response, nullptr);

  const char* response_str = GetResponseString(response.get());
  ASSERT_NE(response_str, nullptr);
  EXPECT_GT(strlen(response_str), 0);
  // The response also holds the end-of-turn fields of the turn.
  nlohmann::ordered_json response_json = nlohmann::ordered_json::parse(
      response_str, /*cb=*/nullptr, /*allow_exceptions=*/false);
  ASSERT_TRUE(response_json.is_object()) << response_str;
  ASSERT_TRUE(response_json["finish_reason"].is_string());
  EXPECT_THAT(response_json["finish_reason"].get<std::string>(),
              AnyOf("stop", "max_tokens"));
  EXPECT_TRUE(response_json["executor_stats"].is_object());
}

TEST(EngineCTest, ConversationRenderPreface) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);

  const char* messages_json =
      R"([{"role": "system", "content": "You are a helpful assistant."}])";
  litert_lm_conversation_config_set_messages(conversation_config.get(),
                                             messages_json);

  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const char* rendered = RenderPreface(conversation.get());
  ASSERT_NE(rendered, nullptr);
  EXPECT_THAT(rendered, HasSubstr("You are a helpful assistant."));
}

TEST(EngineCTest, ConversationSendMessageWithConfig) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create Sampler Params.
  SamplerParamsPtr sampler_params(CreateSamplerParams(kLiteRtLmSamplerTypeTopP),
                                  &litert_lm_sampler_params_delete);
  ASSERT_NE(sampler_params, nullptr);
  litert_lm_sampler_params_set_top_k(sampler_params.get(), 10);
  litert_lm_sampler_params_set_top_p(sampler_params.get(), 0.5f);
  litert_lm_sampler_params_set_temperature(sampler_params.get(), 0.1f);
  litert_lm_sampler_params_set_seed(sampler_params.get(), 1234);
  SessionConfigPtr session_config(CreateSessionConfig(),
                                  &litert_lm_session_config_delete);
  ASSERT_NE(session_config, nullptr);
  litert_lm_session_config_set_sampler_params(session_config.get(),
                                              sampler_params.get());

  // 3. Create a Conversation Config with the Session Config
  // and System Message.
  const std::string system_message =
      R"({"type":"text","text":"You are a helpful assistant."})";
  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  litert_lm_conversation_config_set_session_config(conversation_config.get(),
                                                   session_config.get());
  litert_lm_conversation_config_set_system_message(conversation_config.get(),
                                                   system_message.c_str());

  // 4. Create a Conversation with the Conversation Config.
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  // 5. Send a message to the conversation.
  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  JsonResponsePtr response(
      ConversationSendMessage(conversation.get(), message_json,
                              /*extra_context=*/nullptr,
                              /*optional_args=*/nullptr),
      &litert_lm_json_response_delete);
  ASSERT_NE(response, nullptr);

  const char* response_str = GetResponseString(response.get());
  ASSERT_NE(response_str, nullptr);
  EXPECT_GT(strlen(response_str), 0);
}

TEST(EngineCTest, ConversationSendMessageWithExtraContext) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create a Conversation Config.
  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);

  // 3. Create a Conversation with the Conversation Config.
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  // 4. Send a message to the conversation with extra context.
  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  const char* extra_context = R"({"key": "value"})";
  JsonResponsePtr response(
      ConversationSendMessage(conversation.get(), message_json,
                              /*extra_context=*/extra_context,
                              /*optional_args=*/nullptr),
      &litert_lm_json_response_delete);
  ASSERT_NE(response, nullptr);

  const char* response_str = GetResponseString(response.get());
  ASSERT_NE(response_str, nullptr);
  EXPECT_GT(strlen(response_str), 0);
}

TEST(EngineCTest, ConversationSendMessageWithOptionalArgs) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create a Conversation Config.
  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);

  // 3. Create a Conversation with the Conversation Config.
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  // 4. Create Optional Args.
  RepetitionPenaltyConfigPtr repetition_penalty_config(
      CreateRepetitionPenaltyConfig(),
      &litert_lm_repetition_penalty_config_delete);
  ASSERT_NE(repetition_penalty_config, nullptr);
  litert_lm_repetition_penalty_config_set_repetition_penalty(
      repetition_penalty_config.get(), 1.2f);
  litert_lm_repetition_penalty_config_set_presence_penalty(
      repetition_penalty_config.get(), 0.1f);
  litert_lm_repetition_penalty_config_set_frequency_penalty(
      repetition_penalty_config.get(), 0.2f);
  litert_lm_repetition_penalty_config_set_window_size(
      repetition_penalty_config.get(), 10);

  OptionalArgsPtr optional_args(CreateConversationOptionalArgs(),
                                &litert_lm_conversation_optional_args_delete);
  ASSERT_NE(optional_args, nullptr);

  NoRepeatNgramConfigPtr no_repeat_ngram_config(
      CreateNoRepeatNgramConfig(), &litert_lm_no_repeat_ngram_config_delete);
  ASSERT_NE(no_repeat_ngram_config, nullptr);
  litert_lm_no_repeat_ngram_config_set_no_repeat_ngram_size(
      no_repeat_ngram_config.get(), 3);
  litert_lm_no_repeat_ngram_config_set_window_size(no_repeat_ngram_config.get(),
                                                   10);

  SuppressTokensConfigPtr suppress_tokens_config(
      CreateSuppressTokensConfig(), &litert_lm_suppress_tokens_config_delete);
  ASSERT_NE(suppress_tokens_config, nullptr);
  int suppress_tokens[] = {10, 20, 30};
  litert_lm_suppress_tokens_config_set_suppress_tokens(
      suppress_tokens_config.get(), suppress_tokens, 3);

  litert_lm_conversation_optional_args_set_repetition_penalty_config(
      optional_args.get(), repetition_penalty_config.get());
  litert_lm_conversation_optional_args_set_no_repeat_ngram_config(
      optional_args.get(), no_repeat_ngram_config.get());
  litert_lm_conversation_optional_args_set_suppress_tokens_config(
      optional_args.get(), suppress_tokens_config.get());
  litert_lm_conversation_optional_args_set_visual_token_budget(
      optional_args.get(), 100);

  // 5. Send a message to the conversation with optional args.
  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  JsonResponsePtr response(
      ConversationSendMessage(conversation.get(), message_json,
                              /*extra_context=*/nullptr, optional_args.get()),
      &litert_lm_json_response_delete);
  ASSERT_NE(response, nullptr);

  const char* response_str = GetResponseString(response.get());
  ASSERT_NE(response_str, nullptr);
  EXPECT_GT(strlen(response_str), 0);
}

TEST(EngineCTest, ConversationSendMessageWithLlGuidance) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create a Conversation Config with constrained decoding enabled.
  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  // Setting the provider, unsetting it with kLiteRtLmConstraintProviderTypeNone
  // and setting it again must leave it set.
  ASSERT_EQ(
      litert_lm_conversation_config_set_constraint_provider(
          conversation_config.get(), kLiteRtLmConstraintProviderTypeLlGuidance),
      kLiteRtLmStatusOk);
  ASSERT_EQ(litert_lm_conversation_config_set_constraint_provider(
                conversation_config.get(), kLiteRtLmConstraintProviderTypeNone),
            kLiteRtLmStatusOk);
  ASSERT_EQ(
      litert_lm_conversation_config_set_constraint_provider(
          conversation_config.get(), kLiteRtLmConstraintProviderTypeLlGuidance),
      kLiteRtLmStatusOk);
  litert_lm_conversation_config_set_enable_constrained_decoding(
      conversation_config.get(), true);

  // 3. Create a Conversation with the Conversation Config.
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  // 4. Create Optional Args with constraint.
  OptionalArgsPtr optional_args(CreateConversationOptionalArgs(),
                                &litert_lm_conversation_optional_args_delete);
  ASSERT_NE(optional_args, nullptr);

  litert_lm_conversation_optional_args_set_constraint(
      optional_args.get(), kLiteRtLmConstraintTypeRegex, "aiedge");

  // 5. Send a message to the conversation with optional args.
  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";

  JsonResponsePtr response(
      ConversationSendMessage(conversation.get(), message_json,
                              /* extra_context */ nullptr, optional_args.get()),
      &litert_lm_json_response_delete);
  ASSERT_NE(response, nullptr);

  const char* response_str = GetResponseString(response.get());
  ASSERT_NE(response_str, nullptr);

  auto response_json = nlohmann::ordered_json::parse(response_str);
  ASSERT_TRUE(response_json.contains("content"));
  ASSERT_TRUE(response_json["content"].is_array());
  ASSERT_GE(response_json["content"].size(), 1);
  std::string text = response_json["content"][0]["text"];
  EXPECT_EQ(text, "aiedge");
}

TEST(EngineCTest, ConversationSendMessageWithUnsupportedToolChoiceFails) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create a Conversation with tools and constrained decoding enabled.
  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  ASSERT_EQ(litert_lm_conversation_config_set_tools(conversation_config.get(),
                                                    R"([{
        "type": "function",
        "function": {
          "name": "get_weather",
          "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"]
          }
        }
      }])"),
            kLiteRtLmStatusOk);
  ASSERT_EQ(litert_lm_conversation_config_set_enable_constrained_decoding(
                conversation_config.get(), true),
            kLiteRtLmStatusOk);
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  // 3. Send a message that must call a function that isn't one of the tools.
  // LLGuidance constraints reject it because the function is unknown.
  OptionalArgsPtr optional_args(CreateConversationOptionalArgs(),
                                &litert_lm_conversation_optional_args_delete);
  ASSERT_NE(optional_args, nullptr);
  ASSERT_EQ(
      litert_lm_conversation_optional_args_set_tool_choice(
          optional_args.get(),
          R"({"type": "function", "function": {"name": "unknown_function"}})"),
      kLiteRtLmStatusOk);
  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  LiteRtLmJsonResponse* response = nullptr;
  litert_lm_clear_last_error();
  EXPECT_NE(litert_lm_conversation_send_message(
                conversation.get(), message_json, /*extra_context=*/nullptr,
                optional_args.get(), &response),
            kLiteRtLmStatusOk);
  JsonResponsePtr response_ptr(response, &litert_lm_json_response_delete);
  EXPECT_EQ(response, nullptr);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("unknown_function"));
}

TEST(EngineCTest, ConversationSendMessageHasPendingMessageMultiPrefill) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 64);
  litert_lm_engine_settings_enable_benchmark(settings.get());

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  constexpr char kMultiPrefillTemplate[] =
      "{%- if not is_appending_to_prefill -%}"
      "{%- for message in messages -%}"
      "<start_of_turn>{{ message.role }}\n"
      "{%- if message.content is string -%}{{ message.content }}"
      "{%- else -%}{%- for item in message.content -%}"
      "{%- if item.type == 'text' -%}{{ item.text }}{%- endif -%}"
      "{%- endfor -%}{%- endif -%}<end_of_turn>\n"
      "{%- endfor -%}"
      "{%- else -%}"
      "{%- if is_first_part -%}<start_of_turn>{{ message.role }}\n{%- endif -%}"
      "{%- if message.content is string -%}{{ message.content }}"
      "{%- else -%}{%- for item in message.content -%}"
      "{%- if item.type == 'text' -%}{{ item.text }}{%- endif -%}"
      "{%- endfor -%}{%- endif -%}"
      "{%- if is_last_part -%}<end_of_turn>\n{%- endif -%}"
      "{%- endif -%}"
      "{%- if add_generation_prompt -%}<start_of_turn>model\n{%- endif -%}";

  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  ASSERT_EQ(litert_lm_conversation_config_set_prompt_template(
                conversation_config.get(), kMultiPrefillTemplate),
            kLiteRtLmStatusOk);

  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  OptionalArgsPtr append_args(CreateConversationOptionalArgs(),
                              &litert_lm_conversation_optional_args_delete);
  ASSERT_NE(append_args, nullptr);
  ASSERT_EQ(litert_lm_conversation_optional_args_set_has_pending_message(
                append_args.get(), true),
            kLiteRtLmStatusOk);

  // 1. Prefill first chunk without decoding.
  const char* chunk1 =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  JsonResponsePtr response1(
      ConversationSendMessage(conversation.get(), chunk1,
                              /*extra_context=*/nullptr, append_args.get()),
      &litert_lm_json_response_delete);
  ASSERT_NE(response1, nullptr);
  nlohmann::ordered_json response1_json = nlohmann::ordered_json::parse(
      GetResponseString(response1.get()), nullptr, false);
  ASSERT_TRUE(response1_json.is_object());
  EXPECT_EQ(response1_json["finish_reason"], "appended");

  size_t token_count_after_chunk1 = 0;
  ASSERT_EQ(litert_lm_conversation_get_token_count(conversation.get(),
                                                   &token_count_after_chunk1),
            kLiteRtLmStatusOk);
  EXPECT_GT(token_count_after_chunk1, 0u);

  // 2. Prefill second chunk without decoding.
  const char* chunk2 =
      R"({"role": "user", "content": [{"type": "text", "text": " world"}]})";
  JsonResponsePtr response2(
      ConversationSendMessage(conversation.get(), chunk2,
                              /*extra_context=*/nullptr, append_args.get()),
      &litert_lm_json_response_delete);
  ASSERT_NE(response2, nullptr);
  nlohmann::ordered_json response2_json = nlohmann::ordered_json::parse(
      GetResponseString(response2.get()), nullptr, false);
  ASSERT_TRUE(response2_json.is_object());
  EXPECT_EQ(response2_json["finish_reason"], "appended");

  size_t token_count_after_chunk2 = 0;
  ASSERT_EQ(litert_lm_conversation_get_token_count(conversation.get(),
                                                   &token_count_after_chunk2),
            kLiteRtLmStatusOk);
  EXPECT_GT(token_count_after_chunk2, token_count_after_chunk1);

  LiteRtLmBenchmarkInfo* raw_benchmark = nullptr;
  ASSERT_EQ(litert_lm_conversation_get_benchmark_info(conversation.get(),
                                                      &raw_benchmark),
            kLiteRtLmStatusOk);
  std::unique_ptr<LiteRtLmBenchmarkInfo,
                  decltype(&litert_lm_benchmark_info_delete)>
      benchmark_before_decode(raw_benchmark, &litert_lm_benchmark_info_delete);
  EXPECT_EQ(GetOk<size_t>(litert_lm_benchmark_info_get_num_prefill_turns,
                          benchmark_before_decode.get()),
            2u);
  EXPECT_EQ(GetOk<size_t>(litert_lm_benchmark_info_get_num_decode_turns,
                          benchmark_before_decode.get()),
            0u);

  // 3. Send final chunk with has_pending_message = false to trigger decode.
  ASSERT_EQ(litert_lm_conversation_optional_args_set_has_pending_message(
                append_args.get(), false),
            kLiteRtLmStatusOk);
  ASSERT_EQ(litert_lm_conversation_optional_args_set_max_output_tokens(
                append_args.get(), 4),
            kLiteRtLmStatusOk);
  const char* chunk3 =
      R"({"role": "user", "content": [{"type": "text", "text": "!"}]})";
  JsonResponsePtr response3(
      ConversationSendMessage(conversation.get(), chunk3,
                              /*extra_context=*/nullptr, append_args.get()),
      &litert_lm_json_response_delete);
  ASSERT_NE(response3, nullptr);
  nlohmann::ordered_json response3_json = nlohmann::ordered_json::parse(
      GetResponseString(response3.get()), nullptr, false);
  ASSERT_TRUE(response3_json.is_object());
  ASSERT_TRUE(response3_json["finish_reason"].is_string());
  EXPECT_THAT(response3_json["finish_reason"].get<std::string>(),
              AnyOf("stop", "max_tokens"));

  LiteRtLmBenchmarkInfo* raw_benchmark_after = nullptr;
  ASSERT_EQ(litert_lm_conversation_get_benchmark_info(conversation.get(),
                                                      &raw_benchmark_after),
            kLiteRtLmStatusOk);
  std::unique_ptr<LiteRtLmBenchmarkInfo,
                  decltype(&litert_lm_benchmark_info_delete)>
      benchmark_after_decode(raw_benchmark_after,
                             &litert_lm_benchmark_info_delete);
  EXPECT_EQ(GetOk<size_t>(litert_lm_benchmark_info_get_num_prefill_turns,
                          benchmark_after_decode.get()),
            3u);
  EXPECT_EQ(GetOk<size_t>(litert_lm_benchmark_info_get_num_decode_turns,
                          benchmark_after_decode.get()),
            1u);

  // A message object missing "role" is rejected with InvalidArgument.
  LiteRtLmJsonResponse* invalid_response =
      reinterpret_cast<LiteRtLmJsonResponse*>(0x1);
  EXPECT_EQ(litert_lm_conversation_send_message(
                conversation.get(),
                R"({"content": [{"type": "text", "text": "missing role"}]})",
                /*extra_context=*/nullptr, append_args.get(),
                &invalid_response),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(invalid_response, nullptr);
}

TEST(EngineCTest, ConversationSendMessageStreamHasPendingMessage) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 64);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  constexpr char kMultiPrefillTemplate[] =
      "{%- if not is_appending_to_prefill -%}"
      "{%- for message in messages -%}"
      "<start_of_turn>{{ message.role }}\n"
      "{%- for item in message.content -%}{{ item.text }}{%- endfor -%}"
      "<end_of_turn>\n{%- endfor -%}"
      "{%- else -%}"
      "{%- if is_first_part -%}<start_of_turn>{{ message.role }}\n{%- endif -%}"
      "{%- for item in message.content -%}{{ item.text }}{%- endfor -%}"
      "{%- if is_last_part -%}<end_of_turn>\n{%- endif -%}"
      "{%- endif -%}"
      "{%- if add_generation_prompt -%}<start_of_turn>model\n{%- endif -%}";

  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  ASSERT_EQ(litert_lm_conversation_config_set_prompt_template(
                conversation_config.get(), kMultiPrefillTemplate),
            kLiteRtLmStatusOk);

  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  OptionalArgsPtr append_args(CreateConversationOptionalArgs(),
                              &litert_lm_conversation_optional_args_delete);
  ASSERT_NE(append_args, nullptr);
  ASSERT_EQ(litert_lm_conversation_optional_args_set_has_pending_message(
                append_args.get(), true),
            kLiteRtLmStatusOk);

  struct StreamState {
    absl::Notification done;
    std::string finish_reason;
    std::string error;
    int text_chunks = 0;
  };
  auto callback = [](void* user_data, const LiteRtLmStreamChunk* chunk) {
    auto* state = static_cast<StreamState*>(user_data);
    const char* err = nullptr;
    EXPECT_EQ(litert_lm_stream_chunk_get_error(chunk, &err), kLiteRtLmStatusOk);
    if (err != nullptr) {
      state->error = err;
    }
    const char* text = nullptr;
    EXPECT_EQ(litert_lm_stream_chunk_get_text(chunk, &text), kLiteRtLmStatusOk);
    if (text != nullptr) {
      state->text_chunks++;
    }
    bool is_final = false;
    EXPECT_EQ(litert_lm_stream_chunk_is_final(chunk, &is_final),
              kLiteRtLmStatusOk);
    if (is_final) {
      const char* finish_reason = nullptr;
      EXPECT_EQ(litert_lm_stream_chunk_get_finish_reason(chunk, &finish_reason),
                kLiteRtLmStatusOk);
      if (finish_reason != nullptr) {
        state->finish_reason = finish_reason;
      }
      state->done.Notify();
    }
  };

  StreamState prefill_state;
  const char* chunk1 =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  ASSERT_EQ(litert_lm_conversation_send_message_stream(
                conversation.get(), chunk1, /*extra_context=*/nullptr,
                append_args.get(), callback, &prefill_state),
            kLiteRtLmStatusOk);
  ASSERT_TRUE(
      prefill_state.done.WaitForNotificationWithTimeout(absl::Seconds(30)));
  EXPECT_THAT(prefill_state.error, IsEmpty());
  EXPECT_EQ(prefill_state.text_chunks, 0);
  EXPECT_EQ(prefill_state.finish_reason, "appended");

  StreamState decode_state;
  ASSERT_EQ(litert_lm_conversation_optional_args_set_has_pending_message(
                append_args.get(), false),
            kLiteRtLmStatusOk);
  ASSERT_EQ(litert_lm_conversation_optional_args_set_max_output_tokens(
                append_args.get(), 4),
            kLiteRtLmStatusOk);
  const char* chunk2 =
      R"({"role": "user", "content": [{"type": "text", "text": " world"}]})";
  ASSERT_EQ(litert_lm_conversation_send_message_stream(
                conversation.get(), chunk2, /*extra_context=*/nullptr,
                append_args.get(), callback, &decode_state),
            kLiteRtLmStatusOk);
  ASSERT_TRUE(
      decode_state.done.WaitForNotificationWithTimeout(absl::Seconds(30)));
  EXPECT_THAT(decode_state.error, IsEmpty());
  EXPECT_GT(decode_state.text_chunks, 0);
  EXPECT_THAT(decode_state.finish_reason, AnyOf("stop", "max_tokens"));
}

TEST(EngineCTest, ConversationSendMessageHasPendingMessageUnsupportedTemplate) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  ASSERT_EQ(litert_lm_conversation_config_set_prompt_template(
                conversation_config.get(),
                "{% for message in messages %}{{ message.content[0].text }}"
                "{% endfor %}"),
            kLiteRtLmStatusOk);

  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  OptionalArgsPtr append_args(CreateConversationOptionalArgs(),
                              &litert_lm_conversation_optional_args_delete);
  ASSERT_NE(append_args, nullptr);
  ASSERT_EQ(litert_lm_conversation_optional_args_set_has_pending_message(
                append_args.get(), true),
            kLiteRtLmStatusOk);

  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  LiteRtLmJsonResponse* response = reinterpret_cast<LiteRtLmJsonResponse*>(0x1);
  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_conversation_send_message(
                conversation.get(), message_json, /*extra_context=*/nullptr,
                append_args.get(), &response),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(response, nullptr);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              HasSubstr("has_pending_message"));
}

TEST(EngineCTest, ConversationCloneNull) {
  litert_lm_clear_last_error();
  LiteRtLmConversation* cloned = reinterpret_cast<LiteRtLmConversation*>(0x1);
  const int status = litert_lm_conversation_clone(nullptr, &cloned);
  EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  EXPECT_EQ(cloned, nullptr);
}

TEST(EngineCTest, ConversationCloneSuccess) {
  // 1. Create an engine.
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  // 2. Create a Conversation.
  ConversationPtr conversation(CreateConversation(engine.get(),
                                                  /*config=*/nullptr),
                               &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  // 3. Clone the conversation.
  LiteRtLmConversation* cloned_raw = CloneConversation(conversation.get());
  if (cloned_raw == nullptr) {
    if (absl::IsUnimplemented(conversation->conversation->Clone().status())) {
      GTEST_SKIP() << "Clone is not supported by this engine.";
    }
  }
  ConversationPtr cloned_conversation(cloned_raw,
                                      &litert_lm_conversation_delete);
  ASSERT_NE(cloned_conversation, nullptr);
}

TEST(EngineCTest, SessionCloneNull) {
  litert_lm_clear_last_error();
  LiteRtLmSession* cloned = reinterpret_cast<LiteRtLmSession*>(0x1);
  const int status = litert_lm_session_clone(nullptr, &cloned);
  EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  EXPECT_EQ(cloned, nullptr);
}

TEST(EngineCTest, SessionCloneSuccess) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};
  ASSERT_EQ(litert_lm_session_run_prefill(session.get(), inputs, 1),
            kLiteRtLmStatusOk);

  LiteRtLmSession* cloned_raw = CloneSession(session.get());
  SessionPtr cloned_session(cloned_raw, &litert_lm_session_delete);
  ASSERT_NE(cloned_session, nullptr);

  ResponsesPtr orig_responses(RunDecode(session.get()),
                              &litert_lm_responses_delete);
  ASSERT_NE(orig_responses, nullptr);
  ResponsesPtr cloned_responses(RunDecode(cloned_session.get()),
                                &litert_lm_responses_delete);
  ASSERT_NE(cloned_responses, nullptr);

  const char* orig_text = GetOk<const char*>(
      litert_lm_responses_get_response_text_at, orig_responses.get(), 0);
  const char* cloned_text = GetOk<const char*>(
      litert_lm_responses_get_response_text_at, cloned_responses.get(), 0);
  ASSERT_NE(orig_text, nullptr);
  ASSERT_NE(cloned_text, nullptr);
  EXPECT_STREQ(orig_text, cloned_text);
}

struct StreamCallbackData {
  std::string response;
  std::optional<std::string> finish_reason;
  std::optional<std::string> executor_stats_json;
  // Whether a non-final chunk carried a finish reason or executor stats.
  bool non_final_end_of_turn = false;
  // Whether the final chunk carried text.
  bool final_chunk_has_text = false;
  absl::Notification done;
  absl::Status status;
};

void StreamCallback(void* callback_data, const LiteRtLmStreamChunk* chunk) {
  auto* data = static_cast<StreamCallbackData*>(callback_data);
  const char* error_msg =
      GetOk<const char*>(litert_lm_stream_chunk_get_error, chunk);
  if (error_msg) {
    const LiteRtLmStatusCode status_code = GetOk<LiteRtLmStatusCode>(
        litert_lm_stream_chunk_get_status_code, chunk);
    data->status =
        absl::Status(static_cast<absl::StatusCode>(status_code), error_msg);
  }
  const char* text = GetOk<const char*>(litert_lm_stream_chunk_get_text, chunk);
  if (text) {
    data->response.append(text);
  }
  const bool is_final = GetOk<bool>(litert_lm_stream_chunk_is_final, chunk);
  const char* finish_reason =
      GetOk<const char*>(litert_lm_stream_chunk_get_finish_reason, chunk);
  if (finish_reason) {
    data->finish_reason = finish_reason;
  }
  const char* executor_stats_json =
      GetOk<const char*>(litert_lm_stream_chunk_get_executor_stats_json, chunk);
  if (executor_stats_json) {
    data->executor_stats_json = executor_stats_json;
  }
  if (finish_reason || executor_stats_json) {
    data->non_final_end_of_turn |= !is_final;
  }
  if (is_final) {
    data->final_chunk_has_text = text != nullptr;
    data->done.Notify();
  }
}

TEST(EngineCTest, GenerateContentStream) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};
  StreamCallbackData callback_data;
  int result = litert_lm_session_generate_content_stream(
      session.get(), inputs, 1, &StreamCallback, &callback_data);
  ASSERT_EQ(result, kLiteRtLmStatusOk);

  callback_data.done.WaitForNotification();

  // This model is too small and generate random output, so the result may be
  // either success or failure due to maximum kv-cache size reached.
  EXPECT_THAT(
      callback_data.status,
      AnyOf(IsOk(), StatusIs(absl::StatusCode::kResourceExhausted,
                             HasSubstr("Max number of tokens reached."))));
  EXPECT_GT(callback_data.response.length(), 0);
  // Session streams carry no finish reason or executor stats.
  EXPECT_EQ(callback_data.finish_reason, std::nullopt);
  EXPECT_EQ(callback_data.executor_stats_json, std::nullopt);
}

// Counts the chunks of a stream that must not start.
void CountChunks(void* callback_data, const LiteRtLmStreamChunk* chunk) {
  ++*static_cast<int*>(callback_data);
}

// Expects every call that runs or changes the cancelled `session` to return
// kLiteRtLmStatusFailedPrecondition without starting any work.
void ExpectCancelledSessionRejectsCalls(LiteRtLmSession* session) {
  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};
  int chunks = 0;

  EXPECT_EQ(litert_lm_session_run_prefill(session, inputs, 1),
            kLiteRtLmStatusFailedPrecondition);
  LiteRtLmResponses* responses = nullptr;
  EXPECT_EQ(litert_lm_session_run_decode(session, &responses),
            kLiteRtLmStatusFailedPrecondition);
  EXPECT_EQ(responses, nullptr);
  EXPECT_EQ(litert_lm_session_generate_content(session, inputs, 1, &responses),
            kLiteRtLmStatusFailedPrecondition);
  EXPECT_EQ(responses, nullptr);
  const char* target_text[] = {"world"};
  EXPECT_EQ(litert_lm_session_run_text_scoring(session, target_text, 1,
                                               /*store_token_lengths=*/false,
                                               &responses),
            kLiteRtLmStatusFailedPrecondition);
  EXPECT_EQ(responses, nullptr);
  EXPECT_EQ(litert_lm_session_run_decode_async(session, &CountChunks, &chunks),
            kLiteRtLmStatusFailedPrecondition);
  EXPECT_EQ(litert_lm_session_generate_content_stream(session, inputs, 1,
                                                      &CountChunks, &chunks),
            kLiteRtLmStatusFailedPrecondition);
  LiteRtLmSession* clone = nullptr;
  EXPECT_EQ(litert_lm_session_clone(session, &clone),
            kLiteRtLmStatusFailedPrecondition);
  EXPECT_EQ(clone, nullptr);
  EXPECT_EQ(litert_lm_session_save_checkpoint(session, "label"),
            kLiteRtLmStatusFailedPrecondition);
  EXPECT_EQ(litert_lm_session_rewind_to_step(session, 0),
            kLiteRtLmStatusFailedPrecondition);
  EXPECT_EQ(chunks, 0);
}

// Expects every call that runs or changes the cancelled `conversation` to
// return kLiteRtLmStatusFailedPrecondition without starting any work.
void ExpectCancelledConversationRejectsCalls(
    LiteRtLmConversation* conversation) {
  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  LiteRtLmJsonResponse* response = nullptr;
  EXPECT_EQ(litert_lm_conversation_send_message(
                conversation, message_json, /*extra_context=*/nullptr,
                /*optional_args=*/nullptr, &response),
            kLiteRtLmStatusFailedPrecondition);
  EXPECT_EQ(response, nullptr);
  int chunks = 0;
  EXPECT_EQ(litert_lm_conversation_send_message_stream(
                conversation, message_json, /*extra_context=*/nullptr,
                /*optional_args=*/nullptr, &CountChunks, &chunks),
            kLiteRtLmStatusFailedPrecondition);
  EXPECT_EQ(chunks, 0);
  LiteRtLmConversation* clone = nullptr;
  EXPECT_EQ(litert_lm_conversation_clone(conversation, &clone),
            kLiteRtLmStatusFailedPrecondition);
  EXPECT_EQ(clone, nullptr);
  // Waiting for and reading the cancelled conversation still work.
  EXPECT_EQ(litert_lm_conversation_wait_until_done(conversation),
            kLiteRtLmStatusOk);
  size_t token_count = 0;
  EXPECT_EQ(litert_lm_conversation_get_token_count(conversation, &token_count),
            kLiteRtLmStatusOk);
}

TEST(EngineCTest, SessionGenerateContentStreamAndCancel) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 512);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  const char* prompt =
      "Hello world! Write a long essay about the history of Rome.";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};
  StreamCallbackData callback_data;
  int result = litert_lm_session_generate_content_stream(
      session.get(), inputs, 1, &StreamCallback, &callback_data);
  ASSERT_EQ(result, kLiteRtLmStatusOk);

  EXPECT_EQ(litert_lm_session_cancel_process(session.get()), kLiteRtLmStatusOk);

  callback_data.done.WaitForNotification();

  EXPECT_THAT(callback_data.status,
              StatusIs(absl::StatusCode::kCancelled, HasSubstr("CANCELLED")));
  ExpectCancelledSessionRejectsCalls(session.get());
}

TEST(EngineCTest, ConversationSendMessageStream) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  ConversationPtr conversation(CreateConversation(engine.get(),
                                                  /*config=*/nullptr),
                               &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  StreamCallbackData callback_data;
  int result = litert_lm_conversation_send_message_stream(
      conversation.get(), message_json, /*extra_context=*/nullptr,
      /*optional_args=*/nullptr, &StreamCallback, &callback_data);
  ASSERT_EQ(result, kLiteRtLmStatusOk);

  callback_data.done.WaitForNotification();
  ASSERT_THAT(callback_data.status, IsOk());
  EXPECT_GT(callback_data.response.length(), 0);
  // Only the final chunk carries the finish reason and executor stats, and it
  // has no text.
  EXPECT_FALSE(callback_data.non_final_end_of_turn);
  EXPECT_FALSE(callback_data.final_chunk_has_text);
  // The test model may run out of tokens before it stops.
  EXPECT_THAT(callback_data.finish_reason,
              Optional(AnyOf("stop", "max_tokens")));
  ASSERT_TRUE(callback_data.executor_stats_json.has_value());
  nlohmann::ordered_json executor_stats = nlohmann::ordered_json::parse(
      *callback_data.executor_stats_json, /*cb=*/nullptr,
      /*allow_exceptions=*/false);
  ASSERT_TRUE(executor_stats.is_object()) << *callback_data.executor_stats_json;
  EXPECT_TRUE(executor_stats["metrics"].is_object());
}

TEST(EngineCTest, ConversationSendMessageStreamWithExtraContext) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  ConversationPtr conversation(CreateConversation(engine.get(),
                                                  /*config=*/nullptr),
                               &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  const char* extra_context = R"({"key": "value"})";
  StreamCallbackData callback_data;
  int result = litert_lm_conversation_send_message_stream(
      conversation.get(), message_json, /*extra_context=*/extra_context,
      /*optional_args=*/nullptr, &StreamCallback, &callback_data);
  ASSERT_EQ(result, kLiteRtLmStatusOk);

  callback_data.done.WaitForNotification();
  EXPECT_GT(callback_data.response.length(), 0);
}

TEST(EngineCTest, ConversationSendMessageStreamWithOptionalArgs) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  ConversationPtr conversation(CreateConversation(engine.get(),
                                                  /*config=*/nullptr),
                               &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";

  RepetitionPenaltyConfigPtr repetition_penalty_config(
      CreateRepetitionPenaltyConfig(),
      &litert_lm_repetition_penalty_config_delete);
  ASSERT_NE(repetition_penalty_config, nullptr);
  litert_lm_repetition_penalty_config_set_repetition_penalty(
      repetition_penalty_config.get(), 1.2f);
  litert_lm_repetition_penalty_config_set_presence_penalty(
      repetition_penalty_config.get(), 0.1f);
  litert_lm_repetition_penalty_config_set_frequency_penalty(
      repetition_penalty_config.get(), 0.2f);
  litert_lm_repetition_penalty_config_set_window_size(
      repetition_penalty_config.get(), 10);

  OptionalArgsPtr optional_args(CreateConversationOptionalArgs(),
                                &litert_lm_conversation_optional_args_delete);
  ASSERT_NE(optional_args, nullptr);

  NoRepeatNgramConfigPtr no_repeat_ngram_config(
      CreateNoRepeatNgramConfig(), &litert_lm_no_repeat_ngram_config_delete);
  ASSERT_NE(no_repeat_ngram_config, nullptr);
  litert_lm_no_repeat_ngram_config_set_no_repeat_ngram_size(
      no_repeat_ngram_config.get(), 3);
  litert_lm_no_repeat_ngram_config_set_window_size(no_repeat_ngram_config.get(),
                                                   10);

  SuppressTokensConfigPtr suppress_tokens_config(
      CreateSuppressTokensConfig(), &litert_lm_suppress_tokens_config_delete);
  ASSERT_NE(suppress_tokens_config, nullptr);
  int suppress_tokens[] = {10, 20, 30};
  litert_lm_suppress_tokens_config_set_suppress_tokens(
      suppress_tokens_config.get(), suppress_tokens, 3);

  litert_lm_conversation_optional_args_set_repetition_penalty_config(
      optional_args.get(), repetition_penalty_config.get());
  litert_lm_conversation_optional_args_set_no_repeat_ngram_config(
      optional_args.get(), no_repeat_ngram_config.get());
  litert_lm_conversation_optional_args_set_suppress_tokens_config(
      optional_args.get(), suppress_tokens_config.get());
  litert_lm_conversation_optional_args_set_visual_token_budget(
      optional_args.get(), 100);

  StreamCallbackData callback_data;
  int result = litert_lm_conversation_send_message_stream(
      conversation.get(), message_json, /*extra_context=*/nullptr,
      optional_args.get(), &StreamCallback, &callback_data);
  ASSERT_EQ(result, kLiteRtLmStatusOk);

  callback_data.done.WaitForNotification();
  EXPECT_GT(callback_data.response.length(), 0);
}

TEST(EngineCTest, ConversationSendMessageStreamAndCancel) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 512);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  ConversationPtr conversation(CreateConversation(engine.get(),
                                                  /*config=*/nullptr),
                               &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  StreamCallbackData callback_data;
  int result = litert_lm_conversation_send_message_stream(
      conversation.get(), message_json, /*extra_context=*/nullptr,
      /*optional_args=*/nullptr, &StreamCallback, &callback_data);
  ASSERT_EQ(result, kLiteRtLmStatusOk);

  EXPECT_EQ(litert_lm_conversation_cancel_process(conversation.get()),
            kLiteRtLmStatusOk);

  callback_data.done.WaitForNotification();
  EXPECT_THAT(callback_data.status,
              StatusIs(absl::StatusCode::kCancelled, HasSubstr("CANCELLED")));
  ExpectCancelledConversationRejectsCalls(conversation.get());
}

TEST(EngineCTest, SessionCancelWhileIdleIsIgnored) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);
  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  EXPECT_EQ(litert_lm_session_cancel_process(session.get()), kLiteRtLmStatusOk);

  // Nothing was running, so the session stays usable.
  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};
  EXPECT_EQ(litert_lm_session_run_prefill(session.get(), inputs, 1),
            kLiteRtLmStatusOk);
  LiteRtLmSession* clone = nullptr;
  EXPECT_EQ(litert_lm_session_clone(session.get(), &clone), kLiteRtLmStatusOk);
  SessionPtr clone_ptr(clone, &litert_lm_session_delete);
  EXPECT_NE(clone, nullptr);
}

TEST(EngineCTest, SessionGenerateContentInterruptedByCancelIsCancelled) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 512);
  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);
  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  const char* prompt =
      "Hello world! Write a long essay about the history of Rome.";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};
  LiteRtLmResponses* responses = nullptr;
  LiteRtLmStatusCode status = kLiteRtLmStatusOk;
  absl::Notification started;
  std::thread generate_thread([&]() {
    started.Notify();
    status = litert_lm_session_generate_content(session.get(), inputs, 1,
                                                &responses);
  });
  started.WaitForNotification();
  absl::SleepFor(absl::Milliseconds(50));
  EXPECT_EQ(litert_lm_session_cancel_process(session.get()), kLiteRtLmStatusOk);
  generate_thread.join();
  ResponsesPtr responses_ptr(responses, &litert_lm_responses_delete);

  // The generation can end before the cancellation (e.g. on reaching the
  // maximum number of tokens), or start after it on a busy machine (then the
  // cancellation is ignored); a cancelled one returns no partial output and
  // leaves the session cancelled.
  if (status == kLiteRtLmStatusOk ||
      status == kLiteRtLmStatusResourceExhausted) {
    return;
  }
  EXPECT_EQ(status, kLiteRtLmStatusCancelled);
  EXPECT_EQ(responses, nullptr);
  ExpectCancelledSessionRejectsCalls(session.get());
}

struct EngineAndConversation {
  EnginePtr engine;
  ConversationPtr conversation;
};

EngineAndConversation CreateTestEngineAndConversation(
    int max_num_tokens = 512) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  if (settings) {
    litert_lm_engine_settings_set_max_num_tokens(settings.get(),
                                                 max_num_tokens);
  }

  EnginePtr engine(settings ? CreateEngine(settings.get()) : nullptr,
                   &litert_lm_engine_delete);

  ConversationPtr conversation(engine ? CreateConversation(engine.get(),
                                                           /*config=*/nullptr)
                                      : nullptr,
                               &litert_lm_conversation_delete);

  return {std::move(engine), std::move(conversation)};
}

TEST(EngineCTest, ConversationCancelWhileIdleIsIgnored) {
  EngineAndConversation engine_and_conversation =
      CreateTestEngineAndConversation();
  ASSERT_NE(engine_and_conversation.conversation, nullptr);

  EXPECT_EQ(litert_lm_conversation_cancel_process(
                engine_and_conversation.conversation.get()),
            kLiteRtLmStatusOk);

  // No message was in progress, so the conversation stays usable.
  LiteRtLmJsonResponse* response = nullptr;
  EXPECT_EQ(
      litert_lm_conversation_send_message(
          engine_and_conversation.conversation.get(),
          R"({"role": "user", "content": "Hello"})",
          /*extra_context=*/nullptr, /*optional_args=*/nullptr, &response),
      kLiteRtLmStatusOk);
  JsonResponsePtr response_ptr(response, &litert_lm_json_response_delete);
  EXPECT_NE(response, nullptr);
}

TEST(EngineCTest, ConversationSendMessageInterruptedByCancelIsCancelled) {
  EngineAndConversation engine_and_conversation =
      CreateTestEngineAndConversation();
  LiteRtLmConversation* conversation =
      engine_and_conversation.conversation.get();
  ASSERT_NE(conversation, nullptr);

  const char* message_json =
      R"({"role": "user", "content": "Write a long essay about Rome."})";
  LiteRtLmJsonResponse* response = nullptr;
  LiteRtLmStatusCode status = kLiteRtLmStatusOk;
  absl::Notification started;
  std::thread send_thread([&]() {
    started.Notify();
    status = litert_lm_conversation_send_message(
        conversation, message_json, /*extra_context=*/nullptr,
        /*optional_args=*/nullptr, &response);
  });
  started.WaitForNotification();
  absl::SleepFor(absl::Milliseconds(50));
  EXPECT_EQ(litert_lm_conversation_cancel_process(conversation),
            kLiteRtLmStatusOk);
  send_thread.join();
  JsonResponsePtr response_ptr(response, &litert_lm_json_response_delete);

  // The message can end before the cancellation, or start after it on a busy
  // machine (then the cancellation is ignored); a cancelled one leaves the
  // conversation cancelled.
  if (status == kLiteRtLmStatusOk) {
    return;
  }
  EXPECT_EQ(status, kLiteRtLmStatusCancelled);
  EXPECT_EQ(response, nullptr);
  ExpectCancelledConversationRejectsCalls(conversation);
}

// Stream state for the cancellation tests below.
struct CancelStreamData {
  // If set, the callback cancels it twice on the first chunk that isn't final.
  LiteRtLmSession* session_to_cancel = nullptr;
  LiteRtLmConversation* conversation_to_cancel = nullptr;
  std::atomic<bool> cancelled = false;
  std::atomic<int> final_chunks = 0;
  std::atomic<LiteRtLmStatusCode> final_status = kLiteRtLmStatusOk;
  absl::Notification done;
};

void CancelStreamCallback(void* callback_data,
                          const LiteRtLmStreamChunk* chunk) {
  auto* data = static_cast<CancelStreamData*>(callback_data);
  if (GetOk<bool>(litert_lm_stream_chunk_is_final, chunk)) {
    data->final_status.store(GetOk<LiteRtLmStatusCode>(
                                 litert_lm_stream_chunk_get_status_code, chunk),
                             std::memory_order_release);
    if (data->final_chunks.fetch_add(1, std::memory_order_acq_rel) == 0) {
      data->done.Notify();
    }
    return;
  }
  if (data->cancelled.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  if (data->session_to_cancel != nullptr) {
    EXPECT_EQ(litert_lm_session_cancel_process(data->session_to_cancel),
              kLiteRtLmStatusOk);
    EXPECT_EQ(litert_lm_session_cancel_process(data->session_to_cancel),
              kLiteRtLmStatusOk);
  }
  if (data->conversation_to_cancel != nullptr) {
    EXPECT_EQ(
        litert_lm_conversation_cancel_process(data->conversation_to_cancel),
        kLiteRtLmStatusOk);
    EXPECT_EQ(
        litert_lm_conversation_cancel_process(data->conversation_to_cancel),
        kLiteRtLmStatusOk);
  }
}

// Expects the stream of `data` to end with exactly one final chunk, with
// `status`.
void ExpectSingleFinalChunk(CancelStreamData& data, LiteRtLmStatusCode status) {
  ASSERT_TRUE(data.done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  // Leave time for a wrong second final chunk.
  absl::SleepFor(absl::Milliseconds(200));
  EXPECT_EQ(data.final_chunks.load(std::memory_order_acquire), 1);
  EXPECT_EQ(data.final_status.load(std::memory_order_acquire), status);
}

// Starts a long generation on `session` that cancels itself, twice, from the
// callback of its first chunk, and expects it to end with one final CANCELLED
// chunk.
void GenerateAndCancelFromCallback(LiteRtLmSession* session) {
  const char* prompt =
      "Hello world! Write a long essay about the history of Rome.";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};
  CancelStreamData data;
  data.session_to_cancel = session;
  ASSERT_EQ(litert_lm_session_generate_content_stream(
                session, inputs, 1, &CancelStreamCallback, &data),
            kLiteRtLmStatusOk);
  ExpectSingleFinalChunk(data, kLiteRtLmStatusCancelled);
  EXPECT_TRUE(data.cancelled.load(std::memory_order_acquire));
  // A late cancel after the stream ended changes nothing.
  EXPECT_EQ(litert_lm_session_cancel_process(session), kLiteRtLmStatusOk);
  EXPECT_EQ(data.final_chunks.load(std::memory_order_acquire), 1);
}

// Sends a message to `conversation` that cancels itself, twice, from the
// callback of its first chunk, and expects it to end with one final CANCELLED
// chunk.
void SendAndCancelFromCallback(LiteRtLmConversation* conversation) {
  CancelStreamData data;
  data.conversation_to_cancel = conversation;
  ASSERT_EQ(
      litert_lm_conversation_send_message_stream(
          conversation, R"({"role": "user", "content": "Write a long essay."})",
          /*extra_context=*/nullptr, /*optional_args=*/nullptr,
          &CancelStreamCallback, &data),
      kLiteRtLmStatusOk);
  ExpectSingleFinalChunk(data, kLiteRtLmStatusCancelled);
  EXPECT_TRUE(data.cancelled.load(std::memory_order_acquire));
  // A late cancel after the stream ended changes nothing.
  EXPECT_EQ(litert_lm_conversation_cancel_process(conversation),
            kLiteRtLmStatusOk);
  EXPECT_EQ(litert_lm_conversation_wait_until_done(conversation),
            kLiteRtLmStatusOk);
  EXPECT_EQ(data.final_chunks.load(std::memory_order_acquire), 1);
}

// Creates a session with a long generation budget on `engine`.
SessionPtr CreateTestSessionForCancel(LiteRtLmEngine* engine) {
  return SessionPtr(CreateSession(engine, /* session_config */ nullptr),
                    &litert_lm_session_delete);
}

// Uses test_lm.litertlm, whose sessions can be cloned and then generate.
EnginePtr CreateTestEngineForCancel(bool enable_benchmark = false) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  if (settings == nullptr) {
    return EnginePtr(nullptr, &litert_lm_engine_delete);
  }
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 512);
  if (enable_benchmark) {
    litert_lm_engine_settings_enable_benchmark(settings.get());
  }
  return EnginePtr(CreateEngine(settings.get()), &litert_lm_engine_delete);
}

// Expects a prefill of `session` to succeed.
void ExpectSessionWorks(LiteRtLmSession* session) {
  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};
  EXPECT_EQ(litert_lm_session_run_prefill(session, inputs, 1),
            kLiteRtLmStatusOk);
}

// Expects a short message to `conversation` to succeed.
void ExpectConversationWorks(LiteRtLmConversation* conversation) {
  OptionalArgsPtr optional_args(CreateConversationOptionalArgs(),
                                &litert_lm_conversation_optional_args_delete);
  ASSERT_NE(optional_args, nullptr);
  ASSERT_EQ(litert_lm_conversation_optional_args_set_max_output_tokens(
                optional_args.get(), 4),
            kLiteRtLmStatusOk);
  LiteRtLmJsonResponse* response = nullptr;
  EXPECT_EQ(litert_lm_conversation_send_message(
                conversation, R"({"role": "user", "content": "Hello"})",
                /*extra_context=*/nullptr, optional_args.get(), &response),
            kLiteRtLmStatusOk);
  JsonResponsePtr response_ptr(response, &litert_lm_json_response_delete);
  EXPECT_NE(response, nullptr);
}

TEST(EngineCTest, SessionCancelFromStreamCallbackEndsStreamAndKillsSession) {
  EnginePtr engine = CreateTestEngineForCancel(/*enable_benchmark=*/true);
  ASSERT_NE(engine, nullptr);
  SessionPtr session = CreateTestSessionForCancel(engine.get());
  ASSERT_NE(session, nullptr);

  GenerateAndCancelFromCallback(session.get());

  ExpectCancelledSessionRejectsCalls(session.get());
  // Reading the state of the cancelled session still works.
  LiteRtLmBenchmarkInfo* benchmark_info = nullptr;
  EXPECT_EQ(
      litert_lm_session_get_benchmark_info(session.get(), &benchmark_info),
      kLiteRtLmStatusOk);
  litert_lm_benchmark_info_delete(benchmark_info);
}

TEST(EngineCTest, SessionCancelOnCloneLeavesSourceUsable) {
  EnginePtr engine = CreateTestEngineForCancel();
  ASSERT_NE(engine, nullptr);
  SessionPtr source = CreateTestSessionForCancel(engine.get());
  ASSERT_NE(source, nullptr);
  ExpectSessionWorks(source.get());
  LiteRtLmSession* clone = nullptr;
  ASSERT_EQ(litert_lm_session_clone(source.get(), &clone), kLiteRtLmStatusOk);
  SessionPtr clone_ptr(clone, &litert_lm_session_delete);

  GenerateAndCancelFromCallback(clone);
  ExpectCancelledSessionRejectsCalls(clone);

  // The source and a new clone of it still work.
  ExpectSessionWorks(source.get());
  LiteRtLmSession* new_clone = nullptr;
  ASSERT_EQ(litert_lm_session_clone(source.get(), &new_clone),
            kLiteRtLmStatusOk);
  SessionPtr new_clone_ptr(new_clone, &litert_lm_session_delete);
  ExpectSessionWorks(new_clone);
}

TEST(EngineCTest, SessionCancelOnSourceLeavesEarlierCloneUsable) {
  EnginePtr engine = CreateTestEngineForCancel();
  ASSERT_NE(engine, nullptr);
  SessionPtr source = CreateTestSessionForCancel(engine.get());
  ASSERT_NE(source, nullptr);
  ExpectSessionWorks(source.get());
  LiteRtLmSession* clone = nullptr;
  ASSERT_EQ(litert_lm_session_clone(source.get(), &clone), kLiteRtLmStatusOk);
  SessionPtr clone_ptr(clone, &litert_lm_session_delete);

  GenerateAndCancelFromCallback(source.get());
  ExpectCancelledSessionRejectsCalls(source.get());

  // The earlier clone still works.
  ExpectSessionWorks(clone);
}

TEST(EngineCTest, SessionStreamsGetOneFinalChunkWhenCancelled) {
  EnginePtr engine = CreateTestEngineForCancel();
  ASSERT_NE(engine, nullptr);
  SessionPtr session = CreateTestSessionForCancel(engine.get());
  ASSERT_NE(session, nullptr);
  const char* prompt =
      "Hello world! Write a long essay about the history of Rome.";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};
  ASSERT_EQ(litert_lm_session_run_prefill(session.get(), inputs, 1),
            kLiteRtLmStatusOk);

  // A running decode, a generation queued after it, and a decode queued after
  // that generation's prefill, which ends as a dependent-task-cancelled task.
  CancelStreamData decode;
  ASSERT_EQ(litert_lm_session_run_decode_async(session.get(),
                                               &CancelStreamCallback, &decode),
            kLiteRtLmStatusOk);
  CancelStreamData generate;
  ASSERT_EQ(litert_lm_session_generate_content_stream(
                session.get(), inputs, 1, &CancelStreamCallback, &generate),
            kLiteRtLmStatusOk);
  CancelStreamData dependent_decode;
  ASSERT_EQ(litert_lm_session_run_decode_async(
                session.get(), &CancelStreamCallback, &dependent_decode),
            kLiteRtLmStatusOk);
  EXPECT_EQ(litert_lm_session_cancel_process(session.get()), kLiteRtLmStatusOk);

  ExpectSingleFinalChunk(decode, kLiteRtLmStatusCancelled);
  ExpectSingleFinalChunk(generate, kLiteRtLmStatusCancelled);
  ExpectSingleFinalChunk(dependent_decode, kLiteRtLmStatusCancelled);
  ExpectCancelledSessionRejectsCalls(session.get());
}

TEST(EngineCTest,
     ConversationCancelFromStreamCallbackEndsStreamAndKillsConversation) {
  EnginePtr engine = CreateTestEngineForCancel(/*enable_benchmark=*/true);
  ASSERT_NE(engine, nullptr);
  ConversationPtr conversation(CreateConversation(engine.get(),
                                                  /*config=*/nullptr),
                               &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  SendAndCancelFromCallback(conversation.get());

  ExpectCancelledConversationRejectsCalls(conversation.get());
  // Reading the state of the cancelled conversation still works.
  LiteRtLmBenchmarkInfo* benchmark_info = nullptr;
  EXPECT_EQ(litert_lm_conversation_get_benchmark_info(conversation.get(),
                                                      &benchmark_info),
            kLiteRtLmStatusOk);
  litert_lm_benchmark_info_delete(benchmark_info);
}

TEST(EngineCTest, ConversationCancelOnCloneLeavesSourceUsable) {
  EnginePtr engine = CreateTestEngineForCancel();
  ASSERT_NE(engine, nullptr);
  ConversationPtr source_ptr(CreateConversation(engine.get(),
                                                /*config=*/nullptr),
                             &litert_lm_conversation_delete);
  LiteRtLmConversation* source = source_ptr.get();
  ASSERT_NE(source, nullptr);
  LiteRtLmConversation* clone = nullptr;
  ASSERT_EQ(litert_lm_conversation_clone(source, &clone), kLiteRtLmStatusOk);
  ConversationPtr clone_ptr(clone, &litert_lm_conversation_delete);

  SendAndCancelFromCallback(clone);
  ExpectCancelledConversationRejectsCalls(clone);

  // The source and a new clone of it still work.
  ExpectConversationWorks(source);
  LiteRtLmConversation* new_clone = nullptr;
  ASSERT_EQ(litert_lm_conversation_clone(source, &new_clone),
            kLiteRtLmStatusOk);
  ConversationPtr new_clone_ptr(new_clone, &litert_lm_conversation_delete);
  ExpectConversationWorks(new_clone);
}

TEST(EngineCTest, ConversationCancelOnSourceLeavesEarlierCloneUsable) {
  EnginePtr engine = CreateTestEngineForCancel();
  ASSERT_NE(engine, nullptr);
  ConversationPtr source_ptr(CreateConversation(engine.get(),
                                                /*config=*/nullptr),
                             &litert_lm_conversation_delete);
  LiteRtLmConversation* source = source_ptr.get();
  ASSERT_NE(source, nullptr);
  LiteRtLmConversation* clone = nullptr;
  ASSERT_EQ(litert_lm_conversation_clone(source, &clone), kLiteRtLmStatusOk);
  ConversationPtr clone_ptr(clone, &litert_lm_conversation_delete);

  SendAndCancelFromCallback(source);
  ExpectCancelledConversationRejectsCalls(source);

  // The earlier clone still works.
  ExpectConversationWorks(clone);
}

TEST(EngineCTest, ConversationSendMessageStreamAndWaitUntilDone) {
  auto [engine, conversation] = CreateTestEngineAndConversation();
  ASSERT_NE(engine, nullptr);
  ASSERT_NE(conversation, nullptr);

  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  StreamCallbackData callback_data;
  int result = litert_lm_conversation_send_message_stream(
      conversation.get(), message_json, /*extra_context=*/nullptr,
      /*optional_args=*/nullptr, &StreamCallback, &callback_data);
  ASSERT_EQ(result, kLiteRtLmStatusOk);

  EXPECT_EQ(litert_lm_conversation_wait_until_done(conversation.get()),
            kLiteRtLmStatusOk);

  // The stream has completed by the time the wait returns.
  EXPECT_TRUE(callback_data.done.HasBeenNotified());
  EXPECT_THAT(callback_data.response, Not(IsEmpty()));
}

TEST(EngineCTest, ConversationWaitUntilDoneWithInvalidConversationFails) {
  EXPECT_EQ(litert_lm_conversation_wait_until_done(/*conversation=*/nullptr),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_STREQ(litert_lm_get_last_error_message(), "Invalid conversation.");
}

TEST(EngineCTest, ConversationWaitUntilDonePropagatesError) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 512);

  ConversationPtr conversation(nullptr, &litert_lm_conversation_delete);
  {
    EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
    ASSERT_NE(engine, nullptr);

    conversation.reset(CreateConversation(engine.get(), /*config=*/nullptr));
    ASSERT_NE(conversation, nullptr);
  }
  // The engine has been deleted, so the underlying execution manager is no
  // longer available. WaitUntilDone() must propagate this error.
  EXPECT_EQ(litert_lm_conversation_wait_until_done(conversation.get()),
            kLiteRtLmStatusFailedPrecondition);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              HasSubstr("Execution manager is not available."));
}

TEST(EngineCTest, ConversationWaitUntilDoneOnIdleConversationSucceeds) {
  auto [engine, conversation] = CreateTestEngineAndConversation();
  ASSERT_NE(engine, nullptr);
  ASSERT_NE(conversation, nullptr);

  EXPECT_EQ(litert_lm_conversation_wait_until_done(conversation.get()),
            kLiteRtLmStatusOk);
}

using BenchmarkInfoPtr =
    std::unique_ptr<LiteRtLmBenchmarkInfo,
                    decltype(&litert_lm_benchmark_info_delete)>;

TEST(EngineCTest, Benchmark) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);
  litert_lm_engine_settings_enable_benchmark(settings.get());

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};
  ResponsesPtr responses(GenerateContent(session.get(), inputs, 1),
                         &litert_lm_responses_delete);
  ASSERT_NE(responses, nullptr);

  BenchmarkInfoPtr benchmark_info(GetBenchmarkInfo(session.get()),
                                  &litert_lm_benchmark_info_delete);
  ASSERT_NE(benchmark_info, nullptr);

  EXPECT_GT(GetOk<double>(litert_lm_benchmark_info_get_time_to_first_token,
                          benchmark_info.get()),
            0.0);
  const double total_init_time_in_second =
      GetOk<double>(litert_lm_benchmark_info_get_total_init_time_in_second,
                    benchmark_info.get());
  EXPECT_GT(total_init_time_in_second, 0.0);
  const double init_to_first_token_in_second = GetOk<double>(
      litert_lm_benchmark_info_get_init_to_first_token_time_in_second,
      benchmark_info.get());
  EXPECT_GT(init_to_first_token_in_second, total_init_time_in_second);
  // The engine creation time only: "Init Total" already contains the other
  // engine creation phases, and session creation ("Init Session") is left out.
  const auto& init_phases = benchmark_info->benchmark_info.GetInitPhases();
  ASSERT_TRUE(init_phases.contains("Init Session"));
  ASSERT_TRUE(init_phases.contains("Init Total"));
  EXPECT_DOUBLE_EQ(total_init_time_in_second,
                   absl::ToDoubleSeconds(init_phases.at("Init Total")));
  const size_t num_prefill_turns = GetOk<size_t>(
      litert_lm_benchmark_info_get_num_prefill_turns, benchmark_info.get());
  EXPECT_GT(num_prefill_turns, 0u);
  for (size_t i = 0; i < num_prefill_turns; ++i) {
    EXPECT_GT(GetOk<size_t>(litert_lm_benchmark_info_get_prefill_token_count_at,
                            benchmark_info.get(), i),
              0u);

    EXPECT_GT(
        GetOk<double>(litert_lm_benchmark_info_get_prefill_tokens_per_sec_at,
                      benchmark_info.get(), i),
        0.0);
  }
  const size_t num_decode_turns = GetOk<size_t>(
      litert_lm_benchmark_info_get_num_decode_turns, benchmark_info.get());
  EXPECT_GT(num_decode_turns, 0u);
  for (size_t i = 0; i < num_decode_turns; ++i) {
    EXPECT_GT(GetOk<size_t>(litert_lm_benchmark_info_get_decode_token_count_at,
                            benchmark_info.get(), i),
              0u);

    EXPECT_GT(
        GetOk<double>(litert_lm_benchmark_info_get_decode_tokens_per_sec_at,
                      benchmark_info.get(), i),
        0.0);
  }
  // The engine uses the requested max number of tokens.
  EXPECT_EQ(GetOk<int>(litert_lm_benchmark_info_get_max_num_tokens,
                       benchmark_info.get()),
            16);

  // Turn indices past the end are rejected, and scalar out-parameters are left
  // untouched.
  const auto expect_out_of_range = [](const char* name, int status) {
    SCOPED_TRACE(name);
    EXPECT_EQ(status, kLiteRtLmStatusOutOfRange);
    EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  };
  size_t token_count = 77;
  double tokens_per_sec = -7.0;
  litert_lm_clear_last_error();
  expect_out_of_range(
      "prefill_token_count_at",
      litert_lm_benchmark_info_get_prefill_token_count_at(
          benchmark_info.get(), num_prefill_turns, &token_count));
  litert_lm_clear_last_error();
  expect_out_of_range(
      "prefill_tokens_per_sec_at",
      litert_lm_benchmark_info_get_prefill_tokens_per_sec_at(
          benchmark_info.get(), num_prefill_turns, &tokens_per_sec));
  litert_lm_clear_last_error();
  expect_out_of_range(
      "decode_token_count_at",
      litert_lm_benchmark_info_get_decode_token_count_at(
          benchmark_info.get(), num_decode_turns, &token_count));
  litert_lm_clear_last_error();
  expect_out_of_range("decode_tokens_per_sec_at",
                      litert_lm_benchmark_info_get_decode_tokens_per_sec_at(
                          benchmark_info.get(),
                          // Doesn't fit in BenchmarkInfo's int index.
                          std::numeric_limits<size_t>::max(), &tokens_per_sec));
  EXPECT_EQ(token_count, 77u);
  EXPECT_EQ(tokens_per_sec, -7.0);
}

TEST(EngineCTest, RunPrefillSuccess) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};

  int prefill_result = litert_lm_session_run_prefill(session.get(), inputs, 1);
  EXPECT_EQ(prefill_result, kLiteRtLmStatusOk);
}

TEST(EngineCTest, RunPrefillAndDecode) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};

  litert_lm_session_run_prefill(session.get(), inputs, 1);

  ResponsesPtr responses(RunDecode(session.get()), &litert_lm_responses_delete);
  ASSERT_NE(responses, nullptr);

  EXPECT_EQ(
      GetOk<size_t>(litert_lm_responses_get_num_candidates, responses.get()),
      1);
  const char* response_text = GetOk<const char*>(
      litert_lm_responses_get_response_text_at, responses.get(), 0);
  ASSERT_NE(response_text, nullptr);
  EXPECT_GT(strlen(response_text), 0);
}

TEST(EngineCTest, RunPrefillAndDecodeWithGreedyAndTopKSamplerTypes) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};

  const auto run_session_with_params =
      [&](const LiteRtLmSamplerParams* params) -> std::string {
    SessionConfigPtr session_config(CreateSessionConfig(),
                                    &litert_lm_session_config_delete);
    EXPECT_NE(session_config, nullptr);
    EXPECT_EQ(litert_lm_session_config_set_sampler_params(session_config.get(),
                                                          params),
              kLiteRtLmStatusOk);
    SessionPtr session(CreateSession(engine.get(), session_config.get()),
                       &litert_lm_session_delete);
    if (session == nullptr) {
      return "";
    }
    EXPECT_EQ(litert_lm_session_run_prefill(session.get(), inputs, 1),
              kLiteRtLmStatusOk);
    ResponsesPtr responses(RunDecode(session.get()),
                           &litert_lm_responses_delete);
    if (responses == nullptr) {
      return "";
    }
    const char* text = GetOk<const char*>(
        litert_lm_responses_get_response_text_at, responses.get(), 0);
    return text != nullptr ? std::string(text) : "";
  };

  // Greedy sampling works with no field set.
  SamplerParamsPtr greedy_params(
      CreateSamplerParams(kLiteRtLmSamplerTypeGreedy),
      &litert_lm_sampler_params_delete);
  ASSERT_NE(greedy_params, nullptr);
  const std::string greedy_text = run_session_with_params(greedy_params.get());
  EXPECT_FALSE(greedy_text.empty()) << litert_lm_get_last_error_message();

  // Top-K sampling works without setting top_p, including on an engine that
  // already initialized its sampler for an earlier session.
  SamplerParamsPtr top_k_params(CreateSamplerParams(kLiteRtLmSamplerTypeTopK),
                                &litert_lm_sampler_params_delete);
  ASSERT_NE(top_k_params, nullptr);
  EXPECT_EQ(litert_lm_sampler_params_set_top_k(top_k_params.get(), 1),
            kLiteRtLmStatusOk);
  EXPECT_EQ(litert_lm_sampler_params_set_temperature(top_k_params.get(), 0.8f),
            kLiteRtLmStatusOk);
  const std::string top_k_text = run_session_with_params(top_k_params.get());
  EXPECT_FALSE(top_k_text.empty()) << litert_lm_get_last_error_message();
  EXPECT_EQ(top_k_text, greedy_text);

  // Top-K with top_k > 1 exercises p = 1.0f normalization and sampler growth.
  EXPECT_EQ(litert_lm_sampler_params_set_top_k(top_k_params.get(), 5),
            kLiteRtLmStatusOk);
  EXPECT_EQ(litert_lm_sampler_params_set_seed(top_k_params.get(), 0),
            kLiteRtLmStatusOk);
  const std::string top_k5_text = run_session_with_params(top_k_params.get());
  EXPECT_FALSE(top_k5_text.empty()) << litert_lm_get_last_error_message();

  // Fields left unset keep the model's defaults, so Top-K and Top-P work
  // without setting top_k, and the unspecified type accepts a single field.
  for (const LiteRtLmSamplerType sampler_type :
       {kLiteRtLmSamplerTypeTopK, kLiteRtLmSamplerTypeTopP,
        kLiteRtLmSamplerTypeUnspecified}) {
    SCOPED_TRACE(sampler_type);
    SamplerParamsPtr temperature_only(CreateSamplerParams(sampler_type),
                                      &litert_lm_sampler_params_delete);
    ASSERT_NE(temperature_only, nullptr);
    ASSERT_EQ(
        litert_lm_sampler_params_set_temperature(temperature_only.get(), 0.8f),
        kLiteRtLmStatusOk);
    const std::string text = run_session_with_params(temperature_only.get());
    EXPECT_FALSE(text.empty()) << litert_lm_get_last_error_message();
  }

  // Top-K and Top-P with an explicitly set non-positive k are rejected up front
  // at session creation rather than failing lazily on the first decode step.
  for (const LiteRtLmSamplerType sampler_type :
       {kLiteRtLmSamplerTypeTopK, kLiteRtLmSamplerTypeTopP}) {
    SCOPED_TRACE(sampler_type);
    SamplerParamsPtr invalid_params(CreateSamplerParams(sampler_type),
                                    &litert_lm_sampler_params_delete);
    ASSERT_NE(invalid_params, nullptr);
    ASSERT_EQ(litert_lm_sampler_params_set_top_k(invalid_params.get(), 0),
              kLiteRtLmStatusOk);
    if (sampler_type == kLiteRtLmSamplerTypeTopP) {
      ASSERT_EQ(litert_lm_sampler_params_set_top_p(invalid_params.get(), 0.8f),
                kLiteRtLmStatusOk);
      ASSERT_EQ(
          litert_lm_sampler_params_set_temperature(invalid_params.get(), 0.7f),
          kLiteRtLmStatusOk);
    }
    SessionConfigPtr invalid_config(CreateSessionConfig(),
                                    &litert_lm_session_config_delete);
    ASSERT_NE(invalid_config, nullptr);
    ASSERT_EQ(litert_lm_session_config_set_sampler_params(invalid_config.get(),
                                                          invalid_params.get()),
              kLiteRtLmStatusOk);
    LiteRtLmSession* invalid_session = nullptr;
    const int create_status = litert_lm_engine_create_session(
        engine.get(), invalid_config.get(), &invalid_session);
    EXPECT_EQ(create_status, kLiteRtLmStatusInvalidArgument);
    litert_lm_session_delete(invalid_session);
  }
}

TEST(EngineCTest, TextScoringBasic) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};

  litert_lm_session_run_prefill(session.get(), inputs, 1);

  const char* target_texts[] = {"apple"};
  ResponsesPtr responses(RunTextScoring(session.get(), target_texts, 1,
                                        /*store_token_lengths=*/true),
                         &litert_lm_responses_delete);
  ASSERT_NE(responses, nullptr);

  EXPECT_EQ(
      GetOk<size_t>(litert_lm_responses_get_num_candidates, responses.get()),
      1);
}

TEST(EngineCTest, TextScoringVerifyScores) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};

  litert_lm_session_run_prefill(session.get(), inputs, 1);

  const char* target_texts[] = {"apple"};
  ResponsesPtr responses(RunTextScoring(session.get(), target_texts, 1,
                                        /*store_token_lengths=*/true),
                         &litert_lm_responses_delete);
  ASSERT_NE(responses, nullptr);

  EXPECT_TRUE(
      GetOk<bool>(litert_lm_responses_has_score_at, responses.get(), 0));
  float score = 0.0f;
  EXPECT_EQ(litert_lm_responses_get_score_at(responses.get(), 0, &score),
            kLiteRtLmStatusOk);
}

TEST(EngineCTest, TextScoringVerifyTokenLengths) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};

  litert_lm_session_run_prefill(session.get(), inputs, 1);

  const char* target_texts[] = {"apple"};
  ResponsesPtr responses(RunTextScoring(session.get(), target_texts, 1,
                                        /*store_token_lengths=*/true),
                         &litert_lm_responses_delete);
  ASSERT_NE(responses, nullptr);

  EXPECT_TRUE(
      GetOk<bool>(litert_lm_responses_has_token_length_at, responses.get(), 0));
  EXPECT_GT(GetOk<size_t>(litert_lm_responses_get_token_length_at,
                          responses.get(), 0),
            0);
}

TEST(EngineCTest, ConversationOptionalArgsTest) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm.litertlm");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  ConversationPtr conversation(CreateConversation(engine.get(),
                                                  /*config=*/nullptr),
                               &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  OptionalArgsPtr optional_args(CreateConversationOptionalArgs(),
                                &litert_lm_conversation_optional_args_delete);
  ASSERT_NE(optional_args, nullptr);
  litert_lm_conversation_optional_args_set_max_output_tokens(
      optional_args.get(), 1);

  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  JsonResponsePtr response(
      ConversationSendMessage(conversation.get(), message_json,
                              /*extra_context=*/nullptr, optional_args.get()),
      &litert_lm_json_response_delete);
  ASSERT_NE(response, nullptr);

  const char* response_str = GetResponseString(response.get());
  ASSERT_NE(response_str, nullptr);
  EXPECT_GT(strlen(response_str), 0);
  // Since max_output_tokens is 1, the response should be very short.
  auto response_json = nlohmann::ordered_json::parse(response_str);
  std::string text = response_json["content"][0]["text"];
  EXPECT_GT(text.length(), 0);
  EXPECT_LT(text.length(), 5);
  EXPECT_EQ(text, "\xE6\xB2\xBF");
}

// LiteRtLmInputDataType values are part of the ABI and must never change.
TEST(EngineCTest, InputDataTypeValuesAreStable) {
  static_assert(kLiteRtLmInputDataTypeText == 0);
  static_assert(kLiteRtLmInputDataTypeImage == 1);
  static_assert(kLiteRtLmInputDataTypeImageEnd == 2);
  static_assert(kLiteRtLmInputDataTypeAudio == 3);
  static_assert(kLiteRtLmInputDataTypeAudioEnd == 4);
}

TEST(EngineCErrorTest, InputDataCreateUnknownTypeSetsError) {
  litert_lm_clear_last_error();
  LiteRtLmInputData* input_data = reinterpret_cast<LiteRtLmInputData*>(0x1);
  // 7 is within the enum's value range but is not a declared enumerator.
  EXPECT_EQ(litert_lm_input_data_create(static_cast<LiteRtLmInputDataType>(7),
                                        "a", 1, &input_data),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(input_data, nullptr);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("Unknown LiteRtLmInputDataType"));
}

TEST(EngineCErrorTest, InputDataCreateNullDataWithSizeSetsError) {
  litert_lm_clear_last_error();
  LiteRtLmInputData* input_data = reinterpret_cast<LiteRtLmInputData*>(0x1);
  EXPECT_EQ(litert_lm_input_data_create(kLiteRtLmInputDataTypeText, nullptr, 4,
                                        &input_data),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(input_data, nullptr);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("data must not be NULL"));
}

TEST(EngineCErrorTest, CreateSucceedsAndReturnsHandleThroughOutParam) {
  LiteRtLmInputData* input_data = nullptr;
  ASSERT_EQ(litert_lm_input_data_create(kLiteRtLmInputDataTypeText, "a", 1,
                                        &input_data),
            kLiteRtLmStatusOk);
  EXPECT_NE(input_data, nullptr);
  litert_lm_input_data_delete(input_data);

  LiteRtLmSessionConfig* session_config = nullptr;
  ASSERT_EQ(litert_lm_session_config_create(&session_config),
            kLiteRtLmStatusOk);
  EXPECT_NE(session_config, nullptr);
  litert_lm_session_config_delete(session_config);

  LiteRtLmEngineSettings* settings = nullptr;
  ASSERT_EQ(litert_lm_engine_settings_create("test_model_path_1", "cpu",
                                             /*vision_backend_str=*/nullptr,
                                             /*audio_backend_str=*/nullptr,
                                             &settings),
            kLiteRtLmStatusOk);
  EXPECT_NE(settings, nullptr);
  litert_lm_engine_settings_delete(settings);
}

TEST(EngineCErrorTest, CreateWithNullOutParamReturnsInvalidArgument) {
  const auto expect_invalid_out_param = [](int status) {
    EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
    EXPECT_THAT(litert_lm_get_last_error_message(),
                testing::HasSubstr("must not be NULL"));
    litert_lm_clear_last_error();
  };
  litert_lm_clear_last_error();
  expect_invalid_out_param(
      litert_lm_sampler_params_create(kLiteRtLmSamplerTypeTopK, nullptr));
  expect_invalid_out_param(litert_lm_session_config_create(nullptr));
  expect_invalid_out_param(litert_lm_repetition_penalty_config_create(nullptr));
  expect_invalid_out_param(litert_lm_no_repeat_ngram_config_create(nullptr));
  expect_invalid_out_param(litert_lm_suppress_tokens_config_create(nullptr));
  expect_invalid_out_param(litert_lm_input_data_create(
      kLiteRtLmInputDataTypeText, "a", 1, /*out_input_data=*/nullptr));
  expect_invalid_out_param(litert_lm_engine_settings_create(
      "test_model_path_1", "cpu", /*vision_backend_str=*/nullptr,
      /*audio_backend_str=*/nullptr, /*out_settings=*/nullptr));
  expect_invalid_out_param(
      litert_lm_engine_settings_create_from_raw_file_descriptor(
          /*fd=*/-1, "cpu", /*vision_backend_str=*/nullptr,
          /*audio_backend_str=*/nullptr, /*out_settings=*/nullptr));
  expect_invalid_out_param(
      litert_lm_engine_create(/*settings=*/nullptr, /*out_engine=*/nullptr));
  expect_invalid_out_param(litert_lm_engine_create_session(
      /*engine=*/nullptr, /*config=*/nullptr, /*out_session=*/nullptr));
  expect_invalid_out_param(litert_lm_session_clone(
      /*session=*/nullptr, /*out_session=*/nullptr));
}

TEST(EngineCErrorTest, EngineSettingsCreateFailureSetsLastError) {
  litert_lm_clear_last_error();
  LiteRtLmEngineSettings* settings =
      reinterpret_cast<LiteRtLmEngineSettings*>(0x1);
  const int status = litert_lm_engine_settings_create(
      "test_model_path_1", "not_a_backend", /*vision_backend_str=*/nullptr,
      /*audio_backend_str=*/nullptr, &settings);
  EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  EXPECT_EQ(settings, nullptr);

  litert_lm_clear_last_error();
  settings = reinterpret_cast<LiteRtLmEngineSettings*>(0x1);
  EXPECT_EQ(litert_lm_engine_settings_create_from_raw_file_descriptor(
                /*fd=*/-1, "cpu", /*vision_backend_str=*/nullptr,
                /*audio_backend_str=*/nullptr, &settings),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  EXPECT_EQ(settings, nullptr);
}

TEST(EngineCErrorTest, EngineCreateWithBadModelPathSetsLastError) {
  EngineSettingsPtr settings(
      CreateEngineSettings("/nonexistent/model.litertlm", "cpu",
                           /*vision_backend_str=*/nullptr,
                           /*audio_backend_str=*/nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  litert_lm_clear_last_error();
  LiteRtLmEngine* engine = reinterpret_cast<LiteRtLmEngine*>(0x1);
  const int status = litert_lm_engine_create(settings.get(), &engine);
  EXPECT_NE(status, kLiteRtLmStatusOk);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  EXPECT_EQ(engine, nullptr);
}

TEST(EngineCErrorTest, EngineCreateSessionWithNullEngineReturnsError) {
  litert_lm_clear_last_error();
  LiteRtLmSession* session = reinterpret_cast<LiteRtLmSession*>(0x1);
  EXPECT_EQ(litert_lm_engine_create_session(/*engine=*/nullptr,
                                            /*config=*/nullptr, &session),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  EXPECT_EQ(session, nullptr);
}

TEST(EngineCErrorTest, ResultProducersWithNullOutParamReturnInvalidArgument) {
  const auto expect_invalid_out_param = [](int status) {
    EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
    EXPECT_THAT(litert_lm_get_last_error_message(),
                testing::HasSubstr("must not be NULL"));
    litert_lm_clear_last_error();
  };
  const char* target_text[] = {"a"};
  const int tokens[] = {1};
  LiteRtLmTokenUnions token_unions;
  token_unions.tokens.emplace_back();
  litert_lm_clear_last_error();
  expect_invalid_out_param(litert_lm_session_run_decode(
      /*session=*/nullptr, /*out_responses=*/nullptr));
  expect_invalid_out_param(litert_lm_session_run_text_scoring(
      /*session=*/nullptr, target_text, 1, /*store_token_lengths=*/false,
      /*out_responses=*/nullptr));
  expect_invalid_out_param(litert_lm_session_generate_content(
      /*session=*/nullptr, /*inputs=*/nullptr, 0, /*out_responses=*/nullptr));
  expect_invalid_out_param(litert_lm_session_get_benchmark_info(
      /*session=*/nullptr, /*out_benchmark_info=*/nullptr));
  expect_invalid_out_param(litert_lm_engine_tokenize(
      /*engine=*/nullptr, "a", /*out_result=*/nullptr));
  expect_invalid_out_param(litert_lm_engine_detokenize(
      /*engine=*/nullptr, tokens, 1, /*out_result=*/nullptr));
  expect_invalid_out_param(litert_lm_engine_get_start_token(
      /*engine=*/nullptr, /*out_token=*/nullptr));
  expect_invalid_out_param(litert_lm_engine_get_stop_tokens(
      /*engine=*/nullptr, /*out_tokens=*/nullptr));
  // A valid collection and index still fail without an out-parameter.
  expect_invalid_out_param(litert_lm_token_unions_get_token_at(
      &token_unions, 0, /*out_token=*/nullptr));
}

// Calls `call` with an out-parameter holding a non-NULL sentinel and expects
// kLiteRtLmStatusInvalidArgument, a recorded error message, and the
// out-parameter reset to NULL.
template <typename T>
void ExpectInvalidArgumentResetsOut(const char* name,
                                    const std::function<int(T**)>& call) {
  SCOPED_TRACE(name);
  litert_lm_clear_last_error();
  T* out = reinterpret_cast<T*>(0x1);
  const int status = call(&out);
  EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  EXPECT_EQ(out, nullptr);
}

TEST(EngineCErrorTest, ResultProducersWithNullHandleResetOutParam) {
  const char* target_text[] = {"a"};
  const int tokens[] = {1};
  ExpectInvalidArgumentResetsOut<LiteRtLmSession>(
      "session_clone", [](LiteRtLmSession** out) {
        return litert_lm_session_clone(nullptr, out);
      });
  ExpectInvalidArgumentResetsOut<LiteRtLmResponses>(
      "session_run_decode", [](LiteRtLmResponses** out) {
        return litert_lm_session_run_decode(nullptr, out);
      });
  ExpectInvalidArgumentResetsOut<LiteRtLmResponses>(
      "session_run_text_scoring", [&](LiteRtLmResponses** out) {
        return litert_lm_session_run_text_scoring(
            nullptr, target_text, 1, /*store_token_lengths=*/false, out);
      });
  ExpectInvalidArgumentResetsOut<LiteRtLmResponses>(
      "session_generate_content", [](LiteRtLmResponses** out) {
        return litert_lm_session_generate_content(nullptr, nullptr, 0, out);
      });
  ExpectInvalidArgumentResetsOut<LiteRtLmBenchmarkInfo>(
      "session_get_benchmark_info", [](LiteRtLmBenchmarkInfo** out) {
        return litert_lm_session_get_benchmark_info(nullptr, out);
      });
  ExpectInvalidArgumentResetsOut<LiteRtLmTokenizeResult>(
      "engine_tokenize", [](LiteRtLmTokenizeResult** out) {
        return litert_lm_engine_tokenize(nullptr, "a", out);
      });
  ExpectInvalidArgumentResetsOut<LiteRtLmDetokenizeResult>(
      "engine_detokenize", [&](LiteRtLmDetokenizeResult** out) {
        return litert_lm_engine_detokenize(nullptr, tokens, 1, out);
      });
  ExpectInvalidArgumentResetsOut<LiteRtLmTokenUnion>(
      "engine_get_start_token", [](LiteRtLmTokenUnion** out) {
        return litert_lm_engine_get_start_token(nullptr, out);
      });
  ExpectInvalidArgumentResetsOut<LiteRtLmTokenUnions>(
      "engine_get_stop_tokens", [](LiteRtLmTokenUnions** out) {
        return litert_lm_engine_get_stop_tokens(nullptr, out);
      });
  ExpectInvalidArgumentResetsOut<const LiteRtLmTokenUnion>(
      "token_unions_get_token_at", [](const LiteRtLmTokenUnion** out) {
        return litert_lm_token_unions_get_token_at(nullptr, 0, out);
      });
}

TEST(EngineCErrorTest, TokenUnionsGetTokenAt) {
  LiteRtLmTokenUnions token_unions;
  token_unions.tokens.emplace_back().token_union.mutable_token_ids()->add_ids(
      7);

  const LiteRtLmTokenUnion* token = nullptr;
  ASSERT_EQ(litert_lm_token_unions_get_token_at(&token_unions, 0, &token),
            kLiteRtLmStatusOk);
  // The token is borrowed from the collection, not a copy.
  EXPECT_EQ(token, &token_unions.tokens[0]);
  const int* ids = nullptr;
  size_t num_ids = 0;
  ASSERT_EQ(litert_lm_token_union_get_ids(token, &ids, &num_ids),
            kLiteRtLmStatusOk);
  ASSERT_EQ(num_ids, 1);
  EXPECT_EQ(ids[0], 7);

  litert_lm_clear_last_error();
  token = reinterpret_cast<const LiteRtLmTokenUnion*>(0x1);
  const int status =
      litert_lm_token_unions_get_token_at(&token_unions, 1, &token);
  EXPECT_EQ(status, kLiteRtLmStatusOutOfRange);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("out of range"));
  EXPECT_EQ(token, nullptr);
}

TEST(EngineCErrorTest, SessionResultProducersFailureSetsLastError) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);
  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);
  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  // Text scoring requires at least one target.
  litert_lm_clear_last_error();
  const char* target_text[] = {"a"};
  LiteRtLmResponses* responses = reinterpret_cast<LiteRtLmResponses*>(0x1);
  int status = litert_lm_session_run_text_scoring(
      session.get(), target_text, 0, /*store_token_lengths=*/false, &responses);
  EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  EXPECT_EQ(responses, nullptr);

  // Benchmarking is not enabled for this engine. The exact code is determined
  // by the runtime; it must be a failure code and record a last error message.
  litert_lm_clear_last_error();
  LiteRtLmBenchmarkInfo* benchmark_info =
      reinterpret_cast<LiteRtLmBenchmarkInfo*>(0x1);
  status = litert_lm_session_get_benchmark_info(session.get(), &benchmark_info);
  EXPECT_GT(status, kLiteRtLmStatusOk);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  EXPECT_EQ(benchmark_info, nullptr);

  // Tokenizing requires text.
  litert_lm_clear_last_error();
  LiteRtLmTokenizeResult* tokenize_result =
      reinterpret_cast<LiteRtLmTokenizeResult*>(0x1);
  status = litert_lm_engine_tokenize(engine.get(), /*text=*/nullptr,
                                     &tokenize_result);
  EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  EXPECT_EQ(tokenize_result, nullptr);
}

TEST(EngineCErrorTest, SuppressTokensNullWithCountSetsError) {
  SuppressTokensConfigPtr config(CreateSuppressTokensConfig(),
                                 &litert_lm_suppress_tokens_config_delete);
  ASSERT_NE(config, nullptr);
  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_suppress_tokens_config_set_suppress_tokens(config.get(),
                                                                 nullptr, 3),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("suppress_tokens must not be NULL"));
}

TEST(EngineCErrorTest, VoidSettersWithNullHandleSetError) {
  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_engine_settings_set_max_num_tokens(nullptr, 16),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("Invalid engine settings"));

  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_session_config_set_max_output_tokens(nullptr, 16),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("Invalid session config"));

  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_sampler_params_set_top_k(nullptr, 1),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("params must not be NULL"));

  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_repetition_penalty_config_set_window_size(nullptr, 1),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("config must not be NULL"));

  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_session_cancel_process(nullptr),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("Invalid session"));
}

TEST(EngineCErrorTest, SessionConfigNullSamplerParamsSetsError) {
  SessionConfigPtr config(CreateSessionConfig(),
                          &litert_lm_session_config_delete);
  ASSERT_NE(config, nullptr);
  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_session_config_set_sampler_params(config.get(), nullptr),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("sampler_params must not be NULL"));
}

// Runs every setter in `setters` against `handle` (expecting OK) and against
// NULL (expecting kLiteRtLmStatusInvalidArgument and a recorded error message).
template <typename T>
void ExpectSettersReturnStatus(
    T* handle,
    const std::vector<std::pair<std::string, std::function<int(T*)>>>&
        setters) {
  for (const auto& [name, setter] : setters) {
    SCOPED_TRACE(name);
    EXPECT_EQ(setter(handle), kLiteRtLmStatusOk);
    litert_lm_clear_last_error();
    EXPECT_EQ(setter(nullptr), kLiteRtLmStatusInvalidArgument);
    EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  }
}

TEST(EngineCStatusTest, SamplerParamsSettersReturnStatus) {
  SamplerParamsPtr params(CreateSamplerParams(kLiteRtLmSamplerTypeTopK),
                          &litert_lm_sampler_params_delete);
  ASSERT_NE(params, nullptr);
  using P = LiteRtLmSamplerParams;
  ExpectSettersReturnStatus<P>(
      params.get(),
      {
          {"set_top_k",
           [](P* p) { return litert_lm_sampler_params_set_top_k(p, 5); }},
          {"set_top_p",
           [](P* p) { return litert_lm_sampler_params_set_top_p(p, 0.5f); }},
          {"set_temperature",
           [](P* p) {
             return litert_lm_sampler_params_set_temperature(p, 0.7f);
           }},
          {"set_seed",
           [](P* p) { return litert_lm_sampler_params_set_seed(p, 42); }},
      });
}

TEST(EngineCStatusTest, SessionConfigSettersReturnStatus) {
  SessionConfigPtr config(CreateSessionConfig(),
                          &litert_lm_session_config_delete);
  ASSERT_NE(config, nullptr);
  SamplerParamsPtr params(CreateSamplerParams(kLiteRtLmSamplerTypeGreedy),
                          &litert_lm_sampler_params_delete);
  ASSERT_NE(params, nullptr);
  const LiteRtLmSamplerParams* sampler_params = params.get();
  LiteRtLmSpeculativeDecodingConfig* speculative_decoding_config_ptr = nullptr;
  ASSERT_EQ(litert_lm_speculative_decoding_config_create(
                &speculative_decoding_config_ptr),
            kLiteRtLmStatusOk);
  std::unique_ptr<LiteRtLmSpeculativeDecodingConfig,
                  decltype(&litert_lm_speculative_decoding_config_delete)>
      speculative_decoding_config_owner(
          speculative_decoding_config_ptr,
          &litert_lm_speculative_decoding_config_delete);
  const LiteRtLmSpeculativeDecodingConfig* speculative_decoding_config =
      speculative_decoding_config_ptr;
  using C = LiteRtLmSessionConfig;
// Covers the deprecated set_enable_speculative_decoding too.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  ExpectSettersReturnStatus<C>(
      config.get(),
      {
          {"set_max_output_tokens",
           [](C* c) {
             return litert_lm_session_config_set_max_output_tokens(c, 8);
           }},
          {"set_apply_prompt_template",
           [](C* c) {
             return litert_lm_session_config_set_apply_prompt_template(c,
                                                                       false);
           }},
          {"set_enable_speculative_decoding",
           [](C* c) {
             return litert_lm_session_config_set_enable_speculative_decoding(
                 c, true);
           }},
          {"set_speculative_decoding_config",
           [speculative_decoding_config](C* c) {
             return litert_lm_session_config_set_speculative_decoding_config(
                 c, speculative_decoding_config);
           }},
          {"set_sampler_params",
           [sampler_params](C* c) {
             return litert_lm_session_config_set_sampler_params(c,
                                                                sampler_params);
           }},
      });
#pragma GCC diagnostic pop
}

TEST(EngineCStatusTest, ConstraintConfigSettersReturnStatus) {
  RepetitionPenaltyConfigPtr repetition_config(
      CreateRepetitionPenaltyConfig(),
      &litert_lm_repetition_penalty_config_delete);
  ASSERT_NE(repetition_config, nullptr);
  using R = LiteRtLmRepetitionPenaltyConfig;
  ExpectSettersReturnStatus<R>(
      repetition_config.get(),
      {
          {"set_repetition_penalty",
           [](R* c) {
             return litert_lm_repetition_penalty_config_set_repetition_penalty(
                 c, 1.2f);
           }},
          {"set_presence_penalty",
           [](R* c) {
             return litert_lm_repetition_penalty_config_set_presence_penalty(
                 c, 0.5f);
           }},
          {"set_frequency_penalty",
           [](R* c) {
             return litert_lm_repetition_penalty_config_set_frequency_penalty(
                 c, 0.5f);
           }},
          {"set_window_size",
           [](R* c) {
             return litert_lm_repetition_penalty_config_set_window_size(c, 4);
           }},
      });

  NoRepeatNgramConfigPtr ngram_config(CreateNoRepeatNgramConfig(),
                                      &litert_lm_no_repeat_ngram_config_delete);
  ASSERT_NE(ngram_config, nullptr);
  using N = LiteRtLmNoRepeatNgramConfig;
  ExpectSettersReturnStatus<N>(
      ngram_config.get(),
      {
          {"set_no_repeat_ngram_size",
           [](N* c) {
             return litert_lm_no_repeat_ngram_config_set_no_repeat_ngram_size(
                 c, 3);
           }},
          {"set_window_size",
           [](N* c) {
             return litert_lm_no_repeat_ngram_config_set_window_size(c, 8);
           }},
      });

  SuppressTokensConfigPtr suppress_config(
      CreateSuppressTokensConfig(), &litert_lm_suppress_tokens_config_delete);
  ASSERT_NE(suppress_config, nullptr);
  using S = LiteRtLmSuppressTokensConfig;
  ExpectSettersReturnStatus<S>(
      suppress_config.get(),
      {
          {"set_suppress_tokens",
           [](S* c) {
             const int tokens[] = {1, 2, 3};
             return litert_lm_suppress_tokens_config_set_suppress_tokens(
                 c, tokens, 3);
           }},
          {"set_suppress_tokens_clear",
           [](S* c) {
             return litert_lm_suppress_tokens_config_set_suppress_tokens(
                 c, nullptr, 0);
           }},
      });
}

int SetHeadChunkedAttentionMibForTest(LiteRtLmEngineSettings* s) {
  return litert_lm_experimental_engine_settings_set_head_chunked_attention_mib(
      s, 512);
}

int SetKvCacheTypeForTest(LiteRtLmEngineSettings* s) {
  return litert_lm_experimental_engine_settings_set_kv_cache_type(
      s, kLiteRtLmKvCacheTypeInt8);
}

std::vector<std::pair<std::string, std::function<int(LiteRtLmEngineSettings*)>>>
AllEngineSettingsSetters() {
  using E = LiteRtLmEngineSettings;
  return {
      {"set_max_num_tokens",
       [](E* s) {
         return litert_lm_engine_settings_set_max_num_tokens(s, 16);
       }},
      {"set_num_threads",
       [](E* s) { return litert_lm_engine_settings_set_num_threads(s, 2); }},
      {"set_audio_num_threads",
       [](E* s) {
         return litert_lm_engine_settings_set_audio_num_threads(s, 2);
       }},
      {"set_parallel_file_section_loading",
       [](E* s) {
         return litert_lm_engine_settings_set_parallel_file_section_loading(
             s, false);
       }},
      {"set_single_threaded_execution",
       [](E* s) {
         return litert_lm_engine_settings_set_single_threaded_execution(s,
                                                                        true);
       }},
      {"set_enable_debugger",
       [](E* s) {
         return litert_lm_experimental_engine_settings_set_enable_debugger(
             s, true);
       }},
      {"set_max_num_images",
       [](E* s) { return litert_lm_engine_settings_set_max_num_images(s, 2); }},
      {"set_max_vision_tokens_per_image",
       [](E* s) {
         return litert_lm_engine_settings_set_max_vision_tokens_per_image(s,
                                                                          280);
       }},
      {"set_cache_dir",
       [](E* s) {
         return litert_lm_engine_settings_set_cache_dir(s, "test_cache_dir");
       }},
      {"set_litert_dispatch_lib_dir",
       [](E* s) {
         return litert_lm_engine_settings_set_litert_dispatch_lib_dir(
             s, "test_lib_dir");
       }},
      {"set_activation_data_type",
       [](E* s) {
         return litert_lm_engine_settings_set_activation_data_type(
             s, kLiteRtLmActivationDataTypeFloat16);
       }},
      {"set_prefill_chunk_size",
       [](E* s) {
         return litert_lm_engine_settings_set_prefill_chunk_size(s, 128);
       }},
      {"set_enable_ynnpack",
       [](E* s) {
         return litert_lm_engine_settings_set_enable_ynnpack(s, true);
       }},
      {"enable_benchmark",
       [](E* s) { return litert_lm_engine_settings_enable_benchmark(s); }},
      {"set_num_prefill_tokens",
       [](E* s) {
         return litert_lm_engine_settings_set_num_prefill_tokens(s, 8);
       }},
      {"set_num_decode_tokens",
       [](E* s) {
         return litert_lm_engine_settings_set_num_decode_tokens(s, 8);
       }},
      {"set_enable_speculative_decoding",
       [](E* s) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
         return litert_lm_engine_settings_set_enable_speculative_decoding(s,
                                                                          true);
#pragma GCC diagnostic pop
       }},
      {"set_speculative_decoding_config",
       [](E* s) {
         LiteRtLmSpeculativeDecodingConfig* config = nullptr;
         if (const int status =
                 litert_lm_speculative_decoding_config_create(&config);
             status != kLiteRtLmStatusOk) {
           return status;
         }
         const int status =
             litert_lm_engine_settings_set_speculative_decoding_config(s,
                                                                       config);
         litert_lm_speculative_decoding_config_delete(config);
         return status;
       }},
      {"set_gpu_decode_steps_per_sync",
       [](E* s) {
         return litert_lm_engine_settings_set_gpu_decode_steps_per_sync(s, 4);
       }},
      {"set_gpu_wait_for_weight_uploads",
       [](E* s) {
         return litert_lm_engine_settings_set_gpu_wait_for_weight_uploads(s,
                                                                          true);
       }},
      {"set_use_ringbuffers_local_attention",
       [](E* s) {
         return litert_lm_engine_settings_set_use_ringbuffers_local_attention(
             s, true);
       }},
      {"set_head_chunked_attention_mib", SetHeadChunkedAttentionMibForTest},
      {"set_kv_cache_type", SetKvCacheTypeForTest},
      {"set_lora_rank",
       [](E* s) { return litert_lm_engine_settings_set_lora_rank(s, 8); }},
      {"set_audio_lora_rank",
       [](E* s) {
         return litert_lm_engine_settings_set_audio_lora_rank(s, 8);
       }},
      {"set_gpu_enable_metal_residency_set",
       [](E* s) {
         return litert_lm_engine_settings_set_gpu_enable_metal_residency_set(
             s, true);
       }},
      {"set_gpu_use_ir_model",
       [](E* s) {
         return litert_lm_experimental_engine_settings_set_gpu_use_ir_model(
             s, true);
       }},
      {"set_selected_signatures",
       [](E* s) {
         const char* const signatures[] = {"prefill_1024", "decode"};
         return litert_lm_engine_settings_set_selected_signatures(
             s, signatures, 2);
       }},
  };
}

TEST(EngineCStatusTest, EngineSettingsSettersReturnStatus) {
  // CPU main backend with audio and vision: GPU-only knobs are no-ops that
  // still return OK.
  EngineSettingsPtr settings(
      CreateEngineSettings("test_model_path_1", "cpu",
                           /* vision_backend_str */ "gpu",
                           /* audio_backend_str */ "cpu"),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  ExpectSettersReturnStatus<LiteRtLmEngineSettings>(settings.get(),
                                                    AllEngineSettingsSetters());
}

TEST(EngineCStatusTest, EngineSettingsNoOpSettersReturnOk) {
  // GPU main backend without audio: CPU-only and audio knobs are no-ops that
  // still return OK.
  EngineSettingsPtr settings(
      CreateEngineSettings("test_model_path_1", "gpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  ExpectSettersReturnStatus<LiteRtLmEngineSettings>(settings.get(),
                                                    AllEngineSettingsSetters());
}

TEST(EngineCStatusTest, EngineSettingsNullStringArgumentsReturnError) {
  EngineSettingsPtr settings(
      CreateEngineSettings("test_model_path_1", "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_engine_settings_set_cache_dir(settings.get(), nullptr),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("cache_dir must not be NULL"));

  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_engine_settings_set_litert_dispatch_lib_dir(
                settings.get(), nullptr),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("lib_dir must not be NULL"));
}

TEST(EngineCStatusTest, SetMinLogLevelReturnsStatus) {
  EXPECT_EQ(litert_lm_set_min_log_level(kLiteRtLmLogSeverityInfo),
            kLiteRtLmStatusOk);

  litert_lm_clear_last_error();
  // 6 is within the enum's value range but is not a declared enumerator.
  EXPECT_EQ(litert_lm_set_min_log_level(static_cast<LiteRtLmLogSeverity>(6)),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("Unknown LiteRtLmLogSeverity"));
}

TEST(EngineCErrorTest, GettersWithNullHandleSetError) {
  litert_lm_clear_last_error();
  size_t num_candidates = 77;
  EXPECT_EQ(litert_lm_responses_get_num_candidates(nullptr, &num_candidates),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(num_candidates, 77u);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("responses must not be NULL"));

  litert_lm_clear_last_error();
  const int* tokens = reinterpret_cast<const int*>(0x1);
  EXPECT_EQ(litert_lm_tokenize_result_get_tokens(nullptr, &tokens),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(tokens, nullptr);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("result must not be NULL"));

  litert_lm_clear_last_error();
  size_t num_turns = 77;
  EXPECT_EQ(litert_lm_benchmark_info_get_num_decode_turns(nullptr, &num_turns),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(num_turns, 77u);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("benchmark_info must not be NULL"));

  litert_lm_clear_last_error();
  const LiteRtLmTokenUnion* token =
      reinterpret_cast<const LiteRtLmTokenUnion*>(0x1);
  EXPECT_EQ(litert_lm_token_unions_get_token_at(nullptr, 0, &token),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(token, nullptr);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("tokens must not be NULL"));
}

// A named C API call that returns a LiteRtLmStatusCode.
struct NamedCall {
  const char* name;
  std::function<int()> call;
};

// Runs every call and expects it to return `expected_code`, to record a last
// error message, and (if non-empty) for that message to contain
// `expected_message`.
void ExpectAllReturn(const std::vector<NamedCall>& calls, int expected_code,
                     const std::string& expected_message = "") {
  for (const NamedCall& named_call : calls) {
    SCOPED_TRACE(named_call.name);
    litert_lm_clear_last_error();
    const int status = named_call.call();
    EXPECT_EQ(status, expected_code);
    EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
    if (!expected_message.empty()) {
      EXPECT_THAT(litert_lm_get_last_error_message(),
                  testing::HasSubstr(expected_message));
    }
  }
}

TEST(EngineCErrorTest, AccessorsWithNullOutParamReturnInvalidArgument) {
  // Handles are valid (or NULL, which must not matter): the out-parameter is
  // validated first.
  LiteRtLmResponses responses{
      litert::lm::Responses(litert::lm::TaskState::kDone, {"a"}, {0.5f})};
  LiteRtLmStreamChunk chunk;
  LiteRtLmTokenizeResult tokenize_result;
  LiteRtLmDetokenizeResult detokenize_result;
  LiteRtLmTokenUnion token_union;
  LiteRtLmTokenUnions token_unions;
  const LiteRtLmBenchmarkInfo* benchmark_info = nullptr;
  ExpectAllReturn(
      {
          {"responses_get_num_candidates",
           [&] {
             return litert_lm_responses_get_num_candidates(&responses, nullptr);
           }},
          {"responses_get_response_text_at",
           [&] {
             return litert_lm_responses_get_response_text_at(&responses, 0,
                                                             nullptr);
           }},
          {"responses_has_score_at",
           [&] {
             return litert_lm_responses_has_score_at(&responses, 0, nullptr);
           }},
          {"responses_get_score_at",
           [&] {
             return litert_lm_responses_get_score_at(&responses, 0, nullptr);
           }},
          {"responses_has_token_length_at",
           [&] {
             return litert_lm_responses_has_token_length_at(&responses, 0,
                                                            nullptr);
           }},
          {"responses_get_token_length_at",
           [&] {
             return litert_lm_responses_get_token_length_at(&responses, 0,
                                                            nullptr);
           }},
          {"responses_has_token_scores_at",
           [&] {
             return litert_lm_responses_has_token_scores_at(&responses, 0,
                                                            nullptr);
           }},
          {"responses_get_num_token_scores_at",
           [&] {
             return litert_lm_responses_get_num_token_scores_at(&responses, 0,
                                                                nullptr);
           }},
          {"responses_get_token_scores_at",
           [&] {
             return litert_lm_responses_get_token_scores_at(&responses, 0,
                                                            nullptr);
           }},
          {"benchmark_info_get_time_to_first_token",
           [&] {
             return litert_lm_benchmark_info_get_time_to_first_token(
                 benchmark_info, nullptr);
           }},
          {"benchmark_info_get_total_init_time_in_second",
           [&] {
             return litert_lm_benchmark_info_get_total_init_time_in_second(
                 benchmark_info, nullptr);
           }},
          {"benchmark_info_get_init_to_first_token_time_in_second",
           [&] {
             return litert_lm_benchmark_info_get_init_to_first_token_time_in_second(  // NOLINT(whitespace/line_length)
                 benchmark_info, nullptr);
           }},
          {"benchmark_info_get_num_prefill_turns",
           [&] {
             return litert_lm_benchmark_info_get_num_prefill_turns(
                 benchmark_info, nullptr);
           }},
          {"benchmark_info_get_num_decode_turns",
           [&] {
             return litert_lm_benchmark_info_get_num_decode_turns(
                 benchmark_info, nullptr);
           }},
          {"benchmark_info_get_prefill_token_count_at",
           [&] {
             return litert_lm_benchmark_info_get_prefill_token_count_at(
                 benchmark_info, 0, nullptr);
           }},
          {"benchmark_info_get_decode_token_count_at",
           [&] {
             return litert_lm_benchmark_info_get_decode_token_count_at(
                 benchmark_info, 0, nullptr);
           }},
          {"benchmark_info_get_prefill_tokens_per_sec_at",
           [&] {
             return litert_lm_benchmark_info_get_prefill_tokens_per_sec_at(
                 benchmark_info, 0, nullptr);
           }},
          {"benchmark_info_get_decode_tokens_per_sec_at",
           [&] {
             return litert_lm_benchmark_info_get_decode_tokens_per_sec_at(
                 benchmark_info, 0, nullptr);
           }},
          {"benchmark_info_get_max_num_tokens",
           [&] {
             return litert_lm_benchmark_info_get_max_num_tokens(benchmark_info,
                                                                nullptr);
           }},
          {"stream_chunk_get_text",
           [&] { return litert_lm_stream_chunk_get_text(&chunk, nullptr); }},
          {"stream_chunk_is_final",
           [&] { return litert_lm_stream_chunk_is_final(&chunk, nullptr); }},
          {"stream_chunk_get_error",
           [&] { return litert_lm_stream_chunk_get_error(&chunk, nullptr); }},
          {"stream_chunk_get_status_code",
           [&] {
             return litert_lm_stream_chunk_get_status_code(&chunk, nullptr);
           }},
          {"stream_chunk_get_finish_reason",
           [&] {
             return litert_lm_stream_chunk_get_finish_reason(&chunk, nullptr);
           }},
          {"stream_chunk_get_executor_stats_json",
           [&] {
             return litert_lm_stream_chunk_get_executor_stats_json(&chunk,
                                                                   nullptr);
           }},
          {"tokenize_result_get_tokens",
           [&] {
             return litert_lm_tokenize_result_get_tokens(&tokenize_result,
                                                         nullptr);
           }},
          {"tokenize_result_get_num_tokens",
           [&] {
             return litert_lm_tokenize_result_get_num_tokens(&tokenize_result,
                                                             nullptr);
           }},
          {"detokenize_result_get_string",
           [&] {
             return litert_lm_detokenize_result_get_string(&detokenize_result,
                                                           nullptr);
           }},
          {"token_union_get_type",
           [&] {
             return litert_lm_token_union_get_type(&token_union, nullptr);
           }},
          {"token_union_get_string",
           [&] {
             return litert_lm_token_union_get_string(&token_union, nullptr);
           }},
          {"token_union_get_ids_null_tokens",
           [&] {
             size_t num_tokens = 0;
             return litert_lm_token_union_get_ids(&token_union, nullptr,
                                                  &num_tokens);
           }},
          {"token_union_get_ids_null_num_tokens",
           [&] {
             const int* tokens = nullptr;
             return litert_lm_token_union_get_ids(&token_union, &tokens,
                                                  nullptr);
           }},
          {"token_unions_get_num_tokens",
           [&] {
             return litert_lm_token_unions_get_num_tokens(&token_unions,
                                                          nullptr);
           }},
      },
      kLiteRtLmStatusInvalidArgument, "must not be NULL");
}

TEST(EngineCErrorTest, AccessorsWithNullHandleReturnInvalidArgument) {
  // Scalar out-parameters must be left untouched and pointer out-parameters
  // must be reset to NULL.
  constexpr int kIntSentinel = -7;
  constexpr float kFloatSentinel = -7.0f;
  constexpr double kDoubleSentinel = -7.0;
  constexpr size_t kSizeSentinel = 77;
  int out_int = kIntSentinel;
  bool out_bool = true;
  float out_float = kFloatSentinel;
  double out_double = kDoubleSentinel;
  size_t out_size = kSizeSentinel;
  LiteRtLmTokenUnionType out_type = kLiteRtLmTokenUnionTypeString;
  const char* out_text = "sentinel";
  const float* out_floats = &kFloatSentinel;
  const int* out_ints = &kIntSentinel;
  const int* out_union_ids = &kIntSentinel;
  ExpectAllReturn(
      {
          {"responses_get_num_candidates",
           [&] {
             return litert_lm_responses_get_num_candidates(nullptr, &out_size);
           }},
          {"responses_get_response_text_at",
           [&] {
             return litert_lm_responses_get_response_text_at(nullptr, 0,
                                                             &out_text);
           }},
          {"responses_has_score_at",
           [&] {
             return litert_lm_responses_has_score_at(nullptr, 0, &out_bool);
           }},
          {"responses_get_score_at",
           [&] {
             return litert_lm_responses_get_score_at(nullptr, 0, &out_float);
           }},
          {"responses_has_token_length_at",
           [&] {
             return litert_lm_responses_has_token_length_at(nullptr, 0,
                                                            &out_bool);
           }},
          {"responses_get_token_length_at",
           [&] {
             return litert_lm_responses_get_token_length_at(nullptr, 0,
                                                            &out_size);
           }},
          {"responses_has_token_scores_at",
           [&] {
             return litert_lm_responses_has_token_scores_at(nullptr, 0,
                                                            &out_bool);
           }},
          {"responses_get_num_token_scores_at",
           [&] {
             return litert_lm_responses_get_num_token_scores_at(nullptr, 0,
                                                                &out_size);
           }},
          {"responses_get_token_scores_at",
           [&] {
             return litert_lm_responses_get_token_scores_at(nullptr, 0,
                                                            &out_floats);
           }},
          {"benchmark_info_get_time_to_first_token",
           [&] {
             return litert_lm_benchmark_info_get_time_to_first_token(
                 nullptr, &out_double);
           }},
          {"benchmark_info_get_total_init_time_in_second",
           [&] {
             return litert_lm_benchmark_info_get_total_init_time_in_second(
                 nullptr, &out_double);
           }},
          {"benchmark_info_get_init_to_first_token_time_in_second",
           [&] {
             return litert_lm_benchmark_info_get_init_to_first_token_time_in_second(  // NOLINT(whitespace/line_length)
                 nullptr, &out_double);
           }},
          {"benchmark_info_get_num_prefill_turns",
           [&] {
             return litert_lm_benchmark_info_get_num_prefill_turns(nullptr,
                                                                   &out_size);
           }},
          {"benchmark_info_get_num_decode_turns",
           [&] {
             return litert_lm_benchmark_info_get_num_decode_turns(nullptr,
                                                                  &out_size);
           }},
          {"benchmark_info_get_prefill_token_count_at",
           [&] {
             return litert_lm_benchmark_info_get_prefill_token_count_at(
                 nullptr, 0, &out_size);
           }},
          {"benchmark_info_get_decode_token_count_at",
           [&] {
             return litert_lm_benchmark_info_get_decode_token_count_at(
                 nullptr, 0, &out_size);
           }},
          {"benchmark_info_get_prefill_tokens_per_sec_at",
           [&] {
             return litert_lm_benchmark_info_get_prefill_tokens_per_sec_at(
                 nullptr, 0, &out_double);
           }},
          {"benchmark_info_get_decode_tokens_per_sec_at",
           [&] {
             return litert_lm_benchmark_info_get_decode_tokens_per_sec_at(
                 nullptr, 0, &out_double);
           }},
          {"benchmark_info_get_max_num_tokens",
           [&] {
             return litert_lm_benchmark_info_get_max_num_tokens(nullptr,
                                                                &out_int);
           }},
          {"stream_chunk_get_text",
           [&] { return litert_lm_stream_chunk_get_text(nullptr, &out_text); }},
          {"stream_chunk_is_final",
           [&] { return litert_lm_stream_chunk_is_final(nullptr, &out_bool); }},
          {"stream_chunk_get_error",
           [&] {
             return litert_lm_stream_chunk_get_error(nullptr, &out_text);
           }},
          {"stream_chunk_get_status_code",
           [&] {
             LiteRtLmStatusCode out_status = kLiteRtLmStatusInternal;
             return litert_lm_stream_chunk_get_status_code(nullptr,
                                                           &out_status);
           }},
          {"stream_chunk_get_finish_reason",
           [&] {
             return litert_lm_stream_chunk_get_finish_reason(nullptr,
                                                             &out_text);
           }},
          {"stream_chunk_get_executor_stats_json",
           [&] {
             return litert_lm_stream_chunk_get_executor_stats_json(nullptr,
                                                                   &out_text);
           }},
          {"tokenize_result_get_tokens",
           [&] {
             return litert_lm_tokenize_result_get_tokens(nullptr, &out_ints);
           }},
          {"tokenize_result_get_num_tokens",
           [&] {
             return litert_lm_tokenize_result_get_num_tokens(nullptr,
                                                             &out_size);
           }},
          {"detokenize_result_get_string",
           [&] {
             return litert_lm_detokenize_result_get_string(nullptr, &out_text);
           }},
          {"token_union_get_type",
           [&] { return litert_lm_token_union_get_type(nullptr, &out_type); }},
          {"token_union_get_string",
           [&] {
             return litert_lm_token_union_get_string(nullptr, &out_text);
           }},
          {"token_union_get_ids",
           [&] {
             return litert_lm_token_union_get_ids(nullptr, &out_union_ids,
                                                  &out_size);
           }},
          {"token_unions_get_num_tokens",
           [&] {
             return litert_lm_token_unions_get_num_tokens(nullptr, &out_size);
           }},
      },
      kLiteRtLmStatusInvalidArgument, "must not be NULL");
  EXPECT_EQ(out_int, kIntSentinel);
  EXPECT_TRUE(out_bool);
  EXPECT_EQ(out_float, kFloatSentinel);
  EXPECT_EQ(out_double, kDoubleSentinel);
  EXPECT_EQ(out_size, kSizeSentinel);
  EXPECT_EQ(out_type, kLiteRtLmTokenUnionTypeString);
  EXPECT_EQ(out_text, nullptr);
  EXPECT_EQ(out_floats, nullptr);
  EXPECT_EQ(out_ints, nullptr);
  EXPECT_EQ(out_union_ids, nullptr);
}

// Returns responses with two candidates. Candidate 0 has a score, a token
// length and token scores; candidate 1 has none of them.
LiteRtLmResponses MakeTwoCandidateResponses() {
  LiteRtLmResponses responses{litert::lm::Responses(
      litert::lm::TaskState::kDone, {"first", "second"}, {0.5f}, {3})};
  responses.responses.GetMutableTokenScores() =
      std::vector<std::vector<float>>{{0.25f, 0.75f}};
  return responses;
}

TEST(EngineCErrorTest, ResponsesAccessorsReturnValuesAtValidIndex) {
  const LiteRtLmResponses responses = MakeTwoCandidateResponses();
  EXPECT_EQ(GetOk<size_t>(litert_lm_responses_get_num_candidates, &responses),
            2);
  EXPECT_STREQ(GetOk<const char*>(litert_lm_responses_get_response_text_at,
                                  &responses, 0),
               "first");
  EXPECT_STREQ(GetOk<const char*>(litert_lm_responses_get_response_text_at,
                                  &responses, 1),
               "second");
  EXPECT_TRUE(GetOk<bool>(litert_lm_responses_has_score_at, &responses, 0));
  EXPECT_FALSE(GetOk<bool>(litert_lm_responses_has_score_at, &responses, 1));
  EXPECT_EQ(GetOk<float>(litert_lm_responses_get_score_at, &responses, 0),
            0.5f);
  EXPECT_TRUE(
      GetOk<bool>(litert_lm_responses_has_token_length_at, &responses, 0));
  EXPECT_FALSE(
      GetOk<bool>(litert_lm_responses_has_token_length_at, &responses, 1));
  EXPECT_EQ(
      GetOk<size_t>(litert_lm_responses_get_token_length_at, &responses, 0), 3);
  EXPECT_TRUE(
      GetOk<bool>(litert_lm_responses_has_token_scores_at, &responses, 0));
  EXPECT_FALSE(
      GetOk<bool>(litert_lm_responses_has_token_scores_at, &responses, 1));
  ASSERT_EQ(
      GetOk<size_t>(litert_lm_responses_get_num_token_scores_at, &responses, 0),
      2);
  const float* token_scores = GetOk<const float*>(
      litert_lm_responses_get_token_scores_at, &responses, 0);
  ASSERT_NE(token_scores, nullptr);
  EXPECT_EQ(token_scores[0], 0.25f);
  EXPECT_EQ(token_scores[1], 0.75f);
}

TEST(EngineCErrorTest, ResponsesAccessorsWithIndexOutOfRangeReturnOutOfRange) {
  const LiteRtLmResponses responses = MakeTwoCandidateResponses();
  for (const size_t index : {size_t{2}, std::numeric_limits<size_t>::max()}) {
    SCOPED_TRACE(index);
    bool out_bool = true;
    size_t out_int = 77;
    float out_float = -7.0f;
    const char* out_text = "sentinel";
    const float* out_floats = &out_float;
    ExpectAllReturn(
        {
            {"responses_get_response_text_at",
             [&] {
               return litert_lm_responses_get_response_text_at(
                   &responses, index, &out_text);
             }},
            {"responses_has_score_at",
             [&] {
               return litert_lm_responses_has_score_at(&responses, index,
                                                       &out_bool);
             }},
            {"responses_get_score_at",
             [&] {
               return litert_lm_responses_get_score_at(&responses, index,
                                                       &out_float);
             }},
            {"responses_has_token_length_at",
             [&] {
               return litert_lm_responses_has_token_length_at(&responses, index,
                                                              &out_bool);
             }},
            {"responses_get_token_length_at",
             [&] {
               return litert_lm_responses_get_token_length_at(&responses, index,
                                                              &out_int);
             }},
            {"responses_has_token_scores_at",
             [&] {
               return litert_lm_responses_has_token_scores_at(&responses, index,
                                                              &out_bool);
             }},
            {"responses_get_num_token_scores_at",
             [&] {
               return litert_lm_responses_get_num_token_scores_at(
                   &responses, index, &out_int);
             }},
            {"responses_get_token_scores_at",
             [&] {
               return litert_lm_responses_get_token_scores_at(&responses, index,
                                                              &out_floats);
             }},
        },
        kLiteRtLmStatusOutOfRange, "out of range");
    EXPECT_TRUE(out_bool);
    EXPECT_EQ(out_int, 77u);
    EXPECT_EQ(out_float, -7.0f);
    EXPECT_EQ(out_text, nullptr);
    EXPECT_EQ(out_floats, nullptr);
  }
}

TEST(EngineCErrorTest, ResponsesAccessorsWithAbsentValueReturnNotFound) {
  const LiteRtLmResponses responses = MakeTwoCandidateResponses();
  size_t out_int = 77;
  float out_float = -7.0f;
  const float* out_floats = &out_float;
  ExpectAllReturn(
      {
          {"responses_get_score_at",
           [&] {
             return litert_lm_responses_get_score_at(&responses, 1, &out_float);
           }},
          {"responses_get_token_length_at",
           [&] {
             return litert_lm_responses_get_token_length_at(&responses, 1,
                                                            &out_int);
           }},
          {"responses_get_num_token_scores_at",
           [&] {
             return litert_lm_responses_get_num_token_scores_at(&responses, 1,
                                                                &out_int);
           }},
          {"responses_get_token_scores_at",
           [&] {
             return litert_lm_responses_get_token_scores_at(&responses, 1,
                                                            &out_floats);
           }},
      },
      kLiteRtLmStatusNotFound, "at response index 1");
  EXPECT_EQ(out_int, 77u);
  EXPECT_EQ(out_float, -7.0f);
  EXPECT_EQ(out_floats, nullptr);

  // Scoring-only responses have candidates but no response texts.
  const LiteRtLmResponses scores_only{litert::lm::Responses(
      litert::lm::TaskState::kDone, /*response_texts=*/{}, {0.1f, 0.2f})};
  EXPECT_EQ(GetOk<size_t>(litert_lm_responses_get_num_candidates, &scores_only),
            2);
  const char* out_text = "sentinel";
  ExpectAllReturn({{"responses_get_response_text_at",
                    [&] {
                      return litert_lm_responses_get_response_text_at(
                          &scores_only, 0, &out_text);
                    }}},
                  kLiteRtLmStatusNotFound, "No response text");
  EXPECT_EQ(out_text, nullptr);
}

TEST(EngineCErrorTest, StreamChunkAccessorsReturnAbsentValuesAsNull) {
  LiteRtLmStreamChunk final_chunk;
  final_chunk.is_final = true;
  // Absent text / error / finish reason / executor stats are successes with a
  // NULL result, even if the out-parameter held a stale value.
  const char* text = "sentinel";
  EXPECT_EQ(litert_lm_stream_chunk_get_text(&final_chunk, &text),
            kLiteRtLmStatusOk);
  EXPECT_EQ(text, nullptr);
  const char* error = "sentinel";
  EXPECT_EQ(litert_lm_stream_chunk_get_error(&final_chunk, &error),
            kLiteRtLmStatusOk);
  EXPECT_EQ(error, nullptr);
  LiteRtLmStatusCode status_code = kLiteRtLmStatusInternal;
  EXPECT_EQ(litert_lm_stream_chunk_get_status_code(&final_chunk, &status_code),
            kLiteRtLmStatusOk);
  EXPECT_EQ(status_code, kLiteRtLmStatusOk);
  const char* finish_reason = "sentinel";
  EXPECT_EQ(
      litert_lm_stream_chunk_get_finish_reason(&final_chunk, &finish_reason),
      kLiteRtLmStatusOk);
  EXPECT_EQ(finish_reason, nullptr);
  const char* executor_stats_json = "sentinel";
  EXPECT_EQ(litert_lm_stream_chunk_get_executor_stats_json(
                &final_chunk, &executor_stats_json),
            kLiteRtLmStatusOk);
  EXPECT_EQ(executor_stats_json, nullptr);
  EXPECT_TRUE(GetOk<bool>(litert_lm_stream_chunk_is_final, &final_chunk));

  LiteRtLmStreamChunk chunk;
  chunk.text = "hello";
  chunk.error =
      LiteRtLmStreamChunkError{kLiteRtLmStatusInvalidArgument, "boom"};
  chunk.finish_reason = "stop";
  chunk.executor_stats_json = R"({"module_name": "LLM"})";
  EXPECT_STREQ(GetOk<const char*>(litert_lm_stream_chunk_get_text, &chunk),
               "hello");
  EXPECT_STREQ(GetOk<const char*>(litert_lm_stream_chunk_get_error, &chunk),
               "boom");
  EXPECT_EQ(
      GetOk<LiteRtLmStatusCode>(litert_lm_stream_chunk_get_status_code, &chunk),
      kLiteRtLmStatusInvalidArgument);
  EXPECT_STREQ(
      GetOk<const char*>(litert_lm_stream_chunk_get_finish_reason, &chunk),
      "stop");
  EXPECT_STREQ(GetOk<const char*>(
                   litert_lm_stream_chunk_get_executor_stats_json, &chunk),
               R"({"module_name": "LLM"})");
  EXPECT_FALSE(GetOk<bool>(litert_lm_stream_chunk_is_final, &chunk));
}

TEST(EngineCErrorTest, TokenResultAccessors) {
  LiteRtLmTokenizeResult tokenize_result{{5, 6, 7}};
  EXPECT_EQ(
      GetOk<size_t>(litert_lm_tokenize_result_get_num_tokens, &tokenize_result),
      3);
  const int* tokens =
      GetOk<const int*>(litert_lm_tokenize_result_get_tokens, &tokenize_result);
  ASSERT_NE(tokens, nullptr);
  EXPECT_EQ(tokens[2], 7);

  LiteRtLmDetokenizeResult detokenize_result{"text"};
  EXPECT_STREQ(GetOk<const char*>(litert_lm_detokenize_result_get_string,
                                  &detokenize_result),
               "text");

  LiteRtLmTokenUnions token_unions;
  token_unions.tokens.emplace_back().token_union.set_token_str("<eos>");
  token_unions.tokens.emplace_back().token_union.mutable_token_ids()->add_ids(
      1);
  EXPECT_EQ(GetOk<size_t>(litert_lm_token_unions_get_num_tokens, &token_unions),
            2);
}

TEST(EngineCErrorTest, TokenUnionAccessorsRejectWrongVariant) {
  LiteRtLmTokenUnion string_union;
  string_union.token_union.set_token_str("<eos>");
  EXPECT_EQ(GetOk<LiteRtLmTokenUnionType>(litert_lm_token_union_get_type,
                                          &string_union),
            kLiteRtLmTokenUnionTypeString);
  EXPECT_STREQ(
      GetOk<const char*>(litert_lm_token_union_get_string, &string_union),
      "<eos>");

  LiteRtLmTokenUnion ids_union;
  ids_union.token_union.mutable_token_ids()->add_ids(1);
  EXPECT_EQ(
      GetOk<LiteRtLmTokenUnionType>(litert_lm_token_union_get_type, &ids_union),
      kLiteRtLmTokenUnionTypeIds);
  constexpr int kIntSentinel = -7;
  const char* out_string = "sentinel";
  const int* out_ids = &kIntSentinel;
  size_t out_num_ids = 77;
  ExpectAllReturn(
      {
          {"token_union_get_string on ids",
           [&] {
             return litert_lm_token_union_get_string(&ids_union, &out_string);
           }},
          {"token_union_get_ids on string",
           [&] {
             return litert_lm_token_union_get_ids(&string_union, &out_ids,
                                                  &out_num_ids);
           }},
      },
      kLiteRtLmStatusInvalidArgument, "does not contain");
  EXPECT_EQ(out_string, nullptr);
  EXPECT_EQ(out_ids, nullptr);
  EXPECT_EQ(out_num_ids, 77);
}

TEST(EngineCErrorTest, ConversationNullArgumentsSetError) {
  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_conversation_config_set_system_message(nullptr, "{}"),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("config must not be NULL"));

  ConversationConfigPtr config(CreateConversationConfig(),
                               &litert_lm_conversation_config_delete);
  ASSERT_NE(config, nullptr);
  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_conversation_config_set_tools(config.get(), nullptr),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("tools_json must not be NULL"));

  litert_lm_clear_last_error();
  EXPECT_EQ(
      litert_lm_conversation_optional_args_set_max_output_tokens(nullptr, 1),
      kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("args must not be NULL"));

  litert_lm_clear_last_error();
  const char* json = "sentinel";
  EXPECT_EQ(litert_lm_json_response_get_string(nullptr, &json),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(json, nullptr);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("response must not be NULL"));

  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_conversation_cancel_process(nullptr),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("Invalid conversation"));
}

TEST(EngineCStatusTest, ConversationConfigSettersReturnStatus) {
  ConversationConfigPtr config(CreateConversationConfig(),
                               &litert_lm_conversation_config_delete);
  ASSERT_NE(config, nullptr);
  SessionConfigPtr session_config(CreateSessionConfig(),
                                  &litert_lm_session_config_delete);
  ASSERT_NE(session_config, nullptr);
  std::unique_ptr<LiteRtLmThinkingConfig,
                  decltype(&litert_lm_thinking_config_delete)>
      thinking_config(CreateThinkingConfig(),
                      &litert_lm_thinking_config_delete);
  ASSERT_NE(thinking_config, nullptr);
  const LiteRtLmSessionConfig* session = session_config.get();
  const LiteRtLmThinkingConfig* thinking = thinking_config.get();
  using C = LiteRtLmConversationConfig;
  ExpectSettersReturnStatus<C>(
      config.get(),
      {
          {"set_session_config",
           [session](C* c) {
             return litert_lm_conversation_config_set_session_config(c,
                                                                     session);
           }},
          {"set_system_message",
           [](C* c) {
             return litert_lm_conversation_config_set_system_message(c, "hi");
           }},
          {"set_tools",
           [](C* c) {
             return litert_lm_conversation_config_set_tools(c, "[]");
           }},
          {"set_messages",
           [](C* c) {
             return litert_lm_conversation_config_set_messages(c, "[]");
           }},
          {"set_extra_context",
           [](C* c) {
             return litert_lm_conversation_config_set_extra_context(c, "{}");
           }},
          {"set_prompt_template",
           [](C* c) {
             return litert_lm_conversation_config_set_prompt_template(c, "t");
           }},
          {"set_enable_constrained_decoding",
           [](C* c) {
             return litert_lm_conversation_config_set_enable_constrained_decoding(  // NOLINT
                 c, true);
           }},
          {"set_constraint_provider",
           [](C* c) {
             return litert_lm_conversation_config_set_constraint_provider(
                 c, kLiteRtLmConstraintProviderTypeLlGuidance);
           }},
          {"set_constraint_provider_unset",
           [](C* c) {
             return litert_lm_conversation_config_set_constraint_provider(
                 c, kLiteRtLmConstraintProviderTypeNone);
           }},
          {"set_filter_channel_content_from_kv_cache",
           [](C* c) {
             return litert_lm_conversation_config_set_filter_channel_content_from_kv_cache(  // NOLINT
                 c, true);
           }},
          {"set_stream_tool_calls",
           [](C* c) {
             return litert_lm_conversation_config_set_stream_tool_calls(c, true,
                                                                        "tool");
           }},
          {"set_thinking_config",
           [thinking](C* c) {
             return litert_lm_conversation_config_set_thinking_config(c,
                                                                      thinking);
           }},
          {"set_allow_file_paths",
           [](C* c) {
             return litert_lm_conversation_config_set_allow_file_paths(c,
                                                                       false);
           }},
      });

  using T = LiteRtLmThinkingConfig;
  ExpectSettersReturnStatus<T>(
      thinking_config.get(),
      {
          {"set_enable_thinking",
           [](T* t) {
             return litert_lm_thinking_config_set_enable_thinking(t, false);
           }},
          {"set_thinking_token_budget",
           [](T* t) {
             return litert_lm_thinking_config_set_thinking_token_budget(t, 16);
           }},
      });
}

TEST(EngineCStatusTest, ConversationOptionalArgsSettersReturnStatus) {
  OptionalArgsPtr args(CreateConversationOptionalArgs(),
                       &litert_lm_conversation_optional_args_delete);
  ASSERT_NE(args, nullptr);
  RepetitionPenaltyConfigPtr repetition_config(
      CreateRepetitionPenaltyConfig(),
      &litert_lm_repetition_penalty_config_delete);
  ASSERT_NE(repetition_config, nullptr);
  const LiteRtLmRepetitionPenaltyConfig* repetition = repetition_config.get();
  using A = LiteRtLmConversationOptionalArgs;
  ExpectSettersReturnStatus<A>(
      args.get(),
      {
          {"set_repetition_penalty_config",
           [repetition](A* a) {
             return litert_lm_conversation_optional_args_set_repetition_penalty_config(  // NOLINT
                 a, repetition);
           }},
          {"set_no_repeat_ngram_config",
           [](A* a) {
             return litert_lm_conversation_optional_args_set_no_repeat_ngram_config(  // NOLINT
                 a, nullptr);
           }},
          {"set_suppress_tokens_config",
           [](A* a) {
             return litert_lm_conversation_optional_args_set_suppress_tokens_config(  // NOLINT
                 a, nullptr);
           }},
          {"set_visual_token_budget",
           [](A* a) {
             return litert_lm_conversation_optional_args_set_visual_token_budget(  // NOLINT
                 a, 70);
           }},
          {"set_max_output_tokens",
           [](A* a) {
             return litert_lm_conversation_optional_args_set_max_output_tokens(
                 a, 8);
           }},
          {"set_thinking_config",
           [](A* a) {
             return litert_lm_conversation_optional_args_set_thinking_config(
                 a, nullptr);
           }},
          {"set_constraint",
           [](A* a) {
             return litert_lm_conversation_optional_args_set_constraint(
                 a, kLiteRtLmConstraintTypeRegex, "a+");
           }},
          {"set_tool_choice",
           [](A* a) {
             return litert_lm_conversation_optional_args_set_tool_choice(
                 a, "\"auto\"");
           }},
          {"set_has_pending_message",
           [](A* a) {
             auto* const setter =
                 &litert_lm_conversation_optional_args_set_has_pending_message;
             return setter(a, true);
           }},
      });
}

TEST(EngineCStatusTest, ConversationSettersRejectUnknownEnums) {
  // LiteRtLmConstraintProviderType declares every value in its range (0 and 1),
  // so C++ cannot pass it an undeclared value without undefined behavior.
  // test_constraint_provider_rejects_unknown_value in python/litert_lm/
  // engine_test.py passes one through the C ABI instead.
  OptionalArgsPtr args(CreateConversationOptionalArgs(),
                       &litert_lm_conversation_optional_args_delete);
  ASSERT_NE(args, nullptr);
  litert_lm_clear_last_error();
  // 3 is within the enum's value range but is not a declared enumerator.
  EXPECT_EQ(litert_lm_conversation_optional_args_set_constraint(
                args.get(), static_cast<LiteRtLmConstraintType>(3), "a+"),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("Unknown LiteRtLmConstraintType"));
}

TEST(EngineCStatusTest, ConstraintProviderNoneUnsetsProvider) {
  ConversationConfigPtr config(CreateConversationConfig(),
                               &litert_lm_conversation_config_delete);
  ASSERT_NE(config, nullptr);
  EXPECT_FALSE(config->constraint_provider_type.has_value());

  ASSERT_EQ(litert_lm_conversation_config_set_constraint_provider(
                config.get(), kLiteRtLmConstraintProviderTypeLlGuidance),
            kLiteRtLmStatusOk);
  ASSERT_TRUE(config->constraint_provider_type.has_value());
  EXPECT_EQ(*config->constraint_provider_type,
            kLiteRtLmConstraintProviderTypeLlGuidance);

  ASSERT_EQ(litert_lm_conversation_config_set_constraint_provider(
                config.get(), kLiteRtLmConstraintProviderTypeNone),
            kLiteRtLmStatusOk);
  EXPECT_FALSE(config->constraint_provider_type.has_value());
}

TEST(EngineCStatusTest, OptionalArgsSetToolChoice) {
  using ::litert::lm::ToolChoice;
  OptionalArgsPtr args(CreateConversationOptionalArgs(),
                       &litert_lm_conversation_optional_args_delete);
  ASSERT_NE(args, nullptr);
  EXPECT_FALSE(args->tool_choice.has_value());

  ASSERT_EQ(litert_lm_conversation_optional_args_set_tool_choice(args.get(),
                                                                 "\"none\""),
            kLiteRtLmStatusOk);
  ASSERT_TRUE(args->tool_choice.has_value());
  EXPECT_TRUE(
      std::holds_alternative<ToolChoice::None>(args->tool_choice->choice));

  ASSERT_EQ(
      litert_lm_conversation_optional_args_set_tool_choice(
          args.get(),
          R"({"type": "allowed_tools", "allowed_tools": {"mode": "auto", )"
          R"("tools": [)"
          R"({"type": "function", "function": {"name": "get_weather"}}, )"
          R"({"type": "function", "function": {"name": "get_time"}}]}})"),
      kLiteRtLmStatusOk);
  ASSERT_TRUE(args->tool_choice.has_value());
  const auto* allowed_tools =
      std::get_if<ToolChoice::AllowedTools>(&args->tool_choice->choice);
  ASSERT_NE(allowed_tools, nullptr);
  EXPECT_THAT(allowed_tools->names, ElementsAre("get_weather", "get_time"));
  EXPECT_FALSE(allowed_tools->required);

  ASSERT_EQ(
      litert_lm_conversation_optional_args_set_tool_choice(
          args.get(),
          R"({"type": "allowed_tools", "allowed_tools": {"mode": "required", )"
          R"("tools": [)"
          R"({"type": "function", "function": {"name": "get_weather"}}]}})"),
      kLiteRtLmStatusOk);
  ASSERT_TRUE(args->tool_choice.has_value());
  allowed_tools =
      std::get_if<ToolChoice::AllowedTools>(&args->tool_choice->choice);
  ASSERT_NE(allowed_tools, nullptr);
  EXPECT_THAT(allowed_tools->names, ElementsAre("get_weather"));
  EXPECT_TRUE(allowed_tools->required);

  ASSERT_EQ(litert_lm_conversation_optional_args_set_tool_choice(
                args.get(),
                R"({"type": "function", "function": {"name": "get_weather"}})"),
            kLiteRtLmStatusOk);
  ASSERT_TRUE(args->tool_choice.has_value());
  const auto* forced_function =
      std::get_if<ToolChoice::ForcedFunction>(&args->tool_choice->choice);
  ASSERT_NE(forced_function, nullptr);
  EXPECT_EQ(forced_function->name, "get_weather");

  // Invalid values are rejected and keep the previous tool choice.
  for (const char* invalid_tool_choice : {
           "none",
           "\"sometimes\"",
           "1",
           R"({"type": "function"})",
           R"({"type": "function", "function": {"name": ""}})",
           R"({"type": "allowed_tools"})",
           R"({"type": "allowed_tools", "allowed_tools": {"mode": "auto", )"
           R"("tools": []}})",
           R"({"type": "allowed_tools", "allowed_tools": {"mode": "none", )"
           R"("tools": [{"type": "function", "function": {"name": "f"}}]}})",
           R"({"type": "allowed_tools", "allowed_tools": {"mode": "auto", )"
           R"("tools": [{"type": "function"}]}})",
       }) {
    SCOPED_TRACE(invalid_tool_choice);
    litert_lm_clear_last_error();
    EXPECT_EQ(litert_lm_conversation_optional_args_set_tool_choice(
                  args.get(), invalid_tool_choice),
              kLiteRtLmStatusInvalidArgument);
    EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
    ASSERT_TRUE(args->tool_choice.has_value());
    forced_function =
        std::get_if<ToolChoice::ForcedFunction>(&args->tool_choice->choice);
    ASSERT_NE(forced_function, nullptr);
    EXPECT_EQ(forced_function->name, "get_weather");
  }

  // NULL clears the tool choice.
  ASSERT_EQ(
      litert_lm_conversation_optional_args_set_tool_choice(args.get(), nullptr),
      kLiteRtLmStatusOk);
  EXPECT_FALSE(args->tool_choice.has_value());
}

TEST(EngineCStatusTest, OptionalArgsSetHasPendingMessage) {
  OptionalArgsPtr args(CreateConversationOptionalArgs(),
                       &litert_lm_conversation_optional_args_delete);
  ASSERT_NE(args, nullptr);
  EXPECT_FALSE(args->has_pending_message);

  ASSERT_EQ(litert_lm_conversation_optional_args_set_has_pending_message(
                args.get(), true),
            kLiteRtLmStatusOk);
  EXPECT_TRUE(args->has_pending_message);

  ASSERT_EQ(litert_lm_conversation_optional_args_set_has_pending_message(
                args.get(), false),
            kLiteRtLmStatusOk);
  EXPECT_FALSE(args->has_pending_message);

  litert_lm_clear_last_error();
  EXPECT_EQ(
      litert_lm_conversation_optional_args_set_has_pending_message(nullptr,
                                                                    true),
      kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              HasSubstr("must not be NULL"));
}

TEST(EngineCErrorTest, ExperimentalNullArgumentsSetError) {
  // A non-NULL sentinel, to check that pointer out-parameters are reset to
  // NULL on failure.
  auto* const kSentinelDebugInfo =
      reinterpret_cast<LiteRtLmSessionDebugInfo*>(0x1);
  const char kSentinelString[] = "sentinel";

  litert_lm_clear_last_error();
  LiteRtLmSessionDebugInfo* debug_info = kSentinelDebugInfo;
  int status = litert_lm_experimental_session_get_debug_info(
      /*session=*/nullptr, &debug_info);
  EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("Invalid session"));
  EXPECT_EQ(debug_info, nullptr);

  litert_lm_clear_last_error();
  debug_info = kSentinelDebugInfo;
  status = litert_lm_experimental_conversation_get_session_debug_info(
      /*conversation=*/nullptr, &debug_info);
  EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("Invalid conversation"));
  EXPECT_EQ(debug_info, nullptr);

  litert_lm_clear_last_error();
  const char* capture_dir = kSentinelString;
  status = litert_lm_experimental_session_debug_info_get_capture_dir(
      /*debug_info=*/nullptr, &capture_dir);
  EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("debug_info must not be NULL"));
  EXPECT_EQ(capture_dir, nullptr);
}

TEST(EngineCErrorTest, ExperimentalNullOutParamsReturnInvalidArgument) {
  LiteRtLmSessionDebugInfo debug_info;
  const std::vector<std::pair<std::string, std::function<int()>>> calls = {
      {"experimental_session_get_debug_info",
       [] {
         return litert_lm_experimental_session_get_debug_info(nullptr, nullptr);
       }},
      {"experimental_conversation_get_session_debug_info",
       [] {
         return litert_lm_experimental_conversation_get_session_debug_info(
             nullptr, nullptr);
       }},
      {"experimental_session_debug_info_get_capture_dir",
       [&debug_info] {
         return litert_lm_experimental_session_debug_info_get_capture_dir(
             &debug_info, nullptr);
       }},
  };
  for (const auto& [name, call] : calls) {
    SCOPED_TRACE(name);
    litert_lm_clear_last_error();
    const int status = call();
    EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
    EXPECT_THAT(litert_lm_get_last_error_message(),
                testing::HasSubstr("must not be NULL"));
  }
}

TEST(EngineCTest, ExperimentalSessionDebugInfoGetCaptureDir) {
  LiteRtLmSessionDebugInfo debug_info;
  debug_info.debug_info.capture_dir = "litert_lm_debugger/7";
  const char* capture_dir = nullptr;
  EXPECT_EQ(litert_lm_experimental_session_debug_info_get_capture_dir(
                &debug_info, &capture_dir),
            kLiteRtLmStatusOk);
  EXPECT_STREQ(capture_dir, "litert_lm_debugger/7");
}

TEST(EngineCTest, ExperimentalDebugInfo) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);
  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  auto* const kSentinelDebugInfo =
      reinterpret_cast<LiteRtLmSessionDebugInfo*>(0x1);

  // Some engines support only one session at a time, so query the session
  // before creating the conversation.
  SessionPtr session(CreateSession(engine.get(), /*config=*/nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);
  LiteRtLmSessionDebugInfo* session_debug_info = kSentinelDebugInfo;
  ASSERT_EQ(litert_lm_experimental_session_get_debug_info(session.get(),
                                                          &session_debug_info),
            kLiteRtLmStatusOk);
  EXPECT_NE(session_debug_info, kSentinelDebugInfo);
  // The debugger is off by default, so debug info is absent: success + NULL.
  EXPECT_EQ(session_debug_info, nullptr);
  litert_lm_experimental_session_debug_info_delete(session_debug_info);
  session.reset();

  ConversationConfigPtr conversation_config(
      CreateConversationConfig(), &litert_lm_conversation_config_delete);
  ASSERT_NE(conversation_config, nullptr);
  ConversationPtr conversation(
      CreateConversation(engine.get(), conversation_config.get()),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);
  LiteRtLmSessionDebugInfo* conversation_debug_info = kSentinelDebugInfo;
  ASSERT_EQ(litert_lm_experimental_conversation_get_session_debug_info(
                conversation.get(), &conversation_debug_info),
            kLiteRtLmStatusOk);
  EXPECT_NE(conversation_debug_info, kSentinelDebugInfo);
  EXPECT_EQ(conversation_debug_info, nullptr);
  litert_lm_experimental_session_debug_info_delete(conversation_debug_info);
}

TEST(EngineCTest, ExperimentalDebuggerWritesTokenTraceOnGenerate) {
  const std::string cache_dir =
      (std::filesystem::path(::testing::TempDir()) / "debugger_token_trace")
          .string();
  std::filesystem::remove_all(cache_dir);
  std::filesystem::create_directories(cache_dir);
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");
  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);
  ASSERT_EQ(litert_lm_engine_settings_set_cache_dir(settings.get(),
                                                    cache_dir.c_str()),
            kLiteRtLmStatusOk);
  ASSERT_EQ(litert_lm_experimental_engine_settings_set_enable_debugger(
                settings.get(), true),
            kLiteRtLmStatusOk);
  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);
  SessionPtr session(CreateSession(engine.get(), /*config=*/nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  const char* prompt = "Hello world!";
  InputDataPtr input_data(
      CreateInputData(kLiteRtLmInputDataTypeText, prompt, strlen(prompt)),
      &litert_lm_input_data_delete);
  ASSERT_NE(input_data, nullptr);
  const LiteRtLmInputData* inputs[] = {input_data.get()};
  ResponsesPtr responses(GenerateContent(session.get(), inputs, 1),
                         &litert_lm_responses_delete);
  ASSERT_NE(responses, nullptr);

  LiteRtLmSessionDebugInfo* debug_info = nullptr;
  ASSERT_EQ(
      litert_lm_experimental_session_get_debug_info(session.get(), &debug_info),
      kLiteRtLmStatusOk);
  ASSERT_NE(debug_info, nullptr);
  const char* capture_dir = nullptr;
  ASSERT_EQ(litert_lm_experimental_session_debug_info_get_capture_dir(
                debug_info, &capture_dir),
            kLiteRtLmStatusOk);
  const std::filesystem::path trace_path =
      std::filesystem::path(cache_dir) / capture_dir / "generated_tokens.jsonl";
  litert_lm_experimental_session_debug_info_delete(debug_info);
  EXPECT_TRUE(std::filesystem::exists(trace_path)) << trace_path;
  session.reset();
  engine.reset();
  std::filesystem::remove_all(cache_dir);
}

// Asserts that `status` is `expected_code` and a thread-local last error
// message was recorded.
void ExpectCanonicalFailure(int status, int expected_code) {
  EXPECT_EQ(status, expected_code);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
}

TEST(EngineCStatusTest, StatusFunctionsWithNullArgumentsReturnInvalidArgument) {
  const std::vector<std::pair<std::string, std::function<int()>>> calls = {
      {"session_config_set_lora_path",
       [] { return litert_lm_session_config_set_lora_path(nullptr, "a"); }},
      {"session_config_set_audio_lora_path",
       [] {
         return litert_lm_session_config_set_audio_lora_path(nullptr, "a");
       }},
      {"engine_settings_set_supported_lora_ranks",
       [] {
         const int ranks[] = {8};
         return litert_lm_engine_settings_set_supported_lora_ranks(nullptr,
                                                                   ranks, 1);
       }},
      {"engine_settings_set_supported_audio_lora_ranks",
       [] {
         const int ranks[] = {8};
         return litert_lm_engine_settings_set_supported_audio_lora_ranks(
             nullptr, ranks, 1);
       }},
      {"session_save_checkpoint",
       [] { return litert_lm_session_save_checkpoint(nullptr, "a"); }},
      {"session_rewind_to_checkpoint",
       [] { return litert_lm_session_rewind_to_checkpoint(nullptr, "a"); }},
      {"session_rewind_to_step",
       [] { return litert_lm_session_rewind_to_step(nullptr, 0); }},
      {"session_run_prefill",
       [] { return litert_lm_session_run_prefill(nullptr, nullptr, 0); }},
      {"session_run_decode_async",
       [] {
         return litert_lm_session_run_decode_async(nullptr, &StreamCallback,
                                                   nullptr);
       }},
      {"session_generate_content_stream",
       [] {
         return litert_lm_session_generate_content_stream(
             nullptr, nullptr, 0, &StreamCallback, nullptr);
       }},
      {"token_union_get_ids",
       [] {
         const int* ids = nullptr;
         size_t num_ids = 0;
         return litert_lm_token_union_get_ids(nullptr, &ids, &num_ids);
       }},
      {"conversation_send_message_stream",
       [] {
         return litert_lm_conversation_send_message_stream(
             nullptr, "{}", /*extra_context=*/nullptr,
             /*optional_args=*/nullptr, &StreamCallback, nullptr);
       }},
      {"experimental_engine_settings_set_enable_debugger",
       [] {
         return litert_lm_experimental_engine_settings_set_enable_debugger(
             nullptr, true);
       }},
      {"experimental_engine_update_gpu_enable_metal_residency_set",
       [] {
         return litert_lm_experimental_engine_update_gpu_enable_metal_residency_set(  // NOLINT
             nullptr, true);
       }},
  };
  for (const auto& [name, call] : calls) {
    SCOPED_TRACE(name);
    litert_lm_clear_last_error();
    ExpectCanonicalFailure(call(), kLiteRtLmStatusInvalidArgument);
  }
}

TEST(EngineCStatusTest, SessionConfigSetLoraPathMissingFileReturnsCode) {
  SessionConfigPtr config(CreateSessionConfig(),
                          &litert_lm_session_config_delete);
  ASSERT_NE(config, nullptr);

  litert_lm_clear_last_error();
  ExpectCanonicalFailure(
      litert_lm_session_config_set_lora_path(config.get(), ""),
      kLiteRtLmStatusInvalidArgument);

  litert_lm_clear_last_error();
  int status = litert_lm_session_config_set_lora_path(
      config.get(), "/nonexistent/litert_lm/lora.tflite");
  EXPECT_GT(status, kLiteRtLmStatusOk);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
}

TEST(EngineCStatusTest, SupportedAudioLoraRanksWithoutAudioFailsPrecondition) {
  EngineSettingsPtr settings(
      CreateEngineSettings("test_model_path_1", "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  const int ranks[] = {8};

  litert_lm_clear_last_error();
  ExpectCanonicalFailure(
      litert_lm_engine_settings_set_supported_audio_lora_ranks(settings.get(),
                                                               ranks, 1),
      kLiteRtLmStatusFailedPrecondition);

  litert_lm_clear_last_error();
  ExpectCanonicalFailure(litert_lm_engine_settings_set_supported_lora_ranks(
                             settings.get(), ranks, 0),
                         kLiteRtLmStatusInvalidArgument);
}

TEST(EngineCStatusTest, SessionRuntimeFailuresReturnCanonicalCode) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  SessionPtr session(CreateSession(engine.get(), /* session_config */ nullptr),
                     &litert_lm_session_delete);
  ASSERT_NE(session, nullptr);

  // A checkpoint that was never saved cannot be rewound to. The exact code is
  // determined by the runtime; it must be a canonical failure code and record
  // a last error message.
  litert_lm_clear_last_error();
  int status = litert_lm_session_rewind_to_checkpoint(session.get(),
                                                      "no_such_checkpoint");
  EXPECT_GT(status, kLiteRtLmStatusOk);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);

  litert_lm_clear_last_error();
  ExpectCanonicalFailure(
      litert_lm_session_save_checkpoint(session.get(), nullptr),
      kLiteRtLmStatusInvalidArgument);

  litert_lm_clear_last_error();
  ExpectCanonicalFailure(
      litert_lm_session_run_prefill(session.get(), nullptr, 0),
      kLiteRtLmStatusInvalidArgument);

  litert_lm_clear_last_error();
  ExpectCanonicalFailure(
      litert_lm_session_run_decode_async(session.get(), nullptr, nullptr),
      kLiteRtLmStatusInvalidArgument);

  litert_lm_clear_last_error();
  LiteRtLmResponses* out_responses = reinterpret_cast<LiteRtLmResponses*>(0x1);
  ExpectCanonicalFailure(litert_lm_session_generate_content(
                             session.get(), nullptr, 1, &out_responses),
                         kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(out_responses, nullptr);

  litert_lm_clear_last_error();
  ExpectCanonicalFailure(litert_lm_session_generate_content_stream(
                             session.get(), nullptr, 0, nullptr, nullptr),
                         kLiteRtLmStatusInvalidArgument);

  litert_lm_clear_last_error();
  ExpectCanonicalFailure(
      litert_lm_session_generate_content_stream(session.get(), nullptr, 1,
                                                &StreamCallback, nullptr),
      kLiteRtLmStatusInvalidArgument);

  litert_lm_clear_last_error();
  const char* null_target[] = {nullptr};
  out_responses = reinterpret_cast<LiteRtLmResponses*>(0x1);
  ExpectCanonicalFailure(
      litert_lm_session_run_text_scoring(session.get(), null_target, 1, false,
                                         &out_responses),
      kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(out_responses, nullptr);

  TokenUnionPtr start_token(GetStartToken(engine.get()),
                            &litert_lm_token_union_delete);
  if (start_token != nullptr) {
    litert_lm_clear_last_error();
    ExpectCanonicalFailure(
        litert_lm_token_union_get_ids(start_token.get(), nullptr, nullptr),
        kLiteRtLmStatusInvalidArgument);
  }
}

TEST(EngineCErrorTest, ConversationCreatorsReturnHandleThroughOutParam) {
  LiteRtLmConversationConfig* config = nullptr;
  ASSERT_EQ(litert_lm_conversation_config_create(&config), kLiteRtLmStatusOk);
  EXPECT_NE(config, nullptr);
  litert_lm_conversation_config_delete(config);

  LiteRtLmThinkingConfig* thinking_config = nullptr;
  ASSERT_EQ(litert_lm_thinking_config_create(&thinking_config),
            kLiteRtLmStatusOk);
  EXPECT_NE(thinking_config, nullptr);
  litert_lm_thinking_config_delete(thinking_config);

  LiteRtLmConversationOptionalArgs* optional_args = nullptr;
  ASSERT_EQ(litert_lm_conversation_optional_args_create(&optional_args),
            kLiteRtLmStatusOk);
  EXPECT_NE(optional_args, nullptr);
  litert_lm_conversation_optional_args_delete(optional_args);
}

TEST(EngineCErrorTest, ConversationFunctionsWithNullOutParamReturnError) {
  LiteRtLmJsonResponse response;
  ExpectAllReturn(
      {
          {"conversation_config_create",
           [] { return litert_lm_conversation_config_create(nullptr); }},
          {"thinking_config_create",
           [] { return litert_lm_thinking_config_create(nullptr); }},
          {"conversation_optional_args_create",
           [] { return litert_lm_conversation_optional_args_create(nullptr); }},
          {"conversation_create",
           [] {
             return litert_lm_conversation_create(nullptr, nullptr, nullptr);
           }},
          {"conversation_clone",
           [] { return litert_lm_conversation_clone(nullptr, nullptr); }},
          {"conversation_send_message",
           [] {
             return litert_lm_conversation_send_message(
                 nullptr, "{}", nullptr, nullptr, /*out_response=*/nullptr);
           }},
          // A valid response still fails without an out-parameter.
          {"json_response_get_string",
           [&] {
             return litert_lm_json_response_get_string(&response, nullptr);
           }},
          {"conversation_render_message_to_string",
           [] {
             return litert_lm_conversation_render_message_to_string(
                 nullptr, "{}", /*out_text=*/nullptr);
           }},
          {"conversation_render_preface_to_string",
           [] {
             return litert_lm_conversation_render_preface_to_string(nullptr,
                                                                    nullptr);
           }},
          {"conversation_get_benchmark_info",
           [] {
             return litert_lm_conversation_get_benchmark_info(nullptr, nullptr);
           }},
          {"conversation_get_token_count",
           [] {
             return litert_lm_conversation_get_token_count(nullptr, nullptr);
           }},
      },
      kLiteRtLmStatusInvalidArgument, "must not be NULL");
}

TEST(EngineCErrorTest, ConversationFunctionsWithNullHandleResetOutParam) {
  ExpectInvalidArgumentResetsOut<LiteRtLmConversation>(
      "conversation_create", [](LiteRtLmConversation** out) {
        return litert_lm_conversation_create(nullptr, nullptr, out);
      });
  ExpectInvalidArgumentResetsOut<LiteRtLmConversation>(
      "conversation_clone", [](LiteRtLmConversation** out) {
        return litert_lm_conversation_clone(nullptr, out);
      });
  ExpectInvalidArgumentResetsOut<LiteRtLmJsonResponse>(
      "conversation_send_message", [](LiteRtLmJsonResponse** out) {
        return litert_lm_conversation_send_message(nullptr, "{}", nullptr,
                                                   nullptr, out);
      });
  ExpectInvalidArgumentResetsOut<const char>(
      "json_response_get_string", [](const char** out) {
        return litert_lm_json_response_get_string(nullptr, out);
      });
  ExpectInvalidArgumentResetsOut<const char>(
      "conversation_render_message_to_string", [](const char** out) {
        return litert_lm_conversation_render_message_to_string(nullptr, "{}",
                                                               out);
      });
  ExpectInvalidArgumentResetsOut<const char>(
      "conversation_render_preface_to_string", [](const char** out) {
        return litert_lm_conversation_render_preface_to_string(nullptr, out);
      });
  ExpectInvalidArgumentResetsOut<const char>(
      "stream_chunk_get_finish_reason", [](const char** out) {
        return litert_lm_stream_chunk_get_finish_reason(nullptr, out);
      });
  ExpectInvalidArgumentResetsOut<const char>(
      "stream_chunk_get_executor_stats_json", [](const char** out) {
        return litert_lm_stream_chunk_get_executor_stats_json(nullptr, out);
      });
  ExpectInvalidArgumentResetsOut<LiteRtLmBenchmarkInfo>(
      "conversation_get_benchmark_info", [](LiteRtLmBenchmarkInfo** out) {
        return litert_lm_conversation_get_benchmark_info(nullptr, out);
      });

  // Scalar out-parameters are not written on failure.
  litert_lm_clear_last_error();
  size_t count = 42;
  const int status = litert_lm_conversation_get_token_count(nullptr, &count);
  EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("Invalid conversation"));
  EXPECT_EQ(count, 42u);
}

TEST(EngineCErrorTest, JsonResponseGetStringReturnsOwnedString) {
  LiteRtLmJsonResponse response;
  response.json_string = R"({"role":"model"})";
  const char* json = nullptr;
  ASSERT_EQ(litert_lm_json_response_get_string(&response, &json),
            kLiteRtLmStatusOk);
  EXPECT_EQ(json, response.json_string.c_str());
}

TEST(EngineCStatusTest, ConversationResultProducers) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");

  EngineSettingsPtr settings(
      CreateEngineSettings(task_path.c_str(), "cpu",
                           /* vision_backend_str */ nullptr,
                           /* audio_backend_str */ nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);
  litert_lm_engine_settings_set_max_num_tokens(settings.get(), 16);

  EnginePtr engine(CreateEngine(settings.get()), &litert_lm_engine_delete);
  ASSERT_NE(engine, nullptr);

  ConversationPtr conversation(
      CreateConversation(engine.get(), /*config=*/nullptr),
      &litert_lm_conversation_delete);
  ASSERT_NE(conversation, nullptr);

  // Token count succeeds and is delivered through the out-parameter.
  litert_lm_clear_last_error();
  size_t count = 0;
  const int count_status =
      litert_lm_conversation_get_token_count(conversation.get(), &count);
  if (count_status == kLiteRtLmStatusUnimplemented) {
    GTEST_SKIP() << "Token count is not supported by this engine.";
  }
  ASSERT_EQ(count_status, kLiteRtLmStatusOk);
  EXPECT_EQ(litert_lm_get_last_error_message(), nullptr);

  const char* message_json =
      R"({"role": "user", "content": [{"type": "text", "text": "Hello"}]})";
  const char* rendered = RenderMessage(conversation.get(), message_json);
  ASSERT_NE(rendered, nullptr);
  EXPECT_GT(strlen(rendered), 0);

  litert_lm_clear_last_error();
  EXPECT_EQ(litert_lm_conversation_send_message_stream(
                conversation.get(), message_json, nullptr, nullptr,
                /*callback=*/nullptr, nullptr),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              testing::HasSubstr("callback must not be NULL"));

  // Malformed message JSON is rejected and leaves the out-parameters NULL.
  const char* bad_json = "{not json";
  litert_lm_clear_last_error();
  LiteRtLmJsonResponse* response = reinterpret_cast<LiteRtLmJsonResponse*>(0x1);
  int status = litert_lm_conversation_send_message(conversation.get(), bad_json,
                                                   nullptr, nullptr, &response);
  EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  EXPECT_EQ(response, nullptr);

  litert_lm_clear_last_error();
  const char* text = "sentinel";
  status = litert_lm_conversation_render_message_to_string(conversation.get(),
                                                           bad_json, &text);
  EXPECT_EQ(status, kLiteRtLmStatusInvalidArgument);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  EXPECT_EQ(text, nullptr);

  // Benchmarking is not enabled for this engine. The exact code is determined
  // by the runtime; it must be a failure code and record a last error message.
  litert_lm_clear_last_error();
  LiteRtLmBenchmarkInfo* benchmark_info =
      reinterpret_cast<LiteRtLmBenchmarkInfo*>(0x1);
  status = litert_lm_conversation_get_benchmark_info(conversation.get(),
                                                     &benchmark_info);
  EXPECT_GT(status, kLiteRtLmStatusOk);
  EXPECT_NE(litert_lm_get_last_error_message(), nullptr);
  EXPECT_EQ(benchmark_info, nullptr);

  // Malformed message JSON is also rejected by send_message_stream.
  litert_lm_clear_last_error();
  auto noop_callback = +[](void*, const LiteRtLmStreamChunk*) {};
  EXPECT_EQ(litert_lm_conversation_send_message_stream(
                conversation.get(), bad_json, nullptr, nullptr, noop_callback,
                nullptr),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              HasSubstr("Failed to parse message JSON"));
}

TEST(EngineCStatusTest, InputDataCreateAllowsNullDataWithZeroSize) {
  for (const LiteRtLmInputDataType type :
       {kLiteRtLmInputDataTypeText, kLiteRtLmInputDataTypeImage,
        kLiteRtLmInputDataTypeImageEnd, kLiteRtLmInputDataTypeAudio,
        kLiteRtLmInputDataTypeAudioEnd}) {
    LiteRtLmInputData* raw = nullptr;
    ASSERT_EQ(
        litert_lm_input_data_create(type, /*data=*/nullptr, /*size=*/0, &raw),
        kLiteRtLmStatusOk);
    InputDataPtr guard(raw, &litert_lm_input_data_delete);
    EXPECT_NE(guard, nullptr);
  }

  litert_lm_clear_last_error();
  LiteRtLmInputData* out = reinterpret_cast<LiteRtLmInputData*>(0x1);
  EXPECT_EQ(litert_lm_input_data_create(kLiteRtLmInputDataTypeText,
                                        /*data=*/nullptr, /*size=*/1, &out),
            kLiteRtLmStatusInvalidArgument);
  EXPECT_EQ(out, nullptr);
  EXPECT_THAT(litert_lm_get_last_error_message(),
              HasSubstr("data must not be NULL when size is non-zero"));
}

TEST(EngineCStatusTest, BackendConfigMutatorsIgnoreMismatchedBackend) {
  EngineSettingsPtr gpu_settings(
      CreateEngineSettings("dummy_model_path", "gpu", nullptr, nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(gpu_settings, nullptr);
  EXPECT_EQ(litert_lm_engine_settings_set_num_threads(gpu_settings.get(), 4),
            kLiteRtLmStatusOk);
  EXPECT_EQ(
      litert_lm_engine_settings_set_prefill_chunk_size(gpu_settings.get(), 64),
      kLiteRtLmStatusOk);
  EXPECT_EQ(
      litert_lm_engine_settings_set_enable_ynnpack(gpu_settings.get(), true),
      kLiteRtLmStatusOk);

  EngineSettingsPtr cpu_settings(
      CreateEngineSettings("dummy_model_path", "cpu", nullptr, nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(cpu_settings, nullptr);
  EXPECT_EQ(litert_lm_engine_settings_set_gpu_decode_steps_per_sync(
                cpu_settings.get(), 2),
            kLiteRtLmStatusOk);
  EXPECT_EQ(litert_lm_engine_settings_set_gpu_wait_for_weight_uploads(
                cpu_settings.get(), true),
            kLiteRtLmStatusOk);
  EXPECT_EQ(litert_lm_engine_settings_set_use_ringbuffers_local_attention(
                cpu_settings.get(), true),
            kLiteRtLmStatusOk);
  EXPECT_EQ(
      litert_lm_experimental_engine_settings_set_head_chunked_attention_mib(
          cpu_settings.get(), 512),
      kLiteRtLmStatusOk);
  EXPECT_EQ(litert_lm_experimental_engine_settings_set_kv_cache_type(
                cpu_settings.get(), kLiteRtLmKvCacheTypeInt8),
            kLiteRtLmStatusOk);
}

TEST(EngineCStatusTest, OutOfRangeEnumsAcrossCAbiReturnInvalidArgument) {
  EngineSettingsPtr settings(
      CreateEngineSettings("dummy_model_path", "cpu", nullptr, nullptr),
      &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  LiteRtLmSpeculativeDecodingConfig* raw_spec_config = nullptr;
  ASSERT_EQ(litert_lm_speculative_decoding_config_create(&raw_spec_config),
            kLiteRtLmStatusOk);
  std::unique_ptr<LiteRtLmSpeculativeDecodingConfig,
                  decltype(&litert_lm_speculative_decoding_config_delete)>
      spec_config(raw_spec_config,
                  &litert_lm_speculative_decoding_config_delete);

  LiteRtLmConversationOptionalArgs* raw_opt_args = nullptr;
  ASSERT_EQ(litert_lm_conversation_optional_args_create(&raw_opt_args),
            kLiteRtLmStatusOk);
  std::unique_ptr<LiteRtLmConversationOptionalArgs,
                  decltype(&litert_lm_conversation_optional_args_delete)>
      opt_args(raw_opt_args, &litert_lm_conversation_optional_args_delete);

  LiteRtLmConversationConfig* raw_conv_config = nullptr;
  ASSERT_EQ(litert_lm_conversation_config_create(&raw_conv_config),
            kLiteRtLmStatusOk);
  std::unique_ptr<LiteRtLmConversationConfig,
                  decltype(&litert_lm_conversation_config_delete)>
      conv_config(raw_conv_config, &litert_lm_conversation_config_delete);

  for (const int bad : {-1, 6, 99, 1024}) {
    SCOPED_TRACE(bad);
    litert_lm_clear_last_error();
    EXPECT_EQ(c_abi_test_set_min_log_level(bad),
              kLiteRtLmStatusInvalidArgument);
    EXPECT_THAT(litert_lm_get_last_error_message(),
                HasSubstr("Unknown LiteRtLmLogSeverity"));
  }

  for (const int bad : {-1, 5, 99, 1024}) {
    SCOPED_TRACE(bad);
    litert_lm_clear_last_error();
    LiteRtLmInputData* out = reinterpret_cast<LiteRtLmInputData*>(0x1);
    EXPECT_EQ(c_abi_test_input_data_create(bad, "x", 1, &out),
              kLiteRtLmStatusInvalidArgument);
    EXPECT_EQ(out, nullptr);
    EXPECT_THAT(litert_lm_get_last_error_message(),
                HasSubstr("Unknown LiteRtLmInputDataType"));
  }

  for (const int bad : {-1, 4, 99, 1024}) {
    SCOPED_TRACE(bad);
    litert_lm_clear_last_error();
    LiteRtLmSamplerParams* out_params =
        reinterpret_cast<LiteRtLmSamplerParams*>(0x1);
    EXPECT_EQ(c_abi_test_sampler_params_create(bad, &out_params),
              kLiteRtLmStatusInvalidArgument);
    EXPECT_EQ(out_params, nullptr);
    EXPECT_THAT(litert_lm_get_last_error_message(),
                HasSubstr("Unknown LiteRtLmSamplerType"));

    litert_lm_clear_last_error();
    EXPECT_EQ(
        c_abi_test_speculative_decoding_config_set_mode(spec_config.get(), bad),
        kLiteRtLmStatusInvalidArgument);
    EXPECT_THAT(litert_lm_get_last_error_message(),
                HasSubstr("Invalid speculative decoding mode"));

    litert_lm_clear_last_error();
    EXPECT_EQ(c_abi_test_engine_settings_set_activation_data_type(
                  settings.get(), bad),
              kLiteRtLmStatusInvalidArgument);
    EXPECT_THAT(litert_lm_get_last_error_message(),
                HasSubstr("Unknown LiteRtLmActivationDataType"));

    litert_lm_clear_last_error();
    EXPECT_EQ(c_abi_test_conversation_optional_args_set_constraint(
                  opt_args.get(), bad, ".*"),
              kLiteRtLmStatusInvalidArgument);
    EXPECT_THAT(litert_lm_get_last_error_message(),
                HasSubstr("Unknown LiteRtLmConstraintType"));

    litert_lm_clear_last_error();
    EXPECT_EQ(c_abi_test_conversation_config_set_constraint_provider(
                  conv_config.get(), bad),
              kLiteRtLmStatusInvalidArgument);
    EXPECT_THAT(litert_lm_get_last_error_message(),
                HasSubstr("Unknown LiteRtLmConstraintProviderType"));
  }

  for (const int bad : {-1, 2, 99, 1024}) {
    SCOPED_TRACE(bad);
    litert_lm_clear_last_error();
    EXPECT_EQ(c_abi_test_experimental_engine_settings_set_kv_cache_type(
                  settings.get(), bad),
              kLiteRtLmStatusInvalidArgument);
    EXPECT_THAT(litert_lm_get_last_error_message(),
                HasSubstr("Unknown LiteRtLmKvCacheType"));
  }
}

TEST(EngineCTest, SetGpuUseIrModel) {
  const std::string task_path = GetTestdataPath(
      "litert_lm/runtime/testdata/test_lm_new_metadata.task");
  std::unique_ptr<LiteRtLmEngineSettings,
                  decltype(&litert_lm_engine_settings_delete)>
      settings(CreateEngineSettings(task_path.c_str(), "cpu", "gpu", "gpu"),
               &litert_lm_engine_settings_delete);
  ASSERT_NE(settings, nullptr);

  EXPECT_EQ(settings->settings->GetMainExecutorSettings().UseIrModel(),
            std::nullopt);
  EXPECT_EQ(settings->settings->GetVisionExecutorSettings()->UseIrModel(),
            std::nullopt);
  EXPECT_EQ(settings->settings->GetAudioExecutorSettings()->UseIrModel(),
            std::nullopt);

  EXPECT_EQ(litert_lm_experimental_engine_settings_set_gpu_use_ir_model(
                settings.get(), true),
            kLiteRtLmStatusOk);
  EXPECT_THAT(settings->settings->GetMainExecutorSettings().UseIrModel(),
              testing::Optional(true));
  EXPECT_THAT(settings->settings->GetVisionExecutorSettings()->UseIrModel(),
              testing::Optional(true));
  EXPECT_THAT(settings->settings->GetAudioExecutorSettings()->UseIrModel(),
              testing::Optional(true));

  EXPECT_EQ(litert_lm_experimental_engine_settings_set_gpu_use_ir_model(
                settings.get(), false),
            kLiteRtLmStatusOk);
  EXPECT_THAT(settings->settings->GetMainExecutorSettings().UseIrModel(),
              testing::Optional(false));
  EXPECT_THAT(settings->settings->GetVisionExecutorSettings()->UseIrModel(),
              testing::Optional(false));
  EXPECT_THAT(settings->settings->GetAudioExecutorSettings()->UseIrModel(),
              testing::Optional(false));
}

}  // namespace
