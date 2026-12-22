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

// LiteRT-LM engines on Tensor API models: tiny Qwen 3.5 and LFM 2 checkpoints
// with synthetic weights, on the hardware of `--tensor_api_hardware`. Sessions
// must generate the greedy tokens of the decoder itself, also when sessions
// interleave and across turns.

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "tensor/models/common/tensor_api_decoder.h"  // from @litert
#include "runtime/conversation/conversation.h"
#include "runtime/conversation/io_types.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_factory.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/tensor_api/test_util.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/proto/token.pb.h"
#include "runtime/util/test_utils.h"  // NOLINT

ABSL_FLAG(std::string, tensor_api_hardware, "cpu",
          "Hardware of the Tensor API backend under test: cpu or gpu.");

namespace litert::lm {
namespace {

namespace tensor_api = ::litert::tensor::models::common;

using ::litert::lm::tensor_api_testing::MakeMinimalGgufHeader;
using ::litert::lm::tensor_api_testing::MakeTempDir;
using ::litert::lm::tensor_api_testing::WordLevelTokenizerJson;
using ::litert::lm::tensor_api_testing::WriteFile;
using ::testing::ElementsAre;
using ::testing::status::IsOkAndHolds;

constexpr int kVocabSize = 64;
constexpr int kMaxNumTokens = 64;
constexpr int kNumDecodeTokens = 6;

bool OnGpu() { return absl::GetFlag(FLAGS_tensor_api_hardware) == "gpu"; }

struct TinyModel {
  std::string name;
  std::string config_json;
};

// Hybrid models re-prefill on a rewind; the all-attention one truncates.
std::vector<TinyModel> TinyModels() {
  constexpr absl::string_view kQwen3_5Fields = R"(
    "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
    "num_hidden_layers": 2, "rms_norm_eps": 1e-6, "tie_word_embeddings": true,
    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
    "attn_output_gate": true, "rope_theta": 10000.0,
    "partial_rotary_factor": 0.5, "linear_num_key_heads": 2,
    "linear_num_value_heads": 2, "linear_key_head_dim": 16,
    "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4)";
  return {
      {"qwen3_5_hybrid",
       absl::StrCat(R"({"model_type": "qwen3_5_text",)", kQwen3_5Fields,
                    R"(, "layer_types": ["linear_attention", )",
                    R"("full_attention"]})")},
      {"qwen3_5_attention",
       absl::StrCat(R"({"model_type": "qwen3_5_text",)", kQwen3_5Fields,
                    R"(, "layer_types": ["full_attention", )",
                    R"("full_attention"]})")},
      {"gemma4", R"({
         "model_type": "gemma4", "vocab_size": 64, "hidden_size": 32,
         "intermediate_size": 64, "num_hidden_layers": 4,
         "num_attention_heads": 2, "num_key_value_heads": 1,
         "head_dim": 16, "global_head_dim": 32, "sliding_window": 16,
         "num_kv_shared_layers": 2, "vocab_size_per_layer_input": 64,
         "hidden_size_per_layer_input": 16, "use_double_wide_mlp": true,
         "layer_types": ["sliding_attention", "full_attention",
                         "sliding_attention", "full_attention"]
       })"},
      {"lfm2", R"({
         "model_type": "lfm2", "vocab_size": 64, "hidden_size": 32,
         "intermediate_size": 96, "block_multiple_of": 32,
         "num_hidden_layers": 2, "num_attention_heads": 2,
         "num_key_value_heads": 1, "layer_types": ["conv", "full_attention"]
       })"},
      {"qwen3", R"({
         "model_type": "qwen3", "vocab_size": 64, "hidden_size": 32,
         "intermediate_size": 64, "num_hidden_layers": 2,
         "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
         "tie_word_embeddings": true
       })"},
  };
}

constexpr absl::string_view kChatTemplate =
    "{%- for message in messages -%}"
    "{{- '<|im_start|>' + message['role'] + '\\n' -}}"
    "{%- if message['content'] is string -%}{{- message['content'] -}}"
    "{%- else -%}{%- for item in message['content'] -%}"
    "{%- if item['type'] == 'text' -%}{{- item['text'] -}}{%- endif -%}"
    "{%- endfor -%}{%- endif -%}"
    "{{- '<|im_end|>\\n' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}"
    "{%- endif -%}";

std::string WriteModelDir(const TinyModel& model) {
  const std::string dir = MakeTempDir(model.name);
  WriteFile(dir, "config.json", model.config_json);
  WriteFile(dir, "tokenizer.json", WordLevelTokenizerJson(kVocabSize));
  WriteFile(dir, "tokenizer_config.json",
            nlohmann::json{{"eos_token", "<|im_end|>"},
                           {"chat_template", kChatTemplate}}
                .dump());
  return dir;
}

// The greedy continuation of `prompt`, from the decoder of `model_dir`.
absl::StatusOr<std::vector<int>> DecoderGreedyTokens(
    const std::string& model_dir, const std::vector<int>& prompt) {
  ABSL_ASSIGN_OR_RETURN(const std::string model_type,
                        tensor_api::ReadModelType(model_dir));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<tensor_api::TensorApiDecoder> decoder,
      tensor_api::DecoderRegistry::Instance().Create(
          model_type, {.model_dir = model_dir,
                       .hardware = OnGpu() ? tensor_api::DecoderHardware::kGpu
                                           : tensor_api::DecoderHardware::kCpu,
                       .max_seq_len = kMaxNumTokens,
                       .num_threads = 1,
                       .synthetic_weights = true}));
  ABSL_ASSIGN_OR_RETURN(std::vector<float> logits, decoder->Append(prompt));
  std::vector<int> tokens;
  while (true) {
    tokens.push_back(static_cast<int>(
        std::max_element(logits.begin(), logits.end()) - logits.begin()));
    if (tokens.size() == kNumDecodeTokens) {
      return tokens;
    }
    ABSL_ASSIGN_OR_RETURN(logits, decoder->Append({tokens.back()}));
  }
}

absl::StatusOr<std::unique_ptr<Engine>> CreateEngine(
    const std::string& model_dir) {
  ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
                        ModelAssets::Create(model_dir));
  // No checkpoint: synthetic weights.
  model_assets.SetFakeWeightsMode(
      FakeWeightsMode::FAKE_WEIGHTS_8BITS_ALL_LAYERS);
  ABSL_ASSIGN_OR_RETURN(
      const Backend backend,
      GetBackendFromString(OnGpu() ? "tensor_api_gpu" : "tensor_api_cpu"));
  ABSL_ASSIGN_OR_RETURN(
      EngineSettings engine_settings,
      EngineSettings::CreateDefault(std::move(model_assets), backend));
  LlmExecutorSettings& executor_settings =
      engine_settings.GetMutableMainExecutorSettings();
  executor_settings.SetMaxNumTokens(kMaxNumTokens);
  CpuConfig cpu_config;
  cpu_config.number_of_threads = 1;
  executor_settings.SetBackendConfig(cpu_config);
  return EngineFactory::CreateDefault(std::move(engine_settings));
}

// Greedy decoding of `kNumDecodeTokens` tokens, stopping only at `stop_token`.
SessionConfig GreedySessionConfig(int stop_token) {
  SessionConfig session_config = SessionConfig::CreateDefault();
  proto::SamplerParameters& sampler_params =
      session_config.GetMutableSamplerParams();
  sampler_params.set_type(proto::SamplerParameters::TOP_P);
  sampler_params.set_k(1);
  sampler_params.set_p(0.95f);
  sampler_params.set_temperature(0.0f);
  session_config.GetMutableStopTokenIds() = {{stop_token}};
  session_config.SetMaxOutputTokens(kNumDecodeTokens);
  return session_config;
}

// A word token that none of `token_lists` holds.
int UnusedToken(const std::vector<std::vector<int>>& token_lists) {
  for (int token = 3; token < kVocabSize; ++token) {
    if (std::none_of(token_lists.begin(), token_lists.end(),
                     [token](const std::vector<int>& tokens) {
                       return std::find(tokens.begin(), tokens.end(), token) !=
                              tokens.end();
                     })) {
      return token;
    }
  }
  return 0;
}

absl::Status Prefill(Engine::Session& session, absl::string_view text) {
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText(std::string(text)));
  return session.RunPrefill(inputs);
}

absl::StatusOr<std::vector<int>> DecodeTokens(Engine::Session& session) {
  ABSL_ASSIGN_OR_RETURN(Responses responses, session.RunDecode());
  if (responses.GetTokenIds().size() != 1) {
    return absl::InternalError("Expected one candidate.");
  }
  return responses.GetTokenIds()[0];
}

std::vector<int> Concat(std::vector<int> a, const std::vector<int>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

class TensorApiEngineTest : public ::testing::TestWithParam<TinyModel> {};

TEST_P(TensorApiEngineTest, SessionsGenerateTheDecoderGreedyTokens) {
  const std::string model_dir = WriteModelDir(GetParam());
  const std::vector<int> prompt_a = {3, 4, 5, 6};
  const std::vector<int> prompt_b = {9, 8, 7};
  ASSERT_OK_AND_ASSIGN(const std::vector<int> expected_a,
                       DecoderGreedyTokens(model_dir, prompt_a));
  ASSERT_OK_AND_ASSIGN(const std::vector<int> expected_b,
                       DecoderGreedyTokens(model_dir, prompt_b));
  // The second turn of session A follows its first prompt and reply.
  const std::vector<int> turn2_a = Concat(Concat(prompt_a, expected_a), {10});
  ASSERT_OK_AND_ASSIGN(const std::vector<int> expected_turn2_a,
                       DecoderGreedyTokens(model_dir, turn2_a));
  const int stop_token =
      UnusedToken({expected_a, expected_b, expected_turn2_a});
  ASSERT_GE(stop_token, 3);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> engine, CreateEngine(model_dir));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine::Session> session_a,
                       engine->CreateSession(GreedySessionConfig(stop_token)));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine::Session> session_b,
                       engine->CreateSession(GreedySessionConfig(stop_token)));

  // Interleaved, so that every step switches the executor's context.
  ASSERT_OK(Prefill(*session_a, "t3 t4 t5 t6"));
  ASSERT_OK(Prefill(*session_b, "t9 t8 t7"));
  EXPECT_THAT(DecodeTokens(*session_a), IsOkAndHolds(expected_a));
  EXPECT_THAT(DecodeTokens(*session_b), IsOkAndHolds(expected_b));
  ASSERT_OK(Prefill(*session_a, "t10"));
  EXPECT_THAT(DecodeTokens(*session_a), IsOkAndHolds(expected_turn2_a));
}

TEST_P(TensorApiEngineTest, ConversationsUseTheCheckpointChatTemplate) {
  const std::string model_dir = WriteModelDir(GetParam());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> engine, CreateEngine(model_dir));
  const std::optional<proto::LlmMetadata>& metadata =
      engine->GetEngineSettings().GetLlmMetadata();
  ASSERT_TRUE(metadata.has_value());
  EXPECT_EQ(metadata->jinja_prompt_template(), kChatTemplate);
  EXPECT_THAT(metadata->stop_tokens(0).token_ids().ids(), ElementsAre(2));

  ASSERT_OK_AND_ASSIGN(
      ConversationConfig conversation_config,
      ConversationConfig::Builder()
          .SetSessionConfig(GreedySessionConfig(/*stop_token=*/2))
          .Build(*engine));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Conversation> conversation,
                       Conversation::Create(*engine, conversation_config));
  ASSERT_OK_AND_ASSIGN(const Message reply,
                       conversation->SendMessage(nlohmann::ordered_json{
                           {"role", "user"}, {"content", "t3 t4 t5"}}));
  EXPECT_EQ(reply["role"], "assistant");
}

INSTANTIATE_TEST_SUITE_P(TinyModels, TensorApiEngineTest,
                         ::testing::ValuesIn(TinyModels()),
                         [](const ::testing::TestParamInfo<TinyModel>& info) {
                           return info.param.name;
                         });

TEST(TensorApiEngineStandaloneGgufTest, RunsSessionFromStandaloneGgufFile) {
  const std::string dir = MakeTempDir("standalone_qwen3_5_gguf");
  const std::string gguf_bytes = MakeMinimalGgufHeader(
      {{"general.architecture", "qwen35"},
       {"tokenizer.huggingface.json", WordLevelTokenizerJson(kVocabSize)},
       {"tokenizer.chat_template", std::string(kChatTemplate)}},
      {{"qwen35.vocab_size", kVocabSize},
       {"qwen35.block_count", 2},
       {"qwen35.context_length", kMaxNumTokens},
       {"qwen35.embedding_length", 32},
       {"qwen35.feed_forward_length", 64},
       {"qwen35.attention.head_count", 2},
       {"qwen35.attention.head_count_kv", 1},
       {"qwen35.attention.key_length", 32},
       {"qwen35.rope.dimension_count", 16},
       {"qwen35.ssm.conv_kernel", 4},
       {"qwen35.ssm.state_size", 16},
       {"qwen35.ssm.group_count", 2},
       {"qwen35.ssm.time_step_rank", 2},
       {"qwen35.ssm.inner_size", 32},
       {"qwen35.full_attention_interval", 2},
       {"tokenizer.ggml.eos_token_id", 2}});
  WriteFile(dir, "tiny_qwen3_5.gguf", gguf_bytes);
  const std::string gguf_path = absl::StrCat(dir, "/tiny_qwen3_5.gguf");

  const std::vector<int> prompt = {3, 4, 5};
  ASSERT_OK_AND_ASSIGN(const std::vector<int> expected,
                       DecoderGreedyTokens(gguf_path, prompt));
  const int stop_token = UnusedToken({expected});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> engine, CreateEngine(gguf_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine::Session> session,
                       engine->CreateSession(GreedySessionConfig(stop_token)));
  ASSERT_OK(Prefill(*session, "t3 t4 t5"));
  EXPECT_THAT(DecodeTokens(*session), IsOkAndHolds(expected));
}

// A `qwen3` GGUF header: the generic GQA config synthesis (explicit
// `key_length` head_dim, tied head without `output.weight`).
TEST(TensorApiEngineStandaloneGgufTest, RunsQwen3SessionFromStandaloneGguf) {
  const std::string dir = MakeTempDir("standalone_qwen3_gguf");
  const std::string gguf_bytes = MakeMinimalGgufHeader(
      {{"general.architecture", "qwen3"},
       {"tokenizer.huggingface.json", WordLevelTokenizerJson(kVocabSize)},
       {"tokenizer.chat_template", std::string(kChatTemplate)}},
      {{"qwen3.vocab_size", kVocabSize},
       {"qwen3.block_count", 2},
       {"qwen3.context_length", kMaxNumTokens},
       {"qwen3.embedding_length", 32},
       {"qwen3.feed_forward_length", 64},
       {"qwen3.attention.head_count", 4},
       {"qwen3.attention.head_count_kv", 2},
       {"qwen3.attention.key_length", 16},
       {"tokenizer.ggml.eos_token_id", 2}});
  WriteFile(dir, "tiny_qwen3.gguf", gguf_bytes);
  const std::string gguf_path = absl::StrCat(dir, "/tiny_qwen3.gguf");

  const std::vector<int> prompt = {3, 4, 5};
  ASSERT_OK_AND_ASSIGN(const std::vector<int> expected,
                       DecoderGreedyTokens(gguf_path, prompt));
  const int stop_token = UnusedToken({expected});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine> engine, CreateEngine(gguf_path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Engine::Session> session,
                       engine->CreateSession(GreedySessionConfig(stop_token)));
  ASSERT_OK(Prefill(*session, "t3 t4 t5"));
  EXPECT_THAT(DecodeTokens(*session), IsOkAndHolds(expected));
}

}  // namespace
}  // namespace litert::lm
