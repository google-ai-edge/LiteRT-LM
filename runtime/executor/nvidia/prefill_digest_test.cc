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

#include "runtime/executor/nvidia/prefill_digest.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/nvidia/host_test_util.h"
#include "runtime/executor/nvidia/prefill_host_executor.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_backend_testing.h"
#include "runtime/executor/nvidia/speculative_drafter_executor.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::SizeIs;

constexpr char kDigestVariable[] = "LITERT_NVIDIA_PREFILL_DIGEST";
constexpr char kDigestPrefix[] = "NVIDIA prefill digest";

// The rows of the prefill signature of the fake base model, and the sizes of
// a row of its inputs.
constexpr int kRows = kFakePrefillLength;
constexpr int kPerLayerFloats = 4;

// The 32 bytes of the CRC32C test vectors of RFC 3720, B.4.
std::string Zeros() { return std::string(32, '\0'); }
std::string Ones() { return std::string(32, '\xff'); }
std::string Incrementing() {
  std::string bytes;
  for (int i = 0; i < 32; ++i) {
    bytes.push_back(static_cast<char>(i));
  }
  return bytes;
}
std::string Decrementing() {
  std::string bytes = Incrementing();
  std::reverse(bytes.begin(), bytes.end());
  return bytes;
}

TEST(PrefillDigestTest, FormatsTheChecksumOfEveryInput) {
  PrefillDigest digest(/*num_tokens=*/40);
  digest.AddCall();
  digest.Extend(PrefillDigestInput::kEmbeddings, Zeros());
  digest.Extend(PrefillDigestInput::kPerLayerEmbeddings, Ones());
  digest.Extend(PrefillDigestInput::kMask, Incrementing());
  digest.Extend(PrefillDigestInput::kPositions, Decrementing());
  EXPECT_EQ(digest.Format(),
            "NVIDIA prefill digest: tokens=40 calls=1 embeddings=8a9136aa "
            "per_layer_embeddings=62a8ab43 mask=46dd794e positions=113fdb5c");
}

TEST(PrefillDigestTest, AnInputThatNoCallHadIsADash) {
  PrefillDigest digest(/*num_tokens=*/3);
  EXPECT_EQ(digest.Format(),
            "NVIDIA prefill digest: tokens=3 calls=0 embeddings=- "
            "per_layer_embeddings=- mask=- positions=-");
  digest.AddCall();
  digest.AddCall();
  digest.Extend(PrefillDigestInput::kPositions, Zeros());
  // An input of no bytes is not an input that no call had.
  digest.Extend(PrefillDigestInput::kMask, "");
  EXPECT_EQ(digest.Format(),
            "NVIDIA prefill digest: tokens=3 calls=2 embeddings=- "
            "per_layer_embeddings=- mask=00000000 positions=8a9136aa");
}

TEST(PrefillDigestTest, ChecksumsTheBytesOfTheCallsInTheirOrder) {
  const std::string bytes = Incrementing();
  PrefillDigest whole(/*num_tokens=*/1);
  whole.Extend(PrefillDigestInput::kMask, bytes);
  PrefillDigest in_two_calls(/*num_tokens=*/1);
  in_two_calls.Extend(PrefillDigestInput::kMask, bytes.substr(0, 10));
  in_two_calls.Extend(PrefillDigestInput::kMask, bytes.substr(10));
  PrefillDigest in_the_other_order(/*num_tokens=*/1);
  in_the_other_order.Extend(PrefillDigestInput::kMask, bytes.substr(10));
  in_the_other_order.Extend(PrefillDigestInput::kMask, bytes.substr(0, 10));
  EXPECT_EQ(in_two_calls.Format(), whole.Format());
  EXPECT_NE(in_the_other_order.Format(), whole.Format());
}

TEST(PrefillDigestTest, ChangesWithOneByteOfAnyInput) {
  const std::vector<PrefillDigestInput> inputs = {
      PrefillDigestInput::kEmbeddings, PrefillDigestInput::kPerLayerEmbeddings,
      PrefillDigestInput::kMask, PrefillDigestInput::kPositions};
  const auto digest_of = [&](int changed_input, size_t changed_byte) {
    PrefillDigest digest(/*num_tokens=*/8);
    for (int call = 0; call < 2; ++call) {
      digest.AddCall();
      for (size_t i = 0; i < inputs.size(); ++i) {
        std::string bytes(1000, static_cast<char>('a' + i));
        if (call == 1 && static_cast<int>(i) == changed_input) {
          bytes[changed_byte] ^= 1;
        }
        digest.Extend(inputs[i], bytes);
      }
    }
    return digest.Format();
  };
  const std::string unchanged = digest_of(/*changed_input=*/-1, 0);
  EXPECT_EQ(digest_of(/*changed_input=*/-1, 0), unchanged);
  std::vector<std::string> lines = {unchanged};
  for (int input = 0; input < 4; ++input) {
    // The last byte of the buffer of a call counts like the first.
    for (size_t byte : {size_t{0}, size_t{999}}) {
      lines.push_back(digest_of(input, byte));
    }
  }
  std::sort(lines.begin(), lines.end());
  EXPECT_EQ(std::adjacent_find(lines.begin(), lines.end()), lines.end())
      << "Every change gives another line.";
}

// The bytes of `values`.
template <typename T>
std::string BytesOf(const std::vector<T>& values) {
  return std::string(reinterpret_cast<const char*>(values.data()),
                     values.size() * sizeof(T));
}

// The line that the stock executor's prefill of `prompt` with the fake models
// must give, from what the fake models compute and how the stock executor
// fills the inputs of each call: the rows of the tokens before the last one,
// which it keeps for the next call, and after them rows of token 0 without a
// position or a mask.
std::string ExpectedLine(const std::vector<int>& prompt) {
  PrefillDigest digest(prompt.size());
  const auto token_at = [&](int position) {
    return position < 0 ? 0 : prompt[position];
  };
  const int num_rows = static_cast<int>(prompt.size()) - 1;
  // The first call has no token kept from before, so one row less.
  int start = 0;
  int valid = std::min(num_rows, kRows - 1);
  while (start < num_rows) {
    std::vector<float> embeddings;
    std::vector<float> per_layer;
    std::vector<int32_t> positions;
    std::vector<uint8_t> mask(kRows * kFakeContextSize, 0);
    for (int row = 0; row < kRows; ++row) {
      const bool has_token = row < valid;
      const int position = start + row;
      const int token = has_token ? token_at(position) : 0;
      embeddings.insert(
          embeddings.end(),
          {static_cast<float>(token),
           static_cast<float>((token * 3 + 1) % kFakeVocabSize),
           static_cast<float>((token * 5 + 2) % kFakeVocabSize), 1.0f});
      const int before = has_token ? token_at(position - 1) : 0;
      const int two_before = has_token ? token_at(position - 2) : 0;
      per_layer.insert(per_layer.end(),
                       {static_cast<float>(two_before + 2 * before + 3 * token),
                        static_cast<float>(token), static_cast<float>(before),
                        static_cast<float>(two_before)});
      positions.push_back(has_token ? position : 0);
      if (has_token) {
        std::fill_n(mask.begin() + row * kFakeContextSize, position + 1, 1);
      }
    }
    EXPECT_EQ(per_layer.size(), kRows * kPerLayerFloats);
    digest.AddCall();
    digest.Extend(PrefillDigestInput::kEmbeddings, BytesOf(embeddings));
    digest.Extend(PrefillDigestInput::kPerLayerEmbeddings, BytesOf(per_layer));
    digest.Extend(PrefillDigestInput::kMask, BytesOf(mask));
    digest.Extend(PrefillDigestInput::kPositions, BytesOf(positions));
    start += valid;
    valid = std::min(num_rows - start, kRows);
  }
  return digest.Format();
}

// The executors of the CPU test route with the fake models of the stateful
// MTP drafter.
class PrefillDigestExecutorTest : public ::testing::Test {
 protected:
  void TearDown() override {
    // Removes the registration that a test left.
    UpdateSpeculativeBackendRegistration(SpeculativeBackendRequest(),
                                         /*resources=*/nullptr, /*kinds=*/{});
  }

  // The executor of a run without a drafter, with what the environment asks
  // for, and a new context.
  std::unique_ptr<LlmExecutor> CreatePlainExecutor() {
    auto resources = FakeStatefulModelResources::Create();
    EXPECT_OK(resources);
    if (!resources.ok()) {
      return nullptr;
    }
    plain_resources_.push_back(*std::move(resources));
    auto executor =
        CreatePrefillHostExecutor(FakeBaseSettings(), *plain_resources_.back());
    EXPECT_OK(executor);
    if (!executor.ok()) {
      return nullptr;
    }
    EXPECT_OK(StartGreedyContext(**executor));
    return *std::move(executor);
  }

  // The executor of a run with a drafter, with what the environment asks
  // for, and a new context.
  std::unique_ptr<LlmExecutor> CreateDrafterExecutor() {
    auto resources = FakeStatefulModelResources::Create(
        FakeStatefulModelBundle{.drafter_file = "fake_drafter_exact.tflite"});
    EXPECT_OK(resources);
    if (!resources.ok()) {
      return nullptr;
    }
    drafter_resources_ = *std::move(resources);
    EXPECT_TRUE(UpdateSpeculativeBackendRegistration(
        SpeculativeBackendRequest{.backend = Backend::CPU,
                                  .mode = SpeculativeDecodingMode::kOn,
                                  .test_on_cpu = true},
        drafter_resources_.get(), BuiltinSpeculativeDrafterKinds()));
    auto executor = ExecutorBackendRegistry::Instance().Create(
        Backend::CPU,
        FakeBaseSettings(
            SpeculativeDecodingMode::kOn,
            {"prefill_8", "decode", "verify", "verify_2", "verify_3"}),
        *drafter_resources_);
    EXPECT_OK(executor);
    if (!executor.ok()) {
      return nullptr;
    }
    EXPECT_OK(StartGreedyContext(**executor));
    return *std::move(executor);
  }

  // Declared before the executors of the tests: destroyed after them.
  std::vector<std::unique_ptr<FakeStatefulModelResources>> plain_resources_;
  std::unique_ptr<FakeStatefulModelResources> drafter_resources_;
};

TEST_F(PrefillDigestExecutorTest, DigestsWhatTheModelIsGivenInOneCall) {
  const ScopedEnvironmentVariable variable(kDigestVariable, "1");
  LoggedLines log(kDigestPrefix);
  const std::unique_ptr<LlmExecutor> executor = CreatePlainExecutor();
  ASSERT_NE(executor, nullptr);

  // Four rows of tokens and four rows without: the digest has them all.
  const std::vector<int> prompt = FakePrompt(5);
  ASSERT_OK(PrefillTokens(*executor, prompt));
  EXPECT_THAT(log.lines(), ElementsAre(ExpectedLine(prompt)));
  EXPECT_THAT(log.lines(), ElementsAre(testing::StartsWith(
                               "NVIDIA prefill digest: tokens=5 calls=1 "
                               "embeddings=")));
  EXPECT_THAT(DecodeTokens(*executor, 10),
              testing::status::IsOkAndHolds(FakeBaseTokensAfter(prompt, 10)));
  EXPECT_THAT(log.lines(), SizeIs(1)) << "A decode step is not digested.";
}

TEST_F(PrefillDigestExecutorTest, DigestsTheCallsOfATurn) {
  const ScopedEnvironmentVariable variable(kDigestVariable, "1");
  LoggedLines log(kDigestPrefix);
  const std::unique_ptr<LlmExecutor> executor = CreatePlainExecutor();
  ASSERT_NE(executor, nullptr);

  const std::vector<int> prompt = FakePrompt(40);
  ASSERT_OK(PrefillTokens(*executor, prompt));
  EXPECT_THAT(log.lines(), ElementsAre(ExpectedLine(prompt)));
  EXPECT_THAT(log.lines(), ElementsAre(testing::StartsWith(
                               "NVIDIA prefill digest: tokens=40 calls=5 "
                               "embeddings=")));
}

TEST_F(PrefillDigestExecutorTest, TwoRunsOfAPromptLogTheSameLine) {
  const ScopedEnvironmentVariable variable(kDigestVariable, "1");
  LoggedLines log(kDigestPrefix);
  const std::vector<int> prompt = FakePrompt(17);
  std::vector<int> other_prompt = prompt;
  other_prompt[9] = prompt[9] % (kFakeVocabSize - 1) + 1;
  for (const std::vector<int>& tokens : {prompt, prompt, other_prompt}) {
    const std::unique_ptr<LlmExecutor> executor = CreatePlainExecutor();
    ASSERT_NE(executor, nullptr);
    ASSERT_OK(PrefillTokens(*executor, tokens));
  }
  ASSERT_THAT(log.lines(), SizeIs(3));
  EXPECT_EQ(log.lines()[1], log.lines()[0]);
  // Another token is other embeddings, with the same mask and positions.
  EXPECT_NE(log.lines()[2], log.lines()[0]);
  const auto from_mask = [](const std::string& line) {
    return line.substr(line.find(" mask="));
  };
  EXPECT_EQ(from_mask(log.lines()[2]), from_mask(log.lines()[0]));
}

TEST_F(PrefillDigestExecutorTest, LogsALineForEachTurn) {
  const ScopedEnvironmentVariable variable(kDigestVariable, "1");
  LoggedLines log(kDigestPrefix);
  const std::unique_ptr<LlmExecutor> executor = CreatePlainExecutor();
  ASSERT_NE(executor, nullptr);

  const std::vector<int> prompt = FakePrompt(10);
  // A first turn of one token keeps it for the next call: no model call.
  ASSERT_OK(PrefillTokens(*executor, {prompt[0]}));
  ASSERT_OK(PrefillTokens(*executor,
                          std::vector<int>(prompt.begin() + 1, prompt.end())));
  ASSERT_THAT(log.lines(), SizeIs(2));
  EXPECT_EQ(log.lines()[0],
            "NVIDIA prefill digest: tokens=1 calls=0 embeddings=- "
            "per_layer_embeddings=- mask=- positions=-");
  EXPECT_THAT(log.lines()[1],
              testing::StartsWith(
                  "NVIDIA prefill digest: tokens=9 calls=2 embeddings="));
}

TEST_F(PrefillDigestExecutorTest, TheExecutorOfADrafterDigestsTheSame) {
  const ScopedEnvironmentVariable variable(kDigestVariable, "1");
  LoggedLines log(kDigestPrefix);
  const std::unique_ptr<LlmExecutor> executor = CreateDrafterExecutor();
  ASSERT_NE(executor, nullptr);
  ASSERT_NE(dynamic_cast<SpeculativeDrafterExecutor*>(executor.get()), nullptr);

  const std::vector<int> prompt = FakePrompt(20);
  ASSERT_OK(PrefillTokens(*executor, prompt));
  EXPECT_THAT(log.lines(), ElementsAre(ExpectedLine(prompt)));
  // The verify passes of the rounds are model runs too, and not prefills.
  EXPECT_THAT(DecodeTokens(*executor, 20),
              testing::status::IsOkAndHolds(FakeBaseTokensAfter(prompt, 20)));
  EXPECT_THAT(log.lines(), SizeIs(1));
}

TEST_F(PrefillDigestExecutorTest, IsSilentWithoutTheVariable) {
  for (const char* value : {static_cast<const char*>(nullptr), "", "0"}) {
    SCOPED_TRACE(value == nullptr ? std::string("unset")
                                  : "'" + std::string(value) + "'");
    const ScopedEnvironmentVariable variable(kDigestVariable, value);
    LoggedLines log(kDigestPrefix);
    for (const bool with_drafter : {false, true}) {
      const std::unique_ptr<LlmExecutor> executor =
          with_drafter ? CreateDrafterExecutor() : CreatePlainExecutor();
      ASSERT_NE(executor, nullptr);
      const std::vector<int> prompt = FakePrompt(20);
      ASSERT_OK(PrefillTokens(*executor, prompt));
      EXPECT_THAT(
          DecodeTokens(*executor, 10),
          testing::status::IsOkAndHolds(FakeBaseTokensAfter(prompt, 10)));
    }
    EXPECT_THAT(log.lines(), IsEmpty());
  }
}

}  // namespace
}  // namespace litert::lm::nvidia
