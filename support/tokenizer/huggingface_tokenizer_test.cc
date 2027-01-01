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

#include "support/tokenizer/huggingface_tokenizer.h"

#include <fcntl.h>

#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "support/tokenizer/tokenizer.h"
#include "support/util/status_macros.h"  // IWYU pragma: keep
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::support {
namespace {

using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

constexpr char kTestdataDir[] =
    "litert_lm/support/tokenizer/testdata/";

std::string GetHuggingFaceModelPath() {
  return (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
          "tokenizer.json")
      .string();
}

absl::StatusOr<std::string> GetContents(const std::string& path) {
  std::ifstream input_stream(path);
  if (!input_stream.is_open()) {
    return absl::InternalError(absl::StrCat("Could not open file: ", path));
  }

  std::string content;
  content.assign((std::istreambuf_iterator<char>(input_stream)),
                 (std::istreambuf_iterator<char>()));
  return std::move(content);
}

TEST(HuggingFaceTokenizerTtest, CreateFromFile) {
  auto tokenizer_or =
      HuggingFaceTokenizer::CreateFromFile(GetHuggingFaceModelPath());
  EXPECT_TRUE(tokenizer_or.ok());
}

TEST(HuggingFaceTokenizerTtest, CreateFromBuffer) {
  ASSERT_OK_AND_ASSIGN(auto json, GetContents(GetHuggingFaceModelPath()));
  auto tokenizer_or = HuggingFaceTokenizer::CreateFromJson(json);
  EXPECT_TRUE(tokenizer_or.ok());
}

TEST(HuggingFaceTokenizerTest, CreateFromNonNullTerminatedStringView) {
  ASSERT_OK_AND_ASSIGN(auto json, GetContents(GetHuggingFaceModelPath()));
  constexpr absl::string_view kPrefix = "PREFIX_GARBAGE";
  std::string padded = absl::StrCat(kPrefix, json, "SUFFIX_GARBAGE");
  absl::string_view slice(padded.data() + kPrefix.size(), json.size());
  ASSERT_OK_AND_ASSIGN(auto tokenizer,
                       HuggingFaceTokenizer::CreateFromJson(slice));
  EXPECT_THAT(tokenizer->TextToTokenIds("How's it going?"),
              IsOkAndHolds(::testing::ElementsAre(2020, 506, 357, 2045, 47)));
}

TEST(HuggingFaceTokenizerTtest, Create) {
  auto tokenizer_or =
      HuggingFaceTokenizer::CreateFromFile(GetHuggingFaceModelPath());
  EXPECT_TRUE(tokenizer_or.ok());
}

TEST(HuggingFaceTokenizerTtest, GetTokenizerType) {
  auto tokenizer_or =
      HuggingFaceTokenizer::CreateFromFile(GetHuggingFaceModelPath());
  EXPECT_EQ(tokenizer_or.value()->GetTokenizerType(),
            TokenizerType::kHuggingFace);
  EXPECT_TRUE(tokenizer_or.ok());
}

TEST(HuggingFaceTokenizerTest, TextToTokenIds) {
  auto tokenizer_or =
      HuggingFaceTokenizer::CreateFromFile(GetHuggingFaceModelPath());
  ASSERT_OK(tokenizer_or);
  auto tokenizer = std::move(tokenizer_or.value());

  absl::string_view text = "How's it going?";
  auto ids_or = tokenizer->TextToTokenIds(text);
  ASSERT_OK(ids_or);

  EXPECT_THAT(ids_or.value(), ::testing::ElementsAre(2020, 506, 357, 2045, 47));
}

TEST(HuggingFaceTokenizerTest, TextToTokenIdsOnConstTokenizer) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HuggingFaceTokenizer> tokenizer,
      HuggingFaceTokenizer::CreateFromFile(GetHuggingFaceModelPath()));
  // Tokenizers are shared as `const Tokenizer&`, e.g. by
  // `Engine::GetTokenizer()`, so encoding must work without mutable access.
  const Tokenizer& const_tokenizer = *tokenizer;

  EXPECT_THAT(const_tokenizer.TextToTokenIds("How's it going?"),
              IsOkAndHolds(::testing::ElementsAre(2020, 506, 357, 2045, 47)));
}

TEST(HuggingFaceTokenizerTest, TokenToId) {
  ASSERT_OK_AND_ASSIGN(auto tokenizer, HuggingFaceTokenizer::CreateFromFile(
                                           GetHuggingFaceModelPath()));
  EXPECT_THAT(tokenizer->TokenToId("X"), IsOkAndHolds(72));
}

TEST(HuggingFaceTokenizerTest, TokenToIdMissingToken) {
  ASSERT_OK_AND_ASSIGN(auto tokenizer, HuggingFaceTokenizer::CreateFromFile(
                                           GetHuggingFaceModelPath()));
  EXPECT_THAT(tokenizer->TokenToId("NON_EXISTENT_TOKEN"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(HuggingFaceTokenizerTest, TokenToIdEmpty) {
  ASSERT_OK_AND_ASSIGN(auto tokenizer, HuggingFaceTokenizer::CreateFromFile(
                                           GetHuggingFaceModelPath()));
  EXPECT_THAT(tokenizer->TokenToId(""), StatusIs(absl::StatusCode::kNotFound));
}

TEST(HuggingFaceTokenizerTest, TokenIdsToTextEmpty) {
  ASSERT_OK_AND_ASSIGN(auto tokenizer, HuggingFaceTokenizer::CreateFromFile(
                                           GetHuggingFaceModelPath()));
  const std::vector<int> empty_ids;
  EXPECT_THAT(tokenizer->TokenIdsToText(empty_ids), IsOkAndHolds(""));
  EXPECT_THAT(
      tokenizer->TokenIdsToText(empty_ids, /*skip_special_tokens=*/true),
      IsOkAndHolds(""));
}

TEST(HuggingFaceTokenizerTest, TokenIdsToText) {
  auto tokenizer_or =
      HuggingFaceTokenizer::CreateFromFile(GetHuggingFaceModelPath());
  ASSERT_OK(tokenizer_or);
  auto tokenizer = std::move(tokenizer_or.value());

  const std::vector<int> ids = {2020, 506, 357, 2045, 47};
  auto text_or = tokenizer->TokenIdsToText(ids);
  ASSERT_OK(text_or);

  EXPECT_EQ(text_or.value(), "How's it going?");
}

TEST(HuggingFaceTokenizerTest, TokenIdsToTextSkipSpecialTokens) {
  ASSERT_OK_AND_ASSIGN(auto tokenizer, HuggingFaceTokenizer::CreateFromFile(
                                           GetHuggingFaceModelPath()));

  // Token ID 0 is <|endoftext|>, Token ID 1 is <|im_start|>
  const std::vector<int> ids = {0, 2020, 506, 357, 2045, 47, 1};

  // With skip_special_tokens=false (default TokenIdsToText)
  ASSERT_OK_AND_ASSIGN(
      auto text_with_special,
      tokenizer->TokenIdsToText(ids, /*skip_special_tokens=*/false));
  EXPECT_EQ(text_with_special, "<|endoftext|>How's it going?<|im_start|>");

  // With skip_special_tokens=true
  ASSERT_OK_AND_ASSIGN(
      auto text_without_special,
      tokenizer->TokenIdsToText(ids, /*skip_special_tokens=*/true));
  EXPECT_EQ(text_without_special, "How's it going?");
}

TEST(HuggingFaceTokenizerTest, GetTokens) {
  ASSERT_OK_AND_ASSIGN(auto tokenizer, HuggingFaceTokenizer::CreateFromFile(
                                           GetHuggingFaceModelPath()));

  std::vector<std::string> tokens = tokenizer->GetTokens();

  // Check number of tokens.
  EXPECT_EQ(tokens.size(), 49152);

  // Check a few tokens.
  EXPECT_EQ(tokens[0], "<|endoftext|>");
  EXPECT_EQ(tokens[1], "<|im_start|>");
  EXPECT_EQ(tokens[3], "<repo_name>");
  EXPECT_EQ(tokens[17], "!");
  EXPECT_EQ(tokens[47], "?");
  EXPECT_EQ(tokens[72], "X");
}

TEST(HuggingFaceTokenizerTest, ConcurrentEncodeAndDecodeIsThreadSafe) {
  ASSERT_OK_AND_ASSIGN(auto tokenizer, HuggingFaceTokenizer::CreateFromFile(
                                           GetHuggingFaceModelPath()));

  // Each thread uses its own input, so a cross-thread overwrite of the shared
  // decode or token buffers shows up as a wrong result. Expected values are
  // computed single-threaded first.
  constexpr int kNumThreads = 4;
  constexpr int kIterationsPerThread = 50;
  const std::vector<std::string> expected_tokens = tokenizer->GetTokens();
  std::vector<std::string> texts;
  std::vector<std::vector<int>> expected_ids;
  std::vector<std::string> expected_texts;
  for (int t = 0; t < kNumThreads; ++t) {
    texts.push_back(absl::StrCat("Thread ", t, " asks: how's item ", t * 7,
                                 " going?"));
    ASSERT_OK_AND_ASSIGN(std::vector<int> ids,
                         tokenizer->TextToTokenIds(texts.back()));
    ASSERT_OK_AND_ASSIGN(
        std::string text,
        tokenizer->TokenIdsToText(ids, /*skip_special_tokens=*/true));
    expected_ids.push_back(std::move(ids));
    expected_texts.push_back(std::move(text));
  }

  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([&, t]() {
      EXPECT_EQ(tokenizer->GetTokens(), expected_tokens);
      for (int i = 0; i < kIterationsPerThread; ++i) {
        ASSERT_OK_AND_ASSIGN(std::vector<int> ids,
                             tokenizer->TextToTokenIds(texts[t]));
        EXPECT_EQ(ids, expected_ids[t]);
        ASSERT_OK_AND_ASSIGN(
            std::string text,
            tokenizer->TokenIdsToText(ids, /*skip_special_tokens=*/true));
        EXPECT_EQ(text, expected_texts[t]);
        EXPECT_EQ(tokenizer->GetVocabSize(), 49152);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
}

}  // namespace
}  // namespace litert::support
