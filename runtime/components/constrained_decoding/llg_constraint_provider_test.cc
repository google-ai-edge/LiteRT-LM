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

#include "runtime/components/constrained_decoding/llg_constraint_provider.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/constraint_provider.h"
#include "runtime/components/constrained_decoding/llg_constraint_config.h"
#include "runtime/components/constrained_decoding/logit_mask.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#ifdef ENABLE_HUGGINGFACE_TOKENIZER
#include "support/tokenizer/huggingface_tokenizer.h"
#endif  // ENABLE_HUGGINGFACE_TOKENIZER
#include "support/tokenizer/sentencepiece_tokenizer.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {

using Tokenizer = ::litert::support::Tokenizer;
using TokenizerType = ::litert::support::TokenizerType;
using TokenIds = ::litert::support::TokenIds;

namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Return;
using ::testing::status::StatusIs;

class MockTokenizer : public Tokenizer {
 public:
  MOCK_METHOD(TokenizerType, GetTokenizerType, (), (const, override));
  MOCK_METHOD(absl::StatusOr<TokenIds>, TextToTokenIds, (absl::string_view),
              (const, override));
  MOCK_METHOD(absl::StatusOr<int>, TokenToId, (absl::string_view), (override));
  MOCK_METHOD(absl::StatusOr<std::string>, TokenIdsToText,
              (absl::Span<const int>, bool), (override));
  MOCK_METHOD(std::vector<std::string>, GetTokens, (), (const, override));
  MOCK_METHOD(int, GetVocabSize, (), (const, override));
};

class LlgConstraintProviderTest : public ::testing::Test {
 protected:
  ::testing::NiceMock<MockTokenizer> tokenizer_;
};

TEST_F(LlgConstraintProviderTest, CreateSuccess) {
  LlGuidanceConfig config;
  config.eos_ids = {1};

  EXPECT_CALL(tokenizer_, GetTokens())
      .WillOnce(Return(std::vector<std::string>{"<pad>", "<eos>", "a", "b"}));

  auto provider = LlgConstraintProvider::Create(tokenizer_, config);
  EXPECT_TRUE(provider.ok());
}

TEST_F(LlgConstraintProviderTest, CreateFailsWithoutEosId) {
  LlGuidanceConfig config;
  auto provider = LlgConstraintProvider::Create(tokenizer_, config);
  EXPECT_FALSE(provider.ok());
  EXPECT_EQ(provider.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST_F(LlgConstraintProviderTest, CreateConstraintProviderSuccess) {
  LlGuidanceConfig config;
  config.eos_ids = {1};

  EXPECT_CALL(tokenizer_, GetTokens())
      .WillOnce(Return(std::vector<std::string>{"<pad>", "<eos>", "a", "b"}));

  auto constraint_provider = LlgConstraintProvider::Create(tokenizer_, config);
  ASSERT_TRUE(constraint_provider.ok());
}

TEST_F(LlgConstraintProviderTest, CreateConstraintSuccess) {
  LlGuidanceConfig config;
  config.eos_ids = {1};

  EXPECT_CALL(tokenizer_, GetTokens())
      .WillOnce(Return(std::vector<std::string>{"<pad>", "<eos>", "a", "b"}));

  auto constraint_provider = LlgConstraintProvider::Create(tokenizer_, config);
  ASSERT_TRUE(constraint_provider.ok());
  auto provider = std::move(constraint_provider.value());

  auto constraint = provider->CreateConstraint(LlGuidanceConstraintArg{
      .constraint_type = LlgConstraintType::kRegex, .constraint_string = "a+"});
  EXPECT_TRUE(constraint.ok());
}

TEST_F(LlgConstraintProviderTest, CreateFailsWithOutOfRangeEosId) {
  LlGuidanceConfig config;
  config.eos_ids = {1, 4};

  EXPECT_CALL(tokenizer_, GetTokens())
      .WillOnce(Return(std::vector<std::string>{"<pad>", "<eos>", "a", "b"}));

  EXPECT_THAT(LlgConstraintProvider::Create(tokenizer_, config),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(LlgConstraintProviderTest, CreateToolCallProviderUsesStopTokensAsEos) {
  EXPECT_CALL(tokenizer_, TokenToId).Times(0);
  EXPECT_CALL(tokenizer_, GetTokens())
      .WillOnce(Return(std::vector<std::string>{"<pad>", "</s>", "a", "b"}));

  EXPECT_OK(CreateLlgToolCallConstraintProvider(
      &tokenizer_, /*stop_token_ids=*/{{1}}, /*fallback_eos_token=*/"</s>",
      /*special_tokens=*/{}));
}

TEST_F(LlgConstraintProviderTest, CreateToolCallProviderFallsBackToEosToken) {
  // Only single-token stop sequences can be EOS tokens.
  EXPECT_CALL(tokenizer_, TokenToId("</s>")).WillOnce(Return(1));
  EXPECT_CALL(tokenizer_, GetTokens())
      .WillOnce(Return(std::vector<std::string>{"<pad>", "</s>", "a", "b"}));

  EXPECT_OK(CreateLlgToolCallConstraintProvider(
      &tokenizer_, /*stop_token_ids=*/{{2, 3}}, /*fallback_eos_token=*/"</s>",
      /*special_tokens=*/{}));
}

TEST_F(LlgConstraintProviderTest, CreateToolCallProviderFailsWithoutEosToken) {
  EXPECT_CALL(tokenizer_, TokenToId("</s>"))
      .WillOnce(Return(absl::NotFoundError("No </s> token.")));

  EXPECT_THAT(CreateLlgToolCallConstraintProvider(
                  &tokenizer_, /*stop_token_ids=*/{},
                  /*fallback_eos_token=*/"</s>", /*special_tokens=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("tool call constraint provider")));
}

TEST_F(LlgConstraintProviderTest,
       CreateToolCallProviderFailsWithOutOfRangeStopToken) {
  EXPECT_CALL(tokenizer_, GetTokens())
      .WillOnce(Return(std::vector<std::string>{"<pad>", "</s>", "a", "b"}));

  EXPECT_THAT(
      CreateLlgToolCallConstraintProvider(&tokenizer_, /*stop_token_ids=*/{{4}},
                                          /*fallback_eos_token=*/"</s>",
                                          /*special_tokens=*/{}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("out of range")));
}

TEST_F(LlgConstraintProviderTest, CreateToolCallProviderFailsWithoutTokenizer) {
  EXPECT_THAT(CreateLlgToolCallConstraintProvider(
                  /*tokenizer=*/nullptr, /*stop_token_ids=*/{{1}},
                  /*fallback_eos_token=*/"</s>", /*special_tokens=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(AddStopTokensAsEosIdsTest, AddsSingleTokenStopSequencesOnce) {
  LlGuidanceConfig config;
  AddStopTokensAsEosIds({{106}, {1, 2}, {50}, {106}, {-1}, {1}}, config);
  EXPECT_THAT(config.eos_ids, ElementsAre(106, 50, 1));
}

TEST(AddStopTokensAsEosIdsTest, KeepsConfiguredEosIdsFirst) {
  LlGuidanceConfig config;
  config.eos_ids = {1};
  AddStopTokensAsEosIds({{1}, {106}, {50}}, config);
  EXPECT_THAT(config.eos_ids, ElementsAre(1, 106, 50));
}

// Returns whether `mask` (an LLGuidance mask, which is always a bitmap) allows
// `token_id`.
bool IsAllowed(const LogitMask& mask, int token_id) {
  EXPECT_EQ(mask.GetType(), MaskType::kBitmap);
  return static_cast<const BitmapLogitMask&>(mask).IsAllowed(token_id);
}

// Feeds `tokens` to a new state of `constraint` one at a time. Each token must
// be allowed by the mask before it, and `eos_id` must be allowed at the end.
void ExpectConstraintAccepts(const Constraint& constraint,
                             absl::Span<const int> tokens, int eos_id) {
  std::unique_ptr<Constraint::State> state = constraint.Start();
  for (size_t i = 0; i < tokens.size(); ++i) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<LogitMask> mask,
                         constraint.ComputeMask(*state));
    ASSERT_TRUE(IsAllowed(*mask, tokens[i]))
        << "token " << tokens[i] << " at step " << i;
    ASSERT_OK_AND_ASSIGN(state, constraint.ComputeNext(*state, tokens[i]));
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LogitMask> mask,
                       constraint.ComputeMask(*state));
  EXPECT_TRUE(IsAllowed(*mask, eos_id));
}

constexpr char kTestdataDir[] =
    "litert_lm/runtime/components/testdata/";
// A SentencePiece vocabulary stores a space as "▁" (U+2581) and a byte that
// has no piece of its own as a byte-fallback piece "<0xXX>".
constexpr char kSentencePieceSpace[] = "\xe2\x96\x81";
enum SentencePieceVocabId : int {
  kPad = 0,
  kEos = 1,
  kA = 2,
  kB = 3,
  kSpace = 4,         // "▁"
  kSpaceB = 5,        // "▁b"
  kNewlineByte = 6,   // "<0x0A>"
  kSpaceByte = 7,     // "<0x20>"
  kMalformedHex = 8,  // "<0xZZ>", not a byte-fallback piece.
};

std::vector<std::string> SentencePieceVocab() {
  return {"<pad>",
          "<eos>",
          "a",
          "b",
          kSentencePieceSpace,
          absl::StrCat(kSentencePieceSpace, "b"),
          "<0x0A>",
          "<0x20>",
          "<0xZZ>"};
}

// Tokenizes like SentencePiece: spaces become "▁", the longest matching text
// piece wins, and '\n' (which has no text piece) becomes its byte piece.
absl::StatusOr<TokenIds> SentencePieceEncode(absl::string_view text) {
  const std::vector<std::string> vocab = SentencePieceVocab();
  const std::string escaped =
      absl::StrReplaceAll(text, {{" ", kSentencePieceSpace}});
  absl::string_view rest = escaped;
  TokenIds ids;
  while (!rest.empty()) {
    int best_id = -1;
    for (int id : {kA, kB, kSpace, kSpaceB, kMalformedHex}) {
      if (absl::StartsWith(rest, vocab[id]) &&
          (best_id < 0 || vocab[id].size() > vocab[best_id].size())) {
        best_id = id;
      }
    }
    if (best_id >= 0) {
      ids.push_back(best_id);
      rest.remove_prefix(vocab[best_id].size());
    } else if (rest[0] == '\n') {
      ids.push_back(kNewlineByte);
      rest.remove_prefix(1);
    } else {
      return absl::InvalidArgumentError(absl::StrCat("Can't encode: ", rest));
    }
  }
  return ids;
}

class LlgConstraintProviderSentencePieceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ON_CALL(tokenizer_, GetTokens())
        .WillByDefault(Return(SentencePieceVocab()));
    ON_CALL(tokenizer_, TextToTokenIds(::testing::_))
        .WillByDefault(SentencePieceEncode);
  }

  absl::StatusOr<std::unique_ptr<Constraint>> CreateRegexConstraint(
      absl::string_view regex) {
    LlGuidanceConfig config;
    config.eos_ids = {kEos};
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ConstraintProvider> provider,
                          LlgConstraintProvider::Create(tokenizer_, config));
    provider_ = std::move(provider);
    return provider_->CreateConstraint(
        LlGuidanceConstraintArg{.constraint_type = LlgConstraintType::kRegex,
                                .constraint_string = std::string(regex)});
  }

  ::testing::NiceMock<MockTokenizer> tokenizer_;
  std::unique_ptr<ConstraintProvider> provider_;
};

// LLGuidance forces "a b\n" and tokenizes it with the tokenizer into "a", "▁b",
// "<0x0A>". If those pieces are passed as raw strings, their lengths (4 and 6
// bytes) don't match the bytes they cover (2 and 1), and LLGuidance panics.
TEST_F(LlgConstraintProviderSentencePieceTest,
       ForcedTextWithSpaceAndByteFallbackPieces) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> constraint,
                       CreateRegexConstraint("a b\n"));
  ExpectConstraintAccepts(*constraint, {kA, kSpaceB, kNewlineByte}, kEos);
}

TEST_F(LlgConstraintProviderSentencePieceTest, SpacePiecesMatchSpaces) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> constraint,
                       CreateRegexConstraint("a( b)?"));
  std::unique_ptr<Constraint::State> state = constraint->Start();
  ASSERT_OK(constraint->ComputeMask(*state));
  ASSERT_OK_AND_ASSIGN(state, constraint->ComputeNext(*state, kA));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LogitMask> mask,
                       constraint->ComputeMask(*state));
  EXPECT_TRUE(IsAllowed(*mask, kSpace));
  EXPECT_TRUE(IsAllowed(*mask, kSpaceB));
  EXPECT_TRUE(IsAllowed(*mask, kSpaceByte));
  EXPECT_TRUE(IsAllowed(*mask, kEos));
  EXPECT_FALSE(IsAllowed(*mask, kB));
  EXPECT_FALSE(IsAllowed(*mask, kNewlineByte));
}

// A tokenizer that adds a leading "▁" to every text (SentencePiece's
// add_dummy_prefix) returns "▁", "a", "▁b" for "a b", which covers " a b".
// LLGuidance must not force those tokens; any tokens spelling "a b" are fine.
TEST_F(LlgConstraintProviderSentencePieceTest,
       DummyPrefixTokenizerDoesNotForceTokens) {
  ON_CALL(tokenizer_, TextToTokenIds(::testing::_))
      .WillByDefault([](absl::string_view text) {
        return SentencePieceEncode(absl::StrCat(" ", text));
      });
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> constraint,
                       CreateRegexConstraint("a b"));
  ExpectConstraintAccepts(*constraint, {kA, kSpaceB}, kEos);
}

TEST_F(LlgConstraintProviderSentencePieceTest, ByteFallbackPieceIsItsByte) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> constraint,
                       CreateRegexConstraint("a\n?"));
  std::unique_ptr<Constraint::State> state = constraint->Start();
  ASSERT_OK(constraint->ComputeMask(*state));
  ASSERT_OK_AND_ASSIGN(state, constraint->ComputeNext(*state, kA));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LogitMask> mask,
                       constraint->ComputeMask(*state));
  EXPECT_TRUE(IsAllowed(*mask, kNewlineByte));
  EXPECT_FALSE(IsAllowed(*mask, kSpaceByte));
}

TEST_F(LlgConstraintProviderSentencePieceTest,
       MalformedByteFallbackPieceIsText) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> constraint,
                       CreateRegexConstraint("<0xZZ>"));
  ExpectConstraintAccepts(*constraint, {kMalformedHex}, kEos);
}

// A special token keeps its name as its bytes, so it never matches as text.
TEST_F(LlgConstraintProviderSentencePieceTest, SpecialTokensAreNotDecoded) {
  LlGuidanceConfig config;
  config.eos_ids = {kEos};
  config.special_tokens = {"<0x0A>"};
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConstraintProvider> provider,
                       LlgConstraintProvider::Create(tokenizer_, config));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> constraint,
                       provider->CreateConstraint(LlGuidanceConstraintArg{
                           .constraint_type = LlgConstraintType::kRegex,
                           .constraint_string = "a\n?"}));
  std::unique_ptr<Constraint::State> state = constraint->Start();
  ASSERT_OK(constraint->ComputeMask(*state));
  ASSERT_OK_AND_ASSIGN(state, constraint->ComputeNext(*state, kA));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LogitMask> mask,
                       constraint->ComputeMask(*state));
  EXPECT_FALSE(IsAllowed(*mask, kNewlineByte));
}

// CreateLlgToolCallConstraintProvider passes `special_tokens` on to the
// provider, so "<0x0A>" isn't decoded there either.
TEST_F(LlgConstraintProviderSentencePieceTest,
       ToolCallProviderPassesSpecialTokens) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConstraintProvider> provider,
      CreateLlgToolCallConstraintProvider(
          &tokenizer_, /*stop_token_ids=*/{{kEos}},
          /*fallback_eos_token=*/"</s>", /*special_tokens=*/{"<0x0A>"}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> constraint,
                       provider->CreateConstraint(LlGuidanceConstraintArg{
                           .constraint_type = LlgConstraintType::kRegex,
                           .constraint_string = "a\n?"}));
  std::unique_ptr<Constraint::State> state = constraint->Start();
  ASSERT_OK(constraint->ComputeMask(*state));
  ASSERT_OK_AND_ASSIGN(state, constraint->ComputeNext(*state, kA));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LogitMask> mask,
                       constraint->ComputeMask(*state));
  EXPECT_FALSE(IsAllowed(*mask, kNewlineByte));
}

// The same, with the real Gemma 3 vocabulary and tokenizer: spaces, a newline,
// digits, and "￦" (U+FFE6), which has no piece and uses 3 byte-fallback
// pieces.
TEST(LlgConstraintProviderGemma3Test, FollowsRegexWithSpacesAndBytePieces) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Tokenizer> tokenizer,
      ::litert::support::SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
           "gemma3_sentencepiece.model")
              .string()));
  ASSERT_OK_AND_ASSIGN(std::vector<int> tokens,
                       tokenizer->TextToTokenIds("Price: \xef\xbf\xa6"
                                                 "2000 won\n"));
  ASSERT_OK_AND_ASSIGN(int byte_ef_id, tokenizer->TokenToId("<0xEF>"));
  ASSERT_THAT(tokens, ::testing::Contains(byte_ef_id));
  LlGuidanceConfig config;
  config.eos_ids = {1};
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConstraintProvider> provider,
                       LlgConstraintProvider::Create(*tokenizer, config));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Constraint> constraint,
      provider->CreateConstraint(LlGuidanceConstraintArg{
          .constraint_type = LlgConstraintType::kRegex,
          .constraint_string = "Price: \xef\xbf\xa6[0-9]+ won\n"}));
  ExpectConstraintAccepts(*constraint, tokens, /*eos_id=*/1);
}

// The same with a real SentencePiece model that has add_dummy_prefix,
// remove_extra_whitespaces and NFKC normalization.
TEST(LlgConstraintProviderDummyPrefixTest, FollowsRegex) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Tokenizer> tokenizer,
      ::litert::support::SentencePieceTokenizer::CreateFromFile(
          (std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
           "sentencepiece.model")
              .string()));
  // Encode("a b") is "▁a", "▁b", so "a" and "▁b" are the tokens for "a b".
  ASSERT_OK_AND_ASSIGN(int a_id, tokenizer->TokenToId("a"));
  ASSERT_OK_AND_ASSIGN(int space_b_id, tokenizer->TokenToId(absl::StrCat(
                                           kSentencePieceSpace, "b")));
  LlGuidanceConfig config;
  ASSERT_OK_AND_ASSIGN(config.eos_ids.emplace_back(),
                       tokenizer->TokenToId("</s>"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConstraintProvider> provider,
                       LlgConstraintProvider::Create(*tokenizer, config));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> constraint,
                       provider->CreateConstraint(LlGuidanceConstraintArg{
                           .constraint_type = LlgConstraintType::kRegex,
                           .constraint_string = "a b"}));
  ExpectConstraintAccepts(*constraint, {a_id, space_b_id}, config.eos_ids[0]);
}

// GPT-2 byte-level BPE (used by HuggingFace tokenizers such as Qwen, Llama 3,
// SmolLM2, and LFM2) maps spaces to "Ġ" (U+0120), newlines to "Ċ" (U+010A),
// tabs to "ĉ" (U+0109), and all 256 raw bytes bijectively to Unicode code
// points in [U+0021, U+0143].
constexpr char kByteLevelSpace[] = "\xc4\xa0";    // U+0120 "Ġ" -> 0x20
constexpr char kByteLevelNewline[] = "\xc4\x8a";  // U+010A "Ċ" -> 0x0A
constexpr char kByteLevelTab[] = "\xc4\x89";      // U+0109 "ĉ" -> 0x09

enum ByteLevelVocabId : int {
  kBlPad = 0,
  kBlEos = 1,
  kBlA = 2,
  kBlB = 3,
  kBlSpace = 4,                // "Ġ" -> ' '
  kBlSpaceB = 5,               // "Ġb" -> " b"
  kBlNewline = 6,              // "Ċ" -> '\n'
  kBlTab = 7,                  // "ĉ" -> '\t'
  kBlByte00 = 8,               // "Ā" (U+0100) -> 0x00
  kBlByte7F = 9,               // "ġ" (U+0121) -> 0x7F
  kBlByteA0 = 10,              // "ł" (U+0142) -> 0xA0
  kBlByteAd = 11,              // "Ń" (U+0143) -> 0xAD
  kBlByteEf = 12,              // "ï" (U+00EF) -> 0xEF
  kBlByteBf = 13,              // "¿" (U+00BF) -> 0xBF
  kBlByteA6 = 14,              // "¦" (U+00A6) -> 0xA6
  kBlByteC2 = 15,              // "Â" (U+00C2) -> 0xC2
  kBlLiteralHexNewline = 16,   // "<0x0A>" (printable ASCII, stays literal)
  kBlSentencePieceSpace = 17,  // "▁" (outside GPT-2 alphabet, stays literal)
  kBlMixedInvalid = 18,        // "Ġ " (literal space not in alphabet, verbatim)
  kBlAboveAlphabet = 19,       // "ń" (U+0144, outside alphabet, verbatim)
  kBlRawNbsp = 20,             // U+00A0 (outside alphabet, verbatim)
  kBlRawShy = 21,              // U+00AD (outside alphabet, verbatim)
  kBlTruncatedUtf8 = 22,       // "\xc4" (invalid UTF-8, verbatim)
  kBlInvalidCont = 23,         // "\xc4x" (invalid continuation, verbatim)
};

std::vector<std::string> ByteLevelVocab() {
  return {
      "<pad>",
      "<eos>",
      "a",
      "b",
      kByteLevelSpace,
      absl::StrCat(kByteLevelSpace, "b"),
      kByteLevelNewline,
      kByteLevelTab,
      "\xc4\x80",
      "\xc4\xa1",
      "\xc5\x82",
      "\xc5\x83",
      "\xc3\xaf",
      "\xc2\xbf",
      "\xc2\xa6",
      "\xc3\x82",
      "<0x0A>",
      kSentencePieceSpace,
      absl::StrCat(kByteLevelSpace, " "),
      "\xc5\x84",
      "\xc2\xa0",
      "\xc2\xad",
      "\xc4",
      "\xc4x",
  };
}

// Tokenizes like a GPT-2 byte-level BPE tokenizer over `ByteLevelVocab()`.
absl::StatusOr<TokenIds> ByteLevelEncode(absl::string_view text) {
  const std::vector<std::string> vocab = ByteLevelVocab();
  const std::string escaped =
      absl::StrReplaceAll(text, {
                                    {" ", kByteLevelSpace},
                                    {"\n", kByteLevelNewline},
                                    {"\t", kByteLevelTab},
                                });
  absl::string_view rest = escaped;
  TokenIds ids;
  while (!rest.empty()) {
    int best_id = -1;
    for (int id : {kBlA, kBlB, kBlSpace, kBlSpaceB, kBlNewline, kBlTab,
                   kBlLiteralHexNewline, kBlSentencePieceSpace,
                   kBlAboveAlphabet, kBlRawNbsp, kBlRawShy}) {
      if (absl::StartsWith(rest, vocab[id]) &&
          (best_id < 0 || vocab[id].size() > vocab[best_id].size())) {
        best_id = id;
      }
    }
    if (best_id >= 0) {
      ids.push_back(best_id);
      rest.remove_prefix(vocab[best_id].size());
    } else if (static_cast<unsigned char>(rest[0]) == 0x00) {
      ids.push_back(kBlByte00);
      rest.remove_prefix(1);
    } else if (static_cast<unsigned char>(rest[0]) == 0x7F) {
      ids.push_back(kBlByte7F);
      rest.remove_prefix(1);
    } else if (static_cast<unsigned char>(rest[0]) == 0xC2) {
      ids.push_back(kBlByteC2);
      rest.remove_prefix(1);
    } else if (static_cast<unsigned char>(rest[0]) == 0xA0) {
      ids.push_back(kBlByteA0);
      rest.remove_prefix(1);
    } else if (static_cast<unsigned char>(rest[0]) == 0xAD) {
      ids.push_back(kBlByteAd);
      rest.remove_prefix(1);
    } else if (static_cast<unsigned char>(rest[0]) == 0xEF) {
      ids.push_back(kBlByteEf);
      rest.remove_prefix(1);
    } else if (static_cast<unsigned char>(rest[0]) == 0xBF) {
      ids.push_back(kBlByteBf);
      rest.remove_prefix(1);
    } else if (static_cast<unsigned char>(rest[0]) == 0xA6) {
      ids.push_back(kBlByteA6);
      rest.remove_prefix(1);
    } else {
      return absl::InvalidArgumentError(absl::StrCat("Can't encode: ", rest));
    }
  }
  return ids;
}

class LlgConstraintProviderByteLevelBpeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ON_CALL(tokenizer_, GetTokens()).WillByDefault(Return(ByteLevelVocab()));
    ON_CALL(tokenizer_, TextToTokenIds(::testing::_))
        .WillByDefault(ByteLevelEncode);
  }

  absl::StatusOr<std::unique_ptr<Constraint>> CreateRegexConstraint(
      absl::string_view regex) {
    LlGuidanceConfig config;
    config.eos_ids = {kBlEos};
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ConstraintProvider> provider,
                          LlgConstraintProvider::Create(tokenizer_, config));
    provider_ = std::move(provider);
    return provider_->CreateConstraint(
        LlGuidanceConstraintArg{.constraint_type = LlgConstraintType::kRegex,
                                .constraint_string = std::string(regex)});
  }

  ::testing::NiceMock<MockTokenizer> tokenizer_;
  std::unique_ptr<ConstraintProvider> provider_;
};

TEST_F(LlgConstraintProviderByteLevelBpeTest,
       ForcedTextWithSpaceNewlineAndTab) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> constraint,
                       CreateRegexConstraint("a b\n\t"));
  // Verify canonical token forcing is active (i.e. TokenizesVerbatim
  // succeeded): after "a", only the canonical forced token "Ġb" is allowed, not
  // "Ġ".
  std::unique_ptr<Constraint::State> state = constraint->Start();
  ASSERT_OK(constraint->ComputeMask(*state));
  ASSERT_OK_AND_ASSIGN(state, constraint->ComputeNext(*state, kBlA));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LogitMask> mask,
                       constraint->ComputeMask(*state));
  EXPECT_TRUE(IsAllowed(*mask, kBlSpaceB));
  EXPECT_FALSE(IsAllowed(*mask, kBlSpace));

  ExpectConstraintAccepts(*constraint, {kBlA, kBlSpaceB, kBlNewline, kBlTab},
                          kBlEos);
}

TEST_F(LlgConstraintProviderByteLevelBpeTest,
       SpaceTokensMatchSpacesAndNotSentencePieceMarkers) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> constraint,
                       CreateRegexConstraint("a( b)?"));
  std::unique_ptr<Constraint::State> state = constraint->Start();
  ASSERT_OK(constraint->ComputeMask(*state));
  ASSERT_OK_AND_ASSIGN(state, constraint->ComputeNext(*state, kBlA));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LogitMask> mask,
                       constraint->ComputeMask(*state));
  EXPECT_TRUE(IsAllowed(*mask, kBlSpace));
  EXPECT_TRUE(IsAllowed(*mask, kBlSpaceB));
  EXPECT_TRUE(IsAllowed(*mask, kBlEos));
  EXPECT_FALSE(IsAllowed(*mask, kBlB));
  EXPECT_FALSE(IsAllowed(*mask, kBlNewline));
  EXPECT_FALSE(IsAllowed(*mask, kBlSentencePieceSpace));
  EXPECT_FALSE(IsAllowed(*mask, kBlMixedInvalid));
}

TEST_F(LlgConstraintProviderByteLevelBpeTest,
       LiteralHexAndSentencePieceSpaceStayLiteral) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> newline_constraint,
                       CreateRegexConstraint("a\n?"));
  std::unique_ptr<Constraint::State> state = newline_constraint->Start();
  ASSERT_OK(newline_constraint->ComputeMask(*state));
  ASSERT_OK_AND_ASSIGN(state, newline_constraint->ComputeNext(*state, kBlA));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LogitMask> mask,
                       newline_constraint->ComputeMask(*state));
  EXPECT_TRUE(IsAllowed(*mask, kBlNewline));
  EXPECT_FALSE(IsAllowed(*mask, kBlLiteralHexNewline));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> hex_constraint,
                       CreateRegexConstraint("<0x0A>"));
  ExpectConstraintAccepts(*hex_constraint, {kBlLiteralHexNewline}, kBlEos);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> sp_constraint,
                       CreateRegexConstraint(kSentencePieceSpace));
  ExpectConstraintAccepts(*sp_constraint, {kBlSentencePieceSpace}, kBlEos);
}

TEST_F(LlgConstraintProviderByteLevelBpeTest,
       MultiByteUtf8AndBoundaryByteTokensDecodeToRawBytes) {
  // "￦" (U+FFE6) is UTF-8 bytes 0xEF 0xBF 0xA6 -> GPT-2 tokens "ï", "¿", "¦".
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> won_constraint,
                       CreateRegexConstraint("a\xef\xbf\xa6"
                                             "b"));
  ExpectConstraintAccepts(
      *won_constraint, {kBlA, kBlByteEf, kBlByteBf, kBlByteA6, kBlB}, kBlEos);

  // Verify boundary code points in [U+0100, U+0143]: 0x00, 0x7F, 0xA0, 0xAD.
  // Use an alternation so LLGuidance computes a mask over all matching tokens
  // rather than forcing a single canonical tokenization. U+00A0 (UTF-8 0xC2
  // 0xA0) matches both the verbatim non-alphabet token `kBlRawNbsp` and the
  // byte-level pair `kBlByteC2` ("Â" -> 0xC2) + `kBlByteA0` ("ł" -> 0xA0);
  // similarly for U+00AD (0xC2 0xAD).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> nbsp_constraint,
                       CreateRegexConstraint("(\xc2\xa0|a)"));
  ExpectConstraintAccepts(*nbsp_constraint, {kBlRawNbsp}, kBlEos);
  ExpectConstraintAccepts(*nbsp_constraint, {kBlByteC2, kBlByteA0}, kBlEos);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> shy_constraint,
                       CreateRegexConstraint("(\xc2\xad|a)"));
  ExpectConstraintAccepts(*shy_constraint, {kBlRawShy}, kBlEos);
  ExpectConstraintAccepts(*shy_constraint, {kBlByteC2, kBlByteAd}, kBlEos);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> above_alphabet_constraint,
                       CreateRegexConstraint("(\xc5\x84|a)"));
  ExpectConstraintAccepts(*above_alphabet_constraint, {kBlAboveAlphabet},
                          kBlEos);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Constraint> mixed_invalid_constraint,
      CreateRegexConstraint(absl::StrCat("(", kByteLevelSpace, " |a)")));
  ExpectConstraintAccepts(*mixed_invalid_constraint, {kBlMixedInvalid}, kBlEos);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> del_constraint,
                       CreateRegexConstraint("a\x7f"
                                             "b"));
  ExpectConstraintAccepts(*del_constraint, {kBlA, kBlByte7F, kBlB}, kBlEos);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> nul_constraint,
                       CreateRegexConstraint("a\\x00b"));
  ExpectConstraintAccepts(*nul_constraint, {kBlA, kBlByte00, kBlB}, kBlEos);
}

TEST_F(LlgConstraintProviderByteLevelBpeTest,
       InvalidUtf8TokensStayVerbatimAndAreNotMisdecoded) {
  // Invalid UTF-8 tokens must not be truncated or mis-decoded into ASCII/NUL.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> ascii_constraint,
                       CreateRegexConstraint("(a|x|\\x00)"));
  std::unique_ptr<Constraint::State> state = ascii_constraint->Start();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LogitMask> mask,
                       ascii_constraint->ComputeMask(*state));
  EXPECT_TRUE(IsAllowed(*mask, kBlA));
  EXPECT_TRUE(IsAllowed(*mask, kBlByte00));
  EXPECT_FALSE(IsAllowed(*mask, kBlTruncatedUtf8));
  EXPECT_FALSE(IsAllowed(*mask, kBlInvalidCont));

  // `kBlTruncatedUtf8` keeps its verbatim byte 0xC4, which combines with
  // `kBlByteA0` (0xA0) to spell U+0120 ("Ġ", UTF-8 0xC4 0xA0).
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Constraint> verbatim_byte_constraint,
      CreateRegexConstraint(absl::StrCat("(", kByteLevelSpace, "|a)")));
  ExpectConstraintAccepts(*verbatim_byte_constraint,
                          {kBlTruncatedUtf8, kBlByteA0}, kBlEos);
}

TEST_F(LlgConstraintProviderByteLevelBpeTest,
       PrefixSpaceTokenizerDoesNotForceTokens) {
  ON_CALL(tokenizer_, TextToTokenIds(::testing::_))
      .WillByDefault([](absl::string_view text) {
        if (!absl::StartsWith(text, " ")) {
          return ByteLevelEncode(absl::StrCat(" ", text));
        }
        return ByteLevelEncode(text);
      });
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> constraint,
                       CreateRegexConstraint("a b"));
  ExpectConstraintAccepts(*constraint, {kBlA, kBlSpaceB}, kBlEos);
}

TEST_F(LlgConstraintProviderByteLevelBpeTest, SpecialTokensAreNotDecoded) {
  LlGuidanceConfig config;
  config.eos_ids = {kBlEos};
  config.special_tokens = {kByteLevelNewline};
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConstraintProvider> provider,
                       LlgConstraintProvider::Create(tokenizer_, config));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> constraint,
                       provider->CreateConstraint(LlGuidanceConstraintArg{
                           .constraint_type = LlgConstraintType::kRegex,
                           .constraint_string = "a\n?"}));
  std::unique_ptr<Constraint::State> state = constraint->Start();
  ASSERT_OK(constraint->ComputeMask(*state));
  ASSERT_OK_AND_ASSIGN(state, constraint->ComputeNext(*state, kBlA));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LogitMask> mask,
                       constraint->ComputeMask(*state));
  EXPECT_FALSE(IsAllowed(*mask, kBlNewline));
}

TEST_F(LlgConstraintProviderByteLevelBpeTest,
       OutOfRangeProbeTokenIdsFallBackSafely) {
  ON_CALL(tokenizer_, TextToTokenIds("a")).WillByDefault(Return(TokenIds{999}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> constraint,
                       CreateRegexConstraint("a b"));
  ExpectConstraintAccepts(*constraint, {kBlA, kBlSpaceB}, kBlEos);
}

#ifdef ENABLE_HUGGINGFACE_TOKENIZER
TEST(LlgConstraintProviderHuggingFaceTest,
     FollowsRegexWithSpacesNewlinesAndMultiByteUtf8) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> tokenizer,
                       ::litert::support::HuggingFaceTokenizer::CreateFromFile(
                           (std::filesystem::path(::testing::SrcDir()) /
                            kTestdataDir / "tokenizer.json")
                               .string()));
  ASSERT_OK_AND_ASSIGN(std::vector<int> tokens,
                       tokenizer->TextToTokenIds("Price: \xef\xbf\xa6"
                                                 "2000 won\n"));
  // "￦" (U+FFE6, UTF-8 0xEF 0xBF 0xA6) splits across a 2-byte partial-UTF-8
  // token "ï¿" and a 1-byte token "¦".
  ASSERT_OK_AND_ASSIGN(int byte_ef_bf_id,
                       tokenizer->TokenToId("\xc3\xaf\xc2\xbf"));
  ASSERT_OK_AND_ASSIGN(int byte_a6_id, tokenizer->TokenToId("\xc2\xa6"));
  ASSERT_THAT(tokens, ::testing::Contains(byte_ef_bf_id));
  ASSERT_THAT(tokens, ::testing::Contains(byte_a6_id));
  ASSERT_OK_AND_ASSIGN(int eos_id, tokenizer->TokenToId("<|im_end|>"));

  LlGuidanceConfig config;
  config.eos_ids = {static_cast<uint32_t>(eos_id)};
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConstraintProvider> provider,
                       LlgConstraintProvider::Create(*tokenizer, config));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Constraint> constraint,
      provider->CreateConstraint(LlGuidanceConstraintArg{
          .constraint_type = LlgConstraintType::kRegex,
          .constraint_string = "Price: \xef\xbf\xa6[0-9]+ won\n"}));
  ExpectConstraintAccepts(*constraint, tokens, eos_id);
}

TEST(LlgConstraintProviderHuggingFaceTest,
     RegexAndJsonSchemaAllowByteLevelSpaces) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Tokenizer> tokenizer,
                       ::litert::support::HuggingFaceTokenizer::CreateFromFile(
                           (std::filesystem::path(::testing::SrcDir()) /
                            kTestdataDir / "tokenizer.json")
                               .string()));
  ASSERT_OK_AND_ASSIGN(int eos_id, tokenizer->TokenToId("<|im_end|>"));

  LlGuidanceConfig config;
  config.eos_ids = {static_cast<uint32_t>(eos_id)};
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConstraintProvider> provider,
                       LlgConstraintProvider::Create(*tokenizer, config));

  // Space-separated regex (issue #3510).
  ASSERT_OK_AND_ASSIGN(std::vector<int> words_tokens,
                       tokenizer->TextToTokenIds("cat dog"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> regex_constraint,
                       provider->CreateConstraint(LlGuidanceConstraintArg{
                           .constraint_type = LlgConstraintType::kRegex,
                           .constraint_string = "[a-z]+ [a-z]+"}));
  ExpectConstraintAccepts(*regex_constraint, words_tokens, eos_id);

  // JSON schema with standard `": "` and `", "` spacing (issue #3510).
  constexpr absl::string_view kSchema = R"json({
    "type": "object",
    "properties": {
      "meows": {"type": "string"},
      "barks": {"type": "string"}
    },
    "required": ["meows", "barks"],
    "additionalProperties": false
  })json";
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> json_tokens,
      tokenizer->TextToTokenIds(R"({"meows": "cat", "barks": "dog"})"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Constraint> json_constraint,
                       provider->CreateConstraint(LlGuidanceConstraintArg{
                           .constraint_type = LlgConstraintType::kJsonSchema,
                           .constraint_string = std::string(kSchema)}));
  ExpectConstraintAccepts(*json_constraint, json_tokens, eos_id);
}
#endif  // ENABLE_HUGGINGFACE_TOKENIZER

}  // namespace
}  // namespace litert::lm
