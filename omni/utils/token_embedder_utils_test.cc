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

#include "omni/utils/token_embedder_utils.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "omni/base/mock_litert_runner.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

class FakeTokenizer : public support::Tokenizer {
 public:
  absl::StatusOr<support::TokenIds> TextToTokenIds(
      absl::string_view text) const override {
    if (fail_on_text_to_ids_) {
      return absl::InternalError("tokenizer failure");
    }
    recorded_chunks_.emplace_back(text);
    support::TokenIds ids;
    for (char c : text) {
      ids.push_back(static_cast<unsigned char>(c));
    }
    return ids;
  }

  absl::StatusOr<int> TokenToId(absl::string_view token) override {
    if (token == "<|im_start|>") return 1001;
    if (token == "<|im_end|>") return 1002;
    return absl::NotFoundError("unknown");
  }

  absl::StatusOr<std::string> TokenIdsToText(
      absl::Span<const int> ids, bool skip_special_tokens) override {
    return absl::UnimplementedError("unused");
  }

  support::TokenizerType GetTokenizerType() const override {
    return support::TokenizerType::kHuggingFace;
  }

  std::vector<std::string> GetTokens() const override { return {}; }

  int GetVocabSize() const override { return 2000; }

  void set_fail_on_text_to_ids(bool fail) { fail_on_text_to_ids_ = fail; }
  const std::vector<std::string>& recorded_chunks() const {
    return recorded_chunks_;
  }

 private:
  bool fail_on_text_to_ids_ = false;
  mutable std::vector<std::string> recorded_chunks_;
};

std::vector<TensorBuffer> MakeInt32Buffer(Environment& env, int batch) {
  RankedTensorType type(ElementType::Int32, Layout(Dimensions({1, batch})));
  auto buf = TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory,
                                         std::move(type), batch * 4);
  EXPECT_TRUE(buf.HasValue());
  std::vector<TensorBuffer> buffers;
  buffers.push_back(std::move(*buf));
  return buffers;
}

std::vector<TensorBuffer> MakeFloat32Buffer(Environment& env, int batch,
                                            int hidden_size) {
  RankedTensorType type(ElementType::Float32,
                        Layout(Dimensions({1, batch, hidden_size})));
  auto buf = TensorBuffer::CreateManaged(
      env, TensorBufferType::kHostMemory, std::move(type),
      static_cast<std::size_t>(batch) * static_cast<std::size_t>(hidden_size) *
          4);
  EXPECT_TRUE(buf.HasValue());
  std::vector<TensorBuffer> buffers;
  buffers.push_back(std::move(*buf));
  return buffers;
}

TEST(TokenEmbedderUtilsTest, ControlAndUntrustedTokenization) {
  FakeTokenizer tok;
  EXPECT_EQ(ResolveSpecialTokenId(tok, "<|im_start|>", 99), 1001);
  EXPECT_EQ(ResolveSpecialTokenId(tok, "<|missing|>", 99), 99);

  // Empty special token entries are skipped; earliest match wins regardless of
  // order in `special_tokens`.
  constexpr SpecialTokenEntry kSpecials[] = {
      {"", -1},
      {"<|im_end|>", 1002},
      {"<|im_start|>", 1001},
      {"<|missing|>", 1003},
  };
  EXPECT_THAT(TokenizeControlText(tok, "", kSpecials), IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(TokenizeControlText(tok, "plain", kSpecials),
              IsOkAndHolds(ElementsAre('p', 'l', 'a', 'i', 'n')));
  EXPECT_THAT(TokenizeControlText(tok, "<|im_start|>hi<|missing|><|im_end|>",
                                  kSpecials),
              IsOkAndHolds(ElementsAre(1001, 'h', 'i', 1003, 1002)));

  // Unresolved special token with default/negative fallback_id returns error.
  constexpr SpecialTokenEntry kNoFallback[] = {{"<|missing|>"}};
  EXPECT_THAT(TokenizeControlText(tok, "<|missing|>", kNoFallback),
              StatusIs(absl::StatusCode::kNotFound, HasSubstr("<|missing|>")));

  // Untrusted text splits control prefixes without resolving special tokens,
  // skipping empty prefixes and picking the earliest prefix match.
  FakeTokenizer untrusted_tok;
  constexpr absl::string_view kPrefixes[] = {"", "[[", "<|"};
  EXPECT_THAT(TokenizeUntrustedText(untrusted_tok, "", kPrefixes),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(
      TokenizeUntrustedText(untrusted_tok, "a<|im_start|>[[x", kPrefixes),
      IsOkAndHolds(ElementsAre('a', '<', '|', 'i', 'm', '_', 's', 't', 'a', 'r',
                               't', '|', '>', '[', '[', 'x')));
  EXPECT_THAT(untrusted_tok.recorded_chunks(),
              ElementsAre("a<", "|im_start|>[", "[x"));

  // Multi-prefix case where an earlier prefix matches and a later prefix
  // misses (`found == npos`): earlier match must still be split cleanly.
  FakeTokenizer partial_match_tok;
  constexpr absl::string_view kEarlierMatchesLaterMisses[] = {"<|", "[["};
  EXPECT_THAT(TokenizeUntrustedText(partial_match_tok, "a<|im_start|>z",
                                    kEarlierMatchesLaterMisses),
              IsOkAndHolds(ElementsAre('a', '<', '|', 'i', 'm', '_', 's', 't',
                                       'a', 'r', 't', '|', '>', 'z')));
  EXPECT_THAT(partial_match_tok.recorded_chunks(),
              ElementsAre("a<", "|im_start|>z"));

  // Error propagation from tokenizer.
  tok.set_fail_on_text_to_ids(true);
  EXPECT_THAT(TokenizeControlText(tok, "hi<|im_end|>", kSpecials),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(TokenizeControlText(tok, "plain", kSpecials),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(TokenizeUntrustedText(tok, "a<|b", kPrefixes),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(TokenizeUntrustedText(tok, "plain", kPrefixes),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(TokenEmbedderUtilsTest, ValidateTokenIdsInVocabChecksBounds) {
  EXPECT_OK(ValidateTokenIdsInVocab({}, 10));
  EXPECT_OK(ValidateTokenIdsInVocab({0, 1, 9}, 10));
  EXPECT_THAT(ValidateTokenIdsInVocab({0}, 0),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("vocab_size must be positive")));
  EXPECT_THAT(
      ValidateTokenIdsInVocab({0}, -5, "CustomCaller"),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("CustomCaller")));
  EXPECT_THAT(ValidateTokenIdsInVocab({-1}, 10),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateTokenIdsInVocab({10}, 10),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TokenEmbedderUtilsTest, CreateValidationErrors) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());

  EXPECT_THAT(LiteRtTokenEmbedder::Create(
                  nullptr, LiteRtTokenEmbedder::Options{.hidden_size = 2,
                                                        .vocab_size = 10}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("runner must not be null")));

  auto runner = std::make_shared<MockLiteRtRunner>();
  EXPECT_THAT(LiteRtTokenEmbedder::Create(
                  runner, LiteRtTokenEmbedder::Options{.hidden_size = 0,
                                                       .vocab_size = 10}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(LiteRtTokenEmbedder::Create(
                  runner, LiteRtTokenEmbedder::Options{.hidden_size = 2,
                                                       .vocab_size = 0}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // CreateInputBuffers error propagation.
  EXPECT_CALL(*runner, CreateInputBuffers(absl::string_view("")))
      .WillOnce([](absl::string_view) {
        return absl::InternalError("input alloc failed");
      });
  EXPECT_THAT(LiteRtTokenEmbedder::Create(
                  runner, LiteRtTokenEmbedder::Options{.hidden_size = 2,
                                                       .vocab_size = 10}),
              StatusIs(absl::StatusCode::kInternal));

  // CreateOutputBuffers error propagation.
  EXPECT_CALL(*runner, CreateInputBuffers(absl::string_view("")))
      .WillOnce([&](absl::string_view) { return MakeInt32Buffer(*env, 2); });
  EXPECT_CALL(*runner, CreateOutputBuffers(absl::string_view("")))
      .WillOnce([](absl::string_view) {
        return absl::InternalError("output alloc failed");
      });
  EXPECT_THAT(LiteRtTokenEmbedder::Create(
                  runner, LiteRtTokenEmbedder::Options{.hidden_size = 2,
                                                       .vocab_size = 10}),
              StatusIs(absl::StatusCode::kInternal));

  // Empty input buffers.
  EXPECT_CALL(*runner, CreateInputBuffers(absl::string_view("")))
      .WillOnce([](absl::string_view) { return std::vector<TensorBuffer>{}; });
  EXPECT_CALL(*runner, CreateOutputBuffers(absl::string_view("")))
      .WillOnce(
          [&](absl::string_view) { return MakeFloat32Buffer(*env, 2, 2); });
  EXPECT_THAT(LiteRtTokenEmbedder::Create(
                  runner, LiteRtTokenEmbedder::Options{.hidden_size = 2,
                                                       .vocab_size = 10}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("non-empty I/O buffers")));

  // Empty output buffers.
  EXPECT_CALL(*runner, CreateInputBuffers(absl::string_view("")))
      .WillOnce([&](absl::string_view) { return MakeInt32Buffer(*env, 2); });
  EXPECT_CALL(*runner, CreateOutputBuffers(absl::string_view("")))
      .WillOnce([](absl::string_view) { return std::vector<TensorBuffer>{}; });
  EXPECT_THAT(LiteRtTokenEmbedder::Create(
                  runner, LiteRtTokenEmbedder::Options{.hidden_size = 2,
                                                       .vocab_size = 10}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("non-empty I/O buffers")));

  // Non-Int32 input buffer.
  EXPECT_CALL(*runner, CreateInputBuffers(absl::string_view("")))
      .WillOnce(
          [&](absl::string_view) { return MakeFloat32Buffer(*env, 1, 2); });
  EXPECT_CALL(*runner, CreateOutputBuffers(absl::string_view("")))
      .WillOnce(
          [&](absl::string_view) { return MakeFloat32Buffer(*env, 2, 2); });
  EXPECT_THAT(LiteRtTokenEmbedder::Create(
                  runner, LiteRtTokenEmbedder::Options{.hidden_size = 2,
                                                       .vocab_size = 10}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Int32 element type")));

  // Overflow check on input_elements * hidden_size.
  EXPECT_CALL(*runner, CreateInputBuffers(absl::string_view("")))
      .WillOnce([&](absl::string_view) { return MakeInt32Buffer(*env, 2); });
  EXPECT_CALL(*runner, CreateOutputBuffers(absl::string_view("")))
      .WillOnce(
          [&](absl::string_view) { return MakeFloat32Buffer(*env, 2, 2); });
  EXPECT_THAT(LiteRtTokenEmbedder::Create(
                  runner,
                  LiteRtTokenEmbedder::Options{
                      .hidden_size = std::numeric_limits<int>::max(),
                      .vocab_size = 10}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds supported tensor bounds")));

  // Output buffer mismatch (wrong element count).
  EXPECT_CALL(*runner, CreateInputBuffers(absl::string_view("")))
      .WillOnce([&](absl::string_view) { return MakeInt32Buffer(*env, 2); });
  EXPECT_CALL(*runner, CreateOutputBuffers(absl::string_view("")))
      .WillOnce(
          [&](absl::string_view) { return MakeFloat32Buffer(*env, 2, 3); });
  EXPECT_THAT(LiteRtTokenEmbedder::Create(
                  runner, LiteRtTokenEmbedder::Options{.hidden_size = 2,
                                                       .vocab_size = 10}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TokenEmbedderUtilsTest, LiteRtTokenEmbedderBatchesAndEmbedsControl) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());

  auto mock_runner = std::make_shared<MockLiteRtRunner>();
  EXPECT_CALL(*mock_runner, CreateInputBuffers(absl::string_view("")))
      .WillOnce([&](absl::string_view) { return MakeInt32Buffer(*env, 2); });
  EXPECT_CALL(*mock_runner, CreateOutputBuffers(absl::string_view("")))
      .WillOnce(
          [&](absl::string_view) { return MakeFloat32Buffer(*env, 2, 2); });
  EXPECT_CALL(*mock_runner, Run(absl::string_view(""), _, _))
      .Times(2)
      .WillRepeatedly([](absl::string_view, absl::Span<const TensorBuffer> in,
                         absl::Span<const TensorBuffer> out) {
        int32_t ids[2] = {};
        EXPECT_TRUE(const_cast<TensorBuffer&>(in[0])
                        .Read<int32_t>(absl::MakeSpan(ids))
                        .HasValue());
        float vals[4] = {
            static_cast<float>(ids[0]), static_cast<float>(ids[0]) + 0.5f,
            static_cast<float>(ids[1]), static_cast<float>(ids[1]) + 0.5f};
        EXPECT_TRUE(const_cast<TensorBuffer&>(out[0])
                        .Write<float>(absl::MakeConstSpan(vals))
                        .HasValue());
        return absl::OkStatus();
      });

  ASSERT_OK_AND_ASSIGN(
      auto embedder,
      LiteRtTokenEmbedder::Create(
          mock_runner,
          LiteRtTokenEmbedder::Options{.hidden_size = 2, .vocab_size = 2000}));
  EXPECT_EQ(embedder->hidden_size(), 2);
  EXPECT_EQ(embedder->vocab_size(), 2000);
  EXPECT_EQ(embedder->max_batch(), 2);

  // Empty token input short-circuits without invoking `Run`.
  EXPECT_THAT(embedder->EmbedTokens({}), IsOkAndHolds(IsEmpty()));

  FakeTokenizer tok;
  constexpr SpecialTokenEntry kSpecials[] = {{"<|im_start|>", 1001}};
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> embeds,
      embedder->EmbedControlSnippet(tok, "<|im_start|>ab", kSpecials));
  EXPECT_THAT(embeds,
              ElementsAre(1001.0f, 1001.5f, 97.0f, 97.5f, 98.0f, 98.5f));

  EXPECT_THAT(embedder->EmbedTokens({2000}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  tok.set_fail_on_text_to_ids(true);
  EXPECT_THAT(embedder->EmbedControlSnippet(tok, "ab", kSpecials),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(TokenEmbedderUtilsTest, NonThreadSafeCustomSignatureAndRunError) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());

  auto mock_runner = std::make_shared<MockLiteRtRunner>();
  EXPECT_CALL(*mock_runner, CreateInputBuffers(absl::string_view("embed")))
      .WillOnce([&](absl::string_view) { return MakeInt32Buffer(*env, 1); });
  EXPECT_CALL(*mock_runner, CreateOutputBuffers(absl::string_view("embed")))
      .WillOnce(
          [&](absl::string_view) { return MakeFloat32Buffer(*env, 1, 2); });
  EXPECT_CALL(*mock_runner, Run(absl::string_view("embed"), _, _))
      .WillOnce([](absl::string_view, absl::Span<const TensorBuffer> in,
                   absl::Span<const TensorBuffer> out) {
        int32_t id = 0;
        EXPECT_TRUE(const_cast<TensorBuffer&>(in[0])
                        .Read<int32_t>(absl::MakeSpan(&id, 1))
                        .HasValue());
        float vals[2] = {static_cast<float>(id), static_cast<float>(id) * 2.0f};
        EXPECT_TRUE(const_cast<TensorBuffer&>(out[0])
                        .Write<float>(absl::MakeConstSpan(vals))
                        .HasValue());
        return absl::OkStatus();
      })
      .WillOnce([](absl::string_view, absl::Span<const TensorBuffer>,
                   absl::Span<const TensorBuffer>) {
        return absl::InternalError("runner failure");
      });

  ASSERT_OK_AND_ASSIGN(
      auto embedder,
      LiteRtTokenEmbedder::Create(mock_runner, LiteRtTokenEmbedder::Options{
                                                   .hidden_size = 2,
                                                   .vocab_size = 100,
                                                   .signature_name = "embed",
                                                   .thread_safe = false,
                                               }));
  EXPECT_THAT(embedder->EmbedTokens({7}),
              IsOkAndHolds(ElementsAre(7.0f, 14.0f)));
  EXPECT_THAT(
      embedder->EmbedTokens({7}),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("runner failure")));
}

TEST(TokenEmbedderUtilsTest, PartialSecondBatchZeroPadsTail) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());

  std::vector<std::vector<int32_t>> captured_batches;
  auto mock_runner = std::make_shared<MockLiteRtRunner>();
  EXPECT_CALL(*mock_runner, CreateInputBuffers(absl::string_view("")))
      .WillOnce([&](absl::string_view) { return MakeInt32Buffer(*env, 3); });
  EXPECT_CALL(*mock_runner, CreateOutputBuffers(absl::string_view("")))
      .WillOnce(
          [&](absl::string_view) { return MakeFloat32Buffer(*env, 3, 2); });
  EXPECT_CALL(*mock_runner, Run(absl::string_view(""), _, _))
      .Times(2)
      .WillRepeatedly([&](absl::string_view, absl::Span<const TensorBuffer> in,
                          absl::Span<const TensorBuffer> out) {
        std::vector<int32_t> ids(3, -1);
        EXPECT_TRUE(const_cast<TensorBuffer&>(in[0])
                        .Read<int32_t>(absl::MakeSpan(ids))
                        .HasValue());
        captured_batches.push_back(ids);
        float vals[6] = {
            static_cast<float>(ids[0]), static_cast<float>(ids[0]) + 0.5f,
            static_cast<float>(ids[1]), static_cast<float>(ids[1]) + 0.5f,
            static_cast<float>(ids[2]), static_cast<float>(ids[2]) + 0.5f};
        EXPECT_TRUE(const_cast<TensorBuffer&>(out[0])
                        .Write<float>(absl::MakeConstSpan(vals))
                        .HasValue());
        return absl::OkStatus();
      });

  ASSERT_OK_AND_ASSIGN(
      auto embedder,
      LiteRtTokenEmbedder::Create(
          mock_runner,
          LiteRtTokenEmbedder::Options{.hidden_size = 2, .vocab_size = 100}));
  ASSERT_OK_AND_ASSIGN(std::vector<float> embeds,
                       embedder->EmbedTokens({11, 22, 33, 44}));
  EXPECT_THAT(embeds, ElementsAre(11.0f, 11.5f, 22.0f, 22.5f, 33.0f, 33.5f,
                                  44.0f, 44.5f));
  EXPECT_THAT(captured_batches,
              ElementsAre(ElementsAre(11, 22, 33), ElementsAre(44, 0, 0)));
}

}  // namespace
}  // namespace litert::omni
