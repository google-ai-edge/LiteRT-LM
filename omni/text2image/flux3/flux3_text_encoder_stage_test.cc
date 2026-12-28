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

#include "omni/text2image/flux3/flux3_text_encoder_stage.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/mock_litert_runner.h"
#include "omni/base/nvidia_cuda_copy.h"
#include "omni/text2image/flux2/flux2_math.h"
#include "omni/text2image/flux3/flux3_denoiser_stage.h"
#include "omni/text2image/flux3/flux3_math.h"
#include "omni/text2image/prompt_source.h"
#include "omni/text2image/text_encoder_stage.h"
#include "omni/utils/npy_reader.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::text2image {
namespace {

using ::absl_testing::StatusIs;
using ::testing::_;

class FakeTokenizer : public support::Tokenizer {
 public:
  explicit FakeTokenizer(std::vector<int> token_ids)
      : token_ids_(std::move(token_ids)) {}

  absl::StatusOr<support::TokenIds> TextToTokenIds(
      absl::string_view /*text*/) const override {
    return token_ids_;
  }

  absl::StatusOr<int> TokenToId(absl::string_view /*token*/) override {
    return absl::UnimplementedError("unused");
  }

  absl::StatusOr<std::string> TokenIdsToText(
      absl::Span<const int> /*token_ids*/,
      bool /*skip_special_tokens*/) override {
    return "";
  }

  support::TokenizerType GetTokenizerType() const override {
    return support::TokenizerType::kHuggingFace;
  }

  std::vector<std::string> GetTokens() const override { return {}; }

  int GetVocabSize() const override { return 64; }

 private:
  std::vector<int> token_ids_;
};

uint16_t FloatToFp16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
  const uint32_t mant = bits & 0x7FFFFFu;
  if (exp <= 0) {
    return static_cast<uint16_t>(sign);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                               (mant >> 13));
}

std::string MakeFp16EmbedTable(int vocab_size, int hidden_dim) {
  std::string out(static_cast<size_t>(vocab_size) * hidden_dim * 2, '\0');
  for (int v = 0; v < vocab_size; ++v) {
    for (int d = 0; d < hidden_dim; ++d) {
      const float val = static_cast<float>(v) + 0.25f * static_cast<float>(d);
      const uint16_t h = FloatToFp16(val);
      const size_t off =
          (static_cast<size_t>(v) * hidden_dim + static_cast<size_t>(d)) * 2;
      out[off] = static_cast<char>(h & 0xFFu);
      out[off + 1] = static_cast<char>((h >> 8) & 0xFFu);
    }
  }
  return out;
}

TensorBuffer MakeHostFloatBuffer(const Environment& env,
                                 const std::vector<int32_t>& dims) {
  size_t elems = 1;
  for (const int32_t d : dims) {
    elems *= static_cast<size_t>(d);
  }
  auto buf = TensorBuffer::CreateManaged(
      env, TensorBufferType::kHostMemory,
      RankedTensorType(ElementType::Float32,
                       Layout(Dimensions(dims.begin(), dims.end()))),
      elems * sizeof(float));
  EXPECT_TRUE(buf.HasValue());
  return std::move(*buf);
}

TEST(Flux3TextEncoderStageTest,
     RunsFourAndEightShardsWithPadPositionRopeAndStageDump) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  const Environment& env = *env_or;

  struct Case {
    int num_shards;
    int seq_len;
    int hidden_dim;
    int head_dim;
    int pad_position_id;
    float rope_theta;
  };
  const std::vector<Case> cases = {
      {4, 16, 4, 8, 1, 5000000.0f},
      {8, 80, 4, 8, 1, 5000000.0f},
  };

  for (const Case& tc : cases) {
    const std::string embed_table = MakeFp16EmbedTable(16, tc.hidden_dim);
    const std::filesystem::path dump_dir =
        std::filesystem::path(::testing::TempDir()) /
        absl::StrFormat("flux3_te_%d_%d", tc.num_shards, tc.seq_len);
    std::filesystem::remove_all(dump_dir);
    absl::Cleanup rm_dump = [&] { std::filesystem::remove_all(dump_dir); };

    ImageGenInputMetadata req_meta;
    req_meta.stage_dump_dir = dump_dir.string();
    req_meta.stage_dump_image_index = 0;
    PushPromptSource prompt_source(req_meta);
    std::vector<std::unique_ptr<LiteRtRunner>> runners;
    std::vector<std::vector<float>> captured_cos(tc.num_shards);
    std::vector<std::vector<float>> captured_sin(tc.num_shards);

    for (int s = 0; s < tc.num_shards; ++s) {
      auto r = std::make_unique<MockLiteRtRunner>();
      EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
          .WillOnce([&, tc](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(MakeHostFloatBuffer(
                env, {1, tc.seq_len, tc.hidden_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, 1, tc.seq_len, tc.seq_len}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, tc.seq_len, tc.head_dim}));
            bufs.push_back(
                MakeHostFloatBuffer(env, {1, tc.seq_len, tc.head_dim}));
            return bufs;
          });
      EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
          .WillOnce([&, tc](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(MakeHostFloatBuffer(
                env, {1, tc.seq_len, tc.hidden_dim}));
            return bufs;
          });
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillOnce([&, s, tc](absl::string_view,
                               absl::Span<const TensorBuffer> ins,
                               absl::Span<const TensorBuffer> outs)
                        -> absl::Status {
            std::vector<float> h(
                static_cast<size_t>(tc.seq_len) * tc.hidden_dim);
            if (!const_cast<TensorBuffer&>(ins[0])
                     .Read<float>(absl::MakeSpan(h))
                     .HasValue()) {
              return absl::InternalError("read hidden failed");
            }
            captured_cos[s].resize(
                static_cast<size_t>(tc.seq_len) * tc.head_dim);
            captured_sin[s].resize(
                static_cast<size_t>(tc.seq_len) * tc.head_dim);
            if (!const_cast<TensorBuffer&>(ins[2])
                     .Read<float>(absl::MakeSpan(captured_cos[s]))
                     .HasValue() ||
                !const_cast<TensorBuffer&>(ins[3])
                     .Read<float>(absl::MakeSpan(captured_sin[s]))
                     .HasValue()) {
              return absl::InternalError("read rope failed");
            }
            for (float& v : h) {
              v += 1.0f;
            }
            if (!const_cast<TensorBuffer&>(outs[0])
                     .Write<float>(absl::MakeConstSpan(h))
                     .HasValue()) {
              return absl::InternalError("write out failed");
            }
            return absl::OkStatus();
          });
      runners.push_back(std::move(r));
    }

    Flux3TextEncoderStage::Config cfg;
    cfg.framing.seq_len = tc.seq_len;
    cfg.framing.pad_token_id = 0;
    cfg.framing.prompt_prefix = "user\n";
    cfg.framing.prefix_token_ids = {1};
    cfg.framing.suffix_token_ids = {2, 1, 3};
    cfg.prompt_dim = tc.num_shards * tc.hidden_dim;
    cfg.rope_theta = tc.rope_theta;
    cfg.pad_position_id = tc.pad_position_id;

    ASSERT_OK_AND_ASSIGN(
        auto stage,
        Flux3TextEncoderStage::CreateForTesting(
            &prompt_source,
            std::make_unique<FakeTokenizer>(std::vector<int>{5, 6}),
            std::move(runners), embed_table, cfg,
            kLiteRtTensorBufferTypeHostMemory));

    ASSERT_OK(prompt_source.PushPrompt("fox"));
    ASSERT_OK(stage->Schedule());

    ASSERT_OK_AND_ASSIGN(TextEncoderOutput out, stage->GetOutput());
    // prefix(1) + user(2) + suffix(3) = 6 active tokens.
    EXPECT_EQ(out.active_len, 6);
    ASSERT_EQ(out.prompt_embeds.size(),
              static_cast<size_t>(tc.seq_len) * tc.num_shards * tc.hidden_dim);
    ASSERT_TRUE(out.timing.has_value());
    EXPECT_GE(out.timing->text_encode_ms, 0.0);

    // Token 0 has id=1 -> base embed 1.0 + 0.25*d; shard s adds (s+1).
    for (int s = 0; s < tc.num_shards; ++s) {
      for (int d = 0; d < tc.hidden_dim; ++d) {
        const float expected = 1.0f + 0.25f * static_cast<float>(d) +
                               static_cast<float>(s + 1);
        EXPECT_FLOAT_EQ(out.prompt_embeds[s * tc.hidden_dim + d], expected);
      }
      // Verify per-shard stage dump file was written.
      const std::filesystem::path npy_path =
          dump_dir / "img000" /
          absl::StrFormat("%03d_text_encoder_%d__output_0.npy", s, s);
      ASSERT_OK_AND_ASSIGN(NpyFloat32Array dumped,
                           ReadNpyFloat32File(npy_path.string()));
      EXPECT_EQ(dumped.shape,
                (std::vector<int64_t>{1, tc.seq_len, tc.hidden_dim}));
    }

    // Verify RoPE passed to shard 0 matches BuildQwen3VlRotaryPosEmbed.
    ASSERT_OK_AND_ASSIGN(
        auto expected_rope,
        BuildQwen3VlRotaryPosEmbed(tc.seq_len, /*real_len=*/6, tc.head_dim,
                                   tc.rope_theta, tc.pad_position_id));
    EXPECT_EQ(captured_cos[0], expected_rope.first);
    EXPECT_EQ(captured_sin[0], expected_rope.second);
    // Device-resident sharing links shards 1..N-1 to shard 0's RoPE buffers.
    EXPECT_EQ(captured_cos[tc.num_shards - 1], expected_rope.first);
    EXPECT_EQ(captured_sin[tc.num_shards - 1], expected_rope.second);
  }
}

TEST(Flux3TextEncoderStageTest, RejectsInvalidConfig) {
  PushPromptSource prompt_source;
  Flux3TextEncoderStage::Config cfg;
  cfg.framing.seq_len = 16;
  cfg.framing.prefix_token_ids = {1};
  cfg.framing.suffix_token_ids = {2};
  cfg.prompt_dim = 16;
  cfg.rope_theta = 5000000.0f;

  EXPECT_THAT(
      Flux3TextEncoderStage::Create(
          &prompt_source, std::make_unique<FakeTokenizer>(std::vector<int>{}),
          {}, "abcd", cfg),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Flux3TextEncoderStageTest,
     ReusesBuffersBitIdenticallyAcrossVaryingPromptLengths) {
  class SequenceTokenizer : public support::Tokenizer {
   public:
    explicit SequenceTokenizer(std::vector<std::vector<int>> seq)
        : seq_(std::move(seq)) {}
    absl::StatusOr<support::TokenIds> TextToTokenIds(
        absl::string_view) const override {
      const size_t i = std::min(idx_++, seq_.size() - 1);
      return seq_[i];
    }
    absl::StatusOr<int> TokenToId(absl::string_view) override {
      return absl::UnimplementedError("unused");
    }
    absl::StatusOr<std::string> TokenIdsToText(absl::Span<const int>,
                                               bool) override {
      return "";
    }
    support::TokenizerType GetTokenizerType() const override {
      return support::TokenizerType::kHuggingFace;
    }
    std::vector<std::string> GetTokens() const override { return {}; }
    int GetVocabSize() const override { return 32; }

   private:
    std::vector<std::vector<int>> seq_;
    mutable size_t idx_ = 0;
  };

  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  const Environment& env = *env_or;

  constexpr int kNumShards = 4;
  constexpr int kSeqLen = 16;
  constexpr int kHiddenDim = 4;
  constexpr int kHeadDim = 8;
  constexpr int kPadPos = 1;
  constexpr float kTheta = 5000000.0f;
  const std::string embed_table = MakeFp16EmbedTable(32, kHiddenDim);

  // Longer -> same length -> shorter-after-longer -> longer-after-shorter.
  const std::vector<std::vector<int>> token_seq = {
      {5, 6, 7, 8, 9},  // real_len = 1 + 5 + 3 = 9
      {10, 11, 12, 13, 14},
      {15},             // real_len = 5 (shorter after longer!)
      {4, 5, 6, 7, 8, 9},
  };

  PushPromptSource prompt_source;
  std::vector<std::unique_ptr<LiteRtRunner>> runners;
  std::vector<std::vector<float>> seen_mask(token_seq.size());
  std::vector<std::vector<float>> seen_cos(token_seq.size());
  std::vector<size_t> call_idx(kNumShards, 0);

  for (int s = 0; s < kNumShards; ++s) {
    auto r = std::make_unique<MockLiteRtRunner>();
    EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHiddenDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, 1, kSeqLen, kSeqLen}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHeadDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHeadDim}));
          return bufs;
        });
    EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHiddenDim}));
          return bufs;
        });
    EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
        .Times(static_cast<int>(token_seq.size()))
        .WillRepeatedly([&, s](absl::string_view,
                               absl::Span<const TensorBuffer> ins,
                               absl::Span<const TensorBuffer> outs) {
          const size_t p = call_idx[s]++;
          std::vector<float> h(kSeqLen * kHiddenDim);
          std::vector<float> m(kSeqLen * kSeqLen);
          std::vector<float> c(kSeqLen * kHeadDim);
          EXPECT_TRUE(const_cast<TensorBuffer&>(ins[0])
                          .Read<float>(absl::MakeSpan(h))
                          .HasValue());
          EXPECT_TRUE(const_cast<TensorBuffer&>(ins[1])
                          .Read<float>(absl::MakeSpan(m))
                          .HasValue());
          EXPECT_TRUE(const_cast<TensorBuffer&>(ins[2])
                          .Read<float>(absl::MakeSpan(c))
                          .HasValue());
          if (s == kNumShards - 1) {
            seen_mask[p] = m;
            seen_cos[p] = c;
          }
          for (size_t i = 0; i < h.size(); ++i) {
            h[i] += static_cast<float>(s + 1) +
                    (m[i % m.size()] == 0.0f ? 0.25f : -0.5f) +
                    0.01f * c[i % c.size()];
          }
          EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                          .Write<float>(absl::MakeConstSpan(h))
                          .HasValue());
          return absl::OkStatus();
        });
    runners.push_back(std::move(r));
  }

  Flux3TextEncoderStage::Config cfg;
  cfg.framing.seq_len = kSeqLen;
  cfg.framing.pad_token_id = 0;
  cfg.framing.prefix_token_ids = {1};
  cfg.framing.suffix_token_ids = {2, 1, 3};
  cfg.prompt_dim = kNumShards * kHiddenDim;
  cfg.rope_theta = kTheta;
  cfg.pad_position_id = kPadPos;

  ASSERT_OK_AND_ASSIGN(
      auto stage,
      Flux3TextEncoderStage::CreateForTesting(
          &prompt_source, std::make_unique<SequenceTokenizer>(token_seq),
          std::move(runners), embed_table, cfg,
          kLiteRtTensorBufferTypeHostMemory));

  for (size_t p = 0; p < token_seq.size(); ++p) {
    ASSERT_OK(prompt_source.PushPrompt("p"));
    ASSERT_OK(stage->Schedule());
    ASSERT_OK_AND_ASSIGN(TextEncoderOutput out, stage->GetOutput());

    const int real_len = static_cast<int>(token_seq[p].size()) + 4;
    EXPECT_EQ(out.active_len, real_len);
    ASSERT_OK_AND_ASSIGN(
        auto expected_mask,
        BuildCausalPaddingAttentionMask(kSeqLen, real_len, /*num_heads=*/1));
    ASSERT_OK_AND_ASSIGN(
        auto expected_rope,
        BuildQwen3VlRotaryPosEmbed(kSeqLen, real_len, kHeadDim, kTheta,
                                   kPadPos));
    EXPECT_EQ(seen_mask[p], expected_mask) << "p=" << p;
    EXPECT_EQ(seen_cos[p], expected_rope.first) << "p=" << p;

    std::vector<int32_t> expected_ids(kSeqLen, 0);
    expected_ids[0] = 1;
    for (size_t i = 0; i < token_seq[p].size(); ++i) {
      expected_ids[1 + i] = token_seq[p][i];
    }
    expected_ids[1 + token_seq[p].size()] = 2;
    expected_ids[2 + token_seq[p].size()] = 1;
    expected_ids[3 + token_seq[p].size()] = 3;
    ASSERT_OK_AND_ASSIGN(
        std::vector<float> cur,
        LookupFp16TokenEmbeddings(expected_ids, embed_table, kHiddenDim));
    std::vector<std::vector<float>> ref_taps(kNumShards);
    std::vector<absl::Span<const float>> ref_spans;
    for (int s = 0; s < kNumShards; ++s) {
      for (size_t i = 0; i < cur.size(); ++i) {
        cur[i] += static_cast<float>(s + 1) +
                  (expected_mask[i % expected_mask.size()] == 0.0f ? 0.25f
                                                                   : -0.5f) +
                  0.01f * expected_rope.first[i % expected_rope.first.size()];
      }
      ref_taps[s] = cur;
      ref_spans.push_back(ref_taps[s]);
    }
    ASSERT_OK_AND_ASSIGN(
        auto expected_embeds,
        InterleaveEncoderTaps(ref_spans, kSeqLen, kHiddenDim));
    ASSERT_EQ(out.prompt_embeds.size(), expected_embeds.size());
    const auto* got_bytes =
        reinterpret_cast<const uint8_t*>(out.prompt_embeds.data());
    const auto* exp_bytes =
        reinterpret_cast<const uint8_t*>(expected_embeds.data());
    EXPECT_TRUE(std::equal(
        got_bytes, got_bytes + expected_embeds.size() * sizeof(float),
        exp_bytes))
        << "p=" << p;
  }
}

TEST(Flux3TextEncoderStageTest,
     PopulatesTimingBreakdownAcrossShardsAndMaskCache) {
  class SequenceTokenizer : public support::Tokenizer {
   public:
    explicit SequenceTokenizer(std::vector<std::vector<int>> seq)
        : seq_(std::move(seq)) {}
    absl::StatusOr<support::TokenIds> TextToTokenIds(
        absl::string_view) const override {
      const size_t i = std::min(idx_++, seq_.size() - 1);
      return seq_[i];
    }
    absl::StatusOr<int> TokenToId(absl::string_view) override {
      return absl::UnimplementedError("unused");
    }
    absl::StatusOr<std::string> TokenIdsToText(absl::Span<const int>,
                                               bool) override {
      return absl::UnimplementedError("unused");
    }
    support::TokenizerType GetTokenizerType() const override {
      return support::TokenizerType::kHuggingFace;
    }
    std::vector<std::string> GetTokens() const override { return {}; }
    int GetVocabSize() const override { return 16; }

   private:
    std::vector<std::vector<int>> seq_;
    mutable size_t idx_ = 0;
  };

  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  const Environment& env = *env_or;

  constexpr int kSeqLen = 8;
  constexpr int kHiddenDim = 4;
  constexpr int kHeadDim = 4;
  constexpr int kNumShards = 4;
  const std::string embed_table = MakeFp16EmbedTable(16, kHiddenDim);
  const std::vector<std::vector<int>> token_seq = {{3}, {4}, {3, 5}};
  const std::array<int, kNumShards> kShardSleepsMs = {6, 10, 14, 18};

  for (const bool linked : {true, false}) {
    const LiteRtTensorBufferType link_type =
        linked ? kLiteRtTensorBufferTypeHostMemory
               : kLiteRtTensorBufferTypeOpenClBuffer;
    PushPromptSource prompt_source;
    std::vector<std::unique_ptr<LiteRtRunner>> runners;
    runners.reserve(kNumShards);
    for (int s = 0; s < kNumShards; ++s) {
      auto r = std::make_unique<MockLiteRtRunner>();
      EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHiddenDim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, kSeqLen, kSeqLen}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHeadDim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHeadDim}));
            return bufs;
          });
      EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHiddenDim}));
            return bufs;
          });
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillRepeatedly(
              [s, kShardSleepsMs](absl::string_view,
                                  absl::Span<const TensorBuffer> ins,
                                  absl::Span<const TensorBuffer> outs) {
                std::this_thread::sleep_for(
                    std::chrono::milliseconds(kShardSleepsMs[s]));
                std::vector<float> h(kSeqLen * kHiddenDim, 0.0f);
                EXPECT_TRUE(const_cast<TensorBuffer&>(ins[0])
                                .Read<float>(absl::MakeSpan(h))
                                .HasValue());
                EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                                .Write<float>(absl::MakeConstSpan(h))
                                .HasValue());
                return absl::OkStatus();
              });
      runners.push_back(std::move(r));
    }

    Flux3TextEncoderStage::Config cfg;
    cfg.framing.seq_len = kSeqLen;
    cfg.framing.pad_token_id = 0;
    cfg.framing.prefix_token_ids = {1};
    cfg.framing.suffix_token_ids = {2};
    cfg.prompt_dim = kNumShards * kHiddenDim;
    cfg.rope_theta = 5000000.0f;
    cfg.pad_position_id = 0;

    ASSERT_OK_AND_ASSIGN(
        auto stage,
        Flux3TextEncoderStage::CreateForTesting(
            &prompt_source, std::make_unique<SequenceTokenizer>(token_seq),
            std::move(runners), embed_table, cfg, link_type));

    const std::array<bool, 3> expected_mask_updated = {true, false, true};
    for (size_t p = 0; p < token_seq.size(); ++p) {
      ASSERT_OK(prompt_source.PushPrompt("p"));
      ASSERT_OK(stage->Schedule());
      ASSERT_OK_AND_ASSIGN(TextEncoderOutput out, stage->GetOutput());

      ASSERT_TRUE(out.timing.has_value());
      ASSERT_TRUE(out.timing->text_encode_breakdown.has_value());
      const TextEncodeTimingBreakdown& b = *out.timing->text_encode_breakdown;
      EXPECT_EQ(b.stage, "flux3_text_encoder");
      EXPECT_DOUBLE_EQ(b.total_ms, out.timing->text_encode_ms);
      EXPECT_EQ(b.mask_updated, expected_mask_updated[p]) << "p=" << p;
      if (!expected_mask_updated[p]) {
        EXPECT_EQ(b.mask_ms, 0.0);
      } else {
        EXPECT_GE(b.mask_ms, 0.0);
      }
      ASSERT_EQ(b.mask_shared.size(), kNumShards);
      ASSERT_EQ(b.hidden_linked.size(), kNumShards);
      EXPECT_FALSE(b.mask_shared[0]);
      EXPECT_FALSE(b.hidden_linked[0]);
      for (int s = 1; s < kNumShards; ++s) {
        EXPECT_EQ(b.mask_shared[s], linked);
        EXPECT_EQ(b.hidden_linked[s], linked);
      }
      ASSERT_EQ(b.handover_ms.size(), kNumShards - 1);
      double sum_parts = b.tokenize_ms + b.embed_ms + b.mask_ms + b.fetch_ms;
      for (double h : b.handover_ms) {
        if (linked) {
          EXPECT_EQ(h, 0.0);
        } else {
          EXPECT_GE(h, 0.0);
        }
        sum_parts += h;
      }
      ASSERT_EQ(b.shard_run_ms.size(), kNumShards);
      for (int s = 0; s < kNumShards; ++s) {
        EXPECT_GE(b.shard_run_ms[s], kShardSleepsMs[s] * 0.8) << "s=" << s;
        sum_parts += b.shard_run_ms[s];
      }
      EXPECT_GE(b.total_ms, sum_parts - 1.0);
    }
  }
}

TEST(Flux3TextEncoderStageTest,
     DeviceResidentHandoverToDenoiserParityAndFallback) {
  class FakeDeviceCopyOps final : public NvidiaDeviceCopyOps {
   public:
    bool Available() const override { return true; }
    bool CopyHostToDevice(uint64_t dst, const void* src,
                          size_t bytes) const override {
      std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst)), src,
                  bytes);
      return true;
    }
    bool CopyDeviceToDevice(uint64_t dst, uint64_t src,
                            size_t bytes) const override {
      std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst)),
                  reinterpret_cast<const void*>(static_cast<uintptr_t>(src)),
                  bytes);
      return true;
    }
    bool Copy2DDeviceToDevice(uint64_t dst_device, size_t dst_pitch,
                              size_t dst_x_bytes, uint64_t src_device,
                              size_t src_pitch, size_t width_bytes,
                              size_t height) const override {
      ++copy2d_calls_;
      if (fail_copy2d_) return false;
      auto* dst =
          reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst_device));
      const auto* src =
          reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(src_device));
      for (size_t r = 0; r < height; ++r) {
        std::memcpy(dst + r * dst_pitch + dst_x_bytes, src + r * src_pitch,
                    width_bytes);
      }
      return true;
    }
    bool Synchronize(uint64_t) const override {
      ++sync_calls_;
      return true;
    }
    bool fail_copy2d_ = false;
    mutable int copy2d_calls_ = 0;
    mutable int sync_calls_ = 0;
  };

  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  const Environment& env = *env_or;

  constexpr int kImgSize = 16;
  constexpr int kTokens = 1;
  constexpr int kPackedCh = 4;
  constexpr int kDitDim = 4;
  constexpr int kSeqLen = 8;
  constexpr int kHiddenDim = 4;
  constexpr int kNumShards = 3;
  constexpr int kPromptDim = kNumShards * kHiddenDim;
  constexpr int kHeadDim = 4;
  constexpr int kRopeDim = 16;
  const std::string embed_table = MakeFp16EmbedTable(16, kHiddenDim);

  auto run_once = [&](bool link_device,
                      bool fail_copy2d) -> std::vector<float> {
    PushPromptSource prompt_source;
    std::vector<std::unique_ptr<LiteRtRunner>> te_runners;
    te_runners.reserve(kNumShards);
    for (int s = 0; s < kNumShards; ++s) {
      auto r = std::make_unique<MockLiteRtRunner>();
      EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHiddenDim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, kSeqLen, kSeqLen}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHeadDim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHeadDim}));
            return bufs;
          });
      EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHiddenDim}));
            return bufs;
          });
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillRepeatedly([s](absl::string_view,
                              absl::Span<const TensorBuffer> ins,
                              absl::Span<const TensorBuffer> outs) {
            std::vector<float> h(kSeqLen * kHiddenDim, 0.0f);
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[0])
                            .Read<float>(absl::MakeSpan(h))
                            .HasValue());
            for (float& v : h) v += static_cast<float>(s + 1) * 5.0f;
            EXPECT_TRUE(const_cast<TensorBuffer&>(outs[0])
                            .Write<float>(absl::MakeConstSpan(h))
                            .HasValue());
            return absl::OkStatus();
          });
      te_runners.push_back(std::move(r));
    }

    Flux3TextEncoderStage::Config te_cfg;
    te_cfg.framing.seq_len = kSeqLen;
    te_cfg.framing.pad_token_id = 0;
    te_cfg.framing.prefix_token_ids = {1};
    te_cfg.framing.suffix_token_ids = {2};
    te_cfg.prompt_dim = kPromptDim;
    te_cfg.rope_theta = 5000000.0f;
    te_cfg.pad_position_id = 0;
    FakeDeviceCopyOps copy_ops;
    copy_ops.fail_copy2d_ = fail_copy2d;

    auto te_or = Flux3TextEncoderStage::CreateForTesting(
        &prompt_source, std::make_unique<FakeTokenizer>(std::vector<int>{3, 4}),
        std::move(te_runners), embed_table, te_cfg,
        kLiteRtTensorBufferTypeHostMemory, &copy_ops);
    if (!te_or.ok()) {
      ADD_FAILURE() << te_or.status();
      return {};
    }
    auto te_stage = std::move(*te_or);

    std::vector<float> captured_enc(kSeqLen * kPromptDim, -999.0f);
    Flux3DenoiserStage::Runners dit_runners;
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(MakeHostFloatBuffer(env, {1, kTokens, kPackedCh}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kPromptDim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1}));
            bufs.push_back(MakeHostFloatBuffer(env, {1}));
            return bufs;
          });
      EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(MakeHostFloatBuffer(env, {1, kTokens, kDitDim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kDitDim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, kDitDim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, kDitDim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, kDitDim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, kDitDim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, kDitDim}));
            return bufs;
          });
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillRepeatedly([&captured_enc](absl::string_view,
                                          absl::Span<const TensorBuffer> ins,
                                          absl::Span<const TensorBuffer>) {
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[1])
                            .Read<float>(absl::MakeSpan(captured_enc))
                            .HasValue());
            return absl::OkStatus();
          });
      dit_runners.initial = std::move(r);
    }
    {
      auto r = std::make_unique<MockLiteRtRunner>();
      EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(MakeHostFloatBuffer(env, {1, kTokens, kDitDim}));
            bufs.push_back(MakeHostFloatBuffer(env, {1, 1, kDitDim}));
            return bufs;
          });
      EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
          .WillOnce([&](absl::string_view)
                        -> absl::StatusOr<std::vector<TensorBuffer>> {
            std::vector<TensorBuffer> bufs;
            bufs.push_back(MakeHostFloatBuffer(env, {1, kTokens, kPackedCh}));
            return bufs;
          });
      EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
          .WillRepeatedly(testing::Return(absl::OkStatus()));
      dit_runners.final_stage = std::move(r);
    }

    Flux3DenoiserStage::Config dit_cfg;
    dit_cfg.img_size = kImgSize;
    dit_cfg.packed_ch = kPackedCh;
    dit_cfg.dit_hidden_dim = kDitDim;
    dit_cfg.prompt_dim = kPromptDim;
    dit_cfg.text_window = kSeqLen;
    dit_cfg.pad_multiple = 4;
    dit_cfg.steps = 1;
    dit_cfg.flow_shift = 6.93f;
    dit_cfg.dit_rope_axes_dim = {4, 4, 4, 4};
    dit_cfg.dit_rope_theta = 10000.0f;
    dit_cfg.image_rope_scale = 0.5f;
    (void)kRopeDim;

    auto dit_or = Flux3DenoiserStage::CreateForTesting(
        te_stage.get(), dit_cfg, std::move(dit_runners),
        kLiteRtTensorBufferTypeHostMemory);
    if (!dit_or.ok()) {
      ADD_FAILURE() << dit_or.status();
      return {};
    }
    auto dit_stage = std::move(*dit_or);
    auto handover = dit_stage->GetPromptEmbedsHandover();
    EXPECT_NE(handover, nullptr);
    if (link_device) {
      EXPECT_TRUE(te_stage->TryLinkPromptEmbedsTarget(handover, &copy_ops));
    }

    EXPECT_OK(prompt_source.PushPrompt("fox"));
    EXPECT_OK(te_stage->Schedule());
    if (link_device && !fail_copy2d) {
      EXPECT_TRUE(handover->IsInUse());
      EXPECT_EQ(copy_ops.copy2d_calls_, kNumShards);
      // 1 sync for on-device mask upload + 1 sync for 2D prompt interleave.
      EXPECT_EQ(copy_ops.sync_calls_, 2);
    }
    EXPECT_OK(dit_stage->Schedule());
    EXPECT_FALSE(handover->IsInUse());
    EXPECT_OK(dit_stage->GetOutput());
    return captured_enc;
  };

  const std::vector<float> host_enc =
      run_once(/*link_device=*/false, /*fail_copy2d=*/false);
  const std::vector<float> device_enc =
      run_once(/*link_device=*/true, /*fail_copy2d=*/false);
  const std::vector<float> fallback_enc =
      run_once(/*link_device=*/true, /*fail_copy2d=*/true);
  EXPECT_EQ(device_enc, host_enc);
  EXPECT_EQ(fallback_enc, host_enc);
}

TEST(Flux3TextEncoderStageTest, BroadcastsMultiHeadMaskOnDeviceAndFallsBack) {
  class SequenceTokenizer : public support::Tokenizer {
   public:
    explicit SequenceTokenizer(std::vector<std::vector<int>> seq)
        : seq_(std::move(seq)) {}
    absl::StatusOr<support::TokenIds> TextToTokenIds(
        absl::string_view) const override {
      const size_t i = std::min(idx_++, seq_.size() - 1);
      return seq_[i];
    }
    absl::StatusOr<int> TokenToId(absl::string_view) override {
      return absl::UnimplementedError("unused");
    }
    absl::StatusOr<std::string> TokenIdsToText(absl::Span<const int>,
                                               bool) override {
      return absl::UnimplementedError("unused");
    }
    support::TokenizerType GetTokenizerType() const override {
      return support::TokenizerType::kHuggingFace;
    }
    std::vector<std::string> GetTokens() const override { return {}; }
    int GetVocabSize() const override { return 16; }

   private:
    std::vector<std::vector<int>> seq_;
    mutable size_t idx_ = 0;
  };

  class TrackingMaskCopyOps final : public NvidiaDeviceCopyOps {
   public:
    bool Available() const override { return true; }
    bool CopyHostToDevice(uint64_t dst, const void* src,
                          size_t bytes) const override {
      ++htod_calls_;
      std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst)), src,
                  bytes);
      return true;
    }
    bool CopyDeviceToDevice(uint64_t dst, uint64_t src,
                            size_t bytes) const override {
      ++dtod_calls_;
      if (fail_dtod_) return false;
      std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst)),
                  reinterpret_cast<const void*>(static_cast<uintptr_t>(src)),
                  bytes);
      return true;
    }
    bool Copy2DDeviceToDevice(uint64_t, size_t, size_t, uint64_t, size_t,
                              size_t, size_t) const override {
      return false;
    }
    bool Synchronize(uint64_t) const override {
      ++sync_calls_;
      return true;
    }
    bool fail_dtod_ = false;
    mutable int htod_calls_ = 0;
    mutable int dtod_calls_ = 0;
    mutable int sync_calls_ = 0;
  };

  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  const Environment& env = *env_or;

  constexpr int kSeqLen = 6;
  constexpr int kHiddenDim = 4;
  constexpr int kHeadDim = 4;
  constexpr int kNumHeads = 4;
  constexpr int kNumShards = 2;
  const std::string embed_table = MakeFp16EmbedTable(16, kHiddenDim);

  PushPromptSource prompt_source;
  std::vector<float> seen_mask(kNumHeads * kSeqLen * kSeqLen, 0.0f);
  std::vector<std::unique_ptr<LiteRtRunner>> runners;
  for (int s = 0; s < kNumShards; ++s) {
    auto r = std::make_unique<MockLiteRtRunner>();
    EXPECT_CALL(*r, CreateInputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHiddenDim}));
          bufs.push_back(
              MakeHostFloatBuffer(env, {1, kNumHeads, kSeqLen, kSeqLen}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHeadDim}));
          bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHeadDim}));
          return bufs;
        });
    EXPECT_CALL(*r, CreateOutputBuffers(absl::string_view("")))
        .WillOnce([&](absl::string_view)
                      -> absl::StatusOr<std::vector<TensorBuffer>> {
          std::vector<TensorBuffer> bufs;
          bufs.push_back(MakeHostFloatBuffer(env, {1, kSeqLen, kHiddenDim}));
          return bufs;
        });
    EXPECT_CALL(*r, Run(absl::string_view(""), _, _))
        .WillRepeatedly([s, &seen_mask](absl::string_view,
                                        absl::Span<const TensorBuffer> ins,
                                        absl::Span<const TensorBuffer>) {
          if (s == 0) {
            EXPECT_TRUE(const_cast<TensorBuffer&>(ins[1])
                            .Read<float>(absl::MakeSpan(seen_mask))
                            .HasValue());
          }
          return absl::OkStatus();
        });
    runners.push_back(std::move(r));
  }

  Flux3TextEncoderStage::Config cfg;
  cfg.framing.seq_len = kSeqLen;
  cfg.framing.pad_token_id = 0;
  cfg.framing.prefix_token_ids = {1};
  cfg.framing.suffix_token_ids = {2};
  cfg.prompt_dim = kNumShards * kHiddenDim;
  cfg.rope_theta = 5000000.0f;
  cfg.pad_position_id = 0;

  TrackingMaskCopyOps copy_ops;
  ASSERT_OK_AND_ASSIGN(auto stage,
                       Flux3TextEncoderStage::CreateForTesting(
                           &prompt_source,
                           std::make_unique<SequenceTokenizer>(
                               std::vector<std::vector<int>>{{3}, {4}, {3, 5}}),
                           std::move(runners), embed_table, cfg,
                           kLiteRtTensorBufferTypeHostMemory, &copy_ops));

  ASSERT_OK(prompt_source.PushPrompt("p0"));
  ASSERT_OK(stage->Schedule());
  ASSERT_OK(stage->GetOutput());
  EXPECT_EQ(copy_ops.htod_calls_, 1);
  EXPECT_EQ(copy_ops.dtod_calls_, 2);
  EXPECT_EQ(copy_ops.sync_calls_, 1);
  ASSERT_OK_AND_ASSIGN(
      auto expected_len3,
      BuildCausalPaddingAttentionMask(kSeqLen, /*active_len=*/3, kNumHeads));
  EXPECT_EQ(seen_mask, expected_len3);

  // Cache hit: zero copies.
  ASSERT_OK(prompt_source.PushPrompt("p1"));
  ASSERT_OK(stage->Schedule());
  ASSERT_OK(stage->GetOutput());
  EXPECT_EQ(copy_ops.htod_calls_, 1);
  EXPECT_EQ(copy_ops.dtod_calls_, 2);

  // Failure triggers host fallback with exact bit-identical mask.
  copy_ops.fail_dtod_ = true;
  ASSERT_OK(prompt_source.PushPrompt("p2"));
  ASSERT_OK(stage->Schedule());
  ASSERT_OK(stage->GetOutput());
  ASSERT_OK_AND_ASSIGN(
      auto expected_len4,
      BuildCausalPaddingAttentionMask(kSeqLen, /*active_len=*/4, kNumHeads));
  EXPECT_EQ(seen_mask, expected_len4);
}

}  // namespace
}  // namespace litert::omni::text2image
