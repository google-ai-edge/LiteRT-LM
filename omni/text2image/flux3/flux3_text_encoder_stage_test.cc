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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT
#include <memory>
#include <string>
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

}  // namespace
}  // namespace litert::omni::text2image
