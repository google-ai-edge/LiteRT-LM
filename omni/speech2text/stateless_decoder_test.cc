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

#include "omni/speech2text/stateless_decoder.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "omni/base/mock_litert_runner.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni::asr {
namespace {

using ::testing::_;
using ::testing::Return;

::litert::TensorBuffer CreateTestTensorBuffer(size_t num_elements,
                                              size_t element_size_bytes) {
  const size_t total_bytes = num_elements * element_size_bytes;
  ::litert::RankedTensorType tensor_type(
      element_size_bytes == sizeof(float) ? ::litert::ElementType::Float32
                                          : ::litert::ElementType::Int32,
      ::litert::Layout(
          ::litert::Dimensions{static_cast<int32_t>(num_elements)}));
  auto buffer = ::litert::TensorBuffer::CreateManagedHostMemory(
      tensor_type, total_bytes);
  return std::move(*buffer);
}

TEST(StatelessDecoderTest, CreateWhenCreateInputBuffersFailsReturnsError) {
  MockLiteRtRunner mock_runner;
  EXPECT_CALL(mock_runner, CreateInputBuffers(_))
      .WillOnce(Return(absl::InternalError("Failed to create input buffers")));

  EXPECT_FALSE(StatelessDecoder::Create(&mock_runner).ok());
}

TEST(StatelessDecoderTest, CreateWithInsufficientInputBuffersFails) {
  MockLiteRtRunner mock_runner;
  EXPECT_CALL(mock_runner, CreateInputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        buffers.push_back(CreateTestTensorBuffer(10, sizeof(int32_t)));
        return buffers;
      });

  EXPECT_FALSE(StatelessDecoder::Create(&mock_runner).ok());
}

TEST(StatelessDecoderTest, CreateSuccessfully) {
  MockLiteRtRunner mock_runner;
  EXPECT_CALL(mock_runner, CreateInputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        buffers.push_back(CreateTestTensorBuffer(10, sizeof(int32_t)));
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        return buffers;
      });
  EXPECT_CALL(mock_runner, CreateOutputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(100, sizeof(float)));
        return buffers;
      });

  ASSERT_OK_AND_ASSIGN(auto decoder, StatelessDecoder::Create(&mock_runner));
  EXPECT_NE(decoder, nullptr);
}

TEST(StatelessDecoderTest, CreateWritesFp16SafeCausalMask) {
  MockLiteRtRunner mock_runner;
  constexpr size_t kSeqLen = 4;
  EXPECT_CALL(mock_runner, CreateInputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        buffers.push_back(CreateTestTensorBuffer(kSeqLen, sizeof(int32_t)));
        buffers.push_back(
            CreateTestTensorBuffer(kSeqLen * kSeqLen, sizeof(float)));
        return buffers;
      });
  EXPECT_CALL(mock_runner, CreateOutputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(20, sizeof(float)));
        return buffers;
      });

  std::vector<float> captured_mask;
  EXPECT_CALL(mock_runner, Run("decode", _, _))
      .WillRepeatedly([&captured_mask](
                          absl::string_view,
                          absl::Span<const ::litert::TensorBuffer> inputs,
                          absl::Span<const ::litert::TensorBuffer> outputs)
                          -> absl::Status {
        if (captured_mask.empty()) {
          captured_mask.resize(kSeqLen * kSeqLen);
          auto res = const_cast<::litert::TensorBuffer&>(inputs[2])
                         .Read<float>(absl::MakeSpan(captured_mask));
          if (!res) return absl::InternalError("Read failed");
        }
        return absl::OkStatus();
      });

  ASSERT_OK_AND_ASSIGN(auto decoder, StatelessDecoder::Create(&mock_runner));
  std::vector<::litert::TensorBuffer> encoder_outputs;
  encoder_outputs.push_back(CreateTestTensorBuffer(16, sizeof(float)));
  ASSERT_OK(decoder->Decode(encoder_outputs));

  ASSERT_EQ(captured_mask.size(), kSeqLen * kSeqLen);
  for (size_t r = 0; r < kSeqLen; ++r) {
    for (size_t c = 0; c < kSeqLen; ++c) {
      const float expected = (c <= r) ? 0.0f : -1e4f;
      EXPECT_FLOAT_EQ(captured_mask[r * kSeqLen + c], expected)
          << "Mismatch at (" << r << ", " << c << ")";
    }
  }
}

TEST(StatelessDecoderTest, DecodeFailsWhenRunnerRunFails) {
  MockLiteRtRunner mock_runner;
  EXPECT_CALL(mock_runner, CreateInputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        buffers.push_back(CreateTestTensorBuffer(10, sizeof(int32_t)));
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        return buffers;
      });
  EXPECT_CALL(mock_runner, CreateOutputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(100, sizeof(float)));
        return buffers;
      });
  EXPECT_CALL(mock_runner, Run("decode", _, _))
      .WillOnce(Return(absl::InternalError("Run failed")));

  ASSERT_OK_AND_ASSIGN(auto decoder, StatelessDecoder::Create(&mock_runner));
  std::vector<::litert::TensorBuffer> encoder_outputs;
  encoder_outputs.push_back(CreateTestTensorBuffer(16, sizeof(float)));
  auto tokens_or = decoder->Decode(encoder_outputs);
  EXPECT_FALSE(tokens_or.ok());
}

TEST(StatelessDecoderTest, DecodeWithDecodeStartTokenId) {
  MockLiteRtRunner mock_runner;
  EXPECT_CALL(mock_runner, CreateInputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        buffers.push_back(CreateTestTensorBuffer(4, sizeof(int32_t)));
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        return buffers;
      });
  EXPECT_CALL(mock_runner, CreateOutputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(20, sizeof(float)));
        return buffers;
      });

  constexpr int kStartTokenId = 42;
  int32_t first_input_start_token = -1;

  EXPECT_CALL(mock_runner, Run("decode", _, _))
      .WillRepeatedly([&first_input_start_token](
                          absl::string_view,
                          absl::Span<const ::litert::TensorBuffer> inputs,
                          absl::Span<const ::litert::TensorBuffer> outputs)
                          -> absl::Status {
        if (first_input_start_token == -1) {
          std::vector<int32_t> token_ids(4);
          auto res = const_cast<::litert::TensorBuffer&>(inputs[1])
                         .Read<int32_t>(absl::MakeSpan(token_ids));
          if (!res) return absl::InternalError("Read failed");
          first_input_start_token = token_ids[0];
        }
        return absl::OkStatus();
      });

  ASSERT_OK_AND_ASSIGN(
      auto decoder, StatelessDecoder::Create(&mock_runner, {kStartTokenId}));
  std::vector<::litert::TensorBuffer> encoder_outputs;
  encoder_outputs.push_back(CreateTestTensorBuffer(16, sizeof(float)));
  ASSERT_OK(decoder->Decode(encoder_outputs));
  EXPECT_EQ(first_input_start_token, kStartTokenId);
}

TEST(StatelessDecoderTest, DecodeWithDecodeStopTokenId) {
  MockLiteRtRunner mock_runner;
  EXPECT_CALL(mock_runner, CreateInputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        buffers.push_back(CreateTestTensorBuffer(4, sizeof(int32_t)));
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        return buffers;
      });
  EXPECT_CALL(mock_runner, CreateOutputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(20, sizeof(float)));
        return buffers;
      });

  constexpr int kStopTokenId = 3;
  size_t run_count = 0;

  EXPECT_CALL(mock_runner, Run("decode", _, _))
      .WillRepeatedly([&run_count](
                          absl::string_view,
                          absl::Span<const ::litert::TensorBuffer> inputs,
                          absl::Span<const ::litert::TensorBuffer> outputs)
                          -> absl::Status {
        std::vector<float> logits(20, 0.0f);
        if (run_count == 0) {
          logits[0 * 5 + 1] = 1.0f;  // Step 0 produces token 1
        } else if (run_count == 1) {
          logits[1 * 5 + 3] = 1.0f;  // Step 1 produces token 3 (kStopTokenId)
        } else {
          logits[run_count * 5 + 2] = 1.0f;  // Subsequent steps produce token 2
        }
        run_count++;
        auto res = const_cast<::litert::TensorBuffer&>(outputs[0])
                       .Write<float>(absl::MakeConstSpan(logits));
        if (!res) return absl::InternalError("Write failed");
        return absl::OkStatus();
      });

  ASSERT_OK_AND_ASSIGN(
      auto decoder,
      StatelessDecoder::Create(&mock_runner, /*decode_start_token_ids=*/{},
                               /*decode_stop_token_id=*/kStopTokenId));
  std::vector<::litert::TensorBuffer> encoder_outputs;
  encoder_outputs.push_back(CreateTestTensorBuffer(16, sizeof(float)));
  ASSERT_OK_AND_ASSIGN(auto decoded_tokens, decoder->Decode(encoder_outputs));

  EXPECT_EQ(run_count, 2);
  ASSERT_EQ(decoded_tokens.size(), 1);
  EXPECT_EQ(decoded_tokens[0].token_id, 1);
}

TEST(StatelessDecoderTest, DecodeWithDecodeSkipUntilTokenId) {
  MockLiteRtRunner mock_runner;
  EXPECT_CALL(mock_runner, CreateInputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        buffers.push_back(CreateTestTensorBuffer(5, sizeof(int32_t)));
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        return buffers;
      });
  EXPECT_CALL(mock_runner, CreateOutputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(25, sizeof(float)));
        return buffers;
      });

  constexpr int kSkipUntilTokenId = 4;
  size_t run_count = 0;

  EXPECT_CALL(mock_runner, Run("decode", _, _))
      .WillRepeatedly([&run_count](
                          absl::string_view,
                          absl::Span<const ::litert::TensorBuffer> inputs,
                          absl::Span<const ::litert::TensorBuffer> outputs)
                          -> absl::Status {
        std::vector<float> logits(25, 0.0f);
        if (run_count == 0) {
          logits[0 * 5 + 1] = 1.0f;  // Step 0 -> token 1 (should be skipped)
        } else if (run_count == 1) {
          logits[1 * 5 + 4] =
              1.0f;  // Step 1 -> token 4 (kSkipUntilTokenId, should be skipped)
        } else if (run_count == 2) {
          logits[2 * 5 + 2] = 1.0f;  // Step 2 -> token 2 (should be included)
        } else {
          logits[3 * 5 + 3] = 1.0f;  // Step 3 -> token 3 (should be included)
        }
        run_count++;
        auto res = const_cast<::litert::TensorBuffer&>(outputs[0])
                       .Write<float>(absl::MakeConstSpan(logits));
        if (!res) return absl::InternalError("Write failed");
        return absl::OkStatus();
      });

  ASSERT_OK_AND_ASSIGN(
      auto decoder,
      StatelessDecoder::Create(
          &mock_runner, /*decode_start_token_ids=*/{},
          /*decode_stop_token_id=*/-1,
          /*decode_skip_until_token_id=*/kSkipUntilTokenId));
  std::vector<::litert::TensorBuffer> encoder_outputs;
  encoder_outputs.push_back(CreateTestTensorBuffer(16, sizeof(float)));
  ASSERT_OK_AND_ASSIGN(auto decoded_tokens, decoder->Decode(encoder_outputs));

  EXPECT_EQ(run_count, 4);
  ASSERT_EQ(decoded_tokens.size(), 2);
  EXPECT_EQ(decoded_tokens[0].token_id, 2);
  EXPECT_EQ(decoded_tokens[1].token_id, 3);
}

TEST(StatelessDecoderTest, DecodeTruncatesTrailingRepetitionLoop) {
  MockLiteRtRunner mock_runner;
  EXPECT_CALL(mock_runner, CreateInputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        buffers.push_back(CreateTestTensorBuffer(10, sizeof(int32_t)));
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        return buffers;
      });
  EXPECT_CALL(mock_runner, CreateOutputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(50, sizeof(float)));
        return buffers;
      });

  size_t run_count = 0;
  // Step 0 -> token 1, steps 1..4 -> token 2 repeated 4 times.
  EXPECT_CALL(mock_runner, Run("decode", _, _))
      .WillRepeatedly(
          [&run_count](absl::string_view,
                       absl::Span<const ::litert::TensorBuffer> inputs,
                       absl::Span<const ::litert::TensorBuffer> outputs)
              -> absl::Status {
            std::vector<float> logits(50, 0.0f);
            int token = (run_count == 0) ? 1 : 2;
            logits[run_count * 5 + token] = 1.0f;
            run_count++;
            auto res = const_cast<::litert::TensorBuffer&>(outputs[0])
                           .Write<float>(absl::MakeConstSpan(logits));
            if (!res) return absl::InternalError("Write failed");
            return absl::OkStatus();
          });

  ASSERT_OK_AND_ASSIGN(auto decoder, StatelessDecoder::Create(&mock_runner));
  std::vector<::litert::TensorBuffer> encoder_outputs;
  encoder_outputs.push_back(CreateTestTensorBuffer(16, sizeof(float)));
  ASSERT_OK_AND_ASSIGN(auto decoded_tokens, decoder->Decode(encoder_outputs));

  // Stops as soon as the 4th consecutive repeat of token 2 is detected and
  // truncates the extra 3 repeats.
  EXPECT_EQ(run_count, 5);
  ASSERT_EQ(decoded_tokens.size(), 2);
  EXPECT_EQ(decoded_tokens[0].token_id, 1);
  EXPECT_EQ(decoded_tokens[1].token_id, 2);
}

TEST(StatelessDecoderTest, DecodeWithMultipleDecodeStartTokenIds) {
  MockLiteRtRunner mock_runner;
  EXPECT_CALL(mock_runner, CreateInputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        buffers.push_back(CreateTestTensorBuffer(6, sizeof(int32_t)));
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        return buffers;
      });
  EXPECT_CALL(mock_runner, CreateOutputBuffers(_))
      .WillOnce([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(30, sizeof(float)));
        return buffers;
      });

  constexpr int kStopTokenId = 4;
  std::vector<int32_t> first_run_tokens;
  size_t run_count = 0;

  EXPECT_CALL(mock_runner, Run("decode", _, _))
      .WillRepeatedly([&first_run_tokens, &run_count](
                          absl::string_view,
                          absl::Span<const ::litert::TensorBuffer> inputs,
                          absl::Span<const ::litert::TensorBuffer> outputs)
                          -> absl::Status {
        if (run_count == 0) {
          first_run_tokens.resize(6);
          auto res =
              const_cast<::litert::TensorBuffer&>(inputs[1]).Read<int32_t>(
                  absl::MakeSpan(first_run_tokens));
          if (!res) return absl::InternalError("Read failed");
        }
        std::vector<float> logits(30, 0.0f);
        // Start sequence has 3 tokens (indices 0, 1, 2), so first decode step
        // reads logits at index 2.
        if (run_count == 0) {
          logits[2 * 5 + 3] = 1.0f;  // Emits token 3
        } else {
          logits[3 * 5 + kStopTokenId] = 1.0f;  // Emits stop token 4
        }
        run_count++;
        auto res = const_cast<::litert::TensorBuffer&>(outputs[0])
                       .Write<float>(absl::MakeConstSpan(logits));
        if (!res) return absl::InternalError("Write failed");
        return absl::OkStatus();
      });

  ASSERT_OK_AND_ASSIGN(
      auto decoder,
      StatelessDecoder::Create(&mock_runner,
                               /*decode_start_token_ids=*/{10, 11, 12},
                               /*decode_stop_token_id=*/kStopTokenId));

  std::vector<::litert::TensorBuffer> encoder_outputs;
  encoder_outputs.push_back(CreateTestTensorBuffer(16, sizeof(float)));
  ASSERT_OK_AND_ASSIGN(auto decoded_tokens, decoder->Decode(encoder_outputs));

  ASSERT_EQ(first_run_tokens.size(), 6);
  EXPECT_EQ(first_run_tokens[0], 10);
  EXPECT_EQ(first_run_tokens[1], 11);
  EXPECT_EQ(first_run_tokens[2], 12);
  EXPECT_EQ(run_count, 2);
  ASSERT_EQ(decoded_tokens.size(), 1);
  EXPECT_EQ(decoded_tokens[0].token_id, 3);
}

TEST(StatelessDecoderTest, CreateWithInvalidDecodeStartTokenIdsFails) {
  MockLiteRtRunner mock_runner;
  EXPECT_CALL(mock_runner, CreateInputBuffers(_))
      .WillRepeatedly([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        buffers.push_back(CreateTestTensorBuffer(3, sizeof(int32_t)));
        buffers.push_back(CreateTestTensorBuffer(16, sizeof(float)));
        return buffers;
      });
  EXPECT_CALL(mock_runner, CreateOutputBuffers(_))
      .WillRepeatedly([](absl::string_view) {
        std::vector<::litert::TensorBuffer> buffers;
        buffers.push_back(CreateTestTensorBuffer(15, sizeof(float)));
        return buffers;
      });

  EXPECT_FALSE(
      StatelessDecoder::Create(&mock_runner, /*decode_start_token_ids=*/{-1})
          .ok());
  EXPECT_FALSE(StatelessDecoder::Create(&mock_runner,
                                        /*decode_start_token_ids=*/{1, 2, 3})
                   .ok());
}

}  // namespace
}  // namespace litert::omni::asr
