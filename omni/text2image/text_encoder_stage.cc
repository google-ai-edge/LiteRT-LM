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

#include "omni/text2image/text_encoder_stage.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ratio>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/vendors/nvidia/cache_layout.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/nvidia_cuda_copy.h"
#include "omni/base/nvidia_npu.h"
#include "omni/base/stage.h"
#include "omni/text2image/prompt_source.h"
#include "omni/text2image/stage_dump.h"
#include "omni/utils/tensor_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::text2image {
namespace {

struct FramedTokens {
  std::vector<int32_t> input_ids;
  std::vector<int32_t> attention_mask;
  int active_len = 0;
};

struct EncodedPrompt {
  std::vector<float> embeds;
  const DeviceBufferHandover* device_target = nullptr;
  DeviceBufferHandover::Lease device_lease;
  DeviceBufferHandover::FlightToken flight_token;
  int active_len = 0;
  double tokenize_ms = 0.0;
  double embed_ms = 0.0;
  double run_ms = 0.0;
  double fetch_ms = 0.0;
};

double DurationMs(std::chrono::steady_clock::time_point start,
                  std::chrono::steady_clock::time_point end) {
  return std::max(
      0.0, std::chrono::duration<double, std::milli>(end - start).count());
}

std::string QuoteJsonString(absl::string_view value) {
  std::string out;
  out.reserve(value.size() + 2);
  out.push_back('"');
  for (unsigned char c : value) {
    switch (c) {
      case '"':
        out.append("\\\"");
        break;
      case '\\':
        out.append("\\\\");
        break;
      case '\b':
        out.append("\\b");
        break;
      case '\f':
        out.append("\\f");
        break;
      case '\n':
        out.append("\\n");
        break;
      case '\r':
        out.append("\\r");
        break;
      case '\t':
        out.append("\\t");
        break;
      default:
        if (c < 0x20) {
          absl::StrAppendFormat(&out, "\\u%04x", static_cast<unsigned int>(c));
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

std::string FormatDoubleArray(absl::Span<const double> values) {
  std::string out;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      out.push_back(',');
    }
    absl::StrAppendFormat(&out, "%.3f", std::max(0.0, values[i]));
  }
  return out;
}

std::string FormatBoolArray(const std::vector<bool>& values) {
  std::string out;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      out.push_back(',');
    }
    out.append(values[i] ? "true" : "false");
  }
  return out;
}

// Verifies that `config.seq_len` leaves room for at least one user token after
// accounting for prefix and suffix framing tokens.
absl::Status ValidateSeqLen(const TextEncoderStage::Config& config) {
  const int min_framing_tokens = static_cast<int>(
      config.prefix_token_ids.size() + config.suffix_token_ids.size());
  if (config.seq_len <= min_framing_tokens) {
    return absl::InvalidArgumentError(
        absl::StrCat("seq_len (", config.seq_len,
                     ") must be greater than framing token count (",
                     min_framing_tokens, ")."));
  }
  return absl::OkStatus();
}

// Wraps `user_token_ids` with the configured prefix/suffix tokens, truncates
// excess user tokens to fit `config.seq_len`, and right-pads with
// `config.pad_token_id` while building the matching attention mask.
absl::StatusOr<FramedTokens> FrameAndPadPromptTokens(
    absl::Span<const int> user_token_ids,
    const TextEncoderStage::Config& config) {
  ABSL_RETURN_IF_ERROR(ValidateSeqLen(config));
  const int min_framing_tokens = static_cast<int>(
      config.prefix_token_ids.size() + config.suffix_token_ids.size());

  const size_t max_user_tokens =
      static_cast<size_t>(config.seq_len - min_framing_tokens);
  const size_t kept_user_tokens =
      std::min(user_token_ids.size(), max_user_tokens);
  if (user_token_ids.size() > max_user_tokens) {
    ABSL_LOG_EVERY_N_SEC(WARNING, 10)
        << "Prompt token count (" << user_token_ids.size()
        << ") exceeds maximum user token capacity (" << max_user_tokens
        << "); truncating to " << kept_user_tokens << " tokens.";
  }
  const size_t active_len = config.prefix_token_ids.size() + kept_user_tokens +
                            config.suffix_token_ids.size();

  FramedTokens framed{
      .input_ids = std::vector<int32_t>(config.seq_len, config.pad_token_id),
      .attention_mask = std::vector<int32_t>(config.seq_len, 0),
      .active_len = static_cast<int>(active_len),
  };

  size_t pos = 0;
  for (int32_t id : config.prefix_token_ids) {
    framed.input_ids[pos++] = id;
  }
  for (size_t i = 0; i < kept_user_tokens; ++i) {
    framed.input_ids[pos++] = static_cast<int32_t>(user_token_ids[i]);
  }
  for (int32_t id : config.suffix_token_ids) {
    framed.input_ids[pos++] = id;
  }
  for (size_t i = 0; i < active_len; ++i) {
    framed.attention_mask[i] = 1;
  }

  return framed;
}

// Checks that `buffer` has an Int32 or Int64 element type and an exact capacity
// of `seq_len` elements.
absl::Status ValidateTokenInputBuffer(const TensorBuffer& buffer, int seq_len,
                                      absl::string_view buffer_name) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType tensor_type,
                          buffer.TensorType());
  const ElementType element_type = tensor_type.ElementType();
  size_t elem_size = 0;
  if (element_type == ElementType::Int32) {
    elem_size = sizeof(int32_t);
  } else if (element_type == ElementType::Int64) {
    elem_size = sizeof(int64_t);
  } else {
    return absl::InvalidArgumentError(absl::StrFormat(
        "TextEncoderStage %s buffer element type must be Int32 or Int64.",
        buffer_name));
  }
  LITERT_ASSIGN_OR_RETURN(const size_t num_elements,
                          tensor_type.Layout().NumElements());
  LITERT_ASSIGN_OR_RETURN(const size_t packed_size, buffer.PackedSize());
  const size_t expected_elements = static_cast<size_t>(seq_len);
  if (num_elements != expected_elements ||
      packed_size != expected_elements * elem_size) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "TextEncoderStage %s buffer capacity (%d elements, %d bytes) does not "
        "match seq_len (%d).",
        buffer_name, num_elements, packed_size, seq_len));
  }
  return absl::OkStatus();
}

// Validates that `input_buffers` contains distinct, in-bounds token buffers for
// `input_ids` and `attention_mask` sized to `config.seq_len`.
absl::Status ValidateInputBuffersAndIndices(
    const std::vector<TensorBuffer>& input_buffers,
    const TextEncoderStage::Config& config) {
  const auto& input_indices = config.input_indices;
  if (input_buffers.size() < 2) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "TextEncoderStage expected at least 2 input buffers, got %d",
        input_buffers.size()));
  }
  if (input_indices.input_ids >= input_buffers.size() ||
      input_indices.attention_mask >= input_buffers.size()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "TextEncoderStage input indices (%d, %d) out of bounds for %d "
        "input buffers",
        input_indices.input_ids, input_indices.attention_mask,
        input_buffers.size()));
  }
  if (input_indices.input_ids == input_indices.attention_mask) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "TextEncoderStage input_ids and attention_mask indices must be "
        "distinct, got %d",
        input_indices.input_ids));
  }
  ABSL_RETURN_IF_ERROR(ValidateTokenInputBuffer(
      input_buffers[input_indices.input_ids], config.seq_len, "input_ids"));
  ABSL_RETURN_IF_ERROR(
      ValidateTokenInputBuffer(input_buffers[input_indices.attention_mask],
                               config.seq_len, "attention_mask"));
  return absl::OkStatus();
}

// Tokenizes `text` with `config.prompt_prefix`, frames and pads the tokens,
// runs the text encoder `runner`, and reads back the resulting float embeddings
// and active (unpadded) token count.
absl::StatusOr<EncodedPrompt> EncodePrompt(
    absl::string_view text, const TextEncoderStage::Config& config,
    support::Tokenizer& tokenizer, LiteRtRunner& runner,
    absl::Span<TensorBuffer> input_buffers,
    absl::Span<TensorBuffer> output_buffers,
    DeviceBufferHandover* absl_nullable handover = nullptr,
    const NvidiaDeviceCopyOps* absl_nullable device_copy_ops = nullptr,
    LiteRtTensorBufferType device_resident_buffer_type =
        ::litert::nvidia::kNvidiaCudaTensorBufferType) {
  const auto t0 = std::chrono::steady_clock::now();
  ABSL_ASSIGN_OR_RETURN(
      std::vector<int> user_tokens,
      tokenizer.TextToTokenIds(absl::StrCat(config.prompt_prefix, text)));
  ABSL_ASSIGN_OR_RETURN(FramedTokens framed,
                        FrameAndPadPromptTokens(user_tokens, config));
  const auto t1 = std::chrono::steady_clock::now();
  ABSL_RETURN_IF_ERROR(
      WriteIntTensorBuffer(input_buffers[config.input_indices.input_ids],
                           absl::MakeConstSpan(framed.input_ids)));
  ABSL_RETURN_IF_ERROR(
      WriteIntTensorBuffer(input_buffers[config.input_indices.attention_mask],
                           absl::MakeConstSpan(framed.attention_mask)));
  const auto t2 = std::chrono::steady_clock::now();
  ABSL_RETURN_IF_ERROR(runner.Run("", input_buffers, output_buffers));
  const auto t3 = std::chrono::steady_clock::now();

  TensorBuffer& final_output = output_buffers[0];
  LITERT_ASSIGN_OR_RETURN(const size_t out_bytes, final_output.PackedSize());
  ABSL_DCHECK_GE(out_bytes, sizeof(float));
  ABSL_DCHECK_EQ(out_bytes % sizeof(float), 0u);
  EncodedPrompt encoded;
  bool copied_on_device = false;
  if (handover != nullptr && device_copy_ops != nullptr) {
    if (DeviceBufferHandover::Lease lease = handover->TryAcquireLease();
        lease != nullptr) {
      if (CopyDeviceTensorToDeviceTensor(final_output, handover->buffer(),
                                         out_bytes, *device_copy_ops,
                                         device_resident_buffer_type)) {
        encoded.device_target = handover;
        encoded.device_lease = std::move(lease);
        copied_on_device = true;
      } else {
        // Acquire the host-flight token before dropping the failed lease so the
        // in-flight count never transiently drops to 0.
        encoded.flight_token = handover->TrackHostPrompt();
      }
    }
  }
  if (!copied_on_device) {
    if (encoded.flight_token == nullptr && handover != nullptr) {
      encoded.flight_token = handover->TrackHostPrompt();
    }
    encoded.embeds.assign(out_bytes / sizeof(float), 0.0f);
    LITERT_RETURN_IF_ERROR(
        final_output.Read<float>(absl::MakeSpan(encoded.embeds)));
  }
  const auto t4 = std::chrono::steady_clock::now();
  encoded.active_len = framed.active_len;
  encoded.tokenize_ms = DurationMs(t0, t1);
  encoded.embed_ms = DurationMs(t1, t2);
  encoded.run_ms = DurationMs(t2, t3);
  encoded.fetch_ms = DurationMs(t3, t4);
  return encoded;
}

}  // namespace

std::string FormatTextEncodeTimingLine(
    const TextEncodeTimingBreakdown& breakdown) {
  return absl::StrFormat(
      "OMNI_T2I_TEXT_ENCODE_TIMING "
      "{\"stage\":%s,\"tokenize_ms\":%.3f,\"embed_ms\":%.3f,"
      "\"mask_ms\":%.3f,\"handover_ms\":[%s],\"shard_run_ms\":[%s],"
      "\"fetch_ms\":%.3f,\"total_ms\":%.3f,\"mask_updated\":%s,"
      "\"mask_shared\":[%s],\"hidden_linked\":[%s]}",
      QuoteJsonString(breakdown.stage), std::max(0.0, breakdown.tokenize_ms),
      std::max(0.0, breakdown.embed_ms), std::max(0.0, breakdown.mask_ms),
      FormatDoubleArray(breakdown.handover_ms),
      FormatDoubleArray(breakdown.shard_run_ms),
      std::max(0.0, breakdown.fetch_ms), std::max(0.0, breakdown.total_ms),
      breakdown.mask_updated ? "true" : "false",
      FormatBoolArray(breakdown.mask_shared),
      FormatBoolArray(breakdown.hidden_linked));
}

absl::StatusOr<std::unique_ptr<TextEncoderStage>> TextEncoderStage::Create(
    Stage<Text2ImagePrompt>* absl_nonnull prompt_source,
    std::unique_ptr<support::Tokenizer> absl_nullable tokenizer,
    std::unique_ptr<LiteRtRunner> absl_nullable runner, const Config& config) {
  ABSL_RETURN_IF_ERROR(ValidateSeqLen(config));
  if (tokenizer == nullptr) {
    return absl::InvalidArgumentError(
        "TextEncoderStage tokenizer must not be null.");
  }
  if (runner == nullptr) {
    return absl::InvalidArgumentError(
        "TextEncoderStage runner must not be null.");
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> input_buffers,
                        runner->CreateInputBuffers(""));
  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> output_buffers,
                        runner->CreateOutputBuffers(""));

  ABSL_RETURN_IF_ERROR(ValidateInputBuffersAndIndices(input_buffers, config));

  if (output_buffers.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrFormat("TextEncoderStage expected 1 output buffer, got %d.",
                        output_buffers.size()));
  }
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType out_type,
                          output_buffers[0].TensorType());
  if (out_type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError(
        "TextEncoderStage output buffer element type must be Float32.");
  }
  LITERT_ASSIGN_OR_RETURN(const size_t out_bytes,
                          output_buffers[0].PackedSize());
  if (out_bytes < sizeof(float) || out_bytes % sizeof(float) != 0) {
    return absl::InvalidArgumentError(
        "TextEncoderStage output buffer is empty or not a multiple of "
        "sizeof(float).");
  }

  return absl::WrapUnique(new TextEncoderStage(
      prompt_source, std::move(tokenizer), std::move(runner),
      std::move(input_buffers), std::move(output_buffers), config));
}

TextEncoderStage::TextEncoderStage(
    Stage<Text2ImagePrompt>* absl_nonnull prompt_source,
    std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::unique_ptr<LiteRtRunner> absl_nonnull runner,
    std::vector<TensorBuffer> input_buffers,
    std::vector<TensorBuffer> output_buffers, Config config)
    : prompt_source_(*prompt_source),
      tokenizer_(std::move(tokenizer)),
      runner_(std::move(runner)),
      input_buffers_(std::move(input_buffers)),
      output_buffers_(std::move(output_buffers)),
      config_(std::move(config)) {}

bool TextEncoderStage::TryLinkPromptEmbedsTarget(
    std::shared_ptr<DeviceBufferHandover> handover,
    const NvidiaDeviceCopyOps* absl_nullable device_copy_ops,
    LiteRtTensorBufferType device_resident_buffer_type) {
  if (config_.encode_negative_prompt || !IsNvidiaOmniDeviceResidentEnabled() ||
      handover == nullptr) {
    return false;
  }
  const NvidiaDeviceCopyOps* ops = device_copy_ops != nullptr
                                       ? device_copy_ops
                                       : &GetDefaultNvidiaDeviceCopyOps();
  if (!ops->Available()) {
    return false;
  }
  auto out_type = output_buffers_[0].TensorType();
  auto dst_type = handover->buffer().TensorType();
  if (!out_type.HasValue() || !dst_type.HasValue() ||
      out_type->ElementType() != ElementType::Float32 ||
      dst_type->ElementType() != ElementType::Float32) {
    return false;
  }
  auto out_bytes = output_buffers_[0].PackedSize();
  auto dst_bytes = handover->buffer().PackedSize();
  if (!out_bytes.HasValue() || !dst_bytes.HasValue() ||
      *out_bytes != *dst_bytes || *out_bytes == 0) {
    return false;
  }
  if (TryGetDeviceBufferAddress(output_buffers_[0], *out_bytes,
                                device_resident_buffer_type) == 0 ||
      TryGetDeviceBufferAddress(handover->buffer(), *dst_bytes,
                                device_resident_buffer_type) == 0) {
    return false;
  }
  prompt_embeds_handover_ = std::move(handover);
  device_copy_ops_ = ops;
  device_resident_buffer_type_ = device_resident_buffer_type;
  return true;
}

bool TextEncoderStage::NeedScheduleInternal() const {
  return prompt_source_.HasOutput();
}

absl::Status TextEncoderStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  auto prompt = prompt_source_.GetOutput();
  if (absl::IsNotFound(prompt.status())) {
    return absl::OkStatus();
  }
  if (!prompt.ok()) {
    return prompt.status();
  }
  const auto encode_start = std::chrono::steady_clock::now();
  const Text2ImagePrompt& prompt_req = *prompt;

  std::shared_ptr<StageDumpContext> stage_dump;
  if (!prompt_req.metadata.stage_dump_dir.empty()) {
    stage_dump = std::make_shared<StageDumpContext>(
        prompt_req.metadata.stage_dump_dir,
        prompt_req.metadata.stage_dump_image_index);
  }
  const absl::string_view dump_resource =
      config_.stage_dump_resource_name.empty()
          ? absl::string_view("flux2_textenc")
          : absl::string_view(config_.stage_dump_resource_name);

  TextEncodeTimingBreakdown breakdown;
  breakdown.stage = "text_encoder";

  TextEncoderOutput output;
  output.metadata = prompt_req.metadata;
  ABSL_ASSIGN_OR_RETURN(
      EncodedPrompt encoded_prompt,
      EncodePrompt(
          prompt_req.text, config_, *tokenizer_, *runner_,
          absl::MakeSpan(input_buffers_), absl::MakeSpan(output_buffers_),
          config_.encode_negative_prompt ? nullptr
                                         : prompt_embeds_handover_.get(),
          device_copy_ops_, device_resident_buffer_type_));
  breakdown.tokenize_ms += encoded_prompt.tokenize_ms;
  breakdown.embed_ms += encoded_prompt.embed_ms;
  breakdown.shard_run_ms.push_back(encoded_prompt.run_ms);
  breakdown.fetch_ms += encoded_prompt.fetch_ms;
  output.prompt_embeds = std::move(encoded_prompt.embeds);
  output.prompt_embeds_device_target = encoded_prompt.device_target;
  output.prompt_embeds_device_lease = std::move(encoded_prompt.device_lease);
  output.prompt_embeds_flight_token = std::move(encoded_prompt.flight_token);
  if (prompt_embeds_handover_ != nullptr &&
      output.prompt_embeds_device_lease == nullptr &&
      output.prompt_embeds_flight_token == nullptr) {
    output.prompt_embeds_flight_token =
        prompt_embeds_handover_->TrackHostPrompt();
  }
  output.active_len = encoded_prompt.active_len;
  if (stage_dump != nullptr && config_.encode_negative_prompt) {
    ABSL_RETURN_IF_ERROR(stage_dump->DumpGraphOutputs(
        dump_resource, config_.stage_dump_output_names,
        absl::MakeSpan(output_buffers_)));
  }
  if (config_.encode_negative_prompt) {
    ABSL_ASSIGN_OR_RETURN(
        EncodedPrompt encoded_negative,
        EncodePrompt(config_.negative_prompt, config_, *tokenizer_, *runner_,
                     absl::MakeSpan(input_buffers_),
                     absl::MakeSpan(output_buffers_)));
    breakdown.tokenize_ms += encoded_negative.tokenize_ms;
    breakdown.embed_ms += encoded_negative.embed_ms;
    breakdown.shard_run_ms.push_back(encoded_negative.run_ms);
    breakdown.fetch_ms += encoded_negative.fetch_ms;
    output.negative_prompt_embeds = std::move(encoded_negative.embeds);
    output.negative_active_len = encoded_negative.active_len;
    if (stage_dump != nullptr) {
      ABSL_RETURN_IF_ERROR(stage_dump->DumpGraphOutputs(
          dump_resource, config_.stage_dump_output_names,
          absl::MakeSpan(output_buffers_)));
    }
  }

  const auto encode_end = std::chrono::steady_clock::now();
  if (stage_dump != nullptr && !config_.encode_negative_prompt) {
    ABSL_RETURN_IF_ERROR(stage_dump->DumpGraphOutputs(
        dump_resource, config_.stage_dump_output_names,
        absl::MakeSpan(output_buffers_)));
  }
  const double total_ms = DurationMs(encode_start, encode_end);
  breakdown.total_ms = total_ms;
  ABSL_LOG(INFO) << FormatTextEncodeTimingLine(breakdown);

  ImageGenTiming timing;
  timing.text_encode_ms = total_ms;
  timing.text_encode_breakdown = std::move(breakdown);
  timing.pipeline_start = encode_start;
  timing.has_pipeline_start = true;
  output.timing = std::move(timing);
  output.stage_dump = std::move(stage_dump);

  PushOutput(std::move(output));
  return absl::OkStatus();
}

}  // namespace litert::omni::text2image
