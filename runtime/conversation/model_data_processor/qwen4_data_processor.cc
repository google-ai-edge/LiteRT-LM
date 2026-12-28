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

#include "runtime/conversation/model_data_processor/qwen4_data_processor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/tool_use/parser_utils.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/data_utils.h"
#include "runtime/conversation/model_data_processor/generic_data_processor.h"
#include "runtime/conversation/model_data_processor/model_data_processor.h"
#include "runtime/conversation/model_data_processor/multimodal_processor_helper.h"
#include "runtime/conversation/model_data_processor/qwen4_data_processor_config.h"
#include "runtime/engine/io_types.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "support/preprocessor/image_preprocessor.h"
#include "re2/re2.h"  // from @com_googlesource_code_re2

namespace litert::lm {
namespace {

// Matches Qwen4 `<|image_pad|>` placeholders as well as `<image>` and
// `<start_of_image>` fallback templates.
constexpr char kQwen4ImageTokenRegex[] =
    R"regex((<\|image_pad\|>|<image>|<start_of_image>))regex";

// Matches the `chat_template.jinja` rendering of one `{"type": "video"}` item.
// The whole triple is replaced, since each frame pair gets its own
// `<|vision_start|>...<|vision_end|>` block (see `Qwen4VideoInputExpander`).
constexpr char kQwen4VideoTokenRegex[] =
    R"regex((<\|vision_start\|><\|video_pad\|><\|vision_end\|>))regex";

// Splits the rendered prompt on image and video placeholders.
constexpr char kQwen4MediaDelimiterRegex[] =
    R"regex((<\|image_pad\|>|<image>|<start_of_image>|)regex"
    R"regex(<\|vision_start\|><\|video_pad\|><\|vision_end\|>))regex";

constexpr absl::string_view kVisionStart = "<|vision_start|>";
constexpr absl::string_view kVisionEnd = "<|vision_end|>";

// Frame rate assumed for video frames without a `timestamp`, matching the
// default sampling rate of the HF Qwen3-VL video processor.
constexpr double kDefaultVideoFps = 2.0;

// Qwen vision normalization: `(pixel / 255.0 - 0.5) / 0.5`.
constexpr float kQwen4NormalizationChannelValue = 0.5f;
constexpr float kQwen4NormalizationRescaleFactor = 1.0f / 255.0f;

// Expands a `{"type": "video"}` item (see LoadVideoFrames()) into Qwen4
// frame-pair inputs, matching HF `Qwen3VLProcessor`:
//
// *   frames `2k` and `2k + 1` form one temporal patch group, encoded in one
//     vision encoder call (`images` + `images_t1`, `temporal_patch_size = 2`);
//     an odd last frame is paired with itself;
// *   each group becomes `<{t:.1f} seconds><|vision_start|>[image]
//     <|vision_end|>`, where `t` is the mean timestamp of its two frames.
class Qwen4VideoInputExpander : public VideoInputExpander {
 public:
  Qwen4VideoInputExpander(ImagePreprocessor* image_preprocessor,
                          int temporal_patch_size, int video_max_num_patches)
      : image_preprocessor_(image_preprocessor),
        temporal_patch_size_(temporal_patch_size),
        video_max_num_patches_(video_max_num_patches) {}

  absl::StatusOr<std::vector<InputData>> ExpandVideo(
      const nlohmann::ordered_json& video_item,
      const VideoExpandContext& context) const override;

 private:
  ImagePreprocessor* image_preprocessor_;
  int temporal_patch_size_;
  int video_max_num_patches_;
};

absl::StatusOr<std::vector<InputData>> Qwen4VideoInputExpander::ExpandVideo(
    const nlohmann::ordered_json& video_item,
    const VideoExpandContext& context) const {
  if (temporal_patch_size_ != 2) {
    return absl::FailedPreconditionError(
        "This Qwen4 model does not support video input: its vision encoder "
        "takes a single frame (temporal_patch_size != 2). Re-export it with "
        "--vision_temporal_inputs.");
  }
  ABSL_ASSIGN_OR_RETURN(std::vector<VideoFrame> frames,
                        LoadVideoFrames(video_item, kDefaultVideoFps));

  // Derive per-frame preprocessing parameters from a video-level patch budget
  // (matching HF `Qwen3VLVideoProcessor`'s total T*H*W pixel cap), so token
  // count and memory stay bounded as the frame count grows.
  ImagePreprocessParameter frame_params = context.base_image_params;
  frame_params.SetDryRun(context.dry_run);
  if (frame_params.GetPatchifyConfig().has_value()) {
    const ImagePreprocessParameter::PatchifyConfig& base_patchify =
        *frame_params.GetPatchifyConfig();
    const int64_t patches_per_token =
        static_cast<int64_t>(base_patchify.pooling_kernel_size) *
        base_patchify.pooling_kernel_size;
    int64_t total_video_patches = video_max_num_patches_;
    if (context.visual_token_budget.has_value()) {
      if (*context.visual_token_budget <= 0) {
        return absl::InvalidArgumentError(
            "Visual token budget must be positive.");
      }
      total_video_patches = static_cast<int64_t>(*context.visual_token_budget) *
                            patches_per_token;
    }
    const int64_t num_pairs =
        (static_cast<int64_t>(frames.size()) + temporal_patch_size_ - 1) /
        temporal_patch_size_;
    const int64_t per_frame_patches = std::min<int64_t>(
        base_patchify.max_num_patches,
        std::max<int64_t>(patches_per_token, total_video_patches / num_pairs));
    frame_params.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
        .patch_width = base_patchify.patch_width,
        .patch_height = base_patchify.patch_height,
        .max_num_patches = static_cast<int>(per_frame_patches),
        .pooling_kernel_size = base_patchify.pooling_kernel_size,
        .emit_positions = base_patchify.emit_positions,
        .merge_patches = base_patchify.merge_patches,
    });
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<InputImage> images,
                        PreprocessVideoFrames(*image_preprocessor_, frames,
                                              frame_params,
                                              context.file_path_access));

  std::vector<InputData> inputs;
  inputs.reserve((images.size() + 1) / 2 * 3);
  for (size_t k = 0; k < images.size(); k += 2) {
    // HF pads an odd frame count with a copy of the last frame.
    const size_t k1 = std::min(k + 1, images.size() - 1);
    const double timestamp = (frames[k].timestamp + frames[k1].timestamp) / 2;
    std::optional<InputImage> pair;
    if (context.dry_run) {
      // A dry run only produces the patch positions, which a frame pair shares
      // with its first frame (there is no `images` tensor to pair).
      pair = std::move(images[k]);
    } else {
      ABSL_ASSIGN_OR_RETURN(pair,
                            CreateTemporalPairImage(images[k], images[k1]));
    }
    inputs.emplace_back(InputText(
        absl::StrFormat("<%.1f seconds>%s", timestamp, kVisionStart)));
    inputs.emplace_back(std::move(*pair));
    inputs.emplace_back(InputText(std::string(kVisionEnd)));
  }
  return inputs;
}

}  // namespace

absl::StatusOr<std::unique_ptr<ModelDataProcessor>> Qwen4DataProcessor::Create(
    Qwen4DataProcessorConfig config, std::optional<Preface> preface) {
  std::unique_ptr<RE2> tool_call_re = nullptr;
  std::unique_ptr<RE2> argument_re = nullptr;
  if (config.tool_call_config.has_value()) {
    ABSL_RETURN_IF_ERROR(
        GenericDataProcessor::ValidateToolCallConfig(*config.tool_call_config));
    const proto::ToolCallConfig::SyntaxConfigCase syntax_config_case =
        config.tool_call_config->syntax_config_case();
    if (syntax_config_case != proto::ToolCallConfig::kRegexSyntax &&
        syntax_config_case != proto::ToolCallConfig::SYNTAX_CONFIG_NOT_SET) {
      return absl::InvalidArgumentError(
          "Qwen4DataProcessor only supports regex_syntax.");
    }
    if (config.tool_call_config->has_regex_syntax()) {
      const auto& regex_syntax = config.tool_call_config->regex_syntax();
      tool_call_re = std::make_unique<RE2>(regex_syntax.tool_call_regex());
      if (!regex_syntax.argument_regex().empty()) {
        argument_re = std::make_unique<RE2>(regex_syntax.argument_regex());
      }
    }
  }

  return absl::WrapUnique(new Qwen4DataProcessor(
      std::move(config), std::move(preface), ImagePreprocessor::Create(),
      std::move(tool_call_re), std::move(argument_re)));
}

absl::StatusOr<std::vector<InputData>>
Qwen4DataProcessor::ToInputDataVectorImpl(
    const std::string& rendered_template_prompt,
    const nlohmann::ordered_json& messages,
    const Qwen4DataProcessorArguments& args) const {
  MultimodalPromptProcessingConfig multi_config{
      .delimiter_regex = kQwen4MediaDelimiterRegex,
      .image_token_regex = kQwen4ImageTokenRegex,
      .boi_token = config_.boi_token,
      .image_suffix = config_.eoi_token,
      // `<|vision_end|>` is already emitted as text by `chat_template.jinja`
      // (or via `eoi_token`), so do not inject `ExecutorVisionData::kEndToken`.
      .add_image_end = false,
      .video_token_regex = kQwen4VideoTokenRegex,
  };

  ImagePreprocessParameter image_params;
  image_params.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = config_.patch_width,
      .patch_height = config_.patch_height,
      .max_num_patches = config_.max_num_patches,
      .pooling_kernel_size = config_.pooling_kernel_size,
      // Explicitly emit `positions_xy`: the Qwen4 vision encoder reads it for
      // position embeddings and padding mask, and the session counts image
      // tokens from its patch count, which varies with the aspect ratio.
      .emit_positions = true,
      // Emit 32x32 super-patches so the vision encoder can reshape into Qwen's
      // 2x2 block-major 16x16 patch order for arbitrary aspect ratios.
      .merge_patches = true,
  });
  image_params.SetNormalizationConfig(
      ImagePreprocessParameter::NormalizationConfig{
          .mean = {kQwen4NormalizationChannelValue,
                   kQwen4NormalizationChannelValue,
                   kQwen4NormalizationChannelValue},
          .std = {kQwen4NormalizationChannelValue,
                  kQwen4NormalizationChannelValue,
                  kQwen4NormalizationChannelValue},
          .rescale_factor = kQwen4NormalizationRescaleFactor,
      });

  const Qwen4VideoInputExpander video_expander(image_preprocessor_.get(),
                                               config_.temporal_patch_size,
                                               config_.video_max_num_patches);
  ABSL_ASSIGN_OR_RETURN(
      std::vector<InputData> input_data,
      ProcessMultimodalPrompt(
          rendered_template_prompt, messages, image_preprocessor_.get(),
          /*audio_preprocessor=*/nullptr, multi_config,
          MultimodalPromptProcessingOptions{
              .image_params = std::move(image_params),
              .visual_token_budget = args.visual_token_budget,
              .dry_run = args.dry_run,
              .video_expander = &video_expander,
              .file_path_access = GetFilePathAccess(),
          }));
  if (config_.temporal_patch_size == 2) {
    ABSL_RETURN_IF_ERROR(AddRepeatedTemporalFrame(input_data));
  }
  return input_data;
}

absl::StatusOr<Message> Qwen4DataProcessor::ToMessageImpl(
    const Responses& responses, const Qwen4DataProcessorArguments& args) const {
  if (responses.GetTexts().empty()) {
    return absl::InternalError("No response text found.");
  }
  absl::string_view response_text = responses.GetTexts()[0];
  if (!config_.tool_call_config.has_value()) {
    return nlohmann::ordered_json::object(
        {{"role", "assistant"},
         {"content",
          nlohmann::ordered_json::array(
              {{{"type", "text"}, {"text", std::string(response_text)}}})}});
  }

  const auto& tool_call_config = *config_.tool_call_config;
  SyntaxType syntax_type = SyntaxType::kUnknown;
  ParserOptions options;
  options.return_error_on_parse_failure = ReturnErrorOnParseFailure();

  // Create() only accepts regex_syntax or an unset syntax_config.
  if (tool_call_config.has_regex_syntax()) {
    syntax_type = SyntaxType::kRegex;
    options.regex_options = RegexParserOptions{
        .tool_call_regex = tool_call_re_.get(),
        .argument_regex = argument_re_.get(),
    };
  }

  return ResponseTextToMessage(
      response_text, preface_, tool_call_config.fence_start(),
      tool_call_config.fence_end(), syntax_type, options);
}

}  // namespace litert::lm
