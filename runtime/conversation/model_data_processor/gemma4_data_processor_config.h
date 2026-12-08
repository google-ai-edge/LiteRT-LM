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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_GEMMA4_DATA_PROCESSOR_CONFIG_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_GEMMA4_DATA_PROCESSOR_CONFIG_H_

#include <optional>
#include <string>
#include <vector>

namespace litert::lm {

// Config for Gemma4DataProcessor.
struct Gemma4DataProcessorConfig {
  // The constraint mode when constrained decoding is enabled.
  enum class ConstraintMode {
    kUnspecified,
    // Both function call and text output are allowed.
    kTextAndOr,
    // Only function call is allowed.
    kFunctionCallOnly,
  };
  // The string for beginning of image token.
  std::string boi_token = "<|image>";
  // The string for end of image token.
  std::string eoi_token = "<image|>";

  // The patch width that the image preprocessor should patchify the image to.
  int patch_width = 16;
  // The patch height that the image preprocessor should patchify the image to.
  int patch_height = 16;

  // The maximum number of patches that the image preprocessor should patchify
  // the image to. If the number of patches that the patchified input image
  // would produce is more than this, the input image will be downsampled to the
  // max size that can fit the max number of patches, with respect to the aspect
  // ratio, before patchifying.
  int max_num_patches = 2520;

  // The pooling kernel size that the image preprocessor should use for
  // patchifying the image.
  int pooling_kernel_size = 3;

  // Whether to perform 2-stage sub-patch merging in the image preprocessor.
  // Only Gemma4 12B model uses this feature.
  bool merge_patches = false;

  // The string for beginning of audio token.
  std::string boa_token = "<|audio>";
  // The string for end of audio token.
  std::string eoa_token = "<audio|>";

  // Whether to skip the Mel spectrogram extraction.
  bool skip_mel_spectrogram_extraction = false;

  // Signifies the beginning of a tool call.
  std::string code_fence_start = "<|tool_call>";
  // Signifies the end of tool call.
  std::string code_fence_end = "<tool_call|>";
  std::string open_quote = "<|\"|>";
  std::string close_quote = "<|\"|>";
  std::string function_response_start = "<|tool_response>";
  // The start and end of the channel that the model may open at the start of
  // its turn, e.g. "<|channel>thought\n" and "<channel|>" for the thought
  // channel. Set from the channels in the model metadata. With LLGuidance tool
  // call constraints, the first token of each is a special token that text
  // can't match, so with the "none" tool choice the model still has to give a
  // visible answer after the channel. Empty disables this.
  std::string channel_start;
  std::string channel_end;
  // The syntax type of the tool call.
  std::string syntax_type = "fc";
  // Whether to escape the fence strings for regex matching.
  bool escape_fence_strings = true;
  // An optional regex to match each line of the tool code block.
  std::string tool_code_regex = "";
  // The constraint mode when constrained decoding is enabled. Default is
  // kTextAndOr.
  ConstraintMode constraint_mode = ConstraintMode::kTextAndOr;
  // If non-empty, restricts tool calling strictly to these function names.
  // Requires LLGuidance tool call constraints (the default); if FST
  // constraints are enabled via
  // --//build_config:enable_fst_constraints=true,
  // CreateConstraint() returns FailedPreconditionError.
  std::vector<std::string> allowed_function_names = {};
};

// Arguments for Gemma4DataProcessor.
struct Gemma4DataProcessorArguments {
  // The number of visual tokens that the the model can generate for a single
  // image. Can choose a budget of 70, 140, 280, 560, or 1120 tokens for Gemma4.
  // However, the actual available budgets depend on the max_num_patches in the
  // model config.
  //
  // The token budget directly controls how much an image is resized by
  // dictating the maximum number of initial image patches. The system generates
  // nine times as many patches as your selected budget. For example, a budget
  // of 280 tokens yields up to 2,520 patches (280 × 9), and which corresponds
  // to the max_patch_number in the config.
  //
  // See
  // https://ai.google.dev/gemma/docs/capabilities/vision#variable-resolution
  // for more details.
  //
  // If not set, the system will use the max_num_patches in the config to
  // determine the visual token budget.
  std::optional<int> visual_token_budget;

  // Whether to only dry run the media preprocessing, to count the tokens the
  // input consumes. See ModelDataProcessor::WithDryRun().
  bool dry_run = false;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_GEMMA4_DATA_PROCESSOR_CONFIG_H_
