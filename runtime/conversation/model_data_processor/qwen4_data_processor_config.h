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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_QWEN4_DATA_PROCESSOR_CONFIG_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_QWEN4_DATA_PROCESSOR_CONFIG_H_

#include <optional>
#include <string>

#include "runtime/proto/llm_metadata.pb.h"

namespace litert::lm {

// Config for Qwen4DataProcessor.
struct Qwen4DataProcessorConfig {
  // Optional start/end of image tokens emitted around each preprocessed image
  // when not already present in the rendered template text.
  std::string boi_token = "";
  std::string eoi_token = "";

  // ViT patchify configuration (defaults match Qwen4 `vision_config`: 16x16
  // patches, up to 2304 patches / 576 merged tokens, 2x2 spatial merge).
  int patch_width = 16;
  int patch_height = 16;
  int max_num_patches = 2304;
  int pooling_kernel_size = 2;

  // Total 16x16 patch budget across all temporal frame pairs of one video
  // (default 3072 patches = 768 merged visual tokens, matching HF
  // `Qwen3VLVideoProcessor`'s `max_video_tokens = 768`). Each pair's per-frame
  // patch budget is `video_max_num_patches / num_pairs`, clamped to
  // `[pooling_kernel_size^2, max_num_patches]`, so total tokens and memory stay
  // bounded as the frame count grows.
  int video_max_num_patches = 3072;

  // Frames per vision patch of the exported encoder. 2 means every encoder
  // signature takes `images` + `images_t1` (still images fill both with the
  // same frame; video passes frame pairs). 1 means a single folded `images`
  // input (still images only).
  int temporal_patch_size = 1;

  // When set, parses tool calls from model responses.
  std::optional<proto::ToolCallConfig> tool_call_config = std::nullopt;
};

struct Qwen4DataProcessorArguments {
  // Optional cap on visual tokens per image when patchifying is enabled.
  std::optional<int> visual_token_budget = std::nullopt;

  // Whether to only dry run the media preprocessing, to count the tokens the
  // input consumes. See ModelDataProcessor::WithDryRun().
  bool dry_run = false;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_QWEN4_DATA_PROCESSOR_CONFIG_H_
