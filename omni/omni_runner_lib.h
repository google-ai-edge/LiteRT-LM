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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_OMNI_RUNNER_LIB_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_OMNI_RUNNER_LIB_H_

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <optional>
#include <ostream>
#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "omni/base/io_types.h"

namespace litert::omni {

// Configuration options for running the LiteRT-Omni CLI runner workflow.
struct OmniRunnerOptions {
  // Common engine options.
  std::string model_name;
  std::string model_path;
  std::string backend = "cpu";
  // Optional GPU precision override ("", "fp16", "fp16_32", "fp32").
  std::string gpu_precision;
  int num_threads = 4;
  std::string cache_dir = "/tmp/omni_cache";
  std::string litert_dispatch_lib_dir;
  bool npu_allow_cpu_fallback = false;

  // Input & output options.
  std::string audio_path;
  std::string image_path;
  std::string text;
  std::string output_path;

  // Any-to-Any session options.
  bool generate_audio = false;
  bool generate_image = false;
  std::optional<std::string> system_prompt;
  std::optional<int> max_new_tokens;
  std::optional<int> max_tts_tokens;
  std::optional<float> temperature;
  std::optional<float> tts_temperature;
  std::optional<int> tts_top_k;
  std::optional<float> cfg_weight;
  std::optional<float> image_temperature;

  // ASR session options.
  float overlap_ratio = 0.4f;
  std::string text_merger_type = "timestamp";

  // TTS / Any-to-Any voice & language options. When `language` is empty, TTS
  // models default to "en-US" and Any-to-Any models use the embedded metadata
  // default.
  std::string language;
  std::string voice;

  // Text-to-Image / Any-to-Any image generation options.
  int img_size = 0;
  int steps = 4;
  uint64_t seed = 42;
  std::string init_latent_path;
  std::string final_latent_path;
  std::string stage_dump_dir;
  int num_images = 1;
  std::string prompts_file;
};

// Formats the output path for image `image_index` out of `num_images`:
// returns `base_path` (or `default_path` if empty) when `num_images <= 1`, and
// `<parent>/<stem>_<iii><ext>` (3-digit zero-padded, defaulting extension to
// `default_ext` when absent) when `num_images > 1`.
std::string FormatIndexedOutputPath(
    absl::string_view base_path, int num_images, size_t image_index,
    absl::string_view default_path = "/tmp/omni_output.png",
    absl::string_view default_ext = ".png");

// Formats a single-line `OMNI_T2I_CONFIG {...}` JSON startup report for
// Text-to-Image runs. `nvidia_env` holds sorted `LITERT_NVIDIA_*` variables.
std::string FormatOmniT2iConfigLine(
    const OmniRunnerOptions& options, absl::string_view resolved_model_name,
    absl::string_view resolved_model_path,
    const std::map<std::string, std::string>& nvidia_env);

// Formats a single-line `OMNI_T2I_TIMING {...}` JSON report for stdout.
std::string FormatOmniT2iTimingLine(const ImageGenTiming& timing,
                                    double init_ms);

// Executes the Omni runner workflow for `options` against models registered in
// `OmniRegistry`, writing user-facing output and summaries to `out`.
absl::Status RunOmniRunner(const OmniRunnerOptions& options,
                           std::ostream& out = std::cout);

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_OMNI_RUNNER_LIB_H_
