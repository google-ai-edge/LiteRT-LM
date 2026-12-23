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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_IO_TYPES_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_IO_TYPES_H_

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace litert::omni {

// Default input audio sample rate in Hz across Omni sessions (e.g. ASR,
// Any2Any).
inline constexpr int kDefaultInputSampleRateHz = 16000;

// Sentinel input indicating the end of the input stream.
struct EndOfInput {};

// Sentinel input indicating the end of a single user input turn in a multi-turn
// conversational session.
struct EndOfInputTurn {};

// Text input payload for TTS synthesis or image generation prompts.
struct TextInput {
  std::string text;
};

// Audio input metadata for ASR transcription applied to all following
// AudioInput until another AudioInputMetadata is pushed.
struct AudioInputMetadata {
  int sample_rate_hz = kDefaultInputSampleRateHz;
  int num_channels = 1;
};

// Audio input payload for ASR transcription.
struct AudioInput {
  std::vector<float> pcm_samples;
};

// Image input payload for multimodal (Any2Any / VLM) sessions.
// Holds either encoded image bytes (e.g., PNG/JPEG when width == 0 &&
// height == 0) or decoded interleaved RGB888 pixel bytes (when width > 0 &&
// height > 0).
//
// Unlike `AudioInputMetadata`, which specifies continuous sampling parameters
// across subsequent `AudioInput` chunks in an audio stream, we do not define a
// separate `ImageInputMetadata` because each image payload represents a
// distinct image or video frame that can have its own width, height, and
// channels.
struct ImageInput {
  std::vector<uint8_t> image_bytes;
  int width = 0;
  int height = 0;
  int channels = 3;
};

// Precomputed initial denoiser latent slice in planar NCHW float32 layout
// `[channels, grid_h, grid_w]` (extracted from a `(K, C, H/16, W/16)` `.npy`
// tensor via `--init_latent_path`).
struct InitLatentTensor {
  // Original `.npy` tensor shape `(K, C, Hg, Wg)` for shape-mismatch errors.
  std::vector<int64_t> source_shape;
  int channels = 0;
  int grid_h = 0;
  int grid_w = 0;
  // Shared immutable NCHW buffer so repeated images and downstream stages do
  // not deep-copy large latent slices.
  std::shared_ptr<const std::vector<float>> nchw_data;
};

// Image generation metadata applied to all following TextInput prompts until
// another ImageGenInputMetadata is pushed.
struct ImageGenInputMetadata {
  int width = 512;
  int height = 512;
  int num_inference_steps = 4;
  uint64_t seed = 42;
  // When true, `seed` was explicitly requested (including `seed == 0`) and must
  // not fall back to a model's `default_seed`.
  bool has_explicit_seed = false;
  // Optional precomputed initial latent slice (NCHW `[C, H/16, W/16]`). When
  // set, denoisers validate its shape and transpose it to packed layout instead
  // of sampling Gaussian noise from `seed`.
  std::optional<InitLatentTensor> init_latent;
  // When true, the Text-to-Image pipeline attaches the final denoised packed
  // latents (after the last step, before VAE BN denormalization and unpatchify)
  // onto `ImageOutput`. False by default so no extra copy or read occurs.
  bool capture_final_latent = false;
  // Optional root directory for per-graph NPY stage dumps (`--stage_dump_dir`).
  // Empty by default so no extra reads, copies, or disk writes occur.
  std::string stage_dump_dir;
  int stage_dump_image_index = 0;
};

// Unified input variant for InputSource. Note that `EndOfInput` is the first
// alternative, so a default-constructed `Input` represents `EndOfInput`.
using Input =
    std::variant<EndOfInput, EndOfInputTurn, TextInput, AudioInputMetadata,
                 AudioInput, ImageInput, ImageGenInputMetadata>;

// Sentinel output indicating the end of the output stream.
// TODO(b/538727793): Define synchronous/streaming `EndOfOutput` semantics.
// Currently sessions signal end-of-stream via `absl::OutOfRangeError`. Note
// that `EndOfOutput` is the first alternative of `Output`, so a
// default-constructed `Output` represents `EndOfOutput`.
struct EndOfOutput {};

// Sentinel output indicating the end of a single conversational output turn in
// a multi-turn interactive session.
struct EndOfOutputTurn {};

// Generic text output payload for ASR transcription or text generation.
struct TextOutput {
  // Stable text that will no longer change. Only contains newly confirmed
  // text since the last output.
  std::string confirmed_text;
  // Unstable hypothesis text from the tail of the current window.
  std::string unconfirmed_text;
};

// Generic audio synthesis output payload for vocoder and audio output.
struct AudioOutput {
  std::vector<float> pcm_samples;
  int sample_rate_hz = 24000;
};

// Sub-stage latency breakdown (milliseconds) for a single text-encoder
// invocation across single-shard (`TextEncoderStage`) and sharded
// (`KleinTextEncoderStage`, `Flux3TextEncoderStage`) pipelines.
struct TextEncodeTimingBreakdown {
  std::string stage;
  double tokenize_ms = 0.0;
  double embed_ms = 0.0;
  double mask_ms = 0.0;
  // Inter-shard hidden-state transfer duration from shard `s - 1` to shard `s`
  // (`num_shards - 1` entries; empty for single-shard encoders).
  std::vector<double> handover_ms;
  // Per-engine `Run()` duration (`num_shards` entries; 2 entries when a
  // single-shard encoder also runs a negative prompt pass).
  std::vector<double> shard_run_ms;
  double fetch_ms = 0.0;
  double total_ms = 0.0;
  bool mask_updated = false;
  // Per-shard device-resident buffer sharing flags (`num_shards` entries;
  // empty for single-shard encoders).
  std::vector<bool> mask_shared;
  std::vector<bool> hidden_linked;
};

// Per-image stage timing metrics for Text-to-Image pipelines (milliseconds).
struct ImageGenTiming {
  int img_size = 0;
  int steps = 0;
  uint64_t seed = 0;
  double text_encode_ms = 0.0;
  std::optional<TextEncodeTimingBreakdown> text_encode_breakdown;
  std::vector<double> denoise_step_ms;
  double vae_decode_ms = 0.0;
  double total_ms = 0.0;
  // Monotonic timestamp captured at the start of text encoding for computing
  // end-to-end `total_ms` (text encoding start to RGB8 buffer ready).
  std::chrono::steady_clock::time_point pipeline_start = {};
  bool has_pipeline_start = false;
};

// Captured denoised packed latents `[grid_h * grid_w, channels]` after the
// last denoising step and before VAE BN denormalization and unpatchify.
struct FinalLatentTensor {
  int channels = 0;
  int grid_h = 0;
  int grid_w = 0;
  std::vector<float> packed_data;
};

// Generic image generation output payload in interleaved RGB888 format
// (height x width x channels).
struct ImageOutput {
  std::vector<uint8_t> rgb_data;
  int width = 0;
  int height = 0;
  int channels = 3;
  std::optional<ImageGenTiming> timing;
  std::optional<FinalLatentTensor> final_latent;
};

// Unified output variant for OmniSession and output stages.
using Output = std::variant<EndOfOutput, EndOfOutputTurn, TextOutput,
                            AudioOutput, ImageOutput>;

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_IO_TYPES_H_
