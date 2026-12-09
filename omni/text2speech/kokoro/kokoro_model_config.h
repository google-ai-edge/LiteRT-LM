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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2SPEECH_KOKORO_KOKORO_MODEL_CONFIG_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2SPEECH_KOKORO_KOKORO_MODEL_CONFIG_H_

#include <optional>
#include <string>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "runtime/executor/executor_settings_base.h"

namespace litert::omni::tts {

// Model-specific configuration settings for Kokoro-82M TTS.
struct KokoroModelConfig {
  // Voice profile name or filename (e.g., "af_heart", "af_bella",
  // "am_michael").
  std::string voice_name = "af_heart";
  // Language identifier or voice prefix (e.g., "en-us", "en-gb", "es", "fr-fr",
  // "hi", "it", "pt-br", "ja", "zh", "a", "b", "e", etc.).
  // If empty, auto-detected from voice_name (or defaults to "en-us").
  std::string language;
  // Optional explicit path/file to voice embedding. If empty, resolves from
  // voice_name.
  std::string voice_file;
  // Target sequence length bucket (0 = auto / load all available).
  int target_bucket = 0;
  // Deprecated: prefer `gpu_precision`.
  // If true, forces FP32 precision on GPU instead of FP16.
  bool force_fp32_on_gpu = false;
  // Optional explicit GPU precision override. When set, takes precedence over
  // `force_fp32_on_gpu`.
  std::optional<::litert::GpuOptions::Precision> gpu_precision;
  // Model filenames under model directory.
  std::string acoustic_file = "kokoro_acoustic.tflite";
  std::string vocoder_file = "kokoro_vocoder.tflite";
  // Optional explicit backend overrides for acoustic and vocoder stages.
  // Note: The Kokoro acoustic model currently requires int64 phoneme_ids and
  // is supported on CPU (GPU acoustic models are not supported yet); if not
  // specified, acoustic defaults to CPU. The vocoder defaults to the engine
  // backend (supporting GPU acceleration).
  std::optional<lm::Backend> acoustic_backend;
  std::optional<lm::Backend> vocoder_backend;
  // Optional custom dictionary / pronunciation overrides.
  absl::flat_hash_map<std::string, std::string> custom_lexicon;
  // Text normalization rule tables, keyed by normalized language code (e.g.
  // "cmn"). Populated automatically from the "<language>-textnorm"
  // GenericBinaryData sections of a .litertlm container. A language with no
  // table is not normalized. See omni/text2speech/text_normalizer.h for the
  // format.
  absl::flat_hash_map<std::string, std::string> text_norm_rules;
  // Zero-copy slices into the bundled "<language>-lexicon" GenericBinaryData
  // sections (e.g. "ja-lexicon" -> key "ja", "zh-lexicon" -> key "cmn"),
  // backed by the ModelResources loader.
  absl::flat_hash_map<std::string, absl::string_view> cjk_lexicons;
  // Zero-copy slice into the bundled "zh-t2s" GenericBinaryData section, a
  // Traditional -> Simplified Chinese conversion table applied to Mandarin
  // text before normalization and G2P. Empty when the container has none. See
  // kokoro/traditional_chinese_converter.h for the format.
  absl::string_view zh_t2s_dictionary;
};

}  // namespace litert::omni::tts

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TEXT2SPEECH_KOKORO_KOKORO_MODEL_CONFIG_H_
