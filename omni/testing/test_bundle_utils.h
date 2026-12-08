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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_TESTING_TEST_BUNDLE_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_TESTING_TEST_BUNDLE_UTILS_H_

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path parameters in test helpers.
#include <string>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "schema/core/litertlm_header_schema_generated.h"
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::omni {

// Tensor specification used to construct minimal synthetic TFLite models.
struct TestTensorSpec {
  std::string name;
  std::vector<int32_t> dims;
  tflite::TensorType type = tflite::TensorType_FLOAT32;
  // Optional constant output payload matching `dims` and `type`.
  std::vector<float> float_values;
  std::vector<int32_t> int32_values;
  std::vector<int64_t> int64_values;
};

// Signature specification for a multi-signature synthetic TFLite FlatBuffer.
struct TestSignatureSpec {
  std::string key;
  std::vector<TestTensorSpec> inputs;
  std::vector<TestTensorSpec> outputs;
};

// Generic `.litertlm` container section entry for synthetic test bundles.
struct TestBundleSection {
  lm::schema::AnySectionDataType data_type =
      lm::schema::AnySectionDataType_NONE;
  std::string kv_key;
  std::string kv_val;
  std::string bytes;
};

// Parsed PNG signature + IHDR metadata for verifying generated PNG files.
struct ParsedPngHeader {
  uint32_t width = 0;
  uint32_t height = 0;
  uint8_t bit_depth = 0;
  uint8_t color_type = 0;
};

// Parsed RIFF/WAVE 16-bit PCM file for verifying generated `.wav` files.
struct ParsedPcmWav {
  uint16_t audio_format = 0;
  uint16_t num_channels = 0;
  uint32_t sample_rate_hz = 0;
  uint16_t bits_per_sample = 0;
  std::vector<int16_t> samples;
};

// Builds a minimal executable single-signature ("serving_default") TFLite
// FlatBuffer whose `FLOAT32`, `INT32`, or `INT64` outputs produce constant
// values from `outputs` (zero-filled when values are omitted).
std::string BuildMinimalTfliteModelBuffer(
    absl::Span<const TestTensorSpec> inputs,
    absl::Span<const TestTensorSpec> outputs);

// Builds a minimal executable multi-signature TFLite FlatBuffer with one
// subgraph and `SignatureDef` per entry in `signatures`.
std::string BuildMultiSignatureTfliteModelBuffer(
    absl::Span<const TestSignatureSpec> signatures);

// Zlib-compresses raw bytes into the payload format expected by `.litertlm`
// compressed tokenizer sections.
absl::StatusOr<std::string> CompressZlibSectionBytes(absl::string_view raw);

// Helper constructors for common `.litertlm` bundle sections.
TestBundleSection MakeTfLiteModelSection(absl::string_view model_type,
                                         std::string tflite_bytes);
TestBundleSection MakeGenericBinarySection(absl::string_view name,
                                           std::string bytes);
absl::StatusOr<TestBundleSection> MakeZlibTokenizerSection(
    lm::schema::AnySectionDataType data_type, absl::string_view raw_bytes);

// Writes a modality-agnostic `.litertlm` container with 64-byte section
// alignment at `path`.
absl::Status WriteLitertLmTestBundle(
    const std::filesystem::path& path,
    absl::Span<const TestBundleSection> sections);

// Compiles an in-memory TFLite FlatBuffer using CPU execution.
// The backing buffer of `tflite_bytes` must outlive the returned
// `CompiledModel`.
absl::StatusOr<::litert::CompiledModel> CompileTestCpuModel(
    const ::litert::Environment& env,
    absl::string_view tflite_bytes ABSL_ATTRIBUTE_LIFETIME_BOUND,
    int num_threads = 1);

// Reads an entire binary file at `path` into memory.
absl::StatusOr<std::string> ReadTestFileBytes(
    const std::filesystem::path& path);

// Encodes raw interleaved pixels (1=gray, 3=RGB, 4=RGBA) into PNG bytes.
absl::StatusOr<std::vector<uint8_t>> EncodePngBytes(
    absl::Span<const uint8_t> pixels, int width, int height, int channels);

// Encodes pixels and writes them as a PNG file at `path`.
absl::Status WriteTestPngFile(const std::filesystem::path& path,
                              absl::Span<const uint8_t> pixels, int width,
                              int height, int channels);

// Validates a PNG file signature + IHDR chunk and returns its header fields.
absl::StatusOr<ParsedPngHeader> ParsePngHeader(
    const std::filesystem::path& path);

// Generates a deterministic normalized two-tone sine/cosine PCM waveform.
std::vector<float> MakeTestSinePcm(size_t num_samples, float freq_hz = 440.0f,
                                   int sample_rate_hz = 16000);

// Quantizes normalized floats in [-1, 1] and writes a mono 16-bit PCM WAV file.
absl::Status WriteTestWavFile(const std::filesystem::path& path,
                              absl::Span<const float> pcm_samples,
                              int sample_rate_hz);

// Parses and validates a 16-bit PCM RIFF/WAVE file from `path`.
absl::StatusOr<ParsedPcmWav> ParsePcmWavFile(const std::filesystem::path& path);

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_TESTING_TEST_BUNDLE_UTILS_H_
