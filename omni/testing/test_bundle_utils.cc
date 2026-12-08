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

#include "omni/testing/test_bundle_utils.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT: Required for path I/O in test helpers.
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <numbers>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_cpu_options.h"  // from @litert
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "schema/core/litertlm_section.h"
#include "stb_image_write.h"  // from @stb
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::omni {
namespace {

constexpr uint64_t kSectionAlignment = 64;
constexpr uint64_t kDefaultDataStartOffset = 16384;

void WriteLe16(uint8_t* dst, uint16_t val) {
  dst[0] = static_cast<uint8_t>(val & 0xFFu);
  dst[1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
}

void WriteLe32(uint8_t* dst, uint32_t val) {
  dst[0] = static_cast<uint8_t>(val & 0xFFu);
  dst[1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
  dst[2] = static_cast<uint8_t>((val >> 16) & 0xFFu);
  dst[3] = static_cast<uint8_t>((val >> 24) & 0xFFu);
}

void WriteLe64(uint8_t* dst, uint64_t val) {
  for (int i = 0; i < 8; ++i) {
    dst[i] = static_cast<uint8_t>((val >> (8 * i)) & 0xFFu);
  }
}

void AppendLe16(std::string& out, uint16_t val) {
  uint8_t buf[2];
  WriteLe16(buf, val);
  out.append(reinterpret_cast<const char*>(buf), sizeof(buf));
}

void AppendLe32(std::string& out, uint32_t val) {
  uint8_t buf[4];
  WriteLe32(buf, val);
  out.append(reinterpret_cast<const char*>(buf), sizeof(buf));
}

void AppendLe64(std::string& out, uint64_t val) {
  uint8_t buf[8];
  WriteLe64(buf, val);
  out.append(reinterpret_cast<const char*>(buf), sizeof(buf));
}

uint16_t ReadLe16(const char* p) {
  return static_cast<uint16_t>(static_cast<uint8_t>(p[0])) |
         (static_cast<uint16_t>(static_cast<uint8_t>(p[1])) << 8);
}

uint32_t ReadLe32(const char* p) {
  return static_cast<uint32_t>(static_cast<uint8_t>(p[0])) |
         (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24);
}

uint32_t ReadBe32(const char* p) {
  return (static_cast<uint32_t>(static_cast<uint8_t>(p[0])) << 24) |
         (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 8) |
         static_cast<uint32_t>(static_cast<uint8_t>(p[3]));
}

uint64_t AlignUp(uint64_t offset, uint64_t alignment) {
  return (offset + alignment - 1) & ~(alignment - 1);
}

size_t ElementByteWidth(tflite::TensorType type) {
  switch (type) {
    case tflite::TensorType_FLOAT32:
    case tflite::TensorType_INT32:
      return 4;
    case tflite::TensorType_INT64:
      return 8;
    default:
      ABSL_QCHECK(false) << "Unsupported TestTensorSpec output type: "
                         << static_cast<int>(type);
      return 0;
  }
}

size_t CheckedElementCount(absl::Span<const int32_t> dims, size_t elem_bytes) {
  size_t num_elems = 1;
  for (int32_t d : dims) {
    ABSL_QCHECK_GE(d, 0);
    if (d == 0) {
      num_elems = 0;
      continue;
    }
    const size_t dim = static_cast<size_t>(d);
    ABSL_QCHECK_LE(num_elems, std::numeric_limits<size_t>::max() / dim);
    num_elems *= dim;
  }
  ABSL_QCHECK_LE(num_elems, std::numeric_limits<size_t>::max() / elem_bytes);
  return num_elems;
}

std::vector<uint8_t> PackConstantTensorBytes(const TestTensorSpec& out,
                                             size_t num_elems,
                                             size_t elem_bytes) {
  std::vector<uint8_t> bytes(num_elems * elem_bytes, 0);
  if (out.type == tflite::TensorType_FLOAT32 && !out.float_values.empty()) {
    ABSL_QCHECK_EQ(out.float_values.size(), num_elems);
    for (size_t i = 0; i < num_elems; ++i) {
      WriteLe32(&bytes[i * 4], absl::bit_cast<uint32_t>(out.float_values[i]));
    }
  } else if (out.type == tflite::TensorType_INT32 &&
             !out.int32_values.empty()) {
    ABSL_QCHECK_EQ(out.int32_values.size(), num_elems);
    for (size_t i = 0; i < num_elems; ++i) {
      WriteLe32(&bytes[i * 4], static_cast<uint32_t>(out.int32_values[i]));
    }
  } else if (out.type == tflite::TensorType_INT64 &&
             !out.int64_values.empty()) {
    ABSL_QCHECK_EQ(out.int64_values.size(), num_elems);
    for (size_t i = 0; i < num_elems; ++i) {
      WriteLe64(&bytes[i * 8], static_cast<uint64_t>(out.int64_values[i]));
    }
  }
  return bytes;
}

flatbuffers::Offset<tflite::SubGraph> BuildConstantOutputSubgraph(
    flatbuffers::FlatBufferBuilder& builder, size_t sig_index,
    const TestSignatureSpec& sig,
    std::vector<flatbuffers::Offset<tflite::Buffer>>& buffers,
    std::vector<flatbuffers::Offset<tflite::TensorMap>>& inputs_map,
    std::vector<flatbuffers::Offset<tflite::TensorMap>>& outputs_map) {
  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
  std::vector<int32_t> sg_inputs;
  std::vector<int32_t> sg_outputs;
  std::vector<flatbuffers::Offset<tflite::Operator>> ops;

  for (const TestTensorSpec& in : sig.inputs) {
    const int32_t idx = static_cast<int32_t>(tensors.size());
    tensors.push_back(
        tflite::CreateTensor(builder, builder.CreateVector(in.dims), in.type,
                             /*buffer=*/0, builder.CreateString(in.name)));
    sg_inputs.push_back(idx);
    inputs_map.push_back(
        tflite::CreateTensorMap(builder, builder.CreateString(in.name), idx));
  }

  for (size_t j = 0; j < sig.outputs.size(); ++j) {
    const TestTensorSpec& out = sig.outputs[j];
    const size_t elem_bytes = ElementByteWidth(out.type);
    const size_t num_elems = CheckedElementCount(out.dims, elem_bytes);
    const std::vector<uint8_t> const_a_bytes =
        PackConstantTensorBytes(out, num_elems, elem_bytes);
    const std::vector<uint8_t> const_b_bytes(num_elems * elem_bytes, 0);

    const uint32_t buf_a_idx = static_cast<uint32_t>(buffers.size());
    buffers.push_back(
        tflite::CreateBuffer(builder, builder.CreateVector(const_a_bytes)));
    const uint32_t buf_b_idx = static_cast<uint32_t>(buffers.size());
    buffers.push_back(
        tflite::CreateBuffer(builder, builder.CreateVector(const_b_bytes)));

    const int32_t const_a_idx = static_cast<int32_t>(tensors.size());
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(out.dims), out.type, buf_a_idx,
        builder.CreateString(absl::StrCat("s", sig_index, "_const_a_", j))));
    const int32_t const_b_idx = static_cast<int32_t>(tensors.size());
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(out.dims), out.type, buf_b_idx,
        builder.CreateString(absl::StrCat("s", sig_index, "_const_b_", j))));
    const int32_t out_idx = static_cast<int32_t>(tensors.size());
    tensors.push_back(
        tflite::CreateTensor(builder, builder.CreateVector(out.dims), out.type,
                             /*buffer=*/0, builder.CreateString(out.name)));
    sg_outputs.push_back(out_idx);
    outputs_map.push_back(tflite::CreateTensorMap(
        builder, builder.CreateString(out.name), out_idx));
    ops.push_back(tflite::CreateOperator(
        builder, /*opcode_index=*/0,
        builder.CreateVector<int32_t>({const_a_idx, const_b_idx}),
        builder.CreateVector<int32_t>({out_idx})));
  }

  return tflite::CreateSubGraph(
      builder, builder.CreateVector(tensors), builder.CreateVector(sg_inputs),
      builder.CreateVector(sg_outputs), builder.CreateVector(ops),
      builder.CreateString(sig.key));
}

struct SerializedSectionHeader {
  std::vector<uint8_t> flatbuffer_bytes;
  std::vector<uint64_t> section_offsets;
};

SerializedSectionHeader BuildBundleHeader(
    absl::Span<const TestBundleSection> sections, uint64_t data_start_offset) {
  flatbuffers::FlatBufferBuilder builder(4096);
  std::vector<flatbuffers::Offset<lm::schema::SectionObject>> section_objects;
  std::vector<uint64_t> section_offsets;
  section_objects.reserve(sections.size());
  section_offsets.reserve(sections.size());

  uint64_t cursor = data_start_offset;
  for (const TestBundleSection& section : sections) {
    cursor = AlignUp(cursor, kSectionAlignment);
    std::vector<flatbuffers::Offset<lm::schema::KeyValuePair>> items;
    if (!section.kv_key.empty()) {
      items.push_back(lm::schema::CreateKeyValuePair(builder, section.kv_key,
                                                     section.kv_val));
    }
    const auto items_vec = items.empty() ? 0 : builder.CreateVector(items);
    const uint64_t begin = cursor;
    const uint64_t end = begin + section.bytes.size();
    section_objects.push_back(lm::schema::CreateSectionObject(
        builder, items_vec, begin, end, section.data_type));
    section_offsets.push_back(begin);
    cursor = end;
  }

  auto section_metadata = lm::schema::CreateSectionMetadata(
      builder, builder.CreateVector(section_objects));
  auto metadata =
      lm::schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);
  builder.Finish(metadata);

  const uint8_t* ptr = builder.GetBufferPointer();
  return SerializedSectionHeader{
      .flatbuffer_bytes = std::vector<uint8_t>(ptr, ptr + builder.GetSize()),
      .section_offsets = std::move(section_offsets),
  };
}

}  // namespace

std::string BuildMinimalTfliteModelBuffer(
    absl::Span<const TestTensorSpec> inputs,
    absl::Span<const TestTensorSpec> outputs) {
  TestSignatureSpec single_sig{
      .key = "serving_default",
      .inputs = std::vector<TestTensorSpec>(inputs.begin(), inputs.end()),
      .outputs = std::vector<TestTensorSpec>(outputs.begin(), outputs.end()),
  };
  return BuildMultiSignatureTfliteModelBuffer({single_sig});
}

std::string BuildMultiSignatureTfliteModelBuffer(
    absl::Span<const TestSignatureSpec> signatures) {
  ABSL_QCHECK(!signatures.empty());
  flatbuffers::FlatBufferBuilder builder;

  flatbuffers::Offset<tflite::OperatorCode> opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD);
  auto opcodes_vec = builder.CreateVector({opcode});

  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(builder)};
  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> sig_defs;
  subgraphs.reserve(signatures.size());
  sig_defs.reserve(signatures.size());

  for (size_t s = 0; s < signatures.size(); ++s) {
    std::vector<flatbuffers::Offset<tflite::TensorMap>> inputs_map;
    std::vector<flatbuffers::Offset<tflite::TensorMap>> outputs_map;
    subgraphs.push_back(BuildConstantOutputSubgraph(
        builder, s, signatures[s], buffers, inputs_map, outputs_map));
    sig_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector(inputs_map),
        builder.CreateVector(outputs_map),
        builder.CreateString(signatures[s].key), static_cast<uint32_t>(s)));
  }

  flatbuffers::Offset<tflite::Model> model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, builder.CreateVector(subgraphs),
      builder.CreateString("test_model"), builder.CreateVector(buffers),
      /*metadata_buffer=*/0, /*metadata=*/0, builder.CreateVector(sig_defs));
  tflite::FinishModelBuffer(builder, model);

  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

absl::StatusOr<std::string> CompressZlibSectionBytes(absl::string_view raw) {
  lm::schema::ZlibBackendedSectionStream zlib_stream(
      std::make_unique<lm::schema::StringBackedSectionStream>(
          std::string(raw)));
  ABSL_RETURN_IF_ERROR(zlib_stream.Prepare());
  std::ostringstream ss;
  ss << zlib_stream.GetStream().rdbuf();
  return ss.str();
}

TestBundleSection MakeTfLiteModelSection(absl::string_view model_type,
                                         std::string tflite_bytes) {
  return TestBundleSection{
      .data_type = lm::schema::AnySectionDataType_TFLiteModel,
      .kv_key = "model_type",
      .kv_val = std::string(model_type),
      .bytes = std::move(tflite_bytes),
  };
}

TestBundleSection MakeGenericBinarySection(absl::string_view name,
                                           std::string bytes) {
  return TestBundleSection{
      .data_type = lm::schema::AnySectionDataType_GenericBinaryData,
      .kv_key = "name",
      .kv_val = std::string(name),
      .bytes = std::move(bytes),
  };
}

absl::StatusOr<TestBundleSection> MakeZlibTokenizerSection(
    lm::schema::AnySectionDataType data_type, absl::string_view raw_bytes) {
  ABSL_ASSIGN_OR_RETURN(std::string compressed,
                        CompressZlibSectionBytes(raw_bytes));
  return TestBundleSection{
      .data_type = data_type,
      .bytes = std::move(compressed),
  };
}

absl::Status WriteLitertLmTestBundle(
    const std::filesystem::path& path,
    absl::Span<const TestBundleSection> sections) {
  SerializedSectionHeader header =
      BuildBundleHeader(sections, kDefaultDataStartOffset);
  uint64_t header_end_offset = 32 + header.flatbuffer_bytes.size();
  if (header_end_offset > kDefaultDataStartOffset) {
    header = BuildBundleHeader(sections,
                               AlignUp(header_end_offset, kSectionAlignment));
    header_end_offset = 32 + header.flatbuffer_bytes.size();
  }

  std::ofstream file(path, std::ios::binary);
  if (!file.good()) {
    return absl::InternalError(
        absl::StrCat("Failed to open test .litertlm file: ", path.string()));
  }

  std::string preamble;
  preamble.reserve(32);
  preamble.append("LITERTLM", 8);
  AppendLe32(preamble, 1);  // major_version
  AppendLe32(preamble, 0);  // minor_version
  AppendLe32(preamble, 0);  // patch_version
  AppendLe32(preamble, 0);  // padding
  AppendLe64(preamble, header_end_offset);

  file.write(preamble.data(), preamble.size());
  file.write(reinterpret_cast<const char*>(header.flatbuffer_bytes.data()),
             header.flatbuffer_bytes.size());

  uint64_t written = header_end_offset;
  for (size_t i = 0; i < sections.size(); ++i) {
    const uint64_t pad_len = header.section_offsets[i] - written;
    if (pad_len > 0) {
      std::string pad(pad_len, '\0');
      file.write(pad.data(), pad.size());
      written += pad_len;
    }
    file.write(sections[i].bytes.data(), sections[i].bytes.size());
    written += sections[i].bytes.size();
  }
  if (!file.good()) {
    return absl::InternalError(
        absl::StrCat("Failed to write test .litertlm file: ", path.string()));
  }
  return absl::OkStatus();
}

absl::StatusOr<::litert::CompiledModel> CompileTestCpuModel(
    const ::litert::Environment& env, absl::string_view tflite_bytes,
    int num_threads) {
  if (num_threads <= 0) {
    return absl::InvalidArgumentError("num_threads must be positive.");
  }
  LITERT_ASSIGN_OR_RETURN(::litert::Options opts, ::litert::Options::Create());
  LITERT_RETURN_IF_ERROR(
      opts.SetHardwareAccelerators(::litert::HwAccelerators::kCpu));
  LITERT_ASSIGN_OR_RETURN(auto& cpu_opts,
                          opts.GetOptions<::litert::CpuOptions>());
  LITERT_RETURN_IF_ERROR(cpu_opts.SetNumThreads(num_threads));
  LITERT_ASSIGN_OR_RETURN(
      ::litert::CompiledModel model,
      ::litert::CompiledModel::Create(
          env,
          ::litert::BufferRef<uint8_t>(
              reinterpret_cast<const uint8_t*>(tflite_bytes.data()),
              tflite_bytes.size()),
          opts));
  return model;
}

absl::StatusOr<std::string> ReadTestFileBytes(
    const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    return absl::InternalError(absl::StrCat("Failed to open: ", path.string()));
  }
  return std::string(std::istreambuf_iterator<char>(in),
                     std::istreambuf_iterator<char>());
}

absl::StatusOr<std::vector<uint8_t>> EncodePngBytes(
    absl::Span<const uint8_t> pixels, int width, int height, int channels) {
  if (width <= 0 || height <= 0) {
    return absl::InvalidArgumentError("PNG width and height must be positive.");
  }
  if (channels != 1 && channels != 3 && channels != 4) {
    return absl::InvalidArgumentError(
        "PNG channels must be 1 (gray), 3 (RGB), or 4 (RGBA).");
  }
  const uint64_t stride_u64 =
      static_cast<uint64_t>(width) * static_cast<uint64_t>(channels);
  const uint64_t max_int =
      static_cast<uint64_t>(std::numeric_limits<int>::max());
  if (stride_u64 >= max_int ||
      (stride_u64 + 1) > max_int / static_cast<uint64_t>(height)) {
    return absl::InvalidArgumentError(
        "PNG encoded row or image size overflows int.");
  }
  if (stride_u64 >
      std::numeric_limits<size_t>::max() / static_cast<uint64_t>(height)) {
    return absl::InvalidArgumentError("PNG pixel count overflows size_t.");
  }
  const uint64_t expected_size = stride_u64 * static_cast<uint64_t>(height);
  if (static_cast<uint64_t>(pixels.size()) != expected_size) {
    return absl::InvalidArgumentError(
        "Pixel buffer size does not match width * height * channels.");
  }
  std::vector<uint8_t> png_bytes;
  const int ok = stbi_write_png_to_func(
      +[](void* context, void* data, int size) {
        auto* out = static_cast<std::vector<uint8_t>*>(context);
        const auto* bytes = static_cast<const uint8_t*>(data);
        out->insert(out->end(), bytes, bytes + size);
      },
      &png_bytes, width, height, channels, pixels.data(),
      static_cast<int>(stride_u64));
  if (ok == 0 || png_bytes.empty()) {
    return absl::InternalError("stbi_write_png_to_func failed.");
  }
  return png_bytes;
}

absl::Status WriteTestPngFile(const std::filesystem::path& path,
                              absl::Span<const uint8_t> pixels, int width,
                              int height, int channels) {
  ABSL_ASSIGN_OR_RETURN(std::vector<uint8_t> png_bytes,
                        EncodePngBytes(pixels, width, height, channels));
  std::ofstream out(path, std::ios::binary);
  if (!out.is_open()) {
    return absl::InternalError(
        absl::StrCat("Failed to open PNG file for writing: ", path.string()));
  }
  out.write(reinterpret_cast<const char*>(png_bytes.data()), png_bytes.size());
  if (!out.good()) {
    return absl::InternalError(
        absl::StrCat("Failed to write PNG file: ", path.string()));
  }
  return absl::OkStatus();
}

absl::StatusOr<ParsedPngHeader> ParsePngHeader(
    const std::filesystem::path& path) {
  ABSL_ASSIGN_OR_RETURN(std::string bytes, ReadTestFileBytes(path));
  static constexpr unsigned char kPngSig[8] = {0x89, 'P',  'N',  'G',
                                               0x0d, 0x0a, 0x1a, 0x0a};
  if (bytes.size() < 33 || std::memcmp(bytes.data(), kPngSig, 8) != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("File does not have a valid PNG header: ", path.string()));
  }
  const uint32_t ihdr_len = ReadBe32(bytes.data() + 8);
  if (ihdr_len < 13 || std::memcmp(bytes.data() + 12, "IHDR", 4) != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("PNG missing valid IHDR chunk: ", path.string()));
  }
  ParsedPngHeader header;
  header.width = ReadBe32(bytes.data() + 16);
  header.height = ReadBe32(bytes.data() + 20);
  header.bit_depth = static_cast<uint8_t>(bytes[24]);
  header.color_type = static_cast<uint8_t>(bytes[25]);
  return header;
}

std::vector<float> MakeTestSinePcm(size_t num_samples, float freq_hz,
                                   int sample_rate_hz) {
  std::vector<float> pcm(num_samples);
  const float sr = static_cast<float>(sample_rate_hz);
  for (size_t i = 0; i < num_samples; ++i) {
    const float t = static_cast<float>(i) / sr;
    pcm[i] = 0.6f * std::sin(2.0f * std::numbers::pi_v<float> * freq_hz * t) +
             0.2f * std::cos(2.0f * std::numbers::pi_v<float> * 1175.0f * t);
  }
  return pcm;
}

absl::Status WriteTestWavFile(const std::filesystem::path& path,
                              absl::Span<const float> pcm_samples,
                              int sample_rate_hz) {
  if (sample_rate_hz <= 0) {
    return absl::InvalidArgumentError("sample_rate_hz must be positive.");
  }
  constexpr uint16_t kNumChannels = 1;
  constexpr uint16_t kBitsPerSample = 16;
  constexpr size_t kMaxSamples =
      (std::numeric_limits<uint32_t>::max() - 36) / sizeof(int16_t);
  if (pcm_samples.size() > kMaxSamples) {
    return absl::InvalidArgumentError("WAV sample count overflows RIFF size.");
  }
  const uint32_t byte_rate = static_cast<uint32_t>(sample_rate_hz) *
                             kNumChannels * (kBitsPerSample / 8);
  const uint16_t block_align = kNumChannels * (kBitsPerSample / 8);
  const uint32_t data_size =
      static_cast<uint32_t>(pcm_samples.size() * sizeof(int16_t));

  std::string wav;
  wav.reserve(44 + data_size);
  wav.append("RIFF", 4);
  AppendLe32(wav, 36 + data_size);
  wav.append("WAVE", 4);
  wav.append("fmt ", 4);
  AppendLe32(wav, 16);
  AppendLe16(wav, 1);
  AppendLe16(wav, kNumChannels);
  AppendLe32(wav, static_cast<uint32_t>(sample_rate_hz));
  AppendLe32(wav, byte_rate);
  AppendLe16(wav, block_align);
  AppendLe16(wav, kBitsPerSample);
  wav.append("data", 4);
  AppendLe32(wav, data_size);

  for (float s : pcm_samples) {
    const float clamped = std::clamp(s, -1.0f, 1.0f);
    const int16_t quantized =
        static_cast<int16_t>(std::lround(clamped * 32767.0f));
    AppendLe16(wav, static_cast<uint16_t>(quantized));
  }

  std::ofstream out(path, std::ios::binary);
  if (!out.is_open()) {
    return absl::InternalError(
        absl::StrCat("Failed to open WAV file for writing: ", path.string()));
  }
  out.write(wav.data(), wav.size());
  if (!out.good()) {
    return absl::InternalError(
        absl::StrCat("Failed to write WAV file: ", path.string()));
  }
  return absl::OkStatus();
}

absl::StatusOr<ParsedPcmWav> ParsePcmWavFile(
    const std::filesystem::path& path) {
  ABSL_ASSIGN_OR_RETURN(std::string bytes, ReadTestFileBytes(path));
  if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
      std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("File is not a valid RIFF/WAVE file: ", path.string()));
  }

  ParsedPcmWav wav;
  bool found_fmt = false;
  bool found_data = false;
  size_t offset = 12;
  while (offset + 8 <= bytes.size()) {
    const absl::string_view chunk_id =
        absl::string_view(bytes).substr(offset, 4);
    const uint32_t chunk_size = ReadLe32(bytes.data() + offset + 4);
    offset += 8;
    if (chunk_size > bytes.size() - offset) {
      return absl::InvalidArgumentError("Truncated WAV chunk.");
    }
    if (chunk_id == "fmt ") {
      if (chunk_size < 16) {
        return absl::InvalidArgumentError("WAV fmt chunk too small.");
      }
      wav.audio_format = ReadLe16(bytes.data() + offset);
      wav.num_channels = ReadLe16(bytes.data() + offset + 2);
      wav.sample_rate_hz = ReadLe32(bytes.data() + offset + 4);
      wav.bits_per_sample = ReadLe16(bytes.data() + offset + 14);
      found_fmt = true;
    } else if (chunk_id == "data") {
      if (chunk_size % sizeof(int16_t) != 0) {
        return absl::InvalidArgumentError(
            "WAV data chunk size is not a multiple of 2 bytes.");
      }
      const size_t num_samples = chunk_size / sizeof(int16_t);
      wav.samples.resize(num_samples);
      for (size_t i = 0; i < num_samples; ++i) {
        wav.samples[i] = static_cast<int16_t>(
            ReadLe16(bytes.data() + offset + i * sizeof(int16_t)));
      }
      found_data = true;
    }
    offset += chunk_size + (chunk_size & 1U);
  }
  if (!found_fmt || !found_data) {
    return absl::InvalidArgumentError("WAV file missing fmt or data chunk.");
  }
  return wav;
}

}  // namespace litert::omni
