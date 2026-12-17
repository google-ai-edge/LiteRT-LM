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

#include "schema/model_info/model_info.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <ios>
#include <istream>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/base.h"  // from @flatbuffers
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "runtime/engine/engine_defaults.h"
#include "runtime/proto/embedding_metadata.pb.h"
#include "runtime/proto/embedding_model_type.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "runtime/util/status_macros.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "schema/core/litertlm_read.h"
#include "support/util/memory_mapped_file.h"
#include "support/util/scoped_file.h"
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm::schema::model_info {
namespace {

// Maximum allowed size (10 MB) for serialized binary LlmMetadata /
// EmbeddingMetadata protobuf sections. Protobuf metadata is typically a few
// KB; 10 MB provides ample headroom while guarding against OOM from corrupted
// offset values in malformed model files.
constexpr size_t kMaxProtoMetadataSize = 10 * 1024 * 1024;

// Maximum allowed size (10 MB) for reading NPU dispatch headers. The TFLite
// auxiliary model header containing DISPATCH_OP metadata is typically small.
constexpr size_t kMaxNpuSectionSize = 10 * 1024 * 1024;

// Maximum number of leading bytes of a TFLite section read to inspect its
// graph. A FlatBuffer, and therefore the graph, never exceeds
// FLATBUFFERS_MAX_BUFFER_SIZE; larger models store their weights after the
// FlatBuffer. The FlatBuffers verifier requires a smaller buffer than that.
constexpr size_t kMaxTfliteGraphSize = FLATBUFFERS_MAX_BUFFER_SIZE - 1;

// Minimum file offset alignment for a section to be memory-mapped instead of
// copied, as FlatBuffers require aligned buffers. Conforming LiteRT-LM files
// align sections to 16 KB.
constexpr uint64_t kMinMappedSectionAlignment = 16;

// Formats a float for the CLI report. Uses general format '%g' to preserve
// precision without trailing zeros, but appends '.0' if the formatted string
// is parsed as a whole number (i.e. does not contain a decimal point or
// scientific notation) to explicitly signal that it is a float type.
std::string FormatFloatForReport(float val) {
  std::string s = absl::StrFormat("%g", val);
  if (!absl::StrContains(s, '.') && !absl::StrContains(s, 'e')) {
    absl::StrAppend(&s, ".0");
  }
  return s;
}

// Check if the number is a magic number.
// The number is a magic number if it is prime and greater than 10.
bool IsMagicNumber(int64_t number) {
  if (number < 11 || number % 2 == 0) {
    return false;
  }
  for (int64_t i = 3; i * i <= number; i += 2) {
    if (number % i == 0) {
      return false;
    }
  }
  return true;
}

// Represents byte offsets of a section in the container stream.
struct StreamSection {
  uint64_t begin = 0;
  uint64_t end = 0;

  bool is_valid() const { return end > begin; }
  size_t size() const {
    return is_valid() ? static_cast<size_t>(end - begin) : 0;
  }
};

// Information extracted from NPU models and stamps.
struct NpuInfo {
  // Detected NPU hardware brand (e.g. Qualcomm, Google Tensor, MediaTek).
  NpuBrand brand = NpuBrand::kUnknown;
  // Specific NPU SoC / chipset identifier (e.g. "SM8850", "Tensor_G5").
  std::string soc_name;
};

// Specification of known NPU hardware brand matching rules and display names.
struct NpuBrandSpec {
  NpuBrand brand;
  absl::string_view display_name;
  // Keywords matched against LiteRtStamp manufacturer field.
  std::vector<absl::string_view> stamp_mfg_tokens;
  // Keywords matched against DISPATCH_OP operator names in flexbuffers.
  std::vector<absl::string_view> dispatch_op_tokens;
};

// Returns the authoritative registry of supported NPU brands and their matching
// tokens.
const std::vector<NpuBrandSpec>& GetNpuBrandRegistry() {
  static const auto* const kRegistry = new std::vector<NpuBrandSpec>{
      {NpuBrand::kQualcomm, "Qualcomm QNN", {"qualcomm", "qti"}, {"qnn"}},
      {NpuBrand::kGoogleTensor, "Google Tensor TPU", {"google"}, {"subgraph"}},
      {NpuBrand::kIntel,
       "Intel NPU",
       {"intel", "openvino", "intelopenvino"},
       {"openvino", "intel"}},
      {NpuBrand::kSamsung,
       "Samsung Exynos NPU",
       {"samsung", "exynos", "slsi"},
       {"samsung", "exynos", "slsi"}},
      {NpuBrand::kMediaTek,
       "MediaTek Neuron",
       {"mediatek", "mtk"},
       {"mtk", "neuron", "mediatek", "partition"}},
  };
  return *kRegistry;
}

// Returns true if the key represents an SoC name or model attribute.
bool IsSocNameKey(absl::string_view key) {
  static constexpr absl::string_view kSocKeys[] = {
      "soc_name", "soc_model", "target_soc", "soc", "chipset", "target_device",
  };
  for (absl::string_view candidate : kSocKeys) {
    if (absl::EqualsIgnoreCase(key, candidate)) return true;
  }
  return false;
}

// Parses a 250-byte LiteRtStamp payload buffer into NpuInfo (brand and SoC
// name). The stamp payload format consists of:
// - Bytes 0..124: Manufacturer / brand string (null-terminated if < 125 bytes).
// - Bytes 125..249: SoC name / chipset string (null-terminated if
//   < 125 bytes).
void ParseLiteRtStampPayload(absl::string_view stamp_payload, NpuInfo& info) {
  if (stamp_payload.size() < 250) {
    return;
  }
  absl::string_view mfg_raw = stamp_payload.substr(0, 125);
  size_t mfg_null = mfg_raw.find('\0');
  absl::string_view mfg = (mfg_null != absl::string_view::npos)
                              ? mfg_raw.substr(0, mfg_null)
                              : mfg_raw;

  absl::string_view model_raw = stamp_payload.substr(125, 125);
  size_t model_null = model_raw.find('\0');
  absl::string_view model_str = (model_null != absl::string_view::npos)
                                    ? model_raw.substr(0, model_null)
                                    : model_raw;

  if (info.brand == NpuBrand::kUnknown) {
    for (const auto& spec : GetNpuBrandRegistry()) {
      for (absl::string_view token : spec.stamp_mfg_tokens) {
        if (absl::StrContainsIgnoreCase(mfg, token)) {
          info.brand = spec.brand;
          break;
        }
      }
      if (info.brand != NpuBrand::kUnknown) break;
    }
  }
  if (!model_str.empty() && info.soc_name.empty() &&
      info.brand != NpuBrand::kUnknown) {
    info.soc_name = std::string(model_str);
  }
}

// Extracts NpuInfo from LiteRtStamp in TFLite model metadata if present.
void ExtractNpuInfoFromStampMetadata(const tflite::Model* model,
                                     NpuInfo& info) {
  if (model == nullptr || model->metadata() == nullptr ||
      model->buffers() == nullptr) {
    return;
  }
  for (size_t i = 0; i < model->metadata()->size(); ++i) {
    const auto* meta = model->metadata()->Get(i);
    if (meta == nullptr || meta->name() == nullptr ||
        meta->name()->string_view() != "LiteRtStamp") {
      continue;
    }
    uint32_t buf_idx = meta->buffer();
    if (buf_idx >= model->buffers()->size()) continue;
    const auto* buf = model->buffers()->Get(buf_idx);
    if (buf == nullptr || buf->data() == nullptr) continue;
    const auto* data_vec = buf->data();
    if (data_vec->size() >= 250) {
      ParseLiteRtStampPayload(
          absl::string_view(reinterpret_cast<const char*>(data_vec->data()),
                            data_vec->size()),
          info);
    }
  }
}

// Extracts NpuInfo from DISPATCH_OP custom flexbuffer options in subgraphs.
void ExtractNpuInfoFromDispatchOps(const tflite::Model* model, NpuInfo& info) {
  if (model == nullptr || model->operator_codes() == nullptr ||
      model->subgraphs() == nullptr) {
    return;
  }
  std::vector<int> dispatch_op_indices;
  for (int i = 0; i < model->operator_codes()->size(); ++i) {
    const auto* op_code = model->operator_codes()->Get(i);
    if (op_code != nullptr && op_code->custom_code() != nullptr &&
        op_code->custom_code()->string_view() == "DISPATCH_OP") {
      dispatch_op_indices.push_back(i);
    }
  }
  if (dispatch_op_indices.empty()) return;

  for (int s = 0; s < model->subgraphs()->size(); ++s) {
    const auto* subgraph = model->subgraphs()->Get(s);
    if (subgraph == nullptr || subgraph->operators() == nullptr) continue;

    for (int o = 0; o < subgraph->operators()->size(); ++o) {
      const auto* op = subgraph->operators()->Get(o);
      if (op == nullptr) continue;
      bool is_dispatch =
          std::find(dispatch_op_indices.begin(), dispatch_op_indices.end(),
                    op->opcode_index()) != dispatch_op_indices.end();
      if (!is_dispatch) continue;

      const auto* custom_options = op->custom_options();
      if (custom_options == nullptr || custom_options->empty()) continue;

      auto root = flexbuffers::GetRoot(
          reinterpret_cast<const uint8_t*>(custom_options->data()),
          custom_options->size());
      if (!root.IsMap()) continue;

      auto map = root.AsMap();
      auto name_val = map["name"];
      if (name_val.IsString() && info.brand == NpuBrand::kUnknown) {
        absl::string_view name(name_val.AsString().c_str(),
                               name_val.AsString().length());
        for (const auto& spec : GetNpuBrandRegistry()) {
          for (absl::string_view token : spec.dispatch_op_tokens) {
            if (absl::StrContainsIgnoreCase(name, token)) {
              info.brand = spec.brand;
              break;
            }
          }
          if (info.brand != NpuBrand::kUnknown) break;
        }
      }

      if (info.soc_name.empty()) {
        auto soc_val = map["soc_name"];
        if (!soc_val.IsString()) {
          soc_val = map["soc_model"];
        }
        if (!soc_val.IsString()) {
          soc_val = map["target_soc"];
        }
        if (soc_val.IsString()) {
          info.soc_name = std::string(soc_val.AsString().c_str(),
                                      soc_val.AsString().length());
        }
      }
    }
  }
}

// Fallback scan for LiteRtStamp string and 250-byte payload in raw buffer.
void ExtractNpuInfoFromBufferScan(absl::string_view tflite_buffer,
                                  NpuInfo& info) {
  if (info.brand != NpuBrand::kUnknown && !info.soc_name.empty()) {
    return;
  }
  size_t stamp_pos = tflite_buffer.find("LiteRtStamp");
  if (stamp_pos == absl::string_view::npos) return;

  size_t search_start = stamp_pos > 4096 ? stamp_pos - 4096 : 0;
  size_t search_end = std::min(tflite_buffer.size(), stamp_pos + 4096);
  absl::string_view window =
      tflite_buffer.substr(search_start, search_end - search_start);
  static constexpr char kLenPrefix[4] = {'\xfa', '\x00', '\x00', '\x00'};
  size_t prefix_pos = window.find(absl::string_view(kLenPrefix, 4));
  if (prefix_pos != absl::string_view::npos &&
      prefix_pos + 4 + 250 <= window.size()) {
    ParseLiteRtStampPayload(window.substr(prefix_pos + 4, 250), info);
  }
}

// Inspects a TFLite model buffer to detect target NPU brand and SoC model.
// Checks:
// 1. LiteRtStamp metadata buffer embedded in the TFLite model.
// 2. DISPATCH_OP custom options (flexbuffers) for runtime acceleration info.
// 3. Fallback scan for LiteRtStamp string and 250-byte stamp in the buffer.
NpuInfo DetectNpuInfoFromTfliteBuffer(absl::string_view tflite_buffer) {
  NpuInfo info;
  if (tflite_buffer.size() <= kMaxTfliteGraphSize) {
    flatbuffers::Verifier verifier(
        reinterpret_cast<const uint8_t*>(tflite_buffer.data()),
        tflite_buffer.size());
    if (tflite::VerifyModelBuffer(verifier)) {
      const tflite::Model* model = tflite::GetModel(tflite_buffer.data());
      ExtractNpuInfoFromStampMetadata(model, info);
      ExtractNpuInfoFromDispatchOps(model, info);
    }
  }
  ExtractNpuInfoFromBufferScan(tflite_buffer, info);
  return info;
}

// Returns true if the given model type corresponds to a primary LLM text
// compute section (e.g. prefill, decode, artisan text decoder).
bool IsMainLlmSection(absl::string_view model_type) {
  return model_type == "tf_lite_prefill_decode" ||
         model_type == "tf_lite_prefill_decode_hw" ||
         model_type == "tf_lite_prefill" ||
         model_type == "tf_lite_decode" ||
         model_type == "tf_lite_artisan_text_decoder";
}

// Functional classification of sub-models inside the container.
enum class SectionKind {
  kMainLlm,
  kTextEncoder,
  kVision,
  kAudio,
  kVideo,
  kSpeculativeDrafter,
  kNpuAux,
  kAuxiliary,
  kOther,
};

// Classifies the sub-model section by its model_type to identify supported
// input modalities (vision, audio, video), speculative decoding drafters,
// hardware-accelerated NPU sub-models, and embedding encoders.
SectionKind ClassifyModelType(absl::string_view model_type) {
  if (IsMainLlmSection(model_type)) return SectionKind::kMainLlm;
  if (model_type == "tf_lite_text_encoder" ||
      model_type == "tf_lite_embedder") {
    return SectionKind::kTextEncoder;
  }
  if (model_type == "tf_lite_vision_encoder") {
    return SectionKind::kVision;
  }
  if (model_type == "tf_lite_audio_encoder_hw") {
    return SectionKind::kAudio;
  }
  if (model_type == "tf_lite_video_encoder") {
    return SectionKind::kVideo;
  }
  if (model_type == "tf_lite_vision_adapter" ||
      model_type == "tf_lite_audio_adapter" ||
      model_type == "tf_lite_audio_frontend" ||
      model_type == "tf_lite_video_adapter") {
    return SectionKind::kAuxiliary;
  }
  if (model_type == "tf_lite_mtp_drafter") {
    return SectionKind::kSpeculativeDrafter;
  }
  if (model_type == "tf_lite_aux") {
    return SectionKind::kNpuAux;
  }
  return SectionKind::kOther;
}

// Metadata associated with a specific modality sub-model.
struct ModalityMetadata {
  bool present = false;
  std::string backend_constraint;
  std::string soc_name;
};

// All sections and metadata discovered from the container header.
struct DiscoveredSections {
  std::string global_soc_name;
  StreamSection llm_metadata_proto;
  StreamSection embedding_metadata_proto;
  StreamSection main_tflite;
  StreamSection embedding_encoder_tflite;
  StreamSection npu_aux;
  std::vector<StreamSection> vision_sections;
  bool has_speculative_decoding = false;
  bool has_artisan_text_decoder = false;

  ModalityMetadata text;
  ModalityMetadata vision;
  ModalityMetadata audio;
  ModalityMetadata video;
};

// Determines hardware backend support (CPU, GPU, NPU) and priority ordering
// from backend constraint strings specified in the LiteRTLM container section
// headers (e.g. "cpu,gpu", "gpu,cpu", "npu", "google_tensor_artisan").
//
// Backend Determination Logic:
// 1. If the constraint string is empty / omitted, the sub-model is assumed to
//    support both CPU and GPU execution by default, with CPU as the default
//    backend.
// 2. If present, the constraint string is split by comma and tokens are
//    matched in order:
//    - "cpu" -> enables CPU backend.
//    - "gpu" / "gpu_artisan" -> enables GPU backend.
//    - "npu" / "google_tensor_artisan" -> enables NPU backend.
//    - "google_tensor_artisan" -> additionally flags the model as targeting
//      Google Tensor NPU.
//    The first valid backend token specified defines the default_backend.
void ParseBackendConstraint(absl::string_view constraint,
                            SupportedBackends& backends,
                            bool& is_artisan_tensor) {
  if (constraint.empty()) {
    // By default, models without explicit backend constraints support both
    // CPU & GPU. Default backend is CPU.
    backends.cpu = true;
    backends.gpu = true;
    backends.default_backend = BackendType::kCpu;
    backends.preferred_backends = {BackendType::kCpu, BackendType::kGpu};
    return;
  }
  for (auto b : absl::StrSplit(constraint, ',')) {
    b = absl::StripAsciiWhitespace(b);
    if (b == "cpu") {
      backends.cpu = true;
      if (std::find(backends.preferred_backends.begin(),
                    backends.preferred_backends.end(),
                    BackendType::kCpu) == backends.preferred_backends.end()) {
        backends.preferred_backends.push_back(BackendType::kCpu);
      }
    } else if (b == "gpu" || b == "gpu_artisan") {
      backends.gpu = true;
      if (std::find(backends.preferred_backends.begin(),
                    backends.preferred_backends.end(),
                    BackendType::kGpu) == backends.preferred_backends.end()) {
        backends.preferred_backends.push_back(BackendType::kGpu);
      }
    } else if (b == "npu" || b == "google_tensor_artisan") {
      backends.npu = true;
      if (std::find(backends.preferred_backends.begin(),
                    backends.preferred_backends.end(),
                    BackendType::kNpu) == backends.preferred_backends.end()) {
        backends.preferred_backends.push_back(BackendType::kNpu);
      }
      if (b == "google_tensor_artisan") {
        is_artisan_tensor = true;
      }
    }
  }
  if (!backends.preferred_backends.empty()) {
    backends.default_backend = backends.preferred_backends.front();
  }
}

// Extracts discrete vision token signature lengths from a vision model TFLite
// flatbuffer by inspecting output tensor dimensions across signature defs.
absl::StatusOr<std::vector<int>> ExtractVisionSignatureLengths(
    absl::string_view vision_buffer) {
  flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t*>(vision_buffer.data()),
      vision_buffer.size());
  if (!tflite::VerifyModelBuffer(verifier)) {
    return absl::InternalError(
        "Failed to verify vision model flatbuffer (corrupt model).");
  }

  const tflite::Model* model = tflite::GetModel(vision_buffer.data());
  if (model == nullptr) {
    return absl::InternalError(
        "Failed to parse vision model flatbuffer (corrupt model).");
  }

  const auto* signature_defs = model->signature_defs();
  if (signature_defs == nullptr || signature_defs->empty()) {
    return std::vector<int>{};
  }

  std::vector<int> extracted_lengths;
  for (size_t sig_idx = 0; sig_idx < signature_defs->size(); ++sig_idx) {
    const auto* sig = signature_defs->Get(sig_idx);
    if (sig == nullptr) continue;

    const auto* outputs = sig->outputs();
    if (outputs == nullptr) continue;

    int output_tensor_index = -1;
    for (size_t out_idx = 0; out_idx < outputs->size(); ++out_idx) {
      const auto* output = outputs->Get(out_idx);
      if (output == nullptr) continue;
      if (outputs->size() == 1 ||
          (output->name() != nullptr &&
           output->name()->string_view() == "features")) {
        output_tensor_index = output->tensor_index();
        break;
      }
    }
    if (output_tensor_index == -1) {
      return absl::InternalError(
          "Failed to find output features tensor in vision signature.");
    }

    uint32_t subgraph_idx = sig->subgraph_index();
    const auto* subgraphs = model->subgraphs();
    if (subgraphs == nullptr || subgraph_idx >= subgraphs->size()) {
      return absl::InternalError("Invalid subgraph index in vision signature.");
    }

    const auto* subgraph = subgraphs->Get(subgraph_idx);
    if (subgraph == nullptr || subgraph->tensors() == nullptr) {
      return absl::InternalError("Corrupt subgraph in vision model.");
    }
    if (output_tensor_index >= subgraph->tensors()->size()) {
      return absl::InternalError(
          "Invalid output tensor index in vision subgraph.");
    }

    const auto* tensor = subgraph->tensors()->Get(output_tensor_index);
    if (tensor == nullptr || tensor->shape() == nullptr) {
      return absl::InternalError(
          "Missing output tensor or shape in vision model.");
    }

    const auto* shape = tensor->shape();
    if (shape->size() < 2) {
      return absl::InternalError(
          "Output features tensor has invalid rank (less than 2).");
    }

    int length = shape->Get(shape->size() - 2);
    extracted_lengths.push_back(length);
  }
  return extracted_lengths;
}

// Bytes of a container section, either memory-mapped from the container file
// or copied into memory (via InMemoryFile).
class SectionBytes {
 public:
  SectionBytes(std::unique_ptr<litert::support::MemoryMappedFile> file,
               size_t offset, size_t size)
      : file_(std::move(file)), offset_(offset), size_(size) {}

  absl::string_view data() const {
    if (file_ == nullptr) return "";
    return absl::string_view(static_cast<const char*>(file_->data()) + offset_,
                             size_);
  }

 private:
  std::unique_ptr<litert::support::MemoryMappedFile> file_;
  size_t offset_ = 0;
  size_t size_ = 0;
};

// Reads sections of a LiteRT-LM container with size and bounds validation. If
// the container file is available via ScopedFile, sections are memory-mapped so
// that only the pages that are accessed are read from disk, instead of copying
// whole sub-models such as vision encoders or the main prefill/decode graph.
class SectionReader {
 public:
  SectionReader(std::istream& stream, std::streamoff total_stream_size,
                const litert::support::ScopedFile* scoped_file)
      : stream_(stream),
        total_stream_size_(total_stream_size),
        scoped_file_(scoped_file) {}

  absl::StatusOr<SectionBytes> Read(const StreamSection& section,
                                    size_t max_size,
                                    absl::string_view section_name) {
    ABSL_RETURN_IF_ERROR(CheckBounds(section, section_name));
    if (section.size() > max_size) {
      return absl::InternalError(absl::StrFormat(
          "%s section size exceeds maximum allowed limit.", section_name));
    }
    if (auto mapping = Map(section)) return std::move(*mapping);
    return Copy(section, section_name);
  }

  // Reads the leading bytes of a TFLite section that hold its graph, at most
  // kMaxTfliteGraphSize. The whole section must be within the stream.
  absl::StatusOr<SectionBytes> ReadTfliteGraph(const StreamSection& section,
                                               absl::string_view section_name) {
    ABSL_RETURN_IF_ERROR(CheckBounds(section, section_name));
    StreamSection graph_section = section;
    if (section.end - section.begin > kMaxTfliteGraphSize) {
      graph_section.end = section.begin + kMaxTfliteGraphSize;
    }
    return Read(graph_section, kMaxTfliteGraphSize, section_name);
  }

 private:
  // Returns an error if `section` is empty or ends past the stream.
  absl::Status CheckBounds(const StreamSection& section,
                           absl::string_view section_name) const {
    if (section.end <= section.begin) {
      return absl::InternalError(
          absl::StrFormat("Invalid %s section offsets.", section_name));
    }
    if (total_stream_size_ >= 0 &&
        static_cast<uint64_t>(total_stream_size_) < section.end) {
      return absl::InternalError(
          absl::StrFormat("%s section exceeds stream bounds.", section_name));
    }
    return absl::OkStatus();
  }

  // Returns std::nullopt if the section cannot be memory-mapped.
  std::optional<SectionBytes> Map(const StreamSection& section) const {
    if (scoped_file_ == nullptr || !scoped_file_->IsValid()) {
      return std::nullopt;
    }
    // A mapped section is only as aligned in memory as it is in the file.
    // FlatBuffers require 16-byte alignment.
    if (section.begin % kMinMappedSectionAlignment != 0) return std::nullopt;
    const size_t alignment =
        litert::support::MemoryMappedFile::GetOffsetAlignment();
    const uint64_t alignment_gap = section.begin % alignment;
    const uint64_t aligned_begin = section.begin - alignment_gap;
    const uint64_t aligned_size = section.end - aligned_begin;
    auto mapping_or = litert::support::MemoryMappedFile::Create(
        scoped_file_->file(), aligned_begin, aligned_size, /*key=*/"",
        litert::support::MemoryMappedFile::Access::kRead);
    if (!mapping_or.ok()) return std::nullopt;
    return SectionBytes(std::move(*mapping_or), alignment_gap, section.size());
  }

  // Copies the section from the stream into an InMemoryFile.
  absl::StatusOr<SectionBytes> Copy(const StreamSection& section,
                                    absl::string_view section_name) {
    size_t size = section.size();
    stream_.seekg(section.begin);
    std::string buffer(size, '\0');
    stream_.read(&buffer[0], size);
    if (!stream_ && stream_.gcount() == 0) {
      return absl::InternalError(absl::StrFormat(
          "Failed to read %s section from stream.", section_name));
    }
    if (static_cast<size_t>(stream_.gcount()) < size) {
      buffer.resize(stream_.gcount());
    }
    size_t actual_size = buffer.size();
    auto in_memory_file_or =
        litert::support::InMemoryFile::Create(std::move(buffer));
    if (!in_memory_file_or.ok()) {
      return in_memory_file_or.status();
    }
    return SectionBytes(std::move(*in_memory_file_or), /*offset=*/0,
                        actual_size);
  }

  std::istream& stream_;
  const std::streamoff total_stream_size_;
  const litert::support::ScopedFile* scoped_file_;
};

// Scans container system metadata and section entries to discover sections.
absl::StatusOr<DiscoveredSections> DiscoverSections(
    const LiteRTLMMetaData& metadata) {
  DiscoveredSections sections;
  sections.text.present = true;

  // Extract global SoC name from system metadata if present.
  if (const auto* sys_meta = metadata.system_metadata()) {
    if (const auto* entries = sys_meta->entries()) {
      for (size_t j = 0; j < entries->size(); ++j) {
        const KeyValuePair* item = entries->Get(j);
        if (item == nullptr || item->key() == nullptr) continue;
        if (IsSocNameKey(item->key()->string_view())) {
          const auto* value = item->value_as_StringValue();
          if (value && value->value() && sections.global_soc_name.empty()) {
            sections.global_soc_name =
                std::string(value->value()->string_view());
          }
        }
      }
    }
  }

  // 1. Discover sections and identify modality models / speculative drafters.
  const auto* section_metadata = metadata.section_metadata();
  RET_CHECK_NE(section_metadata, nullptr);
  const auto* section_objects = section_metadata->objects();
  RET_CHECK_NE(section_objects, nullptr);

  bool found_main_tflite = false;

  for (size_t i = 0; i < section_objects->size(); ++i) {
    const auto* section = section_objects->Get(i);
    if (section == nullptr) continue;

    StreamSection sec{section->begin_offset(), section->end_offset()};

    if (section->data_type() == AnySectionDataType_LlmMetadataProto) {
      // LLM Metadata Protobuf section found: record its stream offsets.
      sections.llm_metadata_proto = sec;
      continue;
    }
    if (section->data_type() == AnySectionDataType_EmbeddingMetadataProto) {
      // Embedding Metadata Protobuf section found: record its stream offsets.
      sections.embedding_metadata_proto = sec;
      continue;
    }
    if (section->data_type() != AnySectionDataType_TFLiteModel) {
      continue;
    }

    // Scan TFLite model attributes to detect media and speculative features.
    std::string model_type;
    std::string backend_constraint;
    std::string section_soc_name;
    bool section_supports_speculative_decoding = false;

    if (const auto* items = section->items()) {
      for (size_t j = 0; j < items->size(); ++j) {
        const KeyValuePair* item = items->Get(j);
        if (item == nullptr || item->key() == nullptr) continue;
        absl::string_view key = item->key()->string_view();
        if (key == "supports_speculative_decoding") {
          if (const auto* bool_val = item->value_as_Bool()) {
            section_supports_speculative_decoding = bool_val->value();
          } else if (const auto* str_val = item->value_as_StringValue();
                     str_val != nullptr && str_val->value() != nullptr) {
            section_supports_speculative_decoding =
                absl::EqualsIgnoreCase(str_val->value()->string_view(), "true");
          }
          continue;
        }
        const auto* value = item->value_as_StringValue();
        if (value == nullptr || value->value() == nullptr) continue;
        absl::string_view val = value->value()->string_view();

        if (key == "model_type") {
          model_type = absl::AsciiStrToLower(val);
        } else if (key == "backend_constraint") {
          backend_constraint = absl::AsciiStrToLower(val);
        } else if (IsSocNameKey(key)) {
          section_soc_name = std::string(val);
          if (sections.global_soc_name.empty()) {
            sections.global_soc_name = section_soc_name;
          }
        }
      }
    }

    SectionKind kind = ClassifyModelType(model_type);
    // In this context, "is_adapter" refers to any auxiliary model (like
    // vision/audio adapters, encoders, or speculative drafters) that is not
    // the main compute pipeline. We skip these when searching for the main
    // TFLite model.
    bool is_adapter = true;

    // Associate backend constraints and SoC models with their respective
    // modality.
    auto record_modality = [&](ModalityMetadata& mod) {
      mod.present = true;
      if (mod.backend_constraint.empty()) {
        mod.backend_constraint = backend_constraint;
      }
      if (mod.soc_name.empty() && !section_soc_name.empty()) {
        mod.soc_name = section_soc_name;
      }
    };

    switch (kind) {
      case SectionKind::kMainLlm:
        is_adapter = false;
        record_modality(sections.text);
        sections.main_tflite = sec;
        found_main_tflite = true;
        if (model_type == "tf_lite_artisan_text_decoder") {
          sections.has_artisan_text_decoder = true;
        }
        if (section_supports_speculative_decoding) {
          sections.has_speculative_decoding = true;
        }
        break;
      case SectionKind::kTextEncoder:
        record_modality(sections.text);
        sections.embedding_encoder_tflite = sec;
        break;
      case SectionKind::kVision:
        record_modality(sections.vision);
        sections.vision_sections.push_back(sec);
        break;
      case SectionKind::kAudio:
        record_modality(sections.audio);
        break;
      case SectionKind::kVideo:
        record_modality(sections.video);
        break;
      case SectionKind::kSpeculativeDrafter:
        sections.has_speculative_decoding = true;
        break;
      case SectionKind::kNpuAux:
        sections.npu_aux = sec;
        break;
      case SectionKind::kAuxiliary:
        break;
      case SectionKind::kOther:
        is_adapter = false;
        break;
    }

    // Identify the main TFLite graph section for fallback NPU/SoC inspection.
    if (!is_adapter && !found_main_tflite) {
      sections.main_tflite = sec;
      found_main_tflite = true;
    }
  }

  return sections;
}

// Configures supported hardware backends, default backend priority, NPU brand,
// and SoC chipset details across all active modalities for LLM or Embedding
// models.
absl::Status ConfigureSupportedBackendsAndNpu(
    SectionReader& reader, const DiscoveredSections& sections,
    const StreamSection& primary_compute_sec,
    SupportedModalities& input_modalities, SupportedBackends& text_backends,
    SupportedBackends& vision_backends, SupportedBackends& audio_backends,
    SupportedBackends& video_backends) {
  bool is_artisan_tensor = false;

  // 1. Resolve backend constraints for each active modality.
  if (input_modalities.text) {
    ParseBackendConstraint(sections.text.backend_constraint, text_backends,
                           is_artisan_tensor);
  }
  if (input_modalities.vision) {
    ParseBackendConstraint(sections.vision.backend_constraint, vision_backends,
                           is_artisan_tensor);
  }
  if (input_modalities.audio) {
    ParseBackendConstraint(sections.audio.backend_constraint, audio_backends,
                           is_artisan_tensor);
  }
  if (input_modalities.video) {
    ParseBackendConstraint(sections.video.backend_constraint, video_backends,
                           is_artisan_tensor);
  }

  // 2. If a dedicated NPU auxiliary sub-model section exists, enable NPU for
  // text.
  if (sections.npu_aux.is_valid()) {
    text_backends.npu = true;
    auto& preferred = text_backends.preferred_backends;
    if (!absl::c_linear_search(preferred, BackendType::kNpu)) {
      preferred.push_back(BackendType::kNpu);
    }
    if (text_backends.default_backend == BackendType::kUnspecified) {
      text_backends.default_backend = BackendType::kNpu;
    }
  }

  // 3. Check if any modality targets NPU.
  bool has_any_npu = text_backends.npu || vision_backends.npu ||
                     audio_backends.npu || video_backends.npu;

  NpuBrand npu_brand = NpuBrand::kUnknown;
  std::string detected_soc = sections.global_soc_name;

  auto inspect_section_for_npu = [&](const StreamSection& sec) {
    if (!sec.is_valid()) return;
    auto bytes_or = reader.Read(sec, kMaxNpuSectionSize, "NPU");
    if (!bytes_or.ok()) return;
    NpuInfo info = DetectNpuInfoFromTfliteBuffer(bytes_or->data());
    if (npu_brand == NpuBrand::kUnknown) {
      npu_brand = info.brand;
    }
    if (detected_soc.empty() && !info.soc_name.empty()) {
      detected_soc = info.soc_name;
    }
  };

  if (has_any_npu) {
    if (is_artisan_tensor && npu_brand == NpuBrand::kUnknown) {
      npu_brand = NpuBrand::kGoogleTensor;
    }
    if (sections.npu_aux.is_valid()) {
      inspect_section_for_npu(sections.npu_aux);
    }
    if (primary_compute_sec.is_valid() &&
        (npu_brand == NpuBrand::kUnknown || detected_soc.empty())) {
      inspect_section_for_npu(primary_compute_sec);
    }
  }

  // 4. Propagate detected NPU brand and SoC name to all modalities with NPU
  // support.
  auto update_npu_modality = [&](SupportedBackends& sb,
                                 const std::string& modality_soc) {
    if (!sb.npu) return;
    sb.npu_brand = npu_brand;
    sb.soc_name = !modality_soc.empty() ? modality_soc : detected_soc;
    if (std::find(sb.preferred_backends.begin(), sb.preferred_backends.end(),
                  BackendType::kNpu) == sb.preferred_backends.end()) {
      sb.preferred_backends.push_back(BackendType::kNpu);
    }
  };

  update_npu_modality(text_backends, sections.text.soc_name);
  update_npu_modality(vision_backends, sections.vision.soc_name);
  update_npu_modality(audio_backends, sections.audio.soc_name);
  update_npu_modality(video_backends, sections.video.soc_name);

  return absl::OkStatus();
}

// Configures supported modalities and hardware backends for Large Language
// Models.
absl::Status ConfigureModalitiesAndBackends(SectionReader& reader,
                                            const DiscoveredSections& sections,
                                            LlmInferenceCapability& llm_cap) {
  llm_cap.input_modalities.text = sections.text.present;
  llm_cap.input_modalities.vision = sections.vision.present;
  llm_cap.input_modalities.audio = sections.audio.present;
  llm_cap.input_modalities.video = sections.video.present;
  llm_cap.output_modalities.text = true;
  llm_cap.supports_speculative_decoding = sections.has_speculative_decoding;

  return ConfigureSupportedBackendsAndNpu(
      reader, sections, sections.main_tflite, llm_cap.input_modalities,
      llm_cap.text_supported_backends, llm_cap.vision_supported_backends,
      llm_cap.audio_supported_backends, llm_cap.video_supported_backends);
}

// Calculates max vision token budget for LLM models.
int CalculateMaxVisionTokenBudget(const proto::LlmModelType& model_type) {
  if (model_type.has_gemma4()) {
    const auto& gemma4 = model_type.gemma4();
    if (gemma4.max_num_patches() > 0) {
      int pool =
          gemma4.pooling_kernel_size() > 0 ? gemma4.pooling_kernel_size() : 3;
      return gemma4.max_num_patches() / (pool * pool);
    }
  } else if (model_type.has_generic_model()) {
    const auto& generic_model = model_type.generic_model();
    if (generic_model.has_max_num_patches() &&
        generic_model.max_num_patches() > 0) {
      int pool = generic_model.has_pooling_kernel_size() &&
                         generic_model.pooling_kernel_size() > 0
                     ? generic_model.pooling_kernel_size()
                     : 1;
      return generic_model.max_num_patches() / (pool * pool);
    }
  } else if (model_type.has_lfm2()) {
    const auto& lfm2 = model_type.lfm2();
    if (lfm2.max_num_patches() > 0) {
      int pool =
          lfm2.pooling_kernel_size() > 0 ? lfm2.pooling_kernel_size() : 2;
      return lfm2.max_num_patches() / (pool * pool);
    }
  } else if (model_type.has_qwen4()) {
    const auto& qwen4 = model_type.qwen4();
    int max_patches =
        qwen4.max_num_patches() > 0 ? qwen4.max_num_patches() : 2304;
    int pool =
        qwen4.pooling_kernel_size() > 0 ? qwen4.pooling_kernel_size() : 2;
    return max_patches / (pool * pool);
  }
  return -1;
}

// Calculates max vision token budget for Embedding models.
int CalculateMaxVisionTokenBudget(
    const proto::EmbeddingModelType& model_type) {
  if (model_type.has_embedding_gemma_v2()) {
    const auto& gemma_v2 = model_type.embedding_gemma_v2();
    if (gemma_v2.max_num_patches() > 0) {
      int pool = gemma_v2.pooling_kernel_size() > 0
                     ? gemma_v2.pooling_kernel_size()
                     : 3;
      return gemma_v2.max_num_patches() / (pool * pool);
    }
  }
  return -1;
}

// Overwrite from serialized binary LlmMetadata protobuf if present.
absl::Status LoadLlmMetadataProtoIfPresent(SectionReader& reader,
                                           const StreamSection& proto_section,
                                           LlmInferenceCapability& llm_cap) {
  if (!proto_section.is_valid()) return absl::OkStatus();

  ABSL_ASSIGN_OR_RETURN(
      SectionBytes bytes,
      reader.Read(proto_section, kMaxProtoMetadataSize, "LLM metadata"));

  proto::LlmMetadata proto_metadata;
  if (!proto_metadata.ParseFromString(bytes.data())) {
    return absl::OkStatus();
  }

  llm_cap.supports_thinking = proto_metadata.supports_thinking();
  llm_cap.min_runtime_version = proto_metadata.min_runtime_version();
  llm_cap.supports_function_calling =
      proto_metadata.supports_function_calling();

  if (proto_metadata.has_sampler_params()) {
    const auto& sp = proto_metadata.sampler_params();
    llm_cap.default_sampler_params.type = static_cast<SamplerType>(sp.type());
    llm_cap.default_sampler_params.k = sp.k();
    llm_cap.default_sampler_params.p = sp.p();
    llm_cap.default_sampler_params.temperature = sp.temperature();
  }

  if (proto_metadata.has_llm_model_type()) {
    // The vision token budget only applies to models with a vision encoder,
    // e.g. not to text-only bundles of a multimodal model family.
    if (llm_cap.input_modalities.vision) {
      int budget =
          CalculateMaxVisionTokenBudget(proto_metadata.llm_model_type());
      if (budget > 0) llm_cap.max_vision_token_budget = budget;
    }
    // Qwen4 encodes video frame pairs with its vision encoder when it takes
    // the second `images_t1` frame input (no separate video encoder section).
    if (proto_metadata.llm_model_type().has_qwen4() &&
        proto_metadata.llm_model_type().qwen4().temporal_patch_size() == 2 &&
        llm_cap.input_modalities.vision) {
      llm_cap.input_modalities.video = true;
      llm_cap.video_supported_backends = llm_cap.vision_supported_backends;
    }
  }

  // Default context size. is_dynamic_context comes only from the TFLite graph,
  // see LoadContextInfoFromTfliteIfPresent().
  llm_cap.max_context_tokens = proto_metadata.max_num_tokens();

  return absl::OkStatus();
}

// Extracts vision signature token lengths if vision is supported.
absl::Status LoadVisionSignaturesIfPresent(
    SectionReader& reader, const std::vector<StreamSection>& vision_sections,
    LlmInferenceCapability& llm_cap) {
  if (!llm_cap.input_modalities.vision) {
    llm_cap.vision_signature_selection = std::nullopt;
    return absl::OkStatus();
  }

  std::vector<int> all_lengths;
  for (const auto& vision_sec : vision_sections) {
    ABSL_ASSIGN_OR_RETURN(SectionBytes bytes,
                          reader.ReadTfliteGraph(vision_sec, "Vision model"));

    ABSL_ASSIGN_OR_RETURN(auto lengths,
                          ExtractVisionSignatureLengths(bytes.data()));
    all_lengths.insert(all_lengths.end(), lengths.begin(), lengths.end());
  }

  if (all_lengths.empty()) {
    llm_cap.vision_signature_selection = std::nullopt;
  } else {
    std::sort(all_lengths.begin(), all_lengths.end());
    all_lengths.erase(std::unique(all_lengths.begin(), all_lengths.end()),
                      all_lengths.end());
    llm_cap.vision_signature_selection = std::move(all_lengths);
  }

  return absl::OkStatus();
}

// Context and capability information inspected from the prefill decode model.
struct TfliteContextInfo {
  // Whether the KV-cache size is chosen at initialization time: the prefill
  // mask has a magic-number context length, an `idx_block` input has a
  // magic-number block count P with an R * P mask (R >= 2), or the KV cache
  // has dynamic (-1) dimensions.
  bool is_dynamic = false;
  // Fixed context size of a static graph, or 0 if dynamic or unknown.
  int64_t context_tokens = 0;
  // Whether the graph exposes at least one `verify` signature for draft
  // verification.
  bool supports_draft_verification = false;
};

// KV-cache input names, as in GetKVCacheRootNames() and the NPU executor.
bool IsKvCacheInput(absl::string_view name) {
  return absl::StartsWith(name, "kv_cache_k") ||
         absl::StartsWith(name, "kv_cache_v") ||
         absl::StartsWith(name, "kv_cache_c") ||
         absl::StartsWith(name, "k_cache_") ||
         absl::StartsWith(name, "v_cache_");
}

// Returns true if `tensor` has a dynamic (-1) dimension. Dynamic dimensions are
// only recorded in `shape_signature`; `shape` holds a placeholder (1) for them.
bool HasDynamicDim(const tflite::Tensor& tensor) {
  if (tensor.shape_signature() == nullptr) return false;
  for (int32_t dim : *tensor.shape_signature()) {
    if (dim < 0) return true;
  }
  return false;
}

// Inspects the KV-cache and mask inputs of a TFLite graph's prefill signatures.
// The context size is the largest KV-cache dimension, not the mask's last
// dimension, which on NPU graphs also counts the prefill tokens (e.g. 4096 +
// 128). Decode signatures are skipped: on NPU graphs their mask is the KV-cache
// size plus one, which can be a prime number.
TfliteContextInfo ExtractContextInfoFromTfliteBuffer(absl::string_view buffer) {
  TfliteContextInfo info;
  flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t*>(buffer.data()), buffer.size());
  if (!tflite::VerifyModelBuffer(verifier)) return info;

  const tflite::Model* model = tflite::GetModel(buffer.data());
  if (model == nullptr || model->signature_defs() == nullptr ||
      model->subgraphs() == nullptr) {
    return info;
  }

  int64_t max_kv_cache_dim = 0;
  for (const auto* sig : *model->signature_defs()) {
    if (sig == nullptr || sig->signature_key() == nullptr) {
      continue;
    }
    const absl::string_view sig_key = sig->signature_key()->string_view();
    if (absl::StartsWith(sig_key, "verify")) {
      info.supports_draft_verification = true;
      continue;
    }
    if (sig->inputs() == nullptr || !absl::StartsWith(sig_key, "prefill")) {
      continue;
    }
    if (sig->subgraph_index() >= model->subgraphs()->size()) continue;
    const auto* subgraph = model->subgraphs()->Get(sig->subgraph_index());
    if (subgraph == nullptr || subgraph->tensors() == nullptr) continue;

    std::optional<int64_t> mask_dim;
    int64_t magic_idx_block_size = 0;
    for (const auto* input : *sig->inputs()) {
      if (input == nullptr || input->name() == nullptr) continue;
      const absl::string_view name = input->name()->string_view();
      const bool is_idx_block = absl::StrContains(name, "idx_block");
      const bool is_kv_cache = !is_idx_block && IsKvCacheInput(name);
      const bool is_mask = absl::StrContains(name, "mask");
      if (!is_kv_cache && !is_idx_block && !is_mask) continue;
      if (input->tensor_index() >= subgraph->tensors()->size()) continue;
      const auto* tensor = subgraph->tensors()->Get(input->tensor_index());
      if (tensor == nullptr || tensor->shape() == nullptr ||
          tensor->shape()->empty()) {
        continue;
      }

      const auto& shape = *tensor->shape();
      if (is_kv_cache) {
        info.is_dynamic |= HasDynamicDim(*tensor);
        for (int32_t dim : shape) {
          max_kv_cache_dim = std::max<int64_t>(max_kv_cache_dim, dim);
        }
      } else if (is_idx_block) {
        info.is_dynamic |= HasDynamicDim(*tensor);
        // Like SetIdxBlockIfPrime(), only a magic-number block count counts,
        // so a later non-magic `idx_block` input does not hide an earlier one.
        if (shape.size() > 1 && magic_idx_block_size == 0 &&
            IsMagicNumber(shape.Get(1))) {
          magic_idx_block_size = shape.Get(1);
        }
      } else {
        // Attention mask: a magic-number last dimension marks a dynamic
        // context.
        const int64_t dim = shape.Get(shape.size() - 1);
        info.is_dynamic |= IsMagicNumber(dim);
        // Like SetIdxBlockIfPrime(), match `idx_block` to the first mask.
        if (!mask_dim.has_value()) mask_dim = dim;
      }
    }
    // Keep consistent with SetIdxBlockIfPrime() in
    // runtime/executor/magic_number_configs_helper.cc. Block-compressed KV
    // caches (e.g. `kv_cache_idx_block_*` inputs of shape [B, P, D]) are
    // resized at load time when the block count P is a magic number and the
    // mask covers R * P tokens (R >= 2).
    if (magic_idx_block_size > 0 && mask_dim.has_value()) {
      info.is_dynamic |= *mask_dim % magic_idx_block_size == 0 &&
                         *mask_dim / magic_idx_block_size >= 2;
    }
  }

  // A dynamic graph's sizes are placeholders.
  if (!info.is_dynamic) info.context_tokens = max_kv_cache_dim;
  return info;
}

// Sets is_dynamic_context from the main TFLite graph. If LlmMetadata does not
// set max_num_tokens, also sets max_context_tokens to the size the engine
// initializes the model with: its default, capped by a static graph's KV-cache
// size. Leaves it 0 if the graph is static and has no KV-cache inputs.
absl::Status LoadContextInfoFromTfliteIfPresent(
    SectionReader& reader, const StreamSection& main_tflite_sec,
    LlmInferenceCapability& llm_cap) {
  if (!main_tflite_sec.is_valid()) {
    return absl::OkStatus();
  }
  auto bytes_or = reader.ReadTfliteGraph(main_tflite_sec, "Main TFLite");
  if (!bytes_or.ok()) {
    return absl::OkStatus();
  }

  const TfliteContextInfo info =
      ExtractContextInfoFromTfliteBuffer(bytes_or->data());
  llm_cap.supports_draft_verification = info.supports_draft_verification;
  llm_cap.is_dynamic_context = info.is_dynamic;
  if (llm_cap.max_context_tokens == 0) {
    if (info.is_dynamic) {
      llm_cap.max_context_tokens = kDefaultMaxNumTokens;
    } else if (info.context_tokens > 0) {
      llm_cap.max_context_tokens =
          std::min<int64_t>(kDefaultMaxNumTokens, info.context_tokens);
    }
  }
  return absl::OkStatus();
}

// Parses embedding metadata protobuf if present.
absl::Status LoadEmbeddingMetadataProtoIfPresent(
    SectionReader& reader, const StreamSection& proto_section,
    EmbeddingInferenceCapability& embed_cap) {
  if (proto_section.is_valid()) {
    ABSL_ASSIGN_OR_RETURN(SectionBytes bytes,
                          reader.Read(proto_section, kMaxProtoMetadataSize,
                                      "Embedding metadata"));

    proto::EmbeddingMetadata proto_metadata;
    if (proto_metadata.ParseFromString(bytes.data())) {
      if (proto_metadata.has_embedding_model_type()) {
        int budget = CalculateMaxVisionTokenBudget(
            proto_metadata.embedding_model_type());
        if (budget > 0) {
          embed_cap.max_vision_token_budget = budget;
          embed_cap.input_modalities.vision = true;
        }
      }
      if (proto_metadata.has_audio_preprocessor()) {
        embed_cap.input_modalities.audio = true;
      }

      embed_cap.min_runtime_version = proto_metadata.min_runtime_version();
    }
  }

  return absl::OkStatus();
}

// Extracts input sequence length from tensor shape based on rank and embedding
// dimension.
int ExtractSequenceLengthFromShape(const tflite::Tensor* tensor,
                                   int embedding_dimension) {
  if (tensor == nullptr || tensor->shape() == nullptr) return 0;
  const auto* shape = tensor->shape();
  if (shape->size() == 3) {
    // [batch, seq_len, embed_dim]
    return shape->Get(1);
  }
  if (shape->size() == 2) {
    // [batch, seq_len] or [seq_len, embed_dim]
    if (tensor->name() != nullptr &&
        (absl::StrContains(tensor->name()->string_view(), "ids") ||
         absl::StrContains(tensor->name()->string_view(), "tokens") ||
         absl::StrContains(tensor->name()->string_view(), "mask"))) {
      return shape->Get(1);
    }
    if (embedding_dimension > 0 && shape->Get(1) == embedding_dimension) {
      return shape->Get(0);
    }
    return shape->Get(1);
  }
  if (shape->size() == 1) {
    return shape->Get(0);
  }
  return 0;
}

// Extracts embedding dimension and signature lengths from an embedding encoder
// TFLite model buffer.
absl::Status ExtractEmbeddingInfoFromTfliteBuffer(
    absl::string_view tflite_buffer, EmbeddingInferenceCapability& embed_cap) {
  flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t*>(tflite_buffer.data()),
      tflite_buffer.size());
  if (!tflite::VerifyModelBuffer(verifier)) {
    return absl::InternalError(
        "Failed to verify embedding encoder TFLite buffer (corrupt model).");
  }

  const tflite::Model* model = tflite::GetModel(tflite_buffer.data());
  if (model == nullptr) {
    return absl::InternalError(
        "Failed to parse embedding encoder TFLite model.");
  }

  std::vector<int> signature_lengths;

  // 1. Inspect signature defs for output embedding dimension and sequence
  // lengths.
  if (model->signature_defs() != nullptr && !model->signature_defs()->empty()) {
    for (size_t sig_idx = 0; sig_idx < model->signature_defs()->size();
         ++sig_idx) {
      const auto* sig = model->signature_defs()->Get(sig_idx);
      if (sig == nullptr) continue;

      uint32_t subgraph_idx = sig->subgraph_index();
      if (model->subgraphs() == nullptr ||
          subgraph_idx >= model->subgraphs()->size()) {
        continue;
      }
      const auto* subgraph = model->subgraphs()->Get(subgraph_idx);
      if (subgraph == nullptr || subgraph->tensors() == nullptr) continue;

      // Extract output embedding dimension.
      if (sig->outputs() != nullptr) {
        for (size_t out_idx = 0; out_idx < sig->outputs()->size(); ++out_idx) {
          const auto* out = sig->outputs()->Get(out_idx);
          if (out == nullptr ||
              out->tensor_index() >= subgraph->tensors()->size()) {
            continue;
          }
          const auto* tensor = subgraph->tensors()->Get(out->tensor_index());
          if (tensor != nullptr && tensor->shape() != nullptr &&
              !tensor->shape()->empty()) {
            int dim = tensor->shape()->Get(tensor->shape()->size() - 1);
            if (dim > 0) {
              if (embed_cap.embedding_dimension == 0) {
                embed_cap.embedding_dimension = dim;
              } else if (embed_cap.embedding_dimension != dim) {
                return absl::InternalError(
                    absl::StrFormat("Conflicting embedding output dimensions "
                                    "found across signatures: %d vs %d",
                                    embed_cap.embedding_dimension, dim));
              }
              break;
            }
          }
        }
      }

      // Extract input sequence length.
      if (sig->inputs() != nullptr) {
        for (size_t in_idx = 0; in_idx < sig->inputs()->size(); ++in_idx) {
          const auto* in = sig->inputs()->Get(in_idx);
          if (in == nullptr ||
              in->tensor_index() >= subgraph->tensors()->size()) {
            continue;
          }
          const auto* tensor = subgraph->tensors()->Get(in->tensor_index());
          int seq_len = ExtractSequenceLengthFromShape(
              tensor, embed_cap.embedding_dimension);
          if (seq_len > 0) {
            signature_lengths.push_back(seq_len);
            break;
          }
        }
      }
    }
  }

  // 2. Fallback: inspect primary subgraph tensors directly if signatures are
  // missing.
  if (model->subgraphs() != nullptr && !model->subgraphs()->empty()) {
    const auto* subgraph = model->subgraphs()->Get(0);
    if (subgraph != nullptr && subgraph->tensors() != nullptr) {
      if (embed_cap.embedding_dimension == 0 &&
          subgraph->outputs() != nullptr && !subgraph->outputs()->empty()) {
        uint32_t out_tensor_idx = subgraph->outputs()->Get(0);
        if (out_tensor_idx < subgraph->tensors()->size()) {
          const auto* tensor = subgraph->tensors()->Get(out_tensor_idx);
          if (tensor != nullptr && tensor->shape() != nullptr &&
              !tensor->shape()->empty()) {
            embed_cap.embedding_dimension =
                tensor->shape()->Get(tensor->shape()->size() - 1);
          }
        }
      }
      if (signature_lengths.empty() && subgraph->inputs() != nullptr &&
          !subgraph->inputs()->empty()) {
        uint32_t in_tensor_idx = subgraph->inputs()->Get(0);
        if (in_tensor_idx < subgraph->tensors()->size()) {
          const auto* tensor = subgraph->tensors()->Get(in_tensor_idx);
          int seq_len = ExtractSequenceLengthFromShape(
              tensor, embed_cap.embedding_dimension);
          if (seq_len > 0) signature_lengths.push_back(seq_len);
        }
      }
    }
  }

  if (!signature_lengths.empty()) {
    std::sort(signature_lengths.begin(), signature_lengths.end());
    signature_lengths.erase(
        std::unique(signature_lengths.begin(), signature_lengths.end()),
        signature_lengths.end());
    embed_cap.max_context_tokens = signature_lengths.back();
    embed_cap.is_dynamic_context = (signature_lengths.size() > 1);
    embed_cap.supported_signature_lengths = std::move(signature_lengths);
  }

  return absl::OkStatus();
}

// Loads embedding model TFLite and extracts dimensions and signatures.
absl::Status LoadEmbeddingModelTfliteIfPresent(
    SectionReader& reader, const StreamSection& encoder_section,
    EmbeddingInferenceCapability& embed_cap) {
  if (!encoder_section.is_valid()) return absl::OkStatus();

  ABSL_ASSIGN_OR_RETURN(
      SectionBytes bytes,
      reader.ReadTfliteGraph(encoder_section, "Embedding encoder model"));

  return ExtractEmbeddingInfoFromTfliteBuffer(bytes.data(), embed_cap);
}

// Configures supported modalities and hardware backends for embedding models.
absl::Status ConfigureEmbeddingModalitiesAndBackends(
    SectionReader& reader, const DiscoveredSections& sections,
    EmbeddingInferenceCapability& embed_cap) {
  embed_cap.input_modalities.text = sections.text.present;
  if (sections.vision.present) {
    embed_cap.input_modalities.vision = true;
    std::vector<int> vision_lengths;
    for (const auto& vision_sec : sections.vision_sections) {
      auto bytes_or = reader.ReadTfliteGraph(vision_sec, "Vision model");
      if (bytes_or.ok()) {
        auto lengths_or = ExtractVisionSignatureLengths(bytes_or->data());
        if (lengths_or.ok() && !lengths_or->empty()) {
          for (int len : *lengths_or) {
            vision_lengths.push_back(len);
            embed_cap.max_vision_token_budget =
                std::max(embed_cap.max_vision_token_budget, len);
          }
        }
      }
    }
    if (!vision_lengths.empty()) {
      std::sort(vision_lengths.begin(), vision_lengths.end());
      vision_lengths.erase(
          std::unique(vision_lengths.begin(), vision_lengths.end()),
          vision_lengths.end());
      embed_cap.vision_signature_selection = std::move(vision_lengths);
    }
  }
  if (sections.audio.present) {
    embed_cap.input_modalities.audio = true;
  }
  embed_cap.input_modalities.video = sections.video.present;

  const auto& primary_sec = sections.embedding_encoder_tflite.is_valid()
                                ? sections.embedding_encoder_tflite
                                : sections.main_tflite;

  return ConfigureSupportedBackendsAndNpu(
      reader, sections, primary_sec, embed_cap.input_modalities,
      embed_cap.text_supported_backends, embed_cap.vision_supported_backends,
      embed_cap.audio_supported_backends, embed_cap.video_supported_backends);
}

// Helper to format modality backends consistently across both LLM and
// Embedding models.
void PrintModalityBackends(std::ostream& os,
                           const SupportedModalities& modalities,
                           const SupportedBackends& text_backends,
                           const SupportedBackends& vision_backends,
                           const SupportedBackends& audio_backends,
                           const SupportedBackends& video_backends) {
  if (modalities.text) {
    os << "  Text Backends:          " << text_backends << "\n";
  }
  if (modalities.vision) {
    os << "  Vision Backends:        " << vision_backends << "\n";
  }
  if (modalities.audio) {
    os << "  Audio Backends:         " << audio_backends << "\n";
  }
  if (modalities.video) {
    os << "  Video Backends:         " << video_backends << "\n";
  }
}

// Implements GetModelInfo(). If set, `scoped_file` provides the file backing
// `litertlm_stream`, so that sections can be memory-mapped from it.
absl::StatusOr<ModelInfo> GetModelInfoImpl(
    std::istream& litertlm_stream,
    const litert::support::ScopedFile* scoped_file) {
  litertlm_stream.seekg(0, std::ios::end);
  const std::streamoff total_stream_size = litertlm_stream.tellg();
  litertlm_stream.seekg(0, std::ios::beg);

  LitertlmHeader header;
  ABSL_RETURN_IF_ERROR(ReadHeaderFromLiteRTLM(litertlm_stream, &header));
  RET_CHECK_NE(header.metadata, nullptr);

  ABSL_ASSIGN_OR_RETURN(DiscoveredSections sections,
                        DiscoverSections(*header.metadata));

  SectionReader reader(litertlm_stream, total_stream_size, scoped_file);
  ModelInfo info;

  // 1. If EmbeddingMetadata proto is present OR if this is a dedicated
  // embedding encoder model (without main LLM compute graph / LLM metadata):
  bool is_embedding_model =
      sections.embedding_metadata_proto.is_valid() ||
      (sections.embedding_encoder_tflite.is_valid() &&
       !sections.llm_metadata_proto.is_valid() &&
       !sections.main_tflite.is_valid());

  if (is_embedding_model) {
    EmbeddingInferenceCapability embed_cap;
    ABSL_RETURN_IF_ERROR(LoadEmbeddingMetadataProtoIfPresent(
        reader, sections.embedding_metadata_proto, embed_cap));

    const auto& encoder_sec = sections.embedding_encoder_tflite.is_valid()
                                  ? sections.embedding_encoder_tflite
                                  : sections.main_tflite;
    ABSL_RETURN_IF_ERROR(
        LoadEmbeddingModelTfliteIfPresent(reader, encoder_sec, embed_cap));

    ABSL_RETURN_IF_ERROR(
        ConfigureEmbeddingModalitiesAndBackends(reader, sections, embed_cap));

    info.embedding_capability = std::move(embed_cap);
  }

  // 2. If LlmMetadata proto is present OR if this is not an embedding model:
  if (sections.llm_metadata_proto.is_valid() || !is_embedding_model) {
    LlmInferenceCapability llm_cap;
    ABSL_RETURN_IF_ERROR(
        ConfigureModalitiesAndBackends(reader, sections, llm_cap));

    ABSL_RETURN_IF_ERROR(LoadLlmMetadataProtoIfPresent(
        reader, sections.llm_metadata_proto, llm_cap));

    ABSL_RETURN_IF_ERROR(LoadVisionSignaturesIfPresent(
        reader, sections.vision_sections, llm_cap));

    // Must run after LoadLlmMetadataProtoIfPresent(), whose max_num_tokens
    // takes precedence.
    ABSL_RETURN_IF_ERROR(LoadContextInfoFromTfliteIfPresent(
        reader, sections.main_tflite, llm_cap));

    // Artisan GPU text decoders size their KV cache from the max_num_tokens
    // requested at runtime, so their context size is always configurable and
    // the metadata max_num_tokens is only the default.
    if (sections.has_artisan_text_decoder &&
        llm_cap.text_supported_backends.gpu) {
      llm_cap.is_dynamic_context = true;
    }

    info.llm_capability = std::move(llm_cap);
  }

  return info;
}

}  // namespace

absl::StatusOr<ModelInfo> GetModelInfo(std::istream& litertlm_stream) {
  return GetModelInfoImpl(litertlm_stream, /*scoped_file=*/nullptr);
}

// Extracts model metadata and capabilities from the given LiteRT-LM file path.
absl::StatusOr<ModelInfo> GetModelInfo(absl::string_view litertlm_path) {
  auto scoped_file_or = litert::support::ScopedFile::Open(litertlm_path);
  if (!scoped_file_or.ok()) {
    return scoped_file_or.status();
  }
  std::ifstream input_file_stream(std::string(litertlm_path), std::ios::binary);
  if (!input_file_stream.is_open()) {
    return absl::InternalError(
        absl::StrFormat("Could not open file: %s", litertlm_path));
  }
  return GetModelInfoImpl(input_file_stream, &*scoped_file_or);
}

// Formats the supported input/output modalities into a space-separated string
// (e.g. "Text Vision ").
std::ostream& operator<<(std::ostream& os,
                         const SupportedModalities& modalities) {
  if (modalities.text) os << "Text ";
  if (modalities.vision) os << "Vision ";
  if (modalities.audio) os << "Audio ";
  if (modalities.video) os << "Video ";
  return os;
}

// Formats the detected NPU brand into a human-readable name (e.g.
// "Qualcomm QNN", "Google Tensor TPU", "MediaTek Neuron", "Intel NPU",
// "Samsung Exynos NPU", "Unknown").
std::ostream& operator<<(std::ostream& os, const NpuBrand& brand) {
  for (const auto& spec : GetNpuBrandRegistry()) {
    if (spec.brand == brand) {
      return os << spec.display_name;
    }
  }
  return os << "Unknown";
}

// Formats the hardware backend type into a human-readable string ("CPU", "GPU",
// "NPU", "UNSPECIFIED").
std::ostream& operator<<(std::ostream& os, const BackendType& backend) {
  switch (backend) {
    case BackendType::kCpu:
      os << "CPU";
      break;
    case BackendType::kGpu:
      os << "GPU";
      break;
    case BackendType::kNpu:
      os << "NPU";
      break;
    default:
      os << "UNSPECIFIED";
      break;
  }
  return os;
}

// Formats the supported backends, detected NPU hardware / SoC name, and
// default backend into a human-readable string in priority order (e.g.
// "NPU (Qualcomm QNN SM8850) GPU CPU (Default: NPU)").
std::ostream& operator<<(std::ostream& os,
                         const SupportedBackends& backends) {
  if (!backends.preferred_backends.empty()) {
    for (BackendType b : backends.preferred_backends) {
      if (b == BackendType::kCpu) {
        os << "CPU ";
      } else if (b == BackendType::kGpu) {
        os << "GPU ";
      } else if (b == BackendType::kNpu) {
        os << "NPU (" << backends.npu_brand;
        if (!backends.soc_name.empty()) {
          os << " " << backends.soc_name;
        }
        os << ") ";
      }
    }
    os << "(Default: " << backends.preferred_backends.front() << ")";
  } else {
    if (backends.cpu) os << "CPU ";
    if (backends.gpu) os << "GPU ";
    if (backends.npu) {
      os << "NPU (" << backends.npu_brand;
      if (!backends.soc_name.empty()) {
        os << " " << backends.soc_name;
      }
      os << ") ";
    }
    if (backends.default_backend != BackendType::kUnspecified) {
      os << "(Default: " << backends.default_backend << ")";
    }
  }
  return os;
}

// Formats the full LLM inference capabilities (modalities, backends, token
// limits, dynamic context, sampler params, etc.) into a structured report.
std::ostream& operator<<(std::ostream& os,
                         const LlmInferenceCapability& llm_cap) {
  auto sampler_type_str = [](SamplerType type) {
    switch (type) {
      case SamplerType::kTopK:
        return "TOP_K";
      case SamplerType::kTopP:
        return "TOP_P";
      case SamplerType::kGreedy:
        return "GREEDY";
      default:
        return "UNSPECIFIED";
    }
  };

  os << "[LLM Model Info]\n"
     << "  Supports Function Call: "
     << (llm_cap.supports_function_calling ? "YES" : "NO") << "\n"
     << "  Supports Thinking:      "
     << (llm_cap.supports_thinking ? "YES" : "NO") << "\n"
     << "  Speculative Decoding:   "
     << (llm_cap.supports_speculative_decoding ? "YES" : "NO") << "\n"
     << "  Draft Verification:     "
     << (llm_cap.supports_draft_verification ? "YES" : "NO") << "\n"
     << "  Max Vision Token Budget: " << llm_cap.max_vision_token_budget << "\n"
     << "  Min Runtime Version:    "
     << (llm_cap.min_runtime_version.empty() ? "NOT SET"
                                             : llm_cap.min_runtime_version)
     << "\n";

  if (llm_cap.vision_signature_selection.has_value()) {
    os << "  Vision Signature Selection: [";
    const auto& lengths = *llm_cap.vision_signature_selection;
    for (size_t i = 0; i < lengths.size(); ++i) {
      os << lengths[i];
      if (i + 1 < lengths.size()) os << ", ";
    }
    os << "]\n";
  } else {
    os << "  Vision Signature Selection: -1\n";
  }

  os << "  Sampler Type:           "
     << sampler_type_str(llm_cap.default_sampler_params.type) << "\n"
     << "  Sampler Temp:           "
     << FormatFloatForReport(llm_cap.default_sampler_params.temperature) << "\n"
     << "  Sampler Top K:          " << llm_cap.default_sampler_params.k << "\n"
     << "  Sampler Top P:          "
     << FormatFloatForReport(llm_cap.default_sampler_params.p) << "\n"
     << "  Max Context Tokens:     " << llm_cap.max_context_tokens << "\n"
     << "  Is Dynamic Context:     "
     << (llm_cap.is_dynamic_context ? "YES" : "NO") << "\n"
     << "  Input Modalities:       " << llm_cap.input_modalities << "\n";

  PrintModalityBackends(os, llm_cap.input_modalities,
                        llm_cap.text_supported_backends,
                        llm_cap.vision_supported_backends,
                        llm_cap.audio_supported_backends,
                        llm_cap.video_supported_backends);
  return os;
}

// Formats the full Embedding inference capabilities into a structured report.
std::ostream& operator<<(std::ostream& os,
                         const EmbeddingInferenceCapability& embed_cap) {
  os << "[Embedding Model Info]\n"
     << "  Embedding Dimension:    " << embed_cap.embedding_dimension << "\n"
     << "  Max Context Tokens:     " << embed_cap.max_context_tokens << "\n"
     << "  Max Vision Token Budget: " << embed_cap.max_vision_token_budget
     << "\n";

  if (embed_cap.supported_signature_lengths.has_value()) {
    os << "  Text Signature Selection: [";
    const auto& lengths = *embed_cap.supported_signature_lengths;
    for (size_t i = 0; i < lengths.size(); ++i) {
      os << lengths[i];
      if (i + 1 < lengths.size()) os << ", ";
    }
    os << "]\n";
  } else {
    os << "  Text Signature Selection: -1\n";
  }

  if (embed_cap.vision_signature_selection.has_value()) {
    os << "  Vision Signature Selection: [";
    const auto& lengths = *embed_cap.vision_signature_selection;
    for (size_t i = 0; i < lengths.size(); ++i) {
      os << lengths[i];
      if (i + 1 < lengths.size()) os << ", ";
    }
    os << "]\n";
  } else {
    os << "  Vision Signature Selection: -1\n";
  }

  os << "  Min Runtime Version:    "
     << (embed_cap.min_runtime_version.empty() ? "NOT SET"
                                               : embed_cap.min_runtime_version)
     << "\n"
     << "  Input Modalities:       " << embed_cap.input_modalities << "\n";

  PrintModalityBackends(os, embed_cap.input_modalities,
                        embed_cap.text_supported_backends,
                        embed_cap.vision_supported_backends,
                        embed_cap.audio_supported_backends,
                        embed_cap.video_supported_backends);
  return os;
}

// Formats the top-level ModelInfo object into the output stream.
std::ostream& operator<<(std::ostream& os, const ModelInfo& model_info) {
  if (model_info.llm_capability.has_value()) {
    os << *model_info.llm_capability;
  }
  if (model_info.embedding_capability.has_value()) {
    if (model_info.llm_capability.has_value()) {
      os << "\n";
    }
    os << *model_info.embedding_capability;
  }
  if (!model_info.llm_capability.has_value() &&
      !model_info.embedding_capability.has_value()) {
    os << "[Model Info]\n  <none>\n";
  }
  return os;
}

}  // namespace litert::lm::schema::model_info
